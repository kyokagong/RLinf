# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""RLinf Runner for BFM-Zero (FB-CPR-Aux) training and tracking evaluation."""

from __future__ import annotations

import os
import shutil
import time
from pathlib import Path
from typing import Any

from omegaconf import DictConfig

from rlinf.utils.logging import get_logger
from rlinf.utils.metric_logger import MetricLogger
from rlinf.utils.metric_utils import print_metrics_table


def _average_rank_metrics(results: list[dict[str, float]]) -> dict[str, float]:
    """Mean-aggregate scalar metrics returned by each rank in a WorkerGroup."""
    if not results:
        return {}
    keys = sorted({k for item in results for k in item.keys()})
    out: dict[str, float] = {}
    for key in keys:
        vals = [float(item[key]) for item in results if key in item]
        if vals:
            out[key] = sum(vals) / len(vals)
    return out


class BFMZeroRunner:
    """Orchestrates BFM-Zero warmup, rollout/update iterations, eval, checkpoints, and logging."""

    def __init__(self, cfg: DictConfig, actor: Any) -> None:
        self.cfg = cfg
        self.actor = actor
        self.logger = get_logger()
        self.metric_logger = MetricLogger(cfg)
        self.max_epochs = int(cfg.runner.max_epochs)
        self.val_check_interval = int(cfg.runner.get("val_check_interval", -1))
        self.save_interval = int(cfg.runner.get("save_interval", -1))
        self.keep_last_n_checkpoints = int(
            cfg.runner.get("keep_last_n_checkpoints", 2)
        )
        self.log_path = str(cfg.runner.logger.log_path)
        self.experiment_name = str(cfg.runner.logger.experiment_name)
        self.global_step = 0

    def init_workers(self) -> list[dict[str, Any]]:
        results = self.actor.init_worker().wait()
        if results and "optimizer_steps" in results[0]:
            self.global_step = int(results[0]["optimizer_steps"])
        return results

    def _prune_old_checkpoints(self, ckpt_root: Path) -> None:
        if self.keep_last_n_checkpoints <= 0 or not ckpt_root.is_dir():
            return
        numbered: list[tuple[int, Path]] = []
        for entry in ckpt_root.iterdir():
            if entry.is_dir() and entry.name.startswith("global_step_"):
                suffix = entry.name.removeprefix("global_step_")
                if suffix.isdigit():
                    numbered.append((int(suffix), entry))
        numbered.sort(key=lambda item: item[0])
        to_remove = numbered[: max(0, len(numbered) - self.keep_last_n_checkpoints)]
        for _, old_dir in to_remove:
            shutil.rmtree(old_dir, ignore_errors=True)
            self.logger.info(f"Pruned old BFM-Zero checkpoint {old_dir}")

    def _save_checkpoint(self, step: int) -> None:
        ckpt_root = Path(self.log_path) / self.experiment_name / "checkpoints"
        ckpt_dir = ckpt_root / f"global_step_{step}"
        self.actor.save_checkpoint(str(ckpt_dir), step).wait()
        self.logger.info(f"Saved BFM-Zero checkpoint to {ckpt_dir}")
        self._prune_old_checkpoints(ckpt_root)

    def evaluate(self) -> dict[str, float]:
        eval_cfg = self.cfg.env.get("eval", {}) or {}
        num_episodes = int(eval_cfg.get("total_num_envs", 16))
        max_steps = int(eval_cfg.get("max_steps_per_rollout_epoch", 100))
        results = self.actor.evaluate_tracking(
            num_episodes=num_episodes, max_steps=max_steps
        ).wait()
        return _average_rank_metrics(results)

    def run(self) -> None:
        alg = self.cfg.algorithm
        collect_steps = int(alg.get("collect_steps_per_epoch", 16))
        updates_per_epoch = int(alg.get("updates_per_epoch", 16))
        warmup_steps = int(alg.get("warmup_collect_steps", 16))

        start_time = time.time()
        try:
            if warmup_steps > 0 and self.global_step == 0:
                self.logger.info(
                    f"Running BFM-Zero warmup collection ({warmup_steps} steps/env)..."
                )
                warmup_results = self.actor.collect_and_update(
                    num_collect_steps=warmup_steps,
                    num_updates=0,
                    warmup=True,
                ).wait()
                warmup_metrics = _average_rank_metrics(warmup_results)
                self.metric_logger.log(data=warmup_metrics, step=self.global_step)

            start_epoch = self.global_step // max(1, updates_per_epoch)
            for epoch in range(start_epoch + 1, self.max_epochs + 1):
                t0 = time.time()
                step_results = self.actor.collect_and_update(
                    num_collect_steps=collect_steps,
                    num_updates=updates_per_epoch,
                    warmup=False,
                ).wait()
                dt = max(time.time() - t0, 1e-6)
                metrics = _average_rank_metrics(step_results)
                self.global_step = int(
                    round(metrics.get("train/optimizer_steps", self.global_step + updates_per_epoch))
                )
                world_size = max(1, len(step_results))
                total_env_steps_epoch = (
                    int(self.cfg.env.train.total_num_envs) * collect_steps
                )
                metrics["perf/epoch_seconds"] = dt
                metrics["perf/env_fps"] = total_env_steps_epoch / dt
                metrics["perf/updates_per_sec"] = updates_per_epoch / dt
                metrics["env/global_env_steps"] = (
                    metrics.get("env/local_env_steps", 0.0) * world_size
                )

                if self.val_check_interval > 0 and epoch % self.val_check_interval == 0:
                    eval_metrics = self.evaluate()
                    metrics.update(eval_metrics)

                self.metric_logger.log(data=metrics, step=self.global_step)
                print_metrics_table(
                    step=epoch - 1,
                    total_steps=self.max_epochs,
                    start_time=start_time,
                    metrics=metrics,
                    start_step=start_epoch,
                    log_path=self.log_path,
                )

                if self.save_interval > 0 and epoch % self.save_interval == 0:
                    self._save_checkpoint(epoch)
        finally:
            self.metric_logger.finish()
            try:
                self.actor.shutdown().wait()
            except Exception:
                pass
