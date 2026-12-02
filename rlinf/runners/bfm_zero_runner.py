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

"""RLinf 3-worker (Env + Rollout + Actor) Runner for BFM-Zero (FB-CPR-Aux)."""

from __future__ import annotations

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
    """Orchestrates decoupled BFM-Zero Env, Rollout, and Actor WorkerGroups.

    Each epoch runs 1:1 GPU P2P collection across ``env.collect``,
    ``rollout.serve``, and ``actor.ingest`` concurrently, runs ``actor.update``
    at the configured replay ratio, pushes inference weights + ``z_pool`` from
    ``actor`` to ``rollout``, and drives periodic ``env + rollout`` tracking
    evaluation and checkpoint persistence.
    """

    def __init__(
        self,
        cfg: DictConfig,
        actor: Any,
        rollout: Any,
        env: Any,
        reward: Any = None,
    ) -> None:
        if reward is not None:
            raise ValueError("BFM-Zero computes auxiliary rewards inside MJLabQ1BFMEnv.")
        self.cfg = cfg
        self.actor = actor
        self.rollout = rollout
        self.env = env
        self.logger = get_logger()
        self.metric_logger = MetricLogger(cfg)
        self.max_epochs = int(cfg.runner.max_epochs)
        self.val_check_interval = int(cfg.runner.get("val_check_interval", -1))
        self.save_interval = int(cfg.runner.get("save_interval", -1))
        self.weight_sync_interval = max(
            1, int(cfg.runner.get("weight_sync_interval", 1))
        )
        self.keep_last_n_checkpoints = int(
            cfg.runner.get("keep_last_n_checkpoints", 2)
        )
        self.log_path = str(cfg.runner.logger.log_path)
        self.experiment_name = str(cfg.runner.logger.experiment_name)
        self.global_step = 0
        self.start_epoch = 0
        self._loaded_replay_size = 0

    def _checkpoint_root(self) -> Path:
        return Path(self.log_path) / self.experiment_name / "checkpoints"

    def _latest_checkpoint(self) -> Path | None:
        root = self._checkpoint_root()
        if not root.is_dir():
            return None
        numbered: list[tuple[int, Path]] = []
        for entry in root.iterdir():
            if (
                entry.is_dir()
                and entry.name.startswith("global_step_")
                and (entry / "bfm_zero_state.pt").is_file()
            ):
                suffix = entry.name.removeprefix("global_step_")
                if suffix.isdigit():
                    numbered.append((int(suffix), entry))
        return max(numbered, key=lambda item: item[0])[1] if numbered else None

    def _resolve_updates_per_epoch(self, collect_steps: int) -> int:
        alg = self.cfg.algorithm
        replay_ratio = alg.get("replay_ratio", None)
        if replay_ratio is not None and float(replay_ratio) > 0.0:
            total_envs = int(self.cfg.env.train.total_num_envs)
            global_bs = int(self.cfg.actor.global_batch_size)
            return max(
                1, int(round(collect_steps * total_envs * float(replay_ratio) / global_bs))
            )
        return int(alg.get("updates_per_epoch", 16))

    def _sync_weights(self) -> None:
        actor_h = self.actor.sync_model_to_rollout()
        rollout_h = self.rollout.sync_model_from_actor()
        actor_h.wait()
        rollout_h.wait()

    def init_workers(self) -> dict[str, Any]:
        env_h = self.env.init_worker()
        rollout_h = self.rollout.init_worker()
        actor_h = self.actor.init_worker()
        env_res = env_h.wait()
        rollout_res = rollout_h.wait()
        actor_res = actor_h.wait()

        resume_dir = self.cfg.runner.get("resume_dir", None)
        if resume_dir == "auto":
            latest = self._latest_checkpoint()
            resume_dir = str(latest) if latest is not None else None
            if resume_dir is None:
                self.logger.info(
                    f"resume_dir=auto found no checkpoint under {self._checkpoint_root()}; starting from scratch."
                )

        if resume_dir:
            self.logger.info(f"Resuming 3-worker BFM-Zero from {resume_dir}")
            actor_loaded = self.actor.load_checkpoint(str(resume_dir)).wait()
            self.env.load_checkpoint(str(resume_dir)).wait()
            if actor_loaded:
                info0 = actor_loaded[0]
                self.global_step = int(info0.get("optimizer_steps", 0))
                self._loaded_replay_size = int(info0.get("replay_size", 0))
                collect_steps = int(self.cfg.algorithm.get("collect_steps_per_epoch", 4))
                updates_per_epoch = self._resolve_updates_per_epoch(collect_steps)
                loaded_step = int(info0.get("step", 0))
                self.start_epoch = (
                    loaded_step
                    if loaded_step > 0
                    else self.global_step // max(1, updates_per_epoch)
                )
                local_env_steps = int(info0.get("local_env_steps", 0))
                if local_env_steps > 0:
                    self.env.set_local_env_steps(local_env_steps).wait()

        # Always push Actor's initial (or resumed) weights to Rollout before first step.
        self._sync_weights()
        return {
            "env": env_res,
            "rollout": rollout_res,
            "actor": actor_res,
            "start_epoch": self.start_epoch,
            "global_step": self.global_step,
        }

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
        ckpt_root = self._checkpoint_root()
        ckpt_dir = ckpt_root / f"global_step_{step}"
        actor_h = self.actor.save_checkpoint(str(ckpt_dir), step)
        env_h = self.env.save_checkpoint(str(ckpt_dir))
        actor_h.wait()
        env_h.wait()
        self.logger.info(f"Saved 3-worker BFM-Zero checkpoint to {ckpt_dir}")
        self._prune_old_checkpoints(ckpt_root)

    def _collect(self, num_steps: int, warmup: bool = False) -> tuple[dict[str, float], int]:
        env_h = self.env.collect(num_steps)
        rollout_h = self.rollout.serve(num_steps, warmup=warmup)
        actor_h = self.actor.ingest(num_steps)
        env_res = env_h.wait()
        rollout_h.wait()
        actor_res = actor_h.wait()
        metrics = _average_rank_metrics(env_res)
        metrics.update(_average_rank_metrics(actor_res))
        return metrics, max(1, len(env_res))

    def evaluate(self) -> dict[str, float]:
        eval_cfg = self.cfg.env.get("eval", {}) or {}
        num_episodes = int(eval_cfg.get("total_num_envs", 64))
        max_steps = int(eval_cfg.get("max_steps_per_rollout_epoch", 100))
        env_h = self.env.evaluate_tracking(
            num_episodes=num_episodes, max_steps=max_steps
        )
        rollout_h = self.rollout.serve_eval(
            num_episodes=num_episodes, max_steps=max_steps
        )
        env_res = env_h.wait()
        rollout_h.wait()
        return _average_rank_metrics(env_res)

    def run(self) -> None:
        alg = self.cfg.algorithm
        collect_steps = int(alg.get("collect_steps_per_epoch", 4))
        updates_per_epoch = self._resolve_updates_per_epoch(collect_steps)
        warmup_steps = int(alg.get("warmup_collect_steps", 32))

        start_time = time.time()
        try:
            if warmup_steps > 0 and self.global_step == 0:
                self.logger.info(
                    f"Running BFM-Zero 3-worker warmup collection ({warmup_steps} steps/env)..."
                )
                warmup_metrics, _ = self._collect(warmup_steps, warmup=True)
                warmup_metrics["train/optimizer_steps"] = float(self.global_step)
                self.metric_logger.log(data=warmup_metrics, step=self.global_step)
            elif (
                warmup_steps > 0
                and self._loaded_replay_size < int(self.cfg.actor.micro_batch_size)
            ):
                self.logger.info(
                    f"Refilling replay buffer after resume ({warmup_steps} policy steps/env)..."
                )
                self._collect(warmup_steps, warmup=False)

            for epoch in range(self.start_epoch + 1, self.max_epochs + 1):
                t0 = time.time()
                env_metrics, world_size = self._collect(collect_steps, warmup=False)
                update_res = self.actor.update(updates_per_epoch).wait()
                if epoch % self.weight_sync_interval == 0:
                    self._sync_weights()
                dt = max(time.time() - t0, 1e-6)

                metrics = dict(env_metrics)
                metrics.update(_average_rank_metrics(update_res))
                self.global_step = int(
                    round(
                        metrics.get(
                            "train/optimizer_steps", self.global_step + updates_per_epoch
                        )
                    )
                )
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
                    start_step=self.start_epoch,
                    log_path=self.log_path,
                )

                if self.save_interval > 0 and epoch % self.save_interval == 0:
                    self._save_checkpoint(epoch)
        finally:
            self.metric_logger.finish()
            for grp in (self.env, self.rollout, self.actor):
                try:
                    grp.shutdown().wait()
                except Exception:
                    pass
