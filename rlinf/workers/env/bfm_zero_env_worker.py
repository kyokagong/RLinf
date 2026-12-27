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

"""Env worker driving GPU-vectorized MJLab Q1 environments for BFM-Zero."""

from __future__ import annotations

import os
from datetime import timedelta
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from omegaconf import DictConfig

from rlinf.envs import get_env_cls
from rlinf.envs.sim.mjlab.reset_sampler import build_reset_sampler
from rlinf.models.embodiment.bfm_zero.ipc import (
    FlatDictBuffer,
    act_packet_schema,
    eval_obs_packet_schema,
    obs_packet_schema,
    transition_packet_schema,
)
from rlinf.scheduler import Worker

_ENV_STATE_FILE = "env_rank_{rank}.pt"


class BFMZeroEnvWorker(Worker):
    """Steps one rank's share of MJLab envs and exchanges flat GPU buffers 1:1.

    Each control step sends observations (and future reference windows for the
    dynamic tracking slice) to the same-rank ``BFMZeroRolloutWorker``, receives
    ``(action, z)``, steps the simulator, and streams the full transition to
    the same-rank ``BFMZeroFSDPActorWorker``.
    """

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.env = None
        self.device: torch.device | None = None
        self._env_group: dist.ProcessGroup | None = None

        self.num_envs = int(cfg.env.train.total_num_envs) // self._world_size
        self.obs_dims = {k: int(v) for k, v in cfg.actor.model.obs_dims.items()}
        self.action_dim = int(cfg.actor.model.action_dim)
        self.z_dim = int(cfg.actor.model.z_dim)

        alg = cfg.algorithm
        traj_ratio = float(alg.get("rollout_expert_traj_ratio", 0.5))
        self.n_traj_envs = max(
            0, min(self.num_envs, int(round(self.num_envs * traj_ratio)))
        )
        self.traj_max_length = int(alg.get("rollout_expert_traj_length", 250))
        self.seq_length = max(1, int(alg.get("seq_length", 8)))
        self.z_resample_steps = int(alg.get("z_resample_steps", 150))
        self.aux_reward_names = tuple(
            sorted((alg.get("aux_reward_weights", {}) or {}).keys())
        )

        self.current_obs: dict[str, torch.Tensor] | None = None
        self.traj_motion_ids: torch.Tensor | None = None
        self.traj_frame_ids: torch.Tensor | None = None
        self.traj_steps: torch.Tensor | None = None
        self.steps_since_z_sample: torch.Tensor | None = None
        self.need_new_z: torch.Tensor | None = None
        self.local_env_steps = 0

        self._obs_buf: FlatDictBuffer | None = None
        self._act_buf: FlatDictBuffer | None = None
        self._trans_buf: FlatDictBuffer | None = None
        self._eval_obs_buf: FlatDictBuffer | None = None
        self._eval_act_buf: torch.Tensor | None = None
        self._eval_buf_key: tuple[int, int] | None = None
        self._prev_env_reset: torch.Tensor | None = None
        self.reset_traj_on_switch = bool(
            (self.cfg.algorithm or {}).get("reset_traj_on_switch", False)
        )

    def _sync_stream(self) -> None:
        if self.torch_platform is not None and self.torch_platform.is_available():
            self.torch_platform.current_stream().synchronize()

    def init_worker(self) -> dict[str, Any]:
        if self.torch_platform.is_available():
            self.torch_platform.set_device(0)
            self.device = torch.device("cuda:0")
            torch.set_float32_matmul_precision("high")
        else:
            self.device = torch.device("cpu")

        seed = int(self.cfg.env.train.get("seed", 42)) + self._rank
        torch.manual_seed(seed)
        if self.torch_platform.is_available():
            self.torch_platform.manual_seed_all(seed)

        env_cfg = self.cfg.env.train
        init_params = env_cfg.get("init_params", {}) or {}
        sampler_cfg = init_params.get("reset_sampler", {}) or {}
        sampler_type = str(sampler_cfg.get("type", "category_weighted")).strip().lower()
        if sampler_type == "return_prioritized" and self._world_size > 1:
            if not dist.is_initialized():
                backend = "nccl" if self.torch_platform.is_available() else "gloo"
                dist.init_process_group(
                    backend=backend,
                    init_method="env://",
                    rank=self._rank,
                    world_size=self._world_size,
                    timeout=timedelta(seconds=300),
                )
            self._env_group = dist.group.WORLD

        env_cls = get_env_cls(env_cfg.env_type, env_cfg)
        self.env = env_cls(
            cfg=env_cfg,
            rank=self._rank,
            num_envs=self.num_envs,
            ret_device=str(self.device),
        )
        if self._env_group is not None:
            self.env.set_reset_sampler(
                build_reset_sampler(
                    sampler_cfg, self.env.motion_lib, group=self._env_group
                )
            )

        if self.n_traj_envs > 0:
            self.traj_motion_ids = torch.zeros(
                self.n_traj_envs, dtype=torch.long, device=self.device
            )
            self.traj_frame_ids = torch.zeros(
                self.n_traj_envs, dtype=torch.long, device=self.device
            )
            self.traj_steps = torch.zeros(
                self.n_traj_envs, dtype=torch.long, device=self.device
            )
        self.steps_since_z_sample = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )
        self.need_new_z = torch.ones(
            self.num_envs, dtype=torch.bool, device=self.device
        )

        self._obs_buf = FlatDictBuffer(
            obs_packet_schema(
                self.num_envs, self.obs_dims, self.n_traj_envs, self.seq_length
            ),
            self.device,
        )
        self._act_buf = FlatDictBuffer(
            act_packet_schema(self.num_envs, self.action_dim, self.z_dim),
            self.device,
        )
        self._trans_buf = FlatDictBuffer(
            transition_packet_schema(
                self.num_envs,
                self.obs_dims,
                self.action_dim,
                self.z_dim,
                self.aux_reward_names,
            ),
            self.device,
        )

        self._reset_rollout_state(seed=seed)
        self.log_info(
            f"BFMZeroEnvWorker rank={self._rank}/{self._world_size} ready, "
            f"num_envs={self.num_envs}, n_traj={self.n_traj_envs}, "
            f"motions={self.env.motion_lib.num_motions}, sampler={sampler_type}"
        )
        return {
            "rank": self._rank,
            "num_envs": self.num_envs,
            "num_motions": self.env.motion_lib.num_motions,
        }

    @torch.no_grad()
    def _reset_traj_envs(self, traj_env_ids: torch.Tensor) -> None:
        assert self.env is not None and self.traj_motion_ids is not None
        assert self.traj_frame_ids is not None and self.traj_steps is not None
        n = int(traj_env_ids.numel())
        if n == 0:
            return
        mlib = self.env.motion_lib
    @torch.no_grad()
    def _resample_traj_context(self, traj_env_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Resample reference trajectory indices without teleporting physical state (UFO-aligned)."""
        assert self.env is not None
        assert self.traj_motion_ids is not None
        assert self.traj_frame_ids is not None and self.traj_steps is not None
        mlib = self.env.motion_lib
        n = int(traj_env_ids.numel())
        m_ids, f_ids = self.env.reset_sampler.sample(n, generator=self.env._rng)
        max_start = (mlib.lengths[m_ids] - 2).clamp_min(0)
        f_ids = torch.minimum(f_ids, max_start)
        self.traj_motion_ids[traj_env_ids] = m_ids
        self.traj_frame_ids[traj_env_ids] = f_ids
        self.traj_steps[traj_env_ids] = 0
        return m_ids, f_ids

    @torch.no_grad()
    def _reset_traj_envs(self, traj_env_ids: torch.Tensor) -> None:
        m_ids, f_ids = self._resample_traj_context(traj_env_ids)
        assert self.env is not None
        self.env.reset_envs(
            traj_env_ids,
            fixed_motion_ids=m_ids,
            fixed_frame_offsets=f_ids,
        )

    @torch.no_grad()
    def _build_ref_priv_window(
        self, motion_ids: torch.Tensor, frame_ids: torch.Tensor
    ) -> torch.Tensor:
        assert self.env is not None and self.device is not None
        mlib = self.env.motion_lib
        n = int(motion_ids.numel())
        max_f = (mlib.lengths[motion_ids] - 1).unsqueeze(1)
        offsets = torch.arange(
            1, self.seq_length + 1, dtype=torch.long, device=self.device
        )
        win_frames = torch.minimum(frame_ids.unsqueeze(1) + offsets.unsqueeze(0), max_f)
        flat_m = motion_ids.unsqueeze(1).expand(-1, self.seq_length).reshape(-1)
        flat_f = win_frames.reshape(-1)
        ref_batch = mlib.get_frame_batch(flat_m, flat_f)
        ref_obs = mlib.build_reference_observations(
            ref_batch,
            ang_vel_scale=self.env.ang_vel_scale,
            dof_vel_scale=self.env.dof_vel_scale,
        )
        return ref_obs["privileged_state"].view(n, self.seq_length, -1)

    @torch.no_grad()
    def _reset_rollout_state(self, seed: int | None = None) -> None:
        assert self.env is not None and self.steps_since_z_sample is not None
        assert self.need_new_z is not None
        self.current_obs, _ = self.env.reset(seed=seed)
        self.steps_since_z_sample.zero_()
        self.need_new_z.fill_(True)
        if self._prev_env_reset is None:
            self._prev_env_reset = torch.ones(
                self.num_envs, dtype=torch.bool, device=self.device
            )
        else:
            self._prev_env_reset.fill_(True)
        if self.n_traj_envs > 0:
            all_traj = torch.arange(
                self.n_traj_envs, dtype=torch.long, device=self.device
            )
            if self.reset_traj_on_switch:
                self._reset_traj_envs(all_traj)
                self.current_obs = self.env._compute_observations(add_noise=True)
            else:
                self._resample_traj_context(all_traj)
            self.need_new_z[: self.n_traj_envs] = False

    def set_local_env_steps(self, steps: int) -> None:
        self.local_env_steps = int(steps)

    @Worker.timer("collect")
    @torch.no_grad()
    def collect(self, num_steps: int) -> dict[str, float]:
        """Run ``num_steps`` control steps exchanging flat GPU buffers 1:1."""
        assert self.env is not None and self.current_obs is not None
        assert self._obs_buf is not None and self._act_buf is not None
        assert self._trans_buf is not None and self.steps_since_z_sample is not None
        assert self.need_new_z is not None

        rollout_group = self.cfg.rollout.group_name
        actor_group = self.cfg.actor.group_name
        rank = self._rank
        mlib = self.env.motion_lib
        n_t = self.n_traj_envs

        term_count = 0
        trunc_count = 0
        root_h_sum = 0.0
        upright_sum = 0.0

        for _ in range(num_steps):
            obs_payload: dict[str, torch.Tensor] = {
                "state": self.current_obs["state"],
                "last_action": self.current_obs["last_action"],
                "history_actor": self.current_obs["history_actor"],
                "need_new_z": self.need_new_z,
            }
            if n_t > 0:
                assert self.traj_motion_ids is not None
                assert self.traj_frame_ids is not None
                obs_payload["ref_priv_obs"] = self._build_ref_priv_window(
                    self.traj_motion_ids, self.traj_frame_ids
                )
            self._obs_buf.pack(obs_payload)
            self._sync_stream()
            self.send_tensor(self._obs_buf.buffer, rollout_group, rank)
            self.recv_tensor(self._act_buf.buffer, rollout_group, rank)

            action = self._act_buf.views["action"]
            z = self._act_buf.views["z"]
            pre_obs = self.current_obs

            next_obs, _, terminated, truncated, info = self.env.step(action)

            assert self._prev_env_reset is not None
            trans_payload: dict[str, torch.Tensor] = {
                "action": action,
                "z": z,
                "terminated": terminated,
                "reset_mask": self._prev_env_reset,
            }
            term_obs = info["terminal_obs"]
            for key in self.obs_dims:
                trans_payload[f"obs_{key}"] = pre_obs[key]
                trans_payload[f"next_obs_{key}"] = term_obs[key]
            aux_map = info["aux_rewards"]
            for name in self.aux_reward_names:
                trans_payload[f"aux_{name}"] = aux_map[name]
            self._trans_buf.pack(trans_payload)
            self._sync_stream()
            self.send_tensor(self._trans_buf.buffer, actor_group, rank)

            self.current_obs = next_obs
            self._prev_env_reset = terminated | truncated
            self.steps_since_z_sample += 1
            self.local_env_steps += self.num_envs

            term_count += int(terminated.sum().item())
            trunc_count += int(truncated.sum().item())
            root_h_sum += float(info["root_height_mean"].item())
            upright_sum += float(info["upright_mean"].item())

            if n_t > 0:
                assert self.traj_motion_ids is not None
                assert self.traj_frame_ids is not None and self.traj_steps is not None
                next_ref_f = torch.minimum(
                    self.traj_frame_ids + 1, mlib.lengths[self.traj_motion_ids] - 1
                )
                ref_dof = mlib.get_frame_batch(self.traj_motion_ids, next_ref_f).dof_pos
                q_now = self.env.robot.data.joint_pos[:n_t]
                joint_mae = torch.nan_to_num(
                    (q_now - ref_dof).abs().mean(dim=-1), nan=5.0, posinf=5.0, neginf=5.0
                )
                track_score = torch.exp(-2.0 * joint_mae)

                self.traj_frame_ids += 1
                self.traj_steps += 1
                clip_end = self.traj_frame_ids >= (mlib.lengths[self.traj_motion_ids] - 1)
                timed_out = self.traj_steps >= self.traj_max_length
                self.env.reset_sampler.record_feedback(
                    motion_ids=self.traj_motion_ids,
                    frame_ids=next_ref_f,
                    rewards=track_score,
                    failed=terminated[:n_t],
                    clip_end=clip_end,
                    timed_out=timed_out,
                )
                traj_done = terminated[:n_t] | truncated[:n_t] | timed_out | clip_end
                if traj_done.any():
                    reset_idx = torch.nonzero(traj_done, as_tuple=False).squeeze(-1)
                    if self.reset_traj_on_switch:
                        self._reset_traj_envs(reset_idx)
                        self._prev_env_reset[reset_idx] = True
                        self.current_obs = self.env._compute_observations(add_noise=True)
                    else:
                        # UFO-aligned: switch tracking_z in-place without teleporting physical state.
                        self._resample_traj_context(reset_idx)

            self.need_new_z.fill_(False)
            if n_t < self.num_envs:
                non_traj_need = (
                    terminated[n_t:]
                    | truncated[n_t:]
                    | (self.steps_since_z_sample[n_t:] >= self.z_resample_steps)
                )
                self.need_new_z[n_t:] = non_traj_need
                if non_traj_need.any():
                    reset_z_idx = torch.nonzero(non_traj_need, as_tuple=False).squeeze(-1) + n_t
                    self.steps_since_z_sample[reset_z_idx] = 0

        total_env_steps = max(1, num_steps * self.num_envs)
        return {
            "env/terminated_rate": term_count / total_env_steps,
            "env/truncated_rate": trunc_count / total_env_steps,
            "env/root_height_mean": root_h_sum / max(1, num_steps),
            "env/upright_mean": upright_sum / max(1, num_steps),
            "env/local_env_steps": float(self.local_env_steps),
        }

    @Worker.timer("evaluate_tracking")
    @torch.no_grad()
    def evaluate_tracking(
        self,
        num_episodes: int = 16,
        max_steps: int = 100,
    ) -> dict[str, float]:
        """Zero-shot motion-tracking evaluation collaborating 1:1 with Rollout."""
        assert self.env is not None and self.device is not None
        mlib = self.env.motion_lib
        eval_n = min(int(num_episodes), self.num_envs)
        buf_key = (eval_n, self.seq_length)
        if self._eval_buf_key != buf_key:
            self._eval_obs_buf = FlatDictBuffer(
                eval_obs_packet_schema(eval_n, self.obs_dims, self.seq_length),
                self.device,
            )
            self._eval_act_buf = torch.empty(
                (eval_n, self.action_dim), dtype=torch.float32, device=self.device
            )
            self._eval_buf_key = buf_key
        assert self._eval_obs_buf is not None and self._eval_act_buf is not None

        motion_ids = (
            torch.arange(eval_n, dtype=torch.long, device=self.device) % mlib.num_motions
        )
        frame_offsets = torch.zeros(eval_n, dtype=torch.long, device=self.device)
        env_ids = torch.arange(eval_n, dtype=torch.long, device=self.device)
        self.env.reset_envs(
            env_ids,
            fixed_motion_ids=motion_ids,
            fixed_frame_offsets=frame_offsets,
        )
        obs = self.env._compute_observations(add_noise=False)
        alive = torch.ones(eval_n, dtype=torch.bool, device=self.device)
        survival = torch.zeros(eval_n, dtype=torch.float32, device=self.device)
        joint_mae_sum = torch.zeros(eval_n, dtype=torch.float32, device=self.device)
        steps_counted = torch.zeros(eval_n, dtype=torch.float32, device=self.device)

        rollout_group = self.cfg.rollout.group_name
        rank = self._rank
        full_act = torch.zeros(
            (self.num_envs, self.action_dim), dtype=torch.float32, device=self.device
        )

        prev_auto_reset = self.env.auto_reset
        self.env.auto_reset = False
        try:
            for t in range(max_steps):
                cur_frames = frame_offsets + t
                ref_priv_win = self._build_ref_priv_window(motion_ids, cur_frames)
                self._eval_obs_buf.pack(
                    {
                        "state": obs["state"][:eval_n],
                        "last_action": obs["last_action"][:eval_n],
                        "history_actor": obs["history_actor"][:eval_n],
                        "ref_priv_obs": ref_priv_win,
                    }
                )
                self._sync_stream()
                self.send_tensor(self._eval_obs_buf.buffer, rollout_group, rank)
                self.recv_tensor(self._eval_act_buf, rollout_group, rank)

                full_act.zero_()
                full_act[:eval_n] = self._eval_act_buf
                obs, _, terminated, truncated, _ = self.env.step(full_act)
                obs = self.env._compute_observations(add_noise=False)

                ref_f_next = (cur_frames + 1).clamp_max(mlib.lengths[motion_ids] - 1)
                ref_dof = mlib.get_frame_batch(motion_ids, ref_f_next).dof_pos
                q_now = self.env.robot.data.joint_pos[:eval_n]
                finite_q = torch.isfinite(q_now).all(dim=-1)
                valid_step = alive & finite_q & ~terminated[:eval_n]
                safe_mae = torch.nan_to_num(
                    (q_now - ref_dof).abs().mean(dim=-1), nan=0.0, posinf=0.0, neginf=0.0
                )
                joint_mae_sum += torch.where(
                    valid_step, safe_mae, torch.zeros_like(safe_mae)
                )
                steps_counted += valid_step.float()
                alive = alive & finite_q & ~terminated[:eval_n] & ~truncated[:eval_n]
                survival += alive.float()
        finally:
            self.env.auto_reset = prev_auto_reset
            self._reset_rollout_state()

        mean_mae = (joint_mae_sum / steps_counted.clamp_min(1.0)).mean().item()
        mean_surv = survival.mean().item()
        return {
            "eval/tracking_joint_mae_rad": float(mean_mae),
            "eval/tracking_survival_steps": float(mean_surv),
            "eval/tracking_alive_rate": float(alive.float().mean().item()),
        }

    def save_checkpoint(self, save_dir: str) -> None:
        assert self.env is not None
        root = Path(save_dir)
        root.mkdir(parents=True, exist_ok=True)
        path = root / _ENV_STATE_FILE.format(rank=self._rank)
        tmp = path.with_suffix(".pt.tmp")
        state = {
            "env": self.env.state_dict(),
            "local_env_steps": int(self.local_env_steps),
        }
        torch.save(state, tmp)
        tmp.replace(path)

    def load_checkpoint(self, load_dir: str) -> None:
        assert self.env is not None
        root = Path(load_dir)
        path = root / _ENV_STATE_FILE.format(rank=self._rank)
        if not path.is_file():
            fallback = root / _ENV_STATE_FILE.format(rank=0)
            if not fallback.is_file():
                # Backward-compatible resume from legacy single-worker v6 checkpoints.
                self.log_info(
                    f"No env checkpoint found in {root}; keeping fresh env & reset sampler state."
                )
                return
            path = fallback
        state = torch.load(path, map_location="cpu", weights_only=False)
        if "env" in state:
            self.env.load_state_dict(state["env"])
        if "local_env_steps" in state:
            self.local_env_steps = int(state["local_env_steps"])

    def shutdown(self) -> None:
        if self.env is not None:
            self.env.close()
        if dist.is_initialized():
            dist.destroy_process_group()
