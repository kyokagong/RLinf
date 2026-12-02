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

"""Rollout worker serving BFM-Zero latent encoding and action inference 1:1."""

from __future__ import annotations

from typing import Any

import torch
from omegaconf import DictConfig

from rlinf.envs.sim.mjlab.motion_lib import build_q1_motion_lib
from rlinf.models import get_model
from rlinf.models.embodiment.bfm_zero import (
    BFMZeroPolicy,
    FlatDictBuffer,
    FlatTensorPacker,
    act_packet_schema,
    eval_obs_packet_schema,
    obs_packet_schema,
    sync_param_names,
)
from rlinf.scheduler import Worker


class BFMZeroRolloutWorker(Worker):
    """Inference-only BFM-Zero policy worker paired 1:1 with Env and Actor ranks.

    Holds ``actor``, ``backward_map``, and ``obs_normalizer`` weights synced
    directly from the same-rank actor, computes time-varying tracking latents
    ``z_t = project(mean_k B(s_ref_{t+k}))`` and resampled unsupervised latents,
    and returns ``(action, z)`` over a single flat GPU buffer per step.
    """

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.device: torch.device | None = None
        self.policy: BFMZeroPolicy | None = None
        self._sync_packer: FlatTensorPacker | None = None

        self.num_envs = int(cfg.env.train.total_num_envs) // self._world_size
        self.obs_dims = {k: int(v) for k, v in cfg.actor.model.obs_dims.items()}
        self.action_dim = int(cfg.actor.model.action_dim)
        self.z_dim = int(cfg.actor.model.z_dim)

        alg = cfg.algorithm
        traj_ratio = float(alg.get("rollout_expert_traj_ratio", 0.5))
        self.n_traj_envs = max(
            0, min(self.num_envs, int(round(self.num_envs * traj_ratio)))
        )
        self.seq_length = max(1, int(alg.get("seq_length", 8)))
        self.expert_z_ratio = float(alg.get("rollout_expert_z_ratio", 0.5))
        self.stddev_clip = float(alg.get("stddev_clip", 0.3))
        self.z_pool_size = int(alg.get("rollout_z_pool_size", 1024))

        self.current_z: torch.Tensor | None = None
        self._expert_priv_obs: torch.Tensor | None = None
        self._expert_sample_probs: torch.Tensor | None = None
        self._z_pool: torch.Tensor | None = None
        self._z_pool_valid: torch.Tensor | None = None

        self._obs_buf: FlatDictBuffer | None = None
        self._act_buf: FlatDictBuffer | None = None
        self._eval_obs_buf: FlatDictBuffer | None = None
        self._eval_act_buf: torch.Tensor | None = None
        self._eval_buf_key: tuple[int, int] | None = None
        self.version = 0

    def _sync_stream(self) -> None:
        if self.torch_platform is not None and self.torch_platform.is_available():
            self.torch_platform.current_stream().synchronize()

    def _load_expert_priv_pool(self) -> None:
        assert self.device is not None
        env_cfg = self.cfg.env.train
        init_params = env_cfg.get("init_params", {}) or {}
        ang_vel_scale = float(init_params.get("ang_vel_scale", 0.25))
        dof_vel_scale = float(init_params.get("dof_vel_scale", 0.05))
        mlib = build_q1_motion_lib(env_cfg, self.device)

        priv_list: list[torch.Tensor] = []
        weight_list: list[torch.Tensor] = []
        for m_id in range(mlib.num_motions):
            length = int(mlib.lengths[m_id].item())
            if length < 2:
                continue
            m_ids = torch.full((length,), m_id, dtype=torch.long, device=self.device)
            f_ids = torch.arange(length, dtype=torch.long, device=self.device)
            ref_batch = mlib.get_frame_batch(m_ids, f_ids)
            ref_obs = mlib.build_reference_observations(
                ref_batch, ang_vel_scale=ang_vel_scale, dof_vel_scale=dof_vel_scale
            )
            priv_list.append(ref_obs["privileged_state"][1:])
            n_pairs = length - 1
            per_w = float(mlib.clip_probs[m_id].item()) / max(1, n_pairs)
            weight_list.append(
                torch.full((n_pairs,), per_w, dtype=torch.float32, device=self.device)
            )
        self._expert_priv_obs = torch.cat(priv_list, dim=0)
        weights = torch.cat(weight_list, dim=0)
        self._expert_sample_probs = weights / weights.sum().clamp_min(1e-12)

    def init_worker(self) -> dict[str, Any]:
        if self.torch_platform.is_available():
            self.torch_platform.set_device(0)
            self.device = torch.device("cuda:0")
            torch.set_float32_matmul_precision("high")
        else:
            self.device = torch.device("cpu")

        seed = int(self.cfg.actor.get("seed", 42)) + 1000 + self._rank
        torch.manual_seed(seed)
        if self.torch_platform.is_available():
            self.torch_platform.manual_seed_all(seed)

        policy = get_model(self.cfg.actor.model)
        if not isinstance(policy, BFMZeroPolicy):
            raise TypeError(
                f"BFMZeroRolloutWorker requires BFMZeroPolicy, got {type(policy).__name__}."
            )
        self.policy = policy.to(self.device)
        self.policy.eval()

        sync_names = sync_param_names(self.policy)
        self._sync_packer = FlatTensorPacker(self.policy, sync_names, device=self.device)
        self._z_pool = torch.zeros(
            (self.z_pool_size, self.z_dim), dtype=torch.float32, device=self.device
        )
        self._z_pool_valid = torch.zeros(1, dtype=torch.int64, device=self.device)

        self._load_expert_priv_pool()
        self.current_z = self.policy.sample_z(self.num_envs, device=self.device)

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
        self.log_info(
            f"BFMZeroRolloutWorker rank={self._rank}/{self._world_size} ready, "
            f"sync_bytes={self._sync_packer.buffer.numel()}, "
            f"expert_priv={self._expert_priv_obs.shape[0]}"
        )
        return {
            "rank": self._rank,
            "sync_bytes": int(self._sync_packer.buffer.numel()),
        }

    @torch.no_grad()
    def _sample_unsupervised_z(self, n: int) -> torch.Tensor:
        assert self.policy is not None and self.device is not None
        assert self._expert_priv_obs is not None and self._expert_sample_probs is not None
        assert self._z_pool is not None and self._z_pool_valid is not None

        z = self.policy.sample_z(n, device=self.device)
        n_exp = int(round(n * self.expert_z_ratio))
        if n_exp > 0:
            idx = torch.multinomial(
                self._expert_sample_probs, num_samples=n_exp, replacement=True
            )
            z[:n_exp] = self.policy.encode_backward(
                {"privileged_state": self._expert_priv_obs[idx]}
            )
        if int(self._z_pool_valid.item()) > 0 and n > n_exp:
            rem = n - n_exp
            half_rem = rem // 2
            if half_rem > 0:
                pool_idx = torch.randint(
                    0, self.z_pool_size, (half_rem,), device=self.device
                )
                z[n_exp : n_exp + half_rem] = self._z_pool[pool_idx]
        return z

    @torch.no_grad()
    def _encode_ref_window(self, ref_priv_win: torch.Tensor) -> torch.Tensor:
        assert self.policy is not None
        n, seq_len, dim = ref_priv_win.shape
        flat_obs = {"privileged_state": ref_priv_win.reshape(n * seq_len, dim)}
        b_flat = self.policy.backward_map(
            self.policy.normalize_obs_eval(flat_obs)
        ).float()
        return self.policy.project_z(b_flat.view(n, seq_len, -1).mean(dim=1))

    @Worker.timer("sync_model_from_actor")
    @torch.no_grad()
    def sync_model_from_actor(self) -> int:
        """Receive flat weights (actor, backward_map, obs_normalizer) and z_pool 1:1."""
        assert self._sync_packer is not None
        assert self._z_pool is not None and self._z_pool_valid is not None
        actor_group = self.cfg.actor.group_name
        rank = self._rank
        self.recv_tensor(self._sync_packer.buffer, actor_group, rank)
        self._sync_packer.unpack()
        self.recv_tensor(self._z_pool, actor_group, rank)
        self.recv_tensor(self._z_pool_valid, actor_group, rank)
        self.version += 1
        return self.version

    @Worker.timer("serve")
    @torch.no_grad()
    def serve(self, num_steps: int, warmup: bool = False) -> None:
        """Answer ``num_steps`` control steps for the same-rank EnvWorker."""
        assert self.policy is not None and self.current_z is not None
        assert self._obs_buf is not None and self._act_buf is not None
        env_group = self.cfg.env.group_name
        rank = self._rank
        views = self._obs_buf.views
        n_t = self.n_traj_envs

        for _ in range(num_steps):
            self.recv_tensor(self._obs_buf.buffer, env_group, rank)
            if n_t > 0:
                self.current_z[:n_t] = self._encode_ref_window(views["ref_priv_obs"])
            if n_t < self.num_envs:
                need = views["need_new_z"][n_t:]
                if need.any():
                    idx = torch.nonzero(need, as_tuple=False).squeeze(-1) + n_t
                    self.current_z[idx] = self._sample_unsupervised_z(int(idx.numel()))

            if warmup:
                action = (
                    torch.rand(
                        (self.num_envs, self.action_dim),
                        dtype=torch.float32,
                        device=self.device,
                    )
                    * 2.0
                    - 1.0
                )
            else:
                obs_dict = {
                    "state": views["state"],
                    "last_action": views["last_action"],
                    "history_actor": views["history_actor"],
                }
                action = self.policy.act(
                    obs_dict,
                    self.current_z,
                    deterministic=False,
                    stddev_clip=self.stddev_clip,
                )

            self._act_buf.pack({"action": action, "z": self.current_z})
            self._sync_stream()
            self.send_tensor(self._act_buf.buffer, env_group, rank)

    @Worker.timer("serve_eval")
    @torch.no_grad()
    def serve_eval(self, num_episodes: int = 16, max_steps: int = 100) -> None:
        """Serve deterministic tracking actions for ``Env.evaluate_tracking``."""
        assert self.policy is not None and self.device is not None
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

        env_group = self.cfg.env.group_name
        rank = self._rank
        views = self._eval_obs_buf.views

        for _ in range(max_steps):
            self.recv_tensor(self._eval_obs_buf.buffer, env_group, rank)
            z_eval = self._encode_ref_window(views["ref_priv_obs"])
            obs_dict = {
                "state": views["state"],
                "last_action": views["last_action"],
                "history_actor": views["history_actor"],
            }
            act = self.policy.act(obs_dict, z_eval, deterministic=True)
            self._eval_act_buf.copy_(act)
            self._sync_stream()
            self.send_tensor(self._eval_act_buf, env_group, rank)

    def shutdown(self) -> None:
        return None
