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

"""Actor worker owning BFM-Zero training, GPU replay buffer, and 1:1 weight sync."""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from omegaconf import DictConfig

from rlinf.envs.sim.mjlab.motion_lib import build_q1_motion_lib
from rlinf.models import get_model
from rlinf.models.embodiment.bfm_zero import (
    BFMReplayBuffer,
    BFMReplayBuffer2D,
    BFMZeroPolicy,
    ExpertTrajectoryBuffer,
    FlatDictBuffer,
    FlatTensorPacker,
    sync_param_names,
    transition_packet_schema,
)
from rlinf.scheduler import Worker
from rlinf.workers.actor.bfm_zero_worker import BFMZeroTrainerCore


class BFMZeroFSDPActorWorker(Worker):
    """Decoupled BFM-Zero Actor worker (no_shard replicated DDP across ranks).

    Receives transitions over 1:1 GPU P2P buffers from the same-rank
    ``BFMZeroEnvWorker``, runs ``BFMZeroTrainerCore`` updates against the local
    GPU ``BFMReplayBuffer`` and ``ExpertTrajectoryBuffer``, and pushes updated
    inference weights (``actor``, ``backward_map``, ``obs_normalizer``) + a
    recent ``z_pool`` snapshot directly to ``BFMZeroRolloutWorker``.
    """

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.device: torch.device | None = None
        self.policy: BFMZeroPolicy | None = None
        self.trainer: BFMZeroTrainerCore | None = None
        self.replay_buffer: BFMReplayBuffer | BFMReplayBuffer2D | None = None
        self.expert_buffer: ExpertTrajectoryBuffer | None = None

        self.num_envs = int(cfg.env.train.total_num_envs) // self._world_size
        self.obs_dims = {k: int(v) for k, v in cfg.actor.model.obs_dims.items()}
        self.action_dim = int(cfg.actor.model.action_dim)
        self.z_dim = int(cfg.actor.model.z_dim)

        alg = cfg.algorithm
        self.aux_reward_names = tuple(
            sorted((alg.get("aux_reward_weights", {}) or {}).keys())
        )
        self.z_pool_size = int(alg.get("rollout_z_pool_size", 1024))

        self._trans_buf: FlatDictBuffer | None = None
        self._sync_packer: FlatTensorPacker | None = None
        self._z_pool: torch.Tensor | None = None
        self._z_pool_valid: torch.Tensor | None = None
        self.local_env_steps = 0

    def _sync_stream(self) -> None:
        if self.torch_platform is not None and self.torch_platform.is_available():
            self.torch_platform.current_stream().synchronize()

    def _init_distributed(self) -> None:
        if self._world_size > 1 and not dist.is_initialized():
            backend = "nccl" if self.torch_platform.is_available() else "gloo"
            dist.init_process_group(
                backend=backend,
                init_method="env://",
                rank=self._rank,
                world_size=self._world_size,
                timeout=timedelta(seconds=300),
            )

    def _build_expert_buffer(self) -> ExpertTrajectoryBuffer:
        assert self.device is not None
        env_cfg = self.cfg.env.train
        init_params = env_cfg.get("init_params", {}) or {}
        ang_vel_scale = float(init_params.get("ang_vel_scale", 0.25))
        dof_vel_scale = float(init_params.get("dof_vel_scale", 0.05))
        mlib = build_q1_motion_lib(env_cfg, self.device)

        obs_state_list: list[torch.Tensor] = []
        obs_priv_list: list[torch.Tensor] = []
        next_state_list: list[torch.Tensor] = []
        next_priv_list: list[torch.Tensor] = []
        weight_list: list[torch.Tensor] = []
        clip_lengths: list[int] = []

        for m_id in range(mlib.num_motions):
            length = int(mlib.lengths[m_id].item())
            if length < 2:
                continue
            m_ids = torch.full((length,), m_id, dtype=torch.long, device=self.device)
            f_ids = torch.arange(length, dtype=torch.long, device=self.device)
            ref_batch = mlib.get_frame_batch(m_ids, f_ids)
            ref_obs = mlib.build_reference_observations(
                ref_batch,
                ang_vel_scale=ang_vel_scale,
                dof_vel_scale=dof_vel_scale,
            )
            obs_state_list.append(ref_obs["state"][:-1])
            obs_priv_list.append(ref_obs["privileged_state"][:-1])
            next_state_list.append(ref_obs["state"][1:])
            next_priv_list.append(ref_obs["privileged_state"][1:])
            n_pairs = length - 1
            clip_lengths.append(n_pairs)
            per_frame_w = float(mlib.clip_probs[m_id].item()) / max(1, n_pairs)
            weight_list.append(
                torch.full(
                    (n_pairs,), per_frame_w, dtype=torch.float32, device=self.device
                )
            )

        obs = {
            "state": torch.cat(obs_state_list, dim=0),
            "privileged_state": torch.cat(obs_priv_list, dim=0),
        }
        next_obs = {
            "state": torch.cat(next_state_list, dim=0),
            "privileged_state": torch.cat(next_priv_list, dim=0),
        }
        return ExpertTrajectoryBuffer(
            obs=obs,
            next_obs=next_obs,
            device=self.device,
            sample_weights=torch.cat(weight_list, dim=0),
            clip_lengths=clip_lengths,
        )

    def init_worker(self) -> dict[str, Any]:
        self._init_distributed()
        if self.torch_platform.is_available():
            self.torch_platform.set_device(0)
            self.device = torch.device("cuda:0")
            torch.set_float32_matmul_precision("high")
        else:
            self.device = torch.device("cpu")

        seed = int(self.cfg.actor.get("seed", 42)) + self._rank
        torch.manual_seed(seed)
        if self.torch_platform.is_available():
            self.torch_platform.manual_seed_all(seed)

        policy = get_model(self.cfg.actor.model)
        if not isinstance(policy, BFMZeroPolicy):
            raise TypeError(
                f"BFMZeroFSDPActorWorker requires BFMZeroPolicy, got {type(policy).__name__}."
            )
        self.policy = policy.to(self.device)

        alg = self.cfg.algorithm
        optim = self.cfg.actor.optim
        self.trainer = BFMZeroTrainerCore(
            policy=self.policy,
            device=self.device,
            batch_size=int(self.cfg.actor.micro_batch_size),
            discount=float(alg.get("gamma", 0.98)),
            lr_actor=float(optim.get("lr", 1e-4)),
            lr_forward=float(optim.get("lr_forward", optim.get("lr", 1e-4))),
            lr_backward=float(optim.get("lr_backward", optim.get("lr", 1e-4))),
            lr_critic=float(optim.get("lr_critic", optim.get("lr", 1e-4))),
            lr_aux_critic=float(optim.get("lr_aux_critic", optim.get("lr", 1e-4))),
            lr_discriminator=float(
                optim.get("lr_discriminator", optim.get("lr", 1e-4))
            ),
            weight_decay=float(optim.get("weight_decay", 0.0)),
            weight_decay_discriminator=float(
                optim.get("weight_decay_discriminator", 1e-4)
            ),
            ortho_coef=float(alg.get("ortho_coef", 1.0)),
            q_loss_coef=float(alg.get("q_loss_coef", 0.0)),
            grad_penalty_discriminator=float(
                alg.get("grad_penalty_discriminator", 10.0)
            ),
            fb_pessimism_penalty=float(alg.get("fb_pessimism_penalty", 0.5)),
            critic_pessimism_penalty=float(alg.get("critic_pessimism_penalty", 0.5)),
            aux_critic_pessimism_penalty=float(
                alg.get("aux_critic_pessimism_penalty", 0.5)
            ),
            actor_pessimism_penalty=float(alg.get("actor_pessimism_penalty", 0.5)),
            reg_coeff=float(alg.get("reg_coeff", 0.05)),
            reg_coeff_aux=float(alg.get("reg_coeff_aux", 0.05)),
            scale_reg=bool(alg.get("scale_reg", True)),
            scale_reg_max=alg.get("scale_reg_max", 50.0),
            disc_obs_noise_std=float(alg.get("disc_obs_noise_std", 0.0)),
            fb_target_tau=float(alg.get("fb_target_tau", 0.005)),
            critic_target_tau=float(alg.get("critic_target_tau", 0.005)),
            relabel_ratio=float(alg.get("relabel_ratio", 0.8)),
            train_goal_ratio=float(alg.get("train_goal_ratio", 0.2)),
            expert_asm_ratio=float(alg.get("expert_asm_ratio", 0.5)),
            stddev_clip=float(alg.get("stddev_clip", 0.3)),
            clip_grad_norm=alg.get("clip_grad_norm", 10.0),
            z_buffer_size=int(alg.get("z_buffer_size", 10_000)),
            aux_reward_weights=dict(alg.get("aux_reward_weights", {})) or None,
            use_bf16_amp=bool(alg.get("use_bf16_amp", True)),
            distributed=self._world_size > 1,
            seq_length=int(alg.get("seq_length", 8)),
        )
        self.trainer.broadcast_state(src=0)

        self.expert_buffer = self._build_expert_buffer()
        replay_cfg = alg.get("replay_buffer", {}) or {}
        replay_capacity = int(replay_cfg.get("capacity_per_rank", 1_048_576))
        storage_dtype = (
            torch.bfloat16
            if str(replay_cfg.get("storage_dtype", "bfloat16")) == "bfloat16"
            else torch.float16
        )
        replay_layout = str(replay_cfg.get("layout", "1d")).strip().lower()
        replay_device_cfg = str(replay_cfg.get("device", "gpu")).strip().lower()
        replay_device = (
            torch.device("cpu") if replay_device_cfg == "cpu" else self.device
        )
        self._save_full_replay = bool(replay_cfg.get("save_full_replay", True))
        self._eval_replay_sample_size = int(
            replay_cfg.get("eval_replay_sample_size", 65536)
        )
        if replay_layout == "2d":
            num_steps = int(
                replay_cfg.get(
                    "num_steps", max(2, replay_capacity // max(1, self.num_envs))
                )
            )
            self.replay_buffer = BFMReplayBuffer2D(
                num_steps=num_steps,
                num_envs=self.num_envs,
                obs_dims=self.obs_dims,
                action_dim=self.action_dim,
                z_dim=self.z_dim,
                aux_reward_names=self.aux_reward_names,
                device=replay_device,
                storage_dtype=storage_dtype,
            )
            replay_capacity = self.replay_buffer.capacity
        else:
            self.replay_buffer = BFMReplayBuffer(
                capacity=replay_capacity,
                obs_dims=self.obs_dims,
                action_dim=self.action_dim,
                z_dim=self.z_dim,
                aux_reward_names=self.aux_reward_names,
                device=replay_device,
                storage_dtype=storage_dtype,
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
        sync_names = sync_param_names(self.policy)
        self._sync_packer = FlatTensorPacker(self.policy, sync_names, device=self.device)
        self._z_pool = torch.zeros(
            (self.z_pool_size, self.z_dim), dtype=torch.float32, device=self.device
        )
        self._z_pool_valid = torch.zeros(1, dtype=torch.int64, device=self.device)

        gpu_name = (
            self.torch_platform.get_device_name(0)
            if self.torch_platform.is_available()
            else "cpu"
        )
        self.log_info(
            f"BFMZeroFSDPActorWorker rank={self._rank}/{self._world_size} ready on {gpu_name}, "
            f"expert_transitions={len(self.expert_buffer)}, replay_cap={replay_capacity}, "
            f"sync_bytes={self._sync_packer.buffer.numel()}"
        )
        return {
            "rank": self._rank,
            "world_size": self._world_size,
            "expert_transitions": len(self.expert_buffer),
            "optimizer_steps": self.trainer.optimizer_steps,
        }

    @Worker.timer("ingest")
    @torch.no_grad()
    def ingest(self, num_steps: int) -> dict[str, float]:
        """Receive ``num_steps`` transition packets from same-rank EnvWorker."""
        assert self._trans_buf is not None and self.replay_buffer is not None
        env_group = self.cfg.env.group_name
        rank = self._rank
        views = self._trans_buf.views
        obs_keys = tuple(self.obs_dims.keys())
        aux_names = self.aux_reward_names

        for _ in range(num_steps):
            self.recv_tensor(self._trans_buf.buffer, env_group, rank)
            obs = {k: views[f"obs_{k}"] for k in obs_keys}
            next_obs = {k: views[f"next_obs_{k}"] for k in obs_keys}
            aux_rewards = {name: views[f"aux_{name}"] for name in aux_names}
            if isinstance(self.replay_buffer, BFMReplayBuffer2D):
                self.replay_buffer.add_batch(
                    obs=obs,
                    action=views["action"],
                    next_obs=next_obs,
                    terminated=views["terminated"],
                    z=views["z"],
                    aux_rewards=aux_rewards,
                    reset_mask=views["reset_mask"],
                )
            else:
                self.replay_buffer.add_batch(
                    obs=obs,
                    action=views["action"],
                    next_obs=next_obs,
                    terminated=views["terminated"],
                    z=views["z"],
                    aux_rewards=aux_rewards,
                )
            self.local_env_steps += self.num_envs

        out: dict[str, float] = {"env/replay_size": float(len(self.replay_buffer))}
        if isinstance(self.replay_buffer, BFMReplayBuffer2D):
            out["env/replay_valid_next_frac"] = self.replay_buffer.valid_next_fraction()
        return out

    @Worker.timer("update")
    def update(self, num_updates: int) -> dict[str, float]:
        """Run ``num_updates`` gradient steps against the local GPU replay buffer."""
        assert self.trainer is not None and self.replay_buffer is not None
        assert self.expert_buffer is not None
        if num_updates <= 0:
            return {"train/optimizer_steps": float(self.trainer.optimizer_steps)}

        agg: dict[str, float] = {}
        for _ in range(num_updates):
            step_m = self.trainer.update_step(self.replay_buffer, self.expert_buffer)
            for k, v in step_m.items():
                agg[k] = agg.get(k, 0.0) + v

        metrics: dict[str, float] = {}
        for k, v in agg.items():
            prefix = "" if "/" in k else "train/"
            metrics[f"{prefix}{k}"] = v / num_updates

        self.trainer.assert_finite()
        metrics["train/optimizer_steps"] = float(self.trainer.optimizer_steps)
        if self.torch_platform.is_available():
            metrics["sys/gpu_mem_alloc_mb"] = (
                self.torch_platform.memory_allocated(0) / (1024.0 * 1024.0)
            )
            metrics["sys/gpu_mem_peak_mb"] = (
                self.torch_platform.max_memory_allocated(0) / (1024.0 * 1024.0)
            )
        return metrics

    @Worker.timer("sync_model_to_rollout")
    @torch.no_grad()
    def sync_model_to_rollout(self) -> None:
        """Pack inference params/buffers and z_pool snapshot and send 1:1 to Rollout."""
        assert self._sync_packer is not None and self.trainer is not None
        assert self._z_pool is not None and self._z_pool_valid is not None
        rollout_group = self.cfg.rollout.group_name
        rank = self._rank

        self._sync_packer.pack()
        if len(self.trainer.z_buffer) >= self.z_pool_size:
            self._z_pool.copy_(self.trainer.z_buffer.sample(self.z_pool_size))
            self._z_pool_valid.fill_(1)
        else:
            self._z_pool_valid.fill_(0)
        self._sync_stream()
        self.send_tensor(self._sync_packer.buffer, rollout_group, rank)
        self.send_tensor(self._z_pool, rollout_group, rank)
        self.send_tensor(self._z_pool_valid, rollout_group, rank)

    def save_checkpoint(self, save_dir: str, step: int) -> dict[str, Any]:
        """Save full BFM-Zero state (rank 0 model/optimizers + per-rank replay shards)."""
        assert self.trainer is not None and self.replay_buffer is not None
        self.trainer.assert_finite()
        root = Path(save_dir)
        root.mkdir(parents=True, exist_ok=True)
        if self._rank == 0:
            state_path = root / "bfm_zero_state.pt"
            tmp = state_path.with_suffix(".pt.tmp")
            torch.save(self.trainer.state_dict(), tmp)
            tmp.replace(state_path)
            meta = {
                "step": int(step),
                "optimizer_steps": int(self.trainer.optimizer_steps),
                "world_size": self._world_size,
                "local_env_steps": int(self.local_env_steps),
                "global_env_steps": int(self.local_env_steps * self._world_size),
            }
            meta_path = root / "metadata.json"
            tmp_meta = meta_path.with_suffix(".json.tmp")
            tmp_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            tmp_meta.replace(meta_path)

        replay_path = root / f"replay_rank_{self._rank}.pt"
        if self._save_full_replay:
            self.replay_buffer.save(replay_path)
        elif self._rank == 0 and isinstance(self.replay_buffer, BFMReplayBuffer2D):
            # Keep a compact (~18 MB) rank-0 privileged_state sample for zero-shot reward eval.
            self.replay_buffer.save_eval_sample(
                replay_path, max_samples=self._eval_replay_sample_size
            )
        if self._world_size > 1 and dist.is_initialized():
            dist.barrier()
        return {
            "checkpoint_dir": str(root),
            "optimizer_steps": self.trainer.optimizer_steps,
        }

    def load_checkpoint(self, load_dir: str) -> dict[str, Any]:
        """Restore model, target nets, optimizers, ZBuffer, and per-rank ReplayBuffer."""
        assert self.trainer is not None and self.replay_buffer is not None
        root = Path(load_dir)
        state = torch.load(
            root / "bfm_zero_state.pt", map_location=self.device, weights_only=False
        )
        self.trainer.load_state_dict(state)
        replay_path = root / f"replay_rank_{self._rank}.pt"
        if replay_path.is_file():
            self.replay_buffer.load(replay_path)
        loaded_step = 0
        meta_path = root / "metadata.json"
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self.local_env_steps = int(meta.get("local_env_steps", 0))
            loaded_step = int(meta.get("step", 0))
        self.log_info(
            f"Loaded BFM-Zero checkpoint from {root} "
            f"(step={loaded_step}, optimizer_steps={self.trainer.optimizer_steps}, "
            f"replay={len(self.replay_buffer)})"
        )
        return {
            "step": loaded_step,
            "optimizer_steps": self.trainer.optimizer_steps,
            "local_env_steps": self.local_env_steps,
            "replay_size": len(self.replay_buffer),
        }

    def shutdown(self) -> None:
        if dist.is_initialized():
            dist.destroy_process_group()
