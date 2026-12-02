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

"""BFM-Zero (FB-CPR-Aux) BasePolicy implementation for RLinf."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F
from omegaconf import DictConfig
from torch import nn

from rlinf.models.embodiment.base_policy import BasePolicy, ForwardType

from .networks import (
    BackwardMap,
    ConditionalActor,
    DictObsNormalizer,
    Discriminator,
    ParallelDualStreamNet,
    ScalarNormalizer,
    SharedCritic,
    orthogonal_init,
)


class BFMZeroPolicy(nn.Module, BasePolicy):
    """Forward-Backward Conditional Policy Regularization with Auxiliary Critic (BFM-Zero).

    Bundles actor, forward map, backward map, discriminator, critic(s), and
    online observation / auxiliary-reward normalizers under RLinf's ``BasePolicy``
    contract.
    """

    def __init__(
        self,
        obs_dims: Mapping[str, int],
        action_dim: int,
        z_dim: int = 256,
        actor_obs_keys: Sequence[str] = ("state", "last_action", "history_actor"),
        critic_obs_keys: Sequence[str] = ("privileged_state",),
        backward_obs_keys: Sequence[str] = ("privileged_state",),
        discriminator_obs_keys: Sequence[str] = ("privileged_state",),
        num_parallel: int = 2,
        shared_critic: bool = True,
        embed_dim: int = 256,
        hidden_dim: int = 512,
        backward_hidden_dim: int = 256,
        num_blocks: int = 2,
        actor_num_blocks: int | None = None,
        forward_num_blocks: int | None = None,
        critic_num_blocks: int | None = None,
        backward_num_blocks: int | None = None,
        discriminator_num_blocks: int | None = None,
        actor_std: float = 0.2,
        norm_z: bool = True,
        obs_clip: float = 10.0,
    ) -> None:
        super().__init__()
        self.obs_dims = {k: int(v) for k, v in obs_dims.items()}
        self.action_dim = int(action_dim)
        self.z_dim = int(z_dim)
        self.actor_obs_keys = tuple(actor_obs_keys)
        self.critic_obs_keys = tuple(critic_obs_keys)
        self.backward_obs_keys = tuple(backward_obs_keys)
        self.discriminator_obs_keys = tuple(discriminator_obs_keys)
        self.num_parallel = int(num_parallel)
        self.shared_critic = bool(shared_critic)
        self.actor_std = float(actor_std)
        self.norm_z = bool(norm_z)

        n_actor = int(num_blocks if actor_num_blocks is None else actor_num_blocks)
        n_forward = int(num_blocks if forward_num_blocks is None else forward_num_blocks)
        n_critic = int(num_blocks if critic_num_blocks is None else critic_num_blocks)
        n_backward = int(num_blocks if backward_num_blocks is None else backward_num_blocks)
        n_disc = int(num_blocks if discriminator_num_blocks is None else discriminator_num_blocks)

        self.obs_normalizer = DictObsNormalizer(self.obs_dims, clip=obs_clip)
        self.aux_reward_normalizer = ScalarNormalizer(clip=obs_clip)

        self.backward_map = BackwardMap(
            obs_dims=self.obs_dims,
            obs_keys=self.backward_obs_keys,
            z_dim=self.z_dim,
            hidden_dim=backward_hidden_dim,
            num_blocks=n_backward,
            norm_z=self.norm_z,
        )
        self.forward_map = ParallelDualStreamNet(
            obs_dims=self.obs_dims,
            obs_keys=self.critic_obs_keys,
            z_dim=self.z_dim,
            action_dim=self.action_dim,
            out_dim=self.z_dim,
            num_parallel=self.num_parallel,
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            num_blocks=n_forward,
        )
        self.actor = ConditionalActor(
            obs_dims=self.obs_dims,
            obs_keys=self.actor_obs_keys,
            z_dim=self.z_dim,
            action_dim=self.action_dim,
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            num_blocks=n_actor,
        )
        self.discriminator = Discriminator(
            obs_dims=self.obs_dims,
            obs_keys=self.discriminator_obs_keys,
            z_dim=self.z_dim,
            hidden_dim=hidden_dim,
            num_blocks=n_disc,
        )
        if self.shared_critic:
            self.critic: nn.Module = SharedCritic(
                obs_dims=self.obs_dims,
                obs_keys=self.critic_obs_keys,
                z_dim=self.z_dim,
                action_dim=self.action_dim,
                num_parallel=self.num_parallel,
                embed_dim=embed_dim,
                hidden_dim=hidden_dim,
                num_blocks=n_critic,
            )
            self.aux_critic: nn.Module | None = None
        else:
            self.critic = ParallelDualStreamNet(
                obs_dims=self.obs_dims,
                obs_keys=self.critic_obs_keys,
                z_dim=self.z_dim,
                action_dim=self.action_dim,
                out_dim=1,
                num_parallel=self.num_parallel,
                embed_dim=embed_dim,
                hidden_dim=hidden_dim,
                num_blocks=n_critic,
            )
            self.aux_critic = ParallelDualStreamNet(
                obs_dims=self.obs_dims,
                obs_keys=self.critic_obs_keys,
                z_dim=self.z_dim,
                action_dim=self.action_dim,
                out_dim=1,
                num_parallel=self.num_parallel,
                embed_dim=embed_dim,
                hidden_dim=hidden_dim,
                num_blocks=n_critic,
            )

        self.apply(orthogonal_init)

    def project_z(self, z: torch.Tensor) -> torch.Tensor:
        if self.norm_z:
            return math.sqrt(self.z_dim) * F.normalize(z, dim=-1)
        return z

    def sample_z(
        self,
        batch_size: int,
        device: str | torch.device,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        z = torch.randn(
            (batch_size, self.z_dim),
            dtype=torch.float32,
            device=device,
            generator=generator,
        )
        return self.project_z(z)

    @torch.no_grad()
    def normalize_obs_eval(
        self, obs: Mapping[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        was_training = self.obs_normalizer.training
        self.obs_normalizer.eval()
        try:
            return self.obs_normalizer(obs)
        finally:
            self.obs_normalizer.train(was_training)

    @torch.no_grad()
    def encode_backward(self, obs: Mapping[str, torch.Tensor]) -> torch.Tensor:
        device = next(self.parameters()).device
        obs_dev = {
            k: v.to(device) if isinstance(v, torch.Tensor) else torch.as_tensor(v, device=device)
            for k, v in obs.items()
        }
        return self.project_z(self.backward_map(self.normalize_obs_eval(obs_dev)))

    @torch.no_grad()
    def act(
        self,
        obs: Mapping[str, torch.Tensor],
        z: torch.Tensor,
        deterministic: bool = False,
        stddev_clip: float | None = 0.3,
    ) -> torch.Tensor:
        norm_obs = self.normalize_obs_eval(obs)
        dist = self.actor(norm_obs, z, self.actor_std)
        if deterministic:
            return dist.mean.float()
        return dist.sample(clip=stddev_clip).float()

    @torch.no_grad()
    def tracking_inference(self, ref_obs: Mapping[str, torch.Tensor]) -> torch.Tensor:
        return self.encode_backward(ref_obs)

    @torch.no_grad()
    def goal_inference(self, goal_obs: Mapping[str, torch.Tensor]) -> torch.Tensor:
        return self.encode_backward(goal_obs)

    @torch.no_grad()
    def reward_inference(
        self,
        next_obs: Mapping[str, torch.Tensor],
        reward: torch.Tensor,
        batch_size: int = 8192,
        temperature: float | None = 10.0,
    ) -> torch.Tensor:
        """Zero-shot reward inference z = project(E[w(r) * r * B(s')])."""
        reward = reward.reshape(-1, 1).float()
        weights = (
            F.softmax(temperature * reward, dim=0)
            if temperature is not None
            else torch.ones_like(reward) / max(1, reward.shape[0])
        )
        wr = reward * weights
        device = next(self.parameters()).device
        n = reward.shape[0]
        z_acc = torch.zeros((1, self.z_dim), dtype=torch.float32, device=device)
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            obs_slice = {k: v[start:end].to(device) for k, v in next_obs.items()}
            b_slice = self.encode_backward(obs_slice)
            z_acc = z_acc + torch.matmul(wr[start:end].to(device).T, b_slice)
        return self.project_z(z_acc)

    def default_forward(
        self,
        obs: Mapping[str, torch.Tensor],
        z: torch.Tensor,
        std: float | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        dist = self.actor(obs, z, self.actor_std if std is None else float(std))
        return {"mean": dist.mean, "dist": dist}

    def forward(
        self,
        forward_type: ForwardType = ForwardType.DEFAULT,
        **kwargs: Any,
    ) -> dict[str, Any]:
        if forward_type == ForwardType.DEFAULT:
            return self.default_forward(**kwargs)
        raise NotImplementedError(f"Unsupported forward_type for BFMZeroPolicy: {forward_type}")

    def predict_action_batch(
        self,
        env_obs: dict[str, Any],
        mode: str = "train",
        **kwargs: Any,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        device = next(self.parameters()).device
        obs = {
            k: v.to(device) if isinstance(v, torch.Tensor) else torch.as_tensor(v, device=device)
            for k, v in env_obs.items()
            if k in self.obs_dims
        }
        z = env_obs["z"].to(device)
        actions = self.act(obs, z, deterministic=(mode == "eval"))
        return actions, {"z": z}


def get_model(cfg: DictConfig, torch_dtype: torch.dtype | None = None) -> BFMZeroPolicy:
    """Build BFMZeroPolicy from RLinf Hydra ``actor.model`` config."""
    obs_dims = dict(cfg.obs_dims)
    model = BFMZeroPolicy(
        obs_dims=obs_dims,
        action_dim=int(cfg.action_dim),
        z_dim=int(cfg.get("z_dim", 256)),
        actor_obs_keys=tuple(cfg.get("actor_obs_keys", ("state", "last_action", "history_actor"))),
        critic_obs_keys=tuple(cfg.get("critic_obs_keys", ("privileged_state",))),
        backward_obs_keys=tuple(cfg.get("backward_obs_keys", ("privileged_state",))),
        discriminator_obs_keys=tuple(cfg.get("discriminator_obs_keys", ("privileged_state",))),
        num_parallel=int(cfg.get("num_parallel", 2)),
        shared_critic=bool(cfg.get("shared_critic", True)),
        embed_dim=int(cfg.get("embed_dim", 256)),
        hidden_dim=int(cfg.get("hidden_dim", 512)),
        backward_hidden_dim=int(cfg.get("backward_hidden_dim", 256)),
        num_blocks=int(cfg.get("num_blocks", 2)),
        actor_num_blocks=cfg.get("actor_num_blocks", None),
        forward_num_blocks=cfg.get("forward_num_blocks", None),
        critic_num_blocks=cfg.get("critic_num_blocks", None),
        backward_num_blocks=cfg.get("backward_num_blocks", None),
        discriminator_num_blocks=cfg.get("discriminator_num_blocks", None),
        actor_std=float(cfg.get("actor_std", 0.2)),
        norm_z=bool(cfg.get("norm_z", True)),
        obs_clip=float(cfg.get("obs_clip", 10.0)),
    )
    if torch_dtype is not None and torch_dtype != torch.float32:
        # Keep master weights FP32 for BFM-Zero stability (BF16 autocast is applied in worker).
        pass
    return model
