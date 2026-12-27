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

"""Network modules, normalizers, and WGAN-GP helpers for BFM-Zero (FB-CPR-Aux)."""

from __future__ import annotations

import math
from typing import Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import nn


def orthogonal_init(module: nn.Module) -> None:
    """Orthogonal weight initialization for linear layers."""
    if isinstance(module, nn.Linear):
        nn.init.orthogonal_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class TruncatedNormal:
    """Bounded Gaussian distribution supporting clipped sampling with straight-through gradients."""

    def __init__(
        self,
        loc: torch.Tensor,
        scale: torch.Tensor | float,
        low: float = -1.0,
        high: float = 1.0,
        eps: float = 1e-6,
    ) -> None:
        self.mean = loc
        self.scale = (
            scale
            if isinstance(scale, torch.Tensor)
            else torch.full_like(loc, float(scale))
        )
        self.low = float(low)
        self.high = float(high)
        self.eps = float(eps)

    def sample(self, clip: float | None = None) -> torch.Tensor:
        """Draw a reparameterized sample, optionally clipping noise and clamping to bounds."""
        noise = torch.randn_like(self.mean) * self.scale
        if clip is not None:
            noise = torch.clamp(noise, -float(clip), float(clip))
        raw = self.mean + noise
        clamped = torch.clamp(raw, self.low + self.eps, self.high - self.eps)
        # Straight-through gradient past clamping so actor gradients flow smoothly.
        return raw + (clamped - raw).detach()


class RunningMeanStd(nn.Module):
    """Online Welford running mean/variance normalizer stored as persistent buffers."""

    def __init__(self, shape: tuple[int, ...], eps: float = 1e-5, clip: float = 10.0) -> None:
        super().__init__()
        self.eps = float(eps)
        self.clip = float(clip)
        self.register_buffer("mean", torch.zeros(shape, dtype=torch.float32))
        self.register_buffer("var", torch.ones(shape, dtype=torch.float32))
        self.register_buffer("count", torch.tensor(1e-4, dtype=torch.float32))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        x_flat = x.detach().float().reshape(-1, *self.mean.shape)
        if x_flat.shape[0] == 0:
            return
        batch_mean = x_flat.mean(dim=0)
        batch_var = x_flat.var(dim=0, unbiased=False)
        batch_count = float(x_flat.shape[0])

        delta = batch_mean - self.mean
        total_count = self.count + batch_count
        new_mean = self.mean + delta * (batch_count / total_count)
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta.square() * (self.count * batch_count / total_count)
        self.mean.copy_(new_mean)
        self.var.copy_((m2 / total_count).clamp_min(1e-6))
        self.count.copy_(total_count)

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        out = (x.float() - self.mean) / torch.sqrt(self.var + self.eps)
        if self.clip > 0.0:
            out = torch.clamp(out, -self.clip, self.clip)
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            self.update(x)
        return self.normalize(x)


class BatchNormObsNormalizer(nn.Module):
    """UFO-aligned 1D BatchNorm observation normalizer (momentum=0.01, affine=False)."""

    def __init__(
        self, dim: int, momentum: float = 0.01, eps: float = 1e-5, clip: float = 10.0
    ) -> None:
        super().__init__()
        self.clip = float(clip)
        self.bn = nn.BatchNorm1d(
            num_features=int(dim), eps=float(eps), momentum=float(momentum), affine=False
        )

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        x_flat = x.detach().float().reshape(-1, self.bn.num_features)
        if x_flat.shape[0] < 2:
            return
        was_training = self.bn.training
        self.bn.train(True)
        try:
            self.bn(x_flat)
        finally:
            self.bn.train(was_training)

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_flat = x.float().reshape(-1, self.bn.num_features)
        was_training = self.bn.training
        self.bn.eval()
        try:
            out = self.bn(x_flat)
        finally:
            self.bn.train(was_training)
        if self.clip > 0.0:
            out = torch.clamp(out, -self.clip, self.clip)
        return out.reshape(orig_shape)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            self.update(x)
        return self.normalize(x)


class DictObsNormalizer(nn.Module):
    """Per-key online observation normalizer for dictionary observations (UFO BatchNorm1d)."""

    def __init__(
        self, obs_dims: Mapping[str, int], clip: float = 10.0, momentum: float = 0.01
    ) -> None:
        super().__init__()
        self.obs_dims = {k: int(v) for k, v in obs_dims.items()}
        self.normalizers = nn.ModuleDict(
            {
                k: BatchNormObsNormalizer(dim, momentum=momentum, clip=clip)
                for k, dim in self.obs_dims.items()
            }
        )

    @torch.no_grad()
    def update(self, obs: Mapping[str, torch.Tensor]) -> None:
        for key, norm in self.normalizers.items():
            if key in obs:
                norm.update(obs[key])

    def forward(self, obs: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        for key, value in obs.items():
            if key in self.normalizers:
                out[key] = self.normalizers[key](value)
            else:
                out[key] = value
        return out


class ScalarNormalizer(nn.Module):
    """UFO-aligned EMA(tau=0.99, translate=False, scale=True) normalizer for scalar aux rewards."""

    def __init__(
        self,
        tau: float = 0.99,
        eps: float = 1e-8,
        translate: bool = False,
        scale: bool = True,
        clip: float = 0.0,
    ) -> None:
        super().__init__()
        self.tau = float(tau)
        self.epsilon = float(eps)
        self.translate = bool(translate)
        self.scale = bool(scale)
        self.clip = float(clip)
        self.register_buffer("mean", torch.zeros((1,), dtype=torch.float32))
        self.register_buffer("mean_square", torch.zeros((1,), dtype=torch.float32))
        self.register_buffer("counter", torch.zeros((1,), dtype=torch.long))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        if self.training:
            with torch.no_grad():
                m = x_f.mean()
                sm = x_f.pow(2).mean()
                self.mean.mul_(self.tau).add_(m * (1.0 - self.tau))
                self.mean_square.mul_(self.tau).add_(sm * (1.0 - self.tau))
                self.counter.add_(1)
        count = self.counter.clamp_min(1).float()
        norm = 1.0 - (self.tau ** count)
        ema_mean = self.mean / norm
        ema_mean_square = self.mean_square / norm
        var = torch.clamp(ema_mean_square - ema_mean.pow(2), min=self.epsilon)
        translate_mean = ema_mean if self.translate else 0.0
        scale_std = torch.sqrt(var) if self.scale else 1.0
        out = (x_f - translate_mean) / scale_std
        if self.clip > 0.0:
            out = torch.clamp(out, -self.clip, self.clip)
        return out


def _select_and_concat(
    obs: Mapping[str, torch.Tensor], keys: Sequence[str]
) -> torch.Tensor:
    parts = [obs[k] for k in keys]
    return parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)


class ResidualBlock(nn.Module):
    """LayerNorm + SiLU residual MLP block."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


def _build_res_mlp(
    in_dim: int,
    hidden_dim: int,
    out_dim: int,
    num_blocks: int = 2,
) -> nn.Sequential:
    layers: list[nn.Module] = [nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.Tanh()]
    for _ in range(num_blocks):
        layers.append(ResidualBlock(hidden_dim))
    layers.extend([nn.LayerNorm(hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, out_dim)])
    return nn.Sequential(*layers)


class ParallelLinear(nn.Module):
    """Batched linear layer for ``num_parallel`` independent ensemble members."""

    def __init__(self, num_parallel: int, in_features: int, out_features: int) -> None:
        super().__init__()
        self.num_parallel = int(num_parallel)
        self.weight = nn.Parameter(
            torch.empty(self.num_parallel, in_features, out_features)
        )
        self.bias = nn.Parameter(torch.zeros(self.num_parallel, 1, out_features))
        for i in range(self.num_parallel):
            nn.init.orthogonal_(self.weight[i])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [P, B, in_features] -> [P, B, out_features]
        return torch.bmm(x, self.weight) + self.bias


class ParallelResidualBlock(nn.Module):
    """Residual block over ``[P, B, H]`` ensemble tensors."""

    def __init__(self, num_parallel: int, dim: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.fc1 = ParallelLinear(num_parallel, dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.fc2 = ParallelLinear(num_parallel, dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc1(F.silu(self.norm1(x)))
        h = self.fc2(F.silu(self.norm2(h)))
        return x + h


class BackwardMap(nn.Module):
    """Backward representation B(s) -> R^{z_dim} projected onto the sqrt(z_dim) sphere."""

    def __init__(
        self,
        obs_dims: Mapping[str, int],
        obs_keys: Sequence[str],
        z_dim: int,
        hidden_dim: int = 256,
        num_blocks: int = 2,
        norm_z: bool = True,
    ) -> None:
        super().__init__()
        self.obs_keys = tuple(obs_keys)
        self.z_dim = int(z_dim)
        self.norm_z = bool(norm_z)
        in_dim = sum(obs_dims[k] for k in self.obs_keys)
        self.net = _build_res_mlp(in_dim, hidden_dim, self.z_dim, num_blocks=num_blocks)

    def forward(self, obs: Mapping[str, torch.Tensor]) -> torch.Tensor:
        x = _select_and_concat(obs, self.obs_keys)
        z = self.net(x).float()
        if self.norm_z:
            z = math.sqrt(self.z_dim) * F.normalize(z, dim=-1, eps=1e-6)
        return z


class ParallelDualStreamNet(nn.Module):
    """Ensemble residual network with separate (obs, z) and (obs, action) embeddings."""

    def __init__(
        self,
        obs_dims: Mapping[str, int],
        obs_keys: Sequence[str],
        z_dim: int,
        action_dim: int,
        out_dim: int,
        num_parallel: int = 2,
        embed_dim: int = 256,
        hidden_dim: int = 512,
        num_blocks: int = 2,
        embed_num_blocks: int = 1,
    ) -> None:
        super().__init__()
        self.obs_keys = tuple(obs_keys)
        self.num_parallel = int(num_parallel)
        obs_dim = sum(obs_dims[k] for k in self.obs_keys)

        z_embed_layers: list[nn.Module] = [
            ParallelLinear(self.num_parallel, obs_dim + z_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.SiLU(),
        ]
        sa_embed_layers: list[nn.Module] = [
            ParallelLinear(self.num_parallel, obs_dim + action_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.SiLU(),
        ]
        for _ in range(int(embed_num_blocks)):
            z_embed_layers.append(ParallelResidualBlock(self.num_parallel, embed_dim))
            sa_embed_layers.append(ParallelResidualBlock(self.num_parallel, embed_dim))
        self.embed_z = nn.Sequential(*z_embed_layers)
        self.embed_sa = nn.Sequential(*sa_embed_layers)
        trunk_layers: list[nn.Module] = [
            ParallelLinear(self.num_parallel, embed_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        ]
        for _ in range(num_blocks):
            trunk_layers.append(ParallelResidualBlock(self.num_parallel, hidden_dim))
        trunk_layers.extend([nn.LayerNorm(hidden_dim), nn.SiLU()])
        self.trunk = nn.Sequential(*trunk_layers)
        self.head = ParallelLinear(self.num_parallel, hidden_dim, out_dim)

    def encode_trunk(
        self,
        obs: Mapping[str, torch.Tensor],
        z: torch.Tensor,
        action: torch.Tensor,
    ) -> torch.Tensor:
        obs_vec = _select_and_concat(obs, self.obs_keys)
        p = self.num_parallel
        obs_p = obs_vec.unsqueeze(0).expand(p, -1, -1)
        z_p = z.unsqueeze(0).expand(p, -1, -1)
        act_p = action.unsqueeze(0).expand(p, -1, -1)
        h_z = self.embed_z(torch.cat([obs_p, z_p], dim=-1))
        h_sa = self.embed_sa(torch.cat([obs_p, act_p], dim=-1))
        return self.trunk(torch.cat([h_sa, h_z], dim=-1))

    def forward(
        self,
        obs: Mapping[str, torch.Tensor],
        z: torch.Tensor,
        action: torch.Tensor,
    ) -> torch.Tensor:
        return self.head(self.encode_trunk(obs, z, action))


class SharedCritic(nn.Module):
    """Ensemble critic sharing trunk between discriminator-reward and aux-reward heads."""

    def __init__(
        self,
        obs_dims: Mapping[str, int],
        obs_keys: Sequence[str],
        z_dim: int,
        action_dim: int,
        num_parallel: int = 2,
        embed_dim: int = 256,
        hidden_dim: int = 512,
        num_blocks: int = 2,
    ) -> None:
        super().__init__()
        self.base = ParallelDualStreamNet(
            obs_dims=obs_dims,
            obs_keys=obs_keys,
            z_dim=z_dim,
            action_dim=action_dim,
            out_dim=1,
            num_parallel=num_parallel,
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            num_blocks=num_blocks,
        )
        self.head_aux = ParallelLinear(num_parallel, hidden_dim, 1)

    def forward(
        self,
        obs: Mapping[str, torch.Tensor],
        z: torch.Tensor,
        action: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.base.encode_trunk(obs, z, action)
        return self.base.head(features), self.head_aux(features)


class ConditionalActor(nn.Module):
    """Latent-conditioned policy pi(a | obs, z) producing bounded Gaussian actions."""

    def __init__(
        self,
        obs_dims: Mapping[str, int],
        obs_keys: Sequence[str],
        z_dim: int,
        action_dim: int,
        embed_dim: int = 256,
        hidden_dim: int = 512,
        num_blocks: int = 2,
    ) -> None:
        super().__init__()
        self.obs_keys = tuple(obs_keys)
        obs_dim = sum(obs_dims[k] for k in self.obs_keys)
        self.embed_z = nn.Sequential(
            nn.Linear(obs_dim + z_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.Tanh(),
        )
        self.embed_s = nn.Sequential(
            nn.Linear(obs_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.Tanh(),
        )
        self.trunk = _build_res_mlp(
            embed_dim * 2, hidden_dim, action_dim, num_blocks=num_blocks
        )

    def forward(
        self,
        obs: Mapping[str, torch.Tensor],
        z: torch.Tensor,
        std: float,
    ) -> TruncatedNormal:
        obs_vec = _select_and_concat(obs, self.obs_keys)
        h_z = self.embed_z(torch.cat([obs_vec, z], dim=-1))
        h_s = self.embed_s(obs_vec)
        mu = torch.tanh(self.trunk(torch.cat([h_s, h_z], dim=-1)))
        return TruncatedNormal(mu, std)


class Discriminator(nn.Module):
    """CPR style discriminator D(obs, z) outputting logits."""

    def __init__(
        self,
        obs_dims: Mapping[str, int],
        obs_keys: Sequence[str],
        z_dim: int,
        hidden_dim: int = 512,
        num_blocks: int = 2,
    ) -> None:
        super().__init__()
        self.obs_keys = tuple(obs_keys)
        in_dim = sum(obs_dims[k] for k in self.obs_keys) + z_dim
        self.net = _build_res_mlp(in_dim, hidden_dim, 1, num_blocks=num_blocks)

    def forward_vec(self, obs_vec: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([obs_vec, z], dim=-1))

    def compute_logits(
        self, obs: Mapping[str, torch.Tensor], z: torch.Tensor
    ) -> torch.Tensor:
        return self.forward_vec(_select_and_concat(obs, self.obs_keys), z)


def gradient_penalty_wgan(
    discriminator: Discriminator,
    expert_obs: Mapping[str, torch.Tensor],
    expert_z: torch.Tensor,
    train_obs: Mapping[str, torch.Tensor],
    train_z: torch.Tensor,
) -> torch.Tensor:
    """Compute WGAN-GP penalty on linear interpolations between expert and online (obs, z)."""
    expert_vec = _select_and_concat(expert_obs, discriminator.obs_keys).detach().float()
    train_vec = _select_and_concat(train_obs, discriminator.obs_keys).detach().float()
    expert_z = expert_z.detach().float()
    train_z = train_z.detach().float()

    batch_size = expert_vec.shape[0]
    alpha = torch.rand((batch_size, 1), device=expert_vec.device, dtype=torch.float32)
    interp_obs = (alpha * expert_vec + (1.0 - alpha) * train_vec).requires_grad_(True)
    interp_z = (alpha * expert_z + (1.0 - alpha) * train_z).requires_grad_(True)

    logits = discriminator.forward_vec(interp_obs, interp_z)
    grads = torch.autograd.grad(
        outputs=logits.sum(),
        inputs=(interp_obs, interp_z),
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )
    grad_cat = torch.cat([grads[0], grads[1]], dim=-1)
    grad_norm = torch.sqrt(grad_cat.square().sum(dim=-1) + 1e-12)
    return ((grad_norm - 1.0) ** 2).mean()
