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

"""Flat GPU tensor packing and 1:1 P2P IPC helpers for BFM-Zero workers."""

from __future__ import annotations

from typing import Mapping, Sequence

import torch
from omegaconf import DictConfig
from torch import nn

_SYNC_MODULE_PREFIXES: tuple[str, ...] = (
    "actor.",
    "backward_map.",
    "obs_normalizer.",
)


def _to_local(tensor: torch.Tensor) -> torch.Tensor:
    to_local = getattr(tensor, "to_local", None)
    return to_local() if callable(to_local) else tensor


def use_direct_weight_sync(
    cfg: DictConfig, actor_world_size: int, rollout_world_size: int
) -> bool:
    """Whether each actor rank holds full weights and pairs 1:1 with a rollout rank."""
    if actor_world_size != rollout_world_size:
        return False
    if cfg.actor.get("enable_offload", False) or cfg.rollout.get(
        "enable_offload", False
    ):
        return False
    fsdp_cfg = cfg.actor.get("fsdp_config", {}) or {}
    sharding = (
        str(fsdp_cfg.get("sharding_strategy", "no_shard"))
        .strip()
        .lower()
        .replace("-", "_")
    )
    return actor_world_size == 1 or sharding == "no_shard"


def sync_param_names(policy: nn.Module) -> list[str]:
    """Ordered parameter and buffer names synced from Actor to Rollout.

    Only ``actor``, ``backward_map``, and ``obs_normalizer`` are required for
    rollout inference and latent encoding; critic, forward map, discriminator,
    and EMA targets stay exclusively on the actor.
    """
    names: list[str] = []
    for name, _ in policy.named_parameters():
        if name.startswith(_SYNC_MODULE_PREFIXES):
            names.append(name)
    for name, _ in policy.named_buffers():
        if name.startswith(_SYNC_MODULE_PREFIXES):
            names.append(name)
    return names


class FlatTensorPacker:
    """Pack and unpack named module parameters/buffers through one flat uint8 buffer."""

    def __init__(
        self,
        module: nn.Module,
        names: Sequence[str],
        device: torch.device | str | int | None = None,
    ) -> None:
        resolved: list[tuple[nn.Module, str, torch.dtype, torch.Size, int]] = []
        offset = 0
        inferred_device: torch.device | None = None
        for name in names:
            parent_name, _, attr = name.rpartition(".")
            parent = module.get_submodule(parent_name) if parent_name else module
            tensor = _to_local(getattr(parent, attr).detach())
            if inferred_device is None:
                inferred_device = tensor.device
            align = max(tensor.element_size(), 8)
            offset = (offset + align - 1) // align * align
            resolved.append((parent, attr, tensor.dtype, tensor.shape, offset))
            offset += tensor.numel() * tensor.element_size()

        buf_device = inferred_device if device is None else device
        self.buffer = torch.empty(offset, dtype=torch.uint8, device=buf_device)
        grouped: dict[
            torch.dtype, tuple[list[tuple[nn.Module, str]], list[torch.Tensor]]
        ] = {}
        for parent, attr, dtype, shape, start in resolved:
            nbytes = shape.numel() * torch.empty((), dtype=dtype).element_size()
            view = self.buffer[start : start + nbytes].view(dtype).view(shape)
            refs, views = grouped.setdefault(dtype, ([], []))
            refs.append((parent, attr))
            views.append(view)
        self._groups = list(grouped.values())

    @torch.no_grad()
    def pack(self) -> torch.Tensor:
        """Copy current local parameters and buffers into ``self.buffer``."""
        for refs, views in self._groups:
            srcs = [
                _to_local(getattr(parent, attr).detach()) for parent, attr in refs
            ]
            torch._foreach_copy_(views, srcs)
        return self.buffer

    @torch.no_grad()
    def unpack(self) -> None:
        """Copy ``self.buffer`` into the target module's parameters and buffers."""
        for refs, views in self._groups:
            dsts = [
                _to_local(getattr(parent, attr).detach()) for parent, attr in refs
            ]
            torch._foreach_copy_(dsts, views)


class FlatDictBuffer:
    """Pack a fixed-schema tensor dict into one 16-byte-aligned flat ``uint8`` buffer."""

    def __init__(
        self,
        schema: Sequence[tuple[str, tuple[int, ...], torch.dtype]],
        device: torch.device | str | int,
    ) -> None:
        slots: list[tuple[str, tuple[int, ...], torch.dtype, int, int]] = []
        offset = 0
        for name, shape, dtype in schema:
            offset = (offset + 15) // 16 * 16
            elem_size = torch.empty((), dtype=dtype).element_size()
            numel = 1
            for dim in shape:
                numel *= int(dim)
            nbytes = numel * elem_size
            slots.append((name, shape, dtype, offset, nbytes))
            offset += nbytes
        self.buffer = torch.empty(offset, dtype=torch.uint8, device=device)
        self.views: dict[str, torch.Tensor] = {}
        grouped: dict[torch.dtype, tuple[list[str], list[torch.Tensor]]] = {}
        for name, shape, dtype, start, nbytes in slots:
            view = self.buffer[start : start + nbytes].view(dtype).view(shape)
            self.views[name] = view
            names, views = grouped.setdefault(dtype, ([], []))
            names.append(name)
            views.append(view)
        self._groups = list(grouped.values())

    @torch.no_grad()
    def pack(self, data: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """Copy tensors from ``data`` into ``self.buffer``."""
        for names, views in self._groups:
            srcs = [data[name] for name in names]
            torch._foreach_copy_(views, srcs)
        return self.buffer


def obs_packet_schema(
    num_envs: int,
    obs_dims: Mapping[str, int],
    n_traj_envs: int,
    seq_length: int,
) -> list[tuple[str, tuple[int, ...], torch.dtype]]:
    """Fixed tensor layout sent from Env to Rollout each control step."""
    schema: list[tuple[str, tuple[int, ...], torch.dtype]] = [
        ("state", (num_envs, int(obs_dims["state"])), torch.float32),
        ("last_action", (num_envs, int(obs_dims["last_action"])), torch.float32),
        ("history_actor", (num_envs, int(obs_dims["history_actor"])), torch.float32),
        ("need_new_z", (num_envs,), torch.bool),
    ]
    if n_traj_envs > 0:
        schema.append(
            (
                "ref_priv_obs",
                (n_traj_envs, max(1, int(seq_length)), int(obs_dims["privileged_state"])),
                torch.float32,
            )
        )
    return schema


def act_packet_schema(
    num_envs: int,
    action_dim: int,
    z_dim: int,
) -> list[tuple[str, tuple[int, ...], torch.dtype]]:
    """Fixed tensor layout returned from Rollout to Env each control step."""
    return [
        ("action", (num_envs, int(action_dim)), torch.float32),
        ("z", (num_envs, int(z_dim)), torch.float32),
    ]


def transition_packet_schema(
    num_envs: int,
    obs_dims: Mapping[str, int],
    action_dim: int,
    z_dim: int,
    aux_reward_names: Sequence[str],
) -> list[tuple[str, tuple[int, ...], torch.dtype]]:
    """Fixed tensor layout sent from Env to Actor each control step."""
    schema: list[tuple[str, tuple[int, ...], torch.dtype]] = []
    for key in sorted(obs_dims.keys()):
        dim = int(obs_dims[key])
        schema.append((f"obs_{key}", (num_envs, dim), torch.float32))
        schema.append((f"next_obs_{key}", (num_envs, dim), torch.float32))
    schema.extend(
        [
            ("action", (num_envs, int(action_dim)), torch.float32),
            ("z", (num_envs, int(z_dim)), torch.float32),
            ("terminated", (num_envs,), torch.bool),
            ("reset_mask", (num_envs,), torch.bool),
        ]
    )
    for name in sorted(aux_reward_names):
        schema.append((f"aux_{name}", (num_envs,), torch.float32))
    return schema


def eval_obs_packet_schema(
    eval_n: int,
    obs_dims: Mapping[str, int],
    seq_length: int,
) -> list[tuple[str, tuple[int, ...], torch.dtype]]:
    """Fixed tensor layout sent from Env to Rollout during tracking evaluation."""
    return [
        ("state", (eval_n, int(obs_dims["state"])), torch.float32),
        ("last_action", (eval_n, int(obs_dims["last_action"])), torch.float32),
        ("history_actor", (eval_n, int(obs_dims["history_actor"])), torch.float32),
        (
            "ref_priv_obs",
            (eval_n, max(1, int(seq_length)), int(obs_dims["privileged_state"])),
            torch.float32,
        ),
    ]
