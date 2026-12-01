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

"""GPU ring buffers for BFM-Zero online transitions, expert motions, and latents."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import torch


class ZBuffer:
    """Bounded FIFO ring buffer storing recently sampled latent vectors ``z``."""

    def __init__(
        self,
        capacity: int,
        z_dim: int,
        device: str | torch.device,
    ) -> None:
        self.capacity = int(capacity)
        self.z_dim = int(z_dim)
        self.device = torch.device(device)
        self.storage = torch.zeros(
            (self.capacity, self.z_dim), dtype=torch.float32, device=self.device
        )
        self.cursor = 0
        self.size = 0

    def __len__(self) -> int:
        return self.size

    @torch.no_grad()
    def add(self, z: torch.Tensor) -> None:
        z = z.detach().to(device=self.device, dtype=torch.float32).reshape(-1, self.z_dim)
        n = z.shape[0]
        if n == 0:
            return
        if n >= self.capacity:
            self.storage.copy_(z[-self.capacity :])
            self.cursor = 0
            self.size = self.capacity
            return
        end = self.cursor + n
        if end <= self.capacity:
            self.storage[self.cursor : end].copy_(z)
        else:
            first = self.capacity - self.cursor
            self.storage[self.cursor :].copy_(z[:first])
            self.storage[: n - first].copy_(z[first:])
        self.cursor = end % self.capacity
        self.size = min(self.capacity, self.size + n)

    @torch.no_grad()
    def sample(
        self, batch_size: int, generator: torch.Generator | None = None
    ) -> torch.Tensor:
        if self.size == 0:
            raise RuntimeError("Cannot sample from an empty ZBuffer.")
        idx = torch.randint(
            0, self.size, (batch_size,), device=self.device, generator=generator
        )
        return self.storage[idx]

    def state_dict(self) -> dict:
        return {
            "storage": self.storage[: self.size].cpu(),
            "cursor": self.cursor,
            "size": self.size,
            "capacity": self.capacity,
            "z_dim": self.z_dim,
        }

    def load_state_dict(self, state: dict) -> None:
        size = min(int(state["size"]), self.capacity)
        self.storage[:size].copy_(state["storage"][:size].to(self.device))
        self.size = size
        self.cursor = int(state["cursor"]) % self.capacity


class ExpertTrajectoryBuffer:
    """Offline expert transition pairs ``(obs_t, obs_{t+1})`` built from reference motions."""

    def __init__(
        self,
        obs: Mapping[str, torch.Tensor],
        next_obs: Mapping[str, torch.Tensor],
        device: str | torch.device,
        sample_weights: torch.Tensor | None = None,
        clip_lengths: Sequence[int] | None = None,
    ) -> None:
        self.device = torch.device(device)
        self.obs = {
            k: v.detach().to(device=self.device, dtype=torch.float32).contiguous()
            for k, v in obs.items()
        }
        self.next_obs = {
            k: v.detach().to(device=self.device, dtype=torch.float32).contiguous()
            for k, v in next_obs.items()
        }
        first_key = next(iter(self.obs))
        self.size = int(self.obs[first_key].shape[0])
        if self.size == 0:
            raise ValueError("ExpertTrajectoryBuffer requires at least one transition.")
        self._sample_weights: torch.Tensor | None = None
        self._cdf: torch.Tensor | None = None
        if sample_weights is not None:
            w = sample_weights.detach().to(device=self.device, dtype=torch.float32).reshape(-1)
            if w.shape[0] != self.size:
                raise ValueError(
                    f"sample_weights length {w.shape[0]} != buffer size {self.size}."
                )
            w = w.clamp_min(0.0)
            total = w.sum()
            if total > 0:
                self._sample_weights = w / total
                cdf = torch.cumsum(self._sample_weights, dim=0)
                cdf[-1] = 1.0
                self._cdf = cdf
        self._clip_lengths: tuple[int, ...] | None = (
            tuple(int(x) for x in clip_lengths) if clip_lengths is not None else None
        )
        self._seq_cache: dict[int, tuple[torch.Tensor, torch.Tensor | None]] = {}

    def __len__(self) -> int:
        return self.size

    def _get_seq_starts(self, seq_length: int) -> tuple[torch.Tensor, torch.Tensor | None]:
        cached = self._seq_cache.get(seq_length)
        if cached is not None:
            return cached
        valid_starts: list[torch.Tensor] = []
        if self._clip_lengths is not None:
            offset = 0
            for clen in self._clip_lengths:
                max_s = clen - seq_length + 1
                if max_s > 0:
                    valid_starts.append(
                        torch.arange(offset, offset + max_s, dtype=torch.long, device=self.device)
                    )
                offset += clen
        if valid_starts:
            starts = torch.cat(valid_starts, dim=0)
        else:
            starts = torch.arange(
                max(1, self.size - seq_length + 1), dtype=torch.long, device=self.device
            )
        cdf = None
        if self._sample_weights is not None:
            sw = self._sample_weights[starts]
            total = sw.sum()
            if total > 0:
                cdf = torch.cumsum(sw / total, dim=0)
                cdf[-1] = 1.0
        self._seq_cache[seq_length] = (starts, cdf)
        return starts, cdf

    @torch.no_grad()
    def sample(
        self,
        batch_size: int,
        generator: torch.Generator | None = None,
        seq_length: int = 1,
    ) -> dict[str, dict[str, torch.Tensor]]:
        seq_len = max(1, int(seq_length))
        if seq_len > 1 and batch_size >= seq_len and batch_size % seq_len == 0:
            num_seqs = batch_size // seq_len
            valid_starts, seq_cdf = self._get_seq_starts(seq_len)
            if seq_cdf is not None:
                u = torch.rand((num_seqs,), device=self.device, generator=generator)
                pick = torch.searchsorted(seq_cdf, u).clamp_max(valid_starts.shape[0] - 1)
            else:
                pick = torch.randint(
                    0, valid_starts.shape[0], (num_seqs,), device=self.device, generator=generator
                )
            starts = valid_starts[pick]
            offsets = torch.arange(seq_len, dtype=torch.long, device=self.device)
            idx = (starts[:, None] + offsets[None, :]).reshape(-1).clamp_max(self.size - 1)
        elif self._cdf is not None:
            u = torch.rand((batch_size,), device=self.device, generator=generator)
            idx = torch.searchsorted(self._cdf, u).clamp_max(self.size - 1)
        else:
            idx = torch.randint(
                0, self.size, (batch_size,), device=self.device, generator=generator
            )
        return {
            "observation": {k: v[idx] for k, v in self.obs.items()},
            "next_observation": {k: v[idx] for k, v in self.next_obs.items()},
        }


class BFMReplayBuffer:
    """Fixed-capacity ring buffer for online BFM-Zero transitions.

    Uses FP16/BF16 optional storage for high-dimensional observation tensors to keep
    24 GiB GPU memory bounded while returning FP32 batches for training.
    """

    def __init__(
        self,
        capacity: int,
        obs_dims: Mapping[str, int],
        action_dim: int,
        z_dim: int,
        aux_reward_names: Sequence[str],
        device: str | torch.device,
        storage_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.capacity = int(capacity)
        self.obs_dims = {k: int(v) for k, v in obs_dims.items()}
        self.action_dim = int(action_dim)
        self.z_dim = int(z_dim)
        self.aux_reward_names = tuple(aux_reward_names)
        self.device = torch.device(device)
        self.storage_dtype = storage_dtype

        self.obs = {
            k: torch.empty((self.capacity, dim), dtype=storage_dtype, device=self.device)
            for k, dim in self.obs_dims.items()
        }
        self.next_obs = {
            k: torch.empty((self.capacity, dim), dtype=storage_dtype, device=self.device)
            for k, dim in self.obs_dims.items()
        }
        self.actions = torch.empty(
            (self.capacity, self.action_dim), dtype=storage_dtype, device=self.device
        )
        self.zs = torch.empty(
            (self.capacity, self.z_dim), dtype=storage_dtype, device=self.device
        )
        self.terminated = torch.empty(
            (self.capacity, 1), dtype=torch.bool, device=self.device
        )
        self.aux_rewards = {
            name: torch.empty((self.capacity, 1), dtype=torch.float32, device=self.device)
            for name in self.aux_reward_names
        }
        self.cursor = 0
        self.size = 0

    def __len__(self) -> int:
        return self.size

    def _sanitize(self, x: torch.Tensor, clamp_abs: float | None = 1e4) -> torch.Tensor:
        out = torch.nan_to_num(x.to(self.device, torch.float32), nan=0.0, posinf=0.0, neginf=0.0)
        if clamp_abs is not None:
            out = torch.clamp(out, -clamp_abs, clamp_abs)
        return out.to(self.storage_dtype)

    @torch.no_grad()
    def add_batch(
        self,
        obs: Mapping[str, torch.Tensor],
        action: torch.Tensor,
        next_obs: Mapping[str, torch.Tensor],
        terminated: torch.Tensor,
        z: torch.Tensor,
        aux_rewards: Mapping[str, torch.Tensor],
    ) -> None:
        n = int(action.shape[0])
        if n == 0:
            return
        if n >= self.capacity:
            slc = slice(n - self.capacity, n)
            for k in self.obs_dims:
                self.obs[k].copy_(self._sanitize(obs[k][slc]))
                self.next_obs[k].copy_(self._sanitize(next_obs[k][slc]))
            self.actions.copy_(self._sanitize(action[slc], clamp_abs=10.0))
            self.zs.copy_(self._sanitize(z[slc], clamp_abs=1e3))
            self.terminated.copy_(terminated[slc].reshape(-1, 1).to(self.device, torch.bool))
            for name in self.aux_reward_names:
                self.aux_rewards[name].copy_(
                    torch.nan_to_num(
                        aux_rewards[name][slc].reshape(-1, 1).to(self.device, torch.float32),
                        nan=0.0,
                        posinf=0.0,
                        neginf=0.0,
                    ).clamp(-1e4, 1e4)
                )
            self.cursor = 0
            self.size = self.capacity
            return

        end = self.cursor + n
        if end <= self.capacity:
            dst = slice(self.cursor, end)
            for k in self.obs_dims:
                self.obs[k][dst].copy_(self._sanitize(obs[k]))
                self.next_obs[k][dst].copy_(self._sanitize(next_obs[k]))
            self.actions[dst].copy_(self._sanitize(action, clamp_abs=10.0))
            self.zs[dst].copy_(self._sanitize(z, clamp_abs=1e3))
            self.terminated[dst].copy_(terminated.reshape(-1, 1).to(self.device, torch.bool))
            for name in self.aux_reward_names:
                self.aux_rewards[name][dst].copy_(
                    torch.nan_to_num(
                        aux_rewards[name].reshape(-1, 1).to(self.device, torch.float32),
                        nan=0.0,
                        posinf=0.0,
                        neginf=0.0,
                    ).clamp(-1e4, 1e4)
                )
        else:
            first = self.capacity - self.cursor
            second = n - first
            for k in self.obs_dims:
                o = self._sanitize(obs[k])
                no = self._sanitize(next_obs[k])
                self.obs[k][self.cursor :].copy_(o[:first])
                self.obs[k][:second].copy_(o[first:])
                self.next_obs[k][self.cursor :].copy_(no[:first])
                self.next_obs[k][:second].copy_(no[first:])
            act = self._sanitize(action, clamp_abs=10.0)
            self.actions[self.cursor :].copy_(act[:first])
            self.actions[:second].copy_(act[first:])
            zv = self._sanitize(z, clamp_abs=1e3)
            self.zs[self.cursor :].copy_(zv[:first])
            self.zs[:second].copy_(zv[first:])
            term = terminated.reshape(-1, 1).to(self.device, torch.bool)
            self.terminated[self.cursor :].copy_(term[:first])
            self.terminated[:second].copy_(term[first:])
            for name in self.aux_reward_names:
                ar = torch.nan_to_num(
                    aux_rewards[name].reshape(-1, 1).to(self.device, torch.float32),
                    nan=0.0,
                    posinf=0.0,
                    neginf=0.0,
                ).clamp(-1e4, 1e4)
                self.aux_rewards[name][self.cursor :].copy_(ar[:first])
                self.aux_rewards[name][:second].copy_(ar[first:])

        self.cursor = end % self.capacity
        self.size = min(self.capacity, self.size + n)

    @torch.no_grad()
    def sample(
        self,
        batch_size: int,
        target_device: str | torch.device | None = None,
        generator: torch.Generator | None = None,
    ) -> dict:
        if self.size == 0:
            raise RuntimeError("Cannot sample from an empty BFMReplayBuffer.")
        dev = self.device if target_device is None else torch.device(target_device)
        idx = torch.randint(
            0, self.size, (batch_size,), device=self.device, generator=generator
        )
        return {
            "observation": {
                k: v[idx].to(device=dev, dtype=torch.float32) for k, v in self.obs.items()
            },
            "next_observation": {
                k: v[idx].to(device=dev, dtype=torch.float32)
                for k, v in self.next_obs.items()
            },
            "action": self.actions[idx].to(device=dev, dtype=torch.float32),
            "z": self.zs[idx].to(device=dev, dtype=torch.float32),
            "terminated": self.terminated[idx].to(device=dev, dtype=torch.bool),
            "aux_rewards": {
                name: v[idx].to(device=dev, dtype=torch.float32)
                for name, v in self.aux_rewards.items()
            },
        }

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "capacity": self.capacity,
            "cursor": self.cursor,
            "size": self.size,
            "obs": {k: v[: self.size].cpu() for k, v in self.obs.items()},
            "next_obs": {k: v[: self.size].cpu() for k, v in self.next_obs.items()},
            "actions": self.actions[: self.size].cpu(),
            "zs": self.zs[: self.size].cpu(),
            "terminated": self.terminated[: self.size].cpu(),
            "aux_rewards": {k: v[: self.size].cpu() for k, v in self.aux_rewards.items()},
        }
        tmp = path.with_suffix(path.suffix + ".tmp")
        torch.save(payload, tmp)
        tmp.replace(path)

    def load(self, path: str | Path) -> None:
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        size = min(int(payload["size"]), self.capacity)
        for k in self.obs_dims:
            self.obs[k][:size].copy_(self._sanitize(payload["obs"][k][:size]))
            self.next_obs[k][:size].copy_(self._sanitize(payload["next_obs"][k][:size]))
        self.actions[:size].copy_(self._sanitize(payload["actions"][:size], clamp_abs=10.0))
        self.zs[:size].copy_(self._sanitize(payload["zs"][:size], clamp_abs=1e3))
        self.terminated[:size].copy_(payload["terminated"][:size].to(self.device, torch.bool))
        for name in self.aux_reward_names:
            self.aux_rewards[name][:size].copy_(
                torch.nan_to_num(
                    payload["aux_rewards"][name][:size].to(self.device, torch.float32),
                    nan=0.0,
                    posinf=0.0,
                    neginf=0.0,
                ).clamp(-1e4, 1e4)
            )
        self.size = size
        self.cursor = int(payload["cursor"]) % self.capacity
