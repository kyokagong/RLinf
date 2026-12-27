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


class BFMReplayBuffer2D:
    """Memory-efficient 2D ``[T, N]`` ring buffer storing ``obs`` once (no duplicate ``next_obs``).

    Designed for long-horizon (e.g. 100 s = 5000 steps x 1024 envs = 5.12M transitions/rank)
    storage in host CPU RAM (BF16) while returning FP32 batches directly on ``target_device``.
    Automatically detects episode / trajectory resets between consecutive steps so sampled
    ``(obs_t, obs_{t+1})`` pairs never cross reset boundaries.
    """

    def __init__(
        self,
        num_steps: int,
        num_envs: int,
        obs_dims: Mapping[str, int],
        action_dim: int,
        z_dim: int,
        aux_reward_names: Sequence[str],
        device: str | torch.device = "cpu",
        storage_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.num_steps = max(2, int(num_steps))
        self.num_envs = int(num_envs)
        self.capacity = self.num_steps * self.num_envs
        self.obs_dims = {k: int(v) for k, v in obs_dims.items()}
        self.action_dim = int(action_dim)
        self.z_dim = int(z_dim)
        self.aux_reward_names = tuple(aux_reward_names)
        self.device = torch.device(device)
        self.storage_dtype = storage_dtype

        self.obs = {
            k: torch.empty(
                (self.num_steps, self.num_envs, dim),
                dtype=storage_dtype,
                device=self.device,
            )
            for k, dim in self.obs_dims.items()
        }
        self.actions = torch.empty(
            (self.num_steps, self.num_envs, self.action_dim),
            dtype=storage_dtype,
            device=self.device,
        )
        self.zs = torch.empty(
            (self.num_steps, self.num_envs, self.z_dim),
            dtype=storage_dtype,
            device=self.device,
        )
        self.terminated = torch.empty(
            (self.num_steps, self.num_envs, 1),
            dtype=torch.bool,
            device=self.device,
        )
        self.valid_next = torch.zeros(
            (self.num_steps, self.num_envs),
            dtype=torch.bool,
            device=self.device,
        )
        self.aux_rewards = {
            name: torch.empty(
                (self.num_steps, self.num_envs, 1),
                dtype=torch.float32,
                device=self.device,
            )
            for name in self.aux_reward_names
        }
        self._prev_next_state: torch.Tensor | None = None
        self.cursor = 0
        self.filled_steps = 0

    def __len__(self) -> int:
        # At least 2 consecutive steps are required to form (obs_t, obs_{t+1}).
        return max(0, self.filled_steps - 1) * self.num_envs

    def _sanitize(self, x: torch.Tensor, clamp_abs: float | None = 1e4) -> torch.Tensor:
        out = torch.nan_to_num(
            x.detach().to(self.device, torch.float32), nan=0.0, posinf=0.0, neginf=0.0
        )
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
        reset_mask: torch.Tensor | None = None,
    ) -> None:
        n = int(action.shape[0])
        if n != self.num_envs:
            raise ValueError(
                f"BFMReplayBuffer2D expects batch size == num_envs ({self.num_envs}), got {n}."
            )
        t = self.cursor
        # Use explicit reset_mask when provided (exact under obs_noise_std > 0);
        # otherwise fall back to comparing noiseless privileged_state (or state).
        cmp_key = "privileged_state" if "privileged_state" in obs else "state"
        obs_cmp = torch.nan_to_num(
            obs[cmp_key].detach().to(self.device, torch.float32),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ).clamp(-1e4, 1e4)
        next_cmp = torch.nan_to_num(
            next_obs[cmp_key].detach().to(self.device, torch.float32),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ).clamp(-1e4, 1e4)

        if self.filled_steps > 0:
            prev_t = (t - 1) % self.num_steps
            if reset_mask is not None:
                same_ep = ~reset_mask.detach().reshape(self.num_envs).to(
                    self.device, torch.bool
                )
            elif self._prev_next_state is not None:
                same_ep = (obs_cmp - self._prev_next_state).abs().max(dim=-1).values < 1e-2
            else:
                same_ep = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            self.valid_next[prev_t].copy_(same_ep)

        for k in self.obs_dims:
            self.obs[k][t].copy_(self._sanitize(obs[k]))
        self.actions[t].copy_(self._sanitize(action, clamp_abs=10.0))
        self.zs[t].copy_(self._sanitize(z, clamp_abs=1e3))
        self.terminated[t].copy_(
            terminated.detach().reshape(self.num_envs, 1).to(self.device, torch.bool)
        )
        for name in self.aux_reward_names:
            self.aux_rewards[name][t].copy_(
                torch.nan_to_num(
                    aux_rewards[name].detach().reshape(self.num_envs, 1).to(
                        self.device, torch.float32
                    ),
                    nan=0.0,
                    posinf=0.0,
                    neginf=0.0,
                ).clamp(-1e4, 1e4)
            )
        # Newly written slot t has no (t+1) successor yet.
        self.valid_next[t].fill_(False)
        self._prev_next_state = next_cmp
        self.cursor = (t + 1) % self.num_steps
        self.filled_steps = min(self.num_steps, self.filled_steps + 1)

    @torch.no_grad()
    def valid_next_fraction(self) -> float:
        """Return fraction of filled transitions with a valid (t -> t+1) successor."""
        if self.filled_steps < 2:
            return 0.0
        n_rows = self.filled_steps - 1 if self.filled_steps < self.num_steps else self.num_steps
        return float(self.valid_next[:n_rows].float().mean().item())

    @torch.no_grad()
    def sample(
        self,
        batch_size: int,
        target_device: str | torch.device | None = None,
        generator: torch.Generator | None = None,
    ) -> dict:
        if self.filled_steps < 2:
            raise RuntimeError("BFMReplayBuffer2D requires at least 2 collected steps before sampling.")
        dev = self.device if target_device is None else torch.device(target_device)
        max_t = self.filled_steps - 1 if self.filled_steps < self.num_steps else self.num_steps
        t_idx = torch.randint(0, max_t, (batch_size,), device=self.device, generator=generator)
        e_idx = torch.randint(0, self.num_envs, (batch_size,), device=self.device, generator=generator)

        # Reject boundary/reset slots where valid_next[t, e] is False (typically <1% of slots).
        for _ in range(8):
            invalid = ~self.valid_next[t_idx, e_idx]
            n_bad = int(invalid.sum().item())
            if n_bad == 0:
                break
            t_idx[invalid] = torch.randint(
                0, max_t, (n_bad,), device=self.device, generator=generator
            )
            e_idx[invalid] = torch.randint(
                0, self.num_envs, (n_bad,), device=self.device, generator=generator
            )
        next_t_idx = (t_idx + 1) % self.num_steps
        non_blocking = self.device.type == "cpu" and dev.type == "cuda"
        return {
            "observation": {
                k: v[t_idx, e_idx].to(device=dev, dtype=torch.float32, non_blocking=non_blocking)
                for k, v in self.obs.items()
            },
            "next_observation": {
                k: v[next_t_idx, e_idx].to(device=dev, dtype=torch.float32, non_blocking=non_blocking)
                for k, v in self.obs.items()
            },
            "action": self.actions[t_idx, e_idx].to(
                device=dev, dtype=torch.float32, non_blocking=non_blocking
            ),
            "z": self.zs[t_idx, e_idx].to(
                device=dev, dtype=torch.float32, non_blocking=non_blocking
            ),
            "terminated": self.terminated[t_idx, e_idx].to(
                device=dev, dtype=torch.bool, non_blocking=non_blocking
            ),
            "aux_rewards": {
                name: v[t_idx, e_idx].to(
                    device=dev, dtype=torch.float32, non_blocking=non_blocking
                )
                for name, v in self.aux_rewards.items()
            },
        }

    @torch.no_grad()
    def save_eval_sample(self, path: str | Path, max_samples: int = 65536) -> None:
        """Save a compact privileged_state sample (~18 MB) for zero-shot reward inference."""
        if self.filled_steps < 2:
            return
        n_avail = len(self)
        n_save = min(int(max_samples), n_avail)
        batch = self.sample(n_save, target_device="cpu")
        payload = {
            "format": "eval_sample_v1",
            "size": n_save,
            "next_obs": {
                "privileged_state": batch["next_observation"]["privileged_state"].to(
                    self.storage_dtype
                )
            },
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        torch.save(payload, tmp)
        tmp.replace(path)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": "2d_v1",
            "num_steps": self.num_steps,
            "num_envs": self.num_envs,
            "cursor": self.cursor,
            "filled_steps": self.filled_steps,
            "obs": {k: v[: self.filled_steps].cpu() for k, v in self.obs.items()},
            "actions": self.actions[: self.filled_steps].cpu(),
            "zs": self.zs[: self.filled_steps].cpu(),
            "terminated": self.terminated[: self.filled_steps].cpu(),
            "valid_next": self.valid_next[: self.filled_steps].cpu(),
            "aux_rewards": {
                k: v[: self.filled_steps].cpu() for k, v in self.aux_rewards.items()
            },
        }
        tmp = path.with_suffix(path.suffix + ".tmp")
        torch.save(payload, tmp)
        tmp.replace(path)

    def load(self, path: str | Path) -> None:
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        fmt = payload.get("format", "1d_legacy")
        if fmt == "eval_sample_v1":
            # Slim reward-eval snapshot; caller will refill via warmup collection.
            return
        if fmt == "2d_v1" and int(payload["num_envs"]) == self.num_envs:
            steps = min(int(payload["filled_steps"]), self.num_steps)
            for k in self.obs_dims:
                self.obs[k][:steps].copy_(self._sanitize(payload["obs"][k][:steps]))
            self.actions[:steps].copy_(
                self._sanitize(payload["actions"][:steps], clamp_abs=10.0)
            )
            self.zs[:steps].copy_(self._sanitize(payload["zs"][:steps], clamp_abs=1e3))
            self.terminated[:steps].copy_(
                payload["terminated"][:steps].to(self.device, torch.bool)
            )
            self.valid_next[:steps].copy_(
                payload["valid_next"][:steps].to(self.device, torch.bool)
            )
            for name in self.aux_reward_names:
                if name in payload["aux_rewards"]:
                    self.aux_rewards[name][:steps].copy_(
                        torch.nan_to_num(
                            payload["aux_rewards"][name][:steps].to(
                                self.device, torch.float32
                            ),
                            nan=0.0,
                            posinf=0.0,
                            neginf=0.0,
                        ).clamp(-1e4, 1e4)
                    )
            self.filled_steps = steps
            self.cursor = int(payload["cursor"]) % self.num_steps
            self._prev_next_state = None
            return
        # Legacy 1D checkpoint: reshape consecutive [T * N] blocks if divisible by num_envs.
        size = int(payload.get("size", 0))
        steps = min(size // self.num_envs, self.num_steps)
        if steps < 2:
            return
        n_use = steps * self.num_envs
        for k in self.obs_dims:
            self.obs[k][:steps].copy_(
                self._sanitize(payload["obs"][k][:n_use]).view(steps, self.num_envs, -1)
            )
        self.actions[:steps].copy_(
            self._sanitize(payload["actions"][:n_use], clamp_abs=10.0).view(
                steps, self.num_envs, self.action_dim
            )
        )
        self.zs[:steps].copy_(
            self._sanitize(payload["zs"][:n_use], clamp_abs=1e3).view(
                steps, self.num_envs, self.z_dim
            )
        )
        self.terminated[:steps].copy_(
            payload["terminated"][:n_use]
            .to(self.device, torch.bool)
            .view(steps, self.num_envs, 1)
        )
        for name in self.aux_reward_names:
            if name in payload["aux_rewards"]:
                self.aux_rewards[name][:steps].copy_(
                    torch.nan_to_num(
                        payload["aux_rewards"][name][:n_use].to(
                            self.device, torch.float32
                        ),
                        nan=0.0,
                        posinf=0.0,
                        neginf=0.0,
                    )
                    .clamp(-1e4, 1e4)
                    .view(steps, self.num_envs, 1)
                )
        # Verify step continuity against legacy next_obs["state"] so no reset edges are sampled.
        if "next_obs" in payload and "state" in payload["next_obs"]:
            next_st = (
                payload["next_obs"]["state"][:n_use]
                .to(self.device, torch.float32)
                .view(steps, self.num_envs, -1)
            )
            cur_st = self.obs["state"][:steps].to(torch.float32)
            self.valid_next[: steps - 1].copy_(
                (cur_st[1:] - next_st[:-1]).abs().max(dim=-1).values < 1e-2
            )
            self.valid_next[steps - 1].fill_(False)
        else:
            self.valid_next[: steps - 1].fill_(True)
            self.valid_next[steps - 1].fill_(False)
        self.filled_steps = steps
        self.cursor = steps % self.num_steps
        self._prev_next_state = None
