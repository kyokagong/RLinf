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

"""Configurable reference-frame reset samplers for MJLab Q1 BFM-Zero."""

from __future__ import annotations

from typing import Any, Mapping

import torch
import torch.distributed as dist

from .motion_lib import Q1MotionLib


class BaseResetSampler:
    """Interface for selecting ``(motion_ids, frame_offsets)`` on environment reset."""

    def sample(
        self, n: int, generator: torch.Generator | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    def record_feedback(
        self,
        motion_ids: torch.Tensor,
        frame_ids: torch.Tensor,
        rewards: torch.Tensor,
        failed: torch.Tensor,
        clip_end: torch.Tensor,
        timed_out: torch.Tensor,
    ) -> None:
        return None

    def state_dict(self) -> dict[str, Any]:
        return {}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        return None


class CategoryWeightedResetSampler(BaseResetSampler):
    """Default BFM-Zero sampler using ``Q1MotionLib`` category weights (unsupervised)."""

    def __init__(self, motion_lib: Q1MotionLib) -> None:
        self.motion_lib = motion_lib

    def sample(
        self, n: int, generator: torch.Generator | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.motion_lib.sample_frames(n, generator=generator)


class UniformResetSampler(BaseResetSampler):
    """Samples frames uniformly across all frames in the loaded motion library."""

    def __init__(self, motion_lib: Q1MotionLib) -> None:
        self.motion_lib = motion_lib
        self.clip_ends = torch.cumsum(motion_lib.lengths, dim=0)
        self.clip_starts = torch.cat(
            (
                torch.zeros(1, dtype=torch.long, device=motion_lib.device),
                self.clip_ends[:-1],
            )
        )
        self.total_frames = int(self.clip_ends[-1].item())

    def sample(
        self, n: int, generator: torch.Generator | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.total_frames <= 1:
            zeros = torch.zeros(n, dtype=torch.long, device=self.motion_lib.device)
            return zeros, zeros
        flat_idx = torch.randint(
            0,
            self.total_frames,
            (n,),
            device=self.motion_lib.device,
            generator=generator,
        )
        motion_ids = torch.searchsorted(self.clip_ends, flat_idx, right=True)
        motion_ids = motion_ids.clamp(max=self.motion_lib.num_motions - 1)
        frame_ids = flat_idx - self.clip_starts[motion_ids]
        max_f = (self.motion_lib.lengths[motion_ids] - 2).clamp_min(0)
        return motion_ids, torch.minimum(frame_ids, max_f)


class ReturnPrioritizedResetSampler(BaseResetSampler):
    """Difficulty-prioritized bin sampler driven by tracking feedback on ``traj_envs``.

    Divides the motion library timeline into fixed-length bins, tracks an
    exponential moving estimate of bin return from dynamic trajectory rollouts,
    and mixes uniform exploration with softmax focus on low-return bins.
    """

    def __init__(
        self,
        motion_lib: Q1MotionLib,
        bin_frames: int = 10,
        memory: float = 256.0,
        steepness: float = 10.0,
        explore: float = 0.5,
        keep: float = 0.1,
        update_interval: int = 20,
        group: dist.ProcessGroup | None = None,
    ) -> None:
        self.motion_lib = motion_lib
        self.device = motion_lib.device
        self.group = group
        self.bin_frames = max(1, int(bin_frames))
        self.memory = float(memory)
        self.steepness = float(steepness)
        self.explore = float(explore)
        self.keep = float(keep)
        self.update_interval = max(1, int(update_interval))

        self.clip_ends = torch.cumsum(motion_lib.lengths, dim=0)
        self.clip_starts = torch.cat(
            (
                torch.zeros(1, dtype=torch.long, device=self.device),
                self.clip_ends[:-1],
            )
        )
        self.total_frames = int(self.clip_ends[-1].item())
        self.bin_count = max(1, self.total_frames // self.bin_frames + 1)

        self.value = torch.ones(self.bin_count, dtype=torch.float32, device=self.device)
        self.count = torch.zeros(self.bin_count, dtype=torch.float32, device=self.device)
        self.effort = torch.zeros(
            self.bin_count, dtype=torch.float64, device=self.device
        )
        self.probs = torch.full(
            (self.bin_count,), 1.0 / self.bin_count, dtype=torch.float32, device=self.device
        )
        self._pending_sum = torch.zeros(
            self.bin_count, dtype=torch.float32, device=self.device
        )
        self._pending_cnt = torch.zeros(
            self.bin_count, dtype=torch.float32, device=self.device
        )
        self._steps_since_fold = 0

    def _to_bins(
        self, motion_ids: torch.Tensor, frame_ids: torch.Tensor
    ) -> torch.Tensor:
        flat = self.clip_starts[motion_ids] + frame_ids
        return (flat // self.bin_frames).clamp(0, self.bin_count - 1)

    @torch.no_grad()
    def sample(
        self, n: int, generator: torch.Generator | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.total_frames <= 1:
            zeros = torch.zeros(n, dtype=torch.long, device=self.device)
            return zeros, zeros
        bins = torch.multinomial(
            self.probs, n, replacement=True, generator=generator
        )
        low = (bins * self.bin_frames).clamp(max=self.total_frames - 1)
        high = ((bins + 1) * self.bin_frames).clamp(max=self.total_frames)
        span = (high - low).clamp(min=1)
        jitter = (
            torch.rand(n, device=self.device, generator=generator) * span
        ).long()
        flat_idx = (low + jitter).clamp(max=self.total_frames - 1)
        motion_ids = torch.searchsorted(self.clip_ends, flat_idx, right=True)
        motion_ids = motion_ids.clamp(max=self.motion_lib.num_motions - 1)
        frame_ids = flat_idx - self.clip_starts[motion_ids]
        max_f = (self.motion_lib.lengths[motion_ids] - 2).clamp_min(0)
        return motion_ids, torch.minimum(frame_ids, max_f)

    @torch.no_grad()
    def record_feedback(
        self,
        motion_ids: torch.Tensor,
        frame_ids: torch.Tensor,
        rewards: torch.Tensor,
        failed: torch.Tensor,
        clip_end: torch.Tensor,
        timed_out: torch.Tensor,
    ) -> None:
        if motion_ids.numel() == 0:
            return
        bins = self._to_bins(motion_ids, frame_ids)
        # Penalize failed frames so failing regions receive higher reset priority.
        score = torch.where(failed, torch.zeros_like(rewards), rewards.clamp(0.0, 1.0))
        self._pending_sum.index_add_(0, bins, score.float())
        self._pending_cnt.index_add_(
            0, bins, torch.ones_like(score, dtype=torch.float32)
        )
        self._steps_since_fold += 1
        if self._steps_since_fold >= self.update_interval:
            self._fold()
            self._steps_since_fold = 0

    def _fold(self) -> None:
        if self.group is not None and dist.is_initialized():
            dist.all_reduce(self._pending_sum, op=dist.ReduceOp.SUM, group=self.group)
            dist.all_reduce(self._pending_cnt, op=dist.ReduceOp.SUM, group=self.group)
        seen = self._pending_cnt > 0
        if seen.any():
            batch_mean = self._pending_sum[seen] / self._pending_cnt[seen]
            new_cnt = (self.count[seen] + self._pending_cnt[seen]).clamp(
                max=self.memory
            )
            alpha = (self._pending_cnt[seen] / new_cnt.clamp_min(1.0)).clamp(0.0, 1.0)
            self.value[seen] = (1.0 - alpha) * self.value[seen] + alpha * batch_mean
            self.count[seen] = new_cnt
        self._pending_sum.zero_()
        self._pending_cnt.zero_()

        # Softmax focus on low-value (hard) bins + uniform exploration + effort keep.
        logits = -self.steepness * (self.value - self.value.min())
        focus = torch.softmax(logits, dim=0)
        self.effort += focus.double()
        uniform = torch.full_like(focus, 1.0 / self.bin_count)
        keep_sum = self.effort.sum()
        keep_dist = (
            (self.effort / keep_sum).float() if keep_sum > 0 else uniform
        )
        probs = (
            self.explore * uniform
            + (1.0 - self.explore - self.keep) * focus
            + self.keep * keep_dist
        )
        self.probs = (probs / probs.sum().clamp_min(1e-8)).clamp_min(1e-8)

    def state_dict(self) -> dict[str, Any]:
        return {
            "value": self.value.cpu(),
            "count": self.count.cpu(),
            "effort": self.effort.cpu(),
            "probs": self.probs.cpu(),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if "value" in state and state["value"].shape == self.value.shape:
            self.value.copy_(state["value"].to(self.device))
            self.count.copy_(state["count"].to(self.device))
            self.effort.copy_(state["effort"].to(self.device))
            self.probs.copy_(state["probs"].to(self.device))


def build_reset_sampler(
    sampler_cfg: Mapping[str, Any] | None,
    motion_lib: Q1MotionLib,
    group: dist.ProcessGroup | None = None,
) -> BaseResetSampler:
    """Build a reset sampler from ``env.train.init_params.reset_sampler``."""
    cfg = dict(sampler_cfg or {})
    sampler_type = str(cfg.get("type", "category_weighted")).strip().lower()
    if sampler_type == "category_weighted":
        return CategoryWeightedResetSampler(motion_lib)
    if sampler_type == "uniform":
        return UniformResetSampler(motion_lib)
    if sampler_type == "return_prioritized":
        return ReturnPrioritizedResetSampler(
            motion_lib=motion_lib,
            bin_frames=int(cfg.get("bin_frames", 10)),
            memory=float(cfg.get("memory", 256.0)),
            steepness=float(cfg.get("steepness", 10.0)),
            explore=float(cfg.get("explore", 0.5)),
            keep=float(cfg.get("keep", 0.1)),
            update_interval=int(cfg.get("update_interval", 20)),
            group=group,
        )
    raise ValueError(
        "Unsupported reset_sampler.type; expected one of "
        "('category_weighted', 'uniform', 'return_prioritized'), "
        f"got {sampler_type!r}."
    )
