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

"""Pure-PyTorch + MuJoCo motion library for Qiyuan Q1 (zero UFO dependency)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from rlinf.utils.logging import get_logger

from .q1_spec import (
    Q1_DEFAULT_HOME_POS,
    Q1_JOINT_NAMES,
    Q1_NUM_DOF,
    Q1_POLICY_DT,
    Q1_TRACKED_BODIES,
)

logger = get_logger()


def quat_xyzw_to_wxyz(quat_xyzw: np.ndarray) -> np.ndarray:
    """Convert quaternion(s) from [x, y, z, w] to [w, x, y, z]."""
    return np.concatenate([quat_xyzw[..., 3:4], quat_xyzw[..., :3]], axis=-1)


def quat_normalize(q: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Normalize wxyz quaternions along the last dimension."""
    return q / q.norm(dim=-1, keepdim=True).clamp_min(eps)


def quat_conjugate(q: torch.Tensor) -> torch.Tensor:
    """Conjugate of unit wxyz quaternion(s)."""
    return torch.cat([q[..., :1], -q[..., 1:]], dim=-1)


def quat_mul(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Hamilton product of wxyz quaternions."""
    w1, x1, y1, z1 = q1.unbind(-1)
    w2, x2, y2, z2 = q2.unbind(-1)
    return torch.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dim=-1,
    )


def quat_rotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate 3D vector(s) ``v`` by unit wxyz quaternion(s) ``q``."""
    q_w = q[..., :1]
    q_vec = q[..., 1:]
    a = v * (2.0 * q_w * q_w - 1.0)
    b = torch.cross(q_vec, v, dim=-1) * (2.0 * q_w)
    c = q_vec * (torch.sum(q_vec * v, dim=-1, keepdim=True) * 2.0)
    return a + b + c


def quat_rotate_inverse(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate 3D vector(s) ``v`` from world frame into body frame defined by wxyz ``q``."""
    q_w = q[..., :1]
    q_vec = q[..., 1:]
    a = v * (2.0 * q_w * q_w - 1.0)
    b = torch.cross(q_vec, v, dim=-1) * (2.0 * q_w)
    c = q_vec * (torch.sum(q_vec * v, dim=-1, keepdim=True) * 2.0)
    return a - b + c


def calc_heading_quat_inv(q: torch.Tensor) -> torch.Tensor:
    """Return wxyz quaternion removing only yaw (heading) around world +Z."""
    ref_x = torch.zeros_like(q[..., :3])
    ref_x[..., 0] = 1.0
    rot_x = quat_rotate(q, ref_x)
    heading = torch.atan2(rot_x[..., 1], rot_x[..., 0])
    half = -0.5 * heading
    zeros = torch.zeros_like(half)
    return torch.stack([torch.cos(half), zeros, zeros, torch.sin(half)], dim=-1)


def quat_to_tan_norm(q: torch.Tensor) -> torch.Tensor:
    """Represent wxyz quaternion(s) as 6D [tangent(+X), normal(+Z)] rotation vectors."""
    ref_tan = torch.zeros_like(q[..., :3])
    ref_tan[..., 0] = 1.0
    ref_norm = torch.zeros_like(q[..., :3])
    ref_norm[..., 2] = 1.0
    return torch.cat([quat_rotate(q, ref_tan), quat_rotate(q, ref_norm)], dim=-1)


def quat_slerp_np(q0: np.ndarray, q1: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Vectorized spherical linear interpolation for wxyz quaternions."""
    q0 = q0 / np.maximum(np.linalg.norm(q0, axis=-1, keepdims=True), 1e-8)
    q1 = q1 / np.maximum(np.linalg.norm(q1, axis=-1, keepdims=True), 1e-8)
    dot = np.sum(q0 * q1, axis=-1, keepdims=True)
    neg = dot < 0.0
    q1 = np.where(neg, -q1, q1)
    dot = np.clip(np.abs(dot), -1.0, 1.0)

    theta = np.arccos(dot)
    sin_theta = np.sin(theta)
    a = alpha[..., None]
    small = sin_theta < 1e-4
    w0 = np.where(small, 1.0 - a, np.sin((1.0 - a) * theta) / np.where(small, 1.0, sin_theta))
    w1 = np.where(small, a, np.sin(a * theta) / np.where(small, 1.0, sin_theta))
    out = w0 * q0 + w1 * q1
    return out / np.maximum(np.linalg.norm(out, axis=-1, keepdims=True), 1e-8)


def _quat_ang_vel_world_np(quats_wxyz: np.ndarray, dt: float) -> np.ndarray:
    """Estimate world-frame angular velocity from consecutive wxyz quaternions."""
    n = quats_wxyz.shape[0]
    if n < 2:
        return np.zeros((n, 3), dtype=np.float32)
    q0 = quats_wxyz[:-1]
    q1 = quats_wxyz[1:]
    # Ensure shortest arc
    dot = np.sum(q0 * q1, axis=-1, keepdims=True)
    q1 = np.where(dot < 0.0, -q1, q1)
    # dq = q1 * conj(q0)
    w0, x0, y0, z0 = q0[:, 0], -q0[:, 1], -q0[:, 2], -q0[:, 3]
    w1, x1, y1, z1 = q1[:, 0], q1[:, 1], q1[:, 2], q1[:, 3]
    dw = np.clip(w1 * w0 - x1 * x0 - y1 * y0 - z1 * z0, -1.0, 1.0)
    dx = w1 * x0 + x1 * w0 + y1 * z0 - z1 * y0
    dy = w1 * y0 - x1 * z0 + y1 * w0 + z1 * x0
    dz = w1 * z0 + x1 * y0 - y1 * x0 + z1 * w0
    vec = np.stack([dx, dy, dz], axis=-1)
    norm = np.linalg.norm(vec, axis=-1, keepdims=True)
    angle = 2.0 * np.arctan2(norm, np.maximum(np.abs(dw[:, None]), 1e-8))
    axis = vec / np.maximum(norm, 1e-8)
    omega = np.where(norm < 1e-7, 2.0 * vec / dt, axis * (angle / dt))
    return np.concatenate([omega, omega[-1:]], axis=0).astype(np.float32)


def _resample_clip_np(
    root_pos: np.ndarray,
    root_quat_wxyz: np.ndarray,
    dof_pos: np.ndarray,
    src_fps: float,
    target_fps: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resample one motion clip from ``src_fps`` to ``target_fps``."""
    n_src = root_pos.shape[0]
    if n_src < 2 or abs(src_fps - target_fps) < 1e-3:
        return (
            root_pos.astype(np.float32),
            root_quat_wxyz.astype(np.float32),
            dof_pos.astype(np.float32),
        )
    duration = (n_src - 1) / src_fps
    n_dst = max(2, int(round(duration * target_fps)) + 1)
    t_dst = np.linspace(0.0, n_src - 1, n_dst, dtype=np.float64)
    idx0 = np.floor(t_dst).astype(np.int64)
    idx1 = np.minimum(idx0 + 1, n_src - 1)
    alpha = (t_dst - idx0).astype(np.float32)

    a = alpha[:, None]
    pos_out = (1.0 - a) * root_pos[idx0] + a * root_pos[idx1]
    dof_out = (1.0 - a) * dof_pos[idx0] + a * dof_pos[idx1]
    quat_out = quat_slerp_np(root_quat_wxyz[idx0], root_quat_wxyz[idx1], alpha)
    return (
        pos_out.astype(np.float32),
        quat_out.astype(np.float32),
        dof_out.astype(np.float32),
    )


def _compute_fk_mujoco(
    mjcf_path: Path,
    root_pos: np.ndarray,
    root_quat_wxyz: np.ndarray,
    dof_pos: np.ndarray,
    tracked_bodies: Sequence[str],
    dt: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute world-frame tracked body positions, wxyz orientations, and linear velocities."""
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(mjcf_path))
    data = mujoco.MjData(model)
    body_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) for name in tracked_bodies]
    if any(bid < 0 for bid in body_ids):
        missing = [name for name, bid in zip(tracked_bodies, body_ids) if bid < 0]
        raise ValueError(f"Tracked bodies missing from MJCF {mjcf_path}: {missing}")

    num_frames = root_pos.shape[0]
    num_bodies = len(body_ids)
    body_pos = np.empty((num_frames, num_bodies, 3), dtype=np.float32)
    body_quat = np.empty((num_frames, num_bodies, 4), dtype=np.float32)
    for t in range(num_frames):
        data.qpos[:3] = root_pos[t]
        data.qpos[3:7] = root_quat_wxyz[t]
        data.qpos[7 : 7 + Q1_NUM_DOF] = dof_pos[t]
        mujoco.mj_forward(model, data)
        body_pos[t] = data.xpos[body_ids]
        body_quat[t] = data.xquat[body_ids]

    body_vel = np.zeros_like(body_pos)
    if num_frames >= 2:
        body_vel[:-1] = (body_pos[1:] - body_pos[:-1]) / dt
        body_vel[-1] = body_vel[-2]
    return body_pos, body_quat, body_vel


def select_q1_clip_names(
    manifest: dict,
    include_groups: Sequence[str] | None = None,
    include_prefixes: Sequence[str] | None = None,
    exclude_prefixes: Sequence[str] | None = None,
    max_clips_per_group: int | None = None,
    max_total_clips: int | None = None,
) -> list[str]:
    """Select Q1 motion clip names deterministically across walking, get-up, and dance sets."""
    clips = manifest["clips"]
    selected_by_group: dict[str, list[str]] = {}
    group_set = set(include_groups) if include_groups else None
    prefix_tuple = tuple(include_prefixes) if include_prefixes else None
    exclude_tuple = tuple(exclude_prefixes) if exclude_prefixes else None

    for name in sorted(clips.keys()):
        meta = clips[name]
        group = str(meta.get("group", ""))
        if group_set is not None and group not in group_set:
            continue
        if prefix_tuple is not None and not name.startswith(prefix_tuple):
            continue
        if exclude_tuple is not None and name.startswith(exclude_tuple):
            continue
        bucket = selected_by_group.setdefault(group, [])
        if max_clips_per_group is not None and len(bucket) >= max_clips_per_group:
            continue
        bucket.append(name)

    ordered: list[str] = []
    for group in sorted(selected_by_group.keys()):
        ordered.extend(selected_by_group[group])
    if max_total_clips is not None:
        ordered = ordered[:max_total_clips]
    if not ordered:
        raise ValueError(
            f"No Q1 motion clips matched filters include_groups={include_groups}, "
            f"include_prefixes={include_prefixes}."
        )
    return ordered


@dataclass
class MotionStateBatch:
    """Batch of sampled kinematic reference states on the target device."""

    root_pos: torch.Tensor  # [B, 3]
    root_quat_wxyz: torch.Tensor  # [B, 4]
    root_lin_vel_w: torch.Tensor  # [B, 3]
    root_ang_vel_w: torch.Tensor  # [B, 3]
    dof_pos: torch.Tensor  # [B, 22]
    dof_vel: torch.Tensor  # [B, 22]
    body_pos_w: torch.Tensor  # [B, K, 3]
    body_quat_w: torch.Tensor  # [B, K, 4] wxyz
    body_vel_w: torch.Tensor  # [B, K, 3]


def classify_q1_clip_category(clip_name: str) -> str:
    """Classify a Q1 motion clip into balanced training categories."""
    if clip_name == "standing":
        return "standing"
    if clip_name == "official_lie" or clip_name.endswith("_lie"):
        return "other"
    if clip_name.startswith(("fallAndGetUp", "floor", "official_")):
        return "getup"
    if clip_name.startswith(("walk", "run", "sprint", "command_")):
        return "walk_vel"
    if clip_name.startswith("dance"):
        return "dance"
    return "other"


def _extract_getup_segments(
    root_pos: np.ndarray,
    fps: float,
    low_z_thresh: float = 0.28,
    min_low_sec: float = 0.5,
    bridge_gap_sec: float = 0.5,
    pad_before_sec: float = 1.5,
    pad_after_sec: float = 3.0,
    require_min_z: float = 0.22,
    require_end_z: float = 0.36,
) -> list[tuple[int, int]]:
    """Extract focused fall -> ground -> stand-up segments from a long LAFAN1 clip."""
    z = root_pos[:, 2]
    n = len(z)
    low = z < low_z_thresh
    min_low_frames = max(1, int(round(min_low_sec * fps)))
    bridge_frames = max(1, int(round(bridge_gap_sec * fps)))
    pad_before = int(round(pad_before_sec * fps))
    pad_after = int(round(pad_after_sec * fps))

    segments: list[tuple[int, int]] = []
    i = 0
    while i < n:
        if low[i]:
            j = i
            while j < n and (
                low[j] or (j + bridge_frames < n and low[j : j + bridge_frames].any())
            ):
                j += 1
            if j - i >= min_low_frames:
                s = max(0, i - pad_before)
                e = min(n, j + pad_after)
                if float(z[s:e].min()) < require_min_z and float(z[e - 1]) > require_end_z:
                    segments.append((s, e))
            i = j
        else:
            i += 1
    return segments


class Q1MotionLib:
    """Vectorized GPU motion library built directly from Q1 manifest/CSV files."""

    def __init__(
        self,
        asset_root: str | Path,
        device: str | torch.device = "cpu",
        target_fps: float = 1.0 / Q1_POLICY_DT,
        include_groups: Sequence[str] | None = (
            "lafan1",
            "official",
            "standing",
        ),
        include_prefixes: Sequence[str] | None = None,
        exclude_prefixes: Sequence[str] | None = ("fallAndGetUp",),
        max_clips_per_group: int | None = None,
        max_total_clips: int | None = None,
        min_frames: int = 8,
        cache_dir: str | Path | None = None,
        default_joint_pos: Sequence[float] = Q1_DEFAULT_HOME_POS,
        category_weights: dict[str, float] | None = None,
        slice_getup_clips: bool = True,
    ) -> None:
        self.asset_root = Path(asset_root)
        self.device = torch.device(device)
        self.target_fps = float(target_fps)
        self.dt = 1.0 / self.target_fps
        self.slice_getup_clips = bool(slice_getup_clips)
        self.category_weights = (
            {k: float(v) for k, v in category_weights.items()}
            if category_weights is not None
            else {
                "walk_vel": 0.38,
                "getup": 0.30,
                "dance": 0.22,
                "standing": 0.06,
                "other": 0.04,
            }
        )
        self.default_joint_pos = torch.tensor(
            default_joint_pos, dtype=torch.float32, device=self.device
        )

        manifest_path = self.asset_root / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Q1 motion manifest not found: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if tuple(manifest["joint_names"]) != Q1_JOINT_NAMES:
            raise ValueError("Q1 manifest joint_names does not match Q1_JOINT_NAMES.")
        if manifest.get("root_quat_order", "xyzw") != "xyzw":
            raise ValueError(
                f"Expected manifest root_quat_order='xyzw', got {manifest.get('root_quat_order')!r}."
            )

        self.clip_names = select_q1_clip_names(
            manifest,
            include_groups=include_groups,
            include_prefixes=include_prefixes,
            exclude_prefixes=exclude_prefixes,
            max_clips_per_group=max_clips_per_group,
            max_total_clips=max_total_clips,
        )

        cache_path = None
        if cache_dir is not None:
            key_src = json.dumps(
                {
                    "schema_version": 2,
                    "root": str(self.asset_root.resolve()),
                    "fps": self.target_fps,
                    "clips": self.clip_names,
                    "min_frames": min_frames,
                    "slice_getup_clips": self.slice_getup_clips,
                },
                sort_keys=True,
            ).encode("utf-8")
            cache_key = hashlib.sha256(key_src).hexdigest()[:16]
            cache_path = Path(cache_dir) / f"q1_motion_cache_{cache_key}.pt"

        if cache_path is not None and cache_path.is_file():
            payload = torch.load(cache_path, map_location="cpu", weights_only=False)
            self._load_payload(payload)
            logger.info(
                f"Loaded Q1MotionLib cache ({self.num_motions} clips, "
                f"{self.total_frames} frames @ {self.target_fps:.1f}Hz) from {cache_path}"
            )
            return

        mjcf_path = self.asset_root / "robot" / "q1.xml"
        motions_dir = self.asset_root / "motions"
        default_fps = float(manifest.get("fps", 30.0))

        root_pos_list: list[np.ndarray] = []
        root_quat_list: list[np.ndarray] = []
        root_lin_vel_list: list[np.ndarray] = []
        root_ang_vel_list: list[np.ndarray] = []
        dof_pos_list: list[np.ndarray] = []
        dof_vel_list: list[np.ndarray] = []
        body_pos_list: list[np.ndarray] = []
        body_quat_list: list[np.ndarray] = []
        body_vel_list: list[np.ndarray] = []
        lengths: list[int] = []
        kept_names: list[str] = []

        for name in self.clip_names:
            csv_path = motions_dir / f"{name}.csv"
            if not csv_path.is_file():
                continue
            raw = np.loadtxt(csv_path, delimiter=",", dtype=np.float32)
            if raw.ndim == 1:
                raw = raw[None, :]
            if raw.shape[1] != 7 + Q1_NUM_DOF or raw.shape[0] < 2:
                continue
            src_fps = float(manifest["clips"][name].get("fps", default_fps))
            rp_full, rq_full, q_full = _resample_clip_np(
                raw[:, :3],
                quat_xyzw_to_wxyz(raw[:, 3:7]),
                raw[:, 7 : 7 + Q1_NUM_DOF],
                src_fps=src_fps,
                target_fps=self.target_fps,
            )
            if rp_full.shape[0] < min_frames:
                continue
            if not (
                np.isfinite(rp_full).all()
                and np.isfinite(rq_full).all()
                and np.isfinite(q_full).all()
            ):
                continue

            sub_slices: list[tuple[str, int, int]] = []
            if self.slice_getup_clips and name.startswith("fallAndGetUp"):
                segs = _extract_getup_segments(rp_full, self.target_fps)
                for seg_idx, (s_i, e_i) in enumerate(segs):
                    if e_i - s_i >= min_frames:
                        sub_slices.append((f"{name}__seg{seg_idx:02d}", s_i, e_i))
            if not sub_slices:
                sub_slices = [(name, 0, int(rp_full.shape[0]))]

            for sub_name, s_i, e_i in sub_slices:
                rp = rp_full[s_i:e_i]
                rq = rq_full[s_i:e_i]
                q = q_full[s_i:e_i]
                rlv = np.zeros_like(rp)
                rlv[:-1] = (rp[1:] - rp[:-1]) / self.dt
                rlv[-1] = rlv[-2]
                rav = _quat_ang_vel_world_np(rq, self.dt)
                dq = np.zeros_like(q)
                dq[:-1] = (q[1:] - q[:-1]) / self.dt
                dq[-1] = dq[-2]

                bpos, bquat, bvel = _compute_fk_mujoco(
                    mjcf_path, rp, rq, q, Q1_TRACKED_BODIES, self.dt
                )
                root_pos_list.append(rp)
                root_quat_list.append(rq)
                root_lin_vel_list.append(rlv)
                root_ang_vel_list.append(rav)
                dof_pos_list.append(q)
                dof_vel_list.append(dq)
                body_pos_list.append(bpos)
                body_quat_list.append(bquat)
                body_vel_list.append(bvel)
                lengths.append(int(rp.shape[0]))
                kept_names.append(sub_name)

        if not kept_names:
            raise ValueError(f"No valid Q1 motion clips could be loaded from {motions_dir}.")

        starts = np.cumsum([0] + lengths[:-1], dtype=np.int64)
        payload = {
            "clip_names": kept_names,
            "lengths": torch.tensor(lengths, dtype=torch.long),
            "starts": torch.tensor(starts, dtype=torch.long),
            "root_pos": torch.from_numpy(np.concatenate(root_pos_list, axis=0)),
            "root_quat_wxyz": torch.from_numpy(np.concatenate(root_quat_list, axis=0)),
            "root_lin_vel_w": torch.from_numpy(np.concatenate(root_lin_vel_list, axis=0)),
            "root_ang_vel_w": torch.from_numpy(np.concatenate(root_ang_vel_list, axis=0)),
            "dof_pos": torch.from_numpy(np.concatenate(dof_pos_list, axis=0)),
            "dof_vel": torch.from_numpy(np.concatenate(dof_vel_list, axis=0)),
            "body_pos_w": torch.from_numpy(np.concatenate(body_pos_list, axis=0)),
            "body_quat_w": torch.from_numpy(np.concatenate(body_quat_list, axis=0)),
            "body_vel_w": torch.from_numpy(np.concatenate(body_vel_list, axis=0)),
        }
        if cache_path is not None:
            import os

            cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = cache_path.with_suffix(f".pt.tmp.{os.getpid()}")
            torch.save(payload, tmp_path)
            tmp_path.replace(cache_path)

        self._load_payload(payload)
        logger.info(
            f"Built Q1MotionLib ({self.num_motions} clips, "
            f"{self.total_frames} frames @ {self.target_fps:.1f}Hz)"
        )

    def _load_payload(self, payload: dict) -> None:
        self.clip_names = list(payload["clip_names"])
        self.lengths = payload["lengths"].to(self.device)
        self.starts = payload["starts"].to(self.device)
        self.root_pos = payload["root_pos"].to(self.device)
        self.root_quat_wxyz = payload["root_quat_wxyz"].to(self.device)
        self.root_lin_vel_w = payload["root_lin_vel_w"].to(self.device)
        self.root_ang_vel_w = payload["root_ang_vel_w"].to(self.device)
        self.dof_pos = payload["dof_pos"].to(self.device)
        self.dof_vel = payload["dof_vel"].to(self.device)
        self.body_pos_w = payload["body_pos_w"].to(self.device)
        self.body_quat_w = payload["body_quat_w"].to(self.device)
        self.body_vel_w = payload["body_vel_w"].to(self.device)
        self.num_motions = len(self.clip_names)
        self.total_frames = int(self.root_pos.shape[0])

        # Build category-balanced sampling probabilities over clips
        cats = [classify_q1_clip_category(n) for n in self.clip_names]
        cat_counts: dict[str, int] = {}
        for c in cats:
            cat_counts[c] = cat_counts.get(c, 0) + 1
        raw_w = [
            self.category_weights.get(c, 0.05) / max(1, cat_counts[c]) for c in cats
        ]
        w_sum = sum(raw_w)
        if w_sum <= 0.0:
            probs = [1.0 / self.num_motions] * self.num_motions
        else:
            probs = [w / w_sum for w in raw_w]
        self.clip_probs = torch.tensor(probs, dtype=torch.float32, device=self.device)

    def sample_frames(
        self,
        num_samples: int,
        margin_end: int = 2,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample ``(motion_ids, frame_indices)`` using category-balanced clip weights."""
        motion_ids = torch.multinomial(
            self.clip_probs,
            num_samples=num_samples,
            replacement=True,
            generator=generator,
        )
        max_frame = (self.lengths[motion_ids] - margin_end).clamp_min(1)
        u = torch.rand((num_samples,), device=self.device, generator=generator)
        frame_offsets = (u * max_frame.float()).long().clamp_max(max_frame - 1)
        return motion_ids, frame_offsets

    def get_frame_batch(
        self, motion_ids: torch.Tensor, frame_offsets: torch.Tensor
    ) -> MotionStateBatch:
        """Fetch kinematic state tensors for ``(motion_ids, frame_offsets)``."""
        clamped = torch.minimum(frame_offsets, self.lengths[motion_ids] - 1).clamp_min(0)
        global_idx = self.starts[motion_ids] + clamped
        return MotionStateBatch(
            root_pos=self.root_pos[global_idx],
            root_quat_wxyz=self.root_quat_wxyz[global_idx],
            root_lin_vel_w=self.root_lin_vel_w[global_idx],
            root_ang_vel_w=self.root_ang_vel_w[global_idx],
            dof_pos=self.dof_pos[global_idx],
            dof_vel=self.dof_vel[global_idx],
            body_pos_w=self.body_pos_w[global_idx],
            body_quat_w=self.body_quat_w[global_idx],
            body_vel_w=self.body_vel_w[global_idx],
        )

    def build_reference_observations(
        self,
        batch: MotionStateBatch,
        ang_vel_scale: float = 0.25,
        dof_vel_scale: float = 0.05,
    ) -> dict[str, torch.Tensor]:
        """Build noise-free reference ``state`` and ``privileged_state`` matching MJLabQ1BFMEnv."""
        n = batch.root_pos.shape[0]
        gravity_w = torch.tensor([0.0, 0.0, -1.0], device=self.device).expand(n, 3)
        projected_gravity = quat_rotate_inverse(batch.root_quat_wxyz, gravity_w)
        root_ang_vel_b = quat_rotate_inverse(batch.root_quat_wxyz, batch.root_ang_vel_w)
        root_lin_vel_b = quat_rotate_inverse(batch.root_quat_wxyz, batch.root_lin_vel_w)

        q_rel = batch.dof_pos - self.default_joint_pos
        dq_scaled = batch.dof_vel * dof_vel_scale
        ang_vel_scaled = root_ang_vel_b * ang_vel_scale
        state = torch.cat([q_rel, dq_scaled, projected_gravity, ang_vel_scaled], dim=-1)

        # Heading-aligned (yaw-removed) tracked body positions, 6D tan-norm rotations, and velocities
        rel_body_pos_w = batch.body_pos_w - batch.root_pos[:, None, :]
        heading_rot_inv = calc_heading_quat_inv(batch.root_quat_wxyz)
        hq_exp = heading_rot_inv[:, None, :].expand(-1, rel_body_pos_w.shape[1], -1)
        local_body_pos = quat_rotate(hq_exp, rel_body_pos_w).reshape(n, -1)
        local_body_rot = quat_to_tan_norm(quat_mul(hq_exp, batch.body_quat_w)).reshape(
            n, -1
        )
        local_body_vel = quat_rotate(hq_exp, batch.body_vel_w).reshape(n, -1)
        root_height = batch.root_pos[:, 2:3]

        privileged_state = torch.cat(
            [
                root_lin_vel_b,
                root_height,
                local_body_pos,
                local_body_rot,
                local_body_vel,
                state,
            ],
            dim=-1,
        )
        return {"state": state, "privileged_state": privileged_state}


def build_q1_motion_lib(env_cfg: Any, device: torch.device | str) -> Q1MotionLib:
    """Build ``Q1MotionLib`` from an ``env.train``/``env.eval`` Hydra config."""
    from .q1_spec import Q1_DECIMATION, Q1_PHYSICS_DT, load_q1_hardware_profile

    init_params = env_cfg.get("init_params", {}) or {}
    asset_root = str(
        init_params.get("asset_root", "/data/kk/data/q1_bfm_clean_v3")
    )
    sim_dt = float(init_params.get("sim_dt", Q1_PHYSICS_DT))
    decimation = int(init_params.get("decimation", Q1_DECIMATION))
    dt = sim_dt * decimation
    profile = load_q1_hardware_profile(asset_root)
    cat_weights = init_params.get("category_weights", None)
    return Q1MotionLib(
        asset_root=asset_root,
        device=device,
        target_fps=1.0 / dt,
        include_groups=init_params.get(
            "motion_groups", ("amass", "official", "lafan1", "standing")
        ),
        include_prefixes=init_params.get("motion_prefixes", None),
        exclude_prefixes=init_params.get("exclude_prefixes", None),
        max_clips_per_group=init_params.get("max_clips_per_group", None),
        max_total_clips=init_params.get("max_total_clips", None),
        cache_dir=init_params.get("motion_cache_dir", None),
        default_joint_pos=profile.home_pos,
        category_weights=dict(cat_weights) if cat_weights is not None else None,
        slice_getup_clips=bool(init_params.get("slice_getup_clips", False)),
    )
