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

"""Unit tests for standalone MJLab Q1 spec, motion library, and RLinf env registry."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from rlinf.envs import SupportedEnvType, get_env_cls
from rlinf.envs.sim.mjlab import MJLabQ1BFMEnv
from rlinf.envs.sim.mjlab.motion_lib import (
    Q1MotionLib,
    calc_heading_quat_inv,
    quat_mul,
    quat_rotate,
    quat_rotate_inverse,
    quat_slerp_np,
    quat_to_tan_norm,
    quat_xyzw_to_wxyz,
    select_q1_clip_names,
)
from rlinf.envs.sim.mjlab.q1_spec import (
    Q1_JOINT_NAMES,
    Q1_NUM_DOF,
    Q1_TRACKED_BODIES,
    load_q1_hardware_profile,
)

Q1_DATA_ROOT = Path("/data/kk/data/blinkmimic_q1/20261107")


def test_mjlab_env_registry():
    assert SupportedEnvType("mjlab") == SupportedEnvType.MJLAB
    cfg = OmegaConf.create({"init_params": {"id": "Q1-BFMZero-v1"}})
    assert get_env_cls("mjlab", cfg) is MJLabQ1BFMEnv


def test_q1_spec_waist_order_and_fallback_profile():
    assert Q1_NUM_DOF == 22
    assert Q1_JOINT_NAMES[12] == "waist_roll_joint"
    assert Q1_JOINT_NAMES[13] == "waist_yaw_joint"
    profile = load_q1_hardware_profile(None)
    assert len(profile.home_pos) == 22
    assert len(profile.kp) == 22
    assert len(profile.kd) == 22
    assert len(profile.effort_limit) == 22


def test_quaternion_helpers_and_clip_selection():
    xyzw = np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32)
    wxyz = quat_xyzw_to_wxyz(xyzw)
    np.testing.assert_allclose(wxyz, [[1.0, 0.0, 0.0, 0.0]])

    q0 = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    q1 = np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32)
    mid = quat_slerp_np(q0, q1, np.array([0.5], dtype=np.float32))
    np.testing.assert_allclose(np.linalg.norm(mid, axis=-1), [1.0], atol=1e-5)

    grav = torch.tensor([[0.0, 0.0, -1.0]])
    rot = quat_rotate_inverse(torch.tensor([[1.0, 0.0, 0.0, 0.0]]), grav)
    torch.testing.assert_close(rot, grav)

    # Heading-only inverse removes 90-deg yaw while preserving world +Z pitch/roll
    yaw90 = torch.tensor([[np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)]], dtype=torch.float32)
    h_inv = calc_heading_quat_inv(yaw90)
    torch.testing.assert_close(
        quat_rotate(h_inv, torch.tensor([[0.0, 1.0, 0.5]])),
        torch.tensor([[1.0, 0.0, 0.5]]),
        atol=1e-5,
        rtol=1e-5,
    )
    tan_norm = quat_to_tan_norm(quat_mul(h_inv, yaw90))
    torch.testing.assert_close(
        tan_norm,
        torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0, 1.0]]),
        atol=1e-5,
        rtol=1e-5,
    )

    fake_manifest = {
        "clips": {
            "walk1_subject1": {"group": "lafan1"},
            "fallAndGetUp1_subject1": {"group": "lafan1"},
            "dance1_subject1": {"group": "lafan1"},
            "dance_seed_001": {"group": "seed"},
            "standing": {"group": "standing"},
        }
    }
    selected = select_q1_clip_names(
        fake_manifest,
        include_groups=("lafan1", "seed", "standing"),
        max_clips_per_group=2,
    )
    assert "standing" in selected
    assert "dance_seed_001" in selected
    assert len(selected) == 4


@pytest.mark.skipif(
    not Q1_DATA_ROOT.is_dir(),
    reason="Q1 motion dataset not mounted at /data/kk/data/blinkmimic_q1/20261107",
)
def test_q1_motion_lib_loads_walk_getup_dance_with_mujoco_fk(tmp_path: Path):
    profile = load_q1_hardware_profile(Q1_DATA_ROOT)
    assert profile.joint_names == Q1_JOINT_NAMES

    mlib = Q1MotionLib(
        asset_root=Q1_DATA_ROOT,
        device="cpu",
        target_fps=50.0,
        include_groups=("lafan1", "standing", "floor_fold", "seed"),
        include_prefixes=("walk1_", "fallAndGetUp1_", "dance1_", "standing", "dance_seed_dance_basic_chaines_180_R_001__A306"),
        max_clips_per_group=2,
        max_total_clips=6,
        cache_dir=tmp_path,
        default_joint_pos=profile.home_pos,
    )
    assert mlib.num_motions >= 4
    assert mlib.total_frames > 100
    assert torch.isfinite(mlib.body_pos_w).all()
    assert mlib.body_pos_w.shape[1:] == (len(Q1_TRACKED_BODIES), 3)

    m_ids, f_ids = mlib.sample_frames(8)
    batch = mlib.get_frame_batch(m_ids, f_ids)
    ref_obs = mlib.build_reference_observations(batch)
    assert ref_obs["state"].shape == (8, 50)
    assert ref_obs["privileged_state"].shape == (8, 222)
    assert torch.isfinite(ref_obs["state"]).all()
    assert torch.isfinite(ref_obs["privileged_state"]).all()

    # Cache hit on second load
    mlib2 = Q1MotionLib(
        asset_root=Q1_DATA_ROOT,
        device="cpu",
        target_fps=50.0,
        include_groups=("lafan1", "standing", "floor_fold", "seed"),
        include_prefixes=("walk1_", "fallAndGetUp1_", "dance1_", "standing", "dance_seed_dance_basic_chaines_180_R_001__A306"),
        max_clips_per_group=2,
        max_total_clips=6,
        cache_dir=tmp_path,
        default_joint_pos=profile.home_pos,
    )
    assert mlib2.clip_names == mlib.clip_names
    torch.testing.assert_close(mlib2.body_pos_w, mlib.body_pos_w)

    # Test all 3 configurable ResetSampler modes
    from rlinf.envs.sim.mjlab.reset_sampler import build_reset_sampler

    for mode in ("category_weighted", "uniform", "return_prioritized"):
        sampler = build_reset_sampler({"type": mode, "update_interval": 1}, mlib)
        sm_ids, sf_ids = sampler.sample(16)
        assert sm_ids.shape == (16,) and sf_ids.shape == (16,)
        assert (sm_ids >= 0).all() and (sm_ids < mlib.num_motions).all()
        assert (sf_ids >= 0).all() and (sf_ids < mlib.lengths[sm_ids]).all()
        if mode == "return_prioritized":
            # Failing bin 0 should increase its probability relative to succeeding bins
            zero_m = torch.zeros(4, dtype=torch.long)
            zero_f = torch.zeros(4, dtype=torch.long)
            sampler.record_feedback(
                motion_ids=zero_m,
                frame_ids=zero_f,
                rewards=torch.zeros(4),
                failed=torch.ones(4, dtype=torch.bool),
                clip_end=torch.zeros(4, dtype=torch.bool),
                timed_out=torch.zeros(4, dtype=torch.bool),
            )
            assert sampler.probs[0].item() > sampler.probs[-1].item()
            sd = sampler.state_dict()
            sampler2 = build_reset_sampler({"type": mode, "update_interval": 1}, mlib)
            sampler2.load_state_dict(sd)
            torch.testing.assert_close(sampler2.probs, sampler.probs)
