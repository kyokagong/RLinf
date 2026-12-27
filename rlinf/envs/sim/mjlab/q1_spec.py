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

"""Qiyuan Q1 (22-DoF) physical specification and MJLab entity builder."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

Q1_JOINT_NAMES: tuple[str, ...] = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_roll_joint",
    "waist_yaw_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
)

Q1_TRACKED_BODIES: tuple[str, ...] = (
    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
)

Q1_FOOT_GEOM_REGEX = r"^(left|right)_foot[1-7]_collision$"
Q1_ROOT_BODY = "pelvis"
Q1_ANCHOR_BODY = "torso_link"
Q1_NUM_DOF = len(Q1_JOINT_NAMES)
Q1_DEFAULT_INIT_HEIGHT = 0.42
Q1_PHYSICS_DT = 0.002
Q1_DECIMATION = 10
Q1_POLICY_DT = Q1_PHYSICS_DT * Q1_DECIMATION
Q1_DEFAULT_ACTION_SCALE = 0.25

# Fallback nominal PD gains matching body_training_reference.json when running
# unit tests without mounting the full hardware JSON directory.
Q1_DEFAULT_HOME_POS: tuple[float, ...] = (
    -0.09, -0.02, -0.02, 0.22, -0.13, 0.0,
    -0.09, 0.02, 0.02, 0.22, -0.13, 0.0,
    0.0, 0.0,
    0.0, 0.18, 0.0, 1.40,
    0.0, -0.18, 0.0, 1.40,
)
Q1_DEFAULT_KP: tuple[float, ...] = (
    30.0, 30.0, 30.0, 30.0, 20.0, 20.0,
    30.0, 30.0, 30.0, 30.0, 20.0, 20.0,
    80.0, 30.0,
    20.0, 20.0, 20.0, 20.0,
    20.0, 20.0, 20.0, 20.0,
)
Q1_DEFAULT_KD: tuple[float, ...] = (
    1.5, 1.5, 1.5, 1.5, 2.0, 2.0,
    1.5, 1.5, 1.5, 1.5, 2.0, 2.0,
    3.5, 1.5,
    0.8, 0.8, 0.8, 0.8,
    0.8, 0.8, 0.8, 0.8,
)
Q1_DEFAULT_EFFORT_LIMIT: tuple[float, ...] = (
    36.0, 36.0, 24.0, 36.0, 21.0, 20.0,
    36.0, 36.0, 24.0, 36.0, 21.0, 20.0,
    36.0, 24.0,
    16.0, 16.0, 16.0, 16.0,
    16.0, 16.0, 16.0, 16.0,
)


@dataclass(frozen=True)
class Q1HardwareProfile:
    """Validated per-joint PD and home pose constants for Qiyuan Q1."""

    joint_names: tuple[str, ...]
    home_pos: tuple[float, ...]
    kp: tuple[float, ...]
    kd: tuple[float, ...]
    effort_limit: tuple[float, ...]
    armature: float = 0.002


def load_q1_hardware_profile(asset_root: str | Path | None = None) -> Q1HardwareProfile:
    """Load Q1 per-joint PD gains and home pose from hardware JSON if present."""
    if asset_root is None:
        return Q1HardwareProfile(
            joint_names=Q1_JOINT_NAMES,
            home_pos=Q1_DEFAULT_HOME_POS,
            kp=Q1_DEFAULT_KP,
            kd=Q1_DEFAULT_KD,
            effort_limit=Q1_DEFAULT_EFFORT_LIMIT,
        )

    profile_path = Path(asset_root) / "hardware" / "body_training_reference.json"
    if not profile_path.is_file():
        raise FileNotFoundError(
            f"Expected Q1 hardware profile at {profile_path}, but it does not exist."
        )
    data = json.loads(profile_path.read_text(encoding="utf-8"))
    joint_order = tuple(data["joint_order"])
    if joint_order != Q1_JOINT_NAMES:
        raise ValueError(
            f"Q1 hardware profile joint_order mismatch: expected {Q1_JOINT_NAMES}, "
            f"got {joint_order}."
        )
    joints = data["joints"]
    if tuple(j["name"] for j in joints) != Q1_JOINT_NAMES:
        raise ValueError("Q1 hardware profile joints list order does not match joint_order.")

    return Q1HardwareProfile(
        joint_names=Q1_JOINT_NAMES,
        home_pos=tuple(float(j["home_rad"]) for j in joints),
        kp=tuple(float(j["kp"]) for j in joints),
        kd=tuple(float(j["kd"]) for j in joints),
        effort_limit=tuple(float(j["software_effort_limit_nm"]) for j in joints),
    )


def build_q1_entity_cfg(asset_root: str | Path, mjcf_path: str | Path | None = None):
    """Build an MJLab EntityCfg for Qiyuan Q1 with calibrated position PD actuators."""
    import mujoco
    from mjlab.actuator import BuiltinPositionActuatorCfg
    from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
    from mjlab.utils.spec_config import CollisionCfg

    root = Path(asset_root)
    xml_path = Path(mjcf_path) if mjcf_path is not None else root / "robot" / "q1.xml"
    if not xml_path.is_file():
        raise FileNotFoundError(f"Q1 MJCF not found at {xml_path}.")
    profile = load_q1_hardware_profile(root)

    def _get_spec():
        return mujoco.MjSpec.from_file(str(xml_path))

    actuators = tuple(
        BuiltinPositionActuatorCfg(
            target_names_expr=(name,),
            stiffness=kp,
            damping=kd,
            effort_limit=effort,
            armature=profile.armature,
        )
        for name, kp, kd, effort in zip(
            profile.joint_names,
            profile.kp,
            profile.kd,
            profile.effort_limit,
        )
    )
    joint_pos = dict(zip(profile.joint_names, profile.home_pos))

    return EntityCfg(
        init_state=EntityCfg.InitialStateCfg(
            pos=(0.0, 0.0, Q1_DEFAULT_INIT_HEIGHT),
            joint_pos=joint_pos,
            joint_vel={".*": 0.0},
        ),
        spec_fn=_get_spec,
        collisions=(
            CollisionCfg(
                geom_names_expr=(".*_collision",),
                contype=1,
                conaffinity=1,
                condim={".*_collision": 3},
                priority={Q1_FOOT_GEOM_REGEX: 1, ".*": 0},
                friction={Q1_FOOT_GEOM_REGEX: (0.8,), ".*_collision": (0.7,)},
            ),
        ),
        articulation=EntityArticulationInfoCfg(
            actuators=actuators,
            soft_joint_pos_limit_factor=0.9,
        ),
    )
