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

"""GPU-vectorized MJLab environment for Qiyuan Q1 BFM-Zero training and evaluation."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
import torch
from omegaconf import DictConfig

from rlinf.utils.logging import get_logger

from .motion_lib import (
    Q1MotionLib,
    calc_heading_quat_inv,
    quat_conjugate,
    quat_mul,
    quat_rotate,
    quat_rotate_inverse,
    quat_to_tan_norm,
)
from .reset_sampler import BaseResetSampler, build_reset_sampler
from .q1_spec import (
    Q1_DECIMATION,
    Q1_DEFAULT_ACTION_SCALE,
    Q1_DEFAULT_INIT_HEIGHT,
    Q1_NUM_DOF,
    Q1_PHYSICS_DT,
    Q1_TRACKED_BODIES,
    build_q1_entity_cfg,
    load_q1_hardware_profile,
)

logger = get_logger()


class MJLabQ1BFMEnv(gym.Env):
    """GPU-vectorized Qiyuan Q1 MJLab environment with RSI and BFM-Zero obs/aux rewards.

    Exposes dict observations:
      - ``state``: ``[N, 50]`` proprioception ``[q-q0, dq*scale, gravity_b, ang_vel_b*scale]``
      - ``last_action``: ``[N, 22]`` previous clipped policy action
      - ``history_actor``: ``[N, history_len * 72]`` newest-first history of ``[state, last_action]``
      - ``privileged_state``: ``[N, 222]`` root lin vel, root height, heading-frame body pos/6D rot/vel, state
    """

    def __init__(
        self,
        cfg: DictConfig,
        rank: int = 0,
        num_envs: int | None = None,
        ret_device: str = "cuda:0",
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.rank = int(rank)
        self.init_params = cfg.get("init_params", {}) or {}
        self.num_envs = int(
            num_envs
            if num_envs is not None
            else self.init_params.get("num_envs") or cfg.get("total_num_envs", 64)
        )
        self._device = torch.device(ret_device)
        self.seed = int(cfg.get("seed", 42)) + self.rank
        self._rng = torch.Generator(device=self._device)
        self._rng.manual_seed(self.seed)

        self.asset_root = str(
            self.init_params.get(
                "asset_root", "/data/kk/data/blinkmimic_q1/20261107"
            )
        )
        self.sim_dt = float(self.init_params.get("sim_dt", Q1_PHYSICS_DT))
        self.decimation = int(self.init_params.get("decimation", Q1_DECIMATION))
        self.dt = self.sim_dt * self.decimation
        self.action_scale = float(
            self.init_params.get("action_scale", Q1_DEFAULT_ACTION_SCALE)
        )
        self.action_scale_mode = str(
            self.init_params.get("action_scale_mode", "joint_range")
        )
        self.action_clip = float(self.init_params.get("action_clip", 1.0))
        self.ang_vel_scale = float(self.init_params.get("ang_vel_scale", 0.25))
        self.dof_vel_scale = float(self.init_params.get("dof_vel_scale", 0.05))
        self.history_len = int(self.init_params.get("history_len", 4))
        self.max_episode_steps = int(cfg.get("max_episode_steps", 500))
        self.rsi_prob = float(self.init_params.get("rsi_prob", 0.8))
        self.lie_down_init = bool(self.init_params.get("lie_down_init", False))
        self.lie_down_init_prob = float(self.init_params.get("lie_down_init_prob", 0.25))
        self.push_robots = bool(self.init_params.get("push_robots", False))
        self.push_interval_steps = max(1, int(self.init_params.get("push_interval_steps", 150)))
        self.max_push_vel_xy = float(self.init_params.get("max_push_vel_xy", 0.4))
        self._eval_mode = False
        self._push_step_counter = 0
        self.terminate_on_fall = bool(self.init_params.get("terminate_on_fall", False))
        self.min_root_height = float(self.init_params.get("min_root_height", 0.20))
        self.max_tilt_cos = float(self.init_params.get("min_upright_cos", 0.15))
        self.obs_noise_std = float(self.init_params.get("obs_noise_std", 0.0))
        self.auto_reset = bool(cfg.get("auto_reset", True))

        self.profile = load_q1_hardware_profile(self.asset_root)
        self.default_joint_pos = torch.tensor(
            self.profile.home_pos, dtype=torch.float32, device=self._device
        )
        self.effort_limit = torch.tensor(
            self.profile.effort_limit, dtype=torch.float32, device=self._device
        )

        # Build MJLab scene + MuJoCo-Warp simulation on self._device
        from mjlab.scene import Scene, SceneCfg
        from mjlab.sensor import ContactMatch, ContactSensorCfg
        from mjlab.sim import MujocoCfg, Simulation, SimulationCfg
        from mjlab.terrains import TerrainEntityCfg

        entity_cfg = build_q1_entity_cfg(self.asset_root)
        feet_contact_cfg = ContactSensorCfg(
            name="feet_contact",
            primary=ContactMatch(
                mode="body",
                pattern=("left_ankle_roll_link", "right_ankle_roll_link"),
                entity="robot",
            ),
            fields=("found", "force"),
            reduce="netforce",
        )
        undesired_contact_cfg = ContactSensorCfg(
            name="undesired_contact",
            primary=ContactMatch(
                mode="body",
                pattern=(
                    "pelvis",
                    "torso_link",
                    ".*_hip_.*_link",
                    ".*_shoulder_.*_link",
                ),
                entity="robot",
            ),
            fields=("found", "force"),
            reduce="netforce",
        )
        scene_cfg = SceneCfg(
            num_envs=self.num_envs,
            env_spacing=2.5,
            terrain=TerrainEntityCfg(terrain_type="plane"),
            entities={"robot": entity_cfg},
            sensors=(feet_contact_cfg, undesired_contact_cfg),
        )
        nconmax = int(self.init_params.get("nconmax", 48))
        njmax = int(self.init_params.get("njmax", 128))
        sim_cfg = SimulationCfg(
            nconmax=nconmax,
            njmax=njmax,
            mujoco=MujocoCfg(timestep=self.sim_dt, iterations=10, ls_iterations=20),
        )
        self.scene = Scene(scene_cfg, device=str(self._device))
        self.sim = Simulation(
            num_envs=self.scene.num_envs,
            cfg=sim_cfg,
            spec=self.scene.spec,
            variant_info=self.scene.collect_variant_info(),
            device=str(self._device),
        )
        self.scene.initialize(
            mj_model=self.sim.mj_model,
            model=self.sim.model,
            data=self.sim.data,
        )
        if self.scene.sensor_context is not None:
            self.sim.set_sensor_context(self.scene.sensor_context)

        self.robot = self.scene.entities["robot"]
        self.feet_contact_sensor = self.scene.sensors["feet_contact"]
        self.undesired_contact_sensor = self.scene.sensors["undesired_contact"]
        self._gravity_vec = torch.tensor(
            [[0.0, 0.0, -1.0]], dtype=torch.float32, device=self._device
        ).expand(self.num_envs, 3)
        self._forward_vec = torch.tensor(
            [[1.0, 0.0, 0.0]], dtype=torch.float32, device=self._device
        ).expand(self.num_envs, 3)
        if tuple(self.robot.joint_names) != self.profile.joint_names:
            raise ValueError(
                f"MJLab robot joint order {tuple(self.robot.joint_names)} "
                f"differs from Q1 spec {self.profile.joint_names}."
            )
        body_name_to_idx = {name: i for i, name in enumerate(self.robot.body_names)}
        missing_bodies = [b for b in Q1_TRACKED_BODIES if b not in body_name_to_idx]
        if missing_bodies:
            raise ValueError(
                f"Tracked bodies missing in MJLab robot entity: {missing_bodies}"
            )
        self.tracked_body_ids = torch.tensor(
            [body_name_to_idx[b] for b in Q1_TRACKED_BODIES],
            dtype=torch.long,
            device=self._device,
        )
        foot_names = ("left_ankle_roll_link", "right_ankle_roll_link")
        self.foot_body_ids = torch.tensor(
            [body_name_to_idx[b] for b in foot_names],
            dtype=torch.long,
            device=self._device,
        )
        joint_name_to_idx = {name: i for i, name in enumerate(self.profile.joint_names)}
        self.ankle_roll_dof_ids = torch.tensor(
            [
                joint_name_to_idx["left_ankle_roll_joint"],
                joint_name_to_idx["right_ankle_roll_joint"],
            ],
            dtype=torch.long,
            device=self._device,
        )

        # Extract hard and soft joint position limits from mj_model (MJLab prefixes attached entities with 'robot/').
        mj_model = self.sim.mj_model
        mj_joint_names = {mj_model.joint(i).name: i for i in range(mj_model.njnt)}
        jnt_hard_low = []
        jnt_hard_high = []
        jnt_lower = []
        jnt_upper = []
        soft_limit_ratio = float(self.init_params.get("soft_dof_pos_limit", 0.95))
        for jname in self.profile.joint_names:
            jid = mj_joint_names.get(f"robot/{jname}", mj_joint_names.get(jname))
            if jid is None:
                raise KeyError(f"Joint {jname!r} not found in MJLab mj_model.")
            lo, hi = mj_model.jnt_range[jid]
            jnt_hard_low.append(float(lo))
            jnt_hard_high.append(float(hi))
            mid = 0.5 * (lo + hi)
            half = 0.5 * soft_limit_ratio * (hi - lo)
            jnt_lower.append(mid - half)
            jnt_upper.append(mid + half)
        self.hard_dof_pos_low = torch.tensor(
            jnt_hard_low, dtype=torch.float32, device=self._device
        )
        self.hard_dof_pos_high = torch.tensor(
            jnt_hard_high, dtype=torch.float32, device=self._device
        )
        self.soft_dof_pos_low = torch.tensor(
            jnt_lower, dtype=torch.float32, device=self._device
        )
        self.soft_dof_pos_high = torch.tensor(
            jnt_upper, dtype=torch.float32, device=self._device
        )
        if self.action_scale_mode == "ufo_effort_kp":
            # Symmetric UFO scaling: a_env = a_raw * normalize_action_to,
            # q_target = q0 + a_env * action_scale * (effort_limit / kp).
            self.normalize_action_to = float(
                self.init_params.get("normalize_action_to", 5.0)
            )
            effort_limit = torch.tensor(
                self.profile.effort_limit, dtype=torch.float32, device=self._device
            )
            kp = torch.tensor(
                self.profile.kp, dtype=torch.float32, device=self._device
            ).clamp_min(1e-6)
            self.action_scale_vec = (
                self.action_scale * (effort_limit / kp) * self.normalize_action_to
            )
            self.action_scale_pos = self.action_scale_vec
            self.action_scale_neg = self.action_scale_vec
        else:
            self.normalize_action_to = 1.0
        if self.action_scale_mode == "ufo_effort_kp":
            pass
        elif self.action_scale_mode == "joint_range":
            # Asymmetric piecewise-linear mapping from home_pos to [hard_low, hard_high]:
            # a=0 -> home_pos, a=+1 -> hard_high, a=-1 -> hard_low (0% deadzone on knee/elbow/shoulder).
            self.action_scale_pos = (
                self.hard_dof_pos_high - self.default_joint_pos
            ).clamp(min=0.25, max=2.4)
            self.action_scale_neg = (
                self.default_joint_pos - self.hard_dof_pos_low
            ).clamp(min=0.25, max=2.4)
            self.action_scale_vec = torch.maximum(
                self.action_scale_pos, self.action_scale_neg
            )
        elif self.action_scale_mode == "split":
            lower_scale = float(self.init_params.get("lower_action_scale", 0.5))
            upper_scale = float(self.init_params.get("upper_action_scale", 0.8))
            scales = [lower_scale] * 12 + [upper_scale] * (Q1_NUM_DOF - 12)
            self.action_scale_vec = torch.tensor(
                scales, dtype=torch.float32, device=self._device
            )
            self.action_scale_pos = self.action_scale_vec
            self.action_scale_neg = self.action_scale_vec
        elif self.action_scale_mode == "per_joint_q1":
            # Cover full floor get-up range on hip_pitch/knee/elbow/shoulder_pitch while
            # capping asymmetric directions to hard limits (zero deadzone, low soft-limit hit).
            hip_knee_elbow_scale = float(
                self.init_params.get("hip_pitch_knee_action_scale", 2.4)
            )
            shoulder_pitch_scale = float(
                self.init_params.get("shoulder_pitch_action_scale", 1.8)
            )
            lower_scale = float(self.init_params.get("lower_action_scale", 0.7))
            upper_scale = float(self.init_params.get("upper_action_scale", 1.3))
            hip_knee_elbow_names = {
                "left_hip_pitch_joint",
                "right_hip_pitch_joint",
                "left_knee_joint",
                "right_knee_joint",
                "left_elbow_joint",
                "right_elbow_joint",
            }
            shoulder_pitch_names = {
                "left_shoulder_pitch_joint",
                "right_shoulder_pitch_joint",
            }
            scales = []
            for idx, jname in enumerate(self.profile.joint_names):
                if jname in hip_knee_elbow_names:
                    scales.append(hip_knee_elbow_scale)
                elif jname in shoulder_pitch_names:
                    scales.append(shoulder_pitch_scale)
                elif idx < 12:
                    scales.append(lower_scale)
                else:
                    scales.append(upper_scale)
            self.action_scale_vec = torch.tensor(
                scales, dtype=torch.float32, device=self._device
            )
            self.action_scale_pos = torch.minimum(
                self.action_scale_vec,
                (self.hard_dof_pos_high - self.default_joint_pos).clamp(min=0.25),
            )
            self.action_scale_neg = torch.minimum(
                self.action_scale_vec,
                (self.default_joint_pos - self.hard_dof_pos_low).clamp(min=0.25),
            )
        else:
            self.action_scale_vec = torch.full(
                (Q1_NUM_DOF,), self.action_scale, dtype=torch.float32, device=self._device
            )
            self.action_scale_pos = self.action_scale_vec
            self.action_scale_neg = self.action_scale_vec

        # Motion library for RSI and expert trajectory construction
        cat_weights = self.init_params.get("category_weights", None)
        self.motion_lib = Q1MotionLib(
            asset_root=self.asset_root,
            device=self._device,
            target_fps=1.0 / self.dt,
            include_groups=self.init_params.get(
                "motion_groups", ("lafan1", "official", "standing")
            ),
            include_prefixes=self.init_params.get("motion_prefixes", None),
            exclude_prefixes=self.init_params.get("exclude_prefixes", ("fallAndGetUp",)),
            max_clips_per_group=self.init_params.get("max_clips_per_group", None),
            max_total_clips=self.init_params.get("max_total_clips", None),
            cache_dir=self.init_params.get("motion_cache_dir", None),
            default_joint_pos=self.profile.home_pos,
            category_weights=dict(cat_weights) if cat_weights is not None else None,
            slice_getup_clips=bool(self.init_params.get("slice_getup_clips", False)),
        )
        self.reset_sampler: BaseResetSampler = build_reset_sampler(
            self.init_params.get("reset_sampler"),
            self.motion_lib,
        )

        self.state_dim = Q1_NUM_DOF * 2 + 6  # 50
        self.action_dim = Q1_NUM_DOF  # 22
        self.step_obs_dim = self.state_dim + self.action_dim  # 72
        self.history_dim = self.history_len * self.step_obs_dim
        self.privileged_dim = 3 + 1 + len(Q1_TRACKED_BODIES) * 12 + self.state_dim  # 222

        self.single_observation_space = gym.spaces.Dict(
            {
                "state": gym.spaces.Box(-np.inf, np.inf, (self.state_dim,), np.float32),
                "last_action": gym.spaces.Box(
                    -np.inf, np.inf, (self.action_dim,), np.float32
                ),
                "history_actor": gym.spaces.Box(
                    -np.inf, np.inf, (self.history_dim,), np.float32
                ),
                "privileged_state": gym.spaces.Box(
                    -np.inf, np.inf, (self.privileged_dim,), np.float32
                ),
            }
        )
        self.single_action_space = gym.spaces.Box(
            -self.action_clip, self.action_clip, (self.action_dim,), np.float32
        )
        self.observation_space = self.single_observation_space
        self.action_space = self.single_action_space

        # Runtime state buffers
        self.episode_length_buf = torch.zeros(
            self.num_envs, dtype=torch.long, device=self._device
        )
        self.last_action = torch.zeros(
            (self.num_envs, self.action_dim), dtype=torch.float32, device=self._device
        )
        self.prev_action = torch.zeros_like(self.last_action)
        self.prev2_action = torch.zeros_like(self.last_action)
        self.prev_dof_vel = torch.zeros_like(self.last_action)
        self.history_buf = torch.zeros(
            (self.num_envs, self.history_len, self.step_obs_dim),
            dtype=torch.float32,
            device=self._device,
        )
        self._last_actor_state: torch.Tensor | None = None
        self._is_rsi_episode = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self._device
        )

    @property
    def device(self) -> torch.device:
        return self._device

    def set_reset_sampler(self, sampler: BaseResetSampler) -> None:
        """Install an active reset sampler (e.g. distributed ReturnPrioritizedResetSampler)."""
        self.reset_sampler = sampler

    def state_dict(self) -> dict[str, Any]:
        return {"reset_sampler": self.reset_sampler.state_dict()}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if "reset_sampler" in state:
            self.reset_sampler.load_state_dict(state["reset_sampler"])

    def _compute_observations(self, add_noise: bool = True) -> dict[str, torch.Tensor]:
        data = self.robot.data
        q = data.joint_pos
        dq = data.joint_vel
        root_pos = data.root_link_pos_w
        root_quat = data.root_link_quat_w
        root_lin_vel_b = data.root_link_lin_vel_b
        root_ang_vel_b = data.root_link_ang_vel_b
        proj_grav = data.projected_gravity_b

        q_rel = q - self.default_joint_pos
        dq_scaled = dq * self.dof_vel_scale
        ang_vel_scaled = root_ang_vel_b * self.ang_vel_scale
        clean_state = torch.cat([q_rel, dq_scaled, proj_grav, ang_vel_scaled], dim=-1)

        if add_noise and self.obs_noise_std > 0.0:
            noise = torch.randn(
                clean_state.shape, device=self._device, generator=self._rng
            ) * self.obs_noise_std
            actor_state = clean_state + noise
        else:
            actor_state = clean_state

        body_pos_w = data.body_link_pos_w[:, self.tracked_body_ids, :]
        body_quat_w = data.body_link_quat_w[:, self.tracked_body_ids, :]
        body_vel_w = data.body_link_lin_vel_w[:, self.tracked_body_ids, :]
        rel_body_pos_w = body_pos_w - root_pos[:, None, :]
        heading_rot_inv = calc_heading_quat_inv(root_quat)
        hq_exp = heading_rot_inv[:, None, :].expand(-1, len(Q1_TRACKED_BODIES), -1)
        local_body_pos = quat_rotate(hq_exp, rel_body_pos_w).reshape(
            self.num_envs, -1
        )
        local_body_rot = quat_to_tan_norm(quat_mul(hq_exp, body_quat_w)).reshape(
            self.num_envs, -1
        )
        local_body_vel = quat_rotate(hq_exp, body_vel_w).reshape(
            self.num_envs, -1
        )
        root_height = root_pos[:, 2:3]

        privileged_state = torch.cat(
            [
                root_lin_vel_b,
                root_height,
                local_body_pos,
                local_body_rot,
                local_body_vel,
                clean_state,
            ],
            dim=-1,
        )
        self._last_actor_state = actor_state.detach()
        return {
            "state": actor_state,
            "last_action": self.last_action.clone(),
            "history_actor": self.history_buf.reshape(self.num_envs, -1).clone(),
            "privileged_state": privileged_state,
        }

    def _push_history(self, state: torch.Tensor, last_action: torch.Tensor) -> None:
        if self.history_len <= 0:
            return
        if self.history_len > 1:
            self.history_buf[:, 1:, :] = self.history_buf[:, :-1, :].clone()
        self.history_buf[:, 0, : self.state_dim] = state
        self.history_buf[:, 0, self.state_dim :] = last_action

    def reset_envs(
        self,
        env_ids: torch.Tensor,
        rsi_prob: float | None = None,
        fixed_motion_ids: torch.Tensor | None = None,
        fixed_frame_offsets: torch.Tensor | None = None,
        eval_mode: bool = False,
    ) -> None:
        """Reset a subset of environments with optional RSI or explicit reference frames."""
        n = int(env_ids.numel())
        if n == 0:
            return
        self.scene.reset(env_ids)

        origins = self.scene.env_origins[env_ids]
        root_pos = origins.clone()
        root_pos[:, 2] += Q1_DEFAULT_INIT_HEIGHT
        root_quat = torch.zeros((n, 4), dtype=torch.float32, device=self._device)
        root_quat[:, 0] = 1.0
        root_lin_vel = torch.zeros((n, 3), dtype=torch.float32, device=self._device)
        root_ang_vel = torch.zeros((n, 3), dtype=torch.float32, device=self._device)
        dof_pos = self.default_joint_pos.unsqueeze(0).expand(n, -1).clone()
        dof_vel = torch.zeros((n, self.action_dim), dtype=torch.float32, device=self._device)

        if fixed_motion_ids is not None and fixed_frame_offsets is not None:
            ref = self.motion_lib.get_frame_batch(fixed_motion_ids, fixed_frame_offsets)
            root_pos = ref.root_pos.clone()
            root_pos[:, :2] += origins[:, :2]
            root_quat = ref.root_quat_wxyz.clone()
            root_lin_vel = ref.root_lin_vel_w.clone()
            root_ang_vel = ref.root_ang_vel_w.clone()
            dof_pos = ref.dof_pos.clone()
            dof_vel = ref.dof_vel.clone()
            self._is_rsi_episode[env_ids] = True
        else:
            p_rsi = self.rsi_prob if rsi_prob is None else float(rsi_prob)
            use_rsi = torch.rand((n,), device=self._device, generator=self._rng) < p_rsi
            self._is_rsi_episode[env_ids] = use_rsi
            if use_rsi.any():
                rsi_idx = torch.nonzero(use_rsi, as_tuple=False).squeeze(-1)
                m_ids, f_ids = self.reset_sampler.sample(
                    int(rsi_idx.numel()), generator=self._rng
                )
                ref = self.motion_lib.get_frame_batch(m_ids, f_ids)
                root_pos[rsi_idx] = ref.root_pos
                root_pos[rsi_idx, :2] += origins[rsi_idx, :2]
                root_quat[rsi_idx] = ref.root_quat_wxyz
                root_lin_vel[rsi_idx] = ref.root_lin_vel_w
                root_ang_vel[rsi_idx] = ref.root_ang_vel_w
                dof_pos[rsi_idx] = ref.dof_pos
                dof_vel[rsi_idx] = ref.dof_vel
            if (not eval_mode) and self.lie_down_init and self.lie_down_init_prob > 0.0:
                lie_mask = (
                    torch.rand((n,), device=self._device, generator=self._rng)
                    < self.lie_down_init_prob
                )
                if lie_mask.any():
                    lie_idx = torch.nonzero(lie_mask, as_tuple=False).squeeze(-1)
                    n_lie = int(lie_idx.numel())
                    # Mix +/-90 deg pitch (supine/prone, matching official_getUp) and +/-90 deg roll (side-lying).
                    signs = torch.where(
                        torch.rand((n_lie,), device=self._device, generator=self._rng) < 0.5,
                        torch.ones(n_lie, device=self._device),
                        -torch.ones(n_lie, device=self._device),
                    )
                    use_pitch = (
                        torch.rand((n_lie,), device=self._device, generator=self._rng) < 0.5
                    )
                    half_ang = signs * (0.25 * float(np.pi))
                    rot_q = torch.zeros((n_lie, 4), dtype=torch.float32, device=self._device)
                    rot_q[:, 0] = torch.cos(half_ang)
                    rot_q[:, 1] = torch.where(use_pitch, torch.zeros_like(half_ang), torch.sin(half_ang))
                    rot_q[:, 2] = torch.where(use_pitch, torch.sin(half_ang), torch.zeros_like(half_ang))
                    root_quat[lie_idx] = quat_mul(rot_q, root_quat[lie_idx])
                    root_pos[lie_idx, 2] = 0.22
                    root_lin_vel[lie_idx] = 0.0
                    root_ang_vel[lie_idx] = 0.0

        root_state = torch.cat([root_pos, root_quat, root_lin_vel, root_ang_vel], dim=-1)
        self.robot.write_root_state_to_sim(root_state, env_ids=env_ids)
        self.robot.write_joint_state_to_sim(dof_pos, dof_vel, env_ids=env_ids)
        self.sim.forward()
        self.scene.update(dt=0.0)

        self.episode_length_buf[env_ids] = 0
        self.last_action[env_ids] = 0.0
        self.prev_action[env_ids] = 0.0
        self.prev2_action[env_ids] = 0.0
        self.prev_dof_vel[env_ids] = dof_vel
        self.history_buf[env_ids] = 0.0

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        if seed is not None:
            self._rng.manual_seed(int(seed))
        opts = options or {}
        all_ids = torch.arange(self.num_envs, dtype=torch.long, device=self._device)
        eval_mode = bool(opts.get("eval_mode", False))
        self._eval_mode = eval_mode
        self.reset_envs(
            all_ids,
            rsi_prob=opts.get("rsi_prob"),
            fixed_motion_ids=opts.get("motion_ids"),
            fixed_frame_offsets=opts.get("frame_offsets"),
            eval_mode=eval_mode,
        )
        obs = self._compute_observations(add_noise=not eval_mode)
        return obs, {}

    def _compute_aux_rewards(
        self, clipped_action: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Compute raw non-negative auxiliary penalty terms strictly aligned with UFO.

        Matches ``ufo/envs/rewards.py:compute_aux_rewards`` so agent-side negative
        ``AUX_REWARD_SCALES`` and ``EMA(translate=False, scale=True)`` apply identically.
        """
        data = self.robot.data
        q = data.joint_pos
        torques = data.actuator_force

        # Real MuJoCo net contact forces in global frame (N): [N, 2, 3] and [N, P, 3]
        feet_force = self.feet_contact_sensor.data.force
        assert feet_force is not None
        undesired_force = self.undesired_contact_sensor.data.force
        assert undesired_force is not None
        # MuJoCo netforce points primary -> secondary (foot -> ground is -z), so check |fz| > 1.0 N.
        foot_contact_z = (torch.abs(feet_force[:, :, 2]) > 1.0).float()

        # UFO: aux["penalty_torques"] = sum(torques^2)
        penalty_torques = torch.sum(torch.square(torques), dim=-1)
        # UFO: aux["penalty_action_rate"] = sum((last_actions - actions)^2) in scaled action space
        penalty_action_rate = torch.sum(
            torch.square((self.prev_action - clipped_action) * self.normalize_action_to),
            dim=-1,
        )
        # UFO: aux["limits_dof_pos"] = sum((-(q - lower).clip(max=0)) + ((q - upper).clip(min=0)))
        limits_dof_pos = torch.sum(
            (-(q - self.soft_dof_pos_low).clamp(max=0.0))
            + ((q - self.soft_dof_pos_high).clamp(min=0.0)),
            dim=-1,
        )
        # UFO: aux["limits_torque"] = sum((|torques| - soft_torque_limit).clip(min=0))
        limits_torque = torch.sum(
            (torch.abs(torques) - self.effort_limit * 0.9).clamp(min=0.0), dim=-1
        )
        # UFO: aux["penalty_undesired_contact"] = any(|contact[:, penalised, :]| > 1.0).float()
        penalty_undesired_contact = torch.any(
            torch.abs(undesired_force) > 1.0, dim=(1, 2)
        ).float()
        # UFO: aux["penalty_ankle_roll"] = sum(left_ankle_roll^2 + right_ankle_roll^2)
        penalty_ankle_roll = torch.sum(
            torch.square(q[:, self.ankle_roll_dof_ids]), dim=-1
        )
        # UFO: aux["penalty_feet_ori"] = sqrt(sum(left_grav[:, :2]^2)) * contact_l + right
        left_quat = data.body_link_quat_w[:, self.foot_body_ids[0]]
        right_quat = data.body_link_quat_w[:, self.foot_body_ids[1]]
        left_gravity = quat_rotate_inverse(left_quat, self._gravity_vec)
        right_gravity = quat_rotate_inverse(right_quat, self._gravity_vec)
        penalty_feet_ori = (
            torch.sum(torch.square(left_gravity[:, :2]), dim=-1)
            .clamp_min(1e-12)
            .sqrt()
            * foot_contact_z[:, 0]
            + torch.sum(torch.square(right_gravity[:, :2]), dim=-1)
            .clamp_min(1e-12)
            .sqrt()
            * foot_contact_z[:, 1]
        )
        # UFO: aux["penalty_slippage"] = sum(||foot_vel_xy|| * (||contact_foot|| > 1.0))
        foot_vel_xy = data.body_link_lin_vel_w[:, self.foot_body_ids, :2]
        foot_any_contact = (torch.linalg.norm(feet_force, dim=-1) > 1.0).float()
        penalty_slippage = torch.sum(
            torch.linalg.norm(foot_vel_xy, dim=-1) * foot_any_contact, dim=-1
        )
        # UFO: aux["feet_heading_alignment"] = |wrap(yaw_l - yaw_root)| + |wrap(yaw_r - yaw_root)|
        fwd_left = quat_rotate_inverse(quat_conjugate(left_quat), self._forward_vec)
        fwd_right = quat_rotate_inverse(quat_conjugate(right_quat), self._forward_vec)
        fwd_root = quat_rotate_inverse(
            quat_conjugate(data.root_link_quat_w), self._forward_vec
        )
        heading_root = torch.atan2(fwd_root[:, 1], fwd_root[:, 0])
        diff_l = torch.atan2(fwd_left[:, 1], fwd_left[:, 0]) - heading_root
        diff_r = torch.atan2(fwd_right[:, 1], fwd_right[:, 0]) - heading_root
        diff_l = torch.atan2(torch.sin(diff_l), torch.cos(diff_l))
        diff_r = torch.atan2(torch.sin(diff_r), torch.cos(diff_r))
        feet_heading_alignment = torch.abs(diff_l) + torch.abs(diff_r)

        upright = (-data.projected_gravity_b[:, 2]).clamp(-1.0, 1.0)
        return {
            "penalty_torques": penalty_torques,
            "penalty_action_rate": penalty_action_rate,
            "limits_dof_pos": limits_dof_pos,
            "limits_torque": limits_torque,
            "penalty_undesired_contact": penalty_undesired_contact,
            "penalty_feet_ori": penalty_feet_ori,
            "penalty_ankle_roll": penalty_ankle_roll,
            "penalty_slippage": penalty_slippage,
            "feet_heading_alignment": feet_heading_alignment,
            "upright": upright,
        }

    def step(
        self, actions: torch.Tensor
    ) -> tuple[
        dict[str, torch.Tensor],
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        dict[str, Any],
    ]:
        if not isinstance(actions, torch.Tensor):
            actions = torch.as_tensor(actions, dtype=torch.float32, device=self._device)
        else:
            actions = actions.to(device=self._device, dtype=torch.float32)

        # Record the exact pre-step actor state into history (noise-free in eval_mode)
        add_noise = not self._eval_mode
        pre_state = (
            self._last_actor_state
            if self._last_actor_state is not None
            else self._compute_observations(add_noise=add_noise)["state"]
        )
        self._push_history(pre_state, self.last_action)
        self.prev_dof_vel.copy_(self.robot.data.joint_vel)

        clipped = torch.clamp(actions, -self.action_clip, self.action_clip)
        self.prev2_action.copy_(self.prev_action)
        self.prev_action.copy_(self.last_action)
        self.last_action.copy_(clipped)

        action_delta = torch.where(
            clipped >= 0.0,
            clipped * self.action_scale_pos,
            clipped * self.action_scale_neg,
        )
        q_target = torch.clamp(
            self.default_joint_pos + action_delta,
            self.hard_dof_pos_low,
            self.hard_dof_pos_high,
        )
        self.robot.set_joint_position_target(q_target)
        for _ in range(self.decimation):
            self.scene.write_data_to_sim()
            self.sim.step()
            self.scene.update(dt=self.sim_dt)
        # Recompute forward kinematics after the last substep so body poses/velocities are synchronized.
        self.sim.forward()
        self.scene.update(dt=0.0)

        self.episode_length_buf += 1
        self._push_step_counter += 1
        if (
            self.push_robots
            and (not self._eval_mode)
            and self.max_push_vel_xy > 0.0
            and (self._push_step_counter % self.push_interval_steps == 0)
        ):
            # UFO-style random horizontal velocity push to harden walking & dancing balance.
            pos_w = self.robot.data.root_link_pos_w.clone()
            quat_w = self.robot.data.root_link_quat_w.clone()
            lin_v = self.robot.data.root_link_lin_vel_w.clone()
            ang_v = self.robot.data.root_link_ang_vel_w.clone()
            delta_xy = (
                torch.rand((self.num_envs, 2), device=self._device, generator=self._rng)
                * 2.0
                - 1.0
            ) * self.max_push_vel_xy
            lin_v[:, :2] = lin_v[:, :2] + delta_xy
            self.robot.write_root_state_to_sim(
                torch.cat([pos_w, quat_w, lin_v, ang_v], dim=-1)
            )
            self.sim.forward()
            self.scene.update(dt=0.0)

        next_obs = self._compute_observations(add_noise=add_noise)
        aux_rewards = self._compute_aux_rewards(clipped)

        data = self.robot.data
        root_z = data.root_link_pos_w[:, 2]
        upright_cos = -data.projected_gravity_b[:, 2]
        non_finite = (
            ~torch.isfinite(data.joint_pos).all(dim=-1)
            | ~torch.isfinite(data.joint_vel).all(dim=-1)
            | ~torch.isfinite(data.root_link_pos_w).all(dim=-1)
        )
        if self.terminate_on_fall:
            fell = (root_z < self.min_root_height) | (upright_cos < self.max_tilt_cos)
            terminated = non_finite | fell
        else:
            # Keep fall -> ground -> stand-up trajectories alive; only abort on NaN/Inf.
            terminated = non_finite
        truncated = (self.episode_length_buf >= self.max_episode_steps) & ~terminated

        # Zero out non-finite observations before returning
        if non_finite.any():
            for key, tensor in next_obs.items():
                next_obs[key] = torch.nan_to_num(tensor, nan=0.0, posinf=0.0, neginf=0.0)
            for key, tensor in aux_rewards.items():
                aux_rewards[key] = torch.nan_to_num(
                    tensor, nan=0.0, posinf=0.0, neginf=0.0
                )

        # Keep true terminal next_obs for replay before auto-resetting done envs
        terminal_obs = {k: v.clone() for k, v in next_obs.items()}
        done = terminated | truncated
        finite_mask = ~non_finite
        safe_root_z = root_z[finite_mask]
        safe_upright = upright_cos[finite_mask]
        info: dict[str, Any] = {
            "aux_rewards": aux_rewards,
            "terminal_obs": terminal_obs,
            "episode_length": self.episode_length_buf.clone(),
            "root_height_mean": safe_root_z.mean() if safe_root_z.numel() > 0 else torch.tensor(0.0, device=self._device),
            "upright_mean": safe_upright.mean() if safe_upright.numel() > 0 else torch.tensor(0.0, device=self._device),
        }

        if self.auto_reset and done.any():
            done_ids = torch.nonzero(done, as_tuple=False).squeeze(-1)
            self.reset_envs(done_ids)
            next_obs = self._compute_observations(add_noise=add_noise)

        reward = aux_rewards["upright"]
        return next_obs, reward, terminated, truncated, info

    def close(self) -> None:
        return None
