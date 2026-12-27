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

"""Standalone closed-loop evaluation and MP4 video renderer for Q1 BFM-Zero."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any, Callable

import mujoco
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from rlinf.envs.sim.mjlab import MJLabQ1BFMEnv
from rlinf.models import get_model
from rlinf.models.embodiment.bfm_zero import BFMZeroPolicy


def _encode_mp4_ffmpeg(frames: list[np.ndarray], out_path: Path, fps: int = 50) -> None:
    if not frames:
        raise ValueError(f"No frames to encode for {out_path}")
    h, w, c = frames[0].shape
    assert c == 3
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp.mp4")
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        "-vcodec",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "fast",
        "-crf",
        "20",
        "-movflags",
        "+faststart",
        str(tmp_path),
    ]
    raw_bytes = b"".join(np.ascontiguousarray(frame, dtype=np.uint8).tobytes() for frame in frames)
    proc = subprocess.run(cmd, input=raw_bytes, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed ({proc.returncode}): {proc.stderr.decode(errors='ignore')}")
    tmp_path.replace(out_path)


class Q1VideoRenderer:
    """Offscreen EGL MuJoCo renderer synced from MJLabQ1BFMEnv robot state."""

    def __init__(self, mj_model: mujoco.MjModel, width: int = 640, height: int = 480) -> None:
        self.mj_model = mj_model
        self.mj_data = mujoco.MjData(mj_model)
        self.renderer = mujoco.Renderer(mj_model, height=height, width=width)
        self.camera = mujoco.MjvCamera()
        self.camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.camera.distance = 2.0
        self.camera.elevation = -15.0
        self.camera.azimuth = 135.0

    def render_env(self, env: MJLabQ1BFMEnv) -> np.ndarray:
        root_pos = env.robot.data.root_link_pos_w[0].detach().cpu().numpy()
        root_quat = env.robot.data.root_link_quat_w[0].detach().cpu().numpy()
        joint_pos = env.robot.data.joint_pos[0].detach().cpu().numpy()

        self.mj_data.qpos[:3] = root_pos
        self.mj_data.qpos[3:7] = root_quat
        self.mj_data.qpos[7 : 7 + len(joint_pos)] = joint_pos
        mujoco.mj_forward(self.mj_model, self.mj_data)

        self.camera.lookat[0] = float(root_pos[0])
        self.camera.lookat[1] = float(root_pos[1])
        self.camera.lookat[2] = float(max(0.35, root_pos[2]))
        self.renderer.update_scene(self.mj_data, camera=self.camera)
        return self.renderer.render().copy()

    def close(self) -> None:
        self.renderer.close()


def _find_clip_id(clip_names: list[str], prefix: str) -> tuple[int, str] | None:
    for idx, name in enumerate(clip_names):
        if name == prefix or name.startswith(prefix):
            return idx, name
    return None


@torch.no_grad()
def eval_tracking_case(
    env: MJLabQ1BFMEnv,
    policy: BFMZeroPolicy,
    renderer: Q1VideoRenderer,
    case_name: str,
    motion_id: int,
    max_steps: int,
    out_dir: Path,
    start_frame: int = 0,
    seq_length: int = 1,
) -> dict[str, Any]:
    mlib = env.motion_lib
    clip_name = mlib.clip_names[motion_id]
    clip_len = int(mlib.lengths[motion_id].item())
    start_f = max(0, min(int(start_frame), max(0, clip_len - 3)))
    total_steps = min(max_steps, max(1, clip_len - 2 - start_f))

    m_id_t = torch.tensor([motion_id], dtype=torch.long, device=env.device)
    f0_t = torch.tensor([start_f], dtype=torch.long, device=env.device)
    env.auto_reset = False
    env.reset(options={"motion_ids": m_id_t, "frame_offsets": f0_t, "eval_mode": True})
    obs = env._compute_observations(add_noise=False)

    frames = [renderer.render_env(env)]
    maes: list[float] = []
    heights: list[float] = []
    uprights: list[float] = []
    actions_log: list[np.ndarray] = []
    terminated_at: int | None = None

    for t in range(total_steps):
        if seq_length > 1:
            offsets = torch.arange(1, seq_length + 1, dtype=torch.long, device=env.device)
            ref_fs = (start_f + t + offsets).clamp_max(clip_len - 1)
            ref_ms = m_id_t.expand(seq_length)
            ref_batch_win = mlib.get_frame_batch(ref_ms, ref_fs)
            ref_obs_win = mlib.build_reference_observations(
                ref_batch_win,
                ang_vel_scale=env.ang_vel_scale,
                dof_vel_scale=env.dof_vel_scale,
            )
            b_win = policy.backward_map(policy.normalize_obs_eval(ref_obs_win)).float()
            z = policy.project_z(b_win.mean(dim=0, keepdim=True))
            ref_dof_pos = ref_batch_win.dof_pos[0]
        else:
            ref_f = torch.tensor(
                [min(start_f + t + 1, clip_len - 1)], dtype=torch.long, device=env.device
            )
            ref_batch = mlib.get_frame_batch(m_id_t, ref_f)
            ref_obs = mlib.build_reference_observations(
                ref_batch,
                ang_vel_scale=env.ang_vel_scale,
                dof_vel_scale=env.dof_vel_scale,
            )
            z = policy.tracking_inference(ref_obs)
            ref_dof_pos = ref_batch.dof_pos[0]
        action = policy.act(obs, z, deterministic=True)
        actions_log.append(action[0].detach().cpu().numpy())
        obs, _, terminated, truncated, info = env.step(action)
        obs = env._compute_observations(add_noise=False)
        frames.append(renderer.render_env(env))

        q_now = env.robot.data.joint_pos[0]
        if torch.isfinite(q_now).all():
            maes.append(float((q_now - ref_dof_pos).abs().mean().item()))
        h_val = float(info["root_height_mean"].item())
        u_val = float(info["upright_mean"].item())
        if np.isfinite(h_val):
            heights.append(h_val)
        if np.isfinite(u_val):
            uprights.append(u_val)
        if bool(terminated[0].item()) or bool(truncated[0].item()):
            terminated_at = t + 1
            break

    video_path = out_dir / f"{case_name}.mp4"
    _encode_mp4_ffmpeg(frames, video_path, fps=50)
    survival_steps = terminated_at if terminated_at is not None else total_steps
    acts_arr = np.asarray(actions_log, dtype=np.float32)
    da = np.abs(np.diff(acts_arr, axis=0)) if len(acts_arr) > 1 else np.zeros((1, 1))
    return {
        "case": case_name,
        "mode": "tracking",
        "clip_name": clip_name,
        "start_frame": start_f,
        "planned_steps": total_steps,
        "survival_steps": survival_steps,
        "survival_seconds": round(survival_steps * env.dt, 3),
        "survived_full": terminated_at is None,
        "joint_mae_rad": round(float(np.mean(maes)) if maes else float("nan"), 4),
        "root_height_min_m": round(float(np.min(heights)) if heights else float("nan"), 4),
        "root_height_mean_m": round(float(np.mean(heights)) if heights else float("nan"), 4),
        "root_height_end_m": round(float(heights[-1]) if heights else float("nan"), 4),
        "upright_mean": round(float(np.mean(uprights)) if uprights else float("nan"), 4),
        "action_jitter_mean_da": round(float(da.mean()), 4),
        "action_sat_frac": round(float((np.abs(acts_arr) > 0.95).mean()), 4),
        "video_path": str(video_path),
        "video_frames": len(frames),
    }


def _quat_wxyz_to_yaw(q: np.ndarray) -> float:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


@torch.no_grad()
def eval_fixed_z_case(
    env: MJLabQ1BFMEnv,
    policy: BFMZeroPolicy,
    renderer: Q1VideoRenderer,
    case_name: str,
    mode: str,
    z: torch.Tensor,
    target_vx: float,
    max_steps: int,
    out_dir: Path,
    reset_options: dict[str, Any] | None = None,
    z_refresh_fn: Callable[[float], torch.Tensor] | None = None,
    z_refresh_interval: int = 4,
    z_ema_alpha: float = 0.3,
) -> dict[str, Any]:
    env.auto_reset = False
    opts = dict(reset_options) if reset_options else {"rsi_prob": 0.0}
    opts["eval_mode"] = True
    env.reset(options=opts)
    obs = env._compute_observations(add_noise=False)
    start_xy = env.robot.data.root_link_pos_w[0, :2].detach().cpu().numpy().copy()
    start_yaw = _quat_wxyz_to_yaw(env.robot.data.root_link_quat_w[0].detach().cpu().numpy())

    frames = [renderer.render_env(env)]
    vx_list: list[float] = []
    vy_list: list[float] = []
    heights: list[float] = []
    uprights: list[float] = []
    actions_log: list[np.ndarray] = []
    terminated_at: int | None = None
    cur_z = z

    for t in range(max_steps):
        if z_refresh_fn is not None and t > 0 and t % max(1, z_refresh_interval) == 0:
            cur_yaw = _quat_wxyz_to_yaw(env.robot.data.root_link_quat_w[0].detach().cpu().numpy())
            yaw_err = float(np.arctan2(np.sin(start_yaw - cur_yaw), np.cos(start_yaw - cur_yaw)))
            wz_cmd = float(np.clip(1.5 * yaw_err, -0.6, 0.6))
            z_new = z_refresh_fn(wz_cmd)
            cur_z = policy.project_z((1.0 - z_ema_alpha) * cur_z + z_ema_alpha * z_new)
        action = policy.act(obs, cur_z, deterministic=True)
        actions_log.append(action[0].detach().cpu().numpy())
        obs, _, terminated, truncated, info = env.step(action)
        obs = env._compute_observations(add_noise=False)
        frames.append(renderer.render_env(env))

        lin_vel_b = env.robot.data.root_link_lin_vel_b[0].detach().cpu().numpy()
        vx_list.append(float(lin_vel_b[0]))
        vy_list.append(float(lin_vel_b[1]))
        heights.append(float(info["root_height_mean"].item()))
        uprights.append(float(info["upright_mean"].item()))
        if bool(terminated[0].item()) or bool(truncated[0].item()):
            terminated_at = t + 1
            break

    end_xy = env.robot.data.root_link_pos_w[0, :2].detach().cpu().numpy().copy()
    end_yaw = _quat_wxyz_to_yaw(env.robot.data.root_link_quat_w[0].detach().cpu().numpy())
    yaw_drift_deg = float(np.degrees(np.arctan2(np.sin(end_yaw - start_yaw), np.cos(end_yaw - start_yaw))))
    video_path = out_dir / f"{case_name}.mp4"
    _encode_mp4_ffmpeg(frames, video_path, fps=50)
    survival_steps = terminated_at if terminated_at is not None else max_steps
    vx_arr = np.asarray(vx_list, dtype=np.float32)
    vy_arr = np.asarray(vy_list, dtype=np.float32)
    acts_arr = np.asarray(actions_log, dtype=np.float32)
    da = np.abs(np.diff(acts_arr, axis=0)) if len(acts_arr) > 1 else np.zeros((1, 1))
    vel_rmse = float(np.sqrt(np.mean((vx_arr - target_vx) ** 2 + vy_arr**2)))
    return {
        "case": case_name,
        "mode": mode,
        "target_vx_mps": target_vx,
        "planned_steps": max_steps,
        "survival_steps": survival_steps,
        "survival_seconds": round(survival_steps * env.dt, 3),
        "survived_full": terminated_at is None,
        "vel_x_mean_mps": round(float(vx_arr.mean()), 4),
        "vel_rmse_mps": round(vel_rmse, 4),
        "forward_distance_m": round(float(end_xy[0] - start_xy[0]), 4),
        "lateral_drift_m": round(float(abs(end_xy[1] - start_xy[1])), 4),
        "yaw_drift_deg": round(yaw_drift_deg, 2),
        "root_height_min_m": round(float(np.min(heights)), 4),
        "root_height_mean_m": round(float(np.mean(heights)), 4),
        "root_height_end_m": round(float(heights[-1]), 4),
        "upright_mean": round(float(np.mean(uprights)), 4),
        "action_jitter_mean_da": round(float(da.mean()), 4),
        "action_sat_frac": round(float((np.abs(acts_arr) > 0.95).mean()), 4),
        "video_path": str(video_path),
        "video_frames": len(frames),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Q1 BFM-Zero checkpoint and render MP4s.")
    parser.add_argument("--config", type=str, default="examples/embodiment/config/mjlab_bfm_zero_q1.yaml")
    parser.add_argument("--env-config", type=str, default="examples/embodiment/config/env/mjlab_q1.yaml")
    parser.add_argument("--checkpoint-dir", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--reward-samples", type=int, default=32768)
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ckpt_dir = Path(args.checkpoint_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_cfg = OmegaConf.load(args.config)
    env_cfg = OmegaConf.load(args.env_config)
    env_cfg.max_episode_steps = max(args.max_steps + 50, 500)

    env = MJLabQ1BFMEnv(cfg=env_cfg, rank=0, num_envs=1, ret_device=str(device))
    policy = get_model(train_cfg.actor.model)
    assert isinstance(policy, BFMZeroPolicy)
    policy = policy.to(device)

    state = torch.load(ckpt_dir / "bfm_zero_state.pt", map_location=device, weights_only=False)
    policy.load_state_dict(state["policy"])
    policy.eval()

    meta = {}
    meta_path = ckpt_dir / "metadata.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

    renderer = Q1VideoRenderer(env.sim.mj_model, width=640, height=480)
    results: list[dict[str, Any]] = []

    try:
        # 1. Zero-shot tracking evaluation across standing, walking, get-up (official + LAFAN1), and LAFAN1 dance
        eval_seq_len = int(train_cfg.algorithm.get("seq_length", 1))
        tracking_targets = [
            ("tracking_standing", "standing", "start"),
            ("tracking_walk", "walk_amass_12_02", "start"),
            ("tracking_getup_official", "official_getUp", "start"),
            ("tracking_getup_lafan", "fallAndGetUp1_subject1", "before_min_z"),
            ("tracking_dance_lafan1", "dance1_subject1", "start"),
            ("tracking_dance_lafan2", "dance2_subject1", "start"),
        ]
        getup_lying_init: tuple[int, int] | None = None
        for case_name, prefix, anchor in tracking_targets:
            found = _find_clip_id(env.motion_lib.clip_names, prefix)
            if found is None:
                continue
            mid, _ = found
            start_f = 0
            if anchor == "before_min_z":
                # Find lowest root_z frame in the clip and start 60 frames (~1.2s) before it
                clip_len = int(env.motion_lib.lengths[mid].item())
                all_m = torch.full((clip_len,), mid, dtype=torch.long, device=env.device)
                all_f = torch.arange(clip_len, dtype=torch.long, device=env.device)
                clip_z = env.motion_lib.get_frame_batch(all_m, all_f).root_pos[:, 2]
                min_z_idx = int(torch.argmin(clip_z).item())
                start_f = max(0, min_z_idx - 60)
                getup_lying_init = (mid, min_z_idx)
            elif prefix == "official_getUp" and getup_lying_init is None:
                getup_lying_init = (mid, 0)
            res = eval_tracking_case(
                env=env,
                policy=policy,
                renderer=renderer,
                case_name=case_name,
                motion_id=mid,
                max_steps=args.max_steps,
                out_dir=out_dir,
                start_frame=start_f,
                seq_length=eval_seq_len,
            )
            results.append(res)
            print(json.dumps(res, ensure_ascii=False))

        # 2. Zero-shot goal inference (standing pose aligned with seq_length encoding + get-up from lying down)
        stand_found = _find_clip_id(env.motion_lib.clip_names, "standing")
        if stand_found is not None:
            stand_mid, _ = stand_found
            n_goal_f = max(1, eval_seq_len)
            m_t = torch.full((n_goal_f,), stand_mid, dtype=torch.long, device=env.device)
            f_t = torch.arange(n_goal_f, dtype=torch.long, device=env.device).clamp_max(
                int(env.motion_lib.lengths[stand_mid].item()) - 1
            )
            ref_b = env.motion_lib.get_frame_batch(m_t, f_t)
            ref_o = env.motion_lib.build_reference_observations(
                ref_b, ang_vel_scale=env.ang_vel_scale, dof_vel_scale=env.dof_vel_scale
            )
            b_goal = policy.backward_map(policy.normalize_obs_eval(ref_o)).float().mean(dim=0, keepdim=True)
            z_goal_stand = policy.project_z(b_goal)
        else:
            env.reset(options={"rsi_prob": 0.0, "eval_mode": True})
            goal_obs = env._compute_observations(add_noise=False)
            z_goal_stand = policy.goal_inference(goal_obs)
        res_goal = eval_fixed_z_case(
            env=env,
            policy=policy,
            renderer=renderer,
            case_name="goal_stand_pose",
            mode="goal",
            z=z_goal_stand,
            target_vx=0.0,
            max_steps=args.max_steps,
            out_dir=out_dir,
        )
        results.append(res_goal)
        print(json.dumps(res_goal, ensure_ascii=False))

        if getup_lying_init is not None:
            lie_mid, lie_frame = getup_lying_init
            res_getup_goal = eval_fixed_z_case(
                env=env,
                policy=policy,
                renderer=renderer,
                case_name="goal_getup_from_lying",
                mode="goal",
                z=z_goal_stand,
                target_vx=0.0,
                max_steps=args.max_steps,
                out_dir=out_dir,
                reset_options={
                    "motion_ids": torch.tensor([lie_mid], dtype=torch.long, device=env.device),
                    "frame_offsets": torch.tensor([lie_frame], dtype=torch.long, device=env.device),
                },
            )
            results.append(res_getup_goal)
            print(json.dumps(res_getup_goal, ensure_ascii=False))

        # 3. Zero-shot reward inference from saved rank-0 replay buffer
        replay_path = ckpt_dir / "replay_rank_0.pt"
        if replay_path.is_file():
            replay = torch.load(replay_path, map_location="cpu", weights_only=False)
            priv = replay["next_obs"]["privileged_state"].float()
            n_total = priv.shape[0]
            n_use = min(args.reward_samples, n_total)
            idx = torch.linspace(0, n_total - 1, n_use).long()
            priv_sub = priv[idx]
            # privileged_state layout: [root_lin_vel_b(3), root_height(1), local_body_pos/rot/vel, state(50)]
            # state layout inside privileged_state[-50:]: [q_rel(22), dq_scaled(22), proj_grav(3), ang_vel_scaled(3)]
            lin_vel_b = priv_sub[:, 0:3]
            root_h = priv_sub[:, 3]
            q_rel = priv_sub[:, -50:-28]
            proj_grav = priv_sub[:, -6:-3]
            ang_vel_scaled = priv_sub[:, -3:]
            upright = (-proj_grav[:, 2]).clamp(0.0, 1.0)
            height_ok = torch.exp(-10.0 * (root_h - 0.42).square())
            # Natural upper-body posture filter for zero-shot walking z inference:
            # gently discourage tucked elbows (+1.4 rad), flared shoulder_roll/yaw, and L/R asymmetry
            # while staying inside Q1 walking dataset elbow distribution ([0.77, 1.44], mean 1.07).
            q_arm = q_rel[:, 14:22].to(device) + env.default_joint_pos[14:22]
            sh_roll_err = (q_arm[:, 1] - 0.18).square() + (q_arm[:, 5] + 0.18).square()
            sh_yaw_err = q_arm[:, 2].square() + q_arm[:, 6].square()
            elbow_err = (q_arm[:, 3] - 0.90).square() + (q_arm[:, 7] - 0.90).square()
            arm_sym_err = (
                (q_arm[:, 1] + q_arm[:, 5]).square()
                + (q_arm[:, 2] + q_arm[:, 6]).square()
                + (q_arm[:, 3] - q_arm[:, 7]).square()
            )
            arm_natural_ok_dev = torch.exp(
                -0.5 * (sh_roll_err + sh_yaw_err + 0.5 * elbow_err + 0.5 * arm_sym_err)
            )

            # Pre-encode replay B(s') once on device for fast static & closed-loop z inference
            b_chunks: list[torch.Tensor] = []
            for start in range(0, n_use, 8192):
                end = min(start + 8192, n_use)
                b_chunks.append(
                    policy.encode_backward({"privileged_state": priv_sub[start:end].to(device)})
                )
            b_replay = torch.cat(b_chunks, dim=0)
            lin_vel_b_dev = lin_vel_b.to(device)
            ang_vel_scaled_dev = ang_vel_scaled.to(device)
            upright_dev = upright.to(device)
            height_ok_dev = height_ok.to(device)

            def _infer_z_from_reward(rew: torch.Tensor, temperature: float = 10.0) -> torch.Tensor:
                r = rew.reshape(-1, 1).float()
                w = F.softmax(temperature * r, dim=0)
                return policy.project_z(torch.matmul((r * w).T, b_replay))

            # 3a. Static standing reward inference
            rew_stand = (
                upright_dev
                * height_ok_dev
                * torch.exp(-4.0 * lin_vel_b_dev[:, :2].square().sum(dim=-1))
                * torch.exp(-2.0 * ang_vel_scaled_dev.square().sum(dim=-1))
            )
            res_stand = eval_fixed_z_case(
                env=env,
                policy=policy,
                renderer=renderer,
                case_name="reward_stand",
                mode="reward",
                z=_infer_z_from_reward(rew_stand),
                target_vx=0.0,
                max_steps=args.max_steps,
                out_dir=out_dir,
            )
            results.append(res_stand)
            print(json.dumps(res_stand, ensure_ascii=False))

            # 3b. Closed-loop heading-corrected velocity walking (tight kernel matching 0.35 / 0.40 m/s)
            for case_name, target_vx in [
                ("reward_walk_0.35mps", 0.35),
                ("reward_walk_0.40mps", 0.40),
            ]:
                moving_mask = (lin_vel_b_dev[:, 0] > 0.10).float()
                base_walk_rew = (
                    (upright_dev**2)
                    * height_ok_dev
                    * moving_mask
                    * arm_natural_ok_dev
                    * torch.exp(-25.0 * (lin_vel_b_dev[:, 0] - target_vx).square())
                    * torch.exp(-12.0 * lin_vel_b_dev[:, 1].square())
                )

                def _make_refresh_fn(base_r: torch.Tensor) -> Callable[[float], torch.Tensor]:
                    def _refresh(wz_cmd: float) -> torch.Tensor:
                        wz_scaled = wz_cmd * env.ang_vel_scale
                        rew = base_r * torch.exp(
                            -12.0 * (ang_vel_scaled_dev[:, 2] - wz_scaled).square()
                        )
                        return _infer_z_from_reward(rew)

                    return _refresh

                refresh_fn = _make_refresh_fn(base_walk_rew)
                res_rew = eval_fixed_z_case(
                    env=env,
                    policy=policy,
                    renderer=renderer,
                    case_name=case_name,
                    mode="reward_closed_loop",
                    z=refresh_fn(0.0),
                    target_vx=target_vx,
                    max_steps=args.max_steps,
                    out_dir=out_dir,
                    z_refresh_fn=refresh_fn,
                    z_refresh_interval=4,
                    z_ema_alpha=0.3,
                )
                results.append(res_rew)
                print(json.dumps(res_rew, ensure_ascii=False))
    finally:
        renderer.close()
        env.close()

    summary = {
        "checkpoint_dir": str(ckpt_dir),
        "checkpoint_metadata": meta,
        "cases": results,
    }
    summary_path = out_dir / "eval_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved evaluation summary ({len(results)} cases) to {summary_path}")


if __name__ == "__main__":
    main()
