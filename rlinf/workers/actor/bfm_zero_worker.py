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

"""BFM-Zero (FB-CPR-Aux) core trainer and distributed RLinf Worker."""

from __future__ import annotations

import copy
import json
import os
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path
from typing import Any, Iterable, Mapping

import torch
import torch.distributed as dist
import torch.nn.functional as F
from omegaconf import DictConfig

from rlinf.envs import get_env_cls
from rlinf.models import get_model
from rlinf.models.embodiment.bfm_zero import (
    BFMReplayBuffer,
    BFMZeroPolicy,
    ExpertTrajectoryBuffer,
    ZBuffer,
)
from rlinf.models.embodiment.bfm_zero.networks import gradient_penalty_wgan
from rlinf.scheduler import Worker


def _soft_update_params(
    src_params: Iterable[torch.nn.Parameter],
    dst_params: Iterable[torch.nn.Parameter],
    tau: float,
) -> None:
    for src, dst in zip(src_params, dst_params):
        dst.data.lerp_(src.data, tau)


def _targets_with_pessimism(
    preds: torch.Tensor, pessimism: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mean = preds.mean(dim=0)
    if preds.shape[0] == 1:
        unc = torch.zeros_like(mean)
        return mean, unc, mean
    if preds.shape[0] == 2:
        unc = (preds[0] - preds[1]).abs()
        return mean, unc, mean - pessimism * unc
    diffs = (preds.unsqueeze(0) - preds.unsqueeze(1)).abs()
    unc = diffs.sum(dim=(0, 1)) / (preds.shape[0] ** 2 - preds.shape[0])
    return mean, unc, mean - pessimism * unc


class BFMZeroTrainerCore:
    """Algorithmic core of BFM-Zero (FB-CPR-Aux) runnable on CPU or GPU."""

    def __init__(
        self,
        policy: BFMZeroPolicy,
        device: str | torch.device,
        batch_size: int = 1024,
        discount: float = 0.98,
        lr_actor: float = 1e-4,
        lr_forward: float = 1e-4,
        lr_backward: float = 1e-4,
        lr_critic: float = 1e-4,
        lr_aux_critic: float = 1e-4,
        lr_discriminator: float = 1e-4,
        weight_decay: float = 0.0,
        weight_decay_discriminator: float = 1e-4,
        ortho_coef: float = 1.0,
        q_loss_coef: float = 0.0,
        grad_penalty_discriminator: float = 10.0,
        fb_pessimism_penalty: float = 0.5,
        critic_pessimism_penalty: float = 0.5,
        aux_critic_pessimism_penalty: float = 0.5,
        actor_pessimism_penalty: float = 0.5,
        reg_coeff: float = 0.05,
        reg_coeff_aux: float = 0.05,
        scale_reg: bool = True,
        scale_reg_max: float | None = 50.0,
        disc_obs_noise_std: float = 0.0,
        fb_target_tau: float = 0.005,
        critic_target_tau: float = 0.005,
        relabel_ratio: float = 0.8,
        train_goal_ratio: float = 0.2,
        expert_asm_ratio: float = 0.5,
        stddev_clip: float = 0.3,
        clip_grad_norm: float | None = 10.0,
        z_buffer_size: int = 10_000,
        aux_reward_weights: Mapping[str, float] | None = None,
        use_bf16_amp: bool = False,
        distributed: bool = False,
        seq_length: int = 8,
    ) -> None:
        self.policy = policy.to(device)
        self.device = torch.device(device)
        self.batch_size = int(batch_size)
        self.discount = float(discount)
        self.ortho_coef = float(ortho_coef)
        self.q_loss_coef = float(q_loss_coef)
        self.grad_penalty_discriminator = float(grad_penalty_discriminator)
        self.fb_pessimism_penalty = float(fb_pessimism_penalty)
        self.critic_pessimism_penalty = float(critic_pessimism_penalty)
        self.aux_critic_pessimism_penalty = float(aux_critic_pessimism_penalty)
        self.actor_pessimism_penalty = float(actor_pessimism_penalty)
        self.reg_coeff = float(reg_coeff)
        self.reg_coeff_aux = float(reg_coeff_aux)
        self.scale_reg = bool(scale_reg)
        self.scale_reg_max = None if scale_reg_max is None else float(scale_reg_max)
        self.disc_obs_noise_std = float(disc_obs_noise_std)
        self.fb_target_tau = float(fb_target_tau)
        self.critic_target_tau = float(critic_target_tau)
        self.relabel_ratio = float(relabel_ratio)
        self.train_goal_ratio = float(train_goal_ratio)
        self.expert_asm_ratio = float(expert_asm_ratio)
        self.stddev_clip = float(stddev_clip)
        self.clip_grad_norm = (
            None
            if (clip_grad_norm is None or float(clip_grad_norm) <= 0.0)
            else float(clip_grad_norm)
        )
        self.use_bf16_amp = bool(use_bf16_amp) and self.device.type == "cuda"
        self.distributed = bool(distributed)
        self.seq_length = max(1, int(seq_length))

        self.aux_reward_weights: dict[str, float] = (
            {k: float(v) for k, v in aux_reward_weights.items()}
            if aux_reward_weights is not None
            else {
                "action_rate": 0.5,
                "action_smoothness": 0.2,
                "action_l2": 0.05,
                "dof_acc": 0.1,
                "dof_pos_limits": 1.0,
                "torque_l2": 0.05,
                "energy": 0.02,
                "upright": 0.1,
            }
        )

        # Target networks (EMA updated, no gradients)
        self.target_forward_map = copy.deepcopy(self.policy.forward_map).to(self.device)
        self.target_backward_map = copy.deepcopy(self.policy.backward_map).to(self.device)
        self.target_critic = copy.deepcopy(self.policy.critic).to(self.device)
        self.target_forward_map.requires_grad_(False)
        self.target_backward_map.requires_grad_(False)
        self.target_critic.requires_grad_(False)
        if not self.policy.shared_critic:
            assert self.policy.aux_critic is not None
            self.target_aux_critic: torch.nn.Module | None = copy.deepcopy(
                self.policy.aux_critic
            ).to(self.device)
            self.target_aux_critic.requires_grad_(False)
        else:
            self.target_aux_critic = None

        use_fused = self.device.type == "cuda"
        self.actor_optimizer = torch.optim.Adam(
            self.policy.actor.parameters(),
            lr=lr_actor,
            weight_decay=weight_decay,
            fused=use_fused,
        )
        self.forward_optimizer = torch.optim.Adam(
            self.policy.forward_map.parameters(),
            lr=lr_forward,
            weight_decay=weight_decay,
            fused=use_fused,
        )
        self.backward_optimizer = torch.optim.Adam(
            self.policy.backward_map.parameters(),
            lr=lr_backward,
            weight_decay=weight_decay,
            fused=use_fused,
        )
        self.discriminator_optimizer = torch.optim.Adam(
            self.policy.discriminator.parameters(),
            lr=lr_discriminator,
            weight_decay=weight_decay_discriminator,
            fused=use_fused,
        )
        self.critic_optimizer = torch.optim.Adam(
            self.policy.critic.parameters(),
            lr=lr_critic,
            weight_decay=weight_decay,
            fused=use_fused,
        )
        self.aux_critic_optimizer: torch.optim.Optimizer | None = None
        if not self.policy.shared_critic:
            assert self.policy.aux_critic is not None
            self.aux_critic_optimizer = torch.optim.Adam(
                self.policy.aux_critic.parameters(),
                lr=lr_aux_critic,
                weight_decay=weight_decay,
                fused=use_fused,
            )

        self.z_buffer = ZBuffer(z_buffer_size, self.policy.z_dim, self.device)
        self.off_diag = 1.0 - torch.eye(
            self.batch_size, self.batch_size, device=self.device, dtype=torch.float32
        )
        self.off_diag_sum = self.off_diag.sum().clamp_min(1.0)
        self.optimizer_steps = 0

    @property
    def optimizers(self) -> dict[str, torch.optim.Optimizer]:
        opts: dict[str, torch.optim.Optimizer] = {
            "actor_optimizer": self.actor_optimizer,
            "forward_optimizer": self.forward_optimizer,
            "backward_optimizer": self.backward_optimizer,
            "discriminator_optimizer": self.discriminator_optimizer,
            "critic_optimizer": self.critic_optimizer,
        }
        if self.aux_critic_optimizer is not None:
            opts["aux_critic_optimizer"] = self.aux_critic_optimizer
        return opts

    def _autocast(self):
        if self.use_bf16_amp:
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        return nullcontext()

    def _sync_gradients(self, params: Iterable[torch.nn.Parameter]) -> None:
        if not self.distributed or not dist.is_initialized():
            return
        world = dist.get_world_size()
        if world <= 1:
            return
        for param in params:
            if param.grad is not None:
                dist.all_reduce(param.grad, op=dist.ReduceOp.SUM)
                param.grad.div_(world)

    @torch.no_grad()
    def sync_buffers(self) -> None:
        if not self.distributed or not dist.is_initialized():
            return
        world = dist.get_world_size()
        if world <= 1:
            return
        for buf in self.policy.buffers():
            if buf.is_floating_point():
                dist.all_reduce(buf, op=dist.ReduceOp.SUM)
                buf.div_(world)

    @torch.no_grad()
    def broadcast_state(self, src: int = 0) -> None:
        if not self.distributed or not dist.is_initialized():
            return
        if dist.get_world_size() <= 1:
            return
        for module in (
            self.policy,
            self.target_forward_map,
            self.target_backward_map,
            self.target_critic,
            *(
                (self.target_aux_critic,)
                if self.target_aux_critic is not None
                else ()
            ),
        ):
            for p in module.parameters():
                dist.broadcast(p.data, src=src)
            for b in module.buffers():
                dist.broadcast(b.data, src=src)

    def _discriminator_reward(
        self, obs: Mapping[str, torch.Tensor], z: torch.Tensor
    ) -> torch.Tensor:
        with self._autocast():
            logits = self.policy.discriminator.compute_logits(obs, z)
        prob = torch.sigmoid(logits.float()).clamp(1e-7, 1.0 - 1e-7)
        return prob.log() - (1.0 - prob).log()

    @torch.no_grad()
    def _sample_mixed_z(
        self,
        train_next_obs: Mapping[str, torch.Tensor],
        expert_z: torch.Tensor,
    ) -> torch.Tensor:
        bsz = expert_z.shape[0]
        z_rand = self.policy.sample_z(bsz, device=self.device)
        p_goal = self.train_goal_ratio
        p_exp = self.expert_asm_ratio
        p_rand = max(0.0, 1.0 - p_goal - p_exp)
        probs = torch.tensor([p_goal, p_exp, p_rand], dtype=torch.float32, device=self.device)
        mix = torch.multinomial(probs, num_samples=bsz, replacement=True).reshape(-1, 1)

        perm = torch.randperm(bsz, device=self.device)
        perm_obs = {k: v[perm] for k, v in train_next_obs.items()}
        with self._autocast():
            z_goal = self.policy.project_z(self.policy.backward_map(perm_obs).float())

        out = torch.where(mix == 0, z_goal, z_rand)
        out = torch.where(mix == 1, expert_z, out)
        return out

    def update_step(
        self,
        replay_buffer: BFMReplayBuffer,
        expert_buffer: ExpertTrajectoryBuffer,
    ) -> dict[str, float]:
        """Execute one full FB-CPR-Aux update across D, FB, Critic(s), Actor, and EMA targets."""
        train_batch = replay_buffer.sample(self.batch_size, target_device=self.device)
        expert_batch = expert_buffer.sample(self.batch_size, seq_length=self.seq_length)

        train_obs = train_batch["observation"]
        train_action = train_batch["action"]
        train_next_obs = train_batch["next_observation"]
        train_z = train_batch["z"]
        discount = self.discount * (~train_batch["terminated"]).float()

        expert_obs = expert_batch["observation"]
        expert_next_obs = expert_batch["next_observation"]

        # 1. Update online observation normalizer with online transitions, then freeze for step
        self.policy.obs_normalizer.update(train_obs)
        self.policy.obs_normalizer.update(train_next_obs)
        train_obs = self.policy.normalize_obs_eval(train_obs)
        train_next_obs = self.policy.normalize_obs_eval(train_next_obs)
        expert_obs = self.policy.normalize_obs_eval(expert_obs)
        expert_next_obs = self.policy.normalize_obs_eval(expert_next_obs)

        with torch.no_grad(), self._autocast():
            b_exp = self.policy.backward_map(expert_next_obs).float()
            if self.seq_length > 1 and self.batch_size % self.seq_length == 0:
                b_exp = b_exp.view(
                    self.batch_size // self.seq_length, self.seq_length, -1
                ).mean(dim=1)
                expert_z = self.policy.project_z(b_exp).repeat_interleave(
                    self.seq_length, dim=0
                )
            else:
                expert_z = self.policy.project_z(b_exp)

        metrics: dict[str, torch.Tensor] = {}

        # 2. Discriminator update (+ WGAN-GP in FP32 eager, optional instance noise)
        if self.disc_obs_noise_std > 0.0:
            disc_exp_obs = {
                k: v + torch.randn_like(v) * self.disc_obs_noise_std
                for k, v in expert_obs.items()
            }
            disc_tr_obs = {
                k: v + torch.randn_like(v) * self.disc_obs_noise_std
                for k, v in train_obs.items()
            }
        else:
            disc_exp_obs = expert_obs
            disc_tr_obs = train_obs

        with self._autocast():
            exp_logits = self.policy.discriminator.compute_logits(disc_exp_obs, expert_z)
            tr_logits = self.policy.discriminator.compute_logits(disc_tr_obs, train_z)
        exp_loss = -F.logsigmoid(exp_logits.float())
        tr_loss = F.softplus(tr_logits.float())
        disc_loss = (exp_loss + tr_loss).mean()
        if self.grad_penalty_discriminator > 0.0:
            wgan_gp = gradient_penalty_wgan(
                self.policy.discriminator, disc_exp_obs, expert_z, disc_tr_obs, train_z
            )
            disc_loss = disc_loss + self.grad_penalty_discriminator * wgan_gp
            metrics["disc_wgan_gp_loss"] = wgan_gp.detach()

        self.discriminator_optimizer.zero_grad(set_to_none=True)
        disc_loss.backward()
        self._sync_gradients(self.policy.discriminator.parameters())
        self.discriminator_optimizer.step()
        metrics["disc_loss"] = disc_loss.detach()
        metrics["disc_expert_loss"] = exp_loss.mean().detach()
        metrics["disc_train_loss"] = tr_loss.mean().detach()

        # 3. Sample mixed z, push to ZBuffer, and relabel online batch
        z_mixed = self._sample_mixed_z(train_next_obs, expert_z)
        self.z_buffer.add(z_mixed)
        if self.relabel_ratio > 0.0:
            relabel_mask = (
                torch.rand((self.batch_size, 1), device=self.device)
                <= self.relabel_ratio
            )
            train_z = torch.where(relabel_mask, z_mixed, train_z)

        # Shared next-step actor distribution for FB and critic target draws
        with torch.no_grad(), self._autocast():
            target_dist = self.policy.actor(
                train_next_obs, train_z, self.policy.actor_std
            )

        # 4. Forward-Backward (FB) + Orthonormality (+ optional Q) update
        with torch.no_grad():
            next_action_fb = target_dist.sample(clip=self.stddev_clip).float()
            with self._autocast():
                target_fs = self.target_forward_map(
                    train_next_obs, train_z, next_action_fb
                )
                target_b = self.target_backward_map(train_next_obs)
            target_fs = target_fs.float()
            target_b = target_b.float()
            target_ms = torch.matmul(target_fs, target_b.T)
            _, _, target_m = _targets_with_pessimism(
                target_ms, self.fb_pessimism_penalty
            )

        with self._autocast():
            fs = self.policy.forward_map(train_obs, train_z, train_action)
            b = self.policy.backward_map(train_next_obs)
        fs = fs.float()
        b = b.float()
        ms = torch.matmul(fs, b.T)
        diff = ms - discount * target_m
        fb_offdiag = 0.5 * (diff * self.off_diag).pow(2).sum() / self.off_diag_sum
        fb_diag = -torch.diagonal(diff, dim1=1, dim2=2).mean() * ms.shape[0]
        fb_loss = fb_offdiag + fb_diag

        cov_bb = torch.matmul(b, b.T)
        orth_diag = -cov_bb.diag().mean()
        orth_offdiag = 0.5 * (cov_bb * self.off_diag).pow(2).sum() / self.off_diag_sum
        orth_loss = orth_offdiag + orth_diag
        fb_total = fb_loss + self.ortho_coef * orth_loss

        if self.q_loss_coef > 0.0:
            with torch.no_grad():
                next_qs = (target_fs * train_z).sum(dim=-1)
                _, _, next_q = _targets_with_pessimism(
                    next_qs, self.fb_pessimism_penalty
                )
                cov = (
                    torch.matmul(b.T, b) / b.shape[0]
                    + 1e-4 * torch.eye(b.shape[-1], device=self.device)
                )
                b_inv_cov = torch.linalg.solve(cov, b, left=False)
                implicit_r = (b_inv_cov * train_z).sum(dim=-1)
                target_q = implicit_r.detach() + discount.squeeze(-1) * next_q
            qs = (fs * train_z).sum(dim=-1)
            q_loss = 0.5 * fs.shape[0] * F.mse_loss(qs, target_q.expand(fs.shape[0], -1))
            fb_total = fb_total + self.q_loss_coef * q_loss
            metrics["q_loss"] = q_loss.detach()

        self.forward_optimizer.zero_grad(set_to_none=True)
        self.backward_optimizer.zero_grad(set_to_none=True)
        fb_total.backward()
        self._sync_gradients(
            (*self.policy.forward_map.parameters(), *self.policy.backward_map.parameters())
        )
        if self.clip_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(
                self.policy.forward_map.parameters(), self.clip_grad_norm
            )
            torch.nn.utils.clip_grad_norm_(
                self.policy.backward_map.parameters(), self.clip_grad_norm
            )
        self.forward_optimizer.step()
        self.backward_optimizer.step()

        metrics.update(
            {
                "fb_loss": fb_total.detach(),
                "fb_diag": fb_diag.detach(),
                "fb_offdiag": fb_offdiag.detach(),
                "orth_loss": orth_loss.detach(),
                "B_norm": b.norm(dim=-1).mean().detach(),
                "z_norm": train_z.norm(dim=-1).mean().detach(),
            }
        )

        # 5. Scalar weighted auxiliary reward + normalization
        aux_reward = torch.zeros(
            (self.batch_size, 1), dtype=torch.float32, device=self.device
        )
        for name, weight in self.aux_reward_weights.items():
            if name in train_batch["aux_rewards"]:
                term = train_batch["aux_rewards"][name]
                metrics[f"aux_rew/{name}"] = term.mean().detach()
                aux_reward = aux_reward + weight * term
        self.policy.aux_reward_normalizer.train()
        aux_reward_norm = self.policy.aux_reward_normalizer(aux_reward)

        # 6. Critic(s) update (discriminator reward Q + auxiliary reward Q)
        num_p = self.policy.num_parallel
        with torch.no_grad():
            disc_reward = self._discriminator_reward(train_obs, train_z)
            next_act_disc = target_dist.sample(clip=self.stddev_clip).float()
            next_act_aux = target_dist.sample(clip=self.stddev_clip).float()
            if self.policy.shared_critic:
                with self._autocast():
                    next_q_disc = self.target_critic(train_next_obs, train_z, next_act_disc)[0]
                    next_q_aux = self.target_critic(train_next_obs, train_z, next_act_aux)[1]
            else:
                assert self.target_aux_critic is not None
                with self._autocast():
                    next_q_disc = self.target_critic(train_next_obs, train_z, next_act_disc)
                    next_q_aux = self.target_aux_critic(train_next_obs, train_z, next_act_aux)
            _, _, v_disc = _targets_with_pessimism(
                next_q_disc.float(), self.critic_pessimism_penalty
            )
            _, _, v_aux = _targets_with_pessimism(
                next_q_aux.float(), self.aux_critic_pessimism_penalty
            )
            target_q_disc = disc_reward + discount * v_disc
            target_q_aux = aux_reward_norm + discount * v_aux

        if self.policy.shared_critic:
            with self._autocast():
                q_disc, q_aux = self.policy.critic(train_obs, train_z, train_action)
            disc_critic_loss = (
                0.5 * num_p * F.mse_loss(q_disc.float(), target_q_disc.expand(num_p, -1, -1))
            )
            aux_critic_loss = (
                0.5 * num_p * F.mse_loss(q_aux.float(), target_q_aux.expand(num_p, -1, -1))
            )
            total_critic_loss = disc_critic_loss + aux_critic_loss
            self.critic_optimizer.zero_grad(set_to_none=True)
            total_critic_loss.backward()
            self._sync_gradients(self.policy.critic.parameters())
            self.critic_optimizer.step()
        else:
            assert self.policy.aux_critic is not None
            assert self.aux_critic_optimizer is not None
            with self._autocast():
                q_disc = self.policy.critic(train_obs, train_z, train_action)
            disc_critic_loss = (
                0.5 * num_p * F.mse_loss(q_disc.float(), target_q_disc.expand(num_p, -1, -1))
            )
            self.critic_optimizer.zero_grad(set_to_none=True)
            disc_critic_loss.backward()
            self._sync_gradients(self.policy.critic.parameters())
            self.critic_optimizer.step()

            with self._autocast():
                q_aux = self.policy.aux_critic(train_obs, train_z, train_action)
            aux_critic_loss = (
                0.5 * num_p * F.mse_loss(q_aux.float(), target_q_aux.expand(num_p, -1, -1))
            )
            self.aux_critic_optimizer.zero_grad(set_to_none=True)
            aux_critic_loss.backward()
            self._sync_gradients(self.policy.aux_critic.parameters())
            self.aux_critic_optimizer.step()

        metrics.update(
            {
                "critic_loss": disc_critic_loss.detach(),
                "aux_critic_loss": aux_critic_loss.detach(),
                "mean_disc_reward": disc_reward.mean().detach(),
                "mean_aux_reward": aux_reward_norm.mean().detach(),
                "Q_disc_mean": q_disc.float().mean().detach(),
                "Q_aux_mean": q_aux.float().mean().detach(),
            }
        )

        # 7. Actor update (freeze critic & forward_map params, keep grad through action)
        frozen_modules: list[torch.nn.Module] = [self.policy.forward_map, self.policy.critic]
        if self.policy.aux_critic is not None:
            frozen_modules.append(self.policy.aux_critic)
        for mod in frozen_modules:
            mod.requires_grad_(False)
        try:
            with self._autocast():
                act_dist = self.policy.actor(train_obs, train_z, self.policy.actor_std)
                pi_action = act_dist.sample(clip=self.stddev_clip).float()
                if self.policy.shared_critic:
                    qs_d, qs_a = self.policy.critic(train_obs, train_z, pi_action)
                else:
                    assert self.policy.aux_critic is not None
                    qs_d = self.policy.critic(train_obs, train_z, pi_action)
                    qs_a = self.policy.aux_critic(train_obs, train_z, pi_action)
                fs_pi = self.policy.forward_map(train_obs, train_z, pi_action)

            _, _, q_d = _targets_with_pessimism(qs_d.float(), self.actor_pessimism_penalty)
            _, _, q_a = _targets_with_pessimism(qs_a.float(), self.actor_pessimism_penalty)
            qs_fb = (fs_pi.float() * train_z).sum(dim=-1)
            _, _, q_fb = _targets_with_pessimism(qs_fb, self.actor_pessimism_penalty)

            scale = q_fb.abs().mean().detach() if self.scale_reg else 1.0
            if self.scale_reg and self.scale_reg_max is not None:
                scale = scale.clamp(max=self.scale_reg_max)
            actor_loss = (
                -q_d.mean() * self.reg_coeff * scale
                - q_a.mean() * self.reg_coeff_aux * scale
                - q_fb.mean()
            )
            self.actor_optimizer.zero_grad(set_to_none=True)
            actor_loss.backward()
            self._sync_gradients(self.policy.actor.parameters())
            if self.clip_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(
                    self.policy.actor.parameters(), self.clip_grad_norm
                )
            self.actor_optimizer.step()
        finally:
            for mod in frozen_modules:
                mod.requires_grad_(True)

        metrics.update(
            {
                "actor_loss": actor_loss.detach(),
                "Q_fb": q_fb.mean().detach(),
                "Q_discriminator": q_d.mean().detach(),
                "Q_aux": q_a.mean().detach(),
            }
        )

        # 8. Target EMA soft updates + normalizer buffer sync
        with torch.no_grad():
            _soft_update_params(
                self.policy.forward_map.parameters(),
                self.target_forward_map.parameters(),
                self.fb_target_tau,
            )
            _soft_update_params(
                self.policy.backward_map.parameters(),
                self.target_backward_map.parameters(),
                self.fb_target_tau,
            )
            _soft_update_params(
                self.policy.critic.parameters(),
                self.target_critic.parameters(),
                self.critic_target_tau,
            )
            if self.target_aux_critic is not None and self.policy.aux_critic is not None:
                _soft_update_params(
                    self.policy.aux_critic.parameters(),
                    self.target_aux_critic.parameters(),
                    self.critic_target_tau,
                )
            self.sync_buffers()

        self.optimizer_steps += 1
        return {k: float(v.item()) for k, v in metrics.items()}

    def assert_finite(self) -> None:
        """Raise ValueError if any model parameter, buffer, or optimizer tensor is non-finite."""
        for name, param in self.policy.named_parameters():
            if not torch.isfinite(param).all():
                raise ValueError(f"Non-finite parameter detected in {name}")
        for name, buf in self.policy.named_buffers():
            if buf.is_floating_point() and not torch.isfinite(buf).all():
                raise ValueError(f"Non-finite buffer detected in {name}")
        for opt_name, opt in self.optimizers.items():
            for state in opt.state.values():
                for key, val in state.items():
                    if isinstance(val, torch.Tensor) and not torch.isfinite(val).all():
                        raise ValueError(
                            f"Non-finite optimizer state detected in {opt_name}.{key}"
                        )

    def state_dict(self) -> dict[str, Any]:
        state: dict[str, Any] = {
            "policy": self.policy.state_dict(),
            "target_forward_map": self.target_forward_map.state_dict(),
            "target_backward_map": self.target_backward_map.state_dict(),
            "target_critic": self.target_critic.state_dict(),
            "optimizers": {k: opt.state_dict() for k, opt in self.optimizers.items()},
            "z_buffer": self.z_buffer.state_dict(),
            "optimizer_steps": self.optimizer_steps,
        }
        if self.target_aux_critic is not None:
            state["target_aux_critic"] = self.target_aux_critic.state_dict()
        return state

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.policy.load_state_dict(state["policy"])
        self.target_forward_map.load_state_dict(state["target_forward_map"])
        self.target_backward_map.load_state_dict(state["target_backward_map"])
        self.target_critic.load_state_dict(state["target_critic"])
        if self.target_aux_critic is not None and "target_aux_critic" in state:
            self.target_aux_critic.load_state_dict(state["target_aux_critic"])
        for k, opt in self.optimizers.items():
            opt.load_state_dict(state["optimizers"][k])
        self.z_buffer.load_state_dict(state["z_buffer"])
        self.optimizer_steps = int(state["optimizer_steps"])


class BFMZeroWorker(Worker):
    """RLinf distributed Worker hosting co-located MJLab env, ReplayBuffer, and BFMZeroTrainerCore."""

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.env = None
        self.policy: BFMZeroPolicy | None = None
        self.trainer: BFMZeroTrainerCore | None = None
        self.replay_buffer: BFMReplayBuffer | None = None
        self.expert_buffer: ExpertTrajectoryBuffer | None = None
        self.current_obs: dict[str, torch.Tensor] | None = None
        self.current_z: torch.Tensor | None = None
        self.steps_since_z_sample: torch.Tensor | None = None
        self.n_traj_envs: int = 0
        self.traj_max_length: int = 250
        self.traj_motion_ids: torch.Tensor | None = None
        self.traj_frame_ids: torch.Tensor | None = None
        self.traj_steps: torch.Tensor | None = None
        self.local_env_steps = 0
        self.device: torch.device | None = None

    def _init_distributed(self) -> None:
        if self._world_size > 1 and not dist.is_initialized():
            backend = "nccl" if self.torch_platform.is_available() else "gloo"
            dist.init_process_group(
                backend=backend,
                init_method="env://",
                rank=self._rank,
                world_size=self._world_size,
                timeout=timedelta(seconds=300),
            )

    def _build_expert_buffer(self) -> ExpertTrajectoryBuffer:
        assert self.env is not None and self.device is not None
        mlib = self.env.motion_lib
        # Build consecutive (t, t+1) pairs across all loaded clips without crossing clip boundaries.
        obs_state_list: list[torch.Tensor] = []
        obs_priv_list: list[torch.Tensor] = []
        next_state_list: list[torch.Tensor] = []
        next_priv_list: list[torch.Tensor] = []
        weight_list: list[torch.Tensor] = []
        clip_lengths: list[int] = []

        for m_id in range(mlib.num_motions):
            length = int(mlib.lengths[m_id].item())
            if length < 2:
                continue
            m_ids = torch.full((length,), m_id, dtype=torch.long, device=self.device)
            f_ids = torch.arange(length, dtype=torch.long, device=self.device)
            ref_batch = mlib.get_frame_batch(m_ids, f_ids)
            ref_obs = mlib.build_reference_observations(
                ref_batch,
                ang_vel_scale=self.env.ang_vel_scale,
                dof_vel_scale=self.env.dof_vel_scale,
            )
            obs_state_list.append(ref_obs["state"][:-1])
            obs_priv_list.append(ref_obs["privileged_state"][:-1])
            next_state_list.append(ref_obs["state"][1:])
            next_priv_list.append(ref_obs["privileged_state"][1:])
            # Distribute each clip's category-balanced probability uniformly across its frames.
            n_pairs = length - 1
            clip_lengths.append(n_pairs)
            per_frame_w = float(mlib.clip_probs[m_id].item()) / max(1, n_pairs)
            weight_list.append(
                torch.full((n_pairs,), per_frame_w, dtype=torch.float32, device=self.device)
            )

        obs = {
            "state": torch.cat(obs_state_list, dim=0),
            "privileged_state": torch.cat(obs_priv_list, dim=0),
        }
        next_obs = {
            "state": torch.cat(next_state_list, dim=0),
            "privileged_state": torch.cat(next_priv_list, dim=0),
        }
        sample_weights = torch.cat(weight_list, dim=0)
        return ExpertTrajectoryBuffer(
            obs=obs,
            next_obs=next_obs,
            device=self.device,
            sample_weights=sample_weights,
            clip_lengths=clip_lengths,
        )

    def init_worker(self) -> dict[str, Any]:
        self._init_distributed()
        if self.torch_platform.is_available():
            self.torch_platform.set_device(0)
            self.device = torch.device("cuda:0")
            torch.set_float32_matmul_precision("high")
        else:
            self.device = torch.device("cpu")

        seed = int(self.cfg.actor.get("seed", 42)) + self._rank
        torch.manual_seed(seed)
        if self.torch_platform.is_available():
            self.torch_platform.manual_seed_all(seed)

        env_cfg = self.cfg.env.train
        num_envs_per_rank = int(env_cfg.total_num_envs) // self._world_size
        env_cls = get_env_cls(env_cfg.env_type, env_cfg)
        self.env = env_cls(
            cfg=env_cfg,
            rank=self._rank,
            num_envs=num_envs_per_rank,
            ret_device=str(self.device),
        )

        # Build policy via RLinf model registry
        policy = get_model(self.cfg.actor.model)
        if not isinstance(policy, BFMZeroPolicy):
            raise TypeError(
                f"BFMZeroWorker requires BFMZeroPolicy, got {type(policy).__name__}."
            )
        self.policy = policy.to(self.device)

        alg = self.cfg.algorithm
        optim = self.cfg.actor.optim
        self.trainer = BFMZeroTrainerCore(
            policy=self.policy,
            device=self.device,
            batch_size=int(self.cfg.actor.micro_batch_size),
            discount=float(alg.get("gamma", 0.98)),
            lr_actor=float(optim.get("lr", 1e-4)),
            lr_forward=float(optim.get("lr_forward", optim.get("lr", 1e-4))),
            lr_backward=float(optim.get("lr_backward", optim.get("lr", 1e-4))),
            lr_critic=float(optim.get("lr_critic", optim.get("lr", 1e-4))),
            lr_aux_critic=float(optim.get("lr_aux_critic", optim.get("lr", 1e-4))),
            lr_discriminator=float(
                optim.get("lr_discriminator", optim.get("lr", 1e-4))
            ),
            weight_decay=float(optim.get("weight_decay", 0.0)),
            weight_decay_discriminator=float(
                optim.get("weight_decay_discriminator", 1e-4)
            ),
            ortho_coef=float(alg.get("ortho_coef", 1.0)),
            q_loss_coef=float(alg.get("q_loss_coef", 0.0)),
            grad_penalty_discriminator=float(
                alg.get("grad_penalty_discriminator", 10.0)
            ),
            fb_pessimism_penalty=float(alg.get("fb_pessimism_penalty", 0.5)),
            critic_pessimism_penalty=float(alg.get("critic_pessimism_penalty", 0.5)),
            aux_critic_pessimism_penalty=float(
                alg.get("aux_critic_pessimism_penalty", 0.5)
            ),
            actor_pessimism_penalty=float(alg.get("actor_pessimism_penalty", 0.5)),
            reg_coeff=float(alg.get("reg_coeff", 0.05)),
            reg_coeff_aux=float(alg.get("reg_coeff_aux", 0.05)),
            scale_reg=bool(alg.get("scale_reg", True)),
            scale_reg_max=alg.get("scale_reg_max", 50.0),
            disc_obs_noise_std=float(alg.get("disc_obs_noise_std", 0.0)),
            fb_target_tau=float(alg.get("fb_target_tau", 0.005)),
            critic_target_tau=float(alg.get("critic_target_tau", 0.005)),
            relabel_ratio=float(alg.get("relabel_ratio", 0.8)),
            train_goal_ratio=float(alg.get("train_goal_ratio", 0.2)),
            expert_asm_ratio=float(alg.get("expert_asm_ratio", 0.5)),
            stddev_clip=float(alg.get("stddev_clip", 0.3)),
            clip_grad_norm=alg.get("clip_grad_norm", 10.0),
            z_buffer_size=int(alg.get("z_buffer_size", 10_000)),
            aux_reward_weights=dict(alg.get("aux_reward_weights", {})) or None,
            use_bf16_amp=bool(alg.get("use_bf16_amp", True)),
            distributed=self._world_size > 1,
            seq_length=int(alg.get("seq_length", 8)),
        )
        self.trainer.broadcast_state(src=0)

        self.expert_buffer = self._build_expert_buffer()
        replay_cfg = alg.get("replay_buffer", {}) or {}
        replay_capacity = int(replay_cfg.get("capacity_per_rank", 131_072))
        storage_dtype = (
            torch.bfloat16
            if str(replay_cfg.get("storage_dtype", "float16")) == "bfloat16"
            else torch.float16
        )
        obs_dims = {
            k: int(space.shape[0])
            for k, space in self.env.single_observation_space.spaces.items()
        }
        self.replay_buffer = BFMReplayBuffer(
            capacity=replay_capacity,
            obs_dims=obs_dims,
            action_dim=self.env.action_dim,
            z_dim=self.policy.z_dim,
            aux_reward_names=tuple(self.trainer.aux_reward_weights.keys()),
            device=self.device,
            storage_dtype=storage_dtype,
        )

        traj_ratio = float(alg.get("rollout_expert_traj_ratio", 0.5))
        self.n_traj_envs = max(
            0, min(self.env.num_envs, int(round(self.env.num_envs * traj_ratio)))
        )
        self.traj_max_length = int(alg.get("rollout_expert_traj_length", 250))
        if self.n_traj_envs > 0:
            self.traj_motion_ids = torch.zeros(
                self.n_traj_envs, dtype=torch.long, device=self.device
            )
            self.traj_frame_ids = torch.zeros(
                self.n_traj_envs, dtype=torch.long, device=self.device
            )
            self.traj_steps = torch.zeros(
                self.n_traj_envs, dtype=torch.long, device=self.device
            )
        self.steps_since_z_sample = torch.zeros(
            self.env.num_envs, dtype=torch.long, device=self.device
        )
        self._reset_rollout_state(seed=seed)

        resume_dir = self.cfg.runner.get("resume_dir", None)
        if resume_dir:
            self.load_checkpoint(str(resume_dir))

        gpu_name = (
            self.torch_platform.get_device_name(0)
            if self.torch_platform.is_available()
            else "cpu"
        )
        self.log_info(
            f"BFMZeroWorker rank={self._rank}/{self._world_size} ready on {gpu_name}, "
            f"num_envs={self.env.num_envs}, motions={self.env.motion_lib.num_motions}, "
            f"expert_transitions={len(self.expert_buffer)}, replay_cap={replay_capacity}"
        )
        return {
            "rank": self._rank,
            "world_size": self._world_size,
            "num_envs": self.env.num_envs,
            "num_motions": self.env.motion_lib.num_motions,
            "expert_transitions": len(self.expert_buffer),
            "optimizer_steps": self.trainer.optimizer_steps,
        }

    @torch.no_grad()
    def _sample_rollout_z(self, n: int) -> torch.Tensor:
        assert self.policy is not None and self.trainer is not None
        assert self.expert_buffer is not None and self.device is not None
        z = self.policy.sample_z(n, device=self.device)
        # Half of rollout latents come from encoding expert reference motions,
        # and once ZBuffer is populated mix in recent training latents as well.
        expert_frac = float(self.cfg.algorithm.get("rollout_expert_z_ratio", 0.5))
        n_exp = int(round(n * expert_frac))
        if n_exp > 0:
            exp_batch = self.expert_buffer.sample(n_exp)
            z[:n_exp] = self.policy.encode_backward(exp_batch["next_observation"])
        if len(self.trainer.z_buffer) >= n and n > n_exp:
            z_buf = self.trainer.z_buffer.sample(n - n_exp)
            half_rem = (n - n_exp) // 2
            if half_rem > 0:
                z[n_exp : n_exp + half_rem] = z_buf[:half_rem]
        return z

    @torch.no_grad()
    def _reset_traj_envs(self, traj_env_ids: torch.Tensor) -> None:
        assert self.env is not None and self.traj_motion_ids is not None
        assert self.traj_frame_ids is not None and self.traj_steps is not None
        n = int(traj_env_ids.numel())
        if n == 0:
            return
        mlib = self.env.motion_lib
        m_ids, f_ids = mlib.sample_frames(n)
        max_start = (mlib.lengths[m_ids] - 2).clamp_min(0)
        f_ids = torch.minimum(f_ids, max_start)
        self.traj_motion_ids[traj_env_ids] = m_ids
        self.traj_frame_ids[traj_env_ids] = f_ids
        self.traj_steps[traj_env_ids] = 0
        self.env.reset_envs(
            traj_env_ids,
            fixed_motion_ids=m_ids,
            fixed_frame_offsets=f_ids,
        )

    @torch.no_grad()
    def _update_traj_z(self) -> None:
        if self.n_traj_envs <= 0:
            return
        assert self.env is not None and self.policy is not None and self.current_z is not None
        assert self.traj_motion_ids is not None and self.traj_frame_ids is not None
        mlib = self.env.motion_lib
        seq_len = self.trainer.seq_length if self.trainer is not None else 1
        max_f = (mlib.lengths[self.traj_motion_ids] - 1).unsqueeze(1)
        if seq_len > 1:
            offsets = torch.arange(1, seq_len + 1, dtype=torch.long, device=self.device)
            win_frames = torch.minimum(
                self.traj_frame_ids.unsqueeze(1) + offsets.unsqueeze(0), max_f
            )
            flat_m = self.traj_motion_ids.unsqueeze(1).expand(-1, seq_len).reshape(-1)
            flat_f = win_frames.reshape(-1)
            ref_batch = mlib.get_frame_batch(flat_m, flat_f)
            ref_obs = mlib.build_reference_observations(
                ref_batch,
                ang_vel_scale=self.env.ang_vel_scale,
                dof_vel_scale=self.env.dof_vel_scale,
            )
            b_flat = self.policy.backward_map(self.policy.normalize_obs_eval(ref_obs)).float()
            b_mean = b_flat.view(self.n_traj_envs, seq_len, -1).mean(dim=1)
            self.current_z[: self.n_traj_envs] = self.policy.project_z(b_mean)
        else:
            next_frames = torch.minimum(self.traj_frame_ids + 1, max_f.squeeze(1))
            ref_batch = mlib.get_frame_batch(self.traj_motion_ids, next_frames)
            ref_obs = mlib.build_reference_observations(
                ref_batch,
                ang_vel_scale=self.env.ang_vel_scale,
                dof_vel_scale=self.env.dof_vel_scale,
            )
            self.current_z[: self.n_traj_envs] = self.policy.tracking_inference(ref_obs)

    @torch.no_grad()
    def _reset_rollout_state(self, seed: int | None = None) -> None:
        assert self.env is not None and self.steps_since_z_sample is not None
        self.current_obs, _ = self.env.reset(seed=seed)
        self.current_z = self._sample_rollout_z(self.env.num_envs)
        self.steps_since_z_sample.zero_()
        if self.n_traj_envs > 0:
            all_traj = torch.arange(
                self.n_traj_envs, dtype=torch.long, device=self.device
            )
            self._reset_traj_envs(all_traj)
            self.current_obs = self.env._compute_observations(add_noise=True)
            self._update_traj_z()

    @torch.no_grad()
    def collect_steps(self, num_steps: int, random_actions: bool = False) -> dict[str, float]:
        """Collect ``num_steps`` vectorized environment transitions into the GPU replay buffer."""
        assert self.env is not None and self.policy is not None
        assert self.replay_buffer is not None and self.current_obs is not None
        assert self.current_z is not None and self.steps_since_z_sample is not None

        z_resample_steps = int(self.cfg.algorithm.get("z_resample_steps", 150))
        mlib = self.env.motion_lib
        term_count = 0
        trunc_count = 0
        root_h_sum = 0.0
        upright_sum = 0.0

        for _ in range(num_steps):
            if self.n_traj_envs > 0:
                self._update_traj_z()

            if random_actions:
                action = (
                    torch.rand(
                        (self.env.num_envs, self.env.action_dim),
                        device=self.device,
                    )
                    * 2.0
                    - 1.0
                )
            else:
                action = self.policy.act(
                    self.current_obs,
                    self.current_z,
                    deterministic=False,
                    stddev_clip=self.trainer.stddev_clip if self.trainer else 0.3,
                )

            next_obs, _, terminated, truncated, info = self.env.step(action)
            self.replay_buffer.add_batch(
                obs=self.current_obs,
                action=action,
                next_obs=info["terminal_obs"],
                terminated=terminated,
                z=self.current_z,
                aux_rewards=info["aux_rewards"],
            )

            self.current_obs = next_obs
            self.steps_since_z_sample += 1
            self.local_env_steps += self.env.num_envs

            term_count += int(terminated.sum().item())
            trunc_count += int(truncated.sum().item())
            root_h_sum += float(info["root_height_mean"].item())
            upright_sum += float(info["upright_mean"].item())

            if self.n_traj_envs > 0:
                assert self.traj_motion_ids is not None
                assert self.traj_frame_ids is not None and self.traj_steps is not None
                n_t = self.n_traj_envs
                self.traj_frame_ids += 1
                self.traj_steps += 1
                traj_done = (
                    terminated[:n_t]
                    | truncated[:n_t]
                    | (self.traj_steps >= self.traj_max_length)
                    | (self.traj_frame_ids >= mlib.lengths[self.traj_motion_ids] - 1)
                )
                if traj_done.any():
                    reset_idx = torch.nonzero(traj_done, as_tuple=False).squeeze(-1)
                    self._reset_traj_envs(reset_idx)
                    self.current_obs = self.env._compute_observations(add_noise=True)

            if self.n_traj_envs < self.env.num_envs:
                n_t = self.n_traj_envs
                need_new_z = (
                    terminated[n_t:]
                    | truncated[n_t:]
                    | (self.steps_since_z_sample[n_t:] >= z_resample_steps)
                )
                if need_new_z.any():
                    idx = torch.nonzero(need_new_z, as_tuple=False).squeeze(-1) + n_t
                    self.current_z[idx] = self._sample_rollout_z(int(idx.numel()))
                    self.steps_since_z_sample[idx] = 0

        total_env_steps = max(1, num_steps * self.env.num_envs)
        return {
            "env/terminated_rate": term_count / total_env_steps,
            "env/truncated_rate": trunc_count / total_env_steps,
            "env/root_height_mean": root_h_sum / max(1, num_steps),
            "env/upright_mean": upright_sum / max(1, num_steps),
            "env/replay_size": float(len(self.replay_buffer)),
            "env/local_env_steps": float(self.local_env_steps),
        }

    def collect_and_update(
        self,
        num_collect_steps: int,
        num_updates: int,
        warmup: bool = False,
    ) -> dict[str, float]:
        """Run one rollout collection block followed by ``num_updates`` gradient steps."""
        assert self.trainer is not None and self.replay_buffer is not None
        assert self.expert_buffer is not None

        metrics = self.collect_steps(num_collect_steps, random_actions=warmup)
        if warmup or num_updates <= 0:
            metrics["train/optimizer_steps"] = float(self.trainer.optimizer_steps)
            return metrics

        agg: dict[str, float] = {}
        for _ in range(num_updates):
            step_m = self.trainer.update_step(self.replay_buffer, self.expert_buffer)
            for k, v in step_m.items():
                agg[k] = agg.get(k, 0.0) + v

        for k, v in agg.items():
            prefix = "" if "/" in k else "train/"
            metrics[f"{prefix}{k}"] = v / num_updates

        self.trainer.assert_finite()
        metrics["train/optimizer_steps"] = float(self.trainer.optimizer_steps)
        if self.torch_platform.is_available():
            metrics["sys/gpu_mem_alloc_mb"] = (
                self.torch_platform.memory_allocated(0) / (1024.0 * 1024.0)
            )
            metrics["sys/gpu_mem_peak_mb"] = (
                self.torch_platform.max_memory_allocated(0) / (1024.0 * 1024.0)
            )
        return metrics

    @torch.no_grad()
    def evaluate_tracking(
        self,
        num_episodes: int = 16,
        max_steps: int = 100,
    ) -> dict[str, float]:
        """Zero-shot motion-tracking evaluation via ``z_t = B(s_ref_t)`` on Q1 motions."""
        assert self.env is not None and self.policy is not None and self.device is not None
        mlib = self.env.motion_lib
        eval_n = min(int(num_episodes), self.env.num_envs)
        motion_ids = torch.arange(eval_n, dtype=torch.long, device=self.device) % mlib.num_motions
        frame_offsets = torch.zeros(eval_n, dtype=torch.long, device=self.device)

        env_ids = torch.arange(eval_n, dtype=torch.long, device=self.device)
        self.env.reset_envs(
            env_ids,
            fixed_motion_ids=motion_ids,
            fixed_frame_offsets=frame_offsets,
        )
        obs = self.env._compute_observations(add_noise=False)
        alive = torch.ones(eval_n, dtype=torch.bool, device=self.device)
        survival = torch.zeros(eval_n, dtype=torch.float32, device=self.device)
        joint_mae_sum = torch.zeros(eval_n, dtype=torch.float32, device=self.device)
        steps_counted = torch.zeros(eval_n, dtype=torch.float32, device=self.device)

        prev_auto_reset = self.env.auto_reset
        self.env.auto_reset = False
        try:
            for t in range(max_steps):
                ref_frames = (frame_offsets + t + 1).clamp_max(mlib.lengths[motion_ids] - 1)
                ref_batch = mlib.get_frame_batch(motion_ids, ref_frames)
                ref_obs = mlib.build_reference_observations(
                    ref_batch,
                    ang_vel_scale=self.env.ang_vel_scale,
                    dof_vel_scale=self.env.dof_vel_scale,
                )
                z_eval = self.policy.tracking_inference(ref_obs)
                eval_obs_slice = {k: v[:eval_n] for k, v in obs.items()}
                act_eval = self.policy.act(eval_obs_slice, z_eval, deterministic=True)
                full_act = torch.zeros(
                    (self.env.num_envs, self.env.action_dim),
                    dtype=torch.float32,
                    device=self.device,
                )
                full_act[:eval_n] = act_eval
                obs, _, terminated, truncated, _ = self.env.step(full_act)

                q_now = self.env.robot.data.joint_pos[:eval_n]
                finite_q = torch.isfinite(q_now).all(dim=-1)
                valid_step = alive & finite_q & ~terminated[:eval_n]
                safe_mae = torch.nan_to_num(
                    (q_now - ref_batch.dof_pos).abs().mean(dim=-1),
                    nan=0.0,
                    posinf=0.0,
                    neginf=0.0,
                )
                joint_mae_sum += torch.where(valid_step, safe_mae, torch.zeros_like(safe_mae))
                steps_counted += valid_step.float()
                alive = alive & finite_q & ~terminated[:eval_n] & ~truncated[:eval_n]
                survival += alive.float()
                if not alive.any():
                    break
        finally:
            self.env.auto_reset = prev_auto_reset
            # Restore clean training rollout state after sharing the MJLab env.
            self._reset_rollout_state()

        mean_mae = (joint_mae_sum / steps_counted.clamp_min(1.0)).mean().item()
        mean_surv = survival.mean().item()
        return {
            "eval/tracking_joint_mae_rad": float(mean_mae),
            "eval/tracking_survival_steps": float(mean_surv),
            "eval/tracking_alive_rate": float(alive.float().mean().item()),
        }

    def save_checkpoint(self, save_dir: str, step: int) -> dict[str, Any]:
        """Save full BFM-Zero state (rank 0 model/optimizers + per-rank replay shards)."""
        assert self.trainer is not None and self.replay_buffer is not None
        self.trainer.assert_finite()
        root = Path(save_dir)
        root.mkdir(parents=True, exist_ok=True)
        if self._rank == 0:
            state_path = root / "bfm_zero_state.pt"
            tmp = state_path.with_suffix(".pt.tmp")
            torch.save(self.trainer.state_dict(), tmp)
            tmp.replace(state_path)
            meta = {
                "step": int(step),
                "optimizer_steps": int(self.trainer.optimizer_steps),
                "world_size": self._world_size,
                "local_env_steps": int(self.local_env_steps),
                "global_env_steps": int(self.local_env_steps * self._world_size),
            }
            meta_path = root / "metadata.json"
            tmp_meta = meta_path.with_suffix(".json.tmp")
            tmp_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            tmp_meta.replace(meta_path)

        replay_path = root / f"replay_rank_{self._rank}.pt"
        self.replay_buffer.save(replay_path)
        if self._world_size > 1 and dist.is_initialized():
            dist.barrier()
        return {"checkpoint_dir": str(root), "optimizer_steps": self.trainer.optimizer_steps}

    def load_checkpoint(self, load_dir: str) -> dict[str, Any]:
        """Restore full model, target nets, optimizers, ZBuffer, and per-rank ReplayBuffer."""
        assert self.trainer is not None and self.replay_buffer is not None
        root = Path(load_dir)
        state = torch.load(
            root / "bfm_zero_state.pt", map_location=self.device, weights_only=False
        )
        self.trainer.load_state_dict(state)
        replay_path = root / f"replay_rank_{self._rank}.pt"
        if replay_path.is_file():
            self.replay_buffer.load(replay_path)
        meta_path = root / "metadata.json"
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self.local_env_steps = int(meta.get("local_env_steps", 0))
        self.log_info(
            f"Loaded BFM-Zero checkpoint from {root} "
            f"(optimizer_steps={self.trainer.optimizer_steps}, replay={len(self.replay_buffer)})"
        )
        return {"optimizer_steps": self.trainer.optimizer_steps}

    def shutdown(self) -> None:
        if self.env is not None:
            self.env.close()
        if dist.is_initialized():
            dist.destroy_process_group()
