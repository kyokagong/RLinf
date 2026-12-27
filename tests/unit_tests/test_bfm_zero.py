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

"""Unit tests for native RLinf BFM-Zero policy, buffers, trainer core, and runner."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

from rlinf.config import SupportedModel
from rlinf.models import get_model
from rlinf.models.embodiment.bfm_zero import (
    BFMReplayBuffer,
    BFMZeroPolicy,
    ExpertTrajectoryBuffer,
    ZBuffer,
)
from rlinf.runners.bfm_zero_runner import _average_rank_metrics
from rlinf.workers.actor.bfm_zero_worker import BFMZeroTrainerCore


def _make_policy(shared_critic: bool = True) -> BFMZeroPolicy:
    cfg = OmegaConf.create(
        {
            "model_type": "bfm_zero_policy",
            "action_dim": 22,
            "z_dim": 32,
            "obs_dims": {
                "state": 50,
                "last_action": 22,
                "history_actor": 288,
                "privileged_state": 138,
            },
            "actor_obs_keys": ["state", "last_action", "history_actor"],
            "critic_obs_keys": ["privileged_state"],
            "backward_obs_keys": ["privileged_state"],
            "discriminator_obs_keys": ["privileged_state"],
            "num_parallel": 2,
            "shared_critic": shared_critic,
            "embed_dim": 32,
            "hidden_dim": 64,
            "backward_hidden_dim": 32,
            "num_blocks": 1,
            "actor_std": 0.2,
            "norm_z": True,
            "obs_clip": 10.0,
            "precision": "32",
            "is_lora": False,
            "load_to_device": False,
        }
    )
    policy = get_model(cfg)
    assert isinstance(policy, BFMZeroPolicy)
    return policy


def _fake_obs(batch_size: int) -> dict[str, torch.Tensor]:
    return {
        "state": torch.randn(batch_size, 50),
        "last_action": torch.randn(batch_size, 22),
        "history_actor": torch.randn(batch_size, 288),
        "privileged_state": torch.randn(batch_size, 138),
    }


def test_bfm_zero_model_registration_and_inference():
    assert SupportedModel("bfm_zero_policy") == SupportedModel.BFM_ZERO_POLICY
    policy = _make_policy(shared_critic=True)
    obs = _fake_obs(8)

    z = policy.sample_z(8, device="cpu")
    assert z.shape == (8, 32)
    torch.testing.assert_close(
        z.norm(dim=-1),
        torch.full((8,), math.sqrt(32.0)),
        atol=1e-4,
        rtol=1e-4,
    )

    actions, extras = policy.predict_action_batch({**obs, "z": z}, mode="eval")
    assert actions.shape == (8, 22)
    assert actions.abs().max() <= 1.0 + 1e-6
    assert extras["z"].shape == (8, 32)

    z_track = policy.tracking_inference(obs)
    assert z_track.shape == (8, 32)
    z_goal = policy.goal_inference(obs)
    torch.testing.assert_close(z_track, z_goal)

    rewards = torch.linspace(-1.0, 1.0, 8)
    z_rew = policy.reward_inference(obs, rewards, batch_size=4)
    assert z_rew.shape == (1, 32)
    assert torch.isfinite(z_rew).all()


def test_buffers_ring_overwrite_and_persistence(tmp_path: Path):
    zbuf = ZBuffer(capacity=10, z_dim=8, device="cpu")
    zbuf.add(torch.ones(6, 8))
    zbuf.add(torch.full((7, 8), 2.0))
    assert len(zbuf) == 10
    sampled = zbuf.sample(5)
    assert sampled.shape == (5, 8)

    zbuf2 = ZBuffer(capacity=10, z_dim=8, device="cpu")
    zbuf2.load_state_dict(zbuf.state_dict())
    assert len(zbuf2) == len(zbuf)
    torch.testing.assert_close(zbuf2.storage, zbuf.storage)

    obs_dims = {"state": 50, "last_action": 22, "history_actor": 288, "privileged_state": 138}
    aux_names = ("action_rate", "upright")
    rbuf = BFMReplayBuffer(
        capacity=12,
        obs_dims=obs_dims,
        action_dim=22,
        z_dim=16,
        aux_reward_names=aux_names,
        device="cpu",
        storage_dtype=torch.float32,
    )
    for _ in range(3):
        rbuf.add_batch(
            obs=_fake_obs(5),
            action=torch.randn(5, 22),
            next_obs=_fake_obs(5),
            terminated=torch.zeros(5, dtype=torch.bool),
            z=torch.randn(5, 16),
            aux_rewards={"action_rate": torch.randn(5), "upright": torch.ones(5)},
        )
    assert len(rbuf) == 12
    batch = rbuf.sample(4)
    assert batch["observation"]["state"].shape == (4, 50)
    assert batch["aux_rewards"]["upright"].shape == (4, 1)

    save_path = tmp_path / "replay_rank_0.pt"
    rbuf.save(save_path)
    rbuf_loaded = BFMReplayBuffer(
        capacity=12,
        obs_dims=obs_dims,
        action_dim=22,
        z_dim=16,
        aux_reward_names=aux_names,
        device="cpu",
        storage_dtype=torch.float32,
    )
    rbuf_loaded.load(save_path)
    assert len(rbuf_loaded) == 12
    torch.testing.assert_close(rbuf_loaded.actions, rbuf.actions)


@pytest.mark.parametrize("shared_critic", [True, False])
def test_bfm_zero_trainer_updates_all_networks_and_checkpoints(shared_critic: bool):
    torch.manual_seed(123)
    policy = _make_policy(shared_critic=shared_critic)
    trainer = BFMZeroTrainerCore(
        policy=policy,
        device="cpu",
        batch_size=16,
        q_loss_coef=0.1,
        use_bf16_amp=False,
        distributed=False,
    )

    obs_dims = policy.obs_dims
    aux_names = tuple(trainer.aux_reward_weights.keys())
    replay = BFMReplayBuffer(
        capacity=64,
        obs_dims=obs_dims,
        action_dim=22,
        z_dim=32,
        aux_reward_names=aux_names,
        device="cpu",
        storage_dtype=torch.float32,
    )
    replay.add_batch(
        obs=_fake_obs(64),
        action=torch.randn(64, 22).clamp(-1.0, 1.0),
        next_obs=_fake_obs(64),
        terminated=torch.zeros(64, dtype=torch.bool),
        z=policy.sample_z(64, device="cpu"),
        aux_rewards={k: torch.randn(64) for k in aux_names},
    )
    expert = ExpertTrajectoryBuffer(
        obs={"state": torch.randn(64, 50), "privileged_state": torch.randn(64, 138)},
        next_obs={"state": torch.randn(64, 50), "privileged_state": torch.randn(64, 138)},
        device="cpu",
    )

    before = {
        name: param.detach().clone()
        for name, param in policy.named_parameters()
    }
    target_before = [p.detach().clone() for p in trainer.target_forward_map.parameters()]

    metrics = trainer.update_step(replay, expert)
    assert trainer.optimizer_steps == 1
    assert all(math.isfinite(v) for v in metrics.values())
    for required in ("fb_loss", "orth_loss", "disc_loss", "critic_loss", "aux_critic_loss", "actor_loss"):
        assert required in metrics

    # Every sub-network must actually receive gradient updates
    for prefix in ("actor.", "forward_map.", "backward_map.", "discriminator.", "critic."):
        changed = any(
            not torch.equal(before[n], p.detach())
            for n, p in policy.named_parameters()
            if n.startswith(prefix)
        )
        assert changed, f"Sub-network {prefix} parameters did not change after update_step"
    if not shared_critic:
        assert any(
            not torch.equal(before[n], p.detach())
            for n, p in policy.named_parameters()
            if n.startswith("aux_critic.")
        )

    # Target networks must EMA-update
    assert any(
        not torch.equal(b, p.detach())
        for b, p in zip(target_before, trainer.target_forward_map.parameters())
    )
    trainer.assert_finite()

    # Checkpoint round-trip
    ckpt = trainer.state_dict()
    policy2 = _make_policy(shared_critic=shared_critic)
    trainer2 = BFMZeroTrainerCore(
        policy=policy2,
        device="cpu",
        batch_size=16,
        q_loss_coef=0.1,
        use_bf16_amp=False,
        distributed=False,
    )
    trainer2.load_state_dict(ckpt)
    assert trainer2.optimizer_steps == 1
    for p1, p2 in zip(policy.parameters(), policy2.parameters()):
        torch.testing.assert_close(p1, p2)

    # NaN detection must fail loudly
    with torch.no_grad():
        next(policy2.actor.parameters()).fill_(float("nan"))
    with pytest.raises(ValueError, match="Non-finite parameter"):
        trainer2.assert_finite()


def test_average_rank_metrics():
    agg = _average_rank_metrics([{"a": 1.0, "b": 4.0}, {"a": 3.0, "b": 6.0}])
    assert agg == {"a": 2.0, "b": 5.0}


def test_ipc_flat_packers_and_sync_names():
    from rlinf.models.embodiment.bfm_zero import (
        FlatDictBuffer,
        FlatTensorPacker,
        act_packet_schema,
        obs_packet_schema,
        sync_param_names,
        transition_packet_schema,
    )

    actor_policy = _make_policy(shared_critic=True)
    rollout_policy = _make_policy(shared_critic=True)
    # Perturb actor_policy obs_normalizer buffers + actor/backward params
    actor_policy.obs_normalizer.update(_fake_obs(16))
    with torch.no_grad():
        for p in actor_policy.parameters():
            p.add_(0.123)

    names = sync_param_names(actor_policy)
    assert any(n.startswith("actor.") for n in names)
    assert any(n.startswith("backward_map.") for n in names)
    assert any(n.startswith("obs_normalizer.") for n in names)
    assert not any(n.startswith("critic.") for n in names)
    assert not any(n.startswith("forward_map.") for n in names)
    assert not any(n.startswith("discriminator.") for n in names)

    src_packer = FlatTensorPacker(actor_policy, names, device="cpu")
    dst_packer = FlatTensorPacker(rollout_policy, names, device="cpu")
    critic_before = next(rollout_policy.critic.parameters()).detach().clone()

    dst_packer.buffer.copy_(src_packer.pack())
    dst_packer.unpack()

    for p1, p2 in zip(actor_policy.actor.parameters(), rollout_policy.actor.parameters()):
        torch.testing.assert_close(p1, p2)
    for p1, p2 in zip(
        actor_policy.backward_map.parameters(), rollout_policy.backward_map.parameters()
    ):
        torch.testing.assert_close(p1, p2)
    torch.testing.assert_close(
        next(rollout_policy.critic.parameters()), critic_before
    )

    obs_dims = actor_policy.obs_dims
    obs_buf = FlatDictBuffer(obs_packet_schema(8, obs_dims, n_traj_envs=4, seq_length=3), "cpu")
    obs_in = {
        "state": torch.randn(8, 50),
        "last_action": torch.randn(8, 22),
        "history_actor": torch.randn(8, 288),
        "need_new_z": torch.tensor([False, False, False, False, True, False, True, True]),
        "ref_priv_obs": torch.randn(4, 3, 138),
    }
    obs_buf.pack(obs_in)
    for k, v in obs_in.items():
        torch.testing.assert_close(obs_buf.views[k], v)

    act_buf = FlatDictBuffer(act_packet_schema(8, 22, 32), "cpu")
    act_in = {"action": torch.randn(8, 22), "z": torch.randn(8, 32)}
    act_buf.pack(act_in)
    torch.testing.assert_close(act_buf.views["action"], act_in["action"])
    torch.testing.assert_close(act_buf.views["z"], act_in["z"])

    trans_buf = FlatDictBuffer(
        transition_packet_schema(8, obs_dims, 22, 32, ("action_rate", "energy")), "cpu"
    )
    trans_in = {
        "action": torch.randn(8, 22),
        "z": torch.randn(8, 32),
        "terminated": torch.zeros(8, dtype=torch.bool),
        "reset_mask": torch.zeros(8, dtype=torch.bool),
        "aux_action_rate": torch.randn(8),
        "aux_energy": torch.randn(8),
    }
    for k, d in obs_dims.items():
        trans_in[f"obs_{k}"] = torch.randn(8, d)
        trans_in[f"next_obs_{k}"] = torch.randn(8, d)
    trans_buf.pack(trans_in)
    for k, v in trans_in.items():
        torch.testing.assert_close(trans_buf.views[k], v)


def test_replay_buffer_2d_and_split_depths(tmp_path):
    from rlinf.models.embodiment.bfm_zero import BFMReplayBuffer2D, BFMZeroPolicy

    # 1. Per-module num_blocks (UFO-style: Actor/Forward/Critic=6, Disc=2, Backward=2)
    policy_split = BFMZeroPolicy(
        obs_dims={"state": 50, "last_action": 22, "history_actor": 288, "privileged_state": 138},
        action_dim=22,
        z_dim=32,
        hidden_dim=64,
        backward_hidden_dim=32,
        num_blocks=6,
        backward_num_blocks=2,
        discriminator_num_blocks=2,
    )
    policy_full = BFMZeroPolicy(
        obs_dims={"state": 50, "last_action": 22, "history_actor": 288, "privileged_state": 138},
        action_dim=22,
        z_dim=32,
        hidden_dim=64,
        backward_hidden_dim=32,
        num_blocks=6,
    )
    n_params = lambda m: sum(p.numel() for p in m.parameters())
    assert n_params(policy_split.actor) == n_params(policy_full.actor)
    assert n_params(policy_split.forward_map) == n_params(policy_full.forward_map)
    assert n_params(policy_split.critic) == n_params(policy_full.critic)
    assert n_params(policy_split.backward_map) < n_params(policy_full.backward_map)
    assert n_params(policy_split.discriminator) < n_params(policy_full.discriminator)
    policy = policy_split

    # 2. 2D CPU ReplayBuffer with reset-boundary detection and slim eval snapshot
    buf = BFMReplayBuffer2D(
        num_steps=10,
        num_envs=4,
        obs_dims=policy.obs_dims,
        action_dim=22,
        z_dim=32,
        aux_reward_names=("action_rate",),
        device="cpu",
        storage_dtype=torch.bfloat16,
    )
    # Feed 6 sequential steps; simulate an episode reset on env 0 between step 2 and 3
    cur = _fake_obs(4)
    for step in range(6):
        nxt = {k: v + 0.05 for k, v in cur.items()}
        buf.add_batch(
            obs=cur,
            action=torch.zeros(4, 22),
            next_obs=nxt,
            terminated=torch.zeros(4, dtype=torch.bool),
            z=torch.ones(4, 32),
            aux_rewards={"action_rate": torch.zeros(4)},
        )
        cur = {k: v.clone() for k, v in nxt.items()}
        if step == 2:
            cur["state"][0].add_(5.0)  # Large jump mimics reset on env 0
            cur["privileged_state"][0].add_(5.0)

    assert len(buf) == 5 * 4
    assert not bool(buf.valid_next[2, 0].item())
    assert bool(buf.valid_next[2, 1].item())

    batch = buf.sample(16, target_device="cpu")
    # Every sampled pair must have next_obs["state"] == obs["state"] + 0.05 (no cross-reset pair!)
    diff = (batch["next_observation"]["state"] - batch["observation"]["state"] - 0.05).abs().max()
    assert diff.item() < 0.05

    eval_path = tmp_path / "replay_rank_0.pt"
    buf.save_eval_sample(eval_path, max_samples=12)
    loaded = torch.load(eval_path, map_location="cpu", weights_only=False)
    assert loaded["format"] == "eval_sample_v1"
    assert loaded["next_obs"]["privileged_state"].shape == (12, 138)


def test_replay_buffer_2d_valid_next_under_obs_noise_and_ufo_normalizers():
    """Explicit reset_mask keeps valid_next exact under obs_noise_std=0.01, and normalizers match UFO."""
    from rlinf.models.embodiment.bfm_zero import BFMReplayBuffer2D

    obs_dims = {"state": 50, "last_action": 22, "history_actor": 288, "privileged_state": 138}
    buf = BFMReplayBuffer2D(
        num_steps=16,
        num_envs=8,
        obs_dims=obs_dims,
        action_dim=22,
        z_dim=32,
        aux_reward_names=("penalty_action_rate",),
        device="cpu",
        storage_dtype=torch.bfloat16,
    )
    cur = _fake_obs(8)
    prev_reset = torch.ones(8, dtype=torch.bool)
    for step in range(10):
        nxt = {k: v + 0.02 for k, v in cur.items()}
        # Re-sample fresh obs noise on state every step (simulating env obs_noise_std=0.01)
        noisy_obs = {k: v.clone() for k, v in cur.items()}
        noisy_obs["state"] = noisy_obs["state"] + torch.randn_like(noisy_obs["state"]) * 0.01
        buf.add_batch(
            obs=noisy_obs,
            action=torch.zeros(8, 22),
            next_obs=nxt,
            terminated=torch.zeros(8, dtype=torch.bool),
            z=torch.ones(8, 32),
            aux_rewards={"penalty_action_rate": torch.zeros(8)},
            reset_mask=prev_reset,
        )
        cur = {k: v.clone() for k, v in nxt.items()}
        prev_reset = torch.zeros(8, dtype=torch.bool)
        if step == 4:
            prev_reset[0] = True  # Only env 0 resets between step 4 and 5

    # 9 transitions x 8 envs = 72 slots; only (step=4, env=0) reset -> 71/72 valid (~98.6%)
    frac = buf.valid_next_fraction()
    assert frac > 0.95, f"Expected valid_next_fraction > 0.95 under obs noise, got {frac}"
    assert not bool(buf.valid_next[4, 0].item())
    assert bool(buf.valid_next[4, 1].item())

    # Verify UFO EMA aux reward normalizer preserves sign and zero
    from rlinf.models.embodiment.bfm_zero.networks import DictObsNormalizer, ScalarNormalizer

    aux_norm = ScalarNormalizer(tau=0.99, translate=False, scale=True)
    aux_norm.train()
    penalties = -torch.linspace(0.5, 4.5, 64).unsqueeze(-1)
    normed = aux_norm(penalties)
    assert (normed < 0.0).all()
    aux_norm.eval()
    assert float(aux_norm(torch.zeros(1, 1)).item()) == 0.0

    # Verify UFO BatchNorm1d obs normalizer tracks recent stats cleanly
    obs_norm = DictObsNormalizer({"state": 50}, momentum=0.01)
    x = torch.randn(64, 50) * 3.0 + 5.0
    obs_norm.update({"state": x})
    obs_norm.eval()
    y = obs_norm({"state": x})["state"]
    assert torch.isfinite(y).all() and y.shape == (64, 50)
