# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Test the real Newton adapter with Warp's CPU backend."""

from pathlib import Path

import numpy as np
import pytest
from hydra import compose, initialize_config_dir

from envs.newton.newton_env import NewtonEnv


def test_hydra_smoke_config() -> None:
    """Compose the recipe and forward environment overrides."""
    config_dir = Path(__file__).resolve().parents[1] / "configs"
    with initialize_config_dir(config_dir=str(config_dir), version_base="1.3"):
        cfg = compose(config_name="smoke", overrides=["env.num_envs=2"])
    assert cfg.env.device == "cpu"
    assert cfg.chunk_steps == 8
    env = NewtonEnv(**cfg.env)
    obs, _ = env.reset()
    assert obs["states"].shape == (2, 6)
    assert obs["states"].dtype == np.float32


def test_hydra_rlinf_configs() -> None:
    """Compose the RLinf evaluation and PPO smoke recipes offline."""
    config_dir = Path(__file__).resolve().parents[1] / "configs"
    with initialize_config_dir(config_dir=str(config_dir), version_base="1.3"):
        eval_cfg = compose(config_name="worker_roundtrip")
        ppo_cfg = compose(config_name="ppo_smoke")
    assert eval_cfg.runner.only_eval is True
    assert eval_cfg.env.eval.env_type == "newton"
    assert eval_cfg.env.eval.device == "cpu"
    assert eval_cfg.env.eval.auto_reset is True
    assert ppo_cfg.runner.only_eval is False
    assert ppo_cfg.runner.max_epochs == 1
    assert ppo_cfg.env.eval is None
    assert ppo_cfg.env.train.env_type == "newton"
    assert ppo_cfg.env.train.device == "cuda"
    assert ppo_cfg.env.train.auto_reset is False
    assert ppo_cfg.actor.training_backend == "fsdp"
    assert ppo_cfg.actor.model.model_type == "mlp_policy"
    assert ppo_cfg.actor.model.obs_dim == 6
    assert ppo_cfg.actor.model.action_dim == 3
    assert ppo_cfg.actor.model.add_value_head is True
    assert ppo_cfg.rollout.rollout_backend == "huggingface"
    assert ppo_cfg.weight_syncer.type == "patch"


def test_world_isolation_and_partial_reset() -> None:
    """Compare an overlapping idle world against a single-world rollout."""
    env = NewtonEnv(num_envs=2)
    reference = NewtonEnv(num_envs=1)
    initial, _ = env.reset()
    reference.reset()

    actions = np.zeros((2, 72, 3), dtype=np.float32)
    actions[0, :, 0] = 1.0
    observations, _, _, _, _ = env.chunk_step(actions)
    reference_observations, _, _, _, _ = reference.chunk_step(actions[1:])
    batched = np.stack([obs["states"] for obs in observations])
    isolated = np.stack([obs["states"] for obs in reference_observations])

    np.testing.assert_allclose(batched[:, 1], isolated[:, 0], rtol=0, atol=1e-6)
    assert batched[-1, 0, 0] > 0.1
    assert batched[0, 1, 5] < 0.0
    assert batched[-1, 1, 2] == pytest.approx(0.15, abs=0.01)
    reset_obs, _ = env.reset([0])
    np.testing.assert_array_equal(reset_obs["states"][0], initial["states"][0])
    np.testing.assert_array_equal(reset_obs["states"][1], batched[-1, 1])


def test_chunk_auto_reset_preserves_terminal_state() -> None:
    """Expose the first terminal state and keep other worlds running."""
    env = NewtonEnv(num_envs=2, max_episode_steps=4)
    initial, _ = env.reset()
    idle = np.zeros((2, 3), dtype=np.float32)
    env.step(idle)
    env.step(idle)
    env.reset([1])

    obs, rewards, terminated, truncated, infos = env.chunk_step(
        np.zeros((2, 3, 3), dtype=np.float32)
    )
    assert rewards.dtype == np.float32
    assert terminated.dtype == truncated.dtype == np.bool_
    assert not terminated.any()
    np.testing.assert_array_equal(
        truncated, [[False, False, True], [False, False, False]]
    )
    np.testing.assert_array_equal(infos[-1]["_final_observation"], [True, False])
    final = infos[-1]["final_observation"]["states"]
    assert final[0, 2] < initial["states"][0, 2]
    np.testing.assert_array_equal(final[0], obs[1]["states"][0])
    np.testing.assert_array_equal(obs[-1]["states"][0], initial["states"][0])
    np.testing.assert_array_equal(obs[-1]["states"][1], final[1])


def test_world_freezes_until_explicit_reset() -> None:
    """Keep an expired world's pose, velocity and rewards stable."""
    env = NewtonEnv(num_envs=2, max_episode_steps=2, auto_reset=False)
    env.step(np.zeros((2, 3), dtype=np.float32))
    env.reset([1])
    observations, rewards, _, truncated, _ = env.chunk_step(
        np.ones((2, 3, 3), dtype=np.float32)
    )
    np.testing.assert_array_equal(truncated, [[True, True, True], [False, True, True]])
    np.testing.assert_array_equal(rewards[0, 1:], [0, 0])
    np.testing.assert_array_equal(rewards[1, 2:], [0])
    np.testing.assert_array_equal(
        observations[-1]["states"][0], observations[0]["states"][0]
    )
    np.testing.assert_array_equal(
        observations[-1]["states"][1], observations[1]["states"][1]
    )
    np.testing.assert_array_equal(env.truncated, [True, True])
    env.reset([0])
    np.testing.assert_array_equal(env.truncated, [False, True])


def test_rejects_invalid_action_batch_and_reset_indices() -> None:
    """Reject a malformed request before advancing the physics."""
    env = NewtonEnv(num_envs=2)
    with pytest.raises(ValueError, match="Expected actions"):
        env.chunk_step(np.zeros((2, 0, 3), dtype=np.float32))
    with pytest.raises(ValueError, match="finite"):
        env.step(np.full((2, 3), np.nan, dtype=np.float32))
    with pytest.raises(ValueError, match="integer indices"):
        env.reset([2])


def test_worker_eval_guard_and_frozen_metrics() -> None:
    """Reject eval auto_reset=false in train+eval mode and count truncations once."""
    pytest.importorskip("rlinf")
    from omegaconf import OmegaConf
    from rlinf.envs.layout import EnvAssignment

    from envs.newton.newton_env.worker import NewtonEnvWorker

    worker = NewtonEnvWorker.__new__(NewtonEnvWorker)
    worker.cfg = OmegaConf.create({"env": {}})
    worker.stage_num = 1
    eval_cfg = OmegaConf.create(
        {
            "env_type": "newton",
            "device": "cpu",
            "max_episode_steps": 2,
            "auto_reset": False,
            "video_cfg": {"save_video": False},
        }
    )
    assignment = EnvAssignment(name=None, cfg=eval_cfg, rank=0, world_size=1)
    with pytest.raises(ValueError, match="auto_reset=true"):
        worker._setup_env_and_wrappers(
            assignment, num_envs_per_stage=2, insert_delay=False
        )

    env = NewtonEnv(num_envs=2, max_episode_steps=2, auto_reset=False)
    env.reset()
    actions = np.zeros((2, 3, 3), dtype=np.float32)
    _, metrics_first = NewtonEnvWorker._step_newton(env, actions)
    assert metrics_first["episode_length"].tolist() == [2, 2]
    _, metrics_frozen = NewtonEnvWorker._step_newton(env, actions)
    assert metrics_frozen == {}
    env.reset([0])
    _, metrics_after_reset = NewtonEnvWorker._step_newton(env, actions)
    assert metrics_after_reset["episode_length"].tolist() == [2]

    staggered = NewtonEnv(num_envs=2, max_episode_steps=3, auto_reset=False)
    staggered.reset()
    staggered.step(np.zeros((2, 3), dtype=np.float32))
    staggered.reset([1])
    snap = staggered.truncated
    assert not np.shares_memory(snap, staggered._elapsed_steps)
    step_two = np.zeros((2, 2, 3), dtype=np.float32)
    _, metrics_w0 = NewtonEnvWorker._step_newton(staggered, step_two)
    assert snap.tolist() == [False, False]
    assert metrics_w0["episode_length"].tolist() == [3]
    _, metrics_w1 = NewtonEnvWorker._step_newton(staggered, step_two)
    assert metrics_w1["episode_length"].tolist() == [3]
    _, metrics_both_frozen = NewtonEnvWorker._step_newton(staggered, step_two)
    assert metrics_both_frozen == {}

    # env_interact_step returns torch.Tensor observations, clips finite Gaussian actions,
    # and rejects non-finite policy outputs.
    import torch

    worker.env_list = [NewtonEnv(num_envs=2, max_episode_steps=4, auto_reset=False)]
    worker.env_list[0].reset()
    clipped_out, _, _ = worker.env_interact_step(
        torch.full((2, 1, 3), 2.5, dtype=torch.float32), stage_id=0
    )
    assert isinstance(clipped_out.obs["states"], torch.Tensor)
    assert clipped_out.obs["states"].shape == (2, 6)
    with pytest.raises(ValueError, match="finite"):
        worker.env_interact_step(
            torch.full((2, 1, 3), float("inf"), dtype=torch.float32), stage_id=0
        )

    # env_evaluate_step applies the same finiteness check and [-1, 1] action clip.
    worker.eval_env_list = [NewtonEnv(num_envs=2, max_episode_steps=4, auto_reset=True)]
    worker.eval_env_list[0].reset()
    eval_out, _ = worker.env_evaluate_step(
        np.full((2, 1, 3), -2.5, dtype=np.float32), stage_id=0
    )
    assert isinstance(eval_out.obs["states"], torch.Tensor)
    assert eval_out.obs["states"].shape == (2, 6)
    with pytest.raises(ValueError, match="finite"):
        worker.env_evaluate_step(
            np.full((2, 1, 3), np.nan, dtype=np.float32), stage_id=0
        )
