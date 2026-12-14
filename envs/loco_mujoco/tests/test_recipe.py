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

"""Check the recipe and worker contracts without simulator assets."""

import os
from pathlib import Path

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from loco_mujoco_hub.train import RemoteUnitreeH1, UnitreeH1Worker, launch_worker


def test_compose_unitreeh1_recipe():
    config = Path(__file__).resolve().parents[1] / "configs"
    with initialize_config_dir(version_base="1.3", config_dir=str(config)):
        recipe = compose(config_name="unitreeh1_walk", overrides=["iterations=2"])
    assert recipe.iterations == 2
    assert recipe.ppo.obs_groups.actor == ["policy"]
    assert recipe.ppo.obs_groups.critic == ["policy"]


class _WorkerResult:
    def __init__(self, value):
        self.value = value

    def wait(self):
        return [self.value]


class _StubWorker:
    def __init__(self, initial_observation, *steps):
        self.observation = initial_observation
        self.steps = iter(steps)
        self.actions = []

    def describe(self):
        return _WorkerResult((np.array([-0.5, -1.0]), np.array([0.75, 1.0]), 10))

    def initial_observation(self):
        return _WorkerResult(self.observation)

    def step(self, action):
        self.actions.append(action)
        return _WorkerResult(next(self.steps))


def test_remote_cpu_clips_actions_and_uses_reset_observation():
    worker = _StubWorker(
        [0.0, 0.5],
        ([1.0, 1.5], 0.25, (False, False), None),
        ([9.0, 9.5], 0.75, (False, True), [2.0, 2.5]),
    )
    env = RemoteUnitreeH1(worker)
    assert env.num_actions == 2 and env.max_episode_length == 10
    torch.testing.assert_close(
        env.get_observations()["policy"], torch.tensor([[0.0, 0.5]])
    )

    obs, reward, ended, extras = env.step(torch.tensor([[-2.0, 2.0]]))
    np.testing.assert_array_equal(worker.actions[0], [-0.5, 1.0])
    torch.testing.assert_close(obs["policy"], torch.tensor([[1.0, 1.5]]))
    torch.testing.assert_close(reward, torch.tensor([0.25]))
    assert ended.tolist() == extras["time_outs"].tolist() == [False]
    assert env.episode_length_buf.tolist() == [1]

    obs, reward, ended, extras = env.step(torch.tensor([[0.5, -0.5]]))
    np.testing.assert_array_equal(worker.actions[1], [0.5, -0.5])
    torch.testing.assert_close(obs["policy"], torch.tensor([[2.0, 2.5]]))
    torch.testing.assert_close(reward, torch.tensor([0.75]))
    assert ended.tolist() == extras["time_outs"].tolist() == [True]
    assert env.episode_length_buf.tolist() == [0]


def test_remote_mjwarp_keeps_actions_batched_and_masks_endings():
    observations = [[0.0], [1.0], [2.0], [3.0]]
    worker = _StubWorker(
        np.zeros((4, 1)),
        (
            observations,
            [0.5, 1.0, 1.5, 2.0],
            ([False, True, False, True], [False, False, True, True]),
            None,
        ),
    )
    env = RemoteUnitreeH1(worker, num_envs=4, backend="mjwarp")
    env.episode_length_buf.copy_(torch.tensor([2, 3, 4, 5]))

    obs, reward, ended, extras = env.step(
        torch.tensor([[-2.0, 0.0], [0.25, 2.0], [2.0, -2.0], [0.5, -0.5]])
    )
    np.testing.assert_array_equal(
        worker.actions[0], [[-0.5, 0.0], [0.25, 1.0], [0.75, -1.0], [0.5, -0.5]]
    )
    torch.testing.assert_close(obs["policy"], torch.tensor(observations))
    torch.testing.assert_close(reward, torch.tensor([0.5, 1.0, 1.5, 2.0]))
    assert ended.tolist() == [False, True, True, True]
    assert extras["time_outs"].tolist() == [False, False, True, False]
    assert env.episode_length_buf.tolist() == [3, 0, 0, 0]


@pytest.mark.parametrize(
    "backend,num_envs", [("cpu", 0), ("cpu", 2), ("mjwarp", 0), ("unknown", 1)]
)
def test_launch_worker_rejects_invalid_backend_or_count(backend, num_envs):
    with pytest.raises(ValueError, match="backend=cpu with num_envs=1"):
        launch_worker(0, backend, num_envs, 0)


def test_worker_rejects_unknown_backend_before_setup():
    with pytest.raises(ValueError, match="got 'unknown'"):
        UnitreeH1Worker(seed=0, backend="unknown")


@pytest.mark.skipif(
    os.environ.get("H1_TEST_MJWARP") != "1",
    reason="set H1_TEST_MJWARP=1 to run the single-GPU acceptance test",
)
def test_mjwarp_rollout_matches_native():
    import jax
    import ray
    from loco_mujoco.task_factories import DefaultDatasetConf, ImitationFactory

    seed, num_envs = 0, 4
    try:
        rank = int(os.environ.get("H1_WORKER_GPU_RANK", "0"))
        worker = launch_worker(seed, "mjwarp", num_envs, rank)
        assert jax.default_backend() == "gpu" and len(jax.devices("gpu")) == 1
        env, trajectory = ImitationFactory.make(
            "MjxUnitreeH1",
            default_dataset_conf=DefaultDatasetConf(["walk"]),
            use_mjwarp=True,
            naconmax=64 * num_envs,
            njmax=256,
        )
        reset = jax.jit(jax.vmap(env.mjx_reset, in_axes=(0, None)))
        advance = jax.jit(jax.vmap(env.mjx_step, in_axes=(0, 0, None)))
        state = reset(jax.random.split(jax.random.key(seed), num_envs), trajectory)
        rng = np.random.default_rng(seed)
        completed = 0
        remote = RemoteUnitreeH1(worker, num_envs, "mjwarp")
        np.testing.assert_array_equal(
            remote.get_observations()["policy"], state.observation
        )
        for _ in range(128):
            action = rng.uniform(-0.05, 0.05, (num_envs, remote.num_actions)).astype(
                np.float32
            )
            obs, reward, ended, extras = remote.step(torch.from_numpy(action))
            space = env.info.action_space
            state = advance(state, np.clip(action, space.low, space.high), trajectory)
            absorbing, done = np.asarray(state.absorbing), np.asarray(state.done)
            np.testing.assert_allclose(
                obs["policy"], state.observation, atol=1e-5, rtol=1e-5, equal_nan=False
            )
            np.testing.assert_allclose(
                reward, state.reward, atol=1e-6, rtol=1e-5, equal_nan=False
            )
            np.testing.assert_array_equal(ended, absorbing | done)
            np.testing.assert_array_equal(extras["time_outs"], done & ~absorbing)
            completed += int(ended.sum())
        assert completed > 0
    finally:
        ray.shutdown()
