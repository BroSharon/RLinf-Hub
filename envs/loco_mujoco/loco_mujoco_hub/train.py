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

"""Train an RSL-RL policy with the official UnitreeH1 task in an RLinf worker."""

from pathlib import Path

import hydra
import numpy as np
import ray
import torch
from omegaconf import DictConfig, OmegaConf
from rlinf.scheduler import (
    Cluster,
    NodePlacementStrategy,
    PackedPlacementStrategy,
    Worker,
)
from rsl_rl.env import VecEnv
from rsl_rl.runners import OnPolicyRunner
from tensordict import TensorDict


class UnitreeH1Worker(Worker):
    def __init__(self, seed: int, backend: str = "cpu", num_envs: int = 1):
        if backend not in {"cpu", "mjwarp"}:
            raise ValueError(f"Expected backend 'cpu' or 'mjwarp', got {backend!r}.")
        super().__init__()
        import jax
        from loco_mujoco.task_factories import DefaultDatasetConf, ImitationFactory

        self.backend = backend
        self.key = jax.random.key(seed)
        walk = DefaultDatasetConf(["walk"])
        if backend == "cpu":
            # The upstream CPU trajectory handler samples with NumPy's global RNG.
            np.random.seed(seed)
            self.env, _ = ImitationFactory.make(
                "UnitreeH1", default_dataset_conf=walk, n_substeps=20
            )
        else:
            if len(jax.devices("gpu")) != 1 or jax.default_backend() != "gpu":
                raise RuntimeError("The MjWarp worker requires one visible JAX GPU.")
            self.env, self.trajectory = ImitationFactory.make(
                "MjxUnitreeH1",
                default_dataset_conf=walk,
                use_mjwarp=True,
                naconmax=64 * num_envs,
                njmax=256,
            )
            reset = jax.jit(jax.vmap(self.env.mjx_reset, in_axes=(0, None)))
            self.advance = jax.jit(jax.vmap(self.env.mjx_step, in_axes=(0, 0, None)))
            self.state = reset(jax.random.split(self.key, num_envs), self.trajectory)

    def describe(self):
        space = self.env.info.action_space
        return space.low, space.high, self.env.info.horizon

    def initial_observation(self):
        if self.backend == "mjwarp":
            return np.asarray(self.state.observation)
        return self.env.reset(self.key)

    def step(self, action):
        if self.backend == "mjwarp":
            self.state = self.advance(self.state, action, self.trajectory)
            obs, reward, absorbing, done = map(
                np.asarray,
                (
                    self.state.observation,
                    self.state.reward,
                    self.state.absorbing,
                    self.state.done,
                ),
            )
            return obs, reward, (absorbing, done), None
        obs, reward, absorbing, done, _ = self.env.step(action)
        observation = np.asarray(obs).copy()
        reset = None
        if absorbing or done:
            from jax import random

            self.key, key = random.split(self.key)
            reset = self.env.reset(key)
        return observation, float(reward), [bool(absorbing), bool(done)], reset


class RemoteUnitreeH1(VecEnv):
    device = "cpu"

    def __init__(self, worker, num_envs: int = 1, backend: str = "cpu"):
        self.worker = worker
        self.num_envs = num_envs
        self.backend = backend
        [(low, high, self.max_episode_length)] = worker.describe().wait()
        self.low, self.high = torch.tensor(low), torch.tensor(high)
        self.num_actions = self.low.numel()
        self.episode_length_buf = torch.zeros(num_envs, dtype=torch.long)
        self.cfg = {"task": "UnitreeH1 walk", "backend": backend}
        [self.obs] = worker.initial_observation().wait()

    def get_observations(self):
        policy = torch.tensor(self.obs, dtype=torch.float32).reshape(self.num_envs, -1)
        return TensorDict({"policy": policy}, batch_size=[self.num_envs])

    def step(self, actions):
        action = actions.cpu().clamp(min=self.low, max=self.high).numpy()
        if self.backend == "cpu":
            action = action[0]
        [(obs, reward, (absorbing, done), reset)] = self.worker.step(action).wait()
        self.obs = obs if reset is None else reset
        self.episode_length_buf += 1
        absorbing = torch.tensor(absorbing, dtype=torch.bool).reshape(self.num_envs)
        done = torch.tensor(done, dtype=torch.bool).reshape(self.num_envs)
        ended = absorbing | done
        self.episode_length_buf.masked_fill_(ended, 0)
        return (
            self.get_observations(),
            torch.tensor(reward, dtype=torch.float32).reshape(self.num_envs),
            ended,
            {"time_outs": done & ~absorbing},
        )


def launch_worker(seed: int, backend: str, num_envs: int, gpu_rank: int):
    if backend == "cpu" and num_envs == 1:
        placement = NodePlacementStrategy([0])
    elif backend == "mjwarp" and num_envs > 0:
        placement = PackedPlacementStrategy(gpu_rank, gpu_rank)
    else:
        raise ValueError(
            "Use backend=cpu with num_envs=1 or backend=mjwarp with num_envs>0."
        )
    return UnitreeH1Worker.create_group(seed, backend, num_envs).launch(
        Cluster(num_nodes=1), name="unitreeh1_ppo", placement_strategy=placement
    )


@hydra.main(version_base="1.3", config_path="../configs", config_name="unitreeh1_walk")
def main(cfg: DictConfig) -> None:
    torch.manual_seed(cfg.seed)
    output = Path(cfg.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    try:
        worker = launch_worker(cfg.seed, cfg.backend, cfg.num_envs, cfg.worker_gpu_rank)
        runner = OnPolicyRunner(
            RemoteUnitreeH1(worker, cfg.num_envs, cfg.backend),
            OmegaConf.to_container(cfg.ppo, resolve=True),
            log_dir=str(output),
            device="cpu",
        )
        runner.learn(num_learning_iterations=cfg.iterations)
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
