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

"""Train the native SO101PickCube policy with the simulator in an RLinf worker."""

from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import hydra
import ray
import torch
from omegaconf import DictConfig
from rlinf.scheduler import (
    Cluster,
    NodePlacementStrategy,
    PackedPlacementStrategy,
    Worker,
)
from rsl_rl.env import VecEnv
from torch.utils._pytree import tree_map_only


def build_environment(num_envs: int, seed: int, device: str = "cpu"):
    """Build the vectorized task using Playground 1.1's native recipe."""
    from mujoco_playground._src import xpu
    from mujoco_playground._src.rl import env_registry, rng
    from mujoco_playground.rl.rsl_rl.vecenv_wrapper import RslRlVecEnvWrapper

    if device != "cpu":
        xpu.configure_torch_backends()
    rng.seed(seed)
    entry = env_registry.get("SO101PickCube")
    cfg = deepcopy(entry.runner_cfg)
    cfg.seed = seed
    cfg.nworld = num_envs
    cfg.torch_compile_mode = None
    env = entry.env_builder(nworld=num_envs, device=device)
    return RslRlVecEnvWrapper(
        env, clip_actions=cfg.clip_actions, cfg=cfg.vecenv_wrapper_cfg
    ), cfg


class PlaygroundEnvWorker(Worker):
    """Own the native simulator and its episode state in a Ray process."""

    def __init__(self, num_envs: int, seed: int, expected_gpu_uuid: str | None = None):
        super().__init__()
        device = "cpu"
        if expected_gpu_uuid is not None:
            platform = self.torch_platform
            if platform is None or platform.device_count() != 1:
                raise RuntimeError("The SO101 GPU worker requires one assigned GPU.")
            index = platform.current_device()
            actual_uuid = str(platform.get_device_properties(index).uuid)
            if actual_uuid != expected_gpu_uuid:
                raise RuntimeError(
                    f"Worker GPU {actual_uuid} differs from learner GPU "
                    f"{expected_gpu_uuid}. Check worker_gpu_rank and CUDA_VISIBLE_DEVICES."
                )
            device = str(torch.device("cuda", index))
        self.env, self.runner_cfg = build_environment(num_envs, seed, device)

    def describe(self) -> tuple:
        """Return action width, episode length, and PPO settings."""
        return self.env.num_actions, self.env.max_episode_length, self.runner_cfg

    def get_observations(self):
        """Return the observation from the current simulator state."""
        return self.env.get_observations().cpu()

    def step(self, actions):
        """Advance all worlds and return native rewards and reset flags."""
        observations, rewards, dones, extras = self.env.step(
            actions.to(self.env.device)
        )
        return (
            observations.cpu(),
            rewards.cpu(),
            dones.cpu(),
            tree_map_only(torch.Tensor, torch.Tensor.cpu, extras),
        )

    def get_episode_length_buf(self) -> torch.Tensor:
        """Return the episode lengths for PPO's initial randomization."""
        return self.env.episode_length_buf.cpu()

    def set_episode_length_buf(self, value: torch.Tensor) -> None:
        """Set the episode lengths in the simulator process."""
        self.env.episode_length_buf = value.to(self.env.device)

    def get_global_step(self) -> int:
        """Return the simulator step stored in native checkpoints."""
        return self.env.global_step

    def set_global_step(self, value: int) -> None:
        """Restore the simulator step from a native checkpoint."""
        self.env.global_step = value

    def close(self) -> None:
        """Release the simulator once."""
        if self.env is not None:
            self.env.close()
            self.env = None


class RemoteVecEnv(VecEnv):
    """Expose the RLinf worker to RSL-RL over CPU tensors."""

    def __init__(self, worker, num_envs: int, learner_device: str = "cpu"):
        self.worker = worker
        self.num_envs = num_envs
        self.device = "cpu"
        self.learner_device = learner_device
        [(self.num_actions, self.max_episode_length, self.runner_cfg)] = (
            worker.describe().wait()
        )
        self.cfg = self.runner_cfg.vecenv_wrapper_cfg

    @property
    def episode_length_buf(self) -> torch.Tensor:
        [value] = self.worker.get_episode_length_buf().wait()
        return value.to(self.learner_device)

    @episode_length_buf.setter
    def episode_length_buf(self, value: torch.Tensor) -> None:
        self.worker.set_episode_length_buf(value.cpu()).wait()

    @property
    def global_step(self) -> int:
        [value] = self.worker.get_global_step().wait()
        return value

    @global_step.setter
    def global_step(self, value: int) -> None:
        self.worker.set_global_step(value).wait()

    def get_observations(self):
        """Get the worker's current observations."""
        [observations] = self.worker.get_observations().wait()
        return observations

    def step(self, actions):
        """Run a vectorized simulator step in the RLinf worker."""
        [transition] = self.worker.step(actions.cpu()).wait()
        return transition


def launch_worker(num_envs: int, seed: int, device: str, gpu_rank: int):
    """Launch a CPU worker or a GPU worker colocated with the learner."""
    from mujoco_playground._src import xpu

    gpu_uuid = None
    if device == "cpu":
        placement = NodePlacementStrategy([0])
    else:
        platform = torch.get_device_module(device)
        if platform.device_count() != 1:
            raise RuntimeError("Expose exactly one GPU to the SO101 learner.")
        gpu_uuid = str(platform.get_device_properties(device).uuid)
        placement = PackedPlacementStrategy(gpu_rank, gpu_rank)
        xpu.configure_torch_backends()

    return PlaygroundEnvWorker.create_group(num_envs, seed, gpu_uuid).launch(
        Cluster(num_nodes=1), name="so101_pickcube_env", placement_strategy=placement
    )


@hydra.main(version_base="1.3", config_path="../configs", config_name="so101_pickcube")
def main(cfg: DictConfig) -> None:
    """Run the native PPO recipe with the simulator in an RLinf worker."""
    from mujoco_playground._src import xpu
    from mujoco_playground._src.rl import rng
    from mujoco_playground.rl.rsl_rl.train import OnPolicyRunnerTB

    if cfg.device not in ("cpu", "cuda"):
        raise ValueError(f"Expected device=cpu or device=cuda, got {cfg.device!r}.")
    device = xpu.resolve_device(cfg.device)
    rng.seed(cfg.seed)
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    worker = None
    try:
        worker = launch_worker(cfg.num_envs, cfg.seed, device, cfg.worker_gpu_rank)
        env = RemoteVecEnv(worker, cfg.num_envs, device)
        runner = OnPolicyRunnerTB(
            env,
            asdict(env.runner_cfg),
            log_dir=str(output_dir),
            device=device,
            use_bfloat16=False,
        )
        if cfg.resume_path is not None:
            runner.load(cfg.resume_path, map_location=device)
        runner.learn(
            num_learning_iterations=cfg.iterations,
            init_at_random_ep_len=cfg.device == "cuda",
        )
    finally:
        try:
            if worker is not None:
                worker.close().wait()
        finally:
            ray.shutdown()


if __name__ == "__main__":
    main()
