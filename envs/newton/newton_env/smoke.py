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

"""Run a batched reset, action, collision and auto-reset round trip."""

import hydra
import numpy as np
from omegaconf import DictConfig

from .env import NewtonEnv


@hydra.main(version_base="1.3", config_path="../configs", config_name="smoke")
def main(cfg: DictConfig) -> None:
    """Launch the sphere rollout with configurable devices and batch sizes."""
    if type(cfg.chunk_steps) is not int or cfg.chunk_steps < 1:
        raise ValueError("chunk_steps must be a positive integer")
    env = NewtonEnv(**cfg.env)
    if not env.auto_reset:
        raise ValueError("The round trip requires env.auto_reset=true")
    initial, _ = env.reset()
    actions = np.zeros(
        (env.num_envs, cfg.chunk_steps, env.action_dim), dtype=np.float32
    )
    actions[0, :, 0] = 1.0
    for _ in range((env.max_episode_steps + cfg.chunk_steps - 1) // cfg.chunk_steps):
        observations, rewards, terminated, truncated, infos = env.chunk_step(actions)
        if not np.isfinite(rewards).all() or terminated.any():
            raise RuntimeError("Unexpected reward or termination in sphere rollout")
    final = infos[-1]["final_observation"]["states"]
    if (
        not np.isfinite(final).all()
        or not truncated[:, -1].all()
        or not np.array_equal(observations[-1]["states"], initial["states"])
        or final[0, 0] <= initial["states"][0, 0]
        or not np.allclose(final[1:, :2], 0.0, rtol=0, atol=1e-6)
    ):
        raise RuntimeError("Sphere rollout and auto-reset invariants failed")
    print(f"Newton round trip passed on {cfg.env.device} with {env.num_envs} worlds")


if __name__ == "__main__":
    main()
