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

"""Batched reset and chunk stepping for the standalone Newton environment."""

from typing import Any

import numpy as np

Observation = dict[str, np.ndarray]
Info = dict[str, Any]
Step = tuple[Observation, np.ndarray, np.ndarray, np.ndarray, Info]
Chunk = tuple[list[Observation], np.ndarray, np.ndarray, np.ndarray, list[Info]]


class NewtonEnv:
    """Run independent sphere worlds with an RLinf-style batched interface."""

    action_dim = 3

    def __init__(
        self,
        num_envs: int = 4,
        device: str = "cpu",
        max_episode_steps: int = 96,
        auto_reset: bool = True,
    ) -> None:
        for name, value in (
            ("num_envs", num_envs),
            ("max_episode_steps", max_episode_steps),
        ):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        if not isinstance(auto_reset, bool):
            raise TypeError(f"auto_reset must be a boolean, got {auto_reset!r}")

        from .world import SPAWN_HEIGHT, NewtonWorld

        self.num_envs = num_envs
        self.max_episode_steps = max_episode_steps
        self.auto_reset = auto_reset
        self._world = NewtonWorld(num_envs, device)
        self._target_height = SPAWN_HEIGHT
        self._elapsed_steps = np.zeros(num_envs, dtype=np.int64)

    def reset(
        self, env_idx: np.ndarray | list[int] | None = None
    ) -> tuple[Observation, Info]:
        """Reset all worlds or the listed indices and return the full observation."""
        indices = None if env_idx is None else np.asarray(env_idx)
        if indices is None:
            self._elapsed_steps.fill(0)
        else:
            if (
                indices.ndim != 1
                or (indices.size and indices.dtype.kind not in "iu")
                or np.any(indices < 0)
                or np.any(indices >= self.num_envs)
            ):
                raise ValueError(
                    f"env_idx must contain integer indices in [0, {self.num_envs})"
                )
            indices = np.unique(indices.astype(np.intp))
            self._elapsed_steps[indices] = 0
        self._world.reset(indices)
        return {"states": self._world.observe()}, {}

    def step(self, actions: np.ndarray) -> Step:
        """Advance each world once using a float action batch of shape [N, 3]."""
        actions = np.asarray(actions)
        if actions.shape != (self.num_envs, self.action_dim):
            raise ValueError(f"step expects shape ({self.num_envs}, {self.action_dim})")
        obs, rewards, terminated, truncated, infos = self.chunk_step(actions)
        return obs[0], rewards[:, 0], terminated[:, 0], truncated[:, 0], infos[0]

    def update_reset_state_ids(self) -> None:
        """Keep the fixed sphere spawn state across RLinf rollout epochs."""

    @property
    def truncated(self) -> np.ndarray:
        """Return a boolean mask of worlds currently paused at max_episode_steps."""
        return self._elapsed_steps >= self.max_episode_steps

    def chunk_step(self, actions: np.ndarray) -> Chunk:
        """Advance [N, K, 3] actions and return observations plus [N, K] outputs."""
        actions = np.asarray(actions, dtype=np.float32)
        if actions.ndim == 2:
            actions = actions[:, None, :]
        if (
            actions.ndim != 3
            or actions.shape[0] != self.num_envs
            or actions.shape[1] < 1
            or actions.shape[2] != self.action_dim
        ):
            raise ValueError(
                f"Expected actions [{self.num_envs}, K >= 1, {self.action_dim}], "
                f"got {actions.shape}"
            )
        if not np.isfinite(actions).all() or (np.abs(actions) > 1.0).any():
            raise ValueError("Actions must be finite and in [-1, 1]")

        num_steps = actions.shape[1]
        observations = []
        infos = []
        rewards = np.zeros((self.num_envs, num_steps), dtype=np.float32)
        terminated = np.zeros_like(rewards, dtype=bool)
        truncated = np.zeros_like(terminated)

        for index in range(num_steps):
            active = self._elapsed_steps < self.max_episode_steps
            self._world.step(actions[:, index], np.flatnonzero(~active))
            self._elapsed_steps += active
            states = self._world.observe()
            observations.append({"states": states})
            infos.append({})
            rewards[active, index] = -np.abs(states[active, 2] - self._target_height)
            truncated[:, index] = self._elapsed_steps >= self.max_episode_steps

        if self.auto_reset and truncated[:, -1].any():
            done = truncated[:, -1].copy()
            truncated[:, :-1] = False
            infos[-1] = {
                "final_observation": observations[-1],
                "_final_observation": done,
            }
            observations[-1], _ = self.reset(np.flatnonzero(done))

        return observations, rewards, terminated, truncated, infos
