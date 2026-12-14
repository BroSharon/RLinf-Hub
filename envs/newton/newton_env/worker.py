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

"""Expose Newton to RLinf's embodied environment worker."""

from typing import Any

import numpy as np
import torch
from rlinf.data.schema.embodied_types import EnvOutput, EnvTransition
from rlinf.envs.layout import EnvAssignment
from rlinf.workers.env.env_worker import EnvWorker

from .env import NewtonEnv


def _to_torch_obs(obs: dict[str, Any]) -> dict[str, torch.Tensor]:
    return {"states": torch.as_tensor(obs["states"], dtype=torch.float32)}


class _TorchNewtonEnv(NewtonEnv):
    """Wrap NewtonEnv reset observations as torch tensors for RLinf policies."""

    def reset(
        self, env_idx: np.ndarray | list[int] | None = None
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        obs, info = super().reset(env_idx)
        return _to_torch_obs(obs), info


class NewtonEnvWorker(EnvWorker):
    """Run Newton through the stock EnvWorker training and evaluation loops."""

    def _setup_env_and_wrappers(
        self,
        assignment: EnvAssignment,
        num_envs_per_stage: int,
        insert_delay: bool,
    ) -> list[NewtonEnv]:
        cfg = assignment.cfg
        if cfg.env_type != "newton" or cfg.video_cfg.save_video:
            raise ValueError(
                "Newton workers require env_type=newton and video disabled"
            )
        data_collection = cfg.get("data_collection") or {}
        if cfg.get("enable_offload") or data_collection.get("enabled"):
            raise ValueError(
                "Newton workers require offload and data collection disabled"
            )
        if insert_delay and (cfg.auto_reset or self.cfg.env.get("delay_sampler")):
            raise ValueError(
                "Newton training requires manual reset and no delay sampler"
            )
        if not insert_delay and not cfg.auto_reset:
            raise ValueError("Newton evaluation requires auto_reset=true")
        return [
            _TorchNewtonEnv(
                num_envs=num_envs_per_stage,
                device=cfg.device,
                max_episode_steps=cfg.max_episode_steps,
                auto_reset=cfg.auto_reset,
            )
            for _ in range(self.stage_num)
        ]

    @staticmethod
    def _prepare_policy_actions(raw_actions: torch.Tensor | np.ndarray) -> np.ndarray:
        if isinstance(raw_actions, torch.Tensor):
            actions = raw_actions.detach().to(device="cpu", dtype=torch.float32).numpy()
        else:
            actions = np.asarray(raw_actions, dtype=np.float32)
        if not np.isfinite(actions).all():
            raise ValueError("Policy actions must be finite")
        return np.clip(actions, -1.0, 1.0)

    def env_evaluate_step(
        self, raw_chunk_actions: torch.Tensor | np.ndarray, stage_id: int
    ) -> tuple[EnvOutput, dict[str, torch.Tensor]]:
        """Step Newton's XYZ actions and translate its output to RLinf."""
        actions = self._prepare_policy_actions(raw_chunk_actions)
        return self._step_newton(self.eval_env_list[stage_id], actions)

    def env_interact_step(
        self, chunk_actions: torch.Tensor, stage_id: int
    ) -> tuple[EnvOutput, dict[str, torch.Tensor], dict[str, Any]]:
        """Advance the Newton training environment and publish its transition."""
        actions = self._prepare_policy_actions(chunk_actions)
        output, metrics = self._step_newton(self.env_list[stage_id], actions)
        return output, metrics, {}

    @staticmethod
    def _step_newton(
        env: NewtonEnv, raw_chunk_actions: np.ndarray
    ) -> tuple[EnvOutput, dict[str, torch.Tensor]]:
        was_truncated = torch.from_numpy(env.truncated) if not env.auto_reset else None
        obs, rewards, terminations, truncations, infos = env.chunk_step(
            raw_chunk_actions
        )
        truncated = torch.from_numpy(truncations)
        terminated = torch.from_numpy(terminations)
        dones = terminated | truncated
        final_obs = infos[-1].get("final_observation")
        output = EnvOutput(
            obs=_to_torch_obs(obs[-1]),
            final_obs=_to_torch_obs(final_obs) if final_obs is not None else None,
            env_infos=infos[-1],
            transition=EnvTransition(
                rewards=torch.from_numpy(rewards),
                dones=dones,
                terminations=terminated,
                truncations=truncated,
            ),
        )
        newly_truncated = truncated.any(dim=1)
        if was_truncated is not None:
            newly_truncated = newly_truncated & ~was_truncated
        num_truncated = int(newly_truncated.sum())
        metrics = (
            {"episode_length": torch.full((num_truncated,), env.max_episode_steps)}
            if num_truncated
            else {}
        )
        return output, metrics
