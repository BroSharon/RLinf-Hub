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

"""Native HumanoidMimicGen replay adapter."""

import logging
from pathlib import Path
from typing import Any

import numpy as np

StepResult = tuple[np.ndarray, float, bool, bool, bool]

PLAYBACK_FIELDS = [
    "wbc_version",
    "wbc_model_path",
    "wbc_policy_class",
    "control_frequency",
    "enable_waist",
    "robot",
    "task_name",
    "data_collection_frequency",
]


class Episode:
    """Replay the first recorded G1 push-button episode without rendering."""

    def __init__(self, dataset: Path) -> None:
        from humanoidmimicgen.dataset_playback import (
            ActionEnv,
            PlaybackConfig,
            get_task_success,
            load_playback_dataset,
        )
        from humanoidmimicgen.wbc_runtime import get_env

        self.get_task_success = get_task_success
        seeds, frames, metadata = load_playback_dataset(
            dataset, 1, action_source="recorded"
        )
        config = PlaybackConfig.from_dict(metadata, allowed_keys=PLAYBACK_FIELDS)
        if config.robot != "G1" or config.task_name != "LMPushButton":
            raise ValueError(
                f"Expected G1 LMPushButton, got {config.robot} {config.task_name}"
            )
        prefix = "data/demo_1/"
        self.states = frames.get(prefix + "states", [])
        self.actions = frames.get(prefix + "wbc_goal", [])
        for name, values, minimum in (
            ("seeds", seeds, 1),
            ("states", self.states, 2),
            ("actions", self.actions, 1),
        ):
            try:
                count = len(values)
            except TypeError as error:
                raise ValueError(
                    f"Expected a sequence of {name}, got {type(values).__name__}"
                ) from error
            if count < minimum:
                raise ValueError(f"Expected at least {minimum} {name}, got {count}")
        if not np.isfinite(self.states[0]).all():
            raise ValueError("Non-finite recorded initial state")
        reset = {"states": self.states[0]}
        if prefix + "model_file" in frames:
            reset["model_file"] = frames[prefix + "model_file"]
        base = get_env(config, onscreen=False, offscreen=False)
        self.env = base
        try:
            self.env = ActionEnv(
                base, None, default_base_height=config.controller_initial_base_height
            )
            self.env.reset(seed=seeds[0])
            self.env.reset_to(reset)
        except Exception:
            try:
                self.close()
            except Exception:
                logging.getLogger(__name__).exception(
                    "Failed to close the episode after initialization failed"
                )
            raise

    def state(self) -> np.ndarray:
        """Return the flat MuJoCo state."""
        if self.env is None:
            raise RuntimeError("Episode is closed")
        return self.env.base_env.sim.get_state().flatten()

    def step(self, action: dict[str, Any]) -> StepResult:
        """Apply one recorded action and return state, reward and flags."""
        if self.env is None:
            raise RuntimeError("Episode is closed")
        _, reward, terminated, truncated, _ = self.env.step_recorded(action)
        return (
            self.state(),
            float(reward),
            bool(terminated),
            bool(truncated),
            self.get_task_success(self.env),
        )

    def close(self) -> None:
        """Release the simulator once."""
        if self.env is not None:
            env, self.env = self.env, None
            env.close()
