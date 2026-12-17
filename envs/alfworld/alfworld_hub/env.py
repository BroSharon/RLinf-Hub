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

"""Run one ALFWorld TextWorld game at a time."""

from pathlib import Path

Observation = dict[str, str | list[str]]
Transition = tuple[Observation, float, bool, bool, dict[str, bool]]


def _open_game(game: Path):
    import textworld
    from alfworld.agents.environment.alfred_tw_env import AlfredDemangler

    # Match ALFWorld's evaluation naming without registering a global Gym ID.
    return textworld.start(
        str(game),
        request_infos=textworld.EnvInfos(won=True, admissible_commands=True),
        wrappers=[AlfredDemangler],
    )


def _observation(state) -> Observation:
    return {
        "feedback": state.feedback,
        "admissible_commands": list(state.admissible_commands),
    }


class ALFWorldEpisode:
    """Keep the game fixed across resets and expose only player observations."""

    def __init__(self, game: str, max_steps: int) -> None:
        if type(max_steps) is not int or max_steps < 1:
            raise ValueError(
                f"Expected a positive integer max_steps, got {max_steps!r}"
            )
        self.game = Path(game)
        self.max_steps = max_steps
        self._env = None
        self._active = False

    def reset(self) -> Observation:
        """Start the selected game from its initial state."""
        self._active = False
        if self._env is None:
            self._env = _open_game(self.game)
        obs = _observation(self._env.reset())
        self._steps = 0
        self._active = True
        return obs

    def step(self, command: str) -> Transition:
        """Return observation, native score, termination, truncation and success."""
        if not self._active:
            raise RuntimeError("Call reset() before stepping a new episode")
        if not isinstance(command, str):
            raise TypeError(f"Expected one text command, got {type(command).__name__}")
        state, score, done = self._env.step(command)
        self._steps += 1
        truncated = not done and self._steps >= self.max_steps
        self._active = not (done or truncated)
        return (
            _observation(state),
            float(score),
            bool(done),
            truncated,
            {"won": bool(state.won)},
        )

    def close(self) -> None:
        """Release the simulator. A subsequent reset opens a fresh game."""
        self._active = False
        if self._env is not None:
            self._env.close()
            self._env = None
