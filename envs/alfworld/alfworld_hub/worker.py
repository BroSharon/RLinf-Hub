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

"""Serve multi-turn text interactions on one RLinf rank."""

from rlinf.scheduler import Worker

from .env import ALFWorldEpisode, Observation, Transition


class ALFWorldWorker(Worker):
    """Own one ALFWorld episode and its simulator on the worker."""

    def __init__(self, game: str, max_steps: int) -> None:
        super().__init__()
        self.episode = ALFWorldEpisode(game, max_steps)

    def reset(self) -> Observation:
        """Return the initial feedback and legal commands."""
        return self.episode.reset()

    def step(self, command: str) -> Transition:
        """Apply a text command without automatically resetting on completion."""
        return self.episode.step(command)

    def close(self) -> None:
        """Close the worker's game."""
        self.episode.close()
