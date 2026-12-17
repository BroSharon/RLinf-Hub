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

"""Run one recorded episode on a local RLinf worker."""

from pathlib import Path
from typing import Any

import numpy as np
from rlinf.scheduler import Worker

from .env import Episode, StepResult


class PushButtonWorker(Worker):
    def __init__(self, dataset: str) -> None:
        super().__init__()
        self.episode = Episode(Path(dataset))

    def initial_state(self) -> np.ndarray:
        return self.episode.state()

    def step(self, action: dict[str, Any]) -> StepResult:
        return self.episode.step(action)

    def close(self) -> None:
        self.episode.close()
