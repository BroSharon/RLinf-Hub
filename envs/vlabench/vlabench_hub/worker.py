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

"""Keep the native MuJoCo environment on one RLinf worker rank."""

from rlinf.scheduler import Worker

from .env import FlowerEpisode


class VLABenchWorker(Worker):
    def __init__(self, cfg):
        super().__init__()
        self.episode = FlowerEpisode(cfg)

    def reset(self):
        return self.episode.reset()

    def step_chunk(self, actions):
        return self.episode.step_chunk(actions)

    def close(self):
        self.episode.close()
