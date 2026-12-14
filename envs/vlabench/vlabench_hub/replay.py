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

"""Replay a control sequence through a single RLinf worker."""

import json
from pathlib import Path

import hydra
import numpy as np
from omegaconf import DictConfig
from rlinf.scheduler import Cluster, NodePlacementStrategy

from .worker import VLABenchWorker


@hydra.main(version_base="1.3", config_path="../configs", config_name="flower")
def main(cfg: DictConfig):
    path = Path(cfg.actions) if cfg.actions else Path(__file__).with_name("flower.csv")
    actions = np.loadtxt(path, delimiter=",", ndmin=2)
    if cfg.chunk_size < 1 or cfg.max_steps < 1:
        raise ValueError("chunk_size and max_steps must be positive.")
    group = VLABenchWorker.create_group(cfg).launch(
        cluster=Cluster(num_nodes=1),
        name="VLABench",
        placement_strategy=NodePlacementStrategy([0]),
    )
    try:
        obs = group.reset().wait()[0]
        print(obs["task_description"])
        steps = 0
        for start in range(0, len(actions), cfg.chunk_size):
            _, trace = group.step_chunk(actions[start : start + cfg.chunk_size]).wait()[
                0
            ]
            steps += len(trace)
            last = trace[-1]
            print(json.dumps({"step": steps, **last}))
            if last["terminated"] or last["truncated"]:
                break
    finally:
        group.close().wait()


if __name__ == "__main__":
    main()
