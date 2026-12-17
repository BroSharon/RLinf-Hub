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

"""Replay the official walkthrough one command at a time from the driver."""

import json
from pathlib import Path

import hydra
from omegaconf import DictConfig


@hydra.main(version_base="1.3", config_path="../configs", config_name="replay")
def main(cfg: DictConfig) -> None:
    """Run one reference trajectory and print the result of each command."""
    from rlinf.scheduler import Cluster, NodePlacementStrategy

    from .worker import ALFWorldWorker

    game = Path(cfg.game).expanduser().resolve()
    actions = json.loads(game.read_text(encoding="utf-8")).get("walkthrough")
    if not actions:
        raise ValueError(f"No reference walkthrough in {game}")
    group = ALFWorldWorker.create_group(str(game), cfg.max_steps).launch(
        cluster=Cluster(num_nodes=1),
        name="ALFWorld",
        placement_strategy=NodePlacementStrategy([0]),
    )
    try:
        obs = group.reset().wait()[0]
        print(obs["feedback"])
        for step, command in enumerate(actions, 1):
            obs, reward, terminated, truncated, info = group.step(command).wait()[0]
            print(
                json.dumps(
                    {
                        "step": step,
                        "command": command,
                        "feedback": obs["feedback"],
                        "reward": reward,
                        "terminated": terminated,
                        "truncated": truncated,
                        "won": info["won"],
                    }
                )
            )
            if terminated or truncated:
                break
        if not info["won"] and not truncated:
            raise RuntimeError(f"Reference walkthrough did not solve {game}")
    finally:
        try:
            group.close().wait()
        finally:
            group.shutdown()


if __name__ == "__main__":
    main()
