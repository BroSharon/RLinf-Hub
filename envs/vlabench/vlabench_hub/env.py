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

"""Replay Franka actuator commands in a public VLABench evaluation episode."""

import json
import random
from pathlib import Path

import numpy as np


class FlowerEpisode:
    def __init__(self, cfg):
        self.cfg = cfg
        self.env = None

    def reset(self):
        import VLABench
        import VLABench.tasks
        from VLABench.envs import load_env
        from VLABench.robots import Franka  # noqa: F401

        root = Path(VLABench.__file__).parent
        track = root / "configs" / "evaluation" / "tracks" / f"{self.cfg.track}.json"
        episode = json.loads(track.read_text(encoding="utf-8"))["insert_flower"][
            self.cfg.episode
        ]
        self.close()
        random.seed(self.cfg.seed)
        np.random.seed(self.cfg.seed)
        self.env = load_env("insert_flower", episode_config=episode, run_mode="eval")
        self.instruction = self.env.task.get_instruction()
        self.steps = 0
        self.done = False
        return self.observe()

    def observe(self):
        env = self.env
        return {
            "main_images": env.render(
                camera_id=self.cfg.camera, height=self.cfg.size, width=self.cfg.size
            ),
            "states": np.array(env.robot.get_qpos(env.physics), copy=True),
            "task_description": self.instruction,
        }

    def step_chunk(self, actions):
        if self.env is None or self.done:
            raise RuntimeError("Reset the episode before stepping.")
        actions = np.asarray(actions, dtype=np.float64)
        if actions.ndim != 2 or actions.shape[1] != 9 or len(actions) == 0:
            raise ValueError("Expected a nonempty [time, 9] array of Franka controls.")
        if not np.isfinite(actions).all():
            raise ValueError("Expected finite Franka controls.")
        spec = self.env.action_spec()
        for action in actions:
            spec.validate(action)

        transitions = []
        env = self.env
        for action in actions:
            ts = env.step(action)
            self.steps += 1
            success = bool(env.task.should_terminate_episode(env.physics))
            truncated = not success and (ts.last() or self.steps >= self.cfg.max_steps)
            transitions.append(
                {
                    "reward": float(ts.reward),
                    "progress": float(env.task.get_task_progress(env.physics)),
                    "terminated": success,
                    "truncated": bool(truncated),
                }
            )
            self.done = success or truncated
            if self.done:
                break
        return self.observe(), transitions

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env = None
