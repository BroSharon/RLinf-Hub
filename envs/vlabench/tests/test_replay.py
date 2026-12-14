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

"""Compare public VLABench steps against the Hub replay adapter."""

import json
import os
import random
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from omegaconf import OmegaConf
from vlabench_hub.env import FlowerEpisode

ROOT = Path(__file__).resolve().parents[1]


def test_default_replay_inputs():
    cfg = OmegaConf.load(ROOT / "configs/flower.yaml")
    assert cfg.track == "track_3_common_sense" and cfg.episode == 0
    controls = np.loadtxt(ROOT / "vlabench_hub/flower.csv", delimiter=",")
    assert controls.shape == (181, 9)
    assert np.isfinite(controls).all()
    assert 0 < cfg.chunk_size < len(controls) <= cfg.max_steps


def test_episode_lifecycle():
    episode = FlowerEpisode(OmegaConf.load(ROOT / "configs/flower.yaml"))
    action = np.zeros((1, 9))
    with pytest.raises(RuntimeError, match="Reset"):
        episode.step_chunk(action)
    simulator = Mock()
    episode.env = simulator
    episode.done = True
    with pytest.raises(RuntimeError, match="Reset"):
        episode.step_chunk(action)
    episode.close()
    episode.close()
    simulator.close.assert_called_once_with()
    with pytest.raises(RuntimeError, match="Reset"):
        episode.step_chunk(action)


@pytest.mark.parametrize(
    "actions",
    [
        np.zeros(9),
        np.zeros((2, 8)),
        np.empty((0, 9)),
        np.full((1, 9), np.nan),
        np.full((1, 9), np.inf),
    ],
)
def test_invalid_chunk_never_steps_simulator(actions):
    episode = FlowerEpisode(OmegaConf.load(ROOT / "configs/flower.yaml"))
    episode.env = Mock()
    episode.done = False
    with pytest.raises(ValueError):
        episode.step_chunk(actions)
    episode.env.step.assert_not_called()


def native_trace(cfg, actions):
    import VLABench
    import VLABench.tasks
    from VLABench.envs import load_env
    from VLABench.robots import Franka  # noqa: F401

    track = (
        Path(VLABench.__file__).parent
        / "configs/evaluation/tracks"
        / f"{cfg.track}.json"
    )
    episode = json.loads(track.read_text(encoding="utf-8"))["insert_flower"][
        cfg.episode
    ]
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    env = load_env("insert_flower", episode_config=episode, run_mode="eval")
    frames, signals = [], []
    try:
        instruction = env.task.get_instruction()
        for i, a in enumerate(actions, 1):
            ts = env.step(a)
            success = bool(env.task.conditions.is_met(env.physics))
            cutoff = not success and (ts.last() or i == cfg.max_steps)
            signals.append(
                (ts.reward, env.task.get_task_progress(env.physics), success, cutoff)
            )
            if i % cfg.chunk_size == 0 or cutoff or success or i == len(actions):
                frames.append(
                    (
                        env.render(
                            camera_id=cfg.camera, height=cfg.size, width=cfg.size
                        ),
                        env.robot.get_qpos(env.physics).copy(),
                    )
                )
            if cutoff or success:
                break
        return instruction, frames, signals
    finally:
        env.close()


@pytest.mark.skipif(
    os.getenv("VLABENCH_TEST_NATIVE") != "1"
    and os.getenv("VLABENCH_TEST_WORKER") != "1",
    reason="Set VLABENCH_TEST_NATIVE=1 or VLABENCH_TEST_WORKER=1 for live replay.",
)
@pytest.mark.parametrize(("index", "limit"), [(1, 2), (0, 400)])
def test_native_replay(index, limit):
    cfg = OmegaConf.load(ROOT / "configs/flower.yaml")
    cfg.episode = index
    cfg.max_steps = limit
    actions = np.loadtxt(ROOT / "vlabench_hub/flower.csv", delimiter=",")
    instruction, frames, expected = native_trace(cfg, actions)
    distributed = os.getenv("VLABENCH_TEST_WORKER") == "1"
    if distributed:
        from rlinf.scheduler import Cluster, NodePlacementStrategy
        from vlabench_hub.worker import VLABenchWorker

        engine = VLABenchWorker.create_group(cfg).launch(
            cluster=Cluster(num_nodes=1),
            name=f"FlowerReplay{limit}",
            placement_strategy=NodePlacementStrategy([0]),
        )
    else:
        engine = FlowerEpisode(cfg)

    def call(method, *args):
        result = getattr(engine, method)(*args)
        return result.wait()[0] if distributed else result

    try:
        assert call("reset")["task_description"] == instruction
        actual = []
        for frame, start in zip(
            frames, range(0, len(actions), cfg.chunk_size), strict=False
        ):
            obs, trace = call("step_chunk", actions[start : start + cfg.chunk_size])
            np.testing.assert_array_equal(obs["main_images"], frame[0])
            np.testing.assert_allclose(obs["states"], frame[1], atol=1e-8, rtol=0)
            actual.extend(
                (v["reward"], v["progress"], v["terminated"], v["truncated"])
                for v in trace
            )
        assert actual == expected
        if index == 0:
            assert {v[1] for v in actual} == {0.0, 0.5, 1.0}
            assert actual[-1][2:] == (True, False)
        if limit == 2:
            assert len(actual) == 2 and actual[-1][2:] == (False, True)
        if limit == 2 and not distributed:
            with pytest.raises(RuntimeError, match="Reset"):
                call("step_chunk", actions[:1])
    finally:
        call("close")
