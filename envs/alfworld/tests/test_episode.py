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

"""Check episode boundaries without a cluster or downloaded games."""

import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from alfworld_hub import env
from omegaconf import OmegaConf

CONFIG = Path(__file__).parents[1] / "configs" / "replay.yaml"


def test_default_game(monkeypatch, tmp_path):
    monkeypatch.setenv("ALFWORLD_DATA", str(tmp_path))
    cfg = OmegaConf.load(CONFIG)
    game = Path(cfg.game)
    assert game.is_relative_to(tmp_path / "json_2.1.1" / "valid_seen")
    assert game.name == "game.tw-pddl"
    assert cfg.max_steps == 50


@pytest.fixture
def simulator(monkeypatch):
    game = Mock()
    initial = SimpleNamespace(
        feedback="Find the mug.", admissible_commands=["look"], walkthrough=["take mug"]
    )
    game.reset.return_value = initial
    game.step.return_value = (
        SimpleNamespace(feedback="A mug.", admissible_commands=["take mug"], won=False),
        0,
        False,
    )
    monkeypatch.setattr(env, "_open_game", lambda path: game)
    return game


def test_timeout_requires_reset_and_preserves_final_observation(simulator):
    episode = env.ALFWorldEpisode("game.tw-pddl", max_steps=1)
    with pytest.raises(RuntimeError, match="reset"):
        episode.step("look")
    initial = episode.reset()
    assert initial == {"feedback": "Find the mug.", "admissible_commands": ["look"]}
    obs, score, terminated, truncated, info = episode.step("look")
    assert obs == {"feedback": "A mug.", "admissible_commands": ["take mug"]}
    assert (score, terminated, truncated, info) == (0, False, True, {"won": False})
    with pytest.raises(RuntimeError, match="reset"):
        episode.step("take mug")
    simulator.step.assert_called_once_with("look")
    assert episode.reset() == initial
    episode.close()
    episode.close()
    simulator.close.assert_called_once()
    with pytest.raises(RuntimeError, match="reset"):
        episode.step("look")


def test_win_on_last_step_is_not_a_timeout(simulator):
    episode = env.ALFWorldEpisode("game.tw-pddl", max_steps=2)
    episode.reset()
    assert episode.step("look")[1:] == (0, False, False, {"won": False})
    simulator.step.return_value = (
        SimpleNamespace(feedback="Done.", admissible_commands=[], won=True),
        1,
        True,
    )
    assert episode.step("take mug")[1:] == (1, True, False, {"won": True})
    with pytest.raises(RuntimeError, match="reset"):
        episode.step("look")


def test_invalid_limit_and_command(simulator):
    with pytest.raises(ValueError, match="max_steps"):
        env.ALFWorldEpisode("game.tw-pddl", max_steps=0)
    episode = env.ALFWorldEpisode("game.tw-pddl", max_steps=2)
    episode.reset()
    with pytest.raises(TypeError, match="command"):
        episode.step(["look"])
    simulator.step.assert_not_called()


@pytest.mark.skipif(os.getenv("ALFWORLD_LIVE") != "1", reason="requires ALFWorld games")
def test_live_reset_and_replay():
    game = Path(OmegaConf.load(CONFIG).game)
    actions = json.loads(game.read_text(encoding="utf-8"))["walkthrough"]
    episode = env.ALFWorldEpisode(str(game), max_steps=len(actions))
    try:
        initial = episode.reset()
        for _ in actions:
            result = episode.step("look")
        assert result[1:] == (0, False, True, {"won": False})
        obs = episode.reset()
        assert obs == initial
        for command in actions:
            assert command in obs["admissible_commands"]
            obs, score, terminated, truncated, info = episode.step(command)
        assert (score, terminated, truncated, info) == (1, True, False, {"won": True})
    finally:
        episode.close()
