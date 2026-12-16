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

import json
from unittest.mock import Mock

import numpy as np
import pytest
from humanoid_mimicgen_hub import replay


@pytest.fixture
def pair(monkeypatch):
    native = Mock()
    native.states = np.array([[0.0], [1.5]])
    native.actions = [{"goal": 1}]
    native.state.return_value = np.array([0.0])
    native.step.return_value = (np.array([1.0]), 1.0, False, False, True)
    worker = Mock()
    worker.initial_state.return_value.wait.return_value = [native.state.return_value]
    worker.step.return_value.wait.return_value = [native.step.return_value]
    group = Mock()
    group.create_group.return_value.launch.return_value = worker
    monkeypatch.setattr(replay, "Episode", Mock(return_value=native))
    monkeypatch.setattr(replay, "PushButtonWorker", group)
    monkeypatch.setattr(replay, "Cluster", Mock())
    monkeypatch.setattr(replay, "NodePlacementStrategy", Mock())
    monkeypatch.setattr(replay.ray, "shutdown", Mock())
    return native, worker


def test_summary(pair, tmp_path, capsys):
    native, worker = pair
    replay.compare_episode(tmp_path)
    assert json.loads(capsys.readouterr().out) == {
        "steps": 1,
        "native_worker_max_abs": 0.0,
        "native_recorded_max_abs": 0.5,
        "native_recorded_first_over_1e_5": 0,
        "reward_terminated_truncated_success": "exact",
        "first_success_step_zero_based": 0,
        "success_steps": 1,
        "final_success": True,
    }
    worker.step.assert_called_once_with(native.actions[0])
    native.close.assert_called_once_with()
    worker.close.return_value.wait.assert_called_once_with()
    replay.ray.shutdown.assert_called_once_with()


@pytest.mark.parametrize("index", [1, 2, 3, 4])
def test_reward_or_flag_mismatch(pair, tmp_path, index):
    native, worker = pair
    result = list(native.step.return_value)
    result[index] = not result[index]
    worker.step.return_value.wait.return_value = [result]
    with pytest.raises(AssertionError, match="reward or flags"):
        replay.compare_episode(tmp_path)


def test_no_success(pair, tmp_path):
    native, worker = pair
    native.step.return_value = (*native.step.return_value[:-1], False)
    worker.step.return_value.wait.return_value = [native.step.return_value]
    with pytest.raises(AssertionError, match="never succeeded"):
        replay.compare_episode(tmp_path)


@pytest.mark.parametrize("initial", [True, False])
def test_nonfinite_state(pair, tmp_path, initial):
    native, _ = pair
    if initial:
        native.state.return_value[0] = np.nan
    else:
        native.states[1] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        replay.compare_episode(tmp_path)


def test_step_failure_survives_cleanup(pair, tmp_path):
    native, worker = pair
    worker.step.return_value.wait.side_effect = RuntimeError("step failed")
    worker.close.return_value.wait.side_effect = RuntimeError("worker died")
    native.close.side_effect = RuntimeError("native close failed")
    with pytest.raises(RuntimeError, match="step failed"):
        replay.compare_episode(tmp_path)
    native.close.assert_called_once_with()
    replay.ray.shutdown.assert_called_once_with()


def test_close_failure_propagates(pair, tmp_path):
    native, worker = pair
    native.close.side_effect = RuntimeError("native close failed")
    with pytest.raises(RuntimeError, match="native close failed"):
        replay.compare_episode(tmp_path)
    worker.close.return_value.wait.assert_called_once_with()
    replay.ray.shutdown.assert_called_once_with()


def test_invalid_dataset_skips_launch(pair, tmp_path):
    replay.Episode.side_effect = ValueError("invalid dataset")
    with pytest.raises(ValueError, match="invalid dataset"):
        replay.compare_episode(tmp_path)
    replay.PushButtonWorker.create_group.assert_not_called()
