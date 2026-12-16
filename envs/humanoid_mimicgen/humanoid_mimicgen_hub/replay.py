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

"""Check CPU worker parity for the published LMPushButton recorded-action episode."""

import json
import logging
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path

import hydra
import numpy as np
import ray
from omegaconf import DictConfig
from rlinf.scheduler import Cluster, NodePlacementStrategy

from .env import Episode
from .worker import PushButtonWorker


@contextmanager
def _cleanup(close: Callable[[], object]) -> Iterator[None]:
    """Preserve the original replay error if cleanup also fails."""
    try:
        yield
    except BaseException:
        try:
            close()
        except Exception:
            logging.getLogger(__name__).exception(
                "Cleanup failed while handling a replay error"
            )
        raise
    else:
        close()


def compare_episode(dataset: Path) -> None:
    """Compare native and remote replay and print the episode summary."""
    with ExitStack() as stack:
        native = Episode(dataset)
        stack.enter_context(_cleanup(ray.shutdown))
        stack.enter_context(_cleanup(native.close))
        worker = PushButtonWorker.create_group(str(dataset.resolve())).launch(
            Cluster(num_nodes=1),
            name="hmg_pushbutton_replay",
            placement_strategy=NodePlacementStrategy([0]),
        )
        stack.enter_context(_cleanup(lambda: worker.close().wait()))
        [initial] = worker.initial_state().wait()
        native_initial = native.state()
        if not np.isfinite(native_initial).all() or not np.isfinite(initial).all():
            raise ValueError("Non-finite initial state")
        np.testing.assert_array_equal(initial, native_initial)
        successes = []
        recorded_max = 0.0
        worker_max = 0.0
        recorded_first_over_1e_5 = None
        steps = min(len(native.actions), len(native.states) - 1)
        for index in range(steps):
            action = native.actions[index]
            expected_state, *expected = native.step(action)
            [(state, *actual)] = worker.step(action).wait()
            if (
                not np.isfinite(expected_state).all()
                or not np.isfinite(native.states[index + 1]).all()
            ):
                raise ValueError(f"Non-finite native or recorded state at step {index}")
            np.testing.assert_allclose(
                state,
                expected_state,
                rtol=0,
                atol=1e-10,
                equal_nan=False,
                err_msg=f"Worker state mismatch at step {index}",
            )
            worker_max = max(worker_max, float(np.max(np.abs(state - expected_state))))
            recorded_error = float(
                np.max(np.abs(expected_state - native.states[index + 1]))
            )
            recorded_max = max(recorded_max, recorded_error)
            if recorded_error > 1e-5 and recorded_first_over_1e_5 is None:
                recorded_first_over_1e_5 = index
            if actual != expected:
                raise AssertionError(
                    f"Worker reward or flags differ at step {index}: "
                    f"got {actual}, expected {expected}"
                )
            if actual[-1]:
                successes.append(index)
        if not successes:
            raise AssertionError("Task never succeeded in either replay")
        print(
            json.dumps(
                {
                    "steps": steps,
                    "native_worker_max_abs": worker_max,
                    "native_recorded_max_abs": recorded_max,
                    "native_recorded_first_over_1e_5": recorded_first_over_1e_5,
                    "reward_terminated_truncated_success": "exact",
                    "first_success_step_zero_based": successes[0],
                    "success_steps": len(successes),
                    "final_success": successes[-1] == steps - 1,
                }
            )
        )


@hydra.main(
    version_base="1.3", config_path="../configs", config_name="pushbutton_replay"
)
def main(cfg: DictConfig) -> None:
    """Compare one G1 recorded-action episode using a local RLinf worker."""
    compare_episode(Path(cfg.dataset))


if __name__ == "__main__":
    main()
