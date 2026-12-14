# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Compare the Hub adapter against direct Newton rigid-body simulation."""

import os

import newton
import numpy as np
import pytest
import warp as wp

from envs.newton.newton_env import NewtonEnv


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                os.environ.get("NEWTON_TEST_CUDA") != "1",
                reason="set NEWTON_TEST_CUDA=1 to verify the CUDA reference",
            ),
        ),
    ],
)
def test_trajectory_matches_native_newton(device: str) -> None:
    """Replay fixed actions through independent native and Hub solver paths."""
    steps = 96
    actions = np.tile([0.2, -0.1, 0.2], (steps, 1)).astype(np.float32)
    actions[48:, 0] *= -1

    env = NewtonEnv(num_envs=4, device=device, max_episode_steps=steps + 1)
    env.reset()
    chunk = np.broadcast_to(actions, (env.num_envs, steps, 3))
    observations, _, _, _, _ = env.chunk_step(chunk)
    batched = np.stack([obs["states"] for obs in observations], axis=1)

    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    sphere = builder.add_body(
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.75), wp.quat_identity())
    )
    builder.add_shape_sphere(sphere, radius=0.15)
    model = builder.finalize(device=device)
    mass = model.body_mass.numpy()[sphere]
    solver = newton.solvers.SolverXPBD(model, iterations=5)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    state = model.state()
    next_state = model.state()
    control = model.control()
    force = np.zeros((1, 6), dtype=np.float32)
    trajectory = []
    for action in actions:
        force[0, :3] = (action * mass) * 5.0
        wp.copy(state.body_f, wp.array(force, dtype=wp.spatial_vector, device=device))
        pipeline.collide(state, contacts)
        solver.step(state, next_state, control, contacts, 1.0 / 120.0)
        state, next_state = next_state, state
        trajectory.append(
            np.concatenate((state.body_q.numpy()[0, :3], state.body_qd.numpy()[0, :3]))
        )

    reference = np.stack(trajectory)
    # The replay covers falling, contact with the plane and lateral force reversal.
    assert reference[-1, 2] == pytest.approx(0.15, abs=0.01)
    np.testing.assert_allclose(
        batched, np.broadcast_to(reference, batched.shape), rtol=0, atol=1e-6
    )
