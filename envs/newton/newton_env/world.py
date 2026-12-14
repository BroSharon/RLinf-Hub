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

"""Newton model and solver for a batch of independent sphere worlds."""

import newton
import numpy as np
import warp as wp

SPHERE_RADIUS = 0.15
SPAWN_HEIGHT = 0.75
TIME_STEP = 1.0 / 120.0


@wp.kernel
def _apply_forces(
    actions: wp.array(dtype=wp.vec3),
    masses: wp.array(dtype=float),
    forces: wp.array(dtype=wp.spatial_vector),
):
    index = wp.tid()
    force = actions[index] * masses[index] * 5.0
    forces[index] = wp.spatial_vector(force[0], force[1], force[2], 0.0, 0.0, 0.0)


@wp.kernel
def _copy_world_states(
    env_ids: wp.array(dtype=wp.int32),
    source_q: wp.array(dtype=wp.transform),
    source_qd: wp.array(dtype=wp.spatial_vector),
    dest_q: wp.array(dtype=wp.transform),
    dest_qd: wp.array(dtype=wp.spatial_vector),
):
    index = env_ids[wp.tid()]
    dest_q[index] = source_q[index]
    dest_qd[index] = source_qd[index]


@wp.kernel
def _pack_observation(
    poses: wp.array(dtype=wp.transform),
    velocities: wp.array(dtype=wp.spatial_vector),
    observations: wp.array(dtype=wp.spatial_vector),
):
    index = wp.tid()
    position = wp.transform_get_translation(poses[index])
    linear_velocity = wp.spatial_top(velocities[index])
    observations[index] = wp.spatial_vector(
        position[0],
        position[1],
        position[2],
        linear_velocity[0],
        linear_velocity[1],
        linear_velocity[2],
    )


class NewtonWorld:
    """Advance one rigid body per world using Newton's XPBD solver."""

    def __init__(self, num_envs: int, device: str) -> None:
        self.num_envs = num_envs
        self.device = wp.get_device(device)

        scene = newton.ModelBuilder()
        scene.add_ground_plane()
        body = scene.add_body(
            xform=wp.transform(wp.vec3(0.0, 0.0, SPAWN_HEIGHT), wp.quat_identity())
        )
        scene.add_shape_sphere(body, radius=SPHERE_RADIUS)

        builder = newton.ModelBuilder()
        builder.replicate(scene, copy_count=num_envs)
        self.model = builder.finalize(device=self.device)
        self.state = self.model.state()
        self.next_state = self.model.state()
        self._saved_q = wp.empty_like(self.state.body_q)
        self._saved_qd = wp.empty_like(self.state.body_qd)
        self._cuda_observation = (
            wp.empty(num_envs, dtype=wp.spatial_vector, device=self.device)
            if self.device.is_cuda
            else None
        )
        self.control = self.model.control()
        self.pipeline = newton.CollisionPipeline(self.model)
        self.contacts = self.pipeline.contacts()
        self.solver = newton.solvers.SolverXPBD(self.model, iterations=5)

    def reset(self, env_ids: np.ndarray | None) -> None:
        """Restore the selected worlds to their starting pose and velocity."""
        if env_ids is None:
            wp.copy(self.state.body_q, self.model.body_q)
            wp.copy(self.state.body_qd, self.model.body_qd)
            return
        if env_ids.size:
            indices = wp.array(env_ids, dtype=wp.int32, device=self.device)
            wp.launch(
                _copy_world_states,
                dim=indices.size,
                inputs=[indices, self.model.body_q, self.model.body_qd],
                outputs=[self.state.body_q, self.state.body_qd],
                device=self.device,
            )

    def step(self, actions: np.ndarray, frozen_ids: np.ndarray) -> None:
        """Advance the batch and preserve the state of worlds awaiting reset."""
        frozen = None
        if frozen_ids.size:
            # XPBD can use its input state as scratch space during iterations.
            frozen = wp.array(frozen_ids, dtype=wp.int32, device=self.device)
            wp.launch(
                _copy_world_states,
                dim=frozen.size,
                inputs=[frozen, self.state.body_q, self.state.body_qd],
                outputs=[self._saved_q, self._saved_qd],
                device=self.device,
            )
        action_array = wp.array(actions, dtype=wp.vec3, device=self.device)
        wp.launch(
            _apply_forces,
            dim=self.num_envs,
            inputs=[action_array, self.model.body_mass, self.state.body_f],
            device=self.device,
        )
        self.pipeline.collide(self.state, self.contacts)
        self.solver.step(
            self.state, self.next_state, self.control, self.contacts, TIME_STEP
        )
        if frozen is not None:
            wp.launch(
                _copy_world_states,
                dim=frozen.size,
                inputs=[frozen, self._saved_q, self._saved_qd],
                outputs=[self.next_state.body_q, self.next_state.body_qd],
                device=self.device,
            )
        self.state, self.next_state = self.next_state, self.state

    def observe(self) -> np.ndarray:
        """Read world positions and linear velocities as a batch of six values."""
        if self._cuda_observation is not None:
            # Pack both parts on the device for one host readback.
            wp.launch(
                _pack_observation,
                dim=self.num_envs,
                inputs=[self.state.body_q, self.state.body_qd],
                outputs=[self._cuda_observation],
                device=self.device,
            )
            return self._cuda_observation.numpy()

        positions = self.state.body_q.numpy()[:, :3]
        velocities = self.state.body_qd.numpy()[:, :3]
        return np.concatenate((positions, velocities), axis=1)
