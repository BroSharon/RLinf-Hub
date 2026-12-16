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

"""Observation conversion for the upstream Cosmos Policy LIBERO evaluator."""

from typing import Any

import numpy as np
import torch


def _image(value: Any, name: str) -> np.ndarray:
    tensor = torch.as_tensor(value)
    if tensor.ndim == 4 and tensor.shape[0] == 1:
        tensor = tensor[0]
    if tensor.ndim != 3:
        raise ValueError(
            f"{name} must have shape [H,W,3] or [3,H,W], got {tuple(tensor.shape)}"
        )
    array = tensor.detach().cpu().numpy()
    # Prefer HWC when both the first and last dimensions are three.
    if array.shape[0] == 3 and array.shape[-1] != 3:
        array = np.transpose(array, (1, 2, 0))
    if array.shape[-1] != 3:
        raise ValueError(f"{name} must have three channels, got {array.shape}")

    if array.dtype == np.uint8:
        return np.ascontiguousarray(array)
    if np.issubdtype(array.dtype, np.integer):
        return np.ascontiguousarray(np.clip(array, 0, 255).astype(np.uint8))

    array = array.astype(np.float32, copy=False)
    if array.max(initial=0) <= 1.0:
        array = array * 255.0
    return np.ascontiguousarray(np.rint(array).clip(0, 255).astype(np.uint8))


def to_cosmos_observation(
    env_obs: dict[str, Any], *, flip_images: bool = True
) -> dict[str, Any]:
    """Map RLinf observations to one Cosmos Policy observation."""
    states = env_obs.get("states", env_obs.get("proprio"))
    primary = env_obs.get(
        "primary_image", env_obs.get("main_image", env_obs.get("main_images"))
    )
    wrist = env_obs.get("wrist_image", env_obs.get("wrist_images"))
    task = env_obs.get("task_description", env_obs.get("task_descriptions"))
    if states is None or primary is None or wrist is None or task is None:
        raise KeyError(
            "Cosmos Policy requires states, primary image, wrist image and task description"
        )
    states_array = torch.as_tensor(states).detach().cpu().numpy()
    if states_array.ndim == 2 and states_array.shape[0] == 1:
        states_array = states_array[0]
    if states_array.ndim != 1:
        raise ValueError(
            f"states must represent one LIBERO observation, got {states_array.shape}"
        )
    if isinstance(task, (list, tuple)):
        if len(task) != 1:
            raise ValueError("Cosmos Policy LIBERO evaluation expects one task")
        task = task[0]

    states_array = states_array.astype(np.float32, copy=False)
    primary_image = _image(primary, "primary_image")
    wrist_image = _image(wrist, "wrist_image")
    if "states" in env_obs and states_array.shape == (8,):
        # RLinf: position, axis-angle, gripper. Cosmos: gripper, position, xyzw.
        position, rotation, gripper = np.split(states_array, [3, 6])
        angle = np.linalg.norm(rotation)
        scale = 0.5 * np.sinc(angle / (2 * np.pi))
        quaternion = np.append(rotation * scale, np.cos(angle / 2))
        states_array = np.concatenate((gripper, position, quaternion)).astype(
            np.float32
        )
        # Standard RLinf LIBERO rotates both cameras by 180 degrees.
        row_stride = 1 if flip_images else -1
        primary_image = np.ascontiguousarray(primary_image[::row_stride, ::-1])
        wrist_image = np.ascontiguousarray(wrist_image[::row_stride, ::-1])
    if states_array.shape != (9,):
        raise ValueError(f"Expected 9D Cosmos proprioception, got {states_array.shape}")
    return {
        "primary_image": primary_image,
        "wrist_image": wrist_image,
        "proprio": states_array,
        "task_description": str(task),
    }
