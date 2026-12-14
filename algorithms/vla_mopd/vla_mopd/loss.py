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

"""Pure PyTorch objective and routing helpers for VLA-MOPD."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch


def build_ode_schedule(
    num_steps: int,
    *,
    device: torch.device | str,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return the linear flow-matching ODE schedule ``[1, ..., 1/N, 0]``.

    Args:
        num_steps: Number of flow denoising steps ``N >= 1``.
        device: Target device for the schedule tensor.
        dtype: Target floating-point dtype for the schedule tensor.

    Returns:
        1D tensor of length ``num_steps + 1``.
    """
    if num_steps < 1:
        raise ValueError(f"num_steps must be >= 1, got {num_steps}.")
    timesteps = torch.linspace(
        1.0, 1.0 / num_steps, num_steps, device=device, dtype=dtype
    )
    zero = torch.zeros(1, device=device, dtype=dtype)
    return torch.cat([timesteps, zero], dim=0)


def select_train_step_indices(
    num_steps: int,
    timestep_fraction: float = 1.0,
) -> list[int]:
    """Select an evenly spaced subset of ODE flow-step indices to distill.

    Args:
        num_steps: Total number of ODE denoising steps ``N``.
        timestep_fraction: Fraction of steps in ``(0, 1]`` to include.

    Returns:
        Sorted list of unique step indices in ``[0, num_steps - 1]``.
    """
    if num_steps < 1:
        raise ValueError(f"num_steps must be >= 1, got {num_steps}.")
    if not (0.0 < float(timestep_fraction) <= 1.0):
        raise ValueError(
            f"opd_timestep_fraction must be in (0, 1], got {timestep_fraction!r}."
        )
    if float(timestep_fraction) >= 1.0 or num_steps == 1:
        return list(range(num_steps))

    num_selected = max(1, min(num_steps, int(round(num_steps * timestep_fraction))))
    if num_selected == 1:
        return [0]

    indices: list[int] = []
    for idx in range(num_selected):
        step_idx = round(idx * (num_steps - 1) / (num_selected - 1))
        if not indices or step_idx != indices[-1]:
            indices.append(step_idx)
    return indices


def compute_ode_step_mean(
    x_t: torch.Tensor,
    v_theta: torch.Tensor,
    delta: torch.Tensor | float,
) -> torch.Tensor:
    """Compute one Euler ODE step mean ``x_t - delta * v_theta`` in fp32.

    For rectified flow policies with linear schedule ``s_k -> s_{k+1}`` and
    step size ``delta = s_k - s_{k+1}``, the one-step transition mean matches
    ``rl_sampler.sample_mean_var(..., noise_method='flow_ode')``.

    Args:
        x_t: Intermediate action state ``[B, C, D]``.
        v_theta: Predicted velocity field ``[B, C, D]``.
        delta: Scalar or broadcastable step size ``s_k - s_{k+1}``.

    Returns:
        FP32 tensor of shape ``[B, C, D]`` representing the next-step mean.
    """
    x_t_f = x_t.float()
    v_f = v_theta.float()
    if torch.is_tensor(delta):
        delta_t = delta.to(device=x_t_f.device, dtype=torch.float32)
        while delta_t.ndim < x_t_f.ndim:
            delta_t = delta_t.unsqueeze(-1)
    else:
        delta_t = float(delta)
    return x_t_f - delta_t * v_f


def _expand_loss_mask(
    per_step_kl: torch.Tensor,
    loss_mask: torch.Tensor | None,
) -> torch.Tensor:
    """Broadcast a boolean or float ``loss_mask`` to match ``per_step_kl``."""
    if loss_mask is None:
        return torch.ones_like(per_step_kl, dtype=torch.float32)
    mask = loss_mask.to(device=per_step_kl.device, dtype=torch.float32)
    while mask.ndim > per_step_kl.ndim and mask.shape[-1] == 1:
        mask = mask.squeeze(-1)
    while mask.ndim < per_step_kl.ndim:
        mask = mask.unsqueeze(-1)
    if mask.shape == per_step_kl.shape:
        return mask
    if (
        mask.ndim == per_step_kl.ndim
        and mask.shape[0] == per_step_kl.shape[0]
        and mask.shape[1] in (1, per_step_kl.shape[1])
        and mask.shape[2] in (1, per_step_kl.shape[2])
    ):
        return mask.expand_as(per_step_kl)
    raise ValueError(
        f"loss_mask shape {tuple(loss_mask.shape)} is incompatible with "
        f"per_step_kl shape {tuple(per_step_kl.shape)}."
    )


def masked_step_mean(
    per_step_kl: torch.Tensor,
    loss_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Average per-element step-mean KL over valid (unmasked) elements.

    Returns a zero scalar still attached to ``per_step_kl`` when all elements
    are masked so FSDP backward stays synchronized across ranks.
    """
    values = per_step_kl.float()
    mask = _expand_loss_mask(values, loss_mask)
    valid = mask.sum()
    if valid.item() <= 0.0:
        return values.sum() * 0.0
    return (values * mask).sum() / valid


def vla_mopd_step_loss(
    student_velocity: torch.Tensor,
    teacher_means: torch.Tensor,
    x_t: torch.Tensor,
    delta: torch.Tensor | float,
    loss_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute the VLA-MOPD flow step-mean matching loss for one ODE step.

    Under equal per-step transition variance along the student's rollout chain
    ``x_k``, the per-step reverse KL between student and teacher transitions
    reduces to ``0.5 * ||mu_student(x_k, s_k, c) - mu_teacher(x_k, s_k, c)||^2``
    up to a constant variance factor.

    Args:
        student_velocity: Student predicted velocity ``[B, C, D]``.
        teacher_means: Detached teacher ODE step means ``[B, >=C, >=D]``.
        x_t: Rollout chain state ``x_k`` of shape ``[B, >=C, >=D]``.
        delta: Step size ``s_k - s_{k+1}``.
        loss_mask: Optional mask over valid chunks/actions.

    Returns:
        Tuple ``(loss, metrics)`` where ``loss`` is a scalar tensor.
    """
    if student_velocity.ndim != 3:
        raise ValueError(
            "student_velocity must be a 3D tensor [B, C, D], "
            f"got shape {tuple(student_velocity.shape)}."
        )
    batch_size, chunk_len, action_dim = student_velocity.shape
    for name, tensor in (("x_t", x_t), ("teacher_means", teacher_means)):
        if tensor.ndim != 3:
            raise ValueError(
                f"{name} must be a 3D tensor [B, >=C, >=D], "
                f"got shape {tuple(tensor.shape)}."
            )
        if (
            tensor.shape[0] != batch_size
            or tensor.shape[1] < chunk_len
            or tensor.shape[2] < action_dim
        ):
            raise ValueError(
                f"{name} shape {tuple(tensor.shape)} is incompatible with "
                f"student_velocity shape {(batch_size, chunk_len, action_dim)} "
                f"(expected batch={batch_size}, chunk>={chunk_len}, "
                f"action_dim>={action_dim})."
            )

    x_slice = x_t[:, :chunk_len, :action_dim]
    teacher_slice = teacher_means[:, :chunk_len, :action_dim].to(
        device=student_velocity.device, dtype=torch.float32
    )
    student_means = compute_ode_step_mean(x_slice, student_velocity, delta)
    per_step_kl = 0.5 * (student_means - teacher_slice).pow(2)
    mask = _expand_loss_mask(per_step_kl, loss_mask)
    valid_elements = float(mask.sum().item())
    if valid_elements <= 0.0:
        loss = per_step_kl.float().sum() * 0.0
    else:
        loss = (per_step_kl.float() * mask).sum() / valid_elements
    return loss, {
        "opd_reverse_kl": float(loss.detach().item()),
        "opd_valid_elements": valid_elements,
    }


def build_failed_episode_mask(
    rewards: torch.Tensor,
    loss_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return a boolean mask selecting trajectories with non-positive return.

    Trailing dimensions beyond ``[T, B]`` are kept as size ``1`` (matching
    ``EmbodiedFSDPActor``'s ``filter_rewards`` mask) so combining with
    ``batch["loss_mask"]`` preserves ``[T, B, 1]`` under ``chunk_level``
    rewards and broadcasts to ``[T, B, num_action_chunks]`` under
    ``action_level`` rewards.

    Args:
        rewards: Trajectory reward tensor of shape ``[T, B, ...]``.
        loss_mask: Optional boolean mask of valid steps matching ``rewards``.

    Returns:
        Boolean tensor of shape ``[T, B, 1, ...]`` where ``True`` marks
        episodes whose masked cumulative reward is ``<= 0``.
    """
    if rewards.ndim < 2:
        raise ValueError(
            "rewards must have at least 2 dims [T, B, ...], "
            f"got {tuple(rewards.shape)}."
        )
    masked_rewards = rewards.float()
    if loss_mask is not None:
        mask_f = loss_mask.to(device=rewards.device, dtype=torch.float32)
        while mask_f.ndim < masked_rewards.ndim:
            mask_f = mask_f.unsqueeze(-1)
        masked_rewards = masked_rewards * mask_f
    reduce_dims = (0,) + tuple(range(2, masked_rewards.ndim))
    episode_returns = masked_rewards.sum(dim=reduce_dims)
    failed_episodes = episode_returns <= 0.0
    expanded = failed_episodes.unsqueeze(0)
    while expanded.ndim < rewards.ndim:
        expanded = expanded.unsqueeze(-1)
    target_shape = (rewards.shape[0], rewards.shape[1], *([1] * (rewards.ndim - 2)))
    return expanded.expand(target_shape)


def resolve_teacher_routing(
    env_names: Sequence[str | None],
    teachers: Sequence[Mapping[str, Any]],
    routing: Mapping[str, str] | None = None,
) -> dict[str | None, int]:
    """Map each configured environment name to an index into ``teachers``.

    Args:
        env_names: Ordered environment names from ``env.train`` (``None`` for a
            homogeneous single-env run).
        teachers: List of teacher configs, each with a unique ``name``.
        routing: Optional mapping ``{env_name: teacher_name}``. Required when
            multiple teachers are configured.

    Returns:
        Dict mapping each ``env_name`` to its 0-based index in ``teachers``.
    """
    if not teachers:
        raise ValueError("algorithm.opd_teachers must contain at least one teacher.")
    name_to_idx: dict[str, int] = {}
    for idx, entry in enumerate(teachers):
        name = str(entry.get("name", "")).strip()
        if not name:
            raise ValueError(
                f"algorithm.opd_teachers[{idx}] must define a non-empty 'name'."
            )
        if name in name_to_idx:
            raise ValueError(f"Duplicate teacher name {name!r} in opd_teachers.")
        name_to_idx[name] = idx

    resolved: dict[str | None, int] = {}
    if len(teachers) == 1 and not routing:
        for env_name in env_names:
            resolved[env_name] = 0
        return resolved

    if not routing:
        raise ValueError(
            "algorithm.opd_teacher_routing is required when multiple teachers "
            "are configured in algorithm.opd_teachers."
        )

    for env_name in env_names:
        key = "default" if env_name is None else str(env_name)
        if key not in routing:
            raise ValueError(
                f"Environment {key!r} is missing from algorithm.opd_teacher_routing "
                f"(available keys: {sorted(routing)})."
            )
        teacher_name = str(routing[key])
        if teacher_name not in name_to_idx:
            raise ValueError(
                f"algorithm.opd_teacher_routing[{key!r}] references unknown "
                f"teacher {teacher_name!r}; configured teachers: {sorted(name_to_idx)}."
            )
        resolved[env_name] = name_to_idx[teacher_name]
    return resolved


def vla_mopd_advantage(
    rewards: torch.Tensor,
    loss_mask: torch.Tensor | None = None,
    **kwargs: Any,
) -> tuple[torch.Tensor, None]:
    """Registered zero-advantage stub for reward-free VLA-MOPD distillation.

    VLA-MOPD supervises the student directly via teacher ODE step-mean matching
    rather than reward-weighted policy gradients. Returning zeros keeps RLinf's
    rollout metric aggregation and trajectory batching intact without requiring
    a critic or ``group_size > 1``.
    """
    if loss_mask is not None:
        return torch.zeros_like(loss_mask, dtype=torch.float32), None
    num_chunk = kwargs.get("num_chunk")
    chunk_size = kwargs.get("chunk_size")
    if num_chunk is not None and chunk_size is not None:
        batch_size = int(kwargs.get("batch_size", rewards.numel()))
        return (
            torch.zeros(
                (int(num_chunk) * int(chunk_size), batch_size),
                dtype=torch.float32,
                device=rewards.device,
            ),
            None,
        )
    return torch.zeros_like(rewards, dtype=torch.float32), None


def vla_mopd_policy_loss(
    *,
    student_velocity: torch.Tensor | None = None,
    teacher_means: torch.Tensor | None = None,
    x_t: torch.Tensor | None = None,
    delta: torch.Tensor | float | None = None,
    loss_mask: torch.Tensor | None = None,
    **kwargs: Any,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Registered RLinf policy-loss entry point for VLA-MOPD."""
    del kwargs
    if (
        student_velocity is None
        or teacher_means is None
        or x_t is None
        or delta is None
    ):
        raise NotImplementedError(
            "algorithm.loss_type='vla_mopd' requires flow-ODE velocities and "
            "teacher step means supplied by EmbodiedVLAMOPDFSDPPolicy "
            "(launch via `python -m vla_mopd.train`); stock EmbodiedFSDPActor "
            "does not support VLA-MOPD distillation."
        )
    return vla_mopd_step_loss(
        student_velocity=student_velocity,
        teacher_means=teacher_means,
        x_t=x_t,
        delta=delta,
        loss_mask=loss_mask,
    )
