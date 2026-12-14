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

"""VLA-MOPD (Multi-Task On-Policy Distillation) extension for RLinf."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .loss import (
    build_failed_episode_mask,
    build_ode_schedule,
    compute_ode_step_mean,
    masked_step_mean,
    resolve_teacher_routing,
    select_train_step_indices,
    vla_mopd_advantage,
    vla_mopd_policy_loss,
    vla_mopd_step_loss,
)

if TYPE_CHECKING:
    from .worker import EmbodiedVLAMOPDFSDPPolicy

ADV_NAME = "vla_mopd"
LOSS_NAME = "vla_mopd"


def register() -> None:
    """Idempotently register VLA-MOPD advantage and policy loss with RLinf."""
    from rlinf.algorithms.registry import (
        ADV_REGISTRY,
        LOSS_REGISTRY,
        register_advantage,
        register_policy_loss,
    )

    existing_adv = ADV_REGISTRY.get(ADV_NAME)
    if (
        existing_adv is None
        or getattr(existing_adv, "__wrapped__", None) is not vla_mopd_advantage
    ):
        register_advantage(
            ADV_NAME,
            requires_critic=False,
            requires_group_baseline=False,
        )(vla_mopd_advantage)

    existing_loss = LOSS_REGISTRY.get(LOSS_NAME)
    if (
        existing_loss is None
        or getattr(existing_loss, "__wrapped__", None) is not vla_mopd_policy_loss
    ):
        register_policy_loss(
            LOSS_NAME,
            requires_value_head=False,
            supports_importance_sampling_fix=False,
        )(vla_mopd_policy_loss)


def __getattr__(name: str) -> Any:
    """Lazily expose ``EmbodiedVLAMOPDFSDPPolicy`` to keep ``RLINF_EXT_MODULE`` light."""
    if name == "EmbodiedVLAMOPDFSDPPolicy":
        from .worker import EmbodiedVLAMOPDFSDPPolicy

        return EmbodiedVLAMOPDFSDPPolicy
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ADV_NAME",
    "LOSS_NAME",
    "EmbodiedVLAMOPDFSDPPolicy",
    "build_failed_episode_mask",
    "build_ode_schedule",
    "compute_ode_step_mean",
    "masked_step_mean",
    "register",
    "resolve_teacher_routing",
    "select_train_step_indices",
    "vla_mopd_advantage",
    "vla_mopd_policy_loss",
    "vla_mopd_step_loss",
]
