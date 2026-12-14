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

"""RLOO extension entry point for RLinf."""


def register() -> None:
    """Register the advantage and policy loss in each process."""
    from rlinf.algorithms.registry import (
        register_advantage,
        register_loss_agg,
        register_policy_loss,
    )

    from .objective import completion_mean, compute_advantages, compute_policy_loss

    register_loss_agg("rloo-completion-mean")(completion_mean)
    register_advantage("rloo", requires_group_baseline=True)(compute_advantages)
    register_policy_loss("rloo")(compute_policy_loss)
