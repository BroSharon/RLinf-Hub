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

"""RLinf extension entry point for Flow Policy Optimization."""

__all__ = ["register"]


def register() -> None:
    """Register the FPO objective and continuous-action policy in this process."""
    from rlinf.algorithms.registry import register_policy_loss
    from rlinf.models import register_model

    from .loss import compute_fpo_loss
    from .policy import build_fpo_policy

    register_policy_loss("fpo")(compute_fpo_loss)
    register_model("fpo_flow", build_fpo_policy, category="embodied", force=True)
