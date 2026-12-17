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

"""RLinf extension entry point for NVIDIA Cosmos Policy."""

from pkgutil import extend_path
from typing import Any

# The Hub adapter and upstream library both use the cosmos_policy package name.
# Search both package directories for Hub adapters and upstream model modules.
__path__ = extend_path(__path__, __name__)

from hydra.experimental.callback import Callback
from omegaconf import DictConfig
from rlinf.config import SupportedModel
from rlinf.models import register_model

from .adapter import build_cosmos_policy

__all__ = ["RegisterCosmosPolicy", "build_cosmos_policy", "register"]


def register() -> None:
    """Register the model in the driver and every Ray worker."""
    try:
        SupportedModel.get("cosmos_policy")
        return
    except NotImplementedError:
        pass
    register_model("cosmos_policy", build_cosmos_policy, category="embodied")
    # register_model also updates the enum; keep the explicit hub hook idempotent.
    SupportedModel.register("cosmos_policy", force=True)


class RegisterCosmosPolicy(Callback):
    """Register the policy before RLinf validates the evaluation config."""

    def on_job_start(self, config: DictConfig, **kwargs: Any) -> None:
        register()
