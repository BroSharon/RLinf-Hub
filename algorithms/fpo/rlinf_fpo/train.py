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

"""Launch the upstream embodied trainer with FPO registered in the driver."""

import os

import hydra
from omegaconf import DictConfig


@hydra.main(version_base="1.1", config_path="../configs", config_name="mujoco_warp_fpo")
def main(cfg: DictConfig) -> None:
    """Validate FPO before RLinf preprocesses scores or starts Ray workers."""
    extension = os.environ.get("RLINF_EXT_MODULE")
    if extension and extension != "rlinf_fpo":
        raise ValueError(f"Expected RLINF_EXT_MODULE='rlinf_fpo', got {extension!r}.")

    # RLinf consumes logprob_type before dispatching to the registered loss.
    from rlinf_fpo import register
    from rlinf_fpo.loss import validate_logprob_type

    validate_logprob_type(cfg.algorithm.logprob_type)
    os.environ["RLINF_EXT_MODULE"] = "rlinf_fpo"

    from examples.embodiment.train_embodied_agent import main as train_main

    register()
    train_main(cfg)


if __name__ == "__main__":
    main()
