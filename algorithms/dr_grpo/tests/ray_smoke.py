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

"""Verify automatic extension loading and gradients in two CPU Ray processes."""

import json
import os

import ray


@ray.remote(num_cpus=1, max_calls=1)
def run_worker() -> dict:
    import torch
    from rlinf.algorithms.registry import (
        calculate_adv_and_returns,
        get_loss_agg_func,
        policy_loss,
    )
    from rlinf.scheduler.cluster import load_user_extension_module

    load_user_extension_module()
    mask = torch.tensor([[True, False, False], [True, True, True]])
    advantages, _ = calculate_adv_and_returns(
        task_type="reasoning",
        adv_type="dr_grpo",
        rewards=torch.tensor([0.0, 1.0]),
        loss_mask=mask,
        group_size=2,
    )
    logprobs = torch.zeros(2, 3, requires_grad=True)
    loss, _ = policy_loss(
        task_type="reasoning",
        loss_type="actor",
        loss_agg_func=get_loss_agg_func("dr_grpo_fixed_length"),
        logprobs=logprobs,
        old_logprobs=torch.zeros_like(logprobs),
        advantages=advantages,
        loss_mask=mask,
        clip_ratio_low=0.2,
        clip_ratio_high=0.2,
    )
    loss.backward()
    torch.testing.assert_close(loss, torch.tensor(-1.0 / 6.0))
    assert torch.isfinite(logprobs.grad).all()
    return {"pid": os.getpid(), "loss": loss.item(), "finite_gradients": True}


def main() -> None:
    """Start a private local Ray instance and stop only that instance afterwards."""
    ray.init(
        address="local",
        num_cpus=2,
        include_dashboard=False,
        runtime_env={
            "env_vars": {
                "RLINF_EXT_MODULE": "dr_grpo",
                "PYTHONPATH": os.environ.get("PYTHONPATH", ""),
            }
        },
    )
    try:
        results = ray.get([run_worker.remote(), run_worker.remote()])
        assert len({r["pid"] for r in results}) == 2
        print(json.dumps(results, indent=2))
        print("DR_GRPO_RAY_OK")
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
