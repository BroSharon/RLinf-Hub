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

"""Measure CUDA NewtonEnv stepping and Warp memory pool use."""

import argparse
import json
from time import perf_counter

import numpy as np

from .env import NewtonEnv


def main() -> None:
    """Warm up one batch and time the adapter, including observation readback."""
    import warp as wp

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-envs", type=int, required=True)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--steps", type=int, default=300)
    args = parser.parse_args()
    if min(args.num_envs, args.warmup, args.steps) < 1:
        parser.error("num-envs, warmup and steps must be positive")

    device = wp.get_device("cuda")
    if not wp.is_mempool_enabled(device):
        raise RuntimeError("The CUDA Warp memory pool must be enabled")
    env = NewtonEnv(num_envs=args.num_envs, device=str(device))
    env.reset()
    actions = np.zeros((args.num_envs, env.action_dim), dtype=np.float32)
    actions[:, 0] = 0.25
    for _ in range(args.warmup):
        env.step(actions)

    wp.synchronize_device(device)
    start = perf_counter()
    for _ in range(args.steps):
        env.step(actions)
    wp.synchronize_device(device)
    elapsed = perf_counter() - start

    metrics = {
        "num_envs": args.num_envs,
        "warmup_steps": args.warmup,
        "measured_steps": args.steps,
        "elapsed_seconds": elapsed,
        "world_steps_per_second": args.num_envs * args.steps / elapsed,
        "peak_warp_pool_mib": wp.get_mempool_used_mem_high(device) / (1024**2),
    }
    print(f"Newton benchmark {json.dumps(metrics)}")


if __name__ == "__main__":
    main()
