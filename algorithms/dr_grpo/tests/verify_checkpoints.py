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

"""Inspect two single-rank RLinf checkpoints on CPU after a resume test."""

import argparse
from pathlib import Path

import torch
import torch.distributed.checkpoint as dcp


def read_checkpoint(experiment: Path, step: int):
    checkpoint = experiment / "checkpoints" / f"global_step_{step}"
    data = torch.load(
        checkpoint / "data/data.pt", map_location="cpu", weights_only=True
    )
    if data["_num_yielded"] != step:
        raise ValueError(f"Unexpected dataloader batch count at step {step}")
    storage = checkpoint / "actor/dcp_checkpoint"
    metadata = dcp.FileSystemReader(storage).read_metadata().state_dict_metadata
    selected = {
        key: torch.empty(item.size, dtype=item.properties.dtype)
        for key, item in metadata.items()
        if key.startswith("fsdp_checkpoint.model.") or key.endswith(".step")
    }
    dcp.load(selected, checkpoint_id=storage)
    weights = {
        k: v for k, v in selected.items() if k.startswith("fsdp_checkpoint.model.")
    }
    counters = {k for k in selected if k.endswith(".step")}
    if not counters or not weights:
        raise ValueError(f"Missing model tensors or Adam counters at step {step}")
    if any(selected[k].item() != step for k in counters):
        raise ValueError(f"Unexpected Adam step counter at step {step}")
    if not all(torch.isfinite(v).all() for v in weights.values()):
        raise ValueError(f"Nonfinite model weights at step {step}")
    return weights, counters


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument(
        "--steps", nargs=2, required=True, type=int, metavar=("BEFORE", "AFTER")
    )
    args = parser.parse_args()
    first, last = args.steps
    if last <= first:
        parser.error("AFTER must be greater than BEFORE")
    before, old_counters = read_checkpoint(args.experiment, first)
    after, new_counters = read_checkpoint(args.experiment, last)
    if before.keys() != after.keys() or old_counters != new_counters:
        raise ValueError("Model or optimizer keys differ between checkpoints")
    changed = sum(not torch.equal(before[key], after[key]) for key in before)
    if not changed:
        raise ValueError("No model weights changed between the two updates")
    print(
        f"Steps {first} -> {last}; dataloader and {len(new_counters)} Adam counters agree."
    )
    print(f"All {len(after)} model tensors finite; {changed} changed.")


if __name__ == "__main__":
    main()
