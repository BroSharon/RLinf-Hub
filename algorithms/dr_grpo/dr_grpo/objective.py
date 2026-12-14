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

"""Group-mean advantages and a fixed-length clipped policy objective."""

from collections.abc import Callable, Mapping
from typing import Any

import torch
from omegaconf import DictConfig, OmegaConf


@torch.no_grad()
def compute_advantages(
    rewards: torch.Tensor,
    loss_mask: torch.Tensor,
    group_size: int,
    **kwargs: Any,
) -> tuple[torch.Tensor, None]:
    """Subtract each prompt's mean reward, returning time-major [T, B] advantages.

    Args:
        rewards: One scalar reward per completion, ordered by prompt then sample.
        loss_mask: Boolean [T, B] mask over the fixed padded response width.
        group_size: Number of completions sampled for each prompt, at least two.
        **kwargs: Unused registry context.
    """
    if loss_mask.ndim != 2 or loss_mask.dtype != torch.bool:
        raise ValueError("Expected a boolean [T, B] loss_mask.")
    if rewards.ndim != 1 or rewards.numel() != loss_mask.shape[1]:
        raise ValueError("Expected one scalar reward per completion in loss_mask.")
    if group_size < 2 or rewards.numel() == 0 or rewards.numel() % group_size:
        raise ValueError("Expected a nonempty batch divisible by group_size >= 2.")
    if loss_mask.shape[0] == 0 or rewards.device != loss_mask.device:
        raise ValueError("Expected a positive response width and matching devices.")
    grouped = rewards.float().reshape(-1, group_size)
    advantages = (grouped - grouped.mean(dim=1, keepdim=True)).reshape(1, -1)
    return torch.where(loss_mask, advantages, 0.0), None


def fixed_length_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Reduce PPO token losses over the full padded batch, including empty rows."""
    from rlinf.utils.utils import sequence_masked_sum

    return sequence_masked_sum(values, mask).sum() / values.numel()


def build_fixed_length_mean(
    algorithm_cfg: Mapping[str, Any] | None = None,
    default_norm_constant: float | None = None,
) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Reject PPO defaults that change the Dr. GRPO recipe at core config validation."""
    if (
        algorithm_cfg is not None
        and str(algorithm_cfg.get("adv_type")).lower() == "dr_grpo"
    ):
        if isinstance(algorithm_cfg, DictConfig) and OmegaConf.select(
            algorithm_cfg, "..runner.enable_dynamic_batch_size"
        ):
            raise ValueError(
                "Dr. GRPO requires runner.enable_dynamic_batch_size=false."
            )
        if algorithm_cfg.get("clip_ratio_c", 3.0) is not None:
            raise ValueError("Dr. GRPO requires algorithm.clip_ratio_c=null.")
        if algorithm_cfg.get("normalize_advantages", True):
            raise ValueError("Dr. GRPO requires algorithm.normalize_advantages=false.")
    return fixed_length_mean
