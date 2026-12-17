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

from collections.abc import Callable

import torch
from rlinf.utils.utils import masked_mean


def compute_cispo_loss(
    logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    clip_ratio_low: float,
    clip_ratio_high: float,
    loss_mask: torch.Tensor,
    loss_agg_func: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = masked_mean,
    clip_log_ratio_min: float | None = None,
    clip_log_ratio_max: float | None = None,
    task_type: str = "reasoning",
    **kwargs: object,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Weight response-token log probabilities by detached, clipped importance ratios.

    Args:
        logprobs: Current policy log probabilities, shaped [batch, response length].
        old_logprobs: Corresponding log probabilities under the previous policy.
        advantages: GRPO advantages for the response tokens.
        clip_ratio_low: Distance from one to the lower weight bound.
        clip_ratio_high: Distance from one to the upper weight bound.
        loss_mask: Boolean mask selecting generated tokens.
        loss_agg_func: RLinf reduction over the selected tokens.
        clip_log_ratio_min: Optional lower bound before exponentiating the log ratio.
        clip_log_ratio_max: Optional upper bound before exponentiating the log ratio.
        task_type: RLinf task type; only ``"reasoning"`` is supported.
        **kwargs: Additional dispatcher and actor options.

    Returns:
        The scalar loss and detached metrics over valid tokens.
    """
    if task_type != "reasoning":
        raise NotImplementedError(
            f"CISPO policy loss only supports task_type='reasoning', got {task_type!r}."
        )
    valid_logprobs = torch.where(loss_mask, logprobs, 0.0)
    with torch.no_grad():
        log_ratio = torch.where(loss_mask, logprobs - old_logprobs, 0.0)
        if clip_log_ratio_min is not None:
            log_ratio = log_ratio.clamp(min=clip_log_ratio_min)
        if clip_log_ratio_max is not None:
            log_ratio = log_ratio.clamp(max=clip_log_ratio_max)
        ratio = log_ratio.exp()
        clipped_ratio = ratio.clamp(1.0 - clip_ratio_low, 1.0 + clip_ratio_high)
        weights = clipped_ratio * torch.where(loss_mask, advantages, 0.0)

    loss = loss_agg_func(-weights * valid_logprobs, loss_mask)
    metrics = {
        "actor/policy_loss": loss.detach(),
        "actor/ratio": masked_mean(ratio, loss_mask),
        "actor/clipped_ratio": masked_mean(clipped_ratio, loss_mask),
        "actor/clip_fraction": masked_mean((ratio != clipped_ratio).float(), loss_mask),
    }
    return loss, metrics
