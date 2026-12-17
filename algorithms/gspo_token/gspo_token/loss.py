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

import math
from collections.abc import Callable

import torch


def _sequence_mean(
    values: torch.Tensor, mask: torch.Tensor, *, keepdim: bool = False
) -> torch.Tensor:
    """Masked mean along the token axis for standalone PyTorch callers."""
    total = values.masked_fill(~mask, 0.0).sum(dim=-1, keepdim=keepdim)
    return total / mask.sum(dim=-1, keepdim=keepdim).clamp_min(1)


def _mean_over_responses(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return _sequence_mean(values, mask).sum() / mask.any(dim=-1).sum().clamp_min(1)


def compute_gspo_token_loss(
    logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    clip_ratio_low: float | None = 0.0003,
    clip_ratio_high: float | None = 0.0004,
    loss_mask: torch.Tensor | None = None,
    *,
    clip_log_ratio_min: float | None = None,
    clip_log_ratio_max: float | None = None,
    clip_ratio_c: float | None = None,
    importance_sampling_fix: bool = False,
    sequence_mean: Callable[..., torch.Tensor] = _sequence_mean,
    loss_agg_func: Callable[
        [torch.Tensor, torch.Tensor], torch.Tensor
    ] = _mean_over_responses,
    **kwargs: object,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute the GSPO-token loss for a batch of padded responses (Eqs. 13–14)."""
    if any(t.dtype != torch.float32 for t in (logprobs, old_logprobs, advantages)):
        raise TypeError(
            "Expected FP32 inputs, got "
            f"logprobs={logprobs.dtype}, old_logprobs={old_logprobs.dtype}, "
            f"advantages={advantages.dtype}"
        )
    if logprobs.ndim != 2 or not (
        logprobs.shape == old_logprobs.shape == advantages.shape
    ):
        raise ValueError(
            "Expected matching [batch, tokens] shapes, got "
            f"logprobs={tuple(logprobs.shape)}, old_logprobs={tuple(old_logprobs.shape)}, "
            f"advantages={tuple(advantages.shape)}"
        )
    if clip_ratio_c is not None:
        raise NotImplementedError(
            f"GSPO-token requires clip_ratio_c: null, got {clip_ratio_c!r}"
        )
    if importance_sampling_fix:
        raise NotImplementedError(
            "GSPO-token does not implement importance_sampling_fix"
        )
    if type(clip_ratio_low) not in (int, float) or not 0 <= clip_ratio_low < 1:
        raise ValueError(f"Expected 0 <= clip_ratio_low < 1, got {clip_ratio_low!r}")
    if type(clip_ratio_high) not in (int, float) or not 0 <= clip_ratio_high < math.inf:
        raise ValueError(
            f"Expected finite clip_ratio_high >= 0, got {clip_ratio_high!r}"
        )
    for name, bound in (
        ("clip_log_ratio_min", clip_log_ratio_min),
        ("clip_log_ratio_max", clip_log_ratio_max),
    ):
        if bound is not None and (
            type(bound) not in (int, float) or not math.isfinite(bound)
        ):
            raise ValueError(f"Expected finite {name} or null, got {bound!r}")
    if (
        clip_log_ratio_min is not None
        and clip_log_ratio_max is not None
        and clip_log_ratio_min > clip_log_ratio_max
    ):
        raise ValueError(
            "Expected clip_log_ratio_min <= clip_log_ratio_max, "
            f"got {clip_log_ratio_min!r} > {clip_log_ratio_max!r}"
        )

    if loss_mask is None:
        mask = torch.ones_like(logprobs, dtype=torch.bool)
    else:
        if loss_mask.shape != logprobs.shape:
            raise ValueError(
                f"Expected loss_mask to match logprobs.shape={tuple(logprobs.shape)}, "
                f"got {tuple(loss_mask.shape)}"
            )
        mask = loss_mask.bool()

    current = logprobs.masked_fill(~mask, 0.0)
    old = old_logprobs.detach().masked_fill(~mask, 0.0)
    advantage = advantages.detach().masked_fill(~mask, 0.0)
    seq_log_ratio = sequence_mean(current.detach() - old, mask, keepdim=True)

    # The forward value is shared by the response; the gradient is local to each token.
    token_log_ratio = seq_log_ratio + (current - current.detach())
    if clip_log_ratio_min is not None or clip_log_ratio_max is not None:
        token_log_ratio = token_log_ratio.clamp(
            min=clip_log_ratio_min, max=clip_log_ratio_max
        )
    ratio = token_log_ratio.masked_fill(~mask, 0.0).exp()
    clipped_ratio = ratio.clamp(1.0 - clip_ratio_low, 1.0 + clip_ratio_high)
    surrogate = advantage * ratio
    clipped_surrogate = advantage * clipped_ratio
    loss = loss_agg_func(-torch.minimum(surrogate, clipped_surrogate), mask)

    with torch.no_grad():
        # RLinf weights these two diagnostics by valid tokens across ranks.
        # Its training loss aggregator may return a sum over microbatch rows.
        tokens = mask.sum().clamp_min(1)
        clipped = mask & (surrogate > clipped_surrogate)
        metrics = {
            "actor/policy_loss": loss.detach(),
            "actor/ratio": ratio.masked_fill(~mask, 0.0).sum() / tokens,
            "actor/clip_fraction": clipped.sum() / tokens,
        }
    return loss, metrics
