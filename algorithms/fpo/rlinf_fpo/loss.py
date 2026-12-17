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

import torch
from rlinf.algorithms.losses import compute_ppo_critic_loss
from rlinf.utils.utils import masked_mean, masked_mean_ratio

_PROBE_LOG_RATIO_CLIP = 3.0


def validate_logprob_type(logprob_type: str | None) -> None:
    """Keep the Monte Carlo probe axis intact through RLinf loss preprocessing."""
    if logprob_type is not None:
        raise ValueError(
            "FPO requires algorithm.logprob_type=null to preserve the probe axis, "
            f"got {logprob_type!r}."
        )


def _per_action(tensor: torch.Tensor, batch_size: int, name: str) -> torch.Tensor:
    if tensor.shape not in ((batch_size,), (batch_size, 1)):
        raise ValueError(f"{name} must have one scalar per action, got {tensor.shape}")
    return tensor.reshape(batch_size, 1)


def compute_fpo_loss(
    logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    values: torch.Tensor,
    prev_values: torch.Tensor,
    returns: torch.Tensor,
    clip_ratio_low: float,
    clip_ratio_high: float,
    value_clip: float | None = None,
    huber_delta: float | None = None,
    loss_mask: torch.Tensor | None = None,
    loss_mask_ratio: torch.Tensor | None = None,
    critic_warmup: bool = False,
    task_type: str = "embodied",
    logprob_type: str | None = None,
    **kwargs,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute the clipped FPO surrogate and RLinf's GAE value loss.

    The actor's logprob slots carry negative conditional flow-matching losses,
    one per action and Monte Carlo probe. Each column must use the same action,
    noise and flow time under both policies. The authors' gridworld estimator
    clips each paired score difference before averaging over probes.
    """
    if task_type != "embodied":
        raise NotImplementedError(
            f"FPO supports task_type='embodied' only, got {task_type!r}."
        )
    validate_logprob_type(logprob_type)
    if value_clip is None or not (math.isfinite(value_clip) and value_clip >= 0):
        raise ValueError(f"FPO requires finite value_clip >= 0, got {value_clip!r}.")
    if huber_delta is None or not (math.isfinite(huber_delta) and huber_delta > 0):
        raise ValueError(f"FPO requires finite huber_delta > 0, got {huber_delta!r}.")
    if (
        logprobs.ndim != 2
        or logprobs.shape != old_logprobs.shape
        or not logprobs.numel()
    ):
        raise ValueError(
            "FPO requires matching, nonempty [batch, probes] score tensors, "
            f"got {tuple(logprobs.shape)} and {tuple(old_logprobs.shape)}."
        )
    if not 0 <= clip_ratio_low <= 1 or not (
        math.isfinite(clip_ratio_high) and clip_ratio_high >= 0
    ):
        raise ValueError(
            "FPO requires clip_ratio_low in [0, 1] and finite clip_ratio_high >= 0, "
            f"got {clip_ratio_low!r} and {clip_ratio_high!r}."
        )
    if kwargs.get("rollout_logprobs") is not None:
        raise ValueError(
            "FPO does not support rollout_logprobs for importance sampling correction."
        )
    if advantages is None or values is None or prev_values is None or returns is None:
        raise ValueError(
            "FPO requires GAE advantages, returns, values and prev_values."
        )

    batch_size = logprobs.shape[0]
    advantages = _per_action(advantages.detach(), batch_size, "advantages")
    if loss_mask is None:
        mask = torch.ones_like(advantages, dtype=torch.bool)
    else:
        mask = _per_action(loss_mask, batch_size, "loss_mask").bool()
    # Remove padded scores and targets before arithmetic, including NaN padding.
    score_dtype = torch.float64 if logprobs.dtype == torch.float64 else torch.float32
    current = logprobs.to(score_dtype).masked_fill(~mask, 0)
    previous = old_logprobs.detach().to(score_dtype).masked_fill(~mask, 0)
    advantages = advantages.to(score_dtype).masked_fill(~mask, 0)
    probe_deltas = (current - previous).clamp(
        -_PROBE_LOG_RATIO_CLIP, _PROBE_LOG_RATIO_CLIP
    )
    log_ratio = probe_deltas.mean(dim=-1, keepdim=True)
    ratio = log_ratio.exp()
    clipped_ratio = ratio.clamp(1.0 - clip_ratio_low, 1.0 + clip_ratio_high)
    surrogate = torch.minimum(ratio * advantages, clipped_ratio * advantages)

    if loss_mask_ratio is None:
        actor_loss = -masked_mean(surrogate, mask)
    else:
        # RLinf stores inverse trajectory weights here, including for the critic.
        loss_mask_ratio = _per_action(
            loss_mask_ratio, batch_size, "loss_mask_ratio"
        ).masked_fill(~mask, 1)
        actor_loss = -masked_mean_ratio(surrogate, mask, loss_mask_ratio)
    if critic_warmup:
        actor_loss = actor_loss.new_zeros(())
    critic_loss, metrics = compute_ppo_critic_loss(
        values=_per_action(values, batch_size, "values").masked_fill(~mask, 0),
        prev_values=_per_action(
            prev_values.detach(), batch_size, "prev_values"
        ).masked_fill(~mask, 0),
        returns=_per_action(returns.detach(), batch_size, "returns").masked_fill(
            ~mask, 0
        ),
        value_clip=value_clip,
        huber_delta=huber_delta,
        loss_mask=mask,
        loss_mask_ratio=loss_mask_ratio,
    )
    metrics.update(
        {
            "actor/policy_loss": actor_loss.detach(),
            "actor/fpo_ratio": masked_mean(ratio.detach(), mask),
            "actor/fpo_clip_fraction": masked_mean(
                (ratio != clipped_ratio).float(), mask
            ),
        }
    )
    return actor_loss + critic_loss, metrics
