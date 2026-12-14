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

"""Leave-one-out baselines and sequence-level on-policy REINFORCE."""

from collections.abc import Callable, Mapping
from typing import Any

import torch
from omegaconf import DictConfig, OmegaConf
from rlinf.utils.utils import sequence_masked_sum


def _check_on_policy(cfg: Mapping[str, Any]) -> None:
    """Check the RLOO settings the standard actor forwards to its advantage hook."""
    expected = {
        "adv_type": "rloo",
        "loss_type": "rloo",
        "loss_agg_func": "rloo-completion-mean",
        "n_minibatches": 1,
        "normalize_advantages": False,
        "use_valid_token_scale": False,
        "kl_beta": 0.0,
        "entropy_bonus": 0.0,
    }
    for key, value in expected.items():
        if cfg.get(key) != value:
            raise ValueError(f"RLOO requires algorithm.{key}={value!r}.")
    batches = cfg.get("max_num_gen_batches", 1)
    if type(batches) is not int or batches != 1:
        raise ValueError("RLOO requires algorithm.max_num_gen_batches=1.")
    down_sampling = cfg.get("down_sampling", {})
    if not isinstance(down_sampling, Mapping) or down_sampling.get(
        "do_down_sampling", False
    ):
        raise ValueError("RLOO requires complete, unfiltered prompt groups.")
    if isinstance(cfg, DictConfig):
        if OmegaConf.select(cfg, "..runner.enable_dynamic_batch_size"):
            raise ValueError("RLOO requires runner.enable_dynamic_batch_size=false.")
        if OmegaConf.select(cfg, "..rollout.sampling_params") is not None:
            raise ValueError(
                "Set sampling options in algorithm.sampling_params for RLOO."
            )
    sampling = cfg["sampling_params"]
    for key, value in {
        "do_sample": True,
        "temperature": 1.0,
        "top_k": 1000000,
        "top_p": 1.0,
        "repetition_penalty": 1.0,
        "min_new_tokens": 0,
    }.items():
        if sampling.get(key) != value:
            raise ValueError(
                f"RLOO requires algorithm.sampling_params.{key}={value!r}."
            )


def completion_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Take the mean sequence sum across every sampled completion, including empty ones."""
    return sequence_masked_sum(values, mask).mean()


@torch.no_grad()
def compute_advantages(
    rewards: torch.Tensor,
    loss_mask: torch.Tensor,
    group_size: int,
    algorithm_cfg: Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> tuple[torch.Tensor, None]:
    """Subtract the other completions' mean reward; return [T, B] advantages."""
    if algorithm_cfg is not None:
        _check_on_policy(algorithm_cfg)
    if loss_mask.ndim != 2 or loss_mask.dtype != torch.bool:
        raise ValueError("Expected a boolean [T, B] loss_mask.")
    if rewards.ndim != 1 or rewards.numel() != loss_mask.shape[1]:
        raise ValueError("Expected one scalar reward per completion in loss_mask.")
    if group_size < 2 or rewards.numel() == 0 or rewards.numel() % group_size:
        raise ValueError("Expected a nonempty batch divisible by group_size >= 2.")
    if loss_mask.shape[0] == 0 or rewards.device != loss_mask.device:
        raise ValueError("Expected a positive response width and matching devices.")
    grouped = rewards.float().reshape(-1, group_size)
    centered = grouped - grouped.mean(dim=1, keepdim=True)
    advantages = (centered * (group_size / (group_size - 1))).reshape(1, -1)
    return torch.where(loss_mask, advantages, 0.0), None


def compute_policy_loss(
    logprobs: torch.Tensor,
    advantages: torch.Tensor,
    loss_mask: torch.Tensor,
    loss_agg_func: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    task_type: str = "reasoning",
    **kwargs: Any,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Average sequence log likelihoods weighted by leave-one-out advantages.

    Inputs have shape [B, T]. Each completion receives its scalar leave-one-out
    advantage on valid tokens. Padding contributes zero, including empty rows.
    The advantage hook checks that each newly generated batch drives one update.
    """
    if task_type != "reasoning":
        raise NotImplementedError("RLOO supports single-turn reasoning only.")
    if logprobs.ndim != 2 or logprobs.numel() == 0:
        raise ValueError("Expected nonempty dense [B, T] logprobs.")
    if advantages.shape != logprobs.shape or loss_mask.shape != logprobs.shape:
        raise ValueError("Expected logprobs, advantages, and mask with equal shapes.")
    if loss_mask.dtype != torch.bool:
        raise ValueError("Expected a boolean loss_mask.")
    if kwargs.get("loss_mask_ratio") is not None:
        raise NotImplementedError("RLOO requires uniform completion weights.")
    # Clear invalid advantages before multiplying so padded gradients are finite.
    token_loss = -logprobs * advantages.detach().masked_fill(~loss_mask, 0.0)
    loss = loss_agg_func(token_loss, loss_mask)
    return loss, {
        "actor/policy_loss": loss.detach(),
        "actor/policy_loss_abs": sequence_masked_sum(token_loss.detach(), loss_mask)
        .abs()
        .mean(),
    }
