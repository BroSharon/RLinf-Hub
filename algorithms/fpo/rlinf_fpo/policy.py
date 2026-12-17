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
from typing import Any

import torch
from omegaconf import DictConfig
from rlinf.models.embodiment.base_policy import BasePolicy, ForwardType
from rlinf.models.embodiment.modules.value_head import ValueHead
from torch import Tensor, nn


class FPOPolicy(nn.Module, BasePolicy):
    """State-conditioned Euler flow and value head for one continuous action."""

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__()
        self.obs_dim = cfg.obs_dim
        self.action_dim = cfg.action_dim
        self.num_action_chunks = cfg.num_action_chunks
        self.num_flow_steps = cfg.get("num_flow_steps", 8)
        self.num_cfm_samples = cfg.get("num_cfm_samples", 8)
        hidden_dim = cfg.get("hidden_dim", 64)
        if self.num_action_chunks != 1:
            raise ValueError(
                f"FPO requires num_action_chunks=1, got {self.num_action_chunks!r}."
            )
        add_value_head = cfg.get("add_value_head", True)
        if add_value_head is not True:
            raise ValueError(
                f"FPO requires add_value_head=True, got {add_value_head!r}."
            )
        for name, value in (
            ("obs_dim", self.obs_dim),
            ("action_dim", self.action_dim),
            ("hidden_dim", hidden_dim),
            ("num_flow_steps", self.num_flow_steps),
            ("num_cfm_samples", self.num_cfm_samples),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(
                    f"Expected a positive integer for {name}, got {value!r}."
                )

        low = torch.as_tensor(cfg.get("action_low", -1.0), dtype=torch.float32)
        high = torch.as_tensor(cfg.get("action_high", 1.0), dtype=torch.float32)
        for name, bound in (("action_low", low), ("action_high", high)):
            if bound.ndim != 0 and bound.shape != (self.action_dim,):
                raise ValueError(
                    f"Expected {name} to be a scalar or vector of length "
                    f"{self.action_dim}, got shape {tuple(bound.shape)}."
                )
        if not (low.isfinite().all() and high.isfinite().all() and (low < high).all()):
            raise ValueError(
                "Expected finite action bounds with action_low < action_high, "
                f"got action_low={low.tolist()} and action_high={high.tolist()}."
            )
        self.register_buffer("action_scale", (high - low) / 2)
        self.register_buffer("action_bias", (high + low) / 2)

        self.velocity = nn.Sequential(
            nn.Linear(self.obs_dim + self.action_dim + 1, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, self.action_dim),
        )
        self.value_head = ValueHead(
            input_dim=self.obs_dim,
            hidden_sizes=(hidden_dim, hidden_dim),
            activation="tanh",
        )

    def _states(self, env_obs: dict[str, Any]) -> Tensor:
        states = torch.as_tensor(
            env_obs["states"],
            device=self.action_scale.device,
            dtype=self.action_scale.dtype,
        )
        if states.ndim != 2 or states.shape[-1] != self.obs_dim:
            raise ValueError(
                f"Expected states shaped [batch, {self.obs_dim}], got {tuple(states.shape)}."
            )
        return states.detach()

    def _cfm_scores(self, inputs: dict[str, Tensor]) -> Tensor:
        # Both policies score the same unclipped action and independent (time, noise) probes.
        action = inputs["raw_action"][:, None, :]
        noise = inputs["cfm_noise"]
        t = inputs["cfm_t"]
        noisy_action = torch.lerp(noise, action, t)
        states = inputs["states"][:, None, :].expand(-1, noise.shape[1], -1)
        predicted = self.velocity(torch.cat((states, noisy_action, t), dim=-1))
        residual = predicted.float() - (action.float() - noise.float())
        return -residual.square().mean(dim=-1)

    @torch.no_grad()
    def predict_value_batch(self, env_obs: dict[str, Any]) -> Tensor:
        """Bootstrap GAE directly from observations without sampling actions."""
        return self.value_head(self._states(env_obs)).float()

    @torch.no_grad()
    def predict_action_batch(
        self,
        env_obs: dict[str, Any],
        do_sample: bool = True,
        temperature: float = 1.0,
        mode: str | None = None,
        **kwargs: Any,
    ) -> tuple[Tensor, dict[str, Any]]:
        """Sample at unit temperature or use zero initial noise for evaluation.

        The HF worker omits mode for custom policies. It passes do_sample=False
        with a nonpositive temperature for evaluation and 1.0 for training.
        """
        if mode not in (None, "train", "eval"):
            raise ValueError(f"Expected mode='train', 'eval' or None, got {mode!r}.")
        is_eval = mode == "eval" or (
            mode is None and not do_sample and temperature <= 0
        )
        if not math.isfinite(temperature) or (
            temperature != 1.0 and not (is_eval and temperature <= 0)
        ):
            raise ValueError(
                "FPO requires temperature=1.0 for training or a nonpositive "
                f"temperature for deterministic evaluation, got {temperature!r}."
            )
        states = self._states(env_obs)
        batch = states.shape[0]
        shape = (batch, self.action_dim)
        action = (
            states.new_empty(shape).normal_()
            if do_sample and not is_eval
            else states.new_zeros(shape)
        )
        for step in range(self.num_flow_steps):
            t = states.new_full((batch, 1), step / self.num_flow_steps)
            action = (
                action
                + self.velocity(torch.cat((states, action, t), dim=-1))
                / self.num_flow_steps
            )
        env_action = self.action_bias + self.action_scale * action.clamp(-1, 1)
        actions = env_action[:, None, :]
        if is_eval:
            return actions, {}

        probes = (batch, self.num_cfm_samples)
        inputs = {
            "states": states,
            "raw_action": action,
            "action": env_action,
            "cfm_noise": states.new_empty((*probes, self.action_dim)).normal_(),
            "cfm_t": states.new_empty((*probes, 1)).uniform_(),
        }
        return actions, {
            "prev_logprobs": self._cfm_scores(inputs),
            "prev_values": self.value_head(states).float(),
            "forward_inputs": inputs,
        }

    def forward(
        self, forward_type: ForwardType = ForwardType.DEFAULT, **kwargs: Any
    ) -> dict[str, Tensor]:
        """Dispatch RLinf's default actor pass for paired flow scoring."""
        if forward_type != ForwardType.DEFAULT:
            raise NotImplementedError(
                f"FPO supports ForwardType.DEFAULT only, got {forward_type!r}."
            )
        return self.default_forward(**kwargs)

    def default_forward(
        self,
        forward_inputs: dict[str, Tensor],
        compute_logprobs: bool = True,
        compute_values: bool = True,
        compute_entropy: bool = False,
        **kwargs: Any,
    ) -> dict[str, Tensor]:
        """Recompute paired negative CFM errors and critic values for RLinf."""
        if compute_entropy:
            raise NotImplementedError(
                "FPO does not estimate policy entropy. Set entropy_bonus=0 and log_entropy_metrics=False."
            )
        output = {}
        if compute_logprobs:
            output["logprobs"] = self._cfm_scores(forward_inputs)
        if compute_values:
            output["values"] = self.value_head(forward_inputs["states"]).float()
        return output


def build_fpo_policy(
    cfg: DictConfig, torch_dtype: torch.dtype | None = None
) -> FPOPolicy:
    """Build the same policy for the rollout worker and the FSDP actor."""
    return FPOPolicy(cfg).to(dtype=torch_dtype)
