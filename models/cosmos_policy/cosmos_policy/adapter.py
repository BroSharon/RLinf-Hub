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

"""RLinf model adapter for the official Cosmos Policy inference path."""

from pathlib import Path
from typing import Any

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from rlinf.config import torch_dtype_from_precision
from rlinf.models.embodiment.base_policy import BasePolicy, ForwardType

from .observation import to_cosmos_observation


class CosmosPolicyAdapter(BasePolicy, torch.nn.Module):
    """Inference-only adapter; SFT and PPO/GRPO are explicit unsupported paths."""

    def __init__(self, cfg: DictConfig, torch_dtype: torch.dtype | None = None) -> None:
        super().__init__()
        if torch_dtype is None:
            torch_dtype = torch_dtype_from_precision(cfg.get("precision"))
        if torch_dtype not in (None, torch.bfloat16):
            raise ValueError(
                f"Cosmos Policy LIBERO inference requires BF16, got {torch_dtype}. "
                "Set precision: bf16."
            )

        import sys

        # The upstream module registers these arithmetic resolvers on import.
        # Its variadic subtraction also supports RLinf's two-argument form.
        if "cosmos_policy._src.imaginaire.lazy_config.lazy" not in sys.modules:
            for resolver in ("add", "subtract"):
                OmegaConf.clear_resolver(resolver)

        from cosmos_policy.experiments.robot.cosmos_utils import (
            get_action,
            get_model,
            init_t5_text_embeddings_cache,
            load_dataset_stats,
        )

        # RLinf and the official loader use different checkpoint/config names.
        policy_options = OmegaConf.to_container(cfg, resolve=True)
        checkpoint_path = Path(policy_options.pop("model_path")).expanduser()
        # RLinf resolves HF repo IDs to snapshot directories before this builder.
        if checkpoint_path.is_dir():
            checkpoints = sorted(
                path for path in checkpoint_path.glob("*.pt") if path.is_file()
            )
            if not checkpoints:
                raise FileNotFoundError(
                    f"No .pt checkpoint found in model directory: {checkpoint_path}"
                )
            if len(checkpoints) > 1:
                raise ValueError(
                    f"Multiple .pt checkpoints found in {checkpoint_path}: "
                    f"{[path.name for path in checkpoints]}. "
                    "Set model_path to the checkpoint file."
                )
            checkpoint_path = checkpoints[0]
        policy_options["ckpt_path"] = str(checkpoint_path)
        policy_options["config"] = policy_options.pop("config_name")
        self.policy_config: DictConfig = OmegaConf.create(policy_options)
        if self.policy_config.suite != "libero":
            raise NotImplementedError(
                f"Cosmos Policy observation mapping does not support suite "
                f"{self.policy_config.suite!r}"
            )

        self._get_action = get_action
        # Omit absent optional arguments so the upstream function supplies defaults.
        self.sampling_kwargs = {
            name: self.policy_config[name]
            for name in ("seed", "randomize_seed", "num_denoising_steps_action")
            if name in self.policy_config
        }
        self.dataset_stats = load_dataset_stats(self.policy_config.dataset_stats_path)
        self.policy, self.cosmos_config = get_model(self.policy_config)
        self.policy.eval()
        init_t5_text_embeddings_cache(self.policy_config.t5_text_embeddings_path)

        self.chunk_size = int(self.policy_config.chunk_size)
        self.action_dim = int(self.policy_config.action_dim)

    def default_forward(self, **kwargs: Any) -> dict[str, Any]:
        raise NotImplementedError(
            "Cosmos Policy inference adapter has no PPO/GRPO replay"
        )

    def forward(
        self, forward_type: ForwardType = ForwardType.DEFAULT, **kwargs: Any
    ) -> dict[str, Any]:
        if forward_type == ForwardType.DEFAULT:
            return self.default_forward(**kwargs)
        raise NotImplementedError(
            f"Unsupported Cosmos Policy forward type: {forward_type}"
        )

    @torch.inference_mode()
    def predict_action_batch(
        self,
        env_obs: dict[str, Any],
        mode: str = "eval",
        calculate_logprobs: bool = False,
        calculate_values: bool = False,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        if calculate_logprobs or calculate_values:
            raise NotImplementedError(
                "Cosmos Policy does not expose logprobs or values"
            )
        states = env_obs["states"]
        if states.ndim != 2 or states.shape[0] == 0:
            raise ValueError("Expected a non-empty states batch with shape [B, D]")
        batch_size = states.shape[0]
        if len(env_obs["task_descriptions"]) != batch_size:
            raise ValueError("Task descriptions must match the observation batch size")
        for key in ("main_images", "wrist_images"):
            if env_obs[key].shape[0] != batch_size:
                raise ValueError(f"{key} must match the observation batch size")

        # The upstream sampler handles one observation. Preserve RLinf's batch
        # order while bounding GPU memory to one sampler invocation at a time.
        chunks = []
        for index in range(batch_size):
            observation = {
                "states": states[index : index + 1],
                "main_images": env_obs["main_images"][index : index + 1],
                "wrist_images": env_obs["wrist_images"][index : index + 1],
                "task_descriptions": [env_obs["task_descriptions"][index]],
            }
            chunks.append(self._predict_action_chunk(observation))
        action_chunk = torch.stack(chunks)
        return action_chunk, {
            "prev_logprobs": None,
            "prev_values": None,
            "forward_inputs": {"action": action_chunk.flatten(1)},
        }

    def _predict_action_chunk(self, env_obs: dict[str, Any]) -> torch.Tensor:
        """Predict and validate one action chunk."""
        observation = to_cosmos_observation(
            env_obs, flip_images=self.policy_config.flip_images
        )
        result = self._get_action(
            self.policy_config,
            self.policy,
            self.dataset_stats,
            observation,
            observation["task_description"],
            generate_future_state_and_value_in_parallel=False,
            **self.sampling_kwargs,
        )
        actions = torch.as_tensor(
            np.asarray(result["actions"]), dtype=torch.float32, device="cpu"
        )
        expected = (self.chunk_size, self.action_dim)
        if tuple(actions.shape) != expected:
            raise ValueError(
                f"Expected Cosmos action chunk {expected}, got {tuple(actions.shape)}"
            )
        if not torch.isfinite(actions).all():
            raise ValueError("Cosmos Policy returned a non-finite action chunk")
        return actions.contiguous()


def build_cosmos_policy(
    cfg: DictConfig, torch_dtype: torch.dtype | None = None
) -> CosmosPolicyAdapter:
    """Build the official Cosmos Policy inference adapter."""
    return CosmosPolicyAdapter(cfg, torch_dtype)
