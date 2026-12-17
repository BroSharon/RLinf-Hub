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


def register() -> None:
    """Register the GSPO-token reasoning loss in the current RLinf registry."""
    from omegaconf import DictConfig, OmegaConf
    from rlinf.algorithms.registry import LOSS_REGISTRY, register_policy_loss
    from rlinf.utils.utils import sequence_masked_mean

    from .loss import compute_gspo_token_loss

    if "gspo_token" in LOSS_REGISTRY:
        return

    @register_policy_loss("gspo_token")
    def gspo_token_loss(
        *,
        algorithm_cfg,
        loss_agg_func=None,
        task_type="reasoning",
        loss_mask_ratio=None,
        critic_warmup=False,
        **kwargs,
    ):
        if task_type != "reasoning":
            raise NotImplementedError(
                f"GSPO-token supports task_type='reasoning' only, got {task_type!r}"
            )
        if loss_mask_ratio is not None:
            raise NotImplementedError("GSPO-token does not support loss_mask_ratio")
        if critic_warmup:
            raise NotImplementedError("GSPO-token does not support critic_warmup")
        # The algorithm config can also be a standalone DictConfig with no parent.
        if isinstance(algorithm_cfg, DictConfig) and OmegaConf.select(
            algorithm_cfg._get_root(), "runner.enable_dynamic_batch_size"
        ):
            raise ValueError(
                "GSPO-token requires runner.enable_dynamic_batch_size=false, got true"
            )
        if algorithm_cfg.get("use_valid_token_scale", False):
            raise ValueError(
                "GSPO-token requires algorithm.use_valid_token_scale=false, got true"
            )
        agg_name = algorithm_cfg.get("loss_agg_func")
        if not isinstance(agg_name, str) or agg_name.lower() != "seq-mean-token-mean":
            raise ValueError(
                "GSPO-token requires algorithm.loss_agg_func='seq-mean-token-mean', "
                f"got {agg_name!r}"
            )
        if not callable(loss_agg_func):
            raise TypeError(f"Expected a callable loss_agg_func, got {loss_agg_func!r}")
        return compute_gspo_token_loss(
            **kwargs, sequence_mean=sequence_masked_mean, loss_agg_func=loss_agg_func
        )
