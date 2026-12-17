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

import os
from pathlib import Path

import pytest
import rlinf
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from rlinf.algorithms.registry import get_policy_loss
from rlinf.config import validate_fsdp_cfg, validate_reasoning_cfg
from rlinf.scheduler.cluster.utils import load_user_extension_module


@pytest.mark.parametrize("micro_batch_size", [1, 2, 4])
def test_gspo_token_math_fsdp_config(monkeypatch, tmp_path, micro_batch_size):
    # GPU runs supply local snapshots. Config validation only needs their paths.
    model_path = str(tmp_path / "DeepSeek-R1-Distill-Qwen-1.5B")
    train_path = str(tmp_path / "AReaL-boba-106k.jsonl")
    rlinf_path = os.environ.get("RLINF_PATH", Path(rlinf.__file__).resolve().parents[1])
    monkeypatch.setenv("RLINF_PATH", Path(rlinf_path).resolve().as_posix())
    monkeypatch.setenv("GSPO_MODEL_PATH", model_path)
    monkeypatch.setenv("GSPO_TRAIN_JSONL", train_path)
    monkeypatch.setenv("RLINF_EXT_MODULE", "gspo_token")

    config_dir = Path(__file__).resolve().parents[1] / "configs"
    with initialize_config_dir(version_base="1.1", config_dir=str(config_dir)):
        overrides = []
        if micro_batch_size != 1:
            overrides.append(
                f"algorithm.training_batch_size_per_gpu={micro_batch_size}"
            )
        cfg = compose(config_name="gspo-token-math-fsdp", overrides=overrides)
    OmegaConf.resolve(cfg)
    load_user_extension_module()
    validate_reasoning_cfg(cfg)
    validate_fsdp_cfg(cfg.actor)

    assert cfg.algorithm.loss_type == "gspo_token"
    assert (
        get_policy_loss(cfg.algorithm.loss_type).__module__.split(".")[0]
        == "gspo_token"
    )
    assert cfg.algorithm.adv_type == "grpo"
    assert cfg.algorithm.loss_agg_func == "seq-mean-token-mean"
    assert cfg.algorithm.clip_ratio_low == 0.0003
    assert cfg.algorithm.clip_ratio_high == 0.0004
    assert cfg.algorithm.clip_ratio_c is None
    assert not cfg.algorithm.importance_sampling_fix

    assert cfg.data.rollout_batch_size == 16
    assert cfg.algorithm.group_size == 8
    assert cfg.algorithm.n_minibatches == 2
    assert cfg.actor.global_batch_size == 64
    assert cfg.actor.micro_batch_size == micro_batch_size
    assert cfg.algorithm.logprob_forward_micro_batch_size == micro_batch_size
    assert not cfg.runner.enable_dynamic_batch_size
    assert not cfg.algorithm.use_valid_token_scale
    assert cfg.cluster.component_placement["actor,rollout,reward"] == "all"
    assert cfg.rollout.tensor_parallel_size == 1
    assert cfg.rollout.rollout_backend == "sglang"
    assert cfg.actor.training_backend == "fsdp"
    assert cfg.actor.model.precision == "fp32"
    assert (
        cfg.actor.fsdp_config.mixed_precision.param_dtype
        == cfg.rollout.model.precision
        == "bf16"
    )
    assert not cfg.actor.fsdp_config.amp_autocast.enabled
    assert not cfg.actor.fsdp_config.grad_scaler.enabled
    assert cfg.actor.fsdp_config.gradient_checkpointing
    assert cfg.actor.optim.lr == cfg.actor.optim.min_lr == 1.0e-6
    assert cfg.actor.optim.weight_decay == 0.0
    assert cfg.actor.optim.lr_scheduler == "constant"
    assert cfg.actor.optim.lr_warmup_steps == 0

    assert cfg.rollout.model.model_path == cfg.actor.model.model_path == model_path
    assert (
        cfg.actor.tokenizer.tokenizer_model
        == cfg.reward.tokenizer.tokenizer_model
        == model_path
    )
    assert list(cfg.data.train_data_paths) == [train_path]
    assert not cfg.data.apply_chat_template
    assert cfg.data.val_data_paths is None and cfg.runner.val_check_interval < 0
    assert cfg.runner.max_steps == 2 and cfg.runner.save_interval == 1
    assert cfg.runner.seq_length == 18432
    assert cfg.data.max_prompt_length == 1024
    assert cfg.algorithm.kl_beta == 0.0
    sampling = cfg.algorithm.sampling_params
    assert sampling.max_new_tokens == 17408
    assert sampling.temperature == sampling.top_p == sampling.repetition_penalty == 1.0
    assert sampling.top_k == 1000000
