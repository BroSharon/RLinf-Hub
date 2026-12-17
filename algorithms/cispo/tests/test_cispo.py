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
import os
from pathlib import Path

import pytest
import rlinf
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from rlinf.algorithms.registry import (
    LOSS_REGISTRY,
    calculate_adv_and_returns,
    policy_loss,
)
from rlinf.config import validate_fsdp_cfg, validate_reasoning_cfg
from rlinf.scheduler.cluster.utils import load_user_extension_module
from rlinf.utils.utils import get_loss_agg_func

PROJECT_DIR = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def load_cispo(monkeypatch):
    monkeypatch.syspath_prepend(str(PROJECT_DIR))
    monkeypatch.setenv("RLINF_EXT_MODULE", "cispo")
    load_user_extension_module()


def test_register_restores_loss_after_registry_reset(monkeypatch):
    from cispo import register

    monkeypatch.delitem(LOSS_REGISTRY, "cispo")
    register()
    register()
    logprobs = torch.tensor([[-2.0]])
    loss, _ = reasoning_loss(logprobs, logprobs, torch.ones(1, 1), logprobs < 0)
    assert loss.item() == pytest.approx(2.0)


def test_math_recipe_composes_with_rlinf(monkeypatch):
    if "RLINF_PATH" not in os.environ:
        monkeypatch.setenv("RLINF_PATH", str(Path(rlinf.__file__).resolve().parents[1]))
    with initialize_config_dir(
        version_base="1.1", config_dir=str(PROJECT_DIR / "configs")
    ):
        cfg = compose(
            config_name="cispo-math-fsdp",
            overrides=[
                r"cluster.component_placement={actor\,rollout\,reward:3}",
                "actor.model.model_path=model",
                "data.train_data_paths=[train.jsonl]",
            ],
        )
    OmegaConf.resolve(cfg)
    validate_reasoning_cfg(cfg)
    validate_fsdp_cfg(cfg.actor)
    assert cfg.cluster.component_placement == {"actor,rollout,reward": 3}
    assert cfg.runner.task_type == "reasoning"
    assert cfg.runner.max_steps == cfg.runner.save_interval == 8
    assert cfg.actor.training_backend == "fsdp"
    assert cfg.actor.fsdp_config.gradient_checkpointing
    assert cfg.rollout.rollout_backend == "vllm"
    assert cfg.rollout.gpu_memory_utilization == 0.4
    assert cfg.rollout.max_running_requests == (
        cfg.data.rollout_batch_size * cfg.algorithm.group_size
    )
    assert not cfg.rollout.enforce_eager  # The vLLM 0.8.5 weight sync uses CUDA graphs.
    assert not cfg.rollout.vllm.enable_flash_infer_sampler
    assert cfg.algorithm.entropy_op_type == "torch"
    assert cfg.algorithm.adv_type == "grpo"
    assert cfg.algorithm.loss_type == "cispo"
    assert cfg.algorithm.loss_agg_func == "token-mean"
    assert cfg.actor.tokenizer.tokenizer_model == "model"
    assert cfg.rollout.model.model_path == "model"
    assert cfg.algorithm.n_minibatches == 4
    assert cfg.actor.global_batch_size == cfg.actor.micro_batch_size == 2
    assert cfg.algorithm.sampling_params.max_new_tokens == 3584


def reasoning_loss(
    logprobs, old_logprobs, advantages, loss_mask, agg="token-mean", **kwargs
):
    return policy_loss(
        task_type="reasoning",
        loss_type="cispo",
        logprobs=logprobs,
        old_logprobs=old_logprobs,
        advantages=advantages,
        loss_mask=loss_mask,
        loss_agg_func=get_loss_agg_func(agg),
        clip_ratio_low=0.25,
        clip_ratio_high=0.5,
        **kwargs,
    )


@pytest.mark.parametrize(
    ("aggregation", "row_weights"),
    [
        ("token-mean", [1 / 3, 1 / 3]),
        ("seq-mean-token-mean", [1 / 4, 1 / 2]),
    ],
)
def test_clipped_weights_and_gradients(aggregation, row_weights):
    logprobs = torch.tensor([[-4.0, -3.0], [-2.0, -torch.inf]], requires_grad=True)
    ratios = torch.tensor([[0.25, 1.125], [3.0, 1.0]])
    old_logprobs = (logprobs.detach() - ratios.log()).requires_grad_()
    mask = torch.tensor([[True, True], [True, False]])
    advantages = torch.tensor([[-2.0, 3.0], [4.0, 9.0]])

    loss, metrics = reasoning_loss(
        logprobs, old_logprobs, advantages, mask, aggregation
    )
    # -advantage times the clipped weights (0.75, 1.125 and 1.5).
    expected_grad = torch.tensor([[1.5, -3.375], [-6.0, 0.0]])
    expected_grad *= torch.tensor(row_weights).unsqueeze(1)
    torch.testing.assert_close(loss, (expected_grad[mask] * logprobs[mask]).sum())
    assert float(metrics["actor/clip_fraction"]) == pytest.approx(2 / 3)
    loss.backward()
    torch.testing.assert_close(logprobs.grad, expected_grad)
    assert old_logprobs.grad is None


@pytest.mark.parametrize(
    ("bounds", "log_ratios", "expected_ratios"),
    [
        ({}, [-2.0, 2.0], [math.exp(-2), math.exp(2)]),
        ({"clip_log_ratio_min": 0.0}, [-100.0, 2.0], [1.0, math.exp(2)]),
        ({"clip_log_ratio_max": 0.0}, [-2.0, 100.0], [math.exp(-2), 1.0]),
        (
            {"clip_log_ratio_min": math.log(0.9), "clip_log_ratio_max": math.log(1.2)},
            [-100.0, 100.0],
            [0.9, 1.2],
        ),
    ],
)
def test_log_ratio_bounds_before_exp(bounds, log_ratios, expected_ratios):
    logprobs = torch.tensor([[-101.0, -1.0, -torch.inf]], requires_grad=True)
    offsets = torch.tensor([[*log_ratios, 0.0]])
    old_logprobs = (logprobs.detach() - offsets).requires_grad_()
    mask = torch.tensor([[True, True, False]])
    advantages = torch.tensor([[2.0, -2.0, 1.0]])

    loss, metrics = reasoning_loss(logprobs, old_logprobs, advantages, mask, **bounds)
    ratios = torch.tensor(expected_ratios)
    weights = ratios.clamp(0.75, 1.5)
    assert float(metrics["actor/ratio"]) == pytest.approx(ratios.mean().item())
    assert float(metrics["actor/clipped_ratio"]) == pytest.approx(weights.mean().item())
    assert torch.isfinite(loss)
    loss.backward()
    expected_grad = torch.tensor([[-weights[0], weights[1], 0.0]])
    torch.testing.assert_close(logprobs.grad, expected_grad)
    assert old_logprobs.grad is None


def test_empty_response_mask_has_zero_loss_and_gradients():
    logprobs = torch.full((2, 3), -1.0, requires_grad=True)
    loss, metrics = reasoning_loss(
        logprobs,
        logprobs.detach(),
        torch.ones_like(logprobs),
        torch.zeros_like(logprobs, dtype=torch.bool),
    )
    assert loss.item() == 0.0
    assert all(
        torch.isfinite(torch.as_tensor(value)).all() for value in metrics.values()
    )
    loss.backward()
    torch.testing.assert_close(logprobs.grad, torch.zeros_like(logprobs))


def test_grpo_rewards_drive_a_policy_update():
    logits = torch.nn.Parameter(torch.zeros(2))
    optimizer = torch.optim.SGD([logits], lr=0.1)
    tokens = torch.tensor([[0, 0], [1, 1]])
    mask = torch.ones_like(tokens, dtype=torch.bool)
    advantages, _ = calculate_adv_and_returns(
        task_type="reasoning",
        adv_type="grpo",
        rewards=torch.tensor([1.0, 0.0]),
        loss_mask=mask,
        group_size=2,
    )
    logprobs = logits.log_softmax(dim=-1)[tokens]
    old_logprobs = logprobs.detach()

    loss, _ = reasoning_loss(logprobs, old_logprobs, advantages, mask)
    loss.backward()
    optimizer.step()

    updated_logprobs = logits.detach().log_softmax(dim=-1)[tokens]
    assert (updated_logprobs[0] > old_logprobs[0]).all()
    assert (updated_logprobs[1] < old_logprobs[1]).all()


def test_unsupported_task_type_raises():
    tensor = torch.zeros(1, 1)
    with pytest.raises(NotImplementedError, match="task_type='reasoning'"):
        policy_loss(
            task_type="embodied",
            loss_type="cispo",
            logprobs=tensor,
            old_logprobs=tensor,
            advantages=tensor,
            clip_ratio_low=0.25,
            clip_ratio_high=0.5,
            loss_mask=torch.ones_like(tensor, dtype=torch.bool),
            loss_agg_func=get_loss_agg_func("token-mean"),
        )
