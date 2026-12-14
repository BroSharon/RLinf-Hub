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

"""Formula, gradient, registry, and configuration checks using real RLinf."""

import os
from pathlib import Path

import pytest
import torch
from dr_grpo import register
from dr_grpo.objective import compute_advantages
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf, open_dict
from rlinf.algorithms.registry import (
    calculate_adv_and_returns,
    get_adv_and_returns,
    get_advantage_spec,
    get_loss_agg_func,
    get_policy_loss,
    policy_loss,
)

PROJECT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def registered() -> None:
    register()


def objective(
    logprobs: torch.Tensor,
    advantages: torch.Tensor,
    mask: torch.Tensor,
    old_logprobs: torch.Tensor | None = None,
):
    return policy_loss(
        task_type="reasoning",
        loss_type="actor",
        loss_agg_func=get_loss_agg_func("dr_grpo_fixed_length"),
        logprobs=logprobs,
        old_logprobs=torch.zeros_like(logprobs)
        if old_logprobs is None
        else old_logprobs,
        advantages=advantages,
        loss_mask=mask,
        clip_ratio_low=0.2,
        clip_ratio_high=0.2,
    )[0]


def reference_loss(
    logprobs: torch.Tensor, advantages: torch.Tensor, mask: torch.Tensor
):
    total = logprobs.sum() * 0.0
    for row in range(logprobs.shape[0]):
        for token in range(logprobs.shape[1]):
            if mask[row, token]:
                ratio = logprobs[row, token].exp()
                unclipped = ratio * advantages[row, token]
                clipped = ratio.clamp(0.8, 1.2) * advantages[row, token]
                total = total - torch.minimum(unclipped, clipped)
    return total / logprobs.shape[0] / logprobs.shape[1]


def test_registration_is_idempotent_and_preserves_core() -> None:
    original_grpo = get_adv_and_returns("grpo")
    original_actor = get_policy_loss("actor")
    register()
    register()
    assert get_adv_and_returns("dr_grpo").__wrapped__ is compute_advantages
    assert get_advantage_spec("dr_grpo").requires_group_baseline
    assert callable(get_loss_agg_func("dr_grpo_fixed_length"))
    assert get_adv_and_returns("grpo") is original_grpo
    assert get_policy_loss("actor") is original_actor


def test_group_centering_preserves_reward_scale() -> None:
    rewards = torch.tensor([0.0, 2.0, 10.0, 14.0])
    mask = torch.tensor([[True] * 4, [True, False, True, False]])
    advantages, returns = get_adv_and_returns("dr_grpo")(
        rewards=rewards, loss_mask=mask, group_size=2
    )
    expected = torch.tensor([[-1.0, 1.0, -2.0, 2.0], [-1.0, 0.0, -2.0, 0.0]])
    torch.testing.assert_close(advantages, expected)
    assert returns is None
    assert advantages.dtype == torch.float32


def test_constant_rewards_and_empty_masks_are_finite() -> None:
    for mask in (
        torch.ones(3, 4, dtype=torch.bool),
        torch.zeros(3, 4, dtype=torch.bool),
    ):
        advantages, _ = compute_advantages(torch.ones(4), mask, 2)
        assert torch.equal(advantages, torch.zeros(3, 4))


def test_half_precision_rewards_are_centered_in_fp32() -> None:
    rewards = torch.tensor([60000.0, 59968.0] * 2, dtype=torch.float16)
    advantages, _ = compute_advantages(rewards, torch.ones(2, 4, dtype=torch.bool), 4)
    torch.testing.assert_close(advantages[0], torch.tensor([16.0, -16.0] * 2))


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_loss_and_gradients_match_scalar_reference(seed: int) -> None:
    generator = torch.Generator().manual_seed(seed)
    logprobs = (torch.randn(6, 9, generator=generator) * 0.4).requires_grad_()
    advantages = torch.randn(6, 9, generator=generator)
    mask = torch.rand(6, 9, generator=generator) > 0.4
    actual = objective(logprobs, advantages, mask)
    expected = reference_loss(logprobs, advantages, mask)
    torch.testing.assert_close(actual, expected)
    actual_grad = torch.autograd.grad(actual, logprobs, retain_graph=True)[0]
    expected_grad = torch.autograd.grad(expected, logprobs)[0]
    torch.testing.assert_close(actual_grad, expected_grad)
    assert torch.equal(actual_grad[~mask], torch.zeros_like(actual_grad[~mask]))


def test_clipping_uses_old_policy_logprobs() -> None:
    old_logprobs = torch.tensor([[-1.0, -2.0, -3.0, -4.0], [-2.0, -3.0, -4.0, -1.0]])
    ratios = torch.tensor([[1.5, 0.5, 1.1, 1.0], [0.5, 1.5, 0.9, 1.0]])
    logprobs = (old_logprobs + ratios.log()).requires_grad_()
    advantages = torch.tensor([[1.0] * 4, [-1.0] * 4])
    mask = torch.tensor([[True, True, True, False]] * 2)

    loss = objective(logprobs, advantages, mask, old_logprobs)
    # The first token in each row clips at 1.2 or 0.8. Padding still counts in B * L_max.
    expected_loss = -(1.2 + 0.5 + 1.1 - 0.8 - 1.5 - 0.9) / 8
    expected_grad = torch.tensor([[0.0, -0.5, -1.1, 0.0], [0.0, 1.5, 0.9, 0.0]]) / 8
    torch.testing.assert_close(loss, torch.tensor(expected_loss))
    torch.testing.assert_close(torch.autograd.grad(loss, logprobs)[0], expected_grad)


def test_response_lengths_do_not_change_per_token_weight() -> None:
    logprobs = torch.zeros(2, 8, requires_grad=True)
    mask = torch.tensor(
        [[True, False, False, False, False, False, False, False], [True] * 8]
    )
    loss = objective(logprobs, torch.ones_like(logprobs), mask)
    loss.backward()
    torch.testing.assert_close(loss, torch.tensor(-9.0 / 16.0))
    torch.testing.assert_close(logprobs.grad[mask], torch.full((9,), -1.0 / 16.0))


def test_empty_completion_still_counts_in_denominator() -> None:
    logprobs = torch.zeros(2, 3, requires_grad=True)
    mask = torch.tensor([[False] * 3, [True] * 3])
    loss = objective(logprobs, torch.ones_like(logprobs), mask)
    torch.testing.assert_close(loss, torch.tensor(-0.5))


def test_all_masked_loss_has_zero_gradients() -> None:
    logprobs = torch.zeros(2, 3, requires_grad=True)
    loss = objective(
        logprobs, torch.ones_like(logprobs), torch.zeros(2, 3, dtype=torch.bool)
    )
    loss.backward()
    assert loss.item() == 0.0
    assert torch.equal(logprobs.grad, torch.zeros_like(logprobs))


def test_uniform_microbatch_and_rank_averages_match_full_batch() -> None:
    generator = torch.Generator().manual_seed(7)
    logprobs = (torch.randn(8, 6, generator=generator) * 0.3).requires_grad_()
    advantages = torch.randn(8, 6, generator=generator)
    mask = torch.rand(8, 6, generator=generator) > 0.4
    full = objective(logprobs, advantages, mask)
    # Two ranks, each accumulating two equally sized microbatches, then averaging.
    split = (
        sum(
            objective(logprobs[i : i + 2], advantages[i : i + 2], mask[i : i + 2])
            for i in range(0, 8, 2)
        )
        / 4
    )
    torch.testing.assert_close(full, split)
    full_grad = torch.autograd.grad(full, logprobs, retain_graph=True)[0]
    torch.testing.assert_close(full_grad, torch.autograd.grad(split, logprobs)[0])


@pytest.mark.parametrize("group_size", [0, 1, 3])
def test_invalid_prompt_groups_are_rejected(group_size: int) -> None:
    with pytest.raises(ValueError, match="group_size"):
        compute_advantages(
            torch.ones(4), torch.ones(2, 4, dtype=torch.bool), group_size
        )


def test_invalid_reward_and_mask_shapes_are_rejected() -> None:
    with pytest.raises(ValueError, match="one scalar reward"):
        compute_advantages(torch.ones(2, 2), torch.ones(3, 4, dtype=torch.bool), 2)
    with pytest.raises(ValueError, match="boolean"):
        compute_advantages(torch.ones(4), torch.ones(3, 4), 2)


def load_config():
    with initialize_config_dir(config_dir=str(PROJECT / "configs"), version_base="1.1"):
        return compose(config_name="qwen2.5-1.5b-dr-grpo")


def test_hydra_config_composes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DR_GRPO_MODEL_PATH", "/tmp/dr-grpo-model")
    monkeypatch.setenv("DR_GRPO_TRAIN_DATA", "/tmp/dr-grpo-train.jsonl")
    cfg = load_config()
    assert cfg.algorithm.adv_type == "dr_grpo"
    assert cfg.algorithm.loss_agg_func == "dr_grpo_fixed_length"
    assert cfg.algorithm.loss_type == "actor"
    assert cfg.algorithm.normalize_advantages is False
    assert cfg.algorithm.clip_ratio_c is None
    assert cfg.algorithm.use_valid_token_scale is False
    assert cfg.runner.enable_dynamic_batch_size is False
    assert cfg.actor.model.variable_seq_lengths is False
    resolved = OmegaConf.to_container(cfg, resolve=True)
    assert resolved["actor"]["model"]["model_path"] == "/tmp/dr-grpo-model"
    assert cfg.algorithm.sampling_params.max_new_tokens == 1024
    assert cfg.actor.fsdp_config.amp_autocast.enabled is False
    assert cfg.actor.fsdp_config.save_full_model_weights is False


@pytest.mark.parametrize("key", ["clip_ratio_c", "normalize_advantages"])
def test_aggregation_rejects_incompatible_core_defaults(key: str) -> None:
    from rlinf.config import _validate_loss_agg_cfg

    algorithm = load_config().algorithm
    with open_dict(algorithm):
        del algorithm[key]
    with pytest.raises(ValueError, match=key):
        _validate_loss_agg_cfg(algorithm)


@pytest.mark.parametrize(
    "path,value",
    [
        ("algorithm.normalize_advantages", True),
        ("runner.enable_dynamic_batch_size", True),
    ],
)
def test_registry_alias_preserves_fixed_length_recipe(path, value) -> None:
    from rlinf.config import _validate_loss_agg_cfg

    cfg = load_config()
    cfg.algorithm.adv_type = "DR_GRPO"
    OmegaConf.update(cfg, path, value)
    with pytest.raises(ValueError, match=path):
        _validate_loss_agg_cfg(cfg.algorithm)


def test_stock_reasoning_advantage_dispatch() -> None:
    mask = torch.tensor([[True, False, False], [True, True, False]])
    advantages, returns = calculate_adv_and_returns(
        task_type="reasoning",
        adv_type="dr_grpo",
        rewards=torch.tensor([1.0, 3.0]),
        loss_mask=mask,
        group_size=2,
    )
    assert returns is None
    torch.testing.assert_close(
        advantages, torch.tensor([[-1.0, 0.0, 0.0], [1.0, 1.0, 0.0]])
    )


def test_gpu_objective_matches_cpu_reference_and_updates() -> None:
    if os.environ.get("DR_GRPO_GPU_SMOKE") != "1":
        pytest.skip("set DR_GRPO_GPU_SMOKE=1 to validate CUDA loss and backward")
    assert torch.cuda.is_available(), "CUDA was requested but is unavailable"
    device = torch.device("cuda")
    generator = torch.Generator().manual_seed(9)
    initial = torch.randn(4, 7, generator=generator) * 0.1
    mask = torch.rand(4, 7, generator=generator) > 0.3
    rewards = torch.tensor([0.0, 1.0, 1.0, 0.0])
    cpu_advantages, _ = compute_advantages(rewards, mask.T, 2)
    gpu_advantages, _ = get_adv_and_returns("dr_grpo")(
        rewards=rewards.to(device), loss_mask=mask.T.to(device), group_size=2
    )
    torch.testing.assert_close(gpu_advantages.cpu(), cpu_advantages)
    cpu_logprobs = initial.clone().requires_grad_()
    gpu_logprobs = torch.nn.Parameter(initial.to(device))
    expected = reference_loss(cpu_logprobs, cpu_advantages.T, mask)
    expected.backward()
    actual = objective(gpu_logprobs, gpu_advantages.T, mask.to(device))
    actual.backward()
    torch.testing.assert_close(actual.cpu(), expected.detach())
    torch.testing.assert_close(gpu_logprobs.grad.cpu(), cpu_logprobs.grad)
    optimizer = torch.optim.Adam([gpu_logprobs], lr=1e-3)
    optimizer.step()
    assert torch.isfinite(gpu_logprobs).all()
    assert not torch.equal(gpu_logprobs.detach().cpu(), initial)
