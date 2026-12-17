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

import pytest
import torch
from omegaconf import OmegaConf
from rlinf.algorithms.registry import (
    LOSS_REGISTRY,
    calculate_adv_and_returns,
    get_loss_agg_func,
    get_policy_loss,
    get_policy_loss_spec,
    policy_loss,
)
from rlinf.algorithms.utils import build_policy_loss_kwargs
from rlinf.scheduler.cluster.utils import load_user_extension_module


@pytest.fixture(autouse=True)
def load_extension(monkeypatch):
    monkeypatch.setenv("RLINF_EXT_MODULE", "gspo_token")
    load_user_extension_module()


def actor_kwargs(logprobs, old_logprobs, advantages, mask, **overrides):
    cfg = OmegaConf.create(
        {
            "loss_type": "gspo_token",
            "loss_agg_func": "seq-mean-token-mean",
            "clip_ratio_low": 0.1,
            "clip_ratio_high": 0.2,
            "clip_ratio_c": None,
            **overrides,
        }
    )
    return build_policy_loss_kwargs(
        task_type="reasoning",
        algorithm_cfg=cfg,
        loss_agg_func=get_loss_agg_func(cfg.loss_agg_func, algorithm_cfg=cfg),
        logprobs=logprobs,
        old_logprobs=old_logprobs,
        advantages=advantages,
        loss_mask=mask,
        clip_ratio_c=cfg.clip_ratio_c,
    )


def test_registration_is_idempotent(monkeypatch):
    import gspo_token

    registered = get_policy_loss("gspo_token")
    load_user_extension_module()
    gspo_token.register()
    assert get_policy_loss("gspo_token") is registered
    assert not get_policy_loss_spec("gspo_token").supports_importance_sampling_fix
    monkeypatch.delitem(LOSS_REGISTRY, "gspo_token")
    gspo_token.register()
    assert get_policy_loss("gspo_token").__module__ == "gspo_token"


def test_actor_aggregation_contract():
    current = torch.zeros(1, 1)
    kwargs = actor_kwargs(
        current,
        current,
        current,
        torch.ones_like(current),
        loss_agg_func="SEQ-Mean-Token-MEAN",
    )
    loss, _ = policy_loss(**kwargs)
    assert loss.item() == 0
    kwargs.pop("loss_agg_func")
    with pytest.raises(TypeError, match="callable loss_agg_func, got None"):
        policy_loss(**kwargs)


@pytest.mark.parametrize(
    ("key", "value"),
    [("task_type", "embodied"), ("loss_mask_ratio", 0.0), ("critic_warmup", True)],
)
def test_unsupported_actor_options_without_aggregator(key, value):
    # Embodied actors omit the reasoning-specific aggregation callback.
    loss_fn = get_policy_loss("gspo_token")
    with pytest.raises(NotImplementedError, match=key):
        loss_fn(algorithm_cfg={}, **{key: value})


def test_actor_rejects_dynamic_batches():
    current = torch.zeros(1, 1)
    kwargs = actor_kwargs(current, current, current, current.bool())
    cfg = OmegaConf.create(
        {
            "runner": {"enable_dynamic_batch_size": True},
            "algorithm": kwargs["algorithm_cfg"],
        }
    )
    kwargs["algorithm_cfg"] = cfg.algorithm
    with pytest.raises(ValueError, match="runner.enable_dynamic_batch_size=false"):
        policy_loss(**kwargs)


def test_actor_dispatch_token_gradients_and_metrics():
    # Nonempty responses have ratios 1.5 and 1. Only the first token is clipped.
    mask = torch.tensor([[True, True], [True, False], [False, False]])
    old = torch.full((3, 2), -3.0, requires_grad=True)
    current = torch.tensor(
        [[-3 + math.log(1.5)] * 2, [-3, math.nan], [math.inf, math.nan]],
        requires_grad=True,
    )
    advantages = torch.tensor(
        [[1.0, -1.0], [2.0, math.nan], [math.inf, math.nan]], requires_grad=True
    )
    loss, metrics = policy_loss(**actor_kwargs(current, old, advantages, mask))
    loss.backward()

    torch.testing.assert_close(loss, torch.tensor((0.15 - 2) / 2))
    torch.testing.assert_close(
        current.grad, torch.tensor([[0, 0.375], [-1, 0], [0, 0]])
    )
    assert old.grad is None and advantages.grad is None
    torch.testing.assert_close(metrics["actor/policy_loss"], loss.detach())
    # RLinf combines ratios with weights 2 and 1 for the two valid lengths.
    torch.testing.assert_close(metrics["actor/ratio"], torch.tensor((2 * 1.5 + 1) / 3))
    torch.testing.assert_close(metrics["actor/clip_fraction"], torch.tensor(1 / 3))
    for value in metrics.values():
        assert value.shape == () and value.device == loss.device
        assert not value.requires_grad


def test_actor_accepts_builtin_grpo_advantages():
    mask = torch.tensor([[True, True], [True, False]])
    advantages, _ = calculate_adv_and_returns(
        task_type="reasoning",
        adv_type="grpo",
        rewards=torch.tensor([1.0, 0.0]),
        group_size=2,
        loss_mask=mask,
    )
    current = torch.full((2, 2), -1.0, requires_grad=True)
    loss, _ = policy_loss(**actor_kwargs(current, current.detach(), advantages, mask))
    loss.backward()
    assert advantages[0, 0] > 0 and advantages[1, 0] < 0
    torch.testing.assert_close(
        current.grad, -advantages / mask.sum(-1, keepdim=True) / 2
    )


@pytest.mark.parametrize("micro_batch_size", [1, 2, 4])
@pytest.mark.parametrize("empty", [False, True])
def test_worker_microbatch_reduction(micro_batch_size, empty):
    from rlinf.utils.metric_utils import (
        attach_token_weighted_metrics,
        finalize_token_weighted_metrics,
        pop_token_weighted_metrics,
    )
    from rlinf.utils.utils import build_microbatch_loss_context

    # Two responses of unequal length, then two empty rows. The worker
    # averages over four sampled rows, including the zeros for empty rows.
    lengths = torch.tensor([3, 1, 0, 0])
    mask = torch.arange(3) < lengths[:, None]
    if empty:
        mask.zero_()
    old = torch.full(mask.shape, -2.0)
    ratios = torch.tensor([1.5, 0.5, 1.0, 1.0])
    current = (
        (old + ratios.log()[:, None]).masked_fill(~mask, math.nan).requires_grad_()
    )
    adv = torch.tensor([[1.0, -1.0, 0.0], [-1.0, 0.0, 0.0]] * 2)
    count = len(mask) // micro_batch_size
    ctx = build_microbatch_loss_context(
        get_loss_agg_func("seq-mean-token-mean"),
        enable_dynamic_batch_size=False,
        num_microbatches=count,
        num_rows=len(mask),
    )
    batches = {}
    for rows in torch.arange(len(mask)).split(micro_batch_size):
        kwargs = actor_kwargs(current[rows], old[rows], adv[rows], mask[rows])
        kwargs["loss_agg_func"] = ctx.agg_func
        loss, metrics = policy_loss(**kwargs)
        loss = ctx.scale_loss_and_metrics(loss, metrics, mask[rows])
        (loss / count).backward()
        attach_token_weighted_metrics(metrics, mask[rows])
        for key, value in metrics.items():
            batches.setdefault(key, []).append(value)

    reduced = finalize_token_weighted_metrics(pop_token_weighted_metrics(batches))
    expected = torch.zeros_like(current)
    if not empty:
        expected[0, 1] = 1.5 / (3 * 4)
    torch.testing.assert_close(current.grad, expected)
    policy_loss_mean = torch.stack(batches["actor/policy_loss"]).mean()
    assert policy_loss_mean.item() == pytest.approx(0.0 if empty else 0.25)
    assert reduced["actor/clip_fraction"] == pytest.approx(0.0 if empty else 0.5)
    assert reduced["actor/ratio"] == pytest.approx(
        0.0 if empty else (3 * 1.5 + 0.5) / 4
    )


@pytest.mark.parametrize("width", [2, 0])
def test_actor_empty_batch(width):
    current = torch.full((2, width), math.nan, requires_grad=True)
    mask = torch.zeros_like(current, dtype=torch.bool)
    loss, metrics = policy_loss(
        **actor_kwargs(current, current.detach(), current.detach(), mask)
    )
    loss.backward()
    assert loss.item() == 0 and all(value.item() == 0 for value in metrics.values())
    torch.testing.assert_close(current.grad, torch.zeros_like(current))


@pytest.mark.parametrize(
    ("delta", "bounds", "expected_ratio"),
    [
        (1000, {"clip_log_ratio_max": math.log(2)}, 2.0),
        (-1000, {"clip_log_ratio_min": math.log(0.5)}, 0.5),
    ],
)
def test_actor_log_ratio_bounds(delta, bounds, expected_ratio):
    old = torch.full((1, 2), -1001.0)
    current = (old + delta).requires_grad_()
    advantages = torch.tensor([[1.0, -1.0]])
    mask = torch.ones_like(current, dtype=torch.bool)
    loss, metrics = policy_loss(
        **actor_kwargs(current, old, advantages, mask, **bounds)
    )
    loss.backward()
    torch.testing.assert_close(metrics["actor/ratio"], torch.tensor(expected_ratio))
    assert torch.isfinite(loss)
    torch.testing.assert_close(current.grad, torch.zeros_like(current))


@pytest.mark.parametrize(
    ("config", "error", "option"),
    [
        ({"clip_ratio_low": -0.1}, ValueError, "clip_ratio_low"),
        ({"clip_ratio_low": False}, ValueError, "clip_ratio_low.*False"),
        ({"clip_ratio_high": True}, ValueError, "clip_ratio_high.*True"),
        ({"clip_ratio_high": None}, ValueError, "clip_ratio_high"),
        ({"clip_log_ratio_min": math.nan}, ValueError, "clip_log_ratio_min"),
        ({"clip_log_ratio_max": False}, ValueError, "clip_log_ratio_max.*False"),
        (
            {"clip_log_ratio_min": 1, "clip_log_ratio_max": 0},
            ValueError,
            "clip_log_ratio_min.*1 > 0",
        ),
        ({"clip_ratio_c": 3}, NotImplementedError, "clip_ratio_c"),
        (
            {"importance_sampling_fix": True},
            NotImplementedError,
            "importance_sampling_fix",
        ),
        (
            {"loss_agg_func": "token-mean"},
            ValueError,
            "seq-mean-token-mean.*'token-mean'",
        ),
        ({"use_valid_token_scale": True}, ValueError, "use_valid_token_scale=false"),
    ],
)
def test_actor_rejects_invalid_config(config, error, option):
    current = torch.zeros(1, 1)
    kwargs = actor_kwargs(current, current, current, current.bool(), **config)
    with pytest.raises(error, match=option):
        policy_loss(**kwargs)
