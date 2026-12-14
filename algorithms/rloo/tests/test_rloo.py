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

"""Independent leave-one-out, REINFORCE, registry and stock FSDP actor checks."""

import os
from itertools import product
from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from rlinf.algorithms.registry import (
    calculate_adv_and_returns,
    get_adv_and_returns,
    get_advantage_spec,
    get_loss_agg_func,
    get_policy_loss,
    policy_loss,
)
from rloo import register
from rloo.objective import compute_advantages

PROJECT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def registered():
    register()


def objective(logprobs, advantages, mask, **kwargs):
    return policy_loss(
        task_type="reasoning",
        loss_type="rloo",
        loss_agg_func=get_loss_agg_func("rloo-completion-mean"),
        logprobs=logprobs,
        advantages=advantages,
        loss_mask=mask,
        **kwargs,
    )[0]


def reference_loss(logprobs, advantages, mask):
    terms = []
    for b in range(logprobs.shape[0]):
        for t in range(logprobs.shape[1]):
            if bool(mask[b, t]):
                terms.append(-logprobs[b, t] * float(advantages[b, t]))
    return sum(terms, logprobs.masked_fill(~mask, 0.0).sum() * 0.0) / logprobs.shape[0]


def test_registration_preserves_core_and_is_idempotent():
    grpo, actor = get_adv_and_returns("grpo"), get_policy_loss("actor")
    register()
    register()
    assert get_adv_and_returns("rloo").__wrapped__ is compute_advantages
    assert get_advantage_spec("rloo").requires_group_baseline
    assert get_adv_and_returns("grpo") is grpo
    assert get_policy_loss("actor") is actor


@pytest.mark.parametrize("group", [2, 3, 4, 8])
def test_leave_one_out_matches_excluding_each_sample(group):
    rewards = torch.arange(2 * group, dtype=torch.float32).square()
    rewards.requires_grad_()
    mask = torch.ones(3, 2 * group, dtype=torch.bool)
    mask[-1, ::2] = False
    actual, returns = compute_advantages(rewards, mask, group)
    expected = []
    for i in range(2 * group):
        peers = [
            float(rewards[j].detach())
            for j in range((i // group) * group, (i // group + 1) * group)
            if j != i
        ]
        expected.append(float(rewards[i].detach()) - sum(peers) / len(peers))
    expected = torch.tensor(expected).expand(3, -1).clone()
    expected[~mask] = 0
    torch.testing.assert_close(actual, expected)
    assert not actual.requires_grad and returns is None


def test_binary_policy_gradient_against_reinforce():
    """Enumerate all four-sample batches for a fair binary policy with reward = action."""
    logit = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    policy = torch.distributions.Bernoulli(logits=logit)
    mask = torch.ones(4, 1, dtype=torch.bool)
    rloo_gradients, reinforce_gradients = [], []
    for batch in product((0.0, 1.0), repeat=4):
        actions = logit.new_tensor(batch)
        logprobs = policy.log_prob(actions)
        advantages, _ = compute_advantages(actions, mask.T, group_size=4)
        rloo_loss = objective(logprobs[:, None], advantages.T, mask)
        reinforce_loss = -(logprobs * actions).mean()
        rloo_gradients.append(
            torch.autograd.grad(rloo_loss, logit, retain_graph=True)[0]
        )
        reinforce_gradients.append(torch.autograd.grad(reinforce_loss, logit)[0])

    # Each batch has probability 1/16. The exact loss gradient is -p * (1 - p).
    for name, gradients, variance in (
        ("RLOO", rloo_gradients, 1 / 96),
        ("REINFORCE", reinforce_gradients, 1 / 64),
    ):
        values = torch.stack(gradients)
        mean = values.mean()
        population_variance = values.var(unbiased=False)
        torch.testing.assert_close(mean, logit.new_tensor(-0.25))
        torch.testing.assert_close(population_variance, logit.new_tensor(variance))
        print(
            f"{name}: mean={mean.item():.6f} variance={population_variance.item():.6f}"
        )


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_loss_and_gradients_match_sequence_reference(seed):
    gen = torch.Generator().manual_seed(seed)
    logp = torch.randn(6, 9, generator=gen, dtype=torch.float64).requires_grad_()
    rewards = torch.randn(6, generator=gen)
    mask = torch.rand(6, 9, generator=gen) > 0.3
    adv = compute_advantages(rewards, mask.T, 3)[0].T
    actual = objective(logp, adv, mask)
    expected = reference_loss(logp, adv, mask)
    torch.testing.assert_close(actual, expected)
    grad = torch.autograd.grad(actual, logp, retain_graph=True)[0]
    torch.testing.assert_close(grad, torch.autograd.grad(expected, logp)[0])
    torch.testing.assert_close(grad, -adv.to(grad.dtype) * mask / logp.shape[0])


def test_sequence_log_likelihood_is_sum_not_token_average():
    logp = torch.full((2, 4), -1.0, requires_grad=True)
    mask = torch.tensor([[True, False, False, False], [True] * 4])
    loss = objective(logp, torch.ones_like(logp), mask)
    loss.backward()
    torch.testing.assert_close(loss, torch.tensor(2.5))
    torch.testing.assert_close(logp.grad[mask], torch.full((5,), -0.5))


def test_empty_completions_and_nonfinite_padding_have_zero_gradient():
    logp = torch.tensor(
        [[float("nan"), float("inf")], [-2.0, float("nan")]], requires_grad=True
    )
    mask = torch.tensor([[False, False], [True, False]])
    adv = torch.tensor([[float("nan")] * 2, [1.0, float("nan")]])
    loss = objective(logp, adv, mask)
    loss.backward()
    torch.testing.assert_close(loss, torch.tensor(1.0))
    torch.testing.assert_close(logp.grad, torch.tensor([[0.0, 0.0], [-0.5, 0.0]]))
    p = torch.full((2, 3), float("nan"), requires_grad=True)
    zero = objective(p, torch.ones_like(p), torch.zeros_like(p, dtype=torch.bool))
    zero.backward()
    assert zero.item() == 0 and torch.equal(p.grad, torch.zeros_like(p))


def test_old_policy_and_ppo_clipping_do_not_change_reinforce_gradient():
    p = torch.tensor([[-3.0, -2.0], [-1.0, -4.0]], requires_grad=True)
    a = torch.tensor([[-1.0, -1.0], [1.0, 1.0]], requires_grad=True)
    m = torch.ones_like(p, dtype=torch.bool)
    losses = [
        objective(
            p,
            a,
            m,
            old_logprobs=torch.full_like(p, old),
            clip_ratio_low=clip,
            clip_ratio_high=clip,
        )
        for old, clip in [(-100.0, 0.0), (100.0, 0.9)]
    ]
    torch.testing.assert_close(losses[0], losses[1])
    gradients = [
        torch.autograd.grad(loss, (p, a), retain_graph=True, allow_unused=True)
        for loss in losses
    ]
    torch.testing.assert_close(gradients[0][0], gradients[1][0])
    assert gradients[0][1] is None


def test_equal_rewards_and_fp16_large_rewards():
    m = torch.ones(2, 4, dtype=torch.bool)
    assert torch.equal(compute_advantages(torch.ones(4), m, 2)[0], torch.zeros(2, 4))
    a = compute_advantages(
        torch.tensor([60000.0, 59968.0] * 2, dtype=torch.float16), m, 2
    )[0]
    torch.testing.assert_close(a[0], torch.tensor([32.0, -32.0] * 2))


def test_equal_microbatch_and_rank_averages_match_global_gradient():
    p = torch.randn(8, 6, requires_grad=True)
    m = torch.rand(8, 6) > 0.2
    a = compute_advantages(torch.arange(8).float(), m.T, 4)[0].T
    full = objective(p, a, m)
    split = (
        sum(objective(p[i : i + 2], a[i : i + 2], m[i : i + 2]) for i in range(0, 8, 2))
        / 4
    )
    torch.testing.assert_close(full, split)
    torch.testing.assert_close(
        torch.autograd.grad(full, p, retain_graph=True)[0],
        torch.autograd.grad(split, p)[0],
    )


@pytest.mark.parametrize("group", [0, 1, 3])
def test_invalid_groups_fail(group):
    with pytest.raises(ValueError, match="group_size"):
        compute_advantages(torch.ones(4), torch.ones(2, 4, dtype=torch.bool), group)


def test_invalid_shapes_and_masks_fail():
    with pytest.raises(ValueError, match="one scalar reward"):
        compute_advantages(torch.ones(2, 2), torch.ones(3, 4, dtype=torch.bool), 2)
    with pytest.raises(ValueError, match="boolean"):
        compute_advantages(torch.ones(4), torch.ones(2, 4), 2)
    with pytest.raises(ValueError, match="equal shapes"):
        objective(
            torch.zeros(2, 3), torch.ones(2, 2), torch.ones(2, 3, dtype=torch.bool)
        )
    with pytest.raises(NotImplementedError, match="uniform"):
        objective(
            torch.zeros(2, 3),
            torch.ones(2, 3),
            torch.ones(2, 3, dtype=torch.bool),
            loss_mask_ratio=torch.ones(2, 3),
        )


def load_config():
    with initialize_config_dir(config_dir=str(PROJECT / "configs"), version_base="1.1"):
        return compose(config_name="qwen2.5-1.5b-rloo")


def test_hydra_config_composes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RLOO_MODEL_PATH", "/tmp/rloo-model")
    monkeypatch.setenv("RLOO_TRAIN_DATA", "/tmp/rloo-train.jsonl")
    cfg = load_config()
    resolved = OmegaConf.to_container(cfg, resolve=True)
    assert resolved["actor"]["model"]["model_path"] == "/tmp/rloo-model"
    assert cfg.algorithm.sampling_params.max_new_tokens == 1024
    assert cfg.actor.fsdp_config.amp_autocast.enabled is False
    assert cfg.actor.fsdp_config.save_full_model_weights is False


def dispatch(cfg):
    return calculate_adv_and_returns(
        task_type="reasoning",
        adv_type="rloo",
        group_size=2,
        rewards=torch.tensor([0.0, 2.0, 10.0, 14.0]),
        loss_mask=torch.ones(4, 3, dtype=torch.bool),
        algorithm_cfg=cfg.algorithm,
    )


@pytest.mark.parametrize(
    "path,value",
    [
        ("algorithm.n_minibatches", 2),
        ("runner.enable_dynamic_batch_size", True),
        ("algorithm.normalize_advantages", True),
        ("algorithm.loss_agg_func", "token-mean"),
        ("algorithm.use_valid_token_scale", True),
        ("algorithm.sampling_params.temperature", 0.7),
        ("algorithm.sampling_params.top_k", 10),
        ("algorithm.sampling_params.min_new_tokens", 1),
        ("algorithm.kl_beta", 0.01),
        ("algorithm.max_num_gen_batches", 2),
        ("algorithm.max_num_gen_batches", True),
        ("algorithm.down_sampling.do_down_sampling", True),
        ("algorithm.down_sampling", []),
        ("rollout.sampling_params", {"temperature": 0.7}),
    ],
)
def test_on_policy_settings_checked_by_registered_hook(path, value):
    cfg = load_config()
    OmegaConf.update(cfg, path, value, force_add=True)
    with pytest.raises(ValueError):
        dispatch(cfg)


def test_stock_fsdp_actor_dispatch(monkeypatch):
    from rlinf.scheduler import Worker
    from rlinf.workers.actor import get_actor_worker
    from rlinf.workers.actor.fsdp_actor_worker import FSDPActor

    cfg = load_config()
    assert get_actor_worker(cfg) is FSDPActor
    cfg.algorithm.group_size = 2
    monkeypatch.setattr(Worker, "torch_device_type", "cpu")
    actor = FSDPActor.__new__(FSDPActor)
    actor._timer_metrics = {}
    actor._accelerator_type = None
    actor.cfg = cfg
    actor.task_type = "reasoning"
    actor.response_len = 3
    actor.reinpp_kl_beta = 0.0
    actor.kl_penalty_type = "low_var_kl"
    mask = torch.tensor([[True, False, True], [True] * 3, [False] * 3, [True] * 3])
    batch = {
        "rewards": torch.tensor([0.0, 2.0, 10.0, 14.0]),
        "response_mask": torch.cat([torch.zeros(4, 1, dtype=torch.bool), mask], dim=1),
        "recomputed_logprobs": torch.zeros_like(mask, dtype=torch.float32),
    }
    result = actor.compute_advantages_and_returns(batch)
    expected = torch.tensor([[-2.0, 0.0, -2.0], [2.0] * 3, [0.0] * 3, [4.0] * 3])
    torch.testing.assert_close(result["advantages"], expected)


def test_gpu_objective_matches_cpu_reference_and_updates():
    if os.environ.get("RLOO_GPU_SMOKE") != "1":
        pytest.skip("set RLOO_GPU_SMOKE=1 for CUDA objective validation")
    assert torch.cuda.is_available()
    initial = torch.randn(4, 7) * 0.1
    mask = torch.rand(4, 7) > 0.3
    adv = compute_advantages(torch.tensor([0.0, 1.0, 1.0, 0.0]), mask.T, 2)[0].T
    cpu = initial.clone().requires_grad_()
    expected = reference_loss(cpu, adv, mask)
    expected.backward()
    gpu = torch.nn.Parameter(initial.to("cuda"))
    actual = objective(gpu, adv.to("cuda"), mask.to("cuda"))
    actual.backward()
    torch.testing.assert_close(actual.cpu(), expected.detach())
    torch.testing.assert_close(gpu.grad.cpu(), cpu.grad)
    opt = torch.optim.Adam([gpu], lr=1e-3)
    opt.step()
    assert torch.isfinite(gpu).all() and not torch.equal(gpu.detach().cpu(), initial)
