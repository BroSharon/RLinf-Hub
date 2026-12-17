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

"""Opt-in CUDA checks with DeepSeek-R1-Distill-Qwen-1.5B and fixed advantages."""

import json
import os

import pytest
import torch


@pytest.fixture(scope="module")
def device():
    if not os.environ.get("GSPO_MODEL_PATH"):
        pytest.skip(
            "Set GSPO_MODEL_PATH to a local DeepSeek-R1-Distill-Qwen-1.5B snapshot"
        )
    from rlinf.scheduler.worker import Worker

    if Worker.torch_device_type != "cuda" or not Worker.torch_platform.is_available():
        pytest.skip("CUDA is unavailable")
    return torch.device("cuda")


@pytest.fixture(scope="module")
def distill_qwen(device):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path = os.environ["GSPO_MODEL_PATH"]
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, dtype=torch.float32, attn_implementation="eager"
    )
    return model.eval().to(device), tokenizer


@pytest.fixture(scope="module")
def objective(device):
    from rlinf.algorithms.registry import get_loss_agg_func, policy_loss
    from rlinf.scheduler.cluster.utils import load_user_extension_module

    with pytest.MonkeyPatch.context() as env:
        env.setenv("RLINF_EXT_MODULE", "gspo_token")
        load_user_extension_module()

    def evaluate(x, old, adv, mask):
        return policy_loss(
            task_type="reasoning",
            loss_type="gspo_token",
            algorithm_cfg={"loss_agg_func": "seq-mean-token-mean"},
            loss_agg_func=get_loss_agg_func("seq-mean-token-mean"),
            logprobs=x,
            old_logprobs=old,
            advantages=adv,
            loss_mask=mask,
            clip_ratio_low=0.0003,
            clip_ratio_high=0.0004,
        )

    return evaluate


@pytest.mark.parametrize("width", [128, 1024, 4096, 8192])
def test_cpu_cuda_long_sequences(device, objective, width):
    rng = torch.Generator().manual_seed(1943)
    lengths = torch.tensor([width, width - 1, width // 2, 3, 1, 0])
    mask = torch.arange(width) < lengths[:, None]
    old = -2 - torch.rand(mask.shape, generator=rng)
    delta = torch.randn(mask.shape, generator=rng) * 0.1
    delta -= (delta * mask).sum(-1, keepdim=True) / lengths[:, None].clamp_min(1)
    delta += torch.tensor([0.0, 0.02, -0.02, 0.0, 0.1, 0.0])[:, None]
    current = (old + delta).masked_fill(~mask, torch.nan)
    adv = torch.randn(mask.shape, generator=rng).masked_fill(~mask, torch.inf)

    def run(target):
        x = current.to(target).requires_grad_()
        loss, metrics = objective(x, old.to(target), adv.to(target), mask.to(target))
        (grad,) = torch.autograd.grad(loss, x)
        return loss.detach().cpu(), grad.cpu(), {k: v.cpu() for k, v in metrics.items()}

    ref, ref_grad, ref_metrics = run("cpu")
    loss, grad, metrics = run(device)
    torch.testing.assert_close(loss, ref, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(grad, ref_grad, rtol=1e-5, atol=1e-8)
    torch.testing.assert_close(metrics, ref_metrics, rtol=1e-5, atol=1e-6)
    assert not grad[~mask].count_nonzero()
    print(
        json.dumps(
            {
                "width": width,
                "loss_error": abs(loss - ref).item(),
                "max_grad_error": (grad - ref_grad).abs().max().item(),
            }
        )
    )


def _response_logprobs(model, tokenizer, answers):
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": "What is 6 + 4?"}],
        tokenize=True,
        add_generation_prompt=True,
    )
    tokens = [tokenizer.encode(a, add_special_tokens=False) for a in answers]
    width = max(map(len, tokens))
    ids = torch.tensor(
        [
            prompt + row + [tokenizer.eos_token_id] * (width - len(row))
            for row in tokens
        ],
        device=model.device,
    )
    # Each answer token is predicted by the previous causal position.
    logits = model(input_ids=ids, use_cache=False).logits[:, len(prompt) - 1 : -1]
    labels = ids[:, len(prompt) :, None]
    logprobs = logits.log_softmax(-1).gather(-1, labels).squeeze(-1)
    lengths = torch.tensor(list(map(len, tokens)), device=ids.device)
    return logprobs, torch.arange(width, device=ids.device) < lengths[:, None]


def test_qwen_token_credit_and_ablation(distill_qwen, objective):
    model, tokenizer = distill_qwen
    x, mask = _response_logprobs(model, tokenizer, [" 10."])
    assert x.shape == (1, 4)
    adv = x.new_tensor([[2.0, 1.0, -1.0, -2.0]])
    old = x.detach()
    layer = model.model.layers[0]
    targets = (x, layer.self_attn.q_proj.weight, layer.mlp.down_proj.weight)

    # At ratio one clipping is inactive. Differentiating the shared ratio
    # directly cancels all credit when the token advantages sum to zero.
    naive = -((x - old).mean().exp() * adv).mean()
    naive_grads = torch.autograd.grad(naive, targets, retain_graph=True)
    assert all(not grad.count_nonzero() for grad in naive_grads)

    flipped = adv.clone()
    flipped[0, 1] *= -1
    other_loss, _ = objective(x, old, flipped, mask)
    (other_grad,) = torch.autograd.grad(other_loss, x)

    loss, _ = objective(x, old, adv, mask)
    grad, attn, mlp = torch.autograd.grad(loss, targets)
    assert loss.item() == naive.item() == 0
    torch.testing.assert_close(grad, -adv / 4, atol=0, rtol=0)
    torch.testing.assert_close(other_grad, -flipped / 4, atol=0, rtol=0)
    assert (grad != other_grad).nonzero().tolist() == [[0, 1]]
    for value in (attn, mlp):
        assert torch.isfinite(value).all() and value.norm() > 0
    print(
        json.dumps(
            {
                "token_grad": grad.tolist(),
                "flipped_grad": other_grad.tolist(),
                "attention_norm": attn.norm().item(),
                "mlp_norm": mlp.norm().item(),
                "naive_max_error": (naive_grads[0] - grad).abs().max().item(),
            }
        )
    )


def _step(params, grads):
    # Independent parameter copies and fresh AdamW states keep the model intact.
    copies = [torch.nn.Parameter(p.detach().clone()) for p in params]
    for p, grad in zip(copies, grads, strict=True):
        p.grad = grad
    optimizer = torch.optim.AdamW(
        copies, lr=2e-5, eps=1e-5, weight_decay=0, foreach=False
    )
    optimizer.step()
    return copies


@torch.no_grad()
def _max_error(actual, expected):
    return (
        torch.stack(
            [(a - b).abs().max() for a, b in zip(actual, expected, strict=True)]
        )
        .max()
        .item()
    )


def test_qwen_base_gspo_step_parity(distill_qwen, objective):
    model, tokenizer = distill_qwen
    x, mask = _response_logprobs(model, tokenizer, [" 10.", "9.", " 12.", "8."])
    # Binary-exact averaging factors allow a strict FP32 equality check here.
    assert mask.sum(-1).tolist() == [4, 2, 4, 2]
    adv = x.new_tensor([1.0, -1.0, 1.0, -1.0])
    old = x.detach() - x.new_tensor([0.0002, -0.0002, 0.01, -0.01])[:, None]
    # Independent base GSPO with one differentiable ratio per response.
    ratios = torch.stack(
        [(x[i, m] - old[i, m]).mean().exp() for i, m in enumerate(mask)]
    )
    base = -torch.minimum(ratios * adv, ratios.clamp(0.9997, 1.0004) * adv).mean()
    token, metrics = objective(x, old, adv[:, None].expand_as(x), mask)
    assert metrics["actor/clip_fraction"].item() == 0.5
    torch.testing.assert_close(token, base, rtol=0, atol=0)

    params = tuple(model.parameters())
    base_grad = torch.autograd.grad(base, params, retain_graph=True)
    token_grad = torch.autograd.grad(token, params)
    grad_error = _max_error(base_grad, token_grad)
    assert grad_error == 0.0
    base_weights = _step(params, base_grad)
    token_weights = _step(params, token_grad)
    update_error = _max_error(base_weights, token_weights)
    assert update_error == 0.0
    update_size = _max_error(params, token_weights)
    assert update_size > 0
    print(
        json.dumps(
            {
                "parameters": sum(p.numel() for p in params),
                "base_loss": base.item(),
                "token_loss": token.item(),
                "max_grad_error": grad_error,
                "max_weight_error": update_error,
                "max_update": update_size,
            }
        )
    )
