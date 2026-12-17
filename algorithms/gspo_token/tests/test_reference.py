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

"""Compare FP32 GSPO-token to independent double-precision objectives."""

import math

import pytest
import torch
from gspo_token.loss import compute_gspo_token_loss


def _inputs(seed, mask, constant):
    rng = torch.Generator().manual_seed(seed)
    rows, width = mask.shape
    old = -2 - 3 * torch.rand(mask.shape, generator=rng)
    noise = torch.randn(mask.shape, generator=rng) * 0.1
    # Put the sequence ratios inside and on both sides of the narrow clip window.
    # Center token noise on valid positions to keep ratios away from the kinks.
    lengths = mask.sum(-1, keepdim=True).clamp_min(1)
    noise -= (noise * mask).sum(-1, keepdim=True) / lengths
    shifts = torch.tensor([0.0, 0.25, -0.3, -0.1, 0.0, -0.4, 0.4, 0.1])
    current = old + noise + shifts[torch.arange(rows) % len(shifts), None]
    adv = torch.randn((rows, 1 if constant else width), generator=rng)
    if not constant:
        adv[:, 2::5] = 0
    return (
        current.masked_fill(~mask, math.nan),
        old.masked_fill(~mask, -math.inf),
        adv.expand_as(current).masked_fill(~mask, math.inf),
    )


def _reference(current, old, adv, mask, constant):
    # Slice out padding before any arithmetic. No production reductions or
    # stop-gradient construction are used to derive the reference gradients.
    x = current.double().requires_grad_(constant)
    grad = torch.zeros_like(x)
    losses = []
    for i, valid in enumerate(mask):
        if not valid.any():
            continue
        ratio = (x[i, valid] - old[i, valid].double()).mean().exp()
        a = adv[i, valid].double()
        if constant:
            # Base GSPO differentiates one sequence likelihood per response.
            losses.append(
                -torch.minimum(ratio * a[0], ratio.clamp(0.9997, 1.0004) * a[0])
            )
        else:
            clipped = ((a > 0) & (ratio > 1.0004)) | ((a < 0) & (ratio < 0.9997))
            effective = torch.where(clipped, ratio.clamp(0.9997, 1.0004), ratio)
            losses.append(-(a * effective).mean())
            grad[i, valid] = torch.where(clipped, 0.0, -a * ratio / a.numel())
    loss = torch.stack(losses).mean()
    if constant:
        (grad,) = torch.autograd.grad(loss, x)
    else:
        grad /= len(losses)
    return loss.detach(), grad


def _check(current, old, adv, mask, constant):
    expected_loss, expected_grad = _reference(current, old, adv, mask, constant)
    x, old, adv = (t.detach().requires_grad_() for t in (current, old, adv))
    loss, metrics = compute_gspo_token_loss(x, old, adv, loss_mask=mask)
    loss.backward()
    assert old.grad is None and adv.grad is None
    assert loss.dtype == x.grad.dtype == torch.float32
    torch.testing.assert_close(loss.double(), expected_loss, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(x.grad.double(), expected_grad, rtol=1e-5, atol=1e-8)
    assert not torch.count_nonzero(x.grad[expected_grad == 0])
    return loss.detach(), x.grad, metrics


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("width", [17, 1024, 8192])
@pytest.mark.parametrize("constant", [True, False], ids=["base-gspo", "token-credit"])
def test_fp64_reference(seed, width, constant):
    lengths = torch.tensor([width, width // 2, 3, 1, 0, width - 1, width // 3, 4])
    mask = torch.arange(width) < lengths[:, None]
    _check(*_inputs(seed, mask, constant), mask, constant)


def test_asymmetric_default_clip_window():
    # At equal distances from 1, only the narrower lower bound is crossed.
    ratios = torch.tensor([0.99965, 1.00035, 0.99975, 1.00045])
    old = torch.full((4, 2), -2.0)
    current = old + ratios.log()[:, None]
    adv = torch.tensor([[1.0, -1.0]] * 4)
    mask = torch.ones_like(current, dtype=torch.bool)
    _, grad, metrics = _check(current, old, adv, mask, constant=False)
    assert (grad == 0).nonzero().tolist() == [[0, 1], [3, 0]]
    assert metrics["actor/clip_fraction"].item() == 2 / 8


@pytest.mark.parametrize("rows", [1, 2, 8, 32])
@pytest.mark.parametrize("width", [1, 16, 128, 1024, 4096, 8192])
def test_masked_batch_permutation_and_padding(rows, width):
    rng = torch.Generator().manual_seed(rows + width)
    mask = torch.rand((rows, width), generator=rng) > 0.4
    mask[0] = True
    if rows > 1:
        mask[-1] = False
    inputs = _inputs(width, mask, constant=False)
    loss, grad, metrics = _check(*inputs, mask, constant=False)

    order = torch.randperm(rows, generator=rng)
    padded = [torch.nn.functional.pad(t[order], (3, 2), value=math.nan) for t in inputs]
    padded_mask = torch.nn.functional.pad(mask[order], (3, 2))
    other_loss, other_grad, other_metrics = _check(*padded, padded_mask, constant=False)
    torch.testing.assert_close(other_loss, loss)
    torch.testing.assert_close(other_grad[:, 3:-2], grad[order])
    torch.testing.assert_close(other_metrics, metrics)
