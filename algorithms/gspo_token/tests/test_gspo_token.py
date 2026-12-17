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
from gspo_token.loss import compute_gspo_token_loss


def test_opposite_token_advantages():
    logprobs = torch.tensor([[-2.0, -3.0]], dtype=torch.float32, requires_grad=True)
    old_logprobs = logprobs.detach().clone()
    advantages = torch.tensor([[1.0, -1.0]], dtype=torch.float32)
    loss_mask = torch.tensor([[True, True]])

    loss, _ = compute_gspo_token_loss(
        logprobs=logprobs,
        old_logprobs=old_logprobs,
        advantages=advantages,
        clip_ratio_low=0.0003,
        clip_ratio_high=0.0004,
        loss_mask=loss_mask,
    )
    loss.backward()

    torch.testing.assert_close(loss, torch.tensor(0.0))
    torch.testing.assert_close(logprobs.grad, torch.tensor([[-0.5, 0.5]]))


def test_constant_advantages_match_base_gspo():
    # The first response has token ratios 2 and 0.5, but a sequence ratio of 1.
    old_logprobs = torch.tensor([[0.2, 0.4, 0.1], [0.3, 0.1, 0.1]]).log()
    logprobs = torch.tensor([[0.4, 0.2, 0.1], [0.3, 0.1, 0.1]]).log().requires_grad_()
    mask = torch.tensor([[True, True, False], [True, False, False]])
    sequence_advantages = torch.tensor([2.0, -1.0])
    loss, _ = compute_gspo_token_loss(
        logprobs,
        old_logprobs,
        sequence_advantages[:, None].expand_as(logprobs),
        clip_ratio_low=0.1,
        clip_ratio_high=0.2,
        loss_mask=mask,
    )

    # Base GSPO differentiates through one ratio per response.
    objectives = []
    for i, advantage in enumerate(sequence_advantages):
        log_ratio = (logprobs[i, mask[i]] - old_logprobs[i, mask[i]]).mean()
        ratio = log_ratio.exp()
        objectives.append(
            torch.minimum(ratio * advantage, ratio.clamp(0.9, 1.2) * advantage)
        )
    ref_loss = -torch.stack(objectives).mean()
    (ref_grad,) = torch.autograd.grad(ref_loss, logprobs)
    (grad,) = torch.autograd.grad(loss, logprobs)

    torch.testing.assert_close(ref_loss, torch.tensor(-0.5))
    torch.testing.assert_close(loss, ref_loss)
    torch.testing.assert_close(grad, ref_grad)


@pytest.mark.parametrize(
    ("ratio", "expected_loss", "expected_grad"),
    [(1.5, 0.15, [0.0, 0.75]), (0.5, 0.20, [-0.25, 0.0])],
    ids=["above-upper-bound", "below-lower-bound"],
)
def test_clipping_directions(ratio, expected_loss, expected_grad):
    old_logprobs = torch.tensor([[-2.0, -3.0]])
    logprobs = (old_logprobs + math.log(ratio)).requires_grad_()
    loss, _ = compute_gspo_token_loss(
        logprobs,
        old_logprobs,
        torch.tensor([[1.0, -1.0]]),
        clip_ratio_low=0.1,
        clip_ratio_high=0.2,
        loss_mask=torch.tensor([[True, True]]),
    )
    loss.backward()
    torch.testing.assert_close(loss, torch.tensor(expected_loss))
    torch.testing.assert_close(logprobs.grad, torch.tensor([expected_grad]))


def test_padding_and_empty_responses():
    logprobs = torch.tensor([[-2.0, -3.0]], requires_grad=True)
    advantages = torch.tensor([[2.0, -1.0]])
    baseline, _ = compute_gspo_token_loss(
        logprobs,
        logprobs.detach().clone(),
        advantages,
        loss_mask=torch.tensor([[True, True]]),
    )
    baseline.backward()

    padded = torch.tensor(
        [[-2.0, -3.0, math.nan], [math.inf, -math.inf, math.nan]], requires_grad=True
    )
    mask = torch.tensor([[True, True, False], [False, False, False]])
    padded_advantages = torch.tensor(
        [[2.0, -1.0, math.inf], [math.nan, math.inf, -math.inf]]
    )
    loss, _ = compute_gspo_token_loss(
        padded, padded.detach().clone(), padded_advantages, loss_mask=mask
    )
    loss.backward()

    torch.testing.assert_close(loss, baseline)
    torch.testing.assert_close(padded.grad[0, :2], logprobs.grad[0])
    assert padded.grad[~mask].count_nonzero().item() == 0


@pytest.mark.parametrize("shape", [(2, 3), (2, 0)], ids=["all-padding", "zero-width"])
def test_fully_masked_batch(shape):
    logprobs = torch.full(shape, math.nan, requires_grad=True)
    loss, metrics = compute_gspo_token_loss(
        logprobs,
        logprobs.detach().clone(),
        torch.full(shape, math.inf),
        loss_mask=torch.zeros(shape, dtype=torch.bool),
    )
    loss.backward()

    assert loss.item() == 0.0
    torch.testing.assert_close(
        logprobs.grad, torch.zeros_like(logprobs), atol=0, rtol=0
    )
    assert all(torch.isfinite(value).all().item() for value in metrics.values())


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float64])
@pytest.mark.parametrize("name", ["logprobs", "old_logprobs", "advantages"])
def test_requires_fp32(name, dtype):
    inputs = {
        key: torch.zeros(2, 3) for key in ("logprobs", "old_logprobs", "advantages")
    }
    inputs[name] = inputs[name].to(dtype)
    with pytest.raises(TypeError, match=rf"FP32.*{name}={dtype}"):
        compute_gspo_token_loss(**inputs)


@pytest.mark.parametrize("name", ["old_logprobs", "advantages", "loss_mask"])
def test_rejects_broadcastable_shapes(name):
    inputs = {
        key: torch.zeros(2, 3) for key in ("logprobs", "old_logprobs", "advantages")
    }
    inputs[name] = torch.ones(2, 1)
    with pytest.raises(ValueError, match=r"match.*\(2, 3\).*\(2, 1\)"):
        compute_gspo_token_loss(**inputs)
