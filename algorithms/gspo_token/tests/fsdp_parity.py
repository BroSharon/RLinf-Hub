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

"""Run with RLINF_EXT_MODULE=gspo_token torchrun --standalone --nproc-per-node=8 tests/fsdp_parity.py.

Run from the project directory with it and RLinf on PYTHONPATH. Repeat with
1 and 2 processes. Each run checks microbatches of 1, 2 and 4 against the same
32 responses. This exercises the FSDP actor update without launching Ray or
loading a language model.
"""

import inspect
import json
import os
from pathlib import Path

import rlinf
import torch
import torch.distributed as dist
from hydra import compose, initialize_config_dir
from rlinf.algorithms.registry import get_loss_agg_func
from rlinf.config import validate_reasoning_cfg
from rlinf.hybrid_engines.fsdp.strategy.fsdp import FSDPStrategy
from rlinf.scheduler.cluster.utils import load_user_extension_module
from rlinf.workers.actor.fsdp_actor_worker import FSDPActor, Worker
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP


def _policy():
    model = torch.nn.Linear(8, 8, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.linspace(-0.2, 0.2, 64).view(8, 8))
    return model


def _logprobs(model, batch):
    logits = model(batch["features"])
    selected = batch["input_ids"].unsqueeze(-1)
    return logits.log_softmax(-1).gather(-1, selected).squeeze(-1)


def _batch(case):
    rng = torch.Generator().manual_seed(1943)
    lengths = torch.tensor([8, 1, 3, 7, 2, 6, 4, 5] * 4)
    if case == "partial":
        # On eight ranks the last rank has no valid responses.
        lengths[::5] = 0
        lengths[-4:] = 0
    elif case == "empty":
        lengths.zero_()
    mask = torch.arange(8) < lengths[:, None]
    batch = {
        "input_ids": torch.randint(8, (32, 8), generator=rng),
        "features": torch.randn(32, 8, 8, generator=rng),
        "advantages": torch.randn(32, 8, generator=rng).masked_fill(~mask, torch.nan),
        "response_mask": mask,
    }
    with torch.no_grad():
        shift = torch.tensor([0.0, 0.1, -0.2, 0.0, -0.1, 0.2, 0.0, 0.0] * 4)
        old = _logprobs(_policy(), batch) - shift[:, None]
        batch["recomputed_logprobs"] = old.masked_fill(~mask, torch.nan)
    return batch


def _optimizer(model):
    return torch.optim.AdamW(model.parameters(), lr=1e-3, eps=1e-5, weight_decay=0)


def _reference(batch):
    # Full-batch FP64 oracle. Differentiate the selected log probabilities
    # using the analytical token gradients, without calling the plugin.
    model = _policy().double()
    optimizer = _optimizer(model)
    x = _logprobs(model, {**batch, "features": batch["features"].double()})
    mask = batch["response_mask"]
    lengths = mask.sum(-1, keepdim=True).clamp_min(1)
    change = (x.detach() - batch["recomputed_logprobs"]).masked_fill(~mask, 0)
    ratio = (change.sum(-1, keepdim=True) / lengths).exp()
    adv = batch["advantages"].double().masked_fill(~mask, 0)
    clipped = ((adv > 0) & (ratio > 1.0004)) | ((adv < 0) & (ratio < 0.9997))
    effective = torch.where(clipped, ratio.clamp(0.9997, 1.0004), ratio)
    # RLinf counts empty rows in the static actor's global batch size.
    loss = -(adv * effective / lengths).sum() / len(mask)
    x.backward(torch.where(clipped, 0.0, -adv * ratio / lengths / len(mask)))
    grad = model.weight.grad.clone()
    optimizer.step()
    tokens = mask.sum().clamp_min(1)
    metrics = {
        "actor/policy_loss": loss.item(),
        "actor/final_loss": loss.item(),
        "actor/grad_norm": grad.norm().item(),
        "actor/ratio": ((ratio * mask).sum() / tokens).item(),
        "actor/clip_fraction": (clipped.sum().double() / tokens).item(),
    }
    return metrics, grad, model.weight.detach()


def _config(micro_batch_size):
    # 16 prompts x 4 responses / 2 minibatches = 32 rows per optimizer step.
    # The synthetic forward pass never reads the dataset or model paths.
    os.environ.setdefault("RLINF_PATH", str(Path(rlinf.__file__).resolve().parents[1]))
    config_dir = Path(__file__).resolve().parents[1] / "configs"
    with initialize_config_dir(version_base="1.1", config_dir=str(config_dir)):
        cfg = compose(
            config_name="gspo-token-math-fsdp",
            overrides=[
                "actor.model.model_path=synthetic-policy",
                "data.train_data_paths=[]",
                "data.rollout_batch_size=16",
                "algorithm.group_size=4",
                f"algorithm.training_batch_size_per_gpu={micro_batch_size}",
            ],
        )
    validate_reasoning_cfg(cfg)
    assert cfg.actor.global_batch_size == 32
    assert cfg.actor.micro_batch_size == cfg.algorithm.logprob_forward_micro_batch_size
    return cfg


def _actor(device, cfg):
    # Supply only the training state. Skip the Ray worker constructor and
    # replace the LM forward pass with a small categorical policy.
    actor = object.__new__(FSDPActor)
    actor.cfg = cfg
    actor.task_type = cfg.runner.task_type
    actor.response_len = 8
    actor.micro_batch_size = cfg.actor.micro_batch_size
    actor.enable_dynamic_batch_size = cfg.runner.enable_dynamic_batch_size
    actor.max_tokens_per_mbs = None
    actor.calculate_entropy = cfg.algorithm.calculate_entropy
    actor.kl_beta = cfg.algorithm.kl_beta
    actor.loss_agg_func = get_loss_agg_func(
        cfg.algorithm.loss_agg_func, algorithm_cfg=cfg.algorithm
    )
    model = FSDP(_policy().to(device), device_id=device)
    actor.model = model
    actor._strategy = FSDPStrategy(cfg.actor, dist.get_world_size(), dist.group.WORLD)
    actor.optimizer = _optimizer(model)
    actor.grad_scaler = torch.amp.GradScaler(device.type, enabled=False)
    actor.optimizer_steps = 0
    actor.critic_warmup_steps = 0
    actor.ema = None
    actor.lr_sched_sync_with_optim = False
    actor.forward_batch = lambda batch, training: (_logprobs(model, batch), None)
    return actor


def _check(case, cfg, device, batch, reference):
    world = dist.get_world_size()
    rank = dist.get_rank()
    local = {k: v.chunk(world)[rank] for k, v in batch.items()}
    actor = _actor(device, cfg)
    # Bypass the worker timer. Keep the real split, loss context, backward,
    # gradient clipping, optimizer step and distributed metrics reductions.
    metrics = inspect.unwrap(FSDPActor.training_step)(actor, local)
    assert actor.optimizer_steps == 1
    expected, expected_grad, expected_weight = reference
    # The single 8x8 weight shards evenly at all three world sizes. Gather
    # the actual optimizer shards to check every gradient and updated weight.
    (weight,) = actor.model.parameters()
    shard = torch.stack((weight.grad, weight.detach()))
    shards = [torch.empty_like(shard) for _ in range(world)]
    dist.all_gather(shards, shard)
    grad, updated = torch.cat(shards, dim=1).reshape(2, 8, 8).cpu().double()
    for key, value in expected.items():
        torch.testing.assert_close(metrics[key], value, rtol=1e-5, atol=1e-6, msg=key)
    torch.testing.assert_close(grad, expected_grad, rtol=1e-5, atol=1e-7)
    torch.testing.assert_close(updated, expected_weight, rtol=1e-5, atol=1e-7)
    if case == "empty":
        assert not grad.count_nonzero()
        torch.testing.assert_close(updated, _policy().weight.double(), atol=0, rtol=0)
    else:
        assert grad.norm() > 0 and not torch.equal(updated, _policy().weight.double())
    if rank == 0:
        print(
            json.dumps(
                {
                    "world": world,
                    "micro_batch_size": actor.micro_batch_size,
                    "case": case,
                    **{key: metrics[key] for key in expected},
                    "loss_error": abs(
                        metrics["actor/policy_loss"] - expected["actor/policy_loss"]
                    ),
                    "norm_error": abs(
                        metrics["actor/grad_norm"] - expected["actor/grad_norm"]
                    ),
                    "max_grad_error": (grad - expected_grad).abs().max().item(),
                    "max_weight_error": (updated - expected_weight).abs().max().item(),
                }
            ),
            flush=True,
        )


def main():
    """Check the fixed global batch under one torchrun process per GPU."""
    device = torch.device(Worker.torch_device_type, int(os.environ["LOCAL_RANK"]))
    Worker.torch_platform.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    try:
        if dist.get_world_size() not in (1, 2, 8):
            raise ValueError("Use 1, 2 or 8 torchrun processes")
        load_user_extension_module()
        configs = [_config(size) for size in (1, 2, 4)]
        for case in ("valid", "partial", "empty"):
            batch = _batch(case)
            reference = _reference(batch)
            for cfg in configs:
                _check(case, cfg, device, batch, reference)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
