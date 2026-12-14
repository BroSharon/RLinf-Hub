# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


"""Single-GPU acceptance fixture for Retail reward, optimization, and sync."""

import json
import math
import os
from collections import Counter
from contextvars import ContextVar
from pathlib import Path

import ray
import torch
from hydra import compose, initialize_config_dir
from rlinf.workers.actor import ma_fsdp_actor_worker
from rlinf.workers.rollout.sglang import sglang_worker
from sglang.srt.managers.io_struct import GetWeightsByNameReqInput
from tau2.data_model.message import AssistantMessage
from tau2.user import user_simulator
from tau2_retail import agent_loop, tool_worker
from tau2_retail.session import _task_spec

WEIGHT_NAME = "model.layers.0.self_attn.q_proj.weight"
SAMPLE_ROWS = 16
responses = ContextVar("retail_acceptance_responses")


def _out():
    return Path(os.environ["RETAIL_ACCEPTANCE_OUT"])


def _write(name, value):
    (_out() / name).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def _read(name):
    return json.loads((_out() / name).read_text(encoding="utf-8"))


def _customer(*, messages, **kwargs):
    if any(msg.content == "finished" for msg in messages):
        return AssistantMessage.text(user_simulator.STOP)
    return AssistantMessage.text("Please help with my order.")


class FixedCustomer(tool_worker.RetailToolWorker):
    def _dispatch(self, request):
        user_simulator.generate = _customer
        return super()._dispatch(request)


class ReplayAgent(agent_loop.RetailAgentLoopWorker):
    def __init__(self, cfg, placement):
        super().__init__(cfg, placement)
        self._replays = Counter()

    async def run_one_query(self, prompt_ids, answer):
        request = json.loads(answer)
        key = request["language"], str(request["task_id"])
        index = self._replays[key]
        self._replays[key] += 1
        # Replay success/failure actions; rewards still come from the Retail evaluator.
        if index % 2 == 0:
            _, task, *_ = _task_spec(*key, request["seed"])
            calls = [(a.name, a.arguments) for a in task.evaluation_criteria.actions]
        else:
            calls = [("get_order_details", {"order_id": "#W0000000"})]
        texts = [json.dumps({"name": name, "parameters": args}) for name, args in calls]
        texts.append("finished")
        eot = self.tokenizer.convert_tokens_to_ids("<|eot_id|>")
        stream = iter(
            self.tokenizer.encode(text, add_special_tokens=False) + [eot]
            for text in texts
        )
        token = responses.set(stream)
        try:
            result = await super().run_one_query(prompt_ids, answer)
        finally:
            responses.reset(token)
        expected = float(index % 2 == 0)
        turns = result.single_turn_outputs
        if (
            result.extra_fields["termination_reason"] != "user_stop"
            or not turns[-1].is_end
            or any(turn.reward_score != expected for turn in turns)
        ):
            raise RuntimeError(
                f"Retail replay {index} did not finish with reward {expected}"
            )
        _write(
            f"replay-{index}.json",
            {"reward": turns[-1].reward_score, "turns": len(turns)},
        )
        return result

    async def generate(self, prompt_ids, *, sampling_params=None, **kwargs):
        ids = next(responses.get())
        if len(ids) > sampling_params["max_new_tokens"]:
            raise RuntimeError("Replay output exceeds the generation budget")
        return {"output_ids": ids}


class CheckedActor(ma_fsdp_actor_worker.MAFSDPActor):
    def training_step(self, batch):
        param = next(
            p for name, p in self.model.named_parameters() if name.endswith(WEIGHT_NAME)
        )

        def sample():
            local = param.detach()
            if hasattr(local, "to_local"):
                local = local.to_local()
            return local[:SAMPLE_ROWS].to(dtype=torch.bfloat16, device="cpu").clone()

        before = sample()
        metrics = super().training_step(batch)
        after = sample()
        grad = float(metrics["actor/grad_norm"])
        changed = int(torch.count_nonzero(before != after))
        if not math.isfinite(grad) or grad <= 0 or changed == 0:
            raise RuntimeError(
                f"Actor did not update: grad_norm={grad}, changed_values={changed}"
            )
        step = getattr(self, "_acceptance_step", 0) + 1
        self._acceptance_step = step
        _write(f"step-{step}.json", {"grad_norm": grad, "bf16_values_changed": changed})
        _write("actor-slice.json", {"step": step, "values": after.tolist()})
        return metrics


class CheckedRollout(sglang_worker.SGLangWorker):
    async def sync_model_from_actor(self, version=None):
        await super().sync_model_from_actor(version=version)
        if (
            not self._is_model_instance_entry
            or not (_out() / "actor-slice.json").is_file()
        ):
            return
        actor = _read("actor-slice.json")
        # This checks one weight slice, not full-model train/inference parity.
        values = await self._backend.engine.tokenizer_manager.get_weights_by_name(
            GetWeightsByNameReqInput(name=WEIGHT_NAME, truncate_size=SAMPLE_ROWS), None
        )
        expected = torch.tensor(actor["values"], dtype=torch.bfloat16)
        if values is None or not torch.equal(
            torch.tensor(values, dtype=torch.bfloat16), expected
        ):
            raise RuntimeError(
                f"SGLang readback differs from actor step {actor['step']}"
            )
        _write(
            "sync.json",
            {
                "after_step": actor["step"],
                "tensor": WEIGHT_NAME,
                "shape": list(expected.shape),
                "exact_bf16_match": True,
            },
        )


def main():
    accelerator = torch.accelerator.current_accelerator()
    if (
        accelerator is None
        or accelerator.type != "cuda"
        or torch.accelerator.device_count() != 1
    ):
        raise RuntimeError("Retail acceptance requires exactly one visible CUDA GPU")
    ma_fsdp_actor_worker.MAFSDPActor = CheckedActor
    sglang_worker.SGLangWorker = CheckedRollout
    agent_loop.RetailAgentLoopWorker = ReplayAgent
    tool_worker.RetailToolWorker = FixedCustomer
    from tau2_retail.train import run

    config_dir = Path(__file__).resolve().parents[1] / "configs"
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        cfg = compose(
            config_name="retail_train",
            overrides=[
                "algorithm.group_size=2",
                "algorithm.sampling_params.max_new_tokens=256",
                "data.rollout_batch_size=1",
                "~data.train_tasks.zh",
                "tools.retail.max_steps=48",
                "tools.retail.max_inflight=2",
                "rollout.gpu_memory_utilization=0.35",
                "rollout.cuda_graph_max_bs=2",
                "rollout.max_running_requests=4",
                "actor.optim.lr=0.0003",
                "runner.max_steps=2",
                "runner.max_epochs=2",
            ],
        )
    cfg.runner.logger.log_path = str(_out() / "train-logs")
    try:
        run(cfg)
    finally:
        ray.shutdown()

    rewards = [_read(f"replay-{i}.json")["reward"] for i in range(4)]
    sync = _read("sync.json")
    if (
        rewards != [1.0, 0.0, 1.0, 0.0]
        or sync["after_step"] != 1
        or not sync["exact_bf16_match"]
    ):
        raise RuntimeError(
            "Missing mixed Retail rewards or exact post-update SGLang readback"
        )
    _write(
        "acceptance.json",
        {
            "passed": True,
            "retail_reward_groups": [rewards[:2], rewards[2:]],
            "actor_updates": [_read(f"step-{i}.json") for i in (1, 2)],
            "sglang_readback": sync,
        },
    )
