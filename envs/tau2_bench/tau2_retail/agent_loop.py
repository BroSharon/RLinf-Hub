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

"""Drive Retail through RLinf's stateful tools and token generation channels."""

import asyncio
import json
import logging
from typing import Literal
from uuid import uuid4

from omegaconf import OmegaConf
from rlinf.algorithms.registry import get_toolcall_parser
from rlinf.workers.agent.agent_loop import (
    AgentLoopOutput,
    MultiAgentLoopOutput,
    MultiAgentLoopWorker,
)

from . import register
from .chat import LlamaRetailChat
from .tool_worker import RETAIL_TOOL, RetailToolRequest

logger = logging.getLogger(__name__)


class RetailAgentLoopWorker(MultiAgentLoopWorker):
    """Produce one RLinf training row per sampled assistant turn."""

    def __init__(self, cfg, placement) -> None:
        register()
        super().__init__(cfg, placement)
        if self.toolcall_parser is None:
            self.toolcall_parser = get_toolcall_parser("retail-json")
        self._chat, self._tool_in = LlamaRetailChat(self.tokenizer), None
        self.extra_keys_traj = ["termination_reason"]
        timeout_s = cfg.agentloop.get("tool_request_timeout_s", 300)
        if type(timeout_s) not in (int, float) or not 0 < timeout_s < float("inf"):
            raise ValueError(
                "Retail tool_request_timeout_s must be positive and finite"
            )
        self._tool_request_timeout_s = timeout_s

    def gen_extra_fields(
        self, task_results: list[MultiAgentLoopOutput], answer: str
    ) -> tuple[dict | None, dict | None, dict | None, dict]:
        """Identify the one trainable assistant in each Retail trajectory."""
        turn, trajectory, group, train = super().gen_extra_fields(task_results, answer)
        if not self.is_eval:
            train["idx_to_sub_traj"] = [0] * sum(
                len(r.single_turn_outputs) for r in task_results
            )
        return turn, trajectory, group, train

    def get_rollout_metrics(self, rollout_result) -> dict:
        """Separate normal stops from step and context limits."""
        reasons = (rollout_result.extra_fields_traj or {}).get(
            "termination_reason"
        ) or []
        if not reasons:
            return {}
        clean = sum(reason in {"user_stop", "agent_stop"} for reason in reasons)
        episodes = len(reasons)
        # RLinf drops unprefixed keys and merges weighted means across groups.
        return {
            "__mean__/retail/clean_stop_rate": (clean, episodes),
            "__mean__/retail/mean_turns": (rollout_result.num_sequence, episodes),
            "__mean__/retail/max_steps_rate": (reasons.count("max_steps"), episodes),
            "__mean__/retail/max_length_rate": (reasons.count("max_length"), episodes),
        }

    async def _request(
        self,
        session_id: str,
        kind: Literal["session_start", "execute", "session_end"],
        args: dict | None = None,
    ) -> dict:
        if self._tool_in is None:
            self._tool_in = self.tool_channel_info_map[
                self.tool_name_map[RETAIL_TOOL]
            ].input_channel

        # One session can have a cancelled request followed by a close. A late
        # response to that request must not satisfy the close's receive.
        req = RetailToolRequest(
            session_id, kind, RETAIL_TOOL, args, reply_key=uuid4().hex
        )
        timeout_s = self._tool_request_timeout_s
        if kind == "session_end":
            timeout_s = min(timeout_s, 30)
        try:
            async with asyncio.timeout(timeout_s):
                await self._tool_in.put(req, async_op=True).async_wait()
                reply = await self.tool_worker_output_channel.get(
                    req.reply_key, async_op=True
                ).async_wait()
        except TimeoutError as exc:
            raise TimeoutError(
                f"Retail {kind} timed out after {timeout_s:g} s"
            ) from exc
        if not reply.success:
            raise RuntimeError(f"Retail {kind} failed: {reply.result}")
        return reply.result

    async def run_one_query(
        self, prompt_ids: list[int], answer: str
    ) -> MultiAgentLoopOutput:
        """Read task metadata from answer; construct prompts from the live session."""
        session_id, turns = uuid4().hex, []
        max_new = self.cfg.algorithm.sampling_params.max_new_tokens
        seq_len = self.cfg.runner.seq_length
        prompt_cap = min(
            seq_len - 1,
            OmegaConf.select(self.cfg, "data.max_prompt_length", default=seq_len - 1),
        )
        succeeded = False
        try:
            state = await self._request(session_id, "session_start", json.loads(answer))
            messages, tools = self._chat.start(state), state["tools"]
            while not state["done"]:
                prompt_ids = self._chat.encode(messages, tools, max_tokens=prompt_cap)
                budget = min(max_new, seq_len - len(prompt_ids))
                if len(prompt_ids) > prompt_cap or budget < 1:
                    if not turns or self.is_eval:
                        raise ValueError(
                            f"Retail prompt has {len(prompt_ids)} tokens; "
                            f"prompt cap is {prompt_cap} and generation budget is {budget}"
                        )
                    turns[-1].is_end = True
                    state = {"reward": 0.0, "termination_reason": "max_length"}
                    break
                generated = await self.generate(
                    prompt_ids, sampling_params={"max_new_tokens": budget}
                )
                response_ids = generated["output_ids"]
                assistant = await self._chat.parse_turn(
                    response_ids, turn=len(turns), parser=self.toolcall_parser
                )
                state = await self._request(
                    session_id, "execute", {"assistant": assistant}
                )
                self._chat.advance(messages, assistant, state)
                turns.append(
                    AgentLoopOutput(
                        prompt_ids=prompt_ids,
                        response_ids=response_ids,
                        response_logprobs=generated.get("logprobs")
                        if self.return_logprobs
                        else None,
                        is_end=state["done"],
                        version_start=generated.get("version_start"),
                        version_end=generated.get("version_end"),
                    )
                )
            # Propagate the episode-level reward to each assistant turn for training.
            for turn in turns:
                turn.reward_score = state["reward"]
            result = MultiAgentLoopOutput(
                single_turn_outputs=turns,
                extra_fields={"termination_reason": state["termination_reason"]},
            )
            succeeded = True
            return result
        finally:
            try:
                await self._request(session_id, "session_end")
            except Exception:
                if succeeded:
                    raise
                # Report cleanup without replacing the original error or cancellation.
                logger.warning(
                    "Failed to close Retail session %s", session_id, exc_info=True
                )


def launch_retail_workers(
    cfg,
    placement,
    cluster,
    *,
    weight_reload: str | None,
    rollout_group_name: str,
    agent_group_name: str,
    single_agent_node: bool = False,
):
    """Launch RLinf rollout, RetailAgentLoopWorker, and RetailToolWorker groups."""
    from rlinf.scheduler import NodePlacementStrategy
    from rlinf.workers.rollout.utils import get_rollout_backend_worker

    from . import tool_worker

    worker_args = OmegaConf.to_container(
        cfg.tools.retail, resolve=True, throw_on_missing=True
    )
    rollout_strategy = placement.get_strategy("rollout")
    rollout_cls = get_rollout_backend_worker(cfg)
    rollout = rollout_cls.create_group(
        cfg, placement, weight_reload=weight_reload
    ).launch(cluster, name=rollout_group_name, placement_strategy=rollout_strategy)
    nodes = [proc.cluster_node_rank for proc in rollout_strategy.get_placement(cluster)]
    agent_nodes = nodes[:1] if single_agent_node else nodes
    agent = RetailAgentLoopWorker.create_group(cfg, placement).launch(
        cluster,
        name=agent_group_name,
        placement_strategy=NodePlacementStrategy(agent_nodes),
    )
    tool = tool_worker.RetailToolWorker.create_group(**worker_args).launch(
        cluster, name="RetailTool", placement_strategy=NodePlacementStrategy([0])
    )
    return rollout, agent, tool
