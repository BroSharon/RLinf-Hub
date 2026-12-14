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


"""Regressions for captured tool calls and Retail's live tool boundary."""

import asyncio
import json

import pytest
from rlinf.algorithms.registry import get_toolcall_parser
from tau2.data_model.message import AssistantMessage
from tau2.user import user_simulator
from tau2_retail import register
from tau2_retail.chat import LlamaRetailChat, parse_retail_call
from tau2_retail.session import RetailSession


def _render_lookup(arguments, form):
    name = "find_user_id_by_name_zip"
    payload = json.dumps({"type": "function", "name": name, "parameters": arguments})
    if form == "function":
        return f"{name}({json.dumps(arguments)})"
    if form == "fenced":
        return f"```json\n{payload}\n```\n\nI can help verify your account."
    return payload


@pytest.mark.parametrize("form", ["json", "function", "fenced"])
def test_retail_parser_executes_lookup_and_keeps_tool_feedback(form, monkeypatch):
    monkeypatch.setattr(
        user_simulator,
        "generate",
        lambda **kwargs: AssistantMessage.text("Please help."),
    )
    register()

    class Tokenizer:
        def decode(self, ids, **kwargs):
            return raw

    chat = LlamaRetailChat(Tokenizer())
    session = RetailSession(
        language="en", task_id="34", seed=42, user_model="openai/test"
    )
    try:
        state = session.start()
        messages = chat.start(state)
        args = session._orch.task.evaluation_criteria.actions[0].arguments
        raw = _render_lookup(args, form)
        turn = asyncio.run(
            chat.parse_turn([1], turn=0, parser=get_toolcall_parser("retail-json"))
        )
        assert chat.decode([1], turn=0) == turn
        assert turn["tool_calls"][0]["arguments"] == args
        state = session.step(turn)
        assert not state["done"] and not state["messages"][0]["error"]
        chat.advance(messages, turn, state)
        assert messages[-1]["role"] == "tool" and messages[-1]["content"]
        assert messages[-1]["tool_call_id"] == turn["tool_calls"][0]["id"]
    finally:
        session.close()


@pytest.mark.parametrize(
    "raw",
    [
        'lookup({"x": other()})',
        'lookup({"x": 1})\nlookup({"x": 2})',
        'Example:\n```json\n{"name":"lookup","arguments":{}}\n```',
        '```json\n{"name":"lookup","arguments":{}}\n```\n```json\n{}\n```',
        '```json\n{"name":"lookup","arguments":{}}',
    ],
)
def test_non_action_or_ambiguous_text_stays_text(raw):
    assert parse_retail_call(raw) == (raw, None)


@pytest.mark.parametrize(
    ("bad_call", "error"),
    [
        ('{"name":"validate_user_identity","parameters":{}}', "not found"),
        ("transfer_to_human_agents({})", "summary"),
        ('get_order_details({"order_id":"#W0000000"})', "Order not found"),
    ],
)
def test_invalid_tools_return_recoverable_feedback(bad_call, error, monkeypatch):
    monkeypatch.setattr(
        user_simulator,
        "generate",
        lambda **kwargs: AssistantMessage.text("Please help."),
    )
    raw = bad_call

    class Tokenizer:
        def decode(self, ids, **kwargs):
            return raw

    chat = LlamaRetailChat(Tokenizer())
    session = RetailSession(
        language="en", task_id="34", seed=42, user_model="openai/test"
    )
    try:
        start = session.start()
        messages = chat.start(start)
        turn = chat.decode([1], turn=0)
        failed = session.step(turn)
        assert not failed["done"] and failed["messages"][0]["error"]
        chat.advance(messages, turn, failed)
        assert messages[-1]["role"] == "tool" and error in messages[-1]["content"]

        expected = session._orch.task.evaluation_criteria.actions[0].arguments
        raw = _render_lookup(expected, "function")
        retry = session.step(chat.decode([2], turn=1))
        assert not retry["done"] and not retry["messages"][0]["error"]
    finally:
        session.close()


def test_rlinf_receives_distinct_real_db_rewards(monkeypatch):
    from types import SimpleNamespace

    from omegaconf import OmegaConf
    from rlinf.agents.tool_call.schema import ToolChannelRequest
    from rlinf.workers.agent.tool_worker import ToolWorker
    from tau2_retail.agent_loop import RetailAgentLoopWorker
    from tau2_retail.session import _task_spec
    from tau2_retail.tool_worker import RETAIL_TOOL, RetailToolWorker

    def customer(*, messages, **kwargs):
        text = "Please help."
        if any(message.content == "finished" for message in messages):
            text = user_simulator.STOP
        return AssistantMessage.text(text)

    monkeypatch.setattr(user_simulator, "generate", customer)
    monkeypatch.setattr(ToolWorker, "__init__", lambda self: None)
    register()
    tool = RetailToolWorker("openai/test")
    _, task, *_ = _task_spec("en", "34", 42)
    actions = task.evaluation_criteria.actions
    good = [f"{a.name}({json.dumps(a.arguments)})" for a in actions] + ["finished"]
    bad = ['get_order_details({"order_id":"#W0000000"})', "finished"]

    async def request(session_id, kind, args=None):
        response = tool._dispatch(
            ToolChannelRequest(session_id, kind, RETAIL_TOOL, args)
        )
        assert response.success
        return response.result

    async def episode(outputs):
        class Tokenizer:
            def apply_chat_template(self, messages, **kwargs):
                return {"input_ids": [1]}

            def decode(self, ids, **kwargs):
                return outputs[ids[0]]

        next_token = iter(range(len(outputs)))

        async def generate(prompt_ids, **kwargs):
            return {"output_ids": [next(next_token)]}

        worker = SimpleNamespace(
            cfg=OmegaConf.create(
                {
                    "runner": {"seq_length": 8192},
                    "algorithm": {"sampling_params": {"max_new_tokens": 128}},
                }
            ),
            _chat=LlamaRetailChat(Tokenizer()),
            _request=request,
            generate=generate,
            toolcall_parser=get_toolcall_parser("retail-json"),
            return_logprobs=False,
            is_eval=False,
        )
        return await RetailAgentLoopWorker.run_one_query(
            worker, [], json.dumps({"language": "en", "task_id": "34", "seed": 42})
        )

    for outputs, expected in ((good, 1.0), (bad, 0.0)):
        result = asyncio.run(episode(outputs))
        turns = result.single_turn_outputs
        assert result.extra_fields["termination_reason"] == "user_stop"
        assert len(turns) == len(outputs) and turns[-1].is_end
        assert [turn.reward_score for turn in turns] == [expected] * len(turns)
        assert not tool._sessions


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ('{"orders":["#W123"]}', {"orders": ["#W123"]}),
        ('[{"id":"#W123"}]', [{"id": "#W123"}]),
        ("Error: Order not found", "Error: Order not found"),
        ("12345", "12345"),
        ("{not JSON}", "{not JSON}"),
    ],
)
def test_format_tool_result_for_native_json_template(payload, expected):
    message = {"role": "tool", "id": "retail-call-4", "content": payload}
    rendered = LlamaRetailChat.format_message(message)
    assert rendered == {
        "role": "tool",
        "tool_call_id": "retail-call-4",
        "content": expected,
    }
    assert message["content"] == payload
