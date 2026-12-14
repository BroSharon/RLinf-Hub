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

"""Test real Retail database changes with offline model-provider fixtures."""

import ast
import json
from types import SimpleNamespace

import pytest
from tau2.data_model.message import AssistantMessage
from tau2.evaluator import evaluator_nl_assertions
from tau2.user import user_simulator
from tau2_retail.chat import LlamaRetailChat
from tau2_retail.session import RetailSession


@pytest.fixture
def offline_providers(monkeypatch):
    def customer(*, messages, **kwargs):
        if any(message.content == "finished" for message in messages):
            return AssistantMessage.text(user_simulator.STOP)
        return AssistantMessage.text("Please help with my order.")

    def judge(*, messages, **kwargs):
        outcomes = ast.literal_eval(
            messages[-1].content.split("expectedOutcomes:", 1)[1].strip()
        )
        return AssistantMessage.text(
            json.dumps(
                {
                    "results": [
                        {
                            "expectedOutcome": outcome,
                            "reasoning": "Offline judge fixture",
                            "metExpectation": True,
                        }
                        for outcome in outcomes
                    ]
                }
            )
        )

    monkeypatch.setattr(user_simulator, "generate", customer)
    monkeypatch.setattr(evaluator_nl_assertions, "generate", judge)


@pytest.mark.parametrize(
    ("language", "task_id"), [("en", "34"), ("zh", "66_zh_identity")]
)
def test_stateful_retail_rewards(language, task_id, offline_providers):
    def open_session():
        return RetailSession(
            language=language, task_id=task_id, seed=42, user_model="openai/test"
        )

    success = open_session()
    failure = open_session()
    try:
        start = success.start()
        assert not start["done"] and start["reward"] is None
        assert start["system_prompt"] and start["tools"]
        assert start["messages"][-1]["role"] == "user"
        assert (
            success._orch.environment.tools.db is not failure._orch.environment.tools.db
        )
        changed = 0
        for action in success._orch.task.evaluation_criteria.actions:
            assert action.requestor == "assistant"
            response = success.step(
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": action.action_id,
                            "name": action.name,
                            "arguments": action.arguments,
                        }
                    ],
                }
            )
            assert not response["done"] and response["reward"] is None
            assert len(response["messages"]) == 1
            tool = response["messages"][0]
            assert tool["role"] == "tool" and tool["id"] == action.action_id
            changed += not tool["error"] and action.name in {
                "cancel_pending_order",
                "modify_pending_order_address",
            }
        assert changed > 0
        wrong = failure.step(
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "invalid-order",
                        "name": "get_order_details",
                        "arguments": {"order_id": "not-an-order"},
                    }
                ],
            }
        )
        assert wrong["messages"][0]["error"] and not wrong["done"]
        for session, expected in ((success, 1.0), (failure, 0.0)):
            final = session.step({"role": "assistant", "content": "finished"})
            assert final["done"] and final["termination_reason"] == "user_stop"
            assert final["messages"][-1]["role"] == "user"
            assert final["reward"] == expected
            with pytest.raises(ValueError, match="no longer"):
                session.step({"role": "assistant", "content": "again"})
    finally:
        success.close()
        failure.close()


@pytest.mark.parametrize(
    ("language", "task_id"), [("en", "34"), ("zh", "66_zh_identity")]
)
def test_policy_rollout_keeps_tool_results_in_prompt(
    language, task_id, offline_providers
):
    session = RetailSession(
        language=language, task_id=task_id, seed=42, user_model="openai/test"
    )
    actions = session._orch.task.evaluation_criteria.actions
    inputs = []
    completions = [
        json.dumps({"name": a.name, "parameters": a.arguments}) for a in actions
    ]
    completions.append("finished")

    def encode(messages, **kwargs):
        assert kwargs["tools"] and kwargs["add_generation_prompt"]
        inputs.append([dict(message) for message in messages])
        return {"input_ids": [101, len(inputs)]}

    tokenizer = SimpleNamespace(
        apply_chat_template=encode,
        decode=lambda ids, **kwargs: completions[ids[0]],
    )
    chat = LlamaRetailChat(tokenizer)
    turns = []
    try:
        state = session.start()
        messages, tools = chat.start(state), state["tools"]
        for turn in range(len(completions)):
            if state["done"]:
                break
            prompt_ids = chat.encode(messages, tools)
            response_ids = [prompt_ids[1] - 1, 102]
            assistant = chat.decode(response_ids, turn=turn)
            turns.append((prompt_ids, response_ids, assistant))
            state = session.step(assistant)
            chat.advance(messages, assistant, state)
    finally:
        session.close()
    assert state["done"] and state["reward"] == 1.0
    assert messages[-2]["content"] == "finished"
    assert messages[-1]["role"] == "user"
    assert inputs[0][-1]["role"] == "user"
    assert inputs[1][-1]["role"] == "tool" and inputs[1][-1]["content"]
    assert inputs[1][-1]["tool_call_id"] == turns[0][2]["tool_calls"][0]["id"]
    for index, (prompt_ids, response_ids, _) in enumerate(turns):
        assert prompt_ids == [101, index + 1]
        assert response_ids == [index, 102]
    assert session._closed


def test_chat_handles_empty_and_legacy_tool_arguments():
    calls = 0

    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            nonlocal calls
            calls += 1
            return {"input_ids": list(range(3 * len(messages)))}

        def decode(self, ids, **kwargs):
            if ids == [0]:
                return ""
            return json.dumps(
                {"name": "get_order_details", "arguments": '{"order_id": "#W1006327"}'}
            )

    chat = LlamaRetailChat(Tokenizer())
    assert chat.decode([0], turn=0) == {"role": "assistant", "content": "..."}
    decoded = chat.decode([1], turn=1)
    assert decoded["tool_calls"][0]["arguments"] == {"order_id": "#W1006327"}
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    assert chat.encode(messages, []) == [0, 1, 2, 3, 4, 5]
    assert chat.encode(messages, []) == [0, 1, 2, 3, 4, 5]
    assert calls == 1
    long_msgs = [
        *messages,
        {"role": "assistant", "content": "a"},
        {"role": "user", "content": "u2"},
    ]
    assert len(chat.encode(long_msgs, [], max_tokens=6)) <= 6


def test_registered_retail_whitebox_parser():
    import asyncio
    import copy

    from rlinf.algorithms.registry import get_toolcall_parser
    from tau2_retail import register
    from tau2_retail.chat import _probe_template_split
    from tau2_retail.session import _retail_bundle

    register()
    parser = get_toolcall_parser("retail-json")
    for payload in (
        json.dumps(
            {"name": "get_order_details", "parameters": {"order_id": "#W1006327"}}
        ),
        '<tool_call>{"name": "get_order_details", "arguments": "{\\"order_id\\": \\"#W1006327\\"}"}</tool_call>',
    ):
        content, requests = asyncio.run(parser(payload))
        assert content == "" and len(requests) == 1
        assert requests[0].name == "get_order_details"
        assert requests[0].arguments == {"order_id": "#W1006327"}
    assert get_toolcall_parser("qwen2.5") is not None

    _, env_kwargs = _retail_bundle("en")
    db_a = env_kwargs["db"].model_copy(deep=True)
    db_b = copy.deepcopy(env_kwargs["db"]).model_copy(deep=True)
    assert db_a is not db_b and db_a.orders is not db_b.orders

    class AdditiveTokenizer:
        chat_template = "stub-additive"

        def apply_chat_template(
            self, messages, tools=None, add_generation_prompt=True, **kw
        ):
            ids = [10]
            for idx, msg in enumerate(messages):
                if idx == 0 and tools:
                    ids.extend([900 + len(tools)])
                ids.extend(
                    [ord(ch) for ch in msg["role"][:1] + str(msg.get("content", ""))]
                )
                if calls := msg.get("tool_calls"):
                    ids.append(len(calls[0]["function"]["name"]))
            if add_generation_prompt:
                ids.extend([99, 100])
            return {"input_ids": ids}

    tok = AdditiveTokenizer()
    assert _probe_template_split(tok) == (2, 2)
    chat = LlamaRetailChat(tok)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_order_details",
                "description": "d",
                "parameters": {},
            },
        }
    ]
    history = [
        {"role": "system", "content": "policy"},
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "1",
                    "type": "function",
                    "function": {"name": "get_order_details", "arguments": {}},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "1", "content": "ok"},
    ]
    assert (
        chat.encode(history, tools)
        == tok.apply_chat_template(history, tools=tools, add_generation_prompt=True)[
            "input_ids"
        ]
    )


def test_chat_uses_full_rendering_when_tokenizer_rejects_probe(caplog):
    class FullPromptTokenizer:
        chat_template = "requires-user-message"

        def apply_chat_template(self, messages, **kwargs):
            if len(messages) == 1:
                raise ValueError("A user message is required")
            return {"input_ids": [101, 102]}

    messages = [
        {"role": "system", "content": "policy"},
        {"role": "user", "content": "hi"},
    ]
    with caplog.at_level("DEBUG", logger="tau2_retail.chat"):
        chat = LlamaRetailChat(FullPromptTokenizer())

    assert chat.encode(messages, []) == [101, 102]
    assert "Retail template probe failed; using full prompt rendering" in caplog.text
    assert "ValueError: A user message is required" in caplog.text
