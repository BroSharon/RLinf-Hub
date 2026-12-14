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

"""Test that prompt trimming preserves the maximum recent Retail history."""

import pytest
from tau2_retail.chat import LlamaRetailChat


class MessageTokenizer:
    """Assign a distinct token to each message without loading a checkpoint."""

    def apply_chat_template(self, messages, **kwargs):
        return {"input_ids": [int(message["content"]) for message in messages]}


@pytest.mark.parametrize(
    ("max_tokens", "expected"),
    [
        (None, [1, 2, 3, 4, 5, 6, 7, 8]),
        (8, [1, 2, 3, 4, 5, 6, 7, 8]),
        (5, [1, 5, 6, 7, 8]),
        (4, [1, 8]),
        (1, [1, 8]),
    ],
)
def test_chat_trimming_retains_most_recent_complete_turns(max_tokens, expected):
    messages = [
        {"role": "system", "content": "1"},
        {"role": "user", "content": "2"},
        {"role": "assistant", "content": "3"},
        {"role": "tool", "tool_call_id": "call-1", "content": "4"},
        {"role": "user", "content": "5"},
        {"role": "assistant", "content": "6"},
        {"role": "tool", "tool_call_id": "call-2", "content": "7"},
        {"role": "user", "content": "8"},
    ]
    chat = LlamaRetailChat(MessageTokenizer())

    assert chat.encode(messages, [], max_tokens=max_tokens) == expected


@pytest.mark.parametrize("split", [None, (1, 1)])
def test_prompt_cache_accounts_for_schema_changes(split):
    class ToolTokenizer:
        def apply_chat_template(self, messages, tools=None, **kwargs):
            prefix = [1, ord(tools[0]["function"]["description"])] if tools else [1]
            return {"input_ids": [*prefix, *([2] * (len(messages) - 1)), 3]}

    chat = LlamaRetailChat(ToolTokenizer())
    chat._split = split
    messages = [
        {"role": "system", "content": "policy"},
        {"role": "user", "content": "hi"},
    ]
    tools = [{"function": {"name": "lookup", "description": "A"}}]
    assert ord("A") in chat.encode(messages, tools)
    tools[0]["function"]["description"] = "B"
    assert ord("B") in chat.encode(messages, tools)


def test_agent_loop_does_not_generate_past_configured_prompt_cap():
    import asyncio
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from omegaconf import OmegaConf
    from tau2_retail.agent_loop import RetailAgentLoopWorker

    request = AsyncMock(
        return_value={
            "done": False,
            "tools": [],
            "messages": [
                {"role": "user", "content": "2"},
            ],
            "system_prompt": "1",
        }
    )
    generate = AsyncMock()
    worker = SimpleNamespace(
        cfg=OmegaConf.create(
            {
                "runner": {"seq_length": 10},
                "data": {"max_prompt_length": 1},
                "algorithm": {"sampling_params": {"max_new_tokens": 3}},
            }
        ),
        _chat=LlamaRetailChat(MessageTokenizer()),
        _request=request,
        generate=generate,
    )
    with pytest.raises(ValueError, match="prompt cap is 1"):
        asyncio.run(RetailAgentLoopWorker.run_one_query(worker, [], "{}"))
    generate.assert_not_called()
    assert [call.args[1] for call in request.await_args_list] == [
        "session_start",
        "session_end",
    ]
