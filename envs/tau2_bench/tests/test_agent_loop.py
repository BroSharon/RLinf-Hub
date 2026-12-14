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

"""Check how the Retail agent reports session and cleanup failures."""

import asyncio
import logging
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from omegaconf import OmegaConf
from tau2_retail.agent_loop import RetailAgentLoopWorker
from tau2_retail.chat import LlamaRetailChat


def _worker(*replies):
    return SimpleNamespace(
        cfg=OmegaConf.create(
            {
                "runner": {"seq_length": 10},
                "algorithm": {"sampling_params": {"max_new_tokens": 3}},
            }
        ),
        _chat=LlamaRetailChat(object()),
        _request=AsyncMock(side_effect=replies),
    )


@pytest.mark.parametrize("error_type", [TimeoutError, asyncio.CancelledError])
def test_session_end_error_preserves_the_primary_error(error_type, caplog):
    primary_error = error_type("customer request interrupted")
    cleanup_error = RuntimeError("tool shutdown failed")
    worker = _worker(primary_error, cleanup_error)

    with pytest.raises(error_type) as error:
        asyncio.run(RetailAgentLoopWorker.run_one_query(worker, [], "{}"))

    assert error.value is primary_error
    start, end = worker._request.await_args_list
    assert start.args[1] == "session_start"
    assert end.args == (start.args[0], "session_end")
    cleanup_warnings = [
        record
        for record in caplog.records
        if record.name == "tau2_retail.agent_loop"
        and record.levelno == logging.WARNING
        and record.exc_info is not None
    ]
    assert len(cleanup_warnings) == 1
    assert cleanup_warnings[0].exc_info[1] is cleanup_error


def test_session_end_error_propagates_after_successful_rollout():
    cleanup_error = RuntimeError("tool shutdown failed")
    worker = _worker(
        {
            "done": True,
            "tools": [],
            "messages": [],
            "system_prompt": "policy",
            "reward": 1.0,
            "termination_reason": "user_stop",
        },
        cleanup_error,
    )

    with pytest.raises(RuntimeError) as error:
        asyncio.run(RetailAgentLoopWorker.run_one_query(worker, [], "{}"))

    assert error.value is cleanup_error


class _ToolChannels:
    def __init__(self):
        self.requests = asyncio.Queue()
        self.reads = asyncio.Queue()
        self.responses = defaultdict(asyncio.Queue)

    def put(self, request, *, async_op):
        return SimpleNamespace(async_wait=lambda: self.requests.put(request))

    def get(self, key, *, async_op):
        self.reads.put_nowait(key)
        return SimpleNamespace(async_wait=self.responses[key].get)

    def worker(self, timeout_s):
        return SimpleNamespace(
            _tool_in=self,
            tool_worker_output_channel=self,
            _tool_request_timeout_s=timeout_s,
        )


def test_cancelled_execute_cannot_deliver_a_late_reply_to_session_end():
    async def exercise():
        channels = _ToolChannels()
        worker = channels.worker(5)
        request = RetailAgentLoopWorker._request
        execute = asyncio.create_task(request(worker, "episode", "execute"))
        first_key = await channels.reads.get()
        try:
            execute.cancel()
            done, _ = await asyncio.wait({execute}, timeout=1)
            assert execute in done, "cancelled Retail request still waits for a reply"
            with pytest.raises(asyncio.CancelledError):
                await execute

            close = asyncio.create_task(request(worker, "episode", "session_end"))
            try:
                close_key = await channels.reads.get()
                assert close_key != first_key
                pending = await channels.requests.get(), await channels.requests.get()
                assert [item.session_id for item in pending] == ["episode", "episode"]
                assert [item.reply_key for item in pending] == [first_key, close_key]
                channels.responses[first_key].put_nowait(
                    SimpleNamespace(success=True, result={"late": True})
                )
                channels.responses[close_key].put_nowait(
                    SimpleNamespace(success=True, result={"closed": True})
                )
                assert await asyncio.wait_for(close, timeout=1) == {"closed": True}
            finally:
                close.cancel()
                await asyncio.gather(close, return_exceptions=True)
        finally:
            channels.responses[first_key].put_nowait(
                SimpleNamespace(success=True, result={})
            )
            await asyncio.gather(execute, return_exceptions=True)

    asyncio.run(exercise())


def test_tool_exchange_without_a_reply_times_out():
    async def exercise():
        channels = _ToolChannels()
        worker = channels.worker(0.02)
        task = asyncio.create_task(
            RetailAgentLoopWorker._request(worker, "episode", "session_start")
        )
        key = await channels.reads.get()
        try:
            done, _ = await asyncio.wait({task}, timeout=1)
            assert task in done, "Retail request has no reply deadline"
            with pytest.raises(TimeoutError, match="Retail session_start"):
                await task
        finally:
            channels.responses[key].put_nowait(SimpleNamespace(success=True, result={}))
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(exercise())
