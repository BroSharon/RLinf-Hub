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

"""Check the real RLinf request envelope without starting a Ray cluster."""

import asyncio
import threading
from collections import defaultdict
from types import SimpleNamespace

from rlinf.agents.tool_call.schema import ToolChannelRequest
from rlinf.workers.agent.tool_worker import ToolWorker
from tau2.data_model.message import AssistantMessage
from tau2.user import user_simulator
from tau2_retail.tool_worker import (
    RETAIL_TOOL,
    RetailToolRequest,
    RetailToolWorker,
    tool_worker_info,
)


class _AsyncChannel:
    def __init__(self):
        self._queues = defaultdict(asyncio.Queue)

    def get(self, key=None, *, async_op):
        assert async_op
        return SimpleNamespace(async_wait=self._queues[key].get)

    def put(self, item, key=None, *, async_op):
        assert async_op

        async def send():
            await self._queues[key].put(item)

        return SimpleNamespace(async_wait=send)


def test_worker_routes_session_requests(monkeypatch):
    # Only replace the Ray lifecycle and external model call; use the real session.
    monkeypatch.setattr(ToolWorker, "__init__", lambda self: None)

    def customer(**kwargs):
        return AssistantMessage.text("Please help with my order.")

    monkeypatch.setattr(user_simulator, "generate", customer)
    info = tool_worker_info()
    assert info.has_session and info.tool_names == [RETAIL_TOOL]

    async def exercise():
        inbox, outbox = _AsyncChannel(), _AsyncChannel()
        worker = RetailToolWorker("openai/test")
        worker.init_worker(inbox, outbox)
        worker.start_server()

        async def request(key, kind, *, reply_key=None, **args):
            if reply_key is None:
                message = ToolChannelRequest(key, kind, RETAIL_TOOL, args)
            else:
                message = RetailToolRequest(
                    key, kind, RETAIL_TOOL, args, reply_key=reply_key
                )
            await inbox.put(message, async_op=True).async_wait()
            return await asyncio.wait_for(
                outbox.get(reply_key or key, async_op=True).async_wait(), 30
            )

        try:
            args = {"language": "en", "task_id": "34", "seed": 42}
            assert (await request("episode-a", "session_start", **args)).success
            assert not (await request("episode-a", "session_start", **args)).success
            assert (await request("episode-b", "session_start", **args)).success
            assert (await request("episode-a", "session_end")).result == {
                "closed": True
            }
            assert (await request("episode-a", "session_end")).success
            reply = await request(
                "episode-b",
                "execute",
                reply_key="lookup-reply",
                assistant={
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "lookup",
                            "name": "get_order_details",
                            "arguments": {"order_id": "bad-order"},
                        }
                    ],
                },
            )
            assert reply.success and reply.result["messages"][0]["error"]
            assert not (await request("episode-a", "execute", assistant={})).success
            assert not (await request("episode-b", "execute", assistant={})).success
            assert not worker._sessions
            assert (await request("episode-c", "session_start", **args)).success
        finally:
            await worker.stop_server()
        assert not worker._sessions

    asyncio.run(exercise())


def test_worker_overlaps_sessions_and_drains_inflight_requests(monkeypatch):
    monkeypatch.setattr(ToolWorker, "__init__", lambda self: None)
    release = threading.Event()

    async def exercise():
        loop = asyncio.get_running_loop()
        started = asyncio.Event()
        both_started = threading.Barrier(
            2, action=lambda: loop.call_soon_threadsafe(started.set), timeout=15
        )

        def customer(**kwargs):
            both_started.wait()
            if not release.wait(timeout=15):
                raise RuntimeError("test did not release the customer providers")
            return AssistantMessage.text("Please help with my order.")

        monkeypatch.setattr(user_simulator, "generate", customer)
        inbox, outbox = _AsyncChannel(), _AsyncChannel()
        worker = RetailToolWorker("openai/test", max_inflight=2)
        worker.init_worker(inbox, outbox)
        worker.start_server()
        for key in ("episode-a", "episode-b"):
            request = ToolChannelRequest(
                key,
                "session_start",
                RETAIL_TOOL,
                {"language": "en", "task_id": "34", "seed": 42},
            )
            await inbox.put(request, async_op=True).async_wait()
        try:
            await asyncio.wait_for(started.wait(), 20)
            stop = asyncio.create_task(worker.stop_server())
            await asyncio.sleep(0)
            assert not stop.done()
            release.set()
            await asyncio.wait_for(stop, 20)
            for key in ("episode-a", "episode-b"):
                reply = await outbox.get(key, async_op=True).async_wait()
                assert reply.success
            assert not worker._sessions
        finally:
            release.set()
            await worker.stop_server()

    asyncio.run(exercise())
