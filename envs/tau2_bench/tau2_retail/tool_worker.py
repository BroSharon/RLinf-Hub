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

"""Serve Retail episodes over RLinf's stateful tool channel."""

from __future__ import annotations

import asyncio
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from rlinf.agents.tool_call.schema import ToolChannelRequest, ToolChannelResponse
from rlinf.workers.agent.tool_worker import ToolWorker, ToolWorkerInfo

from .session import RetailSession

RETAIL_TOOL = "tau2_retail"


@dataclass
class RetailToolRequest(ToolChannelRequest):
    """Keep reply correlation independent of the session's dispatch order."""

    reply_key: str = field(kw_only=True)


def tool_worker_info() -> ToolWorkerInfo:
    """Describe the multiplexed Retail endpoint to AgentRunner."""
    return ToolWorkerInfo(tool_names=[RETAIL_TOOL], has_session=True)


class RetailToolWorker(ToolWorker):
    """Own Retail sessions and dispatch typed assistant turns to them."""

    def __init__(
        self,
        user_model: str,
        user_model_args: dict[str, Any] | None = None,
        *,
        max_steps: int = 100,
        max_inflight: int = 1,
    ) -> None:
        super().__init__()
        if max_inflight < 1:
            raise ValueError("Retail max_inflight must be positive")
        self._user_model = user_model
        self._user_model_args = dict(user_model_args or {})
        self._max_steps, self._max_inflight = max_steps, max_inflight
        self._sessions: dict[str, RetailSession] = {}
        self._server: asyncio.Task | None = None

    def start_server(self) -> None:
        """Start the asynchronous request loop on this worker."""
        if self._server is None or self._server.done():
            self._server = asyncio.create_task(self._serve())

    async def stop_server(self) -> None:
        """Stop accepting requests and release all live session objects."""
        if (server := self._server) is not None:
            self._server = None
            server.cancel()
            await asyncio.gather(server, return_exceptions=True)
        while self._sessions:
            self._sessions.popitem()[1].close()

    def _dispatch(self, request: ToolChannelRequest) -> ToolChannelResponse:
        key, args = request.session_id, request.tool_args or {}
        if request.tool_name != RETAIL_TOOL or not key:
            raise ValueError(
                "Expected the tau2_retail endpoint and a nonempty session ID"
            )
        if request.request_type == "session_start":
            if key in self._sessions:
                raise ValueError(f"Retail session already exists: {key}")
            self._sessions[key] = session = RetailSession(
                language=args["language"],
                task_id=args["task_id"],
                seed=args["seed"],
                user_model=self._user_model,
                user_model_args=self._user_model_args,
                max_steps=self._max_steps,
            )
            result = session.start()
        elif request.request_type == "execute":
            session = self._sessions[key]
            try:
                result = session.step(args["assistant"])
            except Exception:
                self._sessions.pop(key, None)
                session.close()
                raise
        elif request.request_type == "session_end":
            if (session := self._sessions.pop(key, None)) is not None:
                session.close()
            result = {"closed": True}
        else:
            raise ValueError(f"Unknown Retail request type: {request.request_type!r}")
        return ToolChannelResponse(success=True, result=result)

    async def _serve(self) -> None:
        # Serialize each session while bounding concurrent dispatches across sessions.
        semaphore = asyncio.Semaphore(self._max_inflight)
        inflight: set[asyncio.Task] = set()
        locks: dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)

        async def respond(request: ToolChannelRequest) -> None:
            lock = locks[request.session_id]
            async with lock:
                try:
                    async with semaphore:
                        response = await asyncio.to_thread(self._dispatch, request)
                except Exception as exc:  # noqa: BLE001
                    response = ToolChannelResponse(success=False, result=str(exc))
                reply_key = (
                    request.reply_key
                    if isinstance(request, RetailToolRequest)
                    else request.session_id
                )
                await self.output_channel.put(
                    response, key=reply_key, async_op=True
                ).async_wait()
            if request.request_type == "session_end" and not lock.locked():
                locks.pop(request.session_id, None)

        try:
            while True:
                request = await self.input_channel.get(async_op=True).async_wait()
                task = asyncio.create_task(respond(request))
                inflight.add(task)
                task.add_done_callback(inflight.discard)
        finally:
            await asyncio.gather(*inflight, return_exceptions=True)
