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

"""Text-only Retail sessions and RLinf registration helpers."""

from __future__ import annotations

import os

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")


def register() -> None:
    """Idempotently register Retail model and White-Box tool-call parser hooks."""
    import rlinf.agents.tool_call.parsers  # noqa: F401
    from rlinf.agents.tool_call.schema import ToolRequest
    from rlinf.algorithms.registry import register_toolcall_parser
    from rlinf.config import SupportedModel

    from .chat import parse_retail_call

    @register_toolcall_parser("retail-json")
    class RetailJsonToolCallParser:
        """Parse one Retail JSON function call into RLinf's ToolRequest."""

        async def __call__(self, response_text: str) -> tuple[str, list[ToolRequest]]:
            content, parsed = parse_retail_call(response_text)
            calls = [ToolRequest(name=parsed[0], arguments=parsed[1])] if parsed else []
            return content, calls

    SupportedModel.register("llama", force=True)
