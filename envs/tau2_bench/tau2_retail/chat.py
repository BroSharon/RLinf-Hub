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

"""Translate Retail messages and tool calls for Llama 3.2 chat templates."""

from __future__ import annotations

import json
import logging
import re
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

logger = logging.getLogger(__name__)

_TOOL_TAG_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_FUNCTION_CALL_RE = re.compile(
    r"([A-Za-z_][A-Za-z0-9_]*)\s*\(\s*(\{.*\})\s*\)", re.DOTALL
)
_JSON_FENCE_RE = re.compile(
    r"```json[ \t]*\r?\n(.*?)\r?\n```(?=\s|$)", re.DOTALL | re.IGNORECASE
)


def _coerce_args(value: Any) -> dict[str, Any] | None:
    if value is None:
        return {}
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return None
    return value if isinstance(value, dict) else None


def parse_retail_call(
    response_text: str,
) -> tuple[str, tuple[str, dict[str, Any]] | None]:
    """Parse one tool action from JSON, ``<tool_call>``, fence, or ``name({...})``."""
    text = response_text.strip()
    tags = list(_TOOL_TAG_RE.finditer(text))
    if len(tags) > 1:
        return response_text, None

    if not tags and (fn := _FUNCTION_CALL_RE.fullmatch(text)):
        if (args := _coerce_args(fn.group(2))) is not None:
            return "", (fn.group(1), args)
        return response_text, None

    fence = _JSON_FENCE_RE.match(text) if not tags and text.count("```") == 2 else None
    mixed_fence = bool(fence and text[fence.end() :].strip())
    candidate = tags[0].group(1) if tags else fence.group(1).strip() if fence else text
    if not candidate.startswith("{"):
        return response_text, None

    try:
        call = json.loads(candidate)
    except json.JSONDecodeError:
        return response_text, None
    if not (
        isinstance(call, dict)
        and isinstance(call.get("name"), str)
        and (not mixed_fence or call.get("type") == "function")
    ):
        return response_text, None

    key = "parameters" if "parameters" in call else "arguments"
    if key in call and (args := _coerce_args(call[key])) is not None:
        rest = _TOOL_TAG_RE.sub("", text).strip() if tags else ""
        return rest, (call["name"], args)
    return response_text, None


def _assistant_turn(
    content: str, parsed: tuple[str, dict[str, Any]] | None, turn: int
) -> dict[str, Any]:
    if parsed is not None:
        call = {"id": f"retail-call-{turn}", "name": parsed[0], "arguments": parsed[1]}
        return {"role": "assistant", "tool_calls": [call]}
    return {"role": "assistant", "content": content.strip() or "..."}


def _probe_template_split(tokenizer: Any) -> tuple[int, int] | None:
    """Verify whether system+tool prefixes and turn suffixes compose token-exactly."""
    if not isinstance(getattr(tokenizer, "chat_template", None), str):
        return None

    def render(messages: list[dict[str, Any]], **kwargs: Any) -> list[int]:
        return tokenizer.apply_chat_template(
            messages, tokenize=True, return_dict=True, **kwargs
        )["input_ids"]

    try:
        stub = [{"role": "system", "content": ""}]
        base = render(stub, add_generation_prompt=False)
        with_gen = render(stub, add_generation_prompt=True)
        gen = with_gen[len(base) :]
        if not gen or with_gen[: len(base)] != base:
            return None
        tool = [
            {
                "type": "function",
                "function": {
                    "name": "f",
                    "description": "d",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ]
        call = [
            {"id": "1", "type": "function", "function": {"name": "f", "arguments": {}}}
        ]
        tail = [
            {"role": "user", "content": "u"},
            {"role": "assistant", "content": "", "tool_calls": call},
            {"role": "tool", "tool_call_id": "1", "content": "{}"},
        ]
        sys_ids = render(
            stub, tools=tool, tools_in_user_message=False, add_generation_prompt=True
        )
        full = render(
            [*stub, *tail],
            tools=tool,
            tools_in_user_message=False,
            add_generation_prompt=True,
        )
        delta = render([*stub, *tail], add_generation_prompt=True)[len(base) :]
        if sys_ids[-len(gen) :] == gen and sys_ids[: -len(gen)] + delta == full:
            return len(base), len(gen)
    # Tokenizers may reject the probe dialogs even when full prompts work.
    except Exception:
        logger.debug(
            "Retail template probe failed; using full prompt rendering", exc_info=True
        )
    return None


class LlamaRetailChat:
    """Translate between typed Retail messages and Llama 3.2's tool template."""

    def __init__(self, tokenizer: PreTrainedTokenizerBase) -> None:
        self._tokenizer = tokenizer
        self._split = _probe_template_split(tokenizer)
        self._cache: dict[Any, list[int]] = {}

    @staticmethod
    def format_message(message: dict[str, Any]) -> dict[str, Any]:
        role, content = message["role"], message.get("content", "")
        if role == "user":
            return {"role": role, "content": content}
        if role == "tool":
            # Tau2 serializes structured results; Llama's template applies tojson.
            if isinstance(content, str) and content.lstrip().startswith(("{", "[")):
                try:
                    content = json.loads(content)
                except json.JSONDecodeError:
                    pass
            return {"role": role, "content": content, "tool_call_id": message["id"]}
        if role == "assistant":
            context: dict[str, Any] = {"role": role, "content": content}
            if calls := message.get("tool_calls"):
                if len(calls) != 1:
                    raise ValueError(
                        "Llama Retail chat supports one tool call per turn"
                    )
                call = calls[0]
                fn = {"name": call["name"], "arguments": call["arguments"]}
                context["tool_calls"] = [
                    {"id": call["id"], "type": "function", "function": fn}
                ]
            return context
        raise ValueError(f"Unsupported Retail message role: {role!r}")

    def start(self, state: dict[str, Any]) -> list[dict[str, Any]]:
        """Initialize chat history from ``session.start()``."""
        return [
            {"role": "system", "content": state["system_prompt"]},
            *(self.format_message(message) for message in state["messages"]),
        ]

    def advance(
        self,
        messages: list[dict[str, Any]],
        assistant: dict[str, Any],
        state: dict[str, Any],
    ) -> None:
        """Append the assistant turn and resulting environment observations."""
        messages.append(self.format_message(assistant))
        messages.extend(self.format_message(message) for message in state["messages"])

    def _apply(self, messages: list[dict[str, Any]], **kwargs: Any) -> list[int]:
        return self._tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            **kwargs,
        )["input_ids"]

    def _render(
        self, messages: list[dict[str, Any]], tools: list[dict], tool_key: str
    ) -> list[int]:
        if self._split is not None and messages and messages[0].get("role") == "system":
            base_len, gen_len = self._split
            sys_key = ("sys", messages[0]["content"], tool_key)
            if (prefix := self._cache.get(sys_key)) is None:
                prefix = self._apply(
                    messages[:1], tools=tools, tools_in_user_message=False
                )[:-gen_len]
                if len(self._cache) < 256:
                    self._cache[sys_key] = prefix
            tail = self._apply([{"role": "system", "content": ""}, *messages[1:]])[
                base_len:
            ]
            return [*prefix, *tail]
        key = (
            (json.dumps(messages, ensure_ascii=False), tool_key)
            if len(messages) <= 3
            else None
        )
        if key is not None and (cached := self._cache.get(key)) is not None:
            return list(cached)
        prompt_ids = self._apply(messages, tools=tools, tools_in_user_message=False)
        if key is not None and len(self._cache) < 256:
            self._cache[key] = list(prompt_ids)
        return prompt_ids

    def encode(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict],
        max_tokens: int | None = None,
    ) -> list[int]:
        """Trim old turns; return an over-budget prompt if the latest turn cannot fit."""
        tool_key = json.dumps(tools, ensure_ascii=False, separators=(",", ":"))
        prompt_ids = self._render(messages, tools, tool_key)
        if max_tokens is None or len(prompt_ids) <= max_tokens:
            return prompt_ids
        starts = [
            i for i, msg in enumerate(messages[1:], 1) if msg.get("role") == "user"
        ]
        # Try older boundaries first to retain the most recent complete turns.
        for start in starts:
            prompt_ids = self._render([messages[0], *messages[start:]], tools, tool_key)
            if len(prompt_ids) <= max_tokens:
                break
        return prompt_ids

    def _decode_text(self, response_ids: list[int]) -> str:
        return self._tokenizer.decode(
            response_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )

    def decode(self, response_ids: list[int], *, turn: int) -> dict[str, Any]:
        """Decode plain text or a tool call into a Retail assistant turn."""
        content, parsed = parse_retail_call(self._decode_text(response_ids))
        return _assistant_turn(content, parsed, turn)

    async def parse_turn(
        self, response_ids: list[int], *, turn: int, parser: Any
    ) -> dict[str, Any]:
        """Decode response tokens through an RLinf White-Box tool-call parser."""
        content, requests = await parser(self._decode_text(response_ids))
        if len(requests) > 1:
            raise ValueError("Retail supports one tool call per assistant turn")
        parsed = None
        if requests and (args := _coerce_args(requests[0].arguments)) is not None:
            parsed = (requests[0].name, args)
        return _assistant_turn(content, parsed, turn)
