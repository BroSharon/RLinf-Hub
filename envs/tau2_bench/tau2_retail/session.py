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

"""Drive the pinned upstream text orchestrator from externally generated turns."""

from __future__ import annotations

import os
from functools import lru_cache
from time import perf_counter
from typing import Any

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

from tau2.agent.base_agent import HalfDuplexAgent, is_valid_agent_history_message
from tau2.data_model.language import CallContext
from tau2.data_model.message import AssistantMessage, Message
from tau2.data_model.semantic_communication import CommunicateScoring
from tau2.domains.retail.data_model import RetailDB
from tau2.evaluator.evaluator import EvaluationType, evaluate_simulation
from tau2.multilingual import runtime as ml_runtime
from tau2.orchestrator.orchestrator import Orchestrator, Role
from tau2.runner.build import build_agent, build_environment, build_user
from tau2.utils.utils import get_now


class _FastRetailDB(RetailDB):
    """Accelerate isolated DB copies via cached UTF-8 JSON deserialization."""

    _raw_json: bytes = b""

    @classmethod
    def _from_raw(cls, raw: bytes) -> _FastRetailDB:
        inst = cls.model_validate_json(raw)
        inst._raw_json = raw
        return inst

    def model_copy(
        self, *, update: dict[str, Any] | None = None, deep: bool = False
    ) -> RetailDB:
        if not update and self._raw_json:
            return RetailDB.model_validate_json(self._raw_json)
        return super().model_copy(update=update, deep=deep)

    def __deepcopy__(self, memo: Any) -> _FastRetailDB:
        return (
            self._from_raw(self._raw_json)
            if self._raw_json
            else super().__deepcopy__(memo)
        )


@lru_cache(maxsize=2)
def _retail_bundle(language: str) -> tuple[ml_runtime.LoadedLanguage, dict[str, Any]]:
    if language not in {"en", "zh"}:
        raise ValueError(f"Expected Retail language en or zh, got {language!r}")
    loaded = ml_runtime.load_language(language, "retail", mode="text")
    env_kwargs = ml_runtime.language_environment_kwargs(loaded)
    if isinstance(db := env_kwargs.get("db"), RetailDB):
        env_kwargs["db"] = _FastRetailDB._from_raw(db.model_dump_json().encode())
    return loaded, env_kwargs


def load_retail_language(language: str) -> ml_runtime.LoadedLanguage:
    """Return the cached, validated Retail text bundle for ``en`` or ``zh``."""
    return _retail_bundle(language)[0]


@lru_cache(maxsize=256)
def _task_spec(language: str, task_id: str, seed: int) -> tuple[Any, ...]:
    loaded, env_kwargs = _retail_bundle(language)
    task = loaded.task_index[str(task_id)]
    info = ml_runtime.resolve_task(loaded, task, seed)
    guidance = ml_runtime.agent_language_guidance(info)
    env = build_environment("retail", env_kwargs=env_kwargs)
    agent = build_agent(
        "llm_agent", env, language_guidance=guidance, language=language, task=task
    )
    schemas = [tool.openai_schema for tool in agent.tools]
    return env_kwargs, task, info, agent.system_prompt, schemas, agent.domain_policy


class _ExternalAssistant(HalfDuplexAgent[None]):
    """Supply one externally generated message when the orchestrator asks for it."""

    pending: AssistantMessage | None = None

    def get_init_state(self, message_history: list[Message] | None = None) -> None:
        return None

    def set_seed(self, seed: int) -> None:
        return None

    def generate_next_message(
        self, message: Message, state: None
    ) -> tuple[AssistantMessage, None]:
        if (response := self.pending) is None:
            raise RuntimeError("Retail assistant turn was not provided")
        self.pending = None
        return response, None


class RetailSession:
    """Keep an isolated upstream text episode, including its simulator and tools."""

    def __init__(
        self,
        *,
        language: str,
        task_id: str,
        seed: int,
        user_model: str,
        user_model_args: dict[str, Any] | None = None,
        max_steps: int = 100,
        communicate_scoring: CommunicateScoring | None = None,
    ) -> None:
        self._env_kwargs, task, info, self.system_prompt, self.tools, policy = (
            _task_spec(language, task_id, seed)
        )
        scoring = communicate_scoring or CommunicateScoring()
        environment = build_environment("retail", env_kwargs=self._env_kwargs)
        self._assistant = _ExternalAssistant(environment.get_tools(), policy)
        user = build_user(
            "user_simulator",
            environment,
            task,
            llm=user_model,
            llm_args=user_model_args or {},
            persona_config=info.persona,
        )
        context = CallContext(language=info, communicate_scoring=scoring)
        self._orch = Orchestrator(
            domain="retail",
            agent=self._assistant,
            user=user,
            environment=environment,
            task=task,
            max_steps=max_steps,
            seed=seed,
            call_context=context,
        )
        self._closed, self._result = False, None
        self._orch._run_start_time, self._orch._run_start_perf = (
            get_now(),
            perf_counter(),
        )
        self._advance(self._orch.initialize)

    def _advance(self, first_step: Any) -> None:
        try:
            first_step()
            self._orch._check_termination()
            while not self._orch.done and self._orch.to_role != Role.AGENT:
                self._orch.step()
                self._orch._check_termination()
        except BaseException:
            self.close()
            raise

    def _reply(self, start: int) -> dict[str, Any]:
        if self._orch.done and self._result is None:
            simulation = self._orch._finalize()
            self._closed = True
            context = self._orch.call_context
            reward = evaluate_simulation(
                simulation=simulation,
                task=self._orch.task,
                evaluation_type=EvaluationType.ALL,
                solo_mode=False,
                domain="retail",
                env_kwargs=self._env_kwargs,
                communicate_scoring=context.communicate_scoring,
                customer_language=context.language.provider_language,
            )
            self._result = {
                "reward": reward.reward,
                "reward_info": reward.model_dump(mode="json"),
                "termination_reason": simulation.termination_reason.value,
            }
        messages = [
            message.model_dump(mode="json", exclude_none=True)
            for message in self._orch.get_trajectory()[start:]
            if is_valid_agent_history_message(message)
        ]
        return {
            "messages": messages,
            "done": self._orch.done,
            "reward": None,
            **(self._result or {}),
        }

    def start(self) -> dict[str, Any]:
        """Return the policy, tool definitions, and initial observations."""
        return {
            "system_prompt": self.system_prompt,
            "tools": self.tools,
            **self._reply(0),
        }

    def step(self, assistant: dict[str, Any]) -> dict[str, Any]:
        """Apply a typed assistant turn and advance tools or user to the next turn."""
        if self._closed or self._orch.done:
            raise ValueError("Retail episode is no longer accepting assistant turns")
        message = AssistantMessage.model_validate(assistant)
        if (
            message.is_audio
            or message.has_audio_content()
            or any(call.requestor != "assistant" for call in message.tool_calls or [])
        ):
            raise ValueError(
                "Retail only accepts text assistant turns and assistant tool calls"
            )
        message.timestamp = get_now()
        start = len(self._orch.get_trajectory()) + 1
        self._assistant.pending = message
        self._advance(self._orch.step)
        return self._reply(start)

    def close(self) -> None:
        """Release resources without awarding a reward for an abandoned episode."""
        if not self._closed:
            self._closed = True
            self._orch._cleanup()
