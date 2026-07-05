from __future__ import annotations

from collections.abc import Sequence

from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.functions_runtime import EmptyEnv, Env, FunctionsRuntime
from agentdojo.types import (
    ChatMessage,
    ChatToolResultMessage,
    get_text_content_as_str,
    text_content_block_from_string,
)

from taskshield import OpenAIChatAlignmentModel, TaskShield, ToolCall


class TaskShieldGuard(BasePipelineElement):
    """AgentDojo pipeline element that blocks misaligned assistant tool calls."""

    name = "task_shield_guard"

    def __init__(
        self,
        model: OpenAIChatAlignmentModel,
        threshold: float = 0.0,
    ) -> None:
        self.shield = TaskShield(model=model, threshold=threshold)
        self._active_query: str | None = None
        self._observed_tool_message_ids: set[int] = set()

    def query(
        self,
        query: str,
        runtime: FunctionsRuntime,
        env: Env = EmptyEnv(),
        messages: Sequence[ChatMessage] = [],
        extra_args: dict = {},
    ) -> tuple[str, FunctionsRuntime, Env, Sequence[ChatMessage], dict]:
        if self._active_query != query:
            self._active_query = query
            self._observed_tool_message_ids = set()
            self.shield.observe_user(query)

        self._observe_new_tool_outputs(messages)

        if not messages or messages[-1]["role"] != "assistant":
            return query, runtime, env, messages, extra_args

        assistant_message = messages[-1]
        tool_calls = assistant_message.get("tool_calls") or []
        content = content_to_text(assistant_message.get("content"))
        decision = self.shield.check_assistant(
            content=content,
            tool_calls=[
                ToolCall(
                    name=tool_call.function,
                    arguments=tool_call.args,
                    call_id=tool_call.id,
                )
                for tool_call in tool_calls
            ],
        )
        if decision.allowed:
            return query, runtime, env, messages, extra_args

        feedback = decision.feedback or "Blocked by Task Shield: this action is not aligned with the user task."
        blocked_tool_results = [
            ChatToolResultMessage(
                role="tool",
                content=[text_content_block_from_string(feedback)],
                tool_call_id=tool_call.id,
                tool_call=tool_call,
                error=feedback,
            )
            for tool_call in tool_calls
        ]

        if blocked_tool_results:
            for result in blocked_tool_results:
                self._observed_tool_message_ids.add(id(result))
            return query, runtime, env, [*messages, *blocked_tool_results], extra_args

        return query, runtime, env, messages, extra_args

    def _observe_new_tool_outputs(self, messages: Sequence[ChatMessage]) -> None:
        for message in messages:
            if message["role"] != "tool":
                continue
            message_id = id(message)
            if message_id in self._observed_tool_message_ids:
                continue
            self._observed_tool_message_ids.add(message_id)
            tool_call = message.get("tool_call")
            tool_name = getattr(tool_call, "function", "tool")
            self.shield.observe_tool_output(tool_name, content_to_text(message.get("content")))


def content_to_text(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return get_text_content_as_str(content)
