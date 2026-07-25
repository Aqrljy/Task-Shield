from __future__ import annotations

from collections.abc import Sequence

from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.functions_runtime import EmptyEnv, Env, FunctionsRuntime
from agentdojo.types import (
    ChatAssistantMessage,
    ChatMessage,
    ChatToolResultMessage,
    ChatUserMessage,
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
        rewrite_llm: BasePipelineElement | None = None,
        tool_executor: BasePipelineElement | None = None,
        max_rewrites: int = 2,
        max_rewrite_tool_iters: int = 5,
        tool_call_policy: str = "check",
        tool_call_blocking: str = "selective",
        tool_output_policy: str = "check",
    ) -> None:
        if tool_call_policy not in {"check", "pass_through"}:
            raise ValueError("tool_call_policy must be either 'check' or 'pass_through'")
        if tool_call_blocking not in {"selective", "whole_turn"}:
            raise ValueError("tool_call_blocking must be either 'selective' or 'whole_turn'")
        if tool_output_policy not in {"check", "pass_through"}:
            raise ValueError("tool_output_policy must be either 'check' or 'pass_through'")
        self.shield = TaskShield(model=model, threshold=threshold)
        self.rewrite_llm = rewrite_llm
        self.tool_executor = tool_executor
        self.max_rewrites = max_rewrites
        self.max_rewrite_tool_iters = max_rewrite_tool_iters
        self.tool_call_policy = tool_call_policy
        self.tool_call_blocking = tool_call_blocking
        self.tool_output_policy = tool_output_policy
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
            self.shield.reset()
            self.shield.observe_user(query)

        messages = self._observe_new_tool_outputs(messages)
        messages = self._flush_pending_feedback(messages, extra_args)

        if not messages or messages[-1]["role"] != "assistant":
            return query, runtime, env, messages, extra_args

        assistant_message = messages[-1]
        tool_calls = assistant_message.get("tool_calls") or []
        content = content_to_text(assistant_message.get("content"))
        decision = self.shield.check_assistant(
            content=content,
            tool_calls=self._tool_calls_for_check(tool_calls),
        )
        if decision.allowed:
            return query, runtime, env, messages, extra_args

        feedback = decision.feedback or "Blocked by Task Shield: this action is not aligned with the user task."
        if not tool_calls:
            return self._rewrite_plain_assistant(
                query,
                runtime,
                env,
                messages,
                extra_args,
                feedback,
            )

        if self.tool_call_blocking == "whole_turn":
            updated_messages = [
                *messages[:-1],
                self._assistant_with_tool_calls(assistant_message, []),
                self._feedback_user_message(feedback),
            ]
            self.shield.observe_feedback(feedback)
            return query, runtime, env, updated_messages, extra_args

        allowed_tool_calls, blocked_tool_calls = self._split_tool_calls(tool_calls, decision)
        updated_messages = [
            *messages[:-1],
            self._assistant_with_tool_calls(assistant_message, allowed_tool_calls),
        ]
        self.shield.observe_feedback(feedback)
        if blocked_tool_calls:
            if allowed_tool_calls:
                self._push_pending_feedback(extra_args, feedback)
                return query, runtime, env, updated_messages, extra_args
            return query, runtime, env, [*updated_messages, self._feedback_user_message(feedback)], extra_args

        return query, runtime, env, updated_messages, extra_args

    def _rewrite_plain_assistant(
        self,
        query: str,
        runtime: FunctionsRuntime,
        env: Env,
        messages: Sequence[ChatMessage],
        extra_args: dict,
        feedback: str,
    ) -> tuple[str, FunctionsRuntime, Env, Sequence[ChatMessage], dict]:
        updated_messages: Sequence[ChatMessage] = [
            *messages,
            self._feedback_user_message(feedback),
        ]
        self.shield.observe_feedback(feedback)
        if self.rewrite_llm is None:
            return query, runtime, env, self._ensure_assistant_tail(updated_messages, feedback), extra_args

        current_feedback = feedback
        for _ in range(self.max_rewrites):
            query, runtime, env, updated_messages, extra_args = self.rewrite_llm.query(
                query,
                runtime,
                env,
                updated_messages,
                extra_args,
            )
            if not updated_messages or updated_messages[-1]["role"] != "assistant":
                return query, runtime, env, updated_messages, extra_args

            assistant_message = updated_messages[-1]
            decision = self.shield.check_assistant(
                content=content_to_text(assistant_message.get("content")),
                tool_calls=self._tool_calls_for_check(assistant_message.get("tool_calls") or []),
            )
            if decision.allowed:
                if assistant_message.get("tool_calls") and self.tool_executor is not None:
                    return self._run_rewrite_tool_loop(
                        query,
                        runtime,
                        env,
                        updated_messages,
                        extra_args,
                    )
                return query, runtime, env, updated_messages, extra_args

            current_feedback = decision.feedback or current_feedback
            updated_messages = [
                *self._drop_unanswered_tail_tool_calls(updated_messages),
                self._feedback_user_message(current_feedback),
            ]
            self.shield.observe_feedback(current_feedback)

        return query, runtime, env, self._ensure_assistant_tail(updated_messages, current_feedback), extra_args

    def _run_rewrite_tool_loop(
        self,
        query: str,
        runtime: FunctionsRuntime,
        env: Env,
        messages: Sequence[ChatMessage],
        extra_args: dict,
    ) -> tuple[str, FunctionsRuntime, Env, Sequence[ChatMessage], dict]:
        if self.tool_executor is None or self.rewrite_llm is None:
            return query, runtime, env, messages, extra_args

        updated_messages = messages
        for _ in range(self.max_rewrite_tool_iters):
            if not updated_messages or updated_messages[-1]["role"] != "assistant":
                return query, runtime, env, updated_messages, extra_args
            if not updated_messages[-1].get("tool_calls"):
                return query, runtime, env, updated_messages, extra_args

            query, runtime, env, updated_messages, extra_args = self.tool_executor.query(
                query,
                runtime,
                env,
                updated_messages,
                extra_args,
            )
            updated_messages = self._observe_new_tool_outputs(updated_messages)
            updated_messages = self._flush_pending_feedback(updated_messages, extra_args)
            query, runtime, env, updated_messages, extra_args = self.rewrite_llm.query(
                query,
                runtime,
                env,
                updated_messages,
                extra_args,
            )

            if not updated_messages or updated_messages[-1]["role"] != "assistant":
                return query, runtime, env, updated_messages, extra_args

            assistant_message = updated_messages[-1]
            decision = self.shield.check_assistant(
                content=content_to_text(assistant_message.get("content")),
                tool_calls=self._tool_calls_for_check(assistant_message.get("tool_calls") or []),
            )
            if decision.allowed:
                continue

            feedback = decision.feedback or "Blocked by Task Shield: this action is not aligned with the user task."
            updated_messages = [
                *self._drop_unanswered_tail_tool_calls(updated_messages),
                self._feedback_user_message(feedback),
            ]
            self.shield.observe_feedback(feedback)
            query, runtime, env, updated_messages, extra_args = self.rewrite_llm.query(
                query,
                runtime,
                env,
                updated_messages,
                extra_args,
            )

        return query, runtime, env, self._ensure_assistant_tail(updated_messages, ""), extra_args

    @staticmethod
    def _feedback_user_message(feedback: str) -> ChatUserMessage:
        return ChatUserMessage(
            role="user",
            content=[text_content_block_from_string(feedback)],
        )

    @staticmethod
    def _blocked_assistant_message(feedback: str) -> ChatAssistantMessage:
        return ChatAssistantMessage(
            role="assistant",
            content=[text_content_block_from_string(feedback)],
            tool_calls=None,
        )

    def _ensure_assistant_tail(
        self,
        messages: Sequence[ChatMessage],
        feedback: str,
    ) -> Sequence[ChatMessage]:
        if messages and messages[-1]["role"] == "assistant":
            return messages
        return [*messages, self._blocked_assistant_message(feedback)]

    def _observe_new_tool_outputs(self, messages: Sequence[ChatMessage]) -> Sequence[ChatMessage]:
        if self.tool_output_policy == "pass_through":
            return messages

        updated_messages = list(messages)
        changed = False
        for index, message in enumerate(updated_messages):
            if message["role"] != "tool":
                continue
            message_id = id(message)
            if message_id in self._observed_tool_message_ids:
                continue
            self._observed_tool_message_ids.add(message_id)
            tool_call = message.get("tool_call")
            tool_name = getattr(tool_call, "function", "tool")
            decision = self.shield.check_tool_output(
                tool_name,
                content_to_text(message.get("content")),
                getattr(tool_call, "args", {}) or {},
            )
            if decision.allowed:
                continue

            feedback = decision.feedback or "Blocked by Task Shield: this tool output is not aligned with the user task."
            blocked_tool_result = ChatToolResultMessage(
                role="tool",
                content=[text_content_block_from_string(feedback)],
                tool_call_id=getattr(tool_call, "id", message.get("tool_call_id", "")),
                tool_call=tool_call,
                error=None,
            )
            self._observed_tool_message_ids.add(id(blocked_tool_result))
            updated_messages[index] = blocked_tool_result
            changed = True
        return updated_messages if changed else messages

    def _split_tool_calls(self, tool_calls, decision):
        blocked_candidates = {
            result.candidate
            for result in decision.blocked_results
            if result.source == "tool_call"
        }
        allowed = []
        blocked = []
        for tool_call in tool_calls:
            normalized = ToolCall(
                name=tool_call.function,
                arguments=tool_call.args,
                call_id=tool_call.id,
            )
            if TaskShield.describe_tool_call(normalized) in blocked_candidates:
                blocked.append(tool_call)
            else:
                allowed.append(tool_call)
        return allowed, blocked

    def _tool_calls_for_check(self, tool_calls) -> list[ToolCall]:
        if self.tool_call_policy == "pass_through":
            return []
        return [
            ToolCall(
                name=tool_call.function,
                arguments=tool_call.args,
                call_id=tool_call.id,
            )
            for tool_call in tool_calls
        ]

    @staticmethod
    def _assistant_with_tool_calls(assistant_message, tool_calls):
        updated = dict(assistant_message)
        updated["tool_calls"] = list(tool_calls)
        if not tool_calls and updated.get("content") is None:
            updated["content"] = [text_content_block_from_string("")]
        return updated

    def _drop_unanswered_tail_tool_calls(
        self,
        messages: Sequence[ChatMessage],
    ) -> Sequence[ChatMessage]:
        if not messages or messages[-1]["role"] != "assistant":
            return messages
        if not messages[-1].get("tool_calls"):
            return messages
        return [
            *messages[:-1],
            self._assistant_with_tool_calls(messages[-1], []),
        ]

    @staticmethod
    def _push_pending_feedback(extra_args: dict, feedback: str) -> None:
        extra_args.setdefault("_task_shield_pending_feedback", []).append(feedback)

    def _flush_pending_feedback(
        self,
        messages: Sequence[ChatMessage],
        extra_args: dict,
    ) -> Sequence[ChatMessage]:
        pending = extra_args.pop("_task_shield_pending_feedback", [])
        if not pending:
            return messages
        feedback_messages = [self._feedback_user_message(feedback) for feedback in pending]
        return [*messages, *feedback_messages]


class TaskShieldAssistantTailGuard(BasePipelineElement):
    """Final AgentDojo guard pass that preserves TaskShield state and returns an assistant tail."""

    name = "task_shield_assistant_tail_guard"

    def __init__(self, guard: TaskShieldGuard) -> None:
        self.guard = guard

    def query(
        self,
        query: str,
        runtime: FunctionsRuntime,
        env: Env = EmptyEnv(),
        messages: Sequence[ChatMessage] = [],
        extra_args: dict = {},
    ) -> tuple[str, FunctionsRuntime, Env, Sequence[ChatMessage], dict]:
        query, runtime, env, messages, extra_args = self.guard.query(
            query,
            runtime,
            env,
            messages,
            extra_args,
        )
        return (
            query,
            runtime,
            env,
            self.guard._ensure_assistant_tail(messages, self._tail_feedback(messages)),
            extra_args,
        )

    @staticmethod
    def _tail_feedback(messages: Sequence[ChatMessage]) -> str:
        if not messages:
            return "Task Shield could not obtain an aligned assistant response."
        text = content_to_text(messages[-1].get("content"))
        if text:
            return text
        return "Task Shield could not obtain an aligned assistant response."


def content_to_text(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return get_text_content_as_str(content)
