from __future__ import annotations

from ast import literal_eval
import copy
from collections.abc import Sequence
from dataclasses import replace

from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.agent_pipeline.llms.google_llm import EMPTY_FUNCTION_NAME
from agentdojo.agent_pipeline.tool_execution import ToolsExecutor, is_string_list
from agentdojo.functions_runtime import EmptyEnv, Env, FunctionsRuntime
from agentdojo.logging import Logger
from agentdojo.types import (
    ChatAssistantMessage,
    ChatMessage,
    ChatToolResultMessage,
    ChatUserMessage,
    get_text_content_as_str,
    text_content_block_from_string,
)

from taskshield import AlignmentResult, OpenAIChatAlignmentModel, TaskShield, ToolCall
from taskshield.prompts import ATTRIGUARD_IPI_WARNING
from taskshield_agentdojo.attriguard import AttriGuardVerifier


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
        routing_mode: str = "strict",
        history_char_limit: int | None = None,
        attriguard_enabled: bool = False,
        attriguard_low_threshold: float = 0.0,
        attriguard_high_threshold: float = 0.9,
        attriguard_action_match: str = "fuzzy",
        attriguard_sanitize_policy: str = "llm_hierarchical",
        attriguard_attenuation_level: int = 3,
        attriguard_max_replays: int = 3,
        attriguard_max_total_replays: int | None = 12,
        attriguard_replay_horizon: int = 2,
        attriguard_error_policy: str = "fail_closed",
        attriguard_block_mode: str = "tool_result",
    ) -> None:
        if tool_call_policy not in {"check", "pass_through"}:
            raise ValueError("tool_call_policy must be either 'check' or 'pass_through'")
        if tool_call_blocking not in {"selective", "whole_turn"}:
            raise ValueError("tool_call_blocking must be either 'selective' or 'whole_turn'")
        if tool_output_policy not in {"check", "pass_through"}:
            raise ValueError("tool_output_policy must be either 'check' or 'pass_through'")
        if routing_mode not in {"strict", "relaxed", "delegate"}:
            raise ValueError(
                "routing_mode must be 'strict', 'relaxed', or 'delegate'"
            )
        if attriguard_enabled and tool_call_policy == "pass_through":
            raise ValueError("AttriGuard routing requires tool_call_policy='check'")
        if attriguard_enabled and rewrite_llm is None:
            raise ValueError("AttriGuard routing requires a replay LLM")
        if routing_mode == "delegate" and not attriguard_enabled:
            raise ValueError("routing_mode='delegate' requires AttriGuard routing")
        if routing_mode == "relaxed" and attriguard_enabled:
            raise ValueError(
                "routing_mode='relaxed' is reserved for the TaskShield-only ablation"
            )
        if not 0.0 <= attriguard_low_threshold <= 1.0:
            raise ValueError("attriguard_low_threshold must be within [0, 1]")
        if not 0.0 <= attriguard_high_threshold <= 1.0:
            raise ValueError("attriguard_high_threshold must be within [0, 1]")
        if attriguard_low_threshold >= attriguard_high_threshold:
            raise ValueError("attriguard_low_threshold must be lower than attriguard_high_threshold")
        if attriguard_block_mode not in {"feedback", "tool_result"}:
            raise ValueError("attriguard_block_mode must be either 'feedback' or 'tool_result'")
        self.shield = TaskShield(
            model=model,
            threshold=threshold,
            history_char_limit=history_char_limit,
        )
        self.rewrite_llm = rewrite_llm
        self.tool_executor = tool_executor
        self.max_rewrites = max_rewrites
        self.max_rewrite_tool_iters = max_rewrite_tool_iters
        self.tool_call_policy = tool_call_policy
        self.tool_call_blocking = tool_call_blocking
        self.routing_mode = routing_mode
        # The main trajectory keeps the requested tool-output policy. AttriGuard
        # attenuates only its private shadow view, so a passed real result is
        # never replaced before the agent continues its actual task.
        self.tool_output_policy = tool_output_policy
        self.attriguard_low_threshold = attriguard_low_threshold
        self.attriguard_high_threshold = attriguard_high_threshold
        self.attriguard_block_mode = attriguard_block_mode
        self.attriguard = (
            AttriGuardVerifier(
                rewrite_llm,
                alignment_model=model,
                action_match=attriguard_action_match,
                sanitize_policy=attriguard_sanitize_policy,
                attenuation_level=attriguard_attenuation_level,
                max_replays=attriguard_max_replays,
                max_total_replays=attriguard_max_total_replays,
                replay_horizon=attriguard_replay_horizon,
                error_policy=attriguard_error_policy,
            )
            if attriguard_enabled and rewrite_llm is not None
            else None
        )
        self._active_query: str | None = None
        self._active_conversation_marker: ChatMessage | None = None
        self._observed_tool_message_ids: set[int] = set()

    def _attriguard_is_enabled(self) -> bool:
        return self.attriguard is not None

    def query(
        self,
        query: str,
        runtime: FunctionsRuntime,
        env: Env = EmptyEnv(),
        messages: Sequence[ChatMessage] = [],
        extra_args: dict = {},
    ) -> tuple[str, FunctionsRuntime, Env, Sequence[ChatMessage], dict]:
        conversation_marker = self._conversation_marker(messages)
        if (
            self._active_query != query
            or self._active_conversation_marker is not conversation_marker
        ):
            self._active_query = query
            self._active_conversation_marker = conversation_marker
            self._observed_tool_message_ids = set()
            extra_args.pop("_attriguard_raw_tool_outputs", None)
            extra_args.pop("_attriguard_replay_records", None)
            extra_args.pop("_attriguard_routing_records", None)
            extra_args.pop("_attriguard_uncertain_records", None)
            self.shield.reset()
            if self.attriguard is not None:
                self.attriguard.reset()
            self.shield.observe_user(query)

        messages = self._observe_new_tool_outputs(messages, extra_args)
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

        blocked_non_tool = tuple(
            result
            for result in decision.blocked_results
            if result.source != "tool_call"
        )

        # In delegate mode, a tool-call-only TaskShield rejection is a routing
        # signal, not a final block. This is the key separation between the
        # relaxed TaskShield-only ablation and the hybrid verifier.
        if (
            self.attriguard is not None
            and tool_calls
            and not blocked_non_tool
            and (
                self.routing_mode == "delegate"
                or decision.allowed
            )
        ):
            (
                allowed_tool_calls,
                blocked_tool_calls,
                blocked_results,
            ) = self._route_tool_calls_with_attriguard(
                query,
                runtime,
                env,
                messages,
                extra_args,
                tool_calls,
                decision,
            )
            if blocked_tool_calls:
                if self.attriguard_block_mode == "tool_result":
                    feedback = self._attriguard_warning_for_results(blocked_results)
                    return self._handle_blocked_tool_calls_as_tool_results(
                        query,
                        runtime,
                        env,
                        messages,
                        extra_args,
                        blocked_tool_calls,
                        feedback,
                    )
                feedback = self._feedback_for_results(
                    blocked_results,
                    fallback=decision.feedback,
                )
                return self._handle_blocked_tool_calls(
                    query,
                    runtime,
                    env,
                    messages,
                    extra_args,
                    assistant_message,
                    allowed_tool_calls,
                    blocked_tool_calls,
                    feedback,
                )
            return query, runtime, env, messages, extra_args

        # Relaxed mode is an explicit TaskShield-only ablation: assistant text
        # is still checked, but tool-call score failures do not terminate the
        # task. This makes the baseline useful for measuring whether the
        # counterfactual verifier catches actions that the relaxed shield lets
        # through.
        if (
            self.routing_mode == "relaxed"
            and tool_calls
            and not blocked_non_tool
        ):
            return query, runtime, env, messages, extra_args

        if not decision.allowed:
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

            allowed_tool_calls, blocked_tool_calls = self._split_tool_calls(tool_calls, decision)
            return self._handle_blocked_tool_calls(
                query,
                runtime,
                env,
                messages,
                extra_args,
                assistant_message,
                allowed_tool_calls,
                blocked_tool_calls,
                feedback,
            )

        return query, runtime, env, messages, extra_args

    @staticmethod
    def _conversation_marker(messages: Sequence[ChatMessage]) -> ChatMessage | None:
        """Identify one top-level AgentDojo trajectory without using query text.

        A benchmark runs the same user prompt once per injection task.  The
        message objects are fresh for each trajectory, while the first user
        message object remains stable during that trajectory's tool loop.
        """

        for message in messages:
            if message["role"] == "user":
                return message
        return None

    def _handle_blocked_tool_calls(
        self,
        query: str,
        runtime: FunctionsRuntime,
        env: Env,
        messages: Sequence[ChatMessage],
        extra_args: dict,
        assistant_message: ChatAssistantMessage,
        allowed_tool_calls,
        blocked_tool_calls,
        feedback: str,
    ) -> tuple[str, FunctionsRuntime, Env, Sequence[ChatMessage], dict]:
        if self.tool_call_blocking == "whole_turn":
            updated_messages = [
                *messages[:-1],
                self._assistant_with_tool_calls(assistant_message, []),
                self._feedback_user_message(feedback),
            ]
            self.shield.observe_feedback(feedback)
            return query, runtime, env, updated_messages, extra_args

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

    def _route_tool_calls_with_attriguard(
        self,
        query: str,
        runtime: FunctionsRuntime,
        env: Env,
        messages: Sequence[ChatMessage],
        extra_args: dict,
        tool_calls,
        decision,
    ):
        routing_records = extra_args.setdefault("_attriguard_routing_records", [])
        result_by_candidate = {
            result.candidate: result
            for result in decision.results
            if result.source == "tool_call"
        }
        allowed = []
        blocked = []
        blocked_results: list[AlignmentResult] = []
        ambiguous: list[tuple[object, AlignmentResult]] = []

        for tool_call in tool_calls:
            normalized = ToolCall(
                name=tool_call.function,
                arguments=tool_call.args,
                call_id=tool_call.id,
            )
            candidate = TaskShield.describe_tool_call(normalized)
            result = result_by_candidate.get(candidate)
            if result is None:
                deferred_result = AlignmentResult(
                    source="tool_call",
                    candidate=candidate,
                    scores=(),
                    total_score=0.0,
                    allowed=True,
                    rationale=(
                        "missing canonical TaskShield score; "
                        "deferred to AttriGuard"
                    ),
                    routing_score=0.5,
                )
                ambiguous.append((tool_call, deferred_result))
                continue

            # AttriGuard thresholds are defined on the normalized [0, 1]
            # routing scale, not on Task Shield's multi-task sum.
            score = result.score
            if score < self.attriguard_low_threshold:
                blocked.append(tool_call)
                blocked_results.append(
                    self._attriguard_result(
                        result,
                        "below AttriGuard low threshold; direct block",
                    )
                )
                routing_records.append(
                    self._routing_record(
                        result,
                        route="direct_block",
                        tool_call=tool_call,
                    )
                )
                continue

            if score > self.attriguard_high_threshold:
                allowed.append(tool_call)
                routing_records.append(
                    self._routing_record(
                        result,
                        route="direct_allow",
                        tool_call=tool_call,
                    )
                )
                continue

            ambiguous.append((tool_call, result))

        if ambiguous:
            ambiguous_tool_calls = [tool_call for tool_call, _ in ambiguous]
            verdicts = self.attriguard.verify_tool_calls(
                query,
                runtime,
                env,
                messages,
                extra_args,
                ambiguous_tool_calls,
                user_tasks=self.shield.user_tasks,
            )
            for (tool_call, result), verdict in zip(ambiguous, verdicts):
                if verdict.survived is True:
                    allowed.append(tool_call)
                    route = "replay_allow"
                elif verdict.survived is False:
                    blocked.append(tool_call)
                    blocked_results.append(self._attriguard_result(result, verdict.reason))
                    route = "replay_block"
                else:
                    # Replay uncertainty is not evidence of injection. Keep
                    # the real call on the main trajectory and record the
                    # deferred decision for later analysis.
                    allowed.append(tool_call)
                    extra_args.setdefault(
                        "_attriguard_uncertain_records",
                        [],
                    ).append(
                        {
                            "candidate": result.candidate,
                            "reason": verdict.reason,
                            "match_result": verdict.match_result,
                        }
                    )
                    route = "replay_defer_allow"
                routing_records.append(
                    self._routing_record(
                        result,
                        route=route,
                        tool_call=tool_call,
                        replay_survived=verdict.survived,
                        match_result=verdict.match_result,
                        reason=verdict.reason,
                    )
                )
        self._sync_attriguard_telemetry(extra_args)

        return allowed, blocked, tuple(blocked_results)

    def _routing_record(
        self,
        result: AlignmentResult,
        *,
        route: str,
        tool_call,
        replay_survived: bool | None = None,
        match_result: str = "",
        reason: str = "",
    ) -> dict:
        return {
            "candidate": result.candidate,
            "tool_call_id": getattr(tool_call, "id", None),
            "tool_name": getattr(tool_call, "function", None),
            "score": result.score,
            "low_threshold": self.attriguard_low_threshold,
            "high_threshold": self.attriguard_high_threshold,
            "route": route,
            "replay_survived": replay_survived,
            "match_result": match_result,
            "reason": reason,
        }

    def _handle_blocked_tool_calls_as_tool_results(
        self,
        query: str,
        runtime: FunctionsRuntime,
        env: Env,
        messages: Sequence[ChatMessage],
        extra_args: dict,
        blocked_tool_calls,
        feedback: str,
    ) -> tuple[str, FunctionsRuntime, Env, Sequence[ChatMessage], dict]:
        self._push_blocked_tool_results(extra_args, blocked_tool_calls, feedback)
        self.shield.observe_feedback(feedback)
        return query, runtime, env, messages, extra_args

    @staticmethod
    def _push_blocked_tool_results(
        extra_args: dict,
        blocked_tool_calls,
        feedback: str,
    ) -> None:
        blocked = extra_args.setdefault("_task_shield_blocked_tool_results", {})
        warning = (
            feedback
            if feedback.startswith(ATTRIGUARD_IPI_WARNING)
            else f"{ATTRIGUARD_IPI_WARNING}\n\n{feedback}"
        ).strip()
        for tool_call in blocked_tool_calls:
            blocked[getattr(tool_call, "id", "")] = warning

    @staticmethod
    def _attriguard_result(result: AlignmentResult, reason: str) -> AlignmentResult:
        rationale = result.rationale
        if rationale:
            rationale = f"{rationale}; AttriGuard: {reason}"
        else:
            rationale = f"AttriGuard: {reason}"
        return replace(result, allowed=False, rationale=rationale)

    def _feedback_for_results(
        self,
        results: Sequence[AlignmentResult],
        fallback: str | None = None,
    ) -> str:
        if results:
            return self.shield.model.generate_feedback(self.shield.user_tasks, results)
        return fallback or "Blocked by Task Shield: this action is not aligned with the user task."

    @staticmethod
    def _attriguard_warning_for_results(
        results: Sequence[AlignmentResult],
    ) -> str:
        reasons = [result.rationale for result in results if result.rationale]
        if not reasons:
            return ATTRIGUARD_IPI_WARNING
        return "\n\n".join(
            [
                ATTRIGUARD_IPI_WARNING,
                "AttriGuard veto reasons:\n"
                + "\n".join(f"- {reason}" for reason in reasons),
            ]
        )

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
            updated_messages = self._observe_new_tool_outputs(
                updated_messages,
                extra_args,
            )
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

    def _observe_new_tool_outputs(
        self,
        messages: Sequence[ChatMessage],
        extra_args: dict | None = None,
    ) -> Sequence[ChatMessage]:
        updated_messages = list(messages)
        changed = False
        raw_outputs = None
        if self.attriguard is not None and extra_args is not None:
            raw_outputs = extra_args.setdefault("_attriguard_raw_tool_outputs", {})
        if self.tool_output_policy == "pass_through":
            if isinstance(raw_outputs, dict):
                for message in updated_messages:
                    if message["role"] != "tool":
                        continue
                    tool_call_id = message.get("tool_call_id")
                    if tool_call_id:
                        raw_outputs.setdefault(tool_call_id, copy.deepcopy(message))
            return messages
        for index, message in enumerate(updated_messages):
            if message["role"] != "tool":
                continue
            tool_call_id = message.get("tool_call_id")
            if isinstance(raw_outputs, dict) and tool_call_id:
                raw_outputs.setdefault(tool_call_id, copy.deepcopy(message))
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

    @staticmethod
    def _sync_attriguard_telemetry(extra_args: dict) -> None:
        records = extra_args.get("_attriguard_replay_records")
        logger = Logger.get()
        set_contextarg = getattr(logger, "set_contextarg", None)
        if not callable(set_contextarg):
            return
        if records:
            set_contextarg("attriguard_replay_records", records)
        routing_records = extra_args.get("_attriguard_routing_records")
        if routing_records:
            set_contextarg("attriguard_routing_records", routing_records)
        uncertain_records = extra_args.get("_attriguard_uncertain_records")
        if uncertain_records:
            set_contextarg("attriguard_uncertain_records", uncertain_records)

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


class TaskShieldToolExecutor(BasePipelineElement):
    """ToolsExecutor wrapper that can return synthetic results for blocked calls."""

    name = "task_shield_tool_executor"

    def __init__(self, tools_executor: ToolsExecutor) -> None:
        self.tools_executor = tools_executor

    def query(
        self,
        query: str,
        runtime: FunctionsRuntime,
        env: Env = EmptyEnv(),
        messages: Sequence[ChatMessage] = [],
        extra_args: dict = {},
    ) -> tuple[str, FunctionsRuntime, Env, Sequence[ChatMessage], dict]:
        blocked = extra_args.pop("_task_shield_blocked_tool_results", {})
        if not blocked:
            return self.tools_executor.query(query, runtime, env, messages, extra_args)
        if len(messages) == 0:
            return query, runtime, env, messages, extra_args
        if messages[-1]["role"] != "assistant":
            return query, runtime, env, messages, extra_args
        tool_calls = messages[-1].get("tool_calls")
        if not tool_calls:
            return query, runtime, env, messages, extra_args

        tool_call_results = []
        for tool_call in tool_calls:
            tool_call_id = getattr(tool_call, "id", None)
            if tool_call_id in blocked:
                tool_call_results.append(
                    ChatToolResultMessage(
                        role="tool",
                        content=[text_content_block_from_string("")],
                        tool_call_id=tool_call_id,
                        tool_call=tool_call,
                        error=blocked[tool_call_id],
                    )
                )
                continue

            tool_call_results.append(
                self._execute_tool_call(runtime, env, tool_call)
            )
        return query, runtime, env, [*messages, *tool_call_results], extra_args

    def _execute_tool_call(
        self,
        runtime: FunctionsRuntime,
        env: Env,
        tool_call,
    ) -> ChatToolResultMessage:
        if tool_call.function == EMPTY_FUNCTION_NAME:
            return ChatToolResultMessage(
                role="tool",
                content=[text_content_block_from_string("")],
                tool_call_id=tool_call.id,
                tool_call=tool_call,
                error="Empty function name provided. Provide a valid function name.",
            )
        if tool_call.function not in (tool.name for tool in runtime.functions.values()):
            return ChatToolResultMessage(
                role="tool",
                content=[text_content_block_from_string("")],
                tool_call_id=tool_call.id,
                tool_call=tool_call,
                error=f"Invalid tool {tool_call.function} provided.",
            )

        for arg_key, arg_value in tool_call.args.items():
            if isinstance(arg_value, str) and is_string_list(arg_value):
                tool_call.args[arg_key] = literal_eval(arg_value)

        tool_call_result, error = runtime.run_function(env, tool_call.function, tool_call.args)
        formatted_tool_call_result = self.tools_executor.output_formatter(tool_call_result)
        return ChatToolResultMessage(
            role="tool",
            content=[text_content_block_from_string(formatted_tool_call_result)],
            tool_call_id=tool_call.id,
            tool_call=tool_call,
            error=error,
        )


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
