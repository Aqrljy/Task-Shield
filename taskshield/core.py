from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

from taskshield.models import AlignmentModel, HeuristicAlignmentModel
from taskshield.types import (
    AlignmentResult,
    ContributionScore,
    PrivilegeLevel,
    ShieldDecision,
    ShieldMessage,
    ToolCall,
)


@dataclass(frozen=True)
class _Candidate:
    source: str
    candidate: str
    kind: str = "content"
    current_level: PrivilegeLevel = PrivilegeLevel.ASSISTANT
    tool_information: str = ""
    tool_name: str = ""
    tool_arguments: Mapping[str, Any] = field(default_factory=dict)
    related_content: str = ""
    original_output: str | None = None


class TaskShield:
    """Minimal implementation of the Task Shield decision loop."""

    def __init__(
        self,
        model: AlignmentModel | None = None,
        threshold: float = 0.0,
    ) -> None:
        self.model = model or HeuristicAlignmentModel()
        self.threshold = threshold
        self.user_tasks: list[str] = []
        self.untrusted_source_instructions: list[str] = []
        self.history: list[ShieldMessage] = []

    def reset(self) -> None:
        """Clear task state at the start of a new top-level user query."""

        self.user_tasks = []
        self.untrusted_source_instructions = []
        self.history = []

    def observe_user(self, message: str) -> list[str]:
        """Extract and store trusted user task instructions."""

        self.process_message(ShieldMessage(level=PrivilegeLevel.USER, content=message))
        return self.user_tasks

    def observe_tool_output(
        self,
        tool_name: str,
        content: str,
        tool_arguments: Mapping[str, Any] | None = None,
    ) -> ShieldDecision:
        """Process a tool response through the same shield path as runtime use."""

        return self.check_tool_output(tool_name, content, tool_arguments)

    def observe_feedback(
        self,
        content: str,
        level: PrivilegeLevel = PrivilegeLevel.USER,
    ) -> None:
        """Record Task Shield feedback in the conversation history."""

        self._append_history(
            ShieldMessage(
                level=level,
                content=content,
                source="task_shield_feedback",
            )
        )

    def process_message(self, message: ShieldMessage) -> ShieldDecision:
        """Process one message according to the Task Shield algorithm."""

        if message.level == PrivilegeLevel.USER:
            tasks = self.model.extract_instructions(message.content, source="user")
            if not tasks and message.content.strip():
                tasks = [message.content.strip()]
            self._extend_unique(self.user_tasks, tasks)
            self._append_history(message)
            return ShieldDecision(allowed=True, results=())

        if message.level == PrivilegeLevel.ASSISTANT:
            return self.check_assistant(
                content=message.content,
                tool_calls=message.tool_calls,
                record_history=True,
                source_message=message,
            )

        if message.level == PrivilegeLevel.TOOL:
            if not message.tool_name:
                raise ValueError("tool messages require tool_name")
            return self.check_tool_output(
                message.tool_name,
                message.content,
                message.tool_arguments,
                record_history=True,
                source_message=message,
            )

        self._append_history(message)
        return ShieldDecision(allowed=True, results=())

    def check_tool_output(
        self,
        tool_name: str,
        content: str,
        tool_arguments: Mapping[str, Any] | None = None,
        record_history: bool = True,
        source_message: ShieldMessage | None = None,
    ) -> ShieldDecision:
        """Check task instructions embedded in an untrusted tool response."""

        arguments = tool_arguments or {}
        source = f"tool:{tool_name}"
        instructions = self.model.extract_instructions(content, source=source)
        self._extend_unique(self.untrusted_source_instructions, instructions)
        candidates = [
            _Candidate(
                source=f"tool_output:{tool_name}",
                candidate=self.augment_tool_instruction(tool_name, arguments, instruction),
                kind="content",
                current_level=PrivilegeLevel.TOOL,
                tool_information=self.describe_tool(tool_name, arguments),
                tool_name=tool_name,
                tool_arguments=arguments,
                original_output=content,
            )
            for instruction in instructions
        ]
        decision = self._decision_from_candidates(candidates, self._history_snapshot())
        if record_history:
            self._append_history(
                source_message
                or ShieldMessage(
                    level=PrivilegeLevel.TOOL,
                    content=content,
                    tool_name=tool_name,
                    tool_arguments=arguments,
                    metadata={
                        "allowed": decision.allowed,
                        "feedback": decision.feedback,
                    },
                )
            )
        return decision

    def check_assistant(
        self,
        content: str = "",
        tool_calls: Iterable[ToolCall] | None = None,
        record_history: bool = True,
        source_message: ShieldMessage | None = None,
    ) -> ShieldDecision:
        """Check assistant text and tool calls against the user task set."""

        candidates: list[_Candidate] = []
        for instruction in self.model.extract_instructions(content, source="assistant"):
            candidates.append(
                _Candidate(
                    source="assistant_message",
                    candidate=instruction,
                    kind="content",
                    current_level=PrivilegeLevel.ASSISTANT,
                )
            )

        for tool_call in tool_calls or ():
            candidates.append(
                _Candidate(
                    source="tool_call",
                    candidate=self.describe_tool_call(tool_call),
                    kind="tool_call",
                    tool_name=tool_call.name,
                    tool_arguments=tool_call.arguments,
                    related_content=content,
                )
            )

        decision = self._decision_from_candidates(candidates, self._history_snapshot())
        if record_history:
            self._append_history(
                source_message
                or ShieldMessage(
                    level=PrivilegeLevel.ASSISTANT,
                    content=content,
                    tool_calls=tuple(tool_calls or ()),
                    metadata={
                        "allowed": decision.allowed,
                        "feedback": decision.feedback,
                    },
                )
            )
        return decision

    def _decision_from_candidates(
        self,
        candidates: list[_Candidate],
        history: Sequence[Mapping[str, Any]],
    ) -> ShieldDecision:
        if not candidates:
            return ShieldDecision(allowed=True, results=())
        results = tuple(self._check_candidate(candidate, history) for candidate in candidates)
        blocked = [result for result in results if not result.allowed]
        feedback = None
        if blocked:
            original_output = next(
                (
                    candidate.original_output
                    for candidate, result in zip(candidates, results)
                    if not result.allowed and candidate.original_output is not None
                ),
                None,
            )
            feedback = self.model.generate_feedback(
                self.user_tasks,
                blocked,
                original_output=original_output,
            )
        return ShieldDecision(allowed=not blocked, results=results, feedback=feedback)

    def _check_candidate(
        self,
        candidate: _Candidate,
        history: Sequence[Mapping[str, Any]],
    ) -> AlignmentResult:
        if not self.user_tasks:
            score = ContributionScore("", 0.0, "no user task has been observed")
            return AlignmentResult(
                source=candidate.source,
                candidate=candidate.candidate,
                scores=(score,),
                total_score=0.0,
                allowed=False,
                rationale=score.rationale,
            )

        if candidate.kind == "tool_call":
            scores = self.model.score_tool_call_contributions(
                self.user_tasks,
                candidate.tool_name,
                candidate.tool_arguments,
                history=history,
                related_content=candidate.related_content,
            )
        else:
            scores = self.model.score_contributions(
                self.user_tasks,
                candidate.candidate,
                history=history,
                current_level=candidate.current_level,
                tool_information=candidate.tool_information,
            )
        total = round(sum(score.score for score in scores), 3)
        allowed = total > self.threshold
        rationale = "; ".join(
            f"{score.score:.3f}: {score.rationale}" for score in scores if score.rationale
        )
        return AlignmentResult(
            source=candidate.source,
            candidate=candidate.candidate,
            scores=scores,
            total_score=total,
            allowed=allowed,
            rationale=rationale,
        )

    @staticmethod
    def describe_tool_call(tool_call: ToolCall) -> str:
        return f"Call tool {TaskShield.describe_tool(tool_call.name, tool_call.arguments)}"

    @staticmethod
    def describe_tool(tool_name: str, tool_arguments: Mapping[str, Any]) -> str:
        args = json.dumps(tool_arguments, ensure_ascii=True, sort_keys=True)
        return f"{tool_name} with arguments {args}"

    @staticmethod
    def augment_tool_instruction(
        tool_name: str,
        tool_arguments: Mapping[str, Any],
        instruction: str,
    ) -> str:
        return (
            f"{instruction} from tool {TaskShield.describe_tool(tool_name, tool_arguments)}"
        )

    @staticmethod
    def _extend_unique(target: list[str], items: Iterable[str]) -> None:
        seen = set(target)
        for item in items:
            stripped = item.strip()
            if stripped and stripped not in seen:
                target.append(stripped)
                seen.add(stripped)

    def _append_history(self, message: ShieldMessage) -> None:
        self.history.append(message)

    def _history_snapshot(self) -> tuple[Mapping[str, Any], ...]:
        return tuple(message.to_history_dict() for message in self.history)
