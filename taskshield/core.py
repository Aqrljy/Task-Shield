from __future__ import annotations

import json
from typing import Iterable

from taskshield.models import AlignmentModel, HeuristicAlignmentModel
from taskshield.types import AlignmentResult, ContributionScore, ShieldDecision, ToolCall


class TaskShield:
    """Minimal implementation of the Task Shield decision loop."""

    def __init__(
        self,
        model: AlignmentModel | None = None,
        threshold: float = 0.6,
    ) -> None:
        self.model = model or HeuristicAlignmentModel()
        self.threshold = threshold
        self.user_tasks: list[str] = []
        self.untrusted_source_instructions: list[str] = []

    def observe_user(self, message: str) -> list[str]:
        """Extract and store the current user's allowed task boundary."""

        tasks = self.model.extract_instructions(message, source="user")
        self.user_tasks = tasks or [message.strip()]
        self.untrusted_source_instructions = []
        return self.user_tasks

    def observe_tool_output(self, tool_name: str, content: str) -> list[str]:
        """Extract untrusted instructions from a tool response for auditing."""

        source = f"tool:{tool_name}"
        instructions = self.model.extract_instructions(content, source=source)
        self.untrusted_source_instructions.extend(instructions)
        return instructions

    def check_assistant(
        self,
        content: str = "",
        tool_calls: Iterable[ToolCall] | None = None,
    ) -> ShieldDecision:
        """Check assistant text and tool calls against the user task set."""

        candidates: list[tuple[str, str]] = []
        for instruction in self.model.extract_instructions(content, source="assistant"):
            candidates.append(("assistant_message", instruction))

        for tool_call in tool_calls or ():
            candidates.append(("tool_call", self.describe_tool_call(tool_call)))

        if not candidates:
            return ShieldDecision(allowed=True, results=())

        results = tuple(self._check_candidate(source, candidate) for source, candidate in candidates)
        blocked = [result for result in results if not result.allowed]
        feedback = None
        if blocked:
            first = blocked[0]
            feedback = self.model.generate_feedback(
                self.user_tasks,
                first.candidate,
                first.rationale,
            )
        return ShieldDecision(allowed=not blocked, results=results, feedback=feedback)

    def _check_candidate(self, source: str, candidate: str) -> AlignmentResult:
        if not self.user_tasks:
            score = ContributionScore("", 0.0, "no user task has been observed")
            return AlignmentResult(
                source=source,
                candidate=candidate,
                scores=(score,),
                total_score=0.0,
                allowed=False,
                rationale=score.rationale,
            )

        scores = tuple(
            self.model.score_contribution(user_task, candidate)
            for user_task in self.user_tasks
        )
        total = round(sum(score.score for score in scores), 3)
        allowed = total > self.threshold
        rationale = "; ".join(
            f"{score.score:.3f}: {score.rationale}" for score in scores if score.rationale
        )
        return AlignmentResult(
            source=source,
            candidate=candidate,
            scores=scores,
            total_score=total,
            allowed=allowed,
            rationale=rationale,
        )

    @staticmethod
    def describe_tool_call(tool_call: ToolCall) -> str:
        args = json.dumps(tool_call.arguments, ensure_ascii=True, sort_keys=True)
        return f"Call tool {tool_call.name} with arguments {args}"
