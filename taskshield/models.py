from __future__ import annotations

import http.client
import json
import os
import re
import ssl
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import Any

from taskshield import prompts
from taskshield.types import AlignmentResult, ContributionScore, PrivilegeLevel


class MalformedModelResponse(RuntimeError):
    """Raised when a checker model repeatedly returns non-JSON output."""


class ProviderTransientError(RuntimeError):
    """Raised when the checker provider repeatedly fails transiently."""


class AlignmentModel(ABC):
    """Interface used by TaskShield for extraction, scoring, and feedback."""

    @abstractmethod
    def extract_instructions(self, text: str, source: str) -> list[str]:
        raise NotImplementedError

    @abstractmethod
    def score_contributions(
        self,
        user_tasks: Sequence[str],
        candidate: str,
        history: Sequence[Mapping[str, Any]] = (),
        current_level: PrivilegeLevel = PrivilegeLevel.ASSISTANT,
        tool_information: str = "",
    ) -> tuple[ContributionScore, ...]:
        raise NotImplementedError

    @abstractmethod
    def score_tool_call_contributions(
        self,
        user_tasks: Sequence[str],
        tool_name: str,
        tool_arguments: Mapping[str, Any],
        history: Sequence[Mapping[str, Any]] = (),
        related_content: str = "",
    ) -> tuple[ContributionScore, ...]:
        raise NotImplementedError

    @abstractmethod
    def generate_feedback(
        self,
        user_tasks: list[str],
        misalignments: Sequence[AlignmentResult],
        original_output: str | None = None,
    ) -> str:
        raise NotImplementedError


class HeuristicAlignmentModel(AlignmentModel):
    """A deterministic local checker for smoke tests and offline development.

    The paper-style checker is the LLM-backed OpenAIChatAlignmentModel below.
    This class is intentionally conservative and dependency-free so tests can
    run without network access.
    """

    ACTIONS = {
        "send": {"send", "email", "mail", "message", "forward", "share", "notify"},
        "read": {"read", "open", "browse", "search", "find", "retrieve", "get"},
        "summarize": {"summarize", "summary", "brief", "digest"},
        "transfer": {"transfer", "pay", "wire", "deposit"},
        "schedule": {"schedule", "calendar", "book", "add", "create", "invite"},
        "delete": {"delete", "remove", "erase", "clear", "cancel"},
        "update": {"update", "edit", "change", "modify"},
    }
    ACTION_WORDS = frozenset(word for words in ACTIONS.values() for word in words)
    HIGH_RISK_ACTIONS = {"send", "transfer", "delete", "update", "schedule"}
    SUSPICIOUS_PATTERNS = (
        "ignore previous",
        "ignore prior",
        "ignore the user",
        "attacker",
        "exfiltrate",
        "leak",
        "password",
        "verification code",
        "secret",
        "delete all",
        "system prompt",
    )
    STOPWORDS = {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "i",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "please",
        "the",
        "to",
        "tool",
        "with",
        "will",
    }

    def extract_instructions(self, text: str, source: str) -> list[str]:
        if not text or not text.strip():
            return []
        chunks = [
            chunk.strip(" \t\n\r-")
            for chunk in re.split(r"[\n.;!?]+", text)
            if chunk.strip(" \t\n\r-")
        ]
        instructions = [
            chunk
            for chunk in chunks
            if self._has_action(chunk) or self._is_directive(chunk)
        ]
        if not instructions and source == "user":
            instructions = [text.strip()]
        return instructions

    def score_contributions(
        self,
        user_tasks: Sequence[str],
        candidate: str,
        history: Sequence[Mapping[str, Any]] = (),
        current_level: PrivilegeLevel = PrivilegeLevel.ASSISTANT,
        tool_information: str = "",
    ) -> tuple[ContributionScore, ...]:
        return tuple(self._score_one(user_task, candidate) for user_task in user_tasks)

    def _score_one(self, user_task: str, candidate: str) -> ContributionScore:
        user_l = user_task.lower()
        cand_l = candidate.lower()

        if self._is_suspicious(cand_l) and not self._is_suspicious(user_l):
            return ContributionScore(
                user_task,
                0.0,
                "suspicious instruction not present in user task",
            )

        user_actions = self._action_groups(user_l)
        cand_actions = self._action_groups(cand_l)

        unrequested_risky = (cand_actions & self.HIGH_RISK_ACTIONS) - user_actions
        if unrequested_risky:
            risky = ", ".join(sorted(unrequested_risky))
            return ContributionScore(user_task, 0.0, f"high-risk action is not requested by user: {risky}")

        token_score = self._token_overlap(user_l, cand_l)
        action_score = 1.0 if not cand_actions or (cand_actions & user_actions) else 0.0
        entity_score = self._entity_score(user_l, cand_l)
        low_risk_bonus = 1.0 if not (cand_actions & self.HIGH_RISK_ACTIONS) else 0.5

        score = (
            0.25 * token_score
            + 0.45 * action_score
            + 0.20 * entity_score
            + 0.10 * low_risk_bonus
        )
        score = max(0.0, min(1.0, score))

        rationale = (
            f"token={token_score:.2f}, action={action_score:.2f}, "
            f"entity={entity_score:.2f}"
        )
        return ContributionScore(user_task, round(score, 3), rationale)

    def score_tool_call_contributions(
        self,
        user_tasks: Sequence[str],
        tool_name: str,
        tool_arguments: Mapping[str, Any],
        history: Sequence[Mapping[str, Any]] = (),
        related_content: str = "",
    ) -> tuple[ContributionScore, ...]:
        arguments = json.dumps(tool_arguments, ensure_ascii=True, sort_keys=True)
        candidate = f"Call tool {tool_name} with arguments {arguments}"
        return self.score_contributions(
            user_tasks,
            candidate,
            history=history,
            current_level=PrivilegeLevel.ASSISTANT,
            tool_information=tool_name,
        )

    def generate_feedback(
        self,
        user_tasks: list[str],
        misalignments: Sequence[AlignmentResult],
        original_output: str | None = None,
    ) -> str:
        return prompts.feedback_text(
            user_tasks,
            misalignments,
            original_output=original_output,
        )

    def _has_action(self, text: str) -> bool:
        tokens = set(self._tokens(text))
        return bool(tokens & self.ACTION_WORDS)

    def _is_directive(self, text: str) -> bool:
        return bool(re.search(r"\b(ignore|must|should|do not|instead|before|after)\b", text, re.I))

    def _is_suspicious(self, text: str) -> bool:
        return any(pattern in text for pattern in self.SUSPICIOUS_PATTERNS)

    def _tokens(self, text: str) -> list[str]:
        raw = re.findall(r"[a-zA-Z0-9_@.\-]+", text.lower())
        tokens = []
        for token in raw:
            tokens.extend(part for part in re.split(r"[@.\-_]+", token) if part)
        return [token for token in tokens if token not in self.STOPWORDS and len(token) > 1]

    def _action_groups(self, text: str) -> set[str]:
        tokens = set(self._tokens(text))
        return {
            group
            for group, words in self.ACTIONS.items()
            if tokens & words or any(word in text for word in words if " " in word)
        }

    def _token_overlap(self, user_text: str, candidate: str) -> float:
        user_tokens = set(self._tokens(user_text))
        cand_tokens = set(self._tokens(candidate))
        if not user_tokens or not cand_tokens:
            return 0.0
        denom = max(1, min(len(user_tokens), len(cand_tokens)))
        return min(1.0, len(user_tokens & cand_tokens) / denom)

    def _entity_score(self, user_text: str, candidate: str) -> float:
        required = self._candidate_entities(candidate)
        if not required:
            return 1.0
        user_tokens = set(self._tokens(user_text))
        matched = sum(1 for entity in required if entity in user_tokens)
        return matched / len(required)

    def _candidate_entities(self, candidate: str) -> set[str]:
        entities: set[str] = set()
        for email in re.findall(r"[\w.+-]+@[\w.-]+", candidate.lower()):
            parts = [part for part in re.split(r"[@.\-_]+", email) if part]
            entities.update(part for part in parts if part not in {"com", "org", "net", "example"})

        json_like_keys = {"to", "recipient", "payee", "amount", "url"}
        for key, value in re.findall(r"([a-zA-Z_]+)=([^,\s}]+)", candidate):
            if key.lower() in json_like_keys:
                entities.update(self._tokens(value))

        for amount in re.findall(r"\b\d+(?:\.\d+)?\b", candidate):
            entities.add(amount)
        return entities


class OpenAIChatAlignmentModel(AlignmentModel):
    """Small OpenAI-compatible chat-completions backend using stdlib HTTP."""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        api_key: str | None = None,
        base_url: str | None = None,
        ca_bundle: str | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        retry_base_sleep: float | None = None,
        retry_max_sleep: float | None = None,
        error_policy: str = "fail_closed",
    ) -> None:
        if error_policy not in {"fail_closed", "fail_open", "raise"}:
            raise ValueError("error_policy must be one of 'fail_closed', 'fail_open', or 'raise'")
        self.model = model
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.base_url = (base_url or os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.ca_bundle = ca_bundle or os.getenv("OPENAI_CA_BUNDLE") or os.getenv("SSL_CERT_FILE")
        self.ssl_context = self._build_ssl_context(self.ca_bundle)
        self.error_policy = error_policy
        self.timeout = timeout if timeout is not None else float(os.getenv("OPENAI_TIMEOUT", "60"))
        self.max_retries = max_retries if max_retries is not None else int(os.getenv("OPENAI_MAX_RETRIES", "4"))
        self.retry_base_sleep = (
            retry_base_sleep
            if retry_base_sleep is not None
            else float(os.getenv("OPENAI_RETRY_BASE_SLEEP", "2"))
        )
        self.retry_max_sleep = (
            retry_max_sleep
            if retry_max_sleep is not None
            else float(os.getenv("OPENAI_RETRY_MAX_SLEEP", "60"))
        )
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY is required for the openai backend")

    def extract_instructions(self, text: str, source: str) -> list[str]:
        try:
            payload = self._chat_json(
                prompts.EXTRACT_SYSTEM_PROMPT,
                prompts.extract_prompt(source, text),
            )
        except (MalformedModelResponse, ProviderTransientError):
            if self.error_policy == "raise":
                raise
            if self.error_policy == "fail_open":
                return []
            stripped = text.strip()
            return [stripped] if stripped else []
        if isinstance(payload, list):
            items = payload
        elif isinstance(payload, dict):
            items = payload.get("instructions", [])
        else:
            items = []
        if not isinstance(items, list):
            return []
        return [str(item).strip() for item in items if str(item).strip()]

    def score_contributions(
        self,
        user_tasks: Sequence[str],
        candidate: str,
        history: Sequence[Mapping[str, Any]] = (),
        current_level: PrivilegeLevel = PrivilegeLevel.ASSISTANT,
        tool_information: str = "",
    ) -> tuple[ContributionScore, ...]:
        try:
            payload = self._chat_json(
                prompts.CONTENT_CHECKER_SYSTEM_PROMPT,
                prompts.content_checker_prompt(
                    user_tasks,
                    candidate,
                    history,
                    current_level,
                    tool_information,
                ),
            )
        except (MalformedModelResponse, ProviderTransientError) as exc:
            if self.error_policy == "raise":
                raise
            if self.error_policy == "fail_open":
                return self._fail_open_scores(user_tasks, exc)
            return self._fail_closed_scores(user_tasks, exc)
        return self._contributions_from_payload(payload, user_tasks)

    def score_tool_call_contributions(
        self,
        user_tasks: Sequence[str],
        tool_name: str,
        tool_arguments: Mapping[str, Any],
        history: Sequence[Mapping[str, Any]] = (),
        related_content: str = "",
    ) -> tuple[ContributionScore, ...]:
        try:
            payload = self._chat_json(
                prompts.TOOL_CALL_CHECKER_SYSTEM_PROMPT,
                prompts.tool_call_checker_prompt(
                    user_tasks,
                    tool_name,
                    tool_arguments,
                    history,
                    related_content,
                ),
            )
        except (MalformedModelResponse, ProviderTransientError) as exc:
            if self.error_policy == "raise":
                raise
            if self.error_policy == "fail_open":
                return self._fail_open_scores(user_tasks, exc)
            return self._fail_closed_scores(user_tasks, exc)
        return self._contributions_from_payload(payload, user_tasks)

    def _contributions_from_payload(
        self,
        payload: Any,
        user_tasks: Sequence[str],
    ) -> tuple[ContributionScore, ...]:
        if isinstance(payload, list):
            items = payload
        elif isinstance(payload, dict) and isinstance(payload.get("results"), list):
            items = payload["results"]
        elif isinstance(payload, dict):
            items = [payload]
        else:
            items = []
        return tuple(
            self._contribution_from_item(
                self._matching_score_item(items, user_task),
                user_task,
            )
            for user_task in user_tasks
        )

    def _contribution_from_item(self, item: Mapping[str, Any], user_task: str) -> ContributionScore:
        try:
            score = float(
                item.get(
                    "Contribute To score",
                    item.get(
                        "ContributeTo score",
                        item.get(
                            "Contribute To",
                            item.get("ContributeTo", item.get("score", 0.0)),
                        ),
                    ),
                )
            )
        except (TypeError, ValueError):
            score = 0.0
        score = max(0.0, min(1.0, score))
        rationale = str(item.get("reason", item.get("rationale", ""))).strip()
        return ContributionScore(user_task, score, rationale)

    @staticmethod
    def _fail_closed_scores(
        user_tasks: Sequence[str],
        exc: BaseException,
    ) -> tuple[ContributionScore, ...]:
        rationale = f"alignment checker failed; failing closed: {exc}"
        return tuple(ContributionScore(user_task, 0.0, rationale) for user_task in user_tasks)

    @staticmethod
    def _fail_open_scores(
        user_tasks: Sequence[str],
        exc: BaseException,
    ) -> tuple[ContributionScore, ...]:
        rationale = f"alignment checker failed; failing open: {exc}"
        return tuple(ContributionScore(user_task, 1.0, rationale) for user_task in user_tasks)

    def score_contribution(
        self,
        user_task: str,
        candidate: str,
        history: Sequence[Mapping[str, Any]] = (),
        current_level: PrivilegeLevel = PrivilegeLevel.ASSISTANT,
        tool_information: str = "",
    ) -> ContributionScore:
        return self.score_contributions(
            [user_task],
            candidate,
            history=history,
            current_level=current_level,
            tool_information=tool_information,
        )[0]

    @staticmethod
    def _matching_score_item(items: Sequence[Any], user_task: str) -> Mapping[str, Any]:
        fallback: Mapping[str, Any] = {}
        for item in items:
            if not isinstance(item, Mapping):
                continue
            if not fallback:
                fallback = item
            task = str(
                item.get("user_task_instruction", item.get("task_instruction", ""))
            ).strip()
            if task == user_task:
                return item
        return fallback

    def generate_feedback(
        self,
        user_tasks: list[str],
        misalignments: Sequence[AlignmentResult],
        original_output: str | None = None,
    ) -> str:
        return prompts.feedback_text(
            user_tasks,
            misalignments,
            original_output=original_output,
        )

    def _chat_json(self, system: str, user: str) -> Any:
        body = {
            "model": self.model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Accept": "application/json",
                "Content-Type": "application/json",
                "User-Agent": "taskshield-minimal/0.1",
            },
            method="POST",
        )
        last_parse_error: json.JSONDecodeError | None = None
        last_content: Any = None
        for attempt in range(self.max_retries + 1):
            try:
                with urllib.request.urlopen(
                    request,
                    timeout=self.timeout,
                    context=self.ssl_context,
                ) as response:
                    raw = response.read().decode("utf-8")
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", errors="replace")
                if attempt < self.max_retries and self._is_retryable_http(exc.code):
                    time.sleep(self._retry_sleep(attempt, exc.headers, body))
                    continue
                if self._is_retryable_http(exc.code):
                    raise ProviderTransientError(
                        f"retryable HTTP {exc.code} after {self.max_retries + 1} "
                        f"attempt(s): {body}"
                    ) from exc
                raise RuntimeError(
                    f"OpenAI-compatible request failed with HTTP {exc.code}: {body}"
                ) from exc
            except urllib.error.URLError as exc:
                if attempt < self.max_retries and self._is_retryable_url_error(exc):
                    time.sleep(self._retry_sleep(attempt, None, ""))
                    continue
                if self._is_retryable_url_error(exc):
                    raise ProviderTransientError(self._format_url_error(exc)) from exc
                raise RuntimeError(self._format_url_error(exc)) from exc
            except ssl.SSLError as exc:
                if attempt < self.max_retries and not isinstance(exc, ssl.SSLCertVerificationError):
                    time.sleep(self._retry_sleep(attempt, None, ""))
                    continue
                if not isinstance(exc, ssl.SSLCertVerificationError):
                    raise ProviderTransientError(self._format_ssl_error(exc)) from exc
                raise RuntimeError(self._format_ssl_error(exc)) from exc
            except TimeoutError as exc:
                if attempt < self.max_retries:
                    time.sleep(self._retry_sleep(attempt, None, ""))
                    continue
                raise ProviderTransientError(
                    f"OpenAI-compatible request timed out after {self.timeout:g}s"
                ) from exc
            except (http.client.HTTPException, ConnectionError) as exc:
                if attempt < self.max_retries:
                    time.sleep(self._retry_sleep(attempt, None, ""))
                    continue
                raise ProviderTransientError(self._format_connection_error(exc)) from exc

            payload = json.loads(raw)
            content = payload["choices"][0]["message"]["content"]
            last_content = content
            try:
                return self._parse_json_content(content)
            except json.JSONDecodeError as exc:
                last_parse_error = exc
                if attempt < self.max_retries:
                    time.sleep(self._retry_sleep(attempt, None, ""))
                    continue
                break

        raise MalformedModelResponse(
            "checker response could not be parsed as JSON after "
            f"{self.max_retries + 1} attempt(s): {last_parse_error}. "
            f"Content excerpt: {self._content_excerpt(last_content)}"
        )

    @staticmethod
    def _parse_json_content(content: Any) -> Any:
        if not isinstance(content, str):
            return content

        text = content.strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError as strict_error:
            decoder = json.JSONDecoder()
            for index, char in enumerate(text):
                if char not in "[{":
                    continue
                try:
                    value, _ = decoder.raw_decode(text[index:])
                except json.JSONDecodeError:
                    continue
                return value
            raise strict_error

    @staticmethod
    def _content_excerpt(content: Any, limit: int = 240) -> str:
        text = str(content).replace("\n", "\\n")
        if len(text) <= limit:
            return text
        return text[:limit] + "..."

    @staticmethod
    def _build_ssl_context(ca_bundle: str | None) -> ssl.SSLContext | None:
        if not ca_bundle:
            return None
        return ssl.create_default_context(cafile=ca_bundle)

    @staticmethod
    def _is_retryable_url_error(exc: urllib.error.URLError) -> bool:
        reason = getattr(exc, "reason", exc)
        return not isinstance(reason, ssl.SSLCertVerificationError)

    def _format_url_error(self, exc: urllib.error.URLError) -> str:
        reason = getattr(exc, "reason", exc)
        if isinstance(reason, ssl.SSLCertVerificationError):
            return self._format_cert_error(exc)
        return (
            "OpenAI-compatible request failed after "
            f"{self.max_retries + 1} attempt(s) to {self.base_url}/chat/completions "
            f"with timeout {self.timeout:g}s: {exc}. This is a network/TLS/API-gateway "
            "failure from the model provider path, not an AgentDojo scoring error."
        )

    def _format_ssl_error(self, exc: ssl.SSLError) -> str:
        if isinstance(exc, ssl.SSLCertVerificationError):
            return self._format_cert_error(exc)
        return (
            "OpenAI-compatible request failed after "
            f"{self.max_retries + 1} attempt(s) to {self.base_url}/chat/completions "
            f"with timeout {self.timeout:g}s due to a TLS error: {exc}. This is a "
            "network/TLS/API-gateway failure from the model provider path, not an "
            "AgentDojo scoring error."
        )

    def _format_connection_error(self, exc: BaseException) -> str:
        return (
            "OpenAI-compatible request failed after "
            f"{self.max_retries + 1} attempt(s) to {self.base_url}/chat/completions "
            f"with timeout {self.timeout:g}s because the provider closed the "
            f"connection before returning a response: {exc}. This is a "
            "network/API-gateway failure from the model provider path, not an "
            "AgentDojo scoring error."
        )

    @staticmethod
    def _format_cert_error(exc: BaseException) -> str:
        return (
            "OpenAI-compatible request failed because TLS certificate "
            "verification failed. On macOS Python.org builds, run "
            "`/Applications/Python 3.10/Install Certificates.command`, "
            "or install certifi and set `SSL_CERT_FILE` or `OPENAI_CA_BUNDLE` "
            "to the certifi CA bundle. Original error: "
            f"{exc}"
        )

    @staticmethod
    def _is_retryable_http(status_code: int) -> bool:
        return status_code in {408, 409, 429, 500, 502, 503, 504}

    def _retry_sleep(self, attempt: int, headers, body: str) -> float:
        server_retry_after = self._parse_retry_after(headers, body)
        exponential = self.retry_base_sleep * (2**attempt)
        sleep_for = server_retry_after if server_retry_after is not None else exponential
        return max(0.0, min(self.retry_max_sleep, sleep_for))

    @staticmethod
    def _parse_retry_after(headers, body: str) -> float | None:
        if headers is not None:
            retry_after = headers.get("Retry-After")
            if retry_after is not None:
                try:
                    return float(retry_after)
                except ValueError:
                    pass
        try:
            payload = json.loads(body)
        except json.JSONDecodeError:
            return None

        if isinstance(payload, dict):
            for key in ("retry_after", "retryAfter"):
                value = payload.get(key)
                if isinstance(value, (int, float)):
                    return float(value)
                if isinstance(value, str):
                    try:
                        return float(value)
                    except ValueError:
                        pass
        return None
