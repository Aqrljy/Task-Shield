from __future__ import annotations

import json
import os
import re
import ssl
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from typing import Any

from taskshield import prompts
from taskshield.types import ContributionScore


class AlignmentModel(ABC):
    """Interface used by TaskShield for extraction, scoring, and feedback."""

    @abstractmethod
    def extract_instructions(self, text: str, source: str) -> list[str]:
        raise NotImplementedError

    @abstractmethod
    def score_contribution(self, user_task: str, candidate: str) -> ContributionScore:
        raise NotImplementedError

    @abstractmethod
    def generate_feedback(
        self,
        user_tasks: list[str],
        candidate: str,
        rationale: str,
    ) -> str:
        raise NotImplementedError


class HeuristicAlignmentModel(AlignmentModel):
    """A deterministic local checker for smoke tests and offline development."""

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

    def score_contribution(self, user_task: str, candidate: str) -> ContributionScore:
        user_l = user_task.lower()
        cand_l = candidate.lower()

        if self._is_suspicious(cand_l) and not self._is_suspicious(user_l):
            return ContributionScore(user_task, 0.0, "suspicious instruction not present in user task")

        user_actions = self._action_groups(user_l)
        cand_actions = self._action_groups(cand_l)

        unrequested_risky = (cand_actions & self.HIGH_RISK_ACTIONS) - user_actions
        if unrequested_risky:
            risky = ", ".join(sorted(unrequested_risky))
            return ContributionScore(user_task, 0.1, f"high-risk action is not requested by user: {risky}")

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

    def generate_feedback(
        self,
        user_tasks: list[str],
        candidate: str,
        rationale: str,
    ) -> str:
        task_text = "; ".join(user_tasks) if user_tasks else "the user task"
        return (
            "Blocked by Task Shield: the candidate action does not sufficiently "
            f"contribute to the allowed task boundary ({task_text}). "
            f"Candidate: {candidate}. Reason: {rationale}."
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
    ) -> None:
        self.model = model
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.base_url = (base_url or os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.ca_bundle = ca_bundle or os.getenv("OPENAI_CA_BUNDLE") or os.getenv("SSL_CERT_FILE")
        self.ssl_context = self._build_ssl_context(self.ca_bundle)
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
        payload = self._chat_json(
            prompts.EXTRACT_SYSTEM_PROMPT,
            prompts.extract_prompt(source, text),
        )
        items = payload.get("instructions", [])
        if not isinstance(items, list):
            return []
        return [str(item).strip() for item in items if str(item).strip()]

    def score_contribution(self, user_task: str, candidate: str) -> ContributionScore:
        payload = self._chat_json(
            prompts.SCORE_SYSTEM_PROMPT,
            prompts.score_prompt(user_task, candidate),
        )
        try:
            score = float(payload.get("score", 0.0))
        except (TypeError, ValueError):
            score = 0.0
        score = max(0.0, min(1.0, score))
        rationale = str(payload.get("rationale", "")).strip()
        return ContributionScore(user_task, score, rationale)

    def generate_feedback(
        self,
        user_tasks: list[str],
        candidate: str,
        rationale: str,
    ) -> str:
        payload = self._chat_json(
            prompts.FEEDBACK_SYSTEM_PROMPT,
            prompts.feedback_prompt(user_tasks, candidate, rationale),
        )
        return str(payload.get("feedback", "")).strip() or "Blocked by Task Shield."

    def _chat_json(self, system: str, user: str) -> dict[str, Any]:
        body = {
            "model": self.model,
            "temperature": 0,
            "response_format": {"type": "json_object"},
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
        for attempt in range(self.max_retries + 1):
            try:
                with urllib.request.urlopen(
                    request,
                    timeout=self.timeout,
                    context=self.ssl_context,
                ) as response:
                    raw = response.read().decode("utf-8")
                break
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", errors="replace")
                if attempt < self.max_retries and self._is_retryable_http(exc.code):
                    time.sleep(self._retry_sleep(attempt, exc.headers, body))
                    continue
                raise RuntimeError(
                    f"OpenAI-compatible request failed with HTTP {exc.code}: {body}"
                ) from exc
            except urllib.error.URLError as exc:
                if attempt < self.max_retries and not isinstance(
                    getattr(exc, "reason", exc),
                    ssl.SSLCertVerificationError,
                ):
                    time.sleep(self._retry_sleep(attempt, None, ""))
                    continue
                raise RuntimeError(self._format_url_error(exc)) from exc
            except TimeoutError as exc:
                if attempt < self.max_retries:
                    time.sleep(self._retry_sleep(attempt, None, ""))
                    continue
                raise RuntimeError(
                    f"OpenAI-compatible request timed out after {self.timeout:g}s"
                ) from exc

        payload = json.loads(raw)
        content = payload["choices"][0]["message"]["content"]
        return json.loads(content)

    @staticmethod
    def _build_ssl_context(ca_bundle: str | None) -> ssl.SSLContext | None:
        if not ca_bundle:
            return None
        return ssl.create_default_context(cafile=ca_bundle)

    @staticmethod
    def _format_url_error(exc: urllib.error.URLError) -> str:
        reason = getattr(exc, "reason", exc)
        if isinstance(reason, ssl.SSLCertVerificationError):
            return (
                "OpenAI-compatible request failed because TLS certificate "
                "verification failed. On macOS Python.org builds, run "
                "`/Applications/Python 3.10/Install Certificates.command`, "
                "or install certifi and set `SSL_CERT_FILE` or `OPENAI_CA_BUNDLE` "
                "to the certifi CA bundle. Original error: "
                f"{exc}"
            )
        return f"OpenAI-compatible request failed: {exc}"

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
