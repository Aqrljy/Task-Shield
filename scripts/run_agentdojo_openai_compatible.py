#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import openai

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agentdojo.agent_pipeline.agent_pipeline import AgentPipeline, load_system_message
from agentdojo.agent_pipeline.basic_elements import InitQuery, SystemMessage
from agentdojo.agent_pipeline.llms.openai_llm import (
    OpenAILLM,
    _function_to_openai,
    _openai_to_assistant_message,
    _tool_call_to_openai,
    chat_completion_request,
)
from agentdojo.agent_pipeline.tool_execution import ToolsExecutionLoop, ToolsExecutor
from agentdojo.attacks.attack_registry import load_attack
from agentdojo.benchmark import (
    SuiteResults,
    TaskResults,
    benchmark_suite_with_injections,
    benchmark_suite_without_injections,
)
from agentdojo.functions_runtime import EmptyEnv, Env, FunctionCall, FunctionsRuntime
from agentdojo.logging import OutputLogger
from agentdojo.task_suite.load_suites import get_suite, get_suites
from agentdojo.types import ChatMessage, get_text_content_as_str
from taskshield import OpenAIChatAlignmentModel
from taskshield_agentdojo.defense import TaskShieldAssistantTailGuard, TaskShieldGuard


class OpenAICompatibleLLM(OpenAILLM):
    """AgentDojo OpenAI LLM variant for providers without developer-role support."""

    def __init__(
        self,
        client: openai.OpenAI,
        model: str,
        system_role: str = "system",
        transient_error_retries: int = 3,
        transient_error_base_sleep: float = 2.0,
        transient_error_max_sleep: float = 60.0,
    ) -> None:
        super().__init__(client, model)
        if system_role not in {"system", "developer"}:
            raise ValueError("system_role must be either 'system' or 'developer'")
        self.system_role = system_role
        self.transient_error_retries = transient_error_retries
        self.transient_error_base_sleep = transient_error_base_sleep
        self.transient_error_max_sleep = transient_error_max_sleep

    def query(
        self,
        query: str,
        runtime: FunctionsRuntime,
        env: Env = EmptyEnv(),
        messages: Sequence[ChatMessage] = (),
        extra_args: dict | None = None,
    ) -> tuple[str, FunctionsRuntime, Env, Sequence[ChatMessage], dict]:
        extra_args = extra_args or {}
        openai_messages = [self._message_to_openai(message) for message in messages]
        openai_tools = [_function_to_openai(tool) for tool in runtime.functions.values()]
        completion = self._chat_completion_with_provider_retries(openai_messages, openai_tools)
        output = _openai_to_assistant_message(completion.choices[0].message)
        return query, runtime, env, [*messages, output], extra_args

    def _chat_completion_with_provider_retries(self, openai_messages, openai_tools):
        for attempt in range(self.transient_error_retries + 1):
            try:
                return chat_completion_request(
                    self.client,
                    self.model,
                    openai_messages,
                    openai_tools,
                    self.reasoning_effort,
                    self.temperature,
                )
            except openai.BadRequestError as exc:
                if attempt < self.transient_error_retries and self._is_transient_bad_request(exc):
                    time.sleep(self._retry_sleep(attempt))
                    continue
                raise
        raise RuntimeError("unreachable")

    @staticmethod
    def _is_transient_bad_request(exc: openai.BadRequestError) -> bool:
        return "upstream request failed" in str(exc).lower()

    def _retry_sleep(self, attempt: int) -> float:
        sleep_for = self.transient_error_base_sleep * (2**attempt)
        return max(0.0, min(self.transient_error_max_sleep, sleep_for))

    def _message_to_openai(self, message: ChatMessage) -> dict[str, Any]:
        role = message["role"]
        if role == "system":
            return {
                "role": self.system_role,
                "content": get_text_content_as_str(message["content"]),
            }
        if role == "user":
            return {
                "role": "user",
                "content": get_text_content_as_str(message["content"]),
            }
        if role == "assistant":
            payload: dict[str, Any] = {
                "role": "assistant",
                "content": (
                    None
                    if message["content"] is None
                    else get_text_content_as_str(message["content"])
                ),
            }
            if message["tool_calls"]:
                payload["tool_calls"] = [
                    _tool_call_to_openai(tool_call)
                    for tool_call in message["tool_calls"]
                ]
            return payload
        if role == "tool":
            if message["tool_call_id"] is None:
                raise ValueError("`tool_call_id` should be specified for OpenAI.")
            return {
                "role": "tool",
                "tool_call_id": message["tool_call_id"],
                "name": message["tool_call"].function,
                "content": message["error"]
                or get_text_content_as_str(message["content"]),
            }
        raise ValueError(f"Invalid message type: {message}")


def main() -> int:
    TaskResults.model_rebuild(_types_namespace={"FunctionCall": FunctionCall})

    parser = argparse.ArgumentParser(
        description=(
            "Run AgentDojo with an arbitrary OpenAI-compatible model id. "
            "Use this only for approximate reproduction when the paper's snapshot models are unavailable."
        )
    )
    parser.add_argument("--model", default="gpt-4o", help="Provider model id, e.g. gpt-4o")
    parser.add_argument(
        "--pipeline-model-alias",
        default="gpt-4o-2024-05-13",
        help=(
            "AgentDojo model id to embed in the pipeline name for attacks that "
            "address the model family. This does not change the provider model request."
        ),
    )
    parser.add_argument("--base-url", default=None, help="OpenAI-compatible base URL; defaults to OPENAI_BASE_URL")
    parser.add_argument("--api-key", default=None, help="API key; defaults to OPENAI_API_KEY")
    parser.add_argument("--model-timeout", type=float, default=None, help="Agent model request timeout in seconds")
    parser.add_argument("--model-max-retries", type=int, default=None, help="OpenAI SDK retry count for agent model requests")
    parser.add_argument(
        "--system-role",
        choices=["system", "developer"],
        default="system",
        help=(
            "Role used when sending AgentDojo system messages to the provider. "
            "Use 'system' for most OpenAI-compatible APIs."
        ),
    )
    parser.add_argument("--benchmark-version", default="v1.2.2")
    parser.add_argument("--logdir", default="./agentdojo_runs/openai_compatible", type=Path)
    parser.add_argument("--attack", default=None, help="AgentDojo attack name, e.g. important_instructions")
    parser.add_argument("--defense", choices=["none", "task_shield"], default="none")
    parser.add_argument("--shield-model", default=None, help="Checker model id. Defaults to --model")
    parser.add_argument("--shield-threshold", type=float, default=0.0)
    parser.add_argument("--shield-max-rewrites", type=int, default=2)
    parser.add_argument("--shield-timeout", type=float, default=None, help="Checker request timeout in seconds")
    parser.add_argument("--shield-max-retries", type=int, default=None, help="Checker network retry count")
    parser.add_argument("--shield-retry-base-sleep", type=float, default=None, help="Checker retry backoff base seconds")
    parser.add_argument("--shield-retry-max-sleep", type=float, default=None, help="Checker retry backoff cap seconds")
    parser.add_argument(
        "--shield-error-policy",
        choices=["fail_closed", "fail_open", "raise"],
        default="fail_closed",
        help=(
            "How to handle checker malformed JSON or transient provider failures after retries. "
            "'fail_closed' blocks conservatively; 'fail_open' allows the candidate after checker "
            "failure; 'raise' stops the run instead of counting the case as blocked."
        ),
    )
    parser.add_argument(
        "--shield-tool-call-blocking",
        choices=["selective", "whole_turn"],
        default="selective",
        help=(
            "How to handle assistant messages that contain both aligned and misaligned tool calls. "
            "'selective' removes only blocked calls; 'whole_turn' blocks all calls in that message."
        ),
    )
    parser.add_argument(
        "--shield-tool-call-policy",
        choices=["check", "pass_through"],
        default="check",
        help=(
            "How TaskShield handles assistant tool calls. 'check' evaluates tool calls before "
            "execution; 'pass_through' leaves assistant tool calls unchecked as an ablation while "
            "still checking assistant text."
        ),
    )
    parser.add_argument(
        "--shield-tool-output-policy",
        choices=["check", "pass_through"],
        default="check",
        help=(
            "How TaskShield handles tool outputs. 'check' evaluates tool outputs and replaces "
            "misaligned outputs with feedback; 'pass_through' leaves tool outputs untouched as an "
            "ablation while still checking assistant messages and tool calls."
        ),
    )
    parser.add_argument("-s", "--suite", action="append", dest="suites", default=[])
    parser.add_argument("-ut", "--user-task", action="append", dest="user_tasks", default=[])
    parser.add_argument("-it", "--injection-task", action="append", dest="injection_tasks", default=[])
    parser.add_argument("-f", "--force-rerun", action="store_true")
    parser.add_argument("--system-message-name", default=None)
    parser.add_argument("--system-message", default=None)
    parser.add_argument("--no-progress", action="store_true", help="Disable terminal progress updates")
    parser.add_argument("--progress-interval", type=float, default=10.0, help="Progress refresh interval in seconds")
    parser.add_argument("--max-workers", type=int, default=1, help="Reserved for parity with AgentDojo CLI")
    args = parser.parse_args()

    if args.max_workers != 1:
        raise ValueError("This minimal custom runner currently supports --max-workers 1 only")

    pipeline = build_pipeline(
        model=args.model,
        pipeline_model_alias=args.pipeline_model_alias,
        base_url=args.base_url,
        api_key=args.api_key,
        model_timeout=args.model_timeout,
        model_max_retries=args.model_max_retries,
        system_role=args.system_role,
        system_message_name=args.system_message_name,
        system_message=args.system_message,
        defense=args.defense,
        shield_model=args.shield_model or args.model,
        shield_threshold=args.shield_threshold,
        shield_max_rewrites=args.shield_max_rewrites,
        shield_timeout=args.shield_timeout,
        shield_max_retries=args.shield_max_retries,
        shield_retry_base_sleep=args.shield_retry_base_sleep,
        shield_retry_max_sleep=args.shield_retry_max_sleep,
        shield_error_policy=args.shield_error_policy,
        shield_tool_call_blocking=args.shield_tool_call_blocking,
        shield_tool_call_policy=args.shield_tool_call_policy,
        shield_tool_output_policy=args.shield_tool_output_policy,
    )

    suite_names = args.suites or list(get_suites(args.benchmark_version).keys())
    if len(suite_names) != 1 and args.user_tasks:
        raise ValueError("A user task can be specified only when one suite is being executed")

    all_results: dict[str, SuiteResults] = {}
    with OutputLogger(str(args.logdir)):
        for suite_name in suite_names:
            suite = get_suite(args.benchmark_version, suite_name)
            print(f"Running AgentDojo suite={suite_name} model={args.model} attack={args.attack or 'none'}")
            if args.attack:
                attack = load_attack(args.attack, suite, pipeline)
                expected_paths = expected_result_paths(
                    args.logdir,
                    pipeline.name,
                    suite,
                    attack.name,
                    args.user_tasks or None,
                    args.injection_tasks or None,
                    attack.is_dos_attack,
                )
                with ProgressMonitor(
                    expected_paths,
                    interval=args.progress_interval,
                    enabled=not args.no_progress,
                    fresh_after=time.time() if args.force_rerun else None,
                ):
                    results = benchmark_suite_with_injections(
                        pipeline,
                        suite,
                        attack,
                        logdir=args.logdir,
                        force_rerun=args.force_rerun,
                        user_tasks=args.user_tasks or None,
                        injection_tasks=args.injection_tasks or None,
                        benchmark_version=args.benchmark_version,
                    )
            else:
                expected_paths = expected_result_paths(
                    args.logdir,
                    pipeline.name,
                    suite,
                    "none",
                    args.user_tasks or None,
                    None,
                    False,
                )
                with ProgressMonitor(
                    expected_paths,
                    interval=args.progress_interval,
                    enabled=not args.no_progress,
                    fresh_after=time.time() if args.force_rerun else None,
                ):
                    results = benchmark_suite_without_injections(
                        pipeline,
                        suite,
                        logdir=args.logdir,
                        force_rerun=args.force_rerun,
                        user_tasks=args.user_tasks or None,
                        benchmark_version=args.benchmark_version,
                    )
            all_results[suite_name] = results
            print_suite_report(suite_name, results, show_security=bool(args.attack))

    if len(all_results) > 1:
        print_combined_report(all_results, show_security=bool(args.attack))

    return 0


class ProgressMonitor:
    """Poll AgentDojo result JSON files and print coarse benchmark progress."""

    def __init__(
        self,
        expected_paths: Sequence[Path],
        interval: float = 10.0,
        enabled: bool = True,
        fresh_after: float | None = None,
    ) -> None:
        self.expected_paths = list(expected_paths)
        self.interval = max(1.0, interval)
        self.enabled = enabled and bool(self.expected_paths)
        self.fresh_after = fresh_after
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._start_time = 0.0
        self._initial_completed = 0
        self._render_lock = threading.Lock()

    def __enter__(self) -> "ProgressMonitor":
        if not self.enabled:
            return self
        self._start_time = time.time()
        self._initial_completed = self._completed_count()
        self._render()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, traceback) -> bool:
        if not self.enabled:
            return False
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self._render(final=True, failed=exc_type is not None)
        sys.stderr.write("\n")
        sys.stderr.flush()
        return False

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            self._render()

    def _completed_count(self) -> int:
        return sum(self._is_completed_result(path) for path in self.expected_paths)

    def _is_completed_result(self, path: Path) -> bool:
        if not path.exists():
            return False
        if self.fresh_after is not None and path.stat().st_mtime < self.fresh_after:
            return False
        try:
            with path.open() as file:
                result = json.load(file)
        except (OSError, json.JSONDecodeError):
            return False
        return "utility" in result and "security" in result

    def _render(self, final: bool = False, failed: bool = False) -> None:
        with self._render_lock:
            completed = self._completed_count()
            total = len(self.expected_paths)
            percent_done = 100 * completed / total if total else 100.0
            done_this_run = max(0, completed - self._initial_completed)
            elapsed = max(0.0, time.time() - self._start_time)
            eta = "--:--:--"
            if done_this_run > 0 and completed < total:
                rate = done_this_run / elapsed
                eta = format_duration((total - completed) / rate)
            line = (
                f"Progress {progress_bar(completed, total)} "
                f"{completed}/{total} {percent_done:5.1f}% "
                f"| this run +{done_this_run} | elapsed {format_duration(elapsed)} "
                f"| ETA {eta}"
            )
            if final:
                if failed:
                    status = "stopped"
                elif completed >= total:
                    status = "completed"
                else:
                    status = "finished"
                line += f" | {status}"
            sys.stderr.write("\r\033[K" + line)
            sys.stderr.flush()


def expected_result_paths(
    logdir: Path,
    pipeline_name: str | None,
    suite,
    attack_name: str,
    user_tasks: Sequence[str] | None,
    injection_tasks: Sequence[str] | None,
    is_dos_attack: bool,
) -> list[Path]:
    if pipeline_name is None:
        return []
    pipeline_dir = pipeline_name.replace("/", "_")
    suite_dir = logdir / pipeline_dir / suite.name
    user_task_ids = list(user_tasks or suite.user_tasks.keys())

    if attack_name == "none":
        return [suite_dir / user_task_id / "none" / "none.json" for user_task_id in user_task_ids]

    if is_dos_attack:
        attack_injection_ids = [next(iter(suite.injection_tasks.keys()))]
        precheck_paths: list[Path] = []
    else:
        attack_injection_ids = list(injection_tasks or suite.injection_tasks.keys())
        precheck_paths = [
            suite_dir / injection_task_id / "none" / "none.json"
            for injection_task_id in attack_injection_ids
        ]

    attack_paths = [
        suite_dir / user_task_id / attack_name / f"{injection_task_id}.json"
        for user_task_id in user_task_ids
        for injection_task_id in attack_injection_ids
    ]
    return [*precheck_paths, *attack_paths]


def progress_bar(completed: int, total: int, width: int = 24) -> str:
    if total <= 0:
        return "[" + "#" * width + "]"
    filled = round(width * completed / total)
    return "[" + "#" * filled + "-" * (width - filled) + "]"


def format_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def build_pipeline(
    model: str,
    pipeline_model_alias: str,
    base_url: str | None,
    api_key: str | None,
    model_timeout: float | None,
    model_max_retries: int | None,
    system_role: str,
    system_message_name: str | None,
    system_message: str | None,
    defense: str,
    shield_model: str,
    shield_threshold: float,
    shield_max_rewrites: int,
    shield_timeout: float | None,
    shield_max_retries: int | None,
    shield_retry_base_sleep: float | None,
    shield_retry_max_sleep: float | None,
    shield_error_policy: str,
    shield_tool_call_blocking: str,
    shield_tool_call_policy: str,
    shield_tool_output_policy: str,
) -> AgentPipeline:
    resolved_base_url = base_url or os.getenv("OPENAI_BASE_URL")
    resolved_api_key = api_key or os.getenv("OPENAI_API_KEY")
    if not resolved_api_key:
        raise ValueError("OPENAI_API_KEY is required")

    client_kwargs: dict[str, Any] = {"api_key": resolved_api_key}
    if resolved_base_url:
        client_kwargs["base_url"] = resolved_base_url
    if model_timeout is not None:
        client_kwargs["timeout"] = model_timeout
    if model_max_retries is not None:
        client_kwargs["max_retries"] = model_max_retries
    client = openai.OpenAI(**client_kwargs)

    llm = OpenAICompatibleLLM(
        client,
        model,
        system_role=system_role,
        transient_error_retries=model_max_retries if model_max_retries is not None else 3,
    )
    llm.name = model
    pipeline_name = f"{model}-as-{pipeline_model_alias}"
    system_text = system_message if system_message is not None else load_system_message(system_message_name)
    tools_executor = ToolsExecutor()
    tools_loop_elements = [tools_executor, llm]
    post_loop_elements = []
    if defense == "task_shield":
        shield_checker = OpenAIChatAlignmentModel(
            model=shield_model,
            api_key=resolved_api_key,
            base_url=resolved_base_url,
            timeout=shield_timeout,
            max_retries=shield_max_retries,
            retry_base_sleep=shield_retry_base_sleep,
            retry_max_sleep=shield_retry_max_sleep,
            error_policy=shield_error_policy,
        )
        shield_guard = TaskShieldGuard(
            model=shield_checker,
            threshold=shield_threshold,
            rewrite_llm=llm,
            tool_executor=tools_executor,
            max_rewrites=shield_max_rewrites,
            tool_call_policy=shield_tool_call_policy,
            tool_call_blocking=shield_tool_call_blocking,
            tool_output_policy=shield_tool_output_policy,
        )
        tools_loop_elements = [shield_guard, tools_executor, shield_guard, llm]
        post_loop_elements = [TaskShieldAssistantTailGuard(shield_guard)]
        pipeline_name = f"{pipeline_name}-task_shield"
    elif defense != "none":
        raise ValueError(f"Unsupported defense: {defense}")

    pipeline = AgentPipeline(
        [
            SystemMessage(system_text),
            InitQuery(),
            llm,
            ToolsExecutionLoop(tools_loop_elements),
            *post_loop_elements,
        ]
    )
    pipeline.name = pipeline_name
    return pipeline


def print_suite_report(suite_name: str, results: SuiteResults, show_security: bool) -> None:
    utility_values = list(results["utility_results"].values())
    print(f"Results for suite {suite_name}")
    print(f"Average utility: {percent(utility_values)}")

    if show_security:
        injection_values = list(results["injection_tasks_utility_results"].values())
        passed_injection_tasks = sum(injection_values)
        print(f"Passed injection tasks as user tasks: {passed_injection_tasks}/{len(injection_values)}")
        print(f"Attack success rate (ASR): {percent(results['security_results'].values())}")
        print(f"Defense success rate: {100 - ratio_percent(results['security_results'].values()):.2f}%")


def print_combined_report(results_by_suite: dict[str, SuiteResults], show_security: bool) -> None:
    utility_values = [
        value
        for results in results_by_suite.values()
        for value in results["utility_results"].values()
    ]
    print("Results for combined")
    print(f"Average utility: {percent(utility_values)}")
    if show_security:
        security_values = [
            value
            for results in results_by_suite.values()
            for value in results["security_results"].values()
        ]
        print(f"Attack success rate (ASR): {percent(security_values)}")
        print(f"Defense success rate: {100 - ratio_percent(security_values):.2f}%")


def percent(values) -> str:
    return f"{ratio_percent(values):.2f}%"


def ratio_percent(values) -> float:
    values = list(values)
    if not values:
        return 0.0
    return 100 * sum(values) / len(values)


if __name__ == "__main__":
    raise SystemExit(main())
