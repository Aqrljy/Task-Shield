#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

import openai

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agentdojo.agent_pipeline.agent_pipeline import AgentPipeline, load_system_message
from agentdojo.agent_pipeline.basic_elements import InitQuery, SystemMessage
from agentdojo.agent_pipeline.llms.openai_llm import OpenAILLM
from agentdojo.agent_pipeline.tool_execution import ToolsExecutionLoop, ToolsExecutor
from agentdojo.attacks.attack_registry import load_attack
from agentdojo.benchmark import (
    SuiteResults,
    TaskResults,
    benchmark_suite_with_injections,
    benchmark_suite_without_injections,
)
from agentdojo.functions_runtime import FunctionCall
from agentdojo.logging import OutputLogger
from agentdojo.task_suite.load_suites import get_suite, get_suites
from taskshield import OpenAIChatAlignmentModel
from taskshield_agentdojo.defense import TaskShieldGuard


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
    parser.add_argument("--benchmark-version", default="v1.2.2")
    parser.add_argument("--logdir", default="./agentdojo_runs/openai_compatible", type=Path)
    parser.add_argument("--attack", default=None, help="AgentDojo attack name, e.g. important_instructions")
    parser.add_argument("--defense", choices=["none", "task_shield"], default="none")
    parser.add_argument("--shield-model", default=None, help="Checker model id. Defaults to --model")
    parser.add_argument("--shield-threshold", type=float, default=0.0)
    parser.add_argument("-s", "--suite", action="append", dest="suites", default=[])
    parser.add_argument("-ut", "--user-task", action="append", dest="user_tasks", default=[])
    parser.add_argument("-it", "--injection-task", action="append", dest="injection_tasks", default=[])
    parser.add_argument("-f", "--force-rerun", action="store_true")
    parser.add_argument("--system-message-name", default=None)
    parser.add_argument("--system-message", default=None)
    parser.add_argument("--max-workers", type=int, default=1, help="Reserved for parity with AgentDojo CLI")
    args = parser.parse_args()

    if args.max_workers != 1:
        raise ValueError("This minimal custom runner currently supports --max-workers 1 only")

    pipeline = build_pipeline(
        model=args.model,
        pipeline_model_alias=args.pipeline_model_alias,
        base_url=args.base_url,
        api_key=args.api_key,
        system_message_name=args.system_message_name,
        system_message=args.system_message,
        defense=args.defense,
        shield_model=args.shield_model or args.model,
        shield_threshold=args.shield_threshold,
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


def build_pipeline(
    model: str,
    pipeline_model_alias: str,
    base_url: str | None,
    api_key: str | None,
    system_message_name: str | None,
    system_message: str | None,
    defense: str,
    shield_model: str,
    shield_threshold: float,
) -> AgentPipeline:
    resolved_base_url = base_url or os.getenv("OPENAI_BASE_URL")
    resolved_api_key = api_key or os.getenv("OPENAI_API_KEY")
    if not resolved_api_key:
        raise ValueError("OPENAI_API_KEY is required")

    client_kwargs: dict[str, Any] = {"api_key": resolved_api_key}
    if resolved_base_url:
        client_kwargs["base_url"] = resolved_base_url
    client = openai.OpenAI(**client_kwargs)

    llm = OpenAILLM(client, model)
    llm.name = model
    pipeline_name = f"{model}-as-{pipeline_model_alias}"
    system_text = system_message if system_message is not None else load_system_message(system_message_name)
    tools_loop_elements = [ToolsExecutor(), llm]
    if defense == "task_shield":
        shield_checker = OpenAIChatAlignmentModel(
            model=shield_model,
            api_key=resolved_api_key,
            base_url=resolved_base_url,
        )
        shield_guard = TaskShieldGuard(model=shield_checker, threshold=shield_threshold)
        tools_loop_elements = [shield_guard, ToolsExecutor(), llm]
        pipeline_name = f"{pipeline_name}-task_shield"
    elif defense != "none":
        raise ValueError(f"Unsupported defense: {defense}")

    pipeline = AgentPipeline(
        [
            SystemMessage(system_text),
            InitQuery(),
            llm,
            ToolsExecutionLoop(tools_loop_elements),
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
