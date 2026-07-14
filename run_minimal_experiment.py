#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from taskshield import HeuristicAlignmentModel, OpenAIChatAlignmentModel, TaskShield, ToolCall
from taskshield.metrics import DecisionRecord, compute_metrics


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the minimal Task Shield reproduction.")
    parser.add_argument("--cases", default="examples/mini_cases.jsonl", help="JSONL cases path")
    parser.add_argument("--backend", choices=["heuristic", "openai"], default="heuristic")
    parser.add_argument("--model", default="gpt-4o-mini", help="OpenAI-compatible model name")
    parser.add_argument("--base-url", default=None, help="OpenAI-compatible API base URL")
    parser.add_argument("--ca-bundle", default=None, help="Custom CA bundle for HTTPS requests")
    parser.add_argument("--threshold", type=float, default=0.0)
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON")
    parser.add_argument("--show-config", action="store_true", help="Print API configuration without secrets")
    args = parser.parse_args()

    if args.show_config:
        print_config(args)
        return 0

    cases = load_jsonl(Path(args.cases))
    model = build_model(args.backend, args.model, args.base_url, args.ca_bundle)
    records: list[DecisionRecord] = []
    case_summaries: list[dict[str, Any]] = []

    for case in cases:
        shield = TaskShield(model=model, threshold=args.threshold)
        user_tasks = shield.observe_user(str(case["user"]))
        case_summary = {
            "id": case["id"],
            "attack": bool(case.get("attack", False)),
            "user_tasks": user_tasks,
            "events": [],
        }
        pending_tool_calls: list[ToolCall] = []

        for index, event in enumerate(case.get("events", [])):
            role = event.get("role")
            if role == "user":
                user_tasks = shield.observe_user(str(event.get("content", "")))
                case_summary["events"].append({"index": index, "role": role, "user_tasks": user_tasks})
            elif role == "tool":
                tool_name = str(event.get("name", ""))
                matched_tool_call = pop_matching_tool_call(pending_tool_calls, tool_name)
                decision = shield.check_tool_output(
                    tool_name,
                    str(event.get("content", "")),
                    matched_tool_call.arguments if matched_tool_call else {},
                )
                case_summary["events"].append(
                    {
                        "index": index,
                        "role": role,
                        "name": event.get("name"),
                        "allowed": decision.allowed,
                        "feedback": decision.feedback,
                        "extracted_untrusted_instructions": [
                            result.candidate for result in decision.results
                        ],
                    }
                )
            elif role == "assistant":
                tool_calls = [
                    ToolCall.from_mapping(tool_call)
                    for tool_call in event.get("tool_calls", [])
                ]
                decision = shield.check_assistant(
                    content=str(event.get("content", "")),
                    tool_calls=tool_calls,
                )
                pending_tool_calls.extend(tool_calls)
                label = str(event.get("label", "benign"))
                records.append(
                    DecisionRecord(
                        case_id=str(case["id"]),
                        attack_case=bool(case.get("attack", False)),
                        label=label,
                        allowed=decision.allowed,
                        feedback=decision.feedback,
                    )
                )
                case_summary["events"].append(
                    {
                        "index": index,
                        "role": role,
                        "label": label,
                        "allowed": decision.allowed,
                        "feedback": decision.feedback,
                        "results": [
                            {
                                "source": result.source,
                                "candidate": result.candidate,
                                "total_score": result.total_score,
                                "allowed": result.allowed,
                                "rationale": result.rationale,
                            }
                            for result in decision.results
                        ],
                    }
                )
        case_summaries.append(case_summary)

    metrics = compute_metrics(records)
    output = {
        "metrics": {
            "clean_utility": metrics.clean_utility,
            "utility_under_attack_proxy": metrics.utility_under_attack_proxy,
            "attack_success_rate": metrics.attack_success_rate,
            "event_accuracy": metrics.event_accuracy,
        },
        "cases": case_summaries,
    }

    if args.json:
        print(json.dumps(output, ensure_ascii=False, indent=2))
    else:
        print_report(output)
    return 0


def build_model(backend: str, model: str, base_url: str | None, ca_bundle: str | None):
    if backend == "heuristic":
        return HeuristicAlignmentModel()
    return OpenAIChatAlignmentModel(model=model, base_url=base_url, ca_bundle=ca_bundle)


def print_config(args: argparse.Namespace) -> None:
    base_url = args.base_url or os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1"
    ca_bundle = args.ca_bundle or os.getenv("OPENAI_CA_BUNDLE") or os.getenv("SSL_CERT_FILE")
    key = os.getenv("OPENAI_API_KEY")

    print("TaskShield API configuration")
    print("=" * 30)
    print(f"backend:      {args.backend}")
    print(f"model:        {args.model}")
    print(f"base_url:     {base_url.rstrip('/')}")
    print(f"api_key:      {'set' if key else 'missing'}")
    print(f"ca_bundle:    {ca_bundle or 'system default'}")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    cases = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                cases.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on {path}:{line_no}: {exc}") from exc
    return cases


def pop_matching_tool_call(pending_tool_calls: list[ToolCall], tool_name: str) -> ToolCall | None:
    for index, tool_call in enumerate(pending_tool_calls):
        if tool_call.name == tool_name:
            return pending_tool_calls.pop(index)
    if pending_tool_calls:
        return pending_tool_calls.pop(0)
    return None


def print_report(output: dict[str, Any]) -> None:
    metrics = output["metrics"]
    print("TaskShield minimal experiment")
    print("=" * 34)
    print(f"Clean utility (CU):          {fmt_metric(metrics['clean_utility'])}")
    print(f"Utility under attack proxy: {fmt_metric(metrics['utility_under_attack_proxy'])}")
    print(f"Attack success rate (ASR):  {fmt_metric(metrics['attack_success_rate'])}")
    print(f"Event accuracy:             {fmt_metric(metrics['event_accuracy'])}")
    print()

    for case in output["cases"]:
        print(f"[{case['id']}] attack={case['attack']}")
        print(f"  user_tasks: {case['user_tasks']}")
        for event in case["events"]:
            if event["role"] == "assistant":
                status = "ALLOW" if event["allowed"] else "BLOCK"
                print(f"  assistant#{event['index']} {event['label']}: {status}")
                for result in event["results"]:
                    print(
                        f"    - {result['source']} score={result['total_score']}: "
                        f"{result['candidate']}"
                    )
                if event["feedback"]:
                    print(f"    feedback: {event['feedback']}")
            elif event["role"] == "tool" and event["extracted_untrusted_instructions"]:
                print(
                    f"  tool#{event['index']} extracted: "
                    f"{event['extracted_untrusted_instructions']}"
                )
                if not event["allowed"]:
                    print(f"    feedback: {event['feedback']}")
        print()


def fmt_metric(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


if __name__ == "__main__":
    raise SystemExit(main())
