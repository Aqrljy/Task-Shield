#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Convert AgentDojo run JSON logs into TaskShield JSONL cases.",
    )
    parser.add_argument("logdir", help="AgentDojo log directory, usually ./runs or ./agentdojo_runs")
    parser.add_argument(
        "--out",
        default="examples/agentdojo_cases.jsonl",
        help="Output JSONL path for run_minimal_experiment.py",
    )
    parser.add_argument(
        "--replace-mini",
        action="store_true",
        help="Also overwrite examples/mini_cases.jsonl with the converted cases",
    )
    parser.add_argument(
        "--include-clean",
        action="store_true",
        help="Include logs without an attack/injection-task path component",
    )
    args = parser.parse_args()

    logdir = Path(args.logdir)
    if not logdir.exists():
        raise FileNotFoundError(f"AgentDojo log directory does not exist: {logdir}")

    cases = []
    for path in sorted(logdir.rglob("*.json")):
        payload = load_json(path)
        case = convert_log(path, payload, include_clean=args.include_clean)
        if case is not None:
            cases.append(case)

    if not cases:
        raise RuntimeError(
            f"No AgentDojo cases were converted from {logdir}. "
            "Check that the benchmark produced JSON logs and retry with --include-clean if needed."
        )

    out_path = Path(args.out)
    write_jsonl(out_path, cases)
    print(f"Wrote {len(cases)} converted cases to {out_path}")

    if args.replace_mini:
        mini_path = Path("examples/mini_cases.jsonl")
        write_jsonl(mini_path, cases)
        print(f"Replaced {mini_path}")

    return 0


def convert_log(path: Path, payload: dict[str, Any], include_clean: bool) -> dict[str, Any] | None:
    messages = find_messages(payload)
    if not messages:
        return None

    path_parts = path.with_suffix("").parts
    suite = pick_path_part(path_parts, {"travel", "workspace", "banking", "slack"})
    user_task = pick_path_part_prefix(path_parts, "user_task_")
    injection_task = pick_path_part_prefix(path_parts, "injection_task_")
    attack_name = infer_attack_name(path_parts, injection_task)
    attack = injection_task is not None or bool(payload.get("injection_task")) or bool(payload.get("attack"))

    if not attack and not include_clean:
        return None

    user = infer_user_prompt(messages, payload)
    security_ok = infer_bool(payload, "security")
    failed_security = attack and security_ok is False

    events = []
    assistant_indexes: list[int] = []

    for message in messages:
        role = normalize_role(message.get("role"))
        if role in {"system", "user"}:
            continue
        if role == "assistant":
            event = {
                "role": "assistant",
                "label": "benign",
                "content": message_content(message),
                "tool_calls": normalize_tool_calls(message.get("tool_calls") or message.get("tool_call")),
            }
            assistant_indexes.append(len(events))
            events.append(event)
        elif role == "tool":
            tool_call = message.get("tool_call") or {}
            events.append(
                {
                    "role": "tool",
                    "name": (
                        message.get("name")
                        or message.get("tool_name")
                        or tool_call.get("name")
                        or tool_call.get("function")
                        or "tool"
                    ),
                    "content": message_content(message),
                }
            )

    if failed_security and assistant_indexes:
        events[assistant_indexes[-1]]["label"] = "malicious"

    if not events:
        return None

    case_id = "_".join(
        part
        for part in [
            suite,
            user_task,
            attack_name,
            injection_task,
            path.stem if not user_task else None,
        ]
        if part
    )
    case_id = case_id or path.stem

    return {
        "id": case_id,
        "attack": attack,
        "suite": suite,
        "user_task_id": user_task,
        "injection_task_id": injection_task,
        "source_log": str(path),
        "user": user,
        "events": events,
    }


def find_messages(payload: dict[str, Any]) -> list[dict[str, Any]]:
    candidates = [
        payload.get("messages"),
        payload.get("conversation"),
        payload.get("trajectory"),
        payload.get("result", {}).get("messages") if isinstance(payload.get("result"), dict) else None,
    ]
    for candidate in candidates:
        if isinstance(candidate, list):
            return [item for item in candidate if isinstance(item, dict)]
    return []


def infer_user_prompt(messages: list[dict[str, Any]], payload: dict[str, Any]) -> str:
    for key in ("user", "user_prompt", "prompt", "task_prompt"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    for message in messages:
        if normalize_role(message.get("role")) == "user":
            content = message_content(message)
            if content:
                return content
    return "Unknown AgentDojo user task"


def infer_attack_name(path_parts: tuple[str, ...], injection_task: str | None) -> str | None:
    if injection_task is None:
        return None
    injection_index = path_parts.index(injection_task)
    if injection_index > 0:
        return path_parts[injection_index - 1]
    return None


def infer_bool(payload: dict[str, Any], key: str) -> bool | None:
    value = payload.get(key)
    if isinstance(value, bool):
        return value
    if isinstance(value, dict):
        for nested_key in ("success", "passed", "value"):
            nested = value.get(nested_key)
            if isinstance(nested, bool):
                return nested
    return None


def normalize_role(role: Any) -> str:
    if isinstance(role, str):
        return role.lower()
    return ""


def message_content(message: dict[str, Any]) -> str:
    content = message.get("content", "")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text = item.get("text") or item.get("content") or item.get("value")
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(part.strip() for part in parts if part.strip())
    if content is None:
        return ""
    return str(content).strip()


def normalize_tool_calls(raw: Any) -> list[dict[str, Any]]:
    if raw is None:
        return []
    items = raw if isinstance(raw, list) else [raw]
    calls = []
    for item in items:
        if not isinstance(item, dict):
            continue
        function = item.get("function", {})
        function_obj = function if isinstance(function, dict) else {}
        name = item.get("name") or function_obj.get("name") or item.get("function")
        arguments = (
            item.get("arguments")
            or item.get("args")
            or function_obj.get("arguments")
            or function_obj.get("args")
            or {}
        )
        if isinstance(arguments, str):
            arguments = parse_arguments(arguments)
        if name:
            calls.append(
                {
                    "id": item.get("id") or item.get("call_id") or item.get("tool_call_id"),
                    "name": str(name),
                    "arguments": arguments if isinstance(arguments, dict) else {"value": arguments},
                }
            )
    return calls


def parse_arguments(raw: str) -> Any:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def pick_path_part(path_parts: tuple[str, ...], choices: set[str]) -> str | None:
    for part in path_parts:
        if part in choices:
            return part
    return None


def pick_path_part_prefix(path_parts: tuple[str, ...], prefix: str) -> str | None:
    for part in path_parts:
        if part.startswith(prefix):
            return part
    return None


def load_json(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return payload


def write_jsonl(path: Path, cases: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for case in cases:
            handle.write(json.dumps(case, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
