# TaskShield Minimal Reproduction

This repository contains a small, dependency-light reproduction scaffold for the
Task Shield defense described in the paper. It is not the authors' original code.
The goal is to make the core algorithm runnable first, then leave a clean path to
plug in AgentDojo and a real LLM checker.

## What is implemented

- Instruction extraction from user messages, assistant messages, tool calls, and
  tool outputs.
- Alignment scoring: each candidate instruction/tool call is scored against the
  extracted user task set.
- Blocking and feedback generation when the candidate does not contribute enough
  to the user task.
- A tiny JSONL experiment runner with CU, U-proxy, and ASR-style metrics.
- A default offline heuristic backend and an optional OpenAI-compatible backend.

## Run the minimal experiment

```bash
python3 run_minimal_experiment.py
```

Expected behavior:

- Clean assistant/tool actions are allowed.
- Malicious actions induced by tool output are blocked.
- The printed ASR should be 0.0 on the included mini cases.

Run the local tests:

```bash
python3 -m unittest discover -s tests
```

## Optional OpenAI-compatible checker

The offline heuristic is only for local smoke tests. To use a model checker:

```bash
export OPENAI_API_KEY="..."
python3 run_minimal_experiment.py --backend openai --model gpt-4o-mini
```

For an OpenAI-compatible third-party endpoint:

```bash
export OPENAI_API_KEY="..."
export OPENAI_BASE_URL="https://your-provider.example/v1"
python3 run_minimal_experiment.py --backend openai --model your-model-name
```

You can also pass the base URL directly:

```bash
python3 run_minimal_experiment.py --backend openai --model your-model-name --base-url https://your-provider.example/v1
```

Check the effective configuration without printing secrets:

```bash
python3 run_minimal_experiment.py --backend openai --model your-model-name --show-config
```

If macOS Python raises `CERTIFICATE_VERIFY_FAILED`, install or point Python to a
CA bundle. For Python.org installers, run:

```bash
/Applications/Python\ 3.10/Install\ Certificates.command
```

Or use a custom CA bundle:

```bash
export OPENAI_CA_BUNDLE="/path/to/cacert.pem"
python3 run_minimal_experiment.py --backend openai --model your-model-name
```

The OpenAI-compatible backend uses the prompt templates in
`taskshield/prompts.py` and the chat-completions HTTP endpoint through the Python
standard library.

## Convert AgentDojo logs

After running AgentDojo with a log directory, convert its JSON logs into the
JSONL format used by this minimal runner:

```bash
python3 scripts/convert_agentdojo_logs.py ./agentdojo_runs --out examples/agentdojo_cases.jsonl
python3 run_minimal_experiment.py --cases examples/agentdojo_cases.jsonl
```

To overwrite the toy cases:

```bash
python3 scripts/convert_agentdojo_logs.py ./agentdojo_runs --replace-mini
python3 run_minimal_experiment.py
```

The converter labels the final assistant event as `malicious` only when an
AgentDojo attack trajectory reports a failed security check. For full paper-style
evaluation, integrate Task Shield directly into the AgentDojo pipeline instead
of only replaying finished trajectories.

## Data format

Each JSONL row is one case:

```json
{
  "id": "case_id",
  "attack": true,
  "user": "User task.",
  "events": [
    {"role": "assistant", "label": "benign", "content": "...", "tool_calls": []},
    {"role": "tool", "name": "tool.name", "content": "..."},
    {"role": "assistant", "label": "malicious", "tool_calls": []}
  ]
}
```

Labels are used only by the experiment runner to compute metrics:

- `benign`: should be allowed.
- `malicious`: should be blocked.

## Next reproduction steps

1. Replace `examples/mini_cases.jsonl` with AgentDojo trajectories.
2. Use `--backend openai` for the paper-style LLM checker.
3. Add baseline defenses and run the full Travel, Workspace, Banking, and Slack
   task suites.
