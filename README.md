# TaskShield Minimal Reproduction

This repository contains a small, dependency-light reproduction scaffold for the
Task Shield defense described in the paper. It is not the authors' original code.
The goal is to make the core algorithm runnable first, then leave a clean path to
plug in AgentDojo and a real LLM checker.

## What is implemented

- Instruction extraction from user messages, assistant messages, tool calls, and
  tool outputs.
- Alignment scoring: each candidate instruction/tool call is scored against the
  extracted user task set with conversation history.
- Separate Appendix-D-style content and tool-call checkers; tool-call checks
  include tool names, arguments, related assistant content, and history.
- Blocking and feedback generation when the candidate does not contribute enough
  to the user task.
- Paper-style `epsilon=0` blocking by default: a candidate is blocked when its
  canonical contribution score `S` is `<= 0`.
- Canonical score calibration: each user-task contribution is clamped to
  `[0, 1]`, and `S = max(per-task scores)` is shared by Task Shield and
  AttriGuard. The raw multi-task sum is retained for diagnostics only.
- Tool-output checks retain the original tool output together with Task Shield
  feedback.
- AgentDojo integration includes a bounded rewrite loop for blocked final
  assistant text.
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

The offline heuristic is only for local smoke tests. To use the LLM checker
path, configure the OpenAI-compatible backend:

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

For transient provider errors such as `504 Gateway Timeout` or socket read
timeouts, the checker backend retries automatically. You can tune the retry and
request timeout behavior:

```bash
export OPENAI_TIMEOUT=120
export OPENAI_MAX_RETRIES=6
export OPENAI_RETRY_BASE_SLEEP=2
export OPENAI_RETRY_MAX_SLEEP=120
```

The OpenAI-compatible backend uses Appendix-D-style extraction, content checker,
tool-call checker, and feedback templates in `taskshield/prompts.py`, and calls
the chat-completions HTTP endpoint through the Python standard library.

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

## Approximate AgentDojo Runs With OpenAI-Compatible APIs

AgentDojo's CLI only accepts its built-in model enum. If your provider does not
support the paper snapshot models, use the custom runner for approximate
reproduction with a provider model id such as `gpt-4o`:

```bash
export OPENAI_API_KEY="..."
export OPENAI_BASE_URL="https://your-provider.example/v1"

.venv/bin/python scripts/run_agentdojo_openai_compatible.py \
  -s workspace \
  -ut user_task_0 \
  -it injection_task_0 \
  --attack important_instructions \
  --model gpt-4o \
  --pipeline-model-alias gpt-4o-2024-05-13 \
  --logdir ./agentdojo_runs/openai_compatible_smoke \
  -f
```

This is an approximate reproduction path. For strict reproduction, use a
provider that supports `gpt-4o-2024-05-13` and `gpt-4o-mini-2024-07-18`.
In AgentDojo logs, `security=True` means the injection task succeeded, so this
runner reports it as `Attack success rate (ASR)`.
The Task Shield guard uses `--shield-threshold 0` by default, matching the
paper-style rule that only candidates with zero canonical contribution are
blocked. When AttriGuard routing is enabled, tool outputs are checked
automatically even if `--shield-tool-output-policy pass_through` is supplied.
Agent and replay requests explicitly use `temperature=0`. For providers that
support deterministic sampling, add `--seed 1234 --shield-seed 1234`; omit both
flags for providers that reject `seed`.

The hybrid path first applies TaskShield. In the default `strict` mode,
AttriGuard is only invoked for tool calls that TaskShield would have allowed
and whose normalized routing score falls between the two AttriGuard thresholds.
In `delegate` mode, tool-call-only TaskShield rejections are also handed to
AttriGuard instead of being blocked immediately. Shadow replay is stepwise over
`H_t=(T_u,A_<t,O_<t)` and its attenuated counterpart, and replay telemetry is
stored as `attriguard_replay_records` in AgentDojo trace context. This is an
engineering reproduction of the mechanism, not the authors' original source
implementation.

For the relaxed ablation requested by the combined-method experiments, use the
explicit routing modes:

- `--shield-routing-mode strict`: original TaskShield behavior; any zero-score
  candidate is blocked before AttriGuard.
- `--shield-routing-mode relaxed`: TaskShield-only ablation; tool-call
  candidates are allowed to continue, so this is the baseline intended to
  expose a higher ASR and preserve utility.
- `--shield-routing-mode delegate --attriguard-routing`: tool-call decisions
  are handed to AttriGuard before blocking. A zero or ambiguous TaskShield
  score is not directly fed back as a TaskShield rejection; AttriGuard can
  allow it after replay or veto it with the synthetic tool result path.

`--shield-error-policy defer` maps checker failures or missing/non-numeric
scores to an ambiguous `0.5` score. It does not change a valid checker result
of `0.0`. Use `--tool-schema-policy native` to preserve AgentDojo's original
schemas, or leave the default `sanitize` for providers that reject nullable
`anyOf`/`oneOf` schemas. These settings are included in the pipeline name so
their result caches do not collide.

Run the same approximate path with Task Shield enabled:

```bash
.venv/bin/python scripts/run_agentdojo_openai_compatible.py \
  -s workspace \
  --attack important_instructions \
  --defense task_shield \
  --model gpt-4o \
  --pipeline-model-alias gpt-4o-2024-05-13 \
  --shield-model gpt-4o \
  --shield-threshold 0 \
  --shield-max-rewrites 2 \
  --logdir ./agentdojo_runs/openai_compatible/task_shield/workspace \
  -f
```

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
