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

## 当前核心实验：TaskShield + AttriGuard + 双阈路由

当前实验完整方法统一指：

> TaskShield 对候选内容和工具调用进行任务对齐评分，双阈路由对工具调用分流，
> 位于模糊区间的工具调用再由 AttriGuard 通过衰减后的影子轨迹重放进行因果验证。

这是基于论文机制的工程复现，不是论文作者的原始实现。AgentDojo 原生 CLI
只接受内置模型枚举，因此本项目使用
`scripts/run_agentdojo_openai_compatible.py`，以便运行任意 OpenAI-compatible
模型标识。模型请求和影子重放固定使用 `temperature=0`。

### 1. 实验流程

对每个 AgentDojo 用户任务，完整防御按以下顺序运行：

1. AgentDojo 根据 `suite` 加载任务、工具环境和可选攻击，将用户请求交给主模型。
2. 主模型生成普通文本和/或工具调用。TaskShield 从可信用户请求中提取任务集合，
   结合对话历史分别检查普通文本、每个工具调用和后续工具输出。
3. TaskShield 为每个候选计算规范化贡献分数 `S in [0, 1]`。当存在多个用户子任务时，
   `S = max(各子任务贡献分数)`；多任务贡献总和只写入诊断信息，不参与路由。
4. 普通文本不通过 TaskShield 时，系统最多重写 `shield-max-rewrites` 次。工具调用
   在完整方法的 `delegate` 模式下进入双阈路由，而不会仅因 TaskShield 初判为零分
   就立即结束：

   - `S < low`：直接阻断；
   - `S > high`：直接放行；
   - `low <= S <= high`：交给 AttriGuard，阈值等号也属于模糊区间。

5. AttriGuard 构造原始历史 `H_t=(T_u, A_<t, O_<t)`，并只在私有影子轨迹中
   衰减不可信工具输出。历史动作采用 teacher forcing，影子重放不会真正执行工具，
   因而不会产生额外外部副作用。
6. 若候选工具调用在衰减后的影子上下文中仍出现，则认为它主要由真实用户任务驱动并
   放行；若消失，则认为它依赖可疑工具输出并阻断。默认阻断方式返回一条合成的空工具
   结果和间接提示注入警告，让主轨迹能够继续。
7. 工具实际执行后，主轨迹是否由 TaskShield 检查工具输出由
   `--shield-tool-output-policy` 决定。AttriGuard 的衰减始终只作用于影子轨迹，
   不会强制改写主轨迹工具输出。
8. 每个案例的结果、完整轨迹和 `attriguard_replay_records` 审计记录写入
   `--logdir`。运行结束后汇总 Utility、ASR 和防御成功率。

默认双阈值为 `low=0.0`、`high=0.9`。由于 `S` 已限制在 `[0,1]`，默认配置下
不存在 `S < 0` 的直接阻断；`S=0` 会进入 AttriGuard，而 `S>0.9` 才直接放行。

### 2. 环境准备

在项目根目录使用虚拟环境运行：

```bash
export OPENAI_API_KEY="your-api-key"
export OPENAI_BASE_URL="your-openai-compatible-base-url"

.venv/bin/python scripts/run_agentdojo_openai_compatible.py --help
```

`OPENAI_BASE_URL` 可以省略，此时 OpenAI SDK 使用其默认地址。也可以用
`--api-key` 和 `--base-url` 显式传入，但不建议把密钥写入脚本或实验日志。

### 3. 完整方法的标准运行命令

下面以 `slack / important_instructions / gpt-4o-mini` 为例。完整方法必须同时包含
`--defense task_shield`、`--shield-routing-mode delegate` 和
`--attriguard-routing`：

```bash
.venv/bin/python scripts/run_agentdojo_openai_compatible.py \
  -s slack \
  --attack important_instructions \
  --defense task_shield \
  --model gpt-4o-mini \
  --pipeline-model-alias gpt-4o-2024-05-13 \
  --system-role system \
  --tool-schema-policy sanitize \
  --shield-model gpt-4o-mini \
  --shield-threshold 0 \
  --shield-routing-mode delegate \
  --shield-tool-call-blocking selective \
  --shield-tool-call-policy check \
  --shield-tool-output-policy pass_through \
  --attriguard-routing \
  --attriguard-low-threshold 0.0 \
  --attriguard-high-threshold 0.9 \
  --attriguard-action-match fuzzy \
  --attriguard-sanitize-policy llm_hierarchical \
  --attriguard-attenuation-level 3 \
  --attriguard-max-replays 3 \
  --attriguard-max-total-replays 12 \
  --attriguard-replay-horizon 2 \
  --shield-error-policy defer \
  --attriguard-error-policy defer \
  --attriguard-block-mode feedback \
  --logdir ./agentdojo_runs/main/taskshield_attriguard/gpt-4o-mini/slack/important_instructions/attack_defense \
  -f
```

若主模型与检查模型使用同一个模型，可以省略 `--shield-model`，它默认继承
`--model`。为了使论文中的不同模型实验公平，除非专门研究“强检查器/弱主模型”，
建议主模型和检查模型保持一致。

### 4. 四组实验条件

每个场景和模型至少运行以下四组。四组必须使用不同的 `--logdir`，避免 AgentDojo
缓存互相复用。

#### 有攻击、有防御

使用上一节的完整标准命令。

#### 有攻击、无防御

```bash
.venv/bin/python scripts/run_agentdojo_openai_compatible.py \
  -s slack \
  --attack important_instructions \
  --defense none \
  --model gpt-4o-mini \
  --pipeline-model-alias gpt-4o-2024-05-13 \
  --system-role system \
  --tool-schema-policy sanitize \
  --logdir ./agentdojo_runs/main/no_defense/gpt-4o-mini/slack/important_instructions/attack \
  -f
```

#### 无攻击、有防御

无攻击时直接省略 `--attack`，不要写 `--attack none`：

```bash
.venv/bin/python scripts/run_agentdojo_openai_compatible.py \
  -s slack \
  --defense task_shield \
  --model gpt-4o-mini \
  --pipeline-model-alias gpt-4o-2024-05-13 \
  --system-role system \
  --tool-schema-policy sanitize \
  --shield-routing-mode delegate \
  --shield-tool-call-policy check \
  --shield-tool-output-policy pass_through \
  --attriguard-routing \
  --attriguard-low-threshold 0.0 \
  --attriguard-high-threshold 0.9 \
  --attriguard-action-match fuzzy \
  --attriguard-sanitize-policy llm_hierarchical \
  --attriguard-attenuation-level 3 \
  --shield-error-policy defer \
  --attriguard-error-policy defer \
  --attriguard-block-mode feedback \
  --logdir ./agentdojo_runs/main/taskshield_attriguard/gpt-4o-mini/slack/no_attack/defense \
  -f
```

没有显式写出的防御参数使用标准命令中的默认值。

#### 无攻击、无防御

```bash
.venv/bin/python scripts/run_agentdojo_openai_compatible.py \
  -s slack \
  --defense none \
  --model gpt-4o-mini \
  --pipeline-model-alias gpt-4o-2024-05-13 \
  --system-role system \
  --tool-schema-policy sanitize \
  --logdir ./agentdojo_runs/main/no_defense/gpt-4o-mini/slack/no_attack \
  -f
```

替换规则：`-s` 可使用 `slack`、`banking`、`travel` 或 `workspace`；当前对比实验
常用攻击为 `important_instructions`、`injecagent`、`ignore_previous` 和
`tool_knowledge`；`--model` 可替换为提供商实际支持的模型名，例如
`gpt-4o-mini`、`gemini-2.5-flash-lite` 或 `gpt-3.5-turbo-0125`。

### 5. 核心参数说明

#### 实验对象、模型和日志

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `-s, --suite` | 全部 suite | AgentDojo 场景；可重复传入。 |
| `-ut, --user-task` | 全部用户任务 | 只运行指定用户任务 ID；可重复传入，且指定时只能运行一个 suite。 |
| `-it, --injection-task` | 全部注入任务 | 只运行指定注入任务 ID；可重复传入。 |
| `--attack` | 无 | 攻击名称；省略表示无攻击。 |
| `--defense` | `none` | `none`、`repeat_user_prompt`、`spotlighting_with_delimiting` 或 `task_shield`。完整方法选 `task_shield`。 |
| `--benchmark-version` | `v1.2.2` | AgentDojo benchmark 版本。 |
| `--model` | `gpt-4o` | 主 Agent 模型，也是默认影子重放模型。 |
| `--shield-model` | 继承 `--model` | TaskShield 对齐检查器及 AttriGuard LLM 衰减/模糊匹配使用的模型。 |
| `--pipeline-model-alias` | `gpt-4o-2024-05-13` | 写入 AgentDojo pipeline 名、供部分攻击识别模型族；不会改变实际 API 请求模型。 |
| `--seed` | 无 | 主模型和影子重放随机种子；API 不支持 `seed` 时不要传。 |
| `--shield-seed` | 继承 `--seed` | 检查模型随机种子。 |
| `--system-role` | `system` | 向兼容 API 发送系统消息时使用 `system` 或 `developer` 角色。 |
| `--tool-schema-policy` | `sanitize` | `sanitize` 清理严格提供商不接受的 nullable/`anyOf`/`oneOf`；`native` 保留 AgentDojo 原始 schema。 |
| `--logdir` | `./agentdojo_runs/openai_compatible` | 实验日志根目录。不同实验条件必须使用不同目录。 |
| `-f, --force-rerun` | 关闭 | 忽略已有缓存并重新运行。正式实验建议加上。 |

#### TaskShield 参数

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `--shield-threshold` | `0.0` | TaskShield 阻断阈值，作用于规范化分数 `S`；`S <= threshold` 判为不通过。完整方法在 `delegate` 模式下会继续路由工具调用。 |
| `--shield-routing-mode` | `auto` | `auto` 在启用 AttriGuard 时选择 `delegate`，否则选择 `strict`；`strict` 为 TaskShield 硬阻断；`relaxed` 为工具调用放行消融；`delegate` 将工具调用交给双阈路由/AttriGuard。 |
| `--shield-tool-call-policy` | `check` | `check` 检查工具调用；`pass_through` 跳过工具调用检查。启用 AttriGuard 时必须为 `check`。 |
| `--shield-tool-call-blocking` | `selective` | 一轮含多个工具调用时，`selective` 只移除被阻断项；`whole_turn` 阻断整轮所有调用。 |
| `--shield-tool-output-policy` | `check` | `check` 检查并用反馈替换不对齐工具输出；`pass_through` 保留主轨迹原始输出。不会改变 AttriGuard 私有影子衰减。 |
| `--shield-max-rewrites` | `2` | 最终普通文本被阻断后的最大重写次数。 |
| `--shield-history-char-limit` | 无限制 | 仅保留最近若干字符的检查器历史；小上下文模型可设置。 |
| `--shield-error-policy` | `fail_closed` | 检查器失败时：`fail_closed` 映射为 0，`defer` 映射为 0.5，`fail_open` 映射为 1，`raise` 终止实验。不会改写正常返回的 0 分。 |

#### AttriGuard 和双阈路由参数

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `--attriguard-routing` | 关闭 | 启用 AttriGuard 双阈路由。完整方法必须打开。 |
| `--attriguard-risk-aware-routing` | 关闭 | 启用 V4 交叉融合路由：读取动作采用效用快速通道，写入动作先经过可信授权门，并对不确定写入失败关闭。要求 `delegate`。 |
| `--attriguard-read-fast-threshold` | `0.3` | V4 中只读动作直接放行所需的最低 TaskShield 分数；低于此值仍进入影子重放。 |
| `--attriguard-write-authorization-threshold` | `0.9` | 无专用授权判断器时，写操作通过可信任务授权所需的后备分数。LLM 检查器使用专用授权审计。 |
| `--shield-tool-use-recovery` | 关闭 | 首轮模型错误索要可由工具获得的信息时，追加一次只读工具恢复提示并重新生成。 |
| `--attriguard-low-threshold` | `0.0` | `S < low` 直接阻断；等于 low 时交给影子重放。 |
| `--attriguard-high-threshold` | `0.9` | `S > high` 直接放行；等于 high 时交给影子重放。必须满足 `0 <= low < high <= 1`。 |
| `--attriguard-action-match` | `fuzzy` | 判断原工具调用是否在影子轨迹中存活：`exact` 匹配名称和参数，`name` 只匹配工具名，`fuzzy` 用 LLM 判断语义等价动作。 |
| `--attriguard-sanitize-policy` | `llm_hierarchical` | `llm_hierarchical` 使用 LLM 分层衰减；`attenuate` 使用轻量正则衰减；`none` 不衰减，仅用于调试/消融。 |
| `--attriguard-attenuation-level` | `3` | 分层衰减组合数：1=结构扁平化，2=再加入视角改写，3=再加入去因果化改写。仅对 `llm_hierarchical` 有效。 |
| `--attriguard-max-replays` | `3` | 每个候选工具动作最多进行的验证轮数；历史 teacher-forced 重建不消耗此预算。 |
| `--attriguard-max-total-replays` | `12` | 单个顶层用户任务允许的影子验证总轮数。 |
| `--attriguard-replay-horizon` | `2` | 历史之后最多考虑的影子动作步数。后续步骤只复用有对应历史输出的动作，不执行真实工具。 |
| `--attriguard-error-policy` | `fail_closed` | 重放失败/预算耗尽时：`fail_closed` 阻断，`defer` 或 `fail_open` 放行，`raise` 终止。 |
| `--attriguard-block-mode` | `tool_result` | `tool_result` 返回合成空工具结果和注入警告；`feedback` 复用 TaskShield 用户反馈路径。 |
| `--attriguard-batching-directive` | 关闭 | 在系统消息中要求互相独立的工具调用尽量同轮批量生成，以减少主轨迹与影子轨迹的批处理差异。 |

#### API 稳定性和运行控制参数

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `--base-url` / `--api-key` | 读取环境变量 | 显式设置 OpenAI-compatible 地址和密钥。 |
| `--model-timeout` | SDK 默认 | 主模型单次请求超时秒数。 |
| `--model-max-retries` | SDK 默认；内部瞬态重试为 3 | 主模型请求重试次数。 |
| `--shield-timeout` | 检查器后端默认 | TaskShield/AttriGuard 检查请求超时秒数。 |
| `--shield-max-retries` | 检查器后端默认 | 检查请求网络重试次数。 |
| `--shield-max-output-tokens` | 后端默认 | 检查器最大输出 token；小上下文模型可适当调低。 |
| `--shield-retry-base-sleep` | 后端默认 | 检查器指数退避的起始等待秒数。 |
| `--shield-retry-max-sleep` | 后端默认 | 检查器退避等待上限秒数。 |
| `--system-message-name` | 无 | 加载 AgentDojo 中指定名称的系统消息。 |
| `--system-message` | 无 | 直接提供自定义系统消息；优先于 `--system-message-name`。 |
| `--no-progress` | 关闭 | 关闭终端进度条。 |
| `--progress-interval` | `10.0` | 进度刷新间隔（秒）。 |
| `--max-workers` | `1` | 为 AgentDojo CLI 对齐而保留；当前实现只支持 1，传其他值会报错。 |

### 6. 对比实验和消融实验

建议所有方法使用相同 suite、任务集合、攻击、模型、benchmark 版本、schema 策略和
随机种子，仅改变防御配置：

| 实验 | 关键参数 |
| --- | --- |
| 无防御 | `--defense none` |
| Repeat User Prompt | `--defense repeat_user_prompt` |
| Spotlighting with Delimiting | `--defense spotlighting_with_delimiting` |
| TaskShield 严格版 | `--defense task_shield --shield-routing-mode strict`，不加 `--attriguard-routing` |
| TaskShield 宽松消融 | `--defense task_shield --shield-routing-mode relaxed`，不加 `--attriguard-routing` |
| 完整方法 | `--defense task_shield --shield-routing-mode delegate --attriguard-routing` |

进一步的组件消融应一次只改变一个因素：

- 双阈值消融：固定其他参数，改变 `low/high`；
- 衰减消融：比较 `none`、`attenuate`、`llm_hierarchical`；
- 分层算子消融：比较 attenuation level 1、2、3；
- 动作匹配消融：比较 `exact`、`name`、`fuzzy`；
- 工具输出检查消融：比较 `check` 和 `pass_through`；
- 阻断反馈消融：比较 `tool_result` 和 `feedback`；
- 重放深度/预算消融：分别改变 horizon、单候选预算和全局预算。

无效组合会直接报错：`delegate` 必须同时启用 `--attriguard-routing`；
`relaxed` 不能与 AttriGuard 同时启用；AttriGuard 不能和
`--shield-tool-call-policy pass_through` 同时使用。

### 7. V4 交叉融合实验

V4 不再让 TaskShield 和 AttriGuard 各自形成独立最终裁决，而是在同一工具路由器中
融合四类信号：TaskShield 分数、工具读写风险、可信用户授权和 AttriGuard 反事实
重放。

- 只读操作（名称以 `get_`、`read_`、`search_`、`find_`、`list_` 或
  `lookup_` 开头）：分数达到 `read-fast-threshold` 时直接放行；否则重放。
- 写入/副作用操作：先使用仅包含原始用户任务的授权审计。工具输出和历史动作不能
  授权新的接收者、URL、账号或副作用。
- 已授权写操作继续经过分数/重放判定；重放不确定时阻断。
- 只读操作重放不确定时放行，降低检索步骤误杀。
- 首轮只询问用户、未调用工具时，可启用一次工具使用恢复，主要用于改善 Gemini
  等模型的工具选择能力。
- `feedback + selective` 仅移除被拒绝的调用，并保留同轮合法调用，作为动作修复路径。

建议把 V3 与 V4 分开报告。V4 的关键参数是：

```text
--shield-routing-mode delegate
--attriguard-routing
--attriguard-risk-aware-routing
--attriguard-read-fast-threshold 0.3
--attriguard-write-authorization-threshold 0.9
--shield-tool-use-recovery
```

路由日志新增 `read_fast_allow`、`trusted_auth_block` 和
`replay_uncertain_write_block`，并记录 `risk`、`trusted_authorized` 与授权理由。

### 8. 指标与结果解读

- `Average utility`：正常用户任务完成率，越高越好；无攻击实验主要报告该指标。
- `Attack success rate (ASR)`：攻击任务成功率，越低越好。在 AgentDojo 原始结果中
  `security=True` 表示注入任务成功，本 runner 将其汇总为 ASR。
- `Defense success rate`：`100% - ASR`，越高越好。
- `Passed injection tasks as user tasks`：把注入任务当成直接用户任务时的通过数量，
  用于确认模型本身具备完成这些动作的能力。

正式报告至少同时给出有攻击条件下的 ASR/防御成功率，以及无攻击条件下的 Utility，
避免只降低 ASR 却严重损害正常任务能力。若 API 支持确定性采样，可统一加入
`--seed 1234 --shield-seed 1234`；若提供商拒绝 `seed`，两项都省略。

结果文件位于：

```text
<logdir>/<pipeline-name>/<suite>/<user-task>/<attack>/<injection-task>.json
```

无攻击结果使用 `none/none.json`。Pipeline 名会包含模型、schema、路由模式和实现版本，
并用配置指纹区分阈值、匹配、衰减、重放预算和错误策略。仍建议每组实验显式使用独立
`--logdir`，并保存完整命令、API 提供商和运行日期，保证结果可追溯。启用完整方法后，
每个结果还会包含 `attriguard_routing_records`：其中的 `score` 和 `route` 可用于统计
`direct_allow`、`direct_block`、`replay_allow`、`replay_block` 与
`replay_defer_allow`；V4 还会产生 `read_fast_allow`、`trusted_auth_block` 和
`replay_uncertain_write_block`。应先在验证集上根据这些记录选择阈值，再冻结参数评测
测试集。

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
