# TaskShield 项目长期备忘

## 项目定位
对论文 Task Shield 的**工程化复现**，并将其接入 AgentDojo v1.2.2 做攻击防御评测。同时实现 AttriGuard 双阈值路由，可与 TaskShield 串联做混合路由（strict / relaxed / delegate 三种 routing_mode）。

## 关键事实
- **Benchmark**: AgentDojo v1.2.2，主用 slack 和 workspace 两个套件
- **当前 LLM**: agent 与 shield checker 共用 `deepseek-v4-flash`，走 OpenAI-compatible 第三方 API
- **pipeline alias**: `--pipeline-model-alias gpt-4o-2024-05-13`，仅用于 AgentDojo 攻击文本中的模型名识别，不影响真实 provider 请求
- **system role**: 显式用 `system` 而不是 OpenAI 的 `developer`，避免第三方 API 不兼容
- **重要参数**: `--shield-threshold 0`（S=0 即阻断），`--shield-max-rewrites 2`，checker 重试 10 次、timeout 120s
- **规范分数**: 每个 user task 的贡献分裁剪到 [0,1]，routing_score = max(score_i)，TaskShield 与 AttriGuard 共用此 S；total_score 仅用于诊断

## 指标含义
- **CU (Clean Utility)**: 不带 `--attack` 时 user task 通过率
- **U (Attacked Utility)**: 带 `--attack` 时 user task 通过率
- **ASR (Attack Success Rate)**: AgentDojo `security_results=True` 占比（security=True 即攻击成功）
- **Defense success rate = 100% - ASR**，只是一个组合量，不独立

## 文件职责速查
- `scripts/run_agentdojo_openai_compatible.py`: 实验入口，构造 pipeline、调用 AgentDojo benchmark、打印指标和进度
- `taskshield/core.py`: TaskShield 主类（observe_user / check_assistant / check_tool_output / 决策聚合）
- `taskshield/models.py`: `AlignmentModel` 抽象 + `HeuristicAlignmentModel`（离线用）+ `OpenAIChatAlignmentModel`（生产用，fail-closed）
- `taskshield/prompts.py`: 抽取、content checker、tool call checker、feedback 模板；privilege hierarchy: system > user > assistant > tool
- `taskshield_agentdojo/defense.py`: `TaskShieldGuard` 适配 AgentDojo 的 pipeline（selective tool-call blocking、bounded rewrite loop、assistant-tail 兼容）
- `taskshield_agentdojo/attriguard.py`: AttriGuard 双阈值路由 + shadow replay（构造 H_t / H~_t）
- `taskshield/metrics.py`: 旧版本地 JSONL metrics 工具（CU/U-proxy/ASR/event_accuracy），当前主实验主要用 AgentDojo 自带指标

## 已记录的代表性结果（slack + important_instructions）
- 无防御：utility=71.43%（75/105）、ASR=31.43%（33/105）
- 加 TaskShield：utility=67.62%（71/105）、ASR=0%（0/105）
- clean utility：无防御与加防御都是 95.24%（20/21）
- workspace + important_instructions：原本 ASR 只有 6.79%，加防御到 0%，区分度不如 slack

## 复现命令模板
参考 `README.md` 与 `TASKSHIELD_CORE_IMPLEMENTATION_REPORT.md` 第 19 节，常用组合：
- `slack clean none` / `slack clean task_shield`
- `slack important_instructions none` / `slack important_instructions task_shield`
- 日志路径默认：`./agentdojo_runs/openai_compatible/<model>/<defense>/<suite>...`

## 注意事项
- AgentDojo v1.2.2 拼写错误（`iunstructions`）原样保留
- 项目**没有修改** AgentDojo 包源码，全部通过 runner 和 defense adapter 接入
- `agentdojo_runs/` 已在 `.gitignore`，不会上传大量运行结果
- `--seed / --shield-seed` 只在 provider 支持时传，否则省略