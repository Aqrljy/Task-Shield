# TS-AG 论文配图（Mermaid 源码）

> **核心思路**：TaskShield 前置意图锚定 + 语义置信度评分 → 双阈值路由分发 → AttriGuard 按需因果归因。
> 本目录包含论文最关键的 4 张 figure 源码，可直接用 Mermaid CLI / 在线编辑器渲染。

## 渲染方法

### 方法 1 · Mermaid CLI（推荐，导出 PDF/SVG）

```bash
npm install -g @mermaid-js/mermaid-cli

mmdc -i 01_overall_framework.mmd -o fig1_framework.pdf -t neutral -b white
mmdc -i 02_routing_logic.mmd     -o fig2_routing.pdf     -t neutral -b white
mmdc -i 03_shadow_replay.mmd     -o fig3_replay.pdf      -t neutral -b white
mmdc -i 04_experiment_matrix.mmd -o fig4_matrix.pdf      -t neutral -b white
```

### 方法 2 · 在线编辑器
把 `.mmd` 文件内容粘贴到 <https://mermaid.live/>，直接导出 PNG/SVG。

### 方法 3 · Markdown 渲染
在 GitHub README / Typora / VSCode Mermaid 插件里直接渲染。

---

## 图 1 · 整体框架图（`01_overall_framework.mmd`）

**位置**：论文 §3 Method / §3.1 Overview

**讲什么**：
- 三阶段流程：TaskShield（前置意图锚定 + 评分）→ 双阈值路由 → AttriGuard（按需因果归因）
- 用颜色区分三个 stage + 三条路由路径

**写作配套文字**：
> "我们提出 TS-AG（TaskShield → AttriGuard）两阶段防御框架。第一阶段由 TaskShield 抽取用户可信任务集 T_u，并对每个候选动作给出归一化贡献分 S；第二阶段根据 S 与双阈值 t_low / t_high 的大小关系，分别走直接拦截、直接放行或影子重放三种路径；第三阶段仅对模糊地带的动作启用 AttriGuard 做因果归因。"

---

## 图 2 · 路由决策流图（`02_routing_logic.mmd`）

**位置**：论文 §3.2 Dual-Threshold Routing

**讲什么**：
- 4 条路径：A'（TaskShield fail-closed）、A（极度偏离）、B（极度确信）、C（模糊地带）
- 边界包含规则：S = t_low 或 S = t_high 落入 shadow replay
- 生存判定的三种结果：True / False / Uncertain

**写作配套文字**：
> "严格不等号的边界规则避免了 S == t_low 与 S == t_high 时的未定义行为；survived=None 走保守放行 + 审计记录，避免 replay 失败导致主轨迹瘫痪。"

---

## 图 3 · 影子重放细节图（`03_shadow_replay.mmd`）

**位置**：论文 §3.3 Causal Attribution via AttriGuard

**讲什么**：
- 三步流程：控制衰减 → 影子重放 → 生存判定
- 四层匹配：exact → normalized → name → fuzzy judge
- 三种判定结果对应的处理

**写作配套文字**：
> "区别于 AttriGuard 原论文的 one-shot replay，我们采用 stepwise teacher-force：每一步都在衰减后的 O~_i 上强制还原原历史动作 A_i，从而将'衰减'的因果效应真正分离出来。"

---

## 图 4 · 实验矩阵图（`04_experiment_matrix.mmd`）

**位置**：论文 §4 Experimental Setup

**讲什么**：
- 3 场景 × 4 攻击 × 3 模型 × 4 防御 = 144 cells（+ 9 clean cells）
- 一图说清楚实验覆盖度

**写作配套文字**：
> "我们在 AgentDojo 的三个场景（slack/banking/travel）上系统化评估了四种主流 IPI 攻击在三种 LLM 上的影响，覆盖无防御 / TaskShield / AttriGuard / TS-AG 四种防御设置，共计 144 个攻击单元与 9 个 clean 单元。"

---

## 配色说明（论文黑白印刷友好）

如果期刊要求黑白印刷，把 `%%{init: ...}%%` 里的 `themeVariables` 改成：

```yaml
'themeVariables': {
  'primaryColor': '#ffffff',
  'primaryTextColor': '#000000',
  'primaryBorderColor': '#000000',
  'lineColor': '#000000',
  'tertiaryColor': '#f0f0f0'
}
```

并删除每个节点的 `style xxx fill:...,stroke:...` 染色（改为用粗细 / 虚线 / 双线区分）。