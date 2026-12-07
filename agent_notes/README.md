# LoopAttention Project Knowledge Base (`agent_notes/`)

本目录持续沉淀 **LoopAttention (`v1.2-prog`：Value-Conditioned Iterative Sparse Attention)** 项目的数学规范、文献坐标、风险台账、实验账本与主模型训练总计划。所有代码实现与实验推进均以本目录最新定稿为准。

## 当前项目状态（Status Snapshot — 2026-12-08）
- **已完成阶段 1（Batch 1 — 理论 + `P0` + `P1` 合成 `282` 组全绿）**：
  - `Code Gate 0`（CPU `14 passed`，GPU `32/32 passed`）；`Code Gate 0.5`（因果 `prob_max`、`64` 对齐纯函数式状态分叉、`Gate G0-g`、`Qwen/Qwen3.5-4B` Chat `P0` 复核）；
  - `Step 2 (P0)` `Qwen3.5-4B-Base` / Chat 机制探针（锁定 `r_block = 4`，证伪冻结主干跨实体线性泛化 `≤ 6.0%` 与跨层前瞻辅助损失 `< 0.10`）；
  - `Step 1 (P1)` 从零训练合成多跳 **282 组实验**（`Shuffled-D4` 下 `M4` **`99.95%`** vs 单轮/锁死/并行基线 `≤ 2.56%`，`MuRA` 正序 `0.10%`），在深度饥饿（`G=1, k=2`）下强证 `hops <= G*T` 定律。
- **已完成阶段 2（`Gate P2-0` Wave 1+2 `9/9` + `M0/M1/M3` + Probe 1A/1B + Wave 1 自然多跳 + 四视角审计修复 + Clean `v2` 受控 A/B）**：
  - `Gate P2-0`（`16K, B=512` CE-only）经 Opus 5.5 (`xhigh`) 审计（[claude_opus55_xhigh_p20_results_and_plan_review.md](reviews/claude_opus55_xhigh_p20_results_and_plan_review.md)）查明同权重断环净增益为 `0.0%`，冻结 Phase 1 并转向 `v4.0` 路由监督 + 紧预算 `B* = 64`（`M1` 锁定）；
  - Probe 1A (`M2-dense_k24`: `25.25%`) 证实高对称双射 `VT-v2` 即使在 Dense 下亦受组合/绑定受限，随后切入自然多跳长上下文套件；
  - 经四视角只读审计修复 **`2 P0 + 14 P1`**（含 `--base-kd-weight 0.5`、`P1-1` 左填充、`P1-4` Stage-2 `scalars` LR、`P1-6` `L_route` 金标段负例屏蔽、`C=327` MuSiQue 簇聚类、双协议公平护栏，`55/55` CPU pytest 全绿）并建成零泄漏洁净集 **`data/m2_natural_16k_v2/`**（`81.99M` shingle `0` 重合、`80` BoolQ `yes/no`）；
  - Clean `v2` 严格单变量 A/B（`M2-d_acc` vs `M2-d_rem`）：`M2-a_v2` 跃升至 `60.20% F1`（`+4.54 pp` vs Wave-1），`yes/no` 格式 `100%` 治愈、护栏完全守住；`M2-d_rem` 显著输给 `M2-d_acc` **`-2.92 pp (p=0.0013)`**，两臂均未胜过同权重 `T=1`（`acc: 59.12 vs 60.98%`, `rem: 56.20 vs 61.17%`），Stage-2 取证揭示 `stage2_backbone_lr=3e-7` 下 `94.8%` 主干权重在 BF16 中逐位未变。
- **已完成阶段 3（外部 Claude Opus 5.5 `xhigh` 全量存在性因果终审 — **`HARD PIVOT`**，`2026-12-07`）**：
  - 完整报告：[claude_opus55_xhigh_v2_strategy_review.md](reviews/claude_opus55_xhigh_v2_strategy_review.md)；可复用脚本：[scripts/causal_audit/](../scripts/causal_audit/)；轻量 JSON 归档：[results/opus55_causal_suite/](../results/opus55_causal_suite/)；
  - 全量 `MuSiQue-800` / `Code-200` / `VT-v2 ID+OOD` / 8 层留一普查 / 7 项深度饥饿前置门三杀层内循环假说：① `o_1` 因果惰性（`DEC - ZO1 = +0.17pp`, `DEC - SHUF = -0.29pp`, Wave-1 `k=4` 被 `ZO1` 复现，`VT-ID +4.5pp` 被 `SHUF` 保住 `+3.5pp` 且 OOD 消失）；② 8 个跨深度全注意力层本身构成串行 8 轮检索器（`T1_0 = 10.10%`, 单层留一损和 `68.1 pp > 51.1 pp` 全关）；③ 三个竞技场及 7 项深度饥饿均无路由 headroom（`ORACLE_64 - T1_64 = -3.60 pp`, `ORACLE_112 = -2.22 pp`, 7 项深度饥饿均 `≤ +1.37 pp`）；
  - **裁决**：**正式冻结 `M2-d` 层内循环训练线**，取消 Wave-2 `seeds 43/44`，在 [07_experiment_log.md](07_experiment_log.md) §12.3 与 [00_decision_log.md](00_decision_log.md) 登记五条强制科学更正。
- **已完成阶段 4（Option A `Exp-D / Exp-C / Exp-A 64K` + Direction 1 `Exp-E` 自注意力精度去噪 — ✅ `41,600/41,600` 双阶段全绿）**：
  - 可复用脚本：[scripts/option_a_headroom/](../scripts/option_a_headroom/)；脱敏汇总 JSON：[results/option_a_headroom/](../results/option_a_headroom/)；完整账本：[07_experiment_log.md](07_experiment_log.md) §13；
  - **`Exp-D`（跨层锁死）**：强锁 `L11` 块索引复用于 `L15..L31` 令 `MuSiQue-800` 暴跌 **`-14.52 / -13.11 pp (p=0.0000)`**（正式淘汰 CLSA 式跨层共享），而等预算每层仅放开 `4` 块（`LOCKED_48+16`）即 `100%` 恢复；
  - **`Exp-C`（Gold-Only 天花板）**：`GOLD_DENSE` 飙至 **`74.77% (+13.79 pp)` / `73.76% (+13.56 pp)` / `60.53% (+27.79 pp base)`**，击穿 `+10 pp` 门禁；
  - **`Exp-A`（64K 7/7 普查）**：微调 `MuSiQue-64K` 仍未过 `+8 pp` 召回门（`T1_256 > DENSE`，`ORACLE_PARA +3.11..+4.83 pp`），`Hotpot-64K` `ORACLE_256 (+7.09 pp) > DENSE (+4.16 pp)`，仅 `base (+13.15 pp)` 与 OOD `2Wiki-64K (+8.58..+9.55 pp)` 过门；
  - **`Exp-E`（终极冒烟枪分解）**：不动 16K 预填充缓存、仅在查询期掩码 8 层 FA 至金标段（`QUERYMASK_GOLD_PARA`）实现跨三模型精确 **2:1 黄金分解**——**`63.9%–67.5%` 来自查询期 FA 排噪（`+8.90 / +9.35 / +18.09 pp, p=0.0000`）** + **`32.5%–36.1%` 来自预填充/GDN 污染（`k=4` 达 `47.8%`）**；零训练自去噪 `REPREFILL_TOP6/8` 三模型全胜（`+2.82 / +3.20 / +9.24 pp`），`base` 上 `ITER2_TOP8→4` 击败等长 1 轮 `TOP4` `+3.02 pp (p=0.0095)`。
- **当前新主线（Precision Denoising & Hybrid Physics — 严格 Gate-First，总计 `≤ 9 GPU-h`）**：
  - 经 Stage-2 跨镜头去重残酷毙稿审计（[ideation/divergent_novelty_candidates_20261208.md](ideation/divergent_novelty_candidates_20261208.md)）枪毙 6 个撞车/失配家族，锁定 Top-3 高 Novelty 极简候选方向：**`P0: Sink-PMI + Sink-Tail`**（零训练 FA 原位去噪，攻打 `64–68%` 主阵地）、**`P1: CPSS + QPR / WY-Purify`**（先过 `2.5 GPU-h` `ORACLE_GDN_STATE` 归因生死门，攻打 `33–36%` GDN 阵地）、**`P2: ConjAttn`**（Soft-Min `AND-Gate` 注意力，直击 `59.2 pp` 组合悬崖）。
- **Conda 与本地权重**：`<CONDA_ENV>`；`<HF_HUB_CACHE>/` 已本地缓存完整 `Qwen/Qwen3.5-4B`（`851bf6e806ef`）与 `Qwen/Qwen3.5-4B-Base`（强制 `local_files_only=True`）。

## 文档索引与权威优先级

| 文件 | 内容职责与当前状态 |
|---|---|
| [ideation/divergent_novelty_candidates_20261208.md](ideation/divergent_novelty_candidates_20261208.md) | **【2026-12-08 最新战略转向：12 提案跨镜头去重、毙稿审计与 Top-3 顶会路线】** 基于 `Exp-A/C/D/E` 实证锁定 `P0: Sink-PMI + Sink-Tail`、`P1: CPSS + QPR/WY-Purify`、`P2: ConjAttn` 及 `≤ 9 GPU-h` 48h 证伪门 |
| [reviews/claude_opus55_xhigh_v2_strategy_review.md](reviews/claude_opus55_xhigh_v2_strategy_review.md) | **【2026-12-07 因果终审：`HARD PIVOT` 冻结 `M2-d` 层内循环】** 12.8 GPU-h 全量因果分解（`ZO1/SHUF/ORACLE/T1_0`/预算曲线/8 层留一/深度饥饿）与四路径生存性评估 |
| [07_experiment_log.md](07_experiment_log.md) | 全流程可复现实验台账：Batch 1（`Code Gate 0` + `P0` + `P1` 282 组）+ §6–§11 `P2-0 / M1 / Wave 1 / Clean v2` + §12 Opus 5.5 因果解剖与五条更正 + **§13 Option A (`Exp-D/C/A`) 与 `Exp-E` (`41,600` 预测双阶段全绿)** |
| [00_decision_log.md](00_decision_log.md) | 从立项、`v1.2`、`Batch 1`、`v3.2`、`v4.0`、`2026-12-07 HARD PIVOT` 到 **`2026-12-08` Option A/`Exp-E` 收官与 Top-3 精度去噪/混合架构转向** 的完整决策台账 |
| [01_method_spec.md](01_method_spec.md) | `v1.2-prog / P2 v4.0` 算子与路由监督数学规范（含 `2026-12-07` §5：`remote_only` / Decoupled 实证拒用、BF16 极小 LR 量化地板、`L_route` 目标错配警示） |
| [04_validation_plan.md](04_validation_plan.md) | 历代门禁归档 + **§4 可复用六联因果与 Headroom 先行审计协议（`scripts/causal_audit/`）及 Option A 三联门禁（`Exp-D / Exp-C / Exp-A`）** |
| [08_p2_master_plan.md](08_p2_master_plan.md) | 历史 `P2 v4.0` 训练总计划归档（注：其 `M2-d` 层内循环线已按 `2026-12-07` 决议冻结） |
| [06_systems_and_kernels_spec.md](06_systems_and_kernels_spec.md) | H200 实测显存账、16K 精确 `prob_max`、`64` 对齐纯函数式状态分叉、`--per-group-grad-clip`、`stride \| 1` 遥测与非平铺 128K 探针约束 |
| [03_risk_register.md](03_risk_register.md) | `R1–R31` 全量风险台账 |
| [05_theory_blueprint.md](05_theory_blueprint.md) | `AOPC` 形式化定义、定理 1–5 与理论边界声明 |
| [02_related_work_map.md](02_related_work_map.md) | 51+ 篇相关文献五轴对比与新颖性边界 |
| `../results/` | 轻量可 Git 归档的脱敏 JSON 汇总库（`~2 MB`，含 Wave 1、Clean `v2` A/B、机制探针、Opus 5.5 因果全表与 **Option A / `Exp-E` 15 份汇总**） |
| `../scripts/option_a_headroom/` | 可移植 Option A (`Exp-D/C/A`) 与 `Exp-E` 零训练探针脚本（含 `--cpu_sanity_check`） |
| `reviews/` | 历次独立对抗审稿全量归档（含 `v2` 战略终审、`P2-0` 终审、`v3.1` 终审等） |
