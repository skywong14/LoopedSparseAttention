# 04. 分阶段可行性验证计划与量化止损门（Validation Plan & Gates — v1.2 Final Pre-Code）

> **v1.2 定稿修订（吸收 `claude-code` Opus 5.5 五路专项报告）**：
> 1. **Day-0 阻塞项预警**：本地缓存中 `Qwen3.5-4B-Base` 仅有 `config.json` 而**缺少两个权重分片（~9.3 GB）与 `tokenizer.json`**，`fineweb-edu` 分片未下载完，必须在 Day 0 先行拉取；
> 2. **算子统一为 `v1.2` 分区 LSE 归并算子**（[01_method_spec.md](01_method_spec.md)），砍除繁杂分支，且支持测试时 $T$-外推（训练 $T=2 \to$ 测试 $T=3, 4$）；
> 3. **修复 P1 三处数值与泄漏 Bug**：`d_h` 从 `16` 升至 **`32`**（解决 12 维 NoPE 空间 kissing 数装不下 2048 实体、QK-norm 最大 logit 被锁死在 4 导致稠密基线人为崩盘的问题，同时保持残差维 $d=128$ 不变）；主实验强制使用 **`[SEP]` 段内因果掩码**（封死两层 `w=4` SWA 达 7-token 跨事实泄漏）；将 162-run 网格重构为 **`Tier 0 (1h) -> Tier 1 Core Gate (4h, 20 runs 一波跑完) -> Tier 2`**；
> 4. **修正 RULER-VT 显式 CoT 漏洞**：原版 RULER-VT 要求输出整条链上所有变量名（把生成变成了显式 CoT！），统一改为单答案 **`VT-final`（"What is the final value of VAR_k?"）**。

---

## 0. Day-0 环境、缓存下载与强制单测清单（约 2~3 小时）

- **目标节点与环境**：`gpu-node-A`（8× NVIDIA H200 141GB，当前全空闲），`conda run -n loopattn ...`。
- **Day-0 必装依赖与必下权重**：
  1. 补装匹配 CUDA 的 `torch`（≥2.6，支持 `FlexAttention`）、`transformers`（≥4.57.dev 支持 `qwen3_5`）、`flash-attn`（FA3）、`flash-linear-attention`、`causal-conv1d`、`triton`；
  2. 下载完整 `Qwen/Qwen3.5-4B-Base`（~9.3 GB）与 `PG19` 验证集（P0 长上下文干草堆）；
  3. **实测硬件常数（P0.5 系统微基准）**：测相邻 16 个查询选块并集膨胀率 $\rho$、FA3 `hdim=256` 吞吐、`torch.topk` 吞吐。
- **Code Gate 0（算子写完 1 小时内必过单测）** — **✅ 2026-12-05 已通过（CPU `14 passed`，GPU `32/32 passed`）**：
  - `(a)` `T=1` 稠密模式与 HuggingFace 原版 `Qwen3.5-4B-Base` 逐层输出 FP32 相对误差 `< 1e-5`；
  - `(b)` **`v1.2` 分区归并恒等单测**：初始点（$B_q=0, B_I=0, \boldsymbol{\lambda}=\mathbf{1}, \boldsymbol{b}=\mathbf{0}$）下，`Mode I` 两轮互斥 $(B_1 + B_2 = B)$ 输出与单轮一次性 `Top-B` 输出误差 `< 1e-5`，且第 0 步 $\nabla_{B_q} \ne 0$；
  - `(c)` `keep=0` 位置逐位严格等于单轮 `Top-B`；候选块掩码不含 sink 块且无跨位置未来泄漏。

---

## 1. Step 1（P1）：防作弊合成多跳与 `hops <= G*T` 定律验证（GPU 1–7 并行，5 小时见生死）

### 1.1 模型与防泄漏数据规范
- **窄残差、足头维架构**：$d = 128$（守住信息论容量界），$H_q = 8, H_{kv} = 2, \mathbf{d_h = 32}$（24 维 NoPE 空间 kissing 数 `196,560 >> 8,192`，配可学习温度），`SwiGLU` $d_{\text{ff}} = 384$。
- **混合块**：$G \in \{1, 2\}$ 个 `[Intra-Fact [SEP]-Masked Local Attn × 2 → Global Attn (w_local=16, sink=4) × 1]`（Tier 2 另测不带 `[SEP]` 掩码且链间距 $\ge 3$ 条事实的 `SWA(w=4)` 与 `GDN` 鲁棒性版本）。
- **任务规格（基于定理 2B 紧界封死整表搬运）**：
  - 词表 $|\mathcal{V}_E| = 2048$；固定总事实边数 **$E = 448$**（$D_{\text{out}} = 4$ 时采样 $M_{\text{ent}} = 112$ 个活跃实体；$D_{\text{out}} = 1$ 时采样 $M_{\text{ent}} = 448$ 个活跃实体）；每条关系为随机置换环（环长 $\ge k+2$，出入度严格平衡，过滤自环）；
  - 序列长度 $N = 2048$：`4 sink + 448×4 事实 (1792) + 32 隔离带 + 16 个相互隔离的查询段×8 (128) = 1956`（单序列打包 16 个查询，$k \in \{1,2,3,4\}$ 均匀混合，监督效率提升 $16\times$！）。
- **对称退火日程**：所有模型先在各自同 $T$ 的稠密版本预热至 `k=1 >= 95%`（且 $T\ge 2$ 模型 `k=2 >= 85%`，上限 10K 步），随后统一在 5K 步内线性退火预算 $N \to B$（Core 固定 $B = 16 = 8 + 8$），总上限 30K 步；所有基线加同秩 q-LoRA 对齐参数量。

### 1.2 分层执行排期与核心止损门 `G1-core`（✅ 2026-12-05 全量 282 组收官通过！）
- **Tier 0（防作弊校准 — ✅ 通过）**：`Shuffled-D4` 上 `1-round Dense (G=1)` `k=1 = 100.0%` 且 **`k=2 = 0.24%–0.50% <= 15%`**（实锤无 MLP 超定解码捷径），`Looped Dense (G=1, T=2)` `k=2 = 100.00% >= 90%`。
- **Tier 1 Core Gate（✅ 通过，原始固定 `s_boot=900` 48 组 + R10 门控复核 48 组双账本落盘）**：
  - **Task A (`G=1, k=2`)**：`M4` 达 **`99.95% ± 0.05%`**（原始 `99.98% ± 0.02%`），领先 `max(M1, M2, M3)` **`+97.39 ~ +98.94 pp`**（门禁 `>= 80%` 且 `>= +20 pp`）；
  - **Task B (`G=2, k=3`)**：R10 下 `M4` 达 **`100.00% ± 0.00%`**（原始 `67.01%`），领先 `M1–M3` **`+98.70 pp`**（原始 `+66.15 pp`，门禁 `>= 60%` 且 `>= +20 pp`）。
- **Tier 2（✅ 通过，矩阵 90 组 + 预算与外推 96 组全部 `0` 失败）**：`Reverse / Forward / Shuffled × D1 / D4` 全网格实锤对公平版 `MuRA`（`Reverse-D1 = 99.87%`、`Shuffled-D1 = 50.90%`、`Forward-D1 = 0.10%`、`Shuffled-D4 = 13.00%`）的全面优势；预算扫描 `B in {8,16,32,64,128}` 证实 `B=16` 击败 `8×` 预算 `M2_locked (B=128: 12.57%)`；零样本 `T=2 -> 3,4` 外推实锤 `progressive_lse` (`r_idx * b`) 必要性（`s43, s44` 达 `98.4%–99.5%`，同时诚实记录 `s42` 双峰方差）。

---

## 2. Step 2（P0）：`Qwen3.5-4B-Base` 免训练机制探针（✅ 2026-12-04 完成，含两项关键假说证伪）

> **Batch 1 实测决议**：① `P0.3` 实锤 `r=4` 显著优于 `r=16`（`16K, B=128` 召回 `90.6%` vs `15.6%`），锁定 `r_block = 4`；② `P0.4b / P0.4c` 证伪冻结主干单层线性探针跨实体泛化（未见实体 `<= 6.0%`），确立 `P2` 端到端联合微调必要性，并将自由 $B_q$ vs 折叠-R 及 `M4` vs `M5_headonly` 移至 `P2 Stage 1a` 实测；③ `P0.5` 实测 6/7 层对前瞻增益 `< 0.10`，**按预注册规则在 `P2` 中关闭前瞻辅助损失**。

1. **P0.1 原版容量与稀疏惩罚摸底**：用 **单答案 `VT-final`**（$k \in \{1,2,3,4,6,8\}, M \in \{1,8,32\}, N \in \{4\text{K}, 32\text{K}, 128\text{K}\}$）测试原版 Dense 与精确组分数 `Top-B`（$B \in \{256, 2048\}$）。
2. **P0.4 & P0.2 等长共享前缀 Oracle 探针（核心设计）**：
   - 构造三条**共享完全相同上下文前缀（K/V 逐比特一致）且问题后缀严格等长（末位 RoPE 完全一致）**的提示词 `P_2hop` / `P_oracle`（直接给出桥实体）/ `P_1hop`，严格划分不相交训练/测试单 token 实体池（8K 训 / 2K 测，插入 16K/64K PG19 干草堆）；
   - **P0.2**：逐层统计第 2 跳目标行在 $q_1$ 下的 `Recall@C`（验证正交两跳下候选池方案漏检）；
   - **P0.4**：在冻结事实行 Key 上用对比损失拟合 `v1.2` 桥接（扫描秩 $r \in \{32, 64, 128, 256\}$、自由 $B_q$ vs **折叠-R $W_Q^q P$** vs `S-static` 仅输入 $u_0$），测未见实体挽救率 $R$（要求可循环层 $R_{\text{best}} \ge 0.5$ 且领先静态对照 $\ge 0.2$），直接敲定 P2 的秩 $r$ 与是否启用折叠-R。
3. **P0.3 索引摘要保真验证**：用 `P_oracle` 查询对比 `r=4` AvgPool 与 `r=16` AvgPool / LSE 摘要的块召回率。
4. **P0.5 自然长文本前瞻可预测性探针（1 小时）**：在 PG19 8K 段落高长程惊奇度（LSD）位置检验第 $l+4$ 全局层新增注意力目标 $\text{ReLU}(\bar{A}_{l+4} - \bar{A}_l)$ 能否由第 $l$ 层读取结果 $a_1$ 预测（高于静态 $u_0$ $\ge 0.10$ 则在 P2 启用前瞻辅助损失，否则关闭）。

---

## 3. Step 3（P2）：正式总计划已升级迁入 [08_p2_master_plan.md](08_p2_master_plan.md)（`v4.0`）

> **重要状态同步（2026-12-06）**：`Code Gate 0.5` 与 `Gate P2-0` 全量 `9/9` 运行（`v3.2`）已于 `2026-12-05 — 12-06` 跑完并经独立 `claude-opus-5-5 (xhigh)` 真机因果审计（[claude_opus55_xhigh_p20_results_and_plan_review.md](reviews/claude_opus55_xhigh_p20_results_and_plan_review.md)，详见 [07_experiment_log.md](07_experiment_log.md) §6）。审计证伪了 `16K, B=512` CE-only 工作点下的推理时重路由增益（同权重断环 `Δ(i-iii) = -0.11 pp` on `k=5..8`），因此 **`Phase 1 (v3.2)` 全量建库与 8 卡扩训已正式冻结**。
>
> **Step 3 (`P2`) 的唯一现行权威规范请查阅 [08_p2_master_plan.md](08_p2_master_plan.md)（`v4.0 Causal Follow-Up M0–M3 Verified, M2 Launch-Ready`）**，核心验证门禁（`Gate v4.0`，`≤ 30 GPU-h` 定向因果追查）如下：
> 1. **`M0`（已完成，✅ `16/16` pytest）+ `M3 / data/m2_16k_v2/`（已完成，✅ 双阶段全绿）**：落地 `Gate v4.0` 统计契约、零主干泄漏桥接路由监督（`L_route(X) + Score-Side L_score-KL + L_shift`）、拉丁方双射 `A1 v2`（`5,736` 分支概率游走后验偏差 `0.00e+00`，`19.77M` 评测 shingle `0` 重合）与完整 `541` 题 `IFEval` + `1,319` 题 `GSM8K` 护栏；
> 2. **`M1`（🔄 `GPU 3–7` 运行中）**：零训练预算曲线扫描 `B ∈ {64, 128, 256, 512, 1024}` + `s43` `A5/A6` 复现，锁定一次性全跳覆盖 `~0.5–0.6` 的紧预算 `B*`（暂定 `B*=128`）；
> 3. **`M2` 四臂生死实验（`≥ 3` 种子/臂，`16K` 紧预算 `B*`）**：对比 `M2-a (1R-fullFT)`、`M2-b (1R-qLoRA)`、`M2-c (Joint Loop-RS)` 与 `M2-d (RecSA 2-stage)`，全部运行强制并列输出 `(i) T=2` 与同权重断环 `(iii) T=1 Top-B*`；
> 4. **硬性 `Gate v4.0` 放行与组件锁判据（全部基于 `≥ 3` 种子运行级 Welch / 层级 bootstrap，主基准统一为 `vt_final` + `vt_v2_id/ood`）**：
>    - **机制门**：同权重断环 `Δ(i - iii)` 在 `k=5..8` 上 `≥ +3.0 pp`（`p < 0.05`）且 union 金标跳覆盖相对恒等对照 `≥ +5.0 pp`；
>    - **配方门**：`M2-c/d(i) - max(M2-a, M2-b)` 在 `k=5..8` 上 `≥ +3.0 pp`（`p < 0.05`）；
>    - **条件门控门（取代已删旧判据 ①）**：条件 `ω` AUROC（`S_2` 命中新金标跳 vs 未命中）`≥ 0.70`；
>    - **护栏门**：全量 `541` 题 `IFEval` 严格相对未微调底座 `> -2.5 pp`；组件锁定硬设 MDE 噪声底 `≥ 4.0 pp`（仅 `backbone_lr = 2.5e-6` 已锁）；
> 5. **硬性判决树**：机制 ✅ + 配方 ✅ → `GO_TO_PHASE_1 (v4.0 M4)`（同步启动 `≥64K` `IdxKL M6`）；机制 ✅ + 配方 ❌ → 仅在 `64K–128K` 做一次 3 种子条件复核；机制 ❌ → 果断 **`PIVOT`**（不做抢救性调参）。

---

## 4. `2026-12-07` 因果与 Headroom 先行验证协议（Post-Opus `v2` Audit & Option A Gate）

> **状态更新（2026-12-07）**：`Gate v4.0` 的预注册止损条件（`Δ(i-iii) < +3.0 pp`）已触发，且经外部 Claude Opus 5.5 (`xhigh`) 全量实证因果审计（[`reviews/claude_opus55_xhigh_v2_strategy_review.md`](reviews/claude_opus55_xhigh_v2_strategy_review.md)，详见 [`07_experiment_log.md`](07_experiment_log.md) §12）确立 **`HARD PIVOT`**——**正式冻结 `M2-d` 层内循环训练线，取消 Wave-2 `seeds 43/44`**，全面切换至 **Headroom-First（先测上界、后训练）** 零训练门禁。

### 4.1 可复用六联因果与 Headroom 审计协议（[`scripts/causal_audit/`](../scripts/causal_audit/)）
在任何稀疏路由或迭代检索方法投入训练 GPU 前，必须先在同一份共享前缀缓存上完成严格逐题配对的六联零训练体检：
1. **`T1_0`（远程检索必要性检验）**：令尾部远程预算 `B = 0`（仅留 sink + 局部滑窗），验证远程注意力检索本身是否必要（`MuSiQue-16K: 61.17% → 10.10%`；`Code-200: 97% → 0%`）；
2. **单轮预算曲线（`T1_16 / 32 / 64 / 128 / 256 / DENSE`）**：定位单轮饱和拐点（`MuSiQue-16K` 在 `B=16` 已获 `91%` 收益，`B=64` 达峰值 `61.17%`）；
3. **Oracle 上界门（`ORACLE_B` / `ORACLE_PARA` / `DENSE`）**：验证“把目标块/金标段完美塞入注意力集合”是否带来 **`≥ +5 pp`（64K 门槛 `≥ +8 pp`）** 的真实 headroom，并同步验证路由监督目标与端到端指标同向；
4. **`ZO1` 零化对照（`o_1 ≡ 0`, 并行 `q_2(u_0)`）**：剥离 `u_0` 静态多查询效应；
5. **`SHUF` 跨样本打乱供体对照（batch 内另一题的 `o_1`）**：在保留 `o_1` 分布幅度下破坏其内容，严格区分“内容因果检索”与“分布内读出偏置”（`VT-v2 ID` 证明仅靠 `ZO1` 不够，必须以 `SHUF` 为主判据！）；
6. **逐层留一与深度饥饿普查（`probe_layer_census.py` / `probe_depth_starved.py`）**：检验检索是否已由跨深度多注意力层串行完成（`MuSiQue-16K` 8 层留一损失和 `68.1 pp > 51.1 pp` 全关；7 项深度缩减前置门 `ORACLE - T1` 均 `≤ +1.37 pp` 全部未过门）。

### 4.2 当前执行中的 Option A 零训练三联门禁（`runs/option_a_headroom/`）

| 实验 | 目的与配置 | 放行 / 止损判据 |
|---|---|---|
| **`Exp-D`**（跨层锁死索引对照） | `MuSiQue-16K (n=800, C=327)` 在 `M2-a_v2` & `M2-d_acc_v2` 上对比 `INDEP_64` vs `LOCKED_L11_64` / `LOCKED_L11_48_PLUS16` / `LOCKED_L11_64_PLUS32` | 量化“8 个 FA 层跨层重路由”的直接因果幅度（`INDEP_64 ≫ LOCKED_L11_64` 即为 Path 4 机制分析论文 Figure 1 铁证） |
| **`Exp-C`**（Gold-Paragraph-Only 稠密天花板） | 仅喂 `2–4` 条金标段落 + 问题（`n=800, C=327`），测 `M2-d_acc_v2`、`M2-a_v2`、`base` 的 `GOLD_DENSE` + `GOLD_T1_64` | `GOLD_DENSE - 16K T1_64 ≥ +10 pp` → 16K 干扰是主要误差源（保留“为精度去噪而路由”子方向）；`≈ T1_64` → 模型受限于组合/QA 能力本身 |
| **`Exp-A`**（64K 竞技场 Headroom 普查） | 零泄漏 `64K` `MuSiQue (n=400)` / `2Wiki (n=200)` / `Hotpot (n=200)` 测 `T1_0..T1_256`、`ORACLE_64/256/PARA`、`DENSE` | **硬门（双条件必齐）**：`T1_64 - T1_0 ≥ +10 pp` **且** `max(ORACLE_256, ORACLE_PARA, DENSE) - T1_64 ≥ +8 pp`；全不过则停止 `Qwen3.5-4B` 路由创新，转 **Path 4（机制/分析论文收尾）** |
