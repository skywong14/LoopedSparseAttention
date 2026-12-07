# LoopAttention (`v1.2-prog`) Step 3 (`P2`) 训练、数据工程、系统与终局评测总计划（`v4.0` — Causal Follow-Up `M0–M3` Verified, `M2` Launch-Ready）

> [!CAUTION]
> **`Gate P2-0`（`v3.2`）诚实因果复盘与 `Phase 1` 冻结决议（2026-12-06）**：
> `Code Gate 0.5` 与 `Gate P2-0` Wave 1+2 全部 `9/9` 运行（`gpu-node-A`, `GPUs 3–7`）已完成并通过双阶段复核及独立非只读 **`claude-opus-5-5 (xhigh)` 真机因果审计**（完整报告见 [claude_opus55_xhigh_p20_results_and_plan_review.md](file://<REPO_ROOT>/agent_notes/reviews/claude_opus55_xhigh_p20_results_and_plan_review.md)，产物 `runs/opus55_273_verify/summary.json`，实验账本见 [07_experiment_log.md](file://<REPO_ROOT>/agent_notes/07_experiment_log.md) §6）：
> 1. **推理时多轮重路由在 `16K, B=512` CE-only 下净贡献为 `0.0%`**：虽然 `P2-0a` 相对 `P2-0d` 在 `vt_final` 领先 `+9.12 pp`（`k>=3`）/ `+15.02 pp`（`k=5..8`），但同权重断环 `Δ(T=2 - T=1 Top-512) = -0.11 pp [-1.4, +1.3]`（`k=5..8`，`0.00 pp` on `k>=3`），`B_q=0` 同为 `0.00 pp`，`cos(q̃_1, q̃_2) ≥ 0.990`，分区恒等 `399/400` 一致（算子零实现 bug），union 金标跳召回无提升（`s42: .625 vs .630`, `s43: .649 vs .648`）；
> 2. **`A6` `q_proj` 嫁接与 `A5` 紧预算揭示双根因**：① **路由梯度真空（`R25`）**（Top-k 离散不可导 + `1e6` 替换注入取代了路由）；② **工作点非检索受限（`R26`）**（`16K, B=512` 一次性全跳覆盖 `92%`，`MuSiQue` 达 `97%`；降到 `B=128` 才降至 `59.5%`）。且 `P2-0d` 的 `q-LoRA` 反而是最锐利的 `q_proj`（嫁接到 `P2-0a` 上单轮 `Top-512` 达 **`58.5%`**，`+4.75 / k=5..8 +7.6 pp`；`B=128` 下 `P2-0d` 反超 `P2-0a` `53.5% vs 48.5%`）；
> 3. **其余关键证伪**：`P2-0c Folded-R` 因 `σ_max(W_Qq)=4.4–6.3` 谱放大退化（`loss=0.771`, `CLEAN k=5..8 = 44.8%`）；`IdxKL` 16K 端到端掉 `-11.5 pp`、非平铺 128K 崩至 `ρ1=0.449 / ρ2=0.226`；旧判据 ①（`mean(1-ω) >= 0.15`）失真且 `|b_h| <= 0.22`；同种子复制 `P2-0f` 与 `P2-0a_s42` 仅 `435/800` 一致（噪声底 `±4 pp`）。
> 4. **总决议**：**正式冻结 `Phase 1 (v3.2)` 全量建库与 8 卡扩展（~1,250 GPU-h）**，全面吸收 Opus §4.1 全部 **19 项修订** + RecSA（`arXiv:2611.07232`）分数侧蒸馏经验 + 拉丁方双射 `A1 v2`，先花 **`≤ 30 GPU-h`** 执行 `v4.0` 定向因果追查（`M0–M3`），再按硬性判决树裁决 **`GO / CONDITIONAL / PIVOT`**。

```mermaid
flowchart LR
    P20["Gate P2-0 Wave 1+2 (DONE)<br/>9/9 runs + Opus xhigh audit<br/>Δ(i-iii)=0.0% → Phase 1 FROZEN"] --> M0["M0 (DONE ✅ 16/16 pytest)<br/>Gate v4.0 + RecSA L_route/KL/Shift<br/>repro_meta + stride|1 + per-group clip"]
    P20 --> M3["M3 + data/m2_16k_v2 (DONE ✅)<br/>Latin-Square A1 v2 (5736 br)<br/>posterior dev 0.00e+00 + full IFEval-541"]
    P20 --> M1["M1 (RUNNING 🔄 GPU 3-7)<br/>B∈{64..1024} sweep + s43 A5/A6<br/>锁死紧预算 B* (暂定 B*=128)"]
    M0 --> M2["M2 生死实验 (READY, ~20 GPU-h)<br/>16K @ B*, 4臂 × >=3种子, 零1e6注入<br/>M2-a/b vs M2-c(Joint) & M2-d(2-Stage)"]
    M3 --> M2
    M1 --> M2
    M2 --> DEC{"Gate v4.0 运行级判决<br/>机制 Δ(i-iii)>=+3pp & cov +5pp<br/>配方 >=+3pp & ω-AUROC>=0.70"}
    DEC -->|"机制✅ 配方✅"| M4["M4: Phase 1 v4.0 (条件性冻结)<br/>32K/128K B<=0.8% + A1 v2 24K池<br/>+ M6: >=64K IdxKL 重设轨"]
    DEC -->|"机制✅ 配方❌"| COND["有条件继续<br/>64K-128K 单次 3 种子复核"]
    DEC -->|"机制❌"| PIVOT["PIVOT (无抢救调参)<br/>转向预算感知查询锐化 / 分析论文"]
```

---

## 1. 科学假说边界、组件锁状态与工程不变量

### 1.1 `v4.0` 能力定位（严格区分“已验证工程不变量”与“待测假说”）
1. **待验证核心假说 `H1`（层内潜空间多跳重路由）**：*尚未在真实 4B 模型上证实*。`H1` 的**唯一因果判定量**为同一套训练权重在推理时的精确断环差 **`Δ(i - iii) = Acc(T=2) - Acc(T=1 Top-B*)`** 及对应的 union 金标跳覆盖净增（`≥ +5.0 pp`）。任何跨臂权重差（不含 `Δ(i - iii) > 0`）均不得归因于环路机制。
2. **分区 LSE 门控（`b_h` 与递进偏置降作附录消融）**：删除 `v3.2` 中“递进 LSE 已实证”的表述。`Gate P2-0` 实测 `|b_h| <= 0.22` 且旧判据 ①（`mean(1-ω) >= 0.15`）仅反映基线 sink+local vs remote 分布；在纯 `T=2` 下 `Flat` 与 `Progressive` 数学等价，因此 **`M2` 冻结 `b_h = 0.0`（Flat, `requires_grad=False`）**并默认 `--disable-t3-mix`；`Progressive` 仅在 `M2` 放行并恢复 `T >= 3` 后作为附录消融检验。
3. **`BlockIndexer` / `IdxKL` 移出 16K 主线（归入 `≥ 64K` 系统附属轨 `M6`）**：`16K` 主线（含 `M2`）统一采用分块因果 `prob_max` 精确路由；`IdxKL` 须在 `M2` 证实有效后按 §6 `M6` 规格重写。

### 1.2 组件锁定台账（`Gate P2-0` 审计后清零重审）
| 组件 | `v4.0` 状态 | 量化依据 |
|---|---|---|
| **`backbone_lr = 2.5e-6`** | **✅ 锁定** | `P2-0g (1.0e-5)` 护栏全面崩塌：`IFEval 54% vs 76% (-22 pp, -26 pp vs Base)`、`MuSiQue F1 30.0% vs 47.9% (-17.9 pp)`、`3.7–4.2×` 权重漂移 |
| **`M4 + Free B_q` (`+11.01M / 8L`)** | **✅ `M2` 默认** | `Folded-R` 已撤销；`M5_headonly` 暂缓；自由 `B_q` 无 `W_Qq` 谱放大风险 |
| **`Flat-LSE` 单种子自动锁** | **❌ 已撤销** | `P2-0f` 在 `T=2` 上与 `P2-0a_s42` 数学等价，仅 `435/800` 一致（同种子噪声底 `±4 pp`），归作 `P2-0a` 第 3 份复制运行 |
| **`Folded-R` 简约默认锁** | **❌ 已撤销** | `σ_max(W_Qq) = 4.4–6.3` 将未缩放 `P` 放大至 `‖W_Qq·P‖_F = 1.59–3.32`（`L23` `2.64×` `P2-0a`），致 `loss=0.771`、`L11/23 1-ω=0.06–0.07`、`CLEAN k=5..8 = 44.8%` |
| **`M5_headonly` (`+8.39M`)** | **⏸️ 暂缓** | 对比双种子 `P2-0a` 均值 `vt_final -1.75 pp (p=0.32)`、`MuSiQue EM -7.8 pp`、`GSM8K -6 pp`；需在 `M2` 多种子 + 断环验证后再议 |
| **$\gamma_h \equiv 0$** | **✅ 锁定** | 消除 Adam 下与 $b_h$ 的共线盲漂，保持任意分轮切分恒等误差 `5.6e-7` |

### 1.3 保留生效的底层工程铁律（`Code Gate 0.5` + `M0` 已全量验证）
1. **`64` 对齐纯函数式状态分叉（BF16 误差 `0.0`）**：`s_fork = align64_floor(min_k s_k)`，GDN 显式拼接前缀卷积前 `mixed_qkv[..., -3:]` 与 `final_state.expand(K, ...)`，严禁借道 HF `DynamicCache`；统一 `1024` 盲尾窗。
2. **因果 `prob_max` 与分区恒等零 bug 核验**：强制 `k_pos <= q_pos`（`0.0%` 未来篡改翻转），32L 模型实测 `(ii-b)` vs `(iii)` `399/400` 逐预测一致。
3. **零 `1e6` 替换注入 → 零泄漏可导路由监督（`M2` 新增）**：金标微块不再通过 `+1e6` 强制替换进 $S_t$，而是作为分离桥接路由损失 `L_route(X) + L_score-KL + L_shift` 的监督标签（详见 [01_method_spec.md](file://<REPO_ROOT>/agent_notes/01_method_spec.md) §4，`0` 非桥接参数梯度泄漏）。
4. **分组梯度裁剪与工程卫生（`M0` 新增）**：启用 `--per-group-grad-clip` 解耦 `backbone`（24 层 GDN 占 `70–80%` `‖g‖_2^2`，中位 `111–137`）与 `loop_bridge`；`LayerTelemetryBuffer.record_lse` 使用奇数步长 `stride | 1` 消除 Head-0 混叠；全部脚本接入 `src/utils/repro_meta.py`（`conda_env=loopattn`, `code_sha256`）；128K 探针强制 `assert_no_duplicate_windows`。

---

## 2. `v4.0` 定向因果追查路线图（`M0–M3`，总预算 `≤ 30 GPU-h`）

> **核心原则**：先花 `≤ 30 GPU-h`（不到原 Phase 2&3 算力的 `2.5%`）在检索受限工作点上严格检验“环路能否产生非零推理时净增益”，再决定是否解锁 ~1,250 GPU-h 的 Phase 1–3。

### 2.1 `M0`：Gate v4.0 统计契约 + 零泄漏 RecSA 路由监督训练器（`0 GPU` — **✅ 已完成，`16/16` pytest**）
- **实现文件**：`scripts/launch_p20_suite.py`、`scripts/train_p20_pilot.py`、`src/utils/repro_meta.py`、`tests/test_gate_v4.py`（`16/16 PASSED`）。
- **核心能力（吸收 RecSA `arXiv:2611.07232` `03_design.tex` §3.3–3.4）**：
  - 主干优化部署稀疏路径 `CE_gt`（`backbone_lr = 2.5e-6`，`1/8` 保持桶），**显式禁用隐状态余弦一致性 KD**（RecSA `R1` 证伪其剂量依赖有害）与教师封顶 logit KD；
  - 桥接经完全分离的 `c_route`（单测验证 `B_q std=0.15, CE=0` 时 **0 非桥接参数泄漏**）优化三项路由损失：
    1. **`L_route(X)`**（`--route-loss-weight`, 默认 `0.2`）：在答案位 $X$（`A1/A2/A3`）对补集 $\mathcal{C}(i)\setminus S_1$ 中未命中金标块 $G_{\text{miss}}$ 施加 FP32 LSE 损失；
    2. **`Score-Side L_score-KL`**（`--route-kl-weight`）：严格零冲突规则——`--route-kl-teacher=self_exact` **仅作用于随机非答位 $R$**（`q_abs >= 256` 在 $X$ 外，含 `R1/R2`，绝不在 $X$ 与 `L_route` 冲突）；`--route-kl-teacher=teacher_ckpt`（如冻结的 `M2-a`）额外叠加深层（`L15..L31`, `--route-kl-deep-agg {max,mean}`）教师在 $X$ 位的补集质量（`--route-kl-task-mult 10.0`，仅保留 `gold_mass >= 0.05` 的有效行）；
    3. **`L_shift`**（`--route-shift-weight`）：RecSA Eq. (7) 查询均值偏移护栏；
  - 支持 RecSA 两阶段训练：`--init-backbone-from <ckpt>` 仅加载主干权重保持桥接零初始化，`--freeze-backbone-steps N` 实现纯 Stage-1 冻结主干（零主干梯度显存）或 Stage-1→2 平滑解冻；日志拆分汇报 `mean_cos_q1_q2_X` 与 `mean_cos_q1_q2_R`。

### 2.2 `M1`：零训练紧预算曲线扫描与 `s43` 复现（`~3 GPU-h` — **🔄 `GPU 3–7` 运行中**）
- **任务**：在 `runs/m1_budget_sweep/` 对 `{P2-0a, P2-0d} × {s42, s43}` 扫描一次性 `Top-B` 预算曲线 **`B ∈ {64, 128, 256, 512, 1024}`**（`vt_final` 前 400 题）并补齐 `s43` 的 `A5 (B=128)` 与 `A6 (q_proj 嫁接)` 复现；
- **交付**：直接检验 `B=512` 诱饵稀释假说，并为 `M2` 正式锁死紧预算 **`B*`**（目标：一次性 `Top-B*` 全跳覆盖处于 `~0.50–0.60` 的强检索受限区，暂定 `B* = 128`，即 `0.8%` 上下文，环路拆分为 `64 + 64`）。

### 2.3 `M3` + `data/m2_16k_v2/`：拉丁方双射 `A1 v2` 与全量护栏（`CPU` — **✅ 双阶段独立核验全绿**）
- **解决的全部捷径与漏洞（`R27`）**：修复 v1 `gold_set` 碰撞 bug（`0` 意外背景碰撞）、根除 v1 `100%` 死胡同拓扑捷径、根除 v2.0 hop-0 车道游走捷径（`@opus-verifier #96`）、并根除 v2.1 随机映射合流与 3-hop 后缀捷径（`@verifier #103`）。
- **生成器与拓扑规格（`scripts/data/build_v4_a1_dataset.py`, `tests/test_a1_v2_topology.py` `11/11 PASSED`）**：
  - **训练 & ID 评测（`vt_v2_id_400`）**：`75%` **`symmetric_k44_dag`**（精确 `4×4` 拉丁方双射 `K_{4,4}`，$S_4$ 前缀条件自同构，`0%` 环）+ `25%` **`cross_hop_merge_dag`**（精确 `3×3` 拉丁方双射 `K_{3,3}` + 对称跨跳汇合桥 `m_h` 接 `rels[tgt-1]`，$S_3$ 前缀条件自同构，`0%` 环、`100%` 跨跳汇合）；
  - **严格 OOD 评测（`vt_v2_ood_400`）**：`100%` **`cycles_and_merges`**（`3×3` 拉丁方 `K_{3,3}` + 跨跳桥 `m_0` + 对称环回边 `U_1 -> e_0` 与 `U_h -> c_h -> U_{h-1} + e_0`，`100%` 金标关联环 + `100%` 跨跳汇合，$S_3$ 自同构）；
  - **跳数分布**：`k=2..12` 按 **`30% (k=2..4) : 50% (k=5..8) : 20% (k=9..12)`**，`D_out = 4`（含终点 `e_k`）。
- **全量 `data/m2_16k_v2/` 验收实测（`manifest.json` `training_ready: true`, `SHA256SUMS 10/10 OK`）**：
  - `train.jsonl` `2,400` 行（`300/300` 严格 `7:1` 块，`A1: 1,434 / A2: 126 / A3: 180 / A4: 360 / R1: 150 / R2: 150`，`966` 条非 `A1` 行与 `data/p20_16k_v1/` 逐比特一致）；`1,434` 条拉丁方 `A1 v2` 含 **`5,736` 条 64 对齐分叉链 / `35,840` 跳微块**；
  - **概率游走后验门 4b（全量 `5,736/5,736` 分支无抽样实测）**：`relation_unique = 100%`、`min >= 2 extending decoys = 100%`、`accidental_bg_collisions = 0`；Opus H1 / 条件 1-WL（全局最小等价类 `3`）/ `last1` / `last2` / `last3` / `drop_hop0` / `drop_any_hop` 唯一可解率均 `= 0.0%`；**精确游走后验最大偏差 `max|p - 1/|U_k|| == 0.00e+00`**（严格等于随机机会 `27.08%` ID/train、`33.33%` OOD）；
  - **零污染与兼容核验**：全部 `1,434` 条 `A1 v2` 训练行 vs 全部 8 个评测文件（`19,774,468` 条 13-word shingle）**`0` 重合**；`train_p20_pilot.prepare_row` 兼容检查 **`2,400/2,400 PASS`**；
  - **评测与全量护栏文件齐备**：`eval/{vt_v2_id_400, vt_v2_ood_400, vt_final_800, vt_in_template_400 [vt_topo_ood], musique_16k_256, guardrails_200, guardrails_full_ifeval541 [100 GSM8K + 541 IFEval], guardrails_full_gsm8k1319_ifeval541 [1319 GSM8K + 541 IFEval]}.jsonl`。

### 2.4 `M2`：16K 紧预算四臂生死实验（`~20–26 GPU-h`, `5 × H200` — **待 `M1` 锁 `B*` 后立即启动**）
在 `data/m2_16k_v2/`（`16K`, `240` 步 = `1.0 ep`）与 `M1` 锁定的紧预算 **`B*`**（暂定 `B*=128`，环路 `64+64`，**零 `1e6` 替换注入**，**纯 `T=2`**，`b_h=0` 冻结，`backbone_lr=2.5e-6`，`--per-group-grad-clip`）下运行 **4 臂 × `≥ 3` 独立随机种子**（钢人三件套：`M2-a` + `M2-b` + 全部环路臂零成本同权重断环 `(iii)`）：

| 臂代号 | 配置与训练配方 | 定位 |
|---|---|---|
| **`M2-a`** (`≥3` seeds) | `1R-fullFT@B*`（全量微调，无 q-LoRA，零注入） | **主钢人单轮基线**（消除 `A6` q-LoRA 共适应混杂） |
| **`M2-b`** (`≥3` seeds) | `1R-qLoRA@B*`（`r=207` q-LoRA，零注入） | **锐化钢人单轮基线**（检验 `A5/A6` 紧预算查询锐化） |
| **`M2-c`** (`≥3` seeds) | `Joint Loop-RS@B*/2+B*/2`：`M4 + Free B_q`，`CE_gt + L_route(X) + L_score-KL(self_exact on R) + L_shift` | **单阶段联合路由监督环路臂** |
| **`M2-d`** (`≥3` seeds) | `RecSA 2-Stage Loop-RS@B*/2+B*/2`：`--init-backbone-from M2-a` → Stage-1 冻结主干仅训桥接（`L_route(X) + L_score-KL(R + M2-a deep L15..L31 X) + L_shift`）→ Stage-2 解冻主干联合 `CE_gt` | **RecSA 两阶段热启动环路臂**（先立路由再联合适应） |

---

## 3. `Gate v4.0` 严格量化放行标准与硬性判决树

所有放行与组件锁定检验均在 **`scripts/launch_p20_suite.py`** 中强制编码（经 `tests/test_gate_v4.py` 回归保护），**主评测基准统一为 `vt_final` + `vt_v2_id_400 / vt_v2_ood_400`**（原 `vt_in_template_400` 降格更名为次要 `vt_topo_ood`，仅作 OOD 汇报），全部表格强制并列展示 **`(i) T=2`** 与同权重断环 **`(iii) T=1 Top-B*`**：

| 门禁维度 | `Gate v4.0` 硬性阈值与统计检验 | 替代/废弃的旧规 |
|---|---|---|
| **① 机制门（核心，H1 唯一判据）** | 同一环路臂（`M2-c` 或 `M2-d`）在 `k=5..8` 上同权重断环 **`Δ(i - iii) ≥ +3.0 pp`**（`≥ 3` 种子运行级配对 t 检验 & 种子×题目层级 bootstrap **`p < 0.05`**），**且** union 金标跳覆盖相对恒等对照 **`≥ +5.0 pp`** | 废弃仅凭跨臂 `P2-0a - P2-0d` 归因环路 |
| **② 配方门（净收益）** | **`M2-c/d (i) - max(M2-a, M2-b)`** 在 `k=5..8` 上 **`≥ +3.0 pp`**（`≥ 3` 种子运行级 Welch `p < 0.05`） | 钢人由单一 `1R-qLoRA` 扩为 `max(1R-fullFT, 1R-qLoRA)` |
| **③ 条件门控门** | 条件 `ω` 判别 **`AUROC ≥ 0.70`**（区分“`S_2` 命中新金标跳” vs “未命中”，要求 `≥ 3` 种子齐全，缺失即 `INCOMPLETE`） | **彻底删除**失真的旧判据 ①（`mean(1-ω) ≥ 0.15`） |
| **④ 全量护栏门** | **全量 `541` 题 `IFEval`** 严格相对未微调底座 `Qwen/Qwen3.5-4B` 满足 **`Δ > -2.5 pp`**（`n >= 541`, `≥ 3` 种子，不降级对标微调基线）；`MuSiQue-16K` 仅作非劣效护栏 | 废弃低效力 `n=100` `IFEval` 与把 `MuSiQue-16K` 当机制判据 |
| **⑤ 组件锁定铁律** | 必须 **`≥ 3` 种子/臂 + 运行级检验**，MDE 噪声底硬设 **`≥ 4.0 pp`**；禁止同种子复制或未达 MDE 的简约默认锁 | 撤销 `Flat-LSE` 与 `Folded-R` 单种子锁 |

### 3.1 硬性 GO / CONDITIONAL / PIVOT 判决树（零事后找补）
| `M2` 实测结果 | 正式裁决 | 唯一允许动作 |
|---|---|---|
| **机制 ✅ + 配方 ✅**（且门 ③④ 全过） | **`GO_TO_PHASE_1 (v4.0)`** | 解锁 §4 `M4`（32K/128K `B ≤ 0.8%` + `A1 v2` 24K 池）与 §5 `M6`（`≥64K` `IdxKL`）；论文主张精确限定为“预算受限下的值条件多轮重路由” |
| **机制 ✅ + 配方 ❌** | **`CONDITIONAL_CONTINUE_LONG_CTX`** | 证明机制存在但 `16K` 尚无净收益：仅在 **`64K–128K`** 做一次 3 种子验证；若长上下文下仍无净收益则转向 |
| **机制 ❌**（加路由监督后仍 `Δ(i - iii) ≈ 0`） | **`PIVOT`** | **立刻放弃“值条件重路由”主线，严禁抢救性超参搜索**；转向“预算感知稀疏注意力微调 / 查询锐化”或发表独立因果分析短文（分区恒等断环框架 + 路由梯度真空 + 拉丁方拓扑捷径剖析 + q-LoRA 预算依赖锐化） |

---

## 4. 条件性 `M4`：`Phase 1 (v4.0)` 扩展蓝图（**当前 FROZEN — 仅 `M2` `GO_TO_PHASE_1` 后解锁**）

> 本节所列 ~1,250 GPU-h（`~6.5 节点·天` @ `8 × H200`）全部为**条件性预算**；在 `M2` 放行前严禁启动全量 24K 建库与 8 卡扩训。启动前须由用户授权完成一次仓库基线 `git commit`。

1. **预算与工作点铁律**：在 `32K`（`B ≤ 256`）与 `128K`（`B ≤ 1024`）全程保持预算占比 **`≤ 0.8%` 上下文**；**门 3 同时作用于训练集与评测集**（由训练后的 `1R` 钢人实测），每行记录一次性 `Top-B` 全跳覆盖率元数据，要求覆盖 `≤ 30%` 的检索受限行占 `≥ 60%`。
2. **`24,000` 行 `v4.0` 数据池处方（每 8 步刚性 `7:1` 任务:保持，子桶累计 `≤ 1.0 ep`）**：
   - **`A1 v2`（`~60%` 训练步）**：沿用经双阶段核验的**拉丁方双射生成器**（`K_{4,4}` + `cross_hop_merge K_{3,3}`，`k=2..12` `30/50/20`，概率游走后验偏差 `0.00e+00`，全跳微块直接作 `L_route` 标签），可选叠加自然语言同义改写版 `A1-NL`（5–12 跳）弥合合成与自然域差距；
   - **`A2`（降为 `≤ 5%` 风格保持桶）**：双向净室 `MuSiQue`（`1,250` 行）不再承担机制证据；如需更多自然多跳，可从 `2WikiMultihopQA / HotpotQA` `train` 集做双向 `13-gram` 净室 3–4 跳组合；
   - **`A3`（`~7.5%`）**：真实 GitHub 代码干草堆 + 合成 `2–6` 跳跨文件调用/常量链；
   - **`A4`（`~15%`）** + **`R1`（`6.25%`）** + **`R2`（`6.25%`，无截断 `≤768` tok，严排 `GSM8K/IFEval` 原题）**。
3. **训练与系统升级**：
   - 核心 3–4 臂 × **3 种子** 逐字节同序训练（`Stage 1a 32K + Stage 1b 128K` 连续 WSD，采用 `M2` 胜出路由配方 + `--per-group-grad-clip`，无 `1e6` 替换注入）；
   - `union_attn_fwd/bwd`（反向 CSR 写回）与单流 CUDA-Graph 多轮解码器随 `M4` 落地（详见 [06_systems_and_kernels_spec.md](file://<REPO_ROOT>/agent_notes/06_systems_and_kernels_spec.md) §2.2–2.3）。

---

## 5. 条件性 `M6`：`≥ 64K` `IdxKL` 系统附属轨（**当前 FROZEN — 16K 主线停用**）

针对 `Gate P2-0` 中 `IdxKL` 16K 端到端掉 `-11.5 pp`、128K 非平铺跌至 `ρ1=0.449 / ρ2=0.226` 与 `τ` 几乎未动（`0.926–0.996`）的失败，重新设计 `M6` 仅服务于 `≥ 64K` 系统帕累托实验：
1. **先单轮后双轮**：先仅蒸馏一次性 `Top-B`（round-1）教师分布；**仅当教师自身 `Jaccard(S1, S2) ≤ 0.70`**（确认第 2 轮查询已真正转向而非退化为首轮尾部排序）后，才启动第 2 轮蒸馏；
2. **规模与参数化**：`≥ 1,000` 步，`≥ 50%` 序列为 `64K–128K` **非平铺**样本（探针强制 `assert_no_duplicate_windows`）；温度改为 `log τ` 参数化并单独设 `lr = 1e-2`；损失升级为 Top-k 限制 KL + Top-64 排序 margin 项；
3. **硬性放行门**：`16K` 端到端 `Δ ≥ -1.0 pp`、`128K` 非平铺 **`ρ1 ≥ 0.80`**、`128K` 金标全覆盖率相对 exact-QK 差 `≤ 3.0 pp`。

---

## 6. 条件性终局评测口径（仅 `M2` 放行后执行）

1. **Table 1a（跳数前沿压测）**：`VT-v2 ID / OOD`、`VT-final`（`k=2..12`）、`D4` 三语序、汇合图，**所有臂强制并列汇报 `(i) T=2` 与同权重断环 `(iii) T=1 Top-B`**，`k*` 增益**仅计 `(i) - (iii)` 部分**（Holm 多重比较校正）。
2. **Table 2 左（非劣效护栏）**：完整 `2,417` 题 `MuSiQue-Long Dev` 与 `600` 题 `LongBench v1` 正式定位为**非劣效护栏**（机制证据仅来自预算受限的 `VT-v2`、`BABILong` 与 `64K–128K` 长上下文）。
3. **Table 2 右（严格零样本 OOD）**：官方原版模板 `BABILong qa2–qa5` 与 `LongBench v2`（`503` 题 `--no-cot`，`99.6%` 落入 `1024` 盲尾窗），对比 `1R-fullFT`、`1R-qLoRA`、`Quest`、`InfLLM`、`MoBA`、`Locked-2R`、`Dense+qLoRA`。
4. **Table 1b & 3（全量预注册非劣效护栏）**：`RULER-13`、`PG-19`、`IFEval` 全量 `541` 题、`GSM8K` 全量 `1,319` 题及双类泄漏审计（严格对标未微调底座 `> -2.5 pp`）。
5. **Fig 5 & Fig 6（延迟帕累托与 `T`-缩放）**：Fig 5 并列汇报单次冷启动与长文档 KV 预缓存多问追问 / `Batch=16` 吞吐帕累托；**Fig 6（`T=3/4` 外推）与 `4L-Loop` 帕累托仅在 `M2` 证明 `Δ(i - iii) > 0` 后恢复**，且任何 `T > 2` 增益必须与**总预算匹配的同权重一次性 `Top-ΣB`** 严格对照。

---

## 7. 当前实时执行态（2026-12-06）
- **✅ 已完成并通过独立双阶段核验**：`M0`（`tests/test_gate_v4.py` `16/16 PASSED`）、`M3`（`tests/test_a1_v2_topology.py` `11/11 PASSED` + `data/v4_a1_pilot/`）与完整 `M2` 数据集 `data/m2_16k_v2/`（`10/10` `SHA256SUMS OK`，`5,736` 分支 `0.00e+00` 后验偏差，`0` 13-word 重合，`2,400/2,400` 训练器兼容通过）。
- **🔄 进行中**：`M1` 紧预算扫描正在 `gpu-node-A` `GPUs 3–7` 运行；完成后立即补齐 `eval_p20_pilot.py`（条件 `ω` AUROC + 断环 `(iii)` 集成）并按锁定 `B*` 启动 `M2` 四臂生死实验。
