# 06. H200 系统与内核工程规范（Systems & Triton Kernel Specification — `v1.2-prog` / `P2 v4.0`）

> 经两轮 `claude-opus-5-5 (xhigh)` 审计（[claude_04_systems_and_kernels.md](reviews/claude_04_systems_and_kernels.md)、[claude_opus55_p2_master_plan_review.md](reviews/claude_opus55_p2_master_plan_review.md)、[claude_opus55_xhigh_p20_results_and_plan_review.md](reviews/claude_opus55_xhigh_p20_results_and_plan_review.md)）与 `Gate P2-0` 9 组 `5 × H200` 实跑校准：**`16K` 主线（含 `M2`）统一采用精确分块因果 `prob_max`**；`IdxKL` 正式推迟至 `≥ 64K` 系统附属轨 `M6`；自定义 `union_attn` 与 CUDA-Graph 解码器待 `M2` `GO_TO_PHASE_1` 后再投入工程落地。

## 1. 核心显存盘点、`FSDP2` 实测边界与 `v4.0` 训练卫生（NVIDIA H200 SXM, 141GB HBM3e）

1. **严禁物化 `O(N^2)` 中间张量**：
   - 单层稠密注意力 `[1, 16, N, N]` BF16：`32K` `34.4 GiB`、`128K` `550 GiB`（直接 OOM）；
   - 词表输出 logits（`vocab=248,320`）FP32：`32K` `32 GiB`、`128K` `130 GiB` $\implies$ **强制使用 `2K` 词元分块交叉熵（Chunked CE，峰值 `< 2 GiB`）**；
   - **查询分块因果 `exact_qk` 打分器（16K 主路径 & `M6` Teacher）**：采用 **BF16 输入、FP32 累加**的分块在线因果 `logsumexp` 与组内 `prob_max` 核（保留 `_compute_exact_qk_block_scores` 作为小序列 FP32 参考单测），每次切 `256` 个查询位置，单层瞬时工作显存：**`16K ~0.4 GiB / 32K ~0.8 GiB / 128K ~3.2 GiB`**。
2. **`64` 对齐纯函数式逐层状态分叉与 `Gate P2-0` 实测显存**：
   - 给定多问分支的盲尾窗起点 $s_k = \text{align4\_floor}(\max(68, N_{\text{prompt},k} - 1024))$，统一取分叉边界 **`s_fork = align64_floor(min_k s_k)`（对齐 `fla` 64-tok chunk 边界，实测 BF16 分叉输出与整序列误差 `0.0` 逐位相等）**；
   - **严禁借道 HF `DynamicCache`**（其 `copy_` 原位改写会导致 `backward()` 报错）：24 层 GDN 分支卷积输入显式拼接**前缀卷积前的 `mixed_qkv[..., -3:]`** 做 valid 卷积，递归初态传入 `final_state.expand(K, ...)`；8 层 `LoopAttention` 对每支 `[doc[s_fork:], Q_k, A_k]`（`M <= 1152`，其中 `[s_fork, s_k)` 设 `keep_mask=False` 跑 `T=1`）按虚拟拼接 KV `[prefix; branch_k]` 与逻辑位置 `q_pos = s_fork + j` 计算分区与因果掩码；**`Gate P2-0` 实测 `5 × H200` `FSDP2` 16K 训练峰值仅 `~49–50 GiB/卡`（`0` OOM）**，预计 `128K ~56 GiB`（零 Context Parallel）。
   - **选块索引类型与缓存**：前向选出的微块索引必须经 `save_for_backward` 传给反向（严禁重算 `Top-K` 引发 1-ULP 翻转）；`N_k <= 131,072` 用 `uint16`，**`N_k >= 256K`（含生成词元可超 `65,536` 块）强制用 `int32` 防溢出**。
   - **24 层 GDN 卷积说明**：实测无 `causal_conv1d` 时 `fla` chunk 核心算子仍正常激活（仅 4-tap 卷积回退 `F.conv1d`）；分叉分支的短序列 valid 卷积直接走纯函数式张量路径。
3. **`v4.0` 梯度裁剪、遥测与复现工程卫生（已落地并通过 `tests/test_gate_v4.py` `16/16`）**：
   - **分组梯度裁剪（`--per-group-grad-clip`, `R31`）**：`Gate P2-0` 实测全局梯度范数 `25/25` 步在 `1.0` 触发裁剪（中位 `111–137`，范围 `7–380`），归因查明系 24 层 `GatedDeltaNet` 占 `70–80%` `||g||_2^2`（`loop_bridge < 0.1%`）。启用 `--per-group-grad-clip` 后对 `backbone` 与 `loop_bridge` 各自独立 `clip_grad_norm_(..., 1.0)`（兼容 FSDP2/DTensor 并记录 `clip_bucket_norms`），防止 GDN 范数摆动压扁桥接路由梯度；
   - **奇数步长遥测（`stride | 1`）与位置分离余弦**：修复 `LayerTelemetryBuffer.record_lse` 原 `stride=16` 与 `H_q=16` 同余导致的 Head-0 混叠采样 bug；同时拆分汇报任务答位 `mean_cos_q1_q2_X` 与非答位 `mean_cos_q1_q2_R`；
   - **非平铺 128K 探针强断言**：`run_rho2_probe` 强制执行 `assert_no_duplicate_windows`，杜绝 `Gate P2-0` 旧 smoke 用 8× 平铺单行导致 `ρ1/ρ2` 虚高 `+0.15/+0.09` 的失真；
   - **统一复现元数据（`src/utils/repro_meta.py`）**：修正子进程 `conda_env` 继承 `"base"` 的缺陷（自动识别为 `"loopattn"`），并对 `src/` 与 `scripts/` 计算 `code_sha256` 写入全部 `summary.json` / `manifest.json`（Phase 1 前由用户授权做基线 git 提交）。

---

## 2. 条件性内核与系统轨规划（仅 `M2` 放行后投入落地）

### 2.1 `≥ 64K` 系统附属轨 `M6`：两遍在线分块 KL 蒸馏内核（`idx_kl_fwd/bwd`，**16K 主线已停用**）
- **`Gate P2-0` 实证退化归档（`R30`）**：`idxkl_smoke`（200 步 @ 16K）在留出 `VT-final 16K` 端到端暴跌 **`-11.5 pp [-17.7, -5.4]`**（`exact 0.505` vs `indexer 0.390`，选块 Jaccard `0.421`），非平铺 `PG19-val 128K` 崩至 **`ρ1=0.449 / ρ2=0.226`**（深层 `L31` 仅 `0.286/0.137`），温度 `τ ∈ [0.926, 0.996]` 几乎未动。
- **`M6` 重设规格（仅在 `M2` `GO_TO_PHASE_1` 后启动）**：① 先以 `≥ 1,000` 步、`≥ 50%` 非平铺 `64K–128K` 序列蒸馏**单轮 `Top-B`（round-1）**，采用 `log τ` 参数化（独立 `lr = 1e-2`）+ Top-k 限制 KL + Top-64 排序 margin 项；② 仅当教师第 2 轮查询真正换向（`Jaccard(S1, S2) ≤ 0.70`）后，才启用第 2 轮蒸馏；③ 放行门：`16K` 端到端 `Δ ≥ -1.0 pp`、`128K` 非平铺 `ρ1 ≥ 0.80`、金标全覆盖差 `≤ 3 pp`。
- **源码对齐在线内核（显存严格 $O(N)$）**：学生打分严格对齐 [loop_attention.py](../src/models/loop_attention.py) 的 $I_{g,i,b}^{(t)} = \frac{\tau_t}{\sqrt{d_I}|\mathcal{M}_g|} \sum_{m \in \mathcal{M}_g} \langle q_{t,m,i}^I, \bar{k}_b^I \rangle$（无 `relu` 门控）。第 $t \ge 2$ 轮教师分布严格在互斥补集 $\mathcal{C}_{\text{avail}}^{(t)}(i) = \mathcal{C}(i) \setminus \bigcup_{\tau < t} S_\tau^*$ 上局部重归一未归一化 `prob_max` 块分 $\bar{a}_b$：
  $$Z = \sum_{b \in \mathcal{C}_{\text{avail}}} \bar{a}_b, \quad A = \sum_{b \in \mathcal{C}_{\text{avail}}} \bar{a}_b \ln \bar{a}_b, \quad C = \sum_{b \in \mathcal{C}_{\text{avail}}} \bar{a}_b I_b \implies \mathcal{L}_{\text{KL}} = \frac{A}{Z} - \ln Z - \frac{C}{Z} + \text{LSE}_{\mathcal{C}_{\text{avail}}}(I)$$
  - **Kernel A（前向在线统计）**：同组查询头堆叠（`BM=32×4=128`, `BN=64`, SMEM `184 KB`），在线统计 $Z, \text{LSE}_I, \mathcal{L}_{\text{KL}}$；对 $|\mathcal{C}_{\text{avail}}(i)| = 0$（如 $i < 71$）的空行强置损失为 `0` 防 `NaN`。
  - **Kernel B（反向梯度）**：重算 $c_{i,b} = \text{softmax}_{\mathcal{C}_{\text{avail}}}(I)_{i,b} - \bar{a}_{i,b}/Z_i$，行内归约 $dQ^I, d\tau_t$，CTA 内归约后以 FP32 `atomic_add` 累加 $d\bar{K}^I$。

### 2.2 文档前缀 `T=1` 稀疏训练与 Prefill 内核（`union_attn_fwd/bwd` + 反向 CSR 写回，**条件性 `M4` 落地**）
- **`FlexAttention` 的诚实定位**：在 `r_block = 4` 离散选块下，`32` 个相邻查询的选块并集几乎必覆盖每个 `128`-tok KV Tile（整块跳过概率 `< 10^{-3}`），故 `FlexAttention` 实际耗时约为稠密 FA3 的 `1.3–1.5×`，**仅用于 `Gate P2-0` 小规模精确运行与正确性参照，不承担加速职责**。
- **`union_attn_fwd`（前向并集 Tile）**：将 `16 相邻查询 × 4 GQA 头 = 64 行` 拼入单 `wgmma` Tile（`BN=64`, SMEM `160 KB`），基数排序构造升序并集微块 `UIDX` 与 `16-bit UMASK`，合并加载后寄存器内掩码；同时在主机/设备轻量构建 **KV 微块 → 命中查询 Tile 列表的反向 CSR 索引表**（`128K` 单层 `< 16 MiB`），连同 `UIDX` 一并由 `save_for_backward` 缓存。
- **`union_attn_bwd`（双遍无争用反向核）**：① Q-major 遍：沿查询 Tile 并集计算 `dQ`（零原子写）；② **KV-major 反向 CSR 遍**：每个 CTA 独占一段 KV 微块，顺着反向 CSR 遍历命中它的查询 Tile 在寄存器内累加 `dK, dV` 后一次性写回 HBM，彻底根除热点微块（如文档首段高频实体）上的全局 FP32 `atomic_add` 争用。

### 2.3 单流 CUDA-Graphed 多轮解码器与诚实延迟模型（**条件性 `M4/M6` 落地**）
- **BF16 索引缓存与统一 `1024` 盲尾窗**：压缩块键 `k_blocks_I` 统一存为 **BF16**（`128K, Batch=1` 下单层仅 `8.0 MiB`，8 层合计 `64.0 MiB`；局部窗内未满块永不进入 $\mathcal{C}(i)$，无需余块重池化）。所有训练与推理输入统一执行确定性盲尾窗切分 $s = \text{align4\_floor}(\max(68, N_{\text{prompt}} - 1024))$（实测将 `LongBench v2` 长选项题的问题被切率从 `384` 尾窗的 `9.74%` 压至 `0.40%`）。
- **诚实解码延迟预期（H200，`128K`）**：每全局层第 2 轮含串行依赖小核链（桥接投影 → 索引扫描 → Top-K → Gather 注意力与 LSE 归并），受 GPU 单核最小执行时延（`~5–8 µs/kernel`）物理下界约束，`Batch=1` 单步解码相对 `1-round QSA (2.07 ms)` 如实预计增加 **`+20%–35%`（`~2.5–2.8 ms`）**；在 `Batch=16` 或**长文档 KV 预缓存后多问连续追问**场景下，单步解码较稠密基线快 **`~5×`**，且免除 `Short-CoT` 反复生成中间词元导致的十余次 `8.5 GB` 全模型权重搬运。
- **训推几何门禁**：鉴于 Prefill（GDN chunk 核）与 Decode（GDN recurrent 核）存在天然 BF16 舍入差，门禁定义为：**相同前缀下训练/预填充与解码选块集合 `Jaccard ≥ 0.98`，且金标支撑微块保留率差异 `≤ 0.5 pp`**。
