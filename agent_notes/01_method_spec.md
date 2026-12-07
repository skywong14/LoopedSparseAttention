# 01. 方法与数学规范（Method & Mathematical Specification — `v1.2-prog` / `P2 v4.0`）

> **版本对齐说明（`v3.2` → `v4.0 Causal Follow-Up M2 Launch-Ready`）**：保留经实证零 bug 验证的 `v1.2-prog` 分区 Softmax 恒等骨架（在真实 32L `Qwen3.5-4B` 上 `399/400` 逐预测等价）、单次主投影不变量、`64` 对齐纯函数式状态分叉与因果 `prob_max` 组块路由；针对 `Gate P2-0` Wave 1+2 实证暴露的**路由梯度真空（`R25`）**、**`b_h` 停滞（`|b_h| <= 0.22`）**与 **`Folded-R` `W_Qq` 谱放大退化（`R29`）**，新增三项 `v4.0` 修订：① `M2` 主臂锁定 **`M4 + Free B_q`**（撤销 `Folded-R` 默认锁），纯 `T=2` 下**冻结 `b_h = 0.0`（Flat）**且零 `1e6` 替换注入（递进 `b_h` 降作 `T >= 3` 恢复后的附录消融）；② 新增**零主干梯度泄漏的分离桥接路由监督**（`L_route(X)` + RecSA `Score-Side L_score-KL` + `L_shift`，显式禁用隐状态余弦一致性 KD）与 `--per-group-grad-clip`；③ `BlockIndexer`（`IdxKL`）推迟至 `>= 64K` 系统附属轨 `M6`，`16K` 主线统一使用分块因果 `prob_max`。

---

## 1. 算子设计不变量

给定因果序列隐状态输入 $H^{(0)} \in \mathbb{R}^{N \times d}$，单层 **LoopAttention (`v1.2-prog`)** 满足：
1. **单份冻结 KV 与索引缓存**：当前层的键 $K$、值 $V$（及 `M6` 系统轨中的压缩索引键 $\bar{K}^{\text{idx}}$）**仅由层输入 $H^{(0)}$ 计算一次并缓存**，在全部 $T$ 轮间完全冻结。
2. **任意轮数与预算比下的分区精确归并恒等性（兼作零成本断环对照 `(iii)`）**：在初始点（$B_q=0, B_I=0, \boldsymbol{\lambda}=\mathbf{1}, \boldsymbol{b}=\mathbf{0}, \boldsymbol{\gamma}=\mathbf{0}$）上，任意 $T \ge 2$ 轮互斥读取 $(B_1 + \dots + B_T = B_{\text{rem}})$ 在数学上**逐位等价于单轮一次性读取 $\text{Top-}B_{\text{rem}}$**，且第 0 步 $\nabla_{B_q} \ne 0$。该恒等性在推理时直接提供零训练成本的同权重断环基线 `(iii)`（`T=1 Top-B`），实测在 32L 模型上与 `(ii-b)` 恒等配置 `399/400` 逐预测一致。
3. **单次主干重投影**：全层无论跑 $T=1$ 还是 $T \ge 2$，重型矩阵 $W_Q, W_K, W_V, W_O$ **均只执行 1 次**。
4. **零串味训练-推理一致非对称执行**：文档前缀 $[0, s)$ 直接走单轮预算 $B_{\text{rem}}$（`T=1`）；问题与生成后缀 $[s, N)$ 走多轮互斥重路由（`T >= 2`）；多问打包训练通过**`64` 对齐纯函数式逐层 `(h_prefix, h_branches)` 状态分叉**保证 24 层 GDN 与 8 层全局层均与单题推理逐算子等价。

---

## 2. 逐张量前向方程（`Qwen3.5-4B` 真实维度标注）

核实自 `Qwen/Qwen3.5-4B`（$d = 2560, H_q = 16, H_{kv} = 4, G = 4, d_h = 256, r_{\text{block}} = 4$）：
- 原生归一化为零中心 `Qwen3_5RMSNorm`：$x \mapsto \frac{x}{\text{rms}(x)} \odot (\mathbf{1} + w)$；无参归一化记为 $\text{nrm}(v) = v / \sqrt{\text{mean}(v^2) + \epsilon}$；
- `q_proj` 输出 `8192` 维按 `(16, 512)` 逐头交错排列，沿末维 `chunk(2, dim=-1)` 拆出 $\tilde{q}_1 \in \mathbb{R}^{16 \times 256}$ 与输出门控 logit $z_1 \in \mathbb{R}^{16 \times 256}$；
- `Partial MRoPE`（`[11, 11, 10]`, `rope_theta = 1e7`）：仅旋转每头前 **64 维**（后 192 维为 NoPE）。

### Step 1：单次主投影、因果 `prob_max` 块打分与第 1 轮稀疏读取（预算 $B_1$）
对位置 $i \in \{0, \dots, N-1\}$：
$$
u_0 = \text{RMSNorm}_{\text{in}}(h_0), \qquad [\tilde{q}_1,\; z_1] = \text{Split}_{16 \times (256+256)}(W_Q u_0)
$$
$$
k = \text{PRoPE}_{64}\big(\text{RMSNorm}_k(W_K u_0)\big), \quad v = W_V u_0, \quad q_1 = \text{PRoPE}_{64}\big(\text{RMSNorm}_q(\tilde{q}_1)\big)
$$
设按 `r = 4` 对齐的固定集 $\mathcal{F}(i)$（含 $\mathcal{S}_{\text{sink}} = \{0,1,2,3\}$ 与对齐局部滑窗，故有效条目数 $|\mathcal{F}(i)| \in [68, 71]$，$i \ge 71$），合法远程候选微块集合为：
$$
\mathcal{C}(i) = \Big\{ b \in \mathbb{N} \;\Big|\; b \ge \lceil n_{\text{sink}} / r \rceil \;\land\; (b+1)r - 1 \le i - w_{\text{local}} \Big\}
$$
**因果 `prob_max` 精确教师打分（Stage 1 & Stage 2 Teacher）**：对每头 $h \in \mathcal{H}_g$，**严格在因果合法键集 $\{j \le i\}$ 上**计算行对数配分函数 $\text{LSE}_{h}(i) = \ln \sum_{j \le i} \exp(s_{h,i,j})$，再求组内概率和的微块最大值：
$$
\bar{a}_{g, i, b}^{(t)} = \max_{j \in \text{Expand}(b)} \sum_{h \in \mathcal{H}_g} \exp\!\big(s_{h, i, j}^{(t)} - \text{LSE}_{h}^{(t)}(i)\big)
$$
选出 $S_{1,g} = \text{TopK}_{B_1/r}\big(I^{(1)}_g \mid \mathcal{C}(i)\big)$（破并列键：`(score_fp32, -block_id)`），计算未门控头输出 $a_1$ 与逐头 $\ell_1$：
$$
(a_1,\; \ell_1) = \text{AttnLSE}\big(q_1;\; \mathcal{F}(i) \sqcup \text{Expand}(S_1)\big), \qquad \tilde{\ell}_{\text{acc}}^{(1)} = \ell_1
$$

### Step 2：联合低秩桥接与归一化索引器查询更新
对轮次 $t \in \{2, \dots, T\}$（记 $r_{\text{idx}} = t - 1$，运行输出 $o^{(1)} = a_1$）：
$$
x^{(t)} = \big[\,\text{flatten}\big(\text{nrm}_H(o^{(t-1)})\big) \;;\; \text{nrm}(u_0)\,\big] \in \mathbb{R}^{4096 + 2560 = 6656}, \qquad c^{(t-1)} = A x^{(t)} \in \mathbb{R}^{r_{\text{bridge}}}
$$
*（注：`M5_headonly` 消融直接将 $A$ 定义为 $r_{\text{bridge}} \times 4096$ 仅读 $\text{nrm}_H(o^{(t-1)})$，物理省去 $2560$ 列参数。）*
更新主查询与带归一化及可学双温度 $(\tau_1, \tau_{\ge 2})$（第 $t \ge 2$ 轮共享 $\tau_{\ge 2}$ 以保证 $T=4$ 零样本外推温度已训练，初值均为 `1.0`）的 `BlockIndexer` 查询：
$$
\tilde{q}_{t, h} = \lambda_h \tilde{q}_{1, h} + \text{rms}(\tilde{q}_{1, h}) \cdot (B_q c^{(t-1)})_h, \qquad q_t = \text{PRoPE}_{64}\big(\text{RMSNorm}_q(\tilde{q}_t)\big)
$$
$$
\tilde{q}_{t, m}^{I} = \tilde{q}_{1, m}^{I} + \text{rms}(\tilde{q}_{1, m}^{I}) \cdot \big(B_I\,\text{sg}(c^{(t-1)})\big)_m, \qquad q_{t, m}^{I} = \text{PRoPE}_{64}\big(\text{nrm}(\tilde{q}_{t, m}^{I})\big)
$$
$$
I_{g, i, b}^{(t)} = \frac{\tau_{\min(t, 2)}}{\sqrt{d_I} \, |\mathcal{M}_g|} \sum_{m \in \mathcal{M}_g} \langle q_{t, m, i}^{I},\; \bar{k}_{b}^{I} \rangle
$$
*（注：第 1 轮索引器同样对 $\tilde{q}_{1,m}^I$ 施加无参 `nrm` 并乘以 $\tau_1$，消除轮间查询范数漂移。）*

### Step 3：互斥候选集读取与分区 LSE 归并（$\gamma_h \equiv 0$；`M2` 冻结 $b_h \equiv 0$）
在互斥补集 $\mathcal{C}(i) \setminus \bigcup_{\tau < t} S_{\tau, g}$ 上选出 $S_{t, g}$（预算 $B_t$），**仅在 $\text{Expand}(S_t)$ 上**计算 $(a_t, \ell_t)$（不重读 $\mathcal{F}(i)$）：
$$
\tilde{\ell}_{t, h} = \ell_{t, h} + (t - 1) b_h \qquad (\text{M2 纯 } T=2 \text{ 冻结 } b_h \equiv 0)
$$
$$
\omega_h^{(t)} = \sigma\!\big(\tilde{\ell}_{\text{acc}, h}^{(t-1)} - \tilde{\ell}_{t, h}\big), \qquad o_h^{(t)} = \omega_h^{(t)} o_h^{(t-1)} + \big(1 - \omega_h^{(t)}\big) a_{t, h}, \qquad \tilde{\ell}_{\text{acc}, h}^{(t)} = \text{logaddexp}\!\big(\tilde{\ell}_{\text{acc}, h}^{(t-1)},\; \tilde{\ell}_{t, h}\big)
$$
最终复用第 1 轮输出门控 $z_1$ 并单次通过 $W_O$：
$$
h_{\text{out}} = h_0 + W_O\big(\sigma(z_1) \odot o^{(T)}\big)
$$

**实测数学性质与 `Gate P2-0` 修订**：
1. **任意轮数与预算切分恒等性**：在初始点（$\boldsymbol{b}=\mathbf{0}, B_q=0$）下，任意非均匀切分输出与单轮 `Top-ΣB` 相对误差仅 `1.2e-7`，分轮切分差异 `5.6e-7`；在真实 32L `Qwen3.5-4B` 训练权重上，`B_q=0, b_h=0` 与 `T=1 Top-B` 达成 `399/400` 逐预测一致（`Jaccard=0.988`）；
2. **为何主臂剔除 $\gamma_h \ln n_t$**：实测在 80% 的 `T=2` 步中 $\partial\mathcal{L}/\partial\gamma_h$ 与 $\partial\mathcal{L}/\partial b_h$ 严格共线，Adam 会令 $\gamma_h$ 与 $b_h$ 同速盲目漂移并在 `T=3` 引入 `+0.89 nat`（`32.8%`）偏差；故主臂锁死 $\gamma_h \equiv 0$；
3. **为何 `M2` 冻结 $b_h \equiv 0$（Flat）**：`Gate P2-0` 实证显示在纯 `T=2` 上 `Progressive` 与 `Flat` 数学等价，且即便 `lr=5e-3` 下 `|b_h| <= 0.22`；故 `M2` 统一冻结 `b_h = 0.0`（`requires_grad=False`，配 `--disable-t3-mix`），把 $b_h$ 与 `Progressive` 降作 `M2` 通过后恢复 `T >= 3` 时的附录消融。

---

## 3. 精确参数账本、初始化与学习率规范（`Qwen3.5-4B`，8 个全局层）

| 模块 / 参数 | 单层形状 ($r_{\text{bridge}}=128$) | 8 层总参数量（占比） | 初值 | Weight Decay | 推荐峰值 LR (`v4.0`) |
|---|---|---:|---|---|---|
| 主桥接 $A$ (`M4` 主臂 / `M5` 暂缓) | `128 × 6656` / `128 × 4096` | `6.82M` / `4.19M` | $\mathcal{N}(0, 1/\text{in\_dim})$ | `0.01` | `5.0e-5` |
| 查询映射 $B_q$ (Free 主臂 / Folded-R 已撤销*) | `4096 × 128` / `2560 × 128` | `4.19M` / `2.62M` | **`0`** | `0.01` | `1.5e-4` |
| 标量组 $(\boldsymbol{\lambda}, \boldsymbol{b})$ | `16 + 16 = 32` | `256` (`<0.0001%`) | `(1, 0)` | **`0.0`** | `λ`: `5.0e-3`；**`b`: `M2` 冻结为 `0`** |
| **主干（8L 全局 + 24L GDN）** | 全量微调（`backbone_lr` 已锁死） | `~4.2B` | 预训练权重 | **`0.0`** | **`2.5e-6`（已锁定）** |
| **主臂新增小计 (`M4 + Free B_q`)** | **`+11.01M` (`0.26%`, 等参 `q-LoRA r=207`)** | `M5`: `+8.39M` (暂缓) | — | — | — |
| `BlockIndexer`（**推迟至 `≥64K` `M6`**） | `2560×1024 + 2560×128 + 128×1024 + 2` | **`+24.64M`** (`0.58%`) | 标准线性 + $B_I=0, \log\tau=0$ | `0.0` | `M6`: `1e-3`（`log τ` `1e-2`） |

> \* **`Folded-R` 谱放大警示（`R29`，`P2-0c` 实证撤销）**：预训练 `W_Qq` 的最大奇异值高达 `σ_max(W_Qq) = 4.4–6.3`。直接将未缩放的 `P`（`lr=1.5e-4`, `||P||_F = 0.82–1.07`）乘以未 detach 的 `W_Qq` 会把等效更新放大到 `||W_Qq P||_F = 1.59–3.32`（`L23` 达 `P2-0a` 的 `2.64×`），导致 `loss = 0.771` 垫底、`L11/23` `1-ω` 坍塌至 `0.06–0.07`、`CLEAN k=5..8` 跌至 `44.8%`。`v4.0` 正式撤销 `Folded-R` 默认锁，主臂坚持 **Free `B_q`**（未来若重测 `Folded-R`，必须显式 `detach(W_Qq)` 并按 `1/σ_max(W_Qq)` 缩放）。

---

## 4. `v4.0` 零泄漏桥接路由监督与 RecSA 分数侧蒸馏（`M2` 训练目标）

为根治 `Gate P2-0` 暴露的 CE-only **路由梯度真空（`R25`）**，同时吸收 **RecSA（`arXiv:2611.07232`, `03_design.tex` §3.3–3.4）** 实证经验，主干与桥接在 `M2` 实行严格解耦的双路目标（实现于 `scripts/train_p20_pilot.py`，经 `tests/test_gate_v4.py` `16/16` 验证）：

### 4.1 主干目标（严禁隐状态余弦一致性 KD）
- **部署稀疏路径交叉熵 `CE_gt`**：主干沿真实稀疏读取路径（零 `1e6` 替换注入）优化语言建模交叉熵（`backbone_lr = 2.5e-6`，刚性 `7:1` 任务:保持配比）；
- **显式拒绝的负例方案**：不引入隐状态余弦一致性 KD（RecSA `R1 P1/P4/P5` 已证伪其剂量依赖有害），亦不引入教师封顶输出 logit KD。

### 4.2 零主干泄漏的分离桥接潜变量契约（`c_route`）
所有路由辅助损失仅通过**完全分离的路由查询 $q_2^{\text{route}}$** 计算（即使在 `Step >= 1`、`B_q std = 0.15` 且 `CE = 0` 时，单测实锤 **0 个非桥接参数**收到路由梯度）：
$$
c_{\text{route}} = A\,\big[\,\text{flatten}\big(\text{nrm}_H(\text{sg}(o^{(1)}))\big) \;;\; \text{nrm}(\text{sg}(u_0))\,\big]
$$
$$
\tilde{q}_{2,h}^{\text{route}} = \lambda_h\,\text{sg}(\tilde{q}_{1,h}) + \text{sg}\big(\text{rms}(\tilde{q}_{1,h})\big)\cdot (B_q c_{\text{route}})_h, \qquad q_2^{\text{route}} = \text{PRoPE}_{64}\!\Big(\text{RMSNorm}_q\big(\tilde{q}_2^{\text{route}};\,\text{sg}(w_q)\big)\Big)
$$
利用 $\text{sg}(K)$ 在互斥补集 $\mathcal{C}_{\text{avail}}(i) = \mathcal{C}(i) \setminus S_1(i)$ 上计算第 2 轮精确组块路由分 $s_2(i, b)$（单次 `_AttachAuxLoss` 挂接于 activation checkpoint / FSDP2 作用域内）。

### 4.3 三项桥接路由损失与零冲突规则
1. **答案位金标路由损失 $\mathcal{L}_{\text{route}}(X)$（`--route-loss-weight`, 默认 `0.2`）**：仅作用于有金标微块标注的任务答案/尾查询位 $X$（`A1/A2/A3` 桶），令未在首轮命中的金标缺口 $G_{\text{miss}}(i) = G_{\text{gold}}(i) \setminus S_1(i)$ 在补集 Softmax 下获得最大质量（FP32 计算）：
   $$
   \mathcal{L}_{\text{route}}(X) = \frac{1}{|X^+|} \sum_{i \in X^+} \Big(\text{LSE}_{b \in \mathcal{C}_{\text{avail}}(i)}\big(s_2(i, b)\big) - \text{LSE}_{b \in G_{\text{miss}}(i)}\big(s_2(i, b)\big)\Big)
   $$
   金标微块**严禁**再通过 `+1e6` 强制替换进 $S_t$，仅作 $\mathcal{L}_{\text{route}}$ 的可导标签。
2. **分数侧补集 KL 蒸馏 $\mathcal{L}_{\text{score-KL}}$（`--route-kl-weight`）**：在补集 $\mathcal{C}_{\text{avail}}(i)$ 上最小化教师归一化块质量分布 $y^{\text{tea}}$ 与学生 $s_2$ 的精确 FP32 KL（补集总质量 `< 1e-4` 的行自动跳过防 `NaN`），遵循**严格零冲突规则**：
   - **`--route-kl-teacher=self_exact`**：**仅作用于随机采样的非答位 $R$**（`q_abs >= 256` 且落在 $X$ 外，覆盖含 `R1/R2` 在内的全部桶，带 `lp < branch_valid_len` 越界防护），**严格排除 $X$**，杜绝 `self_exact` 在答案位与 $\mathcal{L}_{\text{route}}$ 拔河；
   - **`--route-kl-teacher=teacher_ckpt`（如冻结的 `M2-a`）**：冻结教师无梯度预扫描提供同层 $R$ 位分布，并按 `--route-kl-task-mult`（默认 `10.0`）叠加深层（`L15..L31`, `--route-kl-deep-agg {max,mean}`）教师在 $X$ 位的补集质量，**仅保留教师在 $G_{\text{miss}}$ 上总质量 `>= 0.05` 的有效行**。
3. **查询偏移防漂移护栏 $\mathcal{L}_{\text{shift}}$（`--route-shift-weight`, RecSA Eq. 7）**：对 RoPE 前、`q_norm` 后的路由查询增量 $\delta_q = \hat{q}_2^{\text{route}} - \text{sg}(\hat{q}_1)$ 惩罚跨位置均值漂移（防桥接器退化为常数偏置）：
   $$
   \mathcal{L}_{\text{shift}} = \frac{\big\|\frac{1}{|Q|}\sum_{i \in Q} \delta_{q, i}\big\|_2^2}{\frac{1}{|Q|}\sum_{i \in Q} \|\text{sg}(\hat{q}_{1, i})\|_2^2 + \epsilon}
   $$
4. **分组梯度裁剪与位置分离遥测**：启用 **`--per-group-grad-clip`** 分别裁剪 `backbone` 与 `loop_bridge`（`{bridge_A, bridge_Bq, scalars}`），彻底避免 24 层 GDN 的 `7–380×` 梯度范数波动压扁桥接更新；训练日志同步区分汇报 `mean_cos_q1_q2_X`（任务答位）与 `mean_cos_q1_q2_R`（非答位）。

---

## 5. `2026-12-07` 实证修订、已证伪变体与数值边界（Post-Opus `v2` Causal Audit）

经 Clean `v2` 单变量 A/B 与 Claude Opus 5.5 (`xhigh`) 全量实证因果终审（[`reviews/claude_opus55_xhigh_v2_strategy_review.md`](reviews/claude_opus55_xhigh_v2_strategy_review.md)、[`07_experiment_log.md`](07_experiment_log.md) §10–§12），对上述算子与训练目标补充五条永久边界声明：

1. **`L_route` 金标段非答负例屏蔽（`P1-6`）与 `--base-kd-weight 0.5`（`R1/R2` 护栏锚）**：
   - 训练器已支持将金标段落内非答案微块（`gold_para_microblocks \ gold_microblocks`）移出 $\mathcal{L}_{\text{route}}$ 分母负例集，并在 `R1/R2` 保持桶通过 FSDP2 同步的 `--base-kd-weight 0.5` 冻结底座 logit KD 稳住 `IFEval` 与通用能力；
   - **目标错配警示（Opus §2.1 & §3(e)）**：在 `Qwen3.5-4B × 16K MuSiQue` 上，将 `gold_microblocks` 100% 注入每层的 `ORACLE_64` 反令 F1 跌 **`-3.60 pp (p<0.001)`**（即使严格包含 `T1_64` 的 `ORACLE_112` 亦跌 `-2.22 pp`）。任何未来路由监督损失的目标集合必须先通过零训练 `ORACLE > T1` 预检。
2. **零参数 `bridge_input="remote_only"` 消融（已实现并实证拒用）**：
   - `LoopAttentionConfig(bridge_input="remote_only")` 将桥接输入由 $o_1 = \text{Attn}(q_1, \mathcal{F}(i) \sqcup S_1)$ 改为仅远程 $o_{\text{rem}, 1} = \text{Attn}(q_1, S_1)$（第 $t \ge 2$ 轮喂入 $a_t$，空块时零掩码），首轮真实输出通过 `_exact_unbiased_lse_merge(o_fixed, o_rem_1)` 与 `acc` 在初始化点误差 `< 1e-6`。
   - 严格单变量 A/B 实证：`remote_only` 较 `acc` 显著退化 **`-2.92 pp [-4.69, -1.19] (p=0.0013)`**，且仍未打破 `cos(q2_blind, q2) = 0.9997` 惰性；根因是 `S_1` 漏检时无局部锚定的 `unit_rms_norm(o_rem_1)` 将纯干扰放大至满幅（`late_s1 < 0.25`: `-14.45 pp vs -9.76 pp`）。
3. **Decoupled Readout（`q_2-route / q_1-read`）代数恒等式与正式拒用**：
   - 因 $\mathcal{F}(i), S_1, S_2$ 两两互斥，用 $q_1$ 而非 $q_2$ 在 $S_2$ 上计算注意力并与 $(o_1, \ell_1)$ 做 `_exact_unbiased_lse_merge` 精确等价于单 Softmax $\text{Attn}(q_1, \mathcal{F}(i) \sqcup S_1 \sqcup S_2)$（零额外参数、零额外 FLOPs、无需解冻主干）；
   - **方法论裁决**：该写法在数学上退化为阶段 3 已否决的“写法 A”（受限于单遍 $q_1$ 稠密注意力天花板），且在全量 `MuSiQue-800` 上仅 `60.66% vs 61.17%`（`-0.51 pp [-1.81, +0.76]`，`DEC - ZO1 = +0.17 pp`，`DEC - SHUF = -0.29 pp`），**不作为核心架构采纳**。
4. **BF16 极小主干学习率量化地板（`stage2_backbone_lr ≲ 1e-6`）**：
   - 实测 `stage2_backbone_lr = 3e-7`（60 步）下 `fp32_max_delta = 1.526e-5 (< 0.07 BF16 ULP)`，导出 BF16 后 `94.8%` 主干参数逐位未变。若后续任何实验需要极小主干 LR，必须保留 FP32 master weights 或随机舍入。
5. **当前架构状态（`2026-12-07`）**：预训练 `Qwen3.5-4B`（24L GDN + 8L FA）上 8 个跨深度全注意力层本身构成 8 轮串行跨层检索器，层内线性桥接 `o_1 -> q_2` 在 `16K` 已证伪因果惰性；`M2-d` 层内循环训练线正式冻结，等待 Option A（`Exp-D / Exp-C / Exp-A`）零训练 headroom 门禁结果裁决后续路线。
