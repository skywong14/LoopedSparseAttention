# LoopAttention 算子审计与 v1.2 设计（Operator Micro-Architecture Review）

> **说明**：这次是只读审计，没有改任何文件。几点限制先交代清楚：
> - `reviews/claude_02_theory_and_proofs.md`、`claude_03_operator_and_init.md`、`claude_code_opus_review.md` 目前都是**空文件**，所以本审计没有用到它们。
> - 本地 HF cache 里**找不到 `Qwen3.5-4B-Base` 的权重**。下文所有字节数都按 `01_method_spec.md` 给出的张量形状计算；$M_{\text{pre}}$ 的谱没有实测，第 2.4 节给出实测流程。
> - 端到端延迟的估算假设"4B 模型每个 decode token 要读约 8 GB 权重"，只能看量级。

---

## 0. 结论速览

1. **你的怀疑成立：v1.1 在 Mode I 下 Step-0 恒等确实被打破。** 只有 Dense Stage-1a 时恒等成立，Mode II 也不成立。在 Mode I 下：
   - 初始扰动是 $\delta h=\alpha_0W_O\big(\sigma(z_1)\odot[\mathrm{Attn}(q_1;S_2\cup\mathcal F)-\mathrm{Attn}(q_1;S_1\cup\mathcal F)]\big)$。对命中 needle 的 token，这相当于**每个全局层把检索信号衰减 25%**（8 层同时发生）。
   - 一阶梯度还会推动 $\alpha\downarrow,\beta\uparrow$，也就是去**关闭第 2 轮**。这正是插值设计本想避开的死锁。
2. **根因与修复**：插值 $\beta\Delta h_1+\alpha\Delta h_2$ 只有在两个分支相等时才保函数，而 Mode I 下两个分支本来就不相等。修复办法是把两轮看成**同一个 softmax 在两个不相交分区上的计算**，用 LSE 合并（和 flash-decoding 的 split-KV 合并公式一样）。分区 softmax 只要分区精确就保函数，于是：
   - 初始化时，$T=2$ 在 Mode I 下**严格等于一次性 top-$B$（QSA 基线）**，在 Dense 下严格等于预训练层；
   - $\alpha_0,\beta_2,w_\alpha,b_\alpha,\eta_h,\eta_t$ 全部可以删掉。
3. **Variant H 的 Rel_2 瓶颈是真的，但它是"逐头"瓶颈，不是层级的信息瓶颈。** $\tilde q_1=W_Q^qu_0$（4096×2560，一般列满秩）是 $u_0$ 的单射像，信息还在；问题在于 v1.1-H 的可训练低秩部分**只读 $\hat a_1$**，而 $u_0$ 只能经过逐头标量 $\lambda_h$ 走自己那一头。后果是：v1.1-H 在 P1 的头条设定（$D_{\text{out}}=4$，关系路径查询）上会被**系统性低估**。
4. **Variant R 也有对偶的瓶颈。** 它的值侧要经过 $W_O\hat a_1$：$\ker W_O$（至少 1536 维）里的信息丢了，被门控关掉的头也看不见。另外，R 所谓"看得见 $u_0$"，在逐头意义上和 H 的 $\lambda_h\tilde q_{1,h}$ 基本等价：逐维 $\lambda$ 作用在没有特权的坐标基上，没法做"保留关系、丢掉实体"这种与 token 无关的特征选择。**R 和 H 真正的差别只在于 LoRA 读的是什么输入。**
5. **$M_{\text{pre}}$ 的结构**：
   - 秩 ≤ 2560。
   - 它是**同一层**的 Q∘O 组合，预训练里这条路径从没被前向执行过，**没有任何直接训练信号**。所谓"预训练对齐"只是一个间接假说，可以测。
   - 命题：形如"固定矩阵 × 秩 $r$ 可训练 × 固定矩阵"的参数化，推理时都能折叠成秩 $r$。R 里唯一折叠不掉的成分是 $\mathrm{diag}(\gamma)$。
   - 结论：**R 的先验可以作为训练期重参数化保留下来，推理时零重载。**
6. **v1.1 过度设计**：我找到 9 处冗余或耦合，包括 3 处精确参数对称和 2 处梯度共线。AdamW 对 $b_\alpha$ 的权重衰减本身就会让 $\alpha+\beta$ 漂离 1，破坏恒等。
7. **v1.2 的规模**：
   - 每个全局层新增 3 个矩阵和 2 个 16 维向量；新超参只有 $r$、$(B_1,B_2)$、$T$。
   - $r=128$ 时 decode 额外读 3.0 MB/层（加上索引重扫 4.2 MB），约为 v1.1-R 的 1/9.5。
   - $B=1$ 时额外字节约占端到端 +0.7%。之后剩下的瓶颈是**串行 kernel 延迟**，需要融合 kernel。
8. **对实验计划的影响**：P1 是从头训练，不存在"预训练对齐"，所以**裁决不了 R vs H**。`04_validation_plan` G1 里"H 与 R 差距 <3% 就选 H"这条推理无效，R/H 之争应改由 P0.4 的离线诊断裁决（第 2.4 节）。

---

## 1. 记号

以 Qwen3.5-4B 的一个全局层为例：$d=2560$，$H_q=16$，$H_{kv}=4$，$d_h=256$。

| 符号 | 含义 |
|---|---|
| $u_0=\mathrm{RMSNorm}_{\text{in}}(h_0)$ | 层输入 |
| $[\tilde q_1,z_1]=\mathrm{Split}(W_Qu_0)$ | 两者都是 $16\times256$ |
| $a_t$ | 第 $t$ 轮**未门控**的注意力输出（$16\times256$） |
| $\ell_t$ | 第 $t$ 轮逐头 LSE |
| $\hat a_t=\sigma(z_t)\odot a_t$ | 门控后的输出 |
| $D=\mathrm{diag}(\mathbf 1+w_{\text{in}})$ | 输入 RMSNorm 的增益 |
| $W_Q^q$（4096×2560） | $W_Q$ 的 q 行，去掉门控行 |
| $W_Q^h$（256×2560） | 第 $h$ 头的 q 行 |
| $n(\cdot)$ / $n_H(\cdot)$ | 无参 RMS 归一化 / 逐头无参 RMS 归一化 |
| $P_X=\sum_{j\in X}e^{s_j}$，$\bar v_X$ | 集合 $X$ 上的配分质量与 softmax 加权平均 |

一个恒等式：$\mathrm{Attn}(q;X\sqcup Y)=\dfrac{P_X\bar v_X+P_Y\bar v_Y}{P_X+P_Y}$。

---

## 2. 审计 A：Variant R vs Variant H vs 统一算子

### 2.1 问题 (a)：H 的 Rel_2 瓶颈

v1.1-H 的第 2 轮查询是 $\tilde q_{2,h}=\lambda_h\tilde q_{1,h}+\gamma_h\,[B_HA_H\,\mathrm{RMSNorm}_H(\hat a_1)]_h$。

**层级信息并没有丢。** $W_Q^q\in\mathbb R^{4096\times2560}$ 一般列满秩，所以 $u_0=(W_Q^q)^+\tilde q_1$。数值上，$W_Q$ 几乎不读的方向（小奇异值）在 bf16 下信噪比很低，但信息在。

**逐头看，瓶颈是真的。** 头 $h$ 能拿到 Rel_2 的途径只有两条：

- ① $\lambda_h\tilde q_{1,h}=\lambda_hW_Q^hu_0$：只有当 $W_Q^h$ 原本就投影到了 Rel_2 时才有。而且这时**同一个标量 $\lambda_h$ 没法把 Rel_2 和 SRC/Rel_1 分开**——想压掉 SRC 就会连 Rel_2 一起压掉。
- ② $\hat a_1$：只有当某个头恰好在局部窗口里读到了 Rel_2 token 的 $V$，**并且**它的门控是开着的，才会有。

两条都不保证。$\hat a_1$ 读的是 BRG 的事实行，它的 $V$ 里没有 Rel_2。

**实验后果。** P1 的头条测试 `Forward/Shuffled + D_out=4` 恰好要求 $q_2\approx f(\text{BRG})+g(\text{Rel}_2)$。v1.1-H 会因为这个缺陷输掉，团队可能因此误判"H 的低秩表达不够"。

### 2.2 R 的对偶瓶颈：R 看得见 $u_0$ 这个优势大多是假象

v1.1-R 的查询是 $\tilde q_2=(W_Q+B_2A_2)\big(\lambda\odot u_0+\gamma\odot N(W_O\hat a_1)\big)$。

- **$u_0$ 侧**：头 $h$ 看到的是 $W_Q^h\mathrm{diag}(\lambda)u_0$，仍然是这一头固定的 256 维投影，只是先在残差坐标上逐维重加权。特征处于叠加态，Rel_2 和 SRC 都是稠密方向，一个**层内共享、与 token 无关**的坐标对角阵做不到逐 token 的"留关系、去实体"。真正能把 $u_0$ 里任意子空间路由进头 $h$ 的，**只有秩 $r$ 的 $B_2A_2u_1$**。所以在 Rel_2 问题上，R 与 H 的真实差别只有一个：**LoRA 的输入里有没有 $u_0$**。
- **值侧**：R 的桥接输入是 $W_O(\sigma(z_1)\odot a_1)\in\mathbb R^{2560}$。这里会损失两样东西：
  - (i) $\dim\ker W_O\ge4096-2560=1536$ 维的头空间内容（这一层读到、但不写进残差的信息）；
  - (ii) 门控接近 0 的头读到的 BRG。

  v1.1 原文说"$\hat a_1$ 已无损包含第 1 轮读取的全部信息"，这只对**未门控的 $a_1$** 成立；而 R 读的是"$W_O$ 之后的门控输出"，信息更少。

### 2.3 问题 (b)：在 H 里加 $B_uA_uu_0$（$r=64$）能不能解决 (a)

**能，但要满足 4 个条件：**

1. **字节**：单独一个 LoRA 是 $64\times2560+4096\times64=425{,}984$ 个参数，约 **0.85 MB < 1 MB** ✓。如果 $B_u$ 也输出门控行（8192），就变成 1.38 MB ✗。
2. **秩够不够**：关系类型的基数小，低秩足够。真正需要高秩的是从 $a_1$ 搬运 BRG 实体编码。所以 $u_0$ 路径用 $r=64$ 合理，但**不应该单独配一个 $B_u$**：两条路径应该共享一个 latent，$c=A[n_H(a_1);n(u_0)]$，再用同一个 $B$ 写出 $f(\text{BRG})+g(\text{Rel}_2)$ 这种加性合取（点积检索天然支持加性合取）。共享后 $u_0$ 路径只多出 $A$ 的 2560 列：$r=128$ 时 0.65 MB，$r=64$ 时 0.33 MB。
3. **必须 $B=0$ 初始化**，否则 $q_2\ne q_1$，恒等被破坏。
4. **要先做无参 RMS 归一化**：$u_0$ 带 $(1+w_{\text{in}})$ 增益，可能有离群通道。

**必须配的消融**：带上 $u_0$ 之后，第 2 轮查询是"Parallel 2-Group（静态第二查询）"的超集。证明收益来自值条件的唯一干净办法是**把 $A$ 中 $a_1$ 对应的列置零**，得到严格同构的 Parallel 2-Group 基线（见第 4.8 节）。

### 2.4 问题 (c)：$M_{\text{pre}}$ 的结构分析

**(i) 形状与秩。**
- $M_{\text{pre}}=W_QDW_O\in\mathbb R^{8192\times4096}$（bf16 约 67.1 MB）；只看 q 行的部分 $M^q=W_Q^qDW_O\in\mathbb R^{4096\times4096}$（33.5 MB）。
- $\mathrm{rank}\le2560$，并且 $\ker W_O\subseteq\ker M^q$，$\dim\ker M^q\ge1536$。
- 分块：$M^q_{hh'}=W_Q^hDW_O^{h'}\in\mathbb R^{256\times256}$，即 Elhage 等人框架里的 **Q-composition 矩阵**。单个块可以满秩，所以没有廉价的精确分块形式。
- v1.1 列出的"逐头/逐组块对角"选项只保留 $h=h'$ 的块，**会砍掉"头 $h'$ 做第 1 跳 → 头 $h$ 做第 2 跳"这条串联通路**，而这正是本方法的核心。这个选项应当删除。

**(ii) 预训练信号。**
- 在 pre-norm 结构里，第 $\ell$ 层的 $W_Q^{(\ell)}$ 读的是不含自身输出的 $h^{(\ell)}$，所以路径 $W_Q^{(\ell)}\leftarrow W_O^{(\ell)}$ 在预训练中**从未被前向执行**，没有梯度直接塑造过 $M_{\text{pre}}$。
- 预训练里真实存在的组合是 $W_Q^{(\ell+4)}\circ(3\times\text{GDN}+4\times\text{MLP})\circ W_O^{(\ell)}$。
- 因此"R 保留了预训练的 $W_QW_O$ 实体对齐"成立需要两个前提：① 残差流用的是共享的实体编码（Key-Handoff 支持跨层成立）；② $W_Q^{(\ell)}$ 与 $W_Q^{(\ell+4)}$ 读同一类实体特征，中间各层不重新编码。**两条都可测，都不能默认。**
- 另外，v1.1-R 初始化时 $\gamma=0$，$M_{\text{pre}}$ 在 Step 0 根本没有被激活。它只是一个"可达函数族"，并不是初始化。

**(iii) v1.1-R 的可达函数族，以及推理期能不能折叠：**

$$
\tilde q_2^{R}=\underbrace{\tilde q_1}_{\text{免费}}+\underbrace{W_Q^q\,\mathrm{diag}(\lambda-1)\,u_0}_{\text{需 }W_Q^q}+\underbrace{W_Q^q\,\mathrm{diag}(\gamma\odot(1+w_\Delta))\,W_O\hat a_1/\mathrm{rms}(W_O\hat a_1)}_{\text{需 }W_Q^q,W_O}+\underbrace{B_2A_2u_1}_{\text{秩 }r}
$$

> **命题（可折叠性）**：若 $\Delta\tilde q=F_1\Theta F_2x$，其中 $F_1,F_2$ 是冻结的预训练矩阵，$\mathrm{rank}\,\Theta\le r$，那么推理时可以预先算出 $(F_1U)(V^\top F_2)$，额外读取为 $2r(d_{\text{out}}+d_{\text{in}})$ 字节。v1.1-R 中唯一不能这样折叠的是满秩的 $\mathrm{diag}(\gamma')$。它只有 2560 个自由度，是在没有特权的残差坐标基上的一组增益。

**精确实现 R 的推理成本（每全局层，bf16）：**

| 形式 | 字节 | 备注 |
|---|---|---|
| v1.1-R 原样 | 41.9 + 21.0 + 1.4 = **64.3 MB** | 含 21 MB 门控行 |
| 共享门控的 R | $W_Q^q$ + $W_O$ = **42 MB** | 第 2 轮共享门控时，门控行纯属浪费 |
| 训练后预算出稠密 $M^q(\gamma)$ + 逐头 $\lambda$ | **33.5 MB**（FP8 下 16.8 MB） | 仍是 v1.2 的 5–11 倍 |
| v1.2（$r=128$ / $256$） | **3.0 / 6.0 MB** | 见第 4 节 |

**(iv) 什么情况下 R 赢、什么情况下 H/v1.2 赢：**

| 情形 | 胜者 | 原因 |
|---|---|---|
| 有效映射是高秩的（$r_{95}>512$），且 $\gamma$-族近似得好 | R | 秩 $r$ 的 H 欠拟合 |
| 数据稀缺（自然文本里需要第 2 跳的 token 很少，R8） | R / 折叠-R | 先验省样本 |
| 同层 Q-composition 分数不高于随机（共享编码假说不成立） | H | R 的先验是噪声 |
| P1 从头训练 | 不可区分 | 不存在预训练对齐 |
| Batch = 1 低延迟 | H/v1.2 | 字节少 10 倍以上 |
| 需要读 $\ker W_O$ 或被门控关掉的头 | H/v1.2 | R 的值侧丢了这些 |

**(v) P0 离线诊断（分钟级，替换并扩展现有的 P0.4）：**

1. **组合分数**：$\mathrm{CS}(h,h')=\|W_Q^hDW_O^{h'}\|_F/(\|W_Q^hD\|_F\|W_O^{h'}\|_F)$。与两个参照比：随机正交旋转基线，以及跨层的 $W_Q^{(\ell+4)}D'W_O^{(\ell)}$。
2. **数据感知谱**：对 $M^q\Sigma_x^{1/2}$ 做 SVD，其中 $\Sigma_x=\mathbb E[n_H(a_1)n_H(a_1)^\top]$，在约 $10^5$ 个校准 token 上统计。报告 $r_{90}$ 和 $r_{95}$。单层 4096² 的 SVD 只要秒级。
3. **零样本功能测试**：在 2 跳探针的各全局层上，用 $q_2=\mathrm{RMSNorm}_q(\lambda\tilde q_1+c\,M^qn(\hat a_1))$（对 $\lambda,c$ 做网格搜索）测第 2 跳目标的 Recall@$B/2$，与三者对比：秩 $r$ 截断版、随机秩 $r$ 矩阵、在 $[n_H(a_1);n(u_0)]$ 上做的秩 $r$ 岭回归（按**未见实体**划分训练/测试）。

**决策规则**：
- 若岭回归在 $r=128$ 时不低于零样本 $M^q$ 和 $\gamma$-拟合结果减 3 个百分点 → 用 v1.2，$B$ 自由参数化。
- 若零样本 $M^q$ 明显更强 → 用 v1.2 + **折叠-R 重参数化**（见下），推理成本不变。
- 只有当 $r_{95}>512$ 且折叠-R 仍落后超过 5 个百分点时，才考虑把"共享门控的 R"作为 Batch ≥ 16 的服务选项。

**(vi) 统一结论：v1.2 = H 的推理图 + R 的训练期参数化（可选）。**
- **折叠-R**：训练时把 $B_q$ 写成 $W_Q^qP$，$P\in\mathbb R^{2560\times r}$ 零初始化；导出时预算 $B_q=W_Q^qP$。这样继承了 R 的"查询词典"输出先验，推理零成本。
- **SVD 初始化**：把 $A$ 中 $a_1$ 对应的列初始化为 $M^q\Sigma_x^{1/2}$ 的前 $r$ 个右奇异方向，继承输入子空间。
- 这样 R/H 之争就不再是要上线哪个算子，而变成"$B_q$ 用哪种参数化"，由 P0 测量决定。

---

## 3. 审计 B：Step-0 雅可比与参数膨胀

### 3.1 三种模式下 Step-0 的前向（v1.1 初值：$B_2=0,\gamma=0,\lambda=1,\beta=1-\alpha_0,\alpha=\alpha_0$）

此时 $q_2=q_1$，$z_2=z_1$。

| 模式 | 第 2 轮读的集合 | v1.1 的输出 | 恒等？ |
|---|---|---|---|
| Dense Stage-1a | $R_1=R_2=[0,i]$ | $a_2=a_1\Rightarrow h=h_0+\Delta h_1$ | ✓ |
| **Mode I** | $R_1=S_1\cup\mathcal F$，$R_2=S_2\cup\mathcal F$ | $\delta h=\alpha_0W_O\sigma(z_1)\odot\Big(\frac{P_{\mathcal F}\bar v_{\mathcal F}+P_{S_2}\bar v_{S_2}}{P_{\mathcal F}+P_{S_2}}-\frac{P_{\mathcal F}\bar v_{\mathcal F}+P_{S_1}\bar v_{S_1}}{P_{\mathcal F}+P_{S_1}}\Big)$ | **✗** |
| Mode II | $R_2=S_1\cup S_2\cup\mathcal F$，加 $-\eta$ 偏置 | $\delta h=\alpha_0W_O\sigma\odot(\mathrm{Attn}_\eta(q_1;\text{top-}B)-\mathrm{Attn}(q_1;\text{top-}B/2))$ | **✗** |

**Mode I 的量级**：对 needle 落在 $S_1$、且 $P_{S_1}\gg P_{\mathcal F}+P_{S_2}$ 的 token，$\delta h\approx-\alpha_0W_O\sigma\odot(\bar v_{S_1}-\bar v_{\mathcal F\cup S_2})$，也就是**每个全局层把 needle 贡献压到 75%，再混入 25% 的残余读取**，8 层同时发生。

**更糟的是一阶动力学**：$\partial L/\partial\alpha-\partial L/\partial\beta\propto g^\top(\Delta h_2-\Delta h_1)$。当 $S_1$ 的读取对预测有用时，最速下降方向就是 **$\alpha\downarrow$，即关闭第 2 轮**。随着 $\alpha\to0$，$\gamma$ 和 $B_2$ 的梯度都按 $\alpha$ 缩小，又回到了 R2 那个鞍点。

**这个问题什么时候触发**：Stage-1a（稠密）时不会；它在 **Stage-1a → Stage-2 切换到稀疏 Mode I 的那一刻**触发，P1 里 Dense Warmup 退火的那一刻也一样。还要叠加一个分布偏移：Stage-1a 学到的 $q_2$ 可以同时重读 $S_1$ 里的 BRG，到 Mode I 下这些 token 被禁止读取。

### 3.2 v1.1 逐参数 Step-0 梯度

先定义几个量：
- $g=\partial L/\partial h_{\text{out}}$，$\hat g=W_O^\top g$。
- softmax 对查询的 VJP：$\mathcal J_t(e)=\frac1{\sqrt{d_h}}\sum_{j\in R_t}\pi_{tj}\langle e,v_j-\bar o_t\rangle k_j$。
- RMSNorm$_q$ 的 VJP：$\mathcal N_x(e)=\frac1{\mathrm{rms}(x)}(I-\frac{\hat x\hat x^\top}{d_h})\big((1+w_q)\odot\mathrm{RoPE}^{-1}e\big)$。关键性质：**$\langle\mathcal N_x(e),x\rangle=0$**，径向分量被消掉（忽略 $O(\varepsilon)$）。
- R 中：$G_q=\mathcal N_{\tilde q_2}(\mathcal J_2(\alpha_0\sigma(z_2)\odot\hat g))$，$G_z=\alpha_0\hat g\odot a_2\odot\sigma'(z_2)$，$G=\mathrm{interleave}(G_q,G_z)\in\mathbb R^{8192}$。

**v1.1-R：**

| 参数 | Step-0 梯度 | 结论 |
|---|---|---|
| $\gamma_2$ | $(W_Q^\top G)\odot\mathrm{RMSNorm}_\Delta(\Delta h_1)$ | **非零，∝ $\alpha_0$，三种模式都有。** 回答你的问题：有梯度；但 Mode I 下 $G$ 是"在剩余 token 里重新分配权重"的梯度，方向是错的 |
| $B_2$ | $G\,(A_2u_0)^\top$ | 只要 $A_2$ 是随机初始化就非零。**v1.1 没有写明 $A_2$ 的初始化**；若 $A_2=0$，就是 $(A,B)=(0,0)$ 鞍点 |
| $A_2$ | $B_2^\top Gu_0^\top=0$ | 从第 1 步起才激活 |
| $\lambda_{\text{res}}$ | $(W_Q^\top G)\odot u_0$ | 非零；但其均匀分量 $\langle\nabla_\lambda,\mathbf 1\rangle=G_q^\top\tilde q_2+G_z^\top z_2=G_z^\top z_1$，**均匀缩放 $\lambda$ 只影响门控** |
| $w_\Delta$ | 0 | ∝ $\gamma$ |
| $w_q^{(2)}$ | 非零 | |
| $\beta_2$ | $g^\top\Delta h_1$ | |
| $b_\alpha$ | $\alpha_0(1-\alpha_0)\,g^\top\Delta h_2$ | **Dense 时与 $\beta_2$ 共线** |
| $w_\alpha$ | $\alpha_0(1-\alpha_0)(g^\top\Delta h_2)\,u_0$ | 学到的是"逐 token 的注意力输出增益"，与循环无关 |

**v1.1-H**（以 $\gamma=0$ 为例）：
- $\partial\lambda_h=\langle G_{q,h},\tilde q_{1,h}\rangle=0$（径向）。
- $\partial\gamma_h$ 非零**当且仅当 $B_H\ne0$**。规范没写 $B_H$ 和 $\gamma$ 哪一个为零；**如果都为零，$\gamma,\gamma_z,A_H,B_H$ 的梯度全为 0，只剩 $\beta/\alpha$ 在学，而它们只是一组输出缩放。**
- $\partial\beta=\partial\alpha=\hat g\odot\hat a_1$（逐元素共线）。

### 3.3 冗余与相互干扰清单（9 处）

| # | 冗余 | 类型 | 在 AdamW 下的后果 |
|---|---|---|---|
| E1 | $\gamma\odot(1+w_\Delta)$ | 精确乘积对称 | 浪费 2560 个自由度；$w_\Delta$ 起步梯度为 0，之后两者沿对称轨道漂移 |
| E2 | $\mathrm{RMSNorm}_H$ 的权重 ∘ $A_H$ | 精确（列缩放会被吸收） | 同上 |
| E3 | $\gamma_h$ ∘ $B_H$ 的行 | 精确（行缩放）+ 双零鞍点 | 可能完全学不动 |
| E4 | $\lambda_{\text{res}}$ 的均匀分量 | q 路径看不见，只作用于 $z$ | 冻结 $B_{2,z}$ **挡不住门控关闭**：$\lambda$、$\gamma$ 都作用在包含门控行的 $W_Q$ 之前 |
| E5 | $\beta_2$ 与 $b_\alpha$、$w_\alpha$ | Dense 下 Step-0 梯度共线 | Adam 每步把两者朝同一方向各推约 lr，$\alpha+\beta$ 每步漂移最多约 2·lr（lr=1e-3 时百步约 20%），形成一个与循环无关的"注意力输出增益"**混淆变量** |
| E6 | $\mathrm{RMSNorm}_q^{(2)}$ 副本 vs $B_2$ 的 q 行 | 部分冗余 | 增加一个旋钮 |
| E7 | $\eta_h$（Mode II）vs $\alpha_2$ | 都在调第 1/2 轮的平衡 | 互相抵消 |
| E8 | $\eta_t$（$T\ge3$）vs $\alpha_t/\beta_t$ | 同上 | |
| E9 | "冻结 $B_{2,z}$ 多少步"这个超参 | 被 E4 泄漏 | 无效旋钮 |

**权重衰减陷阱**（回答"$\gamma_2$/门控要不要 wd=0"）：在 v1.1 里这些参数必须全部 wd=0。
- $b_\alpha$ 初值是 $\mathrm{logit}(0.25)=-1.1$，wd 会把它拉向 0，即 $\alpha\to0.5$；$\beta$ 又被拉向 0。**仅权重衰减一项就会破坏 $\alpha+\beta=1$。**
- $\lambda_{\text{res}}$ 被拉向 0 时，按 E4，$z_2\to0$，门控被悄悄压平。
- $\gamma$ 被拉向 0，等于朝"关闭"方向拉。

### 3.4 其他隐藏缺陷

1. **sink 块被重复计入**：§3.3 的掩码只排除了局部窗口和 $\mathcal B_{\text{prev}}$。当块大小 $r=4$ 时，$\mathcal S_{\text{sink}}=\{0,1,2,3\}$ 正好是第 0 块；它一旦被选进 $S_1$，就会在 softmax 里被算两次。必须加上条件 $b\ge\lceil n_{\text{sink}}/r\rceil$。
2. **v1.1-H 的第 2 轮索引器没有值条件输入**：索引器查询读的是残差空间输入，而 H 没有 $u_1$。结果 $S_2$ 只是索引器 1 的次优块，H 退化成"在静态集合上做值条件注意力"，接近 Locked-Index。
3. **$A_2$ 和 $B_H/\gamma$ 的初始化没有写明**，见 3.2。
4. **Stage-1a（稠密，可以重读 $S_1$）→ Stage-2（Mode I，禁止读 $S_1$）存在分布切换**，而 $\alpha$ 是在前一种条件下学到的。
5. **v1.1-R 读的是门控后的 $\hat a_1$**，被门控关掉的头读到的信息对桥接不可见（见 2.2）。

---

## 4. v1.2 算子规范

### 4.1 方程（$T=2$）

**第 1 轮**：除预算改为 $B_1$ 外，和 QSA 基线完全一样。
$$u_0=\mathrm{RMSNorm}_{\text{in}}(h_0),\quad[\tilde q_1,z_1]=\mathrm{Split}(W_Qu_0),\quad q_1=\mathrm{RoPE}_{64}(\mathrm{RMSNorm}_q(\tilde q_1))$$
$$S_1=\mathrm{TopK}_{B_1}(I^{(1)}\,|\,\mathcal C),\quad(a_1,\ell_1)=\mathrm{AttnLSE}(q_1;\,\mathcal F\cup S_1)$$
其中候选集 $\mathcal C$ 要求：块因果；不与局部窗口重叠；**不与 sink 块重叠**。

**桥接**：用一个共享 latent，接两个零初始化的写出头。
$$x=[\,n_H(a_1)\,;\,n(u_0)\,]\in\mathbb R^{4096+2560},\qquad c=Ax\in\mathbb R^r$$
$$\tilde q_{2,h}=\lambda_h\,\tilde q_{1,h}+\mathrm{rms}(\tilde q_{1,h})\,(B_qc)_h,\qquad q_2=\mathrm{RoPE}_{64}(\mathrm{RMSNorm}_q(\tilde q_2))$$
$$\tilde q^{I}_{2,m}=\tilde q^{I}_{1,m}+\mathrm{rms}(\tilde q^{I}_{1,m})\,(B_I\,\mathrm{sg}(c))_m$$
（索引器查询之后的 RMSNorm、RoPE 与第 1 轮相同；$\mathrm{sg}$ 为 stop-gradient。）

**第 2 轮**：Mode I，不相交，不再读 $\mathcal F$。
$$S_2=\mathrm{TopK}_{B_2}(I^{(2)}\,|\,\mathcal C\setminus S_1),\qquad(a_2,\ell_2)=\mathrm{AttnLSE}(q_2;S_2)$$

**合并与写回**：只调用一次 $W_O$，复用原生门控。
$$\omega_h=\sigma(\ell_{1,h}-\ell_{2,h}-b_h),\quad o_h=\omega_ha_{1,h}+(1-\omega_h)a_{2,h},\quad h_{\text{out}}=h_0+W_O(\sigma(z_1)\odot o)$$

**Dense Stage-1a**：两轮都在 $[0,i]$ 上做稠密注意力，用同样的合并公式。

### 4.2 合并引理与 7 条保证

> **引理（分区 softmax）**：同一个查询下，若 $R_1\cap R_2=\varnothing$，则 $\frac{e^{\ell_1}a_1+e^{\ell_2}a_2}{e^{\ell_1}+e^{\ell_2}}=\mathrm{Attn}(q;R_1\cup R_2)$；若 $R_1=R_2$，则结果等于 $a_1$；若部分重叠，重叠 token 被加权两次，两者都不等。
> 因此**只有 Mode I（不相交）和 Dense（全同）能给出精确恒等**。Mode II 被排除。

| 保证 | 内容 |
|---|---|
| **P1 恒等** | 当 $B_q=B_I=0$、$\lambda=1$、$b=0$ 时：$q_2=q_1$，索引器 2 等于索引器 1，$S_1\sqcup S_2=\mathrm{TopK}_{B_1+B_2}$，于是 Mode I 下**输出严格等于 QSA 的 top-$B$**（差异只来自浮点累加顺序，要求 top-k 打破平局的方式稳定）；Dense 下严格等于预训练层。这对任意 $B_1+B_2=B$ 的切分都成立 |
| **P2 一阶可学** | 见 4.3：$B_q$ 在 Step 0 就有非零梯度，不需要任何"扰动换梯度"的代价 |
| **P3 无门控死锁** | 第 2 轮没有私有门控。它被关掉的唯一方式是 $\ell_2\to-\infty$（$q_2$ 什么都匹配不上），而梯度 ∝ $\pi(S_2)$，不会被一个接近 0 的门控因子乘掉 |
| **P4 无信息瓶颈** | $x$ 同时包含无损的 $u_0$ 和未门控、全 4096 维的 $a_1$ |
| **P5 字节上界** | decode 额外读 $2r(6656+4096+1024)$ 字节 |
| **P6 回退一致** | $T=1$ 正好等于"令 $(B_qc,B_Ic,b):=0$"，所以 `Doc T=1 / Query T=2` 的语义有明确定义；训练时用第 2 轮 dropout 覆盖这种情形 |
| **P7 严格对照** | Parallel 2-Group = 把 $A$ 中 $a_1$ 的列置 0；One-shot = 令 $\Delta:=0$；v1.1-H 的类比 = 把 $A$ 中 $u_0$ 的列置 0 |

**概念要点**：插值 $\alpha_0$ **只有在两个分支相等时**才保函数；分区 softmax **只要分区精确**就保函数。两者都能让第 2 轮在初始化时拿到一部分质量（因而有梯度），但只有后者不需要付出扰动的代价。

### 4.3 v1.2 逐参数 Step-0 梯度

记 $e_o=\sigma(z_1)\odot\hat g$（逐头），$\pi_{2j}=e^{s_{2j}}/(e^{\ell_1}+e^{\ell_2})$，$\hat G_h=\mathcal N_{\tilde q_{1,h}}\big(\tfrac1{\sqrt{d_h}}\sum_{j\in R_2}\pi_{2j}\langle e_{o,h},v_j-o_h\rangle k_j\big)$。

| 参数 | Step-0 梯度 | 状态 |
|---|---|---|
| $B_q$（第 $h$ 头的行） | $\mathrm{rms}(\tilde q_{1,h})\,\hat G_h\,c^\top$ | **非零**。Dense 时 $\pi_2=p/2$，等于"基线对 $q_1$ 梯度的一半"；Mode I 时只作用在 $S_2$ 上，量级 ∝ $P_{S_2}/P_{\text{tot}}$ |
| $A$ | $B_q^\top(\cdot)=0$ | 标准 LoRA 行为，第 1 步起激活 |
| $\lambda_h$ | $\langle\hat G_h,\tilde q_{1,h}\rangle=0$（$O(\varepsilon)$） | 尺度不变性所致，第 1 步起激活；属于良性 |
| $b_h$ | $\omega(1-\omega)\langle e_{o,h},a_{2,h}-a_{1,h}\rangle$ | Mode I 非零；Dense 时 $a_2=a_1$，为 0，$q_2$ 一动就激活 |
| $B_I$ | LM 梯度为 0（离散选择）；KL 梯度在第 2 轮教师分布偏离后非零 | 与 DSA 一样，索引器只靠 KL 训练 |

### 4.4 PyTorch 级伪代码（形状标注：Qwen3.5-4B ｜ P1 $d=128$）

```python
QWEN = dict(d=2560, Hq=16, Hkv=4, dh=256, rot=64, r=128, HI=8, dI=128, blk=4,
            B1=1024, B2=1024, w_local=64, n_sink=4)       # B = 2048 token
P1C  = dict(d=128,  Hq=8,  Hkv=2, dh=16,  rot=4,  r=64,  HI=0, dI=0,   blk=1,
            B1=8,    B2=8,    w_local=16, n_sink=4)       # B∈{8,16,32}；精确 top-k，无索引器

def nrm(x, eps=1e-6):  # 无参 RMS 归一化
    return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps).to(x.dtype)
def rms(x, eps=1e-6):
    return torch.sqrt(x.float().pow(2).mean(-1, keepdim=True) + eps).to(x.dtype)

class Bridge(nn.Module):
    def __init__(s, c):
        Dq, Dx = c.Hq * c.dh, c.Hq * c.dh + c.d                        # 4096, 6656 | 128, 256
        s.A   = nn.Parameter(torch.randn(c.r, Dx) * Dx ** -0.5)        # [128,6656] | [64,256]
        s.Bq  = nn.Parameter(torch.zeros(Dq, c.r))                     # [4096,128] | [128,64]
        s.BI  = nn.Parameter(torch.zeros(c.HI * c.dI, c.r)) if c.HI else None   # [1024,128] | —
        s.lam = nn.Parameter(torch.ones(c.Hq))                         # [16] | [8]
        s.b   = nn.Parameter(torch.zeros(c.Hq))                        # [16] | [8]

def loop_attn(L, h0, pos, mode="sparse", keep=None):    # keep: [Bt,N]∈{0,1}，0 = 该 token 走 T=1
    c, br = L.cfg, L.bridge
    Bt, N, _ = h0.shape                                               # h0 [Bt,N,2560] | [Bt,N,128]
    u0 = L.input_layernorm(h0)                                        # (1+w) 零中心 RMSNorm
    q1r, z1 = L.q_proj(u0).view(Bt, N, c.Hq, 2 * c.dh).chunk(2, -1)   # 逐头交错 [q_h, z_h]；各 [Bt,N,16,256] | [Bt,N,8,16]
    k = rope(L.k_norm(L.k_proj(u0).view(Bt, N, c.Hkv, c.dh)), pos, c.rot)   # [Bt,N,4,256] | [Bt,N,2,16]
    v = L.v_proj(u0).view(Bt, N, c.Hkv, c.dh)
    q1 = rope(L.q_norm(q1r), pos, c.rot)

    # ---- Round 1（= QSA，预算 B1）----
    if mode == "dense":
        a1, l1 = attn_lse(q1, k, v, causal=True)                      # a1 [Bt,N,Hq,dh]，l1 [Bt,N,Hq] fp32
    else:
        cand = cand_mask(N, c.blk, c.w_local, c.n_sink)               # 块因果 ∧ 不与局部窗口/sink 块重叠
        if c.HI:  # Qwen：压缩索引器
            qI1r, wI = L.idx_q(u0).view(Bt, N, c.HI, c.dI), L.idx_w(u0)   # [Bt,N,8,128], [Bt,N,8]
            I1 = group_scores(qI1r, wI, L.kbar, pos)                  # [Bt,N,4,N/4]，kbar 由 u0 一次算好并冻结
        else:     # P1：主注意力精确分数，组内 logsumexp
            I1 = exact_group_scores(q1, k)                            # [Bt,N,2,N]
        S1 = topk_stable(I1.masked_fill(~cand, -inf), c.B1 // c.blk)  # -inf 被选中时在 kernel 内忽略
        a1, l1 = sparse_attn_lse(q1, k, v, S1, c.blk, local=c.w_local, sink=c.n_sink)

    # ---- Bridge ----
    x  = torch.cat([nrm(a1).flatten(-2), nrm(u0)], -1)                # [Bt,N,6656] | [Bt,N,256]（a1 未门控）
    cv = x @ br.A.t()                                                 # [Bt,N,r]
    dq = (cv @ br.Bq.t()).view(Bt, N, c.Hq, c.dh)
    q2r = br.lam.view(c.Hq, 1) * q1r + rms(q1r) * dq
    bb = br.b.expand(Bt, N, c.Hq)
    if keep is not None:                                              # 第 2 轮 dropout / Doc T=1
        q2r = torch.where(keep[..., None, None].bool(), q2r, q1r)
        bb = bb * keep[..., None]
    q2 = rope(L.q_norm(q2r), pos, c.rot)

    # ---- Round 2（Mode I：与 S1 不相交，不读 F）----
    if mode == "dense":
        a2, l2 = attn_lse(q2, k, v, causal=True)
    else:
        if c.HI:
            dI = (cv.detach() @ br.BI.t()).view(Bt, N, c.HI, c.dI)    # 索引器只由 KL 训练
            if keep is not None: dI = dI * keep[..., None, None]
            I2 = group_scores(qI1r + rms(qI1r) * dI, wI, L.kbar, pos)
        else:
            I2 = exact_group_scores(q2, k)
        I2 = I2.masked_fill(~cand, -inf).scatter(-1, S1, -inf)
        S2 = topk_stable(I2, c.B2 // c.blk)
        a2, l2 = sparse_attn_lse(q2, k, v, S2, c.blk, local=0, sink=0)

    # ---- LSE 合并 → 原生门控 → 单次 W_O ----
    w1 = torch.sigmoid(l1 - l2 - bb)[..., None]                       # S2 为空时 l2=-inf → w1=1（无 NaN）
    o = w1 * a1 + (1 - w1) * a2
    return L.o_proj((torch.sigmoid(z1) * o).flatten(-2))              # [Bt,N,2560] | [Bt,N,128]

# Stage-1b/2 的索引器 KL（第 2 轮）：
#   teacher = stop_grad(第 2 轮主注意力按 GQA 组头求和 → 块内 MaxPool → 在 cand\S1 上做 L1 归一化)
#   loss_I2 = KL(teacher || softmax(I2 restricted to cand\S1))     # 用 Two-pass Tiled KL kernel，不物化 N×N
```

### 4.5 初始化表

| 张量 | Qwen3.5-4B（每全局层） | P1 | 初值 | 理由 |
|---|---|---|---|---|
| $A$ | $r\times6656$（$r$=128） | $64\times256$ | $\mathcal N(0,1/6656)$；可选 SVD 初始化（P0 裁决） | 使 $c$ 的元素量级为 $O(1)$ |
| $B_q$ | $4096\times r$ | $128\times64$ | **0**（可选折叠-R：$B_q=W_Q^qP$，$P=0$） | P1 恒等 |
| $B_I$ | $1024\times r$ | — | **0** | 初始时索引器 2 等于索引器 1 |
| $\lambda$ | 16 | 8 | **1** | 恒等 |
| $b$ | 16 | 8 | **0** | 恒等 |
| `q_norm` | **与第 1 轮共享**，不复制 | 同 | — | 删掉 E6 |

**规模**：$r=128$ 时每层 1.507M 参数，8 层共 12.1M（约 0.3%）。
**P1 注意**：$r=64$ 时桥接每层 24.6K 参数，约等于该层注意力参数（57K）的 43%，所以 P1 的所有基线必须**参数量对齐**（例如给它们加同等秩的 q-LoRA）。

### 4.6 优化器规则（起点值）

| 参数组 | Stage-1a（主干冻结） | Stage-2（联合） | 权重衰减 | 说明 |
|---|---|---|---|---|
| $A$ | 5e-4 | 5e-5 | 0.01 | 用 wd 消除 $A$–$B$ 之间的尺度对称 |
| $B_q$ | 5e-4（可选 LoRA+ 倍率 4–16） | 5e-5 | 0.01 | wd 把 $B_q$ 拉向 0，0 正好是基线，所以它的含义就是"没收益时回到基线" |
| $B_I$ | Stage-1b：1e-3（只用 KL） | 2.5e-5 | 0 | 参考 DSA/QSA 的索引器配方 |
| $\lambda,\ b$ | 1e-3 | 1e-4 | **必须为 0** | 对 $\lambda$ 做 wd 会拉向 0，即"纯桥接查询"，偏离恒等点 |
| 主干 | 冻结 | 1e-5 | 0.1 | |
| P1（从头训练） | 统一 3e-4 | — | 矩阵 0.01 / 标量与 norm 为 0 | |

其他设置：梯度裁剪 1.0，Adam $\beta_2=0.95$；桥接矩阵保留 fp32 主权重，LSE 合并用 fp32 计算。Stage-1a 约 500 步（0.25B token ÷ 每步 0.5M），用上面的 LR，标量最多能移动 0.5 左右。

### 4.7 成本表（decode，Batch=1，128K 上下文，bf16）

| 方案 | 第 2 轮每层额外读取 | 8 层合计 | 占约 8 GB/token 的比例 |
|---|---|---|---|
| v1.1-R | 64.3 + 4.2 ≈ 68.5 MB | 548 MB | ≈ +7% |
| 共享门控的 R | 42 + 4.2 | 370 MB | ≈ +4.6% |
| R 预算 $M^q(\gamma)$ | 33.5 + 4.2 | 302 MB | ≈ +3.8% |
| **v1.2，$r=128$** | **3.0 + 4.2 = 7.2 MB** | **58 MB** | **≈ +0.7%** |
| v1.2，$r=256$ | 6.0 + 4.2 | 82 MB | ≈ +1.0% |

- 表中 4.2 MB 是 `r=4` FP8 索引的重扫。Mode I 下 KV 读取总量就是 $B$，和一次性 top-$B$ 相同，**没有额外 KV**。
- **字节不再是瓶颈之后，剩下的是串行依赖。** 每层多出约 3–4 个 kernel（桥接 GEMV、索引重扫、top-k、第 2 轮注意力+合并），8 层乘下来若不融合约 +70–160 µs，大约占一步的 5–9%。建议做成两个融合 kernel：「第 1 轮注意力（输出 LSE）→ 桥接 → 索引器查询」和「重扫 + top-k + 第 2 轮注意力 + 合并」。桥接权重只有 3 MB，能常驻 L2。
- 系统层面的叙述可以是：**"在 split-KV flash-decoding 的分片之间按累加状态重写查询"**。
- 关于 R4 里"慢 1.38×"：这个数应该是**模块级**的；按端到端算，v1.1-R 的代价约 +7%，不是致命的大问题，但 v1.2 把它压到了 1% 以下。

### 4.8 $T\ge3$ 的扩展（同一套框架，不新增 $\eta_t$）

- 第 $t+1$ 轮查询：$\tilde q_{t+1}=\lambda^{(t)}\tilde q_1+\mathrm{rms}(\tilde q_1)\,B_q^{(t)}A^{(t)}[n_H(o_t);n(u_0)]$，其中 $o_t$ 是前 $t$ 轮合并后的状态（也就是 flash-decoding 的运行累加量）。
- $S_{t+1}$ 与 $\bigcup_{\le t}S$ 不相交；每轮一个 $b^{(t)}$。
- 初始化时所有 $B=0$，整个过程等于一次性 top-$\sum B_t$。
- 遗忘：$b^{(t)}$ 越大，后面的轮次在配分函数里占得越多，早期轮次的权重自然被稀释，起到 $\eta_t$ 的作用。
- 按 How-to-Loop 的经验，各轮的 $B^{(t)}$ 不共享，$A$ 可以共享。

### 4.9 对 `04_validation_plan` 的连带修改建议

1. **Code Gate 0（替换原 b 项）**：
   - (b1) Dense $T=2$ 初始化 vs HF：`max_abs_diff<1e-5`（fp32）；
   - (b2) Mode I $T=2$ 初始化 vs 一次性 top-$B$ QSA：`<1e-5`（fp32，top-k 打破平局方式稳定）；
   - (b3) Step 0：$\nabla B_q\ne0$，$\nabla A=\nabla\lambda=0$ 且 Dense 下 $\nabla b=0$（**这些零是预期行为**）；走一步后全部非零；
   - (b4) `keep=0` 的 token 逐位等于 $T=1$ 的 top-$B$；
   - (b5) 候选掩码不含 sink 块。
2. **P0.4** 改用 2.4(v) 的三项诊断，并作为 R/H（实际是 $B_q$ 参数化方式）的唯一裁决依据；同时用岭回归选定 $r\in\{64,128,256\}$。
3. **P1 / G1**：删除"H≈R 差距 <3% 就选 H"这条规则。P1 的组别改为 v1.2 本体加 4 个消融：
   - $-a_1$（= Parallel 2-Group，严格同构）；
   - $-u_0$（≈ v1.1-H）；
   - "分离写回代替 LSE 合并"（≈ v1.1）；
   - $+$ 逐头 token 相关门控偏移 $z_2=z_1+B_zc$（$16\times r$），用来检验决策日志"门控二阶交互"那条主张。

   注意：这个交互只作用在**写回内容**上，**不影响第 2 轮路由**，所以对"值条件路由"这一核心主张没有贡献。
4. **P2**：
   - Stage-1a = Dense 合并，主干冻结，只训 $A,B_q,\lambda,b$；**另跑一个同秩 q-LoRA 对照**，扣除"多了容量"带来的通用收益。
   - Stage-1b = KL 训练 $B_I$，教师分布按 $S_1$ 掩码。
   - Stage-2 = Mode I + 合并，第 2 轮 dropout 取 $p=0.5$，兼容 Doc $T=1$，并让训练期的额外索引扫描减半。
   - 基线就是**同一套流程、$B_q\equiv0$**（再补参数量对齐）。由 P1 恒等可知，**每个 LoopAttention checkpoint 在初始化时就是基线 checkpoint**，归因是干净的。
   - 若切换到 Stage-2 时 loss 跳升超过阈值，就插入 Stage-1a'：用 Tiled KL kernel 产出的精确块 top-k 做"Oracle-Mode I"短程适配，消除 Dense 合并与 Mode I 之间残余的不一致（Dense 合并允许第 2 轮重读 $\mathcal F$ 和 $S_1$）。

---

## 5. 删减对照表（v1.1 → v1.2）

| v1.1 | v1.2 |
|---|---|
| $\lambda_{\text{res}}\in\mathbb R^{2560}$ | $\lambda\in\mathbb R^{16}$ |
| $\gamma_2$、$\mathrm{RMSNorm}_\Delta$ | 删除（$B_q$ 零初始化 + 无参归一化） |
| $A_2,B_2$（读残差，输出 8192） | $A$（读 $[a_1;u_0]$）、$B_q$（输出 4096，不含门控行） |
| $\mathrm{RMSNorm}_q^{(2)}$ 副本 | 与第 1 轮共享 |
| $\beta_2,w_\alpha,b_\alpha,\alpha_0$ | 删除（LSE 合并） |
| 冻结 $B_{2,z}$ 的调度 | 删除（共享门控，没有私有门控可关） |
| Mode II、$\eta_h$ | 删除（违反分区引理，读 $1.5B$ 字节） |
| $\eta_t$ | 由 $b^{(t)}$ 吸收 |
| 独立的索引器 2 | $B_I$ 增量（零初始化，即克隆索引器 1） |
| Variant R 每轮重载 62.9 MB | 折叠-R 重参数化（只在训练期存在） |
| **超参**：$r,\alpha_0$、冻结步数、模式、$\eta$ 初值、$r_b$…… | **$r$、$(B_1,B_2)$、$T$** |

## 6. 我不确定的地方

1. $M^q$ 的有效秩和同层组合分数没有实测（找不到权重）。第 2.4 节"R 何时赢"的判断完全依赖 P0 的测量。
2. LSE 合并是凸组合，第 2 轮的强度取决于 $Z_2/Z_1$，靠 $b_h$ 补偿。如果 P1 显示第 2 轮信号太弱，第一个要开的是 $+B_z$ 门控消融，而不是退回 v1.1 的插值写回。
3. Dense Stage-1a 和 Mode I 的语义只是近似一致（4.9 第 4 点），可能需要 Oracle-Mode I 那一步。
4. 端到端占比按"约 8 GB/token"估算；kernel 延迟的数字只是经验量级，需要在 H200 上实测。
