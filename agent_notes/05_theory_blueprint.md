# 05. 形式化理论与证明蓝图（Formal Theory Blueprint — v1.2）

> 提炼自专项理论推导与证明核查报告 [reviews/claude_02_theory_and_proofs.md](reviews/claude_02_theory_and_proofs.md)（全部引理与完整通信复杂度归约证明见该报告）。

## 1. 核心任务形式化：任意序多关系指针追踪（$\text{AOPC}_{n, D, m}$）

给定实体集 $[n]$、$D$ 张函数/关系表 $f_1, \dots, f_D : [n] \to [n]$ 与全集 $\Phi = \{(r, j, f_r(j))\}$ 上的**任意对抗排列 $\pi$**，将每条事实编码为 $\langle\text{REL}_r\rangle\langle\text{ENT}_j\rangle\langle\text{ENT}_v\rangle\langle\text{SEP}\rangle$（间隔 $\sigma$），末尾经隔离带 $g_Q$ 接查询段 $\langle\text{Q}\rangle\langle\text{ENT}_x\rangle\langle\text{REL}_{r_1}\rangle\cdots\langle\text{REL}_{r_m}\rangle\langle ?\rangle$，要求在末位输出复合值 $f_{r_m} \circ \cdots \circ f_{r_1}(x)$。

在统一单块架构 $\mathfrak{B} = \mathcal{R}^{\text{post}}_{L_{\text{post}}} \circ \mathcal{G} \circ \mathcal{R}^{\text{pre}}_{L_{\text{pre}}}$（单份冻结 KV、宽度 $d$、标量精度 $p \ge \log_2 N$、总远程读取预算 $B$）下对比三类全局层：
- **Class 1（一次路由 / 锁死索引）**：选集 $S_i$ 仅由层输入 $z_i$ 单次决定，允许在锁定的 $S_i$ 上跑任意 $T_{\text{compute}}$ 轮查询演化与非线性（涵盖 DSA、QSA、Locked-Index Loop、Parallel 2-Group）；
- **Class 2（固定因果图扩展）**：沿中间节点自身前驱边 $E_\ell(v) \subseteq \{1..v\}$ 递归扩展（涵盖 $\kappa$-MuRA、Graph Machine，含首层 $O(N^2)$ 稠密注意力输出）；
- **Class 3（值条件 $T$ 轮动态重路由，本文）**：第 $t$ 轮选集依赖于前 $t-1$ 轮读取的值向量与原层输入 $u_0$。

---

## 2. 四大核心定理与一个诚实去噪命题

| 编号 | 定理名称 | 精确结论（无注水表述） | 论文作用 |
|---|---|---|---|
| **定理 1** | **构造性上界（序无关 & 分支无关）** | 对任意固定 $m \ge 1$ 与任意关系数 $D \ge 1$，存在 $T=m, B_t=1$（总远程预算 $B=m$）、$d = O(m)$（与 $n, D$ 无关）、$p = O(\log N)$ 的 Class-3 块，**在一切排列 $\pi$ 下精确求解 $\text{AOPC}_{n, D, m}$**（同时适用于 `v1.2` 头空间+残差联合桥接算子）。 | 建立常数预算、对数容量上界 |
| **定理 2A / 2B** | **Class 1 下界（否定锁死索引与静态多组）** | 即便允许任意 $T_{\text{compute}}$ 轮锁死索引重加权，求解 $m=2$ 定路径族：<br>• 无限制递归层 $[\mathsf{U}]$ 下（三方单向 NOF）：容量 $pd(2L_{\text{pre}} + L_{\text{post}}) + qp(2d + B(d+1)) = \Omega(\sqrt{n})$（顺带修正了 MuRA Thm 2.7 漏计 $L_{\text{pre}}$ 的反例漏洞）；<br>• 局部隔离 $[\mathsf{L}]$ 下（两方归约，**任意序紧界**）：$R(2dp + B\log(Nn)) \ge n \log_2 n$（必须近似整表搬运）。 | 从理论上判死单次宽选、Locked-Index 与 Parallel 2-Group |
| **定理 3(a) / 3(b)** | **Class 2 下界（双向分离 $\kappa$-MuRA）** | 即便拥有一层完整的 $O(N^2)$ 稠密注意力与任意图跳数 $m'$：<br>• **(a) 序分离**：在正序可分排列 $\pi_{\text{fwd}}$ 下，$\kappa$-MuRA 完全退化为 Class 1，需 $\Omega(\sqrt{n})$ $[\mathsf{U}]$ / $\Omega(n\log n)$ $[\mathsf{L}]$ 容量；<br>• **(b) 关系分支分离（即便在 MuRA 最有利的逆序下！）**：在 $D$-分支族上，若中间节点盲选子树规模 $h K_{\text{tot}} \le D/8$，则仍需 $\tilde{\Omega}(n)$ 容量（而本文仅需 $T=2, B=2, d=O(1)$）。 | 正面击穿头号近邻 MuRA 的两个结构死穴 |
| **定理 5** | **自适应轮数严格层级（$T \Leftrightarrow T$ 跳）** | 任意 $T$ 轮 Class-3 块求解 $(T+1)$ 跳 AOPC 需 $pd[(T+1)L_{\text{pre}} + L_{\text{post}} + 6qT(B+1)] = \Omega(n^{1/(T+1)})$ 容量。证明**「层内值条件读取轮数 $T$」是不可被预算宽度 $B$ 或后处理深度替代的独立计算资源**。 | 支撑「稀疏注意力第二缩放轴 + 测试时 $T$-外推」 |
| **命题 4** | **多跳间隔谱与 Top-$k$ 截断保护** | 基于精确恒等式 $w^\star = (1 + \sum_{j \ne j^\star} e^{-\Delta_j})^{-1}$：在有界 logit（QK-norm）与 $M$ 个干扰项下，稠密注意力在 $M \gtrsim e^\Delta(1/w_{\text{crit}} - 1)$ 时跨过单跳崩溃阈值 $w_{\text{crit}} = L/(\Delta'_{\text{clean}} + L)$；而命中后的 Top-$k$ 满足 $w^\star \ge (1 + (k-1+|\mathcal{F}|)e^{-\Delta})^{-1}$，**与上下文长度 $N$ 及总干扰数 $M$ 无关**。 | 为长上下文高干扰场景超越稠密提供诚实数学解释 |

---

## 3. 论文写作红线（严禁出现的错误理论表述）

1. ❌ **禁写**「MuRA 在随机打乱下成功率上限为 $1/k!$」—— $1/k!$ 仅针对特定手工权重，不是任意学习权重的通信下界；正文中只对正序可分排列引用**定理 3(a)**，对逆序多分支引用**定理 3(b)**。
2. ❌ **禁写**「在 QK-norm 下稠密多跳误差呈跨跳指数衰减 $\prod w_t^\star$」—— 归一化每轮会恢复模长，正确表述为**逐跳阈值越界 + 并联失败界**（命题 4.5），且实验必须包含 $+\log N$ 温度缩放稠密对照。
3. ❌ **禁直接套用** Depth-Cache Thm 3.9 去下界全局 Top-$B$ —— 全局内容寻址违反其 Def. 4.6 局部性假设，必须使用本文的定理 2A/2B。
4. ❌ **禁把「共享 KV + 独立重路由的 +1 稀疏层」说成表达力弱于 $T=2$** —— 它展开后同样属于 Class 3（2 轮自适应访问）；本文相对于「+1 层」的优势在于**零新增层参数与跨轮权重共享带来的测试时 $T$-外推能力（定理 5）**。
