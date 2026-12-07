先说明一下进度：方法规范、相关工作表、验证计划和四篇论文的定理与附录证明我都读完了，期间对每一步证明做了核查。下面直接给出完整的理论蓝图。整个过程没有修改任何文件。

---

# LoopAttention 理论蓝图（Theory Blueprint v2.0 · 审计加固版）

> 依据：`agent_notes/01/02/04`；MuRA（`2610.25250`）§2–3、App. A–B 全部证明；Depth-Cache（`2604.17935`）§2–4；Peng et al.（`2402.08164`）Thm 1–2；Sanford et al.（`2402.09268`）Prop. E.4。
> 记号：$[n]=\{1,\dots,n\}$，$\log=\log_2$。"块"写作 $\mathfrak B$，"预算"写作 $B$。

---

## 0. 审计结论速览

| # | 问题 | 结论 | 位置 |
|---|---|---|---|
| 1 | MuRA 在正序下是否失败？（它的 $A$ 层是完整的 $O(N^2)$ 稠密层） | **确认失败，而且与跳数 $m'$ 无关。** 关键在于 MuRA 后层读取的是 $A$ 的 KV，这些 KV 只由层前表示 $z$ 计算；$A$ 在中间位置做的任何计算都无法流到 $N$。扩展边又只指向左，所以正序下中间节点看不到右侧的表。结果：$[\mathsf U]$ 下为 $\Omega(\sqrt n)$，$[\mathsf L]$ 下为 $\Omega(n\log n)$ | 定理 3(a) |
| 2 | MuRA 的 Thm 2.7 与 Thm 3.4 容量公式 | ❌ **漏计 $L_{\text{pre}}$，按原文陈述是错的。** 反例：$L_{\text{pre}}=2n$ 个常数宽递归层即可解 2-复合，此时 $C=pd(0+0+1)=O(\log n)$。根源是 Eq. (24)/(41) 只传了最后一层 pre 状态 | §4.3 |
| 3 | Class 1 下界的最强无条件形式 | $[\mathsf U]$（任意递归层，块序）：$\Omega(\sqrt n)$。三方 NOF 路线**不可能**给出 $\Omega(n)$，因为已有 $o(n)$ 协议。$[\mathsf L]$（$\sigma$-隔离，**任意序**）：两方归约给出 $\Omega(n\log n)$，**且该界是紧的** | 定理 2A/2B |
| 4 | $T\ge3$ 是否需要遗忘门 $\eta_t$ | 单头 Variant R 需要：$\eta_t=1$（覆写），或用 $H\ge m$ 个头配正交 $W_O$ 槽位（$d=O(m)$）。原因是 $W_O$ 跨轮共享，不覆写时各轮实体会叠加在同一子空间里 | §3.3 |
| 5 | Variant H 够不够？是否必须访问 $u_0$ | **够。** 信息 $r_{2..m}$ 本来就在 $u_0$ 中，但不需要回读 $u_0$，也不需要重载 $W_Q$：可以在第 1 轮头空间查询 $\tilde q^{(1)}=W_Qu^{(0)}$ 中用 $H\ge m$ 个"预置头"保存（$\lambda=1$，逐轮 $\gamma_{t,h}$），或者通过局部窗口自读。**单头 + 逐头标量 $\lambda$ + 无自读**只剩一种数值脆弱的"对消构造" | §3.4 |
| 6 | 新增定理 | **定理 5（轮数层级）**：$T$ 轮可解 $T$ 跳（任意序）；$T$ 轮做 $T{+}1$ 跳需 $\Omega(n^{1/(T+1)})$ 容量 | §6 |
| 7 | Prop 4 中的 "$O(1/M)$ 稀释、跨跳指数腐蚀" | "$O(1/M)$" 是错的。精确形式是**间隔谱恒等式** $w^\star=(1+\sum_j e^{-\Delta_j})^{-1}$。在 QK-norm/RMSNorm 存在时，"跨 $T$ 跳指数腐蚀"不成立，只能写成**逐跳阈值**形式；只有在查询不经归一化时才是乘性（指数）衰减 | §7 |
| 8 | 方法规范中会破坏定理 1 的设计点 | ① 模式 I 互斥集在路径重访同一事实时失败；② $\beta_t\ne0$ 会让多轮输出叠加；③ ReLU 索引器需要正偏移；④ 查询前需要 $\ge w_{\text{local}}$ 的隔离带 | §3.5 |
| 9 | 实验含义 | 基线 4（共享 KV + 独立重路由的 +1 稀疏层）**与 $T=2$ 表达力等价**，不能作为"循环优于加层"的理论论据。基线 3（Parallel 2-Group）属于 Class 1，因此受定理 2 约束 | §8 |

---

## 1. 任务定义：AOPC（任意序多关系指针追踪）

### 1.1 序列格式

**定义 1.1（AOPC 实例）。** 参数：实体数 $n$，关系数 $D\ge1$，跳数 $m\ge1$，事实长度 $\ell$（例如 4），事实间隔离 $\sigma\ge0$，查询前隔离 $g_Q$。

- **关系表**：$f_1,\dots,f_D:[n]\to[n]$。事实集合为 $\Phi=\{(r,j,f_r(j)) : r\in[D],\ j\in[n]\}$，共 $Dn$ 条，每个 $(r,j)$ 恰有一条。
- **排列**：$\pi$ 是 $\Phi$ 上的任意全序（对抗选取）。
- **token 序列**：
  - 先放 4 个汇聚填充符；
  - 再按 $\pi$ 依次放每条事实段 $\langle\mathrm{REL}_r\rangle\langle\mathrm{ENT}_j\rangle\langle\mathrm{ENT}_v\rangle\langle\mathrm{SEP}\rangle$，每段后接 $\sigma$ 个填充符；
  - 然后是 $g_Q$ 个填充符；
  - 最后是查询段 $\langle\mathrm Q\rangle\langle\mathrm{ENT}_x\rangle\langle\mathrm{REL}_{r_1}\rangle\cdots\langle\mathrm{REL}_{r_m}\rangle\langle ?\rangle$（长度 $m+3$）。
- **长度**：$N=4+Dn(\ell+\sigma)+g_Q+m+3$。

**求解**：在末位 $\langle ?\rangle$ 处，经由公共的线性解码器输出
$$\mathrm{AOPC}(f,\pi,x,\boldsymbol r)=f_{r_m}\circ\cdots\circ f_{r_1}(x),\qquad \boldsymbol r=(r_1,\dots,r_m)\in[D]^m .$$
称一个模型**求解** $\mathrm{AOPC}_{n,D,m}$，若它对一切 $(f,\pi,x,\boldsymbol r)$ 都输出正确。

### 1.2 子族

下界只需在子族上证明。原因是：求解全族蕴含求解每个子族。

- **定路径族**：$D=m$，$\boldsymbol r=(m,m-1,\dots,1)$ 固定。
  - 配合"表 $1,\dots,m$ 依次成块"的排列，它**恰为 MuRA Def. 2.5**（输出 $f_1\circ\cdots\circ f_m(x)$）。MuRA 的序是"首跳表 $f_m$ 离查询最近"，下文称为**逆序** $\pi_{\text{rev}}$。
  - **正序** $\pi_{\text{fwd}}$：首跳表最先出现，即跳的顺序与文本顺序一致。
  - 用户口中的 "$m=2,D=1$" 指每跳出度为 1，在本定义下对应 $D=2$、路径固定为 $(1,2)$。注意：若字面取 $D=1$，任务退化为自复合 $f\circ f$，此时无法做 NOF 切分。
- **分支族** $\mathcal F^{\text{br}}_{D}$：关系集为 $\{0\}\cup[D]$，路径 $(0,r)$，$r\in[D]$ 由查询指定。目标是 $f_r(g(x))$，其中 $g:=f_0$。
- **块序**：同一关系的事实在 $\pi$ 中连续。**正序可分**：所有 $r_1$-事实都在所有 $r_2$-事实之前（块内顺序任意）。

---

## 2. 统一架构模型

### 2.1 算术与合并约定（沿用 MuRA App. A, Eq. 20–23）

- 每个标量 $p$ 比特，$p\ge\lceil\log N\rceil$。
- logit 先量化，再取 $\mathrm{Exp}_p$。
- 对不交集合 $T_1,T_2$，部分和可精确合并：$s(u;T_1\cup T_2)=s(u;T_1)+s(u;T_2)$，$Z(u;T_1\cup T_2)=Z(u;T_1)+Z(u;T_2)$。
- **Top-$B$ 合并恒等式**：在固定全序（分数，再按位置打破平局）下，
$$\mathrm{Top}_B(A\cup C)=\mathrm{Top}_B\big(\mathrm{Top}_B(A)\cup\mathrm{Top}_B(C)\big).$$
  对任意有限个不交集合同样成立。
- **记录**：$\mathrm{rec}(j):=(j,z_j)$，共 $(d+1)p$ 比特。由 $z_j$ 可以算出该位置全部头的 $K,V,K^{\text{idx}}$。

### 2.2 混合块 $\mathfrak B$

$$\mathfrak B=\mathcal R^{\text{post}}_{L_{\text{post}}}\circ\cdots\circ\mathcal R^{\text{post}}_1\circ\ \mathcal G\ \circ\mathcal R^{\text{pre}}_{L_{\text{pre}}}\circ\cdots\circ\mathcal R^{\text{pre}}_1 .$$

- **$\mathcal R$**：MuRA Def. 2.2 意义下的递归层或有界窗口层，$f,g$ 不受限，宽度 $d$ 包含层的全部持久状态。
- **$\mathcal G$**：唯一的全局层。层前表示记为 $z_i$（即规范中的 $u_i^{(0)}$）。$K,V,K^{\text{idx}}$ 由 $z$ **只算一次并冻结**。
- **局部集**：$\mathcal F(i)=\mathcal S_{\text{sink}}\cup\mathcal W_{\text{local}}(i)$，含 $i$ 自身。
- **远程候选集**：$\mathcal P(i)$（块因果可选集合）。
- **预算**：远程读取总数 $B$，即各 KV 组被选位置的并集大小。

### 2.3 三类全局层

**Class 1（一次路由 / 锁定索引）。**
$$S_i=\mathrm{Top}_B\{\varsigma(z_i,z_j):j\in\mathcal P(i)\},\qquad y_i=\Psi\big(z_i,\ \{\mathrm{rec}(j)\}_{j\in S_i\cup\mathcal F(i)},\ \mathrm{Dense}_i\big).$$
- $\varsigma$ 是任意二元打分，涵盖压缩索引器、块池化与 GQA 组级路由。
- $\mathrm{Dense}_i$ 是可选的一次性稠密读出，查询仅由 $z_i$ 给出，用来覆盖 HySparse 这类"稠密层 + top-$\kappa$"结构。
- $\Psi$ 任意，涵盖在 $S_i$ 上做 $T_{\text{compute}}$ 轮演化查询、门控与 MLP。
- 覆盖范围：DSA、QSA、NSA 的单次选择；Locked-Index Loop（$S_t\equiv S_1$）；Parallel 2-Group。

**Class 2（固定图扩展，$\kappa$-MuRA / Graph Machine）。**
- 边规则：$E_\ell(v)=\mathrm{Top}_{\kappa_\ell}\{\varsigma_\ell(z_v,z_u):u\le v\}$，**只依赖 $(z_v,z_u)$**。
- 递归邻域：$\mathcal N^{(\kappa_1..\kappa_r)}(i)=\bigcup_{t\in\mathcal N^{(\kappa_1..\kappa_{r-1})}(i)}E_r(t)$。
- 输出：$y_i=\Psi(z_i,\mathrm{Dense}_i,\{\mathrm{rec}(u)\}_{u\in\mathcal N^{\boldsymbol\kappa}(i)})$。
- MuRA Def. 3.2 是特例：$\mathrm{Dense}$ 为层 $A$，$\Psi$ 为若干 $S$ 层。

**Class 3（值条件 $T$ 轮重路由，本文）。** 令 $s^{(0)}_i=z_i$。对 $t=1..T$：
$$S_i^{(t)}=\mathrm{Top}_{B_t}\{\varsigma(I_t(s_i^{(t-1)}),k^{\text{idx}}_j)\},\qquad s_i^{(t)}=U_t\big(s_i^{(t-1)},\{\mathrm{rec}(j)\}_{j\in S^{(t)}_i\cup\mathcal F(i)}\big).$$
输出 $y_i=\Psi(s_i^{(T)})$，总预算 $B=\sum_tB_t$。

两个具体变体（与 `01_method_spec` 对齐；$T\ge3$ 时按自然方式推广）：

- **Variant R**：
  - $\Delta h^{(t)}=W_O\hat a^{(t)}$；
  - $\Delta_{\text{acc}}^{(t)}=(1-\eta_t)\Delta_{\text{acc}}^{(t-1)}+\alpha_t\Delta h^{(t)}$；
  - $u^{(t)}=\boldsymbol\lambda_{t+1}\odot u^{(0)}+\boldsymbol\gamma_{t+1}\odot\mathrm{Norm}(\Delta^{(t)}_{\text{acc}})$；
  - $q^{(t+1)}=(W_Q+B_{t+1}A_{t+1})u^{(t)}$；
  - 写回 $h=h^{(0)}+\sum_t\beta_t\Delta h^{(t)}$。
- **Variant H**：
  - $\tilde q^{(t+1)}_h=\lambda_h\tilde q^{(t)}_h+\gamma_{t+1,h}\,[B_HA_H\,\mathrm{Norm}_H(\hat a^{(t)})]_h$，$\lambda_h$ 为**逐头标量**；
  - 写回 $h=h^{(0)}+W_O\sum_t\boldsymbol\beta_t\odot\hat a^{(t)}$。

**范围声明。** 理论中的"块"只含**一份共享冻结 KV**。CLSA/GLM-5.4 式"跨层复用索引但每层重编 KV"实际上包含多个全局层，被选位置的深层表示会携带它自身的读取结果。这在形式上等价于深度为 $L$ 的固定图扩展，应当用 Class 2 的论证处理（树规模 $(B+w)^L$），不能直接套用 Class 1 的定理。

### 2.4 两个局部性层级

- **$[\mathsf U]$ 无限制**：pre/post 层为任意递归层。
- **$[\mathsf L]$ $\sigma$-隔离**：
  - pre 层总感受野 $R_{\text{pre}}\le\sigma$，因此每个事实 token 的 $z$ 只依赖本事实的内容与位置；
  - $N$ 处的 post 计算只依赖查询段与隔离带内 $R$ 个位置的全局层输出（逐 token MLP 时 $R=1$，MuRA 的 $S$ 层同样满足 $R=1$）；
  - $g_Q\ge R_{\text{pre}}+w_{\text{local}}+R$。

---

## 3. 定理 1（构造性上界）

**定理 1.** 设 $m,D\ge1$，$g_Q\ge w_{\text{local}}$，$\sigma\ge0$ 任意。存在一个 Class-3 块满足：
- $L_{\text{pre}}=1$（窗口 $\max(\ell,m+3)$ 的局部层），$L_{\text{post}}=0$；
- $T=m$，$B_t=1$（总远程读取 $B=m$）；
- 精度 $p=O(\log N)$；
- **对一切排列 $\pi$、一切 $f$、$x$、$\boldsymbol r$ 求解 $\mathrm{AOPC}_{n,D,m}$**。

两个具体实现：
- **(R)** Variant R：单头，$d_h=8$，$\eta_t=1$，宽度 $d=2m+14$；
- **(H)** Variant H：$H=m$ 个查询头（MQA），$d_h=8$，$\lambda\equiv1$，**无需遗忘门，也不重载 $W_Q/W_O$**；残差宽度 $2m+14$，头空间宽度 $8m$。

两种实现的宽度都与 $n$、$D$ 无关。

### 3.1 构造（Variant R）

**残差坐标**：
- $e_{\mathbb 1}$（常数）、$e_\phi$（事实标志）、$e_\psi$（查询标志）；
- 事实槽 $F=(\rho,\rho^2,\alpha,\alpha^2,\nu,\nu^2)$；
- 查询槽 $Q=(x,x^2,r_1,r_1^2,\dots,r_m,r_m^2)$；
- 工作区 $\Omega=(\omega_1,\omega_2,\omega_3)$，在 $h^{(0)}$ 中为 0。

**引理 1.1（局部绑定）。** 局部层可以取为窗口函数 $\Phi_{\text{loc}}$（MuRA 允许 $f,g$ 任意），定义如下：
- 在事实 $(r,j,v)$ 的 SEP 处输出 $e_{\mathbb 1}+e_\phi+F(r,j,v)$；
- 在 $\langle?\rangle$ 处输出 $e_{\mathbb 1}+e_\psi+Q(x,\boldsymbol r)$；
- 其余位置只输出 $e_{\mathbb 1}$。

它也可以用线性因果卷积实现：角色槽位不相交，任意长度为 $\ell$ 的窗口内每种角色至多出现一个 token。标志位不参与卷积，直接走残差。

**键、值、查询**（只用 NoPE 维；RoPE 维的查询置 0）：
$$k_i=(\alpha_i,\alpha_i^2,\rho_i,\rho_i^2,1,1-\phi_i),\qquad v_i=(\nu_i,\nu_i^2,\phi_i),$$
$$q(a,c;b,r';\Lambda)=a(2c,-1,0,0,-c^2,0)+b(0,0,2r',-1,-r'^2,0)+\Lambda(0,0,0,0,0,-1).$$

**引理 1.2（惩罚和打分）。**
$$\langle q,k_i\rangle=-a(\alpha_i-c)^2-b(\rho_i-r')^2-\Lambda(1-\phi_i).$$
对任意 $a,b,\Lambda>0$：
1. 目标（事实 $(r',c)$ 的 SEP）恰得 **0**；
2. 其余 token 得分 $\le-\min\{a,b,\Lambda\}$，因为各坐标都是整数；
3. 对键做逐 token 正缩放（QK-norm）、对查询做正缩放，或对各惩罚分量做不同的正缩放，都不改变"唯一最大值为 0"。

**引理 1.3（齐次读出）。** 若被注意集合中只有目标一个 $\phi=1$ 的 token，且其余 token 在值坐标上为 0，则注意输出为
$$w\,(\nu^\star,\nu^{\star2},1),\qquad w\in\Big(\tfrac{1}{1+|\mathcal F|},1\Big].$$
其中 $w>\tfrac{1}{1+|\mathcal F|}$ 来自：目标 logit 为 0，其余 logit $<0$。

**逐轮构造**（$c_0=x$，$w_0=1$）：
1. **第 1 轮**：$q^{(1)}=q(1,x;1,r_1;1)$，是 $u^{(0)}$ 的线性函数。
2. **第 $t\ge2$ 轮**：已知工作区 $\Omega=w_{t-1}(c_{t-1},c_{t-1}^2,1)$，取
   $$(W_Q+B_tA_t)u^{(t-1)}=q(w_{t-1},c_{t-1};1,r_t;1).$$
   展开即 $(2\omega_1,-\omega_3,2r_t,-1,-\omega_2-r_t^2,-1)$，对 $u$ 是线性的，且 $\operatorname{rank}(B_tA_t)\le8$。
3. **选择**：$S^{(t)}=\mathrm{Top}_1$，由引理 1.2 唯一确定为目标 SEP。目标一定存在，因为每个 $(r,j)$ 都有事实；目标一定可选，因为隔离带使所有事实都在局部窗口之外。
4. **读出**：$\mathcal F(N)$ 只含汇聚符与隔离带/查询 token，它们的值为 0。由引理 1.3 得 $a^{(t)}=w_t(c_t,c_t^2,1)$，$c_t=f_{r_t}(c_{t-1})$。
5. **更新**：$W_O$ 把 $a^{(t)}$ 写入 $\Omega$；取 $\eta_t=1$（覆写），$u^{(t)}=u^{(0)}+\Delta h^{(t)}$。
6. **写回**：$\beta_t=0$（$t<m$），$\alpha_m=1$。
7. **解码**：行 $a$ 读 $(2a\,\omega_1-a^2\omega_3)=w_m\big(c_m^2-(a-c_m)^2\big)$，唯一最大值在 $a=c_m$，间隔 $\ge w_m>0$。

**正确性（对轮数归纳）。** 第 $t$ 轮结束后 $\Omega=w_t(c_t,c_t^2,1)$。整个过程中，排列 $\pi$ 只影响"可选与否"，而所有事实都可选，所以构造**与序无关**。

**精度。** 所有被乘数是 $\le(n+D)^2$ 的整数乘以 $w\ge\frac1{1+|\mathcal F|}$。取网格 $\delta\le[8(1+|\mathcal F|)(n+D+1)^4]^{-1}$，得分误差 $<\frac12\min$ 间隔，所以 $p=O(\log(nD))=O(\log N)$ 足够。

### 3.2 鲁棒性（覆盖真实算子）

- **RMSNorm$_{\text{in}}$、QK-norm、RMSNorm$_\Delta$**：都是正缩放，并且 $(c,c^2,1)$ 是齐次的，由引理 1.2(3) 不受影响。
- **输出门 $\sigma(z)$**：令这 3 个值坐标的门 logit 相同，即可保持齐次。
- **ReLU 索引器**：加正偏移 $\varepsilon_0\in(0,\min\text{惩罚})$，例如 $\varepsilon_0=\frac{1}{4(1+|\mathcal F|)\kappa_K}$，其中 $\kappa_K$ 为键范数比，$\le\mathrm{poly}(n,D)$。这样目标 $>0$，其余 $\le0$。
- **$r=4$ 微块索引**：块与事实对齐（$\ell=r$）时，块键的惩罚整体平移一个常数；块内的非 SEP token 值为 0，读出仍然齐次。代价是 $B_t=1$ 块，即 4 个 token。

**引理 1.5（门泄漏）。** 若构造中"精确为 0/1"的门（$\eta_t,\beta_t,\gamma$ 以及门控）只被实现到误差 $\varepsilon\le1/P(N)$（$P$ 为某个多项式），那么查询中心是各轮实体的凸混合，满足
$$-A(j-\bar c)^2-V\quad(V\ge0\ \text{为方差项}),\qquad |\bar c-c_t|=O(\varepsilon mn/w).$$
目标得分 $\ge-O(A\varepsilon n^2)$，错误项 $\le-A/4$。乘上键范数比 $\kappa_K$ 后仍然保持 argmax。因此门 logit 取 $O(\log N)$ 即可，与 $p=O(\log N)$ 一致。

### 3.3 关于 $\eta_t$：$T\ge3$ 是否需要遗忘门

- **单头且 $\eta_t=0$ 时，本构造失效。** $W_O$ 跨轮共享，各轮的值都是同一类向量 $(v,v^2,1)$，于是
  $$\Delta_{\text{acc}}=\sum_s\alpha_sw_s(c_s,c_s^2,1).$$
  第 3 轮查询的打分变成 $-\sum_s a_s(j-c_s)^2$，最大值落在加权均值处，是错的。
- **不需要 $\eta_t$ 的稳健替代**：用 $H=m$ 个头。第 $t$ 轮由逐轮门 $z^{(t)}$（$B_t$ 的 $z$ 行）只打开头 $h_t$，$W_O$ 把头 $h_t$ 映射到独立槽位 $\Omega_t$，宽度 $3m+O(m)$。门泄漏按引理 1.5 处理。
- **异类构造（不推荐）**：若值中同时含 $(j,j^2)$，可以利用"伸缩和" $\sum_s(\nu_s-\alpha_s)=c_t-x$（因为 $\alpha_{s+1}=\nu_s$）在单头下消去叠加。但这需要各轮权重 $w_s$ 精确相等，数值上很脆弱。
- **结论**：论文中写"$T\ge3$ 时使用覆写（$\eta_t\!\approx\!1$）或逐轮正交头槽位"。

### 3.4 Variant H 的构造，以及是否必须访问 $u_0$

**构造 (H)**：
- $H=m$ 个头共享一个 KV 组；第 $t$ 轮由头 $h_t$ 的查询驱动索引（逐轮索引权重 $w^{(t)}$ 只读 $h_t$）。
- $\tilde q^{(1)}_{h_1}=q(1,x;1,r_1;1)$。
- 对 $t\ge2$，**预置** $\tilde q^{(1)}_{h_t}=q(0,\cdot;1,r_t;1)$：只含关系部分，其中 $r_t$ 是在 $W_Qu^{(0)}$ 的计算中一次性写入的。
- $\lambda_h\equiv1$；$\gamma_{t,h}=\mathbb 1[h=h_t]$；$[B_HA_H\hat a^{(t-1)}]_{h_t}=(2\omega_1,-\omega_3,0,0,-\omega_2,0)$，读自 $\hat a^{(t-1)}_{h_{t-1}}$。
- 于是 $\tilde q^{(t)}_{h_t}=q(w_{t-1},c_{t-1};1,r_t;1)$。
- 写回时只令 $\boldsymbol\beta_m$ 在头 $h_m$ 的块上非零。其余头在各轮的读出都被 $\beta$ 和 $B_H$ 忽略。
- 证明与 §3.1 相同。

**问"Variant H 是否需要 $u_0$ 来读 $r_2..r_m$"的答案：**
- $r_{2..m}$ 这份信息必须存在于某个跨轮持久的状态中。
- Variant H 永不回看 $u_0$，因此必须在 $\tilde q^{(1)}$ 中预置（需要 $H\ge m$），或者通过 $\mathcal F(N)\ni N$ 由一个自读头每轮读回查询 token 的值。后者只占局部读取，不占远程预算。
- **单头、标量 $\lambda$、无自读时**：第 2 轮查询为 $\lambda q^{(1)}+\gamma\,\Delta(\hat a^{(1)})$，而 $\hat a^{(1)}$ 只含被读事实 $(r_1,x,c_1)$，不含 $r_2$。唯一出路是把 $r_2$ 以 $\varepsilon$ 级小分量藏进 $q^{(1)}$（不能改变第 1 轮的 argmax），再用 $\Delta$ 精确对消 $\lambda q^{(1)}$ 的主分量。这需要 $w_1$ 精确已知，数值精度苛刻，并且对归一化不稳健。
- **建议**：P0.4 的 Variant H 参数化保证 $H\ge m$ 个可独立预置的头，或者显式保留自读头。

### 3.5 规范中需要修订的点

1. **模式 I（$S_2\cap S_1=\varnothing$）**：当路径重访同一事实时（例如 $f_r(x)=x$ 且 $r_2=r_1$），定理 1 失败。需要改为允许重选（例如模式 II 不加互斥），或者把"不重访"写成任务假设。P1 的环长 $\ge k+2$ 能避开单关系的情形，但分支路径仍可能重访。
2. **$\beta_t$**：初始化为 $1-\alpha_0$ 没有问题，但表达力要求它学到 0，或者各轮输出写入正交槽位。
3. **查询前隔离带 $g_Q\ge w_{\text{local}}+r$**：否则局部窗口内的错误事实会以正权重混入读出。

---

## 4. 定理 2（Class 1 下界：一次路由与锁定索引循环）

### 4.1 无条件版本（$[\mathsf U]$，块序）

**定理 2A.** 设 $\mathfrak B$ 为 Class-1 块：
- $L_{\text{pre}}$ 和 $L_{\text{post}}$ 为任意递归层；
- 允许任意 $T_{\text{compute}}$ 轮锁定索引循环和一次性稠密读出；
- 宽度 $d$，精度 $p\ge\log N$，远程预算 $B$；
- 查询段从 $x$ 到末位共 $q$ 个位置；$g_Q\ge w_{\text{local}}$。

若 $\mathfrak B$ 在**某一个块序** $\pi$（正序或逆序均可）上，对定路径族 $D=2$、$\boldsymbol r=(1,2)$ 正确，则
$$C_1^{\mathsf U}:=pd\,(2L_{\text{pre}}+L_{\text{post}})+q\,p\,\big(2d+B(d+1)\big)\ \ge\ c\sqrt n .$$
由于 AOPC 要求对一切 $\pi$ 正确，这个界对 AOPC 成立。

**证明（三方单向 NOF 归约）。** 记内层表 $g_1:=f_1$，外层表 $g_2:=f_2$，目标为 $g_2(g_1(x))$。令 NOF 的 $f_{\text{NOF},2}:=g_1$，$f_{\text{NOF},1}:=g_2$：

| 玩家 | 知道 | 不知道 |
|---|---|---|
| $P_3$ | $g_1,g_2$ | $x$ |
| $P_2$ | $g_2,x$ | $g_1$ |
| $P_1$ | $g_1,x$ | $g_2$ |

模型、嵌入和公共 token 都是公开的。块边界记为 $b$，第二块末端记为 $e$，$U=[N_x,N]$ 为查询段位置。

- **$P_3$ 先发言**：广播全部 $L_{\text{pre}}$ 层在 $b$ 和 $e$ 处的状态，以及全部 $L_{\text{post}}$ 层在 $N_x-1$ 处的状态，共 $pd(2L_{\text{pre}}+L_{\text{post}})$ 比特。
  - **注意：必须传全部层的状态。** 第 $\ell$ 层在 $b+1$ 处的输入依赖第 $\ell-1$ 层在 $b$ 处的状态。
- **$P_2$**：由自己知道的表（$g_2$）重算其所在块的 $z$——从头算，或从 $b$ 处状态继续算；再由 $e$ 处状态算出隔离带与查询段的 $z_u$。对每个 $u\in U$，发送：
  - 稠密部分和 $(s_j,Z_j)$，覆盖 $g_2$ 块，不超过 $2dp$；
  - $g_2$ 块内的 $\mathrm{Top}_B$ 候选（在 $u$ 的索引查询下，按组取并集）及其记录，不超过 $B(d+1)p$。
- **$P_1$**：同样重算 $g_1$ 块、隔离带与查询段。对每个 $u$：
  - 计算自己的候选，用合并恒等式与 $P_2$ 的候选合并，得到**精确的** $S_u$ 以及 $S_u\cup\mathcal F(u)$ 的全部记录；
  - 由于路由锁定，$T_{\text{compute}}$ 轮演化查询只作用于这些记录与 $z_u$，$P_1$ 可以精确复算；
  - 稠密读出用部分和合并（Eq. 23）；
  - 再从 $N_x-1$ 处的 post 状态出发，依次推进 $u\in U$，输出 $g_2(g_1(x))$。

总通信量为 $C_1^{\mathsf U}$。三方单向 NOF 的 2-复合需要 $\Omega(\sqrt n)$ 比特（Viola–Wigderson Thm 3.2 的确定性推论，见 MuRA App. B 的实例化）。∎

**关于"是否尊重任意序"。**
- 在 $[\mathsf U]$ 下，若 $\pi$ 有 $s$ 次块交替，$P_3$ 需要发 $(s+1)L_{\text{pre}}$ 组状态，界退化为 $pd((s+1)L_{\text{pre}}+\cdots)\ge c\sqrt n$。
- 这不是证明的缺陷，而是**必然现象**。反例：若每条 $g_1$-事实 $(j,g_1(j))$ 紧邻 $g_2$-事实 $(g_1(j),\cdot)$，一个窗口为 $2\ell$ 的 pre 层即可在本地算出 $g_2(g_1(j))$，此时 Class 1 用 $B=1$ 就能解。
- 因此无条件下界只能对"不友好序"成立，而 AOPC 的"一切序"恰好包含这些序。

**能否得到 $\Omega(n)$？** 走 NOF 路线不可能。三方单向指针跳跃已有 $o(n)$ 协议（Pudlák–Rödl–Sgall 1997；Brody–Chakrabarti 2008，$O(n\log\log n/\log n)$ 量级），所以 $\Omega(\sqrt n)$ 已是此技术的既有最好结果。要得到更强的界，需要局部性假设，见 2B。

### 4.2 隔离版本（$[\mathsf L]$，任意序，紧界）

**定理 2B.** 在 $[\mathsf L]$ 下（每个事实 token 的 $z$ 只依赖本事实；$N$ 处输出只依赖 $R$ 个查询段/隔离带位置），若 Class-1 块对定路径族在**任意一个** $\pi$ 上正确，则
$$R\big(2dp+B(\lceil\log N\rceil+\lceil\log n\rceil)\big)\ \ge\ n\log n .$$
并且对固定的 $R$，这个界在常数倍内是紧的：取 $T_{\text{compute}}=2$、$B=n+1$、$d=O(1)$ 的锁定循环即可求解。

**证明（两方 Bob→Alice→Bob）。**
- **分工**：Alice 知道外层表 $g_2$；Bob 知道内层表 $g_1$ 和 $x$。
- **Bob 发 $x$**。在 $[\mathsf L]$ 下，查询段的 $z$ 只依赖 $x$ 与公共 token，**与 $g_1$ 无关**，所以 Alice 能自己算出全部 $R$ 个位置的索引查询和稠密查询。
- **Alice 回复**：每个位置的稠密部分和，以及 $g_2$ 事实中的 Top-$B$ 候选。在 $[\mathsf L]$ 下，记录只需 (位置, 值) 两项，因为事实的 $z$ 由其内容决定。
- **Bob**：合并后精确复算锁定循环与 post 计算，并输出结果。

**下界论证**：固定 $x$，Alice 的回复是 $g_2$ 的函数。Bob 的 $g_1$ 可以让 $y=g_1(x)$ 取遍 $[n]$，而 Bob 必须输出 $g_2(y)$。所以回复必须对 $g_2$ 是单射，长度 $\ge\log n^n=n\log n$。

**紧性**：
- 索引对一切 $r=2$ 事实给 0 分，对 $(1,x)$ 给 0 分，对其余 $\le-1$。于是 $S_N$ 包含 $g_1$ 中 $x$ 的事实和全部 $g_2$ 事实。
- 锁定第 1 轮读出 $c_1$，锁定第 2 轮在同一个 $S_N$ 内读出 $g_2(c_1)$。打分同引理 1.2。∎

**解读**：在 SWA 隔离的混合块中，一次路由（以及锁定循环）**必须近似整表搬运**，例如 $B\gtrsim n\log n/(2p)-d/\log n$。这是验证计划中"鸽巢封死"说法的严格版本。

### 4.3 MuRA 容量公式勘误（建议在正文脚注中写明）

MuRA Eq. (24) 只传 $h^{\text{pre},L_{\text{pre}}}_n$；当 $L_{\text{pre}}\ge2$ 时，这不足以重算后缀。

**反例**：$L_{\text{pre}}=2n$，宽度 $O(1)$，$p=O(\log n)$。
- 第 $\ell\le n$ 层在扫过 $f_1$ 表时把 $f_1(\ell)$ 存入状态；在 $f_2$ 表中值等于 $\ell$ 的 token 上，写入 $f_1(\ell)$。
- 第 $n+\ell$ 层存储 $f_1(f_2(\ell))$，在查询 $x=\ell$ 处写出。
- 结果：$\kappa=L_{\text{post}}=0$，而 $C(\mathfrak B)=pd(0+0+1)=O(\log n)$，与 Thm 2.7 矛盾。

**修正**：容量应加上 $2pd\,L_{\text{pre}}$（Thm 3.4 应加上 $(m+1)pd\,L_{\text{pre}}$）。结论的量级不变，但我们的容量定义**必须**计入 $L_{\text{pre}}$。

---

## 5. 定理 3（Class 2 下界：$\kappa$-MuRA / 固定图扩展）

### 5.1 (a) 序分离：正序下，任意跳数的 MuRA 都退化为 Class 1

**定理 3(a).** 设 $\mathfrak B$ 为任意 Class-2 块：
- 含完整的 $O(N^2)$ 稠密层 $A$；
- 任意深度 $m'$、任意宽度 $\boldsymbol\kappa$、$h$ 个头。

令 $\Lambda'_{\boldsymbol\kappa}:=\sum_{\ell=0}^{m'}\prod_{i\le\ell}\kappa_i$。对定路径族 $D=2$、$\boldsymbol r=(1,2)$，有：

- **$[\mathsf U]$**：若在正序块序 $\pi_{\text{fwd}}$（$[g_1\text{ 块}][g_2\text{ 块}][x]$）上正确，则
  $$pd(2L_{\text{pre}}+L_{\text{post}})+q\,p\big(2d+h\Lambda'_{\boldsymbol\kappa}(d+1)\big)\ge c\sqrt n .$$
- **$[\mathsf L]$**：若在**任一正序可分**的 $\pi$ 上正确，则
  $$2dp+h\Lambda'_{\boldsymbol\kappa}(\lceil\log N\rceil+\lceil\log n\rceil)\ge n\log n .$$

相比之下，在逆序下 $\boldsymbol\kappa=(1,1)$ 就能以 $O(\log N)$ 容量求解（MuRA Thm 3.3）。

**证明。** 玩家与 4.1 节相同：$P_1$ 知道 $g_1$（第一块），$P_2$ 知道 $g_2$（第二块、隔离带与查询段）。

1. **关键结构事实**：$P_1$ 区域中节点的所有前驱都在 $P_1$ 区域（或公共汇聚符）里。因此任何扩展路径的形状都是 "$P_2$ 区域 $\to\cdots\to$ $P_2$ 区域 $\to$ $P_1$ 区域 $\to\cdots$"，**一旦进入 $P_1$ 区域就不会返回**。
2. **$P_2$ 的消息**：在自己区域内，从根 $u\in U$ 出发做"受限闭包"——每个节点 $v$ 取 $P_2$ 侧的 $\mathrm{Top}_{\kappa_\ell}$，逐层展开，总节点数 $\le\Lambda'_{\boldsymbol\kappa}$。发送每个闭包节点的记录（$z_v$ 给出 $v$ 对 $A$ 的查询），以及 $A$ 在 $u$ 处的 $P_2$ 侧部分和。
3. **$P_1$ 的复原**：按层对每个真实节点 $v$ 合并 $P_1$ 侧候选与 $P_2$ 侧候选，得到精确的 $E_\ell(v)$。由合并恒等式，真实邻居中属于 $P_2$ 区域的部分必定在闭包里；属于 $P_1$ 区域的部分以及其后的全部扩展，$P_1$ 都能自行计算。
4. **为什么 $A$ 的稠密计算帮不上忙**：$A$ 在中间位置的输出只进入该位置的残差，不进入 KV（KV 由 $z$ 算出），因此到不了 $N$。若 post 层为递归层，则由 $P_3$ 的状态覆盖。
5. **收尾**：$[\mathsf U]$ 下套用 NOF 得到 $\Omega(\sqrt n)$；$[\mathsf L]$ 下由 Bob 先发 $x$，再由 Alice（即 $P_2$）回复，得到 $n\log n$。∎

**对 `02` 说法的修订**："正序下有效通路严格为 0"原本只是对 MuRA 构造的描述，现在已升级为针对**一切**此类块的下界。但"随机打乱下仅 $1/k!$ 合法"只适用于 MuRA 的构造，**不是下界**，不得写成定理。

### 5.2 (b) 关系分支分离：即使在任意序（含逆序）下也成立

**定理 3(b).** 取分支族 $\mathcal F^{\text{br}}_D$（目标 $f_r(g(x))$），$[\mathsf L]$，$\pi$ 任意。对 Class-2 块，令
$$K_{\text{tot}}:=\sum_{\ell=1}^{m'-1}\sum_{s=\ell+1}^{m'}\prod_{i=\ell+1}^{s}\kappa_i,$$
即挂在一个深度为 $\ell$ 的节点下方、**不知道 $r$** 的子树规模，对所有可能的深度求和；$m'=2$ 时 $K_{\text{tot}}=\kappa_2$。再令 $c_1:=2dp+h\Lambda'_{\boldsymbol\kappa}(\lceil\log N\rceil+\lceil\log n\rceil)$。若块正确，则
$$c_1\ \ge\ (n-1)\Big[\log n-\frac{hK_{\text{tot}}\big(\lceil\log N\rceil+\lceil\log n\rceil+\lceil\log(K_{\text{tot}}+1)\rceil\big)}{D}\Big].$$

**推论**：若 $N\le n^3$ 且 $hK_{\text{tot}}\le D/8$，则 $c_1\ge(n-1)\log n/4$。

**对照**：Class 3 用 $T=2$、$B=2$、$d=O(1)$ 即可求解（定理 1）。MuRA 要么让不知道 $r$ 的预算达到 $\Omega(D)$（取 $\kappa_2=D$ 时上界成立，所以阈值 $\Theta(D)$ 是紧的），要么付出 $\tilde\Omega(n)$ 的容量。

**证明。**

*步骤 1：困难子族。* 固定 $x$ 和 $y_0$，令 $g(x)=y$，$g(x')=y_0$（$x'\ne x$），$y\in[n]\setminus\{y_0\}$；$f\in[n]^{[n]\times[D]}$ 任意。此时只有事实 $t^\star=(0,x,y)$ 依赖 $y$。

*步骤 2：两段式模拟。* 记 $P_A$ 为属性事实区域。
- **$M_1(f,r)$**：从 $N$ 出发的闭包，**不经过 $t^\star$ 展开**。每个节点取除 $t^\star$ 之外全部候选中的 Top-$\kappa$（Alice 掌握 $P_A$、固定的 $g$-事实与公共 token，能全部算出）。$M_1$ 包含这些候选的记录，以及 $A$ 在 $N$ 处的 $P_A$ 部分和。由于 $N$ 的查询依赖 $r$，而 $t^\star$ 不在其中，$M_1$ 是 $(f,r)$ 的函数，长度 $\le c_1$。
- **$M_2(f,y)$**：对每个可能的出现深度 $\ell$，记录以 $t^\star$ 为根的**真实**子树。$t^\star$ 的查询只依赖其内容 $(0,x,y)$；子树全部位于 $t^\star$ 之前，**与 $r$ 无关**。所以 $M_2$ 是 $(f,y)$ 的函数。
- **Bob 的复原**：Bob 知道 $(y,r)$，补上 $t^\star$ 的得分并逐层合并，就能精确复原 $\mathcal N^{\boldsymbol\kappa}(N)$ 与 $A_N$，因此 $\mathrm{Out}=\mathrm{Dec}(y,r,M_1(f,r),M_2(f,y))$。
- **对序的要求**：上述论证不依赖序——若 $P_A$ 节点的前驱中含 $t^\star$，Bob 在合并时补上即可。

*步骤 3：熵计数。* 取 $f$ 均匀随机。对一切 $y\ne y_0$ 和一切 $r$，$f(y,r)$ 由 $(M_1(f,r))_{r\in[D]}$ 与 $(M_2(f,y))_y$ 决定。
- 在 $[\mathsf L]$ 下，$M_2$ 只由 (父指针, 位置, 值) 三元组列表决定，因此 $H(M_2)\le hK_{\text{tot}}(\lceil\log N\rceil+\lceil\log n\rceil+\lceil\log(K_{\text{tot}}+1)\rceil)$。
- 于是
  $$(n-1)D\log n\le D\,c_1+(n-1)H(M_2),$$
  整理即得定理。∎

**隔离假设的必要性（packing 反例）。** 若同一实体的 $D$ 条事实连续出现，且 pre 层窗口 $\ge D\ell$、宽度 $d\gtrsim D$，则它们可以被打包进最后一个 token，此时 $\kappa_2=1$ 就够。所以准确的说法是：**MuRA 必须在"不知道 $r$ 的检索预算"或"宽度"之一上付出 $\Omega(D)$**；在隔离条件下，只剩预算这一条路。

---

## 6. 定理 5（新增：轮数层级 $T\Leftrightarrow T$ 跳）

**定理 5.** 任意 Class-3 块（$[\mathsf U]$，任意 $B_t$、$d$、$p$），若用 $T$ 轮对定路径族 $D=T{+}1$ 的 $(T{+}1)$-跳 AOPC 在某一块序上正确，则
$$pd\big[(T+1)L_{\text{pre}}+L_{\text{post}}+6qT(B+1)\big]\ \ge\ c_T\,n^{1/(T+1)},\qquad B=\textstyle\sum_tB_t .$$
与定理 1 合起来：**$T$ 轮恰好能做 $T$ 跳**。$T=1$ 时退化为定理 2A。

**证明（$T+2$ 方 NOF）。** 块序为 $[f_1]\cdots[f_{T+1}][x]$，目标 $f_1\circ\cdots\circ f_{T+1}(x)$，$P_i$ 不知道 $f_i$，$P_{T+2}$ 不知道 $x$。
1. $P_{T+2}$ 广播 $T+1$ 个块边界上的全部 pre 状态，以及 $N_x-1$ 处的全部 post 状态。
2. 第 $t$ 轮由 $P_{T+2-t}$ 开启：它在除 $f_{T+2-t}$ 块之外的全部位置上计算 Top-$B_t$ 候选，并转发当前循环状态 $s^{(t-1)}_u$ 与已累积的记录。
3. $P_{T+1-t}$ 知道缺失的那一块，合并得到精确的 $S^{(t)}$，算出 $s^{(t)}_u$，再开启下一轮。
4. 第 $T$ 轮由 $P_1$ 收尾，并完成 post 计算。

单向发言顺序 $P_{T+2}\to\cdots\to P_1$ 与此流程吻合。$(T+2)$ 方 NOF 的 $(T+1)$-复合需要 $\Omega_T(n^{1/(T+1)})$ 比特（Viola–Wigderson）。∎

**论文含义**："循环深度"是一项**独立于物理层数 $L$ 和读取宽度 $B$** 的资源：增大 $B$（多项式以下）或加任意多递归层，都不能替代一轮值条件重路由。

---

## 7. 命题 4（多跳噪声与稀释：诚实版本）

设一次读取的候选集为 $\mathcal C$，目标为 $j^\star$，logit 间隔为 $\Delta_j=\ell_{j^\star}-\ell_j$。

**命题 4.** 
1. **间隔谱恒等式（无假设）**：
   $$w^\star=\Big(1+\sum_{j\in\mathcal C\setminus j^\star}e^{-\Delta_j}\Big)^{-1},\qquad o=w^\star v^\star+(1-w^\star)\tilde v,\quad \tilde v\in\mathrm{conv}\{v_j\}_{j\ne j^\star}.$$
2. **稠密注意力**：若有 $M$ 个诱饵的间隔 $\le\Delta$，则 $w^\star\le(1+Me^{-\Delta})^{-1}$。若 logit 有界 $|\ell|\le R$（QK-norm），则对任何查询都有 $w^\star\le e^{2R}/(e^{2R}+|\mathcal C|-1)$。因此稀释量级是 $\Theta(e^{\Delta}/M)$（当 $M\gg e^{\Delta}$ 时），**不是 $O(1/M)$**。
3. **Top-$k$**：若 $j^\star\in S$，且 $S\cup\mathcal F$ 内间隔 $\ge\Delta\ge0$，则 $w^\star\ge(1+(k-1+|\mathcal F|)e^{-\Delta})^{-1}\ge(k+|\mathcal F|)^{-1}$，**与 $M$、$N$ 无关**。
4. **跳间间隔传递**（线性查询 $q'=Wo+b$）：对下一跳目标 $k^{\star\star}$ 和任一竞争者 $k'$，
   $$\langle q',k^{\star\star}-k'\rangle\ \ge\ w^\star\Delta'_{\text{clean}}-(1-w^\star)L,\qquad L:=\max_{j\ne j^\star}|\langle Wv_j,k^{\star\star}-k'\rangle| .$$
   **存在诱饵链使等号成立**：诱饵的值经 $W$ 后正好指向 $k'$。因此当 $w^\star<w_{\text{crit}}=L/(\Delta'_{\text{clean}}+L)$ 时，下一跳会选错。稠密注意力在 $M\gtrsim e^{\Delta}(1/w_{\text{crit}}-1)$ 时越过这个阈值；Top-$k$ 不受 $M$ 影响。
5. **"指数腐蚀"的有效范围**：
   - 只有当查询**不经归一化**时，下一跳可用的 logit 幅度才按 $\prod_tw_t^\star$ 衰减，即 $T$ 跳指数衰减。
   - 存在 RMSNorm$_q$ 或 RMSNorm$_\Delta$ 时（Qwen3.5 与本文 Variant R/H 都有），幅度被恢复，正确的表述是**逐跳阈值 + 并联界** $\Pr[\text{fail}]\le\sum_t\Pr[\text{hop }t\text{ fails}]$。
   - 反例：对称置换链在均值扣除并归一化之后**完全不累积**误差。

**必须写明的诚实注记**：
- (i) 若诱饵是随机的而非对抗的，扣均值后的信干比约为 $e^{\Delta}/(\sigma\sqrt M)$，阈值放宽到 $M\sim e^{2\Delta}$。
- (ii) Top-$k$ 并非对 $M$ 免疫：在索引噪声下，失败概率约为 $\Pr[\mathrm{rank}(j^\star)>k]\lesssim (M/k)\,e^{-\Delta^2/2\sigma^2}$。
- (iii) 若稠密注意力的 logit 按 $\log N$ 缩放，$R$ 增长为 $\Theta(\log N)$，第 2 点的差距随之消失。因此对比中**必须包含**基线 8 的 $+\log N$ 版本。
- (iv) 实际意义取决于诱饵的**间隔谱**，应作为 P0 探针去实测，不能只靠这个命题断言。

---

## 8. 分离总表与论文措辞

| 设定 | Class 1（锁定索引，任意 $T_{\text{compute}}$） | Class 2（$\kappa$-MuRA，任意 $m'$） | Class 3（$T$ 轮，本文） |
|---|---|---|---|
| 2 跳，每跳出度 1，逆序 | $\Omega(\sqrt n)$ [U] / $\Omega(n\log n)$ 紧 [L] | $O(\log N)$（MuRA Thm 3.3） | $O(\log N)$，$B=2$ |
| 2 跳，正序 | 同上 | $\Omega(\sqrt n)$ [U] / $\Omega(n\log n)$ [L] | $O(\log N)$，$B=2$ |
| 分支 $D$，任意序 | 同上 | $\tilde\Omega(n)$，除非 $hK_{\text{tot}}\gtrsim D/8$ [L] | $O(\log N)$，$B=2$ |
| $k$ 跳 | — | 逆序需 $m'\ge k$（MuRA Thm 3.4） | $T=k$ 可解；$T=k-1$ 需 $n^{1/k}$ |

**可以主张**：
- 值条件重路由在任意序和分支下，以 $O(m\log N)$ 容量求解；
- 锁定索引、Parallel 2-Group 和 MuRA 在相应设定下有严格下界；
- 轮数层级。

**禁止主张**：
- "MuRA 在乱序下成功率为 $1/k!$"（这不是下界）；
- "跨跳指数腐蚀"（在有 QK-norm 时不成立）；
- 引用 Depth-Cache Thm 3.9（全局 Top-$B$ 违反其 Def. 4.6）；
- 把基线 4（共享 KV、独立重路由的 +1 稀疏层）的失败写成理论预言——它属于 Class 3，展开后与 $T=2$ 表达力等价，差异只能落在参数量、KV 和带宽上。

---

## 9. 勘误清单

| 来源 | 问题 | 修订 |
|---|---|---|
| MuRA Thm 2.7/3.4 | 容量漏计 $L_{\text{pre}}$，有反例 | 加上 $2pdL_{\text{pre}}$（Thm 3.4 为 $(m+1)pdL_{\text{pre}}$） |
| `01` 模式 I | 路径重访同一事实时失效 | 允许重选，或加入"不重访"假设 |
| `01` $T\ge3$ | 单头不覆写时各轮实体叠加 | $\eta_t\approx1$，或 $H\ge m$ 头正交槽位 |
| `01` Variant H | 单头标量 $\lambda$ 无法携带 $r_{2..m}$ | $H\ge m$ 个预置头，或保留自读头 |
| `01` 索引器 | ReLU 会抹掉负的惩罚分 | 加正偏移 $\varepsilon_0$ |
| `02` §2.1 / §2.3 | "0 通路"、"$1/k!$"只是对构造的描述 | 改为引用定理 3(a)/(b) 与定理 5 |
| `04` §1.2 | "鸽巢封死"是启发式说法 | 引用定理 2B：$R(2dp+B\log(Nn))\ge n\log n$ |
| `04` 基线 4 | 与 $T=2$ 表达力等价 | 只作为效率对照，不作为表达力对照 |
