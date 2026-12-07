# LoopAttention 系统与内核工程规范（P0–P3，8×H200）

我没有修改任何文件。`reviews/claude_04_systems_and_kernels.md` 是空文件，所以本文不对照任何已有的系统评审。下面所有时间都是 roofline 估算，各项假设的实现效率在 §1 列出。Day-0 必须实测的未知量在 §7 列出，其中最关键的是 **ρ**。

---

## 0. 结论速览

| 问题 | 结论 |
|---|---|
| `[B,4,N,N/4]` FP32 的显存 | 原题的 "128K 时 17.2 GB" 少算了 4 倍。128K 时元素数是 17.2 G，FP32 下是 **68.7 GB**。17.2 GB 是 64K 时的数值。32K 时为 4.3 GB。 |
| Stage-1b KL 能否做到 O(N) | 能。前向的 KL 可以拆成 5 个可逐行累加的统计量，**单遍就能得到 loss**。对索引器求梯度需要行归一化常数，所以**必须走第二遍**。总共两个 Triton kernel，每个（层，轮）约 9.9 TFLOP。 |
| d_h=256 能否放进 SMEM | `BLOCK_M=32 个 query × 4 头 = 128 行`、`BLOCK_N=64`、2 级流水，约 **184 KB < 227 KB**，可以。`BLOCK_M=64 × 4 头` 需要约 256 KB，放不下。 |
| Stage-1b 0.5B token @32K | 理想值 **5.3 GPU-h**，实际估 **8–10 GPU-h**，在 8 卡上约 **1–1.3 h**。很便宜，建议直接加到 1.5–2B token，与 QSA/DSA 的 2B 对齐。 |
| NSA/DSA/QSA 如何解决 q_len=N 的训练问题 | **它们靠的是大 G**。NSA 每组 16 个头；DSA 用 MLA 的 MQA 模式，128 个头共享一份 latent；HySparse2 在论文里写明，为了 token 稀疏核的效率把 GQA 改成了 **MQA（64/1）**。QSA 只提到有一个融合 kernel，pp.6–10 没有给出细节。我们是 **G=4**，属于这些设计都没有覆盖的情形。 |
| G=4 补齐到 16 浪费 75% Tensor Core，是不是瓶颈 | **不是。** 逐 query gather 的算术强度约 4 FLOP/B，远低于 H200 的 ridge 点（约 206），受限于 L2/HBM 字节。真正的问题是每个 query 都要各自重新搬约 1.1 MB 的 KV。解法是做**字节复用**：16 个 query × 4 头 = 64 行组成一个 tile，对它们所选微块的**并集**做 gather，再用逐 query 的位掩码遮蔽。ZHA 脚注 7 描述的正是这种做法。 |
| Stage 2 用 2B token 训练的时间 | 32K：**约 8.3 h（理想），约 11 h（实际），约 86 GPU-h**。64K：**约 8.7 h / 约 11.5 h**。线性层占 step 的 65–70%，所以稀疏内核只是锦上添花。即使退回 FlexAttention，32K 也只要约 13 h。 |
| 索引器选型 | **单级 r=4 共享压缩键（与 QSA 相同）**。两级 r=16→r=4 在 ≤128K 时每步只能省约 5%，到 ≥512K 才值得做。 |
| Variant H 两轮 decode | 128K、batch 1：相对单轮 QSA 端到端 **+6%**（Variant R 为 +16%）。batch 16：H **+13%**，R **+20%**。R4 风险项里的 "1.38× 慢" 只是注意力子系统单测的数字。 |
| Doc T=1 / Query T=2 如何做到零偏移 | 训练时每条序列采样切分点 s，**i<s 的 token 精确走 T=1 路径**。K1 预算对所有 token 固定，round-2 只对 [s, N) 启动。对文档 token 来说，训练和推理逐 token 是同一个算子，所以后面 7 个全局层和 24 个 GDN 层看到的输入分布也完全一致。 |

---

## 1. 硬件、模型常数与显存账

**H200 SXM**
- BF16 稠密 989 TFLOPS，FP8 1979 TFLOPS。
- HBM3e 4.8 TB/s，decode 按 4.2 TB/s 有效带宽计。
- L2 50 MB，实测带宽按约 6 TB/s 计（需 Day-0 测）。
- 132 个 SM，每个 CTA 最多 227 KB SMEM，每个 SM 有 64K 个寄存器。

**Qwen3.5-4B-Base（需从 config 核实）**
- 32 层：8 个全局层（L3, 7, …, 31）加 24 个 GDN 层。
- H_q=16，H_kv=4，d_h=256。
- 用于计 FLOPs 的参数量 P≈4.0B（约 3.4B 非嵌入参数 + 0.64B tied lm_head）。
- Variant R 额外增加 8 层 × 31.5M ≈ 0.25B 参数。Variant H 只增加约 0.013B。

**实现效率假设**
- 大 GEMM：训练 400 TFLOPS，前向 600 TFLOPS。
- FA3 hdim256：fwd 约 550，fwd+bwd 平均约 450 TFLOPS。
- 自写 Triton（含 gather 和 mask）：250–350 TFLOPS。
- `torch.topk`：约 200 G elem/s（需实测）。

| 张量 | 32K | 64K | 128K |
|---|---|---|---|
| `[1,16,N,N]` bf16（稠密 P） | 34.4 GB | 137 GB | 550 GB |
| `[1,4,N,N/4]` fp32（组级池化 teacher） | 4.3 GB | 17.2 GB | **68.7 GB** |
| 每层 KV（bf16，4 头 × 512 维 × 2B = 4 KB/token） | 134 MB | 268 MB | 537 MB |
| 每层 r=4 索引键（128 维，fp8 / bf16） | 1.05 / 2.1 MB | 2.1 / 4.2 MB | 4.19 / 8.4 MB |
| 每 token logits（vocab 约 248K，fp32） | **32 GB**（必须分块 CE） | 65 GB | 130 GB |

32K 时，单个（层，轮）的 `[4,N,N/4]` 可以按 query 分块临时物化。这条路径**只用作 N≤16K 的正确性 oracle**，不进入训练主路径。

---

## 2. Stage-1b：Flash-LSE 在线 Block-MaxPool KL 蒸馏内核

### 2.1 数学分解：为什么 loss 单遍可得、梯度必须两遍

对 query i、组 g，有效块集合为
V_i = {b : b ≥ 1, 4b+3 ≤ i−64}。b=0 是 sink 块，属于固定集 F，不参与竞争。

Teacher 未归一化值：

ā_b = max_{j∈b} Σ_{h∈H_g} exp(s_{h,j} − LSE_h)

其中 LSE_h 直接取 FA3 前向输出的 `softmax_lse`，所以 P 是真实的注意力概率。

记 Z = Σ_b ā_b，â = ā/Z，学生分数为 I_b，则

KL = Σ â log â − Σ â I + LSE(I) = **A/Z − log Z − C/Z + LSE_I**

其中 A = Σ ā log ā，C = Σ ā I，LSE_I 用在线 (m, l) 维护。这 5 个量都可以逐 tile 累加，因此**前向 loss 只需单遍**，不需要两遍归一化。

梯度为 ∂KL/∂I_b = softmax(I)_b − ā_b/Z。dq_idx 由行内持有，可以在单遍里用两个累加器完成。但共享压缩键的梯度 dk̄_b = Σ_i (…)·q_i 是**跨行的列归约**，每一项系数都要用到该行最终的 Z_i 和 LSE_I。所以必须分两遍：
- **Kernel A**：计算统计量和 loss；
- **Kernel B**：重算 teacher 与 student，输出梯度。

另外，ā 是对"头求和之后"再做 max，而 max 不满足按头重标定。因此 A 无法融合进 FA 的在线前向，需要单独一遍 QK 计算，且只需要 QK，不需要 PV。

### 2.2 Kernel A：统计量与 loss（Triton 伪代码）

```python
@triton.jit
def idx_kl_fwd(Q, K, LSE,          # Q:[B,16,N,256] 与喂给 FA3 的同一张量(qnorm+MRoPE 后), K:[B,4,N,256], LSE:[B,16,N] fp32
               QI, KI, WI,         # QI:[B,8,N,128] 索引 query(已 RoPE), KI:[B,N/4,128] 共享压缩键, WI:[B,8,N]
               Zo, LSEIo, LOSSo,   # out [B,4,N] fp32 —— O(N)
               N, qk_scale_log2,
               BM: tl.constexpr=32, BN: tl.constexpr=64, R: tl.constexpr=4,
               D: tl.constexpr=256, DI: tl.constexpr=128, G: tl.constexpr=4, WL: tl.constexpr=64):
    pm, g, b = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    offs_m = pm*BM + tl.arange(0, BM)
    rows = tl.arange(0, G*BM); hh = rows // BM; mm = rows % BM          # 4 头沿 M 堆叠 → 128 行(wgmma, 8 warps)
    q   = tl.load(Q + ((b*16 + g*G + hh)*N + pm*BM + mm)[:, None]*D + tl.arange(0, D)[None, :])  # [128,256] 驻留 SMEM
    lse = tl.load(LSE + (b*16 + g*G + hh)*N + pm*BM + mm) * LOG2E
    qi0, qi1 = load(QI[b,2g,offs_m,:]), load(QI[b,2g+1,offs_m,:])       # [BM,128]
    w0,  w1  = load(WI[b,2g,offs_m]),   load(WI[b,2g+1,offs_m])
    bmax = (offs_m - WL - R + 1) // R                                    # 行 i 最后一个合法块; <1 ⇒ 空行
    Z = A = C = zeros([BM]); mI = full([BM], -inf); lI = zeros([BM])
    hi = ((pm*BM + BM - 1 - WL - R + 1)//R + 1) * R                      # 三角早停: 只扫到 tile 内最大合法 token
    for n0 in range(R, hi, BN):                                          # 从 token 4 起: 跳过 sink 块
        k  = load(K[b, g, n0:n0+BN, :])                                   # [64,256] 2-stage cp.async/TMA
        s  = tl.dot(q, tl.trans(k)) * qk_scale_log2                      # [128,64] fp32
        p  = tl.exp2(s - lse[:, None])
        ps = tl.sum(tl.reshape(p, [G, BM, BN]), axis=0)                   # Σ_h → [32,64]（经 SMEM 换布局）
        ab = tl.max(tl.reshape(ps, [BM, BN//R, R]), axis=2)               # MaxPool_r → [32,16]
        blk = n0//R + tl.arange(0, BN//R)
        valid = (blk[None,:] <= bmax[:,None]) & (blk[None,:] >= 1)
        ab = tl.where(valid, ab, 0.)
        kb = load(KI[b, blk, :])                                          # [16,128]
        s0 = tl.dot(qi0, tl.trans(kb)); s1 = tl.dot(qi1, tl.trans(kb))    # [32,16]（N=16 满足 tl.dot 下限）
        I  = tl.where(valid, w0[:,None]*relu(s0) + w1[:,None]*relu(s1), -inf)
        Z += tl.sum(ab, 1)
        A += tl.sum(tl.where(ab > 0, ab*tl.log(ab), 0.), 1)
        C += tl.sum(tl.where(valid, ab*I, 0.), 1)
        m_new = tl.maximum(mI, tl.max(I, 1))
        m_safe = tl.where(m_new == -inf, 0., m_new)                       # NaN 防护：整 tile 全无效
        lI = lI*tl.exp(mI - m_safe) + tl.sum(tl.exp(I - m_safe[:,None]), 1); mI = m_new
    lseI = mI + tl.log(lI)
    ok = bmax >= 1                                                        # i ≥ 71 才有合法块 → 杜绝 NaN
    store(LOSSo, tl.where(ok, A/Z - tl.log(Z) - C/Z + lseI, 0.)); store(Zo, Z); store(LSEIo, lseI)
```

### 2.3 Kernel B：梯度（teacher 为 stop-grad，只对索引器求导）

```python
@triton.jit
def idx_kl_bwd(..., Zi, LSEI, row_scale,  DQI, DWI, DKI /*fp32 [B,N/4,128], 4MB@32K*/):
    # 序言同 A；载入 Z, lseI；row_scale = ok / (#有效行)  —— mean 归一
    dq0 = dq1 = zeros([BM, 128]); dw0 = dw1 = zeros([BM])
    for n0 in ...:                                   # 重算 ab, s0, s1, I, valid（同 A）
        c   = tl.where(valid, tl.exp(I - lseI[:,None]) - ab / Z[:,None], 0.) * row_scale[:,None]   # dL/dI
        dw0 += tl.sum(c*relu(s0), 1); dw1 += tl.sum(c*relu(s1), 1)
        ds0 = c*w0[:,None]*(s0 > 0); ds1 = c*w1[:,None]*(s1 > 0)
        dq0 += tl.dot(ds0, kb, allow_tf32=True); dq1 += tl.dot(ds1, kb, allow_tf32=True)        # 行内持有
        dkb = tl.dot(tl.trans(ds0), qi0) + tl.dot(tl.trans(ds1), qi1)                           # [16,128]
        tl.atomic_add(DKI + (b*NB + blk)[:,None]*128 + tl.arange(0,128)[None,:], dkb)           # tile 内先归约
    store(DQI[b,2g], dq0); store(DQI[b,2g+1], dq1); store(DWI...)
```

**封装方式**

```python
class IdxKL(torch.autograd.Function):
    def forward(ctx, q, k, lse, qi, ki, wi):    # q, k, lse 已 detach
        loss, Z, lseI = run_A(...)
        ctx.save_for_backward(q, k, lse, qi, ki, wi, Z, lseI)
        return loss.sum() / n_valid
    def backward(ctx, g):
        dqi, dwi, dki = run_B(...)
        return None, None, None, g*dqi, g*dki, g*dwi
```

dk̄ 之后经过 RoPE、RMSNorm、AvgPool 回传到 W_K^idx，dq_idx 回传到 W_Q^idx，这些都交给 PyTorch autograd，代价可以忽略。

**精度约定**
- teacher 的 exp/max 用 fp32；
- 索引器的小 dot 用 tf32，只占约 1/16 的 FLOPs，换精度是值得的；
- dk̄ 走 fp32 atomics。每个（层，轮）在 32K 时约 2.7 亿次原子加，耗时 <0.2 ms。

**Stage-1b 驱动方式（峰值显存 O(N)）**
1. 主干在 `no_grad` 下跑 T=2 稠密前向，使用 FA3 并返回 LSE。
2. 每个全局层算完两轮之后，立即对 t=1,2 各调用一次 `IdxKL`，然后 `backward()`，把梯度累加到索引器参数，随即释放该层张量。
3. 最后一个全局层之后的部分不必执行，lm_head 也不必执行。

**关于 round-2 teacher**：建议在完整的 V_i 上蒸馏，**不排除 S1**。在 V_i 上学到的排序，去掉 S1 之后剩余块的相对顺序不变。Stage 1b 期间 S1 本身还不稳定，排除它反而会引入噪声。Mode I 的互斥只在选块时执行。

### 2.4 SMEM / 寄存器预算（每个 CTA 上限 227 KB）

| 配置 | Q（驻留） | K（流水） | 头归约暂存 | 索引器 | 合计 | 结论 |
|---|---|---|---|---|---|---|
| **BM=32×4 头=128 行，BN=64，2 级流水，8 warps** | 64 KB | 64 KB | 32 KB | 24 KB | **约 184 KB** | ✅ 主选 |
| BM=16×4=64 行，BN=64，2 级，4 warps | 32 KB | 64 KB | 16 KB | 12 KB | 约 124 KB | ✅ 保底，M=64 仍能走 wgmma |
| BM=32×4，BN=32，3 级 | 64 KB | 48 KB | 16 KB | 24 KB | 约 152 KB | ✅ autotune 候选 |
| BM=64×4=256 行，BN=64 | 128 KB | 64 KB | 64 KB | — | 约 256 KB | ❌ 超限 |

寄存器方面，S 为 [128,64] fp32，分到 256 个线程上每线程 32 个寄存器，能放下。四个头必须在**同一个 CTA** 内，因为要先对头求和再做 max；四头沿 M 维堆叠成一次 wgmma（M=128）是最省事的写法。

### 2.5 FLOPs 与 0.5B token 的 GPU-hours（32K）

单条 32K 序列：

| 项 | FLOPs | 时间 |
|---|---|---|
| 主干 no-grad 前向的线性部分（2×(3.4+0.25)B/token） | 239 TFLOP | 0.40 s |
| FA3 稠密前向，两轮 × 8 层（每层每轮 8192·N² = 8.8 TFLOP） | 141 TFLOP | 0.26 s |
| GDN 前向及杂项 | — | 0.13 s |
| KL A+B，16 个（层，轮），每个 2×4.4 + 约 1.1 TFLOP | 158 TFLOP | 0.45 s |
| **合计** | | **约 1.24 s/seq** |

0.5B token 对应 15,259 条序列，即 **5.3 GPU-h（理想）**。考虑 Triton 成熟度系数 1.5–2，实际为 **8–10 GPU-h**，8 卡 **1–1.3 h**。

可选的省算力开关：随机抽 25% 的 query tile 计算 KL（梯度无偏），KL 时间降到 0.11 s，总量约 3.8 GPU-h。

**建议**：Stage 1b 直接跑 1.5–2B token（QSA 用 2B，DSA 用 2.1B，ZHA 用 1B @32K），8 卡约 3–4 h。目前的 0.3–0.5B 很可能训练不足，而花在这里的算力几乎可以忽略。

### 2.6 Code Gate（KL kernel）

- **N∈{1K,4K,8K}**：与"分块物化 + PyTorch fp64 KL"对照，loss 相对误差 <1e-4，dq/dk/dw 的余弦 >0.9999。
- **边界**：i<71 的空行，loss 和梯度必须恰好为 0；全 tile 无效时不能出现 NaN。
- **128K 显存**：`torch.cuda.max_memory_allocated` 的增量 <3 GB（Q 1.07 GB + K 0.27 GB + 梯度缓冲）。

---

## 3. 稀疏执行内核（Stage 2 训练、Prefill、Decode）

### 3.1 先回答关键问题：别人如何在 Hopper 上训练 token 级稀疏

| 工作 | 每个 KV 头被多少 query 头共享 | 文献原话或做法 |
|---|---|---|
| NSA | g=4 组，**每组 h=16 头**，d_k=192 | 按 GQA 组加载一个位置的全部头（Group-Centric Data Loading），M=16 天然填满 mma |
| DSA (V3.2) | MLA 的 **MQA 模式，128 头共享 1 个 latent** | "each key-value entry must be shared across multiple queries for computational efficiency" |
| HySparse2 | **从 GQA 改为 MQA（64/1）** | "MQA … yields better token sparse attention kernel efficiency" |
| QSA (Qwen3.8) | 未披露 | 只写了 "fused QSA kernel jointly computes sparse outputs and KL loss" |
| ZHA | per-KV-head tree | 脚注 7："block prefill 时，同一 tile 内多个 query 位置共享加载，逐 query 掩码保留"，也就是**并集 tile** |

Qwen3.5-4B 是 G=4。照搬 NSA 意味着 M=4 补到 16，只有 25% 的有效计算（我印象中 fla-org 的 NSA Triton 实现也要求每组 ≥16 头，需核实）。但如 §0 所说，这不是主要瓶颈。

### 3.2 三条路线（32K，每个（层，轮），K_t=1024 个 token，即 256 个微块，另加 F=68 个 token）

设 ρ = 16 个相邻 query 所选微块并集的大小 / 1024。这个值**需要在 P0 实测**，下表按 ρ=3 估算。

| 路线 | 前向字节 | 前向时间 | 反向 | 可靠程度 |
|---|---|---|---|---|
| **A. 逐 query gather**（NSA 式，M=4→16） | 131072 个 (query, 组) × 1.12 MB = **147 GB**（L2） | 约 24 ms（比稠密 FA3 的 16 ms 还慢） | dK/dV 不能用 atomics：会有 730 亿次原子加，必须用逆 CSR 的 KV-centric 反向，约为前向的 3 倍 | 中 |
| **B. 并集 tile（推荐）**：16 query × 4 头 = 64 行 | 8192 tile × 3152 token × 1 KB = **25.8 GB** | 约 7 ms（受算力限制，1.69 TFLOP @250） | dQ 由 tile 持有，无原子；dK/dV 在 tile 内先归约，再做 fp32 atomics | 中高 |
| **C. FlexAttention（BlockMask 由 indices 直接构造）** | 并集按 128×64 粒度展开后接近稠密 | 约为稠密的 1.5–2 倍 | 自动生成 | **高，2 天内能跑通** |
| D. 4 个 query 共享选择（stride routing） | — | — | — | ❌ 若用 tile 内 max 选块会泄漏未来；若用首 token 选块，round-2 的"值条件重路由"会对 3/4 的 token 失效 |

在 ρ≤6 时路线 B 都优于稠密；ρ=16（相邻 query 选块完全不重叠）时 B 退化为约 25 ms，这时只能回退到 A。**ρ 是整个 Stage-2 内核选型的决定性实测量。**

### 3.3 路线 B 的实现

**并集构造**：纯 torch，每个（层，轮）在 32K 时约 2–3 ms。

```python
key = (sel.view(B,4,T,16,KB).long() << 4) | torch.arange(16)[:,None]   # (mb<<4)|q_local
key = key.view(B,4,T,16*KB).sort(-1).values                            # 每 tile 4096 个
mb, bit = key >> 4, 1 << (key & 15)
first = torch.ones_like(mb, dtype=bool); first[...,1:] = mb[...,1:] != mb[...,:-1]
seg = first.cumsum(-1) - 1
UIDX = zeros(B,4,T,4096,int32).scatter_(-1, seg, mb.int())             # 升序微块（利于合并访存与 L2）
UMASK = zeros(B,4,T,4096,int32).scatter_add_(-1, seg, bit.int())      # bit 互不重叠 ⇒ sum == OR
UCNT = first.sum(-1)
```

U_MAX=4096 是理论上界，不会溢出。缓冲区在 32K 时为 201 MB，128K 时为 805 MB，保证零 OOM。

**前向 kernel**

配置：64 行（wgmma M=64，4 warps），BN=64（=16 个微块），2 级流水。SMEM 为 Q 32 KB + K/V 2×(32+32) KB = **160 KB** ✅。

```python
@triton.jit
def union_attn_fwd(Q,K,V,O,LSEo, UIDX,UMASK,UCNT, q_start, N, scale_log2, QT=16, G=4, R=4, BN=64, D=256, WL=64):
    t, g, b = pid(0), pid(1), pid(2)
    rows = arange(0, G*QT); h = rows // QT; ql = rows % QT; qpos = q_start + t*QT + ql
    q = load(Q[b, g*G + h, qpos, :])                                     # [64,256]
    m, l, acc = full([64], -inf), zeros([64]), zeros([64, D])
    for u0 in range(0, load(UCNT[b,g,t]), BN//R):                       # ① 远程并集段
        mb   = load(UIDX[b,g,t,u0:u0+16], mask=..)                       # 16 个微块 id
        bits = load(UMASK[b,g,t,u0:u0+16], mask=..)
        tok  = reshape(mb[:,None]*R + arange(0,R)[None,:], [BN])         # 每微块 2 KB 连续 → cp.async 16B 向量满合并
        k, v = load(K[b,g,tok,:]), load(V[b,g,tok,:])                    # gather 进 SMEM（Hopper TMA 不支持行 gather）
        s = dot(q, trans(k)) * scale_log2
        sel = reshape(broadcast(((bits[None,:] >> ql[:,None]) & 1)[:,:,None], [64,16,R]), [64,BN])
        s = where(sel != 0, s, -inf)
        online_softmax_update(m, l, acc, s, v)                           # acc += dot(p.bf16, v)
    for n0 in window_tiles(t):                                           # ② F(i)：sink{0..3} ∪ [i-63, i] 连续稠密段
        k, v = load contiguous
        mask = (kpos <= qpos) & ((kpos >= qpos-63) | (kpos < 4))
        online_softmax_update(...)
    store(O, acc / l[:,None]); store(LSEo, m + log2(l))
```

块因果由选块阶段保证：只有满足 4b+3 ≤ i−64 的块才能被选中，所以并集段里不存在未来 token；未填满的尾块落在窗口段内。

**反向 kernel**

配置：64 行，BN=32，8 warps，单级流水，SMEM 约 110 KB。
- Delta 预先算好：rowsum(dO⊙O)。
- dQ 用寄存器 fp32 累加，由 tile 持有。
- dK = dSᵀQ、dV = Pᵀ dO，按 tile 先归约，再 `atomic_add` 到 fp32 的 [B,4,N,256]×2，32K 时 268 MB。
- 32K 时每个（层，轮）约 132 亿次原子加，按 2–4 T/s 估算为 3–6 ms。
- 如果 Nsight 显示 atomics 占反向时间 >40%，改走逆 CSR 的 KV-centric 反向：用同一个 sort trick，把 key 换成 (mb, tile)。

**Stage-2 的 KL（DSA/QSA 式，只在已选块上计算）**

前向改成两遍：第一遍只做 QK 和 softmax 统计，得到最终 LSE；第二遍用最终 LSE 计算 P，同时累加 O，并写出 ā_sel，形状为 [N,4,256]，32K 时 134 MB。代价是前向多一次 QK（约 +50% 前向 FLOPs），换来不必另起 kernel 重读 KV。

之后用一个小 kernel 完成以下计算，并让索引器 loss 与主干分离（DSA："detach the indexer input"）：
- Z_sel；
- KL(â_S ‖ softmax_S(I_S))；
- 在已选 k̄ 上 gather 求梯度。

### 3.4 FlexAttention 的现实评估（PyTorch 2.6+）

- 支持 GQA（`enable_gqa=True`）和 hdim=256 的前向。反向在 d=256 时 SMEM 紧张，需要通过 `kernel_options` 缩小块尺寸（BLOCK_M/N 取 32/64 的组合，autotune）。
- **稀疏只在 (Q_BLOCK × KV_BLOCK) 粒度生效。** tl.dot 要求每维 ≥16，所以 r=4 微块只能交给逐元素的 `mask_mod` 判断。可以对 bit-packed 的 int32 位图 `[B,4,N,N/128]` 做查表，该位图 32K 时 128 MB，128K 时 2 GB。
- 一个 128-query 块所选微块的并集，几乎会覆盖所有 64-token 的 KV 块，所以**计算量约等于稠密，再加上 mask 开销**。
- BlockMask 必须用 `BlockMask.from_kv_blocks(...)` 从 top-k 索引直接构造。不要用 `create_block_mask`，它要对 N² 个点求值，代价过高。
- **定位**：作为 Stage 2 的 Day-2 保底方案和 N≤16K 的正确性 oracle。它的显存是 O(N)，语义精确。

### 3.5 训练吞吐与 2B token 的时间

设定：每 GPU 1 条序列，FSDP，全量微调，逐层重计算，CE 分块，ρ=3。单位为秒/条。

**32K**

| 配置 | 线性（8P/tok） | GDN+杂项 | 注意力 | 索引器/top-k/并集 | 合计 | 节点 tok/s | 2B token（理想 / ×1.3 实际） |
|---|---|---|---|---|---|---|---|
| 稠密 T=1（基线） | 2.62 | 0.65 | 0.70 | – | 3.97 | 66K | 8.4 h / 11 h |
| 稠密 T=2，R（Stage 1a） | 2.79 | 0.65 | 1.41 | – | 4.85 | 54K | 10.3 h / 13.4 h |
| **稀疏 T=2，H，路线 B** | 2.63 | 0.65 | 0.49 | 0.13 | **3.90** | **67K** | **8.3 h / 10.8 h（约 86 GPU-h）** |
| 稀疏 T=2，R，路线 B | 2.79 | 0.65 | 0.49 | 0.13 | 4.06 | 65K | 8.6 h / 11.2 h |
| 稀疏 T=2，H，路线 A | 2.63 | 0.65 | 1.9 | 0.13 | 5.3 | 49K | 11.3 h / 14.7 h |
| 稀疏 T=2，H，路线 C（Flex） | 2.63 | 0.65 | 约 2.5 | 0.13 | 5.9 | 44K | 12.6 h / 16 h |

**64K**（每条 64K 序列）

| 配置 | 合计 | 节点 tok/s | 2B token |
|---|---|---|---|
| 稠密 T=1 | 9.34 s | 56K | 9.9 h / 12.9 h |
| 稠密 T=2，R | 12.5 s | 42K | 13.2 h / 17 h |
| **稀疏 T=2，H，路线 B**（L2 未命中 +20%；top-k 按长度 4 倍增长） | **8.2 s** | **64K** | **8.7 h / 11.5 h（约 92 GPU-h）** |
| 路线 A | 约 11.5 s | 46K | 12 h / 15.7 h |
| 路线 C | 约 17 s | 31K | 18 h / 23 h |

**TFLOPS 口径**（稀疏 T=2 H @32K）
- 有效模型 FLOPs：6P = 24 G + 稀疏注意力 1.0 G + 索引器 0.05 G，约 25 GFLOP/token。乘以 8.4K tok/s，约 **211 TFLOPS/GPU（MFU 21%）**。
- 硬件 FLOPs（含重计算和并集冗余）：约 36 GFLOP/token，即 **302 TFLOPS/GPU（HFU 31%）**。
- 稠密 T=1 基线：31.5 G × 8.25K = 260 TFLOPS（MFU 26%）。

**整个 P2 的算力账**：Stage 1a（0.3B token，约 1.3 h）+ Stage 1b（2B token，约 3–4 h）+ Stage 2（约 11 h），合计约 16 h 节点时间。四个同数据基线各约 11 h，所以 **P2 总计约 2.5–3 节点·天，大头是基线**。

### 3.6 Decode 内核（q_len=1）

- **grid**：(batch, 4 组, SPLITS)。batch=1 时 SPLITS 取 32，凑够约 128 个 CTA，才能把 HBM 带宽跑满。
- **Q**：[4→16, 256]，补零的 12 行在 mma.sync M=16 中浪费 75%。但执行强度只有约 16 FLOP/B，远低于 ridge 点，**补齐的浪费完全不影响时间**。
- **gather**：每个微块 2 KB 连续，最小访存粒度 128 B，字节零浪费。
- **合并**：split-K 的部分结果，由最后一个完成的 CTA 通过原子计数器合并，省掉一次 kernel 启动。

### 3.7 Prefill 推理（TTFT，batch 1）

| | 32K | 128K |
|---|---|---|
| 稠密 FA3 | 约 0.58 s | 约 3.85 s（注意力 2.05 s） |
| 稀疏，Doc T=1（每层：索引器 + 阈值 top-k + 并集 sort + 并集注意力 ≈ 15 ms @32K、≈ 60 ms @128K） | 约 0.57 s（**无收益**） | **约 2.3 s** |
| 稀疏，全部 T=2 | 约 0.69 s | 约 2.8 s（+21%） |

两点说明：
- ≤32K 时，稀疏 prefill 并不比稠密快。但为了与训练一致，**仍然必须走稀疏路径**。
- 128K 时，`torch.topk` 处理 [512K 行 × 32K] 约 86 ms/层，会成为瓶颈（CLSA 图 4/5 也观察到：未摊销的 top-k 可以和稠密注意力一样慢）。需要自写**两遍阈值 top-k**：
  1. 对 1/8 的块做跨步采样打分，估计第 32 大的值，留出余量后得到阈值 τ；
  2. 重新打分，把超过 τ 的块压缩出来（期望 400–600 个）；
  3. 在这几百个候选中精确排序取 top-256。

  索引器 FLOPs 增加 2 倍，但索引器本身很便宜，每层约 20 ms。

---

## 4. 索引器与非对称、提前退出推理

### 4.1 推荐的索引器

- **主方案：单级 r=4，MQA 索引器。**
  - H_I=8：每个 GQA 组 2 个查询头，共享 1 个 128 维压缩键，其中前 64 维复用主注意力的 MRoPE cos/sin。
  - 两轮共享同一个 k̄ 缓存。
  - 训练用 bf16。推理若改用 fp8，需要在 Stage 2 最后 20% 的步数里对 k̄ 和 q_idx 做 fake-quant；否则选块结果会翻转，造成训练/测试偏移。
- **两级 r=16→r=4**：128K 时每轮索引读取从 4.19 MB 降到约 1.3 MB。batch 16、T=2 时每步只省约 0.18 ms（5.5%），却要付出级联 top-k 的召回风险和逐级 KL 的复杂度。只有当 ≥512K 时索引扫描超过 KV gather（1M 时为 33.5 MB 对 9 MB），才值得放进 P3。
- **选块粒度开关**：G_sel ∈ {4（按组，现行 spec），1（与 QSA 相同，全部头共享）}。按组选块会让 top-k 次数 ×4，训练时只占 step 的约 2%，但在 128K prefill 和 decode 中是主要的额外开销。建议在 P2 中做一次消融。

### 4.2 Variant H 两轮 Decode 流水线（Triton + CUDA Graph，每层 6 个 kernel）

1. `idx_score_topk_r1`：grid 为 (b, 4, S)，各 CTA 对自己负责的 k̄ 片段打分，加块因果掩码，取局部 top-256。
2. `merge_topk_r1`：合并 S×256 个候选，输出按位置升序的微块列表。
3. `sparse_attn_r1`：split-K gather，最后一个 CTA 合并，得到 â1 = σ(z1) ⊙ a1。
4. `bridge`：RMSNorm(â1) 经低秩映射得到 Δq̃、Δz，加上索引器 query 的桥接，再做 qnorm 和 RoPE，得到 q2、z2、q_idx2。总共约 3–5 MB 权重。
5. `idx_score_topk_r2`：排除 S1 ∪ F（每条序列每组一张 N/4 bit 的位图，128K 时 4 KB），合并步骤融合在本 kernel 里。batch 1 时 k̄（4.19 MB）**在 L2 中命中**。
6. `sparse_attn_r2_combine`：计算 β⊙â1 + α⊙â2，然后只做**一次** W_O（cuBLAS），加残差。

关于桥接是否跨组：spec 里的 RMSNorm_H 作用于完整的 4096 维向量，会跨组。在多 kernel 实现中，这不会增加任何开销。只有将来做"单个持久化 kernel、每组一个 cluster"时，才需要改成组内 RMSNorm 和块对角桥接。但那样会丢掉"组 1 读到的信息去引导组 2 再次查询"的能力，必须先在 P1 证明不掉点。**P1/P2 保持跨组桥接。**

**每步时延（ms）**：权重读取 1.9 ms。GDN 状态按约 96 MB/序列估算，需核实。

| 场景 | 稠密 | 单轮 QSA（K=2048） | **两轮 H** | 两轮 R |
|---|---|---|---|---|
| 128K，batch 1 | 2.94 | 2.07 | **2.20（+6%）** | 2.40（+16%） |
| 128K，batch 16（bf16 KV 69 GB） | 18.7 | 2.87 | **3.24（+13%）** | 3.44（+20%） |
| 32K，batch 64 | 19.8 | 4.81 | **5.25（+9%）** | 5.45（+13%） |

batch 1 时主要成本是 kernel 启动的时延下限（每层约 6×5 µs），字节量只占约 35 µs。如果用 TileLang/CuTe 写成持久化 cluster kernel，这一项可以压到约 +3%，列为 P3 的延伸目标。

另外，稀疏**不减少 KV 显存容量**。128K、batch 32 的 bf16 KV（132 GB）放不下，需要改用 fp8 KV。

### 4.3 Doc Prefill T=1 / Query+Decode T=2：零偏移的训练方式

偏移的来源：如果训练时所有 token 都跑 T=2，那么文档 token 在 L3 的输出与推理时不同。这个差异会沿两条路径传播：L7 到 L31 的 K/V，以及 24 个 GDN 层的递归状态，并逐层放大。

**做法**
1. **每条序列采样切分点 s。** i<s 的 token 输出**精确等于** h0 + Δh1，即原始层的 T=1 公式；i≥s 的 token 走 T=2。
   - 70% 的序列：s 取最后一个查询段的起点；如果数据没有这种结构，取 s = N − L_q，L_q ~ LogUniform[64, 4096]。
   - 30% 的序列：s=0，全部 T=2，为 round-2 参数提供更多梯度信号，同时支持"全 T=2 prefill"模式。
2. **K1 对所有 token 固定。** 建议 K1=2048，使文档 token 与 1-round QSA 基线逐 token 完全相同。K2=1024 只分配给 T=2 的 token，并采用 Mode I 互斥。iso-bytes 对照组可以设成"基线在 query token 上的 K=3072"，内核支持每个 query 的预算不同（不足部分用 -1 填充）。这会修改 spec 里 B/2+B/2 的设定，需要你拍板。
3. **round-2 kernel 只对 [s, N) 启动**（传入 `q_start` 参数）。70% 的序列里 round-2 的成本 ∝ L_q/N，几乎可以忽略。
4. **一致性 Gate**
   - 训练前向（给定 s），与"推理：文档 T=1 prefill → 查询 T=2 prefill → T=2 decode"逐 logit 比较，bf16 相对误差 <1e-3。
   - 选块一致率 ≥99.9%。prefill 和 decode 的分数累加顺序不同，近似并列时 top-k 可能翻转。要求在**同一精度路径下累加，并按块号确定性地打破并列**。R13 中 `max_abs_diff<1e-4` 的硬阈值，在 bf16 加离散 top-k 下不现实，建议改成"选块一致率 + logit 相对误差"。

在这个方案下，对文档 token 而言，训练和推理是同一个逐 token 算子；对后续 7 个全局层和 24 个 GDN 层而言，文档表示的分布严格一致；生成出来的 token 位于后缀，训练时同样走 T=2。

---

## 5. 零 OOM 显存表（Stage 2，每 GPU 1 条序列，FSDP×8，全量微调）

| 项 | 32K | 64K | 128K |
|---|---|---|---|
| 分片后的参数、梯度、Adam 状态 | 约 9 GB | 约 9 GB | 约 9 GB |
| 逐层 checkpoint（32×N×2560×2B） | 5.4 GB | 10.7 GB | 21.5 GB |
| 保存的选块索引（uint16，8 层 × 2 轮 × N × 4 × 256） | 1.1 GB | 2.1 GB | 4.3 GB |
| 单层重算时的工作集（MLP / 注意力 + fp32 dK/dV + 并集缓冲） | 约 4 GB | 约 8 GB | 约 16 GB |
| 分块 CE（每块 2K token，fp32 logits） | 2 GB | 2 GB | 2 GB |
| **峰值** | **约 22 GB** | **约 32 GB** | **约 53 GB** |

**4B 模型到 128K 都不需要 context parallel**，这也省掉了稀疏注意力与 CP 结合时的工程麻烦。

**硬规则**
- **保存 top-k 索引，不要重算**：重算有翻转风险。
- 索引器分数按 8K 个 query 分块。
- 加 `numel > 2^31` 的断言，防止任何 `[N, N/r]` 形状的张量被意外物化。

---

## 6. P0–P3 排期与 Gate

| 阶段 | 系统工作 | 天数 | Gate |
|---|---|---|---|
| **P1** | 纯 PyTorch 参考实现（显式掩码、精确 top-k，N≤4K），必要时用 FlexAttention。不写自定义 kernel。 | 0 | 这套参考实现同时作为后续所有 kernel 的 oracle |
| **P0** | ① 用 hook 对 8 个全局层做探针，用主 query 在真实 K 上取精确 top-k（按 query 分块物化）。② **P0.5 系统探针**：在 32K/64K 上测 ρ(Q_T∈{4,8,16,32,64})、round-1/round-2 选块的 Jaccard、FA3 hdim256 实际 TFLOPS、`torch.topk` 吞吐、L2 gather 带宽、atomics 吞吐。 | 1 | **ρ(16)≤6 → 走路线 B；否则走 A 或 C** |
| **P2-a** | `IdxKL` 的 A、B 两个 kernel 及 autograd 封装；Stage 1a/1b 的驱动 | 2–3 | §2.6 |
| **P2-b** | Day 2：路线 C（Flex 由 indices 构造 BlockMask）作为保底；Day 3–5：并集构造 + 路线 B 前向 + 反向（atomics） | 3–5 | 与 Flex/参考实现的 fp32 输出、梯度余弦 >0.9999；128K 显存在 §5 范围内 |
| **P2-c** | 切分点 s 的训练支持（`q_start`）、Stage-2 选块集上的 KL | 1 | §4.3 一致性 Gate |
| **P3** | Decode 的 6 个 kernel + CUDA Graph；两遍阈值 top-k；fp8 索引器；用 nsys 校准 §3.7 和§4.2 的表；视情况做 KV-centric 反向、TileLang 持久化 decode、两级索引器（≥512K） | 4–6 | Prefill↔Decode 一致性；batch 1/16/64 的实测 roofline 误差 <25% |

---

## 7. Day-0 必须实测的量，以及对 spec 的修订建议

**必须实测**
1. **ρ(Q_T)**：决定 Stage 2 走哪条内核路线。
2. H200 上 FA3 hdim256 的前向/反向 TFLOPS。
3. Triton 中"四头堆叠后 reshape-sum"的布局转换开销，可能让 Kernel A 的效率降到 250 TFLOPS 以下。
4. `torch.topk` 与 fp32 atomics 的吞吐。
5. Qwen3.5-4B 的 GDN 头配置和 lm_head 是否 tied（影响 P 和 decode 表）。

**建议修订 spec**
- 把"17.2 GB/层 @128K"改为 68.7 GB（fp32）。
- Stage 1b 加大到 1.5–2B token。
- round-2 蒸馏不排除 S1。
- Stage 2 的 KL 改为"只在已选块上、teacher detach、融合进前向第二遍"。
- 预算改为"K1 固定 + K2 只给后缀 token"。
- R13 的 Gate 改成"选块一致率 + 相对误差"。
- R4 的 "1.38×" 补充端到端口径（+6% 到 +20%）。
