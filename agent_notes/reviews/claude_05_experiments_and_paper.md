# LoopAttention 实验协议与论文蓝图（P0 / P1 / P2 + 8 页论文）

按要求没有修改任何文件。我读完了 `agent_notes/` 下全部文档和 7 篇 related-work 笔记，核对了 `Qwen3.5-4B-Base` 的 config.json，盘点了 HF 缓存。

报告里所有吞吐、耗时都是估算，没有实测。有三处计算会改变实验设计，正文给了推导：跨事实泄漏的感受野、d_h=16 的编码容量、图熵与容量界的比值。

---

## 0. 结论速览

| # | 发现 | 严重度 | 处理 |
|---|---|:---:|---|
| 1 | **缓存里没有 `Qwen3.5-4B-Base` 的权重。** 只有 config、vocab、merges、tokenizer_config 等小文件；两个 safetensors 分片（5.33 GB + 3.99 GB）和 `tokenizer.json` 的 blob 都不在。`fineweb-edu` 只有 4 个 `.incomplete` 分片。`Nemotron-CC-v2`、`github-code-clean`、`commitpack` 只有 refs，没有数据。整个缓存里没有任何长上下文语料或长上下文评测集。 | 阻塞 | Day 0 先下载，见 §1 |
| 2 | P1 中不分段的 `w_SWA=4 × 2 层` 确实跨事实泄漏：两层堆叠后，fact m 的 key 覆盖了 fact m−1 全部 4 个 token；在 Forward 序下，链事实一旦相邻，就会出现 1 跳捷径 | 致命 | 主实验用 `[SEP]` 段内因果掩码，自然泄漏版降为鲁棒性实验 |
| 3 | `d_h=16`（12 个 NoPE 维）放不下 2048 个实体：12 维空间里两两 cos≤0.5 的单位向量最多约 840–1355 个（kissing 数），装不下 2048 个实体，更装不下 8192 个（实体, 关系）组合，Dense 本身就可能学不出来 | 高 | 改为 `d=128, H_q=8, H_kv=2, d_h=32`，残差维 d 不变，所以容量界不变 |
| 4 | `D_out=1` 时一个置换环只有 `M_ent=96–128` 条事实，不是 384–512，鸽巢界在这个条件下根本不成立 | 高 | `D_out=1` 时把 `M_ent` 改为 448 |
| 5 | “4224 bits > 2×16d” 用的是宽松上界 E·log₂\|V\|。D_out=4 时真实图熵约 3.0 kbit，小于 4096 | 中 | 用经验捷径检测器替代这条论证，见 §3.4 |
| 6 | “Dense 预热到多跳 >85% 再退火”对 G=1 的单轮模型永远触发不了，因为单轮 G=1 在 k=2 上不可能达到 85% | 高 | 门控条件改为“各模型自己的 dense 版本”的 k=1 / k≤G·T 准确率 |
| 7 | 模式 I（S₂ 与 S₁ 互斥）下，第 0 步恒等性不成立：初始化时 q₂=q₁，但读到的是第 B/2+1 到第 B 名的 token，所以 â₂≠â₁ | 中 | 恒等性单测只在 dense 或模式 II（η=0）下做 |
| 8 | 文档 T=1 / 查询 T≥2 的非对称推理与训练分布不一致：训练时文档位置走 T=2，推理时走 T=1，后续层的 K/V 会漂移 | 高 | Stage 2 用位置相关的 T 做混合训练 |
| 9 | P0.1 写的“单轮 r=4 稀疏”无法在免训练条件下做，因为 Base 模型没有 indexer | 中 | 改为精确分数 top-B oracle 稀疏，外加以主注意力 q 为代理的 r=4 AvgPool |
| 10 | Depth-Matched +1 Sparse Layer 本身就是值条件重路由，很可能与 Ours 打平 | 叙事 | G1 不要求赢它，改为“同精度下参数和 decode 字节更少” |
| 11 | P0.3 依赖 P0.4 产出的 oracle 查询，原计划把顺序写反了 | 低 | 执行顺序改为 P0.4 → P0.3 |
| 12 | Track A 中 Round 2 的梯度从哪来：l+4 前瞻蒸馏可以用，但只能作为辅助项，而且必须经过 delta 过滤；另外还有两种失效模式，需要先用 1 小时的探针（P0.5）证伪 | 核心 | 见 §4.1 |

---

## 1. 环境与缓存盘点（已核实）

**`Qwen3.5-4B-Base` 的 config**：32 层，全局注意力层为 `L3,7,…,31`，与计划一致。其余参数：`head_dim=256`，`16/4` 头，`attn_output_gate=true`，`partial_rotary_factor=0.25`（64 维旋转），`mrope_section=[11,11,10]`，`rope_theta=1e7`。GDN 层：`linear_conv_kernel_dim=4`，16 个 K 头、32 个 V 头，头维 128。另有 `mtp_num_hidden_layers=1`，`tie_word_embeddings=true`。

| 资源 | 状态 | 动作 |
|---|---|---|
| `Qwen/Qwen3.5-4B-Base` | 只有小文件；**safetensors × 2 与 tokenizer.json 缺失** | `huggingface-cli download Qwen/Qwen3.5-4B-Base`（约 9.3 GB） |
| `Qwen/Qwen3.5-4B`（非 Base） | 有 2 个 sha256 命名的 LFS blob，大概率是权重分片 | 只能用于 Code Gate 0 的接口联调，**不能出现在任何报告数字里** |
| `cais/mmlu`、`openai/gsm8k`、`wikitext` | 有 LFS 数据 blob，可用 | — |
| `allenai/ai2_arc` | 只有 1 个 LFS blob，可能是部分 split | 补齐 |
| `hellaswag`、`winogrande`、`govreport` | 只有 sha1 小文件，即 README/脚本，没有数据 | 下载 |
| `fineweb-edu` | 4 个 `.incomplete` 分片 | 重新下载 `sample-10BT` |
| `github-code-clean`、`commitpack`、`Nemotron-*` | 只有 refs | 下载 |
| 长上下文语料与评测（PG19、KILT-Wikipedia、BABILong、LongBench v1/v2、MuSiQue、2Wiki、HotpotQA、GraphWalks、MRCR、RULER 资产） | **全部缺失** | Day 0 下载清单，见 §4.4 |

依赖项：transformers 要支持 `qwen3_5`（≥4.57.dev），另需 `flash-linear-attention`、`causal-conv1d` 和 FA3。缺 FLA 时，GDN 的 torch 回退实现在 64K 下会极慢甚至 OOM，P0.1 跑不完。

---

## 2. Step 2（P0）审计与定稿：0.5 天，1×H200

### 2.1 逐条审计

| 条目 | 问题 | 修正 |
|---|---|---|
| P0.1 | ① “单轮 r=4 稀疏”免训练做不了；② RULER-VT 原版要求枚举所有变量名，生成过程本身就成了显式 CoT | ① 稀疏改用每个 KV 组的精确分数 top-B（B∈{256, 2048}），外加 sink 4 + local 64；② 改写为 **VT-final**：“What is the value of VAR_k?”，答案是单个数字。顺序分 forward 和 shuffled 两种 |
| P0.2 | 指标没有量化，决策含义不明 | 测 hop-2 目标在 q₁ 下的 Recall@C，C∈{64, 256, 1K, 2K, 8K}，N∈{16K, 64K, 128K}，逐层逐组统计。判据：若 Recall@2K(q₁)>80%，则候选池内重排可行；若 Recall@8K(q₁)<30%，则必须用 r=4 全覆盖重扫（预期是后者） |
| P0.3 | 依赖 P0.4 的 oracle 查询 | 放到 P0.4 之后。主注意力的 q 只是 indexer 的代理，结论要注明这一限制 |
| P0.4 | 500 条样本相对 4096×4096 回归严重欠定；没有给出 oracle 构造方法、静态对照和记忆对照 | 重写，见 §2.2 |
| 新增 P0.0 | — | 逐层记录 ρ_l=‖Δh₁‖/‖h₀‖ 和 cos(q₁, q_oracle)，用来量化风险 R3 |
| 新增 P0.5 | — | 1 小时的自然文本前瞻探针，决定 Track A 是否加前瞻损失，见 §4.1 |

### 2.2 P0.4 Oracle Hop-2 Query 的精确构造

**核心保证：利用因果性做到 K/V 逐位相同。** 两条 prompt 共享完全相同的上下文 token（位置 0 … i−s−1），问题后缀等长（长度 s），所以末位 i 相同。由于是因果模型，所有上下文位置在每一层的 K/V **逐比特相同**，oracle 查询面对的正是 2-hop prompt 的冻结 KV。

范数问题由结构保证：`W_Q` 之前有 input RMSNorm，`q_norm` 是逐头 RMSNorm（QK-norm），因此查询尺度自动对齐，只需比较方向。末位相同，RoPE 就是同一个正交旋转，回归直接在 **pre-RoPE、post-q_norm** 空间做。

```
[共享上下文 C — 三条 prompt 逐 token 相同]
<|endoftext|>The following registry lists facts about people.\n
- Ilsa's city is Lima.\n          ← F2（hop-2 目标；与 F1 的先后 50/50 随机，结果分开报告）
- Teo's city is Oslo.\n           ← 干扰链
- Ilsa's job is baker.\n          ← 桥实体的其他属性（分支，D_out=3）
- Kofi's mentor is Ilsa.\n        ← F1（hop-1）
- Mara's mentor is Teo.\n  ...    （K=8 条链 × 2 行 + 每个桥实体 2 条分支 ≈ 32 行，顺序打乱）
[≥128 token 中性填充（wikitext 段落）]   ← 让所有事实行都落在 w_local=64 之外
[问题后缀，三条均为 9 个 token，代码中 assert 长度相等]
P_2hop  : "Question: the city of Kofi's mentor is"      → " Lima"
P_oracle: "Question: the city of the person Ilsa is"    → " Lima"
P_1hop  : "Question: the mentor of the person Kofi is"  → " Ilsa"   （样本门控用）
```

- **实体池**：只保留 Qwen tokenizer 下带前导空格的单 token 名字，多 token 的一律剔除。若后缀长度仍不一致，就在“填充段与问题之间”补 δ 个 `\n`。上下文不变，末位不变。
- **长上下文版**：把 32 行事实插到 16K/64K 干草堆（PG19 验证集）的随机深度，每个长度 500 条测试样本。

**严格不相交的划分（防记忆）**

| 维度 | 训练 | 验证 | 测试 |
|---|---|---|---|
| 人名池（约 600 个单 token） | 300 | 100 | 200 |
| 值池（城市、职业、宠物、颜色，各约 60–150 个） | 50% | 15% | 35% |
| 样本数 | 8,000 | 1,000 | 2,000 |
| 关系组合 | 共享，但 `(neighbor, pet)` 只出现在测试（组合泛化子集） | | |
| 事实句模板（3 种） | #1, #2 | #1, #2 | #3 单列一个子集 |

测试样本的 SRC、BRG、END **以及所有干扰实体**都只来自测试池。只保留 P_oracle 与 P_1hop 都答对的样本，与 query_handoff 的门控方式相同。

**特征与回归族**（第 l 层，末位 i，8 个全局层在同一次前向中通过 hook 一起抽取）：
- 输入：u₀ = RMSNorm_in(h_l) ∈ ℝ²⁵⁶⁰；â₁ = σ(z₁)⊙Attn(q₁) ∈ ℝ¹⁶ˣ²⁵⁶；Δh₁ = W_O â₁；q₁。
- 目标：Y = q_norm(q̃_oracle)。另外存下上下文中事实行 token 的 key（约 0.6 MB/层/样本，总计约 50 GB，写到 weka）。

| 名称 | 参数化 | 意义 |
|---|---|---|
| S0 | q̂ = q₁ | 不更新的下界 |
| **S-static** | q̂ = f(u₀)（ridge） | **静态第二查询，相当于 Parallel 2-Group，是关键对照** |
| H-bd-head | q̂_h = λ_h q₁,h + M_h â₁,h，M_h 为 256×256 | 不允许跨头搬运信息 |
| H-bd-group | 每个 KV 组 1024×1024 | 只允许组内跨头 |
| H-lr-r | λ⊙q₁ + BA·RMSNorm(â₁)，r∈{16, 32, 64, 128, 256} | 低秩全局混合 |
| R-lr-r | q_norm((W_Q+BA)(λ⊙u₀+γ⊙RMSNorm(Δh₁)))，r∈{16, 64, 256} | 方法规范里的 Variant R |
| Full | ridge [q₁; â₁; u₀] → Y | 线性可达的上界 |
| Shuffle 对照 | 打乱 (X, Y) 配对 | 应当 ≈0 |

这里有一个结构性约束：key_handoff 发现约 8/32 个头承担检索。如果 hop-1 由头 a 读到，而 hop-2 需要头 b 发出查询，**逐头块对角在结构上就做不到**。所以必须同时测组级块对角和低秩全局混合。

**拟合方式**：主拟合用对比损失（在冻结的事实行 key 上做 InfoNCE，加 0.1×cos(q̂, Y)），Adam 训练 2k 步，每层几分钟。Ridge/MSE 只作参考，因为 MSE 会给 192 个 NoPE 维里的无关方向过高的权重。

**指标**（测试集，2000 条，配对 bootstrap 95% CI）：
- Rec@1-line：组级分数，即组内 4 个头的 softmax 分数求和，再对行内 token 取 max；看排名第一的行是否为 END 行。
- 长上下文：Recall@B_tok，B∈{64, 256, 1024}。
- **挽救率** R = (Rec(q̂) − Rec(q₁)) / (Rec(Y) − Rec(q₁))。
- 次要指标：patch 成功率。把第 l 层末位的输出替换为 β â₁ + α â₂(q̂)，看最终答案的 logit 排名。
- 桥实体可解码性：分别从 u₀ 和 â₁ 线性解码 BRG 的 embedding，在测试实体中算 top-1。

### 2.3 预注册决策阈值

| 决策 | 判据 |
|---|---|
| 某层可循环 | Rec(Y) ≥ 0.6，且 Rec(Y) − Rec(q₁) ≥ 0.3 |
| **P0.4 通过** | 至少 2 个可循环层满足：R_best ≥ 0.5；R_best − R_static ≥ 0.2（否则该层前面的层已经解析过桥实体，循环没有必要）；记忆差 Rec(同分布实体) − Rec(不相交实体) ≤ 0.15 |
| **H vs R** | 在可循环层上取均值：若 R_H(最佳 H) ≥ R_R(r=64) − 0.05，且 (R_H − R_R) 的 bootstrap 下界 ≥ −0.10，则选 **H**；否则选 R。**P2 的 H/R 决策以 P0.4 为主。** P1 是从头训练，没有“复用预训练实体词典”这一层，只能回答表达力问题 |
| **秩** | r* = 满足 R(r) ≥ 0.95·R(Full) 的最小 r。r* ≤ 64：H 用 lr-64 或 R 用 LoRA-64。否则若 H-bd-group ≥ 0.95·Full，用组级块对角（q 部分约 8.4 MB/层）。否则若 H-bd-head ≥ 0.95·Full，用逐头 256×256（q+z 约 4.2 MB/层）。都不满足则用 lr-256（约 6.3 MB/层） |
| 停止 | 所有层 Rec(Y) < 0.6：模板无效，换模板。所有层 R_best < 0.3：预训练模型里不存在线性的值条件路径，P2 风险极高，只靠 P1 支撑科学结论 |

### 2.4 P0 时间表（约 6.5 小时）

`0:00–1:00` 环境、下载、Code Gate 0(a) → `1:00–1:30` 实体池与 prompt 生成（含 token 长度断言）→ `1:30–2:30` P0.1（k∈{1,2,3,4,6,8} × M∈{1,8,32} × N∈{4K,32K,128K}，每格 200 条）→ `2:30–3:30` P0.4 特征抽取，同一前向顺带算 P0.2 的排名 → `3:30–4:30` 拟合 7 种参数化 × 8 层 → `4:30–5:30` P0.3 → `5:30–6:30` P0.5。

---

## 3. Step 1（P1）审计与定稿：1 天，7×H200

### 3.1 数值逐项核对

| 参数 | 原值 | 判定 | 定稿 |
|---|---|---|---|
| d, H_q, H_kv | 128, 8, 2 | d=128 保留（容量界只依赖 d） | 不变 |
| d_h | 16 | ✗ 编码容量不足 | **32**（q/o 内维 256 = 2d，Qwen 是 4096/2560 = 1.6d，结构同构） |
| rotary 维 | 0.25 × 16 = 4 | ✗ | 0.25 × 32 = 8，θ = 10⁴（P1 不要用 1e7） |
| \|V_E\| | 2048 | ✓ | 不变 |
| E_facts / M_ent | 384–512 / 96–128 | ✗ D_out=1 时只有 96–128 条 | E=448；D_out=4 → M=112，D_out=1 → M=448 |
| N | 2048/4096 | ✗ 512×4 = 2048 已经塞满，放不下 sink、隔离区和查询 | N=2048：4 sink + 1792 事实 + 32 隔离 + 16 个查询 × 8 = 1956。N=4096（E=896）只用于 Tier 2 的长度外推测试 |
| B | {8, 16, 32} | ✓ B ≪ E | Core 只用 16 |

### 3.2 Bug (a)：w_SWA=4 的跨事实泄漏（你的判断正确）

两层 w=4 因果 SWA 的感受野是 1 + 2×3 = **7 个 token**（p−6 … p）。fact m 的 v token 在位置 4m+2，向回最远到 4m−4，也就是 fact m−1 的主语 u′，**fact m−1 整条都在感受野内**。

在 Forward 序下，如果链事实 F1 = (SRC r1 BRG) 和 F2 = (BRG r2 END) 恰好相邻，会发生如下传递：第 1 层 SEP₁ 吸收 SRC；第 2 层 END 的位置读到 SEP₁；于是 END 的 key 同时包含 SRC 和 r2，查询 “SRC r1 r2” 一跳就能直接命中。

如果用补 PAD 的方式实现零泄漏，事实步长至少要 4 + L·(w−1) = **10**，token 数是原来的 2.5 倍，不划算。

**定稿**
- **主实验（G1 判据依据）**：`[SEP]` 段内因果掩码，用 FlexAttention 的 fact-id 块掩码实现，严格零泄漏。查询段 `[Q] SRC r1…rk [→]` 作为一个整块，块内完全因果，所有查询段的 position id 都从 N_ctx 起算。
- **鲁棒性实验（Tier 2，对应自然文本）**：① 不分段的 SWA(4)×2，生成器强制链事实之间至少隔 2 条事实（≥12 token，大于 7）；② **贴近 Qwen 的版本**：`[GDN×3 → Global]×G`，与 Qwen3.5 一样带 conv kernel 4。GDN 的感受野无界，会在写入时把事实组合起来。这一组正好检验“循环层是否已经能完成跳转”。
- **单测**：扰动 fact m−1 的 token，断言 `[SEP]` 模式下 fact m 在各层的 K/V 逐位不变。

### 3.3 Bug (b)：d_h=16 太挤

随机码之间的最大相关：σ = 1/√d_nope，E[max_n cos] ≈ σ·√(2 ln n)。

| d_nope | n=448 个事实 key | n=8192 个（实体, 关系）组合 | Kissing 数 τ（两两 cos≤0.5 的码字上限） |
|---|---|---|---|
| 12（d_h=16） | 1.01（必然碰撞） | 1.23 | τ₁₂ ≈ 840–1355，**小于 2048** |
| 24（d_h=32） | 0.71 | 0.87 | τ₂₄ = 196,560，远大于 8192 |

学出来的码比随机码好，但上限仍是 kissing 数。所以 **d_h=16 时 Dense 本身也可能学不出来**，这会污染所有对照。H_q=4 / H_kv=1 的方案改成了 MQA，与 Qwen 的 4 组 GQA 不同构。d=192 的方案会把 16d 抬到 3072 bit，削弱容量界。**推荐 d=128、H_q=8、H_kv=2、d_h=32**：残差维 d 不变，所以容量界不变。

**容量界重算**（这是对原文 “4224 bits > 2×16d” 的更正）：

| 配置 | E·log₂\|V\|（原文的算法） | 真实图熵 | 与 16d=2048 bit 之比 |
|---|---|---|---|
| D4, M=112 | 4928 bit | ≈ 631 + 4×599 ≈ **3.0 kbit** | 1.5×（达不到原文声称的 2×16d） |
| D1, M=448 | 4928 bit | ≈ 1552 + 3296 ≈ **4.8 kbit** | 2.4× |

名义上的界只能勉强成立。bf16 下每维真正可用的信息远少于 16 bit，所以实际上是安全的，但论文里不应依赖这条论证。**换成经验捷径检测器**（Tier 0）：1-round Dense 在 G=1 时 k=2 准确率必须 ≤ 15%（机会水平约 1/112 ≈ 0.9%），k=1 必须 ≥ 95%。

### 3.4 其他新发现的 P1 问题

1. **退火门控永远不触发**（见 §0 第 6 条）。改为：每个模型先在自己的 dense 版本（预算 N、相同 T）上预热，直到 k=1 ≥ 95%，且 T≥2 的模型 k=2 ≥ 85%（或达到 10K 步上限）；然后在 5K 步内把预算从 N 线性退火到 B；总步数上限 30K。注意 dense 阶段 Ours 与 Locked 完全等价，差异只在稀疏化之后出现，这是公平的。
2. **置换复合后的自环**：π₂(π₁(x)) = x 的概率约 1/M，此时答案就是 SRC 本身，可以直接复制。过滤掉 END ∈ {SRC, 中间节点} 的查询。
3. **监督太稀疏**：每条序列只有 1 个答案。每条序列打包 16 个相互隔离的查询段，每段只看上下文和自己，监督量提高 16 倍。
4. **k 是评测轴，不是数据轴**：训练时 k∈{1,2,3,4} 均匀混合，按 k 分开评测。原本的 162 个 run 中 k 不需要做乘法，数据配置只有 3 种顺序 × 2 种 D_out。
5. **可预注册的定律 hops ≤ G·T**：G=1, T=2 只能做 k≤2；G=2, T=2 可以做 k≤4。Dense 是 k≤G，在 D_out=1 时写入时组合可能再多一跳。这就是图 3。
6. **P1 用精确分数 top-k，不用 indexer**：这样把路由逻辑和 indexer 的学习分开。indexer 留到 Tier 2 做消融。
7. **MuRA 等预算**：总读取量为 Σ_r Π_{s≤r} κ_s，B=16 时取 (16)、(8,1)、(5,1,1)。

### 3.5 两层调度（解决 162 个 run 跑不完的问题）

| 阶段 | 时长 | 内容 | Run 数 |
|---|---|---|---|
| **Tier 0** | 1 h | 单测（泄漏、度数平衡、答案唯一、链间距）；容量校准：Looped Dense(T=2, G=1) 和 1R-Dense(G=1/2)，各在 d_h∈{16, 32} 下跑，数据为 Shuffled-D4 | 6 |
| **Tier 1 Core Gate** | 4 h | 5 个模型：M1 One-shot(B=16)、M2 Locked(\|S₁\|=16)、M3 Parallel-2G(8+8)、M4 Ours-R(8+8)、M5 Ours-H(8+8)。2 个任务：**A = Shuffled-D4, G=1（k=2 为决定性指标）**，**B = Shuffled-D4, G=2（k=3, 4）**。2 个 seed | 20（7 卡 × 3 并发 = 21 个槽位，一波跑完） |
| **Tier 2** | 约 15 h | 7 个稀疏模型 × 6 种数据配置（G=1），外加 G=2 的 Shuffled-D4；Shuffled-D4 上的 B∈{8, 32} 扫描；Ours 的 T∈{3, 4} × G∈{1, 2}；Dense 参照（std / +logN / Looped / Unfrozen-KV）× 6；鲁棒性（不分段 SWA、GDN 局部层）；主表单元格 3 个 seed | 约 120 |

**G1-core 判据（T+5h 拍板）**
- 健全性：所有模型 k=1 ≥ 95%；1R-Dense(G=1) 在 k=2 ≤ 15%；Looped Dense(G=1) 在 k=2 ≥ 90%。
- 任务 A：max(M4, M5) 在 k=2 ≥ 80%，并且比 max(M1, M2, M3) 高 ≥ 20pp，两个 seed 都满足。
- 任务 B：Ours 在 k=3 ≥ 60%，比 M1–M3 高 ≥ 20pp。
- 每个模型记录“路由命中率”，即 S₂ 是否包含 END 事实，作为机制证据。

**诊断树**
- Looped Dense 通过但 Ours 失败：路由或退火问题。依次尝试更长预热、B=32、模式 II。
- Looped Dense 也失败：容量或学习率问题。
- Ours ≈ M2 或 M3：检查捷径检测器和链间距，排查泄漏。

G1-full（Tier 2）要求在 Forward 和 Shuffled 序、D4 上比 MuRA 的两个版本（只监督末位、多位置辅助监督）都高 ≥ 20pp，同时 MuRA 在 Reverse-D1 上必须复现到 ≥ 95%，以证明它不是稻草人。

---

## 4. Step 3（P2）定稿

### 4.1 Track A 最难的问题：纯自然文本里，Round 2 学“多跳重路由”的梯度从哪来

**层 l+4 前瞻蒸馏的批判性评估**

它的合理性在于：l+4 是下一个全局层，它的查询是在第 l 层读完、再经过 3 层 GDN 和 MLP 之后形成的，本质上就是 query_handoff 里“后期查询配早期 KV 可以挽救两跳”的层间版本。位置是共享坐标，所以对位置分布做 KL 是良定义的。它能在每个位置都提供稠密的监督，而且不需要任何模板。

但原样使用会失败，有四个原因：

| 失效模式 | 机制 | 对策 |
|---|---|---|
| ① 学到通用模式 | l+4 的注意力质量大部分在 sink、局部和标点上 | 只蒸馏 **delta 部分**：n(i,j) = ReLU(Ā_{l+4}(i,j) − Ā₁(i,j))·1[j∉F(i)]，只在 m_i = Σn ≥ 0.1 的位置计算损失 |
| ② 目标不可达 | j 在 l+4 层的 key 编码了 l 层 key 里还没有的绑定信息，l 层无论发什么查询都够不着 | 用 CE 覆盖损失而不是双向 KL，每个位置单独截断；监控“可达覆盖率” |
| ③ **退化成静态第二个头** | l+4 的读取有很大一部分能从 u₀ 预测，第二轮学成 Parallel-2G，并不依赖第一轮读到的值 | 用 P0.5 先证伪；P2 中加 Parallel-2G + 前瞻损失的消融 |
| ④ 上限被教师锁死 | 模仿只能复现 dense 已有的 8 层能力，L31 也没有可用的教师 | 前瞻只作 warm-start 并逐步退火，超出教师的能力必须来自 LM 损失和 Track B |

**P0.5 先证伪（1 小时）**：取 300 篇 8K 长文（PG19 验证集）× 每篇 256 个查询位置（一半随机，一半取 LSD 最高的位置）。按 P0.4 的方法拟合 H-lr-64，目标是覆盖 p*。比较三者的 Coverage@256：值条件探针（输入 â₁）、静态探针（输入 u₀）、q₁。
- 通过：至少 2 层上值条件探针比静态探针高 ≥ 0.10（绝对值），且相对 q₁ 提升 ≥ 20%。
- 不通过：前瞻损失只在 Stage 1a 前 30% 步数作 warm-up，或者干脆不用。

**最终损失（推荐两者都用，并做消融）**

```
L = Σ_i w_i·CE_i  +  λ_look(t)·L_look  [+ 0.1·KL_indexer（Stage 1b/2）]
w_i  = min(5, exp(max(0, LSD_i)))，每个 batch 归一到均值 1
       LSD_i = ℓ(i | 最近 4K) − ℓ(i | 全文)，用冻结的 Base 离线预计算（约 4 h，约 6 GB）
L_look = −(1/|I|) Σ_{i∈I, m_i≥0.1} Σ_j p*(i,j)·log Ā₂(i,j)
       教师 = 冻结的原始模型 l+4，各头先 MaxPool 再 L1 归一；每条序列采样 1024 个查询位置，
       物化 [1024, N]，不需要 N² 的 kernel
λ_look: 0.3 → 0.03（cosine）
```

**自然多跳信号的来源（零模板，只改变上下文打包方式）**
- 仓库级代码：同一仓库的文件随机顺序拼接，天然存在 import → 定义 → 字段的多跳。
- 按 Wikipedia 超链接邻域打包：A 与它链接到的 B、B 链接到的 C 放进同一上下文，顺序打乱。属于 In-Context Pretraining 一类做法，审稿安全。
- 长篇书籍中跨章节的共指。

### 4.2 三阶段超参

| 阶段 | Token 数 | 序列长度 | Batch | 学习率 | 可训参数 | 估计耗时（8×H200） |
|---|---|---|---|---|---|---|
| 1a | 0.3B | 16K | 64 序列（1M tok/step），300 步 | 新参数 1e-3，cosine 到 1e-4，warmup 25 步 | 循环参数（前 100 步冻结 B_{2,z}），主干冻结，两轮都用 dense FA | 约 40 min |
| 1b | 0.4B | 32K | 1M tok/step，400 步 | 1e-3 | 两个 indexer（H_I=8，d=128，r=4），对组级 MaxPool 后的教师做 KL；每条序列采样 2048 个查询位置，作为 tiled kernel 的降风险替代 | 约 45 min |
| 2 | 2.0B | 1.5B @ 64K（2M tok/step，750 步）+ 0.5B @ 128K（250 步） | — | 主干 1e-5（全参）或 LoRA r=128 @ 1e-4；循环与 indexer 参数 1e-4 | 全部 | 约 5 h/模型 |

- **预算**：B=2048（加 sink 4 + local 64）。Ours 用模式 I，两轮各 1024；Locked 的 \|S₁\|=2048；QSA-1R 为 2048。
- **非对称训练**：Stage 2 中 50% 的序列全长 T=2，另外 50% 只对最后 2K 个 token 用 T=2，其余位置 T=1。
- **参数对齐**：Ours 有两个 indexer，所以 QSA-1R 的 indexer 头数给 H_I=16；Dense+LoRA 的秩按 Ours 新增的参数量来匹配。
- **4 个同数据模型**：Dense+LoRA、QSA-1R、Locked-2R、Ours（R 或 H 由 P0.4 决定）。总计约 25 GPU 节点小时，另加约 10 h 评测。

### 4.3 数据集（Track A 主线 100% 自然文本）

| 来源 | 比例 | HF ID | 缓存状态 | 去污染 |
|---|---|---|---|---|
| FineWeb-Edu（score≥3） | 30% | `HuggingFaceFW/fineweb-edu`（sample-10BT） | ✗（不完整） | 与评测集做 13-gram 过滤 |
| 长篇书籍 | 20% | `deepmind/pg19`（只用 train） | ✗ | **剔除 PG19 测试书**，因为它是 BABILong 的干草堆 |
| 仓库级代码 | 25% | `codeparrot/github-code-clean`（按 repo_name 分组，至少 32K） | ✗（只有 refs） | — |
| 超链接打包的 Wikipedia | 15% | `facebook/kilt_wikipedia`（保留了 anchors） | ✗ | 剔除 MuSiQue、2Wiki、HotpotQA 中 dev/test 支撑段落所在的页面 |
| arXiv | 10% | RedPajama-1T 的 arxiv 子集 | ✗ | — |

### 4.4 评测与脚本（全部为 Base 模型补全模式，greedy，不套 chat 模板）

| 类别 | 基准 | 脚本 / 数据 |
|---|---|---|
| 主表 | BABILong qa2–qa5 @ 0/4/16/32/64/128K | `booydar/babilong` 仓库 + `RMT-team/babilong` |
| 主表 | MuSiQue / 2Wiki / HotpotQA（长版本） | `THUDM/LongBench` 的 `pred.py`/`eval.py`（LongBench-E 分长度桶）；MuSiQue 另行构造 32K 版本：gold 段落 + 干扰段落 + Wikipedia 填充，2/3/4 跳分开报告 |
| 主表 | LongBench v2 | `THUDM/LongBench` v2 的 `pred.py --no_cot` |
| 主表 | GraphWalks、MRCR-v2 | `openai/graphwalks`（集合 F1）；`openai/mrcr`（SequenceMatcher，2/4/8 针） |
| Track B | RULER，加 **VT-final** k∈{2,4,6,8,10,12}，M∈{1,16,64}，N=32K/128K，每格 200 条 | `NVIDIA/RULER`（修改 VT 模板，`--num_hops`、`--num_chains`） |
| 守护指标 | LongPPL（GovReport） | `PKU-ML/LongPPL` |
| 守护指标 | MMLU 5-shot、GSM8K、ARC-C、HellaSwag、WinoGrande | lm-evaluation-harness 0.4.x + 自定义 HF wrapper（MMLU、GSM8K 已缓存） |
| 机制诊断 | query_handoff 式交叉替换：把供体的 round-2 查询换进受体，测预测跟随供体桥实体的比例，以打乱供体为对照 | 2Wiki 自然两跳 prompt |

**Track B 定义**：用 Track A 的 checkpoint 直接压测，不额外训练。另有一个**可选的 Track B′**，必须明确标注：所有模型做完全相同的约 0.4M token 合成 2-hop LoRA SFT，训练只用 k≤4，测试到 k≤12，用来展示 dense 在约 8 层后进入平台而 Ours 继续上升。推理时 T∈{1..4}，T≥3 复用 round-2 的参数，属于探索性实验。另外还要测 Pareto 曲线：Ours（不用 CoT）对比 QSA + CoT（0/2/4/8 个 token），延迟口径为 TTFT + n·TPOT，batch 取 1/8/32/128。

---

## 5. 8 页论文蓝图

### 5.1 标题候选
1. **Loop the Query, Not the Model: Value-Conditioned Multi-Hop Routing inside Sparse Attention**（推荐。一句话同时区分了 Ouro/GLM-5.4 和 MuRA）
2. Read Before You Route: Looped Sparse Attention over a Single Frozen KV Cache
3. One Cache, Many Hops: Breaking the Multi-Hop Ceiling of Hybrid LLMs
4. Don't Lock the Index: Re-Routing Sparse Attention on What It Has Read
5. Loop Depth: The Missing Second Scaling Axis of Sparse Attention

### 5.2 摘要结构（论文用英文，共 6 句）
① Sparse attention 在读取任何 value 之前就一次性决定读哪里，而 hybrid LLM 的全局层很少（Qwen3.5 只有 8/32）。② 因此多跳检索被挤到少数后期全局层；加宽预算 B 的上限是单遍 dense，锁死索引（GLM-5.4、CLSA）或图跳转（MuRA）在乱序和分支下失效。③ 我们提出 X：KV 冻结、查询按值条件迭代 T 轮，KV 显存仍为 1×，HBM 读取字节与单轮相同。④ 合成实验揭示 hops ≤ G·T 定律，并在所有对照上达到 [+X pp]。⑤ 在 Qwen3.5-4B 上用 100% 自然文本、同数据训练，[BABILong/MuSiQue +X]，守护指标不退化；VT 在 [k=10] 上达到 [X]。⑥ 在 [X ms] 延迟下优于 QSA+CoT 的 Pareto 前沿。

### 5.3 图

| 图 | 内容 | 数据来源 | 要传达的信息 |
|---|---|---|---|
| **Fig 1** | 左：同一个 2-hop 查询在冻结 KV 上的 4 种做法（one-shot / locked / graph-hop / ours）。右：Qwen3.5-4B 同数据训练后，准确率随 k=2…12 的变化 | P2 Track B | dense 与锁死索引出现平台，Ours 继续延伸 |
| **Fig 2** | 预训练 Qwen 的机制证据：(a) 逐层看 hop-2 目标在 q₁ 与 q_oracle 下的 Recall@C（128K，对数横轴）；(b) 各参数化在不相交实体上的挽救率 R；(c) 桥实体从 u₀ 与从 â₁ 的可解码性 | P0.2 / P0.4 | q₁ 看不见 hop-2 目标；廉价的值条件映射可以恢复；桥实体只出现在读取结果 â₁ 里 |
| **Fig 3** | hops ≤ G·T 相图：(k × 模型) 热力图，G=1 和 G=2 两块；另附 3 种顺序 × 2 种分支度的小多图 | P1 Tier 2 | MuRA 在 Forward/Shuffled 与 D4 上崩溃；Ours 恰好达到 G·T |
| **Fig 4** | 第二缩放轴：准确率随每查询 HBM 字节数（对数）的变化；宽度路线（B↑, T=1）对比深度路线（T↑, B 固定），dense 上限画虚线 | P1 + Track B | 加宽只能逼近 dense，加深可以越过 dense |
| **Fig 5** | 系统 Pareto：128K 下准确率与端到端延迟；插图为 batch 1–128 下 R / H / QSA 的 decode 延迟 | P2 | 不需要 CoT 就优于 CoT；H 在 batch=1 时成立 |

### 5.4 表

| 表 | 内容 |
|---|---|
| T1 | P1 主表（Shuffled-D4，G=1/2，k=1–4，B=16，9 组对照），3 个 seed 的均值±标准差，附 HBM 字节数和参数量 |
| T2 | Track A 同数据主表：BABILong qa2–5 @32K/128K、MuSiQue 2/3/4 跳、2Wiki、GraphWalks、MRCR、LongBench v2，外加守护指标 LongPPL、NIAH、MMLU、GSM8K、HellaSwag |
| T3 | Qwen 上的消融（R vs H、秩、模式 I vs II、r=4 vs ZHA、前瞻损失开关、LongCE 开关、非对称训练开关、循环层子集），统一用 4 个快速指标 |
| T4 | 效率：32K/128K 下的 KV 显存与索引显存、prefill 时间、batch 1/32/128 的 TPOT、每 token HBM 字节；对比 Dense、QSA、Locked、R、H、H 非对称 |

### 5.5 叙事弧与 Reviewer #2 预案

页数分配：§1 引言 1.25 页 → §2 问题设定（冻结 KV 上的 k 跳、锁死索引为何失败）0.75 → §3 方法 1.5 → §4 命题 0.5 → §5 合成实验 1.25 → §6 Qwen 实验 1.75 → §7 相关工作 0.5 → §8 局限 0.25。

§4 的命题：在乱序 + 分支度 D 的条件下，one-shot 和锁死索引需要 B = Ω(E)；MuRA 需要 κ ≥ D^{k−1} 且依赖顺序；Ours 用 T=k、B=k 即可。资源定义要与 MuRA 的 Thm 3.4 明确区分，并引用它的 Thm 2.7。

| 预期质疑 | 在哪里回应 |
|---|---|
| “这就是 looped transformer” | 只在层内迭代查询，KV 显存 1×，不重复读取 MLP 权重（T4 + 相关工作中的成本表） |
| “MuRA 已经做过等预算多跳” | Fig 3：MuRA 在 Reverse-D1 上复现到 100%，在 Forward/Shuffled 和 D4 上失效；§4 的命题 |
| “收益来自多出来的参数或计算” | Parallel-2G、参数对齐、Depth-Matched（诚实声明“精度相当，但参数更少、decode 字节更少”） |
| “用了合成数据” | Track A 100% 自然文本，所有基线同数据 |
| “用 CoT 也能解决” | Fig 5 |
| “RULER 已经饱和” | VT-final 高跳数、BABILong qa3、GraphWalks |
| “indexer 开销被乘了 T 倍” | r=4 索引复用，T4 实测 |
| “机制真的是值条件的吗” | Fig 2 中的静态对照 + 交叉替换诊断 |

**不能声称的**：通用长上下文全面超过 dense；理论上首次提出“检索深度层级”（MuRA 已经有了）；T≥3 时能擦除旧跳板（除非实测证明遗忘门有效）。

---

## 6. 行动清单与日程

**Day 0（约 3 h）**
- [ ] 下载 Qwen3.5-4B-Base 权重和 tokenizer.json
- [ ] 下载 PG19 验证集（P0.5 用）
- [ ] 安装 FLA、causal-conv1d、FA3
- [ ] Code Gate 0：只在 dense 或模式 II 下验证恒等性（见 §0 第 7 条）

**Day 1，并行执行**
- GPU0 跑 P0：P0.0 → P0.1 → P0.4（构造 oracle）→ P0.2 → P0.3 → P0.5；按 §2.3 和 §4.1 的阈值写下决策。
- GPU1–7 跑 P1：Tier 0（1 h）→ Tier 1（4 h）→ G1-core 拍板 → Tier 2（通宵）。

**Day 2**
- [ ] G1-full 拍板（含 MuRA 是否复现）
- [ ] 同时离线预计算 LSD（4 h）、准备语料和去污染

**Day 3–5**
- [ ] P2：Stage 1a/1b/2 × 4 个模型，然后跑评测

**写进 `05_experiment_log.md` 的预注册项**：所有阈值、实体划分的随机种子、以及“hops ≤ G·T”这条预测。
