# 四路独立审稿 Subagent 评审汇总（v1.0 -> v1.1 修订依据）

本文件归档四位独立审稿 Subagent（涵盖 `flash` [Gemini Neon] × 2、`pro` × 1、`inherit` [Gemini Carbon] × 1）对 `v1.0` 方案的核心挑刺结论及我们的采纳决议。完整推理轨迹见各自Subagent会话日志。

| 审稿角色 | 模型层级 | 会话 ID | 核心抓出的致命问题 |
|---|---|---|---|
| **Neon Math & Optimization Critic** | `flash` (Gemini Neon) | `a87d6551-786a-4cdf-8f99-4a23867f9d2f` | ① `Qwen3.5` `q_proj` 实为 `(16, 512)` 逐头交错 `[q_h, z_h]` 而非前后对半切分，且使用 `(1+w)` 零中心 `RMSNorm`；② `alpha_2=0.1` 破坏第 0 步恒等性且过载普通 token，`alpha_2=0` 陷入二阶鞍点 $\implies$ 提出 **插值重参数化 + 独立归一化增量输入**（同时保 Step-0 严格恒等与一阶非零梯度，且消除 $\|h_0\|$ 淹没与高秩 `[SRC]` 残留）；③ $T\ge 3$ 时 $\sigma(z_t)$ 无法擦除旧跳板，需加遗忘门 $\eta_t$；④ `depth_cache` Thm 3.9 局部性假设不适用于全局 top-$k$，给出严谨三方分离充要条件。 |
| **Neon Systems & Latency Auditor** | `flash` (Gemini Neon) | `aaae8e06-b231-4ae5-8263-3d1b4b95b976` | ① **隐藏权重重载大象**：重跑全秩 `W_Q (41.9MB) + W_O (21.0MB) = 62.9MB > 50MB L2`，在 `Batch=1` 下 `2R-Sp` 比 `1R-Wide(4B=8192)` 慢 `1.38×`，并冲刷 L2 使 Mode II 重读 $S_1$（`1.5B` 流量）；给出完整 H200 Roofline 表与 `Head-Space Bridge (无 W_QO 重载, ~4.2MB)` 替代方案；② **`r=16` AvgPool 信噪比雪崩**：真实语义相关性 $c_{\text{bg}}=0.3$ 下单 token 余弦跌至 `-18.9 dB`，128K Recall@1024 从 `r=4` 的 `80.8%` 崩至 `6.3%`，且浪费 `15/16` 稀疏预算；③ `64K-128K` Stage-1 物化稠密矩阵必 OOM（单层 `137~550 GB`），必须用 Flash-LSE 两遍分块在线 KL Kernel 并拆分 Stage 1a/1b。 |
| **Area-Chair Novelty & Baseline Critic** | `pro` | `348ad721-44e6-4251-8149-436c0c4a3018` | ① `Qwen3.8`（同为 `3:1 GDN:QSA`）单轮 QSA 在常规 `RULER<=128K` 已达 `99.89%`，常规 2~4 跳不足以卡住 8 层全局层，必须压测更高跳（`4~10 hop` + 高干扰）与真实多文档推理；② **Stage-2 混 10% 合成多跳链陷阱**：据 `twohop_mech` 仅 `0.4M` 合成 token 即可让单轮 Dense 飙至 ~100%，混合成链既污染对原版 Dense 的比较，又会让 8 层 `1-round QSA` 同步学会跨层两跳而抹平差距 $\implies$ 主表必须用 **100% 纯自然长文本同数据对照**；③ 提出 **`Document Prefill T=1 / Query+Decode T>=2` 非对称推理**（砍掉 98% Prefill 额外开销）及必补基线（`Depth-Matched +1 Sparse Layer`、`Parallel 2-Group 无反馈`、`1-round QSA + Short CoT` 延迟帕累托）。 |
| **Experimental & Shortcut Auditor** | `inherit` (Gemini Carbon) | `6949b739-bcb4-4914-ac27-2d54276920a9` | ① **Stage-1 三重鸡生蛋死锁**：$q^{\text{idx},(2)}$ 不经 $(A_2,B_2)$，冻结主干在普通语料上会通过把门控 $z_2 \to -\infty$ 二次锁死梯度，令 Indexer 2 退化为克隆 Indexer 1；② **P1 四大作弊漏洞**：$B \ge E_{\text{facts}}$ 全图捞取、$d=256$ 均匀注意力+MLP 超定解码、`SWA(32)×3` 跨边渗透、出入度不平衡父子抵消，以及 `MuRA` 在仅末尾监督下中间位置零梯度假死 $\implies$ 给出信息论鸽巢防作弊参数域（$d=128, |\mathcal{V}_E|=2048, E_{\text{facts}}=384\sim 512, w_{\text{SWA}}=4$, 随机置换环）；③ **P0 `key_handoff` 解析层 $\kappa$ 消耗假阴性**与 **P0.4 5 分钟未见实体低秩 vs 逐头满秩回归探针**；④ 强制 `Qwen3.5-4B-Base`（禁 `<think>` 污染）与块因果掩码 $(b+1)r-1 < i - w_{\text{local}} + 1$。 |

---

## 全部采纳的核心架构与实验升级（已同步至 `00`–`04` v1.1）

1. **修正 `Qwen3.5` 张量解包、Zero-Centered RMSNorm 与 MRoPE 64 维切片**，新增写代码后第 1 步 `T=1` 逐层 `max_abs_diff == 0` 精确对齐单测。
2. **升级第 2 轮更新公式为「解耦归一化输入 + 恒等插值写回」**，并把 **Variant R（复用 `W_Q, W_O` + 非对称 `Doc T=1 / Query T=2`）** 与 **Variant H（头空间桥接，零 `W_Q/W_O` 重载，`~4.2 MB`）** 列为核心双变体，在 P0.4 线性探针与 P1 中直接同台实测。
3. **废除 `r=16` AvgPool 粗块直接展开**：改为复用 Step-0 `r=4` 预压缩索引键（或 `r=16` ZHA LSE 粗筛 $\to$ 块内精确 token 重排），补齐严格块因果与去重掩码，统一采用 `GQA 4 组`（$H_I=8$，每组 2 头共享 1 个压缩键头）。
4. **重构 P1 防作弊合成套件**：按信息论鸽巢界锁死 $d=128, |\mathcal{V}_E|=2048, E_{\text{facts}}=384\sim 512, B \in \{8,16,32\}, w_{\text{SWA}}=4$（句内隔离），使用出入度平衡置换环，补齐 `Forward-Ordered`、`Parallel 2-Group (无反馈)`、`Depth-Matched +1 Sparse Layer`、`MuRA (含多位置辅助监督)`。
5. **重构 P2 训练与评测规范**：锁定 `Qwen3.5-4B-Base`；拆解为 `Stage 1a (无索引器查询预热) -> Stage 1b (冻结查询 + Flash-LSE 在线分块 KL 蒸馏) -> Stage 2 (联合稀疏微调)`；严格区分 **Track A（100% 纯自然长文本同数据对比）** 与 **Track B（同数据高跳数 $k=2..10$ 压测 + 对比 `1-round QSA + Short CoT` 端到端延迟帕累托）**。
