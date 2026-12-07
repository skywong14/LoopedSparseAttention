# HySparse: A Hybrid Sparse Attention Architecture with Oracle Token Selection and KV Cache Sharing (Gao et al., LLM-Core Xiaomi, arXiv 2602.03560v1, 3 Feb 2026)  (`hysparse`, arXiv 2602.03560)

**Overlap:** low — HySparse is a plug-in host for sparse attention, not a competitor to value-conditioned multi-hop routing. Its selection is a single query-only top-k taken from a dense layer's scores and frozen across N layers. It has no within-layer rounds, no query update from values read, and no re-selection. It does overlap with our setting on a few practical points: KV computed once and reused frozen by several attention computations; top-k exact-score block selection with GQA group-max sharing; a FlashAttention kernel that outputs block scores. It also shows that sparse layers can match or beat dense ones at long context (RULER, 80B at 32K: 87.4 vs 82.1). That supports the denoising intuition behind our claim (2), but through a different mechanism and with no rounds.

## summary
HySparse is a pretraining architecture made of repeated hybrid blocks: one full (dense softmax) attention layer followed by N sparse attention layers. The full layer runs a modified FlashAttention kernel that also writes out block-level (64-token) maximum attention probabilities S. A TopK over S, max-pooled over the heads of each GQA group, gives block indices I: top-1024 tokens = 16 blocks per query token. The N following sparse layers all reuse I, and they read the full layer's K/V cache rather than keeping their own. Each sparse layer has two branches. One is block-sparse attention over the selected blocks of the shared KV, using the layer's own query q'. The other is a 128-token sliding-window branch with its own small KV cache. The two branch outputs are combined with sigmoid gates. The paper tests a 7B dense model (36 layers, 1:3 full:sparse; 1T tokens at 8K, then 200B tokens at 32K) and an 80B-A3B MoE (49 layers, 1:11, so only 5 full layers; 500B tokens at 32K). HySparse beats Full-Attn and Hybrid SWA on most general benchmarks and on RULER at 16K/32K. For the 80B MoE it cuts KV cache by about 10×. Token selection happens once per hybrid block, from the full layer's query-key scores only, and is then frozen for all N sparse layers. No routing inside a layer depends on values already read, and there are no within-layer rounds.

## mechanism
Full layer (standard attention): q_t,k_t,v_t = W_{q/k/v} x_t; o_t = sum_{i<=t} softmax_i(q_t^T k_i/sqrt(d)) v_i. Block size B (=64), block column set B_i = {(i-1)B+1,...,min(iB,N)}. Block score: S_t^i = max_{i' in B_i} [ exp(q_t^T k_{i'}/sqrt(d)) / sum_{j<=t} exp(q_t^T k_j/sqrt(d)) ], so S in R^{t x ceil(t/B)} (Eq. 3). These come from a modified FlashAttention (Alg. 1). Each tile's row-max of the logits m~_ij is stored into S_ij. After the row finishes, they are rescaled with S_ij <- (S_ij - m_i)/l_i using the final running max m_i and normaliser l_i, then written to HBM. That is what the paper writes, and it is effectively a normalised block-max probability. TopK over S gives block indices I; k tokens corresponds to k/B blocks (default k=1024, B=64). Under GQA, S is max-aggregated within each query group, so all heads in a group share indices. Sparse layer: q'_t,k'_t,v'_t = W_{q'/k'/v'} x_t (its own projections, from its own input). SWA branch: o'_t = softmax attention of q'_t over k'/v' in window [t-w+1,t], w=128 (Eq. 5). Sparse branch: K~,V~ = concat({K/V[(j-1)B+1 : jB]}_{j in I}), where K/V is the preceding full layer's cache. Then o~_t = sum_{i=1..k} softmax_i(q'_t^T k~_i/sqrt(d)) v~_i (Eqs. 6-7); the same query q'_t is used for both branches. Gating: g~_t, g'_t = sigma(W_{g~/g'} x_t); o_t = g~_t ⊙ o~_t + g'_t ⊙ o'_t (Eqs. 8-9, after Qiu et al. 2025 gated attention). Extras: per-head learnable sink biases on the sparse and SWA attention (gpt-oss style). The last layer is always full attention.

## kv_handling
The sparse-attention branch of each of the N sparse layers reads the K/V cache of the preceding full layer in the same hybrid block (cross-layer KV sharing, as in YOCO/CLA). The SWA branch keeps its own small KV cache (w=128). Sparse layers therefore add almost no KV memory. The 80B model has 5 of 49 layers full, about 10× less KV cache than Full-Attn, and the paper states no extra KV cost relative to Hybrid SWA. Ablation (Table 4): sharing the full-layer KV for both SA and SWA hurts badly (e.g. MMLU 52.8, MMLU-Pro 23.2, BBH 47.2). Sharing only for SA does well (58.4 / 29.0 / 53.9). Future work (not implemented): offload the full-attention KV to external memory, prefetch it, and keep only the selected sparse KV on GPU (cf. OmniKV).

## sparse_or_dense
Hybrid. Full (dense) attention layers alternate with sparse layers that use dynamic block-sparse top-k (1024 tokens, 64-token blocks) plus a dense 128-token sliding-window branch. Sparsity is per query token and per KV group. The selection signal comes from exact dense attention in the full layer, which the paper calls an 'oracle'; there is no learned indexer or proxy.

## value_conditioned_routing
No, not within a layer. Selection I is computed once per hybrid block from the full layer's query-key softmax scores, max-pooled within each GQA group, so it is query-only and single-shot. The same I is reused unchanged by all N sparse layers. The sparse layers' queries q' do change after earlier layers (they come from the updated residual stream), but that only reweights attention inside the fixed set; it never changes which tokens are read. The only routing that depends on earlier reads is across blocks through depth: the next full layer's selection is computed from hidden states that include values read earlier. That is ordinary depth, not an adaptive read loop inside a layer.

## within_layer_iterations
None. Each sparse layer does a single attention pass over the fixed selected blocks plus the SWA window. There are no rounds, no query updates within a layer, and no re-selection. The closest analogue is 'select once in the full layer, then compute N sparse layers on that fixed set', which is structurally like our 'pre-select once, compute T rounds' baseline, but spread across layers rather than within one.

## experiments
Models (Table 1). 7B dense: 36 layers, 32Q/8KV heads, head dim 128, hidden size 4096, ratio 1:3. 80B-A3B MoE: 49 layers, 64Q/4KV heads, head dim 128, hidden size 2048, 8 of 512 experts active, ratio 1:11. Both: SWA 128, sparse block 64, top-1024 tokens; the last layer is full. Training. 7B: 1T tokens at seq 8192 (AdamW, WSD schedule, max lr 8.3e-4, BF16), then 200B tokens at 32,768 (lr 3e-5, RoPE base 640,000). 80B: 500B tokens at 32,768 (max lr 1e-3, RoPE base 640K). Baselines: Full-Attn (in the MoE setting with gated attention) and Hybrid SWA with the same ratio. Benchmarks: BBH, MMLU, MMLU-Redux, MMLU-Pro, DROP, ARC-C, HellaSwag, WinoGrande, TriviaQA, GSM8K, MATH, HumanEval, MBPP, C-Eval, CMMLU, plus RULER at 16K and 32K. Key numbers, 7B (Full / HybridSWA / HySparse): MMLU 56.9/57.5/58.8; MMLU-Pro 26.8/26.5/29.0; GSM8K 33.3/35.6/37.9; DROP 53.1/43.8/52.4. Key numbers, 80B: MMLU 61.8/54.9/62.2; BBH 56.1/48.2/56.3; GSM8K 53.8/45.3/54.1; MATH 28.6/25.8/30.8; HumanEval 35.4/31.7/38.4. RULER totals: 7B 16K 93.0/91.6/94.1; 7B 32K 88.2/84.2/89.3 (CWE 16.6/10.4/38.8); 80B 16K 93.6/72.7/90.6; 80B 32K 82.1/69.5/87.4 (MK3 77.0/61.0/98.4). Ablations (7B, Table 4). Oracle selection without KV sharing, with vs without the intra-layer SWA branch: DROP 52.2 vs 46.4, GSM8K 37.7 vs 29.7, BBH 52.4 vs 48.2, so the SWA branch is essential. KV sharing for SA only vs for SA and SWA: see kv_handling. Not stated: wall-clock or throughput, kernel latency, FLOPs, decoding speed, contexts above 32K, and any sweep over budget k, block size or hybrid ratio. The kernel overhead is only described as 'negligible'.

## theory
none

## claims_already_covered
(1) Not covered. There are no multi-round or re-routing comparisons and no equal-budget comparison against one-shot wide top-k. Their design is in effect a cross-layer 'pre-select once' scheme. (2) Only indirectly: sparse (HySparse) ≥ dense (Full-Attn) on RULER at 32K for both scales and on many general tasks. But there is no {dense, sparse} × {1, 2 rounds} design, and the comparison mixes in hybrid ratio and the SWA branch. (3) Not covered. Selection is effectively free because it comes out of the dense layer's FlashAttention, so there is no indexer cost to multiply; they do not re-rank a candidate pool. (4) Not covered (no theory). (5) Not covered. (6) Not covered. There is no conversion of a pretrained model; everything is trained from scratch, and GQA heads share indices rather than being chained.

## differentiators
1) Our routing depends on values already read, inside a single layer (q_{t+1} = q + W_t o_t), so each hop's token set can change. HySparse's I is fixed per block, comes from a different (earlier) layer's query-key scores, and is never updated by values read. 2) Our rounds sit inside one layer at an equal read budget B split into T rounds. HySparse reuses one selection across N layers to save compute and KV memory, not to do adaptive multi-hop retrieval. 3) HySparse needs a dense O(n^2) full-attention layer as the selector ('oracle'); ours works with a lightweight indexer or block summaries in a fully sparse layer. 4) We can frame HySparse as a 'pre-select once, compute many' baseline. Our method could also plug into it: re-route within the full layer's top-k candidate pool (or its full S scores) in later sparse layers using a value-updated query. That would be a natural candidate-pool re-ranking test for claim (3). 5) HySparse offers no theory on rounds of adaptive access.

## useful_for_us
- Baseline and host: HySparse-style 'oracle top-k from a dense layer, reused with shared KV' as a strong select-once comparator. A HySparse+re-route variant could re-rank the full layer's block scores S with a value-updated query in each sparse layer, at no extra indexer scan.
- Kernel trick: a modified FlashAttention that stores each tile's row-max logit and rescales after the row with (S - m)/l. This gives block-max attention probabilities almost for free, useful for oracle-recall diagnostics and for producing candidate pools (follows SeerAttention / SeerAttention-R).
- Defaults: block size 64, top-1024 tokens (16 blocks), SWA 128, GQA group-max index sharing, per-head learnable sink bias, sigmoid output gating per branch.
- Ablation lesson: keep a separate local SWA branch with its own KV even when global selection is oracle-quality. Removing it cost GSM8K -8.0 and DROP -5.8. Forcing the local branch onto the shared global KV also hurts.
- Benchmarks and numbers to compare against: RULER 16K/32K per-subtask (S1-3, MK1-3, MQ, MV, VT, CWE, FWE). CWE and MK3 are where sparse helps most. The 80B Full-Attn RULER total at 32K is 82.1 vs HySparse 87.4, evidence that sparse can beat dense at long context.
- Related cross-layer salient-token-stability literature (TidalDecode, OmniKV, Kascade, LessIsMore, Delta) supports the 'pre-select once' baseline framing.

## papers_to_follow_up
- SeerAttention: Learning intrinsic sparse attention in your LLMs (arXiv 2410.13276)
- SeerAttention-R: Sparse attention adaptation for long reasoning (arXiv 2506.08889)
- OmniKV: Dynamic context selection for efficient long-context LLMs (ICLR 2025)
- TidalDecode: Fast and accurate LLM decoding with position persistent sparse attention (arXiv 2410.05076)
- Kascade: A practical sparse attention method for long-context LLM inference (arXiv 2512.16391)
- Less is more: Training-free sparse attention with global locality for efficient reasoning (arXiv 2508.07101)
- Delta: Dynamic layer-aware token attention for efficient long-context reasoning (arXiv 2510.09883)
- DeepSeek-V3.2 (DSA) (arXiv 2512.02556)
- Native Sparse Attention (arXiv 2502.11089)
- MoBA: Mixture of block attention (arXiv 2502.13189)
- InfLLM-v2: Dense-sparse switchable attention (arXiv 2509.24663)
- Quest: Query-aware sparsity (arXiv 2406.10774)
- You Only Cache Once (YOCO) (NeurIPS 2024)
- Reducing transformer KV cache size with cross-layer attention (CLA) (NeurIPS 2024)
- SwiftKV (EMNLP 2025)
- MiniCache (NeurIPS 2024)
- Gated attention for LLMs (arXiv 2505.06708)
- MiMo-V2-Flash technical report (arXiv 2601.02780)
- LIL: Less is less when applying post-training sparse-attention algorithms in long-decode stage (arXiv 2601.03043)

## quotes
> p.1: "HySparse strategically derives each sparse layer’s token selection and KV caches directly from the preceding full attention layer."

> p.4: "The full attention layer computes standard scaled dot product self-attention but additionally outputs block-wise attention importance scores 𝑆, from which we derive TopK block indices. These indices are then reused by the next 𝑁sparse layers."

> p.5: "HySparse only materializes block-level (tile-level) maximum attention scores for TopK selection."

> p.5: "In HySparse, the default 𝑘and 𝐵is 1024 and 64, respectively. Under Grouped-Query Attention (GQA) (Ainslie et al., 2023), we further aggregate 𝑆within each query group (via a group-wise maximum) so that all heads in the same group share identical sparse indices"

> p.6: "Block Sparse Attention branch attends only to key-value blocks indexed by I, where both I and the KV cache are derived from the preceding full attention layer. SWA branch attends to a local sliding window of size 𝑤with its own small KV cache"

> p.9: "HySparse remains competitive with Full-Attn at 16k (90.6 vs. 93.6) and notably surpasses it at 32k (87.4 vs. 82.1), driven by large recoveries on difficult components such as MK3 (98.4 vs. 77.0)"
