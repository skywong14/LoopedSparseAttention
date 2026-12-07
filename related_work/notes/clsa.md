# You Only Index Once: Cross-Layer Sparse Attention with Shared Routing (CLSA), Sun, Zhang, Dong, Wang, Wei (Microsoft Research / Tsinghua), arXiv 2606.06467v1, 4 Jun 2026  (`clsa`, arXiv 2606.06467)

**Overlap:** low — CLSA shares a few basic ingredients with our setting: a frozen KV cache computed once, token-level top-k sparse attention with a lightweight DSA-style indexer, and concern about indexer and top-k cost. Its core contribution goes the other way from ours. It computes the routing index once from a query-only representation and freezes it across 16 layers, assuming salient tokens are stable across layers. We re-route within a layer, conditioned on values already read. There are no rounds, query updates, multi-hop retrieval or theory. It matters to us mainly as (a) evidence and a framing that the top-k scan is a wall-clock bottleneck, which motivates our claim (3) about cheap re-routing, and (b) a contrasting design to cite under 'query-only, shared routing'.

## summary
CLSA is built on the YOCO decoder-decoder architecture. A 4B model has 32 layers: 16 self-decoder layers using SWA with window 512, then 16 cross-decoder layers that all read one shared KV cache. CLSA makes the cross-decoder layers sparse with a single lightweight single-head indexer. The indexer computes token-level top-k (k = 2048) once per query token, and all 16 cross-decoder layers reuse that index. Each layer keeps its own query projection and FFN. The indexer is trained in two stages. First, KL distillation toward the dense attention averaged over all layers and heads, with the backbone frozen. Second, LM loss plus 0.1 × KD. Quality is close to dense YOCO on short-context benchmarks, RULER at 16K/32K and long-context validation loss. The paper reports up to 7.6x decode and 17.1x overall throughput over a dense Transformer at 128K in vLLM on B200 GPUs. The paper is about efficiency: routing is computed once and is query-only, so it is the opposite of value-conditioned or multi-round re-routing. It has no multi-round, no hop and no theory component.

## mechanism
Shared memory: H in R^{n x d} are the self-decoder outputs. K and V in R^{n x d} form the shared KV cache. Dense YOCO cross-attention is O^(l) = Attn(Q^(l), K, V) (Eq. 1). CLSA adds a single-head indexing branch on the shared hidden states: Q_idx = H W^Q_idx, K_idx = H W^K_idx, both in R^{n x d_idx} (Eq. 2). It then computes I = Q_idx K_idx^T and S_t = TopK(I_t, k) (Eq. 3). Each cross-decoder layer l computes O^(l)_t = Attn(Q^(l)_t, K_{S_t}, V_{S_t}) (Eq. 4). Because Q_idx comes from H, the routing query depends only on the self-decoder representation of the current token. It is computed once, before any cross-decoder layer, and is identical for all 16 cross-decoder layers and all heads. Training: the target is A_bar = 1/(LH) sum_l sum_h softmax(Q^(l,h) K^(h)T) (Eq. 5), and L_KD = 1/n sum_t KL(sg[A_bar_t] || softmax(I_t)) (Eq. 6). Stage 1 (indexer warmup, backbone frozen): L = L_KD. Stage 2: L = L_LM + lambda L_KD with lambda = 0.1. Sparse adaptation uses 32K sequences and 8M tokens per step: 2500 steps at LR 3e-4 (500 warmup), then 2500 steps at 3e-5. This starts from a dense YOCO pretrained for 125k steps at 8K, then 10k steps at 32K. Complexity (Table 1), YOCO (CLSA) decoding: O(L/2 (W1+W2) D + eta N), versus O(L W2 D + eta L N) for DSA.

## kv_handling
There is one shared KV cache, YOCO style, produced once by the self-decoder and reused by all 16 cross-decoder layers. The self-decoder keeps only SWA caches of window 512. KV memory is O((N + W1 L) D). Positional encoding is RNoPE: RoPE (base 1e4) only in the SWA self-decoder, and NoPE in the global cross-attention. Each cross-decoder layer reads only K_{S_t} and V_{S_t}, the 2048 tokens chosen by the shared indexer.

## sparse_or_dense
Sparse, token-level top-k with k = 2048 ('maximal activated tokens'), in the cross-decoder layers. The self-decoder uses sliding-window attention (window 512). The authors argue that token-level selection beats block-sparse selection for quality.

## value_conditioned_routing
No. Routing depends only on Q_idx = H W^Q_idx, a projection of the self-decoder hidden state, scored against index keys. It is computed once, before any cross-decoder layer reads any value. Later layers cannot change the selection based on what earlier layers retrieved. The set S_t is fixed across all 16 cross-decoder layers. The paper also motivates sharing by the claim that salient tokens are stable across layers, which is the opposite of our premise that what to read next should change after reading.

## within_layer_iterations
None. Each cross-decoder layer does one sparse attention over the fixed shared set S_t. There are no rounds, query updates or re-routing within a layer or across layers.

## experiments
Models: 4B scale. Transformer baseline (RoPE base 5e5), YOCO (Dense) and YOCO (CLSA). Hidden 2560, FFN 7680, 32 layers, 20 heads, 4 KV heads, head dim 128, QK-norm, GQA; YOCO splits into 16 self-decoder and 16 cross-decoder layers. Budget k = 2048 in the main runs; Table 4 also measures 512, 1024 and 4096.

Short benchmarks (Table 2; Transformer / YOCO-Dense / CLSA):
- ARC-C .453 / .461 / .465
- BBH .420 / .411 / .418
- GSM8K .434 / .430 / .470
- HellaSwag .667 / .676 / .674
- HumanEval .384 / .396 / .396
- MMLU .527 / .519 / .513
- DROP .366 / .387 / .391
- WinoGrande .638 / .630 / .616

Long context: RULER only, at 16K and 32K (Table 3). Columns: S1–S3, MK1–MK3, MQ, MV, QH, QS, CWE, FWE.
- No VT column appears.
- The paper does not expand the abbreviations; QH/QS presumably mean HotpotQA/SQuAD QA, but that is not stated.
- Averages at 16K: TRM 64.4, Dense 62.7, CLSA 62.9.
- Averages at 32K: TRM 46.2, Dense 52.3, CLSA 53.1.
- Gains at 32K are 'mainly from the harder multi-needle settings', especially MK1 and MK2: CLSA 58.4 / 88.8 vs Dense 53.2 / 84.0.
- CLSA is lower than Dense on some tasks: at 32K, MK3 38.0 vs 43.6 and FWE 50.2 vs 60.3; at 16K, FWE 61.6 vs 67.0.
- No BABILong, no multi-hop-specific long-context benchmark beyond RULER, and nothing beyond 32K for quality.

Validation loss vs length, 8K–32K, Books/ArXiv/StarCoder (Fig. 2): Dense and CLSA curves nearly overlap.

Table 4, attention coverage at k = 512 / 1024 / 2048 / 4096:
- StarCoder 62.3 / 76.3 / 84.1 / 90.7%
- Books 51.4 / 65.1 / 76.3 / 84.1%
- ArXiv 55.8 / 67.7 / 80.7 / 89.6%

Table 4, cross-entropy at the same budgets (dense in brackets; delta at k = 2048):
- StarCoder .5789 / .5717 / .5699 / .5703 (dense .5703), delta2048 −0.0004
- Books 1.772 / 1.756 / 1.750 / 1.748 (dense 1.7446), delta2048 +0.0054
- ArXiv 1.107 / 1.090 / 1.0844 / 1.0837 (dense 1.0818), delta2048 +0.0026

Efficiency, vLLM on B200, relative to the Transformer at 8K–128K (Fig. 3):
- Prefill speedup 2.04 / 2.78 / 6.29 / 11.68 / 20.35x.
- Decode speedup 1.42 / 2.05 / 3.10 / 4.36 / 7.60x.
- Raw decode at 128K: TRM 431, Dense 961, CLSA 3277 tok/s.
- Overall at 128K: 62.5, 599, 1068 tok/s (17.1x).

Per-layer latency at 128K (Table 9):
- TRM total 2.28 ms (attention 2.11).
- Dense YOCO 1.04 ms.
- CLSA 0.31 ms: MLP 0.17, sparse attention 0.05, amortized top-k 0.08 (one-off top-k divided by 32).

Fig. 5 compares per-layer latency at 128K for DSA (top-k every layer), IndexCache (index reused across 4 layers) and HySparse. DSA is slower than the dense Transformer because unamortized top-k dominates. Fig. 4 shows that one unamortized 128K top-k can cost as much as dense attention or more. These are latency comparisons only; there is no quality comparison against DSA, IndexCache or HySparse.

Ablations not reported:
- No quality ablation of shared routing vs per-layer routing.
- No per-layer indexers within YOCO.
- No ablation of sharing granularity.

## theory
None. The only analysis is the complexity table (Table 1). There are no theorems.

## claims_already_covered
(1) Not covered: there is no multi-round re-routing and no equal-budget one-shot comparison; CLSA is closer to 'pre-select once'. (2) Not covered: there is no 2x2 comparison. The paper only observes that sparse CLSA beats dense YOCO on the RULER 32K average (53.1 vs 52.3) and on MK1/MK2. This is weak, incidental evidence consistent with 'top-k denoises at long context'. (3) Partially related as motivation only: the paper measures that one unamortized top-k at 128K can match or exceed dense attention latency (Fig. 4, Table 9). It addresses this by amortizing across layers, not by candidate-pool re-ranking. (4) Not covered: no theory. (5) Not covered. (6) Not covered: CLSA requires a YOCO architecture and continued training (dense pretraining then sparse adaptation). It is not a plug-in for pretrained GQA models, and there are no chained heads.

## differentiators
- Routing source: CLSA routes once per token from the self-decoder state (query-only) and freezes S_t across all cross-decoder layers. We re-route within a layer, using queries updated by values already read (q_{t+1} = q + W_t o_t).
- Cross-layer stability: CLSA explicitly relies on 'salient tokens tend to remain relatively stable across nearby transformer layers'. Our premise is that for multi-hop retrieval the right tokens change after reading. Because CLSA cannot retrieve a token whose relevance only shows after an earlier read, it is a natural foil.
- Cost: CLSA cuts indexer cost by sharing the scan across layers (1 scan / 16 layers). Our claim (3) cuts the extra cost of T rounds by re-ranking a candidate pool. The two are complementary: one shared full scan could produce a candidate pool, then cheap value-conditioned re-ranking inside each layer or round.
- Evaluation: CLSA evaluates no long-context multi-hop tasks beyond RULER (MK/MQ/MV/QA) at 32K or less, and has no BABILong or pointer-chasing tasks. We can show what one-shot shared routing cannot do.

## useful_for_us
- Baselines: CLSA, IndexCache (index reuse across 4 layers, arXiv 2603.12201), HySparse (arXiv 2602.03560) and DSA as 'query-only / shared-routing' baselines. A natural ablation for us is to share the round-1 index across layers (CLSA-style) vs value-conditioned re-routing.
- Training recipe: indexer KD toward layer- and head-averaged dense attention, KL(sg[A_bar] || softmax(I)). Indexer warmup with the backbone frozen, then LM + 0.1·KD. Useful for training our per-round indexers. For round t, the KD target could be dense attention under q_t.
- Budget and coverage: k = 2048 covers about 76–84% of dense attention mass at 32K with negligible CE loss (Table 4), and k = 512 still covers 51–62%. This is a reference for choosing B and B/T.
- Cost numbers: at 128K on B200, sparse attention is 0.05 ms per layer while one top-k pass costs as much as dense attention (about 0.87–2.1 ms scale) unless amortized. T full-scan rounds would be prohibitive in wall-clock terms, which strongly supports our claim (3) design: re-rank within a candidate pool instead of rescanning.
- RULER per-task breakdown at 16K/32K (MK1–3, MQ, MV, QH, CWE, FWE) is a reference format.
- Their claim that sparse beats dense at 32K on multi-needle tasks is an anecdote for our claim (2).

## papers_to_follow_up
- IndexCache: Accelerating sparse attention via cross-layer index reuse (arXiv 2603.12201)
- HySparse: A hybrid sparse attention architecture with oracle token selection and kv cache sharing (arXiv 2602.03560)
- You Only Cache Once: Decoder-decoder architectures for language models (YOCO, arXiv 2405.05254)
- DeepSeek-V3.2 (DSA, arXiv 2512.02556)
- Kascade: A practical sparse attention method for long-context LLM inference (arXiv 2512.16391)
- OmniKV: Dynamic context selection for efficient long-context LLMs (ICLR 2025)
- TidalDecode: Fast and accurate LLM decoding with position persistent sparse attention (arXiv 2410.05076)
- DELTA: Dynamic layer-aware token attention for efficient long-context reasoning (arXiv 2510.09883)
- Rectified sparse attention (arXiv 2506.04108)
- SeerAttention (arXiv 2410.13276) and SeerAttention-R (arXiv 2506.08889)
- Quest: Query-aware sparsity for efficient long-context LLM inference (arXiv 2406.10774)

## quotes
> p.1: "The core idea is to share not only the KV cache across cross-decoder layers, but also the routing index. A single indexer computes token-level top-k selection once and reuses the resulting index across layers"

> p.3: "The central idea is to bind the routing index to the shared KV cache, rather than treating them as separate objects. Once multiple decoder layers attend to the same KV cache, they should also reuse the same routing index, so inference only needs to compute top-k once."

> p.4: "Intuitively, the shared indexer learns to preserve the consensus salient tokens that remain important across the full decoder stack."

> p.7: "At 128K context, DSA is slower than the dense Transformer because the unamortized token top-k dominates per-layer cost."

> p.9: "The validity of this sharing comes from the empirical similarity of cross-layer attention scores induced by the data distribution and shared KV memory, rather than from an imposed block structure"

> p.6: "At 32K, where long-range interference becomes more pronounced, CLSA achieves the best average score among all models. The improvement is mainly driven by stronger robustness on the more difficult multi-needle settings, especially MK1 and MK2"
