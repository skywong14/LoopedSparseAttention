# MoBA: Mixture of Block Attention for Long-Context LLMs  (`moba`, arXiv 2502.13189)

**Overlap:** low — MoBA is a single-shot, query-only block-sparse attention mechanism: every query routes once per layer using only q and block-mean-pooled keys, with no within-layer iterations, no query update from retrieved values, and no value-conditioned re-routing. Its primary relationship to our work is as one of the target sparse-attention baselines/substrates mentioned in Claim (6) ("plug-in for DSA/NSA/MoBA/QSA") and as an existing engineering template for block-mean key summaries and online-softmax combination of local + remote blocks.

## summary
MoBA (Mixture of Block Attention, Moonshot AI) applies Mixture-of-Experts routing to Transformer self-attention as a parameter-free, drop-in replacement for full attention in long-context LLMs. It partitions the sequence into contiguous KV blocks of size B, scores each past block via the dot product between the query and the block's mean-pooled keys, and selects the top-k blocks alongside a mandatory causally masked current block, computing attention with variable-length FlashAttention and online softmax. In Chinchilla scaling experiments (568M–2.1B), MoBA matches full attention validation loss at 8K (81.25% sparsity) and progressively narrows the trailing-token loss gap at 32K (95.31% sparsity). Continually pre-trained from Llama 3.1 8B up to 1M tokens (with the last 3 of 32 layers kept as full attention, and MoBA used for prefill only during evaluation), MoBA matches full attention on LongBench @32K, RULER @128K, and 1M Needle-in-a-Haystack while achieving up to 6.5x attention speedup at 1M tokens and 16x at 10M tokens.

## mechanism
MoBA partitions a context of length N into n contiguous blocks of size B = N / n, with block i spanning I_i = [(i - 1) * B + 1, i * B] (Eq. 3, p. 3). For each query q, the affinity score to block i is the inner product with the sequence-wise mean-pooled keys of that block: s_i = <q, mean_pool(K[I_i])> (Eq. 6, p. 3). Top-k gating assigns g_i = 1 if s_i in Topk({s_j | j in [n]}, k) else 0 (Eq. 5, p. 3), yielding the attended index set I = union_{g_i > 0} I_i and attention output MoBA(q, K, V) = Softmax(q K[I]^T) V[I] (Eqs. 2, 4, p. 3; scaling factor 1/sqrt(d) omitted in paper's notation). Causality is enforced in two ways (p. 4): (1) future blocks with pos(q) < i * B receive s_i = -inf and g_i = 0; (2) the current block containing pos(q) is unconditionally routed (g_i = 1, acting like an MoE shared expert) and computed with a causal mask. In implementation (Alg. 1, p. 5), current-block attention O_s = flash_attention_varlen(Q_s, K_tilde_s, V_tilde_s, causal=True) and selected-historical-block attention O_m = flash_attention_varlen(Q_m, K_tilde_m, V_tilde_m, causal=False) are computed separately and merged via online softmax: O = combine_with_online_softmax(O_s, O_m). Because MoBA adds no parameters, it supports stage-wise switching and layer-wise hybrid full/sparse attention.

## kv_handling
Standard Transformer K, V projections in R^{N x h x d} are computed once from the layer input with zero added or removed parameters, and the full KV cache is retained intact (no eviction or compression). A block-level key summary K_bar = mean_pool(K, B) in R^{n x h x d} is computed for gating. During MoBA execution, only selected historical blocks and the current block are read; however, in downstream evaluation (Sec. 3.3, p. 9), MoBA is used for prefill only while full attention is used during generation/decoding.

## sparse_or_dense
Block-sparse attention (single-shot top-k block routing per query/head), with configurable sparsity (e.g., 81.25% at 8K with B=512, top-k=3; 95.31% at 32K with B=512, top-k=3 and at 1M with B=4096, top-k=12; 62.5% on RULER @128K). Supports seamless hybrid switching with dense full attention per layer or per training/inference stage.

## value_conditioned_routing
no — Block selection uses only the query and mean-pooled keys (s_i = <q, mean_pool(K[I_i])>, Eq. 6, p. 3). Values V are never used to determine routing or update queries.

## within_layer_iterations
none (single-shot / 1 round per layer; no within-layer iteration or re-routing).

## experiments
1. Scaling laws (Table 1, Fig. 3, p. 6–7): 5 Chinchilla-optimal models (568M/10.8B tok, 822M/15.3B, 1.1B/20.6B, 1.5B/27.4B, 2.1B/36.9B; B=512, top-k=3). At 8K (81.25% sparsity), MoBA fits L(C) = 2.625 * C^-0.063 vs. Full 2.622 * C^-0.063 (within 1e-3). At 32K trailing LM loss (last 2K tokens, 95.31% sparsity), MoBA fits 1.546 * C^-0.108 vs. Full 1.464 * C^-0.097 (gap narrows with compute).
2. Fine-grained block segmentation ablation (1.5B, 32K, fixed 75% sparsity, Fig. 4, p. 7): sweeping top-k/#blocks across 2/8, 4/16, 8/32, 16/64, 32/128 improves validation LM loss by ~1e-2 toward the full-attention baseline.
3. Hybrid training & SFT (1.5B, 32K, 30B tokens, B=2048, top-k=3, Sec. 3.2, Fig. 5, p. 7–8): MoBA 90% + Full 10% matches full attention position-wise LM loss with no switching loss spike; layer-wise hybrid (making last 1, 3, 5, or 10 layers full attention) substantially closes the SFT loss gap caused by prompt loss masking.
4. Downstream LLM evaluation (Sec. 3.3, Table 2, Fig. 7, p. 8–9): Llama 3.1 8B Base continually pre-trained 128K -> 256K -> 512K -> 1M (MoBA activated for 100B tokens with B=4096, top-k=12, 95.31% sparsity at 1M; last 3 of 32 layers kept as full attention; followed by SFT 32K->1M). Evaluated with MoBA for prefill only and full attention for generation: Llama-8B-1M-MoBA vs. Llama-8B-1M-Full scores 0.7818 vs. 0.7849 on RULER @128K (62.5% sparsity), 0.4828 vs. 0.4821 on LongBench @32K, 0.4209 vs. 0.4016 on Loogle, 0.7278 vs. 0.7142 on GSM8K, 0.4903 vs. 0.4904 on MMLU, 0.6951 vs. 0.7012 on HumanEval; NIAH up to 1M (Fig. 7) achieves strong retrieval across depths/lengths.
5. Efficiency (Sec. 3.4, Fig. 2, p. 5, 10): Up to 6.5x attention forward speedup over FlashAttention at 1M tokens (Llama-8B-1M-MoBA) and 16x at 10M tokens (fixed 95.31% sparsity: 64 blocks, top-k=3).

## theory
none (no formal theorems or proofs; includes an informal observation on p. 4 that Sliding Window Attention and Attention Sink are special cases of MoBA under static gating networks, plus empirical power-law fits L(C) = a * C^-b).

## claims_already_covered
None of our claims (1)–(6) are covered by MoBA:
- (1) Equal-budget multi-round vs. one-shot wide top-k: Not covered (MoBA performs strictly 1-round / one-shot top-k block routing per layer).
- (2) Sparse multi-round >= dense multi-round at long context: Not covered (MoBA only compares 1-round sparse against 1-round dense full attention, where MoBA slightly lags on 32K trailing LM loss and SFT unless full-attention layers are hybridized).
- (3) Cheap re-routing / block summaries so indexer scan is not multiplied by T: Not covered as multi-round re-routing, though MoBA's single-shot mean_pool(K[I_i]) block summary is a directly relevant cheap-routing primitive.
- (4) Theory on rounds of adaptive access per layer (k-hop pointer chasing): Not covered (paper contains no formal theory).
- (5) Order-agnostic hops initiated from the current position: Not covered (only 1 round within a layer).
- (6) Plug-in for DSA/NSA/MoBA/QSA & converting parallel GQA heads into chained heads: Not covered (MoBA is the base block-sparse architecture itself, not a multi-round or chained-head plug-in).

## differentiators
1. Value-conditioned iterative routing vs. single-shot query-only routing: MoBA computes block affinity once from (q, mean_pool(K[I_i])) and never updates q or re-routes based on read values V; Read-then-Route splits budget B across T rounds with q_{t+1} = q + W_t o_t so subsequent reads depend on retrieved values.
2. Multi-hop within a single sparse layer vs. relying on depth / full-attention layers: MoBA can only compose hops across separate layers and falls back to full attention in the last several layers during SFT (e.g., last 3/32 layers) and during generation in benchmark evals (p. 9), whereas Read-then-Route performs T adaptive hops within one sparse layer.
3. Coarse contiguous block selection vs. adaptive refinement: MoBA routes exclusively to whole contiguous blocks of size B (512–4096 tokens) via mean-pooled keys, whereas Read-then-Route can refine/re-rank or chain reads across rounds.

## useful_for_us
1. Block-mean key routing + online softmax composition (Alg. 1, p. 5) as a clean plug-in substrate for Claim (6) and a block-summary mechanism for Claim (3).
2. Trailing-token / position-wise LM loss evaluation (Sec. 3.1 & Appendix A.1, p. 7, 13–15): aggregate LM loss masks long-context degradation due to short-document bias; measuring loss on the last 2K tokens of full-length 32K sequences isolates sparse-vs-full gaps.
3. Fine-grained block segmentation result (Fig. 4, p. 7): finer blocks at fixed sparsity improve LM loss by ~1e-2, important when tuning a MoBA baseline.
4. SFT prompt-masking gradient pitfall (Sec. 3.2, Fig. 5b–c, p. 8) and MoBA's prefill-only eval setup (p. 9): notable limitations of single-shot sparse attention that motivate testing whether multi-round routing eliminates the need for full-attention fallback layers.
5. Reference numbers on Llama-8B-1M (Table 2, p. 9) and open-source implementation (https://github.com/MoonshotAI/MoBA).

## papers_to_follow_up
- Why Does the Effective Context Length of LLMs Fall Short? (An et al., 2024, arXiv:2410.18745)
- Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference (Tang et al., 2024, arXiv:2406.10774)
- SeerAttention: Learning Intrinsic Sparse Attention in Your LLMs (Gao et al., 2024, arXiv:2410.13276)
- LongHeads: Multi-Head Attention is Secretly a Long Context Processor (Lu et al., 2024, arXiv:2402.10685)
- RetrievalAttention: Accelerating Long-Context LLM Inference via Vector Retrieval (Liu et al., 2024, arXiv:2409.10516)
- MInference 1.0: Accelerating Pre-filling for Long-Context LLMs via Dynamic Sparse Attention (Jiang et al., 2024, arXiv:2407.02490)
- CoLT5: Faster Long-Range Transformers with Conditional Computation (Ainslie et al., 2023, arXiv:2303.09752)

## quotes
> "In this work, the score si is computed by the inner product between q and the mean pooling of K[Ii] along the sequence dimension:" (p. 3)

> "To address this, we enforce that each token must be routed to its respective current block and apply a causal mask during the current block attention." (p. 4)

> "MoBA is designed to be a substitute for full attention, maintaining the same number of parameters without any addition or subtraction." (p. 4)

> "To address this issue, we propose a hybrid approach — switching the last several Transformer layers from MoBA to full attention, while the remaining layers continue to employ MoBA." (p. 8)

> "In particular, across all evaluation tasks, MoBA is used for prefill only, while we switch to full attention during generation for better performance." (p. 9)

> "In our exploration of long-context scalability, we made a pivotal discovery: the trailing tokens account for the majority of the performance discrepancy between the full context baseline and the newly proposed sparse attention architectures." (p. 13)
