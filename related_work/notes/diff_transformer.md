# Differential Transformer  (`diff_transformer`, arXiv 2410.05258)

**Overlap:** low — Overlap is low and purely motivational/evaluative. Diff Transformer addresses the same long-context failure mode—softmax attention assigning non-negligible probability mass to irrelevant context ("attention noise" / softmax dilution)—and evaluates on overlapping long-context and multi-hop QA benchmarks (multi-needle retrieval, HotpotQA, 2WikiMQA, 64K NLL). However, its mechanism is orthogonal to Read-then-Route: it computes two dense single-pass softmax maps directly from X and subtracts them, with no sparse KV budget/top-k routing, no sequential rounds within a layer, and no value-conditioned query updates.

## summary
Differential Transformer (ICLR 2025) replaces standard softmax attention in decoder-only LLMs with differential attention, which partitions queries and keys into two groups and takes the difference of two dense softmax attention maps—(softmax(Q1 K1^T / sqrt(d)) - lambda * softmax(Q2 K2^T / sqrt(d))) V—to cancel common-mode "attention noise" assigned to irrelevant context, followed by headwise RMSNorm (GroupNorm) scaled by (1 - lambda_init). Across 830M–13.1B parameter scaling studies and 3B models trained up to 1T tokens (and extended to 64K context), DIFF Transformer matches Transformer validation loss with ~60–65% of the parameters or training tokens while improving multi-needle retrieval, 64K book NLL, many-shot in-context learning (and prompt-order robustness), contextual hallucination on summarization and LongBench QA, activation outlier magnitude / 4-bit logit quantization, and mathematical reasoning, at a 5–12% throughput overhead using FlashAttention-2.

## mechanism
Given input X in R^{N x d_model}, each layer projects [Q1; Q2] = X W^Q, [K1; K2] = X W^K, and V = X W^V where Q1, Q2, K1, K2 in R^{N x d} and V in R^{N x 2d} (W^Q, W^K, W^V in R^{d_model x 2d}). Differential attention computes: DiffAttn(X) = (softmax(Q1 K1^T / sqrt(d)) - lambda * softmax(Q2 K2^T / sqrt(d))) V (Eq. 1, p. 2). The scalar lambda is shared across heads within a layer and re-parameterized as: lambda = exp(lambda_q1 . lambda_k1) - exp(lambda_q2 . lambda_k2) + lambda_init (Eq. 2, p. 2), with learnable vectors lambda_q1, lambda_k1, lambda_q2, lambda_k2 in R^d and default initialization lambda_init = 0.8 - 0.6 * exp(-0.3 * (l - 1)) for layer index l in [1, L]. Multi-head output applies headwise RMSNorm (denoted LN / GroupNorm) and a fixed scale (1 - lambda_init) to align gradient flow with standard Transformer: head_i = (1 - lambda_init) * LN(DiffAttn(X; W_i^Q, W_i^K, W_i^V, lambda)), MultiHead(X) = Concat(head_1, ..., head_h) W^O (Eq. 3, p. 3), where h = d_model / (2d). The layer macro layout uses pre-RMSNorm and SwiGLU FFN: Y^l = MultiHead(LN(X^l)) + X^l, X^{l+1} = SwiGLU(LN(Y^l)) + Y^l (Eqs. 4-5, p. 4).

## kv_handling
Standard dense KV cache computed once per layer from the layer input X: [K1; K2] = X W^K (total dimension 2d per Diff head) and V = X W^V (dimension 2d per Diff head), with h = d_model / (2d) heads (half the head count of standard Transformer so total K/V projection sizes and FLOPs match). No KV compression or sparse KV eviction/selection is implemented; KV cache compression is explicitly left as future work (p. 10).

## sparse_or_dense
Dense attention at execution time (computes two full dense softmax attention matrices per head using FlashAttention, FlashDiffAttn_1/2 in Appendix A, p. 15); subtracting the two softmax maps promotes emergent sparse attention score distributions, but no tokens or KV entries are skipped or sparsely routed.

## value_conditioned_routing
No. Attention maps are dense and computed strictly in parallel from Q1, K1 and Q2, K2 projected from the layer input X; there is no routing decision and no dependence on any read value vectors V.

## within_layer_iterations
None (1 single pass per layer: the two softmax maps A1 and A2 are computed simultaneously in parallel from X, subtracted once, and multiplied by V).

## experiments
Models & scales: Pretrained 3B-size models (2.8B params, 28 layers, d_model=3072, d=128, 12 Diff heads vs 24 Transformer heads, 4K seq len, 4M batch) on 1T tokens (Table 1) and 350B tokens (Appendix B, Table 8); scaling sweeps at 830M, 1.4B, 2.8B, 6.8B, 13.1B (10B tokens, 2K seq len, Fig. 3a, App. E) and token scaling up to 360B tokens at 3B (Fig. 3b). Length extension of 3B (350B ckpt) to 64K for 1.5B tokens (RoPE theta=640,000, Sec. 3.3). Baselines: LLaMA-style Transformer (pre-RMSNorm, SwiGLU, no bias), plus OpenLLaMA-3B-v2, StableLM-base-alpha-3B-v2, StableLM-3B-4E1T. Key numbers: (1) LM Eval Harness 1T 0-shot Avg (Table 1): DIFF-3B 60.6 vs OpenLLaMA-3B-v2 57.5 and StableLM-base-alpha-3B-v2 56.8 (at 350B Table 8: 56.2 vs 55.4 0-shot; 58.0 vs 56.4 5-shot). (2) Scaling (Fig. 3): ~62.2% params at 6.8B (matches 11B Transformer) and 59.5% at 7.8B (matches 13.1B); 63.7% training tokens at 3B (160B matches 251B). (3) 64K book NLL (Fig. 4): consistently lower cumulative average NLL than Transformer up to 64K. (4) Multi-Needle Retrieval: at 4K (Table 2, N=6, R=2) 0.85 vs 0.55; at 64K (Fig. 5, N=8, R=1) avg 0.86 vs 0.52 (+76% at 25% depth: 0.88 vs 0.12); Attention to Answer 0.27-0.40 vs 0.03-0.09 and Attention Noise 0.01-0.02 vs 0.49-0.54 (Table 3). (5) Many-shot ICL up to 64K (Fig. 6): TREC +18.0%, TREC-fine +21.6%, Banking-77 +10.4%, Clinic-150 +5.2%; much lower permutation variance (Fig. 7, App. F: e.g., TREC random 4.0 vs 19.0 gap). (6) Contextual hallucination via GPT-4o judge (Table 4): XSum 0.53 vs 0.44, CNN/DM 0.41 vs 0.32, MultiNews 0.61 vs 0.42; Qasper 0.39 vs 0.28, HotpotQA 0.46 vs 0.36, 2WikiMQA 0.36 vs 0.29. (7) Activation outliers (Table 5, Fig. 8): top-1 attention logit 38.8 vs 318.0; 4-bit logit quantization on HellaSwag outperforms 4-bit Transformer by ~25%. (8) Math & o1-style distillation (App. C, Figs. 9-10): +11.3% after 20B synthetic math tokens; +7.5% avg (50.8% vs 43.3%) across 8 math benchmarks. (9) H100 throughput (Table 7): -5% to -12% vs Transformer.

## theory
No formal theorem/lemma statements. Appendix G (pp. 20-21) derives exact parameter gradient expressions for W^O, W^V, W^Q1, W^Q2, W^K1, W^K2 (Eq. 7) vs 2d-head standard softmax attention (Eq. 9), showing that with GroupNorm scale gamma = 1 - lambda_init (giving dGN(x)/dx = Theta(1) early in training), A = A1 = A2 = A1 - lambda A2 up to constant Theta(.) factors in gradient magnitude, enabling hyperparameter reuse with AdamW. Also cites Naderi et al. (2024) (p. 3) that differential attention balances the spectral distribution of attention matrices and resolves rank collapse.

## claims_already_covered
(1) Equal remote-KV read budget multi-round vs one-shot wide top-k: Not covered; Diff Transformer uses dense attention reading all tokens in a single round. (2) Sparse multi-round >= dense multi-round at long context (top-k denoises softmax dilution): Partially/tangentially related in motivation only—Diff Transformer identifies and quantifies softmax dilution ("attention noise" on irrelevant context) as a primary bottleneck in long-context retrieval, ICL, and hallucination, and achieves sparser effective attention weights via dense subtraction of two softmax maps, but it does not use sparse top-k selection or multiple within-layer routing rounds, nor does it test sparse vs dense attention. (3) Cheap re-routing: Not covered (no routing or indexer). (4) Theory on adaptive access rounds per layer / k-hop pointer chasing: Not covered (only gradient-flow magnitude matching in Appendix G). (5) Order-agnostic hops: Not covered (single-pass attention per layer). (6) Plug-in for sparse attention / GQA head chaining in pretrained models: Not covered (trained from scratch as a replacement for standard multi-head softmax attention; no sparse plug-in or post-hoc head chaining).

## differentiators
Diff Transformer is a single-pass, dense attention architecture that modifies the attention scoring operator within each head by subtracting two full softmax maps computed directly from the layer input X. It does not perform sparse token selection, does not reduce KV reads during attention, does not iterate or re-query within a layer, and does not condition attention routing on previously retrieved value vectors V. By contrast, Read-then-Route keeps standard (or sparse-indexed) attention per round, splits a sparse KV read budget B across T adaptive sequential rounds within a layer, updates the query using already-read values (q_{t+1} = q + W_t o_t), and can plug into sparse attention / GQA architectures.

## useful_for_us
1) Framing & diagnostic for Claim (2): Diff Transformer directly motivates and quantifies softmax dilution via their "Attention to Answer vs. Attention Noise" breakdown (Table 3, p. 7), showing dense softmax puts only 0.03–0.09 attention on answer spans vs 0.49–0.54 on noise; we can adopt this diagnostic and cite Diff Transformer as a dense architectural denoiser in contrast to sparse multi-round routing. 2) Evaluation benchmarks & protocols: multi-needle retrieval (N=1..6, R=1..2 at 4K; N=8, R=1 across 8K–64K and 0–100% depths), LongBench single/multi-hop QA (Qasper, HotpotQA, 2WikiMQA), 64K cumulative NLL, many-shot ICL + permutation robustness, and Zoology AR-Hit vs Others loss breakdown (Table 6). 3) Architectural trick: headwise RMSNorm (GroupNorm) when attention outputs become sparser and statistically diverse across heads (Section 2.1, Table 6).

## papers_to_follow_up
- Zoology: Measuring and improving recall in efficient language models (arXiv:2312.04927)
- Lost in the middle: How language models use long contexts
- Longbench: A bilingual, multitask benchmark for long context understanding (arXiv:2308.14508)
- Gemini 1.5: Unlocking multimodal understanding across millions of tokens of context (arXiv:2403.05530)
- World model on million-length video and language with ringattention (arXiv:2402.08268)
- Mind the gap: a spectral analysis of rank collapse and signal propagation in attention layers
- Hotpotqa: A dataset for diverse, explainable multi-hop question answering
- Constructing a multi-hop qa dataset for comprehensive evaluation of reasoning steps

## quotes
> p. 1: "The issue arises from non-negligible attention scores assigned to irrelevant context, which ultimately drowns out the correct answer. We term these extraneous scores as attention noise."

> p. 2: "Specifically, we partition the query and key vectors into two groups and compute two separate softmax attention maps. Then the result of subtracting these two maps is regarded as attention scores."

> p. 2: "the main difference is the replacement of conventional softmax attention with differential attention while the macro layout is kept the same."

> p. 2: "We can directly reuse FlashAttention (Dao et al., 2022) as described in Appendix A, which significantly improves model efficiency."

> p. 3: "As differential attention tends to have a sparser pattern, statistical information is more diverse between heads."

> p. 10: "As the attention pattern becomes much sparser, we would also like to utilize the property to compress key-value caches."
