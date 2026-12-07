# Subquadratic Attention with a Hierarchical Tree-Structured Indexer  (`zha_tree_indexer`, arXiv 2610.42112)

**Overlap:** low — Overlap is low because ZHA addresses subquadratic single-query key indexing via hierarchical key-summary pruning, whereas Read-then-Route addresses value-conditioned multi-hop routing within a layer. ZHA performs multiple serial routing steps (L tree levels) within one attention layer, so structurally both perform multi-step within-layer indexing over a frozen KV cache. However, ZHA uses the exact same static query q at every level, builds summaries from keys alone, and never conditions any routing decision on retrieved values V (which are read only once at the leaves). Consequently, ZHA cannot perform within-layer k-hop pointer chasing where the next lookup key depends on a retrieved value, while ZHA's LSE-tangent key-summary tree is directly complementary as a fast indexing backend for Read-then-Route's hop queries q_t.

## summary
Zyphra Hierarchical Attention (ZHA) is an asymptotically subquadratic sparse attention mechanism that builds a multi-level tree of recursively compressed key summaries (approximating each chunk's log-sum-exp attention mass via the maximum of R learned first-order Taylor tangents around reference queries) and routes each incoming query top-down using adaptive top-p node selection at every level before computing exact attention over the reached leaf KV tokens. Using a frozen pretrained backbone (Qwen3.6-35B-A3B and Nemotron-3.5-Lightning-30B-A3B), only the shared reference queries (~25K-82K parameters) are trained via 1B-token KL distillation to dense attention. On Qwen3.6-35B-A3B, ZHA preserves performance on reasoning, agentic coding, and 256K retrieval while attending to ~1%-6% of keys on retrieval/math, and a worker-aware roofline model predicts subquadratic decode latency crossing dense attention at ~48K tokens and MiniMax Sparse Attention at ~0.48M tokens.

## mechanism
Zyphra Hierarchical Attention (ZHA) builds an L-level tree of recursively compressed key summaries over contiguous chunks of size C and traverses it top-down with adaptive top-p pruning before running exact sparse attention on the reached leaves.

1. Tree Construction (Key Summaries Only, Section III-A):
For a contiguous chunk K_C = [k_0, ..., k_{C-1}], the log unnormalized attention mass for query q is F_C(q) := LSE_{j in [C]}(q^T k_j / sqrt(d)) = log sum_{j in [C]} exp(q^T k_j / sqrt(d)).
Using R learned reference queries {q_hat_r}_{r=1}^R (shared across all nodes, all levels, and query heads in a KV group), ZHA approximates F_C(q) via the max of R first-order Taylor tangents t_r(q) = q^T k_hat_r / sqrt(d) + b_hat_r, where:
  k_hat_r = Attn(q_hat_r, K_C, K_C) = sum_{j in [C]} [exp(q_hat_r^T k_j / sqrt(d)) k_j] / sum_{j' in [C]} exp(q_hat_r^T k_{j'} / sqrt(d)),
  b_hat_r = F_C(q_hat_r) - q_hat_r^T k_hat_r / sqrt(d),
  s_C(q) = max_{r in [R]} t_r(q).
At level l > 1, the same attention-weighted merge is applied recursively to C child summaries (incorporating child biases and attention-weighted bias/entropy terms; with RoPE, q_hat_r is rotated to the last token of each node's span and child log-masses are re-anchored to the parent's rotated reference query via + (1/sqrt(d)) <k_hat_{r,c}, q_hat_{r,P} - q_hat_{r,c}>).
Training freezes the entire base model and trains only {q_hat_r} via per-level KL distillation to pooled dense attention mass:
  p_{l,C}(q) = sum_{j in C} a_j(q),  p_hat_{l,C}(q) = exp(s_{l,C}(q)) / sum_{C' in P_l(q)} exp(s_{l,C'}(q)),
  L_KL = sum_{l=1}^L E_q[ D_KL(p_l(q) || p_hat_l(q)) ].

2. Tree Traversal / Routing (Same Query at Every Level, Section III-C):
At inference, a single unmodified query head vector q is used at every level l = L, ..., 1:
- At level l, score all candidate chunks C in A_l(q) with s_{l,C}(q) = max_{r in [R]} (q^T k_hat_{l,C,r} / sqrt(d) + b_hat_{l,C,r}), sort in decreasing order A_l(q) = {C_1, ..., C_{n_l}}, and select the smallest prefix S_l(q) = {C_1, ..., C_{m_l(q)}} satisfying:
  m_l(q) = min { m in [n_l] : sum_{i=1}^m exp(s_{l,C_i}(q)) / sum_{i=1}^{n_l} exp(s_{l,C_i}(q)) >= p }.
- Initialize A_L(q) = U_L(q) (complete top-level chunks) and propagate downward for l = L, ..., 2:
  A_{l-1}(q) = (union_{C in S_l(q)} ch(C)) union U_{l-1}(q),
  where U_{l-1}(q) are complete chunks at level l-1 with no complete parent.
- Final attention is exact scaled dot-product attention over I(q) = {0} union (union_{C in S_1(q)} C) union C_cur(q):
  o(q) = Attn(q, K_{I(q)}, V_{I(q)}).

3. Cost Model Including Routing (Section V-A & Appendix D):
Total attention-subsystem latency models serial level traversal:
  t_ZHA(T) = t_tree(T) + sum_{l=1}^{L(T)} [lambda_l + Phi_{routing,l}(T) + Phi_{scan,l}(T)] + lambda_A + Phi_attn(T).
Each stage x uses a 3-term worker-aware roofline:
  Phi_x(T) = max( FLOPs_x(T)/P_x, bytes_x(T)/BW_x, tau_x(T) * ceil(N_{tiles,x}(T) / (N_SM * c_x)) ).
With K_l(T) candidates at level l (K_{l-1}(T) = C * S_l(T)):
- Routing: FLOPs_{routing,l}(T) ~ 2 B Q(T) H_q R d_k K_l(T); bytes_{routing,l}(T) = R s_QKV (d_k + 1) N_{qtiles,routing}(T) K_l(T) + s_QKV d_k B Q(T) H_q.
- Top-p scan (streaming radix selection over kappa_radix passes): bytes_{scan,l}(T) = s_QKV kappa_radix B Q(T) H_q K_l(T) (scalar rate P_scan).
- Final attention: FLOPs_attn(T) ~ 2 B Q(T) H_q (d_k + d_v) K_0(T); bytes_{attn,unsplit}(T) = s_QKV (d_k + d_v) [N_{qtiles,attn}(T) K_0(T) + B Q(T) H_q].
- Decode tree maintenance: t_tree^decode(T) = t_summ(1)/C + t_merge(1) * (1 - C^{-(L(T)-1)}) / (C(C-1)) (~1% or less of latency).

## kv_handling
The full raw KV cache is computed once, frozen, and retained in full (no token eviction). One hierarchical key-summary tree is built per KV head (shared across GQA query heads in that group); tree nodes store only R compressed key vectors k_hat_r and scalar biases b_hat_r (no value summaries, though compressed value summaries are mentioned as future work on p. 12). During decode, a leaf summary is built every C steps and a level-l summary every C^l steps. Token index 0 (attention sink) and the current incomplete chunk C_cur(q) are always retained. During decode, query heads in a GQA group jointly load the union of their selected leaf chunks while keeping per-head upper-level routing and final attention masks independent (for block prefill, loads are shared within each head's query tile).

## sparse_or_dense
Sparse adaptive top-p routing at every tree level over compressed key summaries, followed by exact dense-formula attention over only the union of reached leaf KV chunks (plus token 0 and the current incomplete chunk).

## value_conditioned_routing
No. Neither tree construction nor any level of tree traversal depends on retrieved values V. Node summaries are built strictly from keys K and fixed learned reference queries q_hat_r (via Attn(q_hat_r, K_C, K_C)), every tree level l = L, ..., 1 is scored and pruned using the exact same initial query vector q, and values V_{I(q)} are loaded and attended only once at the very end over the leaf selection I(q). (Section VII, p. 12 mentions adding compressed value summaries only as future work so pruned nodes can contribute coarse outputs, still not value-conditioned routing.)

## within_layer_iterations
There are L serial top-down routing/pruning levels within a single attention layer (tested up to L = 6, modeled serially as sum_{l=1}^{L(T)} [lambda_l + Phi_{routing,l}(T) + Phi_{scan,l}(T)]), followed by 1 final exact-attention pass at the leaves. Unlike Read-then-Route, all L levels evaluate the same fixed query q against key summaries without any intermediate value reads or query updates.

## experiments
Models & Training:
- Qwen3.6-35B-A3B (34.66B frozen params, 10/40 sparse-attention layers, partial RoPE, 16 Q heads / 2 KV groups -> 81,920 trainable ref-query params at R=16) and Nemotron-3.5-Lightning-30B-A3B (31.58B frozen params, 6/52 sparse-attention layers, NoPE -> 24,576 trainable params at R=16).
- Frozen backbone; only reference queries trained for 1B tokens (0.996B, 1,900 steps, seq len 32,768, batch 0.52M tokens) via per-level KL distillation from dense attention on a 100B mid-training mix.
- Baselines: Dense attention and MiniMax Sparse Attention (MSA: top-16 blocks of 128 tokens, 7.87M trainable params, KL-trained for 40B tokens on Qwen3.6).

Benchmarks & Context Lengths:
- Reasoning/coding: AIME 2026 (up to 81,920 output tokens), SWE-bench Verified (204.8K context), Terminal-Bench 2.1 (262.1K context), MMLU-Pro, GPQA Diamond.
- Retrieval: RULER-13 (64K, 128K, 256K), LongBench v2 thinking (>=128K contexts, capped at 225.3K).

Key Numbers (Qwen3.6-35B-A3B, R16, p=0.95, Fig. 5 & Fig. 13):
- Dense: AIME 93.1%, SWE-bench 67.4%, Terminal-Bench 49.9%, MMLU-Pro 84.9%, GPQA 84.8%, RULER-13 (256K) 96.0%, LongBench v2 58.0%.
- ZHA deep (C4 L6, p=0.95): AIME 91.2% (5.7% keys), SWE-bench 67.4%, Terminal-Bench 46.7%, MMLU-Pro 85.3% (47% keys), GPQA 85.0% (16% keys), RULER-13 93.3% (2.8% keys), LongBench v2 63.4% (1.1% keys).
- ZHA wide (C256 L1, p=0.95): AIME 90.8% (9% keys), SWE-bench 68.4%, Terminal-Bench 53.3%, MMLU-Pro 85.2% (60% keys), GPQA 85.0% (21% keys), RULER-13 96.2% (42% keys), LongBench v2 62.4% (21% keys).
- MSA (top-16 blocks of 128): AIME 89.6%, SWE-bench 65.6%, Terminal-Bench 45.4%, MMLU-Pro 85.4%, GPQA 83.3%, RULER-13 77.1% (0.76% keys), LongBench v2 50.7% (1% keys).
- Lightweight R1 C8 L2 (p=0.75, Fig. 15): AIME 89.4%, SWE-bench 66.0%, Terminal-Bench 44.0%, MMLU-Pro 81.8%, GPQA 81.4%, RULER-13 94.5%, LongBench v2 60.5%.
- Geometry sweep: 28 geometries across R in {1,2,4,16}, C in {4..256}, L in {1..6}; Nemotron (NoPE) drops on RULER-13 (70.3% deep, 85.4% wide at p=0.95 vs 95.6% dense).
- Roofline latency (H100 BF16 decode, B=1, R1 C8 p=0.75, Fig. 8): no actual ZHA GPU kernel timings; model predicts ZHA beats dense at ~48K tokens (L1) and MSA at ~0.48M tokens (L2), reaching 373-417x over dense and 52-58x over MSA at 10^9 tokens (L5).

## theory
No formal theorems or proofs. The paper uses:
1. Convexity & piecewise-affine tangent approximation (p. 4): F_C(q) = LSE_{j in [C]}(q^T k_j / sqrt(d)) is convex in q and approximated by max_{r in [R]} t_r(q) from first-order Taylor tangents at reference queries (footnote 2 notes RoPE re-anchoring gives an affine lower bound).
2. Empirical 4-parameter RULER accuracy model (Eq. 2, p. 7): A_hat = A_dense(N) * prod_{l=1}^L exp(-a(1-p)^b d_l^h) with d_l(R,C) = log(1 + C^l / R^r).
3. Empirical power-law per-level selection model (Eqs. 6-8, pp. 9-10): S_hat_l(T) = c_l T^{alpha_hat_l} with alpha_hat_l = prod_{k=l}^L beta_k and beta_l = beta + 2*epsilon*(1 - 2^{-(L-l)}).
4. Worker-aware 3-term roofline latency model (Eqs. 3-5, pp. 8-9; Appendix D, pp. 26-33).
5. Informal asymptotic top-p trade-off argument (p. 13): fixed p < 1 gives p^L -> 0 as L -> inf (state collapses to constant), whereas rescaling to p^{1/L} -> 1 selects all upper nodes (collapsing back to quadratic).

## claims_already_covered
(1) NOT COVERED: ZHA has only one value-reading attention pass at the leaf level; it does not split a KV read budget across multiple value-reading rounds or compare against wide one-shot top-k at equal KV budget.
(2) PARTLY TOUCHED IN INTUITION ONLY (single-round top-p, not multi-round): On pp. 2 and 13, ZHA argues that top-p pruning "denoises" the past context against softmax dispersion/dilution (Eq. 1 and p. 13), and shows ZHA slightly exceeds dense attention on LongBench v2 (63.4% vs 58.0%) and Terminal-Bench 2.1 (53.3% vs 49.9% for wide). However, there is no multi-round mechanism and no 2x2 {dense, sparse} x {1, 2 rounds} experiment.
(3) RELEVANT TO DESIGN, NOT MULTI-HOP RE-ROUTING: ZHA directly develops cheap hierarchical key-summary indexers (recursively merged LSE-tangent summaries with R reference queries, down to R=1) and a full roofline cost model including routing, scan, and tree maintenance—relevant as an indexing backend for cheap re-routing—but does not evaluate re-routing across T value-updated queries or candidate-pool re-ranking.
(4) NOT COVERED: No theory of adaptive access rounds per layer or k-hop pointer chasing.
(5) NOT COVERED: No order-agnostic multi-hop reading from current position.
(6) ANALOGOUS PLUG-IN FRAMING ONLY: ZHA is a lightweight frozen-backbone plug-in (adding only ~25K-82K reference-query params trained with 1B-token KL distillation on Qwen3.6-35B-A3B and Nemotron-3.5-Lightning-30B-A3B), but it does not chain parallel GQA heads (all heads in a GQA group route independently and union leaf loads) and does not target DSA/NSA/MoBA/QSA.

## differentiators
1. Value-free static-query routing vs. value-conditioned re-routing: ZHA uses the exact same unmodified query q at every tree level and never reads V until leaf attention; Read-then-Route reads V in round t and updates q_{t+1} = q + W_t o_t so subsequent routing depends on retrieved values.
2. Problem solved: ZHA accelerates single-query similarity search to subquadratic complexity (assuming target keys can be found via coarse key summaries from q alone); Read-then-Route increases within-layer expressivity for multi-hop/pointer-chasing lookups where round-(t+1) keys are unknown until round-t values are read.
3. Dynamic top-p vs. fixed budget B/T: ZHA uses adaptive top-p selection per tree level (variable KV reads per query/task), whereas Read-then-Route allocates a fixed budget B across T rounds.
4. GQA handling: ZHA keeps GQA query heads parallel with independent tree traversals and shares only the KV tree and unioned leaf KV loads; Read-then-Route can chain GQA heads sequentially via zero-init updates.

## useful_for_us
1. Block/tree LSE-tangent key summaries for our Claim (3) ("cheap re-routing"): Computing k_hat_r = Attn(q_hat_r, K_C, K_C) and b_hat_r = F_C(q_hat_r) - q_hat_r^T k_hat_r / sqrt(d) (even with R=1, which gets 94.5% RULER-13 and 89.4% AIME 2026 in R1 C8 L2 at p=0.75) gives an inexpensive precomputed key summary that any round-t query q_t = q + W_{t-1} o_{t-1} can score without scanning raw tokens T times.
2. Worker-aware roofline cost model (Eqs. 3-5, Appendix D): Models FLOPs, HBM bytes, kernel launch overheads, radix scan passes, and finite-SM worker-wave underutilization when frontiers shrink, plus GQA leaf-load unioning—a strong template for analyzing Read-then-Route's routing vs. attention overhead.
3. Evaluation suite & strong baselines: Qwen3.6-35B-A3B, RULER-13 at 64K-256K (e.g., variable_tracking, niah_multikey_2/3, QA 1/2), LongBench v2 (thinking >=128K), AIME 2026, SWE-bench Verified, Terminal-Bench 2.1, and 1B-token frozen-backbone KL distillation.
4. Softmax dispersion / denoising motivation (p. 13) and RoPE vs. NoPE sensitivity (RoPE models show cleaner power-law sparsity and far less retrieval degradation than NoPE Nemotron-3.5; RoPE requires re-anchoring child tangents across levels).

## papers_to_follow_up
- Hierarchical sparse attention done right: Toward infinite context modeling (arXiv:2607.02980)
- DashAttention: Differentiable and adaptive sparse hierarchical attention (arXiv:2605.18753)
- MiniMax sparse attention (arXiv:2606.13392)
- A training-free sub-quadratic cost transformer model serving framework with hierarchically pruned attention (arXiv:2406.09827)
- Twilight: Adaptive attention sparsity with hierarchical top-p pruning (arXiv:2502.02770)
- Block sparse attention with log-linear complexity (arXiv:2609.31093)
- LongCat sparse attention: Taming the lightning via streaming-aware hierarchical cross-layer indexing (arXiv:2608.01662)
- IndexCache: Accelerating sparse attention via cross-layer index reuse (arXiv:2603.12201)
- DeepSeek-V3.2: Pushing the frontier of open large language models (arXiv:2512.02556)
- Native sparse attention: Hardware-aligned and natively trainable sparse attention (ACL 2025)

## quotes
> "During routing, we start at the top of the tree and compute dot-product similarity scores between our query and the key nodes of that level. We select the set of nodes to expand using top-p, and then recursively descend the tree until we reach the leaf nodes corresponding to raw KV cache entries. The union of all the leaves we reach defines the sparse KV cache subset that we dispatch to the main attention." (p. 5)

> "Each q denotes one query head’s query; selection and child expansion remain independent across query heads, including those sharing a KV tree. Let Aℓ(q) = {C1, . . . , Cnℓ} denote the complete candidate chunks considered at level ℓ, indexed in decreasing order of score sℓ,C(q)." (p. 6)

> "The first-order Taylor approximation of FC at some reference query ˆqr gives the tangent tr(q) = q⊤ˆkr/√d + ˆbr, where the compressed key and bias are ˆkr = Attn(ˆqr, KC, KC) ... Provided a set of tangents representing a given chunk, its LSE for a future query q is approximated by maxr∈[R] tr(q)." (p. 4)

> "tZHA(T) = ttree(T) + λA + Φattn(T) + ∑_{ℓ=1}^{L(T)} [λℓ + Φrouting,ℓ(T) + Φscan,ℓ(T)]" and "The three kinds of execution stages are reference scoring Φrouting,ℓ, node selection Φscan,ℓ, and retained-token exact attention Φattn." (pp. 8-9)

> "We could also augment the tree with compressed value summaries, allowing nodes pruned during routing to contribute coarse attention outputs. This would preserve approximate visibility over the full KV cache span, combining token-level attention over selected regions with summary-level contributions from pruned subtrees." (p. 12)

> "Therefore, an argument may be made that sparsity is not only necessary for computational efficiency, but also to continue to scale language modeling to ultra-long contexts. It may be the case that sparsity’s pruning effectively “denoises” the past context, sidestepping the dispersiveness of dense attention and uncovering the truly relevant history to be retrieved." (p. 13)
