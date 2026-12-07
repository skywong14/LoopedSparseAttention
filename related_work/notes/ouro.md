# Scaling Latent Reasoning via Looped Language Models  (`ouro`, arXiv 2510.25741)

**Overlap:** low — Both Ouro and Read-then-Route aim to perform multi-step iterative reasoning in latent space during the forward pass without emitting intermediate CoT tokens, and Ouro provides empirical/theoretical evidence that iterative computation disproportionately improves multi-hop reasoning and knowledge manipulation (e.g., 3-hop QA, Mano, graph reachability). However, the mechanisms are completely different: Ouro loops an entire 24/48-layer weight-tied Transformer stack using dense MHA with per-step recomputed K/V caches (4x prefill cache) to trade parameters for depth and adaptive halting, whereas Read-then-Route operates inside a single sparse-attention layer with a frozen KV cache, splitting a remote KV read budget B into T rounds where value-conditioned query updates (q_{t+1} = q + W_t o_t) select which sparse tokens to read next.

## summary
Ouro (arXiv:2510.25741v6) introduces pre-trained Looped Language Models (LoopLM) at 1.4B (24 layers) and 2.6B (48 layers, upcycled in Stage 1b) trained on 7.7T tokens (up to 64K context in Stage 3 LongCT, plus 8.3M-example Reasoning SFT) that apply a weight-tied Transformer block stack for T=4 recurrent steps with an entropy-regularized adaptive early-exit gate (Stage I uniform-prior KL/entropy regularization; Stage II frozen-LM loss-improvement BCE gate training). Empirically, Ouro-1.4B and 2.6B (base and Thinking) match or exceed 4B and 8B dense models (Qwen3, Gemma3, Llama3) on reasoning-heavy benchmarks such as MMLU-Pro, BBH, GSM8K, MATH500, AIME24/25, OlympiadBench, BeyondAIME, and SuperGPQA, while synthetic Physics-of-LMs experiments (Capo, Mano, 3-hop QA) show looping does not increase parametric storage (~2 bits/param) but substantially improves multi-step knowledge manipulation and sample efficiency, alongside improved safety on HEx-PHI and causally coupled step-by-step latent revisions. Theoretical analysis (Theorem 1/2) proves a 1-layer unmasked full-attention looped transformer with Boolean thresholding solves graph reachability on parametric+context graphs in O(1 + log D) loops via repeated squaring.

## mechanism
LoopLM reuses an entire depth-L causal Transformer stack M_L(.) = T_{theta_L} o ... o T_{theta_1}(.) (MHA with RoPE, SwiGLU FFN, and sandwich RMSNorm before both attention and FFN) for t in {1, ..., T_max} recurrent iterations:
  F^(t)(.) = lmhead o (M_L)^t o emb(.)   (Eq. 1, p. 5)
where each iteration takes the previous iteration's top-layer hidden state h^(t-1) as input to layer 1 of M_L. An exit gate at each step t outputs instantaneous halting probability lambda_t(x) = sigma(Linear_phi(h^(t))) in (0, 1), survival S_t(x) = prod_{j=1}^t (1 - lambda_j(x)) with S_0(x)=1, and exit distribution:
  p_phi(t | x) = lambda_t(x) * S_{t-1}(x) for t < T_max, and S_{T_max-1}(x) for t = T_max   (Eq. 3, p. 5-6).
At inference, Q-exit halts at t_exit(x) = min{m : sum_{t=1}^m p_phi(t | x) >= q}.
Training uses two stages for the gate:
- Stage I (joint pre-training, Eq. 4, p. 6):
  L = E_{x_{1:M}}[ sum_{i=1}^{M-1} ( sum_{t=1}^{T_max} p_phi(t | x_{1:i}) * l_i^(t)(x) - beta * H(p_phi(. | x_{1:i})) ) ]
(equivalent up to constant to beta-VI with uniform prior pi_t = 1/T_max).
- Stage II (LM frozen, Eqs. 5-6, p. 7): computes loss improvement I_i^(t) = max(0, L_{i,stop}^(t-1) - L_{i,stop}^(t)), target continuation w_i^(t) = sigma(k * (I_i^(t) - gamma)) with k=50.0, gamma=0.005, and minimizes BCE(1 - lambda_i^(t), w_i^(t)).
Ouro-1.4B uses 24 layers (T=4, reduced from 8 in Stage 1a for stability); Ouro-2.6B upcycles 24->48 layers via layer duplication in Stage 1b (T=4).

## kv_handling
During pre-training and prefilling, each recurrent step computes and maintains its own KV cache (4x memory overhead for T=4); the authors explicitly report that reusing KV caches across recurrent steps during prefilling causes >10 points degradation on GSM8K (Sec 5.4.2, p. 18). During autoregressive decoding only, they evaluate retaining a single KV cache across steps (4.00x memory reduction): First-step-only reuse collapses (18.73 vs 78.92 on GSM8K; 8.43 vs 82.40 on MATH-500), whereas Last-step-only reuse (78.85 GSM8K, 80.40 MATH-500) and Averaged reuse (78.73 GSM8K, 78.52 MATH-500) preserve quality. Thus, KV caches are NOT frozen from layer input across loops.

## sparse_or_dense
Dense causal Multi-Head Attention (MHA with RoPE) in all pre-trained models (Table 2, p. 9). No sparse attention, top-k selection, block summaries, or token routing indexers are used. (Theorem 2 in Appendix B.5 uses unmasked full dense attention.)

## value_conditioned_routing
no (dense attention only; no sparse token routing). Across outer whole-model loops t -> t+1, dense attention at step t+1 uses queries (and keys/values) derived from hidden states h^(t) that depend on values attended in step t, so dense attention weights adapt across loops—but there is no sparse selection or routing of which subset of tokens to read.

## within_layer_iterations
no — Ouro loops the entire stack of N Transformer layers (24 or 48 layers) across T_max recurrent steps, not within a single attention layer. (Only the simplified Theorem 2 construction in Appendix B.5 uses a 1-layer looped transformer, which is trivially both.)

## experiments
Models & Training: Ouro-1.4B (24 layers, d_model=2048, MHA, SwiGLU, RoPE, vocab 49,152, T=4 loops) and Ouro-2.6B (48 layers upcycled via layer duplication in Stage 1b, d_model=2048, T=4 loops), pre-trained on 7.7T tokens (Stage 1a/1b: 6T web/math/code @ 4K; Stage 2 CT Annealing: 1.4T @ 16K; Stage 3 LongCT ProLong: 20B @ 64K; Stage 4 Mid-training: 300B @ 32K) + Reasoning SFT on 8.3M examples @ 32K (Ouro-Thinking). Exploratory RLVR (DAPO/GRPO) did not beat SFT. Also 53M-1.36B scaling-law runs (20B FineWeb-Edu tokens), 776M prior-ablation runs, 1M-40M Capo runs, and synthetic Mano/3-hop QA runs.
Baselines: Qwen2.5 (1.5B/3B/7B), Qwen3 (1.7B/4B/8B), Gemma3 (1B/4B/12B), Llama3.1/3.2 (1.2B/3B/8B), DeepSeek-Distill-Qwen (1.5B/7B).
Context lengths evaluated: Standard short/medium benchmarks and 32K/8192-token reasoning generation; NO long-context retrieval/NIAH/LongBench benchmarks are reported.
Key numbers:
- Base models (Tables 7-8, pp. 13-14): Ouro-1.4B R4 scores MMLU 67.35, MMLU-Pro 48.62, BBH 71.02, GSM8K 78.92, MATH500 82.40, HumanEval 74.40, MBPP 73.00 (matching/exceeding Qwen3-4B on BBH 71.02 vs 70.95, GSM8K 78.92 vs 72.86, MATH500 82.40 vs 59.60). Ouro-2.6B R4 scores MMLU 74.60, MMLU-Pro 55.73, BBH 80.46, GSM8K 81.58, MATH500 90.85, MBPP 80.40 (exceeding Qwen3-8B on MMLU-Pro 55.73 vs 53.72, BBH 80.46 vs 77.65, MATH500 90.85 vs 62.30).
- Reasoning / Ouro-Thinking R4 (Table 9, p. 14): Ouro-1.4B-Thinking R4 reaches AIME24 65.0/83.3 (pass@1/pass@10), AIME25 46.3/73.3, OlympiadBench 71.6, BeyondAIME 34.0, HLE 5.21, SuperGPQA 47.4, GPQA 45.5. Ouro-2.6B-Thinking R4 reaches AIME24 64.7/90.0, AIME25 50.3/76.7, OlympiadBench 76.4, BeyondAIME 39.0, HLE 5.58, SuperGPQA 53.7, GPQA 52.7.
- Depth & extrapolation (Tables 10-13, pp. 15-16): Performance peaks near trained depth (T=3-5) and degrades at T=6-8 (e.g., Ouro-1.4B MMLU: 41.21 -> 60.43 -> 66.71 -> 67.45 for T=1..4, dropping to 64.49 at T=8).
- Adaptive early exit (Fig 5, p. 17): Stage II trained Ponder gate achieves ~66% on MMLU at avg exit round 2.5 vs ~64% for Stage I gate and lower for hidden-state diff / static exit.
- KV cache sharing in decoding (Table 14, p. 18): Full 4x cache gets GSM8K 78.92 / MATH500 82.40; Last-step only gets 78.85 / 80.40 (4.00x memory reduction); Averaged gets 78.73 / 78.52; First-step only collapses to 18.73 / 8.43.
- Physics of LMs (Sec 6, pp. 19-21): Capo shows ~2 bits/param for both 1-loop and 4-loop models; Mano (L=24) shows Loop(3x4) 92.2% vs Base(12x1) 34.8%; 3-hop synthetic QA shows Loop4 learns faster and with fewer unique training pairs than Loop1 and iso-FLOP 24x1.
- Safety & faithfulness (Sec 7, pp. 22-25): HEx-PHI harmfulness drops monotonically with loops even at T=5-8; Quora Question Pairs probing shows step-to-step decision revision (A[2,4]=361/1000) rather than Qwen3-4B-Thinking's 0.99 ROC AUC pre-committed rationalization.

## theory
Theorem 1 (Informal, p. 22) / Theorem 2 (Formal, Appendix B.5, p. 40):
"Theorem 2 (LoopLM solves reachability in logarithmically many loops). For each n >= 1 and fixed hidden graph G on n vertices, there is a one-layer, single-head looped transformer of hidden dimension 2n, with the full attention and threshold operator defined above, whose parameters are independent of G_ctx and (s, t). For every context graph, it solves all reachability queries after L = 1 + ceil(log_2 max{1, D}) loops, and remains correct after any additional loops. In particular, 1 + ceil(log_2 max{1, n - 1}) loops suffice without knowing D."
Here Attn_{Q,K,V}(H) = V H softmax_col(H^T K^T Q H) is unmasked full attention, LN_tau(X)_{k,j} = 1{X_{k,j} > 1/(2n)} is an elementwise Boolean threshold, H_0 = [I_n; I_n OR A_ctx], and the update implements R_{i+1} = R_i OR R_i^2 OR A (Eq. 7, p. 41) via Boolean repeated squaring plus ReLU-MLP insertion of G's adjacency matrix A. Authors explicitly note causal masking and standard normalization are outside the theorem, and each loop performs O(n^3) dense arithmetic work. (Appendix D/E also fits empirical Total Loss and Step-wise Loss power-law scaling laws, R^2 = 0.9596, which are empirical fits rather than theorems.)

## claims_already_covered
None of claims (1)-(6) are directly covered by Ouro:
- (1) Equal remote-KV budget multi-round re-routing vs wide one-shot top-k / pre-select once: NOT covered (dense attention only, no KV read budget or sparse top-k).
- (2) Sparse multi-round >= dense multi-round at long context: NOT covered (dense attention only; no long-context evaluations reported despite 64K LongCT training).
- (3) Cheap re-routing (candidate pool / block summaries) avoiding T x indexer scan: NOT covered (no indexer or sparse routing).
- (4) Theory of adaptive access rounds per layer alongside depth and cache size (k-hop pointer chasing): NOT covered for our model. Ouro proves Theorem 1/2 (pp. 22, 40-41) for a 1-layer looped transformer with *unmasked full dense attention*, ReLU MLP, and Boolean threshold solving graph reachability in O(1 + log D) loops (width 2n, O(n^3) work per loop), explicitly noting causal attention is outside the theorem and not modeling KV cache size or sparse access budgets.
- (5) Order-agnostic backward hops from current position (unlike A^k propagation): NOT covered; Ouro's theoretical construction relies specifically on parallel all-pairs A^k-style Boolean repeated squaring (R_{i+1} = R_i OR R_i^2 OR A) requiring non-causal full attention over all vertices simultaneously (p. 41).
- (6) Plug-in for DSA/NSA/MoBA/QSA and chaining parallel GQA heads (zero-init) in a pretrained model: NOT covered (Ouro pre-trains a weight-tied looped MHA model from scratch on 7.7T tokens, with optional layer-duplication upcycling from 24 to 48 layers in Stage 1b).

## differentiators
1. Granularity & weight sharing: Ouro loops an entire 24- or 48-layer weight-tied Transformer stack across T=4 outer steps, whereas Read-then-Route iterates within a single attention layer without requiring block-level weight tying.
2. Dense recomputed KV vs sparse frozen KV: Ouro uses dense MHA and recomputes K and V on every loop (incurring 4x KV cache overhead in prefill, where KV reuse drops GSM8K by >10 points), whereas Read-then-Route computes the layer KV cache once, keeps it frozen, and splits a sparse read budget B into T rounds of top-(B/T) selection.
3. Value-conditioned sparse routing: In Read-then-Route, q_{t+1} = q + W_t o_t steers which remote tokens are fetched next from a frozen cache; Ouro has no token routing/selection mechanism.
4. Causal backward pointer chasing vs parallel repeated squaring: Read-then-Route executes causal backward hops initiated from the current token position; Ouro's multi-hop reachability theory explicitly requires unmasked full attention to compose paths in parallel via Boolean repeated squaring.
5. Pre-training from scratch vs zero-init plug-in: Ouro requires 7.7T-token pre-training with specific stability interventions (reducing loops 8->4, sandwich RMSNorm, 8M batch size, conservative LR, entropy-regularized gates), whereas Read-then-Route targets a zero-init W_t plug-in compatible with pretrained sparse/GQA models.

## useful_for_us
- Synthetic multi-hop / knowledge-manipulation evaluation suite: 3-hop synthetic QA in natural language (Yao et al. [70], Sec 6.2 & App B.3: 500 entities, 20 relations, 5-layer hierarchy) and Mano modular arithmetic trees (Allen-Zhu [69], App B.2) are directly reusable benchmarks for testing whether multi-round routing improves multi-hop composition over one-shot sparse attention. (Note: in Ouro these test parametric knowledge, whereas we can put the graph/facts in long context.)
- MMLU per-category breakdown (App B.4, Table 15) comparing procedural/reasoning subjects (+127% to +156% from Loop 1 to Loop 4) vs factual retrieval subjects (+8% to +21%) is a clean diagnostic template.
- Step-by-step probing & label-agreement heatmap (Sec 7.2, Fig 9) provides a clean way to verify that Round 2+ genuinely changes intermediate predictions based on newly fetched values rather than merely refining the same answer.
- KV cache sharing ablation (Sec 5.4.2, Table 14): useful contrast showing whole-block looping breaks if K/V are frozen/reused from step 1 in prefill (>10pt GSM8K drop) or decode (18.73 vs 78.92), whereas Read-then-Route avoids KV expansion altogether by freezing the single-pass KV cache and only iterating the query.
- Benchmarks/numbers for small models: MMLU, MMLU-Pro, BBH, GSM8K, MATH500, AIME24/25, OlympiadBench, BeyondAIME, GPQA, SuperGPQA.

## papers_to_follow_up
- Reasoning with latent thoughts: On the power of looped transformers (arXiv:2502.17416)
- Scaling up test-time compute with latent reasoning: A recurrent depth approach (arXiv:2502.05171)
- Mixture-of-recursions: Learning dynamic recursive depths for adaptive token-level computation (arXiv:2507.10524)
- Relaxed recursive transformers: Effective parameter sharing with layer-wise lora (arXiv:2410.20672)
- Inner thinking transformer: Leveraging dynamic depth scaling to foster adaptive internal thinking (arXiv:2502.13842)
- Pretraining language models to ponder in continuous space (arXiv:2505.20674)
- Language models can learn implicit multi-hop reasoning, but only if they have lots of training data (arXiv:2505.17923)
- Reasoning by superposition: A theoretical perspective on chain of continuous thought (arXiv:2505.12514)
- A little depth goes a long way: The expressive power of log-depth transformers (arXiv:2503.03961)
- Understanding transformer reasoning capabilities via graph algorithms (NeurIPS 2024, Sanford et al.)
- Transformers, parallel computation, and logarithmic depth (arXiv:2402.09268)

## quotes
> "This is accomplished by recursively applying shared parameters, where a group of weight-tied layers are iteratively reused during the forward pass." (page 2)

> "The core architecture consists of a stack of Transformer blocks applied recurrently. Each block uses Multi-Head Attention (MHA) with Rotary Position Embeddings (RoPE) [35]." (page 9)

> "During the prefilling phase (processing the input prompt), we find that all four recurrent steps require their own KV caches, as each step transforms the representations in ways that cannot be approximated by earlier steps. Attempting to reuse KV caches during prefilling leads to performance degradation (>10 points on GSM8K)." (page 18)

> "Based on the results in both Mano and multi-hop QAs, we can conclude that LoopLMs have a better inductive bias towards more flexible manipulation of learned knowledge, instead of increasing the knowledge capacity." (page 21)

> "The construction implements Boolean repeated squaring: attention composes the paths currently represented in the state, while the MLP inserts the edges of the hidden graph." (page 40)

> "Full attention is needed to let every source token read every potentially reachable vertex; the proof does not establish the same result for a causal mask." (page 41)
