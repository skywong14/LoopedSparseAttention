# Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach  (`huginn`, arXiv 2502.05171)

**Overlap:** low — Huginn shares only the broad high-level motif of spending multiple iterative compute steps per token during a forward pass (and briefly explores circular-buffer KV cache sharing across recurrent iterations in Sec. 6.2, plus speculates in Sec. 9 about iterative MoE routing or repeating linear-attention comparisons). However, Huginn loops an entire 4-layer dense causal attention + MLP block from scratch with fresh K/V projections at every step, whereas Read-then-Route operates inside a single sparse-attention layer with a frozen KV cache and performs value-conditioned top-(B/T) token routing.

## summary
Geiping et al. introduce Huginn-0125, a 3.5B-parameter depth-recurrent language model pretrained from scratch on ~800B tokens (4096-token context) that scales test-time compute in continuous latent space by looping a weight-shared 4-layer transformer core block R between a 2-layer prelude P and 2-layer coda C. Using sandwich RMSNorm, input injection e = P(x) concatenated with the recurrent state s_{i-1}, random state initialization s_0, randomized log-normal Poisson unrolling (mean r_bar=32), and truncated backpropagation through the last k=8 iterations, the model improves monotonically with more test-time iterations on reasoning benchmarks (e.g., GSM8K CoT, HumanEval, ARC-C) and naturally supports zero-shot per-token early exit, circular-buffer KV-cache sharing across iterations, continuous CoT warm-starting, and self-speculative decoding.

## mechanism
A depth-recurrent decoder-only transformer structured as (l_P, l_R, l_C) layers into Prelude P, weight-shared recurrent Core R, and Coda C (Huginn-0125 uses (2, 4, 2), h=5280, 55 heads of size 96, MLP dim 17920, 3.5B params total). For input tokens x in V^n: e = P(x) (using scaled embeddings gamma * E(x) with gamma = sqrt(h) at scale, then l_P layers); s_0 ~ N(0, sigma^2 I_{n*h}) (truncated normal with variance 2/5 at scale); s_i = R(e, s_{i-1}) for i = 1, ..., r; p = C(s_r) (l_C layers, RMSNorm n_c, tied unembedding E^T). Inside R, an adapter A: R^{2h} -> R^h maps concat(s_{i-1}, e) to R^h, followed by l_R transformer layers and final RMSNorm n_c. Each layer uses sandwich RMSNorm: x_hat_l = n_2(x_{l-1} + Attn(n_1(x_{l-1}))) and x_l = n_4(x_hat_l + MLP(n_3(x_hat_l))), with causal self-attention (RoPE base 50000, learnable biases only on Q and K) and gated SiLU MLP. Training samples r per micro-batch from a shifted log-normal Poisson distribution (tau ~ N(log(r_bar) - 0.5*sigma^2, sigma), r ~ Poisson(e^tau) + 1, with r_bar=32, sigma=0.5) and backpropagates through only the last k=8 recurrent iterations (truncated BPTT).

## kv_handling
Standard dense causal KV cache per layer per recurrent step during normal inference (K, V are freshly projected from the current hidden state in each of the l_R=4 core layers at every iteration). In Section 6.1 (Remark 6.1, p. 10), when prior tokens exit early, later tokens attend to the deepest available KV entry from those tokens because all recurrent steps share the same K, V projection weights. In Section 6.2 (p. 10), zero-shot KV-cache sharing assigns a fixed cache budget k (denoted s in Table 6, tested at 4, 8, 16) per token for the recurrence and reads/writes entry (i mod k) at iteration i, overwriting step 1's KV entry at step k+1; the KV cache is never computed once and kept frozen across rounds.

## sparse_or_dense
Dense causal self-attention everywhere (implemented with FlashAttention-2, p. 24). No sparse attention, top-k KV selection, or token routing is used.

## value_conditioned_routing
no — Huginn uses dense causal self-attention over all prior tokens, so there is no routing/selection of which KV tokens to read. Across recurrent iterations of the 4-layer core block, hidden states s_i incorporate attention outputs (and MLPs) and thus change subsequent dense queries/keys/values at the block level, rather than routing sparse reads over a frozen KV cache.

## within_layer_iterations
No within-single-attention-layer iterations: recurrence loops an entire multi-layer block R (l_R = 4 full transformer layers with causal self-attention, gated SiLU MLP, sandwich RMSNorm, and input-injection adapter A(s_{i-1}, e)) for r iterations.

## experiments
Main model Huginn-0125 ((2,4,2), 3.5B params, h=5280) trained for 795B (~800B) tokens at seq len 4096 on 4096 AMD MI250X GPUs; fixed-depth baseline ((2,4,2), r=1) trained in the same setup for 180B tokens; small ablations (1,4,1), h=1024 up to 10B tokens. Key results at r=32: lm-eval 0-shot (Table 1): ARC-E 69.91, ARC-C 38.23, HellaSwag 65.21, MMLU 31.38, OBQA 38.80 (49.2 open-book in Table 5), PiQA 76.22, SciQ 93.50, WinoGrande 59.43 (scaling sharply from r=4, e.g. ARC-C 27.99->38.23, HellaSwag 43.46->65.21). Math (Table 2): GSM8K CoT 34.80/42.08 (flex/strict w/ sys prompt; 47.23/38.59 with EMA at r=64), Minerva MATH 12.58 (w/o sys prompt). Code (Table 3): MBPP 24.80, HumanEval 23.17. At 180B tokens vs fixed-depth baseline (Table 4): GSM8K CoT 9.02/10.24 vs 1.82/2.20; ARC-C 29.18 vs 26.96. Few-shot ARC-C (Fig. 9): 0-shot saturates at 8-12 steps, 1-shot at ~20, 25-50-shot at ~32. MT-Bench 1-turn (Table 6): baseline 32-iter 5.662 vs zero-shot KV sharing s=4 (5.856), s=8 (5.631), s=16 (5.687), and KL early exit (5.562). Also evaluates multi-operand addition (Fig. 14) and latent state PCA trajectories (Sec. 7, App. B). No long-context (>4096) or sparse-attention baselines are tested.

## theory
none

## claims_already_covered
None of claims (1)-(6) are covered: (1) equal-budget multi-round sparse KV re-routing vs one-shot wide top-k is not studied (dense attention only, each iteration recomputes full-block attention+MLP); (2) sparse vs dense multi-round at long context / softmax denoising is not studied (dense only, seq len 4096); (3) cheap re-routing / candidate pools / block summaries are absent; (4) no formal theory or k-hop pointer-chasing analysis ('rounds of adaptive access per layer' is absent); (5) order-agnostic frozen-KV backward hops from the query are absent (Huginn propagates multi-token states via repeated full-block attention+MLP where prior tokens' updated KV states are attended to); (6) plug-in for DSA/NSA/MoBA/QSA and GQA head chaining in pretrained models like Qwen3.5 are absent (Huginn trains a bespoke (2,4,2) MHA model from scratch).

## differentiators
(1) Granularity & frozen KV: Read-then-Route runs multiple sparse-read rounds inside a single attention layer with the layer's KV cache computed once and kept frozen; Huginn loops a full 4-layer transformer block (attention + MLP + norms + adapter) and recomputes Q, K, V at every iteration. (2) Sparsity & routing: Read-then-Route selects top-(B/T) KV tokens per round conditioned on values read in prior rounds (q_{t+1} = q + W_t o_t); Huginn uses dense causal FlashAttention-2 with no token selection/routing. (3) Pretraining vs plug-in: Read-then-Route requires no weight-sharing or full-block looping and works as a zero-init plug-in / GQA head-chaining conversion for pretrained sparse-attention models; Huginn pretrains a bespoke weight-shared sandwich-norm architecture from scratch using randomized Poisson unrolling and truncated BPTT. (4) Target regime: Read-then-Route targets long-context KV-read efficiency and softmax denoising; Huginn targets short-context (4096) test-time latent compute scaling on reasoning/math/code.

## useful_for_us
Useful primarily as a contrasting baseline in Related Work for "latent depth recurrence / looped transformers" vs within-layer sparse KV routing. Two empirical/design points worth noting: (1) Sec. 6.2 demonstrates that shared K,V projections allow overwriting KV entries across iterations (i mod k) without retraining, which contrasts cleanly with our frozen single-pass KV cache; (2) Fig. 9 (pp. 8-9) shows that richer context (more few-shot examples in ARC-C) shifts saturation to larger iteration counts (8-12 at 0-shot vs 32 at 25-50-shot), supporting the intuition that more context demands more iterative read/compute steps; (3) Sec. 9 (p. 14) explicitly conjectures combining recurrence with MoE routing or repeating linear-attention comparisons.

## papers_to_follow_up
- Relaxed Recursive Transformers: Effective Parameter Sharing with Layer-wise LoRA (Bae et al., 2024)
- Reducing Transformer Key-Value Cache Size with Cross-Layer Attention (Brandon et al., 2024, arXiv:2405.12981)
- MoEUT: Mixture-of-Experts Universal Transformers (Csordás et al., 2024)
- Universal Transformers (Dehghani et al., 2019, arXiv:1807.03819)
- Looped Transformers for Length Generalization (Fan et al., 2025)
- Can Looped Transformers Learn to Implement Multi-step Gradient Descent for In-context Learning? (Gatmiry et al., 2024)
- Looped Transformers as Programmable Computers (Giannou et al., 2023)
- Training Large Language Models to Reason in a Continuous Latent Space (Hao et al., 2024, arXiv:2412.06769)
- The Depth-to-Width Interplay in Self-Attention (Levine et al., 2021, arXiv:2006.12467)
- Deliberation in Latent Space via Differentiable Cache Augmentation (Liu et al., 2024a, arXiv:2412.17747)
- Saturated Transformers are Constant-Depth Threshold Circuits (Merrill et al., 2022)
- Sparse Universal Transformer (Tan et al., 2023, arXiv:2310.07096)
- Looped Transformers are Better at Learning Learning Algorithms (Yang et al., 2024a)

## quotes
> "However these blocks are structured into three functional groups, the prelude P, which embeds the input data into a latent space using multiple transformer layers, then the core recurrent block R, which is the central unit of recurrent computation modifying states s ∈ Rn×h, and finally the coda C, which un-embeds from latent space using several layers and also contains the prediction head of the model." (p. 2)

> "e = P(x) / s0 ∼ N(0, σ2In·h) / si = R(e, si−1) for i ∈ {1, . . . , r} / p = C(sr)" (p. 3)

> "Each block contains multiple layers, and each layer contains a standard, causal self-attention block using RoPE (Su et al., 2021) with a base of 50000, and a gated SiLU MLP (Shazeer, 2020)." (p. 3)

> "Because all recurrent KV cache entries are generated by the same K,V projection matrices from successive hidden states, they “match”, and therefore the model is able to attend to the latest cache entry from every previous token, even if computed at different recurrent depths." (p. 10)

> "We set a fixed KV-cache budget for the recurrence at every token k, and at iteration i, read and write the cache entry i mod k. For example, we set a maximum KV-cache budget of 16 steps, overwriting the KV-cache of the 1st step when executing the 17th step, and so forth." (p. 10)

> "While in a standard MoE model, each expert can only be activated once per forward pass, or skipped entirely, a recurrent MoE model could also refine its latent state over multiple iterations, potentially routing to the same expert multiple times, before switching to a different one" (p. 14)
