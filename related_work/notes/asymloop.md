# Asymmetric Looped Transformers: Fixed Global Representations for an Iterative Decoder  (`asymloop`, arXiv 2610.28489)

**Overlap:** low — AsymLoop shares a high-level structural motif with Read-then-Route: keeping a context KV representation frozen across iterations ("fixed Global KV") while recomputing queries from an evolving hidden state across K recurrent steps so that later iterations attend differently based on earlier retrieved/processed values. However, the mechanism, granularity, and problem setting are fundamentally different:
1. AsymLoop is a macro-level looped encoder–decoder architecture (looping a D=L/2 stack of full attention+FFN blocks K times), whereas Read-then-Route performs multiple adaptive sparse-retrieval rounds *within a single sparse-attention layer* without looping whole blocks or weight sharing.
2. AsymLoop uses *dense* causal attention over both Global KV and evolving Local KV (doubling key length to 2N and increasing attention FLOPs by 5.63%–12.19%), rather than splitting a fixed sparse KV read budget B into T rounds of top-(B/T) selection.
3. AsymLoop does not purely freeze the layer's KV cache: each decoder layer still recomputes Local KV at every iteration, and Table 4a shows Local KV is just as critical as Global KV (removing Local KV hurts PPL from 24.727 to 25.656 vs. 25.566 for removing Global KV).
4. All AsymLoop experiments are trained from scratch at short context (N = 1024) on FineWeb-Edu and standard commonsense/GSM8K tasks, with zero long-context, sparse-attention, pointer-chasing, or pretrained-adaptation experiments.

## summary
AsymLoop (Asymmetric Looped Transformer) separates context construction from iterative state refinement by splitting L physical Transformer blocks into a single-pass E = L/2 causal encoder and a weight-tied D = L/2 recurrent decoder executed for K iterations. The encoder produces hidden states H_E once and projects them into layer-specific Global KV caches that remain frozen across all K iterations, while each decoder layer computes queries and Local KV from its evolving hidden state and attends jointly to concatenated Global and Local KV under a single causal softmax (with QKNorm and RoPE). Trained from scratch on FineWeb-Edu (N = 1024) from 60M to 1B parameters using heavy-tail-guided layerwise learning rates (ALRS), AsymLoop consistently outperforms depth-matched Full Loop and Dense baselines in validation perplexity (e.g., -0.98 at 135M, -0.30 at 350M) and seven-task zero-shot/five-shot commonsense accuracy (+1.27 pp zero-shot at 1B), and retains its perplexity advantage against a FLOPs-matched widened Full Loop baseline, on an OLMo-style backbone, and with sparse MoE FFNs.

## mechanism
AsymLoop partitions L physical Transformer blocks into E = L/2 non-recurrent causal encoder layers and D = L/2 weight-tied recurrent decoder layers looped for K iterations (effective depth E + K*D).
1. Single-pass encoder: runs once on input to produce contextual hidden states H_E in R^{N x d}.
2. Fixed Global KV per decoder layer l in {1..D} (Eq. 2):
   K_bar^{glob}_l = H_E W^{K,glob}_l,  V^{glob}_l = H_E W^{V,glob}_l,
   with QKNorm + RoPE applied to keys to form frozen G_l = (K^{glob}_l, V^{glob}_l).
3. Recurrent decoder iterations t = 1..K (Eq. 1):
   X^(1) = H_E,  X^(t) = Z^(t-1)_D for t = 2..K;
   Z^(t)_1 = D_1(X^(t); G_1),  Z^(t)_l = D_l(Z^(t)_{l-1}; G_l) for l = 2..D.
4. Joint Global-Local attention per decoder layer & iteration (Eq. 3):
   From RMS-normalized input, project Q, K^{loc}, V^{loc}; apply QKNorm + RoPE to Q and K^{loc}, then compute single-softmax causal attention over concatenated keys/values:
   A = softmax( [Q (K^{glob})^T | Q (K^{loc})^T] / sqrt(d_h) + [M | M] ) [V^{glob} ; V^{loc}],
   where M is the causal mask (j <= i in both sources), followed by output projection, residual, SwiGLU FFN, and residual.
5. Optimization (ALRS, Eqs. 4-5): HT-SR power-law tail exponents alpha_m(s) = 1 + |T_m| / sum_{lambda in T_m} log(lambda / lambda_{m,min}) map each weight matrix to LR multipliers in [1, 5] during the first 20% of training (applied to encoder, decoder, and Global KV projections).

## kv_handling
Global KV: For each decoder layer l = 1..D, separate projection matrices W^{K,glob}_l and W^{V,glob}_l map the single-pass encoder output H_E (in R^{N x d}) once to Global keys/values. QKNorm followed by RoPE is applied to Global keys (same as queries and Local keys), producing G_l = (K^{glob}_l, V^{glob}_l), which stays completely frozen across all K decoder iterations.
Local KV: At every iteration t = 1..K and decoder layer l, the RMS-normalized current hidden state (X^(t) for l=1, Z^(t)_{l-1} for l>=2) is projected into Q, K^{loc}, V^{loc}; QKNorm + RoPE are applied to Q and K^{loc}.
Joint attention & cost: K^{glob}_l and K^{loc} (and V^{glob}_l and V^{loc}) are concatenated along the key-position axis and attended under a single causal softmax (position i attends to j <= i in both sources), doubling the key sequence length per decoder layer. Analytically (Appendix D.1), Global KV projections add F_proj = 4 D N d^2 FLOPs and Global attention adds F_glob = 4 K D N^2 d FLOPs, totaling +9.38% to +15.23% forward GFLOPs/token over depth-matched Full Loop at N=1024 (Table 9).

## sparse_or_dense
Dense causal attention over concatenated [Global KV | Local KV] in all decoder layers (effective key length 2N per layer). Appendix I separately evaluates sparse Mixture-of-Experts (MoE) feed-forward layers (8 experts, top-2 routing), still with dense attention.

## value_conditioned_routing
partly (only implicitly via dense softmax re-weighting across decoder iterations, not sparse routing). Each decoder iteration updates hidden states Z^(t)_l from the values retrieved in prior iterations and layers, and recomputes queries Q and Local KV from Z^(t)_l. Thus, which positions receive high softmax weight in Global KV and Local KV on iteration t+1 depends on values read earlier, but there is no sparse token selection, budget splitting, or within-layer adaptive routing.

## within_layer_iterations
No. Each decoder layer executes attention once per iteration. Iteration occurs across the entire D-layer decoder stack (K = 1, 3, or 5 passes through D_1..D_D, feeding Z^(t-1)_D back to D_1), not multiple query/attention rounds inside a single layer.

## experiments
Pretraining on FineWeb-Edu (shards 00000-00039 train, 00233 val; t5-base tokenizer V=32,128; sequence length N=1024; global batch size 512) at 4 LLaMA-style scales (E=D=L/2):
- 60M (91.8M Dense / 95.4M AsymLoop, L=6 [3+3], d=768, d_ff=2048, 6 heads, 1.68B tokens);
- 135M (134.3M / 141.4M, L=12 [6+6], d=768, d_ff=2048, 12 heads, 3B tokens);
- 350M (368.2M / 393.4M, L=24 [12+12], d=1024, d_ff=2736, 16 heads, 7B tokens, plus 5x Chinchilla 35B-token run);
- 1B (1.34B / 1.44B, L=24 [12+12], d=2048, d_ff=5461, 32 heads, 20B tokens).
Baselines: Dense (non-recurrent, depth L), Full Loop (repeats all L layers R times, effective depth RL; matched so Full Loop K=2 matches AsymLoop K=3 at depth 2L, and Full Loop K=3 matches AsymLoop K=5 at depth 3L), and widened Full Loop (d_ff 2048->2656, matched within 1.23%-2.29% measured per-step training FLOPs).

Key results:
- Validation PPL at depth 2L (Dense / Full Loop K=2 / AsymLoop K=3, Table 3): 60M: 23.72 (depth 6) / 23.03 / 21.45; 135M: 17.46 (depth 12) / 17.12 / 16.14 (-0.98); 350M: 12.55 (depth 24) / 12.30 / 12.00 (-0.30); 1B: Full Loop K=2 8.91 vs AsymLoop K=3 8.86. At K=1 (depth L): AsymLoop gets 21.79 / 16.54 / 12.20 vs Dense 23.72 / 17.46 / 12.55. At depth 3L: AsymLoop K=5 gets 21.30 / 16.09 / 11.92 vs Full Loop K=3 22.77 / 16.81 / 12.15.
- 7 commonsense tasks (PIQA, SIQA, HellaSwag, WinoGrande, ARC-c, ARC-e, OBQA), Table 1: Zero-shot avg (Dense / Full Loop K=2 / AsymLoop K=3): 60M 36.05/36.66/36.79; 135M 38.52/39.43/40.06; 350M 43.12/43.04/43.97; 1B 49.31/49.58/50.85 (+1.27 pp). Five-shot avg: 60M 35.47/35.95/36.57; 135M 38.44/38.96/39.88; 350M 43.29/42.95/45.10 (+2.15 pp); 1B 48.99/50.05/51.45.
- 350M at 35B tokens (Table 2): Zero-shot avg 46.18 / 46.82 / 47.32; Five-shot avg 45.81 / 46.67 / 47.41.
- 1B GSM8K 3-epoch SFT (Table 13): Dense 8.94%, Full Loop K=2 10.24%, AsymLoop K=3 11.75% (+1.52 pp).
- Ablations at 60M (Tables 4, 6, 7): Under uniform LR (K=3 / K=5 PPL): AsymLoop 24.727 / 24.619 (vs ALRS 23.751 / 23.580), w/o QKNorm 24.984 / 24.663, w/o Global KV 25.566 / 25.751, w/o Local KV 25.656 / 25.465, parameter-matched FFN w/o Global KV 25.339 / 25.323, additive injection z_t=D(z_{t-1}+E) at K=3 25.116. Global KV CE gain G(K) grows with K (Table 6): 0.021611 (K=1) -> 0.033343 (K=3) -> 0.044968 (K=5).
- FLOPs-matched widened Full Loop (Table 10, 135M 3 seeds): Full Loop K=2 CE 2.81550±0.00221, widened Full Loop 2.78983±0.00197, AsymLoop K=3 2.74947±0.00299.
- OLMo-style 8-layer backbone (1.68B tokens, depth 16, Table 12): Full Loop K=2 PPL 33.16 vs AsymLoop K=3 28.25 (-14.8%).
- Sparse MoE (8 SwiGLU experts, top-2 routing, Table 14): 60M PPL 19.798 (Dense) / 18.845 (Full Loop K2) / 18.149 (AsymLoop K3); 135M PPL 15.625 / 15.111 / 14.426 (-4.5%).

## theory
none

## claims_already_covered
None of claims (1)–(6) are covered by this paper:
(1) Equal remote-KV read budget multi-round re-routing vs wide top-k / pre-select-once: NOT covered (AsymLoop uses dense full-context causal attention and actually increases attention FLOPs and KV reads by adding Global KV alongside Local KV).
(2) Sparse multi-round >= dense multi-round at long context (softmax denoising): NOT covered (all experiments are dense attention at sequence length N = 1024; no sparse attention or long-context evaluation).
(3) Cheap re-routing without T-times indexer scan: NOT covered (no indexer, candidate pool, or block summaries).
(4) Theory on rounds of adaptive access per layer (k-hop pointer chasing): NOT covered (no theoretical results in the paper).
(5) Order-agnostic hops initiated from current position vs A^k-style propagation: NOT covered (standard multi-layer causal Transformer iterations over sequence positions).
(6) Plug-in for DSA/NSA/MoBA/QSA or converting pretrained GQA heads into chained heads: NOT covered (AsymLoop is trained from scratch as a split encoder–decoder looped model).

## differentiators
1. Granularity & weight sharing: Read-then-Route runs multiple adaptive rounds *within a single sparse-attention layer* (no block-level weight sharing across layers; FFN is not looped), whereas AsymLoop splits L physical layers into a single-pass E=L/2 encoder and a weight-tied D=L/2 multi-layer decoder looped K times (repeating full attention + FFN blocks).
2. Sparse budget-constrained routing vs. dense joint attention: Read-then-Route splits a fixed sparse KV read budget B into T rounds of top-(B/T) selection so later reads depend on earlier retrieved values. AsymLoop uses *dense* causal attention over all j <= i in BOTH Global KV and Local KV (effective key length 2N per decoder layer, adding 9.38%–15.23% forward FLOPs over Full Loop).
3. Purely frozen layer KV vs. Global+Local KV: Read-then-Route freezes the single layer's KV cache and only updates the query q_{t+1} = q + W_t o_t (zero-init) across rounds. AsymLoop freezes only the encoder-derived Global KV while still recomputing Local KV (K_loc, V_loc) from the decoder's hidden states at every iteration—and shows in Table 4a that dropping Local KV degrades PPL from 24.727 to 25.656.
4. Pretrained plug-in vs. from-scratch pretraining + ALRS: Read-then-Route targets plug-in/zero-init adaptation (e.g., GQA head chaining in Qwen3.5 and sparse attention baselines DSA/NSA/MoBA/QSA) at long context; AsymLoop pretrains from scratch at N = 1024 and relies heavily on spectral layerwise learning rates (ALRS, ~1 PPL gain at 60M).

## useful_for_us
1. Design pattern & ablations to mirror: Notice how Table 4a and Table 7 cleanly ablate (a) removing Global KV (frozen context), (b) removing Local KV (evolving state), (c) parameter-matched wider FFN, (d) FLOPs-matched widened baseline (Table 10), and (e) additive state injection z_t = D(z_{t-1} + E) vs. attention-based access to frozen KV—which shows attention-based access outperforms additive residual injection (PPL 24.727 vs. 25.116). For our Read-then-Route ablations, comparing attention over frozen KV vs. additive injection and vs. FLOPs/KV-read-matched wider baselines is a great template.
2. Evidence that accessing frozen context via attention grows more valuable with more iterations: Table 6 shows Global KV's CE gain G(K) more than doubles from 0.022 (K=1) to 0.045 (K=5).
3. QKNorm before RoPE on queries and keys stabilizes multi-round attention (Table 4a: removing QKNorm hurts PPL from 24.727 to 24.984 at K=3).
4. Related static-Global-KV architectures worth citing/positioning against: DeepSeek-V4.1-Flash's Causal Encoder-Decoder (CED, arXiv:2609.19969) and YOCO (Sun et al., 2024).

## papers_to_follow_up
- DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression (arXiv:2609.19969)
- You Only Cache Once: Decoder-Decoder Architectures for Language Models (Sun et al., NeurIPS 2024)
- Towards looped models done right—part I: Topology, input injection, recurrent-state design (Huang et al., 2026)
- Scaling up test-time compute with latent reasoning: A recurrent depth approach (arXiv:2502.05171)
- Scaling latent reasoning via looped language models (arXiv:2510.25741)
- Reasoning with latent thoughts: On the power of looped transformers (arXiv:2502.17416)
- A Mechanistic Analysis of Looped Reasoning Language Models (arXiv:2604.11791)
- One LR Doesn't Fit All: Heavy-Tail Guided Layerwise Learning Rates for LLMs (arXiv:2605.22297)

## quotes
> "We introduce the Asymmetric Looped Transformer (AsymLoop), which separates single-pass context encoding from recurrent state refinement. A single-pass causal encoder produces layer-specific Global key–value (KV) caches that remain fixed across iterations, while a weight-tied recurrent decoder generates Local KV from its evolving state. Joint attention over both sources under a single softmax allows each update to integrate persistent contextual information with the current intermediate state." (page 1)

> "The Causal Encoder-Decoder (CED) proposed in DeepSeek-V4.1-Flash (DeepSeek-AI et al., 2026) divides the Transformer into an encoder that generates a static Global KV cache once, and a decoder that attends to this cache alongside standard causal dependencies." (page 3)

> "The two sources are concatenated along the key-position axis; a query at position i can access only positions j ≤ i in either source. The shared softmax allocates attention between encoder context and the current decoder state." (page 4)

> "Under uniform learning rates, removing either Global KV or Local KV increases validation perplexity at both K = 3 and K = 5 (Table 4a), indicating that encoder context and evolving decoder states provide complementary information." (page 8)

> "Global KV reduces validation cross-entropy at every tested depth, with its gain increasing from 0.022 at K = 1 to 0.045 at K = 5 (Table 6). This trend supports a greater benefit from encoder context as recurrence deepens." (page 16)

> "Table 9 summarizes the resulting forward costs. Across the evaluated model sizes, these components add 9.38%–15.23% to the Full Loop baseline." (page 18)
