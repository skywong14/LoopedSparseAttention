# Mixture-of-Recursions: Learning Dynamic Recursive Depths for Adaptive Token-Level Computation (arXiv:2507.10524v3)  (`mor`, arXiv 2507.10524)

**Overlap:** low — MoR and Read-then-Route share the high-level theme of iterative/recursive refinement across multiple passes and explicitly examine reusing a step-1 KV cache across subsequent steps ("recursive KV sharing"). Additionally, expert-choice MoR conditions step-r routing on hidden states produced by step r-1 (which include attention outputs). However, the overlap is low because MoR's routing decides *which query tokens exit early* across stacked multi-layer recursion blocks using *dense* causal attention at 2K context, rather than selecting *which sparse past KV entries to read* inside a single attention layer based on previously read values.

## summary
Mixture-of-Recursions (MoR) is a unified Recursive Transformer framework that combines parameter sharing across stacked layer blocks (Middle-Cycle) with lightweight end-to-end routers that assign dynamic token-level recursion depths (expert-choice or token-choice) and recursion-aware KV caching strategies (recursion-wise KV caching vs. recursive KV sharing). Pretrained from scratch across 135M–1.7B base sizes on FineWeb-Edu, expert-choice MoR with recursion-wise caching achieves lower validation NLL and higher few-shot accuracy than fixed-depth recursive and vanilla baselines at equal training FLOPs (with ~1/3 to 1/2 the non-embedding parameters) while achieving up to 2.06x decoding throughput via continuous depth-wise batching.

## mechanism
A standard L-layer Transformer computes h^{l+1}_t = f(h^l_t; \Phi_l). MoR partitions the model into N_r recursion steps sharing a parameter pool \Phi' across stacked blocks. Under the best-performing Middle-Cycle parameter-sharing strategy (Table 1, p. 3; Table 5, p. 22), the first and last layers remain unshared (f(h^0_t; \Phi_0) and f(h^{L-1}_t; \Phi_{L-1})), while intermediate layers follow:
  h^{l+1}_t = f(h^l_t; \Phi'_{(l - 1 mod ((L - 2)/N_r)) + 1}).
Two routing schemes assign token-specific recursion depths (§2.2.1, pp. 4–5):
1. Expert-choice routing (with hierarchical filtering: only tokens selected at step r can be selected at step r+1):
   At step r, a router computes g^r_t = G(theta_r^T H^r_t) (best: linear router, sigmoid G, scaling alpha=0.1). Tokens above the beta-percentile threshold P_beta(G^r) proceed:
     H^{r+1}_t = g^r_t f(H^r_t; \Phi') + H^r_t  if g^r_t > P_beta(G^r),  else H^r_t.
   Step capacities are calibrated to (N_r - r + 1)/N_r (e.g., {3/3, 2/3, 1/3} for N_r=3). Non-causal top-k leakage is mitigated via an auxiliary BCE loss pushing top-k scores to 1 and others to 0 (or an auxiliary router with stop-grad).
2. Token-choice routing:
   From H^1_t, a router computes g_t = G(theta_r^T H^1_t) over experts j in {1..N_r} (best: MLP router, softmax G, balancing loss L_Balance = alpha * sum_i f_i P_i + small z-loss), selecting i = argmax_j g^j_t, and sequentially applying recursion i times (Eq. 2.2, p. 4):
     H^{r+1}_t = g^r_t f(H^r_t; \Phi') + H^1_t  if r = i,  else g^r_t f(H^r_t; \Phi').

## kv_handling
Two primary KV caching strategies across recursions (§2.2.2, p. 5; Table 2–Right, p. 5; §4.3, p. 9; §A.3, p. 24; §H, pp. 34–36):
1. Recursion-wise KV caching (default):
   - Mechanism: Maintains separate KV caches per recursion step r. Only tokens active (not exited) at step r compute and store KV entries at step r, and attention at step r is restricted to those locally cached k active tokens.
   - Efficiency (Table 2–Right, normalized to Vanilla over recursion blocks with capacities N_r/N_r, ..., 1/N_r): KV cache memory = (N_r + 1)/(2 N_r); KV cache IO = (N_r + 1)/(2 N_r); per-layer attention FLOPs = (k / N_ctx)^2 (quadratic reduction). Allows larger max decoding batch sizes (42/48/51 for MoR-2/3/4 vs. 32 for Vanilla on H100; §E, p. 28).
   - Quality: Best quality for expert-choice MoR. At 360M / 16.5e18 FLOPs (N_r=3, Table 3): NLL 2.7925, Avg 42.6%. At 360M / 10B tok (N_r=3, Table 15): Expert-choice Cache NLL 2.8667, Avg 40.1%; Token-choice Cache NLL 2.9358, Avg 39.1%.
2. Recursive KV sharing:
   - Mechanism: Because all tokens traverse at least recursion step 1, KVs are computed and cached exclusively at recursion step 1 and reused across all subsequent recursions (r > 1). Query length shrinks to k active tokens, while K and V remain full sequence length N_ctx.
   - Efficiency (Table 2–Right; fn. 5, p. 9): KV cache memory = 1/N_r (maximal savings); KV cache IO = 1 (full-sequence KV IO remains a decoding bottleneck); per-layer attention FLOPs = k / N_ctx (linear reduction). Skips KV projections at shared depths (reducing total FLOPs) and can skip prefill at shared depths under Cycle sharing.
   - Quality:
     * Vanilla & fixed-depth Recursive (§4.3, Fig. 4c, Table 15): Improves Vanilla 360M (NLL 2.8471 -> 2.7650 Cyc-2) and slightly degrades M-Cyc Recursive (N_r=3: NLL 2.8760 -> 2.8854, Avg 40.8% -> 40.2%). Appendix H.1 (Figs. 7–8, p. 34) shows shared KV projections produce high cosine similarity and consistent L2 magnitudes across recursions.
     * MoR Expert-choice: Degrades quality vs. recursion-wise caching due to representation mismatch and losing exclusive focus on active tokens. Table 3 (16.5e18 FLOPs, N_r=3): NLL 2.7925 (Cache) -> 2.7983 (Share), Avg 42.6% -> 41.9%. Table 15 (10B tok, N_r=3): NLL 2.8667 (Cache) -> 2.8895 (Share), Avg 40.1% -> 39.2%.
     * MoR Token-choice (10B tok, Table 15): NLL improves from 2.9358 (Cache) to 2.9155 (Share), though Avg few-shot is 39.1% (Cache) vs. 38.6% (Share). §4.3 notes token-choice's weaker routing benefits from full-context shared KVs.
3. Other tested variants (§H.2, pp. 35–36):
   - Hybrid KV sharing († in Table 15): Uses shared step-1 KVs for inactive tokens and recomputes KVs for active tokens. On Expert-choice MoR (N_r=3, 10B tok): NLL 2.8653, Avg 39.1% (no benefit over Cache 2.8667 / 40.1%).
   - Relaxations (Table 16): Element-wise embeddings (Enc), LoRA/DoRA (r=64) on Q/V, and Adapt-P prefixes (len=256) on Recursive 360M gave no substantial gains from scratch.

## sparse_or_dense
Dense causal self-attention over active tokens (no sparse key/block selection). In recursion-wise KV caching, both queries and keys/values at step r are restricted to the k active (non-exited) tokens ((k / N_ctx)^2 attention FLOPs). In recursive KV sharing, the k active queries densely attend to all N_ctx keys/values cached at step 1 (k / N_ctx attention FLOPs).

## value_conditioned_routing
Partly (across multi-layer recursion blocks for token exit depth, not for sparse key selection). In expert-choice MoR, step-r routing g^r_t = G(theta_r^T H^r_t) operates on hidden state H^r_t produced by recursion block r-1 (including its self-attention values), so whether token t receives further depth depends on values read in earlier steps—though routing only decides whether token t continues computing, not which past KV entries are attended. In token-choice MoR, depth is decided upfront from H^1_t before recursion 1 (not value-conditioned across recursions).

## within_layer_iterations
No. Each recursion step executes a full stack of Transformer layers (e.g., 8, 10, or 15 layers in Middle-Cycle), rather than multiple rounds inside a single attention layer.

## experiments
Models & Scales: Llama-based SmolLM configs (Table 6, p. 24): 135M (106M N-emb, 30L, d=576, 9H/3KV), 360M (315M N-emb, 32L, d=960, 15H/5KV), 730M (654M N-emb, 26L, d=1536, 24H/8KV), 1.7B (1.61B N-emb, 24L, d=2048, 32H/32KV). Vocab=49K, context length L_ctx=2K (2048).
Data & Tasks: Pretrained on deduplicated FineWeb-Edu (SmolLM-Corpus); evaluated on FineWeb-Edu validation NLL and 6 few-shot benchmarks (LAMBADA, HellaSwag, PIQA, WinoGrande, ARC-Easy/Challenge, MMLU-Cont).
Baselines: Full Vanilla Transformer, parameter-matched reduced Vanilla, fixed-depth Recursive Transformers (Cycle, Sequence, Middle-Cycle, Middle-Sequence).
Key Results:
- 360M IsoFLOP (16.5e18 FLOPs, Table 3, p. 6): Vanilla (315M, 20B tok) NLL 2.7824 / Avg 42.3%; MoR-2 Expert+Cache (167M, 27B tok) NLL 2.7511 / Avg 43.1%; MoR-3 Expert+Cache (118M, 30B tok) NLL 2.7925 / Avg 42.6%; MoR-3 Expert+Share (118M, 31B tok) NLL 2.7983 / Avg 41.9%; MoR-3 Token+Cache (118M, 30B tok) NLL 2.9163 / Avg 40.0%.
- 360M Fixed 20B Tokens (Table 3, p. 6): MoR-2 Expert+Cache uses 12.3e18 vs 16.5e18 FLOPs (-25%), reaches NLL 2.7749 / Avg 42.9 (beating Vanilla 2.7824 / 42.3), with -19% training time and -25% peak memory.
- 1.7B IsoFLOP (68.5e18 FLOPs, Table 7, p. 25): Vanilla (1.61B, 20B tok) Avg 48.9% vs. MoR-2 Expert+Cache (0.87B, 26B tok) 48.4% and MoR-3 Expert+Cache (0.67B, 27B tok) 46.7%.
- Inference Throughput (360M, 256-token mean generation, no prefix, H100, continuous depth-wise batching, Fig. 4a & §E, p. 8, 28): vs. Vanilla (B=32), B=32 gives 1.23x (MoR-2), 1.33x (MoR-3), 1.42x (MoR-4); B=Max (B=42/48/51) gives 1.60x (MoR-2), 1.95x (MoR-3), 2.06x (MoR-4). (Note: KV cache update/write time was excluded from timing in §E.)

## theory
none (no formal theorems; only empirical isoFLOP polynomial scaling fits in §5.1 and complexity/IO ratios in Table 2).

## claims_already_covered
None of our claims (1)-(6) are covered by MoR:
(1) Equal remote-KV budget multi-round re-routing vs. wide one-shot / pre-select-once: NOT covered (MoR uses dense causal attention over active tokens, not per-query sparse top-k KV retrieval).
(2) Sparse multi-round >= dense multi-round at long context (denoising softmax dilution): NOT covered (MoR only evaluates dense attention at 2K context; its finding that recursion-wise caching beats recursive KV sharing in expert-choice routing is attributed to avoiding KV representation mismatch across depths rather than softmax dilution).
(3) Cheap re-routing (candidate pool / block summaries): NOT covered (no indexer or key scan).
(4) Theory ("rounds of adaptive access per layer", k-hop pointer chasing): NOT covered (paper contains no formal theory).
(5) Order-agnostic backward hops from current position vs. A^k propagation: NOT covered (MoR propagates hidden states across stacked layers and tokens across recursions, i.e., standard A^k-like depth propagation).
(6) Plug-in for DSA/NSA/MoBA/QSA & chaining GQA heads in a pretrained model (Qwen3.5): NOT covered (MoR pretrains Llama/SmolLM models from scratch and leaves uptraining to future work; Appendix F Table 12 only uptrains fixed-depth parameter-sharing models without routing or sparse attention).

## differentiators
1. Routing target: MoR routes *tokens to exit depths* (which queries stop computing stacked Transformer layers early), whereas Read-then-Route routes *which past KV entries a query reads* across T rounds inside a single layer while keeping all queries active.
2. Attention pattern: MoR uses dense causal attention (either over active tokens only in recursion-wise caching, or over all N_ctx step-1 KVs in recursive KV sharing), whereas Read-then-Route uses sparse top-(B/T) selection per round.
3. Architecture & weight sharing: MoR relies on parameter-tied stacked multi-layer blocks (Middle-Cycle) across recursions and pretrains from scratch; Read-then-Route operates within a single attention layer with a frozen KV cache and small zero-initialized W_t o_t query updates, without requiring multi-layer weight sharing, and can be plugged into pretrained GQA models.
4. Context regime & problem solved: MoR targets parameter efficiency and token-difficulty compute allocation at 2K context; Read-then-Route targets long-context multi-hop retrieval and softmax dilution denoising under a fixed remote KV read budget B.

## useful_for_us
1. KV IO vs. KV memory tradeoff (Table 2, §2.2.2): MoR highlights that reusing a single frozen KV cache across steps cuts KV memory to 1/N_r and skips KV projections, but leaves KV IO at 1x (a decoding bottleneck) unless the attended keys are also pruned—directly motivating our Claim (3) (cheap re-routing / candidate pool so we do not scan full KVs T times).
2. KV sharing representation analysis (§H.1, Figs. 7–8): Decomposing K/V states into L2 norm and cosine similarity across steps; note that in Read-then-Route, KVs are frozen within a single layer so cross-layer KV mismatch does not arise.
3. Evaluation & throughput protocols: Trapezoid LR schedule for IsoFLOP sweeps (§D, p. 26), FlashAttention-2 varlen for variable-length per-token budgets (§E, p. 28), and router diagnostics (dead token ratio, sampling accuracy).
4. Relaxation baseline negative result (Table 16, p. 36): Small-rank LoRA/DoRA or element-wise output scaling across recursions yielded minimal benefit when pretraining from scratch.

## papers_to_follow_up
- Reducing transformer key-value cache size with cross-layer attention (Brandon et al., 2024; arXiv:2405.12981)
- You only cache once: Decoder-decoder architectures for language models (Sun et al., 2024; NeurIPS 2024)
- Layer-condensed kv cache for efficient inference of large language models (Wu and Tu, 2024; ACL 2024)
- Minicache: Kv cache compression in depth dimension for large language models (Liu et al., 2024a; NeurIPS 2024)
- Mixture-of-depths: Dynamically allocating compute in transformer-based language models (Raposo et al., 2024; arXiv:2404.02258)
- Relaxed recursive transformers: Effective parameter sharing with layer-wise lora (Bae et al., 2024; arXiv:2410.20672)
- Scaling up test-time compute with latent reasoning: A recurrent depth approach (Geiping et al., 2025; arXiv:2502.05171)
- Reasoning with latent thoughts: On the power of looped transformers (Saunshi et al., 2025; arXiv:2502.17416)
- Inner thinking transformer: Leveraging dynamic depth scaling to foster adaptive internal thinking (Chen et al., 2025; arXiv:2502.13842)

## quotes
> "only tokens routed to a given recursion step store their key–value entries at that level. Thereby, the KV cache size at each recursion depth is determined exactly by the capacity factor in expert-choice, or according to actual balancing ratios in token-choice. Attention is then restricted to those locally cached tokens." (page 5)

> "We leverage this by caching KV pairs exclusively at this initial step and reusing them across all subsequent recursions. Therefore, the query length might get shorter at each recursion depth based on the selection capacity, but the key and value lengths will consistently maintain the full sequence." (page 5)

> "Meanwhile, recursive sharing can yield maximal memory savings by globally reusing context. Speedups can be further achieved by skipping KV projection and prefill at shared depths (compatible only with Cycle strategy (Sun et al., 2024)). However, attention FLOPs only decrease by k/Nctx, and high volume of KV IO still leads to a decoding bottleneck." (page 5)

> "We observe that while recursive KV sharing offers the advantages of reduced memory footprint and overall FLOPs, it leads to quite large performance degradation in expert-choice routing under a fixed token setting. This suggest that exclusively updating and attending to the tokens active in that recursion depth may be more beneficial. Conversely, MoR with token-choice routing could benefit from KV sharing, where its weaker, inaccurate routing decisions can be complemented by the additional contextual information provided by shared KV pairs." (page 9)

> "In contrast, recursive sharing reuses KV pairs computed in the first recursion step for all subsequent steps. Although this approach further lowers memory usage and eliminates the need to compute deeper recursion during the prefill phase, it introduces potential mismatches as later recursion steps receive KV representations originally intended for earlier steps." (page 24)

> "Furthermore, we explored an alternative sharing strategy (indicated by †) that utilized shared caches for inactive (unselected) positions while updating active positions through actual computation... Although it did not provide additional benefits, it is still worth exploring combinations of KV sharing and actual updates." (page 35)
