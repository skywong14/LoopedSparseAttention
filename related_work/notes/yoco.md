# You Only Cache Once: Decoder-Decoder Architectures for Language Models  (`yoco`, arXiv 2405.05254)

**Overlap:** low — YOCO's cross-decoder shares the specific architectural motif of 'frozen KV + evolving query': all L/2 cross-decoder layers attend to a single shared, frozen KV cache (K_hat, V_hat) while each layer computes a new query Q_hat^l from the residual stream updated by previous attention outputs. However, the overlap is low overall because (1) YOCO is a macro-architecture split across L/2 layers trained from scratch to shrink KV cache memory and prefill latency, rather than a within-layer iterative sparse attention mechanism; (2) YOCO's cross-decoder uses dense causal attention over all past tokens with zero routing, selection, or read-budget splitting; and (3) YOCO updates queries via full Transformer FFN blocks and layer-specific projections across distinct layers rather than lightweight zero-initialized linear updates within one layer.

## summary
YOCO ("You Only Cache Once", arXiv:2405.05254) proposes a decoder-decoder language model architecture that stacks L/2 cross-decoder layers atop L/2 self-decoder layers so that global key-value caches are computed and stored only once. The self-decoder uses an O(1)-cache efficient self-attention module—either Gated Retention (gRet, default) or Sliding-Window Attention (SWA)—and its final hidden states X^{L/2} are projected once into shared global keys and values (K_hat, V_hat). All L/2 cross-decoder layers then reuse this single frozen KV cache via standard causal grouped-query cross-attention with layer-specific queries Q_hat^l, allowing prefill to early-exit after the self-decoder and cutting global KV cache memory by ~L times. Across scaling curves (160M-13B), 1.6T-token 3B pretraining, and 1M-context length extension, YOCO matches or outperforms Llama-style Transformers in language modeling, Zoology AR-Hit associative recall, ZeroSCROLLS, and 1M needle-in-a-haystack / 128K multi-needle retrieval while delivering up to 80x KV memory savings (at 65B), 71.8x faster 1M prefill, and 9.6x higher 512K throughput.

## mechanism
YOCO stacks L/2 cross-decoder layers on top of L/2 self-decoder layers for input X_0 = [x_1, ..., x_|x|] in R^{|x| x d_model}:

1. Self-decoder (layers l in [1, L/2], Eq. 1, p. 3):
   Y^l = ESA(LN(X^l)) + X^l
   X^{l+1} = SwiGLU(LN(Y^l)) + Y^l
   where LN is pre-RMSNorm, SwiGLU(X) = (swish(X W_G) * X W_1) W_2, and ESA is an O(1)-cache causal efficient self-attention module:
   - Default: Multi-Head Gated Retention (Eq. 4-7, p. 5-6):
     Q = (X W_Q) * Theta, K = (X W_K) * Theta, V = X W_V, Theta_n = e^{i n theta}, gamma = sigmoid(X W_gamma)^{1/tau}, D_{nm} = prod_{i=m+1}^n gamma_i (for n >= m, else 0),
     gRet(X) = (Q K^T * D) V (parallel); recurrently S_n = gamma_n S_{n-1} + K_n^T V_n, gRet(X_n) = Q_n S_n;
     head_i = gRet(X), Y = GroupNorm_h(Concat(head_1, ..., head_h)), MHGR(X) = (swish(X W_G) * Y) W_O.
   - Alternative: Sliding-Window Attention with window C (Eq. 8, p. 6): softmax(Q K^T + B) V where B_{ij} = 0 if i - C < j <= i else -inf.

2. Global KV projection (Eq. 2, p. 4) from self-decoder output X^{L/2}:
   K_hat = LN(X^{L/2}) W_K,  V_hat = LN(X^{L/2}) W_V,  with W_K, W_V in R^{d x d}.

3. Cross-decoder (layers l in [L/2 + 1, L], Eq. 3, p. 4):
   All L/2 cross-decoder layers reuse the exact same frozen K_hat, V_hat with layer-specific queries Q_hat^l:
   Q_hat^l = LN(X^l) W_Q^l
   Y^l = Attention(Q_hat^l, K_hat, V_hat) + X^l
   X^{l+1} = SwiGLU(LN(Y^l)) + Y^l
   where Attention(.) is standard causal multi-head (grouped-query) attention and W_Q^l in R^{d x d} is layer-specific.

## kv_handling
Self-decoder layers (first L/2 layers) maintain only O(1) inference state per layer wrt sequence length N (a recurrent matrix S_n for gated retention, or fixed window C for sliding-window attention), totaling O(CL) or O(L) across L/2 layers. Cross-decoder layers (last L/2 layers) do NOT compute or store per-layer K, V caches; instead, a single global KV cache (K_hat, V_hat) is projected once from the self-decoder output X^{L/2} (compatible with GQA, e.g. 8 KV heads for 24 Q heads in YOCO-3B) and kept frozen and shared across all L/2 cross-decoder layers. Total inference KV cache memory complexity is O((N + L)D) (or O(N + CL) entries) vs O(LND) for Transformer, saving ~L times KV memory (80x at 65B). During prefill, computation can early-exit right after self-decoder computes K_hat, V_hat (skipping cross-decoder for context tokens).

## sparse_or_dense
Cross-decoder: dense causal global multi-head (grouped-query) cross-attention over all previous tokens in the shared KV cache (K_hat, V_hat). (Future work on p. 12 proposes adding a retrieval index [WDC+23] or cache compression to this single cache.) Self-decoder: either Gated Retention (data-dependent decay linear/recurrent attention, dense over history via recurrent state S_n) or Sliding-Window Attention (local sparse attention with fixed window C, e.g., C=1024).

## value_conditioned_routing
Partly (implicitly across cross-decoder layers via dense attention, NOT via sparse routing or within a single layer). Because YOCO's cross-decoder uses dense causal attention, it performs no sparse token selection or routing. However, K_hat and V_hat remain frozen across all L/2 cross-decoder layers while layer l's query Q_hat^l = LN(X^l) W_Q^l is computed from X^l, which incorporates the previous cross-decoder layer's retrieved values (via residual + SwiGLU FFN). Thus, each cross-decoder layer's dense attention weights over the frozen keys depend on the values retrieved by earlier cross-decoder layers.

## within_layer_iterations
No. Each layer performs a single attention pass; iterative query refinement against the frozen KV cache (K_hat, V_hat) occurs across the L/2 distinct cross-decoder layers (which do not share weights).

## experiments
Models & scales:
- YOCO-3B (gRet): 26 layers (13 self-decoder + 13 cross-decoder), d_model=3072, FFN=8192, head_dim=128, GQA (24 Q heads, 8 KV heads), 2.83B non-embedding params, tiktoken-cl100k_base (vocab 100,288), trained on 1.6T tokens (400k steps, batch 4M, seq len 4096).
- Scaling curves (10B tokens, seq len 2048, batch 0.25M): 160M, 400M, 830M, 1.4B, 2.7B, 6.8B, 13B comparing Llama-Transformer, YOCO_SWA (window C=1024), and YOCO_gRet.
- 160M fine-grained LM & ZeroSCROLLS (12 layers, d=768): vs Mamba, RetNet, Hybrid H3, gRetNet, Transformer, YOCO_SWA, YOCO_gRet (extended to 16K with 2B tokens for ZeroSCROLLS).
- Long-context extension (YOCO-3B-1M): progressive training at 64K (6B tokens, RoPE theta=640K) -> 256K (4B tokens, theta=5M) -> 1M (1.5B tokens, theta=80M).

Tasks, baselines & key numbers:
- LM Eval Harness zero-shot avg (Table 3, p. 7): At 1T tokens, YOCO-3B avg 0.634 vs OpenLLaMA-3B-v2 (0.619) and StableLM-base-alpha-3B-v2 (0.612). At 1.6T tokens, YOCO-3B avg 0.636 (ARC-E 0.733, PIQA 0.764, Winogrande 0.631, SciQ 0.921 vs StableLM-3B-4E1T 0.688, 0.762, 0.627, 0.913). YOCO-3B-1M avg 0.645.
- Scaling laws (Fig. 4, p. 7-8): YOCO_SWA matches Llama-Transformer from 160M to 13B; YOCO_gRet outperforms both.
- Needle-In-A-Haystack up to 1M (Fig. 5, p. 8): near-perfect retrieval accuracy across 128K-1M context.
- Multi-needle at 128K (Table 4, p. 8): YOCO-3B-1M achieves N=1: 0.98, N=2: 0.98, N=4: 0.84, N=8: 0.56, outperforming ChatGLM3-128K (6B: 0.94/0.72/0.52/0.44), YaRN-Mistral-128K (7B: 0.02/0.12/0.08/0.20), and MiniCPM-128K (2.4B: 1.00/1.00/0.54/0.56), and competitive with LWM-1M-text (7B: 1.00/0.90/0.76/0.62).
- 1M NLL on books & repo-level code (Fig. 6, p. 9): NLL decreases monotonically with context length up to 1M.
- 160M Zoology AR-Hit / First-Occur (Table 8, p. 19): YOCO_gRet Valid 3.530, AR-Hit 1.199, First-Occur 4.067; YOCO_SWA 3.553 / 1.202 / 4.094; Transformer 3.564 / 1.219 / 4.104; Mamba 3.645 / 1.555 / 4.126; RetNet 3.633 / 1.466 / 4.131.
- ZeroSCROLLS 16K PPL (Fig. 12, p. 20): YOCO_gRet and Transformer consistently beat Mamba, Sparse TRM, Hybrid H3 on Qasper, GovReport, QMSum, NarrativeQA.
- Inference profiling (3B on H100-80GB, p. 9-11): At 1M context, total GPU memory is 12.4 GB vs 9.38x higher for Transformer; 65B KV cache per token reduced 80x. Prefill latency: 512K cut from 180s to <6s (30.3x), 1M 71.82x speedup, 32K 2.87x speedup. Throughput at 512K: 43.1 tok/s vs 4.5 tok/s (9.56x).

## theory
No expressivity, generalization, or depth-vs-rounds theorems. The paper states asymptotic inference KV cache memory complexity (Table 1, p. 4: Transformer O(LND) vs YOCO O((N + L)D)) and attention prefilling time complexity (Table 2, p. 4: Transformer O(LN^2 D) vs YOCO O(LND)), and proves the exact algebraic equivalence of the parallel, recurrent, and chunkwise recurrent representations of gated retention in Appendix B (Equations 9-11, p. 16-17).

## claims_already_covered
None of claims (1)-(6) are directly covered:
(1) Equal-budget multi-round sparse re-routing vs one-shot wide top-k: Not covered; YOCO uses dense causal cross-attention with no sparse top-k budget B.
(2) Sparse multi-round >= dense multi-round at long context: Not covered; YOCO's cross-decoder is dense, and its only sparse attention (SWA in the self-decoder) is fixed local windowing rather than query-routed sparse attention.
(3) Cheap re-routing (candidate pool re-ranking / block summaries): Not covered; YOCO performs full dense attention in every cross-decoder layer (though Future Work on p. 12 notes that a single shared KV cache lets one build a single retrieval index rather than one per layer).
(4) Theory (adaptive access rounds per layer / k-hop pointer chasing): Not covered; no expressivity or pointer-chasing theory is given. Empirically, however, YOCO shows that L/2 rounds of evolving queries over a single frozen KV cache match or outperform standard Transformers on 1M-context retrieval and scaling laws.
(5) Order-agnostic backward hops from the current position: Partially analogous in dense cross-layer form, not covered for sparse hops. Each cross-decoder layer l attends causally backwards from the current position to the same frozen K_hat, V_hat, updating only the current position's hidden state X^l -> Q_hat^l (never rewriting earlier KV entries), though across distinct layers with full SwiGLU FFNs rather than within one sparse layer.
(6) Plug-in for DSA/NSA/MoBA/QSA / GQA head-chaining in Qwen3.5: Not covered; YOCO is trained from scratch as a decoder-decoder model with standard GQA in the cross-decoder.

## differentiators
1. Macro-architecture vs within-layer mechanism: YOCO splits an L-layer LM into L/2 self-decoder layers (producing one shared global KV cache) and L/2 cross-decoder layers (dense causal cross-attention), trained from scratch for KV memory and prefill reduction. Read-then-Route operates inside a single sparse-attention layer (and can plug into pretrained GQA models) to allocate a fixed remote-KV read budget B across T adaptive rounds.
2. Dense vs sparse / budget-constrained routing: YOCO's cross-decoder attends densely to all N past tokens at every cross-decoder layer, so every layer reads the full prefix rather than selecting top-(B/T) tokens.
3. Update mechanism between reads: Between reads from the frozen KV cache, YOCO applies a full Transformer residual + SwiGLU FFN + pre-RMSNorm + layer-specific W_Q^l projection across distinct layers, whereas Read-then-Route uses a lightweight zero-initialized linear update q_{t+1} = q + W_t o_t within a single layer.
4. Key implication of YOCO's cross-decoder for 'frozen KV + evolving query': YOCO provides large-scale empirical proof (160M-13B, 1.6T tokens, 1M context) that freezing K and V once while evolving only Q across multiple attention steps preserves language modeling scaling, associative recall (AR-Hit), and multi-needle retrieval without needing to recompute K and V at every step. Conversely, YOCO's N=8 multi-needle accuracy (0.56 at 128K) shows that even dense multi-step reads over frozen KV face challenges as the number of retrieved items grows, leaving clear headroom for sparse top-k denoising.

## useful_for_us
1. Empirical proof of concept for 'frozen KV + evolving query': YOCO demonstrates up to 13B parameters, 1.6T tokens, and 1M context that freezing K and V once while evolving only Q across multiple attention steps does not degrade scaling, associative recall, or long-context retrieval—countering a key potential objection to Read-then-Route.
2. Evaluation benchmarks & metrics: Zoology AR-Hit vs First-Occur split (Table 8, p. 19) for diagnosing associative recall vs regular LM; Multi-needle retrieval at N=1,2,4,8 (Table 4, p. 8) where even dense YOCO-3B-1M drops to 0.56 at N=8 (useful baseline showing dense softmax dilution/capacity limits under multi-item retrieval); 1M cumulative NLL on books/code; ZeroSCROLLS (Qasper, GovReport, QMSum, NarrativeQA).
3. Future plug-in / synergy angle: YOCO's Future Work (p. 12) notes that sharing one KV cache allows maintaining a single retrieval index rather than one per layer—meaning Read-then-Route's sparse adaptive routing could directly plug into a YOCO cross-decoder as well as standard per-layer KV caches.

## papers_to_follow_up
- Zoology: Measuring and improving recall in efficient language models (arXiv:2312.04927)
- Augmenting language models with long-term memory (WDC+23, NeurIPS 2023)
- Jamba: A hybrid Transformer-Mamba language model (arXiv:2403.19887)
- Training generalized multi-query transformer models from multi-head checkpoints (arXiv:2305.13245)
- World model on million-length video and language with ringattention (arXiv:2402.08268)
- Generating long sequences with sparse Transformers (CGRS19)

## quotes
> === page 1 === "We introduce a decoder-decoder architecture, YOCO, for large language models, which only caches key-value pairs once. It consists of two components, i.e., a cross-decoder stacked upon a self-decoder. The self-decoder efficiently encodes global key-value (KV) caches that are reused by the cross-decoder via cross-attention."

> === page 3 === "Self-decoder generates the global KV cache. Then cross-decoder employs cross-attention to reuse the shared KV caches. Both self-decoder and cross-decoder use causal masking."

> === page 4 === "Causal masking is also used for cross-attention. Because cross-attention is compatible with group query attention [ALTdJ+23], we can further save the memory consumption of KV caches."

> === page 5 === "As shown in Figure 3, because the cross-decoder reuses the outputs of self-decoder, we can exit early before entering the cross-decoder during the prefill stage."

> === page 8 === "YOCO obtains comparable performance from 160M to 13B compared to the Llama-optimized transformer architecture. The findings demonstrate that YOCO scales effectively with respect to model size. Moreover, YOCOgRet outperforms Transformer and YOCOSWA."

> === page 12 === "Second, we can build an index [WDC+23] for efficient key-value retrieval. As YOCO reuses caches, it enables us to maintain only one index rather than creating an index for each layer."
