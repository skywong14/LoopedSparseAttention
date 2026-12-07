# HySparse2: Hybrid Sparse Attention with Two-Level KV Sharing (Wei, Gao, et al., LLM-Core Xiaomi; arXiv 2609.26368v1, 22 Sep 2026)  (`hysparse2`, arXiv 2609.26368)

**Overlap:** low — Both use sparse top-k reads over a KV cache computed once and kept frozen, and both care about multi-hop long-context retrieval (the paper reports GraphWalks). HySparse2's contribution is different, though. It is about cross-layer KV and index sharing (YOCO-style bridging plus reusing FA-chosen indices in later SA layers), token-level vs block-level granularity, and shortening prefill. Selection is query-only, single-shot, and made once per block, then reused unchanged across 5 layers. There are no rounds within a layer, no query update from values read, and no theory. If anything it is the opposite design choice to ours: it freezes the selection while queries change, whereas we re-route as the query changes.

## summary
HySparse2 builds on HySparse (arXiv 2602.03560). It is a hybrid sparse-attention architecture for long-horizon, multi-turn agentic inference, and it shares KV caches at two levels. Outer level (KV Bridging): the backbone is split YOCO-style into a self-decoder (sliding-window attention, SWA, plus full attention, FA) and a cross-decoder (FA plus sparse attention, SA). Each cross-decoder FA layer builds its K/V by applying its own projections to the input hidden states of a self-decoder FA layer. Inner level (KV Reuse): inside each hybrid block (1 FA + 5 SA), the FA layer's exact attention scores choose the top-k tokens. The following SA layers reuse both the FA layer's KV cache and those same selected indices. There are two changes from HySparse. Block-level selection (64-token blocks) becomes token-level selection. The separate SWA branch in sparse layers is replaced by a 'forced' window of the 128 most recent tokens inside the selection. With these changes, every cross-decoder KV cache can be built from self-decoder hidden states, so prefill can stop after the self-decoder (25 of 49 layers, with only one FA layer). The evaluation uses 80B-A3B MoE models (about 500B pretraining tokens at 32k, then about 100B post-training tokens extended to 256k). After post-training, HySparse2 beats HySparse on mean MRCR-v2 by +11.30 points and on mean RULER-v2 by +19.81 points. It also has lower AgentPPL and LongPPL at every length up to 256k. At 1M tokens, prefill FLOPs fall 2.92x versus HySparse and 5.02x versus Hybrid SWA, and the KV cache is 2.69 GB. A KV-Bridging ablation runs at 290B-A8B on about 1.8T tokens. Token selection is single-shot per hybrid block and depends only on the query; nothing is iterative.

## mechanism
Layout. The paper gives 49 layers. Reading Fig. 2 (my inference from the figure labels): self-decoder = Embedding, SWA x12, FA, SWA x12 (25 layers, one FA); cross-decoder = 4 x [FA, SA x5] (24 layers). The paper says 'For the 49-layer model shown in Figure 2, this requires deploying only the first 25 layers' and 'prefill KV-cache construction requires only one full-attention layer'. Five FA layers in total.
(1) KV Bridging (Eq. 1, p.4). For a self-decoder FA layer i paired with a cross-decoder FA layer j: K_j^cross = Proj_j^K(H_i^self), V_j^cross = Proj_j^V(H_i^self), Q_j^cross = Proj_j^Q(H_j^cross). Every cross-decoder FA layer has its own K/V projections. One self-decoder FA layer can feed several cross-decoder FA layers.
(2) KV Reuse (p.4-5). The FA layer in each hybrid block runs full attention with its own Q over the bridged KV. Its exact token scores give token-level top-k indices. The 5 SA layers that follow compute their own Q from the current hidden stream. They attend only to the selected entries of the FA layer's KV cache ('KV + token indices'). The selected set is a forced local window of the 128 most recent tokens plus the 1,024 highest-scoring tokens outside that window. 'a local window of the most recent tokens is always selected, followed by the highest-scoring tokens outside the window.' The paper does not say how scores are combined across the 64 query heads (MQA, 1 KV head) or whether selection is per head. FA layers act as an 'oracle' indexer: no separate indexer and no distillation loss, trained end-to-end. The paper does not describe how gradients pass through top-k.
Other details: the FA and SA layers use NoPE. SWA layers use partial RoPE (64 rotary dims, base 10,000). Sparse and SWA layers have sigmoid output gates and learnable per-head sink biases. HySparse2 uses MQA with 64 Q heads and 1 KV head, QK/V head dim 256/256. One MTP layer is conditioned on the hidden states at the boundary between the two decoders.

## kv_handling
Cross-layer KV sharing at two levels. Prefill computes only the self-decoder, plus the KV Bridging projections that produce the 4 cross-decoder FA KV caches. SA layers store no KV of their own; they read selected entries from their block's FA cache. Removing the separate SWA branch means no local KV cache is needed in the cross-decoder, which avoids a 'cascading SWA dependency' that would otherwise require cross-decoder compute during prefill. KV is stored in FP8 for the cost analysis. At 1M tokens the KV cache is 2.69 GB, versus 6.72 GB (HySparse) and 12.09 GB (Hybrid SWA). Under prefill–decode disaggregation, the cross-decoder FA KV caches are computed on the prefill node and sent to decode nodes. Within a layer the KV cache is fixed once computed (standard), and SA layers reuse it frozen across 5 layers.

## sparse_or_dense
Hybrid. Self-decoder: 24 SWA layers (window 128) plus 1 dense FA layer. Cross-decoder: 4 dense FA layers, each followed by 5 token-sparse SA layers. SA budget = 128 forced local + 1,024 global tokens chosen by top-k on exact FA attention scores. Baselines: HySparse (block-sparse, 64-token blocks, 1,024 global tokens, plus a separate gated 128-token SWA branch) and Hybrid SWA (9 FA layers, window 128).

## value_conditioned_routing
No, not within a layer. Each FA layer selects tokens once, using its own query over all tokens. The next 5 SA layers reuse those fixed indices even though their queries change after earlier SA layers have read values. So reads at SA layer l+1 do not re-route based on what layer l read. Selection is refreshed only at the next hybrid block's FA layer, whose hidden state depends on earlier reads only through ordinary depth. That is the usual depth-wise dependence, not routing inside a layer. In effect it is the cross-layer version of our 'pre-select once, compute T rounds' baseline.

## within_layer_iterations
None. One top-k selection per hybrid block (FA layer), reused across 5 SA layers. No multi-round or multi-hop attention within a layer, and no query update from attention output.

## experiments
Main models: 80B-A3B MoE, 49 layers, hidden size 2048, simplified mHC with the residual mixing matrix fixed to identity. Pretraining: about 500B tokens at 32k. Light post-training: about 100B tokens with agentic data, extended to 256k. Muon with WSD schedule; peak LR 1e-3 (pretraining) and 5e-5 (post-training). Baselines trained on the same data and schedule: HySparse (5 FA layers, GQA 64/4, head dim 192/128) and Hybrid SWA (9 FA layers, GQA 64/4). HySparse2 also has 5 FA layers, with MQA 64/1 and head dim 256/256.
Pretraining (Table 2; Hybrid SWA / HySparse / HySparse2): RULER 88.71 / 84.89 / 90.77; NoLiMa 30.13 / 40.27 / 49.76; Repo Code PPL 1.1578 / 1.1588 / 1.1570; MMLU 61.48 / 64.48 / 63.92; BBH 60.14 / 61.93 / 64.29; GSM8K 64.44 / 64.14 / 61.94; DROP 60.90 / 63.78 / 58.99. General-capability results are mixed.
Post-training (Fig. 3; 8k–256k): HySparse2 is best on all four metrics at every length. Mean MRCR-v2 is +11.30 over HySparse and +6.44 over Hybrid SWA; mean RULER-v2 is +19.81 and +18.65. RULER-v2 at 256k: 58.45 vs 32.61 (HySparse) and 35.74 (Hybrid SWA). AgentPPL and LongPPL are lower throughout. Exact per-length values are shown only in plots.
Cost (Fig. 4, FP8 KV, 1k–1M tokens): prefill FLOPs at 1M are 2.92x lower than HySparse and 5.02x lower than Hybrid SWA; KV cache 2.69 / 6.72 / 12.09 GB.
Ablation 1 (Table 3, pretraining, ≤32k, same 1,024-token budget, both with a separate 128-token local window; block vs token): RULER-v2 49.56 → 56.13; MRCR-v2 (2-needle) 12.94 → 21.08; GraphWalks 29.38 → 34.92; NoLiMa 40.27 → 38.43 (token is worse here); BBH 61.93 → 60.70; MMLU-Pro 35.74 → 36.97.
Ablation 2 (Table 4; Gated SWA / No SWA / Forced SWA): RULER 88.19 / 84.55 / 89.84; RULER-v2 53.66 / 54.62 / 55.98; MRCR-v2 27.66 / 20.73 / 22.67; GraphWalks 35.39 / 36.48 / 37.13; LongPPL 6.8807 / 7.1307 / 6.9838; GSM8K 64.52 / 60.35 / 59.44.
Ablation 3 (Table 5; 290B-A8B, about 1.8T tokens at 32k; without vs with bridging): RULER 96.32 / 96.01; LongPPL 3.6053 / 3.4202; DROP 71.37 / 68.17; MMLU 72.68 / 72.80. KV Bridging vs KV Mirror (80B-A3B, Fig. 5): final RULER 87.65 vs 81.28.

## theory
none

## claims_already_covered
(1) Not covered. No multi-round re-routing. Its 'select once at FA, reuse across 5 SA layers' scheme is effectively a cross-layer form of our 'pre-select once, compute T rounds' baseline, but the paper never compares it with re-selecting per layer or per round. (2) Not covered. There is no dense-vs-sparse multi-round comparison. It does report sparse and hybrid models beating Hybrid SWA on long-context tasks, and token-level beating block-level at equal budget, but it does not test the denoising hypothesis. (3) Partly related in spirit: the indexer cost is amortized by computing selection once (exact FA scores) and reusing it across layers. It does not re-rank candidate pools. (4) Not covered (no theory). (5) Not covered. (6) Not covered. It is a pretrained-from-scratch architecture, though Sec. 3.4 mentions possibly swapping FA layers for a lightweight indexer plus sparse attention in post-training.

## differentiators
Our method re-routes within one layer: round t+1's top-k depends on values read in round t through q_{t+1} = q + W_t o_t. HySparse2 picks one index set per block from the FA layer's query and reuses it unchanged across 5 SA layers, even as their queries change. We split one per-query budget B across T rounds; HySparse2 uses a single 1,152-token read set (128 local + 1,024 global) per block. We target any indexer (DSA/NSA/MoBA/QSA) and pretrained-model conversion; HySparse2 depends on dense FA layers as an exact-score 'oracle' indexer, trained from scratch. HySparse2 is mainly a systems and efficiency architecture (prefill exit, KV storage) with no theory. A further experiment HySparse2 suggests: within a hybrid block, let each SA layer (or each round) re-select from the FA layer's shared KV using its own updated query, at the same total read budget. That isolates value-conditioned re-routing in a strong, at-scale setting.

## useful_for_us
- Baseline and plug-in target: the HySparse/HySparse2 'FA-as-oracle-indexer + SA reusing indices' block. A natural add-on is per-SA-layer or per-round re-selection from the FA layer's frozen KV, with a candidate pool from the FA scores for cheap re-ranking (claim 3).
- Budget conventions: 128 forced recent tokens + 1,024 global top-k tokens. The forced local window replaces a separate SWA branch at competitive quality (Table 4). Useful for our sparse rounds (for example, always include the local window and route only the global part).
- Token-level selection beats block-level at equal budget on RULER-v2 (+6.57), MRCR-v2 2-needle (+8.14) and GraphWalks (+5.55) (Table 3). This supports token-level top-k in our rounds, and GraphWalks is a multi-hop task we should report.
- Evaluation suite for long-context and multi-hop work: RULER, RULER-v2 (12 subtasks), MRCR-v2 (2/4/8 needles), GraphWalks, NoLiMa, LongPPL (Fang et al. 2024), plus an internal AgentPPL.
- Design tricks: NoPE in full and sparse layers (no RoPE changes needed for length extension), sigmoid output gates, per-head sink biases, MQA for efficient token-sparse kernels (TileLang). Relevant if our rounds use exact q.k scores.

## papers_to_follow_up
- HySparse: A hybrid sparse attention architecture with oracle token selection and KV cache sharing (Gao et al., arXiv 2602.03560)
- You Only Cache Once: Decoder-decoder architectures for language models (YOCO; Sun et al., NeurIPS 2024)
- SeerAttention: Learning intrinsic sparse attention in your LLMs (arXiv 2410.13276)
- DeepSeek-V3.2 (DSA) (arXiv 2512.02556)
- DeepSeek-V4: Towards highly efficient million-token context intelligence (arXiv 2606.19348)
- DeepSeek-V4.1-Flash: Pushing the limits of KV cache compression (technical report, 2026; 'bounded replay')
- Hidden decoding at scale: Latent computation scaling for large language models (KV Mirror; Liu et al., arXiv 2607.08186)
- Reducing transformer key-value cache size with cross-layer attention (Brandon et al., NeurIPS 2024)
- MiMo-V2-Flash technical report (arXiv 2601.02780)
- TileLang: A composable tiled programming model for AI systems (arXiv 2504.17577)
- Michelangelo / MRCR (arXiv 2409.12640) and RULERv2 (Hsieh et al., 2025); GraphWalks (OpenAI GPT-4.1 release)
- What is wrong with perplexity for long-context language modeling? (LongPPL; arXiv 2410.23771)

## quotes
> p.1: "At the inner level, HySparse2 retains HySparse’s core KV Reuse design with two refinements. First, it replaces block-level sparsity with token-level sparsity for finer long-context retrieval. Second, it removes the separate SWA branch from sparse layers and instead forces a sliding window of recent tokens into the sparse selection."

> p.3: "At the inner level, KV Reuse lets sparse layers reuse the full-attention layer’s KV cache and selection indices within each hybrid block."

> p.4-5: "HySparse2 therefore applies top-k selection to individual tokens in full-attention layers, and the following sparse layers reuse the KV entries for the selected tokens."

> p.5: "a local window of the most recent tokens is always selected, followed by the highest-scoring tokens outside the window. Both selected sets are read from the full-attention KV cache and reused by the following sparse-attention layers."

> p.5: "These full-attention layers also serve as indexers, using exact attention scores to provide oracle token selection for subsequent sparse layers."

> p.6: "HySparse2 uses token-level selection with 128 forced local tokens and 1,024 global tokens."
