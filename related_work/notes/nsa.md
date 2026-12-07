# Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention  (`nsa`, arXiv 2502.11089)

**Overlap:** low — Overlap is low. NSA is strictly a single-round, query-only sparse attention layer: all three branches execute in parallel from the single initial query q_t (with slc reusing p^cmp_t computed from q_t), and attended values v or branch outputs o_t never feed back to update q_t or alter which tokens are selected. Moreover, NSA enforces identical block selection across all GQA heads in a group rather than chaining heads. The only conceptual points of contact are (1) reusing coarse compressed-key summaries (K~^cmp_t) to score fine-grained blocks cheaply without scanning all raw keys (analogous in spirit to Claim 3's block-summary indexing, though used in 1 round rather than T), and (2) empirically demonstrating and arguing that native sparse attention outperforms dense Full Attention by filtering out noisy pathways (aligning with Claim 2's denoising intuition).

## summary
Native Sparse Attention (NSA; Yuan et al., DeepSeek-AI / PKU / UW, arXiv:2502.11089v2) is a natively trainable, hardware-aligned sparse attention mechanism for long-context LLMs. For each query q_t, NSA replaces full attention with a learned gated combination of three parallel branches using independent K/V projections: (1) compressed coarse-grained token blocks produced by a learnable MLP over strided blocks, (2) fine-grained blockwise top-n token selection whose block importance scores are derived directly from the compression branch's softmax weights and summed across GQA heads in each group, and (3) a local sliding window. Implemented with a Triton GQA-group-centric sparse kernel and pretrained end-to-end on a 27B-parameter (3B active) MoE model (270B 8k tokens + 32k YaRN adaptation, plus 10B-token R1 distillation SFT), NSA matches or surpasses Full Attention on general benchmarks (0.456 vs 0.443 avg), LongBench (0.469 vs 0.437 avg, incl. strong gains on multi-hop QA HPQ and 2Wiki), and AIME 24 CoT reasoning (0.146 vs 0.092 at 16k), while delivering up to 9.0x forward, 6.0x backward, and 11.6x expected decoding speedups at 64k context length.

## mechanism
Standard causal attention computes o_t = Attn(q_t, k_{:t}, v_{:t}) = sum_{i=1}^t (alpha_{t,i} v_i) / sum_{j=1}^t alpha_{t,j} with alpha_{t,i} = exp(q_t^T k_i / sqrt(d_k)).
NSA replaces k_{:t}, v_{:t} with three remapped key-value branches C = {cmp, slc, win} and combines their attention outputs via learned input-dependent sigmoid gates g^c_t in [0, 1] (MLP + sigmoid):
  o*_t = sum_{c in C} g^c_t * Attn(q_t, K~^c_t, V~^c_t),  N_t = sum_{c in C} size[K~^c_t] << t.
1. Token Compression (cmp): Aggregates sequential key/value blocks of length l and stride d (d < l) using a learnable MLP phi with intra-block position encoding:
  K~^cmp_t = f^cmp_K(k_{:t}) = [phi(k_{i*d+1 : i*d+l}) | 0 <= i <= floor((t - l)/d)], and analogously V~^cmp_t.
2. Token Selection (slc): Divides keys/values into spatially continuous selection blocks of size l' (with l <= l', d | l, d | l'). Reuses the compression branch's attention probabilities p^cmp_t = Softmax(q_t^T K~^cmp_t) to score selection blocks:
  p^slc_t = p^cmp_t if l' = l = d; otherwise p^slc_t[j] = sum_{m=0}^{l'/d - 1} sum_{n=0}^{l/d - 1} p^cmp_t[(l'/d)*j - m - n].
For GQA/MQA with H query heads per group, scores are summed across heads in the group to enforce identical block selection:
  p^slc'_t = sum_{h=1}^H p^{slc,(h)}_t.
Top-n blocks are selected and concatenated:
  I_t = {i | rank(p^slc'_t[i]) <= n},  K~^slc_t = Cat({k_{i*l'+1 : (i+1)*l'} | i in I_t}), and analogously V~^slc_t.
3. Sliding Window (win): Retains the w most recent tokens K~^win_t = k_{t-w:t}, V~^win_t = v_{t-w:t}.
4. Hardware-aligned kernel: Triton kernel grids over query positions and GQA groups, loading all H query heads of a group and shared indices I_t into SRAM, then sequentially fetching continuous KV blocks of size B_k (B_k | l') in the inner loop.

## kv_handling
Each layer computes keys and values once from the layer input, with independent K and V projections for each of the three branches (cmp, slc, win) to avoid gradient interference/shortcut learning across branches (p. 8). No tokens are permanently evicted from the KV cache; compressed block representations (K~^cmp, V~^cmp) are maintained alongside raw K, V. At decoding step s, each GQA group loads at most floor((s - l)/d) compressed tokens, n * l' selected fine-grained tokens (shared across all H heads in the GQA group), and w sliding-window tokens.

## sparse_or_dense
Sparse (hierarchical hybrid: dense attention over compressed block tokens K~^cmp_t + blockwise top-n sparse selection of fine-grained tokens K~^slc_t + local sliding window K~^win_t). At 32k context on LongBench, NSA activates ~2560 tokens/query on average (vs 32k full).

## value_conditioned_routing
no — Although Equation (3) writes the abstract signature K~_t = f_K(q_t, k_{:t}, v_{:t}), the actual mechanism in Section 3.3 computes compressed keys K~^cmp_t purely from k_{:t} and selects fine-grained blocks I_t purely from q_t^T K~^cmp_t (summed across heads in a GQA group). Attended values v or branch outputs o_t never influence token/block selection.

## within_layer_iterations
no (1 round: 3 parallel branches executed in a single pass per layer, where slc reuses cmp's attention probabilities p^cmp_t and all 3 branch outputs are combined via input-dependent gates g^c_t).

## experiments
Backbone & hyperparameters: 27B total / 3B active GQA+MoE model (30 layers, d_model=2560, 4 GQA groups, 64 query heads [16/group], d_q=d_k=192, d_v=128; DeepSeekMoE 72 routed + 2 shared experts, top-6, layer-1 SwiGLU MLP). NSA config: compression block l=32, stride d=16, selection block l'=64, selected block count n=16 (1 initial + 2 local blocks fixed), sliding window w=512. Also a 3B-parameter ablation model for selection-strategy loss curves (Fig. 7).
Training: Pretrained on 270B tokens (260B stated in Abstract; 270B in Sec. 4.1) at 8k context, then continued training + SFT at 32k with YaRN; for CoT reasoning, SFT distillation from DeepSeek-R1 on 10B tokens of 32k math traces (Full Attention-R vs NSA-R).
Baselines: Full Attention (pretrained identically), plus inference-stage sparse baselines on LongBench matched to 2560 active tokens/query (incl. 128 leading + 512 local tokens): H2O, InfLLM, Quest, Exact-Top.
Key numbers:
- General benchmarks (Table 1, 9 tasks): NSA avg 0.456 vs Full Attn 0.443 (wins 7/9; DROP 0.545 vs 0.503 [+0.042], GSM8K 0.520 vs 0.486 [+0.034], BBH 0.521 vs 0.497, HumanEval 0.348 vs 0.335; MMLU 0.565 vs 0.567, MBPP 0.466 vs 0.482).
- Long-context 64k Needle-in-a-Haystack (Fig. 5): 1.0 retrieval accuracy across all depths/lengths.
- LongBench (Table 2, 10 subsets): Avg scores — H2O 0.303, InfLLM 0.383, Quest 0.392, Exact-Top 0.423, Full Attn 0.437, NSA 0.469 (+0.032 vs Full Attn, +0.046 vs Exact-Top). Strongest on multi-hop QA: HPQ 0.437 vs 0.350 Full Attn (+0.087), 2Wiki 0.356 vs 0.305 (+0.051); PassR-en 0.905 vs 0.830; LCC 0.232 vs 0.163.
- AIME 24 CoT reasoning (Table 3, 16 samples, T=0.7, top-p=0.95): 8k limit: NSA-R 0.121 vs Full Attention-R 0.046 (+0.075); 16k limit: NSA-R 0.146 vs 0.092 (+0.054).
- Kernel & decoding efficiency (8x A100, Triton NSA vs Triton FlashAttention-2): Forward speedup 2.1x (8k), 3.8x (16k), 6.3x (32k), 9.0x (64k); Backward speedup 1.1x (8k), 2.0x (16k), 3.4x (32k), 6.0x (64k). Expected decoding speedup from KV memory volume (Table 4): 4x (8k: 2048 vs 8192 tokens), 6.4x (16k: 2560 vs 16384), 9.1x (32k: 3584 vs 32768), 11.6x (64k: 5632 vs 65536).

## theory
none

## claims_already_covered
(1) Equal-budget multi-round re-routing vs one-shot wide top-k: NOT covered. NSA performs a single round of top-n block selection per query per layer using q_t only.
(2) Sparse >= dense at long context (denoising softmax dilution) / 2x2 {dense,sparse}x{1,2 rounds}: PARTIALLY/WEAKLY MOTIVATED FOR 1 ROUND ONLY. NSA empirically shows 1-round sparse attention beats 1-round Full Attention on general benchmarks (0.456 vs 0.443), LongBench (0.469 vs 0.437, incl. HPQ +0.087 and 2Wiki +0.051), and AIME 24 (0.146 vs 0.092), and explicitly hypothesizes a denoising effect ("filtering out noise from irrelevant attention pathways", p. 11). It does not evaluate 2 rounds or the 2x2 interaction.
(3) Cheap re-routing via block summaries / candidate pool so indexer scan is not multiplied by T: SINGLE-ROUND BLOCK SUMMARY COVERED, MULTI-ROUND RE-ROUTING NOT COVERED. NSA compresses blocks into K~^cmp_t (block l=32, stride d=16) and derives fine-grained selection block importance scores directly from p^cmp_t = Softmax(q_t^T K~^cmp_t) without scanning raw keys, which is a 1-round precedent for cheap block-summary indexing, but does not perform T rounds of re-routing.
(4) Theory ("rounds of adaptive access per layer", k-hop pointer chasing): NOT covered. No formal theory is presented.
(5) Order-agnostic hops initiated from current position reading backwards vs A^k-style propagation: NOT covered. NSA has no within-layer hops; multi-hop tasks rely on depth across layers plus 1-round block selection.
(6) Plug-in for DSA/NSA/MoBA/QSA; converting parallel GQA heads into chained heads: NOT covered (and structurally opposite on GQA). NSA explicitly forces all H query heads in a GQA group to select the exact same KV blocks (p^slc'_t = sum_h p^{slc,(h)}_t) to share KV loads, rather than chaining heads sequentially. Thus NSA is a direct target to plug Read-then-Route into rather than an implementation of it.

## differentiators
1. Value-conditioned vs query-only routing: Read-then-Route updates q_{t+1} = q + W_t o_t from the attended values o_t of round t so later KV selections depend on values already read; NSA routes strictly from the initial query q_t.
2. Multi-round adaptive access vs single-round 3-branch union: Read-then-Route splits a fixed remote KV budget B into T sequential adaptive rounds of size B/T within a layer; NSA executes one round across three parallel branches (compression, top-n selection, sliding window) combined by input-derived gates g^c_t.
3. Chained GQA heads / zero-init pretrained plug-in vs scratch/continued pretraining with shared GQA selection: Read-then-Route can convert parallel GQA heads into chained rounds via zero-initialized W_t on pretrained models; NSA enforces identical block selection across all GQA heads in a group and relies on native pretraining/continued training with independent KV projections per branch and a custom Triton kernel.
4. Theoretical framing: Read-then-Route studies adaptive access rounds per layer (k-hop pointer chasing); NSA focuses on hardware-aligned arithmetic intensity and end-to-end trainability without formal expressivity theory.

## useful_for_us
1. Baselines & benchmarks: LongBench multi-hop QA tasks (HotpotQA / HPQ, 2WikiMultihopQA) + PassR-en/LCC, 64k Needle-in-a-Haystack, AIME 24 reasoning, and fixed-budget sparse baselines (H2O, InfLLM, Quest, Exact-Top matched at 2560 active tokens/query at 32k, including 128 sink + 512 local tokens).
2. Cheap block-summary scoring trick (Eqs. 8-9, p. 7): Computing compressed block keys K~^cmp once per layer and scoring fine-grained blocks via q_t^T K~^cmp can be directly adapted for Read-then-Route's Claim (3) so each round t re-ranks blocks cheaply against K~^cmp using q_t without rescanning full raw keys.
3. Fixed sink + local window recipe (1 initial block + 2 local blocks in slc, plus w=512 sliding window) and the empirical finding/argument that sparse attention beats Full Attention by filtering noisy pathways (supporting Claim 2).
4. Triton kernel layout: GQA-group-centric SRAM loading if multi-round selection is later implemented as a custom fused kernel.

## papers_to_follow_up
- SeerAttention: Learning Intrinsic Sparse Attention in Your LLMs (arXiv:2410.13276)
- Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference (arXiv:2406.10774)
- InfLLM: Training-Free Long-Context Extrapolation for LLMs with an Efficient Context Memory (Xiao et al., NeurIPS 2024)
- ClusterKV: Manipulating LLM KV Cache in Semantic Space for Recallable Compression (arXiv:2412.03213)
- HashAttention: Semantic Sparsity for Faster Inference (arXiv:2412.14468)
- MagicPIG: LSH Sampling for Efficient LLM Generation (arXiv:2410.16179)
- MInference 1.0: Accelerating Pre-filling for Long-Context LLMs via Dynamic Sparse Attention (arXiv:2407.02490)
- TokenSelect: Efficient Long-Context Inference and Length Extrapolation for LLMs via Dynamic Token-Level KV Cache Selection (arXiv:2411.02886)

## quotes
> "NSA reduces per-query computation by organizing keys and values into temporal blocks and processing them through three attention paths: compressed coarse-grained tokens, selectively retained fine-grained tokens, and sliding windows for local contextual information." (p. 2)

> "Fortunately, the attention computation of compression tokens produces intermediate attention scores that we can leverage to induce selection block importance scores" (p. 7)

> "For models employing GQA or MQA where key-value caches are shared across query heads, consistent block selection across these heads has to be ensured to minimize KV cache loading during decoding." (p. 7)

> "To further prevent shortcut learning across attention branches with marginal computational overhead, we provide independent keys and values for three branches." (p. 8)

> "This sparse attention pretraining mechanism forces model to focus on the most important information, potentially enhancing performance by filtering out noise from irrelevant attention pathways." (p. 11)

> "Notably, NSA demonstrates exceptional performance on tasks requiring complex reasoning over long contexts, achieving +0.087 and +0.051 improvements over Full Attention on multi-hop QA tasks (HPQ and 2Wiki)" (p. 12)
