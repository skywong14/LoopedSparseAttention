# Hybrid Latent Attention for Looped Language Models  (`hla_looped`, arXiv 2610.07940)

**Overlap:** low — Overlap is low/tangential: HLA addresses KV-cache memory compression for whole-stack looped language models (Ouro) using dense low-rank latent projections plus a sliding exact window. It does NOT perform sparse attention, budget-constrained top-k token selection, value-conditioned routing, or within-layer adaptive iterations. The only shared surface elements are: (i) T-step iterative/looped computation in causal LMs, (ii) uptraining/distilling added attention maps onto frozen pretrained backbones using KL + output MSE, and (iii) RoPE/KV-cache mechanics at decoding time.

## summary
Hybrid Latent Attention (HLA, arXiv:2610.07940) is a KV-cache compression method for whole-stack looped language models (Ouro-1.4B and Ouro-2.6B, T=4 loops). Because looped LMs reuse the same L-layer stack T times per token, their hidden states and KV caches grow by a factor of T. HLA replaces per-loop KVs of older tokens (before a sliding window of W=128 exact-KV tokens) with two compact, head-shared linear latents accumulated from the token's hidden states across loops (a small loop-1 latent and a shared main latent for loops 2..T), which each loop's query and output projections read directly without reconstructing K/Vs (extending MLA-style matrix absorption across loops, with frequency-aligned RoPE rotation on the whole key latent). Added parameters are uptrained for 1,200 steps with pretrained weights frozen via attention KL and output MSE (plus PoSE-style shifted positions for 16K generalization), and can be further fine-tuned end-to-end via a two-pass training scheme that resolves the cross-loop sequential dependency of the main latent. On Ouro-1.4B and Ouro-2.6B in vLLM, HLA shrinks per-token cache by 10.7x, increases batch concurrency by 4.0-8.8x and peak decoding throughput by 2.5-7.4x (up to 59x faster than reconstructive LLA), retains >97% accuracy on MATH500/MMLU-Pro/BBH and 96-100% on RULER up to 16K, and matches full-cache accuracy after fine-tuning on AIME/HMMT.

## mechanism
In a looped LM with L layers applied T times (shared weights), token i at loop t has normalized input h_{i,t} in R^d, and per-head query/key/value q_{i,t}, k_{i,t}, v_{i,t} in R^{d_h} (H heads, H*d_h = d), with RoPE rotation R_i. Instead of caching 2*T*d numbers per token per layer, HLA's latent writer (Eq. 2, p. 4) stores two head-shared latents per token/layer:
  c_j = sum_{t=2}^T E_t h_{j,t} = [c_j^K; c_j^V],  c_j^K in R^{r_k}, c_j^V in R^{r_v}  (loops 2..T)
  c_j^{(1)} = E_1 h_{j,1} = [c_j^{K,1}; c_j^{V,1}],  in R^{2*r_1}                      (loop 1)
Total stored per token/layer is r_k + r_v + 2*r_1 numbers. For reading (Eq. 3, p. 4), each loop t and head h uses linear maps A_t in R^{d_h x r_k} and B_t in R^{r_v x d_h} (loop 1 uses A_1, B_1 on c_j^{(1)}) without reconstructing K/V:
  s_hat_{ij,t} = (R_tilde_i A_t^T q_{i,t})^T (R_tilde_j c_j^K) / sqrt(d_h)
where R_tilde_j rotates each latent pair of frequency f by j*theta_f once when written (m = r_k/d_h pairs per frequency, round-robin). For the most recent W tokens (i - W <= j <= i), exact K/Vs are kept in a sliding window. Both parts share a single joint softmax (Eq. 4, p. 4):
  a_{i.,t} = softmax_{j <= i}([s_hat_{ij,t} for j < i-W,  s_{ij,t} for i-W <= j <= i])
  o_{i,t} = B_t^T sum_{j < i-W} a_{ij,t} c_j^V + sum_{i-W <= j <= i} a_{ij,t} v_{j,t}.
Uptraining (Eq. 5, p. 5) initializes E_t, A_t, B_t via frequency-wise/joint PCA on 128 sequences, freezes all pretrained weights, and trains only E_t, A_t, B_t (1,000 steps <=2K with PoSE-style shifted positions + 200 steps adding 16K docs) with loss:
  L = (1/(LT)) sum_{layers, t} [ KL(a*_{i.,t} || a_hat_{i.,t}) + ||o_hat_{i,t} - o*_{i,t}||^2 / ||o*_{i,t}||^2 ].
Two-pass fine-tuning (Sec 4.2, p. 5-6) runs Pass 1 with exact attention to write main latents c_j, then Pass 2 in parallel under Eq. 4 using Pass-1 main latents (with optional gradient-free repetitions on main latents), because c_j is only complete after token j's loop T while earlier loops of later tokens read it.

## kv_handling
During prompt prefill, attention runs over exact KVs and writes each token's latents (c_j^{(1)} after loop 1, c_j after loop T). During decoding, the KV cache is NOT frozen per layer in our single-layer sense: in a looped LM, each outer loop t produces different h_{j,t} and hence different k_{j,t}, v_{j,t}. For older tokens (j < i - W), HLA replaces all T loops' KVs with two compressed, head-shared latents: c_j^{(1)} (from h_{j,1}) and c_j = sum_{t=2}^T E_t h_{j,t} (completed once token j finishes loop T and never updated afterwards). For the W=128 most recent tokens, exact per-loop rotated keys and values are kept in a sliding window cache. Keys and values are never reconstructed from latents at read time; loop-specific query/output projections read the latent directly (MLA-style absorption across loops).

## sparse_or_dense
Dense attention over all past tokens j <= i (no token-level sparsity, top-k selection, or token eviction). Older tokens (j < i - W) are attended densely via low-rank compressed latents and recent W tokens are attended densely via exact KV in a single joint softmax. Note: FlashLoop (Yang & Liu, 2026) is cited on p. 3 as taking a complementary training-free token-sparsity/sparse-attention route.

## value_conditioned_routing
No (and there is no routing). Every loop attends densely over all tokens j <= i (exact within window W, latent beyond W). In the outer looped LM, loop t+1's query q_{i,t+1} does reflect earlier loops' attention outputs o_{i,t} (and MLP/layer-stack updates), which shifts dense attention weights across loops, but it does not select or route a sparse subset of tokens based on previously read values.

## within_layer_iterations
No. Looping (T=4) runs across the entire stack of L Transformer layers (all layers share weights across outer loops t=1..T). Within a single attention layer at a given loop t, attention is standard single-round dense softmax (merging exact-window and latent parts via one joint softmax).

## experiments
Models & Config: Ouro-1.4B (L=24, d=2048, H=16, d_h=128, T=4) and Ouro-2.6B (L=48, d=2048, H=16, d_h=128, T=4). HLA sets r_k=512, r_v=512, r_1=256, W=128 (0.35B added params on 1.4B; 0.70B on 2.6B). Cache shrinks 10.7x per token: 768 -> 72 KiB/tok (1.4B), 1,536 -> 144 KiB/tok (2.6B), plus fixed window 96 / 192 MiB per sequence (9.8x less total memory at 16K).
Baselines: Full cache (original Ouro), Single-loop sharing (last loop's KV beyond W=128; 192 / 384 KiB/tok), LLA (O'Neill & Reid 2026; rank-256 per-head latent, reconstructs KVs each step; 192 / 384 KiB/tok).
Frozen-weight Uptrained Accuracy (Table 1, p. 8):
- Ouro-1.4B: RULER 4K/8K/16K: Full 89.5/85.2/77.5 vs HLA 88.7/84.2/74.4 (96.0% retained at 16K) vs LLA 87.4/82.7/71.1 vs Single-loop 19.0/10.0/7.0. MMLU-Pro: Full 48.9 vs HLA 47.7; BBH: 71.0 vs 69.4; MATH500: 75.9 vs 74.1 (>=97.5% retained on these three).
- Ouro-2.6B: RULER 4K/8K/16K: Full 92.3/86.3/82.9 vs HLA 92.2/85.0/81.5 vs LLA 92.5/85.4/81.0 vs Single-loop 71.4/64.5/52.6. MMLU-Pro: 56.0 vs 55.5; BBH: 80.1 vs 79.8; MATH500: 81.1 vs 79.4.
Two-pass Fine-tuning on Competition Math (Table 2, p. 9, 400 steps, 16 samples/prob, AIME24/AIME25/HMMT25 avg):
- Ouro-1.4B: Full 16.2% (20.6/19.8/8.1) vs HLA 16.4% (19.2/20.2/9.8).
- Ouro-2.6B: Full 27.2% (35.4/30.4/15.6) vs HLA 28.0% (35.6/31.9/16.5).
Serving on 1x 80GB A100 with vLLM (context 1K-16K + 256 gen tokens; Fig. 2, Table 8, p. 6, 21):
- Concurrent sequences: 4.4x-8.4x (1.4B), 4.0x-8.8x (2.6B) vs Full.
- Peak decoding throughput: 2.5x-4.4x (1.4B: 3,231/1,429/797/428 vs 1,305/373/192/97 tok/s), 2.5x-7.4x (2.6B: 1,278/593/327/151 vs 519/147/66/21 tok/s); 28x-59x faster than LLA (which gets 7-18% of Full). On variable-length math generation (4 GPUs): 3.8x (1.4B) and 4.3x (2.6B).
- Single-sequence latency (ms/tok): 1.4B at 1K: 13.6 (Full) vs 17.1 (HLA, 26% slower), at 16K: 49.3 (Full) vs 25.1 (HLA, ~2x faster). 2.6B at 1K: 27.0 vs 34.3, at 16K: 98.0 vs 50.0.
Ablations (Sec 5.5, App D-G): W=0 loses 8.1 pts on MATH500 and 11.5 on RULER 16K (distances 1-127 hold 26.6% of attention but 48.7% of KL). Shifted positions (with W=32) raise RULER 16K from 54.3 to 62.7.

## theory
None on adaptive access, expressivity, or sparse complexity. Contains two algebraic/operational results: (1) Appendix A (Eqs. 6-7, p. 15) shows that assigning one RoPE frequency per latent pair makes latent rotation commute with linear combinations across heads and loops, reducing initialization scores to an orthogonal projection P_f = M_f^T M_f (exact when m = (T-1)H); (2) Appendix E (p. 17) proves that under two-pass fine-tuning, ceil(m/(W+1)) parallel passes under the decoding rule reproduce sequential decoding of an m-token response exactly.

## claims_already_covered
(1) Equal-budget multi-round re-routing vs one-shot wide top-k: NOT COVERED (HLA uses dense attention over all tokens, with no top-k budget or selection). (2) Sparse multi-round >= dense multi-round at long context (denoising softmax dilution): NOT COVERED (HLA is purely dense and does not compare sparse vs dense attention). (3) Cheap re-routing via candidate pool / block summaries: NOT COVERED (no sparse indexer or candidate pool; every loop scans all compressed latents densely). (4) Theory on 'rounds of adaptive access per layer' / k-hop pointer chasing: NOT COVERED (no expressivity, complexity, or resource-tradeoff theorems; only algebraic RoPE-commutativity at initialization and a bound on parallel passes matching sequential decoding). (5) Order-agnostic backward hops vs A^k-style propagation: NOT COVERED (HLA has no sparse hops; note that in its looped LM, loop t+1 reads token j's final main latent accumulated over loops 2..T rather than doing within-layer backward hops). (6) Plug-in for DSA/NSA/MoBA/QSA & converting parallel GQA heads into chained heads with zero-init: NOT COVERED (HLA uptrains an already-looped Ouro model with PCA-initialized dense latent projections, not sparse attention or GQA head chaining).

## differentiators
1. Problem & Goal: HLA reduces the T-times-larger KV cache memory and decoding bandwidth of whole-stack looped LMs (Ouro); Read-then-Route improves retrieval/reasoning quality under a sparse remote-KV read budget B via value-conditioned adaptive routing.
2. Within-layer vs. Outer-stack Looping: HLA operates on outer loops (T=4 passes through all L Transformer layers with shared weights), performing single-shot attention per layer per loop; Read-then-Route runs T adaptive read-and-route rounds inside a single attention layer without requiring whole-block weight sharing.
3. Dense Compression vs. Sparse Selection: HLA attends densely to every past token (exact KV for last W=128 tokens, low-rank latent for all earlier tokens); Read-then-Route performs sparse top-(B/T) selection per round.
4. KV Cache State: In HLA, each loop of a looped LM produces different hidden states h_{j,t} and therefore different per-loop K/Vs (which HLA compresses into c_j^{(1)} and c_j = sum_{t=2}^T E_t h_{j,t}); in Read-then-Route, the layer's KV cache is computed once from layer input and kept frozen across rounds.
5. Training Parallelism: HLA's main latent c_j depends on token j's final loop T while earlier loops of token i > j+W read it, breaking standard parallel training and requiring two-pass fine-tuning; Read-then-Route's frozen KV cache allows all tokens to run all T rounds in parallel in a single forward pass.

## useful_for_us
1. Frozen-backbone uptraining recipe (Sec 4.1, Eq. 5): Freezing pretrained weights and distilling added attention adapters via KL(a* || a_hat) + relative L2 on attention output ||o_hat - o*||^2 / ||o*||^2, combined with PoSE-style random position chunk shifting during short-context (2K) training to generalize to 16K contexts cheaply (Sec 5.5, App F).
2. Hybrid exact-window + remote attention merged via log-sum-exp in a single joint softmax (Eq. 4, App I): a clean serving/algorithmic pattern if we pair a local dense window W with remote multi-round sparse hops, supported by their finding that local tokens (distances 1-127) account for disproportionate approximation error.
3. Train/decode parallelism insight (Sec 4.2, App E): Highlights why reading future-loop states of prior tokens breaks training parallelism; our design avoids this hazard completely because the layer's KV cache is computed once from layer input and frozen across within-layer rounds.
4. Evaluation & serving details (Sec 5.1, App H): Note their RULER finding that Ouro models emit reasoning before answering on SQuAD/HotpotQA under default 32-token limits, requiring chat-template wrapping + 2,048 tokens; useful benchmark suite (RULER 4K/8K/16K, MATH500, MMLU-Pro, BBH, AIME24/25, HMMT25) and vLLM paged-cache serving metrics.

## papers_to_follow_up
- Scaling latent reasoning via looped language models (Zhu et al., 2025, arXiv:2510.25741)
- Looped latent attention: Cross-loop KV compression for looped transformers (O'Neill & Reid, 2026, arXiv:2607.15456)
- FlashLoop: Fast and memory-efficient looped transformers via lazy updates (Yang & Liu, 2026, arXiv:2609.29812)
- Scaling up test-time compute with latent reasoning: A recurrent depth approach (Geiping et al., 2025, arXiv:2502.05171)
- TransMLA: Multi-head latent attention is all you need (Meng et al., 2025, arXiv:2502.07864)
- PoSE: Efficient context window extension of LLMs via positional skip-wise training (Zhu et al., 2024)

## quotes
> "Looped language models apply the same stack of layers T times to each token, which deepens the model without adding parameters but multiplies its key–value (KV) cache by T." (page 1)

> "We propose Hybrid Latent Attention (HLA), which keeps exact keys and values within a sliding window of W recent tokens and stores each older token as a compact latent that the query of each loop reads directly, without reconstructing keys and values." (page 1)

> "FlashLoop [Yang and Liu, 2026] takes a training-free route through token sparsity, sparse attention and residual quantization, which is complementary in principle to a lower-dimensional latent." (page 3)

> "For each layer, HLA stores two latents per token. The main latent accumulates a linear map of the hidden state at every loop after the first, and the loop-1 latent is a linear map of the first hidden state ... All heads of a layer share these latents. The main latent is complete once token j has finished its last loop, and it is never updated afterwards." (page 4)

> "HLA keeps the exact keys and values of the W most recent tokens and reads the latent only for tokens further back. Token i at loop t forms one score vector from the latent scores ˆsij,t of tokens j < i −W and the exact scores sij,t of tokens i −W ≤j ≤i, normalizes it with a single softmax, and combines the two kinds of values" (page 4)

> "HLA adds the maps Et, At and Bt to a pretrained model, 0.35B parameters for Ouro-1.4B and 0.70B for Ouro-2.6B, and uptraining trains only these maps with the pretrained weights frozen." (page 5)
