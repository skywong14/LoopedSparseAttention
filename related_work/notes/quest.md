# Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference  (`quest`, arXiv 2406.10774)

**Overlap:** low — Quest is a single-shot (T=1), training-free, query-only KV page selection algorithm for decode-time acceleration. Its overlap with Read-then-Route is limited to (1) operating over a retained, frozen KV cache via dynamic query-aware top-K selection rather than permanent eviction, and (2) using cheap block/page-level key summaries (element-wise min/max keys) to estimate criticality in 1/S scan cost. It has zero overlap with value-conditioned re-routing, multi-round budget splitting, learned residual query updates (q + W_t o_t), denoising over dense attention, or multi-hop theory.

## summary
Quest (Tang et al., ICML 2024) is a training-free, query-aware KV cache selection algorithm for accelerating long-context LLM decoding without evicting KV entries. Observing that token criticality changes dynamically with each query vector, Quest partitions the retained KV cache into fixed-size pages (e.g., S=16 tokens) and tracks element-wise minimum and maximum Key vectors as per-page metadata. During decoding (on all layers after the first two, which exhibit low sparsity and stay dense), Quest estimates an upper bound on each page's attention score via sum_i max(q_i * m_i, q_i * M_i), selects the Top-K pages, and loads only those pages to compute sparse self-attention via FlashInfer/PagedAttention. On LongChat-7b-v1.5-32k and Yarn-Llama-2-7b-128k, Quest matches full-cache perplexity on PG19 (32K, budget 4096), achieves 99-100% passkey retrieval at 10K (budget >=64) and 96-100% at 100K (budget >=1024), outperforms eviction baselines (H2O, TOVA, StreamingLLM) across six LongBench tasks, and delivers up to 7.03x self-attention speedup and 2.23x end-to-end 4-bit decode speedup at 32K context (budget 2048).

## mechanism
Training-free, two-stage inference-time KV cache page selection during autoregressive decoding (applied to Transformer layers after the first two, which remain dense):
1. Metadata maintenance (Algorithm 1, p. 5): KV cache is stored in pages of size S tokens (e.g., S = 16). As keys k are inserted into a page, Quest maintains element-wise minimal and maximal key vectors per page:
   M_i = max(M_i, k_i),  m_i = min(m_i, k_i)  for i = 1..dim.
2. Stage 1 — Page criticality estimation (Sec. 3.4, p. 4; Algorithm 1, p. 5): Given current decode query q, compute an upper bound on the dot product q . k over any key k in each page:
   U_i = max(q_i * m_i, q_i * M_i),
   score = sum_{i=1}^{dim} U_i.
   Select the Top-K highest-scoring pages (token budget B = K * S).
3. Stage 2 — Approximate sparse attention (Sec. 3.4, p. 4; Sec. 3.1, p. 3): Load only the Top-K KV pages (via PagedAttention / FlashInfer) and compute standard softmax attention sum_j a_j * V_j over the tokens in those K pages, where a = softmax(q . K_selected).
Memory load ratio (Sec. 3.5, p. 5): For vector size M bytes, context length L, page size S, and K selected pages, Quest loads 2*M*L/S (metadata) + 2*M*K*S (Top-K KV) out of 2*M*L bytes, reducing memory movement to fraction 1/S + K*S/L = 1/(Page Size) + K/(Page Num).

## kv_handling
Full KV cache is computed normally (full attention during prefill; token-by-token append during decode) and retained in full without eviction. It is partitioned into pages of S KV pairs (e.g., S = 16). Per-page metadata vectors (element-wise min Key m and max Key M) are maintained incrementally on token insertion (Algorithm 1, p. 5). At decode time on layers >= 2, only the page metadata (2*M*L/S bytes) and the selected Top-K pages (2*M*K*S bytes) are loaded for sparse attention; the first two layers retain dense full-cache attention because their query-aware sparsity is <10% (Fig. 3, p. 3-4).

## sparse_or_dense
Sparse (decode-time query-aware Top-K page sparse attention on layers >= 2; prefill and the first two Transformer layers use dense full-cache attention).

## value_conditioned_routing
no — Page criticality estimation (Stage 1) uses only the current decode query vector q and the per-page Key min/max vectors (m, M). Retrieved Value vectors V are only read in Stage 2 after Top-K page selection is finalized and never condition any routing decision.

## within_layer_iterations
1 (single-shot two-stage pass per decode step: Stage 1 scores all pages and picks Top-K pages once; Stage 2 loads those Top-K pages and computes sparse softmax attention once, with no iterative re-routing or query updates inside a layer).

## experiments
Models: LongChat-v1.5-7b-32k and Yarn-Llama-2-7b-128k for accuracy; Llama2-7B config on RTX 4090 (CUDA 12.2) and Ada 6000 for kernel and end-to-end latency.
Context lengths: up to 32K (PG19 and latency benchmarks), 10K (LongChat passkey), 100K (Yarn-Llama-2 passkey), and ~5.8K-24.7K average lengths on LongBench.
Tasks & Baselines: Compared against Full KV cache (FlashAttention/FlashInfer) and eviction baselines H2O, TOVA, StreamingLLM (all baselines and Quest keep full cache in the first 2 layers).
Key numbers:
- PG19 perplexity (0-32K tokens, budget 4096 = ~1/8 of 32K, Fig. 6, p. 6): Quest closely matches full-cache baseline (~6.8-6.9 at 30K-32K), outperforming H2O* and TOVA*.
- Passkey retrieval (Table 1, p. 5): At 10K (LongChat-7b-v1.5-32k), Quest achieves 65% (budget 32), 99% (64, 128, 256), 100% (512), vs H2O (0-3%), TOVA (0-8%), StreamingLLM (1-5%). At 100K (Yarn-Llama-2-7b-128k), Quest achieves 88% (256), 92% (512), 96% (1024), 100% (2048, 4096), vs H2O (2-4%), TOVA (2-10%), StreamingLLM (1-4%).
- LongBench (6 datasets with simulated token-by-token question decoding, budgets 256-4096, Fig. 7, p. 7 & Sec. 4.2.3, p. 6): Quest outperforms all baselines across all datasets and budgets; reaches comparable accuracy to full cache around 1K budget on most datasets and achieves lossless accuracy with overall KV cache sparsity (including dense first 2 layers) of 1/6 (Qasper), 1/6 (HotpotQA), 1/5 (GovReport), 1/10 (TriviaQA), 1/5 (NarrativeQA), 1/6 (MultifieldQA). On NarrativeQA (~24K avg), Quest needs 5K budget vs 14K for TOVA (p. 8).
- Efficiency (Sec. 4.3, pp. 7-9): At 32K context, budget 2048, page size 16: 7.03x self-attention speedup vs FlashInfer (Top-K kernel 5-10 us for <=128K); 1.74x E2E decode speedup with FP16 weights and 2.23x with 4-bit (AWQ) weights; up to 3.82x (GovReport) and 4.54x (TriviaQA) self-attention speedup over TOVA at equal lossless accuracy.

## theory
None (no formal theorems; provides an analytical upper-bound proof sketch U_i = max(q_i * m_i, q_i * M_i) >= q_i * k_i in Sec. 3.4, p. 4, and an I/O memory-movement formula 1/S + K*S/L in Sec. 3.5, p. 5).

## claims_already_covered
(1) Multi-round re-routing vs one-shot wide top-k at equal KV budget: Not covered; Quest only performs single-round top-K page selection.
(2) Sparse multi-round >= dense multi-round at long context (denoising softmax dilution): Not covered; Quest is single-round and aims to match (not beat) dense full-cache accuracy.
(3) Cheap re-routing via block summaries / pool re-ranking: Partially covered in spirit for single-shot selection — Quest introduces per-page element-wise min/max Key summaries (1/S scan overhead) to avoid scanning all full keys (Sec. 3.4-3.5, pp. 4-5), though it only evaluates them once per decode step with the single initial query.
(4) Theory of "rounds of adaptive access per layer" / k-hop pointer chasing: Not covered (no theory, no multi-round access).
(5) Order-agnostic hops initiated from current position reading backwards: Not covered (single-shot attention only).
(6) Plug-in for DSA/NSA/MoBA/QSA & converting parallel GQA heads into chained heads: Not covered (Quest is training-free and has no learned W_t or chained GQA heads; rather, Quest itself is a candidate substrate/baseline for our plug-in).

## differentiators
1. Single-shot (T=1) vs multi-round (T>1): Quest selects top-K pages once per layer per decode step and cannot perform multi-hop retrieval within a layer where a later hop depends on information read in an earlier hop.
2. Query-only vs value-conditioned routing: Quest scores pages solely from the initial query q and key min/max bounds (m, M); retrieved values V never influence which pages are fetched.
3. Training-free inference optimization vs trainable/fine-tuned residual query update: Quest requires no weights (no zero-initialized W_t o_t updates or GQA head chaining), skips the first two layers, and targets matching full dense attention rather than outperforming one-shot top-K or dense attention via denoising.

## useful_for_us
1. Cheap block-summary indexer for Claim (3): Quest's per-page (min K, max K) upper bound sum_i max(q_i*m_i, q_i*M_i) reduces key-scan memory traffic by 1/S (e.g. 1/16) with negligible Top-K overhead (5-10 us via RAFT up to 128K), making it directly reusable across multiple rounds q_1, q_2, ... without re-reading the full KV cache.
2. Direct plug-in & equal-budget baseline for Claims (1) and (6): Compare one-shot Quest (budget B = K*S pages) against 2-round Quest (B/2 + B/2 with q_2 = q + W_1 o_1), and consider keeping the first two layers dense as Quest does (Sec. 3.4, p. 4).
3. Benchmarks & evaluation protocol: Passkey retrieval (10K on LongChat-7b-32k, 100K on Yarn-Llama-2-7b-128k) and LongBench 6 tasks (especially HotpotQA multi-hop QA, where Quest required the largest budget for lossless accuracy; plus NarrativeQA, Qasper, TriviaQA, GovReport, MultifieldQA) with FlashAttention prefill on context followed by simulated token-by-token decoding of the question.

## papers_to_follow_up
- SparQ Attention: Bandwidth-Efficient LLM Inference (Ribar et al., 2023)
- Transformers are Multi-State RNNs (Oren et al., 2024, arXiv:2401.06104)
- H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models (Zhang et al., 2023b)
- Model Tells You What to Discard: Adaptive KV Cache Compression for LLMs (Ge et al., 2024)

## quotes
> "Therefore, we propose Quest, which retains all of the KV cache and selects part of the KV cache based on the current query to accelerate long-context self-attention without accuracy degradation." (page 2)

> "The upper bound of the attention weights can be calculated by the channel-wise minimal values (mi) and maximal values (Mi) of Key vectors. Given a Q vector, Quest calculates the maximum possible value of the channel i by taking Ui = max(Qimi, QiMi). Note that Ui is always greater than any product of Qi with the Key value Ki for all tokens in this page regardless of the sign of Qi. Therefore, when we add up Ui, we get the upper bound of attention weights across all Key vectors on this page." (page 4)

> "Due to the low sparsity ratio for the first two layers (as shown in Fig. 3), we only apply Quest and all baselines on later layers to better preserve model accuracy." (page 4)

> "During criticality estimation, Quest will load maximal and minimal vectors of each page, which is approximately 2M ∗L/S bytes. Additionally, Quest performs normal self-attention for top K pages, which is 2M ∗K ∗S bytes." (page 5)

> "However, Quest does not discard KV cache but instead uses a query-aware approach to identify critical tokens. As shown in Tab. 1, Quest can achieve perfect accuracy with a minimal budget both on 10k and 100k sequence length tests." (page 6)

> "At sequence length 32K and token budget 2048, Quest boosts inference speed by 1.74× with FP16 weights and 2.23× with 4-bit quantized weight." (page 8)
