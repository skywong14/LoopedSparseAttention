# Scalable-Softmax Is Superior for Attention  (`ssmax`, arXiv 2501.19399)

**Overlap:** low — Zero architectural/mechanistic overlap: SSMax is single-pass dense attention with input-length-dependent query scaling (q_n -> (s log n) q_n), with no sparsity, no within-layer iterations, and no value-conditioned routing. Overlap is rated 'low' solely because SSMax diagnoses and mitigates "attention fading" (softmax dilution as context size n grows), which is the same phenomenon referenced in our Claim (2) ("top-k denoises softmax dilution")—offering a competing/complementary dense-attention fix for dilution.

## summary
Nakanishi (2025) identifies "attention fading" in Transformer attention: because Softmax's denominator grows with context length n while its numerator does not, attention distributions flatten at long contexts, impairing length generalization and key-token retrieval. To fix this, the paper proposes Scalable-Softmax (SSMax), which replaces exp(z_i) with n^(s * z_i) = exp((s * log n) * z_i) where s is a per-layer, per-head learnable scalar—equivalent to simply multiplying each query vector q_n by s * log n before standard Softmax. In 162M-parameter Llama-2-style models pretrained at context length 1024 on SlimPajama (~419B tokens) and tested zero-shot with RoPE theta scaled 50x to 500,000, SSMax lowers pretraining loss, preserves low per-position test loss and Needle-In-A-Haystack retrieval accuracy up to ~10x the training length (~10k tokens), and concentrates attention mass on needle tokens, outperforming standard Softmax as well as variants with an added bias term, fixed s=1, or mid-/post-training SSMax substitution.

## mechanism
Replaces Softmax in attention with Scalable-Softmax (SSMax). Given logit vector z = (z_1, ..., z_n) of length n (where n is the context size up to the current token), standard Softmax maps z_i -> exp(z_i) / sum_{j=1}^n exp(z_j). Motivated by an empirical fit p_n ≈ a_1 * log n + a_2 (Sec 2.1), SSMax maps z_i -> n^(s * z_i) / sum_{j=1}^n n^(s * z_j) = exp((s * log n) * z_i) / sum_{j=1}^n exp((s * log n) * z_j), where s is a scalar scaling parameter learned independently per layer and head (Eq. 2). An alternative with a learnable bias parameter b, z_i -> exp((s * log n + b) * z_i) / sum_{j=1}^n exp((s * log n + b) * z_j) (Eq. 4), improves training loss slightly more but hurts length generalization. In Transformer attention (Eq. 11), a_n = SSMax(q_n K_{1:n}^T / sqrt(d)) = Softmax((s * log n) * q_n K_{1:n}^T / sqrt(d)), which reduces to multiplying the query vector q_n by s * log n before standard Softmax.

## kv_handling
Standard dense causal KV sequence K_{1:n}; not stated to use GQA, MQA, eviction, compression, or sparsity (12-layer, 12-head standard MHA, and the paper explicitly states sparse attention mechanisms were not employed).

## sparse_or_dense
Dense attention only (explicitly states on p. 3 that sparse attention mechanisms were not employed and on p. 4 describes standard dense attention without sparse variants).

## value_conditioned_routing
No. Attention weights depend solely on scaled query-key dot products (s * log n * q_n K_{1:n}^T / sqrt(d)); there is no token selection/routing and values V never influence which tokens are attended to.

## within_layer_iterations
None (single-pass attention computation per layer).

## experiments
Model: 162M-parameter Llama-2-style causal Transformer (12 layers, 12 attention heads, hidden size 768, feedforward size 2048, vocab 50,257 with GPT-2 tokenizer, RoPE theta=10,000, RMSNorm, SwiGLU, no projection bias). Pretraining: SlimPajama, sequence length N=1024, batch size 2048 (~2.1M tokens/step), 200,000 steps (~419B tokens), AdamW (lr=6e-4 constant, 1000 warmup steps, bfloat16). Variants: (a) Softmax baseline; (b) SSMax (per-layer/head learnable s, +144 params); (c) SSMax without scaling (s=1); (d) SSMax with bias (s, b per layer/head, +288 params); (e) Softmax replaced by SSMax post-pretraining (s initialized to 1024 / sum_{n=1}^{1024} log n ≈ 0.168); (f) switched at 175k steps then trained 25k more steps. Baselines: only standard Softmax (a) and internal ablations (c)-(f); no external sparse-attention or Differential Transformer baselines evaluated. Key results: (1) Pretraining loss (Sec 3.1): all SSMax variants achieve lower training loss than (a) (e.g., (b) ~0.008 lower; (d) lowest; (c) similar to (b)). (2) Length generalization (Sec 3.2): RoPE theta raised 50x to 500,000 without further training, evaluated on 100,000 SlimPajama sequences up to length 20,000 (~20x training length); (b) and (c) maintain low per-position test loss up to ~10x training length while (a) degrades severely even at short contexts; (d) is intermediate; (e) degrades at short contexts; (f) is close to (b). (Exact loss curves plotted in Fig. 5, not tabulated.) (3) Needle-In-A-Haystack (Sec 3.3): SFT on 86,820 SQuAD 2.0 examples (10 epochs, N=1024), then RoPE theta=500,000 with no further training; 7-digit city magic number at 5 depths (10%, 30%, 50%, 70%, 90%), 1000 samples per depth-length combo, greedy decoding; (b) maintains high accuracy up to ~10x training length (~10k tokens) while (a) fails beyond short contexts, and (c)-(f) fall below (b) (heatmaps in Fig. 6, exact accuracy numbers not tabulated). (4) Attention allocation / "needle score" (Sec 3.4): at context size 8000 (100 trials, RoPE theta=500,000), (b) achieves the highest attention mass on the 7-digit answer span and succeeds, whereas (a) has needle scores near zero and fails.

## theory
No formal theorems. Section 2.2 gives algebraic bounds on the maximum output entry for vector z = (z_1, ..., z_n) with z_max > z_2nd >= z_min: (1) For Softmax (Eq. 6): exp(z_max) / sum_j exp(z_j) <= 1 / ((n - 1) * exp(z_min - z_max) + 1), which approaches 0 as n -> infinity. (2) For SSMax with s > 0 (Eq. 8-9; for s < 0 substitute s -> -s, z -> -z): 1 / ((n - 1) * n^(-s(z_max - z_2nd)) + 1) <= n^(s z_max) / sum_j n^(s z_j) <= 1 / ((n - 1) * n^(-s(z_max - z_min)) + 1). Consequently, as n grows, if z_max - z_2nd > 1/s the maximum entry approaches 1 (focusing on the top element), whereas if z_max - z_min < 1/s it approaches 0 (distributing attention).

## claims_already_covered
(1) Not covered: no sparse attention, no KV read budget, and no multi-round re-routing. (2) Tangentially related in motivation only: SSMax diagnoses softmax dilution ("attention fading") as context length grows and shows standard dense Softmax fails on long-context loss and Needle-In-A-Haystack; however, it addresses dilution within dense single-pass attention via logit scaling (s * log n) and never tests sparse attention, multi-round attention, or the 2x2 {dense, sparse} x {1, 2 rounds} interaction. (3) Not covered: no indexer or candidate re-ranking. (4) Not covered: no adaptive access rounds or k-hop pointer chasing theory; only algebraic bounds on the max Softmax/SSMax entry as n grows. (5) Not covered: standard single-pass causal attention. (6) Not covered: only replaces Softmax with SSMax during/after pretraining in dense MHA, with no sparse attention plug-in or GQA-to-chained-heads conversion.

## differentiators
Read-then-Route modifies WHICH tokens are read across T adaptive sparse rounds within a layer via value-conditioned query updates (q_{t+1} = q + W_t o_t) under a fixed remote KV budget B, whereas SSMax leaves dense attention topology untouched and merely multiplies the query vector q_n by the scalar s * log n in a single pass. SSMax has no sparsity, no within-layer iterations, no value-conditioned routing, no indexer/candidate pool, and no GQA head chaining.

## useful_for_us
1. Essential dense-attention control for Claim (2): since Claim (2) argues sparse multi-round beats dense multi-round at long context because top-k denoises softmax dilution, we should test Dense+SSMax (1- and 2-round) alongside standard Dense Softmax to prove sparse multi-round still helps even when softmax temperature is scaled by s * log n (and we can also test combining SSMax with sparse attention). 2. Diagnostic metric: the "needle score" (Sec 3.4: sum of attention mass allocated to the target answer span when generating the first answer token) is a clean way to visualize/quantify softmax dilution vs. sparse denoising. 3. Post-hoc substitution recipe: Sec 3 (variants e & f) provides a simple initialization heuristic s = N / sum_{n=1}^N log n when retrofitting pretrained models without changing architecture, plus zero-shot RoPE theta 50x scaling for length generalization evaluation.

## papers_to_follow_up
- Differential transformer (Ye et al., 2024, arXiv:2410.05258)
- Efficient content-based sparse attention with routing transformers (Roy et al., 2021)
- Adaptive attention span in transformers (Sukhbaatar et al., 2019)
- Scaling laws of RoPE-based extrapolation (Liu et al., 2024b)
- Length generalization of causal transformers without position encoding (Wang et al., 2024, arXiv:2404.12224)

## quotes
> (p. 2) "As the input vector size grows, the resulting probability distribution becomes increasingly flat. In this paper, we refer to this phenomenon as attention fading, which we hypothesize reduces the model’s ability to focus on key tokens in the context, thereby limiting length generalization."

> (p. 3) "Since sparse attention mechanisms were not employed in this study, n corresponds to the context size."

> (p. 4) "For simplicity, we describe the standard dense attention mechanism without sparse attention variants."

> (p. 4) "As shown in Equation (11), replacing Softmax with SSMax simply requires multiplying the query vector qn by s log n. This simplicity ensures that SSMax can be seamlessly integrated into existing architectures with minimal modifications."

> (p. 6) "In contrast, SSMax models (b) and (c) maintain lower test loss across long contexts, demonstrating improved generalization to sequence lengths up to approximately 10 times the training sequence length."

> (p. 7) "For models where Softmax was replaced with SSMax after or during pretraining (e) or (f), (e) achieves a substantial improvement over (a) but still performs noticeably worse than (b), suggesting limited adaptability when switching post-training. While (f) slightly outperforms (e), it remains significantly behind (b), highlighting the advantage of training with SSMax from the start rather than switching later."
