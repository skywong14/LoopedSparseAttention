# BeNice! Closing Looping's Inference-Memory Gap via KV-Sharing  (`benice`, arXiv 2610.31633)

**Overlap:** low — The overlap is low and mostly conceptual at a high level: both works perform T iterative steps of attention/refinement while maintaining only a single KV cache instead of T separate caches. However, the settings, architectures, and mechanisms are orthogonal. BeNice! solves a memory-growth problem in multi-layer weight-tied looped Transformers using dense causal attention (MHA/MLA/KDA), where KV-sharing collapses T per-recurrence caches into the final recurrence's cache and requires stochastic depth + auxiliary post-training to fix a token-independent first-layer basis shift. In contrast, Read-then-Route operates inside a single sparse-attention layer of a standard (non-looped) LM, freezes the layer's KV cache from the layer input (avoiding recurrence-to-recurrence KV mismatch altogether), splits a sparse remote-KV read budget B across T rounds, and updates the query from read values (q_{t+1} = q + W_t o_t) to perform value-conditioned adaptive token selection.

## summary
BeNice! investigates why looped/recurrent-depth language models (such as Parcae and Huginn) inconsistently support KV-sharing—reusing only the final recurrence's KV cache across all earlier recurrences so inference KV memory stays constant in recurrence depth T. The authors show that (1) stochastic-depth pretraining induces contractive residual dynamics toward a fixed point, driving KV caches across recurrences toward a common limit (unlike static-depth or ACT training), and (2) remaining KV-sharing failures in larger stochastic-depth models (e.g., Parcae 770M and 1.3B) stem from a low-rank, token-independent basis shift in the first layer of the first recurrence that pushes the loop to a wrong fixed point. To resolve this, they propose a two-stage approach combining stochastic-depth pretraining with BeNice! post-training, which adds an auxiliary cross-entropy loss feeding the final-recurrence KV cache into the first recurrence. Across 140M-1.3B Parcae models (MHA, MLA, KDA) and KV quantization (FP8/MXFP8/NVFP4/MXFP4), BeNice! enables near-lossless KV-sharing while matching unshared quality, and reduces HBM usage by 66.2% (increasing throughput up to 23.6% and cutting p90 TTFT by up to 83.6% in simulated Mooncake serving traces).

## mechanism
For middle-looped models with prelude P, recurrent block R, and coda C: e = P(s), h_{t+1} = R(h_t, e) = R_block(A * h_t + B * e) for t = 0..T-1 (with spectral radius rho(A) < 1), p = C(h_T).
Stage 1 (Stochastic-Depth Pretraining): Sample per-sequence depth T ~ Lambda(mu_rec) (truncated Poisson, mu_rec = 8) with truncated backpropagation depth mu_bwd = floor(mu_rec / 2) = 4, inducing contractive residual dynamics so h_t -> h_hat and k^(l)_t, v^(l)_t -> k_hat^(l), v_hat^(l).
Stage 2 (BeNice! Post-Training): Let p_theta^(T) be the standard T-recurrence predictor and p_theta^(1<-T) be a hybrid predictor using first-recurrence queries and residuals with the final-recurrence KV-cache. Optimize:
L_BeNice! = CE(y, p_theta^(T)) + gamma * CE(y, p_theta^(1<-T))
(optimal gamma = 0.01 for full finetuning, gamma = 0.06 for rank-8 LoRA BeNice!† on first-layer K/V weights of R).
At inference, apply projection Pi_shared({K^(t)_l, V^(t)_l}_{t=1}^T) := {K^(T)_l, V^(T)_l}_{t=1}^T for all l in R. Extended to MLA via c^KV_T = W^KV h_T, k^RoPE_T = RoPE(W^RoPE h_T), and to KDA via sharing final-recurrence state S_{T,i} where S_{t,i} = (I - beta_{t,i} k_{t,i} k_{t,i}^T) Diag(alpha_{t,i}) S_{t,i-1} + beta_{t,i} k_{t,i} v_{t,i}^T. Also analyzes Naive Patching: adding mean projected error a_bar = ((1/N) * 1^T * delta * B_8) B_8^T (from SVD rank-8 subspace B_8 of delta = a_unshared - a_shared) to first-layer first-recurrence attention output.

## kv_handling
Under unshared looped inference, each recurrence t in 1..T stores an independent KV cache per layer l in R, so KV memory scales linearly with T. Under KV-sharing (BeNice!), only the final recurrence's cache (K^(T)_l, V^(T)_l) (or MLA latent c^KV_T, k^RoPE_T; or KDA hidden state S_{T,i}) is kept in memory and broadcast to all prior recurrences t = 1..T. During token-by-token evaluation/decoding, each token still completes all T recurrences so its final-recurrence K^(T)_l, V^(T)_l can be written into the shared cache slot before subsequent tokens attend to it (preventing parallel single-pass sequence prefill over the shared cache). During BeNice! post-training, the auxiliary loss term specifically feeds the final-recurrence KV cache into the first recurrence.

## sparse_or_dense
Dense. Uses causal full self-attention with QK-Norm and RoPE (MHA), causal Multi-Latent Attention (MLA), and causal Kimi Delta Attention (KDA, linear recurrent state). No sparse attention, no top-k token selection, and no block/indexer routing.

## value_conditioned_routing
Partly (only implicitly via dense multi-recurrence state refinement, not via sparse routing). Every recurrence t computes dense causal attention over all prefix tokens in s_{<i}; there is no selection of which KV tokens to read. However, because h_{t+1} = R(h_t, e) incorporates the dense attention output (weighted sum of values) from recurrence t, queries q_{t+1} and attention distributions A_{t+1} in subsequent recurrences depend on values read in earlier recurrences.

## within_layer_iterations
No. Looping occurs at the multi-layer recurrent block level (R contains 2, 4, 6, or 8 full Transformer layers looped T times, e.g., mu_rec = 8), not as multiple query/read iterations inside a single attention layer with frozen KV.

## experiments
Models & scales: Newly pretrained Parcae-style middle-looped models at 140M (2/2/2 layers in P/R/C, d=768, 6 heads), 370M (4/4/4, d=1024, 8 heads), 770M (6/6/6, d=1280, 10 heads), and 1.3B (8/8/8, d=1536, 12 heads) trained on >100B ClimbMix tokens (1:80 param-to-token ratio; 1:7 for stochastic vs static ablation) with mu_rec=8, mu_bwd=4; plus public checkpoints Parcae 140M-1.3B, Huginn 3.5B (32 recurrences), and Ouro 1.4B/2.6B (ACT). Sequence mixers tested: MHA w/ QK-Norm, MLA (KV LoRA rank 512), and KDA. Context length: 2,048 during pretraining, finetuning (140M ClimbMix or FineWeb-Edu tokens; 65M for LoRA BeNice!†), and perplexity/CORE evals.
Tasks: ClimbMix and FineWeb-Edu validation PPL, LAMBADA BPB, CORE (22 tasks), and CORE-Extended (46 tasks). Serving simulation: SGLang memory profiling on Parcae 1.3B (bs=64, ctx=2048) and Mooncake trace replay via AIPerf on a looped proxy of GLM 4.7-FP8.
Baselines: Unshared (T separate KV caches), Shared without BeNice!, Standard finetuning (no auxiliary loss), Naive Patching (mean error-subspace correction), and BeNice!† (rank-8 LoRA on first-layer K/V only, 41K-49K params).
Key numbers:
- Released Parcae 1.3B shared vs unshared (Table 1): Lambada BPB 0.601 -> 2.281, Core 28.76 -> 21.37 (-7.40). Ouro 2.6B (ACT): Core 59.78 -> 26.58 (-33.20).
- New Parcae + BeNice! (Table 4): improves shared Core by up to +8.35 pts (370M: 15.16 -> 23.51) and shared Core-Ext by up to +4.56 pts (370M: 9.68 -> 14.24); at 1.3B, BeNice! gets 37.40 unshared / 37.43 shared Core (+0.04).
- Released Parcae 770M & 1.3B Finetuning (Table 5 & 11): on 770M FineWeb-Edu Val PPL, Standard FT gets 11.86 unshared / 21.61 shared (+9.75), whereas BeNice! gets 11.85 unshared / 11.86 shared (+0.01, -45.2% shared PPL). On 1.3B, BeNice! gets 10.79 / 10.78 and BeNice!† (LoRA) gets 10.81 / 10.81.
- Sequence mixers & quantization (Sec 5.2): MLA fails KV-sharing at scale (770M PPL 9.75 -> 4894) and is recovered by BeNice! (-0.09 Core, -0.04 Core-Ext avg across mixers); KDA has KV-sharing out-of-the-box (770M PPL 10.13 -> 10.16). Across FP8/MXFP8/NVFP4/MXFP4, KV-sharing changes Core by -0.02 and Core-Ext by +0.06 on average (+0.67% ClimbMix PPL, <=0.53% interaction).
- Serving simulation (Sec 5.3): Parcae 1.3B HBM drops 66.2% (63.82 GB -> 21.60 GB; 3.33x token capacity at mu_rec=8, 6x at mu_rec=16). On Mooncake traces at 2 req/s, cache-hit rate rises +8.1 percentage points (+31.4% relative), throughput rises up to +23.6%, and p90 TTFT drops 83.6% (139.2 s -> 23.2 s).

## theory
Theorem 1 (page 24): "Let R : R^d -> R^d be kappa-Lipschitz with kappa < 1, and for each layer l in R let phi_K^(l), phi_V^(l) : R^d -> R^{d_h} be L^(l)-Lipschitz. Let h_{t+1} = R(h_t), k_t^(l) = phi_K^(l)(h_t), v_t^(l) = phi_V^(l)(h_t). Then R has a unique fixed point h_hat, and for every t <= T, ||k_t^(l) - k_T^(l)||, ||v_t^(l) - v_T^(l)|| <= (L^(l) / (1 - kappa)) * ||h_{t+1} - h_t||, with k_t^(l) -> k_hat^(l) := phi_K^(l)(h_hat) and v_t^(l) -> v_hat^(l) := phi_V^(l)(h_hat) as t -> infinity." (Proved via triangle inequality + geometric sum + Banach's fixed-point theorem.) No sparse attention, multi-hop retrieval, or adaptive access complexity theory.

## claims_already_covered
None of claims (1)-(6) are covered. Specifically: (1) equal-budget multi-round sparse top-(B/T) re-routing vs one-shot wide top-k or pre-select-once is not studied (dense attention only, no read budget); (2) sparse vs dense multi-round at long context is not studied (dense attention only; pretraining/eval context length is 2,048); (3) cheap re-routing / candidate pool re-ranking is not studied (no indexer or sparse selection); (4) theory of adaptive access rounds per layer / k-hop pointer chasing is not covered (Theorem 1 only proves contraction of R implies convergence of K, V across recurrences); (5) order-agnostic backward hops vs A^k propagation is not studied; (6) plug-ins for DSA/NSA/MoBA/QSA and converting parallel GQA heads into chained heads in Qwen3.5 are not studied (tests MHA, MLA, and KDA on Parcae, plus a looped proxy of GLM 4.7-FP8 for serving simulation).

## differentiators
1) Architecture & scope: BeNice! operates on multi-layer middle-looped Transformer blocks R (2-8 layers looped T=8 times) with weight sharing across recurrences; Read-then-Route operates inside a single sparse-attention layer with no requirement for weight sharing or whole-block looping.
2) KV source & computation: BeNice! still computes K, V (or MLA latents / KDA state) across all T recurrences at decode/prefill and discards t < T caches to retain only the final-recurrence cache (K^(T)_l, V^(T)_l), meaning prefix evaluation is sequential token-by-token (O(T|s|^2)) because early recurrences of later tokens read final-recurrence KVs of earlier tokens; Read-then-Route computes the layer KV cache once from the layer input and keeps it frozen across rounds, avoiding recurrence-to-recurrence KV drift/mismatch and preserving standard parallel prefill.
3) Sparsity & routing: BeNice! uses dense causal attention (or dense MLA/KDA) with no token/block selection, no remote-KV read budget B, and no value-conditioned routing of which tokens to fetch next; Read-then-Route splits a sparse remote KV budget B into T adaptive top-(B/T) rounds where values read in round t drive q_{t+1} = q + W_t o_t to select different tokens in round t+1.
4) Optimization target: BeNice! trains models to tolerate cross-recurrence KV substitution (first recurrence reading final-recurrence KV via an auxiliary CE loss), whereas Read-then-Route uses zero-initialized query-update projections W_t inside a sparse attention layer to enable multi-hop value-conditioned retrieval.

## useful_for_us
1) Related-work framing & contrast: BeNice! provides a clear contrast for why computing KV once from layer input and keeping it frozen avoids the O(T|s|^2) sequential prefix-population bottleneck and first-recurrence basis shift that affect final-recurrence KV-sharing in looped models.
2) Diagnostic tools: measuring relative step-to-step attention pattern change ||A_t - A_{t-1}||_F / ||A_{t-1}||_F across rounds/steps (Eq. 13) and SVD error-subspace analysis of residual/output deltas between single-round and multi-round runs (Section E).
3) Low-parameter adaptation insight: LoRA (BeNice!†, rank-8 adapters on K/V projections of a single targeted layer) or small zero-initialized updates suffice to align multi-step queries/outputs without full retraining.
4) Serving evaluation methodology: SGLang HBM breakdown + AIPerf replay of Mooncake traces (measuring cache-hit rate, throughput, and p90 TTFT under fixed KV-memory budgets).
5) Orthogonal baselines/composition: demonstrates clean composition with MLA, KDA, and FP8/NVFP4/MXFP4 KV quantization.

## papers_to_follow_up
- DiscoLoop: Looping discrete embeddings and continuous hidden states for multi-hop reasoning (arXiv:2607.xxxx, Fu et al., July 2026)
- Parcae: Scaling laws for stable looped language models (arXiv:2604.12946, Prairie et al., 2026)
- Scaling up test-time compute with latent reasoning: A recurrent depth approach (Huginn, Geiping et al., NeurIPS 2025)
- Mixture-of-recursions: Learning dynamic recursive depths for adaptive token-level computation (arXiv:2507.10524, Bae et al., 2025)
- Memory-efficient looped transformer: Decoupling compute from memory in looped language models (Vendrell et al., ICML 2026)
- Scaling latent reasoning via looped language models (Ouro, arXiv:2510.25741, Zhu et al., 2025)

## quotes
> "Looped architectures scale quality while keeping parameter count fixed by repeatedly passing activations through the same block of layers. During inference, each recurrence generates independent KV-caches, causing memory to grow linearly. To address this challenge, prior work has proposed KV-sharing (i.e., sharing KV-caches across depth), finding that, in some cases, the KV-cache of the final recurrence can be shared with the earlier recurrences without quality loss, a property we denote as KV-shareability." (page 1)

> "We propose a two-stage method: first, stochastic depth pretraining to induce contractive residual dynamics; second, BeNice! to correct first recurrence residual errors created from KV-sharing. Specifically, BeNice! jointly optimizes both the first recurrence with KV-cache reuse and the final recurrence without reuse (Figure 1 [middle]), balancing KV-shareability and base-model quality." (page 2)

> "Most prior looped language models [20, 50, 80] follow a middle-looped structure sequentially composed of an initial prelude block P, a middle recurrent block R, and a final coda block C. For an input sequence s ∈ V^n, computation proceeds sequentially as e = P(s), ht+1 = R(ht, e), p = C(hT )," (page 3)

> "KV-cache convergence is necessary for KV-shareability: replacing an intermediate cache (k(l)_t , v(l)_t ) with a fixed-point cache (ˆk(l), ˆv(l)) perturbs the attention output by a term bounded by the fixed-point residual ∥ˆh − ht∥." (page 5)

> "This localizes the failure to just the first layer of the first recurrence. More surprisingly, this failure manifests as a token-independent basis shift, altering the fixed point under KV-sharing and degrading quality." (page 6)

> "as populating the shared cache ΠT for the prediction at position i requires re-running the entire prefix token-by-token (each token must complete all T recurrences so its final-recurrence K(T)_ℓ , V(T)_ℓ is written into the shared slot before the next token can read it back), the evaluation no longer admits a single parallel forward pass per sequence" (pages 21-22)
