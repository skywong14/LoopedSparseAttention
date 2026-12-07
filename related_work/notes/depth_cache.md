# How Much Cache Does Reasoning Need? Depth–Cache Tradeoffs in KV-Compressed Transformers (Xiao Wang, arXiv 2604.17935v1, 20 Apr 2026)  (`depth_cache`, arXiv 2604.17935)

**Overlap:** medium — The overlap is on the theory side, claim (4). The paper makes cache budget s and depth L joint resources for k-hop pointer chasing. It explicitly identifies adaptivity (selection conditioned on values already read, i.e. 'chain-tracking') as decisive: an Ω((n/s)^{T−1}) adaptive-vs-oblivious separation. In its model, though, adaptivity is available only across layers: one cache selection per layer, made before attention. It never considers several adaptive reads inside one layer, sparse/top-k attention, indexers, trained models, or architecture changes. So it gives a ready framework and baseline bounds (reachability L·s ≥ k−1, serial vs WPD) against which 'rounds per layer' can be positioned as a new resource. It does not propose or test our mechanism.

## summary
This is a theory paper, and its only experiments are hardcoded weights on n=16. It studies k-hop pointer chasing PC_{n,k} in an (L,H,m,p,s)-Cache-Transformer. At each layer ℓ, attention is restricted to one shared subset S(ℓ) of at most s token positions, chosen by a controller C_ℓ. Every activation passed to the next layer is quantized to p bits. Results: (i) Unconditional max lower bound L ≥ max(⌈(k−1)/s⌉, ⌈log2 n/(Hmp)⌉). (ii) A conjectured product lower bound L = Ω(⌈k/s⌉·⌈log2 n/(Hmp)⌉) for locality-respecting controllers when s ≤ √n/4. The paper reduces it to one unproven probabilistic step (⋆), stated as Open Problem 1. (iii) An upper bound L = O(min(k, ⌈k/s⌉⌈log2(2s)⌉)·⌈log2 n/(mp)⌉) via 'windowed pointer doubling'. (iv) A 'bandwidth barrier': any per-window distinguishability-counting argument gives at most L ≥ ⌈k/s⌉ when Hmp ≥ log2 n. (v) Under uniform random π: oblivious caches have joint success over T=⌈log2 k⌉ stages of at most (s/(n−T))^T + 2T^3/n, while adaptive locality-respecting caches have exactly s/n. This gives an Ω((n/s)^{T−1}) separation, which the author uses to explain why heavy-hitter eviction beats random eviction. In this model a layer gets exactly one cache selection, made before that layer's attention. Selection can depend on values read only in earlier layers, never on values read inside the same layer. Sparse/top-k attention is never discussed; the subject is KV eviction (H2O, SnapKV, StreamingLLM, PyramidKV).

## mechanism
Model (Def. 2.1, p.3): N tokens with representations X_i^(ℓ) ∈ Q_p^m, where |Q_p| ≤ 2^p per coordinate. At layer ℓ ≥ 1, attention is restricted to a shared subset S(ℓ) ⊆ [N] with |S(ℓ)| ≤ s. Tokens outside it are 'strictly inaccessible': their KV is deleted and contributes zero. S(ℓ) = C_ℓ(all layer-(ℓ−1) representations), and C_ℓ is deterministic. Softmax weights may be continuous, but attention outputs are rounded to Q_p^m before the residual. MLPs are unrestricted but quantized. Positions that do not attend carry X_j^(ℓ) = X_j^(ℓ−1) forward. Query-token update (proof of Lemma 4.2, p.9): X_0^(ℓ) = φ_ℓ(X_0^(ℓ−1) + Σ_{h=1..H} a_0^(ℓ,h) W_O^(ℓ,h)), where each a_0^(ℓ,h) ∈ Q_p^m. Per-head caches (Remark 2.3): only the union matters, with total budget Σ_h s_h. Locality-respecting controller (Def. 4.6, p.10): S(ℓ)(π) depends only on {X_j^(ℓ−1)(π) : j ∈ T_ℓ(π)}, where T_ℓ(π) = {0} ∪ ⋃_{ℓ'<ℓ} S(ℓ')(π) is the cache support up to layer ℓ−1. In words, the controller may only look at representations of positions cached in earlier layers. A stronger 'query-only controller' (Remark 4.13) has C_ℓ depend on X_0^(ℓ−1) alone. Task (Def. 2.4): token at position i holds (i, π(i)); the query sits at position 0; z_0 = 1, z_{t+1} = π(z_t); the output is z_k. Upper-bound constructions (Sec. 4.5): (a) serial: at each of k outer layers the query does one content-based lookup (current slot encodes z_t, keys encode i, values encode π(i)), costing O(⌈log2 n/(mp)⌉) sub-layers per lookup, so L = O(k⌈log2 n/(mp)⌉). (b) Windowed pointer doubling (WPD): split the chain into W = ⌈k/s⌉ windows of s hops; in each window, compute π^{2^t} on the window's starting token over ⌈log2 s⌉ stages, so L = O(⌈k/s⌉⌈log2 s⌉⌈log2 n/(mp)⌉). The sketch does not say how a locality-respecting controller picks the window's s tokens. Lower-bound tools: reachability Lemma 4.1, |D_L(0)| ≤ 1 + L·s, which is index-based and holds for any controller. Counting Lemma 4.2: from a fixed state, B layers reach at most 2^{B·H·m·p} query states. Trace equivalence (Lemma 4.10) needs locality: if π1 and π2 agree on T(π1), the cache traces and query states are identical. An adversarial value-swap (Lemma 4.14) changes π outside the trace.

## kv_handling
Hard eviction: at each layer a single shared set S(ℓ) of at most s positions; everything else is deleted and contributes exactly zero. The set is shared by all heads (Remark 2.3) and all positions. Evicted tokens keep 'ghost states' carried forward residually. Soft compression (quantization, merging) is explicitly out of scope. Offloading with on-demand retrieval is said to 'effectively increase s per layer (at latency cost)' (p.23). The paper has no notion of a per-query sparse read budget or of scanning keys with an indexer.

## sparse_or_dense
Neither, in the architectural sense: it models KV-cache eviction with a budget of s positions per layer. The paper never mentions top-k sparse attention (no 'sparse', 'top-k' or 'indexer' in the text). The closest remark is that 'question-aware or position-aware scoring (pseudo-query-based selection ...)' corresponds to 'smarter choices of the cache set S(ℓ) within the locality-respecting class' (p.23). Content-addressed top-k over all keys (DSA indexer, Quest) inspects keys of positions not yet accessed. Under Def. 4.6 that is NOT locality-respecting (my inference; the paper does not discuss it). The paper calls reading outside the cache something that 'would require loading them, defeating the purpose of cache compression' (p.11).

## value_conditioned_routing
Partly, across layers only. A locality-respecting controller may make S(ℓ) depend on representations of positions cached in earlier layers (values already read). The 'chain-tracking' controller in Theorem 3.9 does exactly this: it puts z_t in C_t because it read π(z_{t−1}) at the previous stage. Within a layer it does not: S(ℓ) is a function of layer-(ℓ−1) representations, so it is fixed before layer ℓ's attention runs. One layer = one round of adaptive access. The paper never considers re-selecting inside a layer based on that layer's attention output.

## within_layer_iterations
None. Each layer does one selection followed by one attention pass. In the serial construction, one 'lookup' does use O(⌈log2 n/(mp)⌉) sub-layers, but those are ordinary layers of the model, counted in L. Remark 4.22's 'asymmetric rounds' means parallel reasoning at several token positions, not repeated access within a layer. The paper's 'rounds' otherwise refer to communication-complexity rounds (Nisan–Wigderson).

## experiments
Constructive only, no training (Sec. 6). (a) The serial algorithm hardcoded into Transformer weights on PC_{16,k}, k ∈ {1,2,4,8,12}, L ∈ {1..16}, 5000 random permutations per config: a sharp jump from 1/16 to 100% at exactly L = k (Fig. 1a). (b) Oracle windowed pointer doubling, s ∈ {1,2,4,8,16}: for k=8, serial needs L ≥ 8, WPD with s=2 reaches 100% at L=4 and s=8 at L=3 (Fig. 1b); there is a min-depth heatmap (Fig. 1d) and a depth–cache plot for k ∈ {4,8,16} (Fig. 2). (c) Random (oblivious) cache at n=16, s=8, k=8, T=3: ≈17.5% joint success, against the main term (8/13)^3 ≈ 23.3%; the full bound is vacuous at this n. No LLMs, no NLP benchmarks, no baselines beyond serial vs WPD. Empirical context cited: Ananthanarayanan et al. 2026 (hallucination cliff near 90% compression, Hops F1 ~31% → ~0) and Liu et al. 2025 (heavy-hitter eviction beats recency/norm baselines on reasoning).

## theory
Verbatim or near-verbatim statements:
- Conjecture 3.1 (p.4): 'There exist universal constants c > 0 and n0 ≥ 1 such that for all n ≥ n0, any (L,H,m,p,s)-Cache-Transformer with a locality-respecting cache controller (Definition 4.6) solving PC_{n,k} correctly on all inputs with n ≥ 4k and s ≤ √n/4 satisfies L ≥ c·⌈k/s⌉·⌈log2 n/(Hmp)⌉.' It is proved modulo (⋆) with c = 1/2, when log2 n > Hmp and n ≥ 100 (p.17).
- Theorem 3.2 (p.5): 'For any n,k,s with 1 ≤ s ≤ n, there exists a single-head (L,1,m,p,s)-Cache-Transformer solving PC_{n,k} with L = O(min(k, ⌈k/s⌉·⌈log2(2s)⌉)·⌈log2 n/(mp)⌉).' The gap to the conjecture is O(H log s).
- Proposition 4.4 (p.9), unconditional: 'L ≥ max(⌈(k−1)/s⌉, ⌈log2 n/(Hmp)⌉) ≥ max(⌈k/s⌉−1, ⌈log2 n/(Hmp)⌉)'. The proposition text itself does not state a locality assumption; the reachability part uses only Lemma 4.1, which holds for any controller. Remark 4.7 and p.24 say the reachability bound holds without locality.
- Lemma 4.1 (Reachability, p.8): |D_L(0)| ≤ 1 + L·s for any controller, adaptive or oblivious.
- Lemma 4.2 (p.9): |Σ_B(x)| ≤ 2^{B·Hmp}.
- Lemma 4.10 (Trace equivalence) requires locality.
- Lemma 4.11 (chain-exiting permutation) depends on the unproven (⋆): Pr[z_{σj}(π) ∈ T(π) | D_chain] ≤ E[|T(π)|]/(n−1). Partial progress: it is unconditional when s·2^{mp} < 8 and the controller is query-only.
- Lemma 4.16 (Windows are sequential): ℓ_j·s ≥ τ_j = min(js,k).
- Lemma 4.19 (Per-window cost): ℓ_j − ℓ_{j−1} ≥ B − 1, where B = ⌈log2 n/(Hmp)⌉.
- Corollary 3.3 (conditional on the conjecture): s = Ω(max(k/L, k log2 n/(L·Hmp))).
- Corollary 3.4: critical cache size s⋆ = n⌈log2 k⌉/k.
- Theorem 3.6 (Bandwidth barrier, p.6): any per-window distinguishability counting argument has M_j ≤ n, so B ≤ ⌈log2 n/(Hmp)⌉, and when Hmp ≥ log2 n it gives at most L ≥ W = O(⌈k/s⌉).
- Theorem 3.8 (p.7): for oblivious caches, Pr[E] ≤ (s/(n−T))^T + 2T^3/n.
- Theorem 3.9 (p.7): 'For any locality-respecting adaptive cache controller, Pr[E] ≤ s/n', tight via chain-tracking. The proof uses the fact that C_1 depends only on T_0 = {0} and is therefore constant.
- Corollary 3.10: adaptive/oblivious ratio ≥ Ω((n/s)^{T−1}) in the main-term regime; Ω(s/T^3) otherwise.
- Table 1 (p.22): full softmax attention, full cache O(log k)†; with cache s < n, Ω(k/s) to O((k/s) log s). Linear attention and RNN/Mamba: Θ(k).

Role of pointer doubling: WPD is the only sub-serial upper bound. It gives the log2(2s) factor that accounts for the O(H log s) gap; the paper says the lower-bound proof itself loses no log s (Remark 4.18). In the random-cache analysis, T = ⌈log2 k⌉ is the number of doubling stages.

Does multi-round within-layer access violate the assumptions? Not stated in the paper; the following is my own inference. Our design makes round t+1's selection depend on round t's output inside the same layer. That breaks Def. 2.1's 'one S(ℓ) per layer chosen from layer-(ℓ−1) representations'. If round selection is content-addressed over all keys (top-k scan), it also breaks Def. 4.6 locality, even in one-shot form. The faithful translation treats each round as a sub-layer: a T-round layer with per-round budget B/T is a restricted case of T layers of their model with s = B/T. It is restricted because only the query updates and the KV stays frozen, so lower bounds for their model carry over. Then: (1) Reachability, valid for any controller, gives (L·T)·(B/T) = L·B ≥ k−1. Multi-round cannot beat the total-token reachability bound, but it can meet it within a layer. (2) The bandwidth bound per sub-layer becomes L·T ≥ ⌈log2 n/(Hmp)⌉, i.e. T rounds act like T·H heads of output bandwidth, assuming each round's output is p-bit quantized. (3) The conjectured product would read L·T ≥ c⌈kT/B⌉⌈log2 n/(Hmp)⌉, and only with per-round locality. (4) With global content-addressed top-k, only reachability survives (their Open Problem 4). Theorem 3.9's s/n ceiling also disappears: with a key-addressed lookup, 1 round × 1 token per hop follows the chain deterministically, giving L ≈ ⌈k/T⌉ with B = T per layer, which meets reachability exactly. Even under locality the same serial chain-tracking runs in a single layer (round t reads position z_t, known from round t−1's value), whereas their model needs k layers for it. With frozen KV, pointer doubling across tokens is impossible inside a layer, so within-layer rounds can only do serial chain-tracking.

## claims_already_covered
(1) Not covered: no comparison of multi-round vs one-shot top-k; the adaptive-vs-oblivious separation (Thm 3.8/3.9) is an analogous phenomenon across layers/stages for eviction. (2) Not covered: no dense-vs-sparse comparison; dense corresponds to s = n. (3) Not covered. (4) Partly: they establish depth × cache tradeoffs for k-hop pointer chasing, with matching-style bounds and the role of adaptive selection. 'Rounds of adaptive access' equals layers in their model; separating rounds-within-layer from layers is not done. Their reachability bound L·s ≥ k−1 holds for any controller and would bound total reads (L·B ≥ k−1) in our setting too, so our gain must come from fewer layers at equal total reads, not fewer reads. (5) Not covered: their hops are performed by the query token reading cached positions, but there is no discussion of order-agnostic reads vs A^k propagation. Pointer doubling is the A^{2^t}-style alternative they use for the upper bound. (6) Not covered.

## differentiators
- We allow several value-conditioned selections inside one layer over a frozen KV. Their model allows exactly one selection per layer, a function of layer-(ℓ−1) states.
- Our routing is content-addressed top-k over all keys (or an indexer scan). That violates their locality-respecting assumption (Def. 4.6), so their conditional/locality-dependent results (Conjecture 3.1, Thm 3.9's s/n ceiling, Lemma 4.10) do not apply directly. Only the index-based reachability Lemma 4.1 does.
- Our budget is per query; theirs is a shared S(ℓ) per layer.
- We are architectural/empirical (LLMs, DSA/NSA/MoBA plug-in, GQA chaining); they are purely theoretical, with n=16 hardcoded experiments.
- In our setting a T-round layer can reach the reachability bound L ≈ ⌈(k−1)/B⌉ by serial chain-tracking inside one layer. Their best construction is WPD, with an extra log s factor and log n/(mp) sub-layers per lookup.
- We frame sparse top-k as denoising softmax dilution; they treat the cache only as an access constraint.

## useful_for_us
- Use their k-hop pointer chasing PC_{n,k} (token i = (i, π(i)), query at a separate position, output π^k(1)) as a synthetic task for claim (1)/(4).
- Plot accuracy vs depth L at fixed budget, expecting their sharp jump at L = k for serial and L ≈ ⌈k/s⌉⌈log s⌉ for WPD. Then show that T rounds per layer shift it to L ≈ ⌈k/T⌉.
- Cite their reachability bound (Lemma 4.1: |D_L(0)| ≤ 1 + L·s, any controller) to argue that equal total read budget is the fair comparison: multi-round cannot beat L·B ≥ k−1 but can attain it.
- Cite Thm 3.8/3.9 (oblivious (s/n)^T vs adaptive s/n) as theoretical support that value-conditioned re-routing qualitatively beats routing fixed in advance. This is the 'pre-select once, compute T rounds' baseline in claim (1), which is oblivious with respect to within-layer values.
- Their Remark 2.3 (per-head caches: only the union matters) supports counting the GQA-chained-heads budget as a union.
- The finite-precision counting (Lemma 4.2) gives a framework for saying each round adds Hmp bits of query-state bandwidth.
- Position our theory as 'rounds per layer' as a third resource next to their (L, s), and note explicitly how frozen KV prevents within-layer pointer doubling.
- Cite the empirical motivation: Ananthanarayanan et al. 2026 (multi-hop collapses at ~90% compression while single-hop degrades gracefully) and Liu et al. 2025.

## papers_to_follow_up
- Sanford, Hsu, Telgarsky 2024 — Transformers, parallel computation, and logarithmic depth (arXiv:2402.09268)
- Ananthanarayanan, Sengupta, Chakraborty 2026 — Understanding the physics of key-value cache compression for LLMs through attention dynamics (arXiv:2603.01426)
- Liu et al. 2025 — Hold onto that thought: Assessing KV cache compression on reasoning (arXiv:2512.12008)
- Haris and Onak 2025 — Compression barriers in autoregressive transformers (COLT, arXiv:2502.15955)
- Peng, Narayanan, Papadimitriou 2024 — On limitations of the transformer architecture (arXiv:2402.08164)
- Sanford, Hsu, Telgarsky 2023 — Representational strengths and limitations of transformers (arXiv:2306.02896)
- Mao, Yang, Zhang 2025 — Gadgetless lifting beats round elimination: improved lower bounds for pointer chasing (arXiv:2411.10996)
- Nisan and Wigderson 1993 — Rounds in communication complexity revisited
- Kozachinskiy et al. 2025 — Strassen attention, split VC dimension and compositionality in transformers (arXiv:2501.19215)
- Cai et al. 2025 — R-KV: Redundancy-aware KV cache compression for reasoning models (arXiv:2505.24133)
- Du et al. 2025 — Which heads matter for reasoning? RL-guided KV cache compression (arXiv:2510.08525)

## quotes
> p.3 (Def. 2.1): "At each layer ℓ≥1, attention is restricted to a shared subset S(ℓ) ⊆[N] with |S(ℓ)| ≤s. Tokens outside S(ℓ) are strictly inaccessible at layer ℓ ... The subset S(ℓ) is chosen by a deterministic function Cℓ of all layer-(ℓ−1) representations."

> p.10 (Def. 4.6): "A cache controller Cℓ is locality-respecting if, for every π, the set S(ℓ)(π) depends only on the representations {X(ℓ−1)_j(π) : j ∈Tℓ(π)}, where Tℓ(π) := {0}∪⋃ℓ′<ℓ S(ℓ′)(π) is the cache support up to layer ℓ−1."

> p.11: "This restriction is satisfied by essentially all KV-compression methods (H2O, SnapKV, StreamingLLM, PyramidKV, heavy-hitter variants), and is physically natural: reading representations outside the cache would require loading them, defeating the purpose of cache compression."

> p.5: "The locality restriction is essential for the bandwidth factor; without it, only the cache-reachability factor ⌈k/s⌉ can be proved (Lemma 4.1)."

> p.7 (Remark 3.11): "oblivious caches see joint success probability decay as (s/n)^T, while adaptive caches see decay as only s/n (no T dependence). The adaptive controller exploits the structure that learning early chain values reveals later ones via locality."

> p.23: "Systems that offload KV entries to slower storage and retrieve on demand effectively increase s per layer (at latency cost), which our bounds correctly capture."
