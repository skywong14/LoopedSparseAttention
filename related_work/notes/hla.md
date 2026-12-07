# Higher-order Linear Attention  (`hla`, arXiv 2510.27258)

**Overlap:** none — HLA has no conceptual or mechanistic overlap with Read-then-Route. HLA is a dense, linear-time recurrent/scan linear-attention architecture that compresses all past tokens into fixed-size Q/K/V prefix moments without retaining a KV cache, without sparse top-k selection, without softmax, and without multi-round query updates. Its higher-order interactions (WW^T, AA, WW^TW) are purely functions of queries and keys and never condition routing on retrieved values. If anything, AHLA's ((AA)*L)V formulation is an explicit dense linear-attention instance of A^k-style static QK propagation routed through intermediate token queries q_i, which contrasts directly with our value-conditioned current-position hops in Claim (5).

## summary
Higher-order Linear Attention (HLA; Zhang et al., arXiv:2510.27258v3) introduces a family of strictly causal, streaming linear-time attention operators that capture second- and third-order Q-K interactions via compact prefix sufficient statistics without materializing n x n matrices. Alongside symmetric second-order HLA (evaluating ((L * QK^T)(L * QK^T)^T * L)V with O(d^2 + d d_v) per-token state and time), the paper derives an asymmetric variant AHLA (((L * QK^T)(L * QK^T) * L)V) with O(d d_v) streaming cost, and a third-order extension ((W W^T W)V with W = L * QK^T). For each order, the authors prove exact masked streaming identities using augmented cross-summaries, support optional ratio normalization and exponential decay, and prove exact equivalence between serial recurrences and chunk-parallel training via associative semidirect-product Blelloch scans. The paper is purely algebraic and algorithmic and contains no empirical experiments.

## mechanism
HLA replaces softmax attention with causal higher-order polynomial/tensor attention factorized into streaming prefix summaries and associative chunk scans. (1) Symmetric 2nd-order HLA (pp. 3-8): Unmasked form is T2 V = (Q K^T)(Q K^T)^T V = Q (K^T K) Q^T V. With causal mask W = L * (Q K^T), output is o_t = ((W W^T) * L)_{t,:} V = sum_{j<=t} (sum_{i<=j} (q_t^T k_i)(q_j^T k_i)) v_j^T. Streaming updates with decay gamma in (0,1]: S^K_t = gamma S^K_{t-1} + k_t k_t^T, C^{QV}_t = gamma C^{QV}_{t-1} + q_t v_t^T, m^Q_t = gamma m^Q_{t-1} + q_t, G_t = gamma G_{t-1} + k_t (k_t^T C^{QV}_{t-1}), h_t = gamma h_{t-1} + k_t (k_t^T m^Q_{t-1}); unnormalized output o_t = q_t^T (S^K_t C^{QV}_t - G_t), optional normalized output divides by q_t^T (S^K_t m^Q_t - h_t) + eps (with optional ridge S^{eff}_t = S_t + lambda I in Alg. 1). Chunk-parallel training uses an associative semidirect-product operator on (S, C, m, G, h): (S_A, C_A, m_A, G_A, h_A) + (S_B, C_B, m_B, G_B, h_B) = (S_A+S_B, C_A+C_B, m_A+m_B, G_A+G_B + S_B C_A, h_A+h_B + S_B m_A) (with decay factor rho_B = gamma^{len(B)} scaling carry-in terms). (2) Asymmetric 2nd-order AHLA (pp. 10-13): With A = L * (Q K^T), o^{AHLA}_t = ((A A) * L)_{t,:} V = sum_{j<=t} sum_{i=j}^t (q_t^T k_i)(q_i^T k_j) v_j^T. Streaming updates: P^{KV}_t = gamma P^{KV}_{t-1} + k_t v_t^T, m^K_t = gamma m^K_{t-1} + k_t, E_t = gamma E_{t-1} + k_t (q_t^T P^{KV}_t), n_t = gamma n_{t-1} + k_t (q_t^T m^K_t), o^{AHLA}_t = q_t^T E_t (optionally / (q_t^T n_t + eps)). Chunk-parallel scan adds R^{KQ} = sum k_i q_i^T with E_{AB} = E_A + E_B + R^{KQ}_B P^{KV}_A. (3) Third-order HLA (pp. 13-17): Evaluates (W W^T W) V via S^K_t, S^Q_t = sum q_i q_i^T, P^{KV}_t, m^K_t and three cross-summaries G^{(1..3)}_t (or corrected state F_t = S^K_t S^Q_t P^{KV}_t - G^{(1)}_t - G^{(2)}_t - G^{(3)}_t, o^{(3)}_t = q_t^T F_t), plus chunk-parallel scan otimes_3 using segment linear maps M^{KQP}_X[Z] and M^{KQm}_X[Z].

## kv_handling
Dense streaming prefix sufficient statistics (no token-level KV cache kept at inference; O(1) constant state per token/head). Second-order HLA maintains S^K_t in R^{d x d} (or upper triangle d(d+1)/2, shareable across heads under MQA), C^{QV}_t and G_t in R^{d x d_v}, m^Q_t and h_t in R^d for O(d^2 + d d_v) state per head (O(d^2 + h d d_v) with MQA). AHLA maintains P^{KV}_t, E_t in R^{d x d_v} and m^K_t, n_t in R^d for O(d d_v + d) streaming state per head (plus segment R^{KQ} in R^{d x d} only during chunk-parallel training scans). Third-order HLA maintains S^K_t, S^Q_t in R^{d x d}, P^{KV}_t and G^{(1..3)}_t in R^{d x d_v}, m^K_t and h^{(1..3)}_t in R^d (plus segment linear maps M^{KQP}, M^{KQm} of sizes O(d^3 d_v) and O(d^3) in chunk-parallel scans).

## sparse_or_dense
Dense over the full causal prefix (via factorized polynomial/tensor attention kernels W W^T, (A A)*L, and W W^T W computed through prefix outer-product moments). No sparse token selection or top-k routing.

## value_conditioned_routing
No. All attention/routing weights are strictly bilinear or degree-3 polynomial functions of queries and keys alone ((q_t^T k_i)(q_j^T k_i) in HLA2, (q_t^T k_i)(q_i^T k_j) in AHLA, and degree-3 Q-K products in HLA3). Values v_j never affect attention weights, queries, keys, or state routing; they enter only linearly at aggregation.

## within_layer_iterations
None (single-pass operator per token/chunk; no iterative refinement, no multi-round querying, and no value-conditioned re-querying within a layer). Note: AHLA computes ((AA)*L)V (and HLA2 computes WW^TV, HLA3 computes WW^TWV), which mathematically represents a fixed 2-step or 3-step matrix power of QK^T affinities in one closed-form pass, not adaptive within-layer iterations.

## experiments
None reported in the paper. No models, scales, tasks, context lengths, baselines, or empirical numbers are given; the authors explicitly state on p. 2: "We deliberately focus on algorithmic structure and implementation."

## theory
Theorem 3.1 (Masked streaming identity for second order, p. 6): For num^mask_t = q_t^T (S^K_t C^{QV}_t - G_t) and den^mask_t = q_t^T (S^K_t m^Q_t - h_t), the strictly causal masked unnormalized output is o_t = q_t^T (S^K_t C^{QV}_t - G_t) (and normalized variant divides by den^mask_t + eps), computed online in O(d^2 + d d_v) per token. Theorem 4.1 (Scan equivalence: serial vs. (decayed) associative scans, p. 7): An exclusive Blelloch scan over token segments {T_1,...,T_n} under oplus or oplus_gamma followed by local inclusion of T_t yields the exact same inclusive state as a serial left-to-right recurrence on 1:t, so per-token masked outputs are identical. Theorem 6.1 (Masked streaming identity for AHLA, p. 12): o^{AHLA}_t = q_t^T E_t (and normalized hat{o}^{AHLA}_t = q_t^T E_t / (q_t^T n_t + eps)) with strictly causal online updates P^{KV}_t = P^{KV}_{t-1} + k_t v_t^T, m^K_t = m^K_{t-1} + k_t, E_t = E_{t-1} + k_t (q_t^T P^{KV}_t), n_t = n_{t-1} + k_t (q_t^T m^K_t) (plus chunk-parallel scan equivalence in Sec. 6.2). Theorem 7.1 (Masked streaming identity for third order, p. 14-15): Strictly causal third-order output equals num^{(3)mask}_t (or / (den^{(3)mask}_t + eps)) via online updates Eqs. (7.1)-(7.3). Theorem 7.2 (Third-order chunk-scan equivalence, p. 17): The operator otimes_3 in Eqs. (7.6)-(7.7) is associative, and an exclusive scan under otimes_3 plus local inclusion produces the exact same corrected states (F_t, eta_t) as the serial recurrence in Eq. (7.5), matching Algorithm 3 for gamma = 1.

## claims_already_covered
None of claims (1)-(6) are covered by HLA. Specifically: (1) no sparse KV budget, top-k selection, or multi-round re-routing; (2) purely dense linear/polynomial attention with no sparse-vs-dense comparison and no experiments; (3) no indexer or token KV cache; (4) theory covers only algebraic streaming identities and associative scan equivalences, not adaptive access rounds or pointer chasing; (5) does not propose order-agnostic value-conditioned hops (instead, AHLA implements causal A^2-style QK propagation ((AA)*L)V and HLA2/3 implement WW^TV and WW^TWV, which can serve as concrete related-work examples that Claim (5) contrasts against); (6) no plug-in for sparse attention or pretrained GQA head conversion.

## differentiators
(1) Dense streaming prefix moments with O(1) inference state and no retained KV cache vs. sparse top-(B/T) retrieval from a frozen per-layer token KV cache. (2) Purely Q/K-determined polynomial attention weights (values enter only linearly at the end) vs. value-conditioned routing where q_{t+1} = q + W_t o_t depends on retrieved values o_t. (3) In AHLA, 2-step routing goes through an intermediate token's query q_i ((q_t^T k_i)(q_i^T k_j)), i.e., A^k-style static QK propagation, whereas Read-then-Route initiates every hop from the current position's updated query q_{t+1}. (4) Unnormalized or ratio-normalized polynomial kernel linear attention vs. softmax attention over sparse top-k tokens. (5) Purely algorithmic/algebraic paper with no empirical evaluation vs. our empirical and theoretical study on long-context LMs and pretrained GQA conversion.

## useful_for_us
No baselines, tasks, empirical numbers, or sparse retrieval tricks to reuse (no experiments in paper). Useful only as a clean related-work citation illustrating dense A^k-style / higher-order QK^T propagation (specifically AHLA's ((AA)*L)V and HLA2/3's WW^TV, WW^TWV) where weights are purely functions of Q and K (no value-conditioned routing) and AHLA's 2-step routing relies on intermediate-token queries q_i rather than adaptive value-conditioned hops initiated from the current position q_t.

## papers_to_follow_up
- Understanding transformer from the perspective of associative memory (arXiv:2505.19488)
- Hopfield networks is all you need (arXiv:2008.02217)
- Mesanet: Sequence modeling by locally optimal test-time training (arXiv:2506.05233)
- Atlas: Learning to optimally memorize the context at test time (arXiv:2505.23735)
- Titans: Learning to memorize at test time (arXiv:2501.00663)

## quotes
> "We introduce Higher-order Linear Attention (HLA), a causal, streaming mechanism that realizes higher interactions via compact prefix sufficient statistics. In the second-order case, HLA maintains a constant-size state and computes per-token outputs in linear time without materializing any n×n matrices." (p. 1)

> "We deliberately focus on algorithmic structure and implementation." (p. 2)

> "Second-order tensor attention can be written as T2 := (QK⊤)(QK⊤)⊤= Q(K⊤K)Q⊤∈Rn×n, HLA2(Q, K, V) = T2V ∈Rn×d" (p. 3)

> "We introduce a complementary asymmetric variant that uses the left-cascaded product AHLA(Q, K, V) := AAV = Q (K⊤Q) (K⊤V), and show it admits strictly causal streaming with O(d2+d dv) per-token cost." (p. 10)

> "AHLA emphasizes a matrix power of A, weighting each value vj through a single pass q⊤ i kj routed by an intermediate key index i. In contrast, the symmetric AA⊤V aggregates via the metric SK and query summaries." (p. 13)

> "Modern Hopfield networks show that transformer attention is a single-step retrieval in an energy-based associative memory (Ramsauer et al., 2020; Zhong et al., 2025). While this perspective clarifies why attention uses content-addressable memory, standard Hopfield-style layers remain first-order in their sufficient statistics." (p. 19)
