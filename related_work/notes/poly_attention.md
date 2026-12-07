# Poly-Attention: A General Scheme for Higher-Order Self-Attention  (`poly_attention`, arXiv 2602.02422)

**Overlap:** low — Overlap is low: the paper shares the high-level motivation of enabling multi-hop / r-fold function composition (and pointer-jumping style reasoning) inside a single attention layer without adding Transformer depth, and it uses multi-party communication complexity (myopic pointer jumping) to prove impossibility results for 1-round/non-compositional attention. However, its mechanism is completely different: it uses dense higher-order / multi-matrix attention polynomials (specifically degree-2 tree-attention via chained dense matrix-vector products) with full-sequence non-causal access, no KV cache or read budget, no sparsity, and no value-conditioned re-routing.

## summary
Chakrabarti, Pitassi, and Alman (ICLR 2026) introduce poly-attention, a general framework for higher-order self-attention parameterized by a multi-linear attention polynomial h(x_1, ..., x_t) of degree k with {0, 1} coefficients, unifying standard self-attention, t-tensor (2-simplicial) attention, and Strassen attention. They completely characterize the exact and entry-wise approximate time complexities of poly-attention as a function of h's graph structure, degree k, and entry magnitude bound B (via SETH, Max-2SAT, Sparse Max-kSAT lower bounds and polynomial-method upper bounds), and prove expressivity separations for r-fold function composition and polynomial root-finding via myopic pointer jumping communication complexity. As their centerpiece, they identify tree-attention—degree-2 polynomials whose interaction graph is a tree/forest, such as the path polynomial h_r = x_1 x_2 + x_2 x_3 + ... + x_r x_{r+1}—which runs in quadratic O(n^2) time (matching self-attention) yet solves r-fold function composition in a single head/layer, validated on synthetic 2-fold function composition and COGS compositional semantic parsing.

## mechanism
Poly-attention is parameterized by a multi-linear "attention polynomial" h(x1, ..., xt) with coefficients in {0, 1} and s monomials m_i of degree in [2, k]. Given input X in R^{n x d}, it forms t query-key projections Q^(j) = X W_{Q^(j)} in R^{n x d} (j in [t]) and t-1 value projections V^(j) = X W_{V^(j)} in R^{n x d} (j in [2:t]). For a monomial m containing variables x_{j_1},...,x_{j_k}, m(Y_1,...,Y_t) = <Y_{j_1},...,Y_{j_k}> = sum_{r=1}^d prod_{u=1}^k Y_{j_u}[r], and h(Y_1,...,Y_t) = sum_{i=1}^s m_i(Y_1,...,Y_t). Row l_1 of Att(h) in R^{n x d} is:
Att(h)_{l_1} = [ sum_{l_2,...,l_t in [n]} exp((1/d) h(Q^(1)_{l_1}, ..., Q^(t)_{l_t})) * (V^(2)_{l_2} odot ... odot V^(t)_{l_t}) ] / [ sum_{l_2,...,l_t in [n]} exp((1/d) h(Q^(1)_{l_1}, ..., Q^(t)_{l_t})) ],
where odot is the Hadamard product. This unifies self-attention (h = x1 x2), t-tensor attention (h = x1...xt), and Strassen attention (h = x1 x2 + x2 x3 + x3 x1).
A highlighted subclass is tree-attention, where h has degree k=2 and its variable-interaction graph (edge (v_i, v_j) iff x_i x_j in h) is a tree or forest—e.g., the path polynomial h_r = x1 x2 + x2 x3 + ... + x_r x_{r+1}. Algorithm 2 computes tree-attention exactly in O~(n^2) time by recursing bottom-up over the tree per feature column l in [d]: for a child subtree g_i rooted at v_{j_i} with numerator/denominator vectors P(g_i), R(g_i) in R^{n x 1}, it computes P(x1 x_{j_i} + g_i) = [Q^(1) (Q^(j_i))^T]_e diag(V^(j_i)_{:,l}) P(g_i) and R(x1 x_{j_i} + g_i) = [Q^(1) (Q^(j_i))^T]_e R(g_i) (where [M]_e is entry-wise exp), then merges sibling branches at the root via Hadamard product before dividing P(h)/R(h).

## kv_handling
Not stated / no KV cache or causal masking. All query-key matrices Q^(1),...,Q^(t) and value matrices V^(2),...,V^(t) in R^{n x d} are computed directly from the full input sequence X in R^{n x d} (Q^(j) = X W_{Q^(j)}, V^(j) = X W_{V^(j)}) for full non-causal sequence attention. Note that each variable x_j in h uses its own projection matrix W_{Q^(j)} (and W_{V^(j)} for j >= 2).

## sparse_or_dense
Dense. Both exact evaluation (O(n^2) for tree-attention, O(n^omega) for single-cycle degree-2, O(n^t) general) and near-linear n^{1+o(1)} entry-wise approximation (via low-rank polynomial approximation of exp when entries are bounded) approximate the full dense all-tuples softmax output. Sparse attention is only mentioned briefly in Section B (Related Works, p. 20).

## value_conditioned_routing
No. In poly-attention and tree-attention, the attention weights over token tuples (l_2, ..., l_t) are determined solely by the query/key inner products inside exp((1/d) h(Q^(1)_{l_1}, ..., Q^(t)_{l_t})). The value matrices V^(2), ..., V^(t) only scale the weighted sum in the numerator and never influence which keys/tokens are attended to next. Multi-hop composition (e.g., h_2 = x1 x2 + x2 x3) works by dense all-pairs key-to-key chaining (<Q^(1)_{l_1}, Q^(2)_{l_2}> + <Q^(2)_{l_2}, Q^(3)_{l_3}>) rather than reading a value and using it to update a query to route subsequent lookups.

## within_layer_iterations
None as iterative query-updated rounds. Poly-attention is defined as a single-shot tensor/polynomial attention operation over t matrices (Equation 1). For tree-attention, Algorithm 2 evaluates the tree recursively in O(s) sequential dense n x n matrix-vector steps (one per tree edge, repeated per feature dimension l in [d]), without updating any query from read values or sharing weights across iterations.

## experiments
1. Synthetic 2-fold function composition f1(f2(x)) (Section 5, Section H.1, pp. 9, 59–60): n=25 (sequence length 2n+1=51), d=32, H=4 heads, ReLU MLP hidden size 128, batch size 64, lr 0.001, Adam, 100,000 epochs on Apple M3 MacBook Air, averaged over 10 seeds. Baselines: 1-layer self-attention (fails to learn), 2-layer self-attention (learns), 1-layer tree-attention h2(x1,x2,x3)=x1x2+x2x3 (learns in fewer epochs/FLOPs and with lower variance than 2-layer SA; exact accuracy numbers are plotted in Figures 2–4 rather than tabulated).
2. GPU inference runtime (Figure 5, p. 60): NVIDIA A100, batch size B=64, d=64, H=4, MLP width 256, sequence lengths {20, 50, 100}. At n=100: 1-layer SA = 1.080 +/- 0.048 ms; 1-layer tree = 1.374 +/- 0.060 ms (~1.27x, text says ~1.3x); 2-layer SA = 1.781 +/- 0.097 ms; 1-layer Strassen = 3.395 +/- 0.081 ms; 1-layer 3-tensor = 13.813 +/- 0.051 ms.
3. COGS compositional semantic parsing (Section H.2, pp. 61–62): 3-layer encoder-only transformers, d=64, H=4, MLP width 256, 200 epochs, batch size 32, lr 0.001, 10 seeds. In-distribution exact match ~97.5% for both. Generalization token accuracy: tree 0.727691 +/- 0.013486 vs. SA 0.723993 +/- 0.008649. Generalization exact match: tree 0.264919 +/- 0.127609 vs. SA 0.239024 +/- 0.087350 (4/10 seeds reach ~30–50%).
No long-context, causal LM, KV-cache, or sparse-attention baselines are evaluated.

## theory
- Theorem 3.1 (p. 6): Let h2(x1,x2,x3) = x1x2 + x2x3. Poly-attention for h2 can simulate 2-fold function composition using only one head, and Att(h2) can be computed in O(n^2) time.
- Theorem 3.2 (p. 6): For h2(x1,x2,x3) = x1x2 + x2x3 with query-key entries in [-B, B]: (1) if B = o(sqrt(log n)), entry-wise (1/poly(n))-approximation of Att(h2) takes n^(1+o(1)) time; (2) if B = Omega(sqrt(log n)), every such algorithm requires Omega(n^2) time unless SETH is false.
- Theorem 3.3 (p. 6) / Theorem F.3 & Corollary F.4 (pp. 52–54): Strassen-attention and 3-tensor attention require at least H > n^(1-o(1)) heads in one layer to simulate 3-fold function composition when precision is bounded (p = n^o(1), d = O(log n)).
- Theorem 3.4 (p. 6) / Theorem F.6 (p. 55): For any integer r >= 2, defining h_r = x1x2 + x2x3 + ... + x_r x_{r+1} (note: paper writes hr(x1,...,xr) on p. 6 and ht(x1,...,xt) on p. 55 as a minor variable-list typo for r+1 variables), poly-attention for h_r can simulate r-fold function composition with 1 head, and Att(h_r) can be computed exactly in O(r^3 n^2) time (input dimension O(rn)). Conversely, Theorem F.5 (p. 54): if h is variable-separable where each branch has <= t0 variables, 1-layer poly-attention requires H > n^(1-o(1)) heads to solve t0-fold function composition.
- Theorem 3.5 (p. 7): Given a tree polynomial h with query-key entries in [-B, B]: (1) Att(h) can be exactly computed in n^(2+o(1)) time; (2) if B = o(sqrt(log n)), entry-wise approximation takes n^(1+o(1)) time; (3) if B = Omega(sqrt(log n)), entry-wise approximation requires Omega(n^2) time under standard complexity assumptions.
- Theorem 3.6 (p. 7) / Theorems E.2 & E.3 (p. 34): Given non-tree poly-attention h of degree k and sparsity s with entries in [-B, B]: (1) if B = o((log n)^(1/k)), entry-wise (1/poly(n))-approximation takes n^(1+o(1)) time; (2) if B = Omega((log n)^(1/k)), it requires superquadratic time (Omega(n^(k-o(1))) under SETH; Omega(n^(omega-o(1))) for k=2 non-tree under Max-2SAT hypothesis; Omega(n^(k0-o(1))) if h contains elementary symmetric polynomial ([t0] choose k) under Max-kSAT hypothesis).
- Theorem 3.7 (p. 8) / Theorem G.1 (p. 56): For every polynomial p(x1,...,xt), there is an attention polynomial h(x1,...,xt) such that a Transformer using two heads of poly-attention for h can solve polynomial root-finding for p (generalizing Match3).

## claims_already_covered
Claim (1): Not covered (no KV read budget, no top-k selection, no multi-round re-routing).
Claim (2): Not covered (dense attention only; no sparse vs. dense comparison and no long-context experiments; max n=100).
Claim (3): Not covered (no indexer, candidate pool re-ranking, or block summaries).
Claim (4): Not covered as stated, though conceptually adjacent in proof tools. The paper characterizes expressivity in terms of the graph/branching depth of a single-layer polynomial h (e.g., path length r vs. <r for r-fold function composition / myopic pointer jumping) rather than "rounds of adaptive KV access per layer" alongside KV cache size and depth.
Claim (5): Not covered—in fact, tree-attention does the opposite (A^k-style token-to-token edge propagation Q^(1)Q^(2)T ... Q^(r)Q^(r+1)T over all pairs), so Claim (5) is a direct differentiator.
Claim (6): Not covered (no plug-in for sparse attention methods, no GQA head chaining, no pretrained LLM adaptation).

## differentiators
1. Dense all-pairs higher-order attention vs. sparse adaptive KV-read routing: Poly-/tree-attention computes dense n x n (or n^t) softmax interactions and focuses on asymptotic time complexity (O(n^2) exact, n^(1+o(1)) bounded-entry approximation), whereas Read-then-Route operates under a strict per-query remote KV read budget B split across T adaptive rounds inside a sparse causal LM layer.
2. Query/key-only A^k-style propagation vs. value-conditioned routing: Tree-attention chains hops via key-to-key inner products across token pairs <Q^(j)_{l_j}, Q^(j+1)_{l_{j+1}}> (so routing weights never depend on V), evaluated as chained dense matrix products [Q^(1)Q^(2)T]_e D_V [Q^(2)Q^(3)T]_e ... In Read-then-Route, every hop is initiated from the current token position reading backwards into a single frozen KV cache, and the next query q_{t+1} = q + W_t o_t is updated from the retrieved values o_t.
3. Order-agnostic backward reads vs. fixed path/tree graphs: Poly-attention hard-wires the interaction graph (e.g., path h_r or tree) into separate Q^(j), V^(j) projections, whereas Read-then-Route can reuse a single frozen K, V cache across adaptive rounds with zero-initialized residual updates, making it directly applicable as a plug-in to pretrained causal GQA/sparse-attention LLMs (e.g., Qwen3.5).

## useful_for_us
1. Theoretical proof template for Claim (4): The reduction from r-fold function composition / myopic pointer jumping (Chakrabarti 2007, Lemma F.2; Peng et al. 2024; Section F) is directly reusable to prove lower bounds separating T-round adaptive sparse attention from 1-round / wide top-k sparse attention or fixed-round budgets.
2. Conceptual baseline for Claim (5): Tree-attention (h_r = x1x2 + ... + x_r x_{r+1}) is the exact O(n^2) dense A^k-style token-to-token propagation counterpart to cite and contrast against Read-then-Route's order-agnostic backward reads from a single frozen KV cache.
3. Diagnostic task design: The synthetic function-composition encoding in Section H.1 ((i, f1(i)), (i, f2(i-n)), (2n+1, x)) and COGS compositional generalization (Section H.2) can inform controlled multi-hop sanity checks, though adapted to causal long-context settings.

## papers_to_follow_up
- On limitations of the transformer architecture (Peng, Narayanan, Papadimitriou, COLM 2024)
- Strassen attention: Unlocking compositional abilities in transformers based on a new lower bound method (Kozachinskiy et al., arXiv:2501.19215, 2025)
- Representational strengths and limitations of transformers (Sanford, Hsu, Telgarsky, NeurIPS 2023/2024)
- One-layer transformers fail to solve the induction heads task (Sanford, Hsu, Telgarsky, arXiv:2408.14332, 2024)
- Fast and simplex: 2-simplicial attention in triton (Roy et al., arXiv:2507.02754, 2025)
- Lower bounds for multi-player pointer jumping (Chakrabarti, CCC 2007)
- Fundamental limitations on subquadratic alternatives to transformers (Alman & Yu, ICLR 2025)

## quotes
> [page 4] "We particularly highlight a subclass of our poly-attention mechanisms that we call tree-attention, which loosely speaking is characterized by a subclass of degree-2 base polynomials h that possesses a tree-like property. We find that all tree-attention mechanisms can be computed in quadratic time, matching the running time of standard self-attention. Furthermore, we show that tree-attention can solve r-fold function composition for any constant r."

> [page 6] "Theorem 3.4. For any integer r ≥2, define the polynomial hr(x1, . . . , xr) = x1x2 + x2x3 + . . . + xrxr+1. Then, poly-attention for hr can simulate r-fold function composition, and Att(hr) can be computed exactly in time O(r3n2) (input dimension here is O(rn), not n)."

> [page 7] "If the graphical representation of h is a tree or a forest, we say that h is a tree polynomial, and poly-attention for a tree polynomial will be called tree-attention."

> [page 8] "Our lower bounds make use of communication complexity theory, similar to many other representational lower bounds in the literature. We show that if function-composition can be simulated by these mechanisms, then there is a resulting, very efficient communication protocol for a problem called myopic pointer jumping."

> [page 9] "We compare the following models: (i) a model with one head and one layer of tree-attention; (ii) a model with one head and two layers of self-attention; and (iii) a model with one head and one layer of self-attention."

> [page 55] "Theorem F.6. For every integer t ≥2, poly-attention for the polynomial ht(x1, . . . , xt) = x1x2 + x2x3 + . . . + xtxt+1 can simulate t-fold function composition using one poly-attention head."
