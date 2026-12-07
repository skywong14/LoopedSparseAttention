# Improving the Expressive Power of Hybrid Sequence Models via Multi-Hop Retrieval (MURA: Multi-hop Retrieval Attention). Eitan, Yehudai, Maron (Technion/NVIDIA), arXiv:2610.25250v1, 18 Oct 2026  (`mura`, arXiv 2610.25250)

**Overlap:** high — MURA is the closest prior work on the theory side and on the core slogan: multiple dependent retrieval hops from one frozen, shared KV cache, at a fixed sparse read budget. It also gives a k-hop pointer-chasing (function composition) hierarchy in 'retrieval depth', including an iso-budget separation. Their Thm 2.7 already formalises that 'retrieve once, then compute with many layers' (top-κ access plus arbitrary L_post) is weak.

The mechanism is materially different:
- MURA's hops traverse the fixed full-attention graph of one dense layer (predecessors of predecessors, ranked by each retrieved token's own stored query). Routing is computed once per block, detached, and never conditioned on the current query's attention output.
- Our method re-routes from the current position with an updated query q_{t+1} = q + W_t o_t, i.e. conditioned on the values read so far, inside one sparse layer, with an indexer or exact scores.
- MURA requires a dense full-attention layer to produce both the routing scores and the KV, so it is a HySparse-style hybrid add-on rather than a replacement for DSA/NSA routing.
- Its experiments are tiny synthetic ones (d=16, N ≤ 151), with no LM and no long context.

So it is high overlap on claims (1, theory and synthetic) and (4), and low on the rest. It is not a direct mechanistic duplicate, but we must cite it prominently and position against it. Our theory must be stated as a different resource (query-conditioned adaptive rounds) or show cases MURA cannot handle.

## summary
This is a theory paper with small synthetic experiments, set in hybrid blocks: some recurrent layers, then ONE causal full-attention layer A, then L_post efficient layers that can read A's KV cache. First, it proves that a conventional hybrid block, or one whose post-attention layers read A's top-κ KV entries (HySparse-style, chosen by A's attention scores), needs capacity p·d·(L_post+κ+1) = Ω(√n) to compute even 2-function composition. This holds no matter how many post layers re-process the fixed retrieved set. It then proposes (κ1..κm)-MURA. Starting from the query token, each hop r takes the top-κr causal predecessors of every token reached at hop r−1, ranked by those tokens' OWN full-attention scores in layer A. This expands a neighbourhood over the fixed attention graph of A. The neighbourhood is computed once per block and shared by all subsequent sparse layers. Each of those layers computes fresh queries from the current hidden states and does softmax attention over the fixed neighbourhood, using A's original K and V. Theorem 3.3: an m-hop (1,...,1)-MURA block computes m-function composition with width O(m) and O(log N) precision. Theorem 3.4: an m-hop block needs capacity p·d·m·Πκi = Ω(n^{1/(m+1)}) for (m+1)-composition. Together these give a strict hierarchy in retrieval depth, even at a matched retrieval budget. Experiments are synthetic only: function composition with n=25..30, N≤151, width 16, one full-attention layer plus 4 efficient layers. MURA configurations (32), (16,1), (11,1,1), (8,1,1,1) have about the same budget of 32 retrieved tokens; m hops reach ~100% accuracy up to m-composition. Baselines are one-hop top-32 (a simplified HySparse), linear attention, SWA-16/32 and Gated DeltaNet, which fail beyond depth 1–2. There is no LM pretraining, no long context, and no dense multi-hop baseline.

## mechanism
Definitions (pp.3–8).

Full attention A (Def 2.1): head_j(X) = softmax(Q_j K_j^T / sqrt(d/h) + M) V_j, with Q_j = X W_Q,j, K_j = X W_K,j, V_j = X W_V,j, and A(X) = X + [head_j]_j W_O. α^(j)_{i,t} is the softmax score from i to t.

Top-κ access (Def 2.3): N^(κ)_j(i) = {i} ∪ the min{κ, i−1} preceding positions with the highest α^(j)_{i,t} (ties go to recent positions). C_i = [(k^j_t, v^j_t) for t in N^(κ)_j(i)]_j. A top-κ access recurrent layer computes h_i = f(h_{i−1}, x_i, C_i) and y_i = g(h_i, x_i, C_i).

Top-κ hybrid block (Def 2.4): B_κ = R^post_Lpost ∘ … ∘ R^post_1 ∘ A ∘ R^pre_Lpre ∘ … ∘ R^pre_1. Top-0 is a conventional hybrid; top-κ is HySparse/HySparse2.

MURA neighbourhood (Eq. 10): N^(κ1..κr)_j(i) = ∪_{t ∈ N^(κ1..κr−1)_j(i)} N^(κr)_j(t), for 2 ≤ r ≤ m. Because N^(κ)(i) contains i itself, the m-hop set holds every position reachable in ≤ m hops. A variant, used in the experiments, keeps only positions reached in EXACTLY m hops.

MURA attention layer S (Def 3.1): each head j has its own W_Q,j and a tuple κ^j with m_j ≤ m and κ^j_i ≤ κ_i. Q_j = X W_Q,j (fresh queries from the current representation), with A's K_j, V_j reused: head_j(X) = softmax(Q_j K_j^T / sqrt(d/h) + M_{κ^j}) V_j. The mask is 0 on N^{κ^j}_j(i) and −∞ elsewhere. Output S(X) = X + [head_j]_j W_O.

MURA block (Def 3.2, Eq. 12): B_κ = S^post_Lpost ∘ … ∘ S^post_1 ∘ A ∘ R^pre…

How routing works:
- Hop r selection uses α from the full-attention layer A, i.e. the stored full-attention query q_t of each token t reached at hop r−1, against keys k_s. It does not use the MURA layers' queries.
- The selection does not depend on the current position's attention output or updated state: no o_t feeds back into routing.
- Candidate sets are computed once and stay fixed throughout the block (p.2).
- Routing indices are detached from the graph; gradients flow only through the selected K and V (p.22).

Cost: neighbourhood selection reuses HySparse's modified FlashAttention, which outputs top-κ indices alongside full attention. Multi-hop 'requires only an additional traversal of the selected token indices'. Neighbourhood size is ≤ Πκi, constant in N, but can grow exponentially in m. There is no extra indexer scan per hop and no additional KV cache.

Experimental configuration: 4 MURA layers, 4 heads, d=16. Head j uses (κ1..κ_min(j,m)) and attends only to positions reached in exactly min(j,m) hops, so the heads span hop depths 1..m.

## kv_handling
There is one KV cache, from the single full-attention layer A of the hybrid block. All L_post MURA sparse layers reuse A's original keys and values; only the queries are new per layer and head. The cache is never updated across hops or layers. MURA adds no KV cache of its own and keeps the asymptotic time and memory of a top-κ access hybrid block. The paper contrasts this with Graph Machine, which updates KV representations across sparse layers. Routing is a fixed graph: each token's top-κ predecessor lists come from A's attention scores and are shared across all sparse layers. Storing these per-token index lists for decoding is not discussed (not stated).

## sparse_or_dense
Sparse. Hops select top-κr predecessors by full-attention score, and the neighbourhood size is fixed (Πκi), independent of N. Within the selected neighbourhood, each MURA layer does ordinary dense softmax attention. The routing source, layer A, is itself dense full attention: MURA needs one full-attention layer per block to produce the scores and the KV.

## value_conditioned_routing
Partly, and in a different sense from ours.

In what sense it is conditioned: hop r+1 reads the top-κ predecessors of the tokens retrieved at hop r. So which tokens are read next depends on which tokens were read before ('By enabling retrieved tokens to guide further retrievals', p.2; 'Each retrieved value identifies the next lookup', Fig.1 p.6). In the construction (Thm 3.3), token f_r(i)'s own full-attention query encodes its value f_r(i), so it points to f_{r−1}(f_r(i)). Pointer chasing works because each token's stored query carries its value.

Why it is not our kind of value-conditioning:
- The next hop is ranked by the RETRIEVED token's own precomputed full-attention query against all keys, i.e. by row t of A's fixed attention graph. The next reads are therefore the graph neighbours of what was read.
- The current position's aggregated read values / attention output o_t never update a query that re-routes. There is no q_{t+1} = q + W o_t.
- Routes are computed once in layer A and are not recomputed by the later MURA layers, whose refined queries only re-weight attention within the fixed candidate set.

This is A^k-style propagation (top-κ sparsified paths through the attention graph): an exact instance of what our claim (5) contrasts against.

## within_layer_iterations
None in our sense. The hops are an index-expansion procedure computed once per block from A's scores, using up to m rounds of index lookup and no new attention computation. Each MURA layer then does a single softmax over the fixed union (≤m-hop) or the exactly-m-hop set. Iteration happens across depth: L_post = 4 stacked MURA layers with separate W_Q and W_O share the same neighbourhood and refine queries. The paper describes this as 'allowing the sparse layers to refine their queries without recomputing retrieval routes' (p.2). The only notion of 'rounds' is retrieval depth m. There is no weight sharing or looping.

## experiments
Synthetic only (Sec. 4, App. C).

Data and supervision:
- 250k sequences (200k train / 25k val / 25k test), each with 5 random functions f1..f5: [n]→[n], n ∈ {25..30}.
- Serialization: BOS, f1 table, …, f5 table. N = 5n+1 ∈ [126,151], with no explicit query token.
- Causal multi-target supervision: token f_i(j) predicts compositions of depth r ≤ i−1, each depth with a separate linear readout.
- Embedding: hand-crafted circular features (value, argument, table index) projected to d=16. No RoPE or absolute positions.

Model and training:
- One full-attention layer + 4 efficient layers, d=16, 4 heads, pre-LN, SwiGLU FFN (16→64→64→16).
- AdamW, batch 2048, 500 epochs, lr 1e-3 with warmup and cosine schedule. NVIDIA L40 GPUs.

Configurations and baselines:
- MURA κ ∈ {(32), (16,1), (11,1,1), (8,1,1,1)}, matched at ~32 retrieved tokens (33 for (11,1,1)).
- κ=(32) is the one-hop iso-budget baseline (simplified HySparse).
- Other baselines: Gated DeltaNet, linear attention, SWA window 32 (matches the budget but its caches roughly equal an extra full-attention layer) and SWA window 16.

Table 1, test accuracy % (mean±std over 3 seeds), depths m=1/2/3/4:
- MURA(32): 83.05±29.35 / 44.47±23.64 / 5.81±3.49 / 3.68
- MURA(16,1): 100.00 / 99.30±1.22 / 30.31±23.22 / 3.73
- MURA(11,1,1): 100 / 100 / 99.99 / 27.81±24.98
- MURA(8,1,1,1): 100 / 100 / 100 / 100
- Linear attention: 99.97 / 57.83 / 14.97 / 8.78
- SWA16: 100 / 46.83 / 3.76 / 3.72
- SWA32: 99.99 / 85.18 / 59.86 / 3.65
- GDN: 82.07 / 25.55 / 13.89 / 7.97

Not done: language-model pretraining, perplexity, long context (max N ≈ 151), dense multi-hop baseline, sparse-vs-dense comparison, comparison against DSA/NSA/MoBA/Quest, efficiency or latency measurements, pretrained-model conversion.

## theory
Theorem 2.7 (p.5): Let B_κ be a top-κ access hybrid block with L_pre pre-attention layers and L_post post-attention layers, width d and precision p. Define its capacity as C(B_κ) = p·d·(L_post + κ + 1). If for some integer m ≥ 2, B_κ computes m-function composition for all sequences encoding functions f1,…,fm: [n]→[n] and queries x ∈ [n], then C(B_κ) = Ω(√n).
- Proof: a 3-player one-way NOF protocol (Viola–Wigderson pointer jumping) with cost ≤ p·d·(L_post + 2 + 4κ).
- The bound covers arbitrary recurrent depth, including any number of post layers reusing a fixed top-κ set.
- Remark: specializing Ye et al. gives only N^{1/1024}, and tightness of Ω(√n) is open. With no recurrence, Peng et al. give Ω(n log n).

Theorem 3.3 (p.8): For every fixed m ≥ 1, a single (1,…,1)-MURA block (m ones) can compute m-function composition for every n ≥ 2 using a single attention head, a single MURA sparse attention layer, no recurrent layers, width d = O(m) independent of the sequence length N, and precision p = O(log N).
- Construction (App. B.2): d = 4m+7. The full-attention query of f_r(i) is (2f_r(i), −1, −f_r(i)², S e_r) and the key of f_s(b) is (b, b², 1, e_s), giving score −(b − f_r(i))² + 1{s = r−1}. The unique top-1 predecessor is f_{r−1}(f_r(i)).
- W_O of A = 0; the MURA query = 0 gives uniform attention over the m+1 chain tokens; a quadratic decoder reads out the answer.
- Capacity O(m log(mn)).
- Relies on table order f1, f2, …, fm, x, so each pointer hop goes to an EARLIER position.

Theorem 3.4 (p.8): For κ ∈ N^m with m ≥ 2, let B_κ be a κ-MURA model with κ = (κ1,…,κm), L_pre pre-attention layers, L_post post-attention layers, width d and precision p. Define its capacity as C(B_κ) = p·d·m·Π_{i=1}^m κi. If B_κ computes (m+1)-function composition on every instance of size n, then C(B_κ) = Ω(n^{1/(m+1)}).
- Proof: an (m+2)-player NOF protocol, with each player completing one hop of global top-κ via the merge identity Top_k(A∪C) = Top_k(Top_k(A) ∪ Top_k(C)).
- Communication ≤ dp(m+1) + (d+h)p + 3p(d+h)·m·Πκℓ.
- The paper says the separation 'holds even when the total number of retrieved KV entries is matched'.

Meaning of 'capacity': a product of precision, width and (number of post layers + κ + 1) for top-κ blocks, or of precision, width, m and Πκi for MURA. It is the quantity that bounds the communication cost of simulating the block. Note that in Thm 3.4 L_post does not appear in the capacity.

## claims_already_covered
(1) Equal-budget multi-round re-routing beats one-shot wide top-k: PARTLY COVERED.
- Theory: Thm 3.4 separates hop depths at matched Πκ, and Thm 2.7 gives a lower bound for one-shot top-κ.
- Synthetic: (32) vs (16,1) vs (11,1,1) vs (8,1,1,1) at ~32 tokens.
- Their 'rounds' are graph hops, not value-conditioned query re-routing. No LM, no long context.
- Sub-claim 'beats pre-select once, compute T rounds': covered in spirit by Thm 2.7 (fixed top-κ set C_i reused by arbitrarily many post layers still needs Ω(√n)). Ironically, MURA itself is a pre-select-once design: its neighbourhood is fixed and the later layers only refine queries.

(2) Sparse ≥ dense multi-round / 2×2 {dense, sparse}×{1,2 rounds}: NOT COVERED. There is no dense multi-hop baseline and no softmax-dilution argument.

(3) Cheap re-routing so the indexer scan is not multiplied by T: PARTLY, by a different trick. MURA reuses per-token precomputed top-κ predecessor lists (graph adjacency from the full-attention kernel), so extra hops are index traversals with no new scan. Candidate-pool re-ranking and block summaries are not discussed. Their trick only works because routing ignores the current state, so it is incompatible with value-conditioned queries.

(4) Theory: rounds of adaptive access per layer as a resource (k-hop pointer chasing): LARGELY COVERED. 'Retrieval depth' gives a strict hierarchy with NOF/pointer-jumping lower bounds (Viola–Wigderson), m-hop ⇔ m-composition, Ω(n^{1/(m+1)}), iso-budget. We would need a different model or resource definition, e.g. query-conditioned rounds inside a single sparse layer with no dense layer, arbitrary-order chains, or no reliance on per-token stored queries encoding pointers.

(5) Order-agnostic hops from the current position: NOT COVERED; MURA is the counter-example. Its hops are A^k-style propagation over causal predecessor lists, so each hop moves strictly backwards from the previously reached token. The Thm 3.3 construction relies on tables ordered f1, f2, …, fm, x. Our inference (not stated in the paper): MURA cannot chain when a later hop's target lies after the earlier hop's token. Our design can, because every hop is issued from the current position.

(6) Plug-in for DSA/NSA/MoBA/QSA and GQA-head chaining in a pretrained Qwen: NOT COVERED. MURA is presented as an extension of HySparse (it requires a full-attention layer's scores) and has no pretrained-model experiments.

## differentiators
1. Routing signal:
- Ours: the next query is the current query updated by aggregated read values (q + W o_t).
- MURA: the next hop is the retrieved token's own stored full-attention attention row (fixed graph neighbours). The current position's state never re-routes.

2. Where hops start:
- Ours: every hop reads backwards from the current position, so arbitrary chain orders work.
- MURA: hops go predecessor-of-predecessor and are monotone backwards in position.

3. No dense layer needed:
- MURA needs a dense full-attention layer to produce routing scores and KV (a hybrid block).
- Ours lives inside a sparse layer (DSA indexer / NSA / MoBA) with its own KV.

4. Learned routing: MURA's routing is detached and fixed per block. Ours learns W_t (zero-init) end to end through the routed attention.

5. Cost structure:
- MURA: neighbourhood size Πκi can grow exponentially in m; no per-hop scan.
- Ours: B/T per round, with the scan or indexer either multiplied by T or amortised via candidate pools.

6. Experiments: we can provide LM pretraining, long-context retrieval (RULER/MQAR/multi-hop QA), the dense-vs-sparse 2×2, and conversion of pretrained GQA models. MURA has only d=16, N ≤ 151 synthetic tests.

7. Theory: we can target a setting MURA's upper bound does not cover:
- Composition with tables in arbitrary or reversed order.
- Pointer chasing where the pointer is not readable from the retrieved token's own pre-attention query, e.g. the value must be combined with the current state (2-arg / conditional lookups).
- A single-sparse-layer model without a dense layer.
We should also check whether our T-round model fits their Thm 3.4 protocol; the simulation should extend if each round's query is computable by the player holding the previous round's records.

## useful_for_us
- Iso-budget design: the (32) / (16,1) / (11,1,1) / (8,1,1,1) budget split is directly analogous to our B split into T rounds. Reuse it, and include MURA itself as a baseline (graph-hop multi-retrieval at equal budget).
- Synthetic task: multi-target causal function-composition benchmark (5 tables, n=25..30, separate per-depth readouts, ~100% vs chance). It is easy to replicate. Add a permuted-table-order variant to expose MURA's backward-only hops versus our order-agnostic hops.
- Theory tools:
  - Viola–Wigderson one-way NOF pointer-jumping lower bound Ω(n^{1/q}).
  - Exact partial-softmax decomposition s(u; T1∪T2) = s(u; T1) + s(u; T2), D likewise.
  - Top-k merge identity Top_k(A∪C) = Top_k(Top_k(A) ∪ Top_k(C)) for player-by-player simulation.
  - Their capacity definitions, so our lower and upper bounds can be stated in a comparable 'capacity' unit.
- Thm 2.7 can be cited as prior support that 'pre-select once, then compute many rounds' is provably limited. It is our foil for value-conditioned re-selection.
- Implementation note: HySparse's modified FlashAttention emits top-κ indices alongside full attention, which is relevant if we need exact-score routing.
- Practical tricks: routing detached, with gradients flowing through the selected K/V; an exactly-r-hop mask variant; assigning different hop depths to different heads.

## papers_to_follow_up
- HySparse: A hybrid sparse attention architecture with oracle token selection and KV cache sharing (Gao et al., arXiv:2602.03560)
- HySparse2: Hybrid sparse attention with two-level KV sharing (Wei et al., arXiv:2609.26368)
- Graph Machine: Towards better pretraining via edges (Hou, arXiv:2609.02881) — multi-hop sparse retrieval with learned edges, flagged as closely related
- DART: Decoded attention over recurrent states for efficient long-context sequence modeling (Qian et al., arXiv:2608.02032)
- Reducing transformer key–value cache size with cross-layer attention (Brandon et al., arXiv:2405.12981)
- A provable expressiveness hierarchy in hybrid linear-full attention (Ye et al., arXiv:2602.01763)
- On limitations of the transformer architecture (Peng, Narayanan, Papadimitriou, arXiv:2402.08164)
- Theoretical limitations of multi-layer transformer (Chen, Peng, Wu, arXiv:2412.02975)
- Strassen Attention: Unlocking compositional abilities in transformers (Kozachinskiy et al., arXiv:2501.19215)
- One-way multiparty communication lower bound for pointer jumping with applications (Viola & Wigderson, Combinatorica 2009)
- Olmo Hybrid: From theory to practice and back (Merrill et al., arXiv:2604.03444)
- Training transformers for KV cache compressibility (Gelberg et al., arXiv:2605.05971)

## quotes
> p.2: "(κ1, . . . , κm)-MURA recursively expands the candidate set: at each hop r, it retrieves the top-κr predecessors of the tokens reached at the previous hop, allowing access to tokens up to m hops away."

> p.2: "The candidate sets are computed once and remain fixed throughout the block, allowing the sparse layers to refine their queries without recomputing retrieval routes. By enabling retrieved tokens to guide further retrievals, MURA supports complex chains of dependent retrievals"

> p.2: "This separation holds even when the total number of retrieved KV entries is matched, demonstrating that the structure of retrieval, rather than merely the number of retrieved tokens, is critical to expressivity."

> p.7: "Rather than retrieving only the tokens with the highest attention scores relative to the current position, we also retrieve tokens that are highly attended to by those already selected, recursively expanding the retrieved set over multiple hops."

> p.7: "multi-hop retrieval requires only an additional traversal of the selected token indices to construct the expanded neighborhoods, which can then be shared across all subsequent sparse-attention layers."

> p.10 (Related Work): "HySparse and HySparse2 [13; 43] instead reuse full-attention KV caches for bounded sparse retrieval. Closely related to our work, Graph Machine [20] also employs multi-hop sparse retrieval ... In contrast, MURA performs retrieval over a fixed attention graph, reusing the original KV cache across all sparse layers."
