# A Provable Expressiveness Hierarchy in Hybrid Linear-Full Attention  (`ye_hybrid_hierarchy`, arXiv 2602.01763)

**Overlap:** low — Overlap is low. The paper does not study multi-round sparse attention, value-conditioned routing within a layer, frozen KV budgets split as B/T, or architectural plug-ins/GQA head chaining. Instead, it proves theoretical expressiveness lower bounds for (a) multi-layer hybrid linear-full attention models on L-sequential function composition (extending Chen et al., 2025) and (b) single-layer single-shot block-compressed+selected (B, k)-sparse attention on 2-Sum. Its only connection to our work is theoretical/motivational for Claim (4) and Claim (5): it formalizes multi-hop sequential retrieval as L-sequential function composition (L-FuncComp) and proves that L full-attention epochs (adaptive backward access rounds) cannot be replaced by exponentially many (2^{3L^2}) linear/recurrent layers.

## summary
Ye et al. (2026) establish theoretical expressiveness lower bounds using communication complexity for hybrid linear-full attention architectures, standalone linear/log-linear attention, and single-layer sparse attention. Extending the indistinguishable-decomposition framework of Chen et al. (2025), their main result proves that on the L-sequential function composition task (L-FuncComp)—which models L-step sequential multi-hop retrieval within a forward pass—an (L - 1, 2^(3L^2), ..., 2^(3L^2))-hybrid Transformer (L - 1 full-attention layers interleaved with 2^(3L^2) linear-attention layers per epoch) fails whenever Hdp <= n^(2^(-4L-2)), whereas an (L + 1)-layer full-attention Transformer succeeds with Hdp = O(poly log n). Additionally, they prove lower bounds for linear and log-linear attention (even with Chain-of-Thought) on function evaluation (Eva), permutation composition (PerCom), and 2-Sum, and show that single-layer (B, k)-sparse attention using block compression and top-k block selection requires Hdp = Omega(B log n) to solve 2-Sum versus O(log n) for single-layer full attention.

## mechanism
The paper does not propose a new attention mechanism; instead, it formalizes existing mechanisms and proves lower bounds via communication complexity:

1. Decoder-only Full Attention (Sec. 2.1, p. 3): L layers alternating f_attn^(l) and arbitrary position-wise MLP f_mlp^(l): x_i^(l) = g^(l)(x_i^(l-1), y_i^(l)) in R^{dH}. For head h in [H], position i in [n]:
   y_i^(l,h) = sum_{j <= i} alpha_{i,j}^(l,h) V^(l,h) x_j^(l-1),
   alpha_{i,j}^(l,h) = exp((x_i^(l-1))^T (Q^(l,h))^T K^(l,h) x_j^(l-1)) / sum_{j <= i} exp(...),
   with p-bit precision entries.

2. Linear & Hybrid Linear-Full Attention (Sec. 2.2, p. 4): Linear attention replaces exp(q^T k) with phi(q)^T phi(k), rewritten as an RNN (Lemma 2.2) with hidden dimension H(d^2 + d) and precision p. An (L, a_1, ..., a_L)-hybrid Transformer (Definition 2.3) consists of L full-attention layers, where the l-th full-attention layer is followed by a_l linear-attention layers:
   (T_linear^(L, a_L) o ... o T_linear^(L, 1) o T_softmax^(L)) o ... o (T_linear^(1, a_1) o ... o T_linear^(1, 1) o T_softmax^(1)).

3. Hybrid Communication Model for L-FuncComp (Sec. 3, p. 5): L + 2 forgetful players [-1 : L] (player i in [L] holds function z_i of m(i) = N_{i-1} tokens; player 0 holds z_0; player -1 holds query w). Over L epochs:
   - Full-attention step in epoch l: each player j > i sends a 'soft transcript' Pi_{j,i}^(l) of length 2*H*d*p * m(i) bits to player i.
   - Linear-attention steps in epoch l: a_l sequential rounds m in [0 : a_l - 1], where a 'linear transcript' Sigma_{i+1}^(l,m) of H*d*(d+1)*p bits propagates strictly downward from player L -> L-1 -> ... -> 0 -> -1.
   Player -1 outputs after epoch L. The lower bound (Sec. 4, Appendix B) constructs an indistinguishable decomposition (R_{>= l}, Z_{< l}) by induction on l using pigeonhole counting over transcripts, showing player -1 cannot distinguish distinct z_L in R_{>= L} even after L epochs.

4. Single-layer (B, k)-Sparse Attention (Definition 2.4, p. 4): Input tokens are partitioned into blocks of B tokens, compressed via f: (R^d)^B -> R^d into x_{[jB+1:(j+1)B]}. A block selection function g: R^d x R^d -> R scores each block relative to the current token, selecting top-k block indices s_1, ..., s_k. Output is:
   y_i = lambda * y_i^compress + (1 - lambda) * y_i^select,
   where y_i^compress attends over compressed block tokens (j+1)B <= i, and y_i^select attends over all tokens in the k selected blocks. Lower bound (Sec. 5, Appendix A.6) models each block as a player sending Hdp bits (compressed token) to the final token, which then inspects k players' full tokens.

## kv_handling
No KV cache freezing or multi-round re-routing within a layer is proposed. In the paper's formal models: (1) Full attention computes softmax over all keys/values j <= i using K^(l,h) x_j^(l-1) and V^(l,h) x_j^(l-1) (p. 3); (2) Linear attention maintains cumulative recurrent states S_i^(l,h) = S_{i-1}^(l,h) + V^(l,h) x_i^(l-1) otimes phi(K^(l,h) x_i^(l-1)) and Z_i^(l,h) = Z_{i-1}^(l,h) + phi(K^(l,h) x_i^(l-1)) (p. 4), equivalent to an RNN hidden state of dimension H(d^2 + d) per layer (Lemma 2.2); (3) Log-linear attention maintains O(log i) hidden states S_i^(r,l,h) (Appendix A.1.1, p. 12); (4) Single-layer (B, k)-sparse attention partitions keys/values into blocks of size B, compresses each block via f: (R^d)^B -> R^d, scores compressed blocks with g, and reads full tokens only for the top-k blocks (Definition 2.4, p. 4).

## sparse_or_dense
Analyzes both dense models (full attention, linear attention, log-linear attention, hybrid linear-full attention) and single-layer (B, k)-sparse attention (block compression + top-k block selection, Definition 2.4).

## value_conditioned_routing
no — Within any single layer (whether full, linear, log-linear, or (B, k)-sparse attention), routing/selection does not depend on values already read in earlier rounds of the same layer. In Definition 2.4 ((B, k)-sparse attention, p. 4), block selection scores g(x_i, compressed_block_j) are computed once from the layer input and the top-k blocks are read in a single shot. Across multiple layers in a full or hybrid Transformer, later full-attention layers condition their queries on outputs (values) retrieved by earlier layers, which is precisely how (L+1)-layer full attention solves L-FuncComp.

## within_layer_iterations
no (1 pass per layer; not stated) — Each full, linear, log-linear, or sparse attention layer executes a single forward pass. In the hybrid model (Definition 2.3, p. 4), each of the L epochs contains 1 full-attention layer followed by a_l distinct linear-attention layers in depth, not iterations inside a single layer.

## experiments
None. This is a purely theoretical paper; no models, parameter scales, datasets/benchmarks, context lengths, or empirical baselines are trained or evaluated.

## theory
Exact theorem statements and key assumptions from the paper (note: in the extracted txt, superscripts like 2^{3L^2}, 8^{2L^2}, 2^{-4L-2} are flattened as 23L2, 82L2, 2-4L-2; written cleanly below):

1. Theorem 1.1 (p. 1) — Hybrid Linear-Full Hierarchy on L-FuncComp:
"For any L, an (L - 1, 2^{3L^2}, ..., 2^{3L^2})-hybrid Transformer cannot solve L-sequential function composition whenever Hdp <= n^{2^{-4L-2}}."
(Contrasted in Table 1, p. 2 with Chen et al., 2025: L-layer full attention requires Omega(poly n), while (L + 1)-layer full attention solves it with O(poly log n).)

2. Theorem B.2 (pp. 17–18) — Stronger Protocol Lower Bound (implies Theorem 1.1):
"No deterministic (L, a_1, ..., a_L)-hybrid communication protocol solves L-FuncComp under the following assumptions:
1. a_1 <= 1,
2. For all l in [L - 1], we have Hd(d + 1)p(a_1 + ... + a_{l+1}) <= sqrt(K)(x_0 ... x_{l-1}) * (n_1 ... n_{L-1})."
Key assumptions & parameter choices (Sec. 2.1–2.4, Sec. 4.1, Appendix B.1):
- Model parameters: H heads, model/head dimension d, p-bit precision (with Hdp >= 2 and typically Hdp >= O(log n)), arbitrary position-wise MLP g^(l): R^{2dH} -> R^{dH}.
- Linear attention layers are modeled via Lemma 2.2 as RNNs with hidden dimension H(d^2 + d) and precision p per layer.
- Prompt layout (p. 5): functions z_L, z_{L-1}, ..., z_0 are listed first (each entry of z_l encoded in 1 token, total N_{l-1} tokens for z_l), followed by query w in 1 token.
- Specific 'retrieval scopes' (p. 17): K = (HdpL)^8 * 8^{2L^2}, m = K^{sum_{l=0}^{L-1} 8^{l+1}}, n_l = K^{4 * 8^{L-l-1}}, N_l = m * prod_{l'=1}^l n_{l'}, x_l = K^{8^{L-l-1}}, yielding prompt length n <= (Hdp)^{4 * 16^L} (Lemma B.1). Setting a_1 = 1, a_2 = ... = a_L = 2^{3L^2} satisfies condition (2) (Lemma B.3) and also covers pretreatment by a 1-layer Transformer, i.e., (L, 0, 2^{3L^2}, ..., 2^{3L^2}).
- Note on relation to 'rounds of adaptive access': In the hybrid communication protocol (Sec. 3), each full-attention layer corresponds to 1 epoch of bidirectional/backward soft-transcript retrieval from later-function players j > i to i (size 2Hdp * m(i) bits), whereas all a_l linear-attention layers in that epoch only pass fixed-size Hd(d+1)p-bit linear transcripts sequentially forward/downward from L to -1 without query-conditioned random access. Because sequential linear rounds cannot distinguish inputs across the inductive indistinguishable decomposition, only the L full-attention epochs provide adaptive multi-hop composition depth.

3. Theorem 1.2 (p. 2, proof Appendix A.6, p. 16) — Sparse Attention Lower Bound on 2-Sum:
"Any single-layer (B, k)-sparse attention solving the 2-Sum must satisfy Hdp = Omega(B log n), while a single-layer full attention can solve it with H = 1, d = 3, and p = log n."
Assumptions: Single-layer one-head (B, k)-sparse attention (Definition 2.4) where B divides n, each block of B tokens is compressed to Hdp bits (sent to the last token), and the last token selects k blocks to access in full. Output at position n+1 must decide if exists j <= n with x_j + x_{n+1} == 0 mod M (with M = O(n)).

4. Appendix A Lower Bounds (pp. 12–16, with or without CoT):
- Theorem A.3 & A.4 (pp. 12–13): An L-layer linear attention cannot solve Eva whenever LHd(d + 1)p < n log n (and an L-layer RNN cannot solve Eva whenever LHmp < n log n), while single-layer full attention solves it with Hdp = O(poly log n). Same holds with CoT.
- Theorem A.5 (p. 13): An L-layer log-linear attention cannot solve Eva whenever LHd^2 p < Theta(n) (with or without CoT).
- Theorem A.6, A.7, A.8 (pp. 14–15): On PerCom, L-layer linear attention requires LHd(d + 1)p >= log(n!) = Theta(n log n) (RNN: LHmp >= log(n!)), and L-layer log-linear attention requires LHd^2 p >= Omega(log(n!)/log n) = Theta(n), vs. single-layer full attention with Hdp = O(poly log n). Same holds with CoT.
- Theorem A.9 (p. 15): On 2-Sum, L-layer linear attention cannot solve it whenever LHd(d + 1)p < Theta(n log n), and L-layer log-linear attention cannot solve it whenever LHd^2 p < Theta(n), vs. single-layer full attention with Hdp = O(log n). Same holds with CoT.

## claims_already_covered
(1) Equal-budget multi-round re-routing vs one-shot wide top-k / pre-select once: Not covered. The paper only analyzes single-layer, single-shot (B, k)-sparse attention (Definition 2.4) and does not consider splitting a KV budget across T adaptive rounds within a layer.
(2) Sparse multi-round >= dense multi-round at long context: Not covered. In fact, Theorem 1.2 proves a negative result in the single-round setting: single-layer (B, k)-sparse attention is strictly weaker than single-layer dense full attention on 2-Sum unless Hdp = Omega(B log n).
(3) Cheap re-routing (candidate pool re-ranking / block summaries): Not covered. Block compression f: (R^d)^B -> R^d is modeled only as a one-shot bottleneck in Theorem 1.2, not for multi-round re-ranking.
(4) Theory — 'rounds of adaptive access per layer' as a resource alongside depth and cache size (k-hop pointer chasing): Partially / indirectly relevant, NOT covered for within-layer rounds. The paper establishes an expressiveness hierarchy where the number of full-attention layers L (each acting as one adaptive retrieval/communication epoch) is a critical resource for L-sequential function composition (k-hop pointer chasing) that cannot be compensated even by 2^(3L^2) linear/recurrent layers (Theorem 1.1). However, its resource axis is depth in full-attention layers (versus recurrent layers and capacity Hdp), not rounds of adaptive access inside a single sparse-attention layer.
(5) Order-agnostic hops (every hop initiated from current position reading backwards, unlike A^k propagation): Partially relevant as theoretical contrast. Because L-FuncComp places functions z_L, z_{L-1}, ..., z_0 before the query w (p. 5), solving it requires backward multi-hop retrieval from the query token. Linear attention/RNNs fail because they only propagate fixed-size hidden states forward sequentially (pp. 5, 13–15), whereas full-attention layers can query backwards from the target position; still, Ye et al. use L separate layers rather than T hops within one layer.
(6) Plug-in for DSA/NSA/MoBA/QSA & converting parallel GQA heads to chained heads: Not covered. DSA, NSA, and MoBA are only cited as motivation (pp. 1, 3); no plug-in or GQA head-chaining method is proposed.

## differentiators
- Empirical/architectural method vs. pure theory: Our Read-then-Route proposes a concrete within-layer algorithm (splitting KV budget B into T rounds, updating q_{t+1} = q + W_t o_t with zero-init projections, and optionally chaining GQA heads in pretrained models). Ye et al. propose no new attention mechanism or experiments and only prove communication-complexity lower bounds for existing architectures.
- Within-layer adaptive rounds T vs. depth in full-attention layers L: Ye et al. couple each adaptive retrieval hop to a separate full-attention layer (one communication epoch per full-attention layer). Read-then-Route decouples adaptive hops from layer depth by running T value-conditioned routing rounds inside a single sparse-attention layer over a frozen KV cache.
- Sparse multi-round pointer chasing vs. one-shot block-compressed sparse attention on 2-Sum: Ye et al.'s sparse-attention lower bound (Theorem 1.2) applies to one-shot block compression + top-k selection on 2-Sum (an all-pairs matching problem), whereas Read-then-Route focuses on adaptive multi-hop retrieval/composition where top-(B/T) selection per round is conditioned on previously read values.

## useful_for_us
1. Ready-made formal task and proof template for Claim (4): L-FuncComp (Definition 2.5, originally Chen et al., 2025) formalizes k-hop pointer chasing / sequential composition inside a single forward pass with functions z_L, ..., z_0 placed before query w. In Ye et al.'s communication model, each full-attention layer grants 1 round (epoch) of query-conditioned backward retrieval. This maps cleanly onto our theory claim: T rounds of adaptive value-conditioned access within one sparse-attention layer provide T adaptive retrieval epochs (analogous to T layers of depth) without increasing layer count L, whereas 1-round sparse attention or exponentially many linear/recurrent layers cannot compose L functions.
2. Backward prompt ordering for Claim (5): Placing z_L, ..., z_0 before w forces backward hops from the final token, which directly illustrates why order-agnostic backward hops from the current position are needed (and why forward-only recurrent/A^k-style propagation is insufficient unless depth or within-layer adaptive rounds match hop count).
3. Framing sparse bottlenecks (Theorem 1.2): The Omega(B log n) bound on 2-Sum shows a fundamental limitation of single-shot block-compressed sparse attention when a query must compare against all tokens uniformly—useful as a boundary condition / caveat for sparse attention design (and contrast with pointer-chasing tasks where adaptive top-k selection suffices).
4. Retrieval head construction (Appendix C, pp. 23–24): Explicit O(log n)-precision key/query construction log^2(n) * (a, 1 - a) for exact lookup in Eva and PerCom, useful if we construct explicit weight/projection witnesses for our within-layer multi-hop theoretical upper bounds.

## papers_to_follow_up
- Theoretical limitations of multi-layer transformer (Chen, Peng, & Wu, FOCS 2025)
- Representational strengths and limitations of transformers (Sanford, Hsu, & Telgarsky, NeurIPS 2023)
- Transformers, parallel computation, and logarithmic depth (Sanford, Hsu, & Telgarsky, ICML 2024)
- One-layer transformers fail to solve the induction heads task (Sanford, Hsu, & Telgarsky, arXiv:2408.14332)
- On limitations of the transformer architecture (Peng, Narayanan, & Papadimitriou, COLM 2024)
- RNNs are not transformers (yet): The key bottleneck on in-context retrieval (Wen, Dang, & Lyu, ICLR 2025)
- Native sparse attention: Hardware-aligned and natively trainable sparse attention (Yuan et al., ACL 2025)
- MoBA: Mixture of block attention for long-context LLMs (Lu et al., arXiv:2502.13189)
- DeepSeek-V3.2-Exp: Boosting long-context efficiency with DeepSeek sparse attention (DeepSeek-AI, 2025)
- Lower bounds for chain-of-thought reasoning in hard-attention transformers (Amiri, Huang, Rofin, & Hahn, ICML 2025)
- Log-linear attention (Guo et al., arXiv:2506.04761)

## quotes
> This task formally captures the essence of multi-step reasoning (e.g., multi-hop retrieval) that must occur within a model’s forward pass, where the solution requires composing functions sequentially, with the output of one step defining the input context for the next. Our theoretical instantiation employs carefully constrained “retrieval scopes” at each step to enable rigorous analysis. (page 2)

> Theorem 1.2. Any single-layer (B, k)-sparse attention solving the 2-Sum must satisfy Hdp = Ω(B log n), while a single-layer full attention can solve it with H = 1, d = 3, and p = log n. (page 2)

> To solve the L-sequential function composition task, we assume the Transformer receives the input prompt in the following format: first, the L functions zL, zL−1, . . . , z0 are listed, followed by the query w. (page 5)

> Each full attention layer enables parallel aggregation of information from all previous positions, while linear attention layers only permit sequential, recurrent propagation. The latter cannot create the rich interactions needed for deep composition. (page 5)

> Furthermore, we identify a fundamental limitation of single-layer sparse attention mechanisms based on block compression and selection. For tasks like 2-Sum that require uniform pair-wise comparisons, any such sparse mechanism is provably weaker than full attention unless its effective capacity scales with the block size. (page 8)

> Theorem B.2. No deterministic (L, a1, · · · , aL)-hybrid communication protocol solves L-FuncComp under the following assumptions. 1. a1 ≤ 1, 2. For all ℓ ∈ [L − 1], we have Hd(d + 1)p(a1 + · · · + aℓ+1) ≤ √K(x0 · · · xℓ−1) · (n1 · · · nL−1). (pages 17–18)
