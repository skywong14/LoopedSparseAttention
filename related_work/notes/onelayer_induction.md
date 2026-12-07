# One-layer transformers fail to solve the induction heads task (arXiv:2408.14332v1)  (`onelayer_induction`, arXiv 2408.14332)

**Overlap:** low — There is zero algorithmic overlap with Read-then-Route (no sparse attention, no KV budget splitting, no iterative within-layer routing, no value-conditioned query updates). Overlap is purely at the level of theoretical motivation for Claim (4): this paper proves via 1-way communication complexity (INDEX) that parallel heads within a single non-adaptive round (1-layer transformer) cannot solve even 1-hop induction without hmp = Omega(n), because each head's query Q_t(?) is fixed before reading any keys/values and Alice can summarize her partition in O(hmp) bits independently of Bob's query target. Adding adaptive sequential rounds (as in a 2-layer transformer, or—in our framing—within-layer value-conditioned query updates q_{t+1} = q + W_t o_t) breaks this 1-way communication bottleneck.

## summary
This 5-page theory note proves that any one-layer multi-head softmax transformer solving the 1-hop induction heads task on length-n sequences over a three-symbol alphabet must have total size hmp = Omega(n), where h is the number of heads, m is the embedding dimension, and p is the bit precision. Using a reduction from the one-way communication problem INDEX on sequences of length n = 2k + 1 of the form (e_1, f_1, ..., e_k, f_k, ?), where Alice holds f in {0, 1}^k and Bob holds i^* in [k] encoded via e_{i^*} = ? (and e_i = 0 otherwise), the authors show Alice can transmit rounded partial softmax numerators and log-denominators for all h heads in O(hmp) bits so Bob can evaluate the final token's output and recover f_{i^*}. Because two-layer transformers solve induction heads with h = O(1), m = O(1), and p = O(log n) when |Sigma| <= n, one-layer transformers require exponentially larger size.

## mechanism
Purely theoretical analysis of a standard one-layer multi-head softmax self-attention transformer on the (1-hop) induction heads task.
Task (p. 1): Given input (sigma_1, ..., sigma_n) in Sigma^n, output (tau_1, ..., tau_n) in (Sigma U {bot})^n where tau_i = bot if sigma_j != sigma_i for all j < i, and otherwise tau_i = sigma_{j_i + 1} with j_i = max{j : j < i and sigma_j = sigma_i}.
Model (Section 2, p. 2): Each self-attention head t in {1, ..., h} is (Q_t, K_t, V_t) with Q_t, K_t, V_t : N x R^m -> R^m. On input X = [X_1, ..., X_n]^T in R^{n x m}, head output is:
  Y_i = sum_{j=1}^n alpha_{i,j} * V(j, X_j)
  (alpha_{i,1}, ..., alpha_{i,n}) = softmax(<Q(i, X_i), K(1, X_1)>, ..., <Q(i, X_i), K(n, X_n)>)
A one-layer transformer sums all h heads in parallel and decodes:
  [Z_1, ..., Z_n]^T = sum_{t=1}^h SA_{Q_t, K_t, V_t}([psi_in(1, X_1), ..., psi_in(n, X_n)]^T)
  tau_i = psi_out(i, psi_in(i, X_i) + Z_i)
Precision p means all embedding functions (Q_t, K_t, V_t, psi_in) and head outputs can be rounded to p-bit rationals without changing the mapping. Note: the formulation uses full non-causal summation j = 1..n in SA_{Q,K,V}, though the induction task only queries previous tokens for the final position 2k+1 in the proof.

## kv_handling
Not applicable / not stated as a KV cache mechanism. In Section 2 (p. 2), each head defines static key and value embedding functions K(j, X_j) and V(j, X_j) applied to the input encodings psi_in(j, X_j) for all positions j = 1..n in a single forward pass; there is no KV caching, cache freezing across rounds, or remote KV read budget.

## sparse_or_dense
Dense — standard softmax attention over all n input tokens j = 1..n (no sparsity, top-k, or block selection).

## value_conditioned_routing
No — all h heads in the one-layer transformer execute in parallel using queries Q_t(i, X_i) determined solely by position i and input token X_i; no head or round conditions its query on the values retrieved by another head.

## within_layer_iterations
No — strictly 1 round (h parallel heads summed together as Z_i = sum_{t=1}^h Y_{t,i}).

## experiments
None (purely theoretical paper; no experiments run). In Section 1 (p. 1), it cites Bietti et al. (2023) as having "empirically found it difficult to train one-layer transformers to successfully solve the induction heads task under a certain data generation model, but training two-layer transformers was possible."

## theory
Theorem 1 (p. 3): "If a one-layer transformer with h self-attention heads, embedding dimension m, and p bits of precision solves the induction heads task for input sequences of length n over a three-symbol alphabet, then hmp = \Omega(n)."
Proof technique (p. 3 & Appendix A, p. 5): Reduction from one-way communication problem INDEX (Alice holds f in {0,1}^k, Bob holds i^* in [k], requiring >= k bits of one-way communication). On input sigma = (e_1, f_1, ..., e_k, f_k, ?) of length n = 2k + 1 over Sigma = {0, 1, ?}, where e_i = ? if i = i^* and 0 otherwise, the output at position 2k+1 is f_{i^*}. Decomposing each head's output Y_{2k+1} = (A + B)/(Z_A + Z_B) into Alice-known sums (A, Z_A over f_i) and Bob-known sums (B, Z_B over e_i and ?), Alice sends r_hat ≈ A/Z_A and s_hat ≈ log(Z_A) rounded to 3p bits per coordinate/head (C*h*m*p bits total), allowing Bob to approximate Y_{2k+1} within error 2^{-p} (Appendix A). Thus hmp >= k/C = (n-1)/(2C) = Omega(n).
Cited companion theory (p. 1-2): Two-layer transformers achieve O(1) heads, O(1) dim, O(log n) precision (Bietti et al., 2023; Sanford et al., 2024); Sanford et al. (2024) give conditional lower bounds for Omega(log k)-layer transformers on k-hop induction heads; Peng et al. (2024) give an average-case communication-complexity lower bound for 1-layer transformers on 2-hop function composition.

## claims_already_covered
Partially motivates Claim (4) ("rounds of adaptive access per layer" as a resource alongside depth and cache size) from the negative side, but does NOT cover any of Claims (1)-(6) directly. Specifically, it proves that 1 round of parallel multi-head attention (a 1-layer transformer) fails on 1-hop induction heads unless hmp = Omega(n), whereas 2 sequential layers succeed with O(log n) size. It does not consider within-layer multi-round adaptive access, sparse top-k routing, KV cache reuse, or k-hop pointer chasing (though it cites Sanford et al. 2024 for k-hop). Claims (1), (2), (3), (5), and (6) are completely untouched.

## differentiators
1. Standard single-round parallel dense attention vs. multi-round value-conditioned sparse attention: the paper studies standard 1-layer transformers where all h heads run in parallel in one shot from fixed input embeddings, not iterative within-layer re-routing.
2. Dense full-sequence softmax vs. budgeted top-k sparse KV access: the paper models exact softmax over all n positions with no sparsity, top-k selection, or KV read budget B.
3. Depth (2 layers) vs. within-layer adaptive rounds: the paper's positive contrast is a 2-layer transformer (recomputing/passing representations to a second layer's K/V), whereas our idea keeps one layer's KV cache frozen and gains adaptivity solely by updating the query q_{t+1} = q + W_t o_t across T rounds.
4. 1-hop induction heads only (in the theorem) vs. general k-hop / long-context sparse LM modeling, GQA head chaining, and cheap indexer re-ranking.

## useful_for_us
1. Clean theoretical foil for Claim (4): provides the exact communication-complexity formalization (1-way INDEX reduction) showing why parallel heads in 1 layer cannot solve even 1-hop pointer chasing in O(polylog n) width/precision, because non-adaptive parallel heads only multiply communication bandwidth linearly (hmp) without adding rounds of adaptive access.
2. Concrete construction/gadget to cite and analyze: the interleaved sequence sigma = (e_1, f_1, ..., e_k, f_k, ?) over {0, 1, ?} is a minimal, crystal-clear testbed to prove that a 2-round Read-then-Route layer (with frozen KV, top-1 or sparse attention, and value-conditioned q_2 = q_1 + W_1 o_1) breaks the 1-layer Omega(n) lower bound with O(1) heads, O(1) dim, and O(log n) precision: round 1 reads e_{i^*} = ? and retrieves positional/next-token info into o_1 to form q_2 targeting position 2i^*, and round 2 reads f_{i^*} directly!
3. Pointers to Sanford et al. (2024) for k-hop induction heads and Peng et al. (2024) for 2-hop function composition as standard theoretical benchmarks for multi-round/adaptive-access lower and upper bounds.

## papers_to_follow_up
- Transformers, parallel computation, and logarithmic depth (Clayton Sanford, Daniel Hsu, Matus Telgarsky, ICML 2024)
- On limitations of the transformer architecture (Binghui Peng, Srini Narayanan, Christos Papadimitriou, arXiv:2402.08164, 2024)
- Representational strengths and limitations of transformers (Clayton Sanford, Daniel Hsu, Matus Telgarsky, NeurIPS 2023)
- Birth of a transformer: A memory viewpoint (Alberto Bietti, Vivien Cabannes, Diane Bouchacourt, Herve Jegou, Leon Bottou, NeurIPS 2023)

## quotes
> "A simple communication complexity argument proves that no one-layer transformer can solve the induction heads task unless its size is exponentially larger than the size sufficient for a two-layer transformer." (p. 1)

> "By 'size', we mean the product of the number of self-attention heads h, the embedding dimension m, and the number of bits of precision p used by the transformer. By 'very large', we mean that hmp = \Omega(n), where n is the size of the input." (p. 1)

> "we note that when |\Sigma| \leq n, there is a two-layer transformer that solves the induction heads task with h = O(1), m = O(1), and p = O(\log(n)) (Bietti et al., 2023; Sanford et al., 2024)." (p. 2)

> "Conditional lower bounds for the k-hop (for general k, mentioned above) were given by Sanford et al. (2024) for \Omega(\log k)-layer transformers, assuming the 1-vs-2 cycle conjecture in the Massively Parallel Computation model (Im et al., 2023)." (p. 2)

> "Theorem 1. If a one-layer transformer with h self-attention heads, embedding dimension m, and p bits of precision solves the induction heads task for input sequences of length n over a three-symbol alphabet, then hmp = \Omega(n)." (p. 3)

> "In total, Alice sends just Chmp bits to Bob, and after that, Bob computes the output of the transformer and hence determines f_{i^*}, thereby solving the INDEX problem. Since every protocol for INDEX must require Alice to send at least k bits, we have hmp \geq k/C = (n - 1)/(2C) = \Omega(n)." (p. 3)
