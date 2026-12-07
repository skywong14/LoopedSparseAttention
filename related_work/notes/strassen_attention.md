# Strassen Attention, Split VC Dimension and Compositionality in Transformers  (`strassen_attention`, arXiv 2501.19215)

**Overlap:** low — The overlap is low and purely at the problem-motivation level: both papers target the inability of a single standard attention layer to solve 2-hop compositional / pointer-chasing tasks (specifically Function Composition h(g(x)) and relation composition), and both seek single-layer solutions without stacking extra Transformer layers. Mechanistically, there is zero overlap: Strassen attention uses dense, non-causal, single-pass 3-token interactions via pairwise dot-product factorization and Hadamard value products in O(n^omega * d) time and O(n^2) space, whereas Read-then-Route uses causal, sparse top-k KV selection over T sequential adaptive rounds with value-conditioned query updates.

## summary
Kozachinskiy et al. introduce the Splitting VC dimension (split-VC) to prove expressivity lower bounds for one-layer standard-attention (and mixed standard+triangular) softmax Transformers that hold even with infinite-precision real arithmetic, proving that sub-polynomial-size one-layer standard Transformers cannot solve Function Composition, Match3, Binary Relation Composition, or Quotient Binary Relation Composition. To overcome these limits without paying the O(n^3) runtime of third-order tensor attention (Sanford et al., 2023), they propose Strassen attention, a dense triplet attention mechanism whose logit f_i g_j + g_j h_k + h_k f_i decomposes into pairwise dot products, enabling O(n^omega * d) sub-cubic time and O(n^2) space via matrix multiplication while aggregating Hadamard products v_j * v_k. They prove a constant-size one-layer Strassen Transformer solves all four tasks and confirm empirically on 1-layer toy benchmarks (n <= 64) that Strassen attention achieves near-100% accuracy and faster, more stable training than third-order attention, while hitting GPU bottlenecks for d >= 512 and n > 1600.

## mechanism
Given input sequence x_1, ..., x_n in R^d, Strassen attention projects each token into five vectors using W^f, W^g, W^h, V_1, V_2 in R^{d x d}: f_i = W^f x_i, g_j = W^g x_j, h_k = W^h x_k, v_j = V_1 x_j, v_k = V_2 x_k. It computes triplet attention weights a_{ijk} = Softmax_{j,k}((f_i g_j + g_j h_k + h_k f_i) / sqrt(d)) (summed over all j, k in [n]^2) and outputs a_i = sum_{j,k=1}^n a_{ijk} (v_j * v_k), where * is the Hadamard (element-wise) product. Because the logit decomposes into pairwise dot products, setting X_{ij} = exp(f_i g_j / sqrt(d)), Y_{jk} = exp(g_j h_k / sqrt(d)), Z_{ki} = exp(h_k f_i / sqrt(d)), and Y_hat_{jk} = exp(g_j h_k / sqrt(d)) * (v_j * v_k) yields a_i = (X Y_hat Z)_{ii} / (X Y Z)_{ii}, reducing computation from O(n^3) to O(n^omega * d) time (where omega < 2.372 is the matrix multiplication exponent) and O(n^2) space.

## kv_handling
Non-causal bidirectional sequence-to-sequence layer; no causal LM KV cache. All 5 per-token projections (f_i, g_i, h_i, v_{1,i}, v_{2,i}) are computed in parallel from the layer input x_i, forming dense n x n pairwise exponential matrices X, Y, Z and an n x n x d tensor Y_hat (O(n^2) space). Causal masking / KV cache freezing are not stated.

## sparse_or_dense
Dense. Sums over all n^2 pairs (j, k) in [n]^2 using dense n x n matrix multiplications (O(n^2) space, O(n^omega * d) time); no sparse attention or top-k selection is used.

## value_conditioned_routing
No. All triplet scores (f_i g_j + g_j h_k + h_k f_i) / sqrt(d) are computed in one parallel pass from the input projections f, g, h before any values v_j, v_k are read or combined; which tokens are attended to never depends on previously read values.

## within_layer_iterations
No. Single-shot parallel triplet attention (1 pass per layer; all theorems and experiments use a 1-layer Transformer with no iterative rounds).

## experiments
Models & setup: 1-layer Transformers (no layer norm in attention; AdamW lr=1e-3; BCE loss; median over 8 seeds; 90/10 train/val split of 50,000 synthetic examples per task). Baselines: Standard attention (Vaswani et al., 2017), Third-Order attention (Sanford et al., 2023), Triangular attention (Bergen et al., 2021), and Strassen attention. Tasks & scales (Table 5): (1) Function Composition (f(f(0))=0): n in [25, 30] (+1 query token), d=16, h=1, B=2500, 1000 epochs, p=0.3; (2) Binary Relation Composition (R o R): m in [6, 8] (n=m^2 in [36, 64]), P=32.5%, d=16, h=1, B=2500, 200 epochs, p=0.3; (3) Match3 (mod M=37): n in [30, 35], d=128, h=2, B=2500, 500 epochs, p=0.4; (4) Quotient Binary Relation Composition (R^T o R / col): m in [6, 8] (n=m^2 in [36, 64]), P=43.3%, d=16, h=1, B=2000, 3000 epochs, p=0.3. Key accuracy/speed results (Fig. 3, plots only, exact numeric tables not stated): Strassen and Third-Order are the only mechanisms reaching high (~1.0) test accuracy across all 4 tasks; Standard fails on all 4 tasks; Triangular succeeds fastest on Binary Relation Composition but fails on Quotient Binary Relation Composition and cannot run on Function Composition or Match3 without matrix restructuring. Strassen trains faster (epochs/min and time-to-peak) than Third-Order on all tasks, matches Standard's epochs/min on Function Composition and Quotient Binary Relation Composition, and is more stable during training than Third-Order. Compute/memory benchmarks on NVIDIA RTX A6000 (Sec. 8, Fig. 4, n=4 to 16,384, batch size 1): Strassen hits 100% GPU usage / computational bottlenecks for d >= 512 and n > 1600; Third-Order hits bottlenecks earlier (d=64 or 128, n > 1600); Standard and Triangular (N=Nodes x Nodes) show no GPU memory bottleneck up to d=2048, n=16,384.

## theory
- Definition 3.1: split-VC(f) is the maximum over A subset [n] of the VC dimension of the columns of M^f_A(w_1, w_2) = f(w_1 (+) w_2).
- Theorem 3.2 (Main Theorem): Let T be a one-layer standard-attention Transformer (with infinite-precision real arithmetic) and f: Sigma^n -> {0, 1}. If T computes f in an auxiliary token, then size(T) = max{H, d, P} = split-VC(f)^{Omega(1)}.
- Theorem 3.4 (via Lemma 3.5: split-VC(Ind_n) >= n): Any one-layer standard-attention Transformer with size(T) = n^{o(1)} cannot solve the function composition task.
- Theorem 3.6 (via Lemma 3.7: split-VC(Sum2[l, 2l]) >= l/2 for even l): Any one-layer standard-attention Transformer with size(T) = n^{o(1)} cannot solve Match3[n, m] for m = 2n - 2.
- Theorem 3.8 (via Lemma 3.9: split-VC(Disj_m) >= m): Any one-layer standard-attention Transformer with size(T) = n^{o(1)} cannot solve the binary relation composition task.
- Theorem 4.1: Strassen attention layer can be implemented in O(n^omega * d)-time, where omega is the matrix multiplication exponent (and O(n^2) space, p. 3).
- Theorem 4.2: Function composition, binary relation composition, and Match3[n, poly(n)] can be solved by a one-layer constant-size Strassen attention Transformer.
- Theorem 5.1: Quotient binary relation composition is solvable by a one-layer constant-size Strassen-attention Transformer, but cannot be solved by any one-layer Transformer with n^{o(1)} standard-attention heads, n^{o(1)} triangular-attention heads, n^{o(1)} embedding dimension, and n^{o(1)}-size output MLP.

## claims_already_covered
(1) Not covered: Strassen attention is dense (no top-k budget B or multi-round routing). (2) Not covered: no sparse attention or long-context softmax dilution experiments; all attention variants are dense. (3) Not covered: no indexer scan, candidate pool, or block summaries; Strassen costs O(n^omega * d) time and O(n^2) space. (4) Not covered directly as adaptive rounds/cache size: Strassen proves 1-layer lower bounds (even at infinite precision) on 2-hop pointer chasing (Function Composition / Ind_n), Match3, Binary Relation Composition, and Quotient Binary Relation Composition via split-VC, and solves them by upgrading from pairwise to dense triplet attention rather than adding adaptive KV-read rounds. (5) Not covered: Strassen computes non-causal global triplet interactions via pairwise dot products (f_i g_j + g_j h_k + h_k f_i) implemented via dense matrix multiplication X Y Z (and X Y_hat Z), rather than order-agnostic sequential backward hops from position i. (6) Not covered: no pretrained causal LM, no GQA head chaining, and no plug-in for DSA/NSA/MoBA/QSA.

## differentiators
Read-then-Route is a causal, sparse, sub-linear remote-KV mechanism that splits a per-query budget B into T sequential adaptive rounds inside a single layer, where round t+1's query q_{t+1} = q + W_t o_t is conditioned on the values read in round t. By contrast, Strassen attention is a dense, non-causal, single-pass triplet-attention mechanism that computes all n^2 pairwise-summed triplet logits in parallel without any value-conditioned routing or sparsity, incurring O(n^2) space and O(n^omega * d) time (hitting GPU limits above n=1600, d>=512) and requiring training from scratch rather than plugging into pretrained GQA LLMs. Furthermore, Read-then-Route scales to arbitrary k-hop pointer chasing via T rounds of standard pairwise attention, whereas Strassen attention is fixed to 3-token interactions unless extended to higher-order tensors.

## useful_for_us
(1) The Function Composition task (h(g(x)) / f(f(0))=0 and its Boolean version Ind_n) is an exact 2-hop pointer-chasing primitive and clean synthetic testbed (Sec. 7.1.1, n in [25,30], 50k examples) where 1-layer standard attention provably fails. (2) Their split-VC dimension proof technique (Theorem 3.2) proves 1-round standard attention cannot do 2-hop pointer chasing even at infinite precision (stronger than finite-bit communication-complexity bounds), which is useful context for motivating adaptive multi-round KV reads as a distinct resource. (3) Helps delineate what sparse 2-round Read-then-Route can vs. cannot solve: 2-round adaptive sparse attention naturally solves 2-hop pointer chasing (Function Composition) in O(1) KV reads per round, whereas Match3 and dense Binary Relation Composition (Disj_m) require checking all pairs simultaneously rather than following a single value-conditioned pointer.

## papers_to_follow_up
- On limitations of the transformer architecture (Peng, Narayanan, & Papadimitriou, 2024, arXiv:2402.08164)
- Representational Strengths and Limitations of Transformers (Sanford, Hsu, & Telgarsky, NeurIPS 2023)
- Systematic generalization with edge transformers (Bergen, O'Donnell, & Bahdanau, NeurIPS 2021)
- Separations in the Representational Capabilities of Transformers and Recurrent Architectures (Bhattamishra, Hahn, Blunsom, & Kanade, 2024, arXiv:2406.09347)
- Theoretical limitations of self-attention in neural sequence models (Hahn, TACL 2020)
- Faith and fate: Limits of transformers on compositionality (Dziri et al., NeurIPS 2023)

## quotes
> "Since previous results establishing limitations for softmax transformers are based on communication complexity, they only apply to transformers that store numbers with relatively few precision bits." (=== page 3 ===)

> "we present and study Strassen attention, a variation devised to be sensitive to interactions between triplets of tokens without sacrificing too much efficiency. In contrast to previous similar attention mechanisms that required running time n3 for inputs of length n, our mechanism enjoys n2 space and sub-cubic running time, making it more scalable." (=== page 3 ===)

> "Theorem 3.2. Let T be a one-layer standard-attention Transformer and let f : Σn →{0, 1} be a Boolean function. If T computes f in an auxiliary token, then size(T) = split-VC(f)Ω(1)." (=== page 6 ===)

> "Theorem 3.4. Let T be any one-layer standard-attention Transformer with size(T) = no(1). Then T cannot solve the function composition task." (=== page 8 ===)

> "The crucial difference is that Strassen attention is computed using pairwise dot-products of vectors in the triplet, while the third-order involves coordinates products of all 3 vectors. This allows us to decompose Strassen attention scores in a way that reduces the whole layer to the product of a constant number of n × n matrices." (=== page 10 ===)

> "although the main goal of our work was to gain a deeper theoretical understanding of the abilities of the Transformer, our conclusions are limited by using toy tasks." (=== page 23 ===)
