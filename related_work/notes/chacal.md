# Chain and Causal Attention for Efficient Entity Tracking (ChaCAL) — Fagnou, Caillon, Delattre, Allauzen (Université Paris Dauphine-PSL), arXiv 2410.05565v1, 7 Oct 2024  (`chacal`, arXiv 2410.05565)

**Overlap:** medium — Shared ground: the motivation (chains of dependencies / k-hop pointer chasing inside one layer), the claim that depth is the bottleneck under standard attention (log2(n+1) layers, from pointer doubling), and the proposal to do multi-hop retrieval within one attention layer over a frozen KV computed once from the layer input. The toy task is essentially our k-hop pointer-chasing benchmark.

The mechanisms differ in every respect that matters for our claims:
- ChaCAL is dense; we are top-k sparse.
- ChaCAL is linear (a geometric sum of A^k); we have discrete rounds with a nonlinear softmax/top-k re-selection.
- ChaCAL is not value-conditioned. Hop k from position i follows the fixed attention rows of intermediate tokens (A^k propagation). Our hops are always initiated from the current position with a query updated by the values read so far.
- ChaCAL has no read budget, indexer or KV-read accounting.

ChaCAL is therefore the prime representative of the 'A^k-style propagation' baseline in our claim (5), and a direct competitor on the pointer-chasing / entity-tracking claims in (4).

## summary
The paper treats entity/state tracking as following a chain of dependencies through a DAG. Under a heuristic assumption (each attention layer has 'receptive field 1' in the dependency graph), it argues that a standard transformer needs at least ceil(log2(depth(G)+1)) layers, because parallel attention can at best double the reachable chain length per layer (pointer doubling). To get around this, ChaCAL views the attention matrix A as an adjacency matrix and replaces Y = AV with a geometric sum over powers of A: Y = (1-γ) A (I-γA)^{-1} V. This is the fixed point of the linear map f(Z) = A(γZ + (1-γ)V). Because A is lower-triangular under causal masking, the output comes from a triangular solve rather than an explicit inverse: torch.linalg.solve_triangular during training and forward substitution during decoding. The method is dense and linear. It never selects tokens, A is computed once from the layer input, and no query is updated from the values it reads. Experiments are small GPT-2-style models. On a synthetic pointer-chasing toy task (n=128, chain length 15), 1 ChaCAL layer reaches 100% where standard models need 4–5 layers. On the 'boxes' entity-tracking dataset (Kim & Schuster 2023 / Prakash et al. 2024, made harder), 2 layers with ChaCAL in layer 2 score 99.1% exact match on the advanced version, against 97.0% for a 5-layer standard model. Fine-tuning pretrained GPT-2 with ChaCAL on OpenWebText gives perplexity 21.46, against 20.15 for standard fine-tuning.

## mechanism
Standard head (Eq. 1–2, p.2): A = Softmax((XWq)(XWk)^T / sqrt(dk) + M), Y = A X Wv = A V, where M is the causal mask (strict upper triangle set to -inf).

Intuition (p.4): treat A as an adjacency matrix. A^2 captures paths of length 2, A^3 paths of length 3, and so on. A + A^2 + A^3 + ... = A(I - A)^{-1} if the series converges.

ChaCAL (Eq. 5, p.5): Y = (1 - γ) · A (I - γA)^{-1} V, with γ ∈ [0,1). Expanded, this is (1-γ)(A + γA^2 + γ^2 A^3 + ...)V, so k-hop paths get weight γ^{k-1}. γ=0 gives standard attention, γ≈1 gives full ChaCAL. γ=0.9 is the default; anything in 0.8–1 works (App. C: 100% accuracy for γ ≳ 0.5, fastest convergence near 0.9, unstable for γ ≥ 0.98). 'in practice we remove the diagonal part of the adjacency matrix in the inverse' (self-attention edges are dropped inside the inverse).

Fixed-point view (Eq. 6, p.5): Y is the fixed point of f(Z) = A·(γZ + (1-γ)V). The paper notes that 'the absence of nonlinearity in f limits the expressiveness'.

Computation (Eq. 7–9, p.5): solve BY = C with B = I - γA and C = (1-γ)AV. B is lower-triangular and invertible for γ<1. Training uses torch.linalg.solve_triangular. Inference uses forward substitution, one row per decoded token: y_t = (1/B_tt)[C_t - Σ_{i<t} B_{t,i} y_i] (the paper's Eq. 8 has a typo, 'B_{m,i}'). A block form lets the prompt be solved first and the continuation tokens second: B0 Y_{1:t} = C_{1:t}; B2 Y_{t:t+k} = C_{t:t+k} - B1 Y_{1:t}.

Architecture: drop-in replacement of the attention operator in GPT-2 layers. For boxes, a standard layer comes first and ChaCAL is the second layer, because one layer is needed to 'understand what each sentence means' first. For language modelling, ChaCAL replaces attention in all layers with γ=0.9 (p.8: 'our model with γ = 0.9 across all layers').

## kv_handling
K, Q and V are computed once from the layer input X, as in a standard layer. A is built once and then frozen. Multi-hop propagation reuses the same A and V; nothing is re-read with a new query. During decoding, Eq. 8 needs B_{t,i} = -γA_{t,i} for all i<t (i.e. the full dense attention row of token t) plus all previously computed outputs y_i, i<t. That means past layer outputs Y must be stored per head in addition to the KV cache. The paper does not call this a cache and does not discuss memory cost; it only says the method 'differs between training and inference'. Per-token decode cost is O(t), the same as dense attention plus a weighted sum over past outputs. No sparsity, KV compression or remote-read budget is discussed. Efficiency claims are about needing fewer layers, not about KV reads. Scalability to larger models is listed as a limitation (p.9).

## sparse_or_dense
Dense. A is the full causal softmax matrix. No top-k, block selection, indexer or sparsity of any kind. Sparse attention is not mentioned.

## value_conditioned_routing
No. The weights of every hop come from the same matrix A, which depends only on the layer input X through Q and K. Values V are propagated linearly through powers of A, Y = (1-γ)Σ_k γ^{k-1} A^k V, and never feed back into which tokens are attended. Hop 2 from position i goes to j and then follows A[j,:], i.e. token j's own precomputed attention row (its query against the keys), not a query refined at i from what was read. This is exactly the A^k-style propagation that our claim (5) contrasts with. The paper itself says the operator is linear, the fixed point of f(Z)=A(γZ+(1-γ)V).

## within_layer_iterations
Implicitly infinite hops within one layer, in closed form: a geometric series of A powers with decay γ, solved exactly as a triangular linear system. There is no discrete number of rounds T, no per-round query update, no per-round selection and no nonlinearity between hops. The paper links this to looping or weight-sharing work (Reid et al. 2021 Subformer; Wang & Li 2024; Bai et al. 2019 DEQ) through the fixed-point view.

## experiments
All models are GPT-2 style, each trained on a single A40 or A100 GPU with mixed precision.

(1) Toy pointer-chasing (Sec. 5.1). Sequence length n=128 in 16 blocks of k=8. Block 1 holds random values; each later block holds shuffled indices into the previous block. The target at each position is the reference chain [x_k, x_{x_k}, ...], with longest chain 15, so Theorem 1 predicts L ≥ log2(16) = 4. Settings: d_model 512, 8 heads, d_inner 2048, 24k steps, data regenerated every epoch, 4 runs. Test accuracy (Table 1):
- Standard L=1: 3.3M params, 49.9%
- L=2: 6.4M, 77.6%
- L=3: 9.6M, 90.9%
- L=4: 12.7M, 98.5% ± 2.7
- L=5: 15.9M, 100%
- ChaCAL L=1: 3.3M, 100%, reached in 3 epochs

(2) Boxes entity tracking (Sec. 5.2). Based on Kim & Schuster 2023 with Prakash et al. 2024's changes. Operations per example raised from 12 to 32, and the model predicts the contents of all boxes. The advanced version always uses implicit 'Move the contents of Box X to Box Y', keeps only half the boxes non-empty, and draws the number of operations log-uniform in 1–31. Exact match (Table 2), default / advanced:
- Standard L=2: 45.1% / 58.8%, time ×1.00
- L=3: 65.3% / 84.8%, ×1.46
- L=4: 83.7% / 94.3%, ×1.90
- L=5: 84.6% / 97.0%, ×2.37
- ChaCAL 2 layers (ChaCAL in layer 2): 70.6% ± 13.8 / 99.1% ± 0.7, ×1.36
'ChaCAL is 1.75 times faster than a 5-layered transformer'. On the default version ChaCAL beats L=2–3 but not L=4–5.

(3) Language modelling (Sec. 5.3). Pretrained GPT-2 (d 768, 12 heads) fine-tuned on a 500k-row OpenWebText subset for 10k steps. Perplexity (Table 3): pretrained 23.78, standard fine-tuned 20.15, ChaCAL fine-tuned 21.46.

Not tested: context lengths beyond 128 on the toy task (boxes lengths are only implied by the examples), sparse baselines, long-context benchmarks, and larger models. The authors observe slower early convergence and higher variance with ChaCAL.

## theory
Theorem 1 (p.4), verbatim: 'Given an entity tracking task instance, let G be its corresponding computational graph as defined in Section 3.1. We assume that each attention layer has a receptive field equal to 1 in the computational graph. Then a transformer model requires a minimum of Lmin(G) attention layers to solve the task, with: Lmin(G) = ⌈log2(depth(G) + 1)⌉ (4) where we define depth(G) as the length of its longest path.'

Footnote 1 on the assumption (p.4): 'In other words, a layer cannot make the connection between two nodes of the computational graph that are not directly connected.'

Proof (App. A, pp.11–12) is an informal induction. Take the longest path P = (v1, ..., vn). After L layers each node integrates information along 2^L − 1 steps. At layer L+1, v_i can query v_{i+2^L}, which already summarises (v_{i+2^L}, ..., v_{i+2^{L+1}−1}). This is pointer doubling, and it gives Lmin = ⌈log2(n+1)⌉.

App. B admits the assumption is heuristic and hard to formalise: 'in case the model overfits, the model might manage to "skip" nodes ... it could use attention to gather information about the whole sequence, and then use the feedforward layer to sort out ... This is never optimal unless the model is largely over-parametrized. This complicates the formalization of the assumption.' It also contrasts O(L) sequential steps with O(log L) for parallel transformers.

No formal theorem is given for ChaCAL's own expressivity. The single-layer solution is argued by intuition (the path sum A(I−A)^{-1}) and shown empirically. There are no communication-complexity or circuit lower bounds and no results on rounds of adaptive access.

## claims_already_covered
(1) Equal-budget multi-round vs one-shot top-k: not covered. No sparsity or budget.
(2) Sparse vs dense multi-round 2x2: not covered. ChaCAL is dense multi-hop only; there is no softmax-dilution analysis and no long context.
(3) Cheap re-routing / indexer reuse: not covered.
(4) Rounds of adaptive access per layer as a resource: partially. The paper gives the depth lower bound ⌈log2(depth(G)+1)⌉ for chain-following under the 'receptive field 1' assumption, and shows empirically that one multi-hop layer replaces about log2(n) layers. It does not frame per-layer adaptive rounds as a resource with formal trade-offs against depth or cache size, and the bound is informal.
(5) Order-agnostic hops from the current position: not covered. ChaCAL is the opposite design (A^k propagation through intermediate tokens' own attention rows). Ordering and generalisation to non-causal settings are discussed only as an efficiency limit (the triangular solve needs causal A).
(6) Plug-in for sparse attention / converting GQA heads in a pretrained model: weakly related. They swap ChaCAL into pretrained GPT-2 and fine-tune (PPL 21.46 vs 20.15), showing that operator replacement in a pretrained model is viable but at a perplexity cost. No zero-init or gating; γ is fixed at 0.9 rather than starting from γ=0.

## differentiators
1. Value-conditioned routing. ChaCAL's hop-2 target depends on the intermediate token's own query/key pattern computed from X. Ours depends on q + W_t o_t, i.e. on the values retrieved at the current position. ChaCAL cannot express 'read v_j, then use the content of v_j combined with my query to decide where to look next' unless token j already pointed to the right place from its own input.
2. Sparse and budgeted. We use top-(B/T) per round with exact or indexer scores and count remote KV reads. ChaCAL reads the full context once per row and additionally needs all past outputs y_i during decoding.
3. Discrete nonlinear rounds vs a linear closed form. Softmax and top-k at each round let us denoise (claim 2). ChaCAL's γ^{k-1}-weighted sum over all path lengths mixes hops and dilutes, and the authors themselves note that linearity 'limits the expressiveness'.
4. Order-agnostic hops. Each of our hops starts from the current position and can read any earlier token whatever the chain's direction or positions. ChaCAL's path sum only composes edges that already exist in A; the doubling argument and the toy task assume each node's pointer is locally computable.
5. Different inference cost profile. ChaCAL needs forward substitution over stored past outputs. Ours needs only the KV cache plus T small selection rounds.
6. Zero-init. We start from the pretrained behaviour (W_t=0); ChaCAL hard-replaces the operator (γ=0.9) and loses perplexity. Note that γ=0 would recover standard attention, so a learned or annealed γ initialised at 0 would be the fair comparison. The paper suggests adaptive γ only as future work.

## useful_for_us
- Baseline: ChaCAL is a must-cite and ideally a must-run baseline for the 'A^k propagation' alternative in claim (5). It is easy to implement: Y = solve_triangular(I - γA_offdiag, (1-γ)AV), γ=0.9, with the diagonal removed inside the inverse.
- Task: their toy pointer-chasing task (n=128, 16 blocks of 8 shuffled indices into the previous block, chain length 15; predict the reference chain at every position) is a ready-made k-hop benchmark. Scaling n or block count gives arbitrarily deep chains, so we can test 1-layer multi-round sparse vs 1–5-layer standard vs 1-layer ChaCAL. Reference numbers: Standard 49.9 / 77.6 / 90.9 / 98.5 / 100% for L=1–5; ChaCAL 1L 100%.
- Task: the boxes dataset, advanced version (implicit moves, 1–31 operations log-uniform, predict all boxes), for natural-language entity tracking. Reference: 2-layer ChaCAL 99.1% vs 5-layer standard 97.0%. Training on a log-uniform number of operations was 'important for making all the models learn the task faster and more consistently' — a curriculum trick worth reusing.
- Design point to emphasise: a value-conditioned version should handle chains where the pointer must be computed from query and retrieved content together, which ChaCAL's A^k cannot do. We should build such a variant of the toy task, e.g. a query-dependent key or composite lookup where the next address = f(query, retrieved value) and is not locally stored at the intermediate token.
- Theory: cite Theorem 1 as prior informal evidence for the log-depth pointer-doubling bound. Our formal treatment of 'rounds per layer' should strengthen it, since their assumption is admittedly heuristic (App. B).
- Caution: on fine-tuning a pretrained LM their replacement cost +1.3 perplexity (21.46 vs 20.15), which motivates our zero-init design.

## papers_to_follow_up
- Multi-Hop Attention Graph Neural Network (MAGNA) — Wang, Ying, Huang, Leskovec, IJCAI 2020/2021 (arXiv 2009.14332)
- Entity Tracking in Language Models — Kim & Schuster, ACL 2023
- Fine-tuning Enhances Existing Mechanisms: A Case Study on Entity Tracking — Prakash et al., 2024 (arXiv 2402.14811)
- Code Pretraining Improves Entity Tracking Abilities of Language Models — Kim, Schuster, Toshniwal, 2024
- Deep Equilibrium Models — Bai, Kolter, Koltun, NeurIPS 2019
- Subformer: Exploring Weight Sharing for Parameter Efficiency in Generative Transformers — Reid et al., EMNLP Findings 2021
- ResidualTransformer: Residual Low-Rank Learning with Weight-Sharing for Transformer Layers — Wang & Li, ICASSP 2024
- Implicit Representations of Meaning in Neural Language Models — Li, Nye, Andreas, ACL 2021
- Causal Reasoning of Entities and Events in Procedural Texts — Zhang et al., EACL Findings 2023

## quotes
> p.1 (abstract): "we identify a theoretical constraint, showing that transformers require at least log2(n + 1) layers to handle entity tracking with n state changes"

> p.4: "Theorem 1 ... We assume that each attention layer has a receptive field equal to 1 in the computational graph. Then a transformer model requires a minimum of Lmin(G) attention layers to solve the task, with: Lmin(G) = ⌈log2(depth(G) + 1)⌉"

> p.4: "The power of this matrix, A2, captures paths of length 2, A3 captures paths of length 3, and so on. ... A + A2 + A3 + · · · ... has a closed form formula: A(I −A)−1."

> p.5: "Y = (1 −γ) · A(I −γA)−1V ... in practice we remove the diagonal part of the adjacency matrix in the inverse, which corresponds to a token attending to itself"

> p.5: "Our algorithm can be interpreted as finding the fixed point of the following linear function: f(Z) = A · (γZ + (1 −γ)V). While the absence of nonlinearity in f limits the expressiveness of this layer, the benefit lies in the computationally efficient closed-form solution"

> p.8: "the high computational efficiency of our method mainly relies on the attention matrix being lower-triangular, which is only the case in decoder transformers for causal language modeling."
