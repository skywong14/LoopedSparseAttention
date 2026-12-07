# Graph Machine: Towards Better Pretraining via Edges (Lintai Hou, arXiv 2609.02881v1, 2 Sep 2026)  (`graph_machine`, arXiv 2609.02881)

**Overlap:** medium — What we share: both do multi-hop, pointer-chasing-style sparse retrieval inside a single sparse layer, with very small per-query KV read budgets, aimed at replacing dense attention. GM explicitly frames attention and referral as pointer operations and composes hops within a layer (r referral steps). A reviewer could therefore cite it against our 'multi-hop within a layer' novelty and against claim (4)'s pointer-chasing framing.

Where the mechanisms differ: (i) GM's hops compose stored edges, an A^l propagation over pointers that other tokens computed in earlier layers. Our hops are query-initiated re-routing from the current position over a frozen KV, with q_{t+1} = q + W_t o_t. (ii) GM's second hop depends on the pointers stored at hop-1 nodes, not on the values attended at hop 1. Attention runs once per layer, and its outputs never steer further reads in the same layer. (iii) GM carries persistent cross-layer edge state. Ours is stateless beyond the KV cache. (iv) GM has no top-k over q.k scores in sparse layers; candidates come only from edges (plus optional dense-layer top-k refresh). So the 'value-conditioned routing' core of our idea is not present in GM, and GM is exactly the 'A^k-style propagation' that our claim (5) sets itself against.

## summary
Graph Machine (GM, also called GM-2 in the paper) gives every token a set of k stored edges. Each edge is a pointer-like object: an s1-sparse list of integer target positions (edge indices) plus nonnegative weights that sum to 1. These edge states are passed from layer to layer alongside the node features (the hidden states). A GM sparse layer works in two stages. First come r 'sparse edge referral' (SER) submodules. Each one does a two-hop composition of edges, A' = Sparsify_s1(A1 A2): token i follows its own edge to n2, reads n2's stored edge, and so reaches n3. This is pointer chasing / A^l-style propagation of addresses. Second comes 'sparse edge attention' (SEA). It mixes the stored edges into one edge per KV head, sparsifies each to s4 positions (s4 = 2 or 4), and attends only to those positions. The attention logit adds the scaled q·k score to log(edge weight), as a product of experts. Optionally, SEA's indices and final attention weights then overwrite some of the stored edges ('realignment'). The authors build Qwen3-0.6B-shaped models with the layer pattern [S,S,D,S]x7, so 75% of layers are sparse, and pretrain from scratch on 15.7B FineWeb-Edu tokens at sequence length 4096. Reading 2 of 4096 KV positions per KV head (Theia) costs +0.014 test loss for the best model. Reading 4 (Hyperion) changes loss by -0.003 for the best model, and reduces referral-plus-attention compute by 10-30%. Referral clearly helps compared with no referral: Theia-K24-R3 is 0.026 better than Theia-K24. The paper has no long-context, downstream or sparse-attention baseline experiments. Its only theory is an informal information-theoretic argument.

## mechanism
States (p.3): node features of size n x d, plus edge indices and edge weights of shape n x k x s1 (k edges per node, s1 member positions per edge). Weights are nonnegative and sum to 1 per edge. Initial edges (p.4): each token points to itself and its k-1 nearest preceding tokens, with all weight on that single target.

Sparsify (p.4): coalesce duplicate indices, keep the top-s entries by weight, renormalise. Selection is hard, so only retained weights get gradients.

Mix (p.4): mixing logits are projected from the node features and softmaxed over input edges, giving a matrix M. Temperature scaling is T_tau(a) = a^tau / sum_j a_j^tau. Mixed edges are A~ = T_tau_out(M T_tau_in(A)), followed by Sparsify. tau_in and tau_out are softplus or exp of projections from the node features.

SER (p.4): A' = Sparsify_s1(A1 A2). At the path level, composing (n1 -w1-> n2) with (n2 -w2-> n3) gives (n1 -w1*w2-> n3). Procedure: mix the k stored edges into 2k channels, forming k pairs (e1, e2). Sparsify e1 to s2 and e2 to s3. 'The e1 indices are then used to retrieve the corresponding e2 indices and weights.' This yields up to s2*s3 members, which are sparsified to s1. Optional refresh edges are added before mixing. They are either the initial input edges or 'the top-k indices and normalized weights of the most recent dense-attention layer'. Each sparse layer applies r SER submodules, each doing two-hop referral.

SEA (p.5): mix the k stored edges into g channels (one per KV head) and sparsify each to s4. Then a_ij = softmax_{j in N(i)}( tau q_i^T k_j / sqrt(d_h) + log w_ij ), which is proportional to w_ij exp(tau q_i^T k_j / sqrt(d_h)). Value aggregation and output projection are standard. Optional realignment: the retrieved indices and final attention weights replace a subset of the stored edges. No RoPE in SEA. Each sparse layer is SER x r, then SEA, then MLP, with pre-norm and residual connections.

## kv_handling
Keys and values come from node features as in standard attention. SEA gathers K and V only at the s4 positions named by the mixed edge indices: 2 or 4 per KV head, which is 0.098% or 0.195% of dense causal KV access at n=4096. Besides node features, every layer stores and passes edge states (n x k x s1 integer indices plus float weights). These are updated across layers by referral and realignment, so the 'updates across sparse layers' are to edge (address) states, not to KV vectors directly. Node features are updated by the residual stream as usual. The paper does not discuss a KV cache, inference/decoding memory, or keeping KV frozen within a layer. All experiments are training/test loss at sequence length 4096. A padding token at the start of each sequence 'absorb[s] underflowing edge indices' (p.5).

## sparse_or_dense
Hybrid. 3:1 sparse-to-dense, layer pattern [S,S,D,S]x7. Sparse layers attend to only 2 or 4 positions per KV head, chosen by stored and referred edge indices; there is no scan over all keys. Dense layers are standard full causal attention, and their top-k indices can optionally feed sparse layers as 'dense-refresh' edges.

## value_conditioned_routing
Partly, and in a different sense from ours. Inside a layer, the next address set comes from pointer chasing: hop 2 reads the stored edge indices and weights of the nodes reached at hop 1 (their addresses), not their values or features. SEA attention outputs are never used to choose more positions in the same layer. There is no query update q_{t+1} = q + W o_t, and attention is applied once per layer. The mixing and temperature coefficients that steer which edges are combined are projected from node features; the text does not explicitly say whose features (the current node's is implied). Value information affects routing only indirectly: (a) across layers, because attention updates node features, which then drive the mixing in later layers; and (b) through realignment, where SEA's final attention weights (which depend on q.k) overwrite stored edges for later layers. Routing depends on graph structure built from earlier layers' pointers, not on values read earlier within the same layer.

## within_layer_iterations
Yes for addressing, no for attention. Each sparse layer runs r referral submodules (0-6 'referral steps' in the experiments, e.g. R3 = 3). Each submodule does a two-hop edge composition with mixing and sparsification, followed by a single SEA attention. So the iterations are rounds of address (pointer) composition, not repeated attention reads with an updated query. No weight sharing or looping is described; each referral submodule has its own parameters, adding 9-23% parameters.

## experiments
Backbone: Qwen3-0.6B (596M), trained from scratch, same hyperparameters and seed for every model. Data: random subset of FineWeb-Edu, 15.7B tokens (stated in the abstract), less than one epoch, packed into 4,096-token sequences. Mean document length is 1,035 tokens (sd 1,909), so the effective context is often much shorter than 4096. Layer pattern [S,S,D,S]x7. Settings: k = 16-32 edges; 0-6 referral steps; sparsity budgets (s1,s2,s3,s4) = (2,4,4,2) for 'Theia' or (4,4,4,4) for 'Hyperion'; 8 input-refresh edges; 0-8 dense-refresh edges ('-S' suffix = 8); realignment on.

Hardware: one H100 per run, 53h for Qwen3 and roughly 150-160h for most GLMs; the authors call GLMs 'several times slower' under their prototype implementation. GLMs have 601M-733M parameters and use 62.3-74.7 EFLOPs vs 78.4 for Qwen3 (5-15% less total compute; 10-30% less referral-plus-attention compute).

Final test loss (Table 3): Qwen3 2.587. Changes relative to Qwen3:
- Theia-K24 (no referral): +0.040
- Theia-K32-R2: +0.020
- Theia-K24-R3: +0.014
- Theia-K24-R4: +0.015
- Theia-K16-R4-S: +0.016
- Theia-K16-R6: +0.015
- Hyperion-K32-R1: +0.009
- Hyperion-K24-R3: -0.002
- Hyperion-K16-R3: 0.000
- Hyperion-K16-R3-S: -0.003 (best)
- Hyperion-K16-R4: -0.002

There are no downstream tasks, no long-context or retrieval evaluations, no comparison with other sparse attention methods (NSA/DSA/MoBA etc.), and no inference benchmarks. The only metric is held-out FineWeb-Edu test loss.

## theory
None formal; there are no theorems. The only argument is informal (p.2): 'dynamic, Θ(1)-sized access to a Θ(n)-sized state requires each new token to provide Θ(log n) bits that can be used directly to address'. This gives a taxonomy (Table 1) by state size, access size and dynamic address bits: RNN/SSM Θ(1)/Θ(1); vanilla transformer Θ(n)/Θ(n); sliding window Θ(n)/Θ(1)/O(1) bits; GM Θ(n)/Θ(1)/Θ(log n) bits.

## claims_already_covered
(1) Not covered. There is no equal-budget comparison of multi-round vs one-shot top-k; the only related ablation is referral steps R0 vs R1-R6 at a fixed s4, where referral helps (+0.040 -> +0.014 for Theia).
(2) Not covered. There is no dense multi-round arm and no long context.
(3) Partly related in spirit. GM avoids any indexer scan in sparse layers by generating candidates only through cheap edge composition, and by reusing top-k indices from the most recent dense layer ('dense refresh'). It does not re-rank a candidate pool with an updated query.
(4) Partially overlapping framing only: pointer chasing and Θ(log n) address bits as an architectural primitive. No theorem about rounds of adaptive access vs depth or cache size.
(5) Not covered; GM is the opposite. Its referral is explicitly 'taking an adjacency matrix A and producing A^l', i.e. propagation through other nodes' stored edges.
(6) Not covered. GM is pretrained from scratch, with no plug-in to DSA/NSA/MoBA and no conversion of a pretrained model or of GQA heads.

## differentiators
1) Our next read is conditioned on the values read so far (q_{t+1} = q + W_t o_t). GM's next hop follows pointers stored at the previous hop's nodes, so it is address-conditioned rather than value-conditioned, and its attention is single-shot per layer.
2) Every hop of ours starts from the current query and reads backwards over a frozen per-layer KV cache. GM composes edges (A1 A2), so hop 2 depends on what earlier layers wrote at the intermediate node. That makes GM order-dependent in the A^k sense and requires a persistent n x k x s1 edge state per layer.
3) We keep exact q.k (or indexer) top-k over the whole context. GM's sparse layers can only reach positions within the transitive closure of local initial edges plus dense-layer refresh. Positions far away without a pointer path are unreachable without a dense layer.
4) We target long-context retrieval, plug-in compatibility with existing sparse attention, and conversion of pretrained models. GM tests only 4K-context pretraining loss at 0.6B scale with no downstream tasks.
5) Our mechanism adds a small zero-initialised W_t. GM adds 9-23% parameters (referral projections) and needs custom sparsify kernels, and is several times slower in training.

## useful_for_us
- Results to cite: hybrid 3:1 sparse:dense with only 2-4 KV reads per KV head stays within about 0.01 loss of dense at 0.6B / 15.7B tokens / 4K. This supports the idea that very small per-query budgets suffice when routing is good.
- Design tricks: (a) 'dense refresh', taking top-k indices plus normalised weights from the most recent dense layer as candidate pointers for sparse layers, is a cheap candidate pool that fits our claim (3) re-ranking; (b) adding log(routing weight) to q.k logits as a product of experts; (c) realignment, writing attention-selected indices back as state; (d) a padding token at sequence start to absorb invalid indices; (e) a shifted-softplus temperature T(x) = softplus(x + log(e-1)), so T(0) = 1.
- Ablation pattern to reuse: a number-of-hops sweep (R0-R6) at a fixed attention budget, which showed diminishing or non-monotonic returns beyond about 3.
- Possible baseline: an edge-composition (A^2 pointer-chasing) router as a contrast to value-conditioned re-routing, to show the benefit of our order-agnostic, query-initiated hops on k-hop tasks.
- Positioning: describe GM as 'address-propagation multi-hop' vs our 'value-conditioned multi-hop'.

## papers_to_follow_up
- Lintai Hou. Graph machine: Exploring edge mechanisms as an inductive bias, 2026 (GM-1; ref [5]; no arXiv id given)
- Roy et al. Efficient content-based sparse attention with routing transformers, TACL 2021 (ref [18])
- Yuan et al. Native sparse attention: Hardware-aligned and natively trainable sparse attention, ACL 2025 (ref [19])
- DeepSeek-AI. DeepSeek-V3.2: Pushing the frontier of open large language models, 2025 (ref [20])
- Child et al. Generating long sequences with sparse transformers, 2019 (ref [17])

## quotes
> p.1: "GM uses edges—pointer-like objects updated differentiably by a referral mechanism resembling pointer chasing."

> p.2: "Referral can be understood as neighbors recursively referring to their neighbors for ℓ rounds, as composing ℓ-hop edges into one-hop edges, or as taking an adjacency matrix A and producing A^ℓ"

> p.4: "Each sparse layer applies r edge-referral submodules, each performing two-hop referral, followed by an edge-attention submodule and an MLP. Referral updates the edges, while attention and the MLP update the node features."

> p.4: "Within each pair, e1 and e2 are sparsified to s2 and s3, respectively. The e1 indices are then used to retrieve the corresponding e2 indices and weights. This produces up to s2s3 members per edge before sparsification to s1."

> p.5: "Optionally, we use the retrieved indices and final attention weights to replace a subset of the stored edges. This realigns the pointer distribution after approximate referral using the feature-based evidence obtained during attention."

> p.7: "the best Theia model increases final loss by approximately 0.014, while the best Hyperion model reduces it by approximately 0.003. These results show that most Transformer layers can be replaced by sparse layers retrieving only 2 or 4 of 4,096 positions per KV head"
