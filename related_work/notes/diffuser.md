# Diffuser: Efficient Transformers with Multi-hop Attention Diffusion for Long Sequences  (`diffuser`, arXiv 2210.11794)

**Overlap:** low — The only overlap is at a high motivational and structural level: both Diffuser and Read-then-Route run multiple iterative steps within a single sparse-attention layer over frozen K, V projections to overcome the limited receptive field of 1-hop sparse attention without adding Transformer layers, and Diffuser empirically confirms (Table S.7) that multi-step within-layer propagation outperforms 1-hop sparse attention at the same sparse edge budget. However, Diffuser's mechanism is fundamentally non-adaptive: its sparse edges, query Q, and attention matrix A are computed once and remain frozen across all K hops, propagating representations linearly via A^k (PPR power iteration). There is no query update, no value-conditioned routing, and no adaptive key selection across hops.

## summary
Diffuser (Feng et al., AAAI 2022 / arXiv 2210.11794) proposes a sparse Transformer that expands the effective receptive field within a single attention layer via Personalized PageRank (PPR) multi-hop attention diffusion over a predefined token-wise sparse graph (combining local sliding windows, randomly chosen global tokens, and randomly chosen token-wise edges). After computing Q, K, V once from the layer input and evaluating scaled dot-product attention scores A once on the fixed sparse edges, Diffuser runs K power-iteration diffusion steps Z^{(k+1)} = (1 - alpha) A Z^{(k)} + alpha V to aggregate multi-hop paths without changing the sparse graph, queries, or edge weights. Theoretically, the paper proves Diffuser is a universal sequence-to-sequence approximator requiring fewer layers than non-diffusion sparse Transformers (via diffusion along a Hamiltonian path) and analyzes random token-wise connections as expander graphs that spectrally approximate the complete graph and mix rapidly. Empirically, implemented with DGL GSpMM kernels, Diffuser achieves 1.67x memory savings over Performer and outperforms Longformer/BigBird on MLM pretraining (1.68 BPC), text classification (+0.94% avg F1), WikiHop/TriviaQA, CIFAR-10/ImageNet-64 density estimation, and Long Range Arena (+2.30% avg accuracy).

## mechanism
Within each attention layer l, input X = H^{(l-1)} in R^{n x d} is projected once into Q = X W_Q, K = X W_K, V = X W_V (Eq. S.1). A static directed sparse attention graph G = (V, E) with neighborhoods Ne(i) is predefined by combining three token-wise patterns: (1) sliding local windows of size w (overlapping w/2 on each side), (2) g randomly chosen global tokens (A_{i,:} = 1, A_{:,i} = 1), and (3) r randomly selected tokens per query. Next, 1-hop sparse attention weights are computed once on edges of G:
  A_{i,j} = exp(Q_i K_j^T / sqrt(d)) / sum_{j' in Ne(i)} exp(Q_i K_{j'}^T / sqrt(d))   (Eq. S.5, p. 3; token-wise Eq. S.13, p. 12).
Instead of attending in one hop (A V), Diffuser defines a multi-hop Personalized PageRank (PPR) diffusion matrix:
  A_tilde = sum_{k=0}^{infty} theta_k A^k,   theta_k = alpha (1 - alpha)^k   (Eq. S.6, p. 3),
satisfying A_tilde = alpha I + (1 - alpha) A A_tilde. To avoid computing matrix powers A^k, Diffuser approximates A_tilde V via K power-iteration (diffusion) steps per head:
  Z^{(0)} = V = X W_V,   Z^{(k+1)} = (1 - alpha) A Z^{(k)} + alpha V   for 0 <= k < K   (Eq. S.7, p. 3; token-wise Eq. S.14, p. 12).
Crucially, Q, K, the sparse pattern Ne(i), and A are NOT updated across the K diffusion steps; only the value-propagated states Z^{(k)} are iteratively smoothed over the fixed graph A. Finally, Z^{(K)} across heads is concatenated, projected by W_O, and passed to residual and FFN layers (Eq. S.11-S.12, p. 12).

## kv_handling
K = X W_K and V = X W_V are computed once from the layer input X = H^{(l-1)} and kept fixed for all K diffusion iterations within the layer. The sparse 1-hop attention matrix A is also computed once on fixed edges Ne(i) and reused across all K steps; each step propagates Z^{(k+1)} = (1 - alpha) A Z^{(k)} + alpha V using the fixed V as the teleport term. Causal autoregressive KV caching across decoding tokens is not discussed (experiments focus on bidirectional MLM/classification/QA/LRA plus autoregressive image density modeling).

## sparse_or_dense
Sparse. Uses a predefined token-wise sparse pattern combining sliding local windows, random global tokens, and random token-to-token edges (e.g., at length 4096 in MLM: local window 64, 64 global, 64 random, giving 11.2% non-zero entries vs. BigBird 16.9% and Longformer 18.0%; at length 8192: 5.7% total = 2.3% local + 2.2% global + 1.1% random, Table S.8, p. 12). Multi-hop diffusion is executed by K sparse matrix-vector products with this fixed sparse matrix A rather than densifying attention.

## value_conditioned_routing
No. Neither the sparse graph Ne(i) nor the edge attention weights A_{i,j} change across diffusion steps or depend on the values V or intermediate states Z^{(k)}. A is computed once from Q and K on predefined local, global, and random edges (Eq. S.5 / S.14), and the query Q never changes across the K diffusion hops (only the value vectors are iteratively smoothed via Z^{(k+1)} = (1 - alpha) A Z^{(k)} + alpha V).

## within_layer_iterations
Yes: within each attention layer, Diffuser executes K power-iteration diffusion steps (typically K = 5, alpha = 0.1) via Z^{(k+1)} = (1 - alpha) A Z^{(k)} + alpha V to propagate information across K-hop paths in the fixed sparse attention graph before the residual and FFN layers. However, Q, K, and A are computed only once and are never updated or re-selected across these K iterations.

## experiments
Implementation: PyTorch + DGL (GSpMM kernels for token-wise sparse attention and message-passing diffusion).
Efficiency (Fig. S.4, p. 6, seq len 1k-4k): 1.67x GPU memory savings over Performer (best baseline) with comparable seconds/iteration.
MLM Pretraining (Table S.2, S.10, p. 6, 17): 12 layers, 12 heads, hidden 768, seq len 4096, local window 64, 64 global tokens, 64 random tokens, alpha=0.1, K=5; Books (1.0B) + CC-News (7.4B) + Wikipedia (3.1B); warm-started from RoBERTa. BPC: RoBERTa 2.02, Longformer 1.86, BigBird 1.82, Diffuser-init 3.52, Diffuser-10K 1.96, Diffuser-50K 1.68.
Text Classification (Table S.3, p. 6): 5 datasets (HYP, 20NG, IMDB, Amazon-512, Amazon-2048); avg F1: BERT 74.36, RoBERTa 78.26, BigBird 80.14, Longformer 80.86, BigBird_D 80.84, Longformer_D 81.24, Diffuser 81.80 (+0.94% over Longformer; on A-2048: 64.8 vs BigBird 63.6, Longformer 61.2).
Question Answering (Table S.4, p. 7): WikiHop Acc: RoBERTa 71.82, Longformer 75.30, BigBird 74.54, Diffuser 75.80; TriviaQA F1/EM: RoBERTa 74.02/66.87, Longformer 74.82/67.24, BigBird 73.16/68.26, Diffuser 75.84/70.20.
Image Generative Modeling (Table S.5, p. 7, App. E p. 18): CIFAR-10 (seq len 3072, 8L, dim 512): Sparse Transformer 2.80 BPD vs Diffuser 2.78 BPD; ImageNet-64 (seq len 12288, 20L, dim 768): Sparse Transformer 3.44 BPD vs Diffuser 3.44 BPD.
Long Range Arena (Table S.6, p. 7): ListOps (2K) 37.52, Text 65.20, Retrieval (4K) 61.28, Image (1K) 45.20, Pathfinder 76.58, Avg 57.31 (+2.30% over BigBird 55.01; Transformer 54.39, Combiner 54.93, Longformer 53.46).
Ablations (Table S.7, Fig. S.5-S.6, p. 7; App. F, Fig. S.11, pp. 18-19): LRA avg drops most without diffusion (#4: 52.36) and without local (#1: 52.65), vs w/o rand (55.74), w/o glob (55.19), w/ uniform "random" (57.07). On A-2048, accuracy saturates at K >= 5 and peaks at alpha = 0.1. Input-rolling perturbation on HYP and A-2048 shows Diffuser and RoBERTa degrade less than BigBird and Longformer.

## theory
1. Theorem 1 (p. 5, proof App. C pp. 12-15): Universal approximation. For any continuous sequence-to-sequence function f in F, eps > 0, and 1 <= q < inf, there exists g in Diffuser class D_{h,m,r} (with h=2, m=1, r=1 in Lemma 7) satisfying d_q(f, g) <= eps, provided sparse pattern A satisfies Assumption 1 (self-loops k in Ne(k) for all k; connected graph G containing a Hamiltonian path). Lemma 8 shows that with K > n diffusion steps along the Hamiltonian path, contextual mapping (unique sequence IDs) requires 1/delta + 1 attention layers.
2. Proposition 4 & 5 (App. A, p. 11): lim_{K->inf} Z^{(K)} = A_tilde V; PPR (and heat kernel) diffusion acts as a low-pass spectral filter on the normalized graph Laplacian L = I - A, sharing eigenvectors with L and transforming eigenvalues via lambda_tilde_i = 1 - alpha / (1 - (1 - alpha)(1 - lambda_i)).
3. Theorem 2 (p. 5, proof App. D p. 16): Complete-graph approximation. For every eps > 0, there exists d such that for sufficiently large n, a d-regular (d, eps)-expander graph G (Def. 1: |mu_i| <= eps d for i >= 2) is an eps-approximation of the complete graph K_n in Laplacian Loewner order: (1 + eps) H >= G >= (1 - eps) H for H = (d/n) K_n (Def. 2).
4. Theorem 3 (p. 5, proof App. D pp. 16-17): Rapid mixing. For a d-regular graph with random-walk transition matrix A_hat = (1/d) A and spectral gap sigma = max(|mu_2|, |mu_n|) := beta d, ||A_hat^t v - u||_1 <= sqrt(n) beta^t (Eq. S.9), where u is the uniform stationary distribution and v is any initial distribution.

## claims_already_covered
(1) Equal KV budget multi-round re-routing vs. wide one-shot top-k: NOT COVERED. Diffuser does not do adaptive top-k selection or re-routing; it only shows that adding K=5 static diffusion hops on a sparser predefined graph (11.2% non-zeros at 4K) beats 1-hop baselines (BigBird 16.9%, Longformer 18.0%) and beats Diffuser w/o diffusion (Table S.7: 57.31 vs 52.36 LRA avg).
(2) Sparse multi-round >= dense multi-round (denoising softmax dilution): NOT COVERED. Diffuser aims to approximate dense full-attention via expander graphs and does not test dense multi-round attention or a 2x2 {dense,sparse}x{1,2 rounds} interaction.
(3) Cheap re-routing (candidate pool / block summaries): NOT COVERED. Diffuser computes attention scores A once on static graph edges and never re-routes or re-scores keys across hops.
(4) Theory ("rounds of adaptive access per layer" alongside depth and cache size): NOT COVERED for adaptive access. Theorem 1 + Lemma 8 show that non-adaptive diffusion steps K > n along a fixed Hamiltonian path allow contextual mapping in fewer Transformer layers (1/delta + 1 layers), but there is no adaptive-access or k-hop pointer-chasing complexity result.
(5) Order-agnostic hops (from current position reading backwards, unlike A^k propagation): NOT COVERED — Diffuser IS literally A^k-style propagation (A_tilde = sum_{k=0}^infty alpha (1-alpha)^k A^k), where reaching a k-hop neighbor requires a length-k path in the static graph G and does not jump directly via updated queries.
(6) Plug-in for DSA/NSA/MoBA/QSA & GQA chained-heads zero-init in pretrained LLMs: NOT COVERED. Diffuser tests adding static diffusion to Longformer and BigBird (Table S.3) and warm-starting from RoBERTa (Table S.2), where initialization degrades BPC (3.52 vs RoBERTa 2.02) and requires 50K steps of MLM pretraining to adapt (no zero-init residual routing or GQA head chaining).

## differentiators
1. Static vs. Value-Conditioned Routing: Diffuser's sparse pattern G and attention matrix A are completely static within a layer (determined solely by predefined topology + Q_i K_j^T on edges), whereas Read-then-Route updates the query q_{t+1} = q + W_t o_t using the attended values o_t so later rounds choose *which* remote keys to read based on what was already retrieved.
2. Graph Diffusion (A^k) vs. Direct Order-Agnostic Jumps: Diffuser propagates values through repeated multiplication by the same 1-hop sparse matrix A (Z^{(k+1)} = (1-alpha) A Z^{(k)} + alpha V), requiring multi-step graph paths and bidirectional/expander connectivity; Read-then-Route initiates every hop directly from the current position against past causal KV tokens with no multi-hop path constraint.
3. No Re-Scoring vs. Multi-Round Query Update: Diffuser's query Q never changes across diffusion hops (explicitly shown in Eq. S.14: rho[(W_K X_{Ne(i)})^T W_Q X_i] is invariant in k), whereas Read-then-Route updates q_t across rounds.
4. Pretraining/Encoder Focus vs. Causal LLM Plug-in: Diffuser targets bidirectional encoders (RoBERTa MLM, LRA, QA) and autoregressive pixel generation (CIFAR-10, ImageNet-64) with full pretraining/50K-step adaptation (warm-start BPC initially jumps to 3.52), whereas Read-then-Route uses zero-initialized W_t o_t updates for drop-in adaptation / GQA head chaining on pretrained causal LLMs.

## useful_for_us
1. Clean conceptual contrast for Claim (5) & Related Work: Diffuser is the canonical A^k-style graph diffusion baseline inside a sparse attention layer—frozen Q, K, A and static sparse topology—making the distinction with Read-then-Route's value-conditioned query updates (q_{t+1} = q + W_t o_t) and order-agnostic adaptive selection crisp.
2. Experimental design patterns: (a) Plug-in ablation (Table S.3's Longformer_D / BigBird_D) — analogous to plugging Read-then-Route into DSA/NSA/MoBA/QSA; (b) Hop-count ablation (K sweep in Fig. S.5) and w/o diffusion ablation (Table S.7); (c) Input-rolling perturbation robustness test (App. F, Fig. S.11).
3. Evaluation benchmarks for multi-hop reasoning in long contexts: WikiHop (multi-hop QA across documents, avg len 1,564, 95th pctl 3,672), TriviaQA (avg len 11,642, 95th pctl 32,158), and LRA (ListOps, Retrieval, Pathfinder). Note however that Diffuser is evaluated primarily in bidirectional/encoder setups rather than causal LLM decoding.

## papers_to_follow_up
- Longformer: The Long-Document Transformer (arXiv:2004.05150)
- Big Bird: Transformers for Longer Sequences (Zaheer et al., NeurIPS 2020)
- ETC: Encoding long and structured inputs in transformers (arXiv:2004.08483)
- Generating Long Sequences with Sparse Transformers (arXiv:1904.10509)
- Combiner: Full attention transformer with sparse computation cost (Ren et al., NeurIPS 2021)
- O(n) connections are expressive enough: Universal approximability of sparse transformers (Yun et al., NeurIPS 2020)
- Are transformers universal approximators of sequence-to-sequence functions? (arXiv:1912.10077)
- Multi-hop Attention Graph Neural Networks (Wang et al., IJCAI 2021)

## quotes
> "The key idea of Diffuser is to apply the attention diffusion mechanism to calculate the multi-hop token relationships on the attention graph based on attention weights on edges." (page 3)

> "To efficiently apply the diffusion mechanism in Transformers, we implement the graph diffusion process as Personalized PageRank (PPR) by specifying θk = α(1 − α)k with teleport probability α." ... "Z(0) = V = XWV , Z(k+1) = (1 − α)AZ(k) + αV, (S.7) for 0 ≤ k < K." (page 3)

> "It should be noted that attention diffusion is compatible with any sparse patterns. We design new sparse patterns to leverage the advantages of attention diffusion while maintaining computational efficiency. As shown in Figure S.2, we consider a combination of local window attention, global attention, and random attention to capture token interactions without quadratic complexity dependency on the sequence length." (page 4)

> "At layer l−1, input H(l−1) is mapped to queries, keys, and values, and attention scores are calculated on edges of the predefined attention graph using scaled dot-product. Then, attention diffusion procedure is calculated following Equation S.10 up to K diffusion steps, which spreads the information of tokens to its multi-hop neighbors." (page 4)

> "Compared to other works discussing expressiveness of sparse Transformers (Zaheer et al. 2020; Yun et al. 2020), we show Diffuser can achieve contextual mappings using fewer layers based on attention diffusion mechanism. Intuitively, the improved efficiency can be understood as the expanded attention receptive field through diffusion, which includes more attentions without stacking attention layers." (page 5)

> "The significant difference between initialization and training 10K steps for Diffuser model indicates the RoBERTa weights are not working well because of the change of the updating rule, and the model is learning to better utilize the attention diffusion." (page 6)
