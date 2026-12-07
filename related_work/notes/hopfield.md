# Hopfield Networks is All You Need  (`hopfield`, arXiv 2008.02217)

**Overlap:** low — Overlap is low and largely conceptual. The sole point of contact is that Ramsauer et al. cast Transformer attention as one step of an iterative associative-memory update on a frozen key matrix and expose an optional multi-update loop inside their PyTorch Hopfield layer (Q_{t+1} = softmax(beta Q_t K^T) K, Sec. A.6.2, Fig. A.7). However, the paper does not study sparse attention, KV read budgets, top-k selection, value-conditioned routing, causal LM long-context modeling, or multi-hop pointer chasing. Every Hopfield update is dense over all N tokens, updates Q using the keys K rather than reading separate values V (W_V is applied only after the last step), and aims to contract to a single fixed-point attractor (a stored pattern or metastable cluster mean) rather than redirect queries to different tokens across hops. Moreover, the paper's core thesis is that one update suffices for deep networks, and none of its experiments actually run or ablate >1 update.

## summary
Ramsauer et al. (arXiv:2008.02217) introduce a continuous-state modern Hopfield network with energy E = -lse(beta, X^T xi) + 0.5 xi^T xi + beta^{-1} log N + 0.5 M^2 and CCCP update rule xi_new = X softmax(beta X^T xi), proving global convergence to stationary points, exponential storage capacity N >= sqrt(p) c^((d-1)/4) in pattern dimension d, one-step pattern retrieval up to exponentially small error in pattern separation Delta_i, and three fixed-point regimes (single patterns, metastable subset averages, and global mean). They show this update is equivalent to Transformer scaled dot-product attention and implement three PyTorch layers (Hopfield, HopfieldPooling, HopfieldLayer) supporting optional within-layer multiple updates, tunable beta, associative dimension d_k, static patterns, and pattern normalization. Empirically, they diagnose metastable operating modes of heads in pretrained BERT and BERT-small during training, and report state-of-the-art results on multiple instance learning (DeepRC immune repertoire classification, Tiger, Elephant, UCSB), 75 small UCI classification tasks, and two MoleculeNet drug design datasets (BACE, SIDER), without testing multi-update loops or causal language modeling.

## mechanism
Defines a continuous-state modern Hopfield network over N stored (key) patterns X = (x_1, ..., x_N) in R^{d x N} (with M = max_i ||x_i||) and continuous state (query) xi in R^d, using energy (Eq. 2):
E(xi) = -lse(beta, X^T xi) + (1/2) xi^T xi + beta^{-1} log N + (1/2) M^2,
where lse(beta, z) = beta^{-1} log sum_{i=1}^N exp(beta z_i) and beta > 0.
Applying the Concave-Convex Procedure (CCCP) yields the update rule (Eq. 3):
xi_new = f(xi) = X p = X softmax(beta X^T xi).
Mapping raw queries R in R^{S x d_r} and stored patterns Y in R^{N x d_y} via W_Q in R^{d_r x d_k}, W_K in R^{d_y x d_k}, W_V in R^{d_k x d_v} with X^T = K = Y W_K, Xi^T = Q = R W_Q, V = Y W_K W_V = X^T W_V, and beta = 1/sqrt(d_k) yields Transformer attention (Eq. 10 / 548):
Z = softmax((1/sqrt(d_k)) Q K^T) V = softmax(beta R W_Q W_K^T Y^T) Y W_K W_V.
For multiple within-layer updates (Sec. A.6.2, Eqs. 553-555), the layer iterates Q_{t+1} = softmax(beta Q_t K^T) K for T steps (or until ||xi - xi_new||_2 < threshold) without changing parameter count, then projects once at the end via Z = Q_T W_V (or Xi_new W_V). Introduces three PyTorch layers: Hopfield, HopfieldPooling (learned static queries), and HopfieldLayer (static/learned keys).

## kv_handling
Stored (key) patterns X = K^T = (Y W_K)^T are computed once from input Y (or a fixed/learned reference set) and remain frozen across updates within the layer. Crucially, in the multi-update Hopfield layer (Sec. A.6.2, Eqs. 553-555, Fig. A.7), all intermediate iterations operate purely in the key/associative space: Q_{t+1} = softmax(beta Q_t K^T) K. The value matrix V = K W_V is only formed/applied after the final update step (Z = Xi_new W_V). Thus, intermediate rounds do not read separate value vectors V. (In standard single-step Transformer self-attention, R=Y and W_K W_V is replaced by W_V, with only 1 update.) Causal masking is formulated in Sec. A.1.8.1 by restricting X_t = (x_1, ..., x_t) via -infinity softmax masking.

## sparse_or_dense
Strictly dense softmax attention over all N stored patterns (or all 1..t causal tokens in Sec. A.1.8.1). No sparse top-k selection, block routing, or sublinear indexer is proposed or used. (The paper only counts the minimal k softmax entries summing to 0.90 as a post-hoc diagnostic for pretrained BERT heads.)

## value_conditioned_routing
no — There is no routing or sparse selection (all N keys are scored densely in every update), and even within its dense iterative updates (Eqs. 553-554), the next query Q_{t+1} = softmax(beta Q_t K^T) K is formed from the keys K rather than distinct values V (W_V is only applied after the final step, Z = Xi_new W_V). Thus, the update contracts the query toward a key-space fixed point (a stored pattern or metastable average) rather than conditioning subsequent key selection on retrieved values.

## within_layer_iterations
Optionally yes in the architecture/API, though unused in experiments. Sec. 3 (p. 7-8), Sec. A.6.2 (p. 85), and Fig. A.7 (p. 87) define an optional "multiple updates" mechanism inside a single Hopfield layer head: iterating Q_{t+1} = softmax(beta Q_t K^T) K for a fixed number of steps or until ||xi - xi_new||_2 drops below a threshold before projecting once via W_V (Z = Xi_new W_V). However, the paper's main claim is that one update suffices for deep learning layers (Theorem 4), and none of the reported experiments or hyperparameter grids (Tables A.2-A.4) use or evaluate >1 update.

## experiments
1. Pretrained BERT & BERT-small diagnostics (Sec. 4, Sec. A.5.1): Analyzed HuggingFace bert-base-cased (12L, 12H, seq len 512) by minimal k softmax weights summing to 0.90; lower layers mainly Class I (global averaging, k > N/2), middle layers Class II (N/8 < k <= N/2) and Class IV (k <= N/32), final layers Class III (N/32 < k <= N/8). Tracked BERT-small (ELECTRA setup: 12L, 4H, hidden 256, emb 128, seq len 128, 1.45M steps on Wikipedia + uncased BookCorpus): Class IV heads commit around 9k-10k steps with small softmax Jacobian norms thereafter. Proposed Gaussian averaging heads (2N params/head, 95.5x fewer than BERT-base Q/K projections) without downstream accuracy evaluation.
2. Multiple Instance Learning (Sec. 4, Sec. A.5.2): DeepRC (HopfieldPooling) on immune repertoire classification (~300k instances/bag, >30B sequences total) reached 0.832 +/- 0.022 AUC on real-world CMV (vs. SVM MinMax 0.825 +/- 0.022, Burden test 0.699 +/- 0.041) and best average AUC across simulated/LSTM/implanted benchmarks (Table A.1). On MIL benchmarks (10-fold nested CV x 5, Table 1): Tiger 91.3 +/- 0.5 (SOTA vs. Path encoding 91.0), Fox 64.05 +/- 0.4 (vs. MILES 73.8), Elephant 94.9 +/- 0.3 (SOTA vs. Path encoding 94.4), UCSB Breast Cancer 89.5 +/- 0.8 (SOTA vs. Path encoding 88.0).
3. Small UCI datasets (75 datasets <1,000 samples, Sec. 4, Sec. A.5.3, Table 2): SNN + Hopfield layer achieved avg rank diff -3.92 vs. SVM -3.23 (p=0.15), SNN -2.85 (p=0.10), RandomForest -2.79 (p=0.05).
4. Drug design / MoleculeNet (50 random splits ROC-AUC, Sec. 4, Sec. A.5.4, Table A.5): HopfieldLayer achieved HIV 0.815 +/- 0.023 (vs. GCN 0.834), BACE 0.902 +/- 0.023 (SOTA vs. GCN 0.898), BBBP 0.910 +/- 0.026 (vs. RF 0.927), SIDER 0.672 +/- 0.019 (SOTA vs. RF 0.646).
No causal LM, long-context, sparse-attention, or >1-update ablation experiments are reported.

## theory
- Theorem 1 / A1 (Global Convergence: Energy, p. 3 & 16): For xi_{t+1} = f(xi_t) = X softmax(beta X^T xi_t), E(xi_t) -> E(xi^*) as t -> infinity for a fixed point xi^* (monotonically decreasing energy via CCCP).
- Theorem 2 / A2 (Global Convergence: Stationary Points, p. 3 & 18): E(xi_t) -> E(xi^*) = E^* and ||xi_{t+1} - xi_t|| -> 0; either {xi_t} converges to a stationary point xi^* in L(E^*) or its limit points form a connected, compact subset of L(E^*). If L(E^*) is finite, {xi_t} converges to some xi^* in L(E^*).
- Theorem 3 / A5 (Storage Capacity: Random Patterns, p. 4 & 49; placed patterns in A3/A4 p. 46-47; d-computed in A6 p. 52; expected separation in A7 p. 55): With failure probability 0 < p <= 1 and random patterns on sphere of radius M = K sqrt(d-1), for a = 2/(d-1)(1 + ln(2 beta K^2 p (d-1))), b = 2 K^2 beta / 5, c = b / W_0(exp(a + ln b)) >= (2/sqrt(p))^{4/(d-1)}, with probability >= 1 - p the number of stored patterns is N >= sqrt(p) c^{(d-1)/4} (e.g., c >= 3.1546 for beta=1, K=3, d=20, p=0.001).
- Theorem 4 / A8 (Pattern Retrieval with One Update, p. 4 & 56): For separation Delta_i = x_i^T x_i - max_{j != i} x_i^T x_j, ||f(xi) - x_i^*|| <= ||J_m||_2 ||xi - x_i^*|| with ||J_m||_2 <= 2 beta N M^2 (N-1) exp(-beta(Delta_i - 2 max{||xi - x_i||, ||x_i^* - x_i||} M)); for sufficiently large Delta_i, ||f(xi) - x_i^*|| < epsilon in one update.
- Theorem 5 / A9 (Exponentially Small Retrieval Error, p. 4 & 57): ||f(xi) - x_i|| <= 2(N-1) exp(-beta(Delta_i - 2 max{||xi - x_i||, ||x_i^* - x_i||} M)) M, and if ||x_i - x_i^*|| <= 1/(2 beta M) and ||x_i - xi|| <= 1/(2 beta M), then ||x_i - x_i^*|| <= 2 e (N-1) M exp(-beta Delta_i).
- Also Theorem A10 (p. 72, citing Demircigil et al. 2017 binary storage capacity) and Lemmas A3, A8, A12 (contraction bounds for global mean and metastable states).

## claims_already_covered
None of claims (1)-(6) are covered: (1) Not covered — no sparse top-k selection, no KV read budget, and no multi-round vs one-shot empirical comparison. (2) Not covered — strictly dense softmax; softmax dilution/averaging is only diagnosed via effective support size k in pretrained BERT heads, with no sparse attention or 2x2 dense/sparse x multi-round study. (3) Not covered — every update densely scans all N stored keys. (4) Not covered — theory proves CCCP energy convergence, exponential storage capacity N >= sqrt(p) c^((d-1)/4), and 1-step contraction toward a single stored pattern or metastable cluster mean, not adaptive k-hop pointer chasing across distinct patterns. (5) Not covered — Sec. A.1.8.1 defines causal masking (reading backwards from position t) for 1-step/fixed-point updates, not order-agnostic multi-hop composition. (6) Not covered — Hopfield layers are proposed as dense replacements for Transformer/pooling/RNN/FC layers, not sparse-attention plug-ins or GQA head chaining.

## differentiators
1. Dense all-to-all softmax vs. budgeted sparse top-(B/T) retrieval: Hopfield computes dense softmax over all N keys in every step, with no KV read budget, top-k pruning, or sublinear indexer.
2. Key-space fixed-point contraction vs. value-conditioned routing: Hopfield iterates Q_{t+1} = softmax(beta Q_t K^T) K using keys K to contract toward a local energy minimum (a single pattern or cluster mean), applying W_V only after the final update; Read-then-Route reads distinct values o_t per round and updates q_{t+1} = q + W_t o_t to route to different keys in subsequent rounds.
3. Single-update design philosophy vs. adaptive multi-hop necessity: Hopfield emphasizes that one update suffices for well-separated patterns (Theorem 4) and never evaluates >1 update in experiments, whereas Read-then-Route relies on sequential adaptive rounds for multi-hop/pointer-chasing retrieval at equal KV budget.
4. Learned per-round residual projection W_t (zero-init) vs. parameter-free query replacement: Hopfield's multiple-update mode replaces Q_t without adding parameters, whereas Read-then-Route adds small zero-initialized W_t o_t updates (and enables chaining pretrained GQA heads).
5. Domain & tasks: Hopfield experiments cover BERT head diagnostics, MIL (immune repertoires, Corel/UCSB), small UCI tabular datasets, and MoleculeNet drug design — no causal LM, no long-context benchmarks, and no sparse-attention baselines.

## useful_for_us
- Positioning / related-work framing: Cite Hopfield Networks is All You Need as the associative-memory interpretation of attention that supports optional within-layer fixed-point iterations over frozen keys (Q_{t+1} = softmax(beta Q_t K^T) K), and explicitly distinguish our value-conditioned multi-hop routing (reading distinct values V per round to redirect q_{t+1} = q + W_t o_t to new keys) from Hopfield's dense key-space contraction toward a single attractor.
- Softmax dilution / gradient-flow insight (Sec. 4, Sec. A.5.1.4): Shows empirically that Transformer heads operate across global-averaging vs. small-support regimes and that saturated softmax heads (Class IV) exhibit tiny Jacobian norms ||J|| early in training — supporting our motivation that top-k sparsity denoises softmax dilution and that small/zero-init W_t helps preserve stable optimization.
- Stopping / step budget API (Sec. A.6.2): Notes both fixed step counts per head and convergence thresholds ||xi - xi_new||_2 inside one layer without duplicating key projections.

## papers_to_follow_up
- Universal Transformers (arXiv:1807.03819)
- End-to-End Memory Networks (arXiv:1503.08895)
- Memory Networks (arXiv:1410.3916)
- MEMO: a deep network for flexible combination of episodic memories (arXiv:2001.10913)
- Using Fast Weights to Attend to the Recent Past (arXiv:1610.06258)
- Linear Transformers Are Secretly Fast Weight Memory Systems (arXiv:2102.11174)
- Large Associative Memory Problem in Neurobiology and Machine Learning (arXiv:2008.06996)

## quotes
> "The retrieval of patterns with one update is important to integrate Hopﬁeld networks in deep learning architectures, where layers are activated only once. Surprisingly, our new update rule is also the key-value attention as used in transformer and BERT models (see Fig. 1)." (page 2)

> "Using p = softmax(βXT ξ), we deﬁne a novel update rule (see Fig. 1): ξnew = f(ξ) = Xp = Xsoftmax(βXT ξ) ." (page 3)

> "The left part of Eq. (10) is the transformer attention. In the transformer self-attention R = Y , and WKWV replaced by just WV ." (page 5)

> "The insights about energy, convergence, and storage properties provide all new Hopﬁeld layers with additional functionalities: i) multiple updates to control how precise ﬁxed points are found without additional parameters needed." (pages 7-8)

> "The update Eq. (553) can be iteratively applied to the initial state ξ of every Hopﬁeld layer head. After the last update, the new states Ξnew are projected via WV to the result patterns Z = ΞnewWV . Therefore, the Hopﬁeld layer allows multiple update steps in the forward pass without changing the number of parameters." (page 85)

> "The new Hopﬁeld networks can be used for auto-regressive tasks, that is time series prediction and similar. Causal masking masks out the future by a large negative value in the softmax." (page 60)
