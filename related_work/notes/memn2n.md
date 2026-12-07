# End-To-End Memory Networks  (`memn2n`, arXiv 1503.08895)

**Overlap:** medium — Medium overlap as the foundational pre-Transformer ancestor of value-conditioned multi-hop attention over a frozen external memory. Like Read-then-Route, MemN2N performs K sequential attention hops per output prediction, updating its query state residual-style with the retrieved weighted values (u_{k+1} = u_k + o_k or H u_k + o_k) so that what is read at hop k+1 depends directly on the values read at hop k. In its layer-wise tying mode, the keys and values remain completely frozen across hops while only the query state iterates. However, it differs fundamentally in being a dense, pre-Transformer word/sentence memory reader over tiny buffers (<=200 items) with no sparsity, no top-k KV budget, no cheap indexing/reranking, and no causal Transformer KV-cache setting.

## summary
End-To-End Memory Networks (MemN2N) introduces a continuous, end-to-end differentiable recurrent attention architecture that performs multiple computational hops over an explicit external memory before emitting a single output symbol. Unlike the original strongly supervised Memory Network of Weston et al. (2015), MemN2N replaces hard max lookups with smooth softmax attention, enabling end-to-end backpropagation from input-output pairs without supporting-fact supervision. Evaluated on the 20 synthetic bAbI QA tasks (1k and 10k splits) with 1-3 hops and on word-level language modeling (Penn Treebank and Text8) with 2-7 hops and memory sizes of 25-200 tokens, MemN2N approaches strongly supervised MemNN performance on QA, beats weakly supervised baselines, matches/outperforms tuned RNNs, LSTMs, and SCRNs on LM perplexity, and consistently demonstrates that increasing the number of memory hops improves performance.

## mechanism
Single hop (layer k=1): Given stored discrete inputs {x_i} and query q, input memory vectors m_i = sum_j A x_{ij} (BoW) or sum_j l_j * (A x_{ij}) (Position Encoding, l_{kj} = (1 - j/J) - (k/d)(1 - 2j/J)), plus learned reverse-distance temporal embedding T_A(i), and output memory vectors c_i = sum_j C x_{ij} (+ T_C(i)) are formed. Query is embedded as u = B q (or fixed constant vector 0.1 in LM). Attention weights and output are:
  p_i = Softmax(u^T m_i)   (Eq. 1)
  o = sum_i p_i c_i        (Eq. 2)
  a_hat = Softmax(W (o + u))  (Eq. 3)
Multi-hop (K layers):
- Adjacent weight tying (default for QA):
  u_{k+1} = u_k + o_k      (Eq. 4)
  with constraints A_{k+1} = C_k, W^T = C_K, B = A_1.
  Final prediction: a_hat = Softmax(W (o_K + u_K)) = Softmax(W u_{K+1}).
- Layer-wise (RNN-like) weight tying (used for LM and LW QA variant):
  A_1 = A_2 = ... = A_K and C_1 = C_2 = ... = C_K (and T_A, T_C shared), with a learned linear mapping H on the state:
  u_{k+1} = H u_k + o_k    (p. 3)
- Non-linearities & training tricks: In LM (Sec. 5) and the `*` 10k QA model (Table 3), ReLU is applied to half of the units (LM) or internal state after each hop (QA `*`). Linear Start (LS) removes memory softmaxes initially until validation loss plateaus, then re-inserts them. Random Noise (RN) injects 10% empty dummy memories during training to regularize T_A, T_C.

## kv_handling
Input sequence items {x_i} are written once into a fixed-capacity memory buffer (50 most recent sentences for QA; 25-200 most recent words for LM). Each x_i is embedded into input ("key") vectors m_i^k and output ("value") vectors c_i^k using embedding matrices A_k, C_k (plus learned temporal embeddings T_A, T_C). In adjacent weight tying, A_{k+1} = C_k, so the key/value projections change across hops (specifically, layer k's value embeddings become layer k+1's key embeddings). In layer-wise (RNN-like) weight tying (used in LM and LW QA ablations), A_1 = ... = A_K and C_1 = ... = C_K, so all key and value representations {m_i}, {c_i} are completely shared and frozen across all K hops while only the query/state vector u_k is updated.

## sparse_or_dense
Dense: computes full inner product and Softmax over all items in the memory buffer at every hop (no top-k selection or sparse masking). In Sec. 6, the authors explicitly note that smooth lookups may not scale to larger memories and propose exploring multiscale attention or hashing in future work.

## value_conditioned_routing
Yes. At hop k, attention weights p_i^k = Softmax((u^k)^T m_i^k) select which memories are read using u^k, and the next query/state is u^{k+1} = u^k + o^k (adjacent) or u^{k+1} = H u^k + o^k (layer-wise), where o^k = sum_i p_i^k c_i^k is the weighted sum of retrieved output memory values. Figures 2 and 4 explicitly show that subsequent hops shift attention to different supporting sentences based on information retrieved in earlier hops (e.g., task 16: Hop 1 attends to "Greg is a frog" -> Hop 2 attends to "Brian is a frog" -> Hop 3 attends to "Brian is yellow").

## within_layer_iterations
Presented as K stacked memory layers (hops) per output symbol; under layer-wise (RNN-like) weight tying, all K hops share the same A and C embeddings and iterate u_{k+1} = H u_k + o_k inside a single recurrent block over the same memory before emitting one external prediction. QA experiments default to K=3 hops (and ablate K=1, 2, 3); LM experiments test K=2, 3, 4, 5, 6, 7 hops.

## experiments
Two domains:
1. Synthetic QA (bAbI v1.1, 20 tasks, V=177, I<=320 sentences, memory capacity restricted to most recent 50 sentences; 1k and 10k train splits; d=20 per-task, d=50 joint, d=100 for 10k PE+LS+RN+ReLU). Default K=3 hops (adjacent tying unless LW stated), ablated over 1, 2, 3 hops.
   - Baselines (1k / 10k mean error %; failed tasks >5%): Strongly supervised MemNN (6.7% / 4; 3.2% / 2), LSTM (51.3% / 20; 36.4% / 16), MemNN-WSH (40.2% / 18; 39.2% / 17).
   - MemN2N 1k (Table 1): 1-hop PE+LS joint 25.8% (17 failed) -> 2-hop 15.6% (11) -> 3-hop 13.3% (11); 3-hop PE+LS+RN joint 12.4% (11 failed; Sec. 4.4 text cites 12.6% for joint PE+LS+RN); 3-hop LW PE+LS+RN joint 15.2% (10); best per-task PE+LS+RN 13.9% (11).
   - MemN2N 10k (Table 3): 1-hop joint 24.5% (16) -> 2-hop 10.9% (7) -> 3-hop 7.9% (6); 3-hop PE+LS+RN joint 7.5% (6); 3-hop LW joint 11.0% (6); per-task PE+LS+RN 6.6% (4); d=100 + ReLU (`*`) 4.2% (3).
2. Language Modeling (word-level, layer-wise tying + ReLU on half of units, q=0.1, temporal embeddings):
   - Penn Treebank (929k/73k/82k train/val/test, V=10k, d=150): Baselines test perplexity: RNN (300 hidden) 129, LSTM (100) 115, SCRN (100) 115. MemN2N (mem=100): 2 hops 121 -> 3 hops 122 -> 4 hops 120 -> 5 hops 118 -> 6 hops 115 -> 7 hops 114. Memory size ablation at 6 hops: 25->118, 50->114, 75->114, 100->115, 125->112, 150->114. Best: 7 hops, mem=200 -> 118 valid / 111 test.
   - Text8 (93.3M/5.7M/1M char split, V~44k, d=500): Baselines test perplexity: RNN (500) 184, LSTM (500) 154, SCRN (500) 161. MemN2N (mem=100): 2 hops 187 -> 3 hops 178 -> 4 hops 162 -> 5 hops 154 -> 6 hops 155 -> 7 hops 147 (118 valid). Memory size at 6 hops: 25->163, 50->166, 75->158, 100->155, 125->157, 150->154.

## theory
none

## claims_already_covered
(1) Not covered: MemN2N is dense (reads all N memories every hop) and has no fixed remote-KV read budget B or comparison against one-shot wide top-k or pre-select-once baselines; it only shows that increasing hops K (1->2->3 in QA; 2->7 in LM) improves accuracy/perplexity under dense attention. (2) Not covered: no sparse attention, no softmax denoising/dilution analysis, and no 2x2 {dense, sparse} x {1, 2 rounds} comparison (indeed, Sec. 6 notes dense smooth lookups do not scale to large memories). (3) Not covered: performs full dense inner-product scans every hop; multiscale attention/hashing is left to future work. (4) Not covered: no theoretical formulation or pointer-chasing / adaptive-access complexity bounds. (5) Partially/implicitly related in spirit: in MemN2N, every hop queries the entire stored history {x_i} from the current state u_k (rather than token-to-token A^k graph propagation across all sequence positions), though it is a global flat memory reader for a single output rather than causal self-attention across positions. (6) Not covered: pre-Transformer architecture; no GQA, DSA/NSA/MoBA/QSA, or zero-init conversion of pretrained models.

## differentiators
1. Dense vs. budgeted sparse: MemN2N computes dense softmax over the full memory every hop (O(K*N) reads) with no top-k sparsity or fixed KV budget B, whereas Read-then-Route splits a strict budget B into T sparse rounds of top-(B/T) reads.
2. Architecture & role: MemN2N is a standalone pre-Transformer flat memory reader (operating over <=50 sentences or <=200 word tokens from a constant q=0.1 in LM), whereas Read-then-Route operates inside a causal LM Transformer layer over a frozen layer KV cache alongside standard attention/GQA heads.
3. Update & initialization: MemN2N updates u_{k+1} = u_k + o_k (adjacent, with separate C_k=A_{k+1}) or u_{k+1} = H u_k + o_k (layer-wise, with full linear transform H on u_k and optional ReLU on half of units), whereas Read-then-Route keeps k,v frozen across rounds and updates q_{t+1} = q + W_t o_t with small zero-initialized W_t on o_t.
4. Efficiency & scaling: MemN2N pays full dense dot-product cost on every hop (and explicitly flags scaling to large memory as an open problem in Sec. 6), whereas Read-then-Route targets cheap re-routing (candidate pool / block summaries) and sparse denoising at long context.

## useful_for_us
1. Concrete empirical precedent showing multi-hop value-conditioned residual query updates (u_{k+1} = u_k + o_k) solve multi-fact pointer-chasing / deduction chains (e.g., bAbI tasks 2, 3, 16, 18) without intermediate hop supervision, and lower LM perplexity as hops increase from 2 to 7.
2. Attention-map visualizations (Fig. 2, Fig. 4) clearly illustrate hop-to-hop query redirection conditioned on retrieved values (e.g., Hop 1 matches entity in question -> retrieves category -> Hop 2 matches category -> retrieves attribute -> Hop 3 answers).
3. Design lesson: Linear Start (LS) / careful initialization matters when chaining soft attention hops to avoid early saturation/local minima (analogous motivation to our zero-initialized W_t).
4. Citation value: MemN2N is a must-cite conceptual ancestor for multi-hop value-conditioned reading over a frozen memory, while contrasting our budgeted sparse routing inside causal LM attention against MemN2N's unscalable dense lookups.

## papers_to_follow_up
- Memory networks (Weston, Chopra, and Bordes, ICLR 2015)
- Towards AI-complete question answering: A set of prerequisite toy tasks (arXiv:1502.05698)
- Neural turing machines (arXiv:1410.5401)
- Neural machine translation by jointly learning to align and translate (Bahdanau, Cho, and Bengio, ICLR 2015)
- Towards Neural Network-based Reasoning (arXiv:1508.05508)

## quotes
> "In this work, we present a novel recurrent neural network (RNN) architecture where the recurrence reads from a possibly large external memory multiple times before outputting a symbol." (p. 1)

> "The input to layers above the first is the sum of the output ok and the input uk from layer k (different ways to combine ok and uk are proposed later): uk+1 = uk + ok." (p. 2)

> "1. Adjacent: the output embedding for one layer is the input embedding for the one above, i.e. Ak+1 = Ck." (p. 3)

> "2. Layer-wise (RNN-like): the input and output embeddings are the same across different layers, i.e. A1 = A2 = ... = AK and C1 = C2 = ... = CK. We have found it useful to add a linear mapping H to the update of u between hops; that is, uk+1 = Huk + ok." (p. 3)

> "Here, unlike a standard RNN, we explicitly condition on the outputs stored in memory during the K hops, and we keep these outputs soft, rather than sampling them. Thus our model makes several computational steps before producing an output meant to be seen by the “outside world”." (p. 3)

> "Furthermore, smooth lookups may not scale well to the case where a larger memory is required. For these settings, we plan to explore multiscale notions of attention or hashing, as proposed in [23]." (p. 8)
