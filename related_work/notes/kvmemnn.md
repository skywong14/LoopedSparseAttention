# Key-Value Memory Networks for Directly Reading Documents  (`kvmemnn`, arXiv 1606.03126)

**Overlap:** low — KV-MemNN is an important early pre-Transformer precedent for Read-then-Route's core feedback loop: it maintains a frozen bank of (key, value) pairs, runs multiple iterative hops within a single controller module, adds the read value vector o into the query (q_{j+1} = R_j(q_j + o)), and uses the updated query to re-address the keys on the next hop so that retrieved values steer subsequent attention. It also pre-selects a candidate pool once via hashing and performs multi-hop re-weighting over that fixed pool without repeating the coarse scan (structurally resembling candidate-pool re-ranking). However, overall overlap with our work is low because KV-MemNN is a bag-of-words QA memory network over KB triples/text windows rather than a causal LM sparse-attention layer, uses dense softmax over the hashed pool rather than per-hop top-(B/T) sparse selection, does not adapt which remote KV entries enter the candidate pool across hops, and does not address equal-budget splitting, long-context softmax dilution, GQA conversion, or multi-hop pointer-chasing theory.

## summary
Miller et al. (2016) introduce Key-Value Memory Networks (KV-MemNNs) to bridge the gap between answering questions from structured Knowledge Bases (KBs) and directly reading raw documents (such as Wikipedia). Generalizing End-to-End Memory Networks, KV-MemNN separates memory slots into distinct key and value representations—addressing keys to match the question while reading values to supply evidence toward the answer—and updates the controller query across H iterative hops via q_{j+1} = R_j(q_j + o) over an optional inverted-index hashed candidate pool. To systematically evaluate KB vs. information-extraction (IE) vs. raw-text QA, the authors release WikiMovies (~100k movie QA pairs backed by OMDb/MovieLens KB, an IE KB, and Wikipedia articles) and show KV-MemNN outperforms standard MemNNs across all three settings (93.9% KB, 68.3% IE, 76.2% Doc hits@1) and achieves state-of-the-art results on WikiQA (0.7069 MAP / 0.7265 MRR).

## mechanism
Given memory slots (k_1, v_1), ..., (k_M, v_M) and question x, KV-MemNN operates in three stages over H iterative "hops" (pp. 3-4):
1. Key Hashing (done once per question on WikiMovies): select a subset (k_{h_1}, v_{h_1}), ..., (k_{h_N}, v_{h_N}) of size N sharing at least one non-stop word (frequency < F = 1000) with x via an inverted index.
2. Key Addressing (hop 1): p_{h_i} = Softmax(A Phi_X(x) . A Phi_K(k_{h_i})), where Phi_. are D-dimensional feature maps (bag-of-words) and A is a d x D projection matrix.
3. Value Reading: o = sum_i p_{h_i} A Phi_V(v_{h_i}).
4. Multi-hop Controller Update: starting from q = A Phi_X(x), after reading o the query is updated via q_2 = R_1 (q + o) using a hop-specific d x d matrix R_j (for hops j = 1, ..., H). Only addressing and reading (not hashing) repeat on subsequent hops using p_{h_i} = Softmax(q_{j+1}^T A Phi_K(k_{h_i})).
5. Output Prediction (after H hops): a_hat = argmax_{i=1,...,C} Softmax(q_{H+1}^T B Phi_Y(y_i)) over candidate answers y_i (with d x D matrix B optionally tied to A), trained end-to-end with cross-entropy loss.
Key-value slot encodings (Sec. 3.2): KB Triple (key = subject + relation, value = object, plus reversed !relation), Sentence Level (k = v = sentence BoW), Window Level (key = W-word window around entity, value = center entity), Window + Center Encoding (disjoint dictionary for center word/value), and Window + Title (extra slots mapping window keys with _title_ feature to document title values).

## kv_handling
External symbolic memory stored as static (k_i, v_i) pairs constructed offline from KB triples, IE triples, or document sentences/windows—kept fixed during the H hops of answering a question (not a causal LM token KV cache). Unlike standard MemNN (where key = value), KV-MemNN assigns separate feature maps Phi_K(k) for addressing and Phi_V(v) for value readout, both projected by the same d x D matrix A. On WikiMovies, an inverted-index Key Hashing step pre-selects N candidate (k, v) slots once per question; subsequent hops do not re-hash and instead reuse the same N slots. On WikiQA, Key Hashing is skipped because candidate sentences are pre-selected by IR.

## sparse_or_dense
Two-stage hybrid: sparse lexical pre-filtering followed by dense softmax attention. On WikiMovies, Key Hashing extracts a sparse subset of N candidates sharing a rare word (< F = 1000 frequency) with the question, and every hop computes a full dense Softmax and weighted sum over all N candidates. On WikiQA, Key Hashing is skipped and attention is purely dense over pre-selected IR candidates. There is no top-k pruning per hop or split read budget.

## value_conditioned_routing
Yes (for attention re-weighting over the fixed candidate pool, though not for re-selecting which candidates enter the pool). At each hop, the controller reads a weighted sum of value embeddings o = sum_i p_{h_i} A Phi_V(v_{h_i}), adds it to the query via q_{j+1} = R_j(q_j + o), and computes the next hop's addressing probabilities with q_{j+1}^T A Phi_K(k_{h_i}). Thus, which memory slots receive high attention weight on hop j+1 depends directly on the values read on hop j. However, Key Hashing is NOT re-run with q_{j+1}, so the underlying discrete set of N candidates remains fixed.

## within_layer_iterations
Yes—within a single controller module, the network executes H iterative memory-access hops (H = 2 was optimal on both WikiMovies Doc and WikiQA), using hop-specific d x d transition matrices R_1, ..., R_H while sharing the frozen memory slots and embedding matrix A. (Not a Transformer layer or causal self-attention.)

## experiments
Tasks & Datasets:
1. WIKIMOVIES (introduced in this paper): ~100k QA pairs (~96k train / 10k dev / 10k test) across 13 movie question types; knowledge sources are ~17k Wikipedia movie pages (title + first section, Doc), OMDb+MovieLens KB (~43k entities, 9 relation types, KB), SENNA+CoreNLP extracted KB (IE), and synthetic grammar-generated documents. Metric: % hits@1 over all entities.
2. WIKIQA (Yang et al., 2015): ~1000 training pairs for open-domain Wikipedia answer sentence selection with IR pre-selected candidate sentences per question. Metrics: MAP and MRR.
Context lengths & parameter/memory sizes (d, D, N): not stated (only word-overlap frequency threshold F = 1000, window size W = 7, hops H = 2).

Baselines & Key Results:
- WIKIMOVIES Test (% hits@1, Table 2, p. 6):
  * Bordes et al. (2014) QA system: KB 93.5, IE 56.5, Doc N/A
  * Supervised Embeddings: KB 54.4, IE 54.4, Doc 54.4
  * Memory Network (Sukhbaatar et al., 2015): KB 78.5, IE 63.4, Doc 69.9
  * KV-MemNN: KB 93.9, IE 68.3, Doc 76.2 (best Doc uses Window-level + Center Encoding + Title, W=7, H=2).
- WIKIMOVIES Dev Doc representation ablation (Table 3, p. 6): Sentence-level 52.4, Window-level 66.8, Window+Title 74.1, Window+Center Encoding+Title 76.9.
- WIKIMOVIES Synthetic Doc analysis (Table 5, p. 7): KB 93.9, One Template Sentence 82.9, All Templates 80.0, One Template+Coref 76.0, One Template+Conj 74.0, All Templates+Conj+Coref 72.5, Wikipedia Docs 76.2.
- WIKIQA Test (Table 6, p. 8):
  * Word Cnt: 0.4891 MAP / 0.4924 MRR; Wgt Word Cnt: 0.5099 / 0.5132
  * 2-gram CNN: 0.6520 / 0.6652; AP-CNN: 0.6886 / 0.6957
  * Attentive LSTM: 0.6886 / 0.7069; Attentive CNN: 0.6921 / 0.7108
  * L.D.C. (Wang et al., 2016): 0.7058 / 0.7226
  * Memory Network: 0.5170 / 0.5236
  * KV-MemNN (W=7, H=2, pre-trained A=B, dropout, exact-match features): 0.7069 MAP / 0.7265 MRR.

## theory
none

## claims_already_covered
(1) Equal remote-KV read budget multi-round vs one-shot wide top-k / pre-select once: NOT COVERED. KV-MemNN performs Key Hashing once and runs dense softmax over that fixed candidate pool across H hops; it has no per-hop top-(B/T) selection, no re-routing across remote KV blocks, and reports no H=1 vs H=2 ablation numbers (only stating H=2 was selected on dev).
(2) Sparse multi-round >= dense multi-round at long context (top-k denoising softmax dilution, 2x2 interaction): NOT COVERED. No comparison against full-corpus dense attention or long-context dilution analysis; Key Hashing is purely for computational efficiency on WikiMovies and omitted on WikiQA.
(3) Cheap re-routing (candidate pool re-ranking / block summaries so indexer scan is not multiplied by T): PARTIALLY ANALOGOUS IN STRUCTURE ONLY, NOT AS AN EVALUATED CLAIM. KV-MemNN explicitly notes that Key Hashing runs only once before hop 1 and subsequent hops repeat only addressing and reading over the same hashed subset (p. 4), which is structurally analogous to re-ranking a pre-selected candidate pool, though done via lexical inverted-index word overlap rather than neural indexer/block summaries and without cost-accuracy tradeoffs.
(4) Theory ("rounds of adaptive access per layer" / k-hop pointer chasing): NOT COVERED (no theory in the paper).
(5) Order-agnostic backward hops vs A^k propagation: NOT COVERED / NOT APPLICABLE (operates on an unordered external memory bank for QA rather than causal LM token positions, though each hop is initiated from the updated controller query q_{j+1} rather than propagating states between memory slots).
(6) Plug-in for DSA/NSA/MoBA/QSA / GQA chained heads in pretrained LM: NOT COVERED (pre-Transformer bag-of-words QA model; no causal LM, no GQA, no zero-init plug-in).

## differentiators
1. Architecture and setting: KV-MemNN is a 2016 bag-of-words external-memory QA classifier over KB triples and Wikipedia text windows/sentences, whereas Read-then-Route operates inside a causal Transformer LM sparse-attention layer over sequence KV caches.
2. True adaptive sparse top-(B/T) selection vs. one-shot lexical hashing + dense softmax: KV-MemNN's sparsity comes solely from a single lexical inverted-index pre-filter before hop 1; every hop then runs dense softmax over the exact same N candidates and cannot fetch new remote tokens outside that initial lexical pool. Read-then-Route uses q_t (after reading o_{t-1}) to re-route top-(B/T) token selection across the KV cache (or re-rank a broader neural candidate pool).
3. Query update parameterization: KV-MemNN applies a full learned d x d matrix R_j to (q + o), whereas Read-then-Route uses a small zero-initialized residual delta q_{t+1} = q + W_t o_t designed as a drop-in/plug-in for pretrained models (including chaining parallel GQA heads).
4. Core hypotheses & theory: KV-MemNN tests key-vs-value representation design (KB vs IE vs Doc) rather than equal-budget sparse re-routing, sparse-vs-dense softmax denoising at long context, indexer amortization, or k-hop pointer-chasing theory.

## useful_for_us
1. Historical citation for value-conditioned multi-hop query refinement: KV-MemNN (building on Sukhbaatar et al., 2015) is a canonical pre-Transformer citation for updating a query with the retrieved value (q_2 = R_1(q + o)) to re-address a static KV memory across H=2 hops.
2. Design precedent for Claim (3) candidate-pool amortization: performing coarse selection/hashing once and repeating only addressing and reading across hops ("specifically, only the addressing and reading steps, but not the hashing", p. 4) illustrates the candidate-pool re-ranking pattern, though Read-then-Route upgrades this to neural indexers/block summaries and sparse top-(B/T) read budgets.
3. Key-vs-value asymmetry insight: designing/projecting keys specifically for query addressing and values specifically for downstream response/next-hop evidence is useful motivation for separating indexer/key representations from readout values.

## papers_to_follow_up
- End-to-end memory networks (Sukhbaatar et al., 2015)
- Memory networks (Weston et al., 2015)
- Towards AI-complete question answering: a set of prerequisite toy tasks (Weston et al., 2016)
- The goldilocks principle: Reading children's books with explicit memory representations (Hill et al., 2016)
- Large-scale simple question answering with memory networks (Bordes et al., 2015, arXiv:1506.02075)

## quotes
> "Key-value paired memories are a generalization of the way context (e.g. knowledge bases or documents to be read) are stored in memory. The lookup (addressing) stage is based on the key memory while the reading stage (giving the returned result) uses the value memory." (page 3)

> "At test time one is given a query (e.g. the question in QA tasks), which is used to iteratively address and read from the memory (these iterations are also referred to as “hops”) looking for relevant information to answer the question. At each step, the collected information from the memory is cumulatively added to the original query to build context for the next round." (page 3)

> "The memory access process is conducted by the “controller” neural network using q = AΦX(x) as the query. After receiving the result o, the query is updated with q2 = R1(q + o) where R is a d × d matrix. The memory access is then repeated (specifically, only the addressing and reading steps, but not the hashing), using a different matrix Rj on each hop, j." (page 4)

> "The motivation for this is that new evidence can be combined into the query to focus on and retrieve more pertinent information in subsequent accesses." (page 4)

> "The best memory representation for directly reading documents uses “Window-level + Center Encoding + Title” (W = 7 and H = 2); see Table 3 for a comparison of results for different representation types." (page 7)

> "Key hashing was not used as candidates were already pre-selected. ... The best choice of hops was also H = 2 for KV-MemNNs." (page 8)
