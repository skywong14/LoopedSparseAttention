# How Do LLMs Perform Two-Hop Reasoning in Context?  (`twohop_mech`, arXiv 2502.13913)

**Overlap:** low — Low overlap. Both works study in-context two-hop reasoning, distractor interference, and value-conditioned sequential querying (Hop 1 retrieves [BRG-T], whose value forms the Hop-2 query to retrieve [END-T]). However, twohop_mech is a mechanistic interpretability and fine-tuning study on standard dense Transformers across 3+ layers (no sparse selection, no KV budget, no within-layer iterations, and no frozen KV cache). Crucially, their mechanism requires Layer 1 to modify the keys of [BRG-T] and [END-T] before Layers 2 and 3 execute the two query hops—an important structural constraint when mapping two-hop reasoning onto a frozen-KV single-layer Read-then-Route architecture.

## summary
Guo et al. (arXiv:2502.13913) investigate how LLMs perform in-context two-hop reasoning ("[SRC] is [BRG]. [BRG] is [END]. Therefore [SRC] is [END].") in the presence of K-1 distractor chains. They show that pre-trained LLMs (Llama2-7B, Qwen2.5-7B, Llama3.1-8B, OLMo-7B) perform well without distractors (0.72-0.90 probability on the target end entity) but collapse to near-uniform random guessing (~1/K) among all end entities when distractors are added, whereas LoRA fine-tuning on K=2 (one distractor) restores near-perfect accuracy and generalizes out-of-distribution up to K=5 (except OLMo-7B, which degrades to 0.50). To explain this behavior, they train a minimal 3-layer single-head attention-only Transformer on a symbolic two-hop task (1- and 2-layer models fail) and observe a sharp phase transition at ~800 steps from a slow random-guessing phase—caused by uniform attention over all child tokens whose parent-cancellation leaves equal positive logits on all [END] tokens—to a structured "sequential query mechanism," in which Layer 1 copies each parent token into its paired child token's buffer, Layer 2 routes the query token to the target bridge token [BRG-T], and Layer 3 uses the retrieved bridge concept to route the query token to the target end token [END-T]; they also capture these dynamics with a minimal three-parameter analytical model.

## mechanism
In a 3-layer single-head attention-only Transformer trained on symbolic two-hop chains ([SRC] [BRG] ... [BRG] [END] ... [SRC-T]? with 4 distractor chains), training exhibits two phases:

1. Slow learning / random-guessing phase (steps 0-800):
- Layer 1 shows a chessboard pattern where parent tokens attend to preceding child tokens and vice versa.
- Layer 2 has child tokens uniformly attending to all preceding parent tokens (and parent tokens uniformly attending to all preceding tokens).
- Layer 3 has the query token uniformly attending to all preceding child tokens ([BRG] and [END]).
- Via logit lens (Eq. 1, p. 8), READOUT(h_query) approx (1 / |CHILD TOKENS|) * (sum_{i in CHILD TOKENS} e_i - sum_{j in PARENT TOKENS} a_j e_j) with a_j > 0. Because [BRG] tokens also appear as parent tokens in [BRG][END] premises, negative entries at [SRC] and [BRG] cancel [BRG]'s positive entries, leaving similar positive logits only on all [END] tokens and yielding ~1/K uniform guessing across all K chains.

2. Structured learning / "sequential query mechanism" (after abrupt transition at ~800 steps):
Let CONT(u) be token u's original embedding+position, and BUF1(u), BUF2(u) be its Layer-1 and Layer-2 residual buffers, with approximate softmax tilde_S(u, M) = exp(u) / (exp(u) + M).
- Layer 1 (positional parent-to-child copy, "prerequisite setup"): Each child token attends strictly to its preceding paired parent token using positional embeddings:
  Attn-Logit(CHILD -> PARENT) = Pos_i^T Q^(1)^T K^(1) Pos_{i-1} = alpha,  w_1 = tilde_S(alpha, N),
  BUF1([BRG-T]) = w_1 * CONT([SRC-T])   (Eq. 2),
  BUF1([END-T]) = w_1 * CONT([BRG-T])   (Eq. 3).
- Layer 2 (Hop 1 from query position): The final query token ([SRC-T]) matches its CONT(query) against BUF1([BRG-T]) (both hold [SRC-T]) to retrieve [BRG-T] into its Layer-2 buffer:
  Attn-Logit(query -> [BRG-T]) = CONT(query)^T Q^(2)^T K^(2) BUF1([BRG-T]) = beta * <BUF1([BRG-T]), CONT(query)>,
  w_2 = tilde_S(beta * <CONT(query), BUF1([BRG-T])>, 2N),
  BUF2(query) = w_2 * CONT([BRG-T])     (Eq. 4).
- Layer 3 (Hop 2 from query position): The query token now matches BUF2(query) (holding [BRG-T]) against BUF1([END-T]) (also holding [BRG-T] from Layer 1) to retrieve [END-T] and predict it:
  Attn-Logit(query -> [END-T]) = BUF2(query) Q^(3)^T K^(3) BUF1([END-T]) = gamma * <BUF2(query), BUF1([END-T])>,
  w_3 = tilde_S(gamma * <BUF2(query), BUF1([END-T])>, 2N),
  Output = w_3 * CONT([END-T])          (Eq. 5),
  Loss = -log[tilde_S(xi * w_3, V)]     (Eq. 6), where ReadOut[VAL([END-T])] = xi * e_{[END-T]}.

## kv_handling
Standard multi-layer dense Transformer KV handling: each layer computes its own Q, K, and V projections from the residual stream at that layer (with causal masking). Keys and values are NOT frozen across the 3 layers; in fact, Layer 1's output writes parent-token copies into the residual buffer BUF1 of child tokens ([BRG-T] and [END-T]), which alters the Keys that Layers 2 and 3 subsequently attend to. No KV cache budget, eviction, compression, or sparsity is used.

## sparse_or_dense
Dense softmax attention throughout (no sparse top-k routing). The analytical 3-parameter model uses an approximate dense SoftMax operator tilde_S(u, M) = exp(u) / (exp(u) + M) where M = N or 2N represents the remaining dense context positions.

## value_conditioned_routing
Yes (across layers, not within a layer). In Layer 2, the query token attends to [BRG-T] and copies its value CONT([BRG-T]) into BUF2(query); in Layer 3, BUF2(query) is used as the query representation to match BUF1([END-T]) and route to [END-T] (Eq. 4-5, p. 17). Thus, what Layer 3 reads depends directly on the value retrieved in Layer 2. However, Layer 2 and Layer 3 routing also depend on Layer 1 having modified the keys (BUF1) of [BRG-T] and [END-T] via parent-to-child copying.

## within_layer_iterations
None. Each layer performs a single dense attention pass (no within-layer loops, no weight sharing across layers, no multi-round re-routing within a layer). The authors explicitly establish that 1-layer and 2-layer Transformers fail on the task and a 3-layer Transformer is minimal (p. 3, p. 6).

## experiments
1. Pre-trained & LoRA fine-tuned LLMs (Section 2, Appendix A, pp. 3-5, 13-15):
   - Dataset: >50,000 synthetic contexts across 6 templates (family, geographical, biological, arithmetic) with K in {1, 2, 3, 4, 5} two-hop chains (1 target + K-1 distractor chains, randomly permuted premises; fake location/biology entity names + real names/languages; max seq len 128).
   - Fine-tuning: LoRA (r=16, alpha=32, dropout=0.05, targets=["q_proj", "k_proj", "v_proj", "o_proj"], fp16, 3 epochs, batch size 16, AdamW lr=2e-4) on 1,000 curated prompts with K=2 (1 distractor).
   - Metric: average probability assigned to the first token of [END-T] vs. [END-NT] across K=1..5 (standard errors in parentheses):
     * Llama2-7b base: [END-T] = 0.82 (K=1), 0.41 (K=2), 0.31 (K=3), 0.25 (K=4), 0.20 (K=5); [END-NT] = NA, 0.34, 0.20, 0.14, 0.11. Fine-tuned (K=2): [END-T] = 1.00, 1.00, 0.92, 0.89, 0.86; [END-NT] = NA, 0.00, 0.04, 0.03, 0.03.
     * Qwen2.5-7B base: [END-T] = 0.80, 0.29, 0.26, 0.26, 0.24; [END-NT] = NA, 0.27, 0.10, 0.06, 0.05. Fine-tuned (K=2): [END-T] = 1.00, 1.00, 1.00, 1.00, 0.99; [END-NT] = NA, 0.00, 0.01, 0.00, 0.00.
     * Llama3.1-8B base: [END-T] = 0.90, 0.40, 0.32, 0.29, 0.27; [END-NT] = NA, 0.37, 0.19, 0.13, 0.10. Fine-tuned (K=2): [END-T] = 1.00 across K=1..5; [END-NT] = 0.00 across K=2..5.
     * OLMo-7B base: [END-T] = 0.72, 0.37, 0.25, 0.18, 0.14; [END-NT] = NA, 0.32, 0.19, 0.14, 0.11. Fine-tuned (K=2): [END-T] = 1.00, 1.00, 0.66, 0.57, 0.50; [END-NT] = NA, 0.00, 0.17, 0.14, 0.12.
2. Small Transformer from scratch (Section 3, Appendix B, pp. 5-9, 13, 16):
   - Task: Symbolic two-hop reasoning with 5 chains (4 distractors), sequence length N=23 (<BOS> + 10 2-token premises + query [SRC-T]).
   - Architecture: 3-layer Transformer with 1 attention head per layer (attention-only performs equivalently to with-MLP; 1-layer and 2-layer models fail). Pre-LN, positional embeddings, Adam lr=0.0003, batch size 512, weight decay 0.01, 10,000 steps.
   - Key dynamics: Slow learning phase (steps 0-800) with ~0.2 uniform guessing over all 5 [END] tokens; abrupt phase transition around step 800 to near-zero loss and ~1.0 probability on [END-T].
3. 3-parameter analytical simulation (Appendix C, pp. 15-18):
   - SGD lr=0.1, xi=30, 2,000 steps; skips the slow learning phase (loss stays flat ~3.5 for ~1,000 steps) and reproduces synchronized phase transition in (alpha, beta, gamma) around step 1,000.

## theory
none (no formal theorems or proofs; Appendix C states two empirical "causal" hypotheses, Hypothesis C.1 and Hypothesis C.2, tested via a 3-parameter dynamical system in Equations 2-6, and Section 1.1 cites Sanford et al. [2024b] that log k layers are necessary and sufficient for in-context k-hop reasoning).

## claims_already_covered
(1) Equal-budget multi-round vs. one-shot wide top-k: Not covered (dense attention only; no sparse top-k or KV read budget).
(2) Sparse multi-round >= dense multi-round at long context (denoising softmax dilution): Not directly covered (dense attention only), though their finding that pre-trained dense LLMs collapse to ~1/K random guessing when distractors are present and that slow-phase dense attention uniformly averages over all child tokens (Eq. 1, p. 8) empirically illustrates distractor/softmax dilution.
(3) Cheap re-routing (candidate pool re-ranking / block summaries): Not covered.
(4) Theory on "rounds of adaptive access per layer" alongside depth and cache size: Not covered (paper analyzes layer depth—showing 3 layers are minimal—and cites Sanford et al. [2024b] on log k depth, with no within-layer adaptive rounds model).
(5) Order-agnostic hops (each hop initiated from the current position reading backwards): Partly illuminated as a contrast/hybrid. In their 3-layer mechanism, Layer 1 performs local forward parent-to-child copying at every premise ([SRC]->[BRG] and [BRG]->[END]), whereas Layers 2 and 3 both initiate from the final query position and read backwards (query->[BRG-T] then query->[END-T]). Thus, the query-side hops are backward reads from the current position, but they depend on Layer 1 having first modified the keys of [BRG-T] and [END-T].
(6) Plug-in for DSA/NSA/MoBA/QSA or GQA head chaining in a pretrained model (Qwen3.5): Not covered (fine-tunes standard dense Llama2-7B, Qwen2.5-7B, Llama3.1-8B, and OLMo-7B via LoRA).

## differentiators
1. Mechanistic interpretability & fine-tuning vs. sparse attention architecture: twohop_mech diagnoses why dense pre-trained LLMs fail on two-hop reasoning with distractors and reverse-engineers how a 3-layer dense Transformer solves it over training; Read-then-Route proposes an inference/training-time sparse attention mechanism that splits a per-query KV budget B into T adaptive rounds within a single layer.
2. Cross-layer depth with unfrozen keys vs. within-layer iterations with frozen KV cache: twohop_mech uses 3 separate layers where Layer 1 mutates the representations (and hence keys) of [BRG-T] and [END-T] to store their parent tokens before Layers 2 and 3 run. Read-then-Route freezes the layer's KV cache from the layer input and updates only the query q_{t+1} = q + W_t o_t across T rounds inside one layer.
3. Dense uniform softmax vs. top-(B/T) sparse selection: twohop_mech does not restrict remote KV reads or perform sparse routing/re-ranking.
4. No architectural plug-in or GQA head-chaining: twohop_mech uses standard LoRA on dense attention projections (q/k/v/o_proj) rather than zero-initialized sequential head chaining or sparse-indexer reuse.

## useful_for_us
1. Ready-made distractor benchmarks: Both the 6-template natural-language two-hop dataset with fake entities (Section 2.1, Appendix A.1) and the symbolic two-hop dataset with K-1 distractors (Section 3.1) expose a sharp vulnerability in base LLMs (collapsing to ~1/K probability on [END-T] due to distractor interference/dilution). Useful for testing whether Read-then-Route + sparse top-k denoising suppresses distractor interference better than dense attention or one-shot top-k.
2. Crucial architectural implication for within-layer frozen-KV re-routing: In twohop_mech's sequential query mechanism, the query position executes Hop 1 (query -> [BRG-T]) and Hop 2 (query -> [END-T]) across Layers 2 and 3 ONLY because Layer 1 already ran at every premise position to write parent->child key buffers (BUF1([BRG-T]) = w1 CONT([SRC-T]), BUF1([END-T]) = w1 CONT([BRG-T])). For Read-then-Route (frozen KV cache within a single sparse layer):
   - Positive implication: Once an earlier layer in a multi-layer LLM (like Qwen3.5) has done Layer-1-style local parent-to-child key binding, a single downstream Read-then-Route layer CAN perform both Hop 1 and Hop 2 at the query position within one layer using T=2 rounds (q_1 -> [BRG-T], q_2 = q + W_1 o_1 -> [END-T]), collapsing two sequential layers into one layer or converting parallel GQA heads into chained Hop-1 -> Hop-2 heads.
   - Limitation/design constraint: If no preceding layer has copied parent tokens into child keys (e.g., in a 1-layer model or if keys only contain raw uncontextualized tokens), frozen-KV within-layer re-routing from the query token cannot match [SRC-T] to [BRG-T] or [BRG-T] to [END-T] via dot-product keys alone, unless keys already carry local neighbor/window context (e.g., block summaries or local convolution/earlier layer).
3. Baseline & generalization behavior: Shows LoRA fine-tuning on K=2 suffices to flip Llama2-7B / Qwen2.5-7B / Llama3.1-8B from ~1/K guessing to 0.86-1.00 at K=5 (Tables 1, 3, 4, 5), providing a useful fine-tuning protocol and sanity check.

## papers_to_follow_up
- Transformers, parallel computation, and logarithmic depth (arXiv:2402.09268) - Sanford, Hsu, & Telgarsky (2024b)
- Hopping too late: Exploring the limitations of large language models on multi-hop queries (arXiv:2406.12775) - Biran et al. (2024)
- Do large language models latently perform multi-hop reasoning? (arXiv:2402.16837) - Yang et al. (2024b)
- Grokked transformers are implicit reasoners: A mechanistic journey to the edge of generalization (arXiv:2405.15071) - Wang et al. (2024a)
- Extractive structures learned in pretraining enable generalization on finetuned facts (arXiv:2412.04614) - Feng, Russell, & Steinhardt (2024)
- How do language models bind entities in context? (arXiv:2310.17191) - Feng & Steinhardt (2023)
- One-layer transformers fail to solve the induction heads task (arXiv:2408.14332) - Sanford, Hsu, & Telgarsky (2024a)
- The mechanistic basis of data dependence and abrupt learning in an in-context classification task (ICLR 2024) - Gautam Reddy (2023)

## quotes
> "This pictures a sharp phase transition from an initial stage of random guessing to the emergence of a structured sequential query mechanism, where the model first retrieves the preceding and the bridge concepts in the early layers and then uses them to infer the final answer." (p. 1)

> "We show that two-layer Transformers cannot solve this task; the minimal architecture required is a three-layer Transformer. Theoretically, it has been shown that a Transformer with log k layers is both necessary and sufficient to perform k-hop reasoning in context [Sanford et al., 2024b]." (p. 3)

> "Surprisingly, the model achieves high accuracy in identifying the [END-T] when no distractors are present, but exhibits a dramatic drop in performance even with a single distractor... the next-token probability assigned to the (first token of) every possible end entities in the context ([END-T] and all [END-NT] entities) are approximately 1/K" (p. 4)

> "Surprisingly, despite the final layer query token attending to all preceding child tokens, the resulting next-token probabilities strongly favor [END] tokens, resulting in the random guessing over all [END] tokens instead of all child tokens of the premises (as [BRG] tokens are also child tokens in some premises)." (p. 8)

> "In the second layer, the only significant attention occurs primarily between the query token and the target bridge token ([BRG-T]). ... Since the [BRG-T] token already contains information from its parent (the [SRC-T] token) due to the first-layer copying, the query token now possesses information from both [SRC-T] and [BRG-T] tokens." (p. 9)

> "In the final layer, attention exclusively connects the query token and the target end token ([END-T]). This selective attention arises because both tokens share information from the target bridge token ([BRG-T]): the [END-T] token received this information directly from [BRG-T] in the first layer, while the query token obtained it indirectly through the second layer." (p. 9)
