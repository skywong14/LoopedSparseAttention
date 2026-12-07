# Reducing Transformer Key-Value Cache Size with Cross-Layer Attention  (`cla`, arXiv 2405.12981)

**Overlap:** low — There is a superficial structural analogy: in CLA2, two consecutive layers attend to the exact same frozen (K, V) tensor, and the second layer's query Q_{l+1} is computed from the post-layer-l hidden state (which depends on layer l's attention output values). However, the overlap with Read-then-Route is low because: (1) CLA uses standard dense softmax attention over all tokens in every layer, with no sparse selection, no remote-KV read budget B, and no value-conditioned routing of which tokens to read next; (2) CLA operates across separate full transformer layers (including Out projection, LayerNorm, and SwiGLU FFN between the two queries) rather than lightweight zero-init query updates within a single attention layer; (3) CLA targets KV cache *storage* reduction across layers and explicitly notes it does not reduce per-step attention memory bandwidth, whereas Read-then-Route targets sparse KV *read bandwidth* and adaptive multi-hop retrieval within a layer; and (4) CLA only evaluates seq_len=2048 pretraining from scratch.

## summary
Brandon et al. (2024) propose Cross-Layer Attention (CLA), an architectural modification that reduces LLM KV cache memory footprint by sharing key and value projections across adjacent transformer layers, orthogonally to Multi-Query Attention (MQA) and Grouped-Query Attention (GQA). Only a subset of layers compute and cache K and V activations, while subsequent layers in a sharing group compute their own Q projection and reuse the cached K and V from the preceding KV-producing layer in standard dense attention. Pretraining Llama-like 1B-parameter (30B tokens) and 3B-parameter (100B tokens) models from scratch on SlimPajama at sequence length 2048, the authors show that uniform pairwise sharing combined with MQA (MQA-CLA2) provides the best accuracy/memory Pareto frontier—achieving an additional 2x KV cache reduction over plain MQA with minimal perplexity loss (0.04 val PPL at 1B) or even improved perplexity after learning-rate tuning (9.34 vs. 9.52 val PPL at 3B with d_head=128), while outperforming equal-KV MQA baselines with smaller head dimensions.

## mechanism
Cross-Layer Attention (CLA) modifies the standard transformer so that only a subset of layers compute K and V projections, while adjacent subsequent layers reuse the K and V activations produced by an earlier layer. In standard MHA/GQA, per-token KV storage per layer is 2 * n_query * d_head (MHA) or 2 * n_group * d_head (GQA, with MQA as n_group = 1), where n_query * d_head = d_model. With CLA sharing factor s (e.g., CLA2 for pairs of consecutive layers, CLA3 for groups of 3):
- KV-producing layer l computes: Q_l, K_l, V_l from its normalized hidden state (using separately learnable affine LayerNorm parameters for Q and KV projection blocks in CLA models, Section 3.1), caches (K_l, V_l), performs standard causal dense softmax attention, applies Out projection + residual + Norm + SwiGLU FFN to produce hidden state h_{l+1}.
- KV-sharing layer l+1 computes only Q_{l+1} (no K, V projections), performs standard causal dense softmax attention using Q_{l+1} against the cached (K_l, V_l) from layer l, and applies its own Out projection + residual + Norm + SwiGLU FFN.
No explicit formal equations for attention or routing are written in the paper beyond the per-token KV cache size formulas (2 * n_query * d_head and 2 * n_group * d_head) and the constraint n_query * d_head = d_model.

## kv_handling
KV projections are computed only at a subset of layers (e.g., every 2nd layer in uniform CLA2, reducing KV layers from 20 to 10 in 1B models) and stored in the KV cache. Layers without KV projections reuse the frozen K and V activations cached by the earlier layer in their sharing group. This shrinks KV cache memory footprint by the sharing factor s (2x for CLA2), orthogonal to MQA/GQA/MHA. However, the paper explicitly notes (p. 4) that shared KV cache layers must still be separately re-read from main memory in each attention layer, so CLA does not directly reduce per-step attention memory bandwidth or core attention decoding latency.

## sparse_or_dense
Dense causal softmax attention in every layer (every layer attends over all prior tokens in the context; CLA only reduces how many distinct layers materialize K and V).

## value_conditioned_routing
no — CLA uses standard dense causal attention in every layer and performs no sparse token selection or routing. Although layer l+1 computes its query Q_{l+1} from hidden states produced after layer l's attention output (Out projection + residual + Norm + FFN), which indirectly depends on values attended in layer l, every layer still attends densely to all tokens rather than routing which remote KV entries to read.

## within_layer_iterations
none — There are no within-layer iterations; each attention block executes a single dense pass, and KV reuse happens strictly across consecutive transformer layers (with full Out projection, LayerNorm, and SwiGLU FFN blocks between them).

## experiments
Pretraining from scratch on SlimPajama (GPT-NeoX BPE tokenizer), Llama-like pre-norm architecture (SwiGLU, RoPE, no dropout), sequence length 2048, batch size 2048 (~4M tokens/step), AdamW (beta1=0.9, beta2=0.95, wd=0.1, grad clip 1.0, 5% linear warmup + cosine decay to 10%), BF16 on H100s.
- 1B scale (d_model=2048, ffn=5472, 20 layers, 30B tokens):
  * Fixed LR=3e-4 design-space exploration (Table 1, ~4M-token SlimPajama val PPL): Non-CLA baselines span H128-MHA (163,840 B/tok, 13.15 PPL) -> H128-GQA4 (40,960 B/tok, 13.36) -> H128-GQA2 (20,480 B/tok, 13.52) -> H128-MQA (10,240 B/tok, 13.54) -> H64-MQA (5,120 B/tok, 13.81) -> H46-MQA (3,680 B/tok, 13.96) -> H32-MQA (2,560 B/tok, 14.37). MQA+CLA2 achieves 13.49 (H512, 20,480 B/tok), 13.51 (H256, 10,240 B/tok), 13.60 (H128, 5,120 B/tok), 13.73 (H90, 3,600 B/tok), 13.89 (H64, 2,560 B/tok) — improving PPL by 0.21–0.48 at equal KV footprint vs. H64/H46/H32-MQA. Ablations: GQA2-CLA2 matches MQA-CLA2 at equal KV (13.59 at 10,240 B/tok); CLA3 (13.77) and CLA4 (13.95) are worse than CLA2 at equal KV footprint; non-uniform sharing (KeepEnds 13.62, DenseFront 13.75, DenseBack 14.03) all underperform uniform CLA2 (13.60).
  * LR-tuned 1B comparison (Tables 3–4): H128-MQA (LR 1.5e-3, 10,240 B/tok, Val PPL 12.39, Wikitext PPL 19.30) vs. H128-MQA-CLA2 (LR 2.25e-3, 5,120 B/tok, Val PPL 12.43, Wikitext PPL 19.29) vs. H64-MQA (LR 2.25e-3, 5,120 B/tok, Val PPL 12.74, Wikitext PPL 20.00). Downstream LM Eval Harness (HellaSwag, PIQA, WinoGrande, SciQ, OBQA, BoolQ, ARC-E): all within 1–5 percentage points, no consistent winner.
- 3B scale (d_model=3072, ffn=8192, 32 layers, 100B tokens):
  * Set 1 (LR-tuned, Tables 5–6): H128-MQA (LR 6.75e-4, 16,384 B/tok, Val PPL 9.52, Wikitext 13.63), H128-MQA-CLA2 (LR 2.25e-3, 8,192 B/tok, Val PPL 9.34, Wikitext 13.25), H64-MQA (LR 1.00e-3, 8,192 B/tok, Val PPL 9.48, Wikitext 13.49). Downstream tasks show similar scores across all three.
  * Set 2 (d_head=64 vs 32 on a separate cluster/data order, LR 1.0e-3, Tables 7–8): H64-MQA (8,192 B/tok, Wikitext 12.94), H64-MQA-CLA2 (4,096 B/tok, Wikitext 12.99), H32-MQA (4,096 B/tok, Wikitext 13.34). Downstream tasks again similar.
- No long-context (>2048) evaluations and no actual inference latency/throughput measurements were run (left to future work).

## theory
none

## claims_already_covered
None of our claims (1)–(6) are covered by CLA:
- (1) Equal remote-KV read budget multi-round vs. one-shot wide top-k: Not covered (CLA uses dense attention with no sparse top-k or read-budget constraint).
- (2) Sparse multi-round >= dense multi-round at long context (2x2 interaction): Not covered (only dense attention at seq_len=2048; no sparse attention and no long-context evaluation).
- (3) Cheap re-routing (candidate pool / block summaries): Not covered (full dense attention over all causal tokens in every layer).
- (4) Theory on adaptive access rounds per layer / k-hop pointer chasing: Not covered (no theory in the paper).
- (5) Order-agnostic hops from current position reading backwards: Not covered (standard causal dense transformer layers).
- (6) Plug-in for DSA/NSA/MoBA/QSA and zero-init conversion of parallel GQA heads into chained heads in pretrained Qwen3.5: Not covered (trained from scratch; no sparse attention plug-in or pretrained GQA head chaining).

## differentiators
1. KV storage capacity vs. KV read bandwidth & sparsity: CLA shares dense KV caches across adjacent layers to cut KV cache *memory storage* by the sharing factor s, while explicitly noting (p. 4) that shared KV caches are still re-read in full from main memory at every layer and thus give no direct reduction in per-step attention memory bandwidth. Read-then-Route keeps the KV cache of one layer frozen and splits a sparse remote-KV *read budget* B across T rounds (B/T tokens per round) to cut memory bandwidth and improve retrieval via value-conditioned selection.
2. Mechanism & update cost: In CLA, the second pass over the shared KV happens in the *next transformer layer* after a full Out projection, residual, LayerNorm, SwiGLU FFN, and new Q projection. In Read-then-Route, rounds happen *within a single attention layer* via a small, zero-initialized query update q_{t+1} = q + W_t o_t without intervening FFN blocks.
3. Dense vs. value-conditioned sparse routing: CLA performs standard dense softmax attention over all causal tokens in every layer; Read-then-Route routes sparsely so that which keys/values are fetched in round t+1 depends on the values read in round t.
4. Scope & initialization: CLA trains 1B and 3B models from scratch at sequence length 2048 and leaves long-context and serving-efficiency benchmarks to future work; Read-then-Route targets long-context sparse attention, cheap candidate re-ranking, and zero-init plug-in/conversion of pretrained GQA/sparse-attention models.

## useful_for_us
1. Systems distinction to cite (p. 4): CLA explicitly distinguishes KV cache *storage* from per-step KV *memory bandwidth*, noting that sharing KVs across layers does not reduce attention bandwidth because shared KVs are still re-read densely at each layer—making sparse read-budget methods like Read-then-Route complementary.
2. Empirical precedent for querying a frozen KV cache twice: CLA2 shows that two sequential dense query passes over a single frozen KV cache (with an intervening FFN) is the Pareto sweet spot (beating sharing factors 3 and 4 as well as non-uniform layouts like KeepEnds/DenseFront/DenseBack), supporting the intuition that two adaptive reads over one KV cache suffice for strong quality.
3. Practical training observations: CLA uses separately learnable affine LayerNorm parameters for Q vs. KV projection blocks (p. 5) and finds that KV-sharing models can tolerate/benefit from higher optimal learning rates (e.g., 2.25e-3 vs. 1.5e-3 at 1B, 2.25e-3 vs. 6.75e-4 at 3B).
4. Benchmark/hyperparameter reference: 1B/3B SlimPajama Llama-style configs (Table 2) and EleutherAI LM Eval Harness suite (Tables 4, 6, 8) if running pretraining ablations at comparable scales.

## papers_to_follow_up
- You Only Cache Once: Decoder-Decoder Architectures for Language Models (Sun et al., 2024)
- DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model (DeepSeek-AI, 2024)
- Random-Access Infinite Context Length for Transformers / Landmark Attention (Mohtashami and Jaggi, 2023)
- Memorizing Transformers (Wu et al., 2022)
- H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models (Zhang et al., 2023)
- Scissorhands: Exploiting the Persistence of Importance Hypothesis for LLM KV Cache Compression at Test Time (Liu et al., 2023)
- Model Tells You What to Discard: Adaptive KV Cache Compression for LLMs / FastGen (Ge et al., 2024)
- Leave No Context Behind: Efficient Infinite Context Transformers with Infini-attention (Munkhdalai et al., 2024)

## quotes
> "CLA computes key/value projections for only a subset of layers in the model; the attention blocks in layers without key/value projections reuse the KV activations of previous layers." (page 2)

> "CLA is orthogonal to MQA/GQA/MHA, and can be combined with any of them. Moreover, in the same way that GQA allows varying ngroup to access a family of different attention configurations, CLA allows varying the number of layers which share the output of each KV projection, which we refer to as the sharing factor." (page 3)

> "Unlike MQA and GQA, CLA has no direct effect on the memory bandwidth consumed by the attention mechanism in each decoding step, because even shared KV cache layers must be separately re-read from main memory in each attention layer. CLA therefore has no direct effect on the latency of the core attention computation during decoding." (page 4)

> "When comparing all three models at their best learning rates, we found that the qualitative result from our design space exploration continues to hold: our CLA2 model incurs only a small (0.04 point) validation perplexity degradation relative to our dhead = 128 baseline while enjoying a 2× smaller KV cache footprint, and achieves a substantial (0.31 point) validation perplexity improvement compared to our dhead = 64 baseline while using the same amount of KV cache memory." (page 8)

> "After tuning the learning rates for each model, we observed a result different than we had expected: at 3B scale, our MQA-CLA2 model achieves substantially better perplexities than both our dhead = 128 and dhead = 64 MQA baselines." (page 9)

> "We leave end-to-end inference efficiency evaluations of large, long-context models employing CLA as an interesting problem for future work." (page 11)
