# Multi-Token Attention  (`mta`, arXiv 2504.00927)

**Overlap:** low — The overlap is strictly at the high-level motivation and a minor initialization trick, not in the mechanism or problem regime:
- Shared motivation: Both papers start from the premise that standard attention's reliance on a single query-key dot product (q_i . k_j) is a fundamental information bottleneck for locating complex relevant context, especially in long sequences.
- Shared retrofitting trick (minor): Appendix I shows that an architectural modification to attention can be initialized as an identity/no-op inside pretrained LLMs (Llama 3.1/3.2) and continually finetuned without breaking initial performance—analogous in spirit to our zero-initialized W_t when chaining GQA heads in pretrained Qwen3.5.
- No mechanistic overlap: MTA is a dense, single-pass attention mechanism that widens the local receptive field over neighboring queries, neighboring keys, and parallel heads via convolutions *before* multiplying by V. It has no KV budget sparsity, no iterative rounds, and no value-conditioned routing.

## summary
Multi-Token Attention (MTA; Golovneva et al., COLM 2025) argues that standard soft attention suffers from a "single token attention" bottleneck because each attention weight depends on only a single query-key dot product, making it hard to locate context matching multiple criteria (e.g., a sentence mentioning both "Alice" and "rabbit") without compressing everything into one vector. To address this, MTA augments dense causal multi-head attention with learnable 2D convolutions over local query and key windows (c_q x c_k) and non-overlapping head-group mixing convolutions (c_h) applied both pre-softmax and post-softmax, followed by group normalization with learnable scalar sigmoid gating. Evaluated on a multi-letter block-matching toy task, 880M SlimPajama pretraining (105B tokens), 2K->4K context extension, LAMBADA, multi-needle Needle-in-a-Haystack, BabiLong QA1-5, 300M-1B scaling laws, and continual finetuning of pretrained 1.4B and Llama 3.1/3.2 (1B/3B/8B) models, MTA consistently improves perplexity and multi-needle/long-range retrieval over standard Transformer, DIFF Transformer, and Talking Heads baselines with ~0.001% extra parameters (though with significant memory/throughput overhead in unoptimized PyTorch due to lacking FlashAttention support).

## mechanism
Standard attention computes logits A_hat = Q K^T / sqrt(d) and weights A = Softmax(Mask_{-inf}(A_hat)), where each weight depends on only one query-key pair (q_i, k_j). MTA modifies attention weight computation (without altering K or V) via three components:
1. Key-query convolution (Sec. 3.1): Applies a 2D convolution Conv2d_theta with kernel (c_q, c_k) over the query and key length dimensions (separate theta per head, causal over queries so only past queries i - i' for i' >= 0 are used, and masked over future keys). Pre-softmax version (Eq. 3-5):
   a_{ij} = Softmax( sum_{i'=0}^{c_q-1} sum_{j'=-floor(c_k/2)}^{ceil(c_k/2)-1} 1_{i >= j-j'} theta_{i',j'} q_{i-i'} k_{j-j'}^T / sqrt(d) )
   implemented with double causal masking as: A = Softmax(Mask_{-inf}(Conv2d_theta(Mask_0(A_hat)))) (Eq. 5).
   Post-softmax version (Eq. 6): A = Mask_0(Conv2d_theta(Softmax(Mask_{-inf}(A_hat)))).
2. Head mixing convolution (Sec. 3.2, Eq. 7): Splits M heads into M / c_h non-overlapping groups of size c_h and applies a linear mixing kernel across heads within each group, either post-softmax (e.g., for c_h=2: A^1_new = w_{11} A^1 + w_{12} A^2, A^2_new = w_{21} A^1 + w_{22} A^2) or pre-softmax (on A_hat^1, A_hat^2).
3. Combined MTA & Gated Group Norm (Sec. 3.3, Fig. 1): Pre-softmax (or post-softmax) key-query and head mixing can be combined into a 3D convolution (c_q x c_k x c_h). By default in experiments (Sec. 4, Table 5, Table 8), MTA applies the convolutions BOTH pre-softmax and post-softmax, with key-query conv on every 4th layer (c_q=6, c_k=11) and head conv on all layers (c_h=16), kernels initialized to identity (Sec. 4.6), followed by AV, Group Normalization with learnable scalar sigmoid gating per head/layer (replacing DIFF Transformer's depth scaling), concatenation, and W_o.

## kv_handling
Standard dense full-context KV cache computed once per layer from hidden states H (K = H W_k, V = H W_v) and kept unmodified. No KV compression, eviction, or sparse selection. Because MTA operates on full dense logit and probability maps, Appendix A (p. 13) notes it is not currently compatible with optimized fused attention kernels such as FlashAttention/SDPA.

## sparse_or_dense
Dense. Attention scores and weights are computed over all causal keys without any top-k or block-sparse selection.

## value_conditioned_routing
No. Attention weights are computed purely from Q and K (via QK^T / sqrt(d) and convolutions over neighboring queries, neighboring keys, and parallel head groups) before any multiplication with V. There is no sequential or conditional read of values V, and no mechanism where the values retrieved in an earlier step determine which tokens are attended to next.

## within_layer_iterations
None. Each MTA layer executes a single forward pass (pre-softmax conv -> softmax -> post-softmax conv -> AV -> gated group norm). There are no iterative within-layer refinement rounds, no adaptive re-querying, and no sequential/conditional KV reads.

## experiments
- Motivating Toy Task (Sec. 4.1, Table 1, App. C): 4-layer, 2-head, D=256 causal Transformer on up to 50 blocks of N in {5, 8} random letters followed by L=2 query letters (find the unique block containing both letters; output All, First, or Last). Error rates (%): for N=5, Transformer 51.6 / 78.2 / 1.3 vs. MTA 0.1 / 0.0 / 0.0; for N=8, Transformer 31.2 / 28.9 / 58.4 vs. MTA 0.1 / 0.0 / 0.0 (c_q=2, c_k=2N-1, pre-softmax key-query conv only).
- 880M Pretraining (Sec. 4.2, Table 2): 876.6M params (24 layers, D=1536, M=16, context 2048, RoPE theta=100k) trained on 105B tokens of SlimPajama (Lingua). Key-query conv (c_q=6, c_k=11) on every 4th layer, head conv (c_h=16) on all layers. Avg validation PPL (2 seeds): Transformer 11.25, DIFF Transformer 11.15, Talking heads 11.04, MTA 10.91 (+0.001% params).
- Standard Benchmarks (Table 3): Zero-shot avg over BoolQ, PIQA, SIQA, HellaSwag, WinoGrande, ARC-e, ARC-c, OBQA + 5-shot MMLU: Transformer 43.7, DIFF 43.9, Talking heads 44.4, MTA 44.9.
- Long-Context Finetuning (Sec. 4.3, Table 2): Extended 2048 -> 4096 context for 10.5B tokens (RoPE theta=500k). Avg SlimPajama PPL: Transformer 11.02, DIFF 10.89, Talking heads 10.88, MTA 10.65.
- Long-Range Dependency Tasks (Sec. 4.4):
  * LAMBADA PPL (Table 4, standard / OpenAI): Transformer 17.6 / 9.5, DIFF 14.9 / 9.3, Talking heads 15.1 / 8.9, MTA 13.2 / 8.4.
  * Multi-Needle Needle-in-a-Haystack (Fig. 3, App. G Fig. 8): 2, 4, 6, 8, 10 shuffled needles at 2K (pretrained) and 4K (finetuned) contexts across depths (500 samples/setup); MTA consistently achieves higher retrieval accuracy, especially for more needles and deeper context positions.
  * BabiLong QA1-5 (Fig. 5 left, App. E Fig. 7): 0K, 1K, 2K, 4K distraction tokens; MTA outperforms all baselines on average, especially at 4K distraction (though on 3-fact QA3, all models perform poorly near 16.67% random chance).
- Ablations & Scaling Laws (Sec. 4.6, Table 5, Fig. 5-6): Scaling across 300M, 550M, 1B (+880M) shows ~2-3% PPL gain over Transformer. Adding key-query conv to just 2 layers beats baselines, and 6 layers (every 4th of 24) balances accuracy and cost. Identity initialization leads to better convergence and final performance, while models initialized with zero and 0.3 values reduce average validation perplexity by 0.02 and 0.08 correspondingly (Sec. 4.6, p. 8). Group norm + scalar sigmoid gating gives best PPL (10.90 vs 10.92 depth scaling, 10.99 no norm, 11.41 sqrt layer-norm scaling).
- Continual Finetuning of Pretrained Models (App. I, Table 10): Identity-initialized MTA inserted into pretrained models and continuously trained on SlimPajama (10.5B tokens for 1.4B model; 5.3B tokens for Llama 3): 1.4B Transformer->MTA 10.69->10.61 (vs MTA-pretrained 10.44); Llama 3.2 1B 10.53->10.46; Llama 3.2 3B 8.93->8.89; Llama 3.1 8B 8.53->8.48.
- Runtime/Memory (App. F, Table 9, 32x H200 GPUs, unoptimized PyTorch): Transformer (SDPA) 17.5 GB / 54.3k TPS vs. MTA 73.8 GB / 5.7k TPS.

## theory
None (no formal theorems). Appendix B (pp. 13-14) gives an algebraic remark showing that post-softmax and pre-softmax head-mixing convolution across c_h = 2 heads can be rewritten as a normal attention head with twice the rank in W_v W_o or W_q W_k^T (though not truly independent because parameters are shared across the mixed heads).

## claims_already_covered
None of our core claims (1)-(6) are covered by MTA, with only a tangential parallel to the initialization trick in (6):
- (1) Multi-round re-routing vs. one-shot wide top-k at equal KV budget: NOT covered. MTA is dense full-context attention with no KV budget, no top-k selection, and no multi-round routing.
- (2) Sparse multi-round >= dense multi-round (denoising softmax dilution): NOT covered. MTA operates strictly in the dense attention regime (trying to focus dense softmax via local convs, head contrast, and group norm rather than top-k sparsity).
- (3) Cheap re-routing without multiplying indexer scans by T: NOT covered. MTA computes the full dense QK^T matrix and applies 2D/3D convolutions, increasing memory/compute substantially (App. F, Table 9).
- (4) Theory on "rounds of adaptive access per layer" / k-hop pointer chasing: NOT covered. No adaptive-access or pointer-chasing theory is given.
- (5) Order-agnostic hops from current position reading backwards: NOT covered. MTA's key-query convolution only mixes contiguous local windows (size c_q x c_k, e.g., 6 x 11) and parallel heads, so it cannot jump across arbitrary distances conditioned on retrieved values within a layer (notably, MTA still performs near random ~10-18% on 3-hop BabiLong QA3 in App. Fig. 7).
- (6) Plug-in for DSA/NSA/MoBA/QSA; chaining GQA heads with zero-init in pretrained models: NOT covered as a sparse plug-in or head-chaining mechanism. However, App. I provides a closely related continual-adaptation precedent: inserting identity-initialized MTA convolutions into pretrained Llama 3.1/3.2 models preserves initial layer outputs and enables effective continual finetuning (5.3B tokens).

## differentiators
1. Dense single-pass vs. Sparse iterative budgeted access: MTA attends densely to all past tokens (no KV budget B, no top-k selection) and is currently incompatible with FlashAttention/SDPA because it materializes and convolves over the full attention matrix (App. A, p. 13). Read-then-Route is explicitly designed for budgeted sparse attention (B/T tokens per round).
2. Query/Key-only local convolution vs. Value-conditioned routing: MTA's attention weights depend solely on Q and K (plus local neighboring Q/K pairs within c_q x c_k and parallel head groups) before touching V. There is no reading of values V to steer where to look next. Read-then-Route updates q_{t+1} = q + W_t o_t from the retrieved value output o_t so subsequent reads depend on the content of earlier reads.
3. Local contiguous pattern matching vs. Arbitrary-distance multi-hop retrieval: MTA solves multi-token lookup when tokens co-occur within a contiguous key window of width c_k (e.g., 11 tokens in a sentence) and query window c_q (e.g., 6 tokens). It cannot link two facts separated by thousands of tokens via an intermediate entity/pointer inside one layer; Read-then-Route performs order-agnostic long-range hops anywhere in the KV cache.
4. Parallel head mixing vs. Sequential chained heads: MTA linearly mixes parallel heads' attention maps simultaneously (algebraically equivalent to a 2x-rank single-pass projection with tied parameters, App. B), whereas Read-then-Route chains rounds/heads sequentially so later reads condition on earlier heads'/rounds' value outputs.

## useful_for_us
- Framing & Motivation: Cite MTA as establishing the "single token attention" (single q.k) limitation, while contrasting our work: MTA only aggregates *contiguous local* Q/K windows and *parallel* heads without reading V, whereas true multi-hop pointer chasing across arbitrary positions requires *value-conditioned* sequential routing.
- Benchmarks & Failure Modes to Target:
  * BabiLong QA1-5 (especially QA2 two-supporting-facts and QA3 three-supporting-facts, App. Fig. 7): MTA gets ~20-30% on QA2 and remains near 16.67% random chance on QA3—an ideal long-context multi-hop benchmark where Read-then-Route can directly demonstrate gains from value-conditioned hops.
  * Multi-needle shuffled Needle-in-a-Haystack (2-10 needles across depths, Sec. 4.4) and LAMBADA (standard & OpenAI).
  * Toy task design (Sec. 4.1, App. C): MTA's block-matching task can be adapted into a *non-local two-hop* pointer-chasing toy task where local Q/K convolution cannot bridge separated clues.
- Design & Retrofitting Tricks:
  * Identity/no-op initialization for pretrained continual finetuning (App. I): inserting identity-initialized modules into pretrained Llama 3.1/3.2 preserves initial behavior and adapts in 5.3B tokens—strong precedent for our zero-initialized W_t when chaining GQA heads in pretrained models (e.g., Qwen3.5).
  * Layer-sparse placement (Sec. 4.2, Fig. 5 right): applying the new mechanism to every 4th layer retains most benefits at lower cost.
  * GroupNorm + scalar sigmoid gating (Sec. 3.3, Table 5): effective stabilization/gating recipe for modified attention outputs.

## papers_to_follow_up
- Differential Transformer (arXiv:2410.05258)
- Talking-Heads Attention (arXiv:2003.02436)
- BabiLong: Testing the Limits of LLMs with Long Context Reasoning-in-a-Haystack (Kuratov et al., 2025)
- Not All Memories are Created Equal: Learning to Forget by Expiring (Sukhbaatar et al., 2021)
- KV Shifting Attention Enhances Language Modeling (arXiv:2411.19574)
- Scalable-Softmax is Superior for Attention (arXiv:2501.19399)
- softmax is not enough (for sharp out-of-distribution) (arXiv:2410.01104)
- Contextual Position Encoding: Learning to Count What's Important (arXiv:2405.18719)

## quotes
> However, individual attention weights are determined by the similarity of only a single query and key token vector. This “single token attention” bottlenecks the amount of information used in distinguishing a relevant part from the rest of the context. (page 1)

> We argue that the dependency on single token vector similarity brings a fundamental limitation to the attention mechanism. In many cases, the relevant part of the context cannot be identified by a single token. For example, looking up a sentence that mentions both “Alice” and “rabbit” requires the query vector to encode both tokens. Looking up “Alice” with one attention head and using another head for “rabbit” could find their mentions separately, but is not sufficient to pinpoint where both are mentioned together. (page 1)

> In particular, we design convolution operations over attention weights that operate on three dimensions: keys, queries, and attention heads. This allows its attention weights to condition on neighboring keys, previous queries, and other heads. (page 2)

> Unfortunately, normal attention lacks such interaction between attention maps, and instead only uses them to compute output values. Even if we use different attention heads to find “Alice” and “rabbit”, there is no mechanism to combine these attention weights. (page 3)

> To the best of our knowledge, the Multi-Token Attention method is not currently compatible with the popular optimized attention kernels. (page 13)

> Since the main component of MTA is a convolution, we can initialize it to identity and insert it in an existing a Transformer layer. Such a modification will not change the output of the layer, so when we start training the model, it should maintain its performance. (page 26)
