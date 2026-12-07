# Relaxed Recursive Transformers: Effective Parameter Sharing with Layer-wise LoRA  (`relaxed_recursive`, arXiv 2410.20672)

**Overlap:** none — This paper addresses model parameter compression and serving throughput via whole-block cross-layer weight tying + depth-wise LoRA adapters, rather than sparse attention or multi-round KV routing. It uses standard dense causal attention, computes fresh KV caches at every depth/loop, evaluates only at 2048 context length, and contains no token-level selection, no frozen KV cache, and no value-conditioned routing. Even the LoRA relaxation is applied across full Transformer blocks (MHA + FFN) to approximate an unshared deep model, which is orthogonal to Read-then-Route's within-layer `T`-round adaptive sparse KV retrieval.

## summary
Bae et al. (arXiv:2410.20672) compress pretrained causal LLMs (Gemma 2B, TinyLlama 1.1B, Pythia 1B) into smaller Recursive Transformers by tying parameters across repeated blocks of layers (CYCLE strategy, typically 2 or 3 loops) and uptraining on 15B–60B SlimPajama tokens with optional forward-KL knowledge distillation. To recover accuracy lost to strict layer tying, they introduce Relaxed Recursive Transformers, which attach depth-specific LoRA adapters to every shared linear matrix and initialize them via truncated SVD of the residual between the original unshared weights and the averaged tied weights (interpolating smoothly between a tied recursive model and the full-size model). Finally, they pair early-exit post-training with a proposed serving paradigm, Continuous Depth-wise Batching (CDB), demonstrating 2–3x theoretical decoding throughput gains in A100 simulations with oracle early exiting.

## mechanism
Converts a pretrained `L`-layer causal Transformer `h_t^l = f(h_t^{l-1}; Phi^l)` (Eq. 1, p. 3) into a parameter-shared **Recursive Transformer** using the CYCLE looping pattern with `B` blocks (where `B | L`):
  `h_t^l = f(h_t^{l-1}; Phi'_{((l-1) mod (L/B)) + 1})` for `l in [1, L]` (Eq. 2, p. 3),
tying all linear weights (`W_Q, W_K, W_V, W_out, FFN`) and RMSNorm/LayerNorm weights across loops. Three initializations for `Phi'` from the pretrained model are tested: Stepwise (interval-sampled layers keeping first and last fixed; best for strict tying), Average (mean of tied layers; best when relaxed), and Lower (first `L/B` layers).

The **Relaxed Recursive Transformer** adds depth-specific rank-`r` LoRA adapters `Delta_Phi'_l` for each virtual layer `l` on top of the shared weights:
  `h_t^l = f(h_t^{l-1}; Phi'_{((l-1) mod (L/B)) + 1}, Delta_Phi'_l)` (Eq. 3, p. 4),
so each shared linear layer computes `h = W' x + B A x` (`A in R^{r x k}`, `B in R^{d x r}`). Both shared weights `Phi'` and LoRAs `Delta_Phi'` are trained jointly during uptraining (`15B` or `60B` tokens, optionally with Forward-KL distillation from the full-size teacher). LoRAs are initialized via truncated SVD on the residual between the original unshared weight `W^l` and the tied weight `W'`:
  `U_r^l, Sigma_r^l, V_r^l = TruncatedSVD(W^l - W'_{((l-1) mod (L/B)) + 1}; r)` (Eq. 4, p. 5),
setting `B = U_r Sigma_r`, `A = V_r^T`, so `W x ≈ W' x + B A x` (Eq. 5, p. 5).

For serving, they propose **Continuous Depth-wise Batching (CDB)** (§2.4, p. 5-6), which batches tokens at different loop iterations from different requests together, amplified by early-exit post-training (`L = sum_{i=1}^B alpha_i L_i` with aggressive `alpha_i = 0.1` for `i < B`, `alpha_B = 1`, plus self-distillation from detached final-loop logits, p. 12 & Appendix J).

## kv_handling
Standard unshared per-depth dense KV caches. Every virtual layer `l in [1, L]` across loop iterations computes its own K and V projections using the shared `W_K', W_V'` (plus depth-specific LoRA deltas in Relaxed models) and maintains a separate KV cache. There is NO frozen KV cache across loops. In fact, when early-exiting is enabled, exited tokens still require computing KV caches in all remaining loop iterations (`l`) to avoid degrading subsequent tokens (p. 14-15, Appendix K p. 45); cross-layer KV sharing (e.g., CLA / YOCO) is left to future work (p. 15). Note that Gemma uses MQA (`N_KV = 1`) and TinyLlama uses GQA (`N_KV = 4`), and Table G.1 (p. 34-35) ablates LoRA rank on KV weights separately.

## sparse_or_dense
Dense. Standard full causal multi-head / multi-query / grouped-query self-attention (timed with FlashDecoding, p. 44). Page 14 explicitly notes: "we rather choose to focus on recursive dense designs", deferring sparse designs (pruning, MoE, activation-skipping) to future work.

## value_conditioned_routing
No. Attention is dense over all causal positions with no token selection or routing. The only per-token adaptive mechanism is optional early exiting (halting computation after an earlier loop block), not selecting which remote KV entries to read next.

## within_layer_iterations
None. Recursion occurs across whole Transformer blocks (`L/B` layers of MHA + FFN looped `B` times to reproduce depth `L`), not as multiple attention rounds within a single attention layer.

## experiments
- **Models converted**: Gemma 2B (`1.98B` non-emb, `18` layers, `d=2048`, `8` Q / `1` MQA KV head, `3T` pretrain tokens), TinyLlama 1.1B (`0.97B` non-emb, `22` layers, `d=2048`, `32` Q / `4` GQA KV heads, `105B` intermediate checkpoint), Pythia 1B (`0.81B` non-emb, `16` layers, `d=2048`, `8` Q / `8` MHA KV heads, `300B` Pile tokens).
- **Training & Context Length**: Uptrained on `15B` or `60B` SlimPajama tokens at `L_ctx = 2048` (batch size ~2M tokens, AdamW `lr=2e-4`, 8x H100 GPUs). Early-exit post-training uses `15B` additional SlimPajama tokens.
- **Tasks**: Perplexity on SlimPajama, RedPajama, PG19; 7 few-shot LM-Eval Harness tasks (LAMBADA, HellaSwag, PIQA, WinoGrande, ARC-e, ARC-c, OpenBookQA).
- **Baselines**: Original & SlimPajama-uptrained full-size models; reduced-size from-scratch models (`0.99B`/`0.66B` Gemma, `0.48B` TinyLlama, `0.40B` Pythia, with/without KD); random-init recursive models; prefix-tuning relaxation (Appendix H).
- **Key Numbers (B=2 unless noted)**:
  - Recursive Gemma `0.99B` (Stepwise, 15B): `51.7%` avg few-shot vs `38.2%` reduced-size scratch (`+13.5%p`), beating full-size TinyLlama (`43.3%`) and Pythia (`48.8%`).
  - With 60B tokens + Forward-KL KD (Table I.2): Recursive Gemma `0.99B` reaches `54.9%` (vs `44.9%` reduced-size w/ KD); Relaxed Gemma rank 512 (`1.60B`) reaches `58.4%` vs `58.6%` full-size 60B-uptrained Gemma (`61.7%` original). TinyLlama `0.48B` recursive reaches `44.3%` (`45.9%` relaxed rank 512) vs `43.3%` original 105B checkpoint. Pythia `0.40B` recursive reaches `45.2%` (`47.0%` relaxed rank 512) vs `48.6%` full-size uptrained (`39.5%` reduced-size).
  - Truncated SVD LoRA init outperforms Zero init by up to `+6.5` points at rank 512 (15B tokens, p. 10).
  - Throughput simulation (A100 40GB, FlashDecoding, prefix 512 / decode 2048, oracle early-exit): Recursive Gemma `0.99B` gets `2.66x` speedup over vanilla Gemma (`1.88x` over vanilla+CSB) at `54.0%` acc; B=3 (`0.66B`) gets `2.74x`; Relaxed Gemma rank 512 (`1.60B`) gets `1.59x` (`1.13x` over CSB) at `56.2%` acc (Fig. 8, Table K.2).

## theory
None (no formal theorems or mathematical proofs). The paper describes a simulation-based "theoretical analysis" / "hypothetical generation speedup" (§2.4, §3.8, Appendix K) that estimates serving throughput by combining measured A100 FlashDecoding per-token block latencies with oracle early-exit trajectories over 20K language-modeling samples.

## claims_already_covered
None of claims (1)-(6) are covered. Specifically: (1) equal-budget multi-round vs one-shot top-k is not studied (dense attention only); (2) sparse vs dense long-context denoising is not studied (dense only, 2K context); (3) cheap re-routing / block summaries is not present; (4) adaptive access rounds theory is not present (no formal theory, only early-exit serving throughput simulations); (5) order-agnostic multi-hop KV reads are not studied; (6) GQA head chaining / sparse-attention plug-ins are not studied (only whole-block parameter tying + LoRA on Gemma/TinyLlama/Pythia).

## differentiators
1. **Whole-block weight compression vs. within-layer adaptive KV reads**: Relaxed Recursive Transformers tie weights across full blocks of `L/B` Transformer layers (MHA + FFN) purely to reduce model parameter count and enable early-exit batching; Read-then-Route keeps standard unshared layers (weight sharing not needed) and runs `T` adaptive sparse-attention rounds inside a single layer.
2. **Dense attention with per-depth KV caches vs. sparse attention over a frozen KV cache**: Bae et al. compute standard dense causal attention and distinct K/V states at every virtual depth `l in [1, L]` (even requiring missing KV cache computation for early-exited tokens, p. 45). Read-then-Route computes K and V once per layer, freezes them, and reads `B/T` sparse tokens per round.
3. **No value-conditioned routing**: In Bae et al., attention never selects which remote tokens to read; the only per-token adaptivity is optional early stopping across loops. In Read-then-Route, `q_{t+1} = q + W_t o_t` explicitly conditions round `t+1` token selection on the values read in round `t`.
4. **Context length and objective**: Evaluated at `2048` context length on short-context perplexity and 7 few-shot benchmarks, whereas Read-then-Route targets long-context sparse retrieval, softmax denoising, and multi-hop pointer chasing under a fixed remote KV read budget `B`.

## useful_for_us
- **Pretrained-to-iterated uptraining protocol (relevant to Claim 6)**: Shows that converting a pretrained LLM into a multi-iteration structure requires modest uptraining (`15B`–`60B` tokens) when initialized cleanly and trained with online forward-KL distillation from the original pretrained teacher (outperforming RKL, JSD, and TVD in Table I.1).
- **Distribution-shift control**: Demonstrates why comparing uptrained models against the original pretrained checkpoint can be misleading under corpus shift, and benchmarks against a full-size model uptrained for the same token budget on the same dataset (Table 2, §3.2).
- **Zero-init baseline behavior**: Confirms that zero-initializing per-iteration adapters guarantees starting from the exact unrelaxed function, though for their cross-layer compression goal SVD-init beat zero-init (whereas in Read-then-Route, zero-init of `W_t` cleanly preserves single-round / parallel-head initialization).

## papers_to_follow_up
- Reducing transformer key-value cache size with cross-layer attention (Brandon et al., 2024; arXiv:2405.12981)
- You only cache once: Decoder-decoder architectures for language models (Sun et al., 2024; arXiv:2405.05254)
- LazyLLM: Dynamic token pruning for efficient long context LLM inference (Fu et al., 2024; arXiv:2407.14057)
- Scaling up test-time compute with latent reasoning: A recurrent depth approach (Geiping et al., 2025; arXiv:2502.05171)
- MoEUT: Mixture-of-experts universal transformers (Csordás et al., 2024; arXiv:2405.16039)

## quotes
> "Here, our Recursive Transformers are efficiently initialized from standard pretrained Transformers, but only use a single block of unique layers that is then repeated multiple times in a loop. We further improve performance by introducing Relaxed Recursive Transformers that add flexibility to the layer tying constraint via depth-wise low-rank adaptation (LoRA) modules, yet still preserve the compactness of the overall model." (p. 1)

> "For example, Gemma 2B (Team et al., 2024) with 18 layers can be converted to a recursive variant with 2 blocks by storing weights for only the first 9 layers. The forward pass will loop twice through these 9 layers. We tie all trainable parameters, including the weights of the linear layers in the Transformer blocks and the weights of the RMSNorm (Zhang and Sennrich, 2019)." (p. 3)

> "For example, a recursive model with two loop iterations has a single block of shared layers, and two different LoRA modules are attached to each layer within this block. The first and second LoRA modules per layer are used during the first and second loop iterations, respectively. Functionally, these LoRA modules introduce low-rank deltas to all of the shared, linear weight matrices." (p. 4)

> "LoRA modules initialized with zero values guarantee that the model begins training from the same point as the non-relaxed model." (p. 10)

> "In this work, we rather choose to focus on recursive dense designs (a domain that remains relatively unexplored) that also have very promising, practical performance traits (i.e., allowing for continuous depth-wise batching for faster throughput)." (p. 14)

> "Early-exiting architectures require computing key-value caches in remaining layers for already exited tokens to prevent performance degradation (Bae et al., 2023)." (p. 45)
