# The Key Handoff: Retrieval in Hybrid Language Models  (`key_handoff`, arXiv 2609.32942)

**Overlap:** low — Low overlap in mechanism, though high relevance to our multi-hop and few-global-layer hybrid framing. The paper does not propose any sparse attention, KV-budget splitting, or within-layer adaptive/value-conditioned routing algorithm; it is a mechanistic interpretability study of standard pretrained dense and hybrid LMs solving short 17-fact 2-hop problems across network depth.

Mechanistic findings relevant to our focus:
1. Where the bridge key becomes usable: A linear ridge probe decodes the bridge key ~10 layers before causal peak, with its largest jump landing across an attention layer in all 5 sequential hybrids (e.g., Nemotron-H L29). Causal key availability kappa builds across nominated recurrent layers (carried in final-token recurrent outputs o_l—concentrated at L24 in Granite-H, distributed across L28/L33/L39 in Nemotron-H) and peaks at the exact input of the resolving attention layer (all 23 profiles). Crossing that resolving layer consumes kappa (completely if no attention follows; partially if later attention layers remain, and in Nemotron-3-Nano-30B recurrent L37 rebuilds kappa between readers L33 and L42).
2. Role of attention layers (dense vs hybrid): Answer conversion happens in a late depth band (~52-90%) in all models, using the attention layers available: sequential hybrids use e^H = 1.7-2.0 of their ~2 late attention layers (carrying 88-96% of the rise, leaving <=12.5% to recurrent layers), whereas dense models spread conversion over e^H = 2.9-8.0 layers (though concentrated relative to their total 27-47 attention layers). Inside the resolving layer, ~8 of 32 attention heads read the recipient's context using the key.
3. Post-attention recurrent retrieval & implications for few-global-layer hybrids: Mamba-2 layers after the final attention layer *can* perform key-addressed associative reads from m_l in 4/7 tested hybrids on place-word tasks (x1.3-x2.7 odds shift), but this fails in Nemotron-H-47B, Nano-12B-v2, RecurrentGemma-9B, and on numeric values, and merely nudges odds in ordinary execution. Thus, few-global-layer hybrids overwhelmingly depend on their scarce global attention layers to execute the second hop.

## summary
This paper introduces a counterfactual activation-patching "crossed assay" to trace how dense transformers, parallel hybrids, and sequential hybrids solve two-hop in-context retrieval across 12 pretrained checkpoints (9 model families). By transplanting the final-token residual stream from a donor story into a recipient story where key-based retrieval, row-position retrieval, and the donor's own answer predict three distinct candidates against a neutral reference, the authors show that the intermediate bridge key emerges early (falling across an attention layer in all 5 sequential hybrids), builds to a peak at the input of a late-band resolving attention layer, and is consumed upon crossing it (completely when no attention follows, partially when attention follows). In sequential hybrids (e.g., Nemotron-H, Granite-H, Nemotron-3-Nano), 88-96% of the key-to-answer conversion happens inside the ~2 late attention layers (driven by ~8 of 32 attention heads), while pre-attention recurrent layers carry the key forward in the residual stream and post-attention Mamba-2 layers can optionally execute a secondary key-addressed associative-memory read in some models (4 of 7 hybrids) on word-valued facts.

## mechanism
Uses a counterfactual activation-patching "crossed assay" that decouples a donor prompt's computed bridge key (e.g., Alice), decisive fact row position (e.g., row 14), and final answer (e.g., office) by transplanting only the final-token residual state h_l(x_d) entering layer l into a recipient prompt x_r (h_l(x_r) <- h_l(x_d)) and measuring logit changes relative to a reference candidate B_k ("hall"):
  Delta l(c) = l(c | x_r, h_l(x_d)) - l(c | x_r)
  kappa = Delta l(B_i) - Delta l(B_k)  [key effect: Alice->garden]
  pi = Delta l(B_j) - Delta l(B_k)     [position effect: row 14->kitchen]
  alpha = Delta l(A) - Delta l(B_k)    [donor-answer effect: office]
Per-layer answer-conversion increment is Delta_l = alpha_{l+1} - alpha_l (the layer maximizing Delta_l is the resolving layer). Attention's share and concentration across attention layers T use normalized positive increments p_l = max(Delta_l, 0) / sum_{j in T} max(Delta_j, 0), giving max share C_attn = max_{l in T} p_l and effective attention count e^H = exp(- sum_{l in T} p_l log p_l).

To dissect component roles:
1. Pre-attention recurrent writers: Swap one or more recurrent layers' final-token outputs o_l (where h_{l+1} = h_l + o_l) from a guest donor (key Bob) into a host donor (key Alice) before transplanting into the recipient, measuring guest/host lookup fractions g = kappa_Bob(swap)/kappa_Bob(Bob) and h = kappa_Alice(swap)/kappa_Alice(Alice).
2. Attention-head readers: Path-patch resolving-layer head outputs o_h <- o_h + 1[h in T](o^F_h - o^R_h), plus clamping all heads to unmodified recipient outputs (R_by) or donor outputs (D_attn).
3. Post-attention recurrent memory (Mamba-2): Mamba-2 state update and read at token t are m_t = a_t m_{t-1} + B_t x_t^T and y_t = m_t^T C_t = sum_{s<=t} (prod_{r=s+1}^t a_r) (C_t^T B_s) x_s. Replacing only post-attention memories m_l <- m_l(x_trans) vs m_l(x_ctrl) at the final token (under ordinary execution or with the last attention layer's final-token update skipped) yields transposed-minus-control contrasts sigma_own = Delta l(kitchen) - Delta l(hall) and sigma_test = Delta l(kitchen) - Delta l(garden), with exponentiated geometric-mean odds ratio e^{sigma}.

## kv_handling
No new KV-cache algorithm is proposed; the paper analyzes standard pretrained models' native KV caches and recurrent states. Attention layers retain full dense KV access over preceding tokens (with BOS attention sink where trained). Sequential hybrid recurrent layers maintain fixed-size hidden/memory states m_l: Mamba-2 layers use a decayed sum of outer products m_t = a_t m_{t-1} + B_t x_t^T acting as a key-addressed fast-weight associative memory (read via y_t = m_t^T C_t), while RecurrentGemma-9B's RG-LRU keeps an element-wise vector state with no outer-product key addressing.

## sparse_or_dense
Standard dense attention within every attention layer (and dense/element-wise recurrence in SSM/RG-LRU layers); at the architecture level, sequential hybrids have sparse global attention placement (only 4-12 attention layers out of 38-52), and within the resolving attention layer retrieval is sparse across heads (~8 of 32 heads carry most or all of the effect).

## value_conditioned_routing
no (for within-layer KV routing); partly (across layers/depth) - Every attention layer uses standard dense softmax attention without adaptive within-layer KV selection. However, across network depth, 2-hop retrieval is inherently value-conditioned: early layers retrieve hop 1's value (the bridge key) into the final-token residual stream, and late attention layers (or post-attention Mamba-2 queries C_t) use that retrieved value as the lookup key for hop 2.

## within_layer_iterations
none (standard single-pass per layer; across layers, Nemotron-3-Nano-30B exhibits two-stage conversion across attention layers L33 and L42 with recurrent layer L37 rebuilding key availability in between).

## experiments
Models: 16 checkpoints total in Table 6 (12 in the main depth panel across 9 model families + 4 memory-swap-only models; 4 additional screened models—Zamba2-2.7B, Zamba2-7B, OLMo-2-1124-7B, Bamba-9B-v2—failed the 60% unmodified accuracy gate and were excluded). Depth panel includes: 5 sequential hybrids (Nemotron-H-8B [52L, 4 attn], Nemotron-H-4B [52L, 4 attn], Granite-4.0-H-Micro-Base / "Granite-H" [40L, 4 attn], RecurrentGemma-9B [38L, 12 attn], Nemotron-3-Nano-30B-A3B [52L, 6 attn]), 2 parallel hybrids (Falcon-H1-3B [32L], Falcon-H1-7B [44L]), and 5 dense transformers (Qwen2.5-7B [28L], Qwen2.5-14B [48L], Mistral-7B-v0.3 [32L], Llama-3.1-8B [32L], Gemma-2-9B [42L]). Memory-swap-only models: Granite-4.0-H-Small-Base (40L), Nemotron-Nano-9B-v2-Base (56L), Nemotron-Nano-12B-v2-Base (62L), Nemotron-H-47B-Base (98L).

Tasks & Context Lengths: 17-fact 2-hop prompts with 3 solved 1-hop demonstrations in raw completion mode (200 identities per experiment; short context—exact token length not stated). Variants: arrow task (3-letter keys -> 2-digit numbers), binding task (first names -> apartment numbers), word task (objects -> owners -> places, plus paragraph, story, short-word, numeric twin, 1-token `#4`, number words, filler-context, color-value, 1-hop, and bAbI-style variants).

Key Numbers:
- Bridge-key emergence & peak: Linear ridge probes decode the key well above chance (~10 layers before causal peak; 78% 3-way at Nemotron-H pre-L40), with the largest probe rise landing on an attention layer in all 5 sequential hybrids (p ~ 1/40,000, or 1/3,000 counting Nemotron-H-4B/8B as one). Causal key effect kappa peaks at the resolving layer's input in all 23 profiles (e.g., Nemotron-H pre-L40 kappa=1.13 vs pi=0.36; Granite-H pre-L35 kappa=1.07 vs pi=0.25; Qwen2.5-7B pre-L22 balanced kappa=0.86 vs pi=0.87) and collapses across it (129-169% drop in the 3 4-attention-layer hybrids; 12-57% partial drop where attention follows).
- Attention share & effective layers: Sequential hybrids concentrate 88-96% of the donor-answer rise on attention layers (Nemotron-H-8B: 95% on arrow, 86% on word, 94% on numeric twin; Granite-H: 96%; RecurrentGemma-9B: 96%; Nano-30B: 88%), spreading the rise over e^H = 1.7-2.0 attention layers inside the late conversion band (depth ~0.52-0.90), vs e^H = 2.9-8.0 in dense/parallel models.
- Head-level concentration: Top 8 of 32 heads carry ~100% (1.46/1.48 mapping, 1.18/1.14 key selectivity) in Nemotron-H L40, 93-96% in Nano L33, and 69-75% in Granite-H L35, beating all random 8-head sets (p=1/256 or 1/64). Clamping all heads drops selectivity to ~0 when no attention follows.
- Recurrent writer handoff & two-stage recovery: Swapping nominated recurrent outputs before the resolving layer redirects lookup (e.g., Nemotron-H L28/L33/L39 distributed: guest g=0.31, host h drops to 0.10; Granite-H L24 concentrated: g=0.20, h=0.18). In Nano-30B, recurrent L37 rebuilds the key between L33 and L42 (interrupting L37 removes 64% of the surviving L42 lookup; restoring L37 recovers 57%).
- Post-attention Mamba-2 memory read: In 4 of 7 tested hybrids (Nemotron-H-8B, Nano-30B, Nano-9B-v2, Granite-Small), swapping post-attention Mamba-2 memories raises queried place odds vs test answer by geometric-mean factor e^{sigma_test} = x1.3 to x2.7 on the word task (up to x3.0 in Nemotron-H paragraph; +21.8, +11.1, +4.4, +1.4 pts top-1 flip under skipped last-attention update). Null read in RecurrentGemma-9B (RG-LRU), Nemotron-H-47B, Nano-12B-v2, and on Nemotron-H's numeric tasks. Under ordinary execution, clamping Nemotron-H post-attention Mamba outputs to calibration means costs only 2.5 +/- 1.9 accuracy points (vs 7.6 +/- 2.8 for earlier Mamba layers).

## theory
none

## claims_already_covered
None of our intended claims (1)-(6) are covered by this paper, which is purely a mechanistic interpretability study of standard pretrained dense and hybrid LMs on short 17-fact prompts (no sparse attention, no KV-budget splitting, no value-conditioned KV re-routing, no within-layer iteration, and no theory):
- (1) Equal-budget multi-round vs one-shot top-k / pre-select once: Not covered.
- (2) Sparse multi-round >= dense multi-round at long context (2x2 interaction): Not covered (short 17-fact contexts only; attention inside attention layers is dense).
- (3) Cheap re-routing (candidate pool / block summaries): Not covered.
- (4) Theory on rounds of adaptive access per layer: Not covered (no theory).
- (5) Order-agnostic backward hops from current position: Not covered (studies standard cross-layer 2-hop resolution).
- (6) Plug-in for DSA/NSA/MoBA/QSA / GQA head chaining in Qwen3.5: Not covered algorithmically, though its empirical findings on 4-to-6-attention-layer sequential hybrids directly motivate why few-global-layer hybrids face an attention bottleneck on 2-hop retrieval.

## differentiators
(1) Problem & intervention: Key Handoff is a passive interpretability/activation-patching study of unmodified pretrained dense and hybrid architectures; Read-then-Route is an architectural/inference-time sparse attention mechanism that modifies attention routing inside a layer.
(2) Where multi-hop happens: Key Handoff studies 2-hop resolution across network depth (early attention/recurrent layers compute the bridge key, recurrent layers carry it in h_l, and late global attention layers convert it into an answer via standard dense attention); Read-then-Route performs T adaptive value-conditioned top-(B/T) KV read rounds inside a single sparse-attention layer.
(3) Context regime & sparsity: Key Handoff tests short synthetic 17-fact lists with dense attention inside every attention layer; Read-then-Route targets long-context KV-budgeted sparse attention (denoising softmax dilution and adapting which remote KV tokens are read based on already-read values).

## useful_for_us
1. Motivation for Claim (6) / Qwen3.5 few-global-layer hybrids: Sequential hybrids with only 4-6 global attention layers funnel 88-96% of 2-hop conversion into ~1.7-2.0 late global attention layers (and ~8 retrieval heads), with recurrent memory unreliable as a fallback (fails on numeric tasks and in 47B/12B-v2). If a scarce global attention layer is sparsified with one-shot top-k, there are few or no downstream attention layers to recover missed hops; Read-then-Route inside a global attention layer lets a single layer execute hop 1 and hop 2 without waiting ~10 recurrent layers for the next global attention layer.
2. Evaluation task & counterfactual diagnostic design: The paper's 17-fact 2-hop arrow, binding, word/paragraph, numeric-twin, and filler-context templates (plus the key x position x donor-answer crossed design) are clean synthetic multi-hop probes that separate genuine key-based hop-2 retrieval from positional shortcuts or lucky guessing.
3. Head-concentration insight: Only ~8/32 heads perform the hop-2 retrieval in a resolving layer, supporting Claim (6)'s idea of specializing/chaining heads within GQA groups rather than needing all heads to re-route independently.

## papers_to_follow_up
- Mixing mechanisms: How language models retrieve bound entities in-context (Gur-Arieh, Geva, & Geiger, ICLR 2026)
- Hopping too late: Exploring the limitations of large language models on multi-hop queries (Biran et al., EMNLP 2024)
- Do large language models latently perform multi-hop reasoning? (Yang et al., ACL 2024)
- Some attention is all you need for retrieval (Michalak & Abreu, NeurIPS 2025 MechInterp Workshop)
- Understanding the skill gap in recurrent models: The role of the gather-and-aggregate mechanism (Bick, Xing, & Gu, ICML 2025)
- What attention recalls and recurrence controls in hybrid language models (Afendulev et al., 2026, arXiv:2609.04434)
- Contextual sparsity as a tool for mechanistic understanding of retrieval in hybrid foundation models (Zani, Michalak, & Abreu, 2025)
- Retrieval head mechanistically explains long-context factuality (Wu et al., ICLR 2025)
- LLMs process lists with general filter heads (Sharma et al., ICLR 2026)

## quotes
> An attention layer converts the key in every model we tested, and crossing that layer removes its usable effect, all of it where no attention follows. In sequential hybrids this makes the answer a handoff: recurrent layers carry the key forward, and attention spends it. (page 1)

> A linear ridge probe reads the key out of the same states well before the transplant converts it (Figure 2, green; Appendix C), and in all twelve models its largest rise falls across a layer that contains attention. Only the five sequential hybrids make that informative, since the others have attention in every layer. (page 3)

> Across twelve models and two tasks the rise occupies a similar late band of depth, and inside it the conversion uses the attention available. Every sequential hybrid has two attention layers in the band and spreads the rise over 1.7–2.0 of them; the models with attention in every layer spread it over 2.9–8.0, and even RecurrentGemma, with twelve attention layers, confines the rise to the two in the band (Figure 3; Appendix Tables 14 and 16). (page 5)

> Attention carries 95% of Nemotron-H’s rise while occupying four of the 28 token-mixing layers among its 52, and no sequential hybrid leaves recurrent layers more than an eighth of it (Appendix Table 14). (page 5)

> Eight heads, chosen by activation patching on separate examples (Appendix E), carry most of the transplant’s effect and beat every random set of eight they were tested against; Granite-H spreads the reading over more heads. Clamping all heads removes the key effect wherever no later reader follows (Table 2). (page 6)

> Nemotron-H-47B and Nano-12B-v2 have Mamba-2 memories and show no read even so, while passing the same exact checks as the positive runs. Nano-9B-v2, pruned and distilled from Nano-12B-v2 (NVIDIA, 2025), reads where its parent does not: neither the pretraining corpus nor the architecture family settles which models use it. (page 9)
