# Cross-Loop Query Handoff: How Later Loops Redirect Two-Hop Retrieval in the Ouro Looped Language Models (Mu & Wang, UBC; arXiv 2610.34639v1, 25 Oct 2026)  (`query_handoff`, arXiv 2610.34639)

**Overlap:** low — This is a mechanistic-interpretability study of a dense, weight-shared looped LM. It has no sparse attention, no read budget, no within-layer re-routing and no proposed method, so it does not threaten novelty for Read-then-Route. Its main finding is still useful conceptual and empirical support for our premise. With the attended memory (K/V at earlier positions) held at its early state, an evolved query is enough to redirect retrieval to the second-hop fact. Updating the memory alone (late K/V, original query) is much less effective (26–33% vs 87–98%). That matches 'keep the layer's KV cache frozen; iterate the query'. Crossed swaps suggest the evolved query encodes the bridge ('look up box X'), i.e. the next read is conditioned on what was read before. Caveats: (a) the query evolution comes from whole-stack recurrence, not an in-layer q + W o update; (b) natively, freezing fact values at loop 1 kills the gain, so trained Ouro does rely on memory updates; (c) the paper explicitly does not show where the bridge enters the query.

## summary
This is an interpretability paper. It proposes no new method. It studies how later loops of the pretrained looped LMs Ouro-1.4B (24 layers) and Ouro-2.6B (48 layers) fix two-hop in-context retrieval. Both models apply the whole layer stack T=4 times, with 16 heads per layer, 16 KV heads, head dim 128 and RoPE. The core intervention takes the post-RoPE attention query at the final prompt position q ('Answer:') from loop 3 of an unmodified run and puts it into loop 1 at the same layer and head, for every layer and head. All queries, keys and values at earlier positions keep their loop-1 values. On synthetic scenes (4 people / 4 boxes / 4 colors, 'What color is in Bob's box?'), this rescues 89.8% (1.4B) and 96.9% (2.6B) of targets, meaning questions wrong at loop 1 and right at loop 3. A shuffled donor's loop-3 query gives 23.7% and 20.6%. Moving the late keys/values of the two used fact lines instead rescues only 26.2% and 33.2%. Crossed swaps favor retrieval through the donor's bridge box over copying the donor's answer: 45.0% and 48.0% follow the bridge vs 13.3% and 8.2% the donor's answer. Ouro-2.6B also has a large positional component (34.8%). Freezing the q-query at its loop-1 value in loops 2–4 removes the whole loop gain (ρ = −0.12, −0.14). Freezing the values of the used facts also removes it, so the natural loop gain still depends on memory updates. On natural 2WikiMultiHopQA/MuSiQue, rescue is smaller and only Ouro-2.6B replicates it (+14.2 / +8.2 points over shuffled; last-quarter layers +29.9 / +25.5). Ouro-1.4B shows none (+1.1), and the natural-text crossed swap shows no bridge redirection. The authors state clearly that they do not locate where the bridge is computed and do not show that a single query vector is enough.

## mechanism
There is no new architecture; the paper only intervenes on the pretrained Ouro. Ouro attention in loop t, layer l, head h: Q^(t)_{lh,i} = RoPE_i(W^{lh}_Q x^(t,l)_i), K^(t)_{lh,j} = RoPE_j(W^{lh}_K x^(t,l)_j), V^(t)_{lh,j} = W^{lh}_V x^(t,l)_j. Weights are shared across loops. Loop t's output is loop t+1's input, and each loop has its own exit through a shared final norm and LM head. Every loop recomputes the full sequence, so K/V are recomputed in every loop.

Interventions:
(i) Rescue / query transplant: Q^(r)_{lh,q} <- Q^(s)_{lh,q} for every (l,h), with r=1 and s=3 as the primary setting fixed in advance. The donor queries are cached from an unmodified run. Each layer gets its own cached query, and the residual stream at q otherwise changes under the patch. K/V at q may change in later layers as a result, but K/V at earlier positions stay at loop r because attention is causal. Rescue rate = share of targets (wrong at loop r, right at loop s) that are correct at the loop-r exit. Δrescue = rescue rate minus the rate with a shuffled donor (another target's loop-s query).
(ii) Converse: patch loop-3 K, V, or K+V at F (the two used fact lines), or K,V at every position except q, into loop 1; queries are left unpatched.
(iii) Freezes: hold the q-query (IQ), or K (IK) or V (IV) at F, at its loop-1 value in loops 2–4. Matched-size controls are CQ, CK, CV. Retained gain ρ_I = [A^I_2(3) − A_2(1)] / [A_2(3) − A_2(1)]. SCD = two-hop loss minus the larger one-hop loss.
(iv) Crossed swaps: donor and recipient ask about the same person, who holds a different box in each. Predictions are classified as recipient answer / recipient color for the donor's bridge box / donor answer / recipient color at the line position of the donor's answer.

Composition gain: G_comp = (1/n) Σ_i [δ_{2,i} − max{δ_{1a,i}, δ_{1b,i}}], where δ = a(3) − a(1).

For natural QA, the donor query is re-rotated by Δp = L_recipient − L_donor.

## kv_handling
In the native Ouro model, K/V are recomputed in every loop. They are not frozen. In the rescue intervention, K/V at all prompt positions before q stay at their loop-1 values, while K/V at q itself may change in later layers. So the counterfactual is: loop-1 (early) KV memory plus a late-loop query. That is the configuration that rescues 90% / 97%. However, natively, freezing V at the used fact lines at loop 1 removes the gain (ρ_V = 0.01 for 1.4B, −0.62 for 2.6B). Freezing K,V at all positions but q gives ρ = 0.35 (1.4B) and −0.06 (2.6B). So the model as trained does depend on updated memory, even though late queries are sufficient against frozen loop-1 memory. The paper mentions cross-loop KV sharing/compression methods only in related work.

## sparse_or_dense
Dense. Standard full attention in Ouro, with no sparsity, top-k or indexer.

## value_conditioned_routing
Partly, and only as an interpretation, not a mechanism. The late-loop query at q, which in Ouro is formed after earlier loops read the facts, redirects retrieval through the bridge entity. Crossed swaps put the donor's late query into a recipient, and 45–48% of predictions become the recipient's color for the donor's bridge box. That is consistent with 'what to read next depends on what was read before (the bridge)'. But the paper does not show which values feed the query update, and says: 'One possibility is that those updates help construct later queries, but this remains untested' (p.7). It also says the experiments 'do not locate where the bridge is computed'. There is no explicit q_{t+1} = q + W o_t, and the query is changed by full-stack recurrence.

## within_layer_iterations
None. The iterations are whole-stack loops (Ouro applies all L layers 4 times). Queries are moved between loops at the same layer and head coordinate, not iterated within a layer. Each layer in a loop attends once.

## experiments
Models: Ouro-1.4B (L=24) and Ouro-2.6B (L=48, grown by duplicating the 24-layer model's layers after 3T tokens, so the two sizes are not independent). 16 heads, 16 KV heads, head dim 128, T=4 loops. Exits are read directly, without the learned exit gate.

Synthetic task: 4 people, 4 boxes A–D, 4 colors, written as 8 fact lines (box–color block, then person–box block, shuffled within each block). Two-hop question plus two matched one-hop questions. 4-candidate next-token log-prob scoring, chance 25%. 600 scenes per experiment (400 for the freezes), newly sampled each time. 95% paired bootstrap over 20,000 resamples, with Bonferroni correction where stated.

Native accuracy, two-hop, loops 1/2/3/4 (Table 7):
- 1.4B: 58.25 / 76.25 / 93.75 / 87.50
- 2.6B: 65.25 / 97.00 / 99.50 / 99.25
- One-hop: 95.5–100.
- Gain on the freeze scenes: 35.5 points [30.5, 40.5] (1.4B) and 34.2 [29.5, 39.0] (2.6B).
- G_comp: 28.7 [23.5, 34.0] and 33.0 [28.5, 37.8].

Rescue (Table 2; all layers and heads, at q):
- 1.4B, loop 3 into 1 (n=245): same 89.8%, shuffled 23.7%, Δ 66.1 [60.0, 72.2]
- 1.4B, loop 3 into 2 (n=91): 100% vs 19.8%, Δ 80.2
- 2.6B, loop 3 into 1 (n=223): 96.9% vs 20.6%, Δ 76.2 [70.4, 81.6]
- 2.6B, loop 3 into 2 (n=12): 100% vs 25.0%
- Another example's loop-1 query: 9.8% / 18.4%.
- A shuffled donor's late query matches the donor's answer only 25.4% / 24.8% of the time (chance).
- Median margin before / after: 1.4B −0.47 → +0.30; 2.6B −0.62 → +2.03.
- Replication, 2.6B on 300 new scenes: 98.9% of 91 targets vs 26.4% (Δ 72.5). Other 1.4B runs: 81.7%, 86.7%, 81.8%.
- Greedy generation, 2.6B: 89.6% of 202 targets vs 20.3% (+69.3 [61.9, 76.7]). Ouro-1.4B's loop 1 generates no color with or without the patch.

Dense controls:
- LayerSkip-Llama3-8B, query from 16 layers deeper: 1.7 points [−2.5, 5.9]
- Qwen3-1.7B-Base, patched at one layer: at most 8.9 [3.9, 15.1]
- The authors say these do not isolate looping as the cause.

Converse (Table 4; n=263 / 223), 1.4B vs 2.6B:
- Q at q: 86.7% vs 98.2%
- Shuffled Q: 27.0% vs 27.4%
- K / V / K,V at F: 24.3 / 22.4 / 26.2% vs 4.9 / 22.4 / 33.2%
- Shuffled K,V at F: 20.9% vs 9.4%
- K,V at all positions but q: 13.7% vs 11.2%
- Primary contrast, Q minus K,V at F: 60.5 [52.9, 68.1] vs 65.0 [57.8, 72.2] points
- Net of shuffled donor, K,V at F: +5.3 vs +23.8 (Q: 59.7 vs 70.9)

Crossed swaps (Table 3), shares of Rec. / Bridge / Ans. / Line:
- 1.4B, no patch: 56.3 / 10.5 / 15.3 / 17.8
- 1.4B, swap at loop 1: 15.5 / 45.0 [41.0, 49.0] / 13.3 / 26.2
- 1.4B, swap at loop 3: 14.7 / 49.2 / 9.0 / 27.2
- 2.6B, no patch: 68.0 / 10.3 / 11.5 / 10.2
- 2.6B, swap at loop 1: 9.0 / 48.0 [44.0, 52.0] / 8.2 / 34.8
- 2.6B, swap at loop 3: 10.8 / 45.8 / 7.2 / 36.2

Freezes (Table 5), 1.4B vs 2.6B:
- IQ: ρ −0.12 vs −0.14; SCD 27.5 vs 36.0; one-hop loss 12.2 vs 3.0
- IK: ρ 0.72 vs 0.54
- IV: ρ 0.01 vs −0.62; 2.6B one-hop loss 39.8
- K,V at F: ρ −0.02 vs 0.41
- Controls: ρ 0.96–1.04

Matched bridge-given question G:
- Q freeze, M: 17.0 [11.5, 22.8] (1.4B) and 30.3 [25.0, 35.5] (2.6B)
- Freezing V of the box→color line: M = −1.2 and 4.8, ρ = 0.69 and 0.64
- Freezing V of the person→box line: ρ = 0.26 and −0.85

Natural QA (Table 6; 4-candidate length-normalized log-likelihood, chat format, gold passages only):
- 1.4B, initial, all layers (n=176): 7.4 vs 6.3, Δ 1.1 [−1.1, 3.4]
- 2.6B, initial (1,105 items, n=134): 33.6 vs 19.4, Δ 14.2 [7.5, 20.9]
- 2.6B, replication (646 2Wiki items, n=110): 31.8 vs 23.6, Δ 8.2 [1.8, 15.5]
- 2.6B, last-quarter layers only: 62.7 vs 32.8 (Δ 29.9); replication 63.6 vs 38.2 (Δ 25.5)
- Natural crossed swap on 711 pairs: donor bridge followed 27.7% vs 26.2% for an unrelated item's query (+1.5 [−0.1, 3.2]; not supported).
- Ouro-1.4B loop gain on natural QA: 78.3% → 93.3%.

Template robustness:
- V1–V3: 2.6B rescue 44.0–76.5%; 1.4B fails the gate on V2 and V3.
- 4 formats: 2.6B 60–79%, 1.4B 52–71%, shuffled 16–45%.
- 8 entities: Δ 30.5 / 35.5.
- 16 entities: 2.6B Δ 26.3; 1.4B fails the gate.
- Rescue falls from 31–48% at 8 entities to 20–25% at 16.

Which layers/heads: the primary setting uses all layers and all heads at the single final position q. The only layer-range variant reported is the last quarter of layers (all heads), for natural QA (follow-up, then replicated). No per-head analysis is reported.

Context lengths: short prompts only (a few hundred tokens or less). Exact token lengths are not stated. No long-context experiments.

## theory
none

## claims_already_covered
(1) Not covered: no budgets, no sparse top-k, no one-shot vs multi-round comparison.
(2) Not covered: dense only, short context.
(3) Not covered.
(4) Not covered: no theory.
(5) Only loosely related: each query transplant reads backward from the current final position q over a fixed (loop-1) memory, consistent with 'every hop is initiated from the current position'. The paper does not frame or test order-agnosticism. Line order was not varied independently of box identity, and Ouro-2.6B shows a positional/line-order component (34.8–36.2%).
(6) Not covered. Note: Ouro has 16 KV heads per layer (no GQA sharing), and there is no head chaining.

The nearest overlap is empirical motivation for claim (1)'s premise: query update against frozen KV redirects retrieval to the second hop, and late K/V transplant does much worse.

## differentiators
- We propose a trainable sparse-attention mechanism with explicit within-layer rounds: q_{t+1} = q + W_t o_t, top-(B/T) selection per round, a fixed remote-KV budget, and long context. This paper analyses an existing dense looped model by patching activations.
- In their setup, query evolution needs entire extra passes through the whole stack (which also recompute K/V). Our query update is local and cheap inside one layer.
- We target efficiency (budget-matched reads, indexer cost) and long-context dilution. They work with short synthetic prompts and 4-way forced choice.
- They show sufficiency of transplanted late queries, not a learned in-layer update. They explicitly leave open whether a single query vector suffices ('it does not show that a single query vector suffices', p.10), whereas our method relies on a single per-layer query update.

## useful_for_us
- A diagnostic protocol to reuse on our models. Q-vs-KV transplant/freeze between round 1 and round 2, with a shuffled-donor control and Δrescue on a target set (wrong after round 1, right after round 2). Crossed donor/recipient swaps classifying predictions as recipient answer / bridge-consistent / donor answer / line position. This would let us show that our round-2 query encodes the bridge (value-conditioned routing) rather than copying an answer.
- The synthetic task. 4/8/16 people–boxes–colors scenes, box–color block before person–box block (the second hop's fact appears earlier than the first-hop fact, a backward read). Single-token candidates, matched one-hop questions, and G_comp to show gains are composition-specific. We can scale it to long context with distractors.
- The bridge-given matched question G ('What color is in box D which Bob has?') as a control that isolates composition.
- Useful framing numbers. In Ouro, loop 1 fails 42% / 35% of two-hop questions while one-hop is about 97–100%: composition, not lookup, is the bottleneck. Late Q against loop-1 KV gives 87–98% rescue vs 26–33% for late K/V.
- Baselines to cite: LayerSkip-Llama3-8B and Qwen3-1.7B-Base dense controls (deeper-layer query patching barely rescues). Natural-QA eval with 2WikiMultiHopQA / MuSiQue gold passages and 4-candidate length-normalized log-likelihood.
- Caveat to take seriously: in Ouro, natural gains also depend on value updates. When our KV is frozen, we should test whether our method needs value refresh.

## papers_to_follow_up
- Ouro: Scaling latent reasoning via looped language models (Zhu et al., 2025; arXiv 2510.25741)
- How do LLMs perform two-hop reasoning in context? (Guo et al., 2025; arXiv 2502.13913) - sequential query mechanism
- The key handoff: Retrieval in hybrid language models (Kale, Baser, Vishwanath, 2026; arXiv 2609.32942)
- Shallow queries, mature values: Depth-asynchronous self-speculation for looped transformers (Li et al., 2026; arXiv 2609.34538)
- Attention routing stabilizes early: Working-set inference for recurrent language models (Wan & Chen, 2026; arXiv 2609.27373)
- Looped latent attention: Cross-loop KV compression for looped transformers (O'Neill & Reid, 2026; arXiv 2607.15456)
- The surprising effectiveness of shared memory in looped transformers (Monea et al., 2026; arXiv 2610.02383)
- Memory-efficient looped transformer: Decoupling compute from memory in looped LMs (Conchello Vendrell et al., 2026; arXiv 2605.07721)
- FlashLoop: Fast and memory-efficient looped transformers via lazy updates (Yang & Liu, 2026; arXiv 2609.29812)
- Back attention: Understanding and enhancing multi-hop reasoning in LLMs (Yu et al., EMNLP 2025)
- Hopping too late: Exploring the limitations of LLMs on multi-hop queries (Biran et al., EMNLP 2024)
- Shared weights, selected computations: How looped transformers route what each loop does (Wu, Hu, Zhang, 2026; arXiv 2609.39892)
- Bridge routing heads: Where multilingual multi-hop reasoning lives in LLMs (Kim et al., 2026; arXiv 2610.09733)
- The geometry of contextual relations: Language models address facts by order of mention (Zhou, 2026; arXiv 2610.00910)
- Reasoning with latent thoughts: On the power of looped transformers (Saunshi et al., ICLR 2025)
- What does another loop buy? (Anonymous, 2026a; OpenReview mQUR2BQm7r)

## quotes
> p.1: "injecting the layer-indexed collection of loop-3 queries throughout loop 1 rescues 90% and 97% of questions answered incorrectly at loop 1 and correctly at loop 3, versus 24% and 21% for shuffled donors."

> p.5: "Replacing only the final-position query of loop 1 with the same example's loop-3 query, while queries, keys and values at all earlier prompt positions keep their loop-1 values, rescues 89.8% (Ouro-1.4B) and 96.9% (Ouro-2.6B) of the targets"

> p.6: "Late keys and values of F rescue 26.2% and 33.2%, against 86.7% and 98.2% for the late query; this pre-specified primary contrast is 60.5 and 65.0 points."

> p.6: "The bridge-consistent outcome is the largest category, supporting bridge-conditioned retrieval over direct answer copying. It accounts for fewer than half of the loop-1 predictions in both models, however"

> p.7: "One possibility is that those updates help construct later queries, but this remains untested."

> p.10: "Query transplantation supplies late-loop information separately at every layer and head; it does not show that a single query vector suffices, or that the recipient independently recomputes the bridge."
