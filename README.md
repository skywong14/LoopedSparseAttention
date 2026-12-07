# LoopedSparseAttention (`LoopAttention`)

**Value-Conditioned Iterative Sparse Attention: Theory, From-Scratch Multi-Hop Proof-of-Concept, and Full Causal Dissection on a Pretrained Hybrid LLM (`Qwen3.5-4B`)**

> **Research Status (2026-12-08 — Option A + `Exp-E` Complete — Pivoting to Precision Denoising & Hybrid Physics)**
> - **Proven from scratch (P1, 282 runs)**: Under depth starvation ($G=1$ global layer, $k=2$ hops), intra-layer value-conditioned re-routing achieves **`99.95%`** on anti-shortcut `Shuffled-D4` vs **`≤ 2.56%`** for single-round, locked-index, and parallel baselines (`hops ≤ G·T` law).
> - **Falsified on pretrained `Qwen/Qwen3.5-4B` × 16K–64K (P2 + Opus Causal Audit + Option A `41,600` predictions)**: Intra-layer `M2-d` looping (`o_1` content causally inert under `ZO1`/`SHUF`), CLSA-style cross-layer index locking (`Exp-D`: **`−13.1 to −14.5 pp`, `p=0.0000`**), and recall-only 64K routing (`Exp-A`: fine-tuned `MuSiQue-64K T1_256 > 64K DENSE`, `ORACLE_64 −2.6 to −5.2 pp`) are **formally closed**.
> - **Breakthrough Discovery (`Exp-C + Exp-E`, two-stage verified on `MuSiQue-800, C=327`)**: Long-context error is **NOT** a compositional ceiling (`Exp-C` gold-only jumps **`+13.56 to +13.79 pp`** to **`74.77%`**, `+27.79 pp` on `base`, `p=0.0000`). Keeping the **16K prefill KV & 24-layer GDN cache untouched** while masking only query-time FA attention to gold paragraphs (`QUERYMASK_GOLD_PARA`) yields a sharp **2:1 decomposition across all 3 models**: **`63.9%–67.5%` Query-Time FA Softmax Distractor Exclusion (`+8.90 / +9.35 / +18.09 pp`)** + **`32.5%–36.1%` Prefill/GDN State Pollution (`+4.55 / +5.04 / +8.72 pp`, rising to `47.8%` at `k=4`)**. Zero-training self-attention denoising (`REPREFILL_TOP6/8`) already beats `16K T1_64` on all 3 models (`+2.82 / +3.20 / +9.24 pp`, `p ≤ 0.036`).
> - **Next Phase (Gate-First Ideation Audit, [`agent_notes/ideation/divergent_novelty_candidates_20261208.md`](agent_notes/ideation/divergent_novelty_candidates_20261208.md))**: Pivoting to **Precision Denoising & Hybrid Physics** via 3 surviving high-novelty minimalist candidates (`≤ 9 GPU-h` falsification gates): **`P0: Sink-PMI + Sink-Tail`** (zero-training FA hub debiasing + partition-preserving tail sink), **`P1: CPSS + QPR/WY-Purify`** (control-preserving non-contiguous GDN state purification, gated by `ORACLE_GDN_STATE`), and **`P2: ConjAttn`** (zero-extra-KV Soft-Min `AND-Gate` attention targeting the `59.2 pp` `Code vs VT-v2` conjunctive cliff).

---

## 1. Scientific Arc & Core Lessons

1. **Theory & From-Scratch Validation (`P1`, 282 runs)**: Standard single-round top-$B$ sparse attention commits to a single query-selected KV subset $S_1(q_1)$ per layer. Under tight KV budgets and depth starvation ($G < k$), a single layer cannot locate hop-2+ facts whose bridge entities only appear inside the values of hop-1. Formalizing multi-round disjoint retrieval (`v1.2-prog`, [`agent_notes/05_theory_blueprint.md`](agent_notes/05_theory_blueprint.md)) shows strict expressivity separation (`hops ≤ G·T`), verified across 282 synthetic runs where `M4` reaches **`99.95%`** vs **`≤ 2.56%`** for single-round/locked/parallel baselines and **`0.10%`** for `MuRA` on forward chains.
2. **Pretrained Hybrid Transfer (`P2` on `Qwen/Qwen3.5-4B`)**: `Qwen3.5-4B` is a **75% Gated DeltaNet (24 recurrent layers) + 25% Full Attention (8 global layers: `L3, L7, L11, L15, L19, L23, L27, L31`)** hybrid.
   - **`Gate P2-0` (CE-only, `16K, B=512`)**: Zero inference-time loop gain (`Δ(T2−T1) = −0.11 pp` on `k=5..8`) due to discrete Top-$k$ routing gradient vacuum and unsaturated budget (`92%` single-round coverage).
   - **Tight Budget (`B*=64`) + RecSA-Style Detached Routing Supervision (`M2` Wave 1 → 4-Angle Audit → Clean `v2`)**: Adding detached bridge routing supervision (`L_route + L_score-KL + L_shift`), `--base-kd-weight 0.5`, `80` clean `BoolQ` `yes/no` rows, and fixing `2 P0 + 14 P1` bugs cured catastrophic `IFEval` forgetting (`63.6% → 70–71%`), restored `100% yes/no` formatting, and lifted `1R-fullFT` `MuSiQue-800` F1 by **`+4.54 pp` (`55.66% → 60.20%`)**. Yet both `bridge_input="acc"` (`59.12%`) and the zero-parameter `bridge_input="remote_only"` ablation (`56.20%`, `−2.92 pp`, `p=0.0013`) underperformed their own single-round `T=1` (`60.98% / 61.17%`).
3. **Full Causal Dissection (`Claude Opus 5.5 xhigh`, [`agent_notes/reviews/claude_opus55_xhigh_v2_strategy_review.md`](agent_notes/reviews/claude_opus55_xhigh_v2_strategy_review.md))**:
   - **Five mandatory scientific corrections**:
     1. The `n=72` probe slice (`+2.40 pp` Decoupled readout) was outcome-selected (`select_72_slice`); on full `MuSiQue-800`, `DEC_32_32 − T1_64 = −0.51 pp [−1.81, +0.76]`.
     2. Wave-1 `M2-d`'s `k=4` gain was **not** $o_1$-causal: zeroing $o_1$ (`ZO1`) reproduced it (`52.48%` vs `52.62%`, `p=0.83`), and shuffled-donor `SHUF` scored highest overall (`57.03%`).
     3. `M2-c`'s `VT-v2 ID +4.50 pp (p=0.007)` gain retained `+3.50 pp (p=0.025)` under `SHUF`, had `0.00 pp` `ORACLE` gain, and disappeared OOD (`−0.50 pp`) — distributional readout capacity, not iterative retrieval.
     4. `T1_0 = 10.10%` (`−51.1 pp`; `Code-200 = 0.0%`) refutes "GDN alone carries hop-2": the **8 full-attention layers themselves form an 8-round serial cross-layer retriever** (sum of 8 LOO drops `68.1 pp > 51.1 pp` all-off; early half alone `10.17% ≈ T1_0`).
     5. The `L_route` target (`gold_microblocks`) is misaligned with F1 under `ORACLE` (`ORACLE_64 −3.60 pp`, `ORACLE_112 −2.22 pp`; 32/44 broken items output unrelated distractor entities).

---

## 2. Algorithm Summary (`LoopAttention v1.2-prog / P2 v4.0`)

Implemented in [`src/models/loop_attention.py`](src/models/loop_attention.py) (operator) and [`src/models/prefix_fork.py`](src/models/prefix_fork.py) (64-aligned functional prefix-state forking across 24 GDN + 8 FA layers, bitwise-exact in BF16 `fla 0.5.0`):

- **Single KV & $W_O$ projection invariant**: Regardless of $T$, $W_Q, W_K, W_V, W_O$ run once; $K, V$ are frozen across rounds.
- **Disjoint $T$-round sparse attention ($r=4$ microblocks, $F(i) = 4\text{ sinks} \cup 64\text{ local}$)**:
  - **Round 1**: Select $S_1 = \text{TopK}_{B_1/r}(q_1, \mathcal{C}(i))$ using exact causal `prob_max` scores; compute $(o_1, \ell_1) = \text{AttnLSE}(q_1, F(i) \sqcup \text{Expand}(S_1))$.
  - **Bridge ($+11.01\text{M}$ params across 8 layers, $0.26\%$ of 4.2B)**:
    $$c^{(t-1)} = A\,[\,\text{nrm}_H(o_{\text{bridge}}^{(t-1)})\;;\;\text{nrm}(u_0)\,], \qquad \tilde{q}_{t,h} = \lambda_h \tilde{q}_{1,h} + \text{rms}(\tilde{q}_{1,h})\,(B_q c^{(t-1)})_h$$
    with zero-initialized $B_q$ (exact partition identity at init: `399/400` predictions match single-round `Top-(B_1+B_2)` on 32L `Qwen3.5-4B`), `Partial MRoPE` (64 dims), and frozen `merge_bias = 0.0` in `M2`. Supports `bridge_input ∈ {"acc", "remote_only"}`.
  - **Round $t \ge 2$**: Select disjoint $S_t \subseteq \mathcal{C}(i) \setminus \bigcup_{\tau < t} S_\tau$, compute $(a_t, \ell_t) = \text{AttnLSE}(q_t, \text{Expand}(S_t))$, and merge via exact log-sum-exp weighting $\omega = \sigma(\ell_{\text{acc}} - \ell_t)$.
- **Zero-backbone-leak routing supervision** ([`scripts/train_p20_pilot.py`](scripts/train_p20_pilot.py)): Detached `c_route` optimizes $\mathcal{L}_{\text{route}}(X)$ (with gold-paragraph non-answer negative masking) + $\mathcal{L}_{\text{score-KL}}(R)$ + $\mathcal{L}_{\text{shift}}$ strictly inside `{bridge_A, bridge_Bq, lambda_q}`, paired with `--per-group-grad-clip` and `--base-kd-weight 0.5`.

---

## 3. Compact Verified Results

### A. From-Scratch Synthetic Multi-Hop (`P1`, `d=128`, `Shuffled-D4`, `B=16`)
| Setting | `M4` (`LoopAttention T=2`) | Best Single-Round / Locked / Parallel (`M1–M3`) | `MuRA` (Fair) |
|---|---:|---:|---:|
| Task A (`G=1, k=2`, R10 48-run gate) | **`99.95% ± 0.05%`** | `≤ 2.56%` (`+97.39 pp`) | `13.00%` (`Forward-D1: 0.10%`) |
| Task B (`G=2, k=3`, R10 48-run gate) | **`100.00% ± 0.00%`** | `≤ 1.30%` (`+98.70 pp`) | — |

### B. Clean `v2` Controlled 1-Variable A/B (`Qwen3.5-4B`, `data/m2_natural_16k_v2/`, `B*=64`, `seed42`)
| Arm | `MuSiQue-800` EM / F1 (`C=327`) | Own `T=1` (`loop_off`) | `2Wiki-200` F1 (`yn fmt`) | `Hotpot-200` F1 | `Code-200` | `GSM8K` (`Dn/Sp`) | `IFEval-541` Strict (`Dn / Sp`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `base_v2` | `23.75 / 32.74` | — | `52.10` (`100%`) | `57.48` | `0.0` | `83 / 82` | `76.53 / 77.82` |
| **`M2-a_v2`** (`1R-fullFT`, `base_kd=0.5`) | **`50.12 / 60.20`** | — | `63.12` (`100%`) | `60.49` | **`97.5`** | `88 / 84` | `70.06 / 69.87` |
| `M2-d_acc` (`bridge=acc`, `52/54` tokens identical) | `48.62 / 59.12` | `50.88 / 60.98` | **`64.82`** (`100%`) | `56.05` | `95.0` | **`88 / 85`** | `69.69 / 68.58` |
| `M2-d_rem` (`bridge=remote_only`) | `45.38 / 56.20` | **`50.88 / 61.17`** | `63.08` (`100%`) | `57.51` | `96.0` | `86 / 83` | **`71.16 / 70.06`** |

- Paired `C=327` bootstrap (`4,000` draws): `M2-d_rem − M2-d_acc = −2.92 pp [−4.69, −1.19] (p=0.0013)`.
- BF16 Stage-2 forensic: `stage2_backbone_lr=3e-7` produced `fp32_max_delta = 1.53e-5 (< 0.07 BF16 ULP)` → `94.8%` of backbone weights remained BF16 bit-identical to `M2-a_v2`.

### C. Full Paired Causal Dissection & Headroom Audit (`M2-d_acc_v2`, `M2-c`, Wave-1 `M2-d`)
| Benchmark / Control | `T1_0` | `T1_64` | Key Causal / Upper-Bound Comparison | Verdict |
|---|---:|---:|---|---|
| **`MuSiQue-800`** (`C=327`) | `10.10%` | **`61.17%`** | `T1_16=56.73%`, `T1_128=60.94%`, `DENSE=59.03%`, **`ORACLE_64=57.58% (−3.60pp)`**, `ORACLE_112=58.95% (−2.22pp)` | Saturated at `B=32–64`; `ORACLE < T1` |
| **`MuSiQue-800` $o_1$ Causality** | — | `61.17%` | `DEC_32_32=60.66%` vs `ZO1=60.49% (+0.17pp)` / `SHUF=60.91% (−0.29pp; k4 −3.41pp p=0.01)`; `DEC−NAT=+1.84pp (p=0.038)` | $o_1$ content causally inert |
| **`Code-200`** | `0.00%` | `97.00%` | `DENSE=97.50%`, `ORACLE_64=95.00%`, `DEC−SHUF=0.00`, `NAT−ZO1=0.00` | Retrieval required; saturated |
| **Wave-1 `M2-d` (`MuSiQue-800`)** | — | `55.68%` | `NAT=55.90% (k4: 52.62)` vs **`ZO1=56.51% (k4: 52.48, p=0.83)`**; `SHUF=57.03%` highest | `k=4` gain not $o_1$-causal |
| **`12-hop VT-v2` (`M2-c`, ID / OOD)** | `2.0 / 1.3%` | `26.8 / 25.5%` | ID `NAT 31.25% (+4.50)` vs **`SHUF 30.25% (+3.50, p=0.025)`**, `ORACLE_64 +0.00`; OOD `NAT 25.00% (−0.50)` | ID readout capacity; compositional ceiling |
| **8L Leave-One-Out + 7 DS Pre-Gates** | `10.10%` | `61.17%` | Sum of 8 LOO drops **`68.1 pp > 51.1 pp`**; early-half only `10.17%`; all 7 DS `ORACLE − T1 ≤ +1.37 pp` | 8 FA layers = serial retriever; DS pre-gate failed |

### D. Option A Headroom Census (`Exp-D / C / A`) & `Exp-E` Precision Denoising (`41,600` Predictions, Two-Stage Verified)
| Probe (`Qwen3.5-4B`) | `M2-a_v2` | `M2-d_acc_v2` | `base` | Key Scientific Conclusion |
|---|---:|---:|---:|---|
| **`Exp-D` (`MuSiQue-16K`)**: `INDEP_64` vs `LOCKED_L11_64` | `60.21 → 45.69` (**`−14.52 pp`**) | `61.17 → 48.06` (**`−13.11 pp`**) | — | Cross-layer re-routing is essential (`p=0.0000`); iso-budget `48+16` restores `100%` |
| **`Exp-C` (`Gold-Only`)**: `GOLD_DENSE` vs `16K T1_64` | `73.76` (**`+13.56 pp`**) | `74.77` (**`+13.79 pp`**) | `60.53` (**`+27.79 pp`**) | **PASS (`≥ +10 pp`)** — 16K error is distractor pollution, NOT composition ceiling |
| **`Exp-A` (`MuSiQue-64K`)**: `T1_64` → `T1_256` / `ORACLE_PARA` / `DENSE` | `56.9 → 60.8 / 61.7 / 58.5` | `59.0 → 62.4 / 62.1 / 58.6` | `22.8 → 26.6 / 36.0 / 35.0` | Fine-tuned **FAIL** (`< +8 pp`, `T1_256 > DENSE`); `base` **PASS** (`+13.15 pp`) |
| **`Exp-A` (`2Wiki-64K` / `Hotpot-64K`)**: `T1_64` → best (`DENSE` / `O_256`) | `51.8→61.4 (+9.6)` / `54.5→61.5 (+7.0)` | `52.8→61.4 (+8.6)` / `54.2→61.3 (+7.1)` | — | `2Wiki-64K` **PASS** via `DENSE`; `Hotpot-64K` `ORACLE_256 > DENSE` (`+3–4 pp`) |
| **`Exp-E` (`QUERYMASK_GOLD_PARA`, untouched 16K cache)** | `69.21` (**`+9.35 pp`, `67.2%` FA**) | `69.74` (**`+8.90 pp`, `63.9%` FA**) | `51.81` (**`+18.09 pp`, `67.5%` FA**) | **2:1 decomposition**: `64–68%` FA distractor exclusion + `33–36%` Prefill/GDN |
| **`Exp-E` (Zero-Training Self-Denoise `REPREFILL_TOP6/8`)** | `62.68` (**`+2.82 pp`**, `p=.035`) | **`64.04`** (**`+3.20 pp`**, `p=.015`) | `42.96` (**`+9.24 pp`**, `p=.000`) | Zero external retriever; `base` `ITER2_TOP8→4` beats `TOP4` `+3.02 pp (p=.0095)` |

---

## 4. Repository Structure

```text
LoopedSparseAttention/
├── README.md                         # Project overview, scientific arc, tables & repro commands
├── CLAUDE.md                         # Project operational rules & environment contracts
├── src/
│   ├── models/
│   │   ├── loop_attention.py         # Core LoopAttention (v1.2-prog / P2 v4.0) + BlockIndexer
│   │   ├── prefix_fork.py            # 64-aligned functional prefix-state forking (GDN + FA)
│   │   └── qwen35_patch.py           # Reversible surgical patching for Qwen3.5-4B
│   ├── p1_synth/                     # From-scratch synthetic multi-hop benchmark & trainer (282 runs)
│   ├── p0_probes/                    # Frozen-backbone Qwen3.5-4B diagnostic probes
│   └── utils/                        # Deterministic repro_meta (conda_env, code_sha256)
├── scripts/
│   ├── train_p20_pilot.py            # FSDP2 2-stage trainer (L_route, L_score-KL, L_shift, base KD)
│   ├── eval_p20_pilot.py             # Sharded eval (MuSiQue, 2Wiki, Hotpot, Code, VT, dual guardrails)
│   ├── launch_p20_suite.py           # Suite orchestrator & Gate v4.0 cluster-bootstrap evaluator
│   ├── probe_loop_query_mechanics.py # Mechanistic probes 1–6 (Hop-0 blinding, SVD, T=3, Decoupled)
│   ├── run_m1_budget_sweep.py        # Tight-budget sweep & A5/A6 graft verification
│   ├── causal_audit/                 # Portable Opus 5.5 causal & headroom probing suite (T1_0/ORACLE/ZO1/SHUF/LOO)
│   ├── option_a_headroom/            # Portable Option A (Exp-D/C/A 64K) & Exp-E self-denoising probes
│   └── data/                         # Cleanroom 16K/64K dataset builders (A1 v2, Natural v2, Option A)
├── tests/                            # Full CPU/GPU unit & gate regression tests (99 passed on CPU)
├── results/                          # Curated sanitized JSON summaries (~2 MB total; see results/README.md)
├── agent_notes/                      # Living research knowledge base (specs, logs, reviews, ideation)
└── related_work/                     # 51+ structured literature notes (PDFs excluded via .gitignore)
```

---

## 5. Reproducing Tests, Training & Causal Audits

### Environment
- **Conda environment**: `loopattn` (`Python 3.11`, `PyTorch 2.7.1+cu128`, `transformers 5.9.0`, `fla 0.5.0`, `flash-attn 2.8.3`, `lm_eval 0.4.13`).
- **Offline model cache**: Always pass `HF_HUB_OFFLINE=1` and `local_files_only=True` (`Qwen/Qwen3.5-4B`, commit `851bf6e806ef`).

### 1) Fast CPU Verification Suite (Zero GPU)
```bash
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 \
conda run -n loopattn pytest -v tests/test_code_gate_05_operator.py tests/test_gate_v4.py
```

### 2) Clean `v2` Dataset Build & Verification (CPU)
```bash
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 \
conda run -n loopattn python scripts/data/build_m2_natural_dataset.py \
  --out-dir data/m2_natural_16k_v2 --v2 --seed 202620 --num-workers 16
```

### 3) 5-GPU FSDP2 Training & Sharded Evaluation (`M2-a` / `M2-d`)
```bash
# Example: 2-stage M2-d (acc) initialized from M2-a_v2/ckpt_step_240
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=3,4,5,6,7 HF_HUB_OFFLINE=1 \
conda run -n loopattn torchrun --standalone --nproc_per_node=5 scripts/train_p20_pilot.py \
  --arm M2-d --mode train --seed 42 --model-id Qwen/Qwen3.5-4B \
  --data-path data/m2_natural_16k_v2/train.jsonl \
  --output-dir runs/m2_natural_v2_suite/M2-d_acc_B64_seed42 \
  --max-steps 180 --grad-accum 2 --save-steps 120,180 --m2-budget 64 \
  --per-group-grad-clip --disable-t3-mix \
  --init-backbone-from runs/m2_natural_v2_suite/M2-a_B64_seed42/ckpt_step_240 \
  --freeze-backbone-steps 120 --stage1-steps 120 \
  --route-loss-weight 0.3 --route-kl-weight 0.2 \
  --route-kl-teacher teacher_ckpt --route-kl-teacher-ckpt runs/m2_natural_v2_suite/M2-a_B64_seed42/ckpt_step_240 \
  --route-shift-weight 0.1 --bridge-lr 5e-4 --stage2-bridge-lr 5e-5 \
  --stage2-scalars-lr 5e-4 --stage2-backbone-lr 3e-7 \
  --stage2-route-loss-mult 0.0 --stage2-keep-self-kl --base-kd-weight 0.5 --bridge-input acc
```

### 4) Paired Causal & Headroom Audit (`scripts/causal_audit/`)
```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=3 HF_HUB_OFFLINE=1 \
conda run -n loopattn python scripts/causal_audit/probe_causal_suite.py \
  --checkpoint runs/m2_natural_v2_suite/M2-d_acc_B64_seed42/ckpt_step_180 \
  --data data/m2_natural_16k_v2/eval/musique_16k_800.jsonl \
  --task musique --out-dir runs/my_causal_check \
  --modes T1_0,T1_16,T1_64,ORACLE_64,DENSE,DEC_32_32,DEC_32_32_ZO1,DEC_32_32_SHUF \
  --shard 0 --num-shards 1 --batch-size 8
```

---

## 6. Key Documentation Index

- **Divergent Ideation & Next-Phase Audit (`P0: Sink-PMI+Tail`, `P1: CPSS+QPR`, `P2: ConjAttn`)**: [`agent_notes/ideation/divergent_novelty_candidates_20261208.md`](agent_notes/ideation/divergent_novelty_candidates_20261208.md)
- **Strategic Causal Audit & Pivot Verdict**: [`agent_notes/reviews/claude_opus55_xhigh_v2_strategy_review.md`](agent_notes/reviews/claude_opus55_xhigh_v2_strategy_review.md)
- **Full Experiment Ledger (`P0`, `P1`, `P2-0`, `M1`, `Wave 1`, `Clean v2`, `Opus Audit`, `Option A + Exp-E`)**: [`agent_notes/07_experiment_log.md`](agent_notes/07_experiment_log.md)
- **Decision Log (incl. 5 Mandatory Corrections & Top-3 Pivot)**: [`agent_notes/00_decision_log.md`](agent_notes/00_decision_log.md)
- **Method & Systems Specs**: [`agent_notes/01_method_spec.md`](agent_notes/01_method_spec.md), [`agent_notes/06_systems_and_kernels_spec.md`](agent_notes/06_systems_and_kernels_spec.md), [`agent_notes/05_theory_blueprint.md`](agent_notes/05_theory_blueprint.md)
- **Headroom-First Validation Protocol**: [`agent_notes/04_validation_plan.md`](agent_notes/04_validation_plan.md)
- **Option A / `Exp-E` Reusable Probes & Archived JSON Index**: [`scripts/option_a_headroom/README.md`](scripts/option_a_headroom/README.md), [`results/README.md`](results/README.md)
