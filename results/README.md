# Archived Experimental Summaries (`results/`)

Lightweight, Git-tracked JSON summaries (`< 500 KB` each, `~2 MB` total) from all verified LoopAttention (`P2 v4.0`) sweeps, causal audits, mechanistic probes, and Option A / `Exp-E` zero-training probes on `Qwen/Qwen3.5-4B` (`gpu-node-A`, `GPUs 3–7`). Large checkpoints (`*.pt`), raw per-item prediction logs (`*_preds.jsonl`, `shard*_records.jsonl`), and 16K/64K datasets (`data/`) are intentionally excluded via `.gitignore`.

## Directory Index

### 1. `wave1_m2_natural/` — M1 Budget Sweep, Probes 1A/1B, Wave 1 (`v1` Data) & Fair Dual Guardrails
| File | Provenance & Purpose |
|---|---|
| `m1_budget_sweep_summary.json` | Zero-training `B ∈ {64, 128, 256, 512, 1024}` sweep + `seed43` A5/A6 replication (locked `B* = 64`). |
| `probe1a_m2_dense_eval_summary.json` | Probe 1A (`M2-dense_k24_seed42`): native dense + `B ∈ {64, 128, 256, 512}` sparse sweep on `vt_reg_k24_id`. |
| `probe1b_m2c_eval_summary.json` | Probe 1B (`M2-c_B64_seed42` on `data/m2_16k_v2/`): `vt_v2_id/ood` (`k=2..12`) + `musique_16k_256`. |
| `diag_m2a_deadlock_summary.json` | Diagnostic explaining `M2-a` synthetic VT-v2 `U_k` chance floor (`~26%`) across sparse/dense budgets. |
| `gate_summary.json` | Wave-1 (`runs/m2_natural_suite/`) Gate v4.0 summary across `M2-a/b/c/d` (`seed42`, `B* = 64`). |
| `base_eval_summary.json`, `M2-{a,b,c,d}_eval_step_240_summary.json`, `M2-d_v2_eval_step_180_summary.json` | Full Wave-1 evaluation summaries on `MuSiQue-800`, `2Wiki-200`, `Hotpot-200`, `Code-200`, and guardrails. |
| `*_guardrails_dual_summary.json` | Fair dual-protocol guardrail re-evaluations (`Dense` vs `Sparse@64` vs `Loop-Off`) on `IFEval-541` & `GSM8K-100`. |

### 2. `v2_ab_m2_natural/` — Clean Dataset `v2` & Controlled 1-Variable A/B (`M2-d_acc` vs `M2-d_rem`)
| File | Provenance & Purpose |
|---|---|
| `dataset_v2_manifest.json` | Cleanroom manifest for `data/m2_natural_16k_v2/` (`2,400` train rows, `81.99M` eval 13-word shingles with `0` overlap, `80` BoolQ `yes/no`, `C=327` MuSiQue connected-component clusters). |
| `smoke_v2_fsdp2_summary.json` | 4-step 5-GPU FSDP2 live smoke verifying `--base-kd-weight 0.5`, `bridge_input="remote_only"`, Stage-2 teacher release, and `scalars` LR scaling (`P1-4/P1-5`). |
| `base_v2_eval_summary.json` | Unfinetuned `Qwen/Qwen3.5-4B` baseline on `data/m2_natural_16k_v2/` (`B*=64`, `B=128`, dual guardrails). |
| `M2-a_v2_{train,eval_step_240}_summary.json` | `1R-fullFT @ 64` + `--base-kd-weight 0.5` (`MuSiQue-800`: `50.12% EM / 60.20% F1`, `Code-200`: `97.5%`). |
| `M2-d_acc_{train,eval_step_180}_summary.json` | Controlled 2-stage `M2-d` with `--bridge-input acc` (`59.12% F1` vs `T1 60.98%`, `2Wiki 64.82%`, `Dense IFEval 69.69%`). |
| `M2-d_rem_{train,eval_step_180}_summary.json` | Controlled 1-variable ablation with `--bridge-input remote_only` (`56.20% F1`, `-2.92 pp` vs `acc`, `p=0.0013`; `Dense IFEval 71.16%`). |

### 3. `mechanistic_probes/` — Counterfactual Query-Mechanics Probes (`n = 72` Slice)
| File | Provenance & Purpose |
|---|---|
| `wave1_summary.json` | Probes 1–6 on Wave-1 `M2-c`, `M2-d`, `M2-d_v2 (s120, s180)` (lossless compact JSON of `runs/m2_natural_suite/mechanistic_probe/summary.json`). |
| `v2_acc_summary.json` | Probes 1–6 on clean `v2` `M2-d_acc_B64_seed42/ckpt_step_180` (`bridge_input="acc"`). |
| `v2_rem_summary.json` | Probes 1–6 on clean `v2` `M2-d_rem_B64_seed42/ckpt_step_180` (`bridge_input="remote_only"`). |

> **Important methodological note**: The `n=72` probe slice (`select_72_slice` in `scripts/probe_loop_query_mechanics.py`) was outcome-selected from Wave-1 `M2-d` win/loss items. Its `+2.40 pp` Decoupled readout gain on `M2-d_acc_v2` did **not** replicate on full `MuSiQue-800` (`-0.51 pp [-1.81, +0.76]`, see `opus55_causal_suite/`).

### 4. `opus55_causal_suite/` — Full-Scale Existential Causal Audit (`Claude Opus 5.5 xhigh`)
Full narrative report: [`agent_notes/reviews/claude_opus55_xhigh_v2_strategy_review.md`](../agent_notes/reviews/claude_opus55_xhigh_v2_strategy_review.md). Reusable scripts: [`scripts/causal_audit/`](../scripts/causal_audit/).

| File | Provenance & Key Finding |
|---|---|
| `musique800_acc_s180_summary.json`, `musique800_acc_s180_waveB_summary.json` | Full `MuSiQue-800` (`C=327`) paired causal suite (`18` modes): `T1_0=10.10% -> T1_16=56.73% -> T1_64=61.17% -> DENSE=59.03%`; `ORACLE_64=57.58% (-3.60pp)`; `ORACLE_112=58.95% (-2.22pp)`; `DEC_32_32` vs `ZO1 (+0.17pp)` / `SHUF (-0.29pp)`. |
| `code200_acc_s180_summary.json` | `Code-200` causal suite: `T1_0=0.0%`, `T1_64=97.0%`, `DENSE=97.5%`, `ORACLE_64=95.0%` (saturated). |
| `musique800_wave1_m2d_summary.json` | Wave-1 `M2-d` causal test: `k=4` gain replicated by `ZO1` (`52.48%` vs `52.62%`), `SHUF` highest overall (`57.03%`). |
| `vt_v2_id400_m2c_summary.json`, `vt_v2_ood400_m2c_summary.json` | `12-hop VT-v2` (`M2-c`): ID `+4.50pp` retains `+3.50pp` under `SHUF` with `0.00pp` `ORACLE` gain and vanishes OOD (`-0.50pp`). |
| `musique800_layer_census_s180_summary.json`, `musique800_layer_census2_s180_summary.json` | 8-layer leave-one-out & half-depth census: sum of LOO drops `68.1 pp > 51.1 pp` all-off (serial cross-layer retriever); all 7 depth-starved `ORACLE - T1 <= +1.37 pp`. |
| `musique800_ds_l19l27_s180_summary.json` | 2-layer depth-starved (`L19, L27`) pre-gate: `DST1_64=13.43%`, `DSORACLE_64=13.52% (+0.09pp)`. |
| `existing_preds_analysis.json`, `existing_ood_loop_vs_off.json`, `harness_vs_official.json` | CPU-only paired `C=327` bootstraps on `v2` predictions + harness-vs-official parity (`97.5%` / `98.5%` exact text match). |
| `oracle_forensic.json`, `oracle_forensic2.json`, `churn_*_vs_T1_64.json` | Error forensics on `ORACLE_64`-broken items (32/44 distractor entities, only 1 intermediate hop) and rescue/break churn counts. |

### 5. `option_a_headroom/` — Option A (`Exp-D`, `Exp-C`, `Exp-A 64K`) & Direction 1 (`Exp-E`) Zero-Training Probes
Reusable scripts: [`scripts/option_a_headroom/`](../scripts/option_a_headroom/). Full ledger: [`agent_notes/07_experiment_log.md`](../agent_notes/07_experiment_log.md) (§13). All `41,600` predictions passed two-stage raw-text verification (`0` mismatches).

| File | Provenance & Key Finding |
|---|---|
| `exp_d_cross_layer_lock/{m2a_v2,m2d_acc_v2}_summary.json` | **`Exp-D` (`MuSiQue-16K n=800, C=327`)**: Locking `L11` indices across `L15..L31` drops F1 **`-14.52 pp` (`M2-a_v2`) / `-13.11 pp` (`M2-d_acc_v2`, `p2=0.0000`)**; iso-budget `LOCKED_48+16` recovers `100%` (`60.34%` / `60.85%`). |
| `exp_c_gold_only/{m2a_v2,m2d_acc_v2,base}_summary.json` | **`Exp-C` (`MuSiQue Gold-Only n=800, C=327`)**: `GOLD_DENSE` reaches **`74.77%` (`+13.79 pp`, `M2-d_acc_v2`)**, **`73.76%` (`+13.56 pp`, `M2-a_v2`)**, and **`60.53%` (`+27.79 pp`, `base`)** over `16K T1_64` (smashing the `+10 pp` gate!). |
| `exp_a_64k/{musique_m2a_v2,musique_m2d_acc_v2,musique_base,2wiki_m2a_v2,2wiki_m2d_acc_v2,hotpot_m2a_v2,hotpot_m2d_acc_v2}_summary.json` | **`Exp-A` (`64K`, `65,536` tok, 7/7 runs)**: Fine-tuned `MuSiQue-64K` FAILS `+8 pp` gate (`ORACLE_PARA +4.83 / +3.11 pp`, `T1_256 > DENSE`); `base MuSiQue-64K` PASSES (`+13.15 pp`); OOD `2Wiki-64K` PASSES via `DENSE` (`+9.55 / +8.58 pp`); `Hotpot-64K` `ORACLE_256` (`+7.04 / +7.09 pp`) beats 64K `DENSE` (`+3.12 / +4.16 pp`). |
| `exp_e_denoise/{m2a_v2,m2d_acc_v2,base}_summary.json` | **`Exp-E` (`MuSiQue-16K n=800, C=327`)**: Smoking-gun `63.9%–67.5%` Query-Time FA Exclusion (`QUERYMASK_GOLD_PARA: +8.90 / +9.35 / +18.09 pp`, `p2=0.0000`) + `32.5%–36.1%` Prefill/GDN decomposition; zero-training `REPREFILL_TOP6/8` wins on all 3 models (`+2.82 / +3.20 / +9.24 pp`, `p2 <= 0.036`); `base` 2-round `ITER2_TOP8→4` beats 1-round `TOP4` by `+3.02 pp (p2=0.0095)`. |
