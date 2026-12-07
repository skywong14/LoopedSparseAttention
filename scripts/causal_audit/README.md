# `scripts/causal_audit/` — Reusable Causal & Headroom Probing Suite

Archived, portable copy of the audited inference-only causal probing suite originally run in `runs/opus55_v2_review/` for the Claude Opus 5.5 (`xhigh`) v2 strategy review. All scripts resolve the repository root dynamically (`Path(__file__).resolve().parents[2]`), import project modules read-only, and apply only reversible runtime monkeypatches to `LoopAttention` instances.

Final report: [`agent_notes/reviews/claude_opus55_xhigh_v2_strategy_review.md`](../../agent_notes/reviews/claude_opus55_xhigh_v2_strategy_review.md)
Archived JSON summaries: [`results/opus55_causal_suite/`](../../results/opus55_causal_suite/)

## Scripts (all inference-only; import verified project code read-only; reversible runtime monkeypatches)
| file | purpose |
|---|---|
| `probe_causal_suite.py` | Sharded multi-mode probe: one shared prefix prefill per batch, then `T1_B / DENSE / ORACLE_B / NAT_b1_b2 / DEC_b1_b2 / *_ZO1 / *_SHUF / DEC_IDENT` tail+decode from cloned caches (strictly paired). Writes `shard*_records.jsonl` + `shard*_summary.json` (CLAUDE.md §4 repro metadata). |
| `launch_musique.sh`, `launch_generic.sh` | 5-shard launchers pinned to GPUs 3–7 only (refuse any other GPU id). |
| `chain_waveB.sh`, `chain_waveB4.sh` | Sequential follow-up waves. |
| `sanity_oracle.py` | Verifies ORACLE bonus forces all gold microblocks into S (L15/L23/L31). |
| `analyze_suite.py` | Per-mode table + paired cluster bootstrap (4,000) → `summary.json` / `metrics.jsonl` per run dir. |
| `make_tables.py`, `assemble_report.py` | Markdown table rendering / report assembly. |
| `analyze_existing.py` | CPU-only paired bootstraps on existing `runs/m2_natural_v2_suite` predictions → `existing_preds_analysis.json`, `existing_ood_loop_vs_off.json`. |
| `harness_vs_official.py` | Harness validity: `T1_64` vs official loop-off preds (→ `harness_vs_official.json`). |
| `probe_depth_starved.py`, `chain_ds.sh` | `DS<mode>`: mode active only on FA layers in env `DS_KEEP` (default L19,L27); others forced B=0 in the tail. |
| `probe_layer_census.py`, `chain_census.sh` | `K<l1>.<l2>..._<mode>`: per-layer retrieval census (leave-one-out, early/late halves, ORACLE in halves). |
| `chain_vt_m2c.sh` | VT-v2 ID/OOD census on the VT-v2-trained `runs/m2_suite/M2-c_B64_seed42/ckpt_step_240`. |
| `oracle_forensic.py`, `oracle_forensic2.py` | CPU forensics: do ORACLE-broken items output intermediate-hop answers / where do wrong strings come from (→ `oracle_forensic*.json`). |
| `churn_analysis.py` | Rescue/break counts vs `T1_64` (→ `<run>/churn_vs_T1_64.json`). |
| `gemini_harness_audit.txt` | Independent read-only Gemini audit of the harness (its cluster-id finding verified as a false positive). |

## Run directories
| dir | checkpoint | data | modes |
|---|---|---|---|
| `smoke/` | M2-d_acc_v2 s180 | MuSiQue (1 batch) | all 13 + `DEC_IDENT_32_32` (identity sanity) |
| `musique800_acc_s180/` | M2-d_acc_v2 s180 | MuSiQue-800 | `T1_{32,64,128}`, `DENSE`, `ORACLE_64`, `NAT_32_32(_ZO1)`, `DEC_32_32(_ZO1/_SHUF)`, `DEC_48_16(_ZO1)`, `NAT_48_16` |
| `musique800_acc_s180_waveB/` | M2-d_acc_v2 s180 | MuSiQue-800 | `T1_0`, `T1_16`, `T1_112`, `ORACLE_112`, `DEC_48_16(_SHUF)` |
| `code200_acc_s180/` | M2-d_acc_v2 s180 | Code-200 | `T1_{0,32,64}`, `DENSE`, `ORACLE_64`, `NAT_32_32(_ZO1)`, `DEC_32_32(_ZO1/_SHUF)` |
| `musique800_wave1_m2d/` | Wave-1 M2-d s240 | MuSiQue-800 | `T1_64`, `NAT_32_32(_ZO1/_SHUF)`, `DEC_32_32(_ZO1)` |
| `vt_v2_ood400_p20a_s42/` | P2-0a s42 s240 | vt_v2_ood_400 | **INVALID (format floor, all modes ≤ 0.5%)** — P2-0a never trained on the v2 template; kept for the record only |
| `vt_v2_ood400_m2c/`, `vt_v2_id400_m2c/` | `runs/m2_suite/M2-c_B64_seed42` s240 | vt_v2_{ood,id}_400 (k=2..12) | `T1_{0,64,256}`, `ORACLE_{64,256}`, `DENSE`, `NAT_32_32(_ZO1/_SHUF)` |
| `musique800_ds_l19l27_s180/` | M2-d_acc_v2 s180 | MuSiQue-800 | `T1_64`, `DST1_{64,128}`, `DSORACLE_64`, `DSNAT_32_32`, `DSDEC_32_32(_ZO1/_SHUF)` |
| `musique800_layer_census_s180/` | M2-d_acc_v2 s180 | MuSiQue-800 | `T1_64`, 8× leave-one-out `K..._T1_64`, `K3.7.11.15_{T1,ORACLE}_64`, `K19.23.27.31_{T1,ORACLE}_64` |
| `musique800_layer_census2_s180/` | M2-d_acc_v2 s180 | MuSiQue-800 | moderate-deficit ORACLE pre-gate: drop L11 / L15 / L19 / L11+L15 (`K..._{T1,ORACLE}_64`) |

Total new GPU time ≈ 12.8 GPU-h (GPUs 3–7 only); `census_table.py` renders §2.3c; `read_*.md` are the per-table reading notes spliced into the report.

Hardware: `gpu-node-A`, SLURM `<SLURM_JOB_ID>`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`, GPUs 3–7 only; conda env `loopattn`.
