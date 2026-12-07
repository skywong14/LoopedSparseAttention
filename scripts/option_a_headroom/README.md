# `scripts/option_a_headroom/` — Option A Headroom-First & `Exp-E` Self-Denoising Probes

Portable, inference-only zero-training probing scripts used to run the complete Option A (`Exp-D`, `Exp-C`, `Exp-A` 64K) and Direction 1 (`Exp-E` Self-Attention Denoising & Prefill-vs-Readout Decomposition) verification suite on `Qwen/Qwen3.5-4B` (`41,600` predictions, two-stage verified with `0` mismatches).

- **Archived sanitized JSON summaries**: [`results/option_a_headroom/`](../../results/option_a_headroom/)
- **Dataset builder for `Exp-C` & `Exp-A` (64K)**: [`scripts/data/build_option_a_eval_data.py`](../data/build_option_a_eval_data.py)
- **Full experiment record**: [`agent_notes/07_experiment_log.md`](../../agent_notes/07_experiment_log.md) (§13)

## Scripts

| Script | Experiment & What It Measures |
|---|---|
| [`probe_exp_d.py`](probe_exp_d.py) | **`Exp-D` (Cross-Layer Locked-Index Control, `MuSiQue-16K n=800, C=327`)**: Strictly paired shared-prefix comparison of independent per-layer `INDEP_64` vs `LOCKED_L11_64` (`L15..L31` forced to reuse `L11`'s exact block indices), iso-budget `LOCKED_48+16`, and `LOCKED_64+32` with per-layer Jaccard lock telemetry. |
| [`probe_exp_c.py`](probe_exp_c.py) | **`Exp-C` (Gold-Paragraph-Only Dense Ceiling, `MuSiQue n=800, C=327`)**: Unpadded `bsz=1` `GOLD_DENSE` and `GOLD_T1_64` on the `2–4` supporting gold paragraphs (`data/exp_c_gold_only/musique_gold_only_800.jsonl`), paired against official 16K `T1_64`. |
| [`probe_exp_a.py`](probe_exp_a.py) | **`Exp-A` (64K Arena Headroom Census, `65,536` tokens)**: Sharded evaluation across `MuSiQue-64K (n=400, C=221)`, `2Wiki-64K (n=200)`, and `Hotpot-64K (n=200)` covering `T1_0`, `T1_64`, `T1_128`, `T1_256`, `ORACLE_64`, `ORACLE_256`, `ORACLE_PARA`, and true 64K `DENSE` (`q_chunk=256` exact tiling). |
| [`probe_exp_e_denoise.py`](probe_exp_e_denoise.py) | **`Exp-E` (Zero-Training Self-Attention Coarse-to-Fine Denoising & Prefill-vs-Readout Decomposition, `MuSiQue-16K n=800, C=327`)**: Evaluates 9 zero-leak model-internal paragraph scorers (`sel_mass_qspan`, etc.), `QUERYMASK_GOLD_PARA` (decomposing 16K distractor error into Query-Time FA Exclusion vs Prefill/GDN pollution), `QUERYMASK_TOP6`, `REPREFILL_TOP{4,6,8}`, and 2-round iterative `ITER2_TOP8_TO_TOP4`. Includes `--cpu_sanity_check`. |

## Quick Usage Examples

```bash
# 1. CPU-only self-test for Exp-E parser, zero-leak scorers, and QueryMask hooks
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 \
conda run -n loopattn python scripts/option_a_headroom/probe_exp_e_denoise.py --cpu_sanity_check

# 2. Sharded GPU execution (example: Exp-E shard 0/5 on a single visible GPU)
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=3 HF_HUB_OFFLINE=1 \
conda run -n loopattn python scripts/option_a_headroom/probe_exp_e_denoise.py \
  --ckpt runs/m2_natural_v2_suite/M2-d_acc_B64_seed42/ckpt_step_180 \
  --out_dir runs/option_a_headroom/exp_e_denoise/m2d_acc_v2 \
  --shard_idx 0 --num_shards 5 --bsz 8
```
