#!/usr/bin/env python3
"""Fast 5-GPU diagnostic for the M2-a_B64_seed42 bootstrap deadlock (#132/#133).

Evaluates across GPUs {3,4,5,6,7} (strict PCI_BUS_ID isolation):
  1. P2-0a_seed42 (ckpt_step_240) on vt_v2_id_400: T=1 B in {64, 128, 256, 512} + dense
  2. P2-0d_seed42 (ckpt_step_240) on vt_v2_id_400: T=1 B in {64, 128, 256, 512}
  3. M2-a_B64_seed42 (ckpt_step_240) on vt_v2_id_400 (B=512, dense) & vt_final[:400] (B=512, dense)
  4. M2-a_B64_seed42 (and P2-0a_seed42) metrics.jsonl loss trajectory correlated with exact
     10-row batch bucket composition (A1 vs A2/A3/A4/R1/R2).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import contextlib
import gc
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any, Sequence

import numpy as np
import torch
from transformers import AutoTokenizer

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.diag_p20_wave1_causal import (
    LoopInterventionSpec,
    _GoldMicroblockRecallCollector,
    _get_eos_ids,
    greedy_generate_batched_exact_with_recall,
    loop_intervention_context,
)
from scripts.eval_p20_pilot import (
    DEFAULT_MODEL_ID,
    DEFAULT_PREFILL_CHUNK,
    DEFAULT_TAIL_WINDOW,
    _iter_exact_length_batches,
    _read_jsonl,
    _shard_rows,
    _write_jsonl,
    assert_cuda_env_allowed,
    classify_vt_row_clean_polluted,
    collect_repro_metadata,
    load_model_and_geometry,
    parse_and_validate_gpus,
    query_allowed_gpu_info,
    score_vt_prediction,
)
from scripts.run_m1_budget_sweep import (
    make_oneshot_spec,
    summarize_coverage_and_conditional,
)
from scripts.train_p20_pilot import load_train_rows
from src.utils.repro_meta import compute_code_sha256, detect_conda_env


FACT_RE = re.compile(r"The (link|tag|code|key) of ([A-Za-z0-9_]+) is ([A-Za-z0-9_]+)\.")


def make_dense_spec() -> LoopInterventionSpec:
    return LoopInterventionSpec(
        name="dense",
        description="Dense full-context attention (mode=dense, num_rounds=1)",
        mode="dense",
        num_rounds=1,
        B_total=None,
        clear_b1_b2=True,
        clear_round_budgets=True,
    )


def extract_uk_sets(rows: Sequence[dict[str, Any]], tok: Any) -> tuple[dict[str, set[str]], int]:
    """Compute exact depth-k candidate set U_k per build_v4_a1_dataset.py:940."""
    uk_map: dict[str, set[str]] = {}
    exact_matches = 0
    for row in rows:
        rid = str(row["row_id"])
        txt = tok.decode(row["input_ids"])
        out_adj: dict[str, set[str]] = defaultdict(set)
        for _rel, u, v in FACT_RE.findall(txt):
            out_adj[u].add(v)
        k = int(row["hops"])
        cur = {str(row["start_entity"])}
        for _ in range(k):
            nxt: set[str] = set()
            for u in cur:
                nxt.update(out_adj.get(u, ()))
            cur = nxt
        ans = str(row["answer"])
        ans_deg = len(out_adj.get(ans, ()))
        uk = {u for u in cur if len(out_adj.get(u, ())) == ans_deg}
        uk_map[rid] = uk
        exp_sz = row.get("topology_audit", {}).get("uk_cand_size")
        if exp_sz is not None and len(uk) == int(exp_sz) and ans in uk:
            exact_matches += 1
    return uk_map, exact_matches


@torch.no_grad()
def run_one_diag_condition(
    model: Any,
    tok: Any,
    rows: Sequence[dict[str, Any]],
    *,
    spec: LoopInterventionSpec,
    eos_ids: set[int],
    device: torch.device,
    tail_window: int,
    prefill_chunk_size: int,
    sparse_batch_size: int,
    dense_batch_size: int,
    vt_max_new_tokens: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    is_dense = spec.mode == "dense"
    bsz = dense_batch_size if is_dense else sparse_batch_size
    collector = None if is_dense else _GoldMicroblockRecallCollector(model, tail_window_q=64)

    preds: list[dict[str, Any]] = []
    with loop_intervention_context(model, spec):
        with (collector if collector is not None else contextlib.nullcontext()):
            for batch in _iter_exact_length_batches(rows, lambda r: int(r["prompt_len"]), bsz):
                gens = greedy_generate_batched_exact_with_recall(
                    model,
                    batch,
                    max_new_tokens=vt_max_new_tokens,
                    eos_token_ids=eos_ids,
                    device=device,
                    tail_window=tail_window,
                    prefill_chunk_size=prefill_chunk_size,
                    use_blind_tail_mask=not is_dense,
                    recall_collector=collector,
                )
                for row, gen_ids in zip(batch, gens):
                    pred_text = tok.decode(gen_ids, skip_special_tokens=True)
                    gold = str(row["answer"])
                    preds.append(
                        {
                            "row_id": str(row["row_id"]),
                            "hops": int(row["hops"]),
                            "cluster_id": str(row.get("cluster_id") or row.get("haystack_doc_id") or row["row_id"]),
                            "gold": gold,
                            "pred": pred_text,
                            "correct": int(score_vt_prediction(pred_text, gold)),
                        }
                    )

    recs = [] if collector is None else list(collector.per_item_records)
    return preds, recs


def summarize_vt_diag(
    preds: Sequence[dict[str, Any]],
    rows_by_id: dict[str, dict[str, Any]],
    recall_records: Sequence[dict[str, Any]],
    *,
    bench: str,
    uk_map: dict[str, set[str]] | None = None,
    clean_flags: dict[str, dict[str, bool]] | None = None,
) -> dict[str, Any]:
    n = len(preds)
    acc_all = float(np.mean([p["correct"] for p in preds])) if n else 0.0

    def _slice(filt) -> list[Any]:
        sub = [p["correct"] for p in preds if filt(p)]
        return [round(float(np.mean(sub)), 6), len(sub)] if sub else [None, 0]

    slices: dict[str, Any] = {
        "all": [round(acc_all, 6), n],
        "k_ge_3": _slice(lambda p: p["hops"] >= 3),
        "k_2_to_4": _slice(lambda p: 2 <= p["hops"] <= 4),
        "k_5_to_8": _slice(lambda p: 5 <= p["hops"] <= 8),
    }
    if bench == "vt_v2_id":
        slices["k_9_to_12"] = _slice(lambda p: 9 <= p["hops"] <= 12)
    elif clean_flags is not None:
        slices["clean_k_ge_3"] = _slice(lambda p: p["hops"] >= 3 and bool(clean_flags[p["row_id"]][0]))
        slices["polluted_k_ge_3"] = _slice(lambda p: p["hops"] >= 3 and bool(clean_flags[p["row_id"]][1]))

    per_hop: dict[str, dict[str, Any]] = {}
    for k in sorted({int(p["hops"]) for p in preds}):
        sub = [p["correct"] for p in preds if int(p["hops"]) == k]
        per_hop[str(k)] = {"correct": int(sum(sub)), "total": len(sub), "acc": round(float(np.mean(sub)), 6)}

    cov_cond = (
        summarize_coverage_and_conditional(preds, recall_records)
        if recall_records
        else {"coverage": {"note": "dense_full_context_100pct"}, "conditional": {}}
    )

    error_audit: dict[str, Any] = {}
    if bench == "vt_v2_id" and uk_map is not None:
        in_uk = 0
        in_uk_correct = 0
        in_inter = 0
        chance_vals: list[float] = []
        for p in preds:
            rid = str(p["row_id"])
            pred_s = str(p["pred"]).strip()
            uk = uk_map.get(rid, set())
            if uk:
                chance_vals.append(1.0 / len(uk))
            if pred_s in uk:
                in_uk += 1
                in_uk_correct += int(p["correct"])
            ch = rows_by_id[rid].get("chain_entities") or []
            if pred_s in ch[:-1]:
                in_inter += 1
        error_audit = {
            "in_U_k_count": in_uk,
            "in_U_k_rate": round(in_uk / max(1, n), 5),
            "acc_given_in_U_k": round(in_uk_correct / max(1, in_uk), 5) if in_uk else None,
            "in_chain_intermediate_count": in_inter,
            "in_chain_intermediate_rate": round(in_inter / max(1, n), 5),
            "theoretical_U_k_chance": round(float(np.mean(chance_vals)), 5) if chance_vals else None,
        }
    elif bench == "vt_final":
        pos_start = Counter()
        for p in preds:
            rid = str(p["row_id"])
            pred_s = str(p["pred"]).strip()
            ch = rows_by_id[rid].get("chain_entities") or []
            if pred_s in ch:
                idx = ch.index(pred_s)
                if idx == len(ch) - 1:
                    pos_start["gold_end"] += 1
                else:
                    pos_start[f"hop_{idx}"] += 1
            else:
                pos_start["not_in_chain"] += 1
        error_audit = {"pos_from_start": dict(pos_start)}

    return {
        "slices": slices,
        "per_hop": per_hop,
        "coverage": cov_cond["coverage"],
        "conditional": cov_cond["conditional"],
        "error_audit": error_audit,
    }


def analyze_bucket_loss_trajectory(
    metrics_path: Path,
    train_jsonl_path: Path,
    *,
    seed: int = 42,
    world_size: int = 5,
    grad_accum: int = 2,
) -> dict[str, Any]:
    if not metrics_path.exists() or not train_jsonl_path.exists():
        return {"available": False}
    trows = load_train_rows(train_jsonl_path, seed=seed)
    mrows = _read_jsonl(metrics_path)
    step_sz = world_size * grad_accum
    records: list[dict[str, Any]] = []
    for mr in mrows:
        st = int(mr["step"])
        batch = trows[(st - 1) * step_sz : st * step_sz]
        bc = Counter(str(r["bucket"]) for r in batch)
        n_b = max(1, len(batch))
        records.append(
            {
                "step": st,
                "loss": round(float(mr["loss"]), 5),
                "grad_norm": round(float(mr.get("grad_norm", 0.0)), 3),
                "buckets": dict(sorted(bc.items())),
                "frac_A1": round(bc.get("A1", 0) / n_b, 3),
                "frac_A4": round(bc.get("A4", 0) / n_b, 3),
                "frac_R": round((bc.get("R1", 0) + bc.get("R2", 0)) / n_b, 3),
            }
        )

    def _fit_window(sub: list[dict[str, Any]]) -> dict[str, Any]:
        if len(sub) < 4:
            return {"n": len(sub)}
        y = np.array([r["loss"] for r in sub], dtype=np.float64)
        x_a1 = np.array([r["frac_A1"] for r in sub], dtype=np.float64)
        x_a4 = np.array([r["frac_A4"] for r in sub], dtype=np.float64)
        X = np.stack([x_a1, 1.0 - x_a1], axis=1)
        beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        corr_a1 = float(np.corrcoef(x_a1, y)[0, 1]) if np.std(x_a1) > 1e-9 else 0.0
        corr_a4 = float(np.corrcoef(x_a4, y)[0, 1]) if np.std(x_a4) > 1e-9 else 0.0
        return {
            "n_logged_steps": len(sub),
            "mean_loss": round(float(np.mean(y)), 5),
            "corr_loss_vs_frac_A1": round(corr_a1, 4),
            "corr_loss_vs_frac_A4": round(corr_a4, 4),
            "ols_implied_A1_loss": round(float(beta[0]), 4),
            "ols_implied_nonA1_loss": round(float(beta[1]), 4),
        }

    return {
        "available": True,
        "early_steps_1_to_120": _fit_window([r for r in records if r["step"] <= 120]),
        "late_steps_130_to_240": _fit_window([r for r in records if r["step"] >= 130]),
        "steps": records,
    }


def build_group_jobs(pilot_dir: Path, m2_dir: Path) -> dict[str, dict[str, Any]]:
    return {
        "P2-0a_seed42": {
            "checkpoint": str(pilot_dir / "P2-0a_seed42" / "ckpt_step_240"),
            "tasks": [
                ("vt_v2_id", make_oneshot_spec(64)),
                ("vt_v2_id", make_oneshot_spec(128)),
                ("vt_v2_id", make_oneshot_spec(256)),
                ("vt_v2_id", make_oneshot_spec(512)),
                ("vt_v2_id", make_dense_spec()),
            ],
        },
        "P2-0d_seed42": {
            "checkpoint": str(pilot_dir / "P2-0d_seed42" / "ckpt_step_240"),
            "tasks": [
                ("vt_v2_id", make_oneshot_spec(64)),
                ("vt_v2_id", make_oneshot_spec(128)),
                ("vt_v2_id", make_oneshot_spec(256)),
                ("vt_v2_id", make_oneshot_spec(512)),
            ],
        },
        "M2-a_B64_seed42": {
            "checkpoint": str(m2_dir / "M2-a_B64_seed42" / "ckpt_step_240"),
            "tasks": [
                ("vt_v2_id", make_oneshot_spec(512)),
                ("vt_v2_id", make_dense_spec()),
                ("vt_final", make_oneshot_spec(512)),
                ("vt_final", make_dense_spec()),
            ],
        },
    }


def run_worker(args: argparse.Namespace) -> None:
    assert_cuda_env_allowed()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda:0")

    groups = build_group_jobs(Path(args.pilot_dir), Path(args.m2_dir))
    g = groups[args.worker_group]

    data_dir = Path(args.data_dir)
    vt_v2_all = _read_jsonl(data_dir / "eval" / "vt_v2_id_400.jsonl")
    vt_fin_all = _read_jsonl(data_dir / "eval" / "vt_final_800.jsonl")
    vt_v2_shard = _shard_rows(vt_v2_all, args.shard_idx, args.num_shards, args.max_items)
    vt_fin_shard = _shard_rows(vt_fin_all, args.shard_idx, args.num_shards, args.max_items)

    tok = AutoTokenizer.from_pretrained(args.base_model_id, local_files_only=True)
    eos_ids = _get_eos_ids(tok)
    model, _geom = load_model_and_geometry(
        g["checkpoint"],
        base_model_id=args.base_model_id,
        device=device,
        strict_sha=True,
    )

    out_runs: dict[str, Any] = {}
    for bench, spec in g["tasks"]:
        rows = vt_v2_shard if bench == "vt_v2_id" else vt_fin_shard
        key = f"{bench}__{spec.name}"
        t0 = time.time()
        preds, recs = run_one_diag_condition(
            model=model,
            tok=tok,
            rows=rows,
            spec=spec,
            eos_ids=eos_ids,
            device=device,
            tail_window=args.tail_window,
            prefill_chunk_size=args.prefill_chunk_size,
            sparse_batch_size=args.sparse_batch_size,
            dense_batch_size=args.dense_batch_size,
            vt_max_new_tokens=args.vt_max_new_tokens,
        )
        dt = round(time.time() - t0, 2)
        out_runs[key] = {
            "bench": bench,
            "spec_name": spec.name,
            "preds": preds,
            "recall_records": recs,
            "wall_time_sec": dt,
        }
        print(
            f"[diag shard={args.shard_idx}] {args.worker_group} {key}: n={len(preds)} "
            f"acc={np.mean([p['correct'] for p in preds])*100:.2f}% ({dt}s)",
            flush=True,
        )

    out_path = Path(args.shard_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"group": args.worker_group, "runs": out_runs}))

    del model
    gc.collect()
    torch.cuda.empty_cache()


def run_coordinator(args: argparse.Namespace) -> None:
    t_all = time.time()
    gpus = parse_and_validate_gpus(args.gpus)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shards_dir = out_dir / "shards"
    preds_dir = out_dir / "preds"
    shards_dir.mkdir(parents=True, exist_ok=True)
    preds_dir.mkdir(parents=True, exist_ok=True)

    data_dir = Path(args.data_dir)
    vt_v2_rows = _read_jsonl(data_dir / "eval" / "vt_v2_id_400.jsonl")[: args.max_items]
    vt_fin_rows = _read_jsonl(data_dir / "eval" / "vt_final_800.jsonl")[: args.max_items]
    vt_v2_by_id = {str(r["row_id"]): r for r in vt_v2_rows}
    vt_fin_by_id = {str(r["row_id"]): r for r in vt_fin_rows}

    tok = AutoTokenizer.from_pretrained(args.base_model_id, local_files_only=True)
    uk_map, uk_exact_matches = extract_uk_sets(vt_v2_rows, tok)
    vt_fin_clean_flags = {
        str(r["row_id"]): classify_vt_row_clean_polluted(r, tok.decode(r["input_ids"]))
        for r in vt_fin_rows
    }
    print(
        f"[diag] Extracted U_k for vt_v2_id ({len(vt_v2_rows)} rows): "
        f"exact_uk_matches={uk_exact_matches}/{len(vt_v2_rows)}",
        flush=True,
    )

    groups = build_group_jobs(Path(args.pilot_dir), Path(args.m2_dir))
    results: dict[str, Any] = {}

    for g_idx, g_name in enumerate(groups.keys(), start=1):
        t_g = time.time()
        shard_paths = [shards_dir / f"{g_name}_shard{s_idx}_gpu{gpu_id}.json" for s_idx, gpu_id in enumerate(gpus)]
        if args.merge_only and all(sp.exists() for sp in shard_paths):
            print(f"[diag {g_idx}/{len(groups)}] Merging existing shards for {g_name}...", flush=True)
        else:
            print(f"[diag {g_idx}/{len(groups)}] Launching {g_name} across GPUs {gpus}...", flush=True)
            procs: list[tuple[int, subprocess.Popen[Any], Path, Path]] = []
            for s_idx, gpu_id in enumerate(gpus):
                shard_out = shards_dir / f"{g_name}_shard{s_idx}_gpu{gpu_id}.json"
                shard_log = shards_dir / f"{g_name}_shard{s_idx}_gpu{gpu_id}.log"
                cmd = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--worker_group", g_name,
                    "--shard_idx", str(s_idx),
                    "--num_shards", str(len(gpus)),
                    "--shard_out", str(shard_out),
                    "--pilot_dir", str(args.pilot_dir),
                    "--m2_dir", str(args.m2_dir),
                    "--data_dir", str(args.data_dir),
                    "--out_dir", str(args.out_dir),
                    "--base_model_id", str(args.base_model_id),
                    "--max_items", str(args.max_items),
                    "--tail_window", str(args.tail_window),
                    "--prefill_chunk_size", str(args.prefill_chunk_size),
                    "--sparse_batch_size", str(args.sparse_batch_size),
                    "--dense_batch_size", str(args.dense_batch_size),
                    "--vt_max_new_tokens", str(args.vt_max_new_tokens),
                ]
                env = dict(os.environ)
                env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
                env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
                env["HF_HUB_OFFLINE"] = "1"
                lf = shard_log.open("w")
                p = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
                procs.append((gpu_id, p, shard_out, shard_log))

            failed = []
            for gpu_id, p, shard_out, shard_log in procs:
                rc = p.wait()
                if rc != 0 or not shard_out.exists():
                    failed.append((gpu_id, rc, str(shard_log)))
            if failed:
                raise RuntimeError(f"Diagnostic worker failures for {g_name}: {failed}")

        merged_runs: dict[str, dict[str, Any]] = {}
        for shard_out in shard_paths:
            sd = json.loads(shard_out.read_text())
            for k, v in sd["runs"].items():
                slot = merged_runs.setdefault(
                    k, {"bench": v["bench"], "spec_name": v["spec_name"], "preds": [], "recall_records": []}
                )
                slot["preds"].extend(v["preds"])
                slot["recall_records"].extend(v["recall_records"])

        g_summary: dict[str, Any] = {}
        for k, slot in merged_runs.items():
            bench = slot["bench"]
            order = {
                str(r["row_id"]): i
                for i, r in enumerate(vt_v2_rows if bench == "vt_v2_id" else vt_fin_rows)
            }
            slot["preds"].sort(key=lambda x: order.get(str(x["row_id"]), 10**9))
            _write_jsonl(preds_dir / f"{g_name}__{k}_preds.jsonl", slot["preds"])
            g_summary[k] = summarize_vt_diag(
                slot["preds"],
                vt_v2_by_id if bench == "vt_v2_id" else vt_fin_by_id,
                slot["recall_records"],
                bench=bench,
                uk_map=uk_map if bench == "vt_v2_id" else None,
                clean_flags=vt_fin_clean_flags if bench == "vt_final" else None,
            )

        dt_g = round(time.time() - t_g, 2)
        results[g_name] = {"wall_time_sec": dt_g, "conditions": g_summary}
        compact = {
            k: {
                "all": v["slices"]["all"][0],
                "k5..8": v["slices"]["k_5_to_8"][0],
                "k9..12": v["slices"].get("k_9_to_12", [None])[0],
                "allCov": v["coverage"].get("any_layer_all_hops_coverage"),
                "in_Uk": v["error_audit"].get("in_U_k_rate"),
            }
            for k, v in g_summary.items()
        }
        print(f"[diag {g_idx}/{len(groups)}] Finished {g_name} in {dt_g}s -> {json.dumps(compact)}", flush=True)

    bucket_analysis = {
        "M2-a_B64_seed42": analyze_bucket_loss_trajectory(
            Path(args.m2_dir) / "M2-a_B64_seed42" / "metrics.jsonl",
            data_dir / "train.jsonl",
            seed=42,
        ),
        "P2-0a_seed42": analyze_bucket_loss_trajectory(
            Path(args.pilot_dir) / "P2-0a_seed42" / "metrics.jsonl",
            Path("data/p20_16k_v1/train.jsonl"),
            seed=42,
        ),
    }

    base_meta = {
        "command": " ".join(sys.argv),
        "cwd": str(Path.cwd()),
        "git_commit": "unknown",
        "conda_env": detect_conda_env(),
        "code_sha256": compute_code_sha256(),
        "python_executable": sys.executable,
        "hostname": os.uname().nodename,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", "unknown"),
        "cuda_device_order": os.environ.get("CUDA_DEVICE_ORDER", "unknown"),
        "cuda_visible_devices": ",".join(str(g) for g in gpus),
        "gpu_info": query_allowed_gpu_info(gpus),
        "base_model_sha": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
        "seed": 42,
        "wall_time_sec": round(time.time() - t_all, 3),
        "metrics": {
            "max_items": int(args.max_items),
            "uk_exact_matches": f"{uk_exact_matches}/{len(vt_v2_rows)}",
            "checkpoints": results,
            "bucket_loss_trajectory": bucket_analysis,
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(base_meta, indent=2))
    print(f"[diag] Complete in {base_meta['wall_time_sec']}s -> {out_dir / 'summary.json'}", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Option B diagnostic for M2-a_B64_seed42 deadlock.")
    p.add_argument("--gpus", type=str, default="3,4,5,6,7")
    p.add_argument("--pilot_dir", type=str, default="runs/p20_pilot")
    p.add_argument("--m2_dir", type=str, default="runs/m2_suite")
    p.add_argument("--data_dir", type=str, default="data/m2_16k_v2")
    p.add_argument("--out_dir", type=str, default="runs/m2_suite/diag_m2a_deadlock")
    p.add_argument("--base_model_id", type=str, default=DEFAULT_MODEL_ID)
    p.add_argument("--max_items", type=int, default=400)
    p.add_argument("--tail_window", type=int, default=DEFAULT_TAIL_WINDOW)
    p.add_argument("--prefill_chunk_size", type=int, default=DEFAULT_PREFILL_CHUNK)
    p.add_argument("--sparse_batch_size", type=int, default=6)
    p.add_argument("--dense_batch_size", type=int, default=4)
    p.add_argument("--vt_max_new_tokens", type=int, default=12)
    p.add_argument("--merge_only", action="store_true")
    p.add_argument("--worker_group", type=str, default=None)
    p.add_argument("--shard_idx", type=int, default=0)
    p.add_argument("--num_shards", type=int, default=1)
    p.add_argument("--shard_out", type=str, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.worker_group:
        run_worker(args)
    else:
        run_coordinator(args)


if __name__ == "__main__":
    main()
