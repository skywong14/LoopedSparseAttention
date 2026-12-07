"""Dynamic 5-GPU (GPUs 3-7 ONLY) work-stealing launcher & aggregator for P1 Tier 1 & Tier 2."""
from __future__ import annotations

import argparse
import json
import math
import os
import queue
import subprocess
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

ALLOWED_GPUS = (3, 4, 5, 6, 7)
PY_BIN = os.environ.get("LOOPATTN_PYTHON", sys.executable)
ROOT = Path(__file__).resolve().parents[1]


def build_suite_jobs(suite: str, base_dir: Path) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []

    def add_job(
        sub: str,
        name: str,
        variant: str,
        g: int,
        d_out: int,
        order: str,
        b_total: int,
        seed: int,
        shared_d1: bool = False,
        prog_lse: bool = False,
    ) -> None:
        out_dir = base_dir / sub / f"{name}_s{seed}"
        s_boot = 1100
        s_w32 = 2800 if g >= 2 else 2200
        cmd = [
            PY_BIN,
            str(ROOT / "scripts/run_p1_experiment.py"),
            "--out_dir", str(out_dir),
            "--name", f"{name}_s{seed}",
            "--variant", variant,
            "--g", str(g),
            "--d_out", str(d_out),
            "--order", order,
            "--b_total", str(b_total),
            "--n_facts", "448",
            "--v_ent", "2048",
            "--bsz", "256",
            "--lr", "2e-3",
            "--seed", str(seed),
            "--s_boot", str(s_boot),
            "--s_w32", str(s_w32),
            "--s_w128", "800",
            "--s_wfull", "600",
            "--s_anneal", "600",
            "--s_sparse", "800",
        ]
        if shared_d1:
            cmd.append("--shared_readout_d1")
        if prog_lse:
            cmd.append("--progressive_lse")
        jobs.append({
            "name": f"{name}_s{seed}",
            "out_dir": out_dir,
            "cmd": cmd,
            "g": g,
            "variant": variant,
        })

    if suite in ("tier1", "all"):
        # Schedule G=2 jobs FIRST so long jobs never straggle at the tail of the work-stealing queue!
        t1_variants_g2 = [
            "dense_1r",
            "dense_loop",
            "M1_oneshot",
            "M2_locked",
            "M3_parallel2g",
            "M4_ours_v12",
            "M5_headonly",
        ]
        for seed in (42, 43, 44):
            for v in t1_variants_g2:
                add_job("tier1_taskB_G2", f"T1B_{v}_G2", v, g=2, d_out=4, order="shuffled", b_total=16, seed=seed)

        t1_variants_g1 = [
            "dense_1r",
            "dense_loop",
            "M1_oneshot",
            "M2_locked",
            "M3_parallel2g",
            "M4_ours_v12",
            "M5_headonly",
            "plus1_sparse",
            "mura",
        ]
        for seed in (42, 43, 44):
            for v in t1_variants_g1:
                add_job("tier1_taskA_G1", f"T1A_{v}_G1", v, g=1, d_out=4, order="shuffled", b_total=16, seed=seed)

    if suite in ("tier2_matrix", "all"):
        # Remaining 5 cells of {reverse, forward, shuffled} x {D1, D4} across key competitors (3 seeds!)
        cells = [
            ("reverse", 1),
            ("forward", 1),
            ("shuffled", 1),
            ("reverse", 4),
            ("forward", 4),
        ]
        # Schedule mura and plus1_sparse first so longer jobs never straggle at the tail of the queue
        mat_vars = ["mura", "plus1_sparse", "M4_ours_v12", "M5_headonly", "M2_locked", "M1_oneshot"]
        for v in mat_vars:
            for seed in (42, 43, 44):
                for order, d_out in cells:
                    add_job(
                        f"tier2_mat_{order}_D{d_out}",
                        f"T2M_{v}_{order}_D{d_out}",
                        v,
                        g=1,
                        d_out=d_out,
                        order=order,
                        b_total=16,
                        seed=seed,
                    )

    if suite in ("tier2_budget_extrap", "all"):
        # 1) Sparsity Budget Pareto Sweep on Shuffled-D4 G=1: B in {8, 32, 64, 128} (plus B=16 for M5_pure_a1!)
        for seed in (42, 43, 44):
            add_job(
                "tier2_budget_B16",
                "T2B_M5_pure_a1_B16",
                "M5_pure_a1",
                g=1,
                d_out=4,
                order="shuffled",
                b_total=16,
                seed=seed,
            )
            for b_tot in (8, 32, 64, 128):
                for v in ("M1_oneshot", "M2_locked", "M3_parallel2g", "M4_ours_v12", "M5_headonly", "M5_pure_a1"):
                    add_job(
                        f"tier2_budget_B{b_tot}",
                        f"T2B_{v}_B{b_tot}",
                        v,
                        g=1,
                        d_out=4,
                        order="shuffled",
                        b_total=b_tot,
                        seed=seed,
                    )

        # 2) Zero-Shot T=2 -> T=3,4 Extrapolation on Shuffled-D1 (strictly trained on k=1,2 ONLY via shared readout!)
        ext_cfgs = [
            ("M4_flat_v12", "M4_ours_v12", False),
            ("M4_prog_lse", "M4_ours_v12", True),
            ("M5_headonly_prog", "M5_headonly", True),
            ("M2_locked", "M2_locked", False),
            ("M3_parallel2g_prog", "M3_parallel2g", True),
            ("M1_oneshot", "M1_oneshot", False),
            ("plus1_sparse", "plus1_sparse", False),
        ]
        for seed in (42, 43, 44):
            for tag, v, prog in ext_cfgs:
                add_job(
                    "tier2_extrap_D1",
                    f"T2E_{tag}",
                    v,
                    g=1,
                    d_out=1,
                    order="shuffled",
                    b_total=16,
                    seed=seed,
                    shared_d1=True,
                    prog_lse=prog,
                )

    return jobs


def aggregate_suite(base_dir: Path) -> dict[str, Any]:
    """Aggregate all completed `summary.json` files grouped by experiment prefix (across seeds)."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sp in sorted(base_dir.rglob("summary.json")):
        try:
            data = json.loads(sp.read_text())
            name = data["name"]
            prefix = name.rsplit("_s", 1)[0]
            groups[prefix].append(data)
        except Exception:
            continue

    agg: dict[str, Any] = {}
    for prefix, items in sorted(groups.items()):
        n_seeds = len(items)
        entry: dict[str, Any] = {"n_seeds": n_seeds, "num_parameters": items[0].get("num_parameters", 0)}
        for k in (1, 2, 3, 4):
            accs = [it["final_eval"][f"acc_k{k}"] for it in items if f"acc_k{k}" in it.get("final_eval", {})]
            corrs = sum(int(it["final_eval"].get(f"correct_k{k}", 0)) for it in items)
            tots = sum(int(it["final_eval"].get(f"total_k{k}", 0)) for it in items)
            if accs:
                mean_acc = sum(accs) / len(accs)
                if len(accs) > 1:
                    var_s = sum((a - mean_acc) ** 2 for a in accs) / (len(accs) - 1)
                    seed_se = math.sqrt(var_s / len(accs))
                else:
                    seed_se = 0.0
                binom_se = math.sqrt(max(0.0, mean_acc * (1.0 - mean_acc)) / max(1, tots))
                entry[f"k{k}"] = {
                    "mean": round(mean_acc, 6),
                    "seed_se": round(seed_se, 6),
                    "binom_se": round(binom_se, 6),
                    "reported_se": round(max(seed_se, binom_se), 6),
                    "correct_sum": corrs,
                    "total_sum": tots,
                    "per_seed": [round(a, 5) for a in accs],
                }
        agg[prefix] = entry
    out_agg = base_dir / f"aggregated_summary_{int(time.time())}.json"
    out_latest = base_dir / "aggregated_latest.json"
    txt = json.dumps(agg, indent=2, sort_keys=True)
    out_agg.write_text(txt)
    out_latest.write_text(txt)
    return agg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True, choices=["tier1", "tier2_matrix", "tier2_budget_extrap", "all", "aggregate_only"])
    ap.add_argument("--base_dir", default="runs/p1_production")
    ap.add_argument("--gpus", default="3,4,5,6,7")
    ap.add_argument("--workers_per_gpu", type=int, default=2)
    args = ap.parse_args()

    base_dir = ROOT / args.base_dir
    base_dir.mkdir(parents=True, exist_ok=True)

    if args.suite == "aggregate_only":
        agg = aggregate_suite(base_dir)
        print(f"Aggregated {len(agg)} groups into {base_dir / 'aggregated_latest.json'}")
        return

    gpus = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
    for g in gpus:
        if g not in ALLOWED_GPUS:
            raise ValueError(f"CRITICAL RULE VIOLATION: GPU {g} is NOT in allowed set {ALLOWED_GPUS}!")

    jobs = build_suite_jobs(args.suite, base_dir)
    pending_jobs: list[dict[str, Any]] = []
    skipped = 0
    for j in jobs:
        sj = j["out_dir"] / "summary.json"
        if sj.exists():
            try:
                json.loads(sj.read_text())
                skipped += 1
                continue
            except Exception:
                pass
        pending_jobs.append(j)

    total_todo = len(pending_jobs)
    print(
        f"[Launcher] Suite={args.suite} | Total={len(jobs)} | Skipped(done)={skipped} | "
        f"Queued={total_todo} | GPUs={gpus} | Workers/GPU={args.workers_per_gpu}",
        flush=True,
    )

    lock = threading.Lock()
    active_heavy_on_gpu: dict[int, int] = {g: 0 for g in gpus}
    done_cnt = 0
    fail_cnt = 0
    t0 = time.monotonic()

    def pop_job_for_gpu(gpu_id: int) -> dict[str, Any] | None:
        """Work-stealing pop that avoids placing two heavy (mura / G>=2) jobs on the same GPU when light jobs exist."""
        with lock:
            if not pending_jobs:
                return None
            if active_heavy_on_gpu[gpu_id] > 0:
                for idx, cand in enumerate(pending_jobs):
                    is_heavy = cand.get("variant") == "mura" or cand.get("g", 1) >= 2
                    if not is_heavy:
                        return pending_jobs.pop(idx)
            job = pending_jobs.pop(0)
            if job.get("variant") == "mura" or job.get("g", 1) >= 2:
                active_heavy_on_gpu[gpu_id] += 1
            return job

    def worker(gpu_id: int, slot_id: int) -> None:
        nonlocal done_cnt, fail_cnt
        assert gpu_id in ALLOWED_GPUS
        while True:
            job = pop_job_for_gpu(gpu_id)
            if job is None:
                return
            is_heavy = job.get("variant") == "mura" or job.get("g", 1) >= 2
            jname = job["name"]
            out_dir: Path = job["out_dir"]
            out_dir.mkdir(parents=True, exist_ok=True)
            log_file = out_dir / "run.log"
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
            env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
            jt0 = time.monotonic()
            with lock:
                print(f"[START GPU={gpu_id}.{slot_id}] {jname} (rem={len(pending_jobs)})", flush=True)
            with open(log_file, "w") as lf:
                proc = subprocess.run(job["cmd"], env=env, stdout=lf, stderr=subprocess.STDOUT)
            jdt = time.monotonic() - jt0
            with lock:
                if is_heavy:
                    active_heavy_on_gpu[gpu_id] = max(0, active_heavy_on_gpu[gpu_id] - 1)
                if proc.returncode == 0 and (out_dir / "summary.json").exists():
                    done_cnt += 1
                    sdata = json.loads((out_dir / "summary.json").read_text())["final_eval"]
                    print(
                        f"[DONE  GPU={gpu_id}.{slot_id} {done_cnt}/{total_todo} {jdt:5.1f}s] {jname} | "
                        f"k1={sdata['acc_k1']:.3f} k2={sdata['acc_k2']:.3f} k3={sdata['acc_k3']:.3f} k4={sdata['acc_k4']:.3f}",
                        flush=True,
                    )
                else:
                    fail_cnt += 1
                    print(f"[FAIL  GPU={gpu_id}.{slot_id} rc={proc.returncode}] {jname} -> check {log_file}", flush=True)

    threads = [
        threading.Thread(target=worker, args=(g, s), daemon=True)
        for s in range(max(1, args.workers_per_gpu))
        for g in gpus
    ]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    agg = aggregate_suite(base_dir)
    print(
        f"=== SUITE [{args.suite}] FINISHED in {time.monotonic()-t0:.1f}s | Done={done_cnt} Failed={fail_cnt} Groups={len(agg)} ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
