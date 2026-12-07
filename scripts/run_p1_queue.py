"""Multi-GPU queue dispatcher and summary aggregator for P1 Tier 0/1/2 experiments."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class P1Job:
    """Single P1 training/evaluation job specification."""

    name: str
    args: tuple[str, ...]


def build_tier_jobs(tier: int, r_block: int = 4, b_total_tokens: int = 16) -> list[P1Job]:
    """Build deterministic job list for Tier 0, Tier 1, or Tier 2."""
    jobs: list[P1Job] = []

    if tier == 0:
        for variant in ("dense_1r", "dense_loop"):
            for seed in (42, 43, 44):
                name = f"tier0_{variant}_shuffled_D4_G1_s{seed}"
                jobs.append(
                    P1Job(
                        name=name,
                        args=(
                            "--variant",
                            variant,
                            "--d_out",
                            "4",
                            "--order",
                            "shuffled",
                            "--num_macro_blocks",
                            "1",
                            "--r_block",
                            str(r_block),
                            "--b_total_tokens",
                            str(b_total_tokens),
                            "--warmup_max_steps",
                            "7000",
                            "--anneal_steps",
                            "0",
                            "--sparse_steps",
                            "0",
                            "--seed",
                            str(seed),
                        ),
                    )
                )
        return jobs

    if tier == 1:
        variants = ("M1_oneshot", "M2_locked", "M3_parallel2g", "M4_ours_v12", "M5_headonly")
        for g in (1, 2):
            warmup_steps = "6000" if g == 1 else "7500"
            for variant in variants:
                for seed in (42, 43):
                    name = f"tier1_{variant}_shuffled_D4_G{g}_s{seed}"
                    jobs.append(
                        P1Job(
                            name=name,
                            args=(
                                "--variant",
                                variant,
                                "--d_out",
                                "4",
                                "--order",
                                "shuffled",
                                "--num_macro_blocks",
                                str(g),
                                "--r_block",
                                str(r_block),
                                "--b_total_tokens",
                                str(b_total_tokens),
                                "--warmup_max_steps",
                                warmup_steps,
                                "--seed",
                                str(seed),
                            ),
                        )
                    )
        return jobs

    if tier == 2:
        # 1. Order x Degree grid for M4_ours_v12 vs MuRA (G=2 tests Theorems 3a & 3b)
        for order in ("reverse", "forward", "shuffled"):
            for d_out in (1, 4):
                for variant in ("M4_ours_v12", "mura"):
                    name = f"tier2_{variant}_{order}_D{d_out}_G2_s42"
                    jobs.append(
                        P1Job(
                            name=name,
                            args=(
                                "--variant",
                                variant,
                                "--d_out",
                                str(d_out),
                                "--order",
                                order,
                                "--num_macro_blocks",
                                "2",
                                "--r_block",
                                str(r_block),
                                "--b_total_tokens",
                                str(b_total_tokens),
                                "--seed",
                                "42",
                            ),
                        )
                    )

        # 2. Depth-matched +1 Sparse Layer baseline on Shuffled-D4, G=1
        for seed in (42, 43):
            name = f"tier2_plus1_sparse_layer_shuffled_D4_G1_s{seed}"
            jobs.append(
                P1Job(
                    name=name,
                    args=(
                        "--variant",
                        "M1_oneshot",
                        "--arch_variant",
                        "plus1_sparse_layer",
                        "--d_out",
                        "4",
                        "--order",
                        "shuffled",
                        "--num_macro_blocks",
                        "1",
                        "--r_block",
                        str(r_block),
                        "--b_total_tokens",
                        str(b_total_tokens),
                        "--seed",
                        str(seed),
                    ),
                )
            )

        # 3. Unmasked SWA(w=4) with min_chain_gap=3 robustness check
        for variant in ("dense_1r", "M4_ours_v12"):
            name = f"tier2_{variant}_unmasked_swa_w4_gap3_D4_G1_s42"
            jobs.append(
                P1Job(
                    name=name,
                    args=(
                        "--variant",
                        variant,
                        "--local_mode",
                        "unmasked_swa_w4",
                        "--min_chain_gap",
                        "3",
                        "--d_out",
                        "4",
                        "--order",
                        "shuffled",
                        "--num_macro_blocks",
                        "1",
                        "--r_block",
                        str(r_block),
                        "--b_total_tokens",
                        str(b_total_tokens),
                        "--seed",
                        "42",
                    ),
                )
            )

        # 4. Budget sweep B in {8, 16, 32, 64}
        for b_tok in (8, 16, 32, 64):
            for variant in ("M1_oneshot", "M4_ours_v12"):
                name = f"tier2_{variant}_budgetB{b_tok}_shuffled_D4_G1_s42"
                jobs.append(
                    P1Job(
                        name=name,
                        args=(
                            "--variant",
                            variant,
                            "--d_out",
                            "4",
                            "--order",
                            "shuffled",
                            "--num_macro_blocks",
                            "1",
                            "--r_block",
                            str(r_block),
                            "--b_total_tokens",
                            str(b_tok),
                            "--seed",
                            "42",
                        ),
                    )
                )
        return jobs

    raise ValueError(f"Unsupported tier: {tier} (expected 0, 1, or 2)")


def _is_completed(run_dir: Path) -> bool:
    summary_path = run_dir / "summary.json"
    if not summary_path.exists():
        return False
    try:
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        return isinstance(data, dict) and "metrics" in data and "acc_overall" in data["metrics"]
    except Exception:
        return False


def aggregate_summaries(out_dir: Path, jobs: list[P1Job], tier: int) -> dict[str, Any]:
    """Aggregate completed summary.json files into Markdown and JSON reports."""
    rows: list[dict[str, Any]] = []
    md_lines = [
        f"# P1 Tier {tier} Summary",
        "",
        "| Run | Variant | G | D_out | Order | Budget | Params | acc_overall | k1 | k2 | k3 | k4 | Extrap T3(k3) | Extrap T4(k4) | Wall(s) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]

    for job in jobs:
        summary_path = out_dir / job.name / "summary.json"
        if not summary_path.exists():
            continue
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        m = data.get("metrics", {})
        cfg_model = data.get("config", {}).get("model", {})
        cfg_graph = data.get("config", {}).get("graph", {})
        extrap = data.get("extrapolation", {})
        iso_pr = extrap.get("iso_per_round", extrap)
        t3_k3 = iso_pr.get("T3", {}).get("acc_k3")
        t4_k4 = iso_pr.get("T4", {}).get("acc_k4")

        row = {
            "name": job.name,
            "variant": cfg_model.get("variant"),
            "arch_variant": cfg_model.get("arch_variant"),
            "num_macro_blocks": cfg_model.get("num_macro_blocks"),
            "d_out": cfg_graph.get("d_out"),
            "order": cfg_graph.get("order"),
            "b_total_tokens": cfg_model.get("b_total_tokens"),
            "total_params": data.get("total_params"),
            "metrics": m,
            "extrapolation": extrap,
            "wall_time_sec": data.get("wall_time_sec"),
        }
        rows.append(row)

        t3_str = f"{t3_k3:.3f}" if isinstance(t3_k3, (int, float)) else "-"
        t4_str = f"{t4_k4:.3f}" if isinstance(t4_k4, (int, float)) else "-"
        md_lines.append(
            f"| {job.name} | {row['variant']}({row['arch_variant']}) | {row['num_macro_blocks']} | "
            f"{row['d_out']} | {row['order']} | {row['b_total_tokens']} | {row['total_params']} | "
            f"{m.get('acc_overall', 0.0):.3f} | {m.get('acc_k1', 0.0):.3f} | {m.get('acc_k2', 0.0):.3f} | "
            f"{m.get('acc_k3', 0.0):.3f} | {m.get('acc_k4', 0.0):.3f} | {t3_str} | {t4_str} | "
            f"{row['wall_time_sec']} |"
        )

    md_path = out_dir / f"tier{tier}_summary.md"
    json_path = out_dir / f"tier{tier}_summary.json"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    payload = {"tier": tier, "num_completed": len(rows), "num_total": len(jobs), "runs": rows}
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def run_queue(
    gpus: list[str],
    tier: int,
    out_dir: Path,
    python_exe: str,
    r_block: int = 4,
    b_total_tokens: int = 16,
    extra_args: list[str] | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Dispatch jobs across assigned GPUs (1 worker per GPU) and aggregate results."""
    for g in gpus:
        if g in ("0", "1", "2"):
            raise ValueError(f"Refusing to touch reserved GPU {g} (allowed: 3,4,5,6,7)")

    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = build_tier_jobs(tier, r_block=r_block, b_total_tokens=b_total_tokens)
    pending: list[P1Job] = []
    for job in jobs:
        if _is_completed(out_dir / job.name):
            print(f"[SKIP] {job.name} (summary.json already complete)")
        else:
            pending.append(job)

    print(f"[QUEUE] Tier {tier}: {len(pending)} pending / {len(jobs)} total on GPUs {gpus}")
    if dry_run:
        for job in pending:
            print(f"  [DRY-RUN] {job.name}: {' '.join(job.args)}")
        return {"tier": tier, "pending": [j.name for j in pending], "total": len(jobs)}

    active: dict[str, tuple[P1Job, subprocess.Popen[Any], Any]] = {}
    queue = list(pending)
    failures: list[tuple[str, int]] = []

    try:
        while queue or active:
            # Launch on idle GPUs
            for gpu in gpus:
                if gpu not in active and queue:
                    job = queue.pop(0)
                    run_dir = out_dir / job.name
                    run_dir.mkdir(parents=True, exist_ok=True)
                    log_file = (run_dir / "train.log").open("w", encoding="utf-8")
                    cmd = [
                        python_exe,
                        "-m",
                        "src.p1_synth.train",
                        "--out_dir",
                        str(run_dir),
                        *job.args,
                        *(extra_args or []),
                    ]
                    env = os.environ.copy()
                    env["CUDA_VISIBLE_DEVICES"] = gpu
                    proc = subprocess.Popen(cmd, env=env, stdout=log_file, stderr=subprocess.STDOUT)
                    active[gpu] = (job, proc, log_file)
                    print(f"[START gpu={gpu}] {job.name} (pid={proc.pid})")

            # Poll active workers
            finished_gpus: list[str] = []
            for gpu, (job, proc, log_file) in active.items():
                rc = proc.poll()
                if rc is not None:
                    log_file.close()
                    finished_gpus.append(gpu)
                    if rc == 0:
                        print(f"[DONE gpu={gpu}] {job.name}")
                    else:
                        print(f"[FAIL gpu={gpu} rc={rc}] {job.name} (see {out_dir / job.name / 'train.log'})")
                        failures.append((job.name, rc))

            for gpu in finished_gpus:
                del active[gpu]

            if active:
                time.sleep(2.0)
    except KeyboardInterrupt:
        for _gpu, (_job, proc, log_file) in active.items():
            proc.terminate()
            log_file.close()
        raise

    summary = aggregate_summaries(out_dir, jobs, tier)
    summary["failures"] = failures
    if failures:
        raise RuntimeError(f"{len(failures)} P1 jobs failed: {failures}")
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Multi-GPU P1 experiment queue dispatcher.")
    parser.add_argument("--gpus", type=str, required=True, help="Comma-separated GPU IDs, e.g. 4,5,6,7")
    parser.add_argument("--tier", type=int, required=True, choices=[0, 1, 2])
    parser.add_argument("--out_dir", type=str, default="runs/p1")
    parser.add_argument("--python", type=str, default=sys.executable)
    parser.add_argument("--r_block", type=int, default=4, choices=[1, 4])
    parser.add_argument("--b_total_tokens", type=int, default=16)
    parser.add_argument("--dry_run", action="store_true")
    args, unknown = parser.parse_known_args(argv)

    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    run_queue(
        gpus=gpus,
        tier=args.tier,
        out_dir=Path(args.out_dir),
        python_exe=args.python,
        r_block=args.r_block,
        b_total_tokens=args.b_total_tokens,
        extra_args=unknown,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
