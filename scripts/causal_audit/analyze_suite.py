#!/usr/bin/env python
"""Aggregate probe_causal_suite shard records -> per-mode table + paired cluster bootstraps + repro summary."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT))


def boot(diffs_by_cluster: dict[str, list[float]], n_res: int = 4000, seed: int = 0) -> dict:
    cl = list(diffs_by_cluster.values())
    sums = np.array([sum(c) for c in cl])
    cnts = np.array([len(c) for c in cl])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(cl), size=(n_res, len(cl)))
    b = sums[idx].sum(1) / cnts[idx].sum(1)
    d = sums.sum() / cnts.sum()
    p2 = min(1.0, 2 * min((b <= 0).mean(), (b >= 0).mean()))
    return {"delta_pp": round(100 * d, 2), "ci95_pp": [round(100 * float(np.quantile(b, 0.025)), 2), round(100 * float(np.quantile(b, 0.975)), 2)],
            "p_two_sided": round(float(p2), 4), "n": int(cnts.sum()), "clusters": len(cl)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--metric", default="f1")
    ap.add_argument("--pairs", default="")
    args = ap.parse_args()
    d = Path(args.dir)
    recs = []
    for f in sorted(d.glob("shard*_records.jsonl")):
        recs += [json.loads(l) for l in open(f)]
    by_mode: dict[str, dict[str, dict]] = {}
    for r in recs:
        by_mode.setdefault(r["mode"], {})[r["row_id"]] = r
    metric = args.metric
    table = {}
    for m, rr in by_mode.items():
        vals = [v[metric] for v in rr.values()]
        row = {"n": len(vals), metric: round(100 * float(np.mean(vals)), 2), "em": round(100 * float(np.mean([v["em"] for v in rr.values()])), 2)}
        for k in (2, 3, 4):
            sub = [v[metric] for v in rr.values() if v["hops"] == k]
            if sub:
                row[f"k{k}"] = round(100 * float(np.mean(sub)), 2)
        table[m] = row
    pairs = [p.split(":") for p in args.pairs.split(",") if ":" in p]
    comps = {}
    for a, b in pairs:
        if a not in by_mode or b not in by_mode:
            continue
        ids = sorted(set(by_mode[a]) & set(by_mode[b]))
        dc: dict[str, list[float]] = {}
        for i in ids:
            dc.setdefault(by_mode[a][i]["cluster_id"], []).append(by_mode[a][i][metric] - by_mode[b][i][metric])
        res = boot(dc)
        res["identical_pred_frac"] = round(float(np.mean([by_mode[a][i]["pred"] == by_mode[b][i]["pred"] for i in ids])), 4)
        for k in (2, 3, 4):
            dk: dict[str, list[float]] = {}
            for i in ids:
                if by_mode[a][i]["hops"] == k:
                    dk.setdefault(by_mode[a][i]["cluster_id"], []).append(by_mode[a][i][metric] - by_mode[b][i][metric])
            if dk:
                rk = boot(dk)
                res[f"k{k}"] = {"delta_pp": rk["delta_pp"], "ci95_pp": rk["ci95_pp"], "p": rk["p_two_sided"], "n": rk["n"]}
        comps[f"{a} - {b}"] = res
    print(f"{'mode':18s} {'n':>4s} {metric:>7s} {'em':>7s} {'k2':>7s} {'k3':>7s} {'k4':>7s}")
    for m, row in sorted(table.items(), key=lambda kv: -kv[1][metric]):
        print(f"{m:18s} {row['n']:4d} {row[metric]:7.2f} {row['em']:7.2f} {row.get('k2', float('nan')):7.2f} {row.get('k3', float('nan')):7.2f} {row.get('k4', float('nan')):7.2f}")
    print()
    for k, v in comps.items():
        hops = " ".join(f"k{h}={v[f'k{h}']['delta_pp']:+.2f}(p={v[f'k{h}']['p']:.3f})" for h in (2, 3, 4) if f"k{h}" in v)
        print(f"{k:34s} n={v['n']:4d} d={v['delta_pp']:+6.2f} CI={v['ci95_pp']} p={v['p_two_sided']:.4f} same={v['identical_pred_frac']:.3f} | {hops}")
    shard_sums = [json.loads(f.read_text()) for f in sorted(d.glob("shard*_summary.json"))]
    from scripts.eval_p20_pilot import collect_repro_metadata  # noqa: E402

    summary = collect_repro_metadata(
        command=sys.argv, seed=42, wall_time_sec=float(sum(s.get("wall_time_sec", 0) for s in shard_sums)),
        metrics={"metric": metric, "per_mode": table, "paired_cluster_bootstrap": comps,
                 "n_records": len(recs), "shard_wall_time_sec": [s.get("wall_time_sec") for s in shard_sums],
                 "mode_time_sec": [s.get("metrics", {}).get("mode_time_sec") for s in shard_sums]},
        cuda_visible_devices=",".join(sorted({s.get("cuda_visible_devices", "") for s in shard_sums})),
    )
    (d / "summary.json").write_text(json.dumps(summary, indent=2))
    with open(d / "metrics.jsonl", "w") as f:
        for m, row in table.items():
            f.write(json.dumps({"type": "per_mode", "mode": m, **row, "ts": time.time()}) + "\n")
        for k, v in comps.items():
            f.write(json.dumps({"type": "paired", "comparison": k, **v, "ts": time.time()}) + "\n")


if __name__ == "__main__":
    main()
