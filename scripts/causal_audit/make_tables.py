#!/usr/bin/env python
"""Render markdown tables from probe_causal_suite records (per-mode + paired deltas vs reference)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).parent))
from analyze_suite import boot  # noqa: E402


def load(d: Path) -> dict[str, dict[str, dict]]:
    by: dict[str, dict[str, dict]] = {}
    for f in sorted(d.glob("shard*_records.jsonl")):
        for l in open(f):
            r = json.loads(l)
            by.setdefault(r["mode"], {})[r["row_id"]] = r
    return by


def paired(by, a, b, metric, hop=None):
    ids = sorted(set(by[a]) & set(by[b]))
    dc: dict[str, list[float]] = {}
    for i in ids:
        if hop is not None and not (hop[0] <= by[a][i]["hops"] <= hop[1]):
            continue
        dc.setdefault(by[a][i]["cluster_id"], []).append(by[a][i][metric] - by[b][i][metric])
    return boot(dc)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--metric", default="f1")
    ap.add_argument("--ref", default="T1_64")
    ap.add_argument("--extra_pairs", default="")
    ap.add_argument("--hop_bins", default="2-2,3-3,4-4")
    args = ap.parse_args()
    by: dict[str, dict[str, dict]] = {}
    for d in args.dirs:
        for m, rr in load(Path(d)).items():
            by.setdefault(m, {}).update(rr)
    M = args.metric
    bins = [tuple(int(x) for x in b.split("-")) for b in args.hop_bins.split(",")]
    bname = ["k=" + (f"{lo}" if lo == hi else f"{lo}..{hi}") for lo, hi in bins]
    print(f"| mode | n | {M.upper()} | EM | " + " | ".join(bname) + f" | Δ{M.upper()} vs {args.ref} [95% CI] (p) | same-pred vs {args.ref} |")
    print("|---|---:|---:|---:|" + "---:|" * len(bins) + "---|---:|")
    order = sorted(by, key=lambda m: -np.mean([v[M] for v in by[m].values()]))
    for m in order:
        rr = by[m]
        def mean(sel):
            v = [x[M] for x in rr.values() if sel(x)]
            return 100 * float(np.mean(v)) if v else float("nan")
        row = f"| `{m}` | {len(rr)} | {mean(lambda x: True):.2f} | {100*np.mean([x['em'] for x in rr.values()]):.2f} | " \
              + " | ".join(f"{mean(lambda x, lo=lo, hi=hi: lo <= x['hops'] <= hi):.2f}" for lo, hi in bins) + " | "
        if m != args.ref and args.ref in by:
            r = paired(by, m, args.ref, M)
            same = np.mean([by[m][i]["pred"] == by[args.ref][i]["pred"] for i in set(by[m]) & set(by[args.ref])])
            row += f"{r['delta_pp']:+.2f} [{r['ci95_pp'][0]:+.2f}, {r['ci95_pp'][1]:+.2f}] (p={r['p_two_sided']:.3f}) | {same:.3f} |"
        else:
            row += "— | — |"
        print(row)
    if args.extra_pairs:
        print()
        print(f"| paired comparison | n | Δ{M.upper()} [95% CI] | p | " + " | ".join(b + " Δ" for b in bname) + " | same-pred |")
        print("|---|---:|---|---:|" + "---:|" * len(bins) + "---:|")
        for p in args.extra_pairs.split(","):
            a, b = p.split(":")
            if a not in by or b not in by:
                continue
            r = paired(by, a, b, M)
            hk = [paired(by, a, b, M, hop=h) for h in bins]
            same = np.mean([by[a][i]["pred"] == by[b][i]["pred"] for i in set(by[a]) & set(by[b])])
            print(f"| `{a}` − `{b}` | {r['n']} | {r['delta_pp']:+.2f} [{r['ci95_pp'][0]:+.2f}, {r['ci95_pp'][1]:+.2f}] | {r['p_two_sided']:.3f} | "
                  + " | ".join(f"{x['delta_pp']:+.2f} (p={x['p_two_sided']:.2f})" for x in hk) + f" | {same:.3f} |")


if __name__ == "__main__":
    main()
