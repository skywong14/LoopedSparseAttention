#!/usr/bin/env python
"""CPU-only paired cluster-bootstrap analysis of EXISTING v2 prediction files (no GPU)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
R = _REPO_ROOT / "runs/m2_natural_v2_suite"
OUT = _REPO_ROOT / "runs/opus55_v2_review/existing_preds_analysis.json"


def load(p: Path) -> dict[str, dict]:
    return {d["row_id"]: d for d in (json.loads(l) for l in open(p))}


def paired_cluster_boot(a: dict, b: dict, key: str = "f1_open", n_res: int = 4000, seed: int = 0) -> dict:
    ids = sorted(set(a) & set(b))
    clusters: dict[str, list[float]] = {}
    for i in ids:
        clusters.setdefault(a[i].get("cluster_id", i), []).append(float(a[i][key]) - float(b[i][key]))
    cl = list(clusters.values())
    sums = np.array([sum(c) for c in cl])
    cnts = np.array([len(c) for c in cl])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(cl), size=(n_res, len(cl)))
    boots = sums[idx].sum(1) / cnts[idx].sum(1)
    delta = sums.sum() / cnts.sum()
    p2 = 2 * min((boots <= 0).mean(), (boots >= 0).mean())
    same = np.mean([a[i].get("pred_open") == b[i].get("pred_open") for i in ids])
    return {
        "n": len(ids), "clusters": len(cl),
        "mean_a": round(100 * np.mean([a[i][key] for i in ids]), 2),
        "mean_b": round(100 * np.mean([b[i][key] for i in ids]), 2),
        "delta_pp": round(100 * delta, 2),
        "ci95_pp": [round(100 * np.quantile(boots, 0.025), 2), round(100 * np.quantile(boots, 0.975), 2)],
        "p_two_sided": round(float(min(1.0, p2)), 4),
        "identical_pred_frac": round(float(same), 4),
    }


def main() -> None:
    res: dict[str, dict] = {}
    arms = {
        "base": R / "base_eval",
        "M2-a": R / "M2-a_B64_seed42/eval_step_240",
        "M2-d_acc": R / "M2-d_acc_B64_seed42/eval_step_180",
        "M2-d_rem": R / "M2-d_rem_B64_seed42/eval_step_180",
    }
    P = {k: {} for k in arms}
    for k, d in arms.items():
        for name in ["musique_16k_800_preds", "musique_16k_B128_preds", "musique_loop_off_preds",
                     "musique_16k_B128_loop_off_preds", "musique_identity_preds"]:
            f = d / f"{name}.jsonl"
            if f.is_file():
                P[k][name] = load(f)
    # 1. Does doubling the remote budget help a one-round model? (B128 vs B64 on the matched 400)
    res["base_T1_B128_minus_B64"] = paired_cluster_boot(P["base"]["musique_16k_B128_preds"], P["base"]["musique_16k_800_preds"])
    res["M2a_T1_B128_minus_B64"] = paired_cluster_boot(P["M2-a"]["musique_16k_B128_preds"], P["M2-a"]["musique_16k_800_preds"])
    for arm in ["M2-d_acc", "M2-d_rem"]:
        res[f"{arm}_loopoff_B128_minus_B64"] = paired_cluster_boot(P[arm]["musique_16k_B128_loop_off_preds"], P[arm]["musique_loop_off_preds"])
        res[f"{arm}_T2_B128_minus_T1_B64"] = paired_cluster_boot(P[arm]["musique_16k_B128_preds"], P[arm]["musique_loop_off_preds"])
        res[f"{arm}_T2_B128_minus_T1_B128"] = paired_cluster_boot(P[arm]["musique_16k_B128_preds"], P[arm]["musique_16k_B128_loop_off_preds"])
        res[f"{arm}_T2_B64_minus_T1_B64"] = paired_cluster_boot(P[arm]["musique_16k_800_preds"], P[arm]["musique_loop_off_preds"])
        res[f"{arm}_T1_B64_minus_M2a_T1_B64"] = paired_cluster_boot(P[arm]["musique_loop_off_preds"], P["M2-a"]["musique_16k_800_preds"])
    # by-hop deltas for the headline loop effect
    for arm in ["M2-d_acc"]:
        for k in (2, 3, 4):
            a = {i: v for i, v in P[arm]["musique_16k_800_preds"].items() if int(v["hops"]) == k}
            b = {i: v for i, v in P[arm]["musique_loop_off_preds"].items() if int(v["hops"]) == k}
            res[f"{arm}_T2_minus_T1_B64_k{k}"] = paired_cluster_boot(a, b)
    OUT.write_text(json.dumps(res, indent=2))
    for k, v in res.items():
        print(f"{k:42s} n={v['n']:4d} a={v['mean_a']:6.2f} b={v['mean_b']:6.2f} d={v['delta_pp']:+6.2f} "
              f"CI={v['ci95_pp']} p={v['p_two_sided']:.4f} same_pred={v['identical_pred_frac']:.3f}")


if __name__ == "__main__":
    sys.exit(main())
