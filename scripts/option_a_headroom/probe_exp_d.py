#!/usr/bin/env python
"""Option A — Exp-D: Cross-Layer Locked-Index Control on MuSiQue-16K (n=800, C=327).

Reuses the exact shared-prefix blind-tail evaluation harness from `runs/opus55_v2_review/probe_causal_suite.py`
and `scripts/probe_loop_query_mechanics.py` (zero edits to `src/` or `runs/m2_natural_*`).

Modes (all inference-only, reversible runtime monkeypatches on LoopAttention._select_topk_blocks):
  INDEP_64             : every FA layer L3..L31 runs independent T1_64 (16 blocks = 64 tok)
  LOCKED_L11_64        : L3,L7 run T1_64; L11 runs T1_64 and L15..L31 are forced to reuse L11's exact 16 blocks
  LOCKED_L11_48_PLUS16 : iso-budget B=64 — L15..L31 inherit L11's top-12 blocks (48 tok) + 4 fresh disjoint blocks (16 tok)
  LOCKED_L11_64_PLUS32 : Opus §5 Exp-D — L15..L31 inherit L11's top-16 blocks (64 tok) + 8 fresh disjoint blocks (32 tok)
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import gc
import json
import os
import sys
import time
import types
from pathlib import Path
from typing import Any, Iterator

import torch
from transformers import AutoTokenizer

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.eval_p20_pilot import (  # noqa: E402
    DEFAULT_MODEL_ID,
    DEFAULT_TAIL_WINDOW,
    _eval_loop_intervention_context,
    collect_repro_metadata,
    load_model_and_geometry,
    paired_cluster_bootstrap,
    resolve_local_base_model_sha,
    score_musique_prediction,
)
from scripts.probe_loop_query_mechanics import (  # noqa: E402
    prefill_shared_prefix_batch,
    run_tail_and_decode_batch_from_prefix,
)
from src.models.prefix_fork import compute_fork_boundary  # noqa: E402
from src.models.qwen35_patch import get_loop_attention_layers  # noqa: E402

LOCK_DONOR_LAYER = 11
LOCK_RECIPIENT_LAYERS = {15, 19, 23, 27, 31}

LOCK_STATE: dict[str, Any] = {
    "mode": None,
    "l11_mask_64": None,
    "l11_mask_48": None,
    "stats": collections.defaultdict(lambda: {"calls": 0, "sel_blocks_sum": 0.0, "shared_l11_sum": 0.0, "jacc_sum": 0.0}),
}


@contextlib.contextmanager
def cross_layer_lock_patch(model: torch.nn.Module) -> Iterator[None]:
    """Reversible instance-level patch on LoopAttention._select_topk_blocks for Exp-D cross-layer lock modes."""
    layers = get_loop_attention_layers(model)
    assert len(layers) > 0, "cross_layer_lock_patch found 0 LoopAttention layers!"
    layer_idxs = {int(m.layer_idx) for m in layers}
    assert LOCK_DONOR_LAYER in layer_idxs, f"Donor layer L{LOCK_DONOR_LAYER} not in {sorted(layer_idxs)}"
    saved = []
    for m in layers:
        orig = m._select_topk_blocks
        saved.append((m, orig))

        def _make(orig_fn: Any, layer_idx: int) -> Any:
            def _wrapped(
                self: Any,
                block_scores: torch.Tensor,
                avail_mask: torch.Tensor,
                budget_tokens: int,
            ) -> torch.Tensor:
                mode = LOCK_STATE["mode"]
                if mode is None:
                    return orig_fn(block_scores, avail_mask, budget_tokens)

                if layer_idx == LOCK_DONOR_LAYER:
                    sel_64 = orig_fn(block_scores, avail_mask, 64)
                    LOCK_STATE["l11_mask_64"] = sel_64
                    if mode == "LOCKED_L11_48_PLUS16":
                        LOCK_STATE["l11_mask_48"] = orig_fn(block_scores, avail_mask, 48)
                    else:
                        LOCK_STATE["l11_mask_48"] = None
                    # Record donor stats on the last query position of each call
                    st = LOCK_STATE["stats"][f"{mode}:L{layer_idx}"]
                    st["calls"] += 1
                    st["sel_blocks_sum"] += float(sel_64[:, :, -1, :].sum(dim=-1).float().mean().item())
                    st["shared_l11_sum"] += float(sel_64[:, :, -1, :].sum(dim=-1).float().mean().item())
                    st["jacc_sum"] += 1.0
                    return sel_64

                if layer_idx not in LOCK_RECIPIENT_LAYERS:
                    return orig_fn(block_scores, avail_mask, budget_tokens)

                l11_64 = LOCK_STATE["l11_mask_64"]
                assert l11_64 is not None, f"L{LOCK_DONOR_LAYER} mask missing before L{layer_idx} under mode={mode}"
                assert l11_64.shape == avail_mask.shape, (
                    f"Shape mismatch L11={tuple(l11_64.shape)} vs L{layer_idx}={tuple(avail_mask.shape)}"
                )
                l11_64_valid = l11_64 & avail_mask

                if mode == "INDEP_64":
                    sel = orig_fn(block_scores, avail_mask, 64)
                elif mode == "LOCKED_L11_64":
                    sel = l11_64_valid
                elif mode == "LOCKED_L11_48_PLUS16":
                    l11_48 = LOCK_STATE["l11_mask_48"]
                    assert l11_48 is not None and l11_48.shape == avail_mask.shape
                    base_48 = l11_48 & avail_mask
                    extra_16 = orig_fn(block_scores, avail_mask & (~base_48), 16)
                    sel = base_48 | extra_16
                elif mode == "LOCKED_L11_64_PLUS32":
                    extra_32 = orig_fn(block_scores, avail_mask & (~l11_64_valid), 32)
                    sel = l11_64_valid | extra_32
                else:
                    raise ValueError(f"Unknown Exp-D mode: {mode}")

                # Track lightweight integrity telemetry (last query position per forward call)
                s_last = sel[:, :, -1, :]
                l_last = l11_64_valid[:, :, -1, :]
                inter = (s_last & l_last).sum(dim=-1).float()
                union = (s_last | l_last).sum(dim=-1).float().clamp_min(1.0)
                st = LOCK_STATE["stats"][f"{mode}:L{layer_idx}"]
                st["calls"] += 1
                st["sel_blocks_sum"] += float(s_last.sum(dim=-1).float().mean().item())
                st["shared_l11_sum"] += float(inter.mean().item())
                st["jacc_sum"] += float((inter / union).mean().item())
                return sel

            return _wrapped

        m._select_topk_blocks = types.MethodType(_make(orig, int(m.layer_idx)), m)  # type: ignore[method-assign]
    try:
        yield
    finally:
        LOCK_STATE["mode"] = None
        LOCK_STATE["l11_mask_64"] = None
        LOCK_STATE["l11_mask_48"] = None
        for m, orig in saved:
            m._select_topk_blocks = orig  # type: ignore[method-assign]


@contextlib.contextmanager
def exp_d_mode_ctx(model: torch.nn.Module, mode: str | None) -> Iterator[None]:
    with _eval_loop_intervention_context(
        model, mode="one_shot_sparse", num_rounds=1, B_total=64, clear_b1_b2=True, clear_round_budgets=True
    ):
        prev = LOCK_STATE["mode"]
        LOCK_STATE["mode"] = mode
        LOCK_STATE["l11_mask_64"] = None
        LOCK_STATE["l11_mask_48"] = None
        try:
            yield
        finally:
            LOCK_STATE["mode"] = prev
            LOCK_STATE["l11_mask_64"] = None
            LOCK_STATE["l11_mask_48"] = None


def build_batches(rows: list[dict[str, Any]], bsz: int) -> list[tuple[int, list[dict[str, Any]]]]:
    by_group: dict[tuple[int, int], list[dict[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        plen = int(r["prompt_len"])
        st = int(compute_fork_boundary([plen], tail_window=DEFAULT_TAIL_WINDOW).s_k[0])
        by_group[(st, plen)].append(r)
    batches: list[tuple[int, list[dict[str, Any]]]] = []
    for key in sorted(by_group):
        grp = by_group[key]
        for i in range(0, len(grp), bsz):
            batches.append((key[0], grp[i : i + bsz]))
    return batches


def merge_and_analyze(out_dir: Path, modes: list[str], seed: int = 42) -> dict[str, Any]:
    recs: list[dict[str, Any]] = []
    for p in sorted(out_dir.glob("shard*_records.jsonl")):
        for line in p.open(encoding="utf-8"):
            if line.strip():
                recs.append(json.loads(line))
    by_mode: dict[str, dict[str, dict[str, Any]]] = collections.defaultdict(dict)
    for r in recs:
        by_mode[r["mode"]][r["row_id"]] = r

    # Merge lock telemetry across shards
    lock_tel: dict[str, dict[str, float]] = {}
    agg_raw: dict[str, dict[str, float]] = collections.defaultdict(lambda: {"calls": 0.0, "sel": 0.0, "sh": 0.0, "jac": 0.0})
    for p in sorted(out_dir.glob("shard*_summary.json")):
        sj = json.loads(p.read_text(encoding="utf-8"))
        for k, v in sj.get("metrics", {}).get("lock_stats", {}).items():
            agg_raw[k]["calls"] += float(v["calls"])
            agg_raw[k]["sel"] += float(v["mean_sel_blocks"]) * float(v["calls"])
            agg_raw[k]["sh"] += float(v["mean_shared_l11_blocks"]) * float(v["calls"])
            agg_raw[k]["jac"] += float(v["mean_jaccard_vs_l11"]) * float(v["calls"])
    for k, v in sorted(agg_raw.items()):
        c = max(v["calls"], 1.0)
        lock_tel[k] = {
            "calls": int(v["calls"]),
            "mean_sel_blocks": round(v["sel"] / c, 3),
            "mean_shared_l11_blocks": round(v["sh"] / c, 3),
            "mean_jaccard_vs_l11": round(v["jac"] / c, 4),
        }

    per_mode: dict[str, Any] = {}
    for m in modes:
        rmap = by_mode.get(m, {})
        items = list(rmap.values())
        n = len(items)
        em = sum(float(x["em"]) for x in items) / max(n, 1)
        f1 = sum(float(x["f1"]) for x in items) / max(n, 1)
        per_hop = {}
        for h in (2, 3, 4):
            hi = [x for x in items if int(x["hops"]) == h]
            per_hop[str(h)] = {
                "n": len(hi),
                "em": round(sum(float(x["em"]) for x in hi) / max(len(hi), 1), 6),
                "f1": round(sum(float(x["f1"]) for x in hi) / max(len(hi), 1), 6),
            }
        per_mode[m] = {
            "n_items": n,
            "n_clusters": len({x["cluster_id"] for x in items}),
            "em": round(em, 6),
            "f1": round(f1, 6),
            "per_hop": per_hop,
        }

    # Pre-registered paired C=327 bootstraps
    pairs = [
        ("INDEP_64_minus_LOCKED_L11_64", "INDEP_64", "LOCKED_L11_64"),
        ("LOCKED_L11_64_PLUS32_minus_INDEP_64", "LOCKED_L11_64_PLUS32", "INDEP_64"),
        ("LOCKED_L11_48_PLUS16_minus_INDEP_64", "LOCKED_L11_48_PLUS16", "INDEP_64"),
        ("LOCKED_L11_64_PLUS32_minus_LOCKED_L11_64", "LOCKED_L11_64_PLUS32", "LOCKED_L11_64"),
        ("LOCKED_L11_48_PLUS16_minus_LOCKED_L11_64", "LOCKED_L11_48_PLUS16", "LOCKED_L11_64"),
    ]
    bootstraps: dict[str, Any] = {}
    for pname, ma, mb in pairs:
        if ma not in by_mode or mb not in by_mode:
            continue
        common = sorted(set(by_mode[ma].keys()) & set(by_mode[mb].keys()))
        if not common:
            continue
        cids = [by_mode[ma][i]["cluster_id"] for i in common]
        bootstraps[pname] = {
            "f1": paired_cluster_bootstrap(
                [float(by_mode[ma][i]["f1"]) for i in common],
                [float(by_mode[mb][i]["f1"]) for i in common],
                cids,
                n_resamples=4000,
                seed=seed,
            ),
            "em": paired_cluster_bootstrap(
                [float(by_mode[ma][i]["em"]) for i in common],
                [float(by_mode[mb][i]["em"]) for i in common],
                cids,
                n_resamples=4000,
                seed=seed,
            ),
            "per_hop_f1": {},
        }
        for h in (2, 3, 4):
            hids = [i for i in common if int(by_mode[ma][i]["hops"]) == h]
            if hids:
                bootstraps[pname]["per_hop_f1"][str(h)] = paired_cluster_bootstrap(
                    [float(by_mode[ma][i]["f1"]) for i in hids],
                    [float(by_mode[mb][i]["f1"]) for i in hids],
                    [by_mode[ma][i]["cluster_id"] for i in hids],
                    n_resamples=4000,
                    seed=seed,
                )

    merged = {
        "per_mode": per_mode,
        "bootstraps": bootstraps,
        "lock_telemetry": lock_tel,
    }
    (out_dir / "summary.json").write_text(json.dumps(merged, indent=2), encoding="utf-8")
    return merged


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--data", default="data/m2_natural_16k_v2/eval/musique_16k_800.jsonl")
    ap.add_argument("--modes", default="INDEP_64,LOCKED_L11_64,LOCKED_L11_48_PLUS16,LOCKED_L11_64_PLUS32")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--shard_idx", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--bsz", type=int, default=8)
    ap.add_argument("--max_new_tokens", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--merge_only", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    if args.merge_only:
        res = merge_and_analyze(out_dir, modes, seed=args.seed)
        print(json.dumps(res["per_mode"], indent=2))
        for k, v in res["bootstraps"].items():
            f1 = v["f1"]
            em = v["em"]
            print(
                f"  {k:40s} (n={f1['n_items']}, C={f1['n_clusters']}): "
                f"ΔF1={f1['delta']*100:+.2f}pp [{f1['ci_low']*100:+.2f},{f1['ci_high']*100:+.2f}] p2={f1['p_value_two_sided']:.4f} | "
                f"ΔEM={em['delta']*100:+.2f}pp p2={em['p_value_two_sided']:.4f}"
            )
        return

    assert args.ckpt, "--ckpt is required unless --merge_only"
    t0 = time.time()
    torch.manual_seed(args.seed)
    device = torch.device("cuda:0")
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    assert vis and all(g.strip() in {"3", "4", "5", "6", "7"} for g in vis.split(",")), f"Unsafe CUDA_VISIBLE_DEVICES={vis}"

    rows = [json.loads(line) for line in open(args.data, encoding="utf-8")]
    batches = build_batches(rows, args.bsz)
    my_batches = [b for i, b in enumerate(batches) if i % args.num_shards == args.shard_idx]

    out_dir.mkdir(parents=True, exist_ok=True)
    rec_path = out_dir / f"shard{args.shard_idx}_records.jsonl"
    done: set[tuple[str, str]] = set()
    if rec_path.is_file():
        for line in open(rec_path, encoding="utf-8"):
            if line.strip():
                d = json.loads(line)
                done.add((d["row_id"], d["mode"]))

    tok = AutoTokenizer.from_pretrained(DEFAULT_MODEL_ID, local_files_only=True)
    eos_ids = {int(tok.eos_token_id)} if tok.eos_token_id is not None else set()
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)

    model, geom = load_model_and_geometry(
        str(Path(args.ckpt).resolve()), device=device, base_model_id=DEFAULT_MODEL_ID, dtype=torch.bfloat16
    )
    model.eval()
    print(
        f"[Exp-D shard {args.shard_idx}] loaded {args.ckpt} arm={geom.get('arm')} step={geom.get('step')} "
        f"in {time.time()-t0:.1f}s; {len(my_batches)} batches",
        flush=True,
    )

    mode_time: dict[str, float] = collections.defaultdict(float)
    n_done = 0
    with cross_layer_lock_patch(model), open(rec_path, "a", encoding="utf-8") as fout:
        for bi, (s_tail, batch) in enumerate(my_batches):
            todo = [m for m in modes if any((str(r["row_id"]), m) not in done for r in batch)]
            if not todo:
                n_done += len(batch)
                continue
            tb = time.time()
            with torch.no_grad(), exp_d_mode_ctx(model, None):
                prefix_cache = prefill_shared_prefix_batch(model, batch, s_tail, device=device)
            mode_time["_prefill"] += time.time() - tb

            for mode in todo:
                tm = time.time()
                with torch.no_grad(), exp_d_mode_ctx(model, mode):
                    gens = run_tail_and_decode_batch_from_prefix(
                        model,
                        batch,
                        s_tail,
                        prefix_cache,
                        None,
                        eos_ids=eos_ids,
                        device=device,
                        max_new_tokens=args.max_new_tokens,
                    )
                mode_time[mode] += time.time() - tm
                for r, g in zip(batch, gens):
                    pred = tok.decode(g, skip_special_tokens=True).strip()
                    em, f1 = score_musique_prediction(pred, str(r["answer"]), list(r.get("answer_aliases", []) or []))
                    rec = {
                        "row_id": str(r["row_id"]),
                        "mode": mode,
                        "hops": int(r["hops"]),
                        "cluster_id": str(r.get("cluster_id") or r["row_id"]),
                        "pred": pred,
                        "em": float(em),
                        "f1": float(f1),
                    }
                    fout.write(json.dumps(rec) + "\n")
                fout.flush()

            del prefix_cache
            torch.cuda.empty_cache()
            n_done += len(batch)
            print(
                f"[Exp-D shard {args.shard_idx}] batch {bi+1}/{len(my_batches)} bsz={len(batch)} "
                f"items_done={n_done} sec={time.time()-tb:.1f} total={time.time()-t0:.0f}s",
                flush=True,
            )

    lock_stats_out = {}
    for k, v in sorted(LOCK_STATE["stats"].items()):
        c = max(int(v["calls"]), 1)
        lock_stats_out[k] = {
            "calls": int(v["calls"]),
            "mean_sel_blocks": round(v["sel_blocks_sum"] / c, 3),
            "mean_shared_l11_blocks": round(v["shared_l11_sum"] / c, 3),
            "mean_jaccard_vs_l11": round(v["jacc_sum"] / c, 4),
        }

    summary = collect_repro_metadata(
        command=sys.argv,
        seed=args.seed,
        wall_time_sec=round(time.time() - t0, 2),
        metrics={
            "shard_idx": args.shard_idx,
            "num_shards": args.num_shards,
            "modes": modes,
            "mode_time_sec": {k: round(v, 1) for k, v in mode_time.items()},
            "n_items": n_done,
            "ckpt": args.ckpt,
            "data": args.data,
            "lock_stats": lock_stats_out,
        },
        base_model_sha=resolve_local_base_model_sha(DEFAULT_MODEL_ID),
        cuda_visible_devices=vis,
    )
    (out_dir / f"shard{args.shard_idx}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Exp-D shard {args.shard_idx}] DONE in {time.time()-t0:.0f}s", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
