#!/usr/bin/env python
"""Option A — Exp-A: 64K Arena Headroom Census (MuSiQue-64K n=400 C=221, 2Wiki-64K n=200, HotpotQA-64K n=200).

Zero-training headroom gate:
  - Sparse modes share ONE 64K prefix prefill (`T1_64`, chunked `prefill_chunk_size=1024`) per item (`bsz=1`
    for exact per-item `ORACLE_PARA` budget & low peak VRAM) and evaluate the 1024-token blind tail + greedy decode:
      T1_0, T1_64, T1_128, T1_256
      ORACLE_64   : T1_64 with +1e4 score bonus on `gold_microblocks`
      ORACLE_256  : T1_256 with +1e4 score bonus on `gold_microblocks`
      ORACLE_PARA : T1_{max(256, len(gold_para_microblocks)*4)} with +1e4 score bonus on `gold_para_microblocks`
  - `DENSE`: TRUE 64K full causal SDPA attention across BOTH prefix AND tail (zero sparse truncation anywhere!).
  - Reversible instance-level `chunk_q=256` wrapper on `_masked_attention_with_lse` (bit-exact row-wise Q-tiling)
    keeps 64K sparse VRAM < 25 GiB even on H200.

Pre-registered Exp-A Gate:
  `T1_64 - T1_0 >= +10 pp` AND (`ORACLE_256` or `ORACLE_PARA` or `DENSE`) `- T1_64 >= +8 pp`.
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
    _dense_sdpa_eval_context,
    _eval_loop_intervention_context,
    collect_repro_metadata,
    greedy_generate_blind_tail,
    load_model_and_geometry,
    paired_cluster_bootstrap,
    resolve_local_base_model_sha,
    score_musique_prediction,
)
from scripts.probe_loop_query_mechanics import (  # noqa: E402
    prefill_shared_prefix_batch,
    run_tail_and_decode_batch_from_prefix,
)
from src.models.loop_attention import LoopAttentionConfig  # noqa: E402
from src.models.prefix_fork import compute_fork_boundary  # noqa: E402
from src.models.qwen35_patch import get_loop_attention_layers  # noqa: E402

ORACLE_STATE: dict[str, Any] = {"active": False, "bonus": None}


@contextlib.contextmanager
def exp_a_patches(model: torch.nn.Module, q_chunk: int = 256) -> Iterator[None]:
    """Reversible instance-level patches: (1) oracle block bonus, (2) bit-exact Q-tiling for 64K masked attn."""
    layers = get_loop_attention_layers(model)
    saved_score = []
    saved_attn = []
    for m in layers:
        orig_sc = m._compute_exact_qk_block_scores
        saved_score.append((m, orig_sc))

        def _make_sc(orig_fn: Any) -> Any:
            def _wrapped(self: Any, q_t: torch.Tensor, k: torch.Tensor, *a: Any, **kw: Any) -> torch.Tensor:
                s = orig_fn(q_t, k, *a, **kw)
                if ORACLE_STATE["active"] and ORACLE_STATE["bonus"] is not None:
                    nb = s.shape[-1]
                    bonus = ORACLE_STATE["bonus"][:, :nb].to(device=s.device, dtype=s.dtype)
                    if bonus.shape[0] == s.shape[0]:
                        s = s + bonus[:, None, None, :]
                return s

            return _wrapped

        m._compute_exact_qk_block_scores = types.MethodType(_make_sc(orig_sc), m)  # type: ignore[method-assign]

        orig_at = m._masked_attention_with_lse
        saved_attn.append((m, orig_at))

        def _make_at(orig_fn: Any) -> Any:
            def _wrapped(
                self: Any,
                q: torch.Tensor,
                k: torch.Tensor,
                v: torch.Tensor,
                valid_mask: torch.Tensor,
                external_additive_mask: torch.Tensor | None = None,
            ) -> tuple[torch.Tensor, torch.Tensor]:
                nq = q.shape[2]
                nk = k.shape[2]
                if nq <= q_chunk or nk <= 16384:
                    return orig_fn(q, k, v, valid_mask, external_additive_mask)
                outs = []
                lses = []
                for start in range(0, nq, q_chunk):
                    end = min(start + q_chunk, nq)
                    q_sub = q[:, :, start:end, :]
                    vm_sub = valid_mask[:, :, start:end, :] if valid_mask.shape[2] > 1 else valid_mask
                    em_sub = None
                    if external_additive_mask is not None:
                        em_sub = (
                            external_additive_mask[:, :, start:end, :]
                            if external_additive_mask.shape[2] > 1
                            else external_additive_mask
                        )
                    o_sub, l_sub = orig_fn(q_sub, k, v, vm_sub, em_sub)
                    outs.append(o_sub)
                    lses.append(l_sub)
                return torch.cat(outs, dim=1), torch.cat(lses, dim=1)

            return _wrapped

        m._masked_attention_with_lse = types.MethodType(_make_at(orig_at), m)  # type: ignore[method-assign]
    try:
        yield
    finally:
        ORACLE_STATE["active"] = False
        ORACLE_STATE["bonus"] = None
        for m, orig in saved_score:
            m._compute_exact_qk_block_scores = orig  # type: ignore[method-assign]
        for m, orig in saved_attn:
            m._masked_attention_with_lse = orig  # type: ignore[method-assign]


@contextlib.contextmanager
def exp_a_mode_ctx(model: torch.nn.Module, mode: str, *, para_budget: int = 256) -> Iterator[None]:
    with contextlib.ExitStack() as st:
        if mode.startswith("T1_"):
            b = int(mode.split("_")[1])
            st.enter_context(
                _eval_loop_intervention_context(
                    model, mode="one_shot_sparse", num_rounds=1, B_total=b, clear_b1_b2=True, clear_round_budgets=True
                )
            )
        elif mode in ("ORACLE_64", "ORACLE_256"):
            b = int(mode.split("_")[1])
            st.enter_context(
                _eval_loop_intervention_context(
                    model, mode="one_shot_sparse", num_rounds=1, B_total=b, clear_b1_b2=True, clear_round_budgets=True
                )
            )
            ORACLE_STATE["active"] = True
            st.callback(lambda: ORACLE_STATE.__setitem__("active", False))
        elif mode == "ORACLE_PARA":
            b = max(256, int(para_budget))
            b = ((b + 3) // 4) * 4
            st.enter_context(
                _eval_loop_intervention_context(
                    model, mode="one_shot_sparse", num_rounds=1, B_total=b, clear_b1_b2=True, clear_round_budgets=True
                )
            )
            ORACLE_STATE["active"] = True
            st.callback(lambda: ORACLE_STATE.__setitem__("active", False))
        elif mode == "DENSE":
            if len(get_loop_attention_layers(model)) > 0:
                st.enter_context(_eval_loop_intervention_context(model, mode="dense", num_rounds=1))
            st.enter_context(_dense_sdpa_eval_context(model))
        else:
            raise ValueError(f"Unknown Exp-A mode: {mode}")
        yield


def _extract_answers(row: dict[str, Any]) -> tuple[str, list[str]]:
    if "answer" in row and row["answer"] is not None:
        gold = str(row["answer"])
        aliases = list(row.get("answer_aliases", []) or [])
        return gold, aliases
    ans_list = list(row.get("answers", []) or [])
    if ans_list:
        return str(ans_list[0]), [str(x) for x in ans_list[1:]]
    return "", []


def _extract_prompt_ids(row: dict[str, Any], tok: Any) -> list[int]:
    if "input_ids" in row and row["input_ids"]:
        plen = int(row.get("prompt_len", len(row["input_ids"])))
        return list(row["input_ids"][:plen])
    assert "prompt" in row, "Row must have either input_ids or prompt"
    return list(tok.encode(str(row["prompt"]), add_special_tokens=False))


def merge_and_analyze(out_dir: Path, modes: list[str], seed: int = 42) -> dict[str, Any]:
    recs: list[dict[str, Any]] = []
    for p in sorted(out_dir.glob("shard*_records.jsonl")):
        for line in p.open(encoding="utf-8"):
            if line.strip():
                recs.append(json.loads(line))
    by_mode: dict[str, dict[str, dict[str, Any]]] = collections.defaultdict(dict)
    for r in recs:
        by_mode[r["mode"]][r["row_id"]] = r

    per_mode: dict[str, Any] = {}
    for m in modes:
        items = list(by_mode.get(m, {}).values())
        n = len(items)
        em = sum(float(x["em"]) for x in items) / max(n, 1)
        f1 = sum(float(x["f1"]) for x in items) / max(n, 1)
        per_hop = {}
        hops_present = sorted({int(x["hops"]) for x in items if x.get("hops") is not None and int(x["hops"]) > 0})
        for h in hops_present:
            hi = [x for x in items if int(x.get("hops", 0)) == h]
            per_hop[str(h)] = {
                "n": len(hi),
                "em": round(sum(float(x["em"]) for x in hi) / max(len(hi), 1), 6),
                "f1": round(sum(float(x["f1"]) for x in hi) / max(len(hi), 1), 6),
            }
        has_gb_items = [x for x in items if int(x.get("n_gold_microblocks", 0)) > 0]
        per_mode[m] = {
            "n_items": n,
            "n_clusters": len({x["cluster_id"] for x in items}),
            "mean_prompt_len": round(sum(int(x.get("prompt_len", 0)) for x in items) / max(n, 1), 1),
            "em": round(em, 6),
            "f1": round(f1, 6),
            "per_hop": per_hop,
            "n_with_gold_microblocks": len(has_gb_items),
            "f1_with_gold_microblocks": round(
                sum(float(x["f1"]) for x in has_gb_items) / max(len(has_gb_items), 1), 6
            )
            if has_gb_items
            else None,
        }

    pairs = [
        ("T1_64_minus_T1_0", "T1_64", "T1_0"),
        ("T1_128_minus_T1_64", "T1_128", "T1_64"),
        ("T1_256_minus_T1_64", "T1_256", "T1_64"),
        ("ORACLE_64_minus_T1_64", "ORACLE_64", "T1_64"),
        ("ORACLE_256_minus_T1_64", "ORACLE_256", "T1_64"),
        ("ORACLE_PARA_minus_T1_64", "ORACLE_PARA", "T1_64"),
        ("DENSE_minus_T1_64", "DENSE", "T1_64"),
        ("DENSE_minus_T1_0", "DENSE", "T1_0"),
    ]
    bootstraps: dict[str, Any] = {}
    for pname, ma, mb in pairs:
        if ma not in by_mode or mb not in by_mode:
            continue
        common = sorted(set(by_mode[ma]) & set(by_mode[mb]))
        if not common:
            continue
        cids = [by_mode[ma][i]["cluster_id"] for i in common]
        entry: dict[str, Any] = {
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
        }
        # For ORACLE_256 on 2Wiki/Hotpot where some items may have empty gold_microblocks, also compute non-empty slice
        if "ORACLE_" in pname:
            non_empty = [i for i in common if int(by_mode[ma][i].get("n_gold_microblocks", 0)) > 0]
            if 0 < len(non_empty) < len(common):
                entry["f1_non_empty_gold"] = paired_cluster_bootstrap(
                    [float(by_mode[ma][i]["f1"]) for i in non_empty],
                    [float(by_mode[mb][i]["f1"]) for i in non_empty],
                    [by_mode[ma][i]["cluster_id"] for i in non_empty],
                    n_resamples=4000,
                    seed=seed,
                )
        bootstraps[pname] = entry

    # Pre-registered Exp-A Gate evaluation:
    # T1_64 - T1_0 >= +10 pp AND max(ORACLE_256, ORACLE_PARA, DENSE) - T1_64 >= +8 pp
    fa_delta = bootstraps.get("T1_64_minus_T1_0", {}).get("f1", {}).get("delta")
    headroom_cands = {
        k: bootstraps[k]["f1"]["delta"]
        for k in ("ORACLE_256_minus_T1_64", "ORACLE_PARA_minus_T1_64", "DENSE_minus_T1_64")
        if k in bootstraps
    }
    best_hr_key = max(headroom_cands, key=headroom_cands.get) if headroom_cands else None
    best_hr_val = headroom_cands[best_hr_key] if best_hr_key else None
    gate = {
        "fa_retrieval_delta_f1": round(fa_delta, 6) if fa_delta is not None else None,
        "fa_retrieval_passes_ge_10pp": bool(fa_delta is not None and fa_delta >= 0.10),
        "headroom_deltas_f1": {k: round(v, 6) for k, v in headroom_cands.items()},
        "best_headroom_key": best_hr_key,
        "best_headroom_delta_f1": round(best_hr_val, 6) if best_hr_val is not None else None,
        "headroom_passes_ge_8pp": bool(best_hr_val is not None and best_hr_val >= 0.08),
        "exp_a_gate_passes": bool(
            fa_delta is not None and fa_delta >= 0.10 and best_hr_val is not None and best_hr_val >= 0.08
        ),
    }

    merged = {"per_mode": per_mode, "bootstraps": bootstraps, "exp_a_gate": gate}
    (out_dir / "summary.json").write_text(json.dumps(merged, indent=2), encoding="utf-8")
    return merged


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--data", default=None)
    ap.add_argument("--modes", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--shard_idx", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--prefix_bsz", type=int, default=4)
    ap.add_argument("--prefill_chunk_size", type=int, default=2048)
    ap.add_argument("--dense_prefill_chunk_size", type=int, default=2048)
    ap.add_argument("--max_items", type=int, default=None)
    ap.add_argument("--max_new_tokens", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--merge_only", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    if args.merge_only:
        res = merge_and_analyze(out_dir, modes, seed=args.seed)
        print(json.dumps(res["per_mode"], indent=2))
        print("GATE:", json.dumps(res["exp_a_gate"], indent=2))
        for k, v in res["bootstraps"].items():
            f1 = v["f1"]
            print(
                f"  {k:28s} (n={f1['n_items']}, C={f1['n_clusters']}): "
                f"{f1['mean_a']*100:.2f}% vs {f1['mean_b']*100:.2f}% | "
                f"ΔF1={f1['delta']*100:+.2f}pp [{f1['ci_low']*100:+.2f},{f1['ci_high']*100:+.2f}] p2={f1['p_value_two_sided']:.4f}"
            )
            if "f1_non_empty_gold" in v:
                ne = v["f1_non_empty_gold"]
                print(
                    f"     non-empty gold (n={ne['n_items']}, C={ne['n_clusters']}): "
                    f"{ne['mean_a']*100:.2f}% vs {ne['mean_b']*100:.2f}% | ΔF1={ne['delta']*100:+.2f}pp p2={ne['p_value_two_sided']:.4f}"
                )
        return

    assert args.ckpt and args.data, "--ckpt and --data required unless --merge_only"
    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)
    device = torch.device("cuda:0")
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    assert vis and all(g.strip() in {"3", "4", "5", "6", "7"} for g in vis.split(",")), f"Unsafe CUDA_VISIBLE_DEVICES={vis}"

    rows = [json.loads(line) for line in open(args.data, encoding="utf-8")]
    # Group by exact `s_tail` (zero padding in shared prefix prefill) and shard batches evenly across GPUs
    by_st: dict[int, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        plen = int(r.get("prompt_len", len(r.get("input_ids", []))))
        st = int(compute_fork_boundary([plen], tail_window=DEFAULT_TAIL_WINDOW).s_k[0])
        by_st[st].append(r)
    all_batches: list[tuple[int, list[dict[str, Any]]]] = []
    pbsz = max(1, int(args.prefix_bsz))
    for st in sorted(by_st):
        grp = by_st[st]
        for i in range(0, len(grp), pbsz):
            all_batches.append((st, grp[i : i + pbsz]))
    my_batches = [b for i, b in enumerate(all_batches) if i % args.num_shards == args.shard_idx]
    if args.max_items is not None:
        trimmed: list[tuple[int, list[dict[str, Any]]]] = []
        rem = int(args.max_items)
        for st, grp in my_batches:
            if rem <= 0:
                break
            trimmed.append((st, grp[:rem]))
            rem -= len(grp[:rem])
        my_batches = trimmed
    my_rows = [r for _, grp in my_batches for r in grp]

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

    override_cfg = None
    if args.ckpt == "base":
        override_cfg = {
            "mode": "one_shot_sparse",
            "num_rounds": 1,
            "B_total": 64,
            "r_block": 4,
            "n_sink": 4,
            "w_local": 64,
            "router_type": "exact_qk",
            "exact_qk_agg": "prob_max",
        }
    ckpt_arg = "base" if args.ckpt == "base" else str(Path(args.ckpt).resolve())
    model, geom = load_model_and_geometry(
        ckpt_arg,
        device=device,
        base_model_id=DEFAULT_MODEL_ID,
        dtype=torch.bfloat16,
        override_loop_config=override_cfg,
    )
    model.eval()
    print(
        f"[Exp-A shard {args.shard_idx}] loaded {args.ckpt} arm={geom.get('arm')} step={geom.get('step')} "
        f"in {time.time()-t0:.1f}s; {len(my_rows)} items, modes={modes}",
        flush=True,
    )

    sparse_modes = [m for m in modes if m != "DENSE"]
    run_dense = "DENSE" in modes
    mode_time: dict[str, float] = collections.defaultdict(float)
    peak_mem_gb = 0.0
    items_done = 0

    with exp_a_patches(model, q_chunk=256), open(rec_path, "a", encoding="utf-8") as fout:
        for bi, (s_tail, batch) in enumerate(my_batches):
            t_batch = time.time()
            # Prepare work rows for the batch
            work_rows = []
            metas = []
            for r in batch:
                rid = str(r["row_id"])
                prompt_ids = _extract_prompt_ids(r, tok)
                plen = len(prompt_ids)
                rw = dict(r)
                rw["input_ids"] = prompt_ids
                rw["prompt_len"] = plen
                gold, aliases = _extract_answers(r)
                gb_list = [int(b) for b in r.get("gold_microblocks", []) if int(b) >= 0]
                gp_list = [int(b) for b in r.get("gold_para_microblocks", []) if int(b) >= 0]
                todo_sp = [m for m in sparse_modes if (rid, m) not in done]
                todo_dn = run_dense and ((rid, "DENSE") not in done)
                work_rows.append(rw)
                metas.append((rid, plen, gold, aliases, int(r.get("hops", 0) or 0), str(r.get("cluster_id") or rid), gb_list, gp_list, todo_sp, todo_dn))

            # 1. Batched exact zero-padding shared T1_64 prefix prefill (`0..s_tail`) for items needing sparse modes
            sp_indices = [idx for idx, mt in enumerate(metas) if mt[8]]
            if sp_indices:
                sp_work_rows = [work_rows[idx] for idx in sp_indices]
                tb = time.time()
                with torch.no_grad(), exp_a_mode_ctx(model, "T1_64"):
                    prefix_cache = prefill_shared_prefix_batch(
                        model, sp_work_rows, s_tail, device=device, prefill_chunk_size=args.prefill_chunk_size
                    )
                mode_time["_prefill_sparse"] += time.time() - tb

                for local_i, orig_idx in enumerate(sp_indices):
                    rw = work_rows[orig_idx]
                    rid, plen, gold, aliases, hops_val, cid, gb_list, gp_list, todo_sp, _ = metas[orig_idx]
                    nb_max = (plen + args.max_new_tokens + 64) // 4 + 8
                    bonus_gold = torch.zeros((1, nb_max), dtype=torch.float32, device=device)
                    gb_valid = [b for b in gb_list if b < nb_max]
                    if gb_valid:
                        bonus_gold[0, gb_valid] = 1e4
                    bonus_para = torch.zeros((1, nb_max), dtype=torch.float32, device=device)
                    gp_valid = [b for b in gp_list if b < nb_max]
                    if gp_valid:
                        bonus_para[0, gp_valid] = 1e4
                    para_budget = max(256, len(gp_valid) * 4)

                    for mode in todo_sp:
                        tm = time.time()
                        ORACLE_STATE["bonus"] = bonus_para if mode == "ORACLE_PARA" else bonus_gold
                        with torch.no_grad(), exp_a_mode_ctx(model, mode, para_budget=para_budget):
                            gens = run_tail_and_decode_batch_from_prefix(
                                model,
                                sp_work_rows,
                                s_tail,
                                prefix_cache,
                                None,
                                eos_ids=eos_ids,
                                device=device,
                                max_new_tokens=args.max_new_tokens,
                                subset_indices=[local_i],
                            )
                        mode_time[mode] += time.time() - tm
                        pred = tok.decode(gens[0], skip_special_tokens=True).strip()
                        em, f1 = score_musique_prediction(pred, gold, aliases)
                        rec = {
                            "row_id": rid,
                            "mode": mode,
                            "hops": hops_val,
                            "cluster_id": cid,
                            "prompt_len": plen,
                            "n_gold_microblocks": len(gb_valid),
                            "n_gold_para_microblocks": len(gp_valid),
                            "para_budget": para_budget if mode == "ORACLE_PARA" else None,
                            "pred": pred,
                            "em": float(em),
                            "f1": float(f1),
                        }
                        fout.write(json.dumps(rec) + "\n")
                    fout.flush()
                    del bonus_gold, bonus_para
                del prefix_cache
                torch.cuda.empty_cache()

            # 2. TRUE 64K full DENSE (zero sparse truncation in BOTH prefix AND tail!)
            for orig_idx, mt in enumerate(metas):
                rid, plen, gold, aliases, hops_val, cid, gb_list, gp_list, _, todo_dn = mt
                if not todo_dn:
                    continue
                tm = time.time()
                with torch.no_grad(), exp_a_mode_ctx(model, "DENSE"):
                    gen = greedy_generate_blind_tail(
                        model,
                        work_rows[orig_idx]["input_ids"],
                        max_new_tokens=args.max_new_tokens,
                        eos_token_ids=eos_ids,
                        device=device,
                        tail_window=DEFAULT_TAIL_WINDOW,
                        prefill_chunk_size=args.dense_prefill_chunk_size,
                        use_blind_tail_mask=False,
                    )
                mode_time["DENSE"] += time.time() - tm
                pred = tok.decode(gen, skip_special_tokens=True).strip()
                em, f1 = score_musique_prediction(pred, gold, aliases)
                rec = {
                    "row_id": rid,
                    "mode": "DENSE",
                    "hops": hops_val,
                    "cluster_id": cid,
                    "prompt_len": plen,
                    "n_gold_microblocks": len(gb_list),
                    "n_gold_para_microblocks": len(gp_list),
                    "para_budget": None,
                    "pred": pred,
                    "em": float(em),
                    "f1": float(f1),
                }
                fout.write(json.dumps(rec) + "\n")
                fout.flush()
                torch.cuda.empty_cache()

            items_done += len(batch)
            cur_mem = torch.cuda.max_memory_allocated(device) / (1024**3)
            peak_mem_gb = max(peak_mem_gb, cur_mem)
            print(
                f"[Exp-A shard {args.shard_idx}] batch {bi+1}/{len(my_batches)} bsz={len(batch)} items={items_done}/{len(my_rows)} "
                f"s_tail={s_tail} sec={time.time()-t_batch:.1f} peak_mem={peak_mem_gb:.2f}GiB total={time.time()-t0:.0f}s",
                flush=True,
            )

    summary = collect_repro_metadata(
        command=sys.argv,
        seed=args.seed,
        wall_time_sec=round(time.time() - t0, 2),
        metrics={
            "shard_idx": args.shard_idx,
            "num_shards": args.num_shards,
            "modes": modes,
            "mode_time_sec": {k: round(v, 1) for k, v in mode_time.items()},
            "n_items": len(my_rows),
            "peak_mem_gib": round(peak_mem_gb, 2),
            "ckpt": args.ckpt,
            "data": args.data,
        },
        base_model_sha=resolve_local_base_model_sha(DEFAULT_MODEL_ID),
        cuda_visible_devices=vis,
    )
    (out_dir / f"shard{args.shard_idx}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Exp-A shard {args.shard_idx}] DONE in {time.time()-t0:.0f}s peak_mem={peak_mem_gb:.2f}GiB", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
