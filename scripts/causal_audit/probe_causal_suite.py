#!/usr/bin/env python
"""Opus 5.5 v2 strategy review: decisive causal / headroom probe on full MuSiQue-800 & Code-200.

Every mode re-uses ONE shared prefix prefill (0..s_tail, one-shot sparse B=64, identical to the official
eval) and only changes how the 1024-token blind tail + greedy decode attends in the 8 full-attention layers.

Modes (all inference-only, zero weight edits; reversible runtime monkeypatches on LoopAttention instances):
  T1_<B>            one-shot top-B (q_1 route, q_1 read)                         [B in {32, 64, 128}]
  DENSE             full causal attention in the tail (unlimited budget reference)
  ORACLE_<B>        T1_<B> but gold hop-answer microblocks (`gold_microblocks`) forced into S (q_1 read)
  NAT_<b1>_<b2>     native T=2 disjoint loop + LSE merge (q_2 reads S_2)
  DEC_<b1>_<b2>     decoupled: q_2 routes S_2, single exact softmax with q_1 over F u S_1 u S_2
  *_ZO1             bridge sees zero o_1 (ablation='parallel_2g'): q_2 = f(u_0) only -> parallel 2-query routing
  *_SHUF            bridge sees o_1 rolled across the batch (another item's o_1, same position): breaks content
  DEC_IDENT_32_32   decoupled with B_q zeroed & lambda_q=1 (q_2 == q_1) -> must equal T1_64 exactly (sanity)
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
    load_model_and_geometry,
    resolve_local_base_model_sha,
    score_musique_prediction,
    score_vt_prediction,
)
from scripts.probe_loop_query_mechanics import (  # noqa: E402
    decoupled_readout_context,
    prefill_shared_prefix_batch,
    run_tail_and_decode_batch_from_prefix,
)
from src.models.prefix_fork import compute_fork_boundary  # noqa: E402
from src.models.qwen35_patch import get_loop_attention_layers  # noqa: E402

ORACLE_STATE: dict[str, Any] = {"active": False, "bonus": None}


@contextlib.contextmanager
def oracle_score_patch(model: torch.nn.Module) -> Iterator[None]:
    """Add a +1e4 bonus to gold microblock scores whenever ORACLE_STATE['active'] (instance-level, reversible)."""
    saved = []
    for m in get_loop_attention_layers(model):
        orig = m._compute_exact_qk_block_scores
        saved.append((m, orig))

        def _make(orig_fn: Any) -> Any:
            def _wrapped(self: Any, q_t: torch.Tensor, k: torch.Tensor, *a: Any, **kw: Any) -> torch.Tensor:
                s = orig_fn(q_t, k, *a, **kw)
                if ORACLE_STATE["active"] and ORACLE_STATE["bonus"] is not None:
                    nb = s.shape[-1]
                    bonus = ORACLE_STATE["bonus"][:, :nb].to(device=s.device, dtype=s.dtype)
                    if bonus.shape[0] == s.shape[0]:
                        s = s + bonus[:, None, None, :]
                return s

            return _wrapped

        m._compute_exact_qk_block_scores = types.MethodType(_make(orig), m)  # type: ignore[method-assign]
    try:
        yield
    finally:
        for m, orig in saved:
            m._compute_exact_qk_block_scores = orig  # type: ignore[method-assign]


@contextlib.contextmanager
def ablation_ctx(model: torch.nn.Module, ablation: str) -> Iterator[None]:
    layers = get_loop_attention_layers(model)
    saved = [(m, m.ablation) for m in layers]
    for m in layers:
        m.ablation = ablation
    try:
        yield
    finally:
        for m, a in saved:
            m.ablation = a


@contextlib.contextmanager
def shuffled_o1_ctx(model: torch.nn.Module) -> Iterator[None]:
    """Bridge sees o_1 of ANOTHER batch item (roll by 1 along batch) at the same position."""
    saved = []
    for m in get_loop_attention_layers(model):
        orig = m._compute_bridge_latent
        saved.append((m, orig))

        def _make(orig_fn: Any) -> Any:
            def _wrapped(self: Any, o_acc: torch.Tensor, u_0: torch.Tensor) -> torch.Tensor:
                if o_acc.shape[0] > 1:
                    o_acc = o_acc.roll(1, dims=0)
                return orig_fn(o_acc, u_0)

            return _wrapped

        m._compute_bridge_latent = types.MethodType(_make(orig), m)  # type: ignore[method-assign]
    try:
        yield
    finally:
        for m, orig in saved:
            m._compute_bridge_latent = orig  # type: ignore[method-assign]


@contextlib.contextmanager
def mode_ctx(model: torch.nn.Module, mode: str) -> Iterator[None]:
    with contextlib.ExitStack() as st:
        if mode.startswith("T1_"):
            b = int(mode.split("_")[1])
            st.enter_context(
                _eval_loop_intervention_context(
                    model, mode="one_shot_sparse", num_rounds=1, B_total=b, clear_b1_b2=True, clear_round_budgets=True
                )
            )
        elif mode.startswith("ORACLE_"):
            b = int(mode.split("_")[1])
            st.enter_context(
                _eval_loop_intervention_context(
                    model, mode="one_shot_sparse", num_rounds=1, B_total=b, clear_b1_b2=True, clear_round_budgets=True
                )
            )
            ORACLE_STATE["active"] = True
            st.callback(lambda: ORACLE_STATE.__setitem__("active", False))
        elif mode == "DENSE":
            st.enter_context(_eval_loop_intervention_context(model, mode="dense", num_rounds=1))
            st.enter_context(_dense_sdpa_eval_context(model))
        elif mode.startswith("NAT_") or mode.startswith("DEC_"):
            toks = mode.split("_")
            ident = "IDENT" in toks
            nums = [int(t) for t in toks if t.isdigit()]
            b1, b2 = nums[0], nums[1]
            st.enter_context(
                _eval_loop_intervention_context(
                    model,
                    mode="disjoint_loop_sparse",
                    num_rounds=2,
                    B_total=b1 + b2,
                    B_1=b1,
                    B_2=b2,
                    clear_round_budgets=True,
                    zero_bridge_out=ident,
                    reset_lambda_q_to_one=ident,
                )
            )
            if toks[0] == "DEC":
                st.enter_context(decoupled_readout_context(model))
            if "ZO1" in toks:
                st.enter_context(ablation_ctx(model, "parallel_2g"))
            if "SHUF" in toks:
                st.enter_context(shuffled_o1_ctx(model))
        else:
            raise ValueError(mode)
        yield


def build_batches(rows: list[dict[str, Any]], bsz: int) -> list[tuple[int, list[dict[str, Any]]]]:
    by_group: dict[tuple[int, int], list[dict[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        plen = int(r["prompt_len"])
        st = int(compute_fork_boundary([plen], tail_window=DEFAULT_TAIL_WINDOW).s_k[0])
        by_group[(st, plen)].append(r)
    batches: list[tuple[int, list[dict[str, Any]]]] = []
    for key in sorted(by_group):
        grp = by_group[key]
        chunks = [grp[i : i + bsz] for i in range(0, len(grp), bsz)]
        if len(chunks) >= 2 and len(chunks[-1]) == 1:  # avoid singleton batches (SHUF needs bsz>=2)
            chunks[-2] = chunks[-2] + chunks[-1]
            chunks = chunks[:-1]
        for c in chunks:
            batches.append((key[0], c))
    return batches


def score_row(task: str, pred: str, row: dict[str, Any]) -> dict[str, float]:
    gold = str(row["answer"])
    aliases = list(row.get("answer_aliases", []) or [])
    em, f1 = score_musique_prediction(pred, gold, aliases)
    out = {"em": float(em), "f1": float(f1)}
    if task == "code":
        exact = score_vt_prediction(pred, gold) or any(score_vt_prediction(pred, a) for a in aliases)
        out["correct"] = float(int(exact or (em >= 0.5)))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--task", choices=["musique", "code"], default="musique")
    ap.add_argument("--modes", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--shard_idx", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--bsz", type=int, default=8)
    ap.add_argument("--max_batches", type=int, default=None)
    ap.add_argument("--max_new_tokens", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(args.seed)
    device = torch.device("cuda:0")
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    assert vis and all(g.strip() in {"3", "4", "5", "6", "7"} for g in vis.split(",")), f"Unsafe CUDA_VISIBLE_DEVICES={vis}"
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    max_new = args.max_new_tokens or (32 if args.task == "musique" else 12)

    rows = [json.loads(line) for line in open(args.data, encoding="utf-8")]
    batches = build_batches(rows, args.bsz)
    my_batches = [b for i, b in enumerate(batches) if i % args.num_shards == args.shard_idx]
    if args.max_batches is not None:
        my_batches = my_batches[: args.max_batches]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rec_path = out_dir / f"shard{args.shard_idx}_records.jsonl"
    done: set[tuple[str, str]] = set()
    if rec_path.is_file():
        for line in open(rec_path, encoding="utf-8"):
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
    print(f"[shard {args.shard_idx}] loaded {args.ckpt} arm={geom.get('arm')} step={geom.get('step')} "
          f"bridge_input={geom.get('loop_config', {}).get('bridge_input')} in {time.time()-t0:.1f}s; "
          f"{len(my_batches)} batches", flush=True)

    mode_time: dict[str, float] = collections.defaultdict(float)
    n_done = 0
    with oracle_score_patch(model), open(rec_path, "a", encoding="utf-8") as fout:
        for bi, (s_tail, batch) in enumerate(my_batches):
            todo = [m for m in modes if any((str(r["row_id"]), m) not in done for r in batch)]
            if not todo:
                n_done += len(batch)
                continue
            tb = time.time()
            # oracle bonus tensor (gold hop-answer microblocks)
            nb_max = (int(batch[0]["prompt_len"]) + max_new + 64) // 4 + 8
            bonus = torch.zeros((len(batch), nb_max), dtype=torch.float32, device=device)
            for i, r in enumerate(batch):
                gb = [int(b) for b in r.get("gold_microblocks", []) if 0 <= int(b) < nb_max]
                if gb:
                    bonus[i, gb] = 1e4
            ORACLE_STATE["bonus"] = bonus

            with torch.no_grad():
                with mode_ctx(model, "T1_64"):
                    prefix_cache = prefill_shared_prefix_batch(model, batch, s_tail, device=device)
            mode_time["_prefill"] += time.time() - tb
            for mode in todo:
                if mode.endswith("SHUF") and len(batch) < 2:
                    continue
                tm = time.time()
                with torch.no_grad(), mode_ctx(model, mode):
                    gens = run_tail_and_decode_batch_from_prefix(
                        model, batch, s_tail, prefix_cache, None, eos_ids=eos_ids, device=device, max_new_tokens=max_new
                    )
                mode_time[mode] += time.time() - tm
                for r, g in zip(batch, gens):
                    pred = tok.decode(g, skip_special_tokens=True).strip()
                    rec = {
                        "row_id": str(r["row_id"]),
                        "mode": mode,
                        "hops": int(r["hops"]),
                        "cluster_id": str(r.get("cluster_id") or r["row_id"]),
                        "pred": pred,
                        **score_row(args.task, pred, r),
                    }
                    fout.write(json.dumps(rec) + "\n")
                fout.flush()
            del prefix_cache
            torch.cuda.empty_cache()
            n_done += len(batch)
            print(f"[shard {args.shard_idx}] batch {bi+1}/{len(my_batches)} bsz={len(batch)} items_done={n_done} "
                  f"batch_sec={time.time()-tb:.1f} total={time.time()-t0:.0f}s", flush=True)

    summary = collect_repro_metadata(
        command=sys.argv,
        seed=args.seed,
        wall_time_sec=round(time.time() - t0, 2),
        metrics={"shard_idx": args.shard_idx, "num_shards": args.num_shards, "modes": modes,
                 "mode_time_sec": {k: round(v, 1) for k, v in mode_time.items()}, "n_items": n_done,
                 "ckpt": args.ckpt, "task": args.task},
        base_model_sha=resolve_local_base_model_sha(DEFAULT_MODEL_ID),
        cuda_visible_devices=vis,
    )
    (out_dir / f"shard{args.shard_idx}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[shard {args.shard_idx}] DONE in {time.time()-t0:.0f}s; mode_time={dict(mode_time)}", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
