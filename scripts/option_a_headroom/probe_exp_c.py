#!/usr/bin/env python
"""Option A — Exp-C: Gold-Paragraph-Only Dense Ceiling on MuSiQue-800 (n=800, C=327).

Evaluates models on `data/exp_c_gold_only/musique_gold_only_800.jsonl` (only the 2–4 supporting gold
paragraphs per item, ~500–1,200 tokens, zero distractors) with exact same greedy decode & alias-aware
EM/F1 scoring as official `eval_p20_pilot.py`, unpadded `bsz=1` (zero left-padding artifacts).

Modes:
  GOLD_DENSE : full causal SDPA dense attention (`mode="dense", num_rounds=1`, zero sparse truncation)
  GOLD_T1_64 : one-shot sparse `B_total=64` (`mode="one_shot_sparse", num_rounds=1`)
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
from src.models.qwen35_patch import get_loop_attention_layers  # noqa: E402


@contextlib.contextmanager
def exp_c_mode_ctx(model: torch.nn.Module, mode: str, has_loop: bool) -> Iterator[None]:
    with contextlib.ExitStack() as st:
        if mode == "GOLD_DENSE":
            if has_loop:
                st.enter_context(_eval_loop_intervention_context(model, mode="dense", num_rounds=1))
            st.enter_context(_dense_sdpa_eval_context(model))
        elif mode == "GOLD_T1_64":
            assert has_loop, "GOLD_T1_64 requires a LoopAttention-patched model"
            st.enter_context(
                _eval_loop_intervention_context(
                    model,
                    mode="one_shot_sparse",
                    num_rounds=1,
                    B_total=64,
                    clear_b1_b2=True,
                    clear_round_budgets=True,
                )
            )
        else:
            raise ValueError(f"Unknown Exp-C mode: {mode}")
        yield


def greedy_generate_unpatched_dense(
    model: torch.nn.Module,
    prompt_ids: list[int],
    *,
    max_new_tokens: int,
    eos_token_ids: set[int],
    device: torch.device,
) -> list[int]:
    ids_t = torch.tensor(prompt_ids, dtype=torch.long, device=device).unsqueeze(0)
    out = model(input_ids=ids_t, use_cache=True, logits_to_keep=1)
    cache = out.past_key_values
    next_tok = int(out.logits[:, -1, :].argmax(dim=-1).item())
    gen: list[int] = []
    for _ in range(max_new_tokens):
        if next_tok in eos_token_ids:
            break
        gen.append(next_tok)
        if len(gen) >= max_new_tokens:
            break
        step_ids = torch.tensor([[next_tok]], dtype=torch.long, device=device)
        out = model(input_ids=step_ids, past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        next_tok = int(out.logits[:, -1, :].argmax(dim=-1).item())
    return gen


def load_ref_16k(ref_path: str | None) -> dict[str, dict[str, float]]:
    if not ref_path or not Path(ref_path).is_file():
        return {}
    out: dict[str, dict[str, float]] = {}
    for line in Path(ref_path).open(encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        rid = str(r["row_id"])
        em = float(r.get("em_open", r.get("em", 0.0)))
        f1 = float(r.get("f1_open", r.get("f1", 0.0)))
        out[rid] = {"em": em, "f1": f1}
    return out


def merge_and_analyze(
    out_dir: Path,
    modes: list[str],
    ref_16k_path: str | None = None,
    ref_16k_label: str = "16K_T1_64",
    seed: int = 42,
) -> dict[str, Any]:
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
            "mean_prompt_len": round(sum(int(x.get("prompt_len", 0)) for x in items) / max(n, 1), 1),
            "em": round(em, 6),
            "f1": round(f1, 6),
            "per_hop": per_hop,
        }

    bootstraps: dict[str, Any] = {}
    if "GOLD_DENSE" in by_mode and "GOLD_T1_64" in by_mode:
        common = sorted(set(by_mode["GOLD_DENSE"]) & set(by_mode["GOLD_T1_64"]))
        cids = [by_mode["GOLD_DENSE"][i]["cluster_id"] for i in common]
        bootstraps["GOLD_DENSE_minus_GOLD_T1_64"] = {
            "f1": paired_cluster_bootstrap(
                [float(by_mode["GOLD_DENSE"][i]["f1"]) for i in common],
                [float(by_mode["GOLD_T1_64"][i]["f1"]) for i in common],
                cids,
                n_resamples=4000,
                seed=seed,
            ),
            "em": paired_cluster_bootstrap(
                [float(by_mode["GOLD_DENSE"][i]["em"]) for i in common],
                [float(by_mode["GOLD_T1_64"][i]["em"]) for i in common],
                cids,
                n_resamples=4000,
                seed=seed,
            ),
        }

    ref_map = load_ref_16k(ref_16k_path)
    if ref_map:
        for m in modes:
            if m not in by_mode:
                continue
            common = sorted(set(by_mode[m]) & set(ref_map))
            if not common:
                continue
            cids = [by_mode[m][i]["cluster_id"] for i in common]
            entry: dict[str, Any] = {
                "ref_path": ref_16k_path,
                "f1": paired_cluster_bootstrap(
                    [float(by_mode[m][i]["f1"]) for i in common],
                    [float(ref_map[i]["f1"]) for i in common],
                    cids,
                    n_resamples=4000,
                    seed=seed,
                ),
                "em": paired_cluster_bootstrap(
                    [float(by_mode[m][i]["em"]) for i in common],
                    [float(ref_map[i]["em"]) for i in common],
                    cids,
                    n_resamples=4000,
                    seed=seed,
                ),
                "per_hop_f1": {},
            }
            for h in (2, 3, 4):
                hids = [i for i in common if int(by_mode[m][i]["hops"]) == h]
                if hids:
                    entry["per_hop_f1"][str(h)] = paired_cluster_bootstrap(
                        [float(by_mode[m][i]["f1"]) for i in hids],
                        [float(ref_map[i]["f1"]) for i in hids],
                        [by_mode[m][i]["cluster_id"] for i in hids],
                        n_resamples=4000,
                        seed=seed,
                    )
            bootstraps[f"{m}_minus_{ref_16k_label}"] = entry

    merged = {"per_mode": per_mode, "bootstraps": bootstraps}
    (out_dir / "summary.json").write_text(json.dumps(merged, indent=2), encoding="utf-8")
    return merged


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--data", default="data/exp_c_gold_only/musique_gold_only_800.jsonl")
    ap.add_argument("--modes", default="GOLD_DENSE,GOLD_T1_64")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--ref_16k_preds", default=None)
    ap.add_argument("--ref_16k_label", default="16K_T1_64")
    ap.add_argument("--shard_idx", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--max_new_tokens", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--merge_only", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    if args.merge_only:
        res = merge_and_analyze(
            out_dir, modes, ref_16k_path=args.ref_16k_preds, ref_16k_label=args.ref_16k_label, seed=args.seed
        )
        print(json.dumps(res["per_mode"], indent=2))
        for k, v in res["bootstraps"].items():
            f1 = v["f1"]
            em = v["em"]
            print(
                f"  {k:36s} (n={f1['n_items']}, C={f1['n_clusters']}): "
                f"{f1['mean_a']*100:.2f}% vs {f1['mean_b']*100:.2f}% | "
                f"ΔF1={f1['delta']*100:+.2f}pp [{f1['ci_low']*100:+.2f},{f1['ci_high']*100:+.2f}] p2={f1['p_value_two_sided']:.4f} | "
                f"ΔEM={em['delta']*100:+.2f}pp"
            )
            for h, hv in v.get("per_hop_f1", {}).items():
                print(f"     k={h} (n={hv['n_items']}, C={hv['n_clusters']}): {hv['mean_a']*100:.2f}% vs {hv['mean_b']*100:.2f}% | ΔF1={hv['delta']*100:+.2f}pp [{hv['ci_low']*100:+.2f},{hv['ci_high']*100:+.2f}]")
        return

    assert args.ckpt, "--ckpt is required unless --merge_only"
    t0 = time.time()
    torch.manual_seed(args.seed)
    device = torch.device("cuda:0")
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    assert vis and all(g.strip() in {"3", "4", "5", "6", "7"} for g in vis.split(",")), f"Unsafe CUDA_VISIBLE_DEVICES={vis}"

    rows = [json.loads(line) for line in open(args.data, encoding="utf-8")]
    my_rows = [r for i, r in enumerate(rows) if i % args.num_shards == args.shard_idx]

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

    ckpt_arg = "base" if args.ckpt == "base" else str(Path(args.ckpt).resolve())
    model, geom = load_model_and_geometry(ckpt_arg, device=device, base_model_id=DEFAULT_MODEL_ID, dtype=torch.bfloat16)
    model.eval()
    has_loop = len(get_loop_attention_layers(model)) > 0
    print(
        f"[Exp-C shard {args.shard_idx}] loaded {args.ckpt} has_loop={has_loop} "
        f"in {time.time()-t0:.1f}s; {len(my_rows)} items, modes={modes}",
        flush=True,
    )

    mode_time: dict[str, float] = collections.defaultdict(float)
    with open(rec_path, "a", encoding="utf-8") as fout:
        for mode in modes:
            tm = time.time()
            with torch.no_grad(), exp_c_mode_ctx(model, mode, has_loop):
                for ri, r in enumerate(my_rows):
                    rid = str(r["row_id"])
                    if (rid, mode) in done:
                        continue
                    plen = int(r["prompt_len"])
                    prompt_ids = list(r["input_ids"][:plen])
                    if has_loop:
                        gen = greedy_generate_blind_tail(
                            model,
                            prompt_ids,
                            max_new_tokens=args.max_new_tokens,
                            eos_token_ids=eos_ids,
                            device=device,
                            tail_window=DEFAULT_TAIL_WINDOW,
                            use_blind_tail_mask=(mode != "GOLD_DENSE"),
                        )
                    else:
                        gen = greedy_generate_unpatched_dense(
                            model,
                            prompt_ids,
                            max_new_tokens=args.max_new_tokens,
                            eos_token_ids=eos_ids,
                            device=device,
                        )
                    pred = tok.decode(gen, skip_special_tokens=True).strip()
                    em, f1 = score_musique_prediction(pred, str(r["answer"]), list(r.get("answer_aliases", []) or []))
                    rec = {
                        "row_id": rid,
                        "mode": mode,
                        "hops": int(r["hops"]),
                        "cluster_id": str(r.get("cluster_id") or rid),
                        "prompt_len": plen,
                        "pred": pred,
                        "em": float(em),
                        "f1": float(f1),
                    }
                    fout.write(json.dumps(rec) + "\n")
                    if (ri + 1) % 40 == 0 or (ri + 1) == len(my_rows):
                        fout.flush()
                        print(f"[Exp-C shard {args.shard_idx}] mode={mode} {ri+1}/{len(my_rows)} elapsed={time.time()-t0:.0f}s", flush=True)
            mode_time[mode] += time.time() - tm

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
            "ckpt": args.ckpt,
            "data": args.data,
        },
        base_model_sha=resolve_local_base_model_sha(DEFAULT_MODEL_ID),
        cuda_visible_devices=vis,
    )
    (out_dir / f"shard{args.shard_idx}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Exp-C shard {args.shard_idx}] DONE in {time.time()-t0:.0f}s", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
