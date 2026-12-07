"""Post-Wave-2 Causal & Mechanism Diagnostics for Gate P2-0 Wave 1 (`#72` / `#73`).

Implements all three `@opus-verifier` (#71/#73) & `@coordinator` (#72) diagnostics across allowed
GPUs `{3,4,5,6,7}` (strictly forbidding GPUs `0, 1, 2`), writing a single machine-readable report
`runs/p20_pilot/wave1_causal_diagnostics.json` with all 14 `CLAUDE.md` §4 reproducibility fields:

1. **Diagnostic A — Causal Inference-Time Loop Proof** on `P2-0a_seed42` & `P2-0a_seed43` (`ckpt_step_240`):
   Evaluates the EXACT SAME checkpoint weights on `vt_final_800.jsonl` (stratified by `k=2..4`,
   `k=5..8`, `CLEAN_ALL`, `POLLUTED`, `CLEAN_ALL k=5..8`, etc.) under 7 inference-time modes:
   - `(i)    t2_normal`: normal `T=2 (256+256)` disjoint loop
   - `(ii)   t2_bq_zero`: `T=2 (256+256)` with `bridge_Bq = 0` (isolates value-conditioned rerouting)
   - `(ii-b) t2_partition_identity`: `T=2 (256+256)` with `bridge_Bq = 0`, `lambda_q = 1`, `merge_bias = 0`
     (exact partition identity `T=2 === one-shot Top-512` on the identical `T=2` execution path)
   - `(iii)  t1_oneshot_512`: `T=1` `one_shot_sparse` (`B_total=512`, kills inference-time looping)
   - `(iv)   t3_iso_256_128_128`: `T=3` iso-budget `(256, 128, 128)` (on `--t3_t4_max_items`, default 200)
   - `(v-a)  t3_const_256x3`: `T=3` const-round `(256, 256, 256)` (on `--t3_t4_max_items`, default 200)
   - `(v-b)  t4_const_256x4`: `T=4` zero-shot `(256, 256, 256, 256)` (on `--t3_t4_max_items`, default 200)
   Reports per-seed & seed-averaged paired cluster bootstrap (`4,000` resamples, `cluster_id = haystack_doc_id`)
   for `Delta(i - ii)`, `Delta(i - ii-b)`, `Delta(i - iii)`, `Delta(ii-b - iii)`, and `T=3/T=4` vs `(i)`.
   **Pre-registered causal readout (`#73`)**: `Delta(i - ii-b)` on `CLEAN_ALL k=5..8`.

2. **Diagnostic B — True Held-Out Non-Tiled `IdxKL` Probe** on `idxkl_smoke_seed42/ckpt_step_200`:
   - `(a)` Held-out `16K` in-distribution `eval/vt_final_800.jsonl` (`n=16`) & `eval/musique_16k_256.jsonl` (`n=8`)
     rows (NEVER tiled, NEVER training rows).
   - `(b)` True non-tiled, book-disjoint `128K` (`131,072`-tok) contexts built by concatenating unseen
     `PG19 val` books (`n=4`).
   - Reports unambiguous `rho_1`, `rho_2` (teacher `prob_max` mass recall), `top64_overlap_1`, `top64_overlap_2`
     (`|S_t^tea & S_t^stu| / |S_t^tea|`), `teacher_student_jaccard_1/2`, AND R1-vs-R2 unmasked
     `Jaccard(S_1, S_2_unmasked)` (for both student and teacher) + disjoint sanity check `|S_1 & S_2_disjoint| == 0`.
   - `(c)` End-to-end `vt_final` (`n=200`) accuracy comparing `router_type="indexer"` vs `router_type="exact_qk"`
     on `idxkl_smoke_seed42/ckpt_step_200` with paired cluster bootstrap.

3. **Diagnostic C — `MuSiQue-16K` Dense Upper Bound + Gold-Microblock Retrieval Recall**:
   - Evaluates `P2-0a_seed42`, `P2-0d_seed42` (`ckpt_step_240`), and `base` (`Qwen/Qwen3.5-4B`) on
     `musique_16k_256.jsonl` under **Dense full-attention (`mode="dense", num_rounds=1`)** vs **Sparse (`B=512`)**.
   - Records per-layer (`L3..L31`) actual `gold_microblocks` and `gold_hop_microblocks` retrieval recall
     for `P2-0a` (`S_1` vs `S_1 U S_2`, plus Round-2 marginal new-hop recall!) vs `P2-0d` (`S_1`) and `base` (`S_1`).
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import json
import math
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.eval_p20_pilot import (
    DEFAULT_MODEL_ID,
    DEFAULT_PREFILL_CHUNK,
    DEFAULT_TAIL_WINDOW,
    PY_BIN,
    _align_item_scores,
    _iter_exact_length_batches,
    _read_jsonl,
    _shard_rows,
    _write_jsonl,
    assert_cuda_env_allowed,
    collect_repro_metadata,
    greedy_generate_batched_exact,
    load_model_and_geometry,
    paired_cluster_bootstrap,
    parse_and_validate_gpus,
    query_allowed_gpu_info,
    resolve_local_base_model_sha,
    score_musique_prediction,
    score_vt_prediction,
)
from src.models.loop_attention import LoopAttention, apply_partial_rope_single, build_partition_masks
from src.models.prefix_fork import PrefixForkLayer, _resolve_text_model_parts, compute_fork_boundary
from src.models.qwen35_patch import get_loop_attention_layers

PG19_POOL_CHUNKS_DIR = Path(
    os.environ.get(
        "LOOPATTN_PG19_POOL_DIR",
        str(_REPO_ROOT.parent / "htree-m3-pretrain-data" / "artifacts" / "raw" / "opensource_pg19_pool_20260811" / "chunks"),
    )
)
PG19_TEST_PARQUET = _REPO_ROOT / "data" / "pg19" / "data" / "test-00000-of-00001-29a571947c0b5ccc.parquet"

_RECORD_FACT_RE = re.compile(r"Record:\s*(\S+)\s*\[(\w+)\]\s*=>\s*([^\s.;]+)")
_A1_FACT_RE = re.compile(r"The\s+(\w+)\s+of\s+(\S+)\s+is\s+([^\s.;]+)\.")
_SPECIAL_MARKER_RE = re.compile(r"<\|[^|\n]{1,40}\|>")

# ==============================================================================
# Inference-Time Intervention Spec & Context Manager (Diagnostic A / B / C)
# ==============================================================================


@dataclass(frozen=True)
class LoopInterventionSpec:
    """Reversible inference-time intervention over all patched `LoopAttention` layers."""

    name: str
    description: str
    mode: str | None = None
    num_rounds: int | None = None
    B_total: int | None = None
    B_1: int | None = None
    B_2: int | None = None
    clear_b1_b2: bool = False
    round_budgets: tuple[int, ...] | None = None
    clear_round_budgets: bool = False
    router_type: str | None = None
    zero_bridge_out: bool = False
    reset_lambda_q_to_one: bool = False
    reset_merge_bias_to_zero: bool = False


DIAG_A_MODES: dict[str, LoopInterventionSpec] = {
    "t2_normal": LoopInterventionSpec(
        name="t2_normal",
        description="(i) Unmodified T=2 (256+256) disjoint loop",
    ),
    "t2_bq_zero": LoopInterventionSpec(
        name="t2_bq_zero",
        description="(ii) T=2 (256+256) with bridge_Bq=0 (keeps trained lambda_q & merge_bias)",
        zero_bridge_out=True,
    ),
    "t2_partition_identity": LoopInterventionSpec(
        name="t2_partition_identity",
        description="(ii-b) T=2 (256+256) with bridge_Bq=0, lambda_q=1, merge_bias=0 (exact partition identity === Top-512)",
        zero_bridge_out=True,
        reset_lambda_q_to_one=True,
        reset_merge_bias_to_zero=True,
    ),
    "t1_oneshot_512": LoopInterventionSpec(
        name="t1_oneshot_512",
        description="(iii) T=1 one_shot_sparse (B_total=512, kills inference-time looping completely)",
        mode="one_shot_sparse",
        num_rounds=1,
        B_total=512,
        clear_b1_b2=True,
        clear_round_budgets=True,
    ),
    "t3_iso_256_128_128": LoopInterventionSpec(
        name="t3_iso_256_128_128",
        description="(iv) T=3 iso-budget (256, 128, 128) disjoint loop",
        mode="disjoint_loop_sparse",
        num_rounds=3,
        B_total=512,
        round_budgets=(256, 128, 128),
    ),
    "t3_const_256x3": LoopInterventionSpec(
        name="t3_const_256x3",
        description="(v-a) T=3 const-round (256, 256, 256) disjoint loop (prefix stays B_total=512)",
        mode="disjoint_loop_sparse",
        num_rounds=3,
        B_total=512,
        round_budgets=(256, 256, 256),
    ),
    "t4_const_256x4": LoopInterventionSpec(
        name="t4_const_256x4",
        description="(v-b) T=4 zero-shot const-round (256, 256, 256, 256) disjoint loop (prefix stays B_total=512)",
        mode="disjoint_loop_sparse",
        num_rounds=4,
        B_total=512,
        round_budgets=(256, 256, 256, 256),
    ),
}

CORE_DIAG_A_MODE_ORDER: tuple[str, ...] = (
    "t2_normal",
    "t2_bq_zero",
    "t2_partition_identity",
    "t1_oneshot_512",
)
EXTRAP_DIAG_A_MODE_ORDER: tuple[str, ...] = (
    "t3_iso_256_128_128",
    "t3_const_256x3",
    "t4_const_256x4",
)
ALL_DIAG_A_MODE_ORDER: tuple[str, ...] = CORE_DIAG_A_MODE_ORDER + EXTRAP_DIAG_A_MODE_ORDER


@contextlib.contextmanager
def loop_intervention_context(model: nn.Module, spec: LoopInterventionSpec) -> Iterator[None]:
    """Temporarily apply a `LoopInterventionSpec` to every `LoopAttention` module and restore bit-for-bit on exit."""
    layers = get_loop_attention_layers(model)
    saved: list[dict[str, Any]] = []
    with torch.no_grad():
        for m in layers:
            snap: dict[str, Any] = {
                "module": m,
                "mode": m.mode,
                "num_rounds": m.num_rounds,
                "B_total": m.B_total,
                "B_1": m.B_1,
                "B_2": m.B_2,
                "round_budgets": m.round_budgets,
                "router_type": m.router_type,
                "tensors": [],
            }
            if spec.mode is not None:
                m.mode = spec.mode  # type: ignore[assignment]
            if spec.num_rounds is not None:
                m.num_rounds = int(spec.num_rounds)
            if spec.B_total is not None:
                m.B_total = int(spec.B_total)
            if spec.clear_b1_b2:
                m.B_1 = None
                m.B_2 = None
            else:
                if spec.B_1 is not None:
                    m.B_1 = int(spec.B_1)
                if spec.B_2 is not None:
                    m.B_2 = int(spec.B_2)
            if spec.clear_round_budgets:
                m.round_budgets = None
            elif spec.round_budgets is not None:
                m.round_budgets = tuple(int(x) for x in spec.round_budgets)
            if spec.router_type is not None:
                m.router_type = spec.router_type  # type: ignore[assignment]

            if spec.zero_bridge_out:
                for attr in ("bridge_Bq", "bridge_P"):
                    mod_lin = getattr(m, attr, None)
                    if mod_lin is not None and hasattr(mod_lin, "weight"):
                        snap["tensors"].append((mod_lin.weight, mod_lin.weight.detach().clone()))
                        mod_lin.weight.zero_()
                for attr in ("bridge_Bq_extra", "bridge_P_extra"):
                    mod_list = getattr(m, attr, None)
                    if mod_list is not None:
                        for sub in mod_list:
                            snap["tensors"].append((sub.weight, sub.weight.detach().clone()))
                            sub.weight.zero_()
            if spec.reset_lambda_q_to_one:
                snap["tensors"].append((m.lambda_q, m.lambda_q.detach().clone()))
                m.lambda_q.fill_(1.0)
            if spec.reset_merge_bias_to_zero:
                snap["tensors"].append((m.merge_bias, m.merge_bias.detach().clone()))
                m.merge_bias.zero_()
            saved.append(snap)

    try:
        yield
    finally:
        with torch.no_grad():
            for snap in saved:
                m = snap["module"]
                m.mode = snap["mode"]
                m.num_rounds = snap["num_rounds"]
                m.B_total = snap["B_total"]
                m.B_1 = snap["B_1"]
                m.B_2 = snap["B_2"]
                m.round_budgets = snap["round_budgets"]
                m.router_type = snap["router_type"]
                for param, orig in snap["tensors"]:
                    param.copy_(orig)


# ==============================================================================
# Exact VT Decoy-Topology Stratification (`CLEAN_ALL` / `POLLUTED` / `CLEAN_LAST2`)
# ==============================================================================


def classify_vt_row_topology(row: dict[str, Any], decoded_prompt: str) -> dict[str, Any]:
    """Classify one `vt_final_800` (or `vt_in_template_400`) row into exact `#62/#69/#71` decoy slices.

    Counts extending competitor decoys off every intermediate gold chain node `e_0 .. e_{k-1}`:
    - `tot_ext == 0` -> `CLEAN_ALL` (matches `#62/#69/#71`: `270/800`, `192/685` `k>=3`, `96/456` `k=5..8`)
    - `tot_ext > 0`  -> `POLLUTED`  (`493/685` `k>=3`)
    - `last2_ext == 0` -> `CLEAN_LAST2`
    """
    facts = _RECORD_FACT_RE.findall(decoded_prompt)
    if not facts:
        # Fallback for A1/vt_in_template syntax: "The {rel} of {u} is {v}."
        a1_facts = _A1_FACT_RE.findall(decoded_prompt)
        facts = [(u, rel, v) for rel, u, v in a1_facts]

    adj: dict[str, list[tuple[str, str]]] = {}
    for u, rel, v in facts:
        adj.setdefault(u, []).append((rel, v))

    chain: list[str] = list(row["chain_entities"])
    rels: list[str] = list(row["relations"])
    ext_per_hop: list[int] = []
    for h_i, gold_rel in enumerate(rels):
        u = chain[h_i]
        gold_next = chain[h_i + 1]
        ext_cnt = 0
        for rel, v in adj.get(u, ()):
            if rel == gold_rel and v == gold_next:
                continue
            if v in adj:
                ext_cnt += 1
        ext_per_hop.append(ext_cnt)

    tot_ext = int(sum(ext_per_hop))
    last2_ext = int(sum(ext_per_hop[-2:]))
    return {
        "row_id": str(row["row_id"]),
        "hops": int(row["hops"]),
        "cluster_id": str(row.get("cluster_id") or row.get("haystack_doc_id") or row["row_id"]),
        "num_facts_parsed": len(facts),
        "ext_per_hop": ext_per_hop,
        "tot_ext": tot_ext,
        "last2_ext": last2_ext,
        "is_clean_all": tot_ext == 0,
        "is_polluted": tot_ext > 0,
        "is_clean_last2": last2_ext == 0,
    }


def build_vt_topology_map(rows: Sequence[dict[str, Any]], tok: Any) -> dict[str, dict[str, Any]]:
    """Decode prompts once via `batch_decode` and return `{row_id: topology_meta}`."""
    prompts = [r["input_ids"][: int(r["prompt_len"])] for r in rows]
    decoded = tok.batch_decode(prompts, skip_special_tokens=False)
    return {str(r["row_id"]): classify_vt_row_topology(r, txt) for r, txt in zip(rows, decoded)}


VT_SLICE_FILTERS: dict[str, Callable[[dict[str, Any]], bool]] = {
    "all": lambda m: True,
    "k_ge_3": lambda m: int(m["hops"]) >= 3,
    "k_2_to_4": lambda m: 2 <= int(m["hops"]) <= 4,
    "k_5_to_8": lambda m: 5 <= int(m["hops"]) <= 8,
    "clean_all": lambda m: bool(m["is_clean_all"]),
    "clean_all_k_ge_3": lambda m: bool(m["is_clean_all"]) and int(m["hops"]) >= 3,
    "clean_all_k_5_to_8": lambda m: bool(m["is_clean_all"]) and int(m["hops"]) >= 5,
    "polluted_all": lambda m: bool(m["is_polluted"]),
    "polluted_k_ge_3": lambda m: bool(m["is_polluted"]) and int(m["hops"]) >= 3,
    "polluted_k_5_to_8": lambda m: bool(m["is_polluted"]) and int(m["hops"]) >= 5,
    "clean_last2_k_ge_3": lambda m: bool(m["is_clean_last2"]) and int(m["hops"]) >= 3,
}


def summarize_vt_preds_by_slice(
    preds: Sequence[dict[str, Any]],
    topo_map: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Compute accuracy across all canonical hop & decoy-topology slices plus per-hop breakdown."""
    slices_out: dict[str, dict[str, Any]] = {}
    for sname, fn in VT_SLICE_FILTERS.items():
        sub = [p for p in preds if p["row_id"] in topo_map and fn(topo_map[p["row_id"]])]
        if not sub:
            slices_out[sname] = {"n": 0, "n_clusters": 0, "correct": 0, "acc": None}
            continue
        corr = sum(int(p["correct"]) for p in sub)
        cids = {str(topo_map[p["row_id"]]["cluster_id"]) for p in sub}
        slices_out[sname] = {
            "n": len(sub),
            "n_clusters": len(cids),
            "correct": int(corr),
            "acc": round(corr / len(sub), 6),
        }

    by_hop: dict[int, list[int]] = collections.defaultdict(list)
    for p in preds:
        by_hop[int(p["hops"])].append(int(p["correct"]))
    per_hop = {
        str(h): {"correct": int(sum(v)), "total": len(v), "acc": round(sum(v) / len(v), 6)}
        for h, v in sorted(by_hop.items())
    }
    return {"slices": slices_out, "per_hop": per_hop}


def compare_vt_modes_bootstrap(
    preds_a: Sequence[dict[str, Any]],
    preds_b: Sequence[dict[str, Any]],
    topo_map: dict[str, dict[str, Any]],
    *,
    n_resamples: int = 4000,
    seed: int = 0,
) -> dict[str, Any]:
    """Compute paired cluster bootstrap `Delta = mean(A) - mean(B)` across every VT slice."""
    out: dict[str, Any] = {}
    map_a = {r["row_id"]: r for r in preds_a}
    map_b = {r["row_id"]: r for r in preds_b}
    common = sorted(set(map_a) & set(map_b) & set(topo_map))
    for s_idx, (sname, fn) in enumerate(VT_SLICE_FILTERS.items()):
        sub_ids = [rid for rid in common if fn(topo_map[rid])]
        if not sub_ids:
            out[sname] = {"n_items": 0, "available": False}
            continue
        sa = [float(map_a[rid]["correct"]) for rid in sub_ids]
        sb = [float(map_b[rid]["correct"]) for rid in sub_ids]
        cids = [str(topo_map[rid]["cluster_id"]) for rid in sub_ids]
        boot = paired_cluster_bootstrap(sa, sb, cids, n_resamples=n_resamples, seed=seed + s_idx)
        out[sname] = {"available": True, **boot}
    return out


def compare_vt_modes_seed_averaged_bootstrap(
    runs_a: Sequence[Sequence[dict[str, Any]]],
    runs_b: Sequence[Sequence[dict[str, Any]]],
    topo_map: dict[str, dict[str, Any]],
    *,
    n_resamples: int = 4000,
    seed: int = 0,
) -> dict[str, Any]:
    """Seed-averaged paired cluster bootstrap `Delta = mean_seeds(A) - mean_seeds(B)` per slice."""
    maps_a = [{r["row_id"]: float(r["correct"]) for r in run} for run in runs_a if run]
    maps_b = [{r["row_id"]: float(r["correct"]) for r in run} for run in runs_b if run]
    if not maps_a or not maps_b:
        return {}
    common = sorted(set.intersection(*(set(m) for m in maps_a + maps_b)) & set(topo_map))
    out: dict[str, Any] = {}
    for s_idx, (sname, fn) in enumerate(VT_SLICE_FILTERS.items()):
        sub_ids = [rid for rid in common if fn(topo_map[rid])]
        if not sub_ids:
            out[sname] = {"n_items": 0, "available": False}
            continue
        sa = [float(np.mean([m[rid] for m in maps_a])) for rid in sub_ids]
        sb = [float(np.mean([m[rid] for m in maps_b])) for rid in sub_ids]
        cids = [str(topo_map[rid]["cluster_id"]) for rid in sub_ids]
        boot = paired_cluster_bootstrap(sa, sb, cids, n_resamples=n_resamples, seed=seed + s_idx)
        out[sname] = {"available": True, "n_seeds_a": len(maps_a), "n_seeds_b": len(maps_b), **boot}
    return out


# ==============================================================================
# Diagnostic B Helpers: Non-Tiled PG19-Val 128K Loader + Exact Indexer Probe
# ==============================================================================


def _sanitize_pg19_text(text: str) -> str:
    text = _SPECIAL_MARKER_RE.sub(" ", text)
    return text.replace("<think>", " ").replace("</think>", " ").replace("\ufffd", " ")


def build_nontiled_pg19_val_128k_sequences(
    tok: Any,
    *,
    n_seqs: int = 4,
    seq_len: int = 131_072,
    chunks_dir: Path = PG19_POOL_CHUNKS_DIR,
    fallback_parquet: Path = PG19_TEST_PARQUET,
) -> list[dict[str, Any]]:
    """Build `n_seqs` completely book-disjoint, ZERO-tiling `seq_len`-token contexts from unseen PG19 val books."""
    books: list[dict[str, str]] = []
    source_name = "pg19_val_pool_chunks"

    if chunks_dir.is_dir():
        for p in sorted(chunks_dir.glob("chunk_*.jsonl")):
            with p.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if '"split": "val"' not in line and '"split":"val"' not in line:
                        continue
                    o = json.loads(line)
                    if o.get("split") != "val":
                        continue
                    txt = _sanitize_pg19_text(str(o.get("text", "")))
                    if len(txt) < 10_000:
                        continue
                    if len(txt) > 20_000:
                        txt = txt[2000:]
                    books.append({"doc_id": str(o["source_document_id"]), "text": txt})
        books.sort(key=lambda d: d["doc_id"])
    elif fallback_parquet.is_file():
        import pyarrow.parquet as pq

        source_name = "pg19_test_parquet"
        tbl = pq.read_table(fallback_parquet, columns=["short_book_title", "text"])
        for i in range(len(tbl)):
            txt = _sanitize_pg19_text(str(tbl["text"][i].as_py() or ""))
            if len(txt) < 10_000:
                continue
            if len(txt) > 20_000:
                txt = txt[2000:]
            title = str(tbl["short_book_title"][i].as_py() or f"book_{i}")
            books.append({"doc_id": f"pg19_test:{i}:{title}", "text": txt})
    else:
        raise FileNotFoundError(f"Neither {chunks_dir} nor {fallback_parquet} exists for PG19 128K probe")

    sep_ids = tok.encode("\n\n", add_special_tokens=False)
    out: list[dict[str, Any]] = []
    cur_ids: list[int] = []
    cur_docs: list[str] = []
    used_docs: set[str] = set()

    for b in books:
        if len(out) >= n_seqs:
            break
        if b["doc_id"] in used_docs:
            continue
        ids = tok.encode(b["text"], add_special_tokens=False)
        if not ids:
            continue
        if cur_ids:
            cur_ids.extend(sep_ids)
        cur_ids.extend(ids)
        cur_docs.append(b["doc_id"])
        used_docs.add(b["doc_id"])
        if len(cur_ids) >= seq_len:
            out.append(
                {
                    "seq_id": f"pg19_val_128k_{len(out)}",
                    "source": source_name,
                    "doc_ids": list(cur_docs),
                    "n_books": len(cur_docs),
                    "tiled": False,
                    "input_ids": cur_ids[:seq_len],
                }
            )
            # Discard tail of the final book so consecutive sequences are 100% book-disjoint
            cur_ids = []
            cur_docs = []

    if len(out) < n_seqs:
        raise RuntimeError(
            f"Only constructed {len(out)}/{n_seqs} non-tiled book-disjoint {seq_len}-tok sequences from {source_name}"
        )
    return out


def _compute_set_retrieval_metrics(
    t_sc: torch.Tensor,
    t_sel: torch.Tensor,
    s_sel: torch.Tensor,
) -> dict[str, float]:
    """Compute unambiguous mass recall (`rho`), Top-K index overlap (`|A&B|/|A|`), and Jaccard (`|A&B|/|A|B|`)."""
    t_mass = torch.where(t_sel, t_sc, torch.zeros_like(t_sc)).sum(dim=-1)
    s_mass = torch.where(s_sel, t_sc, torch.zeros_like(t_sc)).sum(dim=-1)
    rho = float((s_mass / t_mass.clamp(min=1e-12)).mean().item())
    inter = (t_sel & s_sel).sum(dim=-1).float()
    t_cnt = t_sel.sum(dim=-1).float().clamp(min=1.0)
    union = (t_sel | s_sel).sum(dim=-1).float().clamp(min=1.0)
    overlap = float((inter / t_cnt).mean().item())
    jaccard = float((inter / union).mean().item())
    return {
        "rho": rho,
        "top64_overlap": overlap,
        "teacher_student_jaccard": jaccard,
    }


def _compute_mask_jaccard(mask_a: torch.Tensor, mask_b: torch.Tensor) -> float:
    inter = (mask_a & mask_b).sum(dim=-1).float()
    union = (mask_a | mask_b).sum(dim=-1).float().clamp(min=1.0)
    return float((inter / union).mean().item())


@torch.no_grad()
def probe_indexer_sequence(
    model: nn.Module,
    input_ids: Sequence[int],
    *,
    eval_tail_q: int = 256,
    device: torch.device,
    mlp_chunk_size: int = 4096,
) -> dict[str, Any]:
    """Stream one non-tiled sequence through all 32 layers and evaluate `BlockIndexer` vs `prob_max` teacher.

    Propagates layer-to-layer hidden states via causal SDPA (flash/memory-efficient) + chunked MLP so
    both `16K` and `128K` (`131,072` tokens) run apples-to-apples without OOM, while evaluating exact
    causal FP32 `prob_max` teacher vs `BlockIndexer` on the final `eval_tail_q` queries at all 8 global layers.
    """
    text_model, _ = _resolve_text_model_parts(model)
    seq_len = len(input_ids)
    ids = torch.tensor(input_ids, device=device, dtype=torch.long).unsqueeze(0)  # [1, N]

    h = text_model.embed_tokens(ids)
    pos_ids = torch.arange(seq_len, device=device, dtype=torch.long).view(1, 1, seq_len).expand(3, 1, seq_len)
    cos, sin = text_model.rotary_emb(h, pos_ids)

    per_layer: dict[str, dict[str, float]] = {}
    for layer_idx, wrapper in enumerate(text_model.layers):
        layer = wrapper.layer if isinstance(wrapper, PrefixForkLayer) else wrapper
        residual = h
        u = layer.input_layernorm(h)
        layer_type = getattr(layer, "layer_type", None)

        if layer_type == "linear_attention" or (layer_type is None and hasattr(layer, "linear_attn")):
            gdn_out = layer.linear_attn(u)
            mix = gdn_out[0] if isinstance(gdn_out, tuple) else gdn_out
        else:
            attn = layer.self_attn
            if not isinstance(attn, LoopAttention) or attn.indexer is None:
                raise ValueError(f"Layer {layer_idx} must be LoopAttention with initialized BlockIndexer")

            q_tail = min(eval_tail_q, max(16, seq_len - attn.w_local - attn.n_sink))
            q_start = seq_len - q_tail
            q_pos_tail = torch.arange(q_start, seq_len, device=device, dtype=torch.long)

            bsz, n_tok, _ = u.shape
            if attn.enable_output_gate:
                q_tilde_1, z_1 = attn.q_proj(u).view(
                    bsz, n_tok, attn.num_attention_heads, 2 * attn.head_dim
                ).chunk(2, dim=-1)
            else:
                q_tilde_1 = attn.q_proj(u).view(bsz, n_tok, attn.num_attention_heads, attn.head_dim)
                z_1 = None

            q_1 = apply_partial_rope_single(attn.q_norm(q_tilde_1).transpose(1, 2), cos, sin, unsqueeze_dim=1)
            k = apply_partial_rope_single(
                attn.k_norm(attn.k_proj(u).view(bsz, n_tok, attn.num_key_value_heads, attn.head_dim)).transpose(1, 2),
                cos,
                sin,
                unsqueeze_dim=1,
            )
            v = attn.v_proj(u).view(bsz, n_tok, attn.num_key_value_heads, attn.head_dim).transpose(1, 2)

            fixed_t, cand_t = build_partition_masks(
                seq_len_q=q_tail,
                r_block=attn.r_block,
                n_sink=attn.n_sink,
                w_local=attn.w_local,
                seq_len_k=seq_len,
                device=device,
                q_positions=q_pos_tail,
            )
            cand_exp = cand_t[None, None, :, :].expand(1, attn.num_key_value_heads, q_tail, -1)
            q1_tail = q_1[:, :, q_start:, :]
            t_sc1 = attn._compute_exact_qk_block_scores(
                q1_tail, k, q_positions=q_pos_tail, use_chunked=True, chunk_q=128, chunk_k=4096
            )

            idx_dtype = attn.indexer.q_proj.weight.dtype
            k_blks_I = attn.indexer.compute_k_blocks(u.to(idx_dtype), (cos, sin))
            q1_tilde_I = attn.indexer.compute_q1_tilde(u[:, q_start:, :].to(idx_dtype))
            s_sc1 = attn.indexer.score(
                q1_tilde_I,
                k_blks_I,
                c_sg=None,
                position_embeddings=(cos[:, q_start:], sin[:, q_start:]),
                round_idx=0,
            )

            b1 = attn.get_round_budget(0, num_rounds=2)
            b2 = attn.get_round_budget(1, num_rounds=2)
            t_sel1 = attn._select_topk_blocks(t_sc1, cand_exp, b1)
            s_sel1 = attn._select_topk_blocks(s_sc1, cand_exp, b1)
            m1 = _compute_set_retrieval_metrics(t_sc1, t_sel1, s_sel1)

            # Closed-loop Round-2 on student S_1^*
            rem_tok_1 = attn._blocks_to_token_mask(s_sel1, seq_len)
            if attn.bridge_input == "remote_only":
                o_rem_1, lse_rem_1 = attn._masked_attention_with_lse(q1_tail, k, v, rem_tok_1, None)
                has_s1_kv = s_sel1.any(dim=-1)
                has_s1 = (
                    has_s1_kv.unsqueeze(2)
                    .expand(1, attn.num_key_value_heads, attn.num_key_value_groups, q_tail)
                    .reshape(1, attn.num_attention_heads, q_tail)
                    .transpose(1, 2)
                    .contiguous()
                )
                has_s1_valid = has_s1 & torch.isfinite(lse_rem_1)
                o_bridge_1 = torch.where(has_s1_valid.unsqueeze(-1), o_rem_1, torch.zeros_like(o_rem_1))
            else:
                tok_mask_1 = fixed_t[None, None, :, :] | rem_tok_1
                o_bridge_1, _ = attn._masked_attention_with_lse(q1_tail, k, v, tok_mask_1, None)
            q_tilde_tail = q_tilde_1[:, q_start:, :, :]
            rms_q1 = torch.sqrt(
                q_tilde_tail.float().pow(2).mean(dim=-1, keepdim=True) + attn.rms_norm_eps
            ).to(q_tilde_tail.dtype)
            c_1 = attn._compute_bridge_latent(o_bridge_1, u[:, q_start:, :])
            q_2_tail = attn._update_query(q_tilde_tail, rms_q1, c_1, 1, cos[:, q_start:], sin[:, q_start:])

            t_sc2 = attn._compute_exact_qk_block_scores(
                q_2_tail, k, q_positions=q_pos_tail, use_chunked=True, chunk_q=128, chunk_k=4096
            )
            s_sc2 = attn.indexer.score(
                q1_tilde_I,
                k_blks_I,
                c_sg=c_1.detach().to(idx_dtype),
                position_embeddings=(cos[:, q_start:], sin[:, q_start:]),
                round_idx=1,
            )
            avail_2 = cand_exp & (~s_sel1)
            t_sel2 = attn._select_topk_blocks(t_sc2, avail_2, b2)
            s_sel2 = attn._select_topk_blocks(s_sc2, avail_2, b2)
            m2 = _compute_set_retrieval_metrics(t_sc2, t_sel2, s_sel2)

            # Unmasked R1-vs-R2 Jaccard measures genuine Round-2 query shift before disjoint masking
            s_sel2_unmasked = attn._select_topk_blocks(s_sc2, cand_exp, b2)
            t_sel2_unmasked = attn._select_topk_blocks(t_sc2, cand_exp, b2)
            r1_r2_jac_stu = _compute_mask_jaccard(s_sel1, s_sel2_unmasked)
            r1_r2_jac_tea = _compute_mask_jaccard(t_sel1, t_sel2_unmasked)
            disjoint_overlap = float((s_sel1 & s_sel2).sum().item())

            per_layer[f"L{layer_idx}"] = {
                "rho_1": round(m1["rho"], 5),
                "rho_2": round(m2["rho"], 5),
                "top64_overlap_1": round(m1["top64_overlap"], 5),
                "top64_overlap_2": round(m2["top64_overlap"], 5),
                "teacher_student_jaccard_1": round(m1["teacher_student_jaccard"], 5),
                "teacher_student_jaccard_2": round(m2["teacher_student_jaccard"], 5),
                "r1_vs_r2_unmasked_jaccard_student": round(r1_r2_jac_stu, 5),
                "r1_vs_r2_unmasked_jaccard_teacher": round(r1_r2_jac_tea, 5),
                "r1_vs_r2_disjoint_overlap_blocks": disjoint_overlap,
                "tau_1": round(float(attn.indexer.get_temperature(0).item()), 5),
                "tau_ge2": round(float(attn.indexer.get_temperature(1).item()), 5),
            }

            # Propagate hidden state via causal SDPA (flash/efficient kernel works at 16K and 128K)
            k_rep = k.repeat_interleave(attn.num_key_value_groups, dim=1)
            v_rep = v.repeat_interleave(attn.num_key_value_groups, dim=1)
            o_dense = F.scaled_dot_product_attention(q_1, k_rep, v_rep, is_causal=True)
            o_flat = o_dense.transpose(1, 2).reshape(bsz, n_tok, attn.num_attention_heads * attn.head_dim)
            if z_1 is not None:
                o_flat = o_flat * torch.sigmoid(z_1.reshape(bsz, n_tok, attn.num_attention_heads * attn.head_dim))
            mix = attn.o_proj(o_flat)
            del q_1, k, v, k_rep, v_rep, o_dense, k_blks_I, t_sc1, t_sc2, s_sc1, s_sc2

        h = residual + mix
        mlp_chunks: list[torch.Tensor] = []
        for c0 in range(0, seq_len, mlp_chunk_size):
            c1 = min(c0 + mlp_chunk_size, seq_len)
            mlp_chunks.append(layer.mlp(layer.post_attention_layernorm(h[:, c0:c1, :])))
        h = h + torch.cat(mlp_chunks, dim=1)

    keys = (
        "rho_1",
        "rho_2",
        "top64_overlap_1",
        "top64_overlap_2",
        "teacher_student_jaccard_1",
        "teacher_student_jaccard_2",
        "r1_vs_r2_unmasked_jaccard_student",
        "r1_vs_r2_unmasked_jaccard_teacher",
    )
    summary = {
        f"mean_{k}": round(sum(v[k] for v in per_layer.values()) / max(1, len(per_layer)), 5)
        for k in keys
    }
    return {
        "seq_len": seq_len,
        "eval_tail_q": min(eval_tail_q, seq_len),
        **summary,
        "per_layer": per_layer,
    }


def aggregate_indexer_probe_records(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-sequence `probe_indexer_sequence` outputs across rows & per-layer means."""
    if not records:
        return {"n_sequences": 0, "per_layer": {}}
    layer_names = sorted({ln for r in records for ln in r.get("per_layer", {})}, key=lambda x: int(x.lstrip("L")))
    metric_keys = (
        "rho_1",
        "rho_2",
        "top64_overlap_1",
        "top64_overlap_2",
        "teacher_student_jaccard_1",
        "teacher_student_jaccard_2",
        "r1_vs_r2_unmasked_jaccard_student",
        "r1_vs_r2_unmasked_jaccard_teacher",
    )
    per_layer_avg: dict[str, dict[str, float]] = {}
    for ln in layer_names:
        vals = [r["per_layer"][ln] for r in records if ln in r.get("per_layer", {})]
        per_layer_avg[ln] = {
            k: round(float(np.mean([v[k] for v in vals])), 5) for k in metric_keys
        }
        per_layer_avg[ln]["tau_1"] = vals[0]["tau_1"]
        per_layer_avg[ln]["tau_ge2"] = vals[0]["tau_ge2"]
        per_layer_avg[ln]["max_disjoint_overlap_blocks"] = float(
            max(v["r1_vs_r2_disjoint_overlap_blocks"] for v in vals)
        )

    overall = {
        f"mean_{k}": round(float(np.mean([per_layer_avg[ln][k] for ln in layer_names])), 5)
        for k in metric_keys
    }
    return {
        "n_sequences": len(records),
        "seq_lens": sorted({int(r["seq_len"]) for r in records}),
        **overall,
        "per_layer": per_layer_avg,
    }


# ==============================================================================
# Diagnostic C Helpers: Gold-Microblock Recall Collector + Batched Generate Hook
# ==============================================================================


class _GoldMicroblockRecallCollector:
    """Non-intrusive context manager capturing per-layer `S_1` & `S_2` gold-microblock retrieval on the final prefill chunk."""

    def __init__(self, model: nn.Module, tail_window_q: int = 64) -> None:
        self.model = model
        self.tail_window_q = int(tail_window_q)
        self._orig_methods: list[tuple[LoopAttention, Callable[..., Any]]] = []
        self._recording: bool = False
        self._cur_batch_meta: list[dict[str, Any]] = []
        # Per-batch capture: layer_idx -> list of `[B, H_kv, n_q_sub, num_blocks]` masks (0=S1, 1=S2)
        self._cur_layer_masks: dict[int, list[tuple[torch.Tensor, torch.Tensor]]] = {}
        self.per_item_records: list[dict[str, Any]] = []

    def __enter__(self) -> "_GoldMicroblockRecallCollector":
        for mod in get_loop_attention_layers(self.model):
            lidx = int(mod.layer_idx)
            orig_sel = mod._select_topk_blocks
            self._orig_methods.append((mod, orig_sel))

            def _make_wrapped(m: LoopAttention, fn: Callable[..., Any], layer_id: int) -> Callable[..., Any]:
                def _wrapped(
                    block_scores: torch.Tensor,
                    avail_mask: torch.Tensor,
                    budget_tokens: int,
                ) -> torch.Tensor:
                    sel = fn(block_scores, avail_mask, budget_tokens)
                    if self._recording:
                        # In disjoint_loop_sparse on a mixed chunk, skip the `_run_one_shot(false_cols)` prefix call
                        is_prefix_oneshot = (
                            m.mode == "disjoint_loop_sparse"
                            and m.B_1 is not None
                            and m.B_1 < m.B_total
                            and int(budget_tokens) == int(m.B_total)
                        )
                        if not is_prefix_oneshot:
                            # Keep ONLY the final prompt token (`-1`) and union over last `tail_window_q` tokens on CPU
                            # sel: [B, H_kv, n_sub, num_blocks]
                            final_tok_mask = sel[:, :, -1, :].detach().cpu()  # [B, H_kv, num_blocks]
                            q_win = min(self.tail_window_q, sel.shape[2])
                            tail_union_mask = sel[:, :, -q_win:, :].any(dim=2).detach().cpu()  # [B, H_kv, num_blocks]
                            self._cur_layer_masks.setdefault(layer_id, []).append((final_tok_mask, tail_union_mask))
                    return sel

                return _wrapped

            mod._select_topk_blocks = _make_wrapped(mod, orig_sel, lidx)  # type: ignore[method-assign]
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._recording = False
        for mod, orig_sel in self._orig_methods:
            mod._select_topk_blocks = orig_sel  # type: ignore[method-assign]
        self._orig_methods.clear()

    def begin_final_prefill_chunk(self, batch_rows: Sequence[dict[str, Any]]) -> None:
        self._cur_batch_meta = list(batch_rows)
        self._cur_layer_masks = {}
        self._recording = True

    def end_final_prefill_chunk(self) -> None:
        self._recording = False
        if not self._cur_batch_meta or not self._cur_layer_masks:
            return
        layer_ids = sorted(self._cur_layer_masks.keys())
        for b_idx, row in enumerate(self._cur_batch_meta):
            gold_blocks = sorted({int(x) for x in row.get("gold_microblocks", [])})
            gold_hops = [sorted({int(x) for x in h}) for h in row.get("gold_hop_microblocks", []) if h]
            if not gold_blocks:
                continue

            item_layers: dict[str, Any] = {}
            any_layer_s1_final: set[int] = set()
            any_layer_u_final: set[int] = set()
            any_layer_s1_tail: set[int] = set()
            any_layer_u_tail: set[int] = set()

            for lidx in layer_ids:
                captures = self._cur_layer_masks[lidx]
                s1_fin, s1_tail = captures[0][0][b_idx], captures[0][1][b_idx]  # [H_kv, num_blocks]
                if len(captures) >= 2:
                    s2_fin, s2_tail = captures[1][0][b_idx], captures[1][1][b_idx]
                    u_fin = s1_fin | s2_fin
                    u_tail = s1_tail | s2_tail
                else:
                    u_fin = s1_fin
                    u_tail = s1_tail

                num_blks = int(s1_fin.shape[-1])
                valid_gold = [g for g in gold_blocks if 0 <= g < num_blks]
                valid_hops = [[g for g in hop if 0 <= g < num_blks] for hop in gold_hops]
                valid_hops = [h for h in valid_hops if h]

                def _score_mask(mask_hv: torch.Tensor) -> tuple[dict[str, float], set[int]]:
                    any_h = mask_hv.any(dim=0)  # [num_blocks]
                    hit_blks = {g for g in valid_gold if bool(any_h[g].item())}
                    blk_rec_any = len(hit_blks) / max(1, len(valid_gold))
                    hop_hits_any = sum(1 for hop in valid_hops if any(bool(any_h[g].item()) for g in hop))
                    hop_rec_any = hop_hits_any / max(1, len(valid_hops))
                    all_hops_any = 1.0 if (valid_hops and hop_hits_any == len(valid_hops)) else 0.0

                    # Mean across individual H_kv heads
                    h_blk_recs = []
                    h_hop_recs = []
                    for h_i in range(mask_hv.shape[0]):
                        mh = mask_hv[h_i]
                        h_blk_recs.append(sum(1 for g in valid_gold if bool(mh[g].item())) / max(1, len(valid_gold)))
                        h_hop_recs.append(
                            sum(1 for hop in valid_hops if any(bool(mh[g].item()) for g in hop))
                            / max(1, len(valid_hops))
                        )
                    return (
                        {
                            "block_recall_any_kv": round(blk_rec_any, 6),
                            "hop_recall_any_kv": round(hop_rec_any, 6),
                            "all_hops_hit_any_kv": all_hops_any,
                            "block_recall_mean_kv": round(float(np.mean(h_blk_recs)), 6),
                            "hop_recall_mean_kv": round(float(np.mean(h_hop_recs)), 6),
                        },
                        hit_blks,
                    )

                s1_fin_m, hit_s1_fin = _score_mask(s1_fin)
                u_fin_m, hit_u_fin = _score_mask(u_fin)
                s1_tail_m, hit_s1_tail = _score_mask(s1_tail)
                u_tail_m, hit_u_tail = _score_mask(u_tail)

                any_layer_s1_final |= hit_s1_fin
                any_layer_u_final |= hit_u_fin
                any_layer_s1_tail |= hit_s1_tail
                any_layer_u_tail |= hit_u_tail

                r2_new_hop_fin = 1.0 if (u_fin_m["hop_recall_any_kv"] > s1_fin_m["hop_recall_any_kv"] + 1e-9) else 0.0
                r2_new_hop_tail = 1.0 if (u_tail_m["hop_recall_any_kv"] > s1_tail_m["hop_recall_any_kv"] + 1e-9) else 0.0

                item_layers[f"L{lidx}"] = {
                    "final_tok_s1": s1_fin_m,
                    "final_tok_s1_u_s2": u_fin_m,
                    "final_tok_r2_new_hop": r2_new_hop_fin,
                    "last64_s1": s1_tail_m,
                    "last64_s1_u_s2": u_tail_m,
                    "last64_r2_new_hop": r2_new_hop_tail,
                }

            def _union_hop_stats(hit_set: set[int]) -> dict[str, float]:
                blk_r = len(hit_set) / max(1, len(gold_blocks))
                hop_h = sum(1 for hop in gold_hops if any(g in hit_set for g in hop))
                hop_r = hop_h / max(1, len(gold_hops))
                return {
                    "block_recall": round(blk_r, 6),
                    "hop_recall": round(hop_r, 6),
                    "all_hops_hit": 1.0 if (gold_hops and hop_h == len(gold_hops)) else 0.0,
                }

            self.per_item_records.append(
                {
                    "row_id": str(row["row_id"]),
                    "hops": int(row.get("hops", len(gold_hops))),
                    "n_gold_blocks": len(gold_blocks),
                    "n_gold_hops": len(gold_hops),
                    "layers": item_layers,
                    "any_layer_final_s1": _union_hop_stats(any_layer_s1_final),
                    "any_layer_final_s1_u_s2": _union_hop_stats(any_layer_u_final),
                    "any_layer_last64_s1": _union_hop_stats(any_layer_s1_tail),
                    "any_layer_last64_s1_u_s2": _union_hop_stats(any_layer_u_tail),
                }
            )
        self._cur_layer_masks = {}


def aggregate_gold_recall_records(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-item `_GoldMicroblockRecallCollector` records across layers `L3..L31` and cross-layer union."""
    if not records:
        return {"n_items": 0, "per_layer": {}}
    layer_names = sorted({ln for r in records for ln in r.get("layers", {})}, key=lambda x: int(x.lstrip("L")))

    def _avg_dict(dicts: Sequence[dict[str, float]]) -> dict[str, float]:
        if not dicts:
            return {}
        keys = dicts[0].keys()
        return {k: round(float(np.mean([d[k] for d in dicts])), 5) for k in keys}

    per_layer: dict[str, Any] = {}
    for ln in layer_names:
        lrecs = [r["layers"][ln] for r in records if ln in r.get("layers", {})]
        per_layer[ln] = {
            "final_tok_s1": _avg_dict([x["final_tok_s1"] for x in lrecs]),
            "final_tok_s1_u_s2": _avg_dict([x["final_tok_s1_u_s2"] for x in lrecs]),
            "final_tok_r2_marginal_new_hop_rate": round(float(np.mean([x["final_tok_r2_new_hop"] for x in lrecs])), 5),
            "last64_s1": _avg_dict([x["last64_s1"] for x in lrecs]),
            "last64_s1_u_s2": _avg_dict([x["last64_s1_u_s2"] for x in lrecs]),
            "last64_r2_marginal_new_hop_rate": round(float(np.mean([x["last64_r2_new_hop"] for x in lrecs])), 5),
        }

    return {
        "n_items": len(records),
        "any_layer_final_tok_s1": _avg_dict([r["any_layer_final_s1"] for r in records]),
        "any_layer_final_tok_s1_u_s2": _avg_dict([r["any_layer_final_s1_u_s2"] for r in records]),
        "any_layer_last64_s1": _avg_dict([r["any_layer_last64_s1"] for r in records]),
        "any_layer_last64_s1_u_s2": _avg_dict([r["any_layer_last64_s1_u_s2"] for r in records]),
        "per_layer": per_layer,
    }


@torch.no_grad()
def greedy_generate_batched_exact_with_recall(
    model: nn.Module,
    batch_rows: Sequence[dict[str, Any]],
    *,
    max_new_tokens: int,
    eos_token_ids: set[int],
    device: torch.device,
    tail_window: int = DEFAULT_TAIL_WINDOW,
    prefill_chunk_size: int = DEFAULT_PREFILL_CHUNK,
    use_blind_tail_mask: bool = True,
    recall_collector: _GoldMicroblockRecallCollector | None = None,
) -> list[list[int]]:
    """Exact-length chunked prefill + greedy decode with optional final-chunk gold-microblock recall capture."""
    prompts = [r["input_ids"][: int(r["prompt_len"])] for r in batch_rows]
    if recall_collector is None:
        return greedy_generate_batched_exact(
            model,  # type: ignore[arg-type]
            prompts,
            max_new_tokens=max_new_tokens,
            eos_token_ids=eos_token_ids,
            device=device,
            tail_window=tail_window,
            prefill_chunk_size=prefill_chunk_size,
            use_blind_tail_mask=use_blind_tail_mask,
        )

    bsz = len(prompts)
    if bsz == 0:
        return []
    n_prompt = len(prompts[0])
    if any(len(p) != n_prompt for p in prompts):
        raise ValueError("All prompts in exact batch must share identical prompt_len")

    ids_t = torch.tensor(prompts, dtype=torch.long, device=device)
    if use_blind_tail_mask:
        s_tail = compute_fork_boundary([n_prompt], tail_window=tail_window).s_k[0]
        full_keep_mask = torch.zeros((bsz, n_prompt), dtype=torch.bool, device=device)
        if s_tail < n_prompt:
            full_keep_mask[:, s_tail:] = True
    else:
        full_keep_mask = None

    chunk_sz = max(64, (prefill_chunk_size // 64) * 64)
    cache = None
    last_logits: torch.Tensor | None = None
    for start in range(0, n_prompt, chunk_sz):
        end = min(start + chunk_sz, n_prompt)
        is_final = end == n_prompt
        chunk_ids = ids_t[:, start:end]
        chunk_km = full_keep_mask[:, start:end] if full_keep_mask is not None else None
        if is_final:
            recall_collector.begin_final_prefill_chunk(batch_rows)
        try:
            out = model(
                input_ids=chunk_ids,
                past_key_values=cache,
                use_cache=True,
                keep_mask=chunk_km,
                logits_to_keep=1,
            )
        finally:
            if is_final:
                recall_collector.end_final_prefill_chunk()
        cache = out.past_key_values
        if is_final:
            last_logits = out.logits[:, -1, :]

    assert last_logits is not None
    generated: list[list[int]] = [[] for _ in range(bsz)]
    finished = [False] * bsz
    next_toks = last_logits.argmax(dim=-1)
    dec_keep_mask = torch.ones((bsz, 1), dtype=torch.bool, device=device) if use_blind_tail_mask else None

    for step in range(max_new_tokens):
        nxt_list = next_toks.tolist()
        for i, tok_id in enumerate(nxt_list):
            if not finished[i]:
                if tok_id in eos_token_ids:
                    finished[i] = True
                else:
                    generated[i].append(int(tok_id))
        if all(finished) or (step + 1) >= max_new_tokens:
            break
        out = model(
            input_ids=next_toks.unsqueeze(1),
            past_key_values=cache,
            use_cache=True,
            keep_mask=dec_keep_mask,
        )
        cache = out.past_key_values
        next_toks = out.logits[:, -1, :].argmax(dim=-1)

    return generated


# ==============================================================================
# Single-Shard GPU Worker Execution (A / B / C)
# ==============================================================================


def _get_eos_ids(tok: Any) -> set[int]:
    eos_ids: set[int] = set()
    if tok.eos_token_id is not None:
        if isinstance(tok.eos_token_id, int):
            eos_ids.add(tok.eos_token_id)
        else:
            eos_ids.update(int(x) for x in tok.eos_token_id)
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)
    return eos_ids


def _run_vt_eval_on_loaded_model(
    model: nn.Module,
    tok: Any,
    rows: Sequence[dict[str, Any]],
    *,
    eos_ids: set[int],
    device: torch.device,
    tail_window: int,
    prefill_chunk_size: int,
    long_batch_size: int,
    vt_max_new_tokens: int = 12,
) -> list[dict[str, Any]]:
    has_loop = len(get_loop_attention_layers(model)) > 0
    recs: list[dict[str, Any]] = []
    for batch in _iter_exact_length_batches(rows, lambda r: int(r["prompt_len"]), long_batch_size):
        prompts = [r["input_ids"][: int(r["prompt_len"])] for r in batch]
        gens = greedy_generate_batched_exact(
            model,  # type: ignore[arg-type]
            prompts,
            max_new_tokens=vt_max_new_tokens,
            eos_token_ids=eos_ids,
            device=device,
            tail_window=tail_window,
            prefill_chunk_size=prefill_chunk_size,
            use_blind_tail_mask=has_loop,
        )
        for row, gen_ids in zip(batch, gens):
            pred_text = tok.decode(gen_ids, skip_special_tokens=True)
            gold = str(row["answer"])
            recs.append(
                {
                    "row_id": str(row["row_id"]),
                    "hops": int(row["hops"]),
                    "cluster_id": str(row.get("cluster_id") or row.get("haystack_doc_id") or row["row_id"]),
                    "gold": gold,
                    "pred": pred_text,
                    "correct": int(score_vt_prediction(pred_text, gold)),
                }
            )
    return recs


def _run_musique_open_on_loaded_model(
    model: nn.Module,
    tok: Any,
    rows: Sequence[dict[str, Any]],
    *,
    eos_ids: set[int],
    device: torch.device,
    tail_window: int,
    prefill_chunk_size: int,
    long_batch_size: int,
    musique_max_new_tokens: int = 32,
    capture_gold_recall: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    has_loop = len(get_loop_attention_layers(model)) > 0
    recs: list[dict[str, Any]] = []
    collector = _GoldMicroblockRecallCollector(model) if (capture_gold_recall and has_loop) else None
    ctx = collector if collector is not None else contextlib.nullcontext()
    with ctx:
        for batch in _iter_exact_length_batches(rows, lambda r: int(r["prompt_len"]), long_batch_size):
            gens = greedy_generate_batched_exact_with_recall(
                model,
                batch,
                max_new_tokens=musique_max_new_tokens,
                eos_token_ids=eos_ids,
                device=device,
                tail_window=tail_window,
                prefill_chunk_size=prefill_chunk_size,
                use_blind_tail_mask=has_loop,
                recall_collector=collector,
            )
            for row, gen_ids in zip(batch, gens):
                pred_open = tok.decode(gen_ids, skip_special_tokens=True)
                gold = str(row["answer"])
                aliases = list(row.get("answer_aliases", []))
                em_open, f1_open = score_musique_prediction(pred_open, gold, aliases)
                recs.append(
                    {
                        "row_id": str(row["row_id"]),
                        "musique_dev_id": str(row.get("cluster_id") or row.get("musique_dev_id") or row["row_id"]),
                        "hops": int(row.get("hops", 2)),
                        "gold": gold,
                        "pred_open": pred_open,
                        "em_open": em_open,
                        "f1_open": f1_open,
                    }
                )
    recall_recs = collector.per_item_records if collector is not None else []
    return recs, recall_recs


def run_single_shard_worker(args: argparse.Namespace) -> None:
    """Single-GPU shard worker executing requested diagnostics (`A`, `B`, `C`) strictly on allowed GPU."""
    allowed_gpus = assert_cuda_env_allowed()
    torch.manual_seed(int(args.seed))
    if not args.no_tf32 and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda:0" if (allowed_gpus and torch.cuda.is_available()) else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    pilot_dir = Path(args.pilot_dir)
    eval_dir = Path(args.data_dir) / "eval"
    diags = _parse_diagnostics(args.diagnostics)
    tok = AutoTokenizer.from_pretrained(args.base_model_id, local_files_only=True)
    eos_ids = _get_eos_ids(tok)

    shard_idx = int(args.shard_idx)
    num_shards = int(args.num_shards)

    shard_out: dict[str, Any] = {
        "shard_idx": shard_idx,
        "num_shards": num_shards,
        "diag_a": {},
        "diag_b": {},
        "diag_c": {},
    }

    # --- Diagnostic A: Causal Inference-Time Loop Proof on P2-0a_seed42 & P2-0a_seed43 ---
    if "A" in diags:
        vt_all_rows = _read_jsonl(eval_dir / "vt_final_800.jsonl")
        vt_core_rows = _shard_rows(vt_all_rows, shard_idx, num_shards, args.vt_max_items)
        t3_t4_cap = args.t3_t4_max_items if (args.t3_t4_max_items and args.t3_t4_max_items > 0) else args.vt_max_items
        vt_extrap_rows = _shard_rows(vt_all_rows, shard_idx, num_shards, t3_t4_cap)

        seeds = [int(s.strip()) for s in args.diag_a_seeds.split(",") if s.strip()]
        modes_req = _parse_diag_a_modes(args.diag_a_modes)

        for seed_val in seeds:
            ckpt_dir = pilot_dir / f"P2-0a_seed{seed_val}" / f"ckpt_step_{args.step}"
            existing_t2_path = pilot_dir / f"P2-0a_seed{seed_val}" / f"eval_step_{args.step}" / "vt_final_800_preds.jsonl"
            model, geom = load_model_and_geometry(
                str(ckpt_dir),
                device=device,
                base_model_id=args.base_model_id,
                dtype=dtype,
                strict_sha=not args.no_strict_sha,
            )
            tail_window = int(geom.get("tail_window", args.tail_window))
            seed_res: dict[str, Any] = {"checkpoint": str(ckpt_dir), "modes": {}, "parity_check": None}

            for mname in modes_req:
                spec = DIAG_A_MODES[mname]
                rows_use = vt_core_rows if mname in CORE_DIAG_A_MODE_ORDER else vt_extrap_rows

                # Optional fast reuse of existing full-800 t2_normal preds WITH mandatory live parity check
                if (
                    mname == "t2_normal"
                    and args.reuse_existing_t2
                    and existing_t2_path.is_file()
                ):
                    disk_map = {str(r["row_id"]): r for r in _read_jsonl(existing_t2_path)}
                    if all(str(r["row_id"]) in disk_map for r in rows_use):
                        parity_rows = rows_use[: max(1, min(4, len(rows_use)))]
                        with loop_intervention_context(model, spec):
                            live_parity = _run_vt_eval_on_loaded_model(
                                model,
                                tok,
                                parity_rows,
                                eos_ids=eos_ids,
                                device=device,
                                tail_window=tail_window,
                                prefill_chunk_size=int(args.prefill_chunk_size),
                                long_batch_size=int(args.long_batch_size),
                            )
                        matches = sum(
                            1 for p in live_parity if str(p["pred"]) == str(disk_map[p["row_id"]]["pred"])
                        )
                        seed_res["parity_check"] = {
                            "n_checked": len(live_parity),
                            "n_exact_pred_match": matches,
                            "source": str(existing_t2_path),
                        }
                        if matches == len(live_parity):
                            seed_res["modes"][mname] = [
                                {
                                    "row_id": str(r["row_id"]),
                                    "hops": int(r["hops"]),
                                    "cluster_id": str(r.get("cluster_id") or r.get("haystack_doc_id") or r["row_id"]),
                                    "gold": str(disk_map[str(r["row_id"])]["gold"]),
                                    "pred": str(disk_map[str(r["row_id"])]["pred"]),
                                    "correct": int(disk_map[str(r["row_id"])]["correct"]),
                                }
                                for r in rows_use
                            ]
                            continue

                with loop_intervention_context(model, spec):
                    preds = _run_vt_eval_on_loaded_model(
                        model,
                        tok,
                        rows_use,
                        eos_ids=eos_ids,
                        device=device,
                        tail_window=tail_window,
                        prefill_chunk_size=int(args.prefill_chunk_size),
                        long_batch_size=int(args.long_batch_size),
                    )
                seed_res["modes"][mname] = preds

            shard_out["diag_a"][str(seed_val)] = seed_res
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    # --- Diagnostic B: True Held-Out Non-Tiled IdxKL Probe on idxkl_smoke_seed42/ckpt_step_200 ---
    if "B" in diags:
        idxkl_ckpt = pilot_dir / "idxkl_smoke_seed42" / f"ckpt_step_{args.idxkl_step}"
        model, geom = load_model_and_geometry(
            str(idxkl_ckpt),
            device=device,
            base_model_id=args.base_model_id,
            dtype=dtype,
            strict_sha=not args.no_strict_sha,
        )
        tail_window = int(geom.get("tail_window", args.tail_window))

        vt_rows = _read_jsonl(eval_dir / "vt_final_800.jsonl")
        mus_rows = _read_jsonl(eval_dir / "musique_16k_256.jsonl")

        vt_probe_rows = _shard_rows(vt_rows, shard_idx, num_shards, int(args.b_vt_probe_n))
        mus_probe_rows = _shard_rows(mus_rows, shard_idx, num_shards, int(args.b_musique_probe_n))

        vt_probe_res: list[dict[str, Any]] = []
        for row in vt_probe_rows:
            p = probe_indexer_sequence(
                model,
                row["input_ids"][: int(row["prompt_len"])],
                eval_tail_q=int(args.b_eval_tail_q),
                device=device,
            )
            p["row_id"] = str(row["row_id"])
            p["hops"] = int(row["hops"])
            vt_probe_res.append(p)

        mus_probe_res: list[dict[str, Any]] = []
        for row in mus_probe_rows:
            p = probe_indexer_sequence(
                model,
                row["input_ids"][: int(row["prompt_len"])],
                eval_tail_q=int(args.b_eval_tail_q),
                device=device,
            )
            p["row_id"] = str(row["row_id"])
            mus_probe_res.append(p)

        # (b) Non-tiled book-disjoint 128K PG19-val books (loaded from pre-built JSON cache if passed)
        pg19_128k_res: list[dict[str, Any]] = []
        if int(args.b_pg19_128k_n) > 0:
            if args.pg19_128k_cache and Path(args.pg19_128k_cache).is_file():
                pg19_seqs = json.loads(Path(args.pg19_128k_cache).read_text(encoding="utf-8"))
            else:
                pg19_seqs = build_nontiled_pg19_val_128k_sequences(
                    tok, n_seqs=int(args.b_pg19_128k_n), seq_len=int(args.b_pg19_seq_len)
                )
            my_pg19 = [s for i, s in enumerate(pg19_seqs) if (i % num_shards) == shard_idx]
            for s in my_pg19:
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                p = probe_indexer_sequence(
                    model,
                    s["input_ids"],
                    eval_tail_q=int(args.b_eval_tail_q),
                    device=device,
                )
                p["seq_id"] = s["seq_id"]
                p["source"] = s["source"]
                p["doc_ids"] = s["doc_ids"]
                p["n_books"] = s["n_books"]
                p["tiled"] = False
                pg19_128k_res.append(p)
                if device.type == "cuda":
                    torch.cuda.empty_cache()

        # (c) End-to-end vt_final (n=200) accuracy: router_type="indexer" vs router_type="exact_qk"
        vt_e2e_rows = _shard_rows(vt_rows, shard_idx, num_shards, int(args.b_vt_e2e_n))
        with loop_intervention_context(
            model, LoopInterventionSpec(name="idxkl_indexer", description="router_type=indexer", router_type="indexer")
        ):
            preds_indexer = _run_vt_eval_on_loaded_model(
                model,
                tok,
                vt_e2e_rows,
                eos_ids=eos_ids,
                device=device,
                tail_window=tail_window,
                prefill_chunk_size=int(args.prefill_chunk_size),
                long_batch_size=int(args.long_batch_size),
            )
        with loop_intervention_context(
            model, LoopInterventionSpec(name="idxkl_exact_qk", description="router_type=exact_qk", router_type="exact_qk")
        ):
            preds_exact_qk = _run_vt_eval_on_loaded_model(
                model,
                tok,
                vt_e2e_rows,
                eos_ids=eos_ids,
                device=device,
                tail_window=tail_window,
                prefill_chunk_size=int(args.prefill_chunk_size),
                long_batch_size=int(args.long_batch_size),
            )

        shard_out["diag_b"] = {
            "checkpoint": str(idxkl_ckpt),
            "vt_final_16k_probe": vt_probe_res,
            "musique_16k_probe": mus_probe_res,
            "pg19_val_128k_probe": pg19_128k_res,
            "vt_e2e_indexer_preds": preds_indexer,
            "vt_e2e_exact_qk_preds": preds_exact_qk,
        }
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # --- Diagnostic C: MuSiQue-16K Dense Upper Bound + Gold-Microblock Retrieval Recall ---
    if "C" in diags:
        mus_all = _read_jsonl(eval_dir / "musique_16k_256.jsonl")
        mus_rows = _shard_rows(mus_all, shard_idx, num_shards, args.musique_max_items)

        dense_spec = LoopInterventionSpec(
            name="dense_1r",
            description="Dense full causal attention (mode=dense, num_rounds=1)",
            mode="dense",
            num_rounds=1,
            clear_round_budgets=True,
        )
        base_override_cfg = {
            "mode": "one_shot_sparse",
            "num_rounds": 1,
            "r_block": 4,
            "n_sink": 4,
            "w_local": 64,
            "B_total": 512,
            "exact_qk_agg": "prob_max",
            "progressive_lse": False,
        }
        arm_specs: list[tuple[str, str, dict[str, Any] | None]] = [
            ("P2-0a_seed42", str(pilot_dir / "P2-0a_seed42" / f"ckpt_step_{args.step}"), None),
            ("P2-0d_seed42", str(pilot_dir / "P2-0d_seed42" / f"ckpt_step_{args.step}"), None),
            ("base", "base", base_override_cfg),
        ]

        for arm_label, ckpt_arg, override_cfg in arm_specs:
            model, geom = load_model_and_geometry(
                ckpt_arg,
                device=device,
                base_model_id=args.base_model_id,
                dtype=dtype,
                strict_sha=not args.no_strict_sha,
                override_loop_config=override_cfg,
            )
            tail_window = int(geom.get("tail_window", args.tail_window))

            # 1) Sparse native mode + gold-microblock retrieval recall capture
            sparse_preds, recall_recs = _run_musique_open_on_loaded_model(
                model,
                tok,
                mus_rows,
                eos_ids=eos_ids,
                device=device,
                tail_window=tail_window,
                prefill_chunk_size=int(args.prefill_chunk_size),
                long_batch_size=int(args.long_batch_size),
                capture_gold_recall=True,
            )

            # 2) Dense full-attention upper bound on the exact same weights
            with loop_intervention_context(model, dense_spec):
                dense_preds, _ = _run_musique_open_on_loaded_model(
                    model,
                    tok,
                    mus_rows,
                    eos_ids=eos_ids,
                    device=device,
                    tail_window=tail_window,
                    prefill_chunk_size=int(args.prefill_chunk_size),
                    long_batch_size=int(args.long_batch_size),
                    capture_gold_recall=False,
                )

            shard_out["diag_c"][arm_label] = {
                "checkpoint": ckpt_arg,
                "sparse_preds": sparse_preds,
                "dense_preds": dense_preds,
                "gold_recall_records": recall_recs,
            }
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    out_p = Path(args.shard_out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(shard_out, ensure_ascii=False), encoding="utf-8")


# ==============================================================================
# Multi-GPU Orchestration & Aggregation
# ==============================================================================


def _parse_diagnostics(raw: str) -> list[str]:
    if raw.strip().lower() == "all":
        return ["A", "B", "C"]
    out = [x.strip().upper() for x in raw.split(",") if x.strip()]
    invalid = [x for x in out if x not in {"A", "B", "C"}]
    if invalid:
        raise ValueError(f"Invalid --diagnostics entries: {invalid}; valid are A, B, C, or 'all'")
    return out


def _parse_diag_a_modes(raw: str) -> list[str]:
    if raw.strip().lower() == "all":
        return list(ALL_DIAG_A_MODE_ORDER)
    if raw.strip().lower() == "core":
        return list(CORE_DIAG_A_MODE_ORDER)
    out = [x.strip() for x in raw.split(",") if x.strip()]
    invalid = [x for x in out if x not in DIAG_A_MODES]
    if invalid:
        raise ValueError(f"Unknown --diag_a_modes: {invalid}. Valid: {list(DIAG_A_MODES)}")
    return out


def aggregate_all_diagnostics(
    shard_payloads: Sequence[dict[str, Any]],
    *,
    diags: Sequence[str],
    vt_topo_map: dict[str, dict[str, Any]],
    out_dir: Path,
    n_resamples: int = 4000,
    seed: int = 0,
) -> dict[str, Any]:
    """Merge all shard outputs into the final `wave1_causal_diagnostics.json` metrics dict."""
    metrics: dict[str, Any] = {}

    # ---------------- Diagnostic A ----------------
    if "A" in diags:
        merged_a: dict[str, dict[str, Any]] = {}
        seeds_present = sorted({s for sp in shard_payloads for s in sp.get("diag_a", {})}, key=int)
        for s_str in seeds_present:
            modes_merged: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
            parity_checked = 0
            parity_matched = 0
            ckpt_path = ""
            for sp in shard_payloads:
                s_data = sp.get("diag_a", {}).get(s_str)
                if not s_data:
                    continue
                if not ckpt_path:
                    ckpt_path = str(s_data.get("checkpoint", ""))
                pc = s_data.get("parity_check")
                if pc:
                    parity_checked += int(pc["n_checked"])
                    parity_matched += int(pc["n_exact_pred_match"])
                for mname, preds in s_data.get("modes", {}).items():
                    modes_merged[mname].extend(preds)

            mode_summaries: dict[str, Any] = {}
            for mname, preds in modes_merged.items():
                preds.sort(key=lambda r: r["row_id"])
                _write_jsonl(out_dir / "diag_a" / f"P2-0a_seed{s_str}_{mname}_preds.jsonl", preds)
                mode_summaries[mname] = {
                    "description": DIAG_A_MODES[mname].description,
                    **summarize_vt_preds_by_slice(preds, vt_topo_map),
                }

            contrasts: dict[str, Any] = {}
            contrast_specs = [
                ("delta_i_minus_ii", "t2_normal", "t2_bq_zero", 10),
                ("delta_i_minus_iib", "t2_normal", "t2_partition_identity", 20),
                ("delta_i_minus_iii", "t2_normal", "t1_oneshot_512", 30),
                ("delta_iib_minus_iii", "t2_partition_identity", "t1_oneshot_512", 40),
                ("delta_iv_minus_i", "t3_iso_256_128_128", "t2_normal", 50),
                ("delta_va_minus_i", "t3_const_256x3", "t2_normal", 60),
                ("delta_vb_minus_i", "t4_const_256x4", "t2_normal", 70),
            ]
            for cname, ma, mb, off in contrast_specs:
                if ma in modes_merged and mb in modes_merged:
                    contrasts[cname] = compare_vt_modes_bootstrap(
                        modes_merged[ma],
                        modes_merged[mb],
                        vt_topo_map,
                        n_resamples=n_resamples,
                        seed=seed + int(s_str) * 100 + off,
                    )

            merged_a[s_str] = {
                "checkpoint": ckpt_path,
                "t2_normal_disk_parity": (
                    {"n_checked": parity_checked, "n_exact_pred_match": parity_matched}
                    if parity_checked > 0
                    else None
                ),
                "modes": mode_summaries,
                "contrasts": contrasts,
                "_raw_modes": modes_merged,
            }

        # Seed-averaged contrasts across all available seeds
        seed_avg_contrasts: dict[str, Any] = {}
        for cname, ma, mb, off in [
            ("delta_i_minus_ii", "t2_normal", "t2_bq_zero", 110),
            ("delta_i_minus_iib", "t2_normal", "t2_partition_identity", 120),
            ("delta_i_minus_iii", "t2_normal", "t1_oneshot_512", 130),
            ("delta_iib_minus_iii", "t2_partition_identity", "t1_oneshot_512", 140),
            ("delta_iv_minus_i", "t3_iso_256_128_128", "t2_normal", 150),
            ("delta_va_minus_i", "t3_const_256x3", "t2_normal", 160),
            ("delta_vb_minus_i", "t4_const_256x4", "t2_normal", 170),
        ]:
            runs_a = [merged_a[s]["_raw_modes"][ma] for s in seeds_present if ma in merged_a[s]["_raw_modes"]]
            runs_b = [merged_a[s]["_raw_modes"][mb] for s in seeds_present if mb in merged_a[s]["_raw_modes"]]
            if runs_a and runs_b and len(runs_a) == len(runs_b):
                seed_avg_contrasts[cname] = compare_vt_modes_seed_averaged_bootstrap(
                    runs_a, runs_b, vt_topo_map, n_resamples=n_resamples, seed=seed + off
                )

        per_seed_clean = {
            s: {k: v for k, v in d.items() if k != "_raw_modes"} for s, d in merged_a.items()
        }
        metrics["diagnostic_a_causal_loop"] = {
            "preregistered_causal_readout": {
                "primary_contrast": "delta_i_minus_iib (t2_normal - t2_partition_identity)",
                "primary_slice": "clean_all_k_5_to_8",
                "description": (
                    "Pre-registered causal readout per opus-verifier #73: Delta(i - ii-b) on CLEAN_ALL k=5..8 "
                    "measures inference-time multi-round value-conditioned looping vs exact Top-512 partition "
                    "identity on identical backbone weights without T=1 geometry shift."
                ),
                "seed_averaged": seed_avg_contrasts.get("delta_i_minus_iib", {}).get("clean_all_k_5_to_8"),
                "per_seed": {
                    s: per_seed_clean[s]["contrasts"].get("delta_i_minus_iib", {}).get("clean_all_k_5_to_8")
                    for s in seeds_present
                },
            },
            "seed_averaged_contrasts": seed_avg_contrasts,
            "per_seed": per_seed_clean,
        }

    # ---------------- Diagnostic B ----------------
    if "B" in diags:
        vt_p_all: list[dict[str, Any]] = []
        mus_p_all: list[dict[str, Any]] = []
        pg19_p_all: list[dict[str, Any]] = []
        e2e_idx: list[dict[str, Any]] = []
        e2e_ex: list[dict[str, Any]] = []
        idxkl_ckpt = ""
        for sp in shard_payloads:
            bd = sp.get("diag_b", {})
            if not bd:
                continue
            if not idxkl_ckpt:
                idxkl_ckpt = str(bd.get("checkpoint", ""))
            vt_p_all.extend(bd.get("vt_final_16k_probe", []))
            mus_p_all.extend(bd.get("musique_16k_probe", []))
            pg19_p_all.extend(bd.get("pg19_val_128k_probe", []))
            e2e_idx.extend(bd.get("vt_e2e_indexer_preds", []))
            e2e_ex.extend(bd.get("vt_e2e_exact_qk_preds", []))

        vt_p_all.sort(key=lambda r: str(r.get("row_id", "")))
        mus_p_all.sort(key=lambda r: str(r.get("row_id", "")))
        pg19_p_all.sort(key=lambda r: str(r.get("seq_id", "")))
        e2e_idx.sort(key=lambda r: str(r["row_id"]))
        e2e_ex.sort(key=lambda r: str(r["row_id"]))

        if e2e_idx:
            _write_jsonl(out_dir / "diag_b" / "idxkl_vt_e2e_indexer_preds.jsonl", e2e_idx)
        if e2e_ex:
            _write_jsonl(out_dir / "diag_b" / "idxkl_vt_e2e_exact_qk_preds.jsonl", e2e_ex)

        e2e_summary: dict[str, Any] = {}
        if e2e_idx and e2e_ex:
            e2e_summary = {
                "router_indexer": summarize_vt_preds_by_slice(e2e_idx, vt_topo_map),
                "router_exact_qk": summarize_vt_preds_by_slice(e2e_ex, vt_topo_map),
                "delta_indexer_minus_exact_qk": compare_vt_modes_bootstrap(
                    e2e_idx, e2e_ex, vt_topo_map, n_resamples=n_resamples, seed=seed + 200
                ),
            }

        metrics["diagnostic_b_idxkl_probe"] = {
            "checkpoint": idxkl_ckpt,
            "metric_definitions": {
                "rho_1_and_rho_2": "Teacher prob_max mass recall: E[sum_{b in S_t^stu} t_sc(b) / sum_{b in S_t^tea} t_sc(b)]",
                "top64_overlap_1_and_2": "Teacher-vs-student Top-64 block recall/overlap: E[|S_t^tea & S_t^stu| / |S_t^tea|]",
                "teacher_student_jaccard_1_and_2": "Teacher-vs-student Top-64 Jaccard: E[|S_t^tea & S_t^stu| / |S_t^tea | S_t^stu|]",
                "r1_vs_r2_unmasked_jaccard": "R1-vs-R2 query shift Jaccard(S_1, Top64(sc_2, cand)) before disjoint masking",
            },
            "heldout_16k_vt_final": aggregate_indexer_probe_records(vt_p_all),
            "heldout_16k_musique": aggregate_indexer_probe_records(mus_p_all),
            "nontiled_128k_pg19_val": {
                **aggregate_indexer_probe_records(pg19_p_all),
                "sequences_provenance": [
                    {
                        "seq_id": r["seq_id"],
                        "source": r["source"],
                        "n_books": r["n_books"],
                        "tiled": r["tiled"],
                        "doc_ids": r["doc_ids"],
                        "mean_rho_1": r["mean_rho_1"],
                        "mean_rho_2": r["mean_rho_2"],
                        "mean_top64_overlap_1": r["mean_top64_overlap_1"],
                        "mean_top64_overlap_2": r["mean_top64_overlap_2"],
                    }
                    for r in pg19_p_all
                ],
            },
            "e2e_vt_final_indexer_vs_exact_qk": e2e_summary,
        }

    # ---------------- Diagnostic C ----------------
    if "C" in diags:
        arms_present = sorted({a for sp in shard_payloads for a in sp.get("diag_c", {})})
        c_arms_out: dict[str, Any] = {}
        raw_c: dict[str, dict[str, list[dict[str, Any]]]] = {}
        for arm_label in arms_present:
            sp_preds: list[dict[str, Any]] = []
            dn_preds: list[dict[str, Any]] = []
            rec_recs: list[dict[str, Any]] = []
            ckpt_str = ""
            for sp in shard_payloads:
                ad = sp.get("diag_c", {}).get(arm_label)
                if not ad:
                    continue
                if not ckpt_str:
                    ckpt_str = str(ad.get("checkpoint", ""))
                sp_preds.extend(ad.get("sparse_preds", []))
                dn_preds.extend(ad.get("dense_preds", []))
                rec_recs.extend(ad.get("gold_recall_records", []))

            sp_preds.sort(key=lambda r: r["row_id"])
            dn_preds.sort(key=lambda r: r["row_id"])
            rec_recs.sort(key=lambda r: r["row_id"])
            raw_c[arm_label] = {"sparse": sp_preds, "dense": dn_preds}

            _write_jsonl(out_dir / "diag_c" / f"musique_{arm_label}_sparse_preds.jsonl", sp_preds)
            _write_jsonl(out_dir / "diag_c" / f"musique_{arm_label}_dense_preds.jsonl", dn_preds)

            def _mus_stats(recs: Sequence[dict[str, Any]]) -> dict[str, Any]:
                if not recs:
                    return {"n": 0, "open_em": 0.0, "open_f1": 0.0}
                return {
                    "n": len(recs),
                    "open_em": round(float(np.mean([r["em_open"] for r in recs])), 6),
                    "open_f1": round(float(np.mean([r["f1_open"] for r in recs])), 6),
                }

            delta_dense_vs_sparse: dict[str, Any] = {}
            if sp_preds and dn_preds:
                f1_d, f1_s, cids = _align_item_scores(dn_preds, sp_preds, "f1_open", cluster_key="musique_dev_id")
                em_d, em_s, _ = _align_item_scores(dn_preds, sp_preds, "em_open", cluster_key="musique_dev_id")
                delta_dense_vs_sparse = {
                    "f1": paired_cluster_bootstrap(f1_d, f1_s, cids, n_resamples=n_resamples, seed=seed + 300),
                    "em": paired_cluster_bootstrap(em_d, em_s, cids, n_resamples=n_resamples, seed=seed + 301),
                }

            c_arms_out[arm_label] = {
                "checkpoint": ckpt_str,
                "sparse_b512": _mus_stats(sp_preds),
                "dense_full_attn": _mus_stats(dn_preds),
                "delta_dense_minus_sparse": delta_dense_vs_sparse,
                "gold_microblock_recall": aggregate_gold_recall_records(rec_recs),
            }

        cross_arm: dict[str, Any] = {}
        if "P2-0a_seed42" in raw_c and "P2-0d_seed42" in raw_c:
            for mkey, off in (("dense", 310), ("sparse", 320)):
                ra = raw_c["P2-0a_seed42"][mkey]
                rd = raw_c["P2-0d_seed42"][mkey]
                if ra and rd:
                    f1_a, f1_d, cids = _align_item_scores(ra, rd, "f1_open", cluster_key="musique_dev_id")
                    em_a, em_d, _ = _align_item_scores(ra, rd, "em_open", cluster_key="musique_dev_id")
                    cross_arm[f"P2-0a_minus_P2-0d_{mkey}"] = {
                        "f1": paired_cluster_bootstrap(f1_a, f1_d, cids, n_resamples=n_resamples, seed=seed + off),
                        "em": paired_cluster_bootstrap(em_a, em_d, cids, n_resamples=n_resamples, seed=seed + off + 1),
                    }

        metrics["diagnostic_c_musique_dense_and_recall"] = {
            "arms": c_arms_out,
            "cross_arm_comparisons": cross_arm,
        }

    return metrics


def run_multi_gpu_diagnostics(args: argparse.Namespace) -> dict[str, Any]:
    """Fan out sharded workers across validated GPUs `{3,4,5,6,7}`, then merge and write report JSON."""
    t0 = time.monotonic()
    gpus = parse_and_validate_gpus(args.gpus)
    diags = _parse_diagnostics(args.diagnostics)
    modes_a = _parse_diag_a_modes(args.diag_a_modes)

    pilot_dir = Path(args.pilot_dir)
    eval_dir = Path(args.data_dir) / "eval"
    out_dir = Path(args.out_dir)
    out_json = Path(args.out_json)

    # Validate required input files & checkpoints up front (CPU-only, fails fast even in --dry_run)
    vt_path = eval_dir / "vt_final_800.jsonl"
    mus_path = eval_dir / "musique_16k_256.jsonl"
    if not vt_path.is_file():
        raise FileNotFoundError(f"Missing {vt_path}")
    if not mus_path.is_file():
        raise FileNotFoundError(f"Missing {mus_path}")

    seeds_a = [int(s.strip()) for s in args.diag_a_seeds.split(",") if s.strip()]
    req_ckpts: list[Path] = []
    if "A" in diags:
        for s in seeds_a:
            req_ckpts.append(pilot_dir / f"P2-0a_seed{s}" / f"ckpt_step_{args.step}")
    if "B" in diags:
        req_ckpts.append(pilot_dir / "idxkl_smoke_seed42" / f"ckpt_step_{args.idxkl_step}")
    if "C" in diags:
        req_ckpts.append(pilot_dir / "P2-0a_seed42" / f"ckpt_step_{args.step}")
        req_ckpts.append(pilot_dir / "P2-0d_seed42" / f"ckpt_step_{args.step}")
    for cp in req_ckpts:
        if not (cp / "loop_geometry.json").is_file():
            raise FileNotFoundError(f"Missing required checkpoint loop_geometry.json at {cp}")

    tok = AutoTokenizer.from_pretrained(args.base_model_id, local_files_only=True)
    vt_rows = _read_jsonl(vt_path)
    vt_topo_map = build_vt_topology_map(vt_rows, tok)

    topo_counts = {
        sname: sum(1 for m in vt_topo_map.values() if fn(m))
        for sname, fn in VT_SLICE_FILTERS.items()
    }

    pg19_cache_path: Path | None = None
    pg19_plan: list[dict[str, Any]] = []
    if "B" in diags and int(args.b_pg19_128k_n) > 0:
        pg19_seqs = build_nontiled_pg19_val_128k_sequences(
            tok, n_seqs=int(args.b_pg19_128k_n), seq_len=int(args.b_pg19_seq_len)
        )
        pg19_plan = [
            {"seq_id": s["seq_id"], "source": s["source"], "n_books": s["n_books"], "len": len(s["input_ids"])}
            for s in pg19_seqs
        ]
        if not args.dry_run:
            out_dir.mkdir(parents=True, exist_ok=True)
            pg19_cache_path = out_dir / "pg19_val_128k_cache.json"
            pg19_cache_path.write_text(json.dumps(pg19_seqs, ensure_ascii=False), encoding="utf-8")

    if args.dry_run:
        plan = {
            "dry_run": True,
            "gpus": list(gpus),
            "diagnostics": diags,
            "diag_a_seeds": seeds_a,
            "diag_a_modes": modes_a,
            "vt_final_slice_counts": topo_counts,
            "pg19_val_128k_plan": pg19_plan,
            "required_checkpoints_verified": [str(p) for p in req_ckpts],
            "out_json": str(out_json),
        }
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return plan

    out_dir.mkdir(parents=True, exist_ok=True)
    shards_dir = out_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    num_shards = len(gpus)
    procs: list[tuple[int, subprocess.Popen[bytes], Path]] = []
    for shard_idx, gpu_id in enumerate(gpus):
        shard_out = shards_dir / f"shard_{shard_idx}_of_{num_shards}.json"
        cmd = [
            PY_BIN,
            str(Path(__file__).resolve()),
            "--pilot_dir", str(pilot_dir),
            "--data_dir", str(args.data_dir),
            "--out_dir", str(out_dir),
            "--out_json", str(out_json),
            "--diagnostics", ",".join(diags),
            "--diag_a_seeds", ",".join(str(s) for s in seeds_a),
            "--diag_a_modes", ",".join(modes_a),
            "--step", str(args.step),
            "--idxkl_step", str(args.idxkl_step),
            "--t3_t4_max_items", str(args.t3_t4_max_items),
            "--b_vt_probe_n", str(args.b_vt_probe_n),
            "--b_musique_probe_n", str(args.b_musique_probe_n),
            "--b_pg19_128k_n", str(args.b_pg19_128k_n),
            "--b_pg19_seq_len", str(args.b_pg19_seq_len),
            "--b_eval_tail_q", str(args.b_eval_tail_q),
            "--b_vt_e2e_n", str(args.b_vt_e2e_n),
            "--tail_window", str(args.tail_window),
            "--prefill_chunk_size", str(args.prefill_chunk_size),
            "--long_batch_size", str(args.long_batch_size),
            "--seed", str(args.seed),
            "--base_model_id", str(args.base_model_id),
            "--shard_idx", str(shard_idx),
            "--num_shards", str(num_shards),
            "--shard_out", str(shard_out),
        ]
        if args.vt_max_items is not None:
            cmd.extend(["--vt_max_items", str(args.vt_max_items)])
        if args.musique_max_items is not None:
            cmd.extend(["--musique_max_items", str(args.musique_max_items)])
        if not args.reuse_existing_t2:
            cmd.append("--no_reuse_existing_t2")
        if args.no_strict_sha:
            cmd.append("--no_strict_sha")
        if args.no_tf32:
            cmd.append("--no_tf32")
        if pg19_cache_path is not None:
            cmd.extend(["--pg19_128k_cache", str(pg19_cache_path)])

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        env["HF_HUB_OFFLINE"] = "1"
        log_path = shards_dir / f"shard_{shard_idx}_gpu{gpu_id}.log"
        log_f = log_path.open("wb")
        proc = subprocess.Popen(cmd, cwd=str(_REPO_ROOT), env=env, stdout=log_f, stderr=subprocess.STDOUT)
        procs.append((gpu_id, proc, shard_out))
        log_f.close()

    failed: list[tuple[int, int]] = []
    for gpu_id, proc, _ in procs:
        rc = proc.wait()
        if rc != 0:
            failed.append((gpu_id, rc))
    if failed:
        raise RuntimeError(f"Diagnostic shard workers failed on GPUs: {failed}. Inspect logs in {shards_dir}")

    shard_payloads = [json.loads(p.read_text(encoding="utf-8")) for _, _, p in procs]
    metrics = aggregate_all_diagnostics(
        shard_payloads,
        diags=diags,
        vt_topo_map=vt_topo_map,
        out_dir=out_dir,
        n_resamples=int(args.n_resamples),
        seed=int(args.seed),
    )
    metrics["vt_final_slice_counts"] = topo_counts

    # Remove large tokenized 128K scratch cache after workers finish
    if pg19_cache_path is not None and pg19_cache_path.is_file():
        pg19_cache_path.unlink()

    wall = time.monotonic() - t0
    report = collect_repro_metadata(
        command=sys.argv,
        seed=int(args.seed),
        wall_time_sec=wall,
        metrics=metrics,
        base_model_sha=resolve_local_base_model_sha(args.base_model_id),
        cuda_visible_devices=",".join(str(g) for g in gpus),
        gpu_info_override=query_allowed_gpu_info(gpus),
    )
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[diag_p20_wave1_causal] Finished in {wall:.1f}s -> {out_json}")
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Post-Wave-2 Causal & Mechanism Diagnostics (GPUs 3-7 ONLY)")
    ap.add_argument("--gpus", default="3,4,5,6,7", help="Allowed GPUs strictly within {3,4,5,6,7}")
    ap.add_argument("--diagnostics", default="all", help="Comma-separated A,B,C or 'all'")
    ap.add_argument("--pilot_dir", default="runs/p20_pilot", help="Pilot root containing P2-0a/P2-0d/idxkl_smoke runs")
    ap.add_argument("--data_dir", default="data/p20_16k_v1", help="Dataset root containing eval/*.jsonl")
    ap.add_argument("--out_dir", default="runs/p20_pilot/wave1_causal_diag", help="Intermediate shards & per-mode preds")
    ap.add_argument("--out_json", default="runs/p20_pilot/wave1_causal_diagnostics.json", help="Final summary JSON path")
    ap.add_argument("--step", type=int, default=240, help="Checkpoint step for P2-0a/P2-0d")
    ap.add_argument("--idxkl_step", type=int, default=200, help="Checkpoint step for idxkl_smoke_seed42")
    # Diagnostic A flags
    ap.add_argument("--diag_a_seeds", default="42,43", help="Comma-separated P2-0a seeds for Diagnostic A")
    ap.add_argument("--diag_a_modes", default="all", help="Comma-separated Diag A modes, 'core', or 'all'")
    ap.add_argument("--vt_max_items", type=int, default=None, help="Optional cap on vt_final_800 for core Diag A modes (default: all 800)")
    ap.add_argument("--t3_t4_max_items", type=int, default=200, help="Item cap on vt_final_800 for T=3/T=4 extrapolation modes (0=all 800)")
    ap.add_argument(
        "--no_reuse_existing_t2",
        dest="reuse_existing_t2",
        action="store_false",
        default=True,
        help="Re-run (i) t2_normal live instead of reusing eval_step_240/vt_final_800_preds.jsonl with live parity check",
    )
    # Diagnostic B flags
    ap.add_argument("--b_vt_probe_n", type=int, default=16, help="Held-out 16K vt_final rows for IdxKL probe")
    ap.add_argument("--b_musique_probe_n", type=int, default=8, help="Held-out 16K musique rows for IdxKL probe")
    ap.add_argument("--b_pg19_128k_n", type=int, default=4, help="Non-tiled book-disjoint 128K PG19-val contexts")
    ap.add_argument("--b_pg19_seq_len", type=int, default=131_072, help="Sequence length for PG19-val long-context probe")
    ap.add_argument("--b_eval_tail_q", type=int, default=256, help="Number of tail queries evaluated per sequence in IdxKL probe")
    ap.add_argument("--b_vt_e2e_n", type=int, default=200, help="End-to-end vt_final rows for router_type=indexer vs exact_qk")
    # Diagnostic C flags
    ap.add_argument("--musique_max_items", type=int, default=None, help="Optional cap on musique_16k_256 (default: all 256)")
    # Shared inference/bootstrap flags
    ap.add_argument("--tail_window", type=int, default=DEFAULT_TAIL_WINDOW)
    ap.add_argument("--prefill_chunk_size", type=int, default=DEFAULT_PREFILL_CHUNK)
    ap.add_argument("--long_batch_size", type=int, default=4)
    ap.add_argument("--n_resamples", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--base_model_id", default=DEFAULT_MODEL_ID)
    ap.add_argument("--no_strict_sha", action="store_true")
    ap.add_argument("--no_tf32", action="store_true")
    ap.add_argument("--dry_run", action="store_true", help="CPU-only validation & plan printout (zero GPU contact)")
    # Internal worker flags
    ap.add_argument("--shard_idx", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--shard_out", default=None)
    ap.add_argument("--pg19_128k_cache", default=None)
    return ap


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.shard_out is not None:
        run_single_shard_worker(args)
    else:
        run_multi_gpu_diagnostics(args)


if __name__ == "__main__":
    main()
