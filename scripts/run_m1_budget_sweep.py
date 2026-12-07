#!/usr/bin/env python3
"""Gate P2-0 v4.0 Milestone M1: Budget Sweep + seed43 A5/A6 Replication + Wave-2 Loop-Off (`#84`).

Runs strictly on allowed GPUs `{3,4,5,6,7}` (`CUDA_DEVICE_ORDER=PCI_BUS_ID`, hard-rejecting `0,1,2`),
offline (`HF_HUB_OFFLINE=1`), without mutating `data/p20_16k_v1/` or `runs/p20_pilot/`.

Executes all three M1 evaluations on `vt_final_800.jsonl` first `N` items (default `400`, sharded across
5 GPUs, loading each of the 6 checkpoints ONCE per GPU to eliminate reload overhead):
  - **M1-A (`seed43` A5 & A6 replication)**:
      * `A5 @ B=128`: `P2-0a_s43` (`T=1 Top-128`, `T=2 (64,64) normal`, `T=2 (64,64) partition_identity`),
        `P2-0d_s43` (`T=1 Top-128`) — full slices, `any_layer_all_hops_coverage`, `mean_layer_union_hop_recall`,
        covered/uncovered accuracy, and `cos(q1, q2)` / `||Δq||/||q||`.
      * `A6 q_proj graft` (`T=1 Top-512`, swapping ONLY the 8 patched global layers' `self_attn.q_proj.weight`):
        `P2-0d_s43 native`, `P2-0a_s43 native (T=1)`, `(a) P2-0d_s43 + base q_proj`,
        `(b) P2-0a_s43 + P2-0d_s43 q_proj`, `(c) P2-0a_s43 + base q_proj`.
  - **M1-B (Full Budget Curve `B ∈ {64, 128, 256, 512, 1024}`)**:
      * `T=1` one-shot Top-`B` across ALL 4 Wave-1 checkpoints (`P2-0a_s42`, `P2-0a_s43`, `P2-0d_s42`, `P2-0d_s43`),
        recording full accuracy slices, gold-hop coverage, covered/uncovered accuracy, decoy-dilution deltas,
        and recommended tight budget `B*` targeting one-shot all-hop coverage `~0.50–0.60`.
  - **M1-C (Wave-2 Causal Closure)**:
      * `P2-0b_s42` (`M5_headonly`) and `P2-0c_s42` (`Folded-R`): `T=2 (256,256)` normal vs `T=1 Top-512` (loop-off),
        plus gold-hop coverage, covered/uncovered accuracy, `cos(q1, q2)`, and `||Δq||/||q||`.

Outputs written strictly under `runs/m1_budget_sweep/` (`summary.json`, `metrics.jsonl`, `preds/`, `shards/`).
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoTokenizer

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.diag_p20_wave1_causal import (
    LoopInterventionSpec,
    _GoldMicroblockRecallCollector,
    _get_eos_ids,
    build_vt_topology_map,
    compare_vt_modes_bootstrap,
    compare_vt_modes_seed_averaged_bootstrap,
    greedy_generate_batched_exact_with_recall,
    loop_intervention_context,
    summarize_vt_preds_by_slice,
)
from scripts.eval_p20_pilot import (
    DEFAULT_MODEL_ID,
    DEFAULT_PREFILL_CHUNK,
    DEFAULT_TAIL_WINDOW,
    PY_BIN,
    _iter_exact_length_batches,
    _read_jsonl,
    _shard_rows,
    _write_jsonl,
    assert_cuda_env_allowed,
    collect_repro_metadata,
    load_model_and_geometry,
    parse_and_validate_gpus,
    query_allowed_gpu_info,
    resolve_local_base_model_sha,
    score_vt_prediction,
)
from src.models.loop_attention import LoopAttention
from src.models.qwen35_patch import get_loop_attention_layers

BUDGET_CURVE_DEFAULT: tuple[int, ...] = (64, 128, 256, 512, 1024)
CHECKPOINT_GROUPS_ORDER: tuple[str, ...] = (
    "P2-0a_seed43",
    "P2-0d_seed43",
    "P2-0a_seed42",
    "P2-0d_seed42",
    "P2-0b_seed42",
    "P2-0c_seed42",
)
KEY_SLICES: tuple[str, ...] = (
    "all",
    "k_ge_3",
    "k_2_to_4",
    "k_5_to_8",
    "clean_all_k_ge_3",
    "clean_all_k_5_to_8",
    "polluted_k_ge_3",
    "polluted_k_5_to_8",
)


# ==============================================================================
# Repro Metadata Helpers (`conda_env` + deterministic `code_sha256`)
# ==============================================================================


def detect_conda_env() -> str:
    """Detect active Conda environment cleanly from `sys.executable` (never misreporting 'base')."""
    exe_path = Path(sys.executable).resolve()
    if exe_path.parent.name == "bin" and exe_path.parent.parent.parent.name == "envs":
        return exe_path.parent.parent.name
    env_name = os.environ.get("CONDA_DEFAULT_ENV", "").strip()
    return env_name or exe_path.parent.parent.name


def compute_code_sha256(repo_root: Path = _REPO_ROOT) -> str:
    """Deterministic SHA-256 over all `.py` files under `src/` and `scripts/`."""
    h = hashlib.sha256()
    files: list[Path] = []
    for sub in ("src", "scripts"):
        d = repo_root / sub
        if d.is_dir():
            files.extend(p for p in d.rglob("*.py") if "__pycache__" not in p.parts)
    for p in sorted(files, key=lambda x: x.relative_to(repo_root).as_posix()):
        rel = p.relative_to(repo_root).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(b"\x00")
        h.update(p.read_bytes())
        h.update(b"\x00")
    return h.hexdigest()


# ==============================================================================
# Base & Checkpoint `q_proj` Weight Extraction + Reversible Graft Context
# ==============================================================================


def resolve_local_hf_snapshot_dir(model_id: str = DEFAULT_MODEL_ID) -> Path:
    """Locate offline HF cache snapshot directory for `model_id` (read-only)."""
    safe_dir = f"models--{model_id.replace('/', '--')}"
    candidates = [
        Path(os.environ.get("HF_HUB_CACHE", str(Path.home() / ".cache" / "huggingface" / "hub"))) / safe_dir,
        Path.home() / ".cache" / "huggingface" / "hub" / safe_dir,
    ]
    for root in candidates:
        ref_main = root / "refs" / "main"
        if ref_main.is_file():
            sha = ref_main.read_text(encoding="utf-8").strip()
            snap = root / "snapshots" / sha
            if snap.is_dir():
                return snap
        snaps = root / "snapshots"
        if snaps.is_dir():
            dirs = sorted(p for p in snaps.iterdir() if p.is_dir())
            if dirs:
                return dirs[-1]
    raise FileNotFoundError(f"Could not locate local offline HF cache snapshot for {model_id!r}")


def load_base_global_qproj_weights(
    layer_indices: Sequence[int],
    model_id: str = DEFAULT_MODEL_ID,
) -> dict[int, torch.Tensor]:
    """Read ONLY the global layers' `q_proj.weight` tensors from local HF safetensors cache."""
    snap_dir = resolve_local_hf_snapshot_dir(model_id)
    index_file = snap_dir / "model.safetensors.index.json"
    single_file = snap_dir / "model.safetensors"
    out: dict[int, torch.Tensor] = {}

    if index_file.is_file():
        idx_data = json.loads(index_file.read_text(encoding="utf-8"))
        weight_map: dict[str, str] = idx_data["weight_map"]
        by_shard: dict[str, list[tuple[int, str]]] = {}
        for lidx in layer_indices:
            cand_keys = (
                f"model.language_model.layers.{lidx}.self_attn.q_proj.weight",
                f"model.layers.{lidx}.self_attn.q_proj.weight",
                f"layers.{lidx}.self_attn.q_proj.weight",
            )
            found_key = next((k for k in cand_keys if k in weight_map), None)
            if found_key is None:
                raise KeyError(f"Layer {lidx} q_proj.weight not found in {index_file}")
            by_shard.setdefault(weight_map[found_key], []).append((int(lidx), found_key))
        for shard_name, items in by_shard.items():
            with safe_open(str(snap_dir / shard_name), framework="pt", device="cpu") as f:
                for lidx, key in items:
                    out[lidx] = f.get_tensor(key).clone()
    elif single_file.is_file():
        with safe_open(str(single_file), framework="pt", device="cpu") as f:
            keys = set(f.keys())
            for lidx in layer_indices:
                cand_keys = (
                    f"model.language_model.layers.{lidx}.self_attn.q_proj.weight",
                    f"model.layers.{lidx}.self_attn.q_proj.weight",
                    f"layers.{lidx}.self_attn.q_proj.weight",
                )
                found_key = next((k for k in cand_keys if k in keys), None)
                if found_key is None:
                    raise KeyError(f"Layer {lidx} q_proj.weight not found in {single_file}")
                out[int(lidx)] = f.get_tensor(found_key).clone()
    else:
        raise FileNotFoundError(f"No safetensors weights found in {snap_dir}")

    return out


def load_ckpt_global_qproj_weights(
    ckpt_dir: Path,
    layer_indices: Sequence[int],
) -> dict[int, torch.Tensor]:
    """Read ONLY the global layers' `q_proj.weight` tensors from a saved `ckpt_step_*/model.pt`."""
    weights_path = ckpt_dir / "model.pt" if ckpt_dir.is_dir() else ckpt_dir
    sd = torch.load(weights_path, map_location="cpu", weights_only=True)
    out: dict[int, torch.Tensor] = {}
    for lidx in layer_indices:
        cand_keys = (
            f"model.layers.{lidx}.self_attn.q_proj.weight",
            f"model.language_model.layers.{lidx}.self_attn.q_proj.weight",
            f"layers.{lidx}.self_attn.q_proj.weight",
        )
        found_key = next((k for k in cand_keys if k in sd), None)
        if found_key is None:
            raise KeyError(f"Layer {lidx} q_proj.weight not found in {weights_path}")
        out[int(lidx)] = sd[found_key].detach().cpu().clone()
    del sd
    return out


@contextlib.contextmanager
def qproj_graft_context(
    model: nn.Module,
    replacement_qproj: dict[int, torch.Tensor],
) -> Iterator[dict[str, float]]:
    """Temporarily replace ONLY the 8 global layers' `self_attn.q_proj.weight`, restoring bit-for-bit on exit."""
    layers = get_loop_attention_layers(model)
    saved: list[tuple[torch.Tensor, torch.Tensor]] = []
    rel_diffs: dict[str, float] = {}
    with torch.no_grad():
        for m in layers:
            lidx = int(m.layer_idx)
            if lidx not in replacement_qproj:
                raise KeyError(f"Missing replacement q_proj.weight for layer {lidx}")
            w_param = m.q_proj.weight
            orig = w_param.detach().clone()
            rep = replacement_qproj[lidx].to(device=w_param.device, dtype=w_param.dtype)
            if rep.shape != w_param.shape:
                raise ValueError(f"Shape mismatch at L{lidx}: replacement {tuple(rep.shape)} != {tuple(w_param.shape)}")
            rel_d = float((orig.float() - rep.float()).norm().item() / max(1e-12, rep.float().norm().item()))
            rel_diffs[f"L{lidx}"] = round(rel_d, 6)
            saved.append((w_param, orig))
            w_param.copy_(rep)
    try:
        yield rel_diffs
    finally:
        with torch.no_grad():
            for w_param, orig in saved:
                w_param.copy_(orig)


# ==============================================================================
# Query Shift Telemetry (`cos(q̃_1, q̃_2)`, `cos(q_norm_1, q_norm_2)`, `||Δq||/||q||`)
# ==============================================================================


class _QueryShiftCollector:
    """Non-intrusive hook on `LoopAttention._update_query` capturing Round-2 query shift on final prompt token."""

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self._orig_methods: list[tuple[LoopAttention, Callable[..., Any]]] = []
        self._active: bool = False
        # layer_idx -> list of per-item dicts
        self.per_layer_records: dict[int, list[dict[str, float]]] = {}

    def __enter__(self) -> "_QueryShiftCollector":
        for mod in get_loop_attention_layers(self.model):
            lidx = int(mod.layer_idx)
            orig_fn = mod._update_query
            self._orig_methods.append((mod, orig_fn))

            def _make_wrapped(m: LoopAttention, fn: Callable[..., Any], layer_id: int) -> Callable[..., Any]:
                def _wrapped(
                    q_tilde_1: torch.Tensor,
                    rms_q1: torch.Tensor,
                    c: torch.Tensor,
                    round_idx: int,
                    cos: torch.Tensor | None,
                    sin: torch.Tensor | None,
                ) -> torch.Tensor:
                    if self._active and int(round_idx) == 1:
                        with torch.no_grad():
                            # Slice ONLY the final prompt token (`-1`) so overhead is microseconds
                            q1_last = q_tilde_1[:, -1:, :, :]
                            rms_last = rms_q1[:, -1:, :, :]
                            c_last = c[:, -1:, :]
                            dq_last = m._compute_delta_q(c_last, round_idx=1)
                            lam = m.lambda_q.to(q1_last.dtype).view(1, 1, m.num_attention_heads, 1)
                            scaled_q1 = (lam * q1_last).float()
                            scaled_dq = (rms_last * dq_last).float()
                            q2_last = scaled_q1 + scaled_dq

                            q1_f = q1_last.float()
                            cos_pre = F.cosine_similarity(q1_f, q2_last, dim=-1)  # [B, 1, H_q]
                            rel_dq = scaled_dq.norm(dim=-1) / (scaled_q1.norm(dim=-1).clamp(min=1e-8))
                            q1_n = m.q_norm(q1_last).float()
                            q2_n = m.q_norm(q2_last.to(q1_last.dtype)).float()
                            cos_post = F.cosine_similarity(q1_n, q2_n, dim=-1)  # [B, 1, H_q]

                            bsz = q1_f.shape[0]
                            recs = self.per_layer_records.setdefault(layer_id, [])
                            for b in range(bsz):
                                recs.append(
                                    {
                                        "cos_qtilde": float(cos_pre[b, 0].mean().item()),
                                        "cos_qnorm": float(cos_post[b, 0].mean().item()),
                                        "rel_delta_q": float(rel_dq[b, 0].mean().item()),
                                    }
                                )
                    return fn(q_tilde_1, rms_q1, c, round_idx, cos, sin)

                return _wrapped

            mod._update_query = _make_wrapped(mod, orig_fn, lidx)  # type: ignore[method-assign]
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._active = False
        for mod, orig_fn in self._orig_methods:
            mod._update_query = orig_fn  # type: ignore[method-assign]
        self._orig_methods.clear()

    def set_active(self, active: bool) -> None:
        self._active = active

    def export_raw(self) -> dict[str, list[dict[str, float]]]:
        return {f"L{k}": v for k, v in sorted(self.per_layer_records.items())}


def aggregate_query_shift_raw(raw_list: Sequence[dict[str, list[dict[str, float]]]]) -> dict[str, Any]:
    """Merge per-shard `_QueryShiftCollector` raw lists into per-layer and global means."""
    merged: dict[str, list[dict[str, float]]] = {}
    for raw in raw_list:
        for ln, vals in raw.items():
            merged.setdefault(ln, []).extend(vals)
    if not merged:
        return {}
    layer_names = sorted(merged.keys(), key=lambda x: int(x.lstrip("L")))
    per_layer: dict[str, dict[str, float]] = {}
    for ln in layer_names:
        vals = merged[ln]
        per_layer[ln] = {
            "n_items": len(vals),
            "cos_qtilde": round(float(np.mean([v["cos_qtilde"] for v in vals])), 6),
            "cos_qnorm": round(float(np.mean([v["cos_qnorm"] for v in vals])), 6),
            "rel_delta_q": round(float(np.mean([v["rel_delta_q"] for v in vals])), 6),
        }
    return {
        "mean_cos_qtilde": round(float(np.mean([per_layer[ln]["cos_qtilde"] for ln in layer_names])), 6),
        "min_layer_cos_qtilde": round(float(min(per_layer[ln]["cos_qtilde"] for ln in layer_names)), 6),
        "mean_cos_qnorm": round(float(np.mean([per_layer[ln]["cos_qnorm"] for ln in layer_names])), 6),
        "min_layer_cos_qnorm": round(float(min(per_layer[ln]["cos_qnorm"] for ln in layer_names)), 6),
        "mean_rel_delta_q": round(float(np.mean([per_layer[ln]["rel_delta_q"] for ln in layer_names])), 6),
        "max_layer_rel_delta_q": round(float(max(per_layer[ln]["rel_delta_q"] for ln in layer_names)), 6),
        "per_layer": per_layer,
    }


# ==============================================================================
# Combined Recall + Query-Shift Evaluation Runner
# ==============================================================================


class _CombinedFinalChunkCollector(_GoldMicroblockRecallCollector):
    """Subclass of `_GoldMicroblockRecallCollector` that toggles `_QueryShiftCollector` strictly on final prefill chunk."""

    def __init__(self, model: nn.Module, qshift: _QueryShiftCollector | None = None, tail_window_q: int = 64) -> None:
        super().__init__(model, tail_window_q=tail_window_q)
        self._qshift = qshift

    def begin_final_prefill_chunk(self, batch_rows: Sequence[dict[str, Any]]) -> None:
        super().begin_final_prefill_chunk(batch_rows)
        if self._qshift is not None:
            self._qshift.set_active(True)

    def end_final_prefill_chunk(self) -> None:
        if self._qshift is not None:
            self._qshift.set_active(False)
        super().end_final_prefill_chunk()


@torch.no_grad()
def run_vt_pass_with_telemetry(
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
    capture_qshift: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, list[dict[str, float]]]]:
    """Run one VT-final pass on an already-loaded model, capturing preds, gold-hop recall, and optional `cos(q1, q2)`."""
    qshift = _QueryShiftCollector(model) if capture_qshift else None
    collector = _CombinedFinalChunkCollector(model, qshift=qshift, tail_window_q=64)
    preds: list[dict[str, Any]] = []

    with (qshift if qshift is not None else contextlib.nullcontext()), collector:
        for batch in _iter_exact_length_batches(rows, lambda r: int(r["prompt_len"]), long_batch_size):
            gens = greedy_generate_batched_exact_with_recall(
                model,
                batch,
                max_new_tokens=vt_max_new_tokens,
                eos_token_ids=eos_ids,
                device=device,
                tail_window=tail_window,
                prefill_chunk_size=prefill_chunk_size,
                use_blind_tail_mask=True,
                recall_collector=collector,
            )
            for row, gen_ids in zip(batch, gens):
                pred_text = tok.decode(gen_ids, skip_special_tokens=True)
                gold = str(row["answer"])
                preds.append(
                    {
                        "row_id": str(row["row_id"]),
                        "hops": int(row["hops"]),
                        "cluster_id": str(row.get("cluster_id") or row.get("haystack_doc_id") or row["row_id"]),
                        "gold": gold,
                        "pred": pred_text,
                        "correct": int(score_vt_prediction(pred_text, gold)),
                    }
                )

    qshift_raw = qshift.export_raw() if qshift is not None else {}
    return preds, list(collector.per_item_records), qshift_raw


def make_oneshot_spec(budget: int) -> LoopInterventionSpec:
    return LoopInterventionSpec(
        name=f"t1_oneshot_{budget}",
        description=f"T=1 one_shot_sparse B_total={budget}",
        mode="one_shot_sparse",
        num_rounds=1,
        B_total=int(budget),
        clear_b1_b2=True,
        clear_round_budgets=True,
    )


def make_t2_spec(b_total: int, *, partition_identity: bool = False) -> LoopInterventionSpec:
    half = int(b_total) // 2
    assert half * 2 == int(b_total)
    return LoopInterventionSpec(
        name=f"t2_{'identity' if partition_identity else 'normal'}_{half}_{half}",
        description=(
            f"T=2 ({half},{half}) partition_identity (B_q=0, lam=1, b=0)"
            if partition_identity
            else f"T=2 ({half},{half}) normal disjoint loop"
        ),
        mode="disjoint_loop_sparse",
        num_rounds=2,
        B_total=int(b_total),
        B_1=half,
        B_2=half,
        round_budgets=(half, half),
        zero_bridge_out=partition_identity,
        reset_lambda_q_to_one=partition_identity,
        reset_merge_bias_to_zero=partition_identity,
    )


# ==============================================================================
# Coverage + Conditional Accuracy Aggregation
# ==============================================================================


def summarize_coverage_and_conditional(
    preds: Sequence[dict[str, Any]],
    recall_records: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Compute exact Opus A5 coverage & covered/uncovered conditional accuracy metrics."""
    pred_map = {str(p["row_id"]): int(p["correct"]) for p in preds}
    valid_recs = [r for r in recall_records if str(r["row_id"]) in pred_map]
    if not valid_recs:
        return {"coverage": {}, "conditional": {}}

    any_all_hops = [float(r["any_layer_final_s1_u_s2"]["all_hops_hit"]) for r in valid_recs]
    any_hop_rec = [float(r["any_layer_final_s1_u_s2"]["hop_recall"]) for r in valid_recs]
    any_s1_all_hops = [float(r["any_layer_final_s1"]["all_hops_hit"]) for r in valid_recs]

    layer_names = sorted({ln for r in valid_recs for ln in r.get("layers", {})}, key=lambda x: int(x.lstrip("L")))
    per_layer_cov: dict[str, dict[str, float]] = {}
    s1_hop_vals: list[float] = []
    u_hop_vals: list[float] = []
    r2_new_vals: list[float] = []

    for ln in layer_names:
        l_s1 = [float(r["layers"][ln]["final_tok_s1"]["hop_recall_any_kv"]) for r in valid_recs if ln in r["layers"]]
        l_u = [float(r["layers"][ln]["final_tok_s1_u_s2"]["hop_recall_any_kv"]) for r in valid_recs if ln in r["layers"]]
        l_r2 = [float(r["layers"][ln]["final_tok_r2_new_hop"]) for r in valid_recs if ln in r["layers"]]
        s1_hop_vals.extend(l_s1)
        u_hop_vals.extend(l_u)
        r2_new_vals.extend(l_r2)
        per_layer_cov[ln] = {
            "s1_hop_recall": round(float(np.mean(l_s1)), 5),
            "union_hop_recall": round(float(np.mean(l_u)), 5),
            "round2_new_hop_rate": round(float(np.mean(l_r2)), 5),
        }

    cov_scores = [pred_map[str(r["row_id"])] for r in valid_recs if float(r["any_layer_final_s1_u_s2"]["all_hops_hit"]) >= 0.5]
    uncov_scores = [pred_map[str(r["row_id"])] for r in valid_recs if float(r["any_layer_final_s1_u_s2"]["all_hops_hit"]) < 0.5]

    return {
        "coverage": {
            "n_items": len(valid_recs),
            "any_layer_all_hops_coverage": round(float(np.mean(any_all_hops)), 5),
            "any_layer_s1_all_hops_coverage": round(float(np.mean(any_s1_all_hops)), 5),
            "any_layer_union_hop_recall": round(float(np.mean(any_hop_rec)), 5),
            "mean_layer_union_hop_recall": round(float(np.mean(u_hop_vals)), 5) if u_hop_vals else 0.0,
            "mean_layer_S1_hop_recall": round(float(np.mean(s1_hop_vals)), 5) if s1_hop_vals else 0.0,
            "mean_layer_round2_new_hop": round(float(np.mean(r2_new_vals)), 5) if r2_new_vals else 0.0,
            "per_layer": per_layer_cov,
        },
        "conditional": {
            "covered_n": len(cov_scores),
            "covered_acc": round(float(np.mean(cov_scores)), 5) if cov_scores else None,
            "uncovered_n": len(uncov_scores),
            "uncovered_acc": round(float(np.mean(uncov_scores)), 5) if uncov_scores else None,
            "covered_minus_uncovered": (
                round(float(np.mean(cov_scores) - np.mean(uncov_scores)), 5)
                if (cov_scores and uncov_scores)
                else None
            ),
        },
    }


def compact_slice_table(slice_summary: dict[str, Any]) -> dict[str, Any]:
    """Extract canonical compact slice summary `{slice: [acc, n]}` plus `per_hop`."""
    sl = slice_summary.get("slices", {})
    return {
        "slices": {k: [sl[k]["acc"], sl[k]["n"]] for k in KEY_SLICES if k in sl},
        "per_hop": slice_summary.get("per_hop", {}),
    }


def compact_boot(boot_by_slice: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k in KEY_SLICES:
        b = boot_by_slice.get(k, {})
        if b.get("available"):
            out[k] = {
                "n_items": int(b["n_items"]),
                "mean_a": b["mean_a"],
                "mean_b": b["mean_b"],
                "delta": b["delta"],
                "se": b["se"],
                "ci_low": b["ci_low"],
                "ci_high": b["ci_high"],
                "p_value_one_sided_gt": b["p_value_one_sided_gt"],
                "p_value_two_sided": b["p_value_two_sided"],
            }
    return out


# ==============================================================================
# Single-Shard Worker Execution (Loads ONE checkpoint group and runs its tasks)
# ==============================================================================


def run_group_shard_worker(args: argparse.Namespace) -> None:
    """Worker subprocess running ONE checkpoint group on ONE validated GPU shard."""
    allowed = assert_cuda_env_allowed()
    t0 = time.monotonic()
    torch.manual_seed(int(args.seed))
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda:0" if (allowed and torch.cuda.is_available()) else "cpu")

    group = str(args.worker_group)
    pilot_dir = Path(args.pilot_dir)
    data_dir = Path(args.data_dir)
    budgets = [int(x.strip()) for x in str(args.budgets).split(",") if x.strip()]

    vt_all = _read_jsonl(data_dir / "eval" / "vt_final_800.jsonl")
    vt_shard = _shard_rows(vt_all, int(args.shard_idx), int(args.num_shards), int(args.max_items))

    ckpt_dir = pilot_dir / group / "ckpt_step_240"
    if not ckpt_dir.is_dir():
        raise FileNotFoundError(f"Missing checkpoint directory: {ckpt_dir}")

    print(
        f"[M1 worker group={group} shard={args.shard_idx}/{args.num_shards}] "
        f"Loading {ckpt_dir} on {device} (n_shard={len(vt_shard)})...",
        flush=True,
    )
    model, geom = load_model_and_geometry(
        str(ckpt_dir),
        device=device,
        base_model_id=args.base_model_id,
        dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        strict_sha=True,
    )
    tok = AutoTokenizer.from_pretrained(str(geom.get("base_model_id", args.base_model_id)), local_files_only=True)
    eos_ids = _get_eos_ids(tok)
    tail_window = int(geom.get("tail_window", DEFAULT_TAIL_WINDOW))
    layer_indices = [int(m.layer_idx) for m in get_loop_attention_layers(model)]

    results: dict[str, Any] = {
        "group": group,
        "shard_idx": int(args.shard_idx),
        "num_shards": int(args.num_shards),
        "n_shard_items": len(vt_shard),
        "layer_indices": layer_indices,
        "runs": {},
    }

    def _exec_pass(
        run_key: str,
        spec: LoopInterventionSpec,
        *,
        capture_qshift: bool = False,
        graft_weights: dict[int, torch.Tensor] | None = None,
    ) -> None:
        pt0 = time.monotonic()
        with loop_intervention_context(model, spec):
            if graft_weights is not None:
                with qproj_graft_context(model, graft_weights) as rel_diffs:
                    preds, rec, qsh = run_vt_pass_with_telemetry(
                        model,
                        tok,
                        vt_shard,
                        eos_ids=eos_ids,
                        device=device,
                        tail_window=tail_window,
                        prefill_chunk_size=int(args.prefill_chunk_size),
                        long_batch_size=int(args.long_batch_size),
                        vt_max_new_tokens=int(args.vt_max_new_tokens),
                        capture_qshift=capture_qshift,
                    )
            else:
                rel_diffs = None
                preds, rec, qsh = run_vt_pass_with_telemetry(
                    model,
                    tok,
                    vt_shard,
                    eos_ids=eos_ids,
                    device=device,
                    tail_window=tail_window,
                    prefill_chunk_size=int(args.prefill_chunk_size),
                    long_batch_size=int(args.long_batch_size),
                    vt_max_new_tokens=int(args.vt_max_new_tokens),
                    capture_qshift=capture_qshift,
                )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elapsed = time.monotonic() - pt0
        acc_s = sum(p["correct"] for p in preds) / max(1, len(preds))
        print(
            f"  [group={group} shard={args.shard_idx}] {run_key}: acc={acc_s:.4f} ({len(preds)} items) in {elapsed:.1f}s",
            flush=True,
        )
        results["runs"][run_key] = {
            "wall_time_sec": round(elapsed, 2),
            "preds": preds,
            "recall": rec,
            "qshift": qsh,
            "graft_rel_diffs": rel_diffs,
        }

    # Execute exact conditions assigned to this checkpoint group
    if group == "P2-0a_seed43":
        # M1-B budget curve (T=1 Top-B) — B=128 also serves M1-A A5, B=512 serves M1-A A6 native!
        for b in budgets:
            _exec_pass(f"t1_oneshot_{b}", make_oneshot_spec(b))
        # M1-A A5 @ B=128 Loop modes
        _exec_pass("t2_normal_64_64", make_t2_spec(128, partition_identity=False), capture_qshift=True)
        _exec_pass("t2_identity_64_64", make_t2_spec(128, partition_identity=True), capture_qshift=False)
        # M1-A A6 q_proj grafts (T=1 Top-512)
        p20d_s43_q = load_ckpt_global_qproj_weights(pilot_dir / "P2-0d_seed43" / "ckpt_step_240", layer_indices)
        _exec_pass("graft_b_qP20d_s43_t1_512", make_oneshot_spec(512), graft_weights=p20d_s43_q)
        del p20d_s43_q
        base_q = load_base_global_qproj_weights(layer_indices, model_id=args.base_model_id)
        _exec_pass("graft_c_qbase_t1_512", make_oneshot_spec(512), graft_weights=base_q)
        del base_q

    elif group == "P2-0d_seed43":
        # M1-B budget curve (T=1 Top-B) — B=128 serves M1-A A5, B=512 serves M1-A A6 native!
        for b in budgets:
            _exec_pass(f"t1_oneshot_{b}", make_oneshot_spec(b))
        # M1-A A6 graft (a): P2-0d_s43 + base q_proj (T=1 Top-512)
        base_q = load_base_global_qproj_weights(layer_indices, model_id=args.base_model_id)
        _exec_pass("graft_a_qbase_t1_512", make_oneshot_spec(512), graft_weights=base_q)
        del base_q

    elif group in ("P2-0a_seed42", "P2-0d_seed42"):
        # M1-B budget curve (T=1 Top-B)
        for b in budgets:
            _exec_pass(f"t1_oneshot_{b}", make_oneshot_spec(b))

    elif group in ("P2-0b_seed42", "P2-0c_seed42"):
        # M1-C Wave-2 causal closure: T=2 normal (256,256) vs T=1 Top-512 (loop-off)
        _exec_pass("t2_normal_256_256", make_t2_spec(512, partition_identity=False), capture_qshift=True)
        _exec_pass("t1_oneshot_512", make_oneshot_spec(512), capture_qshift=False)

    else:
        raise ValueError(f"Unknown worker_group={group!r}")

    results["group_wall_time_sec"] = round(time.monotonic() - t0, 2)
    out_p = Path(args.shard_out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, ensure_ascii=False), encoding="utf-8")
    print(f"[M1 worker group={group} shard={args.shard_idx}] DONE in {results['group_wall_time_sec']:.1f}s -> {out_p}", flush=True)


# ==============================================================================
# Multi-GPU Orchestrator + Full Aggregation & Bootstrap Engine
# ==============================================================================


def _merge_group_shards(shard_paths: Sequence[Path]) -> dict[str, dict[str, Any]]:
    """Merge per-shard outputs for a single checkpoint group, sorted by `row_id`."""
    merged: dict[str, dict[str, Any]] = {}
    for sp in shard_paths:
        data = json.loads(sp.read_text(encoding="utf-8"))
        for run_key, payload in data["runs"].items():
            slot = merged.setdefault(
                run_key,
                {"preds": [], "recall": [], "qshift_raw": [], "graft_rel_diffs": None, "max_shard_wall_sec": 0.0},
            )
            slot["preds"].extend(payload["preds"])
            slot["recall"].extend(payload["recall"])
            if payload.get("qshift"):
                slot["qshift_raw"].append(payload["qshift"])
            if payload.get("graft_rel_diffs") is not None:
                slot["graft_rel_diffs"] = payload["graft_rel_diffs"]
            slot["max_shard_wall_sec"] = max(slot["max_shard_wall_sec"], float(payload.get("wall_time_sec", 0.0)))

    for run_key, slot in merged.items():
        slot["preds"].sort(key=lambda r: r["row_id"])
        slot["recall"].sort(key=lambda r: r["row_id"])
    return merged


def _summarize_run_slot(
    slot: dict[str, Any],
    topo_map: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    sl_sum = summarize_vt_preds_by_slice(slot["preds"], topo_map)
    cov_cond = summarize_coverage_and_conditional(slot["preds"], slot["recall"])
    out: dict[str, Any] = {
        **compact_slice_table(sl_sum),
        "coverage": cov_cond["coverage"],
        "conditional": cov_cond["conditional"],
        "wall_time_sec": round(float(slot["max_shard_wall_sec"]), 2),
    }
    if slot["qshift_raw"]:
        out["query_shift"] = aggregate_query_shift_raw(slot["qshift_raw"])
    if slot["graft_rel_diffs"] is not None:
        out["graft_qproj_rel_diff"] = slot["graft_rel_diffs"]
    return out


def build_m1_summary_metrics(
    all_groups: dict[str, dict[str, dict[str, Any]]],
    topo_map: dict[str, dict[str, Any]],
    *,
    budgets: Sequence[int],
    n_resamples: int = 4000,
    seed: int = 42,
) -> dict[str, Any]:
    """Assemble structured M1-A, M1-B, and M1-C tables, paired cluster bootstraps, and recommended `B*`."""

    def _get(g: str, rk: str) -> dict[str, Any] | None:
        return all_groups.get(g, {}).get(rk, None)

    def _boot_pair(g1: str, r1: str, g2: str, r2: str, offset: int) -> dict[str, Any]:
        s1, s2 = _get(g1, r1), _get(g2, r2)
        if s1 is None or s2 is None:
            return {}
        return compact_boot(
            compare_vt_modes_bootstrap(s1["preds"], s2["preds"], topo_map, n_resamples=n_resamples, seed=seed + offset)
        )

    def _parity(g1: str, r1: str, g2: str, r2: str) -> dict[str, Any]:
        s1, s2 = _get(g1, r1), _get(g2, r2)
        if s1 is None or s2 is None:
            return {}
        m1 = {p["row_id"]: p for p in s1["preds"]}
        m2 = {p["row_id"]: p for p in s2["preds"]}
        common = sorted(set(m1) & set(m2))
        same_pred = sum(1 for rid in common if m1[rid]["pred"] == m2[rid]["pred"])
        same_corr = sum(1 for rid in common if m1[rid]["correct"] == m2[rid]["correct"])
        return {"n": len(common), "same_pred": same_pred, "same_correct": same_corr}

    # --- Slice counts on first N items ---
    slice_counts = {
        sname: sum(1 for m in topo_map.values() if fn(m))
        for sname, fn in [
            ("all", lambda m: True),
            ("k_ge_3", lambda m: int(m["hops"]) >= 3),
            ("k_2_to_4", lambda m: 2 <= int(m["hops"]) <= 4),
            ("k_5_to_8", lambda m: 5 <= int(m["hops"]) <= 8),
            ("clean_all_k_ge_3", lambda m: bool(m["is_clean_all"]) and int(m["hops"]) >= 3),
            ("clean_all_k_5_to_8", lambda m: bool(m["is_clean_all"]) and int(m["hops"]) >= 5),
            ("polluted_k_ge_3", lambda m: bool(m["is_polluted"]) and int(m["hops"]) >= 3),
            ("polluted_k_5_to_8", lambda m: bool(m["is_polluted"]) and int(m["hops"]) >= 5),
        ]
    }

    # --- M1-A: seed43 replication of A5 (@ B=128) and A6 (q_proj graft @ T=1 Top-512) ---
    m1_a_a5: dict[str, Any] = {"conditions": {}, "deltas": {}, "parity": {}}
    for label, g, rk in (
        ("P2-0a_s43_t1_oneshot_128", "P2-0a_seed43", "t1_oneshot_128"),
        ("P2-0a_s43_t2_normal_64_64", "P2-0a_seed43", "t2_normal_64_64"),
        ("P2-0a_s43_t2_identity_64_64", "P2-0a_seed43", "t2_identity_64_64"),
        ("P2-0d_s43_t1_oneshot_128", "P2-0d_seed43", "t1_oneshot_128"),
    ):
        sl = _get(g, rk)
        if sl is not None:
            m1_a_a5["conditions"][label] = _summarize_run_slot(sl, topo_map)

    m1_a_a5["deltas"] = {
        "t2_normal_64_64_minus_t1_oneshot_128": _boot_pair("P2-0a_seed43", "t2_normal_64_64", "P2-0a_seed43", "t1_oneshot_128", 10),
        "t2_normal_64_64_minus_t2_identity_64_64": _boot_pair("P2-0a_seed43", "t2_normal_64_64", "P2-0a_seed43", "t2_identity_64_64", 20),
        "t2_identity_64_64_minus_t1_oneshot_128": _boot_pair("P2-0a_seed43", "t2_identity_64_64", "P2-0a_seed43", "t1_oneshot_128", 30),
        "P2-0a_s43_128_minus_P2-0d_s43_128": _boot_pair("P2-0a_seed43", "t1_oneshot_128", "P2-0d_seed43", "t1_oneshot_128", 40),
        "P2-0a_s43_128_minus_P2-0a_s43_512": _boot_pair("P2-0a_seed43", "t1_oneshot_128", "P2-0a_seed43", "t1_oneshot_512", 50),
        "P2-0d_s43_128_minus_P2-0d_s43_512": _boot_pair("P2-0d_seed43", "t1_oneshot_128", "P2-0d_seed43", "t1_oneshot_512", 60),
    }
    m1_a_a5["parity"]["t2_identity_64_64_vs_t1_oneshot_128"] = _parity(
        "P2-0a_seed43", "t2_identity_64_64", "P2-0a_seed43", "t1_oneshot_128"
    )

    m1_a_a6: dict[str, Any] = {"conditions": {}, "deltas": {}}
    for label, g, rk in (
        ("P2-0d_s43_native_t1_512", "P2-0d_seed43", "t1_oneshot_512"),
        ("P2-0a_s43_native_t1_512", "P2-0a_seed43", "t1_oneshot_512"),
        ("a_P2-0d_s43_qbase", "P2-0d_seed43", "graft_a_qbase_t1_512"),
        ("b_P2-0a_s43_qP20d_s43", "P2-0a_seed43", "graft_b_qP20d_s43_t1_512"),
        ("c_P2-0a_s43_qbase", "P2-0a_seed43", "graft_c_qbase_t1_512"),
    ):
        sl = _get(g, rk)
        if sl is not None:
            m1_a_a6["conditions"][label] = _summarize_run_slot(sl, topo_map)

    m1_a_a6["deltas"] = {
        "a_qbase_minus_P2-0d_s43_native": _boot_pair("P2-0d_seed43", "graft_a_qbase_t1_512", "P2-0d_seed43", "t1_oneshot_512", 110),
        "b_qP20d_minus_P2-0a_s43_native": _boot_pair("P2-0a_seed43", "graft_b_qP20d_s43_t1_512", "P2-0a_seed43", "t1_oneshot_512", 120),
        "b_qP20d_minus_P2-0d_s43_native": _boot_pair("P2-0a_seed43", "graft_b_qP20d_s43_t1_512", "P2-0d_seed43", "t1_oneshot_512", 130),
        "c_qbase_minus_P2-0a_s43_native": _boot_pair("P2-0a_seed43", "graft_c_qbase_t1_512", "P2-0a_seed43", "t1_oneshot_512", 140),
        "P2-0a_s43_native_minus_P2-0d_s43_native": _boot_pair("P2-0a_seed43", "t1_oneshot_512", "P2-0d_seed43", "t1_oneshot_512", 150),
    }

    # --- M1-B: Full Budget Curve B ∈ {64, 128, 256, 512, 1024} across all 4 Wave-1 checkpoints ---
    m1_b: dict[str, Any] = {"budgets": list(budgets), "per_checkpoint": {}, "seed_averaged": {}, "recommendation": {}}
    for g in ("P2-0a_seed42", "P2-0a_seed43", "P2-0d_seed42", "P2-0d_seed43"):
        m1_b["per_checkpoint"][g] = {}
        for b in budgets:
            sl = _get(g, f"t1_oneshot_{b}")
            if sl is not None:
                m1_b["per_checkpoint"][g][str(b)] = _summarize_run_slot(sl, topo_map)

    cov_candidates: list[tuple[int, float, float, float]] = []
    for idx_b, b in enumerate(budgets):
        rk = f"t1_oneshot_{b}"
        a_runs = [_get(g, rk) for g in ("P2-0a_seed42", "P2-0a_seed43")]
        d_runs = [_get(g, rk) for g in ("P2-0d_seed42", "P2-0d_seed43")]
        a_ok = [r for r in a_runs if r is not None]
        d_ok = [r for r in d_runs if r is not None]
        if not (a_ok and d_ok):
            continue
        boot_ad = compact_boot(
            compare_vt_modes_seed_averaged_bootstrap(
                [r["preds"] for r in a_ok],
                [r["preds"] for r in d_ok],
                topo_map,
                n_resamples=n_resamples,
                seed=seed + 200 + 10 * idx_b,
            )
        )
        a_covs = [m1_b["per_checkpoint"][g][str(b)]["coverage"]["any_layer_all_hops_coverage"] for g in ("P2-0a_seed42", "P2-0a_seed43") if str(b) in m1_b["per_checkpoint"][g]]
        d_covs = [m1_b["per_checkpoint"][g][str(b)]["coverage"]["any_layer_all_hops_coverage"] for g in ("P2-0d_seed42", "P2-0d_seed43") if str(b) in m1_b["per_checkpoint"][g]]
        a_urec = [m1_b["per_checkpoint"][g][str(b)]["coverage"]["mean_layer_union_hop_recall"] for g in ("P2-0a_seed42", "P2-0a_seed43") if str(b) in m1_b["per_checkpoint"][g]]
        d_urec = [m1_b["per_checkpoint"][g][str(b)]["coverage"]["mean_layer_union_hop_recall"] for g in ("P2-0d_seed42", "P2-0d_seed43") if str(b) in m1_b["per_checkpoint"][g]]
        a_mean_cov = round(float(np.mean(a_covs)), 5)
        d_mean_cov = round(float(np.mean(d_covs)), 5)
        overall_cov = round(float(np.mean(a_covs + d_covs)), 5)
        cov_candidates.append((int(b), a_mean_cov, d_mean_cov, overall_cov))

        entry: dict[str, Any] = {
            "P2-0a_mean_all_hops_coverage": a_mean_cov,
            "P2-0d_mean_all_hops_coverage": d_mean_cov,
            "overall_mean_all_hops_coverage": overall_cov,
            "P2-0a_mean_layer_union_recall": round(float(np.mean(a_urec)), 5),
            "P2-0d_mean_layer_union_recall": round(float(np.mean(d_urec)), 5),
            "delta_P2-0a_minus_P2-0d": boot_ad,
        }
        # Compare vs B=512 baseline (decoy-dilution check!)
        a512 = [r for r in (_get("P2-0a_seed42", "t1_oneshot_512"), _get("P2-0a_seed43", "t1_oneshot_512")) if r is not None]
        d512 = [r for r in (_get("P2-0d_seed42", "t1_oneshot_512"), _get("P2-0d_seed43", "t1_oneshot_512")) if r is not None]
        if b != 512 and a512 and d512:
            entry["delta_P2-0a_B_minus_512"] = compact_boot(
                compare_vt_modes_seed_averaged_bootstrap(
                    [r["preds"] for r in a_ok],
                    [r["preds"] for r in a512],
                    topo_map,
                    n_resamples=n_resamples,
                    seed=seed + 300 + 10 * idx_b,
                )
            )
            entry["delta_P2-0d_B_minus_512"] = compact_boot(
                compare_vt_modes_seed_averaged_bootstrap(
                    [r["preds"] for r in d_ok],
                    [r["preds"] for r in d512],
                    topo_map,
                    n_resamples=n_resamples,
                    seed=seed + 400 + 10 * idx_b,
                )
            )
        m1_b["seed_averaged"][str(b)] = entry

    if cov_candidates:
        # Target one-shot all-hop coverage ~0.50-0.60 (midpoint 0.55)
        best_b, best_acov, best_dcov, best_ocov = min(cov_candidates, key=lambda t: abs(t[3] - 0.55))
        m1_b["recommendation"] = {
            "target_oneshot_all_hops_coverage": [0.50, 0.60],
            "recommended_B_star": int(best_b),
            "P2-0a_mean_all_hops_coverage_at_B_star": best_acov,
            "P2-0d_mean_all_hops_coverage_at_B_star": best_dcov,
            "overall_mean_all_hops_coverage_at_B_star": best_ocov,
            "all_budget_coverages": [
                {"B": b, "P2-0a_cov": ac, "P2-0d_cov": dc, "overall_cov": oc}
                for b, ac, dc, oc in cov_candidates
            ],
        }

    # --- M1-C: Wave-2 causal closure (`P2-0b_seed42` M5_headonly, `P2-0c_seed42` Folded-R) ---
    m1_c: dict[str, Any] = {}
    for idx_g, g in enumerate(("P2-0b_seed42", "P2-0c_seed42")):
        s_t2 = _get(g, "t2_normal_256_256")
        s_t1 = _get(g, "t1_oneshot_512")
        if s_t2 is None and s_t1 is None:
            continue
        m1_c[g] = {
            "t2_normal_256_256": _summarize_run_slot(s_t2, topo_map) if s_t2 is not None else {},
            "t1_oneshot_512": _summarize_run_slot(s_t1, topo_map) if s_t1 is not None else {},
            "delta_t2_minus_t1": _boot_pair(g, "t2_normal_256_256", g, "t1_oneshot_512", 500 + 20 * idx_g),
            "parity_t2_vs_t1": _parity(g, "t2_normal_256_256", g, "t1_oneshot_512"),
        }

    return {
        "n_vt_final_items": len(topo_map),
        "slice_counts": slice_counts,
        "m1_a_seed43_a5_b128": m1_a_a5,
        "m1_a_seed43_a6_qproj_graft": m1_a_a6,
        "m1_b_budget_curve": m1_b,
        "m1_c_wave2_causal_closure": m1_c,
    }


def run_multi_gpu_m1(args: argparse.Namespace) -> dict[str, Any]:
    """Orchestrate 5-GPU sharded M1 execution across checkpoint groups, saving live JSONL + final summary."""
    t0 = time.monotonic()
    gpus = parse_and_validate_gpus(args.gpus)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shards_dir = out_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    preds_dir = out_dir / "preds"
    preds_dir.mkdir(parents=True, exist_ok=True)

    groups = [g.strip() for g in str(args.groups).split(",") if g.strip()]
    for g in groups:
        if g not in CHECKPOINT_GROUPS_ORDER:
            raise ValueError(f"Unknown group {g!r}; expected subset of {CHECKPOINT_GROUPS_ORDER}")
    budgets = [int(x.strip()) for x in str(args.budgets).split(",") if x.strip()]

    data_dir = Path(args.data_dir)
    vt_rows = _read_jsonl(data_dir / "eval" / "vt_final_800.jsonl")[: int(args.max_items)]
    tok = AutoTokenizer.from_pretrained(args.base_model_id, local_files_only=True)
    topo_map = build_vt_topology_map(vt_rows, tok)

    if args.dry_run:
        plan = {
            "dry_run": True,
            "gpus": gpus,
            "groups": groups,
            "budgets": budgets,
            "n_items": len(vt_rows),
            "conda_env": detect_conda_env(),
            "code_sha256": compute_code_sha256(),
            "base_model_sha": resolve_local_base_model_sha(args.base_model_id),
        }
        print(json.dumps(plan, indent=2))
        return plan

    num_shards = len(gpus)
    all_groups_merged: dict[str, dict[str, dict[str, Any]]] = {}
    metrics_jsonl_path = out_dir / "metrics.jsonl"

    for g_idx, group in enumerate(groups, start=1):
        gt0 = time.monotonic()
        shard_paths = [shards_dir / f"{group}_shard_{s}_of_{num_shards}.json" for s in range(num_shards)]

        if args.resume and all(p.is_file() for p in shard_paths):
            print(f"[M1 {g_idx}/{len(groups)}] Skipping {group} (all {num_shards} shard files exist under --resume)", flush=True)
        else:
            print(f"[M1 {g_idx}/{len(groups)}] Launching {group} across GPUs {gpus} (n={len(vt_rows)})...", flush=True)
            procs: list[tuple[int, subprocess.Popen[bytes]]] = []
            for s_idx, gpu_id in enumerate(gpus):
                cmd = [
                    PY_BIN,
                    str(Path(__file__).resolve()),
                    "--worker_group", group,
                    "--shard_idx", str(s_idx),
                    "--num_shards", str(num_shards),
                    "--shard_out", str(shard_paths[s_idx]),
                    "--pilot_dir", str(args.pilot_dir),
                    "--data_dir", str(args.data_dir),
                    "--out_dir", str(args.out_dir),
                    "--budgets", ",".join(str(b) for b in budgets),
                    "--max_items", str(args.max_items),
                    "--long_batch_size", str(args.long_batch_size),
                    "--prefill_chunk_size", str(args.prefill_chunk_size),
                    "--vt_max_new_tokens", str(args.vt_max_new_tokens),
                    "--seed", str(args.seed),
                    "--base_model_id", str(args.base_model_id),
                ]
                env = os.environ.copy()
                env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
                env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
                env["HF_HUB_OFFLINE"] = "1"
                log_path = shards_dir / f"{group}_shard_{s_idx}_gpu{gpu_id}.log"
                with log_path.open("wb") as log_f:
                    proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
                procs.append((gpu_id, proc))

            failed: list[tuple[int, int]] = []
            for gpu_id, proc in procs:
                rc = proc.wait()
                if rc != 0:
                    failed.append((gpu_id, rc))
            if failed:
                raise RuntimeError(f"M1 group {group} failed on GPUs {failed}; inspect logs in {shards_dir}")

        merged = _merge_group_shards(shard_paths)
        all_groups_merged[group] = merged

        # Persist per-condition prediction JSONLs for reproducibility and Stage-1/2 verification
        group_compact: dict[str, Any] = {}
        for rk, slot in merged.items():
            _write_jsonl(preds_dir / f"{group}__{rk}_preds.jsonl", slot["preds"])
            s_out = _summarize_run_slot(slot, topo_map)
            group_compact[rk] = {
                "all": s_out["slices"].get("all"),
                "k_ge_3": s_out["slices"].get("k_ge_3"),
                "k_5_to_8": s_out["slices"].get("k_5_to_8"),
                "all_hops_cov": s_out["coverage"].get("any_layer_all_hops_coverage"),
                "mean_union_rec": s_out["coverage"].get("mean_layer_union_hop_recall"),
            }

        g_wall = round(time.monotonic() - gt0, 2)
        rec_line = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "group": group,
            "group_index": g_idx,
            "total_groups": len(groups),
            "wall_time_sec": g_wall,
            "runs": group_compact,
        }
        with metrics_jsonl_path.open("a", encoding="utf-8") as mf:
            mf.write(json.dumps(rec_line, ensure_ascii=False) + "\n")
        print(f"[M1 {g_idx}/{len(groups)}] Finished {group} in {g_wall:.1f}s -> {json.dumps(group_compact)}", flush=True)

    metrics = build_m1_summary_metrics(
        all_groups_merged,
        topo_map,
        budgets=budgets,
        n_resamples=int(args.n_resamples),
        seed=int(args.seed),
    )

    wall = time.monotonic() - t0
    summary = collect_repro_metadata(
        command=sys.argv,
        seed=int(args.seed),
        wall_time_sec=wall,
        metrics=metrics,
        base_model_sha=resolve_local_base_model_sha(args.base_model_id),
        cuda_visible_devices=",".join(str(g) for g in gpus),
        gpu_info_override=query_allowed_gpu_info(gpus),
    )
    # Fix `conda_env` (never misreport "base") and attach deterministic `code_sha256`
    summary["conda_env"] = detect_conda_env()
    summary["code_sha256"] = compute_code_sha256()
    summary["cuda_device_order"] = "PCI_BUS_ID"

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[M1] Complete in {wall:.1f}s -> {out_dir / 'summary.json'}", flush=True)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Gate P2-0 v4.0 M1 Budget Sweep + seed43 A5/A6 + Wave-2 Loop-Off")
    p.add_argument("--gpus", default="3,4,5,6,7", help="Comma-separated allowed GPUs from {3,4,5,6,7}")
    p.add_argument("--pilot_dir", default="runs/p20_pilot", help="Read-only Gate P2-0 Wave 1+2 root directory")
    p.add_argument("--data_dir", default="data/p20_16k_v1", help="Read-only dataset directory containing eval/vt_final_800.jsonl")
    p.add_argument("--out_dir", default="runs/m1_budget_sweep", help="Output directory for M1 summary/metrics/preds")
    p.add_argument("--groups", default=",".join(CHECKPOINT_GROUPS_ORDER), help="Comma-separated checkpoint groups to run")
    p.add_argument("--budgets", default=",".join(str(b) for b in BUDGET_CURVE_DEFAULT), help="Comma-separated M1-B budgets")
    p.add_argument("--max_items", type=int, default=400, help="Number of leading vt_final_800 items to evaluate (default 400)")
    p.add_argument("--long_batch_size", type=int, default=4)
    p.add_argument("--prefill_chunk_size", type=int, default=DEFAULT_PREFILL_CHUNK)
    p.add_argument("--vt_max_new_tokens", type=int, default=12)
    p.add_argument("--n_resamples", type=int, default=4000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--base_model_id", default=DEFAULT_MODEL_ID)
    p.add_argument("--resume", action="store_true", help="Reuse existing shard JSON files when present")
    p.add_argument("--dry_run", action="store_true", help="Validate paths/config and print execution plan without GPU work")
    # Internal single-shard worker flags
    p.add_argument("--worker_group", default=None)
    p.add_argument("--shard_idx", type=int, default=0)
    p.add_argument("--num_shards", type=int, default=1)
    p.add_argument("--shard_out", default=None)
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.worker_group is not None:
        run_group_shard_worker(args)
        return
    run_multi_gpu_m1(args)


if __name__ == "__main__":
    main()
