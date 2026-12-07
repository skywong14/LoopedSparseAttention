#!/usr/bin/env python
"""Option A — Exp-E: Zero-Training Self-Attention Coarse-to-Fine Denoising & Prefill-vs-Readout Decomposition.

Evaluates on `data/m2_natural_16k_v2/eval/musique_16k_800.jsonl` (`n=800, C=327`, zero external retriever!)
for `M2-a_v2/ckpt_step_240`, `M2-d_acc_v2/ckpt_step_180`, and `base` (`Qwen/Qwen3.5-4B`):

  1. Pass 1 (`T1_64`, 16K):
     Runs standard 16K `T1_64` (`one_shot_sparse, B=64, prob_max`) while collecting the model's OWN
     internal per-block routing scores (`prob_max` softmax probability weights) & selected-block masks
     across `L11, L15, L19, L23, L27, L31` at the question & question-to-answer boundary tokens.
     Logs exact Paragraph Recall@P (`P in {2, 4, 6, 8, 12}` — all-gold-paras recall & mean hop-para recall)
     for 9 zero-leak self-scoring poolers (`sel_mass_*`, `max_score_*`, `top3_score_*` x `qspan/last/boundary`).

  2. Clean `DENSE` Re-Prefill Modes (ZERO external retriever, exact same prompt template & original paragraph order):
     - `REPREFILL_TOP8`     : Top-8 paragraphs from Pass 1 -> clean `DENSE` prefill + greedy decode.
     - `ITER2_TOP8_TO_TOP4` : Genuine 2-round iterative self-pruning! Uses denoised Round-2 dense attention
                              from `REPREFILL_TOP8` (position-unbiased, zero sink/suffix boundary bleed)
                              to re-rank those 8 paragraphs -> prune to Top-4 -> clean `DENSE` prefill + decode.
     - `REPREFILL_TOP6`     : Top-6 paragraphs from Pass 1 -> clean `DENSE` prefill + greedy decode.
     - `REPREFILL_TOP4`     : Top-4 paragraphs from Pass 1 -> clean `DENSE` prefill + greedy decode.

  3. Smoking-Gun Prefill-vs-Readout Controls (EXACT untouched 16K Prefill KV/GDN cache up to `Query:`!):
     - `QUERYMASK_TOP6`      : At query & decode positions (`pos >= q_marker_tok`), restrict ALL 8 FA layers
                               (`L3..L31`) to attend ONLY to `F(i) U Top-6 paragraphs` (ZERO distractor blocks!).
     - `QUERYMASK_GOLD_PARA` : At query & decode positions (`pos >= q_marker_tok`), restrict ALL 8 FA layers
                               (`L3..L31`) to attend ONLY to `F(i) U exact gold_para_microblocks` (ZERO distractor
                               blocks in FA readout, while keeping the exact 16K-polluted Prefill KV/GDN states!).
       Comparing `16K T1_64` vs `QUERYMASK_GOLD_PARA` vs `Exp-C GOLD_DENSE` mathematically decomposes the
       full 16K distractor gap into `% Query-time FA readout pollution` vs `% Prefill/GDN pollution`.

Strictly non-invasive (lives inside `runs/option_a_headroom/`; zero edits to `src/`, `scripts/`, or `data/`).
"""
from __future__ import annotations

import argparse
import bisect
import collections
import contextlib
import gc
import json
import math
import os
import sys
import tempfile
import time
import types
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.eval_p20_pilot import (  # noqa: E402
    DEFAULT_MODEL_ID,
    DEFAULT_TAIL_WINDOW,
    _eval_loop_intervention_context,
    assert_cuda_env_allowed,
    collect_repro_metadata,
    dense_sdpa_masked_attention,
    load_model_and_geometry,
    paired_cluster_bootstrap,
    resolve_local_base_model_sha,
    score_musique_prediction,
)
from scripts.probe_loop_query_mechanics import (  # noqa: E402
    prefill_shared_prefix_batch,
    run_tail_and_decode_batch_from_prefix,
)
from src.models.loop_attention import LoopAttention, LoopAttentionConfig  # noqa: E402
from src.models.prefix_fork import compute_fork_boundary  # noqa: E402
from src.models.qwen35_patch import get_loop_attention_layers  # noqa: E402

R_BLOCK = 4
DEFAULT_SCORE_LAYERS: tuple[int, ...] = (11, 15, 19, 23, 27, 31)
ALL_MODES: tuple[str, ...] = (
    "T1_64",
    "QUERYMASK_TOP6",
    "QUERYMASK_GOLD_PARA",
    "REPREFILL_TOP8",
    "ITER2_TOP8_TO_TOP4",
    "REPREFILL_TOP6",
    "REPREFILL_TOP4",
)
SCORER_NAMES: tuple[str, ...] = (
    "sel_mass_qspan",
    "sel_mass_last",
    "sel_mass_boundary",
    "max_score_qspan",
    "max_score_qspan_peak",
    "max_score_last",
    "max_score_boundary",
    "top3_score_qspan",
    "top3_score_last",
)
PASS1_RECALL_PS: tuple[int, ...] = (2, 4, 6, 8, 12)
ROUND2_RECALL_PS: tuple[int, ...] = (2, 4, 6)

# Global mutable hook state (single-process per shard, strictly reset on context exit)
EXP_E_STATE: dict[str, Any] = {
    "mode": None,  # None | "CAPTURE_PASS1" | "QUERYMASK_TOP6" | "QUERYMASK_GOLD_PARA" | "CAPTURE_R2_DENSE"
    "use_dense_sdpa": False,
    "score_layers": set(DEFAULT_SCORE_LAYERS),
    # Pass 1 capture inputs & outputs (per batch item b -> {layer_idx: dict[str, np.ndarray]})
    "p1_q_rel_starts": None,
    "p1_b_rel_starts": None,
    "p1_vecs": None,
    # Query-mask inputs & telemetry
    "qm_allowed_mask": None,       # BoolTensor [B, nb_alloc]
    "qm_q_rel_starts_t": None,     # LongTensor [B]
    "qm_gold_blk_lists": None,     # list[list[int]] for QUERYMASK_GOLD_PARA coverage check
    "qm_stats": collections.defaultdict(
        lambda: {
            "calls": 0,
            "sel_blocks_sum": 0.0,
            "leak_blocks_total": 0,
            "gold_cov_sum": 0.0,
            "gold_cov_cnt": 0,
        }
    ),
    # Round-2 dense capture inputs & outputs (bsz=1)
    "r2_prompt_len": 0,
    "r2_hdr_end_tok": 0,
    "r2_q_marker_tok": 0,
    "r2_q_after_tok": 0,
    "r2_boundary_tok": 0,
    "r2_para_union_mask": None,    # BoolTensor [num_blocks] on GPU/CPU
    "r2_vecs": None,               # {layer_idx: dict[str, np.ndarray]}
}


# ==============================================================================
# Exact UTF-8-Safe Paragraph Parsing & Denoised Prompt Reconstruction
# ==============================================================================


def parse_16k_row_paragraphs(row: dict[str, Any], tok: Any) -> dict[str, Any]:
    """Parse exact UTF-8 paragraphs, token/block spans, and gold supporting paragraph indices for a 16K MuSiQue row.

    Decodes the full prompt once (`tok.decode(ids, skip_special_tokens=False)`) so multi-byte UTF-8 BPE
    sequences never break, then maps exact paragraph character ranges to token spans via `bisect` on
    `offset_mapping` (verified 800/800 bit-identical to `data/exp_c_gold_only/musique_gold_only_800.jsonl`).
    """
    rid = str(row["row_id"])
    plen = int(row["prompt_len"])
    ids = list(row["input_ids"][:plen])
    full_txt = tok.decode(ids, skip_special_tokens=False)
    enc = tok(full_txt, add_special_tokens=False, return_offsets_mapping=True)
    if enc["input_ids"] != ids:
        raise ValueError(f"{rid}: tokenizer round-trip mismatch ({len(enc['input_ids'])} vs {len(ids)})")
    offsets = enc["offset_mapping"]
    starts = [o[0] for o in offsets]
    ends = [o[1] for o in offsets]

    header = "<|im_start|>user\n" + str(row["opener_str"]) + str(row["jitter_str"])
    if not full_txt.startswith(header):
        raise ValueError(f"{rid}: prompt does not start with expected opener+jitter header")
    q_marker = full_txt.rfind("\n\n\n\nQuery: ")
    if q_marker <= len(header):
        raise ValueError(f"{rid}: missing '\\n\\n\\n\\nQuery: ' suffix marker")
    q_after = q_marker + len("\n\n\n\nQuery: ")
    b_marker = full_txt.rfind("<|im_end|>\n<|im_start|>assistant")
    if b_marker <= q_after:
        raise ValueError(f"{rid}: missing assistant boundary marker")

    hdr_end_tok = bisect.bisect_right(ends, len(header))
    q_marker_tok = bisect.bisect_left(starts, q_marker)
    q_after_tok = min(plen - 1, bisect.bisect_right(ends, q_after))
    boundary_tok = min(plen - 1, max(q_after_tok, bisect.bisect_left(starts, b_marker)))
    q_blk_lim = q_marker_tok // R_BLOCK

    body_txt = full_txt[len(header) : q_marker]
    suffix_txt = full_txt[q_marker:]

    paras: list[dict[str, Any]] = []
    cur = len(header)
    for part in body_txt.split("\n\n"):
        cs = cur
        ce = cur + len(part)
        cur = ce + 2
        if not part.strip():
            continue
        ts = bisect.bisect_right(ends, cs)
        te = bisect.bisect_left(starts, ce)
        if te <= ts:
            te = min(plen, ts + 1)
        # Clean blocks strictly excluding sink block 0 and any block straddling `\n\n\n\nQuery:`
        raw_blks = list(range(ts // R_BLOCK, (te + R_BLOCK - 1) // R_BLOCK))
        clean_blks = [b for b in raw_blks if 1 <= b < q_blk_lim]
        if not clean_blks:
            fallback_b = max(1, min(q_blk_lim - 1, ts // R_BLOCK))
            clean_blks = [fallback_b]
        paras.append(
            {
                "idx": len(paras),
                "text": part,
                "ts": ts,
                "te": te,
                "blocks": clean_blks,
            }
        )

    assert len(paras) >= 8, f"{rid}: expected >= 8 paragraphs, got {len(paras)}"

    hop_pidxs: list[int] = []
    for hts, hte in row["gold_answer_token_spans"]:
        mid = (int(hts) + int(hte)) // 2
        hits = [p["idx"] for p in paras if p["ts"] <= mid < p["te"]]
        if not hits:
            hits = [p["idx"] for p in paras if max(p["ts"], int(hts)) < min(p["te"], int(hte))]
        assert hits, f"{rid}: failed to locate gold hop span ({hts}, {hte}) in parsed paragraphs"
        hop_pidxs.append(int(hits[0]))
    gold_para_idxs = sorted(set(hop_pidxs))

    # Authoritative gold_para_microblocks union (clamped strictly below q_blk_lim and >= 1)
    gp_set = {int(b) for b in row.get("gold_para_microblocks", []) if 1 <= int(b) < q_blk_lim}
    for pi in gold_para_idxs:
        gp_set.update(paras[pi]["blocks"])

    return {
        "row_id": rid,
        "prompt_len": plen,
        "header": header,
        "suffix": suffix_txt,
        "hdr_end_tok": hdr_end_tok,
        "q_marker_tok": q_marker_tok,
        "q_after_tok": q_after_tok,
        "boundary_tok": boundary_tok,
        "q_blk_lim": q_blk_lim,
        "paras": paras,
        "gold_hop_para_idxs": hop_pidxs,
        "gold_para_idxs": gold_para_idxs,
        "gold_para_blocks": sorted(gp_set),
    }


def build_reconstructed_prompt(
    parsed: dict[str, Any],
    chosen_pidxs: Sequence[int],
    tok: Any,
    *,
    need_para_spans: bool = False,
) -> dict[str, Any]:
    """Reconstruct exact ChatML prompt containing ONLY `chosen_pidxs` in their original relative order."""
    ordered = sorted({int(i) for i in chosen_pidxs})
    header = parsed["header"]
    suffix = parsed["suffix"]
    paras = parsed["paras"]
    body_parts = [paras[i]["text"] for i in ordered]
    full_txt = header + "\n\n".join(body_parts) + suffix

    if not need_para_spans:
        ids = tok.encode(full_txt, add_special_tokens=False)
        return {
            "ordered_pidxs": ordered,
            "prompt_ids": ids,
            "prompt_len": len(ids),
            "text": full_txt,
        }

    enc = tok(full_txt, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"]
    plen = len(ids)
    offsets = enc["offset_mapping"]
    starts = [o[0] for o in offsets]
    ends = [o[1] for o in offsets]

    q_marker = len(full_txt) - len(suffix)
    q_after = q_marker + len("\n\n\n\nQuery: ")
    b_marker = full_txt.rfind("<|im_end|>\n<|im_start|>assistant")
    hdr_end_tok = bisect.bisect_right(ends, len(header))
    q_marker_tok = bisect.bisect_left(starts, q_marker)
    q_after_tok = min(plen - 1, bisect.bisect_right(ends, q_after))
    boundary_tok = min(plen - 1, max(q_after_tok, bisect.bisect_left(starts, b_marker)))
    num_blocks = math.ceil(plen / R_BLOCK)

    sub_paras: list[dict[str, Any]] = []
    para_union_blks: set[int] = set()
    cur = len(header)
    for local_i, orig_pi in enumerate(ordered):
        txt = paras[orig_pi]["text"]
        cs = cur
        ce = cur + len(txt)
        cur = ce + 2
        ts = bisect.bisect_right(ends, cs)
        te = bisect.bisect_left(starts, ce)
        if te <= ts:
            te = min(plen, ts + 1)
        # Physical blocks covering tokens [ts, te). Since Round-2 zeroes out tokens < hdr_end_tok
        # and >= q_marker_tok BEFORE block-max pooling, every block in [ts//4 .. (te-1)//4] is clean!
        blks = list(range(ts // R_BLOCK, (te + R_BLOCK - 1) // R_BLOCK))
        blks = [b for b in blks if 0 <= b < num_blocks]
        if not blks:
            blks = [min(num_blocks - 1, ts // R_BLOCK)]
        para_union_blks.update(blks)
        sub_paras.append(
            {
                "local_idx": local_i,
                "orig_idx": orig_pi,
                "ts": ts,
                "te": te,
                "blocks": blks,
            }
        )

    return {
        "ordered_pidxs": ordered,
        "prompt_ids": ids,
        "prompt_len": plen,
        "text": full_txt,
        "hdr_end_tok": hdr_end_tok,
        "q_marker_tok": q_marker_tok,
        "q_after_tok": q_after_tok,
        "boundary_tok": boundary_tok,
        "num_blocks": num_blocks,
        "sub_paras": sub_paras,
        "para_union_blks": sorted(para_union_blks),
    }


# ==============================================================================
# Paragraph Self-Scoring & Recall@P Metrics (Zero External Retriever)
# ==============================================================================


def _reduce_query_block_tensors_to_vecs(
    raw_q: torch.Tensor,   # [N_qspan, num_blocks] FP32 (summed over H_kv groups)
    sel_q: torch.Tensor,   # [N_qspan, num_blocks] FP32 (selected mass summed over H_kv groups)
    b_rel_in_qspan: int,
) -> dict[str, np.ndarray]:
    """Reduce `[N_qspan, num_blocks]` tensors on GPU into 7 compact `[num_blocks]` FP32 CPU numpy arrays."""
    n_qs = int(raw_q.shape[0])
    b0 = max(0, min(n_qs - 1, int(b_rel_in_qspan)))
    return {
        "raw_last": raw_q[-1].detach().float().cpu().numpy(),
        "sel_last": sel_q[-1].detach().float().cpu().numpy(),
        "raw_qspan_mean": raw_q.mean(dim=0).detach().float().cpu().numpy(),
        "raw_qspan_max": raw_q.max(dim=0).values.detach().float().cpu().numpy(),
        "sel_qspan_mean": sel_q.mean(dim=0).detach().float().cpu().numpy(),
        "raw_boundary_mean": raw_q[b0:].mean(dim=0).detach().float().cpu().numpy(),
        "sel_boundary_mean": sel_q[b0:].mean(dim=0).detach().float().cpu().numpy(),
    }


def _top_m_mean(vals: np.ndarray, m: int = 3) -> float:
    if vals.size == 0:
        return 0.0
    if vals.size <= m:
        return float(vals.mean())
    part = np.partition(vals, vals.size - m)[-m:]
    return float(part.mean())


def score_paragraphs_all_methods(
    paras_blocks: Sequence[Sequence[int]],
    layer_vecs: dict[int, dict[str, np.ndarray]],
    score_layers: Sequence[int],
) -> dict[str, list[int]]:
    """Rank paragraph indices `0..M-1` (descending score) for all 9 self-scoring methods.

    For `sel_mass_*`, zero-mass ties are cleanly broken by the corresponding continuous `max_score_*`
    (never arbitrary index 0) and finally by `-para_idx` for determinism.
    """
    avail_layers = [int(l) for l in score_layers if int(l) in layer_vecs]
    assert avail_layers, f"No score layers captured! Expected subset of {list(score_layers)}, got {list(layer_vecs)}"
    n_p = len(paras_blocks)
    n_l = float(len(avail_layers))

    scores: dict[str, np.ndarray] = {name: np.zeros(n_p, dtype=np.float64) for name in SCORER_NAMES}

    for lidx in avail_layers:
        lv = layer_vecs[lidx]
        rl = lv["raw_last"]
        sl = lv["sel_last"]
        rqm = lv["raw_qspan_mean"]
        rqx = lv["raw_qspan_max"]
        sqm = lv["sel_qspan_mean"]
        rbm = lv["raw_boundary_mean"]
        sbm = lv["sel_boundary_mean"]
        nb = rl.shape[0]

        for pi, blks in enumerate(paras_blocks):
            valid_b = [b for b in blks if 0 <= b < nb]
            if not valid_b:
                continue
            idx = np.asarray(valid_b, dtype=np.int64)
            v_rl = rl[idx]
            v_sl = sl[idx]
            v_rqm = rqm[idx]
            v_rqx = rqx[idx]
            v_sqm = sqm[idx]
            v_rbm = rbm[idx]
            v_sbm = sbm[idx]

            scores["sel_mass_qspan"][pi] += float(v_sqm.sum())
            scores["sel_mass_last"][pi] += float(v_sl.sum())
            scores["sel_mass_boundary"][pi] += float(v_sbm.sum())
            scores["max_score_qspan"][pi] += float(v_rqm.max())
            scores["max_score_qspan_peak"][pi] += float(v_rqx.max())
            scores["max_score_last"][pi] += float(v_rl.max())
            scores["max_score_boundary"][pi] += float(v_rbm.max())
            scores["top3_score_qspan"][pi] += _top_m_mean(v_rqm, m=3)
            scores["top3_score_last"][pi] += _top_m_mean(v_rl, m=3)

    for name in SCORER_NAMES:
        scores[name] /= n_l

    tie_fallback = {
        "sel_mass_qspan": "max_score_qspan",
        "sel_mass_last": "max_score_last",
        "sel_mass_boundary": "max_score_boundary",
    }

    ranked: dict[str, list[int]] = {}
    for name in SCORER_NAMES:
        pri = scores[name]
        sec = scores[tie_fallback[name]] if name in tie_fallback else None
        order = sorted(
            range(n_p),
            key=lambda pi: (
                float(pri[pi]),
                float(sec[pi]) if sec is not None else 0.0,
                -pi,
            ),
            reverse=True,
        )
        ranked[name] = order
    return ranked


def compute_recall_at_p(
    ranked_orig_pidxs: Sequence[int],
    gold_para_idxs: Sequence[int],
    gold_hop_para_idxs: Sequence[int],
    ps: Sequence[int],
) -> dict[str, dict[str, float]]:
    """Compute both exact all-gold-paras recall and mean hop-para recall at every cutoff `P`."""
    gold_set = set(int(x) for x in gold_para_idxs)
    n_hops = max(1, len(gold_hop_para_idxs))
    out: dict[str, dict[str, float]] = {}
    for p in ps:
        top_set = set(int(x) for x in ranked_orig_pidxs[: int(p)])
        all_gold = 1.0 if (gold_set and gold_set <= top_set) else 0.0
        hop_hits = sum(1 for hp in gold_hop_para_idxs if int(hp) in top_set)
        out[str(p)] = {
            "all_gold": float(all_gold),
            "hop_recall": round(hop_hits / float(n_hops), 6),
        }
    return out


# ==============================================================================
# Reversible Model Hooks (Pass-1 Scoring, QueryMask, Round-2 Dense Scoring, SDPA)
# ==============================================================================


@contextlib.contextmanager
def exp_e_patches(
    model: torch.nn.Module,
    *,
    score_layers: Sequence[int] = DEFAULT_SCORE_LAYERS,
    q_chunk: int = 256,
) -> Iterator[None]:
    """Single clean reversible patch over all `LoopAttention` layers (restores bit-exact originals on exit)."""
    layers = get_loop_attention_layers(model)
    assert len(layers) > 0, "exp_e_patches found 0 LoopAttention layers!"
    score_set = {int(l) for l in score_layers}
    EXP_E_STATE["score_layers"] = score_set

    saved_sel: list[tuple[LoopAttention, Any]] = []
    saved_attn: list[tuple[LoopAttention, Any]] = []

    for mod in layers:
        lidx = int(mod.layer_idx)
        orig_sel = mod._select_topk_blocks
        orig_attn = mod._masked_attention_with_lse
        saved_sel.append((mod, orig_sel))
        saved_attn.append((mod, orig_attn))

        def _make_sel(orig_fn: Any, layer_id: int) -> Any:
            def _wrapped_sel(
                self: LoopAttention,
                block_scores: torch.Tensor,
                avail_mask: torch.Tensor,
                budget_tokens: int,
            ) -> torch.Tensor:
                st_mode = EXP_E_STATE["mode"]
                if st_mode is None:
                    return orig_fn(block_scores, avail_mask, budget_tokens)

                if st_mode == "CAPTURE_PASS1":
                    sel = orig_fn(block_scores, avail_mask, budget_tokens)
                    if layer_id in EXP_E_STATE["score_layers"] and block_scores.shape[2] > 1:
                        assert self.exact_qk_agg == "prob_max", (
                            f"Exp-E Pass-1 requires exact_qk_agg='prob_max', got {self.exact_qk_agg!r} at L{layer_id}"
                        )
                        bsz = int(block_scores.shape[0])
                        nq = int(block_scores.shape[2])
                        q_starts = EXP_E_STATE["p1_q_rel_starts"]
                        b_starts = EXP_E_STATE["p1_b_rel_starts"]
                        p1_vecs = EXP_E_STATE["p1_vecs"]
                        assert q_starts is not None and b_starts is not None and p1_vecs is not None
                        with torch.no_grad():
                            for b_i in range(bsz):
                                qs = max(0, min(nq - 1, int(q_starts[b_i])))
                                bs = max(qs, min(nq - 1, int(b_starts[b_i])))
                                sc_sub = block_scores[b_i, :, qs:, :].float()       # [H_kv, N_qs, nb]
                                sl_sub = sel[b_i, :, qs:, :].float()
                                raw_q = sc_sub.sum(dim=0)                           # [N_qs, nb]
                                sel_q = (sc_sub * sl_sub).sum(dim=0)                # [N_qs, nb]
                                p1_vecs[b_i][layer_id] = _reduce_query_block_tensors_to_vecs(
                                    raw_q, sel_q, bs - qs
                                )
                    return sel

                if st_mode in ("QUERYMASK_TOP6", "QUERYMASK_GOLD_PARA"):
                    allowed_mask = EXP_E_STATE["qm_allowed_mask"]
                    q_thr = EXP_E_STATE["qm_q_rel_starts_t"]
                    assert allowed_mask is not None and q_thr is not None
                    bsz = int(avail_mask.shape[0])
                    nq = int(avail_mask.shape[2])
                    nb = int(avail_mask.shape[-1])
                    assert allowed_mask.shape[0] == bsz and allowed_mask.shape[1] >= nb, (
                        f"QueryMask shape mismatch: allowed={tuple(allowed_mask.shape)} vs avail={tuple(avail_mask.shape)}"
                    )
                    allow_nb = allowed_mask[:, :nb]  # [B, nb]
                    sel_allowed = avail_mask & allow_nb[:, None, None, :]

                    if nq == 1:
                        # Autoregressive decode step (`pos >= prompt_len`): strictly query/decode mask!
                        return sel_allowed

                    # Tail forward pass (`s_tail .. prompt_len`):
                    #   - Context haystack tokens (`q_rel < q_thr[b]`): exact unmodified T1_64 (preserves exact 16K prefill KV/GDN!)
                    #   - Query & boundary tokens (`q_rel >= q_thr[b]`): strictly `avail_mask & allowed_mask` (ZERO distractors!)
                    sel_t1 = orig_fn(block_scores, avail_mask, budget_tokens)
                    q_ar = torch.arange(nq, device=avail_mask.device, dtype=torch.long).view(1, 1, nq, 1)
                    is_q = q_ar >= q_thr.view(bsz, 1, 1, 1)
                    sel = torch.where(is_q, sel_allowed, sel_t1)

                    # Lightweight exact integrity telemetry at final answer-boundary token (`q = -1`)
                    with torch.no_grad():
                        s_last = sel[:, :, -1, :]  # [B, H_kv, nb]
                        leak = int((s_last & (~allow_nb[:, None, :])).sum().item())
                        assert leak == 0, f"CRITICAL: {st_mode} L{layer_id} leaked {leak} distractor blocks!"
                        st = EXP_E_STATE["qm_stats"][f"{st_mode}:L{layer_id}"]
                        st["calls"] += bsz
                        st["sel_blocks_sum"] += float(s_last.sum(dim=-1).float().mean(dim=-1).sum().item())
                        st["leak_blocks_total"] += leak
                        if st_mode == "QUERYMASK_GOLD_PARA":
                            gold_lists = EXP_E_STATE["qm_gold_blk_lists"]
                            if gold_lists is not None:
                                s_any_h = s_last.any(dim=1)  # [B, nb]
                                for b_i, gblks in enumerate(gold_lists):
                                    vg = [g for g in gblks if 0 <= g < nb]
                                    if vg:
                                        cov = float(s_any_h[b_i, vg].float().mean().item())
                                        st["gold_cov_sum"] += cov
                                        st["gold_cov_cnt"] += 1
                    return sel

                return orig_fn(block_scores, avail_mask, budget_tokens)

            return _wrapped_sel

        def _make_attn(orig_fn: Any, layer_id: int) -> Any:
            def _wrapped_attn(
                self: LoopAttention,
                q: torch.Tensor,
                k: torch.Tensor,
                v: torch.Tensor,
                valid_mask: torch.Tensor,
                external_additive_mask: torch.Tensor | None = None,
            ) -> tuple[torch.Tensor, torch.Tensor]:
                # Optional Round-2 denoised dense attention score capture (during REPREFILL_TOP8 prefill ONLY)
                if (
                    EXP_E_STATE["mode"] == "CAPTURE_R2_DENSE"
                    and layer_id in EXP_E_STATE["score_layers"]
                    and q.shape[2] > 1
                    and k.shape[2] == EXP_E_STATE["r2_prompt_len"]
                ):
                    with torch.no_grad():
                        bsz_q = int(q.shape[0])
                        assert bsz_q == 1, f"CAPTURE_R2_DENSE expects bsz=1, got {bsz_q}"
                        nq_tot = int(q.shape[2])
                        nk_tot = int(k.shape[2])
                        past_len = nk_tot - nq_tot
                        q_after_tok = int(EXP_E_STATE["r2_q_after_tok"])
                        b_tok = int(EXP_E_STATE["r2_boundary_tok"])
                        hdr_end_tok = int(EXP_E_STATE["r2_hdr_end_tok"])
                        q_marker_tok = int(EXP_E_STATE["r2_q_marker_tok"])
                        q_rel = max(0, q_after_tok - past_len)
                        assert past_len <= q_after_tok, (
                            f"Final prefill chunk starts at {past_len} > q_after_tok={q_after_tok}"
                        )
                        q_sub = q[:, :, q_rel:, :]  # [1, H_q, N_qs, d_h]
                        n_qs = int(q_sub.shape[2])
                        h_kv = self.num_key_value_heads
                        g = self.num_key_value_groups
                        q_g = q_sub.view(1, h_kv, g, n_qs, self.head_dim).float()
                        logits = torch.matmul(
                            q_g * self.scaling, k.float().unsqueeze(2).transpose(-2, -1)
                        )  # [1, H_kv, G, N_qs, N_k]
                        q_pos = torch.arange(past_len + q_rel, nk_tot, device=q.device, dtype=torch.long).view(
                            1, 1, 1, n_qs, 1
                        )
                        k_pos = torch.arange(nk_tot, device=q.device, dtype=torch.long).view(1, 1, 1, 1, nk_tot)
                        logits = logits.masked_fill(k_pos > q_pos, float("-inf"))
                        probs = torch.softmax(logits, dim=-1)  # exact full causal softmax over 0..q_pos
                        probs_group = probs.sum(dim=2).squeeze(0)  # [H_kv, N_qs, N_k]

                        # Zero out sink/header tokens and suffix/query tokens BEFORE block pooling -> ZERO boundary bleed!
                        if hdr_end_tok > 0:
                            probs_group[:, :, :hdr_end_tok] = 0.0
                        if q_marker_tok < nk_tot:
                            probs_group[:, :, q_marker_tok:] = 0.0

                        num_blks = math.ceil(nk_tot / self.r_block)
                        pad_k = num_blks * self.r_block - nk_tot
                        if pad_k > 0:
                            probs_group = F.pad(probs_group, (0, pad_k), value=0.0)
                        # Exact prob_max block scores [H_kv, N_qs, num_blks]
                        blk_sc = probs_group.view(h_kv, n_qs, num_blks, self.r_block).max(dim=-1).values

                        # Position-unbiased Top-16 block selection strictly over the 8 candidate paragraphs (NO w_local exclusion!)
                        para_mask = EXP_E_STATE["r2_para_union_mask"].to(device=q.device, dtype=torch.bool)
                        para_mask_3d = para_mask[:num_blks].view(1, 1, num_blks).expand(h_kv, n_qs, num_blks)
                        k_eff = min(16, int(para_mask[:num_blks].sum().item()))
                        if k_eff > 0:
                            masked_sc = blk_sc.masked_fill(~para_mask_3d, float("-inf"))
                            top_vals, top_idx = torch.topk(masked_sc, k=k_eff, dim=-1, largest=True, sorted=False)
                            valid_top = torch.isfinite(top_vals)
                            sel_mask = torch.zeros_like(para_mask_3d)
                            sel_mask.scatter_(-1, top_idx, valid_top)
                        else:
                            sel_mask = torch.zeros_like(para_mask_3d)

                        raw_q = blk_sc.sum(dim=0)                       # [N_qs, num_blks]
                        sel_q = (blk_sc * sel_mask.float()).sum(dim=0)  # [N_qs, num_blks]
                        b_rel_in_qs = max(0, b_tok - (past_len + q_rel))
                        EXP_E_STATE["r2_vecs"][layer_id] = _reduce_query_block_tensors_to_vecs(
                            raw_q, sel_q, b_rel_in_qs
                        )

                # Delegate actual attention output computation
                if self.mode == "dense" and int(self.num_rounds) == 1 and EXP_E_STATE["use_dense_sdpa"]:
                    return dense_sdpa_masked_attention(self, q, k, v, valid_mask, external_additive_mask)

                nq = int(q.shape[2])
                nk = int(k.shape[2])
                if nq <= q_chunk or nk <= 8192:
                    return orig_fn(q, k, v, valid_mask, external_additive_mask)

                outs: list[torch.Tensor] = []
                lses: list[torch.Tensor] = []
                for start in range(0, nq, q_chunk):
                    end = min(start + q_chunk, nq)
                    q_c = q[:, :, start:end, :]
                    vm_c = valid_mask[:, :, start:end, :] if valid_mask.shape[2] > 1 else valid_mask
                    em_c = None
                    if external_additive_mask is not None:
                        em_c = (
                            external_additive_mask[:, :, start:end, :]
                            if external_additive_mask.shape[2] > 1
                            else external_additive_mask
                        )
                    o_c, l_c = orig_fn(q_c, k, v, vm_c, em_c)
                    outs.append(o_c)
                    lses.append(l_c)
                return torch.cat(outs, dim=1), torch.cat(lses, dim=1)

            return _wrapped_attn

        mod._select_topk_blocks = types.MethodType(_make_sel(orig_sel, lidx), mod)  # type: ignore[method-assign]
        mod._masked_attention_with_lse = types.MethodType(_make_attn(orig_attn, lidx), mod)  # type: ignore[method-assign]

    try:
        yield
    finally:
        EXP_E_STATE["mode"] = None
        EXP_E_STATE["use_dense_sdpa"] = False
        EXP_E_STATE["p1_q_rel_starts"] = None
        EXP_E_STATE["p1_b_rel_starts"] = None
        EXP_E_STATE["p1_vecs"] = None
        EXP_E_STATE["qm_allowed_mask"] = None
        EXP_E_STATE["qm_q_rel_starts_t"] = None
        EXP_E_STATE["qm_gold_blk_lists"] = None
        EXP_E_STATE["r2_para_union_mask"] = None
        EXP_E_STATE["r2_vecs"] = None
        for mod, orig in saved_sel:
            mod._select_topk_blocks = orig  # type: ignore[method-assign]
        for mod, orig in saved_attn:
            mod._masked_attention_with_lse = orig  # type: ignore[method-assign]


@contextlib.contextmanager
def sparse_t1_64_ctx(model: torch.nn.Module) -> Iterator[None]:
    with _eval_loop_intervention_context(
        model, mode="one_shot_sparse", num_rounds=1, B_total=64, clear_b1_b2=True, clear_round_budgets=True
    ):
        prev_sdpa = EXP_E_STATE["use_dense_sdpa"]
        EXP_E_STATE["use_dense_sdpa"] = False
        try:
            yield
        finally:
            EXP_E_STATE["use_dense_sdpa"] = prev_sdpa


@contextlib.contextmanager
def clean_dense_ctx(model: torch.nn.Module) -> Iterator[None]:
    with _eval_loop_intervention_context(model, mode="dense", num_rounds=1):
        prev_sdpa = EXP_E_STATE["use_dense_sdpa"]
        EXP_E_STATE["use_dense_sdpa"] = True
        try:
            yield
        finally:
            EXP_E_STATE["use_dense_sdpa"] = prev_sdpa


@torch.no_grad()
def greedy_generate_clean_dense(
    model: torch.nn.Module,
    prompt_ids: Sequence[int],
    *,
    max_new_tokens: int,
    eos_token_ids: set[int],
    device: torch.device,
    prefill_chunk_size: int = 4096,
    capture_r2_meta: dict[str, Any] | None = None,
) -> tuple[list[int], dict[int, dict[str, np.ndarray]] | None]:
    """Unpadded `bsz=1` clean `DENSE` prefill + greedy decode, optionally capturing Round-2 denoised attention scores."""
    n_prompt = len(prompt_ids)
    assert n_prompt > 0
    ids_t = torch.tensor(prompt_ids, dtype=torch.long, device=device).unsqueeze(0)

    # Plan chunk boundaries so the final chunk ALWAYS contains `[q_after_tok .. n_prompt - 1]` in full
    if n_prompt <= prefill_chunk_size:
        chunks = [(0, n_prompt)]
    else:
        q_after = int(capture_r2_meta["q_after_tok"]) if capture_r2_meta is not None else n_prompt
        chunks = []
        pos = 0
        while pos < n_prompt:
            nxt = min(pos + prefill_chunk_size, n_prompt)
            if capture_r2_meta is not None and nxt < n_prompt and nxt > q_after:
                # End current chunk strictly before `q_after` so next (final) chunk holds the full question span
                if q_after > pos:
                    nxt = q_after
            chunks.append((pos, nxt))
            pos = nxt

    r2_vecs: dict[int, dict[str, np.ndarray]] | None = None
    if capture_r2_meta is not None:
        r2_vecs = {}
        num_blks = int(capture_r2_meta["num_blocks"])
        pmask = torch.zeros(num_blks, dtype=torch.bool, device=device)
        ublks = [int(b) for b in capture_r2_meta["para_union_blks"] if 0 <= int(b) < num_blks]
        if ublks:
            pmask[ublks] = True
        EXP_E_STATE["r2_prompt_len"] = n_prompt
        EXP_E_STATE["r2_hdr_end_tok"] = int(capture_r2_meta["hdr_end_tok"])
        EXP_E_STATE["r2_q_marker_tok"] = int(capture_r2_meta["q_marker_tok"])
        EXP_E_STATE["r2_q_after_tok"] = int(capture_r2_meta["q_after_tok"])
        EXP_E_STATE["r2_boundary_tok"] = int(capture_r2_meta["boundary_tok"])
        EXP_E_STATE["r2_para_union_mask"] = pmask
        EXP_E_STATE["r2_vecs"] = r2_vecs

    cache = None
    last_logits: torch.Tensor | None = None
    prev_mode = EXP_E_STATE["mode"]
    try:
        for start, end in chunks:
            is_final = end == n_prompt
            if capture_r2_meta is not None and is_final:
                EXP_E_STATE["mode"] = "CAPTURE_R2_DENSE"
            else:
                EXP_E_STATE["mode"] = None
            out = model(
                input_ids=ids_t[:, start:end],
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
            )
            cache = out.past_key_values
            if is_final:
                last_logits = out.logits[:, -1, :]
    finally:
        EXP_E_STATE["mode"] = prev_mode
        EXP_E_STATE["r2_para_union_mask"] = None
        EXP_E_STATE["r2_vecs"] = None

    assert last_logits is not None
    next_tok = int(last_logits.argmax(dim=-1).item())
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
    del cache
    return gen, r2_vecs


# ==============================================================================
# Batching & Merge / Statistical Analysis (`C=327` Paired Cluster Bootstrap)
# ==============================================================================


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


def _load_expc_gold_dense_records(ref_expc_dir: str | None) -> dict[str, dict[str, Any]]:
    if not ref_expc_dir:
        return {}
    d = Path(ref_expc_dir)
    if not d.is_dir():
        return {}
    out: dict[str, dict[str, Any]] = {}
    for p in sorted(d.glob("shard*_records.jsonl")):
        for line in p.open(encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("mode") == "GOLD_DENSE":
                out[str(r["row_id"])] = {
                    "row_id": str(r["row_id"]),
                    "mode": "EXP_C_GOLD_DENSE",
                    "hops": int(r["hops"]),
                    "cluster_id": str(r.get("cluster_id") or r["row_id"]),
                    "prompt_len": int(r.get("prompt_len", 0)),
                    "em": float(r["em"]),
                    "f1": float(r["f1"]),
                }
    return out


def _load_ref_16k_preds(ref_path: str | None) -> dict[str, dict[str, float]]:
    if not ref_path or not Path(ref_path).is_file():
        return {}
    out: dict[str, dict[str, float]] = {}
    for line in Path(ref_path).open(encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        rid = str(r["row_id"])
        out[rid] = {
            "em": float(r.get("em_open", r.get("em", 0.0))),
            "f1": float(r.get("f1_open", r.get("f1", 0.0))),
        }
    return out


def _summarize_recall_records(
    scoring_recs: Sequence[dict[str, Any]],
    section: str,
    ps: Sequence[int],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    valid_recs = [r for r in scoring_recs if section in r and r[section]]
    if not valid_recs:
        return out
    for sname in SCORER_NAMES:
        s_entry: dict[str, Any] = {}
        for p in ps:
            pk = str(p)
            vals_all: list[float] = []
            vals_hop: list[float] = []
            by_h: dict[int, list[tuple[float, float]]] = collections.defaultdict(list)
            for r in valid_recs:
                sc_block = r[section].get("scorers", r[section])
                if sname not in sc_block:
                    continue
                rp = sc_block[sname]["recall_at_p"].get(pk)
                if rp is None:
                    continue
                ag = float(rp["all_gold"])
                hr = float(rp["hop_recall"])
                vals_all.append(ag)
                vals_hop.append(hr)
                by_h[int(r["hops"])].append((ag, hr))
            if not vals_all:
                continue
            per_hop = {}
            for h in sorted(by_h):
                hs = by_h[h]
                per_hop[str(h)] = {
                    "n": len(hs),
                    "all_gold_recall": round(sum(x[0] for x in hs) / len(hs), 6),
                    "mean_hop_recall": round(sum(x[1] for x in hs) / len(hs), 6),
                }
            s_entry[f"P={p}"] = {
                "n": len(vals_all),
                "all_gold_recall": round(sum(vals_all) / len(vals_all), 6),
                "mean_hop_recall": round(sum(vals_hop) / len(vals_hop), 6),
                "per_hop": per_hop,
            }
        if s_entry:
            out[sname] = s_entry
    return out


def merge_and_analyze(
    out_dir: Path,
    modes: Sequence[str],
    *,
    ref_expc_dir: str | None = None,
    ref_16k_preds: str | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    recs: list[dict[str, Any]] = []
    for p in sorted(out_dir.glob("shard*_records.jsonl")):
        for line in p.open(encoding="utf-8"):
            if line.strip():
                recs.append(json.loads(line))

    scoring_by_rid: dict[str, dict[str, Any]] = {}
    for p in sorted(out_dir.glob("shard*_scoring.jsonl")):
        for line in p.open(encoding="utf-8"):
            if line.strip():
                d = json.loads(line)
                scoring_by_rid[str(d["row_id"])] = d
    scoring_recs = [scoring_by_rid[k] for k in sorted(scoring_by_rid)]

    by_mode: dict[str, dict[str, dict[str, Any]]] = collections.defaultdict(dict)
    for r in recs:
        by_mode[str(r["mode"])][str(r["row_id"])] = r

    expc_map = _load_expc_gold_dense_records(ref_expc_dir)
    if expc_map:
        by_mode["EXP_C_GOLD_DENSE"] = expc_map

    ref16_map = _load_ref_16k_preds(ref_16k_preds)

    # Merge querymask telemetry across shards
    qm_agg: dict[str, dict[str, float]] = collections.defaultdict(
        lambda: {"calls": 0.0, "sel_sum": 0.0, "leak": 0.0, "cov_sum": 0.0, "cov_cnt": 0.0}
    )
    active_scorer = None
    for p in sorted(out_dir.glob("shard*_summary.json")):
        sj = json.loads(p.read_text(encoding="utf-8"))
        m_dict = sj.get("metrics", {})
        if active_scorer is None and m_dict.get("scorer"):
            active_scorer = str(m_dict["scorer"])
        for k, v in m_dict.get("querymask_telemetry", {}).items():
            c = float(v.get("calls", 0))
            qm_agg[k]["calls"] += c
            qm_agg[k]["sel_sum"] += float(v.get("mean_sel_blocks", 0.0)) * c
            qm_agg[k]["leak"] += float(v.get("distractor_leak_blocks", 0))
            cc = float(v.get("gold_cov_cnt", 0))
            if cc > 0 and v.get("mean_gold_para_block_coverage") is not None:
                qm_agg[k]["cov_sum"] += float(v["mean_gold_para_block_coverage"]) * cc
                qm_agg[k]["cov_cnt"] += cc

    qm_telemetry: dict[str, Any] = {}
    total_leak = 0
    for k, v in sorted(qm_agg.items()):
        c = max(v["calls"], 1.0)
        lk = int(round(v["leak"]))
        total_leak += lk
        qm_telemetry[k] = {
            "calls": int(round(v["calls"])),
            "mean_sel_blocks": round(v["sel_sum"] / c, 3),
            "distractor_leak_blocks": lk,
            "mean_gold_para_block_coverage": round(v["cov_sum"] / v["cov_cnt"], 6) if v["cov_cnt"] > 0 else None,
        }

    # Per-mode metrics (+ conditioned-on-all-gold-retrieved F1/EM!)
    ordered_modes = list(modes) + (["EXP_C_GOLD_DENSE"] if expc_map and "EXP_C_GOLD_DENSE" not in modes else [])
    per_mode: dict[str, Any] = {}
    for m in ordered_modes:
        items = list(by_mode.get(m, {}).values())
        n = len(items)
        if n == 0:
            continue
        em = sum(float(x["em"]) for x in items) / n
        f1 = sum(float(x["f1"]) for x in items) / n
        per_hop: dict[str, Any] = {}
        for h in (2, 3, 4):
            hi = [x for x in items if int(x["hops"]) == h]
            if hi:
                per_hop[str(h)] = {
                    "n": len(hi),
                    "em": round(sum(float(x["em"]) for x in hi) / len(hi), 6),
                    "f1": round(sum(float(x["f1"]) for x in hi) / len(hi), 6),
                }
        plen_vals = [int(x.get("reconstructed_prompt_len") or x.get("prompt_len") or 0) for x in items]
        entry: dict[str, Any] = {
            "n_items": n,
            "n_clusters": len({str(x["cluster_id"]) for x in items}),
            "mean_prompt_len": round(sum(plen_vals) / n, 1),
            "em": round(em, 6),
            "f1": round(f1, 6),
            "per_hop": per_hop,
        }
        has_sub = [x for x in items if "all_gold_paras_in_subset" in x and x["all_gold_paras_in_subset"] is not None]
        if has_sub:
            hit_items = [x for x in has_sub if float(x["all_gold_paras_in_subset"]) >= 0.5]
            miss_items = [x for x in has_sub if float(x["all_gold_paras_in_subset"]) < 0.5]
            entry["all_gold_in_subset_rate"] = round(len(hit_items) / len(has_sub), 6)
            entry["mean_hop_para_recall_in_subset"] = round(
                sum(float(x.get("hop_para_recall_in_subset", 0.0)) for x in has_sub) / len(has_sub), 6
            )
            entry["n_all_gold_hit"] = len(hit_items)
            entry["f1_when_all_gold_hit"] = (
                round(sum(float(x["f1"]) for x in hit_items) / len(hit_items), 6) if hit_items else None
            )
            entry["em_when_all_gold_hit"] = (
                round(sum(float(x["em"]) for x in hit_items) / len(hit_items), 6) if hit_items else None
            )
            entry["f1_when_missing_gold"] = (
                round(sum(float(x["f1"]) for x in miss_items) / len(miss_items), 6) if miss_items else None
            )
        per_mode[m] = entry

    # Pass-1 & Round-2 paragraph recall tables
    pass1_recall = _summarize_recall_records(scoring_recs, "pass1", PASS1_RECALL_PS)
    round2_recall = _summarize_recall_records(scoring_recs, "round2_on_top8", ROUND2_RECALL_PS)

    # Round-2 iterative self-pruning rescue / regression diagnostics
    r2_recs = [r for r in scoring_recs if r.get("round2_on_top8")]
    round2_diag: dict[str, Any] = {"n_items": len(r2_recs)}
    if r2_recs:
        act = active_scorer or str(r2_recs[0].get("active_scorer", "sel_mass_qspan"))
        changed = [bool(r["round2_on_top8"]["top4_changed"]) for r in r2_recs]
        jaccs = [float(r["round2_on_top8"]["top4_jaccard"]) for r in r2_recs]
        n_top8_all = 0
        n_rescuable = 0
        n_rescued = 0
        n_p1_top4_all = 0
        n_regressed = 0
        n_r2_top4_all = 0
        for r in r2_recs:
            gset = set(int(x) for x in r["gold_para_idxs"])
            p1_t4 = set(int(x) for x in r["round2_on_top8"]["pass1_top4_set"])
            r2_t4 = set(int(x) for x in r["round2_on_top8"]["round2_top4_set"])
            t8 = set(int(x) for x in r["round2_on_top8"]["top8_pidxs_ordered"])
            p1_hit = gset <= p1_t4
            r2_hit = gset <= r2_t4
            t8_hit = gset <= t8
            if t8_hit:
                n_top8_all += 1
            if p1_hit:
                n_p1_top4_all += 1
                if not r2_hit:
                    n_regressed += 1
            elif t8_hit:
                n_rescuable += 1
                if r2_hit:
                    n_rescued += 1
            if r2_hit:
                n_r2_top4_all += 1
        round2_diag.update(
            {
                "active_scorer": act,
                "top4_changed_rate": round(sum(changed) / len(changed), 6),
                "mean_top4_jaccard": round(sum(jaccs) / len(jaccs), 6),
                "pass1_all_gold_recall_at_4": round(n_p1_top4_all / len(r2_recs), 6),
                "round2_all_gold_recall_at_4": round(n_r2_top4_all / len(r2_recs), 6),
                "delta_all_gold_recall_at_4": round((n_r2_top4_all - n_p1_top4_all) / len(r2_recs), 6),
                "pass1_all_gold_recall_at_8": round(n_top8_all / len(r2_recs), 6),
                "n_rescuable_in_top8": n_rescuable,
                "n_rescued_by_round2": n_rescued,
                "rescue_rate_given_rescuable": round(n_rescued / max(n_rescuable, 1), 6) if n_rescuable else None,
                "n_regressed_by_round2": n_regressed,
                "regression_rate_given_p1_hit": round(n_regressed / max(n_p1_top4_all, 1), 6) if n_p1_top4_all else None,
                "per_scorer_recall": round2_recall,
            }
        )

    # Pre-registered paired C=327 cluster bootstraps
    pairs: list[tuple[str, str, str]] = [
        ("REPREFILL_TOP4_minus_T1_64", "REPREFILL_TOP4", "T1_64"),
        ("REPREFILL_TOP6_minus_T1_64", "REPREFILL_TOP6", "T1_64"),
        ("REPREFILL_TOP8_minus_T1_64", "REPREFILL_TOP8", "T1_64"),
        ("ITER2_TOP8_TO_TOP4_minus_T1_64", "ITER2_TOP8_TO_TOP4", "T1_64"),
        ("ITER2_TOP8_TO_TOP4_minus_REPREFILL_TOP4", "ITER2_TOP8_TO_TOP4", "REPREFILL_TOP4"),
        ("ITER2_TOP8_TO_TOP4_minus_REPREFILL_TOP8", "ITER2_TOP8_TO_TOP4", "REPREFILL_TOP8"),
        ("QUERYMASK_TOP6_minus_T1_64", "QUERYMASK_TOP6", "T1_64"),
        ("QUERYMASK_GOLD_PARA_minus_T1_64", "QUERYMASK_GOLD_PARA", "T1_64"),
        ("REPREFILL_TOP6_minus_QUERYMASK_TOP6", "REPREFILL_TOP6", "QUERYMASK_TOP6"),
        ("EXP_C_GOLD_DENSE_minus_T1_64", "EXP_C_GOLD_DENSE", "T1_64"),
        ("EXP_C_GOLD_DENSE_minus_QUERYMASK_GOLD_PARA", "EXP_C_GOLD_DENSE", "QUERYMASK_GOLD_PARA"),
        ("EXP_C_GOLD_DENSE_minus_REPREFILL_TOP6", "EXP_C_GOLD_DENSE", "REPREFILL_TOP6"),
        ("EXP_C_GOLD_DENSE_minus_REPREFILL_TOP8", "EXP_C_GOLD_DENSE", "REPREFILL_TOP8"),
    ]
    bootstraps: dict[str, Any] = {}
    for pname, ma, mb in pairs:
        if ma not in by_mode or mb not in by_mode:
            continue
        common = sorted(set(by_mode[ma]) & set(by_mode[mb]))
        if not common:
            continue
        cids = [str(by_mode[ma][i]["cluster_id"]) for i in common]
        b_entry: dict[str, Any] = {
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
                b_entry["per_hop_f1"][str(h)] = paired_cluster_bootstrap(
                    [float(by_mode[ma][i]["f1"]) for i in hids],
                    [float(by_mode[mb][i]["f1"]) for i in hids],
                    [str(by_mode[ma][i]["cluster_id"]) for i in hids],
                    n_resamples=4000,
                    seed=seed,
                )
        bootstraps[pname] = b_entry

    if ref16_map and "T1_64" in by_mode:
        common = sorted(set(by_mode["T1_64"]) & set(ref16_map))
        if common:
            cids = [str(by_mode["T1_64"][i]["cluster_id"]) for i in common]
            bootstraps["T1_64_minus_REF_16K_T1_64"] = {
                "ref_path": ref_16k_preds,
                "f1": paired_cluster_bootstrap(
                    [float(by_mode["T1_64"][i]["f1"]) for i in common],
                    [float(ref16_map[i]["f1"]) for i in common],
                    cids,
                    n_resamples=4000,
                    seed=seed,
                ),
                "em": paired_cluster_bootstrap(
                    [float(by_mode["T1_64"][i]["em"]) for i in common],
                    [float(ref16_map[i]["em"]) for i in common],
                    cids,
                    n_resamples=4000,
                    seed=seed,
                ),
            }

    # Smoking-Gun Prefill-vs-Readout Decomposition
    decomp: dict[str, Any] = {}
    if all(m in by_mode for m in ("T1_64", "QUERYMASK_GOLD_PARA", "EXP_C_GOLD_DENSE")):
        common = sorted(set(by_mode["T1_64"]) & set(by_mode["QUERYMASK_GOLD_PARA"]) & set(by_mode["EXP_C_GOLD_DENSE"]))
        if common:
            def _decomp_slice(ids_slice: Sequence[str], metric: str) -> dict[str, Any]:
                t1 = sum(float(by_mode["T1_64"][i][metric]) for i in ids_slice) / len(ids_slice)
                qm = sum(float(by_mode["QUERYMASK_GOLD_PARA"][i][metric]) for i in ids_slice) / len(ids_slice)
                gd = sum(float(by_mode["EXP_C_GOLD_DENSE"][i][metric]) for i in ids_slice) / len(ids_slice)
                tot = gd - t1
                fa_part = qm - t1
                pre_part = gd - qm
                return {
                    "n_items": len(ids_slice),
                    "t1_64": round(t1, 6),
                    "querymask_gold_para": round(qm, 6),
                    "exp_c_gold_dense": round(gd, 6),
                    "total_distractor_gap": round(tot, 6),
                    "fa_readout_pollution": round(fa_part, 6),
                    "prefill_gdn_pollution": round(pre_part, 6),
                    "pct_fa_readout": round(100.0 * fa_part / tot, 2) if abs(tot) > 1e-9 else None,
                    "pct_prefill_gdn": round(100.0 * pre_part / tot, 2) if abs(tot) > 1e-9 else None,
                }

            oracle_decomp: dict[str, Any] = {
                "f1": _decomp_slice(common, "f1"),
                "em": _decomp_slice(common, "em"),
                "per_hop_f1": {},
            }
            for h in (2, 3, 4):
                hids = [i for i in common if int(by_mode["T1_64"][i]["hops"]) == h]
                if hids:
                    oracle_decomp["per_hop_f1"][str(h)] = _decomp_slice(hids, "f1")
            decomp["oracle_gold_para_decomposition"] = oracle_decomp

    if all(m in by_mode for m in ("T1_64", "QUERYMASK_TOP6", "REPREFILL_TOP6")):
        common = sorted(set(by_mode["T1_64"]) & set(by_mode["QUERYMASK_TOP6"]) & set(by_mode["REPREFILL_TOP6"]))
        if common:
            t1 = sum(float(by_mode["T1_64"][i]["f1"]) for i in common) / len(common)
            qm = sum(float(by_mode["QUERYMASK_TOP6"][i]["f1"]) for i in common) / len(common)
            rp = sum(float(by_mode["REPREFILL_TOP6"][i]["f1"]) for i in common) / len(common)
            tot = rp - t1
            decomp["self_top6_decomposition_f1"] = {
                "n_items": len(common),
                "t1_64": round(t1, 6),
                "querymask_top6": round(qm, 6),
                "reprefill_top6": round(rp, 6),
                "total_self_denoise_gain": round(tot, 6),
                "fa_readout_gain": round(qm - t1, 6),
                "clean_reprefill_gdn_gain": round(rp - qm, 6),
                "pct_fa_readout": round(100.0 * (qm - t1) / tot, 2) if abs(tot) > 1e-9 else None,
                "pct_clean_reprefill_gdn": round(100.0 * (rp - qm) / tot, 2) if abs(tot) > 1e-9 else None,
            }

    merged = {
        "active_scorer": active_scorer,
        "per_mode": per_mode,
        "pass1_paragraph_recall": pass1_recall,
        "round2_iter2_diagnostics": round2_diag,
        "prefill_vs_readout_decomposition": decomp,
        "bootstraps": bootstraps,
        "querymask_integrity": {
            "total_distractor_leak_blocks": total_leak,
            "per_layer": qm_telemetry,
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(merged, indent=2), encoding="utf-8")
    return merged


# ==============================================================================
# CPU-Only Zero-GPU Sanity Check Suite (2-Item Parser + Synthetic Module + Merge)
# ==============================================================================


def run_cpu_sanity_check(data_path: Path) -> None:
    """Comprehensive CPU-only verification of parser, scorers, QueryMask, Round-2 dense capture, and merge."""
    t0 = time.time()
    print("[CPU Sanity] 1/5 Loading tokenizer & first 2 rows of MuSiQue-16K + Exp-C Gold-Only...", flush=True)
    tok = AutoTokenizer.from_pretrained(DEFAULT_MODEL_ID, local_files_only=True)
    rows: list[dict[str, Any]] = []
    with data_path.open("r", encoding="utf-8") as f:
        for _ in range(2):
            rows.append(json.loads(f.readline()))
    expc_path = _REPO_ROOT / "data/exp_c_gold_only/musique_gold_only_800.jsonl"
    expc_by_id: dict[str, dict[str, Any]] = {}
    if expc_path.is_file():
        with expc_path.open("r", encoding="utf-8") as f:
            for _ in range(5):
                er = json.loads(f.readline())
                expc_by_id[str(er["row_id"])] = er

    parsed_list = [parse_16k_row_paragraphs(r, tok) for r in rows]
    for r, p in zip(rows, parsed_list):
        rid = p["row_id"]
        rec_gold = build_reconstructed_prompt(p, p["gold_para_idxs"], tok, need_para_spans=False)
        if rid in expc_by_id:
            er = expc_by_id[rid]
            expc_ids = er["input_ids"][: int(er["prompt_len"])]
            assert rec_gold["prompt_ids"] == expc_ids, f"{rid}: gold recon mismatch vs Exp-C!"
        rec_top8 = build_reconstructed_prompt(p, list(range(8)), tok, need_para_spans=True)
        assert len(rec_top8["sub_paras"]) == 8
        assert rec_top8["q_after_tok"] > rec_top8["q_marker_tok"] >= rec_top8["hdr_end_tok"]
        print(
            f"  [OK] {rid}: n_paras={len(p['paras'])}, gold_paras={p['gold_para_idxs']}, "
            f"gold_blks={len(p['gold_para_blocks'])}, top8_len={rec_top8['prompt_len']}, Exp-C exact match!",
            flush=True,
        )

    print("[CPU Sanity] 2/5 Testing Pass-1 scorer & Recall@P math...", flush=True)
    p0 = parsed_list[0]
    nb0 = math.ceil(p0["prompt_len"] / R_BLOCK)
    fake_vecs: dict[int, dict[str, np.ndarray]] = {}
    for lidx in DEFAULT_SCORE_LAYERS:
        vec = np.full(nb0, 1e-4, dtype=np.float32)
        sel_v = np.zeros(nb0, dtype=np.float32)
        for gp in p0["gold_para_idxs"]:
            for b in p0["paras"][gp]["blocks"][:4]:
                vec[b] = 0.75
                sel_v[b] = 0.75
        fake_vecs[lidx] = {
            "raw_last": vec,
            "sel_last": sel_v,
            "raw_qspan_mean": vec,
            "raw_qspan_max": vec,
            "sel_qspan_mean": sel_v,
            "raw_boundary_mean": vec,
            "sel_boundary_mean": sel_v,
        }
    ranked = score_paragraphs_all_methods([pa["blocks"] for pa in p0["paras"]], fake_vecs, DEFAULT_SCORE_LAYERS)
    for sname in SCORER_NAMES:
        rec_p = compute_recall_at_p(ranked[sname], p0["gold_para_idxs"], p0["gold_hop_para_idxs"], PASS1_RECALL_PS)
        assert rec_p["4"]["all_gold"] == 1.0 and rec_p["4"]["hop_recall"] == 1.0, f"{sname} failed recall check!"
    print(f"  [OK] All {len(SCORER_NAMES)} scorers ranked gold paragraphs cleanly with Recall@4=1.0", flush=True)

    print("[CPU Sanity] 3/5 Testing reversible hooks on real CPU LoopAttention (Pass1, QueryMask, R2 Dense)...", flush=True)
    torch.manual_seed(0)

    class _TinyLayer(torch.nn.Module):
        def __init__(self, attn: LoopAttention) -> None:
            super().__init__()
            self.self_attn = attn

    class _TinyModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            cfg = LoopAttentionConfig(
                hidden_size=64,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=16,
                layer_idx=11,
                mode="one_shot_sparse",
                num_rounds=1,
                r_block=4,
                n_sink=4,
                w_local=16,
                B_total=16,
                router_type="exact_qk",
                exact_qk_agg="prob_max",
            )
            self.attn = LoopAttention(cfg)
            self.layers = torch.nn.ModuleList([_TinyLayer(self.attn)])

    tiny = _TinyModel().eval()
    orig_sel_fn = tiny.attn._select_topk_blocks
    orig_attn_fn = tiny.attn._masked_attention_with_lse

    # 3a. Compare untouched forward vs CAPTURE_PASS1 (must be BIT-IDENTICAL!)
    x_pre = torch.randn(2, 64, 64)
    x_tail = torch.randn(2, 32, 64)
    with torch.no_grad():
        _, aux_p = tiny.attn(x_pre, return_prefix_state=True)
        ref_out, _ = tiny.attn(x_tail, prefix_kv=aux_p["kv"])

    with exp_e_patches(tiny, score_layers=(11,)):
        # Pass-1 capture
        EXP_E_STATE["p1_q_rel_starts"] = [20, 22]
        EXP_E_STATE["p1_b_rel_starts"] = [28, 28]
        EXP_E_STATE["p1_vecs"] = [{}, {}]
        EXP_E_STATE["mode"] = "CAPTURE_PASS1"
        with torch.no_grad():
            cap_out, _ = tiny.attn(x_tail, prefix_kv=aux_p["kv"])
        assert torch.equal(ref_out, cap_out), "CAPTURE_PASS1 modified forward output!"
        assert 11 in EXP_E_STATE["p1_vecs"][0] and EXP_E_STATE["p1_vecs"][0][11]["sel_qspan_mean"].shape == (24,)

        # 3b. QueryMask: context positions < q_rel_start MUST match ref_out bit-for-bit; query & decode positions MUST have 0 leaks!
        allow = torch.zeros((2, 32), dtype=torch.bool)
        allow[0, [2, 3, 7]] = True
        allow[1, [4, 5, 10, 11]] = True
        EXP_E_STATE["qm_allowed_mask"] = allow
        EXP_E_STATE["qm_q_rel_starts_t"] = torch.tensor([20, 22], dtype=torch.long)
        EXP_E_STATE["qm_gold_blk_lists"] = [[2, 3, 7], [4, 5, 10, 11]]
        EXP_E_STATE["qm_stats"].clear()
        EXP_E_STATE["mode"] = "QUERYMASK_GOLD_PARA"
        with torch.no_grad():
            qm_out, _ = tiny.attn(x_tail, prefix_kv=aux_p["kv"])
            # Decode step N_q = 1
            x_dec = torch.randn(2, 1, 64)
            kv_full = (
                torch.cat([aux_p["kv"][0], torch.randn(2, 2, 32, 16)], dim=2),
                torch.cat([aux_p["kv"][1], torch.randn(2, 2, 32, 16)], dim=2),
            )
            dec_out, _ = tiny.attn(x_dec, prefix_kv=kv_full)
        assert torch.equal(ref_out[0, :20], qm_out[0, :20]), "QueryMask altered context tokens (< q_rel_start) for b=0!"
        assert torch.equal(ref_out[1, :22], qm_out[1, :22]), "QueryMask altered context tokens (< q_rel_start) for b=1!"
        assert dec_out.shape == (2, 1, 64)
        st11 = EXP_E_STATE["qm_stats"]["QUERYMASK_GOLD_PARA:L11"]
        assert st11["leak_blocks_total"] == 0, f"Expected 0 leak blocks, got {st11}"
        assert abs(st11["gold_cov_sum"] / st11["gold_cov_cnt"] - 1.0) < 1e-6, f"Expected 1.0 gold coverage, got {st11}"

        # 3c. Round-2 dense capture (verify zero sink/suffix bleed AND fair last-paragraph scoring!)
        x_r2 = torch.randn(1, 64, 64)
        pmask = torch.zeros(16, dtype=torch.bool)
        pmask[1:12] = True  # paragraphs occupy tokens [4..48) = blocks 1..11; suffix is [48..64) = blocks 12..15
        EXP_E_STATE["r2_prompt_len"] = 64
        EXP_E_STATE["r2_hdr_end_tok"] = 4
        EXP_E_STATE["r2_q_marker_tok"] = 48
        EXP_E_STATE["r2_q_after_tok"] = 52
        EXP_E_STATE["r2_boundary_tok"] = 60
        EXP_E_STATE["r2_para_union_mask"] = pmask
        EXP_E_STATE["r2_vecs"] = {}
        EXP_E_STATE["mode"] = "CAPTURE_R2_DENSE"
        with clean_dense_ctx(tiny), torch.no_grad():
            r2_out, _ = tiny.attn(x_r2)
        assert r2_out.shape == (1, 64, 64)
        v11 = EXP_E_STATE["r2_vecs"][11]
        assert float(v11["raw_qspan_mean"][0]) == 0.0, "Sink block 0 bled into Round-2 score!"
        assert float(v11["raw_qspan_mean"][12:].max()) == 0.0, "Suffix blocks 12..15 bled into Round-2 score!"
        assert float(v11["raw_qspan_mean"][11]) > 0.0, "Last paragraph block 11 was unfairly zeroed!"
        assert float(v11["sel_qspan_mean"][1:12].sum()) > 0.0

    # Verify clean restoration on context exit
    assert tiny.attn._select_topk_blocks == orig_sel_fn
    assert tiny.attn._masked_attention_with_lse == orig_attn_fn
    print("  [OK] Pass-1 bit-exact, QueryMask 0-leak + 1.0 gold cov, Round-2 0-bleed + fair para #8, clean restore!", flush=True)

    print("[CPU Sanity] 4/5 Testing merge_and_analyze & Prefill-vs-Readout decomposition on synthetic shards...", flush=True)
    with tempfile.TemporaryDirectory() as tmpd:
        td = Path(tmpd)
        rec_lines = []
        sc_lines = []
        expc_dir = td / "expc"
        expc_dir.mkdir()
        expc_lines = []
        for i in range(10):
            rid = f"EVAL_MUS_{i:04d}"
            cid = f"cc_{i // 2}"
            hops = 2 + (i % 3)
            scores_m = {
                "T1_64": 0.60,
                "QUERYMASK_TOP6": 0.65,
                "QUERYMASK_GOLD_PARA": 0.68,
                "REPREFILL_TOP8": 0.70,
                "ITER2_TOP8_TO_TOP4": 0.72,
                "REPREFILL_TOP6": 0.71,
                "REPREFILL_TOP4": 0.67,
            }
            for m, f1v in scores_m.items():
                rec_lines.append(
                    json.dumps(
                        {
                            "row_id": rid,
                            "mode": m,
                            "hops": hops,
                            "cluster_id": cid,
                            "prompt_len": 16380,
                            "reconstructed_prompt_len": 1000 if "REPREFILL" in m or "ITER2" in m else 16380,
                            "pred": "foo",
                            "em": 1.0 if f1v >= 0.70 else 0.0,
                            "f1": f1v,
                            "all_gold_paras_in_subset": 1.0 if i < 8 else 0.0,
                            "hop_para_recall_in_subset": 1.0 if i < 8 else 0.5,
                        }
                    )
                )
            expc_lines.append(
                json.dumps(
                    {
                        "row_id": rid,
                        "mode": "GOLD_DENSE",
                        "hops": hops,
                        "cluster_id": cid,
                        "prompt_len": 420,
                        "em": 1.0,
                        "f1": 0.76,
                    }
                )
            )
            sc_lines.append(
                json.dumps(
                    {
                        "row_id": rid,
                        "hops": hops,
                        "cluster_id": cid,
                        "n_paras": 130,
                        "gold_para_idxs": [1, 2],
                        "gold_hop_para_idxs": [1, 2],
                        "active_scorer": "sel_mass_qspan",
                        "pass1": {
                            "scorers": {
                                s: {"top16_pidxs": list(range(16)), "recall_at_p": {str(p): {"all_gold": 1.0, "hop_recall": 1.0} for p in PASS1_RECALL_PS}}
                                for s in SCORER_NAMES
                            }
                        },
                        "round2_on_top8": {
                            "top8_pidxs_ordered": list(range(8)),
                            "pass1_top4_set": [0, 1, 3, 4],
                            "round2_top4_set": [0, 1, 2, 3],
                            "top4_changed": True,
                            "top4_jaccard": 0.6,
                            "scorers": {
                                s: {"ranked8_pidxs": list(range(8)), "recall_at_p": {str(p): {"all_gold": 1.0, "hop_recall": 1.0} for p in ROUND2_RECALL_PS}}
                                for s in SCORER_NAMES
                            },
                        },
                    }
                )
            )
        (td / "shard0_records.jsonl").write_text("\n".join(rec_lines) + "\n", encoding="utf-8")
        (td / "shard0_scoring.jsonl").write_text("\n".join(sc_lines) + "\n", encoding="utf-8")
        (td / "shard0_summary.json").write_text(
            json.dumps({"metrics": {"scorer": "sel_mass_qspan", "querymask_telemetry": {"QUERYMASK_GOLD_PARA:L11": {"calls": 10, "mean_sel_blocks": 72.0, "distractor_leak_blocks": 0, "mean_gold_para_block_coverage": 1.0, "gold_cov_cnt": 10}}}}),
            encoding="utf-8",
        )
        (expc_dir / "shard0_records.jsonl").write_text("\n".join(expc_lines) + "\n", encoding="utf-8")
        res = merge_and_analyze(td, ALL_MODES, ref_expc_dir=str(expc_dir), seed=42)
        od = res["prefill_vs_readout_decomposition"]["oracle_gold_para_decomposition"]["f1"]
        assert abs(od["total_distractor_gap"] - 0.16) < 1e-6
        assert abs(od["fa_readout_pollution"] - 0.08) < 1e-6
        assert abs(od["prefill_gdn_pollution"] - 0.08) < 1e-6
        assert abs(od["pct_fa_readout"] - 50.0) < 1e-3 and abs(od["pct_prefill_gdn"] - 50.0) < 1e-3
        assert res["round2_iter2_diagnostics"]["n_rescued_by_round2"] == 10
        assert res["querymask_integrity"]["total_distractor_leak_blocks"] == 0
    print(f"  [OK] Merge, C=5 bootstrap, Round-2 rescue, and 50%/50% decomposition exact!", flush=True)
    print(f"[CPU Sanity] 5/5 ALL CHECKS PASSED in {time.time() - t0:.2f}s (ZERO GPUs touched!)", flush=True)


# ==============================================================================
# Main GPU Shard Runner & Merge Entrypoint
# ==============================================================================


def _print_merge_report(res: dict[str, Any]) -> None:
    print("\n=== PER-MODE SUMMARY ===")
    for m, v in res["per_mode"].items():
        extra = ""
        if "all_gold_in_subset_rate" in v:
            hit_f1 = v["f1_when_all_gold_hit"]
            hit_s = f"{hit_f1 * 100:.2f}%" if hit_f1 is not None else "n/a"
            extra = f" | all_gold_in={v['all_gold_in_subset_rate']*100:.1f}% (F1|hit={hit_s})"
        print(
            f"  {m:22s} n={v['n_items']:3d} C={v['n_clusters']:3d} len={v['mean_prompt_len']:7.1f} | "
            f"EM={v['em']*100:5.2f}% F1={v['f1']*100:5.2f}%{extra}"
        )

    print("\n=== PASS-1 PARAGRAPH RECALL@P (All-Gold / Mean-Hop) ===")
    for sname, sdict in res.get("pass1_paragraph_recall", {}).items():
        tag = "*" if sname == res.get("active_scorer") else " "
        parts = []
        for p in PASS1_RECALL_PS:
            pk = f"P={p}"
            if pk in sdict:
                parts.append(f"@{p}:{sdict[pk]['all_gold_recall']*100:4.1f}/{sdict[pk]['mean_hop_recall']*100:4.1f}")
        print(f" {tag}{sname:22s} " + " | ".join(parts))

    r2 = res.get("round2_iter2_diagnostics", {})
    if r2.get("n_items", 0) > 0:
        print(
            f"\n=== ROUND-2 ITERATIVE SELF-PRUNING (TOP8 -> TOP4, scorer={r2.get('active_scorer')}) ===\n"
            f"  P1 Rec@4={r2['pass1_all_gold_recall_at_4']*100:.2f}% -> R2 Rec@4={r2['round2_all_gold_recall_at_4']*100:.2f}% "
            f"(Δ={r2['delta_all_gold_recall_at_4']*100:+.2f}pp) | changed={r2['top4_changed_rate']*100:.1f}% Jacc={r2['mean_top4_jaccard']:.3f}\n"
            f"  rescued={r2['n_rescued_by_round2']}/{r2['n_rescuable_in_top8']} | regressed={r2['n_regressed_by_round2']}"
        )

    dec = res.get("prefill_vs_readout_decomposition", {})
    if "oracle_gold_para_decomposition" in dec:
        df = dec["oracle_gold_para_decomposition"]["f1"]
        print(
            f"\n=== PREFILL-VS-READOUT DECOMPOSITION (ORACLE GOLD PARA, F1, n={df['n_items']}) ===\n"
            f"  16K T1_64={df['t1_64']*100:.2f}% -> QUERYMASK_GOLD_PARA={df['querymask_gold_para']*100:.2f}% -> EXP_C_GOLD_DENSE={df['exp_c_gold_dense']*100:.2f}%\n"
            f"  Total Gap={df['total_distractor_gap']*100:+.2f}pp = "
            f"FA Readout {df['fa_readout_pollution']*100:+.2f}pp ({df['pct_fa_readout']}%) + "
            f"Prefill/GDN {df['prefill_gdn_pollution']*100:+.2f}pp ({df['pct_prefill_gdn']}%)"
        )
    if "self_top6_decomposition_f1" in dec:
        sf = dec["self_top6_decomposition_f1"]
        print(
            f"=== SELF TOP-6 DECOMPOSITION (F1, n={sf['n_items']}) ===\n"
            f"  16K T1_64={sf['t1_64']*100:.2f}% -> QUERYMASK_TOP6={sf['querymask_top6']*100:.2f}% -> REPREFILL_TOP6={sf['reprefill_top6']*100:.2f}%\n"
            f"  Total Gain={sf['total_self_denoise_gain']*100:+.2f}pp = "
            f"FA Readout {sf['fa_readout_gain']*100:+.2f}pp ({sf['pct_fa_readout']}%) + "
            f"Clean Re-Prefill/GDN {sf['clean_reprefill_gdn_gain']*100:+.2f}pp ({sf['pct_clean_reprefill_gdn']}%)"
        )

    print("\n=== PAIRED CLUSTER BOOTSTRAPS (C=327, 4000 resamples) ===")
    for k, v in res.get("bootstraps", {}).items():
        f1 = v["f1"]
        em = v["em"]
        print(
            f"  {k:44s} (n={f1['n_items']}, C={f1['n_clusters']}): "
            f"{f1['mean_a']*100:5.2f}% vs {f1['mean_b']*100:5.2f}% | "
            f"ΔF1={f1['delta']*100:+.2f}pp [{f1['ci_low']*100:+.2f},{f1['ci_high']*100:+.2f}] p2={f1['p_value_two_sided']:.4f} | "
            f"ΔEM={em['delta']*100:+.2f}pp"
        )
    print(f"\nQueryMask total distractor leak blocks: {res['querymask_integrity']['total_distractor_leak_blocks']}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Option A — Exp-E Self-Attention Coarse-to-Fine Denoising Probe")
    ap.add_argument("--ckpt", default=None, help="Checkpoint dir or 'base' (Qwen/Qwen3.5-4B)")
    ap.add_argument("--data", default="data/m2_natural_16k_v2/eval/musique_16k_800.jsonl")
    ap.add_argument("--modes", default=",".join(ALL_MODES))
    ap.add_argument("--scorer", default="sel_mass_qspan", choices=list(SCORER_NAMES))
    ap.add_argument("--score_layers", default="11,15,19,23,27,31")
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--ref_expc_dir", default=None, help="Optional Exp-C GOLD_DENSE dir for Prefill-vs-Readout decomposition")
    ap.add_argument("--ref_16k_preds", default=None, help="Optional stored 16K T1_64 preds jsonl for reproducibility cross-check")
    ap.add_argument("--shard_idx", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--bsz", type=int, default=8)
    ap.add_argument("--prefill_chunk_size", type=int, default=2048)
    ap.add_argument("--max_new_tokens", type=int, default=32)
    ap.add_argument("--max_items", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--merge_only", action="store_true")
    ap.add_argument("--cpu_sanity_check", action="store_true")
    args = ap.parse_args()

    data_path = Path(args.data)
    if not data_path.is_absolute():
        data_path = _REPO_ROOT / data_path

    if args.cpu_sanity_check:
        run_cpu_sanity_check(data_path)
        return

    assert args.out_dir, "--out_dir is required unless --cpu_sanity_check"
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = _REPO_ROOT / out_dir
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    for m in modes:
        if m not in ALL_MODES:
            raise ValueError(f"Unknown mode {m!r}; valid modes: {ALL_MODES}")

    def _resolve_opt_path(raw: str | None) -> str | None:
        if not raw:
            return None
        p = Path(raw)
        if p.exists():
            return str(p.resolve())
        alt = _REPO_ROOT / p
        return str(alt.resolve()) if alt.exists() else raw

    if args.merge_only:
        res = merge_and_analyze(
            out_dir,
            modes,
            ref_expc_dir=_resolve_opt_path(args.ref_expc_dir),
            ref_16k_preds=_resolve_opt_path(args.ref_16k_preds),
            seed=args.seed,
        )
        _print_merge_report(res)
        return

    assert args.ckpt, "--ckpt is required unless --merge_only or --cpu_sanity_check"
    score_layers = [int(x.strip()) for x in args.score_layers.split(",") if x.strip()]
    allowed_gpus = assert_cuda_env_allowed()
    assert len(allowed_gpus) >= 1, "GPU run requires CUDA_VISIBLE_DEVICES set within {3,4,5,6,7}"
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")

    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)
    device = torch.device("cuda:0")

    rows = [json.loads(line) for line in data_path.open("r", encoding="utf-8") if line.strip()]
    all_batches = build_batches(rows, max(1, int(args.bsz)))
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
    sc_path = out_dir / f"shard{args.shard_idx}_scoring.jsonl"

    done_modes: set[tuple[str, str]] = set()
    if rec_path.is_file():
        for line in rec_path.open("r", encoding="utf-8"):
            if line.strip():
                d = json.loads(line)
                done_modes.add((str(d["row_id"]), str(d["mode"])))
    done_scoring: set[str] = set()
    if sc_path.is_file():
        for line in sc_path.open("r", encoding="utf-8"):
            if line.strip():
                d = json.loads(line)
                done_scoring.add(str(d["row_id"]))

    tok = AutoTokenizer.from_pretrained(DEFAULT_MODEL_ID, local_files_only=True)
    eos_ids = {int(tok.eos_token_id)} if tok.eos_token_id is not None else set()
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)

    t_parse = time.time()
    parsed_by_rid: dict[str, dict[str, Any]] = {}
    for r in my_rows:
        parsed_by_rid[str(r["row_id"])] = parse_16k_row_paragraphs(r, tok)
    print(
        f"[Exp-E shard {args.shard_idx}] parsed {len(my_rows)} items in {time.time() - t_parse:.1f}s "
        f"({len(my_batches)} batches, bsz={args.bsz}, scorer={args.scorer}, layers={score_layers})",
        flush=True,
    )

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
    ckpt_arg = "base" if args.ckpt == "base" else (_resolve_opt_path(args.ckpt) or str(Path(args.ckpt).resolve()))
    model, geom = load_model_and_geometry(
        ckpt_arg,
        device=device,
        base_model_id=DEFAULT_MODEL_ID,
        dtype=torch.bfloat16,
        override_loop_config=override_cfg,
    )
    model.eval()
    print(
        f"[Exp-E shard {args.shard_idx}] loaded {args.ckpt} arm={geom.get('arm')} step={geom.get('step')} "
        f"in {time.time() - t0:.1f}s; modes={modes}",
        flush=True,
    )

    mode_time: dict[str, float] = collections.defaultdict(float)
    EXP_E_STATE["qm_stats"].clear()
    peak_mem_gb = 0.0
    items_done = 0

    need_reprefill_top8 = ("REPREFILL_TOP8" in modes) or ("ITER2_TOP8_TO_TOP4" in modes)
    need_iter2 = "ITER2_TOP8_TO_TOP4" in modes

    with (
        exp_e_patches(model, score_layers=score_layers, q_chunk=256),
        rec_path.open("a", encoding="utf-8") as fout,
        sc_path.open("a", encoding="utf-8") as fsc,
    ):
        for bi, (s_tail, batch) in enumerate(my_batches):
            rids_b = [str(r["row_id"]) for r in batch]
            batch_needs_work = any(
                (rid not in done_scoring) or any((rid, m) not in done_modes for m in modes)
                for rid in rids_b
            )
            if not batch_needs_work:
                items_done += len(batch)
                continue

            tb = time.time()
            bsz_cur = len(batch)
            plen_cur = int(batch[0]["prompt_len"])
            parsed_b = [parsed_by_rid[rid] for rid in rids_b]

            # ------------------------------------------------------------------
            # 1. Shared 16K Prefix Prefill (`0..s_tail`, exact `T1_64`)
            # ------------------------------------------------------------------
            t_pre = time.time()
            with torch.no_grad(), sparse_t1_64_ctx(model):
                EXP_E_STATE["mode"] = None
                prefix_cache = prefill_shared_prefix_batch(
                    model, batch, s_tail, device=device, prefill_chunk_size=args.prefill_chunk_size
                )
            mode_time["_prefill_16k"] += time.time() - t_pre

            # ------------------------------------------------------------------
            # 2. Pass 1 (`T1_64` tail + self-scoring across L11..L31 + greedy decode)
            # ------------------------------------------------------------------
            t_p1 = time.time()
            EXP_E_STATE["p1_q_rel_starts"] = [p["q_after_tok"] - s_tail for p in parsed_b]
            EXP_E_STATE["p1_b_rel_starts"] = [p["boundary_tok"] - s_tail for p in parsed_b]
            EXP_E_STATE["p1_vecs"] = [{} for _ in range(bsz_cur)]
            EXP_E_STATE["mode"] = "CAPTURE_PASS1"
            try:
                with torch.no_grad(), sparse_t1_64_ctx(model):
                    gens_t1 = run_tail_and_decode_batch_from_prefix(
                        model,
                        batch,
                        s_tail,
                        prefix_cache,
                        None,
                        eos_ids=eos_ids,
                        device=device,
                        max_new_tokens=args.max_new_tokens,
                    )
            finally:
                EXP_E_STATE["mode"] = None
            p1_vecs_batch = EXP_E_STATE["p1_vecs"]
            EXP_E_STATE["p1_vecs"] = None
            mode_time["T1_64"] += time.time() - t_p1

            # Score all paragraphs for each item in the batch across all 9 scorers
            p1_ranked_all: list[dict[str, list[int]]] = []
            p1_top4: list[list[int]] = []
            p1_top6: list[list[int]] = []
            p1_top8: list[list[int]] = []
            for b_i, (r, p, g_t1) in enumerate(zip(batch, parsed_b, gens_t1)):
                rid = rids_b[b_i]
                ranked_b = score_paragraphs_all_methods(
                    [pa["blocks"] for pa in p["paras"]],
                    p1_vecs_batch[b_i],
                    score_layers,
                )
                p1_ranked_all.append(ranked_b)
                act_order = ranked_b[args.scorer]
                p1_top4.append(sorted(act_order[:4]))
                p1_top6.append(sorted(act_order[:6]))
                p1_top8.append(sorted(act_order[:8]))

                if "T1_64" in modes and (rid, "T1_64") not in done_modes:
                    pred = tok.decode(g_t1, skip_special_tokens=True).strip()
                    em, f1 = score_musique_prediction(pred, str(r["answer"]), list(r.get("answer_aliases", []) or []))
                    rec = {
                        "row_id": rid,
                        "mode": "T1_64",
                        "hops": int(r["hops"]),
                        "cluster_id": str(r.get("cluster_id") or rid),
                        "prompt_len": plen_cur,
                        "pred": pred,
                        "em": float(em),
                        "f1": float(f1),
                    }
                    fout.write(json.dumps(rec) + "\n")
                    done_modes.add((rid, "T1_64"))
            fout.flush()

            # ------------------------------------------------------------------
            # 3. Smoking-Gun QueryMask Controls (EXACT untouched 16K prefix_cache!)
            # ------------------------------------------------------------------
            nb_alloc = (plen_cur + args.max_new_tokens + 64) // R_BLOCK + 8
            q_marker_rel_t = torch.tensor(
                [max(0, p["q_marker_tok"] - s_tail) for p in parsed_b], dtype=torch.long, device=device
            )

            for qm_mode in ("QUERYMASK_TOP6", "QUERYMASK_GOLD_PARA"):
                if qm_mode not in modes:
                    continue
                if all((rid, qm_mode) in done_modes for rid in rids_b):
                    continue
                t_qm = time.time()
                allow_t = torch.zeros((bsz_cur, nb_alloc), dtype=torch.bool, device=device)
                n_allow_list: list[int] = []
                gold_lists: list[list[int]] = []
                for b_i, p in enumerate(parsed_b):
                    if qm_mode == "QUERYMASK_GOLD_PARA":
                        blks = p["gold_para_blocks"]
                    else:
                        bset: set[int] = set()
                        for pi in p1_top6[b_i]:
                            bset.update(p["paras"][pi]["blocks"])
                        blks = sorted(bset)
                    vblks = [b for b in blks if 1 <= b < nb_alloc]
                    if vblks:
                        allow_t[b_i, vblks] = True
                    n_allow_list.append(len(vblks))
                    gold_lists.append(p["gold_para_blocks"])

                EXP_E_STATE["qm_allowed_mask"] = allow_t
                EXP_E_STATE["qm_q_rel_starts_t"] = q_marker_rel_t
                EXP_E_STATE["qm_gold_blk_lists"] = gold_lists if qm_mode == "QUERYMASK_GOLD_PARA" else None
                EXP_E_STATE["mode"] = qm_mode
                try:
                    with torch.no_grad(), sparse_t1_64_ctx(model):
                        gens_qm = run_tail_and_decode_batch_from_prefix(
                            model,
                            batch,
                            s_tail,
                            prefix_cache,
                            None,
                            eos_ids=eos_ids,
                            device=device,
                            max_new_tokens=args.max_new_tokens,
                        )
                finally:
                    EXP_E_STATE["mode"] = None
                    EXP_E_STATE["qm_allowed_mask"] = None
                    EXP_E_STATE["qm_q_rel_starts_t"] = None
                    EXP_E_STATE["qm_gold_blk_lists"] = None
                del allow_t
                mode_time[qm_mode] += time.time() - t_qm

                for b_i, (r, p, g_qm) in enumerate(zip(batch, parsed_b, gens_qm)):
                    rid = rids_b[b_i]
                    if (rid, qm_mode) in done_modes:
                        continue
                    pred = tok.decode(g_qm, skip_special_tokens=True).strip()
                    em, f1 = score_musique_prediction(pred, str(r["answer"]), list(r.get("answer_aliases", []) or []))
                    gset = set(p["gold_para_idxs"])
                    if qm_mode == "QUERYMASK_GOLD_PARA":
                        all_g = 1.0
                        hop_r = 1.0
                        sel_ps = list(p["gold_para_idxs"])
                    else:
                        t6set = set(p1_top6[b_i])
                        all_g = 1.0 if gset <= t6set else 0.0
                        hop_r = round(
                            sum(1 for hp in p["gold_hop_para_idxs"] if hp in t6set) / max(1, len(p["gold_hop_para_idxs"])),
                            6,
                        )
                        sel_ps = list(p1_top6[b_i])
                    rec = {
                        "row_id": rid,
                        "mode": qm_mode,
                        "hops": int(r["hops"]),
                        "cluster_id": str(r.get("cluster_id") or rid),
                        "prompt_len": plen_cur,
                        "n_allowed_blocks": n_allow_list[b_i],
                        "selected_para_idxs": sel_ps,
                        "gold_para_idxs": p["gold_para_idxs"],
                        "all_gold_paras_in_subset": all_g,
                        "hop_para_recall_in_subset": hop_r,
                        "pred": pred,
                        "em": float(em),
                        "f1": float(f1),
                    }
                    fout.write(json.dumps(rec) + "\n")
                    done_modes.add((rid, qm_mode))
                fout.flush()

            # Release 16K prefix cache immediately before short clean DENSE re-prefill modes!
            del prefix_cache, q_marker_rel_t
            torch.cuda.empty_cache()

            # ------------------------------------------------------------------
            # 4. Clean DENSE Re-Prefill Modes (`bsz=1`, unpadded, exact same template)
            # ------------------------------------------------------------------
            with torch.no_grad(), clean_dense_ctx(model):
                for b_i, (r, p) in enumerate(zip(batch, parsed_b)):
                    rid = rids_b[b_i]
                    gold_ans = str(r["answer"])
                    aliases = list(r.get("answer_aliases", []) or [])
                    gset = set(p["gold_para_idxs"])
                    cid = str(r.get("cluster_id") or rid)
                    hops_v = int(r["hops"])

                    r2_scoring_payload: dict[str, Any] | None = None

                    # 4a. REPREFILL_TOP8 (also captures Round-2 denoised attention for ITER2_TOP8_TO_TOP4 FOR FREE!)
                    need_r8_run = (
                        (need_reprefill_top8 and ("REPREFILL_TOP8" in modes and (rid, "REPREFILL_TOP8") not in done_modes))
                        or (need_iter2 and ((rid, "ITER2_TOP8_TO_TOP4") not in done_modes or rid not in done_scoring))
                    )
                    if need_r8_run:
                        t_r8 = time.time()
                        rec8 = build_reconstructed_prompt(p, p1_top8[b_i], tok, need_para_spans=need_iter2)
                        g8, r2_vecs = greedy_generate_clean_dense(
                            model,
                            rec8["prompt_ids"],
                            max_new_tokens=args.max_new_tokens,
                            eos_token_ids=eos_ids,
                            device=device,
                            prefill_chunk_size=4096,
                            capture_r2_meta=rec8 if need_iter2 else None,
                        )
                        mode_time["REPREFILL_TOP8"] += time.time() - t_r8

                        if "REPREFILL_TOP8" in modes and (rid, "REPREFILL_TOP8") not in done_modes:
                            pred8 = tok.decode(g8, skip_special_tokens=True).strip()
                            em8, f18 = score_musique_prediction(pred8, gold_ans, aliases)
                            s8 = set(rec8["ordered_pidxs"])
                            fout.write(
                                json.dumps(
                                    {
                                        "row_id": rid,
                                        "mode": "REPREFILL_TOP8",
                                        "hops": hops_v,
                                        "cluster_id": cid,
                                        "prompt_len": plen_cur,
                                        "reconstructed_prompt_len": rec8["prompt_len"],
                                        "n_paras_kept": len(rec8["ordered_pidxs"]),
                                        "selected_para_idxs": rec8["ordered_pidxs"],
                                        "gold_para_idxs": p["gold_para_idxs"],
                                        "all_gold_paras_in_subset": 1.0 if gset <= s8 else 0.0,
                                        "hop_para_recall_in_subset": round(
                                            sum(1 for hp in p["gold_hop_para_idxs"] if hp in s8) / max(1, len(p["gold_hop_para_idxs"])),
                                            6,
                                        ),
                                        "pred": pred8,
                                        "em": float(em8),
                                        "f1": float(f18),
                                    }
                                )
                                + "\n"
                            )
                            done_modes.add((rid, "REPREFILL_TOP8"))

                        # 4b. ITER2_TOP8_TO_TOP4 (Round-2 denoised re-ranking of the 8 paragraphs -> prune to Top-4!)
                        if need_iter2 and r2_vecs is not None:
                            sub_paras = rec8["sub_paras"]
                            r2_local_ranked = score_paragraphs_all_methods(
                                [sp["blocks"] for sp in sub_paras], r2_vecs, score_layers
                            )
                            r2_orig_ranked: dict[str, list[int]] = {
                                sname: [sub_paras[li]["orig_idx"] for li in order]
                                for sname, order in r2_local_ranked.items()
                            }
                            r2_top4 = sorted(r2_orig_ranked[args.scorer][:4])
                            p1_t4_set = set(p1_top4[b_i])
                            r2_t4_set = set(r2_top4)
                            jacc = len(p1_t4_set & r2_t4_set) / max(1, len(p1_t4_set | r2_t4_set))
                            r2_scoring_payload = {
                                "top8_pidxs_ordered": rec8["ordered_pidxs"],
                                "pass1_top4_set": p1_top4[b_i],
                                "round2_top4_set": r2_top4,
                                "top4_changed": bool(p1_t4_set != r2_t4_set),
                                "top4_jaccard": round(jacc, 6),
                                "scorers": {
                                    sname: {
                                        "ranked8_pidxs": r2_orig_ranked[sname],
                                        "recall_at_p": compute_recall_at_p(
                                            r2_orig_ranked[sname],
                                            p["gold_para_idxs"],
                                            p["gold_hop_para_idxs"],
                                            ROUND2_RECALL_PS,
                                        ),
                                    }
                                    for sname in SCORER_NAMES
                                },
                            }

                            if (rid, "ITER2_TOP8_TO_TOP4") not in done_modes:
                                t_i2 = time.time()
                                rec_i2 = build_reconstructed_prompt(p, r2_top4, tok, need_para_spans=False)
                                g_i2, _ = greedy_generate_clean_dense(
                                    model,
                                    rec_i2["prompt_ids"],
                                    max_new_tokens=args.max_new_tokens,
                                    eos_token_ids=eos_ids,
                                    device=device,
                                    prefill_chunk_size=4096,
                                )
                                mode_time["ITER2_TOP8_TO_TOP4"] += time.time() - t_i2
                                pred_i2 = tok.decode(g_i2, skip_special_tokens=True).strip()
                                em_i2, f1_i2 = score_musique_prediction(pred_i2, gold_ans, aliases)
                                fout.write(
                                    json.dumps(
                                        {
                                            "row_id": rid,
                                            "mode": "ITER2_TOP8_TO_TOP4",
                                            "hops": hops_v,
                                            "cluster_id": cid,
                                            "prompt_len": plen_cur,
                                            "reconstructed_prompt_len": rec_i2["prompt_len"],
                                            "n_paras_kept": len(rec_i2["ordered_pidxs"]),
                                            "selected_para_idxs": rec_i2["ordered_pidxs"],
                                            "gold_para_idxs": p["gold_para_idxs"],
                                            "all_gold_paras_in_subset": 1.0 if gset <= r2_t4_set else 0.0,
                                            "hop_para_recall_in_subset": round(
                                                sum(1 for hp in p["gold_hop_para_idxs"] if hp in r2_t4_set)
                                                / max(1, len(p["gold_hop_para_idxs"])),
                                                6,
                                            ),
                                            "pred": pred_i2,
                                            "em": float(em_i2),
                                            "f1": float(f1_i2),
                                        }
                                    )
                                    + "\n"
                                )
                                done_modes.add((rid, "ITER2_TOP8_TO_TOP4"))

                    # 4c. REPREFILL_TOP6 & REPREFILL_TOP4
                    for m_name, chosen in (("REPREFILL_TOP6", p1_top6[b_i]), ("REPREFILL_TOP4", p1_top4[b_i])):
                        if m_name not in modes or (rid, m_name) in done_modes:
                            continue
                        t_m = time.time()
                        rec_m = build_reconstructed_prompt(p, chosen, tok, need_para_spans=False)
                        g_m, _ = greedy_generate_clean_dense(
                            model,
                            rec_m["prompt_ids"],
                            max_new_tokens=args.max_new_tokens,
                            eos_token_ids=eos_ids,
                            device=device,
                            prefill_chunk_size=4096,
                        )
                        mode_time[m_name] += time.time() - t_m
                        pred_m = tok.decode(g_m, skip_special_tokens=True).strip()
                        em_m, f1_m = score_musique_prediction(pred_m, gold_ans, aliases)
                        sm = set(rec_m["ordered_pidxs"])
                        fout.write(
                            json.dumps(
                                {
                                    "row_id": rid,
                                    "mode": m_name,
                                    "hops": hops_v,
                                    "cluster_id": cid,
                                    "prompt_len": plen_cur,
                                    "reconstructed_prompt_len": rec_m["prompt_len"],
                                    "n_paras_kept": len(rec_m["ordered_pidxs"]),
                                    "selected_para_idxs": rec_m["ordered_pidxs"],
                                    "gold_para_idxs": p["gold_para_idxs"],
                                    "all_gold_paras_in_subset": 1.0 if gset <= sm else 0.0,
                                    "hop_para_recall_in_subset": round(
                                        sum(1 for hp in p["gold_hop_para_idxs"] if hp in sm)
                                        / max(1, len(p["gold_hop_para_idxs"])),
                                        6,
                                    ),
                                    "pred": pred_m,
                                    "em": float(em_m),
                                    "f1": float(f1_m),
                                }
                            )
                            + "\n"
                        )
                        done_modes.add((rid, m_name))

                    # Write per-item Pass-1 (+ Round-2) paragraph scoring & Recall@P record
                    if rid not in done_scoring:
                        sc_rec: dict[str, Any] = {
                            "row_id": rid,
                            "hops": hops_v,
                            "cluster_id": cid,
                            "n_paras": len(p["paras"]),
                            "gold_para_idxs": p["gold_para_idxs"],
                            "gold_hop_para_idxs": p["gold_hop_para_idxs"],
                            "active_scorer": args.scorer,
                            "pass1": {
                                "scorers": {
                                    sname: {
                                        "top16_pidxs": p1_ranked_all[b_i][sname][:16],
                                        "recall_at_p": compute_recall_at_p(
                                            p1_ranked_all[b_i][sname],
                                            p["gold_para_idxs"],
                                            p["gold_hop_para_idxs"],
                                            PASS1_RECALL_PS,
                                        ),
                                    }
                                    for sname in SCORER_NAMES
                                }
                            },
                        }
                        if r2_scoring_payload is not None:
                            sc_rec["round2_on_top8"] = r2_scoring_payload
                        fsc.write(json.dumps(sc_rec) + "\n")
                        done_scoring.add(rid)

                fout.flush()
                fsc.flush()

            items_done += bsz_cur
            cur_mem = torch.cuda.max_memory_allocated(device) / (1024**3)
            peak_mem_gb = max(peak_mem_gb, cur_mem)
            print(
                f"[Exp-E shard {args.shard_idx}] batch {bi+1}/{len(my_batches)} bsz={bsz_cur} "
                f"items={items_done}/{len(my_rows)} sec={time.time()-tb:.1f} "
                f"peak_mem={peak_mem_gb:.2f}GiB total={time.time()-t0:.0f}s",
                flush=True,
            )

    qm_stats_out: dict[str, Any] = {}
    for k, v in sorted(EXP_E_STATE["qm_stats"].items()):
        c = max(int(v["calls"]), 1)
        qm_stats_out[k] = {
            "calls": int(v["calls"]),
            "mean_sel_blocks": round(v["sel_blocks_sum"] / c, 3),
            "distractor_leak_blocks": int(v["leak_blocks_total"]),
            "gold_cov_cnt": int(v["gold_cov_cnt"]),
            "mean_gold_para_block_coverage": (
                round(v["gold_cov_sum"] / v["gold_cov_cnt"], 6) if v["gold_cov_cnt"] > 0 else None
            ),
        }

    summary = collect_repro_metadata(
        command=sys.argv,
        seed=args.seed,
        wall_time_sec=round(time.time() - t0, 2),
        metrics={
            "shard_idx": args.shard_idx,
            "num_shards": args.num_shards,
            "modes": modes,
            "scorer": args.scorer,
            "score_layers": score_layers,
            "bsz": args.bsz,
            "mode_time_sec": {k: round(v, 1) for k, v in mode_time.items()},
            "n_items": len(my_rows),
            "peak_mem_gib": round(peak_mem_gb, 2),
            "ckpt": args.ckpt,
            "data": args.data,
            "querymask_telemetry": qm_stats_out,
        },
        base_model_sha=resolve_local_base_model_sha(DEFAULT_MODEL_ID),
        cuda_visible_devices=vis,
    )
    (out_dir / f"shard{args.shard_idx}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Exp-E shard {args.shard_idx}] DONE in {time.time()-t0:.0f}s peak_mem={peak_mem_gb:.2f}GiB", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
