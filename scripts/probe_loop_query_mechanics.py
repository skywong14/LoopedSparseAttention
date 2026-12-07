#!/usr/bin/env python3
"""First-Principles Mechanistic & Causal Interpretability Probe for LoopAttention (Board #191).

Strictly non-invasive (zero edits to src/models/*.py or training/eval code).
Runs 6 mechanistic probes at every global layer L in {3,7,11,15,19,23,27,31}:
  1. Hop-by-hop progression (Hop 0 -> Hop 1 -> ... -> Hop k-1) & conditional transitions
  2. Causal o_1 vs u_0 counterfactuals + Hop-0-blinded Round-1 (+ distractor-blinded control)
  3. Cross-question Delta-q SVD effective rank & per-head specialization (cosX vs cosR)
  4. Zero-shot T=3 (q_1 -> q_2 -> q_3) trajectory & end-to-end EM/F1 ([32,32,32] & iso [24,20,20])
  5. Paragraph-level vs microblock omega-AUROC + end-to-end Decoupled Readout (q_2-route / q_1-read)
  6. 5 concrete token-level case studies with Top-5 decoded text chunks at L15, L19, L23
"""

from __future__ import annotations

import argparse
import bisect
import collections
import contextlib
import copy
import gc
import json
import math
import os
import sys
import time
import types
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.eval_p20_pilot import (
    DEFAULT_MODEL_ID,
    DEFAULT_PREFILL_CHUNK,
    DEFAULT_TAIL_WINDOW,
    _eval_loop_intervention_context,
    collect_repro_metadata,
    greedy_generate_blind_tail,
    load_model_and_geometry,
    resolve_local_base_model_sha,
    score_musique_prediction,
)
from src.models.loop_attention import LoopAttention, apply_partial_rope_single, build_partition_masks, unit_rms_norm
from src.models.prefix_fork import compute_fork_boundary
from src.models.qwen35_patch import get_loop_attention_layers

LAYERS = [3, 7, 11, 15, 19, 23, 27, 31]
CASE_STUDY_RIDS = [
    "EVAL_MUS_0646",  # k=4 M2-d win
    "EVAL_MUS_0384",  # k=4 M2-d win
    "EVAL_MUS_0649",  # k=3 rescued win
    "EVAL_MUS_0001",  # k=2 rescued win
    "EVAL_MUS_0233",  # k=4 M2-d loss
]
CASE_STUDY_LAYERS = [15, 19, 23]

DEFAULT_MODELS: dict[str, str] = {
    "M2-c": "runs/m2_natural_suite/M2-c_B64_seed42/ckpt_step_240",
    "M2-d": "runs/m2_natural_suite/M2-d_B64_seed42/ckpt_step_240",
    "M2-d_v2_s180": "runs/m2_natural_suite/M2-d_v2_B64_seed42/ckpt_step_180",
    "M2-d_v2_s120": "runs/m2_natural_suite/M2-d_v2_B64_seed42/ckpt_step_120",
}


# ==============================================================================
# Utilities & Metrics
# ==============================================================================


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def auroc_1d(y: np.ndarray, s: np.ndarray) -> float | None:
    np_c = int((y == 1).sum())
    nn_c = int((y == 0).sum())
    if np_c == 0 or nn_c == 0:
        return None
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=np.float64)
    s_sorted = s[order]
    n = len(s)
    i = 0
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + 1 + j)
        i = j
    u_stat = float(ranks[y == 1].sum()) - (np_c * (np_c + 1)) / 2.0
    return float(u_stat / float(np_c * nn_c))


def get_kv_from_cache(past_key_values: Any, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
    if hasattr(past_key_values, "layers") and len(past_key_values.layers) > layer_idx:
        lay = past_key_values.layers[layer_idx]
        if hasattr(lay, "keys") and hasattr(lay, "values"):
            return lay.keys, lay.values
    if hasattr(past_key_values, "key_cache") and hasattr(past_key_values, "value_cache"):
        return past_key_values.key_cache[layer_idx], past_key_values.value_cache[layer_idx]
    raise RuntimeError(f"Unsupported past_key_values type {type(past_key_values).__name__}")


def select_72_slice(
    data_path: Path,
    m2d_eval_dir: Path,
    per_hop: int = 24,
) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    rows = load_jsonl(data_path)
    p2 = {r["row_id"]: r for r in load_jsonl(m2d_eval_dir / "musique_16k_800_preds.jsonl")}
    p1 = {r["row_id"]: r for r in load_jsonl(m2d_eval_dir / "musique_loop_off_preds.jsonl")}

    k4_wins = [
        r["row_id"]
        for r in rows
        if int(r["hops"]) == 4 and float(p2[r["row_id"]]["f1_open"]) > float(p1[r["row_id"]]["f1_open"]) + 1e-6
    ]
    k4_losses = [
        r["row_id"]
        for r in rows
        if int(r["hops"]) == 4 and float(p1[r["row_id"]]["f1_open"]) > float(p2[r["row_id"]]["f1_open"]) + 1e-6
    ]
    must: dict[int, list[str]] = {
        2: ["EVAL_MUS_0001"],
        3: ["EVAL_MUS_0649", "EVAL_MUS_0312"],
        4: k4_wins + k4_losses,
    }
    by_id = {r["row_id"]: r for r in rows}
    chosen_rows: list[dict[str, Any]] = []
    for k in (2, 3, 4):
        ids_k = list(dict.fromkeys(must[k]))[:per_hop]
        for r in rows:
            if len(ids_k) >= per_hop:
                break
            if int(r["hops"]) == k and r["row_id"] not in ids_k:
                ids_k.append(r["row_id"])
        assert len(ids_k) == per_hop, f"k={k}: expected {per_hop}, got {len(ids_k)}"
        chosen_rows.extend(by_id[rid] for rid in ids_k)
    return chosen_rows, {"k4_wins": k4_wins, "k4_losses": k4_losses}


def parse_gold_paragraphs_batch(
    rows: Sequence[dict[str, Any]],
    tok: Any,
    r_block: int = 4,
) -> dict[str, dict[str, Any]]:
    """Map every gold hop in every row to BOTH narrow microblock spans and full paragraph spans."""
    piece_cache: dict[int, str] = {}
    parsed: dict[str, dict[str, Any]] = {}
    for row in rows:
        rid = str(row["row_id"])
        n_prompt = int(row["prompt_len"])
        ids = row["input_ids"][:n_prompt]
        pieces = []
        for tid in ids:
            pc = piece_cache.get(tid)
            if pc is None:
                pc = tok.decode([tid], skip_special_tokens=False)
                piece_cache[tid] = pc
            pieces.append(pc)

        full_text = "".join(pieces)
        tok_starts = []
        pos = 0
        for pc in pieces:
            tok_starts.append(pos)
            pos += len(pc)

        q_marker = full_text.rfind("\n\n\n\n")
        if q_marker < 0:
            q_marker = len(full_text)
        seps = []
        idx = 0
        while True:
            j = full_text.find("\n\n", idx, q_marker)
            if j < 0:
                break
            seps.append(j)
            idx = j + 2
        first_nl = full_text.find("\n", 10)
        c_start = first_nl + 1 if first_nl >= 0 else 0
        bounds = [c_start] + [s + 2 for s in seps] + [q_marker]
        para_spans_tok: list[tuple[int, int]] = []
        for a, b in zip(bounds[:-1], bounds[1:]):
            if b <= a:
                continue
            ts = max(0, bisect.bisect_right(tok_starts, a) - 1)
            te = min(n_prompt, max(ts + 1, bisect.bisect_left(tok_starts, b)))
            para_spans_tok.append((ts, te))

        hop_micro_blks: list[list[int]] = []
        hop_micro_toks: list[tuple[int, int]] = []
        hop_para_blks: list[list[int]] = []
        hop_para_toks: list[tuple[int, int]] = []
        hop_titles: list[str] = []
        for mblks in row["gold_hop_microblocks"]:
            mblks_clean = sorted({int(b) for b in mblks if 0 <= int(b) * r_block < n_prompt})
            mid_tok = mblks_clean[len(mblks_clean) // 2] * r_block + 2
            found = None
            for ts, te in para_spans_tok:
                if ts <= mid_tok < te:
                    found = (ts, te)
                    break
            if found is None:
                lo_t, hi_t = mblks_clean[0] * r_block, min(n_prompt, (mblks_clean[-1] + 1) * r_block)
                for ts, te in para_spans_tok:
                    if max(ts, lo_t) < min(te, hi_t):
                        found = (ts, te)
                        break
            assert found is not None, f"Paragraph boundary lookup failed for {rid}"
            ts = min(found[0], mblks_clean[0] * r_block)
            te = min(n_prompt, max(found[1], (mblks_clean[-1] + 1) * r_block))
            pblks = list(range(ts // r_block, (te + r_block - 1) // r_block))
            ptxt = tok.decode(ids[ts:te], skip_special_tokens=False).strip()
            title = ptxt.split("\n")[0][:70]
            hop_micro_blks.append(mblks_clean)
            hop_micro_toks.append((mblks_clean[0] * r_block, min(n_prompt, (mblks_clean[-1] + 1) * r_block)))
            hop_para_blks.append(pblks)
            hop_para_toks.append((ts, te))
            hop_titles.append(title)

        parsed[rid] = {
            "prompt_len": n_prompt,
            "hops": int(row["hops"]),
            "hop_answers": list(row.get("hop_answers", [])),
            "hop_titles": hop_titles,
            "hop_micro_blks": hop_micro_blks,
            "hop_micro_toks": hop_micro_toks,
            "hop_para_blks": hop_para_blks,
            "hop_para_toks": hop_para_toks,
        }
    return parsed


# ==============================================================================
# Non-Invasive Single-Token Exact Mechanics Analyzer & Decoupled Readout Wrapper
# ==============================================================================


@torch.no_grad()
def _exact_attn_probs_and_out(
    mod: LoopAttention,
    q: torch.Tensor,          # [1, H_q, 1, d_h]
    k: torch.Tensor,          # [1, H_kv, N_k, d_h]
    v: torch.Tensor,          # [1, H_kv, N_k, d_h]
    valid_mask: torch.Tensor, # [1, H_kv or 1, 1, N_k] bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return `(attn_out [1,1,H_q,d_h], lse [1,1,H_q] fp32, probs [H_q, N_k] fp32)`."""
    h_kv = mod.num_key_value_heads
    g = mod.num_key_value_groups
    seq_len_k = k.shape[2]
    q_g = q.view(1, h_kv, g, 1, mod.head_dim).float()
    logits = torch.matmul(q_g, k.float().unsqueeze(2).transpose(-2, -1)) * mod.scaling  # [1, H_kv, G, 1, N_k]
    vm = valid_mask.unsqueeze(2).expand(1, h_kv, g, 1, seq_len_k)
    any_valid = vm.any(dim=-1, keepdim=True)
    safe = torch.where(any_valid, logits.masked_fill(~vm, float("-inf")), torch.zeros_like(logits))
    lse = torch.logsumexp(safe, dim=-1)
    lse = torch.where(any_valid.squeeze(-1), lse, torch.full_like(lse, float("-inf")))
    probs = torch.softmax(safe, dim=-1) * any_valid.float()
    out = torch.matmul(probs, v.float().unsqueeze(2)).to(v.dtype)
    out = out.reshape(1, mod.num_attention_heads, 1, mod.head_dim).transpose(1, 2).contiguous()
    lse = lse.reshape(1, mod.num_attention_heads, 1).transpose(1, 2).contiguous()
    probs_2d = probs.reshape(mod.num_attention_heads, seq_len_k)
    return out, lse, probs_2d


@torch.no_grad()
def _compute_one_minus_omega(
    mod: LoopAttention,
    lse_acc: torch.Tensor,
    lse_t: torch.Tensor,
    has_st: torch.Tensor,
    r_idx: int = 1,
) -> torch.Tensor:
    """Return exact per-head `1 - omega` `[H_q]` fp32 matching `LoopAttention._lse_merge`."""
    mult = float(r_idx) if mod.progressive_lse else 1.0
    bias = (mult * mod.merge_bias.float()).view(1, 1, mod.num_attention_heads)
    has_acc = torch.isfinite(lse_acc.float())
    has_t = has_st & torch.isfinite(lse_t.float())
    both = has_acc & has_t
    sa = torch.where(both, lse_acc.float(), torch.zeros_like(lse_acc.float()))
    st = torch.where(both, lse_t.float(), torch.zeros_like(lse_t.float()))
    om_both = torch.sigmoid(sa - st - bias)
    om = torch.where(both, om_both, torch.where(has_t, torch.zeros_like(sa), torch.ones_like(sa)))
    return (1.0 - om).reshape(mod.num_attention_heads)


def _decode_block_snippet(
    tok: Any,
    prompt_ids: Sequence[int],
    blk: int,
    r_block: int = 4,
    ctx_toks: int = 12,
) -> str:
    n = len(prompt_ids)
    s = blk * r_block
    e = min(n, s + r_block)
    lo = max(0, s - ctx_toks)
    hi = min(n, e + ctx_toks)
    left = tok.decode(prompt_ids[lo:s], skip_special_tokens=False)
    mid = tok.decode(prompt_ids[s:e], skip_special_tokens=False)
    right = tok.decode(prompt_ids[e:hi], skip_special_tokens=False)
    return f"{left}[[{mid}]]{right}".replace("\n", "\\n")


def _label_block(blk: int, meta: dict[str, Any]) -> str:
    for h, mblks in enumerate(meta["hop_micro_blks"]):
        if blk in mblks:
            return f"Hop{h}[micro]"
    for h, pblks in enumerate(meta["hop_para_blks"]):
        if blk in pblks:
            return f"Hop{h}[para]"
    return "Distractor"


@contextlib.contextmanager
def decoupled_readout_context(model: torch.nn.Module) -> Iterator[None]:
    """Runtime-only wrapper: `q_2` selects `S_2`, then exact single softmax with `q_1` over `F ∪ S_1 ∪ S_2`."""
    layers = get_loop_attention_layers(model)
    originals: list[tuple[LoopAttention, Any]] = []

    def _make_decoupled_forward(orig_fwd: Any) -> Any:
        def _decoupled_forward(
            self: LoopAttention,
            hidden_states: torch.Tensor,
            position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
            attention_mask: torch.Tensor | None = None,
            past_key_values: Any | None = None,
            keep_mask: torch.Tensor | None = None,
            num_rounds: int | None = None,
            round_budgets: Sequence[int] | None = None,
            prefix_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
            prefix_k_blocks_I: torch.Tensor | None = None,
            return_prefix_state: bool = False,
            return_indexer_scores: bool = False,
            **kwargs: Any,
        ) -> tuple[torch.Tensor, dict[str, Any] | None]:
            rounds = self.num_rounds if num_rounds is None else num_rounds
            if self.mode != "disjoint_loop_sparse" or rounds < 2 or (keep_mask is not None and not keep_mask.any()):
                return orig_fwd(
                    hidden_states,
                    position_embeddings=position_embeddings,
                    attention_mask=attention_mask,
                    past_key_values=past_key_values,
                    keep_mask=keep_mask,
                    num_rounds=num_rounds,
                    round_budgets=round_budgets,
                    prefix_kv=prefix_kv,
                    prefix_k_blocks_I=prefix_k_blocks_I,
                    return_prefix_state=return_prefix_state,
                    return_indexer_scores=return_indexer_scores,
                    **kwargs,
                )

            u_0 = hidden_states
            bsz, seq_len_q, _ = u_0.shape
            if self.enable_output_gate:
                q_tilde_1, z_1 = self.q_proj(u_0).view(
                    bsz, seq_len_q, self.num_attention_heads, 2 * self.head_dim
                ).chunk(2, dim=-1)
            else:
                q_tilde_1 = self.q_proj(u_0).view(bsz, seq_len_q, self.num_attention_heads, self.head_dim)
                z_1 = None

            q_1 = self.q_norm(q_tilde_1).transpose(1, 2)
            key_states = self.k_norm(
                self.k_proj(u_0).view(bsz, seq_len_q, self.num_key_value_heads, self.head_dim)
            ).transpose(1, 2)
            value_states = self.v_proj(u_0).view(
                bsz, seq_len_q, self.num_key_value_heads, self.head_dim
            ).transpose(1, 2)

            cos, sin = (position_embeddings if position_embeddings is not None else (None, None))
            if cos is not None and sin is not None:
                q_1 = apply_partial_rope_single(q_1, cos, sin, unsqueeze_dim=1)
                key_states = apply_partial_rope_single(key_states, cos, sin, unsqueeze_dim=1)

            if past_key_values is not None:
                key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx)

            seq_len_k = key_states.shape[2]
            past_len = seq_len_k - seq_len_q
            ext_mask = self._prepare_external_mask(attention_mask, bsz, seq_len_q, seq_len_k, q_1.dtype)
            if keep_mask is not None:
                keep_mask = keep_mask.to(device=u_0.device, dtype=torch.bool)

            fixed_token_mask, cand_block_mask = build_partition_masks(
                seq_len_q=seq_len_q,
                r_block=self.r_block,
                n_sink=self.n_sink,
                w_local=self.w_local,
                seq_len_k=seq_len_k,
                device=u_0.device,
                past_len=past_len,
            )
            num_blocks = cand_block_mask.shape[1]
            cand_expand = cand_block_mask[None, None, :, :].expand(
                bsz, self.num_key_value_heads, seq_len_q, num_blocks
            )
            scores_1 = self._compute_exact_qk_block_scores(q_1, key_states, past_len=past_len)

            def _one_shot(cols: torch.Tensor | None) -> torch.Tensor:
                if cols is None:
                    sel = self._select_topk_blocks(scores_1, cand_expand, self.B_total)
                    tm = fixed_token_mask[None, None, :, :] | self._blocks_to_token_mask(sel, seq_len_k)
                    out_os, _ = self._masked_attention_with_lse(q_1, key_states, value_states, tm, ext_mask)
                    return out_os
                sel = self._select_topk_blocks(scores_1[:, :, cols, :], cand_expand[:, :, cols, :], self.B_total)
                tm = fixed_token_mask[cols, :][None, None, :, :] | self._blocks_to_token_mask(sel, seq_len_k)
                out_os, _ = self._masked_attention_with_lse(
                    q_1[:, :, cols, :], key_states, value_states, tm, self._slice_q_dim2(ext_mask, cols)
                )
                return out_os

            def _decoupled_loop(cols: torch.Tensor | None) -> torch.Tensor:
                if cols is None:
                    u0_s, qt1_s, q1_s = u_0, q_tilde_1, q_1
                    cos_s, sin_s = cos, sin
                    fm_s, cand_s, sc1_s = fixed_token_mask, cand_expand, scores_1
                    em_s, qp_s = ext_mask, None
                else:
                    u0_s = u_0[:, cols, :]
                    qt1_s = q_tilde_1[:, cols, :, :]
                    q1_s = q_1[:, :, cols, :]
                    cos_s = cos[:, cols, :] if cos is not None else None
                    sin_s = sin[:, cols, :] if sin is not None else None
                    fm_s = fixed_token_mask[cols, :]
                    cand_s = cand_expand[:, :, cols, :]
                    sc1_s = scores_1[:, :, cols, :]
                    em_s = self._slice_q_dim2(ext_mask, cols)
                    qp_s = past_len + cols

                b1 = self.get_round_budget(0, num_rounds=rounds, round_budgets=round_budgets)
                s1_m = self._select_topk_blocks(sc1_s, cand_s, b1)
                rem_tok_1 = self._blocks_to_token_mask(s1_m, seq_len_k)
                use_remote_only = (self.bridge_input == "remote_only") and (rounds >= 2)
                if use_remote_only:
                    o_rem_1, lse_rem_1 = self._masked_attention_with_lse(
                        q1_s, key_states, value_states, rem_tok_1, em_s
                    )
                    has_s1_kv = s1_m.any(dim=-1)
                    has_s1 = (
                        has_s1_kv.unsqueeze(2)
                        .expand(bsz, self.num_key_value_heads, self.num_key_value_groups, u0_s.shape[1])
                        .reshape(bsz, self.num_attention_heads, u0_s.shape[1])
                        .transpose(1, 2)
                        .contiguous()
                    )
                    has_s1_valid = has_s1 & torch.isfinite(lse_rem_1)
                    o_bridge = torch.where(has_s1_valid.unsqueeze(-1), o_rem_1, torch.zeros_like(o_rem_1))
                    o_loop: torch.Tensor | None = None
                    lse_loop: torch.Tensor | None = None
                else:
                    tm1 = fm_s[None, None, :, :] | rem_tok_1
                    o_loop, lse_loop = self._masked_attention_with_lse(q1_s, key_states, value_states, tm1, em_s)
                    o_bridge = o_loop

                rms_q1 = torch.sqrt(qt1_s.float().pow(2).mean(dim=-1, keepdim=True) + self.rms_norm_eps).to(qt1_s.dtype)
                union_blocks = s1_m
                for r_idx in range(1, rounds):
                    c = self._compute_bridge_latent(o_bridge, u0_s)
                    q_t = self._update_query(qt1_s, rms_q1, c, r_idx, cos_s, sin_s)
                    sc_t = self._compute_exact_qk_block_scores(
                        q_t, key_states, past_len=past_len if qp_s is None else None, q_positions=qp_s
                    )
                    bt = self.get_round_budget(r_idx, num_rounds=rounds, round_budgets=round_budgets)
                    st_m = self._select_topk_blocks(sc_t, cand_s & (~union_blocks), bt)
                    union_blocks = union_blocks | st_m
                    if r_idx + 1 < rounds:
                        # Update bridge input for any subsequent routing round
                        tm_t = self._blocks_to_token_mask(st_m, seq_len_k)
                        has_st_kv = st_m.any(dim=-1)
                        has_st = (
                            has_st_kv.unsqueeze(2)
                            .expand(bsz, self.num_key_value_heads, self.num_key_value_groups, u0_s.shape[1])
                            .reshape(bsz, self.num_attention_heads, u0_s.shape[1])
                            .transpose(1, 2)
                            .contiguous()
                        )
                        a_t, lse_t = self._masked_attention_with_lse(q_t, key_states, value_states, tm_t, em_s)
                        has_st_valid = has_st & torch.isfinite(lse_t)
                        if use_remote_only:
                            o_bridge = torch.where(has_st_valid.unsqueeze(-1), a_t, torch.zeros_like(a_t))
                        else:
                            assert o_loop is not None and lse_loop is not None
                            o_loop, lse_loop = self._lse_merge(
                                o_loop, lse_loop, a_t, lse_t, has_st_valid, r_idx=r_idx
                            )
                            o_bridge = o_loop

                # DECOUPLED READOUT: single exact softmax with q_1 over F(i) U Expand(S_1 U S_2)
                tm_union = fm_s[None, None, :, :] | self._blocks_to_token_mask(union_blocks, seq_len_k)
                o_dec, _ = self._masked_attention_with_lse(q1_s, key_states, value_states, tm_union, em_s)
                return o_dec

            if keep_mask is None or keep_mask.all():
                o_acc = _decoupled_loop(None)
            else:
                keep_cols = torch.nonzero(keep_mask.any(dim=0), as_tuple=False).squeeze(-1)
                false_cols = torch.nonzero((~keep_mask).any(dim=0), as_tuple=False).squeeze(-1)
                o_false = _one_shot(false_cols)
                o_keep = _decoupled_loop(keep_cols)
                base = torch.zeros(
                    (bsz, seq_len_q, self.num_attention_heads, self.head_dim),
                    device=u_0.device,
                    dtype=o_keep.dtype,
                )
                o_acc = base.index_copy(1, false_cols, o_false).index_copy(1, keep_cols, o_keep)

            o_flat = o_acc.reshape(bsz, seq_len_q, self.num_attention_heads * self.head_dim)
            if self.enable_output_gate:
                assert z_1 is not None
                gated = o_flat * torch.sigmoid(z_1.reshape(bsz, seq_len_q, self.num_attention_heads * self.head_dim))
            else:
                gated = o_flat
            return self.o_proj(gated), None

        return _decoupled_forward

    try:
        for lay in layers:
            orig = lay.forward
            originals.append((lay, orig))
            lay.forward = types.MethodType(_make_decoupled_forward(orig), lay)  # type: ignore[method-assign]
        yield
    finally:
        for lay, orig in originals:
            lay.forward = orig  # type: ignore[method-assign]


# ==============================================================================
# Core Single-Pass Probe Collector (Probes 1, 2, 3, 4A, 5A, 6)
# ==============================================================================


class DeepMechanisticProbe:
    """Hooks onto native LoopAttention forward during the final prefill chunk to record all 6 probes at q* and R."""

    def __init__(self, tok: Any, parsed_meta: dict[str, dict[str, Any]]) -> None:
        self.tok = tok
        self.parsed_meta = parsed_meta
        self.active = False
        self.cur_batch_rows: list[dict[str, Any]] | None = None
        self.cur_batch_metas: list[dict[str, Any]] | None = None
        self.cur_batch_prompt_ids: list[list[int]] | None = None

        # Per-layer accumulators
        self.records: list[dict[str, Any]] = []  # one dict per (row, layer)
        # Raw tensors for Probe 3 SVD: layer -> list of [H_q, d_h] fp32 numpy arrays
        self.dq_post_rope: dict[int, list[np.ndarray]] = collections.defaultdict(list)
        self.dq_pre_rope: dict[int, list[np.ndarray]] = collections.defaultdict(list)
        self.cos_head_x: dict[int, list[np.ndarray]] = collections.defaultdict(list)
        self.cos_head_r: dict[int, list[np.ndarray]] = collections.defaultdict(list)
        # Case studies: (rid, layer) -> dict
        self.case_studies: dict[str, dict[str, Any]] = collections.defaultdict(dict)

    @torch.no_grad()
    def analyze_layer_final_chunk(
        self,
        mod: LoopAttention,
        u_0: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None,
        past_key_values: Any,
        keep_mask: torch.Tensor | None,
    ) -> None:
        assert self.cur_batch_rows is not None and self.cur_batch_metas is not None and self.cur_batch_prompt_ids is not None
        bsz = int(u_0.shape[0])
        lidx = int(mod.layer_idx)
        key_states_all, value_states_all = get_kv_from_cache(past_key_values, lidx)
        for b_i in range(bsz):
            pos_i = None
            if position_embeddings is not None:
                c_all, s_all = position_embeddings
                ci = c_all[b_i : b_i + 1] if c_all.shape[0] > 1 else c_all
                si = s_all[b_i : b_i + 1] if s_all.shape[0] > 1 else s_all
                pos_i = (ci, si)
            km_i = keep_mask[b_i : b_i + 1] if keep_mask is not None else None
            self._analyze_single_item(
                mod=mod,
                row=self.cur_batch_rows[b_i],
                meta=self.cur_batch_metas[b_i],
                prompt_ids=self.cur_batch_prompt_ids[b_i],
                u_0=u_0[b_i : b_i + 1],
                position_embeddings=pos_i,
                key_states=key_states_all[b_i : b_i + 1],
                value_states=value_states_all[b_i : b_i + 1],
                keep_mask=km_i,
            )

    @torch.no_grad()
    def _analyze_single_item(
        self,
        mod: LoopAttention,
        row: dict[str, Any],
        meta: dict[str, Any],
        prompt_ids: list[int],
        u_0: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        keep_mask: torch.Tensor | None,
    ) -> None:
        rid = str(row["row_id"])
        k_hops = int(meta["hops"])
        lidx = int(mod.layer_idx)
        seq_len_k = int(key_states.shape[2])
        seq_len_q = int(u_0.shape[1])
        past_len = seq_len_k - seq_len_q
        qstar_col = seq_len_q - 1
        qstar_pos = past_len + qstar_col
        device = u_0.device
        r_block = mod.r_block

        # 1. Extract q* exact tensors (1 single query token -> <1ms!)
        u0_q = u_0[:, qstar_col : qstar_col + 1, :]
        if mod.enable_output_gate:
            qt1_q, _ = mod.q_proj(u0_q).view(1, 1, mod.num_attention_heads, 2 * mod.head_dim).chunk(2, dim=-1)
        else:
            qt1_q = mod.q_proj(u0_q).view(1, 1, mod.num_attention_heads, mod.head_dim)
        q1_pre = mod.q_norm(qt1_q).transpose(1, 2)  # [1, H_q, 1, d_h]
        cos_q = position_embeddings[0][:, qstar_col : qstar_col + 1, :] if position_embeddings is not None else None
        sin_q = position_embeddings[1][:, qstar_col : qstar_col + 1, :] if position_embeddings is not None else None
        q1 = apply_partial_rope_single(q1_pre, cos_q, sin_q, unsqueeze_dim=1) if (cos_q is not None and sin_q is not None) else q1_pre
        rms_q1 = torch.sqrt(qt1_q.float().pow(2).mean(dim=-1, keepdim=True) + mod.rms_norm_eps).to(qt1_q.dtype)

        # Partition masks at q*
        fm_q, cand_q = build_partition_masks(
            seq_len_q=1,
            r_block=r_block,
            n_sink=mod.n_sink,
            w_local=mod.w_local,
            seq_len_k=seq_len_k,
            device=device,
            past_len=qstar_pos,
        )
        num_blocks = int(cand_q.shape[1])
        cand_exp = cand_q[None, None, :, :].expand(1, mod.num_key_value_heads, 1, num_blocks)
        qpos_t = torch.tensor([qstar_pos], device=device, dtype=torch.long)

        # Build gold hop masks (both micro and para, block-level & token-level)
        hop_micro_blk_sets = [set(b for b in blks if 0 <= b < num_blocks) for blks in meta["hop_micro_blks"]]
        hop_para_blk_sets = [set(b for b in blks if 0 <= b < num_blocks) for blks in meta["hop_para_blks"]]
        hop_micro_tok_masks = []
        hop_para_tok_masks = []
        for (ts, te) in meta["hop_micro_toks"]:
            m = torch.zeros(seq_len_k, device=device, dtype=torch.bool)
            m[max(0, ts) : min(seq_len_k, te)] = True
            hop_micro_tok_masks.append(m)
        for (ts, te) in meta["hop_para_toks"]:
            m = torch.zeros(seq_len_k, device=device, dtype=torch.bool)
            m[max(0, ts) : min(seq_len_k, te)] = True
            hop_para_tok_masks.append(m)

        # 2. Native Round 1 (B_1 = 32 tokens = 8 blocks/KV-head)
        b1 = mod.get_round_budget(0, num_rounds=2)
        b2 = mod.get_round_budget(1, num_rounds=2)
        sc1 = mod._compute_exact_qk_block_scores(q1, key_states, q_positions=qpos_t)
        s1_mask = mod._select_topk_blocks(sc1, cand_exp, b1)  # [1, H_kv, 1, num_blocks]
        rem_tok_1 = mod._blocks_to_token_mask(s1_mask, seq_len_k)
        tm1 = fm_q[None, None, :, :] | rem_tok_1
        o1, lse1, p1 = _exact_attn_probs_and_out(mod, q1, key_states, value_states, tm1)
        use_remote_only = mod.bridge_input == "remote_only"
        if use_remote_only:
            o_rem_1, lse_rem_1, _ = _exact_attn_probs_and_out(mod, q1, key_states, value_states, rem_tok_1)
            has_s1_kv = s1_mask.any(dim=-1)
            has_s1_valid = (
                has_s1_kv.unsqueeze(2)
                .expand(1, mod.num_key_value_heads, mod.num_key_value_groups, 1)
                .reshape(1, mod.num_attention_heads, 1)
                .transpose(1, 2)
                .contiguous()
            ) & torch.isfinite(lse_rem_1)
            o_bridge_1 = torch.where(has_s1_valid.unsqueeze(-1), o_rem_1, torch.zeros_like(o_rem_1))
        else:
            o_bridge_1 = o1

        # Native Round 2 (True q_2(o_bridge_1, u_0))
        o1_nrm = unit_rms_norm(o_bridge_1, eps=mod.rms_norm_eps).reshape(1, 1, mod.num_attention_heads * mod.head_dim)
        u0_nrm = unit_rms_norm(u0_q, eps=mod.rms_norm_eps)
        c_both = mod.bridge_A(torch.cat((o1_nrm, u0_nrm), dim=-1))
        c_o_only = mod.bridge_A(torch.cat((o1_nrm, torch.zeros_like(u0_nrm)), dim=-1))
        c_u_only = mod.bridge_A(torch.cat((torch.zeros_like(o1_nrm), u0_nrm), dim=-1))

        dq_both = mod._compute_delta_q(c_both, round_idx=1)      # [1, 1, H_q, d_h]
        dq_o_only = mod._compute_delta_q(c_o_only, round_idx=1)
        dq_u_only = mod._compute_delta_q(c_u_only, round_idx=1)

        def _make_q_from_c(c_lat: torch.Tensor, round_idx: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
            dq = mod._compute_delta_q(c_lat, round_idx=round_idx)
            lam = mod.lambda_q.to(qt1_q.dtype).view(1, 1, mod.num_attention_heads, 1)
            qt_t = lam * qt1_q + rms_q1 * dq
            q_pre = mod.q_norm(qt_t).transpose(1, 2)
            q_rot = apply_partial_rope_single(q_pre, cos_q, sin_q, unsqueeze_dim=1) if (cos_q is not None and sin_q is not None) else q_pre
            return q_rot, q_pre

        q2, q2_pre = _make_q_from_c(c_both)
        q2_zero_o1, _ = _make_q_from_c(c_u_only)
        q2_zero_u0, _ = _make_q_from_c(c_o_only)

        avail2 = cand_exp & (~s1_mask)

        def _run_round_on_avail(q_t: torch.Tensor, avail_m: torch.Tensor, budget: int, o_prev: torch.Tensor, lse_prev: torch.Tensor, r_idx: int = 1):
            sc_t = mod._compute_exact_qk_block_scores(q_t, key_states, q_positions=qpos_t)
            st_m = mod._select_topk_blocks(sc_t, avail_m, budget)
            tm_t = mod._blocks_to_token_mask(st_m, seq_len_k)
            a_t, lse_t, p_t = _exact_attn_probs_and_out(mod, q_t, key_states, value_states, tm_t)
            has_st_kv = st_m.any(dim=-1)
            has_st = (
                has_st_kv.unsqueeze(2)
                .expand(1, mod.num_key_value_heads, mod.num_key_value_groups, 1)
                .reshape(1, mod.num_attention_heads, 1)
                .transpose(1, 2)
                .contiguous()
            ) & torch.isfinite(lse_t)
            om1_t = _compute_one_minus_omega(mod, lse_prev, lse_t, has_st, r_idx=r_idx)  # [H_q]
            o_next, lse_next = mod._lse_merge(o_prev, lse_prev, a_t, lse_t, has_st, r_idx=r_idx)
            return st_m, a_t, lse_t, p_t, om1_t, o_next, lse_next

        s2_mask, a2, lse2, p2, om1_2, o_acc2, lse_acc2 = _run_round_on_avail(q2, avail2, b2, o1, lse1, r_idx=1)
        s2_zo, _, _, p2_zo, om1_zo, _, _ = _run_round_on_avail(q2_zero_o1, avail2, b2, o1, lse1, r_idx=1)
        s2_zu, _, _, p2_zu, om1_zu, _, _ = _run_round_on_avail(q2_zero_u0, avail2, b2, o1, lse1, r_idx=1)

        # Helper to extract per-hop hits & masses
        def _blk_set(sm: torch.Tensor) -> set[int]:
            return set(torch.nonzero(sm[0].any(dim=0)[0], as_tuple=False).squeeze(-1).tolist())

        s1_blks = _blk_set(s1_mask)
        s2_blks = _blk_set(s2_mask)
        s2_zo_blks = _blk_set(s2_zo)
        s2_zu_blks = _blk_set(s2_zu)

        def _hop_hits(bset: set[int], hop_sets: list[set[int]]) -> list[int]:
            return [1 if (bset & hs) else 0 for hs in hop_sets]

        def _hop_masses(probs_2d: torch.Tensor, tok_masks: list[torch.Tensor]) -> list[float]:
            # head-averaged total probability on each hop's tokens
            p_mean = probs_2d.mean(dim=0)  # [N_k]
            return [float(p_mean[m].sum().item()) for m in tok_masks]

        s1_hits_micro = _hop_hits(s1_blks, hop_micro_blk_sets)
        s2_hits_micro = _hop_hits(s2_blks, hop_micro_blk_sets)
        s1_hits_para = _hop_hits(s1_blks, hop_para_blk_sets)
        s2_hits_para = _hop_hits(s2_blks, hop_para_blk_sets)

        m1_micro = _hop_masses(p1, hop_micro_tok_masks)
        m2_micro = _hop_masses(p2, hop_micro_tok_masks)
        m1_para = _hop_masses(p1, hop_para_tok_masks)
        m2_para = _hop_masses(p2, hop_para_tok_masks)

        # Merged attention mass (exact weighted combination of p1 and p2 per head)
        w2 = om1_2.view(mod.num_attention_heads, 1)
        p_merged = (1.0 - w2) * p1 + w2 * p2
        mm_micro = _hop_masses(p_merged, hop_micro_tok_masks)
        mm_para = _hop_masses(p_merged, hop_para_tok_masks)

        # Counterfactuals (Zero-o1 & Zero-u0)
        s2_zo_hits_micro = _hop_hits(s2_zo_blks, hop_micro_blk_sets)
        s2_zo_hits_para = _hop_hits(s2_zo_blks, hop_para_blk_sets)
        m2_zo_micro = _hop_masses(p2_zo, hop_micro_tok_masks)
        m2_zo_para = _hop_masses(p2_zo, hop_para_tok_masks)

        s2_zu_hits_micro = _hop_hits(s2_zu_blks, hop_micro_blk_sets)
        s2_zu_hits_para = _hop_hits(s2_zu_blks, hop_para_blk_sets)
        m2_zu_micro = _hop_masses(p2_zu, hop_micro_tok_masks)
        m2_zu_para = _hop_masses(p2_zu, hop_para_tok_masks)

        def _jaccard(a: set[int], b: set[int]) -> float:
            u = a | b
            return float(len(a & b) / len(u)) if u else 1.0

        # Bridge delta_q decomposition stats
        dq_b_f = dq_both.float().reshape(-1)
        dq_o_f = dq_o_only.float().reshape(-1)
        dq_u_f = dq_u_only.float().reshape(-1)
        n_o = float(dq_o_f.norm().item())
        n_u = float(dq_u_f.norm().item())
        cos_b_u = float(F.cosine_similarity(dq_b_f.unsqueeze(0), dq_u_f.unsqueeze(0)).item()) if n_u > 1e-8 else 0.0
        cos_b_o = float(F.cosine_similarity(dq_b_f.unsqueeze(0), dq_o_f.unsqueeze(0)).item()) if n_o > 1e-8 else 0.0
        cos_o_u = float(F.cosine_similarity(dq_o_f.unsqueeze(0), dq_u_f.unsqueeze(0)).item()) if (n_o > 1e-8 and n_u > 1e-8) else 0.0

        # 3. Probe 2(d): Hop-0-Blinded Round 1 (+ equal-size Distractor-Blinded Control!)
        hop0_blind_rec: dict[str, Any] | None = None
        if s1_hits_para[0] == 1:
            # Mask ALL tokens of Hop 0's full paragraph from Round-1 attention mask
            hop0_tok_m = hop_para_tok_masks[0]
            tm1_blind = tm1 & (~hop0_tok_m.view(1, 1, 1, seq_len_k))
            o1_b, lse1_b, _ = _exact_attn_probs_and_out(mod, q1, key_states, value_states, tm1_blind)
            if use_remote_only:
                rem_tok_1_blind = rem_tok_1 & (~hop0_tok_m.view(1, 1, 1, seq_len_k))
                o_rem_b, lse_rem_b, _ = _exact_attn_probs_and_out(mod, q1, key_states, value_states, rem_tok_1_blind)
                o1_b_bridge = torch.where(torch.isfinite(lse_rem_b).unsqueeze(-1), o_rem_b, torch.zeros_like(o_rem_b))
            else:
                o1_b_bridge = o1_b
            o1_b_nrm = unit_rms_norm(o1_b_bridge, eps=mod.rms_norm_eps).reshape(1, 1, mod.num_attention_heads * mod.head_dim)
            c_blind = mod.bridge_A(torch.cat((o1_b_nrm, u0_nrm), dim=-1))
            q2_blind, _ = _make_q_from_c(c_blind)
            s2_b_m, _, _, p2_b, om1_b, _, _ = _run_round_on_avail(q2_blind, avail2, b2, o1_b, lse1_b, r_idx=1)
            s2_b_blks = _blk_set(s2_b_m)
            s2_b_hits_micro = _hop_hits(s2_b_blks, hop_micro_blk_sets)
            s2_b_hits_para = _hop_hits(s2_b_blks, hop_para_blk_sets)
            m2_b_micro = _hop_masses(p2_b, hop_micro_tok_masks)
            m2_b_para = _hop_masses(p2_b, hop_para_tok_masks)

            # Equal-size Distractor-Blinded Control: mask same # of non-gold S_1 blocks from tm1
            n_hop0_s1_blks = len(s1_blks & hop_para_blk_sets[0])
            all_gold_para_blks = set().union(*hop_para_blk_sets)
            dist_s1_blks = sorted(s1_blks - all_gold_para_blks)[:max(1, n_hop0_s1_blks)]
            dist_tok_m = torch.zeros(seq_len_k, device=device, dtype=torch.bool)
            for db in dist_s1_blks:
                dist_tok_m[db * r_block : min(seq_len_k, (db + 1) * r_block)] = True
            tm1_ctrl = tm1 & (~dist_tok_m.view(1, 1, 1, seq_len_k))
            o1_ctrl, lse1_ctrl, _ = _exact_attn_probs_and_out(mod, q1, key_states, value_states, tm1_ctrl)
            if use_remote_only:
                rem_tok_1_ctrl = rem_tok_1 & (~dist_tok_m.view(1, 1, 1, seq_len_k))
                o_rem_ctrl, lse_rem_ctrl, _ = _exact_attn_probs_and_out(mod, q1, key_states, value_states, rem_tok_1_ctrl)
                o1_ctrl_bridge = torch.where(
                    torch.isfinite(lse_rem_ctrl).unsqueeze(-1), o_rem_ctrl, torch.zeros_like(o_rem_ctrl)
                )
            else:
                o1_ctrl_bridge = o1_ctrl
            o1_ctrl_nrm = unit_rms_norm(o1_ctrl_bridge, eps=mod.rms_norm_eps).reshape(1, 1, mod.num_attention_heads * mod.head_dim)
            c_ctrl = mod.bridge_A(torch.cat((o1_ctrl_nrm, u0_nrm), dim=-1))
            q2_ctrl, _ = _make_q_from_c(c_ctrl)
            s2_c_m, _, _, p2_c, _, _, _ = _run_round_on_avail(q2_ctrl, avail2, b2, o1_ctrl, lse1_ctrl, r_idx=1)
            s2_c_blks = _blk_set(s2_c_m)
            s2_c_hits_micro = _hop_hits(s2_c_blks, hop_micro_blk_sets)
            s2_c_hits_para = _hop_hits(s2_c_blks, hop_para_blk_sets)
            m2_c_micro = _hop_masses(p2_c, hop_micro_tok_masks)
            m2_c_para = _hop_masses(p2_c, hop_para_tok_masks)

            o1_rel_diff = float(
                (o1_b_bridge.float() - o_bridge_1.float()).norm().item()
                / max(1e-8, float(o_bridge_1.float().norm().item()))
            )
            dq_b_blind = mod._compute_delta_q(c_blind, round_idx=1).float().reshape(-1)
            dq_b_ctrl = mod._compute_delta_q(c_ctrl, round_idx=1).float().reshape(-1)
            dq_norm_true = max(1e-8, float(dq_b_f.norm().item()))
            dq_rel_diff_blind = float((dq_b_blind - dq_b_f).norm().item() / dq_norm_true)
            dq_rel_diff_ctrl = float((dq_b_ctrl - dq_b_f).norm().item() / dq_norm_true)
            cos_q2_b = float(F.cosine_similarity(q2.float().reshape(mod.num_attention_heads, -1), q2_blind.float().reshape(mod.num_attention_heads, -1), dim=-1).mean().item())
            cos_q2_ctrl = float(F.cosine_similarity(q2.float().reshape(mod.num_attention_heads, -1), q2_ctrl.float().reshape(mod.num_attention_heads, -1), dim=-1).mean().item())
            hop0_blind_rec = {
                "s1_hit_hop0_micro": int(s1_hits_micro[0]),
                "o1_rel_diff": o1_rel_diff,
                "dq_rel_diff_blind": dq_rel_diff_blind,
                "dq_rel_diff_ctrl": dq_rel_diff_ctrl,
                "cos_q2_blind": cos_q2_b,
                "cos_q2_ctrl": cos_q2_ctrl,
                "jaccard_blind": _jaccard(s2_b_blks, s2_blks),
                "jaccard_ctrl": _jaccard(s2_c_blks, s2_blks),
                "true_deep_hit_micro": int(any(s2_hits_micro[1:])),
                "blind_deep_hit_micro": int(any(s2_b_hits_micro[1:])),
                "ctrl_deep_hit_micro": int(any(s2_c_hits_micro[1:])),
                "true_deep_hit_para": int(any(s2_hits_para[1:])),
                "blind_deep_hit_para": int(any(s2_b_hits_para[1:])),
                "ctrl_deep_hit_para": int(any(s2_c_hits_para[1:])),
                "true_deep_mass_micro": float(sum(m2_micro[1:])),
                "blind_deep_mass_micro": float(sum(m2_b_micro[1:])),
                "ctrl_deep_mass_micro": float(sum(m2_c_micro[1:])),
                "true_deep_mass_para": float(sum(m2_para[1:])),
                "blind_deep_mass_para": float(sum(m2_b_para[1:])),
                "ctrl_deep_mass_para": float(sum(m2_c_para[1:])),
                "true_final_hit_para": int(s2_hits_para[-1]),
                "blind_final_hit_para": int(s2_b_hits_para[-1]),
                "ctrl_final_hit_para": int(s2_c_hits_para[-1]),
            }

        # 4. Probe 3: Collect q_1, q_2 vectors at q* and cosR on 32 sampled non-answer tail positions
        q1_h = q1[0, :, 0, :].float()          # [H_q, d_h]
        q2_h = q2[0, :, 0, :].float()
        q1_pre_h = q1_pre[0, :, 0, :].float()
        q2_pre_h = q2_pre[0, :, 0, :].float()
        cos_x_heads = F.cosine_similarity(q1_h, q2_h, dim=-1).cpu().numpy()  # [H_q]
        self.dq_post_rope[lidx].append((q2_h - q1_h).cpu().numpy())
        self.dq_pre_rope[lidx].append((q2_pre_h - q1_pre_h).cpu().numpy())
        self.cos_head_x[lidx].append(cos_x_heads)

        # Sample up to 8 non-answer tail positions R inside keep_mask (vectorized, <1ms)
        if keep_mask is not None:
            km_cols = torch.nonzero(keep_mask[0], as_tuple=False).squeeze(-1)
            r_pool = km_cols[km_cols < max(0, qstar_col - 16)]
        else:
            r_pool = torch.arange(0, max(0, qstar_col - 16), device=device)
        if r_pool.numel() >= 4:
            step_r = max(1, int(r_pool.numel()) // 8)
            r_cols = r_pool[::step_r][:8]
            n_r = int(r_cols.numel())
            u0_r = u_0[:, r_cols, :]
            if mod.enable_output_gate:
                qt1_r, _ = mod.q_proj(u0_r).view(1, n_r, mod.num_attention_heads, 2 * mod.head_dim).chunk(2, dim=-1)
            else:
                qt1_r = mod.q_proj(u0_r).view(1, n_r, mod.num_attention_heads, mod.head_dim)
            q1_r = mod.q_norm(qt1_r).transpose(1, 2)
            cos_r_emb = position_embeddings[0][:, r_cols, :] if position_embeddings is not None else None
            sin_r_emb = position_embeddings[1][:, r_cols, :] if position_embeddings is not None else None
            if cos_r_emb is not None and sin_r_emb is not None:
                q1_r = apply_partial_rope_single(q1_r, cos_r_emb, sin_r_emb, unsqueeze_dim=1)
            rms_r = torch.sqrt(qt1_r.float().pow(2).mean(dim=-1, keepdim=True) + mod.rms_norm_eps).to(qt1_r.dtype)
            # Vectorized exact causal partition masks for r_qpos
            r_qpos = past_len + r_cols  # [n_r]
            k_pos_v = torch.arange(seq_len_k, device=device, dtype=torch.long).unsqueeze(0)  # [1, N_k]
            sink_end = min(mod.n_sink, seq_len_k)
            loc_start = ((r_qpos - mod.w_local + 1).clamp(min=sink_end) // r_block) * r_block  # [n_r]
            fm_r_exact = (k_pos_v <= r_qpos.unsqueeze(1)) & ((k_pos_v < sink_end) | (k_pos_v >= loc_start.unsqueeze(1)))
            b_idx = torch.arange(num_blocks, device=device, dtype=torch.long).unsqueeze(0)  # [1, num_blocks]
            b_start = b_idx * r_block
            b_end = b_start + r_block
            cand_r_2d = (b_start >= sink_end) & (b_end <= loc_start.unsqueeze(1))  # [n_r, num_blocks]
            cand_r_exp = cand_r_2d[None, None, :, :].expand(1, mod.num_key_value_heads, n_r, num_blocks)
            sc1_r = mod._compute_exact_qk_block_scores(q1_r, key_states, q_positions=r_qpos)
            s1_r_m = mod._select_topk_blocks(sc1_r, cand_r_exp, b1)
            rem_tok_1_r = mod._blocks_to_token_mask(s1_r_m, seq_len_k)
            if use_remote_only:
                o_rem_r, lse_rem_r = mod._masked_attention_with_lse(q1_r, key_states, value_states, rem_tok_1_r, None)
                has_s1_r_kv = s1_r_m.any(dim=-1)
                has_s1_r_valid = (
                    has_s1_r_kv.unsqueeze(2)
                    .expand(1, mod.num_key_value_heads, mod.num_key_value_groups, n_r)
                    .reshape(1, mod.num_attention_heads, n_r)
                    .transpose(1, 2)
                    .contiguous()
                ) & torch.isfinite(lse_rem_r)
                o_bridge_r = torch.where(has_s1_r_valid.unsqueeze(-1), o_rem_r, torch.zeros_like(o_rem_r))
            else:
                tm1_r = fm_r_exact[None, None, :, :] | rem_tok_1_r
                o_bridge_r, _ = mod._masked_attention_with_lse(q1_r, key_states, value_states, tm1_r, None)
            c_r = mod._compute_bridge_latent(o_bridge_r, u0_r)
            q2_r = mod._update_query(qt1_r, rms_r, c_r, 1, cos_r_emb, sin_r_emb)
            cos_r_heads = F.cosine_similarity(q1_r[0].float(), q2_r[0].float(), dim=-1).mean(dim=1).cpu().numpy()  # [H_q]
            self.cos_head_r[lidx].append(cos_r_heads)

        # 5. Probe 4A: Zero-shot Round 3 (q_1 -> q_2 -> q_3) on k=3, 4
        t3_rec: dict[str, Any] | None = None
        if k_hops >= 3:
            if use_remote_only:
                has_s2_kv = s2_mask.any(dim=-1)
                has_s2_valid = (
                    has_s2_kv.unsqueeze(2)
                    .expand(1, mod.num_key_value_heads, mod.num_key_value_groups, 1)
                    .reshape(1, mod.num_attention_heads, 1)
                    .transpose(1, 2)
                    .contiguous()
                ) & torch.isfinite(lse2)
                o_bridge_2 = torch.where(has_s2_valid.unsqueeze(-1), a2, torch.zeros_like(a2))
            else:
                o_bridge_2 = o_acc2
            c2 = mod._compute_bridge_latent(o_bridge_2, u0_q)
            q3, _ = _make_q_from_c(c2, round_idx=2)
            avail3 = avail2 & (~s2_mask)
            s3_mask, _, _, p3, om1_3, _, _ = _run_round_on_avail(q3, avail3, b2, o_acc2, lse_acc2, r_idx=2)
            s3_blks = _blk_set(s3_mask)
            s3_hits_micro = _hop_hits(s3_blks, hop_micro_blk_sets)
            s3_hits_para = _hop_hits(s3_blks, hop_para_blk_sets)
            m3_micro = _hop_masses(p3, hop_micro_tok_masks)
            m3_para = _hop_masses(p3, hop_para_tok_masks)
            q3_h = q3[0, :, 0, :].float()
            u12_micro = [int(a or b) for a, b in zip(s1_hits_micro, s2_hits_micro)]
            u12_para = [int(a or b) for a, b in zip(s1_hits_para, s2_hits_para)]
            r3_new_micro = int(any((not u) and h3 for u, h3 in zip(u12_micro, s3_hits_micro)))
            r3_new_para = int(any((not u) and h3 for u, h3 in zip(u12_para, s3_hits_para)))
            t3_rec = {
                "cos_q1_q2": float(cos_x_heads.mean()),
                "cos_q2_q3": float(F.cosine_similarity(q2_h, q3_h, dim=-1).mean().item()),
                "cos_q1_q3": float(F.cosine_similarity(q1_h, q3_h, dim=-1).mean().item()),
                "s3_hits_micro": s3_hits_micro,
                "s3_hits_para": s3_hits_para,
                "m3_micro": m3_micro,
                "m3_para": m3_para,
                "r3_new_micro": r3_new_micro,
                "r3_new_para": r3_new_para,
                "om1_2": float(om1_2.mean().item()),
                "om1_3": float(om1_3.mean().item()),
            }

        # 6. Probe 6: Case-study Top-5 attended chunks at L15, L19, L23
        if rid in CASE_STUDY_RIDS and lidx in CASE_STUDY_LAYERS:
            # Compute head-averaged per-block attention weight over selected non-fixed blocks
            def _top5_blocks(probs_2d: torch.Tensor, sel_blks: set[int]) -> list[dict[str, Any]]:
                p_mean = probs_2d.mean(dim=0)  # [N_k]
                scored = []
                for blk in sel_blks:
                    ts = blk * r_block
                    te = min(seq_len_k, ts + r_block)
                    w = float(p_mean[ts:te].sum().item())
                    scored.append((w, blk))
                scored.sort(reverse=True)
                out_top = []
                for w, blk in scored[:5]:
                    out_top.append({
                        "blk": int(blk),
                        "weight": round(w, 5),
                        "label": _label_block(blk, meta),
                        "text": _decode_block_snippet(self.tok, prompt_ids, blk, r_block=r_block),
                    })
                return out_top

            self.case_studies[rid][str(lidx)] = {
                "mean_1_minus_omega": round(float(om1_2.mean().item()), 5),
                "cos_q1_q2": round(float(cos_x_heads.mean()), 5),
                "s1_hits_micro": s1_hits_micro,
                "s2_hits_micro": s2_hits_micro,
                "s1_hits_para": s1_hits_para,
                "s2_hits_para": s2_hits_para,
                "q1_top5_s1": _top5_blocks(p1, s1_blks),
                "q2_top5_s2": _top5_blocks(p2, s2_blks),
            }

        r2_new_micro = int(any((not h1) and h2 for h1, h2 in zip(s1_hits_micro, s2_hits_micro)))
        r2_new_para = int(any((not h1) and h2 for h1, h2 in zip(s1_hits_para, s2_hits_para)))
        s1_all_micro = int(all(s1_hits_micro))
        s1_all_para = int(all(s1_hits_para))
        u_all_micro = int(all(a or b for a, b in zip(s1_hits_micro, s2_hits_micro)))
        u_all_para = int(all(a or b for a, b in zip(s1_hits_para, s2_hits_para)))

        self.records.append({
            "row_id": rid,
            "hops": k_hops,
            "layer": lidx,
            "s1_hits_micro": s1_hits_micro,
            "s2_hits_micro": s2_hits_micro,
            "s1_hits_para": s1_hits_para,
            "s2_hits_para": s2_hits_para,
            "m1_micro": m1_micro,
            "m2_micro": m2_micro,
            "m1_para": m1_para,
            "m2_para": m2_para,
            "mm_micro": mm_micro,
            "mm_para": mm_para,
            "om1_mean": float(om1_2.mean().item()),
            "om1_zo_mean": float(om1_zo.mean().item()),
            "om1_zu_mean": float(om1_zu.mean().item()),
            "r2_new_micro": r2_new_micro,
            "r2_new_para": r2_new_para,
            "s2_any_gold_para": int(any(s2_hits_para)),
            "s1_all_micro": s1_all_micro,
            "s1_all_para": s1_all_para,
            "u_all_micro": u_all_micro,
            "u_all_para": u_all_para,
            "dq_norm_o": n_o,
            "dq_norm_u": n_u,
            "cos_dq_both_u": cos_b_u,
            "cos_dq_both_o": cos_b_o,
            "cos_dq_o_u": cos_o_u,
            "cf_zo_hits_micro": s2_zo_hits_micro,
            "cf_zo_hits_para": s2_zo_hits_para,
            "cf_zo_m_micro": m2_zo_micro,
            "cf_zo_m_para": m2_zo_para,
            "cf_zo_jaccard": _jaccard(s2_zo_blks, s2_blks),
            "cf_zu_hits_micro": s2_zu_hits_micro,
            "cf_zu_hits_para": s2_zu_hits_para,
            "cf_zu_m_micro": m2_zu_micro,
            "cf_zu_m_para": m2_zu_para,
            "cf_zu_jaccard": _jaccard(s2_zu_blks, s2_blks),
            "hop0_blind": hop0_blind_rec,
            "t3": t3_rec,
        })

    @contextlib.contextmanager
    def hook_model(self, model: torch.nn.Module) -> Iterator[None]:
        layers = get_loop_attention_layers(model)
        originals: list[tuple[LoopAttention, Any]] = []

        def _make_wrapped(orig_fwd: Any) -> Any:
            def _wrapped(
                self_mod: LoopAttention,
                hidden_states: torch.Tensor,
                position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
                attention_mask: torch.Tensor | None = None,
                past_key_values: Any | None = None,
                keep_mask: torch.Tensor | None = None,
                **kwargs: Any,
            ) -> Any:
                out = orig_fwd(
                    hidden_states,
                    position_embeddings=position_embeddings,
                    attention_mask=attention_mask,
                    past_key_values=past_key_values,
                    keep_mask=keep_mask,
                    **kwargs,
                )
                if self.active and past_key_values is not None:
                    self.analyze_layer_final_chunk(
                        self_mod, hidden_states, position_embeddings, past_key_values, keep_mask
                    )
                return out

            return _wrapped

        try:
            for lay in layers:
                orig = lay.forward
                originals.append((lay, orig))
                lay.forward = types.MethodType(_make_wrapped(orig), lay)  # type: ignore[method-assign]
            yield
        finally:
            for lay, orig in originals:
                lay.forward = orig  # type: ignore[method-assign]


@torch.no_grad()
def run_prefill_with_probe_and_decode(
    model: torch.nn.Module,
    row: dict[str, Any],
    probe: DeepMechanisticProbe | None,
    *,
    eos_ids: set[int],
    device: torch.device,
    max_new_tokens: int = 32,
    tail_window: int = DEFAULT_TAIL_WINDOW,
    prefill_chunk_size: int = DEFAULT_PREFILL_CHUNK,
) -> list[int]:
    """Exact chunked prefill matching `greedy_generate_blind_tail`, activating `probe` ONLY on final prefill chunk."""
    n_prompt = int(row["prompt_len"])
    prompt_ids = list(row["input_ids"][:n_prompt])
    ids_t = torch.tensor(prompt_ids, dtype=torch.long, device=device).unsqueeze(0)
    s_tail = compute_fork_boundary([n_prompt], tail_window=tail_window).s_k[0]
    full_km = torch.zeros((1, n_prompt), dtype=torch.bool, device=device)
    if s_tail < n_prompt:
        full_km[:, s_tail:] = True
    else:
        full_km[:, -1] = True

    chunk_sz = max(64, (prefill_chunk_size // 64) * 64)
    cache = None
    last_logits = None
    for start in range(0, n_prompt, chunk_sz):
        end = min(start + chunk_sz, n_prompt)
        is_final = end == n_prompt
        if probe is not None and is_final:
            probe.cur_row = row
            probe.cur_meta = probe.parsed_meta[str(row["row_id"])]
            probe.cur_prompt_ids = prompt_ids
            probe.active = True
        try:
            out = model(
                input_ids=ids_t[:, start:end],
                past_key_values=cache,
                use_cache=True,
                keep_mask=full_km[:, start:end],
                logits_to_keep=1,
            )
        finally:
            if probe is not None and is_final:
                probe.active = False
        cache = out.past_key_values
        if is_final:
            last_logits = out.logits[:, -1, :]

    assert last_logits is not None
    generated: list[int] = []
    next_tok = int(last_logits.argmax(dim=-1).item())
    dec_km = torch.ones((1, 1), dtype=torch.bool, device=device)
    for _ in range(max_new_tokens):
        if next_tok in eos_ids:
            break
        generated.append(next_tok)
        if len(generated) >= max_new_tokens:
            break
        out = model(
            input_ids=torch.tensor([[next_tok]], dtype=torch.long, device=device),
            past_key_values=cache,
            use_cache=True,
            keep_mask=dec_km,
        )
        cache = out.past_key_values
        next_tok = int(out.logits[:, -1, :].argmax(dim=-1).item())
    return generated


# ==============================================================================
# Aggregation of All 6 Probes
# ==============================================================================


def _expected_hop_depth(weights: Sequence[float], normalized: bool = False) -> float | None:
    tot = float(sum(weights))
    if tot <= 1e-9:
        return None
    k = len(weights)
    denom = float(max(1, k - 1)) if normalized else 1.0
    return float(sum((h / denom) * w for h, w in enumerate(weights)) / tot)


def aggregate_probe_results(
    probe: DeepMechanisticProbe,
    model: torch.nn.Module,
    gen_eval: dict[str, dict[str, Any]],
    rows: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    recs = probe.records
    by_layer: dict[int, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in recs:
        by_layer[int(r["layer"])].append(r)

    # --- PROBE 1: Hop-by-hop progression & conditional transition matrix ---
    probe1: dict[str, Any] = {"per_layer": {}, "by_k_deep_L11_27": {}, "by_k_deep_L19_31": {}}

    def _agg_hop_stats(sub: list[dict[str, Any]]) -> dict[str, Any]:
        if not sub:
            return {"n": 0}
        out: dict[str, Any] = {"n": len(sub)}
        for gran in ("micro", "para"):
            s1_h0, s2_h0, s1_int, s2_int, s1_fin, s2_fin = [], [], [], [], [], []
            m1_h0, m2_h0, m1_int, m2_int, m1_fin, m2_fin = [], [], [], [], [], []
            d1_norm, d2_norm, d1_raw, d2_raw = [], [], [], []
            d1_hit, d2_hit = [], []
            # Conditional: P(S2 hits deep>=1 | S1 hit hop0) vs | S1 missed hop0
            c_h0_hit_deep, c_h0_miss_deep = [], []
            c_h0_hit_fin, c_h0_miss_fin = [], []
            for r in sub:
                h1 = r[f"s1_hits_{gran}"]
                h2 = r[f"s2_hits_{gran}"]
                m1 = r[f"m1_{gran}"]
                m2 = r[f"m2_{gran}"]
                k = len(h1)
                s1_h0.append(h1[0]); s2_h0.append(h2[0])
                s1_fin.append(h1[-1]); s2_fin.append(h2[-1])
                m1_h0.append(m1[0]); m2_h0.append(m2[0])
                m1_fin.append(m1[-1]); m2_fin.append(m2[-1])
                if k >= 3:
                    s1_int.append(float(np.mean(h1[1:-1])))
                    s2_int.append(float(np.mean(h2[1:-1])))
                    m1_int.append(float(np.mean(m1[1:-1])))
                    m2_int.append(float(np.mean(m2[1:-1])))
                for arr_out, vals, norm in [(d1_norm, m1, True), (d2_norm, m2, True), (d1_raw, m1, False), (d2_raw, m2, False), (d1_hit, h1, True), (d2_hit, h2, True)]:
                    ed = _expected_hop_depth(vals, normalized=norm)
                    if ed is not None:
                        arr_out.append(ed)
                deep2 = 1 if any(h2[1:]) else 0
                fin2 = 1 if h2[-1] else 0
                if h1[0]:
                    c_h0_hit_deep.append(deep2)
                    c_h0_hit_fin.append(fin2)
                else:
                    c_h0_miss_deep.append(deep2)
                    c_h0_miss_fin.append(fin2)
            eh1_n = float(np.mean(d1_norm)) if d1_norm else None
            eh2_n = float(np.mean(d2_norm)) if d2_norm else None
            eh1_r = float(np.mean(d1_raw)) if d1_raw else None
            eh2_r = float(np.mean(d2_raw)) if d2_raw else None
            eh1_h = float(np.mean(d1_hit)) if d1_hit else None
            eh2_h = float(np.mean(d2_hit)) if d2_hit else None
            out[gran] = {
                "s1_hit_h0": round(float(np.mean(s1_h0)), 4),
                "s2_hit_h0": round(float(np.mean(s2_h0)), 4),
                "s1_hit_interm": round(float(np.mean(s1_int)), 4) if s1_int else None,
                "s2_hit_interm": round(float(np.mean(s2_int)), 4) if s2_int else None,
                "s1_hit_final": round(float(np.mean(s1_fin)), 4),
                "s2_hit_final": round(float(np.mean(s2_fin)), 4),
                "m1_h0": round(float(np.mean(m1_h0)), 5),
                "m2_h0": round(float(np.mean(m2_h0)), 5),
                "m1_interm": round(float(np.mean(m1_int)), 5) if m1_int else None,
                "m2_interm": round(float(np.mean(m2_int)), 5) if m2_int else None,
                "m1_final": round(float(np.mean(m1_fin)), 5),
                "m2_final": round(float(np.mean(m2_fin)), 5),
                "E_h1_norm_mass": round(eh1_n, 4) if eh1_n is not None else None,
                "E_h2_norm_mass": round(eh2_n, 4) if eh2_n is not None else None,
                "delta_depth_norm_mass": round(eh2_n - eh1_n, 4) if (eh1_n is not None and eh2_n is not None) else None,
                "E_h1_raw_mass": round(eh1_r, 4) if eh1_r is not None else None,
                "E_h2_raw_mass": round(eh2_r, 4) if eh2_r is not None else None,
                "delta_depth_raw_mass": round(eh2_r - eh1_r, 4) if (eh1_r is not None and eh2_r is not None) else None,
                "E_h1_norm_hit": round(eh1_h, 4) if eh1_h is not None else None,
                "E_h2_norm_hit": round(eh2_h, 4) if eh2_h is not None else None,
                "delta_depth_norm_hit": round(eh2_h - eh1_h, 4) if (eh1_h is not None and eh2_h is not None) else None,
                "P_s2_deep_given_s1_h0_hit": round(float(np.mean(c_h0_hit_deep)), 4) if c_h0_hit_deep else None,
                "P_s2_deep_given_s1_h0_miss": round(float(np.mean(c_h0_miss_deep)), 4) if c_h0_miss_deep else None,
                "n_s1_h0_hit": len(c_h0_hit_deep),
                "n_s1_h0_miss": len(c_h0_miss_deep),
                "P_s2_final_given_s1_h0_hit": round(float(np.mean(c_h0_hit_fin)), 4) if c_h0_hit_fin else None,
                "P_s2_final_given_s1_h0_miss": round(float(np.mean(c_h0_miss_fin)), 4) if c_h0_miss_fin else None,
            }
        return out

    for lidx in LAYERS:
        probe1["per_layer"][str(lidx)] = _agg_hop_stats(by_layer[lidx])
    for key_out, lset in [("by_k_deep_L11_27", {11, 15, 19, 23, 27}), ("by_k_deep_L19_31", {19, 23, 27, 31})]:
        for k in (2, 3, 4):
            sub_k = [r for r in recs if r["layer"] in lset and r["hops"] == k]
            # Full k x k conditional transition matrix P(S2 hits j | S1 hit i) vs | S1 missed i
            mat_hit_para = [[None] * k for _ in range(k)]
            mat_miss_para = [[None] * k for _ in range(k)]
            for i_h in range(k):
                for j_h in range(k):
                    vh = [r["s2_hits_para"][j_h] for r in sub_k if r["s1_hits_para"][i_h] == 1]
                    vm = [r["s2_hits_para"][j_h] for r in sub_k if r["s1_hits_para"][i_h] == 0]
                    mat_hit_para[i_h][j_h] = round(float(np.mean(vh)), 3) if vh else None
                    mat_miss_para[i_h][j_h] = round(float(np.mean(vm)), 3) if vm else None
            probe1[key_out][f"k={k}"] = {
                **_agg_hop_stats(sub_k),
                "trans_para_given_s1_hit": mat_hit_para,
                "trans_para_given_s1_miss": mat_miss_para,
            }

    # --- PROBE 2: Causal o_1 vs u_0 Bridge Counterfactual & Hop-0 Blinding ---
    probe2: dict[str, Any] = {"per_layer": {}, "pooled_L11_27": {}, "pooled_L19_31": {}}

    def _agg_p2(sub: list[dict[str, Any]]) -> dict[str, Any]:
        if not sub:
            return {"n": 0}
        hb = [r["hop0_blind"] for r in sub if r["hop0_blind"] is not None]
        res: dict[str, Any] = {
            "n": len(sub),
            "dq_norm_o": round(float(np.mean([r["dq_norm_o"] for r in sub])), 4),
            "dq_norm_u": round(float(np.mean([r["dq_norm_u"] for r in sub])), 4),
            "dq_o_over_u": round(float(np.mean([r["dq_norm_o"] / max(1e-8, r["dq_norm_u"]) for r in sub])), 4),
            "cos_both_u": round(float(np.mean([r["cos_dq_both_u"] for r in sub])), 4),
            "cos_both_o": round(float(np.mean([r["cos_dq_both_o"] for r in sub])), 4),
            "cos_o_u": round(float(np.mean([r["cos_dq_o_u"] for r in sub])), 4),
            "true_deep_hit_micro": round(float(np.mean([int(any(r["s2_hits_micro"][1:])) for r in sub])), 4),
            "zero_o1_deep_hit_micro": round(float(np.mean([int(any(r["cf_zo_hits_micro"][1:])) for r in sub])), 4),
            "zero_u0_deep_hit_micro": round(float(np.mean([int(any(r["cf_zu_hits_micro"][1:])) for r in sub])), 4),
            "true_deep_hit_para": round(float(np.mean([int(any(r["s2_hits_para"][1:])) for r in sub])), 4),
            "zero_o1_deep_hit_para": round(float(np.mean([int(any(r["cf_zo_hits_para"][1:])) for r in sub])), 4),
            "zero_u0_deep_hit_para": round(float(np.mean([int(any(r["cf_zu_hits_para"][1:])) for r in sub])), 4),
            "true_deep_mass_para": round(float(np.mean([sum(r["m2_para"][1:]) for r in sub])), 5),
            "zero_o1_deep_mass_para": round(float(np.mean([sum(r["cf_zo_m_para"][1:]) for r in sub])), 5),
            "zero_u0_deep_mass_para": round(float(np.mean([sum(r["cf_zu_m_para"][1:]) for r in sub])), 5),
            "true_final_hit_para": round(float(np.mean([r["s2_hits_para"][-1] for r in sub])), 4),
            "zero_o1_final_hit_para": round(float(np.mean([r["cf_zo_hits_para"][-1] for r in sub])), 4),
            "zero_u0_final_hit_para": round(float(np.mean([r["cf_zu_hits_para"][-1] for r in sub])), 4),
            "zero_o1_jaccard": round(float(np.mean([r["cf_zo_jaccard"] for r in sub])), 4),
            "zero_u0_jaccard": round(float(np.mean([r["cf_zu_jaccard"] for r in sub])), 4),
            "om1_true": round(float(np.mean([r["om1_mean"] for r in sub])), 4),
            "om1_zero_o1": round(float(np.mean([r["om1_zo_mean"] for r in sub])), 4),
            "om1_zero_u0": round(float(np.mean([r["om1_zu_mean"] for r in sub])), 4),
        }
        if hb:
            res["hop0_blind"] = {
                "n_eligible": len(hb),
                "o1_rel_diff": round(float(np.mean([x["o1_rel_diff"] for x in hb])), 5),
                "dq_rel_diff_blind": round(float(np.mean([x["dq_rel_diff_blind"] for x in hb])), 5),
                "dq_rel_diff_ctrl": round(float(np.mean([x["dq_rel_diff_ctrl"] for x in hb])), 5),
                "cos_q2_blind": round(float(np.mean([x["cos_q2_blind"] for x in hb])), 6),
                "cos_q2_ctrl": round(float(np.mean([x["cos_q2_ctrl"] for x in hb])), 6),
                "jaccard_blind": round(float(np.mean([x["jaccard_blind"] for x in hb])), 4),
                "jaccard_ctrl": round(float(np.mean([x["jaccard_ctrl"] for x in hb])), 4),
                "true_deep_hit_para": round(float(np.mean([x["true_deep_hit_para"] for x in hb])), 4),
                "blind_deep_hit_para": round(float(np.mean([x["blind_deep_hit_para"] for x in hb])), 4),
                "ctrl_deep_hit_para": round(float(np.mean([x["ctrl_deep_hit_para"] for x in hb])), 4),
                "true_deep_hit_micro": round(float(np.mean([x["true_deep_hit_micro"] for x in hb])), 4),
                "blind_deep_hit_micro": round(float(np.mean([x["blind_deep_hit_micro"] for x in hb])), 4),
                "ctrl_deep_hit_micro": round(float(np.mean([x["ctrl_deep_hit_micro"] for x in hb])), 4),
                "true_deep_mass_para": round(float(np.mean([x["true_deep_mass_para"] for x in hb])), 5),
                "blind_deep_mass_para": round(float(np.mean([x["blind_deep_mass_para"] for x in hb])), 5),
                "ctrl_deep_mass_para": round(float(np.mean([x["ctrl_deep_mass_para"] for x in hb])), 5),
                "true_deep_mass_micro": round(float(np.mean([x["true_deep_mass_micro"] for x in hb])), 5),
                "blind_deep_mass_micro": round(float(np.mean([x["blind_deep_mass_micro"] for x in hb])), 5),
                "ctrl_deep_mass_micro": round(float(np.mean([x["ctrl_deep_mass_micro"] for x in hb])), 5),
                "true_final_hit_para": round(float(np.mean([x["true_final_hit_para"] for x in hb])), 4),
                "blind_final_hit_para": round(float(np.mean([x["blind_final_hit_para"] for x in hb])), 4),
                "ctrl_final_hit_para": round(float(np.mean([x["ctrl_final_hit_para"] for x in hb])), 4),
            }
        else:
            res["hop0_blind"] = {"n_eligible": 0}
        return res

    for lidx in LAYERS:
        probe2["per_layer"][str(lidx)] = _agg_p2(by_layer[lidx])
    probe2["pooled_L11_27"] = _agg_p2([r for r in recs if r["layer"] in {11, 15, 19, 23, 27}])
    probe2["pooled_L19_31"] = _agg_p2([r for r in recs if r["layer"] in {19, 23, 27, 31}])

    # --- PROBE 3: Cross-question Delta-q SVD Effective Rank & Per-Head Specialization ---
    probe3: dict[str, Any] = {"per_layer": {}}
    layer_mod_map = {int(m.layer_idx): m for m in get_loop_attention_layers(model)}
    for lidx in LAYERS:
        arr_post = np.stack(probe.dq_post_rope[lidx], axis=0)  # [N, H_q, d_h]
        arr_pre = np.stack(probe.dq_pre_rope[lidx], axis=0)    # [N, H_q, d_h]
        cx_arr = np.stack(probe.cos_head_x[lidx], axis=0)      # [N, H_q]
        cr_arr = np.stack(probe.cos_head_r[lidx], axis=0) if probe.cos_head_r[lidx] else None

        def _svd_head_stats(arr: np.ndarray, center: bool) -> dict[str, float]:
            t1_list, er_list = [], []
            for h in range(arr.shape[1]):
                mat = arr[:, h, :].astype(np.float64)
                if center:
                    mat = mat - mat.mean(axis=0, keepdims=True)
                sv = np.linalg.svd(mat, compute_uv=False)
                e = sv ** 2
                etot = float(e.sum())
                if etot <= 1e-18:
                    t1_list.append(0.0); er_list.append(0.0)
                    continue
                p = e / etot
                t1_list.append(float(p[0]))
                p_nz = p[p > 1e-12]
                er_list.append(float(math.exp(-float((p_nz * np.log(p_nz)).sum()))))
            return {
                "top1_energy_mean": round(float(np.mean(t1_list)), 4),
                "top1_energy_min": round(float(np.min(t1_list)), 4),
                "top1_energy_max": round(float(np.max(t1_list)), 4),
                "eff_rank_mean": round(float(np.mean(er_list)), 2),
                "eff_rank_min": round(float(np.min(er_list)), 2),
                "eff_rank_max": round(float(np.max(er_list)), 2),
            }

        cx_per_head = cx_arr.mean(axis=0)  # [H_q]
        cr_per_head = cr_arr.mean(axis=0) if cr_arr is not None else np.full(16, np.nan)
        bh = layer_mod_map[lidx].merge_bias.detach().float().cpu().numpy()
        lq = layer_mod_map[lidx].lambda_q.detach().float().cpu().numpy()
        probe3["per_layer"][str(lidx)] = {
            "raw_post_rope": _svd_head_stats(arr_post, center=False),
            "centered_post_rope": _svd_head_stats(arr_post, center=True),
            "raw_pre_rope": _svd_head_stats(arr_pre, center=False),
            "centered_pre_rope": _svd_head_stats(arr_pre, center=True),
            "cosX_mean": round(float(cx_per_head.mean()), 4),
            "cosX_head_quantiles": [round(float(x), 4) for x in np.percentile(cx_per_head, [0, 25, 50, 75, 100])],
            "cosR_mean": round(float(np.nanmean(cr_per_head)), 4),
            "cosR_head_quantiles": [round(float(x), 4) for x in np.nanpercentile(cr_per_head, [0, 25, 50, 75, 100])] if cr_arr is not None else None,
            "merge_bias_min_mean_max": [round(float(bh.min()), 4), round(float(bh.mean()), 4), round(float(bh.max()), 4)],
            "lambda_q_min_mean_max": [round(float(lq.min()), 4), round(float(lq.mean()), 4), round(float(lq.max()), 4)],
        }

    # --- PROBE 4A: Zero-shot T=3 trajectory on k=3, 4 ---
    probe4a: dict[str, Any] = {"per_layer": {}, "any_layer_all_hops_k34": {}}
    by_rid_k34: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in recs:
        if r["t3"] is not None:
            by_rid_k34[r["row_id"]].append(r)

    for lidx in LAYERS:
        sub = [r for r in by_layer[lidx] if r["t3"] is not None]
        if not sub:
            continue
        eh1 = [d for r in sub if (d := _expected_hop_depth(r["m1_para"], normalized=True)) is not None]
        eh2 = [d for r in sub if (d := _expected_hop_depth(r["m2_para"], normalized=True)) is not None]
        eh3 = [d for r in sub if (d := _expected_hop_depth(r["t3"]["m3_para"], normalized=True)) is not None]
        probe4a["per_layer"][str(lidx)] = {
            "n": len(sub),
            "cos_q1_q2": round(float(np.mean([r["t3"]["cos_q1_q2"] for r in sub])), 4),
            "cos_q2_q3": round(float(np.mean([r["t3"]["cos_q2_q3"] for r in sub])), 4),
            "cos_q1_q3": round(float(np.mean([r["t3"]["cos_q1_q3"] for r in sub])), 4),
            "E_h1_para": round(float(np.mean(eh1)), 4) if eh1 else None,
            "E_h2_para": round(float(np.mean(eh2)), 4) if eh2 else None,
            "E_h3_para": round(float(np.mean(eh3)), 4) if eh3 else None,
            "r2_new_micro": round(float(np.mean([r["r2_new_micro"] for r in sub])), 4),
            "r3_new_micro": round(float(np.mean([r["t3"]["r3_new_micro"] for r in sub])), 4),
            "r2_new_para": round(float(np.mean([r["r2_new_para"] for r in sub])), 4),
            "r3_new_para": round(float(np.mean([r["t3"]["r3_new_para"] for r in sub])), 4),
            "om1_2": round(float(np.mean([r["t3"]["om1_2"] for r in sub])), 4),
            "om1_3": round(float(np.mean([r["t3"]["om1_3"] for r in sub])), 4),
        }

    # Any-layer cumulative all-hops coverage T1 -> T2 -> T3 on k=3,4
    for gran in ("micro", "para"):
        c1_all, c2_all, c3_all = [], [], []
        for rid, lrecs in by_rid_k34.items():
            k = lrecs[0]["hops"]
            h1 = [any(r[f"s1_hits_{gran}"][h] for r in lrecs) for h in range(k)]
            h2 = [h1[h] or any(r[f"s2_hits_{gran}"][h] for r in lrecs) for h in range(k)]
            h3 = [h2[h] or any(r["t3"][f"s3_hits_{gran}"][h] for r in lrecs) for h in range(k)]
            c1_all.append(int(all(h1)))
            c2_all.append(int(all(h2)))
            c3_all.append(int(all(h3)))
        probe4a["any_layer_all_hops_k34"][gran] = {
            "n": len(by_rid_k34),
            "T1_s1_32": round(float(np.mean(c1_all)), 4),
            "T2_32_32": round(float(np.mean(c2_all)), 4),
            "T3_32_32_32": round(float(np.mean(c3_all)), 4),
        }

    # --- PROBE 5A: Paragraph vs Microblock omega-AUROC + 3-way dissection ---
    probe5a: dict[str, Any] = {"per_layer": {}, "pooled": {}}
    for gran_key, field in [
        ("micro_new", "r2_new_micro"),
        ("para_new", "r2_new_para"),
        ("para_any_gold", "s2_any_gold_para"),
    ]:
        y_all = np.array([int(r[field]) for r in recs], dtype=np.int64)
        s_all = np.array([float(r["om1_mean"]) for r in recs], dtype=np.float64)
        aucs_l = []
        for lidx in LAYERS:
            yl = np.array([int(r[field]) for r in by_layer[lidx]], dtype=np.int64)
            sl = np.array([float(r["om1_mean"]) for r in by_layer[lidx]], dtype=np.float64)
            al = auroc_1d(yl, sl)
            if al is not None:
                aucs_l.append(al)
            probe5a["per_layer"].setdefault(str(lidx), {})[gran_key] = {
                "auroc": round(al, 4) if al is not None else None,
                "n_pos": int((yl == 1).sum()),
                "mean_pos": round(float(sl[yl == 1].mean()), 4) if (yl == 1).any() else None,
                "mean_neg": round(float(sl[yl == 0].mean()), 4) if (yl == 0).any() else None,
            }
        probe5a["pooled"][gran_key] = {
            "pooled_auroc": round(float(auroc_1d(y_all, s_all)), 4) if auroc_1d(y_all, s_all) is not None else None,
            "layer_strat_auroc": round(float(np.mean(aucs_l)), 4) if aucs_l else None,
            "n_pos": int((y_all == 1).sum()),
        }

    # 3-way para dissection per layer: r2_hit_para vs s1_already_all_para vs both_incomplete_para
    for lidx in LAYERS:
        lr = by_layer[lidx]
        g_hit = [r["om1_mean"] for r in lr if r["r2_new_para"] == 1]
        g_s1all = [r["om1_mean"] for r in lr if r["r2_new_para"] == 0 and r["s1_all_para"] == 1]
        g_inc = [r["om1_mean"] for r in lr if r["r2_new_para"] == 0 and r["s1_all_para"] == 0]
        probe5a["per_layer"][str(lidx)]["three_way_para"] = {
            "r2_hit": [len(g_hit), round(float(np.mean(g_hit)), 4) if g_hit else None],
            "s1_all": [len(g_s1all), round(float(np.mean(g_s1all)), 4) if g_s1all else None],
            "both_inc": [len(g_inc), round(float(np.mean(g_inc)), 4) if g_inc else None],
        }

    # Attach generative outputs to Probe 6 case studies
    case_studies_full: dict[str, Any] = {}
    row_by_id = {str(r["row_id"]): r for r in rows}
    for rid in CASE_STUDY_RIDS:
        if rid not in probe.case_studies:
            continue
        r = row_by_id[rid]
        meta = probe.parsed_meta[rid]
        preds_summary = {}
        for mode_name, mode_data in gen_eval.items():
            if rid in mode_data.get("per_item", {}):
                preds_summary[mode_name] = mode_data["per_item"][rid]
        case_studies_full[rid] = {
            "hops": int(r["hops"]),
            "question": str(r["question"]),
            "gold": str(r["answer"]),
            "hop_answers": meta["hop_answers"],
            "hop_titles": meta["hop_titles"],
            "predictions": preds_summary,
            "layers": probe.case_studies[rid],
        }

    return {
        "probe1_hop_progression": probe1,
        "probe2_causal_o1_u0": probe2,
        "probe3_query_geometry": probe3,
        "probe4a_t3_trajectory": probe4a,
        "probe5a_omega_auroc": probe5a,
        "generative_eval": {k: {kk: vv for kk, vv in v.items() if kk != "per_item"} for k, v in gen_eval.items()},
        "probe6_case_studies": case_studies_full,
    }


def score_mode_predictions(
    rows: Sequence[dict[str, Any]],
    preds_by_rid: dict[str, str],
) -> dict[str, Any]:
    per_item: dict[str, Any] = {}
    by_k: dict[int, list[tuple[float, float]]] = collections.defaultdict(list)
    all_em, all_f1 = [], []
    for r in rows:
        rid = str(r["row_id"])
        if rid not in preds_by_rid:
            continue
        pred = preds_by_rid[rid]
        em, f1 = score_musique_prediction(pred, str(r["answer"]), r.get("answer_aliases", []))
        k = int(r["hops"])
        all_em.append(em); all_f1.append(f1)
        by_k[k].append((em, f1))
        per_item[rid] = {"pred": pred, "em": round(em, 4), "f1": round(f1, 4)}
    out: dict[str, Any] = {
        "n": len(all_em),
        "em": round(float(np.mean(all_em) * 100), 2) if all_em else 0.0,
        "f1": round(float(np.mean(all_f1) * 100), 2) if all_f1 else 0.0,
        "by_k": {},
        "per_item": per_item,
    }
    for k in sorted(by_k):
        out["by_k"][f"k={k}"] = {
            "n": len(by_k[k]),
            "em": round(float(np.mean([x[0] for x in by_k[k]]) * 100), 2),
            "f1": round(float(np.mean([x[1] for x in by_k[k]]) * 100), 2),
        }
    return out


# ==============================================================================
# Per-Model Runner
# ==============================================================================


def clone_dynamic_cache(cache: Any, indices: Sequence[int] | None = None) -> Any:
    """Deep-clone HF DynamicCache (attention KV + GDN conv/recurrent states), optionally selecting batch `indices`."""
    new_cache = copy.copy(cache)
    idx_list = list(indices) if indices is not None else None
    if hasattr(cache, "layers"):
        new_layers = []
        for lay in cache.layers:
            nl = copy.copy(lay)
            for attr, val in list(lay.__dict__.items()):
                if isinstance(val, torch.Tensor):
                    if idx_list is not None and val.ndim >= 2 and val.shape[0] >= max(idx_list) + 1:
                        setattr(nl, attr, val[idx_list].clone())
                    else:
                        setattr(nl, attr, val.clone())
            new_layers.append(nl)
        new_cache.layers = new_layers
    if hasattr(cache, "key_cache") and isinstance(cache.key_cache, list):
        new_cache.key_cache = [
            (t[idx_list].clone() if (idx_list is not None and t.ndim >= 2) else t.clone())
            if isinstance(t, torch.Tensor)
            else t
            for t in cache.key_cache
        ]
    if hasattr(cache, "value_cache") and isinstance(cache.value_cache, list):
        new_cache.value_cache = [
            (t[idx_list].clone() if (idx_list is not None and t.ndim >= 2) else t.clone())
            if isinstance(t, torch.Tensor)
            else t
            for t in cache.value_cache
        ]
    return new_cache


@torch.no_grad()
def prefill_shared_prefix_batch(
    model: torch.nn.Module,
    batch_rows: Sequence[dict[str, Any]],
    s_tail: int,
    *,
    device: torch.device,
    prefill_chunk_size: int = DEFAULT_PREFILL_CHUNK,
) -> Any:
    """Prefill identical `0..s_tail` prefix (`keep_mask=False`, `one_shot_sparse B=64`) once for a batch of items."""
    bsz = len(batch_rows)
    ids_t = torch.tensor([r["input_ids"][:s_tail] for r in batch_rows], dtype=torch.long, device=device)
    km_false = torch.zeros((bsz, s_tail), dtype=torch.bool, device=device)
    chunk_sz = max(64, (prefill_chunk_size // 64) * 64)
    cache = None
    for start in range(0, s_tail, chunk_sz):
        end = min(start + chunk_sz, s_tail)
        out = model(
            input_ids=ids_t[:, start:end],
            past_key_values=cache,
            use_cache=True,
            keep_mask=km_false[:, start:end],
            logits_to_keep=1,
        )
        cache = out.past_key_values
    return cache


@torch.no_grad()
def run_tail_and_decode_batch_from_prefix(
    model: torch.nn.Module,
    batch_rows: Sequence[dict[str, Any]],
    s_tail: int,
    prefix_cache: Any,
    probe: DeepMechanisticProbe | None,
    *,
    eos_ids: set[int],
    device: torch.device,
    max_new_tokens: int = 32,
    subset_indices: Sequence[int] | None = None,
) -> list[list[int]]:
    """Run batched `s_tail..prompt_len` tail (`keep_mask=True`) + batched greedy decode from a cloned prefix cache."""
    if subset_indices is not None:
        sub_rows = [batch_rows[i] for i in subset_indices]
        cache = clone_dynamic_cache(prefix_cache, indices=subset_indices)
    else:
        sub_rows = list(batch_rows)
        cache = clone_dynamic_cache(prefix_cache, indices=None)

    bsz = len(sub_rows)
    n_prompt = int(sub_rows[0]["prompt_len"])
    assert all(int(r["prompt_len"]) == n_prompt for r in sub_rows), "Batch items must share exact prompt_len"
    tail_ids = torch.tensor([r["input_ids"][s_tail:n_prompt] for r in sub_rows], dtype=torch.long, device=device)
    tail_km = torch.ones((bsz, n_prompt - s_tail), dtype=torch.bool, device=device)

    if probe is not None:
        probe.cur_batch_rows = sub_rows
        probe.cur_batch_metas = [probe.parsed_meta[str(r["row_id"])] for r in sub_rows]
        probe.cur_batch_prompt_ids = [list(r["input_ids"][:n_prompt]) for r in sub_rows]
        probe.active = True
    try:
        out = model(
            input_ids=tail_ids,
            past_key_values=cache,
            use_cache=True,
            keep_mask=tail_km,
            logits_to_keep=1,
        )
    finally:
        if probe is not None:
            probe.active = False

    cache = out.past_key_values
    next_toks = out.logits[:, -1, :].argmax(dim=-1)  # [B]
    generated: list[list[int]] = [[] for _ in range(bsz)]
    finished = [False] * bsz
    dec_km = torch.ones((bsz, 1), dtype=torch.bool, device=device)
    for step in range(max_new_tokens):
        nxt_list = next_toks.tolist()
        for i, tok_id in enumerate(nxt_list):
            if not finished[i]:
                if tok_id in eos_ids:
                    finished[i] = True
                else:
                    generated[i].append(int(tok_id))
        if all(finished) or (step + 1) >= max_new_tokens:
            break
        out = model(
            input_ids=next_toks.unsqueeze(1),
            past_key_values=cache,
            use_cache=True,
            keep_mask=dec_km,
        )
        cache = out.past_key_values
        next_toks = out.logits[:, -1, :].argmax(dim=-1)
    del cache
    return generated


def run_model_probes(
    model_name: str,
    ckpt_rel: str,
    rows: list[dict[str, Any]],
    parsed_meta: dict[str, dict[str, Any]],
    tok: Any,
    eos_ids: set[int],
    device: torch.device,
    *,
    max_new_tokens: int = 32,
    prefix_batch_size: int = 8,
    verify_cache: bool = False,
) -> dict[str, Any]:
    t0 = time.time()
    ckpt_path = str((_REPO_ROOT / ckpt_rel).resolve())
    print(f"\n{'='*96}\n[{model_name}] Loading {ckpt_path} on {device}...\n{'='*96}", flush=True)
    model, geom = load_model_and_geometry(ckpt_path, device=device, base_model_id=DEFAULT_MODEL_ID, dtype=torch.bfloat16)
    print(f"[{model_name}] Loaded in {time.time() - t0:.1f}s (arm={geom.get('arm')}, step={geom.get('step')})", flush=True)

    probe = DeepMechanisticProbe(tok=tok, parsed_meta=parsed_meta)
    preds_t2: dict[str, str] = {}
    preds_t1: dict[str, str] = {}
    preds_dec: dict[str, str] = {}
    preds_t3_32: dict[str, str] = {}
    preds_t3_iso: dict[str, str] = {}
    k34_rows = [r for r in rows if int(r["hops"]) >= 3]
    layers = get_loop_attention_layers(model)

    # Group rows by exact (s_tail, prompt_len) so BOTH prefix (0..s_tail) AND all 5 tail+decode modes run zero-padding batched!
    by_group: dict[tuple[int, int], list[dict[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        plen = int(r["prompt_len"])
        st = int(compute_fork_boundary([plen], tail_window=DEFAULT_TAIL_WINDOW).s_k[0])
        by_group[(st, plen)].append(r)

    done_cnt = 0
    t_run = time.time()
    for (st_val, plen_val) in sorted(by_group.keys()):
        group_rows = by_group[(st_val, plen_val)]
        for b_start in range(0, len(group_rows), prefix_batch_size):
            batch = group_rows[b_start : b_start + prefix_batch_size]
            rids_b = [str(r["row_id"]) for r in batch]

            # 1. Shared prefix prefill (0..s_tail) ONCE per batch under B_total=64 one-shot sparse
            with _eval_loop_intervention_context(
                model, mode="disjoint_loop_sparse", num_rounds=2, B_total=64, B_1=32, B_2=32, clear_round_budgets=True
            ):
                batch_prefix_cache = prefill_shared_prefix_batch(model, batch, st_val, device=device)

            # 2a. Native T=2 ([32, 32]) + Deep Mechanistic Probe (batched!)
            with _eval_loop_intervention_context(
                model, mode="disjoint_loop_sparse", num_rounds=2, B_total=64, B_1=32, B_2=32, clear_round_budgets=True
            ):
                with probe.hook_model(model):
                    gens_t2 = run_tail_and_decode_batch_from_prefix(
                        model, batch, st_val, batch_prefix_cache, probe, eos_ids=eos_ids, device=device, max_new_tokens=max_new_tokens
                    )
            for rid, g in zip(rids_b, gens_t2):
                preds_t2[rid] = tok.decode(g, skip_special_tokens=True).strip()

            # 2b. T=1 (64) one-shot (batched!)
            with _eval_loop_intervention_context(
                model, mode="one_shot_sparse", num_rounds=1, B_total=64, clear_b1_b2=True, clear_round_budgets=True
            ):
                gens_t1 = run_tail_and_decode_batch_from_prefix(
                    model, batch, st_val, batch_prefix_cache, None, eos_ids=eos_ids, device=device, max_new_tokens=max_new_tokens
                )
            for rid, g in zip(rids_b, gens_t1):
                preds_t1[rid] = tok.decode(g, skip_special_tokens=True).strip()

            # 2c. Decoupled Readout (q_2-route / q_1-read over S_1 U S_2, batched!)
            with _eval_loop_intervention_context(
                model, mode="disjoint_loop_sparse", num_rounds=2, B_total=64, B_1=32, B_2=32, clear_round_budgets=True
            ):
                with decoupled_readout_context(model):
                    gens_dec = run_tail_and_decode_batch_from_prefix(
                        model, batch, st_val, batch_prefix_cache, None, eos_ids=eos_ids, device=device, max_new_tokens=max_new_tokens
                    )
            for rid, g in zip(rids_b, gens_dec):
                preds_dec[rid] = tok.decode(g, skip_special_tokens=True).strip()

            # 2d. Zero-shot T=3 on k=3, 4 items in this batch: [32,32,32] and iso [24,20,20] (batched!)
            k34_idx = [i for i, r in enumerate(batch) if int(r["hops"]) >= 3]
            if k34_idx:
                for dest, budgets in [(preds_t3_32, (32, 32, 32)), (preds_t3_iso, (24, 20, 20))]:
                    with _eval_loop_intervention_context(
                        model, mode="disjoint_loop_sparse", num_rounds=3, B_total=64, clear_b1_b2=True
                    ):
                        for m in layers:
                            m.round_budgets = budgets
                        gens_t3 = run_tail_and_decode_batch_from_prefix(
                            model, batch, st_val, batch_prefix_cache, None, eos_ids=eos_ids, device=device,
                            max_new_tokens=max_new_tokens, subset_indices=k34_idx,
                        )
                    for i_pos, g in zip(k34_idx, gens_t3):
                        dest[rids_b[i_pos]] = tok.decode(g, skip_special_tokens=True).strip()

            del batch_prefix_cache
            torch.cuda.empty_cache()
            done_cnt += len(batch)
            print(f"  [{model_name}] Batch (s_tail={st_val}, plen={plen_val}, bsz={len(batch)}) -> {done_cnt}/{len(rows)} ({time.time()-t_run:.1f}s)", flush=True)

    gen_eval = {
        "T2_32_32": score_mode_predictions(rows, preds_t2),
        "T1_64": score_mode_predictions(rows, preds_t1),
        "T2_decoupled_q1read": score_mode_predictions(rows, preds_dec),
        "T3_32_32_32": score_mode_predictions(k34_rows, preds_t3_32),
        "T3_iso_24_20_20": score_mode_predictions(k34_rows, preds_t3_iso),
    }

    agg = aggregate_probe_results(probe, model, gen_eval, rows)
    agg["wall_time_sec"] = round(time.time() - t0, 2)
    agg["checkpoint"] = ckpt_rel
    print(f"[{model_name}] COMPLETE in {agg['wall_time_sec']}s | T2={gen_eval['T2_32_32']['em']}/{gen_eval['T2_32_32']['f1']} T1={gen_eval['T1_64']['em']}/{gen_eval['T1_64']['f1']} Dec={gen_eval['T2_decoupled_q1read']['em']}/{gen_eval['T2_decoupled_q1read']['f1']}", flush=True)

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return agg


def print_compact_summary(results: dict[str, Any]) -> None:
    print("\n" + "#" * 100)
    print("COMPACT MECHANISTIC PROBE SUMMARY")
    print("#" * 100)
    for mname, md in results.items():
        ge = md["generative_eval"]
        print(f"\n>>> MODEL: {mname} (wall={md['wall_time_sec']}s)")
        print("  [Gen EM/F1 n=72] T1(64):", ge["T1_64"]["em"], "/", ge["T1_64"]["f1"], ge["T1_64"]["by_k"])
        print("  [Gen EM/F1 n=72] T2(32+32):", ge["T2_32_32"]["em"], "/", ge["T2_32_32"]["f1"], ge["T2_32_32"]["by_k"])
        print("  [Gen EM/F1 n=72] Decoupled:", ge["T2_decoupled_q1read"]["em"], "/", ge["T2_decoupled_q1read"]["f1"], ge["T2_decoupled_q1read"]["by_k"])
        print("  [Gen k=3,4 n=48] T3(32,32,32):", ge["T3_32_32_32"]["em"], "/", ge["T3_32_32_32"]["f1"], ge["T3_32_32_32"]["by_k"])
        print("  [Gen k=3,4 n=48] T3(24,20,20):", ge["T3_iso_24_20_20"]["em"], "/", ge["T3_iso_24_20_20"]["f1"], ge["T3_iso_24_20_20"]["by_k"])

        p1_deep = md["probe1_hop_progression"]["by_k_deep_L19_31"]
        print("  [Probe 1 L19..31 Hop Depth Δ(para mass) & Cond Trans]:")
        for kk in ("k=2", "k=3", "k=4"):
            d = p1_deep[kk]["para"]
            print(f"    {kk}: E[h1]={d['E_h1_norm_mass']} -> E[h2]={d['E_h2_norm_mass']} (Δ={d['delta_depth_norm_mass']}) | S1 h0/fin={d['s1_hit_h0']}/{d['s1_hit_final']} S2 h0/fin={d['s2_hit_h0']}/{d['s2_hit_final']} | P(S2 deep|S1 h0 hit/miss)={d['P_s2_deep_given_s1_h0_hit']}/{d['P_s2_deep_given_s1_h0_miss']}")

        p2 = md["probe2_causal_o1_u0"]["pooled_L11_27"]
        hb = p2["hop0_blind"]
        print(f"  [Probe 2 L11..27 Causal o1 vs u0]: ||o||/||u||={p2['dq_o_over_u']} cos(b,u)={p2['cos_both_u']} cos(b,o)={p2['cos_both_o']} | deep_hit(para) true={p2['true_deep_hit_para']} zero_o1={p2['zero_o1_deep_hit_para']} zero_u0={p2['zero_u0_deep_hit_para']} | deep_mass true={p2['true_deep_mass_para']} zero_o1={p2['zero_o1_deep_mass_para']} zero_u0={p2['zero_u0_deep_mass_para']}")
        if hb.get("n_eligible", 0) > 0:
            print(f"  [Probe 2d L11..27 Hop-0 Blind n={hb['n_eligible']}]: cos_q2 blind={hb['cos_q2_blind']} ctrl={hb['cos_q2_ctrl']} | deep_hit(para) true={hb['true_deep_hit_para']} blind={hb['blind_deep_hit_para']} ctrl={hb['ctrl_deep_hit_para']} | deep_mass(para) true={hb['true_deep_mass_para']} blind={hb['blind_deep_mass_para']} ctrl={hb['ctrl_deep_mass_para']}")

        p5 = md["probe5a_omega_auroc"]["pooled"]
        print(f"  [Probe 5A ω-AUROC pooled/strat]: micro={p5['micro_new']['pooled_auroc']}/{p5['micro_new']['layer_strat_auroc']} | para_new={p5['para_new']['pooled_auroc']}/{p5['para_new']['layer_strat_auroc']} | para_any={p5['para_any_gold']['pooled_auroc']}/{p5['para_any_gold']['layer_strat_auroc']}")


def main() -> None:
    ap = argparse.ArgumentParser(description="First-principles LoopAttention mechanistic probe (Board #191)")
    ap.add_argument("--data_path", type=str, default="data/m2_natural_16k/eval/musique_16k_800.jsonl")
    ap.add_argument("--m2d_eval_dir", type=str, default="runs/m2_natural_suite/M2-d_B64_seed42/eval_step_240")
    ap.add_argument("--out_path", type=str, default="runs/m2_natural_suite/mechanistic_probe/summary.json")
    ap.add_argument("--models", type=str, default="M2-c,M2-d,M2-d_v2_s180,M2-d_v2_s120")
    ap.add_argument("--per_hop", type=int, default=24)
    ap.add_argument("--prefix_batch_size", type=int, default=8)
    ap.add_argument("--verify_cache", action="store_true")
    ap.add_argument("--max_new_tokens", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t_start = time.time()
    torch.manual_seed(args.seed)
    assert torch.cuda.is_available(), "CUDA GPU is required for mechanistic probing"
    device = torch.device("cuda:0")
    print(f"[Device] CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')} -> {torch.cuda.get_device_name(device)}", flush=True)

    rows, slice_meta = select_72_slice(_REPO_ROOT / args.data_path, _REPO_ROOT / args.m2d_eval_dir, per_hop=args.per_hop)
    print(f"[Slice] Loaded {len(rows)} items (per_hop={args.per_hop}); k4_wins={len(slice_meta['k4_wins'])}, k4_losses={len(slice_meta['k4_losses'])}", flush=True)

    tok = AutoTokenizer.from_pretrained(DEFAULT_MODEL_ID, local_files_only=True)
    eos_ids = {int(tok.eos_token_id)} if tok.eos_token_id is not None else set()
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)

    t_parse = time.time()
    parsed_meta = parse_gold_paragraphs_batch(rows, tok, r_block=4)
    print(f"[Parser] Parsed full gold paragraphs for {len(parsed_meta)} items in {time.time()-t_parse:.2f}s", flush=True)

    model_specs = [k.strip() for k in args.models.split(",") if k.strip()]
    results: dict[str, Any] = {}
    for spec in model_specs:
        if "=" in spec:
            mk, ckpt_path = spec.split("=", 1)
            mk = mk.strip()
            ckpt_path = ckpt_path.strip()
        elif spec in DEFAULT_MODELS:
            mk, ckpt_path = spec, DEFAULT_MODELS[spec]
        else:
            raise ValueError(f"Unknown model key {spec}; pass name=ckpt_path or one of {list(DEFAULT_MODELS)}")
        results[mk] = run_model_probes(
            mk,
            ckpt_path,
            rows,
            parsed_meta,
            tok,
            eos_ids,
            device,
            max_new_tokens=args.max_new_tokens,
            prefix_batch_size=args.prefix_batch_size,
            verify_cache=args.verify_cache,
        )

    print_compact_summary(results)

    out_path = _REPO_ROOT / args.out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary = collect_repro_metadata(
        command=sys.argv,
        seed=args.seed,
        wall_time_sec=round(time.time() - t_start, 2),
        metrics={
            "slice": {
                "n_items": len(rows),
                "per_hop": args.per_hop,
                "row_ids": [str(r["row_id"]) for r in rows],
                **slice_meta,
            },
            "models": results,
        },
        base_model_sha=resolve_local_base_model_sha(DEFAULT_MODEL_ID),
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
    )
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[OK] Wrote full mechanistic probe report to {out_path} (total wall={time.time()-t_start:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
