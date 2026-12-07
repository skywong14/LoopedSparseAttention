"""P0.4c: Sink-Free Sparse Remote Readout Bridge Probe (`a_{1,rem}(B_1)`).

Tests whether removing Attention Sinks `{0..3}`, local window `w_local=64`, and unselected
haystack tokens from the Round-1 attention readout `a_1` rescues the Hop-1 -> Hop-2 bridge
using the exact leak-free counterfactual twin from P0.4b.
"""
from __future__ import annotations

import argparse
import copy
import random
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn

# Ensure repo root is importable when invoked as `python scripts/run_p0_4c_sinkfree_sparse.py`
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.run_p0_4b_isolated import (
    _compute_final_token_gqa_attention,
    build_counterfactual_no_f1_ids,
)
from src.p0_probes import (
    DEFAULT_N_SINK,
    DEFAULT_R_BLOCK,
    DEFAULT_W_LOCAL,
    apply_partial_rope,
    legal_remote_block_mask,
    load_qwen35_4b_base,
)
from src.p0_probes.bridge_probe import (
    _compute_token_recall_at_c,
    _eval_retrieval_acc,
    _extract_fact_candidates,
    _score_fact_candidates,
    _train_and_eval_bridge_variant,
    build_shared_prefix_sample,
    extract_final_token_and_doc_kv,
)
from src.p0_probes.haystack import PG19Corpus, build_single_token_entity_pool
from src.p0_probes.vt_final import _extract_qwen35_attn_tensors
from src.utils.repro import JsonlLogger, collect_run_metadata, save_summary_json, set_all_seeds

TARGET_LAYERS: tuple[int, ...] = (15, 19, 23, 27)
REMOTE_BUDGETS: tuple[int, ...] = (256, 64, 16)
RECALL_C_VALUES: tuple[int, ...] = (16, 64, 256, 512)
BRIDGE_RANK: int = 64

READOUT_VARIANTS: tuple[tuple[str, str, str, str], ...] = (
    ("s_static", "a1_dense_full_a1", "u0_only", "s_static"),
    ("dense_full_a1__both", "a1_dense_full_a1", "both", "dense_full_a1"),
    ("dense_full_a1__a1_only", "a1_dense_full_a1", "a1_only", "dense_full_a1"),
    ("rem_top256__both", "a1_rem_top256", "both", "rem_top256"),
    ("rem_top256__a1_only", "a1_rem_top256", "a1_only", "rem_top256"),
    ("rem_top64__both", "a1_rem_top64", "both", "rem_top64"),
    ("rem_top64__a1_only", "a1_rem_top64", "a1_only", "rem_top64"),
    ("rem_top16__both", "a1_rem_top16", "both", "rem_top16"),
    ("rem_top16__a1_only", "a1_rem_top16", "a1_only", "rem_top16"),
)


def compute_sinkfree_sparse_remote_readouts(
    q_1_clean: torch.Tensor,
    k_cf: torch.Tensor,
    v_cf: torch.Tensor,
    scaling: float,
    span_fact1: tuple[int, int],
    budgets: Sequence[int] = REMOTE_BUDGETS,
    r_block: int = DEFAULT_R_BLOCK,
    n_sink: int = DEFAULT_N_SINK,
    w_local: int = DEFAULT_W_LOCAL,
) -> dict[int, dict[str, Any]]:
    """Compute sink-free, local-free `a_{1,rem}(B_1)` strictly over `Expand(S_1)` for each `B_1`."""
    n_q_heads, d_h = q_1_clean.shape
    _, n_kv_heads, seq_len, _ = k_cf.shape
    n_rep = n_q_heads // n_kv_heads
    num_blocks = seq_len // r_block

    q_pos = torch.tensor([seq_len - 1], device=q_1_clean.device, dtype=torch.long)
    c_mask = legal_remote_block_mask(
        q_pos, num_blocks, n_sink=n_sink, w_local=w_local, r_block=r_block
    ).squeeze(0)  # [num_blocks]

    q_g = q_1_clean.view(n_kv_heads, n_rep, d_h).float()  # [4, 4, 256]
    k_blk = k_cf[0, :, : num_blocks * r_block, :].float()  # [4, num_blocks * 4, 256]
    tok_logits = torch.matmul(q_g, k_blk.transpose(-1, -2)) * scaling  # [4, 4, num_blocks * 4]
    block_scores = tok_logits.view(n_kv_heads, n_rep, num_blocks, r_block).amax(dim=(1, 3))  # [4, num_blocks]
    block_scores = block_scores.masked_fill(~c_mask.unsqueeze(0), float("-inf"))

    offsets = torch.arange(r_block, device=q_1_clean.device, dtype=torch.long)
    s1, e1 = span_fact1
    n_legal = int(c_mask.sum().item())

    out: dict[int, dict[str, Any]] = {}
    for b_1 in budgets:
        if b_1 % r_block != 0:
            raise ValueError(f"Budget B_1={b_1} must be divisible by r_block={r_block}")
        k_sel = b_1 // r_block
        if k_sel > n_legal:
            raise ValueError(f"Requested k_sel={k_sel} blocks exceeds legal C(i)={n_legal}")

        sel_blocks = torch.topk(block_scores, k=k_sel, dim=-1).indices  # [4, k_sel]
        assert bool(c_mask[sel_blocks].all().item()), "Selected block outside legal C(i)"
        sel_tok_idx = (sel_blocks.unsqueeze(-1) * r_block + offsets).reshape(n_kv_heads, b_1)  # [4, B_1]
        assert int(sel_tok_idx.min().item()) >= n_sink, "Sink token leaked into Expand(S_1)"
        assert int(sel_tok_idx.max().item()) < seq_len - w_local, "Local token leaked into Expand(S_1)"

        idx_exp = sel_tok_idx.unsqueeze(-1).expand(-1, -1, d_h)  # [4, B_1, 256]
        k_sel_kv = torch.gather(k_cf[0], dim=1, index=idx_exp).float()  # [4, B_1, 256]
        v_sel_kv = torch.gather(v_cf[0], dim=1, index=idx_exp).float()  # [4, B_1, 256]

        logits_rem = torch.matmul(q_g, k_sel_kv.transpose(-1, -2)) * scaling  # [4, 4, B_1]
        probs_rem = torch.softmax(logits_rem, dim=-1)  # [4, 4, B_1]
        a_1_rem = torch.matmul(probs_rem, v_sel_kv).reshape(n_q_heads, d_h).to(q_1_clean.dtype)

        in_f1 = (sel_tok_idx >= s1) & (sel_tok_idx < e1)  # [4, B_1]
        f1_mass_per_head = (probs_rem * in_f1.unsqueeze(1).float()).sum(dim=-1).reshape(n_q_heads)

        out[b_1] = {
            "a_1_rem": a_1_rem,
            "f1_mass_mean": float(f1_mass_per_head.mean().item()),
            "f1_mass_max": float(f1_mass_per_head.max().item()),
            "f1_block_recall": bool(in_f1.any().item()),
        }
    return out


@torch.no_grad()
def extract_isolated_features_with_rem(
    model: nn.Module,
    target_layers: Sequence[int],
    ids_2hop: list[int],
    ids_no_f1: list[int],
    prefix_len: int,
    span_fact1: tuple[int, int],
    budgets: Sequence[int] = REMOTE_BUDGETS,
    verify_identity: bool = False,
) -> tuple[dict[int, dict[str, Any]], tuple[float | None, float | None]]:
    """Run P0.4b counterfactual twin and extract dense `a_1` plus sink-free `a_{1,rem}(B_1)`."""
    device = next(model.parameters()).device
    inp_true = torch.tensor([ids_2hop], dtype=torch.long, device=device)
    inp_clean = torch.tensor([ids_no_f1], dtype=torch.long, device=device)

    true_prefix_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    ref_a1_true: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    identity_max_diff: float | None = None
    identity_max_rel_diff: float | None = None

    # --- Pass 1: TRUE `ids_2hop` -> extract prefix KV [0:prefix_len) ---
    originals_p1: dict[int, Any] = {}
    try:
        for layer_idx in target_layers:
            attn_mod = model.model.layers[layer_idx].self_attn
            orig_fn = attn_mod.forward
            originals_p1[layer_idx] = orig_fn

            def _make_p1_hook(mod: nn.Module, l_idx: int, base_fn: Any) -> Any:
                def _wrapped(
                    hidden_states: torch.Tensor,
                    position_embeddings: tuple[torch.Tensor, torch.Tensor],
                    attention_mask: torch.Tensor | None,
                    past_key_values: Any = None,
                    **kwargs: Any,
                ) -> tuple[torch.Tensor, torch.Tensor | None]:
                    cos, sin = position_embeddings
                    hs_prefix = hidden_states[:, :prefix_len, :]
                    k_raw = mod.k_proj(hs_prefix).view(1, prefix_len, -1, mod.head_dim)
                    k_normed = mod.k_norm(k_raw)
                    k_prefix = (
                        apply_partial_rope(
                            k_normed,
                            cos[:, :prefix_len, :].unsqueeze(2),
                            sin[:, :prefix_len, :].unsqueeze(2),
                        )
                        .transpose(1, 2)
                        .contiguous()
                        .detach()
                    )
                    v_prefix = (
                        mod.v_proj(hs_prefix)
                        .view(1, prefix_len, -1, mod.head_dim)
                        .transpose(1, 2)
                        .contiguous()
                        .detach()
                    )
                    true_prefix_kv[l_idx] = (k_prefix, v_prefix)

                    if verify_identity:
                        o_proj_out, _, q_tilde_1, _, a_1_ref, _, attn_w = _extract_qwen35_attn_tensors(
                            mod,
                            hidden_states,
                            position_embeddings,
                            attention_mask,
                            past_key_values=past_key_values,
                            **kwargs,
                        )
                        q_last = (
                            apply_partial_rope(
                                mod.q_norm(q_tilde_1[:, -1:, :, :]),
                                cos[:, -1:, :].unsqueeze(2),
                                sin[:, -1:, :].unsqueeze(2),
                            )
                            .squeeze(0)
                            .squeeze(0)
                        )
                        k_all = apply_partial_rope(
                            mod.k_norm(mod.k_proj(hidden_states).view(1, hidden_states.shape[1], -1, mod.head_dim)),
                            cos.unsqueeze(2),
                            sin.unsqueeze(2),
                        ).transpose(1, 2)
                        v_all = (
                            mod.v_proj(hidden_states)
                            .view(1, hidden_states.shape[1], -1, mod.head_dim)
                            .transpose(1, 2)
                        )
                        a_1_chk, _ = _compute_final_token_gqa_attention(
                            q_last, k_all, v_all, mod.scaling, compute_probs=False
                        )
                        ref_val = a_1_ref[0, -1]
                        abs_d = (a_1_chk - ref_val).abs().max()
                        rel_d = abs_d / ref_val.abs().max().clamp(min=1e-6)
                        ref_a1_true[l_idx] = (abs_d.detach(), rel_d.detach())
                        return o_proj_out, attn_w

                    return base_fn(
                        hidden_states,
                        position_embeddings,
                        attention_mask,
                        past_key_values=past_key_values,
                        **kwargs,
                    )

                return _wrapped

            attn_mod.forward = _make_p1_hook(attn_mod, layer_idx, orig_fn)

        _ = model(input_ids=inp_true, use_cache=False)
    finally:
        for layer_idx, orig_fn in originals_p1.items():
            model.model.layers[layer_idx].self_attn.forward = orig_fn

    if verify_identity and ref_a1_true:
        identity_max_diff = max(float(abs_d.item()) for abs_d, _ in ref_a1_true.values())
        identity_max_rel_diff = max(float(rel_d.item()) for _, rel_d in ref_a1_true.values())
        assert identity_max_rel_diff < 1.5e-2, (
            f"Final-token attention helper relative mismatch: rel={identity_max_rel_diff}, abs={identity_max_diff}"
        )

    # --- Pass 2: CLEAN `ids_no_f1` -> clean queries & suffix KV; read over TRUE doc KV ---
    captured: dict[int, dict[str, Any]] = {}
    originals_p2: dict[int, Any] = {}
    try:
        for layer_idx in target_layers:
            attn_mod = model.model.layers[layer_idx].self_attn
            orig_fn = attn_mod.forward
            originals_p2[layer_idx] = orig_fn

            def _make_p2_hook(mod: nn.Module, l_idx: int, base_fn: Any) -> Any:
                def _wrapped(
                    hidden_states: torch.Tensor,
                    position_embeddings: tuple[torch.Tensor, torch.Tensor],
                    attention_mask: torch.Tensor | None,
                    past_key_values: Any = None,
                    **kwargs: Any,
                ) -> tuple[torch.Tensor, torch.Tensor | None]:
                    cos, sin = position_embeddings
                    hs_last = hidden_states[:, -1:, :]
                    q_proj_last = mod.q_proj(hs_last)
                    q_tilde_1_last, _ = torch.chunk(
                        q_proj_last.view(1, 1, -1, mod.head_dim * 2), 2, dim=-1
                    )
                    q_normed_last = mod.q_norm(q_tilde_1_last)
                    q_1_clean = (
                        apply_partial_rope(
                            q_normed_last,
                            cos[:, -1:, :].unsqueeze(2),
                            sin[:, -1:, :].unsqueeze(2),
                        )
                        .squeeze(0)
                        .squeeze(0)
                    )  # [16, 256]

                    suf_len = hidden_states.shape[1] - prefix_len
                    hs_suf = hidden_states[:, prefix_len:, :]
                    k_suf_normed = mod.k_norm(mod.k_proj(hs_suf).view(1, suf_len, -1, mod.head_dim))
                    k_suf_clean = apply_partial_rope(
                        k_suf_normed,
                        cos[:, prefix_len:, :].unsqueeze(2),
                        sin[:, prefix_len:, :].unsqueeze(2),
                    ).transpose(1, 2)
                    v_suf_clean = (
                        mod.v_proj(hs_suf)
                        .view(1, suf_len, -1, mod.head_dim)
                        .transpose(1, 2)
                    )

                    k_true_prefix, v_true_prefix = true_prefix_kv[l_idx]
                    k_cf = torch.cat([k_true_prefix, k_suf_clean], dim=2)
                    v_cf = torch.cat([v_true_prefix, v_suf_clean], dim=2)

                    a_1_dense, probs_dense = _compute_final_token_gqa_attention(
                        q_1_clean, k_cf, v_cf, mod.scaling, compute_probs=True
                    )
                    rem_out = compute_sinkfree_sparse_remote_readouts(
                        q_1_clean=q_1_clean,
                        k_cf=k_cf,
                        v_cf=v_cf,
                        scaling=mod.scaling,
                        span_fact1=span_fact1,
                        budgets=budgets,
                    )

                    captured[l_idx] = {
                        "u_0": hs_last[0, 0, :].detach(),
                        "q_tilde_1": q_tilde_1_last[0, 0, :, :].detach(),
                        "q_1": q_1_clean.detach(),
                        "a_1_dense": a_1_dense.detach(),
                        "probs_dense": probs_dense.detach(),
                        "rem_out": rem_out,
                        "cos_final": cos[0, -1, :].detach(),
                        "sin_final": sin[0, -1, :].detach(),
                        "K_doc": k_true_prefix.squeeze(0).detach(),
                    }

                    return base_fn(
                        hidden_states,
                        position_embeddings,
                        attention_mask,
                        past_key_values=past_key_values,
                        **kwargs,
                    )

                return _wrapped

            attn_mod.forward = _make_p2_hook(attn_mod, layer_idx, orig_fn)

        _ = model(input_ids=inp_clean, use_cache=False)
    finally:
        for layer_idx, orig_fn in originals_p2.items():
            model.model.layers[layer_idx].self_attn.forward = orig_fn

    return captured, (identity_max_diff, identity_max_rel_diff)


def run_p0_4c_sinkfree_sparse(
    seq_len: int = 4096,
    num_train: int = 600,
    num_test: int = 150,
    epochs: int = 35,
    batch_size: int = 32,
    lr: float = 2e-3,
    rank: int = BRIDGE_RANK,
    target_layers: Sequence[int] = TARGET_LAYERS,
    max_books: int = 32,
    max_tokens_per_book: int = 80_000,
    output_dir: str | Path = "runs/p0_probes_4c",
    seed: int = 42,
) -> dict[str, Any]:
    """Execute P0.4c sink-free sparse bridge experiment and write JSON outputs."""
    t_start = time.monotonic()
    set_all_seeds(seed)
    rng = random.Random(seed)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    logger = JsonlLogger(out_path / "metrics.jsonl")

    model, tokenizer, full_layers = load_qwen35_4b_base(device="cuda", attn_implementation="sdpa")
    device = next(model.parameters()).device
    for l_idx in target_layers:
        assert l_idx in full_layers, f"Layer {l_idx} not in model full_attention layers {full_layers}"

    corpus = PG19Corpus(
        tokenizer=tokenizer,
        allow_fallback=False,
        max_books=max_books,
        max_tokens_per_book=max_tokens_per_book,
    )
    entity_pool = build_single_token_entity_pool(tokenizer=tokenizer, seed=seed)

    max_identity_diff: float | None = None
    max_identity_rel_diff: float | None = None

    def _collect_split(
        entities: Sequence[str],
        n_samples: int,
        collect_oracle_and_diag: bool,
    ) -> tuple[dict[int, dict[str, torch.Tensor]], dict[int, dict[str, Any]]]:
        nonlocal max_identity_diff, max_identity_rel_diff
        per_layer_lists: dict[int, dict[str, list[torch.Tensor]]] = {
            l_idx: {
                "u_0": [],
                "q_tilde_1": [],
                "q_1_clean": [],
                "a1_dense_full_a1": [],
                "a1_rem_top256": [],
                "a1_rem_top64": [],
                "a1_rem_top16": [],
                "cos_final": [],
                "sin_final": [],
                "k_cand": [],
                "target_idx": [],
                **({"q_1_oracle": []} if collect_oracle_and_diag else {}),
            }
            for l_idx in target_layers
        }
        diag_acc: dict[int, dict[str, Any]] = {
            l_idx: {
                "hop1_recall_at_C": {c: 0 for c in RECALL_C_VALUES},
                "dense_full_a1_f1_mass_mean_sum": 0.0,
                "dense_full_a1_f1_mass_max_sum": 0.0,
                "dense_full_a1_sink_mass_mean_sum": 0.0,
                "dense_full_a1_local_mass_mean_sum": 0.0,
                "rem": {
                    b_1: {
                        "f1_mass_mean_sum": 0.0,
                        "f1_mass_max_sum": 0.0,
                        "f1_block_recall_count": 0,
                    }
                    for b_1 in REMOTE_BUDGETS
                },
            }
            for l_idx in target_layers
        }

        for s_idx in range(n_samples):
            sample = build_shared_prefix_sample(
                tokenizer=tokenizer,
                corpus=corpus,
                entities=entities,
                target_len=seq_len,
                rng=rng,
            )
            ids_no_f1 = build_counterfactual_no_f1_ids(sample, entities, entity_pool, sample_idx=s_idx)
            ext_iso, (id_abs_diff, id_rel_diff) = extract_isolated_features_with_rem(
                model=model,
                target_layers=target_layers,
                ids_2hop=sample.ids_2hop,
                ids_no_f1=ids_no_f1,
                prefix_len=sample.prefix_len,
                span_fact1=sample.span_fact1,
                budgets=REMOTE_BUDGETS,
                verify_identity=(s_idx == 0 and not collect_oracle_and_diag),
            )
            if id_abs_diff is not None:
                max_identity_diff = id_abs_diff
            if id_rel_diff is not None:
                max_identity_rel_diff = id_rel_diff

            ext_ora = (
                extract_final_token_and_doc_kv(
                    model, target_layers, sample.ids_oracle, sample.prefix_len, extract_k_doc=False
                )
                if collect_oracle_and_diag
                else None
            )

            s1, e1 = sample.span_fact1
            for l_idx in target_layers:
                entry = ext_iso[l_idx]
                k_doc = entry["K_doc"]
                k_cand = _extract_fact_candidates(
                    k_doc,
                    sample.all_fact_spans,
                    sample.total_len,
                    rng,
                    fact_prefix_len=sample.fact_prefix_len,
                )
                d = per_layer_lists[l_idx]
                rem_out = entry["rem_out"]
                d["u_0"].append(entry["u_0"].cpu())
                d["q_tilde_1"].append(entry["q_tilde_1"].cpu())
                d["q_1_clean"].append(entry["q_1"].cpu())
                d["a1_dense_full_a1"].append(entry["a_1_dense"].cpu())
                d["a1_rem_top256"].append(rem_out[256]["a_1_rem"].cpu())
                d["a1_rem_top64"].append(rem_out[64]["a_1_rem"].cpu())
                d["a1_rem_top16"].append(rem_out[16]["a_1_rem"].cpu())
                d["cos_final"].append(entry["cos_final"].cpu())
                d["sin_final"].append(entry["sin_final"].cpu())
                d["k_cand"].append(k_cand.cpu())
                d["target_idx"].append(torch.tensor(sample.target_fact2_idx, dtype=torch.long))

                if collect_oracle_and_diag:
                    assert ext_ora is not None
                    d["q_1_oracle"].append(ext_ora[l_idx]["q_1"].cpu())

                    r1 = _compute_token_recall_at_c(
                        entry["q_1"], k_doc, sample.span_fact1, sample.total_len, RECALL_C_VALUES
                    )
                    probs_dense = entry["probs_dense"]  # [16, N]
                    f1_dense_per_head = probs_dense[:, s1:e1].sum(dim=-1)
                    sink_dense_per_head = probs_dense[:, :DEFAULT_N_SINK].sum(dim=-1)
                    local_dense_per_head = probs_dense[:, sample.total_len - DEFAULT_W_LOCAL :].sum(dim=-1)

                    da = diag_acc[l_idx]
                    for c in RECALL_C_VALUES:
                        da["hop1_recall_at_C"][c] += int(r1[c])
                    da["dense_full_a1_f1_mass_mean_sum"] += float(f1_dense_per_head.mean().item())
                    da["dense_full_a1_f1_mass_max_sum"] += float(f1_dense_per_head.max().item())
                    da["dense_full_a1_sink_mass_mean_sum"] += float(sink_dense_per_head.mean().item())
                    da["dense_full_a1_local_mass_mean_sum"] += float(local_dense_per_head.mean().item())

                    for b_1 in REMOTE_BUDGETS:
                        r_b = rem_out[b_1]
                        da["rem"][b_1]["f1_mass_mean_sum"] += r_b["f1_mass_mean"]
                        da["rem"][b_1]["f1_mass_max_sum"] += r_b["f1_mass_max"]
                        da["rem"][b_1]["f1_block_recall_count"] += int(r_b["f1_block_recall"])

        stacked = {
            l_idx: {k: torch.stack(v, dim=0) for k, v in d.items()}
            for l_idx, d in per_layer_lists.items()
        }
        if not collect_oracle_and_diag:
            return stacked, {}

        n_s = max(1, n_samples)
        diag_summary = {
            l_idx: {
                "hop1_recall_at_C": {str(c): diag_acc[l_idx]["hop1_recall_at_C"][c] / n_s for c in RECALL_C_VALUES},
                "fact1_attn_mass": {
                    "s_static": {"mean_heads": 0.0, "max_head": 0.0},
                    "dense_full_a1": {
                        "mean_heads": diag_acc[l_idx]["dense_full_a1_f1_mass_mean_sum"] / n_s,
                        "max_head": diag_acc[l_idx]["dense_full_a1_f1_mass_max_sum"] / n_s,
                        "sink_mean_heads": diag_acc[l_idx]["dense_full_a1_sink_mass_mean_sum"] / n_s,
                        "local_mean_heads": diag_acc[l_idx]["dense_full_a1_local_mass_mean_sum"] / n_s,
                    },
                    **{
                        f"rem_top{b_1}": {
                            "mean_heads": diag_acc[l_idx]["rem"][b_1]["f1_mass_mean_sum"] / n_s,
                            "max_head": diag_acc[l_idx]["rem"][b_1]["f1_mass_max_sum"] / n_s,
                            "f1_block_recall": diag_acc[l_idx]["rem"][b_1]["f1_block_recall_count"] / n_s,
                        }
                        for b_1 in REMOTE_BUDGETS
                    },
                },
            }
            for l_idx in target_layers
        }
        return stacked, diag_summary

    t_collect = time.monotonic()
    train_cache, _ = _collect_split(entity_pool.train_entities, num_train, collect_oracle_and_diag=False)
    test_cache, test_diag = _collect_split(entity_pool.test_entities, num_test, collect_oracle_and_diag=True)
    logger.log({"stage": "collect_cache", "duration_sec": round(time.monotonic() - t_collect, 3)})

    layers_out: dict[str, Any] = {}
    for l_idx in target_layers:
        t_layer = time.monotonic()
        tr = train_cache[l_idx]
        te = test_cache[l_idx]

        with torch.no_grad():
            base_logits = _score_fact_candidates(te["q_1_clean"].to(device), te["k_cand"].to(device)).cpu()
            ora_logits = _score_fact_candidates(te["q_1_oracle"].to(device), te["k_cand"].to(device)).cpu()
        base_top1, base_top4 = _eval_retrieval_acc(base_logits, te["target_idx"])
        ora_top1, ora_top4 = _eval_retrieval_acc(ora_logits, te["target_idx"])

        attn_mod = model.model.layers[l_idx].self_attn
        w_q_query = (
            attn_mod.q_proj.weight.detach()
            .view(16, 512, 2560)[:, :256, :]
            .reshape(4096, 2560)
            .contiguous()
        )
        q_norm_copy = copy.deepcopy(attn_mod.q_norm).float()

        denom_top1 = max(1e-4, ora_top1 - base_top1)
        denom_top4 = max(1e-4, ora_top4 - base_top4)

        variants_res: dict[str, Any] = {}
        for v_name, a_key, in_mask, src_name in READOUT_VARIANTS:
            tr_view = {
                "u_0": tr["u_0"],
                "q_tilde_1": tr["q_tilde_1"],
                "a_1": tr[a_key],
                "cos_final": tr["cos_final"],
                "sin_final": tr["sin_final"],
                "k_cand": tr["k_cand"],
                "target_idx": tr["target_idx"],
            }
            te_view = {
                "u_0": te["u_0"],
                "q_tilde_1": te["q_tilde_1"],
                "a_1": te[a_key],
                "cos_final": te["cos_final"],
                "sin_final": te["sin_final"],
                "k_cand": te["k_cand"],
                "target_idx": te["target_idx"],
            }
            metrics = _train_and_eval_bridge_variant(
                train_data=tr_view,
                test_data=te_view,
                q_norm_module=copy.deepcopy(q_norm_copy),
                w_q_query=w_q_query,
                rank=rank,
                mode="free",
                input_mask=in_mask,
                epochs=epochs,
                batch_size=batch_size,
                lr=lr,
                device=device,
                seed=seed + l_idx,
            )
            metrics["source"] = src_name
            metrics["input_mask"] = in_mask
            metrics["rescue_rate_top1"] = (metrics["top1_acc"] - base_top1) / denom_top1
            metrics["rescue_rate_top4"] = (metrics["top4_acc"] - base_top4) / denom_top4
            variants_res[v_name] = metrics

        layer_res: dict[str, Any] = {
            "diagnostics": test_diag[l_idx],
            "baseline_q1_clean": {"top1_acc": base_top1, "top4_acc": base_top4},
            "oracle_q1": {"top1_acc": ora_top1, "top4_acc": ora_top4},
            "variants": variants_res,
        }
        layers_out[str(l_idx)] = layer_res
        logger.log(
            {
                "stage": "train_layer",
                "layer": l_idx,
                "duration_sec": round(time.monotonic() - t_layer, 3),
                "s_static_top1": variants_res["s_static"]["top1_acc"],
                "dense_both_top1": variants_res["dense_full_a1__both"]["top1_acc"],
                "rem256_both_top1": variants_res["rem_top256__both"]["top1_acc"],
                "rem64_both_top1": variants_res["rem_top64__both"]["top1_acc"],
                "rem16_both_top1": variants_res["rem_top16__both"]["top1_acc"],
            }
        )

    payload: dict[str, Any] = {
        "probe": "p0_4c_sinkfree_sparse",
        "seq_len": seq_len,
        "num_train": num_train,
        "num_test": num_test,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "rank": rank,
        "r_block": DEFAULT_R_BLOCK,
        "n_sink": DEFAULT_N_SINK,
        "w_local": DEFAULT_W_LOCAL,
        "remote_budgets": list(REMOTE_BUDGETS),
        "target_layers": list(target_layers),
        "max_a1_identity_diff": max_identity_diff,
        "max_a1_identity_rel_diff": max_identity_rel_diff,
        "layers": layers_out,
    }
    save_summary_json(out_path, payload, filename="p0_4c_sinkfree_sparse.json")

    summary = collect_run_metadata(
        seed=seed,
        config={
            "seq_len": seq_len,
            "num_train": num_train,
            "num_test": num_test,
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "rank": rank,
            "remote_budgets": list(REMOTE_BUDGETS),
            "target_layers": list(target_layers),
            "max_books": max_books,
            "max_tokens_per_book": max_tokens_per_book,
        },
    )
    summary["wall_time_sec"] = round(time.monotonic() - t_start, 3)
    summary["metrics"] = {
        "entity_pool_size": len(entity_pool.all_entities),
        "train_entities_size": len(entity_pool.train_entities),
        "test_entities_size": len(entity_pool.test_entities),
        "num_pg19_books_loaded": len(corpus.book_tokens),
        "used_synthetic_fallback": corpus.used_synthetic_fallback,
        "p0_4c_sinkfree_sparse": payload,
    }
    save_summary_json(out_path, summary, filename="summary.json")
    return payload


def _print_summary_tables(payload: dict[str, Any]) -> None:
    """Print Fact-1 attention mass and unseen-entity Top-1 / Top-4 accuracy tables."""
    print("\n=== Fact-1 Attention Mass (mean_heads / max_head) ===")
    m_hdr = f"{'Layer':>5} | {'dense_4096':>15} | {'rem_top256':>15} | {'rem_top64':>15} | {'rem_top16':>15}"
    print(m_hdr)
    print("-" * len(m_hdr))
    for l_str, l_data in payload["layers"].items():
        fm = l_data["diagnostics"]["fact1_attn_mass"]
        print(
            f"{'L' + l_str:>5} | "
            f"{fm['dense_full_a1']['mean_heads']:.4f}/{fm['dense_full_a1']['max_head']:.4f} | "
            f"{fm['rem_top256']['mean_heads']:.4f}/{fm['rem_top256']['max_head']:.4f} | "
            f"{fm['rem_top64']['mean_heads']:.4f}/{fm['rem_top64']['max_head']:.4f} | "
            f"{fm['rem_top16']['mean_heads']:.4f}/{fm['rem_top16']['max_head']:.4f}"
        )

    print("\n=== Unseen-Entity Retrieval Accuracy (Top-1 / Top-4) ===")
    a_hdr = (
        f"{'Layer':>5} | {'Base':>11} | {'Oracle':>11} | {'s_stat':>11} | "
        f"{'dense(B)':>11} | {'dense(A)':>11} | "
        f"{'r256(B)':>11} | {'r256(A)':>11} | "
        f"{'r64(B)':>11} | {'r64(A)':>11} | "
        f"{'r16(B)':>11} | {'r16(A)':>11}"
    )
    print(a_hdr)
    print("-" * len(a_hdr))
    for l_str, l_data in payload["layers"].items():
        b = l_data["baseline_q1_clean"]
        o = l_data["oracle_q1"]
        v = l_data["variants"]

        def _fmt(d: dict[str, Any]) -> str:
            return f"{d['top1_acc']:.3f}/{d['top4_acc']:.3f}"

        print(
            f"{'L' + l_str:>5} | {_fmt(b):>11} | {_fmt(o):>11} | {_fmt(v['s_static']):>11} | "
            f"{_fmt(v['dense_full_a1__both']):>11} | {_fmt(v['dense_full_a1__a1_only']):>11} | "
            f"{_fmt(v['rem_top256__both']):>11} | {_fmt(v['rem_top256__a1_only']):>11} | "
            f"{_fmt(v['rem_top64__both']):>11} | {_fmt(v['rem_top64__a1_only']):>11} | "
            f"{_fmt(v['rem_top16__both']):>11} | {_fmt(v['rem_top16__a1_only']):>11}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run P0.4c sink-free sparse bridge probe.")
    parser.add_argument("--seq-len", type=int, default=4096)
    parser.add_argument("--num-train", type=int, default=600)
    parser.add_argument("--num-test", type=int, default=150)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--rank", type=int, default=BRIDGE_RANK)
    parser.add_argument("--max-books", type=int, default=32)
    parser.add_argument("--max-tokens-per-book", type=int, default=80_000)
    parser.add_argument("--output-dir", type=str, default="runs/p0_probes_4c")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    payload = run_p0_4c_sinkfree_sparse(
        seq_len=args.seq_len,
        num_train=args.num_train,
        num_test=args.num_test,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        rank=args.rank,
        max_books=args.max_books,
        max_tokens_per_book=args.max_tokens_per_book,
        output_dir=args.output_dir,
        seed=args.seed,
    )
    print(
        f"Saved P0.4c results -> {args.output_dir}/p0_4c_sinkfree_sparse.json "
        f"(max_a1_identity_diff={payload['max_a1_identity_diff']:.3e})"
    )
    _print_summary_tables(payload)


if __name__ == "__main__":
    main()
