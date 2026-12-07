"""P0.4b: Pure Intra-Layer Hop-1 -> Hop-2 Bridge Probe (Causal Counterfactual Isolation).

Guarantees zero cross-layer leakage of <E2> into `u_0`, `q_tilde_1`, or suffix KV at each
`target_layer in [11, 15, 19, 23, 27, 31]` via a twin counterfactual sequence `ids_2hop_no_f1`
where ONLY `<E1>` inside Fact 1 is swapped to an unused single-token decoy `<E_decoy>`.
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
import torch.nn.functional as F

# Ensure repo root is importable when invoked as `python scripts/run_p0_4b_isolated.py`
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.p0_probes import apply_partial_rope, load_qwen35_4b_base
from src.p0_probes.bridge_probe import (
    BridgeProbeModule,  # noqa: F401 (reused via _train_and_eval_bridge_variant)
    SharedPrefixSample,
    _compute_token_recall_at_c,
    _eval_retrieval_acc,
    _extract_fact_candidates,
    _score_fact_candidates,
    _train_and_eval_bridge_variant,
    build_shared_prefix_sample,
    extract_final_token_and_doc_kv,
)
from src.p0_probes.haystack import EntityPool, PG19Corpus, build_single_token_entity_pool
from src.p0_probes.vt_final import _extract_qwen35_attn_tensors
from src.utils.repro import JsonlLogger, collect_run_metadata, save_summary_json, set_all_seeds

TARGET_LAYERS: tuple[int, ...] = (11, 15, 19, 23, 27, 31)
RECALL_C_VALUES: tuple[int, ...] = (64, 256, 512, 1024)
BRIDGE_VARIANTS: tuple[tuple[str, int, str, str], ...] = (
    ("free_r32", 32, "free", "both"),
    ("free_r64", 64, "free", "both"),
    ("free_r128", 128, "free", "both"),
    ("folded_r128", 128, "folded_r", "both"),
    ("s_static_r128", 128, "free", "u0_only"),
    ("head_only_r128", 128, "free", "a1_only"),
)


def _select_decoy_token_id(
    sample: SharedPrefixSample,
    candidate_entities: Sequence[str],
    token_ids: dict[str, int],
    sample_idx: int,
) -> tuple[str, int]:
    """Select an unused single-token entity absent from `sample.ids_2hop`."""
    present_ids = set(sample.ids_2hop)
    n_cand = len(candidate_entities)
    for offset in range(n_cand):
        ent = candidate_entities[(sample_idx + offset) % n_cand]
        tid = token_ids[ent]
        if tid not in present_ids:
            return ent, tid
    raise RuntimeError("Failed to find an unused decoy entity absent from sample.ids_2hop")


def build_counterfactual_no_f1_ids(
    sample: SharedPrefixSample,
    candidate_entities: Sequence[str],
    entity_pool: EntityPool,
    sample_idx: int,
) -> list[int]:
    """Return bit-identical twin of `ids_2hop` with ONLY `<E1>` in Fact 1 swapped to `<E_decoy>`."""
    pos_e1_in_f1 = sample.span_fact1[0] + sample.fact_prefix_len
    pos_e2_in_f1 = pos_e1_in_f1 + 2
    expected_e1_tid = entity_pool.token_ids[sample.e1]
    expected_e2_tid = entity_pool.token_ids[sample.e2]
    assert sample.ids_2hop[pos_e1_in_f1] == expected_e1_tid, (
        f"Fact 1 <E1> offset mismatch: got {sample.ids_2hop[pos_e1_in_f1]}, expected {expected_e1_tid}"
    )
    assert sample.ids_2hop[pos_e2_in_f1] == expected_e2_tid, (
        f"Fact 1 <E2> offset mismatch: got {sample.ids_2hop[pos_e2_in_f1]}, expected {expected_e2_tid}"
    )

    _, decoy_tid = _select_decoy_token_id(sample, candidate_entities, entity_pool.token_ids, sample_idx)
    ids_no_f1 = list(sample.ids_2hop)
    ids_no_f1[pos_e1_in_f1] = decoy_tid
    assert len(ids_no_f1) == len(sample.ids_2hop)
    assert sum(int(a != b) for a, b in zip(sample.ids_2hop, ids_no_f1)) == 1
    return ids_no_f1


def _compute_final_token_gqa_attention(
    q_last: torch.Tensor,
    k_all: torch.Tensor,
    v_all: torch.Tensor,
    scaling: float,
    compute_probs: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute final-token ungated GQA SDPA readout `a_1 [16, 256]` and optional FP32 probs `[16, N]`."""
    n_q_heads, d_h = q_last.shape
    _, n_kv_heads, seq_len, _ = k_all.shape
    n_rep = n_q_heads // n_kv_heads

    a_1 = (
        F.scaled_dot_product_attention(
            q_last.view(1, n_q_heads, 1, d_h),
            k_all,
            v_all,
            scale=scaling,
            enable_gqa=True,
        )
        .squeeze(2)
        .squeeze(0)
        .contiguous()
    )  # [16, 256]

    probs: torch.Tensor | None = None
    if compute_probs:
        q_g = q_last.view(n_kv_heads, n_rep, 1, d_h).float()  # [4, 4, 1, 256]
        k_g = k_all[0].unsqueeze(1).float()  # [4, 1, N, 256]
        logits = torch.matmul(q_g, k_g.transpose(-1, -2)) * scaling  # [4, 4, 1, N]
        probs = torch.softmax(logits, dim=-1).reshape(n_q_heads, seq_len)

    return a_1, probs


@torch.no_grad()
def extract_isolated_sample_features(
    model: nn.Module,
    target_layers: Sequence[int],
    ids_2hop: list[int],
    ids_no_f1: list[int],
    prefix_len: int,
    verify_identity: bool = False,
) -> tuple[dict[int, dict[str, torch.Tensor]], tuple[float | None, float | None]]:
    """Run twin passes (`ids_2hop` + `ids_2hop_no_f1`) and extract leak-free intra-layer states."""
    device = next(model.parameters()).device
    inp_true = torch.tensor([ids_2hop], dtype=torch.long, device=device)
    inp_clean = torch.tensor([ids_no_f1], dtype=torch.long, device=device)

    true_prefix_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    ref_a1_true: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    identity_max_diff: float | None = None
    identity_max_rel_diff: float | None = None

    # --- Pass 1: TRUE `ids_2hop` -> extract prefix KV (`[0 : prefix_len)`) without altering forward ---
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
                        q_last = apply_partial_rope(
                            mod.q_norm(q_tilde_1[:, -1:, :, :]),
                            cos[:, -1:, :].unsqueeze(2),
                            sin[:, -1:, :].unsqueeze(2),
                        ).squeeze(0).squeeze(0)
                        k_all = apply_partial_rope(
                            mod.k_norm(mod.k_proj(hidden_states).view(1, hidden_states.shape[1], -1, mod.head_dim)),
                            cos.unsqueeze(2),
                            sin.unsqueeze(2),
                        ).transpose(1, 2)
                        v_all = mod.v_proj(hidden_states).view(1, hidden_states.shape[1], -1, mod.head_dim).transpose(1, 2)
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

    # --- Pass 2: CLEAN `ids_2hop_no_f1` -> clean `u_0`, `q_tilde_1`, `q_1`, suffix KV; Round 1 over TRUE doc KV ---
    captured: dict[int, dict[str, torch.Tensor]] = {}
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

                    a_1_clean, probs_clean = _compute_final_token_gqa_attention(
                        q_1_clean, k_cf, v_cf, mod.scaling
                    )

                    captured[l_idx] = {
                        "u_0": hs_last[0, 0, :].detach(),
                        "q_tilde_1": q_tilde_1_last[0, 0, :, :].detach(),
                        "q_1": q_1_clean.detach(),
                        "a_1": a_1_clean.detach(),
                        "cos_final": cos[0, -1, :].detach(),
                        "sin_final": sin[0, -1, :].detach(),
                        "K_doc": k_true_prefix.squeeze(0).detach(),  # [4, prefix_len, 256]
                        "probs_clean": probs_clean.detach(),  # [16, N]
                    }

                    # Run unmodified Pass 2 forward so downstream layers remain strictly clean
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


def run_p0_4b_isolated(
    seq_len: int = 4096,
    num_train: int = 400,
    num_test: int = 150,
    epochs: int = 25,
    batch_size: int = 32,
    lr: float = 2e-3,
    target_layers: Sequence[int] = TARGET_LAYERS,
    max_books: int = 32,
    max_tokens_per_book: int = 80_000,
    output_dir: str | Path = "runs/p0_probes_4b",
    seed: int = 42,
) -> dict[str, Any]:
    """Execute P0.4b causal intra-layer bridge isolation and write JSON outputs."""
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
                "a_1": [],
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
                "hop2_recall_at_C": {c: 0 for c in RECALL_C_VALUES},
                "hop1_attn_mass_mean_heads_sum": 0.0,
                "hop1_attn_mass_max_head_sum": 0.0,
                "hop2_attn_mass_mean_heads_sum": 0.0,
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
            ext_iso, (id_abs_diff, id_rel_diff) = extract_isolated_sample_features(
                model=model,
                target_layers=target_layers,
                ids_2hop=sample.ids_2hop,
                ids_no_f1=ids_no_f1,
                prefix_len=sample.prefix_len,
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
                d["u_0"].append(entry["u_0"].cpu())
                d["q_tilde_1"].append(entry["q_tilde_1"].cpu())
                d["q_1_clean"].append(entry["q_1"].cpu())
                d["a_1"].append(entry["a_1"].cpu())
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
                    r2 = _compute_token_recall_at_c(
                        entry["q_1"], k_doc, sample.span_fact2, sample.total_len, RECALL_C_VALUES
                    )
                    probs = entry["probs_clean"]  # [16, N]
                    assert probs is not None
                    s1, e1 = sample.span_fact1
                    s2, e2 = sample.span_fact2
                    f1_mass_per_head = probs[:, s1:e1].sum(dim=-1)  # [16]
                    f2_mass_per_head = probs[:, s2:e2].sum(dim=-1)  # [16]

                    da = diag_acc[l_idx]
                    for c in RECALL_C_VALUES:
                        da["hop1_recall_at_C"][c] += int(r1[c])
                        da["hop2_recall_at_C"][c] += int(r2[c])
                    da["hop1_attn_mass_mean_heads_sum"] += float(f1_mass_per_head.mean().item())
                    da["hop1_attn_mass_max_head_sum"] += float(f1_mass_per_head.max().item())
                    da["hop2_attn_mass_mean_heads_sum"] += float(f2_mass_per_head.mean().item())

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
                "hop2_recall_at_C": {str(c): diag_acc[l_idx]["hop2_recall_at_C"][c] / n_s for c in RECALL_C_VALUES},
                "hop1_attn_mass_mean_heads": diag_acc[l_idx]["hop1_attn_mass_mean_heads_sum"] / n_s,
                "hop1_attn_mass_max_head": diag_acc[l_idx]["hop1_attn_mass_max_head_sum"] / n_s,
                "hop2_attn_mass_mean_heads": diag_acc[l_idx]["hop2_attn_mass_mean_heads_sum"] / n_s,
            }
            for l_idx in target_layers
        }
        return stacked, diag_summary

    t_collect = time.monotonic()
    train_cache, _ = _collect_split(entity_pool.train_entities, num_train, collect_oracle_and_diag=False)
    test_cache, test_diag = _collect_split(entity_pool.test_entities, num_test, collect_oracle_and_diag=True)
    logger.log({"stage": "collect_isolated_cache", "duration_sec": round(time.monotonic() - t_collect, 3)})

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

        layer_res: dict[str, Any] = {
            "diagnostics": test_diag[l_idx],
            "baseline_q1_clean": {"top1_acc": base_top1, "top4_acc": base_top4},
            "oracle_q1": {"top1_acc": ora_top1, "top4_acc": ora_top4},
            "variants": {},
        }
        denom_top1 = max(1e-4, ora_top1 - base_top1)
        denom_top4 = max(1e-4, ora_top4 - base_top4)

        for v_name, rank, mode, in_mask in BRIDGE_VARIANTS:
            metrics = _train_and_eval_bridge_variant(
                train_data=tr,
                test_data=te,
                q_norm_module=copy.deepcopy(q_norm_copy),
                w_q_query=w_q_query,
                rank=rank,
                mode=mode,
                input_mask=in_mask,
                epochs=epochs,
                batch_size=batch_size,
                lr=lr,
                device=device,
                seed=seed + l_idx,
            )
            metrics["rescue_rate_top1"] = (metrics["top1_acc"] - base_top1) / denom_top1
            metrics["rescue_rate_top4"] = (metrics["top4_acc"] - base_top4) / denom_top4
            layer_res["variants"][v_name] = metrics

        layers_out[str(l_idx)] = layer_res
        logger.log(
            {
                "stage": "train_layer",
                "layer": l_idx,
                "duration_sec": round(time.monotonic() - t_layer, 3),
                "s_static_r128_top1": layer_res["variants"]["s_static_r128"]["top1_acc"],
                "free_r128_top1": layer_res["variants"]["free_r128"]["top1_acc"],
                "head_only_r128_top1": layer_res["variants"]["head_only_r128"]["top1_acc"],
            }
        )

    payload: dict[str, Any] = {
        "probe": "p0_4b_isolated",
        "seq_len": seq_len,
        "num_train": num_train,
        "num_test": num_test,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "target_layers": list(target_layers),
        "max_a1_identity_diff": max_identity_diff,
        "max_a1_identity_rel_diff": max_identity_rel_diff,
        "counterfactual_protocol": (
            "Pass 1 on ids_2hop provides true document prefix KV [0:prefix_len); "
            "Pass 2 on ids_2hop_no_f1 (only <E1> in Fact 1 swapped to unused single-token decoy) "
            "provides leak-free u_0_clean, q_tilde_1_clean, q_1_clean, and suffix KV [prefix_len:N); "
            "Round-1 readout a_1_clean attends q_1_clean over [K_doc_true; K_suffix_clean] and [V_doc_true; V_suffix_clean]."
        ),
        "layers": layers_out,
    }
    save_summary_json(out_path, payload, filename="p0_4b_isolated.json")

    summary = collect_run_metadata(
        seed=seed,
        config={
            "seq_len": seq_len,
            "num_train": num_train,
            "num_test": num_test,
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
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
        "p0_4b_isolated": payload,
    }
    save_summary_json(out_path, summary, filename="summary.json")
    return payload


def _print_layer_table(payload: dict[str, Any]) -> None:
    """Print concise layerwise Top-1 (and Top-4) comparison table."""
    header = (
        f"{'Layer':>5} | {'H1@256':>6} | {'Base':>6} | {'Oracle':>6} | "
        f"{'s_stat':>6} | {'head128':>7} | {'free32':>6} | {'free64':>6} | {'free128':>7} | {'fold128':>7}"
    )
    print(header)
    print("-" * len(header))
    for l_str, l_data in payload["layers"].items():
        h1_256 = l_data["diagnostics"]["hop1_recall_at_C"]["256"]
        base = l_data["baseline_q1_clean"]["top1_acc"]
        ora = l_data["oracle_q1"]["top1_acc"]
        v = l_data["variants"]
        print(
            f"{'L' + l_str:>5} | {h1_256:6.3f} | {base:6.3f} | {ora:6.3f} | "
            f"{v['s_static_r128']['top1_acc']:6.3f} | {v['head_only_r128']['top1_acc']:7.3f} | "
            f"{v['free_r32']['top1_acc']:6.3f} | {v['free_r64']['top1_acc']:6.3f} | "
            f"{v['free_r128']['top1_acc']:7.3f} | {v['folded_r128']['top1_acc']:7.3f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run P0.4b causal intra-layer bridge isolation probe.")
    parser.add_argument("--seq-len", type=int, default=4096)
    parser.add_argument("--num-train", type=int, default=400)
    parser.add_argument("--num-test", type=int, default=150)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--max-books", type=int, default=32)
    parser.add_argument("--max-tokens-per-book", type=int, default=80_000)
    parser.add_argument("--output-dir", type=str, default="runs/p0_probes_4b")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    payload = run_p0_4b_isolated(
        seq_len=args.seq_len,
        num_train=args.num_train,
        num_test=args.num_test,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        max_books=args.max_books,
        max_tokens_per_book=args.max_tokens_per_book,
        output_dir=args.output_dir,
        seed=args.seed,
    )
    print(f"Saved P0.4b results -> {args.output_dir}/p0_4b_isolated.json (max_a1_identity_diff={payload['max_a1_identity_diff']:.3e})")
    _print_layer_table(payload)


if __name__ == "__main__":
    main()
