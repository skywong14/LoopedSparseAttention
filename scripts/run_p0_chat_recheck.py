"""P0 re-verification on official Chat checkpoint Qwen/Qwen3.5-4B (enable_thinking=False).

Re-runs P0.0 (layer norms & output gate mean), P0.2 (hop1/hop2 recall@C),
P0.3 (r_block=4 vs r_block=16 block recall on 4K/16K haystacks), and
P0.5 (union-tile rho & adjacent global-layer lookahead mass_recall_gain on PG19)
using the official ChatML template (`enable_thinking=False`) strictly offline.
"""
from __future__ import annotations

import argparse
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoTokenizer, PreTrainedTokenizerBase, Qwen3_5ForCausalLM
from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.p0_probes import (
    DEFAULT_N_SINK,
    DEFAULT_R_BLOCK,
    DEFAULT_W_LOCAL,
    get_full_attention_layers,
    legal_remote_block_mask,
    rms_val,
)
from src.p0_probes.bridge_probe import (
    SharedPrefixSample,
    _compute_block_recall_p0_3,
    _compute_token_recall_at_c,
    extract_final_token_and_doc_kv,
)
from src.p0_probes.haystack import EntityPool, PG19Corpus, build_single_token_entity_pool
from src.p0_probes.pg19_lookahead_and_sys import _train_lookahead_probe
from src.p0_probes.vt_final import _RunningStats, _extract_qwen35_attn_tensors
from src.utils.repro import JsonlLogger, collect_run_metadata, save_summary_json, set_all_seeds

CHAT_MODEL_ID: str = "Qwen/Qwen3.5-4B"
HF_CACHE_MODEL_DIR = (
    Path(os.environ.get("HF_HUB_CACHE", str(Path.home() / ".cache" / "huggingface" / "hub")))
    / "models--Qwen--Qwen3.5-4B"
)

_CHAT_BRIDGE_EXAMPLE = (
    "Example:\n"
    "Fact:The code of Alpha is Beta.\n"
    "Fact:The key of Beta is Gamma.\n"
    "Query: From start Alpha follow code then key. Output only the single entity word.\n"
    "Gamma\n\n"
)


def resolve_local_model_sha(model_cache_dir: Path = HF_CACHE_MODEL_DIR) -> str:
    """Resolve the offline HF snapshot commit SHA without touching the cache."""
    ref_main = model_cache_dir / "refs" / "main"
    if ref_main.exists():
        return ref_main.read_text(encoding="utf-8").strip()
    snaps = sorted((model_cache_dir / "snapshots").glob("*")) if (model_cache_dir / "snapshots").exists() else []
    if snaps:
        return snaps[0].name
    return "unknown"


def load_qwen35_4b_chat(
    model_id: str = CHAT_MODEL_ID,
    device: str | torch.device = "cuda",
    attn_implementation: str = "sdpa",
) -> tuple[Qwen3_5ForCausalLM, PreTrainedTokenizerBase, list[int], str]:
    """Load Qwen/Qwen3.5-4B text weights strictly offline in bfloat16."""
    base_model_sha = resolve_local_model_sha()
    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    cfg = AutoConfig.from_pretrained(model_id, local_files_only=True)
    text_cfg = cfg.text_config if hasattr(cfg, "text_config") else cfg
    text_cfg._attn_implementation = attn_implementation

    model = Qwen3_5ForCausalLM.from_pretrained(
        model_id,
        config=text_cfg,
        dtype=torch.bfloat16,
        local_files_only=True,
    )
    model = model.to(device).eval()
    full_layers = get_full_attention_layers(text_cfg)
    return model, tokenizer, full_layers, base_model_sha


def _chat_template_wrappers(
    tokenizer: PreTrainedTokenizerBase,
    user_opener: str,
) -> tuple[list[int], list[int]]:
    """Extract exact token IDs before and after user body using ChatML enable_thinking=False."""
    sentinel = "<<<LOOPATTN_BODY_SENTINEL>>>"
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_opener + sentinel}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    assert sentinel in rendered, "Chat template failed to preserve sentinel"
    head_str, tail_str = rendered.split(sentinel, 1)
    head_ids = tokenizer.encode(head_str, add_special_tokens=False)
    tail_ids = tokenizer.encode(tail_str, add_special_tokens=False)
    # Sanity check: enable_thinking=False emits <think>\n\n</think>\n\n
    assert "<think>\n\n</think>\n\n" in tail_str, f"Unexpected chat tail: {tail_str!r}"
    return head_ids, tail_ids


def _wrap_pg19_chatml(
    tokenizer: PreTrainedTokenizerBase,
    corpus: PG19Corpus,
    seq_len: int,
    rng: random.Random,
) -> list[int]:
    """Build an exact `seq_len`-token ChatML (enable_thinking=False) PG19 sequence."""
    head_ids, tail_ids = _chat_template_wrappers(
        tokenizer, "Please read the following passage carefully:\n"
    )
    body_len = seq_len - len(head_ids) - len(tail_ids)
    assert body_len >= 256, f"seq_len={seq_len} too small for ChatML wrapper"
    body_ids = corpus.sample_slice(body_len, rng)
    out = head_ids + body_ids + tail_ids
    assert len(out) == seq_len
    return out


def build_chatml_shared_prefix_sample(
    tokenizer: PreTrainedTokenizerBase,
    corpus: PG19Corpus,
    entities: Sequence[str],
    target_len: int = 4096,
    num_distractors: int = 30,
    rng: random.Random | None = None,
    n_sink: int = DEFAULT_N_SINK,
    w_local: int = DEFAULT_W_LOCAL,
) -> SharedPrefixSample:
    """Build ChatML (enable_thinking=False) P_2hop, P_oracle, P_1hop with bit-identical prefix."""
    if rng is None:
        rng = random.Random(42)

    needed = 3 + 3 * num_distractors
    if len(entities) < needed:
        raise ValueError(f"Need at least {needed} entities, got {len(entities)}")
    sampled = rng.sample(list(entities), needed)
    e1, e2, e3 = sampled[0], sampled[1], sampled[2]

    fact_specs: list[tuple[str, str]] = [
        ("target_f1", f"\nFact:The code of {e1} is {e2}."),
        ("target_f2", f"\nFact:The key of {e2} is {e3}."),
    ]
    for idx in range(num_distractors):
        d_i, d_j, d_k = sampled[3 + 3 * idx : 3 + 3 * (idx + 1)]
        fact_specs.append((f"dist_code_{idx}", f"\nFact:The code of {d_i} is {d_j}."))
        fact_specs.append((f"dist_key_{idx}", f"\nFact:The key of {d_j} is {d_k}."))

    rng.shuffle(fact_specs)
    fact_prefix_len = len(tokenizer.encode("\nFact:The code of", add_special_tokens=False))
    key_prefix_len = len(tokenizer.encode("\nFact:The key of", add_special_tokens=False))
    assert fact_prefix_len == key_prefix_len
    expected_fact_len = fact_prefix_len + 4
    fact_tok_lists: list[tuple[str, list[int]]] = []
    for tag, text in fact_specs:
        toks = tokenizer.encode(text, add_special_tokens=False)
        assert len(toks) == expected_fact_len, f"Unexpected fact len {len(toks)} for {text!r}"
        fact_tok_lists.append((tag, toks))

    head_ids, tail_ids = _chat_template_wrappers(
        tokenizer, "Please read the passage and answer concisely.\n" + _CHAT_BRIDGE_EXAMPLE
    )

    # Equal-length ChatML suffixes ending in <|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n
    q_2hop = tokenizer.encode(
        f"Query: From start {e1} follow code then key. Output only the single entity word.",
        add_special_tokens=False,
    )
    q_oracle = tokenizer.encode(
        f"Query: From bridge {e2} directly get target key. Output only the single entity word.",
        add_special_tokens=False,
    )
    q_1hop = tokenizer.encode(
        f"Query: From start {e1} directly get target code. Output only the single entity word.",
        add_special_tokens=False,
    )
    assert len(q_2hop) == len(q_oracle) == len(q_1hop), (
        f"ChatML suffix lengths must match! 2hop={len(q_2hop)}, oracle={len(q_oracle)}, 1hop={len(q_1hop)}"
    )
    s_2hop = q_2hop + tail_ids
    s_oracle = q_oracle + tail_ids
    s_1hop = q_1hop + tail_ids
    suffix_len = len(s_2hop)

    newline_tok = tokenizer.encode("\n", add_special_tokens=False)
    prefix_target_len = target_len - suffix_len
    facts_total_toks = sum(len(t) for _, t in fact_tok_lists)
    tail_guard = max(w_local + 8, 72)
    head_guard = max(len(head_ids), n_sink + 4)
    haystack_budget = prefix_target_len - len(head_ids) - facts_total_toks - len(newline_tok)
    if haystack_budget < len(fact_tok_lists) + tail_guard + 16:
        raise ValueError(f"target_len={target_len} too small for ChatML shared prefix sample")

    haystack_ids = corpus.sample_slice(haystack_budget, rng)
    distributable = haystack_budget - tail_guard
    n_slots = len(fact_tok_lists)
    cuts = sorted(rng.sample(range(1, distributable), n_slots))
    bounds = [0] + cuts + [distributable]

    prefix_ids: list[int] = list(head_ids)
    all_spans: list[tuple[int, int]] = []
    span_fact1: tuple[int, int] | None = None
    span_fact2: tuple[int, int] | None = None
    target_f1_idx = -1
    target_f2_idx = -1

    for idx, (tag, f_toks) in enumerate(fact_tok_lists):
        prefix_ids.extend(haystack_ids[bounds[idx] : bounds[idx + 1]])
        start_pos = len(prefix_ids)
        prefix_ids.extend(f_toks)
        end_pos = len(prefix_ids)
        all_spans.append((start_pos, end_pos))
        if tag == "target_f1":
            span_fact1 = (start_pos, end_pos)
            target_f1_idx = idx
        elif tag == "target_f2":
            span_fact2 = (start_pos, end_pos)
            target_f2_idx = idx

    prefix_ids.extend(haystack_ids[bounds[n_slots] : haystack_budget])
    prefix_ids.extend(newline_tok)

    assert len(prefix_ids) == prefix_target_len
    assert span_fact1 is not None and span_fact2 is not None
    assert span_fact1[0] >= max(n_sink, head_guard) and span_fact1[1] <= target_len - w_local
    assert span_fact2[0] >= max(n_sink, head_guard) and span_fact2[1] <= target_len - w_local

    ids_2hop = prefix_ids + s_2hop
    ids_oracle = prefix_ids + s_oracle
    ids_1hop = prefix_ids + s_1hop
    assert len(ids_2hop) == len(ids_oracle) == len(ids_1hop) == target_len

    return SharedPrefixSample(
        prefix_ids=prefix_ids,
        ids_2hop=ids_2hop,
        ids_oracle=ids_oracle,
        ids_1hop=ids_1hop,
        span_fact1=span_fact1,
        span_fact2=span_fact2,
        all_fact_spans=tuple(all_spans),
        target_fact1_idx=target_f1_idx,
        target_fact2_idx=target_f2_idx,
        e1=e1,
        e2=e2,
        e3=e3,
        fact_prefix_len=fact_prefix_len,
    )


@torch.no_grad()
def run_chat_p0_0_layer_norms(
    model: Qwen3_5ForCausalLM,
    tokenizer: PreTrainedTokenizerBase,
    corpus: PG19Corpus,
    full_layers: Sequence[int],
    seq_len: int = 4096,
    num_seqs: int = 8,
    seed: int = 42,
) -> dict[str, Any]:
    """P0.0 on ChatML (enable_thinking=False): measure norms & arithmetic output gate mean."""
    rng = random.Random(seed)
    device = next(model.parameters()).device
    metrics_names = ("u_0", "q_tilde_1", "a_1", "gate_rms", "gate_mean", "o_proj_out")
    stats: dict[int, dict[str, _RunningStats]] = {
        layer_idx: {name: _RunningStats() for name in metrics_names}
        for layer_idx in full_layers
    }

    originals: dict[int, Any] = {}
    try:
        for layer_idx in full_layers:
            attn_mod = model.model.layers[layer_idx].self_attn
            originals[layer_idx] = attn_mod.forward

            def _make_wrapped(mod: torch.nn.Module, l_idx: int) -> Any:
                def _wrapped_forward(
                    hidden_states: torch.Tensor,
                    position_embeddings: tuple[torch.Tensor, torch.Tensor],
                    attention_mask: torch.Tensor | None,
                    past_key_values: Any = None,
                    **kwargs: Any,
                ) -> tuple[torch.Tensor, torch.Tensor | None]:
                    o_proj_out, u_0, q_tilde_1, _, a_1, gate_sig, attn_w = _extract_qwen35_attn_tensors(
                        mod,
                        hidden_states,
                        position_embeddings,
                        attention_mask,
                        past_key_values=past_key_values,
                        **kwargs,
                    )
                    ls = stats[l_idx]
                    ls["u_0"].update(rms_val(u_0))
                    ls["q_tilde_1"].update(rms_val(q_tilde_1))
                    ls["a_1"].update(rms_val(a_1))
                    ls["gate_rms"].update(rms_val(gate_sig))
                    ls["gate_mean"].update(gate_sig.float().mean(dim=-1))
                    ls["o_proj_out"].update(rms_val(o_proj_out))
                    return o_proj_out, attn_w

                return _wrapped_forward

            attn_mod.forward = _make_wrapped(attn_mod, layer_idx)

        for _ in range(num_seqs):
            toks = _wrap_pg19_chatml(tokenizer, corpus, seq_len=seq_len, rng=rng)
            input_ids = torch.tensor([toks], dtype=torch.long, device=device)
            _ = model(input_ids=input_ids, use_cache=False)
    finally:
        for layer_idx, orig_fn in originals.items():
            model.model.layers[layer_idx].self_attn.forward = orig_fn

    return {
        "seq_len": seq_len,
        "num_seqs": num_seqs,
        "template": "chatml_enable_thinking_false",
        "layers": {
            str(l_idx): {
                "u_0": stats[l_idx]["u_0"].summary(),
                "q_tilde_1": stats[l_idx]["q_tilde_1"].summary(),
                "a_1": stats[l_idx]["a_1"].summary(),
                "gate": stats[l_idx]["gate_rms"].summary(),
                "output_gate_mean": stats[l_idx]["gate_mean"].summary(),
                "o_proj_out": stats[l_idx]["o_proj_out"].summary(),
            }
            for l_idx in full_layers
        },
    }


@torch.no_grad()
def run_chat_p0_2_and_p0_3(
    model: Qwen3_5ForCausalLM,
    tokenizer: PreTrainedTokenizerBase,
    corpus: PG19Corpus,
    entity_pool: EntityPool,
    full_layers: Sequence[int],
    seq_lens: Sequence[int] = (4096, 16384),
    num_samples: int = 32,
    c_values: Sequence[int] = (64, 256, 512, 1024, 2048),
    block_budgets: Sequence[int] = (128, 256, 512),
    seed: int = 42,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run P0.2 (hop1/hop2 recall@C) and P0.3 (r=4 vs r=16 block recall) under ChatML."""
    rng = random.Random(seed)
    p02_results: dict[str, Any] = {}
    p03_results: dict[str, Any] = {}

    for seq_len in seq_lens:
        layer_r1 = {l: {c: 0 for c in c_values} for l in full_layers}
        layer_r2 = {l: {c: 0 for c in c_values} for l in full_layers}
        layer_r2_oracle = {l: {c: 0 for c in c_values} for l in full_layers}
        layer_p1hop_r1 = {l: {c: 0 for c in c_values} for l in full_layers}
        layer_p1hop_r2 = {l: {c: 0 for c in c_values} for l in full_layers}
        layer_p03 = {
            l: {k: {b: 0 for b in block_budgets} for k in ("r4_avg", "r16_avg", "r4_norm_preserving")}
            for l in full_layers
        }

        for _ in range(num_samples):
            sample = build_chatml_shared_prefix_sample(
                tokenizer=tokenizer,
                corpus=corpus,
                entities=entity_pool.test_entities,
                target_len=seq_len,
                rng=rng,
            )
            ext_2hop = extract_final_token_and_doc_kv(
                model, full_layers, sample.ids_2hop, sample.prefix_len, extract_k_doc=True
            )
            ext_ora = extract_final_token_and_doc_kv(
                model, full_layers, sample.ids_oracle, sample.prefix_len, extract_k_doc=False
            )
            ext_1hop = extract_final_token_and_doc_kv(
                model, full_layers, sample.ids_1hop, sample.prefix_len, extract_k_doc=False
            )

            for l_idx in full_layers:
                k_doc = ext_2hop[l_idx]["K_doc"]
                r1 = _compute_token_recall_at_c(
                    ext_2hop[l_idx]["q_1"], k_doc, sample.span_fact1, sample.total_len, c_values
                )
                r2 = _compute_token_recall_at_c(
                    ext_2hop[l_idx]["q_1"], k_doc, sample.span_fact2, sample.total_len, c_values
                )
                r2_ora = _compute_token_recall_at_c(
                    ext_ora[l_idx]["q_1"], k_doc, sample.span_fact2, sample.total_len, c_values
                )
                p1hop_r1 = _compute_token_recall_at_c(
                    ext_1hop[l_idx]["q_1"], k_doc, sample.span_fact1, sample.total_len, c_values
                )
                p1hop_r2 = _compute_token_recall_at_c(
                    ext_1hop[l_idx]["q_1"], k_doc, sample.span_fact2, sample.total_len, c_values
                )
                for c in c_values:
                    layer_r1[l_idx][c] += int(r1[c])
                    layer_r2[l_idx][c] += int(r2[c])
                    layer_r2_oracle[l_idx][c] += int(r2_ora[c])
                    layer_p1hop_r1[l_idx][c] += int(p1hop_r1[c])
                    layer_p1hop_r2[l_idx][c] += int(p1hop_r2[c])

                blk_res = _compute_block_recall_p0_3(
                    ext_ora[l_idx]["q_1"], k_doc, sample.span_fact2, sample.total_len, budgets=block_budgets
                )
                for method_name, b_map in blk_res.items():
                    for b_val, hit in b_map.items():
                        layer_p03[l_idx][method_name][b_val] += int(hit)

        n_s = max(1, num_samples)
        p02_results[f"N{seq_len}"] = {
            str(l_idx): {
                "hop1_recall_at_C": {str(c): layer_r1[l_idx][c] / n_s for c in c_values},
                "hop2_recall_at_C": {str(c): layer_r2[l_idx][c] / n_s for c in c_values},
                "oracle_hop2_recall_at_C": {str(c): layer_r2_oracle[l_idx][c] / n_s for c in c_values},
                "p1hop_hop1_recall_at_C": {str(c): layer_p1hop_r1[l_idx][c] / n_s for c in c_values},
                "p1hop_hop2_recall_at_C": {str(c): layer_p1hop_r2[l_idx][c] / n_s for c in c_values},
            }
            for l_idx in full_layers
        }
        p03_results[f"N{seq_len}"] = {
            str(l_idx): {
                method: {str(b): layer_p03[l_idx][method][b] / n_s for b in block_budgets}
                for method in ("r4_avg", "r16_avg", "r4_norm_preserving")
            }
            for l_idx in full_layers
        }

    return p02_results, p03_results


def run_chat_p0_5_pg19_lookahead(
    model: Qwen3_5ForCausalLM,
    tokenizer: PreTrainedTokenizerBase,
    corpus: PG19Corpus,
    full_layers: Sequence[int],
    seq_len: int = 8192,
    num_seqs: int = 4,
    budgets: Sequence[int] = (512, 1024, 2048),
    lookahead_rank: int = 128,
    lookahead_epochs: int = 40,
    lookahead_q_per_seq: int = 256,
    n_sink: int = DEFAULT_N_SINK,
    w_local: int = DEFAULT_W_LOCAL,
    r_block: int = DEFAULT_R_BLOCK,
    q_chunk_size: int = 256,
    seed: int = 42,
) -> dict[str, Any]:
    """P0.5 on ChatML-wrapped PG19: union-tile rho and adjacent l -> l+4 lookahead gain."""
    rng = random.Random(seed)
    device = next(model.parameters()).device

    max_b = max(budgets)
    min_q_pos = max(seq_len // 2, max_b + w_local + n_sink + r_block)
    if min_q_pos >= seq_len - 16:
        min_q_pos = max(w_local + n_sink + r_block + 16, seq_len // 2)
    q_start = (min_q_pos // 16) * 16
    q_end = (seq_len // 16) * 16
    q_count = q_end - q_start
    n_blocks = seq_len // r_block
    sub_stride = max(1, q_count // lookahead_q_per_seq)
    sub_rel_idx = torch.arange(0, q_count, sub_stride, dtype=torch.long)[:lookahead_q_per_seq]
    sub_abs_pos = q_start + sub_rel_idx

    rho_records: dict[int, dict[int, list[torch.Tensor]]] = {
        l_idx: {b: [] for b in budgets} for l_idx in full_layers
    }
    seq_layer_cache: list[dict[int, dict[str, torch.Tensor]]] = []
    cur_cache: dict[int, dict[str, torch.Tensor]] = {}
    originals: dict[int, Any] = {}

    try:
        for layer_idx in full_layers:
            attn_mod = model.model.layers[layer_idx].self_attn
            originals[layer_idx] = attn_mod.forward

            def _make_hook(mod: torch.nn.Module, l_idx: int) -> Any:
                def _wrapped(
                    hidden_states: torch.Tensor,
                    position_embeddings: tuple[torch.Tensor, torch.Tensor],
                    attention_mask: torch.Tensor | None,
                    past_key_values: Any = None,
                    **kwargs: Any,
                ) -> tuple[torch.Tensor, torch.Tensor | None]:
                    o_proj_out, u_0, q_tilde_1, _, a_1, _, attn_w = _extract_qwen35_attn_tensors(
                        mod,
                        hidden_states,
                        position_embeddings,
                        attention_mask,
                        past_key_values=past_key_values,
                        **kwargs,
                    )
                    with torch.no_grad():
                        inp_s = hidden_states.shape[:-1]
                        hs = (*inp_s, -1, mod.head_dim)
                        q_states = mod.q_norm(q_tilde_1.view(hs)).transpose(1, 2)
                        k_states = mod.k_norm(mod.k_proj(hidden_states).view(hs)).transpose(1, 2)
                        cos, sin = position_embeddings
                        q_states, k_states = apply_rotary_pos_emb(q_states, k_states, cos, sin)

                        k_pos = torch.arange(seq_len, device=device, dtype=torch.long)
                        q_g = q_states.view(1, 4, 4, seq_len, mod.head_dim)
                        k_exp = k_states.unsqueeze(2)

                        bar_a_chunks: list[torch.Tensor] = []
                        chunk_sz = max(16, (q_chunk_size // 16) * 16)
                        for qs in range(q_start, q_end, chunk_sz):
                            qe = min(qs + chunk_sz, q_end)
                            qc = qe - qs
                            n_tiles = qc // 16
                            q_pos = torch.arange(qs, qe, device=device, dtype=torch.long)
                            causal_ok = k_pos.unsqueeze(0) <= q_pos.unsqueeze(1)

                            logits = (
                                torch.matmul(
                                    q_g[:, :, :, qs:qe, :].float(),
                                    k_exp.float().transpose(-1, -2),
                                )
                                * mod.scaling
                            )
                            logits = logits.masked_fill(~causal_ok[None, None, None, :, :], float("-inf"))
                            probs = torch.softmax(logits, dim=-1)

                            g_probs = probs.sum(dim=2).squeeze(0)
                            blk_scores = g_probs[:, :, : n_blocks * r_block].view(
                                4, qc, n_blocks, r_block
                            ).sum(dim=-1)
                            bar_a_chunks.append(blk_scores.mean(dim=0) / 4.0)

                            c_mask = legal_remote_block_mask(
                                q_pos, n_blocks, n_sink=n_sink, w_local=w_local, r_block=r_block
                            )
                            blk_masked = blk_scores.masked_fill(~c_mask.unsqueeze(0), float("-inf"))
                            max_legal = int(c_mask.sum(dim=-1).max().item())

                            for budget_b in budgets:
                                k_sel = min(budget_b // r_block, max_legal)
                                if k_sel <= 0:
                                    continue
                                top_idx = torch.topk(blk_masked, k=k_sel, dim=-1).indices
                                sel_blk = torch.zeros((4, qc, n_blocks), dtype=torch.bool, device=device)
                                sel_blk.scatter_(-1, top_idx, True)
                                sel_blk = sel_blk & c_mask.unsqueeze(0)
                                sel_tiles = sel_blk.view(4, n_tiles, 16, n_blocks)
                                union_sz = sel_tiles.any(dim=2).sum(dim=-1).float()
                                single_sz = sel_tiles[:, :, 0, :].sum(dim=-1).float().clamp(min=1.0)
                                rho = union_sz / single_sz
                                rho_records[l_idx][budget_b].append(rho.reshape(-1).cpu())

                        bar_a_all = torch.cat(bar_a_chunks, dim=0)
                        k_blk = (
                            k_states[0, :, : n_blocks * r_block, :]
                            .view(4, n_blocks, r_block, mod.head_dim)
                            .mean(dim=2)
                            .detach()
                            .cpu()
                        )
                        cur_cache[l_idx] = {
                            "u_0": u_0[0, sub_abs_pos, :].detach().cpu(),
                            "a_1": a_1[0, sub_abs_pos, :, :].detach().cpu(),
                            "bar_A": bar_a_all[sub_rel_idx, :].detach().cpu(),
                            "k_blk": k_blk,
                            "cos_q": cos[0, sub_abs_pos, :].detach().cpu(),
                            "sin_q": sin[0, sub_abs_pos, :].detach().cpu(),
                        }
                    return o_proj_out, attn_w

                return _wrapped

            attn_mod.forward = _make_hook(attn_mod, layer_idx)

        for _ in range(num_seqs):
            cur_cache.clear()
            toks = _wrap_pg19_chatml(tokenizer, corpus, seq_len=seq_len, rng=rng)
            input_ids = torch.tensor([toks], dtype=torch.long, device=device)
            with torch.no_grad():
                _ = model(input_ids=input_ids, use_cache=False)
            seq_layer_cache.append(dict(cur_cache))
    finally:
        for layer_idx, orig_fn in originals.items():
            model.model.layers[layer_idx].self_attn.forward = orig_fn

    rho_summary: dict[str, Any] = {}
    for b_val in budgets:
        all_rho_b: list[torch.Tensor] = []
        per_layer_b: dict[str, dict[str, float]] = {}
        for l_idx in full_layers:
            chunks = rho_records[l_idx][b_val]
            vals = torch.cat(chunks, dim=0)
            all_rho_b.append(vals)
            per_layer_b[str(l_idx)] = {
                "mean": float(vals.mean().item()),
                "p50": float(torch.quantile(vals, 0.50).item()),
                "p90": float(torch.quantile(vals, 0.90).item()),
                "max": float(vals.max().item()),
            }
        overall = torch.cat(all_rho_b, dim=0)
        rho_summary[f"B{b_val}"] = {
            "overall": {
                "mean": float(overall.mean().item()),
                "p50": float(torch.quantile(overall, 0.50).item()),
                "p90": float(torch.quantile(overall, 0.90).item()),
                "max": float(overall.max().item()),
            },
            "per_layer": per_layer_b,
        }

    c_mask_sub = legal_remote_block_mask(
        sub_abs_pos, n_blocks, n_sink=n_sink, w_local=w_local, r_block=r_block
    )

    lookahead_summary: dict[str, Any] = {}
    for l_curr, l_next in zip(full_layers[:-1], full_layers[1:]):
        pair_key = f"L{l_curr}->L{l_next}"
        a1_list, u0_list, cos_list, sin_list, tgt_list, msk_list, sid_list, kblk_list = (
            [], [], [], [], [], [], [], []
        )
        for s_idx, cache in enumerate(seq_layer_cache):
            bar_curr = cache[l_curr]["bar_A"]
            bar_next = cache[l_next]["bar_A"]
            delta_a = F.relu(bar_next - bar_curr).masked_fill(~c_mask_sub, 0.0)
            mass = delta_a.sum(dim=-1, keepdim=True)
            active = mass.squeeze(-1) > 1e-4
            if int(active.sum().item()) < 4:
                active = torch.ones_like(active, dtype=torch.bool)
                mass = delta_a.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            p_delta = delta_a[active] / mass[active]

            a1_list.append(cache[l_curr]["a_1"][active])
            u0_list.append(cache[l_curr]["u_0"][active])
            cos_list.append(cache[l_curr]["cos_q"][active])
            sin_list.append(cache[l_curr]["sin_q"][active])
            tgt_list.append(p_delta)
            msk_list.append(c_mask_sub[active])
            sid_list.append(torch.full((int(active.sum().item()),), s_idx, dtype=torch.long))
            kblk_list.append(cache[l_next]["k_blk"])

        split_seq = max(1, (num_seqs * 3) // 4)
        tr_a1 = torch.cat(a1_list[:split_seq], dim=0)
        tr_u0 = torch.cat(u0_list[:split_seq], dim=0)
        tr_cos = torch.cat(cos_list[:split_seq], dim=0)
        tr_sin = torch.cat(sin_list[:split_seq], dim=0)
        tr_tgt = torch.cat(tgt_list[:split_seq], dim=0)
        tr_msk = torch.cat(msk_list[:split_seq], dim=0)
        tr_sid = torch.cat(sid_list[:split_seq], dim=0)
        k_blk_tr = kblk_list[:split_seq]

        te_a1 = torch.cat(a1_list[split_seq:], dim=0)
        te_u0 = torch.cat(u0_list[split_seq:], dim=0)
        te_cos = torch.cat(cos_list[split_seq:], dim=0)
        te_sin = torch.cat(sin_list[split_seq:], dim=0)
        te_tgt = torch.cat(tgt_list[split_seq:], dim=0)
        te_msk = torch.cat(msk_list[split_seq:], dim=0)
        te_sid = torch.cat(sid_list[split_seq:], dim=0) - split_seq
        k_blk_te = kblk_list[split_seq:]

        joint_m = _train_lookahead_probe(
            tr_a1, tr_u0, tr_cos, tr_sin, tr_tgt, tr_msk,
            te_a1, te_u0, te_cos, te_sin, te_tgt, te_msk,
            k_blk_tr, tr_sid, k_blk_te, te_sid,
            input_mask="both", rank=lookahead_rank, epochs=lookahead_epochs, lr=2e-3,
            device=device, seed=seed + l_curr,
        )
        u0_m = _train_lookahead_probe(
            tr_a1, tr_u0, tr_cos, tr_sin, tr_tgt, tr_msk,
            te_a1, te_u0, te_cos, te_sin, te_tgt, te_msk,
            k_blk_tr, tr_sid, k_blk_te, te_sid,
            input_mask="u0_only", rank=lookahead_rank, epochs=lookahead_epochs, lr=2e-3,
            device=device, seed=seed + l_curr,
        )
        lookahead_summary[pair_key] = {
            "joint": joint_m,
            "u0_only": u0_m,
            "mass_recall_gain": joint_m["mass_recall"] - u0_m["mass_recall"],
            "normalized_recall_gain": joint_m["normalized_recall"] - u0_m["normalized_recall"],
            "cosine_gain": joint_m["cosine"] - u0_m["cosine"],
        }

    return {
        "seq_len": seq_len,
        "num_seqs": num_seqs,
        "template": "chatml_enable_thinking_false",
        "budgets": list(budgets),
        "union_tile_rho": rho_summary,
        "l_to_l4_lookahead": lookahead_summary,
    }


def build_conclusions(
    full_layers: Sequence[int],
    p0_0: dict[str, Any],
    p0_2: dict[str, Any],
    p0_3: dict[str, Any],
    p0_5: dict[str, Any],
) -> dict[str, Any]:
    """Summarize G_eff, deep-readout layers (L27/L31), r=4 vs r=16 gap, and lookahead gate."""
    per_layer_table: dict[str, dict[str, float]] = {}
    active_gate_layers: list[int] = []
    deep_readout_layers: list[int] = []

    p02_16k = p0_2.get("N16384", p0_2.get("N4096", {}))
    p03_16k = p0_3.get("N16384", p0_3.get("N4096", {}))

    for l_idx in full_layers:
        ls = str(l_idx)
        gate_m = p0_0["layers"][ls]["output_gate_mean"]["mean"]
        gate_rms = p0_0["layers"][ls]["gate"]["mean"]
        a1_rms = p0_0["layers"][ls]["a_1"]["mean"]
        oproj_rms = p0_0["layers"][ls]["o_proj_out"]["mean"]
        h1_64 = p02_16k[ls]["hop1_recall_at_C"]["64"]
        h2_64 = p02_16k[ls]["hop2_recall_at_C"]["64"]
        ora_h2_64 = p02_16k[ls]["oracle_hop2_recall_at_C"]["64"]
        r4_128 = p03_16k[ls]["r4_avg"]["128"]
        r4np_128 = p03_16k[ls]["r4_norm_preserving"]["128"]
        r16_128 = p03_16k[ls]["r16_avg"]["128"]

        per_layer_table[ls] = {
            "p00_output_gate_mean_4k_n8": round(gate_m, 4),
            "p00_output_gate_rms_4k_n8": round(gate_rms, 4),
            "p00_a1_rms_4k_n8": round(a1_rms, 4),
            "p00_o_proj_out_rms_4k_n8": round(oproj_rms, 4),
            "p02_hop1_recall_at_64_16k_n32": round(h1_64, 4),
            "p02_hop2_recall_at_64_16k_n32": round(h2_64, 4),
            "p02_oracle_hop2_recall_at_64_16k_n32": round(ora_h2_64, 4),
            "p03_r4_avg_B128_16k_n32": round(r4_128, 4),
            "p03_r4_np_B128_16k_n32": round(r4np_128, 4),
            "p03_r16_avg_B128_16k_n32": round(r16_128, 4),
        }
        if gate_rms >= 0.15 or ora_h2_64 >= 0.50:
            active_gate_layers.append(l_idx)
        if l_idx >= 23 and (oproj_rms >= 0.10 or h2_64 >= 0.80):
            deep_readout_layers.append(l_idx)

    lookahead_gains = {
        k: round(v["mass_recall_gain"], 4) for k, v in p0_5["l_to_l4_lookahead"].items()
    }
    n_pairs_ge_010 = sum(1 for g in lookahead_gains.values() if g >= 0.10)

    return {
        "per_layer_summary": per_layer_table,
        "measurement_notes": {
            "p0_0_norms": "Measured at seq_len=4096, num_seqs=8 (ChatML enable_thinking=False).",
            "p0_2_p0_3_recall": "Measured at seq_len=16384, num_samples=32 (~8pp binomial SE at p=0.5; directional check matching Base P0).",
            "p0_5_lookahead": "Measured at seq_len=8192, num_seqs=4 (3 train / 1 held-out PG19 sequence split; directional check matching Base P0).",
        },
        "G_eff_active_layers": active_gate_layers,
        "G_eff_count": len(active_gate_layers),
        "deep_readout_layers_confirmed": deep_readout_layers,
        "L27_L31_confirmed": (27 in deep_readout_layers) and (31 in deep_readout_layers),
        "p03_r4_beats_r16_at_L15_B128_16k": (
            per_layer_table["15"]["p03_r4_avg_B128_16k_n32"]
            - per_layer_table["15"]["p03_r16_avg_B128_16k_n32"]
        ),
        "p05_lookahead_mass_recall_gains": lookahead_gains,
        "p05_pairs_ge_010": n_pairs_ge_010,
        "p05_lookahead_loss_recommended": n_pairs_ge_010 >= 4,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Re-verify P0 probes on Qwen/Qwen3.5-4B (Chat).")
    parser.add_argument(
        "--output-dir", type=str, default="runs/p0_qwen35_4b_chat_recheck"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--p00-num-seqs", type=int, default=8)
    parser.add_argument("--p02-num-samples", type=int, default=32)
    parser.add_argument("--p05-num-seqs", type=int, default=4)
    parser.add_argument("--p05-epochs", type=int, default=40)
    args = parser.parse_args()

    t_start = time.monotonic()
    set_all_seeds(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = JsonlLogger(out_dir / "metrics.jsonl")

    model, tokenizer, full_layers, base_model_sha = load_qwen35_4b_chat(
        model_id=CHAT_MODEL_ID, device="cuda", attn_implementation="sdpa"
    )
    corpus = PG19Corpus(tokenizer=tokenizer, max_books=32, max_tokens_per_book=80_000, allow_fallback=False)
    entity_pool = build_single_token_entity_pool(tokenizer=tokenizer, seed=args.seed)

    t0 = time.monotonic()
    p0_0 = run_chat_p0_0_layer_norms(
        model=model,
        tokenizer=tokenizer,
        corpus=corpus,
        full_layers=full_layers,
        seq_len=4096,
        num_seqs=args.p00_num_seqs,
        seed=args.seed,
    )
    save_summary_json(out_dir, p0_0, filename="p0_0_norms.json")
    logger.log({"stage": "p0_0", "duration_sec": round(time.monotonic() - t0, 3)})

    t0 = time.monotonic()
    p0_2, p0_3 = run_chat_p0_2_and_p0_3(
        model=model,
        tokenizer=tokenizer,
        corpus=corpus,
        entity_pool=entity_pool,
        full_layers=full_layers,
        seq_lens=(4096, 16384),
        num_samples=args.p02_num_samples,
        seed=args.seed,
    )
    save_summary_json(out_dir, {"p0_2_recall_at_c": p0_2, "p0_3_block_recall": p0_3}, filename="p0_23_recall.json")
    logger.log({"stage": "p0_23", "duration_sec": round(time.monotonic() - t0, 3)})

    t0 = time.monotonic()
    p0_5 = run_chat_p0_5_pg19_lookahead(
        model=model,
        tokenizer=tokenizer,
        corpus=corpus,
        full_layers=full_layers,
        seq_len=8192,
        num_seqs=args.p05_num_seqs,
        budgets=(512, 1024, 2048),
        lookahead_epochs=args.p05_epochs,
        lookahead_q_per_seq=256,
        seed=args.seed,
    )
    save_summary_json(out_dir, p0_5, filename="p0_5_pg19_sys.json")
    logger.log({"stage": "p0_5", "duration_sec": round(time.monotonic() - t0, 3)})

    conclusions = build_conclusions(full_layers, p0_0, p0_2, p0_3, p0_5)

    summary = collect_run_metadata(
        seed=args.seed,
        config={
            "model_id": CHAT_MODEL_ID,
            "enable_thinking": False,
            "p0_0": {"seq_len": 4096, "num_seqs": args.p00_num_seqs},
            "p0_23": {"seq_lens": [4096, 16384], "num_samples": args.p02_num_samples},
            "p0_5": {"seq_len": 8192, "num_seqs": args.p05_num_seqs, "epochs": args.p05_epochs},
        },
    )
    summary["base_model_sha"] = base_model_sha
    summary["wall_time_sec"] = round(time.monotonic() - t_start, 3)
    summary["metrics"] = {
        "model_id": CHAT_MODEL_ID,
        "base_model_sha": base_model_sha,
        "full_attention_layers": full_layers,
        "entity_pool_size": len(entity_pool.all_entities),
        "num_pg19_books_loaded": len(corpus.book_tokens),
        "p0_0": p0_0,
        "p0_2_recall_at_c": p0_2,
        "p0_3_block_recall": p0_3,
        "p0_5": p0_5,
        "conclusions": conclusions,
    }
    save_summary_json(out_dir, summary, filename="summary.json")
    print(f"Completed Qwen3.5-4B Chat P0 recheck in {summary['wall_time_sec']}s -> {out_dir}/summary.json")


if __name__ == "__main__":
    main()
