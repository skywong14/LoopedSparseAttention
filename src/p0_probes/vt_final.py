"""P0.0 (layer RMS norms) and P0.1 (leak-free VT-final dense vs One-Shot GQA Top-B sparse)."""
from __future__ import annotations

import math
import random
import re
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator, Sequence

import torch
from transformers import PreTrainedTokenizerBase, Qwen3_5ForCausalLM
from transformers.models.qwen3_5.modeling_qwen3_5 import ALL_ATTENTION_FUNCTIONS, apply_rotary_pos_emb

from src.p0_probes import (
    DEFAULT_N_SINK,
    DEFAULT_R_BLOCK,
    DEFAULT_W_LOCAL,
    legal_remote_block_mask,
    rms_val,
)
from src.p0_probes.haystack import PG19Corpus

_FIVE_DIGIT_WORD_RE = re.compile(r"\b(\d{5})\b")
_FIVE_DIGIT_ANY_RE = re.compile(r"(\d{5})")

_VT_FEWSHOT_HEADER = (
    "Example 1:\n"
    "EX_A0 = 19283\n"
    "EX_A1 = EX_A0\n"
    "Question: What is the 5-digit value assigned to EX_A1? Output only the 5 digits.\n"
    "Answer: 19283\n\n"
    "Example 2:\n"
    "EX_B0 = 40572\n"
    "EX_B1 = EX_B0\n"
    "Question: What is the 5-digit value assigned to EX_B1? Output only the 5 digits.\n"
    "Answer: 40572\n\n"
)


class _RunningStats:
    """Welford online accumulator for mean and standard deviation across tensor batches."""

    def __init__(self) -> None:
        self.count: int = 0
        self.mean: float = 0.0
        self.m2: float = 0.0

    def update(self, values: torch.Tensor) -> None:
        flat = values.detach().float().reshape(-1)
        n = int(flat.numel())
        if n == 0:
            return
        batch_mean = float(flat.mean().item())
        batch_var = float(flat.var(unbiased=False).item())
        if self.count == 0:
            self.count = n
            self.mean = batch_mean
            self.m2 = batch_var * n
            return
        total = self.count + n
        delta = batch_mean - self.mean
        self.mean = self.mean + delta * (n / total)
        self.m2 = self.m2 + batch_var * n + (delta * delta) * (self.count * n / total)
        self.count = total

    def summary(self) -> dict[str, float]:
        std = math.sqrt(max(0.0, self.m2 / self.count)) if self.count > 0 else 0.0
        return {"mean": self.mean, "std": std, "count": float(self.count)}


def _extract_qwen35_attn_tensors(
    attn_mod: torch.nn.Module,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None,
    past_key_values: Any = None,
    **kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run Qwen3_5Attention steps explicitly, returning intermediate tensors alongside output.

    Returns:
        `(attn_out_proj, u_0, q_tilde_1, z_1, a_1_ungated, gate_sigmoid, attn_weights)`
    """
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, attn_mod.head_dim)

    q_proj_out = attn_mod.q_proj(hidden_states)
    q_tilde_1, z_1 = torch.chunk(
        q_proj_out.view(*input_shape, -1, attn_mod.head_dim * 2), 2, dim=-1
    )
    gate_flat = z_1.reshape(*input_shape, -1)
    gate_sigmoid = torch.sigmoid(z_1)

    query_states = attn_mod.q_norm(q_tilde_1.view(hidden_shape)).transpose(1, 2)
    key_states = attn_mod.k_norm(attn_mod.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    value_states = attn_mod.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

    cos, sin = position_embeddings
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

    if past_key_values is not None:
        key_states, value_states = past_key_values.update(key_states, value_states, attn_mod.layer_idx)

    attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
        attn_mod.config._attn_implementation, None
    )
    if attention_interface is None:
        raise RuntimeError(f"Unsupported attn implementation: {attn_mod.config._attn_implementation}")

    a_1_raw, attn_weights = attention_interface(
        attn_mod,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=0.0 if not attn_mod.training else attn_mod.attention_dropout,
        scaling=attn_mod.scaling,
        **kwargs,
    )
    a_1_ungated = a_1_raw.reshape(*input_shape, -1, attn_mod.head_dim)
    gated = a_1_raw.reshape(*input_shape, -1).contiguous() * torch.sigmoid(gate_flat)
    o_proj_out = attn_mod.o_proj(gated)
    return o_proj_out, hidden_states, q_tilde_1, z_1, a_1_ungated, gate_sigmoid, attn_weights


@torch.no_grad()
def run_p0_0_layer_norms(
    model: Qwen3_5ForCausalLM,
    corpus: PG19Corpus,
    full_layers: Sequence[int],
    seq_len: int = 4096,
    num_seqs: int = 4,
    seed: int = 42,
) -> dict[str, Any]:
    """P0.0: Measure mean/std RMS norms of u_0, q_tilde_1, a_1, gate, and o_proj(gate*a_1)."""
    rng = random.Random(seed)
    device = next(model.parameters()).device
    metrics_names = ("u_0", "q_tilde_1", "a_1", "gate", "o_proj_out")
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
                    layer_stats = stats[l_idx]
                    layer_stats["u_0"].update(rms_val(u_0))
                    layer_stats["q_tilde_1"].update(rms_val(q_tilde_1))
                    layer_stats["a_1"].update(rms_val(a_1))
                    layer_stats["gate"].update(rms_val(gate_sig))
                    layer_stats["o_proj_out"].update(rms_val(o_proj_out))
                    return o_proj_out, attn_w

                return _wrapped_forward

            attn_mod.forward = _make_wrapped(attn_mod, layer_idx)

        for _ in range(num_seqs):
            toks = corpus.sample_slice(seq_len, rng)
            input_ids = torch.tensor([toks], dtype=torch.long, device=device)
            _ = model(input_ids=input_ids, use_cache=False)
    finally:
        for layer_idx, orig_fn in originals.items():
            model.model.layers[layer_idx].self_attn.forward = orig_fn

    return {
        "seq_len": seq_len,
        "num_seqs": num_seqs,
        "layers": {
            str(l_idx): {name: stats[l_idx][name].summary() for name in metrics_names}
            for l_idx in full_layers
        },
    }


def _one_shot_gqa_top_b_attention(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    scaling: float,
    budget_b: int,
    n_sink: int = DEFAULT_N_SINK,
    w_local: int = DEFAULT_W_LOCAL,
    r_block: int = DEFAULT_R_BLOCK,
    q_chunk_size: int = 128,
) -> torch.Tensor:
    """Exact GQA-group Top-B sparse attention with sink + local window + block-aligned C(i).

    Args:
        query_states: `[B, H_q, q_len, d_h]`
        key_states: `[B, H_kv, kv_len, d_h]`
        value_states: `[B, H_kv, kv_len, d_h]`
    Returns:
        `attn_output` of shape `[B, q_len, H_q, d_h]` (ungated pre-o_proj).
    """
    bsz, n_q_heads, q_len, head_dim = query_states.shape
    _, n_kv_heads, kv_len, _ = key_states.shape
    n_rep = n_q_heads // n_kv_heads
    device = query_states.device

    sink_end = min(math.ceil(n_sink / r_block) * r_block, kv_len)
    k_pos = torch.arange(kv_len, device=device, dtype=torch.long)
    sink_mask = k_pos.unsqueeze(0) < sink_end  # [1, kv_len]

    out_chunks: list[torch.Tensor] = []
    q_reshaped = query_states.view(bsz, n_kv_heads, n_rep, q_len, head_dim)
    k_exp = key_states.unsqueeze(2)  # [B, H_kv, 1, kv_len, d_h]
    v_exp = value_states.unsqueeze(2)  # [B, H_kv, 1, kv_len, d_h]
    k_f = k_exp.float()

    for q_s in range(0, q_len, q_chunk_size):
        q_e = min(q_s + q_chunk_size, q_len)
        q_c = q_e - q_s
        kv_sub = (kv_len - q_len) + q_e
        q_chunk = q_reshaped[:, :, :, q_s:q_e, :]  # [B, H_kv, G, q_c, d_h]

        # Compute exact causal logits in FP32 for numerical stability, sliced to causal key prefix
        logits = torch.matmul(q_chunk.float(), k_f[..., :kv_sub, :].transpose(-1, -2)) * scaling
        q_pos = (kv_len - q_len) + torch.arange(q_s, q_e, device=device, dtype=torch.long)
        k_pos_sub = k_pos[:kv_sub]
        causal_ok = k_pos_sub.unsqueeze(0) <= q_pos.unsqueeze(1)  # [q_c, kv_sub]
        causal_logits = logits.masked_fill(~causal_ok[None, None, None, :, :], float("-inf"))
        probs = torch.softmax(causal_logits, dim=-1)  # [B, H_kv, G, q_c, kv_sub]

        # Fixed mandatory set F(i) = S_sink U W_local(i), block-aligned so F(i) U Expand(C(i)) == {0..i}
        raw_local_start = torch.clamp(q_pos - w_local + 1, min=sink_end)
        local_start = (raw_local_start // r_block) * r_block
        local_mask = (k_pos_sub.unsqueeze(0) >= local_start.unsqueeze(1)) & causal_ok
        fixed_mask = (sink_mask[:, :kv_sub] | local_mask) & causal_ok  # [q_c, kv_sub]
        keep_mask = fixed_mask[None, None, :, :].expand(bsz, n_kv_heads, q_c, kv_sub).clone()

        n_blocks_sub = kv_sub // r_block
        k_sel_sub = min(budget_b // r_block, n_blocks_sub)
        if n_blocks_sub > 0 and k_sel_sub > 0:
            # Exact GQA-group block score = sum of attention mass over heads in group g and block r_block
            g_probs = probs.sum(dim=2)  # [B, H_kv, q_c, kv_sub]
            blk_scores = g_probs[..., : n_blocks_sub * r_block].view(
                bsz, n_kv_heads, q_c, n_blocks_sub, r_block
            ).sum(dim=-1)
            c_mask = legal_remote_block_mask(
                q_pos, n_blocks_sub, n_sink=n_sink, w_local=w_local, r_block=r_block
            )  # [q_c, n_blocks_sub]
            blk_scores_masked = blk_scores.masked_fill(~c_mask[None, None, :, :], float("-inf"))
            _, top_idx = torch.topk(blk_scores_masked, k=k_sel_sub, dim=-1)
            sel_blk = torch.zeros((bsz, n_kv_heads, q_c, n_blocks_sub), dtype=torch.bool, device=device)
            sel_blk.scatter_(-1, top_idx, True)
            sel_blk = sel_blk & c_mask[None, None, :, :]
            remote_tok = sel_blk.unsqueeze(-1).expand(bsz, n_kv_heads, q_c, n_blocks_sub, r_block).reshape(
                bsz, n_kv_heads, q_c, n_blocks_sub * r_block
            )
            keep_mask[..., : n_blocks_sub * r_block] |= remote_tok

        sparse_logits = logits.masked_fill(~keep_mask.unsqueeze(2), float("-inf"))
        sparse_weights = torch.softmax(sparse_logits, dim=-1).to(value_states.dtype)
        out_c = torch.matmul(sparse_weights, v_exp[..., :kv_sub, :])  # [B, H_kv, G, q_c, d_h]
        out_c = out_c.reshape(bsz, n_q_heads, q_c, head_dim).transpose(1, 2)  # [B, q_c, H_q, d_h]
        out_chunks.append(out_c)

    return torch.cat(out_chunks, dim=1)


@contextmanager
def patch_one_shot_gqa_sparse(
    model: Qwen3_5ForCausalLM,
    full_layers: Sequence[int],
    budget_b: int | None,
    n_sink: int = DEFAULT_N_SINK,
    w_local: int = DEFAULT_W_LOCAL,
    r_block: int = DEFAULT_R_BLOCK,
    q_chunk_size: int = 128,
) -> Iterator[None]:
    """Temporarily replace `self_attn.forward` on `full_layers` with One-Shot GQA Top-B Sparse."""
    if budget_b is None:
        yield
        return

    originals: dict[int, Any] = {}
    try:
        for layer_idx in full_layers:
            attn_mod = model.model.layers[layer_idx].self_attn
            originals[layer_idx] = attn_mod.forward

            def _make_sparse(mod: torch.nn.Module) -> Any:
                def _sparse_forward(
                    hidden_states: torch.Tensor,
                    position_embeddings: tuple[torch.Tensor, torch.Tensor],
                    attention_mask: torch.Tensor | None,
                    past_key_values: Any = None,
                    **kwargs: Any,
                ) -> tuple[torch.Tensor, None]:
                    input_shape = hidden_states.shape[:-1]
                    hidden_shape = (*input_shape, -1, mod.head_dim)
                    q_tilde_1, gate = torch.chunk(
                        mod.q_proj(hidden_states).view(*input_shape, -1, mod.head_dim * 2), 2, dim=-1
                    )
                    gate = gate.reshape(*input_shape, -1)
                    query_states = mod.q_norm(q_tilde_1.view(hidden_shape)).transpose(1, 2)
                    key_states = mod.k_norm(mod.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
                    value_states = mod.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

                    cos, sin = position_embeddings
                    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
                    if past_key_values is not None:
                        key_states, value_states = past_key_values.update(
                            key_states, value_states, mod.layer_idx
                        )

                    attn_out = _one_shot_gqa_top_b_attention(
                        query_states=query_states,
                        key_states=key_states,
                        value_states=value_states,
                        scaling=mod.scaling,
                        budget_b=budget_b,
                        n_sink=n_sink,
                        w_local=w_local,
                        r_block=r_block,
                        q_chunk_size=q_chunk_size,
                    )
                    attn_out = attn_out.reshape(*input_shape, -1).contiguous()
                    attn_out = attn_out * torch.sigmoid(gate)
                    attn_out = mod.o_proj(attn_out)
                    return attn_out, None

                return _sparse_forward

            attn_mod.forward = _make_sparse(attn_mod)
        yield
    finally:
        for layer_idx, orig_fn in originals.items():
            model.model.layers[layer_idx].self_attn.forward = orig_fn


@dataclass(frozen=True)
class VTFinalSample:
    """Single leak-free VT-final prompt and ground-truth 5-digit target."""

    input_ids: list[int]
    target_code: str
    target_var: str
    seq_len: int
    num_chains: int
    num_hops: int


def build_vt_final_sample(
    tokenizer: PreTrainedTokenizerBase,
    corpus: PG19Corpus,
    seq_len: int,
    num_chains: int,
    num_hops: int,
    rng: random.Random,
    w_local: int = DEFAULT_W_LOCAL,
) -> VTFinalSample:
    """Build a shuffled, non-overlapping VT-final prompt embedded in a PG19 haystack."""
    header_ids = tokenizer.encode(_VT_FEWSHOT_HEADER, add_special_tokens=False)

    statements: list[str] = []
    chain_targets: list[tuple[str, str]] = []
    used_codes: set[str] = {"19283", "40572"}
    for c in range(num_chains):
        while True:
            code = f"{rng.randint(10000, 99999)}"
            if code not in used_codes:
                used_codes.add(code)
                break
        statements.append(f"\nVAR_r{c}_0 = {code}\n")
        for j in range(1, num_hops + 1):
            statements.append(f"\nVAR_r{c}_{j} = VAR_r{c}_{j - 1}\n")
        chain_targets.append((f"VAR_r{c}_{num_hops}", code))

    # Randomly shuffle statements along the document to eliminate monotonic ordering bias
    rng.shuffle(statements)
    stmt_token_lists = [tokenizer.encode(s, add_special_tokens=False) for s in statements]

    target_var, target_code = rng.choice(chain_targets)
    suffix_str = (
        f"\nQuestion: What is the 5-digit value assigned to {target_var}? "
        "Output only the 5 digits.\nAnswer:"
    )
    suffix_ids = tokenizer.encode(suffix_str, add_special_tokens=False)

    fixed_tokens = len(header_ids) + sum(len(x) for x in stmt_token_lists) + len(suffix_ids)
    # Leave room for sink header + suffix + local window isolation
    haystack_budget = seq_len - fixed_tokens
    if haystack_budget < len(stmt_token_lists) + w_local + 16:
        raise ValueError(
            f"seq_len={seq_len} too small for M={num_chains}, k={num_hops} "
            f"(fixed_tokens={fixed_tokens})"
        )

    haystack_ids = corpus.sample_slice(haystack_budget, rng)
    # Partition haystack into (num_stmts + 1) positive-length segments, reserving >= w_local at end
    tail_pad = max(w_local + 8, haystack_budget // (len(stmt_token_lists) + 2))
    tail_pad = min(tail_pad, haystack_budget - len(stmt_token_lists) - 8)
    distributable = haystack_budget - tail_pad
    n_slots = len(stmt_token_lists)
    cuts = sorted(rng.sample(range(1, distributable), n_slots)) if n_slots > 0 else []
    bounds = [0] + cuts + [distributable]

    assembled: list[int] = list(header_ids)
    for idx, stmt_toks in enumerate(stmt_token_lists):
        assembled.extend(haystack_ids[bounds[idx] : bounds[idx + 1]])
        assembled.extend(stmt_toks)
    assembled.extend(haystack_ids[bounds[n_slots] : haystack_budget])
    assembled.extend(suffix_ids)

    assert len(assembled) == seq_len, f"Expected length {seq_len}, got {len(assembled)}"
    return VTFinalSample(
        input_ids=assembled,
        target_code=target_code,
        target_var=target_var,
        seq_len=seq_len,
        num_chains=num_chains,
        num_hops=num_hops,
    )


def _extract_five_digits(text: str) -> str | None:
    m = _FIVE_DIGIT_WORD_RE.search(text)
    if m:
        return m.group(1)
    m2 = _FIVE_DIGIT_ANY_RE.search(text)
    return m2.group(1) if m2 else None


@torch.no_grad()
def run_p0_1_vt_final(
    model: Qwen3_5ForCausalLM,
    tokenizer: PreTrainedTokenizerBase,
    corpus: PG19Corpus,
    full_layers: Sequence[int],
    seq_lens: Sequence[int] = (4096, 16384, 32768),
    num_chains_list: Sequence[int] = (1, 8),
    num_hops_list: Sequence[int] = (1, 2, 3, 4, 6),
    sparse_budgets: Sequence[int] = (256, 1024, 2048),
    samples_per_cell: int = 8,
    seed: int = 42,
) -> dict[str, Any]:
    """P0.1: Evaluate Native Dense and One-Shot GQA-Group Top-B Sparse on VT-final."""
    rng = random.Random(seed)
    device = next(model.parameters()).device
    modes: list[tuple[str, int | None]] = [("dense", None)] + [
        (f"sparse_topB_{b}", b) for b in sparse_budgets
    ]

    results: dict[str, Any] = {}
    for seq_len in seq_lens:
        for num_chains in num_chains_list:
            for num_hops in num_hops_list:
                # Skip impossible cells cleanly if smoke test uses tiny seq_len
                samples: list[VTFinalSample] = []
                skipped_reason: str | None = None
                for _ in range(samples_per_cell):
                    try:
                        samples.append(
                            build_vt_final_sample(
                                tokenizer=tokenizer,
                                corpus=corpus,
                                seq_len=seq_len,
                                num_chains=num_chains,
                                num_hops=num_hops,
                                rng=rng,
                            )
                        )
                    except ValueError as exc:
                        skipped_reason = str(exc)
                        break

                if skipped_reason is not None:
                    continue

                cell_key = f"N{seq_len}_M{num_chains}_k{num_hops}"
                cell_res: dict[str, Any] = {}
                for mode_name, budget_b in modes:
                    correct = 0
                    outputs_sample: list[dict[str, str]] = []
                    with patch_one_shot_gqa_sparse(
                        model=model,
                        full_layers=full_layers,
                        budget_b=budget_b,
                    ):
                        for sample in samples:
                            inp = torch.tensor([sample.input_ids], dtype=torch.long, device=device)
                            attn_mask = torch.ones_like(inp)
                            gen_ids = model.generate(
                                input_ids=inp,
                                attention_mask=attn_mask,
                                max_new_tokens=8,
                                do_sample=False,
                                pad_token_id=tokenizer.eos_token_id,
                            )
                            pred_text = tokenizer.decode(
                                gen_ids[0, len(sample.input_ids) :],
                                skip_special_tokens=True,
                            )
                            pred_code = _extract_five_digits(pred_text)
                            is_ok = pred_code == sample.target_code
                            correct += int(is_ok)
                            if len(outputs_sample) < 2:
                                outputs_sample.append(
                                    {
                                        "target": sample.target_code,
                                        "pred": pred_code or "",
                                        "raw": pred_text,
                                    }
                                )
                    cell_res[mode_name] = {
                        "accuracy": correct / max(1, len(samples)),
                        "correct": correct,
                        "total": len(samples),
                        "examples": outputs_sample,
                    }
                results[cell_key] = cell_res

    return {
        "seq_lens": list(seq_lens),
        "num_chains_list": list(num_chains_list),
        "num_hops_list": list(num_hops_list),
        "sparse_budgets": list(sparse_budgets),
        "samples_per_cell": samples_per_cell,
        "cells": results,
    }


__all__ = [
    "VTFinalSample",
    "build_vt_final_sample",
    "patch_one_shot_gqa_sparse",
    "run_p0_0_layer_norms",
    "run_p0_1_vt_final",
]
