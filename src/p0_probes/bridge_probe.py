"""P0.2 (Recall@C), P0.3 (r=4 vs r=16 block recall), and P0.4 (Shared-Prefix Bridge & Folded-R Probe)."""
from __future__ import annotations

import copy
import math
import random
from dataclasses import dataclass
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PreTrainedTokenizerBase, Qwen3_5ForCausalLM

from src.p0_probes import (
    DEFAULT_N_SINK,
    DEFAULT_R_BLOCK,
    DEFAULT_W_LOCAL,
    apply_partial_rope,
    compute_position_cos_sin,
    legal_remote_block_mask,
    rms_norm_no_param,
    rms_val,
)
from src.p0_probes.haystack import EntityPool, PG19Corpus
from src.p0_probes.vt_final import _extract_qwen35_attn_tensors

_BRIDGE_FEWSHOT_PREFIX = (
    "Example:\n"
    "Fact:The code of Alpha is Beta.\n"
    "Fact:The key of Beta is Gamma.\n"
    "Query: From start Alpha follow code then key:\n"
    "Answer: Gamma\n\n"
)


@dataclass(frozen=True)
class SharedPrefixSample:
    """Three equal-length prompts sharing a bit-identical PG19 + facts document prefix."""

    prefix_ids: list[int]
    ids_2hop: list[int]
    ids_oracle: list[int]
    ids_1hop: list[int]
    span_fact1: tuple[int, int]
    span_fact2: tuple[int, int]
    all_fact_spans: tuple[tuple[int, int], ...]
    target_fact1_idx: int
    target_fact2_idx: int
    e1: str
    e2: str
    e3: str
    fact_prefix_len: int = 5

    @property
    def prefix_len(self) -> int:
        return len(self.prefix_ids)

    @property
    def total_len(self) -> int:
        return len(self.ids_2hop)


def build_shared_prefix_sample(
    tokenizer: PreTrainedTokenizerBase,
    corpus: PG19Corpus,
    entities: Sequence[str],
    target_len: int = 4096,
    num_distractors: int = 30,
    rng: random.Random | None = None,
    n_sink: int = DEFAULT_N_SINK,
    w_local: int = DEFAULT_W_LOCAL,
) -> SharedPrefixSample:
    """Build P_2hop, P_oracle, and P_1hop with bit-identical prefix_ids and equal suffix length."""
    if rng is None:
        rng = random.Random(42)

    needed = 3 + 3 * num_distractors
    if len(entities) < needed:
        raise ValueError(f"Need at least {needed} entities, got {len(entities)}")
    sampled = rng.sample(list(entities), needed)
    e1, e2, e3 = sampled[0], sampled[1], sampled[2]

    # Build 2 target facts + 2 * num_distractors distractor facts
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
    assert fact_prefix_len == key_prefix_len, (
        f"Expected equal fact prefix lengths, got code={fact_prefix_len}, key={key_prefix_len}"
    )
    expected_fact_len = fact_prefix_len + 4
    fact_tok_lists: list[tuple[str, list[int]]] = []
    for tag, text in fact_specs:
        toks = tokenizer.encode(text, add_special_tokens=False)
        assert len(toks) == expected_fact_len, (
            f"Expected fixed {expected_fact_len} tokens per fact, got {len(toks)} for {text!r}"
        )
        fact_tok_lists.append((tag, toks))

    # Build equal-length suffixes (13 tokens each)
    s_2hop = tokenizer.encode(f"Query: From start {e1} follow code then key:\nAnswer:", add_special_tokens=False)
    s_oracle = tokenizer.encode(
        f"Query: From bridge {e2} directly get target key:\nAnswer:", add_special_tokens=False
    )
    s_1hop = tokenizer.encode(
        f"Query: From start {e1} directly get target code:\nAnswer:", add_special_tokens=False
    )
    assert len(s_2hop) == len(s_oracle) == len(s_1hop), (
        f"Suffix lengths must be equal! Got 2hop={len(s_2hop)}, oracle={len(s_oracle)}, 1hop={len(s_1hop)}"
    )
    suffix_len = len(s_2hop)

    header_ids = tokenizer.encode(_BRIDGE_FEWSHOT_PREFIX, add_special_tokens=False)
    newline_tok = tokenizer.encode("\n", add_special_tokens=False)
    prefix_target_len = target_len - suffix_len
    facts_total_toks = sum(len(t) for _, t in fact_tok_lists)

    # Reserve >= w_local + 8 tokens after the last fact (before suffix) so every fact is strictly remote
    tail_guard = max(w_local + 8, 72)
    head_guard = max(len(header_ids), n_sink + 4)
    haystack_budget = prefix_target_len - len(header_ids) - facts_total_toks - len(newline_tok)
    if haystack_budget < len(fact_tok_lists) + tail_guard + 16:
        raise ValueError(
            f"target_len={target_len} too small for {len(fact_tok_lists)} facts + tail_guard={tail_guard}"
        )

    haystack_ids = corpus.sample_slice(haystack_budget, rng)
    distributable = haystack_budget - tail_guard
    n_slots = len(fact_tok_lists)
    cuts = sorted(rng.sample(range(1, distributable), n_slots))
    bounds = [0] + cuts + [distributable]

    prefix_ids: list[int] = list(header_ids)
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

    assert ids_2hop[:prefix_target_len] == ids_oracle[:prefix_target_len] == ids_1hop[:prefix_target_len]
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
def extract_final_token_and_doc_kv(
    model: Qwen3_5ForCausalLM,
    full_layers: Sequence[int],
    input_ids: list[int],
    prefix_len: int,
    extract_k_doc: bool = True,
) -> dict[int, dict[str, torch.Tensor]]:
    """Run a single forward pass and extract final-token states + optional K_doc per full layer."""
    device = next(model.parameters()).device
    inp = torch.tensor([input_ids], dtype=torch.long, device=device)
    captured: dict[int, dict[str, torch.Tensor]] = {}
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
                    # Recompute post-q_norm + 64-dim RoPE q_1 at final token, and K_doc on prefix
                    q_1_last = mod.q_norm(q_tilde_1[:, -1:, :, :])  # [1, 1, 16, 256]
                    cos, sin = position_embeddings
                    # cos, sin have shape [1, seq_len, 64]
                    cos_last = cos[:, -1:, :].unsqueeze(2)  # [1, 1, 1, 64]
                    sin_last = sin[:, -1:, :].unsqueeze(2)
                    q_1_last = apply_partial_rope(q_1_last, cos_last, sin_last).squeeze(0).squeeze(0)  # [16, 256]

                    entry: dict[str, torch.Tensor] = {
                        "u_0": u_0[0, -1, :].detach(),
                        "q_tilde_1": q_tilde_1[0, -1, :, :].detach(),
                        "q_1": q_1_last.detach(),
                        "a_1": a_1[0, -1, :, :].detach(),
                        "cos_final": cos[0, -1, :].detach(),
                        "sin_final": sin[0, -1, :].detach(),
                    }
                    if extract_k_doc:
                        prefix_hs = hidden_states[:, :prefix_len, :]
                        k_raw = mod.k_proj(prefix_hs).view(1, prefix_len, -1, mod.head_dim)
                        k_normed = mod.k_norm(k_raw)  # [1, prefix_len, 4, 256]
                        cos_p = cos[:, :prefix_len, :].unsqueeze(2)
                        sin_p = sin[:, :prefix_len, :].unsqueeze(2)
                        k_doc = apply_partial_rope(k_normed, cos_p, sin_p)
                        # Store as [4, prefix_len, 256]
                        entry["K_doc"] = k_doc.squeeze(0).permute(1, 0, 2).contiguous().detach()

                    captured[l_idx] = entry
                    return o_proj_out, attn_w

                return _wrapped

            attn_mod.forward = _make_hook(attn_mod, layer_idx)

        _ = model(input_ids=inp, use_cache=False)
    finally:
        for layer_idx, orig_fn in originals.items():
            model.model.layers[layer_idx].self_attn.forward = orig_fn

    return captured


def _compute_token_recall_at_c(
    q_1: torch.Tensor,
    k_doc: torch.Tensor,
    span_fact: tuple[int, int],
    total_len: int,
    c_values: Sequence[int],
    n_sink: int = DEFAULT_N_SINK,
    w_local: int = DEFAULT_W_LOCAL,
) -> dict[int, bool]:
    """Compute whether any token in `span_fact` is in GQA-group Top-C remote tokens."""
    # Remote token range: [n_sink, total_len - w_local)
    remote_end = min(k_doc.shape[1], total_len - w_local)
    k_remote = k_doc[:, n_sink:remote_end, :]  # [4, N_rem, 256]
    n_rem = k_remote.shape[1]
    scaling = q_1.shape[-1] ** -0.5
    q_g = q_1.view(4, 4, -1).float()  # [4, 4, 256]
    # [4, 4, N_rem] -> max over 4 heads in group -> [4, N_rem]
    group_scores = torch.matmul(q_g, k_remote.float().transpose(-1, -2)).amax(dim=1) * scaling

    s_rel = span_fact[0] - n_sink
    e_rel = span_fact[1] - n_sink
    out: dict[int, bool] = {}
    for c in c_values:
        k_top = min(c, n_rem)
        if k_top <= 0 or s_rel < 0 or e_rel > n_rem:
            out[c] = False
            continue
        top_idx = torch.topk(group_scores, k=k_top, dim=-1).indices  # [4, k_top]
        hit = bool(((top_idx >= s_rel) & (top_idx < e_rel)).any().item())
        out[c] = hit
    return out


def _compute_block_recall_p0_3(
    q_oracle: torch.Tensor,
    k_doc: torch.Tensor,
    span_fact2: tuple[int, int],
    total_len: int,
    budgets: Sequence[int] = (128, 256, 512),
    n_sink: int = DEFAULT_N_SINK,
    w_local: int = DEFAULT_W_LOCAL,
) -> dict[str, dict[int, bool]]:
    """P0.3: Compare r=4 AvgPool, r=16 AvgPool, and r=4 norm-preserving pooled block recall."""
    remote_end = min(k_doc.shape[1], total_len - w_local)
    q_g = q_oracle.view(4, 4, -1).float()
    scaling = q_oracle.shape[-1] ** -0.5

    def _eval_pool(r_block: int, norm_preserving: bool) -> dict[int, bool]:
        n_blocks = remote_end // r_block
        k_blocks = k_doc[:, : n_blocks * r_block, :].view(4, n_blocks, r_block, -1).float()
        k_avg = k_blocks.mean(dim=2)  # [4, n_blocks, 256]
        if norm_preserving:
            target_norm = k_blocks.norm(dim=-1).mean(dim=-1, keepdim=True)  # [4, n_blocks, 1]
            cur_norm = k_avg.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            k_pool = k_avg * (target_norm / cur_norm)
        else:
            k_pool = k_avg

        q_pos = torch.tensor([total_len - 1], device=k_doc.device, dtype=torch.long)
        c_mask = legal_remote_block_mask(
            q_pos, n_blocks, n_sink=n_sink, w_local=w_local, r_block=r_block
        ).squeeze(0)  # [n_blocks]

        scores = torch.matmul(q_g, k_pool.transpose(-1, -2)).amax(dim=1) * scaling  # [4, n_blocks]
        scores = scores.masked_fill(~c_mask.unsqueeze(0), float("-inf"))

        b_start = span_fact2[0] // r_block
        b_end = (span_fact2[1] - 1) // r_block
        res: dict[int, bool] = {}
        for b_budget in budgets:
            k_sel = min(max(1, b_budget // r_block), int(c_mask.sum().item()))
            if k_sel <= 0:
                res[b_budget] = False
                continue
            top_b = torch.topk(scores, k=k_sel, dim=-1).indices  # [4, k_sel]
            hit = bool(((top_b >= b_start) & (top_b <= b_end)).any().item())
            res[b_budget] = hit
        return res

    return {
        "r4_avg": _eval_pool(4, norm_preserving=False),
        "r16_avg": _eval_pool(16, norm_preserving=False),
        "r4_norm_preserving": _eval_pool(4, norm_preserving=True),
    }


def _extract_fact_candidates(
    k_doc: torch.Tensor,
    all_fact_spans: Sequence[tuple[int, int]],
    total_len: int,
    rng: random.Random,
    fact_prefix_len: int,
    num_haystack_distractors: int = 64,
    n_sink: int = DEFAULT_N_SINK,
    w_local: int = DEFAULT_W_LOCAL,
) -> torch.Tensor:
    """Extract `[4, M_cand, 4, 256]` key windows (facts' `[fact_prefix_len:fact_prefix_len+4]` + haystack 4-tok spans)."""
    windows: list[torch.Tensor] = []
    occupied: set[int] = set()
    for s, e in all_fact_spans:
        # Tokens `[<src>, is, <dst>, .]` occupy offsets [fact_prefix_len : fact_prefix_len + 4]
        windows.append(k_doc[:, s + fact_prefix_len : s + fact_prefix_len + 4, :])
        for p in range(s, e):
            occupied.add(p)

    remote_end = min(k_doc.shape[1], total_len - w_local) - 4
    valid_starts = [
        p for p in range(n_sink, max(n_sink, remote_end))
        if all((p + d) not in occupied for d in range(4))
    ]
    if valid_starts:
        chosen = rng.choices(valid_starts, k=num_haystack_distractors)
        for p in chosen:
            windows.append(k_doc[:, p : p + 4, :])

    # Stack -> [M_cand, 4, 4, 256] -> permute -> [4, M_cand, 4, 256]
    return torch.stack(windows, dim=0).permute(1, 0, 2, 3).contiguous()


class BridgeProbeModule(nn.Module):
    """Lightweight v1.2 Shared Latent Bridge for P0.4 probing."""

    def __init__(
        self,
        rank: int,
        q_norm_module: nn.Module,
        w_q_query: torch.Tensor | None = None,
        mode: str = "free",
        input_mask: str = "both",
    ) -> None:
        """
        Args:
            rank: Bottleneck rank `r`.
            q_norm_module: Frozen pretrained `Qwen3_5RMSNorm` (`head_dim=256`).
            w_q_query: Frozen `[4096, 2560]` query slice of `q_proj.weight` (required if `mode == 'folded_r'`).
            mode: `'free'` (`B_q: r -> 4096`) or `'folded_r'` (`B_q = W_Q^q P`, `P: r -> 2560`).
            input_mask: `'both'`, `'u0_only'` (S-static), or `'a1_only'` (Head-only).
        """
        super().__init__()
        self.rank = rank
        self.mode = mode
        self.input_mask = input_mask
        self.q_norm = copy.deepcopy(q_norm_module).float()
        for p in self.q_norm.parameters():
            p.requires_grad_(False)

        self.A = nn.Linear(6656, rank, bias=False)
        nn.init.normal_(self.A.weight, mean=0.0, std=1.0 / math.sqrt(6656.0))

        if mode == "free":
            self.B_q = nn.Linear(rank, 4096, bias=False)
            nn.init.zeros_(self.B_q.weight)
            self.P = None
        elif mode == "folded_r":
            if w_q_query is None:
                raise ValueError("w_q_query must be provided for mode='folded_r'")
            self.register_buffer("w_q_query", w_q_query.float())
            self.P = nn.Linear(rank, 2560, bias=False)
            nn.init.zeros_(self.P.weight)
            self.B_q = None
        else:
            raise ValueError(f"Unknown bridge mode: {mode}")

        self.lam = nn.Parameter(torch.ones(16))

    def forward(
        self,
        u_0: torch.Tensor,
        q_tilde_1: torch.Tensor,
        a_1: torch.Tensor,
        cos_final: torch.Tensor,
        sin_final: torch.Tensor,
    ) -> torch.Tensor:
        """Compute updated post-q_norm, post-RoPE query `q_2` of shape `[B, 16, 256]`."""
        a_normed = rms_norm_no_param(a_1.float()).flatten(-2)  # [B, 4096]
        u_normed = rms_norm_no_param(u_0.float())  # [B, 2560]

        if self.input_mask == "u0_only":
            a_normed = torch.zeros_like(a_normed)
        elif self.input_mask == "a1_only":
            u_normed = torch.zeros_like(u_normed)
        elif self.input_mask != "both":
            raise ValueError(f"Unknown input_mask: {self.input_mask}")

        x = torch.cat([a_normed, u_normed], dim=-1)  # [B, 6656]
        c = self.A(x)  # [B, r]

        if self.mode == "free":
            assert self.B_q is not None
            delta_q = self.B_q(c).view(-1, 16, 256)
        else:
            assert self.P is not None
            p_out = self.P(c)  # [B, 2560]
            delta_q = F.linear(p_out, self.w_q_query).view(-1, 16, 256)

        qt1_f = q_tilde_1.float()
        qt1_rms = rms_val(qt1_f)  # [B, 16, 1]
        qt2 = self.lam.view(1, 16, 1) * qt1_f + qt1_rms * delta_q

        # Apply frozen pretrained q_norm in FP32 and 64-dim partial RoPE
        q_normed = self.q_norm(qt2.float()).float()
        q_2 = apply_partial_rope(
            q_normed,
            cos_final.float().unsqueeze(1),
            sin_final.float().unsqueeze(1),
        )
        return q_2


def _score_fact_candidates(q: torch.Tensor, k_cand: torch.Tensor) -> torch.Tensor:
    """Compute per-candidate retrieval logits `[B, M_cand]` from `q [B, 16, 256]` and `k_cand [B, 4, M_cand, 4, 256]`."""
    bsz, _, m_cand, n_tok, d_h = k_cand.shape
    q_g = q.view(bsz, 4, 4, d_h).float()  # [B, 4, 4, 256]
    # [B, 4, 4, M_cand * 4]
    k_flat = k_cand.float().view(bsz, 4, m_cand * n_tok, d_h)
    raw = torch.matmul(q_g, k_flat.transpose(-1, -2)) * (d_h ** -0.5)
    raw = raw.view(bsz, 4, 4, m_cand, n_tok).permute(0, 3, 1, 2, 4).reshape(bsz, m_cand, -1)
    # Max dot product across all 16 heads and 4 tokens inside the fact window
    return raw.amax(dim=-1)


def _score_fact_candidates_smooth(q: torch.Tensor, k_cand: torch.Tensor, tau: float = 0.5) -> torch.Tensor:
    """Smooth logsumexp over heads and fact tokens for stable InfoNCE optimization."""
    bsz, _, m_cand, n_tok, d_h = k_cand.shape
    q_g = q.view(bsz, 4, 4, d_h).float()
    k_flat = k_cand.float().view(bsz, 4, m_cand * n_tok, d_h)
    raw = torch.matmul(q_g, k_flat.transpose(-1, -2)) * (d_h ** -0.5)
    raw = raw.view(bsz, 4, 4, m_cand, n_tok).permute(0, 3, 1, 2, 4).reshape(bsz, m_cand, -1)
    return tau * torch.logsumexp(raw / tau, dim=-1)


def _eval_retrieval_acc(logits: torch.Tensor, targets: torch.Tensor) -> tuple[float, float]:
    """Return `(top1_acc, top4_acc)` given `[N, M_cand]` logits and `[N]` target indices."""
    top4 = torch.topk(logits, k=min(4, logits.shape[-1]), dim=-1).indices
    top1_acc = float((top4[:, 0] == targets).float().mean().item())
    top4_acc = float((top4 == targets.unsqueeze(1)).any(dim=1).float().mean().item())
    return top1_acc, top4_acc


def _train_and_eval_bridge_variant(
    train_data: dict[str, torch.Tensor],
    test_data: dict[str, torch.Tensor],
    q_norm_module: nn.Module,
    w_q_query: torch.Tensor,
    rank: int,
    mode: str,
    input_mask: str,
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    seed: int,
) -> dict[str, float]:
    torch.manual_seed(seed)
    bridge = BridgeProbeModule(
        rank=rank,
        q_norm_module=q_norm_module,
        w_q_query=w_q_query,
        mode=mode,
        input_mask=input_mask,
    ).to(device)

    decay_params = [p for p in bridge.parameters() if p.requires_grad and p.ndim >= 2]
    no_decay_params = [p for p in bridge.parameters() if p.requires_grad and p.ndim < 2]
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": 0.01},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=lr,
    )

    n_train = train_data["u_0"].shape[0]
    bridge.train()
    for _ in range(epochs):
        perm = torch.randperm(n_train)
        for s in range(0, n_train, batch_size):
            idx = perm[s : s + batch_size]
            q_2 = bridge(
                u_0=train_data["u_0"][idx].to(device),
                q_tilde_1=train_data["q_tilde_1"][idx].to(device),
                a_1=train_data["a_1"][idx].to(device),
                cos_final=train_data["cos_final"][idx].to(device),
                sin_final=train_data["sin_final"][idx].to(device),
            )
            logits = _score_fact_candidates_smooth(q_2, train_data["k_cand"][idx].to(device))
            loss = F.cross_entropy(logits, train_data["target_idx"][idx].to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

    bridge.eval()
    with torch.no_grad():
        n_test = test_data["u_0"].shape[0]
        test_logits_list: list[torch.Tensor] = []
        for s in range(0, n_test, batch_size):
            e = min(s + batch_size, n_test)
            q_2 = bridge(
                u_0=test_data["u_0"][s:e].to(device),
                q_tilde_1=test_data["q_tilde_1"][s:e].to(device),
                a_1=test_data["a_1"][s:e].to(device),
                cos_final=test_data["cos_final"][s:e].to(device),
                sin_final=test_data["sin_final"][s:e].to(device),
            )
            test_logits_list.append(_score_fact_candidates(q_2, test_data["k_cand"][s:e].to(device)).cpu())
        test_logits = torch.cat(test_logits_list, dim=0)
        top1, top4 = _eval_retrieval_acc(test_logits, test_data["target_idx"].cpu())

    return {"top1_acc": top1, "top4_acc": top4}


def run_p0_234_bridge_suite(
    model: Qwen3_5ForCausalLM,
    tokenizer: PreTrainedTokenizerBase,
    corpus: PG19Corpus,
    entity_pool: EntityPool,
    full_layers: Sequence[int],
    p02_seq_lens: Sequence[int] = (4096, 16384),
    p02_num_samples: int = 32,
    p04_seq_len: int = 4096,
    p04_num_train: int = 400,
    p04_num_test: int = 150,
    p04_epochs: int = 25,
    p04_batch_size: int = 32,
    p04_lr: float = 2e-3,
    c_values: Sequence[int] = (64, 256, 512, 1024, 2048),
    block_budgets: Sequence[int] = (128, 256, 512),
    seed: int = 42,
) -> dict[str, Any]:
    """Run P0.2 (Recall@C), P0.3 (r=4 vs r=16 block recall), and P0.4 (Bridge & Folded-R Probe)."""
    rng = random.Random(seed)
    device = next(model.parameters()).device

    # --- P0.2 & P0.3 across p02_seq_lens ---
    p02_results: dict[str, Any] = {}
    p03_results: dict[str, Any] = {}
    for seq_len in p02_seq_lens:
        layer_r1 = {l: {c: 0 for c in c_values} for l in full_layers}
        layer_r2 = {l: {c: 0 for c in c_values} for l in full_layers}
        layer_r2_oracle = {l: {c: 0 for c in c_values} for l in full_layers}
        layer_p1hop_r1 = {l: {c: 0 for c in c_values} for l in full_layers}
        layer_p1hop_r2 = {l: {c: 0 for c in c_values} for l in full_layers}
        layer_p03 = {
            l: {k: {b: 0 for b in block_budgets} for k in ("r4_avg", "r16_avg", "r4_norm_preserving")}
            for l in full_layers
        }
        for _ in range(p02_num_samples):
            sample = build_shared_prefix_sample(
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

        n_s = max(1, p02_num_samples)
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

    # --- P0.4 Cache Collection (strictly disjoint train_entities vs test_entities) ---
    def _collect_split(entities: Sequence[str], n_samples: int) -> dict[int, dict[str, torch.Tensor]]:
        per_layer_lists: dict[int, dict[str, list[torch.Tensor]]] = {
            l_idx: {
                "u_0": [],
                "q_tilde_1": [],
                "q_1_2hop": [],
                "q_1_oracle": [],
                "a_1": [],
                "cos_final": [],
                "sin_final": [],
                "k_cand": [],
                "target_idx": [],
            }
            for l_idx in full_layers
        }
        for _ in range(n_samples):
            sample = build_shared_prefix_sample(
                tokenizer=tokenizer,
                corpus=corpus,
                entities=entities,
                target_len=p04_seq_len,
                rng=rng,
            )
            ext_2hop = extract_final_token_and_doc_kv(
                model, full_layers, sample.ids_2hop, sample.prefix_len, extract_k_doc=True
            )
            ext_ora = extract_final_token_and_doc_kv(
                model, full_layers, sample.ids_oracle, sample.prefix_len, extract_k_doc=False
            )
            for l_idx in full_layers:
                k_cand = _extract_fact_candidates(
                    ext_2hop[l_idx]["K_doc"],
                    sample.all_fact_spans,
                    sample.total_len,
                    rng,
                    fact_prefix_len=sample.fact_prefix_len,
                )
                d = per_layer_lists[l_idx]
                d["u_0"].append(ext_2hop[l_idx]["u_0"].cpu())
                d["q_tilde_1"].append(ext_2hop[l_idx]["q_tilde_1"].cpu())
                d["q_1_2hop"].append(ext_2hop[l_idx]["q_1"].cpu())
                d["q_1_oracle"].append(ext_ora[l_idx]["q_1"].cpu())
                d["a_1"].append(ext_2hop[l_idx]["a_1"].cpu())
                d["cos_final"].append(ext_2hop[l_idx]["cos_final"].cpu())
                d["sin_final"].append(ext_2hop[l_idx]["sin_final"].cpu())
                d["k_cand"].append(k_cand.cpu())
                d["target_idx"].append(torch.tensor(sample.target_fact2_idx, dtype=torch.long))

        return {
            l_idx: {
                k: torch.stack(v, dim=0) for k, v in d.items()
            }
            for l_idx, d in per_layer_lists.items()
        }

    train_cache = _collect_split(entity_pool.train_entities, p04_num_train)
    test_cache = _collect_split(entity_pool.test_entities, p04_num_test)

    # --- P0.4 Training & Sweeps per layer ---
    variants: list[tuple[str, int, str, str]] = [
        ("free_r32", 32, "free", "both"),
        ("free_r64", 64, "free", "both"),
        ("free_r128", 128, "free", "both"),
        ("free_r256", 256, "free", "both"),
        ("folded_r128", 128, "folded_r", "both"),
        ("s_static_r128", 128, "free", "u0_only"),
        ("head_only_r128", 128, "free", "a1_only"),
    ]

    p04_results: dict[str, Any] = {}
    for l_idx in full_layers:
        tr = train_cache[l_idx]
        te = test_cache[l_idx]

        # Baselines on test set (q_1 under P_2hop and P_oracle)
        with torch.no_grad():
            base_logits = _score_fact_candidates(te["q_1_2hop"].to(device), te["k_cand"].to(device)).cpu()
            ora_logits = _score_fact_candidates(te["q_1_oracle"].to(device), te["k_cand"].to(device)).cpu()
        base_top1, base_top4 = _eval_retrieval_acc(base_logits, te["target_idx"])
        ora_top1, ora_top4 = _eval_retrieval_acc(ora_logits, te["target_idx"])

        attn_mod = model.model.layers[l_idx].self_attn
        # Extract W_Q^q [4096, 2560] from interleaved q_proj [8192, 2560]
        w_q_query = (
            attn_mod.q_proj.weight.detach()
            .view(16, 512, 2560)[:, :256, :]
            .reshape(4096, 2560)
            .contiguous()
        )

        layer_out: dict[str, Any] = {
            "baseline_q1": {"top1_acc": base_top1, "top4_acc": base_top4},
            "oracle_q1": {"top1_acc": ora_top1, "top4_acc": ora_top4},
            "variants": {},
        }
        denom_top1 = max(1e-4, ora_top1 - base_top1)
        denom_top4 = max(1e-4, ora_top4 - base_top4)

        for v_name, rank, mode, in_mask in variants:
            metrics = _train_and_eval_bridge_variant(
                train_data=tr,
                test_data=te,
                q_norm_module=copy.deepcopy(attn_mod.q_norm).float(),
                w_q_query=w_q_query,
                rank=rank,
                mode=mode,
                input_mask=in_mask,
                epochs=p04_epochs,
                batch_size=p04_batch_size,
                lr=p04_lr,
                device=device,
                seed=seed + l_idx,
            )
            metrics["rescue_rate_top1"] = (metrics["top1_acc"] - base_top1) / denom_top1
            metrics["rescue_rate_top4"] = (metrics["top4_acc"] - base_top4) / denom_top4
            layer_out["variants"][v_name] = metrics

        p04_results[str(l_idx)] = layer_out

    return {
        "p0_2_recall_at_c": p02_results,
        "p0_3_block_recall": p03_results,
        "p0_4_bridge_probe": {
            "seq_len": p04_seq_len,
            "num_train": p04_num_train,
            "num_test": p04_num_test,
            "epochs": p04_epochs,
            "layers": p04_results,
        },
    }


__all__ = [
    "SharedPrefixSample",
    "BridgeProbeModule",
    "build_shared_prefix_sample",
    "extract_final_token_and_doc_kv",
    "run_p0_234_bridge_suite",
]
