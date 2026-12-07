"""Core v1.2-prog Partitioned-Softmax LSE-Merge LoopAttention operator.

Implements the exact v1.2-prog LoopAttention specification (`agent_notes/01_method_spec.md`)
aligned with Qwen3.5-4B (`transformers==5.9.0`) attention mechanics:
- Head-interleaved `q_proj` split `(q_tilde_1, z_1)`
- Zero-centered `ZeroCenteredRMSNorm` matching `Qwen3_5RMSNorm`
- 64-dim Partial MRoPE (`apply_partial_rope_single`)
- Gap-free & overlap-free block partition `{0..i} = F(i) U Expand(C(i))`
- Strict causal `prob_max` scoring + memory-safe chunked BF16-input / FP32-accumulate online LSE scorer
- Disjoint multi-round sparse attention with pure progressive LSE merge (`gamma_h == 0`, `T >= 2`)
- Optional `folded_r` reparameterization (`B_q = W_Qq @ P`) with `.export_folded_bq()`
- Surgical ablations (`locked_index`, `parallel_2g`, true parameter-saving `head_only`)
- Efficient suffix-only `keep_mask` asymmetric execution (`False` -> `One-shot Top-B_total`, `True` -> `T >= 2`)
- `BlockIndexer` with query `unit_rms_norm`, positive dual temperatures `(tau_1, tau_ge2)`,
  `enable_indexer_grad` switch, and `past_len > 0` support
- Functional prefix-forking KV/indexer hooks (`prefix_kv`, `prefix_k_blocks_I`, `return_prefix_state`)
- `int32` block index safety for `num_blocks >= 65535` (`N_k >= 256K`)
"""
from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass
from typing import Any, Literal, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


ModeType = Literal["dense", "one_shot_sparse", "disjoint_loop_sparse"]
RouterType = Literal["exact_qk", "indexer"]
ExactQKAggType = Literal["max", "mean", "prob_max"]
AblationType = Literal["none", "locked_index", "parallel_2g", "head_only"]
BridgeInputType = Literal["acc", "remote_only"]

# 65535 is reserved as an invalid-entry sentinel for uint16; >= 65535 blocks (e.g. N_k >= 256K at r=4)
# MUST use int32 to prevent uint16 overflow/wraparound.
UINT16_MAX_BLOCK_COUNT = 65535
INT32_MIN_SEQ_LEN_K = 262_144


def select_block_index_dtype(num_blocks: int, seq_len_k: int | None = None) -> torch.dtype:
    """Select compact block index dtype (`uint16` below 65535 blocks / 256K; mandatory `int32` at/above)."""
    if num_blocks < 0:
        raise ValueError(f"num_blocks must be non-negative, got {num_blocks}")
    if seq_len_k is not None and seq_len_k < 0:
        raise ValueError(f"seq_len_k must be non-negative, got {seq_len_k}")
    if num_blocks >= UINT16_MAX_BLOCK_COUNT or (seq_len_k is not None and seq_len_k >= INT32_MIN_SEQ_LEN_K):
        return torch.int32
    return torch.uint16


def pack_block_indices(
    block_indices: torch.Tensor,
    num_blocks: int,
    seq_len_k: int | None = None,
    valid_mask: torch.Tensor | None = None,
    prefer_int32: bool = False,
) -> torch.Tensor:
    """Pack block selection indices into `int32` (default/mandatory at >=65535 blocks or >=256K) or `uint16`.

    Invalid entries (where `valid_mask == False`) are stored as `-1` (`int32`) or `65535` (`uint16`).
    """
    target_dtype = torch.int32 if prefer_int32 else select_block_index_dtype(num_blocks, seq_len_k=seq_len_k)
    idx_i64 = block_indices.to(torch.int64)
    if valid_mask is not None:
        valid_b = valid_mask.to(device=idx_i64.device, dtype=torch.bool)
        if valid_b.any():
            max_valid = int(idx_i64[valid_b].max().item())
            min_valid = int(idx_i64[valid_b].min().item())
            if min_valid < 0 or max_valid >= num_blocks:
                raise ValueError(f"Valid block index out of range [0, {num_blocks}): [{min_valid}, {max_valid}]")
            if target_dtype == torch.uint16 and max_valid >= UINT16_MAX_BLOCK_COUNT:
                raise OverflowError(
                    f"Block index {max_valid} overflows uint16 sentinel limit {UINT16_MAX_BLOCK_COUNT}"
                )
        sentinel = -1 if target_dtype == torch.int32 else UINT16_MAX_BLOCK_COUNT
        idx_i64 = torch.where(valid_b, idx_i64, torch.full_like(idx_i64, sentinel))
    elif idx_i64.numel() > 0:
        max_idx = int(idx_i64.max().item())
        min_idx = int(idx_i64.min().item())
        if target_dtype == torch.uint16 and (min_idx < 0 or max_idx >= UINT16_MAX_BLOCK_COUNT):
            raise OverflowError(
                f"Block index range [{min_idx}, {max_idx}] exceeds uint16 limit [0, {UINT16_MAX_BLOCK_COUNT})"
            )
    return idx_i64.to(target_dtype)


def block_indices_to_mask(
    indices: torch.Tensor,
    valid_mask: torch.Tensor,
    num_blocks: int,
) -> torch.Tensor:
    """Reconstruct a `[..., num_blocks]` BoolTensor mask from packed `int32`/`uint16` block indices."""
    out_shape = (*indices.shape[:-1], num_blocks + 1)
    buf = torch.zeros(out_shape, device=indices.device, dtype=torch.bool)
    valid_b = valid_mask.to(device=indices.device, dtype=torch.bool)
    safe_idx = torch.where(
        valid_b,
        indices.to(torch.int64),
        torch.full_like(indices, num_blocks, dtype=torch.int64),
    )
    buf.scatter_(-1, safe_idx, valid_b)
    return buf[..., :num_blocks]


class ZeroCenteredRMSNorm(nn.Module):
    """Zero-centered RMSNorm matching `Qwen3_5RMSNorm` bit-for-bit."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = self._norm(x.float())
        output = output * (1.0 + self.weight.float())
        return output.type_as(x)

    def extra_repr(self) -> str:
        return f"{tuple(self.weight.shape)}, eps={self.eps}"


def unit_rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Parameter-free RMS normalization along the last dimension."""
    return (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotates half the hidden dims of the input."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_partial_rope_single(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int = 1,
) -> torch.Tensor:
    """Apply Partial RoPE to a single tensor `[B, H, N, d_h]` (or `[B, N, H, d_h]` with `unsqueeze_dim=2`).

    Args:
        x: Query or key tensor with last dim `d_h >= rotary_dim`.
        cos: Cosine table of shape `[B, N, rotary_dim]`.
        sin: Sine table of shape `[B, N, rotary_dim]`.
        unsqueeze_dim: Dimension along which to unsqueeze `cos`/`sin` for head broadcasting.
    """
    rotary_dim = cos.shape[-1]
    x_rot, x_pass = x[..., :rotary_dim], x[..., rotary_dim:]
    cos_u = cos.unsqueeze(unsqueeze_dim).to(x.dtype)
    sin_u = sin.unsqueeze(unsqueeze_dim).to(x.dtype)
    x_embed = (x_rot * cos_u) + (rotate_half(x_rot) * sin_u)
    return torch.cat((x_embed, x_pass), dim=-1)


def _validate_partition_params(r_block: int, n_sink: int, w_local: int) -> None:
    if r_block <= 0:
        raise ValueError(f"r_block must be positive, got {r_block}")
    if n_sink < 0:
        raise ValueError(f"n_sink must be non-negative, got {n_sink}")
    if w_local <= 0:
        raise ValueError(f"w_local must be positive, got {w_local}")


def _resolve_q_positions(
    seq_len_q: int,
    seq_len_k: int,
    device: torch.device | None,
    past_len: int | None = None,
    q_positions: torch.Tensor | None = None,
) -> torch.Tensor:
    """Resolve logical query positions `[N_q]` or `[B, N_q]` as `torch.long`."""
    if q_positions is not None:
        if q_positions.ndim not in (1, 2):
            raise ValueError(f"q_positions must be 1D or 2D, got ndim={q_positions.ndim}")
        if q_positions.shape[-1] != seq_len_q:
            raise ValueError(
                f"q_positions last dim ({q_positions.shape[-1]}) must match seq_len_q ({seq_len_q})"
            )
        return q_positions.to(device=device, dtype=torch.long)

    if past_len is None:
        if seq_len_k < seq_len_q:
            raise ValueError(f"seq_len_k ({seq_len_k}) must be >= seq_len_q ({seq_len_q})")
        past_len = seq_len_k - seq_len_q
    if past_len < 0:
        raise ValueError(f"past_len must be non-negative, got {past_len}")
    return past_len + torch.arange(seq_len_q, device=device, dtype=torch.long)


def build_partition_masks(
    seq_len_q: int,
    r_block: int,
    n_sink: int,
    w_local: int,
    seq_len_k: int | None = None,
    device: torch.device | None = None,
    past_len: int | None = None,
    q_positions: torch.Tensor | None = None,
    pad_left: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Construct exact gap-free and overlap-free `{0..i} = F(i) U Expand(C(i))` masks.

    When `pad_left` (`[B]` long) has any positive left-padding offset, builds per-row `[B, N_q, N_k]`
    and `[B, N_q, num_blocks]` masks protecting real initial sinks `[pad_b, pad_b + n_sink)` and
    maintaining exact disjointness with physical `r_block`-aligned candidate blocks.

    Returns:
        fixed_token_mask: BoolTensor of shape `[seq_len_q, seq_len_k]` (or `[B, seq_len_q, seq_len_k]`
            when 2D `q_positions` or non-zero `pad_left` is passed), True iff token `j in F(i)`.
        cand_block_mask: BoolTensor of shape `[seq_len_q, num_blocks]` (or `[B, seq_len_q, num_blocks]`),
            True iff block `b in C(i)`.
    """
    _validate_partition_params(r_block, n_sink, w_local)
    if seq_len_k is None:
        seq_len_k = seq_len_q

    q_pos = _resolve_q_positions(
        seq_len_q=seq_len_q,
        seq_len_k=seq_len_k,
        device=device,
        past_len=past_len,
        q_positions=q_positions,
    )
    sink_blocks = math.ceil(n_sink / r_block)
    sink_end = sink_blocks * r_block
    num_blocks = math.ceil(seq_len_k / r_block)

    k_pos = torch.arange(seq_len_k, device=device, dtype=torch.long)
    block_idx = torch.arange(num_blocks, device=device, dtype=torch.long)

    if pad_left is not None and bool((pad_left > 0).any().item()):
        p_b = pad_left.to(device=device, dtype=torch.long).view(-1, 1)  # [B, 1]
        cand_start_blk = (p_b + sink_end + r_block - 1) // r_block  # [B, 1]
        cand_start_tok = cand_start_blk * r_block  # [B, 1]
        q_2d = q_pos.unsqueeze(0).expand(p_b.shape[0], -1) if q_pos.ndim == 1 else q_pos  # [B, N_q]
        raw_local_start = torch.maximum(q_2d - w_local + 1, cand_start_tok)
        local_start = (raw_local_start // r_block) * r_block  # [B, N_q]
        local_start_block = local_start // r_block  # [B, N_q]

        k_3d = k_pos.view(1, 1, seq_len_k)
        b_3d = block_idx.view(1, 1, num_blocks)
        fixed_token_mask = (
            (k_3d >= p_b.unsqueeze(-1))
            & ((k_3d < cand_start_tok.unsqueeze(-1)) | (k_3d >= local_start.unsqueeze(-1)))
            & (k_3d <= q_2d.unsqueeze(-1))
        )
        cand_block_mask = (b_3d >= cand_start_blk.unsqueeze(-1)) & (b_3d < local_start_block.unsqueeze(-1))
        return fixed_token_mask, cand_block_mask

    raw_local_start = torch.clamp(q_pos - w_local + 1, min=sink_end)
    local_start = (raw_local_start // r_block) * r_block
    local_start_block = local_start // r_block

    if q_pos.ndim == 1:
        fixed_token_mask = (
            (k_pos.unsqueeze(0) < sink_end) | (k_pos.unsqueeze(0) >= local_start.unsqueeze(1))
        ) & (k_pos.unsqueeze(0) <= q_pos.unsqueeze(1))
        cand_block_mask = (block_idx.unsqueeze(0) >= sink_blocks) & (
            block_idx.unsqueeze(0) < local_start_block.unsqueeze(1)
        )
    else:
        fixed_token_mask = (
            (k_pos.view(1, 1, seq_len_k) < sink_end) | (k_pos.view(1, 1, seq_len_k) >= local_start.unsqueeze(-1))
        ) & (k_pos.view(1, 1, seq_len_k) <= q_pos.unsqueeze(-1))
        cand_block_mask = (block_idx.view(1, 1, num_blocks) >= sink_blocks) & (
            block_idx.view(1, 1, num_blocks) < local_start_block.unsqueeze(-1)
        )
    return fixed_token_mask, cand_block_mask


def build_fixed_token_mask(
    seq_len_q: int,
    r_block: int,
    n_sink: int,
    w_local: int,
    seq_len_k: int | None = None,
    device: torch.device | None = None,
    past_len: int | None = None,
    q_positions: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return BoolTensor for the fixed sink + block-aligned local set `F(i)`."""
    fixed_mask, _ = build_partition_masks(
        seq_len_q=seq_len_q,
        r_block=r_block,
        n_sink=n_sink,
        w_local=w_local,
        seq_len_k=seq_len_k,
        device=device,
        past_len=past_len,
        q_positions=q_positions,
    )
    return fixed_mask


def build_candidate_block_mask(
    seq_len_q: int,
    r_block: int,
    n_sink: int,
    w_local: int,
    seq_len_k: int | None = None,
    device: torch.device | None = None,
    past_len: int | None = None,
    q_positions: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return BoolTensor for candidate remote blocks `C(i)`."""
    _, cand_mask = build_partition_masks(
        seq_len_q=seq_len_q,
        r_block=r_block,
        n_sink=n_sink,
        w_local=w_local,
        seq_len_k=seq_len_k,
        device=device,
        past_len=past_len,
        q_positions=q_positions,
    )
    return cand_mask


@dataclass
class LoopAttentionConfig:
    """Configuration for v1.2 `LoopAttention`."""

    hidden_size: int = 2560
    num_attention_heads: int = 16
    num_key_value_heads: int = 4
    head_dim: int = 256
    rms_norm_eps: float = 1e-6
    attention_bias: bool = False
    layer_idx: int = 0
    enable_output_gate: bool = True

    mode: ModeType = "disjoint_loop_sparse"
    num_rounds: int = 2
    r_block: int = 4
    n_sink: int = 4
    w_local: int = 64
    B_total: int = 64
    B_1: int | None = None
    B_2: int | None = None
    round_budgets: tuple[int, ...] | list[int] | None = None

    bridge_rank: int = 128
    folded_r: bool = False
    share_bridge_across_rounds: bool = True
    bridge_input: BridgeInputType = "acc"

    router_type: RouterType = "exact_qk"
    exact_qk_agg: ExactQKAggType = "max"
    exact_qk_chunk_q: int = 256
    exact_qk_chunk_k: int = 4096
    exact_qk_chunk_threshold: int = 1_048_576
    exact_qk_use_chunked: bool | None = None
    progressive_lse: bool = False
    indexer_heads: int = 8
    indexer_head_dim: int = 128
    enable_indexer_grad: bool = False

    ablation: AblationType = "none"


class BlockIndexer(nn.Module):
    """Lightweight block-level indexer (`r_block`-compressed shared key + `H_I` query heads).

    Receives `stop_grad(c)` through zero-initialized `bridge_BI`, applies parameter-free
    `unit_rms_norm` to Round-1 and Round-`t>=2` queries before Partial MRoPE, and scales scores
    by positive learnable dual temperatures `(tau_1, tau_ge2)` (init `1.0`, shared across all `t >= 2`).
    """

    def __init__(
        self,
        hidden_size: int,
        num_indexer_heads: int,
        indexer_head_dim: int,
        num_kv_heads: int,
        bridge_rank: int,
        r_block: int,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if num_indexer_heads % num_kv_heads != 0:
            raise ValueError(
                f"indexer_heads ({num_indexer_heads}) must be divisible by num_kv_heads ({num_kv_heads})"
            )
        self.hidden_size = hidden_size
        self.num_indexer_heads = num_indexer_heads
        self.indexer_head_dim = indexer_head_dim
        self.num_kv_heads = num_kv_heads
        self.heads_per_kv = num_indexer_heads // num_kv_heads
        self.bridge_rank = bridge_rank
        self.r_block = r_block
        self.eps = eps
        self.scaling = indexer_head_dim**-0.5

        self.q_proj = nn.Linear(hidden_size, num_indexer_heads * indexer_head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, indexer_head_dim, bias=False)
        self.bridge_BI = nn.Linear(bridge_rank, num_indexer_heads * indexer_head_dim, bias=False)
        nn.init.zeros_(self.bridge_BI.weight)

        # Exactly 2 learnable positive scalar temperatures: Round 1 (tau_1) and shared Round t >= 2 (tau_ge2)
        self.tau_1 = nn.Parameter(torch.ones(()))
        self.tau_ge2 = nn.Parameter(torch.ones(()))

    def get_temperature(self, round_idx: int) -> torch.Tensor:
        """Return strictly positive scalar temperature for 0-based round index (`0` -> `tau_1`, `>=1` -> `tau_ge2`)."""
        raw_tau = self.tau_1 if round_idx == 0 else self.tau_ge2
        return raw_tau.float().clamp(min=1e-4)

    @torch.no_grad()
    def clamp_temperatures(self, min_val: float = 1e-4, max_val: float = 100.0) -> None:
        """In-place clamp for `(tau_1, tau_ge2)` after optimizer steps."""
        self.tau_1.clamp_(min=min_val, max=max_val)
        self.tau_ge2.clamp_(min=min_val, max=max_val)

    def _project_and_rotate_k(
        self,
        u_0_kv: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> torch.Tensor:
        """Project and optionally apply Partial MRoPE to token-level indexer keys `[B, N_k, d_I]`."""
        bsz, seq_len_k, _ = u_0_kv.shape
        k_tok = self.k_proj(u_0_kv).view(bsz, seq_len_k, 1, self.indexer_head_dim).transpose(1, 2)
        if position_embeddings is not None:
            cos, sin = position_embeddings
            if self.indexer_head_dim < cos.shape[-1]:
                raise ValueError(
                    f"indexer_head_dim ({self.indexer_head_dim}) must be >= rotary_dim ({cos.shape[-1]})"
                )
            k_tok = apply_partial_rope_single(
                k_tok,
                cos,
                sin,
                unsqueeze_dim=1,
            )
        return k_tok.squeeze(1)  # [B, N_k, d_I]

    def compute_k_blocks(
        self,
        u_0_kv: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None,
        key_valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Project and average-pool compressed block keys `[B, num_blocks, d_I]`."""
        bsz, seq_len_k, _ = u_0_kv.shape
        k_tok = self._project_and_rotate_k(u_0_kv, position_embeddings)
        num_blocks = math.ceil(seq_len_k / self.r_block)
        padded_len = num_blocks * self.r_block
        if key_valid_mask is not None:
            valid_mask = key_valid_mask[:, :seq_len_k].to(device=k_tok.device, dtype=torch.bool)
            k_tok = k_tok * valid_mask.unsqueeze(-1).to(k_tok.dtype)
        else:
            valid_mask = torch.ones((bsz, seq_len_k), device=k_tok.device, dtype=torch.bool)
        if padded_len > seq_len_k:
            pad = torch.zeros(
                bsz,
                padded_len - seq_len_k,
                self.indexer_head_dim,
                device=k_tok.device,
                dtype=k_tok.dtype,
            )
            k_tok = torch.cat((k_tok, pad), dim=1)
            valid_mask = F.pad(valid_mask, (0, padded_len - seq_len_k), value=False)
        k_sum = k_tok.view(bsz, num_blocks, self.r_block, self.indexer_head_dim).sum(dim=2)
        counts = valid_mask.view(bsz, num_blocks, self.r_block).sum(dim=2).clamp(min=1)
        return (k_sum.float() / counts.unsqueeze(-1).float()).to(k_tok.dtype)

    def compute_k_blocks_incremental(
        self,
        u_0_new: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None,
        prev_state: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        key_valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Incrementally update compressed block keys for arbitrary `past_len >= 0`.

        Args:
            u_0_new: New token representations `[B, N_new, d]`.
            position_embeddings: `(cos, sin)` aligned with `u_0_new`.
            prev_state: Optional `(prev_full_blocks, prev_tail_toks, prev_tail_valid)` where
                `prev_full_blocks` has shape `[1 or B, num_full_blocks, d_I]` and
                `prev_tail_toks` has shape `[1 or B, tail_len, d_I]` (`0 <= tail_len < r_block`).
            key_valid_mask: Optional BoolTensor `[B, N_new]` marking valid new tokens.

        Returns:
            k_blocks_I: Full `[B, ceil((past_len + N_new) / r_block), d_I]` compressed block keys.
            next_state: Updated `(full_blocks, tail_toks, tail_valid)` state for subsequent steps.
        """
        bsz, seq_len_new, _ = u_0_new.shape
        k_tok_new = self._project_and_rotate_k(u_0_new, position_embeddings)
        if key_valid_mask is not None:
            valid_new = key_valid_mask[:, :seq_len_new].to(device=k_tok_new.device, dtype=torch.bool)
        else:
            valid_new = torch.ones((bsz, seq_len_new), device=k_tok_new.device, dtype=torch.bool)

        if prev_state is not None:
            prev_full, prev_tail_toks, prev_tail_valid = prev_state
            if prev_full.shape[0] == 1 and bsz > 1:
                prev_full = prev_full.expand(bsz, -1, -1)
                prev_tail_toks = prev_tail_toks.expand(bsz, -1, -1)
                prev_tail_valid = prev_tail_valid.expand(bsz, -1)
            elif prev_full.shape[0] != bsz:
                raise ValueError(
                    f"prev_state batch size ({prev_full.shape[0]}) must be 1 or match u_0_new ({bsz})"
                )
            k_rem = torch.cat((prev_tail_toks.to(device=k_tok_new.device, dtype=k_tok_new.dtype), k_tok_new), dim=1)
            valid_rem = torch.cat((prev_tail_valid.to(device=k_tok_new.device, dtype=torch.bool), valid_new), dim=1)
        else:
            prev_full = None
            k_rem = k_tok_new
            valid_rem = valid_new

        rem_len = k_rem.shape[1]
        n_full = rem_len // self.r_block
        full_tok_len = n_full * self.r_block
        if n_full > 0:
            k_full_toks = k_rem[:, :full_tok_len, :] * valid_rem[:, :full_tok_len].unsqueeze(-1).to(k_rem.dtype)
            k_full_sum = k_full_toks.view(bsz, n_full, self.r_block, self.indexer_head_dim).sum(dim=2)
            full_counts = valid_rem[:, :full_tok_len].view(bsz, n_full, self.r_block).sum(dim=2).clamp(min=1)
            new_full_blocks = (k_full_sum.float() / full_counts.unsqueeze(-1).float()).to(k_rem.dtype)
        else:
            new_full_blocks = k_rem.new_empty((bsz, 0, self.indexer_head_dim))

        full_blocks = (
            new_full_blocks
            if prev_full is None
            else torch.cat((prev_full.to(device=k_rem.device, dtype=k_rem.dtype), new_full_blocks), dim=1)
        )
        tail_toks = k_rem[:, full_tok_len:, :]
        tail_valid = valid_rem[:, full_tok_len:]
        if tail_toks.shape[1] > 0:
            tail_masked = tail_toks * tail_valid.unsqueeze(-1).to(tail_toks.dtype)
            tail_cnt = tail_valid.sum(dim=1, keepdim=True).clamp(min=1)
            partial_block = (
                tail_masked.float().sum(dim=1, keepdim=True) / tail_cnt.unsqueeze(-1).float()
            ).to(tail_toks.dtype)
            k_blocks_I = torch.cat((full_blocks, partial_block), dim=1)
        else:
            k_blocks_I = full_blocks

        return k_blocks_I, (full_blocks, tail_toks, tail_valid)

    def compute_q1_tilde(self, u_0: torch.Tensor) -> torch.Tensor:
        """Compute Round-1 unrotated indexer query `[B, N_q, H_I, d_I]`."""
        bsz, seq_len_q, _ = u_0.shape
        return self.q_proj(u_0).view(bsz, seq_len_q, self.num_indexer_heads, self.indexer_head_dim)

    def score(
        self,
        q1_tilde_I: torch.Tensor,
        k_blocks_I: torch.Tensor,
        c_sg: torch.Tensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None,
        round_idx: int | None = None,
    ) -> torch.Tensor:
        """Compute GQA-group indexer block scores `[B, H_kv, N_q, num_blocks]` in FP32.

        Applies parameter-free `unit_rms_norm` to both Round-1 and Round-`t>=2` queries prior
        to Partial MRoPE, and scales group-averaged scores by `tau_1` (Round 1) or `tau_ge2` (`t >= 2`).
        """
        bsz, seq_len_q, _, _ = q1_tilde_I.shape
        if c_sg is not None:
            rms_q1_I = torch.sqrt(q1_tilde_I.float().pow(2).mean(dim=-1, keepdim=True) + self.eps).to(
                q1_tilde_I.dtype
            )
            delta_q_I = self.bridge_BI(c_sg).view(
                bsz, seq_len_q, self.num_indexer_heads, self.indexer_head_dim
            )
            q_tilde_I = q1_tilde_I + rms_q1_I * delta_q_I
        else:
            q_tilde_I = q1_tilde_I

        q_norm_I = unit_rms_norm(q_tilde_I, eps=self.eps)
        q_I = q_norm_I.transpose(1, 2)  # [B, H_I, N_q, d_I]
        if position_embeddings is not None:
            cos, sin = position_embeddings
            if self.indexer_head_dim < cos.shape[-1]:
                raise ValueError(
                    f"indexer_head_dim ({self.indexer_head_dim}) must be >= rotary_dim ({cos.shape[-1]})"
                )
            q_I = apply_partial_rope_single(
                q_I,
                cos,
                sin,
                unsqueeze_dim=1,
            )
        effective_round = (0 if c_sg is None else 1) if round_idx is None else round_idx
        tau = self.get_temperature(effective_round)
        q_grouped = q_I.view(bsz, self.num_kv_heads, self.heads_per_kv, seq_len_q, self.indexer_head_dim)
        scores = (
            torch.einsum(
                "bghqd,bkd->bghqk",
                q_grouped.float() * self.scaling,
                k_blocks_I.float(),
            ).mean(dim=2)
            * tau
        )
        return scores


class LoopAttention(nn.Module):
    """v1.2 Partitioned-Softmax LSE-Merge LoopAttention module."""

    def __init__(
        self,
        config: LoopAttentionConfig | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        if config is None:
            config = LoopAttentionConfig(**kwargs)
        elif kwargs:
            cfg_dict = {**config.__dict__, **kwargs}
            config = LoopAttentionConfig(**cfg_dict)

        self.config = config
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) must be divisible by "
                f"num_key_value_heads ({self.num_key_value_heads})"
            )
        self.num_key_value_groups = self.num_attention_heads // self.num_key_value_heads
        self.head_dim = config.head_dim
        self.scaling = self.head_dim**-0.5
        self.rms_norm_eps = config.rms_norm_eps
        self.layer_idx = config.layer_idx
        self.is_causal = True
        self.enable_output_gate = config.enable_output_gate

        self.mode: ModeType = config.mode
        self.num_rounds: int = config.num_rounds
        self.r_block: int = config.r_block
        self.n_sink: int = config.n_sink
        self.w_local: int = config.w_local
        self.B_total: int = config.B_total
        self.B_1: int | None = config.B_1
        self.B_2: int | None = config.B_2
        self.round_budgets: tuple[int, ...] | None = (
            tuple(config.round_budgets) if config.round_budgets is not None else None
        )
        self.bridge_rank: int = config.bridge_rank
        self.folded_r: bool = config.folded_r
        self.share_bridge_across_rounds: bool = config.share_bridge_across_rounds
        self.bridge_input: BridgeInputType = config.bridge_input
        if self.bridge_input not in ("acc", "remote_only"):
            raise ValueError(f"Unsupported bridge_input={self.bridge_input}; expected 'acc' or 'remote_only'")
        self.router_type: RouterType = config.router_type
        self.exact_qk_agg: ExactQKAggType = config.exact_qk_agg
        self.exact_qk_chunk_q: int = config.exact_qk_chunk_q
        self.exact_qk_chunk_k: int = config.exact_qk_chunk_k
        self.exact_qk_chunk_threshold: int = config.exact_qk_chunk_threshold
        self.exact_qk_use_chunked: bool | None = config.exact_qk_use_chunked
        self.progressive_lse: bool = config.progressive_lse
        self.enable_indexer_grad: bool = config.enable_indexer_grad
        self.ablation: AblationType = config.ablation

        _validate_partition_params(self.r_block, self.n_sink, self.w_local)
        if self.num_rounds < 1:
            raise ValueError(f"num_rounds must be >= 1, got {self.num_rounds}")

        # Backbone projections matching Qwen3_5Attention parameter names
        q_out_dim = self.num_attention_heads * self.head_dim * (2 if self.enable_output_gate else 1)
        self.q_proj = nn.Linear(self.hidden_size, q_out_dim, bias=config.attention_bias)
        self.k_proj = nn.Linear(
            self.hidden_size, self.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.v_proj = nn.Linear(
            self.hidden_size, self.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.o_proj = nn.Linear(
            self.num_attention_heads * self.head_dim, self.hidden_size, bias=config.attention_bias
        )
        self.q_norm = ZeroCenteredRMSNorm(self.head_dim, eps=self.rms_norm_eps)
        self.k_norm = ZeroCenteredRMSNorm(self.head_dim, eps=self.rms_norm_eps)

        # Shared latent bridge parameters (M5_headonly physically omits the u_0 columns!)
        if self.ablation == "head_only":
            bridge_in_dim = self.num_attention_heads * self.head_dim
            effective_in_dim = bridge_in_dim
        else:
            bridge_in_dim = self.num_attention_heads * self.head_dim + self.hidden_size
            effective_in_dim = self.hidden_size if self.ablation == "parallel_2g" else bridge_in_dim
        self.bridge_A = nn.Linear(bridge_in_dim, self.bridge_rank, bias=False)
        nn.init.normal_(self.bridge_A.weight, mean=0.0, std=1.0 / math.sqrt(effective_in_dim))

        if self.folded_r:
            self.bridge_P = nn.Linear(self.bridge_rank, self.hidden_size, bias=False)
            nn.init.zeros_(self.bridge_P.weight)
            self.bridge_Bq = None
            if not self.share_bridge_across_rounds and self.num_rounds > 2:
                self.bridge_P_extra = nn.ModuleList(
                    [nn.Linear(self.bridge_rank, self.hidden_size, bias=False) for _ in range(self.num_rounds - 2)]
                )
                for mod in self.bridge_P_extra:
                    nn.init.zeros_(mod.weight)
            else:
                self.bridge_P_extra = None
            self.bridge_Bq_extra = None
        else:
            self.bridge_Bq = nn.Linear(self.bridge_rank, self.num_attention_heads * self.head_dim, bias=False)
            nn.init.zeros_(self.bridge_Bq.weight)
            self.bridge_P = None
            if not self.share_bridge_across_rounds and self.num_rounds > 2:
                self.bridge_Bq_extra = nn.ModuleList(
                    [
                        nn.Linear(self.bridge_rank, self.num_attention_heads * self.head_dim, bias=False)
                        for _ in range(self.num_rounds - 2)
                    ]
                )
                for mod in self.bridge_Bq_extra:
                    nn.init.zeros_(mod.weight)
            else:
                self.bridge_Bq_extra = None
            self.bridge_P_extra = None

        self.lambda_q = nn.Parameter(torch.ones(self.num_attention_heads))
        self.merge_bias = nn.Parameter(torch.zeros(self.num_attention_heads))

        if self.router_type == "indexer":
            self.indexer: BlockIndexer | None = BlockIndexer(
                hidden_size=self.hidden_size,
                num_indexer_heads=config.indexer_heads,
                indexer_head_dim=config.indexer_head_dim,
                num_kv_heads=self.num_key_value_heads,
                bridge_rank=self.bridge_rank,
                r_block=self.r_block,
                eps=self.rms_norm_eps,
            )
        else:
            self.indexer = None

    def get_round_budget(
        self,
        round_idx: int,
        *,
        num_rounds: int | None = None,
        round_budgets: Sequence[int] | None = None,
    ) -> int:
        """Return token budget `B_t` for 0-based round index `round_idx` (`0` is Round 1).

        When `effective_rounds == 1` (and no explicit `round_budgets` override is provided),
        always returns `self.B_total` so 1-round baselines can never accidentally inherit `B_1`.
        """
        if round_budgets is not None and len(round_budgets) > 0:
            idx = min(round_idx, len(round_budgets) - 1)
            return int(round_budgets[idx])
        effective_rounds = self.num_rounds if num_rounds is None else num_rounds
        if effective_rounds == 1:
            return self.B_total
        if self.round_budgets is not None and len(self.round_budgets) > 0:
            idx = min(round_idx, len(self.round_budgets) - 1)
            return int(self.round_budgets[idx])
        if self.B_1 is not None and self.B_2 is not None:
            return self.B_1 if round_idx == 0 else self.B_2
        if self.B_1 is not None:
            b2 = max(0, self.B_total - self.B_1)
            return self.B_1 if round_idx == 0 else b2
        total_blks = self.B_total // self.r_block
        b1_blks = total_blks // effective_rounds
        if round_idx == 0:
            return b1_blks * self.r_block
        rem_blks = max(0, total_blks - b1_blks)
        rem_rounds = max(1, effective_rounds - 1)
        base_rem = rem_blks // rem_rounds
        extra = 1 if (round_idx - 1) < (rem_blks % rem_rounds) else 0
        return (base_rem + extra) * self.r_block

    def _get_query_slice_weight(self) -> torch.Tensor:
        """Extract head-interleaved `W_Qq` of shape `[H_q * d_h, d]` from `q_proj.weight`."""
        if self.enable_output_gate:
            return (
                self.q_proj.weight.view(self.num_attention_heads, 2, self.head_dim, self.hidden_size)[:, 0]
                .reshape(self.num_attention_heads * self.head_dim, self.hidden_size)
            )
        return self.q_proj.weight

    @torch.no_grad()
    def export_folded_bq(self, round_idx: int = 1) -> torch.Tensor:
        """Export unfolded `B_q = W_Qq @ P` matrix of shape `[H_q * d_h, r]` for zero-overhead inference."""
        if not self.folded_r:
            if round_idx <= 1 or self.share_bridge_across_rounds or self.bridge_Bq_extra is None:
                assert self.bridge_Bq is not None
                return self.bridge_Bq.weight.detach().clone()
            return self.bridge_Bq_extra[round_idx - 2].weight.detach().clone()

        w_qq = self._get_query_slice_weight()
        if round_idx <= 1 or self.share_bridge_across_rounds or self.bridge_P_extra is None:
            assert self.bridge_P is not None
            p_weight = self.bridge_P.weight
        else:
            p_weight = self.bridge_P_extra[round_idx - 2].weight
        return w_qq @ p_weight

    def _compute_delta_q(self, c: torch.Tensor, round_idx: int) -> torch.Tensor:
        """Compute `delta_q` of shape `[B, N_q, H_q, d_h]` for round index `round_idx >= 1`."""
        if not self.share_bridge_across_rounds and round_idx >= self.num_rounds and round_idx >= 2:
            raise ValueError(
                f"Round index {round_idx} exceeds configured num_rounds={self.num_rounds} "
                "when share_bridge_across_rounds=False"
            )
        bsz, seq_len_q, _ = c.shape
        if self.folded_r:
            if round_idx == 1 or self.share_bridge_across_rounds or self.bridge_P_extra is None:
                assert self.bridge_P is not None
                p_out = self.bridge_P(c)
            else:
                p_out = self.bridge_P_extra[round_idx - 2](c)
            w_qq = self._get_query_slice_weight()
            delta_flat = F.linear(p_out, w_qq)
        else:
            if round_idx == 1 or self.share_bridge_across_rounds or self.bridge_Bq_extra is None:
                assert self.bridge_Bq is not None
                delta_flat = self.bridge_Bq(c)
            else:
                delta_flat = self.bridge_Bq_extra[round_idx - 2](c)
        return delta_flat.view(bsz, seq_len_q, self.num_attention_heads, self.head_dim)

    def _compute_bridge_latent(self, o_acc: torch.Tensor, u_0: torch.Tensor) -> torch.Tensor:
        """Compute shared bridge latent `c = A([nrm_H(o_acc) ; nrm(u_0)])` with surgical ablations."""
        bsz, seq_len_q, _, _ = o_acc.shape
        o_norm = unit_rms_norm(o_acc, eps=self.rms_norm_eps).reshape(
            bsz, seq_len_q, self.num_attention_heads * self.head_dim
        )
        if self.ablation == "head_only":
            return self.bridge_A(o_norm)

        u_norm = unit_rms_norm(u_0, eps=self.rms_norm_eps)
        if self.ablation == "parallel_2g":
            o_norm = torch.zeros_like(o_norm)

        x = torch.cat((o_norm, u_norm), dim=-1)
        return self.bridge_A(x)

    @torch.no_grad()
    def clamp_merge_bias(self, min_val: float = -8.0, max_val: float = 8.0) -> None:
        """Clamp per-head progressive merge bias `b_h` to `[min_val, max_val]` (default `[-8, 8]`)."""
        self.merge_bias.clamp_(min=min_val, max=max_val)

    def _update_query(
        self,
        q_tilde_1: torch.Tensor,
        rms_q1: torch.Tensor,
        c: torch.Tensor,
        round_idx: int,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
    ) -> torch.Tensor:
        """Update pre-norm query `q_tilde_t`, apply `q_norm` and Partial RoPE -> `[B, H_q, N_q, d_h]`."""
        delta_q = self._compute_delta_q(c, round_idx=round_idx)
        lam = self.lambda_q.to(q_tilde_1.dtype).view(1, 1, self.num_attention_heads, 1)
        q_tilde_t = lam * q_tilde_1 + rms_q1 * delta_q
        q_t = self.q_norm(q_tilde_t).transpose(1, 2)
        if cos is not None and sin is not None:
            q_t = apply_partial_rope_single(q_t, cos, sin, unsqueeze_dim=1)
        return q_t

    def _prepare_external_mask(
        self,
        attention_mask: torch.Tensor | None,
        bsz: int,
        seq_len_q: int,
        seq_len_k: int,
        dtype: torch.dtype,
    ) -> torch.Tensor | None:
        """Normalize external 2D/4D mask into additive FP32 mask `[B, 1 or H_q, N_q, N_k]`."""
        if attention_mask is None:
            return None
        if attention_mask.ndim == 2:
            key_valid = attention_mask[:, :seq_len_k].bool()
            ext = torch.zeros((bsz, 1, 1, seq_len_k), device=attention_mask.device, dtype=torch.float32)
            ext = ext.masked_fill(~key_valid[:, None, None, :], float("-inf"))
            return ext.expand(bsz, 1, seq_len_q, seq_len_k)
        if attention_mask.ndim == 4:
            sliced = attention_mask[..., :seq_len_q, :seq_len_k]
            if sliced.dtype == torch.bool:
                ext = torch.zeros_like(sliced, dtype=torch.float32)
                return ext.masked_fill(~sliced, float("-inf"))
            return sliced.float()
        raise ValueError(f"Unsupported attention_mask ndim={attention_mask.ndim}; expected 2 or 4")

    def _masked_attention_with_lse(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        valid_mask: torch.Tensor,
        external_additive_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute exact FP32-LSE attention over `valid_mask` with NaN-safe empty-row handling.

        Args:
            q: `[B, H_q, N_q, d_h]`
            k: `[B, H_kv, N_k, d_h]`
            v: `[B, H_kv, N_k, d_h]`
            valid_mask: BoolTensor `[B, H_kv or 1, N_q, N_k]` or `[1, 1, N_q, N_k]`
            external_additive_mask: Optional FP32 additive mask `[B, 1 or H_q, N_q, N_k]`

        Returns:
            attn_out: `[B, N_q, H_q, d_h]` in `q.dtype`
            lse: `[B, N_q, H_q]` in `torch.float32` (`-inf` where `valid_mask` has no True entries)
        """
        bsz, _, seq_len_q, _ = q.shape
        seq_len_k = k.shape[2]
        g = self.num_key_value_groups

        q_g = q.view(bsz, self.num_key_value_heads, g, seq_len_q, self.head_dim)
        # Compute QK logits with FP32 output (no BF16 rounding before softmax/LSE)
        logits_fp32 = torch.matmul(q_g.float(), k.float().unsqueeze(2).transpose(-2, -1)) * self.scaling

        if valid_mask.ndim == 4:
            vm = valid_mask.unsqueeze(2)
        else:
            vm = valid_mask
        vm = vm.expand(bsz, self.num_key_value_heads, g, seq_len_q, seq_len_k)

        if external_additive_mask is not None:
            ext = external_additive_mask
            if ext.shape[1] == self.num_attention_heads:
                ext_g = ext.view(bsz, self.num_key_value_heads, g, seq_len_q, seq_len_k)
            else:
                ext_g = ext.unsqueeze(2).expand(bsz, self.num_key_value_heads, g, seq_len_q, seq_len_k)
            vm = vm & (ext_g > -1e4)
            logits_fp32 = logits_fp32 + torch.where(vm, ext_g, torch.zeros_like(ext_g))

        any_valid = vm.any(dim=-1, keepdim=True)  # [B, H_kv, G, N_q, 1]
        safe_logits = torch.where(
            any_valid,
            logits_fp32.masked_fill(~vm, float("-inf")),
            torch.zeros_like(logits_fp32),
        )
        lse = torch.logsumexp(safe_logits, dim=-1)  # [B, H_kv, G, N_q] FP32
        lse = torch.where(any_valid.squeeze(-1), lse, torch.full_like(lse, float("-inf")))

        probs_fp32 = torch.softmax(safe_logits, dim=-1) * any_valid.float()
        attn_out = torch.matmul(probs_fp32, v.float().unsqueeze(2)).to(v.dtype)  # [B, H_kv, G, N_q, d_h]

        attn_out = attn_out.reshape(bsz, self.num_attention_heads, seq_len_q, self.head_dim).transpose(1, 2).contiguous()
        lse = lse.reshape(bsz, self.num_attention_heads, seq_len_q).transpose(1, 2).contiguous()
        return attn_out, lse

    @torch.no_grad()
    def _compute_exact_qk_block_scores_fp32(
        self,
        q_t: torch.Tensor,
        k: torch.Tensor,
        ext_valid_tok: torch.Tensor | None = None,
        past_len: int | None = None,
        q_positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Exact FP32 reference GQA-group block scores `[B, H_kv, N_q, num_blocks]` with strict causality."""
        bsz, _, seq_len_q, _ = q_t.shape
        seq_len_k = k.shape[2]
        g = self.num_key_value_groups
        num_blocks = math.ceil(seq_len_k / self.r_block)
        padded_len = num_blocks * self.r_block
        if seq_len_q == 0 or seq_len_k == 0:
            return torch.empty(
                (bsz, self.num_key_value_heads, seq_len_q, num_blocks),
                device=q_t.device,
                dtype=torch.float32,
            )

        q_pos = _resolve_q_positions(
            seq_len_q=seq_len_q,
            seq_len_k=seq_len_k,
            device=q_t.device,
            past_len=past_len,
            q_positions=q_positions,
        )

        q_g = q_t.view(bsz, self.num_key_value_heads, g, seq_len_q, self.head_dim).float()
        k_fp32 = k.float()
        qk = torch.matmul(q_g * self.scaling, k_fp32.unsqueeze(2).transpose(-2, -1))  # [B, H_kv, G, N_q, N_k]

        k_pos = torch.arange(padded_len, device=qk.device, dtype=torch.long).view(1, 1, 1, 1, padded_len)
        if q_pos.ndim == 1:
            q_pos_b = q_pos.view(1, 1, 1, seq_len_q, 1)
        else:
            q_pos_b = q_pos.view(bsz, 1, 1, seq_len_q, 1)
        causal_valid = (k_pos < seq_len_k) & (k_pos <= q_pos_b)

        if ext_valid_tok is not None:
            ext_v = ext_valid_tok.unsqueeze(2) if ext_valid_tok.ndim == 4 else ext_valid_tok
            if padded_len > seq_len_k:
                ext_v = F.pad(ext_v, (0, padded_len - seq_len_k), value=False)
            valid_tok = causal_valid & ext_v
        else:
            valid_tok = causal_valid

        if padded_len > seq_len_k:
            fill_val = float("-inf") if self.exact_qk_agg in ("max", "prob_max") else 0.0
            pad = torch.full(
                (bsz, self.num_key_value_heads, g, seq_len_q, padded_len - seq_len_k),
                fill_val,
                device=qk.device,
                dtype=qk.dtype,
            )
            qk = torch.cat((qk, pad), dim=-1)

        fill_val = float("-inf") if self.exact_qk_agg in ("max", "prob_max") else 0.0
        qk = qk.masked_fill(~valid_tok, fill_val)

        if self.exact_qk_agg == "prob_max":
            lse = torch.logsumexp(qk, dim=-1, keepdim=True)
            safe_lse = torch.where(torch.isfinite(lse), lse, torch.zeros_like(lse))
            safe_diff = torch.where(valid_tok, qk - safe_lse, torch.full_like(qk, float("-inf")))
            probs = torch.where(valid_tok, torch.exp(safe_diff), torch.zeros_like(qk))
            probs_group = probs.sum(dim=2)  # [B, H_kv, N_q, padded_len]
            return probs_group.view(bsz, self.num_key_value_heads, seq_len_q, num_blocks, self.r_block).max(dim=-1).values

        qk_blocks = qk.view(bsz, self.num_key_value_heads, g, seq_len_q, num_blocks, self.r_block)
        if self.exact_qk_agg == "max":
            per_head = qk_blocks.max(dim=-1).values
        elif self.exact_qk_agg == "mean":
            counts = (
                valid_tok.view(*valid_tok.shape[:-1], num_blocks, self.r_block)
                .sum(dim=-1)
                .float()
                .clamp(min=1.0)
            )
            per_head = qk_blocks.sum(dim=-1) / counts
        else:
            raise ValueError(f"Unsupported exact_qk_agg={self.exact_qk_agg}")
        return per_head.mean(dim=2)

    @torch.no_grad()
    def _compute_exact_qk_block_scores_chunked(
        self,
        q_t: torch.Tensor,
        k: torch.Tensor,
        ext_valid_tok: torch.Tensor | None = None,
        past_len: int | None = None,
        q_positions: torch.Tensor | None = None,
        chunk_q: int = 256,
        chunk_k: int = 4096,
        matmul_dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Memory-safe chunked FP32-output / FP32-accumulate online causal block scorer.

        Never materializes `[B, H_kv, G, N_q, N_k]`; tiles over both query chunks (`chunk_q=256`)
        and key chunks (`chunk_k`, block-aligned) with exact 2-pass FP32 online LSE accumulation
        for `prob_max`. Keeps full `q_t`/`k` in their native dtype (e.g. BF16 in HBM) and casts
        only each small tile to `matmul_dtype` (default `torch.float32`, exact for BF16 values even
        under TF32) so QK logits are never rounded to BF16 before `logsumexp`.
        """
        if chunk_q <= 0:
            raise ValueError(f"chunk_q must be positive, got {chunk_q}")
        if chunk_k <= 0:
            raise ValueError(f"chunk_k must be positive, got {chunk_k}")

        bsz, _, seq_len_q, _ = q_t.shape
        seq_len_k = k.shape[2]
        g = self.num_key_value_groups
        num_blocks = math.ceil(seq_len_k / self.r_block)
        if seq_len_q == 0 or seq_len_k == 0:
            return torch.empty(
                (bsz, self.num_key_value_heads, seq_len_q, num_blocks),
                device=q_t.device,
                dtype=torch.float32,
            )

        q_pos = _resolve_q_positions(
            seq_len_q=seq_len_q,
            seq_len_k=seq_len_k,
            device=q_t.device,
            past_len=past_len,
            q_positions=q_positions,
        )
        chunk_k_aligned = max(self.r_block, (chunk_k // self.r_block) * self.r_block)

        if self.exact_qk_agg == "max":
            out = torch.full(
                (bsz, self.num_key_value_heads, seq_len_q, num_blocks),
                float("-inf"),
                device=q_t.device,
                dtype=torch.float32,
            )
        elif self.exact_qk_agg in ("prob_max", "mean"):
            out = torch.zeros(
                (bsz, self.num_key_value_heads, seq_len_q, num_blocks),
                device=q_t.device,
                dtype=torch.float32,
            )
        else:
            raise ValueError(f"Unsupported exact_qk_agg={self.exact_qk_agg}")

        q_g_src = q_t.view(bsz, self.num_key_value_heads, g, seq_len_q, self.head_dim)
        k_src = k.unsqueeze(2)  # [B, H_kv, 1, N_k, d_h]

        def _slice_ext(q0: int, q1: int, k0: int, k1: int) -> torch.Tensor:
            assert ext_valid_tok is not None
            if ext_valid_tok.ndim == 4:
                q_s = slice(None) if ext_valid_tok.shape[2] == 1 else slice(q0, q1)
                return ext_valid_tok[:, :, q_s, k0:k1].unsqueeze(2)
            q_s = slice(None) if ext_valid_tok.shape[3] == 1 else slice(q0, q1)
            return ext_valid_tok[:, :, :, q_s, k0:k1]

        for q0 in range(0, seq_len_q, chunk_q):
            q1 = min(q0 + chunk_q, seq_len_q)
            q_c = q1 - q0
            q_chunk = q_g_src[:, :, :, q0:q1, :].to(matmul_dtype)

            if q_pos.ndim == 1:
                q_pos_c = q_pos[q0:q1]
                q_pos_b = q_pos_c.view(1, 1, 1, q_c, 1)
            else:
                q_pos_c = q_pos[:, q0:q1]
                q_pos_b = q_pos_c.view(bsz, 1, 1, q_c, 1)

            max_q_pos = int(q_pos_c.max().item())
            k_limit = min(seq_len_k, max_q_pos + 1)
            if k_limit <= 0:
                continue

            if self.exact_qk_agg == "prob_max":
                if k_limit <= chunk_k_aligned:
                    k_chunk = k_src[:, :, :, :k_limit, :].to(matmul_dtype)
                    qk = torch.matmul(q_chunk, k_chunk.transpose(-2, -1)).float()
                    qk.mul_(self.scaling)
                    k_pos_c = torch.arange(k_limit, device=q_t.device, dtype=torch.long).view(1, 1, 1, 1, k_limit)
                    valid_c = k_pos_c <= q_pos_b
                    if ext_valid_tok is not None:
                        valid_c = valid_c & _slice_ext(q0, q1, 0, k_limit)
                    qk.masked_fill_(~valid_c, float("-inf"))
                    lse = torch.logsumexp(qk, dim=-1, keepdim=True)
                    safe_lse = torch.where(torch.isfinite(lse), lse, torch.zeros_like(lse))
                    qk.sub_(safe_lse)
                    qk.exp_()
                    probs_group = qk.sum(dim=2)
                    del qk
                    b_end = math.ceil(k_limit / self.r_block)
                    pad_k = b_end * self.r_block - k_limit
                    if pad_k > 0:
                        probs_group = F.pad(probs_group, (0, pad_k), value=0.0)
                    out[:, :, q0:q1, :b_end] = (
                        probs_group.view(bsz, self.num_key_value_heads, q_c, b_end, self.r_block).max(dim=-1).values
                    )
                else:
                    # Pass 1: exact online FP32 LSE accumulation across key chunks (in-place on chunk buffer)
                    running_m = torch.full(
                        (bsz, self.num_key_value_heads, g, q_c, 1),
                        float("-inf"),
                        device=q_t.device,
                        dtype=torch.float32,
                    )
                    running_d = torch.zeros(
                        (bsz, self.num_key_value_heads, g, q_c, 1),
                        device=q_t.device,
                        dtype=torch.float32,
                    )
                    for k0 in range(0, k_limit, chunk_k_aligned):
                        k1 = min(k0 + chunk_k_aligned, k_limit)
                        k_chunk = k_src[:, :, :, k0:k1, :].to(matmul_dtype)
                        qk = torch.matmul(q_chunk, k_chunk.transpose(-2, -1)).float()
                        qk.mul_(self.scaling)
                        k_pos_c = torch.arange(k0, k1, device=q_t.device, dtype=torch.long).view(1, 1, 1, 1, k1 - k0)
                        valid_c = k_pos_c <= q_pos_b
                        if ext_valid_tok is not None:
                            valid_c = valid_c & _slice_ext(q0, q1, k0, k1)
                        qk.masked_fill_(~valid_c, float("-inf"))
                        chunk_m = qk.max(dim=-1, keepdim=True).values
                        new_m = torch.maximum(running_m, chunk_m)
                        safe_new_m = torch.where(torch.isfinite(new_m), new_m, torch.zeros_like(new_m))
                        old_finite = torch.isfinite(running_m)
                        exp_old = torch.where(
                            old_finite,
                            torch.exp(
                                torch.where(old_finite, running_m - safe_new_m, torch.full_like(running_m, float("-inf")))
                            ),
                            torch.zeros_like(running_m),
                        )
                        qk.sub_(safe_new_m)
                        qk.exp_()
                        running_d = running_d * exp_old + qk.sum(dim=-1, keepdim=True)
                        del qk
                        running_m = new_m

                    has_any = (running_d > 0.0) & torch.isfinite(running_m)
                    lse = torch.where(
                        has_any,
                        running_m + torch.log(running_d.clamp(min=1e-38)),
                        torch.full_like(running_m, float("-inf")),
                    )
                    safe_lse = torch.where(has_any, lse, torch.zeros_like(lse))

                    # Pass 2: group-summed normalized probability block maxima
                    for k0 in range(0, k_limit, chunk_k_aligned):
                        k1 = min(k0 + chunk_k_aligned, k_limit)
                        k_chunk = k_src[:, :, :, k0:k1, :].to(matmul_dtype)
                        qk = torch.matmul(q_chunk, k_chunk.transpose(-2, -1)).float()
                        qk.mul_(self.scaling)
                        k_pos_c = torch.arange(k0, k1, device=q_t.device, dtype=torch.long).view(1, 1, 1, 1, k1 - k0)
                        valid_c = k_pos_c <= q_pos_b
                        if ext_valid_tok is not None:
                            valid_c = valid_c & _slice_ext(q0, q1, k0, k1)
                        qk.masked_fill_(~valid_c, float("-inf"))
                        qk.sub_(safe_lse)
                        qk.exp_()
                        probs_group = qk.sum(dim=2)
                        del qk
                        b0 = k0 // self.r_block
                        b_cnt = math.ceil((k1 - k0) / self.r_block)
                        pad_k = b_cnt * self.r_block - (k1 - k0)
                        if pad_k > 0:
                            probs_group = F.pad(probs_group, (0, pad_k), value=0.0)
                        out[:, :, q0:q1, b0 : b0 + b_cnt] = (
                            probs_group.view(bsz, self.num_key_value_heads, q_c, b_cnt, self.r_block).max(dim=-1).values
                        )
            else:
                for k0 in range(0, k_limit, chunk_k_aligned):
                    k1 = min(k0 + chunk_k_aligned, k_limit)
                    k_chunk = k_src[:, :, :, k0:k1, :].to(matmul_dtype)
                    qk = torch.matmul(q_chunk, k_chunk.transpose(-2, -1)).float()
                    qk.mul_(self.scaling)
                    k_pos_c = torch.arange(k0, k1, device=q_t.device, dtype=torch.long).view(1, 1, 1, 1, k1 - k0)
                    valid_c = k_pos_c <= q_pos_b
                    if ext_valid_tok is not None:
                        valid_c = valid_c & _slice_ext(q0, q1, k0, k1)
                    b0 = k0 // self.r_block
                    b_cnt = math.ceil((k1 - k0) / self.r_block)
                    pad_k = b_cnt * self.r_block - (k1 - k0)
                    if self.exact_qk_agg == "max":
                        qk.masked_fill_(~valid_c, float("-inf"))
                        if pad_k > 0:
                            qk = F.pad(qk, (0, pad_k), value=float("-inf"))
                        per_head = qk.view(
                            bsz, self.num_key_value_heads, g, q_c, b_cnt, self.r_block
                        ).max(dim=-1).values
                    else:
                        qk.masked_fill_(~valid_c, 0.0)
                        if pad_k > 0:
                            qk = F.pad(qk, (0, pad_k), value=0.0)
                            valid_c = F.pad(valid_c, (0, pad_k), value=False)
                        qk_blks = qk.view(bsz, self.num_key_value_heads, g, q_c, b_cnt, self.r_block)
                        counts = valid_c.view(*valid_c.shape[:-1], b_cnt, self.r_block).sum(dim=-1).float().clamp(min=1.0)
                        per_head = qk_blks.sum(dim=-1) / counts
                    del qk
                    out[:, :, q0:q1, b0 : b0 + b_cnt] = per_head.mean(dim=2)

        return out

    @torch.no_grad()
    def _compute_exact_qk_block_scores(
        self,
        q_t: torch.Tensor,
        k: torch.Tensor,
        ext_valid_tok: torch.Tensor | None = None,
        past_len: int | None = None,
        q_positions: torch.Tensor | None = None,
        use_chunked: bool | None = None,
        chunk_q: int | None = None,
        chunk_k: int | None = None,
        matmul_dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Compute strictly causal GQA-group block scores `[B, H_kv, N_q, num_blocks]`.

        Automatically dispatches to the memory-safe FP32-output / FP32-accumulate chunked online scorer
        when `seq_len_q * seq_len_k > exact_qk_chunk_threshold` (or `use_chunked=True`), and uses the
        unchunked FP32 reference implementation for small tensors (or `use_chunked=False`).
        """
        seq_len_q = q_t.shape[2]
        seq_len_k = k.shape[2]
        if use_chunked is None:
            if self.exact_qk_use_chunked is not None:
                use_chunked = self.exact_qk_use_chunked
            else:
                use_chunked = (seq_len_q * seq_len_k) > self.exact_qk_chunk_threshold

        if use_chunked:
            return self._compute_exact_qk_block_scores_chunked(
                q_t=q_t,
                k=k,
                ext_valid_tok=ext_valid_tok,
                past_len=past_len,
                q_positions=q_positions,
                chunk_q=self.exact_qk_chunk_q if chunk_q is None else chunk_q,
                chunk_k=self.exact_qk_chunk_k if chunk_k is None else chunk_k,
                matmul_dtype=matmul_dtype,
            )
        return self._compute_exact_qk_block_scores_fp32(
            q_t=q_t,
            k=k,
            ext_valid_tok=ext_valid_tok,
            past_len=past_len,
            q_positions=q_positions,
        )

    def _select_topk_block_indices(
        self,
        block_scores: torch.Tensor,
        avail_mask: torch.Tensor,
        budget_tokens: int,
        seq_len_k: int | None = None,
        compact_cache_dtype: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Select up to `budget_tokens // r_block` block indices with deterministic `(score_fp32, -block_id)` tie-break.

        Returns `(top_idx, valid_selected)` where `top_idx` defaults to `torch.int32` (safe for all sequence lengths).
        When `compact_cache_dtype=True`, uses `uint16` below `65535` blocks (`< 256K`) and mandatorily `torch.int32`
        whenever `num_blocks >= 65535` or `seq_len_k >= 262_144`.
        """
        k_blocks = budget_tokens // self.r_block
        num_blocks = block_scores.shape[-1]
        out_dtype = (
            select_block_index_dtype(num_blocks, seq_len_k=seq_len_k) if compact_cache_dtype else torch.int32
        )
        if k_blocks <= 0 or num_blocks == 0:
            empty_shape = (*avail_mask.shape[:-1], 0)
            return (
                torch.empty(empty_shape, device=avail_mask.device, dtype=out_dtype),
                torch.empty(empty_shape, device=avail_mask.device, dtype=torch.bool),
            )

        k_eff = min(k_blocks, num_blocks)
        masked_scores = block_scores.masked_fill(~avail_mask, float("-inf"))
        sorted_vals, sorted_idx = torch.sort(masked_scores, dim=-1, descending=True, stable=True)
        top_vals = sorted_vals[..., :k_eff]
        top_idx = sorted_idx[..., :k_eff]
        valid_selected = torch.isfinite(top_vals)
        packed_idx = pack_block_indices(
            top_idx,
            num_blocks=num_blocks,
            seq_len_k=seq_len_k,
            valid_mask=valid_selected,
            prefer_int32=not compact_cache_dtype,
        )
        return packed_idx, valid_selected

    def _select_topk_blocks(
        self,
        block_scores: torch.Tensor,
        avail_mask: torch.Tensor,
        budget_tokens: int,
    ) -> torch.Tensor:
        """Select up to `budget_tokens // r_block` available blocks per GQA group, safe when `avail < k`."""
        k_blocks = budget_tokens // self.r_block
        num_blocks = block_scores.shape[-1]
        if k_blocks <= 0 or num_blocks == 0:
            return torch.zeros_like(avail_mask)

        top_idx, valid_selected = self._select_topk_block_indices(
            block_scores=block_scores,
            avail_mask=avail_mask,
            budget_tokens=budget_tokens,
            compact_cache_dtype=False,
        )
        return block_indices_to_mask(top_idx, valid_selected, num_blocks=num_blocks)

    def _blocks_to_token_mask(self, block_mask: torch.Tensor, seq_len_k: int) -> torch.Tensor:
        """Expand `[B, H_kv, N_q, num_blocks]` block mask to `[B, H_kv, N_q, seq_len_k]` token mask."""
        return block_mask.repeat_interleave(self.r_block, dim=-1)[..., :seq_len_k]

    @staticmethod
    def _exact_unbiased_lse_merge(
        o_a: torch.Tensor,
        lse_a: torch.Tensor,
        o_b: torch.Tensor,
        lse_b: torch.Tensor,
        has_b: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact NaN-safe FP32 unbiased (`bias=0.0`) online LSE merge of disjoint partitions `A` and `B`.

        Never touches `self.merge_bias` and never calls `self._lse_merge`, so Round-2+ merge telemetry
        hooks in training/eval remain 100% isolated to inter-round merges.
        """
        la = lse_a.float()
        lb = lse_b.float()
        has_a = torch.isfinite(la)
        valid_b = has_b & torch.isfinite(lb)
        both_valid = has_a & valid_b
        safe_la = torch.where(both_valid, la, torch.zeros_like(la))
        safe_lb = torch.where(both_valid, lb, torch.zeros_like(lb))
        omega_both = torch.sigmoid(safe_la - safe_lb)
        omega = torch.where(
            both_valid,
            omega_both,
            torch.where(valid_b, torch.zeros_like(la), torch.ones_like(la)),
        )
        omega_w = omega.unsqueeze(-1)
        o_merged = (omega_w * o_a.float() + (1.0 - omega_w) * o_b.float()).to(o_a.dtype)
        lse_both = torch.logaddexp(safe_la, safe_lb)
        lse_only_b = torch.where(valid_b, torch.where(valid_b, lb, torch.zeros_like(lb)), la)
        lse_merged = torch.where(both_valid, lse_both, lse_only_b)
        return o_merged, lse_merged

    def _lse_merge(
        self,
        o_acc: torch.Tensor,
        lse_acc: torch.Tensor,
        a_t: torch.Tensor,
        lse_t: torch.Tensor,
        has_st: torch.Tensor,
        r_idx: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """NaN-safe FP32 online LSE merge of `(o_acc, lse_acc)` with `(a_t, lse_t)`."""
        lse_acc = lse_acc.float()
        lse_t = lse_t.float()
        mult = float(r_idx) if self.progressive_lse else 1.0
        bias = (mult * self.merge_bias.float()).view(1, 1, self.num_attention_heads)
        has_acc = torch.isfinite(lse_acc)
        has_t = has_st & torch.isfinite(lse_t)
        both_valid = has_acc & has_t
        safe_lse_acc = torch.where(both_valid, lse_acc, torch.zeros_like(lse_acc))
        safe_lse_t = torch.where(both_valid, lse_t, torch.zeros_like(lse_t))
        omega_both = torch.sigmoid(safe_lse_acc - safe_lse_t - bias)
        omega = torch.where(
            both_valid,
            omega_both,
            torch.where(has_t, torch.zeros_like(lse_acc), torch.ones_like(lse_acc)),
        )
        omega_w = omega.unsqueeze(-1)
        o_next = (omega_w * o_acc.float() + (1.0 - omega_w) * a_t.float()).to(o_acc.dtype)
        lse_both = torch.logaddexp(safe_lse_acc, safe_lse_t + bias)
        lse_only_t = torch.where(has_t, torch.where(has_t, lse_t, torch.zeros_like(lse_t)) + bias, lse_acc)
        lse_next = torch.where(both_valid, lse_both, lse_only_t)
        return o_next, lse_next

    @staticmethod
    def _slice_q_dim2(t: torch.Tensor | None, cols: torch.Tensor) -> torch.Tensor | None:
        if t is None:
            return None
        if t.shape[2] == 1:
            return t
        return t[:, :, cols, :]

    # Denylist of known LoopAttention misuse/typo kwargs so HuggingFace DecoderLayer passthrough kwargs
    # (e.g. `output_hidden_states`, `position_ids`, `cache_position`, `use_cache`, ...) never break while
    # mistaken LoopAttention overrides fail fast with `TypeError`.
    _DISALLOWED_MISUSE_KWARGS: frozenset[str] = frozenset(
        {
            "q_positions",
            "q_pos",
            "past_len",
            "round_budget",
            "budgets",
            "B_1",
            "B_2",
            "B_total",
            "keep_masks",
            "num_round",
            "prefix_k_blocks",
            "enable_indexer_grad",
            "progressive_lse",
            "exact_qk_agg",
            "ablation",
            "bridge_input",
        }
    )

    def forward(
        self,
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
        """Forward pass of LoopAttention v1.2-prog.

        Args:
            hidden_states: Post-`input_layernorm` input `u_0` of shape `[B, N_q, d]`.
            position_embeddings: Optional `(cos, sin)` tuple each of shape `[1 or B, N_q, rotary_dim]`.
            attention_mask: Optional causal/padding mask (2D `[B, N_k]` or 4D `[B, 1/H, N_q, N_k]`).
            past_key_values: Optional HF `Cache` / `DynamicCache` instance (stateful decode).
            keep_mask: Optional BoolTensor `[B, N_q]`. Positions with `False` execute single-round
                `One-shot Top-B_total` (or `T=1` dense in `"dense"` mode); multi-round `T >= 2`
                executes ONLY on `keep_mask == True` positions.
            num_rounds: Optional override for `self.num_rounds` (e.g., `T`-extrapolation at test time).
            round_budgets: Optional per-call override sequence `(B_1, B_2, ...)` (e.g. iso-T3 `(256, 128, 128)`).
            prefix_kv: Optional functional prefix `(k_pre, v_pre)` each `[1 or B, H_kv, s_fork, d_h]`
                for differentiable prefix-state forking without HF `DynamicCache`.
            prefix_k_blocks_I: Optional functional prefix indexer block keys `[1 or B, num_pre_blocks, d_I]`
                (required when `prefix_kv` is passed with `router_type="indexer"` and `s_fork % r_block == 0`).
            return_prefix_state: If `True`, return `{"kv": (key_states, value_states), "k_blocks_I": k_blocks_I}`
                in the second tuple slot for functional prefix forking.
            return_indexer_scores: If `True`, include `"indexer_scores"` (and `"keep_cols"`) in the
                second tuple slot (preserving autograd when `enable_indexer_grad=True`).
        """
        misuse_kwargs = set(kwargs.keys()) & self._DISALLOWED_MISUSE_KWARGS
        if misuse_kwargs:
            raise TypeError(
                f"LoopAttention.forward() got disallowed/misspelled keyword argument(s): {sorted(misuse_kwargs)}"
            )
        u_0 = hidden_states
        bsz, seq_len_q, _ = u_0.shape
        rounds = self.num_rounds if num_rounds is None else num_rounds
        if rounds < 1:
            raise ValueError(f"num_rounds must be >= 1, got {rounds}")
        if past_key_values is not None and prefix_kv is not None:
            raise ValueError("Cannot pass both `past_key_values` and `prefix_kv` simultaneously")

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

        cos: torch.Tensor | None = None
        sin: torch.Tensor | None = None
        if position_embeddings is not None:
            cos, sin = position_embeddings
            q_1 = apply_partial_rope_single(q_1, cos, sin, unsqueeze_dim=1)
            key_states = apply_partial_rope_single(key_states, cos, sin, unsqueeze_dim=1)

        if prefix_kv is not None:
            k_pre, v_pre = prefix_kv
            if k_pre.shape[0] == 1 and bsz > 1:
                k_pre = k_pre.expand(bsz, -1, -1, -1)
                v_pre = v_pre.expand(bsz, -1, -1, -1)
            elif k_pre.shape[0] != bsz or v_pre.shape[0] != bsz:
                raise ValueError(
                    f"prefix_kv batch size ({k_pre.shape[0]}, {v_pre.shape[0]}) must be 1 or match B={bsz}"
                )
            key_states = torch.cat((k_pre.to(device=key_states.device, dtype=key_states.dtype), key_states), dim=2)
            value_states = torch.cat(
                (v_pre.to(device=value_states.device, dtype=value_states.dtype), value_states), dim=2
            )
        elif past_key_values is not None:
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx)

        seq_len_k = key_states.shape[2]
        past_len = seq_len_k - seq_len_q
        ext_mask = self._prepare_external_mask(attention_mask, bsz, seq_len_q, seq_len_k, q_1.dtype)

        if keep_mask is not None:
            keep_mask = keep_mask.to(device=u_0.device, dtype=torch.bool)
            if keep_mask.shape != (bsz, seq_len_q):
                raise ValueError(f"keep_mask shape {tuple(keep_mask.shape)} must match (B, N_q)=({bsz}, {seq_len_q})")

        k_blocks_I: torch.Tensor | None = None
        indexer_scores_out: list[torch.Tensor] = []
        loop_keep_cols: torch.Tensor | None = None

        # ---- Mode: dense ----
        if self.mode == "dense":
            q_pos = past_len + torch.arange(seq_len_q, device=u_0.device, dtype=torch.long)
            k_pos = torch.arange(seq_len_k, device=u_0.device, dtype=torch.long)
            causal_mask = (k_pos.unsqueeze(0) <= q_pos.unsqueeze(1))[None, None, :, :]

            o_1, lse_1 = self._masked_attention_with_lse(
                q_1, key_states, value_states, causal_mask, ext_mask
            )
            if rounds >= 2:
                if keep_mask is not None and not keep_mask.any():
                    o_acc = o_1
                elif keep_mask is None or keep_mask.all():
                    rms_q1 = torch.sqrt(
                        q_tilde_1.float().pow(2).mean(dim=-1, keepdim=True) + self.rms_norm_eps
                    ).to(q_tilde_1.dtype)
                    o_loop = o_1
                    lse_loop = lse_1
                    for r_idx in range(1, rounds):
                        c = self._compute_bridge_latent(o_loop, u_0)
                        q_t = self._update_query(q_tilde_1, rms_q1, c, r_idx, cos, sin)
                        a_t, lse_t = self._masked_attention_with_lse(
                            q_t, key_states, value_states, causal_mask, ext_mask
                        )
                        o_loop, lse_loop = self._lse_merge(
                            o_loop, lse_loop, a_t, lse_t, torch.isfinite(lse_t), r_idx=r_idx
                        )
                    o_acc = o_loop
                else:
                    keep_cols = torch.nonzero(keep_mask.any(dim=0), as_tuple=False).squeeze(-1)
                    loop_keep_cols = keep_cols
                    u_0_k = u_0[:, keep_cols, :]
                    q_tilde_1_k = q_tilde_1[:, keep_cols, :, :]
                    rms_q1_k = torch.sqrt(
                        q_tilde_1_k.float().pow(2).mean(dim=-1, keepdim=True) + self.rms_norm_eps
                    ).to(q_tilde_1_k.dtype)
                    cos_k = cos[:, keep_cols, :] if cos is not None else None
                    sin_k = sin[:, keep_cols, :] if sin is not None else None
                    causal_k = causal_mask[:, :, keep_cols, :]
                    ext_k = self._slice_q_dim2(ext_mask, keep_cols)

                    o_loop = o_1[:, keep_cols, :, :]
                    lse_loop = lse_1[:, keep_cols, :]
                    for r_idx in range(1, rounds):
                        c = self._compute_bridge_latent(o_loop, u_0_k)
                        q_t = self._update_query(q_tilde_1_k, rms_q1_k, c, r_idx, cos_k, sin_k)
                        a_t, lse_t = self._masked_attention_with_lse(
                            q_t, key_states, value_states, causal_k, ext_k
                        )
                        o_loop, lse_loop = self._lse_merge(
                            o_loop, lse_loop, a_t, lse_t, torch.isfinite(lse_t), r_idx=r_idx
                        )
                    o_k_buf = o_1.index_copy(1, keep_cols, o_loop)
                    if bsz == 1 or bool((keep_mask == keep_mask[:1]).all().item()):
                        o_acc = o_k_buf
                    else:
                        o_acc = torch.where(keep_mask[:, :, None, None], o_k_buf, o_1)
            else:
                o_acc = o_1

        # ---- Sparse modes: one_shot_sparse or disjoint_loop_sparse ----
        else:
            ext_valid_tok: torch.Tensor | None = None
            pad_left: torch.Tensor | None = None
            if ext_mask is not None:
                if ext_mask.shape[1] == self.num_attention_heads:
                    ext_valid_tok = (
                        (ext_mask > -1e4)
                        .view(bsz, self.num_key_value_heads, self.num_key_value_groups, seq_len_q, seq_len_k)
                        .any(dim=2)
                    )
                elif ext_mask.shape[1] == self.num_key_value_heads:
                    ext_valid_tok = ext_mask > -1e4
                else:
                    ext_valid_tok = (ext_mask > -1e4).expand(bsz, self.num_key_value_heads, seq_len_q, seq_len_k)

                key_any_valid = ext_valid_tok.any(dim=(1, 2))  # [B, seq_len_k]
                if not bool(key_any_valid[:, 0].all().item()):
                    has_any = key_any_valid.any(dim=-1)
                    cand_pad = torch.where(
                        has_any,
                        key_any_valid.to(torch.int64).argmax(dim=-1),
                        torch.zeros((bsz,), device=u_0.device, dtype=torch.long),
                    )
                    if bool((cand_pad > 0).any().item()):
                        pad_left = cand_pad

            if past_key_values is not None:
                pad_cache = getattr(past_key_values, "_loop_pad_left_cache", None)
                if pad_cache is None:
                    pad_cache = {}
                    setattr(past_key_values, "_loop_pad_left_cache", pad_cache)
                if past_len == 0:
                    pad_cache[self.layer_idx] = pad_left.detach() if pad_left is not None else None
                elif pad_left is None:
                    cached_pad = pad_cache.get(self.layer_idx, None)
                    if cached_pad is not None and cached_pad.shape[0] == bsz:
                        pad_left = cached_pad.to(device=u_0.device, dtype=torch.long)

            fixed_token_mask, cand_block_mask = build_partition_masks(
                seq_len_q=seq_len_q,
                r_block=self.r_block,
                n_sink=self.n_sink,
                w_local=self.w_local,
                seq_len_k=seq_len_k,
                device=u_0.device,
                past_len=past_len,
                pad_left=pad_left,
            )
            num_blocks = cand_block_mask.shape[-1]
            fixed_4d = fixed_token_mask[:, None, :, :] if fixed_token_mask.ndim == 3 else fixed_token_mask[None, None, :, :]
            cand_expand = (
                cand_block_mask[:, None, :, :].expand(bsz, self.num_key_value_heads, seq_len_q, num_blocks)
                if cand_block_mask.ndim == 3
                else cand_block_mask[None, None, :, :].expand(bsz, self.num_key_value_heads, seq_len_q, num_blocks)
            )

            if ext_valid_tok is not None:
                padded_len = num_blocks * self.r_block
                if padded_len > seq_len_k:
                    ext_valid_pad = F.pad(ext_valid_tok, (0, padded_len - seq_len_k), value=False)
                else:
                    ext_valid_pad = ext_valid_tok
                ext_valid_blk = ext_valid_pad.view(
                    bsz, self.num_key_value_heads, seq_len_q, num_blocks, self.r_block
                ).any(dim=-1)
                cand_expand = cand_expand & ext_valid_blk

            # Prepare Round-1 routing scores
            if self.router_type == "exact_qk":
                scores_1 = self._compute_exact_qk_block_scores(
                    q_1,
                    key_states,
                    ext_valid_tok=ext_valid_tok,
                    past_len=past_len,
                )
                q1_tilde_I = None
            elif self.router_type == "indexer":
                assert self.indexer is not None
                new_key_valid_mask = (
                    ext_valid_tok[:, :, :, past_len:].any(dim=(1, 2)) if ext_valid_tok is not None else None
                )
                idx_ctx = contextlib.nullcontext() if self.enable_indexer_grad else torch.no_grad()
                u_0_idx = u_0.detach()
                with idx_ctx:
                    q1_tilde_I = self.indexer.compute_q1_tilde(u_0_idx)
                    if prefix_kv is not None:
                        if prefix_k_blocks_I is None:
                            raise ValueError(
                                "prefix_k_blocks_I must be provided when using prefix_kv with router_type='indexer'"
                            )
                        if past_len != prefix_k_blocks_I.shape[1] * self.r_block:
                            raise ValueError(
                                f"past_len ({past_len}) must equal prefix_k_blocks_I.shape[1] * r_block "
                                f"({prefix_k_blocks_I.shape[1] * self.r_block})"
                            )
                        pre_k_blk = prefix_k_blocks_I
                        if pre_k_blk.shape[0] == 1 and bsz > 1:
                            pre_k_blk = pre_k_blk.expand(bsz, -1, -1)
                        elif pre_k_blk.shape[0] != bsz:
                            raise ValueError(
                                f"prefix_k_blocks_I batch size ({pre_k_blk.shape[0]}) must be 1 or match B={bsz}"
                            )
                        k_blocks_new = self.indexer.compute_k_blocks(
                            u_0_idx, position_embeddings, key_valid_mask=new_key_valid_mask
                        )
                        k_blocks_I = torch.cat(
                            (pre_k_blk.to(device=k_blocks_new.device, dtype=k_blocks_new.dtype), k_blocks_new),
                            dim=1,
                        )
                    elif past_key_values is not None:
                        cache_dict = getattr(past_key_values, "_loop_indexer_k_cache", None)
                        if cache_dict is None:
                            cache_dict = {}
                            setattr(past_key_values, "_loop_indexer_k_cache", cache_dict)
                        if past_len == 0:
                            prev_state = None
                        else:
                            prev_state = cache_dict.get(self.layer_idx, None)
                            if prev_state is None:
                                if (
                                    prefix_k_blocks_I is not None
                                    and past_len == prefix_k_blocks_I.shape[1] * self.r_block
                                ):
                                    empty_tail = u_0_idx.new_empty(
                                        (prefix_k_blocks_I.shape[0], 0, self.indexer.indexer_head_dim)
                                    )
                                    empty_valid = torch.empty(
                                        (prefix_k_blocks_I.shape[0], 0), device=u_0.device, dtype=torch.bool
                                    )
                                    prev_state = (prefix_k_blocks_I, empty_tail, empty_valid)
                                else:
                                    raise ValueError(
                                        "past_key_values has past_len > 0 without cached BlockIndexer state; "
                                        "populate past_key_values through LoopAttention.forward or pass prefix_k_blocks_I"
                                    )
                            else:
                                cached_len = prev_state[0].shape[1] * self.r_block + prev_state[1].shape[1]
                                if cached_len != past_len:
                                    raise ValueError(
                                        f"Cached BlockIndexer length ({cached_len}) != past_len ({past_len})"
                                    )
                        k_blocks_I, next_state = self.indexer.compute_k_blocks_incremental(
                            u_0_idx,
                            position_embeddings,
                            prev_state=prev_state,
                            key_valid_mask=new_key_valid_mask,
                        )
                        cache_dict[self.layer_idx] = next_state
                    else:
                        if past_len > 0:
                            raise ValueError(
                                f"past_len={past_len} > 0 in indexer mode requires prefix_k_blocks_I or past_key_values"
                            )
                        k_blocks_I = self.indexer.compute_k_blocks(
                            u_0_idx, position_embeddings, key_valid_mask=new_key_valid_mask
                        )
                    scores_1 = self.indexer.score(
                        q1_tilde_I,
                        k_blocks_I,
                        c_sg=None,
                        position_embeddings=position_embeddings,
                        round_idx=0,
                    )
                if return_indexer_scores:
                    indexer_scores_out.append(scores_1)
            else:
                raise ValueError(f"Unknown router_type={self.router_type}")

            def _run_one_shot(cols: torch.Tensor | None = None) -> torch.Tensor:
                if cols is None:
                    sc1 = scores_1
                    ce = cand_expand
                    fm = fixed_4d
                    q1_sub = q_1
                    em = ext_mask
                else:
                    sc1 = scores_1[:, :, cols, :]
                    ce = cand_expand[:, :, cols, :]
                    fm = fixed_4d[:, :, cols, :]
                    q1_sub = q_1[:, :, cols, :]
                    em = self._slice_q_dim2(ext_mask, cols)
                sel_full = self._select_topk_blocks(sc1, ce, self.B_total)
                tok_mask = fm | self._blocks_to_token_mask(sel_full, seq_len_k)
                out_os, _ = self._masked_attention_with_lse(q1_sub, key_states, value_states, tok_mask, em)
                return out_os

            def _run_disjoint_loop(cols: torch.Tensor | None = None) -> torch.Tensor:
                if cols is None:
                    n_sub = seq_len_q
                    u_0_sub = u_0
                    q_tilde_1_sub = q_tilde_1
                    q_1_sub = q_1
                    cos_sub, sin_sub = cos, sin
                    pos_emb_sub = position_embeddings
                    fm_sub = fixed_4d
                    cand_sub = cand_expand
                    ext_mask_sub = ext_mask
                    ext_valid_sub = ext_valid_tok
                    scores_1_sub = scores_1
                    q1_tilde_I_sub = q1_tilde_I
                    q_pos_sub: torch.Tensor | None = None
                else:
                    n_sub = int(cols.numel())
                    u_0_sub = u_0[:, cols, :]
                    q_tilde_1_sub = q_tilde_1[:, cols, :, :]
                    q_1_sub = q_1[:, :, cols, :]
                    cos_sub = cos[:, cols, :] if cos is not None else None
                    sin_sub = sin[:, cols, :] if sin is not None else None
                    pos_emb_sub = (cos_sub, sin_sub) if (cos_sub is not None and sin_sub is not None) else None
                    fm_sub = fixed_4d[:, :, cols, :]
                    cand_sub = cand_expand[:, :, cols, :]
                    ext_mask_sub = self._slice_q_dim2(ext_mask, cols)
                    ext_valid_sub = self._slice_q_dim2(ext_valid_tok, cols)
                    scores_1_sub = scores_1[:, :, cols, :]
                    q1_tilde_I_sub = q1_tilde_I[:, cols, :, :] if q1_tilde_I is not None else None
                    q_pos_sub = past_len + cols

                b1 = (
                    self.B_total
                    if self.ablation == "locked_index"
                    else self.get_round_budget(0, num_rounds=rounds, round_budgets=round_budgets)
                )
                s1_mask = self._select_topk_blocks(scores_1_sub, cand_sub, b1)
                rem_tok_1 = self._blocks_to_token_mask(s1_mask, seq_len_k)
                tok_mask_1 = fm_sub | rem_tok_1
                use_remote_only = (self.bridge_input == "remote_only") and (rounds >= 2)
                if use_remote_only:
                    o_fixed, lse_fixed = self._masked_attention_with_lse(
                        q_1_sub, key_states, value_states, fm_sub, ext_mask_sub
                    )
                    o_rem_1, lse_rem_1 = self._masked_attention_with_lse(
                        q_1_sub, key_states, value_states, rem_tok_1, ext_mask_sub
                    )
                    has_s1_kv = s1_mask.any(dim=-1)  # [B, H_kv, n_sub]
                    has_s1 = (
                        has_s1_kv.unsqueeze(2)
                        .expand(bsz, self.num_key_value_heads, self.num_key_value_groups, n_sub)
                        .reshape(bsz, self.num_attention_heads, n_sub)
                        .transpose(1, 2)
                        .contiguous()
                    )
                    has_s1_valid = has_s1 & torch.isfinite(lse_rem_1)
                    o_loop, lse_loop = self._exact_unbiased_lse_merge(
                        o_fixed, lse_fixed, o_rem_1, lse_rem_1, has_s1_valid
                    )
                    o_bridge = torch.where(has_s1_valid.unsqueeze(-1), o_rem_1, torch.zeros_like(o_rem_1))
                else:
                    o_loop, lse_loop = self._masked_attention_with_lse(
                        q_1_sub, key_states, value_states, tok_mask_1, ext_mask_sub
                    )
                    o_bridge = o_loop

                if rounds >= 2:
                    rms_q1 = torch.sqrt(
                        q_tilde_1_sub.float().pow(2).mean(dim=-1, keepdim=True) + self.rms_norm_eps
                    ).to(q_tilde_1_sub.dtype)
                    excluded = s1_mask
                    idx_ctx = contextlib.nullcontext() if self.enable_indexer_grad else torch.no_grad()

                    for r_idx in range(1, rounds):
                        c = self._compute_bridge_latent(o_bridge, u_0_sub)
                        q_t = self._update_query(q_tilde_1_sub, rms_q1, c, r_idx, cos_sub, sin_sub)

                        if self.ablation == "locked_index":
                            tok_mask_t = tok_mask_1
                            has_st = torch.ones_like(lse_loop, dtype=torch.bool)
                        else:
                            if self.router_type == "exact_qk":
                                scores_t = self._compute_exact_qk_block_scores(
                                    q_t,
                                    key_states,
                                    ext_valid_tok=ext_valid_sub,
                                    past_len=past_len if q_pos_sub is None else None,
                                    q_positions=q_pos_sub,
                                )
                            else:
                                assert self.indexer is not None and q1_tilde_I_sub is not None and k_blocks_I is not None
                                with idx_ctx:
                                    scores_t = self.indexer.score(
                                        q1_tilde_I_sub,
                                        k_blocks_I,
                                        c_sg=c.detach(),
                                        position_embeddings=pos_emb_sub,
                                        round_idx=r_idx,
                                    )
                                if return_indexer_scores:
                                    indexer_scores_out.append(scores_t)

                            bt = self.get_round_budget(r_idx, num_rounds=rounds, round_budgets=round_budgets)
                            avail_t = cand_sub & (~excluded)
                            st_mask = self._select_topk_blocks(scores_t, avail_t, bt)
                            excluded = excluded | st_mask

                            # Round t >= 2 in Mode I attends ONLY over Expand(S_t) (never F(i))
                            tok_mask_t = self._blocks_to_token_mask(st_mask, seq_len_k)
                            has_st_kv = st_mask.any(dim=-1)  # [B, H_kv, n_sub]
                            has_st = (
                                has_st_kv.unsqueeze(2)
                                .expand(bsz, self.num_key_value_heads, self.num_key_value_groups, n_sub)
                                .reshape(bsz, self.num_attention_heads, n_sub)
                                .transpose(1, 2)
                                .contiguous()
                            )

                        a_t, lse_t = self._masked_attention_with_lse(
                            q_t, key_states, value_states, tok_mask_t, ext_mask_sub
                        )
                        has_st = has_st & torch.isfinite(lse_t)
                        o_loop, lse_loop = self._lse_merge(o_loop, lse_loop, a_t, lse_t, has_st, r_idx=r_idx)
                        if use_remote_only:
                            o_bridge = torch.where(has_st.unsqueeze(-1), a_t, torch.zeros_like(a_t))
                        else:
                            o_bridge = o_loop

                return o_loop

            if self.mode == "one_shot_sparse":
                o_acc = _run_one_shot(None)
            elif self.mode == "disjoint_loop_sparse":
                if keep_mask is None or keep_mask.all():
                    o_acc = _run_disjoint_loop(None)
                elif not keep_mask.any():
                    o_acc = _run_one_shot(None)
                    loop_keep_cols = torch.empty(0, device=u_0.device, dtype=torch.long)
                else:
                    keep_cols = torch.nonzero(keep_mask.any(dim=0), as_tuple=False).squeeze(-1)
                    false_cols = torch.nonzero((~keep_mask).any(dim=0), as_tuple=False).squeeze(-1)
                    loop_keep_cols = keep_cols

                    o_false = _run_one_shot(false_cols)
                    o_keep = _run_disjoint_loop(keep_cols)

                    if keep_cols.numel() + false_cols.numel() == seq_len_q:
                        # Uniform mask across batch: disjoint columns
                        if (
                            false_cols.numel() > 0
                            and keep_cols.numel() > 0
                            and int(false_cols[0].item()) == 0
                            and int(false_cols[-1].item()) + 1 == int(keep_cols[0].item())
                            and int(keep_cols[-1].item()) == seq_len_q - 1
                        ):
                            o_acc = torch.cat((o_false, o_keep), dim=1)
                        else:
                            base = torch.zeros(
                                (bsz, seq_len_q, self.num_attention_heads, self.head_dim),
                                device=u_0.device,
                                dtype=o_keep.dtype,
                            )
                            o_acc = base.index_copy(1, false_cols, o_false).index_copy(1, keep_cols, o_keep)
                    else:
                        # Heterogeneous mask across batch rows (e.g., per-branch s_k in prefix forking)
                        base = torch.zeros(
                            (bsz, seq_len_q, self.num_attention_heads, self.head_dim),
                            device=u_0.device,
                            dtype=o_keep.dtype,
                        )
                        o_f_buf = base.index_copy(1, false_cols, o_false)
                        o_k_buf = base.index_copy(1, keep_cols, o_keep)
                        o_acc = torch.where(keep_mask[:, :, None, None], o_k_buf, o_f_buf)
            else:
                raise ValueError(f"Unknown mode={self.mode}")

        o_flat = o_acc.reshape(bsz, seq_len_q, self.num_attention_heads * self.head_dim)
        if self.enable_output_gate:
            assert z_1 is not None
            gated = o_flat * torch.sigmoid(z_1.reshape(bsz, seq_len_q, self.num_attention_heads * self.head_dim))
        else:
            gated = o_flat
        attn_output = self.o_proj(gated)

        if return_prefix_state or return_indexer_scores:
            aux: dict[str, Any] = {}
            if return_prefix_state:
                aux["kv"] = (key_states, value_states)
                aux["k_blocks_I"] = k_blocks_I
            if return_indexer_scores:
                aux["indexer_scores"] = indexer_scores_out
                aux["keep_cols"] = loop_keep_cols
            return attn_output, aux
        return attn_output, None
