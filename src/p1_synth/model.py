"""Hybrid Local/Global LoopAttention (v1.2) model and surgical ablations for P1."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import (
    FACT_END,
    FACT_LEN,
    FACT_START,
    GUARD_END,
    GUARD_START,
    NUM_FACTS,
    NUM_QUERIES,
    NUM_SINKS,
    PAD_START,
    QUERY_END,
    QUERY_LEN,
    QUERY_START,
    SEQ_LEN,
    VOCAB_SIZE,
)

ModelVariant = Literal[
    "dense_1r",
    "dense_loop",
    "M1_oneshot",
    "M2_locked",
    "M3_parallel2g",
    "M4_ours_v12",
    "M5_headonly",
    "mura",
]
LocalMode = Literal["sep_isolated", "unmasked_swa_w4"]
ArchVariant = Literal["standard", "plus1_sparse_layer"]


@dataclass
class P1ModelConfig:
    """Architecture and v1.2 sparse routing configuration for P1."""

    vocab_size: int = VOCAB_SIZE
    seq_len: int = SEQ_LEN
    d_model: int = 128
    num_q_heads: int = 8
    num_kv_heads: int = 2
    head_dim: int = 32
    local_rotary_dim: int = 32
    global_rotary_dim: int = 0
    rotary_dim: int | None = None
    rope_theta: float = 10000.0
    d_ff: int = 384
    rms_norm_eps: float = 1e-6
    num_macro_blocks: int = 1
    local_layers_per_block: int = 2
    local_mode: LocalMode = "sep_isolated"
    swa_window: int = 4
    n_sink: int = NUM_SINKS
    w_local: int = 16
    r_block: int = 4
    b_total_tokens: int = 16
    b_1_tokens: int | None = None
    b_2_tokens: int | None = None
    r_bridge: int = 32
    variant: ModelVariant = "M4_ours_v12"
    arch_variant: ArchVariant = "standard"

    def __post_init__(self) -> None:
        if self.rotary_dim is not None:
            self.local_rotary_dim = self.rotary_dim
            self.global_rotary_dim = self.rotary_dim
        if self.num_q_heads % self.num_kv_heads != 0:
            raise ValueError("num_q_heads must be divisible by num_kv_heads")
        if self.r_block not in (1, 4):
            raise ValueError(f"r_block must be 1 or 4, got {self.r_block}")
        if self.seq_len % self.r_block != 0:
            raise ValueError("seq_len must be divisible by r_block")
        if self.b_1_tokens is None:
            self.b_1_tokens = self.b_total_tokens // 2
        if self.b_2_tokens is None:
            self.b_2_tokens = self.b_total_tokens - self.b_1_tokens
        if self.b_1_tokens % self.r_block != 0 or self.b_2_tokens % self.r_block != 0:
            raise ValueError("b_1_tokens and b_2_tokens must be divisible by r_block")
        if self.b_total_tokens % self.r_block != 0:
            raise ValueError("b_total_tokens must be divisible by r_block")

    @property
    def group_size(self) -> int:
        return self.num_q_heads // self.num_kv_heads

    @property
    def num_blocks(self) -> int:
        return self.seq_len // self.r_block

    @property
    def b_total_blocks(self) -> int:
        return self.b_total_tokens // self.r_block

    @property
    def b_1_blocks(self) -> int:
        assert self.b_1_tokens is not None
        return self.b_1_tokens // self.r_block

    @property
    def b_2_blocks(self) -> int:
        assert self.b_2_tokens is not None
        return self.b_2_tokens // self.r_block

    @property
    def default_num_rounds(self) -> int:
        if self.variant in ("dense_1r", "M1_oneshot"):
            return 1
        return 2


class Qwen3_5RMSNorm(nn.Module):
    """Zero-centered RMSNorm: x * rsqrt(mean(x^2) + eps) * (1 + weight)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        normed = x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * (1.0 + self.weight.float())).to(x.dtype)


def rms_no_param(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Parameter-free RMS magnitude along the last dimension (returned in FP32)."""
    x_fp32 = x.float()
    return torch.sqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + eps)


def nrm_no_param(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Parameter-free RMS normalization along the last dimension."""
    x_fp32 = x.float()
    normed = x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + eps)
    return normed.to(x.dtype)


class PartialRotaryEmbedding(nn.Module):
    """Partial RoPE rotating only the first rotary_dim dimensions per head (0 = pure NoPE)."""

    def __init__(self, rotary_dim: int, max_seq_len: int = SEQ_LEN, theta: float = 10000.0) -> None:
        super().__init__()
        if rotary_dim % 2 != 0:
            raise ValueError(f"rotary_dim must be even, got {rotary_dim}")
        self.rotary_dim = rotary_dim
        if rotary_dim > 0:
            inv_freq = 1.0 / (theta ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim))
            positions = torch.arange(max_seq_len, dtype=torch.float32)
            freqs = torch.outer(positions, inv_freq)  # [N, rotary_dim // 2]
            emb = torch.cat([freqs, freqs], dim=-1)  # [N, rotary_dim]
            self.register_buffer("cos_cached", emb.cos(), persistent=False)
            self.register_buffer("sin_cached", emb.sin(), persistent=False)

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        half = x.shape[-1] // 2
        return torch.cat([-x[..., half:], x[..., :half]], dim=-1)

    def forward(self, x: torch.Tensor, pos_ids: torch.Tensor | None = None) -> torch.Tensor:
        if self.rotary_dim == 0:
            return x
        # x: [B, N, H, d_h]
        n = x.shape[1]
        if pos_ids is None:
            cos = self.cos_cached[:n].view(1, n, 1, self.rotary_dim)
            sin = self.sin_cached[:n].view(1, n, 1, self.rotary_dim)
        else:
            cos = self.cos_cached[pos_ids].view(1, pos_ids.numel(), 1, self.rotary_dim)
            sin = self.sin_cached[pos_ids].view(1, pos_ids.numel(), 1, self.rotary_dim)
        x_rot = x[..., : self.rotary_dim].float()
        rotated = (x_rot * cos + self._rotate_half(x_rot) * sin).to(x.dtype)
        if self.rotary_dim == x.shape[-1]:
            return rotated
        return torch.cat([rotated, x[..., self.rotary_dim :]], dim=-1)


class SwiGLU(nn.Module):
    """Standard SwiGLU feed-forward block."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


def build_p1_masks(cfg: P1ModelConfig) -> dict[str, torch.Tensor]:
    """Build exact leak-free masks for P1 local and global attention layers."""
    n = cfg.seq_len
    idx = torch.arange(n, dtype=torch.long)
    row = idx.unsqueeze(1)
    col = idx.unsqueeze(0)

    # 1. Global query-isolated validity mask:
    #    - Doc [0..1827]: causal within [0..1827]
    #    - Query m [1828+8m..1835+8m]: attends to doc [0..1827] AND causally within own query m
    #    - Pad [1956..2047]: attends to sinks [0..3] (no NaN, never affects queries or loss)
    valid_mask = torch.zeros((n, n), dtype=torch.bool)
    doc_causal = (row < GUARD_END) & (col <= row)
    valid_mask |= doc_causal

    for m in range(NUM_QUERIES):
        q_lo = QUERY_START + m * QUERY_LEN
        q_hi = q_lo + QUERY_LEN
        q_row = (row >= q_lo) & (row < q_hi)
        valid_mask |= q_row & ((col < GUARD_END) | ((col >= q_lo) & (col <= row)))

    valid_mask |= (row >= PAD_START) & (col < cfg.n_sink)

    # 2. Local attention mask
    if cfg.local_mode == "sep_isolated":
        local_mask = torch.zeros((n, n), dtype=torch.bool)
        # Sinks [0..3]
        local_mask |= (row < FACT_START) & (col <= row)
        # 448 isolated 4-token facts [4..1795]
        for f in range(NUM_FACTS):
            f_lo = FACT_START + f * FACT_LEN
            f_hi = f_lo + FACT_LEN
            local_mask |= (row >= f_lo) & (row < f_hi) & (col >= f_lo) & (col <= row)
        # Guard [1796..1827]
        local_mask |= (row >= GUARD_START) & (row < GUARD_END) & (col >= GUARD_START) & (col <= row)
        # 16 isolated 8-token queries [1828..1955]
        for m in range(NUM_QUERIES):
            q_lo = QUERY_START + m * QUERY_LEN
            q_hi = q_lo + QUERY_LEN
            local_mask |= (row >= q_lo) & (row < q_hi) & (col >= q_lo) & (col <= row)
        # Pad [1956..2047]
        local_mask |= (row >= PAD_START) & (col == row)
    elif cfg.local_mode == "unmasked_swa_w4":
        # Sliding window causal ONLY on document tokens [0..1827]; queries [1828..1955] stay strictly isolated
        local_mask = torch.zeros((n, n), dtype=torch.bool)
        local_mask |= (row < GUARD_END) & (col <= row) & (col >= row - cfg.swa_window + 1)
        for m in range(NUM_QUERIES):
            q_lo = QUERY_START + m * QUERY_LEN
            q_hi = q_lo + QUERY_LEN
            local_mask |= (row >= q_lo) & (row < q_hi) & (col >= q_lo) & (col <= row)
        local_mask |= (row >= PAD_START) & (col == row)
    else:
        raise ValueError(f"Unknown local_mode: {cfg.local_mode}")

    # 3. Fixed global set F(i) = (S_sink(i) U W_local(i)) & valid_mask
    sink_win = (col <= row) & (col < cfg.n_sink)
    local_win = (col <= row) & (col >= row - cfg.w_local + 1)
    fixed_mask = (sink_win | local_win) & valid_mask

    # 4. Candidate remote micro-block set C(i):
    #    b >= ceil(n_sink / r_block) AND (b+1)*r - 1 < i - w_local + 1 AND all tokens in block b are valid
    num_blocks = cfg.num_blocks
    r = cfg.r_block
    blk_idx = torch.arange(num_blocks, dtype=torch.long).unsqueeze(0)  # [1, num_blocks]
    min_blk = math.ceil(cfg.n_sink / r)
    blk_end = (blk_idx + 1) * r - 1
    blk_valid_toks = valid_mask.view(n, num_blocks, r).all(dim=-1)  # [N, num_blocks]
    cand_block_mask = (blk_idx >= min_blk) & (blk_end < (row - cfg.w_local + 1)) & blk_valid_toks

    # 5. Keep mask: T>=2 multi-round execution ONLY on queries [1828..1955]
    keep_mask = torch.zeros(n, dtype=torch.bool)
    keep_mask[QUERY_START:QUERY_END] = True

    return {
        "local_mask": local_mask,
        "valid_mask": valid_mask,
        "fixed_mask": fixed_mask,
        "cand_block_mask": cand_block_mask,
        "keep_mask": keep_mask,
    }


def _attn_lse(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_mask: torch.Tensor,
    log_scale: torch.Tensor,
    return_scores: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """GQA attention using native dtype Tensor Core matmuls and FP32 LSE/softmax.

    q: [B, H_q, M, d_h]
    k: [B, H_q, N, d_h]
    v: [B, H_q, N, d_h]
    attn_mask: broadcastable to [B, H_q, M, N]
    log_scale: [H_q]
    """
    scale = torch.exp(log_scale.float()).view(1, -1, 1, 1)
    scores = torch.matmul(q, k.transpose(-2, -1)).float() * scale  # [B, H_q, M, N]
    masked_scores = scores.masked_fill(~attn_mask, float("-inf"))
    lse = torch.logsumexp(masked_scores, dim=-1)  # [B, H_q, M]
    probs = torch.softmax(masked_scores, dim=-1)  # [B, H_q, M, N]
    out = torch.matmul(probs.to(v.dtype), v)  # [B, H_q, M, d_h]
    out = out.permute(0, 2, 1, 3).contiguous()  # [B, M, H_q, d_h]
    lse = lse.permute(0, 2, 1).contiguous()  # [B, M, H_q]
    return out, lse, scores if return_scores else None


class P1LocalAttention(nn.Module):
    """Intra-fact [SEP]-masked (or SWA) GQA local attention with Qwen3.5 gating & partial RoPE."""

    def __init__(self, cfg: P1ModelConfig, rope: PartialRotaryEmbedding) -> None:
        super().__init__()
        self.cfg = cfg
        self.rope = rope
        self.input_norm = Qwen3_5RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.q_proj = nn.Linear(cfg.d_model, cfg.num_q_heads * cfg.head_dim * 2, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.num_kv_heads * cfg.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.num_kv_heads * cfg.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.num_q_heads * cfg.head_dim, cfg.d_model, bias=False)
        self.q_norm = Qwen3_5RMSNorm(cfg.head_dim, eps=cfg.rms_norm_eps)
        self.k_norm = Qwen3_5RMSNorm(cfg.head_dim, eps=cfg.rms_norm_eps)
        self.log_scale = nn.Parameter(
            torch.full((cfg.num_q_heads,), math.log(1.0 / math.sqrt(cfg.head_dim)))
        )
        # Precomputed small causal masks for block-exact sep_isolated local attention
        self.register_buffer("_causal_4", torch.tril(torch.ones((4, 4), dtype=torch.bool)), persistent=False)
        self.register_buffer("_causal_8", torch.tril(torch.ones((8, 8), dtype=torch.bool)), persistent=False)
        self.register_buffer("_causal_32", torch.tril(torch.ones((32, 32), dtype=torch.bool)), persistent=False)

    def _chunk_causal_attn(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Exact causal attention on small segment [B_seg, L, H_q, d_h]."""
        b_seg, seg_len, hq, dh = q.shape
        out, _lse, _ = _attn_lse(
            q=q.permute(0, 2, 1, 3),
            k=k.permute(0, 2, 1, 3),
            v=v.permute(0, 2, 1, 3),
            attn_mask=mask.view(1, 1, seg_len, seg_len),
            log_scale=self.log_scale,
        )
        return out  # [B_seg, L, H_q, d_h]

    def forward(self, x: torch.Tensor, local_mask: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        hq, hkv, dh = self.cfg.num_q_heads, self.cfg.num_kv_heads, self.cfg.head_dim
        u0 = self.input_norm(x)

        q_all = self.q_proj(u0).view(bsz, seqlen, hq, 2 * dh)
        q_tilde, z = q_all.chunk(2, dim=-1)
        q_normed = self.q_norm(q_tilde)
        k_normed = self.k_norm(self.k_proj(u0).view(bsz, seqlen, hkv, dh))
        v = self.v_proj(u0).view(bsz, seqlen, hkv, dh)

        if self.cfg.local_mode == "sep_isolated" and seqlen == SEQ_LEN:
            k_exp = k_normed.unsqueeze(3).expand(bsz, seqlen, hkv, self.cfg.group_size, dh).reshape(
                bsz, seqlen, hq, dh
            )
            v_exp = v.unsqueeze(3).expand(bsz, seqlen, hkv, self.cfg.group_size, dh).reshape(bsz, seqlen, hq, dh)

            # Translation-invariant local RoPE (pos 0..3 inside each fact, 0..7 inside each query)
            q_sink = self.rope(q_normed[:, :FACT_START])
            k_sink = self.rope(k_exp[:, :FACT_START])
            out_sink = self._chunk_causal_attn(q_sink, k_sink, v_exp[:, :FACT_START], self._causal_4)

            q_facts = self.rope(q_normed[:, FACT_START:FACT_END].reshape(bsz * NUM_FACTS, FACT_LEN, hq, dh))
            k_facts = self.rope(k_exp[:, FACT_START:FACT_END].reshape(bsz * NUM_FACTS, FACT_LEN, hq, dh))
            out_facts = self._chunk_causal_attn(
                q_facts,
                k_facts,
                v_exp[:, FACT_START:FACT_END].reshape(bsz * NUM_FACTS, FACT_LEN, hq, dh),
                self._causal_4,
            ).reshape(bsz, NUM_FACTS * FACT_LEN, hq, dh)

            q_guard = self.rope(q_normed[:, GUARD_START:GUARD_END])
            k_guard = self.rope(k_exp[:, GUARD_START:GUARD_END])
            out_guard = self._chunk_causal_attn(
                q_guard, k_guard, v_exp[:, GUARD_START:GUARD_END], self._causal_32
            )

            q_queries = self.rope(q_normed[:, QUERY_START:QUERY_END].reshape(bsz * NUM_QUERIES, QUERY_LEN, hq, dh))
            k_queries = self.rope(k_exp[:, QUERY_START:QUERY_END].reshape(bsz * NUM_QUERIES, QUERY_LEN, hq, dh))
            out_queries = self._chunk_causal_attn(
                q_queries,
                k_queries,
                v_exp[:, QUERY_START:QUERY_END].reshape(bsz * NUM_QUERIES, QUERY_LEN, hq, dh),
                self._causal_8,
            ).reshape(bsz, NUM_QUERIES * QUERY_LEN, hq, dh)

            out_pad = v_exp[:, PAD_START:]
            out = torch.cat([out_sink, out_facts, out_guard, out_queries, out_pad], dim=1)
        else:
            q = self.rope(q_normed)
            k = self.rope(k_normed)
            k_exp = k.unsqueeze(3).expand(bsz, seqlen, hkv, self.cfg.group_size, dh).reshape(bsz, seqlen, hq, dh)
            v_exp = v.unsqueeze(3).expand(bsz, seqlen, hkv, self.cfg.group_size, dh).reshape(bsz, seqlen, hq, dh)
            q_scaled = q.permute(0, 2, 1, 3) * torch.exp(self.log_scale.float()).to(q.dtype).view(1, hq, 1, 1)
            out_sdpa = F.scaled_dot_product_attention(
                q_scaled,
                k_exp.permute(0, 2, 1, 3),
                v_exp.permute(0, 2, 1, 3),
                attn_mask=local_mask.view(1, 1, seqlen, seqlen),
                scale=1.0,
            )
            out = out_sdpa.permute(0, 2, 1, 3).contiguous()

        gated = torch.sigmoid(z) * out
        return x + self.o_proj(gated.reshape(bsz, seqlen, hq * dh))


class P1GlobalLoopAttention(nn.Module):
    """Self-contained v1.2 Partitioned-Softmax LSE-merge Global LoopAttention layer."""

    def __init__(
        self,
        cfg: P1ModelConfig,
        rope: PartialRotaryEmbedding,
        force_t1: bool = False,
        disable_bridge: bool = False,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.rope = rope
        self.force_t1 = force_t1
        self.disable_bridge = disable_bridge
        self.input_norm = Qwen3_5RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.q_proj = nn.Linear(cfg.d_model, cfg.num_q_heads * cfg.head_dim * 2, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.num_kv_heads * cfg.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.num_kv_heads * cfg.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.num_q_heads * cfg.head_dim, cfg.d_model, bias=False)
        self.q_norm = Qwen3_5RMSNorm(cfg.head_dim, eps=cfg.rms_norm_eps)
        self.k_norm = Qwen3_5RMSNorm(cfg.head_dim, eps=cfg.rms_norm_eps)
        self.log_scale = nn.Parameter(
            torch.full((cfg.num_q_heads,), math.log(1.0 / math.sqrt(cfg.head_dim)))
        )

        # v1.2 Shared Latent Bridge (omitted on dense_1r and +1 sparse extra_global layer)
        dq = cfg.num_q_heads * cfg.head_dim
        if cfg.variant != "dense_1r" and not disable_bridge:
            self.bridge_A = nn.Linear(dq + cfg.d_model, cfg.r_bridge, bias=False)
            self.bridge_B_q = nn.Linear(cfg.r_bridge, dq, bias=False)
            nn.init.normal_(self.bridge_A.weight, mean=0.0, std=1.0 / math.sqrt(dq + cfg.d_model))
            nn.init.zeros_(self.bridge_B_q.weight)
            self.lambda_q = nn.Parameter(torch.ones(cfg.num_q_heads))
            self.merge_bias = nn.Parameter(torch.zeros(cfg.num_q_heads))

    def _compute_bridge_q_tilde(
        self,
        q_tilde_1: torch.Tensor,
        o_acc: torch.Tensor | None,
        u_0: torch.Tensor,
    ) -> torch.Tensor:
        """Compute updated pre-norm query q_tilde_t = lambda * q_tilde_1 + rms(q_tilde_1) * B_q(A([nrm_H(o_acc); nrm(u_0)]))."""
        bsz, m_len, hq, dh = q_tilde_1.shape
        dq = hq * dh
        u0_norm = nrm_no_param(u_0, self.cfg.rms_norm_eps)

        if self.cfg.variant in ("M1_oneshot", "M3_parallel2g") or o_acc is None:
            o_part = torch.zeros((bsz, m_len, dq), device=u_0.device, dtype=u_0.dtype)
        else:
            o_part = nrm_no_param(o_acc, self.cfg.rms_norm_eps).reshape(bsz, m_len, dq)

        if self.cfg.variant == "M5_headonly":
            u_part = torch.zeros_like(u0_norm)
        else:
            u_part = u0_norm

        bridge_in = torch.cat([o_part, u_part], dim=-1)
        latent = self.bridge_A(bridge_in)
        delta_q = self.bridge_B_q(latent).view(bsz, m_len, hq, dh)
        q_scale = rms_no_param(q_tilde_1, self.cfg.rms_norm_eps).to(q_tilde_1.dtype)
        lam = self.lambda_q.to(q_tilde_1.dtype).view(1, 1, hq, 1)
        return lam * q_tilde_1 + q_scale * delta_q

    def _compute_bridge_query(
        self,
        q_tilde_1: torch.Tensor,
        o_acc: torch.Tensor | None,
        u_0: torch.Tensor,
        keep_pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute updated RoPE+norm query q_t."""
        q_tilde_t = self._compute_bridge_q_tilde(q_tilde_1, o_acc=o_acc, u_0=u_0)
        return self.rope(self.q_norm(q_tilde_t), pos_ids=keep_pos)

    def _score_blocks(
        self,
        scores: torch.Tensor,
        valid_mask_rows: torch.Tensor,
        cand_mask_rows: torch.Tensor,
        used_blocks: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute GQA-group max-pool block scores from exact attention probabilities."""
        bsz, hq, m_rows, seqlen = scores.shape
        hkv = self.cfg.num_kv_heads
        gs = self.cfg.group_size
        num_blks = self.cfg.num_blocks
        r = self.cfg.r_block

        masked = scores.masked_fill(~valid_mask_rows.unsqueeze(0).unsqueeze(1), float("-inf"))
        probs = torch.softmax(masked, dim=-1)
        probs_group = probs.view(bsz, hkv, gs, m_rows, seqlen).sum(dim=2)  # [B, H_kv, M, N]
        blk_scores = probs_group.view(bsz, hkv, m_rows, num_blks, r).max(dim=-1).values  # [B, H_kv, M, num_blks]
        blk_scores = blk_scores.masked_fill(~cand_mask_rows.unsqueeze(0).unsqueeze(1), -1.0)
        if used_blocks is not None:
            blk_scores = blk_scores.masked_fill(used_blocks, -1.0)
        return blk_scores

    def _select_topk_blocks(
        self,
        blk_scores: torch.Tensor,
        k_blocks: int,
        avail_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Select up to k_blocks valid blocks; returns (sel_block_mask [B, H_kv, M, num_blks], topk_idx)."""
        if k_blocks <= 0:
            empty = torch.zeros_like(blk_scores, dtype=torch.bool)
            return empty, torch.empty((*blk_scores.shape[:3], 0), dtype=torch.long, device=blk_scores.device)
        k_eff = min(k_blocks, blk_scores.shape[-1])
        _, sorted_idx = torch.sort(blk_scores, dim=-1, descending=True, stable=True)
        topk_idx = sorted_idx[..., :k_eff]
        sel = torch.zeros_like(blk_scores, dtype=torch.bool).scatter_(-1, topk_idx, True)
        sel = sel & avail_mask
        return sel, topk_idx

    def _expand_blocks_to_hq_mask(self, sel_blocks: torch.Tensor) -> torch.Tensor:
        """Expand [B, H_kv, M, num_blocks] -> [B, H_q, M, N]."""
        bsz, hkv, m_rows, num_blks = sel_blocks.shape
        r = self.cfg.r_block
        tok_mask = sel_blocks.unsqueeze(-1).expand(bsz, hkv, m_rows, num_blks, r).reshape(
            bsz, hkv, m_rows, num_blks * r
        )
        return (
            tok_mask.unsqueeze(2)
            .expand(bsz, hkv, self.cfg.group_size, m_rows, num_blks * r)
            .reshape(bsz, self.cfg.num_q_heads, m_rows, num_blks * r)
        )

    def _lse_merge(
        self,
        o_acc: torch.Tensor,
        l_acc: torch.Tensor,
        a_t: torch.Tensor,
        l_t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """NaN-safe v1.2 Partitioned-Softmax LSE merge (FP32 weights, guarded backward)."""
        hq = self.cfg.num_q_heads
        bias = self.merge_bias.float().view(1, 1, hq)
        l_acc_fp32 = l_acc.float()
        l_t_fp32 = l_t.float()

        acc_valid = torch.isfinite(l_acc_fp32)
        t_valid = torch.isfinite(l_t_fp32)
        both_valid = acc_valid & t_valid

        # Replace non-finite entries before differentiable ops so backward never computes inf - inf = NaN
        safe_l_acc = torch.where(both_valid, l_acc_fp32, torch.zeros_like(l_acc_fp32))
        safe_l_t = torch.where(both_valid, l_t_fp32, torch.zeros_like(l_t_fp32))

        omega = torch.sigmoid(safe_l_acc - safe_l_t - bias).unsqueeze(-1)
        o_both = omega * o_acc.float() + (1.0 - omega) * a_t.float()
        l_both = torch.logaddexp(safe_l_acc, safe_l_t + bias)

        t_only = (~acc_valid) & t_valid
        o_new = torch.where(
            both_valid.unsqueeze(-1),
            o_both,
            torch.where(t_only.unsqueeze(-1), a_t.float(), o_acc.float()),
        ).to(o_acc.dtype)
        l_new = torch.where(
            both_valid,
            l_both,
            torch.where(t_only, l_t_fp32 + bias, l_acc_fp32),
        )
        return o_new, l_new

    def forward(
        self,
        x: torch.Tensor,
        masks: dict[str, torch.Tensor],
        k_round1_blocks: int | None = None,
        k_round2_blocks: int | None = None,
        dense_override: bool = False,
        eval_num_rounds: int | None = None,
        query_only: bool = False,
    ) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        hq, hkv, dh = self.cfg.num_q_heads, self.cfg.num_kv_heads, self.cfg.head_dim
        gs = self.cfg.group_size
        variant = self.cfg.variant

        valid_mask = masks["valid_mask"]
        fixed_mask = masks["fixed_mask"]
        cand_block_mask = masks["cand_block_mask"]
        keep_mask = masks["keep_mask"]

        # Determine number of rounds for keep=1 queries
        if self.force_t1:
            t_rounds = 1
        elif eval_num_rounds is not None and variant in ("dense_loop", "M4_ours_v12", "M3_parallel2g", "M5_headonly"):
            t_rounds = eval_num_rounds
        else:
            t_rounds = self.cfg.default_num_rounds

        is_dense = dense_override or variant in ("dense_1r", "dense_loop")

        # Determine Round 1 & Round 2 block budgets
        if k_round1_blocks is None:
            if variant in ("M1_oneshot", "M2_locked") and self.cfg.arch_variant != "plus1_sparse_layer":
                k1_q = self.cfg.b_total_blocks
            else:
                k1_q = self.cfg.b_1_blocks
        else:
            k1_q = k_round1_blocks
        if k_round2_blocks is None:
            k2_q = self.cfg.b_total_blocks if variant == "M2_locked" else self.cfg.b_2_blocks
        else:
            k2_q = k_round2_blocks

        # For keep=0 doc tokens: single round with total budget B_total (unless dense)
        k_doc = k1_q if variant in ("M1_oneshot", "M2_locked") else (k1_q + k2_q)

        u0 = self.input_norm(x)
        k = self.rope(self.k_norm(self.k_proj(u0).view(bsz, seqlen, hkv, dh)))
        v = self.v_proj(u0).view(bsz, seqlen, hkv, dh)

        k_exp = k.unsqueeze(3).expand(bsz, seqlen, hkv, gs, dh).reshape(bsz, seqlen, hq, dh).permute(0, 2, 1, 3)
        v_exp = v.unsqueeze(3).expand(bsz, seqlen, hkv, gs, dh).reshape(bsz, seqlen, hq, dh).permute(0, 2, 1, 3)
        scale = torch.exp(self.log_scale.float()).view(1, hq, 1, 1)

        # Fast query-only path on final global block (16x less VRAM & FLOPs, mathematically identical at ans_positions)
        use_q_only = query_only and variant != "mura"
        if use_q_only:
            keep_pos = torch.nonzero(keep_mask, as_tuple=False).squeeze(-1)
            m_len = keep_pos.numel()
            u0_keep = u0[:, keep_pos]
            q_all_k = self.q_proj(u0_keep).view(bsz, m_len, hq, 2 * dh)
            q_tilde_keep, z_keep = q_all_k.chunk(2, dim=-1)
            if variant == "M1_oneshot" and not self.disable_bridge:
                q_tilde_keep = self._compute_bridge_q_tilde(q_tilde_keep, o_acc=None, u_0=u0_keep)
            q_1_keep = self.rope(self.q_norm(q_tilde_keep), pos_ids=keep_pos).permute(0, 2, 1, 3)

            valid_keep = valid_mask[keep_pos]
            fixed_keep = fixed_mask[keep_pos]
            cand_keep = cand_block_mask[keep_pos]

            scores_1_k = torch.matmul(q_1_keep, k_exp.transpose(-2, -1)).float() * scale  # [B, H_q, M, N]
            if is_dense:
                mask_r1_k = valid_keep.view(1, 1, m_len, seqlen)
                sel_blocks_1_keep = None
                used_blocks = None
            else:
                blk_sc_1 = self._score_blocks(scores_1_k, valid_keep, cand_keep)
                sel_blocks_1_keep, _ = self._select_topk_blocks(
                    blk_sc_1, k1_q, cand_keep.unsqueeze(0).unsqueeze(1)
                )
                used_blocks = sel_blocks_1_keep.clone()
                tok_sel_1_k = self._expand_blocks_to_hq_mask(sel_blocks_1_keep) & valid_keep.view(1, 1, m_len, seqlen)
                mask_r1_k = fixed_keep.view(1, 1, m_len, seqlen) | tok_sel_1_k

            masked_1_k = scores_1_k.masked_fill(~mask_r1_k, float("-inf"))
            l_acc = torch.logsumexp(masked_1_k, dim=-1).permute(0, 2, 1).contiguous()
            probs_1_k = torch.softmax(masked_1_k, dim=-1)
            o_acc = torch.matmul(probs_1_k.to(v.dtype), v_exp).permute(0, 2, 1, 3).contiguous()

            for _r_idx in range(2, t_rounds + 1):
                q_t = self._compute_bridge_query(q_tilde_keep, o_acc=o_acc, u_0=u0_keep, keep_pos=keep_pos)
                q_t_bhnd = q_t.permute(0, 2, 1, 3)
                if is_dense:
                    a_t, l_t, _ = _attn_lse(
                        q=q_t_bhnd, k=k_exp, v=v_exp, attn_mask=valid_keep.view(1, 1, m_len, seqlen), log_scale=self.log_scale
                    )
                    o_acc, l_acc = self._lse_merge(o_acc, l_acc, a_t, l_t)
                    continue
                if variant == "M2_locked":
                    assert sel_blocks_1_keep is not None
                    tok_s1 = self._expand_blocks_to_hq_mask(sel_blocks_1_keep) & valid_keep.view(1, 1, m_len, seqlen)
                    mask_rt = fixed_keep.view(1, 1, m_len, seqlen) | tok_s1
                    a_t, l_t, _ = _attn_lse(q=q_t_bhnd, k=k_exp, v=v_exp, attn_mask=mask_rt, log_scale=self.log_scale)
                    o_acc, l_acc = self._lse_merge(o_acc, l_acc, a_t, l_t)
                    continue
                assert used_blocks is not None
                scores_rt = torch.matmul(q_t_bhnd, k_exp.transpose(-2, -1)).float() * scale
                avail_rt = cand_keep.unsqueeze(0).unsqueeze(1) & (~used_blocks)
                blk_scores_rt = self._score_blocks(scores_rt, valid_keep, cand_keep, used_blocks=used_blocks)
                sel_rt, _ = self._select_topk_blocks(blk_scores_rt, k2_q, avail_rt)
                used_blocks = used_blocks | sel_rt
                has_any = sel_rt.any(dim=-1)
                has_any_hq = has_any.unsqueeze(2).expand(bsz, hkv, gs, m_len).reshape(bsz, hq, m_len).permute(0, 2, 1)
                tok_mask_rt = self._expand_blocks_to_hq_mask(sel_rt) & valid_keep.view(1, 1, m_len, seqlen)
                safe_mask_rt = tok_mask_rt.clone()
                safe_mask_rt[:, :, :, 0] |= ~has_any.unsqueeze(2).expand(bsz, hkv, gs, m_len).reshape(bsz, hq, m_len)
                masked_rt = scores_rt.masked_fill(~safe_mask_rt, float("-inf"))
                l_t = torch.logsumexp(masked_rt, dim=-1).permute(0, 2, 1).contiguous()
                probs_rt = torch.softmax(masked_rt, dim=-1)
                a_t = torch.matmul(probs_rt.to(v.dtype), v_exp).permute(0, 2, 1, 3).contiguous()
                l_t = torch.where(has_any_hq, l_t, torch.full_like(l_t, float("-inf")))
                a_t = torch.where(has_any_hq.unsqueeze(-1), a_t, torch.zeros_like(a_t))
                o_acc, l_acc = self._lse_merge(o_acc, l_acc, a_t, l_t)

            gated_k = torch.sigmoid(z_keep) * o_acc
            out_x = x.clone()
            out_x[:, keep_pos] = x[:, keep_pos] + self.o_proj(gated_k.reshape(bsz, m_len, hq * dh))
            return out_x

        q_all = self.q_proj(u0).view(bsz, seqlen, hq, 2 * dh)
        q_tilde_1, z_1 = q_all.chunk(2, dim=-1)

        if variant == "M1_oneshot" and not self.disable_bridge:
            q_tilde_1 = self._compute_bridge_q_tilde(q_tilde_1, o_acc=None, u_0=u0)

        q_1 = self.rope(self.q_norm(q_tilde_1))
        q_1_bhnd = q_1.permute(0, 2, 1, 3)

        # Memory-efficient SDPA fast path for T=1 dense blocks (e.g. Macro-Block 1 of G=2)
        if is_dense and t_rounds <= 1:
            q_scaled = q_1_bhnd * scale.to(q_1_bhnd.dtype)
            out_sdpa = F.scaled_dot_product_attention(
                q_scaled,
                k_exp,
                v_exp,
                attn_mask=valid_mask.view(1, 1, seqlen, seqlen),
                scale=1.0,
            )
            o_final = out_sdpa.permute(0, 2, 1, 3).contiguous()
            gated = torch.sigmoid(z_1) * o_final
            return x + self.o_proj(gated.reshape(bsz, seqlen, hq * dh))

        # ---- Round 1 (all N tokens) ----
        scores_1 = torch.matmul(q_1_bhnd, k_exp.transpose(-2, -1)).float() * scale  # [B, H_q, N, N]

        if is_dense:
            mask_r1 = valid_mask.view(1, 1, seqlen, seqlen)
            sel_blocks_1 = None
            blk_scores_1_all = None
        else:
            blk_scores_1_all = self._score_blocks(scores_1, valid_mask, cand_block_mask)
            # Budget per row: k_doc for keep=0, k1_q for keep=1
            k_max_r1 = max(k_doc, k1_q)
            sel_all_max, _ = self._select_topk_blocks(
                blk_scores_1_all, k_max_r1, cand_block_mask.unsqueeze(0).unsqueeze(1)
            )
            if k_doc == k1_q:
                sel_blocks_1 = sel_all_max
            else:
                sel_doc, _ = self._select_topk_blocks(
                    blk_scores_1_all, k_doc, cand_block_mask.unsqueeze(0).unsqueeze(1)
                )
                sel_q, _ = self._select_topk_blocks(
                    blk_scores_1_all, k1_q, cand_block_mask.unsqueeze(0).unsqueeze(1)
                )
                keep_col = keep_mask.view(1, 1, seqlen, 1)
                sel_blocks_1 = torch.where(keep_col, sel_q, sel_doc)

            tok_sel_1 = self._expand_blocks_to_hq_mask(sel_blocks_1)
            mask_r1 = fixed_mask.view(1, 1, seqlen, seqlen) | tok_sel_1

        masked_1 = scores_1.masked_fill(~mask_r1, float("-inf"))
        lse_1 = torch.logsumexp(masked_1, dim=-1).permute(0, 2, 1).contiguous()  # [B, N, H_q]
        probs_1 = torch.softmax(masked_1, dim=-1)
        a_1 = torch.matmul(probs_1.to(v.dtype), v_exp).permute(0, 2, 1, 3).contiguous()  # [B, N, H_q, d_h]

        if t_rounds <= 1:
            o_final = a_1
        else:
            # Slice keep=1 query positions for Rounds 2..T (keep=0 stays at T=1 a_1)
            keep_pos = torch.nonzero(keep_mask, as_tuple=False).squeeze(-1)  # [M]
            m_len = keep_pos.numel()
            o_acc = a_1[:, keep_pos]  # [B, M, H_q, d_h]
            l_acc = lse_1[:, keep_pos]  # [B, M, H_q]
            q_tilde_keep = q_tilde_1[:, keep_pos]
            u0_keep = u0[:, keep_pos]
            valid_keep = valid_mask[keep_pos]
            fixed_keep = fixed_mask[keep_pos]
            cand_keep = cand_block_mask[keep_pos]

            if not is_dense:
                assert sel_blocks_1 is not None
                used_blocks = sel_blocks_1[:, :, keep_pos, :].clone()
                sel_blocks_1_keep = sel_blocks_1[:, :, keep_pos, :]
            else:
                used_blocks = None
                sel_blocks_1_keep = None

            # Precompute MuRA causal neighbor table if needed (over all strictly causal non-sink blocks b' < b)
            mura_neighbors = None
            mura_nbr_scores = None
            if variant == "mura" and not is_dense:
                rep_pos = torch.arange(self.cfg.num_blocks, device=x.device) * self.cfg.r_block + (
                    self.cfg.r_block - 1
                )
                blk_ids = torch.arange(self.cfg.num_blocks, device=x.device)
                min_blk = math.ceil(self.cfg.n_sink / self.cfg.r_block)
                doc_causal_blks = (blk_ids.unsqueeze(0) < blk_ids.unsqueeze(1)) & (blk_ids.unsqueeze(0) >= min_blk)
                doc_blk_scores = self._score_blocks(
                    scores_1[:, :, rep_pos, :],
                    valid_mask[rep_pos],
                    doc_causal_blks,
                )  # [B, H_kv, num_blks, num_blks]
                kappa = max(1, k2_q)
                mura_nbr_scores, mura_neighbors = torch.topk(
                    doc_blk_scores, k=min(kappa, self.cfg.num_blocks), dim=-1
                )

            for round_idx in range(2, t_rounds + 1):
                if variant == "mura":
                    q_t = q_1[:, keep_pos]
                else:
                    q_t = self._compute_bridge_query(q_tilde_keep, o_acc=o_acc, u_0=u0_keep, keep_pos=keep_pos)

                q_t_bhnd = q_t.permute(0, 2, 1, 3)

                if is_dense:
                    if variant == "mura":
                        # Differentiable 2-hop graph attention during dense warmup so doc q_proj learns causal links
                        probs_keep = probs_1[:, :, keep_pos, :]  # [B, H_q, M, N]
                        probs_2hop = torch.matmul(probs_keep.to(probs_1.dtype), probs_1)  # [B, H_q, M, N]
                        a_t = torch.matmul(probs_2hop.to(v.dtype), v_exp).permute(0, 2, 1, 3).contiguous()
                        l_t = l_acc
                    else:
                        a_t, l_t, _ = _attn_lse(
                            q=q_t_bhnd,
                            k=k_exp,
                            v=v_exp,
                            attn_mask=valid_keep.view(1, 1, m_len, seqlen),
                            log_scale=self.log_scale,
                        )
                    o_acc, l_acc = self._lse_merge(o_acc, l_acc, a_t, l_t)
                    continue

                if variant == "M2_locked":
                    assert sel_blocks_1_keep is not None
                    mask_rt = fixed_keep.view(1, 1, m_len, seqlen) | self._expand_blocks_to_hq_mask(sel_blocks_1_keep)
                    a_t, l_t, _ = _attn_lse(
                        q=q_t_bhnd,
                        k=k_exp,
                        v=v_exp,
                        attn_mask=mask_rt,
                        log_scale=self.log_scale,
                    )
                    o_acc, l_acc = self._lse_merge(o_acc, l_acc, a_t, l_t)
                    continue

                # Disjoint sparse rounds (M3, M4, M5, mura)
                assert used_blocks is not None
                if variant == "mura":
                    assert (
                        blk_scores_1_all is not None
                        and mura_neighbors is not None
                        and mura_nbr_scores is not None
                        and sel_blocks_1_keep is not None
                    )
                    # Expand selected S_1 blocks via their own top causal neighbors N(b) weighted by s1 * nbr scores
                    s1_scores = blk_scores_1_all[:, :, keep_pos, :].masked_fill(~sel_blocks_1_keep, -1.0)
                    s1_top_scores, s1_idx = torch.topk(
                        s1_scores, k=min(k1_q, self.cfg.num_blocks), dim=-1
                    )  # [B, H_kv, M, k1]
                    b_idx = torch.arange(bsz, device=x.device).view(bsz, 1, 1, 1)
                    g_idx = torch.arange(hkv, device=x.device).view(1, hkv, 1, 1)
                    nbrs = mura_neighbors[b_idx, g_idx, s1_idx]  # [B, H_kv, M, k1, kappa]
                    nbr_sc = mura_nbr_scores[b_idx, g_idx, s1_idx]  # [B, H_kv, M, k1, kappa]
                    weighted_sc = (
                        s1_top_scores.clamp(min=0.0).unsqueeze(-1) * nbr_sc.clamp(min=0.0)
                    ).reshape(bsz, hkv, m_len, -1)
                    nbrs_flat = nbrs.reshape(bsz, hkv, m_len, -1)
                    cand_expand = cand_keep.unsqueeze(0).unsqueeze(1) & (~used_blocks)
                    mura_pool_scores = torch.full_like(blk_scores_1_all[:, :, keep_pos, :], -1.0)
                    mura_pool_scores.scatter_reduce_(
                        dim=-1, index=nbrs_flat, src=weighted_sc, reduce="amax", include_self=True
                    )
                    mura_pool_scores = mura_pool_scores.masked_fill(~cand_expand, -1.0)
                    sel_rt, _ = self._select_topk_blocks(mura_pool_scores, k2_q, cand_expand)
                else:
                    scores_rt = torch.matmul(q_t_bhnd, k_exp.transpose(-2, -1)).float() * scale
                    avail_rt = cand_keep.unsqueeze(0).unsqueeze(1) & (~used_blocks)
                    blk_scores_rt = self._score_blocks(scores_rt, valid_keep, cand_keep, used_blocks=used_blocks)
                    sel_rt, _ = self._select_topk_blocks(blk_scores_rt, k2_q, avail_rt)

                used_blocks = used_blocks | sel_rt

                # Guard rows that happen to have 0 selected blocks (e.g. if budget exhausted)
                has_any = sel_rt.any(dim=-1)  # [B, H_kv, M]
                has_any_hq = (
                    has_any.unsqueeze(2)
                    .expand(bsz, hkv, gs, m_len)
                    .reshape(bsz, hq, m_len)
                    .permute(0, 2, 1)
                )  # [B, M, H_q]

                if variant != "mura":
                    tok_mask_rt = self._expand_blocks_to_hq_mask(sel_rt) & valid_keep.view(1, 1, m_len, seqlen)
                    # Safe fallback on sink 0 for empty rows before zeroing weight via -1e9 LSE
                    safe_mask_rt = tok_mask_rt.clone()
                    safe_mask_rt[:, :, :, 0] |= ~has_any.unsqueeze(2).expand(bsz, hkv, gs, m_len).reshape(
                        bsz, hq, m_len
                    )
                    masked_rt = scores_rt.masked_fill(~safe_mask_rt, float("-inf"))
                    l_t = torch.logsumexp(masked_rt, dim=-1).permute(0, 2, 1).contiguous()
                    probs_rt = torch.softmax(masked_rt, dim=-1)
                    a_t = (
                        torch.matmul(probs_rt.to(v.dtype), v_exp).permute(0, 2, 1, 3).contiguous()
                    )
                else:
                    tok_mask_rt = self._expand_blocks_to_hq_mask(sel_rt) & valid_keep.view(1, 1, m_len, seqlen)
                    safe_mask_rt = tok_mask_rt.clone()
                    safe_mask_rt[:, :, :, 0] |= ~has_any.unsqueeze(2).expand(bsz, hkv, gs, m_len).reshape(
                        bsz, hq, m_len
                    )
                    a_t, l_t, _ = _attn_lse(
                        q=q_t_bhnd,
                        k=k_exp,
                        v=v_exp,
                        attn_mask=safe_mask_rt,
                        log_scale=self.log_scale,
                    )

                l_t = torch.where(has_any_hq, l_t, torch.full_like(l_t, float("-inf")))
                a_t = torch.where(has_any_hq.unsqueeze(-1), a_t, torch.zeros_like(a_t))
                o_acc, l_acc = self._lse_merge(o_acc, l_acc, a_t, l_t)

            o_final = a_1.clone()
            o_final[:, keep_pos] = o_acc

        gated = torch.sigmoid(z_1) * o_final
        return x + self.o_proj(gated.reshape(bsz, seqlen, hq * dh))


class P1LocalBlock(nn.Module):
    def __init__(self, cfg: P1ModelConfig, rope: PartialRotaryEmbedding) -> None:
        super().__init__()
        self.attn = P1LocalAttention(cfg, rope)
        self.mlp_norm = Qwen3_5RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.mlp = SwiGLU(cfg.d_model, cfg.d_ff)

    def forward(self, x: torch.Tensor, local_mask: torch.Tensor) -> torch.Tensor:
        x = self.attn(x, local_mask)
        return x + self.mlp(self.mlp_norm(x))


class P1GlobalBlock(nn.Module):
    def __init__(
        self,
        cfg: P1ModelConfig,
        rope: PartialRotaryEmbedding,
        force_t1: bool = False,
        disable_bridge: bool = False,
    ) -> None:
        super().__init__()
        self.attn = P1GlobalLoopAttention(cfg, rope, force_t1=force_t1, disable_bridge=disable_bridge)
        self.mlp_norm = Qwen3_5RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.mlp = SwiGLU(cfg.d_model, cfg.d_ff)

    def forward(
        self,
        x: torch.Tensor,
        masks: dict[str, torch.Tensor],
        k_round1_blocks: int | None = None,
        k_round2_blocks: int | None = None,
        dense_override: bool = False,
        eval_num_rounds: int | None = None,
        query_only: bool = False,
    ) -> torch.Tensor:
        x = self.attn(
            x,
            masks=masks,
            k_round1_blocks=k_round1_blocks,
            k_round2_blocks=k_round2_blocks,
            dense_override=dense_override,
            eval_num_rounds=eval_num_rounds,
            query_only=query_only,
        )
        if query_only:
            keep_pos = torch.nonzero(masks["keep_mask"], as_tuple=False).squeeze(-1)
            out = x.clone()
            out[:, keep_pos] = x[:, keep_pos] + self.mlp(self.mlp_norm(x[:, keep_pos]))
            return out
        return x + self.mlp(self.mlp_norm(x))


def _build_slot_ids(seq_len: int) -> torch.Tensor:
    """Translation-invariant intra-segment slot indices in [0..7]."""
    slot_ids = torch.zeros(seq_len, dtype=torch.long)
    slot_ids[:FACT_START] = torch.arange(FACT_START, dtype=torch.long)
    for f in range(NUM_FACTS):
        base = FACT_START + f * FACT_LEN
        slot_ids[base : base + FACT_LEN] = torch.arange(FACT_LEN, dtype=torch.long)
    for m in range(NUM_QUERIES):
        base = QUERY_START + m * QUERY_LEN
        slot_ids[base : base + QUERY_LEN] = torch.arange(QUERY_LEN, dtype=torch.long)
    return slot_ids


class P1HybridTransformer(nn.Module):
    """P1 Hybrid [Local x 2 -> GlobalLoop x 1] x G Transformer."""

    def __init__(self, cfg: P1ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.slot_emb = nn.Embedding(8, cfg.d_model)
        self.local_rope = PartialRotaryEmbedding(
            cfg.local_rotary_dim, max_seq_len=cfg.seq_len, theta=cfg.rope_theta
        )
        self.global_rope = PartialRotaryEmbedding(
            cfg.global_rotary_dim, max_seq_len=cfg.seq_len, theta=cfg.rope_theta
        )

        self.macro_blocks = nn.ModuleList()
        for _ in range(cfg.num_macro_blocks):
            local_layers = nn.ModuleList(
                [P1LocalBlock(cfg, self.local_rope) for _ in range(cfg.local_layers_per_block)]
            )
            global_layer = P1GlobalBlock(
                cfg, self.global_rope, force_t1=(cfg.arch_variant == "plus1_sparse_layer")
            )
            self.macro_blocks.append(nn.ModuleDict({"locals": local_layers, "global": global_layer}))

        self.extra_global: P1GlobalBlock | None = None
        if cfg.arch_variant == "plus1_sparse_layer":
            self.extra_global = P1GlobalBlock(cfg, self.global_rope, force_t1=True, disable_bridge=True)

        self.final_norm = Qwen3_5RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.logit_scale = nn.Parameter(torch.tensor(1.0))

        masks = build_p1_masks(cfg)
        for name, tensor in masks.items():
            self.register_buffer(name, tensor, persistent=False)
        self.register_buffer("slot_ids", _build_slot_ids(cfg.seq_len), persistent=False)

        self._init_weights()
        # Tie lm_head weights to embed so entity lookup & output prediction share geometry from Step 1
        self.lm_head.weight = self.embed.weight

    def _init_weights(self) -> None:
        from .data import NUM_ENTITIES

        emb_std = 1.0 / math.sqrt(self.cfg.d_model)
        total_blocks = self.cfg.num_macro_blocks * (self.cfg.local_layers_per_block + 1) + (
            1 if self.cfg.arch_variant == "plus1_sparse_layer" else 0
        )
        res_scale = 1.0 / math.sqrt(2.0 * max(1, total_blocks))

        with torch.no_grad():
            nn.init.normal_(self.embed.weight[:NUM_ENTITIES], mean=0.0, std=emb_std)
            nn.init.normal_(self.embed.weight[NUM_ENTITIES:], mean=0.0, std=0.02)
            nn.init.normal_(self.slot_emb.weight, mean=0.0, std=0.02)
            for name, mod in self.named_modules():
                if isinstance(mod, nn.Linear):
                    base_std = 1.0 / math.sqrt(mod.in_features)
                    if "bridge_B_q" in name:
                        nn.init.zeros_(mod.weight)
                    elif "bridge_A" in name:
                        nn.init.normal_(mod.weight, mean=0.0, std=base_std)
                    elif name.endswith("o_proj") or name.endswith("down_proj"):
                        nn.init.normal_(mod.weight, mean=0.0, std=base_std * res_scale)
                    elif name != "lm_head":
                        nn.init.normal_(mod.weight, mean=0.0, std=base_std)

    def _get_masks(self) -> dict[str, torch.Tensor]:
        return {
            "local_mask": self.local_mask,
            "valid_mask": self.valid_mask,
            "fixed_mask": self.fixed_mask,
            "cand_block_mask": self.cand_block_mask,
            "keep_mask": self.keep_mask,
        }

    def forward(
        self,
        input_ids: torch.Tensor,
        ans_positions: torch.Tensor | None = None,
        k_round1_blocks: int | None = None,
        k_round2_blocks: int | None = None,
        dense_override: bool = False,
        eval_num_rounds: int | None = None,
        active_facts: int | None = None,
    ) -> torch.Tensor:
        """Forward pass returning logits at ans_positions [B, Q, V] or full sequence [B, N, V]."""
        x = self.embed(input_ids) + self.slot_emb(self.slot_ids).unsqueeze(0)
        masks = self._get_masks()
        if active_facts is not None and active_facts < NUM_FACTS:
            vm = masks["valid_mask"].clone()
            inactive_start = FACT_START + active_facts * FACT_LEN
            vm[:, inactive_start:FACT_END] = False
            cbm = masks["cand_block_mask"].clone()
            cbm[:, inactive_start // self.cfg.r_block : FACT_END // self.cfg.r_block] = False
            fm = masks["fixed_mask"] & vm
            masks = {**masks, "valid_mask": vm, "cand_block_mask": cbm, "fixed_mask": fm}
        local_mask = masks["local_mask"]

        num_mb = len(self.macro_blocks)
        for mb_idx, block in enumerate(self.macro_blocks):
            for local_layer in block["locals"]:
                x = local_layer(x, local_mask)
            is_last_global = (mb_idx == num_mb - 1) and (self.extra_global is None)
            x = block["global"](
                x,
                masks=masks,
                k_round1_blocks=k_round1_blocks,
                k_round2_blocks=k_round2_blocks,
                dense_override=dense_override,
                eval_num_rounds=eval_num_rounds,
                query_only=(ans_positions is not None and is_last_global),
            )

        if self.extra_global is not None:
            # Extra +1 sparse global layer uses Round-2 budget (b_2_blocks) when annealing/sparse
            extra_k1 = k_round2_blocks if k_round2_blocks is not None else self.cfg.b_2_blocks
            x = self.extra_global(
                x,
                masks=masks,
                k_round1_blocks=extra_k1,
                k_round2_blocks=extra_k1,
                dense_override=dense_override,
                eval_num_rounds=1,
                query_only=(ans_positions is not None),
            )

        x = self.final_norm(x)
        if ans_positions is not None:
            bsz = x.shape[0]
            batch_idx = torch.arange(bsz, device=x.device).unsqueeze(1)
            x_ans = x[batch_idx, ans_positions]  # [B, Q, d_model]
            return self.lm_head(x_ans) * self.logit_scale.to(x_ans.dtype)
        return self.lm_head(x) * self.logit_scale.to(x.dtype)
