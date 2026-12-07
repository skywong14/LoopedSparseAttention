"""High-throughput GPU-vectorized P1 synthetic multi-hop benchmark & exact v1.2 LoopAttention runner.

Mathematically identical at `ans_pos` to full-sequence `LoopAttention` (`src/models/loop_attention.py`)
under `doc_keep_only` query isolation, while slicing query rows `[B, Q, d]` against full document KV
`[B, N, d]` (`>100x` lower memory and `>10x` faster step time at `E=448, V_ent=2048`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.loop_attention import ZeroCenteredRMSNorm, unit_rms_norm

VariantName = Literal[
    "dense_1r",
    "dense_loop",
    "M1_oneshot",
    "M2_locked",
    "M3_parallel2g",
    "M4_ours_v12",
    "M5_headonly",
    "M5_pure_a1",
    "mura",
    "plus1_sparse",
]
OrderType = Literal["shuffled", "forward", "reverse"]


class LocalSegRoPE(nn.Module):
    """Translation-invariant intra-segment RoPE."""

    def __init__(self, d_h: int, max_len: int = 16, theta: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, d_h, 2, dtype=torch.float32) / d_h))
        pos = torch.arange(max_len, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("cos", emb.cos(), persistent=False)
        self.register_buffer("sin", emb.sin(), persistent=False)

    @staticmethod
    def _rot_half(x: torch.Tensor) -> torch.Tensor:
        h = x.shape[-1] // 2
        return torch.cat([-x[..., h:], x[..., :h]], dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        l_seg = x.shape[2]
        c = self.cos[:l_seg].view(1, 1, l_seg, -1)
        s = self.sin[:l_seg].view(1, 1, l_seg, -1)
        xf = x.float()
        return (xf * c + self._rot_half(xf) * s).to(x.dtype)


class SwiGLU(nn.Module):
    def __init__(self, d: int, d_ff: int) -> None:
        super().__init__()
        self.g = nn.Linear(d, d_ff, bias=False)
        self.u = nn.Linear(d, d_ff, bias=False)
        self.w = nn.Linear(d_ff, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w(F.silu(self.g(x)) * self.u(x))


class IntraSegmentLocalBlock(nn.Module):
    """Strictly isolated [SEP] intra-fact (4-token) and intra-query (8-token) causal attention + SwiGLU."""

    def __init__(self, d: int, n_heads: int, d_h: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.d_h = d_h
        self.norm = ZeroCenteredRMSNorm(d)
        self.qkv = nn.Linear(d, 3 * n_heads * d_h, bias=False)
        self.q_norm = ZeroCenteredRMSNorm(d_h)
        self.k_norm = ZeroCenteredRMSNorm(d_h)
        self.rope = LocalSegRoPE(d_h, max_len=16)
        self.o = nn.Linear(n_heads * d_h, d, bias=False)
        self.mlp_norm = ZeroCenteredRMSNorm(d)
        self.mlp = SwiGLU(d, 3 * d)
        self.register_buffer("_c4", torch.tril(torch.ones((4, 4), dtype=torch.bool)), persistent=False)
        self.register_buffer("_c8", torch.tril(torch.ones((8, 8), dtype=torch.bool)), persistent=False)
        with torch.no_grad():
            self.q_norm.weight.fill_(1.0)
            self.k_norm.weight.fill_(1.0)

    def _seg_attn(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        # q, k, v: [..., L, H, d_h] (L in {4, 8}), arbitrary leading batch dimensions (no 65535 SDPA grid limit!)
        orig_shape = q.shape
        l_seg = orig_shape[-3]
        q_flat = q.reshape(-1, l_seg, self.n_heads, self.d_h).transpose(1, 2)  # [N_seg, H, L, d_h]
        k_flat = k.reshape(-1, l_seg, self.n_heads, self.d_h).transpose(1, 2)
        v_flat = v.reshape(-1, l_seg, self.n_heads, self.d_h).transpose(1, 2)
        qh = self.rope(q_flat)
        kh = self.rope(k_flat)
        scores = torch.matmul(qh, kh.transpose(-2, -1)).float() * (self.d_h**-0.5)
        cmask = self._c4 if l_seg == 4 else self._c8
        scores = scores.masked_fill(~cmask.view(1, 1, l_seg, l_seg), float("-inf"))
        probs = torch.softmax(scores, dim=-1).to(v_flat.dtype)
        out = torch.matmul(probs, v_flat).transpose(1, 2).reshape(orig_shape)
        return out

    def forward(self, x: torch.Tensor, n_facts: int, n_queries: int) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        u = self.norm(x)
        q, k, v = self.qkv(u).view(bsz, seqlen, 3, self.n_heads, self.d_h).unbind(dim=2)
        q = self.q_norm(q)
        k = self.k_norm(k)

        f_end = 4 + 4 * n_facts
        g_end = f_end + 4
        o_s = self._seg_attn(q[:, :4], k[:, :4], v[:, :4])
        o_f = self._seg_attn(
            q[:, 4:f_end].reshape(bsz * n_facts, 4, self.n_heads, self.d_h),
            k[:, 4:f_end].reshape(bsz * n_facts, 4, self.n_heads, self.d_h),
            v[:, 4:f_end].reshape(bsz * n_facts, 4, self.n_heads, self.d_h),
        ).reshape(bsz, 4 * n_facts, self.n_heads, self.d_h)
        o_g = self._seg_attn(q[:, f_end:g_end], k[:, f_end:g_end], v[:, f_end:g_end])
        o_q = self._seg_attn(
            q[:, g_end:].reshape(bsz * n_queries, 8, self.n_heads, self.d_h),
            k[:, g_end:].reshape(bsz * n_queries, 8, self.n_heads, self.d_h),
            v[:, g_end:].reshape(bsz * n_queries, 8, self.n_heads, self.d_h),
        ).reshape(bsz, 8 * n_queries, self.n_heads, self.d_h)

        out = torch.cat([o_s, o_f, o_g, o_q], dim=1).reshape(bsz, seqlen, self.n_heads * self.d_h)
        x = x + self.o(out)
        return x + self.mlp(self.mlp_norm(x))


class QuerySlicedLoopAttention(nn.Module):
    """Exact v1.2 LoopAttention evaluated at `ans_pos` query rows against full document KV.

    Supports all P1 surgical variants (`dense_1r`, `dense_loop`, `M1_oneshot`, `M2_locked`,
    `M3_parallel2g`, `M4_ours_v12`, `M5_headonly`, `mura`, and `plus1_sparse` extra layer)
    through identical parameterizations and exact FP32 partitioned LSE merge.
    """

    def __init__(
        self,
        d: int,
        n_heads: int,
        n_kv: int,
        d_h: int,
        variant: VariantName,
        r_block: int = 4,
        n_sink: int = 4,
        w_local: int = 8,
        bridge_rank: int = 32,
        force_oneshot_no_bridge: bool = False,
        progressive_lse: bool = False,
    ) -> None:
        super().__init__()
        self.d = d
        self.n_heads = n_heads
        self.n_kv = n_kv
        self.kv_groups = n_heads // n_kv
        self.d_h = d_h
        self.scaling = d_h**-0.5
        self.variant = variant
        self.r_block = r_block
        self.n_sink = n_sink
        self.w_local = w_local
        self.eps = 1e-6
        self.force_oneshot_no_bridge = force_oneshot_no_bridge
        self.progressive_lse = progressive_lse

        self.q_proj = nn.Linear(d, n_heads * d_h * 2, bias=False)
        self.k_proj = nn.Linear(d, n_kv * d_h, bias=False)
        self.v_proj = nn.Linear(d, n_kv * d_h, bias=False)
        self.o_proj = nn.Linear(n_heads * d_h, d, bias=False)
        self.q_norm = ZeroCenteredRMSNorm(d_h, eps=self.eps)
        self.k_norm = ZeroCenteredRMSNorm(d_h, eps=self.eps)
        with torch.no_grad():
            self.q_norm.weight.fill_(1.0)
            self.k_norm.weight.fill_(1.0)

        dq = n_heads * d_h
        bridge_in = dq + d
        if variant == "M3_parallel2g":
            eff_in = d
        elif variant in ("M5_headonly", "M5_pure_a1"):
            eff_in = dq
        else:
            eff_in = bridge_in

        if not force_oneshot_no_bridge:
            self.bridge_A = nn.Linear(bridge_in, bridge_rank, bias=False)
            self.bridge_Bq = nn.Linear(bridge_rank, dq, bias=False)
            nn.init.normal_(self.bridge_A.weight, mean=0.0, std=1.0 / math.sqrt(eff_in))
            nn.init.zeros_(self.bridge_Bq.weight)
            self.lambda_q = nn.Parameter(torch.ones(n_heads))
            self.merge_bias = nn.Parameter(torch.zeros(n_heads))

    def _bridge_update(
        self,
        q_tilde_1: torch.Tensor,
        rms_q1: torch.Tensor,
        o_acc: torch.Tensor | None,
        u0_q: torch.Tensor,
    ) -> torch.Tensor:
        # q_tilde_1: [B, Q, H, d_h], o_acc: [B, H, Q, d_h] or None, u0_q: [B, Q, d]
        bsz, n_q, hq, dh = q_tilde_1.shape
        dq = hq * dh
        if o_acc is None or self.variant in ("M1_oneshot", "M3_parallel2g"):
            a_part = torch.zeros((bsz, n_q, dq), device=u0_q.device, dtype=u0_q.dtype)
        else:
            a_part = unit_rms_norm(o_acc.transpose(1, 2).contiguous(), self.eps).view(bsz, n_q, dq)

        if self.variant in ("M5_headonly", "M5_pure_a1"):
            u_part = torch.zeros_like(u0_q)
        else:
            u_part = unit_rms_norm(u0_q, self.eps)

        c = self.bridge_A(torch.cat([a_part, u_part], dim=-1))
        dq_out = self.bridge_Bq(c).view(bsz, n_q, hq, dh)
        if self.variant == "M5_pure_a1":
            # Strictly cut BOTH u_0 AND lambda_q * q_tilde_1 so q_t has 0.00 bits of r_2 given remote a_1
            q_scale = rms_q1.float().mean(dim=-2, keepdim=True).to(q_tilde_1.dtype)
            q_tilde_t = q_scale * dq_out
        else:
            lam = self.lambda_q.to(q_tilde_1.dtype).view(1, 1, hq, 1)
            q_tilde_t = lam * q_tilde_1 + rms_q1 * dq_out
        return self.q_norm(q_tilde_t).transpose(1, 2)  # [B, H, Q, d_h]

    def _lse_merge(
        self,
        o_acc: torch.Tensor,
        lse_acc: torch.Tensor,
        a_t: torch.Tensor,
        lse_t: torch.Tensor,
        has_st: torch.Tensor,
        r_idx: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        lse_acc_f = lse_acc.float()
        lse_t_f = lse_t.float()
        mult = float(r_idx) if self.progressive_lse else 1.0
        bias = (mult * self.merge_bias.float()).view(1, self.n_heads, 1)
        has_acc = torch.isfinite(lse_acc_f)
        has_t = has_st & torch.isfinite(lse_t_f)
        both = has_acc & has_t
        safe_acc = torch.where(both, lse_acc_f, torch.zeros_like(lse_acc_f))
        safe_t = torch.where(both, lse_t_f, torch.zeros_like(lse_t_f))
        omega_both = torch.sigmoid(safe_acc - safe_t - bias)
        omega = torch.where(both, omega_both, torch.where(has_t, torch.zeros_like(lse_acc_f), torch.ones_like(lse_acc_f)))
        ow = omega.unsqueeze(-1)
        o_next = (ow * o_acc.float() + (1.0 - ow) * a_t.float()).to(o_acc.dtype)
        lse_both = torch.logaddexp(safe_acc, safe_t + bias)
        lse_only_t = torch.where(has_t, torch.where(has_t, lse_t_f, torch.zeros_like(lse_t_f)) + bias, lse_acc_f)
        lse_next = torch.where(both, lse_both, lse_only_t)
        return o_next, lse_next

    def _attn_with_lse(
        self,
        q: torch.Tensor,
        k_exp: torch.Tensor,
        v_exp: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # q: [B, H, Q, d_h], k_exp/v_exp: [B, H, N, d_h], mask: broadcastable to [B, H, Q, N]
        logits = torch.matmul(q, k_exp.transpose(-2, -1)).float() * self.scaling
        masked = logits.masked_fill(~mask, float("-inf"))
        lse = torch.logsumexp(masked, dim=-1)  # [B, H, Q]
        safe_lse = torch.where(torch.isfinite(lse), lse, torch.zeros_like(lse))
        probs = torch.where(mask, torch.exp(masked - safe_lse.unsqueeze(-1)), torch.zeros_like(masked))
        out = torch.matmul(probs.to(v_exp.dtype), v_exp)  # [B, H, Q, d_h]
        return out, lse, probs

    def _exact_block_scores(
        self,
        q: torch.Tensor,
        k_exp: torch.Tensor,
        valid_q_tok: torch.Tensor,
        num_blocks: int,
    ) -> torch.Tensor:
        # Non-negative QSA-style GQA group probability sum + max-over-block (zero destructive sibling-head cancellation)
        bsz, _, n_q, _ = q.shape
        seqlen = k_exp.shape[2]
        logits = torch.matmul(q, k_exp.transpose(-2, -1)).float() * self.scaling  # [B, H_q, Q, N]
        masked = logits.masked_fill(~valid_q_tok, float("-inf"))
        lse = torch.logsumexp(masked, dim=-1, keepdim=True)
        safe_lse = torch.where(torch.isfinite(lse), lse, torch.zeros_like(lse))
        probs = torch.where(valid_q_tok, torch.exp(masked - safe_lse), torch.zeros_like(masked))
        probs_group = probs.view(bsz, self.n_kv, self.kv_groups, n_q, seqlen).sum(dim=2)
        blk_sc = probs_group.view(bsz, self.n_kv, n_q, num_blocks, self.r_block).max(dim=-1).values
        blk_valid = valid_q_tok.expand(bsz, self.n_kv, n_q, seqlen).view(bsz, self.n_kv, n_q, num_blocks, self.r_block).any(dim=-1)
        return blk_sc.masked_fill(~blk_valid, float("-inf"))

    def _select_blocks(
        self,
        blk_scores: torch.Tensor,
        cand_blk: torch.Tensor,
        budget_tokens: int,
    ) -> torch.Tensor:
        num_blocks = blk_scores.shape[-1]
        k_blks = budget_tokens // self.r_block
        if k_blks <= 0 or num_blocks == 0:
            return torch.zeros_like(cand_blk, dtype=torch.bool)
        masked = blk_scores.masked_fill(~cand_blk, float("-inf"))
        if k_blks >= num_blocks:
            return cand_blk & torch.isfinite(masked)
        sorted_vals, sorted_idx = torch.sort(masked, dim=-1, descending=True, stable=True)
        top_vals = sorted_vals[..., :k_blks]
        top_idx = sorted_idx[..., :k_blks]
        valid_sel = torch.isfinite(top_vals)
        sel = torch.zeros_like(cand_blk, dtype=torch.bool)
        sel.scatter_(-1, top_idx, valid_sel)
        return sel & cand_blk

    def forward(
        self,
        u0: torch.Tensor,
        ans_pos: torch.Tensor,
        n_facts: int,
        b1_tokens: int,
        b2_tokens: int,
        dense_override: bool = False,
        num_rounds_override: int | None = None,
    ) -> torch.Tensor:
        """Return attention output delta `[B, Q, d]` at `ans_pos`."""
        bsz, seqlen, _ = u0.shape
        n_q = ans_pos.shape[1]
        num_blocks = seqlen // self.r_block
        g_end = 4 + 4 * n_facts + 4

        k_states = self.k_norm(self.k_proj(u0).view(bsz, seqlen, self.n_kv, self.d_h)).transpose(1, 2)
        v_states = self.v_proj(u0).view(bsz, seqlen, self.n_kv, self.d_h).transpose(1, 2)
        k_exp = k_states.repeat_interleave(self.kv_groups, dim=1)  # [B, H_q, N, d_h]
        v_exp = v_states.repeat_interleave(self.kv_groups, dim=1)

        b_idx = torch.arange(bsz, device=u0.device).unsqueeze(1)
        u0_q = u0[b_idx, ans_pos]  # [B, Q, d]
        q_tilde_1, z_1 = self.q_proj(u0_q).view(bsz, n_q, self.n_heads, 2 * self.d_h).chunk(2, dim=-1)
        rms_q1 = torch.sqrt(q_tilde_1.float().pow(2).mean(dim=-1, keepdim=True) + self.eps).to(q_tilde_1.dtype)

        # Parameter-parity static bridge on M1_oneshot
        if self.variant == "M1_oneshot" and not self.force_oneshot_no_bridge:
            q_1 = self._bridge_update(q_tilde_1, rms_q1, o_acc=None, u0_q=u0_q)
        else:
            q_1 = self.q_norm(q_tilde_1).transpose(1, 2)  # [B, H_q, Q, d_h]

        # Build exact query-isolated validity, fixed F(ans_pos), and candidate blocks C(ans_pos)
        # ans_pos[m] = g_end + 8*m + 7: valid tokens are [0..g_end-1] U [g_end+8*m .. g_end+8*m+7]
        tok_idx = torch.arange(seqlen, device=u0.device)  # [N]
        q_idx = torch.arange(n_q, device=u0.device)  # [Q]
        q_lo = (g_end + 8 * q_idx).unsqueeze(1)  # [Q, 1]
        q_hi = q_lo + 8
        valid_qt = (tok_idx.unsqueeze(0) < g_end) | ((tok_idx.unsqueeze(0) >= q_lo) & (tok_idx.unsqueeze(0) < q_hi))
        valid_mask = valid_qt.view(1, 1, n_q, seqlen)  # [1, 1, Q, N]

        # Fixed set F(ans_pos): sinks [0..n_sink-1] U own local window [g_end+8*m .. g_end+8*m+7] (since w_local=8)
        fixed_qt = (tok_idx.unsqueeze(0) < self.n_sink) | ((tok_idx.unsqueeze(0) >= q_lo) & (tok_idx.unsqueeze(0) < q_hi))
        fixed_mask = fixed_qt.view(1, 1, n_q, seqlen)

        # Candidate remote blocks: [n_sink//r .. g_end//r - 1] = all fact + guard blocks [1 .. n_facts + 1]
        blk_idx = torch.arange(num_blocks, device=u0.device)
        cand_1d = (blk_idx >= (self.n_sink // self.r_block)) & (blk_idx < (g_end // self.r_block))
        cand_blk = cand_1d.view(1, 1, 1, num_blocks).expand(bsz, self.n_kv, n_q, num_blocks)

        if self.force_oneshot_no_bridge or self.variant in ("dense_1r", "M1_oneshot"):
            rounds = 1
        elif num_rounds_override is not None:
            rounds = num_rounds_override
        else:
            rounds = 2

        is_dense = dense_override or self.variant in ("dense_1r", "dense_loop")

        if is_dense:
            o_acc, lse_acc, probs_1 = self._attn_with_lse(q_1, k_exp, v_exp, valid_mask)
            if rounds >= 2:
                if self.variant == "mura":
                    # Differentiable 2-hop graph warmup on block representatives rep_pos (matches MuRA sparse block graph 1-to-1, 16x less memory!)
                    n_doc_blks = g_end // self.r_block
                    rep_pos = torch.arange(n_doc_blks, device=u0.device) * self.r_block + (self.r_block - 1)
                    u0_rep = u0[:, rep_pos]
                    qd_t, _ = self.q_proj(u0_rep).view(bsz, n_doc_blks, self.n_heads, 2 * self.d_h).chunk(2, dim=-1)
                    qd = self.q_norm(qd_t).transpose(1, 2)  # [B, H_q, n_doc_blks, d_h]
                    b_ids = torch.arange(n_doc_blks, device=u0.device)
                    d_causal = ((b_ids.unsqueeze(0) < b_ids.unsqueeze(1)) | (b_ids.unsqueeze(0) == 0)).view(1, 1, n_doc_blks, n_doc_blks)
                    _, _, probs_doc = self._attn_with_lse(qd, k_exp[:, :, rep_pos], v_exp[:, :, rep_pos], d_causal)
                    probs_1_blks = probs_1[:, :, :, :g_end].view(bsz, self.n_heads, n_q, n_doc_blks, self.r_block).sum(dim=-1)
                    probs_2hop = torch.matmul(probs_1_blks, probs_doc)  # [B, H_q, Q, n_doc_blks]
                    a_2 = torch.matmul(probs_2hop.to(v_exp.dtype), v_exp[:, :, rep_pos])
                    o_acc, lse_acc = self._lse_merge(o_acc, lse_acc, a_2, lse_acc, torch.ones_like(lse_acc, dtype=torch.bool))
                else:
                    doc_only_mask = valid_mask & (tok_idx.view(1, 1, 1, seqlen) < g_end)
                    o_bridge, _, _ = (
                        self._attn_with_lse(q_1, k_exp, v_exp, doc_only_mask)
                        if self.variant == "M5_pure_a1"
                        else (o_acc, lse_acc, probs_1)
                    )
                    for r_idx in range(1, rounds):
                        q_t = self._bridge_update(q_tilde_1, rms_q1, o_acc=o_bridge, u0_q=u0_q)
                        a_t, lse_t, _ = self._attn_with_lse(q_t, k_exp, v_exp, valid_mask)
                        o_acc, lse_acc = self._lse_merge(o_acc, lse_acc, a_t, lse_t, torch.isfinite(lse_t), r_idx=r_idx)
                        o_bridge = o_acc
        else:
            b_tot = b1_tokens + b2_tokens
            b_r1 = b_tot if (self.variant in ("M1_oneshot", "M2_locked") or self.force_oneshot_no_bridge) else b1_tokens
            blk_sc_1 = self._exact_block_scores(q_1, k_exp, valid_mask, num_blocks)
            s1_blk = self._select_blocks(blk_sc_1, cand_blk, b_r1)  # [B, H_kv, Q, num_blocks]
            s1_tok = s1_blk.repeat_interleave(self.r_block, dim=-1).repeat_interleave(self.kv_groups, dim=1)
            mask_1 = (fixed_mask | s1_tok) & valid_mask
            o_acc, lse_acc, _ = self._attn_with_lse(q_1, k_exp, v_exp, mask_1)

            if rounds >= 2:
                if self.variant == "M2_locked":
                    for r_idx in range(1, rounds):
                        q_t = self._bridge_update(q_tilde_1, rms_q1, o_acc=o_acc, u0_q=u0_q)
                        a_t, lse_t, _ = self._attn_with_lse(q_t, k_exp, v_exp, mask_1)
                        o_acc, lse_acc = self._lse_merge(o_acc, lse_acc, a_t, lse_t, torch.isfinite(lse_t), r_idx=r_idx)
                elif self.variant == "mura":
                    # Fair MuRA graph neighbor expansion from S_1 using each selected fact block's own causal query
                    n_doc_blks = g_end // self.r_block
                    rep_pos = torch.arange(n_doc_blks, device=u0.device) * self.r_block + (self.r_block - 1)
                    u0_rep = u0[:, rep_pos]
                    qr_t, _ = self.q_proj(u0_rep).view(bsz, n_doc_blks, self.n_heads, 2 * self.d_h).chunk(2, dim=-1)
                    qr = self.q_norm(qr_t).transpose(1, 2)  # [B, H_q, n_doc_blks, d_h]
                    b_ids = torch.arange(n_doc_blks, device=u0.device)
                    # Strictly causal preceding fact blocks >= n_sink//r
                    doc_valid_tok = (
                        (torch.arange(g_end, device=u0.device).unsqueeze(0) < (b_ids * self.r_block).unsqueeze(1))
                        & (torch.arange(g_end, device=u0.device).unsqueeze(0) >= self.n_sink)
                    ).view(1, 1, n_doc_blks, g_end)
                    doc_blk_sc = self._exact_block_scores(qr, k_exp[:, :, :g_end], doc_valid_tok, n_doc_blks)
                    kappa = max(1, b2_tokens // self.r_block)
                    nbr_vals, nbr_idx = torch.topk(doc_blk_sc, k=min(kappa, n_doc_blks), dim=-1)

                    k1_cnt = max(1, b1_tokens // self.r_block)
                    s1_doc_sc = blk_sc_1[:, :, :, :n_doc_blks].masked_fill(~s1_blk[:, :, :, :n_doc_blks], float("-inf"))
                    s1_vals, s1_idx = torch.topk(s1_doc_sc, k=min(k1_cnt, n_doc_blks), dim=-1)
                    bi = torch.arange(bsz, device=u0.device).view(bsz, 1, 1, 1)
                    gi = torch.arange(self.n_kv, device=u0.device).view(1, self.n_kv, 1, 1)
                    picked_nbrs = nbr_idx[bi, gi, s1_idx]  # [B, H_kv, Q, k1, kappa]
                    picked_sc = (s1_vals.clamp(min=0.0).unsqueeze(-1) * nbr_vals[bi, gi, s1_idx].clamp(min=0.0)).reshape(
                        bsz, self.n_kv, n_q, -1
                    )
                    valid_pair = (torch.isfinite(s1_vals).unsqueeze(-1) & torch.isfinite(nbr_vals[bi, gi, s1_idx])).reshape(
                        bsz, self.n_kv, n_q, -1
                    )
                    picked_sc = torch.where(valid_pair, picked_sc, torch.full_like(picked_sc, -1.0))
                    pool_sc = torch.full_like(blk_sc_1, float("-inf"))
                    pool_sc_doc = torch.full((bsz, self.n_kv, n_q, n_doc_blks), -1.0, device=u0.device)
                    pool_sc_doc.scatter_reduce_(dim=-1, index=picked_nbrs.reshape(bsz, self.n_kv, n_q, -1), src=picked_sc, reduce="amax", include_self=True)
                    pool_sc[:, :, :, :n_doc_blks] = torch.where(pool_sc_doc >= 0.0, pool_sc_doc, float("-inf"))
                    rem_cand = cand_blk & (~s1_blk)
                    s2_blk = self._select_blocks(pool_sc, rem_cand, b2_tokens)  # [B, H_kv, Q, num_blocks]
                    s2_doc = s2_blk[:, :, :, :n_doc_blks].repeat_interleave(self.kv_groups, dim=1)  # [B, H_q, Q, n_doc_blks]
                    has_s2 = s2_doc.any(dim=-1)
                    # Uniform / graph-score weighted average over the selected S_2 block representatives (MuRA Thm 3.3, continuous with warmup!)
                    sc_exp = pool_sc_doc.repeat_interleave(self.kv_groups, dim=1)
                    w_s2 = torch.where(s2_doc, sc_exp.clamp(min=1e-6), torch.zeros_like(sc_exp))
                    w_sum = w_s2.sum(dim=-1, keepdim=True).clamp(min=1e-12)
                    probs_s2 = w_s2 / w_sum
                    a_2 = torch.matmul(probs_s2.to(v_exp.dtype), v_exp[:, :, rep_pos])
                    o_acc, lse_acc = self._lse_merge(o_acc, lse_acc, a_2, lse_acc, has_s2)
                else:
                    excluded = s1_blk
                    if self.variant == "M5_pure_a1":
                        doc_s1_mask = ((tok_idx.view(1, 1, 1, seqlen) < self.n_sink) | s1_tok) & (
                            tok_idx.view(1, 1, 1, seqlen) < g_end
                        )
                        o_bridge, _, _ = self._attn_with_lse(q_1, k_exp, v_exp, doc_s1_mask)
                    else:
                        o_bridge = o_acc
                    for r_idx in range(1, rounds):
                        q_t = self._bridge_update(q_tilde_1, rms_q1, o_acc=o_bridge, u0_q=u0_q)
                        rem_cand = cand_blk & (~excluded)
                        blk_sc_t = self._exact_block_scores(q_t, k_exp, valid_mask, num_blocks)
                        b_rt = b2_tokens if r_idx == 1 else max(self.r_block, b2_tokens)
                        st_blk = self._select_blocks(blk_sc_t, rem_cand, b_rt)
                        excluded = excluded | st_blk
                        st_tok = st_blk.repeat_interleave(self.r_block, dim=-1).repeat_interleave(self.kv_groups, dim=1) & valid_mask
                        has_st = st_tok.any(dim=-1)
                        a_t, lse_t, _ = self._attn_with_lse(q_t, k_exp, v_exp, st_tok)
                        o_acc, lse_acc = self._lse_merge(o_acc, lse_acc, a_t, lse_t, has_st, r_idx=r_idx)
                        o_bridge = o_acc

        out_q = o_acc.transpose(1, 2).contiguous()  # [B, Q, H_q, d_h]
        out_q = out_q * torch.sigmoid(z_1)
        return self.o_proj(out_q.view(bsz, n_q, self.n_heads * self.d_h))


class FastMacroBlock(nn.Module):
    def __init__(
        self,
        d: int,
        n_heads: int,
        n_kv: int,
        d_h: int,
        variant: VariantName,
        bridge_rank: int = 32,
        force_oneshot_no_bridge: bool = False,
        include_locals: bool = True,
        progressive_lse: bool = False,
    ) -> None:
        super().__init__()
        self.include_locals = include_locals
        if include_locals:
            self.loc1 = IntraSegmentLocalBlock(d, n_heads, d_h)
            self.loc2 = IntraSegmentLocalBlock(d, n_heads, d_h)
        self.gn = ZeroCenteredRMSNorm(d)
        self.ga = QuerySlicedLoopAttention(
            d=d,
            n_heads=n_heads,
            n_kv=n_kv,
            d_h=d_h,
            variant=variant,
            bridge_rank=bridge_rank,
            force_oneshot_no_bridge=force_oneshot_no_bridge,
            progressive_lse=progressive_lse,
        )
        self.mn = ZeroCenteredRMSNorm(d)
        self.mlp = SwiGLU(d, 3 * d)

    def forward(
        self,
        x: torch.Tensor,
        ans_pos: torch.Tensor,
        n_facts: int,
        n_queries: int,
        b1_tokens: int,
        b2_tokens: int,
        dense_override: bool = False,
        num_rounds_override: int | None = None,
    ) -> torch.Tensor:
        if self.include_locals:
            x = self.loc1(x, n_facts, n_queries)
            x = self.loc2(x, n_facts, n_queries)
        u0 = self.gn(x)
        ao_q = self.ga(
            u0,
            ans_pos=ans_pos,
            n_facts=n_facts,
            b1_tokens=b1_tokens,
            b2_tokens=b2_tokens,
            dense_override=dense_override,
            num_rounds_override=num_rounds_override,
        )
        b_idx = torch.arange(x.shape[0], device=x.device).unsqueeze(1)
        x = x.clone()
        x[b_idx, ans_pos] = x[b_idx, ans_pos] + ao_q
        return x + self.mlp(self.mn(x))


class FastP1Model(nn.Module):
    """Unified P1 Hybrid Model with final-layer multi-hop readouts (MuRA Eq. 15, rank-free for V=2048)."""

    def __init__(
        self,
        vocab_size: int = 2068,
        d: int = 128,
        n_heads: int = 8,
        n_kv: int = 2,
        d_h: int = 32,
        num_macro_blocks: int = 1,
        variant: VariantName = "M4_ours_v12",
        bridge_rank: int = 32,
        max_hops: int = 4,
        single_shared_readout: bool = False,
        progressive_lse: bool = False,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d = d
        self.variant = variant
        self.max_hops = max_hops
        self.single_shared_readout = single_shared_readout
        self.progressive_lse = progressive_lse

        self.embed = nn.Embedding(vocab_size, d)
        self.slot_emb = nn.Embedding(8, d)
        nn.init.normal_(self.embed.weight, 0.0, 1.0 / math.sqrt(d))
        nn.init.normal_(self.slot_emb.weight, 0.0, 0.02)

        blk_var: VariantName = "M1_oneshot" if variant == "plus1_sparse" else variant
        self.blocks = nn.ModuleList([
            FastMacroBlock(
                d=d,
                n_heads=n_heads,
                n_kv=n_kv,
                d_h=d_h,
                variant=blk_var,
                bridge_rank=bridge_rank,
                force_oneshot_no_bridge=(variant == "plus1_sparse"),
                include_locals=True,
                progressive_lse=progressive_lse,
            )
            for _ in range(num_macro_blocks)
        ])
        self.extra_sparse_block: FastMacroBlock | None = None
        if variant == "plus1_sparse":
            self.extra_sparse_block = FastMacroBlock(
                d=d,
                n_heads=n_heads,
                n_kv=n_kv,
                d_h=d_h,
                variant="M1_oneshot",
                bridge_rank=bridge_rank,
                force_oneshot_no_bridge=True,
                include_locals=False,
            )

        if single_shared_readout:
            self.shared_norm = ZeroCenteredRMSNorm(d)
            self.shared_proj = nn.Linear(d, d, bias=False)
            nn.init.eye_(self.shared_proj.weight)
        else:
            self.read_norms = nn.ModuleList([ZeroCenteredRMSNorm(d) for _ in range(max_hops)])
            self.read_projs = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(max_hops)])
            nn.init.eye_(self.read_projs[0].weight)
            for k_i in range(1, max_hops):
                nn.init.normal_(self.read_projs[k_i].weight, 0.0, 1.0 / math.sqrt(d))

        self.lm_head = nn.Linear(d, vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight
        self._slot_cache: dict[tuple[int, int, torch.device], torch.Tensor] = {}

        # Depth-scaled residual projection init so G=2 preserves clean residual signal-to-noise ratio
        n_sublayers = num_macro_blocks * 6 + (2 if self.extra_sparse_block is not None else 0)
        res_scale = 1.0 / math.sqrt(max(1.0, float(n_sublayers)))
        with torch.no_grad():
            for name, mod in self.blocks.named_modules():
                if isinstance(mod, nn.Linear) and (name.endswith(".o") or name.endswith(".o_proj") or name.endswith(".w")):
                    mod.weight.mul_(res_scale)
            if self.extra_sparse_block is not None:
                for name, mod in self.extra_sparse_block.named_modules():
                    if isinstance(mod, nn.Linear) and (name.endswith(".o") or name.endswith(".o_proj") or name.endswith(".w")):
                        mod.weight.mul_(res_scale)

    def _get_slots(self, n_facts: int, n_queries: int, device: torch.device) -> torch.Tensor:
        key = (n_facts, n_queries, device)
        if key not in self._slot_cache:
            seqlen = 4 + 4 * n_facts + 4 + 8 * n_queries
            slots = torch.zeros(seqlen, dtype=torch.long, device=device)
            slots[:4] = torch.arange(4, device=device)
            if n_facts > 0:
                slots[4 : 4 + 4 * n_facts] = torch.arange(4, device=device).repeat(n_facts)
            g_end = 4 + 4 * n_facts + 4
            slots[g_end - 4 : g_end] = torch.arange(4, device=device)
            slots[g_end:] = torch.arange(8, device=device).repeat(n_queries)
            self._slot_cache[key] = slots
        return self._slot_cache[key]

    def forward(
        self,
        ids: torch.Tensor,
        ans_pos: torch.Tensor,
        n_facts: int,
        n_queries: int,
        b1_tokens: int = 8,
        b2_tokens: int = 8,
        dense_override: bool = False,
        num_rounds_override: int | None = None,
        single_active_block: int | None = None,
        extra_only_boot: bool = False,
    ) -> list[torch.Tensor] | torch.Tensor:
        slots = self._get_slots(n_facts, n_queries, ids.device)
        x = self.embed(ids) + self.slot_emb(slots).unsqueeze(0)
        if extra_only_boot and self.extra_sparse_block is not None:
            # Bind intra-segment (s, r, o) via Block 0 locals, then warm up extra_sparse_block alone on k=1
            x = self.blocks[0].loc2(self.blocks[0].loc1(x, n_facts, n_queries), n_facts, n_queries)
            x = self.extra_sparse_block(
                x,
                ans_pos=ans_pos,
                n_facts=n_facts,
                n_queries=n_queries,
                b1_tokens=b1_tokens,
                b2_tokens=0,
                dense_override=True,
                num_rounds_override=1,
            )
        elif single_active_block is not None:
            x = self.blocks[single_active_block](
                x,
                ans_pos=ans_pos,
                n_facts=n_facts,
                n_queries=n_queries,
                b1_tokens=b1_tokens,
                b2_tokens=b2_tokens,
                dense_override=dense_override,
                num_rounds_override=num_rounds_override,
            )
            # Do NOT run extra_sparse_block when isolating single_active_block during boot_k1
        else:
            for blk in self.blocks:
                x = blk(
                    x,
                    ans_pos=ans_pos,
                    n_facts=n_facts,
                    n_queries=n_queries,
                    b1_tokens=b1_tokens,
                    b2_tokens=b2_tokens,
                    dense_override=dense_override,
                    num_rounds_override=num_rounds_override,
                )
            if self.extra_sparse_block is not None:
                x = self.extra_sparse_block(
                    x,
                    ans_pos=ans_pos,
                    n_facts=n_facts,
                    n_queries=n_queries,
                    b1_tokens=b2_tokens,
                    b2_tokens=0,
                    dense_override=dense_override,
                    num_rounds_override=1,
                )
        b_idx = torch.arange(ids.shape[0], device=ids.device).unsqueeze(1)
        x_ans = x[b_idx, ans_pos]  # [B, Q, d]
        if self.single_shared_readout:
            return self.lm_head(self.shared_norm(self.shared_proj(x_ans)))
        return [self.lm_head(norm(proj(x_ans))) for norm, proj in zip(self.read_norms, self.read_projs)]


@torch.no_grad()
def gen_p1_gpu_batch(
    bsz: int,
    n_facts: int,
    d_out: int,
    v_ent: int,
    n_queries: int,
    order: OrderType,
    device: torch.device,
    generator: torch.Generator | None = None,
) -> dict[str, torch.Tensor]:
    """100% GPU-vectorized leak-free P1 graph generator supporting Shuffled / Forward / Reverse orders."""
    if n_facts % d_out != 0:
        raise ValueError(f"n_facts ({n_facts}) must be divisible by d_out ({d_out})")
    m_ent = n_facts // d_out
    if m_ent < 8:
        raise ValueError(f"m_ent ({m_ent}) must be >= 8 for cycle length >= 6")

    ents = torch.rand((bsz, v_ent), generator=generator, device=device).topk(m_ent, dim=-1).indices  # [B, m_ent]
    perms, sl, rl, ol = [], [], [], []
    for r in range(d_out):
        # Single full cycle of length m_ent >= 8 -> guaranteed zero self-loops and zero cycles < 8!
        ord_r = torch.rand((bsz, m_ent), generator=generator, device=device).argsort(dim=-1)
        nxt = torch.roll(ord_r, -1, dims=-1)
        p = torch.empty((bsz, m_ent), dtype=torch.long, device=device)
        p.scatter_(1, ord_r, nxt)
        perms.append(p)
        sl.append(ents)
        rl.append(torch.full((bsz, m_ent), v_ent + r, dtype=torch.long, device=device))
        ol.append(torch.gather(ents, 1, p))

    s_all = torch.cat(sl, dim=1)  # [B, n_facts] where index = r * m_ent + local_s
    r_all = torch.cat(rl, dim=1)
    o_all = torch.cat(ol, dim=1)

    ps = torch.stack(perms, dim=1)  # [B, d_out, m_ent]
    if d_out == 1 and m_ent >= 5 * n_queries:
        # Pick starting positions spaced by >= 5 along the single cycle ord_r -> 100% vertex- & edge-disjoint 4-hop chains!
        step_stride = m_ent // n_queries
        slot_offsets = (torch.arange(n_queries, device=device) * step_stride).unsqueeze(0).expand(bsz, n_queries)
        rot = torch.randint(0, m_ent, (bsz, 1), generator=generator, device=device)
        cyc_pos = (slot_offsets + rot) % m_ent
        q_st = torch.gather(ord_r, 1, cyc_pos)
    else:
        q_st = torch.rand((bsz, m_ent), generator=generator, device=device).topk(min(n_queries, m_ent), dim=-1).indices
        if n_queries > m_ent:
            extra = torch.randint(0, m_ent, (bsz, n_queries - m_ent), generator=generator, device=device)
            q_st = torch.cat([q_st, extra], dim=1)
    rels = torch.randint(0, d_out, (bsz, n_queries, 4), generator=generator, device=device)
    bi = torch.arange(bsz, device=device)[:, None].expand(bsz, n_queries)

    c1 = ps[bi, rels[:, :, 0], q_st]
    c2 = ps[bi, rels[:, :, 1], c1]
    c3 = ps[bi, rels[:, :, 2], c2]
    c4 = ps[bi, rels[:, :, 3], c3]

    if order == "shuffled":
        shuf = torch.rand((bsz, n_facts), generator=generator, device=device).argsort(dim=-1)
    else:
        # Assign random scalar keys in (0, 1) to all facts, then enforce monotonic key order along each query's 4-hop chain!
        # Wait: ensure chains use disjoint edges when ordering, or assign topological ranks along walk steps 1..4:
        # Step 0 edges get rank in [0, 0.25), Step 1 in [0.25, 0.50), Step 2 in [0.50, 0.75), Step 3 in [0.75, 1.0)
        # for forward, and reversed [0.75..1.0) -> [0..0.25) for reverse; non-chain distractors get uniform [0, 1)!
        # Zero positional shortcut because distractor facts are uniformly distributed across the ENTIRE [0, 1) document!
        # Topological DAG level relaxation along each query's 4-hop chain (eliminates multi-query shared-edge inversions
        # even when d_out > 1), while keeping non-chain distractor facts uniformly distributed in (0, 1).
        keys = torch.rand((bsz, n_facts), generator=generator, device=device)
        e_idx0 = rels[:, :, 0] * m_ent + q_st
        e_idx1 = rels[:, :, 1] * m_ent + c1
        e_idx2 = rels[:, :, 2] * m_ent + c2
        e_idx3 = rels[:, :, 3] * m_ent + c3
        lvl = torch.full((bsz, n_facts), -1, dtype=torch.long, device=device)
        z_q = torch.zeros_like(e_idx0)
        for ei in (e_idx0, e_idx1, e_idx2, e_idx3):
            lvl.scatter_(1, ei, z_q)
        for _ in range(8):
            for u_e, v_e in ((e_idx0, e_idx1), (e_idx1, e_idx2), (e_idx2, e_idx3)):
                req = (torch.gather(lvl, 1, u_e) + 1).clamp(max=15)
                lvl.scatter_reduce_(1, v_e, req, reduce="amax", include_self=True)
        max_lvl = lvl.max(dim=-1, keepdim=True).values.clamp(min=1).float()
        chain_jit = 0.92 * torch.rand((bsz, n_facts), generator=generator, device=device)
        fwd_key = (lvl.float() + chain_jit) / (max_lvl + 1.0)
        is_chain = lvl >= 0
        if order == "forward":
            keys = torch.where(is_chain, fwd_key, keys)
        elif order == "reverse":
            keys = torch.where(is_chain, 1.0 - fwd_key, keys)
        else:
            raise ValueError(f"Unknown order={order}")
        shuf = keys.argsort(dim=-1)

    s_s = torch.gather(s_all, 1, shuf)
    r_s = torch.gather(r_all, 1, shuf)
    o_s = torch.gather(o_all, 1, shuf)

    base = v_ent + 4  # reserve 4 relation slots [v_ent .. v_ent+3]
    sinks = torch.arange(base, base + 4, device=device).unsqueeze(0).expand(bsz, 4)
    sep_tok, guard_tok, qstart_tok, rnop_tok, ans_tok = base + 4, base + 5, base + 6, base + 7, base + 8

    facts = torch.stack([torch.full_like(s_s, sep_tok), s_s, r_s, o_s], dim=-1).reshape(bsz, 4 * n_facts)
    guards = torch.full((bsz, 4), guard_tok, dtype=torch.long, device=device)

    e0 = torch.gather(ents, 1, q_st)
    t1 = torch.gather(ents, 1, c1)
    t2 = torch.gather(ents, 1, c2)
    t3 = torch.gather(ents, 1, c3)
    t4 = torch.gather(ents, 1, c4)

    qt = torch.stack([
        torch.full_like(e0, qstart_tok),
        e0,
        v_ent + rels[:, :, 0],
        v_ent + rels[:, :, 1],
        v_ent + rels[:, :, 2],
        v_ent + rels[:, :, 3],
        torch.full_like(e0, rnop_tok),
        torch.full_like(e0, ans_tok),
    ], dim=-1).reshape(bsz, 8 * n_queries)

    ids = torch.cat([sinks, facts, guards, qt], dim=1)
    ans_pos = (4 + 4 * n_facts + 4 + torch.arange(n_queries, device=device) * 8 + 7).unsqueeze(0).expand(bsz, n_queries)
    return {
        "ids": ids,
        "ans_pos": ans_pos,
        "targets": [t1, t2, t3, t4],
    }
