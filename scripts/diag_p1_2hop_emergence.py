"""Controlled 90-second diagnostic of 2-hop emergence in G=1/T=1, G=2/T=1, and G=1/T=2 (LoopAttention v1.2)."""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.models.loop_attention import LoopAttention, LoopAttentionConfig, ZeroCenteredRMSNorm


class LocalRoPE(nn.Module):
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
        # x: [B_seg, H, L, d_h]
        l = x.shape[2]
        c = self.cos[:l].view(1, 1, l, -1)
        s = self.sin[:l].view(1, 1, l, -1)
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


class SegmentLocalAttnRoPE(nn.Module):
    """Exact intra-segment causal attention with translation-invariant intra-segment RoPE & QK-norm."""

    def __init__(self, d: int, n_heads: int, d_h: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.d_h = d_h
        self.norm = ZeroCenteredRMSNorm(d)
        self.qkv = nn.Linear(d, 3 * n_heads * d_h, bias=False)
        self.q_norm = ZeroCenteredRMSNorm(d_h)
        self.k_norm = ZeroCenteredRMSNorm(d_h)
        self.rope = LocalRoPE(d_h, max_len=16)
        self.o = nn.Linear(n_heads * d_h, d, bias=False)
        self.mlp_norm = ZeroCenteredRMSNorm(d)
        self.mlp = SwiGLU(d, 3 * d)

    def _seg_attn(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        # q, k, v: [B_seg, L, H, d_h]
        qh = self.rope(q.transpose(1, 2))
        kh = self.rope(k.transpose(1, 2))
        vh = v.transpose(1, 2)
        return F.scaled_dot_product_attention(qh, kh, vh, is_causal=True).transpose(1, 2)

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


class MacroBlock(nn.Module):
    def __init__(self, d: int, n_heads: int, n_kv: int, d_h: int, l_idx: int, num_rounds: int, mode: str, b_total: int, b1: int | None, b2: int | None, bridge_rank: int, doc_keep_only: bool = False) -> None:
        super().__init__()
        self.doc_keep_only = doc_keep_only
        self.loc1 = SegmentLocalAttnRoPE(d, n_heads, d_h)
        self.loc2 = SegmentLocalAttnRoPE(d, n_heads, d_h)
        self.gn = ZeroCenteredRMSNorm(d)
        cfg = LoopAttentionConfig(
            hidden_size=d,
            num_attention_heads=n_heads,
            num_key_value_heads=n_kv,
            head_dim=d_h,
            layer_idx=l_idx,
            mode=mode,  # type: ignore[arg-type]
            num_rounds=num_rounds,
            r_block=4,
            n_sink=4,
            w_local=8,
            B_total=b_total,
            B_1=b1,
            B_2=b2,
            bridge_rank=bridge_rank,
            router_type="exact_qk",
            exact_qk_agg="max",
        )
        self.ga = LoopAttention(cfg)
        self.mn = ZeroCenteredRMSNorm(d)
        self.mlp = SwiGLU(d, 3 * d)

    def forward(self, x: torch.Tensor, n_facts: int, n_queries: int, mask: torch.Tensor, km: torch.Tensor, num_rounds: int | None = None) -> torch.Tensor:
        x = self.loc1(x, n_facts, n_queries)
        x = self.loc2(x, n_facts, n_queries)
        ao, _ = self.ga(self.gn(x), position_embeddings=None, attention_mask=mask, keep_mask=km, num_rounds=num_rounds)
        if self.doc_keep_only:
            ao = ao * km.unsqueeze(-1).to(ao.dtype)
        x = x + ao
        return x + self.mlp(self.mn(x))


class DiagHybridModel(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d: int,
        n_heads: int,
        n_kv: int,
        d_h: int,
        num_macro_blocks: int,
        num_rounds: int,
        mode: str,
        b_total: int,
        b1: int | None,
        b2: int | None,
        bridge_rank: int,
        n_facts: int,
        n_queries: int,
        tie_lm_head: bool = True,
        doc_keep_only: bool = False,
    ) -> None:
        super().__init__()
        self.n_facts = n_facts
        self.n_queries = n_queries
        self.seqlen = 4 + 4 * n_facts + 4 + 8 * n_queries
        self.embed = nn.Embedding(vocab_size, d)
        self.slot_emb = nn.Embedding(8, d)
        nn.init.normal_(self.embed.weight, 0.0, 1.0 / math.sqrt(d))
        nn.init.normal_(self.slot_emb.weight, 0.0, 1.0 / math.sqrt(d))

        self.blocks = nn.ModuleList([
            MacroBlock(d, n_heads, n_kv, d_h, i, num_rounds, mode, b_total, b1, b2, bridge_rank, doc_keep_only=doc_keep_only)
            for i in range(num_macro_blocks)
        ])
        self.final_norm = ZeroCenteredRMSNorm(d)
        self.lm_head = nn.Linear(d, vocab_size, bias=False)
        self.logit_scale = nn.Parameter(torch.tensor(1.0))
        if tie_lm_head:
            self.lm_head.weight = self.embed.weight
        else:
            nn.init.normal_(self.lm_head.weight, 0.0, 1.0 / math.sqrt(d))

        slots = torch.zeros(self.seqlen, dtype=torch.long)
        slots[:4] = torch.arange(4)
        for f in range(n_facts):
            slots[4 + 4 * f : 8 + 4 * f] = torch.arange(4)
        g_end = 4 + 4 * n_facts + 4
        for m in range(n_queries):
            slots[g_end + 8 * m : g_end + 8 * (m + 1)] = torch.arange(8)
        self.register_buffer("slot_ids", slots, persistent=False)

        idx = torch.arange(self.seqlen)
        row, col = idx.unsqueeze(1), idx.unsqueeze(0)
        q_iso = (row < g_end) & (col <= row)
        for m in range(n_queries):
            lo, hi = g_end + 8 * m, g_end + 8 * (m + 1)
            # Strict anti-CoT query mask: ONLY ANS (hi-1) may attend to document [0..g_end);
            # non-ANS query tokens [lo..hi-2] attend ONLY locally within their own query!
            is_ans = row == (hi - 1)
            q_iso |= is_ans & ((col < g_end) | ((col >= lo) & (col <= row)))
            q_iso |= (row >= lo) & (row < hi - 1) & (col >= lo) & (col <= row)
        self.register_buffer("attn_mask_4d", q_iso.view(1, 1, self.seqlen, self.seqlen), persistent=False)

        km = torch.zeros((1, self.seqlen), dtype=torch.bool)
        for m in range(n_queries):
            km[:, g_end + 8 * m + 7] = True
        self.register_buffer("keep_mask", km, persistent=False)

    def forward(self, ids: torch.Tensor, ans_pos: torch.Tensor, num_rounds: int | None = None) -> torch.Tensor:
        bsz = ids.shape[0]
        x = self.embed(ids) + self.slot_emb(self.slot_ids).unsqueeze(0)
        mask = self.attn_mask_4d.expand(bsz, 1, self.seqlen, self.seqlen)
        km = self.keep_mask.expand(bsz, self.seqlen)
        for blk in self.blocks:
            x = blk(x, self.n_facts, self.n_queries, mask, km, num_rounds=num_rounds)
        x = self.final_norm(x)
        b_idx = torch.arange(bsz, device=x.device).unsqueeze(1)
        return self.lm_head(x[b_idx, ans_pos]) * self.logit_scale.to(x.dtype)


@torch.no_grad()
def gen_batch(bsz: int, n_facts: int, d_out: int, v_ent: int, n_queries: int, hop_mode: str, device: torch.device):
    m_ent = n_facts // d_out
    ents = torch.rand((bsz, v_ent), device=device).topk(m_ent, dim=-1).indices
    perms, s_l, r_l, o_l = [], [], [], []
    for r in range(d_out):
        # Single cycle of length m_ent (guarantees zero self-loops & zero 2-cycles when m_ent >= 3)
        ord_r = torch.rand((bsz, m_ent), device=device).argsort(dim=-1)
        nxt = torch.roll(ord_r, -1, dims=-1)
        p = torch.empty((bsz, m_ent), dtype=torch.long, device=device)
        p.scatter_(1, ord_r, nxt)
        perms.append(p)
        s_l.append(ents)
        r_l.append(torch.full((bsz, m_ent), v_ent + r, dtype=torch.long, device=device))
        o_l.append(torch.gather(ents, 1, p))
    s_all, r_all, o_all = torch.cat(s_l, 1), torch.cat(r_l, 1), torch.cat(o_l, 1)
    shuf = torch.rand((bsz, n_facts), device=device).argsort(dim=-1)
    s_s, r_s, o_s = torch.gather(s_all, 1, shuf), torch.gather(r_all, 1, shuf), torch.gather(o_all, 1, shuf)

    SEP = v_ent + d_out + 4
    GUARD, QSTART, RNOP, H1, H2, H3, ANS = SEP + 1, SEP + 2, SEP + 3, SEP + 4, SEP + 5, SEP + 6, SEP + 7
    sinks = torch.arange(v_ent + d_out, v_ent + d_out + 4, device=device).unsqueeze(0).expand(bsz, 4)
    facts = torch.stack([torch.full_like(s_s, SEP), s_s, r_s, o_s], dim=-1).reshape(bsz, 4 * n_facts)
    guards = torch.full((bsz, 4), GUARD, dtype=torch.long, device=device)

    q_st = torch.randint(0, m_ent, (bsz, n_queries), device=device)
    rels = torch.randint(0, d_out, (bsz, n_queries, 3), device=device)
    ps = torch.stack(perms, dim=1)
    bi = torch.arange(bsz, device=device)[:, None].expand(bsz, n_queries)
    c1 = ps[bi, rels[:, :, 0], q_st]
    c2 = ps[bi, rels[:, :, 1], c1]
    c3 = ps[bi, rels[:, :, 2], c2]

    if hop_mode == "pure2":
        hops = torch.full((bsz, n_queries), 2, dtype=torch.long, device=device)
    elif hop_mode == "mix12":
        half = n_queries // 2
        hops = torch.tensor([1] * half + [2] * (n_queries - half), device=device).unsqueeze(0).expand(bsz, n_queries)
    elif hop_mode == "mix123":
        hops = torch.tensor([1, 1, 2, 2, 2, 3, 3, 3][:n_queries], device=device).unsqueeze(0).expand(bsz, n_queries)
    else:
        raise ValueError(hop_mode)

    e0 = torch.gather(ents, 1, q_st)
    ek = torch.where(hops == 1, c1, torch.where(hops == 2, c2, c3))
    tgt = torch.gather(ents, 1, ek)
    htok = torch.where(hops == 1, torch.full_like(hops, H1), torch.where(hops == 2, torch.full_like(hops, H2), torch.full_like(hops, H3)))

    qt = torch.stack([
        torch.full((bsz, n_queries), QSTART, device=device),
        e0,
        v_ent + rels[:, :, 0],
        torch.where(hops >= 2, v_ent + rels[:, :, 1], torch.full_like(hops, RNOP)),
        torch.where(hops >= 3, v_ent + rels[:, :, 2], torch.full_like(hops, RNOP)),
        torch.full_like(hops, RNOP),
        htok,
        torch.full((bsz, n_queries), ANS, device=device),
    ], dim=-1)
    ids = torch.cat([sinks, facts, guards, qt.reshape(bsz, 8 * n_queries)], dim=1)
    ans_pos = (4 + 4 * n_facts + 4 + torch.arange(n_queries, device=device) * 8 + 7).unsqueeze(0).expand(bsz, n_queries)
    return ids, ans_pos, tgt, hops


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--v_ent", type=int, default=64)
    ap.add_argument("--n_facts", type=int, default=64)
    ap.add_argument("--d_out", type=int, default=4)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--g", type=int, default=1)
    ap.add_argument("--t", type=int, default=1)
    ap.add_argument("--mode", type=str, default="dense")
    ap.add_argument("--b_total", type=int, default=16)
    ap.add_argument("--b1", type=int, default=None)
    ap.add_argument("--b2", type=int, default=None)
    ap.add_argument("--hop_mode", type=str, default="mix12")
    ap.add_argument("--untie_lm_head", action="store_true")
    ap.add_argument("--doc_keep_only", action="store_true")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--bsz", type=int, default=256)
    args = ap.parse_args()

    torch.manual_seed(42)
    device = torch.device("cuda")
    vocab_size = args.v_ent + args.d_out + 16
    model = DiagHybridModel(
        vocab_size=vocab_size,
        d=args.d,
        n_heads=8,
        n_kv=2,
        d_h=32,
        num_macro_blocks=args.g,
        num_rounds=args.t,
        mode=args.mode,
        b_total=args.b_total,
        b1=args.b1,
        b2=args.b2,
        bridge_rank=32,
        n_facts=args.n_facts,
        n_queries=8,
        tie_lm_head=not args.untie_lm_head,
        doc_keep_only=args.doc_keep_only,
    ).to(device)

    decay, nodecay = [], []
    for n, p in model.named_parameters():
        if p.ndim < 2 or "embed" in n or "slot" in n or "norm" in n or "lambda" in n or "bias" in n or "scale" in n:
            nodecay.append(p)
        else:
            decay.append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.01}, {"params": nodecay, "weight_decay": 0.0}], lr=args.lr)

    t0 = time.monotonic()
    for step in range(1, args.steps + 1):
        ids, ans_pos, tgt, _ = gen_batch(args.bsz, args.n_facts, args.d_out, args.v_ent, 8, args.hop_mode, device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(ids, ans_pos)
            loss = F.cross_entropy(logits.float().view(-1, vocab_size), tgt.view(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step in (250, 500, 1000, 1500, 2000, 2500, 3000, 3500, args.steps):
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                ev_ids, ev_pos, ev_tgt, ev_hops = gen_batch(256, args.n_facts, args.d_out, args.v_ent, 8, args.hop_mode, device)
                ev_logits = model(ev_ids, ev_pos)
                pred = ev_logits.argmax(-1)
                corr = pred == ev_tgt
                res = []
                for k in (1, 2, 3):
                    mk = ev_hops == k
                    if mk.any():
                        res.append(f"k{k}={corr[mk].float().mean().item():.3f}")
                # Check extrap T=3 on pure2/mix12 if t==2
                if args.t == 2:
                    ev3_ids, ev3_pos, ev3_tgt, _ = gen_batch(128, args.n_facts, args.d_out, args.v_ent, 8, "mix123", device)
                    p3 = model(ev3_ids, ev3_pos, num_rounds=3).argmax(-1)
                    # last 3 queries are k=3
                    k3_ext = (p3[:, 5:] == ev3_tgt[:, 5:]).float().mean().item()
                    res.append(f"extT3_k3={k3_ext:.3f}")
                b_info = ""
                if args.t >= 2:
                    mb = model.blocks[0].ga.merge_bias.detach()
                    bq_n = model.blocks[0].ga.bridge_Bq.weight.detach().norm().item()
                    b_info = f" | bq={bq_n:.2f} bias=[{mb.min().item():.2f},{mb.max().item():.2f}]"
            print(f"[{args.name}] s={step:>4} dt={time.monotonic()-t0:>5.1f}s loss={loss.item():.3f} | {' '.join(res)}{b_info}", flush=True)


if __name__ == "__main__":
    main()
