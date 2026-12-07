"""Fast 2-minute calibration of P1 Positive Control (G=2,T=1), Negative Control (G=1,T=1), and LoopAttention v1.2 (G=1,T=2)."""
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


class SwiGLU(nn.Module):
    def __init__(self, d: int, d_ff: int) -> None:
        super().__init__()
        self.g = nn.Linear(d, d_ff, bias=False)
        self.u = nn.Linear(d, d_ff, bias=False)
        self.w = nn.Linear(d_ff, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w(F.silu(self.g(x)) * self.u(x))


class SegmentLocalAttn(nn.Module):
    """Exact intra-segment causal attention (4-token facts, 6-token queries) — zero cross-fact leak."""

    def __init__(self, d: int, n_heads: int, d_h: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.d_h = d_h
        self.norm = ZeroCenteredRMSNorm(d)
        self.qkv = nn.Linear(d, 3 * n_heads * d_h, bias=False)
        self.o = nn.Linear(n_heads * d_h, d, bias=False)
        self.mlp_norm = ZeroCenteredRMSNorm(d)
        self.mlp = SwiGLU(d, 3 * d)

    def forward(self, x: torch.Tensor, n_facts: int, n_queries: int) -> torch.Tensor:
        bsz, seqlen, d = x.shape
        u = self.norm(x)
        q, k, v = self.qkv(u).view(bsz, seqlen, 3, self.n_heads, self.d_h).unbind(dim=2)
        # Sinks [0..3]
        f_end = 4 + 4 * n_facts
        q_s = q[:, :4].transpose(1, 2)
        k_s = k[:, :4].transpose(1, 2)
        v_s = v[:, :4].transpose(1, 2)
        o_s = F.scaled_dot_product_attention(q_s, k_s, v_s, is_causal=True).transpose(1, 2)

        # Facts [4 .. 4+4*E]: reshape to [B*E, H, 4, d_h]
        q_f = q[:, 4:f_end].reshape(bsz * n_facts, 4, self.n_heads, self.d_h).transpose(1, 2)
        k_f = k[:, 4:f_end].reshape(bsz * n_facts, 4, self.n_heads, self.d_h).transpose(1, 2)
        v_f = v[:, 4:f_end].reshape(bsz * n_facts, 4, self.n_heads, self.d_h).transpose(1, 2)
        o_f = F.scaled_dot_product_attention(q_f, k_f, v_f, is_causal=True).transpose(1, 2).reshape(bsz, 4 * n_facts, self.n_heads, self.d_h)

        # Guard [f_end .. f_end+4]
        g_end = f_end + 4
        q_g = q[:, f_end:g_end].transpose(1, 2)
        k_g = k[:, f_end:g_end].transpose(1, 2)
        v_g = v[:, f_end:g_end].transpose(1, 2)
        o_g = F.scaled_dot_product_attention(q_g, k_g, v_g, is_causal=True).transpose(1, 2)

        # Queries [g_end .. g_end + 8*Q]: reshape to [B*Q, H, 8, d_h]
        q_q = q[:, g_end:].reshape(bsz * n_queries, 8, self.n_heads, self.d_h).transpose(1, 2)
        k_q = k[:, g_end:].reshape(bsz * n_queries, 8, self.n_heads, self.d_h).transpose(1, 2)
        v_q = v[:, g_end:].reshape(bsz * n_queries, 8, self.n_heads, self.d_h).transpose(1, 2)
        o_q = F.scaled_dot_product_attention(q_q, k_q, v_q, is_causal=True).transpose(1, 2).reshape(bsz, 8 * n_queries, self.n_heads, self.d_h)

        out = torch.cat([o_s, o_f, o_g, o_q], dim=1).reshape(bsz, seqlen, self.n_heads * self.d_h)
        x = x + self.o(out)
        return x + self.mlp(self.mlp_norm(x))


class CompactHybridModel(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d: int,
        n_heads: int,
        n_kv: int,
        d_h: int,
        num_global_layers: int,
        num_rounds: int,
        mode: str,
        b_total: int,
        bridge_rank: int,
        n_facts: int,
        n_queries: int,
    ) -> None:
        super().__init__()
        self.n_facts = n_facts
        self.n_queries = n_queries
        self.seqlen = 4 + 4 * n_facts + 4 + 8 * n_queries
        self.embed = nn.Embedding(vocab_size, d)
        self.slot_emb = nn.Embedding(8, d)
        nn.init.normal_(self.embed.weight, 0.0, 1.0 / math.sqrt(d))
        nn.init.normal_(self.slot_emb.weight, 0.0, 0.05)

        self.local1 = SegmentLocalAttn(d, n_heads, d_h)
        self.local2 = SegmentLocalAttn(d, n_heads, d_h)

        self.global_norms = nn.ModuleList()
        self.globals = nn.ModuleList()
        self.mlp_norms = nn.ModuleList()
        self.mlps = nn.ModuleList()
        for l_idx in range(num_global_layers):
            self.global_norms.append(ZeroCenteredRMSNorm(d))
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
                bridge_rank=bridge_rank,
                router_type="exact_qk",
                exact_qk_agg="max",
            )
            la = LoopAttention(cfg)
            self.globals.append(la)
            self.mlp_norms.append(ZeroCenteredRMSNorm(d))
            self.mlps.append(SwiGLU(d, 3 * d))

        self.final_norm = ZeroCenteredRMSNorm(d)
        self.lm_head = nn.Linear(d, vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight
        self.logit_scale = nn.Parameter(torch.tensor(2.0))

        # Build slot_ids and 4D query-isolation mask + keep_mask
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
            q_iso |= (row >= lo) & (row < hi) & ((col < g_end) | ((col >= lo) & (col <= row)))
        self.register_buffer("attn_mask_4d", q_iso.view(1, 1, self.seqlen, self.seqlen), persistent=False)

        km = torch.zeros((1, self.seqlen), dtype=torch.bool)
        km[:, g_end:] = True
        self.register_buffer("keep_mask", km, persistent=False)

    def forward(self, ids: torch.Tensor, ans_pos: torch.Tensor, num_rounds: int | None = None) -> torch.Tensor:
        bsz = ids.shape[0]
        x = self.embed(ids) + self.slot_emb(self.slot_ids).unsqueeze(0)
        x = self.local1(x, self.n_facts, self.n_queries)
        x = self.local2(x, self.n_facts, self.n_queries)
        mask = self.attn_mask_4d.expand(bsz, 1, self.seqlen, self.seqlen)
        km = self.keep_mask.expand(bsz, self.seqlen)
        for gn, ga, mn, ml in zip(self.global_norms, self.globals, self.mlp_norms, self.mlps):
            attn_out, _ = ga(gn(x), position_embeddings=None, attention_mask=mask, keep_mask=km, num_rounds=num_rounds)
            x = x + attn_out
            x = x + ml(mn(x))
        x = self.final_norm(x)
        b_idx = torch.arange(bsz, device=x.device).unsqueeze(1)
        return self.lm_head(x[b_idx, ans_pos]) * self.logit_scale.to(x.dtype)


@torch.no_grad()
def gen_compact_batch(bsz: int, n_facts: int, d_out: int, v_ent: int, n_queries: int, max_hops: int, device: torch.device):
    m_ent = n_facts // d_out
    ents = torch.rand((bsz, v_ent), device=device).topk(m_ent, dim=-1).indices
    perms, s_l, r_l, o_l = [], [], [], []
    for r in range(d_out):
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

    if max_hops == 1:
        hops = torch.ones((bsz, n_queries), dtype=torch.long, device=device)
    else:
        half = n_queries // 2
        hops = torch.tensor([1] * half + [2] * (n_queries - half), device=device).unsqueeze(0).expand(bsz, n_queries)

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
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--g", type=int, default=1)
    ap.add_argument("--t", type=int, default=1)
    ap.add_argument("--mode", type=str, default="dense")
    ap.add_argument("--b_total", type=int, default=16)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--bsz", type=int, default=256)
    args = ap.parse_args()

    torch.manual_seed(42)
    device = torch.device("cuda")
    vocab_size = args.v_ent + args.d_out + 16
    model = CompactHybridModel(
        vocab_size=vocab_size,
        d=args.d,
        n_heads=4,
        n_kv=2,
        d_h=32,
        num_global_layers=args.g,
        num_rounds=args.t,
        mode=args.mode,
        b_total=args.b_total,
        bridge_rank=32,
        n_facts=args.n_facts,
        n_queries=8,
    ).to(device)

    decay, nodecay = [], []
    for n, p in model.named_parameters():
        if p.ndim < 2 or "embed" in n or "slot" in n or "norm" in n or "lambda" in n or "bias" in n or "scale" in n:
            nodecay.append(p)
        else:
            decay.append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.01}, {"params": nodecay, "weight_decay": 0.0}], lr=2e-3)

    t0 = time.monotonic()
    for step in range(1, args.steps + 1):
        # Anneal sparse budget in second half if sparse mode
        if args.mode == "disjoint_loop_sparse":
            if step <= 2000:
                b_cur = args.n_facts * 4
            elif step <= 3000:
                prog = (step - 2000) / 1000.0
                b_cur = max(args.b_total, int(round(args.n_facts * 4 * (1.0 - prog) + args.b_total * prog) // 4) * 4)
            else:
                b_cur = args.b_total
            b1_cur = args.b_total // 2
            for ga in model.globals:
                ga.B_total = b_cur
                ga.B_1 = b1_cur
                ga.B_2 = max(4, b_cur - b1_cur)
        elif args.mode == "one_shot_sparse":
            if step <= 2000:
                b_cur = args.n_facts * 4
            elif step <= 3000:
                prog = (step - 2000) / 1000.0
                b_cur = max(args.b_total, int(round(args.n_facts * 4 * (1.0 - prog) + args.b_total * prog) // 4) * 4)
            else:
                b_cur = args.b_total
            for ga in model.globals:
                ga.B_total = b_cur

        ids, ans_pos, tgt, hops = gen_compact_batch(args.bsz, args.n_facts, args.d_out, args.v_ent, 8, 2, device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(ids, ans_pos)
            loss = F.cross_entropy(logits.float().view(-1, vocab_size), tgt.view(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step in (500, 1000, 1500, 2000, 2500, 3000, 3500, args.steps):
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                ev_ids, ev_pos, ev_tgt, ev_hops = gen_compact_batch(256, args.n_facts, args.d_out, args.v_ent, 8, 2, device)
                ev_logits = model(ev_ids, ev_pos)
                pred = ev_logits.argmax(-1)
                k1 = ((pred == ev_tgt) & (ev_hops == 1)).float().mean().item() * 2.0
                k2 = ((pred == ev_tgt) & (ev_hops == 2)).float().mean().item() * 2.0
            print(f"[{args.name}] s={step:>4} dt={time.monotonic()-t0:>5.1f}s loss={loss.item():.3f} | EV(2048q): k1={k1:.3f} k2={k2:.3f}", flush=True)


if __name__ == "__main__":
    main()
