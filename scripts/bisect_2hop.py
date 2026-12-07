"""Fast 30-second exact bisection from Two-Hop Mech (arXiv:2502.13913) to LoopAttention v1.2 & multi-relation P1."""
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


def gen_2hop_4tok(bsz: int, n_chains: int, d_out: int, v_ent: int, hop_mode: str, device: torch.device):
    """Generate 4-token facts [SEP, s, r, o] and 8-token query [Q, e0, r1, r2, NOP, NOP, Hk, ANS]."""
    if d_out == 1:
        ents = torch.rand((bsz, v_ent), device=device).topk(3 * n_chains, dim=-1).indices.view(bsz, n_chains, 3)
        s1, b1, e1 = ents[:, :, 0], ents[:, :, 1], ents[:, :, 2]
        s_all = torch.cat([s1, b1], dim=1)
        o_all = torch.cat([b1, e1], dim=1)
        r_all = torch.full_like(s_all, v_ent)
        n_facts = 2 * n_chains
        perm = torch.rand((bsz, n_facts), device=device).argsort(dim=-1)
        s_s, r_s, o_s = torch.gather(s_all, 1, perm), torch.gather(r_all, 1, perm), torch.gather(o_all, 1, perm)
        qi = torch.randint(0, n_chains, (bsz, 4), device=device)
        bi = torch.arange(bsz, device=device)[:, None].expand(bsz, 4)
        e0 = ents[bi, qi, 0]
        t1 = ents[bi, qi, 1]
        t2 = ents[bi, qi, 2]
        r1 = torch.full_like(e0, v_ent)
        r2 = torch.full_like(e0, v_ent)
    else:
        m_ent = 4 * n_chains // d_out
        ents = torch.rand((bsz, v_ent), device=device).topk(m_ent, dim=-1).indices
        perms, sl, rl, ol = [], [], [], []
        for r in range(d_out):
            ord_r = torch.rand((bsz, m_ent), device=device).argsort(dim=-1)
            nxt = torch.roll(ord_r, -1, dims=-1)
            p = torch.empty((bsz, m_ent), dtype=torch.long, device=device)
            p.scatter_(1, ord_r, nxt)
            perms.append(p)
            sl.append(ents)
            rl.append(torch.full((bsz, m_ent), v_ent + r, dtype=torch.long, device=device))
            ol.append(torch.gather(ents, 1, p))
        n_facts = m_ent * d_out
        s_all, r_all, o_all = torch.cat(sl, 1), torch.cat(rl, 1), torch.cat(ol, 1)
        perm = torch.rand((bsz, n_facts), device=device).argsort(dim=-1)
        s_s, r_s, o_s = torch.gather(s_all, 1, perm), torch.gather(r_all, 1, perm), torch.gather(o_all, 1, perm)
        ps = torch.stack(perms, dim=1)
        q_st = torch.randint(0, m_ent, (bsz, 4), device=device)
        rels = torch.randint(0, d_out, (bsz, 4, 2), device=device)
        bi = torch.arange(bsz, device=device)[:, None].expand(bsz, 4)
        c1 = ps[bi, rels[:, :, 0], q_st]
        c2 = ps[bi, rels[:, :, 1], c1]
        e0 = torch.gather(ents, 1, q_st)
        t1 = torch.gather(ents, 1, c1)
        t2 = torch.gather(ents, 1, c2)
        r1 = v_ent + rels[:, :, 0]
        r2 = v_ent + rels[:, :, 1]

    SEP = v_ent + 4
    GUARD, QSTART, RNOP, H1, H2, ANS = SEP + 1, SEP + 2, SEP + 3, SEP + 4, SEP + 5, SEP + 6
    sinks = torch.arange(v_ent + 4, v_ent + 8, device=device).unsqueeze(0).expand(bsz, 4)
    # Wait: keep distinct sink ids above special tokens
    BASE = v_ent + 4
    sinks = torch.arange(BASE, BASE + 4, device=device).unsqueeze(0).expand(bsz, 4)
    SEP, GUARD, QSTART, RNOP, H1, H2, ANS = BASE + 4, BASE + 5, BASE + 6, BASE + 7, BASE + 8, BASE + 9, BASE + 10

    facts = torch.stack([torch.full_like(s_s, SEP), s_s, r_s, o_s], dim=-1).reshape(bsz, 4 * n_facts)
    guards = torch.full((bsz, 4), GUARD, dtype=torch.long, device=device)
    if hop_mode == "pure2":
        hops = torch.full((bsz, 4), 2, dtype=torch.long, device=device)
    else:
        hops = torch.tensor([1, 1, 2, 2], device=device).unsqueeze(0).expand(bsz, 4)
    tgt = torch.where(hops == 1, t1, t2)
    htok = torch.where(hops == 1, torch.full_like(hops, H1), torch.full_like(hops, H2))
    r2_tok = torch.where(hops == 2, r2, torch.full_like(hops, RNOP))
    qt = torch.stack([
        torch.full_like(e0, QSTART), e0, r1, r2_tok,
        torch.full_like(e0, RNOP), torch.full_like(e0, RNOP), htok, torch.full_like(e0, ANS),
    ], dim=-1).reshape(bsz, 32)
    ids = torch.cat([sinks, facts, guards, qt], dim=1)
    ans_pos = (4 + 4 * n_facts + 4 + torch.arange(4, device=device) * 8 + 7).unsqueeze(0).expand(bsz, 4)
    return ids, ans_pos, tgt, hops, n_facts


class StdAttnBlock(nn.Module):
    def __init__(self, d: int, h: int) -> None:
        super().__init__()
        self.h = h
        self.dh = d // h
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        b, n, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(b, n, 3, self.h, self.dh).unbind(2)
        ao = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
            attn_mask=mask, is_causal=(mask is None),
        ).transpose(1, 2).reshape(b, n, d)
        x = x + self.o(ao)
        return x + self.mlp(self.ln2(x))


class BisectModel(nn.Module):
    def __init__(self, arch: str, vocab_size: int, n_facts: int, d: int = 128) -> None:
        super().__init__()
        self.arch = arch
        self.n_facts = n_facts
        self.seqlen = 4 + 4 * n_facts + 4 + 32
        self.emb = nn.Embedding(vocab_size, d)
        self.slot = nn.Embedding(8, d)
        slots = torch.zeros(self.seqlen, dtype=torch.long)
        slots[:4] = torch.arange(4)
        for f in range(n_facts):
            slots[4 + 4 * f : 8 + 4 * f] = torch.arange(4)
        g_end = 4 + 4 * n_facts + 4
        for m in range(4):
            slots[g_end + 8 * m : g_end + 8 * (m + 1)] = torch.arange(8)
        self.register_buffer("slot_ids", slots, persistent=False)

        idx = torch.arange(self.seqlen)
        row, col = idx.unsqueeze(1), idx.unsqueeze(0)
        loc = (row < 4) & (col <= row)
        for f in range(n_facts):
            lo, hi = 4 + 4 * f, 8 + 4 * f
            loc |= (row >= lo) & (row < hi) & (col >= lo) & (col <= row)
        loc |= (row >= g_end - 4) & (row < g_end) & (col >= g_end - 4) & (col <= row)
        glob = (row < g_end) & (col <= row)
        for m in range(4):
            lo, hi = g_end + 8 * m, g_end + 8 * (m + 1)
            loc |= (row >= lo) & (row < hi) & (col >= lo) & (col <= row)
            glob |= (row >= lo) & (row < hi) & ((col < g_end) | ((col >= lo) & (col <= row)))
        self.register_buffer("loc_mask", loc.view(1, 1, self.seqlen, self.seqlen), persistent=False)
        self.register_buffer("glob_mask", glob.view(1, 1, self.seqlen, self.seqlen), persistent=False)
        km = torch.zeros((1, self.seqlen), dtype=torch.bool)
        km[:, g_end:] = True
        self.register_buffer("keep_mask", km, persistent=False)

        self.loc1 = StdAttnBlock(d, 4)
        if arch == "neg_G1T1":
            self.g1 = StdAttnBlock(d, 4)
        elif arch == "pos_G2T1":
            self.g1 = StdAttnBlock(d, 4)
            self.g2 = StdAttnBlock(d, 4)
        elif arch in ("loop_dense_T2", "loop_sparse_T2"):
            mode = "dense" if arch == "loop_dense_T2" else "disjoint_loop_sparse"
            self.gn = ZeroCenteredRMSNorm(d)
            self.ga = LoopAttention(LoopAttentionConfig(
                hidden_size=d, num_attention_heads=8, num_key_value_heads=2, head_dim=32,
                mode=mode, num_rounds=2, r_block=4, n_sink=4, w_local=8, B_total=8, B_1=4, B_2=4,
                bridge_rank=32, router_type="exact_qk", exact_qk_agg="max",
            ))
            with torch.no_grad():
                self.ga.q_norm.weight.fill_(1.0)
                self.ga.k_norm.weight.fill_(1.0)
            self.mn = nn.LayerNorm(d)
            self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab_size, bias=False)
        self.head.weight = self.emb.weight

    def forward(self, ids: torch.Tensor, ans_pos: torch.Tensor) -> torch.Tensor:
        b = ids.shape[0]
        x = self.emb(ids) + self.slot(self.slot_ids).unsqueeze(0)
        x = self.loc1(x, self.loc_mask)
        if self.arch == "neg_G1T1":
            x = self.g1(x, self.glob_mask)
        elif self.arch == "pos_G2T1":
            x = self.g1(x, self.glob_mask)
            x = self.g2(x, self.glob_mask)
        else:
            ao, _ = self.ga(self.gn(x), attention_mask=self.glob_mask.expand(b, -1, -1, -1), keep_mask=self.keep_mask.expand(b, -1))
            x = x + ao
            x = x + self.mlp(self.mn(x))
        x = self.ln_f(x)
        bi = torch.arange(b, device=x.device).unsqueeze(1)
        return self.head(x[bi, ans_pos])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--arch", required=True)
    ap.add_argument("--d_out", type=int, default=1)
    ap.add_argument("--hop_mode", type=str, default="pure2")
    ap.add_argument("--steps", type=int, default=6000)
    args = ap.parse_args()

    torch.manual_seed(42)
    dev = torch.device("cuda")
    v_ent = 64
    n_chains = 8
    n_facts = 2 * n_chains if args.d_out == 1 else 4 * n_chains
    vocab_size = v_ent + 20
    model = BisectModel(args.arch, vocab_size, n_facts, d=128).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    t0 = time.monotonic()

    for s in range(1, args.steps + 1):
        if args.arch == "loop_sparse_T2":
            if s <= 2500:
                model.ga.B_total, model.ga.B_1, model.ga.B_2 = 4 * n_facts, 4, 4 * n_facts - 4
            elif s <= 4000:
                p = (s - 2500) / 1500.0
                b2 = max(4, int(round((4 * n_facts - 4) * (1 - p) + 4 * p) // 4) * 4)
                model.ga.B_total, model.ga.B_1, model.ga.B_2 = 4 + b2, 4, b2
            else:
                model.ga.B_total, model.ga.B_1, model.ga.B_2 = 8, 4, 4

        ids, pos, tgt, hops, _ = gen_2hop_4tok(512, n_chains, args.d_out, v_ent, args.hop_mode, dev)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(ids, pos)
            loss = F.cross_entropy(logits.float().view(-1, vocab_size), tgt.view(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if s % 500 == 0:
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                ei, ep, et, eh, _ = gen_2hop_4tok(512, n_chains, args.d_out, v_ent, args.hop_mode, dev)
                pr = model(ei, ep).argmax(-1)
                k1 = (pr[eh == 1] == et[eh == 1]).float().mean().item() if (eh == 1).any() else -1.0
                k2 = (pr[eh == 2] == et[eh == 2]).float().mean().item()
            print(f"[{args.name}] s={s:4d} dt={time.monotonic()-t0:5.1f}s loss={loss.item():.3f} k1={k1:.3f} k2={k2:.3f}", flush=True)


if __name__ == "__main__":
    main()
