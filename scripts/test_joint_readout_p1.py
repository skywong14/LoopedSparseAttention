"""Controlled test of MuRA-style final-layer multi-hop readout on Neg (G=1,T=1), Pos (G=2,T=1), and LoopAttention v1.2 (G=1,T=2)."""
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

from scripts.diag_p1_2hop_emergence import MacroBlock
from src.models.loop_attention import ZeroCenteredRMSNorm


@torch.no_grad()
def gen_joint_batch(bsz: int, n_facts: int, d_out: int, v_ent: int, n_queries: int, device: torch.device):
    """Generate shuffled d_out=4 graph and isolated queries (e0, r1, r2, r3) with targets (t1, t2, t3)."""
    m_ent = n_facts // d_out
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
    s_all, r_all, o_all = torch.cat(sl, 1), torch.cat(rl, 1), torch.cat(ol, 1)
    shuf = torch.rand((bsz, n_facts), device=device).argsort(dim=-1)
    s_s, r_s, o_s = torch.gather(s_all, 1, shuf), torch.gather(r_all, 1, shuf), torch.gather(o_all, 1, shuf)

    BASE = v_ent + d_out
    sinks = torch.arange(BASE, BASE + 4, device=device).unsqueeze(0).expand(bsz, 4)
    SEP, GUARD, QSTART, RNOP, ANS = BASE + 4, BASE + 5, BASE + 6, BASE + 7, BASE + 8
    facts = torch.stack([torch.full_like(s_s, SEP), s_s, r_s, o_s], dim=-1).reshape(bsz, 4 * n_facts)
    guards = torch.full((bsz, 4), GUARD, dtype=torch.long, device=device)

    q_st = torch.randint(0, m_ent, (bsz, n_queries), device=device)
    rels = torch.randint(0, d_out, (bsz, n_queries, 3), device=device)
    ps = torch.stack(perms, dim=1)
    bi = torch.arange(bsz, device=device)[:, None].expand(bsz, n_queries)
    c1 = ps[bi, rels[:, :, 0], q_st]
    c2 = ps[bi, rels[:, :, 1], c1]
    c3 = ps[bi, rels[:, :, 2], c2]

    e0 = torch.gather(ents, 1, q_st)
    t1 = torch.gather(ents, 1, c1)
    t2 = torch.gather(ents, 1, c2)
    t3 = torch.gather(ents, 1, c3)

    qt = torch.stack([
        torch.full_like(e0, QSTART),
        e0,
        v_ent + rels[:, :, 0],
        v_ent + rels[:, :, 1],
        v_ent + rels[:, :, 2],
        torch.full_like(e0, RNOP),
        torch.full_like(e0, RNOP),
        torch.full_like(e0, ANS),
    ], dim=-1).reshape(bsz, 8 * n_queries)
    ids = torch.cat([sinks, facts, guards, qt], dim=1)
    ans_pos = (4 + 4 * n_facts + 4 + torch.arange(n_queries, device=device) * 8 + 7).unsqueeze(0).expand(bsz, n_queries)
    return ids, ans_pos, t1, t2, t3


class JointReadoutModel(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d: int,
        g: int,
        t: int,
        mode: str,
        b_total: int,
        b1: int | None,
        b2: int | None,
        n_facts: int,
        n_queries: int,
        split_bias: bool = False,
    ) -> None:
        super().__init__()
        self.n_facts = n_facts
        self.n_queries = n_queries
        self.seqlen = 4 + 4 * n_facts + 4 + 8 * n_queries
        self.embed = nn.Embedding(vocab_size, d)
        self.slot_emb = nn.Embedding(8, d)
        nn.init.normal_(self.embed.weight, 0.0, 1.0 / math.sqrt(d))
        nn.init.normal_(self.slot_emb.weight, 0.0, 0.02)

        self.blocks = nn.ModuleList([
            MacroBlock(d, 8, 2, 32, i, t, mode, b_total, b1, b2, 32, doc_keep_only=True)
            for i in range(g)
        ])
        with torch.no_grad():
            for m in self.blocks.modules():
                if hasattr(m, "q_norm"):
                    m.q_norm.weight.fill_(1.0)
                    m.k_norm.weight.fill_(1.0)
            if split_bias:
                for blk in self.blocks:
                    blk.ga.merge_bias.copy_(torch.tensor([-2.0, -2.0, 2.0, 2.0, -2.0, -2.0, 2.0, 2.0]))

        # Per-depth linear projection in d-space before tied entity embedding dot-product (MuRA Eq. 15, rank-free for arbitrary V_ent!)
        self.norm1 = ZeroCenteredRMSNorm(d)
        self.norm2 = ZeroCenteredRMSNorm(d)
        self.proj1 = nn.Linear(d, d, bias=False)
        self.proj2 = nn.Linear(d, d, bias=False)
        nn.init.eye_(self.proj1.weight)
        nn.init.normal_(self.proj2.weight, 0.0, 1.0 / math.sqrt(d))
        self.lm_head = nn.Linear(d, vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight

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
            is_ans = row == (hi - 1)
            q_iso |= is_ans & ((col < g_end) | ((col >= lo) & (col <= row)))
            q_iso |= (row >= lo) & (row < hi - 1) & (col >= lo) & (col <= row)
        self.register_buffer("attn_mask_4d", q_iso.view(1, 1, self.seqlen, self.seqlen), persistent=False)

        km = torch.zeros((1, self.seqlen), dtype=torch.bool)
        for m in range(n_queries):
            km[:, g_end + 8 * m + 7] = True
        self.register_buffer("keep_mask", km, persistent=False)

    def forward(self, ids: torch.Tensor, ans_pos: torch.Tensor, num_rounds: int | None = None):
        bsz = ids.shape[0]
        x = self.embed(ids) + self.slot_emb(self.slot_ids).unsqueeze(0)
        mask = self.attn_mask_4d.expand(bsz, 1, self.seqlen, self.seqlen)
        km = self.keep_mask.expand(bsz, self.seqlen)
        for blk in self.blocks:
            x = blk(x, self.n_facts, self.n_queries, mask, km, num_rounds=num_rounds)
        bi = torch.arange(bsz, device=x.device).unsqueeze(1)
        x_ans = x[bi, ans_pos]
        l1 = self.lm_head(self.norm1(self.proj1(x_ans)))
        l2 = self.lm_head(self.norm2(self.proj2(x_ans)))
        return l1, l2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--g", type=int, default=1)
    ap.add_argument("--t", type=int, default=1)
    ap.add_argument("--mode", type=str, default="dense")
    ap.add_argument("--split_bias", action="store_true")
    ap.add_argument("--n_facts", type=int, default=16)
    ap.add_argument("--d_out", type=int, default=2)
    ap.add_argument("--v_ent", type=int, default=64)
    ap.add_argument("--steps", type=int, default=6000)
    args = ap.parse_args()

    torch.manual_seed(42)
    dev = torch.device("cuda")
    vocab_size = args.v_ent + 16
    b1 = 4 if args.mode != "dense" else None
    b2 = 4 * args.n_facts if args.mode != "dense" else None
    bt = (4 + 4 * args.n_facts) if args.mode != "dense" else 8

    model = JointReadoutModel(
        vocab_size=vocab_size, d=128, g=args.g, t=args.t, mode=args.mode,
        b_total=bt, b1=b1, b2=b2, n_facts=args.n_facts, n_queries=8, split_bias=args.split_bias,
    ).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.01)
    t0 = time.monotonic()

    for s in range(1, args.steps + 1):
        if args.mode == "disjoint_loop_sparse":
            if s <= 4000:
                b2_c = 4 * args.n_facts
            elif s <= 5000:
                p = (s - 4000) / 1000.0
                b2_c = max(4, int(round(4 * args.n_facts * (1 - p) + 4 * p) // 4) * 4)
            else:
                b2_c = 4
            for blk in model.blocks:
                blk.ga.B_1 = 4
                blk.ga.B_2 = b2_c
                blk.ga.B_total = 4 + b2_c

        ids, pos, t1, t2, _ = gen_joint_batch(256, args.n_facts, args.d_out, args.v_ent, 8, dev)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            l1, l2 = model(ids, pos)
            loss1 = F.cross_entropy(l1.float().view(-1, vocab_size), t1.view(-1))
            loss2 = F.cross_entropy(l2.float().view(-1, vocab_size), t2.view(-1))
            loss = loss1 if s <= 500 else (loss1 + loss2)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if s % 500 == 0:
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                ei, ep, et1, et2, _ = gen_joint_batch(256, args.n_facts, args.d_out, args.v_ent, 8, dev)
                el1, el2 = model(ei, ep)
                k1 = (el1.argmax(-1) == et1).float().mean().item()
                k2 = (el2.argmax(-1) == et2).float().mean().item()
                extra = ""
                if args.t >= 2:
                    mb = model.blocks[0].ga.merge_bias.detach()
                    bqn = model.blocks[0].ga.bridge_Bq.weight.detach().norm().item()
                    extra = f" | B2={model.blocks[0].ga.B_2} bq={bqn:.2f} bias=[{mb.min().item():.2f},{mb.max().item():.2f}]"
            print(f"[{args.name}] s={s:4d} dt={time.monotonic()-t0:5.1f}s l1={loss1.item():.3f} l2={loss2.item():.3f} | k1={k1:.3f} k2={k2:.3f}{extra}", flush=True)


if __name__ == "__main__":
    main()
