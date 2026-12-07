"""GPU-vectorized high-batch P1 trainer & evaluator for controlled Wave-1 experiments."""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.p1_synth.data import (
    ANS_PROMPT_TOKEN,
    FACT_LEN,
    FACT_START,
    GUARD_END,
    GUARD_START,
    GUARD_TOKEN,
    HOP_TOKENS,
    NUM_ENTITIES,
    NUM_FACTS,
    NUM_QUERIES,
    PAD_TOKEN,
    Q_START_TOKEN,
    QUERY_LEN,
    QUERY_START,
    REL_NOP_TOKEN,
    REL_START,
    SEP_TOKEN,
    SEQ_LEN,
    SINK_TOKENS,
    P1GraphConfig,
    generate_eval_dataset,
)
from src.p1_synth.model import P1HybridTransformer, P1ModelConfig
from src.p1_synth.train import P1TrainConfig, _build_optimizer, _compute_budgets, evaluate_p1
from src.utils.repro import JsonlLogger, collect_run_metadata, save_summary_json, set_all_seeds


@torch.no_grad()
def make_gpu_p1_batch(
    bsz: int,
    active_facts: int,
    d_out: int,
    max_hops: int,
    device: torch.device,
    v_ent: int = NUM_ENTITIES,
) -> dict[str, torch.Tensor]:
    """100% GPU-vectorized leak-free P1 batch matching exact 2048-token layout."""
    d_eff = 1 if active_facts < 24 else d_out
    m_ent = max(8, active_facts // d_eff)
    ents = torch.rand((bsz, v_ent), device=device).topk(m_ent, dim=-1).indices  # [B, m_ent]

    perms = []
    s_list, r_list, o_list = [], [], []
    for r in range(d_eff):
        ord_r = torch.rand((bsz, m_ent), device=device).argsort(dim=-1)
        nxt_ord = torch.roll(ord_r, shifts=-1, dims=-1)
        perm_r = torch.empty((bsz, m_ent), dtype=torch.long, device=device)
        perm_r.scatter_(1, ord_r, nxt_ord)
        perms.append(perm_r)
        s_list.append(ents)
        r_list.append(torch.full((bsz, m_ent), REL_START + r, dtype=torch.long, device=device))
        o_list.append(torch.gather(ents, 1, perm_r))

    s_all = torch.cat(s_list, dim=1)
    r_all = torch.cat(r_list, dim=1)
    o_all = torch.cat(o_list, dim=1)
    e_avail = s_all.shape[1]
    e_keep = min(active_facts, e_avail)

    shuf = torch.rand((bsz, e_avail), device=device).argsort(dim=-1)[:, :e_keep]
    s_shuf = torch.gather(s_all, 1, shuf)
    r_shuf = torch.gather(r_all, 1, shuf)
    o_shuf = torch.gather(o_all, 1, shuf)

    ids = torch.full((bsz, SEQ_LEN), PAD_TOKEN, dtype=torch.long, device=device)
    ids[:, :4] = torch.tensor(SINK_TOKENS, device=device, dtype=torch.long)
    fact_tokens = torch.stack(
        [torch.full_like(s_shuf, SEP_TOKEN), s_shuf, r_shuf, o_shuf], dim=-1
    ).reshape(bsz, e_keep * FACT_LEN)
    ids[:, FACT_START : FACT_START + e_keep * FACT_LEN] = fact_tokens
    ids[:, GUARD_START:GUARD_END] = GUARD_TOKEN

    q_starts = torch.randint(0, m_ent, (bsz, NUM_QUERIES), device=device)
    rels = torch.randint(0, d_eff, (bsz, NUM_QUERIES, 4), device=device)
    perms_stack = torch.stack(perms, dim=1)
    b_idx = torch.arange(bsz, device=device)[:, None].expand(bsz, NUM_QUERIES)

    c1 = perms_stack[b_idx, rels[:, :, 0], q_starts]
    c2 = perms_stack[b_idx, rels[:, :, 1], c1]
    c3 = perms_stack[b_idx, rels[:, :, 2], c2]
    c4 = perms_stack[b_idx, rels[:, :, 3], c3]

    if max_hops == 1:
        hops = torch.ones((bsz, NUM_QUERIES), dtype=torch.long, device=device)
    elif max_hops == 2:
        hops = torch.tensor([1] * 8 + [2] * 8, device=device, dtype=torch.long).unsqueeze(0).expand(bsz, NUM_QUERIES)
    else:
        hops = torch.tensor([1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4], device=device, dtype=torch.long).unsqueeze(0).expand(bsz, NUM_QUERIES)

    e0_tok = torch.gather(ents, 1, q_starts)
    ek_loc = torch.where(hops == 1, c1, torch.where(hops == 2, c2, torch.where(hops == 3, c3, c4)))
    targets = torch.gather(ents, 1, ek_loc)

    hop_tok_table = torch.tensor(HOP_TOKENS, device=device, dtype=torch.long)
    q_toks = torch.stack(
        [
            torch.full((bsz, NUM_QUERIES), Q_START_TOKEN, device=device, dtype=torch.long),
            e0_tok,
            REL_START + rels[:, :, 0],
            torch.where(hops >= 2, REL_START + rels[:, :, 1], torch.full_like(hops, REL_NOP_TOKEN)),
            torch.where(hops >= 3, REL_START + rels[:, :, 2], torch.full_like(hops, REL_NOP_TOKEN)),
            torch.where(hops >= 4, REL_START + rels[:, :, 3], torch.full_like(hops, REL_NOP_TOKEN)),
            hop_tok_table[hops - 1],
            torch.full((bsz, NUM_QUERIES), ANS_PROMPT_TOKEN, device=device, dtype=torch.long),
        ],
        dim=-1,
    )
    ids[:, QUERY_START : QUERY_START + NUM_QUERIES * QUERY_LEN] = q_toks.reshape(bsz, NUM_QUERIES * QUERY_LEN)
    ans_pos = (QUERY_START + torch.arange(NUM_QUERIES, device=device) * QUERY_LEN + 7).unsqueeze(0).expand(bsz, NUM_QUERIES)
    return {"input_ids": ids, "ans_positions": ans_pos, "targets": targets, "hops": hops, "e_keep": e_keep}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--g", type=int, default=1)
    ap.add_argument("--bsz", type=int, default=256)
    ap.add_argument("--warmup_steps", type=int, default=5000)
    ap.add_argument("--anneal_steps", type=int, default=0)
    ap.add_argument("--sparse_steps", type=int, default=0)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--b_total_tokens", type=int, default=16)
    ap.add_argument("--r_bridge", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_all_seeds(args.seed)
    device = torch.device("cuda")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = JsonlLogger(out_dir / "metrics.jsonl")

    mcfg = P1ModelConfig(
        variant=args.variant,
        num_macro_blocks=args.g,
        r_bridge=args.r_bridge,
        b_total_tokens=args.b_total_tokens,
        r_block=4,
    )
    model = P1HybridTransformer(mcfg).to(device)
    tcfg = P1TrainConfig(variant=args.variant, num_macro_blocks=args.g, lr=args.lr)
    opt = _build_optimizer(model, tcfg)

    mid_ev = generate_eval_dataset(P1GraphConfig(d_out=4, order="shuffled"), eval_seed=777777, num_seqs=48)
    fin_ev = generate_eval_dataset(P1GraphConfig(d_out=4, order="shuffled"), eval_seed=888888, num_seqs=200)

    total_steps = args.warmup_steps + args.anneal_steps + args.sparse_steps
    t0 = time.monotonic()

    for step in range(1, total_steps + 1):
        if step <= args.warmup_steps:
            phase = "warmup"
            if step <= 600:
                af, mk = 32, 1
            elif step <= 2600:
                af, mk = 32, 2
            elif step <= 3600:
                af, mk = 128, 2
            else:
                af, mk = 448, 4
            lr_cur = args.lr * min(1.0, step / 200.0)
            part_dense = step > 600
            k1_b, k2_b, d_ovr = _compute_budgets(mcfg, "warmup", step - 1, args.warmup_steps, partitioned_dense_warmup=part_dense)
        elif step <= args.warmup_steps + args.anneal_steps:
            phase = "anneal"
            af, mk = 448, 4
            lr_cur = args.lr
            s_in = step - args.warmup_steps - 1
            k1_b, k2_b, d_ovr = _compute_budgets(mcfg, "anneal", s_in, args.anneal_steps)
        else:
            phase = "sparse"
            af, mk = 448, 4
            s_in = step - args.warmup_steps - args.anneal_steps - 1
            cos_p = float(s_in + 1) / float(max(1, args.sparse_steps))
            lr_cur = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * cos_p)))
            k1_b, k2_b, d_ovr = _compute_budgets(mcfg, "sparse", s_in, args.sparse_steps)

        for pg in opt.param_groups:
            pg["lr"] = lr_cur

        b = make_gpu_p1_batch(args.bsz, af, 4, mk, device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(
                b["input_ids"],
                ans_positions=b["ans_positions"],
                k_round1_blocks=k1_b,
                k_round2_blocks=k2_b,
                dense_override=d_ovr,
                active_facts=int(b["e_keep"]) if af < NUM_FACTS else None,
            )
            loss = F.cross_entropy(logits.float().view(-1, logits.shape[-1]), b["targets"].view(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 500 == 0 or step == total_steps:
            pred = logits.argmax(-1)
            hops = b["hops"]
            tgt = b["targets"]
            tk1 = ((pred == tgt) & (hops == 1)).float().sum().item() / max(1, int((hops == 1).sum().item()))
            tk2 = ((pred == tgt) & (hops == 2)).float().sum().item() / max(1, int((hops == 2).sum().item()))
            evm = evaluate_p1(model, mid_ev, 48, device, True, k_round1_blocks=k1_b, k_round2_blocks=k2_b, dense_override=d_ovr)
            rec = {
                "step": step,
                "phase": phase,
                "af": af,
                "k1_blocks": k1_b,
                "k2_blocks": k2_b,
                "dense": d_ovr,
                "tr_loss": round(loss.item(), 4),
                "tr_k1": round(tk1, 4),
                "tr_k2": round(tk2, 4),
                "ev_loss": round(evm["loss"], 4),
                "ev_k1": round(evm["acc_k1"], 4),
                "ev_k2": round(evm["acc_k2"], 4),
                "ev_k3": round(evm["acc_k3"], 4),
                "ev_k4": round(evm["acc_k4"], 4),
            }
            logger.log(rec)
            print(
                f"[{args.name}] s={step:>5} ({phase:<6} af={af:>3} k={k1_b}+{k2_b}) dt={time.monotonic()-t0:>5.1f}s "
                f"tr_loss={loss.item():.3f} tr_k1={tk1:.3f} tr_k2={tk2:.3f} | "
                f"EV448: k1={evm['acc_k1']:.3f} k2={evm['acc_k2']:.3f} k3={evm['acc_k3']:.3f} k4={evm['acc_k4']:.3f}",
                flush=True,
            )

    k1_fin, k2_fin, d_fin = _compute_budgets(mcfg, "sparse", 0, 1, partitioned_dense_warmup=True)
    fin_metrics = evaluate_p1(model, fin_ev, 50, device, True, k_round1_blocks=k1_fin, k_round2_blocks=k2_fin, dense_override=d_fin)
    extrap = {}
    if args.variant in ("M4_ours_v12", "dense_loop", "M3_parallel2g", "M5_headonly"):
        iso_pr, iso_tot = {}, {}
        b_rnd = max(1, mcfg.b_total_blocks // 2)
        for t_ev in (1, 2, 3, 4):
            is_dl = args.variant == "dense_loop" and t_ev >= 2
            iso_pr[f"T{t_ev}"] = evaluate_p1(
                model, fin_ev, 50, device, True, k_round1_blocks=b_rnd, k_round2_blocks=(mcfg.num_blocks if is_dl else b_rnd), dense_override=(args.variant == "dense_loop" and not is_dl), eval_num_rounds=t_ev
            )
            k_e = max(1, mcfg.b_total_blocks // t_ev)
            k_f = max(1, mcfg.b_total_blocks - (t_ev - 1) * k_e)
            iso_tot[f"T{t_ev}"] = evaluate_p1(
                model, fin_ev, 50, device, True, k_round1_blocks=k_f, k_round2_blocks=(mcfg.num_blocks if is_dl else k_e), dense_override=(args.variant == "dense_loop" and not is_dl), eval_num_rounds=t_ev
            )
        extrap = {"iso_per_round": iso_pr, "iso_total": iso_tot}

    summary = collect_run_metadata(seed=args.seed, config=vars(args))
    summary["wall_time_sec"] = round(time.monotonic() - t0, 3)
    summary["total_params"] = sum(p.numel() for p in model.parameters())
    summary["metrics"] = fin_metrics
    summary["extrapolation"] = extrap
    save_summary_json(out_dir, summary)
    print(f"[DONE {args.name}] metrics={fin_metrics}", flush=True)


if __name__ == "__main__":
    main()
