"""Production P1 Synthetic Multi-Hop Experiment Runner with Full Reproducibility & SE Statistics."""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.p1_synth.fast_p1 import FastP1Model, OrderType, VariantName, gen_p1_gpu_batch
from src.utils.repro import JsonlLogger, collect_run_metadata, save_summary_json, set_all_seeds


def _binom_se(correct: int, total: int) -> float:
    if total <= 0:
        return 0.0
    p = correct / total
    return math.sqrt(max(0.0, p * (1.0 - p)) / total)


@torch.no_grad()
def evaluate_full(
    model: FastP1Model,
    n_facts: int,
    d_out: int,
    v_ent: int,
    n_queries: int,
    order: OrderType,
    b1_tokens: int,
    b2_tokens: int,
    dense_override: bool,
    eval_seed: int,
    eval_seqs: int,
    batch_size: int,
    device: torch.device,
    num_rounds_override: int | None = None,
) -> dict[str, Any]:
    """Deterministic evaluation over `eval_seqs * n_queries` queries per hop (default 128*16 = 2048/hop)."""
    was_train = model.training
    model.eval()
    gen = torch.Generator(device=device)
    gen.manual_seed(eval_seed)

    vocab_size = model.vocab_size
    corr = [0, 0, 0, 0]
    tot = [0, 0, 0, 0]
    loss_sum = [0.0, 0.0, 0.0, 0.0]

    rem = eval_seqs
    while rem > 0:
        cur_b = min(batch_size, rem)
        rem -= cur_b
        b = gen_p1_gpu_batch(cur_b, n_facts, d_out, v_ent, n_queries, order, device, generator=gen)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if model.single_shared_readout:
                r_eval = num_rounds_override if num_rounds_override is not None else 2
                logits = model(
                    b["ids"],
                    b["ans_pos"],
                    n_facts,
                    n_queries,
                    b1_tokens=b1_tokens,
                    b2_tokens=b2_tokens,
                    dense_override=dense_override,
                    num_rounds_override=r_eval,
                )
                assert isinstance(logits, torch.Tensor)
                k_idx = min(3, max(0, r_eval - 1))
                tgt = b["targets"][k_idx]
                ls = F.cross_entropy(logits.float().view(-1, vocab_size), tgt.view(-1), reduction="sum")
                loss_sum[k_idx] += float(ls.item())
                corr[k_idx] += int((logits.argmax(-1) == tgt).sum().item())
                tot[k_idx] += int(tgt.numel())
            else:
                outs = model(
                    b["ids"],
                    b["ans_pos"],
                    n_facts,
                    n_queries,
                    b1_tokens=b1_tokens,
                    b2_tokens=b2_tokens,
                    dense_override=dense_override,
                    num_rounds_override=num_rounds_override,
                )
                assert isinstance(outs, list)
                for k_i in range(4):
                    tgt = b["targets"][k_i]
                    ls = F.cross_entropy(outs[k_i].float().view(-1, vocab_size), tgt.view(-1), reduction="sum")
                    loss_sum[k_i] += float(ls.item())
                    corr[k_i] += int((outs[k_i].argmax(-1) == tgt).sum().item())
                    tot[k_i] += int(tgt.numel())

    if was_train:
        model.train()

    res: dict[str, Any] = {}
    for k_i in range(4):
        k = k_i + 1
        if tot[k_i] > 0:
            acc = corr[k_i] / tot[k_i]
            se = _binom_se(corr[k_i], tot[k_i])
            res[f"acc_k{k}"] = round(acc, 6)
            res[f"se_k{k}"] = round(se, 6)
            res[f"correct_k{k}"] = corr[k_i]
            res[f"total_k{k}"] = tot[k_i]
            res[f"loss_k{k}"] = round(loss_sum[k_i] / tot[k_i], 5)
    return res


def _schedule_budgets(
    variant: VariantName,
    phase: str,
    n_facts: int,
    b_total: int,
    b1_target: int,
    b2_target: int,
    prog_anneal: float = 0.0,
) -> tuple[int, int, bool]:
    """Return `(b1_tokens, b2_tokens, dense_override)` symmetrically across variants."""
    if variant in ("dense_1r", "dense_loop"):
        return b1_target, b2_target, True

    full_toks = 4 * n_facts
    if phase == "boot_k1":
        return b1_target, b2_target, True

    if phase == "warmup":
        if variant in ("M3_parallel2g", "M4_ours_v12", "M5_headonly", "M5_pure_a1"):
            # Partitioned exact warmup: Round 1 selects b1_target, Round 2 sees all remaining blocks
            return b1_target, max(b2_target, full_toks - b1_target), False
        return b1_target, b2_target, True

    if phase == "anneal":
        if variant in ("M1_oneshot", "M2_locked"):
            bt = max(b_total, int(round(full_toks + prog_anneal * (b_total - full_toks)) // 4) * 4)
            return bt // 2, bt - (bt // 2), False
        if variant in ("M3_parallel2g", "M4_ours_v12", "M5_headonly", "M5_pure_a1"):
            rem_start = max(b2_target, full_toks - b1_target)
            b2 = max(b2_target, int(round(rem_start + prog_anneal * (b2_target - rem_start)) // 4) * 4)
            return b1_target, b2, False
        # mura / plus1_sparse: anneal both halves smoothly
        h_start = max(b1_target, full_toks // 2)
        b1 = max(b1_target, int(round(h_start + prog_anneal * (b1_target - h_start)) // 4) * 4)
        b2 = max(b2_target, int(round(h_start + prog_anneal * (b2_target - h_start)) // 4) * 4)
        return b1, b2, False

    # phase == "sparse"
    return b1_target, b2_target, False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--g", type=int, default=1)
    ap.add_argument("--d_out", type=int, default=4)
    ap.add_argument("--order", type=str, default="shuffled")
    ap.add_argument("--b_total", type=int, default=16)
    ap.add_argument("--b1", type=int, default=None)
    ap.add_argument("--b2", type=int, default=None)
    ap.add_argument("--bridge_rank", type=int, default=32)
    ap.add_argument("--n_facts", type=int, default=448)
    ap.add_argument("--v_ent", type=int, default=2048)
    ap.add_argument("--bsz", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval_seed", type=int, default=999999)
    ap.add_argument("--eval_seqs", type=int, default=128)
    ap.add_argument("--s_boot", type=int, default=600)
    ap.add_argument("--s_w32", type=int, default=1400)
    ap.add_argument("--s_w128", type=int, default=1000)
    ap.add_argument("--s_wfull", type=int, default=1000)
    ap.add_argument("--s_anneal", type=int, default=1000)
    ap.add_argument("--s_sparse", type=int, default=1200)
    ap.add_argument("--shared_readout_d1", action="store_true")
    ap.add_argument("--progressive_lse", action="store_true")
    ap.add_argument("--log_every", type=int, default=500)
    args = ap.parse_args()

    t_start = time.monotonic()
    set_all_seeds(args.seed)
    device = torch.device("cuda")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = JsonlLogger(out_dir / "metrics.jsonl")

    b1_tgt = args.b1 if args.b1 is not None else (args.b_total // 2)
    b2_tgt = args.b2 if args.b2 is not None else (args.b_total - b1_tgt)
    vocab_size = args.v_ent + 20

    variant: VariantName = args.variant  # type: ignore[assignment]
    order: OrderType = args.order  # type: ignore[assignment]

    model = FastP1Model(
        vocab_size=vocab_size,
        d=128,
        n_heads=8,
        n_kv=2,
        d_h=32,
        num_macro_blocks=args.g,
        variant=variant,
        bridge_rank=args.bridge_rank,
        max_hops=4,
        single_shared_readout=args.shared_readout_d1,
        progressive_lse=args.progressive_lse,
    ).to(device)
    if args.shared_readout_d1:
        # Positive recency bias initialization so latest round overwrites earlier round cleanly in shared-readout T-extrapolation
        with torch.no_grad():
            for blk in model.blocks:
                if hasattr(blk.ga, "merge_bias"):
                    blk.ga.merge_bias.fill_(5.0 if args.progressive_lse else 3.0)
    elif variant in ("dense_loop", "M2_locked", "M3_parallel2g", "M4_ours_v12", "M5_headonly", "M5_pure_a1", "mura"):
        # Symmetric head-role symmetry breaking across each 4-head GQA group (2 Hop-1 heads + 2 Hop-2 heads)
        # Applied identically across all 2-round models (M2, M3, M4, M5, mura, dense_loop) to avoid D_out=1 head-lock saddle
        with torch.no_grad():
            split_vec = torch.tensor([-2.0, -2.0, 2.0, 2.0, -2.0, -2.0, 2.0, 2.0], device=device)
            for blk in model.blocks:
                if hasattr(blk.ga, "merge_bias"):
                    blk.ga.merge_bias.copy_(split_vec)

    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    c1 = args.s_boot
    c2 = c1 + args.s_w32
    c3 = c2 + args.s_w128
    c4 = c3 + args.s_wfull
    c5 = c4 + args.s_anneal
    total_steps = c5 + args.s_sparse

    n_q_train = 16
    boot_extra_steps = 0
    step = 0
    while step < total_steps + boot_extra_steps:
        step += 1
        c1_eff = c1 + boot_extra_steps
        c2_eff = c2 + boot_extra_steps
        c3_eff = c3 + boot_extra_steps
        c4_eff = c4 + boot_extra_steps
        c5_eff = c5 + boot_extra_steps
        tot_eff = total_steps + boot_extra_steps

        if step <= c1_eff:
            phase = "boot_k1"
            cur_facts = min(args.n_facts, max(32, 8 * args.d_out))
            lr_cur = args.lr * min(1.0, step / 150.0)
            b1_c, b2_c, d_ovr = _schedule_budgets(variant, phase, cur_facts, args.b_total, b1_tgt, b2_tgt)
        elif step <= c2_eff:
            phase = "warmup"
            cur_facts = min(args.n_facts, max(32, 8 * args.d_out))
            lr_cur = args.lr
            b1_c, b2_c, d_ovr = _schedule_budgets(variant, phase, cur_facts, args.b_total, b1_tgt, b2_tgt)
        elif step <= c3_eff:
            phase = "warmup"
            cur_facts = min(args.n_facts, max(128, 32 * args.d_out))
            lr_cur = args.lr
            b1_c, b2_c, d_ovr = _schedule_budgets(variant, phase, cur_facts, args.b_total, b1_tgt, b2_tgt)
        elif step <= c4_eff:
            phase = "warmup"
            cur_facts = args.n_facts
            lr_cur = args.lr
            b1_c, b2_c, d_ovr = _schedule_budgets(variant, phase, cur_facts, args.b_total, b1_tgt, b2_tgt)
        elif step <= c5_eff:
            phase = "anneal"
            cur_facts = args.n_facts
            lr_cur = args.lr
            prog = float(step - c4_eff) / float(max(1, args.s_anneal))
            b1_c, b2_c, d_ovr = _schedule_budgets(variant, phase, cur_facts, args.b_total, b1_tgt, b2_tgt, prog_anneal=prog)
        else:
            phase = "sparse"
            cur_facts = args.n_facts
            cos_p = float(step - c5_eff) / float(max(1, args.s_sparse))
            lr_cur = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * cos_p)))
            b1_c, b2_c, d_ovr = _schedule_budgets(variant, phase, cur_facts, args.b_total, b1_tgt, b2_tgt)

        for pg in opt.param_groups:
            pg["lr"] = lr_cur

        # For d_out=1 with cur_facts < 80, clamp n_q so 5*n_q <= m_ent for collision-free chain ordering
        cur_nq = min(n_q_train, (cur_facts // args.d_out) // 5) if args.d_out == 1 else min(n_q_train, cur_facts // args.d_out)
        cur_nq = max(4, cur_nq)

        batch = gen_p1_gpu_batch(args.bsz, cur_facts, args.d_out, args.v_ent, cur_nq, order, device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if phase == "boot_k1" and (args.g >= 2 or variant == "plus1_sparse"):
                # Parallel symmetric 1-hop induction warmup across all global blocks simultaneously (zero multi-hop labels!)
                loss = torch.tensor(0.0, device=device)
                for b_i in range(args.g):
                    b_out = model(
                        batch["ids"], batch["ans_pos"], cur_facts, cur_nq, b1_c, b2_c, True,
                        num_rounds_override=1, single_active_block=b_i,
                    )
                    l_k1 = b_out if isinstance(b_out, torch.Tensor) else b_out[0]
                    loss = loss + F.cross_entropy(l_k1.float().view(-1, vocab_size), batch["targets"][0].view(-1))
                if variant == "plus1_sparse":
                    ex_out = model(
                        batch["ids"], batch["ans_pos"], cur_facts, cur_nq, b1_c, b2_c, True,
                        num_rounds_override=1, extra_only_boot=True,
                    )
                    l_ex = ex_out if isinstance(ex_out, torch.Tensor) else ex_out[0]
                    loss = loss + F.cross_entropy(l_ex.float().view(-1, vocab_size), batch["targets"][0].view(-1))
            elif args.shared_readout_d1:
                l_r1 = model(
                    batch["ids"], batch["ans_pos"], cur_facts, cur_nq, b1_c, b2_c, d_ovr,
                    num_rounds_override=1,
                )
                assert isinstance(l_r1, torch.Tensor)
                loss1 = F.cross_entropy(l_r1.float().view(-1, vocab_size), batch["targets"][0].view(-1))
                if phase == "boot_k1" or variant in ("dense_1r", "M1_oneshot", "plus1_sparse"):
                    if phase != "boot_k1" and variant == "plus1_sparse":
                        l_b0 = model(
                            batch["ids"], batch["ans_pos"], cur_facts, cur_nq, b1_c, b2_c, d_ovr,
                            num_rounds_override=1, single_active_block=0,
                        )
                        assert isinstance(l_b0, torch.Tensor)
                        loss_b0 = F.cross_entropy(l_b0.float().view(-1, vocab_size), batch["targets"][0].view(-1))
                        loss_full = F.cross_entropy(l_r1.float().view(-1, vocab_size), batch["targets"][1].view(-1))
                        loss = loss_b0 + loss_full
                    else:
                        loss = loss1
                else:
                    l_r2 = model(batch["ids"], batch["ans_pos"], cur_facts, cur_nq, b1_c, b2_c, d_ovr, num_rounds_override=2)
                    assert isinstance(l_r2, torch.Tensor)
                    loss2 = F.cross_entropy(l_r2.float().view(-1, vocab_size), batch["targets"][1].view(-1))
                    loss = loss1 + loss2
            else:
                outs = model(
                    batch["ids"], batch["ans_pos"], cur_facts, cur_nq, b1_c, b2_c, d_ovr,
                    num_rounds_override=(1 if phase == "boot_k1" else None),
                )
                assert isinstance(outs, list)
                if phase == "boot_k1":
                    loss = F.cross_entropy(outs[0].float().view(-1, vocab_size), batch["targets"][0].view(-1))
                else:
                    loss = sum(
                        F.cross_entropy(outs[k_i].float().view(-1, vocab_size), batch["targets"][k_i].view(-1))
                        for k_i in range(4)
                    )

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        # Pre-registered R10 accuracy gate on boot_k1: ensure k=1 >= 95% before entering multi-hop warmup
        if step == c1 + boot_extra_steps and boot_extra_steps < 1600:
            chk_m = evaluate_full(
                model, cur_facts, args.d_out, args.v_ent, cur_nq, order, b1_c, b2_c, True,
                args.eval_seed, 16, 16, device, num_rounds_override=1,
            )
            if chk_m.get("acc_k1", 0.0) < 0.95:
                boot_extra_steps += 400
                tot_eff = total_steps + boot_extra_steps
                print(
                    f"[{args.name}] R10 boot_k1 gate: k1={chk_m.get('acc_k1', 0.0):.3f} < 0.95 at s={step}, "
                    f"extending boot_k1 by +400 (extra={boot_extra_steps})",
                    flush=True,
                )

        if step % args.log_every == 0 or step == tot_eff:
            # Quick 32-seq mid-eval on full n_facts=448
            if args.shared_readout_d1:
                m1 = evaluate_full(model, args.n_facts, args.d_out, args.v_ent, 16, order, b1_tgt, b2_tgt, (variant in ("dense_1r", "dense_loop")), args.eval_seed, 32, 64, device, num_rounds_override=1)
                m2 = evaluate_full(model, args.n_facts, args.d_out, args.v_ent, 16, order, b1_tgt, b2_tgt, (variant in ("dense_1r", "dense_loop")), args.eval_seed, 32, 64, device, num_rounds_override=2)
                m3 = evaluate_full(model, args.n_facts, args.d_out, args.v_ent, 16, order, b1_tgt, b2_tgt, (variant in ("dense_1r", "dense_loop")), args.eval_seed, 32, 64, device, num_rounds_override=3)
                m4 = evaluate_full(model, args.n_facts, args.d_out, args.v_ent, 16, order, b1_tgt, b2_tgt, (variant in ("dense_1r", "dense_loop")), args.eval_seed, 32, 64, device, num_rounds_override=4)
                ev_log = {
                    "acc_k1": m1.get("acc_k1", 0.0),
                    "acc_k2": m2.get("acc_k2", 0.0),
                    "acc_k3": m3.get("acc_k3", 0.0),
                    "acc_k4": m4.get("acc_k4", 0.0),
                }
            else:
                ev_b1 = b1_c if phase != "sparse" else b1_tgt
                ev_b2 = b2_c if phase != "sparse" else b2_tgt
                ev_d = d_ovr if phase != "sparse" else (variant in ("dense_1r", "dense_loop"))
                ev_m = evaluate_full(
                    model, args.n_facts, args.d_out, args.v_ent, 16, order, ev_b1, ev_b2, ev_d,
                    args.eval_seed, 32, 64, device,
                    num_rounds_override=(1 if phase == "boot_k1" else None),
                )
                ev_log = {f"acc_k{k}": ev_m[f"acc_k{k}"] for k in (1, 2, 3, 4)}

            rec = {
                "step": step,
                "phase": phase,
                "cur_facts": cur_facts,
                "b1": b1_c,
                "b2": b2_c,
                "dense": d_ovr,
                "train_loss": round(float(loss.item()), 5),
                **ev_log,
            }
            logger.log(rec)
            print(
                f"[{args.name}] s={step:4d}/{tot_eff} ({phase:7s} E={cur_facts:3d} B={b1_c}+{b2_c}) "
                f"dt={time.monotonic()-t_start:5.1f}s loss={loss.item():.3f} | "
                f"k1={ev_log['acc_k1']:.3f} k2={ev_log['acc_k2']:.3f} k3={ev_log['acc_k3']:.3f} k4={ev_log['acc_k4']:.3f}",
                flush=True,
            )

    # ---- Final High-Precision Held-Out Evaluation (eval_seqs * 16 = 2048 queries/hop!) ----
    final_dense = variant in ("dense_1r", "dense_loop")
    if args.shared_readout_d1:
        extrap_eval: dict[str, Any] = {}
        for r_ev in (1, 2, 3, 4):
            extrap_eval[f"T{r_ev}"] = evaluate_full(
                model, args.n_facts, args.d_out, args.v_ent, 16, order,
                b1_tgt, b2_tgt, final_dense, args.eval_seed, args.eval_seqs, 64, device,
                num_rounds_override=r_ev,
            )
        final_metrics = {
            f"acc_k{r}": extrap_eval[f"T{r}"][f"acc_k{r}"] for r in (1, 2, 3, 4)
        }
        for r in (1, 2, 3, 4):
            final_metrics[f"se_k{r}"] = extrap_eval[f"T{r}"][f"se_k{r}"]
            final_metrics[f"correct_k{r}"] = extrap_eval[f"T{r}"][f"correct_k{r}"]
            final_metrics[f"total_k{r}"] = extrap_eval[f"T{r}"][f"total_k{r}"]
    else:
        final_metrics = evaluate_full(
            model, args.n_facts, args.d_out, args.v_ent, 16, order,
            b1_tgt, b2_tgt, final_dense, args.eval_seed, args.eval_seqs, 64, device,
        )
        extrap_eval = {}
        if variant in ("dense_loop", "M3_parallel2g", "M4_ours_v12", "M5_headonly", "M5_pure_a1"):
            for r_ev in (1, 2, 3, 4):
                extrap_eval[f"T{r_ev}"] = evaluate_full(
                    model, args.n_facts, args.d_out, args.v_ent, 16, order,
                    b1_tgt, b2_tgt, final_dense, args.eval_seed, args.eval_seqs, 64, device,
                    num_rounds_override=r_ev,
                )

    elapsed = time.monotonic() - t_start
    summary = {
        "name": args.name,
        "config": vars(args),
        "num_parameters": n_params,
        "boot_extra_steps": boot_extra_steps,
        "elapsed_sec": round(elapsed, 2),
        "peak_vram_gib": round(torch.cuda.max_memory_allocated() / (1024**3), 3),
        "final_eval": final_metrics,
        "round_sweep_eval": extrap_eval,
        "reproducibility": collect_run_metadata(),
    }
    save_summary_json(out_dir, summary)
    print(
        f"=== FINAL [{args.name}] ({elapsed:.1f}s, {n_params:,} params) ===\n"
        + "  ".join(
            f"k={k}: {final_metrics[f'correct_k{k}']}/{final_metrics[f'total_k{k}']} "
            f"({100*final_metrics[f'acc_k{k}']:.2f}% ± {100*final_metrics[f'se_k{k}']:.2f}%)"
            for k in (1, 2, 3, 4)
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
