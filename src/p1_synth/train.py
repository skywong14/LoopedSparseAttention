"""Symmetric Warmup + N->B Annealing Trainer and Evaluator for P1."""
from __future__ import annotations

import argparse
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from src.utils.repro import JsonlLogger, collect_run_metadata, save_summary_json, set_all_seeds

from .data import (
    NUM_ENTITIES,
    NUM_FACTS,
    P1GraphConfig,
    build_p1_dataloader,
    generate_eval_dataset,
)
from .model import (
    ArchVariant,
    LocalMode,
    ModelVariant,
    P1HybridTransformer,
    P1ModelConfig,
)


@dataclass
class P1TrainConfig:
    """Training and evaluation hyperparameters for P1."""

    out_dir: str = "runs/p1/debug"
    variant: ModelVariant = "M4_ours_v12"
    arch_variant: ArchVariant = "standard"
    local_mode: LocalMode = "sep_isolated"
    d_out: int = 4
    order: str = "shuffled"
    min_chain_gap: int = 0
    num_macro_blocks: int = 1
    r_block: int = 4
    b_total_tokens: int = 16
    b_1_tokens: int | None = None
    b_2_tokens: int | None = None
    r_bridge: int = 32
    seed: int = 42
    eval_seed: int = 777777
    batch_size: int = 32
    eval_batch_size: int = 32
    lr: float = 1e-3
    min_lr_ratio: float = 0.1
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    warmup_max_steps: int = 6000
    anneal_steps: int = 4000
    sparse_steps: int = 6000
    early_exit_warmup: bool = False
    use_curriculum: bool = True
    eval_every: int = 250
    mid_eval_seqs: int = 32
    final_eval_seqs: int = 200
    num_workers: int = 2
    eval_extrap_rounds: tuple[int, ...] = (1, 2, 3, 4)
    use_bf16: bool = True


def _build_optimizer(model: P1HybridTransformer, cfg: P1TrainConfig) -> torch.optim.AdamW:
    decay_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []
    no_decay_suffixes = ("lambda_q", "merge_bias", "log_scale", "logit_scale")

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if (
            param.ndim < 2
            or name.endswith(no_decay_suffixes)
            or "norm" in name
            or "embed" in name
            or "slot_emb" in name
        ):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    return torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": cfg.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=cfg.lr,
        betas=(0.9, 0.95),
        eps=1e-8,
    )


def _compute_budgets(
    model_cfg: P1ModelConfig,
    phase: str,
    step_in_phase: int,
    total_phase_steps: int,
    partitioned_dense_warmup: bool = False,
) -> tuple[int, int, bool]:
    """Return (k_round1_blocks, k_round2_blocks, dense_override)."""
    if model_cfg.variant == "dense_1r":
        return model_cfg.b_1_blocks, model_cfg.b_2_blocks, True

    if model_cfg.variant == "dense_loop":
        if partitioned_dense_warmup:
            return model_cfg.b_1_blocks, model_cfg.num_blocks, False
        return model_cfg.b_1_blocks, model_cfg.b_2_blocks, True

    if phase == "warmup":
        if partitioned_dense_warmup and model_cfg.variant in (
            "M3_parallel2g",
            "M4_ours_v12",
            "M5_headonly",
        ):
            return model_cfg.b_1_blocks, model_cfg.num_blocks, False
        return model_cfg.b_1_blocks, model_cfg.b_2_blocks, True

    single_budget = (
        model_cfg.variant in ("M1_oneshot", "M2_locked")
        and model_cfg.arch_variant != "plus1_sparse_layer"
    )

    if phase == "sparse" or total_phase_steps <= 0:
        if single_budget:
            return model_cfg.b_total_blocks, model_cfg.b_total_blocks, False
        return model_cfg.b_1_blocks, model_cfg.b_2_blocks, False

    # Phase 2: linear N -> B annealing
    prog = min(1.0, max(0.0, float(step_in_phase + 1) / float(total_phase_steps)))
    n_start_total = (NUM_FACTS * 4) // model_cfg.r_block
    if single_budget:
        k1 = int(round(n_start_total + prog * (model_cfg.b_total_blocks - n_start_total)))
        k1 = max(model_cfg.b_total_blocks, k1)
        return k1, k1, False

    if model_cfg.variant in ("M3_parallel2g", "M4_ours_v12", "M5_headonly"):
        # Round 1 stays at b_1_blocks (S_1), Round 2 smoothly anneals (N - b_1) -> b_2_blocks
        k1 = model_cfg.b_1_blocks
        n_rem = max(model_cfg.b_2_blocks, n_start_total - k1)
        k2 = max(model_cfg.b_2_blocks, int(round(n_rem + prog * (model_cfg.b_2_blocks - n_rem))))
        return k1, k2, False

    n_half = n_start_total // 2
    k1 = max(model_cfg.b_1_blocks, int(round(n_half + prog * (model_cfg.b_1_blocks - n_half))))
    k2 = max(model_cfg.b_2_blocks, int(round(n_half + prog * (model_cfg.b_2_blocks - n_half))))
    return k1, k2, False


@torch.no_grad()
def evaluate_p1(
    model: P1HybridTransformer,
    eval_data: dict[str, torch.Tensor],
    batch_size: int,
    device: torch.device,
    use_bf16: bool,
    k_round1_blocks: int | None = None,
    k_round2_blocks: int | None = None,
    dense_override: bool = False,
    eval_num_rounds: int | None = None,
) -> dict[str, float]:
    """Evaluate loss and per-hop accuracies across k in {1, 2, 3, 4}."""
    was_training = model.training
    model.eval()

    input_ids = eval_data["input_ids"]
    ans_positions = eval_data["ans_positions"]
    targets = eval_data["targets"]
    hops = eval_data["hops"]
    n_seqs = input_ids.shape[0]

    total_loss = 0.0
    total_queries = 0
    correct_by_hop = {1: 0, 2: 0, 3: 0, 4: 0}
    total_by_hop = {1: 0, 2: 0, 3: 0, 4: 0}

    amp_enabled = use_bf16 and device.type == "cuda"
    for start in range(0, n_seqs, batch_size):
        end = min(n_seqs, start + batch_size)
        b_ids = input_ids[start:end].to(device, non_blocking=True)
        b_pos = ans_positions[start:end].to(device, non_blocking=True)
        b_tgt = targets[start:end].to(device, non_blocking=True)
        b_hops = hops[start:end].to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            logits = model(
                b_ids,
                ans_positions=b_pos,
                k_round1_blocks=k_round1_blocks,
                k_round2_blocks=k_round2_blocks,
                dense_override=dense_override,
                eval_num_rounds=eval_num_rounds,
            )
            loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), b_tgt.reshape(-1), reduction="sum")

        preds = logits.argmax(dim=-1)
        correct = preds == b_tgt
        total_loss += float(loss.item())
        total_queries += b_tgt.numel()

        for k in (1, 2, 3, 4):
            mask_k = b_hops == k
            cnt_k = int(mask_k.sum().item())
            if cnt_k > 0:
                total_by_hop[k] += cnt_k
                correct_by_hop[k] += int((correct & mask_k).sum().item())

    if was_training:
        model.train()

    total_correct = sum(correct_by_hop.values())
    metrics: dict[str, float] = {
        "loss": total_loss / max(1, total_queries),
        "acc_overall": total_correct / max(1, total_queries),
    }
    for k in (1, 2, 3, 4):
        metrics[f"acc_k{k}"] = correct_by_hop[k] / max(1, total_by_hop[k])
    return metrics


def _train_step(
    model: P1HybridTransformer,
    optimizer: torch.optim.AdamW,
    batch: dict[str, torch.Tensor],
    device: torch.device,
    use_bf16: bool,
    grad_clip: float,
    k1: int,
    k2: int,
    dense_override: bool,
    active_facts: int | None = None,
) -> float:
    input_ids = batch["input_ids"].to(device, non_blocking=True)
    ans_positions = batch["ans_positions"].to(device, non_blocking=True)
    targets = batch["targets"].to(device, non_blocking=True)

    optimizer.zero_grad(set_to_none=True)
    amp_enabled = use_bf16 and device.type == "cuda"
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
        logits = model(
            input_ids,
            ans_positions=ans_positions,
            k_round1_blocks=k1,
            k_round2_blocks=k2,
            dense_override=dense_override,
            active_facts=active_facts,
        )
        loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1))

    loss.backward()
    if grad_clip > 0.0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()
    return float(loss.item())


def _set_lr(optimizer: torch.optim.AdamW, lr: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = lr


def _curriculum_stage(step_w: int, enable_curriculum: bool) -> tuple[int, int, int]:
    """Symmetric Phase-1 induction bootstrap: (active_facts, active_vocab, max_hops)."""
    if not enable_curriculum:
        return NUM_FACTS, NUM_ENTITIES, 4
    if step_w < 350:
        return 6, 16, 1
    if step_w < 2000:
        return 6, 16, 2
    if step_w < 2500:
        return 16, 128, 2
    if step_w < 3000:
        return 64, 512, 2
    return NUM_FACTS, NUM_ENTITIES, 4


def run_training(cfg: P1TrainConfig) -> dict[str, Any]:
    """Execute full P1 training (Warmup -> N->B Anneal -> Sparse FT) and evaluation."""
    t_start = time.monotonic()
    set_all_seeds(cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = JsonlLogger(out_dir / "metrics.jsonl")

    graph_cfg = P1GraphConfig(
        d_out=cfg.d_out,
        order=cfg.order,  # type: ignore[arg-type]
        min_chain_gap=cfg.min_chain_gap,
    )
    model_cfg = P1ModelConfig(
        num_macro_blocks=cfg.num_macro_blocks,
        local_mode=cfg.local_mode,
        r_block=cfg.r_block,
        b_total_tokens=cfg.b_total_tokens,
        b_1_tokens=cfg.b_1_tokens,
        b_2_tokens=cfg.b_2_tokens,
        r_bridge=cfg.r_bridge,
        variant=cfg.variant,
        arch_variant=cfg.arch_variant,
    )

    model = P1HybridTransformer(model_cfg).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    optimizer = _build_optimizer(model, cfg)
    enable_curriculum = cfg.use_curriculum and cfg.warmup_max_steps >= 1500
    cur_stage: tuple[int, int, int] = _curriculum_stage(0, enable_curriculum)
    train_loader = build_p1_dataloader(
        graph_cfg,
        base_seed=cfg.seed,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        active_facts=cur_stage[0],
        active_vocab=cur_stage[1],
        max_hops_override=cur_stage[2],
    )
    train_iter = iter(train_loader)

    mid_eval_data = generate_eval_dataset(graph_cfg, eval_seed=cfg.eval_seed, num_seqs=cfg.mid_eval_seqs)
    final_eval_data = generate_eval_dataset(graph_cfg, eval_seed=cfg.eval_seed, num_seqs=cfg.final_eval_seqs)

    global_step = 0
    lr_warmup_steps = min(200, max(1, cfg.warmup_max_steps // 10))
    requires_k2 = (model_cfg.default_num_rounds >= 2) or (model_cfg.arch_variant == "plus1_sparse_layer")

    # ---- Phase 1: Dense Warmup ----
    model.train()
    consecutive_pass = 0
    warmup_steps_taken = 0
    early_exited_warmup = False

    for step_w in range(cfg.warmup_max_steps):
        next_stage = _curriculum_stage(step_w, enable_curriculum)
        if next_stage != cur_stage:
            cur_stage = next_stage
            train_loader = build_p1_dataloader(
                graph_cfg,
                base_seed=cfg.seed + step_w,
                batch_size=cfg.batch_size,
                num_workers=cfg.num_workers,
                active_facts=cur_stage[0],
                active_vocab=cur_stage[1],
                max_hops_override=cur_stage[2],
            )
            train_iter = iter(train_loader)

        lr_cur = cfg.lr * min(1.0, float(step_w + 1) / float(lr_warmup_steps))
        _set_lr(optimizer, lr_cur)

        part_dense = enable_curriculum and (step_w >= 400)
        k1, k2, dense_ovr = _compute_budgets(
            model_cfg, "warmup", step_w, cfg.warmup_max_steps, partitioned_dense_warmup=part_dense
        )
        batch = next(train_iter)
        loss_val = _train_step(
            model,
            optimizer,
            batch,
            device,
            cfg.use_bf16,
            cfg.grad_clip,
            k1,
            k2,
            dense_ovr,
            active_facts=cur_stage[0],
        )
        global_step += 1
        warmup_steps_taken += 1

        if (step_w + 1) % cfg.eval_every == 0 or (step_w + 1) == cfg.warmup_max_steps:
            eval_m = evaluate_p1(
                model,
                mid_eval_data,
                cfg.eval_batch_size,
                device,
                cfg.use_bf16,
                k_round1_blocks=k1,
                k_round2_blocks=k2,
                dense_override=dense_ovr,
            )
            logger.log(
                {
                    "step": global_step,
                    "phase": "warmup",
                    "active_facts": cur_stage[0],
                    "train_loss": round(loss_val, 5),
                    "lr": lr_cur,
                    "k1_blocks": k1,
                    "k2_blocks": k2,
                    "dense": dense_ovr,
                    **{f"eval_{k}": round(v, 5) for k, v in eval_m.items()},
                }
            )
            in_full_stage = cur_stage[0] == NUM_FACTS
            passed = in_full_stage and eval_m["acc_k1"] >= 0.95 and (not requires_k2 or eval_m["acc_k2"] >= 0.85)
            consecutive_pass = consecutive_pass + 1 if passed else 0
            if cfg.early_exit_warmup and consecutive_pass >= 2:
                early_exited_warmup = True
                break

    # Ensure full E=448, V_E=2048 loader for Phase 2 & Phase 3
    if cur_stage != (NUM_FACTS, NUM_ENTITIES, 4):
        train_loader = build_p1_dataloader(
            graph_cfg,
            base_seed=cfg.seed + global_step,
            batch_size=cfg.batch_size,
            num_workers=cfg.num_workers,
        )
        train_iter = iter(train_loader)

    # ---- Phase 2: Linear N -> B Budget Annealing ----
    _set_lr(optimizer, cfg.lr)
    for step_a in range(cfg.anneal_steps):
        k1, k2, dense_ovr = _compute_budgets(model_cfg, "anneal", step_a, cfg.anneal_steps)
        batch = next(train_iter)
        loss_val = _train_step(
            model, optimizer, batch, device, cfg.use_bf16, cfg.grad_clip, k1, k2, dense_ovr
        )
        global_step += 1

        if (step_a + 1) % cfg.eval_every == 0 or (step_a + 1) == cfg.anneal_steps:
            eval_m = evaluate_p1(
                model,
                mid_eval_data,
                cfg.eval_batch_size,
                device,
                cfg.use_bf16,
                k_round1_blocks=k1,
                k_round2_blocks=k2,
                dense_override=dense_ovr,
            )
            logger.log(
                {
                    "step": global_step,
                    "phase": "anneal",
                    "train_loss": round(loss_val, 5),
                    "lr": cfg.lr,
                    "k1_blocks": k1,
                    "k2_blocks": k2,
                    "dense": dense_ovr,
                    **{f"eval_{k}": round(v, 5) for k, v in eval_m.items()},
                }
            )

    # ---- Phase 3: Sparse Fine-Tuning with Cosine LR Decay ----
    for step_s in range(cfg.sparse_steps):
        cos_prog = float(step_s + 1) / float(max(1, cfg.sparse_steps))
        cosine_factor = cfg.min_lr_ratio + (1.0 - cfg.min_lr_ratio) * 0.5 * (
            1.0 + math.cos(math.pi * cos_prog)
        )
        lr_cur = cfg.lr * cosine_factor
        _set_lr(optimizer, lr_cur)

        k1, k2, dense_ovr = _compute_budgets(model_cfg, "sparse", step_s, cfg.sparse_steps)
        batch = next(train_iter)
        loss_val = _train_step(
            model, optimizer, batch, device, cfg.use_bf16, cfg.grad_clip, k1, k2, dense_ovr
        )
        global_step += 1

        if (step_s + 1) % cfg.eval_every == 0 or (step_s + 1) == cfg.sparse_steps:
            eval_m = evaluate_p1(
                model,
                mid_eval_data,
                cfg.eval_batch_size,
                device,
                cfg.use_bf16,
                k_round1_blocks=k1,
                k_round2_blocks=k2,
                dense_override=dense_ovr,
            )
            logger.log(
                {
                    "step": global_step,
                    "phase": "sparse",
                    "train_loss": round(loss_val, 5),
                    "lr": lr_cur,
                    "k1_blocks": k1,
                    "k2_blocks": k2,
                    "dense": dense_ovr,
                    **{f"eval_{k}": round(v, 5) for k, v in eval_m.items()},
                }
            )

    # ---- Final Evaluation (200 seqs = 3200 queries) + Test-Time T-Extrapolation ----
    k1_fin, k2_fin, dense_fin = _compute_budgets(
        model_cfg, "sparse", 0, 1, partitioned_dense_warmup=enable_curriculum
    )
    final_metrics = evaluate_p1(
        model,
        final_eval_data,
        cfg.eval_batch_size,
        device,
        cfg.use_bf16,
        k_round1_blocks=k1_fin,
        k_round2_blocks=k2_fin,
        dense_override=dense_fin,
    )

    extrapolation: dict[str, dict[str, dict[str, float]]] = {}
    if cfg.variant in ("M4_ours_v12", "dense_loop", "M3_parallel2g", "M5_headonly"):
        iso_per_round: dict[str, dict[str, float]] = {}
        iso_total: dict[str, dict[str, float]] = {}
        b_round = max(1, model_cfg.b_total_blocks // max(1, model_cfg.default_num_rounds))
        for t_eval in cfg.eval_extrap_rounds:
            is_dl_part = cfg.variant == "dense_loop" and enable_curriculum and t_eval >= 2
            iso_per_round[f"T{t_eval}"] = evaluate_p1(
                model,
                final_eval_data,
                cfg.eval_batch_size,
                device,
                cfg.use_bf16,
                k_round1_blocks=b_round,
                k_round2_blocks=(model_cfg.num_blocks if is_dl_part else b_round),
                dense_override=(cfg.variant == "dense_loop" and not is_dl_part),
                eval_num_rounds=t_eval,
            )
            k_each = max(1, model_cfg.b_total_blocks // t_eval)
            k_first = max(1, model_cfg.b_total_blocks - (t_eval - 1) * k_each)
            iso_total[f"T{t_eval}"] = evaluate_p1(
                model,
                final_eval_data,
                cfg.eval_batch_size,
                device,
                cfg.use_bf16,
                k_round1_blocks=k_first,
                k_round2_blocks=(model_cfg.num_blocks if is_dl_part else k_each),
                dense_override=(cfg.variant == "dense_loop" and not is_dl_part),
                eval_num_rounds=t_eval,
            )
        extrapolation = {"iso_per_round": iso_per_round, "iso_total": iso_total}

    wall_time_sec = round(time.monotonic() - t_start, 3)
    metadata = collect_run_metadata(
        seed=cfg.seed,
        config={
            "train": asdict(cfg),
            "graph": asdict(graph_cfg),
            "model": asdict(model_cfg),
        },
    )
    summary = {
        **metadata,
        "wall_time_sec": wall_time_sec,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "phase_steps": {
            "warmup_steps": warmup_steps_taken,
            "early_exited_warmup": early_exited_warmup,
            "anneal_steps": cfg.anneal_steps,
            "sparse_steps": cfg.sparse_steps,
            "total_steps": global_step,
        },
        "metrics": final_metrics,
        "extrapolation": extrapolation,
    }
    save_summary_json(out_dir, summary)
    return summary


def parse_args(argv: list[str] | None = None) -> P1TrainConfig:
    parser = argparse.ArgumentParser(description="Train and evaluate P1 synthetic multi-hop models.")
    parser.add_argument("--out_dir", type=str, default="runs/p1/debug")
    parser.add_argument(
        "--variant",
        type=str,
        default="M4_ours_v12",
        choices=[
            "dense_1r",
            "dense_loop",
            "M1_oneshot",
            "M2_locked",
            "M3_parallel2g",
            "M4_ours_v12",
            "M5_headonly",
            "mura",
        ],
    )
    parser.add_argument("--arch_variant", type=str, default="standard", choices=["standard", "plus1_sparse_layer"])
    parser.add_argument("--local_mode", type=str, default="sep_isolated", choices=["sep_isolated", "unmasked_swa_w4"])
    parser.add_argument("--d_out", type=int, default=4, choices=[1, 4])
    parser.add_argument("--order", type=str, default="shuffled", choices=["shuffled", "forward", "reverse"])
    parser.add_argument("--min_chain_gap", type=int, default=0)
    parser.add_argument("--num_macro_blocks", type=int, default=1)
    parser.add_argument("--r_block", type=int, default=4, choices=[1, 4])
    parser.add_argument("--b_total_tokens", type=int, default=16)
    parser.add_argument("--b_1_tokens", type=int, default=None)
    parser.add_argument("--b_2_tokens", type=int, default=None)
    parser.add_argument("--r_bridge", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval_seed", type=int, default=777777)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--eval_batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--min_lr_ratio", type=float, default=0.1)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--warmup_max_steps", type=int, default=6000)
    parser.add_argument("--anneal_steps", type=int, default=4000)
    parser.add_argument("--sparse_steps", type=int, default=6000)
    parser.add_argument("--early_exit_warmup", action="store_true")
    parser.add_argument("--no_curriculum", action="store_true")
    parser.add_argument("--eval_every", type=int, default=250)
    parser.add_argument("--mid_eval_seqs", type=int, default=32)
    parser.add_argument("--final_eval_seqs", type=int, default=200)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--eval_extrap_rounds", type=str, default="1,2,3,4")
    parser.add_argument("--no_bf16", action="store_true")

    args = parser.parse_args(argv)
    extrap = tuple(int(x.strip()) for x in args.eval_extrap_rounds.split(",") if x.strip())
    return P1TrainConfig(
        out_dir=args.out_dir,
        variant=args.variant,
        arch_variant=args.arch_variant,
        local_mode=args.local_mode,
        d_out=args.d_out,
        order=args.order,
        min_chain_gap=args.min_chain_gap,
        num_macro_blocks=args.num_macro_blocks,
        r_block=args.r_block,
        b_total_tokens=args.b_total_tokens,
        b_1_tokens=args.b_1_tokens,
        b_2_tokens=args.b_2_tokens,
        r_bridge=args.r_bridge,
        seed=args.seed,
        eval_seed=args.eval_seed,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        lr=args.lr,
        min_lr_ratio=args.min_lr_ratio,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        warmup_max_steps=args.warmup_max_steps,
        anneal_steps=args.anneal_steps,
        sparse_steps=args.sparse_steps,
        early_exit_warmup=args.early_exit_warmup,
        use_curriculum=not args.no_curriculum,
        eval_every=args.eval_every,
        mid_eval_seqs=args.mid_eval_seqs,
        final_eval_seqs=args.final_eval_seqs,
        num_workers=args.num_workers,
        eval_extrap_rounds=extrap,
        use_bf16=not args.no_bf16,
    )


def main(argv: list[str] | None = None) -> None:
    cfg = parse_args(argv)
    summary = run_training(cfg)
    m = summary["metrics"]
    print(
        f"[P1 DONE] out={cfg.out_dir} acc={m['acc_overall']:.4f} "
        f"(k1={m['acc_k1']:.4f}, k2={m['acc_k2']:.4f}, k3={m['acc_k3']:.4f}, k4={m['acc_k4']:.4f}) "
        f"wall={summary['wall_time_sec']}s"
    )


if __name__ == "__main__":
    main()
