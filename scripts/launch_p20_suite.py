"""5-GPU (GPUs 3–7 ONLY) orchestrator & Gate P2-0 decision aggregator for the 7-arm pilot matrix.

Orchestrates the exact `Gate P2-0` single-variable matrix (`agent_notes/08_p2_master_plan.md` §2.2):
  1. `P2-0a` (2 seeds: 42, 43): M4 + Free B_q + Pure Progressive LSE (`+11.01M`, backbone lr `2.5e-6`)
  2. `P2-0d` (2 seeds: 42, 43): 1-round Exact-QK + 8L `r=207` q-LoRA equal-param (`+11.02M`)
  3. `P2-0b` (1 seed: 42): `M5_headonly` (`+8.39M`)
  4. `P2-0c` (1 seed: 42): M4 + `Folded-R` (`+9.44M`)
  5. `P2-0f` (1 seed: 42): M4 + true `Flat-LSE` (learnable `b_h`, round mult `1.0`, backbone lr `2.5e-6`)
  6. `P2-0g` (1 seed: 42): M4 main config + backbone lr `1.0e-5`
  7. `idxkl_smoke` (1 run: seed 42): 200-step `IdxKL` distillation + `128K rho_2` probe on frozen `P2-0a_seed42`

For every training run, launches `torchrun` across `CUDA_VISIBLE_DEVICES=3,4,5,6,7` (strictly
forbidding GPUs `0, 1, 2`), then runs 5-GPU sharded evaluations (`scripts/eval_p20_pilot.py`) on
both `ckpt_step_120` and `ckpt_step_240`, and finally produces `runs/p20_pilot/gate_summary.json`
and `runs/p20_pilot/metrics.jsonl` with full `CLAUDE.md` §4 reproducibility metadata and the
paired cluster bootstrap (`4,000` resamples) `Gate P2-0` decision table.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import socket
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from scipy import stats as scipy_stats

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.eval_p20_pilot import (
    ALLOWED_GPUS,
    DEFAULT_MODEL_ID,
    PY_BIN,
    _ensure_musique_cluster_ids_on_preds,
    load_pilot_arm_evals_for_step,
    load_pilot_arm_evals_latest,
    paired_cluster_bootstrap,
    parse_and_validate_gpus,
    query_allowed_gpu_info,
    resolve_local_base_model_sha,
)
from src.utils.repro_meta import collect_repro_meta

TORCHRUN_BIN = str(Path(PY_BIN).parent / "torchrun")


@dataclass(frozen=True)
class PilotJobSpec:
    """One arm+seed job in the `Gate P2-0` single-variable matrix."""

    arm: str
    seed: int
    mode: str  # "train" or "idxkl_smoke"
    wave: int  # 1 = core Go/No-Go gate, 2 = single-variable ablations
    description: str
    run_name: str
    max_steps: int
    save_steps: tuple[int, ...]
    depends_on_ckpt: str | None = None
    depends_on_ckpts: tuple[str, ...] = ()
    m2_budget: int | None = None
    route_loss_weight: float | None = None
    per_group_grad_clip: bool = False
    route_kl_weight: float | None = None
    route_kl_teacher: str | None = None
    route_kl_teacher_ckpt: str | None = None
    route_shift_weight: float | None = None
    freeze_backbone_steps: int | None = None
    stage1_steps: int | None = None
    freeze_backbone_ce_weight: float | None = None
    stage2_route_loss_mult: float | None = None
    stage2_keep_self_kl: bool = False
    bridge_input: str | None = None
    bridge_lr: float | None = None
    stage2_bridge_lr: float | None = None
    stage2_scalars_lr: float | None = None
    stage2_backbone_lr: float | None = None
    init_backbone_from: str | None = None
    dense_comp_warmup_steps: int | None = None
    base_kd_weight: float | None = None
    disable_t3_mix: bool | None = None
    unfreeze_merge_bias: bool = False
    merge_bias_lr: float | None = None


def _resolve_m2a_seed_ckpt(
    *,
    pilot_dir: Path,
    m2_budget: int,
    seed_val: int,
    train_steps: int,
    m2a_ckpt_step: int | None,
    m2a_scheduled_in_run: bool,
) -> str:
    """Resolve same-seed `M2-a` checkpoint for `'auto'` references (`P1-11`).

    Priority:
      1. Explicit `m2a_ckpt_step` if provided (e.g. `--m2a_ckpt_step 240` for a 180-step `M2-d` run).
      2. `ckpt_step_{train_steps}` if it already exists on disk or `M2-a` is scheduled in the same run.
      3. Highest existing `ckpt_step_<N>` under `M2-a_B{m2_budget}_seed{seed_val}` if `M2-a` is not scheduled.
      4. Default `ckpt_step_{train_steps}` (deterministic dry-run / pre-launch fallback).
    """
    m2a_dir = pilot_dir / f"M2-a_B{m2_budget}_seed{int(seed_val)}"
    if m2a_ckpt_step is not None:
        return str(m2a_dir / f"ckpt_step_{int(m2a_ckpt_step)}")
    default_ckpt = m2a_dir / f"ckpt_step_{train_steps}"
    if default_ckpt.is_dir() or m2a_scheduled_in_run:
        return str(default_ckpt)
    best_step = -1
    best_path: Path | None = None
    if m2a_dir.is_dir():
        for child in m2a_dir.iterdir():
            if child.is_dir() and child.name.startswith("ckpt_step_"):
                suffix = child.name[len("ckpt_step_") :]
                if suffix.isdigit():
                    st = int(suffix)
                    if st > best_step:
                        best_step = st
                        best_path = child
    return str(best_path) if best_path is not None else str(default_ckpt)


def build_m2_matrix(
    *,
    selected_arms: Sequence[str] | None = None,
    seeds: Sequence[int] = (42, 43, 44),
    pilot_dir: Path,
    train_steps: int = 240,
    eval_steps: Sequence[int] = (240,),
    m2_budget: int = 128,
    m2a_ckpt_step: int | None = None,
    route_loss_weight: float = 0.2,
    include_m2d: bool = False,
    per_group_grad_clip: bool = False,
    route_kl_weight: float | None = None,
    route_kl_teacher: str | None = None,
    route_kl_teacher_ckpt: str | None = None,
    route_shift_weight: float | None = None,
    bridge_input: str | None = None,
    bridge_lr: float | None = None,
    disable_t3_mix: bool | None = None,
    unfreeze_merge_bias: bool = False,
    merge_bias_lr: float | None = None,
    m2d_init_backbone_from: str | None = None,
    m2d_freeze_backbone_steps: int | None = None,
    m2d_stage1_steps: int | None = None,
    m2d_freeze_backbone_ce_weight: float | None = None,
    m2d_stage2_route_loss_mult: float | None = None,
    m2d_stage2_keep_self_kl: bool = False,
    m2d_bridge_input: str | None = None,
    m2d_bridge_lr: float | None = None,
    m2d_stage2_bridge_lr: float | None = None,
    m2d_stage2_scalars_lr: float | None = None,
    m2d_stage2_backbone_lr: float | None = None,
    m2d_route_loss_weight: float | None = None,
    m2d_route_kl_weight: float | None = None,
    m2d_route_kl_teacher: str | None = None,
    m2d_route_kl_teacher_ckpt: str | None = None,
    m2d_route_shift_weight: float | None = None,
    m2d_dense_comp_warmup_steps: int | None = None,
    m2d_base_kd_weight: float | None = None,
) -> list[PilotJobSpec]:
    """Construct the v4.0 M2 tight-budget causal survival matrix (3-4 arms x >=3 seeds, incl. full M2-d Stage-1/2 wiring)."""
    save_tuple = tuple(sorted({int(s) for s in eval_steps if int(s) <= train_steps} | {train_steps}))
    m2a_scheduled = (not selected_arms) or (list(selected_arms) == ["all"]) or ("M2-a" in set(selected_arms))
    # Always schedule M2-a -> M2-b -> M2-c -> M2-d per seed so same-seed M2-a ckpt exists before M2-c/M2-d!
    arm_defs: list[tuple[str, str, float | None]] = [
        ("M2-a", f"1R-fullFT steelman (no q-LoRA) @ B={m2_budget}", None),
        ("M2-b", f"1R-qLoRA (r=207) @ B={m2_budget}", None),
        ("M2-c", f"Loop-RS M4+FreeBq Flat(b_h=0)+L_route @ B={m2_budget} ({m2_budget//2}+{m2_budget//2})", route_loss_weight),
    ]
    if include_m2d:
        arm_defs.append(("M2-d", f"Loop RecSA Stage-1/2 / Dense-Comp Warmup @ B={m2_budget}", m2d_route_loss_weight))

    full_matrix: list[PilotJobSpec] = []
    for s_idx, seed_val in enumerate(seeds):
        m2a_seed_ckpt = _resolve_m2a_seed_ckpt(
            pilot_dir=pilot_dir,
            m2_budget=m2_budget,
            seed_val=int(seed_val),
            train_steps=train_steps,
            m2a_ckpt_step=m2a_ckpt_step,
            m2a_scheduled_in_run=m2a_scheduled,
        )
        for arm_name, desc, rw in arm_defs:
            extra_kw: dict[str, Any] = {}
            if disable_t3_mix is not None:
                extra_kw["disable_t3_mix"] = bool(disable_t3_mix)
            if arm_name == "M2-c":
                c_tckpt = m2a_seed_ckpt if route_kl_teacher_ckpt == "auto" else route_kl_teacher_ckpt
                c_dep = c_tckpt if (c_tckpt and c_tckpt != "base") else None
                extra_kw.update(
                    depends_on_ckpt=c_dep,
                    depends_on_ckpts=((c_dep,) if c_dep else ()),
                    route_kl_weight=route_kl_weight,
                    route_kl_teacher=route_kl_teacher,
                    route_kl_teacher_ckpt=c_tckpt,
                    route_shift_weight=route_shift_weight,
                    bridge_input=bridge_input,
                    bridge_lr=bridge_lr,
                    unfreeze_merge_bias=bool(unfreeze_merge_bias),
                    merge_bias_lr=(merge_bias_lr if unfreeze_merge_bias else None),
                )
            elif arm_name == "M2-d":
                init_bb = m2a_seed_ckpt if m2d_init_backbone_from == "auto" else m2d_init_backbone_from
                # P1-11: fall back M2-d teacher checkpoint to shared route_kl_teacher_ckpt BEFORE expanding 'auto'
                raw_tckpt = m2d_route_kl_teacher_ckpt if m2d_route_kl_teacher_ckpt is not None else route_kl_teacher_ckpt
                t_ckpt = m2a_seed_ckpt if raw_tckpt == "auto" else raw_tckpt
                dep_list: list[str] = []
                if init_bb and init_bb != "base":
                    dep_list.append(init_bb)
                if t_ckpt and t_ckpt != "base" and t_ckpt not in dep_list:
                    dep_list.append(t_ckpt)
                dep_ckpt = dep_list[0] if dep_list else None
                extra_kw.update(
                    depends_on_ckpt=dep_ckpt,
                    depends_on_ckpts=tuple(dep_list),
                    init_backbone_from=init_bb,
                    freeze_backbone_steps=m2d_freeze_backbone_steps,
                    stage1_steps=m2d_stage1_steps,
                    freeze_backbone_ce_weight=m2d_freeze_backbone_ce_weight,
                    stage2_route_loss_mult=m2d_stage2_route_loss_mult,
                    stage2_keep_self_kl=bool(m2d_stage2_keep_self_kl),
                    bridge_input=(m2d_bridge_input if m2d_bridge_input is not None else bridge_input),
                    bridge_lr=(m2d_bridge_lr if m2d_bridge_lr is not None else bridge_lr),
                    stage2_bridge_lr=m2d_stage2_bridge_lr,
                    stage2_scalars_lr=m2d_stage2_scalars_lr,
                    stage2_backbone_lr=m2d_stage2_backbone_lr,
                    route_kl_weight=(m2d_route_kl_weight if m2d_route_kl_weight is not None else route_kl_weight),
                    route_kl_teacher=(m2d_route_kl_teacher if m2d_route_kl_teacher is not None else route_kl_teacher),
                    route_kl_teacher_ckpt=t_ckpt,
                    route_shift_weight=(m2d_route_shift_weight if m2d_route_shift_weight is not None else route_shift_weight),
                    dense_comp_warmup_steps=m2d_dense_comp_warmup_steps,
                    base_kd_weight=m2d_base_kd_weight,
                    unfreeze_merge_bias=bool(unfreeze_merge_bias),
                    merge_bias_lr=(merge_bias_lr if unfreeze_merge_bias else None),
                )
            full_matrix.append(
                PilotJobSpec(
                    arm=arm_name,
                    seed=int(seed_val),
                    mode="train",
                    wave=1,
                    description=f"{desc} [seed {s_idx + 1}/{len(seeds)}]",
                    run_name=f"{arm_name}_B{m2_budget}_seed{int(seed_val)}",
                    max_steps=train_steps,
                    save_steps=save_tuple,
                    m2_budget=int(m2_budget),
                    route_loss_weight=rw,
                    per_group_grad_clip=bool(per_group_grad_clip),
                    **extra_kw,
                )
            )

    if not selected_arms or list(selected_arms) == ["all"]:
        return full_matrix
    allowed = set(selected_arms)
    known = {j.arm for j in full_matrix}
    unknown = allowed - known
    if unknown:
        raise ValueError(f"Unknown M2 arm(s) in --arms: {sorted(unknown)}. Valid: {sorted(known)}")
    return [j for j in full_matrix if j.arm in allowed]


def build_p20_matrix(
    *,
    selected_arms: Sequence[str] | None = None,
    selected_wave: str = "all",
    pilot_dir: Path,
    train_steps: int = 240,
    idxkl_steps: int = 200,
    eval_steps: Sequence[int] = (120, 240),
) -> list[PilotJobSpec]:
    """Construct the overnight Wave-ordered 7-arm (9-run) `Gate P2-0` execution plan.

    - **Wave 1 (Core Go/No-Go Gate)**:
      `P2-0a_seed42` -> `P2-0d_seed42` -> `idxkl_smoke_seed42` -> `P2-0a_seed43` -> `P2-0d_seed43`
    - **Wave 2 (Single-Variable Ablations)**:
      `P2-0g_seed42` -> `P2-0f_seed42` -> `P2-0b_seed42` -> `P2-0c_seed42`
    """
    save_tuple = tuple(sorted({int(s) for s in eval_steps if int(s) <= train_steps} | {train_steps}))
    p20a_final_ckpt = str(pilot_dir / "P2-0a_seed42" / f"ckpt_step_{train_steps}")

    full_matrix: list[PilotJobSpec] = [
        # ---- Wave 1: Core Go/No-Go Gate ----
        PilotJobSpec(
            arm="P2-0a",
            seed=42,
            mode="train",
            wave=1,
            description="M4 + Free B_q + Pure Progressive LSE (+11.01M, backbone lr=2.5e-6) [seed 1/2]",
            run_name="P2-0a_seed42",
            max_steps=train_steps,
            save_steps=save_tuple,
        ),
        PilotJobSpec(
            arm="P2-0d",
            seed=42,
            mode="train",
            wave=1,
            description="1-round Exact-QK + 8L r=207 q-LoRA equal-param (+11.02M) [seed 1/2]",
            run_name="P2-0d_seed42",
            max_steps=train_steps,
            save_steps=save_tuple,
        ),
        PilotJobSpec(
            arm="idxkl_smoke",
            seed=42,
            mode="idxkl_smoke",
            wave=1,
            description="200-step IdxKL distillation + 128K rho_2 probe on frozen P2-0a_seed42",
            run_name="idxkl_smoke_seed42",
            max_steps=idxkl_steps,
            save_steps=(idxkl_steps,),
            depends_on_ckpt=p20a_final_ckpt,
            depends_on_ckpts=(p20a_final_ckpt,),
        ),
        PilotJobSpec(
            arm="P2-0a",
            seed=43,
            mode="train",
            wave=1,
            description="M4 + Free B_q + Pure Progressive LSE (+11.01M, backbone lr=2.5e-6) [seed 2/2]",
            run_name="P2-0a_seed43",
            max_steps=train_steps,
            save_steps=save_tuple,
        ),
        PilotJobSpec(
            arm="P2-0d",
            seed=43,
            mode="train",
            wave=1,
            description="1-round Exact-QK + 8L r=207 q-LoRA equal-param (+11.02M) [seed 2/2]",
            run_name="P2-0d_seed43",
            max_steps=train_steps,
            save_steps=save_tuple,
        ),
        # ---- Wave 2: Single-Variable Ablations ----
        PilotJobSpec(
            arm="P2-0g",
            seed=42,
            mode="train",
            wave=2,
            description="M4 main config + backbone lr=1.0e-5 (single-variable LR ablation)",
            run_name="P2-0g_seed42",
            max_steps=train_steps,
            save_steps=save_tuple,
        ),
        PilotJobSpec(
            arm="P2-0f",
            seed=42,
            mode="train",
            wave=2,
            description="M4 + True Flat-LSE (learnable b_h, round mult=1.0, backbone lr=2.5e-6)",
            run_name="P2-0f_seed42",
            max_steps=train_steps,
            save_steps=save_tuple,
        ),
        PilotJobSpec(
            arm="P2-0b",
            seed=42,
            mode="train",
            wave=2,
            description="M5_headonly (+8.39M, single-variable bridge input ablation)",
            run_name="P2-0b_seed42",
            max_steps=train_steps,
            save_steps=save_tuple,
        ),
        PilotJobSpec(
            arm="P2-0c",
            seed=42,
            mode="train",
            wave=2,
            description="M4 + Folded-R (+9.44M, single-variable bridge output ablation)",
            run_name="P2-0c_seed42",
            max_steps=train_steps,
            save_steps=save_tuple,
        ),
    ]

    jobs = full_matrix
    if selected_wave != "all":
        w_int = int(selected_wave)
        jobs = [j for j in jobs if j.wave == w_int]

    if not selected_arms or list(selected_arms) == ["all"]:
        return jobs
    allowed = set(selected_arms)
    known = {j.arm for j in full_matrix}
    unknown = allowed - known
    if unknown:
        raise ValueError(f"Unknown arm(s) in --arms: {sorted(unknown)}. Valid: {sorted(known)}")
    return [j for j in jobs if j.arm in allowed]


def find_free_port(preferred_start: int = 29510, max_tries: int = 200) -> int:
    """Find an unoccupied TCP port on localhost before launching `torchrun`."""
    for port in range(preferred_start, preferred_start + max_tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def build_train_command(
    job: PilotJobSpec,
    *,
    gpus: Sequence[int],
    data_dir: Path,
    pilot_dir: Path,
    model_id: str,
    grad_accum: int,
    master_port: int,
) -> list[str]:
    """Build exact `torchrun` (5-GPU FSDP2) or single-GPU command for `scripts/train_p20_pilot.py`."""
    train_script = str(_REPO_ROOT / "scripts" / "train_p20_pilot.py")
    run_dir = pilot_dir / job.run_name
    train_data = str(data_dir / "train.jsonl")
    save_steps_str = ",".join(str(s) for s in job.save_steps)

    if len(gpus) > 1:
        launcher = [
            TORCHRUN_BIN,
            "--standalone",
            f"--nproc_per_node={len(gpus)}",
            f"--master_port={master_port}",
            train_script,
        ]
    else:
        launcher = [PY_BIN, train_script, "--no-fsdp"]

    arm_flag = "P2-0a" if job.mode == "idxkl_smoke" else job.arm
    cmd = launcher + [
        "--arm", arm_flag,
        "--mode", job.mode,
        "--seed", str(job.seed),
        "--model-id", model_id,
        "--data-path", train_data,
        "--output-dir", str(run_dir),
        "--max-steps", str(job.max_steps),
        "--grad-accum", str(grad_accum),
        "--save-steps", save_steps_str,
    ]
    if job.mode == "idxkl_smoke" and job.depends_on_ckpt:
        cmd.extend(["--init-checkpoint", job.depends_on_ckpt])
    if job.m2_budget is not None:
        cmd.extend(["--m2-budget", str(job.m2_budget)])
    if job.route_loss_weight is not None:
        cmd.extend(["--route-loss-weight", str(job.route_loss_weight)])
    if job.per_group_grad_clip:
        cmd.append("--per-group-grad-clip")
    if job.route_kl_weight is not None:
        cmd.extend(["--route-kl-weight", str(job.route_kl_weight)])
    if job.route_kl_teacher is not None:
        cmd.extend(["--route-kl-teacher", str(job.route_kl_teacher)])
    if job.route_kl_teacher_ckpt is not None:
        cmd.extend(["--route-kl-teacher-ckpt", str(job.route_kl_teacher_ckpt)])
    if job.route_shift_weight is not None:
        cmd.extend(["--route-shift-weight", str(job.route_shift_weight)])
    if job.freeze_backbone_steps is not None:
        cmd.extend(["--freeze-backbone-steps", str(job.freeze_backbone_steps)])
    if job.stage1_steps is not None:
        cmd.extend(["--stage1-steps", str(job.stage1_steps)])
    if job.freeze_backbone_ce_weight is not None:
        cmd.extend(["--freeze-backbone-ce-weight", str(job.freeze_backbone_ce_weight)])
    if job.stage2_route_loss_mult is not None:
        cmd.extend(["--stage2-route-loss-mult", str(job.stage2_route_loss_mult)])
    if job.stage2_keep_self_kl:
        cmd.append("--stage2-keep-self-kl")
    if job.bridge_input is not None and str(job.bridge_input) != "acc":
        cmd.extend(["--bridge-input", str(job.bridge_input)])
    if job.bridge_lr is not None:
        cmd.extend(["--bridge-lr", str(job.bridge_lr)])
    if job.stage2_bridge_lr is not None:
        cmd.extend(["--stage2-bridge-lr", str(job.stage2_bridge_lr)])
    if job.stage2_scalars_lr is not None:
        cmd.extend(["--stage2-scalars-lr", str(job.stage2_scalars_lr)])
    if job.stage2_backbone_lr is not None:
        cmd.extend(["--stage2-backbone-lr", str(job.stage2_backbone_lr)])
    if job.init_backbone_from is not None:
        cmd.extend(["--init-backbone-from", str(job.init_backbone_from)])
    if job.dense_comp_warmup_steps is not None:
        cmd.extend(["--dense-comp-warmup-steps", str(job.dense_comp_warmup_steps)])
    if job.base_kd_weight is not None:
        cmd.extend(["--base-kd-weight", str(job.base_kd_weight)])
    if job.disable_t3_mix is True:
        cmd.append("--disable-t3-mix")
    elif job.disable_t3_mix is False:
        cmd.append("--no-disable-t3-mix")
    if job.unfreeze_merge_bias:
        cmd.append("--unfreeze-merge-bias")
        if job.merge_bias_lr is not None:
            cmd.extend(["--merge-bias-lr", str(job.merge_bias_lr)])
    return cmd


def build_eval_command(
    *,
    checkpoint: str,
    out_dir: Path,
    gpus: Sequence[int],
    data_dir: Path,
    model_id: str,
    seed: int,
    benchmarks: str = "all",
    max_items: int | None = None,
    skip_closed_book: bool = False,
    long_batch_size: int = 4,
    short_batch_size: int = 16,
    ifeval_max_new_tokens: int = 512,
    eval_suite: str = "p20",
    eval_budget: int | None = None,
    secondary_budget: str | int | None = None,
    guardrails_file: str | None = None,
) -> list[str]:
    """Build exact multi-GPU command for `scripts/eval_p20_pilot.py`."""
    eval_script = str(_REPO_ROOT / "scripts" / "eval_p20_pilot.py")
    cmd = [
        PY_BIN,
        eval_script,
        "--checkpoint", checkpoint,
        "--data_dir", str(data_dir),
        "--out_dir", str(out_dir),
        "--benchmarks", benchmarks,
        "--eval_suite", str(eval_suite),
        "--gpus", ",".join(str(g) for g in gpus),
        "--seed", str(seed),
        "--base_model_id", model_id,
        "--long_batch_size", str(long_batch_size),
        "--short_batch_size", str(short_batch_size),
        "--ifeval_max_new_tokens", str(ifeval_max_new_tokens),
    ]
    if eval_budget is not None:
        cmd.extend(["--eval_budget", str(eval_budget)])
    if secondary_budget is not None:
        cmd.extend(["--secondary_budget", str(secondary_budget)])
    if guardrails_file is not None:
        cmd.extend(["--guardrails_file", str(guardrails_file)])
    if max_items is not None:
        cmd.extend(["--max_items", str(max_items)])
    if skip_closed_book:
        cmd.append("--skip_closed_book")
    return cmd


def _run_logged_subprocess(
    cmd: list[str],
    *,
    env: dict[str, str],
    log_path: Path,
    dry_run: bool,
    continue_on_error: bool = False,
) -> dict[str, Any]:
    """Execute one subprocess writing merged stdout/stderr to `log_path`, or log dry-run plan."""
    t0 = time.monotonic()
    cmd_str = " ".join(cmd)
    if dry_run:
        print(f"[DRY-RUN] CUDA_VISIBLE_DEVICES={env.get('CUDA_VISIBLE_DEVICES', '')} {cmd_str}")
        return {"command": cmd_str, "status": "dry_run", "returncode": 0, "wall_time_sec": 0.0, "log": str(log_path)}

    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[LAUNCH] CUDA_VISIBLE_DEVICES={env.get('CUDA_VISIBLE_DEVICES', '')} {cmd_str}")
    with log_path.open("wb") as log_f:
        proc = subprocess.Popen(cmd, cwd=str(_REPO_ROOT), env=env, stdout=log_f, stderr=subprocess.STDOUT)
        rc = proc.wait()
    wall = round(time.monotonic() - t0, 3)
    if rc != 0:
        msg = f"Command failed (rc={rc}) after {wall:.1f}s. See log: {log_path}"
        if continue_on_error:
            print(f"[ERROR-CONTINUE] {msg}")
            return {
                "command": cmd_str,
                "status": "failed",
                "returncode": rc,
                "error": msg,
                "wall_time_sec": wall,
                "log": str(log_path),
            }
        raise RuntimeError(f"{msg}\nCmd: {cmd_str}")
    print(f"[DONE] ({wall:.1f}s) -> {log_path}")
    return {"command": cmd_str, "status": "ok", "returncode": rc, "wall_time_sec": wall, "log": str(log_path)}


# ==============================================================================
# v4.0 Statistical & Gate Decision Engine (Opus §4.1–§4.3 / Track 1 #84)
# ==============================================================================

V4_NOISE_FLOOR_MDE = 0.040  # >= 4.0 pp empirical same-seed replicate noise floor
V4_MIN_SEEDS_FOR_GATE = 3
V4_MIN_SEEDS_FOR_LOCK = 3
V4_GUARDRAIL_CATASTROPHIC_DROP = 0.100  # >= 10 pp collapse triggers safety rejection even at 1 seed
V4_IFEVAL_FULL_MIN_ITEMS = 541  # Full IFEval benchmark size (Opus §4.2 M2 release gate)
V4_IFEVAL_MAX_DROP = 0.025  # Strict non-inferiority threshold: delta_ifeval > -2.5 pp


def compute_roc_auroc(labels: Sequence[int], scores: Sequence[float]) -> dict[str, Any]:
    """Exact tie-safe Mann-Whitney U ROC-AUROC for binary `labels` vs continuous `scores`."""
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    if y.ndim != 1 or s.ndim != 1 or y.size != s.size or y.size == 0:
        return {"available": False, "n_total": int(y.size), "n_pos": 0, "n_neg": 0, "auroc": None}
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return {"available": False, "n_total": int(y.size), "n_pos": n_pos, "n_neg": n_neg, "auroc": None}
    ranks = scipy_stats.rankdata(s, method="average")
    u_stat = float(ranks[y == 1].sum()) - (n_pos * (n_pos + 1)) / 2.0
    auroc = u_stat / float(n_pos * n_neg)
    return {
        "available": True,
        "n_total": int(y.size),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "auroc": round(float(auroc), 6),
    }


def evaluate_conditional_omega_auroc(
    loop_runs: Sequence[dict[str, Any]],
    *,
    threshold: float = 0.70,
    min_seeds: int = 1,
    primary_bench: str | None = None,
) -> dict[str, Any]:
    """Criterion 1 (v4.0 / P1-7 hardened): Conditional `omega` AUROC (`S_2` hits new gold hop vs not, `>= 0.70`).

    - Routes strictly by `primary_bench` (`musique_16k` vs `vt_final`, filtering `benchmark == 'vt_final'` when present).
    - Restricts primary AUROC to rescuable rows (`s1_rec < 1.0`) whenever `s1_rec`/`rescuable` metadata is present
      (retaining `all_rows_*` diagnostics for transparency).
    - Gates STRICTLY on `layer_stratified_mean_auroc` whenever per-layer metadata is present (eliminating the
      `max(pooled, layer_strat)` Simpson's Paradox loophole where noise layers at 0.50 AUROC could pass via pooled!).
    """
    per_seed: list[dict[str, Any]] = []
    pooled_labels: list[int] = []
    pooled_scores: list[float] = []
    pooled_by_layer: dict[int, list[tuple[int, float]]] = collections.defaultdict(list)
    all_rows_labels: list[int] = []
    all_rows_scores: list[float] = []
    all_rows_by_layer: dict[int, list[tuple[int, float]]] = collections.defaultdict(list)
    any_rescuable_filtered = False

    def _rec_is_rescuable(rec: dict[str, Any]) -> bool:
        if "rescuable" in rec and rec["rescuable"] is not None:
            return bool(rec["rescuable"])
        if "s1_rec" in rec and rec["s1_rec"] is not None:
            return float(rec["s1_rec"]) < 1.0 - 1e-9
        return True

    def _rec_lbl_score(rec: dict[str, Any]) -> tuple[int, float]:
        lbl = int(bool(rec.get("s2_hits_new_gold_hop", rec.get("label", 0))))
        if "one_minus_omega" in rec:
            sc = float(rec["one_minus_omega"])
        elif "omega" in rec:
            sc = 1.0 - float(rec["omega"])
        else:
            sc = float(rec.get("score", 0.0))
        return lbl, sc

    for run in loop_runs:
        seed_val = int(run.get("seed", 0))
        metrics = run.get("metrics", {})
        if primary_bench == "musique_16k":
            recs = (
                run.get("musique_conditional_omega_records")
                or metrics.get("musique_conditional_omega_records")
                or run.get("conditional_omega_records")
                or metrics.get("conditional_omega_records")
            )
            precomp = metrics.get("musique_16k_conditional_omega_auroc")
            if precomp is None:
                precomp = metrics.get("conditional_omega_auroc")
            precomp_sum = metrics.get("musique_16k_conditional_omega_summary") or metrics.get("conditional_omega_summary")
        else:
            recs = (
                run.get("conditional_omega_records")
                or metrics.get("conditional_omega_records")
                or run.get("musique_conditional_omega_records")
                or metrics.get("musique_conditional_omega_records")
            )
            precomp = metrics.get("conditional_omega_auroc")
            if precomp is None:
                precomp = metrics.get("musique_16k_conditional_omega_auroc")
            precomp_sum = metrics.get("conditional_omega_summary") or metrics.get("musique_16k_conditional_omega_summary")
        if precomp is None and isinstance(precomp_sum, dict) and precomp_sum.get("auroc") is not None:
            precomp = precomp_sum["auroc"]

        if recs:
            # P1-7: for vt_final (or default when benchmark tags exist), isolate benchmark == 'vt_final'
            if primary_bench != "musique_16k":
                vt_fin_recs = [r for r in recs if r.get("benchmark") == "vt_final"]
                if vt_fin_recs:
                    recs = vt_fin_recs

            # Always accumulate all-rows diagnostic before rescuable filtering
            for rec in recs:
                lbl_a, sc_a = _rec_lbl_score(rec)
                all_rows_labels.append(lbl_a)
                all_rows_scores.append(sc_a)
                if "layer_idx" in rec and rec["layer_idx"] is not None:
                    all_rows_by_layer[int(rec["layer_idx"])].append((lbl_a, sc_a))

            has_rescuable_meta = any(("s1_rec" in rec) or ("rescuable" in rec) for rec in recs)
            if has_rescuable_meta:
                any_rescuable_filtered = True
                active_recs = [rec for rec in recs if _rec_is_rescuable(rec)]
            else:
                active_recs = list(recs)

            lbls: list[int] = []
            scs: list[float] = []
            seed_by_layer: dict[int, list[tuple[int, float]]] = collections.defaultdict(list)
            for rec in active_recs:
                lbl, sc = _rec_lbl_score(rec)
                lbls.append(lbl)
                scs.append(sc)
                if "layer_idx" in rec and rec["layer_idx"] is not None:
                    lid = int(rec["layer_idx"])
                    seed_by_layer[lid].append((lbl, sc))
                    pooled_by_layer[lid].append((lbl, sc))
            res = compute_roc_auroc(lbls, scs)
            seed_per_layer: dict[str, dict[str, Any]] = {}
            seed_layer_aurocs: list[float] = []
            for lid in sorted(seed_by_layer):
                pairs = seed_by_layer[lid]
                yl = [p[0] for p in pairs]
                sl = [p[1] for p in pairs]
                lres = compute_roc_auroc(yl, sl)
                pos_s = [p[1] for p in pairs if p[0] == 1]
                neg_s = [p[1] for p in pairs if p[0] == 0]
                if lres["available"]:
                    seed_layer_aurocs.append(float(lres["auroc"]))
                seed_per_layer[str(lid)] = {
                    "auroc": lres["auroc"],
                    "n_pos": len(pos_s),
                    "n_neg": len(neg_s),
                    "mean_hit_1m_omega": round(float(np.mean(pos_s)), 6) if pos_s else None,
                    "mean_miss_1m_omega": round(float(np.mean(neg_s)), 6) if neg_s else None,
                }
            if res["available"]:
                pooled_labels.extend(lbls)
                pooled_scores.extend(scs)
                seed_strat = round(float(np.mean(seed_layer_aurocs)), 6) if seed_layer_aurocs else None
                # P1-7: strictly gate on layer_stratified_mean when layer metadata exists (NEVER max(pooled, strat)!)
                seed_gate_val = seed_strat if seed_strat is not None else float(res["auroc"])
                seed_entry: dict[str, Any] = {
                    "seed": seed_val,
                    "passes": seed_gate_val >= threshold,
                    "n_total_all_rows": len(recs),
                    "rescuable_filter_applied": has_rescuable_meta,
                    **res,
                }
                if seed_per_layer:
                    seed_entry["per_layer_auroc"] = seed_per_layer
                    seed_entry["layer_stratified_mean_auroc"] = seed_strat
                per_seed.append(seed_entry)
        elif precomp is not None:
            val = float(precomp)
            seed_strat_p = (
                float(precomp_sum["layer_stratified_mean_auroc"])
                if isinstance(precomp_sum, dict) and precomp_sum.get("layer_stratified_mean_auroc") is not None
                else None
            )
            seed_gate_p = seed_strat_p if seed_strat_p is not None else val
            seed_entry = {
                "seed": seed_val,
                "available": True,
                "auroc": round(val, 6),
                "passes": seed_gate_p >= threshold,
            }
            if isinstance(precomp_sum, dict):
                if precomp_sum.get("per_layer_auroc"):
                    seed_entry["per_layer_auroc"] = precomp_sum["per_layer_auroc"]
                if seed_strat_p is not None:
                    seed_entry["layer_stratified_mean_auroc"] = round(seed_strat_p, 6)
            per_seed.append(seed_entry)

    if not per_seed:
        return {
            "available": False,
            "have_required_seeds": False,
            "passes": False,
            "status": "pending_eval_data",
            "threshold": threshold,
            "n_seeds": 0,
            "min_seeds": int(min_seeds),
            "primary_bench": primary_bench,
            "rescuable_filter_applied": any_rescuable_filtered,
            "gate_metric_used": "layer_stratified_mean_auroc",
            "rule": (
                f"Conditional omega layer-stratified mean AUROC (rescuable s1_rec < 1.0, "
                f"1 - omega predicting S_2 new-gold-hop hit) >= {threshold:.2f} (>= {min_seeds} seeds)"
            ),
            "mean_seed_auroc": None,
            "pooled_auroc": None,
            "layer_stratified_mean_auroc": None,
            "effective_gate_auroc": None,
            "all_rows_pooled_auroc": None,
            "all_rows_layer_stratified_mean_auroc": None,
            "per_layer_auroc": {},
            "per_seed": [],
        }

    n_seeds = len(per_seed)
    have_required_seeds = n_seeds >= int(min_seeds)
    mean_auroc = float(np.mean([float(x["auroc"]) for x in per_seed]))
    pooled = compute_roc_auroc(pooled_labels, pooled_scores) if pooled_labels else {"available": False, "auroc": None}

    per_layer_auroc: dict[str, dict[str, Any]] = {}
    valid_layer_aurocs: list[float] = []
    for lid in sorted(pooled_by_layer):
        pairs = pooled_by_layer[lid]
        yl = [p[0] for p in pairs]
        sl = [p[1] for p in pairs]
        lres = compute_roc_auroc(yl, sl)
        pos_s = [p[1] for p in pairs if p[0] == 1]
        neg_s = [p[1] for p in pairs if p[0] == 0]
        if lres["available"]:
            valid_layer_aurocs.append(float(lres["auroc"]))
        per_layer_auroc[str(lid)] = {
            "auroc": lres["auroc"],
            "n_pos": len(pos_s),
            "n_neg": len(neg_s),
            "mean_hit_1m_omega": round(float(np.mean(pos_s)), 6) if pos_s else None,
            "mean_miss_1m_omega": round(float(np.mean(neg_s)), 6) if neg_s else None,
        }
    seed_strats = [
        float(x["layer_stratified_mean_auroc"])
        for x in per_seed
        if x.get("layer_stratified_mean_auroc") is not None
    ]
    if valid_layer_aurocs:
        layer_strat_mean: float | None = round(float(np.mean(valid_layer_aurocs)), 6)
    else:
        layer_strat_mean = round(float(np.mean(seed_strats)), 6) if seed_strats else None

    # Diagnostics on all rows (before rescuable s1_rec < 1.0 filter)
    all_rows_pooled_res = (
        compute_roc_auroc(all_rows_labels, all_rows_scores) if all_rows_labels else {"available": False, "auroc": None}
    )
    all_rows_layer_aurocs: list[float] = []
    for lid in sorted(all_rows_by_layer):
        pairs_a = all_rows_by_layer[lid]
        lres_a = compute_roc_auroc([p[0] for p in pairs_a], [p[1] for p in pairs_a])
        if lres_a["available"]:
            all_rows_layer_aurocs.append(float(lres_a["auroc"]))
    all_rows_layer_strat = round(float(np.mean(all_rows_layer_aurocs)), 6) if all_rows_layer_aurocs else None

    # P1-7: strictly gate on layer_stratified_mean_auroc when layer metadata is present (NO max(pooled, strat)!)
    eff_auroc = float(pooled["auroc"]) if pooled["available"] else mean_auroc
    if layer_strat_mean is not None:
        eff_gate_auroc = layer_strat_mean
        mean_gate_auroc = float(np.mean(seed_strats)) if seed_strats else layer_strat_mean
        gate_metric_used = "layer_stratified_mean_auroc"
    else:
        eff_gate_auroc = eff_auroc
        mean_gate_auroc = mean_auroc
        gate_metric_used = "pooled_auroc_no_layer_metadata"
    passes = have_required_seeds and (mean_gate_auroc >= threshold) and (eff_gate_auroc >= threshold)
    status = "evaluated" if have_required_seeds else "insufficient_seeds"
    return {
        "available": True,
        "have_required_seeds": have_required_seeds,
        "passes": passes,
        "status": status,
        "threshold": threshold,
        "n_seeds": n_seeds,
        "min_seeds": int(min_seeds),
        "primary_bench": primary_bench,
        "rescuable_filter_applied": any_rescuable_filtered,
        "gate_metric_used": gate_metric_used,
        "rule": (
            f"Conditional omega layer-stratified mean AUROC (rescuable s1_rec < 1.0) >= {threshold:.2f} "
            f"(>= {min_seeds} seeds; pooled fallback only if no layer metadata)"
        ),
        "mean_seed_auroc": round(mean_auroc, 6),
        "pooled_auroc": pooled["auroc"],
        "layer_stratified_mean_auroc": layer_strat_mean,
        "effective_gate_auroc": round(eff_gate_auroc, 6),
        "all_rows_pooled_auroc": all_rows_pooled_res["auroc"],
        "all_rows_layer_stratified_mean_auroc": all_rows_layer_strat,
        "per_layer_auroc": per_layer_auroc,
        "per_seed": per_seed,
    }


def evaluate_ifeval_noninferiority(
    loop_runs: Sequence[dict[str, Any]],
    *,
    base_ifeval_strict: float | None = None,
    base_ifeval_n_total: int | None = None,
    base_ifeval_dense_strict: float | None = None,
    base_ifeval_dense_n_total: int | None = None,
    base_ifeval_sparse_strict: float | None = None,
    base_ifeval_sparse_n_total: int | None = None,
    base_runs: Sequence[dict[str, Any]] = (),
    max_drop: float = V4_IFEVAL_MAX_DROP,
    min_items: int = V4_IFEVAL_FULL_MIN_ITEMS,
    min_seeds: int = V4_MIN_SEEDS_FOR_GATE,
    require_full_541: bool = True,
) -> dict[str, Any]:
    """Criterion 2c (v4.0 / P0-1 + P1-10 hardened): Full-IFEval non-inferiority vs base (`delta > -2.5 pp`, `n >= 541`, `>= 3` seeds).

    - P0-1: Prefers matched `guardrails_dense.ifeval` (all arms including base evaluated in `mode='dense', T=1`)
      whenever available on BOTH base and loop runs, eliminating dense-vs-sparse asymmetry; falls back cleanly to
      `guardrails.ifeval` on legacy evals and reports matched `sparse_ifeval_diagnostic` & `loop_off_ifeval_diagnostic`.
    - P1-10: NEVER bypasses `n_total >= 541` when `base_ifeval_n_total` is `None` (`require_full_541=True`).
    - Always compares against the unfinetuned base model, NEVER falling back silently to another fine-tuned arm.
    """
    def _extract_run_ife_list(runs: Sequence[dict[str, Any]], gkey: str) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for run in runs:
            ife = run.get("metrics", {}).get(gkey, {}).get("ifeval")
            if isinstance(ife, dict) and ife.get("prompt_level_strict_acc") is not None:
                acc = float(ife["prompt_level_strict_acc"])
                n_tot = int(ife["n_total"]) if ife.get("n_total") is not None else None
                out.append(
                    {
                        "seed": int(run.get("seed", 0)),
                        "prompt_level_strict_acc": round(acc, 6),
                        "n_total": n_tot,
                        "is_full_541": (n_tot is not None and n_tot >= int(min_items)),
                    }
                )
        return out

    def _extract_base_ref(
        explicit_strict: float | None,
        explicit_n: int | None,
        gkey: str,
        explicit_tag: str,
        runs_tag: str,
    ) -> tuple[float | None, int | None, str]:
        if explicit_strict is not None:
            return float(explicit_strict), (int(explicit_n) if explicit_n is not None else None), explicit_tag
        if base_runs:
            b_dicts = [
                ife
                for r in base_runs
                if isinstance((ife := r.get("metrics", {}).get(gkey, {}).get("ifeval")), dict)
                and ife.get("prompt_level_strict_acc") is not None
            ]
            if b_dicts:
                score = float(np.mean([float(d["prompt_level_strict_acc"]) for d in b_dicts]))
                b_ns = [int(d["n_total"]) for d in b_dicts if d.get("n_total") is not None]
                n_val = min(b_ns) if len(b_ns) == len(b_dicts) else 0
                return score, n_val, runs_tag
        return None, None, "missing"

    # Check matched dense protocol (P0-1) first
    dense_ref_score, dense_ref_n, dense_ref_src = _extract_base_ref(
        base_ifeval_dense_strict,
        base_ifeval_dense_n_total,
        "guardrails_dense",
        "explicit_base_ifeval_dense",
        "arm_runs_base_dense",
    )
    leg_ref_score, leg_ref_n, leg_ref_src = _extract_base_ref(
        base_ifeval_strict,
        base_ifeval_n_total,
        "guardrails",
        "explicit_base_ifeval",
        "arm_runs_base",
    )
    loop_dense = _extract_run_ife_list(loop_runs, "guardrails_dense")
    loop_legacy = _extract_run_ife_list(loop_runs, "guardrails")
    loop_sparse = _extract_run_ife_list(loop_runs, "guardrails_sparse")
    loop_off_ife = _extract_run_ife_list(loop_runs, "guardrails_loop_off")

    # Note: for base_eval, legacy `guardrails` IS dense; so if loop has `guardrails_dense` on all guardrail-bearing
    # runs and base has either `guardrails_dense` or explicit/base `guardrails`, matched dense protocol applies!
    use_matched_dense = bool(loop_dense) and (len(loop_dense) >= len(loop_legacy)) and (
        dense_ref_score is not None or leg_ref_score is not None
    )
    if use_matched_dense:
        protocol = "matched_dense"
        if dense_ref_score is not None:
            ref_score, ref_n, ref_source = dense_ref_score, dense_ref_n, dense_ref_src
        else:
            ref_score, ref_n, ref_source = leg_ref_score, leg_ref_n, leg_ref_src
        per_seed = loop_dense
    else:
        protocol = "legacy_guardrails"
        ref_score, ref_n, ref_source = leg_ref_score, leg_ref_n, leg_ref_src
        per_seed = loop_legacy

    # Optional matched sparse diagnostic (comparing loop sparse vs base sparse when available)
    sp_ref_score, sp_ref_n, sp_ref_src = _extract_base_ref(
        base_ifeval_sparse_strict,
        base_ifeval_sparse_n_total,
        "guardrails_sparse",
        "explicit_base_ifeval_sparse",
        "arm_runs_base_sparse",
    )
    sparse_diag: dict[str, Any] | None = None
    eff_loop_sparse = loop_sparse if loop_sparse else (loop_legacy if use_matched_dense else [])
    if eff_loop_sparse:
        sp_loop_mean = float(np.mean([float(x["prompt_level_strict_acc"]) for x in eff_loop_sparse]))
        sparse_diag = {
            "base_sparse_ifeval_strict": round(sp_ref_score, 6) if sp_ref_score is not None else None,
            "base_sparse_n_total": sp_ref_n,
            "base_sparse_source": sp_ref_src,
            "loop_sparse_mean_ifeval_strict": round(sp_loop_mean, 6),
            "delta_sparse_vs_base_sparse": (
                round(sp_loop_mean - sp_ref_score, 6) if sp_ref_score is not None else None
            ),
            "n_seeds": len(eff_loop_sparse),
        }
    loop_off_diag: dict[str, Any] | None = None
    if loop_off_ife:
        lo_mean = float(np.mean([float(x["prompt_level_strict_acc"]) for x in loop_off_ife]))
        loop_off_diag = {
            "loop_off_mean_ifeval_strict": round(lo_mean, 6),
            "delta_loop_minus_loop_off": (
                round(float(np.mean([float(x["prompt_level_strict_acc"]) for x in eff_loop_sparse])) - lo_mean, 6)
                if eff_loop_sparse
                else None
            ),
            "n_seeds": len(loop_off_ife),
        }

    n_seeds = len(per_seed)
    have_required_seeds = n_seeds >= int(min_seeds)
    loop_mean = float(np.mean([float(x["prompt_level_strict_acc"]) for x in per_seed])) if per_seed else None
    loop_n_vals = [int(x["n_total"]) for x in per_seed if x["n_total"] is not None]
    loop_min_n_total = min(loop_n_vals) if (loop_n_vals and len(loop_n_vals) == len(per_seed)) else (0 if per_seed else None)
    loop_all_full_541 = bool(per_seed) and all(bool(x["is_full_541"]) for x in per_seed)
    # P1-10: NEVER allow `base_ifeval_n_total=None` to bypass full-541 verification!
    base_is_full_541 = (ref_n is not None) and (ref_n >= int(min_items))
    is_full_ifeval_541 = loop_all_full_541 and base_is_full_541

    available = (loop_mean is not None) and (ref_score is not None)
    delta = (loop_mean - ref_score) if (loop_mean is not None and ref_score is not None) else None
    catastrophic_drop = (delta is not None) and (round(delta, 9) <= -float(V4_GUARDRAIL_CATASTROPHIC_DROP))
    size_ok = is_full_ifeval_541 if require_full_541 else True
    ready = available and have_required_seeds and size_ok
    non_inferior = (delta is not None) and (round(delta, 9) > -float(max_drop))
    passes = ready and non_inferior

    if ref_score is None:
        status = "missing_base_ifeval_reference"
    elif not per_seed:
        status = "missing_loop_ifeval"
    elif catastrophic_drop:
        status = "catastrophic_guardrail_drop"
    elif not have_required_seeds:
        status = "insufficient_seeds"
    elif require_full_541 and not is_full_ifeval_541:
        status = "insufficient_ifeval_items"
    elif passes:
        status = "passed"
    else:
        status = "failed_guardrail_drop"

    out_d: dict[str, Any] = {
        "available": available,
        "ready": ready,
        "have_required_seeds": have_required_seeds,
        "is_full_ifeval_541": is_full_ifeval_541,
        "require_full_ifeval": bool(require_full_541),
        "passes": passes,
        "catastrophic_drop": catastrophic_drop,
        "status": status,
        "protocol": protocol,
        "reference_source": ref_source,
        "base_ifeval_strict": round(ref_score, 6) if ref_score is not None else None,
        "base_n_total": ref_n,
        "loop_mean_ifeval_strict": round(loop_mean, 6) if loop_mean is not None else None,
        "loop_min_n_total": loop_min_n_total,
        "delta_vs_base": round(delta, 6) if delta is not None else None,
        "max_drop": float(max_drop),
        "min_items": int(min_items),
        "n_seeds": n_seeds,
        "min_seeds": int(min_seeds),
        "rule": (
            f"Full-IFEval prompt-level strict delta vs base > -{max_drop*100:.1f} pp "
            f"(>= {min_seeds} seeds, n_total >= {min_items if require_full_541 else 1}; protocol={protocol})"
        ),
        "per_seed": per_seed,
    }
    if sparse_diag is not None:
        out_d["sparse_ifeval_diagnostic"] = sparse_diag
    if loop_off_diag is not None:
        out_d["loop_off_ifeval_diagnostic"] = loop_off_diag
    return out_d


def run_level_welch_test(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    *,
    paired: bool = False,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Run-level statistical test treating each independent training run (seed) as 1 sample.

    - `paired=True`: paired one-sample t-test on per-seed deltas `a_s - b_s` (for same-weights loop-off `Delta(i-iii)`).
    - `paired=False`: two-sample Welch's t-test across independent training runs (for cross-arm & lock tests).
    """
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    na, nb = int(a.size), int(b.size)
    if na == 0 or nb == 0:
        return {"available": False, "n_runs_a": na, "n_runs_b": nb, "paired": paired}

    mean_a = float(a.mean())
    mean_b = float(b.mean())
    delta = mean_a - mean_b

    if paired:
        if na != nb or na < 2:
            return {
                "available": False,
                "n_runs_a": na,
                "n_runs_b": nb,
                "paired": True,
                "mean_a": round(mean_a, 6),
                "mean_b": round(mean_b, 6),
                "delta": round(delta, 6),
            }
        diffs = a - b
        sd = float(diffs.std(ddof=1))
        se = sd / math.sqrt(na)
        df = float(na - 1)
    else:
        if na < 2 or nb < 2:
            return {
                "available": False,
                "n_runs_a": na,
                "n_runs_b": nb,
                "paired": False,
                "mean_a": round(mean_a, 6),
                "mean_b": round(mean_b, 6),
                "delta": round(delta, 6),
            }
        va = float(a.var(ddof=1))
        vb = float(b.var(ddof=1))
        se2 = va / na + vb / nb
        se = math.sqrt(max(0.0, se2))
        denom_df = ((va / na) ** 2) / (na - 1) + ((vb / nb) ** 2) / (nb - 1)
        df = (se2**2) / denom_df if denom_df > 0.0 else float(na + nb - 2)

    if se <= 1e-15:
        if abs(delta) <= 1e-15:
            t_stat, p_one, p_two = 0.0, 0.5, 1.0
        elif delta > 0.0:
            t_stat, p_one, p_two = float("inf"), 0.0, 0.0
        else:
            t_stat, p_one, p_two = float("-inf"), 1.0, 0.0
        ci_low, ci_high = delta, delta
    else:
        t_stat = delta / se
        p_one = float(scipy_stats.t.sf(t_stat, df))
        p_two = float(2.0 * scipy_stats.t.sf(abs(t_stat), df))
        t_crit = float(scipy_stats.t.ppf(1.0 - alpha / 2.0, df))
        ci_low = delta - t_crit * se
        ci_high = delta + t_crit * se

    return {
        "available": True,
        "paired": paired,
        "n_runs_a": na,
        "n_runs_b": nb,
        "mean_a": round(mean_a, 6),
        "mean_b": round(mean_b, 6),
        "delta": round(delta, 6),
        "se": round(se, 6),
        "df": round(df, 4),
        "t_stat": round(t_stat, 5) if math.isfinite(t_stat) else str(t_stat),
        "ci_low": round(ci_low, 6),
        "ci_high": round(ci_high, 6),
        "mde_80": round(2.8 * se, 6),
        "p_value_one_sided_gt": round(p_one, 6),
        "p_value_two_sided": round(p_two, 6),
    }


def hierarchical_seed_item_bootstrap(
    runs_a: Sequence[dict[str, Any]],
    runs_b: Sequence[dict[str, Any]],
    *,
    preds_key_a: str = "vt_preds",
    preds_key_b: str | None = None,
    score_key: str = "correct",
    filter_fn: Callable[[dict[str, Any]], bool] | None = None,
    cluster_key: str = "cluster_id",
    n_resamples: int = 4000,
    seed: int = 0,
    alpha: float = 0.05,
    paired_runs: bool = False,
) -> dict[str, Any]:
    """Two-level hierarchical bootstrap resampling BOTH training runs (seeds) AND document clusters."""
    kb = preds_key_a if preds_key_b is None else preds_key_b
    valid_runs_a = [run for run in runs_a if run.get(preds_key_a)]
    valid_runs_b = [run for run in runs_b if run.get(kb)]
    maps_a = [
        {str(r["row_id"]): float(r[score_key]) for r in run.get(preds_key_a, []) if (filter_fn is None or filter_fn(r))}
        for run in valid_runs_a
    ]
    maps_b = [
        {str(r["row_id"]): float(r[score_key]) for r in run.get(kb, []) if (filter_fn is None or filter_fn(r))}
        for run in valid_runs_b
    ]
    if not maps_a or not maps_b:
        return {"available": False, "n_runs_a": len(maps_a), "n_runs_b": len(maps_b)}
    if paired_runs and len(maps_a) != len(maps_b):
        return {"available": False, "n_runs_a": len(maps_a), "n_runs_b": len(maps_b)}

    common_ids = sorted(set.intersection(*(set(m) for m in maps_a + maps_b)))
    if not common_ids:
        return {"available": False, "n_runs_a": len(maps_a), "n_runs_b": len(maps_b), "n_items": 0}

    # P1-10: build cid_lookup from valid_runs_a (never blindly runs_a[0] which could be empty!)
    cid_lookup: dict[str, str] = {}
    for run in valid_runs_a:
        for r in run.get(preds_key_a, []):
            rid = str(r["row_id"])
            if rid not in cid_lookup:
                cv = r.get(cluster_key)
                if cv is None and cluster_key == "cluster_id":
                    cv = r.get("musique_dev_id")
                cid_lookup[rid] = str(cv if cv is not None else rid)
    c_map: dict[str, list[int]] = collections.defaultdict(list)
    for idx, rid in enumerate(common_ids):
        c_map[cid_lookup.get(rid, rid)].append(idx)
    c_keys = sorted(c_map.keys())
    n_clusters = len(c_keys)
    c_sizes = np.array([len(c_map[ck]) for ck in c_keys], dtype=np.float64)

    na, nb = len(maps_a), len(maps_b)
    mat_a = np.array([[m[rid] for rid in common_ids] for m in maps_a], dtype=np.float64)  # [na, N]
    mat_b = np.array([[m[rid] for rid in common_ids] for m in maps_b], dtype=np.float64)  # [nb, N]
    obs_mean_a = float(mat_a.mean())
    obs_mean_b = float(mat_b.mean())
    obs_delta = obs_mean_a - obs_mean_b

    # Pre-aggregate per-run cluster sums: [n_runs, n_clusters]
    csum_a = np.zeros((na, n_clusters), dtype=np.float64)
    csum_b = np.zeros((nb, n_clusters), dtype=np.float64)
    for ci, ck in enumerate(c_keys):
        idxs = c_map[ck]
        csum_a[:, ci] = mat_a[:, idxs].sum(axis=1)
        csum_b[:, ci] = mat_b[:, idxs].sum(axis=1)

    rng = np.random.default_rng(seed)
    boot_deltas = np.empty(n_resamples, dtype=np.float64)
    batch = 500
    for start in range(0, n_resamples, batch):
        cur = min(batch, n_resamples - start)
        c_draw = rng.integers(0, n_clusters, size=(cur, n_clusters))  # [cur, C]
        denom = c_sizes[c_draw].sum(axis=1)  # [cur]
        s_draw_a = rng.integers(0, na, size=(cur, na))  # [cur, na]
        s_draw_b = s_draw_a if paired_runs else rng.integers(0, nb, size=(cur, nb))
        # Mean cluster sum over resampled runs: [cur, C]
        avg_csum_a = csum_a[s_draw_a].mean(axis=1)  # [cur, C]
        avg_csum_b = csum_b[s_draw_b].mean(axis=1)  # [cur, C]
        row_idx = np.arange(cur)[:, None]
        num_a = avg_csum_a[row_idx, c_draw].sum(axis=1)
        num_b = avg_csum_b[row_idx, c_draw].sum(axis=1)
        boot_deltas[start : start + cur] = (num_a - num_b) / denom

    se = float(boot_deltas.std(ddof=1)) if n_resamples > 1 else 0.0
    ci_low = float(np.quantile(boot_deltas, alpha / 2.0))
    ci_high = float(np.quantile(boot_deltas, 1.0 - alpha / 2.0))
    p_one_gt = float((boot_deltas <= 0.0).mean())
    p_two = float((np.abs(boot_deltas - obs_delta) >= abs(obs_delta)).mean())
    return {
        "available": True,
        "paired_runs": paired_runs,
        "n_runs_a": na,
        "n_runs_b": nb,
        "n_items": len(common_ids),
        "n_clusters": n_clusters,
        "n_resamples": n_resamples,
        "mean_a": round(obs_mean_a, 6),
        "mean_b": round(obs_mean_b, 6),
        "delta": round(obs_delta, 6),
        "se": round(se, 6),
        "ci_low": round(ci_low, 6),
        "ci_high": round(ci_high, 6),
        "mde_80": round(2.8 * se, 6),
        "p_value_one_sided_gt": round(p_one_gt, 6),
        "p_value_two_sided": round(p_two, 6),
    }


def _extract_run_vt_slice_acc(
    run: dict[str, Any],
    *,
    preds_key: str = "vt_preds",
    min_hop: int = 5,
    max_hop: int = 8,
    metric_fallback_key: str | None = None,
) -> float | None:
    preds = run.get(preds_key)
    if preds:
        vals = [int(r["correct"]) for r in preds if min_hop <= int(r["hops"]) <= max_hop]
        if vals:
            return float(np.mean(vals))
    if metric_fallback_key and metric_fallback_key in run.get("metrics", {}):
        m = run["metrics"][metric_fallback_key]
        if isinstance(m, dict) and "acc_k_5_to_8" in m and min_hop == 5 and max_hop == 8:
            return float(m["acc_k_5_to_8"])
        if isinstance(m, dict) and "acc_k_ge_3" in m and min_hop == 3 and max_hop >= 8:
            return float(m["acc_k_ge_3"])
    return None


def _extract_guardrail_metrics(runs: Sequence[dict[str, Any]]) -> dict[str, float | None]:
    def _g_src(r: dict[str, Any]) -> dict[str, Any]:
        m = r.get("metrics", {})
        return m.get("guardrails_dense") or m.get("guardrails") or {}

    gsm = [float(_g_src(r)["gsm8k"]["acc"]) for r in runs if _g_src(r).get("gsm8k")]
    ife = [
        float(_g_src(r)["ifeval"]["prompt_level_strict_acc"])
        for r in runs
        if _g_src(r).get("ifeval")
    ]
    mus = [
        float(r["metrics"]["musique_16k"]["open_book_f1"])
        for r in runs
        if r.get("metrics", {}).get("musique_16k") and "open_book_f1" in r["metrics"]["musique_16k"]
    ]
    return {
        "gsm8k": float(np.mean(gsm)) if gsm else None,
        "ifeval": float(np.mean(ife)) if ife else None,
        "musique_f1": float(np.mean(mus)) if mus else None,
    }


def evaluate_component_lock_v4(
    main_runs: Sequence[dict[str, Any]],
    alt_runs: Sequence[dict[str, Any]],
    *,
    main_label: str,
    alt_label: str,
    equal_param_control: bool = False,
    allow_guardrail_safety_reject: bool = False,
    min_seeds: int = V4_MIN_SEEDS_FOR_LOCK,
    noise_floor_mde: float = V4_NOISE_FLOOR_MDE,
    n_resamples: int = 4000,
    seed: int = 0,
) -> dict[str, Any]:
    """Hardened v4.0 component lock evaluator (fixes Opus R6, R9, and Folded-R pathology).

    Rules:
      1. Primary benchmark is ALWAYS `vt_final` (`k >= 3`), NEVER `vt_in_template` (`vt_topo_ood`).
      2. Catastrophic guardrail collapse (`>= 10 pp` drop on IFEval/GSM8K/MuSiQue, e.g. `lr=1e-5`)
         may immediately reject `alt` for safety (`allow_guardrail_safety_reject=True`).
      3. Otherwise, requires `>= 3` independent seeds per arm + run-level Welch test (`p < 0.05`)
         + hierarchical seed×item bootstrap + MDE floor `>= 4.0 pp` before locking ANY component.
      4. An underperforming lower-param arm (e.g. `Folded-R` trailing `Free B_q`) can NEVER be locked
         via parsimony default; parsimony lock requires strict non-inferiority (`delta_main_minus_alt <= +1.0 pp`
         AND 95% CI upper bound `< noise_floor_mde` AND guardrails intact across `>= 3` seeds).
    """
    m_valid = [r for r in main_runs if r.get("vt_preds")]
    a_valid = [r for r in alt_runs if r.get("vt_preds")]
    if not m_valid or not a_valid:
        return {
            "status": "missing",
            "locked": False,
            "selected": "unlocked_missing_data",
            "benchmark_used": "vt_final",
            "n_seeds_main": len(m_valid),
            "n_seeds_alt": len(a_valid),
        }

    g_main = _extract_guardrail_metrics(m_valid)
    g_alt = _extract_guardrail_metrics(a_valid)
    guardrail_drops: dict[str, float] = {}
    for gk in ("gsm8k", "ifeval", "musique_f1"):
        if g_main[gk] is not None and g_alt[gk] is not None:
            guardrail_drops[gk] = round(float(g_alt[gk] - g_main[gk]), 6)
    catastrophic_drop = any(v <= -V4_GUARDRAIL_CATASTROPHIC_DROP for v in guardrail_drops.values())
    guardrail_ok = all(v >= -0.025 for v in guardrail_drops.values()) if guardrail_drops else True

    m_vals = [v for r in m_valid if (v := _extract_run_vt_slice_acc(r, preds_key="vt_preds", min_hop=3, max_hop=99)) is not None]
    a_vals = [v for r in a_valid if (v := _extract_run_vt_slice_acc(r, preds_key="vt_preds", min_hop=3, max_hop=99)) is not None]
    welch = run_level_welch_test(m_vals, a_vals, paired=False)
    hier = hierarchical_seed_item_bootstrap(
        m_valid,
        a_valid,
        preds_key_a="vt_preds",
        filter_fn=lambda r: int(r["hops"]) >= 3,
        n_resamples=n_resamples,
        seed=seed,
        paired_runs=False,
    )
    delta = round(float(np.mean(m_vals) - np.mean(a_vals)), 6)
    eff_mde = max(
        float(noise_floor_mde),
        float(hier.get("mde_80", 0.0) or 0.0),
        float(welch.get("mde_80", 0.0) or 0.0),
    )

    if allow_guardrail_safety_reject and catastrophic_drop:
        return {
            "status": "locked_guardrail_safety",
            "locked": True,
            "selected": main_label,
            "reason": (
                f"Guardrail safety rejection: {alt_label} suffered catastrophic drop "
                f"({guardrail_drops}) >= {V4_GUARDRAIL_CATASTROPHIC_DROP*100:.0f} pp -> lock {main_label}"
            ),
            "benchmark_used": "vt_final",
            "n_seeds_main": len(m_valid),
            "n_seeds_alt": len(a_valid),
            "delta_main_minus_alt": delta,
            "effective_mde": round(eff_mde, 6),
            "noise_floor_mde": noise_floor_mde,
            "guardrail_deltas_alt_minus_main": guardrail_drops,
            "run_level_welch": welch,
            "hierarchical_bootstrap": hier,
        }

    # Hard seed-count gate: NEVER lock on < 3 independent seeds per arm (revokes single-seed Flat-LSE/Folded-R locks!)
    if len(m_valid) < min_seeds or len(a_valid) < min_seeds:
        return {
            "status": "insufficient_seeds",
            "locked": False,
            "selected": "unlocked_need_3_seeds",
            "reason": (
                f"Unlocked (n_main={len(m_valid)}, n_alt={len(a_valid)} < min_seeds={min_seeds}); "
                f"v4.0 requires >= {min_seeds} seeds/arm + run-level test + MDE >= {noise_floor_mde*100:.1f} pp"
            ),
            "benchmark_used": "vt_final",
            "n_seeds_main": len(m_valid),
            "n_seeds_alt": len(a_valid),
            "delta_main_minus_alt": delta,
            "effective_mde": round(eff_mde, 6),
            "noise_floor_mde": noise_floor_mde,
            "guardrail_deltas_alt_minus_main": guardrail_drops,
            "run_level_welch": welch,
            "hierarchical_bootstrap": hier,
        }

    p_two = float(welch.get("p_value_two_sided", 1.0))
    p_one_gt = float(welch.get("p_value_one_sided_gt", 1.0))
    hier_ci_low = float(hier.get("ci_low", -1.0))
    hier_ci_high = float(hier.get("ci_high", 1.0))

    if equal_param_control:
        alt_wins = ((-delta) >= eff_mde) and (p_two < 0.05) and (hier_ci_high < 0.0) and guardrail_ok
        main_wins = (delta >= eff_mde) and (p_two < 0.05) and (hier_ci_low > 0.0)
        if alt_wins:
            status, locked, selected = "locked_alt", True, alt_label
            reason = f"{alt_label} beats {main_label} by {-delta:+.4f} >= eff_MDE {eff_mde:.4f} (Welch p={p_two:.4f}) -> lock {alt_label}"
        elif main_wins:
            status, locked, selected = "locked_main", True, main_label
            reason = f"{main_label} beats {alt_label} by {delta:+.4f} >= eff_MDE {eff_mde:.4f} (Welch p={p_two:.4f}) -> lock {main_label}"
        else:
            status, locked, selected = "unlocked_indistinguishable", False, f"retain_{main_label}_unlocked"
            reason = (
                f"Equal-param control indistinguishable within noise floor (delta={delta:+.4f}, "
                f"eff_MDE={eff_mde:.4f}, Welch p={p_two:.4f}) -> keep {main_label} unlocked"
            )
    else:
        # Higher-param `main` vs lower-param `alt`
        main_wins = (delta >= eff_mde) and (p_one_gt < 0.05) and (hier_ci_low > 0.0)
        # Parsimony lock for lower-param `alt` requires STRICT non-inferiority (never lock an underperforming arm!)
        alt_non_inferior = (delta <= 0.010) and (hier_ci_high < noise_floor_mde) and guardrail_ok
        if main_wins:
            status, locked, selected = "locked_main", True, main_label
            reason = f"{main_label} beats {alt_label} by {delta:+.4f} >= eff_MDE {eff_mde:.4f} (Welch p1={p_one_gt:.4f}) -> lock {main_label}"
        elif alt_non_inferior:
            status, locked, selected = "locked_alt_parsimony", True, alt_label
            reason = (
                f"Lower-param {alt_label} is strictly non-inferior (delta={delta:+.4f} <= +0.010, "
                f"CI_high={hier_ci_high:+.4f} < {noise_floor_mde:.3f}, guardrails ok) -> lock {alt_label}"
            )
        elif delta > 0.010:
            status, locked, selected = "unlocked_alt_underperforms", False, f"retain_{main_label}_alt_rejected"
            reason = (
                f"Lower-param {alt_label} trails {main_label} by {delta:+.4f} (> +0.010) -> "
                f"parsimony lock FORBIDDEN (retain {main_label} unlocked)"
            )
        else:
            status, locked, selected = "unlocked_need_more_evidence", False, f"retain_{main_label}_unlocked"
            reason = (
                f"Inconclusive (delta={delta:+.4f}, eff_MDE={eff_mde:.4f}, CI=[{hier_ci_low:+.4f}, {hier_ci_high:+.4f}], "
                f"guardrail_ok={guardrail_ok}) -> keep unlocked"
            )

    return {
        "status": status,
        "locked": locked,
        "selected": selected,
        "reason": reason,
        "benchmark_used": "vt_final",
        "equal_param_control": equal_param_control,
        "n_seeds_main": len(m_valid),
        "n_seeds_alt": len(a_valid),
        "delta_main_minus_alt": delta,
        "effective_mde": round(eff_mde, 6),
        "noise_floor_mde": noise_floor_mde,
        "guardrail_deltas_alt_minus_main": guardrail_drops,
        "run_level_welch": welch,
        "hierarchical_bootstrap": hier,
    }


def evaluate_gate_p20_decision(
    arm_runs: dict[str, list[dict[str, Any]]],
    *,
    n_resamples: int = 4000,
    seed: int = 0,
    mechanism_min_delta_k58: float = 0.030,
    coverage_min_delta: float = 0.050,
    recipe_min_delta_k58: float = 0.030,
    omega_auroc_threshold: float = 0.70,
    ifeval_max_drop: float = V4_IFEVAL_MAX_DROP,
    ifeval_min_items: int = V4_IFEVAL_FULL_MIN_ITEMS,
    base_ifeval_strict: float | None = None,
    base_ifeval_n_total: int | None = None,
    base_ifeval_dense_strict: float | None = None,
    base_ifeval_dense_n_total: int | None = None,
    base_ifeval_sparse_strict: float | None = None,
    base_ifeval_sparse_n_total: int | None = None,
    require_conditional_omega: bool = True,
    require_ifeval_noninferiority: bool = True,
    require_full_ifeval: bool = True,
    min_seeds: int = V4_MIN_SEEDS_FOR_GATE,
    noise_floor_mde: float = V4_NOISE_FLOOR_MDE,
    loop_arm: str | None = None,
) -> dict[str, Any]:
    """Evaluate the v4.0 Gate decision (`Opus §4.1–§4.3` / `#84`, tightened `#93/#94` & `#193`).

    - P1-11: Asserts unique `seed` per arm in `arm_runs` (prevents duplicate/colliding variants inflating `n_seeds`).
    - Criterion 1 (P1-7): Conditional `omega` layer-stratified mean AUROC on rescuable rows (`s1_rec < 1.0`,
      benchmark-isolated, threshold `>= 0.70`, `>= 3` seeds; NO `max(pooled, strat)` loophole).
    - Criterion 2a (P1-8/P1-9): Same-weights causal loop-off `Delta(i - iii) >= +3.0 pp` (run-level paired &
      hierarchical cluster bootstrap `p < 0.05`, `>= 3` seeds) AND single-layer all-hops gold coverage delta
      vs partition-identity `>= +5.0 pp` (legacy cross-layer union fallback only if single-layer keys absent).
    - Criterion 2b (P1-10): `Loop(i) - max(M2-a, M2-b)` `>= +3.0 pp` (BOTH run-level Welch `p < 0.05` AND
      hierarchical cluster bootstrap `p < 0.05`, `>= 3` seeds/arm; auto-selection prioritizes arms with `>= min_seeds`).
    - Criterion 2c (P0-1/P1-10): Full-541 IFEval prompt-level strict delta vs base `> -2.5 pp` (matched dense protocol
      when `guardrails_dense` is present, strict `n_total >= 541` with no `None` bypass; catastrophic `<= -10 pp`
      drops ALWAYS surfaced and block even at 1 seed).
    - Criterion 3: Hardened component locks (`>= 3` seeds/arm + run-level test + `>= 4.0 pp` MDE floor).
    """
    # P1-11: Strict unique-seed invariant per arm (prevents colliding variant folders from inflating n_seeds!)
    for arm_k, runs_list in arm_runs.items():
        seen_seeds: set[int] = set()
        for r in runs_list:
            sv = int(r.get("seed", 0))
            if sv in seen_seeds:
                raise ValueError(
                    f"Duplicate seed {sv} found in arm '{arm_k}' ({len(runs_list)} runs). "
                    "Separate distinct variants (e.g. M2-d vs M2-d_v2) or checkpoint steps before Gate evaluation."
                )
            seen_seeds.add(sv)

    # Auto-detect M2 / m2_natural suite arms (including variant names like M2-d_v2) vs legacy P2-0 suite arms
    is_m2 = any(k.startswith("M2-") for k in arm_runs)
    all_runs_flat = [r for rs in arm_runs.values() for r in rs]
    has_vt_preds = any(bool(r.get("vt_preds")) for r in all_runs_flat)
    has_mus_preds = any(bool(r.get("musique_preds")) for r in all_runs_flat)
    explicit_m2_natural = any(str(r.get("metrics", {}).get("eval_suite", "")) == "m2_natural" for r in all_runs_flat)
    is_m2_natural = bool(explicit_m2_natural or ((not has_vt_preds) and has_mus_preds))

    primary_bench = "musique_16k" if is_m2_natural else "vt_final"
    primary_slice = "open_book_f1" if is_m2_natural else "k_5_to_8"
    primary_preds_key = "musique_preds" if is_m2_natural else "vt_preds"
    primary_lo_key = "musique_loop_off_preds" if is_m2_natural else "vt_loop_off_preds"
    primary_score_key = "f1_open" if is_m2_natural else "correct"
    # P1-9: Always use connected-component `cluster_id` for MuSiQue (fallback to `musique_dev_id` if absent)
    primary_cluster_key = "cluster_id"
    primary_filter: Callable[[dict[str, Any]], bool] | None = (
        None if is_m2_natural else (lambda r: 5 <= int(r["hops"]) <= 8)
    )

    def _extract_run_primary_score(run: dict[str, Any], preds_key: str = primary_preds_key) -> float | None:
        if is_m2_natural:
            preds = run.get(preds_key)
            if preds:
                return float(np.mean([float(x["f1_open"]) for x in preds]))
            if preds_key == "musique_preds":
                m_mus = run.get("metrics", {}).get("musique_16k")
                if isinstance(m_mus, dict) and m_mus.get("open_book_f1") is not None:
                    return float(m_mus["open_book_f1"])
            return None
        return _extract_run_vt_slice_acc(run, preds_key=preds_key, min_hop=5, max_hop=8)

    def _with_musique_clusters(runs: list[dict[str, Any]], pkeys: tuple[str, ...]) -> list[dict[str, Any]]:
        if not is_m2_natural:
            return runs
        out_r: list[dict[str, Any]] = []
        for r in runs:
            nr = dict(r)
            for pk in pkeys:
                preds = nr.get(pk)
                if preds and any(not row.get("cluster_id") for row in preds):
                    nr[pk] = _ensure_musique_cluster_ids_on_preds([dict(row) for row in preds])
            out_r.append(nr)
        return out_r

    # Auto-select best loop arm (P1-10: prioritize arms meeting min_seeds; P1-11: include variants e.g. M2-d_v2)
    m2_loop_candidates = [k for k in sorted(arm_runs) if k.startswith(("M2-c", "M2-d"))]
    if loop_arm is not None:
        loop_arm_name = loop_arm
    elif is_m2 and m2_loop_candidates:
        best_l_key: tuple[int, float, int, int] | None = None
        loop_arm_name = m2_loop_candidates[0]
        for l_arm in m2_loop_candidates:
            l_scores = [v for r in arm_runs.get(l_arm, []) if (v := _extract_run_primary_score(r)) is not None]
            if not l_scores:
                continue
            meets_min = int(len(l_scores) >= int(min_seeds))
            mean_l = float(np.mean(l_scores))
            # Prefer meeting min_seeds, then highest mean (round 12dp), then more seeds, tie-break M2-c first
            pref_tie = 1 if l_arm == "M2-c" else 0
            cand_key = (meets_min, round(mean_l, 12), len(l_scores), pref_tie)
            if best_l_key is None or cand_key > best_l_key:
                best_l_key = cand_key
                loop_arm_name = l_arm
    else:
        loop_arm_name = "M2-c" if is_m2 else "P2-0a"
    loop_runs = _with_musique_clusters(
        sorted(arm_runs.get(loop_arm_name, []), key=lambda x: int(x.get("seed", 0))),
        (primary_preds_key, primary_lo_key),
    )

    # Select strongest baseline arm (P1-10: prioritize arms meeting min_seeds so 1-seed arm cannot hijack!)
    baseline_candidates = ("M2-a", "M2-b") if is_m2 else ("P2-0d",)
    baseline_arm_name = baseline_candidates[0]
    baseline_runs: list[dict[str, Any]] = []
    best_base_key: tuple[int, float, int] | None = None
    baseline_means_by_arm: dict[str, float | None] = {}
    for b_arm in baseline_candidates:
        b_list = sorted(arm_runs.get(b_arm, []), key=lambda x: int(x.get("seed", 0)))
        vals_p = [v for r in b_list if (v := _extract_run_primary_score(r, preds_key=primary_preds_key)) is not None]
        mean_v = float(np.mean(vals_p)) if vals_p else None
        baseline_means_by_arm[b_arm] = round(mean_v, 6) if mean_v is not None else None
        if vals_p and mean_v is not None:
            cand_b_key = (int(len(vals_p) >= int(min_seeds)), round(mean_v, 12), len(vals_p))
            if best_base_key is None or cand_b_key > best_base_key:
                best_base_key = cand_b_key
                baseline_arm_name = b_arm
                baseline_runs = b_list
    if not baseline_runs:
        for b_arm in baseline_candidates:
            if arm_runs.get(b_arm):
                baseline_arm_name = b_arm
                baseline_runs = sorted(arm_runs[b_arm], key=lambda x: int(x.get("seed", 0)))
                break
    baseline_runs = _with_musique_clusters(baseline_runs, (primary_preds_key,))

    # --- Criterion 1 (v4.0 / P1-7): Conditional omega AUROC ---
    crit1_omega = evaluate_conditional_omega_auroc(
        loop_runs,
        threshold=omega_auroc_threshold,
        min_seeds=min_seeds,
        primary_bench=primary_bench,
    )

    # --- Criterion 2c (v4.0 / P0-1 + P1-10): Full-541 IFEval Guardrail Non-Inferiority vs Base ---
    base_ref_runs = arm_runs.get("base") or arm_runs.get("base_eval") or []
    crit2c_ifeval = evaluate_ifeval_noninferiority(
        loop_runs,
        base_ifeval_strict=base_ifeval_strict,
        base_ifeval_n_total=base_ifeval_n_total,
        base_ifeval_dense_strict=base_ifeval_dense_strict,
        base_ifeval_dense_n_total=base_ifeval_dense_n_total,
        base_ifeval_sparse_strict=base_ifeval_sparse_strict,
        base_ifeval_sparse_n_total=base_ifeval_sparse_n_total,
        base_runs=base_ref_runs,
        max_drop=ifeval_max_drop,
        min_items=ifeval_min_items,
        min_seeds=min_seeds,
        require_full_541=require_full_ifeval,
    )

    # --- Criterion 2a (P1-8): Mechanism Gate (same-weights causal loop-off Delta(i - iii) + single-layer gold-hop coverage) ---
    mech_runs = [r for r in loop_runs if r.get(primary_preds_key) and r.get(primary_lo_key)]
    single_layer_cov_deltas: list[float] = []
    late_layer_cov_deltas: list[float] = []
    union_cov_deltas: list[float] = []
    for r in loop_runs:
        m = r.get("metrics", {})
        if is_m2_natural:
            if m.get("musique_16k_exists_single_layer_coverage_delta_vs_identity") is not None:
                single_layer_cov_deltas.append(float(m["musique_16k_exists_single_layer_coverage_delta_vs_identity"]))
            elif m.get("musique_16k_exists_single_layer_coverage_delta_vs_loop_off") is not None:
                single_layer_cov_deltas.append(float(m["musique_16k_exists_single_layer_coverage_delta_vs_loop_off"]))
            elif m.get("exists_single_layer_coverage_delta_vs_identity") is not None:
                single_layer_cov_deltas.append(float(m["exists_single_layer_coverage_delta_vs_identity"]))

            if m.get("musique_16k_late_layer_exists_coverage_delta_vs_identity") is not None:
                late_layer_cov_deltas.append(float(m["musique_16k_late_layer_exists_coverage_delta_vs_identity"]))
            elif m.get("musique_16k_late_layer_exists_coverage_delta_vs_loop_off") is not None:
                late_layer_cov_deltas.append(float(m["musique_16k_late_layer_exists_coverage_delta_vs_loop_off"]))
            elif m.get("late_layer_exists_coverage_delta_vs_identity") is not None:
                late_layer_cov_deltas.append(float(m["late_layer_exists_coverage_delta_vs_identity"]))

            if m.get("musique_16k_union_coverage_delta_vs_identity") is not None:
                union_cov_deltas.append(float(m["musique_16k_union_coverage_delta_vs_identity"]))
            elif m.get("musique_16k_union_coverage_delta_vs_loop_off") is not None:
                union_cov_deltas.append(float(m["musique_16k_union_coverage_delta_vs_loop_off"]))
            elif m.get("union_gold_hop_coverage_delta_vs_identity") is not None:
                union_cov_deltas.append(float(m["union_gold_hop_coverage_delta_vs_identity"]))
        else:
            if m.get("exists_single_layer_coverage_delta_vs_identity") is not None:
                single_layer_cov_deltas.append(float(m["exists_single_layer_coverage_delta_vs_identity"]))
            if m.get("late_layer_exists_coverage_delta_vs_identity") is not None:
                late_layer_cov_deltas.append(float(m["late_layer_exists_coverage_delta_vs_identity"]))
            if "union_gold_hop_coverage_delta_vs_identity" in m and m["union_gold_hop_coverage_delta_vs_identity"] is not None:
                union_cov_deltas.append(float(m["union_gold_hop_coverage_delta_vs_identity"]))
            elif (
                "union_gold_hop_coverage" in m
                and "identity_gold_hop_coverage" in m
                and m["union_gold_hop_coverage"] is not None
                and m["identity_gold_hop_coverage"] is not None
            ):
                union_cov_deltas.append(float(m["union_gold_hop_coverage"]) - float(m["identity_gold_hop_coverage"]))

    # P1-8: Gate strictly on true single-layer all-hops coverage whenever available; legacy union fallback only if absent!
    if single_layer_cov_deltas:
        cov_deltas = single_layer_cov_deltas
        coverage_metric_used = "exists_single_layer_all_hops"
    else:
        cov_deltas = union_cov_deltas
        coverage_metric_used = "legacy_cross_layer_union_all_hops"

    if mech_runs:
        i_scores = [float(_extract_run_primary_score(r, preds_key=primary_preds_key) or 0.0) for r in mech_runs]
        iii_scores = [float(_extract_run_primary_score(r, preds_key=primary_lo_key) or 0.0) for r in mech_runs]
        mech_welch = run_level_welch_test(i_scores, iii_scores, paired=True)
        mech_hier = hierarchical_seed_item_bootstrap(
            mech_runs,
            mech_runs,
            preds_key_a=primary_preds_key,
            preds_key_b=primary_lo_key,
            score_key=primary_score_key,
            filter_fn=primary_filter,
            cluster_key=primary_cluster_key,
            n_resamples=n_resamples,
            seed=seed + 10,
            paired_runs=True,
        )
        mech_delta = float(np.mean(i_scores) - np.mean(iii_scores))
        mech_have_seeds = len(mech_runs) >= min_seeds
        mech_acc_passes = (
            mech_have_seeds
            and (mech_delta >= mechanism_min_delta_k58)
            and bool(mech_welch.get("available"))
            and (float(mech_welch["p_value_one_sided_gt"]) < 0.05)
            and bool(mech_hier.get("available"))
            and (float(mech_hier["p_value_one_sided_gt"]) < 0.05)
        )
    else:
        mech_welch = {"available": False, "n_runs_a": 0, "n_runs_b": 0}
        mech_hier = {"available": False, "n_runs_a": 0, "n_runs_b": 0}
        mech_delta = 0.0
        mech_have_seeds = False
        mech_acc_passes = False

    cov_have_seeds = len(cov_deltas) >= min_seeds
    mean_cov_delta = float(np.mean(cov_deltas)) if cov_deltas else None
    mean_single_cov = float(np.mean(single_layer_cov_deltas)) if single_layer_cov_deltas else None
    mean_late_cov = float(np.mean(late_layer_cov_deltas)) if late_layer_cov_deltas else None
    mean_union_cov = float(np.mean(union_cov_deltas)) if union_cov_deltas else None
    cov_passes = cov_have_seeds and (mean_cov_delta is not None) and (mean_cov_delta >= coverage_min_delta)

    crit2a_mechanism = {
        "available": bool(mech_runs) and bool(cov_deltas),
        "have_required_seeds": mech_have_seeds and cov_have_seeds,
        "passes": mech_acc_passes and cov_passes,
        "loop_arm": loop_arm_name,
        "benchmark": primary_bench,
        "slice": primary_slice,
        "coverage_metric_used": coverage_metric_used,
        "rule": (
            f"Same-weights Delta(i - iii) on {primary_bench} ({primary_slice}) >= +{mechanism_min_delta_k58*100:.1f} pp "
            f"(run-level paired & hierarchical p < 0.05, >= {min_seeds} seeds) AND {coverage_metric_used} coverage "
            f"vs partition-identity >= +{coverage_min_delta*100:.1f} pp"
        ),
        "n_seeds_loop_off": len(mech_runs),
        "delta_i_minus_iii_k58": round(mech_delta, 6) if mech_runs else None,
        "delta_i_minus_iii": round(mech_delta, 6) if mech_runs else None,
        "acc_gate_passes": mech_acc_passes,
        "run_level_paired_test": mech_welch,
        "hierarchical_bootstrap": mech_hier,
        "n_seeds_coverage": len(cov_deltas),
        "mean_coverage_delta_gated": round(mean_cov_delta, 6) if mean_cov_delta is not None else None,
        "mean_exists_single_layer_coverage_delta_vs_identity": round(mean_single_cov, 6) if mean_single_cov is not None else None,
        "mean_late_layer_exists_coverage_delta_vs_identity": round(mean_late_cov, 6) if mean_late_cov is not None else None,
        "mean_cross_layer_union_coverage_delta_vs_identity": round(mean_union_cov, 6) if mean_union_cov is not None else None,
        "mean_union_gold_hop_coverage_delta_vs_identity": round(mean_union_cov, 6) if mean_union_cov is not None else None,
        "coverage_gate_passes": cov_passes,
    }

    # --- Criterion 2b (P1-10): Recipe Gate (Loop(i) - max(M2-a, M2-b), run-level Welch AND hierarchical bootstrap p < 0.05) ---
    loop_prim = [r for r in loop_runs if r.get(primary_preds_key)]
    base_prim = [r for r in baseline_runs if r.get(primary_preds_key)]
    if loop_prim and base_prim:
        la_p = [float(_extract_run_primary_score(r, preds_key=primary_preds_key) or 0.0) for r in loop_prim]
        lb_p = [float(_extract_run_primary_score(r, preds_key=primary_preds_key) or 0.0) for r in base_prim]
        rec_welch_p = run_level_welch_test(la_p, lb_p, paired=False)
        if not is_m2_natural:
            la_k3 = [float(_extract_run_vt_slice_acc(r, preds_key="vt_preds", min_hop=3, max_hop=99) or 0.0) for r in loop_prim]
            lb_k3 = [float(_extract_run_vt_slice_acc(r, preds_key="vt_preds", min_hop=3, max_hop=99) or 0.0) for r in base_prim]
            rec_welch_k3 = run_level_welch_test(la_k3, lb_k3, paired=False)
            rec_delta_k3 = float(np.mean(la_k3) - np.mean(lb_k3))
        else:
            rec_welch_k3 = {"available": False, "n_runs_a": len(loop_prim), "n_runs_b": len(base_prim)}
            rec_delta_k3 = float(np.mean(la_p) - np.mean(lb_p))
        rec_hier_p = hierarchical_seed_item_bootstrap(
            loop_prim,
            base_prim,
            preds_key_a=primary_preds_key,
            score_key=primary_score_key,
            filter_fn=primary_filter,
            cluster_key=primary_cluster_key,
            n_resamples=n_resamples,
            seed=seed + 20,
            paired_runs=False,
        )
        rec_delta_p = float(np.mean(la_p) - np.mean(lb_p))
        rec_have_seeds = (len(loop_prim) >= min_seeds) and (len(base_prim) >= min_seeds)
        # P1-10: Require BOTH run-level Welch AND hierarchical cluster bootstrap p < 0.05!
        rec_passes = (
            rec_have_seeds
            and (rec_delta_p >= recipe_min_delta_k58)
            and bool(rec_welch_p.get("available"))
            and (float(rec_welch_p["p_value_one_sided_gt"]) < 0.05)
            and bool(rec_hier_p.get("available"))
            and (float(rec_hier_p["p_value_one_sided_gt"]) < 0.05)
        )
    else:
        rec_welch_p = {"available": False, "n_runs_a": len(loop_prim), "n_runs_b": len(base_prim)}
        rec_welch_k3 = {"available": False, "n_runs_a": len(loop_prim), "n_runs_b": len(base_prim)}
        rec_hier_p = {"available": False, "n_runs_a": len(loop_prim), "n_runs_b": len(base_prim)}
        rec_delta_p = 0.0
        rec_delta_k3 = 0.0
        rec_have_seeds = False
        rec_passes = False

    crit2b_recipe = {
        "available": bool(loop_prim) and bool(base_prim),
        "have_required_seeds": rec_have_seeds,
        "passes": rec_passes,
        "loop_arm": loop_arm_name,
        "strongest_baseline_arm": baseline_arm_name,
        "baseline_means_k58": baseline_means_by_arm,
        "baseline_means_primary": baseline_means_by_arm,
        "benchmark": primary_bench,
        "slice": primary_slice,
        "rule": (
            f"{loop_arm_name}(i) - max({','.join(baseline_candidates)}) on {primary_bench} ({primary_slice}) "
            f">= +{recipe_min_delta_k58*100:.1f} pp (run-level Welch & hierarchical p < 0.05, >= {min_seeds} seeds/arm)"
        ),
        "n_seeds_loop": len(loop_prim),
        "n_seeds_baseline": len(base_prim),
        "loop_mean_k58": round(float(rec_welch_p["mean_a"]), 6) if "mean_a" in rec_welch_p else None,
        "baseline_mean_k58": round(float(rec_welch_p["mean_b"]), 6) if "mean_b" in rec_welch_p else None,
        "delta_k58": round(rec_delta_p, 6) if (loop_prim and base_prim) else None,
        "delta_primary": round(rec_delta_p, 6) if (loop_prim and base_prim) else None,
        "delta_k_ge_3": round(rec_delta_k3, 6) if (loop_prim and base_prim) else None,
        "run_level_welch_k58": rec_welch_p,
        "run_level_welch_k_ge_3": rec_welch_k3,
        "hierarchical_bootstrap_k58": rec_hier_p,
    }

    # --- Natural Multi-Hop OOD & Code Multi-Hop Reports (`m2_natural`) ---
    def _build_natural_report(preds_key: str, loop_off_key: str, score_k: str, metric_name: str) -> dict[str, Any]:
        nl = [r for r in loop_runs if r.get(preds_key)]
        nb = [r for r in baseline_runs if r.get(preds_key)]
        nlo = [r for r in loop_runs if r.get(preds_key) and r.get(loop_off_key)]
        if not nl:
            return {"available": False}
        l_vals = [float(np.mean([float(x[score_k]) for x in r[preds_key]])) for r in nl]
        rep: dict[str, Any] = {
            "available": True,
            "metric": metric_name,
            "n_seeds_loop": len(nl),
            "loop_mean": round(float(np.mean(l_vals)), 6),
        }
        if nb:
            b_vals = [float(np.mean([float(x[score_k]) for x in r[preds_key]])) for r in nb]
            rep["baseline_arm"] = baseline_arm_name
            rep["baseline_mean"] = round(float(np.mean(b_vals)), 6)
            rep["recipe_delta"] = round(float(np.mean(l_vals) - np.mean(b_vals)), 6)
            rep["recipe_welch"] = run_level_welch_test(l_vals, b_vals, paired=False)
        if nlo:
            li_vals = [float(np.mean([float(x[score_k]) for x in r[preds_key]])) for r in nlo]
            lo_vals = [float(np.mean([float(x[score_k]) for x in r[loop_off_key]])) for r in nlo]
            rep["mech_delta_i_minus_iii"] = round(float(np.mean(li_vals) - np.mean(lo_vals)), 6)
            rep["mech_paired"] = run_level_welch_test(li_vals, lo_vals, paired=True)
        return rep

    longbench_2wikimqa_report = _build_natural_report("longbench_2wikimqa_preds", "longbench_2wikimqa_loop_off_preds", "f1_open", "open_book_f1")
    longbench_hotpotqa_report = _build_natural_report("longbench_hotpotqa_preds", "longbench_hotpotqa_loop_off_preds", "f1_open", "open_book_f1")
    code_multihop_report = _build_natural_report("code_multihop_preds", "code_multihop_loop_off_preds", "correct", "acc_all")

    # --- Secondary OOD Diagnostic Report: `vt_topo_ood` (renamed from `vt_in_template`, NEVER primary!) ---
    ood_loop = [r for r in loop_runs if r.get("vt_in_template_preds")]
    ood_base = [r for r in baseline_runs if r.get("vt_in_template_preds")]
    if ood_loop and ood_base:
        ol_k3 = [float(_extract_run_vt_slice_acc(r, preds_key="vt_in_template_preds", min_hop=3, max_hop=99) or 0.0) for r in ood_loop]
        ob_k3 = [float(_extract_run_vt_slice_acc(r, preds_key="vt_in_template_preds", min_hop=3, max_hop=99) or 0.0) for r in ood_base]
        vt_topo_ood_report: dict[str, Any] = {
            "available": True,
            "legacy_file_name": "vt_in_template_400.jsonl",
            "note": "Renamed vt_topo_ood in v4.0 (OOD extending-decoy topology vs v1 A1 train); secondary diagnostic only, NEVER primary gate.",
            "loop_mean_k_ge_3": round(float(np.mean(ol_k3)), 6),
            "baseline_mean_k_ge_3": round(float(np.mean(ob_k3)), 6),
            "delta_k_ge_3": round(float(np.mean(ol_k3) - np.mean(ob_k3)), 6),
            "run_level_welch_k_ge_3": run_level_welch_test(ol_k3, ob_k3, paired=False),
        }
    else:
        vt_topo_ood_report = {"available": False, "legacy_file_name": "vt_in_template_400.jsonl"}

    # --- Secondary Latin-Square VT-v2 ID & OOD Reports (k=2..12, zero-shortcut!) ---
    def _build_v2_report(preds_key: str, loop_off_key: str) -> dict[str, Any]:
        vl = [r for r in loop_runs if r.get(preds_key)]
        vb = [r for r in baseline_runs if r.get(preds_key)]
        vlo = [r for r in loop_runs if r.get(preds_key) and r.get(loop_off_key)]
        if not vl:
            return {"available": False}
        l_58 = [float(_extract_run_vt_slice_acc(r, preds_key=preds_key, min_hop=5, max_hop=8) or 0.0) for r in vl]
        l_912 = [float(_extract_run_vt_slice_acc(r, preds_key=preds_key, min_hop=9, max_hop=12) or 0.0) for r in vl]
        rep: dict[str, Any] = {
            "available": True,
            "n_seeds_loop": len(vl),
            "loop_mean_k58": round(float(np.mean(l_58)), 6),
            "loop_mean_k912": round(float(np.mean(l_912)), 6),
        }
        if vb:
            b_58 = [float(_extract_run_vt_slice_acc(r, preds_key=preds_key, min_hop=5, max_hop=8) or 0.0) for r in vb]
            b_912 = [float(_extract_run_vt_slice_acc(r, preds_key=preds_key, min_hop=9, max_hop=12) or 0.0) for r in vb]
            rep["baseline_mean_k58"] = round(float(np.mean(b_58)), 6)
            rep["baseline_mean_k912"] = round(float(np.mean(b_912)), 6)
            rep["recipe_delta_k58"] = round(float(np.mean(l_58) - np.mean(b_58)), 6)
            rep["recipe_delta_k912"] = round(float(np.mean(l_912) - np.mean(b_912)), 6)
            rep["recipe_welch_k58"] = run_level_welch_test(l_58, b_58, paired=False)
        if vlo:
            li_58 = [float(_extract_run_vt_slice_acc(r, preds_key=preds_key, min_hop=5, max_hop=8) or 0.0) for r in vlo]
            lo_58 = [float(_extract_run_vt_slice_acc(r, preds_key=loop_off_key, min_hop=5, max_hop=8) or 0.0) for r in vlo]
            rep["mech_delta_i_minus_iii_k58"] = round(float(np.mean(li_58) - np.mean(lo_58)), 6)
            rep["mech_paired_k58"] = run_level_welch_test(li_58, lo_58, paired=True)
        return rep

    vt_v2_id_report = _build_v2_report("vt_v2_id_preds", "vt_v2_id_loop_off_preds")
    vt_v2_ood_report = _build_v2_report("vt_v2_ood_preds", "vt_v2_ood_loop_off_preds")

    # --- Criterion 3 (v4.0): Hardened Component Locks (>= 3 seeds/arm + run-level test + >= 4.0 pp floor) ---
    p20a_runs = sorted(arm_runs.get("P2-0a", []), key=lambda x: int(x.get("seed", 0)))
    lock_main_runs = p20a_runs if p20a_runs else loop_runs
    component_locks = {
        "backbone_lr_2p5e6_vs_1e5": evaluate_component_lock_v4(
            lock_main_runs,
            arm_runs.get("P2-0g", []),
            main_label="backbone_lr=2.5e-6",
            alt_label="backbone_lr=1.0e-5",
            equal_param_control=True,
            allow_guardrail_safety_reject=True,
            min_seeds=V4_MIN_SEEDS_FOR_LOCK,
            noise_floor_mde=noise_floor_mde,
            n_resamples=n_resamples,
            seed=seed + 30,
        ),
        "bridge_input_M4_vs_M5": evaluate_component_lock_v4(
            lock_main_runs,
            arm_runs.get("P2-0b", []),
            main_label="M4 (+11.01M)",
            alt_label="M5_headonly (+8.39M)",
            equal_param_control=False,
            min_seeds=V4_MIN_SEEDS_FOR_LOCK,
            noise_floor_mde=noise_floor_mde,
            n_resamples=n_resamples,
            seed=seed + 40,
        ),
        "bridge_output_FreeBq_vs_FoldedR": evaluate_component_lock_v4(
            lock_main_runs,
            arm_runs.get("P2-0c", []),
            main_label="Free B_q (+11.01M)",
            alt_label="Folded-R (+9.44M)",
            equal_param_control=False,
            min_seeds=V4_MIN_SEEDS_FOR_LOCK,
            noise_floor_mde=noise_floor_mde,
            n_resamples=n_resamples,
            seed=seed + 50,
        ),
        "merge_ProgLSE_vs_FlatLSE": evaluate_component_lock_v4(
            lock_main_runs,
            arm_runs.get("P2-0f", []),
            main_label="Progressive-LSE",
            alt_label="Flat-LSE",
            equal_param_control=True,
            min_seeds=V4_MIN_SEEDS_FOR_LOCK,
            noise_floor_mde=noise_floor_mde,
            n_resamples=n_resamples,
            seed=seed + 60,
        ),
    }

    # --- Overall v4.0 Decision Tree (Opus §4.2–§4.3, tightened #93/#94 & P1-10) ---
    # P1-10: ALWAYS populate Criterion 1 & 2c missing/blocking/catastrophic flags regardless of 2a/2b status!
    missing_gates: list[str] = []
    blocking_gates: list[str] = []
    if not crit2a_mechanism["have_required_seeds"]:
        missing_gates.append("criterion_2a_mechanism_gate")
    elif not crit2a_mechanism["passes"]:
        blocking_gates.append("criterion_2a_mechanism_gate")

    if not crit2b_recipe["have_required_seeds"]:
        missing_gates.append("criterion_2b_recipe_gate")
    elif not crit2b_recipe["passes"]:
        blocking_gates.append("criterion_2b_recipe_gate")

    if require_conditional_omega:
        if not (crit1_omega["available"] and crit1_omega["have_required_seeds"]):
            missing_gates.append("criterion_1_conditional_omega_auroc")
        elif not crit1_omega["passes"]:
            blocking_gates.append("criterion_1_conditional_omega_auroc")

    if require_ifeval_noninferiority:
        if crit2c_ifeval.get("catastrophic_drop"):
            blocking_gates.append("criterion_2c_ifeval_catastrophic_drop")
        if not crit2c_ifeval["ready"]:
            missing_gates.append("criterion_2c_ifeval_noninferiority")
        elif not crit2c_ifeval["passes"]:
            blocking_gates.append("criterion_2c_ifeval_noninferiority")

    if not (crit2a_mechanism["have_required_seeds"] and crit2b_recipe["have_required_seeds"]):
        # Catastrophic >= 10 pp IFEval collapse triggers immediate safety block even at 1 seed!
        if "criterion_2c_ifeval_catastrophic_drop" in blocking_gates:
            verdict = "BLOCKED_GUARDRAIL"
        else:
            verdict = "INCOMPLETE"
    elif not crit2a_mechanism["passes"]:
        verdict = "PIVOT"
    elif not crit2b_recipe["passes"]:
        verdict = "CONDITIONAL_CONTINUE_LONG_CTX"
    elif (
        "criterion_2c_ifeval_noninferiority" in blocking_gates
        or "criterion_2c_ifeval_catastrophic_drop" in blocking_gates
    ):
        verdict = "BLOCKED_GUARDRAIL"
    elif "criterion_1_conditional_omega_auroc" in blocking_gates:
        verdict = "BLOCKED_OMEGA_AUROC"
    elif missing_gates:
        verdict = "INCOMPLETE"
    else:
        verdict = "GO_TO_PHASE_1"

    return {
        "gate_version": "v4.0",
        "verdict": verdict,
        "selected_loop_arm": loop_arm_name,
        "primary_gate_benchmark": primary_bench,
        "blocking_gates": blocking_gates,
        "missing_gates": missing_gates,
        "criterion_1_conditional_omega_auroc": crit1_omega,
        "criterion_2a_mechanism_gate": crit2a_mechanism,
        "criterion_2b_recipe_gate": crit2b_recipe,
        "criterion_2c_ifeval_noninferiority": crit2c_ifeval,
        "longbench_2wikimqa_report": longbench_2wikimqa_report,
        "longbench_hotpotqa_report": longbench_hotpotqa_report,
        "code_multihop_report": code_multihop_report,
        "vt_v2_id_report": vt_v2_id_report,
        "vt_v2_ood_report": vt_v2_ood_report,
        "vt_topo_ood_report": vt_topo_ood_report,
        "criterion_3_component_locks": component_locks,
    }


def build_gate_summary(
    *,
    pilot_dir: Path,
    eval_steps: Sequence[int],
    gpus: Sequence[int],
    seed: int,
    wall_time_sec: float,
    model_id: str,
    n_resamples: int = 4000,
    execution_log: Sequence[dict[str, Any]] = (),
    last_completed_job: str | None = None,
) -> dict[str, Any]:
    """Aggregate step evaluations + cross-step `latest` variants + IdxKL smoke into `gate_summary.json` (v4.0 schema)."""
    # Load optional base model eval summary FIRST so full-IFEval dense/sparse references feed evaluate_gate_p20_decision
    base_eval_path = pilot_dir / "base_eval" / "summary.json"
    base_metrics = json.loads(base_eval_path.read_text(encoding="utf-8")).get("metrics") if base_eval_path.is_file() else None

    def _extract_ife_pair(m_dict: dict[str, Any] | None, gkey: str) -> tuple[float | None, int | None]:
        ife = (m_dict or {}).get(gkey, {}).get("ifeval")
        if isinstance(ife, dict) and ife.get("prompt_level_strict_acc") is not None:
            strict_v = float(ife["prompt_level_strict_acc"])
            n_tot_v = int(ife["n_total"]) if ife.get("n_total") is not None else 0
            return strict_v, n_tot_v
        return None, None

    base_ife_strict, base_ife_n_total = _extract_ife_pair(base_metrics, "guardrails")
    base_ife_dense_strict, base_ife_dense_n_total = _extract_ife_pair(base_metrics, "guardrails_dense")
    base_ife_sparse_strict, base_ife_sparse_n_total = _extract_ife_pair(base_metrics, "guardrails_sparse")

    def _eval_bundle(arm_runs: dict[str, list[dict[str, Any]]]) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
        decision = evaluate_gate_p20_decision(
            arm_runs,
            n_resamples=n_resamples,
            seed=seed,
            base_ifeval_strict=base_ife_strict,
            base_ifeval_n_total=base_ife_n_total,
            base_ifeval_dense_strict=base_ife_dense_strict,
            base_ifeval_dense_n_total=base_ife_dense_n_total,
            base_ifeval_sparse_strict=base_ife_sparse_strict,
            base_ifeval_sparse_n_total=base_ife_sparse_n_total,
        )
        # P1-11: generalize decisions_by_loop_arm to ALL discovered loop arms (incl. M2-d_v2, etc.)
        loop_arm_keys = [k for k in sorted(arm_runs) if k.startswith(("M2-c", "M2-d"))]
        if len(loop_arm_keys) > 1:
            decision["decisions_by_loop_arm"] = {
                la: evaluate_gate_p20_decision(
                    arm_runs,
                    n_resamples=n_resamples,
                    seed=seed,
                    base_ifeval_strict=base_ife_strict,
                    base_ifeval_n_total=base_ife_n_total,
                    base_ifeval_dense_strict=base_ife_dense_strict,
                    base_ifeval_dense_n_total=base_ife_dense_n_total,
                    base_ifeval_sparse_strict=base_ife_sparse_strict,
                    base_ifeval_sparse_n_total=base_ife_sparse_n_total,
                    loop_arm=la,
                )
                for la in loop_arm_keys
            }

        compact: dict[str, list[dict[str, Any]]] = {}
        for arm, runs in sorted(arm_runs.items()):
            compact[arm] = [
                {
                    "seed": r["seed"],
                    "step": r.get("step"),
                    "run_name": r.get("run_name"),
                    "eval_dir": r["eval_dir"],
                    "eval_suite": r["metrics"].get("eval_suite"),
                    "vt_final": r["metrics"].get("vt_final"),
                    "vt_final_loop_off": r["metrics"].get("vt_final_loop_off"),
                    "vt_v2_id": r["metrics"].get("vt_v2_id"),
                    "vt_v2_id_loop_off": r["metrics"].get("vt_v2_id_loop_off"),
                    "vt_v2_ood": r["metrics"].get("vt_v2_ood"),
                    "vt_v2_ood_loop_off": r["metrics"].get("vt_v2_ood_loop_off"),
                    "vt_topo_ood": r["metrics"].get("vt_in_template"),
                    "conditional_omega_auroc": r["metrics"].get("conditional_omega_auroc"),
                    "conditional_omega_layer_stratified_auroc": r["metrics"].get("conditional_omega_layer_stratified_auroc"),
                    "exists_single_layer_coverage_delta_vs_identity": r["metrics"].get("exists_single_layer_coverage_delta_vs_identity"),
                    "late_layer_exists_coverage_delta_vs_identity": r["metrics"].get("late_layer_exists_coverage_delta_vs_identity"),
                    "union_gold_hop_coverage_delta_vs_identity": r["metrics"].get("union_gold_hop_coverage_delta_vs_identity"),
                    "mean_cos_q1_q2": r["metrics"].get("mean_cos_q1_q2"),
                    "musique_16k": r["metrics"].get("musique_16k"),
                    "musique_16k_loop_off": r["metrics"].get("musique_16k_loop_off"),
                    "musique_16k_identity": r["metrics"].get("musique_16k_identity"),
                    "musique_16k_coverage": r["metrics"].get("musique_16k_coverage"),
                    "musique_16k_coverage_stratified": r["metrics"].get("musique_16k_coverage_stratified"),
                    "musique_16k_exists_single_layer_coverage_delta_vs_identity": r["metrics"].get("musique_16k_exists_single_layer_coverage_delta_vs_identity"),
                    "musique_16k_late_layer_exists_coverage_delta_vs_identity": r["metrics"].get("musique_16k_late_layer_exists_coverage_delta_vs_identity"),
                    "musique_16k_union_coverage_delta_vs_identity": r["metrics"].get("musique_16k_union_coverage_delta_vs_identity"),
                    "musique_16k_delta_f1_loop_minus_t1": r["metrics"].get("musique_16k_delta_f1_loop_minus_t1"),
                    "musique_16k_delta_f1_loop_minus_identity": r["metrics"].get("musique_16k_delta_f1_loop_minus_identity"),
                    "musique_16k_mean_cos_q1_q2": r["metrics"].get("musique_16k_mean_cos_q1_q2"),
                    "musique_16k_conditional_omega_auroc": r["metrics"].get("musique_16k_conditional_omega_auroc"),
                    "musique_16k_conditional_omega_layer_stratified_auroc": r["metrics"].get("musique_16k_conditional_omega_layer_stratified_auroc"),
                    "longbench_2wikimqa": r["metrics"].get("longbench_2wikimqa"),
                    "longbench_2wikimqa_loop_off": r["metrics"].get("longbench_2wikimqa_loop_off"),
                    "longbench_hotpotqa": r["metrics"].get("longbench_hotpotqa"),
                    "longbench_hotpotqa_loop_off": r["metrics"].get("longbench_hotpotqa_loop_off"),
                    "code_multihop": r["metrics"].get("code_multihop"),
                    "code_multihop_loop_off": r["metrics"].get("code_multihop_loop_off"),
                    "code_multihop_coverage": r["metrics"].get("code_multihop_coverage"),
                    "guardrails": r["metrics"].get("guardrails"),
                    "guardrails_dense": r["metrics"].get("guardrails_dense"),
                    "guardrails_sparse": r["metrics"].get("guardrails_sparse"),
                    "guardrails_loop_off": r["metrics"].get("guardrails_loop_off"),
                    "leakage_audit": r["metrics"].get("leakage_audit"),
                    "omega_telemetry": r["metrics"].get("omega_telemetry"),
                }
                for r in runs
            ]
        return decision, compact

    per_step_decisions: dict[str, Any] = {}
    per_step_arm_metrics: dict[str, dict[str, list[dict[str, Any]]]] = {}

    for step in sorted(set(int(s) for s in eval_steps)):
        arm_runs = load_pilot_arm_evals_for_step(pilot_dir, step=step)
        dec_s, compact_s = _eval_bundle(arm_runs)
        per_step_decisions[f"step_{step}"] = dec_s
        per_step_arm_metrics[f"step_{step}"] = compact_s

    # P1-11: Cross-step latest-checkpoint aggregation (enables comparing e.g. M2-d_v2@step_180 vs M2-a/b@step_240!)
    latest_arm_runs = load_pilot_arm_evals_latest(pilot_dir) if pilot_dir.is_dir() else {}
    if latest_arm_runs:
        dec_latest, compact_latest = _eval_bundle(latest_arm_runs)
        per_step_decisions["latest"] = dec_latest
        per_step_arm_metrics["latest"] = compact_latest

    # Optional IdxKL smoke summary
    idxkl_summary_path = pilot_dir / "idxkl_smoke_seed42" / "summary.json"
    idxkl_metrics = (
        json.loads(idxkl_summary_path.read_text(encoding="utf-8")).get("metrics") if idxkl_summary_path.is_file() else None
    )

    final_step_key = f"step_{max(int(s) for s in eval_steps)}" if eval_steps else "step_240"
    final_decision = per_step_decisions.get(final_step_key, {"verdict": "INCOMPLETE"})
    latest_decision = per_step_decisions.get("latest", final_decision)

    metrics_payload: dict[str, Any] = {
        "gate_version": "v4.0",
        "final_step": final_step_key,
        "final_verdict": final_decision.get("verdict", "INCOMPLETE"),
        "latest_verdict": latest_decision.get("verdict", "INCOMPLETE"),
        "decisions_by_step": per_step_decisions,
        "arm_metrics_by_step": per_step_arm_metrics,
        "base_model_eval": base_metrics,
        "idxkl_smoke": idxkl_metrics,
        "execution_log": list(execution_log),
    }

    gate_summary = collect_repro_meta(
        command=sys.argv,
        seed=seed,
        wall_time_sec=wall_time_sec,
        metrics=metrics_payload,
        base_model_sha=resolve_local_base_model_sha(model_id),
        cuda_visible_devices=",".join(str(g) for g in gpus),
        gpu_info_override=query_allowed_gpu_info(gpus),
    )

    pilot_dir.mkdir(parents=True, exist_ok=True)
    out_summary = pilot_dir / "gate_summary.json"
    out_summary.write_text(json.dumps(gate_summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Append machine-readable ledger row to metrics.jsonl
    mech_c2 = final_decision.get("criterion_2a_mechanism_gate", {})
    rec_c2 = final_decision.get("criterion_2b_recipe_gate", {})
    with (pilot_dir / "metrics.jsonl").open("a", encoding="utf-8") as f:
        f.write(
            json.dumps(
                {
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "gate_version": "v4.0",
                    "last_completed_job": last_completed_job,
                    "final_step": final_step_key,
                    "primary_gate_benchmark": final_decision.get("primary_gate_benchmark"),
                    "final_verdict": metrics_payload["final_verdict"],
                    "wall_time_sec": round(wall_time_sec, 3),
                    "gpus": list(gpus),
                    "mechanism_delta_i_minus_iii_k58": mech_c2.get("delta_i_minus_iii_k58"),
                    "recipe_delta_k58": rec_c2.get("delta_k58"),
                },
                ensure_ascii=False,
            )
            + "\n"
        )
    return gate_summary


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="5-GPU (GPUs 3-7 ONLY) Gate P2-0 Suite Orchestrator")
    ap.add_argument("--suite", default="p20", choices=["p20", "m2", "m2_natural"], help="Suite matrix: legacy 'p20', v4.0 'm2', or natural multi-hop 'm2_natural'")
    ap.add_argument("--gpus", default="3,4,5,6,7", help="Allowed GPUs strictly within {3,4,5,6,7}")
    ap.add_argument("--arms", default="all", help="Comma-separated arms or 'all'")
    ap.add_argument("--wave", default="all", choices=["all", "1", "2"], help="Run Wave 1 (core Go/No-Go), Wave 2 (ablations), or 'all'")
    ap.add_argument("--m2_budget", type=int, default=64, help="Locked tight token budget B* for --suite m2/m2_natural (default 64 per M1)")
    ap.add_argument("--m2a_ckpt_step", "--m2a-ckpt-step", dest="m2a_ckpt_step", type=int, default=None, help="Explicit M2-a checkpoint step for 'auto' teacher/backbone resolution (default: auto-discover or train_steps)")
    ap.add_argument("--secondary_budget", type=str, default="128", help="Optional secondary eval budget(s) for --suite m2/m2_natural (default '128'; supports comma-separated e.g. '64,128,256,512')")
    ap.add_argument("--m2_seeds", default="42,43,44", help="Comma-separated seeds for --suite m2/m2_natural (>= 3 required)")
    ap.add_argument("--route_loss_weight", type=float, default=0.2, help="L_route weight for M2-c (default 0.2)")
    ap.add_argument("--route_kl_weight", "--route-kl-weight", dest="route_kl_weight", type=float, default=None, help="Optional RecSA L_score_KL weight forwarded to M2-c (and M2-d fallback)")
    ap.add_argument("--route_kl_teacher", "--route-kl-teacher", dest="route_kl_teacher", type=str, default=None, choices=["self_exact", "teacher_ckpt"], help="L_score_KL teacher mode for M2-c/M2-d")
    ap.add_argument("--route_kl_teacher_ckpt", "--route-kl-teacher-ckpt", dest="route_kl_teacher_ckpt", type=str, default=None, help="Teacher ckpt path, 'base', or 'auto' (same-seed M2-a ckpt)")
    ap.add_argument("--route_shift_weight", "--route-shift-weight", dest="route_shift_weight", type=float, default=None, help="RecSA L_shift weight forwarded to M2-c/M2-d")
    ap.add_argument("--bridge_input", "--bridge-input", dest="bridge_input", type=str, default=None, choices=["acc", "remote_only"], help="Bridge input readout mode forwarded to M2-c/M2-d ('acc' or 'remote_only')")
    ap.add_argument("--bridge_lr", "--bridge-lr", dest="bridge_lr", type=float, default=None, help="Optional bridge LR override forwarded to M2-c/M2-d")
    ap.add_argument("--disable_t3_mix", "--disable-t3-mix", dest="disable_t3_mix", action=argparse.BooleanOptionalAction, default=None, help="Optional --disable-t3-mix / --no-disable-t3-mix override")
    ap.add_argument("--unfreeze_merge_bias", "--unfreeze-merge-bias", dest="unfreeze_merge_bias", action="store_true", help="Optional ablation: unfreeze Flat merge_bias b_h on M2-c/M2-d")
    ap.add_argument("--merge_bias_lr", "--merge-bias-lr", dest="merge_bias_lr", type=float, default=1.0e-3, help="Base LR for merge_bias when --unfreeze-merge-bias is set")
    ap.add_argument("--include_m2d", action="store_true", help="Include flag-gated M2-d arm in --suite m2/m2_natural")
    ap.add_argument("--m2d_init_backbone_from", "--m2d-init-backbone-from", dest="m2d_init_backbone_from", type=str, default=None, help="M2-d --init-backbone-from (path or 'auto' -> same-seed M2-a ckpt)")
    ap.add_argument("--m2d_freeze_backbone_steps", "--m2d-freeze-backbone-steps", dest="m2d_freeze_backbone_steps", type=int, default=None, help="M2-d Stage-1 frozen-backbone warmup steps")
    ap.add_argument("--m2d_stage1_steps", "--m2d-stage1-steps", dest="m2d_stage1_steps", type=int, default=None, help="M2-d Stage-1 -> Stage-2 transition step (decoupled from freeze_backbone_steps)")
    ap.add_argument("--m2d_freeze_backbone_ce_weight", "--m2d-freeze-backbone-ce-weight", dest="m2d_freeze_backbone_ce_weight", type=float, default=None, help="M2-d Stage-1 CE task_weight override")
    ap.add_argument("--m2d_stage2_route_loss_mult", "--m2d-stage2-route-loss-mult", dest="m2d_stage2_route_loss_mult", type=float, default=None, help="M2-d Stage-2 route/KL/shift multiplier (e.g. 0.0 for pure RecSA Stage-2 CE_gt)")
    ap.add_argument("--m2d_stage2_keep_self_kl", "--m2d-stage2-keep-self-kl", dest="m2d_stage2_keep_self_kl", action="store_true", help="M2-d Stage-2: free external teacher, switch L_score_KL to self_exact, and keep KL(R)+L_shift active")
    ap.add_argument("--m2d_bridge_input", "--m2d-bridge-input", dest="m2d_bridge_input", type=str, default=None, choices=["acc", "remote_only"], help="M2-d bridge input readout mode override ('acc' or 'remote_only')")
    ap.add_argument("--m2d_bridge_lr", "--m2d-bridge-lr", dest="m2d_bridge_lr", type=float, default=None, help="M2-d Stage-1 bridge LR override")
    ap.add_argument("--m2d_stage2_bridge_lr", "--m2d-stage2-bridge-lr", dest="m2d_stage2_bridge_lr", type=float, default=None, help="M2-d Stage-2 bridge LR override")
    ap.add_argument("--m2d_stage2_scalars_lr", "--m2d-stage2-scalars-lr", dest="m2d_stage2_scalars_lr", type=float, default=None, help="M2-d Stage-2 scalars (lambda_q) LR override")
    ap.add_argument("--m2d_stage2_backbone_lr", "--m2d-stage2-backbone-lr", dest="m2d_stage2_backbone_lr", type=float, default=None, help="M2-d Stage-2 unfrozen backbone LR override")
    ap.add_argument("--m2d_route_loss_weight", "--m2d-route-loss-weight", dest="m2d_route_loss_weight", type=float, default=None, help="M2-d L_route weight override")
    ap.add_argument("--m2d_route_kl_weight", "--m2d-route-kl-weight", dest="m2d_route_kl_weight", type=float, default=None, help="M2-d L_score_KL weight override")
    ap.add_argument("--m2d_route_kl_teacher", "--m2d-route-kl-teacher", dest="m2d_route_kl_teacher", type=str, default=None, choices=["self_exact", "teacher_ckpt"], help="M2-d L_score_KL teacher mode override")
    ap.add_argument("--m2d_route_kl_teacher_ckpt", "--m2d-route-kl-teacher-ckpt", dest="m2d_route_kl_teacher_ckpt", type=str, default=None, help="M2-d teacher ckpt path, 'base', or 'auto'")
    ap.add_argument("--m2d_route_shift_weight", "--m2d-route-shift-weight", dest="m2d_route_shift_weight", type=float, default=None, help="M2-d L_shift weight override")
    ap.add_argument("--m2d_dense_comp_warmup_steps", "--m2d-dense-comp-warmup-steps", dest="m2d_dense_comp_warmup_steps", type=int, default=None, help="M2-d dense-complement warmup steps")
    ap.add_argument("--m2d_base_kd_weight", "--m2d-base-kd-weight", dest="m2d_base_kd_weight", type=float, default=None, help="M2-d retention-bucket Base KD weight")
    ap.add_argument(
        "--per_group_grad_clip",
        "--per-group-grad-clip",
        dest="per_group_grad_clip",
        action="store_true",
        help="Forward --per-group-grad-clip to train_p20_pilot.py (clips backbone separately from loop_bridge/scalars).",
    )
    ap.add_argument("--data_dir", default="data/p20_16k_v1", help="Dataset root containing train.jsonl & eval/*.jsonl")
    ap.add_argument("--pilot_dir", default="runs/p20_pilot", help="Output root for all runs & gate_summary.json")
    ap.add_argument("--model_id", default=DEFAULT_MODEL_ID)
    ap.add_argument("--train_steps", type=int, default=240)
    ap.add_argument("--idxkl_steps", type=int, default=200)
    ap.add_argument("--grad_accum", type=int, default=2)
    ap.add_argument("--eval_steps", default=None, help="Comma-separated checkpoint steps to evaluate (default: '240' for m2/m2_natural, '120,240' for legacy p20)")
    ap.add_argument("--eval_benchmarks", default="all", help="Benchmarks for final step (240) eval_p20_pilot.py")
    ap.add_argument(
        "--step120_benchmarks",
        default="vt_in_template,guardrails",
        help="Mid-point (step 120) benchmarks (default: vt_in_template,guardrails for dual-timepoint leakage + mechanism progress)",
    )
    ap.add_argument(
        "--step120_max_items",
        type=int,
        default=200,
        help="Optional per-benchmark item cap for mid-point step-120 eval (0 = full, default 200 -> ~5m/ckpt)",
    )
    ap.add_argument("--eval_max_items", type=int, default=None, help="Optional per-benchmark item cap for all evals (smoke tests)")
    ap.add_argument("--long_batch_size", type=int, default=4, help="Exact-length batch size for 16K eval prompts")
    ap.add_argument("--short_batch_size", type=int, default=16, help="Fixed left-padded batch size for guardrails & closed-book across all arms")
    ap.add_argument("--ifeval_max_new_tokens", type=int, default=512, help="Max decode tokens for IFEval guardrail")
    ap.add_argument("--eval_base", action="store_true", help="Also run base Qwen/Qwen3.5-4B evaluation")
    ap.add_argument("--skip_train", action="store_true")
    ap.add_argument("--skip_eval", action="store_true")
    ap.add_argument("--resume", action="store_true", help="Skip steps whose checkpoint/summary.json already exist")
    ap.add_argument(
        "--continue_on_error",
        action="store_true",
        default=True,
        help="Continue remaining arms if one job fails (enabled by default for overnight safety; use --fail_fast to abort)",
    )
    ap.add_argument("--fail_fast", action="store_true", help="Abort immediately on the first failed job (overrides --continue_on_error)")
    ap.add_argument("--dry_run", action="store_true", help="Validate plan and print commands without executing GPUs")
    ap.add_argument("--aggregate_only", action="store_true", help="Only aggregate existing evals into gate_summary.json")
    ap.add_argument("--n_resamples", type=int, default=4000, help="Paired cluster bootstrap resamples")
    ap.add_argument("--seed", type=int, default=42)
    return ap


def main() -> None:
    t0 = time.monotonic()
    args = build_arg_parser().parse_args()
    continue_on_error = bool(args.continue_on_error) and (not bool(args.fail_fast))
    gpus = parse_and_validate_gpus(args.gpus)
    pilot_dir = (_REPO_ROOT / args.pilot_dir) if not Path(args.pilot_dir).is_absolute() else Path(args.pilot_dir)
    data_dir = (_REPO_ROOT / args.data_dir) if not Path(args.data_dir).is_absolute() else Path(args.data_dir)
    is_m2_suite = args.suite in ("m2", "m2_natural")
    if args.eval_steps is None:
        eval_steps = [int(args.train_steps)] if is_m2_suite else [120, int(args.train_steps)]
    else:
        eval_steps = [int(x.strip()) for x in args.eval_steps.split(",") if x.strip()]

    if args.aggregate_only:
        summary = build_gate_summary(
            pilot_dir=pilot_dir,
            eval_steps=eval_steps,
            gpus=gpus,
            seed=int(args.seed),
            wall_time_sec=time.monotonic() - t0,
            model_id=args.model_id,
            n_resamples=int(args.n_resamples),
        )
        print(f"[launch_p20_suite] Aggregated -> {pilot_dir / 'gate_summary.json'} (verdict={summary['metrics']['final_verdict']})")
        return

    selected_arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    if is_m2_suite:
        m2_seeds = [int(s.strip()) for s in args.m2_seeds.split(",") if s.strip()]
        jobs = build_m2_matrix(
            selected_arms=selected_arms,
            seeds=m2_seeds,
            pilot_dir=pilot_dir,
            train_steps=int(args.train_steps),
            eval_steps=eval_steps,
            m2_budget=int(args.m2_budget),
            m2a_ckpt_step=args.m2a_ckpt_step,
            route_loss_weight=float(args.route_loss_weight),
            include_m2d=bool(args.include_m2d),
            per_group_grad_clip=bool(args.per_group_grad_clip),
            route_kl_weight=args.route_kl_weight,
            route_kl_teacher=args.route_kl_teacher,
            route_kl_teacher_ckpt=args.route_kl_teacher_ckpt,
            route_shift_weight=args.route_shift_weight,
            bridge_input=args.bridge_input,
            bridge_lr=args.bridge_lr,
            disable_t3_mix=args.disable_t3_mix,
            unfreeze_merge_bias=bool(args.unfreeze_merge_bias),
            merge_bias_lr=float(args.merge_bias_lr),
            m2d_init_backbone_from=args.m2d_init_backbone_from,
            m2d_freeze_backbone_steps=args.m2d_freeze_backbone_steps,
            m2d_stage1_steps=args.m2d_stage1_steps,
            m2d_freeze_backbone_ce_weight=args.m2d_freeze_backbone_ce_weight,
            m2d_stage2_route_loss_mult=args.m2d_stage2_route_loss_mult,
            m2d_stage2_keep_self_kl=bool(args.m2d_stage2_keep_self_kl),
            m2d_bridge_input=args.m2d_bridge_input,
            m2d_bridge_lr=args.m2d_bridge_lr,
            m2d_stage2_bridge_lr=args.m2d_stage2_bridge_lr,
            m2d_stage2_scalars_lr=args.m2d_stage2_scalars_lr,
            m2d_stage2_backbone_lr=args.m2d_stage2_backbone_lr,
            m2d_route_loss_weight=args.m2d_route_loss_weight,
            m2d_route_kl_weight=args.m2d_route_kl_weight,
            m2d_route_kl_teacher=args.m2d_route_kl_teacher,
            m2d_route_kl_teacher_ckpt=args.m2d_route_kl_teacher_ckpt,
            m2d_route_shift_weight=args.m2d_route_shift_weight,
            m2d_dense_comp_warmup_steps=args.m2d_dense_comp_warmup_steps,
            m2d_base_kd_weight=args.m2d_base_kd_weight,
        )
    else:
        jobs = build_p20_matrix(
            selected_arms=selected_arms,
            selected_wave=str(args.wave),
            pilot_dir=pilot_dir,
            train_steps=int(args.train_steps),
            idxkl_steps=int(args.idxkl_steps),
            eval_steps=eval_steps,
        )

    gpu_env = os.environ.copy()
    gpu_env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    gpu_env["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in gpus)
    gpu_env["HF_HUB_OFFLINE"] = "1"

    exec_log: list[dict[str, Any]] = []
    summary: dict[str, Any] | None = None

    # Optional base model reference evaluation
    if args.eval_base and not args.skip_eval:
        base_out = pilot_dir / "base_eval"
        if args.resume and (base_out / "summary.json").is_file():
            print(f"[RESUME] Skipping completed base eval: {base_out / 'summary.json'}")
        else:
            cmd = build_eval_command(
                checkpoint="base",
                out_dir=base_out,
                gpus=gpus,
                data_dir=data_dir,
                model_id=args.model_id,
                seed=int(args.seed),
                benchmarks=args.eval_benchmarks,
                max_items=args.eval_max_items,
                long_batch_size=int(args.long_batch_size),
                short_batch_size=int(args.short_batch_size),
                ifeval_max_new_tokens=int(args.ifeval_max_new_tokens),
                eval_suite=(str(args.suite) if is_m2_suite else "p20"),
                eval_budget=(int(args.m2_budget) if is_m2_suite else None),
                secondary_budget=(str(args.secondary_budget) if (is_m2_suite and args.secondary_budget) else None),
            )
            exec_log.append(
                _run_logged_subprocess(
                    cmd,
                    env=gpu_env,
                    log_path=base_out / "eval.log",
                    dry_run=args.dry_run,
                    continue_on_error=continue_on_error,
                )
            )

    for job_idx, job in enumerate(jobs):
        run_dir = pilot_dir / job.run_name
        final_ckpt = run_dir / f"ckpt_step_{job.max_steps}"
        train_failed = False

        # 1. Training (or IdxKL smoke)
        if not args.skip_train:
            done_marker = (run_dir / "summary.json") if job.mode == "idxkl_smoke" else (final_ckpt / "loop_geometry.json")
            if args.resume and done_marker.is_file():
                print(f"[RESUME] Skipping completed {job.run_name}: {done_marker}")
            else:
                req_deps = list(job.depends_on_ckpts) if job.depends_on_ckpts else ([job.depends_on_ckpt] if job.depends_on_ckpt else [])
                missing_deps = [dep for dep in req_deps if not Path(dep).is_dir()]
                if (not args.dry_run) and missing_deps:
                    msg = f"{job.run_name} requires dependency checkpoint(s) {missing_deps}, which do not exist"
                    if continue_on_error:
                        print(f"[ERROR-CONTINUE] {msg}")
                        exec_log.append({"job": asdict(job), "phase": "train", "status": "failed", "error": msg})
                        train_failed = True
                    else:
                        raise FileNotFoundError(msg)
                if not train_failed:
                    port = find_free_port()
                    cmd = build_train_command(
                        job,
                        gpus=gpus,
                        data_dir=data_dir,
                        pilot_dir=pilot_dir,
                        model_id=args.model_id,
                        grad_accum=int(args.grad_accum),
                        master_port=port,
                    )
                    rec = _run_logged_subprocess(
                        cmd,
                        env=gpu_env,
                        log_path=run_dir / "train.log",
                        dry_run=args.dry_run,
                        continue_on_error=continue_on_error,
                    )
                    rec["job"] = asdict(job)
                    rec["phase"] = "train"
                    exec_log.append(rec)
                    train_failed = rec["status"] == "failed"

        # 2. Dual-checkpoint evaluation (step 120 fast midpoint & step 240 full) for training arms
        if (not args.skip_eval) and (not train_failed) and job.mode == "train":
            final_eval_step = max(eval_steps) if eval_steps else job.max_steps
            for step in eval_steps:
                ckpt_dir = run_dir / f"ckpt_step_{step}"
                eval_out = run_dir / f"eval_step_{step}"
                if args.resume and (eval_out / "summary.json").is_file():
                    print(f"[RESUME] Skipping completed eval: {eval_out / 'summary.json'}")
                    continue
                if (not args.dry_run) and not (ckpt_dir / "loop_geometry.json").is_file():
                    msg = f"Expected checkpoint at {ckpt_dir / 'loop_geometry.json'}"
                    if continue_on_error:
                        print(f"[ERROR-CONTINUE] {msg}")
                        exec_log.append({"job": asdict(job), "phase": f"eval_step_{step}", "status": "failed", "error": msg})
                        continue
                    raise FileNotFoundError(msg)

                is_midpoint = step < final_eval_step
                step_benches = args.step120_benchmarks if is_midpoint else args.eval_benchmarks
                if args.eval_max_items is not None:
                    step_max_items: int | None = args.eval_max_items
                elif is_midpoint and args.step120_max_items and args.step120_max_items > 0:
                    step_max_items = int(args.step120_max_items)
                else:
                    step_max_items = None

                cmd = build_eval_command(
                    checkpoint=str(ckpt_dir),
                    out_dir=eval_out,
                    gpus=gpus,
                    data_dir=data_dir,
                    model_id=args.model_id,
                    seed=job.seed,
                    benchmarks=step_benches,
                    max_items=step_max_items,
                    skip_closed_book=is_midpoint,
                    long_batch_size=int(args.long_batch_size),
                    short_batch_size=int(args.short_batch_size),
                    ifeval_max_new_tokens=int(args.ifeval_max_new_tokens),
                    eval_suite=(str(args.suite) if is_m2_suite else "p20"),
                    eval_budget=(job.m2_budget if is_m2_suite else None),
                    secondary_budget=((str(args.secondary_budget) if (is_m2_suite and args.secondary_budget and not is_midpoint) else None)),
                )
                rec = _run_logged_subprocess(
                    cmd,
                    env=gpu_env,
                    log_path=eval_out / "eval.log",
                    dry_run=args.dry_run,
                    continue_on_error=continue_on_error,
                )
                rec["job"] = asdict(job)
                rec["phase"] = f"eval_step_{step}"
                exec_log.append(rec)

        # Live progressive summary update after EVERY completed arm (and Wave 1 completion!)
        if not args.dry_run:
            summary = build_gate_summary(
                pilot_dir=pilot_dir,
                eval_steps=eval_steps,
                gpus=gpus,
                seed=int(args.seed),
                wall_time_sec=time.monotonic() - t0,
                model_id=args.model_id,
                n_resamples=int(args.n_resamples),
                execution_log=exec_log,
                last_completed_job=job.run_name,
            )
            print(
                f"[LIVE-SUMMARY] After {job.run_name} (wave {job.wave}, {job_idx + 1}/{len(jobs)}): "
                f"verdict={summary['metrics']['final_verdict']} -> {pilot_dir / 'gate_summary.json'}"
            )

    if summary is None:
        summary = build_gate_summary(
            pilot_dir=pilot_dir,
            eval_steps=eval_steps,
            gpus=gpus,
            seed=int(args.seed),
            wall_time_sec=time.monotonic() - t0,
            model_id=args.model_id,
            n_resamples=int(args.n_resamples),
            execution_log=exec_log,
            last_completed_job="dry_run" if args.dry_run else None,
        )
    print(
        f"[launch_p20_suite] Finished in {summary['wall_time_sec']:.1f}s -> "
        f"{pilot_dir / 'gate_summary.json'} (verdict={summary['metrics']['final_verdict']})"
    )


if __name__ == "__main__":
    main()
