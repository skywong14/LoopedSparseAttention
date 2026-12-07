"""CPU-only verification suite for v4.0 Gate, Repro Metadata, Telemetry Bugfixes, and M2 Trainer (`L_route` / `M2-a..d`)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn
from transformers import Qwen3_5ForCausalLM
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.eval_p20_pilot import (
    _aggregate_longbench_qa_metrics,
    _aggregate_musique_metrics,
    _dense_sdpa_eval_context,
    _eval_loop_intervention_context,
    _merge_and_write_eval_outputs,
    _parse_secondary_budgets,
    aggregate_m2_coverage_records,
    classify_vt_row_clean_polluted,
    collect_repro_metadata as eval_collect_repro_metadata,
    compute_conditional_omega_auroc,
    compute_coverage_stratified_metrics,
    compute_musique_cluster_ids,
    dense_sdpa_masked_attention as eval_dense_sdpa_masked_attention,
    greedy_generate_batched_exact,
    greedy_generate_batched_short,
    load_pilot_arm_evals_for_step,
    load_pilot_arm_evals_latest,
    run_eval_shard,
    validate_loop_geometry,
)
from scripts.launch_p20_suite import (
    build_eval_command,
    build_gate_summary,
    build_m2_matrix,
    build_train_command,
    compute_roc_auroc,
    evaluate_component_lock_v4,
    evaluate_conditional_omega_auroc,
    evaluate_gate_p20_decision,
    evaluate_ifeval_noninferiority,
    hierarchical_seed_item_bootstrap,
    run_level_welch_test,
)
from scripts.train_p20_pilot import (
    DEFAULT_PG19_128K_CACHE,
    HeadInterleavedQLoRAProj,
    LayerTelemetryBuffer,
    PrefixForkTrainWrapper,
    _compute_route_loss_and_hit_rate,
    _compute_route_score_kl,
    _compute_route_shift_loss,
    _install_teacher_capture_hooks,
    _sample_route_kl_rand_positions,
    assert_no_duplicate_windows,
    build_loop_config,
    build_optimizer_param_groups,
    build_route_kl_teacher_loop_config,
    build_route_step_summary,
    clip_gradients_for_step,
    dense_sdpa_masked_attention as train_dense_sdpa_masked_attention,
    detach_teacher_capture_hooks,
    extract_teacher_kl_cache,
    get_arm_spec,
    install_p20_loop_hooks,
    load_backbone_weights_from_checkpoint,
    make_dummy_smoke_rows,
    prepare_row,
    run_rho2_probe,
    sample_round_config,
    save_p20_checkpoint,
    should_release_stage2_teacher,
)
from src.models.loop_attention import LoopAttention, LoopAttentionConfig, build_partition_masks
from src.models.prefix_fork import PrefixForkLayer
from src.models.qwen35_patch import find_full_attention_layers, get_loop_attention_layers, patch_qwen35_model
from src.utils.repro_meta import collect_repro_meta, compute_code_sha256, detect_conda_env


# ==============================================================================
# 1. Repro Metadata (`src/utils/repro_meta.py`)
# ==============================================================================


def test_repro_meta_conda_env_and_code_sha256(tmp_path: Path) -> None:
    # Even when shell CONDA_DEFAULT_ENV="base", sys.executable under envs/loopattn MUST report "loopattn"
    env_stale_base = {"CONDA_DEFAULT_ENV": "base", "CONDA_PREFIX": "/opt/conda"}
    detected = detect_conda_env(
        python_executable="/opt/conda/envs/loopattn/bin/python",
        env=env_stale_base,
    )
    assert detected == "loopattn"

    # Non-conda executable falls back cleanly to CONDA_DEFAULT_ENV
    assert detect_conda_env(python_executable="/usr/bin/python3", env={"CONDA_DEFAULT_ENV": "myenv"}) == "myenv"

    # Deterministic code_sha256 changes on file edit or rename
    (tmp_path / "src").mkdir()
    (tmp_path / "scripts").mkdir()
    f1 = tmp_path / "src" / "a.py"
    f2 = tmp_path / "scripts" / "b.py"
    f1.write_text("x = 1\n", encoding="utf-8")
    f2.write_text("y = 2\n", encoding="utf-8")
    h1 = compute_code_sha256(tmp_path)
    assert len(h1) == 64
    assert h1 == compute_code_sha256(tmp_path)
    f2.write_text("y = 3\n", encoding="utf-8")
    assert compute_code_sha256(tmp_path) != h1

    meta = collect_repro_meta(
        command=["python", "test.py"],
        seed=42,
        wall_time_sec=1.23,
        metrics={"ok": True},
        base_model_sha="abc123",
        repo_root=tmp_path,
        cuda_visible_devices="",
        gpu_info_override=[],
    )
    for k in (
        "command",
        "cwd",
        "git_commit",
        "code_sha256",
        "conda_env",
        "python_executable",
        "package_versions",
        "hostname",
        "slurm_job_id",
        "cuda_visible_devices",
        "gpu_info",
        "base_model_sha",
        "seed",
        "wall_time_sec",
        "metrics",
    ):
        assert k in meta, f"Missing repro key {k}"
    assert meta["conda_env"] != "base"


# ==============================================================================
# 2. v4.0 Gate Decision Engine & Component Lock Hardening
# ==============================================================================


def _make_vt_preds(acc_k24: float, acc_k58: float, n_k24: int = 30, n_k58: int = 60, prefix: str = "vt") -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    pos_24 = int(round(acc_k24 * n_k24))
    pos_58 = int(round(acc_k58 * n_k58))
    for i in range(n_k24):
        rows.append(
            {
                "row_id": f"{prefix}_s_{i:04d}",
                "hops": 2 + (i % 3),
                "cluster_id": f"c_{i % 15}",
                "correct": 1 if i < pos_24 else 0,
            }
        )
    for i in range(n_k58):
        rows.append(
            {
                "row_id": f"{prefix}_d_{i:04d}",
                "hops": 5 + (i % 4),
                "cluster_id": f"c_{i % 15}",
                "correct": 1 if i < pos_58 else 0,
            }
        )
    return rows


def _make_run(
    arm: str,
    seed: int,
    *,
    vt_k24: float,
    vt_k58: float,
    loop_off_k58: float | None = None,
    cov_delta: float | None = None,
    vt_in_k58: float | None = None,
    omega_auroc: float | None = None,
    gsm8k: float = 0.85,
    ifeval: float = 0.76,
    ifeval_n_total: int | None = 541,
    musique_f1: float = 0.48,
) -> dict[str, Any]:
    ife_dict: dict[str, Any] = {"prompt_level_strict_acc": ifeval}
    if ifeval_n_total is not None:
        ife_dict["n_total"] = int(ifeval_n_total)
    metrics: dict[str, Any] = {
        "guardrails": {
            "gsm8k": {"acc": gsm8k},
            "ifeval": ife_dict,
        },
        "musique_16k": {"open_book_f1": musique_f1},
    }
    if cov_delta is not None:
        metrics["union_gold_hop_coverage_delta_vs_identity"] = cov_delta
    if omega_auroc is not None:
        metrics["conditional_omega_auroc"] = omega_auroc
    run: dict[str, Any] = {
        "arm": arm,
        "seed": seed,
        "step": 240,
        "eval_dir": f"/tmp/{arm}_s{seed}",
        "metrics": metrics,
        "vt_preds": _make_vt_preds(vt_k24, vt_k58, prefix="fin"),
        "vt_in_template_preds": _make_vt_preds(vt_k24, vt_in_k58, prefix="ood") if vt_in_k58 is not None else [],
    }
    if loop_off_k58 is not None:
        run["vt_loop_off_preds"] = _make_vt_preds(vt_k24, loop_off_k58, prefix="fin")
    return run


def test_v4_gate_primary_vt_final_and_conditional_omega_auroc() -> None:
    # Exact AUROC sanity checks
    assert compute_roc_auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])["auroc"] == 1.0
    assert compute_roc_auroc([0, 0, 1, 1], [0.5, 0.5, 0.5, 0.5])["auroc"] == 0.5
    assert compute_roc_auroc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1])["auroc"] == 0.0
    assert compute_roc_auroc([1, 1], [0.5, 0.6])["available"] is False

    # Conditional omega AUROC hook from raw per-item records
    good_recs = [{"s2_hits_new_gold_hop": 1, "one_minus_omega": 0.4 + 0.01 * i} for i in range(20)] + [
        {"s2_hits_new_gold_hop": 0, "one_minus_omega": 0.1 + 0.01 * i} for i in range(20)
    ]
    res_good = evaluate_conditional_omega_auroc([{"seed": 42, "conditional_omega_records": good_recs}], threshold=0.70)
    assert res_good["available"] is True and res_good["passes"] is True and res_good["pooled_auroc"] == 1.0

    bad_recs = [{"s2_hits_new_gold_hop": i % 2, "one_minus_omega": 0.2} for i in range(20)]
    res_bad = evaluate_conditional_omega_auroc([{"seed": 42, "conditional_omega_records": bad_recs}], threshold=0.70)
    assert res_bad["available"] is True and res_bad["passes"] is False

    # Primary benchmark MUST ALWAYS be vt_final even when vt_in_template is present and disagrees!
    arms = {
        "M2-c": [
            _make_run("M2-c", 42, vt_k24=0.70, vt_k58=0.60, loop_off_k58=0.50, cov_delta=0.09, vt_in_k58=0.20, omega_auroc=0.80),
            _make_run("M2-c", 43, vt_k24=0.70, vt_k58=0.62, loop_off_k58=0.51, cov_delta=0.10, vt_in_k58=0.22, omega_auroc=0.78),
            _make_run("M2-c", 44, vt_k24=0.70, vt_k58=0.61, loop_off_k58=0.50, cov_delta=0.08, vt_in_k58=0.21, omega_auroc=0.82),
        ],
        "M2-a": [
            _make_run("M2-a", 42, vt_k24=0.70, vt_k58=0.50, vt_in_k58=0.70),
            _make_run("M2-a", 43, vt_k24=0.70, vt_k58=0.51, vt_in_k58=0.71),
            _make_run("M2-a", 44, vt_k24=0.70, vt_k58=0.49, vt_in_k58=0.69),
        ],
        "M2-b": [
            _make_run("M2-b", 42, vt_k24=0.70, vt_k58=0.52, vt_in_k58=0.72),
            _make_run("M2-b", 43, vt_k24=0.70, vt_k58=0.53, vt_in_k58=0.70),
            _make_run("M2-b", 44, vt_k24=0.70, vt_k58=0.51, vt_in_k58=0.71),
        ],
    }
    dec = evaluate_gate_p20_decision(
        arms,
        n_resamples=400,
        seed=0,
        base_ifeval_strict=0.77,
        base_ifeval_n_total=541,
    )
    assert dec["gate_version"] == "v4.0"
    assert dec["primary_gate_benchmark"] == "vt_final"
    assert "criterion_1_round2_activation" not in dec  # Broken mean(1-omega) >= 0.15 deleted!
    assert dec["criterion_1_conditional_omega_auroc"]["passes"] is True
    assert dec["criterion_2a_mechanism_gate"]["passes"] is True
    assert dec["criterion_2b_recipe_gate"]["passes"] is True
    assert dec["criterion_2c_ifeval_noninferiority"]["passes"] is True
    assert dec["criterion_2c_ifeval_noninferiority"]["is_full_ifeval_541"] is True
    assert dec["criterion_2b_recipe_gate"]["strongest_baseline_arm"] == "M2-b"
    assert dec["vt_topo_ood_report"]["available"] is True
    assert dec["verdict"] == "GO_TO_PHASE_1"


def test_v4_gate_enforces_conditional_omega_and_full_541_ifeval() -> None:
    """Strict GO_TO_PHASE_1 enforcement (#93/#94): NEVER bypass missing omega AUROC or full-541 IFEval non-inferiority."""
    def _passing_arms(
        *,
        omega_vals: tuple[float | None, float | None, float | None] = (0.80, 0.78, 0.82),
        ifeval_val: float = 0.785,
        ifeval_n: int | None = 541,
        base_ifeval_run: dict[str, Any] | None = None,
    ) -> dict[str, list[dict[str, Any]]]:
        arms: dict[str, list[dict[str, Any]]] = {
            "M2-c": [
                _make_run("M2-c", 42, vt_k24=0.70, vt_k58=0.60, loop_off_k58=0.50, cov_delta=0.09, omega_auroc=omega_vals[0], ifeval=ifeval_val, ifeval_n_total=ifeval_n),
                _make_run("M2-c", 43, vt_k24=0.70, vt_k58=0.62, loop_off_k58=0.51, cov_delta=0.10, omega_auroc=omega_vals[1], ifeval=ifeval_val, ifeval_n_total=ifeval_n),
                _make_run("M2-c", 44, vt_k24=0.70, vt_k58=0.61, loop_off_k58=0.50, cov_delta=0.08, omega_auroc=omega_vals[2], ifeval=ifeval_val, ifeval_n_total=ifeval_n),
            ],
            "M2-a": [
                _make_run("M2-a", 42, vt_k24=0.70, vt_k58=0.50, ifeval=ifeval_val, ifeval_n_total=ifeval_n),
                _make_run("M2-a", 43, vt_k24=0.70, vt_k58=0.51, ifeval=ifeval_val, ifeval_n_total=ifeval_n),
                _make_run("M2-a", 44, vt_k24=0.70, vt_k58=0.49, ifeval=ifeval_val, ifeval_n_total=ifeval_n),
            ],
        }
        if base_ifeval_run is not None:
            arms["base"] = [base_ifeval_run]
        return arms

    # 1. Missing conditional omega AUROC (0/3 seeds OR 2/3 seeds) MUST return INCOMPLETE (never GO_TO_PHASE_1)
    dec_no_omega = evaluate_gate_p20_decision(
        _passing_arms(omega_vals=(None, None, None)),
        n_resamples=300,
        base_ifeval_strict=0.80,
        base_ifeval_n_total=541,
    )
    assert dec_no_omega["verdict"] == "INCOMPLETE"
    assert "criterion_1_conditional_omega_auroc" in dec_no_omega["missing_gates"]

    dec_2of3_omega = evaluate_gate_p20_decision(
        _passing_arms(omega_vals=(0.80, 0.82, None)),
        n_resamples=300,
        base_ifeval_strict=0.80,
        base_ifeval_n_total=541,
    )
    assert dec_2of3_omega["verdict"] == "INCOMPLETE"
    assert dec_2of3_omega["criterion_1_conditional_omega_auroc"]["have_required_seeds"] is False

    # 2. Low conditional omega AUROC (< 0.70 across 3 seeds) -> BLOCKED_OMEGA_AUROC
    dec_low_omega = evaluate_gate_p20_decision(
        _passing_arms(omega_vals=(0.55, 0.58, 0.52)),
        n_resamples=300,
        base_ifeval_strict=0.80,
        base_ifeval_n_total=541,
    )
    assert dec_low_omega["verdict"] == "BLOCKED_OMEGA_AUROC"
    assert "criterion_1_conditional_omega_auroc" in dec_low_omega["blocking_gates"]

    # 3. Missing base IFEval reference MUST return INCOMPLETE (never silently fall back to fine-tuned M2-a!)
    dec_no_base_ife = evaluate_gate_p20_decision(_passing_arms(ifeval_val=0.55), n_resamples=300)
    assert dec_no_base_ife["verdict"] == "INCOMPLETE"
    assert dec_no_base_ife["criterion_2c_ifeval_noninferiority"]["status"] == "missing_base_ifeval_reference"

    # 4. Partial 100-item IFEval (on loop arm OR base arm) MUST return INCOMPLETE when require_full_ifeval=True
    dec_n100_loop = evaluate_gate_p20_decision(
        _passing_arms(ifeval_val=0.79, ifeval_n=100),
        n_resamples=300,
        base_ifeval_strict=0.80,
        base_ifeval_n_total=541,
    )
    assert dec_n100_loop["verdict"] == "INCOMPLETE"
    assert dec_n100_loop["criterion_2c_ifeval_noninferiority"]["status"] == "insufficient_ifeval_items"

    dec_n100_base = evaluate_gate_p20_decision(
        _passing_arms(ifeval_val=0.79, ifeval_n=541),
        n_resamples=300,
        base_ifeval_strict=0.80,
        base_ifeval_n_total=100,
    )
    assert dec_n100_base["verdict"] == "INCOMPLETE"
    assert dec_n100_base["criterion_2c_ifeval_noninferiority"]["is_full_ifeval_541"] is False

    # 5. Full-541 IFEval drop <= -2.5 pp (both exact -2.5 pp boundary & -4.0 pp) -> BLOCKED_GUARDRAIL
    dec_exact_bound = evaluate_gate_p20_decision(
        _passing_arms(ifeval_val=0.775, ifeval_n=541),
        n_resamples=300,
        base_ifeval_strict=0.800,
        base_ifeval_n_total=541,
    )
    assert dec_exact_bound["verdict"] == "BLOCKED_GUARDRAIL"
    assert dec_exact_bound["criterion_2c_ifeval_noninferiority"]["status"] == "failed_guardrail_drop"

    dec_drop_4pp = evaluate_gate_p20_decision(
        _passing_arms(ifeval_val=0.760, ifeval_n=541),
        n_resamples=300,
        base_ifeval_strict=0.800,
        base_ifeval_n_total=541,
    )
    assert dec_drop_4pp["verdict"] == "BLOCKED_GUARDRAIL"
    assert "criterion_2c_ifeval_noninferiority" in dec_drop_4pp["blocking_gates"]

    # 6. Full-541 IFEval non-inferior (-1.5 pp > -2.5 pp) via arm_runs["base"] + omega >= 0.70 -> GO_TO_PHASE_1
    base_run = {
        "arm": "base",
        "seed": 42,
        "metrics": {"guardrails": {"ifeval": {"prompt_level_strict_acc": 0.800, "n_total": 541}}},
    }
    dec_go = evaluate_gate_p20_decision(_passing_arms(ifeval_val=0.785, ifeval_n=541, base_ifeval_run=base_run), n_resamples=300)
    assert dec_go["verdict"] == "GO_TO_PHASE_1"
    assert dec_go["criterion_2c_ifeval_noninferiority"]["reference_source"] == "arm_runs_base"
    assert dec_go["criterion_2c_ifeval_noninferiority"]["passes"] is True
    assert dec_go["blocking_gates"] == [] and dec_go["missing_gates"] == []

    # Direct helper check with require_full_541=False allows explicit override when requested
    res_relaxed = evaluate_ifeval_noninferiority(
        _passing_arms(ifeval_val=0.785, ifeval_n=100)["M2-c"],
        base_ifeval_strict=0.800,
        base_ifeval_n_total=100,
        require_full_541=False,
    )
    assert res_relaxed["passes"] is True and res_relaxed["is_full_ifeval_541"] is False


def test_v4_gate_decision_tree_branches() -> None:
    # 1. < 3 seeds -> INCOMPLETE
    arms_2seed = {
        "M2-c": [
            _make_run("M2-c", 42, vt_k24=0.7, vt_k58=0.60, loop_off_k58=0.50, cov_delta=0.10),
            _make_run("M2-c", 43, vt_k24=0.7, vt_k58=0.62, loop_off_k58=0.51, cov_delta=0.10),
        ],
        "M2-a": [
            _make_run("M2-a", 42, vt_k24=0.7, vt_k58=0.45),
            _make_run("M2-a", 43, vt_k24=0.7, vt_k58=0.46),
        ],
    }
    assert evaluate_gate_p20_decision(arms_2seed, n_resamples=300)["verdict"] == "INCOMPLETE"

    # 2. Mechanism FAIL (Delta(i-iii) == 0) despite +15pp Recipe gain (exact Wave-1 falsified scenario) -> PIVOT!
    arms_wave1_like = {
        "M2-c": [
            _make_run("M2-c", 42, vt_k24=0.7, vt_k58=0.55, loop_off_k58=0.55, cov_delta=0.00),
            _make_run("M2-c", 43, vt_k24=0.7, vt_k58=0.56, loop_off_k58=0.56, cov_delta=0.00),
            _make_run("M2-c", 44, vt_k24=0.7, vt_k58=0.54, loop_off_k58=0.54, cov_delta=0.00),
        ],
        "M2-a": [
            _make_run("M2-a", 42, vt_k24=0.7, vt_k58=0.40),
            _make_run("M2-a", 43, vt_k24=0.7, vt_k58=0.41),
            _make_run("M2-a", 44, vt_k24=0.7, vt_k58=0.39),
        ],
    }
    dec_piv = evaluate_gate_p20_decision(arms_wave1_like, n_resamples=300)
    assert dec_piv["criterion_2b_recipe_gate"]["passes"] is True
    assert dec_piv["criterion_2a_mechanism_gate"]["passes"] is False
    assert dec_piv["verdict"] == "PIVOT"

    # 3. Mechanism PASS + Recipe FAIL (M2-b ties M2-c) -> CONDITIONAL_CONTINUE_LONG_CTX
    arms_cond = {
        "M2-c": [
            _make_run("M2-c", 42, vt_k24=0.7, vt_k58=0.58, loop_off_k58=0.50, cov_delta=0.08),
            _make_run("M2-c", 43, vt_k24=0.7, vt_k58=0.60, loop_off_k58=0.51, cov_delta=0.09),
            _make_run("M2-c", 44, vt_k24=0.7, vt_k58=0.59, loop_off_k58=0.50, cov_delta=0.08),
        ],
        "M2-a": [
            _make_run("M2-a", 42, vt_k24=0.7, vt_k58=0.45),
            _make_run("M2-a", 43, vt_k24=0.7, vt_k58=0.46),
            _make_run("M2-a", 44, vt_k24=0.7, vt_k58=0.44),
        ],
        "M2-b": [
            _make_run("M2-b", 42, vt_k24=0.7, vt_k58=0.58),
            _make_run("M2-b", 43, vt_k24=0.7, vt_k58=0.59),
            _make_run("M2-b", 44, vt_k24=0.7, vt_k58=0.58),
        ],
    }
    dec_cond = evaluate_gate_p20_decision(arms_cond, n_resamples=300)
    assert dec_cond["criterion_2a_mechanism_gate"]["passes"] is True
    assert dec_cond["criterion_2b_recipe_gate"]["passes"] is False
    assert dec_cond["verdict"] == "CONDITIONAL_CONTINUE_LONG_CTX"


def test_v4_component_lock_regression_revokes_flat_lse_and_folded_r() -> None:
    """Regression tests required by #84:
    1. Same-seed functional replicate (`P2-0f` vs `P2-0a_s42`) CANNOT trigger a lock.
    2. Underperforming `Folded-R` (`P2-0c`) CANNOT be locked via parsimony default.
    3. Catastrophic guardrail drop (`P2-0g` lr=1e-5) safely locks `backbone_lr=2.5e-6`.
    """
    p20a_s42 = _make_run("P2-0a", 42, vt_k24=0.71, vt_k58=0.39, vt_in_k58=0.36, gsm8k=0.85, ifeval=0.76, musique_f1=0.479)
    p20a_s43 = _make_run("P2-0a", 43, vt_k24=0.72, vt_k58=0.49, vt_in_k58=0.52, gsm8k=0.85, ifeval=0.74, musique_f1=0.482)
    p20f_s42 = _make_run("P2-0f", 42, vt_k24=0.76, vt_k58=0.41, vt_in_k58=0.52, gsm8k=0.81, ifeval=0.82, musique_f1=0.450)
    p20c_s42 = _make_run("P2-0c", 42, vt_k24=0.68, vt_k58=0.33, vt_in_k58=0.33, gsm8k=0.81, ifeval=0.79, musique_f1=0.449)
    p20g_s42 = _make_run("P2-0g", 42, vt_k24=0.70, vt_k58=0.33, vt_in_k58=0.28, gsm8k=0.83, ifeval=0.54, musique_f1=0.300)

    # Exact Wave 1/2 snapshot: P2-0f (1 seed) & P2-0c (1 seed) MUST stay unlocked; P2-0g locks 2.5e-6 via guardrail safety!
    dec = evaluate_gate_p20_decision(
        {
            "P2-0a": [p20a_s42, p20a_s43],
            "P2-0f": [p20f_s42],
            "P2-0c": [p20c_s42],
            "P2-0g": [p20g_s42],
        },
        n_resamples=300,
        seed=0,
    )
    locks = dec["criterion_3_component_locks"]
    assert locks["merge_ProgLSE_vs_FlatLSE"]["locked"] is False
    assert locks["merge_ProgLSE_vs_FlatLSE"]["status"] == "insufficient_seeds"
    assert locks["merge_ProgLSE_vs_FlatLSE"]["selected"] != "Flat-LSE"

    assert locks["bridge_output_FreeBq_vs_FoldedR"]["locked"] is False
    assert locks["bridge_output_FreeBq_vs_FoldedR"]["selected"] != "Folded-R (+9.44M)"

    assert locks["backbone_lr_2p5e6_vs_1e5"]["locked"] is True
    assert locks["backbone_lr_2p5e6_vs_1e5"]["status"] == "locked_guardrail_safety"
    assert locks["backbone_lr_2p5e6_vs_1e5"]["selected"] == "backbone_lr=2.5e-6"

    # Even with >= 3 seeds/arm:
    # (a) Same-distribution replicate with +2.5pp (< 4.0pp noise floor!) MUST NOT lock Flat-LSE
    main_3 = [
        _make_run("P2-0a", 42, vt_k24=0.70, vt_k58=0.50),
        _make_run("P2-0a", 43, vt_k24=0.70, vt_k58=0.50),
        _make_run("P2-0a", 44, vt_k24=0.70, vt_k58=0.50),
    ]
    flat_3_small = [
        _make_run("P2-0f", 42, vt_k24=0.70, vt_k58=0.53),
        _make_run("P2-0f", 43, vt_k24=0.70, vt_k58=0.53),
        _make_run("P2-0f", 44, vt_k24=0.70, vt_k58=0.53),
    ]
    lock_flat3 = evaluate_component_lock_v4(
        main_3, flat_3_small, main_label="Progressive-LSE", alt_label="Flat-LSE", equal_param_control=True, n_resamples=300
    )
    assert lock_flat3["locked"] is False

    # (b) Underperforming Folded-R (-3.5pp vs Free B_q, below 4.0pp MDE floor) MUST NEVER be locked via parsimony default!
    folded_3_worse = [
        _make_run("P2-0c", 42, vt_k24=0.70, vt_k58=0.45),
        _make_run("P2-0c", 43, vt_k24=0.70, vt_k58=0.45),
        _make_run("P2-0c", 44, vt_k24=0.70, vt_k58=0.45),
    ]
    lock_folded3 = evaluate_component_lock_v4(
        main_3, folded_3_worse, main_label="Free B_q (+11.01M)", alt_label="Folded-R (+9.44M)", equal_param_control=False, n_resamples=300
    )
    assert lock_folded3["locked"] is False
    assert lock_folded3["status"] == "unlocked_alt_underperforms"
    assert "Folded-R" not in lock_folded3["selected"]

    # (c) Clear 3-seed win (+12pp >= 4.0pp floor, Welch p < 0.05) cleanly locks Free B_q
    folded_3_much_worse = [
        _make_run("P2-0c", 42, vt_k24=0.60, vt_k58=0.30),
        _make_run("P2-0c", 43, vt_k24=0.61, vt_k58=0.31),
        _make_run("P2-0c", 44, vt_k24=0.59, vt_k58=0.29),
    ]
    lock_free_win = evaluate_component_lock_v4(
        main_3, folded_3_much_worse, main_label="Free B_q (+11.01M)", alt_label="Folded-R (+9.44M)", equal_param_control=False, n_resamples=300
    )
    assert lock_free_win["locked"] is True and lock_free_win["selected"] == "Free B_q (+11.01M)"


def test_run_level_welch_and_hierarchical_bootstrap_math() -> None:
    w_unp = run_level_welch_test([0.55, 0.56, 0.54], [0.40, 0.41, 0.39], paired=False)
    assert w_unp["available"] is True and abs(w_unp["delta"] - 0.15) < 1e-6 and w_unp["p_value_one_sided_gt"] < 0.005
    w_pair = run_level_welch_test([0.55, 0.58, 0.52], [0.48, 0.50, 0.45], paired=True)
    assert w_pair["available"] is True and w_pair["delta"] > 0.06 and w_pair["p_value_one_sided_gt"] < 0.01

    runs_a = [_make_run("M2-c", s, vt_k24=0.7, vt_k58=0.60, loop_off_k58=0.45) for s in (42, 43, 44)]
    hb = hierarchical_seed_item_bootstrap(
        runs_a, runs_a, preds_key_a="vt_preds", preds_key_b="vt_loop_off_preds",
        filter_fn=lambda r: 5 <= int(r["hops"]) <= 8, n_resamples=400, seed=0, paired_runs=True
    )
    assert hb["available"] is True and hb["delta"] > 0.10 and hb["p_value_one_sided_gt"] < 0.01


# ==============================================================================
# 3. Telemetry Stride-16 Fix (#61) & Non-Tiled `run_rho2_probe` Fix (R15)
# ==============================================================================


def test_telemetry_odd_stride_eliminates_head0_aliasing() -> None:
    """Exact A1 forked shape [B=4, N=1024, H_q=16] (n_valid=65536): stride=16 previously sampled ONLY head 0."""
    tel = LayerTelemetryBuffer()
    head_vals = torch.arange(16, dtype=torch.float32) / 16.0  # 16 distinct head values
    omega = head_vals.view(1, 1, 16).expand(4, 1024, 16).contiguous()
    diff = omega * 2.0
    valid = torch.ones_like(omega, dtype=torch.bool)
    tel.record_lse(ga_idx=0, layer_idx=3, r_idx=1, omega=omega, lse_diff=diff, both_valid=valid)
    samp = tel.lse_stats[(0, 3, 1)]["sample_omega"]
    uniq_heads = torch.unique(torch.round(samp * 16.0)).tolist()
    assert len(uniq_heads) == 16, f"Expected all 16 heads sampled, got {uniq_heads}"


def test_rho2_probe_forbids_tiled_sequences() -> None:
    short = list(range(100, 100 + 256))
    tiled = short * 4
    with pytest.raises(ValueError, match="Tiled/duplicate"):
        assert_no_duplicate_windows(tiled, window_size=64)

    nontiled = list(range(10, 10 + 1024))
    assert_no_duplicate_windows(nontiled, window_size=64)

    # Verify real PG19-val 128K cache passes zero-duplicate check if present on disk
    cache_p = _REPO_ROOT / DEFAULT_PG19_128K_CACHE
    if cache_p.is_file():
        data = json.loads(cache_p.read_text(encoding="utf-8"))
        assert_no_duplicate_windows(data[0]["input_ids"][:131072], window_size=64)

    # Verify run_rho2_probe refuses short sample_ids instead of silently tiling!
    qcfg = Qwen3_5TextConfig(
        vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        linear_conv_kernel_dim=4, linear_key_head_dim=16, linear_value_head_dim=16,
        linear_num_key_heads=2, linear_num_value_heads=4,
        partial_rotary_factor=0.25, max_position_embeddings=2048,
    )
    toy = Qwen3_5ForCausalLM(qcfg).eval()
    patch_qwen35_model(
        toy,
        loop_config=LoopAttentionConfig(
            hidden_size=64, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
            mode="disjoint_loop_sparse", num_rounds=2, r_block=4, n_sink=4, w_local=16,
            B_total=16, B_1=8, B_2=8, bridge_rank=8, router_type="indexer",
            exact_qk_agg="prob_max", indexer_heads=4, indexer_head_dim=16,
        ),
    )
    with pytest.raises(ValueError, match="tiling short sequences is forbidden"):
        run_rho2_probe(toy, seq_len=256, eval_tail_q=16, device=torch.device("cpu"), sample_ids=list(range(128)))


# ==============================================================================
# 4. M2 Arms, Frozen `b_h`, Differentiable `L_route` + Checkpointing, and `M2-d`
# ==============================================================================


def test_m2_arms_specs_budgets_and_backwards_compat(tmp_path: Path) -> None:
    # P2-0* backwards compatibility
    p2a = get_arm_spec("P2-0a")
    assert p2a.b_total == 512 and p2a.allow_injection is True and p2a.freeze_merge_bias is False
    assert sample_round_config(10, p2a, 42) == (2, (256, 256))

    # M2-a/b/c/d specs @ B=128
    m2a = get_arm_spec("M2-a", m2_budget=128)
    m2b = get_arm_spec("M2-b", m2_budget=128)
    m2c = get_arm_spec("M2-c", m2_budget=128)
    m2d = get_arm_spec("M2-d", m2_budget=128)
    assert m2a.num_rounds == 1 and m2a.use_q_lora is False and m2a.b_total == 128 and m2a.allow_injection is False
    assert m2b.num_rounds == 1 and m2b.use_q_lora is True and m2b.q_lora_rank == 207 and m2b.b_total == 128 and m2b.allow_injection is False
    assert m2c.num_rounds == 2 and m2c.progressive_lse is False and m2c.freeze_merge_bias is True and m2c.allow_injection is False and m2c.default_route_loss_weight == 0.2
    assert m2d.num_rounds == 2 and m2d.freeze_merge_bias is True and m2d.allow_injection is False and m2d.default_route_loss_weight == 0.0
    assert sample_round_config(200, m2c, 42) == (2, (64, 64))
    assert sample_round_config(200, m2a, 42) == (1, (128,))

    # M2 launcher matrix builds 9 runs (3 arms x 3 seeds) with exact CLI flags
    jobs = build_m2_matrix(pilot_dir=tmp_path, m2_budget=128, seeds=(42, 43, 44))
    assert len(jobs) == 9
    m2c_job = [j for j in jobs if j.arm == "M2-c"][0]
    cmd = build_train_command(m2c_job, gpus=[3, 4, 5, 6, 7], data_dir=tmp_path, pilot_dir=tmp_path, model_id="Qwen/Qwen3.5-4B", grad_accum=2, master_port=29510)
    cmd_s = " ".join(cmd)
    assert "--arm M2-c" in cmd_s and "--m2-budget 128" in cmd_s and "--route-loss-weight 0.2" in cmd_s


def _build_toy_m2_model(
    arm: str,
    *,
    b_total: int = 32,
    init_bq_std: float = 0.0,
    seed: int = 0,
) -> tuple[PrefixForkTrainWrapper, Any, list[Any], LayerTelemetryBuffer, dict[str, Any]]:
    torch.manual_seed(seed)
    qcfg = Qwen3_5TextConfig(
        vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        linear_conv_kernel_dim=4, linear_key_head_dim=16, linear_value_head_dim=16,
        linear_num_key_heads=2, linear_num_value_heads=4,
        partial_rotary_factor=0.25, max_position_embeddings=2048,
    )
    model = Qwen3_5ForCausalLM(qcfg)
    spec = get_arm_spec(arm, m2_budget=b_total)
    loop_cfg = LoopAttentionConfig(
        hidden_size=64, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        mode=spec.mode,  # type: ignore[arg-type]
        num_rounds=spec.num_rounds,
        r_block=4, n_sink=4, w_local=16,
        B_total=spec.b_total,
        B_1=None if spec.num_rounds == 1 else spec.b_total // 2,
        B_2=None if spec.num_rounds == 1 else spec.b_total // 2,
        bridge_rank=8, folded_r=spec.folded_r, share_bridge_across_rounds=True,
        router_type="exact_qk", exact_qk_agg="prob_max", progressive_lse=spec.progressive_lse,
        ablation=spec.ablation,  # type: ignore[arg-type]
    )
    patch_qwen35_model(model, loop_config=loop_cfg)
    for ll in get_loop_attention_layers(model):
        if init_bq_std > 0.0 and ll.bridge_Bq is not None:
            with torch.no_grad():
                ll.bridge_Bq.weight.normal_(0.0, init_bq_std)
        if spec.use_q_lora:
            ll.q_proj = HeadInterleavedQLoRAProj(ll.q_proj, num_heads=4, head_dim=16, rank=4, alpha=4.0)
        if spec.num_rounds == 1:
            for pname in ("bridge_A", "bridge_Bq", "bridge_P"):
                sub = getattr(ll, pname, None)
                if sub is not None:
                    for p in sub.parameters():
                        p.requires_grad = False
            ll.lambda_q.requires_grad = False
            ll.merge_bias.requires_grad = False
        elif spec.freeze_merge_bias:
            with torch.no_grad():
                ll.merge_bias.zero_()
            ll.merge_bias.requires_grad = False

    loop_layers = get_loop_attention_layers(model)
    tel = LayerTelemetryBuffer()
    hook_state = install_p20_loop_hooks(loop_layers, tel)
    for i in range(len(model.model.layers)):
        model.model.layers[i] = PrefixForkLayer(model.model.layers[i])
    wrap = PrefixForkTrainWrapper(model)
    return wrap, spec, loop_layers, tel, hook_state


def test_m2c_l_route_grad_checkpointing_and_q1_detachment() -> None:
    """Verify M2-c L_route:
    1. Exact nonzero grad on bridge_Bq & bridge_A, ZERO grad on frozen b_h, and ZERO leak into q_1/K at Step 0.
    2. Exact gradient equivalence between `gradient_checkpointing=True` (use_reentrant=False) and `False`!
    3. Zero NaNs when `G_miss` is empty.
    """
    rows = make_dummy_smoke_rows(3, seq_len=256, vocab_size=240)
    a1_row = rows[0]
    # Place gold_microblocks across candidate region C(i) (blocks 1..40) so G_miss is guaranteed non-empty at B_1=16 (4 blocks)
    for idx, br in enumerate(a1_row["branches"]):
        br["gold_microblocks"] = [3 + idx * 3, 10 + idx * 3, 18 + idx * 3, 25 + idx * 2]

    # --- (a) Step-0 (bridge_Bq == 0) zero-CE isolation under checkpointing=True ---
    wrap0, spec0, lls0, tel0, hs0 = _build_toy_m2_model("M2-c", b_total=32, init_bq_std=0.0, seed=11)
    groups0, counts0 = build_optimizer_param_groups(wrap0, spec0, mode="train")
    assert all(p is not lls0[0].merge_bias for g in groups0 for p in g["params"]), "Frozen merge_bias must not be in optimizer!"
    assert lls0[0].merge_bias.requires_grad is False

    prep0 = prepare_row(a1_row, device=torch.device("cpu"), spec=spec0, inject_active=True, route_supervision_active=True, tail_window=64)
    assert prep0.injection_plan.active is False, "M2-c MUST NEVER enable 1e6 replacement injection!"
    assert prep0.injection_plan.route_active is True

    hs0["plan"] = prep0.injection_plan
    hs0["route_grad_scale"] = 0.2
    hs0["ga_idx"] = 0
    wrap0.zero_grad(set_to_none=True)
    ce0, _ = wrap0(
        prep0.prefix_ids, prep0.branch_ids, prep0.branch_keep_masks,
        branch_labels=prep0.branch_labels, num_rounds=2, task_weight=0.0, gradient_checkpointing=True,
    )
    ce0.backward()
    ll0 = lls0[0]
    assert ll0.bridge_Bq.weight.grad is not None and torch.isfinite(ll0.bridge_Bq.weight.grad).all()
    assert float(ll0.bridge_Bq.weight.grad.abs().max().item()) > 1e-6, "L_route must produce nonzero grad on bridge_Bq at Step 0!"
    assert ll0.merge_bias.grad is None, "Frozen merge_bias must have None grad!"
    # At bridge_Bq == 0 with zero CE, q_proj and k_proj MUST receive exact 0.0 grad (proves q_1 & K detachment!)
    assert ll0.q_proj.weight.grad is None or float(ll0.q_proj.weight.grad.abs().max().item()) == 0.0
    assert ll0.k_proj.weight.grad is None or float(ll0.k_proj.weight.grad.abs().max().item()) == 0.0
    rs0 = build_route_step_summary(tel0, device=torch.device("cpu"))
    assert rs0["route_loss"] is not None and rs0["route_loss"] > 0.0
    assert rs0["route_top_hit_rate"] is not None and 0.0 <= rs0["route_top_hit_rate"] <= 1.0
    assert rs0["mean_cos_q1_q2"] is not None and abs(rs0["mean_cos_q1_q2"] - 1.0) < 1e-4

    # --- (a2) Step >= 1 (bridge_Bq std=0.15) zero-CE isolation under checkpointing=True (Opus #90 regression!) ---
    # 100% of L_route gradient MUST go strictly to {bridge_A, bridge_Bq, lambda_q} — ZERO leak into ANY backbone param!
    wrap1, spec1, lls1, tel1, hs1 = _build_toy_m2_model("M2-c", b_total=32, init_bq_std=0.15, seed=13)
    prep1 = prepare_row(a1_row, device=torch.device("cpu"), spec=spec1, inject_active=False, route_supervision_active=True, tail_window=64)
    hs1["plan"] = prep1.injection_plan
    hs1["route_grad_scale"] = 0.2
    hs1["ga_idx"] = 0
    wrap1.zero_grad(set_to_none=True)
    ce1, _ = wrap1(
        prep1.prefix_ids, prep1.branch_ids, prep1.branch_keep_masks,
        branch_labels=prep1.branch_labels, num_rounds=2, task_weight=0.0, gradient_checkpointing=True,
    )
    ce1.backward()
    ll1 = lls1[0]
    bridge_only_ids = {id(ll1.bridge_A.weight), id(ll1.bridge_Bq.weight), id(ll1.lambda_q)}
    for pname, p in [("bridge_A", ll1.bridge_A.weight), ("bridge_Bq", ll1.bridge_Bq.weight), ("lambda_q", ll1.lambda_q)]:
        assert p.grad is not None and torch.isfinite(p.grad).all()
        assert float(p.grad.abs().max().item()) > 1e-6, f"Pure L_route at Step>=1 must train {pname}!"
    leaked: list[tuple[str, float]] = []
    for n, p in wrap1.named_parameters():
        if id(p) in bridge_only_ids:
            continue
        if p.grad is not None:
            mx = float(p.grad.abs().max().item())
            if mx > 0.0:
                leaked.append((n, mx))
    assert not leaked, f"L_route leaked gradient into {len(leaked)} non-bridge parameter(s): {leaked[:8]}"

    # --- (b) Step-1+ (bridge_Bq != 0): checkpointing=True vs checkpointing=False exact grad equivalence ---
    grads_by_ckpt: dict[bool, dict[str, torch.Tensor]] = {}
    for use_ckpt in (False, True):
        wrap, spec, lls, tel, hs = _build_toy_m2_model("M2-c", b_total=32, init_bq_std=0.15, seed=17)
        prep = prepare_row(a1_row, device=torch.device("cpu"), spec=spec, inject_active=False, route_supervision_active=True, tail_window=64)
        hs["plan"] = prep.injection_plan
        hs["route_grad_scale"] = 0.2
        hs["ga_idx"] = 0
        wrap.zero_grad(set_to_none=True)
        loss, _ = wrap(
            prep.prefix_ids, prep.branch_ids, prep.branch_keep_masks,
            branch_labels=prep.branch_labels, num_rounds=2, task_weight=1.0, gradient_checkpointing=use_ckpt,
        )
        assert torch.isfinite(loss)
        loss.backward()
        ll = lls[0]
        assert ll.merge_bias.grad is None and float(ll.merge_bias.abs().max().item()) == 0.0
        for pname, p in [("bridge_A", ll.bridge_A.weight), ("bridge_Bq", ll.bridge_Bq.weight), ("lambda_q", ll.lambda_q)]:
            assert p.grad is not None and torch.isfinite(p.grad).all()
            assert float(p.grad.abs().max().item()) > 1e-6, f"Expected nonzero grad on {pname} (ckpt={use_ckpt})"
        grads_by_ckpt[use_ckpt] = {
            "bridge_A": ll.bridge_A.weight.grad.detach().clone(),
            "bridge_Bq": ll.bridge_Bq.weight.grad.detach().clone(),
            "lambda_q": ll.lambda_q.grad.detach().clone(),
            "o_proj": ll.o_proj.weight.grad.detach().clone(),
        }
        rs = build_route_step_summary(tel, device=torch.device("cpu"))
        assert rs["route_loss"] is not None and rs["mean_cos_q1_q2"] is not None and rs["mean_cos_q1_q2"] < 0.9999

    for pname in ("bridge_A", "bridge_Bq", "lambda_q", "o_proj"):
        max_diff = float((grads_by_ckpt[True][pname] - grads_by_ckpt[False][pname]).abs().max().item())
        assert max_diff < 1e-5, f"Checkpointing mismatch on {pname}: max_diff={max_diff}"

    # --- (c) Empty G_miss NaN safety ---
    empty_row = make_dummy_smoke_rows(3, seq_len=256, vocab_size=240)[0]
    for br in empty_row["branches"]:
        br["gold_microblocks"] = []  # Empty gold set
    wrap_e, spec_e, lls_e, tel_e, hs_e = _build_toy_m2_model("M2-c", b_total=32, init_bq_std=0.1, seed=21)
    prep_e = prepare_row(empty_row, device=torch.device("cpu"), spec=spec_e, inject_active=False, route_supervision_active=True, tail_window=64)
    hs_e["plan"] = prep_e.injection_plan
    hs_e["route_grad_scale"] = 0.2
    wrap_e.zero_grad(set_to_none=True)
    loss_e, _ = wrap_e(
        prep_e.prefix_ids, prep_e.branch_ids, prep_e.branch_keep_masks,
        branch_labels=prep_e.branch_labels, num_rounds=2, task_weight=1.0, gradient_checkpointing=True,
    )
    assert torch.isfinite(loss_e)
    loss_e.backward()
    assert all((p.grad is None or torch.isfinite(p.grad).all()) for p in wrap_e.parameters())


def test_m2a_m2b_param_freezing_and_m2d_dense_comp_warmup() -> None:
    # M2-a (1R-fullFT): NO q-LoRA, unused bridge/scalars frozen
    wrap_a, spec_a, lls_a, _, _ = _build_toy_m2_model("M2-a", b_total=32, seed=3)
    groups_a, counts_a = build_optimizer_param_groups(wrap_a, spec_a, mode="train")
    assert set(counts_a.keys()) == {"backbone"}
    assert not isinstance(lls_a[0].q_proj, HeadInterleavedQLoRAProj)
    assert lls_a[0].bridge_A.weight.requires_grad is False and lls_a[0].merge_bias.requires_grad is False

    # M2-b (1R-qLoRA): HAS HeadInterleavedQLoRAProj, unused bridge/scalars frozen
    wrap_b, spec_b, lls_b, _, _ = _build_toy_m2_model("M2-b", b_total=32, seed=4)
    groups_b, counts_b = build_optimizer_param_groups(wrap_b, spec_b, mode="train")
    assert "bridge_A" in counts_b and "bridge_Bq" in counts_b and "scalars" not in counts_b
    assert isinstance(lls_b[0].q_proj, HeadInterleavedQLoRAProj)

    # M2-d: Dense-complement warmup (zero gold labels, Round 2 attends over full C(i)\S_1) gives nonzero bridge grads!
    wrap_d, spec_d, lls_d, _, hs_d = _build_toy_m2_model("M2-d", b_total=32, init_bq_std=0.1, seed=5)
    a1_row = make_dummy_smoke_rows(3, seq_len=256, vocab_size=240)[0]
    prep_d = prepare_row(a1_row, device=torch.device("cpu"), spec=spec_d, inject_active=False, route_supervision_active=False, tail_window=64)
    assert prep_d.injection_plan.active is False and prep_d.injection_plan.route_active is False
    hs_d["plan"] = prep_d.injection_plan
    hs_d["route_grad_scale"] = 0.0
    hs_d["dense_comp_active"] = True
    wrap_d.zero_grad(set_to_none=True)
    loss_d, _ = wrap_d(
        prep_d.prefix_ids, prep_d.branch_ids, prep_d.branch_keep_masks,
        branch_labels=prep_d.branch_labels, num_rounds=2, task_weight=1.0, gradient_checkpointing=True,
    )
    assert torch.isfinite(loss_d)
    loss_d.backward()
    assert lls_d[0].bridge_Bq.weight.grad is not None and float(lls_d[0].bridge_Bq.weight.grad.abs().max().item()) > 1e-6
    assert lls_d[0].bridge_A.weight.grad is not None and float(lls_d[0].bridge_A.weight.grad.abs().max().item()) > 1e-6
    assert lls_d[0].merge_bias.grad is None


def test_launch_p20_suite_m2_dry_run_cli(tmp_path: Path) -> None:
    cp = subprocess.run(
        [
            sys.executable,
            str(_REPO_ROOT / "scripts" / "launch_p20_suite.py"),
            "--suite", "m2",
            "--m2_budget", "128",
            "--m2_seeds", "42,43,44",
            "--dry_run",
            "--gpus", "3,4,5,6,7",
            "--pilot_dir", str(tmp_path / "m2_dry"),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    gs = json.loads((tmp_path / "m2_dry" / "gate_summary.json").read_text(encoding="utf-8"))
    assert gs["conda_env"] != "base"
    assert len(gs["code_sha256"]) == 64
    assert gs["metrics"]["gate_version"] == "v4.0"
    assert gs["metrics"]["final_verdict"] == "INCOMPLETE"
    train_cmds = [e["command"] for e in gs["metrics"]["execution_log"] if e["phase"] == "train"]
    assert len(train_cmds) == 9
    assert sum("--arm M2-c" in c and "--route-loss-weight 0.2" in c for c in train_cmds) == 3
    assert sum("--arm M2-a" in c and "--m2-budget 128" in c for c in train_cmds) == 3
    assert sum("--arm M2-b" in c and "--m2-budget 128" in c for c in train_cmds) == 3
    assert all("--per-group-grad-clip" not in c for c in train_cmds)


def test_per_group_grad_clip_decouples_bridge_from_gdn_backbone(tmp_path: Path) -> None:
    """Verify `--per-group-grad-clip` (Opus R11 #96/#97) decouples loop_bridge/scalars from GDN backbone norm swings."""
    def _make_groups(bb_norm: float, ba_norm: float, bq_norm: float, sc_norm: float) -> tuple[list[dict[str, Any]], dict[str, nn.Parameter]]:
        p_bb = nn.Parameter(torch.zeros(4, dtype=torch.float32))
        p_ba = nn.Parameter(torch.zeros(4, dtype=torch.float32))
        p_bq = nn.Parameter(torch.zeros(4, dtype=torch.float32))
        p_sc = nn.Parameter(torch.zeros(1, dtype=torch.float32))
        p_bb.grad = torch.tensor([bb_norm, 0.0, 0.0, 0.0], dtype=torch.float32)
        p_ba.grad = torch.tensor([ba_norm, 0.0, 0.0, 0.0], dtype=torch.float32)
        p_bq.grad = torch.tensor([bq_norm, 0.0, 0.0, 0.0], dtype=torch.float32)
        p_sc.grad = torch.tensor([sc_norm], dtype=torch.float32)
        groups = [
            {"name": "backbone", "params": [p_bb]},
            {"name": "bridge_A", "params": [p_ba]},
            {"name": "bridge_Bq", "params": [p_bq]},
            {"name": "scalars", "params": [p_sc]},
        ]
        return groups, {"bb": p_bb, "ba": p_ba, "bq": p_bq, "sc": p_sc}

    # 1. Global clip (per_group=False, P2-0* default): huge GDN norm 200.0 crushes bridge grad 0.5 by ~200x
    g_glob, p_glob = _make_groups(200.0, 0.3, 0.4, 0.0)
    gn_glob, b_glob = clip_gradients_for_step(g_glob, max_norm=1.0, per_group=False)
    assert b_glob == {} and abs(gn_glob - (200.0**2 + 0.5**2) ** 0.5) < 1e-3
    assert float(p_glob["bq"].grad.norm().item()) < 0.003  # Squashed by GDN spike!

    # 2. Per-group clip (per_group=True): GDN norm 200.0 clips backbone to 1.0, bridge (norm 0.5 <= 1.0) is UNTOUCHED!
    g_pg, p_pg = _make_groups(200.0, 0.3, 0.4, 0.0)
    ba_before = p_pg["ba"].grad.clone()
    bq_before = p_pg["bq"].grad.clone()
    gn_pg, b_pg = clip_gradients_for_step(g_pg, max_norm=1.0, per_group=True)
    assert abs(b_pg["backbone"] - 200.0) < 1e-4 and abs(b_pg["loop_bridge"] - 0.5) < 1e-4
    assert abs(gn_pg - (200.0**2 + 0.5**2) ** 0.5) < 1e-3
    assert abs(float(p_pg["bb"].grad.norm().item()) - 1.0) < 1e-5
    assert torch.equal(p_pg["ba"].grad, ba_before)
    assert torch.equal(p_pg["bq"].grad, bq_before)

    # 3. When loop_bridge itself exceeds max_norm (norm 5.0 > 1.0), it clips to 1.0 independently of small backbone (0.5)!
    g_pg2, p_pg2 = _make_groups(0.5, 3.0, 4.0, 0.0)
    bb_before2 = p_pg2["bb"].grad.clone()
    _, b_pg2 = clip_gradients_for_step(g_pg2, max_norm=1.0, per_group=True)
    assert abs(b_pg2["backbone"] - 0.5) < 1e-4 and abs(b_pg2["loop_bridge"] - 5.0) < 1e-4
    assert torch.equal(p_pg2["bb"].grad, bb_before2)  # Backbone untouched!
    assert abs(float(p_pg2["ba"].grad[0].item()) - 0.6) < 1e-5  # Relative A/Bq direction preserved!
    assert abs(float(p_pg2["bq"].grad[0].item()) - 0.8) < 1e-5

    # 4. Launcher forwards --per-group-grad-clip cleanly to all M2 arms when requested
    jobs = build_m2_matrix(pilot_dir=tmp_path, m2_budget=128, seeds=(42, 43, 44), per_group_grad_clip=True)
    cmd = build_train_command(jobs[0], gpus=[3, 4, 5, 6, 7], data_dir=tmp_path, pilot_dir=tmp_path, model_id="Qwen/Qwen3.5-4B", grad_accum=2, master_port=29510)
    assert "--per-group-grad-clip" in cmd


# ==============================================================================
# 5. RecSA Score-Side Complement KL (`L_score_KL`), `L_shift`, & Stage-1 Warmup
# ==============================================================================


def test_recsa_score_kl_self_exact_isolation_no_x_conflict_and_ckpt_parity() -> None:
    """Verify `#99/#102`:
    1. Under `self_exact`, `L_score_KL` fires ONLY on random non-answer positions `R` (A1 & R1) and EXCLUDES task `X` (zero conflict with `L_route`!).
    2. At Step >= 1 (`B_q std=0.15`, `CE=0`), `L_route + L_score_KL + L_shift` leaks **0** gradient to ANY backbone param.
    3. `gradient_checkpointing=True` vs `False` matches to `< 1e-5` across all params with zero telemetry double-counting.
    """
    rows = make_dummy_smoke_rows(6, seq_len=384, vocab_size=240)
    a1_row = rows[0]  # Forked A1 (s_fork=128, branch_len=256 -> q_abs up to 383 >= 256!)
    r1_row = rows[2]  # Unforked R1 (general retention bucket)

    # --- (a) Zero backbone grad leak under L_route + L_score_KL(self_exact) + L_shift at Step>=1 (CE=0) ---
    wrap, spec, lls, tel, hs = _build_toy_m2_model("M2-c", b_total=32, init_bq_std=0.15, seed=71)
    hs["route_grad_scale"] = 0.2
    hs["route_kl_grad_scale"] = 0.5
    hs["route_shift_grad_scale"] = 0.1
    hs["route_kl_teacher"] = "self_exact"
    hs["route_kl_rand_queries"] = 16
    hs["route_kl_min_pos"] = 256
    hs["step"] = 3
    hs["seed"] = 42

    wrap.zero_grad(set_to_none=True)
    for ga_i, row in enumerate((a1_row, r1_row)):
        prep = prepare_row(
            row,
            device=torch.device("cpu"),
            spec=spec,
            inject_active=False,
            route_supervision_active=True,
            tail_window=128,
        )
        hs["ga_idx"] = ga_i
        hs["plan"] = prep.injection_plan
        loss, _ = wrap(
            prep.prefix_ids,
            prep.branch_ids,
            prep.branch_keep_masks,
            branch_labels=prep.branch_labels,
            prefix_labels=prep.prefix_labels,
            num_rounds=2,
            task_weight=0.0,  # Pure L_route + L_score_KL + L_shift (zero CE!)
            gradient_checkpointing=True,
        )
        assert torch.isfinite(loss)
        loss.backward()

    rs = build_route_step_summary(tel, device=torch.device("cpu"))
    assert rs["route_loss"] is not None and rs["route_valid_count"] > 0
    assert rs["route_kl_rand"] is not None and rs["route_kl_rand_count"] > 0
    # Strict #102 invariant: self_exact MUST exclude task positions X (zero conflict with L_route!)
    assert rs["route_kl_task"] is None and rs["route_kl_task_count"] == 0
    # R1 (ga=1) MUST also receive R-position KL anchoring!
    assert (1, lls[0].layer_idx) in tel.route_kl_rand_stats
    assert rs["route_shift"] is not None and rs["route_shift"] > 0.0
    # Position-selective cosine telemetry (#109a): BOTH X (task answer) & R (non-answer) populated!
    assert rs["mean_cos_q1_q2"] is not None
    assert rs["mean_cos_q1_q2_X"] is not None and rs["mean_cos_q1_q2_R"] is not None
    assert (0, lls[0].layer_idx) in tel.cos_x_stats and (1, lls[0].layer_idx) not in tel.cos_x_stats
    assert (0, lls[0].layer_idx) in tel.cos_r_stats and (1, lls[0].layer_idx) in tel.cos_r_stats
    # Padded-branch defensive guard (#110): `_sample_route_kl_rand_positions` strictly excludes lp >= max_local_pos
    q_lp_pad = torch.arange(100, 120, dtype=torch.long)
    sampled_pad = _sample_route_kl_rand_positions(
        q_local_pos=q_lp_pad, s_fork=256, inj_span=None, max_rand=32, min_pos=256, min_remote_pos=72, rng_seed=0, max_local_pos=110
    )
    assert sampled_pad.numel() == 10 and int(q_lp_pad[sampled_pad].max().item()) == 109

    bridge_tags = (".self_attn.bridge_A.", ".self_attn.bridge_Bq.", ".self_attn.bridge_P.", ".self_attn.lambda_q")
    leaked: list[str] = []
    bridge_nonzero = 0
    for name, param in wrap.named_parameters():
        is_bridge = any(t in name or name.endswith(t) for t in bridge_tags)
        if is_bridge:
            assert param.grad is not None and torch.isfinite(param.grad).all()
            if float(param.grad.abs().max().item()) > 1e-7:
                bridge_nonzero += 1
        else:
            if param.grad is not None and float(param.grad.abs().max().item()) > 0.0:
                leaked.append(f"{name}:{float(param.grad.abs().max().item()):.2e}")
    assert not leaked, f"Backbone gradient leak under L_route+L_score_KL+L_shift: {leaked}"
    assert bridge_nonzero == 3, f"Expected all 3 bridge params (A, Bq, lambda_q) nonzero, got {bridge_nonzero}"

    # --- (b) Exact gradient_checkpointing=True vs False parity (< 1e-5) with task_weight=1.0 ---
    grads_by_ckpt: dict[bool, dict[str, torch.Tensor]] = {}
    tel_by_ckpt: dict[bool, dict[str, Any]] = {}
    for use_ckpt in (False, True):
        w_c, sp_c, lls_c, t_c, hs_c = _build_toy_m2_model("M2-c", b_total=32, init_bq_std=0.15, seed=72)
        hs_c["route_grad_scale"] = 0.2
        hs_c["route_kl_grad_scale"] = 0.5
        hs_c["route_shift_grad_scale"] = 0.1
        hs_c["route_kl_teacher"] = "self_exact"
        hs_c["route_kl_rand_queries"] = 16
        hs_c["route_kl_min_pos"] = 256
        hs_c["step"] = 5
        hs_c["seed"] = 99
        w_c.zero_grad(set_to_none=True)
        for ga_i, row in enumerate((a1_row, r1_row)):
            prep = prepare_row(
                row,
                device=torch.device("cpu"),
                spec=sp_c,
                inject_active=False,
                route_supervision_active=True,
                tail_window=128,
            )
            hs_c["ga_idx"] = ga_i
            hs_c["plan"] = prep.injection_plan
            loss, _ = w_c(
                prep.prefix_ids,
                prep.branch_ids,
                prep.branch_keep_masks,
                branch_labels=prep.branch_labels,
                prefix_labels=prep.prefix_labels,
                num_rounds=2,
                task_weight=1.0,
                gradient_checkpointing=use_ckpt,
            )
            (loss / 2.0).backward()
        grads_by_ckpt[use_ckpt] = {
            n: p.grad.detach().clone() for n, p in w_c.named_parameters() if p.grad is not None
        }
        tel_by_ckpt[use_ckpt] = build_route_step_summary(t_c, device=torch.device("cpu"))

    assert set(grads_by_ckpt[True].keys()) == set(grads_by_ckpt[False].keys())
    max_diff_all = max(
        float((grads_by_ckpt[True][n] - grads_by_ckpt[False][n]).abs().max().item())
        for n in grads_by_ckpt[True]
    )
    assert max_diff_all < 1e-5, f"Checkpointing parity mismatch across params: max_diff={max_diff_all}"
    assert tel_by_ckpt[True] == tel_by_ckpt[False]


def test_recsa_score_kl_teacher_ckpt_reference_math_and_nan_safety() -> None:
    """Verify frozen `teacher_ckpt` mode (`R` + `10x` deep-layer `X` with `gold_mass >= 0.05` filter),
    exact reference KL match, and zero-NaN safety when complement mass `< 1e-4`.
    """
    from scripts.train_p20_pilot import RowInjectionPlan

    # --- (a) Exact reference KL math + gold-mass filter + <1e-4 complement-mass NaN safety ---
    torch.manual_seed(123)
    h_kv, g_grp, n_sub, d_h, seq_k, r_blk = 2, 2, 16, 8, 64, 4
    num_blks = seq_k // r_blk  # 16
    q2 = torch.randn(1, h_kv * g_grp, n_sub, d_h, requires_grad=True)
    q1 = torch.randn(1, h_kv * g_grp, n_sub, d_h)
    k = torch.randn(1, h_kv, seq_k, d_h)
    avail = torch.zeros(1, h_kv, n_sub, num_blks, dtype=torch.bool)
    avail[:, :, :, 2:10] = True  # Legal complement C(i) \ S_1
    q_local = torch.arange(n_sub, dtype=torch.long)
    plan = RowInjectionPlan(
        route_active=True,
        is_task_bucket=True,
        branch_inj_spans=((12, 16),),
        branch_route_gold_blocks=((4, 5),),
        branch_valid_lens=(n_sub,),
        s_fork=256,
    )

    # 1. Complement mass < 1e-4 on ALL rows -> returns (None, None, 0, None, 0), zero NaNs!
    tiny_mass = torch.full((h_kv, 4, num_blks), 1e-7, dtype=torch.float32)
    tcache_tiny = {
        "rand": {(3, 0): (torch.tensor([0, 1, 2, 3]), tiny_mass)},
        "task_deep": {0: (torch.tensor([12, 13, 14, 15]), tiny_mass)},
    }
    kl_none, r_m, r_c, t_m, t_c = _compute_route_score_kl(
        q_2_route=q2, q_1_det=q1, k_full_det=k, avail_mask=avail, q_local_pos=q_local,
        plan=plan, layer_idx=3, r_block=r_blk, n_sink=4, w_local=16, scaling=d_h ** -0.5,
        num_kv_heads=h_kv, num_kv_groups=g_grp, teacher_mode="teacher_ckpt",
        teacher_cache=tcache_tiny, min_comp_mass=1e-4, task_min_gold_mass=0.05,
    )
    assert kl_none is None and r_m is None and r_c == 0 and t_m is None and t_c == 0

    # 2. High gold mass (>= 0.05) on X vs low gold mass (< 0.05) filter + exact scalar KL reference
    mass_r = torch.zeros(h_kv, 2, num_blks)
    mass_r[:, :, 2:6] = 0.25  # comp_tot = 1.0 >= 1e-4
    mass_t_high = torch.zeros(h_kv, 2, num_blks)
    mass_t_high[:, :, 4] = 0.60  # gold block 4 -> gold_mass = 0.60 >= 0.05
    mass_t_high[:, :, 7] = 0.40
    mass_t_low = torch.zeros(h_kv, 2, num_blks)
    mass_t_low[:, :, 4] = 0.01  # gold block 4 -> gold_mass = 0.01 < 0.05 (must filter out!)
    mass_t_low[:, :, 7] = 0.99

    tcache_low = {
        "rand": {(3, 0): (torch.tensor([0, 1]), mass_r)},
        "task_deep": {0: (torch.tensor([12, 13]), mass_t_low)},
    }
    kl_low, r_m_l, r_c_l, t_m_l, t_c_l = _compute_route_score_kl(
        q_2_route=q2, q_1_det=q1, k_full_det=k, avail_mask=avail, q_local_pos=q_local,
        plan=plan, layer_idx=3, r_block=r_blk, n_sink=4, w_local=16, scaling=d_h ** -0.5,
        num_kv_heads=h_kv, num_kv_groups=g_grp, teacher_mode="teacher_ckpt",
        teacher_cache=tcache_low, task_mult=10.0, task_min_gold_mass=0.05,
    )
    assert kl_low is not None and r_c_l == 4 and t_c_l == 0 and t_m_l is None

    tcache_high = {
        "rand": {(3, 0): (torch.tensor([0, 1]), mass_r)},
        "task_deep": {0: (torch.tensor([12, 13]), mass_t_high)},
    }
    kl_hi, r_m_h, r_c_h, t_m_h, t_c_h = _compute_route_score_kl(
        q_2_route=q2, q_1_det=q1, k_full_det=k, avail_mask=avail, q_local_pos=q_local,
        plan=plan, layer_idx=3, r_block=r_blk, n_sink=4, w_local=16, scaling=d_h ** -0.5,
        num_kv_heads=h_kv, num_kv_groups=g_grp, teacher_mode="teacher_ckpt",
        teacher_cache=tcache_high, task_mult=10.0, task_min_gold_mass=0.05,
    )
    assert kl_hi is not None and r_c_h == 4 and t_c_h == 4 and r_m_h is not None and t_m_h is not None
    expected_weighted = (4 * r_m_h + 10.0 * 4 * t_m_h) / (4 + 10.0 * 4)
    assert abs(float(kl_hi.item()) - expected_weighted) < 1e-5
    kl_hi.backward()
    assert q2.grad is not None and torch.isfinite(q2.grad).all() and float(q2.grad.abs().max().item()) > 1e-6

    # --- (b) End-to-end frozen teacher_ckpt capture + student hook integration (zero backbone leak!) ---
    wrap_s, spec_s, lls_s, tel_s, hs_s = _build_toy_m2_model("M2-c", b_total=32, init_bq_std=0.15, seed=81)
    wrap_t, _, lls_t, _, _ = _build_toy_m2_model("M2-a", b_total=32, seed=82)
    teacher_model = wrap_t.causal_lm.eval()
    for p in teacher_model.parameters():
        p.requires_grad = False
    t_state = _install_teacher_capture_hooks(lls_t)
    t_layers = [ll.layer_idx for ll in lls_t]

    a1_row = make_dummy_smoke_rows(3, seq_len=384, vocab_size=240)[0]
    prep = prepare_row(
        a1_row, device=torch.device("cpu"), spec=spec_s, inject_active=False, route_supervision_active=True, tail_window=128
    )
    tcache = extract_teacher_kl_cache(
        teacher_model, t_state, t_layers, prep, rand_queries=16, min_pos=256, deep_agg="max", rng_seed_base=777
    )
    assert len(tcache["rand"]) == 4 and len(tcache["task_deep"]) == 4

    hs_s["plan"] = prep.injection_plan
    hs_s["route_grad_scale"] = 0.2
    hs_s["route_kl_grad_scale"] = 0.5
    hs_s["route_kl_teacher"] = "teacher_ckpt"
    hs_s["teacher_cache"] = tcache
    hs_s["route_kl_task_min_gold_mass"] = 0.0  # Allow toy random teacher weights to exercise X path end-to-end
    wrap_s.zero_grad(set_to_none=True)
    loss_s, _ = wrap_s(
        prep.prefix_ids, prep.branch_ids, prep.branch_keep_masks,
        branch_labels=prep.branch_labels, num_rounds=2, task_weight=0.0, gradient_checkpointing=True,
    )
    loss_s.backward()
    rs_s = build_route_step_summary(tel_s, device=torch.device("cpu"))
    assert rs_s["route_kl_rand"] is not None and rs_s["route_kl_rand_count"] > 0
    assert rs_s["route_kl_task"] is not None and rs_s["route_kl_task_count"] > 0
    # Zero non-bridge gradient leak!
    bridge_tags = (".self_attn.bridge_A.", ".self_attn.bridge_Bq.", ".self_attn.bridge_P.", ".self_attn.lambda_q")
    for n, p in wrap_s.named_parameters():
        if not any(t in n or n.endswith(t) for t in bridge_tags):
            assert p.grad is None or float(p.grad.abs().max().item()) == 0.0, f"Leak on {n}"

    # Shift loss sanity check: constant shift > 0, zero-mean shift == 0, n_sub < 2 returns (None, 0)
    q1_u = torch.ones(1, 4, 2, 8)
    q2_const = q1_u + 0.5
    sh_c, cnt_c = _compute_route_shift_loss(q2_const, q1_u)
    assert sh_c is not None and cnt_c == 2 and abs(float(sh_c.item()) - 0.25) < 1e-5
    q2_zmean = q1_u + torch.tensor([1.0, -1.0, 1.0, -1.0]).view(1, 4, 1, 1)
    sh_z, _ = _compute_route_shift_loss(q2_zmean, q1_u)
    assert sh_z is not None and abs(float(sh_z.item())) < 1e-6
    assert _compute_route_shift_loss(q2_const[:, :1], q1_u[:, :1]) == (None, 0)


def test_init_backbone_from_and_stage1_frozen_backbone_warmup(tmp_path: Path) -> None:
    """Verify `--init-backbone-from` preserves fresh bridge init and `--freeze-backbone-steps` freezes backbone with 0 drift."""
    # 1. Save a toy M2-a checkpoint with modified backbone weights
    wrap_a, spec_a, lls_a, _, _ = _build_toy_m2_model("M2-a", b_total=32, seed=91)
    with torch.no_grad():
        lls_a[0].k_proj.weight.add_(0.25)
        lls_a[0].bridge_Bq.weight.fill_(7.77)  # Must NOT leak into M2-c via --init-backbone-from!
    ckpt_dir = tmp_path / "m2a_ckpt"
    save_p20_checkpoint(
        wrap_a, ckpt_dir=ckpt_dir, spec=spec_a, loop_config=build_loop_config(spec_a),
        patched_layers=[3], model_id="toy", base_model_sha="toysha", seed=91, step=10,
        mode="train", use_fsdp=False, rank=0, num_heads=4, head_dim=16,
    )

    # 2. Load backbone-only into fresh M2-c model: backbone matches M2-a, bridge_Bq stays exact 0.0!
    wrap_c, spec_c, lls_c, _, _ = _build_toy_m2_model("M2-c", b_total=32, seed=92)
    stats = load_backbone_weights_from_checkpoint(wrap_c.causal_lm, ckpt_dir)
    assert stats["loaded_backbone_tensors"] > 10 and stats["skipped_loop_tensors"] > 0
    assert torch.allclose(lls_c[0].k_proj.weight.float(), lls_a[0].k_proj.weight.bfloat16().float(), atol=1e-6)
    assert float(lls_c[0].bridge_Bq.weight.abs().max().item()) == 0.0

    # 3. Verify Stage-1 frozen-backbone warmup (2-step CPU main() smoke with real 4L Qwen3.5-4B, freeze_backbone_steps=2, max_steps=2):
    #    backbone_max_delta MUST be exact 0.0 while bridge_Bq updates cleanly!
    out_stage1 = tmp_path / "m2c_stage1_frozen"
    subprocess.run(
        [
            sys.executable,
            str(_REPO_ROOT / "scripts" / "train_p20_pilot.py"),
            "--arm", "M2-c",
            "--dummy-smoke",
            "--no-fsdp",
            "--num-layers-override", "4",
            "--seq-len-override", "384",
            "--m2-budget", "32",
            "--max-steps", "2",
            "--grad-accum", "1",
            "--save-steps", "2",
            "--log-interval", "1",
            "--route-loss-weight", "0.2",
            "--route-kl-weight", "0.5",
            "--route-shift-weight", "0.1",
            "--route-kl-rand-queries", "8",
            "--freeze-backbone-steps", "2",
            "--per-group-grad-clip",
            "--output-dir", str(out_stage1),
        ],
        check=True,
        capture_output=True,
        text=True,
        env={**dict(__import__("os").environ), "CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1"},
    )
    s1_summary = json.loads((out_stage1 / "summary.json").read_text(encoding="utf-8"))
    s1_metrics = s1_summary["metrics"]
    assert s1_metrics["backbone_max_delta"] == 0.0, f"Expected exact 0.0 backbone drift, got {s1_metrics['backbone_max_delta']}"
    assert "backbone" not in s1_metrics["trainable_param_counts"]  # Full frozen path omits backbone from optimizer!
    assert s1_metrics["freeze_backbone_steps"] == 2 and s1_metrics["disable_t3_mix"] is True
    m_lines = [json.loads(x) for x in (out_stage1 / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    assert len(m_lines) == 2
    assert all(r["backbone_frozen"] is True for r in m_lines)
    assert any(r["route_kl_rand"] is not None for r in m_lines)
    assert all(r["route_kl_task"] is None for r in m_lines)  # self_exact excludes X!
    # Verify bridge_Bq actually moved away from 0.0!
    ckpt_sd = torch.load(out_stage1 / "ckpt_step_2" / "model.pt", map_location="cpu", weights_only=True)
    bq_norm = float(ckpt_sd["model.layers.3.self_attn.bridge_Bq.weight"].float().abs().max().item())
    assert bq_norm > 1e-6, f"Expected bridge_Bq to update during frozen Stage-1 warmup, got max={bq_norm}"

    # 4. Also verify partial freeze (freeze_backbone_steps=1, max_steps=2) + RecSA Stage-2 knobs:
    #    --stage2-route-loss-mult 0.0 + --bridge-lr 5e-4 + --stage2-bridge-lr 5e-5!
    out_2stage = tmp_path / "m2c_2stage"
    subprocess.run(
        [
            sys.executable,
            str(_REPO_ROOT / "scripts" / "train_p20_pilot.py"),
            "--arm", "M2-d",
            "--dummy-smoke",
            "--no-fsdp",
            "--num-layers-override", "4",
            "--seq-len-override", "384",
            "--m2-budget", "32",
            "--max-steps", "2",
            "--grad-accum", "1",
            "--save-steps", "2",
            "--log-interval", "1",
            "--route-loss-weight", "0.2",
            "--route-kl-weight", "0.2",
            "--route-kl-rand-queries", "8",
            "--freeze-backbone-steps", "1",
            "--stage2-route-loss-mult", "0.0",
            "--bridge-lr", "5e-4",
            "--stage2-bridge-lr", "5e-5",
            "--output-dir", str(out_2stage),
        ],
        check=True,
        capture_output=True,
        text=True,
        env={**dict(__import__("os").environ), "CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1"},
    )
    s2_summary = json.loads((out_2stage / "summary.json").read_text(encoding="utf-8"))
    s2_lines = [json.loads(x) for x in (out_2stage / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    assert s2_lines[0]["backbone_frozen"] is True and s2_lines[1]["backbone_frozen"] is False
    assert s2_lines[0]["loss"] == 0.0 and s2_lines[1]["loss"] > 0.0  # Pure Stage-1 bridge warmup (CE=0) -> Stage-2 CE!
    assert s2_lines[0]["route_loss"] is not None and s2_lines[1]["route_loss"] is None  # stage2-route-loss-mult=0.0!
    assert s2_lines[0]["route_kl_rand"] is not None and s2_lines[1]["route_kl_rand"] is None
    assert s2_lines[0]["group_grad_norms"]["backbone"] == 0.0  # Cleared cleanly before clip & step!
    assert s2_lines[1]["group_grad_norms"]["backbone"] > 0.0
    assert s2_summary["metrics"]["backbone_max_delta"] > 0.0
    assert s2_summary["metrics"]["stage2_route_loss_mult"] == 0.0
    assert s2_summary["metrics"]["bridge_lr"] == 5e-4 and s2_summary["metrics"]["stage2_bridge_lr"] == 5e-5

    # 5. Pure T=2 check on M2-c even at step=200 (default disable_t3_mix=True for M2-*)
    assert sample_round_config(200, spec_c, 42) == (2, (16, 16))
    assert sample_round_config(200, get_arm_spec("P2-0a"), 42, disable_t3_mix=True) == (2, (256, 256))


def test_eval_p20_pilot_v4_m2_suite_causal_coverage_and_launcher_wiring(tmp_path: Path) -> None:
    """Verify patched `eval_p20_pilot.py` v4.0 M2 suite: repro_meta, loop-off, partition-identity,
    gold-hop coverage, conditional-omega AUROC, vt_v2_id/ood, full-IFEval, secondary budget, and base dense-guardrail protection.
    """
    # 1. Repro metadata fix (R12): conda_env != base & 64-char code_sha256
    rm = eval_collect_repro_metadata(
        command=["python", "eval_p20_pilot.py"], seed=42, wall_time_sec=1.0, metrics={}, cuda_visible_devices="", gpu_info_override=[]
    )
    assert rm["conda_env"] != "base" and len(rm["code_sha256"]) == 64

    # 2. CLEAN/POLLUTED topology classifier & conditional omega AUROC helper
    clean_row = {"chain_entities": ["A", "B", "C"], "relations": ["r1", "r2"]}
    assert classify_vt_row_clean_polluted(clean_row, "Record: A [r1] => B. Record: B [r2] => C. Record: A [r3] => X.") == (True, False)
    assert classify_vt_row_clean_polluted(clean_row, "Record: A [r1] => B. Record: B [r2] => C. Record: A [r3] => X. Record: X [r4] => Y.") == (False, True)
    assert compute_conditional_omega_auroc(
        [{"s2_hits_new_gold_hop": 1, "one_minus_omega": 0.9}, {"s2_hits_new_gold_hop": 0, "one_minus_omega": 0.1}]
    )["auroc"] == 1.0

    # 3. Synthetic tiny M2 eval dir on CPU with toy 4-layer M2-c model
    eval_dir = tmp_path / "m2_data" / "eval"
    eval_dir.mkdir(parents=True)

    def _dump(name: str, rows: list[dict[str, Any]]) -> None:
        with (eval_dir / name).open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

    def _make_vt(prefix: str, hops_list: list[int]) -> list[dict[str, Any]]:
        out = []
        for idx, h in enumerate(hops_list):
            ids = [10 + ((idx * 13 + t) % 200) for t in range(192)]
            out.append(
                {
                    "row_id": f"{prefix}_{idx:03d}",
                    "hops": h,
                    "cluster_id": f"cl_{idx}",
                    "prompt_len": 192,
                    "input_ids": ids,
                    "answer": "tok",
                    "chain_entities": ["E0", "E1", "E2"],
                    "relations": ["r0", "r1"],
                    "gold_microblocks": [2, 3, 6, 7],
                    "gold_hop_microblocks": [[2, 3], [6, 7]],
                    "topology_family": "symmetric_k44_dag",
                }
            )
        return out

    _dump("vt_final_800.jsonl", _make_vt("vtf", [5, 6]))
    _dump("vt_v2_id_400.jsonl", _make_vt("v2i", [5, 10]))
    _dump("vt_v2_ood_400.jsonl", _make_vt("v2o", [6, 11]))
    _dump(
        "musique_16k_256.jsonl",
        [
            {
                "row_id": "mus_0",
                "cluster_id": "m0",
                "hops": 3,
                "prompt_len": 192,
                "input_ids": [12 + (t % 200) for t in range(192)],
                "question": "q?",
                "answer": "tok",
                "answer_aliases": [],
                "gold_microblocks": [2, 5],
                "gold_hop_microblocks": [[2], [5]],
            }
        ],
    )
    _dump(
        "guardrails_full_ifeval541.jsonl",
        [
            {"row_id": "g_0", "benchmark": "gsm8k", "gold_answer": "42", "prompt_ids": [15, 16, 17, 18]},
            {
                "row_id": "i_0",
                "benchmark": "ifeval",
                "key": 1000,
                "prompt": "Say hello.",
                "instruction_id_list": ["length_constraints:number_words"],
                "kwargs": [{"relation": "at least", "num_words": 1}],
                "prompt_ids": [15, 16, 17, 18],
            },
        ],
    )

    class _DummyTok:
        eos_token_id = 2
        pad_token_id = 0

        def convert_tokens_to_ids(self, tok_s: str) -> int:
            return 2

        def decode(self, ids: Any, skip_special_tokens: bool = True) -> str:
            return "Record: E0 [r0] => E1. Record: E1 [r1] => E2. tok"

    wrap_c, spec_c, lls_c, _, _ = _build_toy_m2_model("M2-c", b_total=32, init_bq_std=0.15, seed=97)
    # Unwrap PrefixForkLayer for HF generate/eval path
    for i in range(len(wrap_c.causal_lm.model.layers)):
        wrap_c.causal_lm.model.layers[i] = wrap_c.causal_lm.model.layers[i].layer
    eval_model = wrap_c.causal_lm.eval()
    bq_before = lls_c[0].bridge_Bq.weight.detach().clone()
    lam_before = lls_c[0].lambda_q.detach().clone()

    shard_res = run_eval_shard(
        model=eval_model,
        tok=_DummyTok(),
        eval_dir=eval_dir,
        benchmarks=["vt_final", "vt_v2_id", "vt_v2_ood", "musique", "guardrails"],
        shard_idx=0,
        num_shards=1,
        device=torch.device("cpu"),
        tail_window=64,
        prefill_chunk_size=128,
        long_batch_size=2,
        short_batch_size=2,
        vt_max_new_tokens=2,
        musique_max_new_tokens=2,
        gsm8k_max_new_tokens=2,
        ifeval_max_new_tokens=2,
        eval_suite="m2",
        eval_budget=32,
        secondary_budget=64,
        identity_max_items=2,
    )
    shard_res["loop_geometry"] = {"arm": "M2-c", "seed": 42, "step": 240, "base_model_sha": "toysha"}

    # Reversible intervention check: bridge_Bq, lambda_q, mode, B_total restored bit-for-bit!
    assert torch.equal(lls_c[0].bridge_Bq.weight, bq_before)
    assert torch.equal(lls_c[0].lambda_q, lam_before)
    assert lls_c[0].mode == "disjoint_loop_sparse" and lls_c[0].num_rounds == 2 and lls_c[0].B_total == 32

    assert len(shard_res["vt_final"]) == 2 and len(shard_res["vt_final_loop_off"]) == 2 and len(shard_res["vt_final_identity"]) == 2
    assert len(shard_res["vt_v2_id"]) == 2 and len(shard_res["vt_v2_id_loop_off"]) == 2
    assert len(shard_res["vt_v2_ood"]) == 2 and len(shard_res["vt_v2_ood_loop_off"]) == 2
    assert len(shard_res["vt_final_coverage"]) == 2 and len(shard_res["vt_final_identity_coverage"]) == 2
    assert len(shard_res["conditional_omega_records"]) >= 2
    assert shard_res["secondary_budget"] is not None and shard_res["secondary_budget"]["budget"] == 64
    assert len(shard_res["secondary_budget"]["vt_v2_id"]) == 2 and len(shard_res["secondary_budget"]["vt_v2_id_loop_off"]) == 2

    # Merge & persist -> verify load_pilot_arm_evals_for_step & build_gate_summary read all M2 files seamlessly!
    pilot_root = tmp_path / "m2_pilot"
    eval_out = pilot_root / "M2-c_B32_seed42" / "eval_step_240"
    import argparse

    dummy_args = argparse.Namespace(
        checkpoint=str(pilot_root / "M2-c_B32_seed42" / "ckpt_step_240"),
        eval_suite="m2",
        eval_budget=32,
        seed=42,
        base_model_id="Qwen/Qwen3.5-4B",
    )
    summary = _merge_and_write_eval_outputs(shard_datas=[shard_res], out_dir=eval_out, args=dummy_args, wall_time_sec=1.5)
    assert summary["conda_env"] != "base" and len(summary["code_sha256"]) == 64
    m = summary["metrics"]
    assert "vt_final_loop_off" in m and "vt_final_identity" in m
    assert "topology_slices" in m["vt_final"]
    assert "acc_k_9_to_12" in m["vt_v2_id"] and "acc_k_9_to_12" in m["vt_v2_ood"]
    assert "union_gold_hop_coverage_delta_vs_identity" in m
    assert "mean_cos_q1_q2" in m and "secondary_budget_eval" in m
    assert (eval_out / "vt_final_loop_off_preds.jsonl").is_file()
    assert (eval_out / "conditional_omega_records.jsonl").is_file()

    loaded = load_pilot_arm_evals_for_step(pilot_root, step=240)
    assert "M2-c" in loaded and len(loaded["M2-c"]) == 1
    run_rec = loaded["M2-c"][0]
    assert len(run_rec["vt_loop_off_preds"]) == 2 and len(run_rec["vt_v2_id_preds"]) == 2 and len(run_rec["conditional_omega_records"]) >= 2

    # Verify launcher build_eval_command forwards M2 eval flags cleanly
    ecmd = build_eval_command(
        checkpoint="base", out_dir=pilot_root / "base_eval", gpus=[3, 4, 5, 6, 7],
        data_dir=tmp_path / "m2_data", model_id="Qwen/Qwen3.5-4B", seed=42,
        eval_suite="m2", eval_budget=64, secondary_budget=128,
    )
    ecmd_s = " ".join(ecmd)
    assert "--eval_suite m2" in ecmd_s and "--eval_budget 64" in ecmd_s and "--secondary_budget 128" in ecmd_s

    # Verify P0-1 dual-protocol base_model guardrails: runs BOTH matched dense (guardrails_dense / guardrails)
    # AND matched one_shot_sparse @ B=32 (guardrails_sparse), NEVER disjoint_loop_sparse!
    observed_modes: list[str] = []
    orig_fwd = lls_c[0].forward

    def _spy_fwd(*a: Any, **kw: Any) -> Any:
        observed_modes.append(str(lls_c[0].mode))
        return orig_fwd(*a, **kw)

    lls_c[0].forward = _spy_fwd  # type: ignore[method-assign]
    try:
        base_g_res = run_eval_shard(
            model=eval_model, tok=_DummyTok(), eval_dir=eval_dir, benchmarks=["guardrails"],
            shard_idx=0, num_shards=1, device=torch.device("cpu"), tail_window=64, prefill_chunk_size=128,
            short_batch_size=2, gsm8k_max_new_tokens=1, ifeval_max_new_tokens=1,
            eval_suite="m2", eval_budget=32, is_base_model=True,
        )
    finally:
        lls_c[0].forward = orig_fwd  # type: ignore[method-assign]
    assert "dense" in observed_modes and "one_shot_sparse" in observed_modes
    assert all(md in ("dense", "one_shot_sparse") for md in observed_modes)
    assert len(base_g_res["guardrails_dense"]) == 2 and len(base_g_res["guardrails_sparse"]) == 2
    assert base_g_res["guardrails"] == base_g_res["guardrails_dense"]


# ==============================================================================
# 7. Probe 1A (`M2-dense` + `vt_reg_k24_id_400`) & Probe 1B (`MuSiQue` Causal)
# ==============================================================================


def test_m2_dense_arm_prefix_fork_checkpoint_and_per_group_clip(tmp_path: Path) -> None:
    """Verify `--arm M2-dense`:
    1. Pure dense `T=1` arm spec (`backbone_lr=2.5e-6`, NO bridge/LoRA/injection/route_loss).
    2. Only `backbone` trainable; bridge/scalar params frozen; `--per-group-grad-clip` safe.
    3. Exact gradient equivalence under `PrefixForkLayer` with `gradient_checkpointing=True` vs `False`.
    4. Saves valid `loop_geometry.json` (`loop_config.mode == 'dense'`) accepted by `validate_loop_geometry`.
    """
    spec = get_arm_spec("M2-dense", m2_budget=64)
    assert spec.mode == "dense" and spec.num_rounds == 1
    assert spec.backbone_lr == 2.5e-6
    assert spec.use_q_lora is False and spec.allow_injection is False and spec.allow_t3_mix is False
    assert spec.freeze_merge_bias is True and spec.default_route_loss_weight == 0.0

    a1_row = make_dummy_smoke_rows(3, seq_len=256, vocab_size=240)[0]
    grads_by_ckpt: dict[bool, dict[str, torch.Tensor]] = {}
    for use_ckpt in (False, True):
        wrap, spec_m, lls, _, hs = _build_toy_m2_model("M2-dense", b_total=32, seed=41)
        groups, counts = build_optimizer_param_groups(wrap, spec_m, mode="train")
        assert set(counts.keys()) == {"backbone"}
        assert abs(float(groups[0]["lr"]) - 2.5e-6) < 1e-12
        ll = lls[0]
        assert ll.mode == "dense" and ll.num_rounds == 1
        assert not isinstance(ll.q_proj, HeadInterleavedQLoRAProj)
        assert ll.bridge_A.weight.requires_grad is False and ll.bridge_Bq.weight.requires_grad is False
        assert ll.lambda_q.requires_grad is False and ll.merge_bias.requires_grad is False

        prep = prepare_row(
            a1_row,
            device=torch.device("cpu"),
            spec=spec_m,
            inject_active=True,
            route_supervision_active=True,
            tail_window=64,
        )
        assert prep.injection_plan.active is False
        assert prep.injection_plan.route_active is False

        hs["plan"] = prep.injection_plan
        hs["route_grad_scale"] = 0.0
        wrap.zero_grad(set_to_none=True)
        loss, _ = wrap(
            prep.prefix_ids,
            prep.branch_ids,
            prep.branch_keep_masks,
            branch_labels=prep.branch_labels,
            num_rounds=1,
            task_weight=1.0,
            gradient_checkpointing=use_ckpt,
        )
        assert torch.isfinite(loss)
        loss.backward()

        assert ll.bridge_A.weight.grad is None and ll.bridge_Bq.weight.grad is None
        assert ll.lambda_q.grad is None and ll.merge_bias.grad is None
        for pname, p in [("q_proj", ll.q_proj.weight), ("k_proj", ll.k_proj.weight), ("o_proj", ll.o_proj.weight)]:
            assert p.grad is not None and torch.isfinite(p.grad).all()
            assert float(p.grad.abs().max().item()) > 1e-6, f"Expected nonzero grad on {pname}"
        grads_by_ckpt[use_ckpt] = {
            "q_proj": ll.q_proj.weight.grad.detach().clone(),
            "k_proj": ll.k_proj.weight.grad.detach().clone(),
            "o_proj": ll.o_proj.weight.grad.detach().clone(),
        }

        if use_ckpt:
            gn_total, bucket_norms = clip_gradients_for_step(groups, max_norm=1.0, per_group=True)
            assert set(bucket_norms.keys()) == {"backbone"}
            assert bucket_norms["backbone"] > 0.0 and abs(gn_total - bucket_norms["backbone"]) < 1e-4

            ckpt_dir = tmp_path / "m2_dense_ckpt"
            save_p20_checkpoint(
                wrap.causal_lm,
                ckpt_dir=ckpt_dir,
                spec=spec_m,
                loop_config=build_loop_config(spec_m),
                patched_layers=[ll.layer_idx],
                model_id="Qwen/Qwen3.5-4B",
                base_model_sha="toysha",
                seed=42,
                step=2,
                mode="train",
                use_fsdp=False,
                rank=0,
                num_heads=ll.num_attention_heads,
                head_dim=ll.head_dim,
            )
            geom = json.loads((ckpt_dir / "loop_geometry.json").read_text(encoding="utf-8"))
            assert geom["arm"] == "M2-dense"
            assert geom["loop_config"]["mode"] == "dense"
            assert geom["loop_config"]["num_rounds"] == 1
            assert geom["loop_config"]["B_1"] is None and geom["loop_config"]["B_2"] is None
            validate_loop_geometry(geom, strict_sha=False)

    for pname in ("q_proj", "k_proj", "o_proj"):
        max_diff = float((grads_by_ckpt[True][pname] - grads_by_ckpt[False][pname]).abs().max().item())
        assert max_diff < 1e-5, f"M2-dense checkpointing grad mismatch on {pname}: max_diff={max_diff}"


def test_probe1a_vt_reg_m2_dense_and_probe1b_musique_causal_eval(tmp_path: Path) -> None:
    """Verify Track B (`#136`) eval harness additions:
    1. `_parse_secondary_budgets` supports single int & comma-separated lists (`'64,128,256,512'`).
    2. Probe 1B (Loop `M2-c`, 2-shard merge): `musique_loop_off_preds.jsonl` + `musique_identity_preds.jsonl`,
       paired cluster bootstrap CIs (`delta_f1_loop_minus_t1` & `delta_f1_loop_minus_identity`),
       `musique_16k_mean_cos_q1_q2`, `musique_16k_conditional_omega_summary`, `musique_16k_union_coverage_delta_vs_identity`,
       and `vt_reg_k24_id_400.jsonl` normal + loop-off + multi-budget secondary sweep.
    3. Probe 1A (`M2-dense`): native passes run strictly in `mode='dense'` with `keep_mask=None` even when
       `eval_budget=32` is passed, while comma-separated `secondary_budget='32,64'` evaluates sparse `T=1 Top-B`
       with coverage and restores `mode='dense'` bit-exactly.
    """
    import argparse

    assert _parse_secondary_budgets(None) == []
    assert _parse_secondary_budgets(128) == [128]
    assert _parse_secondary_budgets("64, 128, 256, 512, 128") == [64, 128, 256, 512]
    with pytest.raises(ValueError):
        _parse_secondary_budgets("64,0")

    eval_dir = tmp_path / "probe_eval"
    eval_dir.mkdir()

    def _dump(name: str, rows: list[dict[str, Any]]) -> None:
        (eval_dir / name).write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    _dump(
        "vt_reg_k24_id_400.jsonl",
        [
            {
                "row_id": f"reg_{i}",
                "hops": [2, 3, 4, 4][i],
                "cluster_id": f"rc_{i}",
                "prompt_len": 192,
                "input_ids": [10 + ((t + i * 5) % 200) for t in range(192)],
                "answer": "E2",
                "topology_family": "regular_4_k44_torus",
                "gold_microblocks": [2, 6 + i, 14 + i],
                "gold_hop_microblocks": [[2], [6 + i], [14 + i]],
            }
            for i in range(4)
        ],
    )
    _dump(
        "vt_final_800.jsonl",
        [
            {
                "row_id": f"vf_{i}",
                "hops": 5 + i,
                "cluster_id": f"vc_{i}",
                "prompt_len": 192,
                "input_ids": [15 + ((t + i * 3) % 200) for t in range(192)],
                "answer": "E2",
                "chain_entities": ["E0", "E1", "E2"],
                "relations": ["r0", "r1"],
                "gold_microblocks": [3, 9, 15],
                "gold_hop_microblocks": [[3], [9], [15]],
            }
            for i in range(2)
        ],
    )
    _dump(
        "musique_16k_256.jsonl",
        [
            {
                "row_id": f"mus_{i}",
                "cluster_id": f"mdev_{i}",
                "musique_dev_id": f"mdev_{i}",
                "hops": [2, 3, 3, 4][i],
                "prompt_len": 192,
                "input_ids": [20 + ((t + i * 7) % 200) for t in range(192)],
                "question": f"q{i}?",
                "answer": "alpha beta",
                "answer_aliases": ["alpha"],
                "gold_microblocks": [2, 8 + i, 16 + i],
                "gold_hop_microblocks": [[2], [8 + i], [16 + i]],
            }
            for i in range(4)
        ],
    )
    _dump(
        "guardrails_full_ifeval541.jsonl",
        [
            {"row_id": "g_0", "benchmark": "gsm8k", "gold_answer": "42", "prompt_ids": [15, 16, 17, 18]},
            {
                "row_id": "i_0",
                "benchmark": "ifeval",
                "key": 1000,
                "prompt": "Say hello.",
                "instruction_id_list": ["length_constraints:number_words"],
                "kwargs": [{"relation": "at least", "num_words": 1}],
                "prompt_ids": [15, 16, 17, 18],
            },
        ],
    )

    class _DummyTok:
        eos_token_id = 2
        pad_token_id = 0

        def convert_tokens_to_ids(self, tok_s: str) -> int:
            return 2

        def decode(self, ids: Any, skip_special_tokens: bool = True) -> str:
            return "alpha" if (len(ids) > 0 and int(ids[0]) % 2 == 0) else "E2"

    # --- Part A: Probe 1B Loop model (M2-c) across 2 merged shards ---
    wrap_c, _, lls_c, _, _ = _build_toy_m2_model("M2-c", b_total=32, init_bq_std=0.15, seed=103)
    for i in range(len(wrap_c.causal_lm.model.layers)):
        wrap_c.causal_lm.model.layers[i] = wrap_c.causal_lm.model.layers[i].layer
    eval_model_c = wrap_c.causal_lm.eval()
    bq_before = lls_c[0].bridge_Bq.weight.detach().clone()
    lam_before = lls_c[0].lambda_q.detach().clone()

    shard_datas_c = []
    for s_idx in (0, 1):
        sd = run_eval_shard(
            model=eval_model_c,
            tok=_DummyTok(),
            eval_dir=eval_dir,
            benchmarks=["vt_reg_k24_id", "vt_final", "musique", "guardrails"],
            shard_idx=s_idx,
            num_shards=2,
            device=torch.device("cpu"),
            tail_window=64,
            prefill_chunk_size=128,
            long_batch_size=2,
            short_batch_size=2,
            vt_max_new_tokens=2,
            musique_max_new_tokens=2,
            gsm8k_max_new_tokens=2,
            ifeval_max_new_tokens=2,
            eval_suite="m2",
            eval_budget=32,
            secondary_budget="32,64",
            identity_max_items=4,
        )
        sd["loop_geometry"] = {"arm": "M2-c", "seed": 42, "step": 240, "base_model_sha": "toysha"}
        shard_datas_c.append(sd)

    # Bit-exact parameter & config restoration after all interventions
    assert torch.equal(lls_c[0].bridge_Bq.weight, bq_before)
    assert torch.equal(lls_c[0].lambda_q, lam_before)
    assert lls_c[0].mode == "disjoint_loop_sparse" and lls_c[0].num_rounds == 2 and lls_c[0].B_total == 32

    pilot_root = tmp_path / "probe_pilot"
    eval_out_c = pilot_root / "M2-c_B32_seed42" / "eval_step_240"
    args_c = argparse.Namespace(
        checkpoint=str(pilot_root / "M2-c_B32_seed42" / "ckpt_step_240"),
        eval_suite="m2",
        eval_budget=32,
        seed=42,
        base_model_id="Qwen/Qwen3.5-4B",
    )
    sum_c = _merge_and_write_eval_outputs(shard_datas=shard_datas_c, out_dir=eval_out_c, args=args_c, wall_time_sec=2.0)
    mc = sum_c["metrics"]

    # Probe 1B MuSiQue causal files & metrics
    assert (eval_out_c / "musique_16k_256_preds.jsonl").is_file()
    assert (eval_out_c / "musique_loop_off_preds.jsonl").is_file()
    assert (eval_out_c / "musique_identity_preds.jsonl").is_file()
    assert (eval_out_c / "musique_conditional_omega_records.jsonl").is_file()
    assert (eval_out_c / "vt_reg_k24_id_400_preds.jsonl").is_file()
    assert (eval_out_c / "vt_reg_k24_id_loop_off_preds.jsonl").is_file()
    assert (eval_out_c / "vt_reg_k24_id_B32_preds.jsonl").is_file()
    assert (eval_out_c / "vt_reg_k24_id_B64_preds.jsonl").is_file()
    assert (eval_out_c / "vt_reg_k24_id_B64_loop_off_preds.jsonl").is_file()

    assert mc["vt_reg_k24_id"]["n_total"] == 4 and mc["vt_reg_k24_id_loop_off"]["n_total"] == 4
    assert mc["musique_16k"]["n_total"] == 4
    assert mc["musique_16k_loop_off"]["n_total"] == 4
    assert mc["musique_16k_identity"]["n_total"] == 4
    assert mc["musique_16k_coverage"]["n_items"] == 4
    assert mc["musique_16k_loop_off_coverage"]["n_items"] == 4
    assert mc["musique_16k_identity_coverage"]["n_items"] == 4
    for boot_key in ("musique_16k_delta_f1_loop_minus_t1", "musique_16k_delta_f1_loop_minus_identity"):
        b = mc[boot_key]
        assert b["n_items"] == 4 and b["n_clusters"] == 4 and b["n_resamples"] == 4000
        assert "ci_low" in b and "ci_high" in b and "p_value_two_sided" in b
    assert "musique_16k_union_coverage_delta_vs_identity" in mc
    assert "musique_16k_union_hop_recall_delta_vs_identity" in mc
    assert "musique_16k_mean_cos_q1_q2" in mc and mc["musique_16k_mean_cos_q1_q2"] < 0.9999
    assert mc["musique_16k_conditional_omega_summary"]["n_total"] >= 4
    assert "musique_16k_omega_telemetry" in mc and mc["musique_16k_omega_telemetry"]["layers"]
    assert set(mc["secondary_budgets_eval"].keys()) == {"B32", "B64"}
    assert mc["secondary_budgets_eval"]["B64"]["target_benchmark"] == "vt_reg_k24_id"
    assert mc["secondary_budgets_eval"]["B64"]["vt_reg_k24_id"]["n_total"] == 4

    # --- Part B: Probe 1A M2-dense native dense + multi-budget sparse sweep ---
    wrap_d, _, lls_d, _, _ = _build_toy_m2_model("M2-dense", b_total=32, seed=107)
    for i in range(len(wrap_d.causal_lm.model.layers)):
        wrap_d.causal_lm.model.layers[i] = wrap_d.causal_lm.model.layers[i].layer
    eval_model_d = wrap_d.causal_lm.eval()

    observed_calls: list[tuple[str, bool, int]] = []
    orig_fwd_d = lls_d[0].forward

    def _spy_dense(*a: Any, **kw: Any) -> Any:
        observed_calls.append((str(lls_d[0].mode), kw.get("keep_mask") is None, int(lls_d[0].B_total)))
        return orig_fwd_d(*a, **kw)

    lls_d[0].forward = _spy_dense  # type: ignore[method-assign]
    try:
        sd_dense = run_eval_shard(
            model=eval_model_d,
            tok=_DummyTok(),
            eval_dir=eval_dir,
            benchmarks=["vt_reg_k24_id", "vt_final", "musique", "guardrails"],
            shard_idx=0,
            num_shards=1,
            device=torch.device("cpu"),
            tail_window=64,
            prefill_chunk_size=128,
            long_batch_size=2,
            short_batch_size=2,
            vt_max_new_tokens=2,
            musique_max_new_tokens=2,
            gsm8k_max_new_tokens=2,
            ifeval_max_new_tokens=2,
            eval_suite="m2",
            eval_budget=32,  # Must NOT override M2-dense native dense passes!
            secondary_budget="32,64",
        )
    finally:
        lls_d[0].forward = orig_fwd_d  # type: ignore[method-assign]

    assert sd_dense["is_dense_model"] is True
    assert sd_dense["eval_budget"] == "dense"
    assert lls_d[0].mode == "dense" and lls_d[0].num_rounds == 1
    dense_calls = [c for c in observed_calls if c[0] == "dense"]
    sparse_calls = [c for c in observed_calls if c[0] == "one_shot_sparse"]
    assert dense_calls and all(is_none for _, is_none, _ in dense_calls), "M2-dense native passes must disable blind-tail mask!"
    assert {b for _, _, b in sparse_calls} == {32, 64}, f"Expected secondary sparse budgets {{32, 64}}, got {sparse_calls}"
    # Native dense passes skip sparse coverage/loop-off; secondary sparse passes populate coverage!
    assert sd_dense["vt_reg_k24_id_coverage"] == []
    assert sd_dense["musique_loop_off"] == [] and sd_dense["musique_identity"] == []
    assert len(sd_dense["secondary_budgets"]) == 2
    assert len(sd_dense["secondary_budgets"][0]["vt_reg_k24_id_coverage"]) == 4
    assert len(sd_dense["secondary_budgets"][1]["vt_reg_k24_id_coverage"]) == 4

    # Deliberately omit `arm` in loop_geometry to also test folder-name regex matching `M2-dense_seed42`!
    sd_dense["loop_geometry"] = {"seed": 42, "step": 240, "base_model_sha": "toysha"}
    eval_out_d = pilot_root / "M2-dense_seed42" / "eval_step_240"
    args_d = argparse.Namespace(
        checkpoint=str(pilot_root / "M2-dense_seed42" / "ckpt_step_240"),
        eval_suite="m2",
        eval_budget=None,
        seed=42,
        base_model_id="Qwen/Qwen3.5-4B",
    )
    sum_d = _merge_and_write_eval_outputs(shard_datas=[sd_dense], out_dir=eval_out_d, args=args_d, wall_time_sec=1.2)
    md = sum_d["metrics"]
    assert md["eval_budget"] == "dense"
    assert md["vt_reg_k24_id"]["n_total"] == 4 and md["musique_16k"]["n_total"] == 4
    assert set(md["secondary_budgets_eval"].keys()) == {"B32", "B64"}
    assert md["secondary_budgets_eval"]["B32"]["vt_reg_k24_id_coverage"]["n_items"] == 4
    assert md["secondary_budgets_eval"]["B64"]["vt_reg_k24_id_coverage"]["n_items"] == 4

    loaded = load_pilot_arm_evals_for_step(pilot_root, step=240)
    assert "M2-c" in loaded and "M2-dense" in loaded
    assert len(loaded["M2-c"][0]["vt_reg_k24_id_preds"]) == 4
    assert len(loaded["M2-c"][0]["musique_loop_off_preds"]) == 4
    assert len(loaded["M2-c"][0]["musique_identity_preds"]) == 4
    assert len(loaded["M2-dense"][0]["vt_reg_k24_id_preds"]) == 4


def test_dense_sdpa_parity_and_nan_safety(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `#140` O(N) Flash/MemEff SDPA dense `T=1` wrapper matches reference `_masked_attention_with_lse`
    to `< 1e-5` (FP32 forward & backward) across all regimes, is NaN-free on all-masked rows, and dispatches cleanly.
    """
    import torch.nn.functional as F_mod

    wrap, _, lls, _, _ = _build_toy_m2_model("M2-dense", b_total=32, seed=131)
    # Grab unwrapped LoopAttention module with its original reference `_masked_attention_with_lse`
    ll_ref = _build_toy_m2_model("M2-dense", b_total=32, seed=131)[2][0]
    ref_fn = type(ll_ref)._masked_attention_with_lse

    torch.manual_seed(77)
    bsz, h_q, h_kv, d_h = 2, ll_ref.num_attention_heads, ll_ref.num_key_value_heads, ll_ref.head_dim

    def _check_case(
        name: str,
        n_q: int,
        n_k: int,
        valid_mask: torch.Tensor,
        ext_mask: torch.Tensor | None = None,
    ) -> None:
        q0 = torch.randn(bsz, h_q, n_q, d_h, dtype=torch.float32)
        k0 = torch.randn(bsz, h_kv, n_k, d_h, dtype=torch.float32)
        v0 = torch.randn(bsz, h_kv, n_k, d_h, dtype=torch.float32)
        grad_out = torch.randn(bsz, n_q, h_q, d_h, dtype=torch.float32)

        qr, kr, vr = q0.clone().requires_grad_(True), k0.clone().requires_grad_(True), v0.clone().requires_grad_(True)
        out_ref, _ = ref_fn(ll_ref, qr, kr, vr, valid_mask, ext_mask)
        (out_ref * grad_out).sum().backward()

        for tag, fn in (
            ("train", train_dense_sdpa_masked_attention),
            ("eval", eval_dense_sdpa_masked_attention),
        ):
            qs, ks, vs = q0.clone().requires_grad_(True), k0.clone().requires_grad_(True), v0.clone().requires_grad_(True)
            out_sdpa, lse_dummy = fn(ll_ref, qs, ks, vs, valid_mask, ext_mask)
            assert lse_dummy.shape == (bsz, n_q, h_q) and lse_dummy.dtype == torch.float32
            assert torch.isfinite(out_sdpa).all(), f"{name}({tag}): non-finite SDPA output"
            (out_sdpa * grad_out).sum().backward()
            for tname, a, b in (
                ("out", out_sdpa, out_ref),
                ("q.grad", qs.grad, qr.grad),
                ("k.grad", ks.grad, kr.grad),
                ("v.grad", vs.grad, vr.grad),
            ):
                assert a is not None and b is not None and torch.isfinite(a).all(), f"{name}({tag}) {tname} non-finite"
                diff = float((a - b).abs().max().item())
                assert diff < 1e-5, f"{name}({tag}) {tname} mismatch: max_diff={diff:.3e}"

    # (a) past_len == 0 causal self-attention (`N_q == N_k == 32`, `is_causal=True` fast path)
    idx32 = torch.arange(32)
    _check_case("past0_causal_32", 32, 32, (idx32[None, :] <= idx32[:, None])[None, None, :, :], None)

    # (b) past_len > 0 forked branch / eval chunk (`N_q=11, N_k=29` non-multiple-of-8, aligned stride mask)
    qp = 18 + torch.arange(11)
    kp = torch.arange(29)
    _check_case("past_gt0_nonmult8", 11, 29, (kp[None, :] <= qp[:, None])[None, None, :, :], None)

    # (c) Single-token autoregressive decode (`N_q == 1, N_k == 29`, zero-mask fast path)
    _check_case("decode_q1", 1, 29, torch.ones(1, 1, 1, 29, dtype=torch.bool), None)

    # (d) Non-None external_additive_mask with left-padding, finite bias, AND an all-masked empty query row!
    idx12 = torch.arange(12)
    vm12 = (idx12[None, :] <= idx12[:, None])[None, None, :, :]
    ext12 = torch.zeros(bsz, 1, 12, 12, dtype=torch.float32)
    ext12[0, 0, :, :3] = -1e9  # Batch 0 left-padded on keys 0..2 -> queries 0,1,2 are ALL-MASKED!
    ext12[1, 0, 5, 2] = -1.75  # Finite additive bias on batch 1
    _check_case("ext_mask_with_empty_rows", 12, 12, vm12, ext12)

    # (e) Large `N_q == N_k == 260 > 256` causal fast path (corner-check branch)
    idx260 = torch.arange(260)
    _check_case("past0_causal_260", 260, 260, (idx260[None, :] <= idx260[:, None])[None, None, :, :], None)

    # (f) Verify BOTH `install_p20_loop_hooks` (train) & `_dense_sdpa_eval_context` (eval) actually dispatch SDPA
    sdpa_calls: list[bool] = []
    orig_sdpa = F_mod.scaled_dot_product_attention

    def _spy_sdpa(*args: Any, **kwargs: Any) -> torch.Tensor:
        sdpa_calls.append(bool(kwargs.get("is_causal", False)))
        return orig_sdpa(*args, **kwargs)

    monkeypatch.setattr(F_mod, "scaled_dot_product_attention", _spy_sdpa)

    # Train hook dispatch (already installed on `wrap`)
    a1_row = make_dummy_smoke_rows(3, seq_len=256, vocab_size=240)[0]
    prep = prepare_row(
        a1_row, device=torch.device("cpu"), spec=get_arm_spec("M2-dense", m2_budget=32), inject_active=False, tail_window=64
    )
    loss, _ = wrap(
        prep.prefix_ids,
        prep.branch_ids,
        prep.branch_keep_masks,
        branch_labels=prep.branch_labels,
        num_rounds=1,
        task_weight=1.0,
        gradient_checkpointing=False,
    )
    assert torch.isfinite(loss)
    # Prefix uses `is_causal=True`, branch uses `is_causal=False` with aligned mask!
    assert any(c is True for c in sdpa_calls) and any(c is False for c in sdpa_calls)

    # Eval context dispatch + sparse fallback + exact restoration
    for i in range(len(wrap.causal_lm.model.layers)):
        wrap.causal_lm.model.layers[i] = wrap.causal_lm.model.layers[i].layer
    eval_m = wrap.causal_lm.eval()
    ll_e = lls[0]
    # Restore base `_masked_attention_with_lse` before entering `_dense_sdpa_eval_context`
    ll_e._masked_attention_with_lse = ref_fn.__get__(ll_e, type(ll_e))  # type: ignore[method-assign]
    before_fn = ll_e._masked_attention_with_lse
    sdpa_calls.clear()
    with _dense_sdpa_eval_context(eval_m):
        inp = torch.randint(10, 100, (1, 24))
        with torch.no_grad():
            _ = eval_m(input_ids=inp, use_cache=False)
        n_dense_sdpa = len(sdpa_calls)
        assert n_dense_sdpa >= 1 and sdpa_calls[0] is True
        # Switching to sparse inside eval context MUST fall back to original `_masked_attention_with_lse` (0 new SDPA calls!)
        with _eval_loop_intervention_context(eval_m, mode="one_shot_sparse", num_rounds=1, B_total=16, clear_b1_b2=True):
            with torch.no_grad():
                _ = eval_m(input_ids=inp, use_cache=False)
        assert len(sdpa_calls) == n_dense_sdpa
    assert ll_e._masked_attention_with_lse == before_fn


# ==============================================================================
# 8. Track 3 (`#152` + `#154`): Relative `--data-dir`, Simpson-Free `omega` AUROC,
#    `--unfreeze-merge-bias`, Full `M2-d` Launcher Wiring, & `--eval-suite m2_natural`
# ==============================================================================


def test_relative_data_dir_vt_reg_and_simpson_stratified_omega_auroc(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify:
    1. Relative `--data-dir` + `vt_reg_k24_id_400.jsonl` NEVER double-prefixes `eval_dir` (`#145/#148/#152`).
    2. Both `compute_conditional_omega_auroc` & `evaluate_conditional_omega_auroc` report `per_layer_auroc`
       and `layer_stratified_mean_auroc`, eliminating cross-layer Simpson's Paradox (`#153/#154`).
    """
    # --- 1. Relative data-dir regression test ---
    rel_root = tmp_path / "rel_probe1a"
    rel_eval = rel_root / "eval"
    rel_eval.mkdir(parents=True)
    (rel_eval / "vt_reg_k24_id_400.jsonl").write_text(
        json.dumps(
            {
                "row_id": "reg_rel_0",
                "hops": 2,
                "cluster_id": "rc0",
                "prompt_len": 128,
                "input_ids": [10 + (t % 100) for t in range(128)],
                "answer": "E2",
                "gold_microblocks": [2, 6],
                "gold_hop_microblocks": [[2], [6]],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    class _MinTok:
        eos_token_id = 2
        pad_token_id = 0

        def convert_tokens_to_ids(self, tok_s: str) -> int:
            return 2

        def decode(self, ids: Any, skip_special_tokens: bool = True) -> str:
            return "E2"

    wrap_d, _, _, _, _ = _build_toy_m2_model("M2-dense", b_total=32, seed=151)
    for i in range(len(wrap_d.causal_lm.model.layers)):
        wrap_d.causal_lm.model.layers[i] = wrap_d.causal_lm.model.layers[i].layer
    eval_m = wrap_d.causal_lm.eval()

    monkeypatch.chdir(tmp_path)
    sd = run_eval_shard(
        model=eval_m,
        tok=_MinTok(),
        eval_dir=Path("rel_probe1a/eval"),  # Deliberately RELATIVE!
        benchmarks=["vt_reg_k24_id"],
        shard_idx=0,
        num_shards=1,
        device=torch.device("cpu"),
        tail_window=64,
        prefill_chunk_size=128,
        long_batch_size=2,
        vt_max_new_tokens=2,
        eval_suite="m2",
        vt_reg_file="vt_reg_k24_id_400.jsonl",
        secondary_budget="32",
    )
    assert len(sd["vt_reg_k24_id"]) == 1 and sd["vt_reg_k24_id"][0]["correct"] == 1
    assert len(sd["secondary_budgets"]) == 1 and len(sd["secondary_budgets"][0]["vt_reg_k24_id"]) == 1

    # --- 2. Cross-layer Simpson's Paradox test (`#153/#154`) ---
    # L11: low baseline (0.05 miss vs 0.10 hit), high hit rate (8/10) -> within-layer AUROC == 1.0
    # L27: high baseline (0.20 miss vs 0.30 hit), low hit rate (2/10) -> within-layer AUROC == 1.0
    # Pooled across layers: most hits have 0.10 while most misses have 0.20 -> pooled AUROC < 0.35!
    simpson_recs: list[dict[str, Any]] = []
    for i in range(8):
        simpson_recs.append({"row_id": f"r{i}", "layer_idx": 11, "s2_hits_new_gold_hop": 1, "one_minus_omega": 0.10})
    for i in range(2):
        simpson_recs.append({"row_id": f"r{8+i}", "layer_idx": 11, "s2_hits_new_gold_hop": 0, "one_minus_omega": 0.05})
    for i in range(2):
        simpson_recs.append({"row_id": f"r{i}", "layer_idx": 27, "s2_hits_new_gold_hop": 1, "one_minus_omega": 0.30})
    for i in range(8):
        simpson_recs.append({"row_id": f"r{2+i}", "layer_idx": 27, "s2_hits_new_gold_hop": 0, "one_minus_omega": 0.20})

    res_eval = compute_conditional_omega_auroc(simpson_recs)
    assert res_eval["available"] is True
    assert res_eval["pooled_auroc"] == res_eval["auroc"] and res_eval["pooled_auroc"] < 0.40
    assert res_eval["layer_stratified_mean_auroc"] == 1.0
    assert res_eval["per_layer_auroc"]["11"]["auroc"] == 1.0
    assert abs(res_eval["per_layer_auroc"]["11"]["mean_hit_1m_omega"] - 0.10) < 1e-6
    assert abs(res_eval["per_layer_auroc"]["11"]["mean_miss_1m_omega"] - 0.05) < 1e-6
    assert res_eval["per_layer_auroc"]["27"]["auroc"] == 1.0
    assert abs(res_eval["per_layer_auroc"]["27"]["mean_hit_1m_omega"] - 0.30) < 1e-6
    assert abs(res_eval["per_layer_auroc"]["27"]["mean_miss_1m_omega"] - 0.20) < 1e-6

    res_gate = evaluate_conditional_omega_auroc(
        [{"seed": 42, "conditional_omega_records": simpson_recs}], threshold=0.70, min_seeds=1
    )
    assert res_gate["available"] is True
    assert res_gate["pooled_auroc"] < 0.40
    assert res_gate["layer_stratified_mean_auroc"] == 1.0
    assert res_gate["per_layer_auroc"]["11"]["auroc"] == 1.0
    assert res_gate["per_layer_auroc"]["27"]["auroc"] == 1.0


def test_unfreeze_merge_bias_and_m2d_launcher_wiring(tmp_path: Path) -> None:
    """Verify:
    1. Optional `--unfreeze-merge-bias` creates dedicated `merge_bias` optimizer group at `merge_bias_lr`,
       trains cleanly under `CE_gt`, stays strictly zero-grad under pure `L_route`, and clips inside `loop_bridge`.
    2. `scripts/launch_p20_suite.py` wires all `M2-c`/`M2-d` Stage-1/2 flags and `--suite m2_natural` cleanly.
    """
    # --- 1. Optional --unfreeze-merge-bias param grouping & gradient isolation ---
    wrap, spec, lls, _, hs = _build_toy_m2_model("M2-c", b_total=32, init_bq_std=0.15, seed=157)
    ll = lls[0]
    # Default M2-c keeps merge_bias frozen
    groups_def, counts_def = build_optimizer_param_groups(wrap, spec, mode="train")
    assert "merge_bias" not in counts_def and ll.merge_bias.requires_grad is False

    # Unfreeze Flat merge_bias initialized at 0.0 with dedicated LR 1e-3
    with torch.no_grad():
        ll.merge_bias.zero_()
    ll.merge_bias.requires_grad = True
    groups_ub, counts_ub = build_optimizer_param_groups(wrap, spec, mode="train", merge_bias_lr=1.0e-3)
    by_name = {g["name"]: g for g in groups_ub}
    assert "merge_bias" in by_name and abs(float(by_name["merge_bias"]["lr"]) - 1.0e-3) < 1e-12
    assert "scalars" in by_name and abs(float(by_name["scalars"]["lr"]) - 5.0e-3) < 1e-12
    assert counts_ub["merge_bias"] == ll.num_attention_heads

    a1_row = make_dummy_smoke_rows(3, seq_len=256, vocab_size=240)[0]
    for idx, br in enumerate(a1_row["branches"]):
        br["gold_microblocks"] = [3 + idx * 3, 12 + idx * 2]
    prep = prepare_row(a1_row, device=torch.device("cpu"), spec=spec, inject_active=False, route_supervision_active=True, tail_window=64)
    hs["plan"] = prep.injection_plan
    hs["route_grad_scale"] = 0.3

    # Pure L_route (CE=0): merge_bias receives zero grad!
    wrap.zero_grad(set_to_none=True)
    loss_r, _ = wrap(
        prep.prefix_ids, prep.branch_ids, prep.branch_keep_masks,
        branch_labels=prep.branch_labels, num_rounds=2, task_weight=0.0, gradient_checkpointing=True,
    )
    loss_r.backward()
    assert ll.merge_bias.grad is None or float(ll.merge_bias.grad.abs().max().item()) == 0.0

    # Real CE_gt: merge_bias receives nonzero finite grad & clips in loop_bridge bucket!
    wrap.zero_grad(set_to_none=True)
    loss_ce, _ = wrap(
        prep.prefix_ids, prep.branch_ids, prep.branch_keep_masks,
        branch_labels=prep.branch_labels, num_rounds=2, task_weight=1.0, gradient_checkpointing=True,
    )
    loss_ce.backward()
    assert ll.merge_bias.grad is not None and torch.isfinite(ll.merge_bias.grad).all()
    assert float(ll.merge_bias.grad.abs().max().item()) > 1e-7
    _, bnorms = clip_gradients_for_step(groups_ub, max_norm=1.0, per_group=True)
    assert set(bnorms.keys()) == {"backbone", "loop_bridge"}

    # --- 2. Launcher CLI dry-run: `--suite m2_natural` + full `M2-d` Stage-1/2 wiring ---
    out_pilot = tmp_path / "m2_nat_dry"
    subprocess.run(
        [
            sys.executable,
            str(_REPO_ROOT / "scripts" / "launch_p20_suite.py"),
            "--suite", "m2_natural",
            "--m2_budget", "64",
            "--secondary_budget", "128",
            "--m2_seeds", "42",
            "--include_m2d",
            "--per-group-grad-clip",
            "--route_loss_weight", "0.3",
            "--route_kl_weight", "0.2",
            "--route_kl_teacher", "self_exact",
            "--route_shift_weight", "0.1",
            "--bridge_lr", "3e-4",
            "--disable-t3-mix",
            "--unfreeze-merge-bias",
            "--merge-bias-lr", "1e-3",
            "--m2d_init_backbone_from", "auto",
            "--m2d_freeze_backbone_steps", "60",
            "--m2d_freeze_backbone_ce_weight", "0.0",
            "--m2d_stage2_route_loss_mult", "0.0",
            "--m2d_bridge_lr", "5e-4",
            "--m2d_stage2_bridge_lr", "5e-5",
            "--m2d_route_kl_weight", "0.5",
            "--m2d_route_kl_teacher", "teacher_ckpt",
            "--m2d_route_kl_teacher_ckpt", "auto",
            "--m2d_route_shift_weight", "0.1",
            "--dry_run",
            "--gpus", "3,4,5,6,7",
            "--pilot_dir", str(out_pilot),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    gs = json.loads((out_pilot / "gate_summary.json").read_text(encoding="utf-8"))
    exec_log = gs["metrics"]["execution_log"]
    train_by_arm = {e["job"]["arm"]: e["command"] for e in exec_log if e["phase"] == "train"}
    eval_cmds = [e["command"] for e in exec_log if str(e["phase"]).startswith("eval_step_")]
    assert set(train_by_arm.keys()) == {"M2-c", "M2-a", "M2-b", "M2-d"}

    c_cmd = train_by_arm["M2-c"]
    assert "--route-loss-weight 0.3" in c_cmd and "--route-kl-weight 0.2" in c_cmd
    assert "--route-kl-teacher self_exact" in c_cmd and "--route-shift-weight 0.1" in c_cmd
    assert "--bridge-lr 0.0003" in c_cmd and "--disable-t3-mix" in c_cmd
    assert "--unfreeze-merge-bias" in c_cmd and "--merge-bias-lr 0.001" in c_cmd

    d_cmd = train_by_arm["M2-d"]
    expected_m2a_ckpt = str(out_pilot / "M2-a_B64_seed42" / "ckpt_step_240")
    assert f"--init-backbone-from {expected_m2a_ckpt}" in d_cmd
    assert f"--route-kl-teacher-ckpt {expected_m2a_ckpt}" in d_cmd
    assert "--freeze-backbone-steps 60" in d_cmd and "--freeze-backbone-ce-weight 0.0" in d_cmd
    assert "--stage2-route-loss-mult 0.0" in d_cmd and "--bridge-lr 0.0005" in d_cmd and "--stage2-bridge-lr 5e-05" in d_cmd
    assert "--route-kl-weight 0.5" in d_cmd and "--route-kl-teacher teacher_ckpt" in d_cmd
    assert any("--eval_suite m2_natural" in c and "--eval_budget 64" in c and "--secondary_budget 128" in c for c in eval_cmds)


def test_eval_suite_m2_natural_end_to_end(tmp_path: Path) -> None:
    """End-to-end 2-shard CPU verification of `--eval-suite m2_natural`:
    - `musique_16k_800` (normal + loop-off + identity + per-layer coverage + coverage-stratified F1 + bootstrap CIs + `first_256` continuity),
    - `longbench_2wikimqa_16k_200` & `longbench_hotpotqa_16k_200` (normal + loop-off + bootstrap CIs + `cos`),
    - `code_multihop_16k_200` (normal + loop-off + coverage + bootstrap CI + stratified + `cos`),
    - `--secondary-budget 64` on `musique_16k[:400]` + `guardrails_full_ifeval541`.
    """
    import argparse

    eval_dir = tmp_path / "m2_nat_eval"
    eval_dir.mkdir()

    def _dump(name: str, rows: list[dict[str, Any]]) -> None:
        (eval_dir / name).write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    _dump(
        "musique_16k_800.jsonl",
        [
            {
                "row_id": f"mus800_{i}",
                "cluster_id": f"mdev_{i}",
                "musique_dev_id": f"mdev_{i}",
                "hops": [2, 3, 3, 4][i],
                "prompt_len": 192,
                "input_ids": [20 + ((t + i * 7) % 200) for t in range(192)],
                "question": f"mq{i}?",
                "answer": "alpha beta",
                "answer_aliases": ["alpha"],
                "gold_microblocks": [2, 8 + i, 16 + i],
                "gold_hop_microblocks": [[2], [8 + i], [16 + i]],
            }
            for i in range(4)
        ],
    )
    for lb_fname, prefix in (
        ("longbench_2wikimqa_16k_200.jsonl", "wiki"),
        ("longbench_hotpotqa_16k_200.jsonl", "hotpot"),
    ):
        _dump(
            lb_fname,
            [
                {
                    "row_id": f"{prefix}_{i}",
                    "cluster_id": f"{prefix}_c{i}",
                    "prompt_len": 192,
                    "input_ids": [30 + ((t + i * 5) % 200) for t in range(192)],
                    "answers": ["alpha beta", "alpha"],
                }
                for i in range(4)
            ],
        )
    _dump(
        "code_multihop_16k_200.jsonl",
        [
            {
                "row_id": f"code_{i}",
                "cluster_id": f"repo_{i}",
                "hops": [2, 3, 4, 4][i],
                "prompt_len": 192,
                "input_ids": [40 + ((t + i * 9) % 200) for t in range(192)],
                "answer": "Listener",
                "gold_microblocks": [3, 9 + i, 17 + i],
                "gold_hop_microblocks": [[3], [9 + i], [17 + i]],
            }
            for i in range(4)
        ],
    )
    _dump(
        "guardrails_full_ifeval541.jsonl",
        [
            {"row_id": "g_0", "benchmark": "gsm8k", "gold_answer": "42", "prompt_ids": [15, 16, 17, 18]},
            {
                "row_id": "i_0",
                "benchmark": "ifeval",
                "key": 1000,
                "prompt": "Say hello.",
                "instruction_id_list": ["length_constraints:number_words"],
                "kwargs": [{"relation": "at least", "num_words": 1}],
                "prompt_ids": [15, 16, 17, 18],
            },
        ],
    )

    class _NatTok:
        eos_token_id = 2
        pad_token_id = 0

        def convert_tokens_to_ids(self, tok_s: str) -> int:
            return 2

        def decode(self, ids: Any, skip_special_tokens: bool = True) -> str:
            return "alpha" if (len(ids) > 0 and int(ids[0]) % 2 == 0) else "Listener"

    wrap_c, _, lls_c, _, _ = _build_toy_m2_model("M2-c", b_total=32, init_bq_std=0.15, seed=163)
    for i in range(len(wrap_c.causal_lm.model.layers)):
        wrap_c.causal_lm.model.layers[i] = wrap_c.causal_lm.model.layers[i].layer
    eval_m = wrap_c.causal_lm.eval()

    shards = []
    for s_idx in (0, 1):
        sd = run_eval_shard(
            model=eval_m,
            tok=_NatTok(),
            eval_dir=eval_dir,
            benchmarks=["musique", "longbench_2wikimqa", "longbench_hotpotqa", "code_multihop", "guardrails"],
            shard_idx=s_idx,
            num_shards=2,
            device=torch.device("cpu"),
            tail_window=64,
            prefill_chunk_size=128,
            long_batch_size=2,
            short_batch_size=2,
            vt_max_new_tokens=2,
            musique_max_new_tokens=2,
            gsm8k_max_new_tokens=2,
            ifeval_max_new_tokens=2,
            eval_suite="m2_natural",
            eval_budget=32,
            secondary_budget="64",
            identity_max_items=4,
        )
        sd["loop_geometry"] = {"arm": "M2-c", "seed": 42, "step": 240, "base_model_sha": "toysha"}
        shards.append(sd)

    pilot_root = tmp_path / "nat_pilot"
    eval_out = pilot_root / "M2-c_B32_seed42" / "eval_step_240"
    ns = argparse.Namespace(
        checkpoint=str(pilot_root / "M2-c_B32_seed42" / "ckpt_step_240"),
        eval_suite="m2_natural",
        eval_budget=32,
        seed=42,
        base_model_id="Qwen/Qwen3.5-4B",
    )
    summary = _merge_and_write_eval_outputs(shard_datas=shards, out_dir=eval_out, args=ns, wall_time_sec=2.5)
    m = summary["metrics"]

    # All persisted files present
    for fname in (
        "musique_16k_800_preds.jsonl",
        "musique_16k_256_preds.jsonl",
        "musique_loop_off_preds.jsonl",
        "musique_identity_preds.jsonl",
        "musique_16k_B64_preds.jsonl",
        "musique_16k_B64_loop_off_preds.jsonl",
        "longbench_2wikimqa_16k_200_preds.jsonl",
        "longbench_2wikimqa_loop_off_preds.jsonl",
        "longbench_hotpotqa_16k_200_preds.jsonl",
        "longbench_hotpotqa_loop_off_preds.jsonl",
        "code_multihop_16k_200_preds.jsonl",
        "code_multihop_loop_off_preds.jsonl",
        "guardrails_preds.jsonl",
    ):
        assert (eval_out / fname).is_file(), f"Missing expected m2_natural output file: {fname}"

    # Verify MuSiQue metrics (per-layer coverage, coverage-stratified F1, per-layer omega AUROC, secondary budget)
    assert m["musique_16k"]["n_total"] == 4 and set(m["musique_16k"]["per_hop"].keys()) == {"2", "3", "4"}
    assert "per_layer" in m["musique_16k_coverage"] and len(m["musique_16k_coverage"]["per_layer"]) >= 1
    strat = m["musique_16k_coverage_stratified"]
    assert strat["n_matched"] == 4
    assert set(strat.keys()) >= {"t1_hit", "t1_miss_t2_hit_rescued", "both_miss"}
    assert m["musique_16k_delta_f1_loop_minus_t1"]["n_resamples"] == 4000
    assert m["musique_16k_delta_f1_loop_minus_identity"]["n_resamples"] == 4000
    assert "per_layer_auroc" in m["musique_16k_conditional_omega_summary"]
    assert "musique_16k_mean_cos_q1_q2" in m and m["musique_16k_mean_cos_q1_q2"] < 0.9999
    assert m["secondary_budgets_eval"]["B64"]["target_benchmark"] == "musique_16k"
    assert m["secondary_budgets_eval"]["B64"]["musique_16k"]["n_total"] == 4
    assert "delta_f1_loop_minus_t1" in m["secondary_budgets_eval"]["B64"]

    # Verify LongBench 2WikiMQA & HotpotQA
    for lb_key in ("longbench_2wikimqa", "longbench_hotpotqa"):
        assert m[lb_key]["n_total"] == 4 and m[f"{lb_key}_loop_off"]["n_total"] == 4
        assert m[f"{lb_key}_delta_f1_loop_minus_t1"]["n_resamples"] == 4000
        assert f"{lb_key}_mean_cos_q1_q2" in m and m[f"{lb_key}_mean_cos_q1_q2"] < 0.9999

    # Verify Code Multi-Hop
    assert m["code_multihop"]["n_total"] == 4 and m["code_multihop_loop_off"]["n_total"] == 4
    assert "per_layer" in m["code_multihop_coverage"]
    assert m["code_multihop_delta_acc_loop_minus_t1"]["n_resamples"] == 4000
    assert m["code_multihop_coverage_stratified"]["n_matched"] == 4
    assert "code_multihop_mean_cos_q1_q2" in m

    # Verify `load_pilot_arm_evals_for_step` loads all new pred files
    loaded = load_pilot_arm_evals_for_step(pilot_root, step=240)
    rec = loaded["M2-c"][0]
    assert len(rec["musique_preds"]) == 4 and len(rec["longbench_2wikimqa_preds"]) == 4
    assert len(rec["longbench_hotpotqa_preds"]) == 4 and len(rec["code_multihop_preds"]) == 4

    # Verify `first_256` sub-slice strictly uses `orig_idx < 256` even when `row_id` sort order differs!
    synth_300 = [
        {
            "row_id": f"{'a' if i >= 256 else 'z'}_{i:04d}",
            "orig_idx": i,
            "hops": 2,
            "em_open": 1.0 if i < 256 else 0.0,
            "f1_open": 1.0 if i < 256 else 0.0,
            "template_leak": 0,
        }
        for i in range(300)
    ]
    synth_300.sort(key=lambda r: r["row_id"])  # Put orig_idx >= 256 FIRST in list order!
    agg_300 = _aggregate_musique_metrics(synth_300)
    assert agg_300["n_total"] == 300 and abs(agg_300["open_book_f1"] - (256.0 / 300.0)) < 1e-5
    assert agg_300["first_256"]["n_total"] == 256 and agg_300["first_256"]["open_book_f1"] == 1.0

    # Verify coverage-stratified helper directly across all 4 rescue/hit/miss cells
    strat_unit = compute_coverage_stratified_metrics(
        normal_preds=[
            {"row_id": "r0", "f1_open": 0.9, "em_open": 1.0},  # t1_hit_t2_hit
            {"row_id": "r1", "f1_open": 0.8, "em_open": 1.0},  # t1_miss_t2_hit_rescued
            {"row_id": "r2", "f1_open": 0.2, "em_open": 0.0},  # t1_hit_t2_miss
            {"row_id": "r3", "f1_open": 0.4, "em_open": 0.0},  # both_miss
        ],
        loop_off_preds=[
            {"row_id": "r0", "f1_open": 1.0, "em_open": 1.0},
            {"row_id": "r1", "f1_open": 0.3, "em_open": 0.0},
            {"row_id": "r2", "f1_open": 0.5, "em_open": 0.0},
            {"row_id": "r3", "f1_open": 0.1, "em_open": 0.0},
        ],
        normal_cov=[
            {"row_id": "r0", "any_layer_union_all_hops": 1.0},
            {"row_id": "r1", "any_layer_union_all_hops": 1.0},
            {"row_id": "r2", "any_layer_union_all_hops": 0.0},
            {"row_id": "r3", "any_layer_union_all_hops": 0.0},
        ],
        loop_off_cov=[
            {"row_id": "r0", "any_layer_union_all_hops": 1.0},
            {"row_id": "r1", "any_layer_union_all_hops": 0.0},
            {"row_id": "r2", "any_layer_union_all_hops": 1.0},
            {"row_id": "r3", "any_layer_union_all_hops": 0.0},
        ],
    )
    assert strat_unit["t1_miss_t2_hit_rescued"]["n"] == 1
    assert abs(strat_unit["t1_miss_t2_hit_rescued"]["delta_t2_minus_t1"] - 0.5) < 1e-6
    assert strat_unit["t1_hit"]["n"] == 2
    assert abs(strat_unit["t1_hit_t2_hit"]["delta_t2_minus_t1"] - (-0.1)) < 1e-6
    assert abs(strat_unit["both_miss"]["delta_t2_minus_t1"] - 0.3) < 1e-6


def test_m2_natural_gate_summary_3seed_arm_order_and_defaults(tmp_path: Path) -> None:
    """Verify all `#158` Stage-2 P1 fixes:
    1. P1-1: `build_gate_summary` on 3-seed `m2_natural` (`M2-a/b/c/d`) reaches `GO_TO_PHASE_1`, auto-selects
       `max(M2-c, M2-d)`, records `decisions_by_loop_arm` for both `M2-c` & `M2-d`, overcomes Simpson's Paradox
       in `evaluate_conditional_omega_auroc`, and emits LongBench/Code reports + full compact metrics.
    2. P1-2: `build_m2_matrix` orders arms `M2-a -> M2-b -> M2-c -> M2-d` per seed and sets `depends_on_ckpt`
       on both `M2-c` and `M2-d` when `auto` teacher/backbone is requested.
    3. P1-3: `--suite m2_natural` defaults `eval_steps=(240,)` (zero dead step-120 evals), `PCI_BUS_ID` is set
       in subprocess env, and `<68`-tok `greedy_generate_batched_exact` still activates Round 2 on last prompt token.
    """
    # --- P1-2: Per-seed arm ordering & `auto` dependency ---
    jobs = build_m2_matrix(
        pilot_dir=tmp_path / "ord",
        seeds=[42],
        m2_budget=64,
        include_m2d=True,
        route_kl_teacher="teacher_ckpt",
        route_kl_teacher_ckpt="auto",
        m2d_init_backbone_from="auto",
    )
    assert [(j.arm, j.depends_on_ckpt is not None) for j in jobs] == [
        ("M2-a", False),
        ("M2-b", False),
        ("M2-c", True),
        ("M2-d", True),
    ]

    # --- P1-1: 3-seed `m2_natural` (`M2-a/b/c/d`) full `build_gate_summary` ---
    p = tmp_path / "m2_nat_3seed"
    (p / "base_eval").mkdir(parents=True)
    (p / "base_eval" / "summary.json").write_text(
        json.dumps({"metrics": {"guardrails": {"ifeval": {"n_total": 541, "prompt_level_strict_acc": 0.7431}}}}),
        encoding="utf-8",
    )
    for arm in ("M2-a", "M2-b", "M2-c", "M2-d"):
        for s_idx, s in enumerate((42, 43, 44)):
            ed = p / f"{arm}_B64_seed{s}" / "eval_step_240"
            ed.mkdir(parents=True)
            is_loop = arm in ("M2-c", "M2-d")
            jitter = (s_idx - 1) * 0.005
            f1 = (0.52 if arm == "M2-d" else (0.50 if arm == "M2-c" else 0.44)) + jitter
            (ed / "musique_16k_800_preds.jsonl").write_text(
                "\n".join(
                    json.dumps({"row_id": f"M_{i}", "musique_dev_id": f"D_{i}", "hops": 3, "f1_open": f1, "em_open": f1})
                    for i in range(20)
                )
                + "\n",
                encoding="utf-8",
            )
            (ed / "longbench_2wikimqa_16k_200_preds.jsonl").write_text(
                "\n".join(
                    json.dumps({"row_id": f"W_{i}", "cluster_id": f"WC_{i}", "f1_open": f1, "em_open": f1})
                    for i in range(10)
                )
                + "\n",
                encoding="utf-8",
            )
            (ed / "longbench_hotpotqa_16k_200_preds.jsonl").write_text(
                "\n".join(
                    json.dumps({"row_id": f"H_{i}", "cluster_id": f"HC_{i}", "f1_open": f1 - 0.02, "em_open": f1 - 0.02})
                    for i in range(10)
                )
                + "\n",
                encoding="utf-8",
            )
            (ed / "code_multihop_16k_200_preds.jsonl").write_text(
                "\n".join(
                    json.dumps({"row_id": f"C_{i}", "cluster_id": f"CC_{i}", "hops": 3, "correct": int(i < (16 if is_loop else 12))})
                    for i in range(20)
                )
                + "\n",
                encoding="utf-8",
            )
            if is_loop:
                (ed / "musique_loop_off_preds.jsonl").write_text(
                    "\n".join(
                        json.dumps({"row_id": f"M_{i}", "musique_dev_id": f"D_{i}", "hops": 3, "f1_open": 0.43 + jitter, "em_open": 0.43 + jitter})
                        for i in range(20)
                    )
                    + "\n",
                    encoding="utf-8",
                )
                (ed / "longbench_2wikimqa_loop_off_preds.jsonl").write_text(
                    "\n".join(
                        json.dumps({"row_id": f"W_{i}", "cluster_id": f"WC_{i}", "f1_open": 0.42 + jitter, "em_open": 0.42 + jitter})
                        for i in range(10)
                    )
                    + "\n",
                    encoding="utf-8",
                )
                (ed / "longbench_hotpotqa_loop_off_preds.jsonl").write_text(
                    "\n".join(
                        json.dumps({"row_id": f"H_{i}", "cluster_id": f"HC_{i}", "f1_open": 0.40 + jitter, "em_open": 0.40 + jitter})
                        for i in range(10)
                    )
                    + "\n",
                    encoding="utf-8",
                )
                (ed / "code_multihop_loop_off_preds.jsonl").write_text(
                    "\n".join(
                        json.dumps({"row_id": f"C_{i}", "cluster_id": f"CC_{i}", "hops": 3, "correct": int(i < 11)})
                        for i in range(20)
                    )
                    + "\n",
                    encoding="utf-8",
                )
                # Deliberate cross-layer Simpson's Paradox (pooled < 0.40, within-layer == 1.0!)
                (ed / "musique_conditional_omega_records.jsonl").write_text(
                    "\n".join(
                        json.dumps(
                            {
                                "row_id": f"M_{i}",
                                "layer_idx": L,
                                "s2_hits_new_gold_hop": int(i < (16 if L == 3 else 4)),
                                "one_minus_omega": ((0.08 if i < 16 else 0.06) if L == 3 else (0.25 if i < 4 else 0.22)),
                            }
                        )
                        for L in (3, 31)
                        for i in range(20)
                    )
                    + "\n",
                    encoding="utf-8",
                )
            (ed / "summary.json").write_text(
                json.dumps(
                    {
                        "metrics": {
                            "eval_suite": "m2_natural",
                            "loop_geometry": {"arm": arm, "seed": s, "step": 240},
                            "musique_16k": {"n_total": 20, "open_book_f1": f1, "open_book_em": f1},
                            "musique_16k_loop_off": ({"n_total": 20, "open_book_f1": 0.43 + jitter} if is_loop else None),
                            "musique_16k_union_coverage_delta_vs_identity": (0.12 if is_loop else None),
                            "longbench_2wikimqa": {"n_total": 10, "open_book_f1": f1},
                            "code_multihop": {"n_total": 20, "acc_all": 0.8 if is_loop else 0.6},
                            "guardrails": {"ifeval": {"n_total": 541, "prompt_level_strict_acc": 0.735}},
                        }
                    }
                ),
                encoding="utf-8",
            )

    gs = build_gate_summary(
        pilot_dir=p, eval_steps=[240], gpus=[3, 4, 5, 6, 7], seed=42, wall_time_sec=1.0, model_id="Qwen/Qwen3.5-4B", n_resamples=400
    )
    d = gs["metrics"]["decisions_by_step"]["step_240"]
    assert gs["metrics"]["final_verdict"] == "GO_TO_PHASE_1"
    assert d["selected_loop_arm"] == "M2-d"
    assert d["primary_gate_benchmark"] == "musique_16k"
    assert d["missing_gates"] == [] and d["blocking_gates"] == []
    assert set(d["decisions_by_loop_arm"].keys()) == {"M2-c", "M2-d"}
    assert d["decisions_by_loop_arm"]["M2-c"]["verdict"] == "GO_TO_PHASE_1"
    c1 = d["criterion_1_conditional_omega_auroc"]
    assert c1["available"] is True and c1["passes"] is True
    assert c1["pooled_auroc"] < 0.40 and c1["layer_stratified_mean_auroc"] == 1.0
    assert d["longbench_2wikimqa_report"]["available"] is True and d["longbench_2wikimqa_report"]["mech_delta_i_minus_iii"] > 0.05
    assert d["longbench_hotpotqa_report"]["available"] is True
    assert d["code_multihop_report"]["available"] is True and d["code_multihop_report"]["mech_delta_i_minus_iii"] > 0.20
    compact_d = gs["metrics"]["arm_metrics_by_step"]["step_240"]["M2-d"][0]
    assert compact_d["musique_16k_loop_off"] is not None and compact_d["longbench_2wikimqa"] is not None and compact_d["code_multihop"] is not None

    # --- P1-3: Default `eval_steps=[240]` for `m2_natural` (zero dead step-120 evals) + `<68`-tok `keep_mask` guard ---
    dry_dir = tmp_path / "m2_nat_def_steps"
    subprocess.run(
        [
            sys.executable,
            str(_REPO_ROOT / "scripts" / "launch_p20_suite.py"),
            "--suite", "m2_natural",
            "--m2_seeds", "42",
            "--include_m2d",
            "--dry_run",
            "--gpus", "3,4,5,6,7",
            "--pilot_dir", str(dry_dir),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    gs_dry = json.loads((dry_dir / "gate_summary.json").read_text(encoding="utf-8"))
    eval_phases = [e["phase"] for e in gs_dry["metrics"]["execution_log"] if str(e["phase"]).startswith("eval_step_")]
    assert eval_phases and all(ph == "eval_step_240" for ph in eval_phases), f"Expected only eval_step_240, got {eval_phases}"
    train_order = [e["job"]["arm"] for e in gs_dry["metrics"]["execution_log"] if e["phase"] == "train"]
    assert train_order == ["M2-a", "M2-b", "M2-c", "M2-d"]

    # Short `<68`-tok prompt guard in `greedy_generate_batched_exact`
    wrap_c, _, lls_c, _, _ = _build_toy_m2_model("M2-c", b_total=32, init_bq_std=0.15, seed=173)
    for i in range(len(wrap_c.causal_lm.model.layers)):
        wrap_c.causal_lm.model.layers[i] = wrap_c.causal_lm.model.layers[i].layer
    eval_m = wrap_c.causal_lm.eval()
    seen_kms: list[torch.Tensor] = []
    orig_fwd = lls_c[0].forward

    def _spy_short(*a: Any, **kw: Any) -> Any:
        if kw.get("keep_mask") is not None:
            seen_kms.append(kw["keep_mask"].detach().clone())
        return orig_fwd(*a, **kw)

    lls_c[0].forward = _spy_short  # type: ignore[method-assign]
    try:
        _ = greedy_generate_batched_exact(
            eval_m,
            [[10 + t for t in range(32)]],  # 32 < 68 tokens!
            max_new_tokens=1,
            eos_token_ids={2},
            device=torch.device("cpu"),
            tail_window=64,
            prefill_chunk_size=128,
            use_blind_tail_mask=True,
        )
    finally:
        lls_c[0].forward = orig_fwd  # type: ignore[method-assign]
    assert seen_kms and bool(seen_kms[0][:, -1].all().item()), "Short <68-tok prompt must enable Round 2 on final prompt token!"


def test_dense_route_kl_teacher_sdpa_parity_and_stage2_release(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `#164` dense multi-hop `L_score_KL` teacher fix:
    1. `build_route_kl_teacher_loop_config` configures `mode='dense', num_rounds=1`.
    2. `_install_teacher_capture_hooks` dispatches `mode='dense', num_rounds=1` to `dense_sdpa_masked_attention`
       (`F.scaled_dot_product_attention`, zero `scores_1` overhead) with exact `< 1e-5` `teacher_ckpt` cache parity
       vs eager `_masked_attention_with_lse` across both variable-length forked A1 and unforked `s_fork=0` rows.
    3. Multi-layer dense visibility at `L1` flows into deep layer `L3` (differs from `one_shot_sparse` teacher)
       and feeds cleanly into `M2-d` with zero backbone gradient leak.
    4. Stage-2 release triggers iff `is_stage2_unfrozen and stage2_route_loss_mult == 0.0` and frees the entire
       teacher model with zero closure/hook cyclic reference leaks (`weakref() is None`).
    """
    import gc
    import weakref
    import torch.nn.functional as F_mod
    import scripts.train_p20_pilot as train_mod
    from src.models.loop_attention import LoopAttention

    # 1. Production teacher config uses true dense T=1 mode
    t_cfg_prod = build_route_kl_teacher_loop_config(64)
    assert t_cfg_prod.mode == "dense"
    assert t_cfg_prod.num_rounds == 1
    assert t_cfg_prod.B_total == 64 and t_cfg_prod.B_1 is None and t_cfg_prod.B_2 is None

    # 2. Multi-layer (2 global layers: L1 early, L3 deep) dense teacher SDPA vs eager reference
    def _make_2global_teacher(mode: str, b_total: int = 8) -> tuple[Qwen3_5ForCausalLM, list[LoopAttention], dict[str, Any]]:
        torch.manual_seed(314)
        qcfg = Qwen3_5TextConfig(
            vocab_size=256,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            layer_types=["linear_attention", "full_attention", "linear_attention", "full_attention"],
            linear_conv_kernel_dim=4,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            partial_rotary_factor=0.25,
            max_position_embeddings=2048,
        )
        m = Qwen3_5ForCausalLM(qcfg)
        lcfg = LoopAttentionConfig(
            hidden_size=64,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            mode=mode,  # type: ignore[arg-type]
            num_rounds=1,
            r_block=4,
            n_sink=4,
            w_local=16,
            B_total=b_total,
            B_1=None,
            B_2=None,
            bridge_rank=8,
            folded_r=False,
            share_bridge_across_rounds=True,
            router_type="exact_qk",
            exact_qk_agg="prob_max",
            progressive_lse=False,
            ablation="none",
        )
        patch_qwen35_model(m, loop_config=lcfg)
        m.eval()
        for p in m.parameters():
            p.requires_grad = False
        lls = get_loop_attention_layers(m)
        tstate = _install_teacher_capture_hooks(lls)
        return m, lls, tstate

    teacher_sdpa, lls_sdpa, tstate_sdpa = _make_2global_teacher("dense")
    teacher_eager, lls_eager, tstate_eager = _make_2global_teacher("dense")
    teacher_sparse, lls_sparse, tstate_sparse = _make_2global_teacher("one_shot_sparse", b_total=8)
    t_layers = [ll.layer_idx for ll in lls_sdpa]
    assert t_layers == [1, 3]

    spec_d = get_arm_spec("M2-d", m2_budget=32)
    rows = make_dummy_smoke_rows(3, seq_len=384, vocab_size=240)
    # Forked A1 row with variable-length branches (exercises external_additive_mask padding path in SDPA!)
    a1_var = json.loads(json.dumps(rows[0]))
    a1_var["branches"][1]["branch_ids"] = a1_var["branches"][1]["branch_ids"][:-12]
    a1_var["branches"][1]["branch_labels"] = a1_var["branches"][1]["branch_labels"][:-12]
    a1_var["branches"][1]["prompt_len"] = int(a1_var["s_fork"]) + len(a1_var["branches"][1]["branch_ids"]) - 8
    prep_fork = prepare_row(
        a1_var, device=torch.device("cpu"), spec=spec_d, inject_active=False, route_supervision_active=False, tail_window=128
    )
    assert prep_fork.s_fork > 0 and prep_fork.branch_attention_mask is not None

    # Unforked 16K-style K=1 A2 row (s_fork > 0, branch_attention_mask is None — exact m2_natural_16k A2/A3 path!)
    a2_k1 = {
        "bucket": "A2",
        "is_forked": False,
        "input_ids": [12 + ((t * 7) % 220) for t in range(300)],
        "labels": [-100] * 288 + [20 + (t % 50) for t in range(12)],
        "prompt_len": 288,
        "gold_microblocks": [4, 12, 24],
    }
    prep_a2_k1 = prepare_row(
        a2_k1, device=torch.device("cpu"), spec=spec_d, inject_active=False, route_supervision_active=False, tail_window=128
    )
    assert prep_a2_k1.s_fork > 0 and prep_a2_k1.branch_ids.shape[0] == 1 and prep_a2_k1.branch_attention_mask is None

    # Short s_fork == 0 rows (exercises direct single-pass causal SDPA + _teacher_is_branch on s_fork == 0)
    a2_short = {
        "bucket": "A2",
        "is_forked": False,
        "input_ids": [14 + ((t * 5) % 200) for t in range(64)],
        "labels": [-100] * 56 + [30 + (t % 40) for t in range(8)],
        "prompt_len": 56,
        "gold_microblocks": [2, 4, 6],
    }
    prep_short_a2 = prepare_row(
        a2_short, device=torch.device("cpu"), spec=spec_d, inject_active=False, route_supervision_active=False, tail_window=64
    )
    assert prep_short_a2.s_fork == 0 and prep_short_a2.branch_attention_mask is None
    r1_short = {
        "bucket": "R1",
        "is_forked": False,
        "input_ids": [16 + ((t * 3) % 200) for t in range(64)],
        "labels": [16 + ((t * 3) % 200) for t in range(64)],
        "prompt_len": 64,
    }
    prep_short_r1 = prepare_row(
        r1_short, device=torch.device("cpu"), spec=spec_d, inject_active=False, route_supervision_active=False, tail_window=64
    )
    assert prep_short_r1.s_fork == 0 and prep_short_r1.branch_attention_mask is None

    # Spy on F.scaled_dot_product_attention & _compute_exact_qk_block_scores during dense SDPA teacher extraction
    sdpa_calls: list[tuple[bool, bool]] = []
    orig_sdpa = F_mod.scaled_dot_product_attention

    def _spy_sdpa(*a: Any, **kw: Any) -> torch.Tensor:
        sdpa_calls.append((bool(kw.get("is_causal", False)), kw.get("attn_mask", None) is not None))
        return orig_sdpa(*a, **kw)

    scores1_calls = 0
    orig_scores = LoopAttention._compute_exact_qk_block_scores

    def _spy_scores(self_m: Any, *a: Any, **kw: Any) -> torch.Tensor:
        nonlocal scores1_calls
        scores1_calls += 1
        return orig_scores(self_m, *a, **kw)

    with monkeypatch.context() as mp:
        mp.setattr(F_mod, "scaled_dot_product_attention", _spy_sdpa)
        mp.setattr(LoopAttention, "_compute_exact_qk_block_scores", _spy_scores)
        tcache_fork_sdpa = extract_teacher_kl_cache(
            teacher_sdpa, tstate_sdpa, t_layers, prep_fork, rand_queries=16, min_pos=64, deep_agg="max", rng_seed_base=42
        )
        fork_sdpa_calls = list(sdpa_calls)
        sdpa_calls.clear()
        tcache_k1_sdpa = extract_teacher_kl_cache(
            teacher_sdpa, tstate_sdpa, t_layers, prep_a2_k1, rand_queries=16, min_pos=64, deep_agg="max", rng_seed_base=43
        )
        k1_sdpa_calls = list(sdpa_calls)
        sdpa_calls.clear()
        tcache_short_a2_sdpa = extract_teacher_kl_cache(
            teacher_sdpa, tstate_sdpa, t_layers, prep_short_a2, rand_queries=8, min_pos=24, deep_agg="max", rng_seed_base=44
        )
        short_sdpa_calls = list(sdpa_calls)
        sdpa_calls.clear()
        tcache_short_r1_sdpa = extract_teacher_kl_cache(
            teacher_sdpa, tstate_sdpa, t_layers, prep_short_r1, rand_queries=8, min_pos=24, deep_agg="max", rng_seed_base=45
        )
        short_r1_sdpa_calls = list(sdpa_calls)

    assert scores1_calls == 0, f"Dense teacher must NEVER run sparse scores_1 exact-QK router, got {scores1_calls} call(s)!"
    # Forked rows (A1 K=4 & A2 K=1): 2 global layers x (1 causal prefix + 1 masked branch) = 4 SDPA calls
    assert len(fork_sdpa_calls) == 4 and fork_sdpa_calls.count((True, False)) == 2 and fork_sdpa_calls.count((False, True)) == 2
    assert len(k1_sdpa_calls) == 4 and k1_sdpa_calls.count((True, False)) == 2 and k1_sdpa_calls.count((False, True)) == 2
    # Short s_fork=0 rows: 2 global layers x 1 causal fast-path SDPA call = 2 calls each
    assert short_sdpa_calls == [(True, False), (True, False)]
    assert short_r1_sdpa_calls == [(True, False), (True, False)]

    # Reference eager dense teacher extraction (bypass dense_sdpa_masked_attention -> eager LoopAttention._masked_attention_with_lse)
    def _eager_ref(m: LoopAttention, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, vm: torch.Tensor, ext: torch.Tensor | None = None):
        return LoopAttention._masked_attention_with_lse(m, q, k, v, vm, ext)

    with monkeypatch.context() as mp:
        mp.setattr(train_mod, "dense_sdpa_masked_attention", _eager_ref)
        tcache_fork_eager = extract_teacher_kl_cache(
            teacher_eager, tstate_eager, t_layers, prep_fork, rand_queries=16, min_pos=64, deep_agg="max", rng_seed_base=42
        )
        tcache_k1_eager = extract_teacher_kl_cache(
            teacher_eager, tstate_eager, t_layers, prep_a2_k1, rand_queries=16, min_pos=64, deep_agg="max", rng_seed_base=43
        )
        tcache_short_a2_eager = extract_teacher_kl_cache(
            teacher_eager, tstate_eager, t_layers, prep_short_a2, rand_queries=8, min_pos=24, deep_agg="max", rng_seed_base=44
        )
        tcache_short_r1_eager = extract_teacher_kl_cache(
            teacher_eager, tstate_eager, t_layers, prep_short_r1, rand_queries=8, min_pos=24, deep_agg="max", rng_seed_base=45
        )

    # Exact cache parity (< 1e-5) across ALL row shapes (rand & task_deep)
    for tc_s, tc_e, tag, expect_rand, expect_task in (
        (tcache_fork_sdpa, tcache_fork_eager, "fork_k4", True, True),
        (tcache_k1_sdpa, tcache_k1_eager, "a2_k1", True, True),
        (tcache_short_a2_sdpa, tcache_short_a2_eager, "short_a2_sfork0", False, True),
        (tcache_short_r1_sdpa, tcache_short_r1_eager, "short_r1_sfork0", True, False),
    ):
        assert tc_s["rand"].keys() == tc_e["rand"].keys()
        if expect_rand:
            assert len(tc_s["rand"]) > 0, f"Expected non-empty rand cache for {tag}"
        for key in tc_s["rand"]:
            q_s, m_s = tc_s["rand"][key]
            q_e, m_e = tc_e["rand"][key]
            assert torch.equal(q_s, q_e)
            diff = float((m_s - m_e).abs().max().item())
            assert diff < 1e-5, f"{tag} rand parity mismatch at {key}: max_diff={diff}"
        assert tc_s["task_deep"].keys() == tc_e["task_deep"].keys()
        if expect_task:
            assert len(tc_s["task_deep"]) > 0, f"Expected non-empty task_deep cache for {tag}"
        for b_idx in tc_s["task_deep"]:
            qt_s, mt_s = tc_s["task_deep"][b_idx]
            qt_e, mt_e = tc_e["task_deep"][b_idx]
            assert torch.equal(qt_s, qt_e)
            diff = float((mt_s - mt_e).abs().max().item())
            assert diff < 1e-5, f"{tag} task_deep parity mismatch at branch {b_idx}: max_diff={diff}"

    # Verify dense L1 visibility genuinely changes L3 representations vs one_shot_sparse teacher
    tcache_k1_sparse = extract_teacher_kl_cache(
        teacher_sparse, tstate_sparse, t_layers, prep_a2_k1, rand_queries=16, min_pos=64, deep_agg="max", rng_seed_base=43
    )
    l3_dense_vs_sparse = float((tcache_k1_sdpa["rand"][(3, 0)][1] - tcache_k1_sparse["rand"][(3, 0)][1]).abs().max().item())
    assert l3_dense_vs_sparse > 1e-4, f"Expected dense L1 visibility to alter L3 attention mass vs sparse teacher, got {l3_dense_vs_sparse}"

    # 3. End-to-end student M2-d consumption of dense teacher cache (zero backbone grad leak under CE=0)
    wrap_s, spec_s, lls_s, tel_s, hs_s = _build_toy_m2_model("M2-d", b_total=32, init_bq_std=0.15, seed=91)
    # Build matching single-layer cache key for wrap_s (whose global layer is L3)
    hs_s["plan"] = prep_fork.injection_plan
    hs_s["route_grad_scale"] = 0.0
    hs_s["route_kl_grad_scale"] = 0.5
    hs_s["route_kl_teacher"] = "teacher_ckpt"
    hs_s["teacher_cache"] = tcache_fork_sdpa
    hs_s["route_kl_task_min_gold_mass"] = 0.0
    wrap_s.zero_grad(set_to_none=True)
    loss_d, _ = wrap_s(
        prep_fork.prefix_ids,
        prep_fork.branch_ids,
        prep_fork.branch_keep_masks,
        branch_attention_mask=prep_fork.branch_attention_mask,
        branch_labels=prep_fork.branch_labels,
        num_rounds=2,
        task_weight=0.0,
        gradient_checkpointing=True,
    )
    assert torch.isfinite(loss_d)
    loss_d.backward()
    rs_d = build_route_step_summary(tel_s, device=torch.device("cpu"))
    assert rs_d["route_kl_rand"] is not None and rs_d["route_kl_rand_count"] > 0
    assert rs_d["route_kl_task"] is not None and rs_d["route_kl_task_count"] > 0
    bridge_tags = (".self_attn.bridge_A.", ".self_attn.bridge_Bq.", ".self_attn.bridge_P.", ".self_attn.lambda_q")
    for name, param in wrap_s.named_parameters():
        is_bridge = any(t in name or name.endswith(t) for t in bridge_tags)
        if is_bridge:
            assert param.grad is not None and float(param.grad.abs().max().item()) > 1e-7
        else:
            assert param.grad is None or float(param.grad.abs().max().item()) == 0.0, f"Backbone leak on {name}"

    # 4. Stage-2 teacher release policy + zero-leak weakref verification
    assert should_release_stage2_teacher(is_stage2_unfrozen=False, stage2_route_loss_mult=0.0, teacher_model=teacher_sdpa) is False
    assert should_release_stage2_teacher(is_stage2_unfrozen=True, stage2_route_loss_mult=0.1, teacher_model=teacher_sdpa) is False
    assert should_release_stage2_teacher(is_stage2_unfrozen=True, stage2_route_loss_mult=0.0, teacher_model=None) is False
    assert should_release_stage2_teacher(is_stage2_unfrozen=True, stage2_route_loss_mult=0.0, teacher_model=teacher_sdpa) is True

    ref_model = weakref.ref(teacher_sdpa)
    ref_layer = weakref.ref(lls_sdpa[0])
    detach_teacher_capture_hooks(teacher_sdpa, tstate_sdpa)
    del teacher_sdpa, lls_sdpa, tstate_sdpa
    gc.collect()
    assert ref_model() is None and ref_layer() is None, "Teacher model or hooked LoopAttention leaked after Stage-2 release!"


def test_m2d_v2_frozen_backbone_stage2_ce_and_self_kl(tmp_path: Path) -> None:
    """Verify `#185` `M2-d v2` Frozen-Backbone 2-Stage Loop Adapter:
    1. Multi-layer (`L1` + `L3`) `PrefixForkTrainWrapper` + `gradient_checkpointing=True` (`use_reentrant=False`)
       with `full_frozen_backbone=True`:
       - Stage 1 (`steps 1..2`): `CE=0`, dense teacher active, `merge_bias == 0.0` exact, `backbone_max_delta == 0.0`.
       - Step 3 transition: `should_release_stage2_teacher(..., stage2_keep_self_kl=True)` releases dense teacher
         (`weakref() is None`), switches `L_score_KL` to `self_exact`, disables `L_route`, keeps `KL(R) + L_shift` active.
       - Stage 2 (`steps 3..4`): `CE_gt > 0` active; ALL `{bridge_A, bridge_Bq, lambda_q, merge_bias}` across BOTH
         `L1` and `L3` get nonzero finite grads; `merge_bias` moves from `0.0`; EVERY backbone param has exact `0.0` drift.
    2. Real 4-layer `Qwen3.5-4B` CPU subprocess running `scripts/train_p20_pilot.py` end-to-end with
       `--freeze-backbone-steps 4 --stage1-steps 2 --max-steps 4 --stage2-route-loss-mult 0.0 --stage2-keep-self-kl --unfreeze-merge-bias`.
    3. `scripts/launch_p20_suite.py` forwards `--m2d_stage1_steps`, `--m2d_stage2_keep_self_kl`, `--m2d_stage2_backbone_lr`
       only to `M2-d` (100% backward compatible when unset).
    """
    import gc
    import os
    import weakref

    # --- Part 1: Multi-layer (L1 + L3) frozen-backbone checkpointing grad flow & Stage-1 -> Stage-2 transition ---
    def _make_2global_student_and_teacher(seed: int = 404):
        torch.manual_seed(seed)
        qcfg = Qwen3_5TextConfig(
            vocab_size=256,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            layer_types=["linear_attention", "full_attention", "linear_attention", "full_attention"],
            linear_conv_kernel_dim=4,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            partial_rotary_factor=0.25,
            max_position_embeddings=2048,
        )
        m_s = Qwen3_5ForCausalLM(qcfg)
        spec_d = get_arm_spec("M2-d", m2_budget=32)
        lcfg_s = LoopAttentionConfig(
            hidden_size=64,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            mode="disjoint_loop_sparse",
            num_rounds=2,
            r_block=4,
            n_sink=4,
            w_local=16,
            B_total=32,
            B_1=16,
            B_2=16,
            bridge_rank=8,
            folded_r=False,
            share_bridge_across_rounds=True,
            router_type="exact_qk",
            exact_qk_agg="prob_max",
            progressive_lse=False,
            ablation="none",
        )
        patch_qwen35_model(m_s, loop_config=lcfg_s)
        lls_s = get_loop_attention_layers(m_s)
        for ll in lls_s:
            with torch.no_grad():
                ll.merge_bias.zero_()
            ll.merge_bias.requires_grad = True
        # Full frozen backbone: ONLY bridge_A, bridge_Bq, lambda_q, merge_bias require grad!
        bridge_tags = (".self_attn.bridge_A.", ".self_attn.bridge_Bq.", ".self_attn.lambda_q", ".self_attn.merge_bias")
        for n, p in m_s.named_parameters():
            if not any(t in n or n.endswith(t) for t in bridge_tags):
                p.requires_grad = False
        tel_s = LayerTelemetryBuffer()
        hs_s = install_p20_loop_hooks(lls_s, tel_s)
        for i in range(len(m_s.model.layers)):
            m_s.model.layers[i] = PrefixForkLayer(m_s.model.layers[i])
        wrap_s = PrefixForkTrainWrapper(m_s)

        # Dense T=1 teacher with matching architecture
        torch.manual_seed(seed + 1)
        m_t = Qwen3_5ForCausalLM(qcfg)
        lcfg_t = LoopAttentionConfig(
            hidden_size=64,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            mode="dense",
            num_rounds=1,
            r_block=4,
            n_sink=4,
            w_local=16,
            B_total=32,
            B_1=None,
            B_2=None,
            bridge_rank=8,
            folded_r=False,
            share_bridge_across_rounds=True,
            router_type="exact_qk",
            exact_qk_agg="prob_max",
            progressive_lse=False,
            ablation="none",
        )
        patch_qwen35_model(m_t, loop_config=lcfg_t)
        m_t.eval()
        for p in m_t.parameters():
            p.requires_grad = False
        lls_t = get_loop_attention_layers(m_t)
        tstate_t = _install_teacher_capture_hooks(lls_t)
        return wrap_s, spec_d, lls_s, tel_s, hs_s, m_t, lls_t, tstate_t

    wrap_s, spec_d, lls_s, tel_s, hs_s, teacher_m, lls_t, tstate_t = _make_2global_student_and_teacher()
    t_layers = [ll.layer_idx for ll in lls_t]
    assert [ll.layer_idx for ll in lls_s] == [1, 3]

    groups, counts = build_optimizer_param_groups(wrap_s, spec_d, mode="train", merge_bias_lr=1e-3)
    assert set(counts.keys()) == {"bridge_A", "bridge_Bq", "scalars", "merge_bias"}
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), eps=1e-8)

    # Snapshot every frozen backbone parameter before training
    bb_snap = {n: p.detach().clone() for n, p in wrap_s.named_parameters() if not p.requires_grad}
    assert len(bb_snap) > 20

    rows = make_dummy_smoke_rows(4, seq_len=384, vocab_size=240)
    a1_row = rows[0]
    for idx, br in enumerate(a1_row["branches"]):
        br["gold_microblocks"] = [3 + idx * 3, 10 + idx * 3, 18 + idx * 3]

    ref_teacher = weakref.ref(teacher_m)
    ref_tlayer = weakref.ref(lls_t[0])

    # Steps 1..2: Stage 1 (CE=0, dense teacher active, merge_bias stays bitwise 0.0)
    for step in (1, 2):
        tel_s.reset()
        prep = prepare_row(a1_row, device=torch.device("cpu"), spec=spec_d, inject_active=False, route_supervision_active=True, tail_window=128)
        tcache = extract_teacher_kl_cache(teacher_m, tstate_t, t_layers, prep, rand_queries=12, min_pos=64, deep_agg="max", rng_seed_base=step * 17)
        hs_s["step"] = step
        hs_s["ga_idx"] = 0
        hs_s["plan"] = prep.injection_plan
        hs_s["route_grad_scale"] = 0.3 / len(lls_s)
        hs_s["route_kl_grad_scale"] = 0.2 / len(lls_s)
        hs_s["route_shift_grad_scale"] = 0.1 / len(lls_s)
        hs_s["route_kl_teacher"] = "teacher_ckpt"
        hs_s["teacher_cache"] = tcache
        hs_s["route_kl_min_pos"] = 64
        hs_s["route_kl_task_min_gold_mass"] = 0.0
        for g in groups:
            g["lr"] = 0.0 if g["name"] == "merge_bias" else 5e-4
        opt.zero_grad(set_to_none=True)
        loss, _ = wrap_s(
            prep.prefix_ids, prep.branch_ids, prep.branch_keep_masks,
            branch_labels=prep.branch_labels, num_rounds=2, task_weight=0.0, gradient_checkpointing=True,
        )
        assert float(loss.item()) == 0.0
        loss.backward()
        for g in groups:
            if g["name"] == "merge_bias":
                for p in g["params"]:
                    p.grad = None
        opt.step()
        rs = build_route_step_summary(tel_s, device=torch.device("cpu"))
        assert rs["route_loss"] is not None and rs["route_kl_rand"] is not None and rs["route_kl_task"] is not None
        assert all(float(ll.merge_bias.abs().max().item()) == 0.0 for ll in lls_s)

    # Step 3 transition: stage2_keep_self_kl=True releases external teacher EVEN when stage2_route_loss_mult > 0
    assert should_release_stage2_teacher(is_stage2=False, stage2_route_loss_mult=0.0, stage2_keep_self_kl=True, teacher_model=teacher_m) is False
    assert should_release_stage2_teacher(is_stage2=True, stage2_route_loss_mult=0.5, stage2_keep_self_kl=True, teacher_model=teacher_m) is True
    assert should_release_stage2_teacher(is_stage2=True, stage2_route_loss_mult=0.0, stage2_keep_self_kl=True, teacher_model=teacher_m) is True
    detach_teacher_capture_hooks(teacher_m, tstate_t)
    del teacher_m, lls_t, tstate_t
    gc.collect()
    assert ref_teacher() is None and ref_tlayer() is None, "Dense teacher leaked on Stage-2 keep_self_kl release!"

    # Steps 3..4: Stage 2 (full_frozen_backbone=True, CE_gt=1.0, L_route=0, self_exact KL(R)+L_shift active, merge_bias trained!)
    for step in (3, 4):
        tel_s.reset()
        prep = prepare_row(a1_row, device=torch.device("cpu"), spec=spec_d, inject_active=False, route_supervision_active=False, tail_window=128)
        hs_s["step"] = step
        hs_s["ga_idx"] = 0
        hs_s["plan"] = prep.injection_plan
        hs_s["route_grad_scale"] = 0.0
        hs_s["route_kl_grad_scale"] = 0.2 / len(lls_s)
        hs_s["route_shift_grad_scale"] = 0.1 / len(lls_s)
        hs_s["route_kl_teacher"] = "self_exact"
        hs_s["teacher_cache"] = None
        hs_s["route_kl_min_pos"] = 64
        for g in groups:
            g["lr"] = 1e-3 if g["name"] == "merge_bias" else 5e-5
        opt.zero_grad(set_to_none=True)
        loss, _ = wrap_s(
            prep.prefix_ids, prep.branch_ids, prep.branch_keep_masks,
            branch_labels=prep.branch_labels, num_rounds=2, task_weight=1.0, gradient_checkpointing=True,
        )
        assert torch.isfinite(loss) and float(loss.item()) > 0.0
        loss.backward()

        # CRITICAL CHECK (#185): ALL 4 param families at BOTH L1 and L3 must get strictly nonzero finite grads!
        for ll in lls_s:
            for pname, p in (
                ("bridge_A", ll.bridge_A.weight),
                ("bridge_Bq", ll.bridge_Bq.weight),
                ("lambda_q", ll.lambda_q),
                ("merge_bias", ll.merge_bias),
            ):
                assert p.grad is not None and torch.isfinite(p.grad).all(), f"Missing/NaN grad on L{ll.layer_idx}.{pname}"
                assert float(p.grad.abs().max().item()) > 1e-7, f"Zero grad on L{ll.layer_idx}.{pname} under frozen-backbone ckpt!"
        opt.step()

        rs = build_route_step_summary(tel_s, device=torch.device("cpu"))
        assert rs["route_loss"] is None and rs["route_kl_task"] is None
        assert rs["route_kl_rand"] is not None and rs["route_kl_rand_count"] > 0
        assert rs["route_shift"] is not None and rs["route_shift"] >= 0.0

    # Verify merge_bias moved away from 0.0 at BOTH layers while EVERY backbone param stayed bitwise identical!
    for ll in lls_s:
        assert float(ll.merge_bias.abs().max().item()) > 1e-5, f"L{ll.layer_idx}.merge_bias failed to move in Stage 2!"
    for n, p in wrap_s.named_parameters():
        if n in bb_snap:
            assert torch.equal(p.detach(), bb_snap[n]), f"Frozen backbone param {n} drifted!"

    # --- Part 2: Real 4-layer Qwen3.5-4B CPU subprocess running exact M2-d v2 CLI flags ---
    out_v2 = tmp_path / "m2d_v2_cpu_smoke"
    cp = subprocess.run(
        [
            sys.executable,
            str(_REPO_ROOT / "scripts" / "train_p20_pilot.py"),
            "--arm", "M2-d",
            "--dummy-smoke",
            "--no-fsdp",
            "--num-layers-override", "4",
            "--seq-len-override", "384",
            "--m2-budget", "32",
            "--max-steps", "4",
            "--grad-accum", "1",
            "--save-steps", "2,4",
            "--log-interval", "1",
            "--route-loss-weight", "0.3",
            "--route-kl-weight", "0.2",
            "--route-kl-teacher", "teacher_ckpt",
            "--route-kl-teacher-ckpt", "base",
            "--route-kl-rand-queries", "8",
            "--route-shift-weight", "0.1",
            "--freeze-backbone-steps", "4",
            "--stage1-steps", "2",
            "--stage2-route-loss-mult", "0.0",
            "--stage2-keep-self-kl",
            "--bridge-lr", "5e-4",
            "--stage2-bridge-lr", "5e-5",
            "--unfreeze-merge-bias",
            "--merge-bias-lr", "1e-3",
            "--per-group-grad-clip",
            "--output-dir", str(out_v2),
        ],
        check=True,
        capture_output=True,
        text=True,
        env={**dict(os.environ), "CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1"},
    )
    assert "Stage-2 entry (step=3): released frozen route_kl_teacher_model (stage2_keep_self_kl=True" in cp.stdout
    v2_sum = json.loads((out_v2 / "summary.json").read_text(encoding="utf-8"))["metrics"]
    assert v2_sum["backbone_max_delta"] == 0.0
    assert "backbone" not in v2_sum["trainable_param_counts"]
    assert set(v2_sum["trainable_param_counts"].keys()) == {"bridge_A", "bridge_Bq", "scalars", "merge_bias"}
    assert v2_sum["freeze_backbone_steps"] == 4 and v2_sum["stage1_steps"] == 2
    assert v2_sum["stage2_keep_self_kl"] is True and v2_sum["unfreeze_merge_bias"] is True

    m_rows = [json.loads(line) for line in (out_v2 / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(m_rows) == 4
    # Steps 1..2: Stage 1 (CE=0, dense teacher_ckpt, backbone frozen)
    for r in m_rows[:2]:
        assert r["backbone_frozen"] is True and r["stage2_active"] is False
        assert r["task_weight"] == 0.0 and r["loss"] == 0.0
        assert r["route_kl_teacher_active"] == "teacher_ckpt"
        assert r["route_kl_rand"] is not None and r["route_shift"] is not None
    # Steps 3..4: Stage 2 (CE_gt=1.0, self_exact KL(R)+L_shift active, L_route OFF, backbone STILL frozen!)
    for r in m_rows[2:]:
        assert r["backbone_frozen"] is True and r["stage2_active"] is True
        assert r["task_weight"] == 1.0 and r["loss"] > 0.0
        assert r["route_kl_teacher_active"] == "self_exact"
        assert r["route_loss"] is None and r["route_kl_task"] is None
        assert r["route_kl_rand"] is not None and r["route_shift"] is not None
        assert r["group_grad_norms"]["merge_bias"] > 0.0

    sd2 = torch.load(out_v2 / "ckpt_step_2" / "model.pt", map_location="cpu", weights_only=True)
    sd4 = torch.load(out_v2 / "ckpt_step_4" / "model.pt", map_location="cpu", weights_only=True)
    assert float(sd2["model.layers.3.self_attn.merge_bias"].float().abs().max().item()) == 0.0
    assert float(sd4["model.layers.3.self_attn.merge_bias"].float().abs().max().item()) > 1e-5
    assert torch.equal(sd2["model.layers.3.self_attn.k_proj.weight"], sd4["model.layers.3.self_attn.k_proj.weight"])

    # --- Part 3: Launcher wiring (`--m2d_stage1_steps`, `--m2d_stage2_keep_self_kl`, `--m2d_stage2_backbone_lr`) ---
    jobs_v2 = build_m2_matrix(
        pilot_dir=tmp_path / "m2d_v2_launch",
        m2_budget=64,
        seeds=[42],
        train_steps=180,
        eval_steps=[180],
        include_m2d=True,
        unfreeze_merge_bias=True,
        merge_bias_lr=1e-3,
        m2d_init_backbone_from="auto",
        m2d_freeze_backbone_steps=180,
        m2d_stage1_steps=120,
        m2d_stage2_route_loss_mult=0.0,
        m2d_stage2_keep_self_kl=True,
        m2d_stage2_backbone_lr=3e-7,
    )
    cmds_by_arm = {
        j.arm: " ".join(
            build_train_command(j, gpus=[3, 4, 5, 6, 7], data_dir=tmp_path, pilot_dir=tmp_path / "m2d_v2_launch", model_id="Qwen/Qwen3.5-4B", grad_accum=2, master_port=29510)
        )
        for j in jobs_v2
    }
    assert "--stage1-steps 120" in cmds_by_arm["M2-d"]
    assert "--stage2-keep-self-kl" in cmds_by_arm["M2-d"]
    assert "--stage2-backbone-lr 3e-07" in cmds_by_arm["M2-d"]
    assert "--freeze-backbone-steps 180" in cmds_by_arm["M2-d"]
    for other_arm in ("M2-a", "M2-b", "M2-c"):
        assert "--stage1-steps" not in cmds_by_arm[other_arm]
        assert "--stage2-keep-self-kl" not in cmds_by_arm[other_arm]
        assert "--stage2-backbone-lr" not in cmds_by_arm[other_arm]

    # Backward compat: unset defaults omit all 3 new flags cleanly
    jobs_def = build_m2_matrix(pilot_dir=tmp_path / "m2d_def", m2_budget=64, seeds=[42], include_m2d=True)
    cmd_d_def = " ".join(
        build_train_command(jobs_def[-1], gpus=[3, 4, 5, 6, 7], data_dir=tmp_path, pilot_dir=tmp_path / "m2d_def", model_id="Qwen/Qwen3.5-4B", grad_accum=2, master_port=29510)
    )
    assert "--stage1-steps" not in cmd_d_def and "--stage2-keep-self-kl" not in cmd_d_def and "--stage2-backbone-lr" not in cmd_d_def

    # Dry-run CLI end-to-end check on launch_p20_suite.py
    dry_v2 = tmp_path / "m2d_v2_dry"
    subprocess.run(
        [
            sys.executable,
            str(_REPO_ROOT / "scripts" / "launch_p20_suite.py"),
            "--suite", "m2_natural",
            "--m2_seeds", "42",
            "--train_steps", "180",
            "--include_m2d",
            "--unfreeze_merge_bias",
            "--m2d_freeze_backbone_steps", "180",
            "--m2d_stage1_steps", "120",
            "--m2d_stage2_route_loss_mult", "0.0",
            "--m2d_stage2_keep_self_kl",
            "--m2d_stage2_backbone_lr", "3e-7",
            "--dry_run",
            "--gpus", "3,4,5,6,7",
            "--pilot_dir", str(dry_v2),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    gs_v2 = json.loads((dry_v2 / "gate_summary.json").read_text(encoding="utf-8"))
    d_cmd = [e["command"] for e in gs_v2["metrics"]["execution_log"] if e["phase"] == "train" and e["job"]["arm"] == "M2-d"][0]
    assert "--stage1-steps 120" in d_cmd and "--stage2-keep-self-kl" in d_cmd and "--stage2-backbone-lr 3e-07" in d_cmd


# ==============================================================================
# 9. Tier-A `#193` Audit Fix Bundle Regression Suite (P0-1/2, P1-1..5, P1-7..13, P2)
# ==============================================================================


def test_tier_a_core_models_left_pad_budget_and_prefix_fork_unwrap() -> None:
    """Verify Tier-A core model fixes (`P1-1`, `P1-2`, `P1-3`):
    - `P1-1`: `build_partition_masks(..., pad_left=...)` preserves real initial sinks `[p_b, p_b+n_sink)` with
      zero gap/overlap; `past_key_values` persists `pad_left` across decode steps; `greedy_generate_batched_short`
      is bit-exact invariant between mixed-length `bsz=2` and `bsz=1` under sparse `T=2` AND enables Round 2
      on the final prompt token for `<68`-tok prompts (`else: keep_mask[i, -1] = True`).
    - `P1-2`: `LoopAttention.get_round_budget(0, num_rounds=1)` returns `B_total` even when `round_budgets` is set.
    - `P1-3`: `PrefixForkLayer` exposes `.self_attn` (raising `AttributeError` on GDN layers) and `qwen35_patch`
      helpers unwrap `PrefixForkLayer` cleanly (`get_loop_attention_layers`, `find_full_attention_layers`, `patch_qwen35_model`).
    """
    # --- P1-1a: `build_partition_masks` left-padding zero-gap / zero-overlap + real sink retention ---
    pad_left = torch.tensor([0, 12], dtype=torch.long)
    fixed, cand = build_partition_masks(
        seq_len_q=40,
        seq_len_k=40,
        r_block=4,
        n_sink=4,
        w_local=16,
        device=torch.device("cpu"),
        pad_left=pad_left,
    )
    assert fixed.shape == (2, 40, 40) and cand.shape == (2, 40, 10)
    cand_tok = cand.repeat_interleave(4, dim=-1)
    # Row 0 (pad=0): exact parity with pad_left=None
    fixed_ref, cand_ref = build_partition_masks(
        seq_len_q=40, seq_len_k=40, r_block=4, n_sink=4, w_local=16, device=torch.device("cpu")
    )
    assert torch.equal(fixed[0], fixed_ref) and torch.equal(cand[0], cand_ref)
    # Row 1 (pad=12): tokens 12..15 are fixed sinks for ALL real queries q >= 15; zero pad tokens < 12 in cand or fixed!
    assert not bool(cand_tok[1, :, :12].any().item())
    assert not bool(fixed[1, :, :12].any().item())
    assert bool(fixed[1, 15:, 12:16].all().item()), "Real initial sink tokens [12..15] must be retained!"
    # Exact causal disjoint union on all real tokens [12..q] for every real query q >= 12
    for q in range(12, 40):
        f_row = fixed[1, q]
        c_row = cand_tok[1, q]
        assert not bool((f_row & c_row).any().item()), f"Overlap at q={q}"
        expected_real = torch.zeros(40, dtype=torch.bool)
        expected_real[12 : q + 1] = True
        assert torch.equal(f_row | c_row, expected_real), f"Gap or future leak at q={q}"

    # --- P1-1b: Bit-exact sparse decode batch invariance in `greedy_generate_batched_short` + `<68` fallback ---
    wrap_c, _, lls_c, _, _ = _build_toy_m2_model("M2-c", b_total=16, init_bq_std=0.15, seed=211)
    # Unwrap for eval generation
    for i in range(len(wrap_c.causal_lm.model.layers)):
        wrap_c.causal_lm.model.layers[i] = wrap_c.causal_lm.model.layers[i].layer
    eval_m = wrap_c.causal_lm.eval()

    # Test BOTH (a) lengths differing by a multiple of r_block=4 (len=24 vs len=40 -> left-padded in SAME batch!)
    # AND (b) lengths differing by non-multiple of r_block=4 (len=25 vs len=38 -> sub-batched by len % r_block!)
    for p_pair in (
        [[10 + (t % 200) for t in range(24)], [20 + (t % 200) for t in range(40)]],
        [[11 + (t % 200) for t in range(25)], [21 + (t % 200) for t in range(38)]],
    ):
        ind_0 = greedy_generate_batched_short(
            eval_m, [p_pair[0]], max_new_tokens=6, eos_token_ids={2}, pad_token_id=0,
            device=torch.device("cpu"), tail_window=64, prefill_chunk_size=128, use_blind_tail_mask=True,
        )[0]
        ind_1 = greedy_generate_batched_short(
            eval_m, [p_pair[1]], max_new_tokens=6, eos_token_ids={2}, pad_token_id=0,
            device=torch.device("cpu"), tail_window=64, prefill_chunk_size=128, use_blind_tail_mask=True,
        )[0]
        batched = greedy_generate_batched_short(
            eval_m, p_pair, max_new_tokens=6, eos_token_ids={2}, pad_token_id=0,
            device=torch.device("cpu"), tail_window=64, prefill_chunk_size=128, use_blind_tail_mask=True,
        )
        assert batched[0] == ind_0, f"Batch invariance mismatch on row 0: {batched[0]} vs {ind_0}"
        assert batched[1] == ind_1, f"Batch invariance mismatch on row 1: {batched[1]} vs {ind_1}"

    # Verify `<68`-tok `keep_mask` fallback on `greedy_generate_batched_short`
    seen_short_kms: list[torch.Tensor] = []
    orig_fwd = lls_c[0].forward

    def _spy_km(*a: Any, **kw: Any) -> Any:
        if kw.get("keep_mask") is not None and kw["keep_mask"].shape[1] > 1:
            seen_short_kms.append(kw["keep_mask"].detach().clone())
        return orig_fwd(*a, **kw)

    lls_c[0].forward = _spy_km  # type: ignore[method-assign]
    try:
        _ = greedy_generate_batched_short(
            eval_m, [[12 + t for t in range(20)]], max_new_tokens=1, eos_token_ids={2}, pad_token_id=0,
            device=torch.device("cpu"), tail_window=64, prefill_chunk_size=128, use_blind_tail_mask=True,
        )
    finally:
        lls_c[0].forward = orig_fwd  # type: ignore[method-assign]
    assert seen_short_kms and bool(seen_short_kms[0][:, -1].all().item())

    # --- P1-2: `get_round_budget()` with `num_rounds == 1` returns `B_total` ---
    cfg_b = LoopAttentionConfig(
        hidden_size=64, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        mode="disjoint_loop_sparse", num_rounds=2, r_block=4, n_sink=4, w_local=16,
        B_total=64, B_1=32, B_2=32, round_budgets=(32, 32), bridge_rank=8,
    )
    ll_b = LoopAttention(cfg_b, layer_idx=3)
    assert ll_b.get_round_budget(0, num_rounds=1) == 64, "num_rounds=1 must use full B_total, NOT round_budgets[0]!"
    assert ll_b.get_round_budget(0, num_rounds=2) == 32
    assert ll_b.get_round_budget(0, round_budgets=(24,), num_rounds=1) == 24

    # --- P1-3: `PrefixForkLayer` unwrapping & `.self_attn` property ---
    wrap_pf, _, lls_pf, _, _ = _build_toy_m2_model("M2-c", b_total=32, seed=213)
    m_pf = wrap_pf.causal_lm
    assert isinstance(m_pf.model.layers[0], PrefixForkLayer) and isinstance(m_pf.model.layers[3], PrefixForkLayer)
    assert hasattr(m_pf.model.layers[0], "self_attn") is False, "Wrapped GDN layer must NOT expose .self_attn!"
    assert hasattr(m_pf.model.layers[3], "self_attn") is True
    assert m_pf.model.layers[3].self_attn is lls_pf[0]
    assert [idx for idx, _ in find_full_attention_layers(m_pf)] == [3]
    assert get_loop_attention_layers(m_pf) == [lls_pf[0]]
    # Re-patching an already PrefixForkLayer-wrapped model succeeds without AttributeError
    patched_again = patch_qwen35_model(m_pf, loop_config=lls_pf[0].config)
    assert patched_again == [3] and len(get_loop_attention_layers(m_pf)) == 1


def test_tier_a_trainer_base_kd_fsdp_scope_scalars_lr_and_gqa_kl(tmp_path: Path) -> None:
    """Verify Tier-A trainer fixes (`P0-2`, `P1-4`, `P1-5`):
    - `P0-2`: `PrefixForkTrainWrapper` executes `chunked_base_kd_loss` INSIDE `forward()` (root FSDP2 scope)
      with `torch_checkpoint` over `lm_head`, and `train_p20_pilot.py` loads `base_teacher_model` with `sdpa`.
    - `P1-5`: Exact GQA per-head softmax order in `L_score_KL` yields `KL(q_1 || q_1) < 1e-6` & zero grad!
    - `P1-4`: `scalars` (`lambda_q`) follows Stage-1/Stage-2 WSD schedule & `--stage2-scalars-lr` scaling.
    """
    import os
    from scripts.train_p20_pilot import RowInjectionPlan, _compute_exact_block_attn_mass

    # --- P0-2: Base KD executed inside PrefixForkTrainWrapper.forward() + `sdpa` teacher load ---
    train_src = (_REPO_ROOT / "scripts" / "train_p20_pilot.py").read_text(encoding="utf-8")
    assert 'attn_implementation="sdpa"' in train_src
    assert "base_teacher_model: nn.Module | None = None" in train_src

    wrap_s, spec_s, _, _, _ = _build_toy_m2_model("M2-d", b_total=32, init_bq_std=0.1, seed=221)
    wrap_t, _, _, _, _ = _build_toy_m2_model("M2-dense", b_total=32, seed=222)
    for i in range(len(wrap_t.causal_lm.model.layers)):
        wrap_t.causal_lm.model.layers[i] = wrap_t.causal_lm.model.layers[i].layer
    base_teacher = wrap_t.causal_lm.eval()
    for p in base_teacher.parameters():
        p.requires_grad = False

    r1_row = make_dummy_smoke_rows(4, seq_len=192, vocab_size=240)[2]
    prep_r1 = prepare_row(r1_row, device=torch.device("cpu"), spec=spec_s, inject_active=False, tail_window=64)
    with torch.no_grad():
        loss_no_kd, n0 = wrap_s(
            prep_r1.prefix_ids,
            prep_r1.branch_ids,
            prep_r1.branch_keep_masks,
            branch_labels=prep_r1.branch_labels,
            prefix_labels=prep_r1.prefix_labels,
            num_rounds=2,
            task_weight=1.0,
            chunk_tokens=32,
            gradient_checkpointing=False,
        )
    wrap_s.zero_grad(set_to_none=True)
    loss_tot, n1 = wrap_s(
        prep_r1.prefix_ids,
        prep_r1.branch_ids,
        prep_r1.branch_keep_masks,
        branch_labels=prep_r1.branch_labels,
        prefix_labels=prep_r1.prefix_labels,
        num_rounds=2,
        task_weight=1.0,
        chunk_tokens=32,  # Exercises torch_checkpoint inside chunked_base_kd_loss (n_tok > 32)!
        gradient_checkpointing=True,
        base_teacher_model=base_teacher,
        base_kd_weight=0.5,
    )
    assert n0 == n1 and n1 > 32
    assert torch.isfinite(loss_tot) and float(loss_tot.item()) > float(loss_no_kd.item()) + 1e-4
    loss_tot.backward()
    lm_head_grad = wrap_s.causal_lm.lm_head.weight.grad
    assert lm_head_grad is not None and torch.isfinite(lm_head_grad).all() and float(lm_head_grad.abs().max().item()) > 1e-6

    # --- P1-5: GQA per-head softmax order -> exact KL(q_1 || q_1) == 0.0 and zero grad! ---
    torch.manual_seed(225)
    h_kv, g_grp, n_sub, d_h, seq_k, r_blk = 2, 4, 16, 16, 96, 4
    num_blks = seq_k // r_blk
    # Deliberately give the 4 GQA heads wildly different norms (previously caused ~0.7 nat geometric-mean bias!)
    q1 = torch.randn(1, h_kv * g_grp, n_sub, d_h)
    head_scales = torch.tensor([0.2, 1.5, 4.0, 0.5, 3.0, 0.3, 2.5, 0.8]).view(1, h_kv * g_grp, 1, 1)
    q1 = q1 * head_scales
    q2_same = q1.detach().clone().requires_grad_(True)
    k_full = torch.randn(1, h_kv, seq_k, d_h)
    avail = torch.zeros(1, h_kv, n_sub, num_blks, dtype=torch.bool)
    avail[:, :, :, 2:16] = True  # All <= 64, strictly causal for q_abs >= 80
    q_local = torch.arange(n_sub, dtype=torch.long)
    plan_kl = RowInjectionPlan(
        route_active=False,
        is_task_bucket=False,
        branch_inj_spans=(None,),
        branch_route_gold_blocks=((),),
        branch_valid_lens=(n_sub,),
        s_fork=80,
    )
    kl_zero, r_m0, r_c0, _, _ = _compute_route_score_kl(
        q_2_route=q2_same,
        q_1_det=q1,
        k_full_det=k_full,
        avail_mask=avail,
        q_local_pos=q_local,
        plan=plan_kl,
        layer_idx=3,
        r_block=r_blk,
        n_sink=4,
        w_local=16,
        scaling=d_h ** -0.5,
        num_kv_heads=h_kv,
        num_kv_groups=g_grp,
        teacher_mode="self_exact",
        rand_queries=8,
        min_pos=64,
        rng_seed_base=11,
    )
    assert kl_zero is not None and r_c0 > 0 and r_m0 is not None
    assert float(kl_zero.item()) < 1e-6, f"P1-5 regression: KL(q_1 || q_1) must be ~0.0, got {float(kl_zero.item())}"
    kl_zero.backward()
    assert q2_same.grad is not None and torch.isfinite(q2_same.grad).all()
    assert float(q2_same.grad.abs().max().item()) < 1e-5, f"KL(q_1||q_1) must have ~0 grad, got {float(q2_same.grad.abs().max().item())}"

    # Perturbed q_2 != q_1 produces strictly positive KL & finite nonzero grad
    q2_diff = (q1.detach() + 0.5 * torch.randn_like(q1)).requires_grad_(True)
    kl_pos, _, _, _, _ = _compute_route_score_kl(
        q_2_route=q2_diff, q_1_det=q1, k_full_det=k_full, avail_mask=avail, q_local_pos=q_local,
        plan=plan_kl, layer_idx=3, r_block=r_blk, n_sink=4, w_local=16, scaling=d_h ** -0.5,
        num_kv_heads=h_kv, num_kv_groups=g_grp, teacher_mode="self_exact", rand_queries=8, min_pos=64, rng_seed_base=11,
    )
    assert kl_pos is not None and float(kl_pos.item()) > 1e-3
    kl_pos.backward()
    assert q2_diff.grad is not None and torch.isfinite(q2_diff.grad).all() and float(q2_diff.grad.abs().max().item()) > 1e-5

    # Exact teacher_ckpt parity when teacher_mass comes from _compute_exact_block_attn_mass on the SAME q_1
    q_sel_idx = torch.tensor([0, 4, 8], dtype=torch.long)
    t_mass_exact = _compute_exact_block_attn_mass(
        q_sel=q1[0, :, q_sel_idx, :].view(h_kv, g_grp, 3, d_h),
        k_b=k_full[0],
        q_abs_pos=80 + q_sel_idx,
        r_block=r_blk,
        num_blocks=num_blks,
        scaling=d_h ** -0.5,
        valid_k_len=seq_k,
    )
    q2_t = q1.detach().clone().requires_grad_(True)
    kl_t0, _, cnt_t0, _, _ = _compute_route_score_kl(
        q_2_route=q2_t, q_1_det=q1, k_full_det=k_full, avail_mask=avail, q_local_pos=q_local,
        plan=plan_kl, layer_idx=3, r_block=r_blk, n_sink=4, w_local=16, scaling=d_h ** -0.5,
        num_kv_heads=h_kv, num_kv_groups=g_grp, teacher_mode="teacher_ckpt",
        teacher_cache={"rand": {(3, 0): (q_sel_idx, t_mass_exact)}, "task_deep": {}},
    )
    assert kl_t0 is not None and cnt_t0 > 0 and float(kl_t0.item()) < 1e-6

    # --- P1-4: `scalars` Stage-1/Stage-2 WSD schedule & `--stage2-scalars-lr` scaling ---
    out_sc = tmp_path / "m2d_p1_4_scalars"
    subprocess.run(
        [
            sys.executable,
            str(_REPO_ROOT / "scripts" / "train_p20_pilot.py"),
            "--arm", "M2-d",
            "--dummy-smoke",
            "--no-fsdp",
            "--num-layers-override", "4",
            "--seq-len-override", "384",
            "--m2-budget", "32",
            "--max-steps", "4",
            "--grad-accum", "1",
            "--save-steps", "4",
            "--log-interval", "1",
            "--route-loss-weight", "0.2",
            "--route-kl-weight", "0.2",
            "--route-kl-rand-queries", "8",
            "--freeze-backbone-steps", "4",
            "--stage1-steps", "2",
            "--stage2-route-loss-mult", "0.0",
            "--stage2-keep-self-kl",
            "--bridge-lr", "5e-4",
            "--stage2-bridge-lr", "5e-5",
            "--stage2-scalars-lr", "2.5e-4",
            "--output-dir", str(out_sc),
        ],
        check=True,
        capture_output=True,
        text=True,
        env={**dict(os.environ), "CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1"},
    )
    sc_sum = json.loads((out_sc / "summary.json").read_text(encoding="utf-8"))["metrics"]
    assert sc_sum["stage2_scalars_lr"] == 2.5e-4
    sc_rows = [json.loads(x) for x in (out_sc / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    assert len(sc_rows) == 4
    # Stage 1 (steps 1..2): scalars LR ramps up in Stage-1 scale (~5e-3), NOT frozen at 0
    assert sc_rows[0]["group_lrs"]["scalars"] > 1e-3 and sc_rows[1]["group_lrs"]["scalars"] >= 5e-4
    # Stage 2 (steps 3..4): scalars LR drops strictly to <= stage2_scalars_lr (2.5e-4), NEVER stuck at 5e-3!
    assert sc_rows[2]["group_lrs"]["scalars"] <= 2.5e-4 + 1e-9 and sc_rows[3]["group_lrs"]["scalars"] <= 2.5e-4 + 1e-9
    assert sc_rows[2]["group_lrs"]["scalars"] < 0.2 * sc_rows[0]["group_lrs"]["scalars"]
    assert sc_rows[2]["group_lrs"]["bridge_Bq"] <= 5e-5 + 1e-9


def test_tier_a_eval_dual_guardrails_single_layer_cov_clusters_and_strat(tmp_path: Path) -> None:
    """Verify Tier-A eval & repro fixes (`P0-1`, `P1-8`, `P1-9`, `P1-12`, `P1-13`, `P2`):
    - `P0-1`: `--benchmarks guardrails_only` + dual-protocol `guardrails_dense` / `guardrails_sparse` / `guardrails_loop_off`.
    - `P1-8`: `cross_layer_union_all_hops_coverage` vs `exists_single_layer_all_hops_coverage`,
      `best_single_layer_all_hops_coverage`, `mean_single_layer_all_hops_coverage`, `late_layer_exists_all_hops_coverage`.
    - `P1-9`: `compute_musique_cluster_ids` exact connected components (sub-questions + shared paragraphs).
    - `P1-12`: `matched_400` sub-slice + `closed_book_* = None` when skipped.
    - `P1-13`: LongBench `yes_no` (with `yes_no_format_rate`) vs `extractive` stratification.
    - `P2`: `detect_conda_env` right-to-left `envs` scan.
    """
    import argparse

    # --- P2: right-to-left `envs` scan in detect_conda_env ---
    assert detect_conda_env("/home/envs/miniconda/envs/loopattn/bin/python", env={"CONDA_DEFAULT_ENV": "base"}) == "loopattn"
    assert detect_conda_env("/usr/bin/python3", env={"CONDA_PREFIX": "/data/envs/conda/envs/my_env"}) == "my_env"

    # --- P1-8: Single-layer vs cross-layer union coverage separation ---
    cov_recs = [
        {
            "row_id": "m0",
            "per_layer": {
                "3": {"s1_rec": 0.5, "u_rec": 0.5, "s1_all": 0.0, "u_all": 0.0, "r2_new": 0.0},
                "27": {"s1_rec": 0.5, "u_rec": 0.5, "s1_all": 0.0, "u_all": 0.0, "r2_new": 0.0},
            },
            "any_layer_s1_hop_recall": 0.5,
            "any_layer_union_hop_recall": 1.0,
            "any_layer_s1_all_hops": 0.0,
            "any_layer_union_all_hops": 1.0,  # Cross-layer scatter: L3 hits hop0, L27 hits hop1 -> union=1, single=0!
            "exists_single_layer_s1_all_hops": 0.0,
            "exists_single_layer_union_all_hops": 0.0,
            "mean_single_layer_union_all_hops": 0.0,
            "late_layer_exists_union_all_hops": 0.0,
            "mean_layer_union_hop_recall": 0.5,
            "mean_layer_s1_hop_recall": 0.5,
            "mean_layer_r2_new_hop": 0.0,
        },
        {
            "row_id": "m1",
            "per_layer": {
                "3": {"s1_rec": 0.5, "u_rec": 0.5, "s1_all": 0.0, "u_all": 0.0, "r2_new": 0.0},
                "27": {"s1_rec": 0.5, "u_rec": 1.0, "s1_all": 0.0, "u_all": 1.0, "r2_new": 1.0},
            },
            "any_layer_s1_hop_recall": 0.5,
            "any_layer_union_hop_recall": 1.0,
            "any_layer_s1_all_hops": 0.0,
            "any_layer_union_all_hops": 1.0,
            "exists_single_layer_s1_all_hops": 0.0,
            "exists_single_layer_union_all_hops": 1.0,
            "mean_single_layer_union_all_hops": 0.5,
            "late_layer_exists_union_all_hops": 1.0,
            "mean_layer_union_hop_recall": 0.75,
            "mean_layer_s1_hop_recall": 0.5,
            "mean_layer_r2_new_hop": 0.5,
        },
    ]
    agg_cov = aggregate_m2_coverage_records(cov_recs)
    assert agg_cov["cross_layer_union_all_hops_coverage"] == 1.0
    assert agg_cov["any_layer_all_hops_coverage"] == 1.0
    assert agg_cov["exists_single_layer_all_hops_coverage"] == 0.5
    assert agg_cov["best_single_layer_all_hops_coverage"] == 0.5
    assert agg_cov["best_single_layer_name"] == "L27"
    assert agg_cov["mean_single_layer_all_hops_coverage"] == 0.25
    assert agg_cov["late_layer_exists_all_hops_coverage"] == 0.5

    # --- P1-9: Connected-component MuSiQue clustering ---
    mus_cluster_rows = [
        {"row_id": "r0", "musique_dev_id": "2hop__100_200"},
        {"row_id": "r1", "musique_dev_id": "2hop__200_300"},  # Shares sub-question 200 with r0!
        {"row_id": "r2", "musique_dev_id": "2hop__300_400"},  # Shares sub-question 300 with r1 -> 3-node CC!
        {"row_id": "r3", "musique_dev_id": "2hop__900_901"},  # Disjoint CC!
    ]
    cmap = compute_musique_cluster_ids(mus_cluster_rows)
    assert cmap["r0"] == cmap["r1"] == cmap["r2"]
    assert cmap["r3"] != cmap["r0"]
    assert len(set(cmap.values())) == 2
    # Check real musique_16k_800.jsonl if on disk: sub-question clustering yields exact 337 components
    real_mus = _REPO_ROOT / "data" / "m2_natural_16k" / "eval" / "musique_16k_800.jsonl"
    if real_mus.is_file():
        real_rows = [json.loads(line) for line in real_mus.read_text(encoding="utf-8").splitlines() if line.strip()]
        real_cc = compute_musique_cluster_ids(real_rows, tok=None)
        assert len(set(real_cc.values())) == 337

    # --- P1-12: `closed_book_* = None` when skipped + `matched_400` sub-slice ---
    mus_420 = [
        {
            "row_id": f"m_{i:04d}",
            "orig_idx": i,
            "hops": 2,
            "em_open": 1.0 if i < 400 else 0.0,
            "f1_open": 0.8 if i < 400 else 0.2,
            "closed_book_evaluated": False,
            "em_closed": None,
            "f1_closed": None,
            "template_leak": 0,
        }
        for i in range(420)
    ]
    agg_m = _aggregate_musique_metrics(mus_420)
    assert agg_m["closed_book_evaluated"] is False
    assert agg_m["closed_book_em"] is None and agg_m["closed_book_f1"] is None
    assert agg_m["delta_closed_book_em"] is None and agg_m["delta_closed_book_f1"] is None
    assert agg_m["matched_400"]["n_total"] == 400 and agg_m["matched_400"]["open_book_f1"] == 0.8

    # --- P1-13: LongBench `yes_no` vs `extractive` stratification ---
    lb_recs = [
        {"row_id": "w0", "gold": "yes", "pred_open": "yes", "em_open": 1.0, "f1_open": 1.0, "template_leak": 0},
        {"row_id": "w1", "gold": "No", "pred_open": "Paris", "em_open": 0.0, "f1_open": 0.0, "template_leak": 0},
        {"row_id": "w2", "gold": "Berlin", "pred_open": "Berlin", "em_open": 1.0, "f1_open": 1.0, "template_leak": 0},
    ]
    lb_agg = _aggregate_longbench_qa_metrics(lb_recs)
    assert lb_agg["yes_no"]["n_total"] == 2 and lb_agg["yes_no"]["yes_no_format_rate"] == 0.5
    assert lb_agg["yes_no"]["open_book_f1"] == 0.5
    assert lb_agg["extractive"]["n_total"] == 1 and lb_agg["extractive"]["open_book_f1"] == 1.0

    # --- P0-1: `--benchmarks guardrails_only` + dual-protocol dense/sparse/loop_off persistence ---
    eval_dir = tmp_path / "g_only_eval"
    eval_dir.mkdir()
    (eval_dir / "guardrails_full_ifeval541.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"row_id": "g_0", "benchmark": "gsm8k", "gold_answer": "42", "prompt_ids": [15, 16, 17, 18]}),
                json.dumps(
                    {
                        "row_id": "i_0",
                        "benchmark": "ifeval",
                        "key": 1000,
                        "prompt": "Say hello.",
                        "instruction_id_list": ["length_constraints:number_words"],
                        "kwargs": [{"relation": "at least", "num_words": 1}],
                        "prompt_ids": [15, 16, 17, 18],
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    class _GTok:
        eos_token_id = 2
        pad_token_id = 0

        def convert_tokens_to_ids(self, tok_s: str) -> int:
            return 2

        def decode(self, ids: Any, skip_special_tokens: bool = True) -> str:
            return "Hello world 42"

    wrap_c, _, _, _, _ = _build_toy_m2_model("M2-c", b_total=32, init_bq_std=0.15, seed=229)
    for i in range(len(wrap_c.causal_lm.model.layers)):
        wrap_c.causal_lm.model.layers[i] = wrap_c.causal_lm.model.layers[i].layer
    eval_m = wrap_c.causal_lm.eval()
    sd = run_eval_shard(
        model=eval_m,
        tok=_GTok(),
        eval_dir=eval_dir,
        benchmarks=["guardrails_only"],
        shard_idx=0,
        num_shards=1,
        device=torch.device("cpu"),
        tail_window=64,
        prefill_chunk_size=128,
        short_batch_size=2,
        gsm8k_max_new_tokens=2,
        ifeval_max_new_tokens=2,
        eval_suite="m2_natural",
        eval_budget=32,
    )
    sd["loop_geometry"] = {"arm": "M2-c", "seed": 42, "step": 240, "base_model_sha": "toysha"}
    assert len(sd["guardrails_dense"]) == 2 and len(sd["guardrails_sparse"]) == 2 and len(sd["guardrails_loop_off"]) == 2
    out_g = tmp_path / "g_only_out"
    ns = argparse.Namespace(checkpoint="ckpt", eval_suite="m2_natural", eval_budget=32, seed=42, base_model_id="Qwen/Qwen3.5-4B")
    g_sum = _merge_and_write_eval_outputs(shard_datas=[sd], out_dir=out_g, args=ns, wall_time_sec=1.0)
    gm = g_sum["metrics"]
    assert "guardrails_dense" in gm and "guardrails_sparse" in gm and "guardrails_loop_off" in gm
    assert (out_g / "guardrails_dense_preds.jsonl").is_file()
    assert (out_g / "guardrails_sparse_preds.jsonl").is_file()
    assert (out_g / "guardrails_loop_off_preds.jsonl").is_file()


def test_tier_a_gate_v4_hardening_and_launcher_cross_step(tmp_path: Path) -> None:
    """Verify Tier-A Gate v4.0 & launcher fixes (`P0-1`, `P1-7`, `P1-8`, `P1-10`, `P1-11`):
    - `P1-7`: Simpson's noise layers (0.50 within-layer, >0.80 pooled) REJECTED; rescuable `s1_rec < 1.0` filtering;
      `vt_final` benchmark isolation.
    - `P1-8`: Criterion 2a gates strictly on `exists_single_layer` coverage when present (rejects cross-layer union inflation).
    - `P0-1` & `P1-10`: `base_ifeval_n_total=None` rejected under `require_full_541=True`; matched `guardrails_dense`
      preferred; 1-seed catastrophic drop `<= -10 pp` immediately blocks; Crit 2b enforces hierarchical bootstrap `p < 0.05`;
      auto-select prioritizes `>= min_seeds`; empty `runs_a[0]` keeps cluster IDs; `missing_gates` always populated.
    - `P1-11`: Duplicate seed raises `ValueError`; `M2-d` vs `M2-d_v2` preserved; cross-step `latest` aggregation in
      `build_gate_summary`; `build_m2_matrix` `route_kl_teacher_ckpt` fallback, `--m2a_ckpt_step`, `depends_on_ckpts`,
      and `--m2d_stage2_scalars_lr`.
    """
    # --- P1-7a: Simpson's Paradox noise layers (0.50 within-layer, >0.85 pooled) MUST FAIL! ---
    simpson_noise: list[dict[str, Any]] = []
    # L3: low scale 0.10, 10% hit rate -> within-layer AUROC == 0.50
    for i in range(20):
        simpson_noise.append({"row_id": f"n{i}", "layer_idx": 3, "s2_hits_new_gold_hop": int(i < 2), "one_minus_omega": 0.10})
    # L27: high scale 0.90, 90% hit rate -> within-layer AUROC == 0.50
    for i in range(20):
        simpson_noise.append({"row_id": f"n{i}", "layer_idx": 27, "s2_hits_new_gold_hop": int(i < 18), "one_minus_omega": 0.90})
    res_noise = evaluate_conditional_omega_auroc([{"seed": 42, "conditional_omega_records": simpson_noise}], threshold=0.70, min_seeds=1)
    assert res_noise["pooled_auroc"] > 0.80
    assert res_noise["layer_stratified_mean_auroc"] == 0.5
    assert res_noise["effective_gate_auroc"] == 0.5
    assert res_noise["passes"] is False, "P1-7 regression: Simpson's 0.50 noise layers must NEVER pass via pooled AUROC!"

    # --- P1-7b: Rescuable filter (`s1_rec < 1.0`) strips easy `s1_rec == 1.0` confound ---
    rescuable_trap: list[dict[str, Any]] = []
    # 20 easy already-covered rows (s1_rec == 1.0, hit=0, low 1-omega=0.05) + 20 rescuable rows (s1_rec=0.5, AUROC=0.50)
    for i in range(20):
        rescuable_trap.append({"row_id": f"e{i}", "layer_idx": 11, "s1_rec": 1.0, "s2_hits_new_gold_hop": 0, "one_minus_omega": 0.05})
    for i in range(20):
        rescuable_trap.append({"row_id": f"r{i}", "layer_idx": 11, "s1_rec": 0.5, "s2_hits_new_gold_hop": int(i < 10), "one_minus_omega": 0.50})
    res_resc = evaluate_conditional_omega_auroc([{"seed": 42, "conditional_omega_records": rescuable_trap}], threshold=0.70, min_seeds=1)
    assert res_resc["rescuable_filter_applied"] is True
    assert res_resc["all_rows_layer_stratified_mean_auroc"] > 0.75
    assert res_resc["layer_stratified_mean_auroc"] == 0.5
    assert res_resc["passes"] is False

    # --- P1-7c: `vt_final` benchmark isolation filters out `vt_v2_id` rows ---
    mixed_bench = [
        {"benchmark": "vt_final", "row_id": f"vf{i}", "layer_idx": 11, "s2_hits_new_gold_hop": int(i < 5), "one_minus_omega": 0.9 if i < 5 else 0.1}
        for i in range(10)
    ] + [
        {"benchmark": "vt_v2_id", "row_id": f"v2{i}", "layer_idx": 11, "s2_hits_new_gold_hop": int(i < 5), "one_minus_omega": 0.1 if i < 5 else 0.9}
        for i in range(20)
    ]
    res_vf = evaluate_conditional_omega_auroc(
        [{"seed": 42, "conditional_omega_records": mixed_bench}], threshold=0.70, min_seeds=1, primary_bench="vt_final"
    )
    assert res_vf["layer_stratified_mean_auroc"] == 1.0 and res_vf["passes"] is True

    # --- P0-1 + P1-10: `base_ifeval_n_total=None` rejected, matched dense protocol preferred, 1-seed catastrophic drop ---
    loop_1seed = [
        {
            "arm": "M2-d",
            "seed": 42,
            "metrics": {
                "guardrails": {"ifeval": {"prompt_level_strict_acc": 0.62, "n_total": 541}},
                "guardrails_dense": {"ifeval": {"prompt_level_strict_acc": 0.74, "n_total": 541}},
                "guardrails_sparse": {"ifeval": {"prompt_level_strict_acc": 0.62, "n_total": 541}},
            },
        }
    ]
    # `base_ifeval_n_total=None` MUST fail full-541 check!
    res_none_n = evaluate_ifeval_noninferiority(
        loop_1seed, base_ifeval_strict=0.75, base_ifeval_n_total=None, min_seeds=1, require_full_541=True
    )
    assert res_none_n["is_full_ifeval_541"] is False and res_none_n["passes"] is False and res_none_n["status"] == "insufficient_ifeval_items"

    # Matched dense protocol passes (-1.0 pp > -2.5 pp) even though sparse was 0.62 (-13 pp vs dense base)!
    res_dense_ok = evaluate_ifeval_noninferiority(
        loop_1seed,
        base_ifeval_strict=0.75,
        base_ifeval_n_total=541,
        base_ifeval_dense_strict=0.75,
        base_ifeval_dense_n_total=541,
        base_ifeval_sparse_strict=0.64,
        base_ifeval_sparse_n_total=541,
        min_seeds=1,
        require_full_541=True,
    )
    assert res_dense_ok["protocol"] == "matched_dense" and res_dense_ok["passes"] is True
    assert res_dense_ok["sparse_ifeval_diagnostic"]["delta_sparse_vs_base_sparse"] == -0.02

    # 1-seed catastrophic drop (-12.75 pp) immediately surfaces & blocks Gate v4.0 as BLOCKED_GUARDRAIL!
    cat_arms = {
        "M2-d": [_make_run("M2-d", 42, vt_k24=0.7, vt_k58=0.6, loop_off_k58=0.5, cov_delta=0.1, ifeval=0.6156, ifeval_n_total=541)],
        "M2-a": [_make_run("M2-a", 42, vt_k24=0.7, vt_k58=0.5, ifeval=0.74, ifeval_n_total=541)],
    }
    dec_cat = evaluate_gate_p20_decision(cat_arms, n_resamples=200, base_ifeval_strict=0.7431, base_ifeval_n_total=541)
    assert dec_cat["criterion_2c_ifeval_noninferiority"]["catastrophic_drop"] is True
    assert "criterion_2c_ifeval_catastrophic_drop" in dec_cat["blocking_gates"]
    assert "criterion_1_conditional_omega_auroc" in dec_cat["missing_gates"]
    assert dec_cat["verdict"] == "BLOCKED_GUARDRAIL"

    # --- P1-8: Criterion 2a gates strictly on `exists_single_layer` coverage when present ---
    sl_arms = {
        "M2-c": [
            _make_run("M2-c", s, vt_k24=0.7, vt_k58=0.62, loop_off_k58=0.50, cov_delta=0.12, omega_auroc=0.80)
            for s in (42, 43, 44)
        ],
        "M2-a": [_make_run("M2-a", s, vt_k24=0.7, vt_k58=0.50) for s in (42, 43, 44)],
    }
    for r in sl_arms["M2-c"]:
        r["metrics"]["exists_single_layer_coverage_delta_vs_identity"] = 0.02  # Fails >= 0.05 even though union=0.12!
    dec_sl = evaluate_gate_p20_decision(sl_arms, n_resamples=300, base_ifeval_strict=0.77, base_ifeval_n_total=541)
    assert dec_sl["criterion_2a_mechanism_gate"]["coverage_metric_used"] == "exists_single_layer_all_hops"
    assert dec_sl["criterion_2a_mechanism_gate"]["coverage_gate_passes"] is False
    assert dec_sl["verdict"] == "PIVOT"

    # --- P1-10: Empty `runs_a[0]` preserves clusters; 1-seed arm cannot hijack 3-seed baseline ---
    empty_lead_a = [
        {"seed": 41, "vt_preds": []},
        {"seed": 42, "vt_preds": [{"row_id": f"x{i}", "hops": 5, "cluster_id": f"cl_{i % 4}", "correct": 1} for i in range(20)]},
    ]
    valid_b = [
        {"seed": 42, "vt_preds": [{"row_id": f"x{i}", "hops": 5, "cluster_id": f"cl_{i % 4}", "correct": 0} for i in range(20)]},
    ]
    hb_empty = hierarchical_seed_item_bootstrap(empty_lead_a, valid_b, n_resamples=200, seed=0)
    assert hb_empty["available"] is True and hb_empty["n_clusters"] == 4  # NOT 20!

    hijack_arms = {
        "M2-c": [
            _make_run("M2-c", s, vt_k24=0.7, vt_k58=0.62, loop_off_k58=0.50, cov_delta=0.10, omega_auroc=0.80)
            for s in (42, 43, 44)
        ],
        "M2-a": [_make_run("M2-a", s, vt_k24=0.7, vt_k58=0.50) for s in (42, 43, 44)],
        "M2-b": [_make_run("M2-b", 42, vt_k24=0.7, vt_k58=0.70)],  # Lucky 1-seed arm!
    }
    dec_hijack = evaluate_gate_p20_decision(hijack_arms, n_resamples=300, base_ifeval_strict=0.77, base_ifeval_n_total=541)
    assert dec_hijack["criterion_2b_recipe_gate"]["strongest_baseline_arm"] == "M2-a"
    assert dec_hijack["verdict"] == "GO_TO_PHASE_1"

    # --- P1-10b: Crit 2b MUST reject when run-level Welch p < 0.05 yet cluster-level hierarchical bootstrap p >= 0.05 ---
    # 3 seeds with identical run means (0.55 vs 0.45 -> Welch SE=0 -> p=0.0!), BUT all gain is driven by 1 of 4 clusters
    # while the other 3 clusters tie or lose -> hierarchical cluster bootstrap p_one_gt >> 0.05!
    def _make_high_cluster_var_preds(is_loop: bool) -> list[dict[str, Any]]:
        rows_hv: list[dict[str, Any]] = []
        # 4 clusters x 5 items each = 20 items (k=5..8)
        # Cluster 0: loop=1.0, base=0.0 (+5 items); Clusters 1..3: loop=0.40, base=0.60 (-1 item each) -> net +2/20 = +0.10!
        for c in range(4):
            for j in range(5):
                idx = c * 5 + j
                if c == 0:
                    corr = 1 if is_loop else 0
                else:
                    corr = int(j < (2 if is_loop else 3))
                rows_hv.append({"row_id": f"hv_{idx}", "hops": 6, "cluster_id": f"c_{c}", "correct": corr})
        return rows_hv

    hv_arms: dict[str, list[dict[str, Any]]] = {"M2-c": [], "M2-a": []}
    for s in (42, 43, 44):
        rc = _make_run("M2-c", s, vt_k24=0.7, vt_k58=0.55, loop_off_k58=0.40, cov_delta=0.10, omega_auroc=0.80)
        rc["vt_preds"] = _make_high_cluster_var_preds(True)
        ra = _make_run("M2-a", s, vt_k24=0.7, vt_k58=0.45)
        ra["vt_preds"] = _make_high_cluster_var_preds(False)
        hv_arms["M2-c"].append(rc)
        hv_arms["M2-a"].append(ra)
    dec_hv = evaluate_gate_p20_decision(hv_arms, n_resamples=600, seed=7, base_ifeval_strict=0.77, base_ifeval_n_total=541)
    assert dec_hv["criterion_2b_recipe_gate"]["run_level_welch_k58"]["p_value_one_sided_gt"] < 0.05
    assert dec_hv["criterion_2b_recipe_gate"]["hierarchical_bootstrap_k58"]["p_value_one_sided_gt"] >= 0.05
    assert dec_hv["criterion_2b_recipe_gate"]["passes"] is False

    # --- P1-11a: Duplicate seed raises ValueError ---
    dup_arms = {
        "M2-d": [
            _make_run("M2-d", 42, vt_k24=0.7, vt_k58=0.60, loop_off_k58=0.50, cov_delta=0.10),
            _make_run("M2-d", 42, vt_k24=0.7, vt_k58=0.61, loop_off_k58=0.50, cov_delta=0.10),
        ],
        "M2-a": [_make_run("M2-a", 42, vt_k24=0.7, vt_k58=0.50)],
    }
    with pytest.raises(ValueError, match="Duplicate seed 42"):
        evaluate_gate_p20_decision(dup_arms, n_resamples=100)

    # --- P1-11b: Cross-step `latest` aggregation & `M2-d` vs `M2-d_v2` variant separation ---
    p_cross = tmp_path / "cross_step_pilot"
    (p_cross / "base_eval").mkdir(parents=True)
    (p_cross / "base_eval" / "summary.json").write_text(
        json.dumps({"metrics": {"guardrails_dense": {"ifeval": {"n_total": 541, "prompt_level_strict_acc": 0.74}}}}),
        encoding="utf-8",
    )
    for run_folder, geom_arm, step_n, f1_v in (
        ("M2-a_B64_seed42", "M2-a", 240, 0.50),
        ("M2-c_B64_seed42", "M2-c", 240, 0.52),
        ("M2-d_B64_seed42", "M2-d", 240, 0.56),
        ("M2-d_v2_B64_seed42", "M2-d", 180, 0.55),  # geom["arm"] == "M2-d" at step 180!
    ):
        ed = p_cross / run_folder / f"eval_step_{step_n}"
        ed.mkdir(parents=True)
        (ed / "musique_16k_800_preds.jsonl").write_text(
            "\n".join(json.dumps({"row_id": f"M_{i}", "musique_dev_id": f"2hop__{i}_{i+1}", "f1_open": f1_v}) for i in range(6)) + "\n",
            encoding="utf-8",
        )
        (ed / "summary.json").write_text(
            json.dumps(
                {
                    "metrics": {
                        "eval_suite": "m2_natural",
                        "loop_geometry": {"arm": geom_arm, "seed": 42, "step": step_n},
                        "musique_16k": {"n_total": 6, "open_book_f1": f1_v},
                        "guardrails_dense": {"ifeval": {"n_total": 541, "prompt_level_strict_acc": 0.73}},
                    }
                }
            ),
            encoding="utf-8",
        )
    latest_loaded = load_pilot_arm_evals_latest(p_cross)
    assert set(latest_loaded.keys()) == {"M2-a", "M2-c", "M2-d", "M2-d_v2"}
    assert latest_loaded["M2-d_v2"][0]["step"] == 180 and latest_loaded["M2-d"][0]["step"] == 240
    gs_cross = build_gate_summary(
        pilot_dir=p_cross, eval_steps=[240], gpus=[3, 4, 5, 6, 7], seed=42, wall_time_sec=1.0, model_id="Qwen/Qwen3.5-4B", n_resamples=200
    )
    lat_dec = gs_cross["metrics"]["decisions_by_step"]["latest"]
    assert set(lat_dec["decisions_by_loop_arm"].keys()) == {"M2-c", "M2-d", "M2-d_v2"}

    # --- P1-11c: `build_m2_matrix` `route_kl_teacher_ckpt` fallback, `--m2a_ckpt_step`, `depends_on_ckpts`, `--m2d_stage2_scalars_lr` ---
    jobs_p11 = build_m2_matrix(
        pilot_dir=tmp_path / "m2_p11",
        seeds=[42],
        train_steps=180,
        eval_steps=[180],
        m2_budget=64,
        m2a_ckpt_step=240,
        include_m2d=True,
        route_kl_teacher="teacher_ckpt",
        route_kl_teacher_ckpt="auto",  # Shared flag — M2-d MUST inherit & expand using m2a_ckpt_step=240!
        m2d_init_backbone_from="/custom/init_bb",
        m2d_route_kl_teacher_ckpt=None,
        m2d_stage2_scalars_lr=5e-4,
    )
    j_d = [j for j in jobs_p11 if j.arm == "M2-d"][0]
    expected_m2a_240 = str(tmp_path / "m2_p11" / "M2-a_B64_seed42" / "ckpt_step_240")
    assert j_d.route_kl_teacher_ckpt == expected_m2a_240
    assert j_d.depends_on_ckpts == ("/custom/init_bb", expected_m2a_240)
    cmd_d = " ".join(
        build_train_command(j_d, gpus=[3, 4, 5, 6, 7], data_dir=tmp_path, pilot_dir=tmp_path / "m2_p11", model_id="Qwen/Qwen3.5-4B", grad_accum=2, master_port=29510)
    )
    assert f"--route-kl-teacher-ckpt {expected_m2a_240}" in cmd_d
    assert "--stage2-scalars-lr 0.0005" in cmd_d


def test_l_route_gold_para_negative_mask_zero_grad() -> None:
    """Verify `#200` (`P1-6`) `L_route` gold-paragraph non-answer negative-mask fix:
    1. Non-answer gold-paragraph microblocks (`gold_para_microblocks \\ gold_microblocks`) get EXACT `0.0`
       gradient under `_compute_route_loss_and_hit_rate` and perturbing them changes `L_route` by EXACT `0.0`.
    2. Distractor blocks retain full negative gradient; positive gold blocks retain full positive gradient
       even if duplicated inside `branch_route_ignore_blocks`.
    3. `prepare_row` computes `branch_route_ignore_blocks = sorted(set(gold_para_microblocks) - set(gold_microblocks))`
       for both unforked (`A2`) and forked (`A1`) rows, stays `()` when absent (100% backward compat),
       and flows cleanly through `PrefixForkTrainWrapper(..., gradient_checkpointing=True)` with zero backbone leak.
    """
    torch.manual_seed(303)
    h_kv, g_grp, n_sub, d_h, seq_k, r_blk = 2, 2, 8, 8, 64, 4
    num_blks = seq_k // r_blk  # 16
    q2 = torch.randn(1, h_kv * g_grp, n_sub, d_h, requires_grad=True)
    k_base = torch.randn(1, h_kv, seq_k, d_h)
    avail = torch.zeros(1, h_kv, n_sub, num_blks, dtype=torch.bool)
    avail[:, :, :, 2:12] = True  # Candidate complement blocks 2..11
    s2 = torch.zeros_like(avail)
    s2[:, :, :, 3] = True
    q_local = torch.arange(n_sub, dtype=torch.long)
    inj_spans = ((4, 8),)

    gold_blks = (3, 7)
    ignore_blks = (4, 5, 8)  # Non-answer gold-paragraph blocks (titles / bridge entities)
    distractor_blks = (2, 6, 9, 10, 11)

    # (a) Exact 0.0 gradient on ignored gold-paragraph blocks, nonzero gradient on distractors & gold blocks
    k_var = k_base.clone().requires_grad_(True)
    loss_ign, hit_ign, cnt_ign = _compute_route_loss_and_hit_rate(
        q_2_route=q2,
        k_full_det=k_var,
        avail_mask=avail,
        s2_mask=s2,
        q_local_pos=q_local,
        branch_inj_spans=inj_spans,
        branch_route_gold_blocks=(gold_blks,),
        branch_route_ignore_blocks=(ignore_blks + (3,),),  # Also include duplicate gold blk 3 to test disjoint guard!
        r_block=r_blk,
        scaling=d_h ** -0.5,
        num_kv_heads=h_kv,
        num_kv_groups=g_grp,
    )
    assert loss_ign is not None and cnt_ign == h_kv * 4 and hit_ign == 1.0
    assert torch.isfinite(loss_ign) and float(loss_ign.item()) > 0.0
    loss_ign.backward()
    assert k_var.grad is not None and torch.isfinite(k_var.grad).all()
    assert q2.grad is not None and torch.isfinite(q2.grad).all() and float(q2.grad.abs().max().item()) > 1e-6

    for ib in ignore_blks:
        g_slice = k_var.grad[:, :, ib * r_blk : (ib + 1) * r_blk, :]
        assert float(g_slice.abs().max().item()) == 0.0, f"Ignored gold-para block {ib} got nonzero grad!"
    for db in distractor_blks:
        g_slice = k_var.grad[:, :, db * r_blk : (db + 1) * r_blk, :]
        assert float(g_slice.abs().max().item()) > 1e-6, f"Distractor block {db} lost negative gradient!"
    for gb in gold_blks:
        g_slice = k_var.grad[:, :, gb * r_blk : (gb + 1) * r_blk, :]
        assert float(g_slice.abs().max().item()) > 1e-6, f"Positive gold block {gb} lost positive gradient!"

    # (b) Perturbing keys inside ignored gold-paragraph blocks changes L_route by EXACT 0.0!
    k_pert = k_base.clone()
    for ib in ignore_blks:
        k_pert[:, :, ib * r_blk : (ib + 1) * r_blk, :] += 50.0  # Huge perturbation on ignored blocks!
    with torch.no_grad():
        loss_pert, _, _ = _compute_route_loss_and_hit_rate(
            q_2_route=q2.detach(),
            k_full_det=k_pert,
            avail_mask=avail,
            s2_mask=s2,
            q_local_pos=q_local,
            branch_inj_spans=inj_spans,
            branch_route_gold_blocks=(gold_blks,),
            branch_route_ignore_blocks=(ignore_blks,),
            r_block=r_blk,
            scaling=d_h ** -0.5,
            num_kv_heads=h_kv,
            num_kv_groups=g_grp,
        )
    assert loss_pert is not None and float((loss_pert - loss_ign.detach()).abs().item()) == 0.0

    # (c) Omitting branch_route_ignore_blocks (legacy path) gives strictly higher loss (penalizes ignore_blks as distractors)
    with torch.no_grad():
        loss_no_ign, _, _ = _compute_route_loss_and_hit_rate(
            q_2_route=q2.detach(),
            k_full_det=k_base,
            avail_mask=avail,
            s2_mask=s2,
            q_local_pos=q_local,
            branch_inj_spans=inj_spans,
            branch_route_gold_blocks=(gold_blks,),
            r_block=r_blk,
            scaling=d_h ** -0.5,
            num_kv_heads=h_kv,
            num_kv_groups=g_grp,
        )
    assert loss_no_ign is not None and float(loss_no_ign.item()) > float(loss_ign.item()) + 1e-5

    # (d) End-to-end `prepare_row` (unforked A2 + forked A1 + backward-compat absent field) & checkpointed backward
    wrap, spec, lls, _, hs = _build_toy_m2_model("M2-c", b_total=32, init_bq_std=0.15, seed=307)
    a2_with_para = {
        "bucket": "A2",
        "is_forked": False,
        "input_ids": [12 + ((t * 7) % 220) for t in range(256)],
        "labels": [-100] * 244 + [20 + (t % 50) for t in range(12)],
        "prompt_len": 244,
        "gold_microblocks": [4, 14],
        "gold_para_microblocks": [2, 3, 4, 5, 13, 14, 15],
    }
    prep_p = prepare_row(a2_with_para, device=torch.device("cpu"), spec=spec, inject_active=False, route_supervision_active=True, tail_window=64)
    assert prep_p.injection_plan.branch_route_gold_blocks == ((4, 14),)
    assert prep_p.injection_plan.branch_route_ignore_blocks == ((2, 3, 5, 13, 15),)

    a2_no_para = {k: v for k, v in a2_with_para.items() if k != "gold_para_microblocks"}
    prep_np = prepare_row(a2_no_para, device=torch.device("cpu"), spec=spec, inject_active=False, route_supervision_active=True, tail_window=64)
    assert prep_np.injection_plan.branch_route_ignore_blocks == ((),)

    a1_fork = make_dummy_smoke_rows(3, seq_len=256, vocab_size=240)[0]
    a1_fork["branches"][0]["gold_microblocks"] = [4, 10]
    a1_fork["branches"][0]["gold_para_microblocks"] = [3, 4, 5, 9, 10, 11]
    prep_f = prepare_row(a1_fork, device=torch.device("cpu"), spec=spec, inject_active=False, route_supervision_active=True, tail_window=64)
    assert prep_f.injection_plan.branch_route_ignore_blocks[0] == (3, 5, 9, 11)
    assert prep_f.injection_plan.branch_route_ignore_blocks[1] == ()

    hs["plan"] = prep_p.injection_plan
    hs["route_grad_scale"] = 0.2
    hs["ga_idx"] = 0
    wrap.zero_grad(set_to_none=True)
    loss_e2e, _ = wrap(
        prep_p.prefix_ids,
        prep_p.branch_ids,
        prep_p.branch_keep_masks,
        branch_labels=prep_p.branch_labels,
        num_rounds=2,
        task_weight=0.0,
        gradient_checkpointing=True,
    )
    loss_e2e.backward()
    ll = lls[0]
    assert ll.bridge_Bq.weight.grad is not None and torch.isfinite(ll.bridge_Bq.weight.grad).all()
    assert float(ll.bridge_Bq.weight.grad.abs().max().item()) > 1e-6
    bridge_ids = {id(ll.bridge_A.weight), id(ll.bridge_Bq.weight), id(ll.lambda_q)}
    for n, p in wrap.named_parameters():
        if id(p) not in bridge_ids:
            assert p.grad is None or float(p.grad.abs().max().item()) == 0.0, f"Backbone leak on {n}"


def test_remote_only_bridge_input_exact_parity_and_o1_sensitivity(tmp_path: Path) -> None:
    """Verify `#211` zero-parameter `bridge_input='remote_only'` (`o_rem = Attn(q_t, S_t)`):
    1. At init (`B_q=0, lambda_q=1, merge_bias=0`): zero extra params, matches `bridge_input='acc'`
       and `T=1` within `< 1e-6` across `T=2`, `T=3`, short `has_s1=False` rows, AND `PrefixFork` fwd+bwd.
    2. With non-zero `bridge_A/Bq`: perturbing ONLY `F(q)` (sink/local values `v`) changes `c` and `q_2`
       by EXACT `0.0` under `bridge_input='remote_only'` (while `bridge_input='acc'` shifts strongly),
       and perturbing remote `S_1` values changes `q_2` strongly (`> 1e-2`) (and `S_2` -> `q_3` at `T=3`).
    3. `train_p20_pilot` hooks (`L_route + L_score_KL + L_shift`, zero backbone leak, `_lse_merge` count ==
       Round-2+ only), `eval_p20_pilot` (`_M2CausalTelemetryCollector`, `_OmegaTelemetryCollector`, `_loop_off_ctx`,
       `_identity_ctx`, `loop_geometry.json`), and `launch_p20_suite` CLI forwarding all work cleanly.
    """
    # --- Part 1: Zero extra params & init exact parity (< 1e-6) across T=2, T=3, has_s1=False, & PrefixFork ---
    torch.manual_seed(411)
    cfg_acc = LoopAttentionConfig(
        hidden_size=64, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        mode="disjoint_loop_sparse", num_rounds=2, r_block=4, n_sink=4, w_local=16,
        B_total=16, B_1=8, B_2=8, bridge_rank=8, router_type="exact_qk", exact_qk_agg="prob_max",
        bridge_input="acc",
    )
    cfg_rem = LoopAttentionConfig(
        hidden_size=64, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        mode="disjoint_loop_sparse", num_rounds=2, r_block=4, n_sink=4, w_local=16,
        B_total=16, B_1=8, B_2=8, bridge_rank=8, router_type="exact_qk", exact_qk_agg="prob_max",
        bridge_input="remote_only",
    )
    cfg_t1 = LoopAttentionConfig(
        hidden_size=64, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        mode="one_shot_sparse", num_rounds=1, r_block=4, n_sink=4, w_local=16,
        B_total=16, bridge_rank=8, router_type="exact_qk", exact_qk_agg="prob_max",
    )
    ll_acc = LoopAttention(cfg_acc, layer_idx=3)
    ll_rem = LoopAttention(cfg_rem, layer_idx=3)
    ll_t1 = LoopAttention(cfg_t1, layer_idx=3)
    ll_rem.load_state_dict(ll_acc.state_dict(), strict=True)
    ll_t1.load_state_dict(ll_acc.state_dict(), strict=True)
    assert sum(p.numel() for p in ll_rem.parameters()) == sum(p.numel() for p in ll_acc.parameters())

    # T=2 (B_1=8, B_2=8) & T=3 (B_1=8, B_2=8, B_3=8) on N=96 (mix of has_s1=False early & has_s1=True late!)
    for n_seq, rounds_n, r_budgets, b_tot_t1 in (
        (96, 2, (8, 8), 16),
        (96, 3, (8, 8, 8), 24),
        (16, 2, (8, 8), 16),  # Strictly all has_s1=False short row!
    ):
        x = torch.randn(2, n_seq, 64, requires_grad=True)
        x_a = x.detach().clone().requires_grad_(True)
        x_r = x.detach().clone().requires_grad_(True)
        ll_t1.B_total = b_tot_t1
        out_a, _ = ll_acc(x_a, num_rounds=rounds_n, round_budgets=r_budgets)
        out_r, _ = ll_rem(x_r, num_rounds=rounds_n, round_budgets=r_budgets)
        with torch.no_grad():
            out_1, _ = ll_t1(x.detach())
        assert torch.isfinite(out_r).all()
        assert float((out_r - out_a).abs().max().item()) < 1e-6
        assert float((out_r - out_1).abs().max().item()) < 1e-6
        # Check exact backward parity (no NaNs even when all has_s1=False!)
        g_out = torch.randn_like(out_a)
        (out_a * g_out).sum().backward()
        (out_r * g_out).sum().backward()
        assert x_r.grad is not None and torch.isfinite(x_r.grad).all()
        assert float((x_r.grad - x_a.grad).abs().max().item()) < 1e-5
        ll_acc.zero_grad(set_to_none=True)
        ll_rem.zero_grad(set_to_none=True)

    # Full 4-layer PrefixForkTrainWrapper parity at init (gradient_checkpointing=True)
    a1_row = make_dummy_smoke_rows(3, seq_len=256, vocab_size=240)[0]
    wrap_a, spec_a, lls_a, _, _ = _build_toy_m2_model("M2-c", b_total=32, init_bq_std=0.0, seed=415)
    wrap_r, spec_r, lls_r, _, _ = _build_toy_m2_model("M2-c", b_total=32, init_bq_std=0.0, seed=415)
    lls_r[0].bridge_input = "remote_only"
    prep_pf = prepare_row(a1_row, device=torch.device("cpu"), spec=spec_a, inject_active=False, route_supervision_active=False, tail_window=64)
    wrap_a.zero_grad(set_to_none=True)
    wrap_r.zero_grad(set_to_none=True)
    loss_a, _ = wrap_a(prep_pf.prefix_ids, prep_pf.branch_ids, prep_pf.branch_keep_masks, branch_labels=prep_pf.branch_labels, num_rounds=2, task_weight=1.0, gradient_checkpointing=True)
    loss_r, _ = wrap_r(prep_pf.prefix_ids, prep_pf.branch_ids, prep_pf.branch_keep_masks, branch_labels=prep_pf.branch_labels, num_rounds=2, task_weight=1.0, gradient_checkpointing=True)
    assert abs(float(loss_r.item()) - float(loss_a.item())) < 1e-5
    loss_a.backward()
    loss_r.backward()
    assert float((lls_r[0].o_proj.weight.grad - lls_a[0].o_proj.weight.grad).abs().max().item()) < 1e-4

    # --- Part 2: Exact 0.0 sensitivity to F(q) value perturbation & strong (> 1e-2) sensitivity to S_1 (and S_2 at T=3) ---
    with torch.no_grad():
        ll_acc.bridge_Bq.weight.normal_(0.0, 0.25)
        ll_rem.load_state_dict(ll_acc.state_dict(), strict=True)

    torch.manual_seed(419)
    x_sens = torch.randn(1, 80, 64)  # q* = 79: F(79) = {0..3} U {64..79}; C(79) = blocks 1..15 (tokens 4..63)

    def _run_with_v_perturb(mod: LoopAttention, v_delta_toks: list[int], rounds_n: int = 2) -> dict[str, Any]:
        orig_c = mod._compute_bridge_latent
        orig_uq = mod._update_query
        orig_sel = mod._select_topk_blocks
        cap: dict[str, Any] = {"c": [], "q": [], "sel": []}

        def _hook_v(_module: Any, _inp: Any, v_out: torch.Tensor) -> torch.Tensor:
            if v_delta_toks:
                v_out = v_out.clone()
                v_out[:, v_delta_toks, :] = v_out[:, v_delta_toks, :] + 15.0
            return v_out

        def _hook_c(o_in: torch.Tensor, u_in: torch.Tensor) -> torch.Tensor:
            c_out = orig_c(o_in, u_in)
            cap["c"].append(c_out[:, -1, :].detach().clone())
            return c_out

        def _hook_uq(qt1, rq1, c_in, r_idx, cs, sn):
            qt = orig_uq(qt1, rq1, c_in, r_idx, cs, sn)
            cap["q"].append(qt[:, :, -1, :].detach().clone())
            return qt

        def _hook_sel(sc, av, bt):
            s_out = orig_sel(sc, av, bt)
            cap["sel"].append(s_out[:, :, -1, :].detach().clone())
            return s_out

        v_handle = mod.v_proj.register_forward_hook(_hook_v)
        mod._compute_bridge_latent = _hook_c  # type: ignore[method-assign]
        mod._update_query = _hook_uq  # type: ignore[method-assign]
        mod._select_topk_blocks = _hook_sel  # type: ignore[method-assign]
        try:
            with torch.no_grad():
                mod(x_sens, num_rounds=rounds_n, round_budgets=(8,) * rounds_n)
        finally:
            v_handle.remove()
            mod._compute_bridge_latent = orig_c  # type: ignore[method-assign]
            mod._update_query = orig_uq  # type: ignore[method-assign]
            mod._select_topk_blocks = orig_sel  # type: ignore[method-assign]
        return cap

    base_rem = _run_with_v_perturb(ll_rem, [], rounds_n=3)
    base_acc = _run_with_v_perturb(ll_acc, [], rounds_n=2)

    # Perturb ONLY F(79) = sinks [0..3] + local [64..79]
    fixed_toks = list(range(0, 4)) + list(range(64, 80))
    pf_rem = _run_with_v_perturb(ll_rem, fixed_toks, rounds_n=2)
    pf_acc = _run_with_v_perturb(ll_acc, fixed_toks, rounds_n=2)
    assert float((pf_rem["c"][0] - base_rem["c"][0]).abs().max().item()) == 0.0, "remote_only c must be 100% invariant to F(q)!"
    assert float((pf_rem["q"][0] - base_rem["q"][0]).abs().max().item()) == 0.0, "remote_only q_2 must be 100% invariant to F(q)!"
    assert float((pf_acc["q"][0] - base_acc["q"][0]).abs().max().item()) > 1e-2, "acc baseline should shift under F(q) perturbation!"

    # Perturb ONLY remote S_1 tokens -> remote_only q_2 MUST shift strongly (> 1e-2)!
    s1_blks = torch.nonzero(base_rem["sel"][0].any(dim=(0, 1)), as_tuple=False).squeeze(-1).tolist()
    assert s1_blks, "Expected non-empty S_1 blocks at q=79"
    s1_toks = [b * 4 + j for b in s1_blks for j in range(4)]
    ps1_rem = _run_with_v_perturb(ll_rem, s1_toks, rounds_n=2)
    assert float((ps1_rem["c"][0] - base_rem["c"][0]).abs().max().item()) > 1e-2
    assert float((ps1_rem["q"][0] - base_rem["q"][0]).abs().max().item()) > 1e-2

    # At T=3: perturbing ONLY S_2 tokens leaves q_2 EXACT 0.0 and shifts q_3 strongly (> 1e-2)!
    s2_blks = torch.nonzero(base_rem["sel"][1].any(dim=(0, 1)), as_tuple=False).squeeze(-1).tolist()
    assert s2_blks and set(s2_blks).isdisjoint(set(s1_blks))
    s2_toks = [b * 4 + j for b in s2_blks for j in range(4)]
    ps2_rem = _run_with_v_perturb(ll_rem, s2_toks, rounds_n=3)
    assert float((ps2_rem["q"][0] - base_rem["q"][0]).abs().max().item()) == 0.0
    assert float((ps2_rem["q"][1] - base_rem["q"][1]).abs().max().item()) > 1e-2

    # --- Part 3a: train_p20_pilot hooks (L_route + L_score_KL + L_shift, 0 backbone leak, _lse_merge Round-2+ ONLY) ---
    wrap_t, spec_t, lls_t, tel_t, hs_t = _build_toy_m2_model("M2-c", b_total=32, init_bq_std=0.15, seed=423)
    lls_t[0].bridge_input = "remote_only"
    rows_t = make_dummy_smoke_rows(4, seq_len=384, vocab_size=240)
    prep_t = prepare_row(rows_t[0], device=torch.device("cpu"), spec=spec_t, inject_active=False, route_supervision_active=True, tail_window=128)
    hs_t["plan"] = prep_t.injection_plan
    hs_t["route_grad_scale"] = 0.2
    hs_t["route_kl_grad_scale"] = 0.5
    hs_t["route_shift_grad_scale"] = 0.1
    hs_t["route_kl_teacher"] = "self_exact"
    hs_t["route_kl_rand_queries"] = 8
    hs_t["route_kl_min_pos"] = 128
    hs_t["capture_telemetry"] = True
    hs_t["ga_idx"] = 0
    wrap_t.zero_grad(set_to_none=True)
    loss_t, _ = wrap_t(
        prep_t.prefix_ids, prep_t.branch_ids, prep_t.branch_keep_masks,
        branch_labels=prep_t.branch_labels, num_rounds=2, task_weight=0.0, gradient_checkpointing=True,
    )
    assert torch.isfinite(loss_t)
    loss_t.backward()
    rs_t = build_route_step_summary(tel_t, device=torch.device("cpu"))
    assert rs_t["route_loss"] is not None and rs_t["route_kl_rand"] is not None and rs_t["route_shift"] is not None
    assert rs_t["mean_cos_q1_q2"] is not None
    # Round-1 `_exact_unbiased_lse_merge` MUST NOT pollute `_lse_merge` telemetry -> ONLY r_idx == 1 recorded!
    assert list(tel_t.lse_stats.keys()) == [(0, lls_t[0].layer_idx, 1)]
    bridge_tags = (".self_attn.bridge_A.", ".self_attn.bridge_Bq.", ".self_attn.bridge_P.", ".self_attn.lambda_q")
    for n, p in wrap_t.named_parameters():
        if any(t in n or n.endswith(t) for t in bridge_tags):
            assert p.grad is not None and torch.isfinite(p.grad).all() and float(p.grad.abs().max().item()) > 1e-7
        else:
            assert p.grad is None or float(p.grad.abs().max().item()) == 0.0, f"Backbone leak on {n}"

    # --- Part 3b: `eval_p20_pilot` collectors/interventions + `loop_geometry.json` + `launch_p20_suite` wiring ---
    ckpt_rem = tmp_path / "rem_ckpt"
    save_p20_checkpoint(
        wrap_t.causal_lm,
        ckpt_dir=ckpt_rem,
        spec=spec_t,
        loop_config=build_loop_config(spec_t, bridge_input="remote_only"),
        patched_layers=[lls_t[0].layer_idx],
        model_id="Qwen/Qwen3.5-4B",
        base_model_sha="toysha",
        seed=42,
        step=2,
        mode="train",
        use_fsdp=False,
        rank=0,
        num_heads=lls_t[0].num_attention_heads,
        head_dim=lls_t[0].head_dim,
    )
    geom_rem = json.loads((ckpt_rem / "loop_geometry.json").read_text(encoding="utf-8"))
    assert geom_rem["loop_config"]["bridge_input"] == "remote_only"
    validate_loop_geometry(geom_rem, strict_sha=False)

    # Unwrap & run eval_p20_pilot `run_eval_shard` (exercises _M2CausalTelemetryCollector, _OmegaTelemetryCollector, _loop_off_ctx, _identity_ctx)
    for i in range(len(wrap_t.causal_lm.model.layers)):
        wrap_t.causal_lm.model.layers[i] = wrap_t.causal_lm.model.layers[i].layer
    eval_m = wrap_t.causal_lm.eval()
    eval_dir = tmp_path / "rem_eval"
    eval_dir.mkdir()
    (eval_dir / "vt_final_800.jsonl").write_text(
        "\n".join(
            json.dumps(
                {
                    "row_id": f"rv_{i}",
                    "hops": 5 + i,
                    "cluster_id": f"rc_{i}",
                    "prompt_len": 192,
                    "input_ids": [14 + ((t + i * 7) % 200) for t in range(192)],
                    "answer": "E2",
                    "chain_entities": ["E0", "E1", "E2"],
                    "relations": ["r0", "r1"],
                    "gold_microblocks": [3, 9],
                    "gold_hop_microblocks": [[3], [9]],
                }
            )
            for i in range(2)
        )
        + "\n",
        encoding="utf-8",
    )

    class _RemTok:
        eos_token_id = 2
        pad_token_id = 0

        def convert_tokens_to_ids(self, tok_s: str) -> int:
            return 2

        def decode(self, ids: Any, skip_special_tokens: bool = True) -> str:
            return "E2"

    sd_rem = run_eval_shard(
        model=eval_m,
        tok=_RemTok(),
        eval_dir=eval_dir,
        benchmarks=["vt_final"],
        shard_idx=0,
        num_shards=1,
        device=torch.device("cpu"),
        tail_window=64,
        prefill_chunk_size=128,
        long_batch_size=2,
        vt_max_new_tokens=2,
        eval_suite="m2",
        eval_budget=32,
        identity_max_items=2,
    )
    assert len(sd_rem["vt_final"]) == 2 and len(sd_rem["vt_final_loop_off"]) == 2 and len(sd_rem["vt_final_identity"]) == 2
    assert len(sd_rem["conditional_omega_records"]) >= 2
    assert sd_rem["omega_telemetry"]["layers"] and lls_t[0].bridge_input == "remote_only"

    # Launcher forwarding: omitted when "acc"/None, forwarded ONLY where configured
    jobs_rem = build_m2_matrix(
        pilot_dir=tmp_path / "launch_rem",
        m2_budget=64,
        seeds=[42],
        include_m2d=True,
        m2d_bridge_input="remote_only",
    )
    cmds_rem = {
        j.arm: " ".join(
            build_train_command(j, gpus=[3, 4, 5, 6, 7], data_dir=tmp_path, pilot_dir=tmp_path / "launch_rem", model_id="Qwen/Qwen3.5-4B", grad_accum=2, master_port=29510)
        )
        for j in jobs_rem
    }
    assert "--bridge-input remote_only" in cmds_rem["M2-d"]
    assert "--bridge-input" not in cmds_rem["M2-c"] and "--bridge-input" not in cmds_rem["M2-a"]
    jobs_acc = build_m2_matrix(pilot_dir=tmp_path / "launch_acc", m2_budget=64, seeds=[42], include_m2d=True, bridge_input="acc")
    assert all("--bridge-input" not in " ".join(build_train_command(j, gpus=[3, 4, 5, 6, 7], data_dir=tmp_path, pilot_dir=tmp_path / "launch_acc", model_id="Qwen/Qwen3.5-4B", grad_accum=2, master_port=29510)) for j in jobs_acc)

    # --- Part 4 (`#217`): P2 misuse guardrail + P1-A (`run_idxkl_layer_step`, `run_rho2_probe`) + P1-B (`probe_loop_query_mechanics`) ---
    # 4a (P2): Passing `bridge_input=` as a forward kwarg MUST fail fast with TypeError
    with pytest.raises(TypeError, match="bridge_input"):
        with torch.no_grad():
            ll_rem(x_sens, bridge_input="acc")

    # 4b (P1-A): `run_idxkl_layer_step` matches `LoopAttention.forward`'s `c_sg` at T=2 AND T=3 (`< 1e-6`),
    #            AND `run_rho2_probe` is invariant to F(q) value perturbation under `bridge_input="remote_only"`.
    from scripts.train_p20_pilot import run_idxkl_layer_step, run_rho2_probe
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

    torch.manual_seed(427)
    cfg_idx = LoopAttentionConfig(
        hidden_size=64, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        mode="disjoint_loop_sparse", num_rounds=3, r_block=4, n_sink=4, w_local=16,
        B_total=16, B_1=8, B_2=4, round_budgets=(8, 4, 4), bridge_rank=8,
        router_type="indexer", enable_indexer_grad=True, bridge_input="remote_only",
    )
    attn_idx = LoopAttention(cfg_idx, layer_idx=3)
    with torch.no_grad():
        attn_idx.bridge_Bq.weight.normal_(0.0, 0.35)
    u_pre_i = torch.randn(1, 64, 64)
    u_br_i = torch.randn(1, 32, 64)
    u_br_i[:, -16:, :] *= 10.0  # strong F(q) local window signal
    cos_pre_i, sin_pre_i = torch.ones(1, 64, 4), torch.zeros(1, 64, 4)
    cos_br_i, sin_br_i = torch.ones(1, 32, 4), torch.zeros(1, 32, 4)
    km_br_i = torch.zeros(1, 32, dtype=torch.bool)
    km_br_i[:, -4:] = True

    seen_c_fwd: dict[int, torch.Tensor] = {}
    seen_c_idxkl: dict[int, torch.Tensor] = {}
    orig_idx_score = attn_idx.indexer.score
    try:
        def _cap_fwd(q1_t, kb, c_sg=None, position_embeddings=None, round_idx=0):
            if round_idx >= 1 and c_sg is not None:
                seen_c_fwd[int(round_idx)] = c_sg.detach().clone()
            return orig_idx_score(q1_t, kb, c_sg=c_sg, position_embeddings=position_embeddings, round_idx=round_idx)

        attn_idx.indexer.score = _cap_fwd  # type: ignore[method-assign]
        with torch.no_grad():
            _, pre_st_i = attn_idx(
                u_pre_i, position_embeddings=(cos_pre_i, sin_pre_i),
                keep_mask=torch.zeros(1, 64, dtype=torch.bool), num_rounds=1, return_prefix_state=True,
            )
            attn_idx(
                u_br_i, position_embeddings=(cos_br_i, sin_br_i), keep_mask=km_br_i, num_rounds=3,
                prefix_kv=pre_st_i["kv"], prefix_k_blocks_I=pre_st_i["k_blocks_I"],
            )

        def _cap_idxkl(q1_t, kb, c_sg=None, position_embeddings=None, round_idx=0):
            if round_idx >= 1 and c_sg is not None:
                seen_c_idxkl[int(round_idx)] = c_sg.detach().clone()
            return orig_idx_score(q1_t, kb, c_sg=c_sg, position_embeddings=position_embeddings, round_idx=round_idx)

        attn_idx.indexer.score = _cap_idxkl  # type: ignore[method-assign]
        attn_idx.zero_grad(set_to_none=True)
        run_idxkl_layer_step(
            attn_idx, u_pre_i, u_br_i, cos_pre_i, sin_pre_i, cos_br_i, sin_br_i, km_br_i,
            num_rounds=3, use_teacher_s1=False, grad_scale=1.0,
        )
    finally:
        attn_idx.indexer.score = orig_idx_score  # type: ignore[method-assign]
    assert set(seen_c_fwd.keys()) == {1, 2} and set(seen_c_idxkl.keys()) == {1, 2}
    for r_check in (1, 2):
        assert float((seen_c_fwd[r_check] - seen_c_idxkl[r_check]).abs().max().item()) < 1e-6

    # Also verify `run_rho2_probe` is invariant to F(q) value perturbation under `bridge_input="remote_only"`
    qcfg_r2 = Qwen3_5TextConfig(
        vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        layer_types=["linear_attention", "full_attention"],
        linear_conv_kernel_dim=4, linear_key_head_dim=16, linear_value_head_dim=16,
        linear_num_key_heads=2, linear_num_value_heads=4, partial_rotary_factor=0.25, max_position_embeddings=512,
    )
    m_r2 = Qwen3_5ForCausalLM(qcfg_r2).eval()
    patch_qwen35_model(m_r2, loop_config=cfg_idx)
    ll_r2 = get_loop_attention_layers(m_r2)[0]
    with torch.no_grad():
        ll_r2.bridge_Bq.weight.normal_(0.0, 0.35)
    ids_r2 = [1 + ((i * 17 + 3) % 120) for i in range(80)]
    res_r2_clean = run_rho2_probe(m_r2, seq_len=80, eval_tail_q=4, device=torch.device("cpu"), sample_ids=ids_r2)
    # Perturb v_proj ONLY on F(q) for all q in [76..79]: sinks [0..3] and local [64..79]
    vh_r2 = ll_r2.v_proj.register_forward_hook(
        lambda _m, _i, vo: torch.cat([vo[:, :4, :] + 20.0, vo[:, 4:64, :], vo[:, 64:, :] + 20.0], dim=1)
    )
    try:
        res_r2_pert = run_rho2_probe(m_r2, seq_len=80, eval_tail_q=4, device=torch.device("cpu"), sample_ids=ids_r2)
    finally:
        vh_r2.remove()
    assert res_r2_clean["mean_rho_2"] == res_r2_pert["mean_rho_2"]

    # 4c (P1-B): `scripts/probe_loop_query_mechanics.py` (`decoupled_readout_context` T=2/T=3 + `DeepMechanisticProbe`)
    from scripts.probe_loop_query_mechanics import DeepMechanisticProbe, decoupled_readout_context

    m_probe = Qwen3_5ForCausalLM(qcfg_r2).eval()
    cfg_probe = LoopAttentionConfig(
        hidden_size=64, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        mode="disjoint_loop_sparse", num_rounds=3, r_block=4, n_sink=4, w_local=16,
        B_total=16, B_1=8, B_2=4, round_budgets=(8, 4, 4), bridge_rank=8,
        router_type="exact_qk", exact_qk_agg="prob_max", bridge_input="remote_only",
    )
    patch_qwen35_model(m_probe, loop_config=cfg_probe)
    ll_p = get_loop_attention_layers(m_probe)[0]
    with torch.no_grad():
        ll_p.bridge_Bq.weight.normal_(0.0, 0.35)
    inp_p = torch.randint(1, 100, (1, 80))

    # `decoupled_readout_context` T=3: perturbing v_proj on F(79) = {0..3} U {64..79} MUST give 0.0 diff on q_2 & q_3!
    cap_q_dec: dict[int, list[torch.Tensor]] = {1: [], 2: []}
    orig_uq_p = ll_p._update_query

    def _cap_uq_p(qt1, rq1, c_in, r_idx, cs, sn):
        qt = orig_uq_p(qt1, rq1, c_in, r_idx, cs, sn)
        if r_idx in (1, 2):
            cap_q_dec[int(r_idx)].append(qt[:, :, -1, :].detach().clone())
        return qt

    ll_p._update_query = _cap_uq_p  # type: ignore[method-assign]
    try:
        with torch.no_grad(), decoupled_readout_context(m_probe):
            m_probe(input_ids=inp_p)
            vh_dec = ll_p.v_proj.register_forward_hook(
                lambda _m, _i, vo: torch.cat([vo[:, :4, :] + 20.0, vo[:, 4:64, :], vo[:, 64:, :] + 20.0], dim=1)
            )
            try:
                m_probe(input_ids=inp_p)
            finally:
                vh_dec.remove()
    finally:
        ll_p._update_query = orig_uq_p  # type: ignore[method-assign]
    assert float((cap_q_dec[1][1] - cap_q_dec[1][0]).abs().max().item()) == 0.0
    assert float((cap_q_dec[2][1] - cap_q_dec[2][0]).abs().max().item()) == 0.0

    # `DeepMechanisticProbe._analyze_single_item`: Round 2, Probe 2(d) Hop-0-Blinded + Control, Probe 3 cos_R, Probe 4A T=3
    torch.manual_seed(431)
    u0_p = torch.randn(1, 80, 64)
    k_p = ll_p.k_norm(ll_p.k_proj(u0_p).view(1, 80, 2, 16)).transpose(1, 2)
    v_p = ll_p.v_proj(u0_p).view(1, 80, 2, 16).transpose(1, 2)
    # Perturb ONLY sinks [0..3] (in F(q) for EVERY token!) + local window [64..79] (in F(79))
    v_p_f_pert = v_p.clone()
    v_p_f_pert[:, :, :4, :] += 20.0
    v_p_f_pert[:, :, 64:, :] += 20.0
    v_p_sink_pert = v_p.clone()
    v_p_sink_pert[:, :, :4, :] += 20.0  # sinks only -> in F(r) for ALL Probe-3 random tail tokens r!

    # Find an actual S_1 block at q*=79 so Hop 0 is guaranteed hit (`s1_hits_para[0] == 1`) -> executes Probe 2(d)!
    with torch.no_grad():
        q_t1_chk, _ = ll_p.q_proj(u0_p[:, 79:80, :]).view(1, 1, 4, 32).chunk(2, dim=-1)
        q1_chk = ll_p.q_norm(q_t1_chk).transpose(1, 2)
        _, cand_chk = build_partition_masks(seq_len_q=1, r_block=4, n_sink=4, w_local=16, seq_len_k=80, device=u0_p.device, q_positions=torch.tensor([79]))
        sc1_chk = ll_p._compute_exact_qk_block_scores(q1_chk, k_p, q_positions=torch.tensor([79]))
        s1_chk = ll_p._select_topk_blocks(sc1_chk, cand_chk[None, None, :, :].expand(1, 2, 1, -1), ll_p.get_round_budget(0, num_rounds=2))
        s1_hit_blks = sorted(torch.nonzero(s1_chk[0].any(dim=0)[0], as_tuple=False).squeeze(-1).tolist())
    assert len(s1_hit_blks) >= 2
    h0_blk = s1_hit_blks[0]
    other_cand_blks = [b for b in range(1, 16) if b != h0_blk]
    h1_blk, h2_blk = other_cand_blks[0], other_cand_blks[1]
    meta_p = {
        "hops": 3,
        "hop_micro_blks": [[h0_blk], [h1_blk], [h2_blk]],
        "hop_para_blks": [[h0_blk], [h1_blk], [h2_blk]],
        "hop_micro_toks": [(h0_blk * 4, (h0_blk + 1) * 4), (h1_blk * 4, (h1_blk + 1) * 4), (h2_blk * 4, (h2_blk + 1) * 4)],
        "hop_para_toks": [(h0_blk * 4, (h0_blk + 1) * 4), (h1_blk * 4, (h1_blk + 1) * 4), (h2_blk * 4, (h2_blk + 1) * 4)],
    }
    row_p = {"row_id": "toy_probe_0"}
    km_p = torch.ones(1, 80, dtype=torch.bool)
    km_p[:, :24] = False

    pr_clean = DeepMechanisticProbe(tok=_RemTok(), parsed_meta={"toy_probe_0": meta_p})
    pr_fpert = DeepMechanisticProbe(tok=_RemTok(), parsed_meta={"toy_probe_0": meta_p})
    pr_spert = DeepMechanisticProbe(tok=_RemTok(), parsed_meta={"toy_probe_0": meta_p})
    pr_clean._analyze_single_item(ll_p, row_p, meta_p, [1] * 80, u0_p, None, k_p, v_p, km_p)
    pr_fpert._analyze_single_item(ll_p, row_p, meta_p, [1] * 80, u0_p, None, k_p, v_p_f_pert, km_p)
    pr_spert._analyze_single_item(ll_p, row_p, meta_p, [1] * 80, u0_p, None, k_p, v_p_sink_pert, km_p)

    rec_c, rec_f = pr_clean.records[0], pr_fpert.records[0]
    assert rec_c["hop0_blind"] is not None and rec_c["t3"] is not None
    assert rec_c["dq_norm_o"] == rec_f["dq_norm_o"]
    assert rec_c["cos_dq_both_o"] == rec_f["cos_dq_both_o"]
    assert rec_c["s2_hits_para"] == rec_f["s2_hits_para"]
    for hb_k in ("o1_rel_diff", "dq_rel_diff_blind", "dq_rel_diff_ctrl", "cos_q2_blind", "cos_q2_ctrl"):
        assert rec_c["hop0_blind"][hb_k] == rec_f["hop0_blind"][hb_k], f"Probe 2(d) {hb_k} leaked F(q)!"
    for t3_k in ("cos_q1_q2", "cos_q2_q3", "cos_q1_q3", "s3_hits_para"):
        assert rec_c["t3"][t3_k] == rec_f["t3"][t3_k], f"Probe 4A {t3_k} leaked F(q)!"
    # Probe 3 random tail `cos_R`: sinks [0..3] belong to F(r) for every tail token r -> exact 0.0 diff!
    assert len(pr_clean.cos_head_r[ll_p.layer_idx]) == 1 and len(pr_spert.cos_head_r[ll_p.layer_idx]) == 1
    assert float(torch.as_tensor(pr_clean.cos_head_r[ll_p.layer_idx][0] - pr_spert.cos_head_r[ll_p.layer_idx][0]).abs().max().item()) == 0.0



