#!/usr/bin/env python3
"""Gate P2-0 Single-Variable Controlled Training & IdxKL Smoke Harness (`v1.2-prog` / `P2 v3.2`).

Supports all 7 Gate P2-0 arms from `agent_notes/08_p2_master_plan.md` (§2.2, §3.2, §4):
  - `P2-0a`: M4 (`ablation="none"`) + Free `B_q` + Pure Progressive LSE (`+11.01M / 8L`, backbone `lr=2.5e-6`)
  - `P2-0b`: M5_headonly (`ablation="head_only"`) + Pure Progressive LSE (`+8.39M / 8L`)
  - `P2-0c`: M4 + Folded-R (`folded_r=True`) + Pure Progressive LSE (`+9.44M / 8L`)
  - `P2-0d`: Equal-param 1-round Exact-QK (`one_shot_sparse`, `T=1`, `B_total=512`) + 8L `r=207` head-interleaved
             `q-LoRA` on query slice `W_Qq` (`1,377,792/L`, `+11.02M / 8L`)
  - `P2-0f`: M4 + true Flat-LSE (`progressive_lse=False`, learnable `b_h` with round mult `1.0`, backbone `lr=2.5e-6`)
  - `P2-0g`: M4 + Pure Progressive LSE + backbone `lr=1.0e-5` (pure LR control)
  - `--mode idxkl_smoke`: 200-step Stage-2 `IdxKL` distillation on frozen `P2-0a` + `128K` `rho_2` retrieval probe

Execution stack:
  - `FSDP2 (fully_shard)` across 5x H200 (`GPUs 3-7`, launched via `torchrun --nproc_per_node=5`), or single-GPU `--no-fsdp`
  - `PrefixForkLayer` + `checkpoint(..., use_reentrant=False)` for 64-aligned functional prefix forking (`A1` K=4 & single-branch `K=1`)
  - Unified `1024`-token blind tail window `s = align4_floor(max(68, N_prompt - 1024))`
  - Memory-safe query-chunked `_masked_attention_with_lse` (exact FP32 LSE, `< 3 GiB` at 16K)
  - `2K` chunked FP32 cross-entropy with 3-level normalization (token mean -> branch mean -> task weight)
  - Anchored answer-span `±1` microblock scheduled injection (`p=1.0` steps `1..45`, linear decay to `0.0` at step `120`,
    capped `<= 25% |S_t|` = `<= 16` blocks at `B_2=256`, only on answer + last 16 prompt tokens, `S_2` in Loop / `S_1` in 1R,
    zero on `A4/R1/R2`)
  - Round mix after step `120`: `80% T=2 (256,256) + 10% iso-T3 (256,128,128) + 10% const-T3 (256,256,256)`
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import gc
import json
import math
import os
import random
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.utils.checkpoint import checkpoint as torch_checkpoint
from transformers import AutoTokenizer, Qwen3_5ForCausalLM

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.models.loop_attention import LoopAttention, LoopAttentionConfig, apply_partial_rope_single, build_partition_masks
from src.models.prefix_fork import (
    PrefixForkLayer,
    build_branch_keep_masks,
    compute_fork_boundary,
    forward_decoder_layer_prefix_fork,
    forward_prefix_fork,
)
from src.models.qwen35_patch import get_loop_attention_layers, patch_qwen35_model
from src.utils.repro_meta import collect_repro_meta


# ---------------------------------------------------------------------------
# Arm configurations & schedule math
# ---------------------------------------------------------------------------

VALID_ARMS = (
    "P2-0a",
    "P2-0b",
    "P2-0c",
    "P2-0d",
    "P2-0f",
    "P2-0g",
    "M2-a",
    "M2-b",
    "M2-c",
    "M2-d",
    "M2-dense",
)
DEFAULT_M2_BUDGET = 128
DEFAULT_M2_ROUTE_LOSS_WEIGHT = 0.2
DEFAULT_PG19_128K_CACHE = Path("runs/opus55_273_verify/pg19_val_128k_cache.json")
TAIL_WINDOW = 1024
MIN_PREFIX_LEN = 68
R_BLOCK = 4
N_SINK = 4
W_LOCAL = 64
B_REM = 512
BRIDGE_RANK = 128
Q_LORA_RANK = 207
Q_LORA_ALPHA = 207.0
INJ_PROMPT_TAIL = 16
INJ_MAX_BLOCKS = 16
CE_CHUNK_TOKENS = 2048


@dataclass(frozen=True)
class ArmSpec:
    arm: str
    mode: str
    num_rounds: int
    ablation: str
    folded_r: bool
    progressive_lse: bool
    backbone_lr: float
    use_q_lora: bool = False
    q_lora_rank: int = 0
    q_lora_alpha: float = 0.0
    b_total: int = B_REM
    allow_injection: bool = True
    allow_t3_mix: bool = True
    freeze_merge_bias: bool = False
    default_route_loss_weight: float = 0.0


def get_arm_spec(
    arm: str,
    *,
    m2_budget: int = DEFAULT_M2_BUDGET,
    route_loss_weight: float | None = None,
) -> ArmSpec:
    if arm == "P2-0a":
        return ArmSpec(
            arm="P2-0a",
            mode="disjoint_loop_sparse",
            num_rounds=2,
            ablation="none",
            folded_r=False,
            progressive_lse=True,
            backbone_lr=2.5e-6,
        )
    if arm == "P2-0b":
        return ArmSpec(
            arm="P2-0b",
            mode="disjoint_loop_sparse",
            num_rounds=2,
            ablation="head_only",
            folded_r=False,
            progressive_lse=True,
            backbone_lr=2.5e-6,
        )
    if arm == "P2-0c":
        return ArmSpec(
            arm="P2-0c",
            mode="disjoint_loop_sparse",
            num_rounds=2,
            ablation="none",
            folded_r=True,
            progressive_lse=True,
            backbone_lr=2.5e-6,
        )
    if arm == "P2-0d":
        return ArmSpec(
            arm="P2-0d",
            mode="one_shot_sparse",
            num_rounds=1,
            ablation="none",
            folded_r=False,
            progressive_lse=False,
            backbone_lr=2.5e-6,
            use_q_lora=True,
            q_lora_rank=Q_LORA_RANK,
            q_lora_alpha=Q_LORA_ALPHA,
        )
    if arm == "P2-0f":
        return ArmSpec(
            arm="P2-0f",
            mode="disjoint_loop_sparse",
            num_rounds=2,
            ablation="none",
            folded_r=False,
            progressive_lse=False,
            backbone_lr=2.5e-6,
        )
    if arm == "P2-0g":
        return ArmSpec(
            arm="P2-0g",
            mode="disjoint_loop_sparse",
            num_rounds=2,
            ablation="none",
            folded_r=False,
            progressive_lse=True,
            backbone_lr=1.0e-5,
        )
    # --- v4.0 M2 Tight-Budget Survival Arms (ZERO forced 1e6 replacement injection) ---
    b_val = int(m2_budget)
    if b_val <= 0 or (b_val % R_BLOCK) != 0:
        raise ValueError(f"--m2-budget must be a positive multiple of r_block={R_BLOCK}, got {b_val}")
    if arm == "M2-a":
        return ArmSpec(
            arm="M2-a",
            mode="one_shot_sparse",
            num_rounds=1,
            ablation="none",
            folded_r=False,
            progressive_lse=False,
            backbone_lr=2.5e-6,
            use_q_lora=False,
            b_total=b_val,
            allow_injection=False,
            allow_t3_mix=False,
            freeze_merge_bias=True,
            default_route_loss_weight=0.0,
        )
    if arm == "M2-dense":
        return ArmSpec(
            arm="M2-dense",
            mode="dense",
            num_rounds=1,
            ablation="none",
            folded_r=False,
            progressive_lse=False,
            backbone_lr=2.5e-6,
            use_q_lora=False,
            b_total=b_val,
            allow_injection=False,
            allow_t3_mix=False,
            freeze_merge_bias=True,
            default_route_loss_weight=0.0,
        )
    if arm == "M2-b":
        return ArmSpec(
            arm="M2-b",
            mode="one_shot_sparse",
            num_rounds=1,
            ablation="none",
            folded_r=False,
            progressive_lse=False,
            backbone_lr=2.5e-6,
            use_q_lora=True,
            q_lora_rank=Q_LORA_RANK,
            q_lora_alpha=Q_LORA_ALPHA,
            b_total=b_val,
            allow_injection=False,
            allow_t3_mix=False,
            freeze_merge_bias=True,
            default_route_loss_weight=0.0,
        )
    if arm in ("M2-c", "M2-d"):
        if (b_val // 2) % R_BLOCK != 0 or (b_val % 2) != 0:
            raise ValueError(f"2-round arm {arm} requires --m2-budget divisible by {2 * R_BLOCK}, got {b_val}")
        def_rw = DEFAULT_M2_ROUTE_LOSS_WEIGHT if arm == "M2-c" else 0.0
        eff_rw = def_rw if route_loss_weight is None else float(route_loss_weight)
        return ArmSpec(
            arm=arm,
            mode="disjoint_loop_sparse",
            num_rounds=2,
            ablation="none",
            folded_r=False,
            progressive_lse=False,
            backbone_lr=2.5e-6,
            use_q_lora=False,
            b_total=b_val,
            allow_injection=False,
            allow_t3_mix=False,
            freeze_merge_bias=True,
            default_route_loss_weight=eff_rw,
        )
    raise ValueError(f"Unknown arm={arm!r}; expected one of {VALID_ARMS}")


def build_loop_config(
    spec: ArmSpec,
    *,
    router_type: str = "exact_qk",
    enable_indexer_grad: bool = False,
    bridge_input: str = "acc",
) -> LoopAttentionConfig:
    return LoopAttentionConfig(
        mode=spec.mode,  # type: ignore[arg-type]
        num_rounds=spec.num_rounds,
        r_block=R_BLOCK,
        n_sink=N_SINK,
        w_local=W_LOCAL,
        B_total=spec.b_total,
        B_1=None if spec.num_rounds == 1 else spec.b_total // 2,
        B_2=None if spec.num_rounds == 1 else spec.b_total // 2,
        bridge_rank=BRIDGE_RANK,
        folded_r=spec.folded_r,
        share_bridge_across_rounds=True,
        bridge_input=bridge_input,  # type: ignore[arg-type]
        router_type=router_type,  # type: ignore[arg-type]
        exact_qk_agg="prob_max",
        exact_qk_chunk_q=256,
        exact_qk_chunk_k=4096,
        exact_qk_chunk_threshold=1_048_576,
        progressive_lse=spec.progressive_lse,
        indexer_heads=8,
        indexer_head_dim=128,
        enable_indexer_grad=enable_indexer_grad,
        ablation=spec.ablation,  # type: ignore[arg-type]
    )


def wsd_lr_multiplier(
    step: int,
    max_steps: int,
    *,
    warmup_frac: float = 0.05,
    const_frac: float = 0.80,
    min_ratio: float = 0.01,
) -> float:
    """WSD learning-rate multiplier for 1-indexed `step in [1, max_steps]`."""
    if max_steps <= 1:
        return 1.0
    warmup_steps = max(1, int(round(max_steps * warmup_frac)))
    const_end = max(warmup_steps, int(round(max_steps * (warmup_frac + const_frac))))
    if step <= warmup_steps:
        return float(step) / float(warmup_steps)
    if step <= const_end:
        return 1.0
    decay_steps = max(1, max_steps - const_end)
    progress = min(1.0, float(step - const_end) / float(decay_steps))
    return 1.0 - progress * (1.0 - min_ratio)


def get_injection_prob(step: int, *, full_steps: int = 45, decay_end_step: int = 120) -> float:
    """Scheduled gold-microblock injection probability (`p=1.0` steps 1..45, linear decay to 0.0 at 120)."""
    if step <= full_steps:
        return 1.0
    if step >= decay_end_step:
        return 0.0
    return float(decay_end_step - step) / float(max(1, decay_end_step - full_steps))


def sample_round_config(
    step: int,
    spec: ArmSpec,
    seed: int,
    *,
    t3_start_step: int = 120,
    disable_t3_mix: bool | None = None,
) -> tuple[int, tuple[int, ...]]:
    """Deterministic step-level round schedule shared across all ranks."""
    if spec.num_rounds == 1:
        return 1, (spec.b_total,)
    half_b = spec.b_total // 2
    allow_t3 = spec.allow_t3_mix if disable_t3_mix is None else (not bool(disable_t3_mix))
    if (not allow_t3) or (step <= t3_start_step):
        return 2, (half_b, half_b)
    rng = random.Random(seed * 1_000_003 + step * 7919 + 17)
    u = rng.random()
    if u < 0.80:
        return 2, (half_b, half_b)
    if u < 0.90:
        q_b = max(R_BLOCK, (half_b // 2 // R_BLOCK) * R_BLOCK)
        return 3, (half_b, q_b, half_b - q_b)  # iso-budget T=3 (total spec.b_total)
    return 3, (half_b, half_b, half_b)  # const-per-round T=3 (total 1.5 * spec.b_total)


# ---------------------------------------------------------------------------
# Equal-param r=207 head-interleaved q-LoRA wrapper for arm P2-0d
# ---------------------------------------------------------------------------


class HeadInterleavedQLoRAProj(nn.Module):
    """Wraps Qwen3.5 head-interleaved `q_proj` (`2560 -> 16*(256+256)`) with rank-`r` LoRA on query slice `W_Qq`.

    Exact added params per layer at `r=207`: `(2560 + 4096) * 207 = 1,377,792` (`+11.02M / 8L`),
    matching `M4` (`1,376,288/L`, `+11.01M / 8L`). Zero-initialized `lora_B` preserves Step-0 identity.
    """

    def __init__(
        self,
        base_proj: nn.Linear,
        num_heads: int,
        head_dim: int,
        rank: int = Q_LORA_RANK,
        alpha: float = Q_LORA_ALPHA,
    ) -> None:
        super().__init__()
        self.base = base_proj
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.rank = rank
        self.alpha = alpha
        self.scale = float(alpha) / float(rank)
        in_features = base_proj.in_features
        q_dim = num_heads * head_dim
        device = base_proj.weight.device
        dtype = base_proj.weight.dtype

        self.lora_A = nn.Linear(in_features, rank, bias=False, device=device, dtype=dtype)
        self.lora_B = nn.Linear(rank, q_dim, bias=False, device=device, dtype=dtype)
        nn.init.normal_(self.lora_A.weight, mean=0.0, std=1.0 / math.sqrt(in_features))
        nn.init.zeros_(self.lora_B.weight)

    @property
    def weight(self) -> torch.Tensor:
        return self.base.weight

    @property
    def bias(self) -> torch.Tensor | None:
        return self.base.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        bsz, seq_len, _ = base_out.shape
        dq = (self.lora_B(self.lora_A(x)) * self.scale).view(bsz, seq_len, self.num_heads, self.head_dim)
        q_part, z_part = base_out.view(bsz, seq_len, self.num_heads, 2 * self.head_dim).chunk(2, dim=-1)
        return torch.cat((q_part + dq, z_part), dim=-1).reshape(bsz, seq_len, -1)


def merge_qlora_into_state_dict(
    state_dict: dict[str, torch.Tensor],
    *,
    num_heads: int,
    head_dim: int,
    scale: float,
) -> dict[str, torch.Tensor]:
    """Merge `*.self_attn.q_proj.{base,lora_A,lora_B}.weight` into plain `*.self_attn.q_proj.weight`."""
    merged: dict[str, torch.Tensor] = {}
    prefixes: set[str] = set()
    for key in state_dict:
        if key.endswith(".q_proj.lora_A.weight"):
            prefixes.add(key[: -len(".lora_A.weight")])

    consumed: set[str] = set()
    for pref in sorted(prefixes):
        base_w_k = f"{pref}.base.weight"
        base_b_k = f"{pref}.base.bias"
        a_k = f"{pref}.lora_A.weight"
        b_k = f"{pref}.lora_B.weight"
        base_w = state_dict[base_w_k].clone()
        a_w = state_dict[a_k].float()
        b_w = state_dict[b_k].float()
        in_dim = base_w.shape[1]
        delta_w = (scale * (b_w @ a_w)).view(num_heads, head_dim, in_dim)
        w_view = base_w.float().view(num_heads, 2, head_dim, in_dim)
        w_view[:, 0, :, :] = w_view[:, 0, :, :] + delta_w
        merged[f"{pref}.weight"] = w_view.reshape_as(base_w).to(base_w.dtype)
        consumed.update((base_w_k, a_k, b_k))
        if base_b_k in state_dict:
            merged[f"{pref}.bias"] = state_dict[base_b_k]
            consumed.add(base_b_k)

    for key, val in state_dict.items():
        if key not in consumed:
            merged[key] = val
    return merged


def unwrap_prefix_fork_state_dict(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Strip `PrefixForkTrainWrapper` (`causal_lm.`) and `PrefixForkLayer` (`.layer.`) nesting for `strict=True` reload."""
    clean: dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        if k.startswith("causal_lm."):
            k = k[len("causal_lm.") :]
        # Match `*.layers.<idx>.layer.<rest>` -> `*.layers.<idx>.<rest>`
        parts = k.split(".")
        out_parts: list[str] = []
        i = 0
        while i < len(parts):
            if (
                i + 2 < len(parts)
                and parts[i] == "layers"
                and parts[i + 1].isdigit()
                and parts[i + 2] == "layer"
            ):
                out_parts.extend((parts[i], parts[i + 1]))
                i += 3
            else:
                out_parts.append(parts[i])
                i += 1
        clean[".".join(out_parts)] = v
    return clean


class PrefixForkTrainWrapper(nn.Module):
    """FSDP2-safe root module wrapping `Qwen3_5ForCausalLM` so `forward_prefix_fork` + chunked CE run inside root `forward()`.

    Applying `fully_shard(layer)` per `PrefixForkLayer` and `fully_shard(wrapper)` at this root guarantees
    FSDP2's root `pre_forward` / `pre_backward` hooks unshard `embed_tokens`, final `norm`, and `lm_head`
    around `forward_prefix_fork` and `chunked_ce_loss_3level`.
    """

    def __init__(self, causal_lm: nn.Module) -> None:
        super().__init__()
        self.causal_lm = causal_lm

    def forward(
        self,
        prefix_ids: torch.Tensor,
        branch_ids: torch.Tensor,
        branch_keep_masks: torch.Tensor,
        branch_attention_mask: torch.Tensor | None = None,
        branch_labels: torch.Tensor | None = None,
        prefix_labels: torch.Tensor | None = None,
        num_rounds: int = 2,
        task_weight: float = 1.0,
        chunk_tokens: int = CE_CHUNK_TOKENS,
        gradient_checkpointing: bool = True,
        return_hidden_for_kd: bool = False,
        base_teacher_model: nn.Module | None = None,
        base_kd_weight: float = 0.0,
    ) -> tuple[torch.Tensor, int] | tuple[torch.Tensor, int, torch.Tensor, torch.Tensor | None]:
        out = forward_prefix_fork(
            self.causal_lm,
            prefix_ids=prefix_ids,
            branch_ids=branch_ids,
            branch_keep_masks=branch_keep_masks,
            branch_attention_mask=branch_attention_mask,
            num_rounds=num_rounds,
            gradient_checkpointing=gradient_checkpointing,
            require_aligned_64=True,
            compute_logits=False,
            return_prefix_hidden_states=(prefix_labels is not None),
        )
        assert branch_labels is not None
        ce_loss, n_toks = chunked_ce_loss_3level(
            self.causal_lm.lm_head,
            out.branch_hidden_states,
            branch_labels,
            prefix_hidden=out.prefix_hidden_states,
            prefix_labels=prefix_labels,
            task_weight=task_weight,
            chunk_tokens=chunk_tokens,
        )
        if base_teacher_model is not None and float(base_kd_weight) > 0.0:
            kd_loss = chunked_base_kd_loss(
                self.causal_lm.lm_head,
                base_teacher_model,
                prefix_ids=prefix_ids,
                branch_ids=branch_ids,
                branch_hidden=out.branch_hidden_states,
                branch_labels=branch_labels,
                prefix_hidden=out.prefix_hidden_states,
                prefix_labels=prefix_labels,
                chunk_tokens=chunk_tokens,
            )
            ce_loss = ce_loss + float(base_kd_weight) * kd_loss
        if return_hidden_for_kd:
            return ce_loss, n_toks, out.branch_hidden_states, out.prefix_hidden_states
        return ce_loss, n_toks


class _AttachAuxLoss(torch.autograd.Function):
    """Identity forward pass that attaches an auxiliary scalar loss gradient inside checkpoint/FSDP2 scope.

    Under `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)` and FSDP2 (`fully_shard`),
    an auxiliary loss computed inside a decoder layer cannot be added after `forward_prefix_fork`
    because outer-forward runs under `no_grad()` and FSDP2 frees layer weights once the layer exits.
    Attaching `aux_loss` to `attn_output` via `_AttachAuxLoss.apply(attn_output, aux_loss, scale)`
    leaves the forward tensor bit-for-bit unchanged while injecting the exact upstream gradient
    `scale` into `aux_loss` inside the layer's own backward/recompute pass while weights are unsharded.
    """

    @staticmethod
    def forward(ctx: Any, hidden: torch.Tensor, aux_loss: torch.Tensor, scale: float) -> torch.Tensor:
        ctx.scale = float(scale)
        return hidden

    @staticmethod
    def backward(ctx: Any, grad_hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, None]:
        return grad_hidden, grad_hidden.new_tensor(ctx.scale, dtype=torch.float32), None


# ---------------------------------------------------------------------------
# Runtime hooks on LoopAttention:
#   (1) Memory-safe chunked `_masked_attention_with_lse` (exact FP32 LSE, < 3 GiB @ 16K)
#   (2) Deterministic scheduled gold-microblock injection (`P2-0*` ONLY) OR
#       differentiable Round-2 routing supervision `L_route` (`M2-c`) / dense-comp warmup (`M2-d`)
#   (3) Per-layer / per-head telemetry (`omega`, `1-omega`, `lse_acc - lse_t`, `route_loss`, `cos(q1,q2)`)
# ---------------------------------------------------------------------------


@dataclass
class RowInjectionPlan:
    """Deterministic injection / `L_route` / `L_score_KL` supervision specification for a single training row."""

    active: bool = False  # Legacy P2-0* 1e6 replacement injection (ALWAYS False for M2-a/b/c/d!)
    route_active: bool = False  # M2-c differentiable Round-2 L_route supervision (A1/A2/A3 rows)
    is_task_bucket: bool = False  # True iff bucket in (A1, A2, A3)
    is_forked: bool = False
    target_is_round1: bool = False  # True for 1R arms, False for Loop arms (S_2)
    # Per-branch answer-query span [inj_start_in_branch, inj_end_in_branch) and gold microblocks
    branch_inj_spans: tuple[tuple[int, int], ...] = ()
    branch_gold_blocks: tuple[tuple[int, ...], ...] = ()  # Capped <= INJ_MAX_BLOCKS for legacy P2-0*
    branch_route_gold_blocks: tuple[tuple[int, ...], ...] = ()  # Full unique gold_microblocks for L_route
    branch_route_ignore_blocks: tuple[tuple[int, ...], ...] = ()  # Non-answer gold_para_microblocks excluded from L_route neg denom
    branch_valid_lens: tuple[int, ...] = ()  # Unpadded length of each branch (for exact causal key masking)
    s_fork: int = 0


class LayerTelemetryBuffer:
    """Stores per-microstep `(ga_idx, layer_idx, r_idx)` sufficient stats (immune to ckpt double-count & grad_accum overwrite)."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.lse_stats: dict[tuple[int, int, int], dict[str, Any]] = {}
        self.inj_stats: dict[tuple[int, int], tuple[int, int]] = {}  # (ga_idx, layer_idx) -> (injected_blocks, total_slots)
        self.route_stats: dict[tuple[int, int], tuple[float, float, int]] = {}  # (ga_idx, layer_idx) -> (loss_sum, hit_sum, valid_cnt)
        self.route_kl_rand_stats: dict[tuple[int, int], tuple[float, int]] = {}  # (ga_idx, layer_idx) -> (kl_sum, valid_cnt)
        self.route_kl_task_stats: dict[tuple[int, int], tuple[float, int]] = {}  # (ga_idx, layer_idx) -> (kl_sum, valid_cnt)
        self.route_shift_stats: dict[tuple[int, int], tuple[float, int]] = {}  # (ga_idx, layer_idx) -> (shift_sum, count)
        self.cos_stats: dict[tuple[int, int], tuple[float, int]] = {}  # (ga_idx, layer_idx) -> (cos_sum, count)
        self.cos_x_stats: dict[tuple[int, int], tuple[float, int]] = {}  # (ga_idx, layer_idx) -> (cos_X_sum, count)
        self.cos_r_stats: dict[tuple[int, int], tuple[float, int]] = {}  # (ga_idx, layer_idx) -> (cos_R_sum, count)

    def record_lse(
        self,
        ga_idx: int,
        layer_idx: int,
        r_idx: int,
        omega: torch.Tensor,  # [B, N_sub, H_q] FP32
        lse_diff: torch.Tensor,  # [B, N_sub, H_q] FP32 (lse_acc - lse_t)
        both_valid: torch.Tensor,  # [B, N_sub, H_q] bool
    ) -> None:
        if not bool(both_valid.any().item()):
            return
        with torch.no_grad():
            bv = both_valid
            valid_omega = omega[bv].float()
            valid_diff = lse_diff[bv].float()
            n_valid = int(valid_omega.numel())
            sum_1m = float((1.0 - valid_omega).sum().item())
            # Exact per-head sufficient statistics for exact pooling across grad_accum and ranks
            one_minus = (1.0 - omega.float()) * bv.float()
            head_sum_1m = one_minus.sum(dim=(0, 1)).detach().cpu().tolist()
            head_cnt = bv.float().sum(dim=(0, 1)).detach().cpu().tolist()
            # Cap stored sample vectors per (ga, layer, r); odd stride (`| 1`) is coprime with H_q=16 (fixes #61 Head-0 aliasing!)
            if n_valid > 4096:
                stride = max(1, n_valid // 4096) | 1
                samp_omega = valid_omega[::stride][:4096].detach().cpu()
                samp_diff = valid_diff[::stride][:4096].detach().cpu()
            else:
                samp_omega = valid_omega.detach().cpu()
                samp_diff = valid_diff.detach().cpu()
            self.lse_stats[(ga_idx, layer_idx, r_idx)] = {
                "count": n_valid,
                "sum_1_minus_omega": sum_1m,
                "head_sum_1_minus_omega": [float(x) for x in head_sum_1m],
                "head_count": [float(x) for x in head_cnt],
                "sample_omega": samp_omega,
                "sample_diff": samp_diff,
            }

    def record_injection(self, ga_idx: int, layer_idx: int, n_injected: int, n_slots: int) -> None:
        self.inj_stats[(ga_idx, layer_idx)] = (n_injected, n_slots)

    def record_route(self, ga_idx: int, layer_idx: int, loss_val: float, hit_rate: float, valid_cnt: int) -> None:
        if valid_cnt > 0:
            self.route_stats[(ga_idx, layer_idx)] = (
                float(loss_val) * float(valid_cnt),
                float(hit_rate) * float(valid_cnt),
                int(valid_cnt),
            )

    def record_route_kl_rand(self, ga_idx: int, layer_idx: int, kl_val: float, valid_cnt: int) -> None:
        if valid_cnt > 0:
            self.route_kl_rand_stats[(ga_idx, layer_idx)] = (float(kl_val) * float(valid_cnt), int(valid_cnt))

    def record_route_kl_task(self, ga_idx: int, layer_idx: int, kl_val: float, valid_cnt: int) -> None:
        if valid_cnt > 0:
            self.route_kl_task_stats[(ga_idx, layer_idx)] = (float(kl_val) * float(valid_cnt), int(valid_cnt))

    def record_route_shift(self, ga_idx: int, layer_idx: int, shift_val: float, count: int) -> None:
        if count > 0:
            self.route_shift_stats[(ga_idx, layer_idx)] = (float(shift_val) * float(count), int(count))

    def record_cos_q1_q2(self, ga_idx: int, layer_idx: int, cos_mean: float, count: int) -> None:
        if count > 0:
            self.cos_stats[(ga_idx, layer_idx)] = (float(cos_mean) * float(count), int(count))

    def record_cos_q1_q2_X(self, ga_idx: int, layer_idx: int, cos_mean: float, count: int) -> None:
        if count > 0:
            self.cos_x_stats[(ga_idx, layer_idx)] = (float(cos_mean) * float(count), int(count))

    def record_cos_q1_q2_R(self, ga_idx: int, layer_idx: int, cos_mean: float, count: int) -> None:
        if count > 0:
            self.cos_r_stats[(ga_idx, layer_idx)] = (float(cos_mean) * float(count), int(count))


def build_route_step_summary(
    telemetry: LayerTelemetryBuffer,
    *,
    device: torch.device,
) -> dict[str, float | int | None]:
    """Pool `route_loss`, `route_kl_{rand,task}`, `route_shift`, `route_top_hit_rate`, and `mean_cos_q1_q2{,_X,_R}` across ranks."""
    r_loss_sum = sum(v[0] for v in telemetry.route_stats.values())
    r_hit_sum = sum(v[1] for v in telemetry.route_stats.values())
    r_cnt = sum(v[2] for v in telemetry.route_stats.values())
    c_sum = sum(v[0] for v in telemetry.cos_stats.values())
    c_cnt = sum(v[1] for v in telemetry.cos_stats.values())
    cx_sum = sum(v[0] for v in telemetry.cos_x_stats.values())
    cx_cnt = sum(v[1] for v in telemetry.cos_x_stats.values())
    cr_sum = sum(v[0] for v in telemetry.cos_r_stats.values())
    cr_cnt = sum(v[1] for v in telemetry.cos_r_stats.values())
    kl_r_sum = sum(v[0] for v in telemetry.route_kl_rand_stats.values())
    kl_r_cnt = sum(v[1] for v in telemetry.route_kl_rand_stats.values())
    kl_t_sum = sum(v[0] for v in telemetry.route_kl_task_stats.values())
    kl_t_cnt = sum(v[1] for v in telemetry.route_kl_task_stats.values())
    sh_sum = sum(v[0] for v in telemetry.route_shift_stats.values())
    sh_cnt = sum(v[1] for v in telemetry.route_shift_stats.values())

    buf = torch.tensor(
        [
            float(r_loss_sum),
            float(r_hit_sum),
            float(r_cnt),
            float(c_sum),
            float(c_cnt),
            float(cx_sum),
            float(cx_cnt),
            float(cr_sum),
            float(cr_cnt),
            float(kl_r_sum),
            float(kl_r_cnt),
            float(kl_t_sum),
            float(kl_t_cnt),
            float(sh_sum),
            float(sh_cnt),
        ],
        device=device,
        dtype=torch.float64,
    )
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(buf, op=dist.ReduceOp.SUM)
    r_ls, r_hs, r_n, cs, cn, cxs, cxn, crs, crn, kl_rs, kl_rn, kl_ts, kl_tn, shs, shn = [
        float(x) for x in buf.cpu().tolist()
    ]
    return {
        "route_loss": round(r_ls / r_n, 6) if r_n > 0.0 else None,
        "route_top_hit_rate": round(r_hs / r_n, 6) if r_n > 0.0 else None,
        "route_valid_count": int(round(r_n)),
        "mean_cos_q1_q2": round(cs / cn, 6) if cn > 0.0 else None,
        "mean_cos_q1_q2_X": round(cxs / cxn, 6) if cxn > 0.0 else None,
        "mean_cos_q1_q2_R": round(crs / crn, 6) if crn > 0.0 else None,
        "route_kl_rand": round(kl_rs / kl_rn, 6) if kl_rn > 0.0 else None,
        "route_kl_rand_count": int(round(kl_rn)),
        "route_kl_task": round(kl_ts / kl_tn, 6) if kl_tn > 0.0 else None,
        "route_kl_task_count": int(round(kl_tn)),
        "route_shift": round(shs / shn, 6) if shn > 0.0 else None,
    }


def build_step_telemetry(
    loop_layers: Sequence[LoopAttention],
    telemetry: LayerTelemetryBuffer,
    *,
    num_heads: int,
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Aggregate exact sufficient statistics across all `grad_accum` microsteps and ranks.

    Returns `(omega_telemetry, telemetry)` where `omega_telemetry` matches `eval_p20_pilot.py`'s exact schema:
    `{"num_layers_mean_1_minus_omega_ge_015": int, "layers": {"3": {"count", "sum_1_minus_omega", "mean_1_minus_omega", ...}}}`.
    """
    n_layers = len(loop_layers)
    # Pack [n_layers, 2 + 2*num_heads]: [count, sum_1m, head_sum_1m..., head_cnt...]
    stats_buf = torch.zeros((n_layers, 2 + 2 * num_heads), device=device, dtype=torch.float64)
    local_omega_samples: list[list[torch.Tensor]] = [[] for _ in range(n_layers)]
    local_diff_samples: list[list[torch.Tensor]] = [[] for _ in range(n_layers)]

    for li, ll in enumerate(loop_layers):
        for (ga_i, lay_i, r_i), rec in telemetry.lse_stats.items():
            if lay_i == ll.layer_idx and r_i == 1:
                stats_buf[li, 0] += float(rec["count"])
                stats_buf[li, 1] += float(rec["sum_1_minus_omega"])
                for hi in range(min(num_heads, len(rec["head_sum_1_minus_omega"]))):
                    stats_buf[li, 2 + hi] += float(rec["head_sum_1_minus_omega"][hi])
                    stats_buf[li, 2 + num_heads + hi] += float(rec["head_count"][hi])
                local_omega_samples[li].append(rec["sample_omega"])
                local_diff_samples[li].append(rec["sample_diff"])

    inj_buf = torch.tensor(
        [
            float(sum(v[0] for v in telemetry.inj_stats.values())),
            float(sum(v[1] for v in telemetry.inj_stats.values())),
        ],
        device=device,
        dtype=torch.float64,
    )

    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(stats_buf, op=dist.ReduceOp.SUM)
        dist.all_reduce(inj_buf, op=dist.ReduceOp.SUM)

    stats_cpu = stats_buf.cpu()
    inj_num = float(inj_buf[0].item())
    inj_den = float(inj_buf[1].item())
    inj_frac = (inj_num / inj_den) if inj_den > 0.0 else 0.0

    qs5 = torch.tensor([0.1, 0.25, 0.5, 0.75, 0.9], dtype=torch.float32)
    qs3 = torch.tensor([0.1, 0.5, 0.9], dtype=torch.float32)

    layers_out: dict[str, dict[str, Any]] = {}
    per_layer_compat: dict[str, dict[str, Any]] = {}
    active_15_count = 0

    for li, ll in enumerate(loop_layers):
        # Gather merge_bias collectively across all ranks (handles both plain Tensor and FSDP2 DTensor)
        b_val = ll.merge_bias.detach()
        if hasattr(b_val, "full_tensor"):
            b_val = b_val.full_tensor()
        b_cpu = b_val.float().cpu()

        cnt = int(round(float(stats_cpu[li, 0].item())))
        sum_1m = float(stats_cpu[li, 1].item())
        mean_1m = (sum_1m / float(cnt)) if cnt > 0 else 0.0
        if cnt > 0 and mean_1m >= 0.15:
            active_15_count += 1

        entry: dict[str, Any] = {
            "count": cnt,
            "sum_1_minus_omega": round(sum_1m, 6),
            "mean_1_minus_omega": round(mean_1m, 6),
            "max_abs_b_h": round(float(b_cpu.abs().max().item()), 6),
            "mean_b_h": round(float(b_cpu.mean().item()), 6),
        }
        if cnt > 0:
            per_head_1m = []
            for hi in range(num_heads):
                h_sum = float(stats_cpu[li, 2 + hi].item())
                h_cnt = float(stats_cpu[li, 2 + num_heads + hi].item())
                per_head_1m.append(round((h_sum / h_cnt) if h_cnt > 0.0 else 0.0, 4))
            entry["per_head_mean_1_minus_omega"] = per_head_1m

            if local_omega_samples[li]:
                om_cat = torch.cat(local_omega_samples[li], dim=0).float()
                df_cat = torch.cat(local_diff_samples[li], dim=0).float()
                entry["one_minus_omega_p10_p50_p90"] = [
                    round(float(x), 5) for x in torch.quantile(1.0 - om_cat, qs3).tolist()
                ]
                entry["omega_quantiles"] = [round(float(x), 5) for x in torch.quantile(om_cat, qs5).tolist()]
                entry["lse_diff_p10_p50_p90"] = [round(float(x), 5) for x in torch.quantile(df_cat, qs3).tolist()]
                entry["lse_diff_quantiles"] = [round(float(x), 5) for x in torch.quantile(df_cat, qs5).tolist()]
            else:
                entry["one_minus_omega_p10_p50_p90"] = [0.0, 0.0, 0.0]
                entry["omega_quantiles"] = [0.0, 0.0, 0.0, 0.0, 0.0]
                entry["lse_diff_p10_p50_p90"] = [0.0, 0.0, 0.0]
                entry["lse_diff_quantiles"] = [0.0, 0.0, 0.0, 0.0, 0.0]

        layers_out[str(ll.layer_idx)] = entry
        per_layer_compat[f"L{ll.layer_idx}"] = entry

    omega_telemetry = {
        "num_layers_mean_1_minus_omega_ge_015": active_15_count,
        "layers": layers_out,
    }
    tel_payload = {
        "num_layers_active_15": active_15_count,
        "num_layers_mean_1_minus_omega_ge_015": active_15_count,
        "injection_fraction": round(inj_frac, 5),
        "per_layer": per_layer_compat,
        "layers": layers_out,
    }
    return omega_telemetry, tel_payload


def _compute_route_loss_and_hit_rate(
    *,
    q_2_route: torch.Tensor,  # [B, H_q, n_sub, d_h] (q_tilde_1, rms_q1, q_norm.weight detached; delta_q & lam attached)
    k_full_det: torch.Tensor,  # [B, H_kv, seq_len_k, d_h] detached rotated keys
    avail_mask: torch.Tensor,  # [B, H_kv, n_sub, num_blocks] bool (exact C(i) \ S_1)
    s2_mask: torch.Tensor,  # [B, H_kv, n_sub, num_blocks] bool (selected S_2)
    q_local_pos: torch.Tensor,  # [n_sub] long
    branch_inj_spans: tuple[tuple[int, int], ...],
    branch_route_gold_blocks: tuple[tuple[int, ...], ...],
    r_block: int,
    scaling: float,
    num_kv_heads: int,
    num_kv_groups: int,
    q_chunk_size: int = 64,
    branch_route_ignore_blocks: tuple[tuple[int, ...], ...] = (),
) -> tuple[torch.Tensor | None, float, int]:
    """Compute exact FP32 differentiable Round-2 routing loss `L_route` over `C(i) \\ S_1` & Top-B_2 hit rate.

    For each branch and answer-query position `q in [inj_s, inj_e)` with non-empty missed gold set
    `G_miss = gold_microblocks & (C(i) \\ S_1)`:
      - `s_2[h_kv, q, blk] = mean_{g in G} max_{t in blk} (q_2_route[h_kv, g, q] . k_full_det[h_kv, t] * scaling)`
      - Optional `branch_route_ignore_blocks` (`gold_para_microblocks \\ gold_microblocks`, `P1-6`) are masked OUT
        of the negative denominator `avail_denom = avail_sub & (~ignore_blk_mask)` so `L_route` NEVER penalizes
        `q_2` for attending to gold paragraph titles or bridge entities while keeping `G_miss <= avail_denom`.
      - `L_route = mean_{valid (h_kv, q)} [ logsumexp(s_2[avail_denom]) - logsumexp(s_2[G_miss]) ]`
    Only valid `(h_kv, q)` rows enter `logsumexp` (via boolean indexing `s_avail[vr]`), guaranteeing zero NaNs
    in both forward and backward even when `G_miss` is empty on some or all positions.
    """
    bsz, _, n_sub, d_h = q_2_route.shape
    seq_len_k = k_full_det.shape[2]
    num_blocks = avail_mask.shape[-1]
    padded_len = num_blocks * r_block

    total_loss_sum: torch.Tensor | None = None
    total_valid = 0
    total_hits = 0.0

    for b_idx in range(min(bsz, len(branch_route_gold_blocks))):
        g_blocks = branch_route_gold_blocks[b_idx]
        if not g_blocks:
            continue
        inj_s, inj_e = branch_inj_spans[b_idx]
        q_mask = (q_local_pos >= inj_s) & (q_local_pos < inj_e)
        if not bool(q_mask.any().item()):
            continue
        q_rows = torch.nonzero(q_mask, as_tuple=False).squeeze(-1)
        valid_blks = sorted({int(gb) for gb in g_blocks if 0 <= int(gb) < num_blocks})
        if not valid_blks:
            continue

        gold_blk_mask = torch.zeros(num_blocks, device=avail_mask.device, dtype=torch.bool)
        gold_blk_mask[torch.tensor(valid_blks, device=avail_mask.device, dtype=torch.long)] = True

        avail_sub = avail_mask[b_idx][:, q_rows, :]  # [H_kv, n_q, num_blocks]
        s2_sub = s2_mask[b_idx][:, q_rows, :]  # [H_kv, n_q, num_blocks]
        g_miss = avail_sub & gold_blk_mask[None, None, :]  # [H_kv, n_q, num_blocks]
        # P1-6: mask non-answer gold-paragraph blocks OUT of negative denominator (strictly disjoint from gold_blk_mask)
        ign_blocks = branch_route_ignore_blocks[b_idx] if b_idx < len(branch_route_ignore_blocks) else ()
        valid_ign = sorted(
            {int(ib) for ib in ign_blocks if 0 <= int(ib) < num_blocks and not bool(gold_blk_mask[int(ib)].item())}
        )
        if valid_ign:
            ignore_blk_mask = torch.zeros(num_blocks, device=avail_mask.device, dtype=torch.bool)
            ignore_blk_mask[torch.tensor(valid_ign, device=avail_mask.device, dtype=torch.long)] = True
            avail_denom = avail_sub & (~ignore_blk_mask[None, None, :])
        else:
            avail_denom = avail_sub
        valid_row = g_miss.any(dim=-1) & avail_denom.any(dim=-1)  # [H_kv, n_q]
        if not bool(valid_row.any().item()):
            continue

        with torch.no_grad():
            hits = (s2_sub & g_miss).any(dim=-1)
            total_hits += float(hits[valid_row].float().sum().item())

        q_b = q_2_route[b_idx, :, q_rows, :].view(num_kv_heads, num_kv_groups, int(q_rows.numel()), d_h)
        k_b = k_full_det[b_idx].float()  # [H_kv, seq_len_k, d_h]
        if padded_len > seq_len_k:
            k_b = F.pad(k_b, (0, 0, 0, padded_len - seq_len_k), value=0.0)
            tok_pad_mask = torch.arange(padded_len, device=k_b.device) >= seq_len_k
        else:
            tok_pad_mask = None

        n_q = int(q_rows.numel())
        for c0 in range(0, n_q, q_chunk_size):
            c1 = min(c0 + q_chunk_size, n_q)
            vr = valid_row[:, c0:c1]  # [H_kv, q_c]
            if not bool(vr.any().item()):
                continue
            q_c = q_b[:, :, c0:c1, :].float() * scaling  # [H_kv, G, q_c, d_h]
            qk = torch.matmul(q_c, k_b.unsqueeze(1).transpose(-2, -1))  # [H_kv, G, q_c, padded_len]
            if tok_pad_mask is not None:
                qk = qk.masked_fill(tok_pad_mask[None, None, None, :], float("-inf"))
            # Exact block max over r_block tokens, averaged across GQA query group
            s_2_c = qk.view(num_kv_heads, num_kv_groups, c1 - c0, num_blocks, r_block).max(dim=-1).values.mean(dim=1)
            s_avail = s_2_c.masked_fill(~avail_denom[:, c0:c1, :], float("-inf"))
            s_gmiss = s_2_c.masked_fill(~g_miss[:, c0:c1, :], float("-inf"))
            s_avail_v = s_avail[vr]  # [N_valid_c, num_blocks]
            s_gmiss_v = s_gmiss[vr]  # [N_valid_c, num_blocks]
            loss_v = torch.logsumexp(s_avail_v, dim=-1) - torch.logsumexp(s_gmiss_v, dim=-1)
            c_sum = loss_v.sum()
            total_loss_sum = c_sum if total_loss_sum is None else (total_loss_sum + c_sum)
            total_valid += int(loss_v.numel())

    if total_loss_sum is None or total_valid == 0:
        return None, 0.0, 0
    return total_loss_sum / float(total_valid), total_hits / float(total_valid), total_valid


def _sample_route_kl_rand_positions(
    *,
    q_local_pos: torch.Tensor,  # [n_sub] long
    s_fork: int,
    inj_span: tuple[int, int] | None,
    max_rand: int,
    min_pos: int,
    min_remote_pos: int,
    rng_seed: int,
    avail_b: torch.Tensor | None = None,  # [H_kv, n_sub, num_blocks] bool or None
    max_local_pos: int | None = None,  # Optional unpadded branch valid length guard (#110)
) -> torch.Tensor:
    """Deterministically sample `<= max_rand` non-answer query row indices with `q_abs >= max(min_pos, min_remote_pos)`."""
    if max_rand <= 0 or q_local_pos.numel() == 0:
        return torch.empty(0, device=q_local_pos.device, dtype=torch.long)
    pos_list = q_local_pos.detach().cpu().tolist()
    avail_any: list[bool] | None = (
        avail_b.any(dim=(0, 2)).detach().cpu().tolist() if avail_b is not None else None
    )
    eff_min = max(int(min_pos), int(min_remote_pos))
    elig: list[int] = []
    for j, lp in enumerate(pos_list):
        lp_i = int(lp)
        if max_local_pos is not None and lp_i >= int(max_local_pos):
            continue
        if (s_fork + lp_i) < eff_min:
            continue
        if inj_span is not None and (inj_span[0] <= lp_i < inj_span[1]):
            continue
        if avail_any is not None and not avail_any[j]:
            continue
        elig.append(j)
    if not elig:
        return torch.empty(0, device=q_local_pos.device, dtype=torch.long)
    if len(elig) > max_rand:
        rng = random.Random(int(rng_seed))
        chosen = sorted(rng.sample(elig, int(max_rand)))
    else:
        chosen = elig
    return torch.tensor(chosen, device=q_local_pos.device, dtype=torch.long)


@torch.no_grad()
def _compute_exact_block_attn_mass(
    *,
    q_sel: torch.Tensor,  # [H_kv, G, n_q, d_h]
    k_b: torch.Tensor,  # [H_kv, seq_len_k, d_h]
    q_abs_pos: torch.Tensor,  # [n_q] long
    r_block: int,
    num_blocks: int,
    scaling: float,
    valid_k_len: int | None = None,
    q_chunk_size: int = 32,
) -> torch.Tensor:
    """Compute exact causal FP32 full-prefix QK microblock attention mass `[H_kv, n_q, num_blocks]`."""
    h_kv, g_grp, n_q, _ = q_sel.shape
    seq_len_k = k_b.shape[1]
    padded_len = num_blocks * r_block
    k_f = k_b.float()  # [H_kv, seq_len_k, d_h]
    k_pos = torch.arange(seq_len_k, device=k_b.device, dtype=torch.long)
    pad_right = padded_len - seq_len_k

    chunks: list[torch.Tensor] = []
    for c0 in range(0, n_q, q_chunk_size):
        c1 = min(c0 + q_chunk_size, n_q)
        q_c = q_sel[:, :, c0:c1, :].float() * scaling  # [H_kv, G, q_c, d_h]
        qk = torch.matmul(q_c, k_f.unsqueeze(1).transpose(-2, -1))  # [H_kv, G, q_c, seq_len_k]
        disallowed = k_pos[None, :] > q_abs_pos[c0:c1, None]  # [q_c, seq_len_k]
        if valid_k_len is not None and valid_k_len < seq_len_k:
            disallowed = disallowed | (k_pos[None, :] >= int(valid_k_len))
        qk = qk.masked_fill(disallowed[None, None, :, :], float("-inf"))
        probs = F.softmax(qk, dim=-1)  # [H_kv, G, q_c, seq_len_k]
        if pad_right > 0:
            probs = F.pad(probs, (0, pad_right), value=0.0)
        blk_mass_c = probs.view(h_kv, g_grp, c1 - c0, num_blocks, r_block).sum(dim=-1).mean(dim=1)
        chunks.append(blk_mass_c)
    return torch.cat(chunks, dim=1) if chunks else torch.zeros((h_kv, 0, num_blocks), device=k_b.device, dtype=torch.float32)


def _accumulate_complement_kl(
    *,
    q_sel_route: torch.Tensor,  # [H_kv, G, n_q, d_h] (bridge-only grad graph!)
    k_b_pad: torch.Tensor,  # [H_kv, padded_len, d_h] FP32 detached
    tok_pad_mask: torch.Tensor | None,
    avail_sub: torch.Tensor,  # [H_kv, n_q, num_blocks] bool (C(i) \ S_1)
    teacher_blk_mass: torch.Tensor,  # [H_kv, n_q, num_blocks] FP32 (no_grad)
    r_block: int,
    num_blocks: int,
    scaling: float,
    min_comp_mass: float = 1e-4,
    gold_blk_mask: torch.Tensor | None = None,
    min_gold_mass: float = 0.05,
    q_chunk_size: int = 32,
    q_abs_pos: torch.Tensor | None = None,
    valid_k_len: int | None = None,
) -> tuple[torch.Tensor | None, int]:
    """NaN-free FP32 KL(y_teacher || pi_2_route) on `C(i) \\ S_1`, matching GQA per-head softmax order.

    Computes exact log-space per-head causal token softmax -> per-block sum (`logsumexp` over `r_block`) ->
    arithmetic mixture across `G` GQA heads (`logsumexp` over `G`), then renormalizes over `C(i) \\ S_1`
    so that `q_2 === q_1` yields exact `KL == 0.0 (< 1e-6)` and `0.0` gradient!
    Uses `KL(y || softmax(s_avail)) = sum(y log y) + logsumexp(s_avail) - sum(y * s_raw)` on finite `s_raw`
    so `y_t = 0` outside `C(i) \\ S_1` NEVER multiplies `-inf` in forward or backward.
    """
    h_kv, g_grp, n_q, _ = q_sel_route.shape
    if n_q == 0:
        return None, 0

    with torch.no_grad():
        t_mass = teacher_blk_mass.float().clamp_min(0.0)
        comp_blk = torch.where(avail_sub, t_mass, torch.zeros_like(t_mass))
        comp_tot = comp_blk.sum(dim=-1)  # [H_kv, n_q]
        valid_row = (comp_tot >= float(min_comp_mass)) & avail_sub.any(dim=-1)
        if gold_blk_mask is not None:
            g_miss = avail_sub & gold_blk_mask[None, None, :]
            gold_mass = torch.where(g_miss, t_mass, torch.zeros_like(t_mass)).sum(dim=-1)
            valid_row = valid_row & (gold_mass >= float(min_gold_mass))

    if not bool(valid_row.any().item()):
        return None, 0

    padded_len = num_blocks * r_block
    k_pos_pad = torch.arange(padded_len, device=k_b_pad.device, dtype=torch.long)
    log_g = math.log(float(g_grp))

    kl_sum: torch.Tensor | None = None
    valid_cnt = 0
    for c0 in range(0, n_q, q_chunk_size):
        c1 = min(c0 + q_chunk_size, n_q)
        vr = valid_row[:, c0:c1]  # [H_kv, q_c]
        if not bool(vr.any().item()):
            continue
        with torch.no_grad():
            y_t = comp_blk[:, c0:c1, :][vr] / comp_tot[:, c0:c1][vr].unsqueeze(-1)  # [N_v, num_blocks]
            neg_h_y = torch.where(
                y_t > 0.0,
                y_t * torch.log(y_t.clamp_min(1e-30)),
                torch.zeros_like(y_t),
            ).sum(dim=-1)
        q_c = q_sel_route[:, :, c0:c1, :].float() * scaling  # [H_kv, G, q_c, d_h]
        qk = torch.matmul(q_c, k_b_pad.unsqueeze(1).transpose(-2, -1))  # [H_kv, G, q_c, padded_len]

        # Exact causal + valid-length + pad masking matching `_compute_exact_block_attn_mass`
        disallowed = torch.zeros((c1 - c0, padded_len), device=k_b_pad.device, dtype=torch.bool)
        if tok_pad_mask is not None:
            disallowed = disallowed | tok_pad_mask[None, :]
        if q_abs_pos is not None:
            disallowed = disallowed | (k_pos_pad[None, :] > q_abs_pos[c0:c1, None])
        if valid_k_len is not None and int(valid_k_len) < padded_len:
            disallowed = disallowed | (k_pos_pad[None, :] >= int(valid_k_len))

        row_has_tok = (~disallowed).any(dim=-1, keepdim=True)  # [q_c, 1]
        safe_disallowed = disallowed & row_has_tok
        qk_masked = qk.masked_fill(safe_disallowed[None, None, :, :], float("-inf"))
        log_probs_tok = F.log_softmax(qk_masked, dim=-1)  # [H_kv, G, q_c, padded_len]
        log_probs_blk = log_probs_tok.view(h_kv, g_grp, c1 - c0, num_blocks, r_block)

        # Guard blocks with zero valid tokens before logsumexp so backward NEVER sees all -inf!
        blk_has_tok = (~disallowed).view(c1 - c0, num_blocks, r_block).any(dim=-1, keepdim=True)  # [q_c, num_blocks, 1]
        safe_lp_blk = torch.where(blk_has_tok[None, None, :, :, :], log_probs_blk, torch.zeros_like(log_probs_blk))
        log_blk_g = torch.logsumexp(safe_lp_blk, dim=-1)  # [H_kv, G, q_c, num_blocks] (100% finite)
        s_2_c = torch.logsumexp(log_blk_g, dim=1) - log_g  # [H_kv, q_c, num_blocks] exact log arithmetic mixture

        s_avail_v = s_2_c.masked_fill(~avail_sub[:, c0:c1, :], float("-inf"))[vr]  # [N_v, num_blocks]
        s_raw_v = s_2_c[vr]  # 100% finite everywhere!
        ce_v = torch.logsumexp(s_avail_v, dim=-1) - (y_t * s_raw_v).sum(dim=-1)
        kl_v = (neg_h_y + ce_v).clamp_min(0.0)
        c_sum = kl_v.sum()
        kl_sum = c_sum if kl_sum is None else (kl_sum + c_sum)
        valid_cnt += int(kl_v.numel())
    return kl_sum, valid_cnt


def _compute_route_score_kl(
    *,
    q_2_route: torch.Tensor,  # [B, H_q, n_sub, d_h] (bridge-only grad graph)
    q_1_det: torch.Tensor,  # [B, H_q, n_sub, d_h] detached Round-1 rotated queries
    k_full_det: torch.Tensor,  # [B, H_kv, seq_len_k, d_h] detached rotated keys
    avail_mask: torch.Tensor,  # [B, H_kv, n_sub, num_blocks] bool (C(i) \ S_1)
    q_local_pos: torch.Tensor,  # [n_sub] long
    plan: RowInjectionPlan,
    layer_idx: int,
    r_block: int,
    n_sink: int,
    w_local: int,
    scaling: float,
    num_kv_heads: int,
    num_kv_groups: int,
    teacher_mode: str = "self_exact",
    teacher_cache: dict[str, Any] | None = None,
    rand_queries: int = 32,
    task_mult: float = 10.0,
    min_pos: int = 256,
    min_comp_mass: float = 1e-4,
    task_min_gold_mass: float = 0.05,
    rng_seed_base: int = 0,
    q_chunk_size: int = 32,
) -> tuple[torch.Tensor | None, float | None, int, float | None, int]:
    """RecSA-grounded Score-Side Complement KL `L_score_KL` strictly on `{bridge_A, bridge_Bq/P, lambda_q}`.

    Per `#102` (zero conflict with `L_route`):
      - `teacher_mode == "self_exact"`: applies KL ONLY on random non-answer positions `R` (anchoring `q_2`
        onto the QK manifold across all buckets including `R1/R2`), excluding task positions `X` so same-layer
        `q_1` never pulls `q_2` back against `L_route`!
      - `teacher_mode == "teacher_ckpt"`: applies KL on `R` (same-layer frozen teacher mass) AND `X`
        (`task_mult` weighted, deep-layer pooled teacher mass `L15..L31`, filtered to rows where teacher places
        `>= task_min_gold_mass` on `G_gold \\ S_1`).
    """
    bsz, _, _, d_h = q_2_route.shape
    seq_len_k = k_full_det.shape[2]
    num_blocks = avail_mask.shape[-1]
    padded_len = num_blocks * r_block
    min_remote_pos = int(n_sink) + int(w_local) + int(r_block)

    rand_kl_sum: torch.Tensor | None = None
    rand_valid_cnt = 0
    task_kl_sum: torch.Tensor | None = None
    task_valid_cnt = 0

    for b_idx in range(bsz):
        k_b = k_full_det[b_idx].float()  # [H_kv, seq_len_k, d_h]
        if padded_len > seq_len_k:
            k_b_pad = F.pad(k_b, (0, 0, 0, padded_len - seq_len_k), value=0.0)
            tok_pad_mask: torch.Tensor | None = torch.arange(padded_len, device=k_b.device) >= seq_len_k
        else:
            k_b_pad = k_b
            tok_pad_mask = None

        valid_k_len = (
            plan.s_fork + int(plan.branch_valid_lens[b_idx])
            if b_idx < len(plan.branch_valid_lens)
            else seq_len_k
        )
        inj_span = (
            plan.branch_inj_spans[b_idx]
            if (plan.is_task_bucket and b_idx < len(plan.branch_inj_spans))
            else None
        )

        # --- (1) Random non-answer positions R (ALL buckets, both self_exact and teacher_ckpt) ---
        cached_r = (
            teacher_cache.get("rand", {}).get((layer_idx, b_idx))
            if (teacher_mode == "teacher_ckpt" and teacher_cache is not None)
            else None
        )
        if cached_r is not None:
            q_rows_r, t_mass_r = cached_r
            q_rows_r = q_rows_r.to(device=q_2_route.device, dtype=torch.long)
            t_mass_r = t_mass_r.to(device=q_2_route.device, dtype=torch.float32)
        else:
            q_rows_r = _sample_route_kl_rand_positions(
                q_local_pos=q_local_pos,
                s_fork=plan.s_fork,
                inj_span=inj_span,
                max_rand=rand_queries,
                min_pos=min_pos,
                min_remote_pos=min_remote_pos,
                rng_seed=int(rng_seed_base) + layer_idx * 997 + b_idx * 31,
                avail_b=avail_mask[b_idx],
                max_local_pos=(int(plan.branch_valid_lens[b_idx]) if b_idx < len(plan.branch_valid_lens) else None),
            )
            if q_rows_r.numel() > 0:
                q1_r = q_1_det[b_idx, :, q_rows_r, :].view(num_kv_heads, num_kv_groups, int(q_rows_r.numel()), d_h)
                t_mass_r = _compute_exact_block_attn_mass(
                    q_sel=q1_r,
                    k_b=k_full_det[b_idx],
                    q_abs_pos=plan.s_fork + q_local_pos[q_rows_r],
                    r_block=r_block,
                    num_blocks=num_blocks,
                    scaling=scaling,
                    valid_k_len=valid_k_len,
                    q_chunk_size=q_chunk_size,
                )
            else:
                t_mass_r = None

        if q_rows_r.numel() > 0 and t_mass_r is not None:
            q2_r = q_2_route[b_idx, :, q_rows_r, :].view(num_kv_heads, num_kv_groups, int(q_rows_r.numel()), d_h)
            r_sum_b, r_cnt_b = _accumulate_complement_kl(
                q_sel_route=q2_r,
                k_b_pad=k_b_pad,
                tok_pad_mask=tok_pad_mask,
                avail_sub=avail_mask[b_idx][:, q_rows_r, :],
                teacher_blk_mass=t_mass_r,
                r_block=r_block,
                num_blocks=num_blocks,
                scaling=scaling,
                min_comp_mass=min_comp_mass,
                gold_blk_mask=None,
                q_chunk_size=q_chunk_size,
                q_abs_pos=plan.s_fork + q_local_pos[q_rows_r],
                valid_k_len=valid_k_len,
            )
            if r_sum_b is not None and r_cnt_b > 0:
                rand_kl_sum = r_sum_b if rand_kl_sum is None else (rand_kl_sum + r_sum_b)
                rand_valid_cnt += r_cnt_b

        # --- (2) Task answer-query positions X (ONLY when external frozen teacher_ckpt provides deep multi-hop mass!) ---
        if (
            teacher_mode == "teacher_ckpt"
            and teacher_cache is not None
            and plan.is_task_bucket
            and b_idx < len(plan.branch_route_gold_blocks)
        ):
            g_blocks = plan.branch_route_gold_blocks[b_idx]
            cached_t = teacher_cache.get("task_deep", {}).get(b_idx)
            if g_blocks and cached_t is not None:
                q_rows_t, t_mass_t = cached_t
                valid_blks = sorted({int(gb) for gb in g_blocks if 0 <= int(gb) < num_blocks})
                if q_rows_t.numel() > 0 and valid_blks:
                    q_rows_t = q_rows_t.to(device=q_2_route.device, dtype=torch.long)
                    t_mass_t = t_mass_t.to(device=q_2_route.device, dtype=torch.float32)
                    gold_blk_mask = torch.zeros(num_blocks, device=avail_mask.device, dtype=torch.bool)
                    gold_blk_mask[torch.tensor(valid_blks, device=avail_mask.device, dtype=torch.long)] = True
                    q2_t = q_2_route[b_idx, :, q_rows_t, :].view(
                        num_kv_heads, num_kv_groups, int(q_rows_t.numel()), d_h
                    )
                    t_sum_b, t_cnt_b = _accumulate_complement_kl(
                        q_sel_route=q2_t,
                        k_b_pad=k_b_pad,
                        tok_pad_mask=tok_pad_mask,
                        avail_sub=avail_mask[b_idx][:, q_rows_t, :],
                        teacher_blk_mass=t_mass_t,
                        r_block=r_block,
                        num_blocks=num_blocks,
                        scaling=scaling,
                        min_comp_mass=min_comp_mass,
                        gold_blk_mask=gold_blk_mask,
                        min_gold_mass=task_min_gold_mass,
                        q_chunk_size=q_chunk_size,
                        q_abs_pos=plan.s_fork + q_local_pos[q_rows_t],
                        valid_k_len=valid_k_len,
                    )
                    if t_sum_b is not None and t_cnt_b > 0:
                        task_kl_sum = t_sum_b if task_kl_sum is None else (task_kl_sum + t_sum_b)
                        task_valid_cnt += t_cnt_b

    denom = float(rand_valid_cnt) + float(task_mult) * float(task_valid_cnt)
    if denom <= 0.0:
        return None, None, 0, None, 0

    total_num: torch.Tensor | None = None
    if rand_kl_sum is not None and rand_valid_cnt > 0:
        total_num = rand_kl_sum
    if task_kl_sum is not None and task_valid_cnt > 0:
        scaled_t = float(task_mult) * task_kl_sum
        total_num = scaled_t if total_num is None else (total_num + scaled_t)
    assert total_num is not None
    total_kl = total_num / denom
    rand_mean = float(rand_kl_sum.detach().item()) / float(rand_valid_cnt) if (rand_kl_sum is not None and rand_valid_cnt > 0) else None
    task_mean = float(task_kl_sum.detach().item()) / float(task_valid_cnt) if (task_kl_sum is not None and task_valid_cnt > 0) else None
    return total_kl, rand_mean, rand_valid_cnt, task_mean, task_valid_cnt


def _compute_route_shift_loss(
    q_normed_2_f: torch.Tensor,  # [B, n_sub, H_q, d_h] FP32 (bridge-only grad graph, pre-RoPE)
    q_normed_1_det_f: torch.Tensor,  # [B, n_sub, H_q, d_h] FP32 detached (pre-RoPE)
) -> tuple[torch.Tensor | None, int]:
    """RecSA Eq. (7) anti-shift guard: penalize constant DC shift `||mean_q(delta_q)||^2 / mean_q(||q_1||^2)`."""
    if q_normed_2_f.shape[1] < 2:
        return None, 0
    dq = q_normed_2_f - q_normed_1_det_f
    mean_dq = dq.mean(dim=1)  # [B, H_q, d_h]
    num = mean_dq.pow(2).sum(dim=-1)  # [B, H_q]
    den = q_normed_1_det_f.pow(2).sum(dim=-1).mean(dim=1).clamp_min(1e-6)  # [B, H_q]
    return (num / den).mean(), int(num.numel())


def dense_sdpa_masked_attention(
    m: LoopAttention,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    valid_mask: torch.Tensor,
    external_additive_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """O(N)-memory FlashAttention-2 / Memory-Efficient SDPA for `mode='dense', num_rounds=1` (`lse` unused)."""
    bsz, _, seq_len_q, _ = q.shape
    seq_len_k = k.shape[2]
    g = m.num_key_value_groups
    k_rep = k.repeat_interleave(g, dim=1) if g > 1 else k
    v_rep = v.repeat_interleave(g, dim=1) if g > 1 else v

    use_causal_fast = False
    if (
        external_additive_mask is None
        and seq_len_q == seq_len_k
        and valid_mask.ndim == 4
        and valid_mask.shape == (1, 1, seq_len_q, seq_len_k)
    ):
        if seq_len_q <= 256:
            idx = torch.arange(seq_len_q, device=valid_mask.device)
            use_causal_fast = bool(torch.equal(valid_mask[0, 0], idx.unsqueeze(0) <= idx.unsqueeze(1)))
        else:
            use_causal_fast = bool(
                valid_mask[0, 0, 0, 0].item()
                and valid_mask[0, 0, -1, -1].item()
                and valid_mask[0, 0, -1, 0].item()
                and (not valid_mask[0, 0, 0, -1].item())
            )

    if use_causal_fast:
        attn_out = F.scaled_dot_product_attention(
            q, k_rep, v_rep, attn_mask=None, is_causal=True, scale=m.scaling
        )
    elif external_additive_mask is None and seq_len_q == 1 and bool(valid_mask.all().item()):
        attn_out = F.scaled_dot_product_attention(
            q, k_rep, v_rep, attn_mask=None, is_causal=False, scale=m.scaling
        )
    else:
        if valid_mask.ndim == 5:
            vm4 = valid_mask.reshape(
                valid_mask.shape[0], valid_mask.shape[1] * valid_mask.shape[2], seq_len_q, seq_len_k
            ).bool()
        else:
            vm4 = valid_mask.bool()
            if vm4.shape[1] == m.num_key_value_heads and g > 1 and m.num_key_value_heads > 1:
                vm4 = vm4.repeat_interleave(g, dim=1)

        pad_k = ((seq_len_k + 7) // 8) * 8
        if external_additive_mask is not None:
            ext = external_additive_mask.to(device=q.device, dtype=torch.float32)
            vm4 = vm4 & (ext > -1e4)
            any_valid = vm4.any(dim=-1, keepdim=True)
            ext_b = ext.expand_as(vm4)
            add_f32 = torch.where(vm4, ext_b, torch.full_like(ext_b, float("-inf")))
            safe_f32 = torch.where(any_valid, add_f32, torch.zeros_like(add_f32))
            buf = torch.zeros((*vm4.shape[:-1], pad_k), device=q.device, dtype=q.dtype)
            buf[..., :seq_len_k] = safe_f32.to(dtype=q.dtype)
            safe_add = buf[..., :seq_len_k]
        else:
            any_valid = vm4.any(dim=-1, keepdim=True)
            buf = torch.zeros((*vm4.shape[:-1], pad_k), device=q.device, dtype=q.dtype)
            buf[..., :seq_len_k].masked_fill_(~vm4 & any_valid, float("-inf"))
            safe_add = buf[..., :seq_len_k]

        attn_out = F.scaled_dot_product_attention(
            q, k_rep, v_rep, attn_mask=safe_add, is_causal=False, scale=m.scaling
        )
        if not bool(any_valid.all().item()):
            attn_out = attn_out * any_valid.to(dtype=attn_out.dtype)

    attn_out = attn_out.transpose(1, 2).contiguous()
    lse_dummy = torch.zeros((bsz, seq_len_q, m.num_attention_heads), device=q.device, dtype=torch.float32)
    return attn_out, lse_dummy


def install_p20_loop_hooks(
    loop_layers: Sequence[LoopAttention],
    telemetry: LayerTelemetryBuffer,
    *,
    attn_chunk_q: int = 512,
    attn_chunk_threshold: int = 2_097_152,
) -> dict[str, Any]:
    """Attach chunked exact sparse attention, `P2-0*` injection / `M2-c` `L_route` + `L_score_KL` + `L_shift`, and telemetry."""
    state: dict[str, Any] = {
        "plan": RowInjectionPlan(),
        "capture_telemetry": False,
        "ga_idx": 0,
        "step": 1,
        "seed": 42,
        "route_grad_scale": 0.0,
        "route_kl_grad_scale": 0.0,
        "route_shift_grad_scale": 0.0,
        "route_kl_teacher": "self_exact",
        "route_kl_rand_queries": 32,
        "route_kl_task_mult": 10.0,
        "route_kl_min_pos": 256,
        "route_kl_min_comp_mass": 1e-4,
        "route_kl_task_min_gold_mass": 0.05,
        "teacher_cache": None,
        "dense_comp_active": False,
    }

    def _need_route_graph(plan: RowInjectionPlan) -> bool:
        return bool(
            plan.route_active
            or float(state.get("route_kl_grad_scale", 0.0)) > 0.0
            or float(state.get("route_shift_grad_scale", 0.0)) > 0.0
        )

    for mod in loop_layers:
        orig_masked_attn = mod._masked_attention_with_lse
        orig_select_topk = mod._select_topk_blocks
        orig_lse_merge = mod._lse_merge
        orig_update_query = mod._update_query
        orig_compute_bridge = mod._compute_bridge_latent

        # Track per-forward call state deterministically (re-initialized by forward_pre_hook on every forward & ckpt recompute)
        mod._p20_fwd_state = {  # type: ignore[attr-defined]
            "call_idx": 0,
            "is_branch": False,
            "keep_cols": None,
            "has_false_cols": False,
            "k_full_detached": None,
            "c_route": None,
            "q_1_detached": None,
            "q_2_route": None,
            "route_loss": None,
            "route_kl_loss": None,
            "route_shift_loss": None,
        }

        def _pre_hook(module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            plan: RowInjectionPlan = state["plan"]
            prefix_kv = kwargs.get("prefix_kv", None)
            keep_mask = kwargs.get("keep_mask", None)
            is_branch = (prefix_kv is not None) or (plan.s_fork == 0)
            keep_cols = None
            has_false_cols = False
            # `one_shot_sparse` (`P2-0d`, `M2-a`, `M2-b`) & `dense` (`M2-dense`) run over ALL M branch tokens
            if getattr(module, "mode", None) not in ("one_shot_sparse", "dense") and keep_mask is not None and is_branch:
                km = keep_mask.bool()
                if km.any():
                    if km.all():
                        keep_cols = None
                    else:
                        keep_cols = torch.nonzero(km.any(dim=0), as_tuple=False).squeeze(-1)
                        has_false_cols = bool((~km).any().item())
            module._p20_fwd_state = {  # type: ignore[attr-defined]
                "call_idx": 0,
                "is_branch": is_branch,
                "keep_cols": keep_cols,
                "has_false_cols": has_false_cols,
                "k_full_detached": None,
                "c_route": None,
                "q_1_detached": None,
                "q_2_route": None,
                "route_loss": None,
                "route_kl_loss": None,
                "route_shift_loss": None,
            }

        def _post_hook(module: nn.Module, args: tuple[Any, ...], output: Any) -> Any:
            fstate = module._p20_fwd_state  # type: ignore[attr-defined]
            rl = fstate.get("route_loss", None)
            kl = fstate.get("route_kl_loss", None)
            sh = fstate.get("route_shift_loss", None)
            fstate["route_loss"] = None
            fstate["route_kl_loss"] = None
            fstate["route_shift_loss"] = None
            fstate["c_route"] = None
            fstate["q_1_detached"] = None
            fstate["q_2_route"] = None
            fstate["k_full_detached"] = None

            w_route = float(state.get("route_grad_scale", 0.0))
            w_kl = float(state.get("route_kl_grad_scale", 0.0))
            w_shift = float(state.get("route_shift_grad_scale", 0.0))
            aux_terms: list[torch.Tensor] = []
            if rl is not None and rl.requires_grad and w_route > 0.0:
                aux_terms.append(rl * w_route)
            if kl is not None and kl.requires_grad and w_kl > 0.0:
                aux_terms.append(kl * w_kl)
            if sh is not None and sh.requires_grad and w_shift > 0.0:
                aux_terms.append(sh * w_shift)
            if aux_terms:
                aux_total = aux_terms[0]
                for term in aux_terms[1:]:
                    aux_total = aux_total + term
                attn_out, aux = output
                attn_out = _AttachAuxLoss.apply(attn_out, aux_total, 1.0)
                return (attn_out, aux)
            return output

        mod.register_forward_pre_hook(_pre_hook, with_kwargs=True)
        mod.register_forward_hook(_post_hook)

        # (1) Query-chunked exact `_masked_attention_with_lse` (Flash/SDPA fast path for dense T=1; caches detached `k` for `L_route` / `L_score_KL`)
        def _make_chunked_attn(m: LoopAttention, base_fn):
            def _chunked_masked_attention_with_lse(
                q: torch.Tensor,
                k: torch.Tensor,
                v: torch.Tensor,
                valid_mask: torch.Tensor,
                external_additive_mask: torch.Tensor | None = None,
            ) -> tuple[torch.Tensor, torch.Tensor]:
                if m.mode == "dense" and int(m.num_rounds) == 1:
                    return dense_sdpa_masked_attention(m, q, k, v, valid_mask, external_additive_mask)

                fstate = m._p20_fwd_state  # type: ignore[attr-defined]
                plan: RowInjectionPlan = state["plan"]
                if _need_route_graph(plan) and fstate["is_branch"] and fstate["k_full_detached"] is None:
                    fstate["k_full_detached"] = k.detach()

                seq_len_q = q.shape[2]
                seq_len_k = k.shape[2]
                if seq_len_q * seq_len_k <= attn_chunk_threshold:
                    return base_fn(q, k, v, valid_mask, external_additive_mask)

                use_inner_ckpt = torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad)
                causal_square = seq_len_q == seq_len_k
                out_chunks: list[torch.Tensor] = []
                lse_chunks: list[torch.Tensor] = []

                for q0 in range(0, seq_len_q, attn_chunk_q):
                    q1 = min(q0 + attn_chunk_q, seq_len_q)
                    k_lim = q1 if causal_square else seq_len_k
                    q_c = q[:, :, q0:q1, :]
                    k_c = k[:, :, :k_lim, :]
                    v_c = v[:, :, :k_lim, :]
                    vm_c = valid_mask[:, :, q0:q1, :k_lim] if valid_mask.ndim == 4 else valid_mask[:, :, :, q0:q1, :k_lim]
                    if external_additive_mask is not None:
                        ext_c = (
                            external_additive_mask[:, :, :, :k_lim]
                            if external_additive_mask.shape[2] == 1
                            else external_additive_mask[:, :, q0:q1, :k_lim]
                        )
                    else:
                        ext_c = None

                    if use_inner_ckpt:
                        if ext_c is None:
                            o_c, l_c = torch_checkpoint(
                                lambda qa, ka, va, vma: base_fn(qa, ka, va, vma, None),
                                q_c,
                                k_c,
                                v_c,
                                vm_c,
                                use_reentrant=False,
                            )
                        else:
                            o_c, l_c = torch_checkpoint(
                                base_fn,
                                q_c,
                                k_c,
                                v_c,
                                vm_c,
                                ext_c,
                                use_reentrant=False,
                            )
                    else:
                        o_c, l_c = base_fn(q_c, k_c, v_c, vm_c, ext_c)
                    out_chunks.append(o_c)
                    lse_chunks.append(l_c)

                return torch.cat(out_chunks, dim=1), torch.cat(lse_chunks, dim=1)

            return _chunked_masked_attention_with_lse

        mod._masked_attention_with_lse = _make_chunked_attn(mod, orig_masked_attn)  # type: ignore[method-assign]

        # (1a) Wrap `_compute_bridge_latent` to build detached-input `c_route = bridge_A([nrm(o_1); nrm(u_0)].detach())`
        #      so 100% of `L_route` + `L_score_KL` + `L_shift` gradient stays strictly inside `{bridge_A, bridge_Bq/P, lambda_q}`
        #      with ZERO leak into backbone weights (`q/k/v_proj`, GDN layers, MLPs, embeddings — fixes opus-verifier #90!).
        def _make_route_bridge_latent(m: LoopAttention, base_fn):
            def _wrapped_bridge_latent(o_acc: torch.Tensor, u_0: torch.Tensor) -> torch.Tensor:
                c = base_fn(o_acc, u_0)
                fstate = m._p20_fwd_state  # type: ignore[attr-defined]
                plan: RowInjectionPlan = state["plan"]
                if _need_route_graph(plan) and fstate["is_branch"]:
                    fstate["c_route"] = base_fn(o_acc.detach(), u_0.detach())
                return c

            return _wrapped_bridge_latent

        mod._compute_bridge_latent = _make_route_bridge_latent(mod, orig_compute_bridge)  # type: ignore[method-assign]

        # (1b) Wrap `_update_query` to compute bridge-only `q_2_route`, `L_shift`, and track `mean_cos_q1_q2`
        def _make_route_update_query(m: LoopAttention, base_fn):
            def _wrapped_update_query(
                q_tilde_1: torch.Tensor,
                rms_q1: torch.Tensor,
                c: torch.Tensor,
                round_idx: int,
                cos: torch.Tensor | None,
                sin: torch.Tensor | None,
            ) -> torch.Tensor:
                q_t = base_fn(q_tilde_1, rms_q1, c, round_idx, cos, sin)
                fstate = m._p20_fwd_state  # type: ignore[attr-defined]
                if fstate["is_branch"] and round_idx == 1:
                    plan: RowInjectionPlan = state["plan"]
                    with torch.no_grad():
                        q1_normed_det = m.q_norm(q_tilde_1.detach())  # [B, n_sub, H_q, d_h]
                        q1_ro = q1_normed_det.transpose(1, 2)
                        if cos is not None and sin is not None:
                            q1_ro = apply_partial_rope_single(q1_ro, cos, sin, unsqueeze_dim=1)
                        cos_vals = F.cosine_similarity(q1_ro.float(), q_t.detach().float(), dim=-1)  # [B, H_q, n_sub]
                        telemetry.record_cos_q1_q2(
                            int(state["ga_idx"]), m.layer_idx, float(cos_vals.mean().item()), int(cos_vals.numel())
                        )
                        # Position-selective telemetry (#109a): log X (task answer) vs R (non-answer) cosine separately!
                        bsz_c, _, n_sub_c = cos_vals.shape
                        keep_cols_c: torch.Tensor | None = fstate["keep_cols"]
                        q_local_c = (
                            torch.arange(n_sub_c, device=cos_vals.device, dtype=torch.long)
                            if keep_cols_c is None
                            else keep_cols_c.to(device=cos_vals.device, dtype=torch.long)
                        )
                        valid_c = torch.ones((bsz_c, n_sub_c), device=cos_vals.device, dtype=torch.bool)
                        x_mask_c = torch.zeros((bsz_c, n_sub_c), device=cos_vals.device, dtype=torch.bool)
                        for b_c in range(bsz_c):
                            if b_c < len(plan.branch_valid_lens):
                                valid_c[b_c] = q_local_c < int(plan.branch_valid_lens[b_c])
                            if plan.is_task_bucket and b_c < len(plan.branch_inj_spans):
                                is_c, ie_c = plan.branch_inj_spans[b_c]
                                x_mask_c[b_c] = valid_c[b_c] & (q_local_c >= is_c) & (q_local_c < ie_c)
                        r_mask_c = valid_c & (~x_mask_c)
                        if bool(x_mask_c.any().item()):
                            cx_v = cos_vals[x_mask_c[:, None, :].expand_as(cos_vals)]
                            telemetry.record_cos_q1_q2_X(
                                int(state["ga_idx"]), m.layer_idx, float(cx_v.mean().item()), int(cx_v.numel())
                            )
                        if bool(r_mask_c.any().item()):
                            cr_v = cos_vals[r_mask_c[:, None, :].expand_as(cos_vals)]
                            telemetry.record_cos_q1_q2_R(
                                int(state["ga_idx"]), m.layer_idx, float(cr_v.mean().item()), int(cr_v.numel())
                            )
                    if _need_route_graph(plan):
                        # Use `c_route` (o_1 & u_0 detached) + detached q_tilde_1/rms_q1/q_norm.weight/W_Qq
                        # so 100% of routing/KL/shift gradient goes strictly to {bridge_A, bridge_Bq/P, lambda_q}!
                        c_route = fstate.get("c_route")
                        fstate["c_route"] = None
                        if c_route is None:
                            c_route = c.detach()
                        if m.folded_r:
                            bsz_r, n_q_r, _ = c_route.shape
                            if round_idx == 1 or m.share_bridge_across_rounds or m.bridge_P_extra is None:
                                assert m.bridge_P is not None
                                p_out = m.bridge_P(c_route)
                            else:
                                p_out = m.bridge_P_extra[round_idx - 2](c_route)
                            w_qq_det = m._get_query_slice_weight().detach()
                            delta_q = F.linear(p_out, w_qq_det).view(bsz_r, n_q_r, m.num_attention_heads, m.head_dim)
                        else:
                            delta_q = m._compute_delta_q(c_route, round_idx=round_idx)
                        lam = m.lambda_q.to(q_tilde_1.dtype).view(1, 1, m.num_attention_heads, 1)
                        q_tilde_route = lam * q_tilde_1.detach() + rms_q1.detach() * delta_q
                        q_f = q_tilde_route.float()
                        q_normed_2_f = (
                            q_f
                            * torch.rsqrt(q_f.pow(2).mean(dim=-1, keepdim=True) + m.q_norm.eps)
                            * (1.0 + m.q_norm.weight.detach().float())
                        )
                        if float(state.get("route_shift_grad_scale", 0.0)) > 0.0:
                            sh_loss, sh_cnt = _compute_route_shift_loss(q_normed_2_f, q1_normed_det.float())
                            if sh_loss is not None and sh_cnt > 0:
                                fstate["route_shift_loss"] = sh_loss
                                telemetry.record_route_shift(
                                    int(state["ga_idx"]), m.layer_idx, float(sh_loss.detach().item()), sh_cnt
                                )
                        q_2_route = q_normed_2_f.to(q_tilde_route.dtype).transpose(1, 2)
                        if cos is not None and sin is not None:
                            q_2_route = apply_partial_rope_single(q_2_route, cos, sin, unsqueeze_dim=1)
                        fstate["q_2_route"] = q_2_route
                        fstate["q_1_detached"] = q1_ro.detach()
                return q_t

            return _wrapped_update_query

        mod._update_query = _make_route_update_query(mod, orig_update_query)  # type: ignore[method-assign]

        # (2) Selection hook: legacy P2-0* injection OR M2-c L_route + L_score_KL OR M2-d dense-comp warmup
        def _make_injected_select(m: LoopAttention, base_fn):
            def _injected_select(
                block_scores: torch.Tensor,
                avail_mask: torch.Tensor,
                budget_tokens: int,
            ) -> torch.Tensor:
                fstate = m._p20_fwd_state  # type: ignore[attr-defined]
                call_idx = fstate["call_idx"]
                fstate["call_idx"] = call_idx + 1

                plan: RowInjectionPlan = state["plan"]
                if not fstate["is_branch"]:
                    return base_fn(block_scores, avail_mask, budget_tokens)

                # Determine whether this `_select_topk_blocks` call is the target round:
                # - In 1R (`one_shot_sparse`): call_idx == 0 is S_1.
                # - In Loop (`disjoint_loop_sparse`):
                #   if has_false_cols: call 0 = false_cols one-shot, call 1 = keep_cols S_1, call 2 = keep_cols S_2.
                #   else:              call 0 = keep_cols S_1, call 1 = keep_cols S_2.
                round2_call_idx = 2 if fstate["has_false_cols"] else 1
                is_round2_call = (m.mode == "disjoint_loop_sparse") and (call_idx == round2_call_idx)
                is_target_call = (call_idx == 0) if plan.target_is_round1 else is_round2_call

                # M2-d flag-gated dense-complement warmup (Round 2 attends densely over full legal C(i) \ S_1)
                if bool(state.get("dense_comp_active", False)) and is_round2_call:
                    sel = avail_mask
                elif plan.active and is_target_call:
                    # Legacy P2-0* 1e6 replacement injection (ALWAYS disabled on M2-a/b/c/d!)
                    k_blocks_budget = budget_tokens // m.r_block
                    max_inj = min(INJ_MAX_BLOCKS, int(0.25 * k_blocks_budget))
                    if max_inj <= 0:
                        sel = base_fn(block_scores, avail_mask, budget_tokens)
                    else:
                        bsz, h_kv, n_sub, num_blocks = block_scores.shape
                        keep_cols: torch.Tensor | None = fstate["keep_cols"]
                        if plan.target_is_round1 or m.mode == "one_shot_sparse" or keep_cols is None:
                            q_local_pos = torch.arange(n_sub, device=block_scores.device, dtype=torch.long)
                        else:
                            q_local_pos = keep_cols.to(device=block_scores.device, dtype=torch.long)
                        assert int(q_local_pos.numel()) == n_sub, (
                            f"Injection q_local_pos length ({q_local_pos.numel()}) != block_scores n_sub ({n_sub}) "
                            f"[mode={m.mode}, target_is_round1={plan.target_is_round1}, call_idx={call_idx}]"
                        )

                        boosted_scores = block_scores.clone()
                        n_injected_total = 0
                        n_slots_total = 0

                        for b_idx in range(min(bsz, len(plan.branch_gold_blocks))):
                            g_blocks = plan.branch_gold_blocks[b_idx][:max_inj]
                            if not g_blocks:
                                continue
                            inj_s, inj_e = plan.branch_inj_spans[b_idx]
                            q_mask = (q_local_pos >= inj_s) & (q_local_pos < inj_e)
                            if not bool(q_mask.any().item()):
                                continue
                            q_rows = torch.nonzero(q_mask, as_tuple=False).squeeze(-1)
                            valid_blks = [gb for gb in g_blocks if 0 <= gb < num_blocks]
                            if not valid_blks:
                                continue
                            blk_t = torch.tensor(valid_blks, device=block_scores.device, dtype=torch.long)
                            avail_sub = avail_mask[b_idx][:, q_rows, :][:, :, blk_t]
                            boost_val = torch.full_like(boosted_scores[b_idx][:, q_rows, :][:, :, blk_t], 1e6)
                            cur_sub = boosted_scores[b_idx][:, q_rows, :][:, :, blk_t]
                            updated = torch.where(avail_sub, boost_val, cur_sub)
                            tmp = boosted_scores[b_idx, :, :, :]
                            for qi_pos, q_row in enumerate(q_rows.tolist()):
                                tmp[:, q_row, blk_t] = updated[:, qi_pos, :]
                            n_injected_total += int(avail_sub.sum().item())
                            n_slots_total += int(h_kv * q_rows.numel() * k_blocks_budget)

                        if state["capture_telemetry"]:
                            telemetry.record_injection(int(state["ga_idx"]), m.layer_idx, n_injected_total, n_slots_total)
                        sel = base_fn(boosted_scores, avail_mask, budget_tokens)
                else:
                    sel = base_fn(block_scores, avail_mask, budget_tokens)

                # M2-c explicit differentiable Round-2 routing supervision L_route + RecSA L_score_KL (ZERO replacement of S_2!)
                if (
                    is_round2_call
                    and fstate["q_2_route"] is not None
                    and fstate["k_full_detached"] is not None
                ):
                    n_sub = block_scores.shape[2]
                    keep_cols_r: torch.Tensor | None = fstate["keep_cols"]
                    if keep_cols_r is None:
                        q_local_pos_r = torch.arange(n_sub, device=block_scores.device, dtype=torch.long)
                    else:
                        q_local_pos_r = keep_cols_r.to(device=block_scores.device, dtype=torch.long)

                    q2_r_cur = fstate["q_2_route"]
                    q1_det_cur = fstate["q_1_detached"]
                    k_det_cur = fstate["k_full_detached"]

                    if plan.route_active:
                        route_loss_l, hit_rate_l, valid_cnt_l = _compute_route_loss_and_hit_rate(
                            q_2_route=q2_r_cur,
                            k_full_det=k_det_cur,
                            avail_mask=avail_mask,
                            s2_mask=sel,
                            q_local_pos=q_local_pos_r,
                            branch_inj_spans=plan.branch_inj_spans,
                            branch_route_gold_blocks=plan.branch_route_gold_blocks,
                            r_block=m.r_block,
                            scaling=m.scaling,
                            num_kv_heads=m.num_key_value_heads,
                            num_kv_groups=m.num_key_value_groups,
                            branch_route_ignore_blocks=plan.branch_route_ignore_blocks,
                        )
                        if route_loss_l is not None and valid_cnt_l > 0:
                            fstate["route_loss"] = route_loss_l
                            telemetry.record_route(
                                int(state["ga_idx"]),
                                m.layer_idx,
                                float(route_loss_l.detach().item()),
                                hit_rate_l,
                                valid_cnt_l,
                            )

                    if float(state.get("route_kl_grad_scale", 0.0)) > 0.0 and q1_det_cur is not None:
                        rng_seed_base = (
                            int(state.get("seed", 42)) * 1_000_003
                            + int(state.get("step", 1)) * 10_007
                            + int(state.get("ga_idx", 0)) * 313
                        )
                        kl_loss_l, kl_r_mean, kl_r_cnt, kl_t_mean, kl_t_cnt = _compute_route_score_kl(
                            q_2_route=q2_r_cur,
                            q_1_det=q1_det_cur,
                            k_full_det=k_det_cur,
                            avail_mask=avail_mask,
                            q_local_pos=q_local_pos_r,
                            plan=plan,
                            layer_idx=m.layer_idx,
                            r_block=m.r_block,
                            n_sink=m.n_sink,
                            w_local=m.w_local,
                            scaling=m.scaling,
                            num_kv_heads=m.num_key_value_heads,
                            num_kv_groups=m.num_key_value_groups,
                            teacher_mode=str(state.get("route_kl_teacher", "self_exact")),
                            teacher_cache=state.get("teacher_cache", None),
                            rand_queries=int(state.get("route_kl_rand_queries", 32)),
                            task_mult=float(state.get("route_kl_task_mult", 10.0)),
                            min_pos=int(state.get("route_kl_min_pos", 256)),
                            min_comp_mass=float(state.get("route_kl_min_comp_mass", 1e-4)),
                            task_min_gold_mass=float(state.get("route_kl_task_min_gold_mass", 0.05)),
                            rng_seed_base=rng_seed_base,
                        )
                        if kl_loss_l is not None:
                            fstate["route_kl_loss"] = kl_loss_l
                        if kl_r_mean is not None and kl_r_cnt > 0:
                            telemetry.record_route_kl_rand(int(state["ga_idx"]), m.layer_idx, kl_r_mean, kl_r_cnt)
                        if kl_t_mean is not None and kl_t_cnt > 0:
                            telemetry.record_route_kl_task(int(state["ga_idx"]), m.layer_idx, kl_t_mean, kl_t_cnt)

                    fstate["q_2_route"] = None
                    fstate["q_1_detached"] = None
                    fstate["k_full_detached"] = None
                return sel

            return _injected_select

        mod._select_topk_blocks = _make_injected_select(mod, orig_select_topk)  # type: ignore[method-assign]

        # (3) Telemetry wrapper around `_lse_merge`
        def _make_telemetry_merge(m: LoopAttention, base_fn):
            def _telemetry_lse_merge(
                o_acc: torch.Tensor,
                lse_acc: torch.Tensor,
                a_t: torch.Tensor,
                lse_t: torch.Tensor,
                has_st: torch.Tensor,
                r_idx: int = 1,
            ) -> tuple[torch.Tensor, torch.Tensor]:
                if state["capture_telemetry"]:
                    with torch.no_grad():
                        la = lse_acc.float()
                        lt = lse_t.float()
                        mult = float(r_idx) if m.progressive_lse else 1.0
                        bias = (mult * m.merge_bias.float()).view(1, 1, m.num_attention_heads)
                        both_valid = torch.isfinite(la) & has_st & torch.isfinite(lt)
                        safe_la = torch.where(both_valid, la, torch.zeros_like(la))
                        safe_lt = torch.where(both_valid, lt, torch.zeros_like(lt))
                        omega_both = torch.sigmoid(safe_la - safe_lt - bias)
                        telemetry.record_lse(
                            int(state["ga_idx"]), m.layer_idx, r_idx, omega_both, safe_la - safe_lt, both_valid
                        )
                return base_fn(o_acc, lse_acc, a_t, lse_t, has_st, r_idx=r_idx)

            return _telemetry_lse_merge

        mod._lse_merge = _make_telemetry_merge(mod, orig_lse_merge)  # type: ignore[method-assign]

    return state


# ---------------------------------------------------------------------------
# Data loading, batching & 2K chunked 3-level CE loss
# ---------------------------------------------------------------------------


def load_train_rows(data_path: Path, seed: int) -> list[dict[str, Any]]:
    """Load `train.jsonl` and permute 8-row (7:1) blocks deterministically by `seed`."""
    rows: list[dict[str, Any]] = []
    with data_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        raise ValueError(f"No rows found in {data_path}")
    # Preserve strict 7:1 interleaving inside every 8-row group while shuffling group order per seed
    n_groups = len(rows) // 8
    rem = rows[n_groups * 8 :]
    groups = [rows[8 * g : 8 * g + 8] for g in range(n_groups)]
    rng = random.Random(seed)
    rng.shuffle(groups)
    ordered: list[dict[str, Any]] = []
    for grp in groups:
        ordered.extend(grp)
    ordered.extend(rem)
    return ordered


def make_dummy_smoke_rows(num_rows: int, seq_len: int = 256, vocab_size: int = 10000) -> list[dict[str, Any]]:
    """Create tiny valid A1 (forked K=4), A2 (unforked), and R1 (LM) rows for fast smoke testing."""
    rng = random.Random(1234)
    s_fork = max(64, ((seq_len - 128) // 64) * 64)
    m_len = seq_len - s_fork
    rows: list[dict[str, Any]] = []
    for i in range(num_rows):
        if i % 3 == 0:
            prefix_ids = [rng.randint(10, vocab_size - 1) for _ in range(s_fork)]
            branches = []
            for k in range(4):
                br_ids = [rng.randint(10, vocab_size - 1) for _ in range(m_len)]
                plen = s_fork + m_len - 4
                br_labels = [-100] * (m_len - 4) + br_ids[-4:]
                s_k = s_fork + (k % 2) * 4
                branches.append(
                    {
                        "branch_idx": k,
                        "prompt_len": plen,
                        "total_len": seq_len,
                        "s_k": s_k,
                        "keep_mask_start_in_branch": s_k - s_fork,
                        "branch_ids": br_ids,
                        "branch_labels": br_labels,
                        "gold_microblocks": [2 + k, 3 + k],
                    }
                )
            rows.append(
                {
                    "row_id": f"DUMMY_A1_{i}",
                    "bucket": "A1",
                    "is_forked": True,
                    "seq_len": seq_len,
                    "s_fork": s_fork,
                    "num_branches": 4,
                    "prefix_ids": prefix_ids,
                    "branches": branches,
                }
            )
        elif i % 3 == 1:
            ids = [rng.randint(10, vocab_size - 1) for _ in range(seq_len)]
            plen = seq_len - 4
            labels = [-100] * plen + ids[plen:]
            rows.append(
                {
                    "row_id": f"DUMMY_A2_{i}",
                    "bucket": "A2",
                    "is_forked": False,
                    "seq_len": seq_len,
                    "prompt_len": plen,
                    "s_k": s_fork,
                    "input_ids": ids,
                    "labels": labels,
                    "gold_microblocks": [2, 3, 4],
                }
            )
        else:
            ids = [rng.randint(10, vocab_size - 1) for _ in range(seq_len)]
            rows.append(
                {
                    "row_id": f"DUMMY_R1_{i}",
                    "bucket": "R1",
                    "is_forked": False,
                    "seq_len": seq_len,
                    "prompt_len": seq_len,
                    "s_k": s_fork,
                    "input_ids": ids,
                    "labels": list(ids),
                }
            )
    return rows


@dataclass
class PreparedRow:
    bucket: str
    is_forked: bool
    s_fork: int
    prefix_ids: torch.Tensor  # [1, s_fork] long
    branch_ids: torch.Tensor  # [K, M] long
    branch_labels: torch.Tensor  # [K, M] long
    prefix_labels: torch.Tensor | None  # [1, s_fork] long (only for R1)
    branch_keep_masks: torch.Tensor  # [K, M] bool
    branch_attention_mask: torch.Tensor | None  # [K, M] bool or None
    injection_plan: RowInjectionPlan


def prepare_row(
    row: dict[str, Any],
    *,
    device: torch.device,
    spec: ArmSpec,
    inject_active: bool,
    route_supervision_active: bool = False,
    tail_window: int = TAIL_WINDOW,
    seq_len_override: int | None = None,
) -> PreparedRow:
    """Convert a JSONL train row (`A1` forked or `A2/A3/A4/R1/R2` unforked) into 64-aligned tensors."""
    bucket = str(row["bucket"])
    eligible_for_inj = spec.allow_injection and inject_active and (bucket in ("A1", "A2", "A3"))
    eligible_for_route = route_supervision_active and (spec.num_rounds >= 2) and (bucket in ("A1", "A2", "A3"))

    if row.get("is_forked", False):
        prefix_list = list(row["prefix_ids"])
        branches = list(row["branches"])
        if seq_len_override is not None and len(prefix_list) + len(branches[0]["branch_ids"]) > seq_len_override:
            # Truncate prefix cleanly to multiple of 64 for smoke overrides
            max_m = min(len(branches[0]["branch_ids"]), max(64, seq_len_override // 2))
            new_s_fork = max(64, ((seq_len_override - max_m) // 64) * 64)
            prefix_list = prefix_list[:new_s_fork]
            s_fork = len(prefix_list)
            trimmed_branches = []
            for br in branches:
                bids = br["branch_ids"][-max_m:]
                blbl = br["branch_labels"][-max_m:]
                n_ans = sum(1 for x in blbl if x != -100)
                trimmed_branches.append(
                    {
                        **br,
                        "branch_ids": bids,
                        "branch_labels": blbl,
                        "prompt_len": s_fork + len(bids) - max(1, n_ans),
                        "s_k": s_fork,
                        "gold_microblocks": [b for b in br.get("gold_microblocks", []) if b < (s_fork - W_LOCAL) // R_BLOCK],
                        "gold_para_microblocks": [b for b in br.get("gold_para_microblocks", []) if b < (s_fork - W_LOCAL) // R_BLOCK],
                    }
                )
            branches = trimmed_branches
        else:
            s_fork = int(row["s_fork"])
            assert len(prefix_list) == s_fork and (s_fork % 64 == 0), f"Invalid s_fork={s_fork}"

        k_br = len(branches)
        max_m = max(len(br["branch_ids"]) for br in branches)
        branch_ids_t = torch.zeros((k_br, max_m), device=device, dtype=torch.long)
        branch_labels_t = torch.full((k_br, max_m), -100, device=device, dtype=torch.long)
        has_padding = any(len(br["branch_ids"]) != max_m for br in branches)
        br_attn_mask = torch.zeros((k_br, max_m), device=device, dtype=torch.bool) if has_padding else None

        branch_s_k: list[int] = []
        inj_spans: list[tuple[int, int]] = []
        gold_blks_list: list[tuple[int, ...]] = []
        route_gold_blks_list: list[tuple[int, ...]] = []
        route_ignore_blks_list: list[tuple[int, ...]] = []
        valid_lens_list: list[int] = []
        for idx, br in enumerate(branches):
            bids = br["branch_ids"]
            blbl = br["branch_labels"]
            m_i = len(bids)
            valid_lens_list.append(m_i)
            branch_ids_t[idx, :m_i] = torch.tensor(bids, device=device, dtype=torch.long)
            branch_labels_t[idx, :m_i] = torch.tensor(blbl, device=device, dtype=torch.long)
            if br_attn_mask is not None:
                br_attn_mask[idx, :m_i] = True
            plen = int(br["prompt_len"])
            # Unified 1024-tok blind tail window rule (re-verified dynamically)
            s_k_i = max(s_fork, int(br.get("s_k", compute_fork_boundary([plen], tail_window=tail_window).s_k[0])))
            branch_s_k.append(s_k_i)
            inj_s = max(0, plen - INJ_PROMPT_TAIL - s_fork)
            inj_spans.append((inj_s, m_i))
            all_gb = tuple(sorted({int(b) for b in br.get("gold_microblocks", [])}))
            para_gb = {int(b) for b in br.get("gold_para_microblocks", [])}
            ign_gb = tuple(sorted(para_gb - set(all_gb)))
            gold_blks_list.append(tuple(int(b) for b in br.get("gold_microblocks", [])[:INJ_MAX_BLOCKS]))
            route_gold_blks_list.append(all_gb)
            route_ignore_blks_list.append(ign_gb)

        keep_masks = build_branch_keep_masks(
            s_fork=s_fork,
            branch_s_k=branch_s_k,
            branch_seq_len=max_m,
            branch_attention_mask=br_attn_mask,
            device=device,
        )
        prefix_ids_t = torch.tensor(prefix_list, device=device, dtype=torch.long).unsqueeze(0)
        plan = RowInjectionPlan(
            active=eligible_for_inj,
            route_active=eligible_for_route,
            is_task_bucket=(bucket in ("A1", "A2", "A3")),
            is_forked=True,
            target_is_round1=(spec.num_rounds == 1),
            branch_inj_spans=tuple(inj_spans),
            branch_gold_blocks=tuple(gold_blks_list),
            branch_route_gold_blocks=tuple(route_gold_blks_list),
            branch_route_ignore_blocks=tuple(route_ignore_blks_list),
            branch_valid_lens=tuple(valid_lens_list),
            s_fork=s_fork,
        )
        return PreparedRow(
            bucket=bucket,
            is_forked=True,
            s_fork=s_fork,
            prefix_ids=prefix_ids_t,
            branch_ids=branch_ids_t,
            branch_labels=branch_labels_t,
            prefix_labels=None,
            branch_keep_masks=keep_masks,
            branch_attention_mask=br_attn_mask,
            injection_plan=plan,
        )

    # Non-forked row (A2, A3, A4, R1, R2) -> unify through 64-aligned `forward_prefix_fork` with K=1!
    full_ids = list(row["input_ids"])
    full_labels = list(row["labels"])
    if seq_len_override is not None and len(full_ids) > seq_len_override:
        if bucket == "R1":
            full_ids = full_ids[:seq_len_override]
            full_labels = full_labels[:seq_len_override]
            plen = len(full_ids)
        else:
            n_ans = sum(1 for x in full_labels if x != -100)
            tail_keep = min(len(full_ids), max(64, n_ans + 64))
            head_keep = max(0, seq_len_override - tail_keep)
            full_ids = full_ids[:head_keep] + full_ids[-tail_keep:]
            full_labels = full_labels[:head_keep] + full_labels[-tail_keep:]
            plen = len(full_ids) - sum(1 for x in full_labels if x != -100)
    else:
        plen = int(row.get("prompt_len", len(full_ids)))

    seq_len = len(full_ids)
    # Unified 1024-tok blind tail window `s_k = align4_floor(max(68, N_prompt - 1024))`
    fb = compute_fork_boundary([plen], tail_window=tail_window, min_prefix_len=MIN_PREFIX_LEN, r_block=R_BLOCK, chunk_align=64)
    s_k = fb.s_k[0]
    # Keep s_fork strictly < seq_len (and <= s_k, divisible by 64) so branch_len >= 1 always
    s_fork = fb.s_fork
    if s_fork >= seq_len:
        s_fork = ((seq_len - 1) // 64) * 64
        s_k = min(s_k, seq_len - 1)
    # Also ensure for non-R1 supervised rows that at least 1 prompt token precedes first label in branch
    if bucket != "R1" and s_fork >= plen and plen > 0:
        s_fork = max(0, ((plen - 1) // 64) * 64)
        s_k = max(s_fork, min(s_k, plen))

    m_len = seq_len - s_fork
    prefix_ids_t = torch.tensor(full_ids[:s_fork], device=device, dtype=torch.long).unsqueeze(0)
    branch_ids_t = torch.tensor(full_ids[s_fork:], device=device, dtype=torch.long).unsqueeze(0)
    branch_labels_t = torch.tensor(full_labels[s_fork:], device=device, dtype=torch.long).unsqueeze(0)
    prefix_labels_t = (
        torch.tensor(full_labels[:s_fork], device=device, dtype=torch.long).unsqueeze(0)
        if (bucket == "R1" and s_fork > 0)
        else None
    )
    keep_masks = build_branch_keep_masks(
        s_fork=s_fork,
        branch_s_k=[s_k],
        branch_seq_len=m_len,
        device=device,
    )
    # Guarantee keep_mask has at least 1 True token on R2 short prompts so all bridge params participate under FSDP2
    if not bool(keep_masks.any().item()):
        keep_masks[:, -1] = True

    inj_s = max(0, plen - INJ_PROMPT_TAIL - s_fork)
    g_blks = tuple(int(b) for b in row.get("gold_microblocks", [])[:INJ_MAX_BLOCKS])
    all_g_blks = tuple(sorted({int(b) for b in row.get("gold_microblocks", [])}))
    para_g_blks = {int(b) for b in row.get("gold_para_microblocks", [])}
    ign_g_blks = tuple(sorted(para_g_blks - set(all_g_blks)))
    plan = RowInjectionPlan(
        active=eligible_for_inj,
        route_active=eligible_for_route,
        is_task_bucket=(bucket in ("A1", "A2", "A3")),
        is_forked=False,
        target_is_round1=(spec.num_rounds == 1),
        branch_inj_spans=((inj_s, m_len),),
        branch_gold_blocks=(g_blks,),
        branch_route_gold_blocks=(all_g_blks,),
        branch_route_ignore_blocks=(ign_g_blks,),
        branch_valid_lens=(m_len,),
        s_fork=s_fork,
    )
    return PreparedRow(
        bucket=bucket,
        is_forked=False,
        s_fork=s_fork,
        prefix_ids=prefix_ids_t,
        branch_ids=branch_ids_t,
        branch_labels=branch_labels_t,
        prefix_labels=prefix_labels_t,
        branch_keep_masks=keep_masks,
        branch_attention_mask=None,
        injection_plan=plan,
    )


def chunked_ce_loss_3level(
    lm_head: nn.Module,
    branch_hidden: torch.Tensor,  # [K, M, d]
    branch_labels: torch.Tensor,  # [K, M]
    *,
    prefix_hidden: torch.Tensor | None = None,  # [1, s_fork, d] (only for R1)
    prefix_labels: torch.Tensor | None = None,  # [1, s_fork]
    task_weight: float = 1.0,
    chunk_tokens: int = CE_CHUNK_TOKENS,
) -> tuple[torch.Tensor, int]:
    """2K chunked FP32 cross-entropy with exact 3-level normalization (token mean -> branch mean -> task weight).

    Never materializes `[B, L, vocab_size]` FP32 logits; peak CE memory stays `< 2 GiB`.
    """
    if float(task_weight) == 0.0:
        # Fast Stage-1 bridge-only warmup path: skips lm_head matmuls while keeping autograd graph connected for _AttachAuxLoss!
        return branch_hidden.float().sum() * 0.0, 0

    if prefix_hidden is not None and prefix_labels is not None:
        # Full-sequence R1 LM loss: concatenate [prefix; branch] along seq dim
        full_hidden = torch.cat((prefix_hidden, branch_hidden), dim=1)  # [1, N, d]
        full_labels = torch.cat((prefix_labels, branch_labels), dim=1)  # [1, N]
        shift_h = full_hidden[:, :-1, :]
        shift_lbl = full_labels[:, 1:]
    else:
        shift_h = branch_hidden[:, :-1, :]
        shift_lbl = branch_labels[:, 1:]

    k_branches = shift_h.shape[0]
    branch_losses: list[torch.Tensor] = []
    total_valid_toks = 0

    for k in range(k_branches):
        lbl_k = shift_lbl[k]
        valid_idx = torch.nonzero(lbl_k != -100, as_tuple=False).squeeze(-1)
        n_tok = int(valid_idx.numel())
        if n_tok == 0:
            continue
        total_valid_toks += n_tok
        h_valid = shift_h[k, valid_idx, :]  # [n_tok, d]
        t_valid = lbl_k[valid_idx]  # [n_tok]

        loss_sum = h_valid.new_zeros((), dtype=torch.float32)
        for c0 in range(0, n_tok, chunk_tokens):
            c1 = min(c0 + chunk_tokens, n_tok)
            h_c = h_valid[c0:c1]
            t_c = t_valid[c0:c1]

            def _ce_chunk(h_in: torch.Tensor, t_in: torch.Tensor) -> torch.Tensor:
                logits_c = lm_head(h_in).float()
                return F.cross_entropy(logits_c, t_in, reduction="sum")

            if torch.is_grad_enabled() and h_c.requires_grad and (n_tok > chunk_tokens):
                c_loss = torch_checkpoint(_ce_chunk, h_c, t_c, use_reentrant=False)
            else:
                c_loss = _ce_chunk(h_c, t_c)
            loss_sum = loss_sum + c_loss

        # Level 1: per-branch token mean
        branch_losses.append(loss_sum / float(n_tok))

    if not branch_losses:
        # Zero-token fallback keeping graph connected
        dummy = (branch_hidden.float().sum() * 0.0)
        return dummy, 0

    # Level 2: branch mean -> Level 3: task weight
    row_loss = torch.stack(branch_losses).mean() * float(task_weight)
    return row_loss, total_valid_toks


# ---------------------------------------------------------------------------
# Optimizer parameter grouping & checkpoint I/O
# ---------------------------------------------------------------------------


def build_optimizer_param_groups(
    model: nn.Module,
    spec: ArmSpec,
    *,
    mode: str = "train",
    merge_bias_lr: float | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Build exact AdamW param groups with zero overlap and zero dropped trainable params."""
    if mode == "idxkl_smoke":
        idx_params = [p for n, p in model.named_parameters() if p.requires_grad and ".indexer." in n]
        if not idx_params:
            raise RuntimeError("No trainable BlockIndexer parameters found in idxkl_smoke mode")
        groups = [{"name": "indexer", "params": idx_params, "lr": 1.0e-3, "weight_decay": 0.0}]
        counts = {"indexer": sum(p.numel() for p in idx_params)}
        return groups, counts

    backbone_params: list[nn.Parameter] = []
    bridge_a_params: list[nn.Parameter] = []
    bridge_bq_params: list[nn.Parameter] = []
    scalar_params: list[nn.Parameter] = []
    merge_bias_params: list[nn.Parameter] = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.endswith(".self_attn.bridge_A.weight") or name.endswith(".self_attn.q_proj.lora_A.weight"):
            bridge_a_params.append(param)
        elif (
            name.endswith(".self_attn.bridge_Bq.weight")
            or name.endswith(".self_attn.bridge_P.weight")
            or ".self_attn.bridge_Bq_extra." in name
            or ".self_attn.bridge_P_extra." in name
            or name.endswith(".self_attn.q_proj.lora_B.weight")
        ):
            bridge_bq_params.append(param)
        elif name.endswith(".self_attn.merge_bias") and merge_bias_lr is not None:
            merge_bias_params.append(param)
        elif name.endswith(".self_attn.lambda_q") or name.endswith(".self_attn.merge_bias"):
            scalar_params.append(param)
        else:
            backbone_params.append(param)

    groups: list[dict[str, Any]] = []
    if backbone_params:
        groups.append({"name": "backbone", "params": backbone_params, "lr": spec.backbone_lr, "weight_decay": 0.0})
    if bridge_a_params:
        groups.append({"name": "bridge_A", "params": bridge_a_params, "lr": 5.0e-5, "weight_decay": 0.01})
    if bridge_bq_params:
        groups.append({"name": "bridge_Bq", "params": bridge_bq_params, "lr": 1.5e-4, "weight_decay": 0.01})
    if scalar_params:
        groups.append({"name": "scalars", "params": scalar_params, "lr": 5.0e-3, "weight_decay": 0.0})
    if merge_bias_params:
        groups.append({"name": "merge_bias", "params": merge_bias_params, "lr": float(merge_bias_lr), "weight_decay": 0.0})

    counts = {g["name"]: sum(p.numel() for p in g["params"]) for g in groups}
    return groups, counts


def resolve_base_model_sha(model_id: str) -> str:
    """Resolve local HF cache commit SHA for `model_id` (read-only)."""
    safe_dir = f"models--{model_id.replace('/', '--')}"
    candidates = [
        Path(os.environ.get("HF_HUB_CACHE", str(Path.home() / ".cache" / "huggingface" / "hub"))) / safe_dir,
        Path.home() / ".cache" / "huggingface" / "hub" / safe_dir,
    ]
    for root in candidates:
        ref_main = root / "refs" / "main"
        if ref_main.is_file():
            sha = ref_main.read_text(encoding="utf-8").strip()
            if sha:
                return sha
        snaps = root / "snapshots"
        if snaps.is_dir():
            dirs = sorted(p.name for p in snaps.iterdir() if p.is_dir())
            if dirs:
                return dirs[-1]
    return "unknown"


def collect_repro_metadata(
    *,
    base_model_sha: str,
    seed: int,
    wall_time_sec: float,
    metrics: dict[str, Any],
) -> dict[str, Any]:
    """Collect all 14 CLAUDE.md §4 reproducibility fields + `code_sha256` via `src.utils.repro_meta`."""
    return collect_repro_meta(
        command=sys.argv,
        seed=seed,
        wall_time_sec=wall_time_sec,
        metrics=metrics,
        base_model_sha=base_model_sha,
        repo_root=_REPO_ROOT,
    )


def save_p20_checkpoint(
    model: nn.Module,
    *,
    ckpt_dir: Path,
    spec: ArmSpec,
    loop_config: LoopAttentionConfig,
    patched_layers: list[int],
    model_id: str,
    base_model_sha: str,
    seed: int,
    step: int,
    mode: str,
    use_fsdp: bool,
    rank: int,
    num_heads: int,
    head_dim: int,
) -> None:
    """Gather consolidated BF16 state dict (unwrapping PrefixForkLayer & merging q-LoRA) and save with loop_geometry.json."""
    if use_fsdp:
        sd = get_model_state_dict(
            model,
            options=StateDictOptions(full_state_dict=True, cpu_offload=True),
        )
    else:
        sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}

    if rank == 0:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        sd = unwrap_prefix_fork_state_dict(sd)
        # Ensure tied `lm_head.weight` is preserved if FSDP2 full_state_dict omitted the tied alias
        if "lm_head.weight" not in sd and "model.embed_tokens.weight" in sd:
            sd["lm_head.weight"] = sd["model.embed_tokens.weight"].clone()
        if spec.use_q_lora:
            sd = merge_qlora_into_state_dict(
                sd,
                num_heads=num_heads,
                head_dim=head_dim,
                scale=spec.q_lora_alpha / float(spec.q_lora_rank),
            )
        sd_bf16 = {k: (v.to(torch.bfloat16) if v.is_floating_point() else v) for k, v in sd.items()}
        torch.save(sd_bf16, ckpt_dir / "model.pt")

        cfg_dict = dataclasses.asdict(loop_config)
        q_lora_meta = (
            {
                "rank": spec.q_lora_rank,
                "alpha": spec.q_lora_alpha,
                "target_layers": list(patched_layers),
                "merged_into_q_proj": True,
            }
            if spec.use_q_lora
            else None
        )
        geometry = {
            "arm": spec.arm,
            "mode": mode,
            "seed": seed,
            "step": step,
            "base_model_id": model_id,
            "base_model_sha": base_model_sha,
            "enable_thinking": False,
            "patched_layers": list(patched_layers),
            "layer_indices": list(patched_layers),
            "r_block": loop_config.r_block,
            "B_rem": loop_config.B_total,
            "progressive_lse": loop_config.progressive_lse,
            "tail_window": TAIL_WINDOW,
            "min_prefix_len": MIN_PREFIX_LEN,
            "loop_config": cfg_dict,
            "q_lora": q_lora_meta,
            "weights_file": "model.pt",
            "weights_format": "full_state_dict_bf16",
        }
        (ckpt_dir / "loop_geometry.json").write_text(
            json.dumps(geometry, indent=2, sort_keys=False) + "\n", encoding="utf-8"
        )

    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def _is_loop_bridge_or_indexer_key(key: str) -> bool:
    """True for LoopAttention-only adapter/bridge/scalar/indexer keys (excluded by `--init-backbone-from`)."""
    return (
        ".self_attn.bridge_" in key
        or key.endswith(".self_attn.lambda_q")
        or key.endswith(".self_attn.merge_bias")
        or ".self_attn.indexer." in key
    )


def load_backbone_weights_from_checkpoint(
    model: nn.Module,
    ckpt_path: Path | str,
    *,
    allow_layer_subset: bool = False,
) -> dict[str, int]:
    """Initialize ONLY backbone parameters from a saved checkpoint (`M2-a` / `M2-b` / `P2-0*`), leaving bridge/scalars fresh."""
    p = Path(ckpt_path)
    weights_file = p / "model.pt" if p.is_dir() else p
    raw_sd = torch.load(weights_file, map_location="cpu", weights_only=True)
    clean_sd = unwrap_prefix_fork_state_dict(raw_sd)

    model_keys = set(model.state_dict().keys())
    has_pf_layers = any(
        isinstance(ly, PrefixForkLayer) for ly in getattr(getattr(model, "model", None), "layers", ())
    )
    backbone_sd: dict[str, torch.Tensor] = {}
    skipped_loop = 0
    skipped_subset = 0
    for k, v in clean_sd.items():
        if _is_loop_bridge_or_indexer_key(k):
            skipped_loop += 1
            continue
        target_k = k
        if has_pf_layers and k.startswith("model.layers."):
            parts = k.split(".", 3)
            if len(parts) == 4 and parts[2].isdigit() and not parts[3].startswith("layer."):
                target_k = f"model.layers.{parts[2]}.layer.{parts[3]}"
        if allow_layer_subset and (target_k not in model_keys):
            skipped_subset += 1
            continue
        backbone_sd[target_k] = v

    missing, unexpected = model.load_state_dict(backbone_sd, strict=False)
    if unexpected:
        raise RuntimeError(f"--init-backbone-from unexpected keys ({len(unexpected)}): {unexpected[:8]}")
    non_loop_missing = [
        k
        for k in missing
        if (not _is_loop_bridge_or_indexer_key(k)) and (k != "lm_head.weight")
    ]
    if non_loop_missing:
        raise RuntimeError(f"--init-backbone-from missing backbone keys ({len(non_loop_missing)}): {non_loop_missing[:8]}")
    # Sync tied lm_head if checkpoint omitted alias
    if "lm_head.weight" in missing and hasattr(model, "lm_head") and hasattr(model, "model"):
        with torch.no_grad():
            model.lm_head.weight.copy_(model.model.embed_tokens.weight)
    return {
        "loaded_backbone_tensors": len(backbone_sd),
        "skipped_loop_tensors": skipped_loop,
        "skipped_layer_subset_tensors": skipped_subset,
        "fresh_loop_tensors": len([k for k in missing if _is_loop_bridge_or_indexer_key(k)]),
    }


def build_route_kl_teacher_loop_config(b_total: int) -> LoopAttentionConfig:
    """Build exact RecSA dense `T=1` LoopAttentionConfig for the frozen `L_score_KL` teacher."""
    return LoopAttentionConfig(
        mode="dense",
        num_rounds=1,
        r_block=R_BLOCK,
        n_sink=N_SINK,
        w_local=W_LOCAL,
        B_total=int(b_total),
        B_1=None,
        B_2=None,
        bridge_rank=BRIDGE_RANK,
        folded_r=False,
        share_bridge_across_rounds=True,
        router_type="exact_qk",
        exact_qk_agg="prob_max",
        exact_qk_chunk_q=256,
        exact_qk_chunk_k=4096,
        exact_qk_chunk_threshold=1_048_576,
        progressive_lse=False,
        ablation="none",
    )


def should_release_stage2_teacher(
    *,
    is_stage2_unfrozen: bool | None = None,
    is_stage2: bool | None = None,
    stage2_route_loss_mult: float,
    stage2_keep_self_kl: bool = False,
    teacher_model: nn.Module | None,
) -> bool:
    """Return True when the frozen `L_score_KL` external teacher can be freed upon entering Stage 2."""
    in_stage2 = bool(is_stage2) if is_stage2 is not None else bool(is_stage2_unfrozen)
    return bool(
        in_stage2
        and (bool(stage2_keep_self_kl) or float(stage2_route_loss_mult) == 0.0)
        and teacher_model is not None
    )


def detach_teacher_capture_hooks(
    teacher_model: nn.Module,
    teacher_state: dict[str, Any] | None = None,
) -> None:
    """Break closure reference cycles installed by `_install_teacher_capture_hooks` before freeing the teacher."""
    for mod in get_loop_attention_layers(teacher_model):
        if "_masked_attention_with_lse" in mod.__dict__:
            del mod.__dict__["_masked_attention_with_lse"]
        mod._forward_pre_hooks.clear()
    if teacher_state is not None:
        teacher_state.clear()


def _install_teacher_capture_hooks(
    teacher_loop_layers: Sequence[LoopAttention],
    *,
    attn_chunk_q: int = 512,
    attn_chunk_threshold: int = 2_097_152,
) -> dict[str, Any]:
    """Install chunked exact attention + lightweight on-demand block-mass capture on a frozen `teacher_ckpt` model."""
    tstate: dict[str, Any] = {
        "active": False,
        "plan": RowInjectionPlan(),
        "q_local_pos": None,
        "deep_layer_set": set(),
        "rand_queries": 32,
        "min_pos": 256,
        "rng_seed_base": 0,
        "rand_out": {},
        "task_raw": {},
    }

    for mod in teacher_loop_layers:
        orig_masked = mod._masked_attention_with_lse
        mod._teacher_is_branch = False  # type: ignore[attr-defined]

        def _t_pre(module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            plan: RowInjectionPlan = tstate["plan"]
            module._teacher_is_branch = (kwargs.get("prefix_kv", None) is not None) or (plan.s_fork == 0)  # type: ignore[attr-defined]

        mod.register_forward_pre_hook(_t_pre, with_kwargs=True)

        def _make_t_attn(m: LoopAttention, base_fn):
            def _teacher_masked_attn(
                q: torch.Tensor,
                k: torch.Tensor,
                v: torch.Tensor,
                valid_mask: torch.Tensor,
                external_additive_mask: torch.Tensor | None = None,
            ) -> tuple[torch.Tensor, torch.Tensor]:
                if tstate["active"] and bool(getattr(m, "_teacher_is_branch", False)):
                    plan: RowInjectionPlan = tstate["plan"]
                    q_local_pos: torch.Tensor = tstate["q_local_pos"]
                    bsz, _, _, d_h = q.shape
                    seq_len_k = k.shape[2]
                    num_blocks = math.ceil(seq_len_k / float(m.r_block))
                    min_remote_pos = int(m.n_sink) + int(m.w_local) + int(m.r_block)
                    q_sub = q[:, :, q_local_pos, :]  # [B, H_q, n_sub, d_h]

                    for b_idx in range(bsz):
                        valid_k_len = (
                            plan.s_fork + int(plan.branch_valid_lens[b_idx])
                            if b_idx < len(plan.branch_valid_lens)
                            else seq_len_k
                        )
                        inj_span = (
                            plan.branch_inj_spans[b_idx]
                            if (plan.is_task_bucket and b_idx < len(plan.branch_inj_spans))
                            else None
                        )
                        q_rows_r = _sample_route_kl_rand_positions(
                            q_local_pos=q_local_pos,
                            s_fork=plan.s_fork,
                            inj_span=inj_span,
                            max_rand=int(tstate["rand_queries"]),
                            min_pos=int(tstate["min_pos"]),
                            min_remote_pos=min_remote_pos,
                            rng_seed=int(tstate["rng_seed_base"]) + m.layer_idx * 997 + b_idx * 31,
                            avail_b=None,
                            max_local_pos=(int(plan.branch_valid_lens[b_idx]) if b_idx < len(plan.branch_valid_lens) else None),
                        )
                        if q_rows_r.numel() > 0:
                            qr_sel = q_sub[b_idx, :, q_rows_r, :].view(
                                m.num_key_value_heads, m.num_key_value_groups, int(q_rows_r.numel()), d_h
                            )
                            mass_r = _compute_exact_block_attn_mass(
                                q_sel=qr_sel,
                                k_b=k[b_idx],
                                q_abs_pos=plan.s_fork + q_local_pos[q_rows_r],
                                r_block=m.r_block,
                                num_blocks=num_blocks,
                                scaling=m.scaling,
                                valid_k_len=valid_k_len,
                            )
                            tstate["rand_out"][(m.layer_idx, b_idx)] = (q_rows_r.detach(), mass_r.detach())

                        if (
                            plan.is_task_bucket
                            and (m.layer_idx in tstate["deep_layer_set"])
                            and inj_span is not None
                        ):
                            q_mask_t = (q_local_pos >= inj_span[0]) & (q_local_pos < inj_span[1])
                            if bool(q_mask_t.any().item()):
                                q_rows_t = torch.nonzero(q_mask_t, as_tuple=False).squeeze(-1)
                                qt_sel = q_sub[b_idx, :, q_rows_t, :].view(
                                    m.num_key_value_heads, m.num_key_value_groups, int(q_rows_t.numel()), d_h
                                )
                                mass_t = _compute_exact_block_attn_mass(
                                    q_sel=qt_sel,
                                    k_b=k[b_idx],
                                    q_abs_pos=plan.s_fork + q_local_pos[q_rows_t],
                                    r_block=m.r_block,
                                    num_blocks=num_blocks,
                                    scaling=m.scaling,
                                    valid_k_len=valid_k_len,
                                )
                                tstate["task_raw"].setdefault(b_idx, (q_rows_t.detach(), []))[1].append(mass_t.detach())

                if m.mode == "dense" and int(m.num_rounds) == 1:
                    return dense_sdpa_masked_attention(m, q, k, v, valid_mask, external_additive_mask)

                seq_len_q = q.shape[2]
                seq_len_k = k.shape[2]
                if seq_len_q * seq_len_k <= attn_chunk_threshold:
                    return base_fn(q, k, v, valid_mask, external_additive_mask)
                causal_square = seq_len_q == seq_len_k
                out_chunks: list[torch.Tensor] = []
                lse_chunks: list[torch.Tensor] = []
                for q0 in range(0, seq_len_q, attn_chunk_q):
                    q1 = min(q0 + attn_chunk_q, seq_len_q)
                    k_lim = q1 if causal_square else seq_len_k
                    vm_c = valid_mask[:, :, q0:q1, :k_lim] if valid_mask.ndim == 4 else valid_mask[:, :, :, q0:q1, :k_lim]
                    ext_c = (
                        None
                        if external_additive_mask is None
                        else (
                            external_additive_mask[:, :, :, :k_lim]
                            if external_additive_mask.shape[2] == 1
                            else external_additive_mask[:, :, q0:q1, :k_lim]
                        )
                    )
                    o_c, l_c = base_fn(q[:, :, q0:q1, :], k[:, :, :k_lim, :], v[:, :, :k_lim, :], vm_c, ext_c)
                    out_chunks.append(o_c)
                    lse_chunks.append(l_c)
                return torch.cat(out_chunks, dim=1), torch.cat(lse_chunks, dim=1)

            return _teacher_masked_attn

        mod._masked_attention_with_lse = _make_t_attn(mod, orig_masked)  # type: ignore[method-assign]

    return tstate


@torch.no_grad()
def extract_teacher_kl_cache(
    teacher_model: nn.Module,
    teacher_state: dict[str, Any],
    teacher_patched_layers: Sequence[int],
    prep: PreparedRow,
    *,
    rand_queries: int = 32,
    min_pos: int = 256,
    deep_agg: str = "max",
    rng_seed_base: int = 0,
) -> dict[str, Any]:
    """Run one `no_grad` pass of the frozen teacher checkpoint to collect per-layer `R` & deep-layer `X` block mass."""
    device = prep.branch_ids.device
    km = prep.branch_keep_masks.bool()
    if km.any() and not km.all():
        q_local_pos = torch.nonzero(km.any(dim=0), as_tuple=False).squeeze(-1).to(device=device, dtype=torch.long)
    else:
        q_local_pos = torch.arange(prep.branch_ids.shape[1], device=device, dtype=torch.long)

    # Upper-half deep global layers: on 8-layer Qwen3.5-4B [3,7,11,15,19,23,27,31] -> {15,19,23,27,31}
    sorted_layers = sorted(int(x) for x in teacher_patched_layers)
    deep_start = max(0, len(sorted_layers) // 2 - 1) if len(sorted_layers) >= 4 else 0
    deep_layer_set = set(sorted_layers[deep_start:])

    teacher_state["active"] = True
    teacher_state["plan"] = prep.injection_plan
    teacher_state["q_local_pos"] = q_local_pos
    teacher_state["deep_layer_set"] = deep_layer_set
    teacher_state["rand_queries"] = int(rand_queries)
    teacher_state["min_pos"] = int(min_pos)
    teacher_state["rng_seed_base"] = int(rng_seed_base)
    teacher_state["rand_out"] = {}
    teacher_state["task_raw"] = {}

    try:
        forward_prefix_fork(
            teacher_model,
            prefix_ids=prep.prefix_ids,
            branch_ids=prep.branch_ids,
            branch_keep_masks=prep.branch_keep_masks,
            branch_attention_mask=prep.branch_attention_mask,
            num_rounds=1,
            gradient_checkpointing=False,
            require_aligned_64=True,
            compute_logits=False,
        )
    finally:
        teacher_state["active"] = False

    task_deep: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for b_idx, (q_rows_t, mass_list) in teacher_state["task_raw"].items():
        if not mass_list:
            continue
        stacked = torch.stack(mass_list, dim=0)  # [n_deep, H_kv, n_q, num_blocks]
        pooled = stacked.max(dim=0).values if deep_agg == "max" else stacked.mean(dim=0)
        task_deep[b_idx] = (q_rows_t, pooled.detach())

    return {
        "rand": dict(teacher_state["rand_out"]),
        "task_deep": task_deep,
        "deep_layers": sorted(deep_layer_set),
    }


# ---------------------------------------------------------------------------
# Stage-2 IdxKL Smoke Mode + 128K rho_2 Probe
# ---------------------------------------------------------------------------


def _masked_kl_loss(
    teacher_scores: torch.Tensor,  # [B, H_kv, N_q, num_blocks] FP32 non-negative prob_max scores
    student_scores: torch.Tensor,  # [B, H_kv, N_q, num_blocks] FP32 indexer logits
    avail_mask: torch.Tensor,  # [B, H_kv, N_q, num_blocks] bool
    eps: float = 1e-12,
) -> torch.Tensor:
    """Exact KL(p_teacher || softmax(student)) over `avail_mask` with NaN-safe empty-row zeroing."""
    t_masked = torch.where(avail_mask, teacher_scores.float().clamp(min=0.0), torch.zeros_like(teacher_scores, dtype=torch.float32))
    z = t_masked.sum(dim=-1, keepdim=True)  # [B, H_kv, N_q, 1]
    valid_row = avail_mask.any(dim=-1, keepdim=True) & (z > eps)
    p = torch.where(valid_row, t_masked / z.clamp(min=eps), torch.zeros_like(t_masked))

    s_masked = student_scores.float().masked_fill(~avail_mask, float("-inf"))
    s_safe = torch.where(valid_row, s_masked, torch.zeros_like(s_masked))
    log_q = F.log_softmax(s_safe, dim=-1)
    log_p = torch.where(p > eps, torch.log(p.clamp(min=eps)), torch.zeros_like(p))
    kl_row = torch.where(
        valid_row.squeeze(-1),
        (p * (log_p - torch.where(avail_mask, log_q, torch.zeros_like(log_q)))).sum(dim=-1),
        torch.zeros_like(z.squeeze(-1)),
    )
    denom = valid_row.float().sum().clamp(min=1.0)
    return kl_row.sum() / denom


def run_idxkl_layer_step(
    attn: LoopAttention,
    u_prefix: torch.Tensor,  # [1, s_fork, d]
    u_branches: torch.Tensor,  # [K, M, d]
    cos_pre: torch.Tensor,
    sin_pre: torch.Tensor,
    cos_br: torch.Tensor,
    sin_br: torch.Tensor,
    branch_keep_mask: torch.Tensor,  # [K, M]
    *,
    num_rounds: int,
    use_teacher_s1: bool,
    grad_scale: float,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Stream 1 frozen LoopAttention layer, backprop exact Round-1..T IdxKL into its BlockIndexer, and return outputs."""
    assert attn.indexer is not None
    bsz, branch_len, _ = u_branches.shape
    s_fork = u_prefix.shape[1]

    # 1) Run frozen prefix & branch KV projections under no_grad (autocast handles FP32 indexer + BF16 backbone)
    ac_ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if u_branches.is_cuda else contextlib.nullcontext()
    with torch.no_grad():
        if s_fork > 0:
            with ac_ctx:
                y_pre, pre_state = attn(
                    u_prefix,
                    position_embeddings=(cos_pre, sin_pre),
                    keep_mask=torch.zeros((1, s_fork), device=u_prefix.device, dtype=torch.bool),
                    num_rounds=1,
                    return_prefix_state=True,
                )
            y_pre = y_pre.to(u_prefix.dtype)
            assert pre_state is not None
            k_pre, v_pre = pre_state["kv"]
            k_pre = k_pre.to(u_prefix.dtype)
            v_pre = v_pre.to(u_prefix.dtype)
        else:
            y_pre = u_prefix.new_empty((1, 0, u_prefix.shape[-1]))
            k_pre = None
            v_pre = None

        # Branch Q1, K, V (exact match to LoopAttention.forward)
        if attn.enable_output_gate:
            q_tilde_1, _ = attn.q_proj(u_branches).view(
                bsz, branch_len, attn.num_attention_heads, 2 * attn.head_dim
            ).chunk(2, dim=-1)
        else:
            q_tilde_1 = attn.q_proj(u_branches).view(bsz, branch_len, attn.num_attention_heads, attn.head_dim)
        q_1 = attn.q_norm(q_tilde_1).transpose(1, 2)
        k_br = attn.k_norm(
            attn.k_proj(u_branches).view(bsz, branch_len, attn.num_key_value_heads, attn.head_dim)
        ).transpose(1, 2)
        v_br = attn.v_proj(u_branches).view(bsz, branch_len, attn.num_key_value_heads, attn.head_dim).transpose(1, 2)
        from src.models.loop_attention import apply_partial_rope_single

        q_1 = apply_partial_rope_single(q_1, cos_br, sin_br, unsqueeze_dim=1)
        k_br = apply_partial_rope_single(k_br, cos_br, sin_br, unsqueeze_dim=1)
        if k_pre is not None and v_pre is not None:
            k_full = torch.cat((k_pre.expand(bsz, -1, -1, -1), k_br), dim=2)
            v_full = torch.cat((v_pre.expand(bsz, -1, -1, -1), v_br), dim=2)
        else:
            k_full = k_br
            v_full = v_br

        seq_len_k = k_full.shape[2]
        keep_cols = torch.nonzero(branch_keep_mask.any(dim=0), as_tuple=False).squeeze(-1)
        if keep_cols.numel() == 0:
            keep_cols = torch.arange(branch_len, device=u_branches.device, dtype=torch.long)
        q_pos_k = s_fork + keep_cols
        fixed_k, cand_k = build_partition_masks(
            seq_len_q=int(keep_cols.numel()),
            r_block=attn.r_block,
            n_sink=attn.n_sink,
            w_local=attn.w_local,
            seq_len_k=seq_len_k,
            device=u_branches.device,
            q_positions=q_pos_k,
        )
        cand_exp = cand_k[None, None, :, :].expand(bsz, attn.num_key_value_heads, int(keep_cols.numel()), -1)
        q1_sub = q_1[:, :, keep_cols, :]
        q_tilde_1_sub = q_tilde_1[:, keep_cols, :, :]
        u_0_sub = u_branches[:, keep_cols, :]
        cos_sub = cos_br[:, keep_cols, :]
        sin_sub = sin_br[:, keep_cols, :]
        t_scores_1 = attn._compute_exact_qk_block_scores(q1_sub, k_full, q_positions=q_pos_k)

    # 2) Differentiable BlockIndexer forward + Round-1..T KL loss (FP32 master indexer params)
    idx_dtype = attn.indexer.q_proj.weight.dtype
    with torch.enable_grad():
        if s_fork > 0:
            k_blk_pre = attn.indexer.compute_k_blocks(u_prefix.detach().to(idx_dtype), (cos_pre, sin_pre))
            k_blk_br = attn.indexer.compute_k_blocks(u_branches.detach().to(idx_dtype), (cos_br, sin_br))
            k_blocks_I = torch.cat((k_blk_pre.expand(bsz, -1, -1), k_blk_br), dim=1)
        else:
            k_blocks_I = attn.indexer.compute_k_blocks(u_branches.detach().to(idx_dtype), (cos_br, sin_br))

        q1_tilde_I = attn.indexer.compute_q1_tilde(u_0_sub.detach().to(idx_dtype))
        s_scores_1 = attn.indexer.score(
            q1_tilde_I,
            k_blocks_I,
            c_sg=None,
            position_embeddings=(cos_sub, sin_sub),
            round_idx=0,
        )
        kl_total = _masked_kl_loss(t_scores_1, s_scores_1, cand_exp)
        n_kl_terms = 1

        if num_rounds >= 2:
            with torch.no_grad():
                b1 = attn.get_round_budget(0, num_rounds=num_rounds)
                s1_src = t_scores_1 if use_teacher_s1 else s_scores_1.detach()
                s1_mask = attn._select_topk_blocks(s1_src, cand_exp, b1)
                rem_tok_1 = attn._blocks_to_token_mask(s1_mask, seq_len_k)
                use_remote_only = attn.bridge_input == "remote_only"
                n_keep = int(keep_cols.numel())
                if use_remote_only:
                    o_rem_1, lse_rem_1 = attn._masked_attention_with_lse(q1_sub, k_full, v_full, rem_tok_1, None)
                    has_s1_kv = s1_mask.any(dim=-1)
                    has_s1 = (
                        has_s1_kv.unsqueeze(2)
                        .expand(bsz, attn.num_key_value_heads, attn.num_key_value_groups, n_keep)
                        .reshape(bsz, attn.num_attention_heads, n_keep)
                        .transpose(1, 2)
                        .contiguous()
                    )
                    has_s1_valid = has_s1 & torch.isfinite(lse_rem_1)
                    o_bridge = torch.where(has_s1_valid.unsqueeze(-1), o_rem_1, torch.zeros_like(o_rem_1))
                    o_loop: torch.Tensor | None = None
                    lse_loop: torch.Tensor | None = None
                else:
                    tok_mask_1 = fixed_k[None, None, :, :] | rem_tok_1
                    o_loop, lse_loop = attn._masked_attention_with_lse(q1_sub, k_full, v_full, tok_mask_1, None)
                    o_bridge = o_loop
                rms_q1 = torch.sqrt(
                    q_tilde_1_sub.float().pow(2).mean(dim=-1, keepdim=True) + attn.rms_norm_eps
                ).to(q_tilde_1_sub.dtype)
                excluded = s1_mask

            for r_idx in range(1, num_rounds):
                with torch.no_grad():
                    c = attn._compute_bridge_latent(o_bridge, u_0_sub)
                    q_t = attn._update_query(q_tilde_1_sub, rms_q1, c, r_idx, cos_sub, sin_sub)
                    t_scores_t = attn._compute_exact_qk_block_scores(q_t, k_full, q_positions=q_pos_k)
                    avail_t = cand_exp & (~excluded)

                s_scores_t = attn.indexer.score(
                    q1_tilde_I,
                    k_blocks_I,
                    c_sg=c.detach().to(idx_dtype),
                    position_embeddings=(cos_sub, sin_sub),
                    round_idx=r_idx,
                )
                kl_total = kl_total + _masked_kl_loss(t_scores_t, s_scores_t, avail_t)
                n_kl_terms += 1

                if r_idx + 1 < num_rounds:
                    with torch.no_grad():
                        bt = attn.get_round_budget(r_idx, num_rounds=num_rounds)
                        st_src = t_scores_t if use_teacher_s1 else s_scores_t.detach()
                        st_mask = attn._select_topk_blocks(st_src, avail_t, bt)
                        excluded = excluded | st_mask
                        tok_mask_t = attn._blocks_to_token_mask(st_mask, seq_len_k)
                        has_st_kv = st_mask.any(dim=-1)
                        has_st = (
                            has_st_kv.unsqueeze(2)
                            .expand(bsz, attn.num_key_value_heads, attn.num_key_value_groups, n_keep)
                            .reshape(bsz, attn.num_attention_heads, n_keep)
                            .transpose(1, 2)
                            .contiguous()
                        )
                        a_t, lse_t = attn._masked_attention_with_lse(q_t, k_full, v_full, tok_mask_t, None)
                        has_st_valid = has_st & torch.isfinite(lse_t)
                        if use_remote_only:
                            o_bridge = torch.where(has_st_valid.unsqueeze(-1), a_t, torch.zeros_like(a_t))
                        else:
                            assert o_loop is not None and lse_loop is not None
                            o_loop, lse_loop = attn._lse_merge(
                                o_loop, lse_loop, a_t, lse_t, has_st_valid, r_idx=r_idx
                            )
                            o_bridge = o_loop

        kl_mean = kl_total / float(n_kl_terms)
        (kl_mean * grad_scale).backward()
        kl_val = float(kl_mean.detach().item())

    # 3) Advance frozen branch activations to feed subsequent layers cleanly
    with torch.no_grad():
        ac_ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if u_branches.is_cuda else contextlib.nullcontext()
        with ac_ctx:
            y_br, _ = attn(
                u_branches,
                position_embeddings=(cos_br, sin_br),
                keep_mask=branch_keep_mask,
                num_rounds=num_rounds,
                prefix_kv=(k_pre, v_pre) if k_pre is not None else None,
                prefix_k_blocks_I=k_blk_pre.detach().to(u_branches.dtype) if s_fork > 0 else None,
            )
    return y_pre, y_br.to(u_branches.dtype), kl_val


def assert_no_duplicate_windows(
    token_ids: Sequence[int],
    *,
    window_size: int = 64,
    stride: int = 16,
) -> None:
    """Assert `token_ids` contains zero repeated `window_size`-token windows (forbids tiled 128K probes!)."""
    n = len(token_ids)
    if n < window_size:
        return
    seen: set[tuple[int, ...]] = set()
    for start in range(0, n - window_size + 1, max(1, stride)):
        win = tuple(int(x) for x in token_ids[start : start + window_size])
        if win in seen:
            raise ValueError(
                f"Tiled/duplicate {window_size}-token window detected at offset {start} in run_rho2_probe input! "
                "Tiled sequences are forbidden (Opus R15); supply a non-tiled held-out sequence or pg19_val_128k_cache.json."
            )
        seen.add(win)


def _load_nontiled_probe_sequence(
    *,
    seq_len: int,
    sample_ids: Sequence[int] | None,
    cache_path: Path | str | None,
) -> tuple[list[int], str]:
    """Resolve a strictly non-tiled token sequence of length `>= seq_len` with zero repeated 64-token windows."""
    if sample_ids is not None:
        if len(sample_ids) < seq_len:
            raise ValueError(
                f"run_rho2_probe received sample_ids of length {len(sample_ids)} < seq_len={seq_len}; "
                "tiling short sequences is forbidden (Opus R15)!"
            )
        toks = [int(x) for x in sample_ids[:seq_len]]
        assert_no_duplicate_windows(toks, window_size=64)
        return toks, "caller_sample_ids"

    cand = Path(cache_path) if cache_path is not None else (_REPO_ROOT / DEFAULT_PG19_128K_CACHE)
    if cand.is_file():
        data = json.loads(cand.read_text(encoding="utf-8"))
        if isinstance(data, list) and data:
            first = data[0]
            raw_ids = first["input_ids"] if isinstance(first, dict) else first
            if len(raw_ids) < seq_len:
                raise ValueError(f"Cached sequence in {cand} has length {len(raw_ids)} < seq_len={seq_len}")
            toks = [int(x) for x in raw_ids[:seq_len]]
            assert_no_duplicate_windows(toks, window_size=64)
            return toks, f"pg19_cache:{cand.name}"

    raise FileNotFoundError(
        f"run_rho2_probe requires non-tiled sample_ids (len >= {seq_len}) or a valid PG19 cache at {cand}. "
        "Tiled or random fallback sequences are forbidden."
    )


@torch.no_grad()
def run_rho2_probe(
    model: nn.Module,
    *,
    seq_len: int,
    eval_tail_q: int = 256,
    device: torch.device,
    seed: int = 42,
    sample_ids: list[int] | None = None,
    cache_path: Path | str | None = None,
) -> dict[str, Any]:
    """Measure non-tiled `rho_1`, `rho_2`, `top64_overlap`, and R1-vs-R2 Jaccard at `seq_len` (default 128K).

    Forbids periodic tiling (`assert_no_duplicate_windows(..., window_size=64)`): either uses a non-tiled
    `sample_ids` of length `>= seq_len` or loads `runs/opus55_273_verify/pg19_val_128k_cache.json`.
    """
    from src.models.loop_attention import apply_partial_rope_single
    from src.models.prefix_fork import _resolve_text_model_parts

    text_model, _ = _resolve_text_model_parts(model)
    seq_toks, source_tag = _load_nontiled_probe_sequence(
        seq_len=seq_len, sample_ids=sample_ids, cache_path=cache_path
    )
    ids = torch.tensor(seq_toks, device=device, dtype=torch.long).unsqueeze(0)

    h = text_model.embed_tokens(ids)  # [1, N, d]
    pos_ids = torch.arange(seq_len, device=device, dtype=torch.long).view(1, 1, seq_len).expand(3, 1, seq_len)
    cos, sin = text_model.rotary_emb(h, pos_ids)

    q_tail = min(eval_tail_q, max(16, seq_len - W_LOCAL - N_SINK))
    q_start = seq_len - q_tail
    q_pos_tail = torch.arange(q_start, seq_len, device=device, dtype=torch.long)

    per_layer: dict[str, dict[str, float]] = {}
    for layer_idx, wrapper in enumerate(text_model.layers):
        layer = wrapper.layer if isinstance(wrapper, PrefixForkLayer) else wrapper
        residual = h
        u = layer.input_layernorm(h)
        layer_type = getattr(layer, "layer_type", None)

        if layer_type == "linear_attention" or (layer_type is None and hasattr(layer, "linear_attn")):
            gdn_out = layer.linear_attn(u)
            mix = gdn_out[0] if isinstance(gdn_out, tuple) else gdn_out
        else:
            attn = layer.self_attn
            assert isinstance(attn, LoopAttention) and attn.indexer is not None
            bsz, n_tok, _ = u.shape
            if attn.enable_output_gate:
                q_tilde_1, z_1 = attn.q_proj(u).view(
                    bsz, n_tok, attn.num_attention_heads, 2 * attn.head_dim
                ).chunk(2, dim=-1)
            else:
                q_tilde_1 = attn.q_proj(u).view(bsz, n_tok, attn.num_attention_heads, attn.head_dim)
                z_1 = None

            q_1 = apply_partial_rope_single(attn.q_norm(q_tilde_1).transpose(1, 2), cos, sin, unsqueeze_dim=1)
            k = apply_partial_rope_single(
                attn.k_norm(attn.k_proj(u).view(bsz, n_tok, attn.num_key_value_heads, attn.head_dim)).transpose(1, 2),
                cos,
                sin,
                unsqueeze_dim=1,
            )
            v = attn.v_proj(u).view(bsz, n_tok, attn.num_key_value_heads, attn.head_dim).transpose(1, 2)

            fixed_t, cand_t = build_partition_masks(
                seq_len_q=q_tail,
                r_block=attn.r_block,
                n_sink=attn.n_sink,
                w_local=attn.w_local,
                seq_len_k=seq_len,
                device=device,
                q_positions=q_pos_tail,
            )
            cand_exp = cand_t[None, None, :, :].expand(1, attn.num_key_value_heads, q_tail, -1)
            q1_tail = q_1[:, :, q_start:, :]
            t_sc1 = attn._compute_exact_qk_block_scores(
                q1_tail, k, q_positions=q_pos_tail, use_chunked=True, chunk_q=128, chunk_k=4096
            )
            idx_dtype = attn.indexer.q_proj.weight.dtype
            k_blks_I = attn.indexer.compute_k_blocks(u.to(idx_dtype), (cos, sin))
            q1_tilde_I = attn.indexer.compute_q1_tilde(u[:, q_start:, :].to(idx_dtype))
            s_sc1 = attn.indexer.score(
                q1_tilde_I, k_blks_I, c_sg=None, position_embeddings=(cos[:, q_start:], sin[:, q_start:]), round_idx=0
            )
            b1 = attn.get_round_budget(0, num_rounds=2)
            b2 = attn.get_round_budget(1, num_rounds=2)
            t_sel1 = attn._select_topk_blocks(t_sc1, cand_exp, b1)
            s_sel1 = attn._select_topk_blocks(s_sc1, cand_exp, b1)

            def _mass_overlap_jaccard(
                t_sc: torch.Tensor, t_sel: torch.Tensor, s_sel: torch.Tensor
            ) -> tuple[float, float, float]:
                t_mass = torch.where(t_sel, t_sc, torch.zeros_like(t_sc)).sum(dim=-1)
                s_mass = torch.where(s_sel, t_sc, torch.zeros_like(t_sc)).sum(dim=-1)
                rho = (s_mass / t_mass.clamp(min=1e-12)).mean().item()
                inter = (t_sel & s_sel).sum(dim=-1).float()
                t_cnt = t_sel.sum(dim=-1).float().clamp(min=1.0)
                union = (t_sel | s_sel).sum(dim=-1).float().clamp(min=1.0)
                return float(rho), float((inter / t_cnt).mean().item()), float((inter / union).mean().item())

            rho_1, ov_1, jac_1 = _mass_overlap_jaccard(t_sc1, t_sel1, s_sel1)

            # Round-2 disjoint retrieval (closed-loop on student S_1^*)
            rem_tok_1 = attn._blocks_to_token_mask(s_sel1, seq_len)
            if attn.bridge_input == "remote_only":
                o_rem_1, lse_rem_1 = attn._masked_attention_with_lse(q1_tail, k, v, rem_tok_1, None)
                has_s1_kv = s_sel1.any(dim=-1)
                has_s1 = (
                    has_s1_kv.unsqueeze(2)
                    .expand(1, attn.num_key_value_heads, attn.num_key_value_groups, q_tail)
                    .reshape(1, attn.num_attention_heads, q_tail)
                    .transpose(1, 2)
                    .contiguous()
                )
                has_s1_valid = has_s1 & torch.isfinite(lse_rem_1)
                o_bridge_1 = torch.where(has_s1_valid.unsqueeze(-1), o_rem_1, torch.zeros_like(o_rem_1))
            else:
                tok_mask_1 = fixed_t[None, None, :, :] | rem_tok_1
                o_bridge_1, _ = attn._masked_attention_with_lse(q1_tail, k, v, tok_mask_1, None)
            q_tilde_tail = q_tilde_1[:, q_start:, :, :]
            rms_q1 = torch.sqrt(
                q_tilde_tail.float().pow(2).mean(dim=-1, keepdim=True) + attn.rms_norm_eps
            ).to(q_tilde_tail.dtype)
            c_1 = attn._compute_bridge_latent(o_bridge_1, u[:, q_start:, :])
            q_2_tail = attn._update_query(q_tilde_tail, rms_q1, c_1, 1, cos[:, q_start:], sin[:, q_start:])
            t_sc2 = attn._compute_exact_qk_block_scores(
                q_2_tail, k, q_positions=q_pos_tail, use_chunked=True, chunk_q=128, chunk_k=4096
            )
            s_sc2 = attn.indexer.score(
                q1_tilde_I,
                k_blks_I,
                c_sg=c_1.detach().to(idx_dtype),
                position_embeddings=(cos[:, q_start:], sin[:, q_start:]),
                round_idx=1,
            )
            avail_2 = cand_exp & (~s_sel1)
            t_sel2 = attn._select_topk_blocks(t_sc2, avail_2, b2)
            s_sel2 = attn._select_topk_blocks(s_sc2, avail_2, b2)
            rho_2, ov_2, jac_2 = _mass_overlap_jaccard(t_sc2, t_sel2, s_sel2)

            s_sel2_unm = attn._select_topk_blocks(s_sc2, cand_exp, b2)
            t_sel2_unm = attn._select_topk_blocks(t_sc2, cand_exp, b2)
            r1_r2_stu = float(((s_sel1 & s_sel2_unm).sum(dim=-1).float() / (s_sel1 | s_sel2_unm).sum(dim=-1).float().clamp(min=1.0)).mean().item())
            r1_r2_tea = float(((t_sel1 & t_sel2_unm).sum(dim=-1).float() / (t_sel1 | t_sel2_unm).sum(dim=-1).float().clamp(min=1.0)).mean().item())

            per_layer[f"L{layer_idx}"] = {
                "rho_1": round(rho_1, 5),
                "rho_2": round(rho_2, 5),
                "top64_overlap_1": round(ov_1, 5),
                "top64_overlap_2": round(ov_2, 5),
                "jaccard_1": round(jac_1, 5),
                "jaccard_2": round(jac_2, 5),
                "r1_vs_r2_unmasked_jaccard_student": round(r1_r2_stu, 5),
                "r1_vs_r2_unmasked_jaccard_teacher": round(r1_r2_tea, 5),
                "tau_1": round(float(attn.indexer.get_temperature(0).item()), 5),
                "tau_ge2": round(float(attn.indexer.get_temperature(1).item()), 5),
            }

            k_rep = k.repeat_interleave(attn.num_key_value_groups, dim=1)
            v_rep = v.repeat_interleave(attn.num_key_value_groups, dim=1)
            o_dense = F.scaled_dot_product_attention(q_1, k_rep, v_rep, is_causal=True)
            o_flat = o_dense.transpose(1, 2).reshape(bsz, n_tok, attn.num_attention_heads * attn.head_dim)
            if z_1 is not None:
                o_flat = o_flat * torch.sigmoid(z_1.reshape(bsz, n_tok, attn.num_attention_heads * attn.head_dim))
            mix = attn.o_proj(o_flat)
            del q_1, k, v, k_rep, v_rep, o_dense, k_blks_I

        h = residual + mix
        mlp_chunks: list[torch.Tensor] = []
        for c0 in range(0, seq_len, 4096):
            c1 = min(c0 + 4096, seq_len)
            mlp_chunks.append(layer.mlp(layer.post_attention_layernorm(h[:, c0:c1, :])))
        h = h + torch.cat(mlp_chunks, dim=1)

    mean_rho1 = sum(v["rho_1"] for v in per_layer.values()) / max(1, len(per_layer))
    mean_rho2 = sum(v["rho_2"] for v in per_layer.values()) / max(1, len(per_layer))
    mean_ov1 = sum(v["top64_overlap_1"] for v in per_layer.values()) / max(1, len(per_layer))
    mean_ov2 = sum(v["top64_overlap_2"] for v in per_layer.values()) / max(1, len(per_layer))
    mean_jac2 = sum(v["jaccard_2"] for v in per_layer.values()) / max(1, len(per_layer))
    return {
        "seq_len": seq_len,
        "source": source_tag,
        "tiled": False,
        "eval_tail_q": q_tail,
        "mean_rho_1": round(mean_rho1, 5),
        "mean_rho_2": round(mean_rho2, 5),
        "mean_top64_overlap_1": round(mean_ov1, 5),
        "mean_top64_overlap_2": round(mean_ov2, 5),
        "mean_jaccard_2": round(mean_jac2, 5),
        "per_layer": per_layer,
    }


def chunked_base_kd_loss(
    student_lm_head: nn.Module,
    teacher_model: nn.Module,
    *,
    prefix_ids: torch.Tensor,
    branch_ids: torch.Tensor,
    branch_hidden: torch.Tensor,
    branch_labels: torch.Tensor,
    prefix_hidden: torch.Tensor | None = None,
    prefix_labels: torch.Tensor | None = None,
    chunk_tokens: int = CE_CHUNK_TOKENS,
) -> torch.Tensor:
    """Flag-gated `2K`-chunked FP32 base-logit KL retention loss for `R1/R2` rows (`--base-kd-weight > 0`)."""
    if prefix_hidden is not None and prefix_labels is not None:
        full_ids = torch.cat((prefix_ids, branch_ids), dim=1)
        full_h = torch.cat((prefix_hidden, branch_hidden), dim=1)
        full_lbl = torch.cat((prefix_labels, branch_labels), dim=1)
        shift_h = full_h[:, :-1, :]
        shift_lbl = full_lbl[:, 1:]
        with torch.no_grad():
            t_out = teacher_model.model(input_ids=full_ids, use_cache=False)
            t_shift_h = t_out.last_hidden_state[:, :-1, :]
    else:
        full_ids = torch.cat((prefix_ids.expand(branch_ids.shape[0], -1), branch_ids), dim=1) if prefix_ids.shape[1] > 0 else branch_ids
        s_fork = prefix_ids.shape[1]
        shift_h = branch_hidden[:, :-1, :]
        shift_lbl = branch_labels[:, 1:]
        with torch.no_grad():
            t_out = teacher_model.model(input_ids=full_ids, use_cache=False)
            t_shift_h = t_out.last_hidden_state[:, s_fork:-1, :]

    kl_sum = shift_h.new_zeros((), dtype=torch.float32)
    n_tot = 0
    for k in range(shift_h.shape[0]):
        valid_idx = torch.nonzero(shift_lbl[k] != -100, as_tuple=False).squeeze(-1)
        n_tok = int(valid_idx.numel())
        if n_tok == 0:
            continue
        n_tot += n_tok
        sh_v = shift_h[k, valid_idx, :]
        th_v = t_shift_h[k, valid_idx, :].detach()
        for c0 in range(0, n_tok, chunk_tokens):
            c1 = min(c0 + chunk_tokens, n_tok)
            sh_c = sh_v[c0:c1]
            th_c = th_v[c0:c1]

            def _kd_chunk(h_in: torch.Tensor, th_in: torch.Tensor) -> torch.Tensor:
                with torch.no_grad():
                    t_logp = F.log_softmax(teacher_model.lm_head(th_in).float(), dim=-1)
                    t_p = t_logp.exp()
                s_logp = F.log_softmax(student_lm_head(h_in).float(), dim=-1)
                return (t_p * (t_logp - s_logp)).sum()

            if torch.is_grad_enabled() and sh_c.requires_grad and (n_tok > chunk_tokens):
                c_kl = torch_checkpoint(_kd_chunk, sh_c, th_c, use_reentrant=False)
            else:
                c_kl = _kd_chunk(sh_c, th_c)
            kl_sum = kl_sum + c_kl
    if n_tot == 0:
        return branch_hidden.float().sum() * 0.0
    return kl_sum / float(n_tot)


def _compute_group_grad_norms(param_groups: Sequence[dict[str, Any]]) -> dict[str, float]:
    """Compute pre-clip L2 grad norm per param group (R11 visibility, handles both DTensor and Tensor)."""
    out: dict[str, float] = {}
    for g in param_groups:
        sq = 0.0
        for p in g["params"]:
            if p.grad is None:
                continue
            gn = p.grad.detach().float().norm(2)
            if hasattr(gn, "full_tensor"):
                gn = gn.full_tensor()
            val = float(gn.item())
            if math.isfinite(val):
                sq += val * val
        out[str(g["name"])] = round(math.sqrt(sq), 5)
    return out


def clip_gradients_for_step(
    param_groups: Sequence[dict[str, Any]],
    *,
    max_norm: float = 1.0,
    per_group: bool = False,
) -> tuple[float, dict[str, float]]:
    """Clip gradients globally (default, P2-0* compat) or decoupled by bucket (`backbone` vs `loop_bridge`).

    When `per_group=True` (Opus R11 suggestion `#96/#97`), `backbone` (dominated by 24 GDN layers with
    7–380× step-to-step norm variance) is clipped separately from `loop_bridge` (`bridge_A`, `bridge_Bq`,
    `scalars`) so GDN norm spikes cannot randomly squash Loop bridge updates on short A1 answer steps.
    Handles both standard Tensors and FSDP2 DTensors transparently.
    """
    def _clip_bucket(params: list[nn.Parameter]) -> float:
        if not params:
            return 0.0
        gn_t = torch.nn.utils.clip_grad_norm_(params, max_norm=float(max_norm))
        if hasattr(gn_t, "full_tensor"):
            gn_t = gn_t.full_tensor()
        return float(gn_t.item()) if torch.isfinite(gn_t) else float("nan")

    if not per_group:
        all_params = [p for g in param_groups for p in g["params"]]
        return _clip_bucket(all_params), {}

    buckets: dict[str, list[nn.Parameter]] = {}
    for g in param_groups:
        gname = str(g.get("name", "backbone"))
        if gname == "backbone":
            bname = "backbone"
        elif gname == "indexer":
            bname = "indexer"
        else:
            bname = "loop_bridge"
        buckets.setdefault(bname, []).extend(g["params"])

    bucket_norms: dict[str, float] = {}
    total_sq = 0.0
    all_finite = True
    for bname, params in buckets.items():
        bn = _clip_bucket(params)
        if math.isfinite(bn):
            bucket_norms[bname] = round(bn, 5)
            total_sq += bn * bn
        else:
            bucket_norms[bname] = float("nan")
            all_finite = False
    total_norm = math.sqrt(total_sq) if all_finite else float("nan")
    return total_norm, bucket_norms


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Gate P2-0 single-variable controlled training & IdxKL smoke harness.")
    p.add_argument("--arm", type=str, default="P2-0a", choices=list(VALID_ARMS))
    p.add_argument("--mode", type=str, default="train", choices=["train", "idxkl_smoke"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--model-id", "--model_id", dest="model_id", type=str, default="Qwen/Qwen3.5-4B")
    p.add_argument("--data-dir", "--data_dir", dest="data_dir", type=str, default=None)
    p.add_argument("--data-path", "--data_path", dest="data_path", type=str, default="data/p20_16k_v1/train.jsonl")
    p.add_argument("--output-dir", "--out_dir", "--output_dir", dest="output_dir", type=str, default=None)
    p.add_argument("--init-checkpoint", "--init_ckpt", "--init_checkpoint", dest="init_checkpoint", type=str, default=None)
    p.add_argument("--max-steps", "--max_steps", dest="max_steps", type=int, default=None)
    p.add_argument("--grad-accum", "--grad_accum", dest="grad_accum", type=int, default=2)
    p.add_argument("--save-steps", "--save_steps", dest="save_steps", type=str, default="120,240")
    p.add_argument("--log-interval", "--log_interval", dest="log_interval", type=int, default=10)
    p.add_argument("--telemetry-interval", "--telemetry_interval", dest="telemetry_interval", type=int, default=50)
    p.add_argument("--no-fsdp", "--no_fsdp", dest="no_fsdp", action="store_true")
    p.add_argument(
        "--force-fsdp",
        "--force_fsdp",
        dest="force_fsdp",
        action="store_true",
        help="Force FSDP2 (fully_shard) even with world_size=1 (for single-GPU FSDP2 smoke testing).",
    )
    p.add_argument("--dummy-smoke", "--dummy_smoke", dest="dummy_smoke", action="store_true")
    p.add_argument("--num-layers-override", "--num_layers_override", dest="num_layers_override", type=int, default=None)
    p.add_argument("--seq-len-override", "--seq_len_override", dest="seq_len_override", type=int, default=None)
    p.add_argument("--rho2-seq-len", "--rho2_seq_len", dest="rho2_seq_len", type=int, default=131072)
    p.add_argument(
        "--rho2-cache-path",
        "--rho2_cache_path",
        dest="rho2_cache_path",
        type=str,
        default=str(DEFAULT_PG19_128K_CACHE),
        help="Non-tiled 128K PG19-val cache JSON for run_rho2_probe (tiling is forbidden).",
    )
    p.add_argument("--skip-rho2-probe", dest="skip_rho2_probe", action="store_true")
    # v4.0 M2 arm flags (inert for P2-0*)
    p.add_argument(
        "--m2-budget",
        "--m2_budget",
        dest="m2_budget",
        type=int,
        default=DEFAULT_M2_BUDGET,
        help="Total remote token budget B for M2-a/b/c/d arms (default 128; 2R splits B//2 + B//2).",
    )
    p.add_argument(
        "--route-loss-weight",
        "--route_loss_weight",
        dest="route_loss_weight",
        type=float,
        default=None,
        help="Weight for explicit differentiable Round-2 routing supervision L_route (default 0.2 on M2-c, 0.0 elsewhere).",
    )
    p.add_argument(
        "--dense-comp-warmup-steps",
        "--dense_comp_warmup_steps",
        dest="dense_comp_warmup_steps",
        type=int,
        default=0,
        help="Flag-gated M2-d option: run Round 2 as dense softmax over C(i)\\S_1 for the first N steps (0=off).",
    )
    p.add_argument(
        "--base-kd-weight",
        "--base_kd_weight",
        dest="base_kd_weight",
        type=float,
        default=0.0,
        help="Flag-gated M2-d option: retention-bucket (R1/R2) Base logit KL distillation weight (0.0=off).",
    )
    p.add_argument(
        "--per-group-grad-clip",
        "--per_group_grad_clip",
        dest="per_group_grad_clip",
        action="store_true",
        help="Clip `backbone` separately from `loop_bridge` (`bridge_A`, `bridge_Bq`, `scalars`) so GDN norm swings do not squash bridge updates (default False for P2-0* compat).",
    )
    p.add_argument(
        "--grad-clip-norm",
        "--grad_clip_norm",
        dest="grad_clip_norm",
        type=float,
        default=1.0,
        help="Max L2 grad norm per clip bucket (default 1.0).",
    )
    # RecSA-grounded Score-Side Complement KL (`L_score_KL`), Anti-Shift Guard (`L_shift`), and Stage-1 Warmup (#99/#102)
    p.add_argument(
        "--route-kl-weight",
        "--route_kl_weight",
        dest="route_kl_weight",
        type=float,
        default=0.0,
        help="Weight for RecSA Score-Side Complement KL L_score_KL (default 0.0 for backward compat; e.g. 0.2-0.5).",
    )
    p.add_argument(
        "--route-kl-rand-queries",
        "--route_kl_rand_queries",
        dest="route_kl_rand_queries",
        type=int,
        default=32,
        help="Max deterministic random non-answer positions R sampled per (branch, layer) for L_score_KL (default 32).",
    )
    p.add_argument(
        "--route-kl-task-mult",
        "--route_kl_task_mult",
        dest="route_kl_task_mult",
        type=float,
        default=10.0,
        help="Task answer-position X weight multiplier relative to random positions R in teacher_ckpt mode (default 10.0).",
    )
    p.add_argument(
        "--route-kl-min-pos",
        "--route_kl_min_pos",
        dest="route_kl_min_pos",
        type=int,
        default=256,
        help="Minimum absolute causal position for random non-answer positions R in L_score_KL (default 256).",
    )
    p.add_argument(
        "--route-kl-teacher",
        "--route_kl_teacher",
        dest="route_kl_teacher",
        type=str,
        default="self_exact",
        choices=["self_exact", "teacher_ckpt"],
        help="Teacher source for L_score_KL: 'self_exact' (R-only manifold anchor, zero conflict with L_route at X) or 'teacher_ckpt' (frozen external teacher on R + deep-layer L15..L31 on X).",
    )
    p.add_argument(
        "--route-kl-teacher-ckpt",
        "--route_kl_teacher_ckpt",
        dest="route_kl_teacher_ckpt",
        type=str,
        default=None,
        help="Frozen teacher checkpoint path (or 'base') for --route-kl-teacher=teacher_ckpt (e.g. trained M2-a ckpt_step_240).",
    )
    p.add_argument(
        "--route-kl-deep-agg",
        "--route_kl_deep_agg",
        dest="route_kl_deep_agg",
        type=str,
        default="max",
        choices=["max", "mean"],
        help="Cross-layer aggregation across deep teacher layers (L15..L31) for task positions X (default 'max').",
    )
    p.add_argument(
        "--route-kl-task-min-gold-mass",
        "--route_kl_task_min_gold_mass",
        dest="route_kl_task_min_gold_mass",
        type=float,
        default=0.05,
        help="Minimum deep-teacher mass on G_gold\\S_1 required before distilling task position X (default 0.05).",
    )
    p.add_argument(
        "--route-shift-weight",
        "--route_shift_weight",
        dest="route_shift_weight",
        type=float,
        default=0.0,
        help="Weight for RecSA Eq.(7) anti-shift guard L_shift penalizing constant DC query shift (default 0.0; e.g. 0.1).",
    )
    p.add_argument(
        "--freeze-backbone-steps",
        "--freeze_backbone_steps",
        dest="freeze_backbone_steps",
        type=int,
        default=0,
        help="Stage-1 frozen-backbone bridge warmup steps (0=off; trains ONLY bridge/scalars with exact 0 backbone drift for steps 1..N).",
    )
    p.add_argument(
        "--stage1-steps",
        "--stage1_steps",
        dest="stage1_steps",
        type=int,
        default=None,
        help="Optional Stage-1 -> Stage-2 transition step (default None -> equals --freeze-backbone-steps). Decouples Stage-2 CE/LR/teacher transition from backbone unfreezing (e.g. --freeze-backbone-steps 180 --stage1-steps 120 --max-steps 180).",
    )
    p.add_argument(
        "--freeze-backbone-ce-weight",
        "--freeze_backbone_ce_weight",
        dest="freeze_backbone_ce_weight",
        type=float,
        default=None,
        help="Optional CE task_weight during Stage-1 warmup steps (default None: 0.0 if any route/KL supervision active, else 1.0).",
    )
    p.add_argument(
        "--stage2-route-loss-mult",
        "--stage2_route_loss_mult",
        dest="stage2_route_loss_mult",
        type=float,
        default=1.0,
        help="Multiplier on L_route (and on L_score_KL/L_shift unless --stage2-keep-self-kl is set) after --stage1-steps (e.g. 0.0 for pure RecSA Stage-2 CE_gt, default 1.0).",
    )
    p.add_argument(
        "--stage2-keep-self-kl",
        "--stage2_keep_self_kl",
        dest="stage2_keep_self_kl",
        action="store_true",
        default=False,
        help="In Stage 2 (step > stage1_steps), free external teacher_ckpt, switch L_score_KL to R-only self_exact, and keep L_score_KL + L_shift active at full weight while stage2_route_loss_mult gates L_route only.",
    )
    p.add_argument(
        "--bridge-input",
        "--bridge_input",
        dest="bridge_input",
        type=str,
        default="acc",
        choices=["acc", "remote_only"],
        help="Bridge input readout mode: 'acc' (accumulated o_loop, default) or 'remote_only' (pure remote o_rem = Attn(q_t, S_t), excluding sinks+local F(i)).",
    )
    p.add_argument(
        "--bridge-lr",
        "--bridge_lr",
        dest="bridge_lr",
        type=float,
        default=None,
        help="Optional override base LR for bridge_A & bridge_Bq (default None keeps 5e-5 / 1.5e-4; e.g. 5e-4 for Stage-1 warmup).",
    )
    p.add_argument(
        "--stage2-bridge-lr",
        "--stage2_bridge_lr",
        dest="stage2_bridge_lr",
        type=float,
        default=None,
        help="Optional Stage-2 base LR for bridge_A & bridge_Bq after --stage1-steps (e.g. 5e-5).",
    )
    p.add_argument(
        "--stage2-backbone-lr",
        "--stage2_backbone_lr",
        dest="stage2_backbone_lr",
        type=float,
        default=None,
        help="Optional Stage-2 base LR override for unfrozen backbone after --stage1-steps (default None -> spec.backbone_lr).",
    )
    p.add_argument(
        "--stage2-scalars-lr",
        "--stage2_scalars_lr",
        dest="stage2_scalars_lr",
        type=float,
        default=None,
        help="Optional Stage-2 base LR override for scalars (lambda_q) after --stage1-steps (default None -> scales 5e-3 by stage2_bridge_lr/bridge_lr when both are set).",
    )
    p.add_argument(
        "--init-backbone-from",
        "--init_backbone_from",
        dest="init_backbone_from",
        type=str,
        default=None,
        help="Initialize ONLY backbone weights from a checkpoint (e.g. trained M2-a ckpt_step_240), leaving LoopAttention bridge/scalars fresh.",
    )
    p.add_argument(
        "--disable-t3-mix",
        "--disable_t3_mix",
        dest="disable_t3_mix",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Force pure T=2 training without T=3 mixing (default True for M2-* arms, False for legacy P2-0* arms).",
    )
    p.add_argument(
        "--unfreeze-merge-bias",
        "--unfreeze_merge_bias",
        dest="unfreeze_merge_bias",
        action="store_true",
        default=False,
        help="Optional ablation: unfreeze Flat merge_bias b_h (initialized at 0.0) on 2-round M2-c/M2-d arms (default False: frozen at 0.0).",
    )
    p.add_argument(
        "--merge-bias-lr",
        "--merge_bias_lr",
        dest="merge_bias_lr",
        type=float,
        default=1.0e-3,
        help="Base learning rate for merge_bias b_h when --unfreeze-merge-bias is set (default 1e-3).",
    )
    return p.parse_args()


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _validate_cuda_visible_devices() -> None:
    """Abort before any CUDA use if CUDA_VISIBLE_DEVICES is unset (when GPUs exist) or includes forbidden GPUs 0/1/2."""
    cvd_raw = os.environ.get("CUDA_VISIBLE_DEVICES", None)
    if cvd_raw is not None:
        cvd = cvd_raw.strip()
        if cvd == "":
            return  # Explicit CPU-only invocation
        devs = [tok.strip() for tok in cvd.split(",") if tok.strip()]
        forbidden = [d for d in devs if d in {"0", "1", "2"}]
        if forbidden:
            raise RuntimeError(
                f"Forbidden physical GPU(s) {forbidden} in CUDA_VISIBLE_DEVICES={cvd!r}! "
                "GPUs 0, 1, 2 belong to other users; use only GPUs from {3,4,5,6,7}."
            )
        return
    if torch.cuda.is_available():
        raise RuntimeError(
            "CUDA_VISIBLE_DEVICES is unset! Set CUDA_VISIBLE_DEVICES explicitly using only allowed GPUs {3,4,5,6,7} "
            "(GPUs 0, 1, 2 belong to other users)."
        )


def _init_distributed(no_fsdp: bool, force_fsdp: bool = False) -> tuple[int, int, int, torch.device, bool]:
    _validate_cuda_visible_devices()
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    use_fsdp = (not no_fsdp) and (world_size > 1 or force_fsdp)
    if world_size > 1 or use_fsdp:
        if not torch.cuda.is_available():
            raise RuntimeError("FSDP2 / multi-rank distributed training requires CUDA")
        torch.cuda.set_device(local_rank)
        if "MASTER_ADDR" not in os.environ:
            os.environ["MASTER_ADDR"] = "127.0.0.1"
        if "MASTER_PORT" not in os.environ:
            os.environ["MASTER_PORT"] = str(_find_free_port())
        if "RANK" not in os.environ:
            os.environ["RANK"] = str(rank)
        if "WORLD_SIZE" not in os.environ:
            os.environ["WORLD_SIZE"] = str(world_size)
        device = torch.device(f"cuda:{local_rank}")
        dist.init_process_group(backend="nccl", rank=rank, world_size=world_size, device_id=device)
    else:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return rank, local_rank, world_size, device, use_fsdp


def main() -> None:
    args = parse_args()
    t_start = time.monotonic()
    rank, local_rank, world_size, device, use_fsdp = _init_distributed(args.no_fsdp, force_fsdp=args.force_fsdp)

    torch.manual_seed(args.seed + rank)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed + rank)
        # BF16-valued activations promoted to FP32 are exact in TF32 (7-bit <= 10-bit mantissa),
        # accelerating FP32 QK/PV & chunked prob_max matmuls on H200 with zero routing flips.
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    random.seed(args.seed + rank)

    spec = get_arm_spec(args.arm, m2_budget=args.m2_budget, route_loss_weight=args.route_loss_weight)
    route_loss_weight = (
        spec.default_route_loss_weight if args.route_loss_weight is None else float(args.route_loss_weight)
    )
    max_steps = args.max_steps if args.max_steps is not None else (200 if args.mode == "idxkl_smoke" else 240)
    save_steps = {int(s.strip()) for s in args.save_steps.split(",") if s.strip()}
    if max_steps not in save_steps:
        save_steps.add(max_steps)

    out_dir = (
        Path(args.output_dir)
        if args.output_dir is not None
        else Path("runs/p20_pilot") / (f"idxkl_smoke_seed{args.seed}" if args.mode == "idxkl_smoke" else f"{args.arm}_seed{args.seed}")
    )
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
    if dist.is_available() and dist.is_initialized():
        dist.barrier()

    data_path = (Path(args.data_dir) / "train.jsonl") if args.data_dir is not None else Path(args.data_path)
    if args.dummy_smoke:
        rows = make_dummy_smoke_rows(
            num_rows=max(16, max_steps * world_size * args.grad_accum),
            seq_len=args.seq_len_override or 256,
        )
    else:
        rows = load_train_rows(data_path, seed=args.seed)

    base_model_sha = resolve_base_model_sha(args.model_id)
    if rank == 0:
        print(
            f"[P2-0] arm={spec.arm} mode={args.mode} seed={args.seed} world_size={world_size} "
            f"fsdp={use_fsdp} max_steps={max_steps} grad_accum={args.grad_accum} rows={len(rows)} "
            f"base_sha={base_model_sha}"
        )

    # Load Qwen3.5-4B from local offline cache ONLY.
    # CRITICAL (P1-c): `train` mode loads FP32 master parameters so AdamW steps at backbone lr=2.5e-6
    # and scalar lr=5e-3 (under WSD decay) are never quantized to 0 by BF16 ULP! Compute runs in BF16 via
    # FSDP2 MixedPrecisionPolicy(param_dtype=bf16, reduce_dtype=fp32) or single-GPU torch.autocast(bf16).
    load_dtype = torch.float32 if args.mode == "train" else torch.bfloat16
    model = Qwen3_5ForCausalLM.from_pretrained(
        args.model_id,
        local_files_only=True,
        dtype=load_dtype,
        attn_implementation="eager",
    )
    if args.num_layers_override is not None:
        # Keep only a subset of layers (always keeping at least 1 full-attention layer) for fast smoke tests
        model.model.layers = nn.ModuleList(list(model.model.layers)[: args.num_layers_override])

    # Patch full-attention layers with LoopAttention v1.2-prog (inherits load_dtype -> FP32 in train mode)
    loop_cfg = build_loop_config(
        spec,
        router_type="exact_qk",
        enable_indexer_grad=False,
        bridge_input=args.bridge_input,
    )
    patched_layers = patch_qwen35_model(model, loop_config=loop_cfg)
    assert len(patched_layers) >= 1, "Expected at least 1 patched full-attention layer"

    # Optionally load an initial checkpoint (full strict load for idxkl_smoke) OR backbone-only (`--init-backbone-from`)
    if args.init_checkpoint is not None and args.init_backbone_from is not None:
        raise ValueError("Specify at most one of --init-checkpoint or --init-backbone-from")
    if args.init_checkpoint is not None:
        ckpt_path = Path(args.init_checkpoint)
        weights_file = ckpt_path / "model.pt" if ckpt_path.is_dir() else ckpt_path
        init_sd = torch.load(weights_file, map_location="cpu", weights_only=True)
        model.load_state_dict(init_sd, strict=True)
        if rank == 0:
            print(f"[P2-0] Loaded init checkpoint from {weights_file}")
    elif args.init_backbone_from is not None:
        bb_stats = load_backbone_weights_from_checkpoint(
            model,
            args.init_backbone_from,
            allow_layer_subset=(args.num_layers_override is not None),
        )
        if rank == 0:
            print(f"[P2-0] Initialized backbone-only from {args.init_backbone_from}: {bb_stats}")

    # Resolve RecSA L_score_KL teacher mode & Stage-1 frozen-backbone warmup config
    route_kl_teacher = args.route_kl_teacher
    if args.route_kl_teacher_ckpt is not None and route_kl_teacher == "self_exact":
        route_kl_teacher = "teacher_ckpt"
    if float(args.route_kl_weight) > 0.0 and route_kl_teacher == "teacher_ckpt" and not args.route_kl_teacher_ckpt:
        raise ValueError("--route-kl-teacher=teacher_ckpt requires --route-kl-teacher-ckpt (<ckpt_dir> or 'base')")
    freeze_backbone_steps = max(0, int(args.freeze_backbone_steps))
    if args.stage1_steps is not None and int(args.stage1_steps) < 0:
        raise ValueError(f"--stage1-steps must be >= 0, got {args.stage1_steps}")
    stage1_steps = freeze_backbone_steps if args.stage1_steps is None else int(args.stage1_steps)
    full_frozen_backbone = args.mode == "train" and (freeze_backbone_steps >= max_steps)
    disable_t3_mix = (not spec.allow_t3_mix) if args.disable_t3_mix is None else bool(args.disable_t3_mix)

    if bool(args.unfreeze_merge_bias) and spec.num_rounds == 1:
        raise ValueError("--unfreeze-merge-bias requires a multi-round arm (num_rounds >= 2)")
    effective_freeze_bh = spec.freeze_merge_bias and (not bool(args.unfreeze_merge_bias))

    # Mode-specific surgery
    if args.mode == "idxkl_smoke":
        loop_cfg = build_loop_config(spec, router_type="indexer", enable_indexer_grad=True, bridge_input=args.bridge_input)
        patched_layers = patch_qwen35_model(model, router_type="indexer", enable_indexer_grad=True, bridge_input=args.bridge_input)
        # Keep frozen backbone in BF16 and promote trainable BlockIndexer master weights to FP32!
        for ll in get_loop_attention_layers(model):
            assert ll.indexer is not None
            ll.indexer.float()
        for name, param in model.named_parameters():
            param.requires_grad = ".indexer." in name
    else:
        for layer_mod in get_loop_attention_layers(model):
            if spec.use_q_lora:
                layer_mod.q_proj = HeadInterleavedQLoRAProj(
                    layer_mod.q_proj,
                    num_heads=layer_mod.num_attention_heads,
                    head_dim=layer_mod.head_dim,
                    rank=spec.q_lora_rank,
                    alpha=spec.q_lora_alpha,
                )
            if spec.num_rounds == 1:
                # Freeze unused LoopAttention bridge/scalar params in ALL 1R arms (P2-0d, M2-a, M2-b, M2-dense)
                for pname in ("bridge_A", "bridge_Bq", "bridge_P"):
                    sub = getattr(layer_mod, pname, None)
                    if sub is not None:
                        for p in sub.parameters():
                            p.requires_grad = False
                layer_mod.lambda_q.requires_grad = False
                layer_mod.merge_bias.requires_grad = False
            elif effective_freeze_bh:
                # M2-c / M2-d default: freeze b_h strictly at 0.0 (Flat, zero merge_bias grad)
                with torch.no_grad():
                    layer_mod.merge_bias.zero_()
                layer_mod.merge_bias.requires_grad = False
            elif spec.freeze_merge_bias and bool(args.unfreeze_merge_bias):
                # Optional ablation: initialize Flat b_h at 0.0 and allow CE_gt to calibrate it
                with torch.no_grad():
                    layer_mod.merge_bias.zero_()
                layer_mod.merge_bias.requires_grad = True
        if freeze_backbone_steps > 0:
            if spec.num_rounds < 2 and (not spec.use_q_lora):
                raise ValueError("--freeze-backbone-steps requires trainable bridge/adapter parameters (num_rounds >= 2 or q-LoRA)")
            if full_frozen_backbone:
                # Pure Stage-1 warmup (freeze_backbone_steps >= max_steps): freeze backbone before FSDP2 & optimizer!
                for name, param in model.named_parameters():
                    if not (
                        _is_loop_bridge_or_indexer_key(name)
                        or name.endswith(".self_attn.q_proj.lora_A.weight")
                        or name.endswith(".self_attn.q_proj.lora_B.weight")
                    ):
                        param.requires_grad = False

    loop_layers = get_loop_attention_layers(model)
    num_heads = loop_layers[0].num_attention_heads
    head_dim = loop_layers[0].head_dim

    # Assert & log exact initial effective round budgets and B_total (P1-b guard)
    init_effective_budgets = [
        loop_layers[0].get_round_budget(t, num_rounds=spec.num_rounds) for t in range(spec.num_rounds)
    ]
    assert loop_layers[0].B_total == spec.b_total, f"Expected B_total={spec.b_total}, got {loop_layers[0].B_total}"
    assert sum(init_effective_budgets) == spec.b_total, (
        f"Arm {spec.arm} effective budgets {init_effective_budgets} sum to {sum(init_effective_budgets)} != B_total={spec.b_total}"
    )
    if rank == 0:
        print(
            f"[P2-0] Budget audit: arm={spec.arm} mode={loop_layers[0].mode} "
            f"B_total={loop_layers[0].B_total} effective_round_budgets={init_effective_budgets} "
            f"allow_inj={spec.allow_injection} route_w={route_loss_weight} "
            f"route_kl_w={args.route_kl_weight}({route_kl_teacher}) route_shift_w={args.route_shift_weight} "
            f"freeze_bb_steps={freeze_backbone_steps} stage1_steps={stage1_steps} "
            f"stage2_keep_self_kl={bool(args.stage2_keep_self_kl)} stage2_bb_lr={args.stage2_backbone_lr} "
            f"stage2_scalars_lr={args.stage2_scalars_lr} disable_t3={disable_t3_mix} "
            f"freeze_bh={effective_freeze_bh} merge_bias_lr={args.merge_bias_lr if not effective_freeze_bh else 0.0} "
            f"dense_comp_warmup={args.dense_comp_warmup_steps} "
            f"base_kd_w={args.base_kd_weight}"
        )

    route_kl_teacher_model: nn.Module | None = None
    route_kl_teacher_state: dict[str, Any] | None = None
    route_kl_teacher_layers: list[int] = []
    if args.mode == "train" and float(args.route_kl_weight) > 0.0 and route_kl_teacher == "teacher_ckpt":
        assert args.route_kl_teacher_ckpt is not None
        route_kl_teacher_model = Qwen3_5ForCausalLM.from_pretrained(
            args.model_id,
            local_files_only=True,
            dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
            attn_implementation="eager",
        )
        if args.num_layers_override is not None:
            route_kl_teacher_model.model.layers = nn.ModuleList(
                list(route_kl_teacher_model.model.layers)[: args.num_layers_override]
            )
        t_cfg = build_route_kl_teacher_loop_config(spec.b_total)
        route_kl_teacher_layers = patch_qwen35_model(route_kl_teacher_model, loop_config=t_cfg)
        if str(args.route_kl_teacher_ckpt).strip().lower() != "base":
            t_stats = load_backbone_weights_from_checkpoint(
                route_kl_teacher_model,
                args.route_kl_teacher_ckpt,
                allow_layer_subset=(args.num_layers_override is not None),
            )
            if rank == 0:
                print(
                    f"[P2-0] Loaded frozen L_score_KL teacher (mode={t_cfg.mode}, T={t_cfg.num_rounds}) "
                    f"from {args.route_kl_teacher_ckpt}: {t_stats}"
                )
        elif rank == 0:
            print(f"[P2-0] Loaded frozen L_score_KL base teacher (mode={t_cfg.mode}, T={t_cfg.num_rounds})")
        route_kl_teacher_model.to(device).eval()
        for p in route_kl_teacher_model.parameters():
            p.requires_grad = False
        route_kl_teacher_state = _install_teacher_capture_hooks(get_loop_attention_layers(route_kl_teacher_model))

    base_teacher_model: nn.Module | None = None
    if args.mode == "train" and args.base_kd_weight > 0.0:
        base_teacher_model = Qwen3_5ForCausalLM.from_pretrained(
            args.model_id,
            local_files_only=True,
            dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
            attn_implementation="sdpa",
        ).to(device)
        if args.num_layers_override is not None:
            base_teacher_model.model.layers = nn.ModuleList(list(base_teacher_model.model.layers)[: args.num_layers_override])
        base_teacher_model.eval()
        for p in base_teacher_model.parameters():
            p.requires_grad = False

    telemetry = LayerTelemetryBuffer()
    hook_state = install_p20_loop_hooks(loop_layers, telemetry)

    # Wrap all decoder layers in PrefixForkLayer for FSDP2 & checkpoint compatibility
    for i in range(len(model.model.layers)):
        model.model.layers[i] = PrefixForkLayer(model.model.layers[i])

    # Apply FSDP2 (for train mode when world_size > 1 or --force-fsdp; idxkl_smoke streams frozen backbone & all-reduces only 24M indexer grads)
    use_fsdp_active = use_fsdp and (args.mode == "train")
    train_module: nn.Module = PrefixForkTrainWrapper(model) if args.mode == "train" else model
    if use_fsdp_active:
        mp_policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
        for layer in model.model.layers:
            fully_shard(layer, mp_policy=mp_policy)
        fully_shard(train_module, mp_policy=mp_policy)
    else:
        train_module.to(device)

    param_groups, group_counts = build_optimizer_param_groups(
        train_module,
        spec,
        mode=args.mode,
        merge_bias_lr=(float(args.merge_bias_lr) if bool(args.unfreeze_merge_bias) else None),
    )
    trainable_params = [p for g in param_groups for p in g["params"]]
    assert all(p.dtype == torch.float32 for p in trainable_params), (
        "All trainable master parameters must be torch.float32 to avoid BF16 ULP update underflow!"
    )
    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), eps=1e-8)

    # Snapshot a reference backbone weight to verify non-zero FP32 update after training (P1-c check)
    ref_backbone_param: nn.Parameter | None = None
    ref_backbone_before: torch.Tensor | None = None
    if args.mode == "train":
        ref_backbone_param = loop_layers[0].k_proj.weight
        rb = ref_backbone_param.detach()
        if hasattr(rb, "full_tensor"):
            rb = rb.full_tensor()
        ref_backbone_before = rb.float().cpu().clone()

    if rank == 0:
        print(
            f"[P2-0] Trainable param groups (all FP32 master): {group_counts} "
            f"(total={sum(group_counts.values()):,})"
        )

    metrics_path = out_dir / "metrics.jsonl"
    metrics_f = metrics_path.open("w", encoding="utf-8") if rank == 0 else None
    saved_ckpts: list[str] = []
    last_telemetry: dict[str, Any] = {}
    last_omega_telemetry: dict[str, Any] = {}
    last_loss = 0.0
    rows_per_step = world_size * args.grad_accum

    train_module.train()
    for step in range(1, max_steps + 1):
        step_t0 = time.monotonic()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(device)

        is_backbone_frozen_step = (args.mode == "train") and (step <= freeze_backbone_steps)
        is_stage1 = (args.mode == "train") and (stage1_steps > 0) and (step <= stage1_steps)
        is_stage2 = (args.mode == "train") and (stage1_steps > 0) and (step > stage1_steps)
        if should_release_stage2_teacher(
            is_stage2=is_stage2,
            stage2_route_loss_mult=float(args.stage2_route_loss_mult),
            stage2_keep_self_kl=bool(args.stage2_keep_self_kl),
            teacher_model=route_kl_teacher_model,
        ):
            assert route_kl_teacher_model is not None
            detach_teacher_capture_hooks(route_kl_teacher_model, route_kl_teacher_state)
            route_kl_teacher_model = None
            route_kl_teacher_state = None
            route_kl_teacher_layers = []
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if rank == 0:
                rel_reason = (
                    "stage2_keep_self_kl=True (switching L_score_KL to self_exact)"
                    if bool(args.stage2_keep_self_kl)
                    else "stage2_route_loss_mult=0.0"
                )
                print(
                    f"[P2-0] Stage-2 entry (step={step}): released frozen route_kl_teacher_model ({rel_reason})",
                    flush=True,
                )

        eff_route_mult = float(args.stage2_route_loss_mult) if is_stage2 else 1.0
        eff_kl_mult = 1.0 if (is_stage2 and bool(args.stage2_keep_self_kl)) else eff_route_mult
        eff_shift_mult = 1.0 if (is_stage2 and bool(args.stage2_keep_self_kl)) else eff_route_mult
        active_route_kl_teacher = "self_exact" if (is_stage2 and bool(args.stage2_keep_self_kl)) else route_kl_teacher

        route_grad_scale_step = (
            float(route_loss_weight) * eff_route_mult / float(len(loop_layers) * args.grad_accum)
            if (args.mode == "train" and route_loss_weight > 0.0 and eff_route_mult > 0.0 and spec.num_rounds >= 2)
            else 0.0
        )
        route_kl_grad_scale_step = (
            float(args.route_kl_weight) * eff_kl_mult / float(len(loop_layers) * args.grad_accum)
            if (args.mode == "train" and float(args.route_kl_weight) > 0.0 and eff_kl_mult > 0.0 and spec.num_rounds >= 2)
            else 0.0
        )
        route_shift_grad_scale_step = (
            float(args.route_shift_weight) * eff_shift_mult / float(len(loop_layers) * args.grad_accum)
            if (args.mode == "train" and float(args.route_shift_weight) > 0.0 and eff_shift_mult > 0.0 and spec.num_rounds >= 2)
            else 0.0
        )
        if is_stage1:
            has_route_sup = (route_grad_scale_step > 0.0) or (route_kl_grad_scale_step > 0.0)
            step_task_weight = (
                float(args.freeze_backbone_ce_weight)
                if args.freeze_backbone_ce_weight is not None
                else (0.0 if has_route_sup else 1.0)
            )
        else:
            step_task_weight = 1.0

        lr_mult = wsd_lr_multiplier(step, max_steps)
        stage1_sched_mult = wsd_lr_multiplier(step, max(1, stage1_steps)) if is_stage1 else lr_mult
        stage2_sched_mult = (
            wsd_lr_multiplier(step - stage1_steps, max(1, max_steps - stage1_steps)) if is_stage2 else lr_mult
        )
        bb_stage2_mult = (
            0.0
            if is_backbone_frozen_step
            else (
                wsd_lr_multiplier(step - freeze_backbone_steps, max(1, max_steps - freeze_backbone_steps))
                if freeze_backbone_steps > 0
                else (stage2_sched_mult if (is_stage2 and args.stage2_backbone_lr is not None) else lr_mult)
            )
        )
        if stage1_steps > 0:
            bridge_sched_mult = stage1_sched_mult if is_stage1 else stage2_sched_mult
            scalars_sched_mult = stage1_sched_mult if is_stage1 else stage2_sched_mult
        else:
            bridge_sched_mult = lr_mult
            scalars_sched_mult = lr_mult

        for g in optimizer.param_groups:
            if g["name"] == "backbone":
                bb_base_lr = (
                    float(args.stage2_backbone_lr)
                    if (is_stage2 and args.stage2_backbone_lr is not None)
                    else spec.backbone_lr
                )
                g["lr"] = bb_base_lr * bb_stage2_mult
                continue
            elif g["name"] == "bridge_A":
                if is_stage2 and args.stage2_bridge_lr is not None:
                    base_lr = float(args.stage2_bridge_lr)
                elif args.bridge_lr is not None:
                    base_lr = float(args.bridge_lr)
                else:
                    base_lr = 5.0e-5
                g["lr"] = base_lr * bridge_sched_mult
                continue
            elif g["name"] == "bridge_Bq":
                if is_stage2 and args.stage2_bridge_lr is not None:
                    base_lr = float(args.stage2_bridge_lr)
                elif args.bridge_lr is not None:
                    base_lr = float(args.bridge_lr)
                else:
                    base_lr = 1.5e-4
                g["lr"] = base_lr * bridge_sched_mult
                continue
            elif g["name"] == "scalars":
                if is_stage2:
                    if args.stage2_scalars_lr is not None:
                        s_base_lr = float(args.stage2_scalars_lr)
                    elif (
                        args.stage2_bridge_lr is not None
                        and args.bridge_lr is not None
                        and float(args.bridge_lr) > 0.0
                    ):
                        s_base_lr = 5.0e-3 * (float(args.stage2_bridge_lr) / float(args.bridge_lr))
                    else:
                        s_base_lr = 5.0e-3
                else:
                    s_base_lr = 5.0e-3
                g["lr"] = s_base_lr * scalars_sched_mult
                continue
            elif g["name"] == "merge_bias":
                if is_stage1 and step_task_weight == 0.0:
                    g["lr"] = 0.0
                elif is_stage2:
                    g["lr"] = float(args.merge_bias_lr) * stage2_sched_mult
                else:
                    g["lr"] = float(args.merge_bias_lr) * lr_mult
                continue
            elif g["name"] == "indexer":
                base_lr = 1.0e-3
            else:
                base_lr = spec.backbone_lr
            g["lr"] = base_lr * lr_mult

        rounds, round_budgets = sample_round_config(step, spec, args.seed, disable_t3_mix=disable_t3_mix)
        expected_sum = (
            (3 * (spec.b_total // 2))
            if (rounds == 3 and len(round_budgets) == 3 and round_budgets[1] == (spec.b_total // 2))
            else spec.b_total
        )
        assert sum(round_budgets) == expected_sum, f"Invalid round_budgets={round_budgets} for rounds={rounds}"
        for ll in loop_layers:
            ll.round_budgets = round_budgets
        eff_step_budgets = [loop_layers[0].get_round_budget(t, num_rounds=rounds) for t in range(rounds)]
        assert eff_step_budgets == list(round_budgets), f"Budget mismatch: {eff_step_budgets} != {list(round_budgets)}"

        inj_prob = get_injection_prob(step) if (args.mode == "train" and spec.allow_injection) else 0.0
        capture_tel = (
            step == 1
            or (step % args.telemetry_interval == 0)
            or (step in save_steps)
            or (step == max_steps)
        )
        telemetry.reset()
        hook_state["capture_telemetry"] = capture_tel
        hook_state["step"] = step
        hook_state["seed"] = int(args.seed)
        hook_state["route_grad_scale"] = route_grad_scale_step
        hook_state["route_kl_grad_scale"] = route_kl_grad_scale_step
        hook_state["route_shift_grad_scale"] = route_shift_grad_scale_step
        hook_state["route_kl_teacher"] = active_route_kl_teacher
        hook_state["route_kl_rand_queries"] = int(args.route_kl_rand_queries)
        hook_state["route_kl_task_mult"] = float(args.route_kl_task_mult)
        hook_state["route_kl_min_pos"] = int(args.route_kl_min_pos)
        hook_state["route_kl_task_min_gold_mass"] = float(args.route_kl_task_min_gold_mass)
        hook_state["teacher_cache"] = None
        hook_state["dense_comp_active"] = (
            args.mode == "train"
            and spec.num_rounds >= 2
            and args.dense_comp_warmup_steps > 0
            and step <= args.dense_comp_warmup_steps
        )

        optimizer.zero_grad(set_to_none=True)
        step_loss_accum = 0.0
        step_tokens = 0
        buckets_seen: list[str] = []

        for ga in range(args.grad_accum):
            hook_state["ga_idx"] = ga
            row_idx = ((step - 1) * rows_per_step + ga * world_size + rank) % len(rows)
            raw_row = rows[row_idx]
            buckets_seen.append(str(raw_row["bucket"]))

            inj_rng = random.Random(args.seed * 100_003 + step * 997 + ga * 31 + rank)
            inject_this_row = spec.allow_injection and (inj_prob > 0.0) and (inj_rng.random() < inj_prob)
            prep = prepare_row(
                raw_row,
                device=device,
                spec=spec,
                inject_active=inject_this_row,
                route_supervision_active=(float(hook_state["route_grad_scale"]) > 0.0),
                tail_window=TAIL_WINDOW,
                seq_len_override=args.seq_len_override,
            )
            hook_state["plan"] = prep.injection_plan
            if (
                args.mode == "train"
                and route_kl_teacher_model is not None
                and route_kl_teacher_state is not None
                and active_route_kl_teacher == "teacher_ckpt"
                and float(hook_state["route_kl_grad_scale"]) > 0.0
            ):
                rng_seed_base = int(args.seed) * 1_000_003 + int(step) * 10_007 + int(ga) * 313
                hook_state["teacher_cache"] = extract_teacher_kl_cache(
                    route_kl_teacher_model,
                    route_kl_teacher_state,
                    route_kl_teacher_layers,
                    prep,
                    rand_queries=int(args.route_kl_rand_queries),
                    min_pos=int(args.route_kl_min_pos),
                    deep_agg=str(args.route_kl_deep_agg),
                    rng_seed_base=rng_seed_base,
                )
            else:
                hook_state["teacher_cache"] = None

            if args.mode == "train":
                ac_ctx = (
                    torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                    if ((not use_fsdp_active) and device.type == "cuda")
                    else contextlib.nullcontext()
                )
                want_kd = (
                    (base_teacher_model is not None)
                    and (args.base_kd_weight > 0.0)
                    and (prep.bucket in ("R1", "R2"))
                    and (not is_backbone_frozen_step)
                )
                with ac_ctx:
                    row_loss, n_toks = train_module(
                        prep.prefix_ids,
                        prep.branch_ids,
                        prep.branch_keep_masks,
                        branch_attention_mask=prep.branch_attention_mask,
                        branch_labels=prep.branch_labels,
                        prefix_labels=prep.prefix_labels,
                        num_rounds=rounds,
                        task_weight=step_task_weight,
                        chunk_tokens=CE_CHUNK_TOKENS,
                        base_teacher_model=(base_teacher_model if want_kd else None),
                        base_kd_weight=(float(args.base_kd_weight) if want_kd else 0.0),
                    )
                (row_loss / float(args.grad_accum)).backward()
                step_loss_accum += float(row_loss.detach().item())
                step_tokens += n_toks
            else:
                # Stage-2 IdxKL smoke: stream frozen backbone layer-by-layer and backprop per-layer IdxKL
                use_teacher_s1 = step <= (max_steps // 2)
                with torch.no_grad():
                    h_pre = model.model.embed_tokens(prep.prefix_ids)
                    h_br = model.model.embed_tokens(prep.branch_ids)
                    s_f = h_pre.shape[1]
                    k_b, m_l, _ = h_br.shape
                    pre_pos = torch.arange(0, s_f, device=device, dtype=torch.long).view(1, 1, s_f).expand(3, 1, s_f)
                    br_pos = (s_f + torch.arange(0, m_l, device=device, dtype=torch.long)).view(1, 1, m_l).expand(3, k_b, m_l)
                    cos_pre, sin_pre = model.model.rotary_emb(h_pre, pre_pos)
                    cos_br, sin_br = model.model.rotary_emb(h_br, br_pos)

                kl_layers_sum = 0.0
                n_global = 0
                for wrapper in model.model.layers:
                    dec_layer = wrapper.layer if isinstance(wrapper, PrefixForkLayer) else wrapper
                    ltype = getattr(dec_layer, "layer_type", None)
                    if ltype == "full_attention" or (ltype is None and hasattr(dec_layer, "self_attn")):
                        with torch.no_grad():
                            u_pre = dec_layer.input_layernorm(h_pre)
                            u_br = dec_layer.input_layernorm(h_br)
                        mix_pre, mix_br, kl_v = run_idxkl_layer_step(
                            dec_layer.self_attn,
                            u_pre,
                            u_br,
                            cos_pre,
                            sin_pre,
                            cos_br,
                            sin_br,
                            prep.branch_keep_masks,
                            num_rounds=rounds,
                            use_teacher_s1=use_teacher_s1,
                            grad_scale=1.0 / float(args.grad_accum * len(loop_layers)),
                        )
                        kl_layers_sum += kl_v
                        n_global += 1
                        with torch.no_grad():
                            h_pre = h_pre + mix_pre
                            h_pre = h_pre + dec_layer.mlp(dec_layer.post_attention_layernorm(h_pre))
                            h_br = h_br + mix_br
                            h_br = h_br + dec_layer.mlp(dec_layer.post_attention_layernorm(h_br))
                    else:
                        with torch.no_grad():
                            h_pre, h_br = forward_decoder_layer_prefix_fork(
                                dec_layer,
                                h_pre,
                                h_br,
                                prefix_position_embeddings=(cos_pre, sin_pre),
                                branch_position_embeddings=(cos_br, sin_br),
                                branch_keep_mask=prep.branch_keep_masks,
                                require_aligned_64=True,
                            )
                step_loss_accum += kl_layers_sum / float(max(1, n_global))
                step_tokens += int(prep.branch_keep_masks.sum().item())

        hook_state["teacher_cache"] = None
        # During Stage-1 frozen-backbone warmup (0 < freeze_backbone_steps < max_steps), clear any backbone grads
        # BEFORE clipping and AdamW step so backbone drift is bitwise 0.0 and AdamW states stay pristine until Stage 2!
        if is_backbone_frozen_step and (not full_frozen_backbone):
            for g in param_groups:
                if g["name"] == "backbone":
                    for p in g["params"]:
                        p.grad = None
        # During Stage 1 with CE=0, clear merge_bias zero grads so b_h stays bitwise 0.0 and AdamW moments start fresh in Stage 2!
        if is_stage1 and step_task_weight == 0.0:
            for g in param_groups:
                if g["name"] == "merge_bias":
                    for p in g["params"]:
                        p.grad = None

        # Average indexer grads across ranks in idxkl_smoke multi-GPU mode
        if args.mode == "idxkl_smoke" and dist.is_available() and dist.is_initialized():
            for p in trainable_params:
                if p.grad is not None:
                    dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)

        should_log_step = step == 1 or (step % args.log_interval == 0) or capture_tel
        group_grad_norms = _compute_group_grad_norms(param_groups) if should_log_step else {}

        grad_norm, clip_bucket_norms = clip_gradients_for_step(
            param_groups,
            max_norm=float(args.grad_clip_norm),
            per_group=bool(args.per_group_grad_clip),
        )
        optimizer.step()

        # Clamp progressive merge bias b_h in [-8, 8] (only when trainable) and indexer temperatures > 0
        for ll in loop_layers:
            if args.mode == "train" and ll.merge_bias.requires_grad:
                ll.clamp_merge_bias(-8.0, 8.0)
            if ll.indexer is not None and args.mode == "idxkl_smoke":
                ll.indexer.clamp_temperatures(1e-4, 100.0)

        step_loss = step_loss_accum / float(args.grad_accum)
        if dist.is_available() and dist.is_initialized():
            loss_t = torch.tensor(step_loss, device=device, dtype=torch.float32)
            dist.all_reduce(loss_t, op=dist.ReduceOp.AVG)
            step_loss = float(loss_t.item())
        last_loss = step_loss

        step_time = time.monotonic() - step_t0
        peak_mem_gib = (torch.cuda.max_memory_allocated(device) / (1024**3)) if torch.cuda.is_available() else 0.0

        # Pool lightweight route & cos(q1, q2) stats on every logged step; full LSE telemetry on telemetry steps
        route_summary = build_route_step_summary(telemetry, device=device) if should_log_step else {}
        tel_payload: dict[str, Any] = {}
        omega_tel_payload: dict[str, Any] = {}
        if capture_tel:
            omega_tel_payload, tel_payload = build_step_telemetry(
                loop_layers,
                telemetry,
                num_heads=num_heads,
                device=device,
            )
            last_telemetry = tel_payload
            last_omega_telemetry = omega_tel_payload

        if rank == 0 and should_log_step:
            rec = {
                "step": step,
                "arm": spec.arm,
                "mode": args.mode,
                "loss": round(step_loss, 6),
                "grad_norm": round(grad_norm, 5) if math.isfinite(grad_norm) else None,
                "group_grad_norms": group_grad_norms,
                "clip_bucket_norms": clip_bucket_norms if clip_bucket_norms else None,
                "per_group_grad_clip": bool(args.per_group_grad_clip),
                "lr_mult": round(lr_mult, 5),
                "group_lrs": {str(g["name"]): round(float(g["lr"]), 9) for g in optimizer.param_groups},
                "num_rounds": rounds,
                "round_budgets": list(round_budgets),
                "injection_prob": round(inj_prob, 5),
                "dense_comp_active": bool(hook_state["dense_comp_active"]),
                "backbone_frozen": bool(is_backbone_frozen_step),
                "stage2_active": bool(is_stage2),
                "route_kl_teacher_active": active_route_kl_teacher,
                "task_weight": float(step_task_weight),
                "route_loss": route_summary.get("route_loss"),
                "route_top_hit_rate": route_summary.get("route_top_hit_rate"),
                "route_kl_rand": route_summary.get("route_kl_rand"),
                "route_kl_task": route_summary.get("route_kl_task"),
                "route_shift": route_summary.get("route_shift"),
                "mean_cos_q1_q2": route_summary.get("mean_cos_q1_q2"),
                "mean_cos_q1_q2_X": route_summary.get("mean_cos_q1_q2_X"),
                "mean_cos_q1_q2_R": route_summary.get("mean_cos_q1_q2_R"),
                "tokens_rank0": step_tokens,
                "buckets_rank0": buckets_seen,
                "step_time_sec": round(step_time, 3),
                "peak_mem_gib": round(peak_mem_gib, 3),
            }
            if tel_payload:
                rec["omega_telemetry"] = omega_tel_payload
                rec["telemetry"] = tel_payload
            assert metrics_f is not None
            metrics_f.write(json.dumps(rec) + "\n")
            metrics_f.flush()
            active_str = (
                f" active>=0.15={tel_payload['num_layers_active_15']}/{len(loop_layers)} "
                f"inj={tel_payload['injection_fraction']:.3f}"
                if tel_payload
                else ""
            )
            route_str = (
                f" l_route={route_summary['route_loss']:.3f} hit={route_summary['route_top_hit_rate']:.3f}"
                if route_summary.get("route_loss") is not None
                else ""
            )
            kl_parts: list[str] = []
            if route_summary.get("route_kl_rand") is not None:
                kl_parts.append(f"kl_r={route_summary['route_kl_rand']:.3f}")
            if route_summary.get("route_kl_task") is not None:
                kl_parts.append(f"kl_t={route_summary['route_kl_task']:.3f}")
            if route_summary.get("route_shift") is not None:
                kl_parts.append(f"sh={route_summary['route_shift']:.4f}")
            kl_str = (" " + " ".join(kl_parts)) if kl_parts else ""
            cos_parts: list[str] = []
            if route_summary.get("mean_cos_q1_q2") is not None:
                cos_parts.append(f"cos12={route_summary['mean_cos_q1_q2']:.4f}")
            if route_summary.get("mean_cos_q1_q2_X") is not None:
                cos_parts.append(f"cosX={route_summary['mean_cos_q1_q2_X']:.4f}")
            if route_summary.get("mean_cos_q1_q2_R") is not None:
                cos_parts.append(f"cosR={route_summary['mean_cos_q1_q2_R']:.4f}")
            cos_str = (" " + " ".join(cos_parts)) if cos_parts else ""
            print(
                f"[step {step:3d}/{max_steps}] loss={step_loss:.4f} gnorm={grad_norm:.3f} "
                f"T={rounds}{list(round_budgets)} p_inj={inj_prob:.2f}{route_str}{kl_str}{cos_str} "
                f"t={step_time:.2f}s mem={peak_mem_gib:.2f}GiB{active_str}",
                flush=True,
            )

        if step in save_steps:
            ckpt_dir = out_dir / f"ckpt_step_{step}"
            save_p20_checkpoint(
                train_module,
                ckpt_dir=ckpt_dir,
                spec=spec,
                loop_config=loop_cfg,
                patched_layers=patched_layers,
                model_id=args.model_id,
                base_model_sha=base_model_sha,
                seed=args.seed,
                step=step,
                mode=args.mode,
                use_fsdp=use_fsdp_active,
                rank=rank,
                num_heads=num_heads,
                head_dim=head_dim,
            )
            if rank == 0:
                saved_ckpts.append(str(ckpt_dir))
                print(f"[P2-0] Saved checkpoint -> {ckpt_dir}", flush=True)

    # Optional non-tiled 128K rho_2 probe after IdxKL smoke (forbids tiling training rows!)
    rho2_results: dict[str, Any] | None = None
    if args.mode == "idxkl_smoke" and (not args.skip_rho2_probe) and rank == 0:
        model.eval()
        rho2_results = run_rho2_probe(
            model,
            seq_len=args.rho2_seq_len,
            eval_tail_q=min(256, max(16, args.rho2_seq_len // 8)),
            device=device,
            seed=args.seed,
            sample_ids=None,
            cache_path=args.rho2_cache_path,
        )
        print(
            f"[P2-0 IdxKL rho_2 @ {args.rho2_seq_len} ({rho2_results['source']})] "
            f"mean_rho_1={rho2_results['mean_rho_1']:.4f}, "
            f"mean_rho_2={rho2_results['mean_rho_2']:.4f}, "
            f"ov1={rho2_results['mean_top64_overlap_1']:.4f}, "
            f"ov2={rho2_results['mean_top64_overlap_2']:.4f}",
            flush=True,
        )

    backbone_max_delta: float | None = None
    if ref_backbone_param is not None and ref_backbone_before is not None:
        rb_after = ref_backbone_param.detach()
        if hasattr(rb_after, "full_tensor"):
            rb_after = rb_after.full_tensor()
        backbone_max_delta = float((rb_after.float().cpu() - ref_backbone_before).abs().max().item())

    if metrics_f is not None:
        metrics_f.close()

    if rank == 0:
        wall_time = time.monotonic() - t_start
        summary_metrics: dict[str, Any] = {
            "arm": spec.arm,
            "mode": args.mode,
            "max_steps": max_steps,
            "world_size": world_size,
            "grad_accum": args.grad_accum,
            "final_loss": round(last_loss, 6),
            "B_total": int(loop_layers[0].B_total),
            "effective_initial_round_budgets": init_effective_budgets,
            "master_param_dtype": "float32",
            "per_group_grad_clip": bool(args.per_group_grad_clip),
            "grad_clip_norm": float(args.grad_clip_norm),
            "route_loss_weight": float(route_loss_weight),
            "route_kl_weight": float(args.route_kl_weight),
            "route_kl_teacher": route_kl_teacher,
            "route_kl_teacher_ckpt": args.route_kl_teacher_ckpt,
            "route_kl_rand_queries": int(args.route_kl_rand_queries),
            "route_kl_task_mult": float(args.route_kl_task_mult),
            "route_shift_weight": float(args.route_shift_weight),
            "freeze_backbone_steps": int(freeze_backbone_steps),
            "stage1_steps": int(stage1_steps),
            "stage2_route_loss_mult": float(args.stage2_route_loss_mult),
            "stage2_keep_self_kl": bool(args.stage2_keep_self_kl),
            "bridge_input": str(args.bridge_input),
            "bridge_lr": args.bridge_lr,
            "stage2_bridge_lr": args.stage2_bridge_lr,
            "stage2_backbone_lr": args.stage2_backbone_lr,
            "stage2_scalars_lr": args.stage2_scalars_lr,
            "unfreeze_merge_bias": bool(args.unfreeze_merge_bias),
            "merge_bias_lr": (float(args.merge_bias_lr) if bool(args.unfreeze_merge_bias) else 0.0),
            "init_backbone_from": args.init_backbone_from,
            "disable_t3_mix": bool(disable_t3_mix),
            "backbone_max_delta": backbone_max_delta,
            "trainable_param_counts": group_counts,
            "patched_layers": patched_layers,
            "saved_checkpoints": saved_ckpts,
            "omega_telemetry": last_omega_telemetry,
            "final_telemetry": last_telemetry,
        }
        if rho2_results is not None:
            summary_metrics["rho2_probe"] = rho2_results
        summary = collect_repro_metadata(
            base_model_sha=base_model_sha,
            seed=args.seed,
            wall_time_sec=wall_time,
            metrics=summary_metrics,
        )
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"[P2-0] Complete in {wall_time:.1f}s -> {out_dir / 'summary.json'}", flush=True)

    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
