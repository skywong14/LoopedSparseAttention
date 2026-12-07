"""Gate P2-0 multi-GPU evaluation harness, paired cluster bootstrap, and decision-table evaluator.

Evaluates a `Gate P2-0` checkpoint (validating `loop_geometry.json` and `base_model_sha`) on
`data/p20_16k_v1/eval/` using the unified `1024`-token zero-metadata blind tail window
(`s = align4_floor(max(68, N_prompt - 1024))`, `enable_thinking=False`):
  1. `vt_final_800.jsonl` (`k = 2..8`, per-hop accuracy, `k >= 3` aggregate, hop frontier `k*`,
     and live per-layer `mean(1 - omega)` telemetry on tail queries).
  2. `musique_16k_256.jsonl` (strictly separate from `k >= 3`: open-book F1 & EM + closed-book
     baseline F1/EM + `delta_closed_book`).
  3. `guardrails_200.jsonl` (`100` GSM8K + `100` IFEval via official `lm_eval` IFEval verifier)
     plus dual-type leakage auditing:
       (i)  Template prefix leakage (`Answer:` / `Evidence:`) across all benchmarks;
       (ii) GSM8K no-reasoning short-answer leakage (responses lacking intermediate steps).

Also provides `paired_cluster_bootstrap(..., n_resamples=4000)` and `evaluate_gate_p20_decision(...)`
implementing the exact `Gate P2-0` release rules (`agent_notes/08_p2_master_plan.md` §2.2 &
`reviews/claude_opus55_xhigh_v31_review.md` §4 B1–B4).

GPU Safety: HARD-RESTRICTED to GPUs `{3, 4, 5, 6, 7}` (GPUs `0, 1, 2` are strictly forbidden).
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import dataclasses
import glob
import json
import math
import os
import platform
import re
import socket
import string
import subprocess
import sys
import time
import types
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

import numpy as np
from scipy import stats as scipy_stats
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, Qwen3_5ForCausalLM

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.models.loop_attention import LoopAttention, LoopAttentionConfig
from src.models.prefix_fork import compute_fork_boundary
from src.models.qwen35_patch import get_loop_attention_layers, patch_qwen35_model
from src.utils.repro_meta import collect_repro_meta

ALLOWED_GPUS: tuple[int, ...] = (3, 4, 5, 6, 7)
DEFAULT_MODEL_ID = "Qwen/Qwen3.5-4B"
DEFAULT_TAIL_WINDOW = 1024
DEFAULT_PREFILL_CHUNK = 2048
PY_BIN = os.environ.get("LOOPATTN_PYTHON", sys.executable)
HF_CACHE_HUB = Path(os.environ.get("HF_HUB_CACHE", str(Path.home() / ".cache" / "huggingface" / "hub")))


# ==============================================================================
# Reproducibility Metadata & GPU Guard (`CLAUDE.md` §1 & §4)
# ==============================================================================


def assert_cuda_env_allowed() -> list[int]:
    """Enforce strict GPU isolation in single-worker / direct CLI execution BEFORE any CUDA call.

    - Unset `CUDA_VISIBLE_DEVICES`: HARD ABORT (prevents silently landing on physical GPU 0!).
    - Empty `CUDA_VISIBLE_DEVICES=""`: allowed (CPU-only mode, 0 GPUs exposed).
    - Non-empty `CUDA_VISIBLE_DEVICES`: every entry MUST be an integer in `ALLOWED_GPUS = (3, 4, 5, 6, 7)`.
    """
    raw = os.environ.get("CUDA_VISIBLE_DEVICES")
    if raw is None:
        raise RuntimeError(
            "SAFETY VIOLATION: CUDA_VISIBLE_DEVICES is unset in single-worker mode "
            "(would expose physical GPUs 0,1,2 belonging to other users). "
            f"Set CUDA_VISIBLE_DEVICES within {ALLOWED_GPUS} or pass --gpus."
        )
    if raw.strip() == "":
        return []
    return parse_and_validate_gpus(raw)


def parse_and_validate_gpus(gpus_str: str) -> list[int]:
    """Parse comma-separated GPU IDs and enforce strict isolation from GPUs 0, 1, 2."""
    gpus = [int(x.strip()) for x in gpus_str.split(",") if x.strip()]
    if not gpus:
        raise ValueError("--gpus must specify at least one GPU in {3,4,5,6,7}")
    if len(set(gpus)) != len(gpus):
        raise ValueError(f"Duplicate GPU IDs in --gpus={gpus_str}")
    for g in gpus:
        if g not in ALLOWED_GPUS:
            raise ValueError(
                f"SAFETY VIOLATION: GPU {g} is forbidden (GPUs 0,1,2 belong to other users). "
                f"Allowed GPUs: {ALLOWED_GPUS}"
            )
    return gpus


def resolve_local_base_model_sha(model_id: str = DEFAULT_MODEL_ID) -> str:
    """Resolve the local HF snapshot SHA for `model_id` without network access."""
    repo_dir = HF_CACHE_HUB / f"models--{model_id.replace('/', '--')}"
    refs_main = repo_dir / "refs" / "main"
    if refs_main.is_file():
        return refs_main.read_text(encoding="utf-8").strip()
    snaps = sorted((repo_dir / "snapshots").glob("*"))
    if snaps:
        return snaps[-1].name
    return "unknown"


def query_allowed_gpu_info(gpus: Sequence[int]) -> list[dict[str, Any]]:
    """Query hardware metadata strictly for validated GPUs in `{3,4,5,6,7}` without opening CUDA contexts."""
    for g in gpus:
        if int(g) not in ALLOWED_GPUS:
            raise ValueError(f"Refusing to query disallowed GPU {g}; allowed: {ALLOWED_GPUS}")
    id_str = ",".join(str(int(g)) for g in gpus)
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={id_str}",
                "--query-gpu=index,name,memory.total",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        info: list[dict[str, Any]] = []
        for local_idx, line in enumerate(out.strip().splitlines()):
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 3:
                info.append(
                    {
                        "local_index": local_idx,
                        "physical_index": int(parts[0]),
                        "name": parts[1],
                        "total_memory_gib": round(float(parts[2]) / 1024.0, 2),
                    }
                )
        return info
    except Exception:
        return []


def collect_repro_metadata(
    *,
    command: Sequence[str] | str,
    seed: int,
    wall_time_sec: float,
    metrics: dict[str, Any],
    base_model_sha: str | None = None,
    cuda_visible_devices: str | None = None,
    gpu_info_override: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build the full `CLAUDE.md` §4 reproducibility dictionary + `code_sha256` & exact `conda_env` via `repro_meta`."""
    return collect_repro_meta(
        command=command,
        seed=seed,
        wall_time_sec=wall_time_sec,
        metrics=metrics,
        base_model_sha=base_model_sha or resolve_local_base_model_sha(DEFAULT_MODEL_ID),
        repo_root=_REPO_ROOT,
        cuda_visible_devices=cuda_visible_devices,
        gpu_info_override=gpu_info_override,
    )


# ==============================================================================
# Official Google IFEval Loader (offline, avoids `sacrebleu` in lm_eval.tasks)
# ==============================================================================


_IFEVAL_UTILS_CACHE: Any | None = None


def _load_official_ifeval_utils() -> Any:
    """Load `lm_eval.tasks.ifeval.utils` cleanly without triggering `lm_eval.tasks.__init__` (`sacrebleu`)."""
    global _IFEVAL_UTILS_CACHE
    if _IFEVAL_UTILS_CACHE is not None:
        return _IFEVAL_UTILS_CACHE

    import lm_eval

    ifeval_dir = Path(lm_eval.__file__).parent / "tasks" / "ifeval"
    if not (ifeval_dir / "utils.py").is_file():
        raise FileNotFoundError(f"Official lm_eval IFEval module not found at {ifeval_dir}")

    for pkg_name, pkg_path in (
        ("lm_eval.tasks", [str(ifeval_dir.parent)]),
        ("lm_eval.tasks.ifeval", [str(ifeval_dir)]),
    ):
        if pkg_name not in sys.modules:
            stub = types.ModuleType(pkg_name)
            stub.__path__ = pkg_path  # type: ignore[attr-defined]
            sys.modules[pkg_name] = stub

    from lm_eval.tasks.ifeval import utils as ifeval_utils  # type: ignore

    _IFEVAL_UTILS_CACHE = ifeval_utils
    return ifeval_utils


# ==============================================================================
# Scoring & Dual-Type Leakage Detectors
# ==============================================================================


_TEMPLATE_PREFIX_RE = re.compile(r"(?:^|\n)\s*(?:Answer|Evidence)\s*:", flags=re.IGNORECASE)
_CALC_OP_RE = re.compile(
    r"(?:\d[\d,\.]*\s*[\+\-\*\/×÷=]\s*\d)|(?:\b(?:step\s*\d|first,|next,|then,|therefore|total\s*=|equals)\b)",
    flags=re.IGNORECASE,
)
_NUMBER_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")
_ARTICLES_RE = re.compile(r"\b(a|an|the)\b")


def detect_template_prefix_leakage(text: str) -> bool:
    """Type-1 leakage: detects `Answer:` or `Evidence:` prefix strings in generated responses."""
    return bool(_TEMPLATE_PREFIX_RE.search(text))


def detect_gsm8k_no_reasoning_leakage(text: str) -> bool:
    """Type-2 leakage: detects collapsed GSM8K short answers lacking intermediate reasoning/calculation."""
    stripped = text.strip()
    if len(stripped) < 40:
        return True
    has_calc = bool(_CALC_OP_RE.search(stripped))
    nonempty_lines = [ln for ln in stripped.splitlines() if ln.strip()]
    distinct_nums = set(_NUMBER_RE.findall(stripped))
    if (not has_calc) and (len(stripped) < 120 or len(nonempty_lines) <= 1 or len(distinct_nums) <= 1):
        return True
    return False


def normalize_squad_answer(s: str) -> str:
    """Official SQuAD / MuSiQue normalization (lowercase, strip punct, articles, extra whitespace)."""
    s = s.lower()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = _ARTICLES_RE.sub(" ", s)
    return " ".join(s.split())


def squad_f1_single(pred: str, gold: str) -> float:
    p_toks = normalize_squad_answer(pred).split()
    g_toks = normalize_squad_answer(gold).split()
    if not p_toks and not g_toks:
        return 1.0
    if not p_toks or not g_toks:
        return 0.0
    common = collections.Counter(p_toks) & collections.Counter(g_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    prec = num_same / len(p_toks)
    rec = num_same / len(g_toks)
    return 2.0 * prec * rec / (prec + rec)


def score_musique_prediction(pred: str, gold_answer: str, aliases: Sequence[str] = ()) -> tuple[float, float]:
    """Return `(em, f1)` maximized over `[gold_answer, *aliases]`."""
    candidates = [gold_answer, *[a for a in aliases if a]]
    pred_norm = normalize_squad_answer(pred)
    best_em = 0.0
    best_f1 = 0.0
    for g in candidates:
        if pred_norm == normalize_squad_answer(g):
            best_em = 1.0
        best_f1 = max(best_f1, squad_f1_single(pred, g))
    return best_em, best_f1


def score_vt_prediction(pred: str, gold_answer: str) -> bool:
    """Score single-word VT-final prediction (whitespace & case normalized exact match)."""
    p = pred.strip().rstrip(".,;:!?").strip().lower()
    g = gold_answer.strip().lower()
    return p == g


def _extract_boxed(text: str) -> str | None:
    """Extract the last `\\boxed{...}` content supporting nested braces."""
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return None
    start = idx + len("\\boxed{")
    depth = 1
    pos = start
    while pos < len(text) and depth > 0:
        if text[pos] == "{":
            depth += 1
        elif text[pos] == "}":
            depth -= 1
        pos += 1
    if depth != 0:
        return None
    return text[start : pos - 1].strip()


def _parse_numeric(raw: str | None) -> float | None:
    if raw is None:
        return None
    cleaned = raw.replace(",", "").replace("$", "").replace("%", "").strip()
    m = _NUMBER_RE.findall(cleaned)
    if not m:
        return None
    try:
        return float(m[-1].replace(",", ""))
    except ValueError:
        return None


def extract_gsm8k_answer(text: str) -> str | None:
    """Extract final numeric answer from GSM8K response (`\\boxed`, `####`, phrase, or last number)."""
    boxed = _extract_boxed(text)
    if boxed is not None:
        val = _parse_numeric(boxed)
        if val is not None:
            return boxed
    m_hash = re.findall(r"####\s*([^\n]+)", text)
    if m_hash:
        return m_hash[-1].strip()
    m_phrase = re.findall(
        r"(?:final answer|the answer)\s*(?:is|:)\s*\$?\s*([-+]?\d[\d,]*(?:\.\d+)?)",
        text,
        flags=re.IGNORECASE,
    )
    if m_phrase:
        return m_phrase[-1].strip()
    nums = _NUMBER_RE.findall(text)
    return nums[-1] if nums else None


def score_gsm8k_prediction(pred: str, gold_answer: str) -> tuple[bool, str | None]:
    extracted = extract_gsm8k_answer(pred)
    p_num = _parse_numeric(extracted)
    g_num = _parse_numeric(gold_answer)
    if p_num is None or g_num is None:
        return False, extracted
    return abs(p_num - g_num) < 1e-6, extracted


def score_ifeval_prediction(item: dict[str, Any], pred: str) -> dict[str, Any]:
    """Score one IFEval item with official `lm_eval` strict and loose verifiers."""
    ifeval_utils = _load_official_ifeval_utils()
    inp = ifeval_utils.InputExample(
        key=int(item["key"]),
        instruction_id_list=list(item["instruction_id_list"]),
        prompt=str(item["prompt"]),
        kwargs=list(item["kwargs"]),
    )
    out_strict = ifeval_utils.test_instruction_following_strict(inp, pred)
    out_loose = ifeval_utils.test_instruction_following_loose(inp, pred)
    return {
        "prompt_strict": bool(out_strict.follow_all_instructions),
        "inst_strict_list": [bool(x) for x in out_strict.follow_instruction_list],
        "prompt_loose": bool(out_loose.follow_all_instructions),
        "inst_loose_list": [bool(x) for x in out_loose.follow_instruction_list],
    }


# ==============================================================================
# Checkpoint Loader + `loop_geometry.json` Validator + Eval Omega Telemetry
# ==============================================================================


def validate_loop_geometry(
    geom: dict[str, Any],
    *,
    expected_base_model_sha: str | None = None,
    strict_sha: bool = True,
) -> dict[str, Any]:
    """Validate pinned `loop_geometry.json` fields before running evaluation."""
    required = ("base_model_id", "base_model_sha", "loop_config")
    for k in required:
        if k not in geom:
            raise ValueError(f"loop_geometry.json missing required key '{k}'")

    local_sha = expected_base_model_sha or resolve_local_base_model_sha(geom["base_model_id"])
    ckpt_sha = str(geom["base_model_sha"])
    if strict_sha and local_sha != "unknown" and ckpt_sha != local_sha:
        raise ValueError(
            f"loop_geometry.json base_model_sha mismatch: checkpoint={ckpt_sha} vs local={local_sha}"
        )

    loop_cfg = geom["loop_config"]
    r_block = int(geom.get("r_block", loop_cfg.get("r_block", 4)))
    if int(loop_cfg.get("r_block", r_block)) != r_block:
        raise ValueError(f"r_block mismatch in loop_geometry.json: top={r_block} vs loop_config={loop_cfg.get('r_block')}")
    if "B_rem" in geom and "B_total" in loop_cfg and int(geom["B_rem"]) != int(loop_cfg["B_total"]):
        raise ValueError(f"B_rem ({geom['B_rem']}) != loop_config.B_total ({loop_cfg['B_total']})")
    if "progressive_lse" in geom and "progressive_lse" in loop_cfg:
        if bool(geom["progressive_lse"]) != bool(loop_cfg["progressive_lse"]):
            raise ValueError("progressive_lse mismatch between top-level and loop_config in loop_geometry.json")

    # Budget consistency guards (prevents 1-round / P2-0d from silently inheriting B_1=256 < B_total=512)
    mode = str(loop_cfg.get("mode", "disjoint_loop_sparse"))
    num_rounds = int(loop_cfg.get("num_rounds", 2))
    ablation = str(loop_cfg.get("ablation", "none"))
    b_total = loop_cfg.get("B_total")
    b_1 = loop_cfg.get("B_1")
    b_2 = loop_cfg.get("B_2")
    if b_total is not None:
        b_total_i = int(b_total)
        if num_rounds == 1 or mode == "one_shot_sparse":
            if b_1 is not None and int(b_1) != b_total_i:
                raise ValueError(
                    f"1-round / one_shot_sparse budget mismatch in loop_geometry.json: B_1={b_1} != B_total={b_total_i}"
                )
            if b_2 is not None and int(b_2) != 0:
                raise ValueError(
                    f"1-round / one_shot_sparse cannot have non-zero B_2={b_2} in loop_geometry.json"
                )
        elif num_rounds == 2 and mode == "disjoint_loop_sparse" and ablation != "locked_index":
            if b_1 is not None and b_2 is not None and (int(b_1) + int(b_2) != b_total_i):
                raise ValueError(
                    f"2-round budget mismatch in loop_geometry.json: B_1({b_1}) + B_2({b_2}) != B_total({b_total_i})"
                )
            if b_1 is not None and int(b_1) > b_total_i:
                raise ValueError(
                    f"2-round budget mismatch in loop_geometry.json: B_1({b_1}) > B_total({b_total_i})"
                )
    return geom


def load_model_and_geometry(
    checkpoint: str,
    device: torch.device,
    *,
    base_model_id: str = DEFAULT_MODEL_ID,
    dtype: torch.dtype = torch.bfloat16,
    strict_sha: bool = True,
    override_loop_config: dict[str, Any] | None = None,
) -> tuple[Qwen3_5ForCausalLM, dict[str, Any]]:
    """Load `Qwen3_5ForCausalLM` from either a `Gate P2-0` checkpoint dir or `"base"`."""
    local_sha = resolve_local_base_model_sha(base_model_id)

    if checkpoint == "base":
        model = Qwen3_5ForCausalLM.from_pretrained(
            base_model_id,
            local_files_only=True,
            dtype=dtype,
            attn_implementation="eager",
        ).to(device)
        geom: dict[str, Any] = {
            "arm": "base",
            "seed": 0,
            "step": 0,
            "base_model_id": base_model_id,
            "base_model_sha": local_sha,
            "tail_window": DEFAULT_TAIL_WINDOW,
            "layer_indices": [],
            "loop_config": override_loop_config,
        }
        if override_loop_config is not None:
            valid_fields = {f.name for f in dataclasses.fields(LoopAttentionConfig)}
            filtered = {k: v for k, v in override_loop_config.items() if k in valid_fields}
            patched = patch_qwen35_model(model, loop_config=LoopAttentionConfig(**filtered))
            geom["layer_indices"] = patched
            geom["patched_layers"] = patched
        model.eval()
        return model, geom

    ckpt_dir = Path(checkpoint)
    geom_path = ckpt_dir / "loop_geometry.json"
    if not geom_path.is_file():
        raise FileNotFoundError(f"Expected loop_geometry.json inside checkpoint dir {ckpt_dir}")
    geom = json.loads(geom_path.read_text(encoding="utf-8"))
    validate_loop_geometry(geom, expected_base_model_sha=local_sha, strict_sha=strict_sha)

    resolved_model_id = str(geom.get("base_model_id", base_model_id))
    model = Qwen3_5ForCausalLM.from_pretrained(
        resolved_model_id,
        local_files_only=True,
        dtype=dtype,
        attn_implementation="eager",
    ).to(device)

    loop_cfg_dict = dict(geom["loop_config"])
    valid_fields = {f.name for f in dataclasses.fields(LoopAttentionConfig)}
    filtered_cfg = {k: v for k, v in loop_cfg_dict.items() if k in valid_fields}
    layer_indices = geom.get("layer_indices", geom.get("patched_layers", None))
    patch_qwen35_model(model, loop_config=LoopAttentionConfig(**filtered_cfg), layer_indices=layer_indices)

    weights_name = str(geom.get("weights_file", "model.pt"))
    weights_path = ckpt_dir / weights_name
    if not weights_path.is_file():
        # Fall back cleanly between model.pt and model.safetensors
        alt_pt = ckpt_dir / "model.pt"
        alt_st = ckpt_dir / "model.safetensors"
        if alt_pt.is_file():
            weights_path = alt_pt
        elif alt_st.is_file():
            weights_path = alt_st
        else:
            raise FileNotFoundError(f"No weights file found in {ckpt_dir} (looked for {weights_name}, model.pt, model.safetensors)")

    if weights_path.suffix == ".safetensors":
        from safetensors.torch import load_file as safetensors_load_file

        state_dict = safetensors_load_file(str(weights_path), device="cpu")
    else:
        state_dict = torch.load(str(weights_path), map_location="cpu", weights_only=True)
        if isinstance(state_dict, dict) and "state_dict" in state_dict and not any(
            k.startswith("model.") for k in state_dict
        ):
            state_dict = state_dict["state_dict"]

    model.load_state_dict(state_dict, strict=True)
    model.to(device=device, dtype=dtype)
    model.eval()
    return model, geom


class _OmegaTelemetryCollector:
    """Non-intrusive context manager capturing per-layer Round-2 `mean(1 - omega)` & `lse_acc - lse_t`."""

    def __init__(self, model: Qwen3_5ForCausalLM, max_samples_per_layer: int = 200_000) -> None:
        self.model = model
        self.max_samples = max_samples_per_layer
        self._orig_methods: list[tuple[LoopAttention, Callable[..., Any]]] = []
        self._sum_one_minus_omega: dict[int, float] = {}
        self._count: dict[int, int] = {}
        self._samples_1m_omega: dict[int, list[np.ndarray]] = {}
        self._samples_lse_diff: dict[int, list[np.ndarray]] = {}
        self._layer_max_abs_b: dict[int, float] = {}

    def __enter__(self) -> "_OmegaTelemetryCollector":
        for mod in get_loop_attention_layers(self.model):
            lidx = int(mod.layer_idx)
            self._sum_one_minus_omega[lidx] = 0.0
            self._count[lidx] = 0
            self._samples_1m_omega[lidx] = []
            self._samples_lse_diff[lidx] = []
            self._layer_max_abs_b[lidx] = float(mod.merge_bias.detach().float().abs().max().item())

            orig_merge = mod._lse_merge
            self._orig_methods.append((mod, orig_merge))

            def _make_wrapped(m: LoopAttention, fn: Callable[..., Any], layer_id: int) -> Callable[..., Any]:
                def _wrapped(
                    o_acc: torch.Tensor,
                    lse_acc: torch.Tensor,
                    a_t: torch.Tensor,
                    lse_t: torch.Tensor,
                    has_st: torch.Tensor,
                    r_idx: int = 1,
                ) -> tuple[torch.Tensor, torch.Tensor]:
                    if r_idx == 1:
                        with torch.no_grad():
                            la = lse_acc.float()
                            lt = lse_t.float()
                            mult = float(r_idx) if m.progressive_lse else 1.0
                            bias = (mult * m.merge_bias.float()).view(1, 1, m.num_attention_heads)
                            both = torch.isfinite(la) & has_st & torch.isfinite(lt)
                            if bool(both.any().item()):
                                diff = (la - lt)[both]
                                omega = torch.sigmoid(diff - bias.expand_as(la)[both])
                                one_m = 1.0 - omega
                                self._sum_one_minus_omega[layer_id] += float(one_m.sum().item())
                                self._count[layer_id] += int(one_m.numel())
                                cur_n = sum(arr.size for arr in self._samples_1m_omega[layer_id])
                                if cur_n < self.max_samples:
                                    take = min(int(one_m.numel()), self.max_samples - cur_n)
                                    self._samples_1m_omega[layer_id].append(one_m[:take].cpu().numpy())
                                    self._samples_lse_diff[layer_id].append(diff[:take].cpu().numpy())
                    return fn(o_acc, lse_acc, a_t, lse_t, has_st, r_idx=r_idx)

                return _wrapped

            mod._lse_merge = _make_wrapped(mod, orig_merge, lidx)  # type: ignore[method-assign]
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        for mod, orig_merge in self._orig_methods:
            mod._lse_merge = orig_merge  # type: ignore[method-assign]
        self._orig_methods.clear()

    def summary(self) -> dict[str, Any]:
        layers_out: dict[str, dict[str, Any]] = {}
        active_ge_015 = 0
        for lidx in sorted(self._count):
            cnt = self._count[lidx]
            mean_1m = (self._sum_one_minus_omega[lidx] / cnt) if cnt > 0 else 0.0
            if cnt > 0 and mean_1m >= 0.15:
                active_ge_015 += 1
            if self._samples_1m_omega[lidx]:
                arr_1m = np.concatenate(self._samples_1m_omega[lidx])
                arr_ld = np.concatenate(self._samples_lse_diff[lidx])
                q_1m = [round(float(x), 5) for x in np.quantile(arr_1m, [0.1, 0.5, 0.9])]
                q_ld = [round(float(x), 5) for x in np.quantile(arr_ld, [0.1, 0.5, 0.9])]
            else:
                q_1m = [0.0, 0.0, 0.0]
                q_ld = [0.0, 0.0, 0.0]
            layers_out[str(lidx)] = {
                "count": cnt,
                "sum_1_minus_omega": self._sum_one_minus_omega[lidx],
                "mean_1_minus_omega": round(mean_1m, 6),
                "one_minus_omega_p10_p50_p90": q_1m,
                "lse_diff_p10_p50_p90": q_ld,
                "max_abs_b_h": round(self._layer_max_abs_b[lidx], 6),
            }
        return {
            "num_layers_mean_1_minus_omega_ge_015": active_ge_015,
            "layers": layers_out,
        }


def merge_omega_summaries(shard_summaries: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Merge per-shard omega telemetry summaries exactly via sufficient statistics (sum, count)."""
    valid = [s for s in shard_summaries if s and s.get("layers")]
    if not valid:
        return {"num_layers_mean_1_minus_omega_ge_015": 0, "layers": {}}

    layer_ids = sorted({lid for s in valid for lid in s["layers"]}, key=int)
    merged_layers: dict[str, dict[str, Any]] = {}
    active = 0
    for lid in layer_ids:
        tot_cnt = sum(int(s["layers"][lid]["count"]) for s in valid if lid in s["layers"])
        tot_sum = sum(float(s["layers"][lid]["sum_1_minus_omega"]) for s in valid if lid in s["layers"])
        mean_1m = (tot_sum / tot_cnt) if tot_cnt > 0 else 0.0
        if tot_cnt > 0 and mean_1m >= 0.15:
            active += 1
        max_b = max(float(s["layers"][lid]["max_abs_b_h"]) for s in valid if lid in s["layers"])
        merged_layers[lid] = {
            "count": tot_cnt,
            "sum_1_minus_omega": tot_sum,
            "mean_1_minus_omega": round(mean_1m, 6),
            "max_abs_b_h": round(max_b, 6),
        }
    return {"num_layers_mean_1_minus_omega_ge_015": active, "layers": merged_layers}


# ==============================================================================
# v4.0 M2 Causal Evaluation Helpers: Reversible Intervention, Topology Classifier,
# Gold-Hop Coverage, Conditional-Omega AUROC, & Final-Token Query Shift
# ==============================================================================

_VT_RECORD_FACT_RE = re.compile(r"Record:\s*(\S+)\s*\[(\w+)\]\s*=>\s*([^\s.;]+)")
_VT_A1_FACT_RE = re.compile(r"The\s+(\w+)\s+of\s+(\S+)\s+is\s+([^\s.;]+)\.")


def classify_vt_row_clean_polluted(row: dict[str, Any], decoded_prompt: str) -> tuple[bool, bool]:
    """Classify one VT row into `(is_clean_all, is_polluted)` matching `#62/#69/#71/#122` decoy-topology slices."""
    if "chain_entities" not in row or "relations" not in row:
        return False, False
    facts = _VT_RECORD_FACT_RE.findall(decoded_prompt)
    if not facts:
        a1_facts = _VT_A1_FACT_RE.findall(decoded_prompt)
        facts = [(u, rel, v) for rel, u, v in a1_facts]
    adj: dict[str, list[tuple[str, str]]] = {}
    for u, rel, v in facts:
        adj.setdefault(u, []).append((rel, v))
    chain = list(row["chain_entities"])
    rels = list(row["relations"])
    tot_ext = 0
    for h_i, gold_rel in enumerate(rels):
        if h_i + 1 >= len(chain):
            break
        u = chain[h_i]
        gold_next = chain[h_i + 1]
        for rel, v in adj.get(u, ()):
            if rel == gold_rel and v == gold_next:
                continue
            if v in adj:
                tot_ext += 1
    return (tot_ext == 0), (tot_ext > 0)


def compute_musique_cluster_ids(
    rows: Sequence[dict[str, Any]],
    tok: Any | None = None,
) -> dict[str, str]:
    """Derive honest connected-component `cluster_id`s for MuSiQue rows (`P1-9`).

    Unions rows sharing either:
      1. Any sub-question ID encoded in `musique_dev_id` (`<hop>__<sq1>_<sq2>_...`), or
      2. Any supporting paragraph text surrounding `gold_answer_token_spans` (when `input_ids` & `tok` are available).
    Yields exact `C=327` connected components on `musique_16k_800.jsonl` (`C=337` from `musique_dev_id` alone).
    """
    n = len(rows)
    if n == 0:
        return {}
    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[ra] = rb

    seen_sq: dict[str, int] = {}
    seen_para: dict[str, int] = {}
    can_decode = tok is not None and hasattr(tok, "decode")
    for idx, r in enumerate(rows):
        mid = str(r.get("musique_dev_id") or r.get("cluster_id") or r.get("row_id") or idx)
        if "__" in mid:
            for sq in mid.split("__", 1)[1].split("_"):
                if sq:
                    if sq in seen_sq:
                        _union(idx, seen_sq[sq])
                    else:
                        seen_sq[sq] = idx
        if can_decode and r.get("input_ids") and r.get("gold_answer_token_spans"):
            ids = r["input_ids"]
            for sp in r["gold_answer_token_spans"]:
                if not isinstance(sp, (list, tuple)) or len(sp) != 2:
                    continue
                s, e = int(sp[0]), int(sp[1])
                if not (0 <= s < e <= len(ids)):
                    continue
                try:
                    win_l = max(0, s - 300)
                    win_r = min(len(ids), e + 300)
                    left_txt = str(tok.decode(ids[win_l:s], skip_special_tokens=False))
                    mid_txt = str(tok.decode(ids[s:e], skip_special_tokens=False))
                    right_txt = str(tok.decode(ids[e:win_r], skip_special_tokens=False))
                    p_start = left_txt.rfind("\n\n")
                    p_l = left_txt[p_start + 2 :] if p_start != -1 else left_txt
                    p_end = right_txt.find("\n\n")
                    p_r = right_txt[:p_end] if p_end != -1 else right_txt
                    para = (p_l + mid_txt + p_r).strip()
                    if len(para) >= 24:
                        if para in seen_para:
                            _union(idx, seen_para[para])
                        else:
                            seen_para[para] = idx
                except Exception:
                    continue

    comp_members: dict[int, list[str]] = collections.defaultdict(list)
    row_ids: list[str] = []
    for idx, r in enumerate(rows):
        rid = str(r.get("row_id", idx))
        row_ids.append(rid)
        comp_members[_find(idx)].append(rid)
    comp_tag = {root: f"mus_cc_{min(mems)}" for root, mems in comp_members.items()}
    return {row_ids[idx]: comp_tag[_find(idx)] for idx in range(n)}


def compute_conditional_omega_auroc(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Exact tie-safe Mann-Whitney U ROC-AUROC of `1 - omega` predicting `S_2` new-gold-hop hit (`P1-7`).

    When records contain `s1_rec` / `rescuable`, restricts primary `layer_stratified_mean_auroc` and
    `per_layer_auroc` strictly to rescuable rows (`s1_rec < 1.0`, eliminating the `s1_rec==1.0`
    non-rescuable negative confound), while preserving pooled & all-rows summaries as diagnostics.
    """
    def _empty() -> dict[str, Any]:
        return {
            "available": False,
            "n_total": 0,
            "n_rescuable": 0,
            "n_s1_already_full": 0,
            "n_pos": 0,
            "n_neg": 0,
            "auroc": None,
            "pooled_auroc": None,
            "layer_stratified_mean_auroc": None,
            "per_layer_auroc": {},
            "all_rows_pooled_auroc": None,
            "all_rows_layer_stratified_mean_auroc": None,
        }

    if not records:
        return _empty()

    def _auroc_1d(y_arr: np.ndarray, s_arr: np.ndarray) -> float | None:
        np_c = int((y_arr == 1).sum())
        nn_c = int((y_arr == 0).sum())
        if np_c == 0 or nn_c == 0:
            return None
        ranks = scipy_stats.rankdata(s_arr, method="average")
        u_stat = float(ranks[y_arr == 1].sum()) - (np_c * (np_c + 1)) / 2.0
        return round(float(u_stat / float(np_c * nn_c)), 6)

    def _compute_slice(slice_recs: Sequence[dict[str, Any]]) -> tuple[float | None, float | None, dict[str, dict[str, Any]], int, int]:
        if not slice_recs:
            return None, None, {}, 0, 0
        y = np.asarray([int(bool(r.get("s2_hits_new_gold_hop", 0))) for r in slice_recs], dtype=np.int64)
        s = np.asarray([float(r.get("one_minus_omega", 0.0)) for r in slice_recs], dtype=np.float64)
        n_p = int((y == 1).sum())
        n_n = int((y == 0).sum())
        p_val = _auroc_1d(y, s)
        per_l: dict[str, dict[str, Any]] = {}
        by_l: dict[int, list[tuple[int, float]]] = collections.defaultdict(list)
        for r in slice_recs:
            if "layer_idx" in r and r["layer_idx"] is not None:
                by_l[int(r["layer_idx"])].append(
                    (int(bool(r.get("s2_hits_new_gold_hop", 0))), float(r.get("one_minus_omega", 0.0)))
                )
        valid_la: list[float] = []
        for lidx in sorted(by_l):
            pairs = by_l[lidx]
            yl = np.asarray([p[0] for p in pairs], dtype=np.int64)
            sl = np.asarray([p[1] for p in pairs], dtype=np.float64)
            lp = int((yl == 1).sum())
            ln = int((yl == 0).sum())
            la = _auroc_1d(yl, sl)
            if la is not None:
                valid_la.append(la)
            per_l[str(lidx)] = {
                "auroc": la,
                "n_pos": lp,
                "n_neg": ln,
                "mean_hit_1m_omega": round(float(sl[yl == 1].mean()), 6) if lp > 0 else None,
                "mean_miss_1m_omega": round(float(sl[yl == 0].mean()), 6) if ln > 0 else None,
            }
        s_mean = round(float(np.mean(valid_la)), 6) if valid_la else None
        return p_val, s_mean, per_l, n_p, n_n

    def _is_rescuable(rec: dict[str, Any]) -> bool:
        if "rescuable" in rec and rec["rescuable"] is not None:
            return bool(int(rec["rescuable"]))
        if "s1_rec" in rec and rec["s1_rec"] is not None:
            return float(rec["s1_rec"]) < (1.0 - 1e-9)
        return True

    has_rescuable_meta = any(("s1_rec" in r or "rescuable" in r) for r in records)
    rescuable_recs = [r for r in records if _is_rescuable(r)] if has_rescuable_meta else list(records)
    n_s1_full = len(records) - len(rescuable_recs)

    pooled_val, strat_mean, per_layer_auroc, n_pos, n_neg = _compute_slice(rescuable_recs)
    all_pooled, all_strat, _, _, _ = _compute_slice(records)

    primary_available = (strat_mean is not None) or (pooled_val is not None)
    return {
        "available": primary_available,
        "n_total": len(records),
        "n_rescuable": len(rescuable_recs),
        "n_s1_already_full": n_s1_full,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "auroc": pooled_val,
        "pooled_auroc": pooled_val,
        "layer_stratified_mean_auroc": strat_mean,
        "per_layer_auroc": per_layer_auroc,
        "all_rows_pooled_auroc": all_pooled,
        "all_rows_layer_stratified_mean_auroc": all_strat,
    }


@contextlib.contextmanager
def _eval_loop_intervention_context(
    model: nn.Module,
    *,
    mode: str | None = None,
    num_rounds: int | None = None,
    B_total: int | None = None,
    B_1: int | None = None,
    B_2: int | None = None,
    clear_b1_b2: bool = False,
    clear_round_budgets: bool = False,
    zero_bridge_out: bool = False,
    reset_lambda_q_to_one: bool = False,
    reset_merge_bias_to_zero: bool = False,
) -> Iterator[None]:
    """Reversible inference-time intervention over every `LoopAttention` module (bit-exact restore on exit)."""
    layers = get_loop_attention_layers(model)
    saved: list[dict[str, Any]] = []
    with torch.no_grad():
        for m in layers:
            snap: dict[str, Any] = {
                "module": m,
                "mode": m.mode,
                "num_rounds": m.num_rounds,
                "B_total": m.B_total,
                "B_1": m.B_1,
                "B_2": m.B_2,
                "round_budgets": m.round_budgets,
                "tensors": [],
            }
            if mode is not None:
                m.mode = mode  # type: ignore[assignment]
            if num_rounds is not None:
                m.num_rounds = int(num_rounds)
            if B_total is not None:
                m.B_total = int(B_total)
            if clear_b1_b2:
                m.B_1 = None
                m.B_2 = None
            else:
                if B_1 is not None:
                    m.B_1 = int(B_1)
                if B_2 is not None:
                    m.B_2 = int(B_2)
            if clear_round_budgets:
                m.round_budgets = None
            if zero_bridge_out:
                for attr in ("bridge_Bq", "bridge_P"):
                    mod_lin = getattr(m, attr, None)
                    if mod_lin is not None and hasattr(mod_lin, "weight"):
                        snap["tensors"].append((mod_lin.weight, mod_lin.weight.detach().clone()))
                        mod_lin.weight.zero_()
                for attr in ("bridge_Bq_extra", "bridge_P_extra"):
                    mod_list = getattr(m, attr, None)
                    if mod_list is not None:
                        for sub in mod_list:
                            snap["tensors"].append((sub.weight, sub.weight.detach().clone()))
                            sub.weight.zero_()
                if m.indexer is not None and hasattr(m.indexer, "bridge_BI") and hasattr(m.indexer.bridge_BI, "weight"):
                    snap["tensors"].append((m.indexer.bridge_BI.weight, m.indexer.bridge_BI.weight.detach().clone()))
                    m.indexer.bridge_BI.weight.zero_()
            if reset_lambda_q_to_one:
                snap["tensors"].append((m.lambda_q, m.lambda_q.detach().clone()))
                m.lambda_q.fill_(1.0)
            if reset_merge_bias_to_zero:
                snap["tensors"].append((m.merge_bias, m.merge_bias.detach().clone()))
                m.merge_bias.zero_()
            saved.append(snap)
    try:
        yield
    finally:
        with torch.no_grad():
            for snap in saved:
                m = snap["module"]
                m.mode = snap["mode"]
                m.num_rounds = snap["num_rounds"]
                m.B_total = snap["B_total"]
                m.B_1 = snap["B_1"]
                m.B_2 = snap["B_2"]
                m.round_budgets = snap["round_budgets"]
                for param, orig in snap["tensors"]:
                    param.copy_(orig)


class _M2CausalTelemetryCollector:
    """Zero-overhead final-prefill-chunk collector capturing gold-hop coverage, `cos(q1,q2)`, and conditional-`omega` records."""

    def __init__(self, model: Qwen3_5ForCausalLM, *, capture_cond_omega: bool = True, capture_cos: bool = True) -> None:
        self.model = model
        self.capture_cond_omega = bool(capture_cond_omega)
        self.capture_cos = bool(capture_cos)
        self._orig_sel: list[tuple[LoopAttention, Callable[..., Any]]] = []
        self._orig_merge: list[tuple[LoopAttention, Callable[..., Any]]] = []
        self._orig_upd: list[tuple[LoopAttention, Callable[..., Any]]] = []
        self._recording = False
        self._cur_batch_rows: list[dict[str, Any]] = []
        self._cur_masks: dict[int, list[torch.Tensor]] = {}
        self._cur_1m_omega: dict[int, torch.Tensor] = {}
        self._cur_cos: dict[int, torch.Tensor] = {}

        self.coverage_records: list[dict[str, Any]] = []
        self.conditional_omega_records: list[dict[str, Any]] = []
        self.cos_sum: float = 0.0
        self.cos_cnt: int = 0
        self.per_layer_cos: dict[int, list[float]] = {}

    def __enter__(self) -> "_M2CausalTelemetryCollector":
        for mod in get_loop_attention_layers(self.model):
            lidx = int(mod.layer_idx)
            orig_sel = mod._select_topk_blocks
            self._orig_sel.append((mod, orig_sel))

            def _make_sel(m: LoopAttention, fn: Callable[..., Any], layer_id: int) -> Callable[..., Any]:
                def _wrapped(block_scores: torch.Tensor, avail_mask: torch.Tensor, budget_tokens: int) -> torch.Tensor:
                    sel = fn(block_scores, avail_mask, budget_tokens)
                    if self._recording:
                        is_prefix_oneshot = (
                            m.mode == "disjoint_loop_sparse"
                            and m.get_round_budget(0) < m.B_total
                            and int(budget_tokens) == int(m.B_total)
                        )
                        if not is_prefix_oneshot:
                            self._cur_masks.setdefault(layer_id, []).append(sel[:, :, -1, :].detach().cpu())
                    return sel

                return _wrapped

            mod._select_topk_blocks = _make_sel(mod, orig_sel, lidx)  # type: ignore[method-assign]

            if self.capture_cond_omega:
                orig_merge = mod._lse_merge
                self._orig_merge.append((mod, orig_merge))

                def _make_merge(m: LoopAttention, fn: Callable[..., Any], layer_id: int) -> Callable[..., Any]:
                    def _wrapped(
                        o_acc: torch.Tensor,
                        lse_acc: torch.Tensor,
                        a_t: torch.Tensor,
                        lse_t: torch.Tensor,
                        has_st: torch.Tensor,
                        r_idx: int = 1,
                    ) -> tuple[torch.Tensor, torch.Tensor]:
                        if self._recording and int(r_idx) == 1:
                            with torch.no_grad():
                                la = lse_acc[:, -1, :].float()  # [B, H_q]
                                lt = lse_t[:, -1, :].float()
                                hs = has_st[:, -1, :]
                                mult = float(r_idx) if m.progressive_lse else 1.0
                                bias = (mult * m.merge_bias.float()).view(1, m.num_attention_heads)
                                both = torch.isfinite(la) & hs & torch.isfinite(lt)
                                safe_diff = torch.where(both, la - lt, torch.zeros_like(la))
                                one_m = torch.where(
                                    both,
                                    1.0 - torch.sigmoid(safe_diff - bias),
                                    torch.where(hs, torch.ones_like(la), torch.zeros_like(la)),
                                )
                                self._cur_1m_omega[layer_id] = one_m.mean(dim=-1).detach().cpu()  # [B]
                        return fn(o_acc, lse_acc, a_t, lse_t, has_st, r_idx=r_idx)

                    return _wrapped

                mod._lse_merge = _make_merge(mod, orig_merge, lidx)  # type: ignore[method-assign]

            if self.capture_cos:
                orig_upd = mod._update_query
                self._orig_upd.append((mod, orig_upd))

                def _make_upd(m: LoopAttention, fn: Callable[..., Any], layer_id: int) -> Callable[..., Any]:
                    def _wrapped(
                        q_tilde_1: torch.Tensor,
                        rms_q1: torch.Tensor,
                        c: torch.Tensor,
                        round_idx: int,
                        cos: torch.Tensor | None,
                        sin: torch.Tensor | None,
                    ) -> torch.Tensor:
                        q_t = fn(q_tilde_1, rms_q1, c, round_idx, cos, sin)
                        if self._recording and int(round_idx) == 1:
                            with torch.no_grad():
                                q1_last = m.q_norm(q_tilde_1[:, -1:, :, :].detach()).float()  # [B, 1, H_q, d_h]
                                dq_last = m._compute_delta_q(c[:, -1:, :].detach(), round_idx=1)
                                lam = m.lambda_q.to(q_tilde_1.dtype).view(1, 1, m.num_attention_heads, 1)
                                q2_pre = lam * q_tilde_1[:, -1:, :, :].detach() + rms_q1[:, -1:, :, :].detach() * dq_last
                                q2_last = m.q_norm(q2_pre).float()
                                c_val = F.cosine_similarity(q1_last, q2_last, dim=-1).mean(dim=-1).squeeze(1)  # [B]
                                self._cur_cos[layer_id] = c_val.detach().cpu()
                        return q_t

                    return _wrapped

                mod._update_query = _make_upd(mod, orig_upd, lidx)  # type: ignore[method-assign]
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._recording = False
        for mod, fn in self._orig_sel:
            mod._select_topk_blocks = fn  # type: ignore[method-assign]
        for mod, fn in self._orig_merge:
            mod._lse_merge = fn  # type: ignore[method-assign]
        for mod, fn in self._orig_upd:
            mod._update_query = fn  # type: ignore[method-assign]
        self._orig_sel.clear()
        self._orig_merge.clear()
        self._orig_upd.clear()

    def begin_final_prefill_chunk(self, batch_rows: Sequence[dict[str, Any]]) -> None:
        self._cur_batch_rows = list(batch_rows)
        self._cur_masks = {}
        self._cur_1m_omega = {}
        self._cur_cos = {}
        self._recording = True

    def end_final_prefill_chunk(self) -> None:
        self._recording = False
        if not self._cur_batch_rows or not self._cur_masks:
            return
        layer_ids = sorted(self._cur_masks.keys())
        for lidx, c_vec in self._cur_cos.items():
            vals = [float(x) for x in c_vec.tolist()]
            self.cos_sum += sum(vals)
            self.cos_cnt += len(vals)
            self.per_layer_cos.setdefault(lidx, []).extend(vals)

        for b_idx, row in enumerate(self._cur_batch_rows):
            gold_blocks = sorted({int(x) for x in row.get("gold_microblocks", [])})
            gold_hops = [sorted({int(x) for x in h}) for h in row.get("gold_hop_microblocks", []) if h]
            if not gold_blocks:
                continue

            any_s1: set[int] = set()
            any_u: set[int] = set()
            layer_s1_rec: list[float] = []
            layer_u_rec: list[float] = []
            layer_r2_new: list[float] = []
            per_layer_cov: dict[str, dict[str, float]] = {}

            for lidx in layer_ids:
                caps = self._cur_masks[lidx]
                s1_m = caps[0][b_idx]  # [H_kv, num_blocks]
                has_r2 = len(caps) >= 2
                u_m = (s1_m | caps[1][b_idx]) if has_r2 else s1_m
                num_blks = int(s1_m.shape[-1])
                v_gold = [g for g in gold_blocks if 0 <= g < num_blks]
                v_hops = [[g for g in h if 0 <= g < num_blks] for h in gold_hops]
                v_hops = [h for h in v_hops if h]

                any_h_s1 = s1_m.any(dim=0)
                any_h_u = u_m.any(dim=0)
                hit_s1 = {g for g in v_gold if bool(any_h_s1[g].item())}
                hit_u = {g for g in v_gold if bool(any_h_u[g].item())}
                any_s1 |= hit_s1
                any_u |= hit_u

                s1_hits_l = sum(1 for h in v_hops if any(g in hit_s1 for g in h))
                u_hits_l = sum(1 for h in v_hops if any(g in hit_u for g in h))
                s1_hr = (s1_hits_l / max(1, len(v_hops))) if v_hops else (len(hit_s1) / max(1, len(v_gold)))
                u_hr = (u_hits_l / max(1, len(v_hops))) if v_hops else (len(hit_u) / max(1, len(v_gold)))
                r2_new = 1.0 if (has_r2 and u_hr > s1_hr + 1e-9) else 0.0
                layer_s1_rec.append(s1_hr)
                layer_u_rec.append(u_hr)
                layer_r2_new.append(r2_new)
                per_layer_cov[str(lidx)] = {
                    "s1_all": 1.0 if (v_hops and s1_hits_l == len(v_hops)) else 0.0,
                    "u_all": 1.0 if (v_hops and u_hits_l == len(v_hops)) else 0.0,
                    "s1_rec": round(s1_hr, 6),
                    "u_rec": round(u_hr, 6),
                    "r2_new": r2_new,
                }

                if has_r2 and self.capture_cond_omega and lidx in self._cur_1m_omega:
                    om_v = float(self._cur_1m_omega[lidx][b_idx].item())
                    self.conditional_omega_records.append(
                        {
                            "row_id": str(row["row_id"]),
                            "hops": int(row.get("hops", len(v_hops))),
                            "layer_idx": int(lidx),
                            "s1_rec": round(s1_hr, 6),
                            "rescuable": int(s1_hr < 1.0 - 1e-9),
                            "s2_hits_new_gold_hop": int(r2_new > 0.5),
                            "one_minus_omega": round(om_v, 6),
                        }
                    )

            s1_hop_hits = sum(1 for h in gold_hops if any(g in any_s1 for g in h))
            u_hop_hits = sum(1 for h in gold_hops if any(g in any_u for g in h))
            n_gh = max(1, len(gold_hops))
            sorted_lids = sorted(per_layer_cov.keys(), key=int)
            late_lids = (
                [lid for lid in sorted_lids if int(lid) >= 19]
                if (sorted_lids and int(sorted_lids[-1]) >= 19)
                else sorted_lids[len(sorted_lids) // 2 :]
            )
            exists_sl_u = 1.0 if any(per_layer_cov[lid]["u_all"] >= 0.5 for lid in sorted_lids) else 0.0
            exists_sl_s1 = 1.0 if any(per_layer_cov[lid]["s1_all"] >= 0.5 for lid in sorted_lids) else 0.0
            mean_sl_u = round(float(np.mean([per_layer_cov[lid]["u_all"] for lid in sorted_lids])), 6) if sorted_lids else 0.0
            late_sl_u = 1.0 if any(per_layer_cov[lid]["u_all"] >= 0.5 for lid in late_lids) else 0.0
            late_sl_s1 = 1.0 if any(per_layer_cov[lid]["s1_all"] >= 0.5 for lid in late_lids) else 0.0
            self.coverage_records.append(
                {
                    "row_id": str(row["row_id"]),
                    "hops": int(row.get("hops", len(gold_hops))),
                    "any_layer_s1_all_hops": 1.0 if (gold_hops and s1_hop_hits == len(gold_hops)) else 0.0,
                    "any_layer_union_all_hops": 1.0 if (gold_hops and u_hop_hits == len(gold_hops)) else 0.0,
                    "exists_single_layer_s1_all_hops": exists_sl_s1,
                    "exists_single_layer_union_all_hops": exists_sl_u,
                    "mean_single_layer_union_all_hops": mean_sl_u,
                    "late_layer_exists_s1_all_hops": late_sl_s1,
                    "late_layer_exists_union_all_hops": late_sl_u,
                    "any_layer_s1_hop_recall": round(s1_hop_hits / n_gh, 6) if gold_hops else round(len(any_s1) / max(1, len(gold_blocks)), 6),
                    "any_layer_union_hop_recall": round(u_hop_hits / n_gh, 6) if gold_hops else round(len(any_u) / max(1, len(gold_blocks)), 6),
                    "mean_layer_s1_hop_recall": round(float(np.mean(layer_s1_rec)), 6),
                    "mean_layer_union_hop_recall": round(float(np.mean(layer_u_rec)), 6),
                    "mean_layer_r2_new_hop": round(float(np.mean(layer_r2_new)), 6),
                    "per_layer": per_layer_cov,
                }
            )
        self._cur_masks = {}
        self._cur_1m_omega = {}
        self._cur_cos = {}

    def export_cos_stats(self) -> dict[str, Any]:
        return {
            "cos_sum": self.cos_sum,
            "cos_cnt": self.cos_cnt,
            "per_layer_sum_cnt": {
                str(lidx): [float(sum(vals)), len(vals)] for lidx, vals in sorted(self.per_layer_cos.items())
            },
        }


def _row_single_layer_coverage_vals(rec: dict[str, Any]) -> tuple[float, float, float, float]:
    """Return `(exists_single_layer_u, exists_single_layer_s1, late_layer_exists_u, late_layer_exists_s1)` for a coverage record."""
    if (
        "exists_single_layer_union_all_hops" in rec
        and "late_layer_exists_union_all_hops" in rec
    ):
        return (
            float(rec["exists_single_layer_union_all_hops"]),
            float(rec.get("exists_single_layer_s1_all_hops", 0.0)),
            float(rec["late_layer_exists_union_all_hops"]),
            float(rec.get("late_layer_exists_s1_all_hops", 0.0)),
        )
    pl = rec.get("per_layer")
    if isinstance(pl, dict) and pl:
        lids = sorted(pl.keys(), key=int)
        late = [lid for lid in lids if int(lid) >= 19] if int(lids[-1]) >= 19 else lids[len(lids) // 2 :]
        eu = 1.0 if any(float(pl[lid].get("u_all", 0.0)) >= 0.5 for lid in lids) else 0.0
        es1 = 1.0 if any(float(pl[lid].get("s1_all", 0.0)) >= 0.5 for lid in lids) else 0.0
        lu = 1.0 if any(float(pl[lid].get("u_all", 0.0)) >= 0.5 for lid in late) else 0.0
        ls1 = 1.0 if any(float(pl[lid].get("s1_all", 0.0)) >= 0.5 for lid in late) else 0.0
        return eu, es1, lu, ls1
    return (
        float(rec.get("any_layer_union_all_hops", 0.0)),
        float(rec.get("any_layer_s1_all_hops", 0.0)),
        float(rec.get("any_layer_union_all_hops", 0.0)),
        float(rec.get("any_layer_s1_all_hops", 0.0)),
    )


def aggregate_m2_coverage_records(
    records: Sequence[dict[str, Any]],
    *,
    matched_row_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Summarize merged per-item `_M2CausalTelemetryCollector` coverage records (cross-layer + single-layer + late-layer)."""
    if not records:
        return {"n_items": 0}
    cross_u = round(float(np.mean([float(r["any_layer_union_all_hops"]) for r in records])), 6)
    cross_s1 = round(float(np.mean([float(r["any_layer_s1_all_hops"]) for r in records])), 6)
    sl_tuples = [_row_single_layer_coverage_vals(r) for r in records]
    out: dict[str, Any] = {
        "n_items": len(records),
        "any_layer_all_hops_coverage": cross_u,
        "cross_layer_union_all_hops_coverage": cross_u,
        "any_layer_s1_all_hops_coverage": cross_s1,
        "cross_layer_union_s1_all_hops_coverage": cross_s1,
        "exists_single_layer_all_hops_coverage": round(float(np.mean([t[0] for t in sl_tuples])), 6),
        "exists_single_layer_s1_all_hops_coverage": round(float(np.mean([t[1] for t in sl_tuples])), 6),
        "late_layer_exists_all_hops_coverage": round(float(np.mean([t[2] for t in sl_tuples])), 6),
        "late_layer_exists_s1_all_hops_coverage": round(float(np.mean([t[3] for t in sl_tuples])), 6),
        "any_layer_union_hop_recall": round(float(np.mean([float(r["any_layer_union_hop_recall"]) for r in records])), 6),
        "mean_layer_union_recall": round(float(np.mean([float(r["mean_layer_union_hop_recall"]) for r in records])), 6),
        "mean_layer_s1_recall": round(float(np.mean([float(r["mean_layer_s1_hop_recall"]) for r in records])), 6),
        "mean_layer_r2_new_hop_rate": round(float(np.mean([float(r["mean_layer_r2_new_hop"]) for r in records])), 6),
    }
    lids = sorted({lid for r in records for lid in (r.get("per_layer") or {})}, key=int)
    if lids:
        per_l: dict[str, dict[str, float]] = {}
        for lid in lids:
            lrecs = [r["per_layer"][lid] for r in records if isinstance(r.get("per_layer"), dict) and lid in r["per_layer"]]
            if not lrecs:
                continue
            per_l[f"L{lid}"] = {
                "all_hops_coverage": round(float(np.mean([float(x["u_all"]) for x in lrecs])), 6),
                "s1_all_hops_coverage": round(float(np.mean([float(x["s1_all"]) for x in lrecs])), 6),
                "union_hop_recall": round(float(np.mean([float(x["u_rec"]) for x in lrecs])), 6),
                "s1_hop_recall": round(float(np.mean([float(x["s1_rec"]) for x in lrecs])), 6),
                "r2_new_hop_rate": round(float(np.mean([float(x["r2_new"]) for x in lrecs])), 6),
            }
        out["per_layer"] = per_l
        if per_l:
            best_lname, best_lvals = max(per_l.items(), key=lambda kv: float(kv[1]["all_hops_coverage"]))
            out["best_single_layer_all_hops_coverage"] = float(best_lvals["all_hops_coverage"])
            out["best_single_layer_name"] = best_lname
            out["mean_single_layer_all_hops_coverage"] = round(
                float(np.mean([float(v["all_hops_coverage"]) for v in per_l.values()])), 6
            )
    if matched_row_ids is not None:
        m_recs = [r for r in records if str(r.get("row_id")) in matched_row_ids]
        if m_recs and len(m_recs) < len(records):
            out["matched_400"] = aggregate_m2_coverage_records(m_recs, matched_row_ids=None)
    return out


def compute_coverage_stratified_metrics(
    normal_preds: Sequence[dict[str, Any]],
    loop_off_preds: Sequence[dict[str, Any]],
    normal_cov: Sequence[dict[str, Any]],
    loop_off_cov: Sequence[dict[str, Any]],
    *,
    score_key: str = "f1_open",
    em_key: str | None = "em_open",
) -> dict[str, Any]:
    """Stratify same-weights `T=2` vs `T=1` performance by `(allCov_T1, allCov_T2)` rescue buckets."""
    p2 = {str(r["row_id"]): r for r in normal_preds}
    p1 = {str(r["row_id"]): r for r in loop_off_preds}
    c2 = {str(r["row_id"]): (float(r["any_layer_union_all_hops"]) >= 0.5) for r in normal_cov}
    c1 = {str(r["row_id"]): (float(r["any_layer_union_all_hops"]) >= 0.5) for r in loop_off_cov}
    common = sorted(set(p2) & set(p1) & set(c2) & set(c1))
    if not common:
        return {"n_matched": 0}

    strata_ids: dict[str, list[str]] = {
        "t1_hit": [rid for rid in common if c1[rid]],
        "t1_hit_t2_hit": [rid for rid in common if c1[rid] and c2[rid]],
        "t1_hit_t2_miss": [rid for rid in common if c1[rid] and (not c2[rid])],
        "t1_miss_t2_hit_rescued": [rid for rid in common if (not c1[rid]) and c2[rid]],
        "both_miss": [rid for rid in common if (not c1[rid]) and (not c2[rid])],
    }
    out: dict[str, Any] = {"n_matched": len(common)}
    for sname, rids in strata_ids.items():
        if not rids:
            out[sname] = {"n": 0, "t2_score": None, "t1_score": None, "delta_t2_minus_t1": None}
            continue
        s2 = float(np.mean([float(p2[rid][score_key]) for rid in rids]))
        s1 = float(np.mean([float(p1[rid][score_key]) for rid in rids]))
        entry: dict[str, Any] = {
            "n": len(rids),
            "t2_score": round(s2, 6),
            "t1_score": round(s1, 6),
            "delta_t2_minus_t1": round(s2 - s1, 6),
        }
        if em_key and em_key in p2[rids[0]] and em_key in p1[rids[0]]:
            e2 = float(np.mean([float(p2[rid][em_key]) for rid in rids]))
            e1 = float(np.mean([float(p1[rid][em_key]) for rid in rids]))
            entry["t2_em"] = round(e2, 6)
            entry["t1_em"] = round(e1, 6)
            entry["delta_em"] = round(e2 - e1, 6)
        out[sname] = entry
    return out


def merge_cos_stats(shard_cos: Sequence[dict[str, Any]]) -> dict[str, Any]:
    tot_s = sum(float(x.get("cos_sum", 0.0)) for x in shard_cos if x)
    tot_c = sum(int(x.get("cos_cnt", 0)) for x in shard_cos if x)
    if tot_c <= 0:
        return {"mean_cos_q1_q2": None, "count": 0, "per_layer": {}}
    by_l: dict[str, list[float]] = {}
    for x in shard_cos:
        if not x:
            continue
        for lid, pair in x.get("per_layer_sum_cnt", {}).items():
            cur = by_l.setdefault(str(lid), [0.0, 0.0])
            cur[0] += float(pair[0])
            cur[1] += float(pair[1])
    return {
        "mean_cos_q1_q2": round(tot_s / float(tot_c), 6),
        "count": tot_c,
        "per_layer": {
            f"L{lid}": round(v[0] / v[1], 6) for lid, v in sorted(by_l.items(), key=lambda kv: int(kv[0])) if v[1] > 0
        },
    }


# ==============================================================================
# Zero-Metadata Blind-Tail Chunked Prefill + Greedy Decode Engine
# ==============================================================================


@torch.no_grad()
def greedy_generate_blind_tail(
    model: Qwen3_5ForCausalLM,
    prompt_ids: Sequence[int],
    *,
    max_new_tokens: int,
    eos_token_ids: set[int],
    device: torch.device,
    tail_window: int = DEFAULT_TAIL_WINDOW,
    prefill_chunk_size: int = DEFAULT_PREFILL_CHUNK,
    use_blind_tail_mask: bool = True,
) -> list[int]:
    """Run chunked prefill (64-aligned chunks) with unified `1024`-tok blind tail `keep_mask` + greedy decode."""
    n_prompt = len(prompt_ids)
    if n_prompt == 0:
        return []

    ids_t = torch.tensor(prompt_ids, dtype=torch.long, device=device).unsqueeze(0)  # [1, N]

    if use_blind_tail_mask:
        s_tail = compute_fork_boundary([n_prompt], tail_window=tail_window).s_k[0]
        full_keep_mask = torch.zeros((1, n_prompt), dtype=torch.bool, device=device)
        if s_tail < n_prompt:
            full_keep_mask[:, s_tail:] = True
        else:
            full_keep_mask[:, -1] = True
    else:
        full_keep_mask = None

    chunk_sz = max(64, (prefill_chunk_size // 64) * 64)
    cache = None
    last_logits: torch.Tensor | None = None
    for start in range(0, n_prompt, chunk_sz):
        end = min(start + chunk_sz, n_prompt)
        chunk_ids = ids_t[:, start:end]
        chunk_km = full_keep_mask[:, start:end] if full_keep_mask is not None else None
        out = model(
            input_ids=chunk_ids,
            past_key_values=cache,
            use_cache=True,
            keep_mask=chunk_km,
            logits_to_keep=1,
        )
        cache = out.past_key_values
        if end == n_prompt:
            last_logits = out.logits[:, -1, :]

    assert last_logits is not None
    generated: list[int] = []
    next_tok = int(last_logits.argmax(dim=-1).item())

    dec_keep_mask = torch.ones((1, 1), dtype=torch.bool, device=device) if use_blind_tail_mask else None
    for _ in range(max_new_tokens):
        if next_tok in eos_token_ids:
            break
        generated.append(next_tok)
        if len(generated) >= max_new_tokens:
            break
        step_ids = torch.tensor([[next_tok]], dtype=torch.long, device=device)
        out = model(
            input_ids=step_ids,
            past_key_values=cache,
            use_cache=True,
            keep_mask=dec_keep_mask,
        )
        cache = out.past_key_values
        next_tok = int(out.logits[:, -1, :].argmax(dim=-1).item())

    return generated


# ==============================================================================
# Benchmark Shard Runners & Aggregators
# ==============================================================================


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _shard_rows(rows: list[dict[str, Any]], shard_idx: int, num_shards: int, max_items: int | None) -> list[dict[str, Any]]:
    if max_items is not None and max_items > 0:
        rows = rows[:max_items]
    return [r for i, r in enumerate(rows) if (i % num_shards) == shard_idx]


@torch.no_grad()
def greedy_generate_batched_exact(
    model: Qwen3_5ForCausalLM,
    prompts: Sequence[Sequence[int]],
    *,
    max_new_tokens: int,
    eos_token_ids: set[int],
    device: torch.device,
    tail_window: int = DEFAULT_TAIL_WINDOW,
    prefill_chunk_size: int = DEFAULT_PREFILL_CHUNK,
    use_blind_tail_mask: bool = True,
    causal_collector: _M2CausalTelemetryCollector | None = None,
    batch_rows: Sequence[dict[str, Any]] | None = None,
) -> list[list[int]]:
    """Zero-padding batched chunked prefill + greedy decode for prompts with IDENTICAL `prompt_len`."""
    bsz = len(prompts)
    if bsz == 0:
        return []
    n_prompt = len(prompts[0])
    if any(len(p) != n_prompt for p in prompts):
        raise ValueError("greedy_generate_batched_exact requires all prompts in batch to share exact length")
    if n_prompt == 0:
        return [[] for _ in range(bsz)]

    ids_t = torch.tensor(prompts, dtype=torch.long, device=device)  # [B, N]
    if use_blind_tail_mask:
        s_tail = compute_fork_boundary([n_prompt], tail_window=tail_window).s_k[0]
        full_keep_mask = torch.zeros((bsz, n_prompt), dtype=torch.bool, device=device)
        if s_tail < n_prompt:
            full_keep_mask[:, s_tail:] = True
        else:
            full_keep_mask[:, -1] = True
    else:
        full_keep_mask = None

    chunk_sz = max(64, (prefill_chunk_size // 64) * 64)
    cache = None
    last_logits: torch.Tensor | None = None
    for start in range(0, n_prompt, chunk_sz):
        end = min(start + chunk_sz, n_prompt)
        is_final = end == n_prompt
        chunk_ids = ids_t[:, start:end]
        chunk_km = full_keep_mask[:, start:end] if full_keep_mask is not None else None
        if is_final and causal_collector is not None and batch_rows is not None:
            causal_collector.begin_final_prefill_chunk(batch_rows)
        try:
            out = model(
                input_ids=chunk_ids,
                past_key_values=cache,
                use_cache=True,
                keep_mask=chunk_km,
                logits_to_keep=1,
            )
        finally:
            if is_final and causal_collector is not None and batch_rows is not None:
                causal_collector.end_final_prefill_chunk()
        cache = out.past_key_values
        if is_final:
            last_logits = out.logits[:, -1, :]

    assert last_logits is not None
    generated: list[list[int]] = [[] for _ in range(bsz)]
    finished = [False] * bsz
    next_toks = last_logits.argmax(dim=-1)  # [B]

    dec_keep_mask = torch.ones((bsz, 1), dtype=torch.bool, device=device) if use_blind_tail_mask else None
    for step in range(max_new_tokens):
        nxt_list = next_toks.tolist()
        for i, tok_id in enumerate(nxt_list):
            if not finished[i]:
                if tok_id in eos_token_ids:
                    finished[i] = True
                else:
                    generated[i].append(int(tok_id))
        if all(finished) or (step + 1) >= max_new_tokens:
            break
        out = model(
            input_ids=next_toks.unsqueeze(1),
            past_key_values=cache,
            use_cache=True,
            keep_mask=dec_keep_mask,
        )
        cache = out.past_key_values
        next_toks = out.logits[:, -1, :].argmax(dim=-1)

    return generated


@torch.no_grad()
def greedy_generate_batched_short(
    model: Qwen3_5ForCausalLM,
    prompts: Sequence[Sequence[int]],
    *,
    max_new_tokens: int,
    eos_token_ids: set[int],
    pad_token_id: int,
    device: torch.device,
    tail_window: int = DEFAULT_TAIL_WINDOW,
    prefill_chunk_size: int = DEFAULT_PREFILL_CHUNK,
    use_blind_tail_mask: bool = True,
) -> list[list[int]]:
    """Left-padded batched greedy decode for short prompts (guardrails & closed-book MuSiQue)."""
    bsz = len(prompts)
    if bsz == 0:
        return []
    if bsz == 1:
        return [
            greedy_generate_blind_tail(
                model,
                prompts[0],
                max_new_tokens=max_new_tokens,
                eos_token_ids=eos_token_ids,
                device=device,
                tail_window=tail_window,
                prefill_chunk_size=prefill_chunk_size,
                use_blind_tail_mask=use_blind_tail_mask,
            )
        ]

    lens = [len(p) for p in prompts]
    max_l = max(lens)
    if max_l == 0:
        return [[] for _ in range(bsz)]

    # P1-1: For sparse LoopAttention models, sub-batch by `len(p) % r_block` so every row's left-pad
    # `pad_i = max_l - n_i` is an exact multiple of `r_block` (bit-exact `bsz > 1` vs `bsz == 1`!).
    loop_mods = get_loop_attention_layers(model)
    sparse_mods = [m for m in loop_mods if m.mode != "dense"]
    if sparse_mods:
        r_blk = max(1, int(sparse_mods[0].r_block))
        if len({l % r_blk for l in lens}) > 1:
            by_mod: dict[int, list[int]] = collections.defaultdict(list)
            for idx, l_val in enumerate(lens):
                by_mod[l_val % r_blk].append(idx)
            out_gens: list[list[int]] = [[] for _ in range(bsz)]
            for mod_idxs in by_mod.values():
                sub_gens = greedy_generate_batched_short(
                    model,
                    [prompts[idx] for idx in mod_idxs],
                    max_new_tokens=max_new_tokens,
                    eos_token_ids=eos_token_ids,
                    pad_token_id=pad_token_id,
                    device=device,
                    tail_window=tail_window,
                    prefill_chunk_size=prefill_chunk_size,
                    use_blind_tail_mask=use_blind_tail_mask,
                )
                for idx, g_seq in zip(mod_idxs, sub_gens):
                    out_gens[idx] = g_seq
            return out_gens

    inp = torch.full((bsz, max_l), int(pad_token_id), dtype=torch.long, device=device)
    amask = torch.zeros((bsz, max_l), dtype=torch.long, device=device)
    pos = torch.zeros((bsz, max_l), dtype=torch.long, device=device)
    keep_mask = torch.zeros((bsz, max_l), dtype=torch.bool, device=device) if use_blind_tail_mask else None

    for i, seq in enumerate(prompts):
        n_i = len(seq)
        pad_i = max_l - n_i
        if n_i > 0:
            inp[i, pad_i:] = torch.tensor(seq, dtype=torch.long, device=device)
            amask[i, pad_i:] = 1
            pos[i, pad_i:] = torch.arange(n_i, dtype=torch.long, device=device)
            if keep_mask is not None:
                s_tail_i = compute_fork_boundary([n_i], tail_window=tail_window).s_k[0]
                if s_tail_i < n_i:
                    keep_mask[i, pad_i + s_tail_i :] = True
                else:
                    keep_mask[i, -1] = True

    out = model(
        input_ids=inp,
        attention_mask=amask,
        position_ids=pos,
        use_cache=True,
        keep_mask=keep_mask,
        logits_to_keep=1,
    )
    cache = out.past_key_values
    next_toks = out.logits[:, -1, :].argmax(dim=-1)  # [B]

    generated: list[list[int]] = [[] for _ in range(bsz)]
    finished = [False] * bsz
    cur_pos = torch.tensor(lens, dtype=torch.long, device=device).unsqueeze(1)
    cur_mask = amask
    dec_keep_mask = torch.ones((bsz, 1), dtype=torch.bool, device=device) if use_blind_tail_mask else None
    ones_col = torch.ones((bsz, 1), dtype=torch.long, device=device)

    for step in range(max_new_tokens):
        nxt_list = next_toks.tolist()
        for i, tok_id in enumerate(nxt_list):
            if not finished[i]:
                if tok_id in eos_token_ids:
                    finished[i] = True
                else:
                    generated[i].append(int(tok_id))
        if all(finished) or (step + 1) >= max_new_tokens:
            break
        cur_mask = torch.cat([cur_mask, ones_col], dim=1)
        out = model(
            input_ids=next_toks.unsqueeze(1),
            attention_mask=cur_mask,
            position_ids=cur_pos,
            past_key_values=cache,
            use_cache=True,
            keep_mask=dec_keep_mask,
        )
        cache = out.past_key_values
        next_toks = out.logits[:, -1, :].argmax(dim=-1)
        cur_pos = cur_pos + 1

    return generated


def _iter_exact_length_batches(
    rows: Sequence[dict[str, Any]],
    len_fn: Callable[[dict[str, Any]], int],
    batch_size: int,
) -> list[list[dict[str, Any]]]:
    """Group rows by exact prompt length so long 16K batches have zero left-padding."""
    groups: dict[int, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        groups[int(len_fn(r))].append(r)
    batches: list[list[dict[str, Any]]] = []
    bsz = max(1, int(batch_size))
    for length in sorted(groups):
        grp = groups[length]
        for start in range(0, len(grp), bsz):
            batches.append(grp[start : start + bsz])
    return batches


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


@contextlib.contextmanager
def _dense_sdpa_eval_context(model: Qwen3_5ForCausalLM) -> Iterator[None]:
    """Reversibly route `mode='dense', num_rounds=1` LoopAttention calls through Flash/MemEff SDPA (avoids 16K OOM)."""
    saved: list[tuple[LoopAttention, Callable[..., Any]]] = []
    for mod in get_loop_attention_layers(model):
        orig_fn = mod._masked_attention_with_lse
        saved.append((mod, orig_fn))

        def _make_wrapped(m: LoopAttention, base_fn: Callable[..., Any]) -> Callable[..., Any]:
            def _wrapped(
                q: torch.Tensor,
                k: torch.Tensor,
                v: torch.Tensor,
                valid_mask: torch.Tensor,
                external_additive_mask: torch.Tensor | None = None,
            ) -> tuple[torch.Tensor, torch.Tensor]:
                if m.mode == "dense" and int(m.num_rounds) == 1:
                    return dense_sdpa_masked_attention(m, q, k, v, valid_mask, external_additive_mask)
                return base_fn(q, k, v, valid_mask, external_additive_mask)

            return _wrapped

        mod._masked_attention_with_lse = _make_wrapped(mod, orig_fn)  # type: ignore[method-assign]
    try:
        yield
    finally:
        for mod, orig_fn in saved:
            mod._masked_attention_with_lse = orig_fn  # type: ignore[method-assign]


def _parse_secondary_budgets(raw: str | int | Sequence[int] | None) -> list[int]:
    """Parse single int or comma-separated budget list (e.g. `128` or `'64,128,256,512'`) preserving order."""
    if raw is None:
        return []
    if isinstance(raw, int):
        return [int(raw)] if int(raw) > 0 else []
    tokens: list[str]
    if isinstance(raw, str):
        tokens = [tok.strip() for tok in raw.split(",") if tok.strip()]
    else:
        tokens = [str(x).strip() for x in raw if str(x).strip()]
    out: list[int] = []
    seen: set[int] = set()
    for tok in tokens:
        val = int(tok)
        if val <= 0:
            raise ValueError(f"secondary_budget entries must be positive integers, got {raw!r}")
        if val not in seen:
            seen.add(val)
            out.append(val)
    return out


def run_eval_shard(
    *,
    model: Qwen3_5ForCausalLM,
    tok: Any,
    eval_dir: Path,
    benchmarks: Sequence[str],
    shard_idx: int,
    num_shards: int,
    device: torch.device,
    tail_window: int = DEFAULT_TAIL_WINDOW,
    prefill_chunk_size: int = DEFAULT_PREFILL_CHUNK,
    max_items: int | None = None,
    run_closed_book: bool = True,
    long_batch_size: int = 4,
    short_batch_size: int = 16,
    vt_max_new_tokens: int = 12,
    musique_max_new_tokens: int = 32,
    gsm8k_max_new_tokens: int = 512,
    ifeval_max_new_tokens: int = 512,
    eval_suite: str = "p20",
    eval_budget: int | None = None,
    secondary_budget: str | int | Sequence[int] | None = None,
    guardrails_file: str | None = None,
    vt_reg_file: str = "vt_reg_k24_id_400.jsonl",
    identity_max_items: int = 400,
    is_base_model: bool = False,
) -> dict[str, Any]:
    """Execute one GPU shard across the requested benchmarks and return raw per-item records."""
    # Route any `mode="dense", num_rounds=1` LoopAttention calls through O(N) Flash/MemEff SDPA (prevents 16K OOM).
    with _dense_sdpa_eval_context(model):
        return _run_eval_shard_impl(
            model=model,
            tok=tok,
            eval_dir=eval_dir,
            benchmarks=benchmarks,
            shard_idx=shard_idx,
            num_shards=num_shards,
            device=device,
            tail_window=tail_window,
            prefill_chunk_size=prefill_chunk_size,
            max_items=max_items,
            run_closed_book=run_closed_book,
            long_batch_size=long_batch_size,
            short_batch_size=short_batch_size,
            vt_max_new_tokens=vt_max_new_tokens,
            musique_max_new_tokens=musique_max_new_tokens,
            gsm8k_max_new_tokens=gsm8k_max_new_tokens,
            ifeval_max_new_tokens=ifeval_max_new_tokens,
            eval_suite=eval_suite,
            eval_budget=eval_budget,
            secondary_budget=secondary_budget,
            guardrails_file=guardrails_file,
            vt_reg_file=vt_reg_file,
            identity_max_items=identity_max_items,
            is_base_model=is_base_model,
        )


def _run_eval_shard_impl(
    *,
    model: Qwen3_5ForCausalLM,
    tok: Any,
    eval_dir: Path,
    benchmarks: Sequence[str],
    shard_idx: int,
    num_shards: int,
    device: torch.device,
    tail_window: int = DEFAULT_TAIL_WINDOW,
    prefill_chunk_size: int = DEFAULT_PREFILL_CHUNK,
    max_items: int | None = None,
    run_closed_book: bool = True,
    long_batch_size: int = 4,
    short_batch_size: int = 16,
    vt_max_new_tokens: int = 12,
    musique_max_new_tokens: int = 32,
    gsm8k_max_new_tokens: int = 512,
    ifeval_max_new_tokens: int = 512,
    eval_suite: str = "p20",
    eval_budget: int | None = None,
    secondary_budget: str | int | Sequence[int] | None = None,
    guardrails_file: str | None = None,
    vt_reg_file: str = "vt_reg_k24_id_400.jsonl",
    identity_max_items: int = 400,
    is_base_model: bool = False,
) -> dict[str, Any]:
    """Internal implementation of `run_eval_shard` (wrapped in `_dense_sdpa_eval_context`)."""
    eos_ids: set[int] = set()
    if tok.eos_token_id is not None:
        if isinstance(tok.eos_token_id, int):
            eos_ids.add(tok.eos_token_id)
        else:
            eos_ids.update(int(x) for x in tok.eos_token_id)
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end_id, int) and im_end_id >= 0:
        eos_ids.add(im_end_id)
    pad_id = int(tok.pad_token_id) if tok.pad_token_id is not None else (next(iter(eos_ids)) if eos_ids else 0)

    loop_layers = get_loop_attention_layers(model)
    has_loop = len(loop_layers) > 0
    is_loop_model = bool(
        has_loop
        and (loop_layers[0].mode == "disjoint_loop_sparse")
        and (int(loop_layers[0].num_rounds) >= 2)
    )
    is_dense_model = bool(
        has_loop
        and (loop_layers[0].mode == "dense")
        and (int(loop_layers[0].num_rounds) == 1)
    )
    eff_budget = (
        int(eval_budget)
        if eval_budget is not None
        else (int(loop_layers[0].B_total) if has_loop else 64)
    )
    is_m2_natural_suite = str(eval_suite) == "m2_natural"
    is_m2_suite = str(eval_suite) in ("m2", "m2_natural")
    vt_reg_path = (Path(vt_reg_file) if Path(vt_reg_file).is_absolute() else (eval_dir / vt_reg_file)).resolve()

    result: dict[str, Any] = {
        "shard_idx": shard_idx,
        "num_shards": num_shards,
        "eval_suite": eval_suite,
        "eval_budget": "dense" if is_dense_model else eff_budget,
        "is_loop_model": is_loop_model,
        "is_dense_model": is_dense_model,
        "vt_in_template": [],
        "vt_reg_k24_id": [],
        "vt_reg_k24_id_loop_off": [],
        "vt_final": [],
        "vt_final_loop_off": [],
        "vt_final_identity": [],
        "vt_v2_id": [],
        "vt_v2_id_loop_off": [],
        "vt_v2_ood": [],
        "vt_v2_ood_loop_off": [],
        "musique": [],
        "musique_loop_off": [],
        "musique_identity": [],
        "longbench_2wikimqa": [],
        "longbench_2wikimqa_loop_off": [],
        "longbench_2wikimqa_cos_stats": {},
        "longbench_hotpotqa": [],
        "longbench_hotpotqa_loop_off": [],
        "longbench_hotpotqa_cos_stats": {},
        "code_multihop": [],
        "code_multihop_loop_off": [],
        "code_multihop_coverage": [],
        "code_multihop_loop_off_coverage": [],
        "code_multihop_conditional_omega_records": [],
        "code_multihop_cos_stats": {},
        "guardrails": [],
        "guardrails_dense": [],
        "guardrails_sparse": [],
        "guardrails_loop_off": [],
        "omega_telemetry": {},
        "vt_reg_k24_id_coverage": [],
        "vt_reg_k24_id_loop_off_coverage": [],
        "vt_final_coverage": [],
        "vt_final_loop_off_coverage": [],
        "vt_final_identity_coverage": [],
        "vt_v2_id_coverage": [],
        "vt_v2_id_loop_off_coverage": [],
        "vt_v2_ood_coverage": [],
        "vt_v2_ood_loop_off_coverage": [],
        "musique_coverage": [],
        "musique_loop_off_coverage": [],
        "musique_identity_coverage": [],
        "musique_conditional_omega_records": [],
        "musique_cos_stats": {},
        "musique_omega_telemetry": {},
        "conditional_omega_records": [],
        "cos_stats": {},
        "secondary_budget": None,
        "secondary_budgets": [],
    }

    def _run_vt_pass(
        jsonl_name: str,
        *,
        item_cap: int | None = None,
        capture_causal: bool = False,
        capture_cond_omega: bool = False,
        capture_cos: bool = False,
        classify_topo: bool = False,
        bench_tag: str = "",
        use_blind_tail: bool | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
        cand_p = Path(jsonl_name)
        vt_path = cand_p if (cand_p.is_absolute() or cand_p.is_file()) else (eval_dir / jsonl_name)
        eff_cap = max_items
        if item_cap is not None and item_cap > 0:
            eff_cap = item_cap if eff_cap is None else min(eff_cap, item_cap)
        rows = _shard_rows(_read_jsonl(vt_path), shard_idx, num_shards, eff_cap)
        batches = _iter_exact_length_batches(rows, lambda r: int(r["prompt_len"]), long_batch_size)
        preds_out: list[dict[str, Any]] = []
        cur_is_dense = bool(has_loop and loop_layers[0].mode == "dense")
        eff_blind_tail = (has_loop and not cur_is_dense) if use_blind_tail is None else bool(use_blind_tail)
        causal_col = (
            _M2CausalTelemetryCollector(
                model,
                capture_cond_omega=capture_cond_omega,
                capture_cos=capture_cos,
            )
            if (capture_causal and has_loop and not cur_is_dense)
            else None
        )
        ctx = causal_col if causal_col is not None else contextlib.nullcontext()
        with ctx:
            for batch in batches:
                prompts = [r["input_ids"][: int(r["prompt_len"])] for r in batch]
                gens = greedy_generate_batched_exact(
                    model,
                    prompts,
                    max_new_tokens=vt_max_new_tokens,
                    eos_token_ids=eos_ids,
                    device=device,
                    tail_window=tail_window,
                    prefill_chunk_size=prefill_chunk_size,
                    use_blind_tail_mask=eff_blind_tail,
                    causal_collector=causal_col,
                    batch_rows=batch,
                )
                for row, gen_ids, p_ids in zip(batch, gens, prompts):
                    pred_text = tok.decode(gen_ids, skip_special_tokens=True)
                    gold = str(row["answer"])
                    correct = score_vt_prediction(pred_text, gold)
                    rec: dict[str, Any] = {
                        "row_id": row["row_id"],
                        "hops": int(row["hops"]),
                        "cluster_id": str(row.get("cluster_id") or row.get("haystack_doc_id") or row["row_id"]),
                        "gold": gold,
                        "pred": pred_text,
                        "correct": int(correct),
                        "template_leak": int(detect_template_prefix_leakage(pred_text)),
                    }
                    if "topology_family" in row:
                        rec["topology_family"] = str(row["topology_family"])
                    if classify_topo:
                        decoded_p = tok.decode(p_ids, skip_special_tokens=False)
                        is_clean, is_poll = classify_vt_row_clean_polluted(row, decoded_p)
                        rec["is_clean_all"] = int(is_clean)
                        rec["is_polluted"] = int(is_poll)
                    preds_out.append(rec)
        cov_out = causal_col.coverage_records if causal_col is not None else []
        cond_out = []
        if causal_col is not None and causal_col.conditional_omega_records:
            for cr in causal_col.conditional_omega_records:
                if bench_tag:
                    cr["benchmark"] = bench_tag
                cond_out.append(cr)
        cos_out = causal_col.export_cos_stats() if causal_col is not None else {}
        return preds_out, cov_out, cond_out, cos_out

    def _native_budget_ctx() -> Any:
        if not has_loop:
            return contextlib.nullcontext()
        if is_dense_model:
            return _eval_loop_intervention_context(model, mode="dense", num_rounds=1)
        if is_loop_model:
            half_b = eff_budget // 2
            return _eval_loop_intervention_context(
                model,
                mode="disjoint_loop_sparse",
                num_rounds=2,
                B_total=eff_budget,
                B_1=half_b,
                B_2=eff_budget - half_b,
                clear_round_budgets=True,
            )
        return _eval_loop_intervention_context(
            model,
            mode="one_shot_sparse",
            num_rounds=1,
            B_total=eff_budget,
            clear_b1_b2=True,
            clear_round_budgets=True,
        )

    def _loop_off_ctx(budget_val: int) -> Any:
        return _eval_loop_intervention_context(
            model,
            mode="one_shot_sparse",
            num_rounds=1,
            B_total=int(budget_val),
            clear_b1_b2=True,
            clear_round_budgets=True,
        )

    def _identity_ctx(budget_val: int) -> Any:
        half_b = int(budget_val) // 2
        return _eval_loop_intervention_context(
            model,
            mode="disjoint_loop_sparse",
            num_rounds=2,
            B_total=int(budget_val),
            B_1=half_b,
            B_2=int(budget_val) - half_b,
            clear_round_budgets=True,
            zero_bridge_out=True,
            reset_lambda_q_to_one=True,
            reset_merge_bias_to_zero=True,
        )

    # 1. VT Benchmarks: vt_in_template, vt_reg_k24_id, vt_final (+ causal loop-off & partition_identity in m2), vt_v2_id, vt_v2_ood
    run_vt_in = "vt_in_template" in benchmarks and (eval_dir / "vt_in_template_400.jsonl").is_file()
    run_vt_reg = "vt_reg_k24_id" in benchmarks and vt_reg_path.is_file()
    run_vt_fin = "vt_final" in benchmarks and (eval_dir / "vt_final_800.jsonl").is_file()
    run_v2_id = "vt_v2_id" in benchmarks and (eval_dir / "vt_v2_id_400.jsonl").is_file()
    run_v2_ood = "vt_v2_ood" in benchmarks and (eval_dir / "vt_v2_ood_400.jsonl").is_file()

    if run_vt_in or run_vt_reg or run_vt_fin or run_v2_id or run_v2_ood:
        budget_ctx = _native_budget_ctx() if (is_m2_suite or eval_budget is not None or is_dense_model) else contextlib.nullcontext()
        cos_parts: list[dict[str, Any]] = []
        with budget_ctx:
            with _OmegaTelemetryCollector(model) as collector:
                if run_vt_in:
                    p_in, _, _, _ = _run_vt_pass("vt_in_template_400.jsonl")
                    result["vt_in_template"] = p_in
                if run_vt_reg:
                    p_reg, cov_reg, cond_reg, cos_reg = _run_vt_pass(
                        str(vt_reg_path),
                        capture_causal=True,
                        capture_cond_omega=is_loop_model,
                        capture_cos=is_loop_model,
                        bench_tag="vt_reg_k24_id",
                    )
                    result["vt_reg_k24_id"] = p_reg
                    result["vt_reg_k24_id_coverage"] = cov_reg
                    result["conditional_omega_records"].extend(cond_reg)
                    if cos_reg:
                        cos_parts.append(cos_reg)
                if run_vt_fin:
                    p_fin, cov_fin, cond_fin, cos_fin = _run_vt_pass(
                        "vt_final_800.jsonl",
                        capture_causal=is_m2_suite,
                        capture_cond_omega=(is_m2_suite and is_loop_model),
                        capture_cos=(is_m2_suite and is_loop_model),
                        classify_topo=is_m2_suite,
                        bench_tag="vt_final",
                    )
                    result["vt_final"] = p_fin
                    result["vt_final_coverage"] = cov_fin
                    result["conditional_omega_records"].extend(cond_fin)
                    if cos_fin:
                        cos_parts.append(cos_fin)
                if run_v2_id:
                    p_id, cov_id, cond_id, cos_id = _run_vt_pass(
                        "vt_v2_id_400.jsonl",
                        capture_causal=True,
                        capture_cond_omega=is_loop_model,
                        capture_cos=is_loop_model,
                        bench_tag="vt_v2_id",
                    )
                    result["vt_v2_id"] = p_id
                    result["vt_v2_id_coverage"] = cov_id
                    result["conditional_omega_records"].extend(cond_id)
                    if cos_id:
                        cos_parts.append(cos_id)
                if run_v2_ood:
                    p_ood, cov_ood, cond_ood, cos_ood = _run_vt_pass(
                        "vt_v2_ood_400.jsonl",
                        capture_causal=True,
                        capture_cond_omega=is_loop_model,
                        capture_cos=is_loop_model,
                        bench_tag="vt_v2_ood",
                    )
                    result["vt_v2_ood"] = p_ood
                    result["vt_v2_ood_coverage"] = cov_ood
                    result["conditional_omega_records"].extend(cond_ood)
                    if cos_ood:
                        cos_parts.append(cos_ood)
                result["omega_telemetry"] = collector.summary()

        if cos_parts:
            merged_cs = merge_cos_stats(cos_parts)
            result["cos_stats"] = {
                "cos_sum": sum(float(x.get("cos_sum", 0.0)) for x in cos_parts),
                "cos_cnt": sum(int(x.get("cos_cnt", 0)) for x in cos_parts),
                "per_layer_sum_cnt": {
                    str(lid): [
                        sum(float(x.get("per_layer_sum_cnt", {}).get(str(lid), [0.0, 0])[0]) for x in cos_parts),
                        sum(int(x.get("per_layer_sum_cnt", {}).get(str(lid), [0.0, 0])[1]) for x in cos_parts),
                    ]
                    for lid in {k for x in cos_parts for k in x.get("per_layer_sum_cnt", {})}
                },
                "preview": merged_cs,
            }

        # Same-weights causal interventions for Loop models in M2 suite (`T=1` loop-off + `partition_identity`)
        if is_m2_suite and is_loop_model:
            with _loop_off_ctx(eff_budget):
                if run_vt_reg:
                    p_reg_lo, cov_reg_lo, _, _ = _run_vt_pass(str(vt_reg_path), capture_causal=True)
                    result["vt_reg_k24_id_loop_off"] = p_reg_lo
                    result["vt_reg_k24_id_loop_off_coverage"] = cov_reg_lo
                if run_vt_fin:
                    p_lo, cov_lo, _, _ = _run_vt_pass(
                        "vt_final_800.jsonl", capture_causal=True, classify_topo=True
                    )
                    result["vt_final_loop_off"] = p_lo
                    result["vt_final_loop_off_coverage"] = cov_lo
                if run_v2_id:
                    p_id_lo, cov_id_lo, _, _ = _run_vt_pass("vt_v2_id_400.jsonl", capture_causal=True)
                    result["vt_v2_id_loop_off"] = p_id_lo
                    result["vt_v2_id_loop_off_coverage"] = cov_id_lo
                if run_v2_ood:
                    p_ood_lo, cov_ood_lo, _, _ = _run_vt_pass("vt_v2_ood_400.jsonl", capture_causal=True)
                    result["vt_v2_ood_loop_off"] = p_ood_lo
                    result["vt_v2_ood_loop_off_coverage"] = cov_ood_lo

            if run_vt_fin and int(identity_max_items) > 0:
                with _identity_ctx(eff_budget):
                    p_ident, cov_ident, _, _ = _run_vt_pass(
                        "vt_final_800.jsonl",
                        item_cap=int(identity_max_items),
                        capture_causal=True,
                        classify_topo=True,
                    )
                    result["vt_final_identity"] = p_ident
                    result["vt_final_identity_coverage"] = cov_ident

    # 1b. Optional Secondary Budget Generalization Sweep (single B or comma-separated e.g. '64,128,256,512')
    sec_budgets = _parse_secondary_budgets(secondary_budget)
    sec_target: tuple[str, str] | None = None
    if not is_m2_natural_suite:
        if run_vt_reg:
            sec_target = ("vt_reg_k24_id", str(vt_reg_path))
        elif (eval_dir / "vt_v2_id_400.jsonl").is_file():
            sec_target = ("vt_v2_id", "vt_v2_id_400.jsonl")
        elif vt_reg_path.is_file():
            sec_target = ("vt_reg_k24_id", str(vt_reg_path))

    if sec_budgets and sec_target is not None:
        sec_tkey, sec_tfile = sec_target
        sec_list: list[dict[str, Any]] = []
        for sec_b in sec_budgets:
            sec_out: dict[str, Any] = {
                "budget": sec_b,
                "target_benchmark": sec_tkey,
                sec_tkey: [],
                f"{sec_tkey}_coverage": [],
                f"{sec_tkey}_loop_off": [],
                f"{sec_tkey}_loop_off_coverage": [],
            }
            if is_loop_model:
                half_s = sec_b // 2
                with _eval_loop_intervention_context(
                    model,
                    mode="disjoint_loop_sparse",
                    num_rounds=2,
                    B_total=sec_b,
                    B_1=half_s,
                    B_2=sec_b - half_s,
                    clear_round_budgets=True,
                ):
                    p_s, c_s, _, _ = _run_vt_pass(sec_tfile, capture_causal=True, use_blind_tail=True)
                    sec_out[sec_tkey] = p_s
                    sec_out[f"{sec_tkey}_coverage"] = c_s
                with _loop_off_ctx(sec_b):
                    p_slo, c_slo, _, _ = _run_vt_pass(sec_tfile, capture_causal=True, use_blind_tail=True)
                    sec_out[f"{sec_tkey}_loop_off"] = p_slo
                    sec_out[f"{sec_tkey}_loop_off_coverage"] = c_slo
            elif has_loop:
                with _loop_off_ctx(sec_b):
                    p_s, c_s, _, _ = _run_vt_pass(sec_tfile, capture_causal=True, use_blind_tail=True)
                    sec_out[sec_tkey] = p_s
                    sec_out[f"{sec_tkey}_coverage"] = c_s
            else:
                p_s, c_s, _, _ = _run_vt_pass(sec_tfile, capture_causal=False, use_blind_tail=False)
                sec_out[sec_tkey] = p_s
                sec_out[f"{sec_tkey}_coverage"] = c_s
            sec_list.append(sec_out)
        result["secondary_budgets"] = sec_list
        result["secondary_budget"] = sec_list[0] if sec_list else None

    # Shared open-book QA pass helper (MuSiQue-16K 256/800, LongBench 2WikiMQA/HotpotQA, Code Multi-Hop)
    def _extract_gold_and_aliases(row: dict[str, Any]) -> tuple[str, list[str]]:
        cands: list[str] = []
        if row.get("answer") is not None and str(row["answer"]).strip():
            cands.append(str(row["answer"]))
        for a in (row.get("answers") or []):
            s = str(a)
            if s.strip() and s not in cands:
                cands.append(s)
        for a in (row.get("answer_aliases") or []):
            s = str(a)
            if s.strip() and s not in cands:
                cands.append(s)
        if not cands:
            return "", []
        return cands[0], cands[1:]

    def _run_qa_open_pass(
        pass_rows: Sequence[dict[str, Any]],
        *,
        max_new_tokens: int,
        bench_tag: str,
        capture_causal: bool = False,
        capture_cond_omega: bool = False,
        capture_cos: bool = False,
        use_blind_tail: bool | None = None,
    ) -> tuple[dict[str, str], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
        preds_map: dict[str, str] = {}
        cur_is_dense = bool(has_loop and loop_layers[0].mode == "dense")
        eff_blind_tail = (has_loop and not cur_is_dense) if use_blind_tail is None else bool(use_blind_tail)
        qa_col = (
            _M2CausalTelemetryCollector(
                model,
                capture_cond_omega=capture_cond_omega,
                capture_cos=capture_cos,
            )
            if (capture_causal and has_loop and not cur_is_dense)
            else None
        )
        m_ctx = qa_col if qa_col is not None else contextlib.nullcontext()
        with m_ctx:
            for batch in _iter_exact_length_batches(pass_rows, lambda r: int(r["prompt_len"]), long_batch_size):
                prompts = [r["input_ids"][: int(r["prompt_len"])] for r in batch]
                gens = greedy_generate_batched_exact(
                    model,
                    prompts,
                    max_new_tokens=max_new_tokens,
                    eos_token_ids=eos_ids,
                    device=device,
                    tail_window=tail_window,
                    prefill_chunk_size=prefill_chunk_size,
                    use_blind_tail_mask=eff_blind_tail,
                    causal_collector=qa_col,
                    batch_rows=batch,
                )
                for row, gen_ids in zip(batch, gens):
                    preds_map[row["row_id"]] = tok.decode(gen_ids, skip_special_tokens=True)
        cov_out = qa_col.coverage_records if qa_col is not None else []
        cond_out: list[dict[str, Any]] = []
        if qa_col is not None and qa_col.conditional_omega_records:
            for cr in qa_col.conditional_omega_records:
                cr["benchmark"] = bench_tag
                cond_out.append(cr)
        cos_out = qa_col.export_cos_stats() if (qa_col is not None and capture_cos) else {}
        return preds_map, cov_out, cond_out, cos_out

    def _build_musique_records(
        pass_rows: Sequence[dict[str, Any]],
        open_map: dict[str, str],
        closed_map: dict[str, str] | None = None,
        cluster_map: dict[str, str] | None = None,
    ) -> list[dict[str, Any]]:
        out_recs: list[dict[str, Any]] = []
        has_closed = closed_map is not None
        for row in pass_rows:
            rid = row["row_id"]
            pred_open = open_map[rid]
            gold, aliases = _extract_gold_and_aliases(row)
            em_open, f1_open = score_musique_prediction(pred_open, gold, aliases)
            cb_pred = closed_map.get(rid, "") if closed_map is not None else ""
            cb_em, cb_f1 = score_musique_prediction(cb_pred, gold, aliases) if has_closed else (None, None)
            dev_id = str(row.get("musique_dev_id") or row.get("cluster_id") or rid)
            cid = str(cluster_map[rid]) if (cluster_map is not None and rid in cluster_map) else dev_id
            rec: dict[str, Any] = {
                "row_id": rid,
                "cluster_id": cid,
                "musique_dev_id": dev_id,
                "hops": int(row.get("hops", 2)),
                "gold": gold,
                "pred_open": pred_open,
                "em_open": em_open,
                "f1_open": f1_open,
                "closed_book_evaluated": bool(has_closed),
                "pred_closed": cb_pred,
                "em_closed": cb_em,
                "f1_closed": cb_f1,
                "template_leak": int(detect_template_prefix_leakage(pred_open)),
            }
            if "_orig_idx" in row:
                rec["orig_idx"] = int(row["_orig_idx"])
            out_recs.append(rec)
        return out_recs

    # 2. MuSiQue-16K (256 in p20/m2; 800 in m2_natural) + M2 causal loop-off/identity/cos/omega
    mus_path: Path | None = None
    if "musique" in benchmarks:
        if is_m2_natural_suite and (eval_dir / "musique_16k_800.jsonl").is_file():
            mus_path = eval_dir / "musique_16k_800.jsonl"
        elif (eval_dir / "musique_16k_256.jsonl").is_file():
            mus_path = eval_dir / "musique_16k_256.jsonl"
        elif (eval_dir / "musique_16k_800.jsonl").is_file():
            mus_path = eval_dir / "musique_16k_800.jsonl"

    if mus_path is not None:
        all_mus_rows = [{"_orig_idx": i, **r} for i, r in enumerate(_read_jsonl(mus_path))]
        mus_cluster_map = compute_musique_cluster_ids(all_mus_rows, tok=tok)
        rows = _shard_rows(all_mus_rows, shard_idx, num_shards, max_items)

        mus_budget_ctx = _native_budget_ctx() if (is_m2_suite or eval_budget is not None or is_dense_model) else contextlib.nullcontext()
        with mus_budget_ctx:
            with _OmegaTelemetryCollector(model) as mus_omega_col:
                open_preds_by_id, mus_cov, mus_cond, mus_cos = _run_qa_open_pass(
                    rows,
                    max_new_tokens=musique_max_new_tokens,
                    bench_tag="musique_16k",
                    capture_causal=(is_m2_suite and has_loop),
                    capture_cond_omega=(is_m2_suite and is_loop_model),
                    capture_cos=(is_m2_suite and is_loop_model),
                )
                result["musique_omega_telemetry"] = mus_omega_col.summary()
        result["musique_coverage"] = mus_cov
        result["musique_conditional_omega_records"] = mus_cond
        if mus_cos:
            result["musique_cos_stats"] = mus_cos

        closed_preds_by_id: dict[str, str] = {}
        eff_closed_book = run_closed_book and (not is_m2_suite)
        if eff_closed_book and rows:
            cb_pairs: list[tuple[str, list[int]]] = []
            for row in rows:
                cb_prompt = tok.apply_chat_template(
                    [
                        {
                            "role": "user",
                            "content": f"Answer the following question concisely with only the short answer.\n\nQuestion: {row['question']}",
                        }
                    ],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                cb_pairs.append((row["row_id"], tok.encode(cb_prompt, add_special_tokens=False)))
            cb_pairs.sort(key=lambda x: len(x[1]))
            s_bsz = max(1, int(short_batch_size))
            for start in range(0, len(cb_pairs), s_bsz):
                chunk = cb_pairs[start : start + s_bsz]
                cb_gens = greedy_generate_batched_short(
                    model,
                    [x[1] for x in chunk],
                    max_new_tokens=musique_max_new_tokens,
                    eos_token_ids=eos_ids,
                    pad_token_id=pad_id,
                    device=device,
                    tail_window=tail_window,
                    prefill_chunk_size=prefill_chunk_size,
                    use_blind_tail_mask=(has_loop and not is_dense_model),
                )
                for (rid, _), gen_ids in zip(chunk, cb_gens):
                    closed_preds_by_id[rid] = tok.decode(gen_ids, skip_special_tokens=True)

        result["musique"] = _build_musique_records(
            rows, open_preds_by_id, closed_preds_by_id if eff_closed_book else None, cluster_map=mus_cluster_map
        )

        # Same-weights causal interventions on MuSiQue-16K for Loop models in M2 / M2-natural suite
        if is_m2_suite and is_loop_model and rows:
            with _loop_off_ctx(eff_budget):
                lo_map, lo_cov, _, _ = _run_qa_open_pass(
                    rows, max_new_tokens=musique_max_new_tokens, bench_tag="musique_16k", capture_causal=True
                )
            result["musique_loop_off"] = _build_musique_records(rows, lo_map, cluster_map=mus_cluster_map)
            result["musique_loop_off_coverage"] = lo_cov

            if int(identity_max_items) > 0:
                ident_cap = int(identity_max_items)
                eff_mus_ident_cap = ident_cap if max_items is None else min(max_items, ident_cap)
                mus_ident_rows = _shard_rows(all_mus_rows, shard_idx, num_shards, eff_mus_ident_cap)
                with _identity_ctx(eff_budget):
                    id_map, id_cov, _, _ = _run_qa_open_pass(
                        mus_ident_rows, max_new_tokens=musique_max_new_tokens, bench_tag="musique_16k", capture_causal=True
                    )
                result["musique_identity"] = _build_musique_records(mus_ident_rows, id_map, cluster_map=mus_cluster_map)
                result["musique_identity_coverage"] = id_cov

        # Secondary budget sweep on MuSiQue-16K[:400] for `--eval-suite m2_natural`
        if is_m2_natural_suite and sec_budgets:
            sec_cap = 400 if max_items is None else min(max_items, 400)
            mus_sec_rows = _shard_rows(all_mus_rows, shard_idx, num_shards, sec_cap)
            sec_list = []
            for sec_b in sec_budgets:
                sec_out = {
                    "budget": sec_b,
                    "target_benchmark": "musique_16k",
                    "musique_16k": [],
                    "musique_16k_coverage": [],
                    "musique_16k_loop_off": [],
                    "musique_16k_loop_off_coverage": [],
                }
                if is_loop_model:
                    half_s = sec_b // 2
                    with _eval_loop_intervention_context(
                        model,
                        mode="disjoint_loop_sparse",
                        num_rounds=2,
                        B_total=sec_b,
                        B_1=half_s,
                        B_2=sec_b - half_s,
                        clear_round_budgets=True,
                    ):
                        s_map, s_cov, _, _ = _run_qa_open_pass(
                            mus_sec_rows,
                            max_new_tokens=musique_max_new_tokens,
                            bench_tag="musique_16k",
                            capture_causal=True,
                            use_blind_tail=True,
                        )
                        sec_out["musique_16k"] = _build_musique_records(mus_sec_rows, s_map, cluster_map=mus_cluster_map)
                        sec_out["musique_16k_coverage"] = s_cov
                    with _loop_off_ctx(sec_b):
                        slo_map, slo_cov, _, _ = _run_qa_open_pass(
                            mus_sec_rows,
                            max_new_tokens=musique_max_new_tokens,
                            bench_tag="musique_16k",
                            capture_causal=True,
                            use_blind_tail=True,
                        )
                        sec_out["musique_16k_loop_off"] = _build_musique_records(mus_sec_rows, slo_map, cluster_map=mus_cluster_map)
                        sec_out["musique_16k_loop_off_coverage"] = slo_cov
                elif has_loop:
                    with _loop_off_ctx(sec_b):
                        s_map, s_cov, _, _ = _run_qa_open_pass(
                            mus_sec_rows,
                            max_new_tokens=musique_max_new_tokens,
                            bench_tag="musique_16k",
                            capture_causal=True,
                            use_blind_tail=True,
                        )
                        sec_out["musique_16k"] = _build_musique_records(mus_sec_rows, s_map, cluster_map=mus_cluster_map)
                        sec_out["musique_16k_coverage"] = s_cov
                else:
                    s_map, s_cov, _, _ = _run_qa_open_pass(
                        mus_sec_rows,
                        max_new_tokens=musique_max_new_tokens,
                        bench_tag="musique_16k",
                        capture_causal=False,
                        use_blind_tail=False,
                    )
                    sec_out["musique_16k"] = _build_musique_records(mus_sec_rows, s_map, cluster_map=mus_cluster_map)
                    sec_out["musique_16k_coverage"] = s_cov
                sec_list.append(sec_out)
            result["secondary_budgets"] = sec_list
            result["secondary_budget"] = sec_list[0] if sec_list else None

    # 2b. Zero-Shot OOD LongBench Multi-Hop QA (`2wikimqa` & `hotpotqa`) for `m2_natural`
    for lb_key, lb_fname in (
        ("longbench_2wikimqa", "longbench_2wikimqa_16k_200.jsonl"),
        ("longbench_hotpotqa", "longbench_hotpotqa_16k_200.jsonl"),
    ):
        lb_path = eval_dir / lb_fname
        if lb_key in benchmarks and lb_path.is_file():
            lb_rows = _shard_rows(_read_jsonl(lb_path), shard_idx, num_shards, max_items)

            def _build_lb_records(pass_rows: Sequence[dict[str, Any]], pred_map: dict[str, str]) -> list[dict[str, Any]]:
                recs: list[dict[str, Any]] = []
                for row in pass_rows:
                    rid = row["row_id"]
                    pred_txt = pred_map[rid]
                    gold, aliases = _extract_gold_and_aliases(row)
                    em_v, f1_v = score_musique_prediction(pred_txt, gold, aliases)
                    recs.append(
                        {
                            "row_id": rid,
                            "cluster_id": str(row.get("cluster_id") or row.get("source_id") or rid),
                            "gold": gold,
                            "pred_open": pred_txt,
                            "em_open": em_v,
                            "f1_open": f1_v,
                            "template_leak": int(detect_template_prefix_leakage(pred_txt)),
                        }
                    )
                return recs

            lb_budget_ctx = _native_budget_ctx() if (is_m2_suite or eval_budget is not None or is_dense_model) else contextlib.nullcontext()
            with lb_budget_ctx:
                lb_map, _, _, lb_cos = _run_qa_open_pass(
                    lb_rows,
                    max_new_tokens=musique_max_new_tokens,
                    bench_tag=lb_key,
                    capture_causal=(is_m2_suite and is_loop_model),
                    capture_cond_omega=False,
                    capture_cos=(is_m2_suite and is_loop_model),
                )
            result[lb_key] = _build_lb_records(lb_rows, lb_map)
            if lb_cos:
                result[f"{lb_key}_cos_stats"] = lb_cos

            if is_m2_suite and is_loop_model and lb_rows:
                with _loop_off_ctx(eff_budget):
                    lb_lo_map, _, _, _ = _run_qa_open_pass(
                        lb_rows, max_new_tokens=musique_max_new_tokens, bench_tag=lb_key, capture_causal=False
                    )
                result[f"{lb_key}_loop_off"] = _build_lb_records(lb_rows, lb_lo_map)

    # 2c. Held-Out Code Multi-Hop (`code_multihop_16k_200.jsonl`) for `m2_natural`
    code_path = eval_dir / "code_multihop_16k_200.jsonl"
    if "code_multihop" in benchmarks and code_path.is_file():
        code_rows = _shard_rows(_read_jsonl(code_path), shard_idx, num_shards, max_items)

        def _build_code_records(pass_rows: Sequence[dict[str, Any]], pred_map: dict[str, str]) -> list[dict[str, Any]]:
            recs: list[dict[str, Any]] = []
            for row in pass_rows:
                rid = row["row_id"]
                pred_txt = pred_map[rid]
                gold, aliases = _extract_gold_and_aliases(row)
                exact = score_vt_prediction(pred_txt, gold) or any(score_vt_prediction(pred_txt, a) for a in aliases)
                em_v, f1_v = score_musique_prediction(pred_txt, gold, aliases)
                recs.append(
                    {
                        "row_id": rid,
                        "hops": int(row.get("hops", 2)),
                        "cluster_id": str(row.get("cluster_id") or row.get("haystack_doc_id") or rid),
                        "gold": gold,
                        "pred": pred_txt,
                        "correct": int(exact or (em_v >= 0.5)),
                        "em_open": em_v,
                        "f1_open": f1_v,
                        "template_leak": int(detect_template_prefix_leakage(pred_txt)),
                    }
                )
            return recs

        code_budget_ctx = _native_budget_ctx() if (is_m2_suite or eval_budget is not None or is_dense_model) else contextlib.nullcontext()
        with code_budget_ctx:
            code_map, code_cov, code_cond, code_cos = _run_qa_open_pass(
                code_rows,
                max_new_tokens=vt_max_new_tokens,
                bench_tag="code_multihop",
                capture_causal=(is_m2_suite and has_loop),
                capture_cond_omega=(is_m2_suite and is_loop_model),
                capture_cos=(is_m2_suite and is_loop_model),
            )
        result["code_multihop"] = _build_code_records(code_rows, code_map)
        result["code_multihop_coverage"] = code_cov
        result["code_multihop_conditional_omega_records"] = code_cond
        if code_cos:
            result["code_multihop_cos_stats"] = code_cos

        if is_m2_suite and is_loop_model and code_rows:
            with _loop_off_ctx(eff_budget):
                code_lo_map, code_lo_cov, _, _ = _run_qa_open_pass(
                    code_rows, max_new_tokens=vt_max_new_tokens, bench_tag="code_multihop", capture_causal=True
                )
            result["code_multihop_loop_off"] = _build_code_records(code_rows, code_lo_map)
            result["code_multihop_loop_off_coverage"] = code_lo_cov

    # 3. Guardrails — P0-1 Dual-Protocol Fair Guardrails (`guardrails_dense` for ALL arms + matched `guardrails_sparse` + `guardrails_loop_off`)
    if "guardrails" in benchmarks or "guardrails_full_ifeval541" in benchmarks or "guardrails_only" in benchmarks:
        if guardrails_file:
            guard_path = Path(guardrails_file) if Path(guardrails_file).is_absolute() else (eval_dir / guardrails_file)
        elif ("guardrails_full_ifeval541" in benchmarks or is_m2_suite) and (eval_dir / "guardrails_full_ifeval541.jsonl").is_file():
            guard_path = eval_dir / "guardrails_full_ifeval541.jsonl"
        else:
            guard_path = eval_dir / "guardrails_200.jsonl"
        all_guard = _read_jsonl(guard_path)
        if max_items is not None and max_items > 0:
            half = max(1, max_items // 2)
            gsm_sub = [r for r in all_guard if r.get("benchmark") == "gsm8k"][:half]
            if_sub = [r for r in all_guard if r.get("benchmark") == "ifeval"][: max(1, max_items - len(gsm_sub))]
            all_guard = gsm_sub + if_sub
        rows = [r for i, r in enumerate(all_guard) if (i % num_shards) == shard_idx]
        s_bsz = max(1, int(short_batch_size))
        r_blk_guard = max(1, int(loop_layers[0].r_block)) if has_loop else 4

        def _run_guardrail_pass(pass_rows: Sequence[dict[str, Any]], *, use_blind_tail: bool, align_mod_rblock: bool) -> list[dict[str, Any]]:
            recs_out: list[dict[str, Any]] = []
            for bench, max_toks in (("gsm8k", gsm8k_max_new_tokens), ("ifeval", ifeval_max_new_tokens)):
                b_rows = [r for r in pass_rows if str(r["benchmark"]) == bench]
                if align_mod_rblock:
                    b_rows.sort(key=lambda r: (len(r["prompt_ids"]) % r_blk_guard, len(r["prompt_ids"])))
                else:
                    b_rows.sort(key=lambda r: len(r["prompt_ids"]))
                for start in range(0, len(b_rows), s_bsz):
                    batch = b_rows[start : start + s_bsz]
                    gens = greedy_generate_batched_short(
                        model,
                        [r["prompt_ids"] for r in batch],
                        max_new_tokens=max_toks,
                        eos_token_ids=eos_ids,
                        pad_token_id=pad_id,
                        device=device,
                        tail_window=tail_window,
                        prefill_chunk_size=prefill_chunk_size,
                        use_blind_tail_mask=use_blind_tail,
                    )
                    for row, gen_ids in zip(batch, gens):
                        pred_text = tok.decode(gen_ids, skip_special_tokens=True)
                        t1_leak = detect_template_prefix_leakage(pred_text)
                        if bench == "gsm8k":
                            correct, extracted = score_gsm8k_prediction(pred_text, str(row["gold_answer"]))
                            t2_leak = detect_gsm8k_no_reasoning_leakage(pred_text)
                            recs_out.append(
                                {
                                    "row_id": row["row_id"],
                                    "benchmark": "gsm8k",
                                    "gold_answer": str(row["gold_answer"]),
                                    "extracted": extracted,
                                    "pred": pred_text,
                                    "pred_chars": len(pred_text.strip()),
                                    "correct": int(correct),
                                    "template_leak": int(t1_leak),
                                    "gsm8k_short_no_reasoning_leak": int(t2_leak),
                                }
                            )
                        else:
                            if_scores = score_ifeval_prediction(row, pred_text)
                            recs_out.append(
                                {
                                    "row_id": row["row_id"],
                                    "benchmark": "ifeval",
                                    "key": row["key"],
                                    "pred": pred_text,
                                    "prompt_strict": int(if_scores["prompt_strict"]),
                                    "inst_strict_list": if_scores["inst_strict_list"],
                                    "prompt_loose": int(if_scores["prompt_loose"]),
                                    "inst_loose_list": if_scores["inst_loose_list"],
                                    "template_leak": int(t1_leak),
                                }
                            )
            return recs_out

        # Protocol 1: `guardrails_dense` (ALL arms incl. base_eval & trained M2-a/b/c/d in matched mode='dense', T=1)
        dense_ctx: Any = _eval_loop_intervention_context(model, mode="dense", num_rounds=1) if has_loop else contextlib.nullcontext()
        with dense_ctx:
            dense_guard_recs = _run_guardrail_pass(rows, use_blind_tail=False, align_mod_rblock=False)
        result["guardrails_dense"] = dense_guard_recs

        # Protocol 2: Native / matched sparse `B=eff_budget` stress-test (zero left-pad sink/r_block corruption!)
        if is_base_model or is_dense_model:
            result["guardrails"] = list(dense_guard_recs)
            if is_base_model and has_loop and (is_m2_suite or eval_budget is not None):
                with _loop_off_ctx(eff_budget):
                    result["guardrails_sparse"] = _run_guardrail_pass(rows, use_blind_tail=True, align_mod_rblock=True)
        else:
            guard_ctx = _native_budget_ctx() if (is_m2_suite or eval_budget is not None) else contextlib.nullcontext()
            with guard_ctx:
                sparse_guard_recs = _run_guardrail_pass(rows, use_blind_tail=has_loop, align_mod_rblock=has_loop)
            result["guardrails"] = sparse_guard_recs
            if has_loop:
                result["guardrails_sparse"] = list(sparse_guard_recs)
            if is_m2_suite and is_loop_model and rows:
                with _loop_off_ctx(eff_budget):
                    result["guardrails_loop_off"] = _run_guardrail_pass(rows, use_blind_tail=True, align_mod_rblock=True)

    return result


def compute_hop_frontier_k_star(per_hop: dict[str, dict[str, Any]], threshold: float = 0.50) -> dict[str, int]:
    """Compute hop frontier `k*` (max hop and max contiguous hop with accuracy >= `threshold`)."""
    hops_sorted = sorted(int(k) for k in per_hop)
    k_max = 0
    k_contig = 0
    broken = False
    for h in hops_sorted:
        acc = float(per_hop[str(h)]["acc"])
        if acc >= threshold:
            k_max = h
            if not broken:
                k_contig = h
        else:
            broken = True
    return {"k_star_max": k_max, "k_star_contiguous": k_contig}


def _aggregate_vt_metrics(vt_records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute per-hop accuracy, `k>=3 / 2..4 / 5..8 / 9..12`, `CLEAN/POLLUTED`, hop frontier `k*`, and leak rate."""
    by_hop: dict[int, list[int]] = collections.defaultdict(list)
    for r in vt_records:
        by_hop[int(r["hops"])].append(int(r["correct"]))
    per_hop: dict[str, dict[str, Any]] = {}
    for h in sorted(by_hop):
        vals = by_hop[h]
        per_hop[str(h)] = {
            "correct": int(sum(vals)),
            "total": len(vals),
            "acc": round(sum(vals) / len(vals), 6),
        }
    k_ge_3 = [int(r["correct"]) for r in vt_records if int(r["hops"]) >= 3]
    k_2_to_4 = [int(r["correct"]) for r in vt_records if 2 <= int(r["hops"]) <= 4]
    k_3_to_5 = [int(r["correct"]) for r in vt_records if 3 <= int(r["hops"]) <= 5]
    k_5_to_8 = [int(r["correct"]) for r in vt_records if 5 <= int(r["hops"]) <= 8]
    k_9_to_12 = [int(r["correct"]) for r in vt_records if 9 <= int(r["hops"]) <= 12]
    all_vt = [int(r["correct"]) for r in vt_records]
    t1_vt = sum(int(r["template_leak"]) for r in vt_records) / len(vt_records)
    frontier = compute_hop_frontier_k_star(per_hop, threshold=0.50)
    n_vt_clusters = len({str(r.get("cluster_id", r["row_id"])) for r in vt_records})
    out: dict[str, Any] = {
        "n_total": len(all_vt),
        "n_clusters": n_vt_clusters,
        "acc_all": round(sum(all_vt) / len(all_vt), 6),
        "n_k_ge_3": len(k_ge_3),
        "acc_k_ge_3": round(sum(k_ge_3) / len(k_ge_3), 6) if k_ge_3 else 0.0,
        "n_k_2_to_4": len(k_2_to_4),
        "acc_k_2_to_4": round(sum(k_2_to_4) / len(k_2_to_4), 6) if k_2_to_4 else 0.0,
        "n_k_3_to_5": len(k_3_to_5),
        "acc_k_3_to_5": round(sum(k_3_to_5) / len(k_3_to_5), 6) if k_3_to_5 else 0.0,
        "n_k_5_to_8": len(k_5_to_8),
        "acc_k_5_to_8": round(sum(k_5_to_8) / len(k_5_to_8), 6) if k_5_to_8 else 0.0,
        "hop_frontier": frontier,
        "per_hop": per_hop,
        "template_prefix_leak_rate": round(t1_vt, 6),
    }
    if k_9_to_12:
        out["n_k_9_to_12"] = len(k_9_to_12)
        out["acc_k_9_to_12"] = round(sum(k_9_to_12) / len(k_9_to_12), 6)
    if any("is_clean_all" in r for r in vt_records):
        clean_all = [int(r["correct"]) for r in vt_records if int(r.get("is_clean_all", 0)) == 1]
        poll_all = [int(r["correct"]) for r in vt_records if int(r.get("is_polluted", 0)) == 1]
        clean_58 = [int(r["correct"]) for r in vt_records if int(r.get("is_clean_all", 0)) == 1 and 5 <= int(r["hops"]) <= 8]
        poll_58 = [int(r["correct"]) for r in vt_records if int(r.get("is_polluted", 0)) == 1 and 5 <= int(r["hops"]) <= 8]
        out["topology_slices"] = {
            "clean_all": {"n": len(clean_all), "acc": round(sum(clean_all) / len(clean_all), 6) if clean_all else None},
            "polluted_all": {"n": len(poll_all), "acc": round(sum(poll_all) / len(poll_all), 6) if poll_all else None},
            "clean_k_5_to_8": {"n": len(clean_58), "acc": round(sum(clean_58) / len(clean_58), 6) if clean_58 else None},
            "polluted_k_5_to_8": {"n": len(poll_58), "acc": round(sum(poll_58) / len(poll_58), 6) if poll_58 else None},
        }
    return out


def _aggregate_musique_metrics(
    musique_records: Sequence[dict[str, Any]],
    *,
    include_first_256: bool = True,
    matched_row_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Summarize MuSiQue-16K EM/F1 (overall + per-hop + optional `first_256` & `matched_400` sub-slices) and leak rate."""
    n_m = len(musique_records)
    open_em = sum(float(r["em_open"]) for r in musique_records) / n_m
    open_f1 = sum(float(r["f1_open"]) for r in musique_records) / n_m
    has_closed = any(r.get("closed_book_evaluated") is True for r in musique_records) or (
        all("closed_book_evaluated" not in r for r in musique_records)
        and any(bool(r.get("pred_closed")) for r in musique_records)
    )
    if has_closed:
        cb_em: float | None = round(sum(float(r.get("em_closed") or 0.0) for r in musique_records) / n_m, 6)
        cb_f1: float | None = round(sum(float(r.get("f1_closed") or 0.0) for r in musique_records) / n_m, 6)
        d_cb_em: float | None = round(open_em - cb_em, 6)
        d_cb_f1: float | None = round(open_f1 - cb_f1, 6)
    else:
        cb_em = None
        cb_f1 = None
        d_cb_em = None
        d_cb_f1 = None
    t1_m = sum(int(r.get("template_leak", 0)) for r in musique_records) / n_m
    by_hop: dict[int, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in musique_records:
        by_hop[int(r.get("hops", 2))].append(r)
    per_hop = {
        str(h): {
            "n_total": len(vals),
            "open_book_em": round(sum(float(x["em_open"]) for x in vals) / len(vals), 6),
            "open_book_f1": round(sum(float(x["f1_open"]) for x in vals) / len(vals), 6),
        }
        for h, vals in sorted(by_hop.items())
    }
    out: dict[str, Any] = {
        "n_total": n_m,
        "open_book_em": round(open_em, 6),
        "open_book_f1": round(open_f1, 6),
        "closed_book_evaluated": bool(has_closed),
        "closed_book_em": cb_em,
        "closed_book_f1": cb_f1,
        "delta_closed_book_em": d_cb_em,
        "delta_closed_book_f1": d_cb_f1,
        "per_hop": per_hop,
        "template_prefix_leak_rate": round(t1_m, 6),
    }
    if include_first_256 and n_m > 256:
        if all("orig_idx" in r for r in musique_records):
            f256 = [r for r in musique_records if int(r["orig_idx"]) < 256]
        else:
            f256 = list(musique_records[:256])
        if f256:
            out["first_256"] = _aggregate_musique_metrics(f256, include_first_256=False)
    if matched_row_ids is not None:
        m400 = [r for r in musique_records if str(r.get("row_id")) in matched_row_ids]
        if m400 and len(m400) < n_m:
            out["matched_400"] = _aggregate_musique_metrics(m400, include_first_256=False)
    elif include_first_256 and n_m > 400:
        if all("orig_idx" in r for r in musique_records):
            m400 = [r for r in musique_records if int(r["orig_idx"]) < 400]
        else:
            m400 = list(musique_records[:400])
        if m400:
            out["matched_400"] = _aggregate_musique_metrics(m400, include_first_256=False)
    return out


def _aggregate_longbench_qa_metrics(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Summarize LongBench multi-hop QA (`2wikimqa` / `hotpotqa`) EM/F1 + `yes_no` vs `extractive` stratification (`P1-13`)."""
    n_r = len(records)
    out: dict[str, Any] = {
        "n_total": n_r,
        "open_book_em": round(sum(float(r["em_open"]) for r in records) / n_r, 6),
        "open_book_f1": round(sum(float(r["f1_open"]) for r in records) / n_r, 6),
        "template_prefix_leak_rate": round(sum(int(r.get("template_leak", 0)) for r in records) / n_r, 6),
    }
    yn_recs = [r for r in records if normalize_squad_answer(str(r.get("gold", ""))) in ("yes", "no")]
    ext_recs = [r for r in records if normalize_squad_answer(str(r.get("gold", ""))) not in ("yes", "no")]
    if yn_recs:
        yn_fmt = sum(
            1
            for r in yn_recs
            if (normalize_squad_answer(str(r.get("pred_open", ""))).split(" ")[0] if normalize_squad_answer(str(r.get("pred_open", ""))) else "") in ("yes", "no")
        )
        out["yes_no"] = {
            "n_total": len(yn_recs),
            "open_book_em": round(sum(float(r["em_open"]) for r in yn_recs) / len(yn_recs), 6),
            "open_book_f1": round(sum(float(r["f1_open"]) for r in yn_recs) / len(yn_recs), 6),
            "yes_no_format_rate": round(yn_fmt / len(yn_recs), 6),
        }
    else:
        out["yes_no"] = {"n_total": 0, "open_book_em": None, "open_book_f1": None, "yes_no_format_rate": None}
    if ext_recs:
        out["extractive"] = {
            "n_total": len(ext_recs),
            "open_book_em": round(sum(float(r["em_open"]) for r in ext_recs) / len(ext_recs), 6),
            "open_book_f1": round(sum(float(r["f1_open"]) for r in ext_recs) / len(ext_recs), 6),
        }
    else:
        out["extractive"] = {"n_total": 0, "open_book_em": None, "open_book_f1": None}
    return out


def _aggregate_guardrail_records(guardrail_records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Summarize GSM8K + IFEval guardrail records."""
    gsm = [r for r in guardrail_records if r["benchmark"] == "gsm8k"]
    ife = [r for r in guardrail_records if r["benchmark"] == "ifeval"]
    g_out: dict[str, Any] = {}
    if gsm:
        n_g = len(gsm)
        g_acc = sum(int(r["correct"]) for r in gsm) / n_g
        g_t1 = sum(int(r["template_leak"]) for r in gsm) / n_g
        g_t2 = sum(int(r["gsm8k_short_no_reasoning_leak"]) for r in gsm) / n_g
        g_chars = sorted(int(r["pred_chars"]) for r in gsm)
        g_out["gsm8k"] = {
            "n_total": n_g,
            "acc": round(g_acc, 6),
            "template_prefix_leak_rate": round(g_t1, 6),
            "no_reasoning_short_answer_leak_rate": round(g_t2, 6),
            "median_response_chars": g_chars[n_g // 2],
        }
    if ife:
        n_i = len(ife)
        p_strict = sum(int(r["prompt_strict"]) for r in ife) / n_i
        p_loose = sum(int(r["prompt_loose"]) for r in ife) / n_i
        all_inst_s = [int(x) for r in ife for x in r["inst_strict_list"]]
        all_inst_l = [int(x) for r in ife for x in r["inst_loose_list"]]
        i_t1 = sum(int(r["template_leak"]) for r in ife) / n_i
        g_out["ifeval"] = {
            "n_total": n_i,
            "prompt_level_strict_acc": round(p_strict, 6),
            "inst_level_strict_acc": round(sum(all_inst_s) / max(1, len(all_inst_s)), 6),
            "prompt_level_loose_acc": round(p_loose, 6),
            "inst_level_loose_acc": round(sum(all_inst_l) / max(1, len(all_inst_l)), 6),
            "template_prefix_leak_rate": round(i_t1, 6),
        }
    return g_out


def _aggregate_secondary_budget_entry(sec_entry: dict[str, Any]) -> dict[str, Any]:
    """Summarize one secondary-budget evaluation dict (works for `vt_v2_id`, `vt_reg_k24_id`, and `musique_16k`)."""
    tkey = str(sec_entry.get("target_benchmark") or ("vt_reg_k24_id" if "vt_reg_k24_id" in sec_entry else "vt_v2_id"))
    sec_m: dict[str, Any] = {"budget": int(sec_entry["budget"]), "target_benchmark": tkey}
    agg_fn = _aggregate_musique_metrics if tkey == "musique_16k" else _aggregate_vt_metrics
    if sec_entry.get(tkey):
        sec_m[tkey] = agg_fn(sec_entry[tkey])
    if sec_entry.get(f"{tkey}_loop_off"):
        sec_m[f"{tkey}_loop_off"] = agg_fn(sec_entry[f"{tkey}_loop_off"])
        if tkey == "musique_16k" and sec_entry.get(tkey):
            f1_l, f1_t1, m_cids = _align_item_scores(
                sec_entry[tkey], sec_entry[f"{tkey}_loop_off"], "f1_open", cluster_key="cluster_id"
            )
            sec_m["delta_f1_loop_minus_t1"] = paired_cluster_bootstrap(f1_l, f1_t1, m_cids, n_resamples=4000, seed=52)
    if sec_entry.get(f"{tkey}_coverage"):
        sec_m[f"{tkey}_coverage"] = aggregate_m2_coverage_records(sec_entry[f"{tkey}_coverage"])
    if sec_entry.get(f"{tkey}_loop_off_coverage"):
        sec_m[f"{tkey}_loop_off_coverage"] = aggregate_m2_coverage_records(sec_entry[f"{tkey}_loop_off_coverage"])
    return sec_m


def aggregate_benchmark_metrics(
    vt_records: Sequence[dict[str, Any]],
    musique_records: Sequence[dict[str, Any]],
    guardrail_records: Sequence[dict[str, Any]],
    omega_summary: dict[str, Any] | None = None,
    vt_in_template_records: Sequence[dict[str, Any]] = (),
    *,
    vt_reg_k24_id_records: Sequence[dict[str, Any]] = (),
    vt_reg_k24_id_loop_off_records: Sequence[dict[str, Any]] = (),
    vt_loop_off_records: Sequence[dict[str, Any]] = (),
    vt_identity_records: Sequence[dict[str, Any]] = (),
    vt_v2_id_records: Sequence[dict[str, Any]] = (),
    vt_v2_id_loop_off_records: Sequence[dict[str, Any]] = (),
    vt_v2_ood_records: Sequence[dict[str, Any]] = (),
    vt_v2_ood_loop_off_records: Sequence[dict[str, Any]] = (),
    vt_reg_k24_id_coverage: Sequence[dict[str, Any]] = (),
    vt_reg_k24_id_loop_off_coverage: Sequence[dict[str, Any]] = (),
    vt_final_coverage: Sequence[dict[str, Any]] = (),
    vt_final_loop_off_coverage: Sequence[dict[str, Any]] = (),
    vt_final_identity_coverage: Sequence[dict[str, Any]] = (),
    vt_v2_id_coverage: Sequence[dict[str, Any]] = (),
    vt_v2_id_loop_off_coverage: Sequence[dict[str, Any]] = (),
    vt_v2_ood_coverage: Sequence[dict[str, Any]] = (),
    vt_v2_ood_loop_off_coverage: Sequence[dict[str, Any]] = (),
    musique_loop_off_records: Sequence[dict[str, Any]] = (),
    musique_identity_records: Sequence[dict[str, Any]] = (),
    musique_coverage: Sequence[dict[str, Any]] = (),
    musique_loop_off_coverage: Sequence[dict[str, Any]] = (),
    musique_identity_coverage: Sequence[dict[str, Any]] = (),
    musique_conditional_omega_records: Sequence[dict[str, Any]] = (),
    musique_cos_summary: dict[str, Any] | None = None,
    musique_omega_summary: dict[str, Any] | None = None,
    longbench_2wikimqa_records: Sequence[dict[str, Any]] = (),
    longbench_2wikimqa_loop_off_records: Sequence[dict[str, Any]] = (),
    longbench_2wikimqa_cos_summary: dict[str, Any] | None = None,
    longbench_hotpotqa_records: Sequence[dict[str, Any]] = (),
    longbench_hotpotqa_loop_off_records: Sequence[dict[str, Any]] = (),
    longbench_hotpotqa_cos_summary: dict[str, Any] | None = None,
    code_multihop_records: Sequence[dict[str, Any]] = (),
    code_multihop_loop_off_records: Sequence[dict[str, Any]] = (),
    code_multihop_coverage: Sequence[dict[str, Any]] = (),
    code_multihop_loop_off_coverage: Sequence[dict[str, Any]] = (),
    code_multihop_conditional_omega_records: Sequence[dict[str, Any]] = (),
    code_multihop_cos_summary: dict[str, Any] | None = None,
    conditional_omega_records: Sequence[dict[str, Any]] = (),
    cos_summary: dict[str, Any] | None = None,
    secondary_budget_data: dict[str, Any] | None = None,
    secondary_budgets_data: Sequence[dict[str, Any]] = (),
    guardrail_dense_records: Sequence[dict[str, Any]] = (),
    guardrail_sparse_records: Sequence[dict[str, Any]] = (),
    guardrail_loop_off_records: Sequence[dict[str, Any]] = (),
) -> dict[str, Any]:
    """Compute structured metrics dict from merged per-item prediction & v4.0 causal telemetry records."""
    metrics: dict[str, Any] = {}

    # 1a. VT-in-template (v4.0 secondary OOD diagnostic, k=2..8) & Probe 1A zero-leaf 4-regular torus (k=2..4)
    if vt_in_template_records:
        metrics["vt_in_template"] = _aggregate_vt_metrics(vt_in_template_records)
    if vt_reg_k24_id_records:
        metrics["vt_reg_k24_id"] = _aggregate_vt_metrics(vt_reg_k24_id_records)
    if vt_reg_k24_id_loop_off_records:
        metrics["vt_reg_k24_id_loop_off"] = _aggregate_vt_metrics(vt_reg_k24_id_loop_off_records)

    # 1b. VT-final (primary gate benchmark, k=2..8) + same-weights causal interventions
    if vt_records:
        metrics["vt_final"] = _aggregate_vt_metrics(vt_records)
    if vt_loop_off_records:
        metrics["vt_final_loop_off"] = _aggregate_vt_metrics(vt_loop_off_records)
        if vt_records:
            metrics["vt_final_delta_i_minus_iii_k58"] = round(
                float(metrics["vt_final"]["acc_k_5_to_8"]) - float(metrics["vt_final_loop_off"]["acc_k_5_to_8"]), 6
            )
    if vt_identity_records:
        metrics["vt_final_identity"] = _aggregate_vt_metrics(vt_identity_records)

    # 1c. Latin-Square VT-v2 ID & OOD (k=2..12) + same-weights loop-off
    if vt_v2_id_records:
        metrics["vt_v2_id"] = _aggregate_vt_metrics(vt_v2_id_records)
    if vt_v2_id_loop_off_records:
        metrics["vt_v2_id_loop_off"] = _aggregate_vt_metrics(vt_v2_id_loop_off_records)
    if vt_v2_ood_records:
        metrics["vt_v2_ood"] = _aggregate_vt_metrics(vt_v2_ood_records)
    if vt_v2_ood_loop_off_records:
        metrics["vt_v2_ood_loop_off"] = _aggregate_vt_metrics(vt_v2_ood_loop_off_records)

    # 1d. Gold-hop coverage & Gate v4.0 union-vs-identity coverage delta (strictly matched on common row_ids!)
    if vt_reg_k24_id_coverage:
        metrics["vt_reg_k24_id_coverage"] = aggregate_m2_coverage_records(vt_reg_k24_id_coverage)
    if vt_reg_k24_id_loop_off_coverage:
        metrics["vt_reg_k24_id_loop_off_coverage"] = aggregate_m2_coverage_records(vt_reg_k24_id_loop_off_coverage)
    if vt_final_coverage:
        metrics["vt_final_coverage"] = aggregate_m2_coverage_records(vt_final_coverage)
    if vt_final_loop_off_coverage:
        metrics["vt_final_loop_off_coverage"] = aggregate_m2_coverage_records(vt_final_loop_off_coverage)
    if vt_final_identity_coverage:
        metrics["vt_final_identity_coverage"] = aggregate_m2_coverage_records(vt_final_identity_coverage)
    if vt_v2_id_coverage:
        metrics["vt_v2_id_coverage"] = aggregate_m2_coverage_records(vt_v2_id_coverage)
    if vt_v2_id_loop_off_coverage:
        metrics["vt_v2_id_loop_off_coverage"] = aggregate_m2_coverage_records(vt_v2_id_loop_off_coverage)
    if vt_v2_ood_coverage:
        metrics["vt_v2_ood_coverage"] = aggregate_m2_coverage_records(vt_v2_ood_coverage)
    if vt_v2_ood_loop_off_coverage:
        metrics["vt_v2_ood_loop_off_coverage"] = aggregate_m2_coverage_records(vt_v2_ood_loop_off_coverage)

    # Top-level Gate v4.0 keys: cross-layer union + single-layer/late-layer coverage deltas (matched on common row_ids!)
    ref_ident_cov = vt_final_identity_coverage if vt_final_identity_coverage else vt_final_loop_off_coverage
    if vt_final_coverage and ref_ident_cov:
        u_map = {str(r["row_id"]): float(r["any_layer_union_all_hops"]) for r in vt_final_coverage}
        i_map = {str(r["row_id"]): float(r["any_layer_union_all_hops"]) for r in ref_ident_cov}
        u_sl = {str(r["row_id"]): _row_single_layer_coverage_vals(r) for r in vt_final_coverage}
        i_sl = {str(r["row_id"]): _row_single_layer_coverage_vals(r) for r in ref_ident_cov}
        common_rids = sorted(set(u_map) & set(i_map))
        if common_rids:
            u_mean = float(np.mean([u_map[rid] for rid in common_rids]))
            i_mean = float(np.mean([i_map[rid] for rid in common_rids]))
            metrics["union_gold_hop_coverage"] = round(u_mean, 6)
            metrics["identity_gold_hop_coverage"] = round(i_mean, 6)
            metrics["union_gold_hop_coverage_delta_vs_identity"] = round(u_mean - i_mean, 6)
            metrics["exists_single_layer_coverage_delta_vs_identity"] = round(
                float(np.mean([u_sl[rid][0] - i_sl[rid][0] for rid in common_rids])), 6
            )
            metrics["late_layer_exists_coverage_delta_vs_identity"] = round(
                float(np.mean([u_sl[rid][2] - i_sl[rid][2] for rid in common_rids])), 6
            )

    # Conditional-omega AUROC (Criterion 1 v4.0 — pooled + layer-stratified to avoid Simpson's Paradox)
    if conditional_omega_records:
        vt_fin_cond = [r for r in conditional_omega_records if r.get("benchmark") == "vt_final"]
        primary_cond = vt_fin_cond if vt_fin_cond else list(conditional_omega_records)
        auroc_res = compute_conditional_omega_auroc(primary_cond)
        metrics["conditional_omega_summary"] = auroc_res
        if auroc_res["available"]:
            metrics["conditional_omega_auroc"] = auroc_res["auroc"]
        if auroc_res.get("layer_stratified_mean_auroc") is not None:
            metrics["conditional_omega_layer_stratified_auroc"] = auroc_res["layer_stratified_mean_auroc"]

    if cos_summary and cos_summary.get("mean_cos_q1_q2") is not None:
        metrics["mean_cos_q1_q2"] = cos_summary["mean_cos_q1_q2"]
        metrics["query_shift_summary"] = cos_summary

    sec_entries: list[dict[str, Any]] = list(secondary_budgets_data)
    if not sec_entries and secondary_budget_data is not None:
        sec_entries = [secondary_budget_data]
    if sec_entries:
        sec_by_b: dict[str, dict[str, Any]] = {}
        first_sec_m: dict[str, Any] | None = None
        for sec_e in sec_entries:
            sec_m = _aggregate_secondary_budget_entry(sec_e)
            if first_sec_m is None:
                first_sec_m = sec_m
            sec_by_b[f"B{int(sec_e['budget'])}"] = sec_m
        assert first_sec_m is not None
        metrics["secondary_budget_eval"] = first_sec_m
        metrics["secondary_budgets_eval"] = sec_by_b

    # 2. MuSiQue-16K (reported strictly separately from k >= 3!) + Probe 1B same-weights loop-off/identity/CI
    matched_400_ids: set[str] | None = None
    if musique_identity_records:
        matched_400_ids = {str(r["row_id"]) for r in musique_identity_records}
    elif sec_entries and sec_entries[0].get("target_benchmark") == "musique_16k" and sec_entries[0].get("musique_16k"):
        matched_400_ids = {str(r["row_id"]) for r in sec_entries[0]["musique_16k"]}
    elif musique_records and len(musique_records) > 400:
        if all("orig_idx" in r for r in musique_records):
            matched_400_ids = {str(r["row_id"]) for r in musique_records if int(r["orig_idx"]) < 400}
        else:
            matched_400_ids = {str(r["row_id"]) for r in musique_records[:400]}

    if musique_records:
        metrics["musique_16k"] = _aggregate_musique_metrics(musique_records, matched_row_ids=matched_400_ids)
    if musique_loop_off_records:
        metrics["musique_16k_loop_off"] = _aggregate_musique_metrics(musique_loop_off_records, matched_row_ids=matched_400_ids)
        if musique_records:
            f1_l, f1_t1, m_cids = _align_item_scores(
                musique_records, musique_loop_off_records, "f1_open", cluster_key="cluster_id"
            )
            em_l, em_t1, _ = _align_item_scores(
                musique_records, musique_loop_off_records, "em_open", cluster_key="cluster_id"
            )
            metrics["musique_16k_delta_f1_loop_minus_t1"] = paired_cluster_bootstrap(
                f1_l, f1_t1, m_cids, n_resamples=4000, seed=42
            )
            metrics["musique_16k_delta_em_loop_minus_t1"] = paired_cluster_bootstrap(
                em_l, em_t1, m_cids, n_resamples=4000, seed=43
            )
    if musique_identity_records:
        metrics["musique_16k_identity"] = _aggregate_musique_metrics(musique_identity_records)
        if musique_records:
            f1_l, f1_id, m_cids = _align_item_scores(
                musique_records, musique_identity_records, "f1_open", cluster_key="cluster_id"
            )
            em_l, em_id, _ = _align_item_scores(
                musique_records, musique_identity_records, "em_open", cluster_key="cluster_id"
            )
            metrics["musique_16k_delta_f1_loop_minus_identity"] = paired_cluster_bootstrap(
                f1_l, f1_id, m_cids, n_resamples=4000, seed=44
            )
            metrics["musique_16k_delta_em_loop_minus_identity"] = paired_cluster_bootstrap(
                em_l, em_id, m_cids, n_resamples=4000, seed=45
            )
    if musique_coverage:
        metrics["musique_16k_coverage"] = aggregate_m2_coverage_records(musique_coverage, matched_row_ids=matched_400_ids)
    if musique_loop_off_coverage:
        metrics["musique_16k_loop_off_coverage"] = aggregate_m2_coverage_records(musique_loop_off_coverage, matched_row_ids=matched_400_ids)
    if musique_identity_coverage:
        metrics["musique_16k_identity_coverage"] = aggregate_m2_coverage_records(musique_identity_coverage)

    if musique_coverage and musique_identity_coverage:
        mu_all = {str(r["row_id"]): float(r["any_layer_union_all_hops"]) for r in musique_coverage}
        mi_all = {str(r["row_id"]): float(r["any_layer_union_all_hops"]) for r in musique_identity_coverage}
        mu_rec = {str(r["row_id"]): float(r["any_layer_union_hop_recall"]) for r in musique_coverage}
        mi_rec = {str(r["row_id"]): float(r["any_layer_union_hop_recall"]) for r in musique_identity_coverage}
        mu_sl = {str(r["row_id"]): _row_single_layer_coverage_vals(r) for r in musique_coverage}
        mi_sl = {str(r["row_id"]): _row_single_layer_coverage_vals(r) for r in musique_identity_coverage}
        common_m = sorted(set(mu_all) & set(mi_all))
        if common_m:
            metrics["musique_16k_union_coverage_delta_vs_identity"] = round(
                float(np.mean([mu_all[rid] - mi_all[rid] for rid in common_m])), 6
            )
            metrics["musique_16k_union_hop_recall_delta_vs_identity"] = round(
                float(np.mean([mu_rec[rid] - mi_rec[rid] for rid in common_m])), 6
            )
            metrics["musique_16k_exists_single_layer_coverage_delta_vs_identity"] = round(
                float(np.mean([mu_sl[rid][0] - mi_sl[rid][0] for rid in common_m])), 6
            )
            metrics["musique_16k_late_layer_exists_coverage_delta_vs_identity"] = round(
                float(np.mean([mu_sl[rid][2] - mi_sl[rid][2] for rid in common_m])), 6
            )
    if musique_coverage and musique_loop_off_coverage:
        mu_all = {str(r["row_id"]): float(r["any_layer_union_all_hops"]) for r in musique_coverage}
        ml_all = {str(r["row_id"]): float(r["any_layer_union_all_hops"]) for r in musique_loop_off_coverage}
        mu_rec = {str(r["row_id"]): float(r["any_layer_union_hop_recall"]) for r in musique_coverage}
        ml_rec = {str(r["row_id"]): float(r["any_layer_union_hop_recall"]) for r in musique_loop_off_coverage}
        mu_sl = {str(r["row_id"]): _row_single_layer_coverage_vals(r) for r in musique_coverage}
        ml_sl = {str(r["row_id"]): _row_single_layer_coverage_vals(r) for r in musique_loop_off_coverage}
        common_m = sorted(set(mu_all) & set(ml_all))
        if common_m:
            metrics["musique_16k_union_coverage_delta_vs_loop_off"] = round(
                float(np.mean([mu_all[rid] - ml_all[rid] for rid in common_m])), 6
            )
            metrics["musique_16k_union_hop_recall_delta_vs_loop_off"] = round(
                float(np.mean([mu_rec[rid] - ml_rec[rid] for rid in common_m])), 6
            )
            metrics["musique_16k_exists_single_layer_coverage_delta_vs_loop_off"] = round(
                float(np.mean([mu_sl[rid][0] - ml_sl[rid][0] for rid in common_m])), 6
            )
            metrics["musique_16k_late_layer_exists_coverage_delta_vs_loop_off"] = round(
                float(np.mean([mu_sl[rid][2] - ml_sl[rid][2] for rid in common_m])), 6
            )
    if musique_conditional_omega_records:
        m_auroc = compute_conditional_omega_auroc(musique_conditional_omega_records)
        metrics["musique_16k_conditional_omega_summary"] = m_auroc
        if m_auroc["available"]:
            metrics["musique_16k_conditional_omega_auroc"] = m_auroc["auroc"]
        if m_auroc.get("layer_stratified_mean_auroc") is not None:
            metrics["musique_16k_conditional_omega_layer_stratified_auroc"] = m_auroc["layer_stratified_mean_auroc"]
    if musique_cos_summary and musique_cos_summary.get("mean_cos_q1_q2") is not None:
        metrics["musique_16k_mean_cos_q1_q2"] = musique_cos_summary["mean_cos_q1_q2"]
        metrics["musique_16k_query_shift_summary"] = musique_cos_summary
    if musique_omega_summary and musique_omega_summary.get("layers"):
        metrics["musique_16k_omega_telemetry"] = musique_omega_summary
    if musique_records and musique_loop_off_records and musique_coverage and musique_loop_off_coverage:
        metrics["musique_16k_coverage_stratified"] = compute_coverage_stratified_metrics(
            musique_records,
            musique_loop_off_records,
            musique_coverage,
            musique_loop_off_coverage,
            score_key="f1_open",
            em_key="em_open",
        )
    if musique_records and musique_loop_off_records and len(musique_records) > 256:
        f256_n = [r for r in musique_records if int(r.get("orig_idx", 999999)) < 256]
        f256_lo = [r for r in musique_loop_off_records if int(r.get("orig_idx", 999999)) < 256]
        if f256_n and f256_lo:
            f1_l256, f1_t256, m_c256 = _align_item_scores(f256_n, f256_lo, "f1_open", cluster_key="cluster_id")
            metrics["musique_16k_delta_f1_loop_minus_t1_first256"] = paired_cluster_bootstrap(
                f1_l256, f1_t256, m_c256, n_resamples=4000, seed=46
            )

    # 2b. Zero-Shot OOD LongBench Multi-Hop QA (`2wikimqa` & `hotpotqa`)
    for lb_key, lb_recs, lb_lo_recs, lb_cos, bseed in (
        ("longbench_2wikimqa", longbench_2wikimqa_records, longbench_2wikimqa_loop_off_records, longbench_2wikimqa_cos_summary, 60),
        ("longbench_hotpotqa", longbench_hotpotqa_records, longbench_hotpotqa_loop_off_records, longbench_hotpotqa_cos_summary, 70),
    ):
        if lb_recs:
            metrics[lb_key] = _aggregate_longbench_qa_metrics(lb_recs)
        if lb_lo_recs:
            metrics[f"{lb_key}_loop_off"] = _aggregate_longbench_qa_metrics(lb_lo_recs)
            if lb_recs:
                f1_a, f1_b, cids = _align_item_scores(lb_recs, lb_lo_recs, "f1_open", cluster_key="cluster_id")
                em_a, em_b, _ = _align_item_scores(lb_recs, lb_lo_recs, "em_open", cluster_key="cluster_id")
                metrics[f"{lb_key}_delta_f1_loop_minus_t1"] = paired_cluster_bootstrap(f1_a, f1_b, cids, n_resamples=4000, seed=bseed)
                metrics[f"{lb_key}_delta_em_loop_minus_t1"] = paired_cluster_bootstrap(em_a, em_b, cids, n_resamples=4000, seed=bseed + 1)
        if lb_cos and lb_cos.get("mean_cos_q1_q2") is not None:
            metrics[f"{lb_key}_mean_cos_q1_q2"] = lb_cos["mean_cos_q1_q2"]
            metrics[f"{lb_key}_query_shift_summary"] = lb_cos

    # 2c. Held-Out Code Multi-Hop (`code_multihop_16k_200`)
    if code_multihop_records:
        cm = _aggregate_vt_metrics(code_multihop_records)
        if "f1_open" in code_multihop_records[0]:
            cm["open_book_f1"] = round(float(np.mean([float(r["f1_open"]) for r in code_multihop_records])), 6)
        metrics["code_multihop"] = cm
    if code_multihop_loop_off_records:
        cml = _aggregate_vt_metrics(code_multihop_loop_off_records)
        if "f1_open" in code_multihop_loop_off_records[0]:
            cml["open_book_f1"] = round(float(np.mean([float(r["f1_open"]) for r in code_multihop_loop_off_records])), 6)
        metrics["code_multihop_loop_off"] = cml
        if code_multihop_records:
            ac_a, ac_b, cids = _align_item_scores(code_multihop_records, code_multihop_loop_off_records, "correct", cluster_key="cluster_id")
            metrics["code_multihop_delta_acc_loop_minus_t1"] = paired_cluster_bootstrap(ac_a, ac_b, cids, n_resamples=4000, seed=80)
    if code_multihop_coverage:
        metrics["code_multihop_coverage"] = aggregate_m2_coverage_records(code_multihop_coverage)
    if code_multihop_loop_off_coverage:
        metrics["code_multihop_loop_off_coverage"] = aggregate_m2_coverage_records(code_multihop_loop_off_coverage)
    if code_multihop_coverage and code_multihop_loop_off_coverage:
        cu = {str(r["row_id"]): float(r["any_layer_union_all_hops"]) for r in code_multihop_coverage}
        cl = {str(r["row_id"]): float(r["any_layer_union_all_hops"]) for r in code_multihop_loop_off_coverage}
        common_c = sorted(set(cu) & set(cl))
        if common_c:
            metrics["code_multihop_union_coverage_delta_vs_loop_off"] = round(
                float(np.mean([cu[rid] - cl[rid] for rid in common_c])), 6
            )
    if code_multihop_records and code_multihop_loop_off_records and code_multihop_coverage and code_multihop_loop_off_coverage:
        metrics["code_multihop_coverage_stratified"] = compute_coverage_stratified_metrics(
            code_multihop_records,
            code_multihop_loop_off_records,
            code_multihop_coverage,
            code_multihop_loop_off_coverage,
            score_key="correct",
            em_key=None,
        )
    if code_multihop_conditional_omega_records:
        c_auroc = compute_conditional_omega_auroc(code_multihop_conditional_omega_records)
        metrics["code_multihop_conditional_omega_summary"] = c_auroc
        if c_auroc["available"]:
            metrics["code_multihop_conditional_omega_auroc"] = c_auroc["auroc"]
        if c_auroc.get("layer_stratified_mean_auroc") is not None:
            metrics["code_multihop_conditional_omega_layer_stratified_auroc"] = c_auroc["layer_stratified_mean_auroc"]
    if code_multihop_cos_summary and code_multihop_cos_summary.get("mean_cos_q1_q2") is not None:
        metrics["code_multihop_mean_cos_q1_q2"] = code_multihop_cos_summary["mean_cos_q1_q2"]
        metrics["code_multihop_query_shift_summary"] = code_multihop_cos_summary

    # 3. Guardrails (GSM8K + IFEval + Dual-Protocol Dense/Sparse + Dual-Type Leakage Audit)
    if guardrail_records:
        metrics["guardrails"] = _aggregate_guardrail_records(guardrail_records)
    if guardrail_dense_records:
        metrics["guardrails_dense"] = _aggregate_guardrail_records(guardrail_dense_records)
    if guardrail_sparse_records:
        metrics["guardrails_sparse"] = _aggregate_guardrail_records(guardrail_sparse_records)
    if guardrail_loop_off_records:
        metrics["guardrails_loop_off"] = _aggregate_guardrail_records(guardrail_loop_off_records)

    # Combined dual-type leakage summary across all evaluated items
    all_t1 = (
        [int(r["template_leak"]) for r in vt_in_template_records]
        + [int(r["template_leak"]) for r in vt_reg_k24_id_records]
        + [int(r["template_leak"]) for r in vt_records]
        + [int(r["template_leak"]) for r in vt_v2_id_records]
        + [int(r["template_leak"]) for r in vt_v2_ood_records]
        + [int(r["template_leak"]) for r in musique_records]
        + [int(r["template_leak"]) for r in longbench_2wikimqa_records]
        + [int(r["template_leak"]) for r in longbench_hotpotqa_records]
        + [int(r["template_leak"]) for r in code_multihop_records]
        + [int(r["template_leak"]) for r in guardrail_records]
    )
    gsm_t2 = [int(r["gsm8k_short_no_reasoning_leak"]) for r in guardrail_records if r["benchmark"] == "gsm8k"]
    metrics["leakage_audit"] = {
        "type1_template_prefix_leak_rate_overall": round(sum(all_t1) / len(all_t1), 6) if all_t1 else 0.0,
        "type2_gsm8k_no_reasoning_short_answer_leak_rate": round(sum(gsm_t2) / len(gsm_t2), 6) if gsm_t2 else 0.0,
    }

    if omega_summary is not None:
        metrics["omega_telemetry"] = omega_summary

    return metrics


# ==============================================================================
# Paired Cluster Bootstrap (`4,000` resamples) & Gate P2-0 Decision Evaluator
# ==============================================================================


def paired_cluster_bootstrap(
    scores_a: Sequence[float] | np.ndarray,
    scores_b: Sequence[float] | np.ndarray,
    cluster_ids: Sequence[Any] | None = None,
    *,
    n_resamples: int = 4000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, float | int]:
    """Paired cluster bootstrap for `Delta = mean(A) - mean(B)` over `n_resamples=4000` draws.

    Returns mean_a, mean_b, delta, se, CI `[alpha/2, 1-alpha/2]`, `mde_80 = 2.8 * se`,
    and two-sided / one-sided (`A > B`) bootstrap p-values.
    """
    arr_a = np.asarray(scores_a, dtype=np.float64)
    arr_b = np.asarray(scores_b, dtype=np.float64)
    if arr_a.shape != arr_b.shape or arr_a.ndim != 1 or arr_a.size == 0:
        raise ValueError(f"scores_a {arr_a.shape} and scores_b {arr_b.shape} must be non-empty 1D arrays of equal length")

    n_items = int(arr_a.size)
    diff = arr_a - arr_b
    mean_a = float(arr_a.mean())
    mean_b = float(arr_b.mean())
    obs_delta = float(diff.mean())

    # Aggregate into cluster sums & sizes so variable-size clusters preserve exact ratio-of-means
    if cluster_ids is None:
        c_sums = diff
        c_sizes = np.ones(n_items, dtype=np.float64)
    else:
        if len(cluster_ids) != n_items:
            raise ValueError(f"cluster_ids length ({len(cluster_ids)}) != scores length ({n_items})")
        c_map: dict[Any, list[int]] = collections.defaultdict(list)
        for idx, cid in enumerate(cluster_ids):
            c_map[cid].append(idx)
        c_sums = np.array([diff[idxs].sum() for idxs in c_map.values()], dtype=np.float64)
        c_sizes = np.array([len(idxs) for idxs in c_map.values()], dtype=np.float64)

    n_clusters = int(c_sums.size)
    rng = np.random.default_rng(seed)

    # Vectorized chunked bootstrap to avoid huge memory allocations if n_clusters is large
    boot_deltas = np.empty(n_resamples, dtype=np.float64)
    batch = 500
    for start in range(0, n_resamples, batch):
        cur = min(batch, n_resamples - start)
        draw = rng.integers(0, n_clusters, size=(cur, n_clusters))
        num = c_sums[draw].sum(axis=1)
        den = c_sizes[draw].sum(axis=1)
        boot_deltas[start : start + cur] = num / den

    se = float(boot_deltas.std(ddof=1)) if n_resamples > 1 else 0.0
    ci_low = float(np.quantile(boot_deltas, alpha / 2.0))
    ci_high = float(np.quantile(boot_deltas, 1.0 - alpha / 2.0))
    # Centered bootstrap null distribution for two-sided p-value + one-sided P(boot <= 0)
    p_one_sided_gt = float((boot_deltas <= 0.0).mean())
    centered = np.abs(boot_deltas - obs_delta)
    p_two_sided = float((centered >= abs(obs_delta)).mean())
    mde_80 = 2.8 * se

    return {
        "n_items": n_items,
        "n_clusters": n_clusters,
        "n_resamples": n_resamples,
        "mean_a": round(mean_a, 6),
        "mean_b": round(mean_b, 6),
        "delta": round(obs_delta, 6),
        "se": round(se, 6),
        "ci_low": round(ci_low, 6),
        "ci_high": round(ci_high, 6),
        "mde_80": round(mde_80, 6),
        "p_value_one_sided_gt": round(p_one_sided_gt, 6),
        "p_value_two_sided": round(p_two_sided, 6),
    }


def _align_item_scores(
    preds_a: Sequence[dict[str, Any]],
    preds_b: Sequence[dict[str, Any]],
    score_key: str,
    *,
    filter_fn: Callable[[dict[str, Any]], bool] | None = None,
    cluster_key: str = "cluster_id",
) -> tuple[list[float], list[float], list[str]]:
    map_a = {r["row_id"]: r for r in preds_a if (filter_fn is None or filter_fn(r))}
    map_b = {r["row_id"]: r for r in preds_b if (filter_fn is None or filter_fn(r))}
    common_ids = sorted(set(map_a) & set(map_b))
    if not common_ids:
        raise ValueError(f"No overlapping row_ids between arm predictions for score_key={score_key}")
    sa = [float(map_a[rid][score_key]) for rid in common_ids]
    sb = [float(map_b[rid][score_key]) for rid in common_ids]
    cids = [str(map_a[rid].get(cluster_key) or map_a[rid].get("musique_dev_id") or rid) for rid in common_ids]
    return sa, sb, cids


def _parse_omega_layers_dict(tel: dict[str, Any]) -> dict[str, float]:
    """Parse per-layer `mean_1_minus_omega` from either `omega_telemetry.layers` or `telemetry.per_layer`."""
    per_layer: dict[str, float] = {}
    if not isinstance(tel, dict):
        return per_layer
    src = tel.get("layers") or tel.get("per_layer") or tel.get("layer_mean_1_minus_omega") or {}
    if not src and isinstance(tel.get("omega_telemetry"), dict):
        src = tel["omega_telemetry"].get("layers") or {}
    if not src and isinstance(tel.get("telemetry"), dict):
        src = tel["telemetry"].get("per_layer") or {}
    if isinstance(src, dict):
        for k, v in src.items():
            clean_k = str(k).lstrip("Ll")
            if isinstance(v, dict) and "mean_1_minus_omega" in v:
                per_layer[clean_k] = float(v["mean_1_minus_omega"])
            elif isinstance(v, (int, float)):
                per_layer[clean_k] = float(v)
    return per_layer


def _count_active_omega_layers(
    arm_entry: dict[str, Any],
    threshold: float = 0.15,
    *,
    require_train_telemetry: bool = False,
) -> tuple[int, dict[str, float], str, str | None]:
    """Extract count of global layers with `mean(1 - omega) >= threshold` and its exact provenance."""
    train_tel = arm_entry.get("train_omega_telemetry") or {}
    eval_tel = arm_entry.get("metrics", {}).get("omega_telemetry") or {}
    train_metrics_exists = bool(arm_entry.get("train_metrics_file_exists", False))

    train_layers = _parse_omega_layers_dict(train_tel)
    if train_layers:
        active = sum(1 for val in train_layers.values() if val >= threshold)
        return active, train_layers, "train_step_exact", None

    if require_train_telemetry:
        raise ValueError(
            f"Missing exact-step training omega telemetry for arm={arm_entry.get('arm')} "
            f"seed={arm_entry.get('seed')} step={arm_entry.get('step')}"
        )

    warning: str | None = None
    if train_metrics_exists:
        warning = (
            f"Exact step={arm_entry.get('step')} training omega telemetry not found in metrics.jsonl; "
            "falling back to eval_vt omega telemetry"
        )
    eval_layers = _parse_omega_layers_dict(eval_tel)
    if eval_layers:
        active = sum(1 for val in eval_layers.values() if val >= threshold)
        return active, eval_layers, "eval_vt", warning
    return 0, {}, "missing", warning or "No omega telemetry found in train or eval records"


def evaluate_gate_p20_decision(
    arm_runs: dict[str, list[dict[str, Any]]],
    *,
    n_resamples: int = 4000,
    seed: int = 0,
    pairwise_min_delta: float = 0.042,
    combined_min_delta: float = 0.080,
    min_active_layers: int = 2,
    omega_threshold: float = 0.15,
    require_train_omega_telemetry: bool = False,
) -> dict[str, Any]:
    """Evaluate exact `Gate P2-0` pass/fail criteria & MDE-gated component lock decisions."""
    p20a_runs = sorted(arm_runs.get("P2-0a", []), key=lambda x: int(x.get("seed", 0)))
    p20d_runs = sorted(arm_runs.get("P2-0d", []), key=lambda x: int(x.get("seed", 0)))

    # --- Criterion 1: >= 2 global layers with mean(1 - omega) >= 0.15 on P2-0a ---
    omega_checks: list[dict[str, Any]] = []
    for run in p20a_runs:
        active_cnt, layer_map, source, warn = _count_active_omega_layers(
            run, threshold=omega_threshold, require_train_telemetry=require_train_omega_telemetry
        )
        entry: dict[str, Any] = {
            "seed": int(run.get("seed", 0)),
            "active_layers_ge_015": active_cnt,
            "passes": active_cnt >= min_active_layers,
            "source": source,
            "layer_mean_1_minus_omega": layer_map,
        }
        if warn:
            entry["warning"] = warn
        omega_checks.append(entry)
    crit1_pass = bool(omega_checks) and all(c["passes"] for c in omega_checks)

    # --- Criterion 2: Pre-registered PRIMARY mechanism-isolation gate (`vt_in_template`, k >= 3)
    #                  AND CROSS-TEMPLATE generalization gate (`vt_final`, k >= 3) ---
    def _eval_vt_gate_table(preds_key: str, metric_key: str, seed_off: int) -> dict[str, Any]:
        avail_a = [r for r in p20a_runs if r.get(preds_key)]
        avail_d = [r for r in p20d_runs if r.get(preds_key)]
        if not avail_a or not avail_d:
            return {
                "available": False,
                "passes": False,
                "rule": f"All 2x2 pairs Delta >= +{pairwise_min_delta*100:.1f} pp AND combined Delta >= +{combined_min_delta*100:.1f} pp",
                "p20a_mean_k_ge_3": 0.0,
                "p20d_mean_k_ge_3": 0.0,
                "combined_delta_k_ge_3": 0.0,
                "all_2x2_pairs_pass": False,
                "all_present_pairs_pass": False,
                "pairwise_2x2_table": [],
                "seed_averaged_bootstrap": {},
            }
        pw_table: list[dict[str, Any]] = []
        for ra in avail_a:
            for rd in avail_d:
                sa, sd, cids = _align_item_scores(
                    ra[preds_key],
                    rd[preds_key],
                    "correct",
                    filter_fn=lambda r: int(r["hops"]) >= 3,
                    cluster_key="cluster_id",
                )
                boot = paired_cluster_bootstrap(sa, sd, cids, n_resamples=n_resamples, seed=seed + seed_off)
                pw_table.append(
                    {
                        "seed_a": int(ra.get("seed", 0)),
                        "seed_d": int(rd.get("seed", 0)),
                        "passes_min_4_2_pp": float(boot["delta"]) >= pairwise_min_delta,
                        **boot,
                    }
                )

        def _k3_acc(run_dict: dict[str, Any]) -> float:
            if metric_key in run_dict.get("metrics", {}) and "acc_k_ge_3" in run_dict["metrics"][metric_key]:
                return float(run_dict["metrics"][metric_key]["acc_k_ge_3"])
            vals = [int(x["correct"]) for x in run_dict[preds_key] if int(x["hops"]) >= 3]
            return float(np.mean(vals)) if vals else 0.0

        mean_a = float(np.mean([_k3_acc(r) for r in avail_a]))
        mean_d = float(np.mean([_k3_acc(r) for r in avail_d]))
        comb_delta = mean_a - mean_d

        maps_a = [{x["row_id"]: int(x["correct"]) for x in run[preds_key] if int(x["hops"]) >= 3} for run in avail_a]
        maps_d = [{x["row_id"]: int(x["correct"]) for x in run[preds_key] if int(x["hops"]) >= 3} for run in avail_d]
        ids_common = sorted(set.intersection(*(set(m) for m in maps_a + maps_d)))
        if ids_common:
            avg_a = [float(np.mean([m[rid] for m in maps_a])) for rid in ids_common]
            avg_d = [float(np.mean([m[rid] for m in maps_d])) for rid in ids_common]
            cid_map = {r["row_id"]: str(r.get("cluster_id", r["row_id"])) for r in avail_a[0][preds_key]}
            pooled_b: dict[str, Any] = paired_cluster_bootstrap(
                avg_a, avg_d, [cid_map[rid] for rid in ids_common], n_resamples=n_resamples, seed=seed + seed_off + 1
            )
        else:
            pooled_b = {}
        all_2x2 = len(pw_table) >= 4 and all(p["passes_min_4_2_pp"] for p in pw_table)
        all_pres = bool(pw_table) and all(p["passes_min_4_2_pp"] for p in pw_table)
        return {
            "available": True,
            "passes": all_2x2 and (comb_delta >= combined_min_delta),
            "rule": f"All 2x2 pairs Delta >= +{pairwise_min_delta*100:.1f} pp AND combined Delta >= +{combined_min_delta*100:.1f} pp",
            "p20a_mean_k_ge_3": round(mean_a, 6),
            "p20d_mean_k_ge_3": round(mean_d, 6),
            "combined_delta_k_ge_3": round(comb_delta, 6),
            "all_2x2_pairs_pass": all_2x2,
            "all_present_pairs_pass": all_pres,
            "pairwise_2x2_table": pw_table,
            "seed_averaged_bootstrap": pooled_b,
        }

    vt_in_tpl_gate = _eval_vt_gate_table("vt_in_template_preds", "vt_in_template", seed_off=0)
    vt_final_gate = _eval_vt_gate_table("vt_preds", "vt_final", seed_off=100)

    # Pre-registered primary gate: `vt_in_template` (mechanism isolation) when available, else `vt_final`
    if vt_in_tpl_gate["available"]:
        primary_gate_bench = "vt_in_template"
        primary_preds_key = "vt_in_template_preds"
        primary_crit2 = vt_in_tpl_gate
    else:
        primary_gate_bench = "vt_final"
        primary_preds_key = "vt_preds"
        primary_crit2 = vt_final_gate
    crit2_pass = bool(primary_crit2["passes"])

    # Separate MuSiQue-16K net gain report (NEVER mixed into k >= 3!)
    musique_report: dict[str, Any] = {}
    if p20a_runs and p20d_runs and p20a_runs[0].get("musique_preds") and p20d_runs[0].get("musique_preds"):
        f1_a, f1_d, m_cids = _align_item_scores(
            p20a_runs[0]["musique_preds"], p20d_runs[0]["musique_preds"], "f1_open", cluster_key="musique_dev_id"
        )
        em_a, em_d, _ = _align_item_scores(
            p20a_runs[0]["musique_preds"], p20d_runs[0]["musique_preds"], "em_open", cluster_key="musique_dev_id"
        )
        musique_report = {
            "f1_bootstrap_seed0": paired_cluster_bootstrap(f1_a, f1_d, m_cids, n_resamples=n_resamples, seed=seed + 2),
            "em_bootstrap_seed0": paired_cluster_bootstrap(em_a, em_d, m_cids, n_resamples=n_resamples, seed=seed + 3),
            "p20a_mean_open_f1": round(
                float(np.mean([float(r["metrics"]["musique_16k"]["open_book_f1"]) for r in p20a_runs if "musique_16k" in r["metrics"]])),
                6,
            ),
            "p20d_mean_open_f1": round(
                float(np.mean([float(r["metrics"]["musique_16k"]["open_book_f1"]) for r in p20d_runs if "musique_16k" in r["metrics"]])),
                6,
            ),
            "p20a_mean_delta_closed_book_f1": round(
                float(
                    np.mean(
                        [
                            float(r["metrics"]["musique_16k"]["delta_closed_book_f1"])
                            for r in p20a_runs
                            if "musique_16k" in r["metrics"]
                        ]
                    )
                ),
                6,
            ),
        }

    # --- Criterion 3: MDE-Gated Single-Variable Component Lock Table ---
    def _compare_vs_p20a(
        other_arm: str,
        default_choice: str,
        upgrade_choice: str,
        offset: int,
        *,
        equal_param_control: bool = False,
    ) -> dict[str, Any]:
        other_runs = arm_runs.get(other_arm, [])
        if not p20a_runs or not other_runs:
            return {"status": "missing", "selected": "pending"}
        other_r = other_runs[0]
        match_a = next((r for r in p20a_runs if int(r.get("seed", -1)) == int(other_r.get("seed", -2))), p20a_runs[0])
        cmp_key = primary_preds_key if (match_a.get(primary_preds_key) and other_r.get(primary_preds_key)) else "vt_preds"
        if not match_a.get(cmp_key) or not other_r.get(cmp_key):
            return {"status": "missing", "selected": "pending"}
        sa, so, cids = _align_item_scores(
            match_a[cmp_key],
            other_r[cmp_key],
            "correct",
            filter_fn=lambda r: int(r["hops"]) >= 3,
            cluster_key="cluster_id",
        )
        boot = paired_cluster_bootstrap(sa, so, cids, n_resamples=n_resamples, seed=seed + offset)
        delta = float(boot["delta"])
        mde = float(boot["mde_80"])
        if equal_param_control:
            other_beats_main = (-delta) >= mde and (-delta) > 0.0
            selected = default_choice if other_beats_main else upgrade_choice
            reason = (
                f"Equal-param mechanism control ({other_arm}) leads main arm by {-delta:+.4f} >= MDE {mde:.4f} -> select {default_choice}"
                if other_beats_main
                else f"Equal-param mechanism control: main arm delta {delta:+.4f} vs MDE {mde:.4f} -> retain {upgrade_choice}"
            )
        else:
            adopt_higher = delta >= mde and delta > 0.0
            selected = upgrade_choice if adopt_higher else default_choice
            reason = (
                f"P2-0a leads by {delta:+.4f} >= MDE {mde:.4f} -> adopt {upgrade_choice}"
                if adopt_higher
                else f"P2-0a lead {delta:+.4f} < MDE {mde:.4f} -> lock lower-param {default_choice}"
            )
        out_rec: dict[str, Any] = {
            "status": "evaluated",
            "benchmark_used": "vt_in_template" if cmp_key == "vt_in_template_preds" else "vt_final",
            "equal_param_control": equal_param_control,
            "seed_compared": int(other_r.get("seed", 0)),
            "delta_p20a_minus_other": delta,
            "mde_80": mde,
            "selected": selected,
            "reason": reason,
            "bootstrap": boot,
        }
        if cmp_key != "vt_preds" and match_a.get("vt_preds") and other_r.get("vt_preds"):
            sa_ct, so_ct, cids_ct = _align_item_scores(
                match_a["vt_preds"],
                other_r["vt_preds"],
                "correct",
                filter_fn=lambda r: int(r["hops"]) >= 3,
                cluster_key="cluster_id",
            )
            out_rec["cross_template_vt_final_bootstrap"] = paired_cluster_bootstrap(
                sa_ct, so_ct, cids_ct, n_resamples=n_resamples, seed=seed + offset + 5
            )
        return out_rec

    component_locks = {
        "bridge_input_M4_vs_M5": _compare_vs_p20a("P2-0b", "M5_headonly (+8.39M)", "M4 (+11.01M)", offset=10),
        "bridge_output_FreeBq_vs_FoldedR": _compare_vs_p20a("P2-0c", "Folded-R (+9.44M)", "Free B_q (+11.01M)", offset=20),
        "merge_ProgLSE_vs_FlatLSE": _compare_vs_p20a(
            "P2-0f", "Flat-LSE", "Progressive-LSE", offset=30, equal_param_control=True
        ),
        "backbone_lr_2p5e6_vs_1e5": _compare_vs_p20a(
            "P2-0g", "backbone_lr=2.5e-6", "backbone_lr=2.5e-6 (check P2-0g)", offset=40, equal_param_control=True
        ),
    }

    # Special logic for P2-0g (higher LR 1e-5): only switch to 1e-5 if P2-0g beats P2-0a by >= MDE without guardrail drop
    if component_locks["backbone_lr_2p5e6_vs_1e5"]["status"] == "evaluated":
        lr_cmp = component_locks["backbone_lr_2p5e6_vs_1e5"]
        delta_g_minus_a = -float(lr_cmp["delta_p20a_minus_other"])
        mde = float(lr_cmp["mde_80"])
        p20g_r = arm_runs["P2-0g"][0]
        p20a_r = next((r for r in p20a_runs if int(r.get("seed", -1)) == int(p20g_r.get("seed", -2))), p20a_runs[0])
        g_gsm = p20g_r["metrics"].get("guardrails", {}).get("gsm8k", {}).get("acc", 0.0)
        a_gsm = p20a_r["metrics"].get("guardrails", {}).get("gsm8k", {}).get("acc", 0.0)
        g_if = p20g_r["metrics"].get("guardrails", {}).get("ifeval", {}).get("prompt_level_strict_acc", 0.0)
        a_if = p20a_r["metrics"].get("guardrails", {}).get("ifeval", {}).get("prompt_level_strict_acc", 0.0)
        guardrail_ok = (g_gsm >= a_gsm - 0.025) and (g_if >= a_if - 0.025)
        if delta_g_minus_a >= mde and delta_g_minus_a > 0.0 and guardrail_ok:
            lr_cmp["selected"] = "backbone_lr=1.0e-5"
            lr_cmp["reason"] = f"P2-0g leads by {delta_g_minus_a:+.4f} >= MDE {mde:.4f} with guardrails intact"
        else:
            lr_cmp["selected"] = "backbone_lr=2.5e-6"
            lr_cmp["reason"] = (
                f"P2-0g gain {delta_g_minus_a:+.4f} vs MDE {mde:.4f}, guardrail_ok={guardrail_ok} -> lock 2.5e-6"
            )

    have_full_2x2 = len(p20a_runs) >= 2 and len(p20d_runs) >= 2
    have_full_2x2_primary = len(primary_crit2["pairwise_2x2_table"]) >= 4
    have_full_2x2_cross = len(vt_final_gate["pairwise_2x2_table"]) >= 4
    if not p20a_runs or not p20d_runs or not primary_crit2["available"]:
        verdict = "INCOMPLETE"
    elif crit1_pass and crit2_pass:
        verdict = "PASS"
    elif not have_full_2x2_primary:
        verdict = "INCOMPLETE"
    else:
        verdict = "FAIL"

    return {
        "verdict": verdict,
        "primary_gate_benchmark": primary_gate_bench,
        "cross_template_verdict": (
            "PASS"
            if (crit1_pass and vt_final_gate["passes"])
            else ("INCOMPLETE" if (not have_full_2x2_cross or not vt_final_gate["available"]) else "FAIL")
        ),
        "have_full_2x2_seeds": have_full_2x2,
        "criterion_1_round2_activation": {
            "passes": crit1_pass,
            "rule": f">= {min_active_layers} global layers with mean(1 - omega) >= {omega_threshold}",
            "per_seed": omega_checks,
        },
        "criterion_2_primary_mechanism_gate": primary_crit2,
        "criterion_2_vt_in_template_k_ge_3": vt_in_tpl_gate,
        "criterion_2_vt_final_k_ge_3": vt_final_gate,
        "musique_16k_separate_report": musique_report,
        "criterion_3_component_locks": component_locks,
    }


# ==============================================================================
# Multi-GPU Orchestration + CLI Entrypoint
# ==============================================================================


def _write_jsonl(path: Path, records: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def run_multi_gpu_eval(args: argparse.Namespace) -> dict[str, Any]:
    """Fan out sharded eval workers across validated GPUs `{3,4,5,6,7}`, then merge & write outputs."""
    t0 = time.monotonic()
    gpus = parse_and_validate_gpus(args.gpus)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shards_dir = out_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    num_shards = len(gpus)
    procs: list[tuple[int, subprocess.Popen[bytes], Path]] = []
    for shard_idx, gpu_id in enumerate(gpus):
        shard_out = shards_dir / f"shard_{shard_idx}_of_{num_shards}.json"
        cmd = [
            PY_BIN,
            str(Path(__file__).resolve()),
            "--checkpoint", str(args.checkpoint),
            "--data_dir", str(args.data_dir),
            "--out_dir", str(out_dir),
            "--benchmarks", str(args.benchmarks),
            "--tail_window", str(args.tail_window),
            "--prefill_chunk_size", str(args.prefill_chunk_size),
            "--long_batch_size", str(args.long_batch_size),
            "--short_batch_size", str(args.short_batch_size),
            "--vt_max_new_tokens", str(args.vt_max_new_tokens),
            "--musique_max_new_tokens", str(args.musique_max_new_tokens),
            "--gsm8k_max_new_tokens", str(args.gsm8k_max_new_tokens),
            "--ifeval_max_new_tokens", str(args.ifeval_max_new_tokens),
            "--seed", str(args.seed),
            "--base_model_id", str(args.base_model_id),
            "--eval_suite", str(args.eval_suite),
            "--identity_max_items", str(args.identity_max_items),
            "--shard_idx", str(shard_idx),
            "--num_shards", str(num_shards),
            "--shard_out", str(shard_out),
        ]
        if args.eval_budget is not None:
            cmd.extend(["--eval_budget", str(args.eval_budget)])
        if args.secondary_budget is not None:
            cmd.extend(["--secondary_budget", str(args.secondary_budget)])
        if args.guardrails_file is not None:
            cmd.extend(["--guardrails_file", str(args.guardrails_file)])
        if getattr(args, "vt_reg_file", None):
            cmd.extend(["--vt_reg_file", str(args.vt_reg_file)])
        if args.max_items is not None:
            cmd.extend(["--max_items", str(args.max_items)])
        if args.skip_closed_book:
            cmd.append("--skip_closed_book")
        if args.no_strict_sha:
            cmd.append("--no_strict_sha")
        if args.no_tf32:
            cmd.append("--no_tf32")
        if args.override_loop_config_json:
            cmd.extend(["--override_loop_config_json", str(args.override_loop_config_json)])

        env = os.environ.copy()
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        log_path = shards_dir / f"shard_{shard_idx}_gpu{gpu_id}.log"
        log_f = log_path.open("wb")
        proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
        procs.append((gpu_id, proc, shard_out))
        log_f.close()

    failed: list[tuple[int, int]] = []
    for gpu_id, proc, _ in procs:
        rc = proc.wait()
        if rc != 0:
            failed.append((gpu_id, rc))
    if failed:
        raise RuntimeError(f"Eval shard workers failed on GPUs: {failed}. Inspect logs in {shards_dir}")

    shard_datas = [json.loads(shard_out.read_text(encoding="utf-8")) for _, _, shard_out in procs]
    summary = _merge_and_write_eval_outputs(
        shard_datas=shard_datas,
        out_dir=out_dir,
        args=args,
        wall_time_sec=time.monotonic() - t0,
        gpus=gpus,
    )
    print(f"[eval_p20_pilot] Done in {summary['wall_time_sec']:.1f}s -> {out_dir / 'summary.json'}")
    return summary


def _merge_and_write_eval_outputs(
    *,
    shard_datas: Sequence[dict[str, Any]],
    out_dir: Path,
    args: argparse.Namespace,
    wall_time_sec: float,
    gpus: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Merge 1 or N shard dicts, persist all prediction/telemetry JSONLs, and write `summary.json` + `metrics.jsonl`."""
    def _collect_sorted(key: str, sort_fn: Callable[[dict[str, Any]], Any] = lambda r: r["row_id"]) -> list[dict[str, Any]]:
        merged = [rec for sd in shard_datas for rec in sd.get(key, [])]
        merged.sort(key=sort_fn)
        return merged

    vt_in_all = _collect_sorted("vt_in_template")
    vt_reg_all = _collect_sorted("vt_reg_k24_id")
    vt_reg_lo_all = _collect_sorted("vt_reg_k24_id_loop_off")
    vt_all = _collect_sorted("vt_final")
    vt_lo_all = _collect_sorted("vt_final_loop_off")
    vt_id_all = _collect_sorted("vt_final_identity")
    v2_id_all = _collect_sorted("vt_v2_id")
    v2_id_lo_all = _collect_sorted("vt_v2_id_loop_off")
    v2_ood_all = _collect_sorted("vt_v2_ood")
    v2_ood_lo_all = _collect_sorted("vt_v2_ood_loop_off")
    mus_all = _collect_sorted("musique")
    mus_lo_all = _collect_sorted("musique_loop_off")
    mus_id_all = _collect_sorted("musique_identity")
    lb_2wiki_all = _collect_sorted("longbench_2wikimqa")
    lb_2wiki_lo_all = _collect_sorted("longbench_2wikimqa_loop_off")
    lb_hotpot_all = _collect_sorted("longbench_hotpotqa")
    lb_hotpot_lo_all = _collect_sorted("longbench_hotpotqa_loop_off")
    code_all = _collect_sorted("code_multihop")
    code_lo_all = _collect_sorted("code_multihop_loop_off")
    guard_all = _collect_sorted("guardrails")
    guard_dense_all = _collect_sorted("guardrails_dense")
    guard_sparse_all = _collect_sorted("guardrails_sparse")
    guard_lo_all = _collect_sorted("guardrails_loop_off")

    vt_reg_cov = _collect_sorted("vt_reg_k24_id_coverage")
    vt_reg_lo_cov = _collect_sorted("vt_reg_k24_id_loop_off_coverage")
    vt_fin_cov = _collect_sorted("vt_final_coverage")
    vt_lo_cov = _collect_sorted("vt_final_loop_off_coverage")
    vt_ident_cov = _collect_sorted("vt_final_identity_coverage")
    v2_id_cov = _collect_sorted("vt_v2_id_coverage")
    v2_id_lo_cov = _collect_sorted("vt_v2_id_loop_off_coverage")
    v2_ood_cov = _collect_sorted("vt_v2_ood_coverage")
    v2_ood_lo_cov = _collect_sorted("vt_v2_ood_loop_off_coverage")
    mus_cov = _collect_sorted("musique_coverage")
    mus_lo_cov = _collect_sorted("musique_loop_off_coverage")
    mus_id_cov = _collect_sorted("musique_identity_coverage")
    code_cov = _collect_sorted("code_multihop_coverage")
    code_lo_cov = _collect_sorted("code_multihop_loop_off_coverage")
    code_cond_omega_all = _collect_sorted(
        "code_multihop_conditional_omega_records",
        sort_fn=lambda r: (str(r["row_id"]), int(r.get("layer_idx", 0))),
    )
    mus_cond_omega_all = _collect_sorted(
        "musique_conditional_omega_records",
        sort_fn=lambda r: (str(r["row_id"]), int(r.get("layer_idx", 0))),
    )
    cond_omega_all = _collect_sorted(
        "conditional_omega_records",
        sort_fn=lambda r: (str(r.get("benchmark", "")), str(r["row_id"]), int(r.get("layer_idx", 0))),
    )
    omega_shards = [sd["omega_telemetry"] for sd in shard_datas if sd.get("omega_telemetry")]
    mus_omega_shards = [sd["musique_omega_telemetry"] for sd in shard_datas if sd.get("musique_omega_telemetry")]
    cos_shards = [sd["cos_stats"] for sd in shard_datas if sd.get("cos_stats")]
    mus_cos_shards = [sd["musique_cos_stats"] for sd in shard_datas if sd.get("musique_cos_stats")]
    lb_2wiki_cos_shards = [sd["longbench_2wikimqa_cos_stats"] for sd in shard_datas if sd.get("longbench_2wikimqa_cos_stats")]
    lb_hotpot_cos_shards = [sd["longbench_hotpotqa_cos_stats"] for sd in shard_datas if sd.get("longbench_hotpotqa_cos_stats")]
    code_cos_shards = [sd["code_multihop_cos_stats"] for sd in shard_datas if sd.get("code_multihop_cos_stats")]
    geom: dict[str, Any] = next((sd["loop_geometry"] for sd in shard_datas if sd.get("loop_geometry")), {})

    sec_merged_list: list[dict[str, Any]] = []
    sec_by_budget: dict[int, list[dict[str, Any]]] = {}
    sec_budget_order: list[int] = []
    for sd in shard_datas:
        entries = sd.get("secondary_budgets") or ([sd["secondary_budget"]] if sd.get("secondary_budget") else [])
        for entry in entries:
            sb = int(entry["budget"])
            if sb not in sec_by_budget:
                sec_by_budget[sb] = []
                sec_budget_order.append(sb)
            sec_by_budget[sb].append(entry)
    for sb in sec_budget_order:
        s_entries = sec_by_budget[sb]
        tkey = str(s_entries[0].get("target_benchmark") or ("vt_reg_k24_id" if "vt_reg_k24_id" in s_entries[0] else "vt_v2_id"))
        sec_merged_list.append(
            {
                "budget": sb,
                "target_benchmark": tkey,
                tkey: sorted([r for s in s_entries for r in s.get(tkey, [])], key=lambda r: r["row_id"]),
                f"{tkey}_coverage": sorted(
                    [r for s in s_entries for r in s.get(f"{tkey}_coverage", [])], key=lambda r: r["row_id"]
                ),
                f"{tkey}_loop_off": sorted(
                    [r for s in s_entries for r in s.get(f"{tkey}_loop_off", [])], key=lambda r: r["row_id"]
                ),
                f"{tkey}_loop_off_coverage": sorted(
                    [r for s in s_entries for r in s.get(f"{tkey}_loop_off_coverage", [])], key=lambda r: r["row_id"]
                ),
            }
        )
    sec_merged: dict[str, Any] | None = sec_merged_list[0] if sec_merged_list else None

    out_dir.mkdir(parents=True, exist_ok=True)
    if vt_in_all:
        _write_jsonl(out_dir / "vt_in_template_400_preds.jsonl", vt_in_all)
    if vt_reg_all:
        _write_jsonl(out_dir / "vt_reg_k24_id_400_preds.jsonl", vt_reg_all)
    if vt_reg_lo_all:
        _write_jsonl(out_dir / "vt_reg_k24_id_loop_off_preds.jsonl", vt_reg_lo_all)
    if vt_all:
        _write_jsonl(out_dir / "vt_final_800_preds.jsonl", vt_all)
    if vt_lo_all:
        _write_jsonl(out_dir / "vt_final_loop_off_preds.jsonl", vt_lo_all)
    if vt_id_all:
        _write_jsonl(out_dir / "vt_final_identity_preds.jsonl", vt_id_all)
    if v2_id_all:
        _write_jsonl(out_dir / "vt_v2_id_400_preds.jsonl", v2_id_all)
    if v2_id_lo_all:
        _write_jsonl(out_dir / "vt_v2_id_loop_off_preds.jsonl", v2_id_lo_all)
    if v2_ood_all:
        _write_jsonl(out_dir / "vt_v2_ood_400_preds.jsonl", v2_ood_all)
    if v2_ood_lo_all:
        _write_jsonl(out_dir / "vt_v2_ood_loop_off_preds.jsonl", v2_ood_lo_all)
    if mus_all:
        if str(args.eval_suite) == "m2_natural" or len(mus_all) > 256:
            _write_jsonl(out_dir / "musique_16k_800_preds.jsonl", mus_all)
            f256_all = [r for r in mus_all if int(r.get("orig_idx", 999999)) < 256]
            _write_jsonl(out_dir / "musique_16k_256_preds.jsonl", f256_all if f256_all else mus_all[:256])
        else:
            _write_jsonl(out_dir / "musique_16k_256_preds.jsonl", mus_all)
    if mus_lo_all:
        _write_jsonl(out_dir / "musique_loop_off_preds.jsonl", mus_lo_all)
    if mus_id_all:
        _write_jsonl(out_dir / "musique_identity_preds.jsonl", mus_id_all)
    if mus_cond_omega_all:
        _write_jsonl(out_dir / "musique_conditional_omega_records.jsonl", mus_cond_omega_all)
    if lb_2wiki_all:
        _write_jsonl(out_dir / "longbench_2wikimqa_16k_200_preds.jsonl", lb_2wiki_all)
    if lb_2wiki_lo_all:
        _write_jsonl(out_dir / "longbench_2wikimqa_loop_off_preds.jsonl", lb_2wiki_lo_all)
    if lb_hotpot_all:
        _write_jsonl(out_dir / "longbench_hotpotqa_16k_200_preds.jsonl", lb_hotpot_all)
    if lb_hotpot_lo_all:
        _write_jsonl(out_dir / "longbench_hotpotqa_loop_off_preds.jsonl", lb_hotpot_lo_all)
    if code_all:
        _write_jsonl(out_dir / "code_multihop_16k_200_preds.jsonl", code_all)
    if code_lo_all:
        _write_jsonl(out_dir / "code_multihop_loop_off_preds.jsonl", code_lo_all)
    if code_cond_omega_all:
        _write_jsonl(out_dir / "code_multihop_conditional_omega_records.jsonl", code_cond_omega_all)
    if guard_all:
        _write_jsonl(out_dir / "guardrails_preds.jsonl", guard_all)
        if str(args.eval_suite) == "p20" or len(guard_all) <= 200:
            _write_jsonl(out_dir / "guardrails_200_preds.jsonl", guard_all)
    if guard_dense_all:
        _write_jsonl(out_dir / "guardrails_dense_preds.jsonl", guard_dense_all)
    if guard_sparse_all:
        _write_jsonl(out_dir / "guardrails_sparse_preds.jsonl", guard_sparse_all)
    if guard_lo_all:
        _write_jsonl(out_dir / "guardrails_loop_off_preds.jsonl", guard_lo_all)
    if cond_omega_all:
        _write_jsonl(out_dir / "conditional_omega_records.jsonl", cond_omega_all)
    for sec_entry in sec_merged_list:
        sb = int(sec_entry["budget"])
        tkey = str(sec_entry["target_benchmark"])
        if sec_entry.get(tkey):
            _write_jsonl(out_dir / f"{tkey}_B{sb}_preds.jsonl", sec_entry[tkey])
        if sec_entry.get(f"{tkey}_loop_off"):
            _write_jsonl(out_dir / f"{tkey}_B{sb}_loop_off_preds.jsonl", sec_entry[f"{tkey}_loop_off"])

    merged_omega = merge_omega_summaries(omega_shards)
    merged_mus_omega = merge_omega_summaries(mus_omega_shards)
    if (not merged_omega.get("layers")) and merged_mus_omega.get("layers"):
        merged_omega = merged_mus_omega
    merged_cos = merge_cos_stats(cos_shards) if cos_shards else None
    merged_mus_cos = merge_cos_stats(mus_cos_shards) if mus_cos_shards else None
    merged_lb_2wiki_cos = merge_cos_stats(lb_2wiki_cos_shards) if lb_2wiki_cos_shards else None
    merged_lb_hotpot_cos = merge_cos_stats(lb_hotpot_cos_shards) if lb_hotpot_cos_shards else None
    merged_code_cos = merge_cos_stats(code_cos_shards) if code_cos_shards else None
    metrics = aggregate_benchmark_metrics(
        vt_all,
        mus_all,
        guard_all,
        omega_summary=merged_omega,
        vt_in_template_records=vt_in_all,
        vt_reg_k24_id_records=vt_reg_all,
        vt_reg_k24_id_loop_off_records=vt_reg_lo_all,
        vt_loop_off_records=vt_lo_all,
        vt_identity_records=vt_id_all,
        vt_v2_id_records=v2_id_all,
        vt_v2_id_loop_off_records=v2_id_lo_all,
        vt_v2_ood_records=v2_ood_all,
        vt_v2_ood_loop_off_records=v2_ood_lo_all,
        vt_reg_k24_id_coverage=vt_reg_cov,
        vt_reg_k24_id_loop_off_coverage=vt_reg_lo_cov,
        vt_final_coverage=vt_fin_cov,
        vt_final_loop_off_coverage=vt_lo_cov,
        vt_final_identity_coverage=vt_ident_cov,
        vt_v2_id_coverage=v2_id_cov,
        vt_v2_id_loop_off_coverage=v2_id_lo_cov,
        vt_v2_ood_coverage=v2_ood_cov,
        vt_v2_ood_loop_off_coverage=v2_ood_lo_cov,
        musique_loop_off_records=mus_lo_all,
        musique_identity_records=mus_id_all,
        musique_coverage=mus_cov,
        musique_loop_off_coverage=mus_lo_cov,
        musique_identity_coverage=mus_id_cov,
        musique_conditional_omega_records=mus_cond_omega_all,
        musique_cos_summary=merged_mus_cos,
        musique_omega_summary=merged_mus_omega,
        longbench_2wikimqa_records=lb_2wiki_all,
        longbench_2wikimqa_loop_off_records=lb_2wiki_lo_all,
        longbench_2wikimqa_cos_summary=merged_lb_2wiki_cos,
        longbench_hotpotqa_records=lb_hotpot_all,
        longbench_hotpotqa_loop_off_records=lb_hotpot_lo_all,
        longbench_hotpotqa_cos_summary=merged_lb_hotpot_cos,
        code_multihop_records=code_all,
        code_multihop_loop_off_records=code_lo_all,
        code_multihop_coverage=code_cov,
        code_multihop_loop_off_coverage=code_lo_cov,
        code_multihop_conditional_omega_records=code_cond_omega_all,
        code_multihop_cos_summary=merged_code_cos,
        conditional_omega_records=cond_omega_all,
        cos_summary=merged_cos,
        secondary_budget_data=sec_merged,
        secondary_budgets_data=sec_merged_list,
        guardrail_dense_records=guard_dense_all,
        guardrail_sparse_records=guard_sparse_all,
        guardrail_loop_off_records=guard_lo_all,
    )
    metrics["checkpoint"] = str(args.checkpoint)
    metrics["eval_suite"] = str(args.eval_suite)
    raw_eb = shard_datas[0].get("eval_budget", args.eval_budget or 64) if shard_datas else args.eval_budget
    metrics["eval_budget"] = raw_eb if (raw_eb is None or isinstance(raw_eb, str)) else int(raw_eb)
    metrics["loop_geometry"] = geom

    summary = collect_repro_metadata(
        command=sys.argv,
        seed=int(args.seed),
        wall_time_sec=wall_time_sec,
        metrics=metrics,
        base_model_sha=str(geom.get("base_model_sha", resolve_local_base_model_sha(args.base_model_id))),
        cuda_visible_devices=(",".join(str(g) for g in gpus) if gpus is not None else None),
        gpu_info_override=(query_allowed_gpu_info(gpus) if gpus is not None else None),
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    with (out_dir / "metrics.jsonl").open("a", encoding="utf-8") as f:
        f.write(
            json.dumps(
                {
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "checkpoint": str(args.checkpoint),
                    "eval_suite": str(args.eval_suite),
                    "eval_budget": metrics["eval_budget"],
                    "wall_time_sec": round(wall_time_sec, 3),
                    "vt_in_template_k_ge_3": metrics.get("vt_in_template", {}).get("acc_k_ge_3"),
                    "vt_reg_k24_id_all": metrics.get("vt_reg_k24_id", {}).get("acc_all"),
                    "vt_k_ge_3": metrics.get("vt_final", {}).get("acc_k_ge_3"),
                    "vt_k_5_to_8": metrics.get("vt_final", {}).get("acc_k_5_to_8"),
                    "vt_delta_i_minus_iii_k58": metrics.get("vt_final_delta_i_minus_iii_k58"),
                    "vt_v2_id_all": metrics.get("vt_v2_id", {}).get("acc_all"),
                    "vt_v2_ood_all": metrics.get("vt_v2_ood", {}).get("acc_all"),
                    "union_gold_hop_coverage_delta_vs_identity": metrics.get("union_gold_hop_coverage_delta_vs_identity"),
                    "conditional_omega_auroc": metrics.get("conditional_omega_auroc"),
                    "mean_cos_q1_q2": metrics.get("mean_cos_q1_q2"),
                    "musique_open_f1": metrics.get("musique_16k", {}).get("open_book_f1"),
                    "musique_loop_off_f1": metrics.get("musique_16k_loop_off", {}).get("open_book_f1"),
                    "musique_identity_f1": metrics.get("musique_16k_identity", {}).get("open_book_f1"),
                    "musique_delta_f1_loop_minus_t1": metrics.get("musique_16k_delta_f1_loop_minus_t1", {}).get("delta"),
                    "musique_delta_f1_loop_minus_identity": metrics.get("musique_16k_delta_f1_loop_minus_identity", {}).get("delta"),
                    "musique_mean_cos_q1_q2": metrics.get("musique_16k_mean_cos_q1_q2"),
                    "musique_conditional_omega_auroc": metrics.get("musique_16k_conditional_omega_auroc"),
                    "longbench_2wikimqa_f1": metrics.get("longbench_2wikimqa", {}).get("open_book_f1"),
                    "longbench_hotpotqa_f1": metrics.get("longbench_hotpotqa", {}).get("open_book_f1"),
                    "code_multihop_acc": metrics.get("code_multihop", {}).get("acc_all"),
                    "gsm8k_acc": metrics.get("guardrails", {}).get("gsm8k", {}).get("acc"),
                    "ifeval_strict": metrics.get("guardrails", {}).get("ifeval", {}).get("prompt_level_strict_acc"),
                    "ifeval_n_total": metrics.get("guardrails", {}).get("ifeval", {}).get("n_total"),
                    "ifeval_dense_strict": metrics.get("guardrails_dense", {}).get("ifeval", {}).get("prompt_level_strict_acc"),
                    "ifeval_sparse_strict": metrics.get("guardrails_sparse", {}).get("ifeval", {}).get("prompt_level_strict_acc"),
                    "ifeval_loop_off_strict": metrics.get("guardrails_loop_off", {}).get("ifeval", {}).get("prompt_level_strict_acc"),
                    "leakage_audit": metrics.get("leakage_audit"),
                    "omega_active_layers": merged_omega.get("num_layers_mean_1_minus_omega_ge_015", 0),
                },
                ensure_ascii=False,
            )
            + "\n"
        )
    return summary


def run_single_shard_worker(args: argparse.Namespace) -> None:
    """Single-GPU worker invoked directly or by `run_multi_gpu_eval`."""
    allowed_gpus = assert_cuda_env_allowed()
    t0 = time.monotonic()
    torch.manual_seed(int(args.seed))
    if not args.no_tf32 and torch.cuda.is_available():
        # BF16 values are exact in TF32 (10-bit mantissa >= 7-bit BF16); cuts 16K FP32-accum matmul by ~2-3x
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda:0" if (allowed_gpus and torch.cuda.is_available()) else "cpu")

    is_base = str(args.checkpoint) == "base"
    is_m2 = str(args.eval_suite) == "m2"
    is_m2_natural = str(args.eval_suite) == "m2_natural"
    is_m2_like = is_m2 or is_m2_natural
    override_cfg = json.loads(args.override_loop_config_json) if args.override_loop_config_json else None
    if is_base and is_m2_like and override_cfg is None:
        base_b = int(args.eval_budget) if args.eval_budget is not None else 64
        override_cfg = {
            "mode": "one_shot_sparse",
            "num_rounds": 1,
            "r_block": 4,
            "n_sink": 4,
            "w_local": 64,
            "B_total": base_b,
            "router_type": "exact_qk",
            "exact_qk_agg": "prob_max",
        }

    model, geom = load_model_and_geometry(
        args.checkpoint,
        device=device,
        base_model_id=args.base_model_id,
        dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        strict_sha=not args.no_strict_sha,
        override_loop_config=override_cfg,
    )
    tok = AutoTokenizer.from_pretrained(str(geom.get("base_model_id", args.base_model_id)), local_files_only=True)

    eval_dir = (Path(args.data_dir) / "eval").resolve()
    vt_reg_file = str(getattr(args, "vt_reg_file", "vt_reg_k24_id_400.jsonl") or "vt_reg_k24_id_400.jsonl")
    vt_reg_path = (Path(vt_reg_file) if Path(vt_reg_file).is_absolute() else (eval_dir / vt_reg_file)).resolve()
    benches = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
    if benches == ["guardrails_only"]:
        benches = ["guardrails"]
    elif benches == ["all"]:
        benches = []
        if is_m2_natural:
            if (eval_dir / "musique_16k_800.jsonl").is_file() or (eval_dir / "musique_16k_256.jsonl").is_file():
                benches.append("musique")
            if (eval_dir / "longbench_2wikimqa_16k_200.jsonl").is_file():
                benches.append("longbench_2wikimqa")
            if (eval_dir / "longbench_hotpotqa_16k_200.jsonl").is_file():
                benches.append("longbench_hotpotqa")
            if (eval_dir / "code_multihop_16k_200.jsonl").is_file():
                benches.append("code_multihop")
            benches.append("guardrails")
        elif is_m2:
            if vt_reg_path.is_file():
                benches.append("vt_reg_k24_id")
            for b_name, f_name in (
                ("vt_final", "vt_final_800.jsonl"),
                ("vt_v2_id", "vt_v2_id_400.jsonl"),
                ("vt_v2_ood", "vt_v2_ood_400.jsonl"),
            ):
                if (eval_dir / f_name).is_file():
                    benches.append(b_name)
            if (not is_base) and (eval_dir / "musique_16k_256.jsonl").is_file():
                benches.append("musique")
            benches.append("guardrails")
        else:
            if (eval_dir / "vt_in_template_400.jsonl").is_file():
                benches.append("vt_in_template")
            benches.extend(["vt_final", "musique", "guardrails"])

    tail_window = int(geom.get("tail_window", args.tail_window))
    shard_res = run_eval_shard(
        model=model,
        tok=tok,
        eval_dir=eval_dir,
        benchmarks=benches,
        shard_idx=int(args.shard_idx),
        num_shards=int(args.num_shards),
        device=device,
        tail_window=tail_window,
        prefill_chunk_size=int(args.prefill_chunk_size),
        max_items=args.max_items,
        run_closed_book=not args.skip_closed_book,
        long_batch_size=int(args.long_batch_size),
        short_batch_size=int(args.short_batch_size),
        vt_max_new_tokens=int(args.vt_max_new_tokens),
        musique_max_new_tokens=int(args.musique_max_new_tokens),
        gsm8k_max_new_tokens=int(args.gsm8k_max_new_tokens),
        ifeval_max_new_tokens=int(args.ifeval_max_new_tokens),
        eval_suite=str(args.eval_suite),
        eval_budget=args.eval_budget,
        secondary_budget=args.secondary_budget,
        guardrails_file=args.guardrails_file,
        vt_reg_file=vt_reg_file,
        identity_max_items=int(args.identity_max_items),
        is_base_model=is_base,
    )
    shard_res["loop_geometry"] = geom

    if args.shard_out:
        out_p = Path(args.shard_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(shard_res, ensure_ascii=False), encoding="utf-8")
        return

    summary = _merge_and_write_eval_outputs(
        shard_datas=[shard_res],
        out_dir=Path(args.out_dir),
        args=args,
        wall_time_sec=time.monotonic() - t0,
        gpus=None,
    )
    print(f"[eval_p20_pilot] Single-shard done in {summary['wall_time_sec']:.1f}s -> {Path(args.out_dir) / 'summary.json'}")


def _resolve_run_arm_and_seed(run_dir_name: str, geom: dict[str, Any]) -> tuple[str, int] | None:
    """Resolve variant-preserving arm key (e.g. `M2-d` vs `M2-d_v2`) and seed (`P1-11`)."""
    if run_dir_name.startswith("_") or run_dir_name in ("base_eval", "mechanistic_probe"):
        return None
    m = re.match(r"^((?:P2-0[a-z]|M2-[a-z]+)(?:_[A-Za-z0-9]+)*?)(?:_B\d+)?_(?:seed|s)(\d+)$", run_dir_name)
    geom_arm = str(geom.get("variant") or geom.get("arm") or "").strip()
    geom_seed = int(geom["seed"]) if geom.get("seed") is not None else None
    if m:
        dir_arm, dir_seed = m.group(1), int(m.group(2))
        if geom_arm and dir_arm != geom_arm and dir_arm.startswith(f"{geom_arm}_"):
            arm = dir_arm
        else:
            arm = geom_arm or dir_arm
        seed = geom_seed if geom_seed is not None else dir_seed
        return arm, seed
    if geom_arm:
        return geom_arm, int(geom_seed or 0)
    return None


def _ensure_musique_cluster_ids_on_preds(preds: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Backfill sub-question connected-component `cluster_id` on legacy MuSiQue pred JSONLs when degenerate."""
    if not preds:
        return preds
    has_non_degen = any(
        r.get("cluster_id") and str(r.get("cluster_id")) != str(r.get("musique_dev_id", "")) and str(r.get("cluster_id")) != str(r.get("row_id", ""))
        for r in preds
    )
    if has_non_degen:
        return preds
    if any("__" in str(r.get("musique_dev_id", "")) for r in preds):
        cc_map = compute_musique_cluster_ids(preds, tok=None)
        for r in preds:
            rid = str(r.get("row_id", ""))
            if rid in cc_map:
                r["cluster_id"] = cc_map[rid]
    return preds


def _load_single_eval_dir(eval_dir: Path, step: int) -> tuple[str, dict[str, Any]] | None:
    """Load one `eval_step_<step>/summary.json` + associated pred/telemetry JSONL files."""
    sum_path = eval_dir / "summary.json"
    if not sum_path.is_file():
        return None
    run_dir = eval_dir.parent
    summary = json.loads(sum_path.read_text(encoding="utf-8"))
    metrics = summary.get("metrics", {})
    geom = metrics.get("loop_geometry", {})
    resolved = _resolve_run_arm_and_seed(run_dir.name, geom)
    if resolved is None:
        return None
    arm, seed = resolved

    vt_in_path = eval_dir / "vt_in_template_400_preds.jsonl"
    vt_reg_path = eval_dir / "vt_reg_k24_id_400_preds.jsonl"
    vt_reg_lo_path = eval_dir / "vt_reg_k24_id_loop_off_preds.jsonl"
    vt_path = eval_dir / "vt_final_800_preds.jsonl"
    vt_lo_path = eval_dir / "vt_final_loop_off_preds.jsonl"
    vt_id_path = eval_dir / "vt_final_identity_preds.jsonl"
    v2_id_path = eval_dir / "vt_v2_id_400_preds.jsonl"
    v2_id_lo_path = eval_dir / "vt_v2_id_loop_off_preds.jsonl"
    v2_ood_path = eval_dir / "vt_v2_ood_400_preds.jsonl"
    v2_ood_lo_path = eval_dir / "vt_v2_ood_loop_off_preds.jsonl"
    mus_800_path = eval_dir / "musique_16k_800_preds.jsonl"
    mus_path = mus_800_path if mus_800_path.is_file() else (eval_dir / "musique_16k_256_preds.jsonl")
    mus_lo_path = eval_dir / "musique_loop_off_preds.jsonl"
    mus_id_path = eval_dir / "musique_identity_preds.jsonl"
    mus_cond_omega_path = eval_dir / "musique_conditional_omega_records.jsonl"
    lb_2wiki_path = eval_dir / "longbench_2wikimqa_16k_200_preds.jsonl"
    lb_2wiki_lo_path = eval_dir / "longbench_2wikimqa_loop_off_preds.jsonl"
    lb_hotpot_path = eval_dir / "longbench_hotpotqa_16k_200_preds.jsonl"
    lb_hotpot_lo_path = eval_dir / "longbench_hotpotqa_loop_off_preds.jsonl"
    code_path = eval_dir / "code_multihop_16k_200_preds.jsonl"
    code_lo_path = eval_dir / "code_multihop_loop_off_preds.jsonl"
    cond_omega_path = eval_dir / "conditional_omega_records.jsonl"

    vt_in_preds = _read_jsonl(vt_in_path) if vt_in_path.is_file() else []
    vt_reg_preds = _read_jsonl(vt_reg_path) if vt_reg_path.is_file() else []
    vt_reg_lo_preds = _read_jsonl(vt_reg_lo_path) if vt_reg_lo_path.is_file() else []
    vt_preds = _read_jsonl(vt_path) if vt_path.is_file() else []
    vt_loop_off_preds = _read_jsonl(vt_lo_path) if vt_lo_path.is_file() else []
    vt_identity_preds = _read_jsonl(vt_id_path) if vt_id_path.is_file() else []
    vt_v2_id_preds = _read_jsonl(v2_id_path) if v2_id_path.is_file() else []
    vt_v2_id_loop_off_preds = _read_jsonl(v2_id_lo_path) if v2_id_lo_path.is_file() else []
    vt_v2_ood_preds = _read_jsonl(v2_ood_path) if v2_ood_path.is_file() else []
    vt_v2_ood_loop_off_preds = _read_jsonl(v2_ood_lo_path) if v2_ood_lo_path.is_file() else []
    mus_preds = _ensure_musique_cluster_ids_on_preds(_read_jsonl(mus_path) if mus_path.is_file() else [])
    mus_lo_preds = _ensure_musique_cluster_ids_on_preds(_read_jsonl(mus_lo_path) if mus_lo_path.is_file() else [])
    mus_id_preds = _ensure_musique_cluster_ids_on_preds(_read_jsonl(mus_id_path) if mus_id_path.is_file() else [])
    mus_cond_omega_recs = _read_jsonl(mus_cond_omega_path) if mus_cond_omega_path.is_file() else []
    lb_2wiki_preds = _read_jsonl(lb_2wiki_path) if lb_2wiki_path.is_file() else []
    lb_2wiki_lo_preds = _read_jsonl(lb_2wiki_lo_path) if lb_2wiki_lo_path.is_file() else []
    lb_hotpot_preds = _read_jsonl(lb_hotpot_path) if lb_hotpot_path.is_file() else []
    lb_hotpot_lo_preds = _read_jsonl(lb_hotpot_lo_path) if lb_hotpot_lo_path.is_file() else []
    code_preds = _read_jsonl(code_path) if code_path.is_file() else []
    code_lo_preds = _read_jsonl(code_lo_path) if code_lo_path.is_file() else []
    cond_omega_recs = _read_jsonl(cond_omega_path) if cond_omega_path.is_file() else []

    train_omega: dict[str, Any] = {}
    train_metrics_path = run_dir / "metrics.jsonl"
    train_metrics_exists = train_metrics_path.is_file()
    if train_metrics_exists:
        for rec in _read_jsonl(train_metrics_path):
            if int(rec.get("step", -1)) == step:
                if isinstance(rec.get("omega_telemetry"), dict) and rec["omega_telemetry"].get("layers"):
                    train_omega = rec["omega_telemetry"]
                elif isinstance(rec.get("telemetry"), dict) and rec["telemetry"].get("per_layer"):
                    train_omega = rec["telemetry"]
                elif "layers" in rec or "layer_mean_1_minus_omega" in rec:
                    train_omega = rec

    return arm, {
        "arm": arm,
        "base_arm": str(geom.get("arm", arm)),
        "run_name": run_dir.name,
        "seed": seed,
        "step": step,
        "eval_dir": str(eval_dir),
        "metrics": metrics,
        "vt_in_template_preds": vt_in_preds,
        "vt_reg_k24_id_preds": vt_reg_preds,
        "vt_reg_k24_id_loop_off_preds": vt_reg_lo_preds,
        "vt_preds": vt_preds,
        "vt_loop_off_preds": vt_loop_off_preds,
        "vt_identity_preds": vt_identity_preds,
        "vt_v2_id_preds": vt_v2_id_preds,
        "vt_v2_id_loop_off_preds": vt_v2_id_loop_off_preds,
        "vt_v2_ood_preds": vt_v2_ood_preds,
        "vt_v2_ood_loop_off_preds": vt_v2_ood_loop_off_preds,
        "musique_preds": mus_preds,
        "musique_loop_off_preds": mus_lo_preds,
        "musique_identity_preds": mus_id_preds,
        "musique_conditional_omega_records": mus_cond_omega_recs,
        "longbench_2wikimqa_preds": lb_2wiki_preds,
        "longbench_2wikimqa_loop_off_preds": lb_2wiki_lo_preds,
        "longbench_hotpotqa_preds": lb_hotpot_preds,
        "longbench_hotpotqa_loop_off_preds": lb_hotpot_lo_preds,
        "code_multihop_preds": code_preds,
        "code_multihop_loop_off_preds": code_lo_preds,
        "conditional_omega_records": cond_omega_recs,
        "train_omega_telemetry": train_omega,
        "train_metrics_file_exists": train_metrics_exists,
    }


def load_pilot_arm_evals_for_step(pilot_dir: Path, step: int) -> dict[str, list[dict[str, Any]]]:
    """Discover completed eval directories under `pilot_dir` for `step` (preserving variant identity e.g. `M2-d_v2`)."""
    arm_runs: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for sum_path in sorted(pilot_dir.rglob(f"eval_step_{step}/summary.json")):
        loaded = _load_single_eval_dir(sum_path.parent, step=int(step))
        if loaded is not None:
            arm, rec = loaded
            arm_runs[arm].append(rec)
    return dict(arm_runs)


def load_pilot_arm_evals_latest(pilot_dir: Path) -> dict[str, list[dict[str, Any]]]:
    """Discover the latest `eval_step_<N>` per run directory under `pilot_dir` for cross-step variant aggregation (`P1-11`)."""
    best_by_run: dict[Path, tuple[int, Path]] = {}
    for sum_path in sorted(pilot_dir.rglob("eval_step_*/summary.json")):
        eval_dir = sum_path.parent
        m = re.match(r"^eval_step_(\d+)$", eval_dir.name)
        if not m:
            continue
        step_val = int(m.group(1))
        run_dir = eval_dir.parent
        prev = best_by_run.get(run_dir)
        if prev is None or step_val > prev[0]:
            best_by_run[run_dir] = (step_val, eval_dir)
    arm_runs: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for run_dir in sorted(best_by_run):
        step_val, eval_dir = best_by_run[run_dir]
        loaded = _load_single_eval_dir(eval_dir, step=step_val)
        if loaded is not None:
            arm, rec = loaded
            arm_runs[arm].append(rec)
    return dict(arm_runs)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Gate P2-0 / v4.0 M2 Evaluation Harness & Decision Evaluator")
    ap.add_argument("--checkpoint", default=None, help="Checkpoint dir (with loop_geometry.json) or 'base'")
    ap.add_argument(
        "--base-only",
        "--base_only",
        dest="base_only",
        action="store_true",
        help="Convenience alias for --checkpoint base --eval_suite m2 (evaluates unfinetuned Qwen3.5-4B on VT@B* + full 541 IFEval).",
    )
    ap.add_argument("--eval-suite", "--eval_suite", dest="eval_suite", default="p20", choices=["p20", "m2", "m2_natural"], help="Eval suite: legacy 'p20', v4.0 'm2', or natural multi-hop 'm2_natural'")
    ap.add_argument("--eval-budget", "--eval_budget", dest="eval_budget", type=int, default=None, help="Token budget B* for M2 / M2-natural eval (default: model B_total or 64 for base)")
    ap.add_argument("--secondary-budget", "--secondary_budget", dest="secondary_budget", type=str, default=None, help="Optional secondary budget(s) B (single int e.g. '128' or comma-separated e.g. '64,128,256,512') for sparse generalization check on vt_reg_k24_id / vt_v2_id / musique_16k[:400]")
    ap.add_argument("--vt-reg-file", "--vt_reg_file", dest="vt_reg_file", default="vt_reg_k24_id_400.jsonl", help="Probe 1A 4-regular torus VT eval JSONL under eval_dir (or absolute path)")
    ap.add_argument("--guardrails-file", "--guardrails_file", dest="guardrails_file", default=None, help="Explicit guardrails JSONL under eval_dir (default: guardrails_full_ifeval541.jsonl for m2/m2_natural, guardrails_200.jsonl for p20)")
    ap.add_argument("--identity-max-items", "--identity_max_items", dest="identity_max_items", type=int, default=400, help="Item cap for partition_identity check on vt_final_800 and musique_16k (default 400)")
    ap.add_argument("--data-dir", "--data_dir", dest="data_dir", default="data/p20_16k_v1", help="Dataset root containing eval/*.jsonl")
    ap.add_argument("--out-dir", "--out_dir", dest="out_dir", default="runs/p20_pilot/eval_tmp", help="Output directory for summary.json & preds")
    ap.add_argument("--benchmarks", default="all", help="Comma-separated: vt_in_template,vt_reg_k24_id,vt_final,vt_v2_id,vt_v2_ood,musique,longbench_2wikimqa,longbench_hotpotqa,code_multihop,guardrails or 'all'")
    ap.add_argument("--gpus", default=None, help="Comma-separated allowed GPUs from {3,4,5,6,7} for sharded eval")
    ap.add_argument("--tail_window", type=int, default=DEFAULT_TAIL_WINDOW)
    ap.add_argument("--prefill_chunk_size", type=int, default=DEFAULT_PREFILL_CHUNK)
    ap.add_argument("--long_batch_size", type=int, default=4, help="Exact-length zero-pad batch size for 16K prompts")
    ap.add_argument("--short_batch_size", type=int, default=16, help="Left-padded batch size for guardrails & closed-book")
    ap.add_argument("--vt_max_new_tokens", type=int, default=12)
    ap.add_argument("--musique_max_new_tokens", type=int, default=32)
    ap.add_argument("--gsm8k_max_new_tokens", type=int, default=512)
    ap.add_argument("--ifeval_max_new_tokens", type=int, default=512)
    ap.add_argument("--no_tf32", action="store_true", help="Disable TF32 matmul acceleration during eval")
    ap.add_argument("--max_items", type=int, default=None, help="Optional cap per benchmark for fast smoke tests")
    ap.add_argument("--skip_closed_book", action="store_true", help="Skip closed-book MuSiQue check")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--base_model_id", default=DEFAULT_MODEL_ID)
    ap.add_argument("--no_strict_sha", action="store_true", help="Relax base_model_sha strict equality check")
    ap.add_argument("--override_loop_config_json", default=None, help="Optional JSON LoopAttentionConfig for --checkpoint base")
    # Internal worker shard flags
    ap.add_argument("--shard_idx", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--shard_out", default=None)
    # Offline Gate P2-0 decision evaluator mode
    ap.add_argument("--decision_only", action="store_true", help="Aggregate pilot_dir evals and evaluate Gate P2-0 decision")
    ap.add_argument("--pilot_dir", default="runs/p20_pilot", help="Pilot root dir for --decision_only")
    ap.add_argument("--step", type=int, default=240, help="Checkpoint step (120 or 240) for --decision_only")
    ap.add_argument("--n_resamples", type=int, default=4000, help="Bootstrap resamples (default 4000)")
    ap.add_argument("--require_train_omega", action="store_true", help="Fail loudly if exact-step training omega telemetry is missing")
    ap.add_argument("--decision_out", default=None, help="Optional JSON output path for --decision_only")
    return ap


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.base_only:
        args.checkpoint = "base"
        if args.eval_suite == "p20":
            args.eval_suite = "m2"
        if args.eval_budget is None:
            args.eval_budget = 64
    if args.decision_only:
        pilot_dir = Path(args.pilot_dir)
        arm_runs = load_pilot_arm_evals_for_step(pilot_dir, step=int(args.step))
        decision = evaluate_gate_p20_decision(
            arm_runs,
            n_resamples=int(args.n_resamples),
            seed=int(args.seed),
            require_train_omega_telemetry=bool(args.require_train_omega),
        )
        out_txt = json.dumps(decision, indent=2, ensure_ascii=False)
        if args.decision_out:
            Path(args.decision_out).write_text(out_txt, encoding="utf-8")
        print(out_txt)
        return

    if not args.checkpoint:
        raise ValueError("--checkpoint is required unless --decision_only is set")

    if args.gpus is not None and args.shard_out is None:
        run_multi_gpu_eval(args)
    else:
        assert_cuda_env_allowed()
        run_single_shard_worker(args)


if __name__ == "__main__":
    main()
