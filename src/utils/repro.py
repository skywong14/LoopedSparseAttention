"""Reproducibility metadata, seeding, and JSON/JSONL run recording."""
from __future__ import annotations

import json
import os
import random
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _git_info(cwd: Path) -> tuple[str, bool]:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=cwd, stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        commit = "uncommitted-init"
    try:
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=cwd, stderr=subprocess.DEVNULL, text=True
        ).strip()
        dirty = bool(status)
    except Exception:
        dirty = True
    return commit, dirty


def collect_run_metadata(seed: int | None = None, config: dict[str, Any] | None = None) -> dict[str, Any]:
    cwd = Path.cwd()
    commit, dirty = _git_info(cwd)
    pkg_versions: dict[str, str] = {}
    for pkg in ("torch", "triton", "transformers", "flash_attn", "fla", "datasets", "scipy"):
        try:
            mod = __import__(pkg)
            pkg_versions[pkg] = getattr(mod, "__version__", "unknown")
        except Exception:
            pkg_versions[pkg] = "not_installed"

    gpu_info: list[dict[str, Any]] = []
    if torch.cuda.is_available():
        for idx in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(idx)
            gpu_info.append(
                {
                    "visible_idx": idx,
                    "name": props.name,
                    "total_memory_mib": int(props.total_memory // (1024 * 1024)),
                    "major": props.major,
                    "minor": props.minor,
                }
            )

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "command": " ".join(sys.argv),
        "cwd": str(cwd),
        "git_commit": commit,
        "git_dirty": dirty,
        "conda_env": os.environ.get("CONDA_DEFAULT_ENV", "loopattn"),
        "python_executable": sys.executable,
        "python_version": sys.version.split()[0],
        "package_versions": pkg_versions,
        "hostname": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", "unknown"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "unset"),
        "gpu_info": gpu_info,
        "seed": seed,
        "config": config or {},
    }


def save_summary_json(run_dir: str | Path, summary: dict[str, Any], filename: str = "summary.json") -> Path:
    out_dir = Path(run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / filename
    tmp_path = out_dir / f".{filename}.tmp"
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, sort_keys=False)
    tmp_path.replace(out_path)
    return out_path


class JsonlLogger:
    """Append-only JSONL step logger."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._t0 = time.monotonic()

    def log(self, record: dict[str, Any]) -> None:
        payload = {
            "elapsed_sec": round(time.monotonic() - self._t0, 3),
            **record,
        }
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
