"""Shared reproducibility metadata helpers (`conda_env` detection + deterministic `code_sha256`).

Fixes Opus R12 (`eval`/`gate_summary` misreporting `conda_env="base"` when invoked via absolute
`/path/to/envs/loopattn/bin/python` from a `"base"` shell, and `git_commit="unknown"` before
initial commit by recording deterministic `code_sha256` across `src/` and `scripts/`).
"""
from __future__ import annotations

import hashlib
import os
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

_DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[2]


def detect_conda_env(
    python_executable: str | None = None,
    env: Mapping[str, str] | None = None,
) -> str:
    """Detect the true Conda environment name without misreporting `"loopattn"` as `"base"`.

    Resolution order:
      1. Parse `python_executable` (default `sys.executable`): if it resides inside
         `.../envs/<env_name>/bin/python*` (or `.../envs/<env_name>/python*`), return `<env_name>`
         unconditionally — this overrides a stale shell `CONDA_DEFAULT_ENV="base"`.
      2. Otherwise, check `CONDA_DEFAULT_ENV` (non-empty) and `CONDA_PREFIX` (parsing
         `.../envs/<env_name>` or falling back to its basename).
      3. Finally fall back to the parent directory name of `bin/` in `python_executable`.
    """
    exe_str = python_executable or sys.executable
    env_map = os.environ if env is None else env

    # 1. Inspect path components of sys.executable right-to-left (without resolving symlinks first, then resolved)
    for raw_p in (Path(exe_str), Path(exe_str).resolve()):
        parts = raw_p.parts
        for idx in range(len(parts) - 3, -1, -1):
            if parts[idx] == "envs" and idx + 1 < len(parts):
                cand = parts[idx + 1]
                if cand and cand not in ("bin", "lib", "Scripts"):
                    return cand

    # 2. Check CONDA_PREFIX right-to-left if it points inside .../envs/<name>
    conda_prefix = str(env_map.get("CONDA_PREFIX", "")).strip()
    if conda_prefix:
        cp_parts = Path(conda_prefix).parts
        for idx in range(len(cp_parts) - 2, -1, -1):
            if cp_parts[idx] == "envs" and idx + 1 < len(cp_parts):
                cand = cp_parts[idx + 1]
                if cand:
                    return cand

    # 3. Fall back to CONDA_DEFAULT_ENV
    default_env = str(env_map.get("CONDA_DEFAULT_ENV", "")).strip()
    if default_env:
        return default_env

    # 4. Final fallback: parent of bin/ or CONDA_PREFIX basename
    if conda_prefix:
        return Path(conda_prefix).name
    p = Path(exe_str)
    if p.parent.name in ("bin", "Scripts") and p.parent.parent.name:
        return p.parent.parent.name
    return "unknown"


def compute_code_manifest(
    repo_root: Path | str | None = None,
    dirs: Sequence[str] = ("src", "scripts"),
    extensions: tuple[str, ...] = (".py",),
) -> dict[str, Any]:
    """Compute a deterministic SHA-256 digest over all Python source files under `src/` and `scripts/`."""
    root = Path(repo_root) if repo_root is not None else _DEFAULT_REPO_ROOT
    rel_files: list[tuple[str, Path]] = []
    for dname in dirs:
        base = root / dname
        if not base.is_dir():
            continue
        for fpath in base.rglob("*"):
            if not fpath.is_file():
                continue
            if "__pycache__" in fpath.parts:
                continue
            if any(part.startswith(".") for part in fpath.relative_to(root).parts):
                continue
            if extensions and fpath.suffix not in extensions:
                continue
            rel_posix = fpath.relative_to(root).as_posix()
            rel_files.append((rel_posix, fpath))

    rel_files.sort(key=lambda item: item[0])
    h = hashlib.sha256()
    for rel_posix, fpath in rel_files:
        h.update(rel_posix.encode("utf-8"))
        h.update(b"\x00")
        h.update(fpath.read_bytes())
        h.update(b"\x00")

    return {
        "code_sha256": h.hexdigest(),
        "file_count": len(rel_files),
        "dirs": list(dirs),
    }


def compute_code_sha256(
    repo_root: Path | str | None = None,
    dirs: Sequence[str] = ("src", "scripts"),
) -> str:
    """Return the 64-char hex SHA-256 over all `.py` files in `src/` and `scripts/`."""
    return str(compute_code_manifest(repo_root=repo_root, dirs=dirs)["code_sha256"])


def resolve_git_commit(repo_root: Path | str | None = None) -> str:
    root = Path(repo_root) if repo_root is not None else _DEFAULT_REPO_ROOT
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(root), stderr=subprocess.DEVNULL, text=True
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def collect_repro_meta(
    *,
    command: Sequence[str] | str | None = None,
    seed: int,
    wall_time_sec: float,
    metrics: dict[str, Any],
    base_model_sha: str,
    repo_root: Path | str | None = None,
    cuda_visible_devices: str | None = None,
    gpu_info_override: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Collect all 14 `CLAUDE.md` §4 reproducibility fields + deterministic `code_sha256`."""
    root = Path(repo_root) if repo_root is not None else _DEFAULT_REPO_ROOT
    if command is None:
        cmd_str = " ".join(sys.argv)
    elif isinstance(command, str):
        cmd_str = command
    else:
        cmd_str = " ".join(str(x) for x in command)

    pkg_versions: dict[str, str] = {"torch": torch.__version__}
    for pkg in ("transformers", "triton", "fla", "flash_attn", "lm_eval", "scipy", "numpy"):
        try:
            mod = __import__(pkg)
            pkg_versions[pkg] = str(getattr(mod, "__version__", "installed"))
        except Exception:
            pkg_versions[pkg] = "not_installed"

    if gpu_info_override is not None:
        gpu_info = gpu_info_override
    else:
        gpu_info = []
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                gpu_info.append(
                    {
                        "index": i,
                        "name": props.name,
                        "total_memory_gib": round(props.total_memory / (1024**3), 2),
                    }
                )

    return {
        "command": cmd_str,
        "cwd": os.getcwd(),
        "git_commit": resolve_git_commit(root),
        "code_sha256": compute_code_sha256(root),
        "conda_env": detect_conda_env(),
        "python_executable": sys.executable,
        "package_versions": pkg_versions,
        "hostname": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", "none"),
        "cuda_visible_devices": (
            cuda_visible_devices
            if cuda_visible_devices is not None
            else os.environ.get("CUDA_VISIBLE_DEVICES", "unset")
        ),
        "gpu_info": gpu_info,
        "base_model_sha": base_model_sha,
        "seed": int(seed),
        "wall_time_sec": round(float(wall_time_sec), 3),
        "metrics": metrics,
    }
