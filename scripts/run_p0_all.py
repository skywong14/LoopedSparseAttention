"""Run all P0 zero-training & shared-prefix probes on Qwen3.5-4B-Base."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

# Ensure repo root is importable when invoked as `python scripts/run_p0_all.py`
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.p0_probes import load_qwen35_4b_base
from src.p0_probes.bridge_probe import run_p0_234_bridge_suite
from src.p0_probes.haystack import PG19Corpus, build_single_token_entity_pool
from src.p0_probes.pg19_lookahead_and_sys import run_p0_5_pg19_lookahead_and_sys
from src.p0_probes.vt_final import run_p0_0_layer_norms, run_p0_1_vt_final
from src.utils.repro import JsonlLogger, collect_run_metadata, save_summary_json, set_all_seeds


def _mode_presets(mode: str) -> dict[str, dict[str, Any]]:
    if mode == "smoke":
        return {
            "corpus": {"max_books": 4, "max_tokens_per_book": 12_000},
            "p0_0": {"seq_len": 1024, "num_seqs": 1},
            "p0_1": {
                "seq_lens": (1024,),
                "num_chains_list": (1,),
                "num_hops_list": (1, 2),
                "sparse_budgets": (256,),
                "samples_per_cell": 1,
            },
            "p0_234": {
                "p02_seq_lens": (1024,),
                "p02_num_samples": 2,
                "p04_seq_len": 1024,
                "p04_num_train": 16,
                "p04_num_test": 8,
                "p04_epochs": 5,
                "p04_batch_size": 8,
            },
            "p0_5": {
                "seq_len": 1024,
                "num_seqs": 2,
                "budgets": (256, 512),
                "lookahead_epochs": 5,
                "lookahead_q_per_seq": 64,
            },
        }
    if mode == "full":
        return {
            "corpus": {"max_books": 32, "max_tokens_per_book": 80_000},
            "p0_0": {"seq_len": 4096, "num_seqs": 8},
            "p0_1": {
                "seq_lens": (4096, 16384, 32768),
                "num_chains_list": (1, 8),
                "num_hops_list": (1, 2, 3, 4, 6),
                "sparse_budgets": (256, 1024, 2048),
                "samples_per_cell": 8,
            },
            "p0_234": {
                "p02_seq_lens": (4096, 16384),
                "p02_num_samples": 32,
                "p04_seq_len": 4096,
                "p04_num_train": 400,
                "p04_num_test": 150,
                "p04_epochs": 25,
                "p04_batch_size": 32,
            },
            "p0_5": {
                "seq_len": 8192,
                "num_seqs": 4,
                "budgets": (512, 1024, 2048),
                "lookahead_epochs": 40,
                "lookahead_q_per_seq": 256,
            },
        }
    raise ValueError(f"Unsupported mode: {mode}")


def run_p0_pipeline(
    mode: str = "smoke",
    output_dir: str | Path = "runs/p0_probes",
    seed: int = 42,
    only: str | None = None,
) -> dict[str, Any]:
    """Execute P0.0–P0.5 probes and save detailed JSONs + repro summary.json."""
    t_start = time.monotonic()
    set_all_seeds(seed)
    presets = _mode_presets(mode)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    logger = JsonlLogger(out_path / "metrics.jsonl")

    selected = (
        {s.strip() for s in only.split(",") if s.strip()}
        if only
        else {"p0_0", "p0_1", "p0_234", "p0_5"}
    )

    model, tokenizer, full_layers = load_qwen35_4b_base(device="cuda", attn_implementation="sdpa")
    corpus = PG19Corpus(tokenizer=tokenizer, allow_fallback=False, **presets["corpus"])
    entity_pool = build_single_token_entity_pool(tokenizer=tokenizer, seed=seed)

    metrics: dict[str, Any] = {
        "full_attention_layers": full_layers,
        "entity_pool_size": len(entity_pool.all_entities),
        "train_entities_size": len(entity_pool.train_entities),
        "test_entities_size": len(entity_pool.test_entities),
        "num_pg19_books_loaded": len(corpus.book_tokens),
        "used_synthetic_fallback": corpus.used_synthetic_fallback,
    }

    if "p0_0" in selected:
        t0 = time.monotonic()
        p0_0 = run_p0_0_layer_norms(model=model, corpus=corpus, full_layers=full_layers, seed=seed, **presets["p0_0"])
        save_summary_json(out_path, p0_0, filename="p0_0_norms.json")
        metrics["p0_0"] = p0_0
        logger.log({"stage": "p0_0", "duration_sec": round(time.monotonic() - t0, 3)})

    if "p0_1" in selected:
        t0 = time.monotonic()
        p0_1 = run_p0_1_vt_final(
            model=model, tokenizer=tokenizer, corpus=corpus, full_layers=full_layers, seed=seed, **presets["p0_1"]
        )
        save_summary_json(out_path, p0_1, filename="p0_1_vt_final.json")
        metrics["p0_1"] = p0_1
        logger.log({"stage": "p0_1", "duration_sec": round(time.monotonic() - t0, 3)})

    if "p0_234" in selected:
        t0 = time.monotonic()
        p0_234 = run_p0_234_bridge_suite(
            model=model,
            tokenizer=tokenizer,
            corpus=corpus,
            entity_pool=entity_pool,
            full_layers=full_layers,
            seed=seed,
            **presets["p0_234"],
        )
        save_summary_json(out_path, p0_234, filename="p0_234_bridge.json")
        metrics["p0_234"] = p0_234
        logger.log({"stage": "p0_234", "duration_sec": round(time.monotonic() - t0, 3)})

    if "p0_5" in selected:
        t0 = time.monotonic()
        p0_5 = run_p0_5_pg19_lookahead_and_sys(
            model=model, corpus=corpus, full_layers=full_layers, seed=seed, **presets["p0_5"]
        )
        save_summary_json(out_path, p0_5, filename="p0_5_pg19_sys.json")
        metrics["p0_5"] = p0_5
        logger.log({"stage": "p0_5", "duration_sec": round(time.monotonic() - t0, 3)})

    summary = collect_run_metadata(seed=seed, config={"mode": mode, "only": sorted(selected), **presets})
    summary["wall_time_sec"] = round(time.monotonic() - t_start, 3)
    summary["metrics"] = metrics
    save_summary_json(out_path, summary, filename="summary.json")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LoopAttention P0 probes on Qwen3.5-4B-Base.")
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--output-dir", type=str, default="runs/p0_probes")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--only", type=str, default=None, help="Comma-separated subset: p0_0,p0_1,p0_234,p0_5")
    args = parser.parse_args()
    summary = run_p0_pipeline(mode=args.mode, output_dir=args.output_dir, seed=args.seed, only=args.only)
    print(f"Completed P0 ({args.mode}) in {summary['wall_time_sec']}s -> {args.output_dir}/summary.json")


if __name__ == "__main__":
    main()
