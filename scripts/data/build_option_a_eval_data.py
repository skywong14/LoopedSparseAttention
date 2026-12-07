"""Build Zero-Leak Option A Headroom-First Evaluation Datasets (CPU-only, read-only sources).

Builds two brand-new clean evaluation directories (NEVER touches `data/m2_natural_16k/` or `data/m2_natural_16k_v2/`):
  1. `data/exp_c_gold_only/musique_gold_only_800.jsonl` (`--only exp_c`):
     - All 800 rows of `data/m2_natural_16k_v2/eval/musique_16k_800.jsonl` (`C=327` clusters),
       preserving exact `row_id`, `musique_dev_id`, `cluster_id`, `hops`, `question`, `answer`,
       `answer_aliases`, `opener_str`, `jitter_str`, and prompt/chat formatting, keeping ONLY
       the `2–4` supporting gold paragraphs in their exact relative order as in `musique_16k_800.jsonl`
       (zero distractor paragraphs, ~500–1,200 tokens, 0 truncation).
  2. `data/exp_a_64k_eval/` (`--only exp_a`, exact `65,536`-token Headroom Census eval sets):
     - `musique_64k_400.jsonl`: Exact `matched_400` slice (first 400 rows of `musique_16k_800.jsonl`:
       `217 k=2, 110 k=3, 73 k=4`, `C=221` clusters), gold supporting paragraphs placed uniformly
       across the 64K window with clean non-overlapping Wikipedia distractors (0 cluster-gold /
       title / answer-leak collisions), `last_3_paragraphs_pure_distractors=True`, exact verified
       `gold_microblocks`, `gold_hop_microblocks`, and `gold_para_microblocks`.
     - `longbench_2wikimqa_64k_200.jsonl` (`n=200`) & `longbench_hotpotqa_64k_200.jsonl` (`n=200`):
       All 200 rows from `longbench_v1/data/{2wikimqa,hotpotqa}.jsonl`, original passages interleaved
       uniformly across exact `65,536` tokens with clean non-overlapping Wikipedia distractor passages
       (sequentially renumbered `Passage 1..M:`, zero truncation, `last_3_paragraphs_pure_distractors=True`),
       emitting exact `orig_context_microblocks`, word-boundary `gold_microblocks` (<= 64 blocks for
       `ORACLE_256`), and `gold_para_microblocks` (`gold_microblocks <= gold_para_microblocks`).

CPU-only by design: never touches any GPU or modifies existing dataset directories.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import platform
import random
import re
import socket
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
from transformers import AutoTokenizer, PreTrainedTokenizerBase

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.data.build_p20_16k_dataset import (
    ASSISTANT_PREFIX,
    IM_END,
    LONGBENCH_V1_DATA_DIR,
    MAX_GOLD_BLOCKS,
    MODEL_ID,
    MUSIQUE_DEV_PATH,
    MUSIQUE_TRAIN_PATH,
    N_SINK,
    NATURAL_OPENERS,
    R_BLOCK,
    TAIL_WINDOW,
    W_LOCAL,
    FastShingleIndex,
    _norm_ans_str,
    _sanitize_haystack_text,
    char_span_to_token_span,
    compute_s_k,
    find_answer_char_span_in_body,
    norm_para_hash,
    resolve_local_model_sha,
    select_capped_gold_microblocks,
    trim_text_to_exact_tokens,
)
from scripts.data.build_v4_a1_dataset import (
    _sha256_file,
    compute_code_sha256,
    detect_conda_env,
)
from src.utils.repro_meta import resolve_git_commit

SEQ_LEN_64K = 65536
MIN_BLK = (N_SINK + R_BLOCK - 1) // R_BLOCK  # = 1
DEFAULT_V2_MUS800 = _REPO_ROOT / "data/m2_natural_16k_v2/eval/musique_16k_800.jsonl"
DEFAULT_EXP_C_DIR = _REPO_ROOT / "data/exp_c_gold_only"
DEFAULT_EXP_A_DIR = _REPO_ROOT / "data/exp_a_64k_eval"
FORBIDDEN_OUT_DIRS = {
    (_REPO_ROOT / "data/m2_natural_16k").resolve(),
    (_REPO_ROOT / "data/m2_natural_16k_v2").resolve(),
    (_REPO_ROOT / "data/p20_16k_v1").resolve(),
    (_REPO_ROOT / "data/m2_16k_v2").resolve(),
}

_PASSAGE_HDR_RE = re.compile(r"(?:^|\n+)Passage\s+\d+:\s*\n")


def _clean_para_body(body: str) -> str:
    return re.sub(r"\n{2,}", "\n", _sanitize_haystack_text(body)).strip()


def _fmt_musique_para(title: str, body: str) -> str:
    t = title.strip()
    return f"{t}\n{body}\n\n" if t else f"{body}\n\n"


def _compile_answer_regexes(answers: Sequence[str]) -> list[re.Pattern[str]]:
    pats: list[re.Pattern[str]] = []
    seen: set[str] = set()
    for raw_a in answers:
        a = unicodedata.normalize("NFC", str(raw_a)).strip()
        if not a:
            continue
        low = a.lower()
        if low in ("yes", "no") or low in seen:
            continue
        seen.add(low)
        left_b = r"(?<![A-Za-z0-9])" if a[0].isalnum() else ""
        right_b = r"(?![A-Za-z0-9])" if a[-1].isalnum() else ""
        pats.append(re.compile(left_b + re.escape(a) + right_b, flags=re.IGNORECASE))
    return pats


def _text_matches_any_regex(text: str, pats: Sequence[re.Pattern[str]]) -> bool:
    for p in pats:
        if p.search(text) is not None:
            return True
    return False


def _find_all_word_boundary_spans(text: str, answers: Sequence[str]) -> list[tuple[int, int]]:
    """Find all non-overlapping word-boundary char spans of `answers` (preferring primary answer first)."""
    spans: list[tuple[int, int]] = []
    for pat in _compile_answer_regexes(answers):
        for m in pat.finditer(text):
            spans.append((m.start(), m.end()))
        if spans:
            break
    if not spans:
        # Try aliases even if primary failed
        for pat in _compile_answer_regexes(answers[1:]):
            for m in pat.finditer(text):
                spans.append((m.start(), m.end()))
            if spans:
                break
    spans.sort()
    dedup: list[tuple[int, int]] = []
    for s, e in spans:
        if not dedup or s >= dedup[-1][1]:
            dedup.append((s, e))
    return dedup


def _split_longbench_passages(raw_ctx: str) -> list[str]:
    """Split a LongBench v1 `2wikimqa`/`hotpotqa` context into clean individual passages (stripping `Passage N:` headers)."""
    ctx = _sanitize_haystack_text(raw_ctx).strip()
    parts = _PASSAGE_HDR_RE.split(ctx)
    passages = [p.strip() for p in parts if p.strip()]
    assert len(passages) >= 1, "Failed to split LongBench context into passages"
    return passages


def _extract_passage_title(passage: str) -> str:
    first = passage.splitlines()[0].strip() if passage.splitlines() else ""
    return first[:120]


def _write_sha256sums_and_manifest(
    out_dir: Path,
    files: Sequence[Path],
    manifest: dict[str, Any],
) -> dict[str, Any]:
    sha_map: dict[str, str] = {}
    sha_lines: list[str] = []
    for fp in files:
        rel = str(fp.relative_to(out_dir))
        d = _sha256_file(fp)
        sha_map[rel] = d
        sha_lines.append(f"{d}  {rel}")
    (out_dir / "SHA256SUMS").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")
    manifest["sha256sums"] = sha_map
    mpath = out_dir / "manifest.json"
    tmp = mpath.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(mpath)
    return manifest


def _base_repro_meta(schema_version: str, command_str: str, seed: int, wall_sec: float) -> dict[str, Any]:
    import transformers as _tf

    return {
        "schema_version": schema_version,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "training_ready": True,
        "command": command_str,
        "cwd": str(Path.cwd()),
        "git_commit": resolve_git_commit(_REPO_ROOT),
        "code_sha256": compute_code_sha256(
            [Path(__file__).resolve(), _REPO_ROOT / "scripts/data/build_p20_16k_dataset.py"]
        ),
        "conda_env": detect_conda_env(),
        "python_executable": sys.executable,
        "package_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "transformers": _tf.__version__,
        },
        "hostname": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", "unknown"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "gpu_info": [],
        "base_model_id": MODEL_ID,
        "base_model_sha": resolve_local_model_sha(),
        "seed": seed,
        "wall_time_sec": round(wall_sec, 3),
    }


# ==============================================================================
# Exp-C: Gold-Paragraph-Only MuSiQue-800 (`data/exp_c_gold_only/`)
# ==============================================================================


def build_exp_c_gold_only(
    out_dir: Path,
    v2_mus800_path: Path,
    seed: int = 42,
    command_str: str = "",
) -> dict[str, Any]:
    """Build `data/exp_c_gold_only/musique_gold_only_800.jsonl` preserving exact v2 relative gold paragraph order."""
    t0 = time.monotonic()
    assert out_dir.resolve() not in FORBIDDEN_OUT_DIRS, f"Forbidden output dir: {out_dir}"
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    im_end_id = tok.encode(IM_END, add_special_tokens=False)[0]
    think_close_ids = tok.encode("<think>\n\n</think>\n\n", add_special_tokens=False)

    dev_by_id: dict[str, dict[str, Any]] = {}
    with MUSIQUE_DEV_PATH.open("r", encoding="utf-8") as f:
        for ln in f:
            o = json.loads(ln)
            dev_by_id[o["id"]] = o

    v2_rows = [json.loads(ln) for ln in v2_mus800_path.read_text(encoding="utf-8").splitlines()]
    assert len(v2_rows) == 800, f"Expected 800 rows in {v2_mus800_path}, got {len(v2_rows)}"

    out_rows: list[dict[str, Any]] = []
    seq_lens: list[int] = []
    hop_counts: Counter[int] = Counter()
    cluster_ids: set[str] = set()

    for idx, r in enumerate(v2_rows):
        mid = str(r["musique_dev_id"])
        raw = dev_by_id[mid]
        pmap = {int(p["idx"]): p for p in raw["paragraphs"]}
        qd = raw["question_decomposition"]
        assert len(qd) == int(r["hops"]) == len(r["gold_answer_token_spans"])

        # Determine exact relative order of unique supporting paragraphs inside musique_16k_800.jsonl
        # using each supporting paragraph's earliest hop token span position in v2_rows[idx]!
        sup_first_pos: dict[int, int] = {}
        for h_i, st in enumerate(qd):
            pidx = int(st["paragraph_support_idx"])
            tok_pos = int(r["gold_answer_token_spans"][h_i][0])
            if pidx not in sup_first_pos or tok_pos < sup_first_pos[pidx]:
                sup_first_pos[pidx] = tok_pos
        ordered_sup_idxs = sorted(sup_first_pos.keys(), key=lambda pi: sup_first_pos[pi])

        # Cross-verify exact relative order against decoded v2 text
        v2_txt = tok.decode(r["input_ids"], skip_special_tokens=False)
        prev_cpos = -1
        ordered_paras: list[tuple[int, str, str]] = []
        for pidx in ordered_sup_idxs:
            p = pmap[pidx]
            title = _sanitize_haystack_text(p.get("title", "")).strip()
            body = _sanitize_haystack_text(p.get("paragraph_text", ""))
            # Locate sanitized body inside v2_txt to assert exact order consistency
            cpos = v2_txt.find(body)
            assert cpos >= 0, f"{r['row_id']}: supporting body not found in v2 text"
            assert cpos > prev_cpos, f"{r['row_id']}: relative order mismatch ({cpos} <= {prev_cpos})"
            prev_cpos = cpos
            ordered_paras.append((pidx, title, body))

        header = "<|im_start|>user\n" + r["opener_str"] + r["jitter_str"]
        question = unicodedata.normalize("NFC", str(r["question"]).strip())
        answer = unicodedata.normalize("NFC", str(r["answer"]).strip())
        # Match exact musique_16k_800 prompt suffix (`\n\n\n\nQuery: ...\nBrief reply only.`)
        q_text = f"\n\nQuery: {question}\nBrief reply only."
        suffix_text = q_text + ASSISTANT_PREFIX + answer + IM_END

        parts: list[str] = [header]
        cursor = len(header)
        sup_body_bounds: dict[int, tuple[int, int, str]] = {}
        sup_para_bounds: dict[int, tuple[int, int]] = {}
        for pidx, title, body in ordered_paras:
            ps = cursor
            if title:
                parts.append(title + "\n")
                cursor += len(title) + 1
            bs = cursor
            parts.append(body)
            cursor += len(body)
            be = cursor
            parts.append("\n\n")
            cursor += 2
            sup_body_bounds[pidx] = (bs, be, body)
            sup_para_bounds[pidx] = (ps, be)

        # Notice front ends with `\n\n` and q_text starts with `\n\nQuery:` -> identical `\n\n\n\nQuery:`!
        full_text = "".join(parts) + suffix_text
        full_ids = tok.encode(full_text, add_special_tokens=False)
        assert tok.decode(full_ids, skip_special_tokens=False) == full_text, f"{r['row_id']}: round-trip mismatch"

        prompt_text = full_text[: len(full_text) - len(answer + IM_END)]
        prompt_ids = tok.encode(prompt_text, add_special_tokens=False)
        assert full_ids[: len(prompt_ids)] == prompt_ids, f"{r['row_id']}: prompt/answer BPE mismatch"
        labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids) :]
        sup_ids = [t for t, l in zip(full_ids, labels) if l != -100]
        assert sup_ids and sup_ids[-1] == im_end_id
        first_sup = next(i for i, l in enumerate(labels) if l != -100)
        assert full_ids[first_sup - len(think_close_ids) : first_sup] == think_close_ids

        enc = tok(full_text, add_special_tokens=False, return_offsets_mapping=True)
        offsets = enc["offset_mapping"]
        assert enc["input_ids"] == full_ids

        s_k = compute_s_k(len(prompt_ids), TAIL_WINDOW)
        max_blk_prompt = max(MIN_BLK, (len(prompt_ids) - 1) // R_BLOCK)

        hop_tok_spans: list[tuple[int, int]] = []
        hop_answers: list[str] = []
        for st in qd:
            pidx = int(st["paragraph_support_idx"])
            bs, be, body = sup_body_bounds[pidx]
            h_ans = unicodedata.normalize("NFC", st["answer"])
            rs, re_ = find_answer_char_span_in_body(body, h_ans)
            ts, te = char_span_to_token_span(offsets, bs + rs, bs + re_)
            assert te <= len(prompt_ids)
            hop_tok_spans.append((ts, te))
            hop_answers.append(h_ans)

        gold_blocks, hop_blocks = select_capped_gold_microblocks(
            hop_tok_spans, max_legal_block=max_blk_prompt, expand_radius=1, cap=MAX_GOLD_BLOCKS
        )
        para_blocks_set: set[int] = set(gold_blocks)
        for ps, pe in sup_para_bounds.values():
            pts, pte = char_span_to_token_span(offsets, ps, pe)
            bs_blk = max(MIN_BLK, pts // R_BLOCK)
            be_blk = min(max_blk_prompt, max(pts, pte - 1) // R_BLOCK)
            if bs_blk <= be_blk:
                para_blocks_set.update(range(bs_blk, be_blk + 1))
        gold_para_blocks = sorted(para_blocks_set)

        # Verify every hop answer appears in decoded gold_hop_microblocks
        for blks, h_ans in zip(hop_blocks, hop_answers):
            sl = [t for b in sorted(blks) for t in full_ids[b * R_BLOCK : (b + 1) * R_BLOCK]]
            assert _norm_ans_str(h_ans) in _norm_ans_str(tok.decode(sl, skip_special_tokens=False))

        out_row = {
            "row_id": r["row_id"],
            "bucket": "eval_musique_gold_only",
            "bucket_name": "eval_musique_gold_only_800",
            "is_forked": False,
            "seq_len": len(full_ids),
            "prompt_len": len(prompt_ids),
            "s_k": s_k,
            "hops": int(r["hops"]),
            "num_gold_paragraphs": len(ordered_paras),
            "truncated": False,
            "question": question,
            "answer": answer,
            "answer_aliases": list(r["answer_aliases"]),
            "musique_dev_id": mid,
            "cluster_id": str(r["cluster_id"]),
            "opener_id": int(r["opener_id"]),
            "opener_str": r["opener_str"],
            "jitter_str": r["jitter_str"],
            "jitter_shift": int(r["jitter_shift"]),
            "input_ids": full_ids,
            "labels": labels,
            "gold_answer_token_spans": [list(sp) for sp in hop_tok_spans],
            "gold_microblocks": gold_blocks,
            "gold_hop_microblocks": hop_blocks,
            "gold_para_microblocks": gold_para_blocks,
            "hop_answers": hop_answers,
        }
        out_rows.append(out_row)
        seq_lens.append(len(full_ids))
        hop_counts[int(r["hops"])] += 1
        cluster_ids.add(str(r["cluster_id"]))

    assert len(out_rows) == 800
    assert len(cluster_ids) == 327
    assert dict(hop_counts) == {2: 414, 3: 251, 4: 135}

    out_jsonl = out_dir / "musique_gold_only_800.jsonl"
    tmp_j = out_jsonl.with_suffix(".jsonl.tmp")
    with tmp_j.open("w", encoding="utf-8") as f:
        for row in out_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp_j.replace(out_jsonl)

    manifest = _base_repro_meta("loopattn.exp_c_gold_only_manifest.v1", command_str, seed, time.monotonic() - t0)
    manifest["source_eval"] = str(v2_mus800_path)
    manifest["counts"] = {
        "rows": len(out_rows),
        "connected_component_clusters": len(cluster_ids),
        "hop_distribution": {str(k): int(v) for k, v in sorted(hop_counts.items())},
        "truncated_rows": 0,
        "seq_len_min": int(min(seq_lens)),
        "seq_len_median": int(sorted(seq_lens)[len(seq_lens) // 2]),
        "seq_len_mean": round(float(np.mean(seq_lens)), 1),
        "seq_len_max": int(max(seq_lens)),
        "gold_para_order_verified_vs_v2_16k": True,
    }
    _write_sha256sums_and_manifest(out_dir, [out_jsonl], manifest)
    print(
        f"[Exp-C] Built & verified {out_jsonl} ({len(out_rows)} rows, C={len(cluster_ids)}, "
        f"len min/med/max={min(seq_lens)}/{sorted(seq_lens)[400]}/{max(seq_lens)}, 0 trunc) "
        f"in {manifest['wall_time_sec']}s",
        flush=True,
    )
    return manifest


# ==============================================================================
# Exp-A: 64K Arena Headroom Census Eval Sets (`data/exp_a_64k_eval/`)
# ==============================================================================

_MP_EXP_A_SHARED: dict[str, Any] = {}
_MP_EXP_A_TOK: PreTrainedTokenizerBase | None = None


def _mp_exp_a_init() -> None:
    global _MP_EXP_A_TOK
    _MP_EXP_A_TOK = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)


def _load_clean_wiki_distractor_pool(
    forbidden_sh: FastShingleIndex,
    forbidden_hashes: set[str],
) -> list[tuple[str, str, str, int]]:
    """Build large clean Wikipedia paragraph pool `(hash, title, body, approx_toks)` with 0 overlap against Exp-A gold/orig."""
    pool: list[tuple[str, str, str, int]] = []
    seen_h: set[str] = set()
    for src_path in (MUSIQUE_DEV_PATH, MUSIQUE_TRAIN_PATH):
        with src_path.open("r", encoding="utf-8") as f:
            for ln in f:
                o = json.loads(ln)
                for p in o["paragraphs"]:
                    raw_b = p.get("paragraph_text", "")
                    if len(raw_b) < 120:
                        continue
                    h = norm_para_hash(raw_b)
                    if h in seen_h or h in forbidden_hashes:
                        continue
                    seen_h.add(h)
                    body = _clean_para_body(raw_b)
                    title = _sanitize_haystack_text(p.get("title", "")).strip()
                    if len(body) < 120:
                        continue
                    if forbidden_sh.has_overlap(body) or (title and forbidden_sh.has_overlap(title + " " + body)):
                        continue
                    # Fast char->tok estimate (~4.1 chars/tok) to speed sampling before exact token alignment
                    est_toks = max(25, (len(title) + len(body) + 8) // 4)
                    pool.append((h, title, body, est_toks))
    return pool


def _worker_musique_64k(arg: tuple[int, dict[str, Any], int]) -> dict[str, Any]:
    """Assemble one exact 65,536-token clean `MuSiQue-64K` row with uniform gold placement & pure distractor tail."""
    idx, spec, rseed = arg
    assert _MP_EXP_A_TOK is not None
    tok = _MP_EXP_A_TOK
    dist_pool: list[tuple[str, str, str, int]] = _MP_EXP_A_SHARED["dist_pool"]
    n_pool = len(dist_pool)
    rng = random.Random(rseed)

    row_id: str = spec["row_id"]
    question = unicodedata.normalize("NFC", spec["question"].strip())
    answer = unicodedata.normalize("NFC", spec["answer"].strip())
    aliases: list[str] = list(spec["answer_aliases"])
    ans_pats = _compile_answer_regexes([answer, *aliases])

    # Cluster-wide forbidden hashes & titles so NO distractor matches any gold paragraph in the same cluster
    forbidden_hashes: set[str] = set(spec["cluster_gold_hashes"])
    forbidden_titles: set[str] = set(spec["cluster_gold_titles"])

    sup_paras: list[dict[str, Any]] = []
    for p in spec["sup_paras"]:
        b = _clean_para_body(p["body"])
        t = _sanitize_haystack_text(p["title"]).strip()
        forbidden_hashes.add(norm_para_hash(b))
        if t:
            forbidden_titles.add(t.lower())
        sup_paras.append({"orig_idx": p["orig_idx"], "title": t, "body": b, "is_support": True})

    q_text = f"\n\nQuery: {question}\nBrief reply only."
    suffix_text = q_text + ASSISTANT_PREFIX + answer + IM_END
    suffix_ids = tok.encode(suffix_text, add_special_tokens=False)

    header = "<|im_start|>user\n" + spec["opener_str"] + spec["jitter_str"]
    header_toks = len(tok.encode(header, add_special_tokens=False))

    def _sample_clean_dist(need_toks: int, min_body_chars: int = 120) -> list[dict[str, Any]]:
        out_d: list[dict[str, Any]] = []
        acc = 0
        tries = 0
        while acc < need_toks and tries < 80_000:
            tries += 1
            h, dt, db, est = dist_pool[rng.randrange(n_pool)]
            if len(db) < min_body_chars:
                continue
            if h in forbidden_hashes or (dt and dt.lower() in forbidden_titles):
                continue
            if ans_pats and (_text_matches_any_regex(db, ans_pats) or (dt and _text_matches_any_regex(dt, ans_pats))):
                continue
            forbidden_hashes.add(h)
            if dt:
                forbidden_titles.add(dt.lower())
            out_d.append({"orig_idx": -1, "title": dt, "body": db, "is_support": False})
            acc += est
        return out_d

    # Reserve pure-distractor tail >= TAIL_WINDOW + W_LOCAL + 256 tokens (>= 3 paragraphs)
    tail_min_toks = TAIL_WINDOW + W_LOCAL + 256
    tail_paras = _sample_clean_dist(tail_min_toks + 300)
    assert len(tail_paras) >= 3
    tail_text = "".join(_fmt_musique_para(p["title"], p["body"]) for p in tail_paras)
    tail_toks = len(tok.encode(tail_text, add_special_tokens=False))
    while tail_toks < tail_min_toks:
        more = _sample_clean_dist(400)
        assert more
        tail_paras.extend(more)
        tail_text = "".join(_fmt_musique_para(p["title"], p["body"]) for p in tail_paras)
        tail_toks = len(tok.encode(tail_text, add_special_tokens=False))
    # Keep tail compact (~1,400–2,000 tokens, always >= 3 paragraphs & >= tail_min_toks)
    while len(tail_paras) > 3:
        cand_txt = "".join(_fmt_musique_para(p["title"], p["body"]) for p in tail_paras[1:])
        cand_toks = len(tok.encode(cand_txt, add_special_tokens=False))
        if cand_toks >= tail_min_toks:
            tail_paras = tail_paras[1:]
            tail_text = cand_txt
            tail_toks = cand_toks
        else:
            break

    # Budget for front paragraphs (leaves ~600–1,200 tokens for exact alignment filler right before tail)
    sup_toks = sum(len(tok.encode(_fmt_musique_para(p["title"], p["body"]), add_special_tokens=False)) for p in sup_paras)
    budget_front = SEQ_LEN_64K - header_toks - len(suffix_ids) - tail_toks - 700
    front_dists = _sample_clean_dist(max(1000, budget_front - sup_toks + 4000))

    # Measure front_dists in bulk by encoding chunks so assembly is fast and exact
    kept_dists: list[dict[str, Any]] = []
    # Quick batch encode of candidate distractor texts
    dist_strs = [_fmt_musique_para(p["title"], p["body"]) for p in front_dists]
    dist_tok_lens = [len(ids) for ids in tok(dist_strs, add_special_tokens=False)["input_ids"]]
    acc_toks = sup_toks
    filler_candidates: list[dict[str, Any]] = []
    for p, tl in zip(front_dists, dist_tok_lens):
        if acc_toks + tl <= budget_front:
            kept_dists.append(p)
            acc_toks += tl
        else:
            filler_candidates.append(p)

    # Uniform placement of gold paragraphs across the entire 64K front pool!
    assembled_front = sup_paras + kept_dists
    rng.shuffle(assembled_front)

    front_parts: list[str] = [header]
    cursor = len(header)
    sup_body_bounds: dict[int, tuple[int, int, str]] = {}
    sup_para_bounds: dict[int, tuple[int, int]] = {}
    for p in assembled_front:
        ps = cursor
        t = p["title"].strip()
        if t:
            front_parts.append(t + "\n")
            cursor += len(t) + 1
        bs = cursor
        front_parts.append(p["body"])
        cursor += len(p["body"])
        be = cursor
        front_parts.append("\n\n")
        cursor += 2
        if p["is_support"]:
            sup_body_bounds[p["orig_idx"]] = (bs, be, p["body"])
            sup_para_bounds[p["orig_idx"]] = (ps, be)
    front_text = "".join(front_parts)

    front_toks = len(tok.encode(front_text, add_special_tokens=False))
    need_filler_toks = SEQ_LEN_64K - front_toks - tail_toks - len(suffix_ids)
    assert need_filler_toks >= 80, f"{row_id}: need_filler_toks={need_filler_toks} too small"

    filler_chunks = [_fmt_musique_para(p["title"], p["body"]) for p in filler_candidates]
    if len(tok.encode("".join(filler_chunks), add_special_tokens=False)) < need_filler_toks + 256:
        extra_f = _sample_clean_dist(need_filler_toks + 1000, min_body_chars=200)
        filler_chunks.extend(_fmt_musique_para(p["title"], p["body"]) for p in extra_f)
    filler_text = "".join(filler_chunks)

    full_text, full_ids = trim_text_to_exact_tokens(
        tok,
        front_text,
        filler_text,
        "\n\n" + tail_text + suffix_text,
        target_tokens=SEQ_LEN_64K,
    )
    assert len(full_ids) == SEQ_LEN_64K and tok.decode(full_ids, skip_special_tokens=False) == full_text

    prompt_text = full_text[: len(full_text) - len(answer + IM_END)]
    prompt_ids = tok.encode(prompt_text, add_special_tokens=False)
    assert full_ids[: len(prompt_ids)] == prompt_ids
    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids) :]

    s_k = compute_s_k(len(prompt_ids), TAIL_WINDOW)
    max_legal_block = (s_k - W_LOCAL - 1) // R_BLOCK

    enc = tok(full_text, add_special_tokens=False, return_offsets_mapping=True)
    offsets = enc["offset_mapping"]
    assert enc["input_ids"] == full_ids

    hop_tok_spans: list[tuple[int, int]] = []
    hop_answers: list[str] = []
    for h in spec["hop_info"]:
        sup_idx = h["support_orig_idx"]
        bs, be, body = sup_body_bounds[sup_idx]
        h_ans = unicodedata.normalize("NFC", h["answer"])
        rs, re_ = find_answer_char_span_in_body(body, h_ans)
        ts, te = char_span_to_token_span(offsets, bs + rs, bs + re_)
        assert te <= s_k - W_LOCAL, f"{row_id}: hop token {te} >= s_k - W_LOCAL ({s_k - W_LOCAL})"
        hop_tok_spans.append((ts, te))
        hop_answers.append(h_ans)

    gold_blocks, hop_blocks = select_capped_gold_microblocks(
        hop_tok_spans, max_legal_block=max_legal_block, expand_radius=1, cap=MAX_GOLD_BLOCKS
    )
    para_blocks_set: set[int] = set(gold_blocks)
    for ps, pe in sup_para_bounds.values():
        pts, pte = char_span_to_token_span(offsets, ps, pe)
        assert pte <= s_k - W_LOCAL, f"{row_id}: gold para end {pte} >= s_k - W_LOCAL"
        bs_blk = max(MIN_BLK, pts // R_BLOCK)
        be_blk = min(max_legal_block, max(pts, pte - 1) // R_BLOCK)
        if bs_blk <= be_blk:
            para_blocks_set.update(range(bs_blk, be_blk + 1))
    gold_para_blocks = sorted(para_blocks_set)

    # Verify microblock invariants & normalized hop answers
    assert 1 <= len(gold_blocks) <= MAX_GOLD_BLOCKS
    assert set(gold_blocks).issubset(para_blocks_set)
    assert all(MIN_BLK <= b <= max_legal_block for b in gold_para_blocks)
    for blks, h_ans in zip(hop_blocks, hop_answers):
        sl = [t for b in sorted(blks) for t in full_ids[b * R_BLOCK : (b + 1) * R_BLOCK]]
        assert _norm_ans_str(h_ans) in _norm_ans_str(tok.decode(sl, skip_special_tokens=False))

    # Track normalized relative positions of gold paragraphs across the 64K window for uniform-placement audit
    gold_rel_positions = [round(pts / len(prompt_ids), 4) for pts, _ in hop_tok_spans]

    return {
        "row_id": row_id,
        "bucket": "eval_musique_64k",
        "bucket_name": "eval_musique_64k_400",
        "is_forked": False,
        "seq_len": SEQ_LEN_64K,
        "prompt_len": len(prompt_ids),
        "s_k": s_k,
        "hops": len(hop_answers),
        "truncated": False,
        "question": question,
        "answer": answer,
        "answer_aliases": aliases,
        "musique_dev_id": spec["musique_dev_id"],
        "cluster_id": spec["cluster_id"],
        "last_3_paragraphs_pure_distractors": True,
        "num_tail_pure_distractors": len(tail_paras),
        "opener_id": spec["opener_id"],
        "opener_str": spec["opener_str"],
        "jitter_str": spec["jitter_str"],
        "jitter_shift": spec["jitter_shift"],
        "input_ids": full_ids,
        "labels": labels,
        "gold_answer_token_spans": [list(sp) for sp in hop_tok_spans],
        "gold_microblocks": gold_blocks,
        "gold_hop_microblocks": hop_blocks,
        "gold_para_microblocks": gold_para_blocks,
        "gold_rel_positions": gold_rel_positions,
        "hop_answers": hop_answers,
    }


def _worker_longbench_64k(arg: tuple[int, dict[str, Any], int]) -> dict[str, Any]:
    """Assemble one exact 65,536-token clean `LongBench-64K` (`2wikimqa` or `hotpotqa`) row with uniform interleaving."""
    idx, spec, rseed = arg
    assert _MP_EXP_A_TOK is not None
    tok = _MP_EXP_A_TOK
    dist_pool: list[tuple[str, str, str, int]] = _MP_EXP_A_SHARED["dist_pool"]
    n_pool = len(dist_pool)
    rng = random.Random(rseed)

    dataset_name: str = spec["dataset"]
    id_pref = "EVAL_LB2WIKI" if dataset_name == "2wikimqa" else "EVAL_LBHOTPOT"
    row_id = f"{id_pref}_{idx:04d}"
    question = unicodedata.normalize("NFC", spec["question"].strip())
    answer = unicodedata.normalize("NFC", spec["answer"].strip())
    aliases: list[str] = list(spec["answer_aliases"])
    orig_passages: list[str] = list(spec["orig_passages"])

    ans_pats = _compile_answer_regexes([answer, *aliases])
    forbidden_hashes: set[str] = set(spec["orig_hashes"])
    forbidden_titles: set[str] = {t.lower() for t in spec["orig_titles"] if t}

    opener_idx = 0
    opener_str = NATURAL_OPENERS[opener_idx]  # "Context:\n"
    header = "<|im_start|>user\n" + opener_str
    q_suffix = f"\n\nQuestion: {question}\nAnswer concisely with only the final answer." + ASSISTANT_PREFIX
    suffix_text = q_suffix + answer + IM_END
    header_toks = len(tok.encode(header, add_special_tokens=False))
    suffix_toks = len(tok.encode(suffix_text, add_special_tokens=False))

    def _sample_clean_dist(need_toks: int, min_body_chars: int = 120) -> list[str]:
        out_d: list[str] = []
        acc = 0
        tries = 0
        while acc < need_toks and tries < 80_000:
            tries += 1
            h, dt, db, est = dist_pool[rng.randrange(n_pool)]
            if len(db) < min_body_chars:
                continue
            if h in forbidden_hashes or (dt and dt.lower() in forbidden_titles):
                continue
            if ans_pats and (_text_matches_any_regex(db, ans_pats) or (dt and _text_matches_any_regex(dt, ans_pats))):
                continue
            forbidden_hashes.add(h)
            if dt:
                forbidden_titles.add(dt.lower())
            out_d.append(f"{dt}\n{db}" if dt else db)
            acc += est + 4
        return out_d

    # Reserve pure-distractor tail >= TAIL_WINDOW + W_LOCAL + 256 tokens (>= 3 passages)
    tail_min_toks = TAIL_WINDOW + W_LOCAL + 256
    tail_passages = _sample_clean_dist(tail_min_toks + 300)
    assert len(tail_passages) >= 3
    while len(tok.encode("\n\n".join(f"Passage 999:\n{p}" for p in tail_passages), add_special_tokens=False)) < tail_min_toks:
        tail_passages.extend(_sample_clean_dist(400))
    while len(tail_passages) > 3:
        cand = tail_passages[1:]
        if len(tok.encode("\n\n".join(f"Passage 999:\n{p}" for p in cand), add_special_tokens=False)) >= tail_min_toks:
            tail_passages = cand
        else:
            break

    # Encode original passages (with generous overhead for `Passage N:\n` + `\n\n`)
    orig_tok_lens = [len(ids) + 8 for ids in tok(orig_passages, add_special_tokens=False)["input_ids"]]
    orig_toks = sum(orig_tok_lens)
    tail_est_toks = len(tok.encode("".join(f"Passage 999:\n{p}\n\n" for p in tail_passages), add_special_tokens=False))
    budget_front = SEQ_LEN_64K - header_toks - suffix_toks - tail_est_toks - 700
    assert orig_toks < budget_front, f"{row_id}: orig_toks={orig_toks} >= budget_front={budget_front}"

    front_dists = _sample_clean_dist(budget_front - orig_toks + 4000)
    dist_tok_lens = [len(ids) + 8 for ids in tok(front_dists, add_special_tokens=False)["input_ids"]]
    kept_dists: list[str] = []
    filler_dists: list[str] = []
    acc_toks = orig_toks
    for p, tl in zip(front_dists, dist_tok_lens):
        if acc_toks + tl <= budget_front:
            kept_dists.append(p)
            acc_toks += tl
        else:
            filler_dists.append(p)

    # Uniformly interleave original passages across the entire front distractor pool (preserving relative order!)
    # Divide `len(kept_dists) + 1` slots uniformly across the `m` original passages with small jitter -> uniform 0..1!
    m_orig = len(orig_passages)
    n_dist = len(kept_dists)
    bins = [0] * (m_orig + 1)
    # Assign each distractor uniformly at random to one of the (m_orig + 1) gaps -> Beta/Uniform order stats!
    for _ in range(n_dist):
        bins[rng.randrange(m_orig + 1)] += 1
    assembled_front: list[tuple[bool, str]] = []  # (is_orig, text)
    d_ptr = 0
    for g_i in range(m_orig):
        for _ in range(bins[g_i]):
            assembled_front.append((False, kept_dists[d_ptr]))
            d_ptr += 1
        assembled_front.append((True, orig_passages[g_i]))
    while d_ptr < n_dist:
        assembled_front.append((False, kept_dists[d_ptr]))
        d_ptr += 1

    # Format EVERY passage identically with sequential `Passage 1:\n...\n\n` numbering (ZERO giveaway!)
    front_parts: list[str] = [header]
    cursor = len(header)
    orig_char_spans: list[tuple[int, int, str]] = []  # (ps, pe, passage_text)
    p_num = 1
    for is_orig, p_txt in assembled_front:
        ps = cursor
        hdr_p = f"Passage {p_num}:\n"
        p_num += 1
        front_parts.append(hdr_p)
        cursor += len(hdr_p)
        bs = cursor
        front_parts.append(p_txt)
        cursor += len(p_txt)
        pe = cursor
        front_parts.append("\n\n")
        cursor += 2
        if is_orig:
            orig_char_spans.append((ps, pe, p_txt))
    front_text = "".join(front_parts)

    # Single clean alignment filler passage numbered `Passage {p_num}:` (NO inner Passage headers!),
    # followed by strictly sequential `Passage {p_num + 1}..{p_num + len(tail_passages)}:` -> exact 1..M!
    filler_header = f"Passage {p_num}:\n"
    tail_start_num = p_num + 1
    tail_text = "".join(f"Passage {tail_start_num + j}:\n{p}\n\n" for j, p in enumerate(tail_passages))

    front_plus_hdr = front_text + filler_header
    front_toks = len(tok.encode(front_plus_hdr, add_special_tokens=False))
    tail_suffix = "\n\n" + tail_text.rstrip("\n") + suffix_text
    tail_suffix_toks = len(tok.encode(tail_suffix, add_special_tokens=False))
    need_filler = SEQ_LEN_64K - front_toks - tail_suffix_toks
    assert need_filler >= 60, f"{row_id}: need_filler={need_filler} too small for non-empty filler passage"

    if len(filler_dists) < 4:
        filler_dists.extend(_sample_clean_dist(2000, min_body_chars=200))
    # Strip any accidental "Passage N:" lines from filler bodies and join cleanly with single newline
    def _build_filler_body(chunks: Sequence[str]) -> str:
        clean_c = [re.sub(r"(?:^|\n)Passage\s+\d+:\s*", "\n", c).strip() for c in chunks if c.strip()]
        return "\n".join(clean_c)

    filler_body = _build_filler_body(filler_dists)
    while len(tok.encode(filler_body, add_special_tokens=False)) < need_filler + 256:
        filler_dists.extend(_sample_clean_dist(1500, min_body_chars=200))
        filler_body = _build_filler_body(filler_dists)

    full_text, full_ids = trim_text_to_exact_tokens(
        tok,
        front_plus_hdr,
        filler_body,
        tail_suffix,
        target_tokens=SEQ_LEN_64K,
    )
    assert len(full_ids) == SEQ_LEN_64K and tok.decode(full_ids, skip_special_tokens=False) == full_text

    # Assert strictly contiguous Passage 1..M numbering with ZERO skipped indices and ZERO empty headers!
    hdr_matches = re.findall(r"(?:^|\n)Passage (\d+):\n([^\n]*)", full_text)
    hdr_nums = [int(n) for n, _ in hdr_matches]
    assert hdr_nums == list(range(1, len(hdr_nums) + 1)), (
        f"{row_id}: non-contiguous Passage numbering (n={len(hdr_nums)}, tail={hdr_nums[-6:]})"
    )
    assert all(nxt.strip() != "" for _, nxt in hdr_matches), f"{row_id}: empty Passage header detected"

    prompt_text = full_text[: len(full_text) - len(answer + IM_END)]
    prompt_ids = tok.encode(prompt_text, add_special_tokens=False)
    assert full_ids[: len(prompt_ids)] == prompt_ids
    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids) :]

    s_k = compute_s_k(len(prompt_ids), TAIL_WINDOW)
    max_legal_block = (s_k - W_LOCAL - 1) // R_BLOCK

    enc = tok(full_text, add_special_tokens=False, return_offsets_mapping=True)
    offsets = enc["offset_mapping"]
    assert enc["input_ids"] == full_ids

    orig_ctx_blocks: set[int] = set()
    gold_blocks_set: set[int] = set()
    gold_para_blocks_set: set[int] = set()
    orig_rel_positions: list[float] = []
    all_answers = [answer, *aliases]
    is_yesno = answer.strip().lower() in ("yes", "no")

    for ps, pe, p_txt in orig_char_spans:
        pts, pte = char_span_to_token_span(offsets, ps, pe)
        assert pte <= s_k - W_LOCAL, f"{row_id}: orig passage end {pte} >= s_k - W_LOCAL"
        bs_p = max(MIN_BLK, pts // R_BLOCK)
        be_p = min(max_legal_block, max(pts, pte - 1) // R_BLOCK)
        p_blks = list(range(bs_p, be_p + 1))
        orig_ctx_blocks.update(p_blks)
        orig_rel_positions.append(round(pts / len(prompt_ids), 4))

        if not is_yesno:
            # Find word-boundary answer/alias spans inside the passage body (offset after `Passage N:\n`)
            body_start = pe - len(p_txt)
            ans_spans = _find_all_word_boundary_spans(p_txt, all_answers)
            if ans_spans:
                gold_para_blocks_set.update(p_blks)
                for rs, re_ in ans_spans:
                    ts, te = char_span_to_token_span(offsets, body_start + rs, body_start + re_)
                    # Clamp strictly inside THIS original passage's microblocks [bs_p, be_p] so
                    # gold_microblocks <= gold_para_microblocks <= orig_context_microblocks ALWAYS!
                    b0 = max(bs_p, ts // R_BLOCK - 1)
                    b1 = min(be_p, max(ts, te - 1) // R_BLOCK + 1)
                    for b in range(b0, b1 + 1):
                        gold_blocks_set.add(b)
                        gold_para_blocks_set.add(b)

    # Cap gold_microblocks cleanly at <= 64 blocks (256 tokens = ORACLE_256 budget) while guaranteeing
    # gold_microblocks <= gold_para_microblocks <= orig_context_microblocks!
    gold_blocks = sorted(gold_blocks_set)[:64]
    gold_para_blocks = sorted(gold_para_blocks_set & orig_ctx_blocks)
    orig_context_blocks = sorted(orig_ctx_blocks)
    assert set(gold_blocks).issubset(set(gold_para_blocks))
    assert set(gold_para_blocks).issubset(set(orig_context_blocks))
    assert all(MIN_BLK <= b <= max_legal_block for b in orig_context_blocks)
    assert all(MIN_BLK <= b <= max_legal_block for b in gold_para_blocks)

    return {
        "row_id": row_id,
        "bucket": f"eval_longbench_{dataset_name}_64k",
        "bucket_name": f"eval_longbench_{dataset_name}_64k_200",
        "dataset": dataset_name,
        "lb_id": spec["lb_id"],
        "cluster_id": spec["lb_id"],
        "is_forked": False,
        "seq_len": SEQ_LEN_64K,
        "prompt_len": len(prompt_ids),
        "s_k": s_k,
        "truncated": False,
        "is_yesno": is_yesno,
        "num_orig_passages": m_orig,
        "last_3_paragraphs_pure_distractors": True,
        "num_tail_pure_distractors": len(tail_passages),
        "question": question,
        "answer": answer,
        "answer_aliases": aliases,
        "opener_id": opener_idx,
        "opener_str": opener_str,
        "input_ids": full_ids,
        "labels": labels,
        "gold_microblocks": gold_blocks,
        "gold_para_microblocks": gold_para_blocks,
        "orig_context_microblocks": orig_context_blocks,
        "orig_rel_positions_min_med_max": [
            min(orig_rel_positions),
            sorted(orig_rel_positions)[len(orig_rel_positions) // 2],
            max(orig_rel_positions),
        ],
    }


def build_exp_a_64k_eval(
    out_dir: Path,
    v2_mus800_path: Path,
    seed: int = 202664,
    num_workers: int = 16,
    command_str: str = "",
) -> dict[str, Any]:
    """Build all 3 clean 64K Headroom Census eval sets (`musique_64k_400`, `2wikimqa_64k_200`, `hotpotqa_64k_200`)."""
    t0 = time.monotonic()
    assert out_dir.resolve() not in FORBIDDEN_OUT_DIRS, f"Forbidden output dir: {out_dir}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load matched_400 MuSiQue rows + raw MuSiQue dev + LongBench v1 2wikimqa & hotpotqa
    v2_m400 = [json.loads(ln) for ln in v2_mus800_path.read_text(encoding="utf-8").splitlines()[:400]]
    assert len(v2_m400) == 400
    m400_clusters = len({str(r["cluster_id"]) for r in v2_m400})
    m400_hops = Counter(int(r["hops"]) for r in v2_m400)
    assert m400_clusters == 221, f"Expected C=221 on matched_400, got {m400_clusters}"
    assert dict(m400_hops) == {2: 217, 3: 110, 4: 73}, f"Unexpected matched_400 hops: {dict(m400_hops)}"

    dev_by_id: dict[str, dict[str, Any]] = {}
    with MUSIQUE_DEV_PATH.open("r", encoding="utf-8") as f:
        for ln in f:
            o = json.loads(ln)
            dev_by_id[o["id"]] = o

    # Build global forbidden shingle & hash index across ALL Exp-A gold/orig contexts so distractors NEVER overlap!
    forbidden_sh = FastShingleIndex()
    forbidden_hashes: set[str] = set()

    # Cluster-level gold paragraph hashes & titles for MuSiQue-400
    cluster_gold_hashes: dict[str, set[str]] = defaultdict(set)
    cluster_gold_titles: dict[str, set[str]] = defaultdict(set)
    mus_specs_raw: list[dict[str, Any]] = []
    for r in v2_m400:
        cid = str(r["cluster_id"])
        raw = dev_by_id[str(r["musique_dev_id"])]
        pmap = {int(p["idx"]): p for p in raw["paragraphs"]}
        qd = raw["question_decomposition"]
        sup_idxs_ordered: list[int] = []
        seen_si: set[int] = set()
        for st in qd:
            pi = int(st["paragraph_support_idx"])
            if pi not in seen_si:
                seen_si.add(pi)
                sup_idxs_ordered.append(pi)
        sup_paras = []
        idx_map: dict[int, int] = {}
        for new_i, pi in enumerate(sup_idxs_ordered):
            p = pmap[pi]
            title = p.get("title", "")
            body = p.get("paragraph_text", "")
            h = norm_para_hash(body)
            forbidden_hashes.add(h)
            forbidden_sh.add_text(body)
            if title:
                forbidden_sh.add_text(title + " " + body)
                cluster_gold_titles[cid].add(title.strip().lower())
            cluster_gold_hashes[cid].add(h)
            idx_map[pi] = new_i
            sup_paras.append({"orig_idx": new_i, "title": title, "body": body})
        hop_info = [
            {"support_orig_idx": idx_map[int(st["paragraph_support_idx"])], "answer": st["answer"]}
            for st in qd
        ]
        mus_specs_raw.append(
            {
                "row_id": r["row_id"],
                "musique_dev_id": str(r["musique_dev_id"]),
                "cluster_id": cid,
                "hops": int(r["hops"]),
                "question": r["question"],
                "answer": r["answer"],
                "answer_aliases": list(r["answer_aliases"]),
                "opener_id": int(r["opener_id"]),
                "opener_str": r["opener_str"],
                "jitter_str": r["jitter_str"],
                "jitter_shift": int(r["jitter_shift"]),
                "sup_paras": sup_paras,
                "hop_info": hop_info,
            }
        )
    for sp in mus_specs_raw:
        cid = sp["cluster_id"]
        sp["cluster_gold_hashes"] = sorted(cluster_gold_hashes[cid])
        sp["cluster_gold_titles"] = sorted(cluster_gold_titles[cid])

    lb_specs_by_ds: dict[str, list[dict[str, Any]]] = {}
    for ds in ("2wikimqa", "hotpotqa"):
        specs: list[dict[str, Any]] = []
        with (LONGBENCH_V1_DATA_DIR / f"{ds}.jsonl").open("r", encoding="utf-8") as f:
            for ln in f:
                raw = json.loads(ln)
                q = _sanitize_haystack_text(raw["input"]).strip()
                answers = [unicodedata.normalize("NFC", str(a)).strip() for a in raw["answers"] if str(a).strip()]
                assert answers
                passages = _split_longbench_passages(raw["context"])
                orig_hashes: list[str] = []
                orig_titles: list[str] = []
                for p in passages:
                    forbidden_sh.add_text(p)
                    h = norm_para_hash(p)
                    forbidden_hashes.add(h)
                    orig_hashes.append(h)
                    orig_titles.append(_extract_passage_title(p))
                specs.append(
                    {
                        "dataset": ds,
                        "lb_id": str(raw["_id"]),
                        "question": q,
                        "answer": answers[0],
                        "answer_aliases": answers[1:],
                        "orig_passages": passages,
                        "orig_hashes": orig_hashes,
                        "orig_titles": orig_titles,
                    }
                )
        assert len(specs) == 200
        lb_specs_by_ds[ds] = specs

    n_forb_sh = forbidden_sh.finalize()
    t_pool = time.monotonic()
    dist_pool = _load_clean_wiki_distractor_pool(forbidden_sh, forbidden_hashes)
    assert len(dist_pool) >= 40_000, f"Clean Wikipedia distractor pool too small: {len(dist_pool)}"
    print(
        f"[Exp-A] Built clean Wikipedia distractor pool: {len(dist_pool):,} paragraphs "
        f"(0 overlap vs {n_forb_sh:,} gold/orig 13w shingles) in {time.monotonic()-t_pool:.1f}s",
        flush=True,
    )

    # 2. Parallel build of all 3 64K eval sets
    _MP_EXP_A_SHARED.clear()
    _MP_EXP_A_SHARED["dist_pool"] = dist_pool
    ctx_mp = mp.get_context("fork")
    t_gen = time.monotonic()
    with ctx_mp.Pool(processes=num_workers, initializer=_mp_exp_a_init) as pool:
        m_args = [(i, sp, seed * 100_000 + 10_000 + i) for i, sp in enumerate(mus_specs_raw)]
        mus_64k_rows = pool.map(_worker_musique_64k, m_args, chunksize=4)
        print(f"[Exp-A] Built musique_64k_400 in {time.monotonic()-t_gen:.1f}s", flush=True)

        t_2w = time.monotonic()
        w2_args = [(i, sp, seed * 100_000 + 20_000 + i) for i, sp in enumerate(lb_specs_by_ds["2wikimqa"])]
        lb_2wiki_64k_rows = pool.map(_worker_longbench_64k, w2_args, chunksize=4)
        print(f"[Exp-A] Built longbench_2wikimqa_64k_200 in {time.monotonic()-t_2w:.1f}s", flush=True)

        t_hp = time.monotonic()
        hp_args = [(i, sp, seed * 100_000 + 30_000 + i) for i, sp in enumerate(lb_specs_by_ds["hotpotqa"])]
        lb_hotpot_64k_rows = pool.map(_worker_longbench_64k, hp_args, chunksize=4)
        print(f"[Exp-A] Built longbench_hotpotqa_64k_200 in {time.monotonic()-t_hp:.1f}s", flush=True)
    _MP_EXP_A_SHARED.clear()

    # 3. Write all 3 JSONL files atomically
    mus_out = out_dir / "musique_64k_400.jsonl"
    lb2w_out = out_dir / "longbench_2wikimqa_64k_200.jsonl"
    lbhp_out = out_dir / "longbench_hotpotqa_64k_200.jsonl"
    for fp, rows in ((mus_out, mus_64k_rows), (lb2w_out, lb_2wiki_64k_rows), (lbhp_out, lb_hotpot_64k_rows)):
        tmp = fp.with_suffix(".jsonl.tmp")
        with tmp.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        tmp.replace(fp)

    # 4. Summary stats & SHA256SUMS + manifest.json
    mus_pos = [p for r in mus_64k_rows for p in r["gold_rel_positions"]]
    lb2w_nonempty = sum(1 for r in lb_2wiki_64k_rows if len(r["gold_microblocks"]) > 0)
    lbhp_nonempty = sum(1 for r in lb_hotpot_64k_rows if len(r["gold_microblocks"]) > 0)
    lb2w_med_pos = float(np.median([r["orig_rel_positions_min_med_max"][1] for r in lb_2wiki_64k_rows]))
    lbhp_med_pos = float(np.median([r["orig_rel_positions_min_med_max"][1] for r in lb_hotpot_64k_rows]))

    manifest = _base_repro_meta("loopattn.exp_a_64k_eval_manifest.v1", command_str, seed, time.monotonic() - t0)
    manifest["distractor_pool"] = {
        "source": "musique_dev + musique_train clean Wikipedia paragraphs",
        "clean_pool_size": len(dist_pool),
        "forbidden_13word_shingles": n_forb_sh,
        "zero_gold_orig_13word_overlap": True,
        "zero_answer_or_cluster_title_collision": True,
    }
    manifest["eval_sets"] = {
        "musique_64k_400": {
            "rows": len(mus_64k_rows),
            "seq_len": SEQ_LEN_64K,
            "connected_component_clusters": len({r["cluster_id"] for r in mus_64k_rows}),
            "hop_distribution": {str(k): int(v) for k, v in sorted(Counter(r["hops"] for r in mus_64k_rows).items())},
            "truncated_rows": 0,
            "gold_rel_pos_q25_q50_q75": [round(float(x), 3) for x in np.quantile(mus_pos, [0.25, 0.50, 0.75])],
            "gold_para_microblocks_median": int(np.median([len(r["gold_para_microblocks"]) for r in mus_64k_rows])),
        },
        "longbench_2wikimqa_64k_200": {
            "rows": len(lb_2wiki_64k_rows),
            "seq_len": SEQ_LEN_64K,
            "truncated_rows": 0,
            "yesno_rows": sum(1 for r in lb_2wiki_64k_rows if r["is_yesno"]),
            "nonempty_gold_microblocks_rows": lb2w_nonempty,
            "orig_passages_median_rel_pos": round(lb2w_med_pos, 3),
        },
        "longbench_hotpotqa_64k_200": {
            "rows": len(lb_hotpot_64k_rows),
            "seq_len": SEQ_LEN_64K,
            "truncated_rows": 0,
            "yesno_rows": sum(1 for r in lb_hotpot_64k_rows if r["is_yesno"]),
            "nonempty_gold_microblocks_rows": lbhp_nonempty,
            "orig_passages_median_rel_pos": round(lbhp_med_pos, 3),
        },
    }
    _write_sha256sums_and_manifest(out_dir, [mus_out, lb2w_out, lbhp_out], manifest)
    print(
        f"[Exp-A] ALL 3 64K EVAL SETS PASS in {manifest['wall_time_sec']}s! "
        f"mus400(C=221, q50={manifest['eval_sets']['musique_64k_400']['gold_rel_pos_q25_q50_q75']}), "
        f"2wiki(gold_mb={lb2w_nonempty}/200, med_pos={lb2w_med_pos:.3f}), "
        f"hotpot(gold_mb={lbhp_nonempty}/200, med_pos={lbhp_med_pos:.3f}) -> {out_dir}",
        flush=True,
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build zero-leak Option A eval sets (`Exp-C` gold-only & `Exp-A` 64K).")
    parser.add_argument("--only", choices=("exp_c", "exp_a", "all"), default="all")
    parser.add_argument("--v2-mus800", type=str, default=str(DEFAULT_V2_MUS800))
    parser.add_argument("--exp-c-dir", type=str, default=str(DEFAULT_EXP_C_DIR))
    parser.add_argument("--exp-a-dir", type=str, default=str(DEFAULT_EXP_A_DIR))
    parser.add_argument("--seed", type=int, default=202664)
    parser.add_argument("--num-workers", type=int, default=16)
    args = parser.parse_args()

    cmd_str = " ".join([sys.executable, *sys.argv])
    if args.only in ("exp_c", "all"):
        build_exp_c_gold_only(
            out_dir=Path(args.exp_c_dir),
            v2_mus800_path=Path(args.v2_mus800),
            seed=args.seed,
            command_str=cmd_str,
        )
    if args.only in ("exp_a", "all"):
        build_exp_a_64k_eval(
            out_dir=Path(args.exp_a_dir),
            v2_mus800_path=Path(args.v2_mus800),
            seed=args.seed,
            num_workers=args.num_workers,
            command_str=cmd_str,
        )


if __name__ == "__main__":
    main()
