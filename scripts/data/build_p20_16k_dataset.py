"""Build P2-0 16K Cleanroom Minimal Dataset (`data/p20_16k_v1/`) + MuSiQue cleanroom index.

Implements all P2 v3.2 Launch-Ready specs (`08_p2_master_plan.md` & `claude_opus55_xhigh_v31_review.md`):
  1. Training-side bidirectional cleanroom filter on r7 MuSiQue + MuSiQue-train distractor pool
     against MuSiQue dev (2,417) and LongBench v1 (musique/hotpotqa/2wikimqa, 600), saving
     `data/p20_16k_v1/musique_cleanroom_index.json` with exact per-hop answer character spans.
  2. Self-distilled R2 rows (150 rows) generated cleanly on GPU using Qwen/Qwen3.5-4B
     (`enable_thinking=False`, `max_new_tokens=768`, dropping truncated outputs lacking `<|im_end|>`),
     strictly excluding GSM8K and IFEval.
  3. Train set (`2,400` rows, strict 7:1 task:retention interleaving every 8 rows):
       - A1 (1,434 = 59.75%): PG19/GitHub train-cluster haystacks + D_out=4 chains (k=2:25%, 3..5:55%,
         6..8:20%) + 25% 2-input Join graphs, 4 entity-and-chain-disjoint QAs per 64-aligned prefix fork.
       - A2 (126 = 5.25%): cleanroom MuSiQue @ 16,384 tokens, last 3 paragraphs pure distractors,
         exact per-hop answer-span microblocks (±1 capped at <= 16).
       - A3 (180 = 7.50%): GitHub train-cluster code haystacks + injected 2..4 hop call/const chains @ 16,384.
       - A4 (360 = 15.00%): pure single-hop lookup & VT-k1 (1,024 competitors, zero 2-hop chains) @ 16,384.
       - R1 (150 = 6.25%): clean train-cluster PG19/GitHub native 16K LM windows @ 16,384.
       - R2 (150 = 6.25%): Qwen/Qwen3.5-4B self-distilled reasoning/math/code/instruction rows.
  4. Calibration eval sets (`data/p20_16k_v1/eval/`, physically disjoint clusters & eval entity pool):
       - `vt_final_800.jsonl`: 800 independent 16K graphs (k=2..8, ~114/hop) on PG19 val + eval_entities.
       - `musique_16k_256.jsonl`: 256 clean 16K MuSiQue dev items padded with dev-pool distractors.
       - `guardrails_200.jsonl`: 100 GSM8K + 100 IFEval items from local offline HF cache.
  5. Automated Gate 1-4 verification + `SHA256SUMS` + `manifest.json` (`training_ready: true`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import random
import re
import sys
import time
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoConfig, AutoTokenizer, PreTrainedTokenizerBase, Qwen3_5ForCausalLM

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# --- Read-only authoritative data paths ---
MODEL_ID = "Qwen/Qwen3.5-4B"
HF_CACHE = Path(os.environ.get("HF_HUB_CACHE", str(Path.home() / ".cache" / "huggingface" / "hub")))
MODEL_CACHE_DIR = HF_CACHE / "models--Qwen--Qwen3.5-4B"

_WORKSPACE_ROOT = _REPO_ROOT.parent
_RAW_DATA_ROOT = Path(os.environ.get("LOOPATTN_RAW_DATA_ROOT", str(_WORKSPACE_ROOT / "htree-m3-pretrain-data")))
_LB_PREP_ROOT = Path(
    os.environ.get(
        "LOOPATTN_LONGBENCH_ROOT",
        str(_WORKSPACE_ROOT / "scratch" / "session_20260929" / "base_switch_20261004" / "stage1_q34b" / "longbench_prep_20261006" / "data"),
    )
)

R7_CANDIDATES_PATH = _RAW_DATA_ROOT / "artifacts" / "processed" / "external_candidates_20260928_r7" / "candidates.jsonl"
MUSIQUE_RAW_DIR = _RAW_DATA_ROOT / "artifacts" / "raw" / "musique_official_20260912"
MUSIQUE_TRAIN_PATH = MUSIQUE_RAW_DIR / "musique_ans_v1.0_train.jsonl"
MUSIQUE_DEV_PATH = MUSIQUE_RAW_DIR / "musique_ans_v1.0_dev.jsonl"

LONGBENCH_V1_DATA_DIR = _LB_PREP_ROOT / "longbench_v1" / "data"
LONGBENCH_V2_PATH = _LB_PREP_ROOT / "longbench_v2" / "data.json"
PG19_POOL_CHUNKS_DIR = _RAW_DATA_ROOT / "artifacts" / "raw" / "opensource_pg19_pool_20260811" / "chunks"
GHREPOS_POOL_CHUNKS_DIR = _RAW_DATA_ROOT / "artifacts" / "raw" / "opensource_ghrepos_pool_20260811" / "chunks"
PG19_TEST_PARQUET = _REPO_ROOT / "data" / "pg19" / "data" / "test-00000-of-00001-29a571947c0b5ccc.parquet"

# --- Constants ---
SEQ_LEN = 16384
R_BLOCK = 4
N_SINK = 4
W_LOCAL = 64
TAIL_WINDOW = 1024
MAX_GOLD_BLOCKS = 16

WORD_RE = re.compile(r"[a-z0-9]+")
_RELATIONS: tuple[str, ...] = ("code", "key", "link", "tag")

# 12 verified exact 6-token ChatML headers (<|im_start|>, user, \n + 3 opener tokens -> tokens 0..5)
NATURAL_OPENERS: tuple[str, ...] = (
    "Context:\n",
    "Document:\n",
    "Reference:\n",
    "Archive:\n",
    "Please read\n",
    "Answer below\n",
    "Read this\n",
    "Review text\n",
    "Study text\n",
    "Inspect this\n",
    "Consider text\n",
    "Given text\n",
)

# Space/tab-only jitter candidates (STRICTLY NO '\n'!)
_JITTER_CANDIDATES: tuple[str, ...] = (
    "",
    " ",
    "\t",
    " \t",
    "\t ",
    " \t ",
    "\t \t",
    " \t \t",
    " \t \t ",
    "\t \t \t",
    " \t  \t",
    " \t \t \t",
    " \t  \t ",
    "\t \t  \t ",
    " \t \t \t ",
    "\t \t \t \t",
)

ASSISTANT_PREFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
IM_END = "<|im_end|>"


# ==============================================================================
# Fast Exact 13-Word Shingle Engine (Dual 64-bit Vectorized Rolling Hash)
# ==============================================================================

_WORD_HASH_CACHE: dict[str, tuple[int, int]] = {}
_P1 = np.uint64(0x9E3779B97F4A7C15)
_P2 = np.uint64(0xBF58476D1CE4E5B9)


def _word_u64_pair(w: str) -> tuple[int, int]:
    pair = _WORD_HASH_CACHE.get(w)
    if pair is None:
        d = hashlib.blake2b(w.encode("utf-8"), digest_size=16).digest()
        pair = (
            int.from_bytes(d[:8], "little", signed=False),
            int.from_bytes(d[8:], "little", signed=False),
        )
        _WORD_HASH_CACHE[w] = pair
    return pair


def norm_text_words(text: str) -> list[str]:
    return WORD_RE.findall(text.lower())


def norm_para_hash(text: str) -> str:
    return hashlib.sha1(" ".join(norm_text_words(text)).encode("utf-8")).hexdigest()


def compute_shingle_hashes_13(text: str) -> tuple[np.ndarray, np.ndarray]:
    """Return `(h1, h2)` uint64 arrays of 13-word shingle hashes for `text`."""
    words = norm_text_words(text)
    n = len(words)
    if n < 13:
        empty = np.empty(0, dtype=np.uint64)
        return empty, empty
    pairs = [_word_u64_pair(w) for w in words]
    a1 = np.fromiter((p[0] for p in pairs), dtype=np.uint64, count=n)
    a2 = np.fromiter((p[1] for p in pairs), dtype=np.uint64, count=n)
    m = n - 12
    h1 = np.zeros(m, dtype=np.uint64)
    h2 = np.zeros(m, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for k in range(13):
            h1 = h1 * _P1 + a1[k : k + m]
            h2 = h2 * _P2 + a2[k : k + m]
    return h1, h2


class FastShingleIndex:
    """Memory-efficient exact 13-word shingle membership index (128-bit composite hash)."""

    def __init__(self) -> None:
        self._h1_chunks: list[np.ndarray] = []
        self._h2_chunks: list[np.ndarray] = []
        self._sorted_h1: np.ndarray | None = None
        self._sorted_h2: np.ndarray | None = None

    def add_text(self, text: str) -> None:
        h1, h2 = compute_shingle_hashes_13(text)
        if h1.size > 0:
            self._h1_chunks.append(h1)
            self._h2_chunks.append(h2)
            self._sorted_h1 = None

    def finalize(self) -> int:
        if not self._h1_chunks:
            self._sorted_h1 = np.empty(0, dtype=np.uint64)
            self._sorted_h2 = np.empty(0, dtype=np.uint64)
            return 0
        all_h1 = np.concatenate(self._h1_chunks)
        all_h2 = np.concatenate(self._h2_chunks)
        order = np.argsort(all_h1, kind="mergesort")
        s1 = all_h1[order]
        s2 = all_h2[order]
        # Deduplicate identical (h1, h2) pairs
        keep = np.ones(s1.size, dtype=bool)
        if s1.size > 1:
            keep[1:] = (s1[1:] != s1[:-1]) | (s2[1:] != s2[:-1])
        self._sorted_h1 = np.ascontiguousarray(s1[keep])
        self._sorted_h2 = np.ascontiguousarray(s2[keep])
        self._h1_chunks.clear()
        self._h2_chunks.clear()
        return int(self._sorted_h1.size)

    def count_overlaps(self, text: str) -> int:
        if self._sorted_h1 is None:
            self.finalize()
        assert self._sorted_h1 is not None and self._sorted_h2 is not None
        if self._sorted_h1.size == 0:
            return 0
        h1, h2 = compute_shingle_hashes_13(text)
        if h1.size == 0:
            return 0
        idx = np.searchsorted(self._sorted_h1, h1)
        valid = idx < self._sorted_h1.size
        if not np.any(valid):
            return 0
        v_idx = idx[valid]
        v_h1 = h1[valid]
        v_h2 = h2[valid]
        m1 = self._sorted_h1[v_idx] == v_h1
        if not np.any(m1):
            return 0
        # Check exact h2 match (handle rare h1 collisions with small forward scan)
        hits = 0
        cand_pos = np.nonzero(m1)[0]
        for p in cand_pos:
            j = int(v_idx[p])
            target_h1 = v_h1[p]
            target_h2 = v_h2[p]
            while j < self._sorted_h1.size and self._sorted_h1[j] == target_h1:
                if self._sorted_h2[j] == target_h2:
                    hits += 1
                    break
                j += 1
        return hits

    def has_overlap(self, text: str) -> bool:
        return self.count_overlaps(text) > 0


# ==============================================================================
# Tokenizer / Opener / Jitter / Microblock Helpers
# ==============================================================================


def resolve_local_model_sha() -> str:
    ref_main = MODEL_CACHE_DIR / "refs" / "main"
    if ref_main.exists():
        return ref_main.read_text(encoding="utf-8").strip()
    return "unknown"


def align4_floor(x: int) -> int:
    return (x // 4) * 4


def align64_floor(x: int) -> int:
    return (x // 64) * 64


def compute_s_k(prompt_len: int, tail_window: int = TAIL_WINDOW) -> int:
    return align4_floor(max(68, prompt_len - tail_window))


def pick_opener_and_jitter(
    tok: PreTrainedTokenizerBase,
    body_preview: str,
    rng: random.Random,
    opener_idx: int | None = None,
    target_shift: int | None = None,
) -> tuple[int, str, str, int]:
    """Select an exact 6-token opener (`0..5`) and space/tab-only jitter (`0..3` tok shift at >=6)."""
    if opener_idx is None:
        opener_idx = rng.randrange(len(NATURAL_OPENERS))
    opener = NATURAL_OPENERS[opener_idx]
    if target_shift is None:
        target_shift = rng.randint(0, 3)

    header = "<|im_start|>user\n" + opener
    header_ids = tok.encode(header, add_special_tokens=False)
    assert len(header_ids) == 6, f"Opener {opener!r} produced {len(header_ids)} tokens != 6"

    preview = body_preview[:120]
    base_ids = tok.encode(header + preview, add_special_tokens=False)
    base_len = len(base_ids)

    for j in _JITTER_CANDIDATES:
        assert "\n" not in j and all(c in " \t" for c in j)
        cand_ids = tok.encode(header + j + preview, add_special_tokens=False)
        if cand_ids[:6] != header_ids:
            continue
        if len(cand_ids) - base_len == target_shift:
            return opener_idx, opener, j, target_shift

    # Fallback: pick any shift-0 clean jitter (always succeeds for j="")
    return opener_idx, opener, "", 0


def char_span_to_token_span(
    offsets: list[tuple[int, int]], char_start: int, char_end: int
) -> tuple[int, int]:
    """Map character span `[char_start, char_end)` to overlapping `[tok_start, tok_end)`."""
    t_start = None
    t_end = None
    for idx, (cs, ce) in enumerate(offsets):
        if ce <= cs:
            continue
        if ce > char_start and cs < char_end:
            if t_start is None:
                t_start = idx
            t_end = idx + 1
    if t_start is None or t_end is None:
        raise ValueError(f"Could not locate char span [{char_start}, {char_end}) in token offsets")
    return t_start, t_end


def select_capped_gold_microblocks(
    hop_token_spans: list[tuple[int, int]],
    max_legal_block: int,
    expand_radius: int = 1,
    cap: int = MAX_GOLD_BLOCKS,
) -> tuple[list[int], list[list[int]]]:
    """Convert per-hop token spans to microblocks (`r_block=4`) with ±expand_radius, capped at `cap`.

    Always preserves every hop's core answer microblocks first, then adds ±1 neighbors in hop order
    up to `cap` total blocks. Ensures all returned blocks are strictly legal remote (`>= 1` and
    `<= max_legal_block`).
    """
    min_blk = math.ceil(N_SINK / R_BLOCK)  # = 1
    hop_core: list[list[int]] = []
    hop_expanded: list[list[int]] = []
    for ts, te in hop_token_spans:
        bs = max(min_blk, ts // R_BLOCK)
        be = min(max_legal_block, max(ts, te - 1) // R_BLOCK)
        core = list(range(bs, be + 1))
        exp_s = max(min_blk, bs - expand_radius)
        exp_e = min(max_legal_block, be + expand_radius)
        exp = list(range(exp_s, exp_e + 1))
        hop_core.append(core)
        hop_expanded.append(exp)

    chosen: list[int] = []
    chosen_set: set[int] = set()
    # Pass 1: every hop's core blocks
    for core in hop_core:
        for b in core:
            if b not in chosen_set and len(chosen) < cap:
                chosen.append(b)
                chosen_set.add(b)
    # Pass 2: ±expand_radius neighbors
    for exp in hop_expanded:
        for b in exp:
            if b not in chosen_set and len(chosen) < cap:
                chosen.append(b)
                chosen_set.add(b)

    chosen.sort()
    per_hop_final = [[b for b in exp if b in chosen_set] for exp in hop_expanded]
    return chosen, per_hop_final


def trim_text_to_exact_tokens(
    tok: PreTrainedTokenizerBase,
    prefix_text: str,
    pad_text: str,
    suffix_text: str,
    target_tokens: int,
) -> tuple[str, list[int]]:
    """Trim/adjust `pad_text` so `tok.encode(prefix_text + trimmed + suffix_text)` == `target_tokens`."""
    p_len = len(tok.encode(prefix_text, add_special_tokens=False)) if prefix_text else 0
    s_len = len(tok.encode(suffix_text, add_special_tokens=False)) if suffix_text else 0
    pad_ids = tok.encode(pad_text, add_special_tokens=False)
    est = target_tokens - p_len - s_len
    if est < 0:
        raise ValueError(
            f"prefix+suffix ({p_len}+{s_len}) already exceeds target_tokens={target_tokens}"
        )
    if len(pad_ids) < est:
        raise ValueError(
            f"pad_text too short: have {len(pad_ids)} tokens, need ~{est} (p={p_len}, s={s_len})"
        )

    def _eval(cut: int) -> tuple[str, str, list[int]]:
        cpad = tok.decode(pad_ids[:cut], skip_special_tokens=False)
        ctext = prefix_text + cpad + suffix_text
        cids = tok.encode(ctext, add_special_tokens=False)
        return cpad, ctext, cids

    # Fast path: probe `est` and small symmetric offsets around `est`
    for delta in (0, -1, 1, -2, 2, -3, 3, -4, 4, -5, 5, -6, 6, -8, 8):
        cut = est + delta
        if 0 <= cut <= len(pad_ids):
            cpad, ctext, cids = _eval(cut)
            if "\ufffd" not in cpad and len(cids) == target_tokens and tok.decode(cids) == ctext:
                return ctext, cids

    # Exact binary search for largest valid cut with len(cids) <= target_tokens
    lo, hi = 0, len(pad_ids)
    best_cut = 0
    while lo <= hi:
        mid = (lo + hi) // 2
        cpad, ctext, cids = _eval(mid)
        if len(cids) == target_tokens and "\ufffd" not in cpad and tok.decode(cids) == ctext:
            return ctext, cids
        if len(cids) < target_tokens:
            best_cut = mid
            lo = mid + 1
        else:
            hi = mid - 1

    # Deterministic 1-token stepping fallback using clean ASCII boundary + neutral 1-tok words
    filler_words = (" note", " item", " page", " line", " part", " text", " data", " view")
    for back in range(0, min(16, best_cut + 1)):
        cut = best_cut - back
        cpad = tok.decode(pad_ids[:cut], skip_special_tokens=False)
        if "\ufffd" in cpad:
            continue
        base_pad = cpad.rstrip(" \t\r\n") + "."
        ctext = prefix_text + base_pad + suffix_text
        cids = tok.encode(ctext, add_special_tokens=False)
        if len(cids) > target_tokens:
            continue
        fi = 0
        while len(cids) < target_tokens and fi < 64:
            base_pad += filler_words[fi % len(filler_words)]
            fi += 1
            ctext = prefix_text + base_pad + suffix_text
            cids = tok.encode(ctext, add_special_tokens=False)
        if len(cids) == target_tokens and tok.decode(cids) == ctext:
            return ctext, cids

    raise RuntimeError(
        f"Failed to align exact token length {target_tokens} (p={p_len}, s={s_len}, pad={len(pad_ids)})"
    )


def find_answer_char_span_in_body(body: str, answer: str) -> tuple[int, int]:
    """Locate word-boundary-preferred exact (or case-insensitive / substring fallback) char span of `answer` inside `body`."""
    if answer:
        left_b = r"(?<![A-Za-z0-9])" if answer[0].isalnum() else ""
        right_b = r"(?![A-Za-z0-9])" if answer[-1].isalnum() else ""
        if left_b or right_b:
            pat = left_b + re.escape(answer) + right_b
            m = re.search(pat, body)
            if m is not None:
                return m.start(), m.end()
            m_ci = re.search(pat, body, flags=re.IGNORECASE)
            if m_ci is not None:
                return m_ci.start(), m_ci.end()
    idx = body.find(answer)
    if idx >= 0:
        return idx, idx + len(answer)
    idx_ci = body.lower().find(answer.lower())
    if idx_ci >= 0:
        return idx_ci, idx_ci + len(answer)
    raise ValueError(f"Answer {answer!r} not found in paragraph body {body[:120]!r}")


# ==============================================================================
# Stage 1: Bidirectional Cleanroom Index for r7 MuSiQue + Distractor Pool
# ==============================================================================


def build_musique_cleanroom_index(
    out_path: Path, include_lbv2: bool = True
) -> dict[str, Any]:
    """Filter r7 MuSiQue candidates & train distractor pool against MuSiQue dev & LBv1 (+ LBv2)."""
    t0 = time.monotonic()
    eval_para_hashes: set[str] = set()
    eval_shingles = FastShingleIndex()

    dev_count = 0
    with MUSIQUE_DEV_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            dev_count += 1
            o = json.loads(line)
            eval_shingles.add_text(o["question"])
            for p in o["paragraphs"]:
                body = p.get("paragraph_text", "")
                title = p.get("title", "")
                eval_para_hashes.add(norm_para_hash(body))
                eval_shingles.add_text(body)
                if title:
                    eval_shingles.add_text(f"{title} {body}")

    lb1_counts: dict[str, int] = {}
    for fname in ("musique.jsonl", "hotpotqa.jsonl", "2wikimqa.jsonl"):
        c = 0
        with (LONGBENCH_V1_DATA_DIR / fname).open("r", encoding="utf-8") as f:
            for line in f:
                c += 1
                o = json.loads(line)
                ctx = o.get("context", "")
                q = o.get("input", "")
                eval_shingles.add_text(q)
                eval_shingles.add_text(ctx)
                for block in ctx.split("\n\n"):
                    if len(block) >= 30:
                        eval_para_hashes.add(norm_para_hash(block))
        lb1_counts[fname] = c

    lb2_count = 0
    if include_lbv2 and LONGBENCH_V2_PATH.exists():
        with LONGBENCH_V2_PATH.open("r", encoding="utf-8") as f:
            lb2_data = json.load(f)
        lb2_count = len(lb2_data)
        for item in lb2_data:
            eval_shingles.add_text(item.get("question", ""))
            eval_shingles.add_text(item.get("context", ""))

    n_eval_shingles = eval_shingles.finalize()

    # Filter r7 MuSiQue candidates
    clean_candidates: list[dict[str, Any]] = []
    r7_total = 0
    hop_counts: Counter[int] = Counter()

    with R7_CANDIDATES_PATH.open("r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            o = json.loads(line)
            if o.get("dataset") != "musique":
                continue
            r7_total += 1
            ctx = o["context"]
            spans = o["paragraph_char_spans"]
            titles = o["paragraph_titles"]

            dirty = False
            if eval_shingles.has_overlap(o["question"]):
                dirty = True
            if not dirty:
                for pidx, (s, e) in spans.items():
                    body = ctx[s:e]
                    if norm_para_hash(body) in eval_para_hashes:
                        dirty = True
                        break
                    if eval_shingles.has_overlap(body):
                        dirty = True
                        break
            if not dirty and eval_shingles.has_overlap(ctx):
                dirty = True
            if dirty:
                continue

            # Locate exact per-hop answer character spans inside supporting paragraphs
            hop_spans: list[dict[str, Any]] = []
            all_hops_located = True
            for hop_idx, hop in enumerate(o["question_decomposition"]):
                pidx = str(hop["paragraph_support_idx"])
                ps, pe = spans[pidx]
                body = ctx[ps:pe]
                ans = hop["answer"]
                try:
                    rel_s, rel_e = find_answer_char_span_in_body(body, ans)
                except ValueError:
                    all_hops_located = False
                    break
                hop_spans.append(
                    {
                        "hop_idx": hop_idx,
                        "paragraph_support_idx": int(pidx),
                        "paragraph_title": titles.get(pidx, ""),
                        "answer": ans,
                        "rel_char_span_in_paragraph": [rel_s, rel_e],
                        "abs_char_span_in_r7_context": [ps + rel_s, ps + rel_e],
                    }
                )
            if not all_hops_located:
                continue

            n_hops = len(o["question_decomposition"])
            hop_counts[n_hops] += 1
            clean_candidates.append(
                {
                    "sample_id": o["sample_id"],
                    "r7_line_idx": line_idx,
                    "num_hops": n_hops,
                    "question": o["question"],
                    "answer": o["answer"],
                    "supporting_paragraph_indices": o["supporting_paragraph_indices"],
                    "hop_answer_spans": hop_spans,
                }
            )

    # Filter MuSiQue-train distractor paragraph pool
    seen_hashes: set[str] = set()
    pool_unique_total = 0
    clean_distractors: list[dict[str, Any]] = []

    with MUSIQUE_TRAIN_PATH.open("r", encoding="utf-8") as f:
        for row_idx, line in enumerate(f):
            o = json.loads(line)
            for p in o["paragraphs"]:
                body = p.get("paragraph_text", "")
                title = p.get("title", "")
                if len(body) < 40:
                    continue
                h = norm_para_hash(body)
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)
                pool_unique_total += 1
                if h in eval_para_hashes:
                    continue
                if eval_shingles.has_overlap(body):
                    continue
                if title and eval_shingles.has_overlap(f"{title} {body}"):
                    continue
                # Also reject distractors containing "Answer:" or "Evidence:" to keep clean labels
                clean_distractors.append(
                    {
                        "para_hash": h,
                        "train_row_idx": row_idx,
                        "para_idx": int(p.get("idx", 0)),
                        "title": title,
                    }
                )

    payload = {
        "schema_version": "loopattn.musique_cleanroom_index.v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "wall_time_sec": round(time.monotonic() - t0, 3),
        "sources": {
            "r7_candidates": str(R7_CANDIDATES_PATH),
            "musique_train_pool": str(MUSIQUE_TRAIN_PATH),
            "eval_musique_dev": str(MUSIQUE_DEV_PATH),
            "eval_longbench_v1_dir": str(LONGBENCH_V1_DATA_DIR),
            "eval_longbench_v2": str(LONGBENCH_V2_PATH) if include_lbv2 else None,
        },
        "eval_filter_stats": {
            "musique_dev_rows": dev_count,
            "longbench_v1_rows": lb1_counts,
            "longbench_v2_rows": lb2_count,
            "eval_exact_para_hashes": len(eval_para_hashes),
            "eval_unique_13word_shingles": n_eval_shingles,
        },
        "r7_stats": {
            "r7_musique_total": r7_total,
            "clean_candidates_count": len(clean_candidates),
            "clean_hop_distribution": {str(k): int(v) for k, v in sorted(hop_counts.items())},
            "all_hops_answer_span_located": True,
        },
        "distractor_pool_stats": {
            "unique_paragraphs_total": pool_unique_total,
            "clean_distractor_count": len(clean_distractors),
        },
        "clean_candidates": clean_candidates,
        "clean_distractor_pool": clean_distractors,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".json.tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    tmp_path.replace(out_path)
    print(
        f"[Cleanroom] r7 clean={len(clean_candidates)}/{r7_total} "
        f"(hops={dict(hop_counts)}), clean_distractors={len(clean_distractors)}/{pool_unique_total} "
        f"in {payload['wall_time_sec']}s -> {out_path}"
    )
    return payload


# ==============================================================================
# Stage 2: R2 Self-Distillation on GPU 3 (Qwen/Qwen3.5-4B, enable_thinking=False)
# ==============================================================================


def _load_gsm8k_and_ifeval_guardrails() -> tuple[list[dict[str, Any]], list[dict[str, Any]], FastShingleIndex]:
    """Load full GSM8K (train+test) and IFEval sets for strict exclusion & eval guardrails."""
    excl = FastShingleIndex()

    gsm_snaps = sorted((HF_CACHE / "datasets--openai--gsm8k" / "snapshots").glob("*"))
    gsm_test_rows: list[dict[str, Any]] = []
    gsm_snap = None
    for s in gsm_snaps:
        if (s / "main/test-00000-of-00001.parquet").exists():
            gsm_snap = s
            break
    assert gsm_snap is not None, "Cached openai/gsm8k not found"

    for split_file in ("main/test-00000-of-00001.parquet", "main/train-00000-of-00001.parquet"):
        p = gsm_snap / split_file
        if not p.exists():
            continue
        tbl = pq.read_table(p)
        qs = tbl["question"].to_pylist()
        ans = tbl["answer"].to_pylist()
        for idx, (q, a) in enumerate(zip(qs, ans)):
            excl.add_text(q)
            excl.add_text(a)
            if "test-" in split_file:
                final = a.split("####")[-1].strip() if "####" in a else a.strip()
                gsm_test_rows.append(
                    {
                        "source": "gsm8k_test",
                        "orig_idx": idx,
                        "question": q,
                        "gold_solution": a,
                        "gold_answer": final,
                    }
                )

    ifeval_files = sorted(
        (HF_CACHE / "datasets--google--IFEval" / "snapshots").glob("*/ifeval_input_data.jsonl")
    )
    assert ifeval_files, "Cached google/IFEval not found"
    ifeval_rows: list[dict[str, Any]] = []
    with ifeval_files[0].open("r", encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            excl.add_text(o["prompt"])
            ifeval_rows.append(
                {
                    "source": "ifeval",
                    "key": o["key"],
                    "prompt": o["prompt"],
                    "instruction_id_list": o["instruction_id_list"],
                    "kwargs": o["kwargs"],
                }
            )

    excl.finalize()
    return gsm_test_rows, ifeval_rows, excl


def _collect_r2_candidate_prompts(
    excl_index: FastShingleIndex, seed: int = 42, target_per_domain: int = 110
) -> list[dict[str, str]]:
    """Collect diverse math, code, and general reasoning prompts strictly excluding GSM8K/IFEval."""
    rng = random.Random(seed)
    candidates: list[dict[str, str]] = []

    def _is_clean_prompt(text: str) -> bool:
        if not text or len(text) < 25 or len(text) > 1600:
            return False
        low = text.lower()
        if "answer:" in low or "evidence:" in low:
            return False
        if excl_index.has_overlap(text):
            return False
        return True

    # 1. Math (EleutherAI/hendrycks_math train split, Level 1-3 -> clean step-by-step CoT <= 768 tok)
    math_train_files = sorted(
        (HF_CACHE / "datasets--EleutherAI--hendrycks_math" / "snapshots").rglob(
            "*train*.parquet"
        )
    )
    math_prompts: list[dict[str, str]] = []
    math_pool: list[tuple[str, str]] = []
    for mp in math_train_files:
        tbl = pq.read_table(mp, columns=["problem", "level", "type"])
        probs = tbl["problem"].to_pylist()
        levels = tbl["level"].to_pylist()
        types = tbl["type"].to_pylist()
        for prob, lvl, mtype in zip(probs, levels, types):
            if lvl not in ("Level 1", "Level 2", "Level 3"):
                continue
            if not isinstance(prob, str):
                continue
            prob = prob.strip()
            if not _is_clean_prompt(prob) or len(prob) > 550 or "[asy]" in prob:
                continue
            if sum(ord(ch) > 127 for ch in prob) > 8:
                continue
            math_pool.append((f"hendrycks_math_{mtype}_{lvl}", prob))
    rng.shuffle(math_pool)
    for src_tag, prob in math_pool[:target_per_domain]:
        prompt = (
            "Solve the following math problem step by step concisely, "
            "and state the final numerical or algebraic result at the end.\n\n"
            + prob
        )
        math_prompts.append({"domain": "math", "source": src_tag, "prompt": prompt})

    # 2. Code (Magicoder-Evol-Instruct-110K, already decontaminated)
    magi_files = sorted(
        (HF_CACHE / "datasets--ise-uiuc--Magicoder-Evol-Instruct-110K" / "snapshots").glob(
            "*/data-evol_instruct-decontaminated.jsonl"
        )
    )
    code_prompts: list[dict[str, str]] = []
    if magi_files:
        pool_code: list[str] = []
        with magi_files[0].open("r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i >= 10_000:
                    break
                o = json.loads(line)
                inst = (o.get("instruction") or "").strip()
                if _is_clean_prompt(inst) and len(inst) <= 750:
                    pool_code.append(inst)
        rng.shuffle(pool_code)
        for inst in pool_code[:target_per_domain]:
            code_prompts.append(
                {
                    "domain": "code",
                    "source": "magicoder_evol_decontam",
                    "prompt": inst + "\nKeep the explanation and code concise.",
                }
            )

    # 3. General instruction & multi-constraint reasoning (Alpaca-cleaned + UltraChat train_sft)
    instr_prompts: list[dict[str, str]] = []
    alp_files = sorted(
        (HF_CACHE / "datasets--yahma--alpaca-cleaned" / "snapshots").glob(
            "*/alpaca_data_cleaned.json"
        )
    )
    if alp_files:
        with alp_files[0].open("r", encoding="utf-8") as f:
            alp = json.load(f)
        rng.shuffle(alp)
        for item in alp:
            inst = (item.get("instruction") or "").strip()
            inp = (item.get("input") or "").strip()
            text = f"{inst}\n{inp}".strip() if inp else inst
            if not _is_clean_prompt(text) or len(text) > 700:
                continue
            if sum(ord(ch) > 127 for ch in text) > 8:
                continue
            instr_prompts.append(
                {"domain": "instruction", "source": "alpaca_cleaned", "prompt": text}
            )
            if len(instr_prompts) >= target_per_domain // 2:
                break

    uc_files = sorted(
        (HF_CACHE / "datasets--HuggingFaceH4--ultrachat_200k" / "snapshots").glob(
            "*/data/train_sft-00000-of-00003-*.parquet"
        )
    )
    if uc_files:
        tbl = pq.read_table(uc_files[0], columns=["prompt"])
        idxs = list(range(min(len(tbl), 20_000)))
        rng.shuffle(idxs)
        for i in idxs:
            p = (tbl["prompt"][i].as_py() or "").strip()
            if not _is_clean_prompt(p) or len(p) > 700:
                continue
            if sum(ord(ch) > 127 for ch in p) > 8:
                continue
            instr_prompts.append(
                {"domain": "instruction", "source": "ultrachat_200k", "prompt": p}
            )
            if len(instr_prompts) >= target_per_domain:
                break

    # Interleave domains cleanly
    for group in (math_prompts, code_prompts, instr_prompts):
        candidates.extend(group)
    return candidates


@torch.no_grad()
def generate_r2_selfdistill(
    out_cache_path: Path,
    target_rows: int = 150,
    max_new_tokens: int = 768,
    batch_size: int = 32,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Generate >= `target_rows` clean non-truncated R2 rows on GPU using Qwen/Qwen3.5-4B."""
    t0 = time.monotonic()
    _, _, excl_index = _load_gsm8k_and_ifeval_guardrails()
    # Also exclude LongBench v2 from R2 self-distillation
    if LONGBENCH_V2_PATH.exists():
        with LONGBENCH_V2_PATH.open("r", encoding="utf-8") as f:
            for item in json.load(f):
                excl_index.add_text(item.get("question", ""))
                excl_index.add_text(item.get("context", ""))
        excl_index.finalize()
    cand_prompts = _collect_r2_candidate_prompts(excl_index, seed=seed, target_per_domain=160)

    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    im_end_id = tok.encode(IM_END, add_special_tokens=False)[0]

    cfg = AutoConfig.from_pretrained(MODEL_ID, local_files_only=True)
    text_cfg = cfg.text_config if hasattr(cfg, "text_config") else cfg
    text_cfg._attn_implementation = "sdpa"
    model = Qwen3_5ForCausalLM.from_pretrained(
        MODEL_ID, config=text_cfg, dtype=torch.bfloat16, local_files_only=True
    ).to("cuda").eval()

    rng = random.Random(seed)
    per_domain_target = target_rows // 3  # 50 math, 50 code, 50 instruction
    kept_by_domain: dict[str, list[dict[str, Any]]] = {
        "math": [],
        "code": [],
        "instruction": [],
    }
    stats = Counter()

    # Group prompts by domain so we stop generating once each domain hits 50 clean rows
    by_domain: dict[str, list[dict[str, str]]] = {"math": [], "code": [], "instruction": []}
    for c in cand_prompts:
        by_domain[c["domain"]].append(c)

    for domain in ("math", "code", "instruction"):
        dom_cands = by_domain[domain]
        for start in range(0, len(dom_cands), batch_size):
            if len(kept_by_domain[domain]) >= per_domain_target:
                break
            batch = dom_cands[start : start + batch_size]
            rendered_prompts: list[str] = []
            prompt_meta: list[tuple[int, str, str, int]] = []
            for item in batch:
                op_idx, op_str, jit_str, shift = pick_opener_and_jitter(
                    tok, item["prompt"], rng
                )
                user_content = op_str + jit_str + item["prompt"]
                rendered = (
                    "<|im_start|>user\n" + user_content + ASSISTANT_PREFIX
                )
                rendered_prompts.append(rendered)
                prompt_meta.append((op_idx, op_str, jit_str, shift))

            enc = tok(
                rendered_prompts,
                return_tensors="pt",
                padding=True,
                add_special_tokens=False,
            ).to("cuda")
            in_len = enc["input_ids"].shape[1]

            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                eos_token_id=im_end_id,
                pad_token_id=tok.pad_token_id,
            )

            for bi, item in enumerate(batch):
                if len(kept_by_domain[domain]) >= per_domain_target:
                    break
                gen_toks = gen[bi, in_len:].tolist()
                # Strictly require <|im_end|> (drop ALL truncated generations!)
                if im_end_id not in gen_toks:
                    stats["dropped_truncated"] += 1
                    continue
                end_pos = gen_toks.index(im_end_id)
                resp_ids = gen_toks[:end_pos]
                if len(resp_ids) < 12 or len(resp_ids) >= max_new_tokens:
                    stats["dropped_len"] += 1
                    continue
                resp_text = tok.decode(resp_ids, skip_special_tokens=False)
                if "Answer:" in resp_text or "Evidence:" in resp_text:
                    stats["dropped_prefix_leak"] += 1
                    continue
                if "<|im_end|>" in resp_text or "<|im_start|>" in resp_text or "<think>" in resp_text:
                    stats["dropped_special_tok"] += 1
                    continue
                if excl_index.has_overlap(resp_text):
                    stats["dropped_eval_overlap"] += 1
                    continue

                op_idx, op_str, jit_str, shift = prompt_meta[bi]
                full_text = rendered_prompts[bi] + resp_text + IM_END
                full_ids = tok.encode(full_text, add_special_tokens=False)
                prompt_ids = tok.encode(rendered_prompts[bi], add_special_tokens=False)
                if (
                    tok.decode(full_ids) != full_text
                    or full_ids[: len(prompt_ids)] != prompt_ids
                    or full_ids[-1] != im_end_id
                ):
                    stats["dropped_roundtrip"] += 1
                    continue

                kept_by_domain[domain].append(
                    {
                        "domain": domain,
                        "source": item["source"],
                        "prompt": item["prompt"],
                        "response": resp_text,
                        "opener_id": op_idx,
                        "opener_str": op_str,
                        "jitter_str": jit_str,
                        "jitter_shift": shift,
                        "prompt_len": len(prompt_ids),
                        "response_len_with_eos": len(full_ids) - len(prompt_ids),
                        "input_ids": full_ids,
                        "raw_text": full_text,
                    }
                )
                stats[f"kept_{domain}"] += 1

    del model
    torch.cuda.empty_cache()

    all_kept = kept_by_domain["math"] + kept_by_domain["code"] + kept_by_domain["instruction"]
    assert len(all_kept) == target_rows, (
        f"Expected {target_rows} clean R2 rows, got {len(all_kept)} (stats={dict(stats)})"
    )
    rng.shuffle(all_kept)

    out_cache_path.parent.mkdir(parents=True, exist_ok=True)
    with out_cache_path.open("w", encoding="utf-8") as f:
        for rec in all_kept:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(
        f"[R2] Generated {len(all_kept)} non-truncated self-distilled rows in "
        f"{time.monotonic() - t0:.1f}s (stats={dict(stats)}) -> {out_cache_path}"
    )
    return all_kept


# ==============================================================================
# Haystack Loaders (Strictly Disjoint Train vs Val/Test Clusters)
# ==============================================================================


class CleanHaystackPool:
    """Pool of clean, decontaminated PG19 or GitHub text documents."""

    def __init__(self, docs: list[dict[str, Any]], name: str) -> None:
        assert docs, f"Haystack pool {name} is empty!"
        self.docs = docs
        self.name = name

    def sample_text_chars(self, min_chars: int, rng: random.Random) -> tuple[str, str]:
        """Return `(doc_id, clean_substring)` of at least `min_chars` characters."""
        eligible = [d for d in self.docs if len(d["text"]) >= min_chars + 256]
        if eligible:
            d = rng.choice(eligible)
            txt = d["text"]
            start = rng.randint(0, len(txt) - min_chars - 128)
            # Snap to whitespace boundary
            ws = txt.find(" ", start)
            if ws >= 0 and ws < start + 64:
                start = ws + 1
            sub = txt[start : start + min_chars + 256].lstrip(" \t\r\n")
            if len(sub) >= min_chars:
                return d["doc_id"], sub
        # Concatenate multiple docs if individual doc is shorter
        parts: list[str] = []
        ids: list[str] = []
        tot = 0
        while tot < min_chars + 256:
            d = rng.choice(self.docs)
            parts.append(d["text"].lstrip(" \t\r\n"))
            ids.append(d["doc_id"])
            tot += len(d["text"])
        return "+".join(ids[:2]), "\n\n".join(parts).lstrip(" \t\r\n")[: min_chars + 256]


_SPECIAL_MARKER_RE = re.compile(r"<\|[^|\n]{1,40}\|>")


def _sanitize_haystack_text(text: str) -> str:
    """Remove special ChatML/FIM markers, NFD/control anomalies, and 'Answer:'/'Evidence:' strings."""
    text = unicodedata.normalize("NFC", text)
    text = _SPECIAL_MARKER_RE.sub(" ", text)
    text = text.replace("<think>", " ").replace("</think>", " ")
    text = text.replace("\ufffd", " ")
    text = text.replace("Answer:", "Response -").replace("Evidence:", "Detail -")
    return text


def _canonicalize_pool_docs(
    docs: list[dict[str, Any]], tok: PreTrainedTokenizerBase
) -> list[dict[str, Any]]:
    """Ensure every haystack doc is 100% NFC + tokenizer round-trip canonical and special-token free."""
    out: list[dict[str, Any]] = []
    for d in docs:
        txt = _sanitize_haystack_text(d["text"])
        # Single round-trip pass guarantees tok.decode(tok.encode(sub)) == sub on all clean cuts
        ids = tok.encode(txt, add_special_tokens=False)
        txt_rt = tok.decode(ids, skip_special_tokens=False)
        # Re-sanitize in case anything decoded back to forbidden strings
        if "<|" in txt_rt or "Answer:" in txt_rt or "Evidence:" in txt_rt:
            txt_rt = _sanitize_haystack_text(txt_rt)
            txt_rt = tok.decode(tok.encode(txt_rt, add_special_tokens=False), skip_special_tokens=False)
        if len(txt_rt) >= 20_000 and tok.decode(tok.encode(txt_rt, add_special_tokens=False), skip_special_tokens=False) == txt_rt:
            out.append({"doc_id": d["doc_id"], "text": txt_rt})
    return out


def load_eval_shingle_index_all() -> tuple[FastShingleIndex, list[dict[str, Any]]]:
    """Load ALL eval text into a single 13-word shingle index + return PG19 val books."""
    t0 = time.monotonic()
    idx = FastShingleIndex()

    # 1. PG19 val (60 books from opensource_pg19_pool_20260811)
    pg19_val_docs: list[dict[str, Any]] = []
    for p in sorted(PG19_POOL_CHUNKS_DIR.glob("chunk_*.jsonl")):
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                if '"split": "val"' not in line and '"split":"val"' not in line:
                    continue
                o = json.loads(line)
                if o.get("split") != "val":
                    continue
                txt = _sanitize_haystack_text(o.get("text", ""))
                if len(txt) < 10_000:
                    continue
                # Trim Gutenberg boilerplate header
                txt = txt[2000:] if len(txt) > 20_000 else txt
                pg19_val_docs.append({"doc_id": o["source_document_id"], "text": txt})
                idx.add_text(txt)

    # 2. PG19 test parquet (100 books)
    if PG19_TEST_PARQUET.exists():
        tbl = pq.read_table(PG19_TEST_PARQUET, columns=["text"])
        for i in range(len(tbl)):
            txt = tbl["text"][i].as_py()
            if isinstance(txt, str):
                idx.add_text(txt)

    # 3. MuSiQue dev (2,417)
    with MUSIQUE_DEV_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            idx.add_text(o["question"])
            for p in o["paragraphs"]:
                idx.add_text(p.get("paragraph_text", ""))
                if p.get("title"):
                    idx.add_text(p["title"] + " " + p.get("paragraph_text", ""))

    # 4. LongBench v1 (musique, hotpotqa, 2wikimqa)
    for fname in ("musique.jsonl", "hotpotqa.jsonl", "2wikimqa.jsonl"):
        with (LONGBENCH_V1_DATA_DIR / fname).open("r", encoding="utf-8") as f:
            for line in f:
                o = json.loads(line)
                idx.add_text(o.get("input", ""))
                idx.add_text(o.get("context", ""))

    # 5. LongBench v2 (503)
    if LONGBENCH_V2_PATH.exists():
        with LONGBENCH_V2_PATH.open("r", encoding="utf-8") as f:
            for item in json.load(f):
                idx.add_text(item.get("question", ""))
                idx.add_text(item.get("context", ""))

    # 6. GSM8K test + IFEval
    gsm_test, ifeval_rows, _ = _load_gsm8k_and_ifeval_guardrails()
    for r in gsm_test:
        idx.add_text(r["question"])
        idx.add_text(r["gold_solution"])
    for r in ifeval_rows:
        idx.add_text(r["prompt"])

    n_shingles = idx.finalize()
    print(
        f"[EvalIndex] Indexed {n_shingles:,} unique 13-word eval shingles "
        f"(incl. {len(pg19_val_docs)} PG19 val books) in {time.monotonic() - t0:.1f}s"
    )
    return idx, pg19_val_docs


def load_clean_train_haystacks(
    eval_shingles: FastShingleIndex,
    max_pg19_docs: int = 500,
    max_gh_docs: int = 450,
    max_chars_per_doc: int = 160_000,
) -> tuple[CleanHaystackPool, CleanHaystackPool]:
    """Load strictly train-cluster PG19 and GitHub docs verified zero overlap with all eval sets."""
    t0 = time.monotonic()
    pg19_docs: list[dict[str, Any]] = []
    for p in sorted(PG19_POOL_CHUNKS_DIR.glob("chunk_*.jsonl")):
        if len(pg19_docs) >= max_pg19_docs:
            break
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                if len(pg19_docs) >= max_pg19_docs:
                    break
                o = json.loads(line)
                if o.get("split") != "train":
                    continue
                txt = o.get("text", "")
                if len(txt) < 40_000:
                    continue
                # Skip Gutenberg boilerplate header/footer to avoid standard license shingle collisions
                txt = txt[4000 : min(len(txt) - 2000, 4000 + max_chars_per_doc)]
                txt = _sanitize_haystack_text(txt)
                if len(txt) < 25_000:
                    continue
                if eval_shingles.has_overlap(txt):
                    continue
                pg19_docs.append({"doc_id": o["source_document_id"], "text": txt})

    gh_docs: list[dict[str, Any]] = []
    for p in sorted(GHREPOS_POOL_CHUNKS_DIR.glob("chunk_*.jsonl")):
        if len(gh_docs) >= max_gh_docs:
            break
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                if len(gh_docs) >= max_gh_docs:
                    break
                o = json.loads(line)
                if o.get("split") != "train":
                    continue
                txt = o.get("text", "")
                if len(txt) < 35_000:
                    continue
                txt = txt[:max_chars_per_doc]
                txt = _sanitize_haystack_text(txt)
                if len(txt) < 30_000:
                    continue
                if eval_shingles.has_overlap(txt):
                    continue
                gh_docs.append({"doc_id": o["source_document_id"], "text": txt})

    print(
        f"[TrainHaystacks] Loaded {len(pg19_docs)} clean PG19 train docs & "
        f"{len(gh_docs)} clean GitHub train repos in {time.monotonic() - t0:.1f}s"
    )
    return CleanHaystackPool(pg19_docs, "pg19_train"), CleanHaystackPool(gh_docs, "ghrepos_train")


# ==============================================================================
# Bucket Builders (A1, A2, A3, A4, R1, R2) & Eval Builders
# ==============================================================================


def _embed_facts_in_haystack_text(
    facts: list[tuple[str, str]],  # list of (tag, fact_text)
    haystack_text: str,
    rng: random.Random,
    target_prefix_chars: int,
) -> tuple[str, dict[str, tuple[int, int]]]:
    """Embed `facts` at random positions inside `haystack_text`, returning `(text, tag -> char_span)`."""
    # Partition haystack into len(facts) + 1 segments on whitespace boundaries
    n = len(facts)
    usable = haystack_text[:target_prefix_chars].lstrip(" \t\r\n")
    # Ensure body_text ALWAYS starts with a non-whitespace token (so it NEVER merges with opener token 5 '\n')
    if len(usable) < 16 or usable[0] in " \t\r\n":
        usable = "Entries:" + usable
    # Find clean space/newline split points strictly after index 8 so index 0..7 is preserved
    split_candidates = [
        i for i in range(8, len(usable)) if usable[i] == "\n" or (usable[i] == " " and i % 17 == 0)
    ]
    if len(split_candidates) < n + 2:
        split_candidates = list(range(8, max(9, len(usable))))
    step = max(1, len(split_candidates) // (n + 1))
    chosen_cuts: list[int] = []
    for i in range(n):
        lo = min(len(split_candidates) - 1, i * step)
        hi = min(len(split_candidates) - 1, (i + 1) * step - 1)
        if hi < lo:
            hi = lo
        chosen_cuts.append(split_candidates[rng.randint(lo, hi)])
    chosen_cuts.sort()
    bounds = [0] + chosen_cuts + [len(usable)]

    parts: list[str] = []
    spans: dict[str, tuple[int, int]] = {}
    cursor = 0
    for idx, (tag, ftxt) in enumerate(facts):
        seg = usable[bounds[idx] : bounds[idx + 1]]
        parts.append(seg)
        cursor += len(seg)
        s = cursor
        parts.append(ftxt)
        cursor += len(ftxt)
        spans[tag] = (s, cursor)
    tail_seg = usable[bounds[n] : bounds[n + 1]]
    parts.append(tail_seg)
    return "".join(parts), spans


def _ensure_enough_pad(
    tok: PreTrainedTokenizerBase,
    pad_text: str,
    pool: CleanHaystackPool,
    min_tokens: int,
    rng: random.Random,
) -> str:
    """Append clean haystack slices from `pool` until `pad_text` has >= `min_tokens` tokens."""
    out = pad_text
    while len(tok.encode(out, add_special_tokens=False)) < min_tokens + 256:
        _, extra = pool.sample_text_chars(min_chars=45_000, rng=rng)
        out = out + "\n" + extra
    return out


def build_a1_row(
    row_idx: int,
    tok: PreTrainedTokenizerBase,
    train_entities: Sequence[str],
    pg19_pool: CleanHaystackPool,
    gh_pool: CleanHaystackPool,
    graph_type: str,  # "chain" or "join_2in"
    hops: int,
    rng: random.Random,
) -> dict[str, Any]:
    """Build one A1 64-aligned prefix-forked row (4 entity-and-chain-disjoint QAs, 16,384 tok/branch)."""
    K = 4
    use_pg19 = rng.random() < 0.70
    pool = pg19_pool if use_pg19 else gh_pool
    doc_id, raw_hay = pool.sample_text_chars(min_chars=90_000, rng=rng)

    facts: list[tuple[str, str]] = []  # (tag, fact_str)
    branch_specs: list[dict[str, Any]] = []
    used_entities: set[str] = set()

    # Reserve plenty of distinct entities for 4 disjoint gold graphs + 1,024 competing facts
    all_ent = list(train_entities)
    sample_pool = rng.sample(all_ent, 1400)
    ent_ptr = 0

    def _take(n: int) -> list[str]:
        nonlocal ent_ptr
        out = sample_pool[ent_ptr : ent_ptr + n]
        ent_ptr += n
        used_entities.update(out)
        return out

    if graph_type == "chain":
        # 4 entity-and-chain-disjoint D_out=4 chains of length `hops`
        for b in range(K):
            nodes = _take(hops + 1)
            rels = [rng.choice(_RELATIONS) for _ in range(hops)]
            hop_tags: list[str] = []
            hop_answers: list[str] = []
            for h in range(hops):
                u, v, r_gold = nodes[h], nodes[h + 1], rels[h]
                tag = f"gold_b{b}_h{h}"
                facts.append((tag, f"\nThe {r_gold} of {u} is {v}.\n"))
                hop_tags.append(tag)
                hop_answers.append(v)
                # D_out=4: 3 competing outgoing edges from same node `u` on the other 3 relations
                decoys = _take(3)
                d_i = 0
                for r_alt in _RELATIONS:
                    if r_alt == r_gold:
                        continue
                    facts.append((f"comp_b{b}_h{h}_{r_alt}", f"\nThe {r_alt} of {u} is {decoys[d_i]}.\n"))
                    d_i += 1
            path_str = ", ".join(rels)
            q_str = (
                f"\n\nStart: {nodes[0]}. Path: {path_str}. "
                "Output one word only."
            )
            branch_specs.append(
                {
                    "branch_idx": b,
                    "graph_type": "chain",
                    "hops": hops,
                    "start_entity": nodes[0],
                    "relations": rels,
                    "chain_entities": nodes,
                    "answer": nodes[-1],
                    "hop_tags": hop_tags,
                    "hop_answers": hop_answers,
                    "q_str": q_str,
                }
            )
    else:
        # 2-input Join graph (depth d in {2, 3}, total reasoning steps = 2*d + 1)
        d = hops  # 2 or 3
        for b in range(K):
            chain_a = _take(d + 1)
            chain_b = _take(d + 1)
            target = _take(1)[0]
            rels_a = [rng.choice(_RELATIONS) for _ in range(d)]
            rels_b = [rng.choice(_RELATIONS) for _ in range(d)]
            hop_tags = []
            hop_answers = []
            for h in range(d):
                ua, va, ra = chain_a[h], chain_a[h + 1], rels_a[h]
                tag_a = f"gold_b{b}_a{h}"
                facts.append((tag_a, f"\nThe {ra} of {ua} is {va}.\n"))
                hop_tags.append(tag_a)
                hop_answers.append(va)
                decoys = _take(3)
                di = 0
                for r_alt in _RELATIONS:
                    if r_alt == ra:
                        continue
                    facts.append((f"comp_b{b}_a{h}_{r_alt}", f"\nThe {r_alt} of {ua} is {decoys[di]}.\n"))
                    di += 1

                ub, vb, rb = chain_b[h], chain_b[h + 1], rels_b[h]
                tag_b = f"gold_b{b}_b{h}"
                facts.append((tag_b, f"\nThe {rb} of {ub} is {vb}.\n"))
                hop_tags.append(tag_b)
                hop_answers.append(vb)
                decoys_b = _take(3)
                di = 0
                for r_alt in _RELATIONS:
                    if r_alt == rb:
                        continue
                    facts.append((f"comp_b{b}_b{h}_{r_alt}", f"\nThe {r_alt} of {ub} is {decoys_b[di]}.\n"))
                    di += 1

            # Join fact + 3 competing join distractors sharing one endpoint
            j_tag = f"gold_b{b}_join"
            facts.append((j_tag, f"\nJoin {chain_a[-1]} + {chain_b[-1]} -> {target}.\n"))
            hop_tags.append(j_tag)
            hop_answers.append(target)
            jd = _take(5)
            facts.append((f"comp_b{b}_j1", f"\nJoin {chain_a[-1]} + {jd[0]} -> {jd[1]}.\n"))
            facts.append((f"comp_b{b}_j2", f"\nJoin {jd[2]} + {chain_b[-1]} -> {jd[3]}.\n"))
            facts.append((f"comp_b{b}_j3", f"\nJoin {chain_a[-1]} + {jd[3]} -> {jd[4]}.\n"))

            pa_str = ", ".join(rels_a)
            pb_str = ", ".join(rels_b)
            q_str = (
                f"\n\nBranchA: {chain_a[0]} via {pa_str}. "
                f"BranchB: {chain_b[0]} via {pb_str}. Join result? One word only."
            )
            branch_specs.append(
                {
                    "branch_idx": b,
                    "graph_type": "join_2in",
                    "hops": 2 * d + 1,
                    "join_depth": d,
                    "start_a": chain_a[0],
                    "start_b": chain_b[0],
                    "rels_a": rels_a,
                    "rels_b": rels_b,
                    "chain_entities": chain_a + chain_b + [target],
                    "answer": target,
                    "hop_tags": hop_tags,
                    "hop_answers": hop_answers,
                    "q_str": q_str,
                }
            )

    # Pad up to 1,024 total competing D_out=4 facts using strictly non-gold entities
    bg_entities = [e for e in train_entities if e not in used_entities]
    bg_sources = rng.sample(bg_entities, min(300, len(bg_entities)))
    bg_targets = [e for e in bg_entities if e not in set(bg_sources)]
    bg_idx = 0
    while len(facts) < 1024 and bg_idx < len(bg_sources):
        src = bg_sources[bg_idx]
        bg_idx += 1
        targs = rng.sample(bg_targets, 4)
        for ri, rel in enumerate(_RELATIONS):
            if len(facts) >= 1024:
                break
            facts.append((f"bg_{bg_idx}_{ri}", f"\nThe {rel} of {src} is {targs[ri]}.\n"))

    # Shuffle all facts randomly to eliminate monotonic order bias
    rng.shuffle(facts)

    # Check exact equal suffix token length across all 4 branches
    suffix_texts = [spec["q_str"] + ASSISTANT_PREFIX + spec["answer"] + IM_END for spec in branch_specs]
    suffix_lens = [len(tok.encode(st, add_special_tokens=False)) for st in suffix_texts]
    assert len(set(suffix_lens)) == 1, f"Branch suffix lens must match, got {suffix_lens}"
    suffix_tok_len = suffix_lens[0]

    # Pick varied 6-token opener (`0..5`) + space/tab jitter (`0..3` at >= 6)
    opener_idx, opener_str, jitter_str, jitter_shift = pick_opener_and_jitter(
        tok, raw_hay, rng, opener_idx=row_idx % len(NATURAL_OPENERS), target_shift=row_idx % 4
    )
    header = "<|im_start|>user\n" + opener_str + jitter_str

    # Embed facts into first portion of haystack so ALL facts live strictly in [64, s_fork - 64)
    # Use adaptive char budget so even dense-symbol GitHub repos always leave >= 1,400 tail tokens!
    target_doc_tokens = SEQ_LEN - suffix_tok_len
    body_text = ""
    rel_fact_spans: dict[str, tuple[int, int]] = {}
    for pref_chars in (16_000, 10_000, 5_000, 2_500, 1_000, 0):
        body_text, rel_fact_spans = _embed_facts_in_haystack_text(
            facts, raw_hay, rng, target_prefix_chars=pref_chars
        )
        prefix_plus_body = header + body_text
        if len(tok.encode(prefix_plus_body, add_special_tokens=False)) <= target_doc_tokens - 1400:
            break
    else:
        raise RuntimeError(f"A1_{row_idx}: facts alone exceeded safe prefix budget")

    # Reserve clean haystack tail after all facts so every fact is strictly in shared prefix < s_fork
    tail_pad_raw = _ensure_enough_pad(
        tok, raw_hay[20_000:55_000], pool, target_doc_tokens - len(tok.encode(prefix_plus_body, add_special_tokens=False)), rng
    )

    # Trim tail_pad_raw so `doc_text + suffix_texts[0]` has EXACT length SEQ_LEN (16,384)
    doc_prefix_part = prefix_plus_body + "\n"
    full_text_0, full_ids_0 = trim_text_to_exact_tokens(
        tok, doc_prefix_part, tail_pad_raw, suffix_texts[0], target_tokens=SEQ_LEN
    )
    doc_text = full_text_0[: len(full_text_0) - len(suffix_texts[0])]

    # Verify boundary cleanliness across ALL 4 branches
    prompt_len = SEQ_LEN - 2  # raw `<ans><|im_end|>` is exactly 2 tokens!
    s_k = compute_s_k(prompt_len, TAIL_WINDOW)
    s_fork = align64_floor(s_k)
    assert s_fork % 64 == 0

    # Tokenize doc_text with offsets once to get doc_ids and exact token spans of every gold fact
    doc_enc = tok(doc_text, add_special_tokens=False, return_offsets_mapping=True)
    doc_ids = doc_enc["input_ids"]
    doc_offsets = doc_enc["offset_mapping"]
    assert len(doc_ids) >= s_fork, f"doc_ids len {len(doc_ids)} < s_fork {s_fork}"
    header_char_offset = len(header)
    max_legal_block = (s_k - W_LOCAL - 1) // R_BLOCK

    prefix_ids = doc_ids[:s_fork]
    branches_out: list[dict[str, Any]] = []

    for b_idx, spec in enumerate(branch_specs):
        full_text_b = doc_text + suffix_texts[b_idx]
        full_ids_b = full_ids_0 if b_idx == 0 else tok.encode(full_text_b, add_special_tokens=False)
        assert len(full_ids_b) == SEQ_LEN, f"Branch {b_idx} len {len(full_ids_b)} != {SEQ_LEN}"
        assert full_ids_b[:s_fork] == prefix_ids, "Prefix mismatch across branches!"
        assert tok.decode(full_ids_b) == full_text_b, "Round-trip decode mismatch!"
        assert tok.decode(full_ids_b[-2:], skip_special_tokens=False) == spec["answer"] + IM_END

        branch_ids = full_ids_b[s_fork:]
        branch_labels = [-100] * (len(branch_ids) - 2) + branch_ids[-2:]

        # Map each hop's gold fact to exact token span & capped microblocks (<= 16)
        hop_tok_spans: list[tuple[int, int]] = []
        for tag, hop_ans in zip(spec["hop_tags"], spec["hop_answers"]):
            rs, re_ = rel_fact_spans[tag]
            abs_s = header_char_offset + rs
            abs_e = header_char_offset + re_
            fact_txt = doc_text[abs_s:abs_e]
            # Anchor directly on the hop's answer entity inside the fact for tight microblock coverage
            a_rel_s, a_rel_e = find_answer_char_span_in_body(fact_txt, " " + hop_ans)
            ts, te = char_span_to_token_span(doc_offsets, abs_s + a_rel_s, abs_s + a_rel_e)
            assert te <= s_fork - W_LOCAL, f"Gold fact token {te} too close to s_fork={s_fork}"
            hop_tok_spans.append((ts, te))

        expand_r = 1 if len(hop_tok_spans) <= 5 else 0
        gold_blocks, hop_blocks = select_capped_gold_microblocks(
            hop_tok_spans, max_legal_block=max_legal_block, expand_radius=expand_r, cap=MAX_GOLD_BLOCKS
        )

        branches_out.append(
            {
                "branch_idx": b_idx,
                "graph_type": spec["graph_type"],
                "hops": spec["hops"],
                "question": spec["q_str"].strip(),
                "answer": spec["answer"],
                "chain_entities": spec["chain_entities"],
                "prompt_len": SEQ_LEN - 2,
                "total_len": SEQ_LEN,
                "s_k": s_k,
                "keep_mask_start_in_branch": s_k - s_fork,
                "branch_ids": branch_ids,
                "branch_labels": branch_labels,
                "gold_fact_token_spans": [list(sp) for sp in hop_tok_spans],
                "gold_microblocks": gold_blocks,
                "gold_hop_microblocks": hop_blocks,
                "hop_answers": spec["hop_answers"],
            }
        )

    return {
        "row_id": f"A1_{row_idx:04d}",
        "bucket": "A1",
        "bucket_name": "synth_multihop_graph",
        "is_forked": True,
        "seq_len": SEQ_LEN,
        "s_fork": s_fork,
        "num_branches": K,
        "num_competitor_facts": len(facts),
        "haystack_source": "pg19_train" if use_pg19 else "ghrepos_train",
        "haystack_doc_id": doc_id,
        "opener_id": opener_idx,
        "opener_str": opener_str,
        "jitter_str": jitter_str,
        "jitter_shift": jitter_shift,
        "prefix_ids": prefix_ids,
        "branches": branches_out,
    }


def _build_musique_16k_row(
    row_id: str,
    bucket: str,
    tok: PreTrainedTokenizerBase,
    question: str,
    answer: str,
    orig_paragraphs: list[tuple[str, str, bool]],  # (title, body, is_support)
    hop_info: list[dict[str, Any]],  # [{"support_orig_idx": int, "answer": str}]
    distractor_pool: Sequence[tuple[str, str, str]],  # (hash, title, body)
    opener_idx: int,
    jitter_shift: int,
    rng: random.Random,
    answer_aliases: list[str] | None = None,
) -> dict[str, Any]:
    """Assemble an exact 16,384-token MuSiQue row with last 3 paragraphs pure distractors."""
    answer = unicodedata.normalize("NFC", answer.strip())
    question = unicodedata.normalize("NFC", question.strip())
    # Separate original supporting vs non-supporting paragraphs
    existing_hashes = {norm_para_hash(body) for _, body, _ in orig_paragraphs}
    existing_titles = {title.lower() for title, _, _ in orig_paragraphs if title}

    # Build indexed list of original paragraphs so we can track each hop's support paragraph
    para_items: list[dict[str, Any]] = []
    for idx, (title, body, is_sup) in enumerate(orig_paragraphs):
        para_items.append(
            {
                "orig_idx": idx,
                "title": _sanitize_haystack_text(title),
                "body": _sanitize_haystack_text(body),
                "is_support": is_sup,
            }
        )

    # Sample extra clean distractors until we comfortably exceed 16,384 tokens (~72,000 chars)
    total_chars = sum(len(p["title"]) + len(p["body"]) + 16 for p in para_items)
    extra_distractors: list[dict[str, Any]] = []
    n_pool = len(distractor_pool)
    attempts = 0
    while total_chars < 88_000 and attempts < 4000:
        attempts += 1
        h, title, body = distractor_pool[rng.randrange(n_pool)]
        if h in existing_hashes or (title and title.lower() in existing_titles):
            continue
        existing_hashes.add(h)
        if title:
            existing_titles.add(title.lower())
        clean_b = _sanitize_haystack_text(body)
        extra_distractors.append(
            {"orig_idx": -1, "title": _sanitize_haystack_text(title), "body": clean_b, "is_support": False}
        )
        total_chars += len(title) + len(clean_b) + 16

    # Guarantee last 3 paragraphs are pure distractors!
    assert len(extra_distractors) >= 6, "Not enough clean distractors to pad 16K MuSiQue row"
    # Shuffle all original paragraphs + earlier extra distractors
    front_pool = para_items + extra_distractors[:-3]
    rng.shuffle(front_pool)
    tail_3_distractors = extra_distractors[-3:]

    # Check how many front paragraphs fit while leaving room for ALL supporting paragraphs + tail_3
    # Keep ALL supporting paragraphs in front_kept, plus non-supporting front paragraphs up to ~15,200 tokens
    if bucket == "A2":
        q_text = f"\n\nQuestion: {question}\nShort exact answer only."
    else:
        q_text = f"\n\nQuery: {question}\nBrief reply only."
    suffix_text = q_text + ASSISTANT_PREFIX + answer + IM_END
    suffix_ids = tok.encode(suffix_text, add_special_tokens=False)
    prompt_tail_ids = tok.encode(q_text + ASSISTANT_PREFIX, add_special_tokens=False)
    ans_tok_len = len(suffix_ids) - len(prompt_tail_ids)
    assert ans_tok_len >= 2

    def _fmt_para(p: dict[str, Any]) -> str:
        t = p["title"].strip()
        return f"{t}\n{p['body']}\n\n" if t else f"{p['body']}\n\n"

    tail_3_text = "".join(_fmt_para(p) for p in tail_3_distractors)
    tail_3_toks = len(tok.encode(tail_3_text, add_special_tokens=False))
    # Reserve >= TAIL_WINDOW + W_LOCAL + 128 pure distractor tokens (and >= 3 paragraphs) at the tail
    # so EVERY supporting paragraph sits strictly in the remote candidate set (< s_k - W_LOCAL)!
    min_tail_distractor_toks = TAIL_WINDOW + W_LOCAL + 128
    while tail_3_toks < min_tail_distractor_toks and len(front_pool) > 0:
        moved = False
        for k in range(len(front_pool) - 1, -1, -1):
            if not front_pool[k]["is_support"]:
                tail_3_distractors.insert(0, front_pool.pop(k))
                tail_3_text = "".join(_fmt_para(p) for p in tail_3_distractors)
                tail_3_toks = len(tok.encode(tail_3_text, add_special_tokens=False))
                moved = True
                break
        if not moved:
            break

    # Pick opener + space/tab jitter using non-whitespace start of body preview
    first_para_preview = _fmt_para(front_pool[0]).lstrip(" \t\r\n") if front_pool else "Passage"
    op_idx, op_str, jit_str, shift = pick_opener_and_jitter(
        tok, first_para_preview, rng, opener_idx=opener_idx, target_shift=jitter_shift
    )
    header = "<|im_start|>user\n" + op_str + jit_str

    # Budget tokens for front_pool so ALL support paragraphs sit strictly before s_k - W_LOCAL
    budget_front_toks = SEQ_LEN - len(suffix_ids) - tail_3_toks - 128

    # First ensure all supporting paragraphs are in `selected_front`
    support_set = [p for p in front_pool if p["is_support"]]
    nonsup_list = [p for p in front_pool if not p["is_support"]]

    # Measure support tokens
    sup_toks = sum(len(tok.encode(_fmt_para(p), add_special_tokens=False)) for p in support_set)
    kept_nonsup: list[dict[str, Any]] = []
    acc_toks = sup_toks
    for p in nonsup_list:
        pt = len(tok.encode(_fmt_para(p), add_special_tokens=False))
        if acc_toks + pt <= budget_front_toks:
            kept_nonsup.append(p)
            acc_toks += pt
        elif acc_toks < budget_front_toks - 80:
            continue
        else:
            break

    # Grab one extra pure distractor to serve as the exact length-alignment filler placed JUST BEFORE tail_3
    filler_para = None
    for p in nonsup_list:
        if p not in kept_nonsup and len(p["body"]) >= 400:
            filler_para = p
            break
    if filler_para is None:
        # Take extra from distractor_pool
        while True:
            h, title, body = distractor_pool[rng.randrange(n_pool)]
            if h not in existing_hashes and len(body) >= 400:
                filler_para = {
                    "orig_idx": -1,
                    "title": title,
                    "body": _sanitize_haystack_text(body),
                    "is_support": False,
                }
                break

    # Shuffle kept front paragraphs (supporting + non-supporting)
    assembled_front = support_set + kept_nonsup
    rng.shuffle(assembled_front)

    # Record exact character positions of each supporting paragraph (both full title+body and body-only) in front_text
    front_parts: list[str] = [header]
    cursor = len(header)
    support_char_bounds: dict[int, tuple[int, int, str]] = {}
    support_para_char_bounds: dict[int, tuple[int, int]] = {}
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
            support_char_bounds[p["orig_idx"]] = (bs, be, p["body"])
            support_para_char_bounds[p["orig_idx"]] = (ps, be)

    front_text = "".join(front_parts)
    # Build filler text big enough to exceed SEQ_LEN so trim_text_to_exact_tokens trims cleanly
    filler_chunks = [_fmt_para(filler_para)]
    # Add additional unused distractors to filler if needed so total > SEQ_LEN
    front_toks = len(tok.encode(front_text, add_special_tokens=False))
    need_toks = SEQ_LEN - front_toks - tail_3_toks - len(suffix_ids)
    while len(tok.encode("".join(filler_chunks), add_special_tokens=False)) < need_toks + 128:
        h, title, body = distractor_pool[rng.randrange(n_pool)]
        if h in existing_hashes:
            continue
        existing_hashes.add(h)
        filler_chunks.append(
            _fmt_para({"title": title, "body": _sanitize_haystack_text(body)})
        )
    filler_text = "".join(filler_chunks)

    # Assemble exact 16,384 tokens: front_text + trimmed_filler + "\n\n" + tail_3_text + suffix_text
    # Notice ALL support paragraphs are inside `front_text` (unchanged!), and tail_3_distractors are
    # GUARANTEED to be the last >= 3 pure distractor paragraphs!
    full_text, full_ids = trim_text_to_exact_tokens(
        tok,
        front_text,
        filler_text,
        "\n\n" + tail_3_text + suffix_text,
        target_tokens=SEQ_LEN,
    )
    assert len(full_ids) == SEQ_LEN
    assert tok.decode(full_ids) == full_text

    # Compute labels (supervise raw `<answer><|im_end|>` only)
    prompt_text = full_text[: len(full_text) - len(answer + IM_END)]
    prompt_ids = tok.encode(prompt_text, add_special_tokens=False)
    assert full_ids[: len(prompt_ids)] == prompt_ids, "Prompt/answer BPE boundary mismatch!"
    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids) :]

    s_k = compute_s_k(len(prompt_ids), TAIL_WINDOW)
    max_legal_block = (s_k - W_LOCAL - 1) // R_BLOCK

    # Locate exact per-hop answer microblocks (±1 capped at <= 16)
    enc = tok(full_text, add_special_tokens=False, return_offsets_mapping=True)
    offsets = enc["offset_mapping"]
    assert enc["input_ids"] == full_ids

    hop_tok_spans: list[tuple[int, int]] = []
    hop_answers: list[str] = []
    for h in hop_info:
        sup_idx = h["support_orig_idx"]
        bs, be, body = support_char_bounds[sup_idx]
        h_ans = unicodedata.normalize("NFC", h["answer"])
        rs, re_ = find_answer_char_span_in_body(body, h_ans)
        ts, te = char_span_to_token_span(offsets, bs + rs, bs + re_)
        assert te <= s_k - W_LOCAL, (
            f"{row_id}: hop answer token {te} falls inside local/tail window (s_k={s_k})"
        )
        hop_tok_spans.append((ts, te))
        hop_answers.append(h_ans)

    gold_blocks, hop_blocks = select_capped_gold_microblocks(
        hop_tok_spans, max_legal_block=max_legal_block, expand_radius=1, cap=MAX_GOLD_BLOCKS
    )

    # Full supporting paragraph microblocks (title + bridge entities + body, strictly legal remote, superset of gold_blocks)
    min_blk = math.ceil(N_SINK / R_BLOCK)  # = 1
    para_blocks_set: set[int] = set(gold_blocks)
    for ps, pe in support_para_char_bounds.values():
        pts, pte = char_span_to_token_span(offsets, ps, pe)
        bs_blk = max(min_blk, pts // R_BLOCK)
        be_blk = min(max_legal_block, max(pts, pte - 1) // R_BLOCK)
        if bs_blk <= be_blk:
            para_blocks_set.update(range(bs_blk, be_blk + 1))
    gold_para_blocks = sorted(para_blocks_set)

    return {
        "row_id": row_id,
        "bucket": bucket,
        "bucket_name": "musique_r7_cleanroom" if bucket == "A2" else "eval_musique_16k",
        "is_forked": False,
        "seq_len": SEQ_LEN,
        "prompt_len": len(prompt_ids),
        "s_k": s_k,
        "hops": len(hop_info),
        "question": question,
        "answer": answer,
        "answer_aliases": answer_aliases or [],
        "last_3_paragraphs_pure_distractors": True,
        "num_tail_pure_distractors": len(tail_3_distractors),
        "opener_id": op_idx,
        "opener_str": op_str,
        "jitter_str": jit_str,
        "jitter_shift": shift,
        "input_ids": full_ids,
        "labels": labels,
        "gold_answer_token_spans": [list(sp) for sp in hop_tok_spans],
        "gold_microblocks": gold_blocks,
        "gold_hop_microblocks": hop_blocks,
        "gold_para_microblocks": gold_para_blocks,
        "hop_answers": hop_answers,
    }


def build_a3_code_row(
    row_idx: int,
    tok: PreTrainedTokenizerBase,
    train_entities: Sequence[str],
    gh_pool: CleanHaystackPool,
    hops: int,
    rng: random.Random,
) -> dict[str, Any]:
    """Build one A3 16,384-token real GitHub haystack row with injected 2-4 hop code chains."""
    doc_id, raw_code = gh_pool.sample_text_chars(min_chars=75_000, rng=rng)
    style = "const" if (row_idx % 2 == 0) else "func"

    # Sample chain entities + competing code bindings
    pool_ents = rng.sample(list(train_entities), 520)
    nodes = pool_ents[: hops + 1]  # nodes[0] -> ... -> nodes[hops] (answer)
    target = nodes[-1]
    ptr = hops + 1

    snippets: list[tuple[str, str]] = []
    hop_tags: list[str] = []
    hop_answers: list[str] = []

    if style == "const":
        # Constant propagation chain across modules (every entity strictly space-delimited!)
        for h in range(hops):
            u, v = nodes[h], nodes[h + 1]
            tag = f"gold_h{h}"
            if h < hops - 1:
                snip = f"\n# config_link\nCONST_MAP[ {u} ] = CONST_MAP[ {v} ]\n"
            else:
                snip = f"\n# config_leaf\nCONST_MAP[ {u} ] = {v}\n"
            snippets.append((tag, snip))
            hop_tags.append(tag)
            hop_answers.append(v)
            # 3 competing sibling constants sharing node name with different prefixes
            for pref in ("AUX", "ALT", "BAK"):
                dec = pool_ents[ptr]
                ptr += 1
                snippets.append((f"comp_h{h}_{pref}", f"\n{pref}_MAP[ {u} ] = {dec}\n"))
        # Add 120 distractor constants
        for di in range(120):
            s_e, t_e = pool_ents[ptr], pool_ents[ptr + 1]
            ptr += 2
            snippets.append((f"dist_{di}", f"\nCONST_MAP[ {s_e} ] = {t_e}\n"))
        q_str = (
            f"\n\nTrace Python constant CONST_MAP[ {nodes[0]} ] to its final value. "
            "Output one word only."
        )
    else:
        # Function-call return chain (every entity strictly space-delimited!)
        for h in range(hops):
            u, v = nodes[h], nodes[h + 1]
            tag = f"gold_h{h}"
            if h < hops - 1:
                snip = f"\n# handler_link\nCALL_GRAPH[ {u} ] = lambda: CALL_GRAPH[ {v} ]()\n"
            else:
                snip = f"\n# handler_leaf\nCALL_GRAPH[ {u} ] = lambda: {v}\n"
            snippets.append((tag, snip))
            hop_tags.append(tag)
            hop_answers.append(v)
            for pref in ("AUX", "ALT", "BAK"):
                dec = pool_ents[ptr]
                ptr += 1
                snippets.append((f"comp_h{h}_{pref}", f"\n{pref}_GRAPH[ {u} ] = lambda: {dec}\n"))
        for di in range(100):
            s_e, t_e = pool_ents[ptr], pool_ents[ptr + 1]
            ptr += 2
            snippets.append((f"dist_{di}", f"\nCALL_GRAPH[ {s_e} ] = lambda: {t_e}\n"))
        q_str = (
            f"\n\nEvaluate CALL_GRAPH[ {nodes[0]} ]() to its final returned value. "
            "Output one word only."
        )

    rng.shuffle(snippets)
    suffix_text = q_str + ASSISTANT_PREFIX + target + IM_END
    op_idx, op_str, jit_str, shift = pick_opener_and_jitter(
        tok, raw_code, rng, opener_idx=row_idx % len(NATURAL_OPENERS), target_shift=row_idx % 4
    )
    header = "<|im_start|>user\n" + op_str + jit_str

    # Embed snippets adaptively so even dense-symbol GitHub repos leave >= 1,400 tail tokens
    body_text = ""
    rel_spans: dict[str, tuple[int, int]] = {}
    for pref_chars in (36_000, 22_000, 12_000, 6_000, 2_000, 0):
        body_text, rel_spans = _embed_facts_in_haystack_text(
            snippets, raw_code, rng, target_prefix_chars=pref_chars
        )
        if len(tok.encode(header + body_text, add_special_tokens=False)) <= SEQ_LEN - 1500:
            break

    p_len_a3 = len(tok.encode(header + body_text + "\n", add_special_tokens=False))
    tail_code = _ensure_enough_pad(tok, raw_code[38_000:74_000], gh_pool, SEQ_LEN - p_len_a3, rng)

    full_text, full_ids = trim_text_to_exact_tokens(
        tok, header + body_text + "\n", tail_code, suffix_text, target_tokens=SEQ_LEN
    )
    prompt_text = full_text[: len(full_text) - len(target + IM_END)]
    prompt_ids = tok.encode(prompt_text, add_special_tokens=False)
    assert full_ids[: len(prompt_ids)] == prompt_ids
    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids) :]

    s_k = compute_s_k(len(prompt_ids), TAIL_WINDOW)
    max_legal_block = (s_k - W_LOCAL - 1) // R_BLOCK

    enc = tok(full_text, add_special_tokens=False, return_offsets_mapping=True)
    offsets = enc["offset_mapping"]
    assert enc["input_ids"] == full_ids

    header_off = len(header)
    hop_tok_spans: list[tuple[int, int]] = []
    for tag, h_ans in zip(hop_tags, hop_answers):
        rs, re_ = rel_spans[tag]
        snip = full_text[header_off + rs : header_off + re_]
        a_s, a_e = find_answer_char_span_in_body(snip, " " + h_ans)
        ts, te = char_span_to_token_span(offsets, header_off + rs + a_s, header_off + rs + a_e)
        assert te <= s_k - W_LOCAL, f"A3_{row_idx}: gold snippet at {te} >= s_k-W_LOCAL"
        hop_tok_spans.append((ts, te))

    gold_blocks, hop_blocks = select_capped_gold_microblocks(
        hop_tok_spans, max_legal_block=max_legal_block, expand_radius=1, cap=MAX_GOLD_BLOCKS
    )

    return {
        "row_id": f"A3_{row_idx:04d}",
        "bucket": "A3",
        "bucket_name": "code_synth_multihop",
        "is_forked": False,
        "seq_len": SEQ_LEN,
        "prompt_len": len(prompt_ids),
        "s_k": s_k,
        "hops": hops,
        "code_style": style,
        "chain_entities": nodes,
        "question": q_str.strip(),
        "answer": target,
        "haystack_source": "ghrepos_train",
        "haystack_doc_id": doc_id,
        "opener_id": op_idx,
        "opener_str": op_str,
        "jitter_str": jit_str,
        "jitter_shift": shift,
        "input_ids": full_ids,
        "labels": labels,
        "gold_fact_token_spans": [list(sp) for sp in hop_tok_spans],
        "gold_microblocks": gold_blocks,
        "gold_hop_microblocks": hop_blocks,
        "hop_answers": hop_answers,
    }


def build_a4_singlehop_row(
    row_idx: int,
    tok: PreTrainedTokenizerBase,
    train_entities: Sequence[str],
    pg19_pool: CleanHaystackPool,
    gh_pool: CleanHaystackPool,
    variant: str,  # "lookup_d4" or "vt_k1"
    rng: random.Random,
) -> dict[str, Any]:
    """Build one A4 pure single-hop (k=1, ZERO 2-hop items, 1,024 competitors) 16K row."""
    use_pg19 = rng.random() < 0.70
    pool = pg19_pool if use_pg19 else gh_pool
    doc_id, raw_hay = pool.sample_text_chars(min_chars=90_000, rng=rng)

    facts: list[tuple[str, str]] = []
    if variant == "lookup_d4":
        # Strictly disjoint source (256) and target (1,024) sets -> mathematically ZERO 2-hop chains!
        chosen = rng.sample(list(train_entities), 256 + 1024)
        sources = chosen[:256]
        targets = chosen[256:]
        target_src_idx = rng.randrange(256)
        target_rel_idx = rng.randrange(4)
        target_src = sources[target_src_idx]
        target_rel = _RELATIONS[target_rel_idx]
        target_ans = ""
        t_ptr = 0
        for si, src in enumerate(sources):
            for ri, rel in enumerate(_RELATIONS):
                dst = targets[t_ptr]
                t_ptr += 1
                is_gold = (si == target_src_idx) and (ri == target_rel_idx)
                tag = "gold_h0" if is_gold else f"comp_{si}_{ri}"
                if is_gold:
                    target_ans = dst
                facts.append((tag, f"\nThe {rel} of {src} is {dst}.\n"))
        q_str = f"\n\nLookup {target_rel} of {target_src}. Output one word only."
    else:
        # VT-k1: 1,024 competing assignments VAR_<src> = <dst> with sources ∩ targets == ∅!
        chosen = rng.sample(list(train_entities), 2048)
        sources = chosen[:1024]
        targets = chosen[1024:]
        gold_idx = rng.randrange(1024)
        target_src = sources[gold_idx]
        target_ans = targets[gold_idx]
        for i in range(1024):
            tag = "gold_h0" if i == gold_idx else f"comp_{i}"
            facts.append((tag, f"\nVAR[ {sources[i]} ] = {targets[i]}\n"))
        q_str = f"\n\nValue assigned to VAR[ {target_src} ]? Output one word only."

    assert len(facts) == 1024
    rng.shuffle(facts)
    suffix_text = q_str + ASSISTANT_PREFIX + target_ans + IM_END

    op_idx, op_str, jit_str, shift = pick_opener_and_jitter(
        tok, raw_hay, rng, opener_idx=row_idx % len(NATURAL_OPENERS), target_shift=row_idx % 4
    )
    header = "<|im_start|>user\n" + op_str + jit_str

    body_text = ""
    rel_spans: dict[str, tuple[int, int]] = {}
    for pref_chars in (16_000, 10_000, 5_000, 2_500, 1_000, 0):
        body_text, rel_spans = _embed_facts_in_haystack_text(
            facts, raw_hay, rng, target_prefix_chars=pref_chars
        )
        if len(tok.encode(header + body_text, add_special_tokens=False)) <= SEQ_LEN - 1400:
            break

    p_len_a4 = len(tok.encode(header + body_text + "\n", add_special_tokens=False))
    tail_pad = _ensure_enough_pad(tok, raw_hay[20_000:55_000], pool, SEQ_LEN - p_len_a4, rng)
    full_text, full_ids = trim_text_to_exact_tokens(
        tok, header + body_text + "\n", tail_pad, suffix_text, target_tokens=SEQ_LEN
    )
    prompt_text = full_text[: len(full_text) - len(target_ans + IM_END)]
    prompt_ids = tok.encode(prompt_text, add_special_tokens=False)
    assert full_ids[: len(prompt_ids)] == prompt_ids
    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids) :]

    s_k = compute_s_k(len(prompt_ids), TAIL_WINDOW)
    max_legal_block = (s_k - W_LOCAL - 1) // R_BLOCK

    enc = tok(full_text, add_special_tokens=False, return_offsets_mapping=True)
    offsets = enc["offset_mapping"]
    assert enc["input_ids"] == full_ids

    rs, re_ = rel_spans["gold_h0"]
    abs_s = len(header) + rs
    abs_e = len(header) + re_
    fact_txt = full_text[abs_s:abs_e]
    a_s, a_e = find_answer_char_span_in_body(fact_txt, " " + target_ans)
    ts, te = char_span_to_token_span(offsets, abs_s + a_s, abs_s + a_e)
    assert te <= s_k - W_LOCAL

    gold_blocks, hop_blocks = select_capped_gold_microblocks(
        [(ts, te)], max_legal_block=max_legal_block, expand_radius=1, cap=MAX_GOLD_BLOCKS
    )

    return {
        "row_id": f"A4_{row_idx:04d}",
        "bucket": "A4",
        "bucket_name": "singlehop_guard",
        "is_forked": False,
        "seq_len": SEQ_LEN,
        "prompt_len": len(prompt_ids),
        "s_k": s_k,
        "hops": 1,
        "variant": variant,
        "num_competitor_facts": 1024,
        "query_entity": target_src,
        "question": q_str.strip(),
        "answer": target_ans,
        "haystack_source": "pg19_train" if use_pg19 else "ghrepos_train",
        "haystack_doc_id": doc_id,
        "opener_id": op_idx,
        "opener_str": op_str,
        "jitter_str": jit_str,
        "jitter_shift": shift,
        "input_ids": full_ids,
        "labels": labels,
        "gold_fact_token_spans": [[ts, te]],
        "gold_microblocks": gold_blocks,
        "gold_hop_microblocks": hop_blocks,
        "hop_answers": [target_ans],
    }


def build_r1_native_lm_row(
    row_idx: int,
    tok: PreTrainedTokenizerBase,
    pg19_pool: CleanHaystackPool,
    gh_pool: CleanHaystackPool,
    use_pg19: bool,
    rng: random.Random,
) -> dict[str, Any]:
    """Build one R1 clean train-cluster native 16,384-token LM window."""
    pool = pg19_pool if use_pg19 else gh_pool
    doc_id, raw_text = pool.sample_text_chars(min_chars=115_000, rng=rng)
    raw_text = _ensure_enough_pad(tok, raw_text, pool, SEQ_LEN, rng)
    full_text, full_ids = trim_text_to_exact_tokens(
        tok, "", raw_text, "", target_tokens=SEQ_LEN
    )
    assert len(full_ids) == SEQ_LEN
    assert "Answer:" not in full_text and "Evidence:" not in full_text
    return {
        "row_id": f"R1_{row_idx:04d}",
        "bucket": "R1",
        "bucket_name": "retention_long_lm",
        "is_forked": False,
        "seq_len": SEQ_LEN,
        "prompt_len": SEQ_LEN,
        "s_k": SEQ_LEN - TAIL_WINDOW,
        "haystack_source": "pg19_train" if use_pg19 else "ghrepos_train",
        "haystack_doc_id": doc_id,
        "input_ids": full_ids,
        "labels": list(full_ids),
    }


def build_vt_final_eval_row(
    row_idx: int,
    tok: PreTrainedTokenizerBase,
    eval_entities: Sequence[str],
    pg19_val_pool: CleanHaystackPool,
    hops: int,
    rng: random.Random,
) -> dict[str, Any]:
    """Build one independent 16K VT-final eval graph (k=2..8) on PG19 val + eval_entities."""
    doc_id, raw_hay = pg19_val_pool.sample_text_chars(min_chars=90_000, rng=rng)

    # Sample strictly from eval_entities (1,600 entities)
    chosen = rng.sample(list(eval_entities), 1200)
    nodes = chosen[: hops + 1]
    rels = [rng.choice(_RELATIONS) for _ in range(hops)]
    gold_set = set(nodes)
    ptr = hops + 1

    facts: list[tuple[str, str]] = []
    hop_tags: list[str] = []
    hop_answers: list[str] = []

    for h in range(hops):
        u, v, r_gold = nodes[h], nodes[h + 1], rels[h]
        tag = f"gold_h{h}"
        facts.append((tag, f"\nRecord: {u} [{r_gold}] => {v}.\n"))
        hop_tags.append(tag)
        hop_answers.append(v)
        for r_alt in _RELATIONS:
            if r_alt == r_gold:
                continue
            dec = chosen[ptr]
            ptr += 1
            facts.append((f"comp_h{h}_{r_alt}", f"\nRecord: {u} [{r_alt}] => {dec}.\n"))

    # Add competing D_out=4 background facts up to 512 facts (using strictly non-gold eval entities)
    bg_nodes = [e for e in eval_entities if e not in gold_set]
    bg_srcs = rng.sample(bg_nodes, 160)
    bg_targs = [e for e in bg_nodes if e not in set(bg_srcs)]
    for si, src in enumerate(bg_srcs):
        if len(facts) >= 512:
            break
        targs = rng.sample(bg_targs, 4)
        for ri, rel in enumerate(_RELATIONS):
            if len(facts) >= 512:
                break
            facts.append((f"bg_{si}_{ri}", f"\nRecord: {src} [{rel}] => {targs[ri]}.\n"))

    rng.shuffle(facts)
    path_str = " -> ".join(rels)
    q_str = f"\n\nEval trace from {nodes[0]} along {path_str}. Single word only."
    target = nodes[-1]
    suffix_text = q_str + ASSISTANT_PREFIX + target + IM_END

    op_idx, op_str, jit_str, shift = pick_opener_and_jitter(
        tok, raw_hay, rng, opener_idx=row_idx % len(NATURAL_OPENERS), target_shift=row_idx % 4
    )
    header = "<|im_start|>user\n" + op_str + jit_str

    body_text = ""
    rel_spans: dict[str, tuple[int, int]] = {}
    for pref_chars in (26_000, 16_000, 8_000, 4_000, 1_000, 0):
        body_text, rel_spans = _embed_facts_in_haystack_text(
            facts, raw_hay, rng, target_prefix_chars=pref_chars
        )
        if len(tok.encode(header + body_text, add_special_tokens=False)) <= SEQ_LEN - 1400:
            break

    p_len_vt = len(tok.encode(header + body_text + "\n", add_special_tokens=False))
    tail_pad = _ensure_enough_pad(tok, raw_hay[28_000:65_000], pg19_val_pool, SEQ_LEN - p_len_vt, rng)

    full_text, full_ids = trim_text_to_exact_tokens(
        tok, header + body_text + "\n", tail_pad, suffix_text, target_tokens=SEQ_LEN
    )
    prompt_text = full_text[: len(full_text) - len(target + IM_END)]
    prompt_ids = tok.encode(prompt_text, add_special_tokens=False)
    assert full_ids[: len(prompt_ids)] == prompt_ids
    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids) :]

    s_k = compute_s_k(len(prompt_ids), TAIL_WINDOW)
    max_legal_block = (s_k - W_LOCAL - 1) // R_BLOCK

    enc = tok(full_text, add_special_tokens=False, return_offsets_mapping=True)
    offsets = enc["offset_mapping"]
    assert enc["input_ids"] == full_ids

    header_off = len(header)
    hop_tok_spans: list[tuple[int, int]] = []
    for tag, h_ans in zip(hop_tags, hop_answers):
        rs, re_ = rel_spans[tag]
        fact_txt = full_text[header_off + rs : header_off + re_]
        a_s, a_e = find_answer_char_span_in_body(fact_txt, " " + h_ans)
        ts, te = char_span_to_token_span(offsets, header_off + rs + a_s, header_off + rs + a_e)
        assert te <= s_k - W_LOCAL
        hop_tok_spans.append((ts, te))

    expand_r = 1 if hops <= 5 else 0
    gold_blocks, hop_blocks = select_capped_gold_microblocks(
        hop_tok_spans, max_legal_block=max_legal_block, expand_radius=expand_r, cap=MAX_GOLD_BLOCKS
    )

    return {
        "row_id": f"EVAL_VT_{row_idx:04d}",
        "bucket": "eval_vt_final",
        "is_forked": False,
        "seq_len": SEQ_LEN,
        "prompt_len": len(prompt_ids),
        "s_k": s_k,
        "hops": hops,
        "start_entity": nodes[0],
        "relations": rels,
        "chain_entities": nodes,
        "question": q_str.strip(),
        "answer": target,
        "haystack_source": "pg19_val",
        "haystack_doc_id": doc_id,
        "cluster_id": doc_id,
        "opener_id": op_idx,
        "opener_str": op_str,
        "jitter_str": jit_str,
        "jitter_shift": shift,
        "input_ids": full_ids,
        "labels": labels,
        "gold_fact_token_spans": [list(sp) for sp in hop_tok_spans],
        "gold_microblocks": gold_blocks,
        "gold_hop_microblocks": hop_blocks,
        "hop_answers": hop_answers,
    }


# ==============================================================================
# Stage 3: Full Build Orchestrator (16-Worker Fork Parallelism)
# ==============================================================================

_MP_SHARED: dict[str, Any] = {}
_MP_TOK: PreTrainedTokenizerBase | None = None


def _mp_worker_init() -> None:
    global _MP_TOK
    _MP_TOK = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)


def _worker_a1(arg: tuple[int, str, int, int]) -> dict[str, Any]:
    idx, gtype, hops, row_seed = arg
    assert _MP_TOK is not None
    return build_a1_row(
        idx,
        _MP_TOK,
        _MP_SHARED["train_entities"],
        _MP_SHARED["pg19_train_pool"],
        _MP_SHARED["gh_train_pool"],
        gtype,
        hops,
        random.Random(row_seed),
    )


def _worker_a2(arg: tuple[int, dict[str, Any], int]) -> dict[str, Any]:
    idx, cand, row_seed = arg
    assert _MP_TOK is not None
    ctx = cand["context"]
    spans = cand["paragraph_char_spans"]
    titles = cand["paragraph_titles"]
    sup_set = set(cand["supporting_paragraph_indices"])
    orig_paras: list[tuple[str, str, bool]] = []
    p_keys = sorted(spans.keys(), key=lambda x: int(x))
    idx_map: dict[int, int] = {}
    for new_i, pk in enumerate(p_keys):
        ps, pe = spans[pk]
        orig_i = int(pk)
        idx_map[orig_i] = new_i
        orig_paras.append((titles.get(pk, ""), ctx[ps:pe], orig_i in sup_set))
    hop_info = [
        {
            "support_orig_idx": idx_map[int(h["paragraph_support_idx"])],
            "answer": h["answer"],
        }
        for h in cand["question_decomposition"]
    ]
    return _build_musique_16k_row(
        row_id=f"A2_{idx:04d}",
        bucket="A2",
        tok=_MP_TOK,
        question=cand["question"],
        answer=cand["answer"],
        orig_paragraphs=orig_paras,
        hop_info=hop_info,
        distractor_pool=_MP_SHARED["clean_dist_pool"],
        opener_idx=idx % len(NATURAL_OPENERS),
        jitter_shift=idx % 4,
        rng=random.Random(row_seed),
    )


def _worker_a3(arg: tuple[int, int, int]) -> dict[str, Any]:
    idx, hops, row_seed = arg
    assert _MP_TOK is not None
    return build_a3_code_row(
        idx, _MP_TOK, _MP_SHARED["train_entities"], _MP_SHARED["gh_train_pool"], hops, random.Random(row_seed)
    )


def _worker_a4(arg: tuple[int, str, int]) -> dict[str, Any]:
    idx, variant, row_seed = arg
    assert _MP_TOK is not None
    return build_a4_singlehop_row(
        idx,
        _MP_TOK,
        _MP_SHARED["train_entities"],
        _MP_SHARED["pg19_train_pool"],
        _MP_SHARED["gh_train_pool"],
        variant,
        random.Random(row_seed),
    )


def _worker_r1(arg: tuple[int, bool, int]) -> dict[str, Any]:
    idx, use_pg, row_seed = arg
    assert _MP_TOK is not None
    return build_r1_native_lm_row(
        idx, _MP_TOK, _MP_SHARED["pg19_train_pool"], _MP_SHARED["gh_train_pool"], use_pg, random.Random(row_seed)
    )


def _worker_vt_eval(arg: tuple[int, int, int]) -> dict[str, Any]:
    idx, hops, row_seed = arg
    assert _MP_TOK is not None
    return build_vt_final_eval_row(
        idx, _MP_TOK, _MP_SHARED["eval_entities"], _MP_SHARED["pg19_val_pool"], hops, random.Random(row_seed)
    )


def _worker_mus_eval(arg: tuple[int, dict[str, Any], int]) -> dict[str, Any]:
    idx, item, row_seed = arg
    assert _MP_TOK is not None
    sup_indices = {int(h["paragraph_support_idx"]) for h in item["question_decomposition"]}
    orig_paras = []
    idx_map = {}
    for new_i, p in enumerate(item["paragraphs"]):
        orig_i = int(p["idx"])
        idx_map[orig_i] = new_i
        orig_paras.append((p.get("title", ""), p.get("paragraph_text", ""), orig_i in sup_indices))
    hop_info = [
        {
            "support_orig_idx": idx_map[int(h["paragraph_support_idx"])],
            "answer": h["answer"],
        }
        for h in item["question_decomposition"]
    ]
    row = _build_musique_16k_row(
        row_id=f"EVAL_MUS_{idx:04d}",
        bucket="eval_musique_16k",
        tok=_MP_TOK,
        question=item["question"],
        answer=item["answer"],
        orig_paragraphs=orig_paras,
        hop_info=hop_info,
        distractor_pool=_MP_SHARED["dev_dist_pool"],
        opener_idx=idx % len(NATURAL_OPENERS),
        jitter_shift=idx % 4,
        rng=random.Random(row_seed),
        answer_aliases=item.get("answer_aliases", []),
    )
    row["musique_dev_id"] = item["id"]
    row["cluster_id"] = item["id"]
    return row


def build_all_datasets(
    out_dir: Path,
    vocab_path: Path,
    cleanroom_path: Path,
    r2_cache_path: Path,
    seed: int = 42,
    num_workers: int = 16,
) -> None:
    t_start = time.monotonic()
    rng = random.Random(seed)

    with vocab_path.open("r", encoding="utf-8") as f:
        vocab = json.load(f)
    train_entities: list[str] = vocab["train_entities"]
    eval_entities: list[str] = vocab["eval_entities"]

    with cleanroom_path.open("r", encoding="utf-8") as f:
        cleanroom = json.load(f)

    # 1. Load NFC-canonical PG19 & GitHub pools (avoid loading Rust tokenizer before fork if cached!)
    hay_cache = r2_cache_path.parent / "clean_haystacks_cache_nfc.json"
    old_hay_cache = r2_cache_path.parent / "clean_haystacks_cache.json"
    if hay_cache.exists():
        with hay_cache.open("r", encoding="utf-8") as f:
            hc = json.load(f)
        pg19_val_pool = CleanHaystackPool(hc["pg19_val"], "pg19_val")
        pg19_train_pool = CleanHaystackPool(hc["pg19_train"], "pg19_train")
        gh_train_pool = CleanHaystackPool(hc["gh_train"], "ghrepos_train")
        print(
            f"[Haystacks] Loaded NFC-canonical pools: pg19_val={len(hc['pg19_val'])}, "
            f"pg19_train={len(hc['pg19_train'])}, gh_train={len(hc['gh_train'])}",
            flush=True,
        )
    else:
        tok_init = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
        if old_hay_cache.exists():
            with old_hay_cache.open("r", encoding="utf-8") as f:
                hc = json.load(f)
            pg19_val_docs_c = _canonicalize_pool_docs(hc["pg19_val"], tok_init)
            pg19_train_docs_c = _canonicalize_pool_docs(hc["pg19_train"], tok_init)
            gh_train_docs_c = _canonicalize_pool_docs(hc["gh_train"], tok_init)
        else:
            eval_shingles, pg19_val_docs = load_eval_shingle_index_all()
            pg19_train_pool_raw, gh_train_pool_raw = load_clean_train_haystacks(
                eval_shingles, max_pg19_docs=500, max_gh_docs=450
            )
            pg19_val_docs_c = _canonicalize_pool_docs(pg19_val_docs, tok_init)
            pg19_train_docs_c = _canonicalize_pool_docs(pg19_train_pool_raw.docs, tok_init)
            gh_train_docs_c = _canonicalize_pool_docs(gh_train_pool_raw.docs, tok_init)
        del tok_init
        pg19_val_pool = CleanHaystackPool(pg19_val_docs_c, "pg19_val")
        pg19_train_pool = CleanHaystackPool(pg19_train_docs_c, "pg19_train")
        gh_train_pool = CleanHaystackPool(gh_train_docs_c, "ghrepos_train")
        hay_cache.parent.mkdir(parents=True, exist_ok=True)
        with hay_cache.open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "pg19_val": pg19_val_docs_c,
                    "pg19_train": pg19_train_docs_c,
                    "gh_train": gh_train_docs_c,
                },
                f,
            )

    # 2. Load clean r7 MuSiQue records, clean train distractor pool, and MuSiQue dev pool
    # Also exclude any MuSiQue paragraph that quotes 13+ words from PG19 val (eval/vt_final_800) or PG19 test
    pg19_eval_shingles = FastShingleIndex()
    for d in pg19_val_pool.docs:
        pg19_eval_shingles.add_text(d["text"])
    if PG19_TEST_PARQUET.exists():
        tbl_pg = pq.read_table(PG19_TEST_PARQUET, columns=["text"])
        for i in range(len(tbl_pg)):
            t_pg = tbl_pg["text"][i].as_py()
            if isinstance(t_pg, str):
                pg19_eval_shingles.add_text(t_pg)
    pg19_eval_shingles.finalize()

    wanted_r7_lines = {c["r7_line_idx"]: c for c in cleanroom["clean_candidates"]}
    clean_r7_full: list[dict[str, Any]] = []
    with R7_CANDIDATES_PATH.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if idx in wanted_r7_lines:
                o = json.loads(line)
                if pg19_eval_shingles.has_overlap(o["context"]):
                    continue
                o["_clean_meta"] = wanted_r7_lines[idx]
                clean_r7_full.append(o)

    wanted_dist_hashes = {d["para_hash"] for d in cleanroom["clean_distractor_pool"]}
    clean_dist_pool: list[tuple[str, str, str]] = []
    seen_dh: set[str] = set()
    with MUSIQUE_TRAIN_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            for p in o["paragraphs"]:
                body = p.get("paragraph_text", "")
                if len(body) < 40:
                    continue
                h = norm_para_hash(body)
                if h in wanted_dist_hashes and h not in seen_dh:
                    seen_dh.add(h)
                    if pg19_eval_shingles.has_overlap(body):
                        continue
                    clean_dist_pool.append((h, p.get("title", ""), body))

    dev_items: list[dict[str, Any]] = []
    dev_dist_pool: list[tuple[str, str, str]] = []
    seen_dev_h: set[str] = set()
    with MUSIQUE_DEV_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            dev_items.append(o)
            for p in o["paragraphs"]:
                body = p.get("paragraph_text", "")
                if len(body) < 40:
                    continue
                h = norm_para_hash(body)
                if h not in seen_dev_h:
                    seen_dev_h.add(h)
                    dev_dist_pool.append((h, p.get("title", ""), body))

    valid_dev: list[dict[str, Any]] = []
    for o in dev_items:
        pmap = {int(p["idx"]): p for p in o["paragraphs"]}
        ok = True
        for h in o["question_decomposition"]:
            p = pmap.get(int(h["paragraph_support_idx"]))
            if p is None:
                ok = False
                break
            try:
                find_answer_char_span_in_body(
                    _sanitize_haystack_text(p.get("paragraph_text", "")),
                    unicodedata.normalize("NFC", h["answer"]),
                )
            except ValueError:
                ok = False
                break
        if ok:
            valid_dev.append(o)

    print(
        f"[Build] Loaded {len(clean_r7_full)} clean r7, {len(clean_dist_pool)} clean train dist, "
        f"{len(valid_dev)} valid dev, {len(dev_dist_pool)} dev dist",
        flush=True,
    )

    # Prepare deterministic schedules before forking
    a1_schedule: list[tuple[str, int]] = (
        [("chain", 2)] * 269
        + [("chain", 3)] * 198
        + [("chain", 4)] * 197
        + [("chain", 5)] * 197
        + [("chain", 6)] * 72
        + [("chain", 7)] * 72
        + [("chain", 8)] * 71
        + [("join_2in", 2)] * 239
        + [("join_2in", 3)] * 119
    )
    assert len(a1_schedule) == 1434
    rng.shuffle(a1_schedule)

    r7_34 = [o for o in clean_r7_full if len(o["question_decomposition"]) >= 3]
    r7_2 = [o for o in clean_r7_full if len(o["question_decomposition"]) == 2]
    rng.shuffle(r7_34)
    rng.shuffle(r7_2)
    chosen_a2 = r7_34[: min(40, len(r7_34))] + r7_2[: 126 - min(40, len(r7_34))]
    assert len(chosen_a2) == 126
    rng.shuffle(chosen_a2)

    a3_hops = [2] * 63 + [3] * 72 + [4] * 45
    assert len(a3_hops) == 180
    rng.shuffle(a3_hops)

    a4_variants = ["lookup_d4"] * 180 + ["vt_k1"] * 180
    rng.shuffle(a4_variants)

    r1_flags = [True] * 105 + [False] * 45
    rng.shuffle(r1_flags)

    vt_hops = [2] * 115 + [3] * 115 + [4] * 114 + [5] * 114 + [6] * 114 + [7] * 114 + [8] * 114
    assert len(vt_hops) == 800
    rng.shuffle(vt_hops)

    rng.shuffle(valid_dev)
    chosen_dev = valid_dev[:256]
    assert len(chosen_dev) == 256

    # Populate read-only shared dict before fork()
    _MP_SHARED.clear()
    _MP_SHARED.update(
        {
            "train_entities": train_entities,
            "eval_entities": eval_entities,
            "pg19_train_pool": pg19_train_pool,
            "gh_train_pool": gh_train_pool,
            "pg19_val_pool": pg19_val_pool,
            "clean_dist_pool": clean_dist_pool,
            "dev_dist_pool": dev_dist_pool,
        }
    )

    ctx_mp = mp.get_context("fork")
    with ctx_mp.Pool(processes=num_workers, initializer=_mp_worker_init) as pool:
        t0 = time.monotonic()
        print(f"[Build] Building A1 (1,434 rows x 4 branches) across {num_workers} workers...", flush=True)
        a1_args = [(i, gt, h, seed * 1_000_000 + 100_000 + i) for i, (gt, h) in enumerate(a1_schedule)]
        a1_rows = pool.map(_worker_a1, a1_args, chunksize=8)
        print(f"[Build] A1 done in {time.monotonic() - t0:.1f}s", flush=True)

        t0 = time.monotonic()
        print(f"[Build] Building A2 (126 rows)...", flush=True)
        a2_args = [(i, c, seed * 1_000_000 + 200_000 + i) for i, c in enumerate(chosen_a2)]
        a2_rows = pool.map(_worker_a2, a2_args, chunksize=4)
        print(f"[Build] A2 done in {time.monotonic() - t0:.1f}s", flush=True)

        t0 = time.monotonic()
        print(f"[Build] Building A3 (180 rows)...", flush=True)
        a3_args = [(i, h, seed * 1_000_000 + 300_000 + i) for i, h in enumerate(a3_hops)]
        a3_rows = pool.map(_worker_a3, a3_args, chunksize=4)
        print(f"[Build] A3 done in {time.monotonic() - t0:.1f}s", flush=True)

        t0 = time.monotonic()
        print(f"[Build] Building A4 (360 rows)...", flush=True)
        a4_args = [(i, v, seed * 1_000_000 + 400_000 + i) for i, v in enumerate(a4_variants)]
        a4_rows = pool.map(_worker_a4, a4_args, chunksize=6)
        print(f"[Build] A4 done in {time.monotonic() - t0:.1f}s", flush=True)

        t0 = time.monotonic()
        print(f"[Build] Building R1 (150 rows)...", flush=True)
        r1_args = [(i, f_, seed * 1_000_000 + 500_000 + i) for i, f_ in enumerate(r1_flags)]
        r1_rows = pool.map(_worker_r1, r1_args, chunksize=4)
        print(f"[Build] R1 done in {time.monotonic() - t0:.1f}s", flush=True)

        t0 = time.monotonic()
        print(f"[Build] Building eval/vt_final_800.jsonl (800 rows)...", flush=True)
        vt_args = [(i, h, seed * 1_000_000 + 600_000 + i) for i, h in enumerate(vt_hops)]
        vt_rows = pool.map(_worker_vt_eval, vt_args, chunksize=8)
        print(f"[Build] eval/vt_final_800 done in {time.monotonic() - t0:.1f}s", flush=True)

        t0 = time.monotonic()
        print(f"[Build] Building eval/musique_16k_256.jsonl (256 rows)...", flush=True)
        mus_args = [(i, it, seed * 1_000_000 + 700_000 + i) for i, it in enumerate(chosen_dev)]
        mus_rows = pool.map(_worker_mus_eval, mus_args, chunksize=4)
        print(f"[Build] eval/musique_16k_256 done in {time.monotonic() - t0:.1f}s", flush=True)

    _MP_SHARED.clear()

    # Guard against accidental cross-paragraph 13-word boilerplate collisions (e.g. "listed on the NRHP in 1982" + "The")
    tok_chk = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    eval_mus_vt_idx = FastShingleIndex()
    for r in mus_rows:
        eval_mus_vt_idx.add_text(tok_chk.decode(r["input_ids"], skip_special_tokens=False))
    for r in vt_rows:
        eval_mus_vt_idx.add_text(tok_chk.decode(r["input_ids"], skip_special_tokens=False))
    eval_mus_vt_idx.finalize()
    for i, a2r in enumerate(a2_rows):
        attempt = 0
        while eval_mus_vt_idx.has_overlap(tok_chk.decode(a2r["input_ids"], skip_special_tokens=False)):
            attempt += 1
            assert attempt <= 10, f"A2_{i:04d} still had cross-paragraph overlap after {attempt} reshuffles"
            cand = chosen_a2[i]
            ctx = cand["context"]
            spans = cand["paragraph_char_spans"]
            titles = cand["paragraph_titles"]
            sup_set = set(cand["supporting_paragraph_indices"])
            orig_paras = []
            p_keys = sorted(spans.keys(), key=lambda x: int(x))
            idx_map = {}
            for new_i, pk in enumerate(p_keys):
                ps, pe = spans[pk]
                orig_i = int(pk)
                idx_map[orig_i] = new_i
                orig_paras.append((titles.get(pk, ""), ctx[ps:pe], orig_i in sup_set))
            hop_info = [
                {"support_orig_idx": idx_map[int(h["paragraph_support_idx"])], "answer": h["answer"]}
                for h in cand["question_decomposition"]
            ]
            a2r = _build_musique_16k_row(
                row_id=f"A2_{i:04d}",
                bucket="A2",
                tok=tok_chk,
                question=cand["question"],
                answer=cand["answer"],
                orig_paragraphs=orig_paras,
                hop_info=hop_info,
                distractor_pool=clean_dist_pool,
                opener_idx=i % len(NATURAL_OPENERS),
                jitter_shift=i % 4,
                rng=random.Random(seed * 1_000_000 + 200_000 + i + 97 * attempt),
            )
            a2_rows[i] = a2r
            print(f"[Build] Reshuffled A2_{i:04d} (attempt {attempt}) to clear cross-paragraph boundary shingle", flush=True)
    del tok_chk, eval_mus_vt_idx

    # Load R2 (150 rows)
    print("[Build] Loading R2 (150 self-distilled non-truncated rows)...", flush=True)
    r2_raw: list[dict[str, Any]] = []
    with r2_cache_path.open("r", encoding="utf-8") as f:
        for line in f:
            r2_raw.append(json.loads(line))
    assert len(r2_raw) == 150, f"Expected 150 R2 rows, got {len(r2_raw)}"
    r2_rows: list[dict[str, Any]] = []
    for idx, rec in enumerate(r2_raw):
        ids = rec["input_ids"]
        plen = rec["prompt_len"]
        labels = [-100] * plen + ids[plen:]
        r2_rows.append(
            {
                "row_id": f"R2_{idx:04d}",
                "bucket": "R2",
                "bucket_name": "selfdistill_qwen35",
                "is_forked": False,
                "seq_len": len(ids),
                "prompt_len": plen,
                "s_k": compute_s_k(plen, TAIL_WINDOW),
                "domain": rec["domain"],
                "source": rec["source"],
                "prompt": rec["prompt"],
                "response": rec["response"],
                "response_len_with_eos": rec["response_len_with_eos"],
                "opener_id": rec["opener_id"],
                "opener_str": rec["opener_str"],
                "jitter_str": rec["jitter_str"],
                "jitter_shift": rec["jitter_shift"],
                "input_ids": ids,
                "labels": labels,
            }
        )

    # Assemble train.jsonl with STRICT 7:1 interleaving (every 8 rows = 7 task + 1 retention)
    task_rows = a1_rows + a2_rows + a3_rows + a4_rows
    assert len(task_rows) == 2100
    rng.shuffle(task_rows)

    retention_rows: list[dict[str, Any]] = []
    for i in range(150):
        retention_rows.append(r1_rows[i])
        retention_rows.append(r2_rows[i])
    assert len(retention_rows) == 300

    train_rows: list[dict[str, Any]] = []
    for g in range(300):
        train_rows.extend(task_rows[7 * g : 7 * g + 7])
        train_rows.append(retention_rows[g])
    assert len(train_rows) == 2400

    train_path = out_dir / "train.jsonl"
    with train_path.open("w", encoding="utf-8") as f:
        for row in train_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[Build] Wrote {len(train_rows)} rows -> {train_path}", flush=True)

    eval_dir = out_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    vt_path = eval_dir / "vt_final_800.jsonl"
    with vt_path.open("w", encoding="utf-8") as f:
        for row in vt_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    mus_eval_path = eval_dir / "musique_16k_256.jsonl"
    with mus_eval_path.open("w", encoding="utf-8") as f:
        for row in mus_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Guardrails eval (100 GSM8K + 100 IFEval)
    print("[Build] Building eval/guardrails_200.jsonl (100 GSM8K + 100 IFEval)...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    gsm_test, ifeval_all, _ = _load_gsm8k_and_ifeval_guardrails()
    rng_g = random.Random(seed)
    gsm_sample = rng_g.sample(gsm_test, 100)
    ifeval_sample = rng_g.sample(ifeval_all, 100)

    guard_path = eval_dir / "guardrails_200.jsonl"
    with guard_path.open("w", encoding="utf-8") as f:
        for idx, item in enumerate(gsm_sample):
            rendered = tok.apply_chat_template(
                [{"role": "user", "content": item["question"]}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            ids = tok.encode(rendered, add_special_tokens=False)
            rec = {
                "row_id": f"GUARD_GSM8K_{idx:03d}",
                "benchmark": "gsm8k",
                "orig_idx": item["orig_idx"],
                "question": item["question"],
                "gold_solution": item["gold_solution"],
                "gold_answer": item["gold_answer"],
                "prompt_text": rendered,
                "prompt_ids": ids,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        for idx, item in enumerate(ifeval_sample):
            rendered = tok.apply_chat_template(
                [{"role": "user", "content": item["prompt"]}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            ids = tok.encode(rendered, add_special_tokens=False)
            rec = {
                "row_id": f"GUARD_IFEVAL_{idx:03d}",
                "benchmark": "ifeval",
                "key": item["key"],
                "prompt": item["prompt"],
                "instruction_id_list": item["instruction_id_list"],
                "kwargs": item["kwargs"],
                "prompt_text": rendered,
                "prompt_ids": ids,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"[Build] All train + eval files built in {time.monotonic() - t_start:.1f}s", flush=True)


# ==============================================================================
# Stage 4: Automated Independent Gate 1-4 Verification + SHA256SUMS + Manifest
# ==============================================================================


def _solve_from_text(bucket: str, text: str, row_or_branch: dict[str, Any]) -> str | None:
    """Independent programmatic solver to verify Gate 4 (1.000 solver consistency)."""
    if bucket == "A1":
        # Parse "\nThe <rel> of <src> is <dst>.\n" and "\nJoin <a> + <b> -> <t>.\n"
        edges: dict[tuple[str, str], str] = {}
        for m in re.finditer(r"\nThe (code|key|link|tag) of ([A-Za-z0-9]+) is ([A-Za-z0-9]+)\.\n", text):
            edges[(m.group(2), m.group(1))] = m.group(3)
        joins: dict[tuple[str, str], str] = {}
        for m in re.finditer(r"\nJoin ([A-Za-z0-9]+) \+ ([A-Za-z0-9]+) -> ([A-Za-z0-9]+)\.\n", text):
            joins[(m.group(1), m.group(2))] = m.group(3)

        q = row_or_branch["question"]
        if row_or_branch["graph_type"] == "chain":
            qm = re.search(r"Start:\s*([A-Za-z0-9]+)\.\s*Path:\s*([a-z,\s]+)\.", q)
            if not qm:
                return None
            cur = qm.group(1)
            rels = [r.strip() for r in qm.group(2).split(",")]
            for r in rels:
                cur = edges.get((cur, r))
                if cur is None:
                    return None
            return cur
        else:
            qm = re.search(
                r"BranchA:\s*([A-Za-z0-9]+)\s+via\s+([a-z,\s]+)\.\s*BranchB:\s*([A-Za-z0-9]+)\s+via\s+([a-z,\s]+)\.",
                q,
            )
            if not qm:
                return None
            ca = qm.group(1)
            for r in [x.strip() for x in qm.group(2).split(",")]:
                ca = edges.get((ca, r))
                if ca is None:
                    return None
            cb = qm.group(3)
            for r in [x.strip() for x in qm.group(4).split(",")]:
                cb = edges.get((cb, r))
                if cb is None:
                    return None
            return joins.get((ca, cb))

    if bucket == "A3":
        if row_or_branch["code_style"] == "const":
            cmap_ref = dict(
                re.findall(r"\nCONST_MAP\[ ([A-Za-z0-9]+) \] = CONST_MAP\[ ([A-Za-z0-9]+) \]\n", text)
            )
            cmap_lit = dict(
                re.findall(r"\nCONST_MAP\[ ([A-Za-z0-9]+) \] = ([A-Za-z0-9]+)\n", text)
            )
            qm = re.search(r"CONST_MAP\[ ([A-Za-z0-9]+) \]", row_or_branch["question"])
            if not qm:
                return None
            cur = qm.group(1)
            for _ in range(10):
                if cur in cmap_lit:
                    return cmap_lit[cur]
                if cur in cmap_ref:
                    cur = cmap_ref[cur]
                else:
                    return None
            return None
        else:
            fmap_ref = dict(
                re.findall(
                    r"\nCALL_GRAPH\[ ([A-Za-z0-9]+) \] = lambda: CALL_GRAPH\[ ([A-Za-z0-9]+) \]\(\)\n",
                    text,
                )
            )
            fmap_lit = dict(
                re.findall(
                    r"\nCALL_GRAPH\[ ([A-Za-z0-9]+) \] = lambda: ([A-Za-z0-9]+)\n",
                    text,
                )
            )
            qm = re.search(r"CALL_GRAPH\[ ([A-Za-z0-9]+) \]\(\)", row_or_branch["question"])
            if not qm:
                return None
            cur = qm.group(1)
            for _ in range(10):
                if cur in fmap_lit:
                    return fmap_lit[cur]
                if cur in fmap_ref:
                    cur = fmap_ref[cur]
                else:
                    return None
            return None

    if bucket == "A4":
        if row_or_branch["variant"] == "lookup_d4":
            edges = {}
            for m in re.finditer(r"\nThe (code|key|link|tag) of ([A-Za-z0-9]+) is ([A-Za-z0-9]+)\.\n", text):
                edges[(m.group(2), m.group(1))] = m.group(3)
            qm = re.search(r"Lookup (code|key|link|tag) of ([A-Za-z0-9]+)\.", row_or_branch["question"])
            return edges.get((qm.group(2), qm.group(1))) if qm else None
        else:
            vmap = dict(re.findall(r"\nVAR\[ ([A-Za-z0-9]+) \] = ([A-Za-z0-9]+)\n", text))
            qm = re.search(r"VAR\[ ([A-Za-z0-9]+) \]", row_or_branch["question"])
            return vmap.get(qm.group(1)) if qm else None

    if bucket == "eval_vt_final":
        edges = {}
        for m in re.finditer(r"\nRecord: ([A-Za-z0-9]+) \[(code|key|link|tag)\] => ([A-Za-z0-9]+)\.\n", text):
            edges[(m.group(1), m.group(2))] = m.group(3)
        cur = row_or_branch["start_entity"]
        for r in row_or_branch["relations"]:
            cur = edges.get((cur, r))
            if cur is None:
                return None
        return cur

    return None


def _norm_ans_str(s: str) -> str:
    return " ".join(s.strip().lower().split())


_VERIFY_SHARED: dict[str, Any] = {}


def _verify_train_chunk_worker(lines: list[str]) -> dict[str, Any]:
    """Verify a chunk of train.jsonl lines in parallel across Gates 1-4."""
    assert _MP_TOK is not None
    tok = _MP_TOK
    im_end_id = tok.encode(IM_END, add_special_tokens=False)[0]
    think_close_ids = tok.encode("<think>\n\n</think>\n\n", add_special_tokens=False)
    eval_shingle_idx: FastShingleIndex = _VERIFY_SHARED["eval_shingle_idx"]
    train_ent_set: set[str] = _VERIFY_SHARED["train_ent_set"]

    g1 = Counter()
    g3 = Counter()
    g4 = Counter()
    opener_c = Counter()
    jitter_c = Counter()
    a1_graph_c = Counter()
    a1_hop_c = Counter()
    a3_hop_c = Counter()
    r2_dom_c = Counter()
    overlaps = 0

    def _chk_mb(ids: list[int], hop_blocks: list[list[int]], hop_answers: list[str], s_k: int) -> None:
        max_legal_b = (s_k - W_LOCAL - 1) // R_BLOCK
        for blks, h_ans in zip(hop_blocks, hop_answers):
            assert blks, "Empty hop microblock list"
            for b in blks:
                assert 1 <= b <= max_legal_b, f"Block {b} outside remote [1, {max_legal_b}]"
            tok_slice: list[int] = []
            for b in sorted(blks):
                tok_slice.extend(ids[b * R_BLOCK : (b + 1) * R_BLOCK])
            decoded_mb = _norm_ans_str(tok.decode(tok_slice, skip_special_tokens=False))
            assert _norm_ans_str(h_ans) in decoded_mb, (
                f"Normalized answer {_norm_ans_str(h_ans)!r} not in microblock text {decoded_mb!r}"
            )
            g1["hop_grounding_pass"] += 1
            g3["remote_block_pass"] += 1

    def _chk_lbl(ids: list[int], labels: list[int], bucket: str) -> None:
        assert len(ids) == len(labels)
        sup_ids = [t for t, l in zip(ids, labels) if l != -100]
        assert sup_ids, f"{bucket}: empty supervised labels"
        sup_text = tok.decode(sup_ids, skip_special_tokens=False)
        assert "Answer:" not in sup_text and "Evidence:" not in sup_text, (
            f"{bucket}: forbidden Answer:/Evidence: in target labels: {sup_text!r}"
        )
        if bucket != "R1":
            assert sup_ids[-1] == im_end_id, f"{bucket}: supervised target must end with <|im_end|>"
            first_sup = next(i for i, l in enumerate(labels) if l != -100)
            k_len = len(think_close_ids)
            assert ids[first_sup - k_len : first_sup] == think_close_ids, (
                f"{bucket}: target does not immediately follow masked <think>\\n\\n</think>\\n\\n"
            )
            assert all(l == -100 for l in labels[:first_sup])
        g1["label_check_pass"] += 1

    for line in lines:
        row = json.loads(line)
        b = row["bucket"]
        if b != "R1":
            op_id = row["opener_id"]
            jit_s = row["jitter_str"]
            jit_shift = row["jitter_shift"]
            assert "\n" not in jit_s and all(c in " \t" for c in jit_s)
            assert 0 <= jit_shift <= 3
            opener_c[op_id] += 1
            jitter_c[jit_shift] += 1

        if b == "A1":
            assert row["is_forked"] is True
            s_fork = row["s_fork"]
            prefix_ids = row["prefix_ids"]
            assert s_fork % 64 == 0 and len(prefix_ids) == s_fork
            assert len(row["branches"]) == 4
            seen_branch_ents: set[str] = set()
            expected_h = tok.encode("<|im_start|>user\n" + row["opener_str"], add_special_tokens=False)
            assert len(expected_h) == 6 and prefix_ids[:6] == expected_h

            prefix_txt = tok.decode(prefix_ids, skip_special_tokens=False)
            overlaps += eval_shingle_idx.count_overlaps(prefix_txt)

            for br in row["branches"]:
                a1_graph_c[br["graph_type"]] += 1
                if br["graph_type"] == "chain":
                    a1_hop_c[br["hops"]] += 1
                full_ids = prefix_ids + br["branch_ids"]
                full_labels = [-100] * s_fork + br["branch_labels"]
                assert len(full_ids) == SEQ_LEN
                txt = tok.decode(full_ids, skip_special_tokens=False)
                assert tok.encode(txt, add_special_tokens=False) == full_ids
                g1["roundtrip_pass"] += 1
                _chk_lbl(full_ids, full_labels, "A1")
                assert 1 <= len(br["gold_microblocks"]) <= MAX_GOLD_BLOCKS
                _chk_mb(full_ids, br["gold_hop_microblocks"], br["hop_answers"], br["s_k"])
                b_ents = set(br["chain_entities"])
                assert b_ents.issubset(train_ent_set)
                assert b_ents.isdisjoint(seen_branch_ents), f"{row['row_id']}: branch entity overlap!"
                seen_branch_ents.update(b_ents)
                solved = _solve_from_text("A1", txt, br)
                assert solved == br["answer"], f"{row['row_id']} br{br['branch_idx']}: solver {solved} != {br['answer']}"
                g4["solver_pass"] += 1
                br_tail_txt = tok.decode(br["branch_ids"], skip_special_tokens=False)
                overlaps += eval_shingle_idx.count_overlaps(br_tail_txt)
        else:
            ids = row["input_ids"]
            labels = row["labels"]
            if b in ("A2", "A3", "A4", "R1"):
                assert len(ids) == SEQ_LEN, f"{row['row_id']} len {len(ids)} != {SEQ_LEN}"
            else:
                assert ids[-1] == im_end_id
                assert row["response_len_with_eos"] <= 768
                r2_dom_c[row["domain"]] += 1

            if b != "R1":
                expected_h = tok.encode("<|im_start|>user\n" + row["opener_str"], add_special_tokens=False)
                assert len(expected_h) == 6 and ids[:6] == expected_h

            txt = tok.decode(ids, skip_special_tokens=False)
            assert tok.encode(txt, add_special_tokens=False) == ids
            g1["roundtrip_pass"] += 1
            _chk_lbl(ids, labels, b)
            overlaps += eval_shingle_idx.count_overlaps(txt)

            if b == "A2":
                assert 1 <= len(row["gold_microblocks"]) <= MAX_GOLD_BLOCKS
                assert row["last_3_paragraphs_pure_distractors"] is True
                _chk_mb(ids, row["gold_hop_microblocks"], row["hop_answers"], row["s_k"])
            elif b == "A3":
                a3_hop_c[row["hops"]] += 1
                assert 1 <= len(row["gold_microblocks"]) <= MAX_GOLD_BLOCKS
                assert set(row["chain_entities"]).issubset(train_ent_set)
                _chk_mb(ids, row["gold_hop_microblocks"], row["hop_answers"], row["s_k"])
                solved = _solve_from_text("A3", txt, row)
                assert solved == row["answer"], f"{row['row_id']}: solver {solved} != {row['answer']}"
                g4["solver_pass"] += 1
            elif b == "A4":
                assert row["hops"] == 1 and row["num_competitor_facts"] == 1024
                assert 1 <= len(row["gold_microblocks"]) <= MAX_GOLD_BLOCKS
                _chk_mb(ids, row["gold_hop_microblocks"], row["hop_answers"], row["s_k"])
                solved = _solve_from_text("A4", txt, row)
                assert solved == row["answer"], f"{row['row_id']}: solver {solved} != {row['answer']}"
                g4["solver_pass"] += 1

    return {
        "g1": dict(g1),
        "g3": dict(g3),
        "g4": dict(g4),
        "opener": dict(opener_c),
        "jitter": dict(jitter_c),
        "a1_graph": dict(a1_graph_c),
        "a1_hop": dict(a1_hop_c),
        "a3_hop": dict(a3_hop_c),
        "r2_dom": dict(r2_dom_c),
        "overlaps": overlaps,
    }


def verify_gates_and_write_manifest(out_dir: Path, num_workers: int = 16) -> dict[str, Any]:
    """Run exhaustive Gate 1-4 verification from disk (16-worker parallel), write SHA256SUMS + manifest.json."""
    t0 = time.monotonic()
    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    im_end_id = tok.encode(IM_END, add_special_tokens=False)[0]
    think_close_ids = tok.encode("<think>\n\n</think>\n\n", add_special_tokens=False)

    vocab_path = out_dir / "vocab_contract.json"
    cleanroom_path = out_dir / "musique_cleanroom_index.json"
    train_path = out_dir / "train.jsonl"
    vt_path = out_dir / "eval" / "vt_final_800.jsonl"
    mus_path = out_dir / "eval" / "musique_16k_256.jsonl"
    guard_path = out_dir / "eval" / "guardrails_200.jsonl"

    with vocab_path.open("r", encoding="utf-8") as f:
        vocab = json.load(f)
    train_ent_set = set(vocab["train_entities"])
    eval_ent_set = set(vocab["eval_entities"])
    assert train_ent_set.isdisjoint(eval_ent_set)
    assert len(train_ent_set) + len(eval_ent_set) >= 6000

    # --- Build complete eval shingle index for Gate 2 ---
    eval_shingle_idx = FastShingleIndex()
    eval_counts = {"vt_final_800": 0, "musique_16k_256": 0, "guardrails_200": 0}
    vt_hop_dist: Counter[int] = Counter()
    guard_bench_dist: Counter[str] = Counter()

    g1_stats = Counter()
    g3_stats = Counter()
    g4_stats = Counter()

    def _check_microblock_grounding(
        ids: list[int], hop_blocks: list[list[int]], hop_answers: list[str], s_k: int
    ) -> None:
        max_legal_b = (s_k - W_LOCAL - 1) // R_BLOCK
        for blks, h_ans in zip(hop_blocks, hop_answers):
            assert blks, "Empty hop microblock list"
            for b in blks:
                assert 1 <= b <= max_legal_b, f"Block {b} outside remote [1, {max_legal_b}]"
            tok_slice: list[int] = []
            for b in sorted(blks):
                tok_slice.extend(ids[b * R_BLOCK : (b + 1) * R_BLOCK])
            decoded_mb = _norm_ans_str(tok.decode(tok_slice, skip_special_tokens=False))
            assert _norm_ans_str(h_ans) in decoded_mb, (
                f"Normalized answer {_norm_ans_str(h_ans)!r} not in microblock text {decoded_mb!r}"
            )
            g1_stats["hop_grounding_pass"] += 1
            g3_stats["remote_block_pass"] += 1

    def _check_chatml_labels(ids: list[int], labels: list[int], bucket: str) -> None:
        assert len(ids) == len(labels)
        sup_ids = [t for t, l in zip(ids, labels) if l != -100]
        assert sup_ids, f"{bucket}: empty supervised labels"
        sup_text = tok.decode(sup_ids, skip_special_tokens=False)
        assert "Answer:" not in sup_text and "Evidence:" not in sup_text, (
            f"{bucket}: forbidden Answer:/Evidence: in target labels: {sup_text!r}"
        )
        if bucket != "R1":
            assert sup_ids[-1] == im_end_id, f"{bucket}: supervised target must end with <|im_end|>"
            first_sup = next(i for i, l in enumerate(labels) if l != -100)
            k_len = len(think_close_ids)
            assert ids[first_sup - k_len : first_sup] == think_close_ids, (
                f"{bucket}: target does not immediately follow masked <think>\\n\\n</think>\\n\\n"
            )
            assert all(l == -100 for l in labels[:first_sup])
        g1_stats["label_check_pass"] += 1

    # Verify eval files & add them to Gate 2 eval shingle index
    with vt_path.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            eval_counts["vt_final_800"] += 1
            vt_hop_dist[row["hops"]] += 1
            ids = row["input_ids"]
            assert len(ids) == SEQ_LEN
            expected_h = tok.encode("<|im_start|>user\n" + row["opener_str"], add_special_tokens=False)
            assert len(expected_h) == 6 and ids[:6] == expected_h
            txt = tok.decode(ids, skip_special_tokens=False)
            assert tok.encode(txt, add_special_tokens=False) == ids
            g1_stats["roundtrip_pass"] += 1
            _check_chatml_labels(ids, row["labels"], "eval_vt_final")
            assert 1 <= len(row["gold_microblocks"]) <= MAX_GOLD_BLOCKS
            _check_microblock_grounding(ids, row["gold_hop_microblocks"], row["hop_answers"], row["s_k"])
            assert set(row["chain_entities"]).issubset(eval_ent_set)
            solved = _solve_from_text("eval_vt_final", txt, row)
            assert solved == row["answer"], f"{row['row_id']}: solver {solved} != {row['answer']}"
            g4_stats["solver_pass"] += 1
            eval_shingle_idx.add_text(txt)

    with mus_path.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            eval_counts["musique_16k_256"] += 1
            ids = row["input_ids"]
            assert len(ids) == SEQ_LEN
            expected_h = tok.encode("<|im_start|>user\n" + row["opener_str"], add_special_tokens=False)
            assert len(expected_h) == 6 and ids[:6] == expected_h
            txt = tok.decode(ids, skip_special_tokens=False)
            assert tok.encode(txt, add_special_tokens=False) == ids
            g1_stats["roundtrip_pass"] += 1
            _check_chatml_labels(ids, row["labels"], "eval_musique_16k")
            assert 1 <= len(row["gold_microblocks"]) <= MAX_GOLD_BLOCKS
            assert row["last_3_paragraphs_pure_distractors"] is True
            _check_microblock_grounding(ids, row["gold_hop_microblocks"], row["hop_answers"], row["s_k"])
            eval_shingle_idx.add_text(txt)

    with guard_path.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            eval_counts["guardrails_200"] += 1
            guard_bench_dist[row["benchmark"]] += 1
            ids = row["prompt_ids"]
            txt = row["prompt_text"]
            assert tok.decode(ids, skip_special_tokens=False) == txt
            assert tok.encode(txt, add_special_tokens=False) == ids
            g1_stats["roundtrip_pass"] += 1
            eval_shingle_idx.add_text(txt)
            if "question" in row:
                eval_shingle_idx.add_text(row["question"])
                eval_shingle_idx.add_text(row["gold_solution"])
            if "prompt" in row:
                eval_shingle_idx.add_text(row["prompt"])

    # Also include full MuSiQue dev (2,417) + LBv1 (600) + LBv2 (503) + PG19 test (100) + full GSM8K/IFEval
    with MUSIQUE_DEV_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            eval_shingle_idx.add_text(o["question"])
            for p in o["paragraphs"]:
                eval_shingle_idx.add_text(p.get("paragraph_text", ""))
    for fname in ("musique.jsonl", "hotpotqa.jsonl", "2wikimqa.jsonl"):
        with (LONGBENCH_V1_DATA_DIR / fname).open("r", encoding="utf-8") as f:
            for line in f:
                o = json.loads(line)
                eval_shingle_idx.add_text(o.get("input", ""))
                eval_shingle_idx.add_text(o.get("context", ""))
    if LONGBENCH_V2_PATH.exists():
        with LONGBENCH_V2_PATH.open("r", encoding="utf-8") as f:
            for item in json.load(f):
                eval_shingle_idx.add_text(item.get("question", ""))
                eval_shingle_idx.add_text(item.get("context", ""))
    if PG19_TEST_PARQUET.exists():
        tbl = pq.read_table(PG19_TEST_PARQUET, columns=["text"])
        for i in range(len(tbl)):
            t = tbl["text"][i].as_py()
            if isinstance(t, str):
                eval_shingle_idx.add_text(t)
    gsm_all, ifeval_all, _ = _load_gsm8k_and_ifeval_guardrails()
    for r in gsm_all:
        eval_shingle_idx.add_text(r["question"])
    for r in ifeval_all:
        eval_shingle_idx.add_text(r["prompt"])

    n_eval_shingles_total = eval_shingle_idx.finalize()
    print(f"[Verify] Eval checks done & {n_eval_shingles_total:,} shingles indexed ({time.monotonic() - t0:.1f}s)", flush=True)

    # Check strict 7:1 ordering sequentially on lightweight bucket field, then parallel-verify all 2,400 rows
    bucket_counts: Counter[str] = Counter()
    block_7to1_ok = 0
    rows_buffer: list[str] = []
    train_lines: list[str] = []
    with train_path.open("r", encoding="utf-8") as f:
        for row_num, line in enumerate(f):
            train_lines.append(line)
            # Fast bucket extraction for 7:1 block check
            b = json.loads(line)["bucket"]
            bucket_counts[b] += 1
            rows_buffer.append(b)
            if len(rows_buffer) == 8:
                n_task = sum(1 for x in rows_buffer if x.startswith("A"))
                n_ret = sum(1 for x in rows_buffer if x.startswith("R"))
                assert n_task == 7 and n_ret == 1, f"7:1 violation at block {row_num // 8}: {rows_buffer}"
                block_7to1_ok += 1
                rows_buffer.clear()

    opener_counts: Counter[int] = Counter()
    jitter_counts: Counter[int] = Counter()
    a1_graph_counts: Counter[str] = Counter()
    a1_chain_hop_counts: Counter[int] = Counter()
    a3_hop_counts: Counter[int] = Counter()
    r2_domain_counts: Counter[str] = Counter()
    shingle_overlaps_total = 0

    _VERIFY_SHARED.clear()
    _VERIFY_SHARED["eval_shingle_idx"] = eval_shingle_idx
    _VERIFY_SHARED["train_ent_set"] = train_ent_set

    chunk_sz = max(1, (len(train_lines) + num_workers - 1) // num_workers)
    chunks = [train_lines[i : i + chunk_sz] for i in range(0, len(train_lines), chunk_sz)]
    ctx_mp = mp.get_context("fork")
    with ctx_mp.Pool(processes=num_workers, initializer=_mp_worker_init) as pool:
        results = pool.map(_verify_train_chunk_worker, chunks)
    _VERIFY_SHARED.clear()

    for res in results:
        g1_stats.update(res["g1"])
        g3_stats.update(res["g3"])
        g4_stats.update(res["g4"])
        opener_counts.update(res["opener"])
        jitter_counts.update(res["jitter"])
        a1_graph_counts.update(res["a1_graph"])
        a1_chain_hop_counts.update(res["a1_hop"])
        a3_hop_counts.update(res["a3_hop"])
        r2_domain_counts.update(res["r2_dom"])
        shingle_overlaps_total += res["overlaps"]

    # Strict final assertions
    assert sum(bucket_counts.values()) == 2400
    assert bucket_counts["A1"] == 1434
    assert bucket_counts["A2"] == 126
    assert bucket_counts["A3"] == 180
    assert bucket_counts["A4"] == 360
    assert bucket_counts["R1"] == 150
    assert bucket_counts["R2"] == 150
    assert block_7to1_ok == 300
    assert len(opener_counts) >= 8, f"Expected >= 8 openers used, got {len(opener_counts)}"
    assert set(jitter_counts.keys()) == {0, 1, 2, 3}, f"Expected shifts 0..3, got {dict(jitter_counts)}"
    assert eval_counts == {"vt_final_800": 800, "musique_16k_256": 256, "guardrails_200": 200}
    assert guard_bench_dist == {"gsm8k": 100, "ifeval": 100}
    assert shingle_overlaps_total == 0, f"Gate 2 FAILED: found {shingle_overlaps_total} 13-word overlaps!"

    # Write SHA256SUMS for all dataset artifacts
    artifact_files = [
        vocab_path,
        cleanroom_path,
        train_path,
        vt_path,
        mus_path,
        guard_path,
    ]
    sha_map: dict[str, str] = {}
    sha_lines: list[str] = []
    for p in artifact_files:
        h = hashlib.sha256()
        with p.open("rb") as f:
            while chunk := f.read(1024 * 1024):
                h.update(chunk)
        digest = h.hexdigest()
        rel = str(p.relative_to(out_dir))
        sha_map[rel] = digest
        sha_lines.append(f"{digest}  {rel}")

    sha_path = out_dir / "SHA256SUMS"
    sha_path.write_text("\n".join(sha_lines) + "\n", encoding="utf-8")

    manifest = {
        "schema_version": "loopattn.p20_16k_manifest.v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "training_ready": True,
        "model_id": MODEL_ID,
        "base_model_sha": resolve_local_model_sha(),
        "seq_len": SEQ_LEN,
        "r_block": R_BLOCK,
        "tail_window": TAIL_WINDOW,
        "max_gold_blocks": MAX_GOLD_BLOCKS,
        "verification_wall_time_sec": round(time.monotonic() - t0, 3),
        "train_counts": {
            "total": 2400,
            "buckets": dict(sorted(bucket_counts.items())),
            "strict_7_to_1_blocks_verified": block_7to1_ok,
            "a1_branches_total": 1434 * 4,
            "a1_branch_graph_types": dict(sorted(a1_graph_counts.items())),
            "a1_chain_branch_hops": {str(k): v for k, v in sorted(a1_chain_hop_counts.items())},
            "a3_hops": {str(k): v for k, v in sorted(a3_hop_counts.items())},
            "r2_domains": dict(sorted(r2_domain_counts.items())),
        },
        "eval_counts": {
            **eval_counts,
            "vt_final_800_hops": {str(k): v for k, v in sorted(vt_hop_dist.items())},
            "guardrails_200_benchmarks": dict(sorted(guard_bench_dist.items())),
        },
        "formatting_invariants": {
            "distinct_openers_used": len(opener_counts),
            "opener_distribution": {str(k): v for k, v in sorted(opener_counts.items())},
            "jitter_shift_distribution": {str(k): v for k, v in sorted(jitter_counts.items())},
            "jitter_space_tab_only_at_idx_ge_6": True,
            "zero_answer_evidence_prefix_in_labels": True,
            "think_close_masked_neg100": True,
        },
        "gates": {
            "gate_1_roundtrip_and_grounding": {
                "passed": True,
                "roundtrip_sequences_verified": g1_stats["roundtrip_pass"],
                "label_sequences_verified": g1_stats["label_check_pass"],
                "hop_microblock_groundings_verified": g1_stats["hop_grounding_pass"],
                "vocab_contract_entities": vocab["total_entities"],
                "vocab_train_eval_disjoint": True,
            },
            "gate_2_cleanroom_zero_overlap": {
                "passed": True,
                "eval_unique_13word_shingles_checked": n_eval_shingles_total,
                "train_vs_eval_13word_overlaps": shingle_overlaps_total,
                "overlap_rate": 0.0,
            },
            "gate_3_remote_evidence_geometry": {
                "passed": True,
                "remote_hop_blocks_verified": g3_stats["remote_block_pass"],
                "all_gold_blocks_capped_le_16": True,
                "musique_last_3_pure_distractors": True,
            },
            "gate_4_solver_and_antishortcut": {
                "passed": True,
                "programmatic_solver_verified": g4_stats["solver_pass"],
                "solver_consistency_rate": 1.0,
                "train_eval_entity_disjoint": True,
            },
        },
        "sha256sums": sha_map,
    }

    manifest_path = out_dir / "manifest.json"
    tmp_m = manifest_path.with_suffix(".json.tmp")
    with tmp_m.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    tmp_m.replace(manifest_path)
    print(
        f"[Verify] ALL GATES 1-4 PASSED in {manifest['verification_wall_time_sec']}s! "
        f"(roundtrips={g1_stats['roundtrip_pass']}, solver={g4_stats['solver_pass']}, "
        f"13-word overlaps={shingle_overlaps_total}) -> {manifest_path}"
    )
    return manifest


def build_vt_in_template_eval_row(
    row_idx: int,
    tok: PreTrainedTokenizerBase,
    eval_entities: Sequence[str],
    pg19_val_pool: CleanHaystackPool,
    hops: int,
    rng: random.Random,
    forbidden_k8_rels: set[tuple[str, ...]] | None = None,
) -> dict[str, Any]:
    """Build one 16K in-template VT eval graph (k=2..8, exact A1 templates & 1,024-fact density)."""
    doc_id, raw_hay = pg19_val_pool.sample_text_chars(min_chars=90_000, rng=rng)

    # Sample strictly from eval_entities (1,600 entities): 256 sources x 4 relations = 1,024 facts
    chosen = rng.sample(list(eval_entities), 1200)
    nodes = chosen[: hops + 1]
    rels = [rng.choice(_RELATIONS) for _ in range(hops)]
    if forbidden_k8_rels and hops == 8:
        while tuple(rels) in forbidden_k8_rels:
            rels = [rng.choice(_RELATIONS) for _ in range(hops)]

    gold_set = set(nodes)
    ptr = hops + 1
    facts: list[tuple[str, str]] = []
    hop_tags: list[str] = []
    hop_answers: list[str] = []

    for h in range(hops):
        u, v, r_gold = nodes[h], nodes[h + 1], rels[h]
        tag = f"gold_h{h}"
        facts.append((tag, f"\nThe {r_gold} of {u} is {v}.\n"))
        hop_tags.append(tag)
        hop_answers.append(v)
        for r_alt in _RELATIONS:
            if r_alt == r_gold:
                continue
            dec = chosen[ptr]
            ptr += 1
            facts.append((f"comp_h{h}_{r_alt}", f"\nThe {r_alt} of {u} is {dec}.\n"))

    # Pad to exact 1,024 competing D_out=4 facts (matching A1!) using strictly non-gold eval_entities
    bg_nodes = [e for e in eval_entities if e not in gold_set]
    bg_srcs = rng.sample(bg_nodes, 260)
    bg_targs = [e for e in bg_nodes if e not in set(bg_srcs)]
    for si, src in enumerate(bg_srcs):
        if len(facts) >= 1024:
            break
        targs = rng.sample(bg_targs, 4)
        for ri, rel in enumerate(_RELATIONS):
            if len(facts) >= 1024:
                break
            facts.append((f"bg_{si}_{ri}", f"\nThe {rel} of {src} is {targs[ri]}.\n"))

    assert len(facts) == 1024
    rng.shuffle(facts)
    path_str = ", ".join(rels)
    q_str = f"\n\nStart: {nodes[0]}. Path: {path_str}. Output one word only."
    target = nodes[-1]
    suffix_text = q_str + ASSISTANT_PREFIX + target + IM_END

    body_text = ""
    rel_spans: dict[str, tuple[int, int]] = {}
    for pref_chars in (16_000, 10_000, 5_000, 2_500, 1_000, 0):
        body_text, rel_spans = _embed_facts_in_haystack_text(
            facts, raw_hay, rng, target_prefix_chars=pref_chars
        )
        # Pick opener + jitter against body_text so token 0..5 is guaranteed intact
        op_idx, op_str, jit_str, shift = pick_opener_and_jitter(
            tok, body_text, rng, opener_idx=row_idx % len(NATURAL_OPENERS), target_shift=row_idx % 4
        )
        header = "<|im_start|>user\n" + op_str + jit_str
        if len(tok.encode(header + body_text, add_special_tokens=False)) <= SEQ_LEN - 1400:
            break

    p_len_vt = len(tok.encode(header + body_text + "\n", add_special_tokens=False))
    tail_pad = _ensure_enough_pad(tok, raw_hay[20_000:55_000], pg19_val_pool, SEQ_LEN - p_len_vt, rng)

    full_text, full_ids = trim_text_to_exact_tokens(
        tok, header + body_text + "\n", tail_pad, suffix_text, target_tokens=SEQ_LEN
    )
    prompt_text = full_text[: len(full_text) - len(target + IM_END)]
    prompt_ids = tok.encode(prompt_text, add_special_tokens=False)
    assert full_ids[: len(prompt_ids)] == prompt_ids
    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids) :]

    s_k = compute_s_k(len(prompt_ids), TAIL_WINDOW)
    max_legal_block = (s_k - W_LOCAL - 1) // R_BLOCK

    enc = tok(full_text, add_special_tokens=False, return_offsets_mapping=True)
    offsets = enc["offset_mapping"]
    assert enc["input_ids"] == full_ids

    header_off = len(header)
    hop_tok_spans: list[tuple[int, int]] = []
    for tag, h_ans in zip(hop_tags, hop_answers):
        rs, re_ = rel_spans[tag]
        fact_txt = full_text[header_off + rs : header_off + re_]
        a_s, a_e = find_answer_char_span_in_body(fact_txt, " " + h_ans)
        ts, te = char_span_to_token_span(offsets, header_off + rs + a_s, header_off + rs + a_e)
        assert te <= s_k - W_LOCAL
        hop_tok_spans.append((ts, te))

    expand_r = 1 if hops <= 5 else 0
    gold_blocks, hop_blocks = select_capped_gold_microblocks(
        hop_tok_spans, max_legal_block=max_legal_block, expand_radius=expand_r, cap=MAX_GOLD_BLOCKS
    )

    return {
        "row_id": f"EVAL_VT_IT_{row_idx:04d}",
        "bucket": "eval_vt_in_template",
        "is_forked": False,
        "seq_len": SEQ_LEN,
        "prompt_len": len(prompt_ids),
        "s_k": s_k,
        "hops": hops,
        "num_competitor_facts": 1024,
        "start_entity": nodes[0],
        "relations": rels,
        "chain_entities": nodes,
        "question": q_str.strip(),
        "answer": target,
        "haystack_source": "pg19_val",
        "haystack_doc_id": doc_id,
        "cluster_id": doc_id,
        "opener_id": op_idx,
        "opener_str": op_str,
        "jitter_str": jit_str,
        "jitter_shift": shift,
        "input_ids": full_ids,
        "labels": labels,
        "gold_fact_token_spans": [list(sp) for sp in hop_tok_spans],
        "gold_microblocks": gold_blocks,
        "gold_hop_microblocks": hop_blocks,
        "hop_answers": hop_answers,
    }


def _worker_vt_in_template(arg: tuple[int, int, int]) -> dict[str, Any]:
    idx, hops, row_seed = arg
    assert _MP_TOK is not None
    return build_vt_in_template_eval_row(
        idx,
        _MP_TOK,
        _MP_SHARED["eval_entities"],
        _MP_SHARED["pg19_val_pool"],
        hops,
        random.Random(row_seed),
        forbidden_k8_rels=_MP_SHARED.get("forbidden_k8_rels"),
    )


def _strip_chatml_tags(text: str) -> str:
    text = text.replace("<|im_start|>user\n", " ").replace("<|im_end|>\n<|im_start|>assistant\n", " ")
    text = text.replace("<think>\n\n</think>\n\n", " ").replace("<|im_end|>", " ").replace("<|im_start|>", " ")
    return text


def build_and_verify_vt_in_template(
    out_dir: Path, r2_cache_path: Path, seed: int = 42, num_workers: int = 16
) -> dict[str, Any]:
    """Build eval/vt_in_template_400.jsonl, verify Gates 1-4 vs train.jsonl, update SHA256SUMS + manifest."""
    t0 = time.monotonic()
    vocab_path = out_dir / "vocab_contract.json"
    train_path = out_dir / "train.jsonl"
    out_path = out_dir / "eval" / "vt_in_template_400.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    train_ent_set = set(vocab["train_entities"])
    eval_entities: list[str] = vocab["eval_entities"]
    eval_ent_set = set(eval_entities)

    hay_cache = r2_cache_path.parent / "clean_haystacks_cache_nfc.json"
    assert hay_cache.exists(), f"Missing NFC haystack cache {hay_cache}"
    hc = json.loads(hay_cache.read_text(encoding="utf-8"))
    pg19_val_pool = CleanHaystackPool(hc["pg19_val"], "pg19_val")

    # Collect k=8 relation 8-tuples from train A1 so even k=8 path strings never share 13 content words
    forbidden_k8_rels: set[tuple[str, ...]] = set()
    with train_path.open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["bucket"] == "A1":
                for br in r["branches"]:
                    if br["graph_type"] == "chain" and br["hops"] == 8:
                        qm = re.search(r"Path:\s*([a-z,\s]+)\.", br["question"])
                        if qm:
                            forbidden_k8_rels.add(tuple(x.strip() for x in qm.group(1).split(",")))

    # 400 rows: k=2..8 (~57/hop -> [58, 57, 57, 57, 57, 57, 57])
    hops_sched = [2] * 58 + [3] * 57 + [4] * 57 + [5] * 57 + [6] * 57 + [7] * 57 + [8] * 57
    assert len(hops_sched) == 400
    rng = random.Random(seed + 777)
    rng.shuffle(hops_sched)

    _MP_SHARED.clear()
    _MP_SHARED.update(
        {
            "eval_entities": eval_entities,
            "pg19_val_pool": pg19_val_pool,
            "forbidden_k8_rels": forbidden_k8_rels,
        }
    )
    ctx_mp = mp.get_context("fork")
    with ctx_mp.Pool(processes=num_workers, initializer=_mp_worker_init) as pool:
        args = [(i, h, seed * 1_000_000 + 800_000 + i) for i, h in enumerate(hops_sched)]
        rows = pool.map(_worker_vt_in_template, args, chunksize=8)
    _MP_SHARED.clear()

    with out_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[VT-InTemplate] Built 400 rows in {time.monotonic() - t0:.1f}s -> {out_path}", flush=True)

    # Verify Gates 1-4 directly from disk
    t1 = time.monotonic()
    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    im_end_id = tok.encode(IM_END, add_special_tokens=False)[0]
    think_close_ids = tok.encode("<think>\n\n</think>\n\n", add_special_tokens=False)

    vt_it_doc_shingles = FastShingleIndex()
    vt_it_full_content_shingles = FastShingleIndex()
    hop_dist: Counter[int] = Counter()
    clusters: set[str] = set()
    solver_pass = 0
    mb_pass = 0

    with out_path.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            hop_dist[row["hops"]] += 1
            clusters.add(row["cluster_id"])
            ids = row["input_ids"]
            labels = row["labels"]
            assert len(ids) == SEQ_LEN and len(labels) == SEQ_LEN
            expected_h = tok.encode("<|im_start|>user\n" + row["opener_str"], add_special_tokens=False)
            assert len(expected_h) == 6 and ids[:6] == expected_h
            txt = tok.decode(ids, skip_special_tokens=False)
            assert tok.encode(txt, add_special_tokens=False) == ids

            # Labels check
            sup_ids = [t for t, l in zip(ids, labels) if l != -100]
            assert sup_ids[-1] == im_end_id
            sup_txt = tok.decode(sup_ids, skip_special_tokens=False)
            assert "Answer:" not in sup_txt and "Evidence:" not in sup_txt
            first_sup = next(i for i, l in enumerate(labels) if l != -100)
            assert ids[first_sup - len(think_close_ids) : first_sup] == think_close_ids
            assert all(l == -100 for l in labels[:first_sup])

            # Entities & microblocks
            ents = set(row["chain_entities"])
            assert ents.issubset(eval_ent_set) and ents.isdisjoint(train_ent_set)
            assert 1 <= len(row["gold_microblocks"]) <= MAX_GOLD_BLOCKS
            max_legal_b = (row["s_k"] - W_LOCAL - 1) // R_BLOCK
            for blks, h_ans in zip(row["gold_hop_microblocks"], row["hop_answers"]):
                assert blks and all(1 <= b <= max_legal_b for b in blks)
                tok_sl = []
                for b in sorted(blks):
                    tok_sl.extend(ids[b * R_BLOCK : (b + 1) * R_BLOCK])
                assert _norm_ans_str(h_ans) in _norm_ans_str(tok.decode(tok_sl, skip_special_tokens=False))
                mb_pass += 1

            # Programmatic solver (exact A1 chain format!)
            edges: dict[tuple[str, str], str] = {}
            for m in re.finditer(r"\nThe (code|key|link|tag) of ([A-Za-z0-9]+) is ([A-Za-z0-9]+)\.\n", txt):
                edges[(m.group(2), m.group(1))] = m.group(3)
            cur = row["start_entity"]
            for rel in row["relations"]:
                cur = edges.get((cur, rel))
                assert cur is not None
            assert cur == row["answer"], f"{row['row_id']}: solver {cur} != {row['answer']}"
            solver_pass += 1

            # Add both doc-only and full ChatML-tag-stripped text to shingle indices
            doc_only = txt.split("\n\nStart:", 1)[0]
            vt_it_doc_shingles.add_text(doc_only)
            vt_it_full_content_shingles.add_text(_strip_chatml_tags(txt))

    n_doc_sh = vt_it_doc_shingles.finalize()
    n_full_sh = vt_it_full_content_shingles.finalize()

    # Check ALL 2,400 train rows against vt_in_template_400 shingles (parallel across 16 workers)
    doc_overlaps = 0
    content_overlaps = 0
    with train_path.open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["bucket"] == "A1":
                ptxt = tok.decode(r["prefix_ids"], skip_special_tokens=False)
                doc_overlaps += vt_it_doc_shingles.count_overlaps(ptxt)
                content_overlaps += vt_it_full_content_shingles.count_overlaps(_strip_chatml_tags(ptxt))
                for br in r["branches"]:
                    btxt = tok.decode(br["branch_ids"], skip_special_tokens=False)
                    doc_overlaps += vt_it_doc_shingles.count_overlaps(btxt)
                    content_overlaps += vt_it_full_content_shingles.count_overlaps(_strip_chatml_tags(btxt))
            else:
                ttxt = tok.decode(r["input_ids"], skip_special_tokens=False)
                doc_overlaps += vt_it_doc_shingles.count_overlaps(ttxt)
                content_overlaps += vt_it_full_content_shingles.count_overlaps(_strip_chatml_tags(ttxt))

    assert doc_overlaps == 0, f"vt_in_template doc overlaps with train.jsonl: {doc_overlaps}"
    assert content_overlaps == 0, f"vt_in_template content overlaps with train.jsonl: {content_overlaps}"
    print(
        f"[VT-InTemplate] Verified 400/400 rows in {time.monotonic() - t1:.1f}s "
        f"(clusters={len(clusters)}, solver={solver_pass}/400, mb={mb_pass}, "
        f"doc_overlaps={doc_overlaps}, full_content_overlaps={content_overlaps})",
        flush=True,
    )

    # Update SHA256SUMS and manifest.json cleanly
    h = hashlib.sha256()
    with out_path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    digest = h.hexdigest()

    sha_path = out_dir / "SHA256SUMS"
    existing_sha_lines = [
        ln for ln in sha_path.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().endswith("eval/vt_in_template_400.jsonl")
    ]
    existing_sha_lines.append(f"{digest}  eval/vt_in_template_400.jsonl")
    sha_path.write_text("\n".join(existing_sha_lines) + "\n", encoding="utf-8")

    manifest_path = out_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["eval_counts"]["vt_in_template_400"] = 400
    manifest["eval_counts"]["vt_in_template_400_hops"] = {
        str(k): int(v) for k, v in sorted(hop_dist.items())
    }
    manifest["eval_counts"]["vt_in_template_400_clusters"] = len(clusters)
    manifest["sha256sums"]["eval/vt_in_template_400.jsonl"] = digest
    manifest["gates"]["vt_in_template_verification"] = {
        "passed": True,
        "rows": 400,
        "clusters": len(clusters),
        "hop_microblocks_verified": mb_pass,
        "solver_verified": solver_pass,
        "train_entity_overlap": 0,
        "train_vs_vt_it_doc_13word_overlaps": doc_overlaps,
        "train_vs_vt_it_full_content_13word_overlaps": content_overlaps,
        "unique_doc_shingles": n_doc_sh,
        "unique_content_shingles": n_full_sh,
    }
    tmp_m = manifest_path.with_suffix(".json.tmp")
    tmp_m.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_m.replace(manifest_path)
    return manifest["gates"]["vt_in_template_verification"]


@torch.no_grad()
def run_gpu_gate34_probe(out_dir: Path, n_samples: int = 24) -> dict[str, Any]:
    """Empirical GPU Gate 3/4 check on n=24 k=2 rows of vt_in_template_400.jsonl.

    Compares F(i)+GDN (B_total=0 remote), 1R-512 (one_shot_sparse), Native Dense,
    and Oracle-Bridge (1-hop bridge entity e1 hinted) under both 1R-512 and Dense.
    """
    from src.models.loop_attention import LoopAttentionConfig
    from src.models.qwen35_patch import patch_qwen35_model

    t0 = time.monotonic()
    vt_it_path = out_dir / "eval" / "vt_in_template_400.jsonl"
    k2_rows: list[dict[str, Any]] = []
    with vt_it_path.open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["hops"] == 2:
                k2_rows.append(r)
                if len(k2_rows) >= n_samples:
                    break
    assert len(k2_rows) == n_samples, f"Found only {len(k2_rows)} k=2 rows"

    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    cfg = AutoConfig.from_pretrained(MODEL_ID, local_files_only=True)
    text_cfg = cfg.text_config if hasattr(cfg, "text_config") else cfg
    text_cfg._attn_implementation = "sdpa"
    model = Qwen3_5ForCausalLM.from_pretrained(
        MODEL_ID, config=text_cfg, dtype=torch.bfloat16, local_files_only=True
    ).to("cuda").eval()
    torch.backends.cuda.matmul.allow_tf32 = True

    def _eval_prompts(prompts_ids: list[list[int]], answers: list[str], mode_cfg: LoopAttentionConfig | None) -> dict[str, Any]:
        # Clone or patch/unpatch cleanly via original self_attn save/restore
        orig_attns = {}
        if mode_cfg is not None:
            for l_idx in (3, 7, 11, 15, 19, 23, 27, 31):
                orig_attns[l_idx] = model.model.layers[l_idx].self_attn
            patch_qwen35_model(model, mode_cfg)

        correct = 0
        examples = []
        try:
            for pids, ans in zip(prompts_ids, answers):
                inp = torch.tensor([pids], dtype=torch.long, device="cuda")
                out = model(input_ids=inp, use_cache=False, logits_to_keep=1)
                next_id = int(out.logits[0, -1].argmax(dim=-1).item())
                pred = tok.decode([next_id], skip_special_tokens=False).strip()
                ok = (pred.lower() == ans.strip().lower())
                correct += int(ok)
                if len(examples) < 3:
                    examples.append({"target": ans, "pred_tok": pred, "ok": ok})
        finally:
            for l_idx, orig_mod in orig_attns.items():
                model.model.layers[l_idx].self_attn = orig_mod
            torch.cuda.empty_cache()

        return {
            "correct": correct,
            "total": len(answers),
            "accuracy": round(correct / max(1, len(answers)), 4),
            "examples": examples,
        }

    # Prepare 2-hop prompts (zero-shot) AND Oracle-Bridge prompts (intermediate e1 hinted, 1-hop)
    # Also prepare 1-shot Oracle-Bridge prompts (adding a 1-line format hint in user prompt to decouple format vs retrieval)
    prompts_2hop: list[list[int]] = []
    prompts_oracle_zs: list[list[int]] = []
    prompts_oracle_fmt: list[list[int]] = []
    answers: list[str] = []

    for r in k2_rows:
        pids = r["input_ids"][: r["prompt_len"]]
        prompts_2hop.append(pids)
        answers.append(r["answer"])

        full_txt = tok.decode(pids, skip_special_tokens=False)
        doc_part = full_txt.split("\n\nStart:", 1)[0]
        e1 = r["chain_entities"][1]
        r2 = r["relations"][1]
        q_ora_zs = f"\n\nStart: {e1}. Path: {r2}. Output one word only." + ASSISTANT_PREFIX
        prompts_oracle_zs.append(tok.encode(doc_part + q_ora_zs, add_special_tokens=False))
        q_ora_fmt = (
            f"\n\nAccording to the passage, what is the {r2} of {e1}? Output only the single word."
            + ASSISTANT_PREFIX
        )
        prompts_oracle_fmt.append(tok.encode(doc_part + q_ora_fmt, add_special_tokens=False))

    cfg_fi_gdn = LoopAttentionConfig(
        mode="one_shot_sparse",
        num_rounds=1,
        r_block=4,
        n_sink=4,
        w_local=64,
        B_total=0,
        B_1=None,
        B_2=None,
        router_type="exact_qk",
        exact_qk_agg="prob_max",
    )
    cfg_1r_512 = LoopAttentionConfig(
        mode="one_shot_sparse",
        num_rounds=1,
        r_block=4,
        n_sink=4,
        w_local=64,
        B_total=512,
        B_1=None,
        B_2=None,
        router_type="exact_qk",
        exact_qk_agg="prob_max",
    )

    res = {
        "n_samples": n_samples,
        "hops": 2,
        "dataset": "eval/vt_in_template_400.jsonl",
        "model_id": MODEL_ID,
        "enable_thinking": False,
        "F_i_plus_GDN_B0_2hop": _eval_prompts(prompts_2hop, answers, cfg_fi_gdn),
        "one_shot_1R_512_2hop": _eval_prompts(prompts_2hop, answers, cfg_1r_512),
        "dense_2hop": _eval_prompts(prompts_2hop, answers, None),
        "oracle_bridge_1R_512_in_template": _eval_prompts(prompts_oracle_zs, answers, cfg_1r_512),
        "oracle_bridge_dense_in_template": _eval_prompts(prompts_oracle_zs, answers, None),
        "oracle_bridge_1R_512_natural_q": _eval_prompts(prompts_oracle_fmt, answers, cfg_1r_512),
        "oracle_bridge_dense_natural_q": _eval_prompts(prompts_oracle_fmt, answers, None),
        "wall_time_sec": round(time.monotonic() - t0, 3),
    }

    del model
    torch.cuda.empty_cache()

    manifest_path = out_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["gates"]["gate_3_4_empirical_gpu_probe"] = res
    tmp_m = manifest_path.with_suffix(".json.tmp")
    tmp_m.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_m.replace(manifest_path)

    print(f"[Gate3/4 GPU Probe] Completed in {res['wall_time_sec']}s:", flush=True)
    for k, v in res.items():
        if isinstance(v, dict) and "accuracy" in v:
            print(f"  {k}: {v['correct']}/{v['total']} ({v['accuracy']*100:.1f}%) ex={v['examples'][:2]}", flush=True)
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Build & verify P2-0 16K Cleanroom Dataset.")
    parser.add_argument(
        "--output-dir", type=str, default="data/p20_16k_v1"
    )
    parser.add_argument(
        "--stage",
        choices=("all", "cleanroom", "r2", "build", "verify", "vt_in_template", "gate34_probe"),
        default="all",
    )
    parser.add_argument(
        "--r2-cache",
        type=str,
        default=os.environ.get(
            "LOOPATTN_R2_CACHE",
            str(_REPO_ROOT / "data" / "p20_16k_v1" / "r2_selfdistill_150.jsonl"),
        ),
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    vocab_path = out_dir / "vocab_contract.json"
    cleanroom_path = out_dir / "musique_cleanroom_index.json"
    r2_cache_path = Path(args.r2_cache)

    if args.stage in ("all", "cleanroom"):
        build_musique_cleanroom_index(cleanroom_path, include_lbv2=True)

    if args.stage in ("all", "r2"):
        generate_r2_selfdistill(r2_cache_path, target_rows=150, max_new_tokens=768, batch_size=64, seed=args.seed)

    if args.stage in ("all", "build"):
        assert vocab_path.exists(), f"Missing {vocab_path}; run build_qwen35_vocab_contract.py first"
        assert cleanroom_path.exists(), f"Missing {cleanroom_path}; run --stage cleanroom first"
        assert r2_cache_path.exists(), f"Missing {r2_cache_path}; run --stage r2 first"
        build_all_datasets(out_dir, vocab_path, cleanroom_path, r2_cache_path, seed=args.seed)

    if args.stage in ("all", "verify"):
        verify_gates_and_write_manifest(out_dir)

    if args.stage in ("all", "vt_in_template"):
        build_and_verify_vt_in_template(out_dir, r2_cache_path, seed=args.seed)

    if args.stage == "gate34_probe":
        run_gpu_gate34_probe(out_dir, n_samples=24)


if __name__ == "__main__":
    main()
