"""Build Zero-Leak Natural + Code Multi-Hop 16K Dataset (`data/m2_natural_16k/` & `data/m2_natural_16k_v2/`).

Constructs the `m2_natural_16k` (v1) / `m2_natural_16k_v2` (v2) dataset for `M2` natural+code multi-hop experiments:
  - Train (`2,400` rows, `300/300` strict `7:1` task:retention blocks, exact `16,384` tokens,
    ChatML `enable_thinking=False`, zero `"Answer:/Evidence:"` target prefixes):
      * `A2` (`1,200` rows = `50.0%`): Cleanroom `MuSiQue` 16K from `musique_ans_v1.0_train.jsonl`
        (v1: `420/480/300`; v2: `460/520/220` with strict `<= 3` cap on BOTH final supporting paragraph
        and normalized final answer + `0` duplicate questions), `last_3_paragraphs_pure_distractors=True`,
        exact word-boundary per-hop `gold_microblocks`, ordered `gold_hop_microblocks`, AND full
        supporting-paragraph `gold_para_microblocks` (titles + bridge entities + answers), 100% cleanroom
        excluded against ALL active + Phase-1 evals (`musique_dev 2,417`, `LBv1 600`, `LBv2 503`,
        `PG19 val/test`, `GHREPOS val`, `guardrails_full_ifeval541`, `vt_*`) + short-question guard.
      * `A3` (`500` rows = `20.8%`): Anti-shortcut GitHub code call-graph / constant-propagation chains
        (`150` 2-hop : `200` 3-hop : `150` 4-hop = `30:40:30`), ZERO `# config_leaf`/`# handler_leaf`
        comment giveaways, `24` competing 2..4-hop distractor chains + `57` total leaf bindings
        (`1` gold + `24` competing + `32` standalone) per row, full key+val `gold_microblocks` &
        `gold_hop_microblocks` covering BOTH LHS lookup key `u` and RHS value `v` + `gold_para_microblocks`,
        code-style-independent `opener_id` & `jitter_shift`, clean `ghrepos_train` (0 overlap with held-out `ghrepos_val`).
      * `A4` (`400` rows = `16.7%`): Single-hop guard (v1: `360` bit-identical from `p20_16k_v1/train.jsonl`
        + `40` extra `lookup_d4`/`vt_k1`; v2: `320` balanced bit-identical from `p20_16k_v1/train.jsonl`
        + `80` cleanroom `aps/super_glue/boolq/train` `16K` `Yes`/`No` Wikipedia rows, `40 Yes / 40 No`).
      * `R1` (`150` = `6.25%`) + `R2` (`150` = `6.25%`): Exact bit-identical retention rows from
        `p20_16k_v1/train.jsonl`.
  - Eval (`eval/`):
      * `musique_16k_800.jsonl`: First `256` rows bit-identical to `data/p20_16k_v1/eval/musique_16k_256.jsonl`
        + `544` stratified `musique_ans_v1.0_dev.jsonl` rows (`414` 2-hop, `251` 3-hop, `135` 4-hop);
        in v2, prompts/answers/ids/labels/gold_microblocks are 100% bit-identical to v1 with added
        `gold_para_microblocks` and connected-component `cluster_id` (`C=327`).
      * `longbench_2wikimqa_16k_200.jsonl`: `200` zero-shot OOD rows from `longbench_v1/data/2wikimqa.jsonl`
        (`<= 16,384` tokens, middle-truncated only when needed, exact `answer_aliases`).
      * `longbench_hotpotqa_16k_200.jsonl`: `200` zero-shot OOD rows from `longbench_v1/data/hotpotqa.jsonl`
        (`<= 16,384` tokens, middle-truncated only when needed, exact `answer_aliases`).
      * `code_multihop_16k_200.jsonl`: `200` held-out anti-shortcut `A3` 2..4-hop rows (`60/80/60`) built
        from clean held-out `ghrepos_val` + `eval_entities` (`0` overlap with train, full key+val spans).
      * `guardrails_full_ifeval541.jsonl`: exact copy from `data/m2_16k_v2/eval/` (`100` GSM8K + `541` IFEval).

CPU-only by design: never touches any GPU or modifies read-only source directories.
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
import shutil
import socket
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
from transformers import AutoTokenizer, PreTrainedTokenizerBase

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.data.build_p20_16k_dataset import (
    ASSISTANT_PREFIX,
    GHREPOS_POOL_CHUNKS_DIR,
    IM_END,
    LONGBENCH_V1_DATA_DIR,
    LONGBENCH_V2_PATH,
    MAX_GOLD_BLOCKS,
    MODEL_ID,
    MUSIQUE_DEV_PATH,
    MUSIQUE_TRAIN_PATH,
    N_SINK,
    NATURAL_OPENERS,
    PG19_TEST_PARQUET,
    R_BLOCK,
    SEQ_LEN,
    TAIL_WINDOW,
    W_LOCAL,
    CleanHaystackPool,
    FastShingleIndex,
    _build_musique_16k_row,
    _embed_facts_in_haystack_text,
    _ensure_enough_pad,
    _norm_ans_str,
    _sanitize_haystack_text,
    _strip_chatml_tags,
    build_a4_singlehop_row,
    char_span_to_token_span,
    compute_s_k,
    find_answer_char_span_in_body,
    norm_para_hash,
    pick_opener_and_jitter,
    resolve_local_model_sha,
    select_capped_gold_microblocks,
    trim_text_to_exact_tokens,
)
from scripts.data.build_v4_a1_dataset import (
    DEFAULT_HAYSTACK_CACHE,
    DEFAULT_M2_DIR,
    DEFAULT_P20_DIR,
    DEFAULT_VOCAB_PATH,
    _sha256_file,
    compute_code_sha256,
    detect_conda_env,
)
from src.utils.repro_meta import resolve_git_commit

DEFAULT_OUT_DIR = _REPO_ROOT / "data/m2_natural_16k"
DEFAULT_V2_OUT_DIR = _REPO_ROOT / "data/m2_natural_16k_v2"
DEFAULT_CLEANROOM_INDEX = DEFAULT_P20_DIR / "musique_cleanroom_index.json"
BOOLQ_TRAIN_PARQUET = (
    Path(os.environ.get("HF_HUB_CACHE", str(Path.home() / ".cache" / "huggingface" / "hub")))
    / "datasets--aps--super_glue/snapshots/3de24cf8022e94f4ee4b9d55a6f539891524d646/boolq/train-00000-of-00001.parquet"
)

_QUESTION_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "of", "in", "is", "was", "are", "were", "what", "who", "which",
        "where", "when", "why", "how", "to", "a", "an", "and", "or", "for",
        "on", "by", "with", "from", "as", "at", "that", "this", "do", "does",
        "did", "be", "been", "has", "have", "had", "it", "its", "name",
    }
)


def _norm_question_str(text: str) -> str:
    """Normalize question text for exact and `< 13`-word cleanroom deduplication."""
    return " ".join(re.findall(r"[a-z0-9]+", unicodedata.normalize("NFKC", text).lower()))


class ShortQuestionGuard:
    """Exact normalized-question & word-Jaccard (>= 0.75) cleanroom guard closing the <13-word shingle blind spot."""

    def __init__(self, jaccard_thresh: float = 0.75) -> None:
        self.jaccard_thresh = jaccard_thresh
        self.exact_qs: set[str] = set()
        self.q_word_sets: list[frozenset[str]] = []
        self.tok_to_qidxs: dict[str, list[int]] = {}

    def add(self, q: str) -> None:
        nq = _norm_question_str(q)
        if not nq or nq in self.exact_qs:
            return
        self.exact_qs.add(nq)
        ws = frozenset(nq.split())
        if len(ws) >= 4:
            qidx = len(self.q_word_sets)
            self.q_word_sets.append(ws)
            idx_toks = [w for w in ws if w not in _QUESTION_STOPWORDS] or list(ws)
            for w in idx_toks:
                self.tok_to_qidxs.setdefault(w, []).append(qidx)

    def has_overlap(self, q: str) -> bool:
        nq = _norm_question_str(q)
        if not nq:
            return False
        if nq in self.exact_qs:
            return True
        ws = frozenset(nq.split())
        if len(ws) < 4:
            return False
        idx_toks = [w for w in ws if w not in _QUESTION_STOPWORDS] or list(ws)
        hits: Counter[int] = Counter()
        for w in idx_toks:
            for qi in self.tok_to_qidxs.get(w, ()):
                hits[qi] += 1
        min_shared = 1 if len(idx_toks) <= 2 else 2
        for qi, c in hits.items():
            if c < min_shared:
                continue
            ews = self.q_word_sets[qi]
            inter = len(ws & ews)
            union = len(ws | ews)
            if union > 0 and (inter / union) >= self.jaccard_thresh:
                return True
        return False

# Regexes to audit anti-shortcut A3 code chains directly from decoded document text
CONST_LINK_RE = re.compile(r"\nCONST_MAP\[ ([A-Za-z0-9]+) \] = CONST_MAP\[ ([A-Za-z0-9]+) \]\n")
CONST_LEAF_RE = re.compile(r"\nCONST_MAP\[ ([A-Za-z0-9]+) \] = ([A-Za-z0-9]+)\n")
FUNC_LINK_RE = re.compile(r"\nCALL_GRAPH\[ ([A-Za-z0-9]+) \] = lambda: CALL_GRAPH\[ ([A-Za-z0-9]+) \]\(\)\n")
FUNC_LEAF_RE = re.compile(r"\nCALL_GRAPH\[ ([A-Za-z0-9]+) \] = lambda: ([A-Za-z0-9]+)\n")
SIB_CONST_RE = re.compile(r"\n(AUX|ALT|BAK)_MAP\[ ([A-Za-z0-9]+) \] = ([A-Za-z0-9]+)\n")
SIB_FUNC_RE = re.compile(r"\n(AUX|ALT|BAK)_GRAPH\[ ([A-Za-z0-9]+) \] = lambda: ([A-Za-z0-9]+)\n")
FORBIDDEN_A3_COMMENTS = ("# config_leaf", "# config_link", "# handler_leaf", "# handler_link")


# ==============================================================================
# Anti-Shortcut A3 Code Call-Graph / Constant-Propagation Builder & Auditor
# ==============================================================================


def audit_code_multihop_text(
    doc_text: str,
    code_style: str,
    start_entity: str,
    expected_hops: int,
    expected_answer: str,
) -> dict[str, Any]:
    """Audit decoded code document directly for zero comment/sibling giveaways & competing multi-hop chains."""
    has_forbidden_comment = any(c in doc_text for c in FORBIDDEN_A3_COMMENTS)
    link_re = CONST_LINK_RE if code_style == "const" else FUNC_LINK_RE
    leaf_re = CONST_LEAF_RE if code_style == "const" else FUNC_LEAF_RE
    sib_re = SIB_CONST_RE if code_style == "const" else SIB_FUNC_RE

    links: dict[str, list[str]] = {}
    leaves: dict[str, list[str]] = {}
    for m in link_re.finditer(doc_text):
        links.setdefault(m.group(1), []).append(m.group(2))
    for m in leaf_re.finditer(doc_text):
        leaves.setdefault(m.group(1), []).append(m.group(2))

    sib_keys: dict[str, set[str]] = {"AUX": set(), "ALT": set(), "BAK": set()}
    for m in sib_re.finditer(doc_text):
        sib_keys[m.group(1)].add(m.group(2))

    all_lhs_keys = set(links) | set(leaves)
    sibling_isomorphic = bool(
        all_lhs_keys
        and sib_keys["AUX"] == all_lhs_keys
        and sib_keys["ALT"] == all_lhs_keys
        and sib_keys["BAK"] == all_lhs_keys
    )
    aux_leaf_cands = [vs[0] for k, vs in leaves.items() if k in sib_keys["AUX"] and len(vs) == 1]
    query_blind_aux_leaf_unique = bool(len(aux_leaf_cands) == 1 and aux_leaf_cands[0] == expected_answer)

    # Duplicate keys or overlapping link+leaf keys
    dup_keys = sum(1 for vs in links.values() if len(vs) > 1) + sum(1 for vs in leaves.values() if len(vs) > 1)
    dup_keys += len(set(links) & set(leaves))

    # Trace every root (node in links with in-degree 0 among link targets)
    link_targets = {v for vs in links.values() for v in vs}
    roots = [u for u in links if u not in link_targets]

    chain_lengths: Counter[int] = Counter()
    gold_valid = False
    gold_trace_len = 0
    gold_trace_ans: str | None = None

    for root in roots:
        cur = root
        seen = {cur}
        steps = 0
        ans: str | None = None
        valid = True
        while cur in links:
            nxts = links[cur]
            if len(nxts) != 1:
                valid = False
                break
            nxt = nxts[0]
            steps += 1
            if nxt in seen:
                valid = False
                break
            seen.add(nxt)
            cur = nxt
        if valid and cur in leaves and len(leaves[cur]) == 1:
            steps += 1
            ans = leaves[cur][0]
            chain_lengths[steps] += 1
            if root == start_entity:
                gold_trace_len = steps
                gold_trace_ans = ans
                gold_valid = (steps == expected_hops and ans == expected_answer and dup_keys == 0)

    competing_multihop = sum(c for L, c in chain_lengths.items() if L >= 2) - (1 if gold_valid else 0)
    competing_same_hop = chain_lengths.get(expected_hops, 0) - (1 if gold_valid else 0)
    return {
        "has_forbidden_comment": has_forbidden_comment,
        "dup_keys": dup_keys,
        "gold_valid": gold_valid,
        "gold_trace_len": gold_trace_len,
        "gold_trace_ans": gold_trace_ans,
        "competing_multihop_chains": competing_multihop,
        "competing_same_hop_chains": competing_same_hop,
        "total_leaf_bindings": len(leaves),
        "sibling_isomorphic": sibling_isomorphic,
        "aux_leaf_cand_count": len(aux_leaf_cands),
        "query_blind_aux_leaf_unique": query_blind_aux_leaf_unique,
    }


def build_a3_code_v2_row(
    row_idx: int,
    tok: PreTrainedTokenizerBase,
    entity_pool: Sequence[str],
    gh_pool: CleanHaystackPool,
    hops: int,
    rng: random.Random,
    *,
    is_eval: bool = False,
    haystack_source_label: str = "ghrepos_train",
    n_competing_chains: int = 24,
    n_leaf_distractors: int = 32,
    forbidden_sh: FastShingleIndex | None = None,
) -> dict[str, Any]:
    """Build one anti-shortcut 16K code multi-hop row (ZERO comment/sibling giveaways + 24 competing 2..4-hop chains)."""
    assert 2 <= hops <= 4
    style = "const" if (row_idx % 2 == 0) else "func"

    # Competing chain lengths balanced across 2, 3, 4 (exact 8 of each -> 1/9 same-hop chance!)
    comp_lengths = [2] * 8 + [3] * 8 + [4] * 8
    assert len(comp_lengths) == n_competing_chains
    need_ents = (
        (hops + 1)
        + 3 * hops
        + sum((L + 1) + 3 * L for L in comp_lengths)
        + 5 * n_leaf_distractors
    )

    for _attempt in range(8):
        doc_id, raw_code = gh_pool.sample_text_chars(min_chars=75_000, rng=rng)
        pool_ents = rng.sample(list(entity_pool), need_ents)
        nodes = pool_ents[: hops + 1]
        target = nodes[-1]
        ptr = hops + 1

        snippets: list[tuple[str, str]] = []
        hop_tags: list[str] = []
        hop_answers: list[str] = []

        if style == "const":
            # Gold chain (ZERO distinguishing comments; identical AUX/ALT/BAK siblings on ALL LHS keys!)
            for h in range(hops):
                u, v = nodes[h], nodes[h + 1]
                tag = f"gold_h{h}"
                if h < hops - 1:
                    snip = f"\nCONST_MAP[ {u} ] = CONST_MAP[ {v} ]\n"
                else:
                    snip = f"\nCONST_MAP[ {u} ] = {v}\n"
                snippets.append((tag, snip))
                hop_tags.append(tag)
                hop_answers.append(v)
                for pref in ("AUX", "ALT", "BAK"):
                    dec = pool_ents[ptr]
                    ptr += 1
                    snippets.append((f"sib_h{h}_{pref}", f"\n{pref}_MAP[ {u} ] = {dec}\n"))

            # 24 competing multi-hop chains with IDENTICAL syntax & IDENTICAL AUX/ALT/BAK siblings
            for ci, c_len in enumerate(comp_lengths):
                cnodes = pool_ents[ptr : ptr + c_len + 1]
                ptr += c_len + 1
                for ch in range(c_len):
                    cu, cv = cnodes[ch], cnodes[ch + 1]
                    if ch < c_len - 1:
                        snippets.append((f"cchain_{ci}_{ch}", f"\nCONST_MAP[ {cu} ] = CONST_MAP[ {cv} ]\n"))
                    else:
                        snippets.append((f"cchain_{ci}_{ch}", f"\nCONST_MAP[ {cu} ] = {cv}\n"))
                    for pref in ("AUX", "ALT", "BAK"):
                        dec = pool_ents[ptr]
                        ptr += 1
                        snippets.append((f"csib_{ci}_{ch}_{pref}", f"\n{pref}_MAP[ {cu} ] = {dec}\n"))

            # 32 standalone distractor leaves with IDENTICAL AUX/ALT/BAK siblings
            for di in range(n_leaf_distractors):
                s_e, t_e = pool_ents[ptr], pool_ents[ptr + 1]
                ptr += 2
                snippets.append((f"dist_{di}", f"\nCONST_MAP[ {s_e} ] = {t_e}\n"))
                for pref in ("AUX", "ALT", "BAK"):
                    dec = pool_ents[ptr]
                    ptr += 1
                    snippets.append((f"dsib_{di}_{pref}", f"\n{pref}_MAP[ {s_e} ] = {dec}\n"))

            q_str = (
                f"\n\nTrace Python constant CONST_MAP[ {nodes[0]} ] to its final value. "
                "Output one word only."
            )
        else:
            for h in range(hops):
                u, v = nodes[h], nodes[h + 1]
                tag = f"gold_h{h}"
                if h < hops - 1:
                    snip = f"\nCALL_GRAPH[ {u} ] = lambda: CALL_GRAPH[ {v} ]()\n"
                else:
                    snip = f"\nCALL_GRAPH[ {u} ] = lambda: {v}\n"
                snippets.append((tag, snip))
                hop_tags.append(tag)
                hop_answers.append(v)
                for pref in ("AUX", "ALT", "BAK"):
                    dec = pool_ents[ptr]
                    ptr += 1
                    snippets.append((f"sib_h{h}_{pref}", f"\n{pref}_GRAPH[ {u} ] = lambda: {dec}\n"))

            for ci, c_len in enumerate(comp_lengths):
                cnodes = pool_ents[ptr : ptr + c_len + 1]
                ptr += c_len + 1
                for ch in range(c_len):
                    cu, cv = cnodes[ch], cnodes[ch + 1]
                    if ch < c_len - 1:
                        snippets.append((f"cchain_{ci}_{ch}", f"\nCALL_GRAPH[ {cu} ] = lambda: CALL_GRAPH[ {cv} ]()\n"))
                    else:
                        snippets.append((f"cchain_{ci}_{ch}", f"\nCALL_GRAPH[ {cu} ] = lambda: {cv}\n"))
                    for pref in ("AUX", "ALT", "BAK"):
                        dec = pool_ents[ptr]
                        ptr += 1
                        snippets.append((f"csib_{ci}_{ch}_{pref}", f"\n{pref}_GRAPH[ {cu} ] = lambda: {dec}\n"))

            for di in range(n_leaf_distractors):
                s_e, t_e = pool_ents[ptr], pool_ents[ptr + 1]
                ptr += 2
                snippets.append((f"dist_{di}", f"\nCALL_GRAPH[ {s_e} ] = lambda: {t_e}\n"))
                for pref in ("AUX", "ALT", "BAK"):
                    dec = pool_ents[ptr]
                    ptr += 1
                    snippets.append((f"dsib_{di}_{pref}", f"\n{pref}_GRAPH[ {s_e} ] = lambda: {dec}\n"))

            q_str = (
                f"\n\nEvaluate CALL_GRAPH[ {nodes[0]} ]() to its final returned value. "
                "Output one word only."
            )

        assert ptr == need_ents
        rng.shuffle(snippets)
        suffix_text = q_str + ASSISTANT_PREFIX + target + IM_END
        op_idx, op_str, jit_str, shift = pick_opener_and_jitter(
            tok,
            raw_code,
            rng,
            opener_idx=(row_idx // 2) % len(NATURAL_OPENERS),
            target_shift=0 if is_eval else ((row_idx // 2) % 4),
        )
        header = "<|im_start|>user\n" + op_str + jit_str

        body_text = ""
        rel_spans: dict[str, tuple[int, int]] = {}
        for pref_chars in (30_000, 18_000, 10_000, 5_000, 2_000, 0):
            body_text, rel_spans = _embed_facts_in_haystack_text(
                snippets, raw_code, rng, target_prefix_chars=pref_chars
            )
            if len(tok.encode(header + body_text, add_special_tokens=False)) <= SEQ_LEN - 1500:
                break
        else:
            continue

        p_len_a3 = len(tok.encode(header + body_text + "\n", add_special_tokens=False))
        tail_code = _ensure_enough_pad(tok, raw_code[34_000:72_000], gh_pool, SEQ_LEN - p_len_a3, rng)
        full_text, full_ids = trim_text_to_exact_tokens(
            tok, header + body_text + "\n", tail_code, suffix_text, target_tokens=SEQ_LEN
        )
        if forbidden_sh is not None and forbidden_sh.count_overlaps(_strip_chatml_tags(full_text)) > 0:
            continue
        break
    else:
        raise RuntimeError(f"A3V2_{row_idx}: could not construct clean zero-overlap row")

    prompt_text = full_text[: len(full_text) - len(target + IM_END)]
    prompt_ids = tok.encode(prompt_text, add_special_tokens=False)
    assert full_ids[: len(prompt_ids)] == prompt_ids
    assert len(full_ids) == SEQ_LEN and tok.decode(full_ids, skip_special_tokens=False) == full_text
    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids) :]

    s_k = compute_s_k(len(prompt_ids), TAIL_WINDOW)
    max_legal_block = (s_k - W_LOCAL - 1) // R_BLOCK

    enc = tok(full_text, add_special_tokens=False, return_offsets_mapping=True)
    offsets = enc["offset_mapping"]
    assert enc["input_ids"] == full_ids

    header_off = len(header)
    min_blk = (N_SINK + R_BLOCK - 1) // R_BLOCK  # = 1
    hop_tok_spans: list[tuple[int, int]] = []
    hop_kv_blks: list[list[int]] = []
    hop_full_blks: list[list[int]] = []
    for h_idx, (tag, h_ans) in enumerate(zip(hop_tags, hop_answers)):
        rs, re_ = rel_spans[tag]
        snip = full_text[header_off + rs : header_off + re_]
        lead_nl = len(snip) - len(snip.lstrip("\n"))
        trail_nl = len(snip) - len(snip.rstrip("\n"))
        full_ts, full_te = char_span_to_token_span(
            offsets, header_off + rs + lead_nl, header_off + re_ - trail_nl
        )
        assert full_te <= s_k - W_LOCAL, f"A3V2_{row_idx}: gold snippet at {full_te} >= s_k-W_LOCAL"
        hop_tok_spans.append((full_ts, full_te))

        # Core LHS-key `u` through RHS-value `v` span fits in <= 15 <= 16 blocks across hops=2..4!
        h_key = nodes[h_idx]
        u_s, u_e = find_answer_char_span_in_body(snip, " " + h_key)
        v_rel_s, v_rel_e = find_answer_char_span_in_body(snip[u_e:], " " + h_ans)
        kv_ts, kv_te = char_span_to_token_span(
            offsets, header_off + rs + u_s, header_off + rs + u_e + v_rel_e
        )
        kv_b = list(
            range(
                max(min_blk, kv_ts // R_BLOCK),
                min(max_legal_block, max(kv_ts, kv_te - 1) // R_BLOCK) + 1,
            )
        )
        full_b = list(
            range(
                max(min_blk, full_ts // R_BLOCK),
                min(max_legal_block, max(full_ts, full_te - 1) // R_BLOCK) + 1,
            )
        )
        hop_kv_blks.append(kv_b)
        hop_full_blks.append(full_b)

    # Pass 1: preserve 100% of [LHS key u .. RHS val v] blocks; Pass 2: fill outer binding syntax up to cap=16
    chosen_set: set[int] = set()
    for kv_b in hop_kv_blks:
        for b in kv_b:
            if b not in chosen_set and len(chosen_set) < MAX_GOLD_BLOCKS:
                chosen_set.add(b)
    for full_b in hop_full_blks:
        for b in full_b:
            if b not in chosen_set and len(chosen_set) < MAX_GOLD_BLOCKS:
                chosen_set.add(b)
    gold_blocks = sorted(chosen_set)
    hop_blocks = [[b for b in full_b if b in chosen_set] for full_b in hop_full_blks]
    gold_para_blocks = sorted(chosen_set.union(*hop_full_blks))
    assert len(hop_blocks) == hops and all(len(hb) >= 1 for hb in hop_blocks)
    for h_idx, hb in enumerate(hop_blocks):
        sl = [t for b in hb for t in full_ids[b * R_BLOCK : (b + 1) * R_BLOCK]]
        dec_h = _norm_ans_str(tok.decode(sl, skip_special_tokens=False))
        assert _norm_ans_str(nodes[h_idx]) in dec_h, (
            f"A3V2_{row_idx} hop {h_idx}: missing LHS lookup key {nodes[h_idx]!r} in {dec_h!r}"
        )
        assert _norm_ans_str(nodes[h_idx + 1]) in dec_h, (
            f"A3V2_{row_idx} hop {h_idx}: missing RHS value {nodes[h_idx + 1]!r} in {dec_h!r}"
        )

    code_audit = audit_code_multihop_text(prompt_text, style, nodes[0], hops, target)
    assert not code_audit["has_forbidden_comment"]
    assert code_audit["dup_keys"] == 0 and code_audit["gold_valid"]
    assert code_audit["competing_multihop_chains"] == n_competing_chains
    assert code_audit["competing_same_hop_chains"] >= 8
    assert code_audit["sibling_isomorphic"] is True
    assert code_audit["aux_leaf_cand_count"] >= 50
    assert code_audit["query_blind_aux_leaf_unique"] is False

    row = {
        "row_id": f"EVAL_CODE_{row_idx:04d}" if is_eval else f"A3_{row_idx:04d}",
        "bucket": "eval_code_multihop_16k" if is_eval else "A3",
        "bucket_name": "eval_code_multihop_16k" if is_eval else "code_synth_multihop_v2",
        "is_forked": False,
        "seq_len": SEQ_LEN,
        "prompt_len": len(prompt_ids),
        "s_k": s_k,
        "hops": hops,
        "code_style": style,
        "chain_entities": nodes,
        "question": q_str.strip(),
        "answer": target,
        "answer_aliases": [],
        "haystack_source": haystack_source_label,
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
        "gold_para_microblocks": gold_para_blocks,
        "hop_answers": hop_answers,
        "code_audit": code_audit,
    }
    return row


# ==============================================================================
# LongBench v1 OOD Builder (`2wikimqa` & `hotpotqa`, `<= 16,384` tokens)
# ==============================================================================


def build_longbench_eval_rows(
    src_path: Path,
    dataset_name: str,
    tok: PreTrainedTokenizerBase,
    max_total_tokens: int = SEQ_LEN,
    reserve_gen_tokens: int = 64,
) -> list[dict[str, Any]]:
    """Build exact ChatML (`enable_thinking=False`) LongBench v1 eval rows (`<= 16,384` tokens)."""
    assert dataset_name in ("2wikimqa", "hotpotqa")
    id_pref = "EVAL_LB2WIKI" if dataset_name == "2wikimqa" else "EVAL_LBHOTPOT"
    bucket = f"eval_longbench_{dataset_name}_16k"
    sep_str = "\n...\n"
    sep_ids = tok.encode(sep_str, add_special_tokens=False)

    out: list[dict[str, Any]] = []
    with src_path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            raw = json.loads(line)
            question = _sanitize_haystack_text(raw["input"]).strip()
            context = _sanitize_haystack_text(raw["context"]).strip()
            answers = [unicodedata.normalize("NFC", str(a)).strip() for a in raw["answers"] if str(a).strip()]
            assert answers, f"{dataset_name}[{idx}] has empty answers"
            answer = answers[0]
            aliases = answers[1:]

            opener_idx = 0
            opener_str = NATURAL_OPENERS[opener_idx]  # "Context:\n"
            header = "<|im_start|>user\n" + opener_str
            q_suffix = (
                f"\n\nQuestion: {question}\n"
                "Answer concisely with only the final answer."
                + ASSISTANT_PREFIX
            )
            ans_suffix = answer + IM_END

            header_ids = tok.encode(header, add_special_tokens=False)
            q_suf_ids = tok.encode(q_suffix, add_special_tokens=False)
            ans_ids = tok.encode(ans_suffix, add_special_tokens=False)
            max_prompt_budget = min(max_total_tokens - len(ans_ids), max_total_tokens - reserve_gen_tokens)
            ctx_budget = max_prompt_budget - len(header_ids) - len(q_suf_ids)
            assert ctx_budget >= 512

            ctx_ids = tok.encode(context, add_special_tokens=False)
            truncated = False
            if len(ctx_ids) > ctx_budget:
                truncated = True
                # Standard LongBench middle-truncation (keeps start & end cleanly, trims until exact fit)
                for margin in (0, 2, 4, 8, 16, 32):
                    avail = ctx_budget - len(sep_ids) - margin
                    half = avail // 2
                    cand_ctx_ids = ctx_ids[:half] + sep_ids + ctx_ids[-(avail - half) :]
                    cand_ctx = tok.decode(cand_ctx_ids, skip_special_tokens=False)
                    if "\ufffd" in cand_ctx:
                        # Clean UTF-8 boundary by stripping replacement char
                        cand_ctx = cand_ctx.replace("\ufffd", "")
                    prompt_text = header + cand_ctx + q_suffix
                    full_text = prompt_text + ans_suffix
                    prompt_ids = tok.encode(prompt_text, add_special_tokens=False)
                    full_ids = tok.encode(full_text, add_special_tokens=False)
                    if (
                        len(prompt_ids) <= max_prompt_budget
                        and len(full_ids) <= max_total_tokens
                        and full_ids[: len(prompt_ids)] == prompt_ids
                        and tok.decode(full_ids, skip_special_tokens=False) == full_text
                    ):
                        break
                else:
                    raise RuntimeError(f"Could not middle-truncate {dataset_name}[{idx}] cleanly")
            else:
                # Ensure exact NFC/round-trip canonical context
                ctx_rt = tok.decode(ctx_ids, skip_special_tokens=False)
                prompt_text = header + ctx_rt + q_suffix
                full_text = prompt_text + ans_suffix
                prompt_ids = tok.encode(prompt_text, add_special_tokens=False)
                full_ids = tok.encode(full_text, add_special_tokens=False)
                if tok.decode(full_ids, skip_special_tokens=False) != full_text or full_ids[: len(prompt_ids)] != prompt_ids:
                    full_text = tok.decode(full_ids, skip_special_tokens=False)
                    prompt_text = full_text[: len(full_text) - len(ans_suffix)]
                    prompt_ids = tok.encode(prompt_text, add_special_tokens=False)
                    assert full_ids[: len(prompt_ids)] == prompt_ids

            assert len(full_ids) <= max_total_tokens and len(prompt_ids) <= max_prompt_budget
            assert full_ids[: len(prompt_ids)] == prompt_ids
            assert tok.decode(full_ids, skip_special_tokens=False) == full_text
            labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids) :]
            s_k = compute_s_k(len(prompt_ids), TAIL_WINDOW)

            out.append(
                {
                    "row_id": f"{id_pref}_{idx:04d}",
                    "bucket": bucket,
                    "bucket_name": bucket,
                    "dataset": dataset_name,
                    "lb_id": str(raw["_id"]),
                    "cluster_id": str(raw["_id"]),
                    "is_forked": False,
                    "seq_len": len(full_ids),
                    "prompt_len": len(prompt_ids),
                    "s_k": s_k,
                    "truncated": truncated,
                    "question": question,
                    "answer": answer,
                    "answer_aliases": aliases,
                    "opener_id": opener_idx,
                    "opener_str": opener_str,
                    "input_ids": full_ids,
                    "labels": labels,
                }
            )
    assert len(out) == 200, f"Expected 200 rows in {dataset_name}, got {len(out)}"
    return out


# ==============================================================================
# Cleanroom BoolQ 16K Yes/No Builder (`A4`, `P1-13`) & Complete Cleanroom Index
# ==============================================================================


def _format_boolq_question(raw_q: str) -> str:
    q = unicodedata.normalize("NFC", _sanitize_haystack_text(raw_q)).strip()
    if q:
        q = q[0].upper() + q[1:]
    if q and not q.endswith("?"):
        q = q + "?"
    return q


def _split_boolq_passage(raw_p: str) -> tuple[str, str]:
    cleaned = _sanitize_haystack_text(raw_p).strip()
    cleaned = re.sub(r"\n{2,}", "\n", cleaned)
    if " -- " in cleaned:
        title, body = cleaned.split(" -- ", 1)
        return title.strip(), body.strip()
    return "", cleaned


def _build_boolq_16k_row(
    row_id: str,
    tok: PreTrainedTokenizerBase,
    question: str,
    answer: str,
    title: str,
    body: str,
    boolq_idx: int,
    distractor_pool: Sequence[tuple[str, str, str]],
    opener_idx: int,
    jitter_shift: int,
    rng: random.Random,
) -> dict[str, Any]:
    """Assemble an exact 16,384-token cleanroom BoolQ `Yes`/`No` row in `A4` matching `A2` prompt format."""
    assert answer in ("Yes", "No")
    question = unicodedata.normalize("NFC", question.strip())
    title = unicodedata.normalize("NFC", _sanitize_haystack_text(title).strip())
    body = unicodedata.normalize("NFC", re.sub(r"\n{2,}", "\n", _sanitize_haystack_text(body).strip()))

    sup_para = {"orig_idx": 0, "title": title, "body": body, "is_support": True}
    existing_hashes = {norm_para_hash(body)}
    existing_titles = {title.lower()} if title else set()

    total_chars = len(title) + len(body) + 16
    extra_distractors: list[dict[str, Any]] = []
    n_pool = len(distractor_pool)
    attempts = 0
    while total_chars < 88_000 and attempts < 4000:
        attempts += 1
        h, dt, db = distractor_pool[rng.randrange(n_pool)]
        if h in existing_hashes or (dt and dt.lower() in existing_titles):
            continue
        existing_hashes.add(h)
        if dt:
            existing_titles.add(dt.lower())
        clean_db = re.sub(r"\n{2,}", "\n", _sanitize_haystack_text(db).strip())
        extra_distractors.append(
            {"orig_idx": -1, "title": _sanitize_haystack_text(dt).strip(), "body": clean_db, "is_support": False}
        )
        total_chars += len(dt) + len(clean_db) + 16

    assert len(extra_distractors) >= 6, "Not enough clean distractors to pad 16K BoolQ row"
    front_pool = [sup_para] + extra_distractors[:-3]
    rng.shuffle(front_pool)
    tail_3_distractors = extra_distractors[-3:]

    # Exact same concise-answer prompt template as A2 so full-FT preserves Yes/No adherence!
    q_text = f"\n\nQuestion: {question}\nShort exact answer only."
    suffix_text = q_text + ASSISTANT_PREFIX + answer + IM_END
    suffix_ids = tok.encode(suffix_text, add_special_tokens=False)

    def _fmt_para(p: dict[str, Any]) -> str:
        t = p["title"].strip()
        return f"{t}\n{p['body']}\n\n" if t else f"{p['body']}\n\n"

    tail_3_text = "".join(_fmt_para(p) for p in tail_3_distractors)
    tail_3_toks = len(tok.encode(tail_3_text, add_special_tokens=False))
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

    first_para_preview = _fmt_para(front_pool[0]).lstrip(" \t\r\n") if front_pool else "Passage"
    op_idx, op_str, jit_str, shift = pick_opener_and_jitter(
        tok, first_para_preview, rng, opener_idx=opener_idx, target_shift=jitter_shift
    )
    header = "<|im_start|>user\n" + op_str + jit_str

    budget_front_toks = SEQ_LEN - len(suffix_ids) - tail_3_toks - 128
    support_set = [p for p in front_pool if p["is_support"]]
    nonsup_list = [p for p in front_pool if not p["is_support"]]
    acc_toks = sum(len(tok.encode(_fmt_para(p), add_special_tokens=False)) for p in support_set)
    kept_nonsup: list[dict[str, Any]] = []
    for p in nonsup_list:
        pt = len(tok.encode(_fmt_para(p), add_special_tokens=False))
        if acc_toks + pt <= budget_front_toks:
            kept_nonsup.append(p)
            acc_toks += pt
        elif acc_toks < budget_front_toks - 80:
            continue
        else:
            break

    filler_para = next((p for p in nonsup_list if p not in kept_nonsup and len(p["body"]) >= 400), None)
    if filler_para is None:
        while True:
            h, dt, db = distractor_pool[rng.randrange(n_pool)]
            if h not in existing_hashes and len(db) >= 400:
                existing_hashes.add(h)
                filler_para = {
                    "orig_idx": -1,
                    "title": _sanitize_haystack_text(dt).strip(),
                    "body": re.sub(r"\n{2,}", "\n", _sanitize_haystack_text(db).strip()),
                    "is_support": False,
                }
                break

    assembled_front = support_set + kept_nonsup
    rng.shuffle(assembled_front)

    front_parts: list[str] = [header]
    cursor = len(header)
    sup_ps, sup_pe = -1, -1
    for p in assembled_front:
        ps = cursor
        t = p["title"].strip()
        if t:
            front_parts.append(t + "\n")
            cursor += len(t) + 1
        front_parts.append(p["body"])
        cursor += len(p["body"])
        pe = cursor
        front_parts.append("\n\n")
        cursor += 2
        if p["is_support"]:
            sup_ps, sup_pe = ps, pe
    assert sup_ps >= 0 and sup_pe > sup_ps

    front_text = "".join(front_parts)
    filler_chunks = [_fmt_para(filler_para)]
    front_toks = len(tok.encode(front_text, add_special_tokens=False))
    need_toks = SEQ_LEN - front_toks - tail_3_toks - len(suffix_ids)
    while len(tok.encode("".join(filler_chunks), add_special_tokens=False)) < need_toks + 128:
        h, dt, db = distractor_pool[rng.randrange(n_pool)]
        if h in existing_hashes:
            continue
        existing_hashes.add(h)
        filler_chunks.append(
            _fmt_para({"title": _sanitize_haystack_text(dt).strip(), "body": re.sub(r"\n{2,}", "\n", _sanitize_haystack_text(db).strip())})
        )
    filler_text = "".join(filler_chunks)

    full_text, full_ids = trim_text_to_exact_tokens(
        tok,
        front_text,
        filler_text,
        "\n\n" + tail_3_text + suffix_text,
        target_tokens=SEQ_LEN,
    )
    assert len(full_ids) == SEQ_LEN and tok.decode(full_ids, skip_special_tokens=False) == full_text

    prompt_text = full_text[: len(full_text) - len(answer + IM_END)]
    prompt_ids = tok.encode(prompt_text, add_special_tokens=False)
    assert full_ids[: len(prompt_ids)] == prompt_ids
    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids) :]

    s_k = compute_s_k(len(prompt_ids), TAIL_WINDOW)
    max_legal_block = (s_k - W_LOCAL - 1) // R_BLOCK
    min_blk = (N_SINK + R_BLOCK - 1) // R_BLOCK  # = 1

    enc = tok(full_text, add_special_tokens=False, return_offsets_mapping=True)
    offsets = enc["offset_mapping"]
    assert enc["input_ids"] == full_ids
    pts, pte = char_span_to_token_span(offsets, sup_ps, sup_pe)
    assert pte <= s_k - W_LOCAL, f"{row_id}: BoolQ passage token {pte} falls inside local/tail window (s_k={s_k})"

    bs_blk = max(min_blk, pts // R_BLOCK)
    be_blk = min(max_legal_block, max(pts, pte - 1) // R_BLOCK)
    gold_para_blocks = list(range(bs_blk, be_blk + 1))
    assert gold_para_blocks, f"{row_id}: empty gold_para_blocks"
    gold_blocks = gold_para_blocks[:MAX_GOLD_BLOCKS]

    return {
        "row_id": row_id,
        "bucket": "A4",
        "bucket_name": "boolq_yesno_cleanroom",
        "boolq_idx": int(boolq_idx),
        "boolq_title": title,
        "is_forked": False,
        "seq_len": SEQ_LEN,
        "prompt_len": len(prompt_ids),
        "s_k": s_k,
        "hops": 1,
        "question": question,
        "answer": answer,
        "answer_aliases": [],
        "last_3_paragraphs_pure_distractors": True,
        "num_tail_pure_distractors": len(tail_3_distractors),
        "opener_id": op_idx,
        "opener_str": op_str,
        "jitter_str": jit_str,
        "jitter_shift": shift,
        "input_ids": full_ids,
        "labels": labels,
        "gold_answer_token_spans": [[pts, pte]],
        "gold_microblocks": gold_blocks,
        "gold_hop_microblocks": [gold_blocks],
        "gold_para_microblocks": gold_para_blocks,
        "hop_answers": [answer],
    }


def _enrich_v1_musique_800_eval(
    v1_mus800_path: Path,
    tok: PreTrainedTokenizerBase,
) -> tuple[list[dict[str, Any]], int]:
    """Keep v1 `musique_16k_800` prompts/answers/ids/labels/spans 100% bit-identical; add `gold_para_microblocks` & C=327 `cluster_id`."""
    from scripts.eval_p20_pilot import compute_musique_cluster_ids

    rows = [json.loads(ln) for ln in v1_mus800_path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 800, f"Expected 800 rows in {v1_mus800_path}, got {len(rows)}"

    # Load raw MuSiQue dev to cross-verify supporting paragraph title coverage
    dev_by_id: dict[str, dict[str, Any]] = {}
    with MUSIQUE_DEV_PATH.open("r", encoding="utf-8") as f:
        for ln in f:
            o = json.loads(ln)
            dev_by_id[o["id"]] = o

    cluster_map = compute_musique_cluster_ids(rows, tok)
    n_clusters = len(set(cluster_map.values()))
    assert n_clusters == 327, f"Expected exact C=327 connected-component clusters on musique_16k_800, got {n_clusters}"

    min_blk = (N_SINK + R_BLOCK - 1) // R_BLOCK  # = 1
    out: list[dict[str, Any]] = []
    for idx, r in enumerate(rows):
        ids = r["input_ids"]
        s_k = int(r["s_k"])
        max_legal_block = (s_k - W_LOCAL - 1) // R_BLOCK
        text = tok.decode(ids, skip_special_tokens=False)
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        assert enc["input_ids"] == ids, f"musique_16k_800[{idx}]: re-tokenize mismatch"
        offsets = enc["offset_mapping"]

        header = "<|im_start|>user\n" + r["opener_str"] + r["jitter_str"]
        header_end = len(header)
        assert text.startswith(header), f"musique_16k_800[{idx}]: header mismatch"

        para_blocks: set[int] = {int(b) for b in r["gold_microblocks"]}
        for sp in r["gold_answer_token_spans"]:
            ts, te = int(sp[0]), int(sp[1])
            cs = offsets[ts][0]
            ce = offsets[te - 1][1]
            ps = text.rfind("\n\n", header_end, cs)
            ps = (ps + 2) if ps != -1 else header_end
            pe = text.find("\n\n", ce)
            assert pe != -1, f"musique_16k_800[{idx}]: missing paragraph boundary"
            pts, pte = char_span_to_token_span(offsets, ps, pe)
            bs_blk = max(min_blk, pts // R_BLOCK)
            be_blk = min(max_legal_block, max(pts, pte - 1) // R_BLOCK)
            if bs_blk <= be_blk:
                para_blocks.update(range(bs_blk, be_blk + 1))

        gold_para_blocks = sorted(para_blocks)
        assert all(min_blk <= b <= max_legal_block for b in gold_para_blocks)
        assert set(r["gold_microblocks"]).issubset(para_blocks)

        # Cross-verify raw supporting paragraph titles appear inside decoded gold_para_microblocks
        dev_raw = dev_by_id.get(r["musique_dev_id"])
        if dev_raw is not None:
            sl_toks = [t for b in gold_para_blocks for t in ids[b * R_BLOCK : (b + 1) * R_BLOCK]]
            dec_para = _norm_ans_str(tok.decode(sl_toks, skip_special_tokens=False))
            pmap = {int(p["idx"]): p for p in dev_raw["paragraphs"]}
            for st in dev_raw["question_decomposition"]:
                sp_title = _norm_ans_str(pmap[int(st["paragraph_support_idx"])].get("title", ""))
                if sp_title:
                    assert sp_title in dec_para, (
                        f"musique_16k_800[{idx}] ({r['musique_dev_id']}): title {sp_title!r} missing from gold_para_microblocks"
                    )

        enriched = dict(r)
        enriched["gold_para_microblocks"] = gold_para_blocks
        enriched["cluster_id"] = cluster_map[r["row_id"]]
        out.append(enriched)
    return out, n_clusters


def _build_complete_eval_cleanroom(
    tok: PreTrainedTokenizerBase,
    *,
    eval_jsonl_paths: Sequence[Path],
    pg19_val_docs: Sequence[dict[str, Any]],
    extra_docs: Sequence[dict[str, Any]] = (),
    include_pg19: bool = True,
    include_lbv2: bool = True,
) -> tuple[FastShingleIndex, set[str], ShortQuestionGuard, set[str], dict[str, int]]:
    """Build 100% complete cleanroom index across ALL active + Phase-1 evals (incl. PG19 val/test & LongBench v2)."""
    sh = FastShingleIndex()
    para_hashes: set[str] = set()
    q_guard = ShortQuestionGuard(jaccard_thresh=0.75)
    eval_titles: set[str] = set()
    counts: dict[str, int] = {
        "eval_jsonl_files": 0,
        "musique_dev_rows": 0,
        "lbv1_rows": 0,
        "lbv2_rows": 0,
        "pg19_val_books": 0,
        "pg19_test_books": 0,
        "extra_docs": 0,
    }

    def _add_title(t: str) -> None:
        nt = _norm_question_str(t)
        if len(nt) >= 3:
            eval_titles.add(nt)

    for ef in eval_jsonl_paths:
        if not ef.exists():
            continue
        counts["eval_jsonl_files"] += 1
        with ef.open("r", encoding="utf-8") as f:
            for ln in f:
                r = json.loads(ln)
                if r.get("question"):
                    q_guard.add(str(r["question"]))
                if "input_ids" in r:
                    sh.add_text(_strip_chatml_tags(tok.decode(r["input_ids"], skip_special_tokens=False)))
                elif "prompt" in r:
                    sh.add_text(str(r["prompt"]))
                elif "question" in r:
                    sh.add_text(str(r["question"]))

    with MUSIQUE_DEV_PATH.open("r", encoding="utf-8") as f:
        for ln in f:
            counts["musique_dev_rows"] += 1
            o = json.loads(ln)
            q_guard.add(o["question"])
            sh.add_text(o["question"])
            for p in o["paragraphs"]:
                b = p.get("paragraph_text", "")
                t = p.get("title", "")
                para_hashes.add(norm_para_hash(b))
                sh.add_text(b)
                if t:
                    _add_title(t)
                    sh.add_text(t + " " + b)

    for fn in ("musique.jsonl", "hotpotqa.jsonl", "2wikimqa.jsonl"):
        fp = LONGBENCH_V1_DATA_DIR / fn
        if not fp.exists():
            continue
        with fp.open("r", encoding="utf-8") as f:
            for ln in f:
                counts["lbv1_rows"] += 1
                o = json.loads(ln)
                q = o.get("input", "")
                ctx = o.get("context", "")
                q_guard.add(q)
                sh.add_text(q)
                sh.add_text(ctx)
                for chunk in ctx.split("\n"):
                    cs = chunk.strip()
                    if len(cs) >= 40:
                        para_hashes.add(norm_para_hash(cs))
                for blk in ctx.split("\n\n"):
                    bs = blk.strip()
                    if len(bs) >= 30:
                        para_hashes.add(norm_para_hash(bs))
                    lines_b = [x.strip() for x in bs.splitlines() if x.strip()]
                    if lines_b:
                        first_line = re.sub(r"^Passage\s+\d+:\s*", "", lines_b[0]).strip()
                        if 3 <= len(first_line) <= 100:
                            _add_title(first_line)

    if include_lbv2 and LONGBENCH_V2_PATH.exists():
        lb2 = json.loads(LONGBENCH_V2_PATH.read_text(encoding="utf-8"))
        counts["lbv2_rows"] = len(lb2)
        for item in lb2:
            q = str(item.get("question", ""))
            ctx = str(item.get("context", ""))
            q_guard.add(q)
            sh.add_text(q)
            sh.add_text(ctx)
            for blk in ctx.split("\n\n"):
                bs = blk.strip()
                if len(bs) >= 30:
                    para_hashes.add(norm_para_hash(bs))

    if include_pg19:
        for d in pg19_val_docs:
            counts["pg19_val_books"] += 1
            sh.add_text(d["text"])
        if PG19_TEST_PARQUET.exists():
            tbl_pg = pq.read_table(PG19_TEST_PARQUET, columns=["text"])
            for i in range(len(tbl_pg)):
                t_pg = tbl_pg["text"][i].as_py()
                if isinstance(t_pg, str):
                    counts["pg19_test_books"] += 1
                    sh.add_text(t_pg)

    for d in extra_docs:
        counts["extra_docs"] += 1
        sh.add_text(d["text"])

    counts["unique_13word_shingles"] = sh.finalize()
    counts["eval_para_hashes"] = len(para_hashes)
    counts["eval_exact_questions"] = len(q_guard.exact_qs)
    counts["eval_titles"] = len(eval_titles)
    return sh, para_hashes, q_guard, eval_titles, counts


# ==============================================================================
# Multiprocessing Workers
# ==============================================================================

_MP_SHARED: dict[str, Any] = {}
_MP_TOK: PreTrainedTokenizerBase | None = None


def _mp_worker_init() -> None:
    global _MP_TOK
    _MP_TOK = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)


def _worker_a2_train(arg: tuple[int, dict[str, Any], int]) -> dict[str, Any]:
    idx, item, rseed = arg
    assert _MP_TOK is not None
    eval_sh_all: FastShingleIndex | None = _MP_SHARED.get("eval_sh_all")
    for attempt in range(16):
        row = _build_musique_16k_row(
            row_id=f"A2_{idx:04d}",
            bucket="A2",
            tok=_MP_TOK,
            question=item["question"],
            answer=item["answer"],
            orig_paragraphs=item["orig_paragraphs"],
            hop_info=item["hop_info"],
            distractor_pool=_MP_SHARED["clean_dist_pool"],
            opener_idx=idx % len(NATURAL_OPENERS),
            jitter_shift=idx % 4,
            rng=random.Random(rseed + attempt * 99991),
            answer_aliases=item.get("answer_aliases", []),
        )
        if eval_sh_all is None or eval_sh_all.count_overlaps(
            _strip_chatml_tags(_MP_TOK.decode(row["input_ids"], skip_special_tokens=False))
        ) == 0:
            row["bucket_name"] = "musique_natural_cleanroom"
            row["musique_train_id"] = item["id"]
            return row
    raise RuntimeError(f"A2_{idx:04d} ({item['id']}): could not eliminate cross-paragraph 13-word overlap in 16 attempts")


def _worker_mus_dev_eval(arg: tuple[int, dict[str, Any], int]) -> dict[str, Any]:
    idx, item, rseed = arg
    assert _MP_TOK is not None
    sup_indices = {int(h["paragraph_support_idx"]) for h in item["question_decomposition"]}
    orig_paras = []
    idx_map = {}
    for new_i, p in enumerate(item["paragraphs"]):
        orig_i = int(p["idx"])
        idx_map[orig_i] = new_i
        orig_paras.append((p.get("title", ""), p.get("paragraph_text", ""), orig_i in sup_indices))
    hop_info = [
        {"support_orig_idx": idx_map[int(h["paragraph_support_idx"])], "answer": h["answer"]}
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
        rng=random.Random(rseed),
        answer_aliases=item.get("answer_aliases", []),
    )
    row["musique_dev_id"] = item["id"]
    row["cluster_id"] = item["id"]
    return row


def _worker_a3_train(arg: tuple[int, int, int]) -> dict[str, Any]:
    idx, hops, rseed = arg
    assert _MP_TOK is not None
    return build_a3_code_v2_row(
        idx,
        _MP_TOK,
        _MP_SHARED["train_entities"],
        _MP_SHARED["gh_train_clean_pool"],
        hops,
        random.Random(rseed),
        is_eval=False,
        haystack_source_label="ghrepos_train_clean",
        forbidden_sh=_MP_SHARED.get("eval_sh_all"),
    )


def _worker_code_eval(arg: tuple[int, int, int]) -> dict[str, Any]:
    idx, hops, rseed = arg
    assert _MP_TOK is not None
    return build_a3_code_v2_row(
        idx,
        _MP_TOK,
        _MP_SHARED["eval_entities"],
        _MP_SHARED["gh_val_clean_pool"],
        hops,
        random.Random(rseed),
        is_eval=True,
        haystack_source_label="ghrepos_val_clean",
        forbidden_sh=_MP_SHARED.get("p20_keep_sh"),
    )


def _worker_a4_extra(arg: tuple[int, str, int]) -> dict[str, Any]:
    idx, variant, rseed = arg
    assert _MP_TOK is not None
    return build_a4_singlehop_row(
        idx,
        _MP_TOK,
        _MP_SHARED["train_entities"],
        _MP_SHARED["pg19_train_pool"],
        _MP_SHARED["gh_train_clean_pool"],
        variant,
        random.Random(rseed),
    )


def _worker_boolq_a4(arg: tuple[int, dict[str, Any], int]) -> dict[str, Any]:
    idx, item, rseed = arg
    assert _MP_TOK is not None
    eval_sh_all: FastShingleIndex | None = _MP_SHARED.get("eval_sh_all")
    for attempt in range(16):
        row = _build_boolq_16k_row(
            row_id=f"A4_BOOLQ_{idx:04d}",
            tok=_MP_TOK,
            question=item["question"],
            answer=item["answer"],
            title=item["title"],
            body=item["body"],
            boolq_idx=item["idx"],
            distractor_pool=_MP_SHARED["clean_dist_pool"],
            opener_idx=(idx // 2) % len(NATURAL_OPENERS),
            jitter_shift=(idx // 2) % 4,
            rng=random.Random(rseed + attempt * 99991),
        )
        if eval_sh_all is None or eval_sh_all.count_overlaps(
            _strip_chatml_tags(_MP_TOK.decode(row["input_ids"], skip_special_tokens=False))
        ) == 0:
            return row
    raise RuntimeError(f"A4_BOOLQ_{idx:04d} (idx={item['idx']}): could not eliminate cross-paragraph 13-word overlap in 16 attempts")


def _worker_verify_train_row(line: str) -> dict[str, Any]:
    """Parallel CPU worker: verify one row from `train.jsonl` from disk."""
    assert _MP_TOK is not None
    tok = _MP_TOK
    im_end_id = _MP_SHARED["im_end_id"]
    think_close_ids = _MP_SHARED["think_close_ids"]
    all_eval_sh: FastShingleIndex = _MP_SHARED["all_eval_sh"]
    eval_q_guard: ShortQuestionGuard | None = _MP_SHARED.get("eval_q_guard")
    strict_v2: bool = bool(_MP_SHARED.get("strict_v2", False))

    r = json.loads(line)
    b = r["bucket"]
    bname = r.get("bucket_name", "")
    ids = r["input_ids"]
    labels = r["labels"]
    assert len(ids) == len(labels)
    if b != "R2":
        assert len(ids) == SEQ_LEN
    else:
        assert 16 <= len(ids) <= SEQ_LEN
    txt = tok.decode(ids, skip_special_tokens=False)
    assert tok.encode(txt, add_special_tokens=False) == ids
    overlaps = all_eval_sh.count_overlaps(_strip_chatml_tags(txt))
    q_overlap = 0
    if eval_q_guard is not None and b in ("A2", "A4") and r.get("question"):
        if eval_q_guard.has_overlap(str(r["question"])):
            q_overlap = 1

    mb_verified = 0
    code_ok = 1
    if b in ("A2", "A3", "A4"):
        sup_ids = [t for t, l in zip(ids, labels) if l != -100]
        assert sup_ids and sup_ids[-1] == im_end_id
        sup_txt = tok.decode(sup_ids, skip_special_tokens=False)
        assert "Answer:" not in sup_txt and "Evidence:" not in sup_txt
        first_sup = next(i for i, l in enumerate(labels) if l != -100)
        assert ids[first_sup - len(think_close_ids) : first_sup] == think_close_ids
        assert all(l == -100 for l in labels[:first_sup])

        assert 1 <= len(r["gold_microblocks"]) <= MAX_GOLD_BLOCKS
        max_b = (r["s_k"] - W_LOCAL - 1) // R_BLOCK
        assert all(1 <= blk <= max_b for blk in r["gold_microblocks"])
        assert len(r["gold_hop_microblocks"]) == r["hops"]

        if bname == "boolq_yesno_cleanroom":
            assert r["answer"] in ("Yes", "No") and r["hops"] == 1
            assert r.get("last_3_paragraphs_pure_distractors") is True
            gp = r.get("gold_para_microblocks", [])
            assert gp and all(1 <= blk <= max_b for blk in gp)
            assert set(r["gold_microblocks"]).issubset(set(gp))
            sl_p = [t for blk in sorted(gp) for t in ids[blk * R_BLOCK : (blk + 1) * R_BLOCK]]
            dec_p = _norm_ans_str(tok.decode(sl_p, skip_special_tokens=False))
            if r.get("boolq_title"):
                assert _norm_ans_str(r["boolq_title"]) in dec_p
            mb_verified += 1
        else:
            for h_idx, (blks, h_ans) in enumerate(zip(r["gold_hop_microblocks"], r["hop_answers"])):
                assert blks and all(1 <= blk <= max_b for blk in blks)
                sl = [t for blk in sorted(blks) for t in ids[blk * R_BLOCK : (blk + 1) * R_BLOCK]]
                dec_sl = _norm_ans_str(tok.decode(sl, skip_special_tokens=False))
                assert _norm_ans_str(h_ans) in dec_sl
                if b == "A3" and strict_v2:
                    lhs_key = r["chain_entities"][h_idx]
                    assert _norm_ans_str(lhs_key) in dec_sl, f"{r['row_id']} hop {h_idx}: missing LHS key {lhs_key!r}"
                mb_verified += 1

        if b == "A2":
            assert r.get("last_3_paragraphs_pure_distractors") is True
            if strict_v2 or "gold_para_microblocks" in r:
                gp = r.get("gold_para_microblocks", [])
                assert gp and all(1 <= blk <= max_b for blk in gp)
                assert set(r["gold_microblocks"]).issubset(set(gp))
                assert len(gp) >= len(r["gold_microblocks"])
        elif b == "A3":
            prompt_txt = tok.decode(ids[: r["prompt_len"]], skip_special_tokens=False)
            ca = audit_code_multihop_text(prompt_txt, r["code_style"], r["chain_entities"][0], r["hops"], r["answer"])
            assert not ca["has_forbidden_comment"] and ca["dup_keys"] == 0 and ca["gold_valid"]
            assert ca["competing_multihop_chains"] == 24 and ca["competing_same_hop_chains"] >= 8
            assert ca["sibling_isomorphic"] is True and ca["aux_leaf_cand_count"] >= 50
            assert ca["query_blind_aux_leaf_unique"] is False
            if strict_v2 or "gold_para_microblocks" in r:
                gp = r.get("gold_para_microblocks", [])
                assert gp and all(1 <= blk <= max_b for blk in gp)
                assert set(r["gold_microblocks"]).issubset(set(gp))
            code_ok = 1
    elif b == "R1":
        assert "Answer:" not in txt and "Evidence:" not in txt
    elif b == "R2":
        sup_ids = [t for t, l in zip(ids, labels) if l != -100]
        assert sup_ids and sup_ids[-1] == im_end_id

    return {
        "bucket": b,
        "bucket_name": bname,
        "hops": int(r.get("hops", 0)),
        "answer": str(r.get("answer", "")) if b in ("A2", "A4") else "",
        "overlaps": overlaps,
        "q_overlap": q_overlap,
        "mb_verified": mb_verified,
        "code_ok": code_ok,
    }


# ==============================================================================
# Main Orchestrator
# ==============================================================================


def _load_clean_gh_val_pool(
    p20_keep_sh: FastShingleIndex,
    other_eval_sh: FastShingleIndex,
    chunk_chars: int = 30_000,
    pack_per_doc: int = 3,
) -> tuple[CleanHaystackPool, int]:
    """Extract clean held-out `GHREPOS val` slices (`0` overlap with `p20` kept rows & other evals)."""
    clean_slices: list[tuple[str, str]] = []
    for p in sorted(GHREPOS_POOL_CHUNKS_DIR.glob("chunk_*.jsonl")):
        with p.open("r", encoding="utf-8") as f:
            for ln in f:
                if '"split": "val"' not in ln and '"split":"val"' not in ln:
                    continue
                o = json.loads(ln)
                if o.get("split") != "val":
                    continue
                txt = _sanitize_haystack_text(o.get("text", ""))
                if len(txt) < chunk_chars:
                    continue
                did = o["source_document_id"]
                for pos in range(0, len(txt) - chunk_chars + 1, chunk_chars):
                    sub = txt[pos : pos + chunk_chars]
                    if not p20_keep_sh.has_overlap(sub) and not other_eval_sh.has_overlap(sub):
                        clean_slices.append((f"{did}@c{pos}", sub))

    assert len(clean_slices) >= pack_per_doc * 20, f"Too few clean gh_val slices: {len(clean_slices)}"
    packed: list[dict[str, Any]] = []
    for i in range(0, len(clean_slices) - pack_per_doc + 1, pack_per_doc):
        grp = clean_slices[i : i + pack_per_doc]
        joined = "\n\n".join(s for _, s in grp)
        if not p20_keep_sh.has_overlap(joined) and not other_eval_sh.has_overlap(joined):
            packed.append({"doc_id": f"gh_val_clean_{i // pack_per_doc:03d}:{grp[0][0]}", "text": joined})
    assert len(packed) >= 20, f"Too few packed clean gh_val docs: {len(packed)}"
    return CleanHaystackPool(packed, "ghrepos_val_clean"), len(clean_slices)


def build_m2_natural_16k_dataset(
    out_dir: Path,
    vocab_path: Path,
    cleanroom_path: Path,
    haystack_cache_path: Path,
    p20_dir: Path,
    m2_dir: Path,
    seed: int = 202620,
    num_workers: int = 16,
    command_str: str = "",
    v2: bool = False,
    v1_musique_eval_path: Path | None = None,
    boolq_a4_count: int | None = None,
    max_final_para_repeat: int | None = None,
    max_final_ans_repeat: int | None = None,
) -> dict[str, Any]:
    """Build and independently verify `data/m2_natural_16k/` (v1) or `data/m2_natural_16k_v2/` (v2) end-to-end (CPU-only)."""
    t0 = time.monotonic()
    if v2:
        assert out_dir.resolve() != DEFAULT_OUT_DIR.resolve(), (
            f"SAFETY GUARD: v2 build must NOT overwrite existing v1 directory {DEFAULT_OUT_DIR}"
        )
        if v1_musique_eval_path is None:
            v1_musique_eval_path = DEFAULT_OUT_DIR / "eval/musique_16k_800.jsonl"
        if boolq_a4_count is None:
            boolq_a4_count = 80
        if max_final_para_repeat is None:
            max_final_para_repeat = 3
        if max_final_ans_repeat is None:
            max_final_ans_repeat = 3
    else:
        if boolq_a4_count is None:
            boolq_a4_count = 0
        if max_final_para_repeat is None:
            max_final_para_repeat = 0
        if max_final_ans_repeat is None:
            max_final_ans_repeat = 0
    assert boolq_a4_count >= 0 and boolq_a4_count % 2 == 0 and boolq_a4_count <= 400

    out_dir.mkdir(parents=True, exist_ok=True)
    eval_dir = out_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)

    assert vocab_path.exists() and cleanroom_path.exists() and haystack_cache_path.exists()
    assert (p20_dir / "train.jsonl").exists()
    assert (p20_dir / "eval/musique_16k_256.jsonl").exists()
    assert (m2_dir / "eval/guardrails_full_ifeval541.jsonl").exists()
    if v1_musique_eval_path is not None:
        assert v1_musique_eval_path.exists(), f"Missing v1 musique_16k_800 eval: {v1_musique_eval_path}"
    if boolq_a4_count > 0:
        assert BOOLQ_TRAIN_PARQUET.exists(), f"Missing BoolQ train parquet: {BOOLQ_TRAIN_PARQUET}"

    # 1. Copy vocab_contract.json & guardrails_full_ifeval541.jsonl
    shutil.copy2(vocab_path, out_dir / "vocab_contract.json")
    shutil.copy2(m2_dir / "eval/guardrails_full_ifeval541.jsonl", eval_dir / "guardrails_full_ifeval541.jsonl")

    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    train_entities: list[str] = vocab["train_entities"]
    eval_entities: list[str] = vocab["eval_entities"]
    hc = json.loads(haystack_cache_path.read_text(encoding="utf-8"))
    pg19_train_pool = CleanHaystackPool(hc["pg19_train"], "pg19_train")

    tok_main = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    im_end_id = tok_main.encode(IM_END, add_special_tokens=False)[0]
    think_close_ids = tok_main.encode("<think>\n\n</think>\n\n", add_special_tokens=False)

    # 2. Load p20 bit-identical A4 (360 total; balanced 160+160=320 in v2 with 80 BoolQ) + R1 (150) + R2 (150)
    rng = random.Random(seed)
    p20_a4_by_var: dict[str, list[str]] = {"lookup_d4": [], "vt_k1": []}
    p20_a4_all_lines: list[str] = []
    p20_r1_lines: list[str] = []
    p20_r2_lines: list[str] = []
    p20_keep_sh = FastShingleIndex()
    with (p20_dir / "train.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            b = r["bucket"]
            if b == "A4":
                p20_a4_all_lines.append(line)
                p20_a4_by_var.setdefault(str(r.get("variant", "other")), []).append(line)
                p20_keep_sh.add_text(_strip_chatml_tags(tok_main.decode(r["input_ids"], skip_special_tokens=False)))
            elif b == "R1":
                p20_r1_lines.append(line)
                p20_keep_sh.add_text(_strip_chatml_tags(tok_main.decode(r["input_ids"], skip_special_tokens=False)))
            elif b == "R2":
                p20_r2_lines.append(line)
                p20_keep_sh.add_text(_strip_chatml_tags(tok_main.decode(r["input_ids"], skip_special_tokens=False)))
    assert len(p20_a4_all_lines) == 360 and len(p20_r1_lines) == 150 and len(p20_r2_lines) == 150
    p20_keep_sh.finalize()

    if boolq_a4_count > 0:
        keep_p20_a4 = 400 - boolq_a4_count
        assert keep_p20_a4 <= 360 and keep_p20_a4 % 2 == 0
        half = keep_p20_a4 // 2
        l_d4 = list(p20_a4_by_var["lookup_d4"])
        l_vt = list(p20_a4_by_var["vt_k1"])
        rng.shuffle(l_d4)
        rng.shuffle(l_vt)
        p20_a4_lines = l_d4[:half] + l_vt[:half]
        n_extra_synth_a4 = 0
    else:
        p20_a4_lines = list(p20_a4_all_lines)
        n_extra_synth_a4 = 40
    print(
        f"[Natural] Loaded p20 kept rows ({len(p20_a4_lines)} A4 + 150 R1 + 150 R2; boolq_a4={boolq_a4_count}) "
        f"in {time.monotonic()-t0:.1f}s",
        flush=True,
    )

    # 3. Build Eval LongBench v1 OOD files (2wikimqa_200 & hotpotqa_200)
    t_lb = time.monotonic()
    lb_2wiki_rows = build_longbench_eval_rows(LONGBENCH_V1_DATA_DIR / "2wikimqa.jsonl", "2wikimqa", tok_main)
    lb_hotpot_rows = build_longbench_eval_rows(LONGBENCH_V1_DATA_DIR / "hotpotqa.jsonl", "hotpotqa", tok_main)
    lb_2wiki_path = eval_dir / "longbench_2wikimqa_16k_200.jsonl"
    lb_hotpot_path = eval_dir / "longbench_hotpotqa_16k_200.jsonl"
    with lb_2wiki_path.open("w", encoding="utf-8") as f:
        for r in lb_2wiki_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with lb_hotpot_path.open("w", encoding="utf-8") as f:
        for r in lb_hotpot_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(
        f"[Natural] Built LBv1 evals in {time.monotonic()-t_lb:.1f}s: "
        f"2wikimqa trunc={sum(r['truncated'] for r in lb_2wiki_rows)}/200, "
        f"hotpotqa trunc={sum(r['truncated'] for r in lb_hotpot_rows)}/200",
        flush=True,
    )

    # 4. Build or enrich Eval MuSiQue-16K-800
    t_mdev = time.monotonic()
    p20_mus256_lines = (p20_dir / "eval/musique_16k_256.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(p20_mus256_lines) == 256
    mus800_path = eval_dir / "musique_16k_800.jsonl"
    mus800_n_clusters = 800
    extra_dev_items: list[dict[str, Any]] = []
    dev_dist_pool: list[tuple[str, str, str]] = []

    if v1_musique_eval_path is not None:
        mus800_enriched, mus800_n_clusters = _enrich_v1_musique_800_eval(v1_musique_eval_path, tok_main)
        with mus800_path.open("w", encoding="utf-8") as f:
            for r in mus800_enriched:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        del mus800_enriched
        print(
            f"[Natural] Enriched v1 musique_16k_800 (100% prompt/answer bit-identical + gold_para_microblocks + "
            f"C={mus800_n_clusters} clusters) in {time.monotonic()-t_mdev:.1f}s",
            flush=True,
        )
    else:
        p20_mus256_objs = [json.loads(ln) for ln in p20_mus256_lines]
        used_dev_ids = {o["musique_dev_id"] for o in p20_mus256_objs}
        used_dev_hops = Counter(int(o["hops"]) for o in p20_mus256_objs)
        assert dict(used_dev_hops) == {2: 133, 3: 73, 4: 50}

        seen_dev_h: set[str] = set()
        rem_dev_by_hop: dict[int, list[dict[str, Any]]] = {2: [], 3: [], 4: []}
        with MUSIQUE_DEV_PATH.open("r", encoding="utf-8") as f:
            for line in f:
                o = json.loads(line)
                for p in o["paragraphs"]:
                    body = p.get("paragraph_text", "")
                    if len(body) < 40:
                        continue
                    h = norm_para_hash(body)
                    if h not in seen_dev_h:
                        seen_dev_h.add(h)
                        dev_dist_pool.append((h, p.get("title", ""), body))
                if o["id"] in used_dev_ids:
                    continue
                qd = o.get("question_decomposition", [])
                k = len(qd)
                if k not in (2, 3, 4):
                    continue
                pmap = {int(p["idx"]): p for p in o["paragraphs"]}
                ok = True
                for step in qd:
                    p = pmap.get(int(step["paragraph_support_idx"]))
                    if p is None:
                        ok = False
                        break
                    try:
                        find_answer_char_span_in_body(
                            _sanitize_haystack_text(p.get("paragraph_text", "")),
                            unicodedata.normalize("NFC", step["answer"]),
                        )
                    except ValueError:
                        ok = False
                        break
                if ok:
                    rem_dev_by_hop[k].append(o)

        add_targets = {2: 281, 3: 178, 4: 85}
        for k, need in add_targets.items():
            cands = list(rem_dev_by_hop[k])
            assert len(cands) >= need, f"Not enough remaining valid dev items for k={k}: {len(cands)} < {need}"
            rng.shuffle(cands)
            extra_dev_items.extend(cands[:need])
        rng.shuffle(extra_dev_items)
        assert len(extra_dev_items) == 544

    # 5. Build complete pre-code cleanroom index (MuSiQue dev + LBv1 + LBv2 + PG19 val/test + guardrails + vt_*)
    t_sh = time.monotonic()
    pre_eval_files = [
        lb_2wiki_path,
        lb_hotpot_path,
        eval_dir / "guardrails_full_ifeval541.jsonl",
        p20_dir / "eval/vt_final_800.jsonl",
        m2_dir / "eval/vt_v2_id_400.jsonl",
        m2_dir / "eval/vt_v2_ood_400.jsonl",
    ]
    if mus800_path.exists():
        pre_eval_files.insert(0, mus800_path)
    eval_sh, eval_para_hashes, _, _, _ = _build_complete_eval_cleanroom(
        tok_main,
        eval_jsonl_paths=pre_eval_files,
        pg19_val_docs=hc["pg19_val"],
        include_pg19=True,
        include_lbv2=True,
    )

    # Extract clean held-out GHREPOS val pool (0 overlap vs p20 kept rows & complete eval_sh)
    gh_val_clean_pool, n_gh_val_slices = _load_clean_gh_val_pool(p20_keep_sh, eval_sh)
    gh_val_sh = FastShingleIndex()
    for d in gh_val_clean_pool.docs:
        gh_val_sh.add_text(d["text"])
    gh_val_sh.finalize()
    gh_train_clean_docs = [d for d in hc["gh_train"] if not gh_val_sh.has_overlap(d["text"])]
    assert len(gh_train_clean_docs) >= 350, f"Too few clean gh_train docs: {len(gh_train_clean_docs)}"
    gh_train_clean_pool = CleanHaystackPool(gh_train_clean_docs, "ghrepos_train_clean")
    print(
        f"[Natural] Built gh_val_clean ({len(gh_val_clean_pool.docs)} packed docs from {n_gh_val_slices} slices) "
        f"& gh_train_clean ({len(gh_train_clean_docs)}/{len(hc['gh_train'])}) in {time.monotonic()-t_sh:.1f}s",
        flush=True,
    )

    # 6. Parallel build: optional 544 extra MuSiQue-16K dev rows (v1 only) + 200 code_multihop_16k_200 eval rows
    code_eval_hops = [2] * 60 + [3] * 80 + [4] * 60
    rng.shuffle(code_eval_hops)

    _MP_SHARED.clear()
    _MP_SHARED.update(
        {
            "dev_dist_pool": dev_dist_pool,
            "eval_entities": eval_entities,
            "gh_val_clean_pool": gh_val_clean_pool,
            "p20_keep_sh": p20_keep_sh,
        }
    )
    ctx_mp = mp.get_context("fork")
    with ctx_mp.Pool(processes=num_workers, initializer=_mp_worker_init) as pool:
        if v1_musique_eval_path is None:
            m_args = [(256 + i, item, seed * 100_000 + 10_000 + i) for i, item in enumerate(extra_dev_items)]
            extra_mus_rows = pool.map(_worker_mus_dev_eval, m_args, chunksize=8)
        else:
            extra_mus_rows = []
        c_args = [(i, h, seed * 100_000 + 20_000 + i) for i, h in enumerate(code_eval_hops)]
        code_eval_rows = pool.map(_worker_code_eval, c_args, chunksize=8)
    _MP_SHARED.clear()

    if v1_musique_eval_path is None:
        with mus800_path.open("w", encoding="utf-8") as f:
            for ln in p20_mus256_lines:
                f.write(ln + "\n")
            for r in extra_mus_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        del extra_mus_rows

    code_eval_path = eval_dir / "code_multihop_16k_200.jsonl"
    with code_eval_path.open("w", encoding="utf-8") as f:
        for r in code_eval_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    del code_eval_rows
    print(f"[Natural] Built code_multihop_16k_200 (full key+val spans) in {time.monotonic()-t_mdev:.1f}s", flush=True)

    # 7. Build 100% COMPLETE cleanroom eval index across ALL active + Phase-1 evals (incl. PG19 val/test + LongBench v2!)
    eval_files_to_check = [
        mus800_path,
        lb_2wiki_path,
        lb_hotpot_path,
        code_eval_path,
        eval_dir / "guardrails_full_ifeval541.jsonl",
        p20_dir / "eval/vt_final_800.jsonl",
        m2_dir / "eval/vt_v2_id_400.jsonl",
        m2_dir / "eval/vt_v2_ood_400.jsonl",
    ]
    all_eval_sh, eval_para_hashes, eval_q_guard, eval_titles, cleanroom_stats = _build_complete_eval_cleanroom(
        tok_main,
        eval_jsonl_paths=eval_files_to_check,
        pg19_val_docs=hc["pg19_val"],
        extra_docs=gh_val_clean_pool.docs,
        include_pg19=True,
        include_lbv2=True,
    )
    n_all_eval_sh = cleanroom_stats["unique_13word_shingles"]
    print(
        f"[Natural] Finalized COMPLETE cleanroom eval index: {n_all_eval_sh:,} 13-word shingles "
        f"(PG19 val={cleanroom_stats['pg19_val_books']}, PG19 test={cleanroom_stats['pg19_test_books']}, "
        f"LBv2={cleanroom_stats['lbv2_rows']}, exact_qs={cleanroom_stats['eval_exact_questions']:,})",
        flush=True,
    )

    # 8. Filter musique_ans_v1.0_train.jsonl & clean distractor pool (100% cleanroom + P1-9 diversity caps!)
    t_a2 = time.monotonic()
    cleanroom = json.loads(cleanroom_path.read_text(encoding="utf-8"))
    wanted_dist_hashes = {d["para_hash"] for d in cleanroom["clean_distractor_pool"]}
    clean_dist_pool: list[tuple[str, str, str]] = []
    seen_dh: set[str] = set()

    a2_all20: dict[int, list[dict[str, Any]]] = {2: [], 3: [], 4: []}
    a2_sup_only: dict[int, list[dict[str, Any]]] = {2: [], 3: [], 4: []}
    seen_train_qs: set[str] = set()
    with MUSIQUE_TRAIN_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            for p in o["paragraphs"]:
                body = p.get("paragraph_text", "")
                if len(body) >= 40:
                    h = norm_para_hash(body)
                    if h in wanted_dist_hashes and h not in seen_dh:
                        seen_dh.add(h)
                        if (
                            h not in eval_para_hashes
                            and not all_eval_sh.has_overlap(body)
                            and not (p.get("title") and all_eval_sh.has_overlap(p["title"] + " " + body))
                        ):
                            clean_dist_pool.append((h, p.get("title", ""), body))

            qd = o.get("question_decomposition", [])
            k = len(qd)
            if k not in (2, 3, 4):
                continue
            nq = _norm_question_str(o["question"])
            if not nq or eval_q_guard.has_overlap(o["question"]) or all_eval_sh.has_overlap(o["question"]):
                continue
            if nq in seen_train_qs:
                continue
            pmap = {int(p["idx"]): p for p in o["paragraphs"]}
            sup_idxs = {int(st["paragraph_support_idx"]) for st in qd}

            sup_ok = True
            for st in qd:
                p = pmap.get(int(st["paragraph_support_idx"]))
                if p is None:
                    sup_ok = False
                    break
                body = p.get("paragraph_text", "")
                if norm_para_hash(body) in eval_para_hashes or all_eval_sh.has_overlap(body):
                    sup_ok = False
                    break
                if p.get("title") and all_eval_sh.has_overlap(p["title"] + " " + body):
                    sup_ok = False
                    break
                try:
                    find_answer_char_span_in_body(
                        _sanitize_haystack_text(body),
                        unicodedata.normalize("NFC", st["answer"]),
                    )
                except ValueError:
                    sup_ok = False
                    break
            if not sup_ok:
                continue

            # Keep ONLY strictly clean paragraphs (always includes all supporting paragraphs!)
            clean_paras: list[tuple[str, str, bool]] = []
            idx_map: dict[int, int] = {}
            dropped_any = False
            for p in o["paragraphs"]:
                orig_i = int(p["idx"])
                is_sup = orig_i in sup_idxs
                body = p.get("paragraph_text", "")
                if not is_sup:
                    if norm_para_hash(body) in eval_para_hashes or all_eval_sh.has_overlap(body):
                        dropped_any = True
                        continue
                    if p.get("title") and all_eval_sh.has_overlap(p["title"] + " " + body):
                        dropped_any = True
                        continue
                idx_map[orig_i] = len(clean_paras)
                clean_paras.append((p.get("title", ""), body, is_sup))

            hop_info = [
                {"support_orig_idx": idx_map[int(st["paragraph_support_idx"])], "answer": st["answer"]}
                for st in qd
            ]
            final_sup_body = pmap[int(qd[-1]["paragraph_support_idx"])].get("paragraph_text", "")
            seen_train_qs.add(nq)
            rec = {
                "id": o["id"],
                "hops": k,
                "question": o["question"],
                "norm_question": nq,
                "answer": o["answer"],
                "norm_answer": _norm_ans_str(o["answer"]),
                "final_para_hash": norm_para_hash(final_sup_body),
                "answer_aliases": o.get("answer_aliases", []),
                "orig_paragraphs": clean_paras,
                "hop_info": hop_info,
            }
            if not dropped_any:
                a2_all20[k].append(rec)
            else:
                a2_sup_only[k].append(rec)

    a2_targets = {2: 460, 3: 520, 4: 220} if v2 else {2: 420, 3: 480, 4: 300}
    selected_a2_items: list[dict[str, Any]] = []
    final_para_counts: Counter[str] = Counter()
    final_ans_counts: Counter[str] = Counter()
    # Select scarcest hop bucket first (4 -> 3 -> 2) under strict global para & answer caps
    for k in (4, 3, 2):
        need = a2_targets[k]
        c_full = list(a2_all20[k])
        c_sub = list(a2_sup_only[k])
        rng.shuffle(c_full)
        rng.shuffle(c_sub)
        picked: list[dict[str, Any]] = []
        for cand in c_full + c_sub:
            if len(picked) >= need:
                break
            fph = cand["final_para_hash"]
            fan = cand["norm_answer"]
            if max_final_para_repeat > 0 and final_para_counts[fph] >= max_final_para_repeat:
                continue
            if max_final_ans_repeat > 0 and final_ans_counts[fan] >= max_final_ans_repeat:
                continue
            final_para_counts[fph] += 1
            final_ans_counts[fan] += 1
            picked.append(cand)
        assert len(picked) == need, (
            f"Insufficient clean MuSiQue train candidates for k={k}: {len(picked)} < {need} "
            f"(max_para={max_final_para_repeat}, max_ans={max_final_ans_repeat})"
        )
        selected_a2_items.extend(picked)
    rng.shuffle(selected_a2_items)
    assert len(selected_a2_items) == 1200 and len({x["id"] for x in selected_a2_items}) == 1200
    assert len({x["norm_question"] for x in selected_a2_items}) == 1200
    a2_diversity_stats = {
        "unique_questions": len({x["norm_question"] for x in selected_a2_items}),
        "unique_final_paras": len(final_para_counts),
        "max_final_para_repeat": max(final_para_counts.values()),
        "unique_final_answers": len(final_ans_counts),
        "max_final_ans_repeat": max(final_ans_counts.values()),
        "cap_final_para": max_final_para_repeat,
        "cap_final_ans": max_final_ans_repeat,
    }
    print(
        f"[Natural] Filtered MuSiQue train ({len(clean_dist_pool):,} clean distractors; "
        f"all20={ {k: len(v) for k, v in a2_all20.items()} }, sup_only={ {k: len(v) for k, v in a2_sup_only.items()} }; "
        f"diversity={a2_diversity_stats}) in {time.monotonic()-t_a2:.1f}s",
        flush=True,
    )

    # 8b. Cleanroom filter official BoolQ train (`aps/super_glue/boolq/train`) for balanced Yes/No in A4 (`P1-13`)
    selected_boolq_items: list[dict[str, Any]] = []
    if boolq_a4_count > 0:
        t_bq = time.monotonic()
        eval_q_corpus_padded = " || ".join(sorted(eval_q_guard.exact_qs))
        bq_tbl = pq.read_table(BOOLQ_TRAIN_PARQUET)
        bq_by_ans: dict[str, list[dict[str, Any]]] = {"Yes": [], "No": []}
        seen_bq_titles: set[str] = set()
        seen_bq_qs: set[str] = set()
        for row_i in range(bq_tbl.num_rows):
            raw_q = str(bq_tbl.column("question")[row_i].as_py())
            raw_p = str(bq_tbl.column("passage")[row_i].as_py())
            lbl = int(bq_tbl.column("label")[row_i].as_py())
            bq_idx = int(bq_tbl.column("idx")[row_i].as_py())
            title, body = _split_boolq_passage(raw_p)
            if not title or len(body) < 120 or len(body) > 2500:
                continue
            nt = _norm_question_str(title)
            if len(nt) < 3 or nt in seen_bq_titles or nt in eval_titles:
                continue
            # Strictly exclude any BoolQ title that appears as a standalone phrase in ANY eval question
            if f" {nt} " in f" {eval_q_corpus_padded} ":
                continue
            q_fmt = _format_boolq_question(raw_q)
            nq = _norm_question_str(q_fmt)
            if not nq or nq in seen_bq_qs or nq in seen_train_qs:
                continue
            if eval_q_guard.has_overlap(q_fmt) or all_eval_sh.has_overlap(q_fmt):
                continue
            if norm_para_hash(body) in eval_para_hashes or norm_para_hash(raw_p) in eval_para_hashes:
                continue
            if all_eval_sh.has_overlap(raw_p) or all_eval_sh.has_overlap(body) or all_eval_sh.has_overlap(title + " " + body):
                continue
            seen_bq_titles.add(nt)
            seen_bq_qs.add(nq)
            ans_str = "Yes" if lbl == 1 else "No"
            bq_by_ans[ans_str].append(
                {"idx": bq_idx, "question": q_fmt, "answer": ans_str, "title": title, "body": body}
            )
        need_each = boolq_a4_count // 2
        assert len(bq_by_ans["Yes"]) >= need_each and len(bq_by_ans["No"]) >= need_each, (
            f"Insufficient clean BoolQ candidates: Yes={len(bq_by_ans['Yes'])}, No={len(bq_by_ans['No'])}"
        )
        rng.shuffle(bq_by_ans["Yes"])
        rng.shuffle(bq_by_ans["No"])
        # Interleave Yes/No so (idx // 2) gives exact uniform opener_id & jitter_shift across both Yes and No!
        for j in range(need_each):
            selected_boolq_items.append(bq_by_ans["Yes"][j])
            selected_boolq_items.append(bq_by_ans["No"][j])
        print(
            f"[Natural] Selected {len(selected_boolq_items)} cleanroom BoolQ train Yes/No items "
            f"(pool Yes={len(bq_by_ans['Yes'])}, No={len(bq_by_ans['No'])}, 0 title/q/shingle overlap) "
            f"in {time.monotonic()-t_bq:.1f}s",
            flush=True,
        )

    # 9. Parallel build of A2 (1,200) + A3 (500) + extra A4 (40 synth in v1 OR 80 BoolQ Yes/No in v2)
    a3_train_hops = [2] * 150 + [3] * 200 + [4] * 150
    rng.shuffle(a3_train_hops)
    a4_extra_variants = ["lookup_d4"] * (n_extra_synth_a4 // 2) + ["vt_k1"] * (n_extra_synth_a4 // 2)
    rng.shuffle(a4_extra_variants)

    _MP_SHARED.clear()
    _MP_SHARED.update(
        {
            "clean_dist_pool": clean_dist_pool,
            "train_entities": train_entities,
            "pg19_train_pool": pg19_train_pool,
            "gh_train_clean_pool": gh_train_clean_pool,
            "eval_sh_all": all_eval_sh,
        }
    )
    t_tr = time.monotonic()
    with ctx_mp.Pool(processes=num_workers, initializer=_mp_worker_init) as pool:
        a2_args = [(i, item, seed * 100_000 + 30_000 + i) for i, item in enumerate(selected_a2_items)]
        a2_rows = pool.map(_worker_a2_train, a2_args, chunksize=8)
        a3_args = [(i, h, seed * 100_000 + 40_000 + i) for i, h in enumerate(a3_train_hops)]
        a3_rows = pool.map(_worker_a3_train, a3_args, chunksize=8)
        if n_extra_synth_a4 > 0:
            a4_args = [(360 + i, var, seed * 100_000 + 50_000 + i) for i, var in enumerate(a4_extra_variants)]
            a4_extra_rows = pool.map(_worker_a4_extra, a4_args, chunksize=4)
        else:
            a4_extra_rows = []
        if selected_boolq_items:
            bq_args = [(i, item, seed * 100_000 + 60_000 + i) for i, item in enumerate(selected_boolq_items)]
            boolq_a4_rows = pool.map(_worker_boolq_a4, bq_args, chunksize=4)
        else:
            boolq_a4_rows = []
    _MP_SHARED.clear()
    print(
        f"[Natural] Generated 1,200 A2 + 500 A3 + {len(a4_extra_rows)} extra synth A4 + "
        f"{len(boolq_a4_rows)} BoolQ Yes/No A4 in {time.monotonic()-t_tr:.1f}s",
        flush=True,
    )

    # 10. Assemble 2,400-row train.jsonl with 300/300 strict 7:1 task:retention blocks!
    a2_lines = [json.dumps(r, ensure_ascii=False) + "\n" for r in a2_rows]
    a3_lines = [json.dumps(r, ensure_ascii=False) + "\n" for r in a3_rows]
    a4_lines = (
        list(p20_a4_lines)
        + [json.dumps(r, ensure_ascii=False) + "\n" for r in a4_extra_rows]
        + [json.dumps(r, ensure_ascii=False) + "\n" for r in boolq_a4_rows]
    )
    del a2_rows, a3_rows, a4_extra_rows, boolq_a4_rows

    assert len(a2_lines) == 1200 and len(a3_lines) == 500 and len(a4_lines) == 400
    rng.shuffle(a2_lines)
    rng.shuffle(a3_lines)
    rng.shuffle(a4_lines)
    r1_shuf = list(p20_r1_lines)
    r2_shuf = list(p20_r2_lines)
    rng.shuffle(r1_shuf)
    rng.shuffle(r2_shuf)

    # Stratified per-block allocation: every 8-row block gets exact 4 A2 + (A3/A4 = 3) + 1 retention (R1/R2)
    a3_a4_pool = a3_lines + a4_lines  # 900 total = exact 3 per block across 300 blocks!
    rng.shuffle(a3_a4_pool)
    ret_pool: list[str] = []
    for i in range(150):
        ret_pool.append(r1_shuf[i])
        ret_pool.append(r2_shuf[i])
    assert len(ret_pool) == 300

    train_out_path = out_dir / "train.jsonl"
    buckets_seq: list[str] = []
    with train_out_path.open("w", encoding="utf-8") as fout:
        for blk_i in range(300):
            task_7 = a2_lines[blk_i * 4 : (blk_i + 1) * 4] + a3_a4_pool[blk_i * 3 : (blk_i + 1) * 3]
            rng.shuffle(task_7)
            block_8 = task_7 + [ret_pool[blk_i]]
            rng.shuffle(block_8)
            for ln in block_8:
                fout.write(ln)
                buckets_seq.append(json.loads(ln)["bucket"])
    assert len(buckets_seq) == 2400
    strict_7_1_blocks = sum(
        1 for i in range(0, 2400, 8) if sum(b in ("R1", "R2") for b in buckets_seq[i : i + 8]) == 1
    )
    assert strict_7_1_blocks == 300

    # 11. Parallel from-disk verification of ALL 2,400 train rows against COMPLETE eval index!
    t_ver = time.monotonic()
    del tok_main
    all_train_lines = train_out_path.read_text(encoding="utf-8").splitlines()
    assert len(all_train_lines) == 2400

    _MP_SHARED.clear()
    _MP_SHARED.update(
        {
            "im_end_id": im_end_id,
            "think_close_ids": think_close_ids,
            "all_eval_sh": all_eval_sh,
            "eval_q_guard": eval_q_guard,
            "strict_v2": v2,
        }
    )
    with ctx_mp.Pool(processes=num_workers, initializer=_mp_worker_init) as pool:
        ver_res = pool.map(_worker_verify_train_row, all_train_lines, chunksize=16)
    _MP_SHARED.clear()

    total_overlaps = sum(r["overlaps"] for r in ver_res)
    total_q_overlaps = sum(r["q_overlap"] for r in ver_res)
    bucket_counts = Counter(r["bucket"] for r in ver_res)
    a2_hop_dist = Counter(r["hops"] for r in ver_res if r["bucket"] == "A2")
    a3_hop_dist = Counter(r["hops"] for r in ver_res if r["bucket"] == "A3")
    boolq_ans_dist = Counter(r["answer"] for r in ver_res if r["bucket_name"] == "boolq_yesno_cleanroom")
    mb_verified_total = sum(r["mb_verified"] for r in ver_res)
    assert total_overlaps == 0, f"Detected {total_overlaps} 13-word overlaps between train and evals!"
    assert total_q_overlaps == 0, f"Detected {total_q_overlaps} short-question overlaps between train and evals!"
    assert dict(bucket_counts) == {"A2": 1200, "A3": 500, "A4": 400, "R1": 150, "R2": 150}
    assert dict(a2_hop_dist) == a2_targets
    assert dict(a3_hop_dist) == {2: 150, 3: 200, 4: 150}
    if boolq_a4_count > 0:
        assert dict(boolq_ans_dist) == {"Yes": boolq_a4_count // 2, "No": boolq_a4_count // 2}

    # Verify musique_16k_800 continuity & hop counts
    mus800_lines = mus800_path.read_text(encoding="utf-8").splitlines()
    assert len(mus800_lines) == 800
    if v1_musique_eval_path is None:
        assert mus800_lines[:256] == p20_mus256_lines
    else:
        v1_mus_objs = [json.loads(ln) for ln in v1_musique_eval_path.read_text(encoding="utf-8").splitlines()]
        for v1_o, v2_ln in zip(v1_mus_objs, mus800_lines):
            v2_o = json.loads(v2_ln)
            for k_eq in (
                "row_id", "musique_dev_id", "hops", "question", "answer", "answer_aliases",
                "prompt_len", "s_k", "input_ids", "labels",
                "gold_answer_token_spans", "gold_microblocks", "gold_hop_microblocks", "hop_answers",
            ):
                assert v2_o[k_eq] == v1_o[k_eq], f"musique_16k_800 bit-identity mismatch on {k_eq}"
            assert set(v2_o["gold_microblocks"]).issubset(set(v2_o["gold_para_microblocks"]))
    mus800_hops = Counter(int(json.loads(ln)["hops"]) for ln in mus800_lines)
    assert dict(mus800_hops) == {2: 414, 3: 251, 4: 135}

    # Verify code_multihop_16k_200 hop counts
    code200_objs = [json.loads(ln) for ln in code_eval_path.read_text(encoding="utf-8").splitlines()]
    code200_hops = Counter(int(o["hops"]) for o in code200_objs)
    assert dict(code200_hops) == {2: 60, 3: 80, 4: 60}

    # 12. Write SHA256SUMS & manifest.json
    all_files = [
        out_dir / "vocab_contract.json",
        out_dir / "train.jsonl",
        mus800_path,
        lb_2wiki_path,
        lb_hotpot_path,
        code_eval_path,
        eval_dir / "guardrails_full_ifeval541.jsonl",
    ]
    sha_map: dict[str, str] = {}
    sha_lines: list[str] = []
    for fp in all_files:
        rel = str(fp.relative_to(out_dir))
        d = _sha256_file(fp)
        sha_map[rel] = d
        sha_lines.append(f"{d}  {rel}")
    (out_dir / "SHA256SUMS").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")

    import transformers as _tf
    manifest = {
        "schema_version": "loopattn.m2_natural_16k_manifest.v2" if v2 else "loopattn.m2_natural_16k_manifest.v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "training_ready": True,
        "command": command_str,
        "cwd": str(Path.cwd()),
        "git_commit": resolve_git_commit(_REPO_ROOT),
        "code_sha256": compute_code_sha256(
            [
                Path(__file__).resolve(),
                _REPO_ROOT / "scripts/data/build_p20_16k_dataset.py",
                _REPO_ROOT / "scripts/data/build_v4_a1_dataset.py",
            ]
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
        "wall_time_sec": round(time.monotonic() - t0, 3),
        "verify_wall_time_sec": round(time.monotonic() - t_ver, 3),
        "train_counts": {
            "total_rows": 2400,
            "buckets": dict(sorted(bucket_counts.items())),
            "strict_7_to_1_blocks": strict_7_1_blocks,
            "a2_hop_distribution": {str(k): int(v) for k, v in sorted(a2_hop_dist.items())},
            "a2_diversity_stats": a2_diversity_stats,
            "a3_hop_distribution": {str(k): int(v) for k, v in sorted(a3_hop_dist.items())},
            "p20_bit_identical_rows": {"A4": len(p20_a4_lines), "R1": 150, "R2": 150},
            "yesno_coverage": {
                "hotpotqa_2wikimqa_train_cached_offline": False,
                "hotpotqa_dev_strictly_excluded_reason": "hotpot_dev_distractor_v1.json overlaps 200/200 with LongBench v1 hotpotqa eval",
                "source": "aps/super_glue/boolq/train" if boolq_a4_count > 0 else "none",
                "bucket": "A4",
                "route_active": False,
                "total_rows": int(boolq_a4_count),
                "answer_distribution": dict(sorted(boolq_ans_dist.items())),
                "zero_eval_title_question_shingle_overlap": True,
            },
            "hop_microblocks_verified": mb_verified_total,
            "a3_anti_shortcut": {
                "forbidden_leaf_comments": 0,
                "competing_multihop_chains_per_row": 24,
                "sibling_isomorphic_aux_alt_bak": True,
                "query_blind_aux_leaf_unique_rate": 0.0,
                "full_key_val_hop_coverage": True,
                "code_style_independent_opener_jitter": True,
                "gh_train_clean_docs": len(gh_train_clean_docs),
            },
        },
        "eval_counts": {
            "musique_16k_800": {
                "rows": 800,
                "first_256_bit_identical_to_p20": (v1_musique_eval_path is None),
                "prompts_answers_ids_bit_identical_to_v1": (v1_musique_eval_path is not None),
                "has_gold_para_microblocks": True,
                "connected_component_clusters": mus800_n_clusters,
                "hop_distribution": {str(k): int(v) for k, v in sorted(mus800_hops.items())},
            },
            "longbench_2wikimqa_16k_200": {
                "rows": 200,
                "truncated_rows": sum(r["truncated"] for r in lb_2wiki_rows),
                "max_seq_len": max(r["seq_len"] for r in lb_2wiki_rows),
            },
            "longbench_hotpotqa_16k_200": {
                "rows": 200,
                "truncated_rows": sum(r["truncated"] for r in lb_hotpot_rows),
                "max_seq_len": max(r["seq_len"] for r in lb_hotpot_rows),
            },
            "code_multihop_16k_200": {
                "rows": 200,
                "hop_distribution": {str(k): int(v) for k, v in sorted(code200_hops.items())},
                "gh_val_clean_docs": len(gh_val_clean_pool.docs),
                "forbidden_leaf_comments": 0,
                "competing_multihop_chains_per_row": 24,
                "sibling_isomorphic_aux_alt_bak": True,
                "query_blind_aux_leaf_unique_rate": 0.0,
                "full_key_val_hop_coverage": True,
            },
            "guardrails_full_ifeval541": 641,
        },
        "cleanroom_13word_overlaps": {
            "train_all_2400_vs_all_evals_and_vt_final": total_overlaps,
            "short_question_overlaps": total_q_overlaps,
            "indexed_all_eval_13word_shingles": n_all_eval_sh,
            "includes_pg19_val_test": True,
            "includes_longbench_v2": True,
            "indexed_sources": cleanroom_stats,
        },
        "sha256sums": sha_map,
    }
    manifest_path = out_dir / "manifest.json"
    tmp_m = manifest_path.with_suffix(".json.tmp")
    tmp_m.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp_m.replace(manifest_path)

    print(
        f"[Natural-Verify] ALL 2,400 TRAIN + 5 EVAL FILES PASS in {manifest['wall_time_sec']}s! "
        f"mb_verified={mb_verified_total}, overlaps={total_overlaps}/{n_all_eval_sh:,}, "
        f"q_overlaps={total_q_overlaps}, 7/7 SHA256SUMS -> {manifest_path}",
        flush=True,
    )
    return manifest


def verify_m2_natural_16k_dataset(
    out_dir: Path,
    p20_dir: Path,
    seed: int = 202620,
    num_workers: int = 16,
    command_str: str = "",
    haystack_cache_path: Path = DEFAULT_HAYSTACK_CACHE,
    m2_dir: Path = DEFAULT_M2_DIR,
    v2: bool = False,
    v1_musique_eval_path: Path | None = None,
) -> dict[str, Any]:
    """Independently verify an already-built `data/m2_natural_16k*` from disk & write SHA256SUMS + manifest.json."""
    t0 = time.monotonic()
    eval_dir = out_dir / "eval"
    train_out_path = out_dir / "train.jsonl"
    mus800_path = eval_dir / "musique_16k_800.jsonl"
    lb_2wiki_path = eval_dir / "longbench_2wikimqa_16k_200.jsonl"
    lb_hotpot_path = eval_dir / "longbench_hotpotqa_16k_200.jsonl"
    code_eval_path = eval_dir / "code_multihop_16k_200.jsonl"
    guard_path = eval_dir / "guardrails_full_ifeval541.jsonl"
    if v2 and v1_musique_eval_path is None:
        v1_musique_eval_path = DEFAULT_OUT_DIR / "eval/musique_16k_800.jsonl"

    tok_main = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    im_end_id = tok_main.encode(IM_END, add_special_tokens=False)[0]
    think_close_ids = tok_main.encode("<think>\n\n</think>\n\n", add_special_tokens=False)

    hc = json.loads(haystack_cache_path.read_text(encoding="utf-8")) if haystack_cache_path.exists() else {"pg19_val": []}
    eval_files_to_check = [
        mus800_path,
        lb_2wiki_path,
        lb_hotpot_path,
        code_eval_path,
        guard_path,
        p20_dir / "eval/vt_final_800.jsonl",
        m2_dir / "eval/vt_v2_id_400.jsonl",
        m2_dir / "eval/vt_v2_ood_400.jsonl",
    ]
    all_eval_sh, _, eval_q_guard, _, cleanroom_stats = _build_complete_eval_cleanroom(
        tok_main,
        eval_jsonl_paths=eval_files_to_check,
        pg19_val_docs=hc.get("pg19_val", []),
        include_pg19=True,
        include_lbv2=True,
    )
    n_all_eval_sh = cleanroom_stats["unique_13word_shingles"]
    del tok_main

    all_train_lines = train_out_path.read_text(encoding="utf-8").splitlines()
    assert len(all_train_lines) == 2400
    buckets_seq = [json.loads(ln)["bucket"] for ln in all_train_lines]
    strict_7_1_blocks = sum(
        1 for i in range(0, 2400, 8) if sum(b in ("R1", "R2") for b in buckets_seq[i : i + 8]) == 1
    )
    assert strict_7_1_blocks == 300

    _MP_SHARED.clear()
    _MP_SHARED.update(
        {
            "im_end_id": im_end_id,
            "think_close_ids": think_close_ids,
            "all_eval_sh": all_eval_sh,
            "eval_q_guard": eval_q_guard,
            "strict_v2": v2,
        }
    )
    ctx_mp = mp.get_context("fork")
    with ctx_mp.Pool(processes=num_workers, initializer=_mp_worker_init) as pool:
        ver_res = pool.map(_worker_verify_train_row, all_train_lines, chunksize=16)
    _MP_SHARED.clear()

    total_overlaps = sum(r["overlaps"] for r in ver_res)
    total_q_overlaps = sum(r["q_overlap"] for r in ver_res)
    bucket_counts = Counter(r["bucket"] for r in ver_res)
    a2_hop_dist = Counter(r["hops"] for r in ver_res if r["bucket"] == "A2")
    a3_hop_dist = Counter(r["hops"] for r in ver_res if r["bucket"] == "A3")
    boolq_ans_dist = Counter(r["answer"] for r in ver_res if r["bucket_name"] == "boolq_yesno_cleanroom")
    mb_verified_total = sum(r["mb_verified"] for r in ver_res)
    assert total_overlaps == 0, f"Detected {total_overlaps} 13-word overlaps between train and evals!"
    assert total_q_overlaps == 0, f"Detected {total_q_overlaps} short-question overlaps between train and evals!"
    assert dict(bucket_counts) == {"A2": 1200, "A3": 500, "A4": 400, "R1": 150, "R2": 150}
    expected_a2_hops = {2: 460, 3: 520, 4: 220} if v2 else {2: 420, 3: 480, 4: 300}
    assert dict(a2_hop_dist) == expected_a2_hops
    assert dict(a3_hop_dist) == {2: 150, 3: 200, 4: 150}

    p20_mus256_lines = (p20_dir / "eval/musique_16k_256.jsonl").read_text(encoding="utf-8").splitlines()
    mus800_lines = mus800_path.read_text(encoding="utf-8").splitlines()
    assert len(mus800_lines) == 800
    mus800_objs = [json.loads(ln) for ln in mus800_lines]
    if not v2:
        assert mus800_lines[:256] == p20_mus256_lines
    elif v1_musique_eval_path is not None and v1_musique_eval_path.exists():
        v1_mus_objs = [json.loads(ln) for ln in v1_musique_eval_path.read_text(encoding="utf-8").splitlines()]
        for v1_o, v2_o in zip(v1_mus_objs, mus800_objs):
            for k_eq in (
                "row_id", "musique_dev_id", "hops", "question", "answer", "answer_aliases",
                "prompt_len", "s_k", "input_ids", "labels",
                "gold_answer_token_spans", "gold_microblocks", "gold_hop_microblocks", "hop_answers",
            ):
                assert v2_o[k_eq] == v1_o[k_eq]
            assert set(v2_o["gold_microblocks"]).issubset(set(v2_o["gold_para_microblocks"]))
    mus800_hops = Counter(int(o["hops"]) for o in mus800_objs)
    assert dict(mus800_hops) == {2: 414, 3: 251, 4: 135}
    mus800_n_clusters = len({str(o["cluster_id"]) for o in mus800_objs})

    lb_2wiki_rows = [json.loads(ln) for ln in lb_2wiki_path.read_text(encoding="utf-8").splitlines()]
    lb_hotpot_rows = [json.loads(ln) for ln in lb_hotpot_path.read_text(encoding="utf-8").splitlines()]
    code200_objs = [json.loads(ln) for ln in code_eval_path.read_text(encoding="utf-8").splitlines()]
    code200_hops = Counter(int(o["hops"]) for o in code200_objs)
    assert dict(code200_hops) == {2: 60, 3: 80, 4: 60}

    a3_train_docs = {
        json.loads(ln)["haystack_doc_id"] for ln in all_train_lines if '"bucket": "A3"' in ln[:200]
    }
    code_val_docs = {o["haystack_doc_id"] for o in code200_objs}

    all_files = [
        out_dir / "vocab_contract.json",
        out_dir / "train.jsonl",
        mus800_path,
        lb_2wiki_path,
        lb_hotpot_path,
        code_eval_path,
        guard_path,
    ]
    sha_map: dict[str, str] = {}
    sha_lines: list[str] = []
    for fp in all_files:
        rel = str(fp.relative_to(out_dir))
        d = _sha256_file(fp)
        sha_map[rel] = d
        sha_lines.append(f"{d}  {rel}")
    (out_dir / "SHA256SUMS").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")

    import transformers as _tf
    n_boolq = sum(boolq_ans_dist.values())
    manifest = {
        "schema_version": "loopattn.m2_natural_16k_manifest.v2" if v2 else "loopattn.m2_natural_16k_manifest.v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "training_ready": True,
        "command": command_str,
        "cwd": str(Path.cwd()),
        "git_commit": resolve_git_commit(_REPO_ROOT),
        "code_sha256": compute_code_sha256(
            [
                Path(__file__).resolve(),
                _REPO_ROOT / "scripts/data/build_p20_16k_dataset.py",
                _REPO_ROOT / "scripts/data/build_v4_a1_dataset.py",
            ]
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
        "wall_time_sec": round(time.monotonic() - t0, 3),
        "train_counts": {
            "total_rows": 2400,
            "buckets": dict(sorted(bucket_counts.items())),
            "strict_7_to_1_blocks": strict_7_1_blocks,
            "a2_hop_distribution": {str(k): int(v) for k, v in sorted(a2_hop_dist.items())},
            "a3_hop_distribution": {str(k): int(v) for k, v in sorted(a3_hop_dist.items())},
            "p20_bit_identical_rows": {"A4": 400 - n_boolq if n_boolq > 0 else 360, "R1": 150, "R2": 150},
            "yesno_coverage": {
                "hotpotqa_2wikimqa_train_cached_offline": False,
                "source": "aps/super_glue/boolq/train" if n_boolq > 0 else "none",
                "bucket": "A4",
                "route_active": False,
                "total_rows": int(n_boolq),
                "answer_distribution": dict(sorted(boolq_ans_dist.items())),
            },
            "hop_microblocks_verified": mb_verified_total,
            "a3_anti_shortcut": {
                "forbidden_leaf_comments": 0,
                "competing_multihop_chains_per_row": 24,
                "sibling_isomorphic_aux_alt_bak": True,
                "query_blind_aux_leaf_unique_rate": 0.0,
                "full_key_val_hop_coverage": v2,
                "gh_train_clean_docs_used": len(a3_train_docs),
            },
        },
        "eval_counts": {
            "musique_16k_800": {
                "rows": 800,
                "first_256_bit_identical_to_p20": (not v2),
                "prompts_answers_ids_bit_identical_to_v1": v2,
                "has_gold_para_microblocks": all("gold_para_microblocks" in o for o in mus800_objs),
                "connected_component_clusters": mus800_n_clusters,
                "hop_distribution": {str(k): int(v) for k, v in sorted(mus800_hops.items())},
            },
            "longbench_2wikimqa_16k_200": {
                "rows": 200,
                "truncated_rows": sum(r["truncated"] for r in lb_2wiki_rows),
                "max_seq_len": max(r["seq_len"] for r in lb_2wiki_rows),
            },
            "longbench_hotpotqa_16k_200": {
                "rows": 200,
                "truncated_rows": sum(r["truncated"] for r in lb_hotpot_rows),
                "max_seq_len": max(r["seq_len"] for r in lb_hotpot_rows),
            },
            "code_multihop_16k_200": {
                "rows": 200,
                "hop_distribution": {str(k): int(v) for k, v in sorted(code200_hops.items())},
                "gh_val_clean_docs_used": len(code_val_docs),
                "forbidden_leaf_comments": 0,
                "competing_multihop_chains_per_row": 24,
                "sibling_isomorphic_aux_alt_bak": True,
                "query_blind_aux_leaf_unique_rate": 0.0,
                "full_key_val_hop_coverage": v2,
            },
            "guardrails_full_ifeval541": 641,
        },
        "cleanroom_13word_overlaps": {
            "train_all_2400_vs_all_evals_and_vt_final": total_overlaps,
            "short_question_overlaps": total_q_overlaps,
            "indexed_all_eval_13word_shingles": n_all_eval_sh,
            "includes_pg19_val_test": True,
            "includes_longbench_v2": True,
            "indexed_sources": cleanroom_stats,
        },
        "sha256sums": sha_map,
    }
    manifest_path = out_dir / "manifest.json"
    tmp_m = manifest_path.with_suffix(".json.tmp")
    tmp_m.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp_m.replace(manifest_path)

    print(
        f"[Natural-VerifyOnly] ALL 2,400 TRAIN + 5 EVAL FILES PASS in {manifest['wall_time_sec']}s! "
        f"mb_verified={mb_verified_total}, overlaps={total_overlaps}/{n_all_eval_sh:,}, "
        f"7/7 SHA256SUMS -> {manifest_path}",
        flush=True,
    )
    return manifest


def repair_a2_boundary_overlaps_and_verify(
    out_dir: Path,
    cleanroom_path: Path,
    p20_dir: Path,
    seed: int = 202620,
    num_workers: int = 16,
    command_str: str = "",
) -> dict[str, Any]:
    """Repair any cross-paragraph boundary 13-word overlap on A2 rows in `train.jsonl` & run full verification."""
    eval_dir = out_dir / "eval"
    train_out_path = out_dir / "train.jsonl"
    tok_main = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)

    all_eval_sh = FastShingleIndex()
    eval_para_hashes: set[str] = set()
    for ef in (
        eval_dir / "musique_16k_800.jsonl",
        eval_dir / "longbench_2wikimqa_16k_200.jsonl",
        eval_dir / "longbench_hotpotqa_16k_200.jsonl",
        eval_dir / "code_multihop_16k_200.jsonl",
        eval_dir / "guardrails_full_ifeval541.jsonl",
        p20_dir / "eval/vt_final_800.jsonl",
    ):
        with ef.open("r", encoding="utf-8") as f:
            for ln in f:
                r = json.loads(ln)
                if "input_ids" in r:
                    all_eval_sh.add_text(_strip_chatml_tags(tok_main.decode(r["input_ids"], skip_special_tokens=False)))
                elif "prompt" in r:
                    all_eval_sh.add_text(r["prompt"])
                elif "question" in r:
                    all_eval_sh.add_text(r["question"])
    with MUSIQUE_DEV_PATH.open("r", encoding="utf-8") as f:
        for ln in f:
            o = json.loads(ln)
            all_eval_sh.add_text(o["question"])
            for p in o["paragraphs"]:
                t = p.get("paragraph_text", "")
                eval_para_hashes.add(norm_para_hash(t))
                all_eval_sh.add_text(t)
                if p.get("title"):
                    all_eval_sh.add_text(p["title"] + " " + t)
    with (LONGBENCH_V1_DATA_DIR / "musique.jsonl").open("r", encoding="utf-8") as f:
        for ln in f:
            o = json.loads(ln)
            all_eval_sh.add_text(o.get("input", ""))
            all_eval_sh.add_text(o.get("context", ""))
    all_eval_sh.finalize()

    lines = train_out_path.read_text(encoding="utf-8").splitlines()
    bad_positions: dict[int, tuple[str, str]] = {}  # line_idx -> (row_id, musique_train_id)
    for li, ln in enumerate(lines):
        r = json.loads(ln)
        txt = _strip_chatml_tags(tok_main.decode(r["input_ids"], skip_special_tokens=False))
        if all_eval_sh.count_overlaps(txt) > 0:
            assert r["bucket"] == "A2", f"Unexpected overlap in non-A2 row {r['row_id']} ({r['bucket']})"
            bad_positions[li] = (r["row_id"], r["musique_train_id"])
    print(f"[Repair] Found {len(bad_positions)} A2 rows with cross-paragraph boundary overlap: {list(bad_positions.values())}", flush=True)

    if bad_positions:
        needed_ids = {mid for _, mid in bad_positions.values()}
        cleanroom = json.loads(cleanroom_path.read_text(encoding="utf-8"))
        wanted_dist_hashes = {d["para_hash"] for d in cleanroom["clean_distractor_pool"]}
        clean_dist_pool: list[tuple[str, str, str]] = []
        seen_dh: set[str] = set()
        raw_by_id: dict[str, dict[str, Any]] = {}
        with MUSIQUE_TRAIN_PATH.open("r", encoding="utf-8") as f:
            for ln in f:
                o = json.loads(ln)
                if o["id"] in needed_ids:
                    raw_by_id[o["id"]] = o
                for p in o["paragraphs"]:
                    body = p.get("paragraph_text", "")
                    if len(body) >= 40:
                        h = norm_para_hash(body)
                        if h in wanted_dist_hashes and h not in seen_dh:
                            seen_dh.add(h)
                            if not all_eval_sh.has_overlap(body) and not (
                                p.get("title") and all_eval_sh.has_overlap(p["title"] + " " + body)
                            ):
                                clean_dist_pool.append((h, p.get("title", ""), body))

        for li, (rid, mid) in bad_positions.items():
            o = raw_by_id[mid]
            qd = o["question_decomposition"]
            sup_idxs = {int(st["paragraph_support_idx"]) for st in qd}
            clean_paras: list[tuple[str, str, bool]] = []
            idx_map: dict[int, int] = {}
            for p in o["paragraphs"]:
                orig_i = int(p["idx"])
                is_sup = orig_i in sup_idxs
                body = p.get("paragraph_text", "")
                if not is_sup and (
                    norm_para_hash(body) in eval_para_hashes
                    or all_eval_sh.has_overlap(body)
                    or (p.get("title") and all_eval_sh.has_overlap(p["title"] + " " + body))
                ):
                    continue
                idx_map[orig_i] = len(clean_paras)
                clean_paras.append((p.get("title", ""), body, is_sup))
            hop_info = [{"support_orig_idx": idx_map[int(st["paragraph_support_idx"])], "answer": st["answer"]} for st in qd]
            a2_num = int(rid.split("_")[1])
            for attempt in range(1, 24):
                row = _build_musique_16k_row(
                    row_id=rid,
                    bucket="A2",
                    tok=tok_main,
                    question=o["question"],
                    answer=o["answer"],
                    orig_paragraphs=clean_paras,
                    hop_info=hop_info,
                    distractor_pool=clean_dist_pool,
                    opener_idx=a2_num % len(NATURAL_OPENERS),
                    jitter_shift=a2_num % 4,
                    rng=random.Random(seed * 100_000 + 30_000 + a2_num + attempt * 99991),
                    answer_aliases=o.get("answer_aliases", []),
                )
                if all_eval_sh.count_overlaps(_strip_chatml_tags(tok_main.decode(row["input_ids"], skip_special_tokens=False))) == 0:
                    row["bucket_name"] = "musique_natural_cleanroom"
                    row["musique_train_id"] = mid
                    lines[li] = json.dumps(row, ensure_ascii=False)
                    print(f"[Repair] Rebuilt {rid} ({mid}) cleanly on attempt {attempt} (0 overlaps)", flush=True)
                    break
            else:
                raise RuntimeError(f"Failed to repair {rid} ({mid})")

        tmp_tr = train_out_path.with_suffix(".jsonl.tmp")
        tmp_tr.write_text("\n".join(lines) + "\n", encoding="utf-8")
        tmp_tr.replace(train_out_path)

    del tok_main
    return verify_m2_natural_16k_dataset(
        out_dir=out_dir,
        p20_dir=p20_dir,
        seed=seed,
        num_workers=num_workers,
        command_str=command_str,
    )


def rebuild_a3_only_and_verify(
    out_dir: Path,
    vocab_path: Path,
    haystack_cache_path: Path,
    p20_dir: Path,
    seed: int = 202620,
    num_workers: int = 16,
    command_str: str = "",
) -> dict[str, Any]:
    """Surgically rebuild ONLY `A3` (500 train rows) & `eval/code_multihop_16k_200.jsonl`, preserving A2/A4/R1/R2 & other evals bit-for-bit."""
    t0 = time.monotonic()
    eval_dir = out_dir / "eval"
    train_out_path = out_dir / "train.jsonl"
    code_eval_path = eval_dir / "code_multihop_16k_200.jsonl"

    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    train_entities: list[str] = vocab["train_entities"]
    eval_entities: list[str] = vocab["eval_entities"]
    hc = json.loads(haystack_cache_path.read_text(encoding="utf-8"))

    tok_main = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)

    # Index non-A3 train rows (A2, A4, R1, R2) so regenerated code_multihop_16k_200 has 0 overlap with them!
    train_lines = train_out_path.read_text(encoding="utf-8").splitlines()
    assert len(train_lines) == 2400
    non_a3_sh = FastShingleIndex()
    a3_slots: list[tuple[int, int]] = []  # (line_idx, hops)
    for li, ln in enumerate(train_lines):
        r = json.loads(ln)
        if r["bucket"] == "A3":
            a3_slots.append((li, int(r["hops"])))
        else:
            non_a3_sh.add_text(_strip_chatml_tags(tok_main.decode(r["input_ids"], skip_special_tokens=False)))
    non_a3_sh.finalize()
    assert len(a3_slots) == 500

    # Index all other eval files so regenerated A3 train & code_multihop_16k_200 have 0 overlap!
    other_eval_sh = FastShingleIndex()
    for ef in (
        eval_dir / "musique_16k_800.jsonl",
        eval_dir / "longbench_2wikimqa_16k_200.jsonl",
        eval_dir / "longbench_hotpotqa_16k_200.jsonl",
        eval_dir / "guardrails_full_ifeval541.jsonl",
        p20_dir / "eval/vt_final_800.jsonl",
    ):
        with ef.open("r", encoding="utf-8") as f:
            for ln in f:
                r = json.loads(ln)
                if "input_ids" in r:
                    other_eval_sh.add_text(_strip_chatml_tags(tok_main.decode(r["input_ids"], skip_special_tokens=False)))
                elif "prompt" in r:
                    other_eval_sh.add_text(r["prompt"])
                elif "question" in r:
                    other_eval_sh.add_text(r["question"])
    other_eval_sh.finalize()

    gh_val_clean_pool, _ = _load_clean_gh_val_pool(non_a3_sh, other_eval_sh)
    gh_val_sh = FastShingleIndex()
    for d in gh_val_clean_pool.docs:
        gh_val_sh.add_text(d["text"])
    gh_val_sh.finalize()
    gh_train_clean_docs = [d for d in hc["gh_train"] if not gh_val_sh.has_overlap(d["text"])]
    gh_train_clean_pool = CleanHaystackPool(gh_train_clean_docs, "ghrepos_train_clean")

    # Also build combined eval shingle index (other_eval_sh + gh_val_clean_pool) for train A3 guard
    eval_sh_for_a3 = FastShingleIndex()
    for ef in (
        eval_dir / "musique_16k_800.jsonl",
        eval_dir / "longbench_2wikimqa_16k_200.jsonl",
        eval_dir / "longbench_hotpotqa_16k_200.jsonl",
        eval_dir / "guardrails_full_ifeval541.jsonl",
        p20_dir / "eval/vt_final_800.jsonl",
    ):
        with ef.open("r", encoding="utf-8") as f:
            for ln in f:
                r = json.loads(ln)
                if "input_ids" in r:
                    eval_sh_for_a3.add_text(_strip_chatml_tags(tok_main.decode(r["input_ids"], skip_special_tokens=False)))
                elif "prompt" in r:
                    eval_sh_for_a3.add_text(r["prompt"])
                elif "question" in r:
                    eval_sh_for_a3.add_text(r["question"])
    for d in gh_val_clean_pool.docs:
        eval_sh_for_a3.add_text(d["text"])
    eval_sh_for_a3.finalize()
    del tok_main

    rng = random.Random(seed + 777)
    code_eval_hops = [2] * 60 + [3] * 80 + [4] * 60
    rng.shuffle(code_eval_hops)

    _MP_SHARED.clear()
    _MP_SHARED.update(
        {
            "train_entities": train_entities,
            "eval_entities": eval_entities,
            "gh_train_clean_pool": gh_train_clean_pool,
            "gh_val_clean_pool": gh_val_clean_pool,
            "p20_keep_sh": non_a3_sh,
            "eval_sh_all": eval_sh_for_a3,
        }
    )
    ctx_mp = mp.get_context("fork")
    with ctx_mp.Pool(processes=num_workers, initializer=_mp_worker_init) as pool:
        c_args = [(i, h, seed * 100_000 + 20_000 + i) for i, h in enumerate(code_eval_hops)]
        code_eval_rows = pool.map(_worker_code_eval, c_args, chunksize=8)
        a3_args = [(i, h, seed * 100_000 + 40_000 + i) for i, (_, h) in enumerate(a3_slots)]
        a3_rows = pool.map(_worker_a3_train, a3_args, chunksize=8)
    _MP_SHARED.clear()

    # Atomically write new code_multihop_16k_200.jsonl & splice new A3 rows into exact slots in train.jsonl!
    tmp_ce = code_eval_path.with_suffix(".jsonl.tmp")
    with tmp_ce.open("w", encoding="utf-8") as f:
        for r in code_eval_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp_ce.replace(code_eval_path)

    # Shuffle regenerated A3 rows before splicing so A3 row_idx / code_style are NOT monotonic in train.jsonl
    rng.shuffle(a3_rows)
    for (li, _), new_r in zip(a3_slots, a3_rows):
        train_lines[li] = json.dumps(new_r, ensure_ascii=False)
    tmp_tr = train_out_path.with_suffix(".jsonl.tmp")
    tmp_tr.write_text("\n".join(train_lines) + "\n", encoding="utf-8")
    tmp_tr.replace(train_out_path)
    print(f"[Rebuild-A3] Rebuilt 500 A3 train + 200 code_multihop eval (sibling-isomorphic) in {time.monotonic()-t0:.1f}s", flush=True)

    return verify_m2_natural_16k_dataset(
        out_dir=out_dir,
        p20_dir=p20_dir,
        seed=seed,
        num_workers=num_workers,
        command_str=command_str,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build & verify `data/m2_natural_16k/` or `data/m2_natural_16k_v2/` (CPU-only).")
    parser.add_argument("--output-dir", "--out-dir", dest="output_dir", type=str, default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--vocab-path", type=str, default=str(DEFAULT_VOCAB_PATH))
    parser.add_argument("--cleanroom-index", type=str, default=str(DEFAULT_CLEANROOM_INDEX))
    parser.add_argument("--haystack-cache", type=str, default=str(DEFAULT_HAYSTACK_CACHE))
    parser.add_argument("--p20-dir", type=str, default=str(DEFAULT_P20_DIR))
    parser.add_argument("--m2-dir", type=str, default=str(DEFAULT_M2_DIR))
    parser.add_argument("--seed", type=int, default=202620)
    parser.add_argument("--num-workers", type=int, default=16)
    parser.add_argument("--v2", action="store_true", help="Enable Tier-B v2 dataset build (gold_para_microblocks, A3 key+val, BoolQ A4 Yes/No, P1-9 caps, P1-14 full cleanroom)")
    parser.add_argument("--v1-musique-eval", type=str, default=None, help="Existing v1 musique_16k_800.jsonl to enrich bit-identically with gold_para_microblocks + C=327 cluster_id")
    parser.add_argument("--boolq-a4-count", type=int, default=None, help="Balanced Yes/No BoolQ train rows to place in A4 (default: 80 in --v2, 0 in v1)")
    parser.add_argument("--max-final-para-repeat", type=int, default=None, help="Max A2 train rows per final supporting paragraph hash (default: 3 in --v2)")
    parser.add_argument("--max-final-ans-repeat", type=int, default=None, help="Max A2 train rows per normalized final answer (default: 3 in --v2)")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--repair-overlaps", action="store_true")
    parser.add_argument("--rebuild-a3-only", action="store_true")
    args = parser.parse_args()

    cmd_str = " ".join([sys.executable, *sys.argv])
    v1_mus_path = Path(args.v1_musique_eval) if args.v1_musique_eval else None
    if args.rebuild_a3_only:
        rebuild_a3_only_and_verify(
            out_dir=Path(args.output_dir),
            vocab_path=Path(args.vocab_path),
            haystack_cache_path=Path(args.haystack_cache),
            p20_dir=Path(args.p20_dir),
            seed=args.seed,
            num_workers=args.num_workers,
            command_str=cmd_str,
        )
    elif args.repair_overlaps:
        repair_a2_boundary_overlaps_and_verify(
            out_dir=Path(args.output_dir),
            cleanroom_path=Path(args.cleanroom_index),
            p20_dir=Path(args.p20_dir),
            seed=args.seed,
            num_workers=args.num_workers,
            command_str=cmd_str,
        )
    elif args.verify_only:
        verify_m2_natural_16k_dataset(
            out_dir=Path(args.output_dir),
            p20_dir=Path(args.p20_dir),
            seed=args.seed,
            num_workers=args.num_workers,
            command_str=cmd_str,
            haystack_cache_path=Path(args.haystack_cache),
            m2_dir=Path(args.m2_dir),
            v2=args.v2,
            v1_musique_eval_path=v1_mus_path,
        )
    else:
        build_m2_natural_16k_dataset(
            out_dir=Path(args.output_dir),
            vocab_path=Path(args.vocab_path),
            cleanroom_path=Path(args.cleanroom_index),
            haystack_cache_path=Path(args.haystack_cache),
            p20_dir=Path(args.p20_dir),
            m2_dir=Path(args.m2_dir),
            seed=args.seed,
            num_workers=args.num_workers,
            command_str=cmd_str,
            v2=args.v2,
            v1_musique_eval_path=v1_mus_path,
            boolq_a4_count=args.boolq_a4_count,
            max_final_para_repeat=args.max_final_para_repeat,
            max_final_ans_repeat=args.max_final_ans_repeat,
        )


if __name__ == "__main__":
    main()
