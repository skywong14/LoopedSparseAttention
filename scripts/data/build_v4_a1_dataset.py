"""Build M3 Anti-Shortcut A1 v2 & VT-v2 Pilot Datasets (`data/v4_a1_pilot/`).

Implements `08_p2_master_plan.md` v4.0 / Opus 5.5 §4.4 + Stage-2 (#96) anti-shortcut graph specs:
  1. Fixes the v1 `gold_set` competitor-decoy collision bug: ALL foreground entities (gold chain +
     structured decoy/bridge/hub nodes + their leaves) are strictly excluded from background padding
     entities (`accidental_bg_collisions == 0`).
  2. Eliminates BOTH the v1 dead-end-leaf shortcut AND the #96 hop-0-plus-lane-walk shortcut via
     exact prefix-conditional automorphic layered graphs (`D_out = 4` on every non-leaf node,
     including terminal `e_k`!):
       - `symmetric_k44_dag` (75% of train & VT-v2 ID): strictly adjacent-layer complete bipartite
         `K_{4,4}` DAG (`e_0 -> U_1 -> U_2 -> ... -> U_k -> leaves`). Conditioned on ANY known
         prefix `{e_0, ..., e_h}` (`h = 0..k-1`), ALL 4 children of `e_h` in `U_{h+1}` are
         provably automorphic under `S_4` (identical `in_deg`, `out_deg=4`, and exact conditional
         1-WL equivalence class size `== 4`). ZERO skip-merges, ZERO cycles.
       - `cross_hop_merge_dag` (25% of train & VT-v2 ID): acyclic `K_{3,3}` layered core PLUS
         symmetric cross-hop skip-bridge nodes (`e_0 -> m_1 -> U_3` [or `U_2` at `k=2`] and
         `U_h -> m_{h+1} -> U_{h+2}`) that bypass layers and merge directly into gold nodes.
         Conditioned on ANY known prefix `{e_0, ..., e_h}`, all 3 lane children in `U_{h+1}` are
         provably automorphic under `S_3` (conditional 1-WL class size `== 3`). ZERO cycles.
       - `cycles_and_merges` (100% of VT-v2 OOD): UNSEEN topology family combining `K_{3,3}`
         forward merges + cross-hop skip-bridges (`m_1`) WITH symmetric directed cycle back-edges
         (`U_1 -> e_0` 2-cycles and `U_h -> c_h -> U_{h-1}` 3-cycles through every gold node and
         decoy lane). Conditional 1-WL equivalence class size `== 3` at every hop `h = 0..k-1`.
  3. Hop distribution `k=2..12`: `30% k=2..4 : 50% k=5..8 : 20% k=9..12`.
  4. Upgraded Gate 4b Topology Auditor (run directly from parsed document text, NOT metadata):
       - Unlabeled walk-pruning intermediate-hop solvability `<= 10%` (`0.0%`)
       - Unconditional 1-WL intermediate-hop & answer solvability `<= 10%` (`0.0%`)
       - Opus #96 `H1` (read relation at hop 0 only + unique `in_deg==1, out_deg>0` lane walk)
         AND generalized `(in_deg, out_deg)`-signature walk solvability `<= 10%` (`0.0%`)
       - Opus #96 `H2`: fraction of hops requiring relation reading (`== 1.000`, 100% of hops!)
       - Prefix-Conditional 1-WL anchored at `{e_0, ..., e_h}` for EVERY `h = 0..k-1`:
         `prefix_cond_wl_any_hop_solvable <= 10%` (`0.0%`, `min_class_size >= 3`)
       - Relation-unique deterministic path validity `== 100%`
       - `>= 2` extending decoy edges per gold hop `h=0..k-1` extending `>= (k - h)` remaining hops
       - `0` accidental `gold_set`/decoy vs `bg` collisions
  5. Outputs strictly in `data/v4_a1_pilot/` (NEVER touches `data/p20_16k_v1/`):
       - `a1_v2_train_smoke.jsonl` (`200` 64-aligned 4-branch forked rows = `800` branches @ 16K)
       - `vt_v2_id_400.jsonl` (`400` independent 16K in-distribution topology eval rows)
       - `vt_v2_ood_400.jsonl` (`400` independent 16K unseen cycles+merges OOD eval rows)
       - `manifest.json` + `SHA256SUMS` (with full Gate 1-4 + Gate 4b + 13-word cleanroom audit).

CPU-only by design: never touches any GPU.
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
from collections import Counter, defaultdict, deque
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
    MAX_GOLD_BLOCKS,
    MODEL_ID,
    NATURAL_OPENERS,
    R_BLOCK,
    SEQ_LEN,
    TAIL_WINDOW,
    W_LOCAL,
    CleanHaystackPool,
    FastShingleIndex,
    _RELATIONS,
    _embed_facts_in_haystack_text,
    _ensure_enough_pad,
    _load_gsm8k_and_ifeval_guardrails,
    _norm_ans_str,
    _strip_chatml_tags,
    align64_floor,
    char_span_to_token_span,
    compute_s_k,
    find_answer_char_span_in_body,
    pick_opener_and_jitter,
    resolve_local_model_sha,
    select_capped_gold_microblocks,
    trim_text_to_exact_tokens,
)

# --- Constants ---
TOTAL_FACTS_PER_ROW = 1024
FACT_LINE_RE = re.compile(r"\nThe (code|key|link|tag) of ([A-Za-z0-9]+) is ([A-Za-z0-9]+)\.\n")

DEFAULT_VOCAB_PATH = _REPO_ROOT / "data/p20_16k_v1/vocab_contract.json"
DEFAULT_P20_DIR = _REPO_ROOT / "data/p20_16k_v1"
DEFAULT_OUT_DIR = _REPO_ROOT / "data/v4_a1_pilot"
DEFAULT_HAYSTACK_CACHE = Path(
    os.environ.get(
        "LOOPATTN_HAYSTACK_CACHE",
        str(_REPO_ROOT / "data" / "p20_16k_v1" / "clean_haystacks_cache_nfc.json"),
    )
)

TOPOLOGY_FAMILIES = ("symmetric_k44_dag", "cross_hop_merge_dag", "cycles_and_merges")
REGULAR_TORUS_FAMILY = "regular_k44_torus"
DEFAULT_PROBE1A_DIR = _REPO_ROOT / "data/probe1a_k24_reg"
DEFAULT_M2_DIR = _REPO_ROOT / "data/m2_16k_v2"


# ==============================================================================
# Reproducibility Helpers (CLAUDE.md §4)
# ==============================================================================


def detect_conda_env() -> str:
    env = os.environ.get("CONDA_DEFAULT_ENV", "").strip()
    if env and env != "base":
        return env
    exe_parts = Path(sys.executable).parts
    if "envs" in exe_parts:
        idx = exe_parts.index("envs")
        if idx + 1 < len(exe_parts):
            return exe_parts[idx + 1]
    return env or "unknown"


def compute_code_sha256(paths: Sequence[Path]) -> str:
    h = hashlib.sha256()
    for p in sorted(paths):
        if p.is_file():
            rel = str(p.relative_to(_REPO_ROOT))
            h.update(rel.encode("utf-8") + b"\0")
            h.update(p.read_bytes() + b"\0")
    return h.hexdigest()


# ==============================================================================
# Prefix-Conditional Automorphic Anti-Shortcut Graph Construction
# ==============================================================================


def _sample_latin_square_4x4(forced_00: str, rng: random.Random) -> list[list[str]]:
    """Sample uniformly from all 144 valid 4x4 Latin squares over `_RELATIONS` with `L[0][0] == forced_00`."""
    # Exact uniform distribution over the 4 reduced 4x4 Latin squares: 1 Klein-4 (prob 1/4), 3 cyclic (prob 3/4)
    if rng.randrange(4) == 0:
        base = [[0, 1, 2, 3], [1, 0, 3, 2], [2, 3, 0, 1], [3, 2, 1, 0]]
    else:
        base = [[0, 1, 2, 3], [1, 2, 3, 0], [2, 3, 0, 1], [3, 0, 1, 2]]
    row_p = [0, 1, 2, 3]
    col_p = [0, 1, 2, 3]
    rng.shuffle(row_p)
    rng.shuffle(col_p)
    # Permute symbols so base[row_p[0]][col_p[0]] maps to forced_00
    s00 = base[row_p[0]][col_p[0]]
    other_syms = [s for s in range(4) if s != s00]
    other_rels = [r for r in _RELATIONS if r != forced_00]
    rng.shuffle(other_rels)
    sym_to_rel = {s00: forced_00}
    for s, r in zip(other_syms, other_rels):
        sym_to_rel[s] = r
    return [[sym_to_rel[base[r][c]] for c in col_p] for r in row_p]


def _sample_latin_square_3x3(forced_00: str, rem_rels: Sequence[str], rng: random.Random) -> list[list[str]]:
    """Sample uniformly from all 4 valid 3x3 Latin squares over `rem_rels` with `L[0][0] == forced_00`."""
    assert len(rem_rels) == 3 and forced_00 in rem_rels
    others = [r for r in rem_rels if r != forced_00]
    r01, r02 = (others[0], others[1]) if rng.randrange(2) == 0 else (others[1], others[0])
    r10, r20 = (others[0], others[1]) if rng.randrange(2) == 0 else (others[1], others[0])
    # Unique completion of the 3x3 Latin square once row 0 and col 0 are fixed:
    #   [forced_00, r01, r02]
    #   [r10,       ?,   ?  ]
    #   [r20,       ?,   ?  ]
    # Each row and column must contain all 3 elements of rem_rels.
    row1_rem = [r for r in rem_rels if r != r10]
    # Pick r11 != r01 and r12 != r02
    if row1_rem[0] != r01 and row1_rem[1] != r02:
        r11, r12 = row1_rem[0], row1_rem[1]
    else:
        r11, r12 = row1_rem[1], row1_rem[0]
    r21 = next(r for r in rem_rels if r != r01 and r != r11)
    r22 = next(r for r in rem_rels if r != r02 and r != r12)
    L = [[forced_00, r01, r02], [r10, r11, r12], [r20, r21, r22]]
    assert all(len(set(row)) == 3 for row in L)
    assert all(len({L[i][j] for i in range(3)}) == 3 for j in range(3))
    return L


def _assign_four_relations(
    src: str,
    targets_with_forced: list[tuple[str | None, str, str]],
    rng: random.Random,
) -> list[tuple[str, str, str, str]]:
    """Assign the 4 distinct relations `{code, key, link, tag}` to 4 distinct targets.

    `targets_with_forced` has length 4: each item is `(forced_rel_or_None, target_entity, tag)`.
    Returns list of `(tag, src, rel, target)` with unique relations and unique targets.
    """
    assert len(targets_with_forced) == 4
    targs = [t for _, t, _ in targets_with_forced]
    assert len(set(targs)) == 4, f"Duplicate outgoing targets from {src}: {targs}"
    assert src not in targs, f"Self-loop on {src}: {targs}"

    used_rels = [r for r, _, _ in targets_with_forced if r is not None]
    assert len(set(used_rels)) == len(used_rels), f"Duplicate forced rels on {src}: {used_rels}"
    free_rels = [r for r in _RELATIONS if r not in used_rels]
    rng.shuffle(free_rels)

    out: list[tuple[str, str, str, str]] = []
    fi = 0
    for forced_r, dst, tag in targets_with_forced:
        if forced_r is not None:
            rel = forced_r
        else:
            rel = free_rels[fi]
            fi += 1
        out.append((tag, src, rel, dst))
    return out


def build_v2_branch_subgraph(
    branch_idx: int,
    hops: int,
    topology_family: str,
    entity_slice: Sequence[str],
    rng: random.Random,
    forbidden_rel_8tuples: set[tuple[str, ...]] | None = None,
) -> dict[str, Any]:
    """Build one prefix-conditional automorphic `D_out=4` multi-hop subgraph of length `hops`.

    Invariants across ALL 3 families (`hops` in `2..12`):
      - Every node in layers `0..hops` (including terminal `e_k`!) has exact `out_degree = 4`
        with 4 distinct relations `{code, key, link, tag}` to 4 distinct targets.
      - Every gold node `e_h` (`h = 0..hops-1`) has `>= 2` extending decoy edges extending
        `>= (hops - h)` remaining hops (strictly `>= hops - h + 1` total hops from `e_h`).
      - Conditioned on ANY known prefix `{e_0, e_1, ..., e_h}` (`h = 0..hops-1`), `e_{h+1}` shares
        its exact `(in_deg, out_deg)` AND exact directed 1-WL color with `>= 2` other extending
        children of `e_h` (`S_4` automorphism in `symmetric_k44_dag`, `S_3` automorphism in
        `cross_hop_merge_dag` & `cycles_and_merges`). Thus `frac_hops_needing_relation == 1.0`.
      - `symmetric_k44_dag`: strict adjacent-layer `K_{4,4}` DAG (0% skip-merges, 0% cycles).
      - `cross_hop_merge_dag`: acyclic `K_{3,3}` DAG + symmetric skip-bridges `m_h` (100% skip
        merges, 0% cycles).
      - `cycles_and_merges`: `K_{3,3}` + skip-bridge `m_1` + symmetric directed back-edge cycles
        (`U_1 -> e_0` and `U_h -> c_h -> U_{h-1} + e_0`, 100% gold-incident cycles + merges).
    """
    assert 2 <= hops <= 12, f"hops must be in [2, 12], got {hops}"
    assert topology_family in TOPOLOGY_FAMILIES, f"Unknown topology_family={topology_family}"

    ptr = 0

    def _take1() -> str:
        nonlocal ptr
        assert ptr < len(entity_slice), f"Entity slice exhausted at {ptr}/{len(entity_slice)}"
        val = entity_slice[ptr]
        ptr += 1
        return val

    # Sample relation path avoiding any forbidden 8-tuple (prevents k>=8 13-word shingle overlap!)
    for _attempt in range(200):
        rels = [rng.choice(_RELATIONS) for _ in range(hops)]
        if forbidden_rel_8tuples and hops >= 8:
            bad = False
            for s_i in range(hops - 7):
                if tuple(rels[s_i : s_i + 8]) in forbidden_rel_8tuples:
                    bad = True
                    break
            if bad:
                continue
        break
    else:
        raise RuntimeError(f"Could not sample collision-free {hops}-hop relation sequence")

    e_nodes: list[str] = [_take1() for _ in range(hops + 1)]
    edge_tuples: list[tuple[str, str, str, str]] = []
    hop_tags: list[str] = []
    hop_answers: list[str] = []

    if topology_family == "symmetric_k44_dag":
        # Width-4 strictly adjacent-layer K_{4,4} DAG:
        #   U[h] = [e_nodes[h], d1, d2, d3] for h = 1..hops
        #   Layer 0: e_0 -> U[1] (all 4 nodes)
        #   Layers 1..hops-1: complete bipartite K_{4,4} from U[h] -> U[h+1]
        #   Layer hops: each node in U[hops] -> 4 fresh dead-end leaves
        U: dict[int, list[str]] = {
            h: [e_nodes[h], _take1(), _take1(), _take1()] for h in range(1, hops + 1)
        }

        # Layer 0
        g0_tag = f"gold_b{branch_idx}_h0"
        hop_tags.append(g0_tag)
        hop_answers.append(e_nodes[1])
        edge_tuples.extend(
            _assign_four_relations(
                e_nodes[0],
                [
                    (rels[0], U[1][0], g0_tag),
                    (None, U[1][1], f"ext_b{branch_idx}_h0_1"),
                    (None, U[1][2], f"ext_b{branch_idx}_h0_2"),
                    (None, U[1][3], f"ext_b{branch_idx}_h0_3"),
                ],
                rng,
            )
        )

        # Layers 1..hops-1 (exact K_{4,4} with 4x4 Latin-square bijective relation transitions!)
        for h in range(1, hops):
            nxt = h + 1
            gh_tag = f"gold_b{branch_idx}_h{h}"
            hop_tags.append(gh_tag)
            hop_answers.append(e_nodes[nxt])
            L4 = _sample_latin_square_4x4(rels[h], rng)
            for ui in range(4):
                edge_tuples.extend(
                    _assign_four_relations(
                        U[h][ui],
                        [
                            (
                                L4[ui][tj],
                                U[nxt][tj],
                                gh_tag if (ui == 0 and tj == 0) else f"dec_b{branch_idx}_h{h}_{ui}_{tj}",
                            )
                            for tj in range(4)
                        ],
                        rng,
                    )
                )

        # Terminal layer hops: all 4 nodes (including e_k) point to 4 fresh leaves
        for ui in range(4):
            edge_tuples.extend(
                _assign_four_relations(
                    U[hops][ui],
                    [(None, _take1(), f"term_b{branch_idx}_{ui}_{li}") for li in range(4)],
                    rng,
                )
            )

    elif topology_family == "cross_hop_merge_dag":
        # Width-3 K_{3,3} core + symmetric cross-hop skip-bridge nodes `m`:
        #   U[h] = [e_nodes[h], a_h, b_h] for h = 1..hops
        #   Layer 0: e_0 -> U[1] (3 nodes) + skip-bridge m_0
        #     - if hops >= 3: m_0 -> U[3] (true length-2 skip into hop 3!) + 1 fresh leaf
        #     - if hops == 2: m_0 -> U[2] (parallel bypass of U[1]) + 1 fresh leaf
        #   Layers 1..hops-2: every u in U[h] -> U[h+1] (3 nodes) + skip-bridge m_h,
        #     where m_h -> U[h+2] (3 nodes) + 1 fresh leaf
        #   Layer hops-1: every u in U[hops-1] -> U[hops] (3 nodes) + 1 fresh leaf
        #   Layer hops: every u in U[hops] -> 4 fresh leaves
        U = {h: [e_nodes[h], _take1(), _take1()] for h in range(1, hops + 1)}
        m0 = _take1()
        m_bridges: dict[int, str] = {h: _take1() for h in range(1, hops - 1)}

        # Layer 0
        g0_tag = f"gold_b{branch_idx}_h0"
        hop_tags.append(g0_tag)
        hop_answers.append(e_nodes[1])
        edge_tuples.extend(
            _assign_four_relations(
                e_nodes[0],
                [
                    (rels[0], U[1][0], g0_tag),
                    (None, U[1][1], f"ext_b{branch_idx}_h0_1"),
                    (None, U[1][2], f"ext_b{branch_idx}_h0_2"),
                    (None, m0, f"skip_b{branch_idx}_m0"),
                ],
                rng,
            )
        )
        m0_target_layer = 3 if hops >= 3 else 2
        # Assign rels[m0_target_layer - 1] to the leaf so U[m0_target_layer] keeps exact (1,1,1) incoming bias-free counts!
        m0_leaf_rel = rels[m0_target_layer - 1]
        edge_tuples.extend(
            _assign_four_relations(
                m0,
                [
                    (None, U[m0_target_layer][0], f"skip_b{branch_idx}_m0_to_e"),
                    (None, U[m0_target_layer][1], f"skip_b{branch_idx}_m0_to_a"),
                    (None, U[m0_target_layer][2], f"skip_b{branch_idx}_m0_to_b"),
                    (m0_leaf_rel, _take1(), f"skip_b{branch_idx}_m0_lf"),
                ],
                rng,
            )
        )

        # Layers 1..hops-1 (exact 3x3 Latin-square bijective transitions on U[h] -> U[h+1]!)
        for h in range(1, hops):
            nxt = h + 1
            gh_tag = f"gold_b{branch_idx}_h{h}"
            hop_tags.append(gh_tag)
            hop_answers.append(e_nodes[nxt])
            has_bridge = h in m_bridges
            # Pick uniform 4th relation != rels[h] shared across all 3 nodes of U[h] (S_3 symmetry)
            r_fourth = rng.choice([r for r in _RELATIONS if r != rels[h]])
            rem_rels = [r for r in _RELATIONS if r != r_fourth]
            L3 = _sample_latin_square_3x3(rels[h], rem_rels, rng)
            for ui in range(3):
                fourth = m_bridges[h] if has_bridge else _take1()
                forced_list: list[tuple[str | None, str, str]] = [
                    (L3[ui][0], U[nxt][0], gh_tag if ui == 0 else f"dec_b{branch_idx}_h{h}_{ui}_0"),
                    (L3[ui][1], U[nxt][1], f"dec_b{branch_idx}_h{h}_{ui}_1"),
                    (L3[ui][2], U[nxt][2], f"dec_b{branch_idx}_h{h}_{ui}_2"),
                    (r_fourth, fourth, f"dec_b{branch_idx}_h{h}_{ui}_4"),
                ]
                edge_tuples.extend(_assign_four_relations(U[h][ui], forced_list, rng))
            if has_bridge:
                mh = m_bridges[h]
                tgt_l = h + 2
                # Assign rels[tgt_l - 1] to the leaf so U[tgt_l] has exact (1,1,1) incoming rels[tgt_l - 1] edges!
                mh_leaf_rel = rels[tgt_l - 1]
                edge_tuples.extend(
                    _assign_four_relations(
                        mh,
                        [
                            (None, U[tgt_l][0], f"skip_b{branch_idx}_m{h}_to_e"),
                            (None, U[tgt_l][1], f"skip_b{branch_idx}_m{h}_to_a"),
                            (None, U[tgt_l][2], f"skip_b{branch_idx}_m{h}_to_b"),
                            (mh_leaf_rel, _take1(), f"skip_b{branch_idx}_m{h}_lf"),
                        ],
                        rng,
                    )
                )

        # Terminal layer hops
        for ui in range(3):
            edge_tuples.extend(
                _assign_four_relations(
                    U[hops][ui],
                    [(None, _take1(), f"term_b{branch_idx}_{ui}_{li}") for li in range(4)],
                    rng,
                )
            )

    else:
        # `cycles_and_merges` (100% OOD):
        #   Width-3 K_{3,3} core + skip-bridge m0 + symmetric directed cycle hubs c_h:
        #   - Layer 0: e_0 -> U[1] (3) + m0, where m0 -> U[3 if k>=3 else 2] (3) + e_0 (cycle!)
        #   - Layer 1: every u in U[1] -> U[2] (3) + e_0 (gold-incident 2-cycle e_0 <-> U[1]!)
        #   - Layers 2..hops-1: every u in U[h] -> U[h+1] (3) + cycle hub c_h,
        #       where c_h -> U[h-1] (3) + e_0 (gold-incident 3-cycles U[h-1] -> U[h] -> c_h -> U[h-1]!)
        #   - Layer hops: every u in U[hops] -> cycle hub c_{hops} + 3 fresh leaves,
        #       where c_{hops} -> U[hops-1] (3) + e_0
        U = {h: [e_nodes[h], _take1(), _take1()] for h in range(1, hops + 1)}
        m0 = _take1()
        c_hubs: dict[int, str] = {h: _take1() for h in range(2, hops + 1)}

        # Layer 0 + skip-bridge m0
        g0_tag = f"gold_b{branch_idx}_h0"
        hop_tags.append(g0_tag)
        hop_answers.append(e_nodes[1])
        edge_tuples.extend(
            _assign_four_relations(
                e_nodes[0],
                [
                    (rels[0], U[1][0], g0_tag),
                    (None, U[1][1], f"ext_b{branch_idx}_h0_1"),
                    (None, U[1][2], f"ext_b{branch_idx}_h0_2"),
                    (None, m0, f"skip_b{branch_idx}_m0"),
                ],
                rng,
            )
        )
        m0_target_layer = 3 if hops >= 3 else 2
        m0_back_rel = rels[m0_target_layer - 1]
        edge_tuples.extend(
            _assign_four_relations(
                m0,
                [
                    (None, U[m0_target_layer][0], f"skip_b{branch_idx}_m0_to_e"),
                    (None, U[m0_target_layer][1], f"skip_b{branch_idx}_m0_to_a"),
                    (None, U[m0_target_layer][2], f"skip_b{branch_idx}_m0_to_b"),
                    (m0_back_rel, e_nodes[0], f"skip_b{branch_idx}_m0_cyc"),
                ],
                rng,
            )
        )

        # Layers 1..hops-1 (exact 3x3 Latin-square bijective transitions on U[h] -> U[h+1]!)
        for h in range(1, hops):
            nxt = h + 1
            gh_tag = f"gold_b{branch_idx}_h{h}"
            hop_tags.append(gh_tag)
            hop_answers.append(e_nodes[nxt])
            back_target = e_nodes[0] if h == 1 else c_hubs[h]
            r_fourth = rng.choice([r for r in _RELATIONS if r != rels[h]])
            rem_rels = [r for r in _RELATIONS if r != r_fourth]
            L3 = _sample_latin_square_3x3(rels[h], rem_rels, rng)
            for ui in range(3):
                forced_list = [
                    (L3[ui][0], U[nxt][0], gh_tag if ui == 0 else f"dec_b{branch_idx}_h{h}_{ui}_0"),
                    (L3[ui][1], U[nxt][1], f"dec_b{branch_idx}_h{h}_{ui}_1"),
                    (L3[ui][2], U[nxt][2], f"dec_b{branch_idx}_h{h}_{ui}_2"),
                    (r_fourth, back_target, f"cyc_b{branch_idx}_h{h}_{ui}"),
                ]
                edge_tuples.extend(_assign_four_relations(U[h][ui], forced_list, rng))

        # Cycle hubs c_2 .. c_{hops}: assign rels[prev - 1] to e_0 so U[prev] has exact (1,1,1) bias-free counts!
        for h in range(2, hops + 1):
            ch = c_hubs[h]
            prev = h - 1
            ch_e0_rel = rels[prev - 1]
            edge_tuples.extend(
                _assign_four_relations(
                    ch,
                    [
                        (None, U[prev][0], f"hub_b{branch_idx}_c{h}_to_e"),
                        (None, U[prev][1], f"hub_b{branch_idx}_c{h}_to_a"),
                        (None, U[prev][2], f"hub_b{branch_idx}_c{h}_to_b"),
                        (ch_e0_rel, e_nodes[0], f"hub_b{branch_idx}_c{h}_to_e0"),
                    ],
                    rng,
                )
            )

        # Terminal layer hops
        for ui in range(3):
            edge_tuples.extend(
                _assign_four_relations(
                    U[hops][ui],
                    [
                        (None, c_hubs[hops], f"term_b{branch_idx}_{ui}_cyc"),
                        (None, _take1(), f"term_b{branch_idx}_{ui}_1"),
                        (None, _take1(), f"term_b{branch_idx}_{ui}_2"),
                        (None, _take1(), f"term_b{branch_idx}_{ui}_3"),
                    ],
                    rng,
                )
            )

    used_entities = set(entity_slice[:ptr])
    facts = [(tag, f"\nThe {rel} of {src} is {dst}.\n") for tag, src, rel, dst in edge_tuples]
    path_str = ", ".join(rels)
    q_str = f"\n\nStart: {e_nodes[0]}. Path: {path_str}. Output one word only."

    return {
        "branch_idx": branch_idx,
        "graph_type": "chain_v2",
        "topology_family": topology_family,
        "hops": hops,
        "start_entity": e_nodes[0],
        "relations": rels,
        "chain_entities": e_nodes,
        "answer": e_nodes[-1],
        "hop_tags": hop_tags,
        "hop_answers": hop_answers,
        "q_str": q_str,
        "facts": facts,
        "edge_tuples": edge_tuples,
        "used_entities": used_entities,
        "entities_consumed": ptr,
    }


def build_disjoint_background_facts(
    target_total_facts: int,
    current_fact_count: int,
    entity_pool: Sequence[str],
    foreground_entities: set[str],
    allow_bg_cycles: bool,
    rng: random.Random,
) -> tuple[list[tuple[str, str]], set[str]]:
    """Pad graph to `target_total_facts` using strictly non-foreground entities (`0` collisions!)."""
    needed = target_total_facts - current_fact_count
    assert needed >= 0 and needed % 4 == 0, f"Invalid bg fact deficit: {needed}"
    n_bg_srcs = needed // 4
    if n_bg_srcs == 0:
        return [], set()

    bg_pool = [e for e in entity_pool if e not in foreground_entities]
    assert len(bg_pool) >= n_bg_srcs + 8, (
        f"Not enough disjoint bg entities: {len(bg_pool)} for {n_bg_srcs} sources"
    )
    bg_srcs = rng.sample(bg_pool, n_bg_srcs)
    bg_src_set = set(bg_srcs)
    bg_targs = [e for e in bg_pool if e not in bg_src_set]
    assert len(bg_targs) >= 4

    bg_facts: list[tuple[str, str]] = []
    bg_used: set[str] = set(bg_srcs)

    for si, src in enumerate(bg_srcs):
        chosen_targs: list[str] = []
        if allow_bg_cycles:
            cand_chain = [s for s in bg_srcs if s != src]
        else:
            cand_chain = bg_srcs[si + 1 :]
        n_chain = min(2, len(cand_chain))
        if n_chain > 0:
            chosen_targs.extend(rng.sample(cand_chain, n_chain))
        n_leaf = 4 - len(chosen_targs)
        chosen_targs.extend(rng.sample(bg_targs, n_leaf))
        rng.shuffle(chosen_targs)
        bg_used.update(chosen_targs)
        for ri, rel in enumerate(_RELATIONS):
            bg_facts.append((f"bg_{si}_{ri}", f"\nThe {rel} of {src} is {chosen_targs[ri]}.\n"))

    assert bg_used.isdisjoint(foreground_entities), "Background collided with foreground entities!"
    return bg_facts, bg_used


def build_regular_k44_torus_subgraph(
    branch_idx: int,
    hops: int,
    entity_slice: Sequence[str],
    rng: random.Random,
) -> dict[str, Any]:
    """Build one ZERO-LEAF regular `K_{4,4}` Latin-Square Torus (`out_deg == 4, in_deg == 4` on every node).

    Foreground layers `U_0 -> U_1 -> ... -> U_k -> U_0` (`k in {2, 3, 4}`, `k + 1 >= 3` disjoint layers of 4):
      - Every layer transition `U_h -> U_{(h+1) % (k+1)}` is a complete bipartite `K_{4,4}` with edge
        labels forming a uniform `4x4` Latin square over `_RELATIONS`.
      - For `h = 0..k-1`, `L4[0][0] == rels[h]` connects `e_h = U_h[0]` to `e_{h+1} = U_{h+1}[0]`.
      - Wrap-around `U_k -> U_0` uses a uniform `4x4` Latin square so EVERY node (including `e_0..e_k`)
        has exact `out_deg == 4`, `in_deg == 4`, zero leaves, and exact `1/4 = 0.25` walk-count
        posterior under ANY proper subset of relations (`none`, `hop0_only`, `last1`, `last2`, `drop_j`).
    """
    assert 2 <= hops <= 4, f"regular_k44_torus expects hops in [2, 4], got {hops}"
    ptr = 0

    def _take1() -> str:
        nonlocal ptr
        assert ptr < len(entity_slice), f"Entity slice exhausted at {ptr}/{len(entity_slice)}"
        val = entity_slice[ptr]
        ptr += 1
        return val

    rels = [rng.choice(_RELATIONS) for _ in range(hops)]
    U: dict[int, list[str]] = {h: [_take1(), _take1(), _take1(), _take1()] for h in range(hops + 1)}
    e_nodes = [U[h][0] for h in range(hops + 1)]

    edge_tuples: list[tuple[str, str, str, str]] = []
    hop_tags: list[str] = []
    hop_answers: list[str] = []

    # Forward layers 0..hops-1: Latin-square K_{4,4} bijections
    for h in range(hops):
        nxt = h + 1
        gh_tag = f"gold_b{branch_idx}_h{h}"
        hop_tags.append(gh_tag)
        hop_answers.append(e_nodes[nxt])
        L4 = _sample_latin_square_4x4(rels[h], rng)
        for ui in range(4):
            edge_tuples.extend(
                _assign_four_relations(
                    U[h][ui],
                    [
                        (
                            L4[ui][tj],
                            U[nxt][tj],
                            gh_tag if (ui == 0 and tj == 0) else f"tor_b{branch_idx}_h{h}_{ui}_{tj}",
                        )
                        for tj in range(4)
                    ],
                    rng,
                )
            )

    # Wrap-around layer hops -> 0: Latin-square K_{4,4} bijection (zero leaves!)
    L4_wrap = _sample_latin_square_4x4(rng.choice(_RELATIONS), rng)
    for ui in range(4):
        edge_tuples.extend(
            _assign_four_relations(
                U[hops][ui],
                [
                    (L4_wrap[ui][tj], U[0][tj], f"wrap_b{branch_idx}_{ui}_{tj}")
                    for tj in range(4)
                ],
                rng,
            )
        )

    used_entities = set(entity_slice[:ptr])
    assert len(used_entities) == 4 * (hops + 1)
    assert len(edge_tuples) == 16 * (hops + 1)
    facts = [(tag, f"\nThe {rel} of {src} is {dst}.\n") for tag, src, rel, dst in edge_tuples]
    path_str = ", ".join(rels)
    q_str = f"\n\nStart: {e_nodes[0]}. Path: {path_str}. Output one word only."

    return {
        "branch_idx": branch_idx,
        "graph_type": "regular_torus_v1",
        "topology_family": REGULAR_TORUS_FAMILY,
        "hops": hops,
        "start_entity": e_nodes[0],
        "relations": rels,
        "chain_entities": e_nodes,
        "answer": e_nodes[-1],
        "hop_tags": hop_tags,
        "hop_answers": hop_answers,
        "q_str": q_str,
        "facts": facts,
        "edge_tuples": edge_tuples,
        "used_entities": used_entities,
        "entities_consumed": ptr,
    }


def build_disjoint_4regular_background_facts(
    target_total_facts: int,
    current_fact_count: int,
    entity_pool: Sequence[str],
    foreground_entities: set[str],
    rng: random.Random,
) -> tuple[list[tuple[str, str]], set[str]]:
    """Pad graph to `target_total_facts` using disjoint 4-regular Latin-Square `K_{4,4}` torus components.

    Guarantees EVERY background node has exact `out_deg == 4`, `in_deg == 4`, zero self-loops,
    zero duplicate `(src, rel)`, zero `out_deg == 0` leaves, and `0` foreground collisions.
    """
    needed = target_total_facts - current_fact_count
    assert needed >= 0 and needed % 16 == 0, f"Invalid 4-regular bg fact deficit: {needed}"
    if needed == 0:
        return [], set()

    n_bg_nodes = needed // 4
    n_layers = n_bg_nodes // 4
    assert n_layers >= 3, f"Need >= 3 layers for 4-regular torus bg, got {n_layers}"

    bg_pool = [e for e in entity_pool if e not in foreground_entities]
    assert len(bg_pool) >= n_bg_nodes, (
        f"Not enough disjoint bg entities: {len(bg_pool)} for {n_bg_nodes} nodes"
    )
    bg_nodes = rng.sample(bg_pool, n_bg_nodes)
    bg_used = set(bg_nodes)

    # Partition n_layers into cycle lengths in {3, 4, 5} matching foreground torus cycle sizes
    comp_lengths: list[int] = []
    rem = n_layers
    while rem >= 8:
        L = rng.choice((3, 4, 5))
        comp_lengths.append(L)
        rem -= L
    if rem in (3, 4, 5):
        comp_lengths.append(rem)
    elif rem == 6:
        comp_lengths.extend([3, 3])
    elif rem == 7:
        comp_lengths.extend([3, 4])
    else:
        raise AssertionError(f"Unexpected remainder layers={rem}")
    assert sum(comp_lengths) == n_layers

    bg_facts: list[tuple[str, str]] = []
    node_ptr = 0
    for ci, L in enumerate(comp_lengths):
        layers = [bg_nodes[node_ptr + 4 * li : node_ptr + 4 * (li + 1)] for li in range(L)]
        node_ptr += 4 * L
        for li in range(L):
            nxt = (li + 1) % L
            L4 = _sample_latin_square_4x4(rng.choice(_RELATIONS), rng)
            for ui in range(4):
                src = layers[li][ui]
                for tj in range(4):
                    rel = L4[ui][tj]
                    dst = layers[nxt][tj]
                    bg_facts.append((f"bg_c{ci}_l{li}_{ui}_{tj}", f"\nThe {rel} of {src} is {dst}.\n"))

    assert node_ptr == n_bg_nodes
    assert len(bg_facts) == needed
    assert bg_used.isdisjoint(foreground_entities), "Background collided with foreground entities!"
    return bg_facts, bg_used


def make_k24_reg_schedule(n_rows: int, rng: random.Random) -> list[int]:
    """Exact `40% k=2 : 35% k=3 : 25% k=4` hop schedule (`160/140/100` for `n=400`)."""
    n2 = round(n_rows * 0.40)
    n3 = round(n_rows * 0.35)
    n4 = n_rows - n2 - n3
    sched = [2] * n2 + [3] * n3 + [4] * n4
    assert len(sched) == n_rows
    rng.shuffle(sched)
    return sched


# ==============================================================================
# Gate 4b Independent Topology Auditor (Including Opus #96 Lane & Conditional-1-WL Checks!)
# ==============================================================================


def parse_facts_from_text(text: str) -> list[tuple[str, str, str]]:
    """Parse `(src, rel, dst)` triples directly from decoded document text."""
    return [(m.group(2), m.group(1), m.group(3)) for m in FACT_LINE_RE.finditer(text)]


def _has_directed_cycle(nodes: set[str], out_adj: dict[str, set[str]]) -> bool:
    """Exact Kahn's topological sort cycle detector over directed graph `(nodes, out_adj)`."""
    in_deg: dict[str, int] = {u: 0 for u in nodes}
    for u, nbrs in out_adj.items():
        for v in nbrs:
            in_deg[v] = in_deg.get(v, 0) + 1
            if u not in in_deg:
                in_deg[u] = 0
    q = deque([u for u, d in in_deg.items() if d == 0])
    visited = 0
    while q:
        u = q.popleft()
        visited += 1
        for v in out_adj.get(u, ()):
            in_deg[v] -= 1
            if in_deg[v] == 0:
                q.append(v)
    return visited < len(in_deg)


def _node_lies_on_directed_cycle(start: str, out_adj: dict[str, set[str]]) -> bool:
    """Return True iff `start` has a non-empty directed path back to `start`."""
    seen: set[str] = set()
    q = deque(out_adj.get(start, ()))
    while q:
        u = q.popleft()
        if u == start:
            return True
        if u in seen:
            continue
        seen.add(u)
        for v in out_adj.get(u, ()):
            if v == start:
                return True
            if v not in seen:
                q.append(v)
    return False


def _has_walk_of_length(start: str, length: int, out_adj: dict[str, set[str]]) -> bool:
    """Return True iff there exists a directed walk of exact length `length` starting at `start`."""
    if length <= 0:
        return True
    frontier = {start}
    for _ in range(length):
        nxt: set[str] = set()
        for u in frontier:
            nxt.update(out_adj.get(u, ()))
        if not nxt:
            return False
        frontier = nxt
    return True


def _compute_wl_colors_anchored(
    nodes: set[str],
    out_adj: dict[str, set[str]],
    anchor_nodes: Sequence[str],
    max_iters: int = 32,
) -> dict[str, int]:
    """Run exact 1-WL directed color refinement with distinct initial colors for `anchor_nodes`."""
    in_adj: dict[str, set[str]] = defaultdict(set)
    for u in nodes:
        for v in out_adj.get(u, ()):
            if v in nodes:
                in_adj[v].add(u)

    anchor_map = {a: idx + 1 for idx, a in enumerate(anchor_nodes)}
    colors: dict[str, int] = {u: anchor_map.get(u, 0) for u in nodes}
    sorted_nodes = sorted(nodes)
    for _ in range(max_iters):
        sig_to_id: dict[Any, int] = {}
        new_colors: dict[str, int] = {}
        for u in sorted_nodes:
            out_mult = tuple(sorted(colors[v] for v in out_adj.get(u, ()) if v in nodes))
            in_mult = tuple(sorted(colors[p] for p in in_adj.get(u, ())))
            sig = (colors[u], out_mult, in_mult)
            cid = sig_to_id.get(sig)
            if cid is None:
                cid = len(sig_to_id)
                sig_to_id[sig] = cid
            new_colors[u] = cid
        if len(set(new_colors.values())) == len(set(colors.values())):
            pairs = {(colors[u], new_colors[u]) for u in sorted_nodes}
            if len(pairs) == len(set(colors.values())):
                return new_colors
        colors = new_colors
    return colors


def _shortest_distances(start: str, out_adj: dict[str, set[str]]) -> dict[str, int]:
    """Unweighted BFS shortest directed distance from `start`."""
    dist: dict[str, int] = {start: 0}
    q = deque([start])
    while q:
        u = q.popleft()
        d = dist[u]
        for v in out_adj.get(u, ()):
            if v not in dist:
                dist[v] = d + 1
                q.append(v)
    return dist


def audit_graph_topology(
    facts_triples: Sequence[tuple[str, str, str]],
    start_entity: str,
    relations: Sequence[str],
    expected_answer: str,
    foreground_entities: set[str] | None = None,
    bg_entities: set[str] | None = None,
) -> dict[str, Any]:
    """Run full Gate 4b audit directly on parsed `(src, rel, dst)` fact triples.

    Includes:
      1. Relation-path uniqueness (`100%`, zero duplicate `(u, r)`).
      2. Extending decoys per hop `h = 0..k-1` (`>= 2` decoys extending `>= k - h` remaining hops).
      3. Unlabeled length-k walk-pruning solvability (Opus v1 Gate 4b).
      4. Unconditional 1-WL anchored at `e_0`.
      5. **Opus #96 `H1` / `H2` attacks**:
         - `opus_h1_hop0_lane_walk_solvable`: read relation ONLY at hop 0, then follow unique child
           with `in_deg == 1 and out_deg > 0`.
         - `degree_sig_hop0_walk_solvable`: read relation ONLY at hop 0, then follow unique child
           matching `e_{h+1}`'s `(in_deg, out_deg)` signature!
         - `opus_h2_frac_hops_needing_relation`: fraction of hops `0..k-1` where `e_{h+1}` is NOT
           uniquely determined by `(in_deg == 1, out_deg > 0)` (exact Opus `v2_lane_shortcut.py`).
         - `degree_sig_frac_hops_needing_relation`: fraction of hops `0..k-1` where `>= 2` children
           of `e_h` share `e_{h+1}`'s exact `(in_deg, out_deg)` signature!
      6. **Prefix-Conditional 1-WL (strongest Gate 4b test per #96)**:
         - For EVERY hop `h = 0..k-1`, anchor ALL known prefix nodes `{e_0, ..., e_h}` with
           distinct initial colors, run exact 1-WL to convergence, and count how many children of
           `e_h` share `e_{h+1}`'s exact 1-WL color!
         - `prefix_cond_wl_any_hop_solvable`: True iff ANY hop `h in 0..k-1` has class size == 1.
         - `prefix_cond_wl_frac_hops_needing_relation`: fraction of hops with class size >= 2.
      7. Structural checks: `has_gold_merge`, `has_skip_hop_merge`, `has_cycle_full_graph`,
         `has_gold_incident_cycle`, `accidental_bg_collisions`.
    """
    k = len(relations)
    rel_map: dict[tuple[str, str], list[str]] = defaultdict(list)
    out_adj: dict[str, set[str]] = defaultdict(set)
    in_deg_full: Counter[str] = Counter()
    all_nodes: set[str] = set()

    for u, r, v in facts_triples:
        rel_map[(u, r)].append(v)
        out_adj[u].add(v)
        in_deg_full[v] += 1
        all_nodes.add(u)
        all_nodes.add(v)

    dup_src_rel = sum(1 for vs in rel_map.values() if len(vs) > 1)

    # 1. Trace relation-unique gold chain
    cur = start_entity
    gold_nodes = [start_entity]
    relation_unique_valid = (dup_src_rel == 0)
    for r in relations:
        cands = rel_map.get((cur, r), [])
        if len(cands) != 1:
            relation_unique_valid = False
            break
        cur = cands[0]
        gold_nodes.append(cur)
    if relation_unique_valid and cur != expected_answer:
        relation_unique_valid = False

    gold_out_degs = [len(out_adj.get(u, ())) for u in gold_nodes[:-1]]
    gold_answer_out_deg = len(out_adj.get(gold_nodes[-1], ())) if len(gold_nodes) == k + 1 else 0

    # 2. Extending decoys at every gold hop h = 0..k-1
    ext_strict_per_hop: list[int] = []
    ext_inclusive_per_hop: list[int] = []
    if len(gold_nodes) == k + 1:
        for h in range(k):
            u = gold_nodes[h]
            r_gold = relations[h]
            rem_strict = k - h
            rem_incl = max(0, k - h - 1)
            c_strict = 0
            c_incl = 0
            for r_alt in _RELATIONS:
                if r_alt == r_gold:
                    continue
                for v in rel_map.get((u, r_alt), []):
                    if _has_walk_of_length(v, rem_strict, out_adj):
                        c_strict += 1
                    if _has_walk_of_length(v, rem_incl, out_adj):
                        c_incl += 1
            ext_strict_per_hop.append(c_strict)
            ext_inclusive_per_hop.append(c_incl)

    # 3. Unlabeled walk-pruning Gate 4b: W_0 .. W_k
    fwd: list[set[str]] = [{start_entity}]
    for _ in range(k):
        nxt: set[str] = set()
        for u in fwd[-1]:
            nxt.update(out_adj.get(u, ()))
        fwd.append(nxt)

    viable: list[set[str]] = [set() for _ in range(k + 1)]
    viable[k] = set(fwd[k])
    for h in range(k - 1, -1, -1):
        v_nxt = viable[h + 1]
        viable[h] = {u for u in fwd[h] if any(v in v_nxt for v in out_adj.get(u, ()))}

    w_sizes = [len(viable[h]) for h in range(1, k + 1)]
    inter_sizes = w_sizes[:-1]
    topology_walk_determines_all_inter = bool(inter_sizes and all(s == 1 for s in inter_sizes))
    topology_walk_determines_any_inter = bool(inter_sizes and any(s == 1 for s in inter_sizes))
    topology_walk_determines_answer = (len(viable[k]) == 1)

    stepwise_unique_hops = 0
    if len(gold_nodes) == k + 1 and k >= 2:
        for h in range(k - 1):
            u = gold_nodes[h]
            viable_nbrs = [v for v in out_adj.get(u, ()) if v in viable[h + 1]]
            if len(viable_nbrs) == 1:
                stepwise_unique_hops += 1
    topology_stepwise_determines_all_inter = (k >= 2 and stepwise_unique_hops == k - 1)

    # Reachable subgraph from start_entity
    reachable: set[str] = set()
    dq = deque([start_entity])
    while dq:
        u = dq.popleft()
        if u in reachable:
            continue
        reachable.add(u)
        for v in out_adj.get(u, ()):
            if v not in reachable:
                dq.append(v)

    # 4. Unconditional 1-WL anchored at {e_0}
    wl0_colors = _compute_wl_colors_anchored(reachable, out_adj, [start_entity])
    wl_unique_inter = False
    wl_all_inter_unique = bool(len(gold_nodes) == k + 1 and k >= 2)
    wl_unique_answer = False
    wl_gold_class_sizes: list[int] = []
    if len(gold_nodes) == k + 1:
        for h in range(1, k + 1):
            g_col = wl0_colors.get(gold_nodes[h])
            same_col = sum(1 for u in viable[h] if wl0_colors.get(u) == g_col)
            wl_gold_class_sizes.append(same_col)
            if h < k:
                if same_col == 1:
                    wl_unique_inter = True
                else:
                    wl_all_inter_unique = False
            else:
                wl_unique_answer = (same_col == 1)

    # 5. Opus #96 H1/H2 lane-walk & generalized (in_deg, out_deg) signature attacks
    opus_h1_ok = False
    opus_h2_need = 1  # hop 0 always read in H1/H2
    deg_sig_hop0_ok = False
    deg_sig_need = 0
    if len(gold_nodes) == k + 1:
        # Exact Opus H1/H2: read hop 0, then check unique child with in_deg==1 and out_deg>0
        cur_h1 = gold_nodes[1]
        h1_still_ok = True
        for h in range(1, k):
            lane = [d for d in out_adj.get(cur_h1, ()) if in_deg_full[d] == 1 and len(out_adj.get(d, ())) > 0]
            true_next = gold_nodes[h + 1]
            if len(lane) == 1:
                if lane[0] != true_next:
                    h1_still_ok = False
                cur_h1 = lane[0] if h1_still_ok else true_next
            else:
                h1_still_ok = False
                opus_h2_need += 1
                cur_h1 = true_next
        opus_h1_ok = bool(h1_still_ok and cur_h1 == gold_nodes[-1])

        # Generalized (in_deg, out_deg) signature check at EVERY hop h = 0..k-1
        deg_hop0_all_unique = True
        for h in range(k):
            u = gold_nodes[h]
            v_true = gold_nodes[h + 1]
            true_sig = (in_deg_full[v_true], len(out_adj.get(v_true, ())))
            same_sig = [d for d in out_adj.get(u, ()) if (in_deg_full[d], len(out_adj.get(d, ()))) == true_sig]
            if len(same_sig) >= 2:
                deg_sig_need += 1
                if h >= 1:
                    deg_hop0_all_unique = False
            # If len(same_sig) == 1, hop h is uniquely solvable by degree signature alone!
        deg_sig_hop0_ok = bool(k >= 2 and deg_hop0_all_unique)

    # 6. Prefix-Conditional 1-WL anchored at `{e_0, ..., e_h}` for EVERY hop h = 0..k-1
    #    Checks BOTH immediate next hop `e_{h+1}` among children of `e_h` AND EVERY remaining
    #    future hop `t = h+1..k` (including final answer `e_k`) among `viable[t]`!
    prefix_cond_wl_class_sizes: list[int] = []
    prefix_cond_wl_future_min_class = 999
    prefix_cond_wl_any_future_or_ans_solvable = False
    if len(gold_nodes) == k + 1:
        for h in range(k):
            c_h = wl0_colors if h == 0 else _compute_wl_colors_anchored(reachable, out_adj, gold_nodes[: h + 1])
            u = gold_nodes[h]
            v_true = gold_nodes[h + 1]
            t_col = c_h.get(v_true)
            same_col_children = sum(1 for d in out_adj.get(u, ()) if c_h.get(d) == t_col)
            prefix_cond_wl_class_sizes.append(same_col_children)
            for t in range(h + 1, k + 1):
                col_t = c_h.get(gold_nodes[t])
                cls_t = sum(1 for x in viable[t] if c_h.get(x) == col_t)
                prefix_cond_wl_future_min_class = min(prefix_cond_wl_future_min_class, cls_t)
                if cls_t == 1:
                    prefix_cond_wl_any_future_or_ans_solvable = True

    if prefix_cond_wl_future_min_class == 999:
        prefix_cond_wl_future_min_class = 0
    prefix_cond_wl_min_class = min(prefix_cond_wl_class_sizes) if prefix_cond_wl_class_sizes else 0
    prefix_cond_wl_any_hop_solvable = any(c == 1 for c in prefix_cond_wl_class_sizes) or prefix_cond_wl_any_future_or_ans_solvable
    prefix_cond_wl_frac_needing_rel = (
        round(sum(1 for c in prefix_cond_wl_class_sizes if c >= 2) / max(1, k), 6)
    )

    # 7. Verifier #103 anti-coalescence / suffix-only / drop-hop shortcuts!
    #    Recover exact terminal layer candidate set U_k via pure unlabeled topology:
    #    nodes in fwd[k] with out_deg == 4 and >= 3 leaf children (out_deg == 0).
    uk_cands: set[str] = {
        u
        for u in fwd[k]
        if len(out_adj.get(u, ())) == 4
        and sum(1 for v in out_adj.get(u, ()) if len(out_adj.get(v, ())) == 0) >= 3
    }
    if not uk_cands and len(gold_nodes) == k + 1:
        uk_cands = {u for u in fwd[k] if len(out_adj.get(u, ())) == len(out_adj.get(gold_nodes[-1], ()))}

    def _trace_rel_seq(start_u: str, seq: Sequence[str]) -> str | None:
        node = start_u
        for rr in seq:
            cs = rel_map.get((node, rr), [])
            if len(cs) != 1:
                return None
            node = cs[0]
        return node

    def _is_unique_winner(counts: Counter[str], target_node: str) -> tuple[bool, float]:
        """Return `(strictly_unique_max_is_target, expected_tie_broken_acc)`."""
        if not counts:
            return False, 0.0
        mx = max(counts.values())
        winners = [u for u, c in counts.items() if c == mx]
        if target_node not in winners:
            return False, 0.0
        return (len(winners) == 1), 1.0 / len(winners)

    # 7a. Last-1-rel incoming count into U_k
    in_last_counts: Counter[str] = Counter({u: 0 for u in uk_cands})
    r_last = relations[-1]
    for u, r, v in facts_triples:
        if r == r_last and v in uk_cands:
            in_last_counts[v] += 1
    last_rel_unique, last_rel_acc = _is_unique_winner(in_last_counts, expected_answer)

    # 7b. Strict suffix-only last-m-rel (m=2 for k>=3, m=3 for k>=4) from ALL reachable out_deg==4 nodes
    reach_sources = [u for u in reachable if len(out_adj.get(u, ())) == 4]

    def _suffix_attack(m_len: int) -> tuple[bool, float]:
        if k <= m_len:
            return False, 0.0
        suf = relations[-m_len:]
        cnt: Counter[str] = Counter({u: 0 for u in uk_cands})
        for u in reach_sources:
            end = _trace_rel_seq(u, suf)
            if end in uk_cands:
                cnt[end] += 1
        return _is_unique_winner(cnt, expected_answer)

    suf2_unique, suf2_acc = _suffix_attack(2)
    suf3_unique, suf3_acc = _suffix_attack(3)

    # 7c. Drop-hop-0 (ignore r_0, follow r_1..r_{k-1} from all children of e_0, vote in U_k)
    drop0_cnt: Counter[str] = Counter()
    for c in out_adj.get(start_entity, ()):
        end = _trace_rel_seq(c, relations[1:])
        if end in uk_cands:
            drop0_cnt[end] += 1
    drop_hop0_unique, drop_hop0_acc = _is_unique_winner(drop0_cnt, expected_answer)

    # 7d. Drop-ANY-single-hop j in 0..k-1
    drop_any_hop_unique = False
    if len(gold_nodes) == k + 1:
        for j in range(k):
            dj_cnt: Counter[str] = Counter()
            for c in out_adj.get(gold_nodes[j], ()):
                end = _trace_rel_seq(c, relations[j + 1 :])
                if end in uk_cands:
                    dj_cnt[end] += 1
            uniq_j, _ = _is_unique_winner(dj_cnt, expected_answer)
            if uniq_j:
                drop_any_hop_unique = True
                break

    # 7e. Opus #105 Probabilistic Path-Count Posterior Gate 4b:
    #     For EVERY strict known-relation subset (`hop0_only`, `last1`, `last2` [k>=3],
    #     `last3` [k>=4], and `drop_single_hop j` for EVERY j in 0..k-1), compute the EXACT
    #     length-k walk-count posterior over U_k starting at e_0 and measure `|max_p - 1/|U_k||`.
    def _posterior_max_prob_dev(known_hops: set[int]) -> float:
        if not uk_cands:
            return 1.0
        dp: Counter[str] = Counter({start_entity: 1})
        for h_i in range(k):
            nxt_dp: Counter[str] = Counter()
            if h_i in known_hops:
                rh = relations[h_i]
                for u_n, c_n in dp.items():
                    for v_n in rel_map.get((u_n, rh), ()):
                        nxt_dp[v_n] += c_n
            else:
                for u_n, c_n in dp.items():
                    for v_n in out_adj.get(u_n, ()):
                        nxt_dp[v_n] += c_n
            dp = nxt_dp
        tot = sum(dp.get(u_k, 0) for u_k in uk_cands)
        if tot == 0:
            return 1.0
        max_p = max(dp.get(u_k, 0) for u_k in uk_cands) / tot
        return abs(max_p - (1.0 / len(uk_cands)))

    posterior_subsets: dict[str, set[int]] = {
        "none": set(),
        "hop0_only": {0},
        "last1": {k - 1},
    }
    if k >= 3:
        posterior_subsets["last2"] = {k - 2, k - 1}
    if k >= 4:
        posterior_subsets["last3"] = {k - 3, k - 2, k - 1}
    for j in range(k):
        posterior_subsets[f"drop_{j}"] = set(range(k)) - {j}

    posterior_max_dev_by_subset: dict[str, float] = {}
    posterior_drop_any_max_dev = 0.0
    for sname, kh in posterior_subsets.items():
        dev = _posterior_max_prob_dev(kh)
        if sname.startswith("drop_"):
            posterior_drop_any_max_dev = max(posterior_drop_any_max_dev, dev)
        else:
            posterior_max_dev_by_subset[sname] = dev
    posterior_max_dev_by_subset["drop_any"] = posterior_drop_any_max_dev
    posterior_overall_max_dev = max(posterior_max_dev_by_subset.values()) if posterior_max_dev_by_subset else 1.0
    posterior_exact_chance_pass = bool(posterior_overall_max_dev <= 1e-9)

    # 8. Structural checks: merges, skip-hop merges, cycles
    gold_set = set(gold_nodes)
    in_reach_adj: dict[str, set[str]] = defaultdict(set)
    for u in reachable:
        for v in out_adj.get(u, ()):
            in_reach_adj[v].add(u)

    has_gold_merge = any(
        any(p not in gold_set for p in in_reach_adj.get(gold_nodes[h], ()))
        for h in range(1, len(gold_nodes))
    )
    # Skip-hop merge: either shortest distance to some gold node e_j is strictly < j (skip-layer
    # shortcut!), OR (at k=2) e_2 has a parent m whose only parent is e_0 (parallel bridge bypass)
    dists = _shortest_distances(start_entity, out_adj)
    has_skip_hop_merge = False
    if len(gold_nodes) == k + 1:
        for h in range(2, k + 1):
            if dists.get(gold_nodes[h], h) < h:
                has_skip_hop_merge = True
                break
        if not has_skip_hop_merge and k == 2:
            # Check for bypass bridge: a parent of e_2 that is NOT a neighbor of e_1 and has in_deg==1 from e_0
            e0_children = out_adj.get(start_entity, set())
            e2_parents = in_reach_adj.get(gold_nodes[2], set())
            # In symmetric_k44_dag (k=2), all 4 parents of e_2 are in e0_children AND have identical out-neighbors;
            # in cross_hop_merge_dag (k=2), m0 connects to U_2 + 1 leaf while U_1 connects to U_2 + 1 leaf,
            # EXCEPT in cross_hop_merge_dag U_1 has size 3 (U_1 -> U_2) and m0 is NOT connected to by U_1, wait:
            # m0 has the exact same parent e_0 -> check if any parent of e_2 has NO edge to another node? No,
            # in cross_hop_merge_dag (k=2), U_2 has size 3 vs symmetric_k44_dag U_2 has size 4!
            if len(e2_parents & e0_children) == 4 and len(out_adj.get(gold_nodes[1], ())) == 4:
                common = set.intersection(*(out_adj.get(c, set()) for c in e0_children)) - {start_entity}
                if len(common) == 3:
                    has_skip_hop_merge = True

    has_cycle_full = _has_directed_cycle(all_nodes, out_adj)
    reach_out = {u: {v for v in out_adj.get(u, ()) if v in reachable} for u in reachable}
    has_cycle_reach = _has_directed_cycle(reachable, reach_out)
    has_gold_incident_cycle = any(_node_lies_on_directed_cycle(g, reach_out) for g in gold_nodes)

    accidental_bg_collisions = 0
    if foreground_entities is not None and bg_entities is not None:
        accidental_bg_collisions = len(foreground_entities.intersection(bg_entities))

    zero_out_deg_nodes_count = sum(1 for u in all_nodes if len(out_adj.get(u, ())) == 0)
    zero_in_deg_nodes_count = sum(1 for u in all_nodes if in_deg_full.get(u, 0) == 0)
    all_nodes_exact_4_regular = bool(
        all_nodes
        and all(len(out_adj.get(u, ())) == 4 and in_deg_full.get(u, 0) == 4 for u in all_nodes)
    )
    gold_nodes_distinct = (len(gold_nodes) == k + 1 and len(set(gold_nodes)) == k + 1)

    return {
        "relation_unique_valid": relation_unique_valid,
        "dup_src_rel_count": dup_src_rel,
        "gold_nodes_distinct": gold_nodes_distinct,
        "zero_out_deg_nodes_count": zero_out_deg_nodes_count,
        "zero_in_deg_nodes_count": zero_in_deg_nodes_count,
        "all_nodes_exact_4_regular": all_nodes_exact_4_regular,
        "gold_out_degs": gold_out_degs,
        "gold_answer_out_deg": gold_answer_out_deg,
        "min_extending_decoys_strict": min(ext_strict_per_hop) if ext_strict_per_hop else 0,
        "min_extending_decoys_inclusive": min(ext_inclusive_per_hop) if ext_inclusive_per_hop else 0,
        "extending_decoys_strict_per_hop": ext_strict_per_hop,
        "viable_walk_widths_h1_to_hk": w_sizes,
        "topology_walk_determines_all_inter": topology_walk_determines_all_inter,
        "topology_walk_determines_any_inter": topology_walk_determines_any_inter,
        "topology_stepwise_determines_all_inter": topology_stepwise_determines_all_inter,
        "topology_walk_determines_answer": topology_walk_determines_answer,
        "topology_wl_determines_all_inter": wl_all_inter_unique,
        "topology_wl_determines_any_inter": wl_unique_inter,
        "topology_wl_determines_answer": wl_unique_answer,
        "wl_gold_equiv_class_sizes": wl_gold_class_sizes,
        "opus_h1_hop0_lane_walk_solvable": opus_h1_ok,
        "opus_h2_frac_hops_needing_relation": round(opus_h2_need / max(1, k), 6),
        "degree_sig_hop0_walk_solvable": deg_sig_hop0_ok,
        "degree_sig_frac_hops_needing_relation": round(deg_sig_need / max(1, k), 6),
        "prefix_cond_wl_class_sizes": prefix_cond_wl_class_sizes,
        "prefix_cond_wl_min_class_size": prefix_cond_wl_min_class,
        "prefix_cond_wl_future_min_class_size": prefix_cond_wl_future_min_class,
        "prefix_cond_wl_any_hop_solvable": prefix_cond_wl_any_hop_solvable,
        "prefix_cond_wl_frac_hops_needing_relation": prefix_cond_wl_frac_needing_rel,
        "uk_cand_size": len(uk_cands),
        "last_rel_unique_solves": last_rel_unique,
        "last_rel_tie_acc": round(last_rel_acc, 6),
        "suffix_last2_unique_solves": suf2_unique,
        "suffix_last2_tie_acc": round(suf2_acc, 6),
        "suffix_last3_unique_solves": suf3_unique,
        "suffix_last3_tie_acc": round(suf3_acc, 6),
        "drop_hop0_unique_solves": drop_hop0_unique,
        "drop_hop0_tie_acc": round(drop_hop0_acc, 6),
        "drop_any_hop_unique_solves": drop_any_hop_unique,
        "posterior_max_prob_dev": posterior_overall_max_dev,
        "posterior_exact_chance_pass": posterior_exact_chance_pass,
        "posterior_dev_by_subset": posterior_max_dev_by_subset,
        "has_gold_merge": has_gold_merge,
        "has_skip_hop_merge": has_skip_hop_merge,
        "has_cycle_full_graph": has_cycle_full,
        "has_cycle_reachable": has_cycle_reach,
        "has_gold_incident_cycle": has_gold_incident_cycle,
        "accidental_bg_collisions": accidental_bg_collisions,
    }


# ==============================================================================
# Row Builders (A1 v2 4-Branch Forked Train Rows & VT-v2 ID/OOD Eval Rows)
# ==============================================================================


def build_a1_v2_train_row(
    row_idx: int,
    tok: PreTrainedTokenizerBase,
    train_entities: Sequence[str],
    pg19_pool: CleanHaystackPool,
    gh_pool: CleanHaystackPool,
    hops: int,
    topology_family: str,
    rng: random.Random,
    forbidden_rel_8tuples: set[tuple[str, ...]] | None = None,
) -> dict[str, Any]:
    """Build one 16K 64-aligned 4-branch forked `A1 v2` train row (strictly disjoint branches)."""
    assert topology_family in ("symmetric_k44_dag", "cross_hop_merge_dag")
    K = 4
    use_pg19 = rng.random() < 0.70
    pool = pg19_pool if use_pg19 else gh_pool
    doc_id, raw_hay = pool.sample_text_chars(min_chars=90_000, rng=rng)

    # Reserve plenty of distinct entities for 4 disjoint branches (max ~80 per branch at k=12 -> 120)
    per_branch_slice = 120
    sample_pool = rng.sample(list(train_entities), K * per_branch_slice)

    facts: list[tuple[str, str]] = []
    branch_specs: list[dict[str, Any]] = []
    foreground_entities: set[str] = set()

    for b in range(K):
        sl = sample_pool[b * per_branch_slice : (b + 1) * per_branch_slice]
        bspec = build_v2_branch_subgraph(
            branch_idx=b,
            hops=hops,
            topology_family=topology_family,
            entity_slice=sl,
            rng=rng,
            forbidden_rel_8tuples=forbidden_rel_8tuples,
        )
        facts.extend(bspec["facts"])
        foreground_entities.update(bspec["used_entities"])
        branch_specs.append(bspec)

    bg_facts, bg_used = build_disjoint_background_facts(
        target_total_facts=TOTAL_FACTS_PER_ROW,
        current_fact_count=len(facts),
        entity_pool=train_entities,
        foreground_entities=foreground_entities,
        allow_bg_cycles=False,
        rng=rng,
    )
    facts.extend(bg_facts)
    assert len(facts) == TOTAL_FACTS_PER_ROW
    rng.shuffle(facts)

    suffix_texts = [spec["q_str"] + ASSISTANT_PREFIX + spec["answer"] + IM_END for spec in branch_specs]
    suffix_lens = [len(tok.encode(st, add_special_tokens=False)) for st in suffix_texts]
    assert len(set(suffix_lens)) == 1, f"Branch suffix lens must match, got {suffix_lens}"
    suffix_tok_len = suffix_lens[0]

    target_doc_tokens = SEQ_LEN - suffix_tok_len
    body_text = ""
    rel_fact_spans: dict[str, tuple[int, int]] = {}
    opener_idx, opener_str, jitter_str, jitter_shift = 0, "", "", 0
    header = ""
    for pref_chars in (16_000, 10_000, 5_000, 2_500, 1_000, 0):
        body_text, rel_fact_spans = _embed_facts_in_haystack_text(
            facts, raw_hay, rng, target_prefix_chars=pref_chars
        )
        opener_idx, opener_str, jitter_str, jitter_shift = pick_opener_and_jitter(
            tok, body_text, rng, opener_idx=row_idx % len(NATURAL_OPENERS), target_shift=row_idx % 4
        )
        header = "<|im_start|>user\n" + opener_str + jitter_str
        prefix_plus_body = header + body_text
        if len(tok.encode(prefix_plus_body, add_special_tokens=False)) <= target_doc_tokens - 1400:
            break
    else:
        raise RuntimeError(f"A1V2_{row_idx}: facts alone exceeded safe prefix budget")

    p_len = len(tok.encode(header + body_text + "\n", add_special_tokens=False))
    tail_pad_raw = _ensure_enough_pad(
        tok, raw_hay[20_000:55_000], pool, target_doc_tokens - p_len, rng
    )
    full_text_0, full_ids_0 = trim_text_to_exact_tokens(
        tok, header + body_text + "\n", tail_pad_raw, suffix_texts[0], target_tokens=SEQ_LEN
    )
    doc_text = full_text_0[: len(full_text_0) - len(suffix_texts[0])]

    prompt_len = SEQ_LEN - 2
    s_k = compute_s_k(prompt_len, TAIL_WINDOW)
    s_fork = align64_floor(s_k)
    assert s_fork % 64 == 0

    doc_enc = tok(doc_text, add_special_tokens=False, return_offsets_mapping=True)
    doc_ids = doc_enc["input_ids"]
    doc_offsets = doc_enc["offset_mapping"]
    assert len(doc_ids) >= s_fork
    header_char_offset = len(header)
    max_legal_block = (s_k - W_LOCAL - 1) // R_BLOCK
    prefix_ids = doc_ids[:s_fork]

    parsed_triples = parse_facts_from_text(doc_text)
    assert len(parsed_triples) == TOTAL_FACTS_PER_ROW

    branches_out: list[dict[str, Any]] = []
    for b_idx, spec in enumerate(branch_specs):
        full_text_b = doc_text + suffix_texts[b_idx]
        full_ids_b = full_ids_0 if b_idx == 0 else tok.encode(full_text_b, add_special_tokens=False)
        assert len(full_ids_b) == SEQ_LEN
        assert full_ids_b[:s_fork] == prefix_ids
        assert tok.decode(full_ids_b) == full_text_b
        assert tok.decode(full_ids_b[-2:], skip_special_tokens=False) == spec["answer"] + IM_END

        branch_ids = full_ids_b[s_fork:]
        branch_labels = [-100] * (len(branch_ids) - 2) + branch_ids[-2:]

        hop_tok_spans: list[tuple[int, int]] = []
        for tag, hop_ans in zip(spec["hop_tags"], spec["hop_answers"]):
            rs, re_ = rel_fact_spans[tag]
            abs_s = header_char_offset + rs
            abs_e = header_char_offset + re_
            fact_txt = doc_text[abs_s:abs_e]
            a_rel_s, a_rel_e = find_answer_char_span_in_body(fact_txt, " " + hop_ans)
            ts, te = char_span_to_token_span(doc_offsets, abs_s + a_rel_s, abs_s + a_rel_e)
            assert te <= s_fork - W_LOCAL
            hop_tok_spans.append((ts, te))

        expand_r = 1 if len(hop_tok_spans) <= 5 else 0
        gold_blocks, hop_blocks = select_capped_gold_microblocks(
            hop_tok_spans, max_legal_block=max_legal_block, expand_radius=expand_r, cap=MAX_GOLD_BLOCKS
        )
        assert len(hop_blocks) == hops and all(len(hb) >= 1 for hb in hop_blocks)

        audit = audit_graph_topology(
            parsed_triples,
            start_entity=spec["start_entity"],
            relations=spec["relations"],
            expected_answer=spec["answer"],
            foreground_entities=foreground_entities,
            bg_entities=bg_used,
        )
        assert audit["relation_unique_valid"]
        assert audit["min_extending_decoys_strict"] >= 2
        assert not audit["topology_walk_determines_all_inter"]
        assert not audit["topology_wl_determines_any_inter"]
        assert not audit["opus_h1_hop0_lane_walk_solvable"]
        assert not audit["degree_sig_hop0_walk_solvable"]
        assert not audit["prefix_cond_wl_any_hop_solvable"]
        assert audit["prefix_cond_wl_min_class_size"] >= 3
        assert audit["degree_sig_frac_hops_needing_relation"] == 1.0
        assert not audit["last_rel_unique_solves"]
        assert not audit["drop_hop0_unique_solves"]
        assert not audit["drop_any_hop_unique_solves"]
        assert audit["posterior_exact_chance_pass"], (
            f"Posterior dev {audit['posterior_max_prob_dev']} > 1e-9: {audit['posterior_dev_by_subset']}"
        )
        assert not audit["has_cycle_full_graph"]
        assert audit["accidental_bg_collisions"] == 0

        branches_out.append(
            {
                "branch_idx": b_idx,
                "graph_type": "chain_v2",
                "topology_family": topology_family,
                "hops": hops,
                "start_entity": spec["start_entity"],
                "relations": spec["relations"],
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
                "topology_audit": audit,
                "operating_point_metadata": {
                    "seq_len": SEQ_LEN,
                    "target_budget_tokens": 128,
                    "oneshot_all_hop_coverage": None,
                },
            }
        )

    return {
        "row_id": f"A1V2_{row_idx:04d}",
        "bucket": "A1",
        "bucket_name": "synth_multihop_graph_v2",
        "is_forked": True,
        "seq_len": SEQ_LEN,
        "s_fork": s_fork,
        "num_branches": K,
        "num_competitor_facts": TOTAL_FACTS_PER_ROW,
        "topology_family": topology_family,
        "haystack_source": "pg19_train" if use_pg19 else "ghrepos_train",
        "haystack_doc_id": doc_id,
        "opener_id": opener_idx,
        "opener_str": opener_str,
        "jitter_str": jitter_str,
        "jitter_shift": jitter_shift,
        "prefix_ids": prefix_ids,
        "branches": branches_out,
    }


def build_vt_v2_eval_row(
    row_idx: int,
    split_name: str,
    tok: PreTrainedTokenizerBase,
    eval_entities: Sequence[str],
    pg19_val_pool: CleanHaystackPool,
    hops: int,
    topology_family: str,
    rng: random.Random,
    forbidden_rel_8tuples: set[tuple[str, ...]] | None = None,
) -> dict[str, Any]:
    """Build one independent 16K `VT-v2` eval row (ID or OOD) on `PG19 val` + `eval_entities`."""
    assert split_name in ("vt_v2_id", "vt_v2_ood")
    doc_id, raw_hay = pg19_val_pool.sample_text_chars(min_chars=90_000, rng=rng)

    fg_slice = rng.sample(list(eval_entities), 120)
    spec = build_v2_branch_subgraph(
        branch_idx=0,
        hops=hops,
        topology_family=topology_family,
        entity_slice=fg_slice,
        rng=rng,
        forbidden_rel_8tuples=forbidden_rel_8tuples,
    )
    facts = list(spec["facts"])
    foreground_entities = set(spec["used_entities"])

    allow_bg_cycles = (topology_family == "cycles_and_merges")
    bg_facts, bg_used = build_disjoint_background_facts(
        target_total_facts=TOTAL_FACTS_PER_ROW,
        current_fact_count=len(facts),
        entity_pool=eval_entities,
        foreground_entities=foreground_entities,
        allow_bg_cycles=allow_bg_cycles,
        rng=rng,
    )
    facts.extend(bg_facts)
    assert len(facts) == TOTAL_FACTS_PER_ROW
    rng.shuffle(facts)

    target = spec["answer"]
    suffix_text = spec["q_str"] + ASSISTANT_PREFIX + target + IM_END

    body_text = ""
    rel_spans: dict[str, tuple[int, int]] = {}
    op_idx, op_str, jit_str, shift = 0, "", "", 0
    header = ""
    for pref_chars in (16_000, 10_000, 5_000, 2_500, 1_000, 0):
        body_text, rel_spans = _embed_facts_in_haystack_text(
            facts, raw_hay, rng, target_prefix_chars=pref_chars
        )
        op_idx, op_str, jit_str, shift = pick_opener_and_jitter(
            tok, body_text, rng, opener_idx=row_idx % len(NATURAL_OPENERS), target_shift=row_idx % 4
        )
        header = "<|im_start|>user\n" + op_str + jit_str
        if len(tok.encode(header + body_text, add_special_tokens=False)) <= SEQ_LEN - 1400:
            break
    else:
        raise RuntimeError(f"{split_name}_{row_idx}: facts exceeded safe prefix budget")

    p_len = len(tok.encode(header + body_text + "\n", add_special_tokens=False))
    tail_pad = _ensure_enough_pad(tok, raw_hay[20_000:55_000], pg19_val_pool, SEQ_LEN - p_len, rng)
    full_text, full_ids = trim_text_to_exact_tokens(
        tok, header + body_text + "\n", tail_pad, suffix_text, target_tokens=SEQ_LEN
    )
    prompt_text = full_text[: len(full_text) - len(target + IM_END)]
    prompt_ids = tok.encode(prompt_text, add_special_tokens=False)
    assert full_ids[: len(prompt_ids)] == prompt_ids
    assert len(full_ids) == SEQ_LEN and len(prompt_ids) == SEQ_LEN - 2
    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids) :]

    s_k = compute_s_k(len(prompt_ids), TAIL_WINDOW)
    max_legal_block = (s_k - W_LOCAL - 1) // R_BLOCK

    enc = tok(full_text, add_special_tokens=False, return_offsets_mapping=True)
    offsets = enc["offset_mapping"]
    assert enc["input_ids"] == full_ids

    header_off = len(header)
    hop_tok_spans: list[tuple[int, int]] = []
    for tag, h_ans in zip(spec["hop_tags"], spec["hop_answers"]):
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
    assert len(hop_blocks) == hops and all(len(hb) >= 1 for hb in hop_blocks)

    parsed_triples = parse_facts_from_text(prompt_text)
    assert len(parsed_triples) == TOTAL_FACTS_PER_ROW
    audit = audit_graph_topology(
        parsed_triples,
        start_entity=spec["start_entity"],
        relations=spec["relations"],
        expected_answer=target,
        foreground_entities=foreground_entities,
        bg_entities=bg_used,
    )
    assert audit["relation_unique_valid"]
    assert audit["min_extending_decoys_strict"] >= 2
    assert not audit["topology_walk_determines_all_inter"]
    assert not audit["topology_wl_determines_any_inter"]
    assert not audit["opus_h1_hop0_lane_walk_solvable"]
    assert not audit["degree_sig_hop0_walk_solvable"]
    assert not audit["prefix_cond_wl_any_hop_solvable"]
    assert audit["prefix_cond_wl_min_class_size"] >= 3
    assert audit["degree_sig_frac_hops_needing_relation"] == 1.0
    assert not audit["last_rel_unique_solves"]
    assert not audit["drop_hop0_unique_solves"]
    assert not audit["drop_any_hop_unique_solves"]
    assert audit["posterior_exact_chance_pass"], (
        f"Posterior dev {audit['posterior_max_prob_dev']} > 1e-9: {audit['posterior_dev_by_subset']}"
    )
    assert audit["accidental_bg_collisions"] == 0
    if topology_family == "cycles_and_merges":
        assert audit["has_cycle_full_graph"] and audit["has_gold_incident_cycle"] and audit["has_gold_merge"]
    else:
        assert not audit["has_cycle_full_graph"]

    id_prefix = "EVAL_VTV2_ID" if split_name == "vt_v2_id" else "EVAL_VTV2_OOD"
    return {
        "row_id": f"{id_prefix}_{row_idx:04d}",
        "bucket": f"eval_{split_name}",
        "is_forked": False,
        "seq_len": SEQ_LEN,
        "prompt_len": len(prompt_ids),
        "s_k": s_k,
        "hops": hops,
        "num_competitor_facts": TOTAL_FACTS_PER_ROW,
        "topology_family": topology_family,
        "start_entity": spec["start_entity"],
        "relations": spec["relations"],
        "chain_entities": spec["chain_entities"],
        "question": spec["q_str"].strip(),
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
        "hop_answers": spec["hop_answers"],
        "topology_audit": audit,
        "operating_point_metadata": {
            "seq_len": SEQ_LEN,
            "target_budget_tokens": 128,
            "oneshot_all_hop_coverage": None,
        },
    }


# ==============================================================================
# Hop & Topology Schedule (30% k=2..4 : 50% k=5..8 : 20% k=9..12)
# ==============================================================================


def make_hop_and_topology_schedule(
    n_rows: int, mode: str, rng: random.Random
) -> list[tuple[int, str]]:
    """Build exact `30% (k=2..4) : 50% (k=5..8) : 20% (k=9..12)` hop + topology schedule.

    - `mode == "id"`: exact 75% `symmetric_k44_dag` + 25% `cross_hop_merge_dag`.
    - `mode == "ood"`: 100% `cycles_and_merges`.
    """
    n_short = round(n_rows * 0.30)
    n_mid = round(n_rows * 0.50)
    n_long = n_rows - n_short - n_mid

    def _spread(total: int, vals: Sequence[int]) -> list[int]:
        q, rem = divmod(total, len(vals))
        out: list[int] = []
        for i, v in enumerate(vals):
            out.extend([v] * (q + (1 if i < rem else 0)))
        return out

    hops_list = (
        _spread(n_short, (2, 3, 4))
        + _spread(n_mid, (5, 6, 7, 8))
        + _spread(n_long, (9, 10, 11, 12))
    )
    assert len(hops_list) == n_rows

    if mode == "ood":
        sched = [(h, "cycles_and_merges") for h in hops_list]
    elif mode == "id":
        target_merge = round(n_rows * 0.25)
        by_h: dict[int, int] = Counter(hops_list)
        merge_per_h: dict[int, int] = {h: c // 4 for h, c in by_h.items()}
        rem = target_merge - sum(merge_per_h.values())
        for h in sorted(by_h.keys(), key=lambda x: -(by_h[x] % 4)):
            if rem <= 0:
                break
            merge_per_h[h] += 1
            rem -= 1
        assert sum(merge_per_h.values()) == target_merge
        sched = []
        for h in sorted(by_h.keys()):
            nm = merge_per_h[h]
            nt = by_h[h] - nm
            sched.extend([(h, "symmetric_k44_dag")] * nt)
            sched.extend([(h, "cross_hop_merge_dag")] * nm)
    else:
        raise ValueError(f"Unknown schedule mode={mode}")

    rng.shuffle(sched)
    return sched


# ==============================================================================
# Multiprocessing Workers & Orchestrator
# ==============================================================================

_MP_SHARED: dict[str, Any] = {}
_MP_TOK: PreTrainedTokenizerBase | None = None


def _mp_worker_init() -> None:
    global _MP_TOK
    _MP_TOK = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)


def _worker_train(arg: tuple[int, int, str, int]) -> dict[str, Any]:
    idx, hops, topo, rseed = arg
    assert _MP_TOK is not None
    return build_a1_v2_train_row(
        idx,
        _MP_TOK,
        _MP_SHARED["train_entities"],
        _MP_SHARED["pg19_train_pool"],
        _MP_SHARED["gh_train_pool"],
        hops,
        topo,
        random.Random(rseed),
        forbidden_rel_8tuples=_MP_SHARED.get("forbidden_train_rel_8tuples"),
    )


def _worker_eval(arg: tuple[int, str, int, str, int]) -> dict[str, Any]:
    idx, split_name, hops, topo, rseed = arg
    assert _MP_TOK is not None
    return build_vt_v2_eval_row(
        idx,
        split_name,
        _MP_TOK,
        _MP_SHARED["eval_entities"],
        _MP_SHARED["pg19_val_pool"],
        hops,
        topo,
        random.Random(rseed),
        forbidden_rel_8tuples=_MP_SHARED.get("forbidden_rel_8tuples"),
    )


def _extract_rel_8tuples_from_p20_train(p20_train_path: Path) -> set[tuple[str, ...]]:
    out: set[tuple[str, ...]] = set()
    if not p20_train_path.exists():
        return out
    with p20_train_path.open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("bucket") == "A1":
                for br in r["branches"]:
                    if br.get("hops", 0) >= 8:
                        qm = re.search(r"Path:\s*([a-z,\s]+)\.", br.get("question", ""))
                        if qm:
                            rels = tuple(x.strip() for x in qm.group(1).split(","))
                            for i in range(max(0, len(rels) - 7)):
                                out.add(rels[i : i + 8])
    return out


def _extract_rel_8tuples_from_eval_files(eval_paths: Sequence[Path]) -> set[tuple[str, ...]]:
    out: set[tuple[str, ...]] = set()
    for ep in eval_paths:
        if not ep.exists():
            continue
        with ep.open("r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                rels = r.get("relations")
                if isinstance(rels, list) and len(rels) >= 8:
                    t = tuple(str(x).strip() for x in rels)
                    for i in range(len(t) - 7):
                        out.add(t[i : i + 8])
    return out


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def verify_and_write_manifest(
    out_dir: Path,
    vocab_path: Path,
    p20_dir: Path,
    seed: int,
    build_wall_sec: float,
    command_str: str,
) -> dict[str, Any]:
    """Independently verify Gates 1-4 + upgraded Gate 4b + 13-word cleanroom directly from disk."""
    t0 = time.monotonic()
    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    im_end_id = tok.encode(IM_END, add_special_tokens=False)[0]
    think_close_ids = tok.encode("<think>\n\n</think>\n\n", add_special_tokens=False)

    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    train_ent_set = set(vocab["train_entities"])
    eval_ent_set = set(vocab["eval_entities"])

    train_path = out_dir / "a1_v2_train_smoke.jsonl"
    id_path = out_dir / "vt_v2_id_400.jsonl"
    ood_path = out_dir / "vt_v2_ood_400.jsonl"

    def _audit_split_from_disk(
        path: Path, is_forked: bool, expected_ent_set: set[str], forbidden_ent_set: set[str]
    ) -> tuple[dict[str, Any], FastShingleIndex, FastShingleIndex]:
        doc_shingles = FastShingleIndex()
        full_shingles = FastShingleIndex()
        rows_n = 0
        items_n = 0
        hop_dist: Counter[int] = Counter()
        topo_dist: Counter[str] = Counter()
        clusters: set[str] = set()
        rel_unique_pass = 0
        walk_all_inter_solvable = 0
        walk_any_inter_solvable = 0
        stepwise_solvable = 0
        wl_all_inter_solvable = 0
        wl_any_inter_solvable = 0
        wl_ans_solvable = 0
        opus_h1_solvable = 0
        opus_h2_frac_sum = 0.0
        deg_sig_hop0_solvable = 0
        deg_sig_frac_sum = 0.0
        cond_wl_any_solvable = 0
        cond_wl_frac_sum = 0.0
        cond_wl_min_class_global = 999
        last_rel_uniq_cnt = 0
        last_rel_acc_sum = 0.0
        suf2_uniq_cnt = 0
        suf2_acc_sum = 0.0
        suf2_n = 0
        suf3_uniq_cnt = 0
        suf3_acc_sum = 0.0
        suf3_n = 0
        drop0_uniq_cnt = 0
        drop0_acc_sum = 0.0
        drop_any_uniq_cnt = 0
        posterior_pass_cnt = 0
        posterior_max_dev_global = 0.0
        min_ext_strict_pass = 0
        gold_merge_cnt = 0
        skip_merge_cnt = 0
        cycle_full_cnt = 0
        cycle_gold_cnt = 0
        bg_collision_cnt = 0
        mb_hops_verified = 0

        def _accum_audit(aud: dict[str, Any], bg_col: int) -> None:
            nonlocal rel_unique_pass, walk_all_inter_solvable, walk_any_inter_solvable
            nonlocal stepwise_solvable, wl_all_inter_solvable, wl_any_inter_solvable, wl_ans_solvable
            nonlocal opus_h1_solvable, opus_h2_frac_sum, deg_sig_hop0_solvable, deg_sig_frac_sum
            nonlocal cond_wl_any_solvable, cond_wl_frac_sum, cond_wl_min_class_global
            nonlocal last_rel_uniq_cnt, last_rel_acc_sum, suf2_uniq_cnt, suf2_acc_sum, suf2_n
            nonlocal suf3_uniq_cnt, suf3_acc_sum, suf3_n, drop0_uniq_cnt, drop0_acc_sum, drop_any_uniq_cnt
            nonlocal posterior_pass_cnt, posterior_max_dev_global
            nonlocal min_ext_strict_pass, gold_merge_cnt, skip_merge_cnt
            nonlocal cycle_full_cnt, cycle_gold_cnt, bg_collision_cnt
            rel_unique_pass += int(aud["relation_unique_valid"])
            walk_all_inter_solvable += int(aud["topology_walk_determines_all_inter"])
            walk_any_inter_solvable += int(aud["topology_walk_determines_any_inter"])
            stepwise_solvable += int(aud["topology_stepwise_determines_all_inter"])
            wl_all_inter_solvable += int(aud["topology_wl_determines_all_inter"])
            wl_any_inter_solvable += int(aud["topology_wl_determines_any_inter"])
            wl_ans_solvable += int(aud["topology_wl_determines_answer"])
            opus_h1_solvable += int(aud["opus_h1_hop0_lane_walk_solvable"])
            opus_h2_frac_sum += float(aud["opus_h2_frac_hops_needing_relation"])
            deg_sig_hop0_solvable += int(aud["degree_sig_hop0_walk_solvable"])
            deg_sig_frac_sum += float(aud["degree_sig_frac_hops_needing_relation"])
            cond_wl_any_solvable += int(aud["prefix_cond_wl_any_hop_solvable"])
            cond_wl_frac_sum += float(aud["prefix_cond_wl_frac_hops_needing_relation"])
            cond_wl_min_class_global = min(cond_wl_min_class_global, int(aud["prefix_cond_wl_min_class_size"]))
            last_rel_uniq_cnt += int(aud["last_rel_unique_solves"])
            last_rel_acc_sum += float(aud["last_rel_tie_acc"])
            k_aud = len(aud["extending_decoys_strict_per_hop"])
            if k_aud >= 3:
                suf2_n += 1
                suf2_uniq_cnt += int(aud["suffix_last2_unique_solves"])
                suf2_acc_sum += float(aud["suffix_last2_tie_acc"])
            if k_aud >= 4:
                suf3_n += 1
                suf3_uniq_cnt += int(aud["suffix_last3_unique_solves"])
                suf3_acc_sum += float(aud["suffix_last3_tie_acc"])
            drop0_uniq_cnt += int(aud["drop_hop0_unique_solves"])
            drop0_acc_sum += float(aud["drop_hop0_tie_acc"])
            drop_any_uniq_cnt += int(aud["drop_any_hop_unique_solves"])
            posterior_pass_cnt += int(aud["posterior_exact_chance_pass"])
            posterior_max_dev_global = max(posterior_max_dev_global, float(aud["posterior_max_prob_dev"]))
            min_ext_strict_pass += int(aud["min_extending_decoys_strict"] >= 2)
            gold_merge_cnt += int(aud["has_gold_merge"])
            skip_merge_cnt += int(aud["has_skip_hop_merge"])
            cycle_full_cnt += int(aud["has_cycle_full_graph"])
            cycle_gold_cnt += int(aud["has_gold_incident_cycle"])
            bg_collision_cnt += int(bg_col)

        with path.open("r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                rows_n += 1
                clusters.add(row.get("cluster_id") or row.get("haystack_doc_id", ""))

                if is_forked:
                    prefix_ids = row["prefix_ids"]
                    s_fork = row["s_fork"]
                    assert s_fork % 64 == 0 and len(prefix_ids) == s_fork
                    expected_h = tok.encode("<|im_start|>user\n" + row["opener_str"], add_special_tokens=False)
                    assert len(expected_h) == 6 and prefix_ids[:6] == expected_h
                    ptxt = tok.decode(prefix_ids, skip_special_tokens=False)
                    doc_shingles.add_text(ptxt)
                    full_shingles.add_text(_strip_chatml_tags(ptxt))
                    parsed_triples = parse_facts_from_text(ptxt)
                    assert len(parsed_triples) == TOTAL_FACTS_PER_ROW

                    for br in row["branches"]:
                        items_n += 1
                        k = br["hops"]
                        hop_dist[k] += 1
                        topo_dist[br["topology_family"]] += 1

                        full_ids = prefix_ids + br["branch_ids"]
                        assert len(full_ids) == SEQ_LEN
                        txt = tok.decode(full_ids, skip_special_tokens=False)
                        assert tok.encode(txt, add_special_tokens=False) == full_ids
                        btxt = tok.decode(br["branch_ids"], skip_special_tokens=False)
                        full_shingles.add_text(_strip_chatml_tags(btxt))

                        blabels = br["branch_labels"]
                        sup_ids = [t for t, l in zip(br["branch_ids"], blabels) if l != -100]
                        assert sup_ids[-1] == im_end_id and len(sup_ids) == 2
                        sup_txt = tok.decode(sup_ids, skip_special_tokens=False)
                        assert "Answer:" not in sup_txt and "Evidence:" not in sup_txt
                        first_sup = next(i for i, l in enumerate(blabels) if l != -100)
                        assert br["branch_ids"][first_sup - len(think_close_ids) : first_sup] == think_close_ids
                        assert all(l == -100 for l in blabels[:first_sup])

                        ents = set(br["chain_entities"])
                        assert ents.issubset(expected_ent_set) and ents.isdisjoint(forbidden_ent_set)

                        assert 1 <= len(br["gold_microblocks"]) <= MAX_GOLD_BLOCKS
                        max_legal_b = (br["s_k"] - W_LOCAL - 1) // R_BLOCK
                        assert len(br["gold_hop_microblocks"]) == k
                        for blks, h_ans in zip(br["gold_hop_microblocks"], br["hop_answers"]):
                            assert blks and all(1 <= b <= max_legal_b for b in blks)
                            tok_sl = [t for b in sorted(blks) for t in full_ids[b * R_BLOCK : (b + 1) * R_BLOCK]]
                            assert _norm_ans_str(h_ans) in _norm_ans_str(tok.decode(tok_sl, skip_special_tokens=False))
                            mb_hops_verified += 1

                        aud = audit_graph_topology(
                            parsed_triples,
                            start_entity=br["start_entity"],
                            relations=br["relations"],
                            expected_answer=br["answer"],
                        )
                        _accum_audit(aud, br["topology_audit"]["accidental_bg_collisions"])
                else:
                    items_n += 1
                    k = row["hops"]
                    hop_dist[k] += 1
                    topo_dist[row["topology_family"]] += 1

                    ids = row["input_ids"]
                    labels = row["labels"]
                    assert len(ids) == SEQ_LEN and len(labels) == SEQ_LEN
                    expected_h = tok.encode("<|im_start|>user\n" + row["opener_str"], add_special_tokens=False)
                    assert len(expected_h) == 6 and ids[:6] == expected_h
                    txt = tok.decode(ids, skip_special_tokens=False)
                    assert tok.encode(txt, add_special_tokens=False) == ids

                    sup_ids = [t for t, l in zip(ids, labels) if l != -100]
                    assert sup_ids[-1] == im_end_id and len(sup_ids) == 2
                    sup_txt = tok.decode(sup_ids, skip_special_tokens=False)
                    assert "Answer:" not in sup_txt and "Evidence:" not in sup_txt
                    first_sup = next(i for i, l in enumerate(labels) if l != -100)
                    assert ids[first_sup - len(think_close_ids) : first_sup] == think_close_ids
                    assert all(l == -100 for l in labels[:first_sup])

                    ents = set(row["chain_entities"])
                    assert ents.issubset(expected_ent_set) and ents.isdisjoint(forbidden_ent_set)

                    assert 1 <= len(row["gold_microblocks"]) <= MAX_GOLD_BLOCKS
                    max_legal_b = (row["s_k"] - W_LOCAL - 1) // R_BLOCK
                    assert len(row["gold_hop_microblocks"]) == k
                    for blks, h_ans in zip(row["gold_hop_microblocks"], row["hop_answers"]):
                        assert blks and all(1 <= b <= max_legal_b for b in blks)
                        tok_sl = [t for b in sorted(blks) for t in ids[b * R_BLOCK : (b + 1) * R_BLOCK]]
                        assert _norm_ans_str(h_ans) in _norm_ans_str(tok.decode(tok_sl, skip_special_tokens=False))
                        mb_hops_verified += 1

                    doc_only = txt.split("\n\nStart:", 1)[0]
                    doc_shingles.add_text(doc_only)
                    full_shingles.add_text(_strip_chatml_tags(txt))
                    parsed_triples = parse_facts_from_text(doc_only)
                    assert len(parsed_triples) == TOTAL_FACTS_PER_ROW

                    aud = audit_graph_topology(
                        parsed_triples,
                        start_entity=row["start_entity"],
                        relations=row["relations"],
                        expected_answer=row["answer"],
                    )
                    _accum_audit(aud, row["topology_audit"]["accidental_bg_collisions"])

        doc_shingles.finalize()
        full_shingles.finalize()

        def _rate(c: int) -> float:
            return round(c / max(1, items_n), 6)

        short_n = sum(v for k, v in hop_dist.items() if 2 <= k <= 4)
        mid_n = sum(v for k, v in hop_dist.items() if 5 <= k <= 8)
        long_n = sum(v for k, v in hop_dist.items() if 9 <= k <= 12)

        stats = {
            "rows": rows_n,
            "branches_or_items": items_n,
            "clusters": len(clusters),
            "hop_distribution": {str(k): int(v) for k, v in sorted(hop_dist.items())},
            "hop_bucket_fractions": {
                "k_2_to_4": round(short_n / max(1, items_n), 4),
                "k_5_to_8": round(mid_n / max(1, items_n), 4),
                "k_9_to_12": round(long_n / max(1, items_n), 4),
            },
            "topology_family_counts": dict(sorted(topo_dist.items())),
            "hop_microblocks_verified": mb_hops_verified,
            "gate_4b": {
                "relation_unique_valid_rate": _rate(rel_unique_pass),
                "min_2_extending_decoys_strict_rate": _rate(min_ext_strict_pass),
                "topology_walk_all_inter_solvable_rate": _rate(walk_all_inter_solvable),
                "topology_walk_any_inter_solvable_rate": _rate(walk_any_inter_solvable),
                "topology_stepwise_all_inter_solvable_rate": _rate(stepwise_solvable),
                "topology_wl_all_inter_solvable_rate": _rate(wl_all_inter_solvable),
                "topology_wl_any_inter_solvable_rate": _rate(wl_any_inter_solvable),
                "topology_wl_answer_solvable_rate": _rate(wl_ans_solvable),
                "opus_h1_hop0_lane_walk_solvable_rate": _rate(opus_h1_solvable),
                "opus_h2_mean_frac_hops_needing_relation": round(opus_h2_frac_sum / max(1, items_n), 6),
                "degree_sig_hop0_walk_solvable_rate": _rate(deg_sig_hop0_solvable),
                "degree_sig_mean_frac_hops_needing_relation": round(deg_sig_frac_sum / max(1, items_n), 6),
                "prefix_cond_wl_any_hop_solvable_rate": _rate(cond_wl_any_solvable),
                "prefix_cond_wl_mean_frac_hops_needing_relation": round(cond_wl_frac_sum / max(1, items_n), 6),
                "prefix_cond_wl_min_class_size_global": cond_wl_min_class_global,
                "last_rel_unique_solvable_rate": _rate(last_rel_uniq_cnt),
                "last_rel_mean_tie_acc": round(last_rel_acc_sum / max(1, items_n), 6),
                "suffix_last2_unique_solvable_rate": round(suf2_uniq_cnt / max(1, suf2_n), 6),
                "suffix_last2_mean_tie_acc": round(suf2_acc_sum / max(1, suf2_n), 6),
                "suffix_last3_unique_solvable_rate": round(suf3_uniq_cnt / max(1, suf3_n), 6),
                "suffix_last3_mean_tie_acc": round(suf3_acc_sum / max(1, suf3_n), 6),
                "drop_hop0_unique_solvable_rate": _rate(drop0_uniq_cnt),
                "drop_hop0_mean_tie_acc": round(drop0_acc_sum / max(1, items_n), 6),
                "drop_any_hop_unique_solvable_rate": _rate(drop_any_uniq_cnt),
                "posterior_exact_chance_pass_rate": _rate(posterior_pass_cnt),
                "posterior_max_prob_dev_global": posterior_max_dev_global,
                "has_gold_merge_rate": _rate(gold_merge_cnt),
                "has_skip_hop_merge_rate": _rate(skip_merge_cnt),
                "has_cycle_full_graph_rate": _rate(cycle_full_cnt),
                "has_gold_incident_cycle_rate": _rate(cycle_gold_cnt),
                "accidental_bg_collisions_total": bg_collision_cnt,
            },
        }
        return stats, doc_shingles, full_shingles

    print("[Verify] Auditing a1_v2_train_smoke.jsonl, vt_v2_id_400.jsonl, vt_v2_ood_400.jsonl from disk...", flush=True)
    train_stats, _, _ = _audit_split_from_disk(train_path, True, train_ent_set, eval_ent_set)
    id_stats, id_doc_sh, id_full_sh = _audit_split_from_disk(id_path, False, eval_ent_set, train_ent_set)
    ood_stats, ood_doc_sh, ood_full_sh = _audit_split_from_disk(ood_path, False, eval_ent_set, train_ent_set)

    # Assert strict Gate 4b + Opus #96 thresholds across ALL 3 splits
    for name, st in (("a1_v2_train_smoke", train_stats), ("vt_v2_id_400", id_stats), ("vt_v2_ood_400", ood_stats)):
        g4b = st["gate_4b"]
        assert g4b["relation_unique_valid_rate"] == 1.0, f"{name}: relation_unique != 1.0"
        assert g4b["min_2_extending_decoys_strict_rate"] == 1.0, f"{name}: min_2_ext != 1.0"
        assert g4b["topology_walk_all_inter_solvable_rate"] <= 0.10, f"{name}: walk > 10%"
        assert g4b["topology_wl_any_inter_solvable_rate"] <= 0.10, f"{name}: WL > 10%"
        assert g4b["opus_h1_hop0_lane_walk_solvable_rate"] <= 0.10, f"{name}: Opus H1 > 10%"
        assert g4b["degree_sig_hop0_walk_solvable_rate"] <= 0.10, f"{name}: deg_sig H1 > 10%"
        assert g4b["prefix_cond_wl_any_hop_solvable_rate"] <= 0.10, f"{name}: cond WL > 10%"
        assert g4b["prefix_cond_wl_min_class_size_global"] >= 3, f"{name}: min_class < 3"
        assert g4b["opus_h2_mean_frac_hops_needing_relation"] == 1.0, f"{name}: Opus H2 frac != 1.0"
        assert g4b["degree_sig_mean_frac_hops_needing_relation"] == 1.0, f"{name}: deg_sig frac != 1.0"
        assert g4b["prefix_cond_wl_mean_frac_hops_needing_relation"] == 1.0, f"{name}: cond WL frac != 1.0"
        assert g4b["last_rel_unique_solvable_rate"] == 0.0, f"{name}: last_rel unique > 0"
        assert g4b["suffix_last2_unique_solvable_rate"] == 0.0, f"{name}: suffix_last2 unique > 0"
        assert g4b["suffix_last3_unique_solvable_rate"] == 0.0, f"{name}: suffix_last3 unique > 0"
        assert g4b["drop_hop0_unique_solvable_rate"] == 0.0, f"{name}: drop_hop0 unique > 0"
        assert g4b["drop_any_hop_unique_solvable_rate"] == 0.0, f"{name}: drop_any_hop unique > 0"
        assert g4b["posterior_exact_chance_pass_rate"] == 1.0, f"{name}: posterior chance fail"
        assert g4b["posterior_max_prob_dev_global"] <= 1e-9, f"{name}: posterior max dev > 1e-9"
        assert g4b["accidental_bg_collisions_total"] == 0, f"{name}: bg collisions > 0"

    assert train_stats["gate_4b"]["has_cycle_full_graph_rate"] == 0.0
    assert train_stats["gate_4b"]["has_skip_hop_merge_rate"] == 0.25
    assert id_stats["gate_4b"]["has_cycle_full_graph_rate"] == 0.0
    assert id_stats["gate_4b"]["has_skip_hop_merge_rate"] == 0.25
    assert ood_stats["gate_4b"]["has_cycle_full_graph_rate"] == 1.0
    assert ood_stats["gate_4b"]["has_gold_incident_cycle_rate"] == 1.0
    assert ood_stats["gate_4b"]["has_skip_hop_merge_rate"] == 1.0

    # Cleanroom 13-word shingle cross-check
    p20_eval_sh = FastShingleIndex()
    p20_eval_files = [
        p20_dir / "eval/vt_final_800.jsonl",
        p20_dir / "eval/vt_in_template_400.jsonl",
        p20_dir / "eval/musique_16k_256.jsonl",
        p20_dir / "eval/guardrails_200.jsonl",
    ]
    for ef in p20_eval_files:
        if not ef.exists():
            continue
        with ef.open("r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if "input_ids" in r:
                    p20_eval_sh.add_text(_strip_chatml_tags(tok.decode(r["input_ids"], skip_special_tokens=False)))
                elif "prompt" in r:
                    p20_eval_sh.add_text(r["prompt"])
                elif "question" in r:
                    p20_eval_sh.add_text(r["question"])
    n_p20_eval_sh = p20_eval_sh.finalize()

    overlaps = {
        "a1_v2_train_vs_vt_v2_id_doc": 0,
        "a1_v2_train_vs_vt_v2_id_full": 0,
        "a1_v2_train_vs_vt_v2_ood_doc": 0,
        "a1_v2_train_vs_vt_v2_ood_full": 0,
        "a1_v2_train_vs_p20_evals_full": 0,
        "p20_train_vs_vt_v2_id_full": 0,
        "p20_train_vs_vt_v2_ood_full": 0,
    }

    with train_path.open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            ptxt = tok.decode(r["prefix_ids"], skip_special_tokens=False)
            pclean = _strip_chatml_tags(ptxt)
            overlaps["a1_v2_train_vs_vt_v2_id_doc"] += id_doc_sh.count_overlaps(ptxt)
            overlaps["a1_v2_train_vs_vt_v2_id_full"] += id_full_sh.count_overlaps(pclean)
            overlaps["a1_v2_train_vs_vt_v2_ood_doc"] += ood_doc_sh.count_overlaps(ptxt)
            overlaps["a1_v2_train_vs_vt_v2_ood_full"] += ood_full_sh.count_overlaps(pclean)
            overlaps["a1_v2_train_vs_p20_evals_full"] += p20_eval_sh.count_overlaps(pclean)
            for br in r["branches"]:
                bclean = _strip_chatml_tags(tok.decode(br["branch_ids"], skip_special_tokens=False))
                overlaps["a1_v2_train_vs_vt_v2_id_full"] += id_full_sh.count_overlaps(bclean)
                overlaps["a1_v2_train_vs_vt_v2_ood_full"] += ood_full_sh.count_overlaps(bclean)
                overlaps["a1_v2_train_vs_p20_evals_full"] += p20_eval_sh.count_overlaps(bclean)

    p20_train_path = p20_dir / "train.jsonl"
    if p20_train_path.exists():
        with p20_train_path.open("r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r.get("bucket") == "A1":
                    pclean = _strip_chatml_tags(tok.decode(r["prefix_ids"], skip_special_tokens=False))
                    overlaps["p20_train_vs_vt_v2_id_full"] += id_full_sh.count_overlaps(pclean)
                    overlaps["p20_train_vs_vt_v2_ood_full"] += ood_full_sh.count_overlaps(pclean)
                    for br in r["branches"]:
                        bclean = _strip_chatml_tags(tok.decode(br["branch_ids"], skip_special_tokens=False))
                        overlaps["p20_train_vs_vt_v2_id_full"] += id_full_sh.count_overlaps(bclean)
                        overlaps["p20_train_vs_vt_v2_ood_full"] += ood_full_sh.count_overlaps(bclean)
                else:
                    tclean = _strip_chatml_tags(tok.decode(r["input_ids"], skip_special_tokens=False))
                    overlaps["p20_train_vs_vt_v2_id_full"] += id_full_sh.count_overlaps(tclean)
                    overlaps["p20_train_vs_vt_v2_ood_full"] += ood_full_sh.count_overlaps(tclean)

    assert all(v == 0 for v in overlaps.values()), f"Cleanroom 13-word shingle overlap detected: {overlaps}"

    # Write SHA256SUMS
    data_files = [train_path, id_path, ood_path]
    sha_map: dict[str, str] = {}
    sha_lines: list[str] = []
    for df in data_files:
        d = _sha256_file(df)
        sha_map[df.name] = d
        sha_lines.append(f"{d}  {df.name}")
    (out_dir / "SHA256SUMS").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")

    import transformers as _tf
    manifest = {
        "schema_version": "loopattn.v4_a1_pilot_manifest.v3",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "training_ready": True,
        "command": command_str,
        "cwd": str(Path.cwd()),
        "git_commit": "unknown",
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
        "wall_time_sec": round(build_wall_sec + (time.monotonic() - t0), 3),
        "verify_wall_time_sec": round(time.monotonic() - t0, 3),
        "splits": {
            "a1_v2_train_smoke": train_stats,
            "vt_v2_id_400": id_stats,
            "vt_v2_ood_400": ood_stats,
        },
        "cleanroom_13word_overlaps": overlaps,
        "p20_eval_indexed_13word_shingles": n_p20_eval_sh,
        "sha256sums": sha_map,
    }

    manifest_path = out_dir / "manifest.json"
    tmp_m = manifest_path.with_suffix(".json.tmp")
    tmp_m.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp_m.replace(manifest_path)

    print(
        f"[Verify] ALL GATES PASS (incl. Opus #96 H1/H2 & Prefix-Conditional 1-WL = 0.0%) in "
        f"{manifest['verify_wall_time_sec']}s! overlaps={overlaps} -> {manifest_path}",
        flush=True,
    )
    return manifest


def build_v4_pilot_datasets(
    out_dir: Path,
    vocab_path: Path,
    haystack_cache_path: Path,
    p20_dir: Path,
    n_train: int = 200,
    n_id: int = 400,
    n_ood: int = 400,
    seed: int = 2026,
    num_workers: int = 16,
    command_str: str = "",
) -> dict[str, Any]:
    """Build `a1_v2_train_smoke.jsonl`, `vt_v2_id_400.jsonl`, `vt_v2_ood_400.jsonl` + manifest."""
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    assert vocab_path.exists(), f"Missing vocab contract: {vocab_path}"
    assert haystack_cache_path.exists(), f"Missing NFC haystack cache: {haystack_cache_path}"

    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    train_entities: list[str] = vocab["train_entities"]
    eval_entities: list[str] = vocab["eval_entities"]

    hc = json.loads(haystack_cache_path.read_text(encoding="utf-8"))
    pg19_val_pool = CleanHaystackPool(hc["pg19_val"], "pg19_val")
    pg19_train_pool = CleanHaystackPool(hc["pg19_train"], "pg19_train")
    gh_train_pool = CleanHaystackPool(hc["gh_train"], "ghrepos_train")

    rng = random.Random(seed)
    train_sched = make_hop_and_topology_schedule(n_train, mode="id", rng=rng)
    id_sched = make_hop_and_topology_schedule(n_id, mode="id", rng=rng)
    ood_sched = make_hop_and_topology_schedule(n_ood, mode="ood", rng=rng)

    forbidden_train_rel_8tuples = _extract_rel_8tuples_from_eval_files(
        [p20_dir / "eval/vt_final_800.jsonl", p20_dir / "eval/vt_in_template_400.jsonl"]
    )

    _MP_SHARED.clear()
    _MP_SHARED.update(
        {
            "train_entities": train_entities,
            "eval_entities": eval_entities,
            "pg19_train_pool": pg19_train_pool,
            "gh_train_pool": gh_train_pool,
            "pg19_val_pool": pg19_val_pool,
            "forbidden_train_rel_8tuples": forbidden_train_rel_8tuples,
        }
    )
    ctx_mp = mp.get_context("fork")

    t_tr = time.monotonic()
    with ctx_mp.Pool(processes=num_workers, initializer=_mp_worker_init) as pool:
        tr_args = [(i, h, topo, seed * 100_000 + 10_000 + i) for i, (h, topo) in enumerate(train_sched)]
        train_rows = pool.map(_worker_train, tr_args, chunksize=4)
    train_path = out_dir / "a1_v2_train_smoke.jsonl"
    with train_path.open("w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[Build] Wrote {len(train_rows)} forked A1 v2 train rows ({len(train_rows)*4} branches) in {time.monotonic()-t_tr:.1f}s -> {train_path}", flush=True)

    forbidden_rel_8tuples = _extract_rel_8tuples_from_p20_train(p20_dir / "train.jsonl")
    for r in train_rows:
        for br in r["branches"]:
            rels = br["relations"]
            if len(rels) >= 8:
                for i in range(len(rels) - 7):
                    forbidden_rel_8tuples.add(tuple(rels[i : i + 8]))
    _MP_SHARED["forbidden_rel_8tuples"] = forbidden_rel_8tuples

    t_ev = time.monotonic()
    with ctx_mp.Pool(processes=num_workers, initializer=_mp_worker_init) as pool:
        id_args = [(i, "vt_v2_id", h, topo, seed * 100_000 + 20_000 + i) for i, (h, topo) in enumerate(id_sched)]
        id_rows = pool.map(_worker_eval, id_args, chunksize=8)
        ood_args = [(i, "vt_v2_ood", h, topo, seed * 100_000 + 30_000 + i) for i, (h, topo) in enumerate(ood_sched)]
        ood_rows = pool.map(_worker_eval, ood_args, chunksize=8)
    _MP_SHARED.clear()

    id_path = out_dir / "vt_v2_id_400.jsonl"
    with id_path.open("w", encoding="utf-8") as f:
        for r in id_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    ood_path = out_dir / "vt_v2_ood_400.jsonl"
    with ood_path.open("w", encoding="utf-8") as f:
        for r in ood_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[Build] Wrote {len(id_rows)} vt_v2_id + {len(ood_rows)} vt_v2_ood rows in {time.monotonic()-t_ev:.1f}s", flush=True)

    build_wall = time.monotonic() - t0
    return verify_and_write_manifest(
        out_dir=out_dir,
        vocab_path=vocab_path,
        p20_dir=p20_dir,
        seed=seed,
        build_wall_sec=build_wall,
        command_str=command_str,
    )


def _worker_verify_a1_row(line: str) -> dict[str, Any]:
    """Parallel CPU worker: independently verify one forked A1 v2 row from disk."""
    assert _MP_TOK is not None
    tok = _MP_TOK
    im_end_id = _MP_SHARED["im_end_id"]
    think_close_ids = _MP_SHARED["think_close_ids"]
    train_ent_set = _MP_SHARED["train_ent_set"]
    eval_ent_set = _MP_SHARED["eval_ent_set"]
    eval_sh_full: FastShingleIndex = _MP_SHARED["eval_sh_full"]

    row = json.loads(line)
    prefix_ids = row["prefix_ids"]
    s_fork = row["s_fork"]
    assert s_fork % 64 == 0 and len(prefix_ids) == s_fork
    expected_h = tok.encode("<|im_start|>user\n" + row["opener_str"], add_special_tokens=False)
    assert len(expected_h) == 6 and prefix_ids[:6] == expected_h
    ptxt = tok.decode(prefix_ids, skip_special_tokens=False)
    overlaps = eval_sh_full.count_overlaps(_strip_chatml_tags(ptxt))
    parsed_triples = parse_facts_from_text(ptxt)
    assert len(parsed_triples) == TOTAL_FACTS_PER_ROW

    branch_summaries: list[dict[str, Any]] = []
    branch_ent_sets: list[set[str]] = []
    for br in row["branches"]:
        k = br["hops"]
        full_ids = prefix_ids + br["branch_ids"]
        assert len(full_ids) == SEQ_LEN
        txt = tok.decode(full_ids, skip_special_tokens=False)
        assert tok.encode(txt, add_special_tokens=False) == full_ids
        overlaps += eval_sh_full.count_overlaps(_strip_chatml_tags(tok.decode(br["branch_ids"], skip_special_tokens=False)))

        blabels = br["branch_labels"]
        sup_ids = [t for t, l in zip(br["branch_ids"], blabels) if l != -100]
        assert sup_ids[-1] == im_end_id and len(sup_ids) == 2
        sup_txt = tok.decode(sup_ids, skip_special_tokens=False)
        assert "Answer:" not in sup_txt and "Evidence:" not in sup_txt
        first_sup = next(i for i, l in enumerate(blabels) if l != -100)
        assert br["branch_ids"][first_sup - len(think_close_ids) : first_sup] == think_close_ids
        assert all(l == -100 for l in blabels[:first_sup])

        ents = set(br["chain_entities"])
        assert ents.issubset(train_ent_set) and ents.isdisjoint(eval_ent_set)
        for prev in branch_ent_sets:
            assert ents.isdisjoint(prev)
        branch_ent_sets.append(ents)

        assert 1 <= len(br["gold_microblocks"]) <= MAX_GOLD_BLOCKS
        max_legal_b = (br["s_k"] - W_LOCAL - 1) // R_BLOCK
        assert len(br["gold_hop_microblocks"]) == k
        mb_cnt = 0
        for blks, h_ans in zip(br["gold_hop_microblocks"], br["hop_answers"]):
            assert blks and all(1 <= b <= max_legal_b for b in blks)
            tok_sl = [t for b in sorted(blks) for t in full_ids[b * R_BLOCK : (b + 1) * R_BLOCK]]
            assert _norm_ans_str(h_ans) in _norm_ans_str(tok.decode(tok_sl, skip_special_tokens=False))
            mb_cnt += 1

        aud = audit_graph_topology(
            parsed_triples,
            start_entity=br["start_entity"],
            relations=br["relations"],
            expected_answer=br["answer"],
        )
        branch_summaries.append(
            {
                "hops": k,
                "topology_family": br["topology_family"],
                "mb_cnt": mb_cnt,
                "bg_col": int(br["topology_audit"]["accidental_bg_collisions"]),
                "aud": aud,
            }
        )

    return {
        "cluster_id": row.get("haystack_doc_id", ""),
        "overlaps": overlaps,
        "branches": branch_summaries,
    }


def _build_full_guardrails_files(eval_dir: Path, p20_dir: Path, tok: PreTrainedTokenizerBase) -> dict[str, int]:
    """Build `guardrails_full_ifeval541.jsonl` (100 p20 GSM8K + all 541 IFEval) and full 1,860-item file."""
    gsm_test, ifeval_all, _ = _load_gsm8k_and_ifeval_guardrails()
    assert len(ifeval_all) == 541, f"Expected 541 IFEval items, got {len(ifeval_all)}"
    assert len(gsm_test) == 1319, f"Expected 1,319 GSM8K test items, got {len(gsm_test)}"

    # Reuse exact 100 GSM8K rows from p20 guardrails_200.jsonl for direct continuity
    p20_g200 = [json.loads(ln) for ln in (p20_dir / "eval/guardrails_200.jsonl").read_text(encoding="utf-8").splitlines()]
    gsm100_recs = [r for r in p20_g200 if r.get("benchmark") == "gsm8k"]
    assert len(gsm100_recs) == 100

    ifeval541_recs: list[dict[str, Any]] = []
    for idx, item in enumerate(ifeval_all):
        rendered = tok.apply_chat_template(
            [{"role": "user", "content": item["prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        ids = tok.encode(rendered, add_special_tokens=False)
        ifeval541_recs.append(
            {
                "row_id": f"GUARD_IFEVAL_{idx:03d}",
                "benchmark": "ifeval",
                "key": item["key"],
                "prompt": item["prompt"],
                "instruction_id_list": item["instruction_id_list"],
                "kwargs": item["kwargs"],
                "prompt_text": rendered,
                "prompt_ids": ids,
            }
        )

    gsm1319_recs: list[dict[str, Any]] = []
    for idx, item in enumerate(gsm_test):
        rendered = tok.apply_chat_template(
            [{"role": "user", "content": item["question"]}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        ids = tok.encode(rendered, add_special_tokens=False)
        gsm1319_recs.append(
            {
                "row_id": f"GUARD_GSM8K_{idx:04d}",
                "benchmark": "gsm8k",
                "orig_idx": item["orig_idx"],
                "question": item["question"],
                "gold_solution": item["gold_solution"],
                "gold_answer": item["gold_answer"],
                "prompt_text": rendered,
                "prompt_ids": ids,
            }
        )

    out_ifeval541 = eval_dir / "guardrails_full_ifeval541.jsonl"
    with out_ifeval541.open("w", encoding="utf-8") as f:
        for rec in gsm100_recs + ifeval541_recs:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    out_full1860 = eval_dir / "guardrails_full_gsm8k1319_ifeval541.jsonl"
    with out_full1860.open("w", encoding="utf-8") as f:
        for rec in gsm1319_recs + ifeval541_recs:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return {
        "guardrails_full_ifeval541_rows": len(gsm100_recs) + len(ifeval541_recs),
        "guardrails_full_ifeval541_gsm8k": len(gsm100_recs),
        "guardrails_full_ifeval541_ifeval": len(ifeval541_recs),
        "guardrails_full_gsm8k1319_ifeval541_rows": len(gsm1319_recs) + len(ifeval541_recs),
    }


def build_m2_16k_v2_dataset(
    out_dir: Path,
    vocab_path: Path,
    haystack_cache_path: Path,
    p20_dir: Path,
    v4_pilot_dir: Path,
    seed: int = 202602,
    num_workers: int = 16,
    command_str: str = "",
) -> dict[str, Any]:
    """Build full M2 16K v2 dataset (`data/m2_16k_v2/`): 1,434 Latin-Square A1 v2 + 966 p20 rows."""
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_dir = out_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)

    assert vocab_path.exists() and haystack_cache_path.exists()
    assert (p20_dir / "train.jsonl").exists()
    assert (v4_pilot_dir / "vt_v2_id_400.jsonl").exists()
    assert (v4_pilot_dir / "vt_v2_ood_400.jsonl").exists()

    # 1. Copy read-only vocab_contract & eval JSONLs into data/m2_16k_v2/
    shutil.copy2(vocab_path, out_dir / "vocab_contract.json")
    eval_copies = [
        (v4_pilot_dir / "vt_v2_id_400.jsonl", eval_dir / "vt_v2_id_400.jsonl"),
        (v4_pilot_dir / "vt_v2_ood_400.jsonl", eval_dir / "vt_v2_ood_400.jsonl"),
        (p20_dir / "eval/vt_final_800.jsonl", eval_dir / "vt_final_800.jsonl"),
        (p20_dir / "eval/vt_in_template_400.jsonl", eval_dir / "vt_in_template_400.jsonl"),
        (p20_dir / "eval/musique_16k_256.jsonl", eval_dir / "musique_16k_256.jsonl"),
        (p20_dir / "eval/guardrails_200.jsonl", eval_dir / "guardrails_200.jsonl"),
    ]
    for src, dst in eval_copies:
        shutil.copy2(src, dst)

    # 2. Build full IFEval-541 (+ full GSM8K-1319) guardrails files
    tok_main = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    guard_counts = _build_full_guardrails_files(eval_dir, p20_dir, tok_main)
    im_end_id = tok_main.encode(IM_END, add_special_tokens=False)[0]
    think_close_ids = tok_main.encode("<think>\n\n</think>\n\n", add_special_tokens=False)
    print(f"[M2-Build] Built full guardrails in {time.monotonic()-t0:.1f}s: {guard_counts}", flush=True)

    # 3. Collect forbidden k>=8 relation 8-tuples across ALL 4 VT eval files
    forbidden_train_rel_8tuples = _extract_rel_8tuples_from_eval_files(
        [
            eval_dir / "vt_v2_id_400.jsonl",
            eval_dir / "vt_v2_ood_400.jsonl",
            eval_dir / "vt_final_800.jsonl",
            eval_dir / "vt_in_template_400.jsonl",
        ]
    )

    # 4. Generate 1,434 Latin-Square A1 v2 rows (5,736 branches) across 16 CPU workers
    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    train_entities: list[str] = vocab["train_entities"]
    eval_entities: list[str] = vocab["eval_entities"]

    hc = json.loads(haystack_cache_path.read_text(encoding="utf-8"))
    pg19_train_pool = CleanHaystackPool(hc["pg19_train"], "pg19_train")
    gh_train_pool = CleanHaystackPool(hc["gh_train"], "ghrepos_train")

    n_a1 = 1434
    rng = random.Random(seed)
    a1_sched = make_hop_and_topology_schedule(n_a1, mode="id", rng=rng)

    _MP_SHARED.clear()
    _MP_SHARED.update(
        {
            "train_entities": train_entities,
            "pg19_train_pool": pg19_train_pool,
            "gh_train_pool": gh_train_pool,
            "forbidden_train_rel_8tuples": forbidden_train_rel_8tuples,
        }
    )
    t_gen = time.monotonic()
    ctx_mp = mp.get_context("fork")
    with ctx_mp.Pool(processes=num_workers, initializer=_mp_worker_init) as pool:
        tr_args = [(i, h, topo, seed * 100_000 + i) for i, (h, topo) in enumerate(a1_sched)]
        a1_rows = pool.map(_worker_train, tr_args, chunksize=8)
    _MP_SHARED.clear()
    assert len(a1_rows) == n_a1
    print(f"[M2-Build] Generated {n_a1} Latin-Square A1 v2 rows ({n_a1*4} branches) in {time.monotonic()-t_gen:.1f}s", flush=True)

    # 5. Splice into exact 7:1 block layout of data/p20_16k_v1/train.jsonl (preserving A2/A3/A4/R1/R2 bit-for-bit!)
    t_mix = time.monotonic()
    train_out_path = out_dir / "train.jsonl"
    a1_ptr = 0
    bucket_counts: Counter[str] = Counter()
    buckets_seq: list[str] = []
    p20_non_a1_hashes: list[str] = []

    with (p20_dir / "train.jsonl").open("r", encoding="utf-8") as fin, train_out_path.open("w", encoding="utf-8") as fout:
        for line in fin:
            r = json.loads(line)
            b = r["bucket"]
            buckets_seq.append(b)
            bucket_counts[b] += 1
            if b == "A1":
                fout.write(json.dumps(a1_rows[a1_ptr], ensure_ascii=False) + "\n")
                a1_ptr += 1
            else:
                fout.write(line)
                p20_non_a1_hashes.append(hashlib.sha256(line.encode("utf-8")).hexdigest())

    assert a1_ptr == n_a1
    assert len(buckets_seq) == 2400
    assert dict(bucket_counts) == {"A1": 1434, "A2": 126, "A3": 180, "A4": 360, "R1": 150, "R2": 150}
    strict_7_1_blocks = sum(
        1 for i in range(0, len(buckets_seq), 8) if sum(x in ("R1", "R2") for x in buckets_seq[i : i + 8]) == 1
    )
    assert strict_7_1_blocks == 300, f"Expected 300/300 strict 7:1 blocks, got {strict_7_1_blocks}"
    del a1_rows
    print(f"[M2-Build] Assembled 2,400-row train.jsonl (300/300 strict 7:1 blocks) in {time.monotonic()-t_mix:.1f}s", flush=True)

    # 6. Build combined 13-word shingle index across ALL eval files in data/m2_16k_v2/eval/
    t_ver = time.monotonic()
    eval_sh_full = FastShingleIndex()
    eval_sh_files = [
        eval_dir / "vt_v2_id_400.jsonl",
        eval_dir / "vt_v2_ood_400.jsonl",
        eval_dir / "vt_final_800.jsonl",
        eval_dir / "vt_in_template_400.jsonl",
        eval_dir / "musique_16k_256.jsonl",
        eval_dir / "guardrails_200.jsonl",
        eval_dir / "guardrails_full_ifeval541.jsonl",
        eval_dir / "guardrails_full_gsm8k1319_ifeval541.jsonl",
    ]
    for ef in eval_sh_files:
        with ef.open("r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if "input_ids" in r:
                    eval_sh_full.add_text(_strip_chatml_tags(tok_main.decode(r["input_ids"], skip_special_tokens=False)))
                elif "prompt" in r:
                    eval_sh_full.add_text(r["prompt"])
                elif "question" in r:
                    eval_sh_full.add_text(r["question"])
    n_eval_sh = eval_sh_full.finalize()
    del tok_main
    print(f"[M2-Verify] Indexed {n_eval_sh:,} unique 13-word eval shingles across 8 eval files in {time.monotonic()-t_ver:.1f}s", flush=True)

    # 7. Parallel from-disk Gate 1-4 + Gate 4b probabilistic posterior + 13-word cleanroom audit over ALL 1,434 A1 v2 rows (5,736 branches)!
    a1_disk_lines: list[str] = []
    with train_out_path.open("r", encoding="utf-8") as f:
        for line in f:
            if '"bucket": "A1"' in line[:200]:
                a1_disk_lines.append(line)
    assert len(a1_disk_lines) == n_a1

    _MP_SHARED.clear()
    _MP_SHARED.update(
        {
            "im_end_id": im_end_id,
            "think_close_ids": think_close_ids,
            "train_ent_set": set(train_entities),
            "eval_ent_set": set(eval_entities),
            "eval_sh_full": eval_sh_full,
        }
    )
    with ctx_mp.Pool(processes=num_workers, initializer=_mp_worker_init) as pool:
        row_results = pool.map(_worker_verify_a1_row, a1_disk_lines, chunksize=12)
    _MP_SHARED.clear()

    # Aggregate ALL 5,736 branches' Gate 4b metrics
    total_overlaps = 0
    clusters: set[str] = set()
    hop_dist: Counter[int] = Counter()
    topo_dist: Counter[str] = Counter()
    items_n = 0
    mb_verified = 0
    rel_u = walk_all = walk_any = step_u = wl_all = wl_any = wl_ans = 0
    h1_cnt = deg_h1_cnt = cond_wl_cnt = min_ext_cnt = gold_m = skip_m = cyc_f = cyc_g = bg_col = 0
    last_u = suf2_u = suf2_n = suf3_u = suf3_n = d0_u = da_u = post_pass = 0
    h2_sum = deg_sum = cwl_sum = last_acc_s = suf2_acc_s = suf3_acc_s = d0_acc_s = 0.0
    cwl_min_cls = 999
    post_max_dev = 0.0

    for rr in row_results:
        total_overlaps += rr["overlaps"]
        clusters.add(rr["cluster_id"])
        for bs in rr["branches"]:
            items_n += 1
            k = bs["hops"]
            hop_dist[k] += 1
            topo_dist[bs["topology_family"]] += 1
            mb_verified += bs["mb_cnt"]
            bg_col += bs["bg_col"]
            aud = bs["aud"]
            rel_u += int(aud["relation_unique_valid"])
            min_ext_cnt += int(aud["min_extending_decoys_strict"] >= 2)
            walk_all += int(aud["topology_walk_determines_all_inter"])
            walk_any += int(aud["topology_walk_determines_any_inter"])
            step_u += int(aud["topology_stepwise_determines_all_inter"])
            wl_all += int(aud["topology_wl_determines_all_inter"])
            wl_any += int(aud["topology_wl_determines_any_inter"])
            wl_ans += int(aud["topology_wl_determines_answer"])
            h1_cnt += int(aud["opus_h1_hop0_lane_walk_solvable"])
            h2_sum += float(aud["opus_h2_frac_hops_needing_relation"])
            deg_h1_cnt += int(aud["degree_sig_hop0_walk_solvable"])
            deg_sum += float(aud["degree_sig_frac_hops_needing_relation"])
            cond_wl_cnt += int(aud["prefix_cond_wl_any_hop_solvable"])
            cwl_sum += float(aud["prefix_cond_wl_frac_hops_needing_relation"])
            cwl_min_cls = min(cwl_min_cls, int(aud["prefix_cond_wl_min_class_size"]))
            last_u += int(aud["last_rel_unique_solves"])
            last_acc_s += float(aud["last_rel_tie_acc"])
            if k >= 3:
                suf2_n += 1
                suf2_u += int(aud["suffix_last2_unique_solves"])
                suf2_acc_s += float(aud["suffix_last2_tie_acc"])
            if k >= 4:
                suf3_n += 1
                suf3_u += int(aud["suffix_last3_unique_solves"])
                suf3_acc_s += float(aud["suffix_last3_tie_acc"])
            d0_u += int(aud["drop_hop0_unique_solves"])
            d0_acc_s += float(aud["drop_hop0_tie_acc"])
            da_u += int(aud["drop_any_hop_unique_solves"])
            post_pass += int(aud["posterior_exact_chance_pass"])
            post_max_dev = max(post_max_dev, float(aud["posterior_max_prob_dev"]))
            gold_m += int(aud["has_gold_merge"])
            skip_m += int(aud["has_skip_hop_merge"])
            cyc_f += int(aud["has_cycle_full_graph"])
            cyc_g += int(aud["has_gold_incident_cycle"])

    assert items_n == n_a1 * 4 == 5736
    assert total_overlaps == 0, f"A1 v2 train vs all evals 13-word overlaps={total_overlaps}"
    assert rel_u == items_n and min_ext_cnt == items_n
    assert walk_all == 0 and wl_any == 0 and h1_cnt == 0 and deg_h1_cnt == 0 and cond_wl_cnt == 0
    assert last_u == 0 and suf2_u == 0 and suf3_u == 0 and d0_u == 0 and da_u == 0
    assert post_pass == items_n and post_max_dev <= 1e-9
    assert cwl_min_cls >= 3 and cyc_f == 0 and bg_col == 0

    # Write SHA256SUMS for every file in data/m2_16k_v2/
    all_files = [
        out_dir / "vocab_contract.json",
        out_dir / "train.jsonl",
        eval_dir / "vt_v2_id_400.jsonl",
        eval_dir / "vt_v2_ood_400.jsonl",
        eval_dir / "vt_final_800.jsonl",
        eval_dir / "vt_in_template_400.jsonl",
        eval_dir / "musique_16k_256.jsonl",
        eval_dir / "guardrails_200.jsonl",
        eval_dir / "guardrails_full_ifeval541.jsonl",
        eval_dir / "guardrails_full_gsm8k1319_ifeval541.jsonl",
    ]
    sha_map: dict[str, str] = {}
    sha_lines: list[str] = []
    for fp in all_files:
        rel = str(fp.relative_to(out_dir))
        d = _sha256_file(fp)
        sha_map[rel] = d
        sha_lines.append(f"{d}  {rel}")
    (out_dir / "SHA256SUMS").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")

    short_n = sum(v for k, v in hop_dist.items() if 2 <= k <= 4)
    mid_n = sum(v for k, v in hop_dist.items() if 5 <= k <= 8)
    long_n = sum(v for k, v in hop_dist.items() if 9 <= k <= 12)

    import transformers as _tf
    manifest = {
        "schema_version": "loopattn.m2_16k_v2_manifest.v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "training_ready": True,
        "command": command_str,
        "cwd": str(Path.cwd()),
        "git_commit": "unknown",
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
        "wall_time_sec": round(time.monotonic() - t0, 3),
        "train_counts": {
            "total_rows": 2400,
            "buckets": dict(sorted(bucket_counts.items())),
            "strict_7_to_1_blocks": strict_7_1_blocks,
            "non_a1_rows_bit_identical_to_p20": len(p20_non_a1_hashes),
        },
        "a1_v2_train_audit": {
            "rows": n_a1,
            "branches": items_n,
            "clusters": len(clusters),
            "hop_distribution": {str(k): int(v) for k, v in sorted(hop_dist.items())},
            "hop_bucket_fractions": {
                "k_2_to_4": round(short_n / items_n, 4),
                "k_5_to_8": round(mid_n / items_n, 4),
                "k_9_to_12": round(long_n / items_n, 4),
            },
            "topology_family_counts": dict(sorted(topo_dist.items())),
            "hop_microblocks_verified": mb_verified,
            "gate_4b": {
                "relation_unique_valid_rate": round(rel_u / items_n, 6),
                "min_2_extending_decoys_strict_rate": round(min_ext_cnt / items_n, 6),
                "topology_walk_all_inter_solvable_rate": round(walk_all / items_n, 6),
                "topology_wl_any_inter_solvable_rate": round(wl_any / items_n, 6),
                "opus_h1_hop0_lane_walk_solvable_rate": round(h1_cnt / items_n, 6),
                "opus_h2_mean_frac_hops_needing_relation": round(h2_sum / items_n, 6),
                "degree_sig_hop0_walk_solvable_rate": round(deg_h1_cnt / items_n, 6),
                "degree_sig_mean_frac_hops_needing_relation": round(deg_sum / items_n, 6),
                "prefix_cond_wl_any_hop_solvable_rate": round(cond_wl_cnt / items_n, 6),
                "prefix_cond_wl_mean_frac_hops_needing_relation": round(cwl_sum / items_n, 6),
                "prefix_cond_wl_min_class_size_global": cwl_min_cls,
                "last_rel_unique_solvable_rate": round(last_u / items_n, 6),
                "last_rel_mean_tie_acc": round(last_acc_s / items_n, 6),
                "suffix_last2_unique_solvable_rate": round(suf2_u / max(1, suf2_n), 6),
                "suffix_last2_mean_tie_acc": round(suf2_acc_s / max(1, suf2_n), 6),
                "suffix_last3_unique_solvable_rate": round(suf3_u / max(1, suf3_n), 6),
                "suffix_last3_mean_tie_acc": round(suf3_acc_s / max(1, suf3_n), 6),
                "drop_hop0_unique_solvable_rate": round(d0_u / items_n, 6),
                "drop_hop0_mean_tie_acc": round(d0_acc_s / items_n, 6),
                "drop_any_hop_unique_solvable_rate": round(da_u / items_n, 6),
                "posterior_exact_chance_pass_rate": round(post_pass / items_n, 6),
                "posterior_max_prob_dev_global": post_max_dev,
                "has_gold_merge_rate": round(gold_m / items_n, 6),
                "has_skip_hop_merge_rate": round(skip_m / items_n, 6),
                "has_cycle_full_graph_rate": round(cyc_f / items_n, 6),
                "has_gold_incident_cycle_rate": round(cyc_g / items_n, 6),
                "accidental_bg_collisions_total": bg_col,
            },
        },
        "eval_counts": {
            "vt_v2_id_400": 400,
            "vt_v2_ood_400": 400,
            "vt_final_800": 800,
            "vt_in_template_400": 400,
            "musique_16k_256": 256,
            "guardrails_200": 200,
            **guard_counts,
        },
        "cleanroom_13word_overlaps": {
            "a1_v2_train_vs_all_8_eval_files_full": total_overlaps,
            "indexed_eval_13word_shingles": n_eval_sh,
        },
        "sha256sums": sha_map,
    }
    manifest_path = out_dir / "manifest.json"
    tmp_m = manifest_path.with_suffix(".json.tmp")
    tmp_m.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp_m.replace(manifest_path)

    print(
        f"[M2-Verify] ALL 5,736 A1 v2 BRANCHES PASS in {manifest['wall_time_sec']}s! "
        f"posterior_max_dev={post_max_dev:.2e}, overlaps={total_overlaps}, 10/10 SHA256SUMS -> {manifest_path}",
        flush=True,
    )
    return manifest


# ==============================================================================
# Probe 1A: Zero-Leaf Regular `K_{4,4}` Latin-Square Torus (`k=2..4`, `data/probe1a_k24_reg/`)
# ==============================================================================


def build_a1_reg_k24_train_row(
    row_idx: int,
    tok: PreTrainedTokenizerBase,
    train_entities: Sequence[str],
    pg19_pool: CleanHaystackPool,
    gh_pool: CleanHaystackPool,
    hops: int,
    rng: random.Random,
) -> dict[str, Any]:
    """Build one 16K 64-aligned 4-branch forked ZERO-LEAF regular `K_{4,4}` torus train row."""
    assert 2 <= hops <= 4
    K = 4
    use_pg19 = rng.random() < 0.70
    pool = pg19_pool if use_pg19 else gh_pool
    doc_id, raw_hay = pool.sample_text_chars(min_chars=90_000, rng=rng)

    per_branch_slice = 24  # 4 * (hops + 1) <= 20
    sample_pool = rng.sample(list(train_entities), K * per_branch_slice)

    facts: list[tuple[str, str]] = []
    branch_specs: list[dict[str, Any]] = []
    foreground_entities: set[str] = set()

    for b in range(K):
        sl = sample_pool[b * per_branch_slice : (b + 1) * per_branch_slice]
        bspec = build_regular_k44_torus_subgraph(branch_idx=b, hops=hops, entity_slice=sl, rng=rng)
        facts.extend(bspec["facts"])
        foreground_entities.update(bspec["used_entities"])
        branch_specs.append(bspec)

    bg_facts, bg_used = build_disjoint_4regular_background_facts(
        target_total_facts=TOTAL_FACTS_PER_ROW,
        current_fact_count=len(facts),
        entity_pool=train_entities,
        foreground_entities=foreground_entities,
        rng=rng,
    )
    facts.extend(bg_facts)
    assert len(facts) == TOTAL_FACTS_PER_ROW
    rng.shuffle(facts)

    suffix_texts = [spec["q_str"] + ASSISTANT_PREFIX + spec["answer"] + IM_END for spec in branch_specs]
    suffix_lens = [len(tok.encode(st, add_special_tokens=False)) for st in suffix_texts]
    assert len(set(suffix_lens)) == 1, f"Branch suffix lens must match, got {suffix_lens}"
    suffix_tok_len = suffix_lens[0]

    target_doc_tokens = SEQ_LEN - suffix_tok_len
    body_text = ""
    rel_fact_spans: dict[str, tuple[int, int]] = {}
    opener_idx, opener_str, jitter_str, jitter_shift = 0, "", "", 0
    header = ""
    for pref_chars in (16_000, 10_000, 5_000, 2_500, 1_000, 0):
        body_text, rel_fact_spans = _embed_facts_in_haystack_text(
            facts, raw_hay, rng, target_prefix_chars=pref_chars
        )
        opener_idx, opener_str, jitter_str, jitter_shift = pick_opener_and_jitter(
            tok, body_text, rng, opener_idx=row_idx % len(NATURAL_OPENERS), target_shift=row_idx % 4
        )
        header = "<|im_start|>user\n" + opener_str + jitter_str
        if len(tok.encode(header + body_text, add_special_tokens=False)) <= target_doc_tokens - 1400:
            break
    else:
        raise RuntimeError(f"A1REG_{row_idx}: facts alone exceeded safe prefix budget")

    p_len = len(tok.encode(header + body_text + "\n", add_special_tokens=False))
    tail_pad_raw = _ensure_enough_pad(
        tok, raw_hay[20_000:55_000], pool, target_doc_tokens - p_len, rng
    )
    full_text_0, full_ids_0 = trim_text_to_exact_tokens(
        tok, header + body_text + "\n", tail_pad_raw, suffix_texts[0], target_tokens=SEQ_LEN
    )
    doc_text = full_text_0[: len(full_text_0) - len(suffix_texts[0])]

    prompt_len = SEQ_LEN - 2
    s_k = compute_s_k(prompt_len, TAIL_WINDOW)
    s_fork = align64_floor(s_k)
    assert s_fork % 64 == 0

    doc_enc = tok(doc_text, add_special_tokens=False, return_offsets_mapping=True)
    doc_ids = doc_enc["input_ids"]
    doc_offsets = doc_enc["offset_mapping"]
    assert len(doc_ids) >= s_fork
    header_char_offset = len(header)
    max_legal_block = (s_k - W_LOCAL - 1) // R_BLOCK
    prefix_ids = doc_ids[:s_fork]

    parsed_triples = parse_facts_from_text(doc_text)
    assert len(parsed_triples) == TOTAL_FACTS_PER_ROW

    branches_out: list[dict[str, Any]] = []
    for b_idx, spec in enumerate(branch_specs):
        full_text_b = doc_text + suffix_texts[b_idx]
        full_ids_b = full_ids_0 if b_idx == 0 else tok.encode(full_text_b, add_special_tokens=False)
        assert len(full_ids_b) == SEQ_LEN
        assert full_ids_b[:s_fork] == prefix_ids
        assert tok.decode(full_ids_b) == full_text_b
        assert tok.decode(full_ids_b[-2:], skip_special_tokens=False) == spec["answer"] + IM_END

        branch_ids = full_ids_b[s_fork:]
        branch_labels = [-100] * (len(branch_ids) - 2) + branch_ids[-2:]

        hop_tok_spans: list[tuple[int, int]] = []
        for tag, hop_ans in zip(spec["hop_tags"], spec["hop_answers"]):
            rs, re_ = rel_fact_spans[tag]
            abs_s = header_char_offset + rs
            abs_e = header_char_offset + re_
            fact_txt = doc_text[abs_s:abs_e]
            a_rel_s, a_rel_e = find_answer_char_span_in_body(fact_txt, " " + hop_ans)
            ts, te = char_span_to_token_span(doc_offsets, abs_s + a_rel_s, abs_s + a_rel_e)
            assert te <= s_fork - W_LOCAL
            hop_tok_spans.append((ts, te))

        gold_blocks, hop_blocks = select_capped_gold_microblocks(
            hop_tok_spans, max_legal_block=max_legal_block, expand_radius=1, cap=MAX_GOLD_BLOCKS
        )
        assert len(hop_blocks) == hops and all(len(hb) >= 1 for hb in hop_blocks)

        audit = audit_graph_topology(
            parsed_triples,
            start_entity=spec["start_entity"],
            relations=spec["relations"],
            expected_answer=spec["answer"],
            foreground_entities=foreground_entities,
            bg_entities=bg_used,
        )
        assert audit["relation_unique_valid"]
        assert audit["gold_nodes_distinct"]
        assert audit["zero_out_deg_nodes_count"] == 0
        assert audit["zero_in_deg_nodes_count"] == 0
        assert audit["all_nodes_exact_4_regular"]
        assert audit["uk_cand_size"] == 4
        assert audit["min_extending_decoys_strict"] == 3
        assert not audit["topology_walk_determines_all_inter"]
        assert not audit["topology_wl_determines_any_inter"]
        assert not audit["opus_h1_hop0_lane_walk_solvable"]
        assert not audit["degree_sig_hop0_walk_solvable"]
        assert not audit["prefix_cond_wl_any_hop_solvable"]
        assert audit["prefix_cond_wl_min_class_size"] == 4
        assert audit["prefix_cond_wl_future_min_class_size"] == 4
        assert audit["degree_sig_frac_hops_needing_relation"] == 1.0
        assert not audit["last_rel_unique_solves"]
        assert not audit["drop_hop0_unique_solves"]
        assert not audit["drop_any_hop_unique_solves"]
        assert audit["posterior_exact_chance_pass"] and audit["posterior_max_prob_dev"] <= 1e-9
        assert audit["accidental_bg_collisions"] == 0

        branches_out.append(
            {
                "branch_idx": b_idx,
                "graph_type": "regular_torus_v1",
                "topology_family": REGULAR_TORUS_FAMILY,
                "hops": hops,
                "start_entity": spec["start_entity"],
                "relations": spec["relations"],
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
                "topology_audit": audit,
                "operating_point_metadata": {
                    "seq_len": SEQ_LEN,
                    "target_budget_tokens": 64,
                    "oneshot_all_hop_coverage": None,
                },
            }
        )

    return {
        "row_id": f"A1REG_{row_idx:04d}",
        "bucket": "A1",
        "bucket_name": "synth_multihop_graph_reg_k24",
        "is_forked": True,
        "seq_len": SEQ_LEN,
        "s_fork": s_fork,
        "num_branches": K,
        "num_competitor_facts": TOTAL_FACTS_PER_ROW,
        "topology_family": REGULAR_TORUS_FAMILY,
        "haystack_source": "pg19_train" if use_pg19 else "ghrepos_train",
        "haystack_doc_id": doc_id,
        "opener_id": opener_idx,
        "opener_str": opener_str,
        "jitter_str": jitter_str,
        "jitter_shift": jitter_shift,
        "prefix_ids": prefix_ids,
        "branches": branches_out,
    }


def build_vt_reg_k24_eval_row(
    row_idx: int,
    tok: PreTrainedTokenizerBase,
    eval_entities: Sequence[str],
    pg19_val_clean_pool: CleanHaystackPool,
    hops: int,
    rng: random.Random,
    forbidden_sh: FastShingleIndex | None = None,
) -> dict[str, Any]:
    """Build one independent 16K ZERO-LEAF regular `K_{4,4}` torus eval row (`vt_reg_k24_id_400`)."""
    assert 2 <= hops <= 4
    for _attempt in range(8):
        doc_id, raw_hay = pg19_val_clean_pool.sample_text_chars(min_chars=90_000, rng=rng)
        fg_slice = rng.sample(list(eval_entities), 24)
        spec = build_regular_k44_torus_subgraph(branch_idx=0, hops=hops, entity_slice=fg_slice, rng=rng)
        facts = list(spec["facts"])
        foreground_entities = set(spec["used_entities"])

        bg_facts, bg_used = build_disjoint_4regular_background_facts(
            target_total_facts=TOTAL_FACTS_PER_ROW,
            current_fact_count=len(facts),
            entity_pool=eval_entities,
            foreground_entities=foreground_entities,
            rng=rng,
        )
        facts.extend(bg_facts)
        assert len(facts) == TOTAL_FACTS_PER_ROW
        rng.shuffle(facts)

        target = spec["answer"]
        suffix_text = spec["q_str"] + ASSISTANT_PREFIX + target + IM_END

        body_text = ""
        rel_spans: dict[str, tuple[int, int]] = {}
        op_idx, op_str, jit_str, shift = 0, "", "", 0
        header = ""
        for pref_chars in (16_000, 10_000, 5_000, 2_500, 1_000, 0):
            body_text, rel_spans = _embed_facts_in_haystack_text(
                facts, raw_hay, rng, target_prefix_chars=pref_chars
            )
            op_idx, op_str, jit_str, shift = pick_opener_and_jitter(
                tok, body_text, rng, opener_idx=row_idx % len(NATURAL_OPENERS), target_shift=row_idx % 4
            )
            header = "<|im_start|>user\n" + op_str + jit_str
            if len(tok.encode(header + body_text, add_special_tokens=False)) <= SEQ_LEN - 1400:
                break
        else:
            raise RuntimeError(f"EVAL_VT_REG_K24_{row_idx}: facts exceeded safe prefix budget")

        p_len = len(tok.encode(header + body_text + "\n", add_special_tokens=False))
        tail_pad = _ensure_enough_pad(tok, raw_hay[20_000:55_000], pg19_val_clean_pool, SEQ_LEN - p_len, rng)
        full_text, full_ids = trim_text_to_exact_tokens(
            tok, header + body_text + "\n", tail_pad, suffix_text, target_tokens=SEQ_LEN
        )
        if forbidden_sh is not None and forbidden_sh.count_overlaps(_strip_chatml_tags(full_text)) > 0:
            continue
        break
    else:
        raise RuntimeError(f"EVAL_VT_REG_K24_{row_idx}: could not find zero-overlap clean pg19_val slice")

    prompt_text = full_text[: len(full_text) - len(target + IM_END)]
    prompt_ids = tok.encode(prompt_text, add_special_tokens=False)
    assert full_ids[: len(prompt_ids)] == prompt_ids
    assert len(full_ids) == SEQ_LEN and len(prompt_ids) == SEQ_LEN - 2
    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids) :]

    s_k = compute_s_k(len(prompt_ids), TAIL_WINDOW)
    max_legal_block = (s_k - W_LOCAL - 1) // R_BLOCK

    enc = tok(full_text, add_special_tokens=False, return_offsets_mapping=True)
    offsets = enc["offset_mapping"]
    assert enc["input_ids"] == full_ids

    header_off = len(header)
    hop_tok_spans: list[tuple[int, int]] = []
    for tag, h_ans in zip(spec["hop_tags"], spec["hop_answers"]):
        rs, re_ = rel_spans[tag]
        fact_txt = full_text[header_off + rs : header_off + re_]
        a_s, a_e = find_answer_char_span_in_body(fact_txt, " " + h_ans)
        ts, te = char_span_to_token_span(offsets, header_off + rs + a_s, header_off + rs + a_e)
        assert te <= s_k - W_LOCAL
        hop_tok_spans.append((ts, te))

    gold_blocks, hop_blocks = select_capped_gold_microblocks(
        hop_tok_spans, max_legal_block=max_legal_block, expand_radius=1, cap=MAX_GOLD_BLOCKS
    )
    assert len(hop_blocks) == hops and all(len(hb) >= 1 for hb in hop_blocks)

    parsed_triples = parse_facts_from_text(prompt_text)
    assert len(parsed_triples) == TOTAL_FACTS_PER_ROW
    audit = audit_graph_topology(
        parsed_triples,
        start_entity=spec["start_entity"],
        relations=spec["relations"],
        expected_answer=target,
        foreground_entities=foreground_entities,
        bg_entities=bg_used,
    )
    assert audit["relation_unique_valid"]
    assert audit["gold_nodes_distinct"]
    assert audit["zero_out_deg_nodes_count"] == 0
    assert audit["zero_in_deg_nodes_count"] == 0
    assert audit["all_nodes_exact_4_regular"]
    assert audit["uk_cand_size"] == 4
    assert audit["min_extending_decoys_strict"] == 3
    assert not audit["topology_walk_determines_all_inter"]
    assert not audit["topology_wl_determines_any_inter"]
    assert not audit["opus_h1_hop0_lane_walk_solvable"]
    assert not audit["degree_sig_hop0_walk_solvable"]
    assert not audit["prefix_cond_wl_any_hop_solvable"]
    assert audit["prefix_cond_wl_min_class_size"] == 4
    assert audit["prefix_cond_wl_future_min_class_size"] == 4
    assert audit["degree_sig_frac_hops_needing_relation"] == 1.0
    assert not audit["last_rel_unique_solves"]
    assert not audit["drop_hop0_unique_solves"]
    assert not audit["drop_any_hop_unique_solves"]
    assert audit["posterior_exact_chance_pass"] and audit["posterior_max_prob_dev"] <= 1e-9
    assert audit["accidental_bg_collisions"] == 0

    return {
        "row_id": f"EVAL_VT_REG_K24_{row_idx:04d}",
        "bucket": "eval_vt_reg_k24_id",
        "is_forked": False,
        "seq_len": SEQ_LEN,
        "prompt_len": len(prompt_ids),
        "s_k": s_k,
        "hops": hops,
        "num_competitor_facts": TOTAL_FACTS_PER_ROW,
        "topology_family": REGULAR_TORUS_FAMILY,
        "start_entity": spec["start_entity"],
        "relations": spec["relations"],
        "chain_entities": spec["chain_entities"],
        "question": spec["q_str"].strip(),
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
        "hop_answers": spec["hop_answers"],
        "topology_audit": audit,
        "operating_point_metadata": {
            "seq_len": SEQ_LEN,
            "target_budget_tokens": 64,
            "oneshot_all_hop_coverage": None,
        },
    }


def _worker_reg_train(arg: tuple[int, int, int]) -> dict[str, Any]:
    idx, hops, rseed = arg
    assert _MP_TOK is not None
    return build_a1_reg_k24_train_row(
        idx,
        _MP_TOK,
        _MP_SHARED["train_entities"],
        _MP_SHARED["pg19_train_pool"],
        _MP_SHARED["gh_train_pool"],
        hops,
        random.Random(rseed),
    )


def _worker_reg_eval(arg: tuple[int, int, int]) -> dict[str, Any]:
    idx, hops, rseed = arg
    assert _MP_TOK is not None
    return build_vt_reg_k24_eval_row(
        idx,
        _MP_TOK,
        _MP_SHARED["eval_entities"],
        _MP_SHARED["pg19_val_clean_pool"],
        hops,
        random.Random(rseed),
        forbidden_sh=_MP_SHARED.get("forbidden_eval_sh"),
    )


def _worker_verify_reg_eval_row(line: str) -> dict[str, Any]:
    """Parallel CPU worker: independently verify one `vt_reg_k24_id_400` eval row from disk."""
    assert _MP_TOK is not None
    tok = _MP_TOK
    im_end_id = _MP_SHARED["im_end_id"]
    think_close_ids = _MP_SHARED["think_close_ids"]
    train_ent_set = _MP_SHARED["train_ent_set"]
    eval_ent_set = _MP_SHARED["eval_ent_set"]
    other_eval_sh: FastShingleIndex = _MP_SHARED["other_eval_sh"]

    r = json.loads(line)
    ids, labels = r["input_ids"], r["labels"]
    k = r["hops"]
    assert len(ids) == SEQ_LEN and len(labels) == SEQ_LEN
    expected_h = tok.encode("<|im_start|>user\n" + r["opener_str"], add_special_tokens=False)
    assert len(expected_h) == 6 and ids[:6] == expected_h
    txt = tok.decode(ids, skip_special_tokens=False)
    assert tok.encode(txt, add_special_tokens=False) == ids
    clean_txt = _strip_chatml_tags(txt)
    ov_other_evals = other_eval_sh.count_overlaps(clean_txt)

    sup_ids = [t for t, l in zip(ids, labels) if l != -100]
    assert sup_ids[-1] == im_end_id and len(sup_ids) == 2
    sup_txt = tok.decode(sup_ids, skip_special_tokens=False)
    assert "Answer:" not in sup_txt and "Evidence:" not in sup_txt
    first_sup = next(i for i, l in enumerate(labels) if l != -100)
    assert ids[first_sup - len(think_close_ids) : first_sup] == think_close_ids
    assert all(l == -100 for l in labels[:first_sup])

    ents = set(r["chain_entities"])
    assert ents.issubset(eval_ent_set) and ents.isdisjoint(train_ent_set)

    assert 1 <= len(r["gold_microblocks"]) <= MAX_GOLD_BLOCKS
    max_legal_b = (r["s_k"] - W_LOCAL - 1) // R_BLOCK
    assert len(r["gold_hop_microblocks"]) == k
    mb_cnt = 0
    for blks, h_ans in zip(r["gold_hop_microblocks"], r["hop_answers"]):
        assert blks and all(1 <= b <= max_legal_b for b in blks)
        tok_sl = [t for b in sorted(blks) for t in ids[b * R_BLOCK : (b + 1) * R_BLOCK]]
        assert _norm_ans_str(h_ans) in _norm_ans_str(tok.decode(tok_sl, skip_special_tokens=False))
        mb_cnt += 1

    doc_only = txt.split("\n\nStart:", 1)[0]
    parsed_triples = parse_facts_from_text(doc_only)
    assert len(parsed_triples) == TOTAL_FACTS_PER_ROW
    aud = audit_graph_topology(
        parsed_triples,
        start_entity=r["start_entity"],
        relations=r["relations"],
        expected_answer=r["answer"],
    )
    return {
        "hops": k,
        "cluster_id": r.get("cluster_id", ""),
        "mb_cnt": mb_cnt,
        "ov_other_evals": ov_other_evals,
        "bg_col": int(r["topology_audit"]["accidental_bg_collisions"]),
        "aud": aud,
    }


def _extract_clean_pg19_val_pool(
    pg19_val_docs: Sequence[dict[str, Any]],
    other_eval_sh: FastShingleIndex,
    chunk_chars: int = 24_000,
    pack_per_doc: int = 4,
) -> tuple[CleanHaystackPool, int]:
    """Extract clean non-overlapping `PG19 val` slices (`0` 13-word overlaps with `other_eval_sh`)."""
    clean_slices: list[tuple[str, str]] = []
    for d in pg19_val_docs:
        t = d["text"]
        did = d["doc_id"]
        for pos in range(0, len(t) - chunk_chars + 1, chunk_chars):
            sub = t[pos : pos + chunk_chars]
            if other_eval_sh.count_overlaps(sub) == 0:
                clean_slices.append((f"{did}@c{pos}", sub))
    assert len(clean_slices) >= pack_per_doc * 8, (
        f"Too few clean non-overlapping PG19 val slices: {len(clean_slices)}"
    )
    packed_docs: list[dict[str, Any]] = []
    for i in range(0, len(clean_slices) - pack_per_doc + 1, pack_per_doc):
        grp = clean_slices[i : i + pack_per_doc]
        joined = "\n\n".join(s for _, s in grp)
        if other_eval_sh.count_overlaps(joined) == 0:
            packed_docs.append({"doc_id": f"pg19_val_clean_{i // pack_per_doc:03d}:{grp[0][0]}", "text": joined})
    assert len(packed_docs) >= 8, f"Too few packed clean PG19 val docs: {len(packed_docs)}"
    return CleanHaystackPool(packed_docs, "pg19_val_clean"), len(clean_slices)


def build_probe1a_k24_reg_dataset(
    out_dir: Path,
    vocab_path: Path,
    haystack_cache_path: Path,
    p20_dir: Path,
    m2_dir: Path,
    seed: int = 202611,
    num_workers: int = 16,
    command_str: str = "",
) -> dict[str, Any]:
    """Build Probe 1A zero-leaf regular `K_{4,4}` torus dataset (`data/probe1a_k24_reg/`)."""
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_dir = out_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)

    assert vocab_path.exists() and haystack_cache_path.exists()
    assert (p20_dir / "train.jsonl").exists()
    assert (m2_dir / "eval/vt_final_800.jsonl").exists()
    assert (m2_dir / "eval/musique_16k_256.jsonl").exists()
    assert (m2_dir / "eval/guardrails_full_ifeval541.jsonl").exists()

    # 1. Copy read-only vocab_contract & shared eval files from data/m2_16k_v2/
    shutil.copy2(vocab_path, out_dir / "vocab_contract.json")
    for fname in ("vt_final_800.jsonl", "musique_16k_256.jsonl", "guardrails_full_ifeval541.jsonl"):
        shutil.copy2(m2_dir / "eval" / fname, eval_dir / fname)

    tok_main = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    im_end_id = tok_main.encode(IM_END, add_special_tokens=False)[0]
    think_close_ids = tok_main.encode("<think>\n\n</think>\n\n", add_special_tokens=False)

    # 2. Index ALL p20/m2 eval files so vt_reg_k24_id_400 has ZERO 13-word overlap with them
    t_sh = time.monotonic()
    other_eval_sh = FastShingleIndex()
    other_eval_files = [
        m2_dir / "eval/vt_final_800.jsonl",
        m2_dir / "eval/vt_in_template_400.jsonl",
        m2_dir / "eval/vt_v2_id_400.jsonl",
        m2_dir / "eval/vt_v2_ood_400.jsonl",
        m2_dir / "eval/musique_16k_256.jsonl",
        m2_dir / "eval/guardrails_200.jsonl",
        m2_dir / "eval/guardrails_full_ifeval541.jsonl",
        m2_dir / "eval/guardrails_full_gsm8k1319_ifeval541.jsonl",
    ]
    for ef in other_eval_files:
        if not ef.exists():
            continue
        with ef.open("r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if "input_ids" in r:
                    other_eval_sh.add_text(_strip_chatml_tags(tok_main.decode(r["input_ids"], skip_special_tokens=False)))
                elif "prompt" in r:
                    other_eval_sh.add_text(r["prompt"])
                elif "question" in r:
                    other_eval_sh.add_text(r["question"])
    n_other_eval_sh = other_eval_sh.finalize()
    print(f"[Probe1A] Indexed {n_other_eval_sh:,} p20/m2 eval 13-word shingles in {time.monotonic()-t_sh:.1f}s", flush=True)

    # 3. Extract clean non-overlapping PG19 val segments for vt_reg_k24_id_400
    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    train_entities: list[str] = vocab["train_entities"]
    eval_entities: list[str] = vocab["eval_entities"]
    hc = json.loads(haystack_cache_path.read_text(encoding="utf-8"))
    pg19_train_pool = CleanHaystackPool(hc["pg19_train"], "pg19_train")
    gh_train_pool = CleanHaystackPool(hc["gh_train"], "ghrepos_train")
    pg19_val_clean_pool, n_clean_val_slices = _extract_clean_pg19_val_pool(hc["pg19_val"], other_eval_sh)
    print(
        f"[Probe1A] Extracted {n_clean_val_slices} clean non-overlapping PG19-val 24K-char slices "
        f"({len(pg19_val_clean_pool.docs)} packed 96K docs)",
        flush=True,
    )

    rng = random.Random(seed)
    n_eval = 400
    n_a1 = 1434
    eval_sched = make_k24_reg_schedule(n_eval, rng)
    train_sched = make_k24_reg_schedule(n_a1, rng)
    assert Counter(eval_sched) == {2: 160, 3: 140, 4: 100}

    # 4. Generate 400 eval/vt_reg_k24_id_400.jsonl + 1,434 forked A1_reg_k24 train rows in parallel
    _MP_SHARED.clear()
    _MP_SHARED.update(
        {
            "train_entities": train_entities,
            "eval_entities": eval_entities,
            "pg19_train_pool": pg19_train_pool,
            "gh_train_pool": gh_train_pool,
            "pg19_val_clean_pool": pg19_val_clean_pool,
            "forbidden_eval_sh": other_eval_sh,
        }
    )
    t_gen = time.monotonic()
    ctx_mp = mp.get_context("fork")
    with ctx_mp.Pool(processes=num_workers, initializer=_mp_worker_init) as pool:
        ev_args = [(i, h, seed * 100_000 + 50_000 + i) for i, h in enumerate(eval_sched)]
        eval_rows = pool.map(_worker_reg_eval, ev_args, chunksize=8)
        tr_args = [(i, h, seed * 100_000 + i) for i, h in enumerate(train_sched)]
        a1_rows = pool.map(_worker_reg_train, tr_args, chunksize=8)
    _MP_SHARED.clear()
    assert len(eval_rows) == n_eval and len(a1_rows) == n_a1

    eval_reg_path = eval_dir / "vt_reg_k24_id_400.jsonl"
    with eval_reg_path.open("w", encoding="utf-8") as f:
        for r in eval_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    del eval_rows
    print(f"[Probe1A] Generated {n_eval} eval + {n_a1} train rows ({n_a1*4} branches) in {time.monotonic()-t_gen:.1f}s", flush=True)

    # 5. Splice into exact 7:1 block layout of data/p20_16k_v1/train.jsonl (preserving 966 non-A1 rows bit-for-bit!)
    train_out_path = out_dir / "train.jsonl"
    a1_ptr = 0
    bucket_counts: Counter[str] = Counter()
    buckets_seq: list[str] = []
    non_a1_count = 0
    with (p20_dir / "train.jsonl").open("r", encoding="utf-8") as fin, train_out_path.open("w", encoding="utf-8") as fout:
        for line in fin:
            r = json.loads(line)
            b = r["bucket"]
            buckets_seq.append(b)
            bucket_counts[b] += 1
            if b == "A1":
                fout.write(json.dumps(a1_rows[a1_ptr], ensure_ascii=False) + "\n")
                a1_ptr += 1
            else:
                fout.write(line)
                non_a1_count += 1
    assert a1_ptr == n_a1 and len(buckets_seq) == 2400 and non_a1_count == 966
    assert dict(bucket_counts) == {"A1": 1434, "A2": 126, "A3": 180, "A4": 360, "R1": 150, "R2": 150}
    strict_7_1_blocks = sum(
        1 for i in range(0, len(buckets_seq), 8) if sum(x in ("R1", "R2") for x in buckets_seq[i : i + 8]) == 1
    )
    assert strict_7_1_blocks == 300
    del a1_rows

    # 6. Build shingle index for vt_reg_k24_id_400 + combined eval shingle index (vt_reg + all p20/m2 evals)
    t_ver = time.monotonic()
    reg_eval_sh = FastShingleIndex()
    all_eval_sh = FastShingleIndex()
    reg_eval_lines = eval_reg_path.read_text(encoding="utf-8").splitlines()
    for ln in reg_eval_lines:
        r = json.loads(ln)
        c = _strip_chatml_tags(tok_main.decode(r["input_ids"], skip_special_tokens=False))
        reg_eval_sh.add_text(c)
        all_eval_sh.add_text(c)
    for ef in other_eval_files:
        if not ef.exists():
            continue
        with ef.open("r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if "input_ids" in r:
                    all_eval_sh.add_text(_strip_chatml_tags(tok_main.decode(r["input_ids"], skip_special_tokens=False)))
                elif "prompt" in r:
                    all_eval_sh.add_text(r["prompt"])
                elif "question" in r:
                    all_eval_sh.add_text(r["question"])
    n_reg_eval_sh = reg_eval_sh.finalize()
    n_all_eval_sh = all_eval_sh.finalize()

    # Check non-A1 rows in probe1a train + p20/m2 train against vt_reg_k24_id_400 (0 overlaps!)
    ov_non_a1_vs_reg_eval = 0
    with train_out_path.open("r", encoding="utf-8") as f:
        for line in f:
            if '"bucket": "A1"' in line[:200]:
                continue
            r = json.loads(line)
            ov_non_a1_vs_reg_eval += reg_eval_sh.count_overlaps(
                _strip_chatml_tags(tok_main.decode(r["input_ids"], skip_special_tokens=False))
            )
    del tok_main

    # 7. Parallel from-disk verification of ALL 400 eval rows AND ALL 1,434 A1 train rows (5,736 branches)!
    a1_disk_lines: list[str] = []
    with train_out_path.open("r", encoding="utf-8") as f:
        for line in f:
            if '"bucket": "A1"' in line[:200]:
                a1_disk_lines.append(line)
    assert len(a1_disk_lines) == n_a1

    _MP_SHARED.clear()
    _MP_SHARED.update(
        {
            "im_end_id": im_end_id,
            "think_close_ids": think_close_ids,
            "train_ent_set": set(train_entities),
            "eval_ent_set": set(eval_entities),
            "other_eval_sh": other_eval_sh,
            "eval_sh_full": all_eval_sh,
        }
    )
    with ctx_mp.Pool(processes=num_workers, initializer=_mp_worker_init) as pool:
        eval_res = pool.map(_worker_verify_reg_eval_row, reg_eval_lines, chunksize=8)
        train_res = pool.map(_worker_verify_a1_row, a1_disk_lines, chunksize=12)
    _MP_SHARED.clear()

    def _agg_reg_audits(aud_items: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(aud_items)
        hdist: Counter[int] = Counter()
        mb_tot = rel_u = dist_g = zero_lf = exact4 = min_ext = uk4 = 0
        walk_all = wl_any = h1 = deg_h1 = cwl = last_u = suf2_u = suf2_n = suf3_u = suf3_n = d0_u = da_u = 0
        post_pass = bg_col = 0
        cwl_min = 999
        post_max_dev = 0.0
        for item in aud_items:
            k = item["hops"]
            hdist[k] += 1
            mb_tot += item["mb_cnt"]
            bg_col += item["bg_col"]
            a = item["aud"]
            rel_u += int(a["relation_unique_valid"])
            dist_g += int(a["gold_nodes_distinct"])
            zero_lf += int(a["zero_out_deg_nodes_count"] == 0 and a["zero_in_deg_nodes_count"] == 0)
            exact4 += int(a["all_nodes_exact_4_regular"])
            min_ext += int(a["min_extending_decoys_strict"] == 3)
            uk4 += int(a["uk_cand_size"] == 4)
            walk_all += int(a["topology_walk_determines_all_inter"])
            wl_any += int(a["topology_wl_determines_any_inter"])
            h1 += int(a["opus_h1_hop0_lane_walk_solvable"])
            deg_h1 += int(a["degree_sig_hop0_walk_solvable"])
            cwl += int(a["prefix_cond_wl_any_hop_solvable"])
            cwl_min = min(cwl_min, int(a["prefix_cond_wl_min_class_size"]))
            last_u += int(a["last_rel_unique_solves"])
            if k >= 3:
                suf2_n += 1
                suf2_u += int(a["suffix_last2_unique_solves"])
            if k >= 4:
                suf3_n += 1
                suf3_u += int(a["suffix_last3_unique_solves"])
            d0_u += int(a["drop_hop0_unique_solves"])
            da_u += int(a["drop_any_hop_unique_solves"])
            post_pass += int(a["posterior_exact_chance_pass"])
            post_max_dev = max(post_max_dev, float(a["posterior_max_prob_dev"]))

        assert rel_u == n and dist_g == n and zero_lf == n and exact4 == n and min_ext == n and uk4 == n
        assert walk_all == 0 and wl_any == 0 and h1 == 0 and deg_h1 == 0 and cwl == 0 and cwl_min == 4
        assert last_u == 0 and suf2_u == 0 and suf3_u == 0 and d0_u == 0 and da_u == 0
        assert post_pass == n and post_max_dev <= 1e-9 and bg_col == 0
        return {
            "items": n,
            "hop_distribution": {str(k): int(v) for k, v in sorted(hdist.items())},
            "hop_microblocks_verified": mb_tot,
            "relation_unique_valid_rate": 1.0,
            "gold_nodes_distinct_rate": 1.0,
            "zero_leaves_rate": 1.0,
            "all_nodes_exact_4_regular_rate": 1.0,
            "uk_size_4_rate": 1.0,
            "min_3_extending_decoys_rate": 1.0,
            "prefix_cond_wl_min_class_size_global": cwl_min,
            "all_attack_unique_solvable_rate": 0.0,
            "posterior_exact_chance_pass_rate": 1.0,
            "posterior_max_prob_dev_global": post_max_dev,
            "accidental_bg_collisions_total": bg_col,
        }

    eval_ov_other = sum(r["ov_other_evals"] for r in eval_res)
    train_ov_all_eval = sum(r["overlaps"] for r in train_res)
    train_clusters = {r["cluster_id"] for r in train_res}
    eval_clusters = {r["cluster_id"] for r in eval_res}

    assert eval_ov_other == 0, f"vt_reg_k24_id_400 vs p20/m2 evals overlaps={eval_ov_other}"
    assert train_ov_all_eval == 0, f"probe1a A1 train vs all evals overlaps={train_ov_all_eval}"
    assert ov_non_a1_vs_reg_eval == 0, f"probe1a non-A1 train vs vt_reg_k24_id_400 overlaps={ov_non_a1_vs_reg_eval}"

    eval_audit_summary = _agg_reg_audits(eval_res)
    train_branch_items = [bs for rr in train_res for bs in rr["branches"]]
    assert len(train_branch_items) == n_a1 * 4 == 5736
    train_audit_summary = _agg_reg_audits(train_branch_items)
    train_audit_summary["rows"] = n_a1
    train_audit_summary["clusters"] = len(train_clusters)
    eval_audit_summary["clusters"] = len(eval_clusters)

    # 8. Write SHA256SUMS + manifest.json
    all_files = [
        out_dir / "vocab_contract.json",
        out_dir / "train.jsonl",
        eval_dir / "vt_reg_k24_id_400.jsonl",
        eval_dir / "vt_final_800.jsonl",
        eval_dir / "musique_16k_256.jsonl",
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
        "schema_version": "loopattn.probe1a_k24_reg_manifest.v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "training_ready": True,
        "command": command_str,
        "cwd": str(Path.cwd()),
        "git_commit": "unknown",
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
        "wall_time_sec": round(time.monotonic() - t0, 3),
        "verify_wall_time_sec": round(time.monotonic() - t_ver, 3),
        "train_counts": {
            "total_rows": 2400,
            "buckets": dict(sorted(bucket_counts.items())),
            "strict_7_to_1_blocks": strict_7_1_blocks,
            "non_a1_rows_bit_identical_to_p20": non_a1_count,
        },
        "a1_reg_k24_train_audit": train_audit_summary,
        "vt_reg_k24_id_400_audit": eval_audit_summary,
        "eval_counts": {
            "vt_reg_k24_id_400": 400,
            "vt_final_800": 800,
            "musique_16k_256": 256,
            "guardrails_full_ifeval541": 641,
        },
        "cleanroom_13word_overlaps": {
            "probe1a_a1_train_vs_all_evals_full": train_ov_all_eval,
            "probe1a_non_a1_train_vs_vt_reg_k24_id_400": ov_non_a1_vs_reg_eval,
            "vt_reg_k24_id_400_vs_all_p20_m2_evals": eval_ov_other,
            "indexed_all_eval_13word_shingles": n_all_eval_sh,
            "indexed_vt_reg_13word_shingles": n_reg_eval_sh,
        },
        "sha256sums": sha_map,
    }
    manifest_path = out_dir / "manifest.json"
    tmp_m = manifest_path.with_suffix(".json.tmp")
    tmp_m.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp_m.replace(manifest_path)

    print(
        f"[Probe1A-Verify] ALL 5,736 TRAIN BRANCHES + 400 EVAL ROWS PASS in {manifest['wall_time_sec']}s! "
        f"zero_leaves=100%, exact_4_regular=100%, posterior_max_dev={train_audit_summary['posterior_max_prob_dev_global']:.2e}/{eval_audit_summary['posterior_max_prob_dev_global']:.2e}, "
        f"overlaps=0, 6/6 SHA256SUMS -> {manifest_path}",
        flush=True,
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build & verify M3 A1 v2 / M2 16K v2 / Probe 1A regular k=2..4 dataset (CPU-only).")
    parser.add_argument("--mode", choices=("pilot", "m2_16k_v2", "probe1a_k24_reg"), default="pilot")
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--vocab-path", type=str, default=str(DEFAULT_VOCAB_PATH))
    parser.add_argument("--haystack-cache", type=str, default=str(DEFAULT_HAYSTACK_CACHE))
    parser.add_argument("--p20-dir", type=str, default=str(DEFAULT_P20_DIR))
    parser.add_argument("--m2-dir", type=str, default=str(DEFAULT_M2_DIR))
    parser.add_argument("--v4-pilot-dir", type=str, default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--n-train", type=int, default=200)
    parser.add_argument("--n-id", type=int, default=400)
    parser.add_argument("--n-ood", type=int, default=400)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--num-workers", type=int, default=16)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    vocab_path = Path(args.vocab_path)
    haystack_cache = Path(args.haystack_cache)
    p20_dir = Path(args.p20_dir)
    m2_dir = Path(args.m2_dir)
    v4_pilot_dir = Path(args.v4_pilot_dir)
    cmd_str = " ".join([sys.executable, *sys.argv])

    if args.mode == "probe1a_k24_reg":
        build_probe1a_k24_reg_dataset(
            out_dir=out_dir,
            vocab_path=vocab_path,
            haystack_cache_path=haystack_cache,
            p20_dir=p20_dir,
            m2_dir=m2_dir,
            seed=args.seed,
            num_workers=args.num_workers,
            command_str=cmd_str,
        )
    elif args.mode == "m2_16k_v2":
        build_m2_16k_v2_dataset(
            out_dir=out_dir,
            vocab_path=vocab_path,
            haystack_cache_path=haystack_cache,
            p20_dir=p20_dir,
            v4_pilot_dir=v4_pilot_dir,
            seed=args.seed,
            num_workers=args.num_workers,
            command_str=cmd_str,
        )
    elif args.verify_only:
        verify_and_write_manifest(out_dir, vocab_path, p20_dir, args.seed, 0.0, cmd_str)
    else:
        build_v4_pilot_datasets(
            out_dir=out_dir,
            vocab_path=vocab_path,
            haystack_cache_path=haystack_cache,
            p20_dir=p20_dir,
            n_train=args.n_train,
            n_id=args.n_id,
            n_ood=args.n_ood,
            seed=args.seed,
            num_workers=args.num_workers,
            command_str=cmd_str,
        )


if __name__ == "__main__":
    main()
