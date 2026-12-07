"""Unit & disk-artifact tests for M3 A1 v2 / VT-v2 anti-shortcut datasets (`scripts/data/build_v4_a1_dataset.py`).

Covers:
  1. Non-vacuity of Gate 4b auditor:
       - Catches v1 dead-end-decoy graphs at 100% walk & 1-WL solvability.
       - Catches Opus #96 hop-0-plus-lane-walk shortcut (shared high-in-degree `s`-nodes)
         at 100% `opus_h1_hop0_lane_walk_solvable` and `prefix_cond_wl_any_hop_solvable`.
  2. All 3 upgraded v2 topology families (`symmetric_k44_dag`, `cross_hop_merge_dag`,
     `cycles_and_merges`) across ALL hop lengths `k = 2..12`:
       - 100% relation-unique deterministic paths, zero duplicate `(src, rel)` pairs, `D_out = 4`
         on every gold node including `e_k`.
       - Every gold hop `h = 0..k-1` has `>= 2` extending decoy edges extending `>= (k - h)` hops.
       - Gate 4b: 0% (`<= 10%`) walk-pruning, unconditional 1-WL, Opus #96 H1 lane-walk,
         generalized `(in_deg, out_deg)` walk, AND prefix-conditional 1-WL anchored at `{e_0..e_h}`
         for EVERY `h = 0..k-1` (equivalence class size `>= 3` on EVERY remaining hop & final
         answer; `100%` of hops require relation reading!).
       - Zero `gold_set`/decoy vs `bg` accidental collisions.
       - Strict DAG (`0%` cycles) for `symmetric_k44_dag` & `cross_hop_merge_dag`; `100%`
         gold-incident cycles + skip merges for `cycles_and_merges`.
  3. Exact `30% k=2..4 : 50% k=5..8 : 20% k=9..12` hop distribution & 75/25 ID topology mix.
  4. Full disk-artifact audit of `data/v4_a1_pilot/` (manifest, SHA256SUMS, Gate 4b + Opus #96
     H1/H2 + conditional 1-WL across all 1,600 generated chains/items, exact `gold_hop_microblocks`
     alignment, entity disjointness, 64-aligned prefix forking, zero `Answer:/Evidence:` target
     leaks, and 0 13-word shingle overlaps against `p20` evals and `p20 train.jsonl`).
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

import pytest
from transformers import AutoTokenizer

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.data.build_p20_16k_dataset import (
    IM_END,
    MAX_GOLD_BLOCKS,
    MODEL_ID,
    R_BLOCK,
    SEQ_LEN,
    W_LOCAL,
    FastShingleIndex,
    _RELATIONS,
    _norm_ans_str,
    _strip_chatml_tags,
)
from scripts.data.build_v4_a1_dataset import (
    DEFAULT_M2_DIR,
    DEFAULT_OUT_DIR,
    DEFAULT_P20_DIR,
    DEFAULT_PROBE1A_DIR,
    DEFAULT_VOCAB_PATH,
    REGULAR_TORUS_FAMILY,
    TOPOLOGY_FAMILIES,
    TOTAL_FACTS_PER_ROW,
    audit_graph_topology,
    build_disjoint_4regular_background_facts,
    build_disjoint_background_facts,
    build_regular_k44_torus_subgraph,
    build_v2_branch_subgraph,
    make_hop_and_topology_schedule,
    make_k24_reg_schedule,
    parse_facts_from_text,
)


def _make_v1_dead_end_graph(hops: int, rng: random.Random) -> tuple[list[tuple[str, str, str]], str, list[str], str]:
    """Construct a synthetic v1-style A1 graph where all competitor decoys are dead-end leaves."""
    ents = [f"V1E{i:04d}" for i in range(600)]
    nodes = ents[: hops + 1]
    rels = [rng.choice(_RELATIONS) for _ in range(hops)]
    ptr = hops + 1
    triples: list[tuple[str, str, str]] = []
    for h in range(hops):
        u, v, rg = nodes[h], nodes[h + 1], rels[h]
        triples.append((u, rg, v))
        for ra in _RELATIONS:
            if ra == rg:
                continue
            triples.append((u, ra, ents[ptr]))
            ptr += 1
    bg_srcs = ents[ptr : ptr + 40]
    bg_targs = ents[ptr + 40 : ptr + 240]
    for src in bg_srcs:
        ts = rng.sample(bg_targs, 4)
        for rel, dst in zip(_RELATIONS, ts):
            triples.append((src, rel, dst))
    return triples, nodes[0], rels, nodes[-1]


def _make_broken_shared_s_lane_graph(hops: int, rng: random.Random) -> tuple[list[tuple[str, str, str]], str, list[str], str]:
    """Reproduce the #96 broken extending_tree (in-degree 1 lanes + high-in-degree shared s0/s1)."""
    ents = [f"BRK{i:04d}" for i in range(600)]
    ptr = 0

    def take() -> str:
        nonlocal ptr
        v = ents[ptr]
        ptr += 1
        return v

    rels = [rng.choice(_RELATIONS) for _ in range(hops)]
    e = [take() for _ in range(hops + 1)]
    a = {h: take() for h in range(1, hops + 1)}
    b = {h: take() for h in range(1, hops + 1)}
    s0 = {h: take() for h in range(1, hops + 1)}
    s1 = {h: take() for h in range(2, hops + 1)}
    triples: list[tuple[str, str, str]] = []

    def add4(src: str, forced_r: str | None, t0: str, t1: str, t2: str, t3: str) -> None:
        if forced_r is not None:
            others = [r for r in _RELATIONS if r != forced_r]
            triples.append((src, forced_r, t0))
            for r, t in zip(others, (t1, t2, t3)):
                triples.append((src, r, t))
        else:
            for r, t in zip(_RELATIONS, (t0, t1, t2, t3)):
                triples.append((src, r, t))

    add4(e[0], rels[0], e[1], a[1], b[1], s0[1])
    for h in range(1, hops):
        add4(e[h], rels[h], e[h + 1], s0[h + 1], s1[h + 1], take())
        add4(a[h], None, a[h + 1], s0[h + 1], s1[h + 1], take())
        add4(b[h], None, b[h + 1], s0[h + 1], s1[h + 1], take())
        for sn in ([s0[h]] if h == 1 else [s0[h], s1[h]]):
            add4(sn, None, s0[h + 1], s1[h + 1], take(), take())
    for node in (e[hops], a[hops], b[hops], s0[hops], s1[hops]):
        add4(node, None, take(), take(), take(), take())
    return triples, e[0], rels, e[-1]


# ==============================================================================
# Unit Tests (Fast, Deterministic, CPU-Only)
# ==============================================================================


def _make_broken_random_k44_coalescence_graph(hops: int, rng: random.Random) -> tuple[list[tuple[str, str, str]], str, list[str], str]:
    """Reproduce the #103 non-Latin K_{4,4} graph with independent random decoy relations (coalesces!)."""
    ents = [f"COL{i:04d}" for i in range(600)]
    ptr = 0

    def take() -> str:
        nonlocal ptr
        v = ents[ptr]
        ptr += 1
        return v

    rels = [rng.choice(_RELATIONS) for _ in range(hops)]
    e0 = take()
    U = {h: [take(), take(), take(), take()] for h in range(1, hops + 1)}
    triples: list[tuple[str, str, str]] = []

    def add4(src: str, forced_r: str | None, targets: list[str]) -> None:
        if forced_r is not None:
            others = [r for r in _RELATIONS if r != forced_r]
            rng.shuffle(others)
            triples.append((src, forced_r, targets[0]))
            for r, t in zip(others, targets[1:]):
                triples.append((src, r, t))
        else:
            rs = list(_RELATIONS)
            rng.shuffle(rs)
            for r, t in zip(rs, targets):
                triples.append((src, r, t))

    add4(e0, rels[0], U[1])
    for h in range(1, hops):
        add4(U[h][0], rels[h], U[h + 1])
        for di in range(1, 4):
            add4(U[h][di], None, U[h + 1])
    for ui in range(4):
        add4(U[hops][ui], None, [take(), take(), take(), take()])
    return triples, e0, rels, U[hops][0]


def test_gate4b_catches_verifier103_random_coalescence_shortcut() -> None:
    """Regression test (#103/#105): Probabilistic posterior Gate 4b MUST catch non-Latin K_{4,4} coalescence."""
    rng = random.Random(2026)
    drop0_wins = 0
    posterior_fails = 0
    n_trials = 30
    for _ in range(n_trials):
        triples, e0, rels, ans = _make_broken_random_k44_coalescence_graph(10, rng)
        aud = audit_graph_topology(triples, e0, rels, ans)
        if not aud["posterior_exact_chance_pass"]:
            posterior_fails += 1
        if aud["drop_hop0_unique_solves"]:
            drop0_wins += 1
    assert posterior_fails == n_trials
    assert drop0_wins >= n_trials // 2


def test_gate4b_catches_v1_dead_end_shortcut() -> None:
    """Verify Gate 4b auditor catches v1 dead-end graphs at 100% topology solvability."""
    rng = random.Random(7)
    for k in (2, 3, 5, 8):
        triples, e0, rels, ans = _make_v1_dead_end_graph(k, rng)
        aud = audit_graph_topology(triples, e0, rels, ans)
        assert aud["relation_unique_valid"] is True
        assert aud["topology_walk_determines_all_inter"] is True
        assert aud["topology_stepwise_determines_all_inter"] is True
        assert aud["topology_wl_determines_all_inter"] is True
        assert aud["prefix_cond_wl_any_hop_solvable"] is True
        assert aud["min_extending_decoys_strict"] == 0
        assert aud["has_cycle_full_graph"] is False


def test_gate4b_catches_opus96_hop0_lane_walk_shortcut() -> None:
    """Regression test (#96): Gate 4b MUST catch the hop-0-relation + (in_deg==1, out_deg>0) lane shortcut."""
    rng = random.Random(13)
    for k in (2, 4, 8, 12):
        triples, e0, rels, ans = _make_broken_shared_s_lane_graph(k, rng)
        aud = audit_graph_topology(triples, e0, rels, ans)
        # Unconditional 1-WL misses it (3-way symmetry from e_0), ...
        assert aud["topology_wl_determines_any_inter"] is False
        # ... but upgraded Opus #96 H1 + degree-sig + prefix-conditional 1-WL ALL catch it 100%!
        assert aud["opus_h1_hop0_lane_walk_solvable"] is True
        assert aud["degree_sig_hop0_walk_solvable"] is True
        assert aud["prefix_cond_wl_any_hop_solvable"] is True
        assert aud["opus_h2_frac_hops_needing_relation"] == pytest.approx(1.0 / k, abs=1e-5)


@pytest.mark.parametrize("topology_family", TOPOLOGY_FAMILIES)
def test_v2_topology_all_hops_gate4b_and_zero_collisions(topology_family: str) -> None:
    """Verify all 3 upgraded v2 families across k=2..12 defeat walk, 1-WL, Opus H1/H2, and cond-1-WL."""
    pool = [f"ENT{i:04d}" for i in range(1600)]
    rng = random.Random(42 + TOPOLOGY_FAMILIES.index(topology_family) * 100)

    for k in range(2, 13):
        fg = rng.sample(pool, 120)
        spec = build_v2_branch_subgraph(0, k, topology_family, fg, rng)
        bg_facts, bg_used = build_disjoint_background_facts(
            target_total_facts=TOTAL_FACTS_PER_ROW,
            current_fact_count=len(spec["facts"]),
            entity_pool=pool,
            foreground_entities=spec["used_entities"],
            allow_bg_cycles=(topology_family == "cycles_and_merges"),
            rng=rng,
        )
        all_facts = spec["facts"] + bg_facts
        assert len(all_facts) == TOTAL_FACTS_PER_ROW
        rng.shuffle(all_facts)
        triples = parse_facts_from_text("".join(t for _, t in all_facts))
        assert len(triples) == TOTAL_FACTS_PER_ROW

        aud = audit_graph_topology(
            triples,
            start_entity=spec["start_entity"],
            relations=spec["relations"],
            expected_answer=spec["answer"],
            foreground_entities=spec["used_entities"],
            bg_entities=bg_used,
        )
        assert aud["relation_unique_valid"] is True
        assert aud["dup_src_rel_count"] == 0
        assert all(d == 4 for d in aud["gold_out_degs"])
        assert aud["gold_answer_out_deg"] == 4
        assert aud["min_extending_decoys_strict"] >= 2
        assert aud["min_extending_decoys_inclusive"] >= 2
        assert aud["topology_walk_determines_all_inter"] is False
        assert aud["topology_walk_determines_any_inter"] is False
        assert aud["topology_stepwise_determines_all_inter"] is False
        assert aud["topology_wl_determines_all_inter"] is False
        assert aud["topology_wl_determines_any_inter"] is False
        assert aud["topology_wl_determines_answer"] is False
        assert aud["opus_h1_hop0_lane_walk_solvable"] is False
        assert aud["opus_h2_frac_hops_needing_relation"] == 1.0
        assert aud["degree_sig_hop0_walk_solvable"] is False
        assert aud["degree_sig_frac_hops_needing_relation"] == 1.0
        assert aud["prefix_cond_wl_any_hop_solvable"] is False
        assert aud["prefix_cond_wl_frac_hops_needing_relation"] == 1.0
        assert aud["prefix_cond_wl_min_class_size"] >= 3
        assert aud["prefix_cond_wl_future_min_class_size"] >= 3
        assert aud["last_rel_unique_solves"] is False
        assert aud["suffix_last2_unique_solves"] is False
        assert aud["suffix_last3_unique_solves"] is False
        assert aud["drop_hop0_unique_solves"] is False
        assert aud["drop_any_hop_unique_solves"] is False
        assert aud["posterior_exact_chance_pass"] is True
        assert aud["posterior_max_prob_dev"] <= 1e-9
        assert aud["accidental_bg_collisions"] == 0

        if topology_family == "symmetric_k44_dag":
            assert aud["prefix_cond_wl_min_class_size"] == 4
            assert aud["prefix_cond_wl_future_min_class_size"] == 4
            assert aud["has_skip_hop_merge"] is False
            assert aud["has_cycle_full_graph"] is False
            assert aud["has_gold_incident_cycle"] is False
        elif topology_family == "cross_hop_merge_dag":
            assert aud["prefix_cond_wl_min_class_size"] == 3
            assert aud["has_skip_hop_merge"] is True
            assert aud["has_cycle_full_graph"] is False
            assert aud["has_gold_incident_cycle"] is False
        else:
            assert aud["prefix_cond_wl_min_class_size"] == 3
            assert aud["has_skip_hop_merge"] is True
            assert aud["has_cycle_full_graph"] is True
            assert aud["has_gold_incident_cycle"] is True


def test_four_forked_branches_fit_within_1024_facts_even_at_k12() -> None:
    """Verify 4 entity-disjoint k=12 branches + disjoint bg fit in exact 1,024 facts with 0 collisions."""
    pool = [f"TR{i:04d}" for i in range(6400)]
    rng = random.Random(99)
    for fam in ("symmetric_k44_dag", "cross_hop_merge_dag"):
        sample_pool = rng.sample(pool, 4 * 120)
        fg_all: set[str] = set()
        facts = []
        specs = []
        for b in range(4):
            sl = sample_pool[b * 120 : (b + 1) * 120]
            sp = build_v2_branch_subgraph(b, 12, fam, sl, rng)
            assert fg_all.isdisjoint(sp["used_entities"])
            fg_all.update(sp["used_entities"])
            facts.extend(sp["facts"])
            specs.append(sp)
        assert len(facts) <= TOTAL_FACTS_PER_ROW
        bg_facts, bg_used = build_disjoint_background_facts(
            TOTAL_FACTS_PER_ROW, len(facts), pool, fg_all, allow_bg_cycles=False, rng=rng
        )
        all_facts = facts + bg_facts
        assert len(all_facts) == TOTAL_FACTS_PER_ROW
        triples = parse_facts_from_text("".join(t for _, t in all_facts))
        for sp in specs:
            aud = audit_graph_topology(
                triples, sp["start_entity"], sp["relations"], sp["answer"], fg_all, bg_used
            )
            assert aud["relation_unique_valid"] is True
            assert aud["opus_h1_hop0_lane_walk_solvable"] is False
            assert aud["prefix_cond_wl_any_hop_solvable"] is False
            assert aud["degree_sig_frac_hops_needing_relation"] == 1.0
            assert aud["last_rel_unique_solves"] is False
            assert aud["drop_hop0_unique_solves"] is False
            assert aud["drop_any_hop_unique_solves"] is False
            assert aud["posterior_exact_chance_pass"] is True
            assert aud["posterior_max_prob_dev"] <= 1e-9
            assert aud["has_cycle_full_graph"] is False
            assert aud["accidental_bg_collisions"] == 0


def test_hop_and_topology_schedule_ratios() -> None:
    """Verify exact 30:50:20 hop bucket split and 75:25 ID vs 100% OOD topology split."""
    rng = random.Random(2026)
    for n in (200, 400):
        sched_id = make_hop_and_topology_schedule(n, "id", rng)
        assert len(sched_id) == n
        short = sum(1 for h, _ in sched_id if 2 <= h <= 4)
        mid = sum(1 for h, _ in sched_id if 5 <= h <= 8)
        long_ = sum(1 for h, _ in sched_id if 9 <= h <= 12)
        assert short == round(n * 0.30)
        assert mid == round(n * 0.50)
        assert long_ == n - short - mid
        topos = Counter(t for _, t in sched_id)
        assert topos["cross_hop_merge_dag"] == round(n * 0.25)
        assert topos["symmetric_k44_dag"] == n - round(n * 0.25)

        sched_ood = make_hop_and_topology_schedule(n, "ood", rng)
        assert all(t == "cycles_and_merges" for _, t in sched_ood)


# ==============================================================================
# Disk-Artifact Integration Tests on `data/v4_a1_pilot/`
# ==============================================================================


@pytest.fixture(scope="module")
def v4_manifest() -> dict:
    mpath = DEFAULT_OUT_DIR / "manifest.json"
    if not mpath.exists():
        pytest.skip(f"{mpath} not built yet")
    return json.loads(mpath.read_text(encoding="utf-8"))


def test_disk_manifest_sha256_and_gate4b_summary(v4_manifest: dict) -> None:
    """Verify manifest repro fields, SHA256SUMS, upgraded Gate 4b (0.0%), and zero shingle overlap."""
    assert v4_manifest["training_ready"] is True
    assert v4_manifest["conda_env"] == "loopattn"
    assert len(v4_manifest["code_sha256"]) == 64
    assert len(v4_manifest["base_model_sha"]) >= 16

    sha_lines = (DEFAULT_OUT_DIR / "SHA256SUMS").read_text(encoding="utf-8").strip().splitlines()
    assert len(sha_lines) == 3
    for line in sha_lines:
        digest, fname = line.split()
        h = hashlib.sha256((DEFAULT_OUT_DIR / fname).read_bytes()).hexdigest()
        assert h == digest == v4_manifest["sha256sums"][fname]

    splits = v4_manifest["splits"]
    assert splits["a1_v2_train_smoke"]["rows"] == 200
    assert splits["a1_v2_train_smoke"]["branches_or_items"] == 800
    assert splits["vt_v2_id_400"]["rows"] == 400
    assert splits["vt_v2_ood_400"]["rows"] == 400

    for name in ("a1_v2_train_smoke", "vt_v2_id_400", "vt_v2_ood_400"):
        st = splits[name]
        assert st["hop_bucket_fractions"] == {"k_2_to_4": 0.3, "k_5_to_8": 0.5, "k_9_to_12": 0.2}
        g4b = st["gate_4b"]
        assert g4b["relation_unique_valid_rate"] == 1.0
        assert g4b["min_2_extending_decoys_strict_rate"] == 1.0
        assert g4b["topology_walk_all_inter_solvable_rate"] == 0.0
        assert g4b["topology_wl_any_inter_solvable_rate"] == 0.0
        assert g4b["topology_wl_answer_solvable_rate"] == 0.0
        assert g4b["opus_h1_hop0_lane_walk_solvable_rate"] == 0.0
        assert g4b["opus_h2_mean_frac_hops_needing_relation"] == 1.0
        assert g4b["degree_sig_hop0_walk_solvable_rate"] == 0.0
        assert g4b["degree_sig_mean_frac_hops_needing_relation"] == 1.0
        assert g4b["prefix_cond_wl_any_hop_solvable_rate"] == 0.0
        assert g4b["prefix_cond_wl_mean_frac_hops_needing_relation"] == 1.0
        assert g4b["prefix_cond_wl_min_class_size_global"] >= 3
        assert g4b["last_rel_unique_solvable_rate"] == 0.0
        assert g4b["suffix_last2_unique_solvable_rate"] == 0.0
        assert g4b["suffix_last3_unique_solvable_rate"] == 0.0
        assert g4b["drop_hop0_unique_solvable_rate"] == 0.0
        assert g4b["drop_any_hop_unique_solvable_rate"] == 0.0
        assert g4b["posterior_exact_chance_pass_rate"] == 1.0
        assert g4b["posterior_max_prob_dev_global"] <= 1e-9
        assert g4b["accidental_bg_collisions_total"] == 0

    assert splits["a1_v2_train_smoke"]["gate_4b"]["has_skip_hop_merge_rate"] == 0.25
    assert splits["a1_v2_train_smoke"]["gate_4b"]["has_cycle_full_graph_rate"] == 0.0
    assert splits["vt_v2_id_400"]["gate_4b"]["has_skip_hop_merge_rate"] == 0.25
    assert splits["vt_v2_id_400"]["gate_4b"]["has_cycle_full_graph_rate"] == 0.0
    assert splits["vt_v2_ood_400"]["gate_4b"]["has_skip_hop_merge_rate"] == 1.0
    assert splits["vt_v2_ood_400"]["gate_4b"]["has_cycle_full_graph_rate"] == 1.0
    assert splits["vt_v2_ood_400"]["gate_4b"]["has_gold_incident_cycle_rate"] == 1.0

    overlaps = v4_manifest["cleanroom_13word_overlaps"]
    assert all(v == 0 for v in overlaps.values()), f"Non-zero overlaps: {overlaps}"


def test_disk_independent_row_reverification_and_microblocks(v4_manifest: dict) -> None:
    """Independently decode & audit rows from all 3 JSONL splits on disk (microblocks, labels, Gate 4b, shingles)."""
    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    im_end_id = tok.encode(IM_END, add_special_tokens=False)[0]
    think_ids = tok.encode("<think>\n\n</think>\n\n", add_special_tokens=False)

    vocab = json.loads(DEFAULT_VOCAB_PATH.read_text(encoding="utf-8"))
    train_ent_set = set(vocab["train_entities"])
    eval_ent_set = set(vocab["eval_entities"])

    def _sample_covering_all_hops(path: Path, is_forked: bool, limit: int = 24) -> list[dict]:
        rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines()]
        picked: list[dict] = []
        seen_keys: set[tuple[int, str]] = set()
        for r in rows:
            k = r["branches"][0]["hops"] if is_forked else r["hops"]
            key = (k, r["topology_family"])
            if key not in seen_keys:
                seen_keys.add(key)
                picked.append(r)
        for r in rows:
            if len(picked) >= limit:
                break
            if r not in picked:
                picked.append(r)
        return picked

    eval_sh = FastShingleIndex()
    for fname, expected_cycle in (("vt_v2_id_400.jsonl", False), ("vt_v2_ood_400.jsonl", True)):
        for r in _sample_covering_all_hops(DEFAULT_OUT_DIR / fname, is_forked=False, limit=24):
            ids, labels = r["input_ids"], r["labels"]
            assert len(ids) == SEQ_LEN and len(labels) == SEQ_LEN
            txt = tok.decode(ids, skip_special_tokens=False)
            assert tok.encode(txt, add_special_tokens=False) == ids
            eval_sh.add_text(_strip_chatml_tags(txt))

            sup = [t for t, l in zip(ids, labels) if l != -100]
            assert len(sup) == 2 and sup[-1] == im_end_id
            assert "Answer:" not in tok.decode(sup) and "Evidence:" not in tok.decode(sup)
            first_sup = next(i for i, l in enumerate(labels) if l != -100)
            assert ids[first_sup - len(think_ids) : first_sup] == think_ids

            assert set(r["chain_entities"]).issubset(eval_ent_set)
            assert set(r["chain_entities"]).isdisjoint(train_ent_set)
            assert 1 <= len(r["gold_microblocks"]) <= MAX_GOLD_BLOCKS
            max_b = (r["s_k"] - W_LOCAL - 1) // R_BLOCK
            assert len(r["gold_hop_microblocks"]) == r["hops"]
            for blks, h_ans in zip(r["gold_hop_microblocks"], r["hop_answers"]):
                assert blks and all(1 <= b <= max_b for b in blks)
                sl = [t for b in sorted(blks) for t in ids[b * R_BLOCK : (b + 1) * R_BLOCK]]
                assert _norm_ans_str(h_ans) in _norm_ans_str(tok.decode(sl, skip_special_tokens=False))

            triples = parse_facts_from_text(txt.split("\n\nStart:", 1)[0])
            assert len(triples) == TOTAL_FACTS_PER_ROW
            aud = audit_graph_topology(triples, r["start_entity"], r["relations"], r["answer"])
            assert aud["relation_unique_valid"] is True
            assert aud["min_extending_decoys_strict"] >= 2
            assert aud["opus_h1_hop0_lane_walk_solvable"] is False
            assert aud["degree_sig_hop0_walk_solvable"] is False
            assert aud["prefix_cond_wl_any_hop_solvable"] is False
            assert aud["degree_sig_frac_hops_needing_relation"] == 1.0
            assert aud["last_rel_unique_solves"] is False
            assert aud["drop_hop0_unique_solves"] is False
            assert aud["drop_any_hop_unique_solves"] is False
            assert aud["posterior_exact_chance_pass"] is True
            assert aud["posterior_max_prob_dev"] <= 1e-9
            assert aud["has_cycle_full_graph"] is expected_cycle
    eval_sh.finalize()

    for r in _sample_covering_all_hops(DEFAULT_OUT_DIR / "a1_v2_train_smoke.jsonl", is_forked=True, limit=24):
        assert r["s_fork"] % 64 == 0 and len(r["prefix_ids"]) == r["s_fork"]
        assert r["num_branches"] == 4
        ptxt = tok.decode(r["prefix_ids"], skip_special_tokens=False)
        assert eval_sh.count_overlaps(_strip_chatml_tags(ptxt)) == 0
        triples = parse_facts_from_text(ptxt)
        assert len(triples) == TOTAL_FACTS_PER_ROW

        branch_ent_sets: list[set[str]] = []
        for br in r["branches"]:
            full_ids = r["prefix_ids"] + br["branch_ids"]
            assert len(full_ids) == SEQ_LEN
            txt = tok.decode(full_ids, skip_special_tokens=False)
            assert tok.encode(txt, add_special_tokens=False) == full_ids
            assert eval_sh.count_overlaps(_strip_chatml_tags(tok.decode(br["branch_ids"], skip_special_tokens=False))) == 0

            b_ents = set(br["chain_entities"])
            assert b_ents.issubset(train_ent_set) and b_ents.isdisjoint(eval_ent_set)
            for prev in branch_ent_sets:
                assert b_ents.isdisjoint(prev)
            branch_ent_sets.append(b_ents)

            max_b = (br["s_k"] - W_LOCAL - 1) // R_BLOCK
            assert 1 <= len(br["gold_microblocks"]) <= MAX_GOLD_BLOCKS
            assert len(br["gold_hop_microblocks"]) == br["hops"]
            for blks, h_ans in zip(br["gold_hop_microblocks"], br["hop_answers"]):
                assert blks and all(1 <= b <= max_b for b in blks)
                sl = [t for b in sorted(blks) for t in full_ids[b * R_BLOCK : (b + 1) * R_BLOCK]]
                assert _norm_ans_str(h_ans) in _norm_ans_str(tok.decode(sl, skip_special_tokens=False))

            aud = audit_graph_topology(triples, br["start_entity"], br["relations"], br["answer"])
            assert aud["relation_unique_valid"] is True
            assert aud["min_extending_decoys_strict"] >= 2
            assert aud["opus_h1_hop0_lane_walk_solvable"] is False
            assert aud["degree_sig_hop0_walk_solvable"] is False
            assert aud["prefix_cond_wl_any_hop_solvable"] is False
            assert aud["degree_sig_frac_hops_needing_relation"] == 1.0
            assert aud["last_rel_unique_solves"] is False
            assert aud["drop_hop0_unique_solves"] is False
            assert aud["drop_any_hop_unique_solves"] is False
            assert aud["posterior_exact_chance_pass"] is True
            assert aud["posterior_max_prob_dev"] <= 1e-9
            assert aud["has_cycle_full_graph"] is False


def test_p20_dataset_untouched() -> None:
    """Sanity check that read-only `data/p20_16k_v1/manifest.json` was never touched."""
    p20_m = DEFAULT_P20_DIR / "manifest.json"
    if p20_m.exists():
        m = json.loads(p20_m.read_text(encoding="utf-8"))
        assert m["training_ready"] is True


def test_regular_k44_torus_zero_leaves_and_exact_posterior() -> None:
    """Verify Probe 1A regular K_{4,4} Latin-Square Torus has ZERO leaves, 4-regularity everywhere, and 0.00e+00 posterior dev."""
    pool = [f"REG{i:04d}" for i in range(1600)]
    rng = random.Random(202611)

    for k in (2, 3, 4):
        # Single-branch (eval layout) & 4-branch forked (train layout)
        for n_branches in (1, 4):
            fg_pool = rng.sample(pool, n_branches * 24)
            fg_all: set[str] = set()
            facts: list[tuple[str, str]] = []
            specs: list[dict] = []
            for b in range(n_branches):
                sl = fg_pool[b * 24 : (b + 1) * 24]
                sp = build_regular_k44_torus_subgraph(b, k, sl, rng)
                assert fg_all.isdisjoint(sp["used_entities"])
                fg_all.update(sp["used_entities"])
                facts.extend(sp["facts"])
                specs.append(sp)
            bg_facts, bg_used = build_disjoint_4regular_background_facts(
                TOTAL_FACTS_PER_ROW, len(facts), pool, fg_all, rng
            )
            all_facts = facts + bg_facts
            assert len(all_facts) == TOTAL_FACTS_PER_ROW
            rng.shuffle(all_facts)
            triples = parse_facts_from_text("".join(t for _, t in all_facts))
            assert len(triples) == TOTAL_FACTS_PER_ROW

            # Verify exact 256 nodes, ALL with out_deg==4 and in_deg==4, ZERO leaves!
            out_c: Counter[str] = Counter()
            in_c: Counter[str] = Counter()
            for u, _, v in triples:
                out_c[u] += 1
                in_c[v] += 1
            nodes = set(out_c) | set(in_c)
            assert len(nodes) == TOTAL_FACTS_PER_ROW // 4 == 256
            assert all(out_c[u] == 4 and in_c[u] == 4 for u in nodes)

            for sp in specs:
                aud = audit_graph_topology(
                    triples,
                    start_entity=sp["start_entity"],
                    relations=sp["relations"],
                    expected_answer=sp["answer"],
                    foreground_entities=fg_all,
                    bg_entities=bg_used,
                )
                assert aud["relation_unique_valid"] is True
                assert aud["dup_src_rel_count"] == 0
                assert aud["gold_nodes_distinct"] is True
                assert aud["zero_out_deg_nodes_count"] == 0
                assert aud["zero_in_deg_nodes_count"] == 0
                assert aud["all_nodes_exact_4_regular"] is True
                assert aud["uk_cand_size"] == 4
                assert aud["min_extending_decoys_strict"] == 3
                assert aud["topology_walk_determines_all_inter"] is False
                assert aud["topology_wl_determines_any_inter"] is False
                assert aud["opus_h1_hop0_lane_walk_solvable"] is False
                assert aud["degree_sig_hop0_walk_solvable"] is False
                assert aud["prefix_cond_wl_any_hop_solvable"] is False
                assert aud["prefix_cond_wl_min_class_size"] == 4
                assert aud["prefix_cond_wl_future_min_class_size"] == 4
                assert aud["degree_sig_frac_hops_needing_relation"] == 1.0
                assert aud["last_rel_unique_solves"] is False
                assert aud["suffix_last2_unique_solves"] is False
                assert aud["suffix_last3_unique_solves"] is False
                assert aud["drop_hop0_unique_solves"] is False
                assert aud["drop_any_hop_unique_solves"] is False
                assert aud["posterior_exact_chance_pass"] is True
                assert aud["posterior_max_prob_dev"] == 0.0
                assert aud["posterior_dev_by_subset"]["none"] == 0.0
                assert aud["has_skip_hop_merge"] is False
                assert aud["accidental_bg_collisions"] == 0


def test_k24_reg_schedule_ratios() -> None:
    """Verify exact 40% k=2 : 35% k=3 : 25% k=4 schedule."""
    rng = random.Random(202611)
    c400 = Counter(make_k24_reg_schedule(400, rng))
    assert c400 == {2: 160, 3: 140, 4: 100}
    c1434 = Counter(make_k24_reg_schedule(1434, rng))
    assert c1434 == {2: 574, 3: 502, 4: 358}


def test_disk_probe1a_k24_reg_dataset_and_prepare_row() -> None:
    """Verify `data/probe1a_k24_reg/` manifest, SHA256SUMS, zero-leaf Gate 4b, 0 overlaps, and `prepare_row`."""
    mpath = DEFAULT_PROBE1A_DIR / "manifest.json"
    if not mpath.exists():
        pytest.skip(f"{mpath} not built yet")
    m = json.loads(mpath.read_text(encoding="utf-8"))
    assert m["training_ready"] is True
    assert m["conda_env"] == "loopattn"
    assert len(m["code_sha256"]) == 64

    sha_lines = (DEFAULT_PROBE1A_DIR / "SHA256SUMS").read_text(encoding="utf-8").strip().splitlines()
    assert len(sha_lines) == 6
    for line in sha_lines:
        digest, fname = line.split()
        h = hashlib.sha256((DEFAULT_PROBE1A_DIR / fname).read_bytes()).hexdigest()
        assert h == digest == m["sha256sums"][fname]

    for key in ("a1_reg_k24_train_audit", "vt_reg_k24_id_400_audit"):
        aud_m = m[key]
        assert aud_m["relation_unique_valid_rate"] == 1.0
        assert aud_m["gold_nodes_distinct_rate"] == 1.0
        assert aud_m["zero_leaves_rate"] == 1.0
        assert aud_m["all_nodes_exact_4_regular_rate"] == 1.0
        assert aud_m["uk_size_4_rate"] == 1.0
        assert aud_m["prefix_cond_wl_min_class_size_global"] == 4
        assert aud_m["all_attack_unique_solvable_rate"] == 0.0
        assert aud_m["posterior_exact_chance_pass_rate"] == 1.0
        assert aud_m["posterior_max_prob_dev_global"] == 0.0
        assert aud_m["accidental_bg_collisions_total"] == 0

    assert m["vt_reg_k24_id_400_audit"]["hop_distribution"] == {"2": 160, "3": 140, "4": 100}
    ov = m["cleanroom_13word_overlaps"]
    assert ov["probe1a_a1_train_vs_all_evals_full"] == 0
    assert ov["probe1a_non_a1_train_vs_vt_reg_k24_id_400"] == 0
    assert ov["vt_reg_k24_id_400_vs_all_p20_m2_evals"] == 0

    # Verify train_p20_pilot.prepare_row compatibility on A1 + non-A1 rows
    import torch
    from scripts.train_p20_pilot import get_arm_spec, prepare_row

    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    eval_rows = [
        json.loads(ln)
        for ln in (DEFAULT_PROBE1A_DIR / "eval/vt_reg_k24_id_400.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(eval_rows) == 400
    for r in eval_rows[:12]:
        txt = tok.decode(r["input_ids"], skip_special_tokens=False)
        assert tok.encode(txt, add_special_tokens=False) == r["input_ids"]
        triples = parse_facts_from_text(txt.split("\n\nStart:", 1)[0])
        assert len(triples) == TOTAL_FACTS_PER_ROW
        aud = audit_graph_topology(triples, r["start_entity"], r["relations"], r["answer"])
        assert aud["zero_out_deg_nodes_count"] == 0 and aud["all_nodes_exact_4_regular"] is True
        assert aud["posterior_max_prob_dev"] == 0.0

    # Check train.jsonl 7:1 structure & prepare_row on first 24 rows (3 full 7:1 blocks)
    spec_m2c = get_arm_spec("M2-c", m2_budget=64)
    cpu_dev = torch.device("cpu")
    buckets: list[str] = []
    with (DEFAULT_PROBE1A_DIR / "train.jsonl").open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            r = json.loads(line)
            buckets.append(r["bucket"])
            if i < 24:
                prep = prepare_row(
                    r,
                    device=cpu_dev,
                    spec=spec_m2c,
                    inject_active=False,
                    route_supervision_active=True,
                )
                assert prep.injection_plan.active is False
                if r["bucket"] == "A1":
                    assert prep.is_forked is True and prep.s_fork % 64 == 0
                    assert prep.injection_plan.route_active is True
                    assert len(prep.injection_plan.branch_route_gold_blocks) == 4
                    assert all(1 <= len(gb) <= 16 for gb in prep.injection_plan.branch_route_gold_blocks)
    assert len(buckets) == 2400
    assert sum(1 for i in range(0, 2400, 8) if sum(b in ("R1", "R2") for b in buckets[i : i + 8]) == 1) == 300

    # Confirm m2_16k_v2 untouched
    m2_m = DEFAULT_M2_DIR / "manifest.json"
    if m2_m.exists():
        assert json.loads(m2_m.read_text(encoding="utf-8"))["training_ready"] is True
