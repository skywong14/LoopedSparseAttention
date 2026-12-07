"""Unit & disk-artifact tests for `data/m2_natural_16k/` (v1) and `data/m2_natural_16k_v2/` (v2)."""
from __future__ import annotations

import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

import pytest
import torch
from transformers import AutoTokenizer

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.data.build_m2_natural_dataset import (
    DEFAULT_OUT_DIR,
    DEFAULT_V2_OUT_DIR,
    ShortQuestionGuard,
    _norm_question_str,
    audit_code_multihop_text,
    build_a3_code_v2_row,
)
from scripts.data.build_p20_16k_dataset import (
    IM_END,
    MAX_GOLD_BLOCKS,
    MODEL_ID,
    R_BLOCK,
    SEQ_LEN,
    W_LOCAL,
    CleanHaystackPool,
    FastShingleIndex,
    _norm_ans_str,
    _strip_chatml_tags,
    find_answer_char_span_in_body,
)
from scripts.data.build_v4_a1_dataset import (
    DEFAULT_M2_DIR,
    DEFAULT_P20_DIR,
    DEFAULT_PROBE1A_DIR,
    DEFAULT_VOCAB_PATH,
)
from src.utils.repro_meta import resolve_git_commit


def test_code_auditor_catches_legacy_comment_and_aux_sibling_giveaways() -> None:
    """Non-vacuity: verify auditor catches both legacy `# config_leaf` AND #163 gold-only `AUX` sibling giveaways."""
    bad_const = (
        "\n# config_link\nCONST_MAP[ A ] = CONST_MAP[ B ]\n"
        "\n# config_leaf\nCONST_MAP[ B ] = C\n"
    )
    aud = audit_code_multihop_text(bad_const, "const", "A", 2, "C")
    assert aud["has_forbidden_comment"] is True
    assert aud["competing_multihop_chains"] == 0

    bad_func = (
        "\n# handler_link\nCALL_GRAPH[ A ] = lambda: CALL_GRAPH[ B ]()\n"
        "\n# handler_leaf\nCALL_GRAPH[ B ] = lambda: C\n"
    )
    aud_f = audit_code_multihop_text(bad_func, "func", "A", 2, "C")
    assert aud_f["has_forbidden_comment"] is True
    assert aud_f["competing_multihop_chains"] == 0

    # #163 regression: gold-only AUX siblings make AUX ∩ leaf uniquely identify the answer!
    bad_aux = (
        "\nCONST_MAP[ A ] = CONST_MAP[ B ]\n"
        "\nAUX_MAP[ A ] = X1\nALT_MAP[ A ] = X2\nBAK_MAP[ A ] = X3\n"
        "\nCONST_MAP[ B ] = C\n"
        "\nAUX_MAP[ B ] = Y1\nALT_MAP[ B ] = Y2\nBAK_MAP[ B ] = Y3\n"
        "\nCONST_MAP[ D ] = CONST_MAP[ E ]\n"
        "\nCONST_MAP[ E ] = F\n"
    )
    aud_aux = audit_code_multihop_text(bad_aux, "const", "A", 2, "C")
    assert aud_aux["sibling_isomorphic"] is False
    assert aud_aux["aux_leaf_cand_count"] == 1
    assert aud_aux["query_blind_aux_leaf_unique"] is True


def test_a3_code_v2_anti_shortcut_unit() -> None:
    """Verify anti-shortcut A3 v2 builder has 0 giveaways, sibling-isomorphic AUX/ALT/BAK, and 24 competing chains."""
    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    vocab = json.loads(DEFAULT_VOCAB_PATH.read_text(encoding="utf-8"))
    ents = vocab["eval_entities"]
    fake_code = ("def helper_fn(x, y):\n    return x + y\n" * 4000)
    pool = CleanHaystackPool([{"doc_id": "unit_repo", "text": fake_code}], "unit_gh")
    rng = random.Random(2026)

    for idx, hops in enumerate((2, 3, 4)):
        row = build_a3_code_v2_row(idx, tok, ents, pool, hops, rng, is_eval=True)
        assert len(row["input_ids"]) == SEQ_LEN
        assert row["hops"] == hops
        ca = row["code_audit"]
        assert ca["has_forbidden_comment"] is False
        assert ca["dup_keys"] == 0 and ca["gold_valid"] is True
        assert ca["competing_multihop_chains"] == 24
        assert ca["competing_same_hop_chains"] >= 8
        assert ca["sibling_isomorphic"] is True
        assert ca["aux_leaf_cand_count"] == 57
        assert ca["query_blind_aux_leaf_unique"] is False
        assert len(row["gold_hop_microblocks"]) == hops
        for blks, h_ans in zip(row["gold_hop_microblocks"], row["hop_answers"]):
            sl = [t for b in sorted(blks) for t in row["input_ids"][b * R_BLOCK : (b + 1) * R_BLOCK]]
            assert _norm_ans_str(h_ans) in _norm_ans_str(tok.decode(sl, skip_special_tokens=False))


@pytest.fixture(scope="module")
def natural_manifest() -> dict:
    mpath = DEFAULT_OUT_DIR / "manifest.json"
    if not mpath.exists():
        pytest.skip(f"{mpath} not built yet")
    return json.loads(mpath.read_text(encoding="utf-8"))


def test_disk_manifest_sha256_and_counts(natural_manifest: dict) -> None:
    """Verify manifest repro fields, 7/7 SHA256SUMS, bucket/hop counts, and 0 13-word overlaps."""
    m = natural_manifest
    assert m["training_ready"] is True
    assert m["conda_env"] == "loopattn"
    assert len(m["code_sha256"]) == 64

    sha_lines = (DEFAULT_OUT_DIR / "SHA256SUMS").read_text(encoding="utf-8").strip().splitlines()
    assert len(sha_lines) == 7
    for line in sha_lines:
        digest, fname = line.split()
        h = hashlib.sha256((DEFAULT_OUT_DIR / fname).read_bytes()).hexdigest()
        assert h == digest == m["sha256sums"][fname]

    tc = m["train_counts"]
    assert tc["total_rows"] == 2400
    assert tc["strict_7_to_1_blocks"] == 300
    assert tc["buckets"] == {"A2": 1200, "A3": 500, "A4": 400, "R1": 150, "R2": 150}
    assert tc["a2_hop_distribution"] == {"2": 420, "3": 480, "4": 300}
    assert tc["a3_hop_distribution"] == {"2": 150, "3": 200, "4": 150}
    assert tc["a3_anti_shortcut"]["forbidden_leaf_comments"] == 0
    assert tc["a3_anti_shortcut"]["competing_multihop_chains_per_row"] == 24
    assert tc["a3_anti_shortcut"]["sibling_isomorphic_aux_alt_bak"] is True
    assert tc["a3_anti_shortcut"]["query_blind_aux_leaf_unique_rate"] == 0.0

    ec = m["eval_counts"]
    assert ec["musique_16k_800"]["rows"] == 800
    assert ec["musique_16k_800"]["first_256_bit_identical_to_p20"] is True
    assert ec["musique_16k_800"]["hop_distribution"] == {"2": 414, "3": 251, "4": 135}
    assert ec["longbench_2wikimqa_16k_200"]["rows"] == 200
    assert ec["longbench_2wikimqa_16k_200"]["max_seq_len"] <= SEQ_LEN
    assert ec["longbench_hotpotqa_16k_200"]["rows"] == 200
    assert ec["longbench_hotpotqa_16k_200"]["max_seq_len"] <= SEQ_LEN
    assert ec["code_multihop_16k_200"]["rows"] == 200
    assert ec["code_multihop_16k_200"]["hop_distribution"] == {"2": 60, "3": 80, "4": 60}
    assert ec["guardrails_full_ifeval541"] == 641

    assert m["cleanroom_13word_overlaps"]["train_all_2400_vs_all_evals_and_vt_final"] == 0


def test_disk_evals_and_bit_continuity(natural_manifest: dict) -> None:
    """Verify all 5 eval files on disk: continuity, round-trip, microblocks, aliases, and anti-shortcut code."""
    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    im_end_id = tok.encode(IM_END, add_special_tokens=False)[0]
    vocab = json.loads(DEFAULT_VOCAB_PATH.read_text(encoding="utf-8"))
    train_ent_set = set(vocab["train_entities"])
    eval_ent_set = set(vocab["eval_entities"])

    # 1. musique_16k_800 first-256 bit-identical to p20
    p20_m256 = (DEFAULT_P20_DIR / "eval/musique_16k_256.jsonl").read_text(encoding="utf-8").splitlines()
    nat_m800 = (DEFAULT_OUT_DIR / "eval/musique_16k_800.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(nat_m800) == 800
    assert nat_m800[:256] == p20_m256
    dev_ids = set()
    for i, ln in enumerate(nat_m800):
        r = json.loads(ln)
        dev_ids.add(r["musique_dev_id"])
        assert len(r["input_ids"]) == SEQ_LEN
        assert r["last_3_paragraphs_pure_distractors"] is True
        if i in (0, 255, 256, 400, 799):
            txt = tok.decode(r["input_ids"], skip_special_tokens=False)
            assert tok.encode(txt, add_special_tokens=False) == r["input_ids"]
            assert len(r["gold_hop_microblocks"]) == r["hops"]
            for blks, h_ans in zip(r["gold_hop_microblocks"], r["hop_answers"]):
                sl = [t for b in sorted(blks) for t in r["input_ids"][b * R_BLOCK : (b + 1) * R_BLOCK]]
                assert _norm_ans_str(h_ans) in _norm_ans_str(tok.decode(sl, skip_special_tokens=False))
    assert len(dev_ids) == 800

    # 2. LongBench v1 2wikimqa & hotpotqa
    for fn, ds in (("longbench_2wikimqa_16k_200.jsonl", "2wikimqa"), ("longbench_hotpotqa_16k_200.jsonl", "hotpotqa")):
        rows = [json.loads(ln) for ln in (DEFAULT_OUT_DIR / "eval" / fn).read_text(encoding="utf-8").splitlines()]
        assert len(rows) == 200
        assert len({r["lb_id"] for r in rows}) == 200
        for i, r in enumerate(rows):
            assert r["dataset"] == ds
            assert r["seq_len"] == len(r["input_ids"]) <= SEQ_LEN
            assert r["prompt_len"] <= SEQ_LEN - 64
            assert isinstance(r["answer"], str) and len(r["answer"]) > 0
            assert isinstance(r["answer_aliases"], list)
            sup = [t for t, l in zip(r["input_ids"], r["labels"]) if l != -100]
            assert sup and sup[-1] == im_end_id
            if i < 10 or r["truncated"]:
                txt = tok.decode(r["input_ids"], skip_special_tokens=False)
                assert tok.encode(txt, add_special_tokens=False) == r["input_ids"]
                sup_txt = tok.decode(sup, skip_special_tokens=False)
                assert "Answer:" not in sup_txt and "Evidence:" not in sup_txt

    # 3. code_multihop_16k_200 (audit ALL 200/200 rows for #163 query-blind AUX+leaf = 0/200!)
    c_rows = [
        json.loads(ln)
        for ln in (DEFAULT_OUT_DIR / "eval/code_multihop_16k_200.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(c_rows) == 200
    for r in c_rows:
        assert len(r["input_ids"]) == SEQ_LEN
        ents = set(r["chain_entities"])
        assert ents.issubset(eval_ent_set) and ents.isdisjoint(train_ent_set)
        ptxt = tok.decode(r["input_ids"][: r["prompt_len"]], skip_special_tokens=False)
        ca = audit_code_multihop_text(ptxt, r["code_style"], r["chain_entities"][0], r["hops"], r["answer"])
        assert ca["has_forbidden_comment"] is False and ca["dup_keys"] == 0 and ca["gold_valid"] is True
        assert ca["competing_multihop_chains"] == 24 and ca["competing_same_hop_chains"] >= 8
        assert ca["sibling_isomorphic"] is True and ca["aux_leaf_cand_count"] == 57
        assert ca["query_blind_aux_leaf_unique"] is False


def test_disk_train_prepare_row_all_2400_and_prior_datasets_untouched(natural_manifest: dict) -> None:
    """Verify `train_p20_pilot.prepare_row` on ALL 2,400 rows, p20 bit-identity, and untouched prior datasets."""
    from scripts.train_p20_pilot import get_arm_spec, prepare_row

    p20_r1, p20_r2, p20_a4 = set(), set(), set()
    with (DEFAULT_P20_DIR / "train.jsonl").open("r", encoding="utf-8") as f:
        for ln in f:
            r = json.loads(ln)
            h = hashlib.sha256(ln.encode("utf-8")).hexdigest()
            if r["bucket"] == "R1":
                p20_r1.add(h)
            elif r["bucket"] == "R2":
                p20_r2.add(h)
            elif r["bucket"] == "A4":
                p20_a4.add(h)

    spec_c = get_arm_spec("M2-c", m2_budget=64)
    dev = torch.device("cpu")
    buckets: list[str] = []
    a2_ids: set[str] = set()
    route_on = 0
    matched_r1 = matched_r2 = matched_a4 = 0

    with (DEFAULT_OUT_DIR / "train.jsonl").open("r", encoding="utf-8") as f:
        for ln in f:
            r = json.loads(ln)
            b = r["bucket"]
            buckets.append(b)
            h = hashlib.sha256(ln.encode("utf-8")).hexdigest()
            if b == "R1" and h in p20_r1:
                matched_r1 += 1
            elif b == "R2" and h in p20_r2:
                matched_r2 += 1
            elif b == "A4" and h in p20_a4:
                matched_a4 += 1
            elif b == "A2":
                a2_ids.add(r["musique_train_id"])
                assert r["last_3_paragraphs_pure_distractors"] is True

            prep = prepare_row(r, device=dev, spec=spec_c, inject_active=False, route_supervision_active=True)
            assert prep.injection_plan.active is False
            if b in ("A2", "A3"):
                assert prep.injection_plan.route_active is True
                assert len(prep.injection_plan.branch_route_gold_blocks) == 1
                assert 1 <= len(prep.injection_plan.branch_route_gold_blocks[0]) <= MAX_GOLD_BLOCKS
                route_on += 1
            else:
                assert prep.injection_plan.route_active is False

    assert len(buckets) == 2400
    assert len(a2_ids) == 1200
    assert route_on == 1700
    assert matched_r1 == 150 and matched_r2 == 150 and matched_a4 == 360
    assert sum(1 for i in range(0, 2400, 8) if sum(b in ("R1", "R2") for b in buckets[i : i + 8]) == 1) == 300

    for prev_dir in (DEFAULT_P20_DIR, DEFAULT_M2_DIR, DEFAULT_PROBE1A_DIR):
        mp = prev_dir / "manifest.json"
        if mp.exists():
            assert json.loads(mp.read_text(encoding="utf-8"))["training_ready"] is True


# ==============================================================================
# Tier-B v2 Unit & Disk-Artifact Tests (`data/m2_natural_16k_v2/`)
# ==============================================================================


def test_word_boundary_answer_span_and_short_question_guard() -> None:
    """Verify word-boundary preference fixes substring traps ('91' in '1917', 'Syria' in 'Syrian') & <13w question guard."""
    s1 = "In 1917-22 the brigade operated under division 91 in France."
    a, b = find_answer_char_span_in_body(s1, "91")
    assert s1[a:b] == "91" and a > 25

    s2 = "The Syrian poet visited Syria in 1980."
    a, b = find_answer_char_span_in_body(s2, "Syria")
    assert s2[a:b] == "Syria" and a > 20

    s3 = "CONST_MAP[ Flexed ] = x\nCONST_MAP[ Flex ] = y"
    a, b = find_answer_char_span_in_body(s3, " Flex")
    assert s3[a:b] == " Flex" and a > 25

    # Morphological fallback still succeeds when no standalone word exists
    s4 = "American composer"
    a, b = find_answer_char_span_in_body(s4, "America")
    assert s4[a:b] == "America"

    sg = ShortQuestionGuard(jaccard_thresh=0.75)
    sg.add("Who is the current mayor of Paris France?")
    assert sg.has_overlap("who is the current mayor of paris france") is True
    assert sg.has_overlap("Who was the current mayor of Paris France?") is True
    assert sg.has_overlap("Who is the current mayor of Tokyo Japan?") is False


def test_a3_v2_full_key_val_and_parity_independence_unit() -> None:
    """Verify P1-6 full key+val A3 spans (100% LHS u + RHS v) and P2 code_style-independent opener/jitter."""
    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    vocab = json.loads(DEFAULT_VOCAB_PATH.read_text(encoding="utf-8"))
    ents = vocab["eval_entities"]
    pool = CleanHaystackPool([{"doc_id": "unit_gh", "text": "def f(x):\n    return x + 1\n" * 4000}], "unit_gh")
    rng = random.Random(2026)

    seen_by_style: dict[str, list[tuple[int, int]]] = {"const": [], "func": []}
    for i in range(8):
        row = build_a3_code_v2_row(i, tok, ents, pool, hops=4, rng=rng, is_eval=False)
        seen_by_style[row["code_style"]].append((row["opener_id"], row["jitter_shift"]))
        assert 1 <= len(row["gold_microblocks"]) <= MAX_GOLD_BLOCKS
        assert set(row["gold_microblocks"]).issubset(set(row["gold_para_microblocks"]))
        for h_idx, hb in enumerate(row["gold_hop_microblocks"]):
            sl = [t for blk in hb for t in row["input_ids"][blk * R_BLOCK : (blk + 1) * R_BLOCK]]
            dec = _norm_ans_str(tok.decode(sl, skip_special_tokens=False))
            assert _norm_ans_str(row["chain_entities"][h_idx]) in dec
            assert _norm_ans_str(row["chain_entities"][h_idx + 1]) in dec
    assert seen_by_style["const"] == [(0, 0), (1, 1), (2, 2), (3, 3)]
    assert seen_by_style["func"] == [(0, 0), (1, 1), (2, 2), (3, 3)]


@pytest.fixture(scope="module")
def v2_manifest() -> dict:
    mpath = DEFAULT_V2_OUT_DIR / "manifest.json"
    if not mpath.exists():
        pytest.skip(f"{mpath} not built yet")
    return json.loads(mpath.read_text(encoding="utf-8"))


def test_v2_manifest_sha256_and_counts(v2_manifest: dict) -> None:
    """Verify v2 manifest repro fields, 7/7 SHA256SUMS, P1-9 caps, P1-13 BoolQ Yes/No, and P1-14 full cleanroom."""
    m = v2_manifest
    assert m["schema_version"] == "loopattn.m2_natural_16k_manifest.v2"
    assert m["training_ready"] is True
    assert m["conda_env"] == "loopattn"
    assert m["git_commit"] == resolve_git_commit(_REPO_ROOT)
    assert len(m["code_sha256"]) == 64

    sha_lines = (DEFAULT_V2_OUT_DIR / "SHA256SUMS").read_text(encoding="utf-8").strip().splitlines()
    assert len(sha_lines) == 7
    for line in sha_lines:
        digest, fname = line.split()
        h = hashlib.sha256((DEFAULT_V2_OUT_DIR / fname).read_bytes()).hexdigest()
        assert h == digest == m["sha256sums"][fname]

    tc = m["train_counts"]
    assert tc["total_rows"] == 2400
    assert tc["strict_7_to_1_blocks"] == 300
    assert tc["buckets"] == {"A2": 1200, "A3": 500, "A4": 400, "R1": 150, "R2": 150}
    assert tc["a2_hop_distribution"] == {"2": 460, "3": 520, "4": 220}
    assert tc["a3_hop_distribution"] == {"2": 150, "3": 200, "4": 150}
    assert tc["p20_bit_identical_rows"] == {"A4": 320, "R1": 150, "R2": 150}

    div = tc["a2_diversity_stats"]
    assert div["unique_questions"] == 1200
    assert div["max_final_para_repeat"] <= 3
    assert div["max_final_ans_repeat"] <= 3

    yn = tc["yesno_coverage"]
    assert yn["hotpotqa_2wikimqa_train_cached_offline"] is False
    assert yn["source"] == "aps/super_glue/boolq/train"
    assert yn["bucket"] == "A4" and yn["route_active"] is False
    assert yn["total_rows"] == 80
    assert yn["answer_distribution"] == {"No": 40, "Yes": 40}

    ec = m["eval_counts"]
    assert ec["musique_16k_800"]["rows"] == 800
    assert ec["musique_16k_800"]["prompts_answers_ids_bit_identical_to_v1"] is True
    assert ec["musique_16k_800"]["has_gold_para_microblocks"] is True
    assert ec["musique_16k_800"]["connected_component_clusters"] == 327
    assert ec["musique_16k_800"]["hop_distribution"] == {"2": 414, "3": 251, "4": 135}
    assert ec["code_multihop_16k_200"]["rows"] == 200
    assert ec["code_multihop_16k_200"]["full_key_val_hop_coverage"] is True
    assert ec["guardrails_full_ifeval541"] == 641

    cl = m["cleanroom_13word_overlaps"]
    assert cl["train_all_2400_vs_all_evals_and_vt_final"] == 0
    assert cl["short_question_overlaps"] == 0
    assert cl["includes_pg19_val_test"] is True
    assert cl["includes_longbench_v2"] is True
    assert cl["indexed_sources"]["lbv2_rows"] >= 500
    assert cl["indexed_sources"]["pg19_val_books"] >= 50
    assert cl["indexed_sources"]["pg19_test_books"] >= 100


def test_v2_evals_bit_identity_clusters_and_full_key_val(v2_manifest: dict) -> None:
    """Verify v2 musique_16k_800 bit-identity to v1 + gold_para_microblocks + C=327 and code_multihop full key+val."""
    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    vocab = json.loads(DEFAULT_VOCAB_PATH.read_text(encoding="utf-8"))
    train_ent_set = set(vocab["train_entities"])
    eval_ent_set = set(vocab["eval_entities"])

    # 1. musique_16k_800: 800/800 bit-identical prompts/answers/ids/labels/spans to v1 + gold_para_microblocks + C=327
    v1_m800 = [json.loads(ln) for ln in (DEFAULT_OUT_DIR / "eval/musique_16k_800.jsonl").read_text(encoding="utf-8").splitlines()]
    v2_m800 = [json.loads(ln) for ln in (DEFAULT_V2_OUT_DIR / "eval/musique_16k_800.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(v2_m800) == 800
    cids = set()
    for v1_r, v2_r in zip(v1_m800, v2_m800):
        for k in (
            "row_id", "musique_dev_id", "hops", "question", "answer", "answer_aliases",
            "prompt_len", "s_k", "input_ids", "labels",
            "gold_answer_token_spans", "gold_microblocks", "gold_hop_microblocks", "hop_answers",
        ):
            assert v2_r[k] == v1_r[k], f"musique_16k_800 mismatch on {v1_r['row_id']}.{k}"
        max_b = (v2_r["s_k"] - W_LOCAL - 1) // R_BLOCK
        gp = v2_r["gold_para_microblocks"]
        assert gp and all(1 <= b <= max_b for b in gp)
        assert set(v2_r["gold_microblocks"]).issubset(set(gp))
        assert len(gp) > len(v2_r["gold_microblocks"])
        cids.add(v2_r["cluster_id"])
    assert len(cids) == 327

    # 2. code_multihop_16k_200: 100% LHS key u + RHS val v in ALL 600 hops + opener independence + anti-shortcut
    c_rows = [
        json.loads(ln)
        for ln in (DEFAULT_V2_OUT_DIR / "eval/code_multihop_16k_200.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(c_rows) == 200
    openers_by_style: dict[str, set[int]] = {"const": set(), "func": set()}
    for r in c_rows:
        assert len(r["input_ids"]) == SEQ_LEN
        ents = set(r["chain_entities"])
        assert ents.issubset(eval_ent_set) and ents.isdisjoint(train_ent_set)
        openers_by_style[r["code_style"]].add(r["opener_id"])
        max_b = (r["s_k"] - W_LOCAL - 1) // R_BLOCK
        assert 1 <= len(r["gold_microblocks"]) <= MAX_GOLD_BLOCKS
        assert set(r["gold_microblocks"]).issubset(set(r["gold_para_microblocks"]))
        assert all(1 <= b <= max_b for b in r["gold_para_microblocks"])
        for h_idx, hb in enumerate(r["gold_hop_microblocks"]):
            sl = [t for blk in hb for t in r["input_ids"][blk * R_BLOCK : (blk + 1) * R_BLOCK]]
            dec = _norm_ans_str(tok.decode(sl, skip_special_tokens=False))
            assert _norm_ans_str(r["chain_entities"][h_idx]) in dec
            assert _norm_ans_str(r["chain_entities"][h_idx + 1]) in dec
        ptxt = tok.decode(r["input_ids"][: r["prompt_len"]], skip_special_tokens=False)
        ca = audit_code_multihop_text(ptxt, r["code_style"], r["chain_entities"][0], r["hops"], r["answer"])
        assert ca["has_forbidden_comment"] is False and ca["dup_keys"] == 0 and ca["gold_valid"] is True
        assert ca["competing_multihop_chains"] == 24 and ca["sibling_isomorphic"] is True
        assert ca["query_blind_aux_leaf_unique"] is False
    assert len(openers_by_style["const"]) == 12 and len(openers_by_style["func"]) == 12


def test_v2_train_prepare_row_diversity_boolq_and_v1_untouched(v2_manifest: dict) -> None:
    """Verify prepare_row (+ branch_route_ignore_blocks) on ALL 2,400 v2 rows, P1-6/9/13/P2 invariants, and untouched v1."""
    from scripts.train_p20_pilot import get_arm_spec, prepare_row

    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    p20_r1, p20_r2, p20_a4 = set(), set(), set()
    with (DEFAULT_P20_DIR / "train.jsonl").open("r", encoding="utf-8") as f:
        for ln in f:
            r = json.loads(ln)
            h = hashlib.sha256(ln.encode("utf-8")).hexdigest()
            if r["bucket"] == "R1":
                p20_r1.add(h)
            elif r["bucket"] == "R2":
                p20_r2.add(h)
            elif r["bucket"] == "A4":
                p20_a4.add(h)

    spec_d = get_arm_spec("M2-d", m2_budget=64)
    dev = torch.device("cpu")
    buckets: list[str] = []
    a2_ids: set[str] = set()
    a2_qs: set[str] = set()
    a2_ans_counts: Counter[str] = Counter()
    a3_openers: dict[str, set[int]] = {"const": set(), "func": set()}
    a3_shifts: dict[str, Counter[int]] = {"const": Counter(), "func": Counter()}
    boolq_ans: Counter[str] = Counter()
    route_on = 0
    a2_nonzero_ignore = 0
    matched_r1 = matched_r2 = matched_a4 = 0

    with (DEFAULT_V2_OUT_DIR / "train.jsonl").open("r", encoding="utf-8") as f:
        for ln in f:
            r = json.loads(ln)
            b = r["bucket"]
            buckets.append(b)
            h = hashlib.sha256(ln.encode("utf-8")).hexdigest()
            if b == "R1" and h in p20_r1:
                matched_r1 += 1
            elif b == "R2" and h in p20_r2:
                matched_r2 += 1
            elif b == "A4":
                if h in p20_a4:
                    matched_a4 += 1
                elif r.get("bucket_name") == "boolq_yesno_cleanroom":
                    boolq_ans[r["answer"]] += 1
                    assert r["answer"] in ("Yes", "No")
                    assert r["last_3_paragraphs_pure_distractors"] is True
                    assert set(r["gold_microblocks"]).issubset(set(r["gold_para_microblocks"]))
            elif b == "A2":
                a2_ids.add(r["musique_train_id"])
                a2_qs.add(_norm_question_str(r["question"]))
                a2_ans_counts[_norm_ans_str(r["answer"])] += 1
                assert r["last_3_paragraphs_pure_distractors"] is True
                assert set(r["gold_microblocks"]).issubset(set(r["gold_para_microblocks"]))
            elif b == "A3":
                a3_openers[r["code_style"]].add(r["opener_id"])
                a3_shifts[r["code_style"]][r["jitter_shift"]] += 1
                assert set(r["gold_microblocks"]).issubset(set(r["gold_para_microblocks"]))
                for h_idx, hb in enumerate(r["gold_hop_microblocks"]):
                    sl = [t for blk in hb for t in r["input_ids"][blk * R_BLOCK : (blk + 1) * R_BLOCK]]
                    dec = _norm_ans_str(tok.decode(sl, skip_special_tokens=False))
                    assert _norm_ans_str(r["chain_entities"][h_idx]) in dec
                    assert _norm_ans_str(r["chain_entities"][h_idx + 1]) in dec

            prep = prepare_row(r, device=dev, spec=spec_d, inject_active=False, route_supervision_active=True)
            assert prep.injection_plan.active is False
            if b in ("A2", "A3"):
                assert prep.injection_plan.route_active is True
                g_set = set(prep.injection_plan.branch_route_gold_blocks[0])
                ign_set = set(prep.injection_plan.branch_route_ignore_blocks[0])
                assert 1 <= len(g_set) <= MAX_GOLD_BLOCKS
                assert g_set.isdisjoint(ign_set)
                if b == "A2" and len(ign_set) > 0:
                    a2_nonzero_ignore += 1
                route_on += 1
            else:
                assert prep.injection_plan.route_active is False

    assert len(buckets) == 2400
    assert len(a2_ids) == 1200 and len(a2_qs) == 1200
    assert max(a2_ans_counts.values()) <= 3
    assert a2_nonzero_ignore == 1200
    assert route_on == 1700
    assert matched_r1 == 150 and matched_r2 == 150 and matched_a4 == 320
    assert dict(boolq_ans) == {"Yes": 40, "No": 40}
    assert len(a3_openers["const"]) == 12 and len(a3_openers["func"]) == 12
    assert all(a3_shifts["const"][s] >= 50 for s in range(4))
    assert all(a3_shifts["func"][s] >= 50 for s in range(4))
    assert sum(1 for i in range(0, 2400, 8) if sum(b in ("R1", "R2") for b in buckets[i : i + 8]) == 1) == 300

    # Verify v1 `data/m2_natural_16k/` was NEVER touched!
    v1_sha = (DEFAULT_OUT_DIR / "SHA256SUMS").read_text(encoding="utf-8").strip().splitlines()
    assert len(v1_sha) == 7
    for line in v1_sha:
        digest, fname = line.split()
        assert hashlib.sha256((DEFAULT_OUT_DIR / fname).read_bytes()).hexdigest() == digest
