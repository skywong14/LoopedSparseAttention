"""Comprehensive unit and GPU smoke tests for the P1 synthetic multi-hop suite."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pytest
import torch

from scripts.run_p1_queue import build_tier_jobs
from src.p1_synth.data import (
    ANS_PROMPT_TOKEN,
    FACT_END,
    FACT_LEN,
    FACT_START,
    GUARD_END,
    GUARD_START,
    GUARD_TOKEN,
    HOP_TOKENS,
    NUM_ENTITIES,
    NUM_FACTS,
    NUM_QUERIES,
    PAD_START,
    PAD_TOKEN,
    Q_START_TOKEN,
    QUERY_END,
    QUERY_LEN,
    QUERY_START,
    REL_NOP_TOKEN,
    REL_START,
    REL_TOKENS,
    SEP_TOKEN,
    SEQ_LEN,
    SINK_TOKENS,
    P1GraphConfig,
    generate_p1_sequence,
)
from src.p1_synth.model import P1HybridTransformer, P1ModelConfig, build_p1_masks
from src.p1_synth.train import P1TrainConfig, run_training


def _extract_facts_from_seq(input_ids: np.ndarray) -> list[tuple[int, int, int]]:
    facts = []
    for f in range(NUM_FACTS):
        base = FACT_START + f * FACT_LEN
        assert input_ids[base] == SEP_TOKEN
        subj = int(input_ids[base + 1])
        rel = int(input_ids[base + 2]) - REL_START
        obj = int(input_ids[base + 3])
        facts.append((subj, rel, obj))
    return facts


@pytest.mark.parametrize("d_out", [1, 4])
@pytest.mark.parametrize("order", ["shuffled", "forward", "reverse"])
def test_graph_cycles_layout_and_traversal(d_out: int, order: str) -> None:
    rng = np.random.default_rng(1234 + d_out)
    cfg = P1GraphConfig(d_out=d_out, order=order)  # type: ignore[arg-type]
    sample = generate_p1_sequence(rng, cfg)
    ids = sample.input_ids

    assert ids.shape == (SEQ_LEN,)
    assert tuple(ids[:4].tolist()) == SINK_TOKENS
    assert np.all(ids[GUARD_START:GUARD_END] == GUARD_TOKEN)
    assert np.all(ids[PAD_START:] == PAD_TOKEN)

    facts = _extract_facts_from_seq(ids)
    assert len(facts) == NUM_FACTS

    # Verify per-relation permutation structure: in-deg=1, out-deg=1, min cycle >= 6
    m_ent = NUM_FACTS // d_out
    by_rel: dict[int, dict[int, int]] = {r: {} for r in range(d_out)}
    in_deg: dict[int, dict[int, int]] = {r: {} for r in range(d_out)}
    for subj, rel, obj in facts:
        assert 0 <= subj < NUM_ENTITIES
        assert 0 <= obj < NUM_ENTITIES
        assert subj != obj  # zero self-loops
        assert subj not in by_rel[rel]
        by_rel[rel][subj] = obj
        in_deg[rel][obj] = in_deg[rel].get(obj, 0) + 1

    for r in range(d_out):
        assert len(by_rel[r]) == m_ent
        assert set(by_rel[r].keys()) == set(in_deg[r].keys())
        assert all(c == 1 for c in in_deg[r].values())
        visited: set[int] = set()
        for start in by_rel[r]:
            if start in visited:
                continue
            cur = start
            cyc_len = 0
            while cur not in visited:
                visited.add(cur)
                cur = by_rel[r][cur]
                cyc_len += 1
            assert cyc_len >= 6

    # Verify all 16 packed queries and ground-truth chain traversal
    hop_hist = {1: 0, 2: 0, 3: 0, 4: 0}
    starts_seen: set[int] = set()
    edge_to_fact_pos = {(s, r, o): idx for idx, (s, r, o) in enumerate(facts)}

    for m in range(NUM_QUERIES):
        base = QUERY_START + m * QUERY_LEN
        assert ids[base] == Q_START_TOKEN
        assert ids[base + 7] == ANS_PROMPT_TOKEN
        assert sample.ans_positions[m] == base + 7

        e0 = int(ids[base + 1])
        assert e0 not in starts_seen
        starts_seen.add(e0)

        k = int(sample.hops[m])
        assert ids[base + 6] == HOP_TOKENS[k - 1]
        hop_hist[k] += 1

        cur = e0
        chain_pos: list[int] = []
        for step in range(4):
            tok = int(ids[base + 2 + step])
            if step < k:
                assert tok in REL_TOKENS
                r = tok - REL_START
                nxt = by_rel[r][cur]
                chain_pos.append(edge_to_fact_pos[(cur, r, nxt)])
                cur = nxt
            else:
                assert tok == REL_NOP_TOKEN

        assert cur == int(sample.targets[m])
        assert chain_pos == sample.chain_fact_positions[m]

        if order == "forward" and k >= 2:
            assert all(chain_pos[i] < chain_pos[i + 1] for i in range(len(chain_pos) - 1))
        if order == "reverse" and k >= 2:
            assert all(chain_pos[i] > chain_pos[i + 1] for i in range(len(chain_pos) - 1))

    assert hop_hist == {1: 4, 2: 4, 3: 4, 4: 4}


def test_min_chain_gap_spacing() -> None:
    rng = np.random.default_rng(77)
    cfg = P1GraphConfig(d_out=4, order="forward", min_chain_gap=3)
    sample = generate_p1_sequence(rng, cfg)
    for m in range(NUM_QUERIES):
        pos = sample.chain_fact_positions[m]
        for i in range(len(pos) - 1):
            assert pos[i + 1] - pos[i] >= 4


def test_strict_local_sep_isolation_and_query_isolation() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)

    rng = np.random.default_rng(42)
    sample = generate_p1_sequence(rng, P1GraphConfig(d_out=4, order="shuffled"))
    ids_a = torch.from_numpy(sample.input_ids).unsqueeze(0).to(device)

    # 1. Intra-fact [SEP] local isolation check directly on P1LocalBlock
    model = P1HybridTransformer(P1ModelConfig(variant="M4_ours_v12", num_macro_blocks=1)).to(device)
    model.eval()
    local_mask = model.local_mask

    with torch.no_grad():
        x_base = model.embed(ids_a)
        local_block = model.macro_blocks[0]["locals"][0]
        out_a = local_block(x_base, local_mask)

        # Perturb fact 1 (tokens [8..11]) and check fact 0 ([4..7]) and fact 2 ([12..15]) change by 0.0
        ids_fact_pert = ids_a.clone()
        ids_fact_pert[0, 8:12] = (ids_fact_pert[0, 8:12] + 1) % NUM_ENTITIES
        out_b = local_block(model.embed(ids_fact_pert), local_mask)
        assert torch.max(torch.abs(out_a[0, 4:8] - out_b[0, 4:8])).item() == 0.0
        assert torch.max(torch.abs(out_a[0, 12:16] - out_b[0, 12:16])).item() == 0.0

        # Perturb obj token (+3) of fact 0 and check tokens +0, +1, +2 of fact 0 change by 0.0
        ids_causal_pert = ids_a.clone()
        ids_causal_pert[0, 7] = (ids_causal_pert[0, 7] + 1) % NUM_ENTITIES
        out_c = local_block(model.embed(ids_causal_pert), local_mask)
        assert torch.max(torch.abs(out_a[0, 4:7] - out_c[0, 4:7])).item() == 0.0

    # 2. Strict end-to-end query isolation across variants (dense_loop, M4_ours_v12, unmasked_swa_w4)
    ans_pos = torch.from_numpy(sample.ans_positions).unsqueeze(0).to(device)
    for variant, local_mode in [
        ("dense_loop", "sep_isolated"),
        ("M4_ours_v12", "sep_isolated"),
        ("M4_ours_v12", "unmasked_swa_w4"),
    ]:
        m_cfg = P1ModelConfig(variant=variant, local_mode=local_mode, num_macro_blocks=2)  # type: ignore[arg-type]
        m_test = P1HybridTransformer(m_cfg).to(device)
        m_test.eval()
        ids_q_pert = ids_a.clone()
        # Perturb query 0 tokens [1828..1834]
        ids_q_pert[0, QUERY_START + 1] = (ids_q_pert[0, QUERY_START + 1] + 5) % NUM_ENTITIES
        ids_q_pert[0, QUERY_START + 2] = REL_TOKENS[1]

        with torch.no_grad():
            logits_1 = m_test(ids_a, ans_positions=ans_pos)
            logits_2 = m_test(ids_q_pert, ans_positions=ans_pos)

        diff_q0 = torch.max(torch.abs(logits_1[0, 0] - logits_2[0, 0])).item()
        diff_others = torch.max(torch.abs(logits_1[0, 1:] - logits_2[0, 1:])).item()
        assert diff_q0 > 1e-4, f"Query 0 logits did not change for {variant}/{local_mode}"
        assert diff_others == 0.0, f"Query isolation violated for {variant}/{local_mode}: diff={diff_others}"

    # 3. Verify cand_block_mask excludes sinks, w_local, PAD, and other queries
    masks = build_p1_masks(P1ModelConfig(r_block=4))
    cand = masks["cand_block_mask"]
    valid = masks["valid_mask"]
    assert not cand[:, 0].any()  # sink block 0 never in C(i)
    assert not valid[:PAD_START, PAD_START:].any()  # non-PAD tokens never attend to PAD
    for m in range(NUM_QUERIES):
        q_row = QUERY_START + m * QUERY_LEN + 7
        # Queries >= 1828 // 4 = 457 (including sibling queries & PAD) must never appear in C(q_row)
        assert not cand[q_row, QUERY_START // 4 :].any()


def test_lse_merge_nan_safe_backward() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m4 = P1HybridTransformer(P1ModelConfig(variant="M4_ours_v12", num_macro_blocks=1)).to(device)
    g_attn = m4.macro_blocks[0]["global"].attn

    o_acc = torch.randn(2, 16, 8, 32, device=device, requires_grad=True)
    l_acc = torch.full((2, 16, 8), float("-inf"), device=device, requires_grad=True)
    l_acc_mixed = torch.where(
        torch.arange(16, device=device).view(1, 16, 1) % 2 == 0,
        torch.zeros_like(l_acc),
        l_acc,
    )
    a_t = torch.randn(2, 16, 8, 32, device=device, requires_grad=True)
    l_t = torch.full((2, 16, 8), float("-inf"), device=device, requires_grad=True)

    o_new, l_new = g_attn._lse_merge(o_acc, l_acc_mixed, a_t, l_t)
    loss = o_new.sum() + torch.where(torch.isfinite(l_new), l_new, torch.zeros_like(l_new)).sum()
    loss.backward()

    assert torch.isfinite(o_new).all()
    assert torch.isfinite(o_acc.grad).all()
    assert torch.isfinite(a_t.grad).all()
    assert torch.isfinite(g_attn.merge_bias.grad).all()


def test_v12_step0_identity_param_parity_and_gradients() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(17)

    # Parameter-count parity across M1..M5
    m1 = P1HybridTransformer(P1ModelConfig(variant="M1_oneshot", num_macro_blocks=1)).to(device)
    m2 = P1HybridTransformer(P1ModelConfig(variant="M2_locked", num_macro_blocks=1)).to(device)
    m3 = P1HybridTransformer(P1ModelConfig(variant="M3_parallel2g", num_macro_blocks=1)).to(device)
    m4 = P1HybridTransformer(P1ModelConfig(variant="M4_ours_v12", num_macro_blocks=1)).to(device)
    m5 = P1HybridTransformer(P1ModelConfig(variant="M5_headonly", num_macro_blocks=1)).to(device)

    p_m1 = sum(p.numel() for p in m1.parameters())
    p_m4 = sum(p.numel() for p in m4.parameters())
    assert p_m1 == p_m4
    assert sum(p.numel() for p in m2.parameters()) == p_m4
    assert sum(p.numel() for p in m3.parameters()) == p_m4
    assert sum(p.numel() for p in m5.parameters()) == p_m4

    # Copy exact weights from m4 into m1 (B_q=0, lambda=1, merge_bias=0 at init)
    m1.load_state_dict(m4.state_dict())
    m1.eval()
    m4.eval()

    rng = np.random.default_rng(99)
    sample = generate_p1_sequence(rng, P1GraphConfig(d_out=4, order="shuffled"))
    ids = torch.from_numpy(sample.input_ids).unsqueeze(0).to(device)
    ans_pos = torch.from_numpy(sample.ans_positions).unsqueeze(0).to(device)
    targets = torch.from_numpy(sample.targets).unsqueeze(0).to(device)

    with torch.no_grad():
        logits_m1 = m1(ids, ans_positions=ans_pos, dense_override=False)
        logits_m4 = m4(ids, ans_positions=ans_pos, dense_override=False)

    max_diff = torch.max(torch.abs(logits_m1 - logits_m4)).item()
    assert max_diff < 1e-5, f"v1.2 step-0 Partitioned-Softmax identity failed: max_diff={max_diff}"

    # Verify step-0 non-zero gradient on bridge_B_q and merge_bias in M4
    m4.train()
    logits = m4(ids, ans_positions=ans_pos, dense_override=False)
    loss = torch.nn.functional.cross_entropy(logits.view(-1, logits.shape[-1]), targets.view(-1))
    loss.backward()

    g_layer = m4.macro_blocks[0]["global"].attn
    assert g_layer.bridge_B_q.weight.grad is not None
    assert g_layer.bridge_B_q.weight.grad.abs().max().item() > 0.0
    assert g_layer.merge_bias.grad is not None
    assert g_layer.merge_bias.grad.abs().max().item() > 0.0


@pytest.mark.parametrize("r_block", [1, 4])
def test_all_variants_forward_and_extrapolation(r_block: int) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(5)
    sample = generate_p1_sequence(rng, P1GraphConfig(d_out=4, order="shuffled"))
    ids = torch.from_numpy(sample.input_ids).unsqueeze(0).to(device)
    ans_pos = torch.from_numpy(sample.ans_positions).unsqueeze(0).to(device)

    variants = (
        "dense_1r",
        "dense_loop",
        "M1_oneshot",
        "M2_locked",
        "M3_parallel2g",
        "M4_ours_v12",
        "M5_headonly",
        "mura",
    )
    for var in variants:
        cfg = P1ModelConfig(variant=var, r_block=r_block, b_total_tokens=16)  # type: ignore[arg-type]
        model = P1HybridTransformer(cfg).to(device)
        out = model(ids, ans_positions=ans_pos)
        assert out.shape == (1, NUM_QUERIES, cfg.vocab_size)
        assert torch.isfinite(out).all()

    # Extrapolation T=1..4 on M4_ours_v12 and plus1_sparse_layer
    m4 = P1HybridTransformer(P1ModelConfig(variant="M4_ours_v12", r_block=r_block, b_total_tokens=16)).to(device)
    for t_eval in (1, 2, 3, 4):
        out = m4(ids, ans_positions=ans_pos, eval_num_rounds=t_eval)
        assert out.shape == (1, NUM_QUERIES, m4.cfg.vocab_size)
        assert torch.isfinite(out).all()

    p1s = P1HybridTransformer(
        P1ModelConfig(variant="M1_oneshot", arch_variant="plus1_sparse_layer", r_block=r_block, b_total_tokens=16)
    ).to(device)
    assert p1s.extra_global is not None
    assert not hasattr(p1s.extra_global.attn, "bridge_A")
    out_p1s = p1s(ids, ans_positions=ans_pos)
    assert torch.isfinite(out_p1s).all()

    # Verify unmasked_swa_w4 isolates queries from guard tokens and sibling queries
    masks_swa = build_p1_masks(P1ModelConfig(local_mode="unmasked_swa_w4"))
    assert not masks_swa["local_mask"][QUERY_START:, :QUERY_START].any()
    assert masks_swa["local_mask"][FACT_START + 4, FACT_START + 3]  # cross-fact window on doc tokens


def test_m2_locked_anneal_budget() -> None:
    from src.p1_synth.train import _compute_budgets

    cfg = P1ModelConfig(variant="M2_locked", r_block=4, b_total_tokens=16)
    k1_start, k2_start, dense_start = _compute_budgets(cfg, "anneal", 0, 4000)
    k1_end, k2_end, dense_end = _compute_budgets(cfg, "anneal", 3999, 4000)
    assert not dense_start and not dense_end
    assert k1_start == k2_start == 448
    assert k1_end == k2_end == 4


def test_queue_job_counts() -> None:
    assert len(build_tier_jobs(0)) == 6
    assert len(build_tier_jobs(1)) == 20
    assert len(build_tier_jobs(2)) >= 20


def test_gpu_smoke_run_50_steps(tmp_path: Path) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for GPU smoke test")

    run_dir = tmp_path / "smoke_m4"
    cfg = P1TrainConfig(
        out_dir=str(run_dir),
        variant="M4_ours_v12",
        d_out=4,
        order="shuffled",
        num_macro_blocks=1,
        r_block=4,
        b_total_tokens=16,
        seed=42,
        eval_seed=99999,
        batch_size=8,
        eval_batch_size=8,
        warmup_max_steps=20,
        anneal_steps=15,
        sparse_steps=15,
        eval_every=10,
        mid_eval_seqs=8,
        final_eval_seqs=16,
        num_workers=0,
    )
    summary = run_training(cfg)

    assert (run_dir / "summary.json").exists()
    assert (run_dir / "metrics.jsonl").exists()
    assert summary["phase_steps"]["total_steps"] == 50

    lines = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines() if line.strip()]
    assert len(lines) >= 4
    assert all(np.isfinite(r["train_loss"]) and np.isfinite(r["eval_loss"]) for r in lines)
    assert lines[-1]["eval_loss"] <= lines[0]["eval_loss"] + 0.05

    assert set(summary["extrapolation"].keys()) == {"iso_per_round", "iso_total"}
    assert set(summary["extrapolation"]["iso_per_round"].keys()) == {"T1", "T2", "T3", "T4"}
    assert set(summary["extrapolation"]["iso_total"].keys()) == {"T1", "T2", "T3", "T4"}
    for key in ("command", "git_commit", "python_executable", "cuda_visible_devices", "gpu_info", "metrics"):
        assert key in summary
