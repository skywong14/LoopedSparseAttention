"""Smoke and invariant tests for P0 probes on Qwen3.5-4B-Base (CUDA_VISIBLE_DEVICES=5)."""
from __future__ import annotations

import json
import random
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import pytest
import torch
from transformers import AutoTokenizer

from src.p0_probes import (
    DEFAULT_N_SINK,
    DEFAULT_R_BLOCK,
    DEFAULT_W_LOCAL,
    MODEL_ID,
    legal_remote_block_mask,
    load_qwen35_4b_base,
)
from src.p0_probes.bridge_probe import BridgeProbeModule, build_shared_prefix_sample, extract_final_token_and_doc_kv
from src.p0_probes.haystack import PG19Corpus, build_single_token_entity_pool, load_pg19_texts
from src.p0_probes.pg19_lookahead_and_sys import run_p0_5_pg19_lookahead_and_sys
from src.p0_probes.vt_final import (
    _extract_qwen35_attn_tensors,
    _one_shot_gqa_top_b_attention,
    build_vt_final_sample,
    patch_one_shot_gqa_sparse,
)


@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)


@pytest.fixture(scope="module")
def corpus(tokenizer):
    texts = load_pg19_texts(max_books=3)
    return PG19Corpus(tokenizer=tokenizer, texts=texts, max_books=3, max_tokens_per_book=10_000)


@pytest.fixture(scope="module")
def entity_pool(tokenizer):
    return build_single_token_entity_pool(tokenizer=tokenizer, min_pool_size=4000, max_pool_size=6000, seed=42)


def test_single_token_entity_pool_and_pg19(tokenizer, corpus, entity_pool):
    assert len(corpus.book_tokens) >= 1
    assert len(entity_pool.all_entities) >= 4000
    assert len(entity_pool.train_entities) == int(0.8 * len(entity_pool.all_entities))
    assert len(entity_pool.test_entities) == len(entity_pool.all_entities) - len(entity_pool.train_entities)
    assert set(entity_pool.train_entities).isdisjoint(set(entity_pool.test_entities))

    # Verify every sampled entity strictly encodes " " + w to 1 token
    for w in entity_pool.train_entities[:50] + entity_pool.test_entities[:50]:
        ids = tokenizer.encode(" " + w, add_special_tokens=False)
        assert len(ids) == 1


def test_shared_prefix_equal_length_invariants(tokenizer, corpus, entity_pool):
    rng = random.Random(123)
    sample = build_shared_prefix_sample(
        tokenizer=tokenizer,
        corpus=corpus,
        entities=entity_pool.test_entities,
        target_len=1024,
        num_distractors=20,
        rng=rng,
    )
    # Bit-identical prefix & equal total length across all 3 prompts
    assert sample.total_len == 1024
    assert len(sample.ids_2hop) == len(sample.ids_oracle) == len(sample.ids_1hop) == 1024
    p_len = sample.prefix_len
    assert sample.ids_2hop[:p_len] == sample.prefix_ids
    assert sample.ids_oracle[:p_len] == sample.prefix_ids
    assert sample.ids_1hop[:p_len] == sample.prefix_ids
    # Suffixes must differ (different query intent) yet have identical length
    assert sample.ids_2hop[p_len:] != sample.ids_oracle[p_len:]
    assert sample.ids_2hop[p_len:] != sample.ids_1hop[p_len:]

    # Facts must lie strictly inside remote candidate window [n_sink, total_len - w_local)
    for s, e in sample.all_fact_spans:
        assert s >= DEFAULT_N_SINK
        assert e <= sample.total_len - DEFAULT_W_LOCAL

    # Also check VT-final prompt invariants
    vt = build_vt_final_sample(
        tokenizer=tokenizer,
        corpus=corpus,
        seq_len=1024,
        num_chains=2,
        num_hops=3,
        rng=rng,
    )
    assert len(vt.input_ids) == 1024
    assert len(vt.target_code) == 5 and vt.target_code.isdigit()


def test_legal_remote_block_mask_no_sink_local_or_future_leak():
    q_pos = torch.tensor([0, 70, 71, 75, 127], dtype=torch.long)
    mask = legal_remote_block_mask(
        q_pos, num_blocks=32, n_sink=DEFAULT_N_SINK, w_local=DEFAULT_W_LOCAL, r_block=DEFAULT_R_BLOCK
    )
    # Block 0 is sink {0..3} -> NEVER legal
    assert not bool(mask[:, 0].any().item())
    # At q=70, local window is [7..70], block 1 is {4..7} which overlaps 7 -> empty
    assert not bool(mask[1].any().item())
    # At q=71, local window is [8..71], block 1 {4..7} becomes legal, block >= 2 not legal
    assert bool(mask[2, 1].item()) and not bool(mask[2, 2:].any().item())
    # At q=75, local window is [12..75], blocks 1 {4..7} and 2 {8..11} are legal
    assert bool(mask[3, 1].item()) and bool(mask[3, 2].item()) and not bool(mask[3, 3:].any().item())


def test_one_shot_full_budget_exact_partition_and_fallback_guard(tmp_path: Path, monkeypatch):
    import src.p0_probes.haystack as haystack_mod

    monkeypatch.setattr(haystack_mod, "FALLBACK_PG19_CACHE", tmp_path / "missing_cache")
    with pytest.raises(FileNotFoundError):
        load_pg19_texts(pg19_dir=tmp_path / "empty_pg19", allow_fallback=False)

    # Full-budget sparse (budget_b=512 >= N=256) must match eager FP32-softmax dense attention (zero dropped tokens)
    torch.manual_seed(0)
    bsz, n_q, n_kv, seq_len, d_h = 1, 16, 4, 256, 64
    q = torch.randn(bsz, n_q, seq_len, d_h, dtype=torch.bfloat16)
    k = torch.randn(bsz, n_kv, seq_len, d_h, dtype=torch.bfloat16)
    v = torch.randn(bsz, n_kv, seq_len, d_h, dtype=torch.bfloat16)
    scaling = d_h ** -0.5

    sparse_out = _one_shot_gqa_top_b_attention(
        q, k, v, scaling=scaling, budget_b=512, n_sink=4, w_local=64, r_block=4, q_chunk_size=64
    )
    k_rep = k.repeat_interleave(n_q // n_kv, dim=1)
    v_rep = v.repeat_interleave(n_q // n_kv, dim=1)
    causal = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool))
    logits = (torch.matmul(q.float(), k_rep.float().transpose(-1, -2)) * scaling).masked_fill(
        ~causal[None, None, :, :], float("-inf")
    )
    weights = torch.softmax(logits, dim=-1).to(torch.bfloat16)
    dense_out = torch.matmul(weights, v_rep).transpose(1, 2)
    max_diff = float((sparse_out - dense_out).abs().max().item())
    assert max_diff < 1e-3, f"Full-budget sparse diverged from eager FP32-softmax dense: max_diff={max_diff}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Qwen3.5-4B-Base tests")
def test_sparse_patch_and_shared_prefix_k_doc_identity(corpus, entity_pool):
    model, tok, full_layers = load_qwen35_4b_base(device="cuda", attn_implementation="sdpa")
    assert full_layers == [3, 7, 11, 15, 19, 23, 27, 31]

    rng = random.Random(7)
    sample = build_shared_prefix_sample(
        tokenizer=tok,
        corpus=corpus,
        entities=entity_pool.test_entities,
        target_len=1024,
        num_distractors=10,
        rng=rng,
    )

    # 1) Verify K_doc is bit-identical between P_2hop and P_oracle
    ext_2hop = extract_final_token_and_doc_kv(
        model, full_layers, sample.ids_2hop, sample.prefix_len, extract_k_doc=True
    )
    ext_ora = extract_final_token_and_doc_kv(
        model, full_layers, sample.ids_oracle, sample.prefix_len, extract_k_doc=True
    )
    for l_idx in full_layers:
        max_k_diff = float((ext_2hop[l_idx]["K_doc"] - ext_ora[l_idx]["K_doc"]).abs().max().item())
        assert max_k_diff == 0.0, f"Layer {l_idx} K_doc differed across shared prefix: {max_k_diff}"

    # 2) Verify sparse patch matches dense closely when F(i) covers causal window (N=68),
    # stays close at N=256 with full remote budget, and restores cleanly to bit-identical dense.
    inp68 = torch.tensor([sample.ids_2hop[:68]], dtype=torch.long, device="cuda")
    inp256 = torch.tensor([sample.ids_2hop[:256]], dtype=torch.long, device="cuda")
    with torch.no_grad():
        logits_dense68 = model(inp68, use_cache=False).logits
        logits_dense256 = model(inp256, use_cache=False).logits
        with patch_one_shot_gqa_sparse(model, full_layers, budget_b=512):
            logits_sparse68 = model(inp68, use_cache=False).logits
            logits_sparse256 = model(inp256, use_cache=False).logits
        logits_after_restore = model(inp256, use_cache=False).logits

    assert float((logits_dense256 - logits_after_restore).abs().max().item()) == 0.0
    mean_diff68 = float((logits_dense68 - logits_sparse68).float().abs().mean().item())
    mean_diff256 = float((logits_dense256 - logits_sparse256).float().abs().mean().item())
    assert mean_diff68 < 0.05, f"N=68 sdpa dense vs sparse mean diff too large: {mean_diff68}"
    assert mean_diff256 < 0.05, f"N=256 sdpa dense vs sparse mean diff too large: {mean_diff256}"
    assert int(logits_dense68[0, -1].argmax()) == int(logits_sparse68[0, -1].argmax())

    # Compare full-budget sparse (budget_b=512 >= N=256) against exact FP32-softmax dense reference on full_layers
    eager_origs: dict[int, object] = {}
    try:
        from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb

        for l_idx in full_layers:
            mod = model.model.layers[l_idx].self_attn
            eager_origs[l_idx] = mod.forward

            def _make_dense_fp32(m: torch.nn.Module):
                def _dense_fp32_fwd(hidden_states, position_embeddings, attention_mask, past_key_values=None, **kwargs):
                    inp_s = hidden_states.shape[:-1]
                    hs = (*inp_s, -1, m.head_dim)
                    q_t, gate = torch.chunk(m.q_proj(hidden_states).view(*inp_s, -1, m.head_dim * 2), 2, dim=-1)
                    q_s = m.q_norm(q_t.view(hs)).transpose(1, 2)
                    k_s = m.k_norm(m.k_proj(hidden_states).view(hs)).transpose(1, 2)
                    v_s = m.v_proj(hidden_states).view(hs).transpose(1, 2)
                    cos, sin = position_embeddings
                    q_s, k_s = apply_rotary_pos_emb(q_s, k_s, cos, sin)
                    n_rep = q_s.shape[1] // k_s.shape[1]
                    k_rep = k_s.repeat_interleave(n_rep, dim=1)
                    v_rep = v_s.repeat_interleave(n_rep, dim=1)
                    seq_n = q_s.shape[2]
                    causal = torch.tril(torch.ones((seq_n, seq_n), device=q_s.device, dtype=torch.bool))
                    lgt = (torch.matmul(q_s.float(), k_rep.float().transpose(-1, -2)) * m.scaling).masked_fill(
                        ~causal[None, None, :, :], float("-inf")
                    )
                    w = torch.softmax(lgt, dim=-1).to(v_s.dtype)
                    out = torch.matmul(w, v_rep).transpose(1, 2).reshape(*inp_s, -1).contiguous()
                    out = out * torch.sigmoid(gate.reshape(*inp_s, -1))
                    return m.o_proj(out), None

                return _dense_fp32_fwd

            mod.forward = _make_dense_fp32(mod)

        with torch.no_grad():
            logits_eager_fp32_256 = model(inp256, use_cache=False).logits
    finally:
        for l_idx, orig_fn in eager_origs.items():
            model.model.layers[l_idx].self_attn.forward = orig_fn

    mean_eager_diff256 = float((logits_eager_fp32_256 - logits_sparse256).float().abs().mean().item())
    assert mean_eager_diff256 < 5e-3, f"N=256 full-budget sparse vs eager FP32-softmax dense diff too large: {mean_eager_diff256}"

    # 3) Verify BridgeProbeModule does not mutate live model q_norm.weight.requires_grad
    live_q_norm = model.model.layers[full_layers[0]].self_attn.q_norm
    orig_req_grad = live_q_norm.weight.requires_grad
    _ = BridgeProbeModule(rank=32, q_norm_module=live_q_norm, mode="free", input_mask="both")
    assert live_q_norm.weight.requires_grad is orig_req_grad

    # 4) Regression test for C1: P0.5 with num_seqs=2 must restore all attention hooks bit-identically
    p05_res = run_p0_5_pg19_lookahead_and_sys(
        model=model,
        corpus=corpus,
        full_layers=full_layers,
        seq_len=512,
        num_seqs=2,
        budgets=(128, 256),
        lookahead_epochs=2,
        lookahead_q_per_seq=32,
        seed=42,
    )
    assert p05_res["num_seqs"] == 2
    with torch.no_grad():
        logits_after_p05 = model(inp256, use_cache=False).logits
    p05_restore_diff = float((logits_dense256 - logits_after_p05).abs().max().item())
    assert p05_restore_diff == 0.0, f"P0.5 hook leak corrupted model logits (max_abs_diff={p05_restore_diff})"

    # Release GPU memory before subprocess CLI test
    del model
    torch.cuda.empty_cache()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for end-to-end P0 smoke")
def test_p0_smoke_end_to_end(tmp_path: Path):
    out_dir = tmp_path / "p0_smoke_run"
    cmd = [
        sys.executable,
        "scripts/run_p0_all.py",
        "--mode",
        "smoke",
        "--output-dir",
        str(out_dir),
        "--seed",
        "42",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"run_p0_all.py failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    summary_path = out_dir / "summary.json"
    assert summary_path.exists()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    metrics = summary["metrics"]
    assert metrics["full_attention_layers"] == [3, 7, 11, 15, 19, 23, 27, 31]
    assert metrics["entity_pool_size"] >= 4000
    assert metrics["used_synthetic_fallback"] is False
    assert metrics["num_pg19_books_loaded"] >= 1
    assert "p0_0" in metrics and "3" in metrics["p0_0"]["layers"]
    assert "p0_1" in metrics and len(metrics["p0_1"]["cells"]) >= 1
    assert "p0_234" in metrics and "p0_4_bridge_probe" in metrics["p0_234"]
    p02_layer3 = metrics["p0_234"]["p0_2_recall_at_c"]["N1024"]["3"]
    assert "p1hop_hop1_recall_at_C" in p02_layer3 and "p1hop_hop2_recall_at_C" in p02_layer3
    assert "p0_5" in metrics and "union_tile_rho" in metrics["p0_5"]
    assert metrics["p0_5"]["num_seqs"] == 2
    assert "L3->L7" in metrics["p0_5"]["l_to_l4_lookahead"]
