"""Code Gate 0.5 unit tests for LoopAttention v1.2-prog operator upgrades.

Covers all 7 operator deliverables on both CPU and CUDA (when available):
1. Strict causal `prob_max` LSE masking (0.0% future-perturbation block selection flip) + `past_len`/`q_positions`.
2. Chunked BF16-input / FP32-accumulate online causal `prob_max` scorer (`chunk_q=256`, bounded memory, close FP32 match).
3. Pure progressive LSE (`gamma_h == 0`, no `gamma_h` param) & Step-0 identity across uneven splits `T=2/3/4`.
4. True parameter-saving `M5_headonly` (`4096` width, exact Qwen3.5-4B 8-layer param counts).
5. Efficient `keep_mask` suffix-only multi-round execution (uniform, all-False, all-True, heterogeneous batch).
6. `BlockIndexer` upgrades (`unit_rms_norm`, positive `(tau_1, tau_ge2)`, `enable_indexer_grad`, `past_len > 0`).
7. `int32` block index safety for `num_blocks >= 65535` (`N_k >= 256K`) and sentinel non-collision.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch
from transformers import DynamicCache

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.models.loop_attention import (
    INT32_MIN_SEQ_LEN_K,
    UINT16_MAX_BLOCK_COUNT,
    LoopAttention,
    LoopAttentionConfig,
    block_indices_to_mask,
    build_partition_masks,
    pack_block_indices,
    select_block_index_dtype,
)
from src.models.qwen35_patch import patch_qwen35_layer


def _test_devices() -> list[torch.device]:
    devs = [torch.device("cpu")]
    if torch.cuda.is_available():
        devs.append(torch.device("cuda:0"))
    return devs


TEST_DEVICES = _test_devices()


def _make_rotary_cos_sin(
    batch_size: int,
    seq_len: int,
    rotary_dim: int,
    device: torch.device,
    dtype: torch.dtype,
    offset: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (
        10000.0 ** (torch.arange(0, rotary_dim, 2, device=device, dtype=torch.float32) / rotary_dim)
    )
    pos = torch.arange(offset, offset + seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos().unsqueeze(0).expand(batch_size, seq_len, rotary_dim).to(dtype)
    sin = emb.sin().unsqueeze(0).expand(batch_size, seq_len, rotary_dim).to(dtype)
    return cos, sin


def _assert_all_grads_finite(module: torch.nn.Module) -> None:
    for name, param in module.named_parameters():
        if param.grad is not None:
            assert torch.isfinite(param.grad).all(), f"Non-finite gradient in {name}"


# ---------------------------------------------------------------------------
# 1. Causal prob_max LSE fix & logical positions (0.0% future flip)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", TEST_DEVICES)
@pytest.mark.parametrize("mask_kind", ["none", "2d_all_ones", "2d_left_pad", "4d_causal"])
@pytest.mark.parametrize("use_chunked", [False, True])
def test_cg05_1_causal_prob_max_zero_future_flip(
    device: torch.device,
    mask_kind: str,
    use_chunked: bool,
) -> None:
    """Perturbing future tokens j >= cutoff MUST cause 0.0% score/selection/output change for i < cutoff."""
    torch.manual_seed(101)
    bsz, seq_len = 2, 192
    cutoff = 144
    d_model, h_q, h_kv, d_h = 128, 8, 2, 32
    r_block, n_sink, w_local = 4, 4, 16

    m = LoopAttention(
        hidden_size=d_model,
        num_attention_heads=h_q,
        num_key_value_heads=h_kv,
        head_dim=d_h,
        mode="disjoint_loop_sparse",
        num_rounds=2,
        r_block=r_block,
        n_sink=n_sink,
        w_local=w_local,
        B_total=32,
        B_1=16,
        B_2=16,
        bridge_rank=32,
        router_type="exact_qk",
        exact_qk_agg="prob_max",
        exact_qk_use_chunked=use_chunked,
        exact_qk_chunk_q=48,
        exact_qk_chunk_k=64,
        progressive_lse=True,
    ).to(device)
    with torch.no_grad():
        assert m.bridge_Bq is not None
        m.bridge_Bq.weight.normal_(0.0, 0.25)
        m.merge_bias.normal_(0.0, 0.5)

    u_clean = torch.randn(bsz, seq_len, d_model, device=device, dtype=torch.float32)
    u_pert = u_clean.clone()
    u_pert[:, cutoff:, :] = u_pert[:, cutoff:, :] + 30.0 * torch.randn_like(u_pert[:, cutoff:, :])
    pos_emb = _make_rotary_cos_sin(bsz, seq_len, 16, device, torch.float32)

    if mask_kind == "none":
        attn_mask = None
    elif mask_kind == "2d_all_ones":
        attn_mask = torch.ones((bsz, seq_len), device=device, dtype=torch.long)
    elif mask_kind == "2d_left_pad":
        attn_mask = torch.ones((bsz, seq_len), device=device, dtype=torch.long)
        attn_mask[0, :20] = 0
        attn_mask[1, :12] = 0
    else:
        causal = torch.tril(torch.ones((seq_len, seq_len), device=device, dtype=torch.bool))
        attn_mask = torch.where(causal, 0.0, float("-inf"))[None, None, :, :].expand(bsz, 1, seq_len, seq_len)

    # Capture Round-1 and Round-2 selected block masks by wrapping _select_topk_blocks
    recorded: list[torch.Tensor] = []
    orig_select = m._select_topk_blocks

    def _spy_select(block_scores: torch.Tensor, avail_mask: torch.Tensor, budget_tokens: int) -> torch.Tensor:
        sel = orig_select(block_scores, avail_mask, budget_tokens)
        recorded.append(sel.detach().clone())
        return sel

    m._select_topk_blocks = _spy_select  # type: ignore[method-assign]

    with torch.no_grad():
        recorded.clear()
        out_clean, _ = m(u_clean, position_embeddings=pos_emb, attention_mask=attn_mask)
        sel_clean = list(recorded)

        recorded.clear()
        out_pert, _ = m(u_pert, position_embeddings=pos_emb, attention_mask=attn_mask)
        sel_pert = list(recorded)

    assert len(sel_clean) == 2 and len(sel_pert) == 2
    assert torch.isfinite(out_clean).all() and torch.isfinite(out_pert).all()

    for round_idx in range(2):
        # Compare selected remote blocks strictly before cutoff
        flips = (sel_clean[round_idx][:, :, :cutoff, :] != sel_pert[round_idx][:, :, :cutoff, :]).any(dim=-1)
        flip_rate = flips.float().mean().item()
        assert flip_rate == 0.0, (
            f"Causal violation in Round {round_idx + 1} (mask={mask_kind}, chunked={use_chunked}): "
            f"flip_rate={flip_rate:.4%}"
        )

    prefix_out_diff = (out_clean[:, :cutoff, :] - out_pert[:, :cutoff, :]).abs().max().item()
    assert prefix_out_diff < 1e-6, f"Prefix output changed on future perturbation: {prefix_out_diff}"


@pytest.mark.parametrize("device", TEST_DEVICES)
def test_cg05_1b_logical_positions_past_len_and_q_positions(device: torch.device) -> None:
    """Verify `past_len` and explicit 1D/2D `q_positions` in `_compute_exact_qk_block_scores` & `build_partition_masks`."""
    torch.manual_seed(102)
    bsz, seq_len = 2, 160
    s_fork = 96
    m_len = seq_len - s_fork
    d_model, h_q, h_kv, d_h = 64, 8, 2, 16
    r_block, n_sink, w_local = 4, 4, 16

    mod = LoopAttention(
        hidden_size=d_model,
        num_attention_heads=h_q,
        num_key_value_heads=h_kv,
        head_dim=d_h,
        r_block=r_block,
        n_sink=n_sink,
        w_local=w_local,
        exact_qk_agg="prob_max",
    ).to(device)

    q_full = torch.randn(bsz, h_q, seq_len, d_h, device=device)
    k_full = torch.randn(bsz, h_kv, seq_len, d_h, device=device)

    scores_full = mod._compute_exact_qk_block_scores(q_full, k_full, use_chunked=False)
    scores_past = mod._compute_exact_qk_block_scores(
        q_full[:, :, s_fork:, :], k_full, past_len=s_fork, use_chunked=False
    )
    assert (scores_past - scores_full[:, :, s_fork:, :]).abs().max().item() < 1e-6

    # Explicit 1D non-contiguous q_positions
    idx_1d = torch.tensor([12, 37, 96, 127, 159], device=device, dtype=torch.long)
    scores_1d = mod._compute_exact_qk_block_scores(
        q_full[:, :, idx_1d, :], k_full, q_positions=idx_1d, use_chunked=False
    )
    assert (scores_1d - scores_full[:, :, idx_1d, :]).abs().max().item() < 1e-6

    # Explicit 2D per-batch q_positions (both FP32 ref and chunked)
    idx_2d = torch.tensor([[10, 50, 120, 155], [20, 75, 110, 140]], device=device, dtype=torch.long)
    q_2d = torch.stack([q_full[b, :, idx_2d[b], :] for b in range(bsz)], dim=0)
    scores_2d_ref = mod._compute_exact_qk_block_scores(q_2d, k_full, q_positions=idx_2d, use_chunked=False)
    scores_2d_chk = mod._compute_exact_qk_block_scores(
        q_2d, k_full, q_positions=idx_2d, use_chunked=True, chunk_q=2, chunk_k=32, matmul_dtype=torch.float32
    )
    expected_2d = torch.stack([scores_full[b, :, idx_2d[b], :] for b in range(bsz)], dim=0)
    assert (scores_2d_ref - expected_2d).abs().max().item() < 1e-6
    assert (scores_2d_chk - expected_2d).abs().max().item() < 1e-6

    # Partition mask parity with past_len & 2D q_positions
    f_full, c_full = build_partition_masks(seq_len, r_block, n_sink, w_local, device=device)
    f_sub, c_sub = build_partition_masks(m_len, r_block, n_sink, w_local, seq_len_k=seq_len, device=device, past_len=s_fork)
    assert torch.equal(f_sub, f_full[s_fork:])
    assert torch.equal(c_sub, c_full[s_fork:])
    f_2d, c_2d = build_partition_masks(4, r_block, n_sink, w_local, seq_len_k=seq_len, device=device, q_positions=idx_2d)
    for b in range(bsz):
        assert torch.equal(f_2d[b], f_full[idx_2d[b]])
        assert torch.equal(c_2d[b], c_full[idx_2d[b]])


# ---------------------------------------------------------------------------
# 2. Chunked BF16-input / FP32-accumulate online causal prob_max scorer
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", TEST_DEVICES)
@pytest.mark.parametrize("agg", ["prob_max", "max", "mean"])
def test_cg05_2a_chunked_fp32_exact_equivalence(device: torch.device, agg: str) -> None:
    """With `matmul_dtype=fp32`, 2-pass online LSE chunked scorer matches FP32 ref to < 1e-6 (incl. non-aligned dims & masks)."""
    torch.manual_seed(201)
    bsz, seq_len_q, seq_len_k = 2, 131, 315  # deliberate non-multiples of r_block=4, chunk_q=37, chunk_k=64
    h_q, h_kv, d_h = 8, 2, 32

    mod = LoopAttention(
        hidden_size=64,
        num_attention_heads=h_q,
        num_key_value_heads=h_kv,
        head_dim=d_h,
        r_block=4,
        exact_qk_agg=agg,  # type: ignore[arg-type]
    ).to(device)

    q = torch.randn(bsz, h_q, seq_len_q, d_h, device=device, dtype=torch.float32)
    k = torch.randn(bsz, h_kv, seq_len_k, d_h, device=device, dtype=torch.float32)

    # Left-padded mask with all-masked query rows on batch 0
    ext_valid = torch.ones((bsz, h_kv, seq_len_q, seq_len_k), device=device, dtype=torch.bool)
    ext_valid[0, :, :, :200] = False  # early rows with past_len=184 have 0 valid causal keys!

    for ext in (None, ext_valid):
        ref = mod._compute_exact_qk_block_scores_fp32(q, k, ext_valid_tok=ext)
        chk = mod._compute_exact_qk_block_scores_chunked(
            q,
            k,
            ext_valid_tok=ext,
            chunk_q=37,
            chunk_k=64,
            matmul_dtype=torch.float32,
        )
        assert ref.shape == chk.shape
        # Check exact finite/inf placement
        assert torch.equal(torch.isfinite(ref), torch.isfinite(chk))
        finite = torch.isfinite(ref)
        if finite.any():
            max_diff = (ref[finite] - chk[finite]).abs().max().item()
            assert max_diff < 1e-6, f"agg={agg}, ext={ext is not None}: max_diff={max_diff}"


@pytest.mark.parametrize("device", TEST_DEVICES)
def test_cg05_2b_chunked_fp32_output_online_lse_agreement_and_auto_dispatch(device: torch.device) -> None:
    """Chunked FP32-output online LSE scorer matches FP32 ref with 0 block flips (Jaccard == 1.0, max_abs < 1e-5)
    on BOTH FP32 and real-scale BF16 inputs, and preserves tight BF16 attention fidelity."""
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        torch.manual_seed(202)
        bsz, seq_len = 1, 1024
        h_q, h_kv, d_h = 16, 4, 256
        r_block, n_sink, w_local = 4, 4, 64

        mod = LoopAttention(
            hidden_size=256,
            num_attention_heads=h_q,
            num_key_value_heads=h_kv,
            head_dim=d_h,
            r_block=r_block,
            n_sink=n_sink,
            w_local=w_local,
            exact_qk_agg="prob_max",
            exact_qk_chunk_q=256,
            exact_qk_chunk_k=512,  # forces 2-pass online LSE over 2 K-chunks
            exact_qk_chunk_threshold=500_000,  # 1024*1024 > 500K -> auto chunked
        ).to(device)

        # Real-scale logits (~10-20 nats, matching Qwen3.5-4B) in BF16 inputs
        q_bf16 = (torch.randn(bsz, h_q, seq_len, d_h, device=device, dtype=torch.float32) * 2.5).to(torch.bfloat16)
        k_bf16 = (torch.randn(bsz, h_kv, seq_len, d_h, device=device, dtype=torch.float32) * 2.5).to(torch.bfloat16)

        ref = mod._compute_exact_qk_block_scores(q_bf16, k_bf16, use_chunked=False)
        auto_chk = mod._compute_exact_qk_block_scores(q_bf16, k_bf16)  # auto-dispatched -> FP32-output chunked
        explicit_chk = mod._compute_exact_qk_block_scores_chunked(
            q_bf16, k_bf16, chunk_q=256, chunk_k=512, matmul_dtype=torch.float32
        )
        assert torch.equal(auto_chk, explicit_chk)

        diff = (ref - auto_chk).abs()
        assert diff.max().item() < 1e-5, f"Chunked FP32-output max_abs_diff too high: {diff.max().item()}"

        # Strict zero-flip Top-32 block selection agreement (Jaccard == 1.0)
        _, cand_mask = build_partition_masks(seq_len, r_block, n_sink, w_local, device=device)
        cand_exp = cand_mask[None, None, :, :].expand(bsz, h_kv, seq_len, -1)
        sel_ref = mod._select_topk_blocks(ref, cand_exp, budget_tokens=128)
        sel_chk = mod._select_topk_blocks(auto_chk, cand_exp, budget_tokens=128)
        tail_ref = sel_ref[:, :, -128:, :]
        tail_chk = sel_chk[:, :, -128:, :]
        inter = (tail_ref & tail_chk).sum(dim=-1).float()
        union = (tail_ref | tail_chk).sum(dim=-1).float().clamp(min=1.0)
        jaccard = (inter / union).mean().item()
        assert jaccard == 1.0, f"Expected exact Jaccard==1.0 (0 flips), got {jaccard:.6f}"

        # Attention fidelity on real-scale BF16 inputs: _masked_attention_with_lse must NOT round QK to BF16
        v_bf16 = torch.randn(bsz, h_kv, seq_len, d_h, device=device, dtype=torch.bfloat16)
        causal = torch.tril(torch.ones((seq_len, seq_len), device=device, dtype=torch.bool))[None, None]
        out_mod, _ = mod._masked_attention_with_lse(q_bf16[:, :, -128:, :], k_bf16, v_bf16, causal[:, :, -128:, :])
        qf = q_bf16[:, :, -128:, :].float().view(bsz, h_kv, 4, 128, d_h)
        kf = k_bf16.float().unsqueeze(2)
        vf = v_bf16.float().unsqueeze(2)
        lg = (torch.matmul(qf, kf.transpose(-2, -1)) * mod.scaling).masked_fill(~causal[:, :, -128:, :].unsqueeze(2), float("-inf"))
        out_ref = torch.matmul(torch.softmax(lg, dim=-1), vf).reshape(bsz, h_q, 128, d_h).transpose(1, 2)
        rel_l2 = (out_mod.float() - out_ref).norm().item() / out_ref.norm().clamp(min=1e-8).item()
        assert rel_l2 < 5e-3, f"BF16 _masked_attention_with_lse rel_l2={rel_l2:.4e} >= 5e-3 (possible BF16 logit rounding)"

        # Memory-safety test on CUDA at large N_q=512, N_k=16384 (full [1,4,4,512,16384] FP32 = 512 MiB; chunked << 250 MiB)
        if device.type == "cuda":
            q_big = torch.randn(1, h_q, 512, d_h, device=device, dtype=torch.bfloat16)
            k_big = torch.randn(1, h_kv, 16384, d_h, device=device, dtype=torch.bfloat16)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(device)
            mem_before = torch.cuda.memory_allocated(device)
            scores_big = mod._compute_exact_qk_block_scores(
                q_big, k_big, past_len=16384 - 512, use_chunked=True, chunk_q=256, chunk_k=2048
            )
            torch.cuda.synchronize()
            peak_delta_mb = (torch.cuda.max_memory_allocated(device) - mem_before) / (1024**2)
            assert scores_big.shape == (1, h_kv, 512, 16384 // r_block)
            assert torch.isfinite(scores_big).all()
            assert peak_delta_mb < 250.0, f"Chunked scorer peak delta {peak_delta_mb:.1f} MiB too large!"
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


@pytest.mark.parametrize("device", TEST_DEVICES)
def test_cg05_8_budget_guards_round_override_and_unknown_kwargs(device: torch.device) -> None:
    """Verify P1-b fixes: num_rounds=1 always returns B_total (never B_1), per-call round_budgets override,
    and TypeError on unknown forward kwargs."""
    torch.manual_seed(801)
    m = LoopAttention(
        hidden_size=64,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=16,
        mode="disjoint_loop_sparse",
        num_rounds=2,
        r_block=4,
        n_sink=4,
        w_local=16,
        B_total=64,
        B_1=32,
        B_2=32,
        bridge_rank=16,
        exact_qk_agg="prob_max",
        progressive_lse=True,
    ).to(device)

    # 1) When num_rounds=1, get_round_budget MUST return B_total=64, NEVER B_1=32!
    assert m.get_round_budget(0, num_rounds=1) == 64
    assert m.get_round_budget(0, num_rounds=2) == 32
    assert m.get_round_budget(1, num_rounds=2) == 32
    m_1r = LoopAttention(
        hidden_size=64,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=16,
        mode="one_shot_sparse",
        num_rounds=1,
        r_block=4,
        B_total=64,
        B_1=32,
        B_2=32,
    )
    assert m_1r.get_round_budget(0) == 64

    # 2) Explicit per-call `round_budgets` override (e.g. iso-T3 `(32, 16, 16)`) matches Step-0 one-shot Top-64
    u = torch.randn(1, 160, 64, device=device)
    m_os = LoopAttention(
        hidden_size=64,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=16,
        mode="one_shot_sparse",
        num_rounds=1,
        r_block=4,
        n_sink=4,
        w_local=16,
        B_total=64,
        bridge_rank=16,
        exact_qk_agg="prob_max",
        progressive_lse=True,
    ).to(device)
    m_os.load_state_dict(m.state_dict())
    with torch.no_grad():
        out_os, _ = m_os(u)
        out_iso_t3, _ = m(u, num_rounds=3, round_budgets=(32, 16, 16))
    assert (out_iso_t3 - out_os).abs().max().item() < 1e-5

    # 3) Misuse/misspelled LoopAttention kwargs MUST raise TypeError instead of being silently swallowed
    with pytest.raises(TypeError, match="disallowed/misspelled keyword argument"):
        m(u, q_positions=torch.arange(160, device=device))
    with pytest.raises(TypeError, match="disallowed/misspelled keyword argument"):
        m(u, budgets=(32, 16, 16))
    with pytest.raises(TypeError, match="disallowed/misspelled keyword argument"):
        m(u, B_total=32)
    # Standard HF DecoderLayer passthrough kwargs (including output_hidden_states) MUST remain accepted
    with torch.no_grad():
        out_hf, _ = m(
            u,
            position_ids=torch.arange(160, device=device).unsqueeze(0),
            use_cache=False,
            output_hidden_states=True,
            output_attentions=False,
        )
    assert torch.isfinite(out_hf).all()


# ---------------------------------------------------------------------------
# 3. Pure Progressive LSE (gamma_h == 0) & Step-0 uneven split identity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", TEST_DEVICES)
def test_cg05_3_pure_progressive_lse_no_gamma_and_uneven_splits(device: torch.device) -> None:
    """Verify gamma_h is NOT registered, Step-0 identity holds across uneven T=2/3/4 splits, and progressive vs flat bias."""
    prev_tf32_mm = torch.backends.cuda.matmul.allow_tf32
    prev_tf32_cudnn = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        torch.manual_seed(301)
        bsz, seq_len = 1, 512
        d_model, h_q, h_kv, d_h = 128, 8, 2, 32
        r_block, n_sink, w_local = 4, 4, 32

        base_kwargs = dict(
            hidden_size=d_model,
            num_attention_heads=h_q,
            num_key_value_heads=h_kv,
            head_dim=d_h,
            r_block=r_block,
            n_sink=n_sink,
            w_local=w_local,
            bridge_rank=32,
            router_type="exact_qk",
            exact_qk_agg="prob_max",
            progressive_lse=True,
        )

        m_os = LoopAttention(mode="one_shot_sparse", num_rounds=1, B_total=256, **base_kwargs).to(device)
        assert not hasattr(m_os, "gamma_h")
        assert all("gamma" not in n for n, _ in m_os.named_parameters())

        u_0 = torch.randn(bsz, seq_len, d_model, device=device, dtype=torch.float32)
        pos_emb = _make_rotary_cos_sin(bsz, seq_len, 16, device, torch.float32)

        with torch.no_grad():
            out_os, _ = m_os(u_0, position_embeddings=pos_emb)
        ref_scale = out_os.abs().max().item()

        split_outs: list[torch.Tensor] = []
        for rounds, budgets in [
            (2, (128, 128)),
            (3, (128, 64, 64)),
            (3, (64, 128, 64)),
            (4, (64, 64, 64, 64)),
        ]:
            m_prog = LoopAttention(
                mode="disjoint_loop_sparse",
                num_rounds=rounds,
                B_total=256,
                round_budgets=budgets,
                **base_kwargs,
            ).to(device)
            assert not hasattr(m_prog, "gamma_h")
            assert all("gamma" not in n for n, _ in m_prog.named_parameters())
            m_prog.load_state_dict(m_os.state_dict())

            with torch.no_grad():
                out_prog, _ = m_prog(u_0, position_embeddings=pos_emb)
            rel_err = (out_prog - out_os).abs().max().item() / max(ref_scale, 1e-8)
            assert rel_err < 1e-5, f"Step-0 uneven split T={rounds} {budgets} rel_err={rel_err:.3e} >= 1e-5"
            split_outs.append(out_prog)

        # Pairwise split invariance across T=2 (128,128), T=3 (128,64,64), T=4 (64x4)
        for i in range(1, len(split_outs)):
            pair_rel = (split_outs[i] - split_outs[0]).abs().max().item() / max(ref_scale, 1e-8)
            assert pair_rel < 1e-5, f"Split invariance rel_err={pair_rel:.3e} >= 1e-5"

        # Verify progressive_lse=True uses (t-1)*b_h vs Flat-LSE (progressive_lse=False) using 1*b_h at T=3
        m_prog_t3 = LoopAttention(
            mode="disjoint_loop_sparse",
            num_rounds=3,
            B_total=256,
            round_budgets=(128, 64, 64),
            **base_kwargs,
        ).to(device)
        m_flat_t3 = LoopAttention(
            mode="disjoint_loop_sparse",
            num_rounds=3,
            B_total=256,
            round_budgets=(128, 64, 64),
            **{**base_kwargs, "progressive_lse": False},
        ).to(device)
        m_prog_t3.load_state_dict(m_os.state_dict())
        m_flat_t3.load_state_dict(m_os.state_dict())
        with torch.no_grad():
            m_prog_t3.merge_bias.fill_(1.5)
            m_flat_t3.merge_bias.fill_(1.5)
            out_prog_b, _ = m_prog_t3(u_0, position_embeddings=pos_emb)
            out_flat_b, _ = m_flat_t3(u_0, position_embeddings=pos_emb)
        assert (out_prog_b - out_flat_b).abs().max().item() > 1e-3

        # Direct unit check of _lse_merge formula: tilde_lse_t = lse_t + (t-1)*b_h
        o1 = torch.randn(1, 4, h_q, d_h, device=device)
        a3 = torch.randn(1, 4, h_q, d_h, device=device)
        lse1 = torch.randn(1, 4, h_q, device=device)
        lse3 = torch.randn(1, 4, h_q, device=device)
        has_st = torch.ones(1, 4, h_q, device=device, dtype=torch.bool)
        o_m, lse_m = m_prog_t3._lse_merge(o1, lse1, a3, lse3, has_st, r_idx=2)
        expected_bias = 2.0 * m_prog_t3.merge_bias.view(1, 1, h_q)
        expected_w = torch.sigmoid(lse1 - (lse3 + expected_bias)).unsqueeze(-1)
        expected_o = expected_w * o1 + (1.0 - expected_w) * a3
        expected_lse = torch.logaddexp(lse1, lse3 + expected_bias)
        assert (o_m - expected_o).abs().max().item() < 1e-6
        assert (lse_m - expected_lse).abs().max().item() < 1e-6

        # Verify clamp_merge_bias helper
        with torch.no_grad():
            m_prog_t3.merge_bias[0] = 15.0
            m_prog_t3.merge_bias[1] = -12.0
        m_prog_t3.clamp_merge_bias(-8.0, 8.0)
        assert m_prog_t3.merge_bias[0].item() == 8.0
        assert m_prog_t3.merge_bias[1].item() == -8.0

        # Step-0 non-zero gradient check
        m_prog_t3.load_state_dict(m_os.state_dict())
        m_prog_t3.zero_grad(set_to_none=True)
        out_g, _ = m_prog_t3(u_0, position_embeddings=pos_emb)
        out_g.pow(2).mean().backward()
        _assert_all_grads_finite(m_prog_t3)
        assert m_prog_t3.merge_bias.grad is not None and m_prog_t3.merge_bias.grad.norm().item() > 0.0
        assert m_prog_t3.bridge_Bq is not None and m_prog_t3.bridge_Bq.weight.grad is not None
        assert m_prog_t3.bridge_Bq.weight.grad.norm().item() > 0.0
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32_mm
        torch.backends.cudnn.allow_tf32 = prev_tf32_cudnn


# ---------------------------------------------------------------------------
# 4. True parameter-saving M5_headonly & exact Qwen3.5-4B param counts
# ---------------------------------------------------------------------------


def _count_loop_added_params(m: LoopAttention) -> int:
    backbone_prefixes = ("q_proj.", "k_proj.", "v_proj.", "o_proj.", "q_norm.", "k_norm.")
    return sum(
        p.numel()
        for n, p in m.named_parameters()
        if not n.startswith(backbone_prefixes) and not n.startswith("indexer.")
    )


def test_cg05_4_m5_headonly_exact_param_counts_and_equivalence() -> None:
    """Verify exact Qwen3.5-4B per-layer and 8-layer added parameter counts for M4, M5, Folded-R, and BlockIndexer."""
    qwen_dims = dict(
        hidden_size=2560,
        num_attention_heads=16,
        num_key_value_heads=4,
        head_dim=256,
        bridge_rank=128,
        progressive_lse=True,
    )

    with torch.device("meta"):
        m4 = LoopAttention(ablation="none", folded_r=False, **qwen_dims)
        m5 = LoopAttention(ablation="head_only", folded_r=False, **qwen_dims)
        m_folded = LoopAttention(ablation="none", folded_r=True, **qwen_dims)
        m_idx = LoopAttention(
            ablation="none",
            folded_r=False,
            router_type="indexer",
            indexer_heads=8,
            indexer_head_dim=128,
            **qwen_dims,
        )

    assert m4.bridge_A.weight.shape == (128, 6656)
    assert m5.bridge_A.weight.shape == (128, 4096)
    assert m_folded.bridge_A.weight.shape == (128, 6656)
    assert m_folded.bridge_P is not None and m_folded.bridge_P.weight.shape == (2560, 128)

    m4_per_layer = _count_loop_added_params(m4)
    m5_per_layer = _count_loop_added_params(m5)
    folded_per_layer = _count_loop_added_params(m_folded)
    assert m_idx.indexer is not None
    indexer_per_layer = sum(p.numel() for p in m_idx.indexer.parameters())

    assert m4_per_layer == 1_376_288
    assert m4_per_layer * 8 == 11_010_304
    assert m5_per_layer == 1_048_608
    assert m5_per_layer * 8 == 8_388_864
    assert folded_per_layer == 1_179_680
    assert folded_per_layer * 8 == 9_437_440
    assert indexer_per_layer == 3_080_194
    assert indexer_per_layer * 8 == 24_641_552

    # Functional equivalence: M5 matches M4 with zeroed u_0 columns in bridge_A
    dev = TEST_DEVICES[-1]
    torch.manual_seed(401)
    small_dims = dict(
        hidden_size=96,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=16,
        bridge_rank=24,
        r_block=4,
        n_sink=4,
        w_local=16,
        B_total=32,
        B_1=16,
        B_2=16,
        exact_qk_agg="prob_max",
        progressive_lse=True,
    )
    sm4 = LoopAttention(ablation="none", **small_dims).to(dev)
    sm5 = LoopAttention(ablation="head_only", **small_dims).to(dev)
    assert sm5.bridge_A.weight.shape == (24, 8 * 16)
    with torch.no_grad():
        assert sm4.bridge_Bq is not None and sm5.bridge_Bq is not None
        sm4.bridge_Bq.weight.normal_(0.0, 0.2)
        sm4.merge_bias.fill_(0.4)
        sm4.bridge_A.weight[:, 8 * 16 :].zero_()
        sd = dict(sm4.state_dict())
        sd["bridge_A.weight"] = sm4.bridge_A.weight[:, : 8 * 16].clone()
        sm5.load_state_dict(sd)

    u = torch.randn(2, 128, 96, device=dev)
    pos = _make_rotary_cos_sin(2, 128, 8, dev, torch.float32)
    out4, _ = sm4(u, position_embeddings=pos)
    out5, _ = sm5(u, position_embeddings=pos)
    assert (out4 - out5).abs().max().item() < 1e-6

    # Verify backward and patch_qwen35_layer repatching across M4 <-> M5
    out5.pow(2).mean().backward()
    _assert_all_grads_finite(sm5)
    assert sm5.bridge_A.weight.grad is not None and sm5.bridge_A.weight.grad.norm().item() > 0.0

    repatched_m5 = patch_qwen35_layer(sm4, ablation="head_only")
    assert repatched_m5.bridge_A.weight.shape == (24, 8 * 16)


# ---------------------------------------------------------------------------
# 5. Efficient keep_mask suffix-only multi-round execution
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", TEST_DEVICES)
@pytest.mark.parametrize("mode,router_type", [("disjoint_loop_sparse", "exact_qk"), ("disjoint_loop_sparse", "indexer"), ("dense", "exact_qk")])
def test_cg05_5_keep_mask_suffix_only_execution(
    device: torch.device,
    mode: str,
    router_type: str,
) -> None:
    """Verify multi-round loop executes ONLY on keep_mask==True columns and matches full/one-shot reference."""
    torch.manual_seed(501)
    bsz, seq_len = 3, 192
    d_model, h_q, h_kv, d_h = 96, 8, 2, 16
    r_block, n_sink, w_local = 4, 4, 16

    common = dict(
        hidden_size=d_model,
        num_attention_heads=h_q,
        num_key_value_heads=h_kv,
        head_dim=d_h,
        r_block=r_block,
        n_sink=n_sink,
        w_local=w_local,
        B_total=32,
        B_1=16,
        B_2=16,
        bridge_rank=24,
        router_type=router_type,
        exact_qk_agg="prob_max",
        progressive_lse=True,
        indexer_heads=4,
        indexer_head_dim=16,
    )
    m_loop = LoopAttention(mode=mode, num_rounds=3, round_budgets=(16, 8, 8), **common).to(device)  # type: ignore[arg-type]
    ref_single_mode = "dense" if mode == "dense" else "one_shot_sparse"
    m_single = LoopAttention(mode=ref_single_mode, num_rounds=1, **common).to(device)  # type: ignore[arg-type]

    with torch.no_grad():
        assert m_loop.bridge_Bq is not None
        m_loop.bridge_Bq.weight.normal_(0.0, 0.25)
        m_loop.merge_bias.fill_(0.6)
        if m_loop.indexer is not None:
            m_loop.indexer.bridge_BI.weight.normal_(0.0, 0.2)
            m_loop.indexer.tau_ge2.fill_(1.3)
    m_single.load_state_dict(m_loop.state_dict())

    u_0 = torch.randn(bsz, seq_len, d_model, device=device, dtype=torch.float32)
    pos_emb = _make_rotary_cos_sin(bsz, seq_len, 8, device, torch.float32)

    with torch.no_grad():
        out_single_ref, _ = m_single(u_0, position_embeddings=pos_emb)
        out_loop_ref, _ = m_loop(u_0, position_embeddings=pos_emb)

    # Spy on _compute_bridge_latent and _update_query sequence lengths
    bridge_lens: list[int] = []
    update_lens: list[int] = []
    orig_bridge = m_loop._compute_bridge_latent
    orig_update = m_loop._update_query

    def _spy_bridge(o_acc: torch.Tensor, u_in: torch.Tensor) -> torch.Tensor:
        bridge_lens.append(o_acc.shape[1])
        return orig_bridge(o_acc, u_in)

    def _spy_update(q1: torch.Tensor, rms: torch.Tensor, c: torch.Tensor, r_idx: int, cos, sin) -> torch.Tensor:
        update_lens.append(c.shape[1])
        return orig_update(q1, rms, c, r_idx, cos, sin)

    m_loop._compute_bridge_latent = _spy_bridge  # type: ignore[method-assign]
    m_loop._update_query = _spy_update  # type: ignore[method-assign]

    # Case A: All-False keep_mask -> 0 loop calls, exact match to single-round
    km_false = torch.zeros((bsz, seq_len), device=device, dtype=torch.bool)
    bridge_lens.clear()
    update_lens.clear()
    with torch.no_grad():
        out_false, _ = m_loop(u_0, position_embeddings=pos_emb, keep_mask=km_false)
    assert bridge_lens == [] and update_lens == []
    assert (out_false - out_single_ref).abs().max().item() < 1e-6

    # Case B: All-True keep_mask -> exact match to full loop
    km_true = torch.ones((bsz, seq_len), device=device, dtype=torch.bool)
    bridge_lens.clear()
    update_lens.clear()
    with torch.no_grad():
        out_true, _ = m_loop(u_0, position_embeddings=pos_emb, keep_mask=km_true)
    assert bridge_lens == [seq_len, seq_len] and update_lens == [seq_len, seq_len]
    assert (out_true - out_loop_ref).abs().max().item() < 1e-6

    # Case C: Uniform contiguous suffix mask (last 48 positions) -> loop runs ONLY on 48 positions
    km_suffix = torch.zeros((bsz, seq_len), device=device, dtype=torch.bool)
    km_suffix[:, 144:] = True
    bridge_lens.clear()
    update_lens.clear()
    with torch.no_grad():
        out_suffix, _ = m_loop(u_0, position_embeddings=pos_emb, keep_mask=km_suffix)
    assert bridge_lens == [48, 48] and update_lens == [48, 48]
    assert (out_suffix[~km_suffix] - out_single_ref[~km_suffix]).abs().max().item() < 1e-6
    assert (out_suffix[km_suffix] - out_loop_ref[km_suffix]).abs().max().item() < 1e-6
    assert (out_suffix[km_suffix] - out_single_ref[km_suffix]).abs().max().item() > 1e-3

    # Case D: Heterogeneous per-batch keep_mask (mimicking per-branch s_k in prefix forking)
    km_het = torch.zeros((bsz, seq_len), device=device, dtype=torch.bool)
    km_het[0, 128:] = True
    km_het[1, 144:] = True
    km_het[2, 160:] = True
    bridge_lens.clear()
    update_lens.clear()
    m_loop.zero_grad(set_to_none=True)
    out_het, _ = m_loop(u_0, position_embeddings=pos_emb, keep_mask=km_het)
    assert bridge_lens == [64, 64] and update_lens == [64, 64]
    assert (out_het[~km_het] - out_single_ref[~km_het]).abs().max().item() < 1e-6
    assert (out_het[km_het] - out_loop_ref[km_het]).abs().max().item() < 1e-6
    out_het.pow(2).mean().backward()
    _assert_all_grads_finite(m_loop)
    assert m_loop.bridge_Bq is not None and m_loop.bridge_Bq.weight.grad is not None
    assert m_loop.bridge_Bq.weight.grad.norm().item() > 0.0


# ---------------------------------------------------------------------------
# 6. BlockIndexer upgrades (unit_rms_norm, tau_1/tau_ge2, enable_indexer_grad, past_len > 0)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", TEST_DEVICES)
def test_cg05_6a_block_indexer_rms_norm_and_dual_temperatures(device: torch.device) -> None:
    """Verify query unit_rms_norm invariance before Partial MRoPE and positive dual temperatures (tau_1, tau_ge2)."""
    torch.manual_seed(601)
    bsz, seq_len = 2, 64
    d_model, h_q, h_kv, d_h = 96, 8, 2, 16

    m = LoopAttention(
        hidden_size=d_model,
        num_attention_heads=h_q,
        num_key_value_heads=h_kv,
        head_dim=d_h,
        r_block=4,
        n_sink=4,
        w_local=16,
        B_total=16,
        B_1=8,
        B_2=8,
        bridge_rank=24,
        router_type="indexer",
        indexer_heads=4,
        indexer_head_dim=32,
    ).to(device)
    assert m.indexer is not None
    idx = m.indexer

    # Check exact initial temperatures & param count
    assert idx.tau_1.shape == () and idx.tau_ge2.shape == ()
    assert idx.tau_1.item() == 1.0 and idx.tau_ge2.item() == 1.0
    tau_names = [n for n, _ in idx.named_parameters() if "tau" in n]
    assert sorted(tau_names) == ["tau_1", "tau_ge2"]

    u_0 = torch.randn(bsz, seq_len, d_model, device=device)
    pos = _make_rotary_cos_sin(bsz, seq_len, 16, device, torch.float32)
    c = torch.randn(bsz, seq_len, 24, device=device)
    with torch.no_grad():
        idx.bridge_BI.weight.normal_(0.0, 0.3)

    q1 = idx.compute_q1_tilde(u_0)
    k_blks = idx.compute_k_blocks(u_0, pos)

    # 1) Query unit_rms_norm scale invariance on Round 1 and Round t >= 2
    s1_a = idx.score(q1, k_blks, c_sg=None, position_embeddings=pos, round_idx=0)
    s1_b = idx.score(7.0 * q1, k_blks, c_sg=None, position_embeddings=pos, round_idx=0)
    assert (s1_a - s1_b).abs().max().item() < 1e-4, "Round-1 query unit_rms_norm failed scale invariance"

    s2_a = idx.score(q1, k_blks, c_sg=c, position_embeddings=pos, round_idx=1)
    s2_b = idx.score(7.0 * q1, k_blks, c_sg=c, position_embeddings=pos, round_idx=1)
    assert (s2_a - s2_b).abs().max().item() < 1e-4, "Round-2 query unit_rms_norm failed scale invariance"

    # 2) Dual temperatures: tau_1 applies ONLY to round 0; tau_ge2 applies identically to rounds 1, 2, 3 (T=2,3,4)
    with torch.no_grad():
        idx.tau_1.fill_(2.5)
        idx.tau_ge2.fill_(0.4)
    s1_scaled = idx.score(q1, k_blks, c_sg=None, position_embeddings=pos, round_idx=0)
    assert (s1_scaled - 2.5 * s1_a).abs().max().item() < 1e-5

    for r_idx in (1, 2, 3):  # T=2, T=3, T=4 zero-shot extrapolation all share tau_ge2
        sr = idx.score(q1, k_blks, c_sg=c, position_embeddings=pos, round_idx=r_idx)
        assert (sr - 0.4 * s2_a).abs().max().item() < 1e-5

    # 3) Positive floor even if optimizer pushes raw tau negative
    with torch.no_grad():
        idx.tau_1.fill_(-3.0)
        idx.tau_ge2.fill_(-0.5)
    assert idx.get_temperature(0).item() > 0.0
    assert idx.get_temperature(1).item() > 0.0
    assert idx.get_temperature(3).item() > 0.0


@pytest.mark.parametrize("device", TEST_DEVICES)
def test_cg05_6b_enable_indexer_grad_isolation(device: torch.device) -> None:
    """Verify `enable_indexer_grad` toggles autograd into BlockIndexer while isolating backbone `u_0` and `bridge_A`."""
    torch.manual_seed(602)
    bsz, seq_len = 2, 96
    d_model, h_q, h_kv, d_h = 96, 8, 2, 16

    base_kw = dict(
        hidden_size=d_model,
        num_attention_heads=h_q,
        num_key_value_heads=h_kv,
        head_dim=d_h,
        mode="disjoint_loop_sparse",
        num_rounds=3,
        r_block=4,
        n_sink=4,
        w_local=16,
        B_total=24,
        round_budgets=(8, 8, 8),
        bridge_rank=24,
        router_type="indexer",
        indexer_heads=4,
        indexer_head_dim=16,
    )
    pos = _make_rotary_cos_sin(bsz, seq_len, 8, device, torch.float32)

    # 1) enable_indexer_grad=False -> scores do NOT require grad
    m_nograd = LoopAttention(enable_indexer_grad=False, **base_kw).to(device)
    u_ng = torch.randn(bsz, seq_len, d_model, device=device, requires_grad=True)
    _, aux_ng = m_nograd(u_ng, position_embeddings=pos, return_indexer_scores=True)
    assert aux_ng is not None and len(aux_ng["indexer_scores"]) == 3
    assert all(not s.requires_grad for s in aux_ng["indexer_scores"])

    # 2) enable_indexer_grad=True -> indexer loss updates ALL 5 indexer params, ZERO grad on u_0 and bridge_A!
    m_grad = LoopAttention(enable_indexer_grad=True, **base_kw).to(device)
    assert m_grad.indexer is not None
    u_g = torch.randn(bsz, seq_len, d_model, device=device, requires_grad=True)
    m_grad.zero_grad(set_to_none=True)
    out_g, aux_g = m_grad(u_g, position_embeddings=pos, return_indexer_scores=True)
    assert aux_g is not None and len(aux_g["indexer_scores"]) == 3
    assert all(s.requires_grad for s in aux_g["indexer_scores"])

    idx_loss = sum(s.pow(2).mean() for s in aux_g["indexer_scores"])
    idx_loss.backward()
    _assert_all_grads_finite(m_grad)

    assert m_grad.indexer.q_proj.weight.grad is not None and m_grad.indexer.q_proj.weight.grad.norm().item() > 0.0
    assert m_grad.indexer.k_proj.weight.grad is not None and m_grad.indexer.k_proj.weight.grad.norm().item() > 0.0
    assert m_grad.indexer.bridge_BI.weight.grad is not None and m_grad.indexer.bridge_BI.weight.grad.norm().item() > 0.0
    assert m_grad.indexer.tau_1.grad is not None and m_grad.indexer.tau_1.grad.abs().item() > 0.0
    assert m_grad.indexer.tau_ge2.grad is not None and m_grad.indexer.tau_ge2.grad.abs().item() > 0.0
    # Strict gradient isolation: u_0 and bridge_A receive ZERO gradient from indexer loss
    assert u_g.grad is None or u_g.grad.abs().max().item() == 0.0
    assert m_grad.bridge_A.weight.grad is None or m_grad.bridge_A.weight.grad.abs().max().item() == 0.0

    # 3) Stage 3 single-backward combined loss `(CE + KL).backward()` works cleanly
    u_s3 = torch.randn(bsz, seq_len, d_model, device=device, requires_grad=True)
    m_grad.zero_grad(set_to_none=True)
    out_s3, aux_s3 = m_grad(u_s3, position_embeddings=pos, return_indexer_scores=True)
    assert aux_s3 is not None
    total_loss = out_s3.pow(2).mean() + sum(s.pow(2).mean() for s in aux_s3["indexer_scores"])
    total_loss.backward()
    _assert_all_grads_finite(m_grad)
    assert m_grad.bridge_Bq is not None and m_grad.bridge_Bq.weight.grad is not None
    assert m_grad.bridge_Bq.weight.grad.norm().item() > 0.0
    assert m_grad.indexer.bridge_BI.weight.grad is not None
    assert m_grad.indexer.bridge_BI.weight.grad.norm().item() > 0.0


@pytest.mark.parametrize("device", TEST_DEVICES)
def test_cg05_6c_indexer_past_len_prefix_fork_and_incremental_cache(device: torch.device) -> None:
    """Verify `router_type='indexer'` with `past_len > 0` via both functional `prefix_kv` and stateful `DynamicCache`."""
    torch.manual_seed(603)
    d_model, h_q, h_kv, d_h = 96, 8, 2, 16
    r_block, n_sink, w_local = 4, 4, 16

    m = LoopAttention(
        hidden_size=d_model,
        num_attention_heads=h_q,
        num_key_value_heads=h_kv,
        head_dim=d_h,
        mode="disjoint_loop_sparse",
        num_rounds=2,
        r_block=r_block,
        n_sink=n_sink,
        w_local=w_local,
        B_total=24,
        B_1=12,
        B_2=12,
        bridge_rank=24,
        router_type="indexer",
        indexer_heads=4,
        indexer_head_dim=16,
        enable_indexer_grad=True,
        progressive_lse=True,
    ).to(device)
    with torch.no_grad():
        assert m.bridge_Bq is not None and m.indexer is not None
        m.bridge_Bq.weight.normal_(0.0, 0.2)
        m.indexer.bridge_BI.weight.normal_(0.0, 0.2)
        m.merge_bias.fill_(0.3)

    # Path A: Functional 64-aligned prefix forking (K=3 branches sharing 1 prefix, heterogeneous keep_mask)
    s_fork = 64
    m_len = 64
    k_branches = 3
    total_len = s_fork + m_len

    u_pre = torch.randn(1, s_fork, d_model, device=device, requires_grad=True)
    u_br = torch.randn(k_branches, m_len, d_model, device=device, requires_grad=True)
    cos_all, sin_all = _make_rotary_cos_sin(1, total_len, 8, device, torch.float32)

    km_pre = torch.zeros((1, s_fork), device=device, dtype=torch.bool)
    km_br = torch.zeros((k_branches, m_len), device=device, dtype=torch.bool)
    km_br[0, 12:] = True
    km_br[1, 20:] = True
    km_br[2, 28:] = True

    out_pre, pre_state = m(
        u_pre,
        position_embeddings=(cos_all[:, :s_fork], sin_all[:, :s_fork]),
        keep_mask=km_pre,
        return_prefix_state=True,
    )
    assert pre_state is not None and pre_state["k_blocks_I"] is not None
    assert pre_state["k_blocks_I"].shape == (1, s_fork // r_block, 16)

    out_br, br_aux = m(
        u_br,
        position_embeddings=(cos_all[:, s_fork:], sin_all[:, s_fork:]),
        keep_mask=km_br,
        prefix_kv=pre_state["kv"],
        prefix_k_blocks_I=pre_state["k_blocks_I"],
        return_indexer_scores=True,
    )
    assert br_aux is not None and len(br_aux["indexer_scores"]) == 2

    # Compare each branch independently against full-sequence [prefix; branch_k]
    with torch.no_grad():
        for k_idx in range(k_branches):
            u_full_k = torch.cat((u_pre.detach(), u_br[k_idx : k_idx + 1].detach()), dim=1)
            km_full_k = torch.cat((km_pre, km_br[k_idx : k_idx + 1]), dim=1)
            out_full_k, _ = m(u_full_k, position_embeddings=(cos_all, sin_all), keep_mask=km_full_k)
            assert (out_pre.detach() - out_full_k[:, :s_fork]).abs().max().item() < 1e-5
            assert (out_br[k_idx : k_idx + 1].detach() - out_full_k[:, s_fork:]).abs().max().item() < 1e-5

    # Verify differentiable gradient flow from branch loss to prefix u_pre (via k_pre, v_pre) AND indexer.k_proj
    m.zero_grad(set_to_none=True)
    loss_br = out_br.pow(2).mean() + sum(s.pow(2).mean() for s in br_aux["indexer_scores"])
    loss_br.backward()
    _assert_all_grads_finite(m)
    assert u_pre.grad is not None and u_pre.grad.norm().item() > 0.0
    assert m.k_proj.weight.grad is not None and m.k_proj.weight.grad.norm().item() > 0.0
    assert m.v_proj.weight.grad is not None and m.v_proj.weight.grad.norm().item() > 0.0
    assert m.indexer.k_proj.weight.grad is not None and m.indexer.k_proj.weight.grad.norm().item() > 0.0

    # Path B: Stateful DynamicCache prefill (non-multiple of r_block = 65) + 6 incremental decode steps (66..71)
    prefill_len = 65
    dec_steps = 6
    seq_dec = prefill_len + dec_steps
    u_seq = torch.randn(2, seq_dec, d_model, device=device)
    cos_d, sin_d = _make_rotary_cos_sin(2, seq_dec, 8, device, torch.float32)

    m.enable_indexer_grad = False
    with torch.no_grad():
        out_full_dec, _ = m(u_seq, position_embeddings=(cos_d, sin_d))
        k_blks_full_ref = m.indexer.compute_k_blocks(u_seq, (cos_d, sin_d))

        cache = DynamicCache()
        out_pf, _ = m(
            u_seq[:, :prefill_len],
            position_embeddings=(cos_d[:, :prefill_len], sin_d[:, :prefill_len]),
            past_key_values=cache,
        )
        assert (out_pf - out_full_dec[:, :prefill_len]).abs().max().item() < 1e-5

        for step in range(dec_steps):
            pos = prefill_len + step
            out_step, st_step = m(
                u_seq[:, pos : pos + 1],
                position_embeddings=(cos_d[:, pos : pos + 1], sin_d[:, pos : pos + 1]),
                past_key_values=cache,
                return_prefix_state=True,
            )
            assert (out_step - out_full_dec[:, pos : pos + 1]).abs().max().item() < 1e-5
            if step == dec_steps - 1:
                assert st_step is not None and st_step["k_blocks_I"] is not None
                assert (st_step["k_blocks_I"] - k_blks_full_ref).abs().max().item() < 1e-6


# ---------------------------------------------------------------------------
# 7. int32 block index safety (>= 65535 blocks / >= 256K)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", TEST_DEVICES)
def test_cg05_7_int32_block_index_safety(device: torch.device) -> None:
    """Verify mandatory `torch.int32` block selection indices at >= 65535 blocks / >= 256K with zero uint16 wraparound."""
    # Dtype selection boundary checks
    assert select_block_index_dtype(32_768, seq_len_k=131_072) == torch.uint16
    assert select_block_index_dtype(UINT16_MAX_BLOCK_COUNT - 1, seq_len_k=262_136) == torch.uint16
    assert select_block_index_dtype(UINT16_MAX_BLOCK_COUNT) == torch.int32
    assert select_block_index_dtype(65_536, seq_len_k=INT32_MIN_SEQ_LEN_K) == torch.int32
    assert select_block_index_dtype(70_000, seq_len_k=280_000) == torch.int32
    assert select_block_index_dtype(1000, seq_len_k=INT32_MIN_SEQ_LEN_K) == torch.int32

    # End-to-end Top-K selection at num_blocks = 66,000 (N_k = 264,000 > 256K)
    num_blocks = 66_000
    seq_len_k = num_blocks * 4  # 264,000 tokens
    bsz, h_kv, n_q = 1, 2, 3

    mod = LoopAttention(
        hidden_size=32,
        num_attention_heads=4,
        num_key_value_heads=h_kv,
        head_dim=8,
        r_block=4,
        B_total=16,
    ).to(device)

    scores = torch.full((bsz, h_kv, n_q, num_blocks), -10.0, device=device, dtype=torch.float32)
    avail = torch.ones((bsz, h_kv, n_q, num_blocks), device=device, dtype=torch.bool)
    # Query 0: high scores strictly above uint16 wraparound boundary (65535, 65536, 65999) + block 10
    scores[:, :, 0, 65_999] = 10.0
    scores[:, :, 0, 65_536] = 9.0
    scores[:, :, 0, 65_535] = 8.0
    scores[:, :, 0, 10] = 7.0
    # Query 1: fewer available blocks than budget (only blocks 0 and 65_800 available, budget=4 blocks)
    avail[:, :, 1, :] = False
    avail[:, :, 1, 0] = True
    avail[:, :, 1, 65_800] = True
    scores[:, :, 1, 65_800] = 5.0
    scores[:, :, 1, 0] = 4.0
    # Query 2: zero available blocks
    avail[:, :, 2, :] = False

    for compact in (False, True):
        top_idx, valid = mod._select_topk_block_indices(
            scores,
            avail,
            budget_tokens=16,  # 4 blocks
            seq_len_k=seq_len_k,
            compact_cache_dtype=compact,
        )
        assert top_idx.dtype == torch.int32, f"Expected int32 at num_blocks={num_blocks}, got {top_idx.dtype}"
        assert top_idx[0, 0, 0].tolist() == [65_999, 65_536, 65_535, 10]
        assert valid[0, 0, 0].tolist() == [True, True, True, True]

        # Query 1: 2 valid entries [65_800, 0] and 2 invalid sentinels [-1, -1]
        assert top_idx[0, 0, 1].tolist() == [65_800, 0, -1, -1]
        assert valid[0, 0, 1].tolist() == [True, True, False, False]

        # Query 2: all invalid sentinels [-1, -1, -1, -1]
        assert top_idx[0, 0, 2].tolist() == [-1, -1, -1, -1]
        assert not valid[0, 0, 2].any()

        # Reconstruct mask: verify block 0 is NOT overwritten by invalid sentinels and >=65535 did NOT wrap to 0!
        reconstructed = block_indices_to_mask(top_idx, valid, num_blocks=num_blocks)
        assert reconstructed[0, 0, 0, 65_999].item() is True
        assert reconstructed[0, 0, 0, 65_536].item() is True
        assert reconstructed[0, 0, 0, 65_535].item() is True
        assert reconstructed[0, 0, 0, 10].item() is True
        assert reconstructed[0, 0, 0, 0].item() is False  # 65536 did NOT wrap around to 0!
        assert reconstructed[0, 0, 1, 0].item() is True  # invalid -1 sentinel did NOT overwrite block 0!
        assert reconstructed[0, 0, 1, 65_800].item() is True
        assert reconstructed[0, 0, 1].sum().item() == 2
        assert reconstructed[0, 0, 2].sum().item() == 0

    # Verify compact uint16 works safely below boundary (N_k = 128K -> 32,768 blocks)
    idx_128k = torch.tensor([[0, 100, 32_767, 5]], device=device, dtype=torch.int64)
    val_128k = torch.tensor([[True, True, True, False]], device=device, dtype=torch.bool)
    packed_u16 = pack_block_indices(idx_128k, num_blocks=32_768, seq_len_k=131_072, valid_mask=val_128k)
    assert packed_u16.dtype == torch.uint16
    assert packed_u16.tolist() == [[0, 100, 32_767, UINT16_MAX_BLOCK_COUNT]]
    mask_u16 = block_indices_to_mask(packed_u16, val_128k, num_blocks=32_768)
    assert mask_u16[0, 0].item() and mask_u16[0, 100].item() and mask_u16[0, 32_767].item()
    assert not mask_u16[0, 5].item()
    assert mask_u16.sum().item() == 3

    # Verify overflow guard catches out-of-range block indices
    with pytest.raises(OverflowError):
        pack_block_indices(torch.tensor([65_535], device=device), num_blocks=65_534)
