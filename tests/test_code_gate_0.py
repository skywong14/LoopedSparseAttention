"""Code Gate 0 unit tests for LoopAttention v1.2 and Qwen3.5 surgery."""
from __future__ import annotations

import copy
import math
import sys
from pathlib import Path

import pytest
import torch
from transformers import AutoConfig, DynamicCache, Qwen3_5ForCausalLM

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.models import (
    LoopAttention,
    LoopAttentionConfig,
    build_candidate_block_mask,
    build_fixed_token_mask,
    build_partition_masks,
    get_loop_attention_layers,
    patch_qwen35_layer,
    patch_qwen35_model,
)


def _get_device() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required for Code Gate 0 GPU tests")
    return torch.device("cuda:0")


def _make_rotary_cos_sin(
    batch_size: int,
    seq_len: int,
    rotary_dim: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (
        10000.0 ** (torch.arange(0, rotary_dim, 2, device=device, dtype=torch.float32) / rotary_dim)
    )
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos().unsqueeze(0).expand(batch_size, seq_len, rotary_dim).to(dtype)
    sin = emb.sin().unsqueeze(0).expand(batch_size, seq_len, rotary_dim).to(dtype)
    return cos, sin


def _assert_all_grads_finite(module: torch.nn.Module) -> None:
    for name, param in module.named_parameters():
        if param.grad is not None:
            assert not torch.isnan(param.grad).any(), f"NaN gradient in {name}"
            assert not torch.isinf(param.grad).any(), f"Inf gradient in {name}"


@pytest.mark.parametrize("seq_len", [192])
def test_g0a_qwen35_dense_identity(seq_len: int) -> None:
    """G0-a: Verify LoopAttention(T=1 & T=2, dense) matches native Qwen3_5Attention (< 1e-5 FP32)
    and full patched Qwen3.5-4B-Base in bf16 matches native Qwen3_5ForCausalLM logits.
    """
    device = _get_device()
    torch.manual_seed(42)

    model_id = "Qwen/Qwen3.5-4B-Base"
    cfg = AutoConfig.from_pretrained(model_id, local_files_only=True)
    text_cfg = getattr(cfg, "text_config", cfg)

    # Load actual Qwen3.5-4B-Base weights from local cache onto GPU 3 (cuda:0 under CUDA_VISIBLE_DEVICES=3)
    native_model = Qwen3_5ForCausalLM.from_pretrained(
        model_id,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="eager",
    ).to(device)
    native_model.eval()

    # 1) Layer-level FP32 identity on full-attention layer 3 (N = 192)
    full_idx = 3
    native_attn_fp32 = copy.deepcopy(native_model.model.layers[full_idx].self_attn).float().to(device)
    native_attn_fp32.eval()
    rotary_emb_fp32 = copy.deepcopy(native_model.model.rotary_emb).float().to(device)

    bsz = 2
    u_0 = torch.randn(bsz, seq_len, text_cfg.hidden_size, device=device, dtype=torch.float32)
    pos_ids = torch.arange(seq_len, device=device).view(1, 1, -1).expand(3, bsz, -1)
    cos, sin = rotary_emb_fp32(u_0, pos_ids)

    causal_4d = torch.zeros((bsz, 1, seq_len, seq_len), device=device, dtype=torch.float32)
    future = torch.triu(torch.ones((seq_len, seq_len), device=device, dtype=torch.bool), diagonal=1)
    causal_4d.masked_fill_(future[None, None, :, :], float("-inf"))

    with torch.no_grad():
        ref_out, _ = native_attn_fp32(
            hidden_states=u_0,
            position_embeddings=(cos, sin),
            attention_mask=causal_4d,
        )

        loop_t1 = patch_qwen35_layer(
            native_attn_fp32,
            layer_idx=full_idx,
            mode="dense",
            num_rounds=1,
        )
        out_t1, _ = loop_t1(
            hidden_states=u_0,
            position_embeddings=(cos, sin),
            attention_mask=causal_4d,
        )
        diff_t1 = (out_t1 - ref_out).abs().max().item()
        assert diff_t1 < 1e-5, f"G0-a T=1 dense max abs diff {diff_t1} >= 1e-5"

        loop_t2 = patch_qwen35_layer(
            native_attn_fp32,
            layer_idx=full_idx,
            mode="dense",
            num_rounds=2,
        )
        out_t2, _ = loop_t2(
            hidden_states=u_0,
            position_embeddings=(cos, sin),
            attention_mask=causal_4d,
        )
        diff_t2 = (out_t2 - ref_out).abs().max().item()
        assert diff_t2 < 1e-5, f"G0-a T=2 dense max abs diff {diff_t2} >= 1e-5"
        print(f"\n[G0-a FP32 layer3 N={seq_len}] T=1 max_abs_diff={diff_t1:.3e}, T=2 max_abs_diff={diff_t2:.3e}")

        # Layer-level FP32 cached decode parity (prefill + 2 decode steps)
        prefill_len = seq_len - 2
        cache_ref = DynamicCache()
        cache_loop = DynamicCache()
        cos_pf, sin_pf = cos[:, :prefill_len, :], sin[:, :prefill_len, :]
        mask_pf = causal_4d[:, :, :prefill_len, :prefill_len]
        ref_pf, _ = native_attn_fp32(
            hidden_states=u_0[:, :prefill_len, :],
            position_embeddings=(cos_pf, sin_pf),
            attention_mask=mask_pf,
            past_key_values=cache_ref,
        )
        loop_pf, _ = loop_t2(
            hidden_states=u_0[:, :prefill_len, :],
            position_embeddings=(cos_pf, sin_pf),
            attention_mask=mask_pf,
            past_key_values=cache_loop,
        )
        diff_fp32_pf = (loop_pf - ref_pf).abs().max().item()
        assert diff_fp32_pf < 1e-5, f"FP32 cached prefill diff {diff_fp32_pf} >= 1e-5"

        for step_idx in range(2):
            pos = prefill_len + step_idx
            u_step = u_0[:, pos : pos + 1, :]
            cos_st, sin_st = cos[:, pos : pos + 1, :], sin[:, pos : pos + 1, :]
            ref_dec, _ = native_attn_fp32(
                hidden_states=u_step,
                position_embeddings=(cos_st, sin_st),
                attention_mask=None,
                past_key_values=cache_ref,
            )
            loop_dec, _ = loop_t2(
                hidden_states=u_step,
                position_embeddings=(cos_st, sin_st),
                attention_mask=None,
                past_key_values=cache_loop,
            )
            diff_fp32_dec = (loop_dec - ref_dec).abs().max().item()
            assert diff_fp32_dec < 1e-5, f"FP32 cached decode step {step_idx + 1} diff {diff_fp32_dec} >= 1e-5"

    # Free temporary FP32 copies before running full-model bf16 smoke check
    del native_attn_fp32, rotary_emb_fp32, loop_t1, loop_t2
    torch.cuda.empty_cache()

    # 2) Full-model bf16 smoke check patching all 8 full-attention layers
    input_ids = torch.randint(10, 5000, (1, 64), device=device)
    with torch.no_grad():
        native_logits = native_model(input_ids=input_ids, use_cache=False).logits
        native_pf = native_model(input_ids=input_ids, use_cache=True)
        native_pf_logits = native_pf.logits
        tok1 = native_pf_logits[:, -1:, :].argmax(dim=-1)
        native_dec1 = native_model(input_ids=tok1, past_key_values=native_pf.past_key_values, use_cache=True)
        native_dec1_logits = native_dec1.logits
        tok2 = native_dec1_logits[:, -1:, :].argmax(dim=-1)
        native_dec2 = native_model(input_ids=tok2, past_key_values=native_dec1.past_key_values, use_cache=True)
        native_dec2_logits = native_dec2.logits
        del native_pf, native_dec1, native_dec2

    patched_indices = patch_qwen35_model(
        native_model,
        LoopAttentionConfig(mode="dense", num_rounds=2),
    )
    assert patched_indices == [3, 7, 11, 15, 19, 23, 27, 31]
    assert len(get_loop_attention_layers(native_model)) == 8

    with torch.no_grad():
        patched_out = native_model(input_ids=input_ids, use_cache=False, output_hidden_states=True)
        patched_logits = patched_out.logits
        assert patched_out.hidden_states is not None and len(patched_out.hidden_states) == 33

    logit_max_diff = (patched_logits - native_logits).abs().max().item()
    logit_mean_diff = (patched_logits - native_logits).abs().mean().item()
    argmax_match = (patched_logits.argmax(dim=-1) == native_logits.argmax(dim=-1)).float().mean().item()
    print(
        f"[G0-a BF16 8-layer patch] logits max_abs_diff={logit_max_diff:.3e}, "
        f"mean_abs_diff={logit_mean_diff:.3e}, argmax_match={argmax_match:.4f}"
    )
    # LoopAttention computes QK & probs@V in FP32 (matching SDPA/FP32 rather than eager's BF16 logit rounding),
    # so 32-layer BF16 diffs vs eager stay within standard BF16/SDPA tolerance (~0.015 mean, <=0.5 max).
    assert argmax_match >= 0.95, f"bf16 full-model argmax match too low: {argmax_match}"
    assert logit_mean_diff < 5e-2, f"bf16 full-model mean logit diff too large: {logit_mean_diff}"
    assert logit_max_diff < 0.6, f"bf16 full-model max logit diff too large: {logit_max_diff}"

    # Verify use_cache=True prefill + 2-step decode logit parity against native Qwen3_5ForCausalLM (BF16)
    with torch.no_grad():
        prefill_out = native_model(input_ids=input_ids, use_cache=True)
        dec1_out = native_model(
            input_ids=tok1,
            past_key_values=prefill_out.past_key_values,
            use_cache=True,
        )
        dec2_out = native_model(
            input_ids=tok2,
            past_key_values=dec1_out.past_key_values,
            use_cache=True,
        )
        pf_diff = (prefill_out.logits - native_pf_logits).abs().max().item()
        pf_mean_diff = (prefill_out.logits - native_pf_logits).abs().mean().item()
        dec1_diff = (dec1_out.logits - native_dec1_logits).abs().max().item()
        dec1_mean_diff = (dec1_out.logits - native_dec1_logits).abs().mean().item()
        dec2_diff = (dec2_out.logits - native_dec2_logits).abs().max().item()
        dec2_mean_diff = (dec2_out.logits - native_dec2_logits).abs().mean().item()
        print(
            f"[G0-a BF16 cached decode parity] prefill_diff={pf_diff:.3e} (mean={pf_mean_diff:.3e}), "
            f"dec1_diff={dec1_diff:.3e} (mean={dec1_mean_diff:.3e}), "
            f"dec2_diff={dec2_diff:.3e} (mean={dec2_mean_diff:.3e})"
        )
        assert dec1_out.logits.shape == (1, 1, native_model.config.vocab_size)
        assert dec2_out.logits.shape == (1, 1, native_model.config.vocab_size)
        assert torch.isfinite(dec2_out.logits).all()
        # In 32-layer BF16 (24 GDN + 8 full-attn with FP32 QK/PV vs eager BF16 QK), mean diff stays ~0.015-0.02
        assert pf_mean_diff < 5e-2 and pf_diff < 0.6, f"BF16 cached prefill logit diff too large: {pf_diff}"
        assert dec1_mean_diff < 5e-2 and dec1_diff < 0.6, f"BF16 cached decode step 1 diff too large: {dec1_diff}"
        assert dec2_mean_diff < 5e-2 and dec2_diff < 0.6, f"BF16 cached decode step 2 diff too large: {dec2_diff}"
        assert (dec1_out.logits.argmax(dim=-1) == tok2).all()
        assert (dec2_out.logits.argmax(dim=-1) == native_dec2_logits.argmax(dim=-1)).all()

    del native_model, prefill_out, dec1_out, dec2_out
    torch.cuda.empty_cache()

    # 3) Full-model FP32 cached decode parity (prefill + 2 decode steps, < 1e-5)
    native_fp32 = Qwen3_5ForCausalLM.from_pretrained(
        model_id,
        local_files_only=True,
        dtype=torch.float32,
        attn_implementation="eager",
    ).to(device)
    native_fp32.eval()
    with torch.no_grad():
        fp32_pf0 = native_fp32(input_ids=input_ids, use_cache=True)
        fp32_pf0_logits = fp32_pf0.logits
        fp32_tok1 = fp32_pf0_logits[:, -1:, :].argmax(dim=-1)
        fp32_d1_0 = native_fp32(input_ids=fp32_tok1, past_key_values=fp32_pf0.past_key_values, use_cache=True)
        fp32_d1_0_logits = fp32_d1_0.logits
        fp32_tok2 = fp32_d1_0_logits[:, -1:, :].argmax(dim=-1)
        fp32_d2_0 = native_fp32(input_ids=fp32_tok2, past_key_values=fp32_d1_0.past_key_values, use_cache=True)
        fp32_d2_0_logits = fp32_d2_0.logits
        del fp32_pf0, fp32_d1_0, fp32_d2_0

        patch_qwen35_model(native_fp32, LoopAttentionConfig(mode="dense", num_rounds=2))
        fp32_pf1 = native_fp32(input_ids=input_ids, use_cache=True)
        fp32_d1_1 = native_fp32(input_ids=fp32_tok1, past_key_values=fp32_pf1.past_key_values, use_cache=True)
        fp32_d2_1 = native_fp32(input_ids=fp32_tok2, past_key_values=fp32_d1_1.past_key_values, use_cache=True)

        fp32_pf_diff = (fp32_pf1.logits - fp32_pf0_logits).abs().max().item()
        fp32_d1_diff = (fp32_d1_1.logits - fp32_d1_0_logits).abs().max().item()
        fp32_d2_diff = (fp32_d2_1.logits - fp32_d2_0_logits).abs().max().item()
        print(
            f"[G0-a FP32 full-model cached decode parity] pf={fp32_pf_diff:.3e}, "
            f"d1={fp32_d1_diff:.3e}, d2={fp32_d2_diff:.3e}"
        )
        assert fp32_pf_diff < 1e-5
        assert fp32_d1_diff < 1e-5
        assert fp32_d2_diff < 1e-5

    del native_fp32, fp32_pf1, fp32_d1_1, fp32_d2_1
    torch.cuda.empty_cache()


@pytest.mark.parametrize("router_type", ["exact_qk", "indexer"])
@pytest.mark.parametrize("folded_r", [False, True])
def test_g0b_partitioned_lse_disjoint_identity_and_step0_grad(
    router_type: str,
    folded_r: bool,
) -> None:
    """G0-b: Verify v1.2 disjoint T=2 equals one-shot Top-(B1+B2) at init (< 1e-5 FP32),
    produces non-zero Step-0 gradient on bridge_Bq/bridge_P with zero NaNs, and
    matches dense attention when B_total >= N.
    """
    device = _get_device()
    torch.manual_seed(123)

    bsz, seq_len = 2, 256
    d_model, h_q, h_kv, d_h = 128, 8, 2, 32
    r_block, n_sink, w_local = 4, 4, 32
    b_total, b_1, b_2 = 64, 32, 32
    rotary_dim = 16

    u_0 = torch.randn(bsz, seq_len, d_model, device=device, dtype=torch.float32)
    pos_emb = _make_rotary_cos_sin(bsz, seq_len, rotary_dim, device, torch.float32)

    base_kwargs = dict(
        hidden_size=d_model,
        num_attention_heads=h_q,
        num_key_value_heads=h_kv,
        head_dim=d_h,
        r_block=r_block,
        n_sink=n_sink,
        w_local=w_local,
        bridge_rank=32,
        folded_r=folded_r,
        router_type=router_type,
        indexer_heads=4,
        indexer_head_dim=32,
    )

    m_oneshot = LoopAttention(mode="one_shot_sparse", num_rounds=1, B_total=b_total, **base_kwargs).to(device)
    m_disjoint = LoopAttention(
        mode="disjoint_loop_sparse",
        num_rounds=2,
        B_total=b_total,
        B_1=b_1,
        B_2=b_2,
        **base_kwargs,
    ).to(device)
    m_disjoint.load_state_dict(m_oneshot.state_dict())

    with torch.no_grad():
        out_oneshot, _ = m_oneshot(u_0, position_embeddings=pos_emb)
        out_disjoint, _ = m_disjoint(u_0, position_embeddings=pos_emb)

    max_diff = (out_disjoint - out_oneshot).abs().max().item()
    assert max_diff < 1e-5, f"G0-b disjoint vs one-shot diff {max_diff} >= 1e-5"

    # Step-0 backward check: zero NaNs + nonzero gradient on bridge_Bq / bridge_P and merge_bias
    m_disjoint.zero_grad(set_to_none=True)
    out_train, _ = m_disjoint(u_0, position_embeddings=pos_emb)
    loss = out_train.pow(2).mean()
    loss.backward()
    _assert_all_grads_finite(m_disjoint)

    if folded_r:
        assert m_disjoint.bridge_P is not None and m_disjoint.bridge_P.weight.grad is not None
        grad_norm = m_disjoint.bridge_P.weight.grad.norm().item()
        assert grad_norm > 0.0
        grad_label = f"bridge_P={grad_norm:.3e}"
        # Verify export_folded_bq equivalence after setting non-zero weights on bridge_P
        with torch.no_grad():
            m_disjoint.bridge_P.weight.normal_(0.0, 0.05)
            out_folded, _ = m_disjoint(u_0, position_embeddings=pos_emb)
            exported_bq = m_disjoint.export_folded_bq()
            m_unfolded = LoopAttention(
                mode="disjoint_loop_sparse",
                num_rounds=2,
                B_total=b_total,
                B_1=b_1,
                B_2=b_2,
                **{**base_kwargs, "folded_r": False},
            ).to(device)
            # Load common weights then assign exported Bq
            state = {k: v for k, v in m_disjoint.state_dict().items() if "bridge_P" not in k}
            m_unfolded.load_state_dict(state, strict=False)
            assert m_unfolded.bridge_Bq is not None
            m_unfolded.bridge_Bq.weight.copy_(exported_bq)
            out_unfolded, _ = m_unfolded(u_0, position_embeddings=pos_emb)
            assert (out_folded - out_unfolded).abs().max().item() < 1e-5
    else:
        assert m_disjoint.bridge_Bq is not None and m_disjoint.bridge_Bq.weight.grad is not None
        grad_norm = m_disjoint.bridge_Bq.weight.grad.norm().item()
        assert grad_norm > 0.0
        grad_label = f"bridge_Bq={grad_norm:.3e}"

    assert m_disjoint.merge_bias.grad is not None and m_disjoint.merge_bias.grad.norm().item() > 0.0
    print(
        f"\n[G0-b router={router_type}, folded_r={folded_r}] "
        f"init_max_diff={max_diff:.3e}, {grad_label}, "
        f"merge_bias_grad={m_disjoint.merge_bias.grad.norm().item():.3e}"
    )

    # Verify stop-grad on indexer: with Bq=0 and BI!=0, bridge_A must still get 0 grad from BI
    if router_type == "indexer" and not folded_r:
        assert m_disjoint.indexer is not None
        with torch.no_grad():
            m_disjoint.indexer.bridge_BI.weight.normal_(0.0, 0.1)
        m_disjoint.zero_grad(set_to_none=True)
        out_sg, _ = m_disjoint(u_0, position_embeddings=pos_emb)
        out_sg.pow(2).mean().backward()
        _assert_all_grads_finite(m_disjoint)
        assert m_disjoint.bridge_A.weight.grad is None or m_disjoint.bridge_A.weight.grad.abs().max().item() == 0.0

    # When B_total >= N, both one_shot_sparse and disjoint_loop_sparse match dense < 1e-5
    m_dense = LoopAttention(mode="dense", num_rounds=1, B_total=seq_len, **base_kwargs).to(device)
    m_os_full = LoopAttention(mode="one_shot_sparse", num_rounds=1, B_total=seq_len, **base_kwargs).to(device)
    m_dl_full = LoopAttention(
        mode="disjoint_loop_sparse",
        num_rounds=2,
        B_total=seq_len,
        B_1=seq_len // 2,
        B_2=seq_len // 2,
        **base_kwargs,
    ).to(device)
    m_os_full.load_state_dict(m_dense.state_dict())
    m_dl_full.load_state_dict(m_dense.state_dict())

    with torch.no_grad():
        out_dense, _ = m_dense(u_0, position_embeddings=pos_emb)
        out_os_full, _ = m_os_full(u_0, position_embeddings=pos_emb)
        out_dl_full, _ = m_dl_full(u_0, position_embeddings=pos_emb)

    assert (out_os_full - out_dense).abs().max().item() < 1e-5
    assert (out_dl_full - out_dense).abs().max().item() < 1e-5

    # Surgical ablations forward + backward sanity (locked_index, parallel_2g, head_only)
    if not folded_r and router_type == "exact_qk":
        for ablation in ("locked_index", "parallel_2g", "head_only"):
            m_abl = LoopAttention(
                mode="disjoint_loop_sparse",
                num_rounds=2,
                B_total=b_total,
                B_1=b_1,
                B_2=b_2,
                ablation=ablation,
                **base_kwargs,
            ).to(device)
            if ablation == "head_only":
                assert m_abl.bridge_A.weight.shape == (32, h_q * d_h)
                src_sd = dict(m_oneshot.state_dict())
                src_sd["bridge_A.weight"] = src_sd["bridge_A.weight"][:, : h_q * d_h].clone()
                m_abl.load_state_dict(src_sd)
            else:
                m_abl.load_state_dict(m_oneshot.state_dict())
            out_abl, _ = m_abl(u_0, position_embeddings=pos_emb)
            assert (out_abl - out_oneshot).abs().max().item() < 1e-5
            out_abl.pow(2).mean().backward()
            _assert_all_grads_finite(m_abl)


def test_g0c_keep_mask_and_candidate_mask_and_t_extrapolation() -> None:
    """G0-c: Verify keep_mask asymmetric execution, exact gap-free/overlap-free candidate mask,
    and T=3 / T=4 extrapolation forward + backward and init identity.
    """
    device = _get_device()
    torch.manual_seed(777)

    # 1) Exhaustive partition invariants across multiple boundary configs
    for seq_len, r_block, n_sink, w_local in [
        (256, 4, 4, 32),
        (250, 4, 4, 32),
        (67, 4, 0, 16),
        (80, 4, 3, 16),
        (16, 4, 4, 32),
    ]:
        fixed_mask, cand_block_mask = build_partition_masks(
            seq_len_q=seq_len,
            r_block=r_block,
            n_sink=n_sink,
            w_local=w_local,
            device=device,
        )
        assert torch.equal(
            fixed_mask,
            build_fixed_token_mask(seq_len, r_block, n_sink, w_local, device=device),
        )
        assert torch.equal(
            cand_block_mask,
            build_candidate_block_mask(seq_len, r_block, n_sink, w_local, device=device),
        )

        expanded_cand = cand_block_mask.repeat_interleave(r_block, dim=-1)[:, :seq_len]
        sink_blocks = math.ceil(n_sink / r_block)

        # No sink blocks in candidate set
        if sink_blocks > 0:
            assert not cand_block_mask[:, :sink_blocks].any()

        for i in range(seq_len):
            f_i = fixed_mask[i]
            c_i = expanded_cand[i]
            # Zero future tokens
            assert not f_i[i + 1 :].any(), f"Future token in F({i})"
            assert not c_i[i + 1 :].any(), f"Future token in C({i})"
            # Zero overlap between F(i) and Expand(C(i))
            assert not (f_i & c_i).any(), f"Overlap between F({i}) and Expand(C({i}))"
            # Exact gap-free union covering {0..i}
            assert (f_i | c_i)[: i + 1].all(), f"Gap in F({i}) U Expand(C({i}))"

    # 2) keep_mask asymmetric execution (non-zero bridge weights so loop != one-shot!)
    bsz, seq_len = 2, 256
    d_model, h_q, h_kv, d_h = 128, 8, 2, 32
    r_block, n_sink, w_local = 4, 4, 32
    b_total, b_1, b_2 = 64, 32, 32
    pos_emb = _make_rotary_cos_sin(bsz, seq_len, 16, device, torch.float32)
    u_0 = torch.randn(bsz, seq_len, d_model, device=device, dtype=torch.float32)

    m_loop = LoopAttention(
        hidden_size=d_model,
        num_attention_heads=h_q,
        num_key_value_heads=h_kv,
        head_dim=d_h,
        mode="disjoint_loop_sparse",
        num_rounds=2,
        r_block=r_block,
        n_sink=n_sink,
        w_local=w_local,
        B_total=b_total,
        B_1=b_1,
        B_2=b_2,
        bridge_rank=32,
        router_type="exact_qk",
    ).to(device)
    with torch.no_grad():
        assert m_loop.bridge_Bq is not None
        m_loop.bridge_Bq.weight.normal_(0.0, 0.2)
        m_loop.merge_bias.fill_(0.3)

    m_os = LoopAttention(
        hidden_size=d_model,
        num_attention_heads=h_q,
        num_key_value_heads=h_kv,
        head_dim=d_h,
        mode="one_shot_sparse",
        num_rounds=1,
        r_block=r_block,
        n_sink=n_sink,
        w_local=w_local,
        B_total=b_total,
        bridge_rank=32,
        router_type="exact_qk",
    ).to(device)
    m_os.load_state_dict(m_loop.state_dict())

    keep_mask = torch.zeros(bsz, seq_len, device=device, dtype=torch.bool)
    keep_mask[:, 192:] = True  # prefix doc -> False (one-shot), suffix query -> True (T=2 loop)

    with torch.no_grad():
        out_os_ref, _ = m_os(u_0, position_embeddings=pos_emb)
        out_loop_full, _ = m_loop(u_0, position_embeddings=pos_emb)
        out_asym, _ = m_loop(u_0, position_embeddings=pos_emb, keep_mask=keep_mask)

    diff_false = (out_asym[~keep_mask] - out_os_ref[~keep_mask]).abs().max().item()
    diff_true = (out_asym[keep_mask] - out_loop_full[keep_mask]).abs().max().item()
    assert diff_false < 1e-6, f"keep_mask=False diff {diff_false} >= 1e-6"
    assert diff_true < 1e-6, f"keep_mask=True diff {diff_true} >= 1e-6"
    # Confirm non-zero bridge actually changed keep_mask=True relative to one-shot
    assert (out_asym[keep_mask] - out_os_ref[keep_mask]).abs().max().item() > 1e-3

    # 3) T=3 and T=4 extrapolation forward + backward and Step-0 identity vs One-shot Top-(sum B_t)
    m_t_extrap = LoopAttention(
        hidden_size=d_model,
        num_attention_heads=h_q,
        num_key_value_heads=h_kv,
        head_dim=d_h,
        mode="disjoint_loop_sparse",
        num_rounds=2,
        r_block=r_block,
        n_sink=n_sink,
        w_local=w_local,
        B_total=96,
        B_1=32,
        B_2=32,
        bridge_rank=32,
        share_bridge_across_rounds=True,
        router_type="exact_qk",
    ).to(device)

    for rounds in (3, 4):
        total_b = 32 * rounds
        m_os_t = LoopAttention(
            hidden_size=d_model,
            num_attention_heads=h_q,
            num_key_value_heads=h_kv,
            head_dim=d_h,
            mode="one_shot_sparse",
            num_rounds=1,
            r_block=r_block,
            n_sink=n_sink,
            w_local=w_local,
            B_total=total_b,
            bridge_rank=32,
            router_type="exact_qk",
        ).to(device)
        m_os_t.load_state_dict(m_t_extrap.state_dict())

        with torch.no_grad():
            out_os_t, _ = m_os_t(u_0, position_embeddings=pos_emb)
            out_extrap, _ = m_t_extrap(u_0, position_embeddings=pos_emb, num_rounds=rounds)
        diff_t = (out_extrap - out_os_t).abs().max().item()
        assert diff_t < 1e-5, f"T={rounds} init identity diff {diff_t} >= 1e-5"

        m_t_extrap.zero_grad(set_to_none=True)
        out_extrap_grad, _ = m_t_extrap(u_0, position_embeddings=pos_emb, num_rounds=rounds)
        out_extrap_grad.pow(2).mean().backward()
        _assert_all_grads_finite(m_t_extrap)
        assert m_t_extrap.bridge_Bq is not None and m_t_extrap.bridge_Bq.weight.grad is not None
        bq_grad = m_t_extrap.bridge_Bq.weight.grad.norm().item()
        assert bq_grad > 0.0
        print(f"[G0-c T={rounds} extrap] init_max_diff={diff_t:.3e}, bridge_Bq_grad={bq_grad:.3e}")


def test_g0d_indexer_c_detach_differentiable() -> None:
    """G0-d: Direct differentiable test for c.detach() in BlockIndexer.score."""
    device = _get_device()
    torch.manual_seed(99)

    bsz, seq_len = 2, 64
    d_model, h_q, h_kv, d_h = 128, 8, 2, 32
    pos_emb = _make_rotary_cos_sin(bsz, seq_len, 16, device, torch.float32)
    u_0 = torch.randn(bsz, seq_len, d_model, device=device, dtype=torch.float32)
    o_1 = torch.randn(bsz, seq_len, h_q, d_h, device=device, dtype=torch.float32)

    m = LoopAttention(
        hidden_size=d_model,
        num_attention_heads=h_q,
        num_key_value_heads=h_kv,
        head_dim=d_h,
        mode="disjoint_loop_sparse",
        num_rounds=2,
        r_block=4,
        n_sink=4,
        w_local=16,
        B_total=16,
        B_1=8,
        B_2=8,
        bridge_rank=32,
        router_type="indexer",
        indexer_heads=4,
        indexer_head_dim=32,
    ).to(device)
    assert m.indexer is not None

    m.zero_grad(set_to_none=True)
    c = m._compute_bridge_latent(o_1, u_0)
    q1_tilde_I = m.indexer.compute_q1_tilde(u_0)
    k_blocks_I = m.indexer.compute_k_blocks(u_0, pos_emb)
    scores_t = m.indexer.score(q1_tilde_I, k_blocks_I, c_sg=c.detach(), position_embeddings=pos_emb)
    scores_t.pow(2).mean().backward()

    _assert_all_grads_finite(m)
    assert m.indexer.bridge_BI.weight.grad is not None
    bi_grad = m.indexer.bridge_BI.weight.grad.norm().item()
    assert bi_grad > 0.0, f"Expected non-zero bridge_BI.weight.grad, got {bi_grad}"
    assert m.indexer.q_proj.weight.grad is not None and m.indexer.q_proj.weight.grad.norm().item() > 0.0
    assert m.indexer.k_proj.weight.grad is not None and m.indexer.k_proj.weight.grad.norm().item() > 0.0
    assert m.bridge_A.weight.grad is None or m.bridge_A.weight.grad.abs().max().item() == 0.0
    print(f"\n[G0-d indexer c.detach()] bridge_BI_grad={bi_grad:.3e}, bridge_A_grad=0.0")


@pytest.mark.parametrize("router_type,exact_qk_agg", [("exact_qk", "max"), ("exact_qk", "mean"), ("indexer", "max")])
def test_g0e_masks_padding_and_packed_query_isolation(
    router_type: str,
    exact_qk_agg: str,
) -> None:
    """G0-e: Verify left-padded 2D mask (with all-masked query rows) and 4D packed-query isolation mask:
    (a) zero NaNs in forward & backward across all params;
    (b) masked sibling-query blocks NEVER steal Top-K budget from unmasked document blocks.
    """
    device = _get_device()
    torch.manual_seed(2026)

    bsz, seq_len = 2, 128
    d_model, h_q, h_kv, d_h = 128, 8, 2, 32
    r_block, n_sink, w_local = 4, 4, 16
    pos_emb = _make_rotary_cos_sin(bsz, seq_len, 16, device, torch.float32)

    # (a) Left-padded 2D attention_mask including all-masked query rows
    u_0 = torch.randn(bsz, seq_len, d_model, device=device, dtype=torch.float32)
    mask_2d = torch.ones((bsz, seq_len), device=device, dtype=torch.long)
    mask_2d[0, :32] = 0  # queries 0..31 have zero valid causal keys!
    mask_2d[1, :64] = 0  # queries 0..63 have zero valid causal keys!

    for mode in ("dense", "disjoint_loop_sparse"):
        m = LoopAttention(
            hidden_size=d_model,
            num_attention_heads=h_q,
            num_key_value_heads=h_kv,
            head_dim=d_h,
            mode=mode,
            num_rounds=2,
            r_block=r_block,
            n_sink=n_sink,
            w_local=w_local,
            B_total=16,
            B_1=8,
            B_2=8,
            bridge_rank=32,
            router_type=router_type,
            exact_qk_agg=exact_qk_agg,
            indexer_heads=4,
            indexer_head_dim=32,
        ).to(device)
        m.zero_grad(set_to_none=True)
        out_2d, _ = m(u_0, position_embeddings=pos_emb, attention_mask=mask_2d)
        assert torch.isfinite(out_2d).all(), f"Non-finite forward output for mode={mode}"
        # Unmasked mean loss so even all-masked query rows participate in backward
        out_2d.pow(2).mean().backward()
        _assert_all_grads_finite(m)
        # For dense mode at zero init (bridge_Bq=0), a_2 == a_1 so merge_bias.grad is 0;
        # perturb bridge_Bq in dense mode to also verify non-zero merge_bias gradient with all-masked rows.
        if mode == "dense":
            assert m.merge_bias.grad is not None
            with torch.no_grad():
                assert m.bridge_Bq is not None
                m.bridge_Bq.weight.normal_(0.0, 0.1)
            m.zero_grad(set_to_none=True)
            out_2d_nz, _ = m(u_0, position_embeddings=pos_emb, attention_mask=mask_2d)
            assert torch.isfinite(out_2d_nz).all()
            out_2d_nz.pow(2).mean().backward()
            _assert_all_grads_finite(m)
        assert m.merge_bias.grad is not None and m.merge_bias.grad.norm().item() > 0.0
        assert m.q_proj.weight.grad is not None and m.q_proj.weight.grad.norm().item() > 0.0
        assert m.bridge_Bq is not None and m.bridge_Bq.weight.grad is not None
        assert m.bridge_Bq.weight.grad.norm().item() > 0.0

    # (b) 4D packed-query isolation mask: masked sibling blocks must NEVER steal Top-K budget
    # Layout: [0..3]=sink (1 blk), [4..19]=Doc1 (4 unmasked candidate blks 1..4),
    # [20..111]=Masked sibling segment (23 masked blks 5..27), [112..127]=Query2 (local window w_local=16).
    u_packed = torch.randn(bsz, seq_len, d_model, device=device, dtype=torch.float32)
    # Give masked sibling tokens huge magnitude aligned with query 127 so naive Top-K would select them
    with torch.no_grad():
        u_packed[:, 20:112, :] = 30.0 * u_packed[:, 127:128, :]

    mask_4d = torch.full((bsz, 1, seq_len, seq_len), float("-inf"), device=device, dtype=torch.float32)
    causal = torch.tril(torch.ones((seq_len, seq_len), device=device, dtype=torch.bool))
    # Queries 0..19: causal within [0..19]
    mask_4d[:, :, :20, :20] = torch.where(causal[:20, :20], 0.0, float("-inf"))
    # Sibling queries 20..111: causal within sink [0..3] U [20..111]
    sib_allow = causal[20:112, :].clone()
    sib_allow[:, 4:20] = False
    mask_4d[:, :, 20:112, :] = torch.where(sib_allow, 0.0, float("-inf"))
    # Query2 112..127: sees sink [0..3], Doc1 [4..19], and own causal tokens [112..127]; NEVER [20..111]
    q2_allow = causal[112:128, :].clone()
    q2_allow[:, 20:112] = False
    mask_4d[:, :, 112:128, :] = torch.where(q2_allow, 0.0, float("-inf"))

    m_sparse = LoopAttention(
        hidden_size=d_model,
        num_attention_heads=h_q,
        num_key_value_heads=h_kv,
        head_dim=d_h,
        mode="disjoint_loop_sparse",
        num_rounds=2,
        r_block=r_block,
        n_sink=n_sink,
        w_local=w_local,
        B_total=16,  # 4 blocks == exact number of unmasked Doc1 candidate blocks (blocks 1..4)!
        B_1=8,
        B_2=8,
        bridge_rank=32,
        router_type=router_type,
        exact_qk_agg=exact_qk_agg,
        indexer_heads=4,
        indexer_head_dim=32,
    ).to(device)

    m_sparse.zero_grad(set_to_none=True)
    out_4d, _ = m_sparse(u_packed, position_embeddings=pos_emb, attention_mask=mask_4d)
    assert torch.isfinite(out_4d).all()
    out_4d.pow(2).mean().backward()
    _assert_all_grads_finite(m_sparse)
    assert m_sparse.merge_bias.grad is not None and m_sparse.merge_bias.grad.norm().item() > 0.0
    assert m_sparse.q_proj.weight.grad is not None and m_sparse.q_proj.weight.grad.norm().item() > 0.0
    assert m_sparse.bridge_Bq is not None and m_sparse.bridge_Bq.weight.grad is not None
    assert m_sparse.bridge_Bq.weight.grad.norm().item() > 0.0

    if router_type == "exact_qk":
        # Since B_total=16 (4 blocks) covers all 4 unmasked Doc1 blocks and masked blocks 5..27 cannot
        # steal budget, Query2 output at [112..127] must match dense attention with mask_4d!
        m_dense_ref = LoopAttention(
            hidden_size=d_model,
            num_attention_heads=h_q,
            num_key_value_heads=h_kv,
            head_dim=d_h,
            mode="dense",
            num_rounds=1,
            r_block=r_block,
            n_sink=n_sink,
            w_local=w_local,
            B_total=16,
            bridge_rank=32,
            router_type=router_type,
            exact_qk_agg=exact_qk_agg,
        ).to(device)
        m_dense_ref.load_state_dict(m_sparse.state_dict())
        with torch.no_grad():
            out_dense_4d, _ = m_dense_ref(u_packed, position_embeddings=pos_emb, attention_mask=mask_4d)
        q2_diff = (out_4d[:, 112:, :] - out_dense_4d[:, 112:, :]).abs().max().item()
        assert q2_diff < 1e-5, f"Masked sibling blocks stole Top-K budget! q2_diff={q2_diff}"
        print(f"\n[G0-e packed 4D exact_qk ({exact_qk_agg})] q2_vs_dense_diff={q2_diff:.3e}")


def test_g0f_fixes_and_qwen35_repatch_edges() -> None:
    """G0-f: Verify block-aligned auto budgets, error guards, ablation init std, and re-patching."""
    device = _get_device()
    torch.manual_seed(314)

    # 1) Block-aligned get_round_budget
    m_b = LoopAttention(
        hidden_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        mode="disjoint_loop_sparse",
        num_rounds=2,
        r_block=4,
        n_sink=4,
        w_local=16,
        B_total=12,
        bridge_rank=16,
    ).to(device)
    assert m_b.get_round_budget(0) == 4
    assert m_b.get_round_budget(1) == 8
    assert m_b.get_round_budget(0) + m_b.get_round_budget(1) == 12

    # 2) Error guard for T-extrapolation when share_bridge_across_rounds=False
    m_no_share = LoopAttention(
        hidden_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        mode="disjoint_loop_sparse",
        num_rounds=2,
        r_block=4,
        n_sink=4,
        w_local=16,
        B_total=16,
        B_1=8,
        B_2=8,
        bridge_rank=16,
        share_bridge_across_rounds=False,
    ).to(device)
    u_small = torch.randn(1, 32, 64, device=device)
    with pytest.raises(ValueError):
        m_no_share(u_small, num_rounds=3)

    # 3) Error guard for BlockIndexer when indexer_head_dim < rotary_dim
    m_idx = LoopAttention(
        hidden_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        mode="disjoint_loop_sparse",
        num_rounds=2,
        r_block=4,
        n_sink=4,
        w_local=16,
        B_total=16,
        bridge_rank=16,
        router_type="indexer",
        indexer_heads=4,
        indexer_head_dim=16,
    ).to(device)
    pos_too_wide = _make_rotary_cos_sin(1, 32, 32, device, torch.float32)
    with pytest.raises(ValueError):
        m_idx(u_small, position_embeddings=pos_too_wide)

    # 4) Ablation bridge_A init std scaling (parallel_2g & head_only)
    m_p2g = LoopAttention(
        hidden_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        bridge_rank=16,
        ablation="parallel_2g",
    )
    m_ho = LoopAttention(
        hidden_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        bridge_rank=16,
        ablation="head_only",
    )
    assert math.isclose(m_p2g.bridge_A.weight.std().item(), 1.0 / math.sqrt(64), rel_tol=0.15)
    assert math.isclose(m_ho.bridge_A.weight.std().item(), 1.0 / math.sqrt(128), rel_tol=0.15)

    # 5) Partial last-block normalization in BlockIndexer & exact_qk(mean) on non-multiple N=34
    u_odd = torch.randn(1, 34, 64, device=device)
    m_mean = LoopAttention(
        hidden_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        mode="disjoint_loop_sparse",
        num_rounds=2,
        r_block=4,
        n_sink=4,
        w_local=8,
        B_total=16,
        bridge_rank=16,
        router_type="exact_qk",
        exact_qk_agg="mean",
    ).to(device)
    out_odd, _ = m_mean(u_odd)
    assert torch.isfinite(out_odd).all()

    # 6) Re-patching LoopAttention preserves bridge weights and individual projection biases
    with torch.no_grad():
        m_mean.bridge_A.weight.fill_(0.123)
        assert m_mean.bridge_Bq is not None
        m_mean.bridge_Bq.weight.fill_(0.456)
        m_mean.merge_bias.fill_(0.789)
    repatched = patch_qwen35_layer(m_mean, mode="one_shot_sparse", B_total=24)
    assert repatched.mode == "one_shot_sparse"
    assert repatched.B_total == 24
    assert torch.allclose(repatched.bridge_A.weight, m_mean.bridge_A.weight)
    assert repatched.bridge_Bq is not None
    assert torch.allclose(repatched.bridge_Bq.weight, m_mean.bridge_Bq.weight)
    assert torch.allclose(repatched.merge_bias, m_mean.merge_bias)

    # Individual biases check: only o_proj has bias
    class _FakeAttn(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q_proj = torch.nn.Linear(64, 128, bias=False)
            self.k_proj = torch.nn.Linear(64, 32, bias=False)
            self.v_proj = torch.nn.Linear(64, 32, bias=False)
            self.o_proj = torch.nn.Linear(64, 64, bias=True)
            self.q_norm = torch.nn.RMSNorm(16)
            self.k_norm = torch.nn.RMSNorm(16)
            self.head_dim = 16
            self.layer_idx = 0

    fake_attn = _FakeAttn().to(device)
    patched_fake = patch_qwen35_layer(fake_attn)
    assert patched_fake.o_proj.bias is not None
    assert fake_attn.o_proj.bias is not None
    assert torch.allclose(patched_fake.o_proj.bias, fake_attn.o_proj.bias)
    assert patched_fake.q_proj.bias is not None and (patched_fake.q_proj.bias == 0).all()
