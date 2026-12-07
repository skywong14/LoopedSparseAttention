"""Gate G0-g verification tests for functional 64-aligned prefix-state forking (`src/models/prefix_fork.py`).

Tests run on real `Qwen/Qwen3.5-4B` weights (local offline HF cache, `local_files_only=True`):
- Helper tests: `compute_fork_boundary`, `build_branch_keep_masks`, static no-`DynamicCache`/no-`copy_` check.
- `Gate G0-g①` (Zero Sibling Cross-Talk): perturbing branch 0 (`A1`) tokens changes branch 1/2 (`Q2`/`Q3`)
  logits by exact `0.0` (`torch.equal`) across both GDN and Global/`LoopAttention` layers (multi-layer & 32L).
- `Gate G0-g②` (Dual-Tier Split-vs-Full Equivalence):
  - `(a)` FP32 (TF32 disabled), `torch_chunk_gated_delta_rule`: split vs full-sequence `[prefix; branch_k]`
    satisfies `max|Δ| <= 1e-5 * max|y|` (GDN Layer 0, LoopAttention Layer 3 exact_qk & indexer, multi-layer).
  - `(b)` BF16 production `fla 0.5.0` at `s_fork % 64 == 0`: branch forward output AND branch input grad
    are bitwise equal (`0.0`, `torch.equal`) to full-sequence; prefix input grad rel error `<= 1e-2`;
    parameter grad rel error `<= 2e-2`.
- `Gate G0-g③` (Differentiable Prefix Gradient Flow): branch-only loss yields strictly non-zero finite
  gradients on prefix `W_K, W_V` (global layers) and GDN parameters (`in_proj_*`, `conv1d`, `A_log`, `dt_bias`),
  and works cleanly under `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)` and `PrefixForkLayer`.
- Full 32-layer `Qwen/Qwen3.5-4B` patched with 8 `LoopAttention` layers forward + checkpointed backward smoke test.
"""
from __future__ import annotations

import ast
import contextlib
import copy
import sys
from pathlib import Path
from typing import Iterator

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Qwen3_5ForCausalLM
from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.models.loop_attention import LoopAttention, LoopAttentionConfig
from src.models.prefix_fork import (
    PrefixForkLayer,
    build_branch_keep_masks,
    compute_fork_boundary,
    forward_decoder_layer_prefix_fork,
    forward_gdn_prefix_fork,
    forward_loop_attention_prefix_fork,
    forward_prefix_fork,
)
from src.models.qwen35_patch import patch_qwen35_layer, patch_qwen35_model


MODEL_ID = "Qwen/Qwen3.5-4B"


def _get_device() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required for Gate G0-g GPU tests")
    return torch.device("cuda:0")


@contextlib.contextmanager
def _disable_tf32() -> Iterator[None]:
    prev_matmul = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul
        torch.backends.cudnn.allow_tf32 = prev_cudnn


def _rel_max(a: torch.Tensor, b: torch.Tensor) -> float:
    denom = b.float().abs().max().clamp(min=1e-12)
    return float((a.float() - b.float()).abs().max().item() / denom.item())


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    denom = b.float().norm().clamp(min=1e-12)
    return float((a.float() - b.float()).norm().item() / denom.item())


def _assert_finite_nonzero(t: torch.Tensor | None, name: str) -> float:
    assert t is not None, f"Expected non-None tensor/grad for {name}"
    assert torch.isfinite(t).all(), f"Non-finite values in {name}"
    max_abs = float(t.float().abs().max().item())
    assert max_abs > 0.0, f"Expected strictly non-zero gradient for {name}, got 0.0"
    return max_abs


def _make_loop_cfg(router_type: str = "exact_qk", **overrides) -> LoopAttentionConfig:
    base = dict(
        mode="disjoint_loop_sparse",
        num_rounds=2,
        r_block=4,
        n_sink=4,
        w_local=64,
        B_total=64,
        B_1=32,
        B_2=32,
        bridge_rank=128,
        router_type=router_type,
        exact_qk_agg="prob_max",
        progressive_lse=True,
    )
    base.update(overrides)
    return LoopAttentionConfig(**base)


def _activate_loop_bridge(attn: LoopAttention, seed: int = 1234) -> None:
    """Set non-zero bridge/merge params so Round >= 2 actively reroutes and merges."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        if attn.bridge_Bq is not None:
            w = torch.randn(attn.bridge_Bq.weight.shape, generator=gen) * 0.02
            attn.bridge_Bq.weight.copy_(w.to(device=attn.bridge_Bq.weight.device, dtype=attn.bridge_Bq.weight.dtype))
        if attn.bridge_P is not None:
            w = torch.randn(attn.bridge_P.weight.shape, generator=gen) * 0.02
            attn.bridge_P.weight.copy_(w.to(device=attn.bridge_P.weight.device, dtype=attn.bridge_P.weight.dtype))
        bias = torch.randn(attn.merge_bias.shape, generator=gen) * 0.5
        attn.merge_bias.copy_(bias.to(device=attn.merge_bias.device, dtype=attn.merge_bias.dtype))
        if attn.indexer is not None:
            w_bi = torch.randn(attn.indexer.bridge_BI.weight.shape, generator=gen) * 0.02
            attn.indexer.bridge_BI.weight.copy_(
                w_bi.to(device=attn.indexer.bridge_BI.weight.device, dtype=attn.indexer.bridge_BI.weight.dtype)
            )


def _make_mrope_pair(
    rotary_emb: nn.Module,
    h_pre: torch.Tensor,
    h_br: torch.Tensor,
) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    device = h_br.device
    s_fork = h_pre.shape[1]
    k_br, m_br, _ = h_br.shape
    pos_pre = torch.arange(0, s_fork, device=device, dtype=torch.long).view(1, 1, s_fork).expand(3, 1, s_fork)
    pos_br = (s_fork + torch.arange(0, m_br, device=device, dtype=torch.long)).view(1, 1, m_br).expand(3, k_br, m_br)
    pos_full = torch.arange(0, s_fork + m_br, device=device, dtype=torch.long).view(1, 1, s_fork + m_br).expand(
        3, k_br, s_fork + m_br
    )
    pe_pre = rotary_emb(h_pre, pos_pre)
    pe_br = rotary_emb(h_br, pos_br)
    pe_full = rotary_emb(torch.cat([h_pre.expand(k_br, -1, -1), h_br], dim=1), pos_full)
    return pe_pre, pe_br, pe_full


@pytest.fixture(scope="module")
def qwen35_4b_bf16() -> Qwen3_5ForCausalLM:
    """Load real Qwen/Qwen3.5-4B once in BF16 on the assigned CUDA device."""
    device = _get_device()
    model = Qwen3_5ForCausalLM.from_pretrained(
        MODEL_ID,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="eager",
    ).to(device)
    model.eval()
    return model


# ---------------------------------------------------------------------------
# CPU / Static Contract Tests
# ---------------------------------------------------------------------------


def test_compute_fork_boundary_and_keep_masks() -> None:
    """Verify `compute_fork_boundary` 64-alignment, 4-aligned `s_k`, and `build_branch_keep_masks`."""
    fb = compute_fork_boundary([2000, 2100, 2048], tail_window=1024)
    assert fb.s_k == (976, 1076, 1024)
    assert fb.s_fork == 960
    assert fb.s_fork % 64 == 0
    assert all(sk % 4 == 0 and sk >= fb.s_fork for sk in fb.s_k)

    # Unpacking works on NamedTuple
    s_fork, s_k = fb
    assert s_fork == 960 and s_k == (976, 1076, 1024)

    # Short prompts clamp to min_prefix_len=68 -> s_fork=64
    fb_short = compute_fork_boundary([128, 256], tail_window=1024)
    assert fb_short.s_k == (68, 68)
    assert fb_short.s_fork == 64

    # Keep masks: False on [s_fork, s_k), True on [s_k, s_fork + M)
    km = fb.build_branch_keep_masks(branch_seq_len=200)
    assert km.shape == (3, 200) and km.dtype == torch.bool
    assert not km[0, :16].any() and km[0, 16:].all()
    assert not km[1, :116].any() and km[1, 116:].all()
    assert not km[2, :64].any() and km[2, 64:].all()

    # Padding mask zeroes out padded branch tail positions
    pad_mask = torch.ones((3, 200), dtype=torch.bool)
    pad_mask[0, 180:] = False
    km_pad = build_branch_keep_masks(fb.s_fork, fb.s_k, 200, branch_attention_mask=pad_mask)
    assert not km_pad[0, 180:].any()
    assert km_pad[0, 16:180].all()

    with pytest.raises(ValueError):
        compute_fork_boundary([])
    with pytest.raises(ValueError):
        compute_fork_boundary([200], tail_window=-1)


def test_no_dynamic_cache_or_inplace_copy_in_prefix_fork() -> None:
    """Static audit: `prefix_fork.py` must NEVER use HF `DynamicCache` or inplace `.copy_(`."""
    src_path = Path(_REPO_ROOT) / "src" / "models" / "prefix_fork.py"
    source = src_path.read_text(encoding="utf-8")
    tree = ast.parse(source)

    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            assert node.id != "DynamicCache", "prefix_fork.py must not reference DynamicCache"
        if isinstance(node, ast.Attribute):
            assert node.attr != "copy_", "prefix_fork.py must not use inplace .copy_()"
            assert node.attr != "DynamicCache", "prefix_fork.py must not reference DynamicCache"
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                assert alias.name != "DynamicCache", "prefix_fork.py must not import DynamicCache"


# ---------------------------------------------------------------------------
# Gate G0-g①: Zero Sibling Cross-Talk
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("router_type", ["exact_qk", "indexer"])
def test_gate_g0g1_zero_sibling_crosstalk_multilayer(
    qwen35_4b_bf16: Qwen3_5ForCausalLM,
    router_type: str,
) -> None:
    """Gate G0-g①: Perturbing branch 0 (`A1`) changes branch 1/2 (`Q2`/`Q3`) outputs by exact `0.0`."""
    device = _get_device()
    torch.manual_seed(101)

    # Extract 4-layer stack: layers 0, 1, 2 (GDN) + layer 3 (patched LoopAttention)
    layers = nn.ModuleList([copy.deepcopy(qwen35_4b_bf16.model.layers[i]).to(device) for i in range(4)])
    layers[3].self_attn = patch_qwen35_layer(layers[3].self_attn, layer_idx=3, loop_config=_make_loop_cfg(router_type))
    _activate_loop_bridge(layers[3].self_attn, seed=42)
    rotary_emb = qwen35_4b_bf16.model.rotary_emb
    norm = qwen35_4b_bf16.model.norm
    lm_head = qwen35_4b_bf16.lm_head

    s_fork, k_br, m_br = 128, 3, 96
    fb = compute_fork_boundary([s_fork + 8 + 1024, s_fork + 24 + 1024, s_fork + 16 + 1024], tail_window=1024)
    assert fb.s_fork == s_fork
    keep_masks = fb.build_branch_keep_masks(m_br, device=device)

    pre_ids = torch.randint(100, 20000, (1, s_fork), device=device)
    br_ids = torch.randint(100, 20000, (k_br, m_br), device=device)
    br_ids_pert = br_ids.clone()
    # Perturb A1 tokens in branch 0
    br_ids_pert[0, 32:88] = torch.randint(20001, 40000, (56,), device=device)

    def _run_stack(b_ids: torch.Tensor) -> torch.Tensor:
        hp = qwen35_4b_bf16.model.embed_tokens(pre_ids)
        hb = qwen35_4b_bf16.model.embed_tokens(b_ids)
        pe_pre, pe_br, _ = _make_mrope_pair(rotary_emb, hp, hb)
        for layer in layers:
            hp, hb = forward_decoder_layer_prefix_fork(
                layer,
                hp,
                hb,
                prefix_position_embeddings=pe_pre,
                branch_position_embeddings=pe_br,
                branch_keep_mask=keep_masks,
                require_aligned_64=True,
            )
        return lm_head(norm(hb))

    with torch.no_grad():
        logits_orig = _run_stack(br_ids)
        logits_pert = _run_stack(br_ids_pert)

    b0_diff = float((logits_orig[0] - logits_pert[0]).abs().max().item())
    b1_diff = float((logits_orig[1] - logits_pert[1]).abs().max().item())
    b2_diff = float((logits_orig[2] - logits_pert[2]).abs().max().item())
    print(
        f"\n[Gate G0-g1 4L ({router_type})] b0_diff={b0_diff:.4f}, "
        f"b1_diff={b1_diff:.1e} (equal={torch.equal(logits_orig[1], logits_pert[1])}), "
        f"b2_diff={b2_diff:.1e} (equal={torch.equal(logits_orig[2], logits_pert[2])})"
    )
    assert b0_diff > 0.0, "Perturbing branch 0 must change branch 0 logits"
    assert torch.equal(logits_orig[1], logits_pert[1]), f"Sibling cross-talk detected in branch 1: {b1_diff}"
    assert torch.equal(logits_orig[2], logits_pert[2]), f"Sibling cross-talk detected in branch 2: {b2_diff}"


# ---------------------------------------------------------------------------
# Gate G0-g②(a): FP32 (TF32 disabled) Split-vs-Full Equivalence (`<= 1e-5 * max|y|`)
# ---------------------------------------------------------------------------


def test_gate_g0g2a_fp32_gdn_and_loopattn_split_vs_full(qwen35_4b_bf16: Qwen3_5ForCausalLM) -> None:
    """Gate G0-g②a: FP32 (TF32 off) + `torch_chunk_gated_delta_rule` split vs full `<= 1e-5 * max|y|`."""
    device = _get_device()
    torch.manual_seed(202)

    with _disable_tf32():
        # --- 1) Real Layer 0 GDN (both 64-aligned s=128 and unaligned s=100) ---
        gdn_fp32 = copy.deepcopy(qwen35_4b_bf16.model.layers[0].linear_attn).float().to(device)
        d_model = gdn_fp32.hidden_size
        k_br, m_br = 3, 72

        for s_fork in (128, 100):
            hp = torch.randn(1, s_fork, d_model, device=device, dtype=torch.float32, requires_grad=True)
            hb = torch.randn(k_br, m_br, d_model, device=device, dtype=torch.float32, requires_grad=True)
            yp_split, yb_split = forward_gdn_prefix_fork(
                gdn_fp32, hp, hb, use_torch_ref=True, require_aligned_64=(s_fork % 64 == 0)
            )

            hp_ref = hp.detach().clone().requires_grad_(True)
            hb_ref = hb.detach().clone().requires_grad_(True)
            orig_rule = gdn_fp32.chunk_gated_delta_rule
            gdn_fp32.chunk_gated_delta_rule = torch_chunk_gated_delta_rule
            try:
                y_full = gdn_fp32(torch.cat([hp_ref.expand(k_br, -1, -1), hb_ref], dim=1))
            finally:
                gdn_fp32.chunk_gated_delta_rule = orig_rule

            fwd_pre_rel = _rel_max(yp_split.expand(k_br, -1, -1), y_full[:, :s_fork])
            fwd_br_rel = _rel_max(yb_split, y_full[:, s_fork:])
            assert fwd_pre_rel <= 1e-5, f"GDN FP32 s={s_fork} prefix fwd rel err {fwd_pre_rel} > 1e-5"
            assert fwd_br_rel <= 1e-5, f"GDN FP32 s={s_fork} branch fwd rel err {fwd_br_rel} > 1e-5"

            w_b = torch.randn_like(yb_split)
            gdn_fp32.zero_grad()
            (yb_split * w_b).sum().backward()
            gs_hp, gs_hb = hp.grad.clone(), hb.grad.clone()

            gdn_fp32.zero_grad()
            (y_full[:, s_fork:] * w_b).sum().backward()
            gf_hp, gf_hb = hp_ref.grad.clone(), hb_ref.grad.clone()

            bwd_br_rel = _rel_max(gs_hb, gf_hb)
            bwd_pre_rel = _rel_max(gs_hp, gf_hp)
            print(
                f"\n[Gate G0-g2a FP32 GDN L0 s={s_fork}] "
                f"fwd_br_rel={fwd_br_rel:.3e}, bwd_br_rel={bwd_br_rel:.3e}, bwd_pre_rel={bwd_pre_rel:.3e}"
            )
            assert bwd_br_rel <= 1e-5, f"GDN FP32 s={s_fork} branch bwd rel err {bwd_br_rel} > 1e-5"
            assert bwd_pre_rel <= 1e-5, f"GDN FP32 s={s_fork} prefix bwd rel err {bwd_pre_rel} > 1e-5"

        # Negative control: omitting pre-conv 3-token tail produces large error on branch tokens 0..2
        with torch.no_grad():
            hp_nc = torch.randn(1, 128, d_model, device=device, dtype=torch.float32)
            hb_nc = torch.randn(2, 32, d_model, device=device, dtype=torch.float32)
            _, yb_ok = forward_gdn_prefix_fork(gdn_fp32, hp_nc, hb_nc, use_torch_ref=True)
            # Zero out last 3 prefix positions only in conv tail check by feeding zero prefix tail
            mix_br = gdn_fp32.in_proj_qkv(hb_nc).transpose(1, 2)
            mix_pre = gdn_fp32.in_proj_qkv(hp_nc).transpose(1, 2)
            conv_ok = F.silu(
                F.conv1d(
                    torch.cat([mix_pre[:, :, -3:].expand(2, -1, -1), mix_br], dim=-1),
                    gdn_fp32.conv1d.weight,
                    gdn_fp32.conv1d.bias,
                    padding=0,
                    groups=gdn_fp32.conv_dim,
                )
            )
            conv_zero_tail = F.silu(gdn_fp32.conv1d(mix_br)[:, :, :32])
            tail_err_first3 = float((conv_ok[:, :, :3] - conv_zero_tail[:, :, :3]).abs().max().item())
            tail_err_rest = float((conv_ok[:, :, 3:] - conv_zero_tail[:, :, 3:]).abs().max().item())
            assert tail_err_first3 > 0.1, f"Expected large error without pre-conv tail, got {tail_err_first3}"
            assert tail_err_rest == 0.0
            assert torch.isfinite(yb_ok).all()

        # --- 2) Real Layer 3 LoopAttention (`exact_qk` prob_max AND `indexer`) with mixed keep_mask ---
        rotary_fp32 = copy.deepcopy(qwen35_4b_bf16.model.rotary_emb).float().to(device)
        s_fork, k_br, m_br = 128, 3, 96
        keep_br = build_branch_keep_masks(s_fork, [s_fork + 8, s_fork + 24, s_fork + 16], m_br, device=device)
        keep_full = torch.cat(
            [torch.zeros((k_br, s_fork), device=device, dtype=torch.bool), keep_br], dim=1
        )

        for router_type in ("exact_qk", "indexer"):
            base_attn_fp32 = copy.deepcopy(qwen35_4b_bf16.model.layers[3].self_attn).float().to(device)
            loop_fp32 = patch_qwen35_layer(
                base_attn_fp32,
                layer_idx=3,
                loop_config=_make_loop_cfg(router_type=router_type),
            )
            _activate_loop_bridge(loop_fp32, seed=77)

            up = torch.randn(1, s_fork, d_model, device=device, dtype=torch.float32, requires_grad=True)
            ub = torch.randn(k_br, m_br, d_model, device=device, dtype=torch.float32, requires_grad=True)
            pe_pre, pe_br, pe_full = _make_mrope_pair(rotary_fp32, up, ub)

            yp_s, yb_s = forward_loop_attention_prefix_fork(
                loop_fp32,
                up,
                ub,
                prefix_position_embeddings=pe_pre,
                branch_position_embeddings=pe_br,
                branch_keep_mask=keep_br,
            )

            up_r = up.detach().clone().requires_grad_(True)
            ub_r = ub.detach().clone().requires_grad_(True)
            u_full = torch.cat([up_r.expand(k_br, -1, -1), ub_r], dim=1)
            y_full, _ = loop_fp32(
                hidden_states=u_full,
                position_embeddings=pe_full,
                keep_mask=keep_full,
            )

            fwd_pre_rel = _rel_max(yp_s.expand(k_br, -1, -1), y_full[:, :s_fork])
            fwd_br_rel = _rel_max(yb_s, y_full[:, s_fork:])

            w_b = torch.randn_like(yb_s)
            loop_fp32.zero_grad()
            (yb_s * w_b).sum().backward()
            gs_up, gs_ub = up.grad.clone(), ub.grad.clone()

            loop_fp32.zero_grad()
            (y_full[:, s_fork:] * w_b).sum().backward()
            gf_up, gf_ub = up_r.grad.clone(), ub_r.grad.clone()

            bwd_br_rel = _rel_max(gs_ub, gf_ub)
            bwd_pre_rel = _rel_max(gs_up, gf_up)
            print(
                f"[Gate G0-g2a FP32 LoopAttn L3 ({router_type})] "
                f"fwd_pre_rel={fwd_pre_rel:.3e}, fwd_br_rel={fwd_br_rel:.3e}, "
                f"bwd_br_rel={bwd_br_rel:.3e}, bwd_pre_rel={bwd_pre_rel:.3e}"
            )
            assert fwd_pre_rel <= 1e-5, f"LoopAttn ({router_type}) prefix fwd rel err {fwd_pre_rel} > 1e-5"
            assert fwd_br_rel <= 1e-5, f"LoopAttn ({router_type}) branch fwd rel err {fwd_br_rel} > 1e-5"
            assert bwd_br_rel <= 1e-5, f"LoopAttn ({router_type}) branch bwd rel err {bwd_br_rel} > 1e-5"
            assert bwd_pre_rel <= 1e-5, f"LoopAttn ({router_type}) prefix bwd rel err {bwd_pre_rel} > 1e-5"

        # --- 3) Multi-layer stack: Layer 0 (GDN) -> Layer 3 (LoopAttention) FP32 ---
        l0_fp32 = copy.deepcopy(qwen35_4b_bf16.model.layers[0]).float().to(device)
        l3_fp32 = copy.deepcopy(qwen35_4b_bf16.model.layers[3]).float().to(device)
        l3_fp32.self_attn = patch_qwen35_layer(l3_fp32.self_attn, layer_idx=3, loop_config=_make_loop_cfg("exact_qk"))
        _activate_loop_bridge(l3_fp32.self_attn, seed=99)

        hp = torch.randn(1, s_fork, d_model, device=device, dtype=torch.float32, requires_grad=True)
        hb = torch.randn(k_br, m_br, d_model, device=device, dtype=torch.float32, requires_grad=True)
        pe_pre, pe_br, pe_full = _make_mrope_pair(rotary_fp32, hp, hb)

        hp1, hb1 = forward_decoder_layer_prefix_fork(l0_fp32, hp, hb, pe_pre, pe_br, use_torch_ref=True)
        hp2, hb2 = forward_decoder_layer_prefix_fork(
            l3_fp32, hp1, hb1, pe_pre, pe_br, branch_keep_mask=keep_br, use_torch_ref=True
        )

        hp_r = hp.detach().clone().requires_grad_(True)
        hb_r = hb.detach().clone().requires_grad_(True)
        hf0 = torch.cat([hp_r.expand(k_br, -1, -1), hb_r], dim=1)
        orig_rule = l0_fp32.linear_attn.chunk_gated_delta_rule
        l0_fp32.linear_attn.chunk_gated_delta_rule = torch_chunk_gated_delta_rule
        try:
            hf1 = l0_fp32(hf0, position_embeddings=pe_full, attention_mask=None)
        finally:
            l0_fp32.linear_attn.chunk_gated_delta_rule = orig_rule
        hf2 = l3_fp32(hf1, position_embeddings=pe_full, attention_mask=None, keep_mask=keep_full)

        stack_fwd_rel = _rel_max(hb2, hf2[:, s_fork:])
        w_s = torch.randn_like(hb2)
        l0_fp32.zero_grad()
        l3_fp32.zero_grad()
        (hb2 * w_s).sum().backward()
        gs_hp, gs_hb = hp.grad.clone(), hb.grad.clone()

        l0_fp32.zero_grad()
        l3_fp32.zero_grad()
        (hf2[:, s_fork:] * w_s).sum().backward()
        gf_hp, gf_hb = hp_r.grad.clone(), hb_r.grad.clone()

        stack_bwd_br = _rel_max(gs_hb, gf_hb)
        stack_bwd_pre = _rel_max(gs_hp, gf_hp)
        print(
            f"[Gate G0-g2a FP32 2L Stack (GDN L0 -> LoopAttn L3)] "
            f"fwd_br_rel={stack_fwd_rel:.3e}, bwd_br_rel={stack_bwd_br:.3e}, bwd_pre_rel={stack_bwd_pre:.3e}"
        )
        assert stack_fwd_rel <= 1e-5, f"Multi-layer FP32 fwd rel err {stack_fwd_rel} > 1e-5"
        assert stack_bwd_br <= 1e-5, f"Multi-layer FP32 bwd branch rel err {stack_bwd_br} > 1e-5"
        assert stack_bwd_pre <= 1e-5, f"Multi-layer FP32 bwd prefix rel err {stack_bwd_pre} > 1e-5"


# ---------------------------------------------------------------------------
# Gate G0-g②(b): BF16 Production `fla 0.5.0` at `s_fork % 64 == 0`
# ---------------------------------------------------------------------------


def test_gate_g0g2b_bf16_fla_production_equivalence(qwen35_4b_bf16: Qwen3_5ForCausalLM) -> None:
    """Gate G0-g②b: BF16 `fla 0.5.0` at `s_fork % 64 == 0`:
    - Branch forward output bitwise equal (`0.0`, `torch.equal`)
    - Branch input grad bitwise equal (`0.0`, `torch.equal`)
    - Prefix input grad rel error `<= 1e-2`
    - Every parameter grad rel error `<= 2e-2`
    """
    device = _get_device()
    torch.manual_seed(303)

    gdn = copy.deepcopy(qwen35_4b_bf16.model.layers[0].linear_attn).to(device=device, dtype=torch.bfloat16)
    gdn.train()
    d_model = gdn.hidden_size
    s_fork, k_br, m_br = 256, 4, 96
    assert s_fork % 64 == 0

    hp = torch.randn(1, s_fork, d_model, device=device, dtype=torch.bfloat16, requires_grad=True)
    hb = torch.randn(k_br, m_br, d_model, device=device, dtype=torch.bfloat16, requires_grad=True)
    yp_s, yb_s = forward_gdn_prefix_fork(gdn, hp, hb, use_torch_ref=False, require_aligned_64=True)

    hp_r = hp.detach().clone().requires_grad_(True)
    hb_r = hb.detach().clone().requires_grad_(True)
    y_full = gdn(torch.cat([hp_r.expand(k_br, -1, -1), hb_r], dim=1))
    yb_f = y_full[:, s_fork:]

    fwd_diff = float((yb_s - yb_f).abs().max().item())
    fwd_eq = torch.equal(yb_s, yb_f)
    pre_fwd_eq = torch.equal(yp_s.expand(k_br, -1, -1), y_full[:, :s_fork])

    # Branch-only weighted loss (strictest test for prefix grad error)
    w_b = torch.randn_like(yb_s)
    gdn.zero_grad()
    (yb_s * w_b).sum().backward()
    gs_hp, gs_hb = hp.grad.clone(), hb.grad.clone()
    gs_params = {n: p.grad.clone() for n, p in gdn.named_parameters() if p.grad is not None}

    gdn.zero_grad()
    (yb_f * w_b).sum().backward()
    gf_hp, gf_hb = hp_r.grad.clone(), hb_r.grad.clone()
    gf_params = {n: p.grad.clone() for n, p in gdn.named_parameters() if p.grad is not None}

    bwd_br_eq = torch.equal(gs_hb, gf_hb)
    bwd_br_diff = float((gs_hb - gf_hb).abs().max().item())
    prefix_rel_l2 = _rel_l2(gs_hp, gf_hp)
    param_rel_errs = {n: _rel_l2(gs_params[n], gf_params[n]) for n in gs_params}
    max_param_name = max(param_rel_errs, key=param_rel_errs.get)
    max_param_rel = param_rel_errs[max_param_name]

    print(
        f"\n[Gate G0-g2b BF16 fla L0 s={s_fork}] "
        f"fwd_br_eq={fwd_eq} (diff={fwd_diff:.1e}), fwd_pre_eq={pre_fwd_eq}, "
        f"bwd_br_eq={bwd_br_eq} (diff={bwd_br_diff:.1e}), "
        f"prefix_grad_rel_l2={prefix_rel_l2:.4e}, "
        f"max_param_grad_rel_l2={max_param_rel:.4e} ({max_param_name})"
    )

    assert fwd_eq, f"BF16 fla branch forward not bitwise equal: max_diff={fwd_diff}"
    assert bwd_br_eq, f"BF16 fla branch input grad not bitwise equal: max_diff={bwd_br_diff}"
    assert prefix_rel_l2 <= 1e-2, f"BF16 prefix input grad rel error {prefix_rel_l2:.4e} > 1e-2"
    assert max_param_rel <= 2e-2, f"BF16 param grad ({max_param_name}) rel error {max_param_rel:.4e} > 2e-2"

    # Also verify LoopAttention Layer 3 in BF16 split vs full at s_fork=128
    loop_bf16 = patch_qwen35_layer(
        copy.deepcopy(qwen35_4b_bf16.model.layers[3].self_attn).to(device=device, dtype=torch.bfloat16),
        layer_idx=3,
        loop_config=_make_loop_cfg("exact_qk"),
    )
    _activate_loop_bridge(loop_bf16, seed=55)
    s_l3, k_l3, m_l3 = 128, 3, 96
    keep_br = build_branch_keep_masks(s_l3, [s_l3 + 8, s_l3 + 24, s_l3 + 16], m_l3, device=device)
    keep_full = torch.cat([torch.zeros((k_l3, s_l3), device=device, dtype=torch.bool), keep_br], dim=1)

    up = torch.randn(1, s_l3, d_model, device=device, dtype=torch.bfloat16, requires_grad=True)
    ub = torch.randn(k_l3, m_l3, d_model, device=device, dtype=torch.bfloat16, requires_grad=True)
    pe_pre, pe_br, pe_full = _make_mrope_pair(qwen35_4b_bf16.model.rotary_emb, up, ub)

    _, yb_l3_s = forward_loop_attention_prefix_fork(
        loop_bf16, up, ub, pe_pre, pe_br, branch_keep_mask=keep_br
    )
    up_r = up.detach().clone().requires_grad_(True)
    ub_r = ub.detach().clone().requires_grad_(True)
    y_l3_f, _ = loop_bf16(
        torch.cat([up_r.expand(k_l3, -1, -1), ub_r], dim=1),
        position_embeddings=pe_full,
        keep_mask=keep_full,
    )
    l3_fwd_eq = torch.equal(yb_l3_s, y_l3_f[:, s_l3:])
    l3_fwd_rel = _rel_l2(yb_l3_s, y_l3_f[:, s_l3:])
    w_l3 = torch.randn_like(yb_l3_s)
    loop_bf16.zero_grad()
    (yb_l3_s * w_l3).sum().backward()
    l3_gs_up, l3_gs_ub = up.grad.clone(), ub.grad.clone()
    l3_gs_params = {n: p.grad.clone() for n, p in loop_bf16.named_parameters() if p.grad is not None}
    loop_bf16.zero_grad()
    (y_l3_f[:, s_l3:] * w_l3).sum().backward()
    l3_gf_params = {n: p.grad.clone() for n, p in loop_bf16.named_parameters() if p.grad is not None}
    l3_bwd_br_eq = torch.equal(l3_gs_ub, ub_r.grad)
    l3_bwd_br_rel = _rel_l2(l3_gs_ub, ub_r.grad)
    l3_bwd_pre_rel = _rel_l2(l3_gs_up, up_r.grad)
    l3_param_errs = {n: _rel_l2(l3_gs_params[n], l3_gf_params[n]) for n in l3_gs_params}
    l3_max_pname = max(l3_param_errs, key=l3_param_errs.get)
    l3_max_prel = l3_param_errs[l3_max_pname]
    print(
        f"[Gate G0-g2b BF16 LoopAttn L3 s={s_l3}] "
        f"fwd_br_eq={l3_fwd_eq} (rel_l2={l3_fwd_rel:.4e}), "
        f"bwd_br_eq={l3_bwd_br_eq} (rel_l2={l3_bwd_br_rel:.4e}), "
        f"bwd_pre_rel_l2={l3_bwd_pre_rel:.4e}, "
        f"max_param_grad_rel_l2={l3_max_prel:.4e} ({l3_max_pname})"
    )
    assert l3_fwd_eq, f"BF16 LoopAttn branch fwd not bitwise equal: rel_l2={l3_fwd_rel:.4e}"
    assert l3_bwd_br_eq, f"BF16 LoopAttn branch bwd not bitwise equal: rel_l2={l3_bwd_br_rel:.4e}"
    assert l3_bwd_pre_rel <= 1e-2, f"BF16 LoopAttn prefix bwd rel err {l3_bwd_pre_rel:.4e} > 1e-2"
    assert l3_max_prel <= 2e-2, f"BF16 LoopAttn param grad ({l3_max_pname}) rel err {l3_max_prel:.4e} > 2e-2"


# ---------------------------------------------------------------------------
# Gate G0-g③: Differentiable Prefix Gradient Flow & Non-Reentrant Checkpointing
# ---------------------------------------------------------------------------


def test_gate_g0g3_differentiable_prefix_grad_and_checkpointing(qwen35_4b_bf16: Qwen3_5ForCausalLM) -> None:
    """Gate G0-g③: Branch-only loss gives non-zero finite grads on prefix W_K, W_V and GDN params,
    and works identically under `checkpoint(..., use_reentrant=False)` and `PrefixForkLayer`.
    """
    device = _get_device()
    torch.manual_seed(404)

    s_fork, k_br, m_br = 128, 3, 96
    d_model = qwen35_4b_bf16.config.hidden_size
    keep_br = build_branch_keep_masks(s_fork, [s_fork + 8, s_fork + 24, s_fork + 16], m_br, device=device)

    # --- 1) Isolated prefix W_K, W_V gradient flow on Layer 3 LoopAttention ---
    loop_l3 = patch_qwen35_layer(
        copy.deepcopy(qwen35_4b_bf16.model.layers[3].self_attn).to(device=device, dtype=torch.bfloat16),
        layer_idx=3,
        loop_config=_make_loop_cfg("exact_qk"),
    )
    _activate_loop_bridge(loop_l3, seed=11)

    # Track grads arriving specifically at the PREFIX invocation of k_proj and v_proj
    k_pre_grads: list[torch.Tensor] = []
    v_pre_grads: list[torch.Tensor] = []
    call_counter = {"k": 0, "v": 0}

    def _k_hook(_mod, _inp, out):
        if call_counter["k"] == 0:  # First call inside forward_loop_attention_prefix_fork is prefix!
            out.register_hook(lambda g: k_pre_grads.append(g.detach().clone()))
        call_counter["k"] += 1

    def _v_hook(_mod, _inp, out):
        if call_counter["v"] == 0:
            out.register_hook(lambda g: v_pre_grads.append(g.detach().clone()))
        call_counter["v"] += 1

    hk = loop_l3.k_proj.register_forward_hook(_k_hook)
    hv = loop_l3.v_proj.register_forward_hook(_v_hook)
    try:
        up = torch.randn(1, s_fork, d_model, device=device, dtype=torch.bfloat16, requires_grad=True)
        ub = torch.randn(k_br, m_br, d_model, device=device, dtype=torch.bfloat16, requires_grad=True)
        pe_pre, pe_br, _ = _make_mrope_pair(qwen35_4b_bf16.model.rotary_emb, up, ub)
        _, yb = forward_loop_attention_prefix_fork(loop_l3, up, ub, pe_pre, pe_br, branch_keep_mask=keep_br)
        loop_l3.zero_grad()
        (yb.float().pow(2).mean()).backward()
    finally:
        hk.remove()
        hv.remove()

    assert len(k_pre_grads) == 1 and len(v_pre_grads) == 1
    k_pre_grad_max = _assert_finite_nonzero(k_pre_grads[0], "L3 prefix k_proj output grad")
    v_pre_grad_max = _assert_finite_nonzero(v_pre_grads[0], "L3 prefix v_proj output grad")
    up_grad_max = _assert_finite_nonzero(up.grad, "L3 h_prefix.grad")
    wk_grad_max = _assert_finite_nonzero(loop_l3.k_proj.weight.grad, "L3 W_K.grad")
    wv_grad_max = _assert_finite_nonzero(loop_l3.v_proj.weight.grad, "L3 W_V.grad")
    print(
        f"\n[Gate G0-g3 L3 LoopAttn prefix flow] "
        f"k_pre_out_grad={k_pre_grad_max:.3e}, v_pre_out_grad={v_pre_grad_max:.3e}, "
        f"h_prefix_grad={up_grad_max:.3e}, W_K_grad={wk_grad_max:.3e}, W_V_grad={wv_grad_max:.3e}"
    )

    # --- 2) Isolated prefix gradient flow through Layer 0 GDN parameters ---
    gdn_l0 = copy.deepcopy(qwen35_4b_bf16.model.layers[0].linear_attn).to(device=device, dtype=torch.bfloat16)
    gdn_pre_grads: dict[str, list[torch.Tensor]] = {"qkv": [], "a": [], "b": [], "conv": []}
    gdn_calls = {"qkv": 0, "a": 0, "b": 0, "conv": 0}

    def _make_prefix_hook(key: str):
        def _hook(_mod, _inp, out):
            if gdn_calls[key] == 0:
                out.register_hook(lambda g: gdn_pre_grads[key].append(g.detach().clone()))
            gdn_calls[key] += 1
        return _hook

    hooks = [
        gdn_l0.in_proj_qkv.register_forward_hook(_make_prefix_hook("qkv")),
        gdn_l0.in_proj_a.register_forward_hook(_make_prefix_hook("a")),
        gdn_l0.in_proj_b.register_forward_hook(_make_prefix_hook("b")),
        gdn_l0.conv1d.register_forward_hook(_make_prefix_hook("conv")),
    ]
    try:
        hp0 = torch.randn(1, s_fork, d_model, device=device, dtype=torch.bfloat16, requires_grad=True)
        hb0 = torch.randn(k_br, m_br, d_model, device=device, dtype=torch.bfloat16, requires_grad=True)
        _, yb0 = forward_gdn_prefix_fork(gdn_l0, hp0, hb0, require_aligned_64=True)
        gdn_l0.zero_grad()
        (yb0.float().pow(2).mean()).backward()
    finally:
        for h in hooks:
            h.remove()

    gdn_hp_max = _assert_finite_nonzero(hp0.grad, "L0 GDN h_prefix.grad")
    for key in ("qkv", "a", "b", "conv"):
        assert len(gdn_pre_grads[key]) == 1
        _assert_finite_nonzero(gdn_pre_grads[key][0], f"L0 GDN prefix {key} output grad")
    for pname in (
        "in_proj_qkv.weight",
        "in_proj_z.weight",
        "in_proj_b.weight",
        "in_proj_a.weight",
        "conv1d.weight",
        "A_log",
        "dt_bias",
        "norm.weight",
        "out_proj.weight",
    ):
        param = dict(gdn_l0.named_parameters())[pname]
        _assert_finite_nonzero(param.grad, f"L0 GDN {pname}.grad")
    print(
        f"[Gate G0-g3 L0 GDN prefix flow] h_prefix_grad={gdn_hp_max:.3e}, "
        f"pre_qkv={gdn_pre_grads['qkv'][0].float().abs().max().item():.3e}, "
        f"pre_a={gdn_pre_grads['a'][0].float().abs().max().item():.3e}, "
        f"pre_b={gdn_pre_grads['b'][0].float().abs().max().item():.3e}, "
        f"pre_conv={gdn_pre_grads['conv'][0].float().abs().max().item():.3e}, all 9 GDN param grads > 0"
    )

    # --- 3) Multi-layer stack (Layers 0..3) with checkpoint(..., use_reentrant=False) & PrefixForkLayer ---
    class _MiniStackModel(nn.Module):
        def __init__(self, base: Qwen3_5ForCausalLM, wrap_fsdp_layer: bool) -> None:
            super().__init__()
            self.embed_tokens = copy.deepcopy(base.model.embed_tokens)
            self.rotary_emb = copy.deepcopy(base.model.rotary_emb)
            self.norm = copy.deepcopy(base.model.norm)
            raw_layers = [copy.deepcopy(base.model.layers[i]) for i in range(4)]
            raw_layers[3].self_attn = patch_qwen35_layer(
                raw_layers[3].self_attn, layer_idx=3, loop_config=_make_loop_cfg("exact_qk")
            )
            _activate_loop_bridge(raw_layers[3].self_attn, seed=19)
            self.layers = nn.ModuleList(
                [PrefixForkLayer(lyr) if wrap_fsdp_layer else lyr for lyr in raw_layers]
            )

    mini_no_ckpt = _MiniStackModel(qwen35_4b_bf16, wrap_fsdp_layer=False).to(device=device, dtype=torch.bfloat16)
    mini_ckpt = _MiniStackModel(qwen35_4b_bf16, wrap_fsdp_layer=True).to(device=device, dtype=torch.bfloat16)
    # Sync weights cleanly between unwrapped and PrefixForkLayer-wrapped copies
    with torch.no_grad():
        for i in range(4):
            mini_ckpt.layers[i].layer.load_state_dict(mini_no_ckpt.layers[i].state_dict())

    hp_in = torch.randn(1, s_fork, d_model, device=device, dtype=torch.bfloat16, requires_grad=True)
    hb_in = torch.randn(k_br, m_br, d_model, device=device, dtype=torch.bfloat16, requires_grad=True)

    out_plain = forward_prefix_fork(
        mini_no_ckpt,
        prefix_embeds=hp_in,
        branch_embeds=hb_in,
        branch_keep_masks=keep_br,
        gradient_checkpointing=False,
        compute_logits=False,
    )
    mini_no_ckpt.zero_grad()
    loss_plain = out_plain.branch_hidden_states.float().pow(2).mean()
    loss_plain.backward()
    g_plain_hp = hp_in.grad.clone()
    g_plain_hb = hb_in.grad.clone()

    hp_ck = hp_in.detach().clone().requires_grad_(True)
    hb_ck = hb_in.detach().clone().requires_grad_(True)
    out_ck = forward_prefix_fork(
        mini_ckpt,
        prefix_embeds=hp_ck,
        branch_embeds=hb_ck,
        branch_keep_masks=keep_br,
        gradient_checkpointing=True,
        compute_logits=False,
    )
    mini_ckpt.zero_grad()
    loss_ck = out_ck.branch_hidden_states.float().pow(2).mean()
    loss_ck.backward()
    g_ck_hp = hp_ck.grad.clone()
    g_ck_hb = hb_ck.grad.clone()

    assert torch.equal(out_plain.branch_hidden_states, out_ck.branch_hidden_states)
    assert _rel_l2(g_plain_hp, g_ck_hp) <= 1e-4
    assert _rel_l2(g_plain_hb, g_ck_hb) <= 1e-4
    _assert_finite_nonzero(g_ck_hp, "4L ckpt h_prefix.grad")
    _assert_finite_nonzero(mini_ckpt.layers[0].layer.linear_attn.in_proj_qkv.weight.grad, "4L ckpt L0 GDN qkv")
    _assert_finite_nonzero(mini_ckpt.layers[0].layer.linear_attn.conv1d.weight.grad, "4L ckpt L0 GDN conv1d")
    _assert_finite_nonzero(mini_ckpt.layers[0].layer.linear_attn.A_log.grad, "4L ckpt L0 GDN A_log")
    _assert_finite_nonzero(mini_ckpt.layers[0].layer.linear_attn.dt_bias.grad, "4L ckpt L0 GDN dt_bias")
    _assert_finite_nonzero(mini_ckpt.layers[3].layer.self_attn.k_proj.weight.grad, "4L ckpt L3 W_K")
    _assert_finite_nonzero(mini_ckpt.layers[3].layer.self_attn.v_proj.weight.grad, "4L ckpt L3 W_V")

    # Verify non-reentrant checkpoint works even when input activations do NOT require grad (frozen embeddings)
    mini_ckpt.zero_grad()
    out_frozen = forward_prefix_fork(
        mini_ckpt,
        prefix_embeds=hp_in.detach(),
        branch_embeds=hb_in.detach(),
        branch_keep_masks=keep_br,
        gradient_checkpointing=True,
        compute_logits=False,
    )
    out_frozen.branch_hidden_states.float().pow(2).mean().backward()
    _assert_finite_nonzero(mini_ckpt.layers[0].layer.linear_attn.in_proj_qkv.weight.grad, "frozen-embed L0 qkv")
    _assert_finite_nonzero(mini_ckpt.layers[3].layer.self_attn.k_proj.weight.grad, "frozen-embed L3 W_K")
    print(
        f"[Gate G0-g3 4L ckpt(use_reentrant=False)] "
        f"fwd_eq=True, hp_grad_diff={_rel_l2(g_plain_hp, g_ck_hp):.2e}, "
        f"hb_grad_diff={_rel_l2(g_plain_hb, g_ck_hb):.2e}, frozen_embed_ckpt=PASS"
    )


# ---------------------------------------------------------------------------
# Full 32-Layer Patched `Qwen/Qwen3.5-4B` Smoke Test (Forward + Checkpointed Backward + G0-g①)
# ---------------------------------------------------------------------------


def test_full_32layer_qwen35_4b_patched_prefix_fork_smoke() -> None:
    """Full 32-layer `Qwen/Qwen3.5-4B` (24 GDN + 8 LoopAttention) prefix-forking smoke test:
    verifies G0-g① zero cross-talk across all 32 layers AND checkpointed backward across all 32 layers.
    """
    device = _get_device()
    torch.manual_seed(505)

    model = Qwen3_5ForCausalLM.from_pretrained(
        MODEL_ID,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="eager",
    ).to(device)
    patched_indices = patch_qwen35_model(model, loop_config=_make_loop_cfg("exact_qk"))
    assert patched_indices == [3, 7, 11, 15, 19, 23, 27, 31]
    for idx in patched_indices:
        _activate_loop_bridge(model.model.layers[idx].self_attn, seed=100 + idx)

    s_fork, k_br, m_br = 128, 3, 96
    fb = compute_fork_boundary([s_fork + 8 + 1024, s_fork + 24 + 1024, s_fork + 16 + 1024], tail_window=1024)
    assert fb.s_fork == s_fork
    keep_masks = fb.build_branch_keep_masks(m_br, device=device)

    pre_ids = torch.randint(100, 15000, (1, s_fork), device=device)
    br_ids = torch.randint(15001, 30000, (k_br, m_br), device=device)
    br_ids_pert = br_ids.clone()
    br_ids_pert[0, 20:80] = torch.randint(30001, 45000, (60,), device=device)

    # 1) Gate G0-g① across ALL 32 layers (24 GDN + 8 LoopAttention + norm + lm_head)
    model.eval()
    with torch.no_grad():
        out_a = forward_prefix_fork(
            model, pre_ids, br_ids, keep_masks, gradient_checkpointing=False, compute_logits=True
        )
        out_b = forward_prefix_fork(
            model, pre_ids, br_ids_pert, keep_masks, gradient_checkpointing=False, compute_logits=True
        )

    assert out_a.branch_logits is not None
    assert out_a.branch_logits.shape == (k_br, m_br, model.config.vocab_size)
    assert torch.isfinite(out_a.branch_logits).all()
    b0_diff = float((out_a.branch_logits[0] - out_b.branch_logits[0]).abs().max().item())
    assert b0_diff > 0.0
    assert torch.equal(out_a.branch_logits[1], out_b.branch_logits[1]), "32L sibling cross-talk in branch 1!"
    assert torch.equal(out_a.branch_logits[2], out_b.branch_logits[2]), "32L sibling cross-talk in branch 2!"

    # 2) Full 32-layer checkpointed backward from branch-only CE loss
    model.train()
    model.zero_grad(set_to_none=True)
    out_tr = forward_prefix_fork(
        model,
        pre_ids,
        br_ids,
        keep_masks,
        gradient_checkpointing=True,
        compute_logits=True,
    )
    assert out_tr.branch_logits is not None
    # Next-token CE strictly on branch tokens
    targets = torch.randint(0, model.config.vocab_size, (k_br, m_br), device=device)
    loss = F.cross_entropy(out_tr.branch_logits.float().reshape(-1, model.config.vocab_size), targets.reshape(-1))
    assert torch.isfinite(loss)
    loss.backward()

    # Check gradients flow all the way to layer 0 GDN, layer 31 LoopAttention, and prefix tokens in embed_tokens
    l0_qkv_grad = _assert_finite_nonzero(model.model.layers[0].linear_attn.in_proj_qkv.weight.grad, "32L L0 GDN qkv")
    l0_conv_grad = _assert_finite_nonzero(model.model.layers[0].linear_attn.conv1d.weight.grad, "32L L0 GDN conv1d")
    l31_wk_grad = _assert_finite_nonzero(model.model.layers[31].self_attn.k_proj.weight.grad, "32L L31 LoopAttn W_K")
    l31_wv_grad = _assert_finite_nonzero(model.model.layers[31].self_attn.v_proj.weight.grad, "32L L31 LoopAttn W_V")
    l31_bq_grad = _assert_finite_nonzero(
        model.model.layers[31].self_attn.bridge_Bq.weight.grad, "32L L31 LoopAttn bridge_Bq"
    )
    # Prefix token IDs are disjoint from branch token IDs ([100..15000] vs [15001..30000]) -> direct proof!
    emb_grad = model.model.embed_tokens.weight.grad
    assert emb_grad is not None and torch.isfinite(emb_grad).all()
    prefix_tok_grad_max = float(emb_grad[pre_ids.unique()].float().abs().max().item())
    assert prefix_tok_grad_max > 0.0, "Prefix token embeddings received zero gradient from branch CE loss!"

    print(
        f"\n[Full 32L Qwen3.5-4B Patched Smoke] G0-g1 b0_diff={b0_diff:.3f} b1/b2_eq=True | "
        f"ckpt_bwd loss={loss.item():.3f}, L0_qkv={l0_qkv_grad:.2e}, L0_conv={l0_conv_grad:.2e}, "
        f"L31_WK={l31_wk_grad:.2e}, L31_WV={l31_wv_grad:.2e}, L31_Bq={l31_bq_grad:.2e}, "
        f"prefix_embed_grad={prefix_tok_grad_max:.2e}"
    )

    del model
    torch.cuda.empty_cache()


def test_prefix_fork_padded_branches_native_attn_and_alignment_guard(
    qwen35_4b_bf16: Qwen3_5ForCausalLM,
) -> None:
    """Verify unequal right-padded branches, native `Qwen3_5Attention` (4L/8L hybrid), and 64-align guard."""
    device = _get_device()
    torch.manual_seed(606)

    with _disable_tf32():
        l0_fp32 = copy.deepcopy(qwen35_4b_bf16.model.layers[0]).float().to(device)
        l3_native = copy.deepcopy(qwen35_4b_bf16.model.layers[3]).float().to(device)
        rotary_fp32 = copy.deepcopy(qwen35_4b_bf16.model.rotary_emb).float().to(device)
        d_model = l0_fp32.hidden_size

        # 64-alignment guard rejects s_fork=100 when require_aligned_64=True
        with pytest.raises(ValueError, match="divisible by 64"):
            forward_gdn_prefix_fork(
                l0_fp32.linear_attn,
                torch.randn(1, 100, d_model, device=device),
                torch.randn(2, 16, d_model, device=device),
                use_torch_ref=True,
                require_aligned_64=True,
            )

        # Unequal branch lengths: branch 0 has 48 valid tokens + 16 pad; branch 1 has 64 valid tokens
        s_fork, k_br, m_br = 128, 2, 64
        hp = torch.randn(1, s_fork, d_model, device=device, dtype=torch.float32)
        hb = torch.randn(k_br, m_br, d_model, device=device, dtype=torch.float32)
        br_mask = torch.ones((k_br, m_br), device=device, dtype=torch.bool)
        br_mask[0, 48:] = False
        pe_pre, pe_br, pe_full = _make_mrope_pair(rotary_fp32, hp, hb)

        with torch.no_grad():
            hp1, hb1 = forward_decoder_layer_prefix_fork(
                l0_fp32, hp, hb, pe_pre, pe_br, branch_attention_mask=br_mask, use_torch_ref=True
            )
            _, hb2 = forward_decoder_layer_prefix_fork(
                l3_native, hp1, hb1, pe_pre, pe_br, branch_attention_mask=br_mask, use_torch_ref=True
            )

            # Reference: run branch 0 unpadded at exact length s_fork + 48
            orig_rule = l0_fp32.linear_attn.chunk_gated_delta_rule
            l0_fp32.linear_attn.chunk_gated_delta_rule = torch_chunk_gated_delta_rule
            try:
                hf0_b0 = torch.cat([hp, hb[0:1, :48]], dim=1)
                pe_b0 = (pe_full[0][0:1, : s_fork + 48], pe_full[1][0:1, : s_fork + 48])
                hf1_b0 = l0_fp32(hf0_b0, position_embeddings=pe_b0, attention_mask=None)
                q_p = torch.arange(s_fork + 48, device=device)
                c4d = torch.zeros((1, 1, s_fork + 48, s_fork + 48), device=device, dtype=torch.float32)
                c4d.masked_fill_(q_p.unsqueeze(0) > q_p.unsqueeze(1), float("-inf"))
                hf2_b0 = l3_native(hf1_b0, position_embeddings=pe_b0, attention_mask=c4d)
            finally:
                l0_fp32.linear_attn.chunk_gated_delta_rule = orig_rule

        valid_rel = _rel_max(hb2[0:1, :48], hf2_b0[:, s_fork:])
        print(f"\n[Padded Branch + Native Qwen3_5Attention FP32] valid_tokens_rel={valid_rel:.3e}")
        assert valid_rel <= 1e-5, f"Padded branch native attention rel err {valid_rel} > 1e-5"

