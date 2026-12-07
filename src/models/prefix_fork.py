"""Pure functional 64-aligned prefix-state forking for Qwen3.5 + LoopAttention (`v1.2-prog`).

Implements `Code Gate 0.5` / `Gate G0-g` prefix-state forking without HuggingFace
`DynamicCache` or any inplace `copy_` mutations, ensuring full compatibility with
PyTorch autograd, `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)`,
and `FSDP2 (fully_shard)`.

Key invariants (`agent_notes/08_p2_master_plan.md` §1.2, `06_systems_and_kernels_spec.md` §1.2):
1. `compute_fork_boundary`:
   - Per-branch blind-tail start: `s_k = align4_floor(max(68, N_prompt_k - tail_window))`
   - Shared fork point: `s_fork = align64_floor(min_k s_k)` (`s_fork % 64 == 0` for
     bitwise-exact BF16 `fla` 0.5.0 chunk-boundary equivalence).
2. 24 `Qwen3_5GatedDeltaNet` layers:
   - Prefix `[1, s_fork, d]` runs projections, causal 4-tap conv1d (capturing pre-conv
     `mixed_qkv[..., -(conv_kernel_size - 1):]`), and `chunk_gated_delta_rule(..., output_final_state=True)`.
   - Branches `[K, M, d]` prepend `prefix_mixed_qkv[..., -3:].expand(K, -1, -1)` before
     branch `mixed_qkv` for valid depthwise `F.conv1d(..., padding=0)` + SiLU, and pass
     `final_state.expand(K, -1, -1, -1).contiguous()` as `initial_state` (with optional
     `use_torch_ref=True` using `torch_chunk_gated_delta_rule` for FP32 Gate G0-g②a).
3. 8 Global Attention (`LoopAttention` or native `Qwen3_5Attention`) layers:
   - Prefix `[1, s_fork, d]` runs once (`T=1`, `keep_mask=False`), extracting differentiable
     `(k_pre, v_pre)` `[1, H_kv, s_fork, d_h]` (and `k_blocks_I_pre` in indexer mode).
   - Branches `[K, M, d]` (`[doc[s_fork:], Q_k, A_k]`) run with logical positions
     `q_pos = s_fork + j`, per-branch `keep_mask` (`False` on `[s_fork, s_k)`, `True` on
     `[s_k, N_k)`), and virtual per-branch KV `[prefix; branch_k]` with zero sibling cross-talk.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NamedTuple, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5Attention,
    Qwen3_5GatedDeltaNet,
    Qwen3_5RMSNormGated,
    apply_rotary_pos_emb,
    eager_attention_forward,
    torch_chunk_gated_delta_rule,
)

from src.models.loop_attention import LoopAttention


class ForkBoundary(NamedTuple):
    """64-aligned shared prefix fork boundary and per-branch blind-tail starts."""

    s_fork: int
    s_k: tuple[int, ...]

    def build_branch_keep_masks(
        self,
        branch_seq_len: int,
        *,
        branch_attention_mask: torch.Tensor | None = None,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        """Build `[K, branch_seq_len]` bool `keep_mask`: `False` on `[s_fork, s_k)`, `True` on `[s_k, N_k)`."""
        return build_branch_keep_masks(
            s_fork=self.s_fork,
            branch_s_k=self.s_k,
            branch_seq_len=branch_seq_len,
            branch_attention_mask=branch_attention_mask,
            device=device,
        )


def compute_fork_boundary(
    branch_prompt_lens: Sequence[int],
    tail_window: int = 1024,
    *,
    min_prefix_len: int = 68,
    r_block: int = 4,
    chunk_align: int = 64,
) -> ForkBoundary:
    """Compute per-branch blind-tail starts `s_k` and 64-aligned shared `s_fork`.

    For each branch prompt length `N_prompt_k`:
        `s_k = align_r_floor(max(min_prefix_len, N_prompt_k - tail_window))`
        (clamped to `<= N_prompt_k` only if `N_prompt_k < min_prefix_len`)
    And across all branches:
        `s_fork = align_chunk_floor(min_k s_k)`

    Args:
        branch_prompt_lens: Prompt token lengths `[N_prompt_0, ..., N_prompt_{K-1}]`.
        tail_window: Unified blind tail window length (default `1024`).
        min_prefix_len: Minimum prefix length before multi-round looping (default `68 = n_sink(4) + w_local(64)`).
        r_block: Microblock alignment for `s_k` (default `4`).
        chunk_align: Chunk alignment for `s_fork` (default `64`, matching `fla` GDN chunk size).

    Returns:
        `ForkBoundary(s_fork, s_k)` where `s_fork % chunk_align == 0` and `s_fork <= min(s_k)`.
    """
    if len(branch_prompt_lens) == 0:
        raise ValueError("branch_prompt_lens must be non-empty")
    if tail_window < 0:
        raise ValueError(f"tail_window must be >= 0, got {tail_window}")
    if min_prefix_len < 0:
        raise ValueError(f"min_prefix_len must be >= 0, got {min_prefix_len}")
    if r_block <= 0:
        raise ValueError(f"r_block must be positive, got {r_block}")
    if chunk_align <= 0 or (chunk_align % r_block != 0):
        raise ValueError(f"chunk_align ({chunk_align}) must be positive and divisible by r_block ({r_block})")

    s_k_list: list[int] = []
    for idx, n_prompt in enumerate(branch_prompt_lens):
        n_int = int(n_prompt)
        if n_int < 0:
            raise ValueError(f"branch_prompt_lens[{idx}] must be >= 0, got {n_int}")
        raw_s = max(min_prefix_len, n_int - tail_window)
        if n_int < min_prefix_len:
            raw_s = min(raw_s, n_int)
        s_k_i = (raw_s // r_block) * r_block
        s_k_list.append(s_k_i)

    s_fork = (min(s_k_list) // chunk_align) * chunk_align
    return ForkBoundary(s_fork=s_fork, s_k=tuple(s_k_list))


def build_branch_keep_masks(
    s_fork: int,
    branch_s_k: Sequence[int],
    branch_seq_len: int,
    *,
    branch_attention_mask: torch.Tensor | None = None,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Build `[K, M]` boolean `keep_mask` for branches starting at logical position `s_fork`.

    Branch token `j in [0, M)` has global position `q_pos = s_fork + j`:
    - `False` for `q_pos < s_k[k]` (prefix extension `[s_fork, s_k)` runs `T=1` / One-shot `Top-B_total`)
    - `True` for `q_pos >= s_k[k]` (blind tail window `[s_k, N_k)` runs multi-round `T >= 2`)
    If `branch_attention_mask` (`[K, M]`) is provided, padded tokens (`False/0`) are also set `False`.
    """
    if s_fork < 0:
        raise ValueError(f"s_fork must be >= 0, got {s_fork}")
    if branch_seq_len < 0:
        raise ValueError(f"branch_seq_len must be >= 0, got {branch_seq_len}")
    num_branches = len(branch_s_k)
    if num_branches == 0:
        raise ValueError("branch_s_k must be non-empty")

    target_device = device if device is not None else (
        branch_attention_mask.device if branch_attention_mask is not None else None
    )
    q_pos = s_fork + torch.arange(branch_seq_len, device=target_device, dtype=torch.long)  # [M]
    s_k_tensor = torch.tensor(list(branch_s_k), device=target_device, dtype=torch.long)  # [K]
    if (s_k_tensor < s_fork).any():
        raise ValueError(f"Every s_k ({list(branch_s_k)}) must be >= s_fork ({s_fork})")

    keep_mask = q_pos.unsqueeze(0) >= s_k_tensor.unsqueeze(1)  # [K, M]
    if branch_attention_mask is not None:
        if branch_attention_mask.shape != (num_branches, branch_seq_len):
            raise ValueError(
                f"branch_attention_mask shape {tuple(branch_attention_mask.shape)} != ({num_branches}, {branch_seq_len})"
            )
        keep_mask = keep_mask & branch_attention_mask.to(device=keep_mask.device, dtype=torch.bool)
    return keep_mask


@dataclass
class PrefixForkOutput:
    """Output container returned by `forward_prefix_fork`."""

    branch_hidden_states: torch.Tensor
    branch_logits: torch.Tensor | None
    prefix_hidden_states: torch.Tensor | None
    s_fork: int


def _apply_gated_rmsnorm(
    norm_mod: nn.Module,
    hidden_2d: torch.Tensor,
    gate_2d: torch.Tensor,
) -> torch.Tensor:
    """Apply `FusedRMSNormGated` (CUDA) or `Qwen3_5RMSNormGated` (CPU/fallback) functionally."""
    if isinstance(norm_mod, Qwen3_5RMSNormGated) or hidden_2d.is_cuda:
        return norm_mod(hidden_2d, gate_2d)

    # Pure PyTorch fallback for CPU tests when `norm_mod` is `fla.modules.FusedRMSNormGated`
    eps = float(getattr(norm_mod, "eps", getattr(norm_mod, "variance_epsilon", 1e-6)))
    input_dtype = hidden_2d.dtype
    x_fp32 = hidden_2d.to(torch.float32)
    variance = x_fp32.pow(2).mean(-1, keepdim=True)
    x_norm = x_fp32 * torch.rsqrt(variance + eps)
    out = norm_mod.weight * x_norm.to(input_dtype)
    out = out * F.silu(gate_2d.to(torch.float32))
    return out.to(input_dtype)


def _gdn_project(
    gdn: Qwen3_5GatedDeltaNet,
    hidden_states: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run pointwise GDN input projections matching `Qwen3_5GatedDeltaNet.forward`."""
    bsz, seq_len, _ = hidden_states.shape
    mixed_qkv = gdn.in_proj_qkv(hidden_states).transpose(1, 2)  # [B, conv_dim, L]
    z = gdn.in_proj_z(hidden_states).reshape(bsz, seq_len, -1, gdn.head_v_dim)
    b = gdn.in_proj_b(hidden_states)
    a = gdn.in_proj_a(hidden_states)
    return mixed_qkv, z, b, a


def _gdn_core_and_out(
    gdn: Qwen3_5GatedDeltaNet,
    conv_qkv: torch.Tensor,
    z: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
    use_torch_ref: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run GatedDeltaRule recurrence, gated RMSNorm, and `out_proj` functionally."""
    bsz, _, seq_len = conv_qkv.shape
    mixed = conv_qkv.transpose(1, 2)
    query, key, value = torch.split(
        mixed,
        [gdn.key_dim, gdn.key_dim, gdn.value_dim],
        dim=-1,
    )
    query = query.reshape(bsz, seq_len, -1, gdn.head_k_dim)
    key = key.reshape(bsz, seq_len, -1, gdn.head_k_dim)
    value = value.reshape(bsz, seq_len, -1, gdn.head_v_dim)

    beta = b.sigmoid()
    # Exact match to HF `Qwen3_5GatedDeltaNet.forward` line 518
    g = -gdn.A_log.float().exp() * F.softplus(a.float() + gdn.dt_bias)

    repeat_factor = gdn.num_v_heads // gdn.num_k_heads
    if repeat_factor > 1:
        query = query.repeat_interleave(repeat_factor, dim=2)
        key = key.repeat_interleave(repeat_factor, dim=2)

    use_ref = use_torch_ref or (not query.is_cuda) or (gdn.chunk_gated_delta_rule is None)
    rule_fn = torch_chunk_gated_delta_rule if use_ref else gdn.chunk_gated_delta_rule

    core_attn_out, last_recurrent_state = rule_fn(
        query,
        key,
        value,
        g=g,
        beta=beta,
        initial_state=initial_state,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=True,
    )

    core_attn_out = core_attn_out.reshape(-1, gdn.head_v_dim)
    z_2d = z.reshape(-1, gdn.head_v_dim)
    core_attn_out = _apply_gated_rmsnorm(gdn.norm, core_attn_out, z_2d)
    core_attn_out = core_attn_out.reshape(bsz, seq_len, -1)
    output = gdn.out_proj(core_attn_out)
    return output, last_recurrent_state


def forward_gdn_prefix_fork(
    gdn: Qwen3_5GatedDeltaNet,
    h_prefix: torch.Tensor,
    h_branches: torch.Tensor,
    *,
    prefix_attention_mask: torch.Tensor | None = None,
    branch_attention_mask: torch.Tensor | None = None,
    use_torch_ref: bool = False,
    require_aligned_64: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure functional split forward for `Qwen3_5GatedDeltaNet` (zero `DynamicCache`, zero `copy_`).

    Args:
        gdn: A `Qwen3_5GatedDeltaNet` module.
        h_prefix: Post-`input_layernorm` prefix hidden states `[1, s_fork, d]`.
        h_branches: Post-`input_layernorm` branch hidden states `[K, M, d]`.
        prefix_attention_mask: Optional 2D bool/0-1 mask `[1, s_fork]` (zeros padded prefix states).
        branch_attention_mask: Optional 2D bool/0-1 mask `[K, M]` (zeros padded branch states).
        use_torch_ref: If True, force `torch_chunk_gated_delta_rule` (FP32 Gate G0-g②a reference).
        require_aligned_64: If True, enforce `s_fork % 64 == 0` (mandatory for bitwise BF16 `fla`).

    Returns:
        `(y_prefix, y_branches)` of shapes `([1, s_fork, d], [K, M, d])`.
    """
    if h_prefix.ndim != 3 or h_prefix.shape[0] != 1:
        raise ValueError(f"h_prefix must have shape [1, s_fork, d], got {tuple(h_prefix.shape)}")
    if h_branches.ndim != 3 or h_branches.shape[0] < 1:
        raise ValueError(f"h_branches must have shape [K, M, d] with K >= 1, got {tuple(h_branches.shape)}")

    s_fork = h_prefix.shape[1]
    num_branches, branch_len, _ = h_branches.shape

    if require_aligned_64 and (s_fork % 64 != 0):
        raise ValueError(f"s_fork ({s_fork}) must be divisible by 64 for bitwise-exact BF16 fla equivalence")

    if prefix_attention_mask is not None and s_fork > 0:
        if not torch.all(prefix_attention_mask.bool()):
            h_prefix = (h_prefix * prefix_attention_mask[:, :, None]).to(h_prefix.dtype)
    if branch_attention_mask is not None and branch_len > 0:
        if not torch.all(branch_attention_mask.bool()):
            h_branches = (h_branches * branch_attention_mask[:, :, None]).to(h_branches.dtype)

    tail_len = gdn.conv_kernel_size - 1  # 3 for 4-tap depthwise conv1d

    # ---- Degenerate case: empty prefix (s_fork == 0) ----
    if s_fork == 0:
        y_prefix = h_prefix.new_empty((1, 0, h_prefix.shape[-1]))
        if branch_len == 0:
            return y_prefix, h_branches.new_empty((num_branches, 0, h_branches.shape[-1]))
        mix_br, z_br, b_br, a_br = _gdn_project(gdn, h_branches)
        conv_br = F.silu(gdn.conv1d(mix_br)[:, :, :branch_len])
        y_branches, _ = _gdn_core_and_out(
            gdn, conv_br, z_br, b_br, a_br,
            initial_state=None,
            output_final_state=False,
            use_torch_ref=use_torch_ref,
        )
        return y_prefix, y_branches

    # ---- Step 1: Prefix [1, s_fork, d] ----
    mix_pre, z_pre, b_pre, a_pre = _gdn_project(gdn, h_prefix)

    # Capture PRE-CONV tail `mixed_qkv[..., -(conv_kernel_size - 1):]` before conv1d
    if tail_len > 0:
        if s_fork >= tail_len:
            conv_tail = mix_pre[:, :, -tail_len:]  # [1, conv_dim, 3]
        else:
            conv_tail = F.pad(mix_pre, (tail_len - s_fork, 0))
    else:
        conv_tail = mix_pre[:, :, :0]

    if (not use_torch_ref) and gdn.causal_conv1d_fn is not None and mix_pre.is_cuda:
        conv_pre = gdn.causal_conv1d_fn(
            x=mix_pre,
            weight=gdn.conv1d.weight.squeeze(1),
            bias=gdn.conv1d.bias,
            activation=gdn.activation,
        )
    else:
        conv_pre = F.silu(gdn.conv1d(mix_pre)[:, :, :s_fork])

    y_prefix, final_state = _gdn_core_and_out(
        gdn,
        conv_pre,
        z_pre,
        b_pre,
        a_pre,
        initial_state=None,
        output_final_state=True,
        use_torch_ref=use_torch_ref,
    )
    assert final_state is not None

    if branch_len == 0:
        return y_prefix, h_branches.new_empty((num_branches, 0, h_branches.shape[-1]))

    # ---- Step 2: Branches [K, M, d] ----
    mix_br, z_br, b_br, a_br = _gdn_project(gdn, h_branches)

    # Pure functional valid 4-tap depthwise conv1d over [prefix_pre_conv_tail ; branch_mixed_qkv]
    if tail_len > 0:
        mix_br_cat = torch.cat([conv_tail.expand(num_branches, -1, -1), mix_br], dim=-1)
    else:
        mix_br_cat = mix_br
    conv_br = F.silu(
        F.conv1d(
            mix_br_cat,
            gdn.conv1d.weight,
            gdn.conv1d.bias,
            stride=gdn.conv1d.stride,
            padding=0,
            dilation=gdn.conv1d.dilation,
            groups=gdn.conv1d.groups,
        )
    )

    # Contiguous expanded initial state preserves autograd (backward sums K grads into `final_state`)
    branch_init_state = final_state.expand(num_branches, -1, -1, -1).contiguous()
    y_branches, _ = _gdn_core_and_out(
        gdn,
        conv_br,
        z_br,
        b_br,
        a_br,
        initial_state=branch_init_state,
        output_final_state=False,
        use_torch_ref=use_torch_ref,
    )
    return y_prefix, y_branches


def _build_full_branch_2d_mask(
    prefix_attention_mask: torch.Tensor | None,
    branch_attention_mask: torch.Tensor | None,
    num_branches: int,
    s_fork: int,
    branch_len: int,
    device: torch.device,
) -> torch.Tensor | None:
    """Combine optional 2D `[1, s_fork]` and `[K, M]` masks into `[K, s_fork + M]` bool mask."""
    if prefix_attention_mask is None and branch_attention_mask is None:
        return None
    if branch_attention_mask is not None and branch_attention_mask.ndim == 4:
        return branch_attention_mask
    pre_valid = (
        prefix_attention_mask.to(device=device, dtype=torch.bool).expand(num_branches, s_fork)
        if prefix_attention_mask is not None
        else torch.ones((num_branches, s_fork), device=device, dtype=torch.bool)
    )
    br_valid = (
        branch_attention_mask.to(device=device, dtype=torch.bool)
        if branch_attention_mask is not None
        else torch.ones((num_branches, branch_len), device=device, dtype=torch.bool)
    )
    return torch.cat([pre_valid, br_valid], dim=1)


def _build_additive_causal_4d_mask(
    seq_len_q: int,
    seq_len_k: int,
    past_len: int,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
    key_valid_2d: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build additive 4D causal mask `[B, 1, N_q, N_k]` (`0.0` allowed, `-inf` masked)."""
    q_pos = past_len + torch.arange(seq_len_q, device=device, dtype=torch.long)
    k_pos = torch.arange(seq_len_k, device=device, dtype=torch.long)
    allowed = (k_pos.unsqueeze(0) <= q_pos.unsqueeze(1))[None, None, :, :].expand(
        batch_size, 1, seq_len_q, seq_len_k
    )
    if key_valid_2d is not None:
        if key_valid_2d.ndim == 4:
            if key_valid_2d.dtype == torch.bool:
                allowed = allowed & key_valid_2d.to(device=device)
            else:
                ext = key_valid_2d.to(device=device, dtype=dtype)
                causal_add = torch.zeros((batch_size, 1, seq_len_q, seq_len_k), device=device, dtype=dtype)
                causal_add = causal_add.masked_fill(~allowed, float("-inf"))
                return causal_add + ext
        else:
            allowed = allowed & key_valid_2d.to(device=device, dtype=torch.bool)[:, None, None, :]

    mask = torch.zeros((batch_size, 1, seq_len_q, seq_len_k), device=device, dtype=dtype)
    return mask.masked_fill(~allowed, float("-inf"))


def forward_native_attention_prefix_fork(
    attn: Qwen3_5Attention,
    u_prefix: torch.Tensor,
    u_branches: torch.Tensor,
    prefix_position_embeddings: tuple[torch.Tensor, torch.Tensor],
    branch_position_embeddings: tuple[torch.Tensor, torch.Tensor],
    *,
    prefix_attention_mask: torch.Tensor | None = None,
    branch_attention_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure functional split forward for unpatched HF `Qwen3_5Attention` (zero `DynamicCache`)."""
    if u_prefix.ndim != 3 or u_prefix.shape[0] != 1:
        raise ValueError(f"u_prefix must have shape [1, s_fork, d], got {tuple(u_prefix.shape)}")
    if u_branches.ndim != 3 or u_branches.shape[0] < 1:
        raise ValueError(f"u_branches must have shape [K, M, d], got {tuple(u_branches.shape)}")

    s_fork = u_prefix.shape[1]
    num_branches, branch_len, _ = u_branches.shape
    impl = getattr(attn.config, "_attn_implementation", "eager")
    attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(impl, eager_attention_forward)
    dropout_p = 0.0 if not attn.training else attn.attention_dropout

    def _project_qkv_gate(u: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        input_shape = u.shape[:-1]
        hidden_shape = (*input_shape, -1, attn.head_dim)
        q, gate = torch.chunk(attn.q_proj(u).view(*input_shape, -1, attn.head_dim * 2), 2, dim=-1)
        gate = gate.reshape(*input_shape, -1)
        q = attn.q_norm(q.view(hidden_shape)).transpose(1, 2)
        k = attn.k_norm(attn.k_proj(u).view(hidden_shape)).transpose(1, 2)
        v = attn.v_proj(u).view(hidden_shape).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        return q, k, v, gate

    # ---- Prefix [1, s_fork, d] ----
    if s_fork > 0:
        cos_pre, sin_pre = prefix_position_embeddings
        q_pre, k_pre, v_pre, gate_pre = _project_qkv_gate(u_prefix, cos_pre, sin_pre)
        pre_interface = attention_interface
        if prefix_attention_mask is None and impl in ("sdpa", "flash_attention_2"):
            pre_mask = None
        else:
            if impl == "flash_attention_2":
                pre_interface = ALL_ATTENTION_FUNCTIONS.get_interface("sdpa", eager_attention_forward)
            pre_mask = _build_additive_causal_4d_mask(
                seq_len_q=s_fork,
                seq_len_k=s_fork,
                past_len=0,
                batch_size=1,
                device=u_prefix.device,
                dtype=q_pre.dtype,
                key_valid_2d=prefix_attention_mask,
            )
        attn_out_pre, _ = pre_interface(
            attn,
            q_pre,
            k_pre,
            v_pre,
            pre_mask,
            dropout=dropout_p,
            scaling=attn.scaling,
        )
        attn_out_pre = attn_out_pre.reshape(1, s_fork, -1).contiguous() * torch.sigmoid(gate_pre)
        y_prefix = attn.o_proj(attn_out_pre)
    else:
        y_prefix = u_prefix.new_empty((1, 0, u_prefix.shape[-1]))
        k_pre = None
        v_pre = None

    if branch_len == 0:
        return y_prefix, u_branches.new_empty((num_branches, 0, u_branches.shape[-1]))

    # ---- Branches [K, M, d] ----
    cos_br, sin_br = branch_position_embeddings
    q_br, k_br, v_br, gate_br = _project_qkv_gate(u_branches, cos_br, sin_br)

    if k_pre is not None and v_pre is not None:
        k_full = torch.cat([k_pre.expand(num_branches, -1, -1, -1), k_br], dim=2)
        v_full = torch.cat([v_pre.expand(num_branches, -1, -1, -1), v_br], dim=2)
    else:
        k_full = k_br
        v_full = v_br

    full_2d_mask = _build_full_branch_2d_mask(
        prefix_attention_mask,
        branch_attention_mask,
        num_branches=num_branches,
        s_fork=s_fork,
        branch_len=branch_len,
        device=u_branches.device,
    )
    br_interface = attention_interface
    if full_2d_mask is None and impl == "flash_attention_2":
        # FlashAttention-2 aligns `is_causal=True` to the bottom-right diagonal (`k_pos <= s_fork + j`)
        br_mask = None
        br_kwargs: dict[str, Any] = {"is_causal": True}
    else:
        # Both eager and PyTorch SDPA require an explicit 4D mask when `seq_len_q != seq_len_k`
        # because PyTorch SDPA's `is_causal=True` aligns to top-left (`k_pos <= j`).
        if impl == "flash_attention_2":
            br_interface = ALL_ATTENTION_FUNCTIONS.get_interface("sdpa", eager_attention_forward)
        br_mask = _build_additive_causal_4d_mask(
            seq_len_q=branch_len,
            seq_len_k=s_fork + branch_len,
            past_len=s_fork,
            batch_size=num_branches,
            device=u_branches.device,
            dtype=q_br.dtype,
            key_valid_2d=full_2d_mask,
        )
        br_kwargs = {"is_causal": False} if (impl in ("sdpa", "flash_attention_2")) else {}

    attn_out_br, _ = br_interface(
        attn,
        q_br,
        k_full,
        v_full,
        br_mask,
        dropout=dropout_p,
        scaling=attn.scaling,
        **br_kwargs,
    )
    attn_out_br = attn_out_br.reshape(num_branches, branch_len, -1).contiguous() * torch.sigmoid(gate_br)
    y_branches = attn.o_proj(attn_out_br)
    return y_prefix, y_branches


def forward_loop_attention_prefix_fork(
    attn: LoopAttention,
    u_prefix: torch.Tensor,
    u_branches: torch.Tensor,
    prefix_position_embeddings: tuple[torch.Tensor, torch.Tensor],
    branch_position_embeddings: tuple[torch.Tensor, torch.Tensor],
    *,
    branch_keep_mask: torch.Tensor | None = None,
    prefix_attention_mask: torch.Tensor | None = None,
    branch_attention_mask: torch.Tensor | None = None,
    num_rounds: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure functional split forward for `LoopAttention` (zero `DynamicCache`, zero `copy_`).

    1. Runs prefix `[1, s_fork, d]` once with `keep_mask=False` (`T=1` / One-shot `Top-B_total`)
       and `return_prefix_state=True`, obtaining differentiable `(k_pre, v_pre)` and optional
       `k_blocks_I_pre` (for `router_type="indexer"`).
    2. Runs branches `[K, M, d]` with `prefix_kv=(k_pre, v_pre)`, `prefix_k_blocks_I=k_blocks_I_pre`,
       logical positions `q_pos = s_fork + j`, and per-branch `keep_mask` (`False` on `[s_fork, s_k)`,
       `True` on `[s_k, N_k)`).
    """
    if u_prefix.ndim != 3 or u_prefix.shape[0] != 1:
        raise ValueError(f"u_prefix must have shape [1, s_fork, d], got {tuple(u_prefix.shape)}")
    if u_branches.ndim != 3 or u_branches.shape[0] < 1:
        raise ValueError(f"u_branches must have shape [K, M, d], got {tuple(u_branches.shape)}")

    s_fork = u_prefix.shape[1]
    num_branches, branch_len, _ = u_branches.shape

    if s_fork > 0:
        if attn.router_type == "indexer" and (s_fork % attn.r_block != 0):
            raise ValueError(
                f"s_fork ({s_fork}) must be divisible by attn.r_block ({attn.r_block}) in indexer mode"
            )
        prefix_keep_mask = torch.zeros((1, s_fork), device=u_prefix.device, dtype=torch.bool)
        y_prefix, prefix_state = attn(
            hidden_states=u_prefix,
            position_embeddings=prefix_position_embeddings,
            attention_mask=prefix_attention_mask,
            past_key_values=None,
            keep_mask=prefix_keep_mask,
            num_rounds=num_rounds,
            return_prefix_state=True,
        )
        if not isinstance(prefix_state, dict) or "kv" not in prefix_state:
            raise RuntimeError(
                "LoopAttention.forward(..., return_prefix_state=True) did not return a prefix state dict with 'kv'"
            )
        prefix_kv = prefix_state["kv"]
        prefix_k_blocks_I = prefix_state.get("k_blocks_I", None)
    else:
        y_prefix = u_prefix.new_empty((1, 0, u_prefix.shape[-1]))
        prefix_kv = None
        prefix_k_blocks_I = None

    if branch_len == 0:
        return y_prefix, u_branches.new_empty((num_branches, 0, u_branches.shape[-1]))

    full_branch_attn_mask = _build_full_branch_2d_mask(
        prefix_attention_mask,
        branch_attention_mask,
        num_branches=num_branches,
        s_fork=s_fork,
        branch_len=branch_len,
        device=u_branches.device,
    )

    y_branches, _ = attn(
        hidden_states=u_branches,
        position_embeddings=branch_position_embeddings,
        attention_mask=full_branch_attn_mask,
        past_key_values=None,
        keep_mask=branch_keep_mask,
        num_rounds=num_rounds,
        prefix_kv=prefix_kv,
        prefix_k_blocks_I=prefix_k_blocks_I,
        return_prefix_state=False,
    )
    return y_prefix, y_branches


def forward_global_attn_prefix_fork(
    attn: nn.Module,
    u_prefix: torch.Tensor,
    u_branches: torch.Tensor,
    prefix_position_embeddings: tuple[torch.Tensor, torch.Tensor],
    branch_position_embeddings: tuple[torch.Tensor, torch.Tensor],
    *,
    branch_keep_mask: torch.Tensor | None = None,
    prefix_attention_mask: torch.Tensor | None = None,
    branch_attention_mask: torch.Tensor | None = None,
    num_rounds: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dispatch functional prefix-forking for either `LoopAttention` or native `Qwen3_5Attention`."""
    if isinstance(attn, LoopAttention):
        return forward_loop_attention_prefix_fork(
            attn,
            u_prefix,
            u_branches,
            prefix_position_embeddings=prefix_position_embeddings,
            branch_position_embeddings=branch_position_embeddings,
            branch_keep_mask=branch_keep_mask,
            prefix_attention_mask=prefix_attention_mask,
            branch_attention_mask=branch_attention_mask,
            num_rounds=num_rounds,
        )
    if isinstance(attn, Qwen3_5Attention):
        return forward_native_attention_prefix_fork(
            attn,
            u_prefix,
            u_branches,
            prefix_position_embeddings=prefix_position_embeddings,
            branch_position_embeddings=branch_position_embeddings,
            prefix_attention_mask=prefix_attention_mask,
            branch_attention_mask=branch_attention_mask,
        )
    raise TypeError(
        f"Unsupported global attention module type {type(attn).__name__}; expected LoopAttention or Qwen3_5Attention"
    )


def forward_decoder_layer_prefix_fork(
    layer: nn.Module,
    h_prefix: torch.Tensor,
    h_branches: torch.Tensor,
    prefix_position_embeddings: tuple[torch.Tensor, torch.Tensor],
    branch_position_embeddings: tuple[torch.Tensor, torch.Tensor],
    *,
    branch_keep_mask: torch.Tensor | None = None,
    prefix_attention_mask: torch.Tensor | None = None,
    branch_attention_mask: torch.Tensor | None = None,
    num_rounds: int | None = None,
    use_torch_ref: bool = False,
    require_aligned_64: bool = False,
    compute_prefix_mlp: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure functional split forward for a single `Qwen3_5DecoderLayer` (GDN or Global/LoopAttention)."""
    if isinstance(layer, PrefixForkLayer):
        return layer(
            h_prefix,
            h_branches,
            prefix_position_embeddings=prefix_position_embeddings,
            branch_position_embeddings=branch_position_embeddings,
            branch_keep_mask=branch_keep_mask,
            prefix_attention_mask=prefix_attention_mask,
            branch_attention_mask=branch_attention_mask,
            num_rounds=num_rounds,
            use_torch_ref=use_torch_ref,
            require_aligned_64=require_aligned_64,
            compute_prefix_mlp=compute_prefix_mlp,
        )

    res_pre = h_prefix
    res_br = h_branches

    u_pre = layer.input_layernorm(h_prefix)
    u_br = layer.input_layernorm(h_branches)

    layer_type = getattr(layer, "layer_type", None)
    if layer_type == "linear_attention" or (layer_type is None and hasattr(layer, "linear_attn")):
        mix_pre, mix_br = forward_gdn_prefix_fork(
            layer.linear_attn,
            u_pre,
            u_br,
            prefix_attention_mask=prefix_attention_mask,
            branch_attention_mask=branch_attention_mask,
            use_torch_ref=use_torch_ref,
            require_aligned_64=require_aligned_64,
        )
    elif layer_type == "full_attention" or (layer_type is None and hasattr(layer, "self_attn")):
        mix_pre, mix_br = forward_global_attn_prefix_fork(
            layer.self_attn,
            u_pre,
            u_br,
            prefix_position_embeddings=prefix_position_embeddings,
            branch_position_embeddings=branch_position_embeddings,
            branch_keep_mask=branch_keep_mask,
            prefix_attention_mask=prefix_attention_mask,
            branch_attention_mask=branch_attention_mask,
            num_rounds=num_rounds,
        )
    else:
        raise ValueError(f"Could not determine token mixer type for decoder layer {type(layer).__name__}")

    h_branches = res_br + mix_br
    h_branches = h_branches + layer.mlp(layer.post_attention_layernorm(h_branches))

    if compute_prefix_mlp:
        h_prefix = res_pre + mix_pre
        h_prefix = h_prefix + layer.mlp(layer.post_attention_layernorm(h_prefix))
    else:
        h_prefix = res_pre + mix_pre

    return h_prefix, h_branches


class PrefixForkLayer(nn.Module):
    """Thin `nn.Module` wrapper around `Qwen3_5DecoderLayer` for `FSDP2 (fully_shard)` + checkpointing.

    Calling `fully_shard(PrefixForkLayer(decoder_layer))` ensures FSDP2's `pre_forward` all-gather,
    `post_forward` reshard, and backward `reduce_scatter` hooks trigger cleanly around the functional
    prefix-forking pass.
    """

    def __init__(self, layer: nn.Module) -> None:
        super().__init__()
        self.layer = layer

    @property
    def layer_type(self) -> str | None:
        return getattr(self.layer, "layer_type", None)

    @property
    def self_attn(self) -> nn.Module:
        if not hasattr(self.layer, "self_attn"):
            raise AttributeError(f"Wrapped {type(self.layer).__name__} has no attribute 'self_attn'")
        return self.layer.self_attn

    @self_attn.setter
    def self_attn(self, value: nn.Module) -> None:
        self.layer.self_attn = value

    def forward(
        self,
        h_prefix: torch.Tensor,
        h_branches: torch.Tensor,
        prefix_position_embeddings: tuple[torch.Tensor, torch.Tensor],
        branch_position_embeddings: tuple[torch.Tensor, torch.Tensor],
        branch_keep_mask: torch.Tensor | None = None,
        prefix_attention_mask: torch.Tensor | None = None,
        branch_attention_mask: torch.Tensor | None = None,
        num_rounds: int | None = None,
        use_torch_ref: bool = False,
        require_aligned_64: bool = False,
        compute_prefix_mlp: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return forward_decoder_layer_prefix_fork(
            self.layer,
            h_prefix,
            h_branches,
            prefix_position_embeddings=prefix_position_embeddings,
            branch_position_embeddings=branch_position_embeddings,
            branch_keep_mask=branch_keep_mask,
            prefix_attention_mask=prefix_attention_mask,
            branch_attention_mask=branch_attention_mask,
            num_rounds=num_rounds,
            use_torch_ref=use_torch_ref,
            require_aligned_64=require_aligned_64,
            compute_prefix_mlp=compute_prefix_mlp,
        )


def _resolve_text_model_parts(
    model: nn.Module,
) -> tuple[nn.Module, nn.Module | None]:
    """Return `(text_model, lm_head)` for `Qwen3_5ForCausalLM`, `Qwen3_5ForConditionalGeneration`, or `Qwen3_5TextModel`."""
    lm_head = getattr(model, "lm_head", None)
    if hasattr(model, "layers") and hasattr(model, "embed_tokens") and hasattr(model, "rotary_emb"):
        return model, lm_head
    inner = getattr(model, "model", None)
    if inner is not None:
        if hasattr(inner, "layers") and hasattr(inner, "embed_tokens") and hasattr(inner, "rotary_emb"):
            return inner, lm_head
        lang = getattr(inner, "language_model", None)
        if lang is not None and hasattr(lang, "layers") and hasattr(lang, "embed_tokens"):
            return lang, lm_head
    raise ValueError(f"Could not locate Qwen3.5 text backbone on {type(model).__name__}")


def forward_prefix_fork(
    model: nn.Module,
    prefix_ids: torch.LongTensor | None = None,
    branch_ids: torch.LongTensor | None = None,
    branch_keep_masks: torch.Tensor | None = None,
    *,
    prefix_embeds: torch.Tensor | None = None,
    branch_embeds: torch.Tensor | None = None,
    prefix_attention_mask: torch.Tensor | None = None,
    branch_attention_mask: torch.Tensor | None = None,
    num_rounds: int | None = None,
    gradient_checkpointing: bool = False,
    use_torch_ref: bool = False,
    require_aligned_64: bool = True,
    compute_logits: bool = True,
    return_prefix_hidden_states: bool = False,
    layer_slice: slice | Sequence[int] | None = None,
) -> PrefixForkOutput:
    """Whole-model functional 64-aligned prefix-state forking runner across all 32 Qwen3.5 layers.

    Executes `embed_tokens` -> all decoder layers (24 GDN + 8 Global/LoopAttention, with optional
    non-reentrant per-layer gradient checkpointing) -> final `norm` -> `lm_head` on branch tokens.

    Args:
        model: `Qwen3_5ForCausalLM`, `Qwen3_5ForConditionalGeneration`, or `Qwen3_5TextModel`
            (patched with `LoopAttention` or native).
        prefix_ids: Shared prefix token IDs `[1, s_fork]` (or `[s_fork]`). Mutually exclusive with `prefix_embeds`.
        branch_ids: Branch token IDs `[K, M]`. Mutually exclusive with `branch_embeds`.
        branch_keep_masks: Optional `[K, M]` bool mask (`False` on `[s_fork, s_k)`, `True` on `[s_k, N_k)`).
        prefix_embeds: Optional pre-embedded prefix `[1, s_fork, d]`.
        branch_embeds: Optional pre-embedded branches `[K, M, d]`.
        prefix_attention_mask: Optional 2D bool/0-1 mask `[1, s_fork]`.
        branch_attention_mask: Optional 2D bool/0-1 mask `[K, M]`.
        num_rounds: Optional override for `LoopAttention.num_rounds`.
        gradient_checkpointing: If True, wrap each decoder layer in `checkpoint(..., use_reentrant=False)`.
        use_torch_ref: If True, use `torch_chunk_gated_delta_rule` in all GDN layers (FP32 reference).
        require_aligned_64: If True (default), enforce `s_fork % 64 == 0`.
        compute_logits: If True and model has `lm_head`, project branch hidden states to vocab logits.
        return_prefix_hidden_states: If True, apply final `norm` to prefix and include in output.
        layer_slice: Optional subset of layer indices (or slice) to execute instead of all layers.

    Returns:
        `PrefixForkOutput(branch_hidden_states, branch_logits, prefix_hidden_states, s_fork)`.
    """
    if (prefix_ids is None) == (prefix_embeds is None):
        raise ValueError("Specify exactly one of prefix_ids or prefix_embeds")
    if (branch_ids is None) == (branch_embeds is None):
        raise ValueError("Specify exactly one of branch_ids or branch_embeds")

    text_model, lm_head = _resolve_text_model_parts(model)

    if prefix_embeds is None:
        assert prefix_ids is not None
        if prefix_ids.ndim == 1:
            prefix_ids = prefix_ids.unsqueeze(0)
        if prefix_ids.ndim != 2 or prefix_ids.shape[0] != 1:
            raise ValueError(f"prefix_ids must have shape [1, s_fork] or [s_fork], got {tuple(prefix_ids.shape)}")
        h_prefix = text_model.embed_tokens(prefix_ids)
    else:
        h_prefix = prefix_embeds

    if branch_embeds is None:
        assert branch_ids is not None
        if branch_ids.ndim != 2 or branch_ids.shape[0] < 1:
            raise ValueError(f"branch_ids must have shape [K, M] with K >= 1, got {tuple(branch_ids.shape)}")
        h_branches = text_model.embed_tokens(branch_ids)
    else:
        h_branches = branch_embeds

    if h_prefix.ndim != 3 or h_prefix.shape[0] != 1:
        raise ValueError(f"prefix embeddings must have shape [1, s_fork, d], got {tuple(h_prefix.shape)}")
    if h_branches.ndim != 3 or h_branches.shape[0] < 1:
        raise ValueError(f"branch embeddings must have shape [K, M, d], got {tuple(h_branches.shape)}")

    s_fork = h_prefix.shape[1]
    num_branches, branch_len, _ = h_branches.shape
    device = h_branches.device

    if require_aligned_64 and (s_fork % 64 != 0):
        raise ValueError(f"s_fork ({s_fork}) must be divisible by 64 (set require_aligned_64=False to override)")

    if branch_keep_masks is not None:
        if branch_keep_masks.shape != (num_branches, branch_len):
            raise ValueError(
                f"branch_keep_masks shape {tuple(branch_keep_masks.shape)} != ({num_branches}, {branch_len})"
            )
        branch_keep_masks = branch_keep_masks.to(device=device, dtype=torch.bool)

    # Compute exact 3D text MRoPE embeddings matching `Qwen3_5TextModel.forward`
    prefix_pos_ids = torch.arange(0, s_fork, device=device, dtype=torch.long).view(1, 1, s_fork).expand(3, 1, s_fork)
    branch_pos_ids = (
        (s_fork + torch.arange(0, branch_len, device=device, dtype=torch.long))
        .view(1, 1, branch_len)
        .expand(3, num_branches, branch_len)
    )
    cos_pre, sin_pre = text_model.rotary_emb(h_prefix, prefix_pos_ids)
    cos_br, sin_br = text_model.rotary_emb(h_branches, branch_pos_ids)

    all_layers = text_model.layers
    if layer_slice is None:
        selected_layers = list(all_layers)
    elif isinstance(layer_slice, slice):
        selected_layers = list(all_layers[layer_slice])
    else:
        selected_layers = [all_layers[i] for i in layer_slice]

    num_selected = len(selected_layers)
    for idx, layer in enumerate(selected_layers):
        is_last = idx == (num_selected - 1)
        compute_pre_mlp = return_prefix_hidden_states or (not is_last)

        if gradient_checkpointing:
            def _make_ckpt_fn(target_layer: nn.Module, do_pre_mlp: bool):
                def _ckpt_fn(
                    hp: torch.Tensor,
                    hb: torch.Tensor,
                    cp: torch.Tensor,
                    sp: torch.Tensor,
                    cb: torch.Tensor,
                    sb: torch.Tensor,
                    km: torch.Tensor | None,
                    pm: torch.Tensor | None,
                    bm: torch.Tensor | None,
                ) -> tuple[torch.Tensor, torch.Tensor]:
                    return forward_decoder_layer_prefix_fork(
                        target_layer,
                        hp,
                        hb,
                        prefix_position_embeddings=(cp, sp),
                        branch_position_embeddings=(cb, sb),
                        branch_keep_mask=km,
                        prefix_attention_mask=pm,
                        branch_attention_mask=bm,
                        num_rounds=num_rounds,
                        use_torch_ref=use_torch_ref,
                        require_aligned_64=require_aligned_64,
                        compute_prefix_mlp=do_pre_mlp,
                    )
                return _ckpt_fn

            h_prefix, h_branches = torch_checkpoint(
                _make_ckpt_fn(layer, compute_pre_mlp),
                h_prefix,
                h_branches,
                cos_pre,
                sin_pre,
                cos_br,
                sin_br,
                branch_keep_masks,
                prefix_attention_mask,
                branch_attention_mask,
                use_reentrant=False,
            )
        else:
            h_prefix, h_branches = forward_decoder_layer_prefix_fork(
                layer,
                h_prefix,
                h_branches,
                prefix_position_embeddings=(cos_pre, sin_pre),
                branch_position_embeddings=(cos_br, sin_br),
                branch_keep_mask=branch_keep_masks,
                prefix_attention_mask=prefix_attention_mask,
                branch_attention_mask=branch_attention_mask,
                num_rounds=num_rounds,
                use_torch_ref=use_torch_ref,
                require_aligned_64=require_aligned_64,
                compute_prefix_mlp=compute_pre_mlp,
            )

    branch_hidden = text_model.norm(h_branches)
    prefix_hidden = text_model.norm(h_prefix) if return_prefix_hidden_states else None
    branch_logits = lm_head(branch_hidden) if (compute_logits and lm_head is not None) else None

    return PrefixForkOutput(
        branch_hidden_states=branch_hidden,
        branch_logits=branch_logits,
        prefix_hidden_states=prefix_hidden,
        s_fork=s_fork,
    )


__all__ = [
    "ForkBoundary",
    "PrefixForkLayer",
    "PrefixForkOutput",
    "build_branch_keep_masks",
    "compute_fork_boundary",
    "forward_decoder_layer_prefix_fork",
    "forward_gdn_prefix_fork",
    "forward_global_attn_prefix_fork",
    "forward_loop_attention_prefix_fork",
    "forward_native_attention_prefix_fork",
    "forward_prefix_fork",
]
