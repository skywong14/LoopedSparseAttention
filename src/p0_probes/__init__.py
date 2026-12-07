"""P0 zero-training and shared-prefix mechanism probes for Qwen3.5-4B-Base."""
from __future__ import annotations

import math
from typing import Sequence

import torch
from transformers import AutoConfig, AutoTokenizer, PreTrainedTokenizerBase, Qwen3_5ForCausalLM

MODEL_ID: str = "Qwen/Qwen3.5-4B-Base"
DEFAULT_N_SINK: int = 4
DEFAULT_W_LOCAL: int = 64
DEFAULT_R_BLOCK: int = 4


def get_full_attention_layers(config: object) -> list[int]:
    """Return sorted indices of full-attention layers from a Qwen3.5 config."""
    text_cfg = getattr(config, "text_config", config)
    layer_types: Sequence[str] = getattr(text_cfg, "layer_types", [])
    return [idx for idx, ltype in enumerate(layer_types) if ltype == "full_attention"]


def load_qwen35_4b_base(
    model_id: str = MODEL_ID,
    device: str | torch.device = "cuda",
    attn_implementation: str = "sdpa",
) -> tuple[Qwen3_5ForCausalLM, PreTrainedTokenizerBase, list[int]]:
    """Load Qwen3.5-4B-Base strictly offline in bfloat16 with local_files_only=True."""
    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    cfg = AutoConfig.from_pretrained(model_id, local_files_only=True)
    text_cfg = cfg.text_config if hasattr(cfg, "text_config") else cfg
    text_cfg._attn_implementation = attn_implementation

    model = Qwen3_5ForCausalLM.from_pretrained(
        model_id,
        config=text_cfg,
        dtype=torch.bfloat16,
        local_files_only=True,
    )
    model = model.to(device).eval()
    full_layers = get_full_attention_layers(text_cfg)
    return model, tokenizer, full_layers


def rms_val(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Compute per-vector RMS along the last dimension, preserving input dtype."""
    rms = torch.sqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + eps)
    return rms.to(x.dtype)


def rms_norm_no_param(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Parameter-free RMS normalization along the last dimension (nrm / nrm_H)."""
    x_f = x.float()
    out = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + eps)
    return out.to(x.dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_partial_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply partial RoPE (first `cos.shape[-1]` dims) to `x` of shape `[..., H, d_h]` or `[..., d_h]`.

    `cos` and `sin` must broadcast to `x[..., :rotary_dim]`.
    """
    rotary_dim = cos.shape[-1]
    x_rot, x_pass = x[..., :rotary_dim], x[..., rotary_dim:]
    x_embed = (x_rot * cos) + (_rotate_half(x_rot) * sin)
    return torch.cat((x_embed, x_pass), dim=-1)


@torch.no_grad()
def compute_position_cos_sin(
    model: Qwen3_5ForCausalLM,
    seq_len: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute 1D-text MRoPE `(cos, sin)` of shape `[1, seq_len, rotary_dim]`."""
    pos_ids = torch.arange(seq_len, device=device, dtype=torch.long).view(1, 1, seq_len).expand(3, 1, seq_len)
    dummy = torch.empty((1, 1, seq_len, 1), device=device, dtype=dtype)
    cos, sin = model.model.rotary_emb(dummy, pos_ids)
    return cos, sin


def legal_remote_block_mask(
    q_positions: torch.Tensor,
    num_blocks: int,
    n_sink: int = DEFAULT_N_SINK,
    w_local: int = DEFAULT_W_LOCAL,
    r_block: int = DEFAULT_R_BLOCK,
) -> torch.Tensor:
    """Return boolean mask `[Q, num_blocks]` for legal remote micro-blocks C(i).

    A block `b` is legal for query position `i` iff:
      1) `b >= ceil(n_sink / r_block)` (excludes sink tokens `{0..n_sink-1}`), and
      2) `(b + 1) * r_block - 1 < i - w_local + 1` (strictly before local window and future).
    """
    min_block = math.ceil(n_sink / r_block)
    b_idx = torch.arange(num_blocks, device=q_positions.device, dtype=torch.long)
    block_end = (b_idx + 1) * r_block - 1  # [num_blocks]
    local_start = q_positions.long() - w_local + 1  # [Q]
    mask = (b_idx.unsqueeze(0) >= min_block) & (block_end.unsqueeze(0) < local_start.unsqueeze(1))
    return mask


__all__ = [
    "MODEL_ID",
    "DEFAULT_N_SINK",
    "DEFAULT_W_LOCAL",
    "DEFAULT_R_BLOCK",
    "get_full_attention_layers",
    "load_qwen35_4b_base",
    "rms_val",
    "rms_norm_no_param",
    "apply_partial_rope",
    "compute_position_cos_sin",
    "legal_remote_block_mask",
]
