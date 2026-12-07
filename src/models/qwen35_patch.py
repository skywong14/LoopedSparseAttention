"""Surgery helpers for patching `Qwen3.5` full-attention layers with `LoopAttention v1.2`."""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Sequence

import torch
import torch.nn as nn

from src.models.loop_attention import LoopAttention, LoopAttentionConfig


def _get_decoder_layers(model: nn.Module) -> nn.ModuleList:
    """Locate the `nn.ModuleList` of decoder layers on a Qwen3.5 model."""
    if hasattr(model, "layers") and isinstance(model.layers, nn.ModuleList):
        return model.layers
    if hasattr(model, "model") and hasattr(model.model, "layers") and isinstance(model.model.layers, nn.ModuleList):
        return model.model.layers
    if (
        hasattr(model, "model")
        and hasattr(model.model, "language_model")
        and hasattr(model.model.language_model, "layers")
        and isinstance(model.model.language_model.layers, nn.ModuleList)
    ):
        return model.model.language_model.layers
    raise ValueError(f"Could not locate decoder layers ModuleList on {type(model).__name__}")


def _unwrap_decoder_layer(layer: nn.Module) -> nn.Module:
    """Unwrap `PrefixForkLayer`-style decoder wrappers exposing `.layer`."""
    while hasattr(layer, "layer") and isinstance(getattr(layer, "layer"), nn.Module):
        layer = getattr(layer, "layer")
    return layer


def find_full_attention_layers(model: nn.Module) -> list[tuple[int, nn.Module]]:
    """Return `[(layer_idx, decoder_layer), ...]` for all `full_attention` layers in `model`."""
    layers = _get_decoder_layers(model)
    result: list[tuple[int, nn.Module]] = []
    for idx, layer in enumerate(layers):
        inner = _unwrap_decoder_layer(layer)
        layer_type = getattr(inner, "layer_type", None)
        if layer_type == "full_attention" or (layer_type is None and hasattr(inner, "self_attn")):
            result.append((idx, inner))
    return result


def patch_qwen35_layer(
    attn: nn.Module,
    layer_idx: int | None = None,
    loop_config: LoopAttentionConfig | None = None,
    **overrides: Any,
) -> LoopAttention:
    """Convert a `Qwen3_5Attention` module into a `LoopAttention` module with identical backbone weights."""
    cfg = getattr(attn, "config", None)
    resolved_layer_idx = getattr(attn, "layer_idx", 0) if layer_idx is None else layer_idx

    hidden_size = int(getattr(cfg, "hidden_size", attn.k_proj.in_features))
    head_dim = int(getattr(attn, "head_dim", getattr(cfg, "head_dim", 256)))
    num_kv_heads = int(getattr(cfg, "num_key_value_heads", attn.k_proj.out_features // head_dim))
    num_q_heads = int(getattr(cfg, "num_attention_heads", attn.o_proj.in_features // head_dim))
    raw_eps = getattr(cfg, "rms_norm_eps", None)
    if raw_eps is None:
        raw_eps = getattr(attn.q_norm, "eps", None)
    rms_norm_eps = float(1e-6 if raw_eps is None else raw_eps)
    attention_bias = any(
        proj.bias is not None for proj in (attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj)
    )
    enable_output_gate = attn.q_proj.out_features == (2 * num_q_heads * head_dim)

    if loop_config is not None:
        base_cfg = loop_config
    elif isinstance(attn, LoopAttention):
        base_cfg = attn.config
    else:
        base_cfg = LoopAttentionConfig()

    merged_cfg = replace(
        base_cfg,
        hidden_size=hidden_size,
        num_attention_heads=num_q_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
        rms_norm_eps=rms_norm_eps,
        attention_bias=attention_bias,
        layer_idx=resolved_layer_idx,
        enable_output_gate=enable_output_gate,
        **overrides,
    )

    device = attn.q_proj.weight.device
    dtype = attn.q_proj.weight.dtype
    loop_attn = LoopAttention(config=merged_cfg).to(device=device, dtype=dtype)

    with torch.no_grad():
        for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            src_proj = getattr(attn, proj_name)
            dst_proj = getattr(loop_attn, proj_name)
            dst_proj.weight.copy_(src_proj.weight)
            if dst_proj.bias is not None:
                if src_proj.bias is not None:
                    dst_proj.bias.copy_(src_proj.bias)
                else:
                    dst_proj.bias.zero_()
        loop_attn.q_norm.weight.copy_(attn.q_norm.weight)
        loop_attn.k_norm.weight.copy_(attn.k_norm.weight)

        if isinstance(attn, LoopAttention):
            src_state = attn.state_dict()
            dst_state = loop_attn.state_dict()
            backbone_prefixes = ("q_proj.", "k_proj.", "v_proj.", "o_proj.", "q_norm.", "k_norm.")
            compatible = {
                k: v
                for k, v in src_state.items()
                if not k.startswith(backbone_prefixes)
                and k in dst_state
                and dst_state[k].shape == v.shape
            }
            if compatible:
                loop_attn.load_state_dict(compatible, strict=False)

    return loop_attn


def patch_qwen35_model(
    model: nn.Module,
    loop_config: LoopAttentionConfig | None = None,
    layer_indices: Sequence[int] | None = None,
    **overrides: Any,
) -> list[int]:
    """Replace full-attention layers in a Qwen3.5 model with `LoopAttention v1.2`.

    Returns the sorted list of patched decoder layer indices.
    """
    target_set = set(layer_indices) if layer_indices is not None else None
    patched: list[int] = []
    for idx, layer in find_full_attention_layers(model):
        if target_set is not None and idx not in target_set:
            continue
        if isinstance(layer.self_attn, LoopAttention) and loop_config is None and not overrides:
            patched.append(idx)
            continue
        layer.self_attn = patch_qwen35_layer(
            layer.self_attn,
            layer_idx=idx,
            loop_config=loop_config,
            **overrides,
        )
        patched.append(idx)
    return patched


def get_loop_attention_layers(model: nn.Module) -> list[LoopAttention]:
    """Return all `LoopAttention` modules in decoder-layer order (unwrapping `PrefixForkLayer`)."""
    layers = _get_decoder_layers(model)
    out: list[LoopAttention] = []
    for layer in layers:
        inner = _unwrap_decoder_layer(layer)
        if hasattr(inner, "self_attn") and isinstance(inner.self_attn, LoopAttention):
            out.append(inner.self_attn)
    return out
