"""LoopAttention v1.2 model components and Qwen3.5 patching utilities."""
from src.models.loop_attention import (
    BlockIndexer,
    LoopAttention,
    LoopAttentionConfig,
    apply_partial_rope_single,
    build_candidate_block_mask,
    build_fixed_token_mask,
    build_partition_masks,
    rotate_half,
    unit_rms_norm,
    ZeroCenteredRMSNorm,
)
from src.models.qwen35_patch import (
    find_full_attention_layers,
    get_loop_attention_layers,
    patch_qwen35_layer,
    patch_qwen35_model,
)

__all__ = [
    "BlockIndexer",
    "LoopAttention",
    "LoopAttentionConfig",
    "ZeroCenteredRMSNorm",
    "apply_partial_rope_single",
    "build_candidate_block_mask",
    "build_fixed_token_mask",
    "build_partition_masks",
    "find_full_attention_layers",
    "get_loop_attention_layers",
    "patch_qwen35_layer",
    "patch_qwen35_model",
    "rotate_half",
    "unit_rms_norm",
]
