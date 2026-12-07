"""P0.5: Union-tile inflation factor rho and PG19 l -> l+4 delta-attention lookahead probe."""
from __future__ import annotations

import math
import random
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Qwen3_5ForCausalLM
from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb

from src.p0_probes import (
    DEFAULT_N_SINK,
    DEFAULT_R_BLOCK,
    DEFAULT_W_LOCAL,
    apply_partial_rope,
    legal_remote_block_mask,
    rms_norm_no_param,
)
from src.p0_probes.haystack import PG19Corpus
from src.p0_probes.vt_final import _extract_qwen35_attn_tensors


class _DeltaLookaheadProbe(nn.Module):
    """Low-rank lookahead probe predicting next global layer's newly attended blocks."""

    def __init__(self, rank: int = 128, input_mask: str = "both") -> None:
        super().__init__()
        self.input_mask = input_mask
        self.A = nn.Linear(6656, rank, bias=False)
        nn.init.normal_(self.A.weight, mean=0.0, std=1.0 / math.sqrt(6656.0))
        # Predict 4 GQA-group key-matching query vectors of dim 256 -> 1024
        self.B = nn.Linear(rank, 4 * 256, bias=False)
        nn.init.zeros_(self.B.weight)
        self.log_temp = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        a_1: torch.Tensor,
        u_0: torch.Tensor,
        k_blk: torch.Tensor,
        cos_q: torch.Tensor,
        sin_q: torch.Tensor,
    ) -> torch.Tensor:
        """Return block logits `[N_q, n_blocks]` from `a_1 [N_q, 16, 256]`, `u_0 [N_q, 2560]`, `k_blk [4, n_blocks, 256]`."""
        a_n = rms_norm_no_param(a_1.float()).flatten(-2)
        u_n = rms_norm_no_param(u_0.float())
        if self.input_mask == "u0_only":
            a_n = torch.zeros_like(a_n)
        elif self.input_mask == "a1_only":
            u_n = torch.zeros_like(u_n)
        x = torch.cat([a_n, u_n], dim=-1)
        q_pred = self.B(self.A(x)).view(-1, 4, 256)  # [N_q, 4, 256]
        q_pred = apply_partial_rope(
            q_pred,
            cos_q.float().unsqueeze(1),
            sin_q.float().unsqueeze(1),
        )
        scale = (256.0 ** -0.5) * torch.exp(self.log_temp.clamp(-2.0, 2.0))
        # [N_q, 4, n_blocks] -> mean across 4 groups -> [N_q, n_blocks]
        logits = torch.einsum("ngd,gbd->ngb", q_pred, k_blk.float()).mean(dim=1) * scale
        return logits


def _eval_lookahead_metrics(
    logits: torch.Tensor,
    p_target: torch.Tensor,
    c_mask: torch.Tensor,
    top_k_blocks: int = 128,
) -> dict[str, float]:
    masked_logits = logits.masked_fill(~c_mask, float("-inf"))
    log_pred = F.log_softmax(masked_logits, dim=-1)
    pred_probs = log_pred.exp()
    # Soft KL(p_target || pred_probs) = sum p_target * (log p_target - log_pred)
    safe_target = p_target.clamp(min=1e-12)
    kl = (p_target * (safe_target.log() - log_pred)).masked_fill(~c_mask, 0.0).sum(dim=-1).mean()

    cos = F.cosine_similarity(pred_probs, p_target, dim=-1).mean()

    k_eff = min(top_k_blocks, int(c_mask.sum(dim=-1).min().item()))
    if k_eff <= 0:
        return {"kl": float(kl.item()), "cosine": float(cos.item()), "mass_recall": 0.0, "oracle_mass": 0.0}

    top_pred_idx = torch.topk(masked_logits, k=k_eff, dim=-1).indices
    captured_mass = p_target.gather(dim=-1, index=top_pred_idx).sum(dim=-1)
    top_oracle_idx = torch.topk(p_target, k=k_eff, dim=-1).indices
    oracle_mass = p_target.gather(dim=-1, index=top_oracle_idx).sum(dim=-1).clamp(min=1e-8)

    return {
        "kl": float(kl.item()),
        "cosine": float(cos.item()),
        "mass_recall": float(captured_mass.mean().item()),
        "normalized_recall": float((captured_mass / oracle_mass).mean().item()),
    }


def _train_lookahead_probe(
    tr_a1: torch.Tensor,
    tr_u0: torch.Tensor,
    tr_cos: torch.Tensor,
    tr_sin: torch.Tensor,
    tr_target: torch.Tensor,
    tr_mask: torch.Tensor,
    te_a1: torch.Tensor,
    te_u0: torch.Tensor,
    te_cos: torch.Tensor,
    te_sin: torch.Tensor,
    te_target: torch.Tensor,
    te_mask: torch.Tensor,
    k_blk_tr: list[torch.Tensor],
    tr_seq_ids: torch.Tensor,
    k_blk_te: list[torch.Tensor],
    te_seq_ids: torch.Tensor,
    input_mask: str,
    rank: int,
    epochs: int,
    lr: float,
    device: torch.device,
    seed: int,
) -> dict[str, float]:
    torch.manual_seed(seed)
    probe = _DeltaLookaheadProbe(rank=rank, input_mask=input_mask).to(device)
    decay_params = [p for p in probe.parameters() if p.requires_grad and p.ndim >= 2]
    no_decay_params = [p for p in probe.parameters() if p.requires_grad and p.ndim < 2]
    opt = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": 0.01},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=lr,
    )

    probe.train()
    for _ in range(epochs):
        for s_id in torch.unique(tr_seq_ids).tolist():
            sel = tr_seq_ids == s_id
            k_blk = k_blk_tr[int(s_id)].to(device)
            a1_b = tr_a1[sel].to(device)
            u0_b = tr_u0[sel].to(device)
            cos_b = tr_cos[sel].to(device)
            sin_b = tr_sin[sel].to(device)
            tgt_b = tr_target[sel].to(device)
            msk_b = tr_mask[sel].to(device)
            logits = probe(a1_b, u0_b, k_blk, cos_b, sin_b).masked_fill(~msk_b, float("-inf"))
            log_p = F.log_softmax(logits, dim=-1)
            loss = -(tgt_b * log_p).masked_fill(~msk_b, 0.0).sum(dim=-1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    probe.eval()
    with torch.no_grad():
        all_logits: list[torch.Tensor] = []
        all_tgts: list[torch.Tensor] = []
        all_msks: list[torch.Tensor] = []
        for s_id in torch.unique(te_seq_ids).tolist():
            sel = te_seq_ids == s_id
            k_blk = k_blk_te[int(s_id)].to(device)
            logits = probe(
                te_a1[sel].to(device),
                te_u0[sel].to(device),
                k_blk,
                te_cos[sel].to(device),
                te_sin[sel].to(device),
            ).cpu()
            all_logits.append(logits)
            all_tgts.append(te_target[sel].cpu())
            all_msks.append(te_mask[sel].cpu())
        return _eval_lookahead_metrics(
            torch.cat(all_logits, dim=0),
            torch.cat(all_tgts, dim=0),
            torch.cat(all_msks, dim=0),
        )


def run_p0_5_pg19_lookahead_and_sys(
    model: Qwen3_5ForCausalLM,
    corpus: PG19Corpus,
    full_layers: Sequence[int],
    seq_len: int = 8192,
    num_seqs: int = 4,
    budgets: Sequence[int] = (512, 1024, 2048),
    lookahead_rank: int = 128,
    lookahead_epochs: int = 40,
    lookahead_q_per_seq: int = 256,
    n_sink: int = DEFAULT_N_SINK,
    w_local: int = DEFAULT_W_LOCAL,
    r_block: int = DEFAULT_R_BLOCK,
    q_chunk_size: int = 256,
    seed: int = 42,
) -> dict[str, Any]:
    """P0.5: Measure union-tile inflation rho (16 queries) and l -> l+4 delta-attention predictability."""
    rng = random.Random(seed)
    device = next(model.parameters()).device

    max_b = max(budgets)
    # Start query window where legal remote blocks >= max_b // r_block, aligned to 16
    min_q_pos = max(seq_len // 2, max_b + w_local + n_sink + r_block)
    if min_q_pos >= seq_len - 16:
        min_q_pos = max(w_local + n_sink + r_block + 16, seq_len // 2)
    q_start = (min_q_pos // 16) * 16
    q_end = (seq_len // 16) * 16
    q_count = q_end - q_start
    if q_count < 16:
        raise ValueError(f"seq_len={seq_len} too small for 16-query tile window")

    n_blocks = seq_len // r_block
    # Subsampled positions for l -> l+4 lookahead
    sub_stride = max(1, q_count // lookahead_q_per_seq)
    sub_rel_idx = torch.arange(0, q_count, sub_stride, dtype=torch.long)[:lookahead_q_per_seq]
    sub_abs_pos = q_start + sub_rel_idx  # [n_sub]

    # Collect rho values per (layer, budget) and lookahead features per (seq_idx, layer)
    rho_records: dict[int, dict[int, list[torch.Tensor]]] = {
        l_idx: {b: [] for b in budgets} for l_idx in full_layers
    }
    seq_layer_cache: list[dict[int, dict[str, torch.Tensor]]] = []

    cur_cache: dict[int, dict[str, torch.Tensor]] = {}
    originals: dict[int, Any] = {}
    try:
        for layer_idx in full_layers:
            attn_mod = model.model.layers[layer_idx].self_attn
            originals[layer_idx] = attn_mod.forward

            def _make_hook(mod: torch.nn.Module, l_idx: int) -> Any:
                def _wrapped(
                    hidden_states: torch.Tensor,
                    position_embeddings: tuple[torch.Tensor, torch.Tensor],
                    attention_mask: torch.Tensor | None,
                    past_key_values: Any = None,
                    **kwargs: Any,
                ) -> tuple[torch.Tensor, torch.Tensor | None]:
                    o_proj_out, u_0, q_tilde_1, _, a_1, _, attn_w = _extract_qwen35_attn_tensors(
                        mod,
                        hidden_states,
                        position_embeddings,
                        attention_mask,
                        past_key_values=past_key_values,
                        **kwargs,
                    )
                    with torch.no_grad():
                        inp_s = hidden_states.shape[:-1]
                        hs = (*inp_s, -1, mod.head_dim)
                        q_states = mod.q_norm(q_tilde_1.view(hs)).transpose(1, 2)  # [1, 16, N, 256]
                        k_states = mod.k_norm(mod.k_proj(hidden_states).view(hs)).transpose(1, 2)  # [1, 4, N, 256]
                        cos, sin = position_embeddings
                        q_states, k_states = apply_rotary_pos_emb(q_states, k_states, cos, sin)

                        k_pos = torch.arange(seq_len, device=device, dtype=torch.long)
                        q_g = q_states.view(1, 4, 4, seq_len, mod.head_dim)
                        k_exp = k_states.unsqueeze(2)  # [1, 4, 1, N, 256]

                        bar_a_chunks: list[torch.Tensor] = []
                        # Chunk over [q_start, q_end) in multiples of 16
                        chunk_sz = max(16, (q_chunk_size // 16) * 16)
                        for qs in range(q_start, q_end, chunk_sz):
                            qe = min(qs + chunk_sz, q_end)
                            qc = qe - qs
                            n_tiles = qc // 16
                            q_pos = torch.arange(qs, qe, device=device, dtype=torch.long)
                            causal_ok = k_pos.unsqueeze(0) <= q_pos.unsqueeze(1)  # [qc, N]

                            logits = (
                                torch.matmul(
                                    q_g[:, :, :, qs:qe, :].float(),
                                    k_exp.float().transpose(-1, -2),
                                )
                                * mod.scaling
                            )
                            logits = logits.masked_fill(~causal_ok[None, None, None, :, :], float("-inf"))
                            probs = torch.softmax(logits, dim=-1)  # [1, 4, 4, qc, N]

                            # GQA-group block score: sum over 4 heads in group and r_block=4 tokens
                            g_probs = probs.sum(dim=2).squeeze(0)  # [4, qc, N]
                            blk_scores = g_probs[:, :, : n_blocks * r_block].view(
                                4, qc, n_blocks, r_block
                            ).sum(dim=-1)  # [4, qc, n_blocks]

                            # Head-averaged block mass bar_A^(l) [qc, n_blocks]
                            bar_a_chunks.append(blk_scores.mean(dim=0) / 4.0)

                            c_mask = legal_remote_block_mask(
                                q_pos, n_blocks, n_sink=n_sink, w_local=w_local, r_block=r_block
                            )
                            blk_masked = blk_scores.masked_fill(~c_mask.unsqueeze(0), float("-inf"))
                            max_legal = int(c_mask.sum(dim=-1).max().item())

                            for budget_b in budgets:
                                k_sel = min(budget_b // r_block, max_legal)
                                if k_sel <= 0:
                                    continue
                                top_idx = torch.topk(blk_masked, k=k_sel, dim=-1).indices  # [4, qc, k_sel]
                                sel_blk = torch.zeros(
                                    (4, qc, n_blocks), dtype=torch.bool, device=device
                                )
                                sel_blk.scatter_(-1, top_idx, True)
                                sel_blk = sel_blk & c_mask.unsqueeze(0)
                                # Group into 16-query tiles -> [4, n_tiles, 16, n_blocks]
                                sel_tiles = sel_blk.view(4, n_tiles, 16, n_blocks)
                                union_sz = sel_tiles.any(dim=2).sum(dim=-1).float()  # [4, n_tiles]
                                single_sz = sel_tiles[:, :, 0, :].sum(dim=-1).float().clamp(min=1.0)
                                rho = union_sz / single_sz
                                rho_records[l_idx][budget_b].append(rho.reshape(-1).cpu())

                        bar_a_all = torch.cat(bar_a_chunks, dim=0)  # [q_count, n_blocks]
                        k_blk = (
                            k_states[0, :, : n_blocks * r_block, :]
                            .view(4, n_blocks, r_block, mod.head_dim)
                            .mean(dim=2)
                            .detach()
                            .cpu()
                        )
                        cur_cache[l_idx] = {
                            "u_0": u_0[0, sub_abs_pos, :].detach().cpu(),
                            "a_1": a_1[0, sub_abs_pos, :, :].detach().cpu(),
                            "bar_A": bar_a_all[sub_rel_idx, :].detach().cpu(),
                            "k_blk": k_blk,
                            "cos_q": cos[0, sub_abs_pos, :].detach().cpu(),
                            "sin_q": sin[0, sub_abs_pos, :].detach().cpu(),
                        }
                    return o_proj_out, attn_w

                return _wrapped

            attn_mod.forward = _make_hook(attn_mod, layer_idx)

        for _ in range(num_seqs):
            cur_cache.clear()
            toks = corpus.sample_slice(seq_len, rng)
            input_ids = torch.tensor([toks], dtype=torch.long, device=device)
            with torch.no_grad():
                _ = model(input_ids=input_ids, use_cache=False)
            seq_layer_cache.append(dict(cur_cache))
    finally:
        for layer_idx, orig_fn in originals.items():
            model.model.layers[layer_idx].self_attn.forward = orig_fn

    # Aggregate Union-Tile Inflation rho stats
    rho_summary: dict[str, Any] = {}
    for b_val in budgets:
        all_rho_b: list[torch.Tensor] = []
        per_layer_b: dict[str, dict[str, float]] = {}
        for l_idx in full_layers:
            chunks = rho_records[l_idx][b_val]
            if not chunks:
                per_layer_b[str(l_idx)] = {"mean": 0.0, "p50": 0.0, "p90": 0.0, "max": 0.0}
                continue
            vals = torch.cat(chunks, dim=0)
            all_rho_b.append(vals)
            per_layer_b[str(l_idx)] = {
                "mean": float(vals.mean().item()),
                "p50": float(torch.quantile(vals, 0.50).item()),
                "p90": float(torch.quantile(vals, 0.90).item()),
                "max": float(vals.max().item()),
            }
        overall = torch.cat(all_rho_b, dim=0) if all_rho_b else torch.zeros(1)
        rho_summary[f"B{b_val}"] = {
            "overall": {
                "mean": float(overall.mean().item()),
                "p50": float(torch.quantile(overall, 0.50).item()),
                "p90": float(torch.quantile(overall, 0.90).item()),
                "max": float(overall.max().item()),
            },
            "per_layer": per_layer_b,
        }

    # Evaluate l -> l+4 delta lookahead predictability
    c_mask_sub = legal_remote_block_mask(
        sub_abs_pos, n_blocks, n_sink=n_sink, w_local=w_local, r_block=r_block
    )  # [n_sub, n_blocks]

    lookahead_summary: dict[str, Any] = {}
    for l_curr, l_next in zip(full_layers[:-1], full_layers[1:]):
        pair_key = f"L{l_curr}->L{l_next}"
        a1_list, u0_list, cos_list, sin_list, tgt_list, msk_list, sid_list, kblk_list = (
            [],
            [],
            [],
            [],
            [],
            [],
            [],
            [],
        )
        for s_idx, cache in enumerate(seq_layer_cache):
            bar_curr = cache[l_curr]["bar_A"]
            bar_next = cache[l_next]["bar_A"]
            delta_a = F.relu(bar_next - bar_curr).masked_fill(~c_mask_sub, 0.0)
            mass = delta_a.sum(dim=-1, keepdim=True)
            active = (mass.squeeze(-1) > 1e-4)
            if int(active.sum().item()) < 4:
                active = torch.ones_like(active, dtype=torch.bool)
                mass = delta_a.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            p_delta = delta_a[active] / mass[active]

            a1_list.append(cache[l_curr]["a_1"][active])
            u0_list.append(cache[l_curr]["u_0"][active])
            cos_list.append(cache[l_curr]["cos_q"][active])
            sin_list.append(cache[l_curr]["sin_q"][active])
            tgt_list.append(p_delta)
            msk_list.append(c_mask_sub[active])
            sid_list.append(torch.full((int(active.sum().item()),), s_idx, dtype=torch.long))
            kblk_list.append(cache[l_next]["k_blk"])

        if num_seqs >= 2:
            split_seq = max(1, (num_seqs * 3) // 4)
            tr_a1 = torch.cat(a1_list[:split_seq], dim=0)
            tr_u0 = torch.cat(u0_list[:split_seq], dim=0)
            tr_cos = torch.cat(cos_list[:split_seq], dim=0)
            tr_sin = torch.cat(sin_list[:split_seq], dim=0)
            tr_tgt = torch.cat(tgt_list[:split_seq], dim=0)
            tr_msk = torch.cat(msk_list[:split_seq], dim=0)
            tr_sid = torch.cat(sid_list[:split_seq], dim=0)
            k_blk_tr = kblk_list[:split_seq]

            te_a1 = torch.cat(a1_list[split_seq:], dim=0)
            te_u0 = torch.cat(u0_list[split_seq:], dim=0)
            te_cos = torch.cat(cos_list[split_seq:], dim=0)
            te_sin = torch.cat(sin_list[split_seq:], dim=0)
            te_tgt = torch.cat(tgt_list[split_seq:], dim=0)
            te_msk = torch.cat(msk_list[split_seq:], dim=0)
            te_sid = torch.cat(sid_list[split_seq:], dim=0) - split_seq
            k_blk_te = kblk_list[split_seq:]
        else:
            # Single-sequence smoke split: 75% train positions, 25% held-out positions
            n_tot = a1_list[0].shape[0]
            split_q = max(2, (n_tot * 3) // 4)
            tr_a1, te_a1 = a1_list[0][:split_q], a1_list[0][split_q:]
            tr_u0, te_u0 = u0_list[0][:split_q], u0_list[0][split_q:]
            tr_cos, te_cos = cos_list[0][:split_q], cos_list[0][split_q:]
            tr_sin, te_sin = sin_list[0][:split_q], sin_list[0][split_q:]
            tr_tgt, te_tgt = tgt_list[0][:split_q], tgt_list[0][split_q:]
            tr_msk, te_msk = msk_list[0][:split_q], msk_list[0][split_q:]
            tr_sid = torch.zeros(split_q, dtype=torch.long)
            te_sid = torch.zeros(n_tot - split_q, dtype=torch.long)
            k_blk_tr = kblk_list
            k_blk_te = kblk_list

        joint_m = _train_lookahead_probe(
            tr_a1, tr_u0, tr_cos, tr_sin, tr_tgt, tr_msk,
            te_a1, te_u0, te_cos, te_sin, te_tgt, te_msk,
            k_blk_tr, tr_sid, k_blk_te, te_sid,
            input_mask="both", rank=lookahead_rank, epochs=lookahead_epochs, lr=2e-3,
            device=device, seed=seed + l_curr,
        )
        u0_m = _train_lookahead_probe(
            tr_a1, tr_u0, tr_cos, tr_sin, tr_tgt, tr_msk,
            te_a1, te_u0, te_cos, te_sin, te_tgt, te_msk,
            k_blk_tr, tr_sid, k_blk_te, te_sid,
            input_mask="u0_only", rank=lookahead_rank, epochs=lookahead_epochs, lr=2e-3,
            device=device, seed=seed + l_curr,
        )
        lookahead_summary[pair_key] = {
            "joint": joint_m,
            "u0_only": u0_m,
            "mass_recall_gain": joint_m["mass_recall"] - u0_m["mass_recall"],
            "normalized_recall_gain": joint_m["normalized_recall"] - u0_m["normalized_recall"],
            "cosine_gain": joint_m["cosine"] - u0_m["cosine"],
        }

    return {
        "seq_len": seq_len,
        "num_seqs": num_seqs,
        "budgets": list(budgets),
        "union_tile_rho": rho_summary,
        "l_to_l4_lookahead": lookahead_summary,
    }


__all__ = ["run_p0_5_pg19_lookahead_and_sys"]
