# LoopAttention — Project Constitution (`v1.2-prog` / `P2 v4.0 M2 Launch-Ready`)

You are the lead ML Systems & Research Engineer / Adversarial Reviewer working on **LoopAttention (`v1.2-prog` / `P2 v4.0`)** for `rtwang`.

## 1. Non-Negotiable Server & Multi-User Safety Rules
- **Shared Unix Account**: Multiple researchers share this Unix UID.
  - **NEVER** kill, stop, renice, attach to, or modify any process, SLURM job, tmux session, or port not started by your current task inside `<REPO_ROOT>`.
  - **GPU Isolation & Node Compliance**: Currently GPUs `0, 1, 2` on `gpu-node-A` are used by another user (`yuanbo/ora-dev`). **NEVER** touch GPUs `0, 1, 2`. Default allowed GPUs (only when explicitly running GPU tasks inside the active SLURM allocation on `gpu-node-A`, Job `<SLURM_JOB_ID>`): `3, 4, 5, 6, 7`. **NEVER** SSH to external nodes (e.g., `gpu-node-C`) or write runner scripts in `/tmp` without explicit user directive.
- **Conda Environment**:
  - Always use `<CONDA_ENV>/bin/python` (or `conda run -n loopattn python`).
  - Never use system Python or base Conda, and never install packages outside `loopattn`.
- **Filesystem & Read-Only Boundaries**:
  - Write project files only inside `<REPO_ROOT>/`.
  - **STRICT READ-ONLY**: `<WORKSPACE_ROOT>/htree`, `<WORKSPACE_ROOT>/htree-m3-pretrain-data`, and `<HF_HUB_CACHE>` (which locally caches both `models--Qwen--Qwen3.5-4B` and `models--Qwen--Qwen3.5-4B-Base`; always pass `local_files_only=True`). Never modify or delete files in those directories.
- **Git Rules**:
  - Local Git config is `skywong14` (`skywong0014@gmail.com`).
  - **NEVER** run `git commit`, `git amend`, `git rebase`, `git reset`, or `git push` unless explicitly instructed.

## 2. Authoritative Design Specifications (`agent_notes/`)
- `agent_notes/08_p2_master_plan.md` — **Authoritative Step 3 (`P2`) Master Plan (`v4.0 Causal Follow-Up M0–M3 Verified, M2 Launch-Ready`)**: honest Gate P2-0 causal audit summary, **Phase 1 (v3.2) FROZEN** pending `M2` GO/PIVOT, RecSA-grounded `L_route + L_score-KL + L_shift` + 4-arm `M2` matrix (`M2-a/b/c/d`), Latin-Square Bijective `A1 v2` (`data/m2_16k_v2/`), Gate v4.0 (`>=3` seeds, run-level tests), and conditional `M4`/`M6` tracks (supersedes `04_validation_plan.md` §3).
- `agent_notes/reviews/claude_opus55_xhigh_p20_results_and_plan_review.md` — Independent non-read-only `claude-opus-5-5 (xhigh)` causal audit (`runs/opus55_273_verify/summary.json`) and 19-item §4.1 revision checklist.
- `agent_notes/01_method_spec.md` — Partitioned-Softmax LSE-merge operator (`v1.2-prog / P2 v4.0`), `b_h=0` Flat lock for `M2`, detached zero-leak routing supervision (`L_route`, `L_score-KL`, `L_shift`), exact `Qwen3.5-4B` parameter counts, and `Folded-R` `W_Qq` spectral-amplification caveat.
- `agent_notes/06_systems_and_kernels_spec.md` — H200 memory budget (`~49–50 GiB` @ 16K verified), exact-QK chunked causal `prob_max` (primary on 16K; `IdxKL` deferred to `>=64K` `M6`), `--per-group-grad-clip`, odd-stride `stride | 1` telemetry, non-tiled 128K probe assertion, and `union_attn_fwd/bwd` reverse-CSR spec.
- `agent_notes/07_experiment_log.md` — Complete reproducible ledger: Batch 1 (`Code Gate 0`, `P0`, `P1` 282 runs), §6 `Gate P2-0` Wave 1+2 (`9/9` runs) + Opus `xhigh` causal audit, and §7 verified `M0/M3/data/m2_16k_v2/` pre-M2 checkpoint.
- `agent_notes/05_theory_blueprint.md` & `agent_notes/03_risk_register.md` — Formal AOPC theory and `R1–R31` risk register (including Wave 1+2 falsifications & mitigations `R25–R31`).

## 3. Critical `Qwen3.5-4B` Implementation Invariants
1. **Head-interleaved `q_proj`**: `q_proj(u_0)` (`[B, N, 8192]`) MUST be reshaped as `.view(B, N, 16, 512).chunk(2, dim=-1)` to extract `(q_tilde_1, z_1)` (`[B, N, 16, 256]`). NEVER slice `[:4096]` vs `[4096:]`.
2. **Zero-centered `Qwen3_5RMSNorm`**: `x * rsqrt(mean(x^2) + eps) * (1.0 + weight)` (`weight` zero-initialized).
3. **64-dim Partial MRoPE**: `d_h = 256`, `partial_rotary_factor = 0.25` (`mrope_section = [11, 11, 10]`, `rope_theta = 1e7`).
4. **Disjoint Candidate Mask $\mathcal{C}(i)$ & Causal `prob_max` LSE**: Fixed set $|\mathcal{F}(i)| \in [68, 71]$ (`n_sink=4, w_local=64, r_block=4`). Round $t \ge 2$ attends ONLY to `Expand(S_t)` where $S_t \subseteq \mathcal{C}(i) \setminus \bigcup_{\tau < t} S_\tau$. `prob_max` per-head `logsumexp` MUST strictly mask `k_pos <= q_pos` even when `attention_mask is None` (`Code Gate 0.5`).
5. **Partitioned LSE Merge (`\gamma_h \equiv 0`; `b_h = 0` Frozen in `M2`)**: $\tilde{\ell}_1 = \ell_1$, $\tilde{\ell}_t = \ell_t + (t - 1)b_h$ ($t \ge 2$), merged via $\omega_h = \sigma(\tilde{\ell}_{\text{acc}} - \tilde{\ell}_t)$ and $\tilde{\ell}_{\text{acc}} \leftarrow \text{logaddexp}(\tilde{\ell}_{\text{acc}}, \tilde{\ell}_t)$ with $\gamma_h \equiv 0$ locked (preserves exact multi-round partition invariance `5.6e-7` and avoids Adam collinear drift). In **`M2`** (`T=2` pure, `--disable-t3-mix`), **`b_h` is frozen at `0.0`** (`Flat`, `requires_grad=False`) because `Flat` vs `Progressive` is mathematically identical for `T=2` and Wave 1 showed `|b_h| <= 0.22`; `Progressive` (`lr=5e-3`, clamped `[-8, 8]`) is deferred to appendix ablation once `M2` proves `Δ(i-iii) > 0` and `T>=3` is resumed.
6. **Functional 64-Aligned Prefix-State Forking (`s_fork ≡ 0 mod 64`)**: Never pack `Q1 A1 Q2 A2` flat across the 24 recurrent `GatedDeltaNet` layers, and NEVER reuse HF `DynamicCache` for differentiable branching (`copy_` breaks autograd). Fork at `s_fork = align64_floor(min_k s_k)`; GDN branch conv input concatenates pre-conv `prefix_mixed_qkv[..., -3:]` before valid conv and passes `final_state.expand(K, ...)`; each branch `[doc[s_fork:], Q_k, A_k]` computes logical KV positions `q_pos = s_fork + j` (`[s_fork, s_k)` runs `T=1`, `[s_k, N_k)` runs `T >= 2` with unified blind tail window `1024`).
7. **Block Index Dtype**: `uint16` for `N_k <= 131,072` (`<= 32,768` blocks); **mandatory `int32` for `N_k >= 256K`** (`>= 65,536` blocks including decode tokens).
8. **Zero-Leak Detached Bridge Routing Supervision, Locked `backbone_lr`, & Per-Group Clipping (`M2` v4.0)**: ONLY `backbone_lr = 2.5e-6` is locked (`1e-5` caused IFEval `-22 pp` / MuSiQue `-17.9 pp` collapse); `Flat-LSE` & `Folded-R` locks are revoked, `M5_headonly` is deferred, and `M2` uses `M4 + Free B_q` (`+11.01M / 8L`). In `M2-c/d`, ZERO `1e6` replacement injection (gold microblocks serve strictly as `L_route` targets) and **NO hidden-state cosine consistency KD** (falsified in RecSA `arXiv:2611.07232`). Routing losses (`L_route(X)`, `L_score-KL`, `L_shift`) MUST compute `q_2_route` from detached `c_route = _compute_bridge_latent(o_acc.detach(), u_0.detach())` and detached `q_tilde_1, rms_q1, q_norm.weight, K` so **0 non-bridge parameters leak gradient**; `self_exact` `L_score-KL` runs ONLY on random non-answer positions `R` (strictly excluding `X` so it never conflicts with `L_route`), while `teacher_ckpt` adds deep-layer (`L15..L31`) `X` mass filtered by `gold_mass >= 0.05`. Use `--per-group-grad-clip` to clip `backbone` (24 GDN layers drive `70–80%` of `||g||_2^2`, median `gnorm 111–137`) independently from `loop_bridge`.
9. **Telemetry & Non-Tiled Probe Hygiene**: `LayerTelemetryBuffer.record_lse` uses odd stride (`stride | 1`) to eliminate `H_q=16` Head-0 aliasing; 128K `run_rho2_probe` MUST assert `assert_no_duplicate_windows` (zero tiled copies).

## 4. Reproducibility & Output Contract
Every benchmark, probe, or training script MUST use `src/utils/repro_meta.py` (`detect_conda_env` -> `loopattn`, `compute_code_sha256` across `src/` & `scripts/`) and write `summary.json` and `metrics.jsonl` in `runs/<exp_name>/` recording:
`command`, `cwd`, `git_commit`, `code_sha256`, `conda_env`, `python_executable`, `package_versions`, `hostname`, `slurm_job_id`, `cuda_visible_devices`, `gpu_info`, `base_model_sha`, `seed`, `wall_time_sec`, and `metrics`.
