#!/usr/bin/env python
"""Zero-training depth-starved (DS) pre-gate for Exp-1.

Wraps `probe_causal_suite.py` and adds `DS<mode>` variants: <mode> runs only on the full-attention layers listed in
env `DS_KEEP` (default "19,27"); every other LoopAttention layer is forced to one-shot B=0 (only F(i) = 4 sinks + 64-token
local window) in the 1024-token tail (question + decode). The shared prefix prefill is unchanged (T1_64 everywhere),
so DS only removes *query-time* remote retrieval depth. All interventions are reversible runtime attribute changes.
"""
from __future__ import annotations

import contextlib
import os
import sys
from pathlib import Path
from typing import Any, Iterator

sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe_causal_suite as pcs  # noqa: E402

KEEP = {int(x) for x in os.environ.get("DS_KEEP", "19,27").split(",") if x.strip()}
_ORIG_MODE_CTX = pcs.mode_ctx


@contextlib.contextmanager
def ds_mode_ctx(model: Any, mode: str) -> Iterator[None]:
    if not mode.startswith("DS"):
        with _ORIG_MODE_CTX(model, mode):
            yield
        return
    with _ORIG_MODE_CTX(model, mode[2:]):
        saved = []
        for m in pcs.get_loop_attention_layers(model):
            if int(m.layer_idx) in KEEP:
                continue
            saved.append((m, m.mode, m.num_rounds, m.B_total, m.B_1, m.B_2, m.round_budgets))
            m.mode, m.num_rounds, m.B_total, m.B_1, m.B_2, m.round_budgets = "one_shot_sparse", 1, 0, None, None, None
        try:
            yield
        finally:
            for m, mo, nr, bt, b1, b2, rb in saved:
                m.mode, m.num_rounds, m.B_total, m.B_1, m.B_2, m.round_budgets = mo, nr, bt, b1, b2, rb


pcs.mode_ctx = ds_mode_ctx

if __name__ == "__main__":
    print(f"[DS] keep layers = {sorted(KEEP)}", flush=True)
    pcs.main()
