#!/usr/bin/env python
"""Zero-training per-layer retrieval census. Adds modes `K<l1>.<l2>..._<base>`: <base> mode runs only on the listed
full-attention layers; all other LoopAttention layers are forced to one-shot B=0 (sinks + 64-token local window) in the
1024-token tail. Prefix prefill unchanged (T1_64). Reversible runtime attribute changes only."""
from __future__ import annotations

import contextlib
import sys
from pathlib import Path
from typing import Any, Iterator

sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe_causal_suite as pcs  # noqa: E402

_ORIG = pcs.mode_ctx


@contextlib.contextmanager
def census_mode_ctx(model: Any, mode: str) -> Iterator[None]:
    if not (mode.startswith("K") and "_" in mode):
        with _ORIG(model, mode):
            yield
        return
    head, base = mode.split("_", 1)
    keep = {int(x) for x in head[1:].split(".") if x}
    with _ORIG(model, base):
        saved = []
        for m in pcs.get_loop_attention_layers(model):
            if int(m.layer_idx) in keep:
                continue
            saved.append((m, m.mode, m.num_rounds, m.B_total, m.B_1, m.B_2, m.round_budgets))
            m.mode, m.num_rounds, m.B_total, m.B_1, m.B_2, m.round_budgets = "one_shot_sparse", 1, 0, None, None, None
        try:
            yield
        finally:
            for m, mo, nr, bt, b1, b2, rb in saved:
                m.mode, m.num_rounds, m.B_total, m.B_1, m.B_2, m.round_budgets = mo, nr, bt, b1, b2, rb


pcs.mode_ctx = census_mode_ctx

if __name__ == "__main__":
    pcs.main()
