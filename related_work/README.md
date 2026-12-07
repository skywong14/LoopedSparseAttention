# Related Work Library (51 Papers)

This directory contains full PDFs, sanitized full-text extractions, and structured overlap/mechanism notes for 51 papers surveyed for **Looped / Iterative Value-Conditioned Sparse Attention (Read-then-Route)**.

- `papers.json`: Master metadata list (51 arXiv IDs, priority tiers, categories).
- `fetch_papers.py`: Reproducible script (run with `conda run -n loopattn python related_work/fetch_papers.py ...`) to resolve, discover, download, and extract text.
- `pdfs/`: Original arXiv PDFs (`<key>_<arxiv_id>.pdf`).
- `txt/`: Sanitized UTF-8 page-marked full text (`=== page N ===`).
- `notes/`: 51 per-paper structured Markdown notes (`<key>.md`) + combined JSON database (`notes/_all.json`).

## Highest-Priority Papers to Reference
- **High Overlap (1)**: `notes/mura.md` (`2610.25250`, Multi-Hop Retrieval Attention — graph-expansion multi-hop over shared KV).
- **Medium Overlap (6)**: `notes/graph_machine.md` (`2609.02881`), `notes/nexus.md` (`2512.03377`), `notes/depth_cache.md` (`2604.17935`), `notes/chacal.md` (`2410.05565`), `notes/memn2n.md` (`1503.08895`), `notes/sanford_logdepth.md` (`2402.09268`).
- **Key Baselines, Recipes & Mechanistic Support**: `notes/dsa_v32.md` (`2512.02556`), `notes/qsa.md` (`2608.30320`), `notes/clsa.md` (`2606.06467`), `notes/hysparse.md` (`2602.03560`), `notes/hysparse2.md` (`2609.26368`), `notes/zha_tree_indexer.md` (`2610.42112`), `notes/wise_routing_stable.md` (`2609.27373`), `notes/query_handoff.md` (`2610.34639`), `notes/key_handoff.md` (`2609.32942`), `notes/twohop_mech.md` (`2502.13913`), `notes/how_to_loop.md` (`2610.40325`).
