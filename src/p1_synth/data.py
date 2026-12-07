"""Leak-free synthetic multi-hop graph generator and packed sequence dataset for P1."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Literal

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset

# Vocabulary layout (2066 tokens total)
NUM_ENTITIES = 2048
ENTITY_START = 0  # [0 .. 2047]
MAX_D_OUT = 4
REL_START = NUM_ENTITIES  # [2048 .. 2051]
REL_TOKENS = tuple(REL_START + r for r in range(MAX_D_OUT))
SINK_START = REL_START + MAX_D_OUT  # [2052 .. 2055]
NUM_SINKS = 4
SINK_TOKENS = tuple(SINK_START + i for i in range(NUM_SINKS))
SEP_TOKEN = SINK_START + NUM_SINKS  # 2056
GUARD_TOKEN = SEP_TOKEN + 1  # 2057
Q_START_TOKEN = GUARD_TOKEN + 1  # 2058
REL_NOP_TOKEN = Q_START_TOKEN + 1  # 2059
HOP_START = REL_NOP_TOKEN + 1  # [2060 .. 2063] for k in {1, 2, 3, 4}
HOP_TOKENS = tuple(HOP_START + i for i in range(4))
ANS_PROMPT_TOKEN = HOP_START + 4  # 2064
PAD_TOKEN = ANS_PROMPT_TOKEN + 1  # 2065
VOCAB_SIZE = PAD_TOKEN + 1  # 2066

# Sequence layout (seq_len = 2048)
SEQ_LEN = 2048
SINK_POS_START = 0
NUM_FACTS = 448
FACT_LEN = 4
FACT_START = 4  # [4 .. 1795]
FACT_END = FACT_START + NUM_FACTS * FACT_LEN  # 1796
NUM_GUARD = 32
GUARD_START = FACT_END  # [1796 .. 1827]
GUARD_END = GUARD_START + NUM_GUARD  # 1828
NUM_QUERIES = 16
QUERY_LEN = 8
QUERY_START = GUARD_END  # [1828 .. 1955]
QUERY_END = QUERY_START + NUM_QUERIES * QUERY_LEN  # 1956
PAD_START = QUERY_END  # [1956 .. 2047]
NUM_PAD = SEQ_LEN - PAD_START  # 92
MIN_CYCLE_LEN = 6
MAX_HOPS = 4


OrderMode = Literal["shuffled", "forward", "reverse"]


@dataclass(frozen=True)
class P1GraphConfig:
    """Configuration for leak-free synthetic multi-hop sequence generation."""

    d_out: int = 4
    order: OrderMode = "shuffled"
    num_facts: int = NUM_FACTS
    min_cycle_len: int = MIN_CYCLE_LEN
    min_chain_gap: int = 0

    def __post_init__(self) -> None:
        if self.d_out not in (1, 4):
            raise ValueError(f"d_out must be 1 or 4, got {self.d_out}")
        if self.order not in ("shuffled", "forward", "reverse"):
            raise ValueError(f"order must be shuffled/forward/reverse, got {self.order}")
        if self.num_facts != NUM_FACTS:
            raise ValueError(f"num_facts must be {NUM_FACTS} for seq_len={SEQ_LEN}, got {self.num_facts}")
        if self.min_cycle_len < MAX_HOPS + 2:
            raise ValueError(f"min_cycle_len must be >= {MAX_HOPS + 2}, got {self.min_cycle_len}")
        if self.min_chain_gap < 0:
            raise ValueError(f"min_chain_gap must be >= 0, got {self.min_chain_gap}")


@dataclass
class P1SequenceSample:
    """Single generated sequence and ground-truth multi-hop query metadata."""

    input_ids: np.ndarray  # [2048] int64
    segment_ids: np.ndarray  # [2048] int64 (0=sink/guard/pad, 1..448=facts, 449..464=queries)
    ans_positions: np.ndarray  # [16] int64
    targets: np.ndarray  # [16] int64 (entity ids in [0..2047])
    hops: np.ndarray  # [16] int64 (values in {1, 2, 3, 4})
    chain_fact_positions: list[list[int]]  # length 16, fact indices in [0..447] per query


def _sample_permutation_min_cycle(rng: np.random.Generator, n: int, min_cycle: int = 6) -> np.ndarray:
    """Sample a permutation on [0..n-1] where every cycle has length >= min_cycle."""
    if n < min_cycle:
        raise ValueError(f"n={n} must be >= min_cycle={min_cycle}")
    idx = np.arange(n, dtype=np.int64)
    for _ in range(512):
        perm = rng.permutation(n).astype(np.int64, copy=False)
        cur = perm
        has_short_cycle = False
        for _step in range(1, min_cycle):
            if np.any(cur == idx):
                has_short_cycle = True
                break
            cur = perm[cur]
        if not has_short_cycle:
            return perm

    # Fallback (probability < 1e-22 for min_cycle=6): construct a single uniform random cycle.
    order = rng.permutation(n).astype(np.int64, copy=False)
    perm = np.empty(n, dtype=np.int64)
    perm[order[:-1]] = order[1:]
    perm[order[-1]] = order[0]
    return perm


def _sample_queries_disjoint_edges(
    rng: np.random.Generator,
    perms: list[np.ndarray],
    active_entities: np.ndarray,
    d_out: int,
    hop_counts: list[int],
) -> list[tuple[int, list[int], int, list[tuple[int, int, int]]]]:
    """Sample 16 queries with distinct starting entities and pairwise-disjoint chain edges.

    Returns list of (e_0, rels, target_e_k, [(subj, rel, obj), ...]).
    """
    m_ent = len(active_entities)
    # Order longest chains first so greedy edge-disjoint sampling succeeds reliably.
    indexed_hops = sorted(enumerate(hop_counts), key=lambda x: -x[1])

    for _attempt in range(128):
        used_starts: set[int] = set()
        used_edges: set[tuple[int, int]] = set()
        results: list[tuple[int, list[int], int, list[tuple[int, int, int]]] | None] = [None] * len(hop_counts)
        failed = False

        for orig_idx, k in indexed_hops:
            cand_starts = rng.permutation(m_ent)
            found = False
            for start_local_np in cand_starts:
                start_local = int(start_local_np)
                if start_local in used_starts:
                    continue

                # Try to trace a k-hop edge-disjoint walk from start_local
                for _walk_try in range(4 if d_out > 1 else 1):
                    cur_local = start_local
                    rels: list[int] = []
                    walk_edges_local: list[tuple[int, int]] = []
                    walk_triples: list[tuple[int, int, int]] = []
                    ok = True
                    for _step in range(k):
                        rel_order = rng.permutation(d_out) if d_out > 1 else (0,)
                        picked_rel = -1
                        for r_np in rel_order:
                            r = int(r_np)
                            if (cur_local, r) not in used_edges and (cur_local, r) not in walk_edges_local:
                                picked_rel = r
                                break
                        if picked_rel < 0:
                            ok = False
                            break
                        nxt_local = int(perms[picked_rel][cur_local])
                        walk_edges_local.append((cur_local, picked_rel))
                        walk_triples.append(
                            (int(active_entities[cur_local]), picked_rel, int(active_entities[nxt_local]))
                        )
                        rels.append(picked_rel)
                        cur_local = nxt_local

                    if ok:
                        used_starts.add(start_local)
                        used_edges.update(walk_edges_local)
                        results[orig_idx] = (
                            int(active_entities[start_local]),
                            rels,
                            int(active_entities[cur_local]),
                            walk_triples,
                        )
                        found = True
                        break
                if found:
                    break
            if not found:
                failed = True
                break

        if not failed:
            return [r for r in results if r is not None]

    raise RuntimeError("Failed to sample disjoint multi-hop queries after 128 attempts.")


def _place_facts_ordered(
    rng: np.random.Generator,
    num_facts: int,
    queries: list[tuple[int, list[int], int, list[tuple[int, int, int]]]],
    all_edges: list[tuple[int, int, int]],
    order: OrderMode,
    min_chain_gap: int,
) -> tuple[list[tuple[int, int, int]], list[list[int]]]:
    """Place all 448 facts according to order mode and return fact list + chain positions."""
    chain_edge_set: set[tuple[int, int, int]] = set()
    for _e0, _rels, _ek, triples in queries:
        for t in triples:
            chain_edge_set.add(t)

    distractors = [e for e in all_edges if e not in chain_edge_set]
    rng.shuffle(distractors)

    if order == "shuffled" and min_chain_gap == 0:
        fact_perm = rng.permutation(num_facts)
        ordered_facts: list[tuple[int, int, int]] = [all_edges[int(i)] for i in fact_perm]
        edge_to_pos = {edge: pos for pos, edge in enumerate(ordered_facts)}
        chain_positions = [[edge_to_pos[t] for t in triples] for _e0, _rels, _ek, triples in queries]
        return ordered_facts, chain_positions

    # Ordered modes (forward / reverse) or spaced placement
    slots: list[tuple[int, int, int] | None] = [None] * num_facts
    chain_positions = [[] for _ in queries]

    if min_chain_gap == 0:
        # Uniformly partition positions among distractors and each query's chain edges
        all_pos = rng.permutation(num_facts)
        cursor = len(distractors)
        for pos in all_pos[:cursor]:
            pass
        distractor_positions = all_pos[:cursor]
        for idx, pos in enumerate(distractor_positions):
            slots[int(pos)] = distractors[idx]

        for q_idx, (_e0, _rels, _ek, triples) in enumerate(queries):
            k = len(triples)
            q_pos = sorted(int(p) for p in all_pos[cursor : cursor + k])
            cursor += k
            placed_pos = q_pos if order == "forward" else list(reversed(q_pos))
            for t, p in zip(triples, placed_pos):
                slots[p] = t
            chain_positions[q_idx] = placed_pos
    else:
        # Place chain edges respecting min_chain_gap intervening facts between adjacent hops
        step_min = min_chain_gap + 1
        placed = False
        for _attempt in range(128):
            slots = [None] * num_facts
            occupied = np.zeros(num_facts, dtype=bool)
            ok = True
            # Place longest chains first
            for q_idx in sorted(range(len(queries)), key=lambda idx: -len(queries[idx][3])):
                triples = queries[q_idx][3]
                k = len(triples)
                if k == 1:
                    free = np.flatnonzero(~occupied)
                    if len(free) == 0:
                        ok = False
                        break
                    p = int(rng.choice(free))
                    occupied[p] = True
                    q_pos = [p]
                else:
                    # Sample k free positions with consecutive gap >= step_min
                    found_seq: list[int] | None = None
                    for _try_seq in range(64):
                        span_max = num_facts - 1 - (k - 1) * step_min
                        if span_max < 0:
                            break
                        p0 = int(rng.integers(0, span_max + 1))
                        if occupied[p0]:
                            continue
                        seq = [p0]
                        cur_p = p0
                        seq_ok = True
                        for rem in range(k - 1, 0, -1):
                            lo = cur_p + step_min
                            hi = num_facts - (rem - 1) * step_min
                            cands = np.flatnonzero(~occupied[lo:hi]) + lo
                            if len(cands) == 0:
                                seq_ok = False
                                break
                            cur_p = int(rng.choice(cands))
                            seq.append(cur_p)
                        if seq_ok:
                            found_seq = seq
                            break
                    if found_seq is None:
                        ok = False
                        break
                    for p in found_seq:
                        occupied[p] = True
                    q_pos = found_seq

                if order == "shuffled":
                    rng.shuffle(q_pos)
                    placed_pos = q_pos
                elif order == "forward":
                    placed_pos = q_pos
                else:
                    placed_pos = list(reversed(q_pos))

                for t, p in zip(triples, placed_pos):
                    slots[p] = t
                chain_positions[q_idx] = placed_pos

            if ok:
                free_slots = np.flatnonzero(~occupied)
                assert len(free_slots) == len(distractors)
                for idx, pos in enumerate(free_slots):
                    slots[int(pos)] = distractors[idx]
                placed = True
                break

        if not placed:
            raise RuntimeError("Failed to place facts with min_chain_gap constraint.")

    assert all(s is not None for s in slots)
    return [s for s in slots if s is not None], chain_positions


def generate_p1_sequence(
    rng: np.random.Generator,
    cfg: P1GraphConfig,
    active_facts: int = NUM_FACTS,
    active_vocab: int = NUM_ENTITIES,
    max_hops_override: int | None = None,
) -> P1SequenceSample:
    """Generate one leak-free 2048-token sequence with active_facts facts and 16 packed queries."""
    d_out_eff = 1 if active_facts < 24 else cfg.d_out
    m_ent = max(cfg.min_cycle_len, active_facts // d_out_eff)
    if active_vocab < m_ent:
        raise ValueError(f"active_vocab={active_vocab} must be >= m_ent={m_ent}")
    active_entities = rng.choice(active_vocab, size=m_ent, replace=False).astype(np.int64, copy=False)

    perms = [_sample_permutation_min_cycle(rng, m_ent, cfg.min_cycle_len) for _ in range(d_out_eff)]

    all_edges: list[tuple[int, int, int]] = []
    for r in range(d_out_eff):
        perm_r = perms[r]
        for local_u in range(m_ent):
            local_v = int(perm_r[local_u])
            all_edges.append((int(active_entities[local_u]), r, int(active_entities[local_v])))

    # 4 queries each for k in {1, 2, 3, 4}, or uniform up to max_hops_override during curriculum
    if max_hops_override is None or max_hops_override >= MAX_HOPS:
        hop_counts = [1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4]
    else:
        hop_counts = [int(rng.integers(1, max_hops_override + 1)) for _ in range(NUM_QUERIES)]
    rng.shuffle(hop_counts)

    if active_facts < NUM_FACTS:
        # Curriculum batch: sample active_facts edges, respecting order mode when feasible
        if cfg.order != "shuffled" and active_facts >= 6:
            # Build ordered placement over active_facts slots (may repeat queries if m_ent < 16)
            kept_edges = list(all_edges[:active_facts])
            if cfg.order in ("forward", "reverse") and m_ent >= NUM_QUERIES and len(kept_edges) == len(all_edges):
                queries = _sample_queries_disjoint_edges(rng, perms, active_entities, d_out_eff, hop_counts)
                ordered_facts, chain_positions = _place_facts_ordered(
                    rng=rng,
                    num_facts=active_facts,
                    queries=queries,
                    all_edges=kept_edges,
                    order=cfg.order,
                    min_chain_gap=cfg.min_chain_gap,
                )
            else:
                # For tiny active_facts (e.g. 6), enforce chain ordering on single disjoint chain per query
                rng.shuffle(kept_edges)
                adj = {(s, r): o for s, r, o in kept_edges}
                edge_pos = {edge: pos for pos, edge in enumerate(kept_edges)}
                queries = []
                for k in hop_counts:
                    for _try in range(64):
                        start_idx = int(rng.integers(0, len(kept_edges)))
                        s0 = kept_edges[start_idx][0]
                        cur = s0
                        rels, triples = [], []
                        ok = True
                        for _st in range(k):
                            cands = [r for r in range(d_out_eff) if (cur, r) in adj]
                            if not cands:
                                ok = False
                                break
                            r = int(cands[int(rng.integers(0, len(cands)))])
                            nxt = adj[(cur, r)]
                            rels.append(r); triples.append((cur, r, nxt)); cur = nxt
                        if ok and (
                            k <= 1
                            or (cfg.order == "forward" and all(edge_pos[triples[i]] < edge_pos[triples[i + 1]] for i in range(k - 1)))
                            or (cfg.order == "reverse" and all(edge_pos[triples[i]] > edge_pos[triples[i + 1]] for i in range(k - 1)))
                        ):
                            queries.append((s0, rels, cur, triples))
                            break
                    else:
                        s0, r0, o0 = kept_edges[0]
                        queries.append((s0, [r0], o0, [(s0, r0, o0)]))
                ordered_facts = kept_edges
                chain_positions = [[edge_pos[t] for t in q[3]] for q in queries]
        else:
            rng.shuffle(all_edges)
            kept_edges = all_edges[:active_facts]
            adj = {(s, r): o for s, r, o in kept_edges}
            queries = []
            for k in hop_counts:
                for _try in range(64):
                    start_idx = int(rng.integers(0, len(kept_edges)))
                    s0 = kept_edges[start_idx][0]
                    cur = s0
                    rels = []
                    triples = []
                    ok = True
                    for _st in range(k):
                        cands = [r for r in range(d_out_eff) if (cur, r) in adj]
                        if not cands:
                            ok = False
                            break
                        r = int(cands[int(rng.integers(0, len(cands)))])
                        nxt = adj[(cur, r)]
                        rels.append(r)
                        triples.append((cur, r, nxt))
                        cur = nxt
                    if ok:
                        queries.append((s0, rels, cur, triples))
                        break
                else:
                    s0, r0, o0 = kept_edges[0]
                    queries.append((s0, [r0], o0, [(s0, r0, o0)]))
            ordered_facts = kept_edges
            edge_to_pos = {edge: pos for pos, edge in enumerate(ordered_facts)}
            chain_positions = [[edge_to_pos[t] for t in q[3]] for q in queries]
    elif cfg.order == "shuffled" and cfg.min_chain_gap == 0:
        # Distinct starting entities with arbitrary relation sequences
        starts = rng.choice(m_ent, size=NUM_QUERIES, replace=False)
        queries = []
        for q_idx, k in enumerate(hop_counts):
            cur_local = int(starts[q_idx])
            e0 = int(active_entities[cur_local])
            rels = [int(x) for x in rng.integers(0, d_out_eff, size=k)]
            triples = []
            for r in rels:
                nxt_local = int(perms[r][cur_local])
                triples.append((int(active_entities[cur_local]), r, int(active_entities[nxt_local])))
                cur_local = nxt_local
            ek = int(active_entities[cur_local])
            queries.append((e0, rels, ek, triples))
        ordered_facts, chain_positions = _place_facts_ordered(
            rng=rng,
            num_facts=cfg.num_facts,
            queries=queries,
            all_edges=all_edges,
            order=cfg.order,
            min_chain_gap=cfg.min_chain_gap,
        )
    else:
        queries = _sample_queries_disjoint_edges(rng, perms, active_entities, d_out_eff, hop_counts)
        ordered_facts, chain_positions = _place_facts_ordered(
            rng=rng,
            num_facts=cfg.num_facts,
            queries=queries,
            all_edges=all_edges,
            order=cfg.order,
            min_chain_gap=cfg.min_chain_gap,
        )

    input_ids = np.full(SEQ_LEN, PAD_TOKEN, dtype=np.int64)
    segment_ids = np.zeros(SEQ_LEN, dtype=np.int64)

    # [0..3]: 4 sink tokens
    input_ids[0:4] = SINK_TOKENS

    # [4..1795]: up to 448 facts x [<SEP>, subj, rel, obj]
    for f_idx, (subj, rel, obj) in enumerate(ordered_facts):
        base = FACT_START + f_idx * FACT_LEN
        input_ids[base] = SEP_TOKEN
        input_ids[base + 1] = subj
        input_ids[base + 2] = REL_TOKENS[rel]
        input_ids[base + 3] = obj
        segment_ids[base : base + FACT_LEN] = f_idx + 1

    # [1796..1827]: 32 guard tokens
    input_ids[GUARD_START:GUARD_END] = GUARD_TOKEN

    # [1828..1955]: 16 packed queries x 8 tokens
    ans_positions = np.empty(NUM_QUERIES, dtype=np.int64)
    targets = np.empty(NUM_QUERIES, dtype=np.int64)
    hops = np.empty(NUM_QUERIES, dtype=np.int64)

    for m, (e0, rels, ek, _triples) in enumerate(queries):
        k = len(rels)
        base = QUERY_START + m * QUERY_LEN
        input_ids[base] = Q_START_TOKEN
        input_ids[base + 1] = e0
        input_ids[base + 2] = REL_TOKENS[rels[0]]
        input_ids[base + 3] = REL_TOKENS[rels[1]] if k >= 2 else REL_NOP_TOKEN
        input_ids[base + 4] = REL_TOKENS[rels[2]] if k >= 3 else REL_NOP_TOKEN
        input_ids[base + 5] = REL_TOKENS[rels[3]] if k >= 4 else REL_NOP_TOKEN
        input_ids[base + 6] = HOP_TOKENS[k - 1]
        input_ids[base + 7] = ANS_PROMPT_TOKEN
        segment_ids[base : base + QUERY_LEN] = NUM_FACTS + 1 + m

        ans_positions[m] = base + 7
        targets[m] = ek
        hops[m] = k

    return P1SequenceSample(
        input_ids=input_ids,
        segment_ids=segment_ids,
        ans_positions=ans_positions,
        targets=targets,
        hops=hops,
        chain_fact_positions=chain_positions,
    )


class P1StreamDataset(IterableDataset):
    """Infinite stream of leak-free synthetic P1 multi-hop sequences."""

    def __init__(
        self,
        cfg: P1GraphConfig,
        base_seed: int,
        active_facts: int = NUM_FACTS,
        active_vocab: int = NUM_ENTITIES,
        max_hops_override: int | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.base_seed = base_seed
        self.active_facts = active_facts
        self.active_vocab = active_vocab
        self.max_hops_override = max_hops_override

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        worker_info = torch.utils.data.get_worker_info()
        worker_id = worker_info.id if worker_info is not None else 0
        rng = np.random.default_rng(self.base_seed + worker_id * 1_000_003)
        while True:
            sample = generate_p1_sequence(
                rng,
                self.cfg,
                active_facts=self.active_facts,
                active_vocab=self.active_vocab,
                max_hops_override=self.max_hops_override,
            )
            yield {
                "input_ids": torch.from_numpy(sample.input_ids),
                "ans_positions": torch.from_numpy(sample.ans_positions),
                "targets": torch.from_numpy(sample.targets),
                "hops": torch.from_numpy(sample.hops),
            }


def generate_eval_dataset(cfg: P1GraphConfig, eval_seed: int, num_seqs: int) -> dict[str, torch.Tensor]:
    """Deterministically materialize a fixed evaluation set of num_seqs sequences."""
    rng = np.random.default_rng(eval_seed)
    input_ids = np.empty((num_seqs, SEQ_LEN), dtype=np.int64)
    ans_positions = np.empty((num_seqs, NUM_QUERIES), dtype=np.int64)
    targets = np.empty((num_seqs, NUM_QUERIES), dtype=np.int64)
    hops = np.empty((num_seqs, NUM_QUERIES), dtype=np.int64)

    for i in range(num_seqs):
        sample = generate_p1_sequence(rng, cfg)
        input_ids[i] = sample.input_ids
        ans_positions[i] = sample.ans_positions
        targets[i] = sample.targets
        hops[i] = sample.hops

    return {
        "input_ids": torch.from_numpy(input_ids),
        "ans_positions": torch.from_numpy(ans_positions),
        "targets": torch.from_numpy(targets),
        "hops": torch.from_numpy(hops),
    }


def build_p1_dataloader(
    cfg: P1GraphConfig,
    base_seed: int,
    batch_size: int,
    num_workers: int = 2,
    active_facts: int = NUM_FACTS,
    active_vocab: int = NUM_ENTITIES,
    max_hops_override: int | None = None,
) -> DataLoader:
    """Create a streaming DataLoader for P1 training."""
    ds = P1StreamDataset(
        cfg,
        base_seed=base_seed,
        active_facts=active_facts,
        active_vocab=active_vocab,
        max_hops_override=max_hops_override,
    )
    return DataLoader(
        ds,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )
