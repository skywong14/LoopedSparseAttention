"""Build the Qwen/Qwen3.5-4B (248K) dual-form single-token entity vocabulary contract.

Filters >= 6,000 clean ASCII entity strings `e` satisfying:
  1. `len(tok.encode(" " + e, add_special_tokens=False)) == 1` and exact decode round-trip.
  2. `len(tok.encode(e, add_special_tokens=False)) == 1` and exact decode round-trip.
  3. Boundary safety in prose, code, and ChatML `</think>\n\n{e}<|im_end|>` target positions.
  4. Case-insensitive uniqueness and exclusion of reserved template/programming words.
  5. Deterministic disjoint 80% train / 20% eval split saved to `data/p20_16k_v1/vocab_contract.json`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

MODEL_ID: str = "Qwen/Qwen3.5-4B"
HF_CACHE_MODEL_DIR = (
    Path(os.environ.get("HF_HUB_CACHE", str(Path.home() / ".cache" / "huggingface" / "hub")))
    / "models--Qwen--Qwen3.5-4B"
)

_CAP_ALPHA_RE = re.compile(r"^[A-Z][a-z]{2,14}$")
_LOW_ALPHA_RE = re.compile(r"^[a-z]{4,14}$")
_ALNUM_RE = re.compile(r"^[A-Za-z][A-Za-z0-9]{3,14}$")

RESERVED_LOWER: frozenset[str] = frozenset(
    {
        # Prompt/template words
        "alpha", "beta", "gamma", "delta", "epsilon", "example", "fact", "facts",
        "query", "question", "answer", "evidence", "context", "passage", "document",
        "text", "output", "only", "single", "word", "entity", "value", "code", "key",
        "link", "next", "node", "edge", "hop", "chain", "start", "target", "bridge",
        "final", "result", "step", "read", "please", "based", "following", "concise",
        "short", "brief", "exact", "direct", "directly", "from", "then", "follow",
        # Programming keywords & builtins (avoid collision in A3 code chains)
        "true", "false", "none", "null", "self", "class", "return", "import", "from",
        "pass", "break", "continue", "while", "with", "yield", "async", "await",
        "raise", "except", "finally", "lambda", "global", "nonlocal", "assert",
        "print", "list", "dict", "tuple", "type", "float", "bool", "bytes", "range",
        "super", "object", "func", "function", "const", "static", "public", "private",
        "void", "struct", "enum", "match", "case", "switch", "default", "export",
        # High-frequency English stopwords
        "that", "this", "these", "those", "with", "have", "they", "them", "their",
        "there", "where", "when", "what", "which", "while", "whom", "whose", "will",
        "would", "could", "should", "shall", "might", "must", "about", "above",
        "after", "again", "against", "almost", "alone", "along", "already", "also",
        "although", "always", "among", "another", "because", "before", "being",
        "below", "between", "both", "cannot", "does", "doing", "done", "down",
        "during", "each", "either", "else", "enough", "even", "ever", "every",
        "first", "found", "from", "further", "given", "good", "great", "here",
        "herself", "himself", "however", "into", "itself", "just", "keep", "know",
        "last", "least", "less", "like", "little", "long", "made", "make", "many",
        "more", "most", "much", "myself", "near", "neither", "never", "nothing",
        "often", "once", "only", "other", "others", "ours", "ourselves", "over",
        "part", "perhaps", "quite", "rather", "really", "same", "second", "seem",
        "several", "since", "some", "something", "sometimes", "soon", "still",
        "such", "take", "than", "thank", "therefore", "thing", "think", "though",
        "through", "thus", "together", "toward", "towards", "under", "until",
        "upon", "used", "using", "very", "want", "well", "were", "within", "without",
        "your", "yours", "yourself",
    }
)


def resolve_local_model_sha(model_cache_dir: Path = HF_CACHE_MODEL_DIR) -> str:
    ref_main = model_cache_dir / "refs" / "main"
    if ref_main.exists():
        return ref_main.read_text(encoding="utf-8").strip()
    return "unknown"


def build_vocab_contract(
    model_id: str = MODEL_ID,
    min_entities: int = 6000,
    max_entities: int | None = 8000,
    train_ratio: float = 0.80,
    seed: int = 42,
) -> dict[str, Any]:
    """Construct and verify the dual-form single-token entity pool."""
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    vocab_size = int(tok.vocab_size)
    im_end_ids = tok.encode("<|im_end|>", add_special_tokens=False)
    assert len(im_end_ids) == 1, f"Expected single token for <|im_end|>, got {im_end_ids}"
    im_end_id = im_end_ids[0]

    think_close = "</think>\n\n"
    think_close_ids = tok.encode(think_close, add_special_tokens=False)

    cap_cands: set[str] = set()
    low_cands: set[str] = set()
    alnum_cands: set[str] = set()

    for tid in range(vocab_size):
        decoded = tok.decode([tid], skip_special_tokens=True)
        if not decoded.startswith(" "):
            continue
        w = decoded[1:]
        wl = w.lower()
        if wl in RESERVED_LOWER:
            continue
        if _CAP_ALPHA_RE.match(w):
            cap_cands.add(w)
        elif _LOW_ALPHA_RE.match(w):
            low_cands.add(w)
        elif _ALNUM_RE.match(w):
            alnum_cands.add(w)

    def _verify_candidates(words: list[str], seen_lower: set[str]) -> list[tuple[str, int, int]]:
        kept: list[tuple[str, int, int]] = []
        for w in words:
            wl = w.lower()
            if wl in seen_lower:
                continue
            sp_ids = tok.encode(" " + w, add_special_tokens=False)
            if len(sp_ids) != 1:
                continue
            bare_ids = tok.encode(w, add_special_tokens=False)
            if len(bare_ids) != 1:
                continue
            sp_id = sp_ids[0]
            bare_id = bare_ids[0]
            if tok.decode([sp_id]) != " " + w or tok.decode([bare_id]) != w:
                continue

            # Boundary invariance in prose, code, and ChatML target position
            if len(tok.encode(" " + w + ".", add_special_tokens=False)) != 2:
                continue
            if tok.encode(" " + w + ".", add_special_tokens=False)[0] != sp_id:
                continue
            if len(tok.encode(" " + w + ",", add_special_tokens=False)) != 2:
                continue
            if tok.encode(" " + w + ",", add_special_tokens=False)[0] != sp_id:
                continue
            if len(tok.encode(" " + w + ":", add_special_tokens=False)) != 2:
                continue
            if tok.encode(" " + w + ":", add_special_tokens=False)[0] != sp_id:
                continue
            if len(tok.encode(" " + w + " is", add_special_tokens=False)) != 2:
                continue
            if tok.encode(" " + w + " is", add_special_tokens=False)[0] != sp_id:
                continue
            if len(tok.encode(" " + w + " =", add_special_tokens=False)) != 2:
                continue
            if tok.encode(" " + w + " =", add_special_tokens=False)[0] != sp_id:
                continue

            # ChatML answer boundary: </think>\n\n + w + <|im_end|>
            chat_ans_ids = tok.encode(think_close + w + "<|im_end|>", add_special_tokens=False)
            if chat_ans_ids != think_close_ids + [bare_id, im_end_id]:
                continue

            seen_lower.add(wl)
            kept.append((w, sp_id, bare_id))
        return kept

    seen_lower: set[str] = set()
    # Priority: capitalized clean words first, then lowercase >= 4 chars, then alnum fallback
    verified = _verify_candidates(sorted(cap_cands), seen_lower)
    n_cap = len(verified)
    verified.extend(_verify_candidates(sorted(low_cands), seen_lower))
    n_cap_low = len(verified)
    if len(verified) < min_entities:
        verified.extend(_verify_candidates(sorted(alnum_cands), seen_lower))

    if len(verified) < min_entities:
        raise RuntimeError(
            f"Found only {len(verified)} dual-form single-token entities (< {min_entities})"
        )

    rng = random.Random(seed)
    rng.shuffle(verified)
    if max_entities is not None and len(verified) > max_entities:
        verified = verified[:max_entities]

    split_idx = int(round(len(verified) * train_ratio))
    train_items = verified[:split_idx]
    eval_items = verified[split_idx:]

    train_entities = [w for w, _, _ in train_items]
    eval_entities = [w for w, _, _ in eval_items]
    token_ids_with_space = {w: sp_id for w, sp_id, _ in verified}
    token_ids_bare = {w: bare_id for w, _, bare_id in verified}

    # Strict assertions
    train_set = set(train_entities)
    eval_set = set(eval_entities)
    assert train_set.isdisjoint(eval_set), "train_entities and eval_entities must be disjoint"
    assert {w.lower() for w in train_entities}.isdisjoint(
        {w.lower() for w in eval_entities}
    ), "train and eval pools must be case-insensitively disjoint"
    assert len(verified) >= min_entities

    # Exhaustive verification of every saved entity
    for w, sp_id, bare_id in verified:
        assert tok.encode(" " + w, add_special_tokens=False) == [sp_id]
        assert tok.encode(w, add_special_tokens=False) == [bare_id]
        assert tok.decode([sp_id]) == " " + w
        assert tok.decode([bare_id]) == w

    pool_hash = hashlib.sha256(
        "\n".join(w for w, _, _ in verified).encode("utf-8")
    ).hexdigest()

    return {
        "schema_version": "loopattn.qwen35_vocab_contract.v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": model_id,
        "base_model_sha": resolve_local_model_sha(),
        "vocab_size": vocab_size,
        "seed": seed,
        "train_ratio": train_ratio,
        "total_entities": len(verified),
        "train_count": len(train_entities),
        "eval_count": len(eval_entities),
        "source_tier_counts": {
            "capitalized_available": n_cap,
            "capitalized_plus_lowercase_available": n_cap_low,
            "selected_total": len(verified),
        },
        "pool_sha256": pool_hash,
        "verification": {
            "all_space_single_token": True,
            "all_bare_single_token": True,
            "all_chatml_boundary_safe": True,
            "all_prose_code_boundary_safe": True,
            "train_eval_strictly_disjoint": True,
            "train_eval_case_insensitive_disjoint": True,
        },
        "train_entities": train_entities,
        "eval_entities": eval_entities,
        "token_ids_with_space": token_ids_with_space,
        "token_ids_bare": token_ids_bare,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build Qwen/Qwen3.5-4B dual-form single-token vocab contract."
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/p20_16k_v1/vocab_contract.json",
    )
    parser.add_argument("--min-entities", type=int, default=6000)
    parser.add_argument("--max-entities", type=int, default=8000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    contract = build_vocab_contract(
        min_entities=args.min_entities,
        max_entities=args.max_entities,
        seed=args.seed,
    )
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".json.tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(contract, f, indent=2, ensure_ascii=False)
    tmp_path.replace(out_path)
    print(
        f"Saved vocab contract: total={contract['total_entities']} "
        f"(train={contract['train_count']}, eval={contract['eval_count']}, "
        f"cap_avail={contract['source_tier_counts']['capitalized_available']}) -> {out_path}"
    )


if __name__ == "__main__":
    main()
