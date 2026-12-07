"""PG19 haystack corpus loader and disjoint single-token entity pool for Qwen3.5-4B-Base."""
from __future__ import annotations

import os
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import pyarrow.parquet as pq
from transformers import PreTrainedTokenizerBase

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PG19_DIR = _REPO_ROOT / "data" / "pg19"
FALLBACK_PG19_CACHE = Path(os.environ.get("HF_HUB_CACHE", str(_REPO_ROOT.parent / "hf_home" / "hub")))

# Reserved words used in formatting examples so they are excluded from the entity pool.
RESERVED_WORDS: frozenset[str] = frozenset({"Alpha", "Beta", "Gamma", "Delta", "Example", "Fact", "Query", "Answer"})

_CAP_ALPHA_RE = re.compile(r"^[A-Z][a-z]{2,11}$")
_ALNUM_FALLBACK_RE = re.compile(r"^[A-Za-z][A-Za-z0-9]{2,11}$")

_SYNTHETIC_FALLBACK_PROSE = (
    "In the quiet library overlooking the northern harbor, scholars examined old charts and ledgers "
    "describing voyages across calm seas and wintry straits. Every autumn, merchant vessels brought "
    "timber, wool, copper, and parchment from distant towns along the coast, while bells tolled "
    "across the stone square at dusk. Travelers wrote careful notes in bound journals about roads, "
    "bridges, windmills, orchards, and mountain passes observed during their long journeys. "
)


def _discover_pg19_parquets(pg19_dir: Path) -> list[Path]:
    files = sorted(set(list(pg19_dir.glob("*.parquet")) + list(pg19_dir.glob("**/*.parquet"))))
    if files:
        return files
    if FALLBACK_PG19_CACHE.exists():
        cached = sorted(FALLBACK_PG19_CACHE.glob("datasets--*pg19*/**/*.parquet"))
        if cached:
            return cached
    return []


def _load_pg19_texts_with_status(
    pg19_dir: str | Path = DEFAULT_PG19_DIR,
    max_books: int | None = None,
    min_chars: int = 2000,
    allow_fallback: bool = False,
) -> tuple[list[str], bool]:
    """Load natural English book texts from PG19 parquet shards, returning `(texts, used_fallback)`."""
    root = Path(pg19_dir)
    parquets = _discover_pg19_parquets(root)
    texts: list[str] = []
    for pq_path in parquets:
        table = pq.read_table(pq_path, columns=["text"])
        col = table["text"]
        for i in range(len(col)):
            txt = col[i].as_py()
            if isinstance(txt, str) and len(txt) >= min_chars:
                texts.append(txt)
                if max_books is not None and len(texts) >= max_books:
                    return texts, False
    if not texts:
        if not allow_fallback:
            raise FileNotFoundError(
                f"No PG19 .parquet texts found in {pg19_dir} (or {FALLBACK_PG19_CACHE}) and allow_fallback=False."
            )
        # Clean deterministic fallback if parquet files are unavailable
        texts = [_SYNTHETIC_FALLBACK_PROSE * 250 for _ in range(max_books or 4)]
        return texts, True
    return texts, False


def load_pg19_texts(
    pg19_dir: str | Path = DEFAULT_PG19_DIR,
    max_books: int | None = None,
    min_chars: int = 2000,
    allow_fallback: bool = False,
) -> list[str]:
    """Load natural English book texts from PG19 parquet shards."""
    texts, _ = _load_pg19_texts_with_status(
        pg19_dir=pg19_dir,
        max_books=max_books,
        min_chars=min_chars,
        allow_fallback=allow_fallback,
    )
    return texts


class PG19Corpus:
    """Tokenized PG19 book corpus supporting contiguous random token slice sampling."""

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        texts: Sequence[str] | None = None,
        pg19_dir: str | Path = DEFAULT_PG19_DIR,
        max_books: int = 24,
        max_tokens_per_book: int = 80_000,
        allow_fallback: bool = False,
    ) -> None:
        self.tokenizer = tokenizer
        self.used_synthetic_fallback: bool = False
        if texts is not None:
            raw_texts = list(texts)
        else:
            raw_texts, used_fallback = _load_pg19_texts_with_status(
                pg19_dir=pg19_dir,
                max_books=max_books,
                allow_fallback=allow_fallback,
            )
            self.used_synthetic_fallback = used_fallback

        self.book_tokens: list[list[int]] = []
        for txt in raw_texts[:max_books]:
            # Trim Gutenberg boilerplate header if book is long enough
            start_char = 2000 if len(txt) > 12000 else 0
            # Bound character input to keep tokenization fast while exceeding max_tokens_per_book
            snippet = txt[start_char : start_char + max_tokens_per_book * 6]
            ids = tokenizer.encode(snippet, add_special_tokens=False)
            if len(ids) > max_tokens_per_book:
                ids = ids[:max_tokens_per_book]
            if len(ids) >= 512:
                self.book_tokens.append(ids)
        if not self.book_tokens:
            if not allow_fallback:
                raise FileNotFoundError(
                    f"No valid >=512-token PG19 books loaded from {pg19_dir} and allow_fallback=False."
                )
            self.used_synthetic_fallback = True
            fallback_ids = tokenizer.encode(_SYNTHETIC_FALLBACK_PROSE * 300, add_special_tokens=False)
            self.book_tokens.append(fallback_ids)

    def sample_slice(self, num_tokens: int, rng: random.Random) -> list[int]:
        """Sample a contiguous slice of `num_tokens` natural English tokens."""
        if num_tokens <= 0:
            return []
        candidates = [b for b in self.book_tokens if len(b) >= num_tokens]
        if candidates:
            book = rng.choice(candidates)
            max_start = len(book) - num_tokens
            start = rng.randint(0, max_start)
            return list(book[start : start + num_tokens])

        # Concatenate wrapped chunks from books if num_tokens exceeds individual cached book length
        out: list[int] = []
        while len(out) < num_tokens:
            book = rng.choice(self.book_tokens)
            out.extend(book)
        return out[:num_tokens]


@dataclass(frozen=True)
class EntityPool:
    """Strictly disjoint train/test pools of single-token leading-space English entities."""

    all_entities: tuple[str, ...]
    train_entities: tuple[str, ...]
    test_entities: tuple[str, ...]
    token_ids: dict[str, int]

    def verify_disjoint_and_single_token(self, tokenizer: PreTrainedTokenizerBase) -> None:
        """Assert pool size, 80/20 disjoint split, and 1-token boundary invariance."""
        assert len(self.all_entities) >= 4000, f"Expected >= 4000 entities, got {len(self.all_entities)}"
        train_set = set(self.train_entities)
        test_set = set(self.test_entities)
        assert train_set.isdisjoint(test_set), "train_entities and test_entities must be strictly disjoint"
        assert len(train_set) + len(test_set) == len(self.all_entities)
        for word in self.all_entities[:64] + self.test_entities[:64]:
            ids = tokenizer.encode(" " + word, add_special_tokens=False)
            assert len(ids) == 1, f"Entity ' {word}' encoded to {len(ids)} tokens: {ids}"


def build_single_token_entity_pool(
    tokenizer: PreTrainedTokenizerBase,
    min_pool_size: int = 4000,
    max_pool_size: int = 10000,
    seed: int = 42,
) -> EntityPool:
    """Extract >=4000 clean single-token capitalized/alphanumeric entities from Qwen3.5 tokenizer.

    Every word `w` satisfies:
      - `len(tok.encode(" " + w, add_special_tokens=False)) == 1`
      - Boundary invariance with `.`, ` is`, and `:` (no BPE merge across right boundary).
    Partitioned deterministically into 80% `train_entities` and 20% `test_entities`.
    """
    vocab_size = int(tokenizer.vocab_size)
    cap_candidates: set[str] = set()
    alpha_candidates: set[str] = set()

    for tid in range(vocab_size):
        decoded = tokenizer.decode([tid], skip_special_tokens=True)
        if not decoded.startswith(" "):
            continue
        word = decoded[1:]
        if word in RESERVED_WORDS:
            continue
        if _CAP_ALPHA_RE.match(word):
            cap_candidates.add(word)
        elif _ALNUM_FALLBACK_RE.match(word):
            alpha_candidates.add(word)

    def _filter_boundary_safe(words: Sequence[str]) -> list[tuple[str, int]]:
        kept: list[tuple[str, int]] = []
        for w in words:
            ids = tokenizer.encode(" " + w, add_special_tokens=False)
            if len(ids) != 1:
                continue
            if (
                len(tokenizer.encode(" " + w + ".", add_special_tokens=False)) == 2
                and len(tokenizer.encode(" " + w + " is", add_special_tokens=False)) == 2
                and len(tokenizer.encode(" " + w + ":", add_special_tokens=False)) == 2
            ):
                kept.append((w, ids[0]))
        return kept

    verified = _filter_boundary_safe(sorted(cap_candidates))
    if len(verified) < min_pool_size:
        extra = _filter_boundary_safe(sorted(alpha_candidates - cap_candidates))
        verified.extend(extra)

    if len(verified) < min_pool_size:
        raise RuntimeError(
            f"Only found {len(verified)} verified single-token entities (< {min_pool_size})"
        )

    rng = random.Random(seed)
    rng.shuffle(verified)
    if max_pool_size is not None and len(verified) > max_pool_size:
        verified = verified[:max_pool_size]

    split_idx = int(0.8 * len(verified))
    all_words = tuple(w for w, _ in verified)
    train_words = all_words[:split_idx]
    test_words = all_words[split_idx:]
    tok_map = {w: tid for w, tid in verified}

    pool = EntityPool(
        all_entities=all_words,
        train_entities=train_words,
        test_entities=test_words,
        token_ids=tok_map,
    )
    pool.verify_disjoint_and_single_token(tokenizer)
    return pool


__all__ = [
    "DEFAULT_PG19_DIR",
    "PG19Corpus",
    "EntityPool",
    "load_pg19_texts",
    "build_single_token_entity_pool",
]
