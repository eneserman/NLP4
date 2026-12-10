"""Exact and near-duplicate detection (character shingles, MinHash LSH)."""

from __future__ import annotations

from datasketch import MinHash, MinHashLSH

SHINGLE = 5


def duplicate_key(text: str) -> str:
    """Letters only, so that punctuation or number variants collapse together."""
    return "".join(c for c in text.lower() if c.isalpha())


def shingles(text: str) -> set[str]:
    key = duplicate_key(text)
    return {key[i : i + SHINGLE] for i in range(max(len(key) - SHINGLE + 1, 1))}


def jaccard(left: set[str], right: set[str]) -> float:
    return len(left & right) / len(left | right) if left or right else 0.0


class NearDuplicateIndex:
    """Finds earlier texts whose shingle Jaccard similarity reaches the threshold.

    LSH proposes candidates and the exact Jaccard similarity confirms them.
    """

    def __init__(self, threshold: float, permutations: int = 128) -> None:
        self._threshold = threshold
        self._permutations = permutations
        # A looser LSH threshold keeps recall high; the exact check removes false hits.
        self._lsh = MinHashLSH(threshold=threshold - 0.1, num_perm=permutations)
        self._shingles: dict[str, set[str]] = {}

    def _minhash(self, grams: set[str]) -> MinHash:
        signature = MinHash(num_perm=self._permutations)
        signature.update_batch([g.encode("utf-8") for g in sorted(grams)])
        return signature

    def find(self, text: str) -> str | None:
        grams = shingles(text)
        for key in sorted(self._lsh.query(self._minhash(grams))):
            if jaccard(grams, self._shingles[key]) >= self._threshold:
                return key
        return None

    def add(self, key: str, text: str) -> None:
        grams = shingles(text)
        self._shingles[key] = grams
        self._lsh.insert(key, self._minhash(grams))
