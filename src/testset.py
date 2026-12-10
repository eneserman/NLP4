"""Access to the frozen evaluation sets. The test set is verified before use."""

from __future__ import annotations

from src.common import SPLITS, read_jsonl, sha256_file
from src.corpus import read_flores


def frozen_test_hash() -> str:
    return (SPLITS / "test.sha256").read_text(encoding="utf-8").strip()


def load_items(dataset: str) -> list[dict[str, str]]:
    if dataset == "flores":
        return read_flores("devtest")
    path = SPLITS / "test.jsonl"
    if sha256_file(path) != frozen_test_hash():
        raise RuntimeError(f"{path} does not match the frozen hash in test.sha256")
    return list(read_jsonl(path))
