"""Paths and small file helpers shared by every pipeline step."""

from __future__ import annotations

import gzip
import hashlib
import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
CLEAN = DATA / "clean"
SPLITS = DATA / "splits"
CLEANING_LOG = DATA / "cleaning_log"
CONFIGS = ROOT / "configs"
RUNS = ROOT / "runs"
RESULTS = ROOT / "results"

DARI = "prs_Arab"
PASHTO = "pbt_Arab"
ENGLISH = "eng_Latn"


def load_config(name: str) -> dict[str, Any]:
    with open(CONFIGS / f"{name}.yaml", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _open_text(path: Path, mode: str):
    if path.suffix == ".gz":
        if "w" in mode:
            # mtime=0 and an empty name keep the compressed bytes identical across runs.
            raw = open(path, "wb")
            compressed = gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0)
            return _GzipTextWriter(compressed, raw)
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, mode, encoding="utf-8", newline="\n" if "w" in mode else None)


class _GzipTextWriter:
    def __init__(self, compressed: gzip.GzipFile, raw) -> None:
        self._compressed = compressed
        self._raw = raw

    def write(self, text: str) -> None:
        self._compressed.write(text.encode("utf-8"))

    def __enter__(self) -> "_GzipTextWriter":
        return self

    def __exit__(self, *exc_info) -> None:
        self._compressed.close()
        self._raw.close()


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with _open_text(path, "r") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with _open_text(path, "w") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with _open_text(path, "w") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()
