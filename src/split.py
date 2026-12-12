"""Freeze the test set and split the clean corpus into train and dev.

Usage: python -m src.split
Run it, commit data/splits/, and only then run any translation.
"""

from __future__ import annotations

import random
from collections.abc import Iterable

from src.common import (
    CLEAN,
    CLEANING_LOG,
    DARI,
    PASHTO,
    SPLITS,
    load_config,
    read_jsonl,
    sha256_file,
    write_json,
    write_jsonl,
)
from src.corpus import read_flores, read_tico
from src.dedup import NearDuplicateIndex, duplicate_key
from src.textnorm import normalize

DIRECTIONS = ("prs-pbt", "pbt-prs")


class UnionFind:
    def __init__(self) -> None:
        self._parent: dict[object, object] = {}

    def find(self, item: object) -> object:
        parent = self._parent.setdefault(item, item)
        while parent != self._parent[parent]:
            parent = self._parent[parent]
        self._parent[item] = parent
        return parent

    def union(self, left: object, right: object) -> None:
        self._parent[self.find(left)] = self.find(right)


def group_by_document(rows: list[dict]) -> list[list[dict]]:
    """Rows that share a source page on either side end up in the same group."""
    groups = UnionFind()
    for row in rows:
        for field in ("dari_url", "pashto_url"):
            url = row[field]
            if url and url != "_":
                groups.union(("row", row["id"]), (field, url))
    members: dict[object, list[dict]] = {}
    for row in rows:
        members.setdefault(groups.find(("row", row["id"])), []).append(row)
    return list(members.values())


def split_train_dev(rows: list[dict], dev_pairs: int, seed: int) -> tuple[list[dict], list[dict]]:
    groups = sorted(group_by_document(rows), key=lambda g: g[0]["id"])
    random.Random(seed).shuffle(groups)
    train: list[dict] = []
    dev: list[dict] = []
    for group in groups:
        # Very large groups (whole sites) stay in train so that dev is diverse.
        if len(dev) < dev_pairs and len(group) <= dev_pairs // 20:
            dev.extend(group)
        else:
            train.extend(group)
    return sorted(train, key=lambda r: r["id"]), sorted(dev, key=lambda r: r["id"])


def remove_benchmark_overlap(rows: list[dict], threshold: float) -> tuple[list[dict], list[dict]]:
    """Drop corpus rows that repeat or nearly repeat a benchmark sentence."""
    benchmarks = read_tico("test") + read_tico("dev") + read_flores("dev") + read_flores("devtest")
    removed: list[dict] = []
    for language in (DARI, PASHTO):
        keys: set[str] = set()
        index = NearDuplicateIndex(threshold)
        for item in benchmarks:
            text = normalize(item[language], language)
            key = duplicate_key(text)
            if key not in keys:
                keys.add(key)
                index.add(item["id"] + f"#{len(keys)}", text)
        kept = []
        for row in rows:
            match = index.find(row[language])
            if duplicate_key(row[language]) in keys or match:
                removed.append({"id": row["id"], "rule": "overlaps_benchmark", "detail": f"{language} {match}"})
            else:
                kept.append(row)
        rows = kept
    return rows, removed


def sample_judge_items(ids: list[str], config: dict) -> dict[str, dict[str, list[str]]]:
    rng = random.Random(config["seed"])
    shuffled = rng.sample(ids, len(ids))
    size, calibration = config["judge_items_per_direction"], config["calibration_items_per_direction"]
    result = {}
    for position, direction in enumerate(DIRECTIONS):
        judged = shuffled[position * size : (position + 1) * size]
        result[direction] = {
            "judge": sorted(judged),
            "calibration": sorted(rng.sample(judged, calibration)),
        }
    return result


def freeze_test(config: dict) -> None:
    items = read_tico("test")
    write_jsonl(SPLITS / "test.jsonl", items)
    (SPLITS / "test.sha256").write_text(sha256_file(SPLITS / "test.jsonl") + "\n", encoding="utf-8", newline="\n")
    write_json(SPLITS / "judge_ids.json", sample_judge_items([i["id"] for i in items], config))


def _compact(rows: Iterable[dict]) -> Iterable[dict]:
    return ({"id": r["id"], DARI: r[DARI], PASHTO: r[PASHTO]} for r in rows)


def main() -> None:
    config = load_config("splits")
    freeze_test(config)
    rows = list(read_jsonl(CLEAN / "dari_pashto.jsonl.gz"))
    rows, removed = remove_benchmark_overlap(rows, config["leakage_jaccard"])
    train, dev = split_train_dev(rows, config["dev_pairs"], config["seed"])
    write_jsonl(SPLITS / "train.jsonl.gz", _compact(train))
    write_jsonl(SPLITS / "dev.jsonl.gz", _compact(dev))
    write_jsonl(CLEANING_LOG / "benchmark_overlap.jsonl.gz", removed)
    write_json(
        SPLITS / "summary.json",
        {"train": len(train), "dev": len(dev), "test": len(read_tico("test")), "removed_overlapping_benchmarks": len(removed)},
    )
    print(f"train={len(train)} dev={len(dev)} removed_overlap={len(removed)}")


if __name__ == "__main__":
    main()
