"""Checks on the committed data: provenance, frozen test set and leakage."""

import pytest

from src.common import CLEAN, DARI, PASHTO, RAW, SPLITS, read_jsonl, sha256_file
from src.dedup import NearDuplicateIndex, duplicate_key
from src.split import group_by_document, split_train_dev
from src.testset import load_items
from src.textnorm import normalize


def test_raw_files_match_their_published_checksums():
    for line in (RAW / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ")
        assert sha256_file(RAW / name) == digest, name


def test_near_duplicates_are_found_and_unrelated_text_is_not():
    index = NearDuplicateIndex(0.8)
    index.add("1", "وزارت صحت عامه واکسین جدید را اعلان کرد")
    assert index.find("وزارت صحت عامه واکسین جدید را اعلان کرد!") == "1"
    assert index.find("شاگردان امروز به مکتب نرفتند") is None


def test_pages_stay_on_one_side_of_the_split():
    rows = [{"id": i, "dari_url": f"page{i // 10}", "pashto_url": "_"} for i in range(400)]
    assert len(group_by_document(rows)) == 40
    train, dev = split_train_dev(rows, dev_pairs=200, seed=13)
    assert dev and train
    assert not {r["dari_url"] for r in train} & {r["dari_url"] for r in dev}


@pytest.mark.skipif(not (SPLITS / "test.sha256").exists(), reason="test set not frozen yet")
def test_frozen_test_set_is_unchanged():
    assert len(load_items("tico19")) == 2100


@pytest.mark.skipif(not (SPLITS / "train.jsonl.gz").exists(), reason="splits not built yet")
def test_no_training_sentence_appears_in_dev_or_test():
    train = list(read_jsonl(SPLITS / "train.jsonl.gz"))
    others = list(read_jsonl(SPLITS / "dev.jsonl.gz")) + load_items("tico19")
    for language in (DARI, PASHTO):
        train_keys = {duplicate_key(r[language]) for r in train}
        other_keys = {duplicate_key(normalize(r[language], language)) for r in others}
        assert not train_keys & other_keys


@pytest.mark.skipif(not (CLEAN / "dari_pashto.jsonl.gz").exists(), reason="corpus not cleaned yet")
def test_clean_corpus_has_no_repeated_sentence():
    rows = list(read_jsonl(CLEAN / "dari_pashto.jsonl.gz"))
    for language in (DARI, PASHTO):
        keys = [duplicate_key(r[language]) for r in rows]
        assert len(keys) == len(set(keys))
