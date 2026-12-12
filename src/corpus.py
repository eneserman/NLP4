"""Readers for the raw data files."""

from __future__ import annotations

import csv
import gzip
import html
from collections.abc import Iterator
from dataclasses import dataclass

from src.common import RAW


@dataclass(frozen=True)
class MinedRow:
    row_id: int  # line number in the raw file, starting at 0
    dari: str
    pashto: str
    laser_score: float
    dari_url: str
    pashto_url: str


def read_mined() -> Iterator[MinedRow]:
    path = RAW / "nllb_mined" / "prs_Arab-pbt_Arab.tsv.gz"
    with gzip.open(path, "rt", encoding="utf-8", newline="\n") as handle:
        for row_id, line in enumerate(handle):
            fields = line.rstrip("\n").split("\t")
            yield MinedRow(row_id, fields[0], fields[1], float(fields[2]), fields[6], fields[8])


def _read_tico_file(split: str, code: str) -> dict[str, dict[str, str]]:
    with open(RAW / "tico19" / split / f"{split}.en-{code}.tsv", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE)
        return {row["stringID"]: row for row in reader}


def read_tico(split: str) -> list[dict[str, str]]:
    """Dari-Pashto pairs obtained by joining the two English-pivoted files on stringID."""
    dari, pashto = _read_tico_file(split, "prs"), _read_tico_file(split, "ps")
    return [
        {
            "id": string_id,
            "document": string_id.rsplit(":", 1)[0],
            "eng_Latn": html.unescape(row["sourceString"]).strip(),
            "prs_Arab": html.unescape(row["targetString"]).strip(),
            "pbt_Arab": html.unescape(pashto[string_id]["targetString"]).strip(),
        }
        for string_id, row in dari.items()
        if string_id in pashto
    ]


def read_flores(split: str) -> list[dict[str, str]]:
    columns = {
        language: (RAW / "flores200" / f"{language}.{split}").read_text(encoding="utf-8").split("\n")
        for language in ("eng_Latn", "prs_Arab", "pbt_Arab")
    }
    size = len([line for line in columns["eng_Latn"] if line.strip()])
    return [
        {"id": f"flores-{split}:{i}", **{language: lines[i].strip() for language, lines in columns.items()}}
        for i in range(size)
    ]
