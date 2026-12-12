"""Human spot check of the cleaning: are kept pairs better aligned than removed ones?

Usage: python -m src.audit export    (writes data/audit/audit_sheet.csv; needs the GPU)
       python -m src.audit report    (after the "same_meaning" column has been filled)
The sheet mixes kept pairs with pairs removed as misaligned, in random order and
without saying which is which. The auditors do not read Dari or Pashto, so each
side comes with a machine English gloss; the result is an approximate check, not
a bilingual evaluation.
"""

from __future__ import annotations

import argparse
import csv
import random

from src.common import CLEAN, CLEANING_LOG, DARI, DATA, ENGLISH, PASHTO, RESULTS, load_config, read_jsonl, write_json
from src.corpus import read_mined
from src.textnorm import normalize

SHEET = DATA / "audit" / "audit_sheet.csv"
ANSWERS = ("yes", "partly", "no", "unsure")
COLUMNS = ("no", "id", "dari", "pashto", "dari_gloss_english", "pashto_gloss_english", "same_meaning", "note")


def kept_ids() -> set[int]:
    return {row["id"] for row in read_jsonl(CLEAN / "dari_pashto.jsonl.gz")}


def sample_ids(config: dict) -> list[int]:
    misaligned = [
        row["id"] for row in read_jsonl(CLEANING_LOG / "removed.jsonl.gz") if row["rule"] == "misaligned_low_similarity"
    ]
    rng = random.Random(config["seed"])
    ids = rng.sample(sorted(kept_ids()), config["kept_pairs"]) + rng.sample(misaligned, config["removed_pairs"])
    rng.shuffle(ids)
    return ids


def export() -> None:
    from src.translate import Translator

    if SHEET.exists():
        raise RuntimeError(f"{SHEET} already exists; it may contain answers")
    ids = sample_ids(load_config("audit"))
    rows = {row.row_id: row for row in read_mined() if row.row_id in set(ids)}
    dari = [normalize(rows[i].dari, DARI) for i in ids]
    pashto = [normalize(rows[i].pashto, PASHTO) for i in ids]
    translator = Translator()
    glosses = zip(translator.translate(dari, DARI, ENGLISH), translator.translate(pashto, PASHTO, ENGLISH))
    SHEET.parent.mkdir(parents=True, exist_ok=True)
    # The byte order mark lets Excel read the Arabic script correctly.
    with open(SHEET, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(COLUMNS)
        for number, (row_id, d, p, (d_en, p_en)) in enumerate(zip(ids, dari, pashto, glosses), start=1):
            writer.writerow([number, row_id, d, p, d_en, p_en, "", ""])


def summarise(answers: dict[int, str], kept: set[int]) -> dict:
    result = {}
    for group, members in (("kept", [i for i in answers if i in kept]), ("removed", [i for i in answers if i not in kept])):
        result[group] = {"pairs": len(members), **{a: sum(answers[i] == a for i in members) for a in ANSWERS}}
    return result


def report() -> None:
    with open(SHEET, encoding="utf-8-sig", newline="") as handle:
        # Excel in some locales saves CSV with semicolons.
        delimiter = ";" if ";" in handle.readline() else ","
        handle.seek(0)
        rows = list(csv.DictReader(handle, delimiter=delimiter))
    answers = {int(row["id"]): row["same_meaning"].strip().lower() for row in rows}
    invalid = [i for i, a in answers.items() if a not in ANSWERS]
    if invalid:
        raise ValueError(f"{len(invalid)} rows have no valid answer {ANSWERS}, first ids: {invalid[:5]}")
    write_json(RESULTS / "audit.json", summarise(answers, kept_ids()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("export", "report"))
    {"export": export, "report": report}[parser.parse_args().action]()


if __name__ == "__main__":
    main()
