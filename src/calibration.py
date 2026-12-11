"""Create the blind form for the bilingual reviewer and read it back.

Usage: python -m src.calibration export --direction prs-pbt
       python -m src.calibration import --direction prs-pbt --file filled_form.xlsx
       python -m src.calibration import-answers --direction prs-pbt --file answers.txt [--reviewer 2]
The form shows what a judge sees in round 1: source, candidate A and candidate B.
It contains no system names, no reference and no judge verdicts.
Answers can also come back as text ("1:B, 2:tie, ..."), numbered like the form
rows, covering the first rows of the form without gaps.
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
from typing import BinaryIO

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

from src.common import ROOT
from src.judge.blind import calibration_ids, candidates, load_mapping
from src.judge.prompts import LANGUAGE_NAMES
from src.judge.run import order_for_round
from src.runs import DIRECTION_LANGUAGES
from src.testset import load_items
from src.textnorm import normalize

CALIBRATION = ROOT / "calibration"
COLUMNS = ("No", "ID", "Source", "Translation A", "Translation B", "Verdict", "Note (optional)")
VERDICTS = ("A", "B", "tie", "review")
INSTRUCTIONS = (
    "You will compare two machine translations of each source sentence.",
    "Judge meaning first: who does what, names, numbers, negation, gender, formal or informal address.",
    "A translation in the wrong language (for example Persian instead of Pashto) is a serious error.",
    "",
    "In the Verdict column choose:",
    "   A        translation A is better",
    "   B        translation B is better",
    "   tie      both are equally good or equally bad",
    "   review   you cannot decide (for example the source is unclear)",
    "",
    "A short note about what is wrong is very helpful but not required.",
    "Please work alone and do not use machine translation or AI tools.",
)


def export(direction: str) -> None:
    source_language, target_language = DIRECTION_LANGUAGES[direction]
    items = {item["id"]: item for item in load_items("tico19")}
    translations, mapping = candidates(direction), load_mapping(direction)

    book = Workbook()
    guide = book.active
    guide.title = "Instructions"
    guide.column_dimensions["A"].width = 100
    guide.append([f"{LANGUAGE_NAMES[source_language]}  to  {LANGUAGE_NAMES[target_language]}"])
    for line in INSTRUCTIONS:
        guide.append([line])

    sheet = book.create_sheet("Sentences")
    sheet.append(COLUMNS)
    for number, item_id in enumerate(calibration_ids(direction), start=1):
        first, second = order_for_round(mapping[item_id], 1)
        source = normalize(items[item_id][source_language], source_language)
        sheet.append([number, item_id, source, translations[item_id][first], translations[item_id][second]])
    for column, width in zip("ABCDEFG", (5, 18, 50, 50, 50, 10, 30)):
        sheet.column_dimensions[column].width = width
    for cell in sheet[1]:
        cell.font = Font(bold=True)
        cell.fill = PatternFill("solid", fgColor="DDEBF7")
    for row in sheet.iter_rows(min_row=2):
        for cell in row:
            right_to_left = cell.column_letter in "CDE"
            cell.alignment = Alignment(
                wrap_text=True, vertical="top", readingOrder=2 if right_to_left else 0,
                horizontal="right" if right_to_left else "general",
            )
            # A translation starting with "=" must stay text, not become a formula.
            if right_to_left:
                cell.data_type = "s"
    sheet.freeze_panes = "A2"
    dropdown = DataValidation(type="list", formula1=f'"{",".join(VERDICTS)}"', allow_blank=True)
    sheet.add_data_validation(dropdown)
    dropdown.add(f"F2:F{sheet.max_row}")

    target = CALIBRATION / direction / "reviewer_form.xlsx"
    target.parent.mkdir(parents=True, exist_ok=True)
    book.save(target)
    print(target)


def import_form(direction: str, path: str | BinaryIO, reviewer: int = 1) -> None:
    sheet = load_workbook(path, read_only=True)["Sentences"]
    rows, problems = [], []
    for values in sheet.iter_rows(min_row=2, values_only=True):
        number, item_id, _, _, _, verdict, note = (list(values) + [None] * 7)[:7]
        if item_id is None:
            continue
        verdict = str(verdict or "").strip()
        verdict = verdict.upper() if verdict.upper() in ("A", "B") else verdict.lower()
        if verdict not in VERDICTS:
            problems.append(f"row {number}: verdict {verdict!r}")
        rows.append({"id": item_id, "verdict": verdict, "note": str(note or "").strip()})
    if problems or sorted(r["id"] for r in rows) != calibration_ids(direction):
        raise ValueError(f"form is incomplete or altered: {problems[:10]}")
    _write_verdicts(direction, rows, reviewer)


def parse_answers(text: str, ids: list[str]) -> list[dict[str, str]]:
    """Map "row:verdict" pairs to sentence ids; rows must run 1, 2, 3, ... without gaps."""
    answers = re.findall(r"(\d+)\s*:\s*([A-Za-z]+)", text)
    if not answers or [int(n) for n, _ in answers] != list(range(1, len(answers) + 1)) or len(answers) > len(ids):
        raise ValueError("answers must be numbered 1, 2, 3, ... and fit the form")
    rows = []
    for item_id, (number, verdict) in zip(ids, answers):
        verdict = verdict.upper() if verdict.upper() in ("A", "B") else verdict.lower()
        if verdict not in VERDICTS:
            raise ValueError(f"row {number}: verdict {verdict!r}")
        rows.append({"id": item_id, "verdict": verdict, "note": ""})
    return rows


def reviewer_file(reviewer: int) -> str:
    return "reviewer.csv" if reviewer == 1 else f"reviewer{reviewer}.csv"


def _write_verdicts(direction: str, rows: list[dict[str, str]], reviewer: int = 1) -> None:
    with open(CALIBRATION / direction / reviewer_file(reviewer), "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("id", "verdict", "note"), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("export", "import", "import-answers"))
    parser.add_argument("--direction", choices=sorted(DIRECTION_LANGUAGES), required=True)
    parser.add_argument("--reviewer", type=int, default=1, help="1 (default) or 2, for a second independent reviewer")
    parser.add_argument("--file", help="the filled form or the text answers")
    arguments = parser.parse_args()
    if arguments.action == "export":
        export(arguments.direction)
    elif not arguments.file:
        parser.error(f"{arguments.action} needs --file")
    elif arguments.action == "import":
        import_form(arguments.direction, arguments.file, arguments.reviewer)
    else:
        text = Path(arguments.file).read_text(encoding="utf-8")
        _write_verdicts(
            arguments.direction, parse_answers(text, calibration_ids(arguments.direction)), arguments.reviewer
        )


if __name__ == "__main__":
    main()
