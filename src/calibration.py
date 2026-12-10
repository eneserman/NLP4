"""Create the blind form for the bilingual reviewer and read it back.

Usage: python -m src.calibration export --direction prs-pbt
       python -m src.calibration import --direction prs-pbt --file filled_form.xlsx
The form shows what a judge sees in round 1: source, candidate A and candidate B.
It contains no system names, no reference and no judge verdicts.
"""

from __future__ import annotations

import argparse
import csv
import json

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

from src.common import ROOT, SPLITS
from src.judge.blind import candidates, load_mapping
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


def calibration_ids(direction: str) -> list[str]:
    return json.loads((SPLITS / "judge_ids.json").read_text(encoding="utf-8"))[direction]["calibration"]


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


def import_form(direction: str, path: str) -> None:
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
    with open(CALIBRATION / direction / "reviewer.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("id", "verdict", "note"), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("export", "import"))
    parser.add_argument("--direction", choices=sorted(DIRECTION_LANGUAGES), required=True)
    parser.add_argument("--file", help="the filled form (import only)")
    arguments = parser.parse_args()
    if arguments.action == "export":
        export(arguments.direction)
    elif arguments.file:
        import_form(arguments.direction, arguments.file)
    else:
        parser.error("import needs --file")


if __name__ == "__main__":
    main()
