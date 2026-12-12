"""Turn recorded A/B verdicts into results, after the mapping has been revealed.

Usage: python -m src.judge.analyze
Writes results/judge.json, judge/flags/<direction>.csv (items for bilingual review)
and, when reviewer verdicts exist, calibration/<direction>/disagreements.csv.
"""

from __future__ import annotations

import csv
from collections import Counter
from itertools import combinations
from pathlib import Path

from src.calibration import reviewer_file
from src.agreement import cohen_kappa, fleiss_kappa, majority_vote
from src.common import RESULTS, ROOT, load_config, read_jsonl, write_json
from src.judge.blind import (
    JUDGE_DIR,
    REVEALED,
    calibration_ids,
    candidates,
    judge_item_ids,
    load_mapping,
    mapping_name,
)
from src.judge.run import ROUNDS, covers, decisions_path, missing_judgements, order_for_round
from src.runs import DIRECTION_LANGUAGES
from src.testset import load_items

CALIBRATION = ROOT / "calibration"
LABELS = ("direct", "pivot", "tie", "review")


def to_system(verdict: str, candidate_a: str, round_number: int) -> str:
    """Translate a positional verdict into the system whose text was chosen."""
    if verdict not in ("A", "B"):
        return verdict
    return order_for_round(candidate_a, round_number)[("A", "B").index(verdict)]


def system_verdicts(direction: str, judge: str, mapping: dict[str, str]) -> dict[int, dict[str, str]]:
    verdicts: dict[int, dict[str, str]] = {r: {} for r in ROUNDS}
    for row in read_jsonl(decisions_path(direction, judge)):
        verdicts[row["round"]][row["id"]] = to_system(row["verdict"], mapping[row["id"]], row["round"])
    return verdicts


def distribution(labels: dict[str, str]) -> dict[str, float]:
    counts = Counter(labels.values())
    return {label: round(counts[label] / len(labels), 4) for label in LABELS}


def consistency(first: dict[str, str], second: dict[str, str]) -> float:
    return round(sum(first[i] == second[i] for i in first) / len(first), 4)


def collapse(label: str) -> str:
    """Binary-choice view used for the second kappa: tie and review both abstain."""
    return label if label in ("direct", "pivot") else "no_preference"


def kappa_report(first: list[str], second: list[str]) -> dict:
    def rounded(value: float | None) -> float | None:
        return None if value is None else round(value, 4)

    return {
        "items": len(first),
        "raw_agreement": round(sum(a == b for a, b in zip(first, second)) / len(first), 4),
        "kappa_4_labels": rounded(cohen_kappa(first, second)),
        "kappa_tie_review_merged": rounded(
            cohen_kappa([collapse(x) for x in first], [collapse(x) for x in second])
        ),
    }


def reviewer_verdicts(direction: str, mapping: dict[str, str], reviewer: int = 1) -> dict[str, dict] | None:
    path = CALIBRATION / direction / reviewer_file(reviewer)
    if not path.exists():
        return None
    with open(path, encoding="utf-8", newline="") as handle:
        return {
            row["id"]: {"system": to_system(row["verdict"], mapping[row["id"]], 1), "note": row["note"]}
            for row in csv.DictReader(handle)
        }


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["id"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _context(direction: str, item_id: str, items: dict, translations: dict) -> dict:
    source, target = DIRECTION_LANGUAGES[direction]
    return {
        "id": item_id,
        "english": items[item_id]["eng_Latn"],
        "source": items[item_id][source],
        "reference": items[item_id][target],
        **translations[item_id],
    }


def council_of(verdicts: dict, judges: list[str], ids: list[str]) -> dict[int, dict[str, str]]:
    return {r: {i: majority_vote([verdicts[j][r][i] for j in judges]) for i in ids} for r in ROUNDS}


def judging_summary(verdicts: dict, judges: list[str], ids: list[str]) -> dict:
    """Verdict shares, consistency and agreement for judges that all judged `ids`."""
    raters = {name: {r: {i: verdicts[name][r][i] for i in ids} for r in ROUNDS} for name in judges}
    if len(judges) > 1:
        raters["council"] = council_of(verdicts, judges, ids)
    summary: dict = {"items": len(ids), "judges": judges, "per_judge": {}}
    for name, rounds in raters.items():
        summary["per_judge"][name] = {
            **{f"round_{r}": distribution(rounds[r]) for r in ROUNDS},
            "round_1_vs_2_consistency": consistency(rounds[1], rounds[2]),
            "round_1_vs_3_consistency": consistency(rounds[1], rounds[3]),
        }
    if len(judges) > 1:
        summary["between_judges"] = {
            f"{a} vs {b}": kappa_report([raters[a][1][i] for i in ids], [raters[b][1][i] for i in ids])
            for a, b in combinations(judges, 2)
        }
        fleiss = fleiss_kappa([[verdicts[j][1][i] for j in judges] for i in ids])
        summary["fleiss_kappa_round_1"] = None if fleiss is None else round(fleiss, 4)
    return summary


def calibration_block(human: dict[str, dict], raters: dict) -> dict:
    labels = [human[i]["system"] for i in human]
    return {
        "items": len(human),
        "reviewer_distribution": distribution({i: v["system"] for i, v in human.items()}),
        "reviewer_vs": {name: kappa_report(labels, [rounds[1][i] for i in human]) for name, rounds in raters.items()},
    }


def analyze_direction(direction: str) -> dict:
    mapping = load_mapping(direction)
    ids, reviewed = judge_item_ids(direction), calibration_ids(direction)
    present = [name for name in load_config("judge")["judges"] if decisions_path(direction, name).exists()]
    verdicts = {name: system_verdicts(direction, name, mapping) for name in present}
    complete = [name for name in present if covers(direction, name, ids)]
    on_reviewed = [name for name in present if covers(direction, name, reviewed)]

    result = judging_summary(verdicts, complete, ids)
    if on_reviewed != complete:
        # A judge stopped early (for example by a quota) still counts on the reviewed sentences.
        result["reviewed_sentences"] = judging_summary(verdicts, on_reviewed, reviewed)

    items = {item["id"]: item for item in load_items("tico19")}
    translations = candidates(direction)
    flags = []
    for item_id in ids:
        for name in present:
            if any(item_id not in verdicts[name][r] for r in ROUNDS):
                continue
            r1, r2, r3 = (verdicts[name][r][item_id] for r in ROUNDS)
            if len({r1, r2, r3}) > 1 or "review" in (r1, r2, r3):
                flags.append({**_context(direction, item_id, items, translations),
                              "judge": name, "round_1": r1, "round_2": r2, "round_3": r3})
    _write_csv(JUDGE_DIR / "flags" / f"{direction}.csv", flags)
    result["flagged_items"] = len({f["id"] for f in flags})

    human = reviewer_verdicts(direction, mapping)
    if human is None:
        result["human_calibration"] = None
        return result
    raters = {name: verdicts[name] for name in on_reviewed}
    if len(on_reviewed) > 1:
        raters["council"] = council_of(verdicts, on_reviewed, reviewed)
    result["human_calibration"] = calibration_block(human, raters)
    second = reviewer_verdicts(direction, mapping, 2)
    if second is not None:
        # A second reviewer who worked alone: how much do two people agree, and how
        # do the judges compare with each of them?
        common = [i for i in human if i in second]
        result["human_calibration"]["reviewer_2"] = calibration_block(second, raters)
        result["human_calibration"]["between_reviewers"] = kappa_report(
            [human[i]["system"] for i in common], [second[i]["system"] for i in common]
        )
    disagreements = [
        {
            **_context(direction, i, items, translations),
            "reviewer": v["system"],
            **{name: rounds[1][i] for name, rounds in raters.items()},
            "reviewer_note": v["note"],
            "category": "",
        }
        for i, v in human.items()
        if any(rounds[1][i] != v["system"] for rounds in raters.values())
    ]
    # Never overwrite a file in which categories have already been filled in.
    target = CALIBRATION / direction / "disagreements.csv"
    if not target.exists():
        _write_csv(target, disagreements)
    return result


def main() -> None:
    results = {}
    for direction in DIRECTION_LANGUAGES:
        if not (REVEALED / mapping_name(direction)).exists():
            print(f"{direction}: mapping not revealed yet, skipped")
            continue
        if missing_judgements(direction):
            raise RuntimeError(f"{direction}: judging is incomplete")
        results[direction] = analyze_direction(direction)
    if results:
        write_json(RESULTS / "judge.json", results)


if __name__ == "__main__":
    main()
