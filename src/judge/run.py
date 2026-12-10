"""Run the three judging rounds. Safe to interrupt: finished judgements are skipped.

Usage: python -m src.judge.run --direction prs-pbt --judge mimo
Round 1: A/B blind with the source. Round 2: fresh request with A and B swapped.
Round 3: the human reference is shown as well (same order as round 1).
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone

from dotenv import load_dotenv

from src.common import ROOT, load_config, read_jsonl
from src.judge.blind import JUDGE_DIR, SYSTEMS, candidates, judge_item_ids, load_mapping
from src.judge.clients import Judge
from src.judge.prompts import SYSTEM, build_prompt
from src.runs import DIRECTION_LANGUAGES
from src.testset import load_items
from src.textnorm import normalize

ROUNDS = (1, 2, 3)


def decisions_path(direction: str, judge: str):
    return JUDGE_DIR / "decisions" / direction / f"{judge}.jsonl"


def raw_path(direction: str, judge: str):
    return JUDGE_DIR / "raw" / direction / f"{judge}.jsonl"


def finished(direction: str, judge: str) -> set[tuple[str, int]]:
    path = decisions_path(direction, judge)
    return {(r["id"], r["round"]) for r in read_jsonl(path)} if path.exists() else set()


def missing_judgements(direction: str) -> dict[str, int]:
    """Judges that have started but not finished, plus the baseline judge."""
    expected = len(judge_item_ids(direction)) * len(ROUNDS)
    missing = {}
    for name, spec in load_config("judge")["judges"].items():
        done = len(finished(direction, name))
        if done < expected and (done or spec.get("baseline")):
            missing[name] = expected - done
    return missing


def order_for_round(candidate_a: str, round_number: int) -> tuple[str, str]:
    """The systems shown as (A, B). Round 2 swaps the round 1 order."""
    other = next(s for s in SYSTEMS if s != candidate_a)
    return (other, candidate_a) if round_number == 2 else (candidate_a, other)


def _append(path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def judge_direction(judge: Judge, direction: str, limit: int | None = None) -> None:
    source_language, target_language = DIRECTION_LANGUAGES[direction]
    items = {item["id"]: item for item in load_items("tico19")}
    translations, mapping = candidates(direction), load_mapping(direction)
    done = finished(direction, judge.name)
    for position, item_id in enumerate(judge_item_ids(direction)[:limit]):
        for round_number in ROUNDS:
            if (item_id, round_number) in done:
                continue
            first, second = order_for_round(mapping[item_id], round_number)
            record = {"id": item_id, "round": round_number}
            if translations[item_id][first] == translations[item_id][second]:
                record |= {"verdict": "tie", "identical_candidates": True}
            else:
                prompt = build_prompt(
                    normalize(items[item_id][source_language], source_language),
                    translations[item_id][first],
                    translations[item_id][second],
                    source_language,
                    target_language,
                    reference=items[item_id][target_language] if round_number == 3 else None,
                )
                verdict, raw = judge.ask(SYSTEM, prompt)
                record |= {k: verdict.get(k) for k in ("verdict", "confidence", "reason")}
                if round_number == 3:
                    record["reference_conflicts_source"] = bool(verdict.get("reference_conflicts_source"))
                _append(raw_path(direction, judge.name), {"id": item_id, "round": round_number, "response": raw})
            record |= {"model": judge.spec["model"], "date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
            _append(decisions_path(direction, judge.name), record)
        if position % 25 == 0:
            print(f"{judge.name} {direction}: item {position + 1}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--direction", choices=sorted(DIRECTION_LANGUAGES), required=True)
    parser.add_argument("--judge", choices=sorted(load_config("judge")["judges"]), required=True)
    parser.add_argument("--limit", type=int, help="only the first N items (connection test)")
    arguments = parser.parse_args()
    load_dotenv(ROOT / ".env")
    config = load_config("judge")
    judge = Judge(
        arguments.judge, config["judges"][arguments.judge], config["max_output_tokens"], config["max_attempts"]
    )
    judge_direction(judge, arguments.direction, arguments.limit)


if __name__ == "__main__":
    main()
