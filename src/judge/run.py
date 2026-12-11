"""Run the three judging rounds. Safe to interrupt: finished judgements are skipped.

Usage: python -m src.judge.run --direction prs-pbt --judge mimo [--reviewed-only]
Round 1: A/B blind with the source. Round 2: fresh request with A and B swapped.
Round 3: the human reference is shown as well (same order as round 1).
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

from dotenv import load_dotenv

from src.common import ROOT, load_config, read_jsonl
from src.judge.blind import JUDGE_DIR, SYSTEMS, calibration_ids, candidates, judge_item_ids, load_mapping
from src.judge.clients import Judge, JudgeError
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


def covers(direction: str, judge: str, item_ids: list[str]) -> bool:
    """True if the judge has decided every round of every listed item."""
    done = finished(direction, judge)
    return all((item_id, r) in done for item_id in item_ids for r in ROUNDS)


def missing_judgements(direction: str) -> dict[str, str]:
    """What blocks the reveal.

    The baseline judge must have judged everything. Any other judge that takes part
    must at least have judged the sentences that the human reviewer sees.
    """
    missing = {}
    for name, spec in load_config("judge")["judges"].items():
        if spec.get("baseline"):
            if not covers(direction, name, judge_item_ids(direction)):
                missing[name] = "not all judged sentences are done"
        elif finished(direction, name) and not covers(direction, name, calibration_ids(direction)):
            missing[name] = "the reviewed sentences are not done"
    return missing


def order_for_round(candidate_a: str, round_number: int) -> tuple[str, str]:
    """The systems shown as (A, B). Round 2 swaps the round 1 order."""
    other = next(s for s in SYSTEMS if s != candidate_a)
    return (other, candidate_a) if round_number == 2 else (candidate_a, other)


def _append(path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def judge_direction(judge: Judge, direction: str, limit: int | None = None, reviewed_only: bool = False) -> None:
    """Judge every open (item, round). Requests run in parallel and are independent."""
    source_language, target_language = DIRECTION_LANGUAGES[direction]
    items = {item["id"]: item for item in load_items("tico19")}
    translations, mapping = candidates(direction), load_mapping(direction)
    done = finished(direction, judge.name)
    # The reviewer's items come first, so a quota limit leaves the most useful part done.
    reviewed = set(calibration_ids(direction))
    ordered = sorted(judge_item_ids(direction), key=lambda item_id: item_id not in reviewed)
    if reviewed_only:
        ordered = [item_id for item_id in ordered if item_id in reviewed]
    open_judgements = [
        (item_id, round_number)
        for item_id in ordered[:limit]
        for round_number in ROUNDS
        if (item_id, round_number) not in done
    ]

    def one(item_id: str, round_number: int) -> tuple[dict, dict | None]:
        first, second = order_for_round(mapping[item_id], round_number)
        record = {"id": item_id, "round": round_number}
        raw = None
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
            verdict, response = judge.ask(SYSTEM, prompt)
            record |= {k: verdict.get(k) for k in ("verdict", "confidence", "reason")}
            if round_number == 3:
                record["reference_conflicts_source"] = bool(verdict.get("reference_conflicts_source"))
            raw = {"id": item_id, "round": round_number, "response": response}
        record |= {"model": judge.spec["model"], "date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        return record, raw

    failures: list[str] = []
    with ThreadPoolExecutor(max_workers=judge.spec["parallel_requests"]) as pool:
        futures = [pool.submit(one, *judgement) for judgement in open_judgements]
        # Only this thread writes, so rows are never interleaved.
        for count, future in enumerate(as_completed(futures), start=1):
            try:
                record, raw = future.result()
            except JudgeError as error:
                failures.append(str(error))
                if len(failures) >= judge.spec["parallel_requests"] * 2:
                    # Most likely a quota or outage: stop and resume later.
                    pool.shutdown(cancel_futures=True)
                    break
                continue
            if raw:
                _append(raw_path(direction, judge.name), raw)
            _append(decisions_path(direction, judge.name), record)
            if count % 100 == 0:
                print(f"{judge.name} {direction}: {count}/{len(open_judgements)}", flush=True)
    if failures:
        raise JudgeError(f"{len(failures)} judgements failed, run again to resume. Last: {failures[-1]}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--direction", choices=sorted(DIRECTION_LANGUAGES), required=True)
    parser.add_argument("--judge", choices=sorted(load_config("judge")["judges"]), required=True)
    parser.add_argument("--limit", type=int, help="only the first N items (connection test)")
    parser.add_argument("--reviewed-only", action="store_true", help="only the sentences the human reviewer sees")
    arguments = parser.parse_args()
    load_dotenv(ROOT / ".env")
    config = load_config("judge")
    judge = Judge(
        arguments.judge, config["judges"][arguments.judge], config["max_output_tokens"], config["max_attempts"]
    )
    judge_direction(judge, arguments.direction, arguments.limit, arguments.reviewed_only)


if __name__ == "__main__":
    main()
