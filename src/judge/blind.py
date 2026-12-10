"""The hidden A/B assignment, using commit and reveal.

Usage: python -m src.judge.blind create --direction prs-pbt   (before judging; commit the .sha256)
       python -m src.judge.blind reveal --direction prs-pbt   (after judges and reviewer)

The mapping file contains a random salt, so the committed hash cannot be reversed
by trying assignments. It is ignored by git until it is revealed.
"""

from __future__ import annotations

import argparse
import json
import random
import secrets
import shutil

from src.common import ROOT, SPLITS, load_config, read_jsonl, sha256_file, write_json
from src.runs import DIRECTION_LANGUAGES, Run

JUDGE_DIR = ROOT / "judge"
HIDDEN = JUDGE_DIR / "hidden"
REVEALED = JUDGE_DIR / "revealed"
SYSTEMS = ("direct", "pivot")


def mapping_name(direction: str) -> str:
    return f"ab_mapping_{direction}.json"


def load_mapping(direction: str) -> dict[str, str]:
    """item id -> system shown as candidate A in round 1. Verifies the commitment."""
    name = mapping_name(direction)
    path = REVEALED / name if (REVEALED / name).exists() else HIDDEN / name
    committed = (JUDGE_DIR / f"{name}.sha256").read_text(encoding="utf-8").strip()
    if sha256_file(path) != committed:
        raise RuntimeError(f"{path} does not match the committed hash")
    return json.loads(path.read_text(encoding="utf-8"))["candidate_a"]


def judge_item_ids(direction: str) -> list[str]:
    return json.loads((SPLITS / "judge_ids.json").read_text(encoding="utf-8"))[direction]["judge"]


def calibration_ids(direction: str) -> list[str]:
    """The judged items that the human reviewer also sees."""
    return json.loads((SPLITS / "judge_ids.json").read_text(encoding="utf-8"))[direction]["calibration"]


def candidates(direction: str) -> dict[str, dict[str, str]]:
    """item id -> {system: translation} for the items that are judged."""
    outputs = {
        system: {row["id"]: row["hypothesis"] for row in read_jsonl(_output_path(direction, system))}
        for system in SYSTEMS
    }
    return {i: {s: outputs[s][i] for s in SYSTEMS} for i in judge_item_ids(direction)}


def _output_path(direction: str, system: str):
    return ROOT / "runs" / Run(direction, system).run_id / "outputs.jsonl"


def create(direction: str) -> None:
    name = mapping_name(direction)
    if (JUDGE_DIR / f"{name}.sha256").exists():
        raise RuntimeError(f"a commitment for {direction} already exists")
    rng = random.Random(f"{load_config('judge')['seed']}-{secrets.token_hex(16)}")
    mapping = {item: rng.choice(SYSTEMS) for item in judge_item_ids(direction)}
    write_json(HIDDEN / name, {"salt": secrets.token_hex(32), "candidate_a": mapping})
    (JUDGE_DIR / f"{name}.sha256").write_text(sha256_file(HIDDEN / name) + "\n", encoding="utf-8", newline="\n")


def reveal(direction: str, without_reviewer: bool = False) -> None:
    from src.judge.run import missing_judgements

    missing = missing_judgements(direction)
    if missing:
        raise RuntimeError(f"cannot reveal {direction}: judgements missing for {missing}")
    if not without_reviewer and not (ROOT / "calibration" / direction / "reviewer.csv").exists():
        raise RuntimeError(
            f"cannot reveal {direction}: import the reviewer's form first, "
            "or pass --without-reviewer if there will be none"
        )
    REVEALED.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(HIDDEN / mapping_name(direction), REVEALED / mapping_name(direction))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("create", "reveal"))
    parser.add_argument("--direction", choices=sorted(DIRECTION_LANGUAGES), required=True)
    parser.add_argument("--without-reviewer", action="store_true", help="reveal without human verdicts")
    arguments = parser.parse_args()
    if arguments.action == "create":
        create(arguments.direction)
    else:
        reveal(arguments.direction, arguments.without_reviewer)


if __name__ == "__main__":
    main()
