"""Facts as a graph: are the roles and values of a sentence kept in translation?

Usage: python -m src.facts extract          (AI-written frames for 40 factual sentences)
       python -m src.facts check --judge mimo
       python -m src.facts report
A frame is a list of (subject, relation, object) facts taken from the English
original of a TICO-19 sentence. Each translation is checked against the frame in
its own request without a system name. Frames and checks are AI judgements.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

from dotenv import load_dotenv

from src.common import RESULTS, ROOT, load_config, read_jsonl, write_json, write_jsonl
from src.judge.clients import Judge, JudgeError, parse_json
from src.judge.prompts import LANGUAGE_NAMES
from src.runs import DIRECTION_LANGUAGES, Run
from src.testset import load_items

FACTS = ROOT / "facts"
ROUTES = ("direct", "pivot", "lora")

EXTRACT_SYSTEM = """You turn one factual English sentence into a small event graph.
Return a JSON object {"facts": [...]} with 2 to 6 facts. Each fact is an object with
"subject", "relation", "object" and "type", where type is one of "role" (who does what
to whom), "number", "time", "place", "negation", "attribute".
Only state what the sentence says. Keep each field short."""

CHECK_SYSTEM = """You check whether a translation keeps given facts.
You receive numbered facts (in English) and one translation in another language.
For every fact decide from the translation alone whether it states it with the same
participants, roles, numbers, time, place and polarity. A missing, changed or garbled
fact is false. A translation in the wrong language keeps no fact.
Return a JSON object {"kept": [true or false, ...]} with one entry per fact, in order."""


def select_items(config: dict) -> list[dict]:
    """Sentences with a number and a moderate length, so that they carry checkable facts."""
    eligible = [
        item
        for item in load_items("tico19")
        if re.search(r"\d", item["eng_Latn"])
        and config["min_words"] <= len(item["eng_Latn"].split()) <= config["max_words"]
    ]
    return sorted(random.Random(config["seed"]).sample(eligible, config["sentences"]), key=lambda i: i["id"])


def parse_frame(text: str) -> dict:
    facts = parse_json(text).get("facts")
    keys = {"subject", "relation", "object", "type"}
    if not facts or not all(isinstance(f, dict) and keys <= f.keys() for f in facts):
        raise JudgeError("frame is missing facts or fields")
    return {"facts": facts}


def parse_kept(expected: int):
    def parse(text: str) -> dict:
        kept = parse_json(text).get("kept")
        if not isinstance(kept, list) or len(kept) != expected or not all(isinstance(k, bool) for k in kept):
            raise JudgeError(f"expected {expected} true/false values, got {kept!r}")
        return {"kept": kept}

    return parse


def _judge(name: str) -> Judge:
    config = load_config("judge")
    return Judge(name, config["judges"][name], config["max_output_tokens"], config["max_attempts"])


def extract() -> None:
    config = load_config("facts")
    judge = _judge(config["extractor"])

    def one(item: dict) -> dict:
        frame, _ = judge.ask(EXTRACT_SYSTEM, item["eng_Latn"], parse_frame)
        return {"id": item["id"], "english": item["eng_Latn"], **frame, "extracted_by_ai": judge.spec["model"]}

    with ThreadPoolExecutor(max_workers=judge.spec["parallel_requests"]) as pool:
        write_jsonl(FACTS / "frames.jsonl", list(pool.map(one, select_items(config))))


def check(judge_name: str) -> None:
    judge = _judge(judge_name)
    frames = list(read_jsonl(FACTS / "frames.jsonl"))
    path = FACTS / "checks" / f"{judge_name}.jsonl"
    done = {(r["id"], r["direction"], r["route"]) for r in read_jsonl(path)} if path.exists() else set()

    jobs = []
    for direction, (_, target) in DIRECTION_LANGUAGES.items():
        for route in ROUTES:
            outputs_path = ROOT / "runs" / Run(direction, route).run_id / "outputs.jsonl"
            if not outputs_path.exists():
                continue
            outputs = {r["id"]: r["hypothesis"] for r in read_jsonl(outputs_path)}
            jobs.extend(
                (frame, direction, route, target, outputs[frame["id"]])
                for frame in frames
                if (frame["id"], direction, route) not in done
            )

    def one(job) -> dict:
        frame, direction, route, target, translation = job
        facts = "\n".join(
            f"{i}. [{f['type']}] {f['subject']} | {f['relation']} | {f['object']}"
            for i, f in enumerate(frame["facts"], start=1)
        )
        prompt = f"Facts:\n{facts}\n\nTranslation ({LANGUAGE_NAMES[target]}):\n{translation}"
        answer, _ = judge.ask(CHECK_SYSTEM, prompt, parse_kept(len(frame["facts"])))
        return {
            "id": frame["id"], "direction": direction, "route": route, **answer,
            "model": judge.spec["model"], "date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }

    path.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=judge.spec["parallel_requests"]) as pool, open(
        path, "a", encoding="utf-8", newline="\n"
    ) as handle:
        for record in pool.map(one, jobs):
            handle.write(json.dumps(record) + "\n")
            handle.flush()


def majority_kept(checks: dict[str, list[dict]]) -> dict[tuple[str, str, str], list[bool]]:
    """(direction, route, id) -> per fact: do more than half of the checkers say it is kept?

    Only translations that every checker has seen are included. With two checkers
    this means both must agree.
    """
    votes: dict[tuple[str, str, str], list[list[bool]]] = {}
    for rows in checks.values():
        for row in rows:
            votes.setdefault((row["direction"], row["route"], row["id"]), []).append(row["kept"])
    return {
        key: [sum(per_judge) * 2 > len(per_judge) for per_judge in zip(*answers)]
        for key, answers in votes.items()
        if len(answers) == len(checks)
    }


def preserved_rates(frames: list[dict], checks: dict[str, list[dict]]) -> dict:
    """Share of facts kept per system, overall and per fact type."""
    types = {f["id"]: [fact["type"] for fact in f["facts"]] for f in frames}
    tally: dict[tuple[str, str], dict[str, list[int]]] = {}
    for (direction, route, item_id), facts in majority_kept(checks).items():
        for fact_type, kept in zip(types[item_id], facts):
            for key in ("all", fact_type):
                counts = tally.setdefault((direction, route), {}).setdefault(key, [0, 0])
                counts[0] += kept
                counts[1] += 1
    return {
        f"{direction}_{route}": {
            key: {"kept": k, "facts": n, "rate": round(k / n, 4)} for key, (k, n) in sorted(by_type.items())
        }
        for (direction, route), by_type in sorted(tally.items())
    }


def route_differences(checks: dict[str, list[dict]], samples: int, seed: int) -> dict:
    """Difference in kept facts against the direct route, with a 95% bootstrap interval.

    Whole sentences are resampled, because facts of one sentence are not independent.
    """
    kept = majority_kept(checks)
    result = {}
    for direction in DIRECTION_LANGUAGES:
        for route in ROUTES[1:]:
            ids = sorted(i for d, r, i in kept if (d, r) == (direction, route) and (d, "direct", i) in kept)
            if not ids:
                continue
            pairs = [
                (sum(kept[direction, route, i]) - sum(kept[direction, "direct", i]), len(kept[direction, route, i]))
                for i in ids
            ]
            rng = random.Random(seed)
            draws = []
            for _ in range(samples):
                drawn = rng.choices(pairs, k=len(pairs))
                draws.append(sum(d for d, _ in drawn) / sum(n for _, n in drawn))
            draws.sort()
            result[f"{direction}_{route}"] = {
                "difference": round(sum(d for d, _ in pairs) / sum(n for _, n in pairs), 4),
                "ci95": [round(draws[int(samples * 0.025)], 4), round(draws[int(samples * 0.975) - 1], 4)],
            }
    return result


def report() -> None:
    config = load_config("facts")
    frames = list(read_jsonl(FACTS / "frames.jsonl"))
    checks = {p.stem: list(read_jsonl(p)) for p in sorted((FACTS / "checks").glob("*.jsonl"))}
    write_json(
        RESULTS / "facts.json",
        {
            "sentences": len(frames),
            "checkers": sorted(checks),
            "systems": preserved_rates(frames, checks),
            "difference_to_direct": route_differences(checks, config["bootstrap_samples"], config["seed"]),
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("extract", "check", "report"))
    parser.add_argument("--judge", choices=sorted(load_config("judge")["judges"]))
    arguments = parser.parse_args()
    load_dotenv(ROOT / ".env")
    if arguments.action == "extract":
        extract()
    elif arguments.action == "report":
        report()
    elif arguments.judge:
        check(arguments.judge)
    else:
        parser.error("check needs --judge")


if __name__ == "__main__":
    main()
