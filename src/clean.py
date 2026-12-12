"""Turn the raw mined corpus into the cleaned corpus and log every decision.

Usage: python -m src.clean
Outputs: data/clean/dari_pashto.jsonl.gz and data/cleaning_log/.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from src.common import CLEAN, CLEANING_LOG, DARI, PASHTO, load_config, write_json, write_jsonl
from src.corpus import MinedRow, read_mined
from src.dedup import NearDuplicateIndex, duplicate_key
from src.rules import Pair, first_violation
from src.signals import ModelSignals, model_signals
from src.textnorm import normalize_with_report


@dataclass(frozen=True)
class Candidate:
    row: MinedRow
    pair: Pair


def normalise_rows(rows: list[MinedRow]) -> tuple[list[Candidate], list[dict]]:
    candidates, changes = [], []
    for row in rows:
        dari, dari_steps = normalize_with_report(row.dari, DARI)
        pashto, pashto_steps = normalize_with_report(row.pashto, PASHTO)
        candidates.append(Candidate(row, Pair(row.dari, row.pashto, dari, pashto)))
        if dari_steps or pashto_steps:
            changes.append({"id": row.row_id, "dari": dari_steps, "pashto": pashto_steps})
    return candidates, changes


def removal(candidate: Candidate, rule: str, detail: str) -> dict:
    return {"id": candidate.row.row_id, "rule": rule, "detail": detail}


def apply_text_rules(candidates: list[Candidate], config: dict) -> tuple[list[Candidate], list[dict]]:
    kept, removed = [], []
    for candidate in candidates:
        violation = first_violation(candidate.pair, config)
        if violation:
            removed.append(removal(candidate, *violation))
        else:
            kept.append(candidate)
    return kept, removed


def model_violation(signals: ModelSignals, config: dict) -> tuple[str, str] | None:
    if signals.pashto_lid < config["min_pashto_lid"]:
        return "pashto_side_not_pashto", f"p={signals.pashto_lid:.2f} top={signals.pashto_label}"
    if signals.dari_lid < config["min_persian_lid"]:
        return "dari_side_not_persian", f"p={signals.dari_lid:.2f} top={signals.dari_label}"
    if signals.similarity < config["min_labse_similarity"]:
        return "misaligned_low_similarity", f"labse={signals.similarity:.3f}"
    return None


def apply_model_rules(
    candidates: list[Candidate], config: dict
) -> tuple[list[tuple[Candidate, ModelSignals]], list[dict]]:
    kept, removed = [], []
    for candidate, signals in zip(candidates, model_signals([c.pair for c in candidates])):
        violation = model_violation(signals, config)
        if violation:
            removed.append(removal(candidate, *violation))
        else:
            kept.append((candidate, signals))
    return kept, removed


def deduplicate(
    scored: list[tuple[Candidate, ModelSignals]], config: dict
) -> tuple[list[tuple[Candidate, ModelSignals]], list[dict]]:
    """Keep one translation per sentence on each side, preferring higher similarity."""
    ordered = sorted(scored, key=lambda item: (-item[1].similarity, item[0].row.row_id))
    sides = ("dari", "pashto")
    seen: dict[str, dict[str, int]] = {side: {} for side in sides}
    near = {side: NearDuplicateIndex(config["near_duplicate_jaccard"]) for side in sides}
    kept, removed = [], []
    for candidate, signals in ordered:
        texts = {side: getattr(candidate.pair, side) for side in sides}
        violation = None
        for side in sides:
            key = duplicate_key(texts[side])
            if key in seen[side]:
                violation = (f"duplicate_{side}", f"of={seen[side][key]}")
                break
        if violation is None:
            for side in sides:
                match = near[side].find(texts[side])
                if match is not None:
                    violation = (f"near_duplicate_{side}", f"of={match}")
                    break
        if violation:
            removed.append(removal(candidate, *violation))
            continue
        for side in sides:
            seen[side][duplicate_key(texts[side])] = candidate.row.row_id
            near[side].add(str(candidate.row.row_id), texts[side])
        kept.append((candidate, signals))
    kept.sort(key=lambda item: item[0].row.row_id)
    return kept, removed


def clean_record(candidate: Candidate, signals: ModelSignals) -> dict:
    row = candidate.row
    return {
        "id": row.row_id,
        DARI: candidate.pair.dari,
        PASHTO: candidate.pair.pashto,
        "laser_score": round(row.laser_score, 4),
        "labse_similarity": round(signals.similarity, 4),
        "dari_url": row.dari_url,
        "pashto_url": row.pashto_url,
    }


def main() -> None:
    config = load_config("cleaning")
    rows = list(read_mined())
    candidates, changes = normalise_rows(rows)
    candidates, removed = apply_text_rules(candidates, config)
    scored, removed_by_models = apply_model_rules(candidates, config)
    kept, removed_duplicates = deduplicate(scored, config)
    removed = sorted(removed + removed_by_models + removed_duplicates, key=lambda r: r["id"])

    write_jsonl(CLEAN / "dari_pashto.jsonl.gz", (clean_record(c, s) for c, s in kept))
    write_jsonl(CLEANING_LOG / "removed.jsonl.gz", removed)
    write_jsonl(CLEANING_LOG / "normalised.jsonl.gz", changes)
    write_json(
        CLEANING_LOG / "summary.json",
        {
            "raw_pairs": len(rows),
            "pairs_changed_by_normalisation": len(changes),
            "normalisation_steps": dict(
                Counter(step for c in changes for side in ("dari", "pashto") for step in c[side]).most_common()
            ),
            "removed_by_rule": dict(Counter(r["rule"] for r in removed).most_common()),
            "removed_total": len(removed),
            "clean_pairs": len(kept),
        },
    )
    print(f"{len(rows)} raw -> {len(kept)} clean pairs")


if __name__ == "__main__":
    main()
