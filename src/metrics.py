"""Corpus BLEU, chrF++, paired bootstrap and off-target language rates for every run.

Usage: python -m src.metrics
Reads runs/*/outputs.jsonl and writes results/metrics.json.

BLEU uses sacreBLEU's "intl" tokeniser because the default 13a tokeniser does not
split Arabic-script punctuation (، ؛ ؟). Hypotheses and references get the same
normalisation (src.textnorm.normalize_for_scoring).
"""

from __future__ import annotations

from sacrebleu.metrics import BLEU, CHRF
from sacrebleu.significance import PairedTest

from src.common import DARI, PASHTO, RESULTS, RUNS, read_jsonl, write_json
from src.lid import PASHTO_LABELS, PERSIAN_LABELS, LanguageIdentifier
from src.rules import PASHTO_LETTERS
from src.runs import DIRECTION_LANGUAGES, RUN_NAMES, Run
from src.testset import load_items
from src.textnorm import normalize_for_scoring

BOOTSTRAP_SAMPLES = 1000


def _metrics(references: list[str] | None = None) -> dict:
    streams = None if references is None else [references]
    return {
        "bleu": BLEU(tokenize="intl", references=streams),
        "chrf++": CHRF(word_order=2, references=streams),
    }


def score(hypotheses: list[str], references: list[str]) -> dict:
    result = {}
    for name, metric in _metrics().items():
        value = metric.corpus_score(hypotheses, [references])
        result[name] = round(value.score, 2)
        result[f"{name}_signature"] = str(metric.get_signature())
    return result


def significance(systems: list[tuple[str, list[str]]], references: list[str]) -> list[dict]:
    """Paired bootstrap of every system against the first one (the direct route)."""
    comparisons = []
    metrics = {"bleu": BLEU(tokenize="intl"), "chrf++": CHRF(word_order=2)}
    _, table = PairedTest(
        systems, metrics, references=[references], test_type="bs", n_samples=BOOTSTRAP_SAMPLES
    )()
    names = table.pop("System")
    for metric, results in table.items():
        for name, result in zip(names[1:], results[1:]):
            comparisons.append(
                {
                    "metric": metric,
                    "baseline": names[0],
                    "system": name,
                    "difference": round(result.score - results[0].score, 2),
                    "p_value": round(result.p_value, 4),
                }
            )
    return comparisons


def language_rates(identifier: LanguageIdentifier, hypotheses: list[str], sources: list[str], target: str) -> dict:
    """Share of outputs that are not in the target language, or just copy the source."""
    family = PASHTO_LABELS if target == PASHTO else PERSIAN_LABELS
    predictions = identifier.family_probability(hypotheses, family)
    total = len(hypotheses)
    rates = {
        "off_target_rate": sum(p < 0.5 or not h for (p, _), h in zip(predictions, hypotheses)) / total,
        "copied_source_rate": sum(h == s for h, s in zip(hypotheses, sources)) / total,
    }
    if target == PASHTO:
        rates["no_pashto_letter_rate"] = sum(not PASHTO_LETTERS & set(h) for h in hypotheses) / total
    if target == DARI:
        # Dari vs Iranian Persian is unreliable from text alone; reported as indicative.
        rates["labelled_iranian_persian_rate"] = sum(label == "pes_Arab" for _, label in predictions) / total
    return {key: round(value, 4) for key, value in rates.items()}


def evaluate_direction(identifier: LanguageIdentifier, direction: str, dataset: str) -> dict | None:
    source_language, target = DIRECTION_LANGUAGES[direction]
    items = load_items(dataset)
    references = [normalize_for_scoring(item[target], target) for item in items]
    systems, rows = [], {}
    for route in ("direct", "pivot", "lora"):
        if (direction, route) not in RUN_NAMES:
            continue
        path = RUNS / Run(direction, route, dataset).run_id / "outputs.jsonl"
        if not path.exists():
            continue
        outputs = list(read_jsonl(path))
        if [o["id"] for o in outputs] != [i["id"] for i in items]:
            raise RuntimeError(f"{path} does not cover the evaluation items in order")
        raw = [o["hypothesis"] for o in outputs]
        hypotheses = [normalize_for_scoring(h, target) for h in raw]
        rows[route] = {
            **score(hypotheses, references),
            **language_rates(identifier, raw, [o["source"] for o in outputs], target),
        }
        systems.append((route, hypotheses))
    if not rows:
        return None
    return {
        "items": len(items),
        "source_language": source_language,
        "target_language": target,
        "routes": rows,
        "paired_bootstrap": significance(systems, references) if len(systems) > 1 else [],
    }


def main() -> None:
    identifier = LanguageIdentifier()
    results = {}
    for dataset in ("tico19", "flores"):
        for direction in DIRECTION_LANGUAGES:
            evaluation = evaluate_direction(identifier, direction, dataset)
            if evaluation:
                results.setdefault(dataset, {})[direction] = evaluation
    write_json(RESULTS / "metrics.json", results)


if __name__ == "__main__":
    main()
