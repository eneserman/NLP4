"""Build results/REPORT.md and its figures from the committed result files.

Usage: python -m src.report
Sections whose input does not exist yet are left out, so every number in the
report comes from a file written by the pipeline.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.common import CLEANING_LOG, RESULTS, ROOT, SPLITS, read_jsonl
from src.runs import DIRECTION_LANGUAGES, Run

DIRECTION_TITLES = {"prs-pbt": "Dari to Pashto", "pbt-prs": "Pashto to Dari"}
DATASET_TITLES = {"tico19": "TICO-19 test (frozen)", "flores": "FLORES-200 devtest"}
FIGURES = RESULTS / "figures"


def _load(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def table(header: list[str], rows: list[list]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return lines + ["| " + " | ".join(str(c) for c in row) + " |" for row in rows] + [""]


def percent(value: float) -> str:
    return f"{100 * value:.1f}%"


def corpus_section() -> list[str]:
    cleaning = _load(CLEANING_LOG / "summary.json")
    splits = _load(SPLITS / "summary.json")
    if not cleaning or not splits:
        return []
    removed = sorted(cleaning["removed_by_rule"].items(), key=lambda item: -item[1])
    figure, axes = plt.subplots(figsize=(8, 5))
    axes.barh([r for r, _ in removed][::-1], [n for _, n in removed][::-1], color="#4472c4")
    axes.set_xlabel("pairs removed")
    figure.tight_layout()
    figure.savefig(FIGURES / "cleaning_removals.png", dpi=150)
    plt.close(figure)
    return [
        "## Corpus", "",
        f"{cleaning['raw_pairs']:,} raw pairs, {cleaning['removed_total']:,} removed, "
        f"{cleaning['clean_pairs']:,} clean pairs "
        f"(train {splits['train']:,}, dev {splits['dev']:,}; frozen test {splits['test']:,} TICO-19 pairs).", "",
        *table(["Removal rule", "Pairs"], [[rule, f"{n:,}"] for rule, n in removed]),
        "![Removals per rule](figures/cleaning_removals.png)", "",
    ]


def audit_section() -> list[str]:
    audit = _load(RESULTS / "audit.json")
    if not audit:
        return []
    answers = ("yes", "partly", "no", "unsure")
    return [
        "## Human spot check of the cleaning", "",
        "Team members who do not read Dari or Pashto compared machine English glosses, "
        "without knowing which pairs had been kept. Approximate evidence only.", "",
        *table(
            ["Pairs", "Count", *(f"same meaning: {a}" for a in answers)],
            [[group, data["pairs"], *(data[a] for a in answers)] for group, data in audit.items()],
        ),
    ]


def metrics_section() -> list[str]:
    metrics = _load(RESULTS / "metrics.json")
    if not metrics:
        return []
    lines = ["## Automatic metrics", ""]
    for dataset, directions in metrics.items():
        for direction, result in directions.items():
            target = result["target_language"]
            extra = "no_pashto_letter_rate" if target == "pbt_Arab" else "labelled_iranian_persian_rate"
            lines += [f"### {DATASET_TITLES[dataset]}: {DIRECTION_TITLES[direction]} ({result['items']} sentences)", ""]
            lines += table(
                ["Run", "Route", "BLEU", "chrF++", "Off-target", "Copied source", extra.replace("_", " ")],
                [
                    [Run(direction, route, dataset).run_id.split("_")[0], route, r["bleu"], r["chrf++"],
                     percent(r["off_target_rate"]), percent(r["copied_source_rate"]), percent(r[extra])]
                    for route, r in result["routes"].items()
                ],
            )
            if result["paired_bootstrap"]:
                lines += table(
                    ["Compared with direct", "Metric", "Difference", "p (paired bootstrap)"],
                    [[c["system"], c["metric"], c["difference"], c["p_value"]] for c in result["paired_bootstrap"]],
                )
    return lines


def judge_tables(summary: dict) -> list[str]:
    lines = table(
        ["Judge", "Round", "direct better", "pivot better", "tie", "review"],
        [
            [name, r, *(percent(data[f"round_{r}"][label]) for label in ("direct", "pivot", "tie", "review"))]
            for name, data in summary["per_judge"].items()
            for r in (1, 2, 3)
        ],
    )
    lines += table(
        ["Judge", "Same decision after swapping A and B", "Same decision with the reference"],
        [
            [name, percent(d["round_1_vs_2_consistency"]), percent(d["round_1_vs_3_consistency"])]
            for name, d in summary["per_judge"].items()
        ],
    )
    if "between_judges" in summary:
        lines += table(
            ["Judge pair (round 1)", "Raw agreement", "Cohen's kappa"],
            [[pair, percent(k["raw_agreement"]), k["kappa_4_labels"]] for pair, k in summary["between_judges"].items()],
        )
        lines += [f"Fleiss' kappa across judges: {summary['fleiss_kappa_round_1']}.", ""]
    return lines


def judge_section() -> list[str]:
    judge = _load(RESULTS / "judge.json")
    if not judge:
        return []
    lines = ["## LLM judge council", "", "Verdicts are recorded by system after the A/B mapping was revealed.", ""]
    for direction, result in judge.items():
        lines += [f"### {DIRECTION_TITLES[direction]}: all {result['items']} judged sentences", ""]
        lines += judge_tables(result)
        subset = result.get("reviewed_sentences")
        if subset:
            lines += [
                f"### {DIRECTION_TITLES[direction]}: the {subset['items']} sentences of the reviewer", "",
                "Includes every judge that finished these sentences.", "",
            ]
            lines += judge_tables(subset)
        human = result["human_calibration"]
        if human is None:
            lines += ["**Human calibration: not done yet.**", ""]
            continue
        for number, block in ((1, human), (2, human.get("reviewer_2"))):
            if block is None:
                continue
            lines += [f"Calibration against bilingual reviewer {number} ({block['items']} sentences):", ""]
            lines += table(
                ["Compared with reviewer", "Raw agreement", "Cohen's kappa (4 labels)", "Kappa (tie/review merged)"],
                [
                    [name, percent(k["raw_agreement"]), k["kappa_4_labels"], k["kappa_tie_review_merged"]]
                    for name, k in block["reviewer_vs"].items()
                ],
            )
        if "between_reviewers" in human:
            k = human["between_reviewers"]
            lines += [
                f"The two reviewers worked alone. On the {k['items']} sentences both judged, they agree on "
                f"{percent(k['raw_agreement'])} (Cohen's kappa {k['kappa_4_labels']}).", "",
            ]
    return lines


def facts_section() -> list[str]:
    facts = _load(RESULTS / "facts.json")
    if not facts:
        return []
    types = sorted({t for system in facts["systems"].values() for t in system})
    return [
        "## Facts as a graph", "",
        f"{facts['sentences']} sentences; frames and checks are AI judgements "
        f"(checkers: {', '.join(facts['checkers'])}). A fact counts as kept if more than half of the checkers say so.", "",
        *table(
            ["System", *types],
            [
                [system, *(percent(values[t]["rate"]) if t in values else "-" for t in types)]
                for system, values in facts["systems"].items()
            ],
        ),
        *table(
            ["Compared with direct", "Difference in facts kept", "95% interval (sentence bootstrap)"],
            [
                [system, f"{100 * d['difference']:+.1f} points", " to ".join(f"{100 * x:+.1f}" for x in d["ci95"])]
                for system, d in facts["difference_to_direct"].items()
            ],
        ),
    ]


def lora_section() -> list[str]:
    log = _load(ROOT / "models" / "lora_adapter" / "training_log.json")
    if not log:
        return []
    return [
        "## LoRA adapter", "",
        f"{log['trainable_parameters']:,} of {log['total_parameters']:,} parameters trained on "
        f"{log['train_pairs']:,} pairs (both directions). Best epoch on dev: {log['best_epoch']}.", "",
        *table(
            ["Epoch", "Train loss", "dev chrF++ Dari to Pashto", "dev chrF++ Pashto to Dari"],
            [["before", "-", *(log["dev_chrf_before_training"][d] for d in DIRECTION_LANGUAGES)]]
            + [
                [e["epoch"], e["train_loss"], *(e["dev_chrf++"][d] for d in DIRECTION_LANGUAGES)]
                for e in log["epochs"]
            ],
        ),
    ]


def examples_section(count: int = 5) -> list[str]:
    """The first test sentences, with the English original as a gloss. Not cherry-picked."""
    lines = []
    for direction, (_, target) in DIRECTION_LANGUAGES.items():
        paths = {route: ROOT / "runs" / Run(direction, route).run_id / "outputs.jsonl" for route in ("direct", "pivot", "lora")}
        outputs = {route: list(read_jsonl(path))[:count] for route, path in paths.items() if path.exists()}
        if not outputs:
            continue
        items = list(read_jsonl(SPLITS / "test.jsonl"))[:count]
        lines += [f"### {DIRECTION_TITLES[direction]}", ""]
        for index, item in enumerate(items):
            lines += [f"**{item['id']}** (English original: {item['eng_Latn']})", ""]
            lines += [f"- reference: {item[target]}"]
            for route, rows in outputs.items():
                lines += [f"- {route}: {rows[index]['hypothesis']}"]
                if "english" in rows[index]:
                    lines += [f"- pivot English: {rows[index]['english']}"]
            lines += [""]
    return ["## Examples (first sentences of the test set)", "", *lines] if lines else []


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    lines = ["# Results", "", "Generated by `python -m src.report`. Do not edit by hand.", ""]
    for section in (corpus_section, audit_section, metrics_section, judge_section, facts_section, lora_section, examples_section):
        lines += section()
    (RESULTS / "REPORT.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
