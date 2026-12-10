"""Evidence for the cleaning thresholds.

Usage: python -m src.thresholds
Compares each signal on three sets: human-translated Dari-Pashto pairs
(FLORES-200 dev), the same sentences deliberately mispaired, and a random
sample of the raw mined corpus. FLORES-200 devtest and TICO-19 are not used.
"""

from __future__ import annotations

import random

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.common import DARI, PASHTO, RESULTS, load_config, write_json  # noqa: E402
from src.corpus import read_flores, read_mined  # noqa: E402
from src.rules import Pair, character_similarity, first_violation, length_ratio  # noqa: E402
from src.signals import model_signals  # noqa: E402
from src.textnorm import normalize  # noqa: E402

PERCENTILES = (0.5, 1, 2, 5, 25, 50, 75, 95, 98, 99, 99.5)
SIGNALS = ("length_ratio", "character_similarity", "pashto_lid", "persian_lid", "labse_similarity")


def to_pair(dari: str, pashto: str) -> Pair:
    return Pair(dari, pashto, normalize(dari, DARI), normalize(pashto, PASHTO))


def measure(pairs: list[Pair]) -> dict[str, list[float]]:
    scored = model_signals(pairs)
    return {
        "length_ratio": [length_ratio(p) for p in pairs],
        "character_similarity": [character_similarity(p) for p in pairs],
        "pashto_lid": [s.pashto_lid for s in scored],
        "persian_lid": [s.dari_lid for s in scored],
        "labse_similarity": [s.similarity for s in scored],
    }


def main() -> None:
    config = load_config("cleaning")
    rng = random.Random(config["seed"])
    flores = read_flores("dev")
    human = [to_pair(r[DARI], r[PASHTO]) for r in flores]
    shifted = [to_pair(r[DARI], flores[(i + 1) % len(flores)][PASHTO]) for i, r in enumerate(flores)]
    mined = [to_pair(r.dari, r.pashto) for r in rng.sample(list(read_mined()), 5000)]
    sets = {"human_pairs": human, "mispaired": shifted, "raw_mined_sample": mined}
    values = {name: measure(pairs) for name, pairs in sets.items()}

    output = RESULTS / "thresholds"
    output.mkdir(parents=True, exist_ok=True)
    write_json(
        output / "percentiles.json",
        {
            signal: {
                name: {str(q): round(float(np.percentile(v[signal], q)), 4) for q in PERCENTILES}
                for name, v in values.items()
            }
            for signal in SIGNALS
        },
    )
    violations = [first_violation(p, config) for p in human]
    rejected = [v[0] for v in violations if v]
    write_json(
        output / "false_rejections_on_human_pairs.json",
        {
            "pairs": len(human),
            "rejected_by_text_rules": len(rejected),
            "by_rule": {rule: rejected.count(rule) for rule in sorted(set(rejected))},
        },
    )
    figure, axes = plt.subplots(len(SIGNALS), 1, figsize=(8, 16))
    for axis, signal in zip(axes, SIGNALS):
        everything = [x for v in values.values() for x in v[signal]]
        bins = np.linspace(min(everything), np.percentile(everything, 99.5), 60)
        for name, v in values.items():
            axis.hist(v[signal], bins=bins, histtype="step", density=True, label=name)
        axis.set_title(signal)
        axis.legend()
    figure.tight_layout()
    figure.savefig(output / "signal_distributions.png", dpi=110)


if __name__ == "__main__":
    main()
