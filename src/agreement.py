"""Agreement statistics and the council vote."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence


def cohen_kappa(first: Sequence[str], second: Sequence[str]) -> float | None:
    """Cohen's kappa; None when it is undefined (both raters used one label only)."""
    if len(first) != len(second) or not first:
        raise ValueError("raters must label the same non-empty list of items")
    total = len(first)
    observed = sum(a == b for a, b in zip(first, second)) / total
    counts_a, counts_b = Counter(first), Counter(second)
    expected = sum(counts_a[label] * counts_b[label] for label in counts_a) / total**2
    return None if expected == 1 else (observed - expected) / (1 - expected)


def fleiss_kappa(items: Sequence[Sequence[str]]) -> float | None:
    """Fleiss' kappa for items that were all labelled by the same number of raters."""
    raters = len(items[0])
    if raters < 2 or any(len(labels) != raters for labels in items):
        raise ValueError("every item needs the same number (at least 2) of labels")
    totals: Counter[str] = Counter()
    agreement = 0.0
    for labels in items:
        counts = Counter(labels)
        totals.update(counts)
        agreement += (sum(c * c for c in counts.values()) - raters) / (raters * (raters - 1))
    observed = agreement / len(items)
    expected = sum((c / (len(items) * raters)) ** 2 for c in totals.values())
    return None if expected == 1 else (observed - expected) / (1 - expected)


def majority_vote(labels: Sequence[str]) -> str:
    """The most common label; "review" when there is no single most common one."""
    ranked = Counter(labels).most_common()
    if len(ranked) > 1 and ranked[0][1] == ranked[1][1]:
        return "review"
    return ranked[0][0]
