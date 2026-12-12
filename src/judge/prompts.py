"""Prompt templates. They are the whole of what a judge sees."""

from __future__ import annotations

from src.common import DARI, PASHTO

LANGUAGE_NAMES = {
    DARI: "Dari (Afghan Persian, written in Arabic script)",
    PASHTO: "Pashto (written in Arabic script)",
}

SYSTEM = """You are a careful bilingual translation evaluator.
You compare two candidate translations, A and B, of one source sentence.

Judge meaning first. Check against the source: the participants and who does what to whom,
actions, names, numbers, dates, negation, grammatical gender, number, and formality of address.
A candidate that is not written in the requested target language (for example Dari or Iranian
Persian instead of Pashto), or that mostly copies the source, has a severe error.
Fluency matters only when meaning is equal.

Answer with one verdict:
- "A": candidate A is better
- "B": candidate B is better
- "tie": the evidence supports both equally
- "review": the meaning or your verdict is unresolved and a bilingual human should check

Reply with a single JSON object with the keys "verdict", "confidence" ("low", "medium" or "high")
and "reason" (at most 60 words, in English). Round 3 also asks for "reference_conflicts_source"."""


def build_prompt(
    source: str, candidate_a: str, candidate_b: str, source_language: str, target_language: str,
    reference: str | None = None,
) -> str:
    parts = [
        f"Source language: {LANGUAGE_NAMES[source_language]}",
        f"Target language: {LANGUAGE_NAMES[target_language]}",
        f"\nSource sentence:\n{source}",
        f"\nCandidate A:\n{candidate_a}",
        f"\nCandidate B:\n{candidate_b}",
    ]
    if reference is not None:
        parts.append(
            f"\nHuman reference translation (it may itself be incomplete or wrong):\n{reference}\n"
            "\nJudge A and B again against the source, using the reference as additional evidence. "
            'Add the key "reference_conflicts_source" (true or false).'
        )
    return "\n".join(parts)
