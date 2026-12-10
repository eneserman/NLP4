"""Compute the model-based signals (language ID and cross-lingual similarity)."""

from __future__ import annotations

from dataclasses import dataclass

from src.embed import SentenceSimilarity
from src.lid import PASHTO_LABELS, PERSIAN_LABELS, LanguageIdentifier
from src.rules import Pair


@dataclass(frozen=True)
class ModelSignals:
    dari_lid: float
    dari_label: str
    pashto_lid: float
    pashto_label: str
    similarity: float


def model_signals(pairs: list[Pair]) -> list[ModelSignals]:
    identifier = LanguageIdentifier()
    # Language ID reads the raw text: normalisation would disguise Persian as Pashto.
    dari = identifier.family_probability([p.raw_dari for p in pairs], PERSIAN_LABELS)
    pashto = identifier.family_probability([p.raw_pashto for p in pairs], PASHTO_LABELS)
    similarity = SentenceSimilarity().pairwise([p.dari for p in pairs], [p.pashto for p in pairs])
    return [
        ModelSignals(d[0], d[1], p[0], p[1], float(s))
        for d, p, s in zip(dari, pashto, similarity)
    ]
