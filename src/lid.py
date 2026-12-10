"""Language identification with GlotLID (a fastText classifier over 1600+ languages)."""

from __future__ import annotations

from huggingface_hub import hf_hub_download

from src.common import load_config

# GlotLID labels accepted for each side. Dari and Iranian Persian are close
# varieties that text-only identification cannot separate reliably, so both
# Persian labels are accepted on the Dari side. Pashto dialect labels are pooled.
PERSIAN_LABELS = frozenset({"prs_Arab", "pes_Arab", "fas_Arab"})
PASHTO_LABELS = frozenset({"pbt_Arab", "pbu_Arab", "pst_Arab", "pus_Arab"})


class LanguageIdentifier:
    def __init__(self) -> None:
        import fasttext

        spec = load_config("models")["language_id"]
        path = hf_hub_download(spec["name"], spec["file"], revision=spec["revision"])
        self._model = fasttext.load_model(path)

    def family_probability(self, texts: list[str], family: frozenset[str]) -> list[tuple[float, str]]:
        """For each text: total probability of the family and the top-1 label."""
        labels, probabilities = self._model.predict([t.replace("\n", " ") for t in texts], k=10)
        results = []
        for text_labels, text_probabilities in zip(labels, probabilities):
            names = [label.removeprefix("__label__") for label in text_labels]
            total = sum(float(p) for n, p in zip(names, text_probabilities) if n in family)
            results.append((min(total, 1.0), names[0]))
        return results
