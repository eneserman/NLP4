"""Cross-lingual sentence similarity with LaBSE, used as an alignment check."""

from __future__ import annotations

import numpy as np

from src.common import load_config


class SentenceSimilarity:
    def __init__(self) -> None:
        import torch
        from sentence_transformers import SentenceTransformer

        spec = load_config("models")["embedding"]
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self._model = SentenceTransformer(spec["name"], revision=spec["revision"], device=device)

    def pairwise(self, left: list[str], right: list[str]) -> np.ndarray:
        """Cosine similarity of left[i] and right[i]."""
        kwargs = {"batch_size": 128, "normalize_embeddings": True, "convert_to_numpy": True}
        return (self._model.encode(left, **kwargs) * self._model.encode(right, **kwargs)).sum(axis=1)
