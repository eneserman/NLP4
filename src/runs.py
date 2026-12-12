"""Run definitions shared by translation, scoring and judging."""

from __future__ import annotations

from dataclasses import dataclass

from src.common import DARI, PASHTO

DIRECTION_LANGUAGES = {"prs-pbt": (DARI, PASHTO), "pbt-prs": (PASHTO, DARI)}
RUN_NAMES = {
    ("prs-pbt", "direct"): "R1",
    ("prs-pbt", "pivot"): "R2",
    ("pbt-prs", "direct"): "R3",
    ("pbt-prs", "pivot"): "R4",
    ("prs-pbt", "lora"): "R5",
    ("pbt-prs", "lora"): "R6",
}


@dataclass(frozen=True)
class Run:
    direction: str
    route: str
    dataset: str = "tico19"  # or "flores"

    @property
    def run_id(self) -> str:
        suffix = "" if self.dataset == "tico19" else f"_{self.dataset}"
        return f"{RUN_NAMES[self.direction, self.route]}_{self.direction}_{self.route}{suffix}"

    @property
    def source_language(self) -> str:
        return DIRECTION_LANGUAGES[self.direction][0]

    @property
    def target_language(self) -> str:
        return DIRECTION_LANGUAGES[self.direction][1]
