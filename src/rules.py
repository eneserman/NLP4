"""Per-pair cleaning rules. Each rule returns a short reason, or None to keep the pair.

Rules receive both the raw and the normalised text. Language evidence is read
from the raw text because normalisation rewrites some Persian letters (گ) into
Pashto ones (ګ).
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from difflib import SequenceMatcher

from src.textnorm import to_ascii_digits

# Letters that Pashto uses and Dari does not. ګ is left out on purpose (see above).
PASHTO_LETTERS = frozenset("ټډړږښڼېۍځڅ")

_ARABIC_LETTER = re.compile("[\u0621-\u064a\u0671-\u06d3\u06d5\u06fa-\u06fc\u0750-\u077f]")
_URL_OR_MARKUP = re.compile(
    r"https?://|www\.|\S+@\S+\.\w+|<[^>]{1,40}>|\[/?\w{1,10}\]|\b\w+\.(?:com|org|net|ir|af)\b", re.I
)
_SEPARATORS = re.compile(r"[|»«›‹•·▪►▼=_~^*#]{1}")
_NUMBER = re.compile(r"\d+(?:\.\d+)*")
# Thousands separators between digit groups: comma, Arabic thousands mark, Arabic comma.
_THOUSANDS = re.compile(r"(?<=\d)[,\u066c\u060c](?=\d{3}(?!\d))")


@dataclass(frozen=True)
class Pair:
    raw_dari: str
    raw_pashto: str
    dari: str
    pashto: str


def arabic_letter_ratio(text: str) -> float:
    letters = sum(c.isalpha() for c in text)
    return len(_ARABIC_LETTER.findall(text)) / letters if letters else 0.0


def numbers_in(text: str) -> set[str]:
    """Numbers in a comparable form: ASCII digits without thousands separators."""
    ascii_text = to_ascii_digits(text).replace("\u066b", ".")
    return set(_NUMBER.findall(_THOUSANDS.sub("", ascii_text)))


def length_ratio(pair: Pair) -> float:
    return len(pair.pashto) / max(len(pair.dari), 1)


def character_similarity(pair: Pair) -> float:
    return SequenceMatcher(None, pair.dari, pair.pashto, autojunk=False).ratio()


def unique_token_ratio(text: str) -> float:
    tokens = text.split()
    return len(set(tokens)) / len(tokens) if tokens else 0.0


def empty_side(pair: Pair, _: dict) -> str | None:
    return "a side is empty" if not pair.dari or not pair.pashto else None


def url_or_markup(pair: Pair, _: dict) -> str | None:
    for text in (pair.dari, pair.pashto):
        match = _URL_OR_MARKUP.search(text)
        if match:
            return match.group()
    return None


def wrong_script(pair: Pair, config: dict) -> str | None:
    lowest = min(arabic_letter_ratio(pair.dari), arabic_letter_ratio(pair.pashto))
    return f"arabic_letter_ratio={lowest:.2f}" if lowest < config["min_arabic_letter_ratio"] else None


def too_short_or_long(pair: Pair, config: dict) -> str | None:
    counts = (len(pair.dari.split()), len(pair.pashto.split()))
    if min(counts) < config["min_words"] or max(counts) > config["max_words"]:
        return f"words={counts[0]}/{counts[1]}"
    return None


def menu_or_list_boilerplate(pair: Pair, config: dict) -> str | None:
    most = max(len(_SEPARATORS.findall(pair.raw_dari)), len(_SEPARATORS.findall(pair.raw_pashto)))
    return f"separators={most}" if most > config["max_separators"] else None


def repetitive_text(pair: Pair, config: dict) -> str | None:
    for text in (pair.dari, pair.pashto):
        if len(text.split()) >= config["repetition_min_words"]:
            ratio = unique_token_ratio(text)
            if ratio < config["min_unique_token_ratio"]:
                return f"unique_token_ratio={ratio:.2f}"
    return None


def length_mismatch(pair: Pair, config: dict) -> str | None:
    ratio = length_ratio(pair)
    low, high = config["min_length_ratio"], config["max_length_ratio"]
    return f"pashto/dari_chars={ratio:.2f}" if not low <= ratio <= high else None


def number_mismatch(pair: Pair, config: dict) -> str | None:
    """Numbers are language independent, so very different numbers signal misalignment.

    Small differences are tolerated because translators often write numbers as words.
    """
    dari, pashto = numbers_in(pair.dari), numbers_in(pair.pashto)
    if dari and pashto:
        mismatch = len(dari & pashto) / len(dari | pashto) < config["min_number_overlap"]
    else:
        mismatch = len(dari | pashto) > config["max_unmatched_numbers"]
    return f"dari={sorted(dari)} pashto={sorted(pashto)}" if mismatch else None


def source_copy(pair: Pair, config: dict) -> str | None:
    similarity = character_similarity(pair)
    return f"similarity={similarity:.2f}" if similarity > config["max_character_similarity"] else None


def pashto_side_without_pashto_letters(pair: Pair, config: dict) -> str | None:
    if len(pair.raw_pashto.split()) < config["pashto_letter_min_words"]:
        return None
    return "no Pashto-specific letter" if not PASHTO_LETTERS & set(pair.raw_pashto) else None


def dari_side_with_pashto_letters(pair: Pair, config: dict) -> str | None:
    count = sum(c in PASHTO_LETTERS for c in pair.raw_dari)
    return f"pashto_letters={count}" if count > config["max_pashto_letters_in_dari"] else None


Rule = Callable[[Pair, dict], "str | None"]

# Order matters only for which reason is logged: cheap, unambiguous rules run first.
RULES: tuple[Rule, ...] = (
    empty_side,
    url_or_markup,
    wrong_script,
    too_short_or_long,
    menu_or_list_boilerplate,
    repetitive_text,
    pashto_side_without_pashto_letters,
    dari_side_with_pashto_letters,
    source_copy,
    length_mismatch,
    number_mismatch,
)


def first_violation(pair: Pair, config: dict) -> tuple[str, str] | None:
    for rule in RULES:
        reason = rule(pair, config)
        if reason is not None:
            return rule.__name__, reason
    return None
