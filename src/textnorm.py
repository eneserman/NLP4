"""Language-aware normalisation of Dari and Pashto text written in Arabic script.

Dari and Pashto share a script but not an alphabet. Pashto uses U+064A (ي),
U+06CC (ی), U+06D0 (ې) and U+06CD (ۍ) as different letters, so the Arabic yeh
is only folded for Dari. The target orthography of each language was checked
against the human translations in FLORES-200 and TICO-19.
"""

from __future__ import annotations

import html
import re
import unicodedata

from src.common import DARI, PASHTO

# Arabic presentation forms (ligatures and positional glyphs from old encodings).
_PRESENTATION_FORMS = re.compile("[\ufb50-\ufdff\ufe70-\ufefc]+")
# Zero-width joiner, direction marks, embeddings, isolates, BOM, soft hyphen.
_INVISIBLE = re.compile("[\u200d\u200e\u200f\u202a-\u202e\u2066-\u2069\ufeff\u00ad\u200b\u061c]")
_TATWEEL = re.compile("\u0640+")
# Optional vowel marks. U+0654 (hamza above) and U+0659 (Pashto zwarakay) are letters
# of the orthography and are deliberately not listed.
_HARAKAT = re.compile("[\u064b-\u0652\u0670\u0656]")
_ARABIC_INDIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "۰۱۲۳۴۵۶۷۸۹")
_ALL_DIGITS_TO_ASCII = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
_SPACES = re.compile(r"\s+")
_STRAY_ZWNJ = re.compile("\u200c*(?= )|(?<= )\u200c+|^\u200c+|\u200c+$|(?<=\u200c)\u200c+")

_LETTER_VARIANTS = {
    # Arabic kaf -> keheh, Arabic yeh and alef maksura -> Farsi yeh.
    DARI: str.maketrans({"ك": "ک", "ي": "ی", "ى": "ی"}),
    # Pashto writes gaf as U+06AB (ګ); U+064A (ي) is kept.
    PASHTO: str.maketrans({"ك": "ک", "ى": "ی", "گ": "ګ"}),
}


def _steps(language: str):
    yield "html_entities", html.unescape
    yield "presentation_forms", lambda t: _PRESENTATION_FORMS.sub(
        lambda m: unicodedata.normalize("NFKC", m.group()), t
    )
    yield "unicode_nfc", lambda t: unicodedata.normalize("NFC", t)
    yield "invisible_characters", lambda t: _INVISIBLE.sub("", t)
    yield "tatweel", lambda t: _TATWEEL.sub("", t)
    yield "vowel_marks", lambda t: _HARAKAT.sub("", t)
    if language in _LETTER_VARIANTS:
        table = _LETTER_VARIANTS[language]
        yield "letter_variants", lambda t: t.translate(table)
    yield "arabic_indic_digits", lambda t: t.translate(_ARABIC_INDIC_DIGITS)
    yield "whitespace", lambda t: _STRAY_ZWNJ.sub("", _SPACES.sub(" ", t).strip()).strip()


def normalize_with_report(text: str, language: str) -> tuple[str, list[str]]:
    """Return the normalised text and the names of the steps that changed it."""
    changed: list[str] = []
    for name, step in _steps(language):
        result = step(text)
        if result != text:
            changed.append(name)
            text = result
    return text, changed


def normalize(text: str, language: str) -> str:
    return normalize_with_report(text, language)[0]


def to_ascii_digits(text: str) -> str:
    return text.translate(_ALL_DIGITS_TO_ASCII)


def normalize_for_scoring(text: str, language: str) -> str:
    """Applied identically to hypotheses and references before BLEU and chrF++.

    The TICO-19 Dari references use Persian digits and the Pashto ones ASCII
    digits, so digit shape would otherwise count as a translation error.
    """
    return to_ascii_digits(normalize(text, language))
