from src.common import DARI, PASHTO
from src.textnorm import normalize, normalize_for_scoring, normalize_with_report

PASHTO_ONLY_LETTERS = "ټډړږښګڼېۍ"


def test_dari_folds_arabic_yeh_and_kaf():
    assert normalize("كتابي", DARI) == "کتابی"


def test_pashto_keeps_the_distinct_yeh_letters():
    assert normalize("ي ی ې ۍ ئ", PASHTO) == "ي ی ې ۍ ئ"


def test_pashto_specific_letters_survive_normalisation():
    assert normalize(PASHTO_ONLY_LETTERS, PASHTO) == PASHTO_ONLY_LETTERS


def test_tatweel_vowel_marks_and_direction_marks_are_removed():
    assert normalize("\u200fدری\u0640\u0640\u0640اب مثلا\u064b\u200e", DARI) == "دریاب مثلا"


def test_zwnj_is_kept_inside_words_and_dropped_next_to_spaces():
    assert normalize("می\u200cروم", DARI) == "می\u200cروم"
    assert normalize("کتاب\u200c ها", DARI) == "کتاب ها"


def test_report_names_only_the_steps_that_changed_the_text():
    assert normalize_with_report("سلام", DARI) == ("سلام", [])
    assert normalize_with_report("سلام  دنیا", DARI)[1] == ["whitespace"]


def test_scoring_normalisation_ignores_digit_shape():
    assert normalize_for_scoring("۱۴ ورځې", PASHTO) == normalize_for_scoring("14 ورځې", PASHTO)
