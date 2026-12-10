import pytest

from src.common import load_config
from src.rules import Pair, first_violation, numbers_in

CONFIG = load_config("cleaning")
DARI_SENTENCE = "امروز هوا بسیار سرد است و باران می‌بارد."
PASHTO_SENTENCE = "نن هوا ډېره سړه ده او باران اورېږي."


def violation(dari: str, pashto: str) -> str | None:
    result = first_violation(Pair(dari, pashto, dari, pashto), CONFIG)
    return result[0] if result else None


def test_a_good_pair_is_kept():
    assert violation(DARI_SENTENCE, PASHTO_SENTENCE) is None


@pytest.mark.parametrize(
    "dari, pashto, rule",
    [
        ("", PASHTO_SENTENCE, "empty_side"),
        (DARI_SENTENCE + " www.example.com", PASHTO_SENTENCE, "url_or_markup"),
        ("Windows Server Standard Edition download", PASHTO_SENTENCE, "wrong_script"),
        ("سلام دوست", PASHTO_SENTENCE, "too_short_or_long"),
        ("خانه | اخبار | تماس | درباره ما", PASHTO_SENTENCE, "menu_or_list_boilerplate"),
        (DARI_SENTENCE, DARI_SENTENCE, "pashto_side_without_pashto_letters"),
        (PASHTO_SENTENCE, PASHTO_SENTENCE, "dari_side_with_pashto_letters"),
        (DARI_SENTENCE, " ".join([PASHTO_SENTENCE] * 3), "repetitive_text"),
        (DARI_SENTENCE, PASHTO_SENTENCE + " په کابل کې خلک کور ته ځي ځکه چې سړه ده او لاره بنده ده.", "length_mismatch"),
        (DARI_SENTENCE + " ۱۲ و ۱۵", PASHTO_SENTENCE + " ۳۰ او ۴۰", "number_mismatch"),
    ],
)
def test_each_rule_rejects_its_target(dari, pashto, rule):
    assert violation(dari, pashto) == rule


def test_numbers_are_compared_across_digit_shapes_and_separators():
    assert numbers_in("۵۵،۰۰۰ و ۲٫۳") == numbers_in("55,000 and 2.3") == {"55000", "2.3"}


def test_one_number_written_as_a_word_is_tolerated():
    assert violation(DARI_SENTENCE + " ۳", PASHTO_SENTENCE) is None
