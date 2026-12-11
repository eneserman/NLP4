from io import BytesIO

import pytest

from src.agreement import cohen_kappa, fleiss_kappa, majority_vote
from src.calibration import import_form, parse_answers
from src.facts import preserved_rates
from src.judge.analyze import judging_summary, to_system
from src.judge.clients import JudgeError, parse_verdict
from src.judge.run import order_for_round


def test_cohen_kappa_matches_a_hand_computed_table():
    # 20 A/A, 15 B/B, 5 A/B, 10 B/A: p_o = 0.7, p_e = 0.5, kappa = 0.4
    first = ["A"] * 20 + ["B"] * 15 + ["A"] * 5 + ["B"] * 10
    second = ["A"] * 20 + ["B"] * 15 + ["B"] * 5 + ["A"] * 10
    assert cohen_kappa(first, second) == pytest.approx(0.4)


def test_cohen_kappa_is_undefined_when_both_raters_use_one_label():
    assert cohen_kappa(["tie", "tie"], ["tie", "tie"]) is None


def test_fleiss_kappa_perfect_agreement_is_one():
    assert fleiss_kappa([["A"] * 3, ["B"] * 3]) == pytest.approx(1.0)


def test_council_takes_the_majority_and_reviews_ties():
    assert majority_vote(["direct", "direct", "pivot"]) == "direct"
    assert majority_vote(["direct", "pivot", "tie"]) == "review"
    assert majority_vote(["pivot"]) == "pivot"


def test_round_two_swaps_the_candidates():
    assert order_for_round("pivot", 1) == ("pivot", "direct")
    assert order_for_round("pivot", 2) == ("direct", "pivot")
    assert order_for_round("pivot", 3) == ("pivot", "direct")


def test_choosing_the_same_text_in_both_rounds_gives_the_same_system():
    # "A" in round 1 and "B" in the swapped round 2 point at the same translation.
    assert to_system("A", "direct", 1) == to_system("B", "direct", 2) == "direct"
    assert to_system("review", "direct", 1) == "review"


@pytest.mark.parametrize("text", ['{"verdict": "a"}', 'Sure!\n```json\n{"verdict": "A"}\n```'])
def test_verdicts_are_parsed_from_model_text(text):
    assert parse_verdict(text)["verdict"] == "A"


@pytest.mark.parametrize("text", ["no json here", '{"verdict": "C"}', '{"verdict": "A"'])
def test_unusable_answers_raise(text):
    with pytest.raises(JudgeError):
        parse_verdict(text)


def test_a_fact_is_kept_only_by_majority():
    frames = [{"id": "s1", "facts": [{"type": "role"}, {"type": "number"}]}]
    row = {"id": "s1", "direction": "prs-pbt", "route": "direct"}
    checks = {
        "a": [{**row, "kept": [True, True]}],
        "b": [{**row, "kept": [True, False]}],
        "c": [{**row, "kept": [False, False]}],
    }
    rates = preserved_rates(frames, checks)["prs-pbt_direct"]
    assert rates["role"]["rate"] == 1.0 and rates["number"]["rate"] == 0.0
    assert rates["all"] == {"kept": 1, "facts": 2, "rate": 0.5}


def test_judging_summary_counts_the_council_and_agreement():
    ids = ["s1", "s2"]
    verdicts = {
        "a": {r: {"s1": "direct", "s2": "pivot"} for r in (1, 2, 3)},
        "b": {r: {"s1": "direct", "s2": "tie"} for r in (1, 2, 3)},
    }
    summary = judging_summary(verdicts, ["a", "b"], ids)
    assert summary["per_judge"]["council"]["round_1"] == {"direct": 0.5, "pivot": 0.0, "tie": 0.0, "review": 0.5}
    assert summary["between_judges"]["a vs b"]["raw_agreement"] == 0.5


def test_the_reviewer_form_import_rejects_an_unfinished_form():
    from openpyxl import Workbook

    book = Workbook()
    sheet = book.active
    sheet.title = "Sentences"
    sheet.append(["No", "ID", "Source", "Translation A", "Translation B", "Verdict", "Note"])
    sheet.append([1, "x", "s", "a", "b", None, None])
    form = BytesIO()
    book.save(form)
    form.seek(0)
    with pytest.raises(ValueError):
        import_form("prs-pbt", form)


def test_text_answers_are_matched_to_form_rows():
    ids = ["a", "b", "c"]
    assert parse_answers("1:b, 2: Tie", ids) == [
        {"id": "a", "verdict": "B", "note": ""},
        {"id": "b", "verdict": "tie", "note": ""},
    ]
    for broken in ("1:A, 3:B", "1:maybe", "1:A, 2:A, 3:A, 4:A", ""):
        with pytest.raises(ValueError):
            parse_answers(broken, ids)
