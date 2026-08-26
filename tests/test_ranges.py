import pytest

from poker.cards import parse_cards
from poker.ranges import (
    CODE_COMBOS, HandRange, RangeParseError, TOTAL_COMBOS, hand_code, top_percent_codes,
)


def test_combo_counts():
    assert len(CODE_COMBOS["AA"]) == 6
    assert len(CODE_COMBOS["AKs"]) == 4
    assert len(CODE_COMBOS["AKo"]) == 12
    assert sum(len(v) for v in CODE_COMBOS.values()) == TOTAL_COMBOS


def test_hand_code():
    assert hand_code(*parse_cards("AsKs")) == "AKs"
    assert hand_code(*parse_cards("AsKd")) == "AKo"
    assert hand_code(*parse_cards("7c7d")) == "77"


def test_plus_notation():
    pairs = HandRange.parse("QQ+")
    assert set(pairs.codes()) == {"AA", "KK", "QQ"}
    suited = HandRange.parse("ATs+")
    assert set(suited.codes()) == {"AKs", "AQs", "AJs", "ATs"}
    both = HandRange.parse("KQ")
    assert set(both.codes()) == {"KQs", "KQo"}


def test_span_notation():
    assert set(HandRange.parse("JJ-88").codes()) == {"JJ", "TT", "99", "88"}
    assert set(HandRange.parse("A5s-A2s").codes()) == {"A5s", "A4s", "A3s", "A2s"}
    assert set(HandRange.parse("T9s-76s").codes()) == {"T9s", "98s", "87s", "76s"}


def test_weights_and_percent():
    full = HandRange.parse("random")
    assert len(full) == TOTAL_COMBOS
    assert full.percent() == pytest.approx(100.0)
    half = HandRange.parse("AA:0.5")
    assert half.total_weight() == pytest.approx(3.0)


def test_exact_combos_and_blockers():
    exact = HandRange.parse("AhKd")
    assert len(exact) == 1
    blocked = HandRange.parse("AA").without_cards(parse_cards("As"))
    assert len(blocked) == 3   # AA minus the three combos containing the ace of spades


def test_top_percent_is_close_to_target():
    for target in (5, 10, 20, 40):
        codes = top_percent_codes(target)
        percent = HandRange.from_codes(codes).percent()
        assert abs(percent - target) < 2.0
    assert "AA" in top_percent_codes(1)


def test_bad_notation_raises():
    with pytest.raises(RangeParseError):
        HandRange.parse("XX")
