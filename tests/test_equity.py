import random

import pytest

from poker.cards import parse_cards
from poker.equity import clear_caches, hand_equity, hand_potential, range_equity_map
from poker.ranges import HandRange, hand_code


@pytest.fixture(autouse=True)
def _clean():
    clear_caches()
    yield
    clear_caches()


def equity(hero, board, villain, trials=6000, seed=1):
    return hand_equity(parse_cards(hero), parse_cards(board), [HandRange.parse(villain)],
                       trials=trials, rng=random.Random(seed)).equity


def test_known_preflop_matchups():
    # Textbook numbers: AA is about 80% against KK, and 77 vs AKo is a coin flip.
    assert equity("AsAd", "", "KhKc") == pytest.approx(0.82, abs=0.03)
    assert equity("7s7d", "", "AhKc") == pytest.approx(0.55, abs=0.03)
    assert equity("AsKs", "", "random") == pytest.approx(0.67, abs=0.02)
    assert equity("2c7d", "", "random") == pytest.approx(0.34, abs=0.02)


def test_river_equity_is_exact_and_absolute():
    # Hero has the nut flush on a finished board: nothing beats it.
    result = hand_equity(parse_cards("AhTh"), parse_cards("Kh7h2c3h9d"),
                         [HandRange.parse("random")], rng=random.Random(2))
    assert result.exact
    assert result.equity == pytest.approx(1.0, abs=1e-9)


def test_dead_cards_are_respected():
    # Hero holds two aces and a third is on board, so villain's "AA, KK" range
    # can only be KK -- which is drawing to running quads against trip aces.
    result = hand_equity(parse_cards("AsAd"), parse_cards("Ah7c2d"),
                         [HandRange.parse("AA, KK")], trials=1500, rng=random.Random(3))
    assert result.equity > 0.99


def test_fully_blocked_range_falls_back_to_random():
    # When every combo in an opponent's range is blocked, the model treats them
    # as holding anything rather than dividing by zero -- the same answer as
    # passing a random range.
    board, hero = parse_cards("2c7d9s"), parse_cards("AhKh")
    # Hero holds the ace of hearts, so the exact combo AhAd cannot exist.
    blocked = hand_equity(hero, board, [HandRange.parse("AhAd")],
                          trials=3000, rng=random.Random(3)).equity
    anything = hand_equity(hero, board, [HandRange.parse("random")],
                           trials=3000, rng=random.Random(3)).equity
    assert blocked == pytest.approx(anything, abs=0.03)
    assert 0.3 < blocked < 0.95


def test_more_opponents_means_less_equity():
    one = equity("AsKs", "", "top 20%")
    three = hand_equity(parse_cards("AsKs"), [], [HandRange.parse("top 20%")] * 3,
                        trials=4000, rng=random.Random(4)).equity
    assert three < one


def test_range_equity_map_ranks_hands_correctly():
    board = parse_cards("Kd7c2s")
    subject = HandRange.parse("KK, AKs, 72o, 33")
    opponent = HandRange.parse("top 30%")
    scores = range_equity_map(subject, opponent, board, runout_samples=30,
                              rng=random.Random(5))
    by_code = {}
    for combo, value in scores.items():
        by_code.setdefault(hand_code(*combo), []).append(value)
    average = {code: sum(v) / len(v) for code, v in by_code.items()}
    assert average["KK"] > average["AKs"] > average["33"]
    assert average["72o"] > average["33"]      # two pair beats an underpair here


def test_potential_separates_draws_from_made_hands():
    board = parse_cards("Kh7h2c")
    draw = hand_potential(parse_cards("Ah5h"), board, HandRange.parse("top 20%"),
                          rng=random.Random(6))
    made = hand_potential(parse_cards("KsQd"), board, HandRange.parse("top 20%"),
                          rng=random.Random(6))
    assert draw.volatility > made.volatility
