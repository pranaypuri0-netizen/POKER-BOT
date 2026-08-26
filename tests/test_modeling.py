import random

import pytest

from poker.cards import parse_cards
from poker.equity import clear_caches
from poker.gamestate import Action, ActionKind, FLOP, GameState, TURN
from poker.modeling import infer_range, replay
from poker.opponent import OpponentBook, PlayerModel, assign_preflop_range
from poker.ranges import HandRange


@pytest.fixture(autouse=True)
def _clean():
    clear_caches()
    yield
    clear_caches()


def open_and_defend():
    state = GameState([100] * 6, 0.5, 1.0, hero_seat=1)
    state.hero.hole = parse_cards("AhKh")
    state.apply(Action(ActionKind.RAISE, 3))       # UTG opens
    for _ in range(3):
        state.apply(Action(ActionKind.FOLD))
    state.apply(Action(ActionKind.FOLD))
    state.apply(Action(ActionKind.CALL))           # hero defends
    return state


def test_replay_reconstructs_pot_and_price():
    state = open_and_defend()
    state.start_street(FLOP, parse_cards("Kh7d2c"))
    state.apply(Action(ActionKind.CHECK))
    state.apply(Action(ActionKind.BET, 4))
    contexts = [c for c in replay(state) if c.street == FLOP]
    bet = contexts[-1]
    assert bet.pot_before == pytest.approx(6.5)
    assert bet.bet_size == pytest.approx(4.0)
    assert bet.pot_odds == pytest.approx(4 / (6.5 + 8))


def test_preflop_range_reflects_position_and_action():
    state = open_and_defend()
    utg = assign_preflop_range(state, 2)
    assert 8 < utg.percent() < 20
    assert "AA" in utg.codes() and "72o" not in utg.codes()


def test_reads_widen_and_tighten_the_range():
    state = open_and_defend()
    book = OpponentBook()
    loose = PlayerModel("loose", hands=80, voluntarily_in=44, preflop_raises=30)
    tight = PlayerModel("tight", hands=80, voluntarily_in=9, preflop_raises=7)
    baseline = assign_preflop_range(state, 2).percent()
    assert assign_preflop_range(state, 2, loose).percent() > baseline
    assert assign_preflop_range(state, 2, tight).percent() < baseline
    del book


def test_range_narrows_street_by_street():
    state = open_and_defend()
    hero_range = HandRange.parse("top 25%")
    rng = random.Random(4)
    dead = parse_cards("Kh7d2c")
    before = assign_preflop_range(state, 2).percent()

    state.start_street(FLOP, parse_cards("Kh7d2c"))
    state.apply(Action(ActionKind.CHECK))
    state.apply(Action(ActionKind.BET, 4))
    state.apply(Action(ActionKind.CALL))
    after_flop = infer_range(state, 2, hero_range, dead=dead, rng=rng).percent()

    state.start_street(TURN, parse_cards("9s"))
    state.apply(Action(ActionKind.CHECK))
    state.apply(Action(ActionKind.BET, 10))
    state.apply(Action(ActionKind.CALL))
    after_turn = infer_range(state, 2, hero_range,
                             dead=parse_cards("Kh7d2c9s"), rng=rng).percent()

    assert after_flop < before
    assert after_turn < after_flop


def test_barrelling_range_keeps_the_top_of_the_range():
    state = open_and_defend()
    state.start_street(FLOP, parse_cards("Kh7d2c"))
    state.apply(Action(ActionKind.CHECK))
    state.apply(Action(ActionKind.BET, 4))
    state.apply(Action(ActionKind.CALL))
    inferred = infer_range(state, 2, HandRange.parse("top 25%"),
                           dead=parse_cards("Kh7d2c"), rng=random.Random(5))
    codes = inferred.codes()
    assert "AA" in codes or "KK" in codes
    assert "32o" not in codes


def test_a_fold_empties_the_range():
    state = open_and_defend()
    state.start_street(FLOP, parse_cards("Kh7d2c"))
    state.apply(Action(ActionKind.BET, 4))         # hero bets
    state.apply(Action(ActionKind.FOLD))           # villain folds
    inferred = infer_range(state, 2, HandRange.parse("top 25%"),
                           dead=parse_cards("Kh7d2c"), rng=random.Random(6))
    assert len(inferred) == 0


def test_opponent_stats_accumulate():
    state = open_and_defend()
    book = OpponentBook()
    book.observe_hand(state)
    model = book.get("P2")
    assert model.hands == 1
    assert model.preflop_raises == 1
    assert model.voluntarily_in == 1
    assert book.get("P3").preflop_raises == 0


def test_stats_are_counted_once_per_hand():
    """A player who calls twice in one hand is voluntarily in once."""
    state = GameState([100] * 6, 0.5, 1.0, hero_seat=0)
    state.apply(Action(ActionKind.RAISE, 3))      # UTG opens
    state.apply(Action(ActionKind.CALL))          # HJ calls
    state.apply(Action(ActionKind.RAISE, 12))     # CO three-bets
    state.apply(Action(ActionKind.FOLD))          # BTN
    state.apply(Action(ActionKind.FOLD))          # SB (hero)
    state.apply(Action(ActionKind.FOLD))          # BB
    state.apply(Action(ActionKind.CALL))          # UTG calls the three-bet
    state.apply(Action(ActionKind.CALL))          # HJ calls too

    book = OpponentBook()
    book.observe_hand(state)
    for name in ("P1", "P2", "P3", "P4", "P5"):
        model = book.get(name)
        assert model.hands == 1
        assert 0 <= model.voluntarily_in <= 1
        assert 0 <= model.preflop_raises <= 1
        assert model.vpip is None or 0.0 <= model.vpip <= 1.0
    assert book.get("P2").voluntarily_in == 1     # UTG raised then called: still one
    assert book.get("P2").preflop_raises == 1
    assert book.get("P4").three_bets == 1         # CO three-bet
    assert book.get("P3").three_bet_chances == 1  # HJ faced the three-bet


def test_stats_stay_in_range_over_many_hands():
    book = OpponentBook()
    for _ in range(20):
        state = GameState([100] * 6, 0.5, 1.0, hero_seat=0)
        state.apply(Action(ActionKind.RAISE, 3))
        state.apply(Action(ActionKind.CALL))
        state.apply(Action(ActionKind.RAISE, 12))
        for _ in range(3):
            state.apply(Action(ActionKind.FOLD))
        state.apply(Action(ActionKind.CALL))
        state.apply(Action(ActionKind.CALL))
        book.observe_hand(state)
    for name in book.models:
        model = book.get(name)
        assert 0.0 <= (model.vpip or 0.0) <= 1.0
        assert 0.0 <= (model.pfr or 0.0) <= 1.0
