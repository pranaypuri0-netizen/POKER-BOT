"""Does the bot actually play poker?

These are behavioural tests: each one sets up a spot whose correct answer is
not controversial, and checks the bot lands on it.
"""

import random

import pytest

from poker.cards import parse_cards
from poker.equity import clear_caches
from poker.gamestate import Action, ActionKind, FLOP, GameState, RIVER, TURN
from poker.strategy.by_the_book import ByTheBookStrategy


@pytest.fixture(autouse=True)
def _clean():
    clear_caches()
    yield
    clear_caches()


def bot(seed=11, trials=1500):
    return ByTheBookStrategy(rng=random.Random(seed), trials=trials)


def table(hole, hero_seat=1, stacks=None, players=6):
    state = GameState(stacks or [100] * players, 0.5, 1.0, hero_seat=hero_seat)
    state.hero.hole = parse_cards(hole)
    return state


def fold_to(state, seat):
    """Fold everyone up to ``seat``."""
    while state.to_act is not None and state.to_act != seat:
        state.apply(Action(ActionKind.FOLD))
    return state


# --------------------------------------------------------------------- preflop
def test_opens_premiums_and_folds_trash_from_early_position():
    strong = fold_to(table("AsAd", hero_seat=2), 2)
    assert bot().decide(strong).action.kind in (ActionKind.BET, ActionKind.RAISE)

    weak = fold_to(table("7c2d", hero_seat=2), 2)
    assert bot().decide(weak).action.kind == ActionKind.FOLD


def test_button_opens_much_wider_than_under_the_gun():
    # K9o is a fold under the gun and a routine steal on the button.
    early = fold_to(table("Kd9c", hero_seat=2), 2)
    late = fold_to(table("Kd9c", hero_seat=5), 5)
    assert bot().decide(early).action.kind == ActionKind.FOLD
    assert bot().decide(late).action.kind in (ActionKind.BET, ActionKind.RAISE)


def test_three_bets_aces_and_folds_junk_to_an_open():
    state = table("AsAd", hero_seat=5)
    fold_to(state, 2)
    state.apply(Action(ActionKind.RAISE, 2.5))
    fold_to(state, 5)
    decision = bot().decide(state)
    assert decision.action.kind == ActionKind.RAISE
    assert decision.action.amount > 2.5 * 2      # a real three-bet, not a min-raise

    junk = table("8c3d", hero_seat=5)
    fold_to(junk, 2)
    junk.apply(Action(ActionKind.RAISE, 2.5))
    fold_to(junk, 5)
    assert bot().decide(junk).action.kind == ActionKind.FOLD


def test_folds_a_marginal_hand_to_a_four_bet():
    state = table("AhJh", hero_seat=4)
    fold_to(state, 2)
    state.apply(Action(ActionKind.RAISE, 2.5))     # UTG opens
    state.apply(Action(ActionKind.FOLD))           # HJ
    state.apply(Action(ActionKind.RAISE, 9))       # hero would 3-bet; drive it manually
    state.apply(Action(ActionKind.FOLD))           # BTN
    state.apply(Action(ActionKind.FOLD))           # SB
    state.apply(Action(ActionKind.FOLD))           # BB
    state.apply(Action(ActionKind.RAISE, 24))      # UTG four-bets
    decision = bot().decide(state)
    assert decision.action.kind == ActionKind.FOLD


def test_short_stack_jams_rather_than_making_a_small_raise():
    state = fold_to(table("AhKd", hero_seat=5, stacks=[100, 100, 100, 100, 100, 10]), 5)
    decision = bot().decide(state)
    assert decision.action.kind in (ActionKind.BET, ActionKind.RAISE)
    assert decision.action.amount == pytest.approx(10.0)      # the whole stack


# -------------------------------------------------------------------- postflop
def single_raised_pot(hole, board, hero_seat=1):
    """UTG opens, hero defends the big blind, flop comes."""
    state = table(hole, hero_seat=hero_seat)
    state.apply(Action(ActionKind.RAISE, 3))
    for _ in range(3):
        state.apply(Action(ActionKind.FOLD))
    state.apply(Action(ActionKind.FOLD))
    state.apply(Action(ActionKind.CALL))
    state.start_street(FLOP, parse_cards(board))
    return state


def test_folds_air_facing_a_continuation_bet():
    state = single_raised_pot("7h6c", "AdKc2s")
    state.apply(Action(ActionKind.CHECK))
    state.apply(Action(ActionKind.BET, 4))
    assert bot().decide(state).action.kind == ActionKind.FOLD


def test_continues_with_a_strong_draw_getting_a_price():
    state = single_raised_pot("9h8h", "AhKh2s")
    state.apply(Action(ActionKind.CHECK))
    state.apply(Action(ActionKind.BET, 3))
    decision = bot().decide(state)
    assert decision.action.kind != ActionKind.FOLD


def test_value_bets_a_monster_rather_than_checking_it():
    state = single_raised_pot("7s7d", "7h9hTc")
    state.apply(Action(ActionKind.BET, 4))
    state.apply(Action(ActionKind.CALL))
    state.start_street(TURN, parse_cards("2c"))
    decision = bot().decide(state)
    assert decision.action.kind in (ActionKind.BET, ActionKind.RAISE)


def test_does_not_overbet_the_stack_with_a_marginal_hand():
    # Top pair with a weak kicker, first to act on the flop: whatever the bot
    # does, blowing the stack in is not it.
    state = single_raised_pot("Kd8c", "Kh7c2s")
    decision = bot().decide(state)
    if decision.action.kind == ActionKind.BET:
        assert decision.action.amount < state.pot * 1.5


def river_bluff_catch(hole, river_bet):
    """Hero defends the blind, the pot checks down to the river, villain bets."""
    state = single_raised_pot(hole, "Qd7c2s")
    state.apply(Action(ActionKind.CHECK))
    state.apply(Action(ActionKind.BET, 4))
    state.apply(Action(ActionKind.CALL))
    state.start_street(TURN, parse_cards("3h"))
    state.apply(Action(ActionKind.CHECK))
    state.apply(Action(ActionKind.CHECK))
    state.start_street(RIVER, parse_cards("9d"))
    state.apply(Action(ActionKind.CHECK))
    state.apply(Action(ActionKind.BET, river_bet))
    return state


def test_calls_a_river_bet_when_the_price_is_right():
    # Top pair against a pot-sized river bet: the price beats the equity.
    assert bot().decide(river_bluff_catch("QhJd", 14)).action.kind == ActionKind.CALL


def test_never_folds_top_pair_to_a_tiny_river_bet():
    # Laying 5-to-1 against a range that checked the turn: folding is the one
    # thing that cannot be right, whether the bot calls or raises for value.
    decision = bot().decide(river_bluff_catch("QhJd", 5))
    assert decision.action.kind != ActionKind.FOLD


def test_folds_a_busted_draw_to_a_big_river_bet():
    decision = bot().decide(river_bluff_catch("Th8h", 14))
    assert decision.action.kind == ActionKind.FOLD


def test_never_recommends_an_illegal_action():
    rng = random.Random(99)
    engine = bot(seed=3, trials=600)
    for _ in range(40):
        state = table("AhKh", hero_seat=rng.randrange(6))
        while state.to_act is not None and not state.players[state.to_act].is_hero:
            options = state.legal_actions(state.to_act)
            option = rng.choice(options)
            amount = option.min_amount
            if option.kind in (ActionKind.BET, ActionKind.RAISE):
                amount = option.min_amount + (option.max_amount - option.min_amount) * 0.2
            state.apply(Action(option.kind, amount), state.to_act)
        if state.to_act is None:
            continue
        decision = engine.decide(state)
        assert state.is_legal(state.hero_seat, decision.action), decision.label


def test_decision_report_explains_itself():
    state = single_raised_pot("AhKh", "Kd7c2s")
    state.apply(Action(ActionKind.CHECK))
    state.apply(Action(ActionKind.BET, 4))
    decision = bot().decide(state)
    report = decision.report()
    assert "equity" in report
    assert decision.reasoning
    assert decision.candidates


# ------------------------------------------------------- the response model
def cbet_spot(hole):
    """Hero opens the button, the big blind calls and checks a dry K-high flop."""
    state = table(hole, hero_seat=5)
    fold_to(state, 5)
    state.apply(Action(ActionKind.RAISE, 2.5))
    state.apply(Action(ActionKind.FOLD))
    state.apply(Action(ActionKind.CALL))
    state.start_street(FLOP, parse_cards("Kd8c3h"))
    state.apply(Action(ActionKind.CHECK))
    return state


def bet_candidates(decision):
    """Candidate bets keyed by the chips invested, smallest first."""
    bets = [c for c in decision.candidates
            if c.action.kind in (ActionKind.BET, ActionKind.RAISE)]
    return sorted(bets, key=lambda c: c.action.amount)


def test_bigger_bets_get_more_folds_and_worse_calls():
    """The heart of the response model, in one assertion.

    A bigger bet has to fold out more of the range (minimum defence frequency),
    and what is left calling has to be stronger -- so hero's equity against the
    callers must fall as the size goes up.  If this ever inverts, the engine
    will start inventing overbets that get called by worse.
    """
    decision = bot(seed=7).decide(cbet_spot("KsQd"))
    bets = bet_candidates(decision)
    assert len(bets) >= 3
    folds = [c.detail["fold_equity"] for c in bets]
    called = [c.detail["equity_when_called"] for c in bets]
    assert folds == sorted(folds), folds
    assert called[-1] < called[0], called
    # A small bet folds out only a small slice of the range.
    assert 0.0 < bets[0].detail["fold_equity"] < 0.5


def test_sizes_top_pair_small_on_a_dry_board():
    # Nothing worse calls an overbet on K83 rainbow, so the value bet is small.
    decision = bot(seed=7).decide(cbet_spot("KsQd"))
    assert decision.action.kind == ActionKind.BET
    assert decision.action.amount < cbet_spot("KsQd").pot


def test_bluffs_are_mixed_not_automatic():
    """With air the bot should sometimes bet and sometimes give up."""
    labels = {bot(seed=seed).decide(cbet_spot("Qc4c")).action.kind for seed in range(12)}
    assert len(labels) > 1, "a balanced range does not do the same thing every time"


def test_rejected_bluffs_are_reported_with_a_reason():
    decision = bot(seed=3).decide(cbet_spot("Qc4c"))
    rejected = [c for c in decision.candidates if not c.viable]
    for candidate in rejected:
        assert candidate.note


def test_refuses_to_advise_out_of_turn():
    state = table("AhKh", hero_seat=1)
    assert state.to_act == 2                       # UTG, not hero
    with pytest.raises(ValueError, match="turn"):
        bot().decide(state)


def test_refuses_without_hole_cards():
    state = fold_to(table("AhKh", hero_seat=2), 2)
    state.hero.hole = []
    with pytest.raises(ValueError, match="hole cards"):
        bot().decide(state)


# ------------------------------------------------------------- play styles
def test_style_profile_is_a_real_extension_point():
    """The dials have to actually move the play, or the seam is decoration.

    Aggressive and conservative styles are meant to be built by moving these
    numbers rather than by writing a second bot, so this checks that a profile
    change alone is enough to change what the bot does.
    """
    from poker.strategy.base import BY_THE_BOOK, StyleProfile, get_style, register_style
    from dataclasses import replace

    timid = register_style(replace(
        BY_THE_BOOK, name="test-timid", description="folds far too much",
        value_threshold=0.90, bluff_quality_floor=1.0, bet_size=0.5,
        call_margin=0.30, implied_odds_trust=0.0))
    assert get_style("test-timid") is timid

    state = cbet_spot("KsQd")
    book_line = ByTheBookStrategy(BY_THE_BOOK, rng=random.Random(7)).decide(state)
    timid_line = ByTheBookStrategy(timid, rng=random.Random(7)).decide(cbet_spot("KsQd"))
    assert book_line.action.kind == ActionKind.BET
    # A style that demands 90% equity to value bet and never bluffs must not bet.
    assert timid_line.action.kind == ActionKind.CHECK


def test_unknown_style_is_rejected_with_the_available_ones():
    from poker.strategy.base import get_style

    with pytest.raises(KeyError, match="by-the-book"):
        get_style("no-such-style")
