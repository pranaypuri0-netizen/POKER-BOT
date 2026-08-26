import pytest

from poker.cards import parse_cards
from poker.gamestate import Action, ActionKind, FLOP, GameState, TURN, position_names


def six_max(stacks=None):
    return GameState(stacks or [100] * 6, 0.5, 1.0, hero_seat=1)


def test_position_names():
    assert position_names(2) == ["BTN/SB", "BB"]
    assert position_names(6) == ["SB", "BB", "UTG", "HJ", "CO", "BTN"]
    assert position_names(9)[-1] == "BTN"


def test_blinds_and_first_to_act():
    state = six_max()
    assert state.pot == pytest.approx(1.5)
    assert state.to_act == 2            # UTG acts first preflop
    assert state.to_call(2) == pytest.approx(1.0)


def test_heads_up_order():
    state = GameState([100, 100], 0.5, 1.0, hero_seat=0)
    assert state.to_act == 0            # the button acts first preflop
    state.apply(Action(ActionKind.CALL))
    state.apply(Action(ActionKind.CHECK))
    state.start_street(FLOP, parse_cards("2c7d9h"))
    assert state.to_act == 1            # ... and last postflop


def test_big_blind_gets_the_option():
    state = six_max()
    for _ in range(4):
        state.apply(Action(ActionKind.CALL if state.to_act == 2 else ActionKind.FOLD))
    state.apply(Action(ActionKind.CALL))     # SB completes
    assert state.to_act == 1                 # BB still has the option
    assert state.to_call(1) == 0
    state.apply(Action(ActionKind.CHECK))
    assert state.to_act is None               # street closes on the check


def test_raise_reopens_action():
    state = six_max()
    state.apply(Action(ActionKind.RAISE, 3))
    state.apply(Action(ActionKind.CALL))
    state.apply(Action(ActionKind.RAISE, 12))
    assert state.to_call(2) == pytest.approx(9.0)
    assert state.to_call(3) == pytest.approx(9.0)


def test_min_raise_rules():
    state = six_max()
    state.apply(Action(ActionKind.RAISE, 3))
    options = {o.kind: o for o in state.legal_actions(3)}
    assert options[ActionKind.RAISE].min_amount == pytest.approx(5.0)   # 3 + last raise of 2
    assert not state.is_legal(3, Action(ActionKind.RAISE, 4))


def test_short_all_in_does_not_reopen():
    state = GameState([100, 100, 4, 100, 100, 100], 0.5, 1.0, hero_seat=0)
    state.apply(Action(ActionKind.RAISE, 4))        # UTG jams for 4, an undersized raise
    state.apply(Action(ActionKind.RAISE, 12))       # HJ makes it 12
    state.apply(Action(ActionKind.CALL))            # CO calls
    state.apply(Action(ActionKind.CALL))            # BTN calls
    state.apply(Action(ActionKind.FOLD))            # SB
    state.apply(Action(ActionKind.CALL))            # BB
    assert state.to_act is None


def test_side_pots():
    state = GameState([100, 40, 15], 0.5, 1.0, hero_seat=0)
    state.apply(Action(ActionKind.RAISE, 15))       # short stack jams
    state.apply(Action(ActionKind.RAISE, 40))       # SB makes it 40
    state.apply(Action(ActionKind.CALL))            # BB calls all-in for 40
    pots = state.side_pots()
    assert pots[0]["amount"] == pytest.approx(45.0)
    assert set(pots[0]["eligible"]) == {0, 1, 2}
    assert pots[1]["amount"] == pytest.approx(50.0)
    assert set(pots[1]["eligible"]) == {0, 1}


def test_illegal_actions_are_rejected():
    state = six_max()
    with pytest.raises(ValueError):
        state.apply(Action(ActionKind.CHECK))        # UTG owes a big blind
    with pytest.raises(ValueError):
        state.apply(Action(ActionKind.RAISE, 500))   # more than the stack


def test_pot_and_spr_track_through_streets():
    state = six_max()
    state.apply(Action(ActionKind.RAISE, 3))
    for _ in range(3):
        state.apply(Action(ActionKind.FOLD))
    state.apply(Action(ActionKind.FOLD))
    state.apply(Action(ActionKind.CALL))
    assert state.pot == pytest.approx(6.5)
    state.start_street(FLOP, parse_cards("2c7d9h"))
    assert state.spr(1) == pytest.approx(97.0 / 6.5)
    with pytest.raises(ValueError):
        state.start_street(TURN, parse_cards("2h3h"))   # wrong number of cards


def test_dead_blinds_do_not_become_separate_side_pots():
    """Folded blinds contribute to the main pot, not to a string of tiny ones."""
    state = six_max()
    state.apply(Action(ActionKind.RAISE, 10))     # UTG
    state.apply(Action(ActionKind.CALL))          # HJ
    for _ in range(4):
        state.apply(Action(ActionKind.FOLD))      # CO, BTN, SB, BB
    pots = state.side_pots()
    assert len(pots) == 1
    assert pots[0]["amount"] == pytest.approx(21.5)
    assert pots[0]["eligible"] == [2, 3]


def test_chip_amounts_are_not_truncated():
    from poker.cards import chips

    assert chips(10.5) == "10.5"
    assert chips(10.0) == "10"
    assert chips(2.25) == "2.25"
    assert chips(100) == "100"
