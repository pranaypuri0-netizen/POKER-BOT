"""The table configuration: validation, seating, and persistence."""

import json

import pytest

from poker.config import ConfigError, MAX_PLAYERS, MIN_PLAYERS, Seat, TableConfig
from poker.gamestate import position_names


def table(players=6, stack=100.0):
    return TableConfig.default(players=players, stack=stack)


# ------------------------------------------------------------------ building
def test_default_table_is_playable():
    config = table()
    config.validate()
    assert config.player_count == 6
    assert config.hero.name == "HERO"
    assert [seat.stack for seat in config.seats] == [100.0] * 6
    assert config.playing_indices() == list(range(6))


def test_stacks_are_per_player():
    config = table(3)
    config.seats[0].stack = 120
    config.seats[1].stack = 80
    config.seats[2].stack = 12.5
    config.validate()
    assert [s.stack for s in config.seats] == [120, 80, 12.5]


# ---------------------------------------------------------------- validation
@pytest.mark.parametrize("break_it, message", [
    (lambda c: c.seats.clear(), "players"),
    (lambda c: [c.seats.append(Seat(f"X{i}", 100)) for i in range(20)], "players"),
    (lambda c: setattr(c.seats[1], "name", "HERO"), "share a name"),
    (lambda c: setattr(c.seats[1], "name", "  "), "needs a name"),
    (lambda c: setattr(c.seats[1], "stack", -5), "negative"),
    (lambda c: setattr(c, "big_blind", 0), "big blind"),
    (lambda c: setattr(c, "small_blind", -1), "cannot be negative"),
    (lambda c: setattr(c, "small_blind", 99), "bigger than the big blind"),
    (lambda c: setattr(c, "ante", -1), "ante"),
    (lambda c: setattr(c, "trials", 5), "trials"),
    (lambda c: setattr(c, "hero_index", 99), "not one of"),
    (lambda c: setattr(c, "position_mode", "MIDDLE"), "not a position"),
])
def test_validation_catches_impossible_tables(break_it, message):
    config = table()
    break_it(config)
    with pytest.raises(ConfigError, match=message):
        config.validate()


def test_hero_with_no_chips_is_rejected_with_a_reason():
    config = table(3)
    config.hero.stack = 0
    assert "out of chips" in config.problems()
    config.hero.stack = 100
    config.hero.sitting_out = True
    assert "sitting out" in config.problems()


def test_a_table_needs_two_live_players():
    config = table(3)
    config.seats[1].stack = 0
    config.seats[2].sitting_out = True
    problem = config.problems()
    assert "only 1 player" in problem
    assert "P1" in problem          # names the one who is broke


def test_problems_returns_none_when_fine():
    assert table().problems() is None


# ------------------------------------------------------------------- seating
def test_playing_excludes_broke_and_sitting_out():
    config = table(6)
    config.seats[2].stack = 0
    config.seats[4].sitting_out = True
    assert config.playing_indices() == [0, 1, 3, 5]
    assert config.positions() == position_names(4)


def test_rotate_moves_the_blinds_one_seat_each_hand():
    config = table(6)
    seen = []
    for _ in range(6):
        order = config.hand_seat_order()
        seen.append(config.hero_position(order))
        config.advance_button()
    # Six hands at a six-handed table means every position exactly once.
    assert sorted(seen) == sorted(position_names(6))
    assert config.sb_pointer == 0        # and it wraps back round


@pytest.mark.parametrize("players", range(MIN_PLAYERS, MAX_PLAYERS + 1))
def test_a_fixed_position_really_seats_you_there(players):
    config = table(players)
    for label in position_names(players):
        config.position_mode = label
        config.validate()
        order = config.hand_seat_order()
        assert config.hero_position(order) == label
        assert sorted(order) == list(range(players))   # everyone still seated once


def test_position_can_be_overridden_for_one_hand():
    config = table(6)
    order = config.hand_seat_order(hero_position="BTN")
    assert config.hero_position(order) == "BTN"
    # The stored mode is untouched, so the next hand rotates as before.
    assert config.position_mode == "rotate"


def test_position_skips_players_who_are_not_in_the_hand():
    config = table(6)
    config.seats[3].sitting_out = True
    config.position_mode = "BTN"
    order = config.hand_seat_order()
    assert 3 not in order
    assert len(order) == 5
    assert config.hero_position(order) == "BTN"


def test_asking_for_a_position_that_does_not_exist():
    config = table(3)
    with pytest.raises(ConfigError, match="not a position"):
        config.hand_seat_order(hero_position="CO")     # no cutoff three handed


def test_seat_named_is_case_insensitive():
    config = table(3)
    config.seats[1].name = "Ana"
    assert config.seat_named("ana") == 1
    assert config.seat_named("ANA") == 1
    assert config.seat_named("nobody") is None


# --------------------------------------------------------------- persistence
def test_save_and_load_round_trip(tmp_path):
    config = table(4)
    config.seats[1].name = "Ana"
    config.seats[1].stack = 63.25
    config.seats[2].sitting_out = True
    config.small_blind, config.big_blind, config.ante = 1, 3, 0.5
    config.position_mode = "BTN"
    config.seed = 11
    config.trials = 1200
    config.sb_pointer = 2

    path = config.save(tmp_path / "table.json")
    assert json.loads(path.read_text())["seats"][1]["name"] == "Ana"

    loaded = TableConfig.load(path)
    assert loaded.to_dict() == config.to_dict()
    assert loaded.seats[2].sitting_out is True
    assert loaded.seed == 11


def test_load_reports_a_bad_file(tmp_path):
    missing = tmp_path / "nope.json"
    with pytest.raises(ConfigError, match="no settings file"):
        TableConfig.load(missing)

    broken = tmp_path / "broken.json"
    broken.write_text("{not json")
    with pytest.raises(ConfigError, match="not valid JSON"):
        TableConfig.load(broken)

    wrong = tmp_path / "wrong.json"
    wrong.write_text("[1, 2, 3]")
    with pytest.raises(ConfigError, match="settings object"):
        TableConfig.load(wrong)


def test_describe_shows_stacks_positions_and_who_you_are():
    config = table(3)
    config.seats[1].name = "Ana"
    text = config.describe()
    assert "Ana" in text
    assert "0.5/1" in text
    assert "*" in text                       # marks hero
    for label in position_names(3):
        assert label in text


def test_the_table_still_describes_itself_when_hero_is_broke():
    """A busted hero must not break the display -- that is when you look at it."""
    config = table(4)
    config.hero.stack = 0
    assert "out of chips" in config.problems()
    text = config.describe()                    # must not raise
    assert "no chips" in text
    order = config.hand_seat_order()            # nor must this
    assert config.hero_index not in order
    assert config.hero_position(order) == ""


def test_seat_order_needs_two_players():
    config = table(3)
    config.seats[1].stack = 0
    config.seats[2].stack = 0
    with pytest.raises(ConfigError, match="can be dealt in"):
        config.hand_seat_order()
