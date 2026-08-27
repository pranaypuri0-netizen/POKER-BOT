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
    (lambda c: setattr(c, "position_mode", "MIDDLE"), "not a position mode"),
    (lambda c: setattr(c, "position_mode", "BTN"), "not a position mode"),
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


def hands(config, count):
    """Deal ``count`` hands, returning the position hero was in for each."""
    seen = []
    for _ in range(count):
        order = config.hand_seat_order()
        seen.append(config.hero_position(order))
        config.note_button(order)
        if config.position_mode == "rotate":
            config.advance_button()
    return seen


@pytest.mark.parametrize("players", range(MIN_PLAYERS, MAX_PLAYERS + 1))
def test_rotate_moves_the_blinds_one_seat_each_hand(players):
    config = table(players)
    seen = hands(config, players)
    # A full orbit means every position exactly once, in seating order.
    assert sorted(seen) == sorted(position_names(players))
    assert hands(config, players) == seen        # and it wraps back round


@pytest.mark.parametrize("players", range(MIN_PLAYERS, MAX_PLAYERS + 1))
def test_naming_a_position_starts_you_there_and_keeps_rotating(players):
    """The whole point: saying where you sit is not asking to be pinned there."""
    labels = position_names(players)
    for start in labels:
        config = table(players)
        config.seat_hero_at(start)
        seen = hands(config, players)
        assert seen[0] == start
        assert sorted(seen) == sorted(labels)    # every seat, exactly once


@pytest.mark.parametrize("players", range(MIN_PLAYERS, MAX_PLAYERS + 1))
def test_a_fixed_position_really_seats_you_there(players):
    config = table(players)
    config.position_mode = "fixed"
    for label in position_names(players):
        config.fixed_position = label
        config.validate()
        order = config.hand_seat_order()
        assert config.hero_position(order) == label
        assert sorted(order) == list(range(players))   # everyone still seated once
        assert hands(config, 3) == [label] * 3         # and stays there


def test_fixed_needs_a_position_that_exists():
    config = table(6)
    config.position_mode = "fixed"
    config.fixed_position = "MIDDLE"
    with pytest.raises(ConfigError, match="not a position"):
        config.validate()


def test_position_can_be_overridden_for_one_hand():
    config = table(6)
    order = config.hand_seat_order(hero_position="BTN")
    assert config.hero_position(order) == "BTN"
    # The stored mode is untouched, so the next hand rotates as before.
    assert config.position_mode == "rotate"
    config.note_button(order)
    config.advance_button()
    assert config.hero_position(config.hand_seat_order()) == "CO"


def test_position_skips_players_who_are_not_in_the_hand():
    config = table(6)
    config.seats[3].sitting_out = True
    config.position_mode = "fixed"
    config.fixed_position = "BTN"
    order = config.hand_seat_order()
    assert 3 not in order
    assert len(order) == 5
    assert config.hero_position(order) == "BTN"


def test_the_button_stays_with_its_player_when_the_table_changes():
    """Someone getting up must not teleport the button to a random seat."""
    config = table(6)
    config.seat_hero_at("UTG")
    config.note_button(config.hand_seat_order())
    dealer = config.seats[config.button_index].name

    config.seats[4].sitting_out = True           # P4 gets up between hands
    assert config.seats[config.button_index].name == dealer

    config.advance_button()
    order = config.hand_seat_order()
    assert 4 not in order                        # dealt out ...
    assert config.hero_position(order) == "SB"   # ... and the button moved one

    config.seats[4].sitting_out = False          # P4 comes back
    config.advance_button()
    assert config.seats[config.button_index].name == "HERO"


def test_the_button_steps_over_a_seat_with_no_chips():
    config = table(4)
    config.seat_hero_at("BTN")                   # hero deals, P1 is the blind
    config.note_button(config.hand_seat_order())     # that hand gets dealt
    config.seats[1].stack = 0                        # and P1 busts on it
    config.advance_button()
    assert config.seats[config.button_index].name == "P2"


def test_saying_where_you_sit_survives_the_hand_it_was_said_during():
    """Naming a position answers for the next hand, so nothing may move first."""
    config = table(6)
    config.note_button(config.hand_seat_order())     # a hand is under way
    config.seat_hero_at("SB")                        # "I am the blind next hand"
    config.advance_button()                          # the hand finishes
    assert config.hero_position(config.hand_seat_order()) == "SB"
    # and from there the button carries on as normal
    assert hands(config, 3) == ["SB", "BTN", "CO"]


def test_rotation_resumes_from_wherever_a_named_position_left_it():
    config = table(6)
    order = config.hand_seat_order(hero_position="SB")
    config.note_button(order)
    config.advance_button()
    assert config.hero_position(config.hand_seat_order()) == "BTN"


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
    config.position_mode = "fixed"
    config.fixed_position = "BTN"
    config.seed = 11
    config.trials = 1200
    config.button_index = 2

    path = config.save(tmp_path / "table.json")
    assert json.loads(path.read_text())["seats"][1]["name"] == "Ana"

    loaded = TableConfig.load(path)
    assert loaded.to_dict() == config.to_dict()
    assert loaded.seats[2].sitting_out is True
    assert loaded.seed == 11


def test_an_older_settings_file_still_loads(tmp_path):
    """Files written before position was split in two must not be stranded."""
    path = tmp_path / "old.json"
    path.write_text(json.dumps({
        "seats": [{"name": n, "stack": 100} for n in ("HERO", "Ana", "Bo", "Cy")],
        "hero_index": 0, "position_mode": "BTN", "sb_pointer": 1,
    }))
    loaded = TableConfig.load(path)
    # A bare label used to mean "keep me there", which is 'fixed' now.
    assert loaded.position_mode == "fixed"
    assert loaded.fixed_position == "BTN"
    loaded.validate()

    rotating = tmp_path / "rot.json"
    rotating.write_text(json.dumps({
        "seats": [{"name": n, "stack": 100} for n in ("HERO", "Ana", "Bo", "Cy")],
        "hero_index": 0, "position_mode": "rotate", "sb_pointer": 1,
    }))
    resumed = TableConfig.load(rotating)
    # sb_pointer 1 meant "Ana posts the small blind", which puts the button
    # on the seat behind her -- hero.  The same hand gets dealt as before.
    assert resumed.seats[resumed.button_index].name == "HERO"
    assert resumed.hero_position(resumed.hand_seat_order()) == "BTN"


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
