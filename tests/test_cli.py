"""The text interface: arguments, the settings editor, and a hand end to end."""

import builtins
import copy

import pytest

from poker import cli
from poker.config import ConfigError, TableConfig


class Script:
    """Feeds typed lines to the interface and records what it printed."""

    def __init__(self, lines):
        self.lines = list(lines)
        self.output = []

    def input(self, text=""):
        self.output.append(text)
        if not self.lines:
            raise EOFError
        line = self.lines.pop(0)
        self.output.append(line)
        return line

    @property
    def text(self):
        return "\n".join(self.output)


def drive(monkeypatch, capsys, lines):
    """Point input() at a scripted list of answers."""
    driver = Script(lines)
    monkeypatch.setattr(builtins, "input", driver.input)
    return driver


# ------------------------------------------------------------------ arguments
def parse(argv):
    return cli.config_from_args(cli.build_parser().parse_args(argv))


def test_defaults_match_a_normal_six_max_game():
    config = parse(["--no-setup"])
    config.validate()
    assert config.player_count == 6
    assert (config.small_blind, config.big_blind) == (0.5, 1.0)
    assert all(seat.stack == 100 for seat in config.seats)


def test_players_and_stack_flags():
    config = parse(["--players", "9", "--stack", "250"])
    assert config.player_count == 9
    assert all(seat.stack == 250 for seat in config.seats)


def test_per_player_stacks_and_names():
    config = parse(["--stacks", "120,80,55", "--names", "me,Ana,Bo"])
    config.validate()
    assert [s.name for s in config.seats] == ["me", "Ana", "Bo"]
    assert [s.stack for s in config.seats] == [120, 80, 55]
    assert config.hero.name == "me"          # you are always listed first


def test_big_blind_sets_the_small_blind_unless_given():
    assert parse(["--bb", "2"]).small_blind == 1.0
    assert parse(["--bb", "3", "--sb", "1"]).small_blind == 1.0


def test_zero_small_blind_is_respected():
    # 0 is a real setting, not "unset" -- some home games have no small blind.
    assert parse(["--bb", "2", "--sb", "0"]).small_blind == 0.0


def test_position_flag_seats_you_without_pinning_you():
    named = parse(["--position", "btn"])
    assert named.position_mode == "rotate"        # naming a seat is not a cage
    assert named.hero_position(named.hand_seat_order()) == "BTN"
    named.note_button(named.hand_seat_order())
    named.advance_button()
    assert named.hero_position(named.hand_seat_order()) == "CO"

    assert parse(["--position", "rotate"]).position_mode == "rotate"
    assert parse(["--position", "ask"]).position_mode == "ask"


def test_position_flag_can_still_pin_you_when_you_ask_it_to():
    for spelling in ("fixed:BTN", "fixed btn"):
        pinned = parse(["--position", spelling])
        assert pinned.position_mode == "fixed"
        assert pinned.fixed_position == "BTN"
        pinned.advance_button()
        assert pinned.hero_position(pinned.hand_seat_order()) == "BTN"


def test_position_flag_rejects_nonsense():
    with pytest.raises(ConfigError, match="neither a position nor a mode"):
        parse(["--position", "middle"])
    with pytest.raises(ConfigError, match="which position"):
        parse(["--position", "fixed"])


def test_mismatched_lists_are_rejected_clearly():
    with pytest.raises(ConfigError, match="4 stacks for 6 players"):
        parse(["--stacks", "1,2,3,4", "--players", "6"])
    with pytest.raises(ConfigError, match="2 names for 6 players"):
        parse(["--names", "a,b", "--players", "6"])
    with pytest.raises(ConfigError, match="2 to 10 players"):
        parse(["--players", "40"])


def test_unknown_style_is_reported(monkeypatch, capsys):
    drive(monkeypatch, capsys, [])
    assert cli.main(["--no-setup", "--style", "telepathic"]) == 2
    assert "unknown style" in capsys.readouterr().err


def test_config_file_round_trip(tmp_path):
    saved = TableConfig.default(4, 55.0)
    saved.seats[1].name = "Ana"
    path = saved.save(tmp_path / "t.json")
    loaded = parse(["--config", str(path)])
    assert loaded.seats[1].name == "Ana"
    assert loaded.player_count == 4
    # Flags still layer on top of a loaded file.
    both = parse(["--config", str(path), "--bb", "5"])
    assert both.big_blind == 5 and both.player_count == 4


# ------------------------------------------------------------- card checking
def test_cards_already_in_play_are_refused(monkeypatch, capsys):
    driver = drive(monkeypatch, capsys, ["AhKh", "2c3d"])
    cards = cli.ask_cards("cards: ", 2, forbidden={cli.parse_cards("Ah")[0]})
    assert cards == cli.parse_cards("2c3d")
    assert "already in play" in driver.text + capsys.readouterr().out


def test_bad_card_input_is_re_asked(monkeypatch, capsys):
    drive(monkeypatch, capsys, ["10h", "AhKh"])
    assert cli.ask_cards("cards: ", 2) == cli.parse_cards("AhKh")
    assert "dangling character" in capsys.readouterr().out    # 10h, not Th


def test_numbers_are_validated(monkeypatch, capsys):
    drive(monkeypatch, capsys, ["abc", "-4", "77"])
    assert cli.ask_number("how much", 10, minimum=0) == 77
    out = capsys.readouterr().out
    assert "not a number" in out and "cannot be less than" in out


# ------------------------------------------------------------ settings editor
def editor():
    session = cli.Session(TableConfig.default(4, 100.0))
    session.config.seats[1].name = "Ana"
    return session, cli.SettingsEditor(session)


def change(command):
    """Apply one settings command and return the resulting config."""
    session, edit = editor()
    draft = copy.deepcopy(session.config)
    edit.apply(draft, command)
    draft.validate()
    return draft


def test_settings_can_change_every_part_of_the_table():
    assert change("stack Ana 82.5").seats[1].stack == 82.5
    assert all(s.stack == 40 for s in change("stacks 40").seats)
    assert change("bb 4").big_blind == 4
    assert change("sb 0.25").small_blind == 0.25
    assert change("ante 0.25").ante == 0.25
    assert change("name Ana Beth").seats[1].name == "Beth"
    assert change("me Ana").hero.name == "Ana"
    seated = change("position BTN")
    assert seated.position_mode == "rotate"
    assert seated.hero_position(seated.hand_seat_order()) == "BTN"
    assert change("position ask").position_mode == "ask"
    assert change("position fixed CO").fixed_position == "CO"
    assert change("trials 900").trials == 900
    assert change("seed 7").seed == 7
    assert change("seed off").seed is None


def test_settings_can_seat_and_remove_players():
    added = change("add Sam 60")
    assert added.player_count == 5 and added.seats[-1].name == "Sam"
    assert added.seats[-1].stack == 60

    removed = change("remove Ana")
    assert removed.player_count == 3
    assert "Ana" not in [s.name for s in removed.seats]
    assert removed.hero.name == "HERO"      # hero index followed the removal


def test_removing_someone_before_hero_keeps_hero_pointing_at_hero():
    session, edit = editor()
    session.config.hero_index = 2           # hero is the third seat
    draft = copy.deepcopy(session.config)
    hero_name = draft.hero.name
    edit.apply(draft, "remove Ana")         # Ana sits at index 1, before hero
    draft.validate()
    assert draft.hero.name == hero_name


def test_settings_can_sit_players_out_and_back_in():
    assert change("sitout Ana").seats[1].sitting_out is True
    session, edit = editor()
    draft = copy.deepcopy(session.config)
    edit.apply(draft, "sitout Ana")
    edit.apply(draft, "sitin Ana")
    assert draft.seats[1].sitting_out is False


@pytest.mark.parametrize("command, message", [
    ("stack Nobody 50", "no player called"),
    ("stack Ana lots", "not a number"),
    ("stack Ana", "usage"),
    ("bb", "usage"),
    ("style telepathic", "unknown style"),
    ("remove HERO", "cannot remove yourself"),
    ("load /nonexistent/table.json", "no settings file"),
])
def test_settings_refuses_nonsense_with_an_explanation(command, message):
    session, edit = editor()
    draft = copy.deepcopy(session.config)
    with pytest.raises(ConfigError, match=message):
        edit.apply(draft, command)


def test_unknown_settings_command_returns_none():
    session, edit = editor()
    assert edit.apply(copy.deepcopy(session.config), "teleport me") is None


def test_illegal_edits_are_rejected_before_they_are_adopted(monkeypatch, capsys):
    session, edit = editor()
    before = copy.deepcopy(session.config)
    drive(monkeypatch, capsys, ["sb 999", "done"])
    edit.run(mid_hand=False)
    assert "would not be a legal table" in capsys.readouterr().out
    assert session.config.to_dict() == before.to_dict()


def test_settings_save_and_load(tmp_path, monkeypatch, capsys):
    session, edit = editor()
    path = tmp_path / "saved.json"
    drive(monkeypatch, capsys, [f"save {path}", "done"])
    edit.run(mid_hand=False)
    assert path.exists()
    assert TableConfig.load(path).seats[1].name == "Ana"


# --------------------------------------------------------------- a whole hand
HERO_WINS_THE_BLINDS = [
    "AsAd",              # your cards
    "f", "f", "f",       # UTG, HJ, CO fold to you on the button
    "",                  # take the bot's recommendation (an open raise)
    "f", "f",            # both blinds fold
    "n",                 # no more hands
]


def test_a_hand_plays_through_and_the_stacks_move(monkeypatch, capsys):
    drive(monkeypatch, capsys, HERO_WINS_THE_BLINDS)
    assert cli.main(["--no-setup", "--position", "BTN", "--trials", "300"]) == 0
    out = capsys.readouterr().out
    assert "you are HERO in the BTN" in out
    assert "ACTION:" in out
    assert "HERO takes" in out
    # Hero collects the blinds: 100 + 0.5 + 1 = 101.5
    assert "HERO 101.50" in out


def test_undo_takes_back_the_last_action(monkeypatch, capsys):
    lines = [
        "AsAd",
        "f", "f",
        "r 8",        # CO raises -- but you mistyped it
        "undo",       # take it back
        "f",          # CO actually folded
        "",           # your recommendation
        "f", "f",
        "n",
    ]
    drive(monkeypatch, capsys, lines)
    assert cli.main(["--no-setup", "--position", "BTN", "--trials", "300"]) == 0
    out = capsys.readouterr().out
    assert "undone." in out
    assert "HERO 101.50" in out          # same result as if it never happened


def test_undo_at_the_start_of_a_hand_says_so(monkeypatch, capsys):
    drive(monkeypatch, capsys, ["AsAd", "undo", "f", "f", "f", "", "f", "f", "n"])
    assert cli.main(["--no-setup", "--position", "BTN", "--trials", "300"]) == 0
    assert "nothing to undo" in capsys.readouterr().out


def test_hero_can_overrule_the_recommendation(monkeypatch, capsys):
    # UTG, HJ, CO fold; you fold the button too; the small blind gives it up.
    drive(monkeypatch, capsys, ["AsAd", "f", "f", "f", "f", "f", "n"])
    assert cli.main(["--no-setup", "--position", "BTN", "--trials", "300"]) == 0
    out = capsys.readouterr().out
    assert "HERO: fold" in out
    assert "HERO 100.00" in out          # folded the button, lost nothing


def test_a_busted_hero_is_offered_a_rebuy(monkeypatch, capsys):
    drive(monkeypatch, capsys, ["0"])     # buying in for nothing means stop
    assert cli.main(["--no-setup", "--stacks", "0,100,100"]) == 0
    assert "out of chips" in capsys.readouterr().out


def test_broke_opponents_are_not_dealt_in(monkeypatch, capsys):
    """P3 has no chips, so the hand is three handed and P3 is never asked."""
    drive(monkeypatch, capsys, ["AsAd", "", "f", "f", "n"])
    assert cli.main(["--no-setup", "--stacks", "100,100,100,0", "--position", "BTN",
                     "--trials", "300"]) == 0
    out = capsys.readouterr().out
    assert "you are HERO in the BTN" in out
    assert "P3 [" not in out                   # never prompted for an action
    assert "P3 0.00" in out                    # and still sitting there broke
    assert "HERO 101.50" in out                # you took the blinds three handed


def test_a_stack_correction_made_mid_hand_survives_the_hand(monkeypatch, capsys):
    """Fixing a stack while a hand is running must not be lost when it settles."""
    lines = [
        "AsAd",
        "settings", "stack P1 250", "done",   # correct a stack mid-hand
        "f", "f", "f",                        # UTG, HJ, CO fold
        "",                                   # your recommendation
        "f", "f",                             # blinds fold
        "n",
    ]
    drive(monkeypatch, capsys, lines)
    assert cli.main(["--no-setup", "--position", "BTN", "--trials", "300"]) == 0
    out = capsys.readouterr().out
    assert "applied your correction: P1 250" in out
    assert "P1 250.00" in out


def test_edits_between_hands_need_no_correction_step(monkeypatch, capsys):
    session = cli.Session(TableConfig.default(4, 100.0))
    edit = cli.SettingsEditor(session)
    drive(monkeypatch, capsys, ["stack P1 250", "done"])
    edit.run(mid_hand=False)
    assert session.config.seats[1].stack == 250
    assert session.pending_stacks == {}


# --------------------------------------------------------------- rotation
def test_position_moves_between_hands(monkeypatch, capsys):
    """The bug this replaces: you named a seat and were dealt it forever."""
    lines = [
        "AsAd", "f", "f", "f", "f", "f", "y",     # hand 1: you fold the button
        "AsAd", "f", "f", "f", "f", "f", "y",     # hand 2
        "AsAd", "f", "f", "f", "f", "f", "n",     # hand 3
    ]
    drive(monkeypatch, capsys, lines)
    assert cli.main(["--no-setup", "--position", "BTN", "--trials", "300"]) == 0
    out = capsys.readouterr().out
    assert "hand #1  --  you are HERO in the BTN" in out
    assert "hand #2  --  you are HERO in the CO" in out
    assert "hand #3  --  you are HERO in the HJ" in out


def test_a_fixed_position_still_holds_you_there(monkeypatch, capsys):
    lines = ["AsAd", "f", "f", "f", "f", "f", "y",
             "AsAd", "f", "f", "f", "f", "f", "n"]
    drive(monkeypatch, capsys, lines)
    assert cli.main(["--no-setup", "--position", "fixed:BTN", "--trials", "300"]) == 0
    out = capsys.readouterr().out
    assert "hand #1  --  you are HERO in the BTN" in out
    assert "hand #2  --  you are HERO in the BTN" in out


def test_the_hand_header_shows_the_seats_and_the_button(monkeypatch, capsys):
    # Three handed the button acts first preflop, so you fold, then the blinds.
    drive(monkeypatch, capsys, ["AsAd", "f", "f", "n"])
    assert cli.main(["--no-setup", "--position", "BTN", "--players", "3",
                     "--trials", "300"]) == 0
    out = capsys.readouterr().out
    assert "BTN(D) *HERO" in out                  # you have the button ...
    assert "next hand: you are in the BB" in out  # ... and it is about to move


def test_setup_asks_where_you_sit_and_whether_that_moves(monkeypatch, capsys):
    lines = [
        "6", "me", "y", "100",        # players, name, one stack for everyone
        "0.5", "1", "0",              # blinds and ante
        "CO", "y",                    # sitting in the cutoff, keep it moving
        "n",                          # leave the style alone
    ]
    drive(monkeypatch, capsys, lines)
    config = cli.run_setup(TableConfig.default(6, 100.0))
    assert config.position_mode == "rotate"
    assert config.hero_position(config.hand_seat_order()) == "CO"
    assert "you start in the CO, and move round from there" in capsys.readouterr().out


def test_setup_keeps_your_answers_when_the_table_is_not_legal(monkeypatch, capsys):
    """A typo in one answer must not throw away the other eight."""
    lines = [
        "6", "me", "y", "100", "5", "1", "0", "BTN", "y", "n",   # sb 5 > bb 1
        "", "", "y", "", "0.5", "", "", "", "", "n",             # fix just the sb
    ]
    drive(monkeypatch, capsys, lines)
    config = cli.run_setup(TableConfig.default(6, 100.0))
    assert (config.small_blind, config.big_blind) == (0.5, 1.0)
    assert config.hero.name == "me"          # the name typed first pass survived
    assert "your answers are still here" in capsys.readouterr().out


# ------------------------------------------------------------- bet sizing
def sizing_state():
    from poker.gamestate import Action, ActionKind, GameState
    state = GameState([100] * 6, small_blind=0.5, big_blind=1.0, hero_seat=5)
    state.apply(Action(ActionKind.RAISE, 3.0), 2)      # UTG opens to 3
    state.apply(Action(ActionKind.FOLD), 3)
    state.apply(Action(ActionKind.FOLD), 4)
    return state


@pytest.mark.parametrize("typed, expected", [
    ("raise 12", 12.0),        # chips, as always
    ("raise pot", 10.5),       # call the 3, then bet the 10.5 that makes
    ("raise 3x", 9.0),         # three times the bet being faced
    ("raise 12bb", 12.0),      # counted in blinds
    ("raise 100%", 10.5),      # the same as 'pot'
])
def test_bet_sizes_can_be_said_the_way_a_table_says_them(typed, expected):
    state = sizing_state()
    action = cli.parse_action(typed, state, 5)
    assert action.amount == pytest.approx(expected)
    assert state.is_legal(5, action)


def test_a_size_that_is_not_a_size_is_reported(capsys):
    assert cli.parse_action("raise lots", sizing_state(), 5) is None
    assert "try 12, 3bb" in capsys.readouterr().out


# -------------------------------------------------------- settings guards
def test_seating_changes_wait_until_the_hand_is_over(monkeypatch, capsys):
    """Moving a seat mid-hand would pay the result to the wrong player."""
    session = cli.Session(TableConfig.default(4, 100.0))
    edit = cli.SettingsEditor(session)
    drive(monkeypatch, capsys, ["remove P1", "done"])
    edit.run(mid_hand=True)
    assert session.config.player_count == 4               # nothing moved
    assert "finish it first" in capsys.readouterr().out


def test_removing_a_player_carries_the_button_with_the_table():
    session = cli.Session(TableConfig.default(4, 100.0))
    session.config.seat_hero_at("BTN")                    # hero deals
    before = session.config.seats[session.config.button_index].name
    draft = copy.deepcopy(session.config)
    cli.SettingsEditor(session).apply(draft, "remove P1")
    draft.validate()
    assert draft.seats[draft.button_index].name == before


def test_heads_up_accepts_either_half_of_the_shared_label():
    """Heads-up the button and the blind are one seat, but nobody types "BTN/SB"."""
    for typed in ("BTN", "sb", "BTN/SB"):
        config = parse(["--players", "2", "--position", typed])
        assert config.hero_position(config.hand_seat_order()) == "BTN/SB"
    config = parse(["--players", "2", "--position", "BB"])
    assert config.hero_position(config.hand_seat_order()) == "BB"


def test_asking_each_hand_offers_the_rotated_seat(monkeypatch, capsys):
    lines = ["", "AsAd", "f", "f", "y",      # take the offered position, fold
             "", "AsAd", "f", "f", "n"]      # take it again next hand
    drive(monkeypatch, capsys, lines)
    assert cli.main(["--no-setup", "--players", "3", "--position", "ask",
                     "--trials", "300"]) == 0
    out = capsys.readouterr().out
    assert "hand #1  --  you are HERO in the BTN" in out
    assert "hand #2  --  you are HERO in the BB" in out


def test_a_position_typed_mid_hand_applies_to_the_next_one(monkeypatch, capsys):
    """Saying where you sit must not be undone by the rotation that follows."""
    lines = [
        "AsAd",
        "settings", "position SB", "done",        # you have moved seats
        "f", "f", "f", "f", "f", "y",             # play the hand out
        "AsAd", "f", "f", "f", "f", "f", "n",
    ]
    drive(monkeypatch, capsys, lines)
    assert cli.main(["--no-setup", "--position", "BTN", "--trials", "300"]) == 0
    out = capsys.readouterr().out
    assert "hand #1  --  you are HERO in the BTN" in out    # already dealt
    assert "hand #2  --  you are HERO in the SB" in out     # what you asked for
