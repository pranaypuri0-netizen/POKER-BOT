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


def test_position_flag_accepts_any_case():
    assert parse(["--position", "btn"]).position_mode == "BTN"
    assert parse(["--position", "rotate"]).position_mode == "rotate"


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
    assert change("position BTN").position_mode == "BTN"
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
