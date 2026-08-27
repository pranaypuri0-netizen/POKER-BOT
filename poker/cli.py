"""Text interface: you deal, the bot decides.

The bot drives the table itself -- it knows the blinds, the positions, whose
turn it is and what the legal actions are -- so all you have to type is what
you see: your cards, the board, and what each opponent did.  When it is hero's
turn the bot recommends a play and explains it; press enter to take it, or type
something else to overrule it.

Nothing about the table is fixed.  Set it up when you start, change it with
``settings`` at any prompt, and ``save`` it so the next session starts where
this one left off::

    python3 -m poker                                  answer the setup questions
    python3 -m poker --no-setup                       skip them, use the defaults
    python3 -m poker --players 9 --stack 200 --bb 2
    python3 -m poker --stacks 120,80,55 --names me,Ana,Bo --position BTN
    python3 -m poker --config mytable.json
"""

from __future__ import annotations

import argparse
import copy
import random
import sys
from typing import Dict, List, Optional, Sequence, Set

from .cards import CardParseError, cards_pretty, cards_str, chips, parse_cards
from .config import ConfigError, MAX_PLAYERS, MIN_PLAYERS, Seat, TableConfig
from .evaluator import describe as describe_hand, evaluate
from .gamestate import (
    Action, ActionKind, FLOP, GameState, RIVER, STREET_BOARD_CARDS, STREET_NAMES, TURN,
)
from .opponent import OpponentBook
from .strategy.base import Decision, STYLES, get_style
from .strategy.by_the_book import ByTheBookStrategy

#: Board length -> the street that gets dealt next.
NEXT_STREET = {0: FLOP, 3: TURN, 4: RIVER}
#: Stands in for "this unseen hand won" when nobody's cards were entered.
WINNING_SCORE = 1 << 30

HELP = """
  ---- when it is someone's turn ----------------------------------------
  f   fold          x   check         c   call        allin   the lot
  b 5 | bet 5       bet 5 chips
  r 12 | raise 12   raise TO 12 -- the total, the way a poker room says it
  <enter>           on your turn only: take the bot's recommendation

  sizes can be said any of these ways, wherever a number goes:
    bet pot | bet 2/3 | bet half | bet 75%      off the pot
    raise 3x                                    times the bet you face
    bet 12bb                                    in big blinds

  ---- any time ---------------------------------------------------------
  help              this list
  table             stacks, positions, the button and the pot right now
  why               the reasoning behind the last recommendation
  ranges            what the bot thinks each opponent is holding
  reads             opponent statistics gathered so far
  undo              take back the last thing entered this hand
  settings          change players, stacks, blinds, position, style ...
  save [file]       write the table settings to a file
  quit              leave

  cards are rank then suit, no spaces: As Kh Td 7c.  T is the ten.
"""

SETTINGS_HELP = """
  show                    the table as it stands
  stack <player> <n>      set someone's chips        e.g. stack Ana 82.50
  stacks <n>              set everyone to the same amount
  bb <n> | sb <n>         blinds          ante <n>   ante per player
  name <player> <new>     rename someone
  me <player>             which seat is you
  add <name> [stack]      seat another player
  remove <player>         take a player off the table
  sitout <player>         deal them out;  sitin <player> deals them back

  position BTN            where you are sitting NOW -- the button keeps moving
  position rotate         hand the button on every hand (the default)
  position fixed BTN      deal you the button every hand, for drilling one seat
  position ask            ask which position you are in before every hand

  style <name>            play style
  trials <n>              Monte-Carlo trials per decision
  seed <n> | seed off     make the mixed strategies repeatable
  save [file] | load <file>
  done                    back to the game
"""


# --------------------------------------------------------------------- input
def prompt(text: str, default: str = "") -> str:
    """Read a line, treating end-of-input as a clean exit."""
    try:
        answer = input(text).strip()
    except EOFError:
        raise SystemExit("\nbye")
    return answer or default


def ask_yes_no(text: str, default: bool = True) -> bool:
    suffix = " [Y/n] " if default else " [y/N] "
    while True:
        answer = prompt(text + suffix).lower()
        if not answer:
            return default
        if answer.startswith("y"):
            return True
        if answer.startswith("n"):
            return False
        if answer in ("q", "quit", "exit"):
            raise SystemExit("bye")
        print("  ! please answer y or n (or 'quit' to stop)")


def ask_number(text: str, default: float, minimum: float = 0.0,
               maximum: Optional[float] = None, whole: bool = False) -> float:
    """Read a number, re-asking until it is one and it is in range."""
    shown = f"{int(default)}" if whole else f"{default:g}"
    while True:
        raw = prompt(f"{text} [{shown}]: ")
        if not raw:
            return float(int(default)) if whole else float(default)
        try:
            value = float(raw)
        except ValueError:
            print(f"  ! {raw!r} is not a number")
            continue
        if whole and value != int(value):
            print("  ! that needs to be a whole number")
            continue
        if value < minimum:
            print(f"  ! that cannot be less than {minimum:g}")
            continue
        if maximum is not None and value > maximum:
            print(f"  ! that cannot be more than {maximum:g}")
            continue
        return float(int(value)) if whole else value


def ask_cards(text: str, count: int, forbidden: Set[int] = frozenset(),
              allow_blank: bool = False) -> List[int]:
    """Read exactly ``count`` cards that are not already in play."""
    while True:
        raw = prompt(text)
        if not raw and allow_blank:
            return []
        try:
            cards = parse_cards(raw)
        except CardParseError as exc:
            print(f"  ! {exc}")
            continue
        if len(cards) != count:
            print(f"  ! expected {count} card(s), got {len(cards)}")
            continue
        clash = [card for card in cards if card in forbidden]
        if clash:
            # Catching this here is the difference between a wrong recommendation
            # and an obvious typo.
            print(f"  ! {cards_str(clash)} already in play this hand -- check the cards")
            continue
        return cards


def seat_strip(state: GameState) -> str:
    """The table in one line: who is where, in the order they act preflop.

    Seeing the seats laid out is what makes the button visibly moving between
    hands obvious, rather than something you have to take on trust.
    """
    cells = []
    for player in state.players:
        mark = "*" if player.is_hero else ""
        button = "(D)" if player.seat == state.button_seat else ""
        cells.append(f"{player.position}{button} {mark}{player.name} {chips(player.stack)}")
    return "  " + " | ".join(cells)


def apply_position(config: TableConfig, words: Sequence[str]) -> str:
    """Set position from however it was typed.  Returns what it now does.

    One parser for the setup question, the ``position`` setting and
    ``--position``, because they are the same question asked three times::

        rotate            the button moves every hand (the default)
        BTN               you are on the button *now* -- and it keeps moving
        fixed BTN         you stay on the button every hand
        ask               ask which position you are in before every hand
    """
    if not words:
        raise ConfigError("say a position (BTN, CO, ...), or rotate / fixed <POS> / ask")
    head = words[0].strip().lower()
    rest = [w for w in words[1:] if w.strip()]

    if head in ("rotate", "rotating", "move", "moving"):
        config.position_mode = "rotate"
        if rest:
            # "rotate BTN" reads as "start me on the button and keep moving".
            config.seat_hero_at(rest[0])
        return config.position_summary()
    if head == "ask":
        config.position_mode = "ask"
        return config.position_summary()
    if head in ("fixed", "fix", "stay", "static"):
        if not rest:
            raise ConfigError("say which position to hold you in, e.g. 'position fixed BTN'")
        config.fixed_position = config.resolve_position(rest[0])
        config.position_mode = "fixed"
        return config.position_summary()

    if not config.matches_position(head):
        raise ConfigError(
            f"{words[0]!r} is neither a position nor a mode.  positions: "
            f"{', '.join(config.position_labels())}; modes: rotate, fixed <POS>, ask")
    # A bare position is where you are sitting now, not a cage to keep you in.
    config.position_mode = "rotate"
    config.seat_hero_at(head)
    return config.position_summary()


#: Bet sizes people say out loud, as a fraction of the pot.
POT_FRACTIONS = {
    "pot": 1.0, "p": 1.0, "half": 0.5, "third": 1 / 3, "quarter": 0.25,
    "1/2": 0.5, "1/3": 1 / 3, "2/3": 2 / 3, "1/4": 0.25, "3/4": 0.75, "overbet": 1.5,
}


def parse_amount(text: str, state: GameState, seat: int) -> Optional[float]:
    """Read a bet size the way it gets said at a table.

    A number is chips, but nobody thinks in chips all the time: ``pot`` and
    ``2/3`` size off the pot, ``12bb`` counts blinds, and ``3x`` multiplies
    the bet being faced -- the units the sizing was decided in.
    """
    word = text.strip().lower()
    if not word:
        return None
    player = state.players[seat]
    owed = state.to_call(seat)

    if word in POT_FRACTIONS:
        # A pot-sized bet is the pot *after* calling, plus that call.
        return player.committed + owed + POT_FRACTIONS[word] * (state.pot + owed)
    try:
        if word.endswith("bb"):
            return float(word[:-2]) * state.big_blind
        if word.endswith("x"):
            multiple = float(word[:-1])
            base = state.current_bet or state.big_blind
            return multiple * base
        if word.endswith("%"):
            fraction = float(word[:-1]) / 100
            return player.committed + owed + fraction * (state.pot + owed)
        return float(word)
    except ValueError:
        return None


def parse_action(raw: str, state: GameState, seat: int) -> Optional[Action]:
    """Turn typed shorthand into an action, or ``None`` if it is not one."""
    parts = raw.replace(",", " ").split()
    if not parts:
        return None
    verb = parts[0].lower()
    amount = None
    if len(parts) > 1:
        amount = parse_amount(parts[1], state, seat)
        if amount is None:
            print(f"  ! {parts[1]!r} is not an amount -- try 12, 3bb, 2.5x, pot or 2/3")
            return None
    player = state.players[seat]
    if verb in ("f", "fold"):
        return Action(ActionKind.FOLD)
    if verb in ("x", "check", "k"):
        return Action(ActionKind.CHECK)
    if verb in ("c", "call"):
        return Action(ActionKind.CALL)
    if verb in ("allin", "all-in", "shove", "jam"):
        target = player.committed + player.stack
        kind = ActionKind.RAISE if state.current_bet > 0 else ActionKind.BET
        return Action(kind, target)
    if verb in ("b", "bet", "r", "raise") or verb in POT_FRACTIONS:
        if verb in POT_FRACTIONS and amount is None:
            amount = parse_amount(verb, state, seat)     # bare "pot" / "2/3"
        if amount is None:
            print("  ! how much?  e.g. 'bet 5', 'raise 12', 'bet pot', 'raise 3x'")
            return None
        kind = ActionKind.RAISE if state.current_bet > 0 else ActionKind.BET
        return Action(kind, round(amount, 2))
    return None


# --------------------------------------------------------------------- setup
def setup_position(config: TableConfig) -> None:
    """Ask where you are sitting, then whether that moves -- two questions.

    They used to be one, and one question cannot hold both answers: people read
    "your position" as "where am I sitting right now", typed BTN, and were then
    dealt the button for the rest of their session.
    """
    labels = config.position_labels()
    print(f"\n  positions at a {len(labels)}-handed table, blinds first:")
    print(f"    {', '.join(labels)}")
    here = here_now(config)
    while True:
        answer = prompt(f"  where are you sitting for the first hand? [{here or labels[-1]}]: ")
        if not answer and here:
            break
        try:
            config.seat_hero_at((answer or labels[-1]).upper())
            here = here_now(config)
            break
        except ConfigError as exc:
            print(f"  ! {exc}")
            if not answer:
                # Nowhere to seat anyone yet -- the stack questions will come
                # back round, and position can be answered then.
                return

    print("  the button moves round the table between hands, like a real game.")
    if ask_yes_no("  keep it moving?", config.position_mode != "fixed"):
        config.position_mode = "rotate"
        config.fixed_position = None
        print(f"  you start in the {here}, and move round from there.")
        return
    config.position_mode = "fixed"
    config.fixed_position = here
    print(f"  you will be dealt the {here} every hand.")


def here_now(config: TableConfig) -> str:
    """Hero's position for the next hand, or "" if there is no next hand yet."""
    try:
        return config.hero_position(config.hand_seat_order())
    except ConfigError:
        return ""


def run_setup(config: TableConfig) -> TableConfig:
    """Ask for the table, until the answers describe a game that could be played."""
    print("\nsetting up the table -- press enter to keep the value in brackets\n")
    draft = copy.deepcopy(config)
    while True:
        setup_questions(draft)
        problem = draft.problems()
        if problem is None:
            return draft
        # Ask again from what was typed, not from scratch: re-entering nine
        # stacks because one of them was a typo is nobody's idea of setup.
        print(f"\n  ! {problem}")
        print("  let us go through that again -- your answers are still here.\n")


def setup_questions(draft: TableConfig) -> None:
    """One pass of the setup questions, written straight into ``draft``."""
    count = int(ask_number("how many players (including you)", draft.player_count,
                           MIN_PLAYERS, MAX_PLAYERS, whole=True))
    common = draft.hero.stack if draft.seats else 100.0
    while len(draft.seats) < count:
        draft.seats.append(Seat(f"P{len(draft.seats)}", common))
    del draft.seats[count:]
    if draft.hero_index >= count:
        draft.hero_index = 0

    hero_name = prompt(f"your name [{draft.hero.name}]: ", draft.hero.name)
    draft.hero.name = hero_name

    if ask_yes_no("does everyone have the same stack?", True):
        amount = ask_number("stack size", common, minimum=0.0)
        for seat in draft.seats:
            seat.stack = amount
    else:
        for index, seat in enumerate(draft.seats):
            who = "your" if index == draft.hero_index else f"{seat.name}'s"
            if index != draft.hero_index:
                seat.name = prompt(f"  name of seat {index} [{seat.name}]: ", seat.name)
                who = f"{seat.name}'s"
            seat.stack = ask_number(f"  {who} stack", seat.stack, minimum=0.0)

    draft.small_blind = ask_number("small blind", draft.small_blind, minimum=0.0)
    draft.big_blind = ask_number("big blind", draft.big_blind, minimum=0.01)
    draft.ante = ask_number("ante per player (0 for none)", draft.ante, minimum=0.0)

    setup_position(draft)

    print()
    if ask_yes_no("change the bot's style or thinking time?", False):
        print(f"  styles: {', '.join(sorted(STYLES))}")
        while True:
            style = prompt(f"  style [{draft.style}]: ", draft.style)
            if style in STYLES:
                draft.style = style
                break
            print(f"  ! unknown style {style!r}; available: {', '.join(sorted(STYLES))}")
        draft.trials = int(ask_number("  trials per decision", draft.trials, 50, 60000, whole=True))


class SettingsEditor:
    """The ``settings`` prompt: change anything, with the rules still enforced."""

    def __init__(self, session: "Session"):
        self.session = session

    #: Commands that move seats about, and so cannot be run mid-hand.
    SEATING = ("add", "remove", "me", "hero", "sitout", "sit-out", "sitin", "sit-in", "load")

    def run(self, mid_hand: bool) -> None:
        print("\ntable settings -- 'help' for the list, 'done' to go back")
        if mid_hand:
            print("(a hand is in progress, so changes take effect once it finishes)")
        print(self.session.config.describe())
        while True:
            raw = prompt("settings> ")
            if not raw:
                continue
            word = raw.split()[0].lower()
            if word in ("done", "back", "ok", "q", "quit", "exit"):
                return
            if word in ("help", "?", "h"):
                print(SETTINGS_HELP)
                continue
            if word == "show":
                print(self.session.config.describe())
                continue
            if mid_hand and word in self.SEATING:
                # settle() writes the result back through the seat order taken
                # when the hand started, so moving a seat now would pay the
                # wrong player.  Finish the hand first.
                print(f"  ! {word!r} moves seats around, and a hand is in progress --"
                      " finish it first, then change the table")
                continue
            before = {seat.name: seat.stack for seat in self.session.config.seats}
            draft = copy.deepcopy(self.session.config)
            try:
                message = self.apply(draft, raw)
            except ConfigError as exc:
                print(f"  ! {exc}")
                continue
            if message is None:
                print(f"  ! {word!r} is not a setting -- type 'help'")
                continue
            problem = draft.problems()
            if problem:
                print(f"  ! that would not be a legal table: {problem}")
                continue
            if mid_hand:
                # The hand in progress writes its own result into the stacks
                # when it settles, so a correction made now has to be held back
                # and re-applied afterwards or it would silently vanish.
                for seat in draft.seats:
                    if before.get(seat.name) != seat.stack:
                        self.session.pending_stacks[seat.name] = seat.stack
            self.session.adopt(draft)
            print(f"  {message}")

    def apply(self, draft: TableConfig, raw: str) -> Optional[str]:
        """Apply one command to ``draft``; return what changed, or ``None``."""
        parts = raw.split()
        word = parts[0].lower()
        args = parts[1:]

        def need(n: int, usage: str) -> List[str]:
            if len(args) < n:
                raise ConfigError(f"usage: {usage}")
            return args

        def find(name: str) -> int:
            index = draft.seat_named(name)
            if index is None:
                known = ", ".join(seat.name for seat in draft.seats)
                raise ConfigError(f"no player called {name!r}; the table is: {known}")
            return index

        def number(text: str, minimum: float = 0.0) -> float:
            try:
                value = float(text)
            except ValueError:
                raise ConfigError(f"{text!r} is not a number")
            if value < minimum:
                raise ConfigError(f"that cannot be less than {minimum:g}")
            return value

        if word == "stack":
            need(2, "stack <player> <amount>")
            index = find(args[0])
            draft.seats[index].stack = number(args[1])
            return f"{draft.seats[index].name} now has {chips(draft.seats[index].stack)}"
        if word == "stacks":
            need(1, "stacks <amount>")
            amount = number(args[0])
            for seat in draft.seats:
                seat.stack = amount
            return f"everyone set to {chips(amount)}"
        if word in ("bb", "bigblind"):
            need(1, "bb <amount>")
            draft.big_blind = number(args[0], 0.01)
            return f"big blind {chips(draft.big_blind)}"
        if word in ("sb", "smallblind"):
            need(1, "sb <amount>")
            draft.small_blind = number(args[0])
            return f"small blind {chips(draft.small_blind)}"
        if word == "ante":
            need(1, "ante <amount>")
            draft.ante = number(args[0])
            return f"ante {chips(draft.ante)}"
        if word == "name":
            need(2, "name <player> <new name>")
            index = find(args[0])
            old = draft.seats[index].name
            draft.seats[index].name = " ".join(args[1:])
            return f"{old} is now {draft.seats[index].name}"
        if word in ("me", "hero"):
            need(1, "me <player>")
            draft.hero_index = find(args[0])
            return f"you are {draft.hero.name}"
        if word == "add":
            need(1, "add <name> [stack]")
            stack = number(args[1]) if len(args) > 1 else draft.hero.stack
            draft.seats.append(Seat(args[0], stack))
            return f"seated {draft.seats[-1].name} with {chips(stack)}"
        if word == "remove":
            need(1, "remove <player>")
            index = find(args[0])
            if index == draft.hero_index:
                raise ConfigError("you cannot remove yourself; use 'me' to move seats first")
            gone = draft.seats.pop(index)
            if index < draft.hero_index:
                draft.hero_index -= 1
            # Everyone behind the empty chair shuffles down one, and the button
            # has to shuffle with them or it ends up in front of a stranger.
            if index < draft.button_index:
                draft.button_index -= 1
            draft.button_index %= max(len(draft.seats), 1)
            return f"{gone.name} has left the table"
        if word in ("sitout", "sit-out"):
            need(1, "sitout <player>")
            draft.seats[find(args[0])].sitting_out = True
            return f"{args[0]} is sitting out"
        if word in ("sitin", "sit-in"):
            need(1, "sitin <player>")
            draft.seats[find(args[0])].sitting_out = False
            return f"{args[0]} is back in"
        if word in ("position", "pos", "seat"):
            need(1, "position <POS> | rotate | fixed <POS> | ask")
            return "position: " + apply_position(draft, args)
        if word == "style":
            need(1, "style <name>")
            if args[0] not in STYLES:
                raise ConfigError(f"unknown style {args[0]!r}; available: {', '.join(sorted(STYLES))}")
            draft.style = args[0]
            return f"style: {args[0]}"
        if word == "trials":
            need(1, "trials <number>")
            draft.trials = int(number(args[0], 50))
            return f"{draft.trials:,} trials per decision"
        if word == "seed":
            need(1, "seed <number> | seed off")
            if args[0].lower() in ("off", "none", "random"):
                draft.seed = None
                return "seed cleared"
            draft.seed = int(number(args[0]))
            return f"seed {draft.seed}"
        if word == "save":
            path = args[0] if args else self.session.config_path
            written = draft.save(path)
            self.session.config_path = str(written)
            return f"saved to {written}"
        if word == "load":
            need(1, "load <file>")
            loaded = TableConfig.load(args[0])
            loaded.validate()
            draft.__dict__.update(loaded.__dict__)
            self.session.config_path = args[0]
            return f"loaded {args[0]}"
        return None


# ------------------------------------------------------------------- session
class Session:
    """One sit-down: the table, the reads, and the hand loop."""

    def __init__(self, config: TableConfig, config_path: str = "poker-table.json"):
        self.config = config
        self.config_path = config_path
        self.book = OpponentBook()
        self.hand_number = 0
        self.last_decision: Optional[Decision] = None
        self.state: Optional[GameState] = None
        self.undo_stack: List[GameState] = []
        self.seen_cards: Set[int] = set()
        #: Stack corrections typed mid-hand, applied once the hand settles.
        self.pending_stacks: Dict[str, float] = {}
        self.rng = random.Random(config.seed)
        self.bot = ByTheBookStrategy(get_style(config.style), self.book, self.rng,
                                     trials=config.trials)

    # ---------------------------------------------------------------- config
    def adopt(self, config: TableConfig) -> None:
        """Take a validated config, rebuilding the bot if its settings moved."""
        rebuild = (config.style != self.config.style
                   or config.trials != self.config.trials
                   or config.seed != self.config.seed)
        self.config = config
        if rebuild:
            self.rng = random.Random(config.seed)
            self.bot = ByTheBookStrategy(get_style(config.style), self.book, self.rng,
                                         trials=config.trials)

    # ------------------------------------------------------------------ loop
    def play(self) -> None:
        print(f"\nplaying {get_style(self.config.style)}")
        print(self.config.describe())
        print("type 'help' at any prompt.\n")
        while True:
            if not self.ensure_playable():
                return
            self.hand_number += 1
            try:
                self.play_hand()
            except SystemExit:
                raise
            except KeyboardInterrupt:
                print("\nhand abandoned -- the stacks are unchanged")
                self.state = None
            if self.config.position_mode != "fixed":
                # The button has to move before we can say where you will be --
                # and in "ask" mode it is what makes the offered default right.
                self.config.advance_button()
            print(f"\nnext hand: {self.config.position_summary()}")
            if not ask_yes_no("another hand?", True):
                return

    def ensure_playable(self) -> bool:
        """Deal with busted players before the next hand.  False means stop."""
        while True:
            problem = self.config.problems()
            if problem is None:
                return True
            print(f"\n! {problem}")
            hero = self.config.hero
            if hero.stack <= 0 and not hero.sitting_out:
                buy_in = max(self.config.big_blind * 100, self.config.big_blind)
                amount = ask_number("how much are you buying in for (0 to stop)", buy_in,
                                    minimum=0.0)
                if amount <= 0:
                    return False
                hero.stack = amount
                continue
            broke = [s for s in self.config.seats
                     if s.stack <= 0 and not s.sitting_out and s is not hero]
            if broke and ask_yes_no(
                    f"sit out {', '.join(s.name for s in broke)} (out of chips)?", True):
                for seat in broke:
                    seat.sitting_out = True
                continue
            print("open 'settings' to fix the table, or 'quit' to stop.")
            raw = prompt("settings / quit: ", "settings")
            if raw.lower().startswith("q"):
                return False
            SettingsEditor(self).run(mid_hand=False)

    # ------------------------------------------------------------------ hand
    def play_hand(self) -> None:
        config = self.config
        hero_position = None
        if config.position_mode == "ask":
            hero_position = self.ask_position()
        order = config.hand_seat_order(hero_position)
        # A fixed position, or one typed for this hand, puts the button
        # somewhere the rotation did not: remember it so the next hand carries
        # on from the seat that actually dealt this one.
        config.note_button(order)

        state = GameState(
            [config.seats[i].stack for i in order],
            config.small_blind, config.big_blind, config.ante,
            names=[config.seats[i].name for i in order],
            hero_seat=order.index(config.hero_index),
        )
        self.state = state
        self.undo_stack = []
        self.seen_cards = set()

        print(f"\n{'=' * 68}")
        print(f"hand #{self.hand_number}  --  you are {state.hero.name} in the "
              f"{state.hero.position} with {chips(state.hero.stack)} behind "
              f"({state.hero.stack / config.big_blind:.0f}bb)")
        print(seat_strip(state))
        hole = ask_cards("your two cards (e.g. AhKd): ", 2)
        state.hero.hole = hole
        self.seen_cards.update(hole)
        print(f"  {cards_pretty(hole)}")

        while True:
            state = self.state
            if state.hand_over or len(state.contesting_players()) <= 1:
                break
            if state.to_act is not None:
                self.take_turn(state.to_act)
                continue
            if len(state.board) >= 5:
                break
            street = NEXT_STREET[len(state.board)]
            need = STREET_BOARD_CARDS[street] - len(state.board)
            cards = ask_cards(f"{STREET_NAMES[street]} card(s) ({need}): ", need,
                              forbidden=self.seen_cards)
            self.snapshot()
            self.seen_cards.update(cards)
            state.start_street(street, cards)
            print(f"  board: {cards_pretty(state.board)}")
            if len(state.active_players()) <= 1:
                print("  (all-in -- no more betting, just deal it out)")

        self.settle(order)

    def ask_position(self) -> str:
        labels = self.config.positions()
        # The button has already moved on, so the obvious answer is the default.
        suggestion = self.config.hero_position(self.config.hand_seat_order())
        while True:
            raw = prompt(f"your position this hand ({', '.join(labels)}) "
                         f"[{suggestion}]: ", suggestion)
            try:
                return self.config.resolve_position(raw)
            except ConfigError as exc:
                print(f"  ! {exc}")

    def take_turn(self, seat: int) -> None:
        state = self.state
        player = state.players[seat]
        if player.is_hero:
            decision = self.bot.decide(state)
            self.last_decision = decision
            print("\n" + "-" * 68)
            print(decision.report())
            print("-" * 68)
            label = f"your move [{decision.label}]: "
        else:
            decision = None
            # What the pot is and what it costs them, in front of you rather
            # than somewhere back up the scroll.  Hero's own turn opens with
            # the full report instead, which already says both.
            owed = state.to_call(seat)
            hint = f"to call {chips(owed)}" if owed > 0 else "no bet to face"
            board = f"  board {cards_pretty(state.board)}" if state.board else ""
            print(f"  pot {chips(state.pot)}{board}")
            label = (f"{player.name} [{player.position}] "
                     f"{chips(player.stack)} behind, {hint}: ")

        while True:
            raw = prompt(label)
            if not raw:
                if decision is None:
                    # A stray enter should not scold anyone, but a blank line
                    # on someone else's turn usually means "what were my
                    # options again?" -- so answer that.
                    print("  options: "
                          + ", ".join(str(option) for option in state.legal_actions(seat)))
                    continue
                self.snapshot()
                state.apply(decision.action, seat)
                print(f"  {player.name}: {decision.action}")
                return
            if self.handle_command(raw):
                if self.state is not state:
                    return            # undo swapped the state out from under us
                continue
            action = parse_action(raw, state, seat)
            if action is None:
                print("  ! f / x / c / 'bet 5' / 'raise 12' / allin, or 'help'")
                continue
            if not state.is_legal(seat, action):
                legal = ", ".join(str(option) for option in state.legal_actions(seat))
                print(f"  ! not legal here.  legal: {legal}")
                continue
            self.snapshot()
            state.apply(action, seat)
            if not player.is_hero:
                return
            print(f"  {player.name}: {action}")
            return

    # -------------------------------------------------------------- commands
    def snapshot(self) -> None:
        self.undo_stack.append(copy.deepcopy(self.state))

    def undo(self) -> None:
        if not self.undo_stack:
            print("  (nothing to undo -- this is the start of the hand)")
            return
        self.state = self.undo_stack.pop()
        self.seen_cards = set(self.state.hero.hole) | set(self.state.board)
        print("  undone.")
        print(self.state.summary())

    def handle_command(self, raw: str) -> bool:
        """Handle a non-action command.  True means it was one."""
        parts = raw.split()
        word = parts[0].lower()
        state = self.state
        if word in ("help", "?", "h"):
            print(HELP)
            return True
        if word in ("quit", "exit", "q"):
            raise SystemExit("bye")
        if word == "table":
            print(state.summary() if state else self.config.describe())
            return True
        if word == "settings":
            SettingsEditor(self).run(mid_hand=state is not None and not state.hand_over)
            return True
        if word == "undo":
            self.undo()
            return True
        if word == "save":
            path = parts[1] if len(parts) > 1 else self.config_path
            try:
                written = self.config.save(path)
            except OSError as exc:
                print(f"  ! could not write {path}: {exc}")
                return True
            self.config_path = str(written)
            note = ("  (stacks as they were at the start of this hand -- save again "
                    "afterwards to capture the result)") if self.state is not None else ""
            print(f"  saved to {written}")
            if note:
                print(note)
            return True
        if word == "why":
            print(self.last_decision.report() if self.last_decision
                  else "  (nothing decided yet this hand)")
            return True
        if word == "ranges":
            if state is None:
                print("  (no hand in progress)")
                return True
            ranges = self.bot._villain_ranges(state)
            if not ranges:
                print("  (no live opponents)")
            for seat, hand_range in ranges.items():
                print(f"  {state.players[seat].name} [{state.players[seat].position}]: "
                      f"{hand_range.describe(16)}")
            return True
        if word == "reads":
            for index, seat in enumerate(self.config.seats):
                if index != self.config.hero_index:
                    print("  " + self.book.get(seat.name).describe())
            return True
        return False

    # ---------------------------------------------------------------- payout
    def settle(self, order: Sequence[int]) -> None:
        state = self.state
        contesting = state.contesting_players()
        print()
        if len(contesting) == 1:
            winner = contesting[0]
            print(f"{winner.name} takes {chips(state.pot)} (everyone else folded)")
            winner.stack += state.pot
        else:
            self.award(self.collect_showdown(contesting))
        self.book.observe_hand(state)
        for seat, index in enumerate(order):
            self.config.seats[index].stack = state.players[seat].stack
        for seat_config in self.config.seats:
            if seat_config.name in self.pending_stacks:
                seat_config.stack = self.pending_stacks.pop(seat_config.name)
                print(f"  (applied your correction: {seat_config.name} "
                      f"{chips(seat_config.stack)})")
        self.pending_stacks.clear()
        print("\nstacks: " + "  ".join(
            f"{seat.name} {seat.stack:.2f}" for seat in self.config.seats))
        self.state = None

    def collect_showdown(self, contesting) -> Dict[int, Optional[int]]:
        """Ask for the cards that got shown; unknown hands are treated as losers."""
        state = self.state
        print("showdown.")
        hands: Dict[int, Optional[int]] = {}
        for player in contesting:
            if player.is_hero:
                hands[player.seat] = evaluate(player.hole + state.board)
                print(f"  {player.name}: {describe_hand(hands[player.seat])}")
                continue
            cards = ask_cards(f"  {player.name}'s cards (enter if they did not show): ", 2,
                              forbidden=self.seen_cards, allow_blank=True)
            if cards:
                player.hole = cards
                self.seen_cards.update(cards)
                hands[player.seat] = evaluate(cards + state.board)
                print(f"    {cards_pretty(cards)} -- {describe_hand(hands[player.seat])}")
            else:
                hands[player.seat] = None
        if all(score is None for seat, score in hands.items()
               if not state.players[seat].is_hero):
            # Nobody showed, so the cards cannot settle it: just ask.
            if not ask_yes_no("  did you win the pot?", False):
                winner = self.ask_winner(contesting)
                hands[winner] = WINNING_SCORE
        return hands

    def ask_winner(self, contesting) -> int:
        others = [p for p in contesting if not p.is_hero]
        if len(others) == 1:
            return others[0].seat
        names = {p.name.lower(): p.seat for p in others}
        while True:
            raw = prompt(f"  who won ({'/'.join(p.name for p in others)}): ").lower()
            if raw in names:
                return names[raw]
            print(f"  ! one of: {', '.join(p.name for p in others)}")

    def award(self, hands: Dict[int, Optional[int]]) -> None:
        state = self.state
        for pot in state.side_pots():
            eligible = [seat for seat in pot["eligible"] if hands.get(seat) is not None]
            if not eligible:
                eligible = list(pot["eligible"])
            best = max((hands.get(seat) or 0) for seat in eligible)
            winners = [seat for seat in eligible if (hands.get(seat) or 0) == best]
            share = pot["amount"] / len(winners)
            for seat in winners:
                state.players[seat].stack += share
            names = ", ".join(state.players[seat].name for seat in winners)
            print(f"  {names} win {pot['amount']:.2f}")


# ---------------------------------------------------------------------- main
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m poker",
        description="A Texas Hold'em bot that plays by the book.  You feed it the "
                    "cards and the betting; it tells you what to do and why.")
    parser.add_argument("--config", metavar="FILE",
                        help="load the table from a settings file written by 'save'")
    parser.add_argument("--no-setup", action="store_true",
                        help="skip the setup questions and use the values below")
    parser.add_argument("--players", type=int, help=f"players at the table ({MIN_PLAYERS}-{MAX_PLAYERS})")
    parser.add_argument("--stack", type=float, help="starting stack for everyone")
    parser.add_argument("--stacks", help="per-player stacks, comma separated, you first: 120,80,55")
    parser.add_argument("--names", help="player names, comma separated, you first: me,Ana,Bo")
    parser.add_argument("--bb", type=float, help="big blind")
    parser.add_argument("--sb", type=float, help="small blind (defaults to half the big blind)")
    parser.add_argument("--ante", type=float, help="ante per player")
    parser.add_argument("--position", metavar="WHERE",
                        help="where you are sitting now (BTN, CO, SB ...), or how position "
                             "works: 'rotate' (default), 'fixed BTN' to stay put, 'ask'")
    parser.add_argument("--style", help=f"play style: {', '.join(sorted(STYLES))}")
    parser.add_argument("--seed", type=int, help="seed for the mixed strategies")
    parser.add_argument("--trials", type=int, help="Monte-Carlo trials per decision")
    return parser


def config_from_args(args: argparse.Namespace) -> TableConfig:
    """Build the table from a file and/or the command line."""
    config = TableConfig.load(args.config) if args.config else TableConfig.default()

    stacks = [float(x) for x in args.stacks.split(",")] if args.stacks else None
    names = [n.strip() for n in args.names.split(",")] if args.names else None
    count = args.players or (len(stacks) if stacks else None) or (len(names) if names else None)
    if count is not None:
        if not MIN_PLAYERS <= count <= MAX_PLAYERS:
            raise ConfigError(f"a table needs {MIN_PLAYERS} to {MAX_PLAYERS} players, not {count}")
        common = args.stack if args.stack is not None else (
            config.hero.stack if config.seats else 100.0)
        while len(config.seats) < count:
            config.seats.append(Seat(f"P{len(config.seats)}", common))
        del config.seats[count:]
    if args.stack is not None:
        for seat in config.seats:
            seat.stack = args.stack
    if stacks:
        if len(stacks) != len(config.seats):
            raise ConfigError(f"--stacks lists {len(stacks)} stacks for "
                              f"{len(config.seats)} players")
        for seat, value in zip(config.seats, stacks):
            seat.stack = value
    if names:
        if len(names) != len(config.seats):
            raise ConfigError(f"--names lists {len(names)} names for "
                              f"{len(config.seats)} players")
        for seat, value in zip(config.seats, names):
            seat.name = value
    if args.bb is not None:
        config.big_blind = args.bb
        if args.sb is None and not args.config:
            config.small_blind = args.bb / 2
    if args.sb is not None:
        config.small_blind = args.sb
    if args.ante is not None:
        config.ante = args.ante
    if args.position:
        # "--position fixed BTN" arrives as one word from a shell, so accept
        # either separator.
        apply_position(config, args.position.replace(":", " ").split())
    if args.style:
        config.style = args.style
    if args.seed is not None:
        config.seed = args.seed
    if args.trials is not None:
        config.trials = args.trials
    return config


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config = config_from_args(args)
        if config.style not in STYLES:
            raise ConfigError(f"unknown style {config.style!r}; "
                              f"available: {', '.join(sorted(STYLES))}")
        if not args.no_setup:
            config = run_setup(config)
        # Only the unfixable problems stop us here; being out of chips is
        # poker, and the table deals with it when the session starts.
        config.validate_structure()
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    session = Session(config, args.config or "poker-table.json")
    try:
        session.play()
    except SystemExit as exit_signal:
        if exit_signal.code and isinstance(exit_signal.code, str):
            print(exit_signal.code)
    except KeyboardInterrupt:
        # Ctrl-C between hands should leave the way 'quit' does, not with a
        # stack trace over the table you were reading.
        print("\nbye")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
