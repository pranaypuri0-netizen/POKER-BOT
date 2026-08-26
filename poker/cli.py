"""Text interface: you deal, the bot decides.

The bot drives the table itself -- it knows the blinds, the positions, whose
turn it is and what the legal actions are -- so all you have to type is what
you see: your cards, the board, and what each opponent did.  When it is hero's
turn the bot recommends a play and explains it; press enter to take it, or type
something else to overrule it (useful when you want to see how it reacts).

Run it with::

    python3 -m poker
    python3 -m poker --players 6 --stack 100 --seed 7
"""

from __future__ import annotations

import argparse
import random
import sys
from typing import Dict, List, Optional, Sequence

from .cards import CardParseError, cards_pretty, chips, parse_cards
from .evaluator import describe as describe_hand, evaluate
from .gamestate import (
    Action, ActionKind, FLOP, GameState, RIVER, STREET_BOARD_CARDS, STREET_NAMES, TURN,
)
from .opponent import OpponentBook
from .strategy.base import Decision, get_style
from .strategy.by_the_book import ByTheBookStrategy

STREET_ORDER = [FLOP, TURN, RIVER]
#: Stands in for "this unseen hand won" when nobody's cards were entered.
WINNING_SCORE = 1 << 30

HELP = """
commands while a hand is running
  <enter>            take the bot's recommendation (when it is hero's turn)
  f | fold           fold
  x | check          check
  c | call           call
  b 5 | bet 5        bet 5
  r 12 | raise 12    raise to 12 (total, the way a poker room says it)
  allin              put the rest of the stack in
  why                show the reasoning behind the last recommendation again
  ranges             what the bot thinks each opponent is holding
  reads              opponent statistics gathered so far
  table              stacks, positions and the pot
  quit               leave (stacks are not saved)
"""


def prompt(text: str, default: str = "") -> str:
    try:
        answer = input(text).strip()
    except EOFError:
        raise SystemExit("\nbye")
    return answer or default


def ask_cards(text: str, count: int, allow_blank: bool = False) -> List[int]:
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
        return cards


def parse_action(raw: str, state: GameState, seat: int) -> Optional[Action]:
    """Turn typed shorthand into a legal action, or ``None`` if it is not one."""
    parts = raw.replace(",", " ").split()
    if not parts:
        return None
    verb = parts[0].lower()
    amount = None
    if len(parts) > 1:
        try:
            amount = float(parts[1])
        except ValueError:
            print("  ! that amount is not a number")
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
    if verb in ("b", "bet", "r", "raise"):
        if amount is None:
            print("  ! how much?  e.g. 'bet 5' or 'raise 12'")
            return None
        kind = ActionKind.RAISE if state.current_bet > 0 else ActionKind.BET
        return Action(kind, amount)
    return None


class Session:
    """One sit-down: the table, the reads, and a hand loop."""

    def __init__(self, args: argparse.Namespace):
        self.rng = random.Random(args.seed)
        self.book = OpponentBook()
        self.style = get_style(args.style)
        self.bot = ByTheBookStrategy(self.style, self.book, self.rng, trials=args.trials)
        self.big_blind = args.bb
        self.small_blind = args.sb if args.sb else args.bb / 2
        self.ante = args.ante
        count = args.players
        self.names = ["HERO"] + [f"P{i}" for i in range(1, count)]
        self.stacks = [float(args.stack)] * count
        self.hero_index = 0          # index into self.names, not the seat
        self.hand_number = 0
        self.last_decision: Optional[Decision] = None

    # ------------------------------------------------------------------ table
    def seat_order(self) -> List[int]:
        """Rotate players so a different one is in the small blind each hand."""
        count = len(self.names)
        offset = self.hand_number % count
        return [(offset + i) % count for i in range(count)]

    def play(self) -> None:
        print(f"\nplaying {self.style}")
        print(f"{len(self.names)} handed, {self.small_blind:g}/{self.big_blind:g} blinds, "
              f"{self.stacks[0]:g} stacks.  type 'help' at any prompt.\n")
        while True:
            if self.stacks[self.hero_index] <= 0:
                print("hero is out of chips.")
                topup = prompt(f"top up to {self.stacks[0] or 100:g}? [Y/n] ", "y")
                if topup.lower().startswith("n"):
                    return
                self.stacks[self.hero_index] = 100.0
            self.hand_number += 1
            try:
                self.play_hand()
            except SystemExit:
                raise
            except KeyboardInterrupt:
                print("\nhand abandoned")
            again = prompt("\nanother hand? [Y/n] ", "y")
            if again.lower().startswith(("n", "q")):
                return

    # ------------------------------------------------------------------- hand
    def play_hand(self) -> None:
        order = self.seat_order()
        names = [self.names[i] for i in order]
        stacks = [self.stacks[i] for i in order]
        hero_seat = order.index(self.hero_index)
        state = GameState(stacks, self.small_blind, self.big_blind, self.ante,
                          names=names, hero_seat=hero_seat)
        print(f"\n{'=' * 66}\nhand #{self.hand_number}  --  hero is in the "
              f"{state.hero.position} with {state.hero.stack:g} behind")
        state.hero.hole = ask_cards("your two cards (e.g. AhKd): ", 2)
        print(f"  {cards_pretty(state.hero.hole)}")

        self.run_street(state)
        for street in STREET_ORDER:
            if state.hand_over or len(state.contesting_players()) <= 1:
                break
            if len(state.active_players()) <= 1 and state.to_act is None:
                # Everyone left is all-in: just run the board out.
                pass
            need = STREET_BOARD_CARDS[street] - len(state.board)
            cards = ask_cards(f"{STREET_NAMES[street]} card(s) ({need}): ", need)
            state.start_street(street, cards)
            print(f"  board: {cards_pretty(state.board)}")
            if len(state.active_players()) <= 1:
                print("  (all-in: no more betting)")
                continue
            self.run_street(state)

        self.settle(state, order)

    def run_street(self, state: GameState) -> None:
        while state.to_act is not None and not state.hand_over:
            seat = state.to_act
            player = state.players[seat]
            if player.is_hero:
                self.hero_turn(state, seat)
            else:
                self.villain_turn(state, seat)

    def hero_turn(self, state: GameState, seat: int) -> None:
        decision = self.bot.decide(state)
        self.last_decision = decision
        print("\n" + "-" * 66)
        print(decision.report())
        print("-" * 66)
        while True:
            raw = prompt(f"your move [{decision.label}]: ")
            if not raw:
                state.apply(decision.action, seat)
                print(f"  hero: {decision.action}")
                return
            if self.handle_command(raw, state):
                continue
            action = parse_action(raw, state, seat)
            if action is None:
                print("  ! not an action -- try f / x / c / 'bet 5' / 'raise 12', or 'help'")
                continue
            if not state.is_legal(seat, action):
                legal = ", ".join(str(o) for o in state.legal_actions(seat))
                print(f"  ! illegal here.  legal: {legal}")
                continue
            state.apply(action, seat)
            print(f"  hero: {action}")
            return

    def villain_turn(self, state: GameState, seat: int) -> None:
        player = state.players[seat]
        owed = state.to_call(seat)
        hint = f"(owes {chips(owed)})" if owed > 0 else "(nothing to call)"
        while True:
            raw = prompt(f"{player.name} [{player.position}] {hint}: ")
            if not raw:
                continue          # a stray enter should not scold anyone
            if self.handle_command(raw, state):
                continue
            action = parse_action(raw, state, seat)
            if action is None:
                print("  ! f / x / c / 'bet 5' / 'raise 12' / allin, or 'help'")
                continue
            if not state.is_legal(seat, action):
                legal = ", ".join(str(o) for o in state.legal_actions(seat))
                print(f"  ! illegal here.  legal: {legal}")
                continue
            state.apply(action, seat)
            return

    def handle_command(self, raw: str, state: GameState) -> bool:
        """Handle a non-action command.  Returns True if it was one."""
        word = raw.strip().lower()
        if word in ("help", "?", "h"):
            print(HELP)
            return True
        if word in ("quit", "exit", "q"):
            raise SystemExit("bye")
        if word == "table":
            print(state.summary())
            return True
        if word == "why":
            if self.last_decision:
                print(self.last_decision.report())
            else:
                print("  (nothing decided yet this hand)")
            return True
        if word == "ranges":
            ranges = self.bot._villain_ranges(state)
            if not ranges:
                print("  (no live opponents)")
            for seat, hand_range in ranges.items():
                print(f"  {state.players[seat].name} [{state.players[seat].position}]: "
                      f"{hand_range.describe(16)}")
            return True
        if word == "reads":
            for name in self.names:
                if name != "HERO":
                    print("  " + self.book.get(name).describe())
            return True
        return False

    # ---------------------------------------------------------------- payout
    def settle(self, state: GameState, order: Sequence[int]) -> None:
        contesting = state.contesting_players()
        print()
        if len(contesting) == 1:
            winner = contesting[0]
            print(f"{winner.name} takes {chips(state.pot)} (everyone else folded)")
            winner.stack += state.pot
        else:
            hands = self.collect_showdown(state, contesting)
            self.award(state, hands)
        self.book.observe_hand(state)
        for seat, index in enumerate(order):
            self.stacks[index] = state.players[seat].stack
        print("\nstacks: " + "  ".join(
            f"{self.names[i]} {self.stacks[i]:.2f}" for i in range(len(self.names))))

    def collect_showdown(self, state: GameState, contesting) -> Dict[int, Optional[int]]:
        """Ask for the cards that got shown; unknown hands are treated as losers."""
        print("showdown.")
        hands: Dict[int, Optional[int]] = {}
        for player in contesting:
            if player.is_hero:
                hands[player.seat] = evaluate(player.hole + state.board)
                print(f"  hero: {describe_hand(hands[player.seat])}")
                continue
            cards = ask_cards(f"  {player.name}'s cards (enter to skip): ", 2, allow_blank=True)
            if cards:
                player.hole = cards
                hands[player.seat] = evaluate(cards + state.board)
                print(f"    {cards_pretty(cards)} -- {describe_hand(hands[player.seat])}")
            else:
                hands[player.seat] = None
        unknown = [seat for seat, score in hands.items()
                   if score is None and not state.players[seat].is_hero]
        if len(unknown) == len(hands) - 1:
            # Nobody showed: just ask who won rather than guessing.
            answer = prompt("  did hero win? [y/N] ", "n")
            if not answer.lower().startswith("y"):
                hands[unknown[0]] = WINNING_SCORE
        return hands

    def award(self, state: GameState, hands: Dict[int, Optional[int]]) -> None:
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m poker",
        description="A Texas Hold'em bot that plays by the book.  You feed it the "
                    "cards and the betting; it tells you what to do and why.")
    parser.add_argument("--players", type=int, default=6, help="players at the table (2-10)")
    parser.add_argument("--stack", type=float, default=100.0, help="starting stack in big blinds")
    parser.add_argument("--bb", type=float, default=1.0, help="big blind")
    parser.add_argument("--sb", type=float, default=0.0, help="small blind (default bb/2)")
    parser.add_argument("--ante", type=float, default=0.0, help="ante per player")
    parser.add_argument("--style", default="by-the-book", help="play style")
    parser.add_argument("--seed", type=int, default=None, help="seed for the mixed strategies")
    parser.add_argument("--trials", type=int, default=4000,
                        help="Monte-Carlo trials per decision (higher = slower, steadier)")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if not 2 <= args.players <= 10:
        print("players must be between 2 and 10", file=sys.stderr)
        return 2
    session = Session(args)
    try:
        session.play()
    except SystemExit as exit_signal:
        if exit_signal.code and isinstance(exit_signal.code, str):
            print(exit_signal.code)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
