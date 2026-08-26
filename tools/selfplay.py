"""Play the bot against scripted opponents and report the win rate.

This is the end-to-end check: it deals real cards, runs the full betting
engine, and settles pots, so anything wrong with the rules, the ranges or the
decision engine shows up as a losing win rate or a crash.

    python3 tools/selfplay.py --hands 300 --players 6 --opponent station

Opponent types:
    station   calls anything, never folds, never raises
    nit       plays the top 10% and folds without top pair or better
    maniac    raises and bluffs constantly
    random    picks uniformly among legal actions
    mixed     one of each around the table
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from poker.board import MEDIUM_PAIR, TWO_PAIR_PLUS, analyze_hand  # noqa: E402
from poker.cards import FULL_DECK  # noqa: E402
from poker.evaluator import evaluate  # noqa: E402
from poker.gamestate import (  # noqa: E402
    Action, ActionKind, FLOP, GameState, RIVER, STREET_BOARD_CARDS, TURN,
)
from poker.opponent import OpponentBook  # noqa: E402
from poker.ranges import HandRange  # noqa: E402
from poker.strategy.base import get_style  # noqa: E402
from poker.gamestate import position_names  # noqa: E402
from poker.strategy.by_the_book import ByTheBookStrategy  # noqa: E402

POSITIONS = {n: position_names(n) for n in range(2, 11)}

STREETS = [FLOP, TURN, RIVER]
TOP_TEN = HandRange.parse("top 10%")
TOP_THIRTY = HandRange.parse("top 30%")


def station(state: GameState, seat: int, rng: random.Random) -> Action:
    if state.to_call(seat) > 0:
        return Action(ActionKind.CALL)
    return Action(ActionKind.CHECK)


def nit(state: GameState, seat: int, rng: random.Random) -> Action:
    player = state.players[seat]
    combo = tuple(sorted(player.hole))
    owed = state.to_call(seat)
    if state.street == 0:
        if TOP_TEN.weight_of(combo) > 0:
            if state.current_bet <= state.big_blind:
                return Action(ActionKind.RAISE, min(state.big_blind * 3,
                                                    player.committed + player.stack))
            return Action(ActionKind.CALL)
        return Action(ActionKind.FOLD) if owed > 0 else Action(ActionKind.CHECK)
    analysis = analyze_hand(player.hole, state.board)
    if analysis.bucket >= TWO_PAIR_PLUS:
        target = min(player.committed + player.stack, state.current_bet + max(state.pot * 0.6, state.big_blind))
        kind = ActionKind.RAISE if state.current_bet > 0 else ActionKind.BET
        if state.is_legal(seat, Action(kind, target)):
            return Action(kind, target)
    if owed > 0:
        return Action(ActionKind.CALL) if analysis.bucket >= MEDIUM_PAIR else Action(ActionKind.FOLD)
    return Action(ActionKind.CHECK)


def maniac(state: GameState, seat: int, rng: random.Random) -> Action:
    player = state.players[seat]
    owed = state.to_call(seat)
    if rng.random() < 0.45:
        target = state.current_bet + max(state.pot * 0.75, state.big_blind * 2)
        target = min(target, player.committed + player.stack)
        kind = ActionKind.RAISE if state.current_bet > 0 else ActionKind.BET
        if state.is_legal(seat, Action(kind, target)):
            return Action(kind, target)
    if owed > 0:
        combo = tuple(sorted(player.hole))
        if state.street == 0 and TOP_THIRTY.weight_of(combo) <= 0 and owed > state.big_blind * 4:
            return Action(ActionKind.FOLD)
        return Action(ActionKind.CALL)
    return Action(ActionKind.CHECK)


def random_bot(state: GameState, seat: int, rng: random.Random) -> Action:
    options = state.legal_actions(seat)
    option = rng.choice(options)
    if option.kind in (ActionKind.BET, ActionKind.RAISE):
        span = option.max_amount - option.min_amount
        return Action(option.kind, option.min_amount + rng.random() * span * 0.35)
    return Action(option.kind)


OPPONENTS = {"station": station, "nit": nit, "maniac": maniac, "random": random_bot}


def play_hand(bot, policies, stacks, blinds, hero_index, rng, book=None,
              button_offset: int = 0) -> List[float]:
    count = len(stacks)
    # Rotate the seating each hand so hero plays every position in turn --
    # without this the bot only ever gets measured from the small blind.
    order = [(button_offset + i) % count for i in range(count)]
    names = [f"P{i}" for i in order]
    seat_stacks = [stacks[i] for i in order]
    hero_seat = order.index(hero_index)
    state = GameState(seat_stacks, blinds[0], blinds[1], names=names, hero_seat=hero_seat)

    deck = FULL_DECK[:]
    rng.shuffle(deck)
    for player in state.players:
        player.hole = [deck.pop(), deck.pop()]

    def act_out(state: GameState) -> None:
        guard = 0
        while state.to_act is not None and not state.hand_over:
            guard += 1
            if guard > 400:
                raise RuntimeError("betting round did not terminate")
            seat = state.to_act
            if state.players[seat].is_hero:
                action = bot.decide(state).action
            else:
                action = policies[order[seat]](state, seat, rng)
            if not state.is_legal(seat, action):
                action = (Action(ActionKind.CHECK) if state.to_call(seat) <= 0
                          else Action(ActionKind.FOLD))
            state.apply(action, seat)

    act_out(state)
    for street in STREETS:
        if state.hand_over or len(state.contesting_players()) <= 1:
            break
        need = STREET_BOARD_CARDS[street] - len(state.board)
        state.start_street(street, [deck.pop() for _ in range(need)])
        if len(state.active_players()) > 1:
            act_out(state)

    contesting = state.contesting_players()
    if len(contesting) == 1:
        contesting[0].stack += state.pot
    else:
        while len(state.board) < 5:
            state.board.append(deck.pop())
        scores = {p.seat: evaluate(p.hole + state.board) for p in contesting}
        for pot in state.side_pots():
            eligible = [s for s in pot["eligible"] if s in scores]
            if not eligible:
                continue
            best = max(scores[s] for s in eligible)
            winners = [s for s in eligible if scores[s] == best]
            for seat in winners:
                state.players[seat].stack += pot["amount"] / len(winners)
    if book is not None:
        book.observe_hand(state)
    for seat, index in enumerate(order):
        stacks[index] = state.players[seat].stack
    return stacks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hands", type=int, default=200)
    parser.add_argument("--players", type=int, default=6)
    parser.add_argument("--opponent", default="station", choices=list(OPPONENTS) + ["mixed"])
    parser.add_argument("--stack", type=float, default=100.0)
    parser.add_argument("--trials", type=int, default=500)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--by-position", action="store_true",
                        help="break the win rate down by hero's seat")
    parser.add_argument("--style", default="by-the-book")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    book = OpponentBook()
    bot = ByTheBookStrategy(get_style(args.style), book, rng, trials=args.trials)
    if args.opponent == "mixed":
        names = list(OPPONENTS)
        policies = {i: OPPONENTS[names[(i - 1) % len(names)]] for i in range(args.players)}
    else:
        policies = {i: OPPONENTS[args.opponent] for i in range(args.players)}

    stacks = [args.stack] * args.players
    profit = 0.0
    history: List[float] = []
    positions: Dict[str, List[float]] = {}
    for hand in range(1, args.hands + 1):
        before = stacks[0]
        # hero sits at the seat whose rotated index lands on 0
        seat_name = POSITIONS[args.players][(-(hand % args.players)) % args.players]
        stacks = play_hand(bot, policies, stacks, (0.5, 1.0), 0, rng, book,
                           button_offset=hand % args.players)
        profit += stacks[0] - before
        history.append(stacks[0] - before)
        positions.setdefault(seat_name, []).append(stacks[0] - before)
        # Reset to even stacks so one cooler does not distort the sample.
        stacks = [args.stack] * args.players
        if hand % 25 == 0:
            print(f"  {hand:5d} hands  {profit:+9.1f}bb  ({profit / hand * 100:+7.1f} bb/100)",
                  flush=True)
    mean = profit / args.hands
    variance = sum((x - mean) ** 2 for x in history) / max(1, args.hands - 1)
    stderr = (variance / args.hands) ** 0.5
    print(f"\nvs {args.opponent}, {args.players}-handed, {args.hands} hands")
    print(f"  win rate {mean * 100:+.1f} bb/100  (+/- {stderr * 100 * 1.96:.1f} at 95%)")
    if args.by_position:
        for name, values in sorted(positions.items(),
                                   key=lambda item: -sum(item[1]) / len(item[1])):
            average = sum(values) / len(values)
            print(f"    {name:7s} n={len(values):5d}  {average * 100:+8.1f} bb/100")
    for name in sorted(book.models):
        print("  read: " + book.get(name).describe())


if __name__ == "__main__":
    main()
