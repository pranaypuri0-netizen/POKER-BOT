"""Turning an action history into a range.

The bot never guesses "villain probably has a flush draw".  It starts from the
preflop chart their line implies and then, for every postflop action, keeps the
part of that range which taking the action makes sense with:

* facing a bet, a rational player continues with the hands that beat the pot
  odds they are being offered, and folds the rest -- so a call keeps the top
  ``MDF`` slice and a fold keeps nothing;
* a bet or raise is polarised -- the top of the range for value plus a slice of
  the bottom as bluffs, with the middle checking;
* a check keeps everything but down-weights the very top, because most players
  bet their strongest hands most of the time.

"Top" always means top *by equity against hero's own range on that board*, not
by some static hand ranking, which is what makes the inference board aware.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from .equity import range_equity_map
from .gamestate import (
    ActionKind, GameState, LoggedAction, PREFLOP, STREET_BOARD_CARDS,
)
from .opponent import PlayerModel, assign_preflop_range
from .ranges import Combo, HandRange

#: Runouts per narrowing step.  Enough to rank combos, cheap enough to do a
#: few times per decision.
NARROW_RUNOUTS = 20


@dataclass
class ActionContext:
    """One logged action plus the betting picture at the moment it happened."""

    entry: LoggedAction
    pot_before: float
    to_call: float
    #: The raise increment, i.e. how much pressure this action applied.
    bet_size: float

    @property
    def street(self) -> int:
        return self.entry.street

    @property
    def seat(self) -> int:
        return self.entry.seat

    @property
    def kind(self) -> ActionKind:
        return self.entry.action.kind

    @property
    def pot_odds(self) -> float:
        """Price the *next* player is offered by this action."""
        if self.bet_size <= 0:
            return 0.0
        return self.bet_size / (self.pot_before + 2 * self.bet_size)


def replay(state: GameState) -> List[ActionContext]:
    """Rebuild pot size and price for every action in the hand."""
    contexts: List[ActionContext] = []
    committed: Dict[int, float] = {p.seat: 0.0 for p in state.players}
    carried = 0.0
    current_street = PREFLOP
    current_bet = 0.0

    if state.ante:
        carried += state.ante * len(state.players)
    committed[0] = state.small_blind
    if len(state.players) > 1:
        committed[1] = state.big_blind
    current_bet = state.big_blind

    for entry in state.log:
        if entry.street != current_street:
            carried += sum(committed.values())
            committed = {seat: 0.0 for seat in committed}
            current_bet = 0.0
            current_street = entry.street
        pot_before = carried + sum(committed.values())
        owed = max(0.0, current_bet - committed[entry.seat])
        bet_size = 0.0
        action = entry.action
        if action.kind == ActionKind.CALL:
            committed[entry.seat] += owed
        elif action.kind in (ActionKind.BET, ActionKind.RAISE):
            bet_size = action.amount - current_bet
            committed[entry.seat] = action.amount
            current_bet = action.amount
        contexts.append(ActionContext(entry, pot_before, owed, bet_size))
    return contexts


def call_realization(bet: float, pot: float, street: int) -> float:
    """How much of its raw equity a hand that calls ``bet`` gets to keep.

    On the river the hand is turned face up and realises everything.  Earlier,
    a caller still has to get through the streets in front of it, and the
    bigger the bet the less of that equity survives -- which is exactly why a
    large bet folds out hands that appear to have the price.
    """
    streets_left = max(0, 3 - street)
    if streets_left <= 0:
        return 1.0
    size_ratio = bet / max(pot, 1e-9)
    return max(0.60, min(0.92, 0.90 - 0.18 * size_ratio))


# ------------------------------------------------------------------ slicing
def rank_combos(
    subject: HandRange,
    opponent: HandRange,
    board: Sequence[int],
    dead: Sequence[int] = (),
    rng: Optional[random.Random] = None,
) -> List[Tuple[Combo, float]]:
    """``subject``'s combos sorted by equity against ``opponent``, best first."""
    equities = range_equity_map(subject, opponent, board, dead=dead,
                                runout_samples=NARROW_RUNOUTS, rng=rng)
    return sorted(equities.items(), key=lambda item: -item[1])


def _weighted_slice(
    ranked: List[Tuple[Combo, float]],
    source: HandRange,
    start: float,
    end: float,
    weight: float = 1.0,
) -> HandRange:
    """Take the combos between two weight fractions of a ranked range."""
    total = sum(source.weight_of(combo) for combo, _ in ranked)
    if total <= 0:
        return HandRange()
    low, high = start * total, end * total
    result = HandRange()
    running = 0.0
    for combo, _ in ranked:
        combo_weight = source.weight_of(combo)
        if combo_weight <= 0:
            continue
        segment_start, segment_end = running, running + combo_weight
        running = segment_end
        overlap = min(segment_end, high) - max(segment_start, low)
        if overlap > 1e-12:
            result.weights[combo] = weight * overlap
    return result


def continuing_range(
    villain: HandRange,
    hero_range: HandRange,
    board: Sequence[int],
    price: float,
    mdf: float = 1.0,
    dead: Sequence[int] = (),
    fold_bias: float = 0.0,
    realization: float = 1.0,
    rng: Optional[random.Random] = None,
) -> HandRange:
    """The part of ``villain`` that continues against a bet.

    Two constraints decide how much of a range keeps playing, and the binding
    one is whichever is smaller:

    * **pot odds** -- a hand needs ``price`` equity (bet / (pot + 2*bet)) to call
      profitably, so a range full of air simply cannot continue;
    * **minimum defence frequency** -- against a bet of ``b`` into ``p`` a player
      only has to defend ``p / (p + b)`` of their range to stop the bet printing
      automatically.  Defending much more than that against a big bet is how
      players lose money, so the model does not assume it.

    ``realization`` is how much of its raw equity a calling hand can expect to
    keep: calling out of position with two streets still to play is not the same
    as turning a hand face up on the river, so the equity a hand needs to call
    is ``price / realization``, not ``price``.  This is why big bets fold out
    hands that look, on paper, like they had the odds.

    Whichever fraction is smaller is taken off the *top* of the range, ranked by
    equity against what hero's line represents, so the read stays board aware.
    """
    ranked = rank_combos(villain, hero_range, board, dead, rng)
    if not ranked:
        return HandRange()
    total = sum(villain.weight_of(combo) for combo, _ in ranked)
    if total <= 0:
        return HandRange()

    threshold = max(0.0, min(0.95, price / max(0.35, realization)))
    priced_in = sum(villain.weight_of(combo) for combo, equity in ranked if equity >= threshold)
    fraction_by_price = priced_in / total
    # A touch of slack above MDF: real ranges defend the hands sitting on the line.
    fraction = min(fraction_by_price, mdf * 1.05)
    fraction *= max(0.35, 1.0 - fold_bias)
    fraction = max(0.02, min(1.0, fraction))

    # The cut is softened symmetrically around the target -- hands either side
    # of the line continue half the time -- so blurring it does not quietly
    # widen the range the way a one-sided band would.
    kept = HandRange()
    running = 0.0
    hard_stop = fraction * 0.9 * total
    soft_stop = min(1.0, fraction * 1.1) * total
    for combo, _ in ranked:
        weight = villain.weight_of(combo)
        if weight <= 0:
            continue
        start, end = running, running + weight
        running = end
        if end <= hard_stop:
            kept.weights[combo] = weight
        elif start < soft_stop:
            # Hands straddling the line are indifferent: they continue sometimes.
            span = min(end, soft_stop) - start
            inside = max(0.0, min(end, hard_stop) - start)
            kept.weights[combo] = inside + (span - inside) * 0.5
        else:
            break
    return kept


def polarized_range(
    villain: HandRange,
    hero_range: HandRange,
    board: Sequence[int],
    value_fraction: float,
    bluff_fraction: float,
    dead: Sequence[int] = (),
    rng: Optional[random.Random] = None,
) -> HandRange:
    """A betting range: the top ``value_fraction`` plus the bottom ``bluff_fraction``."""
    ranked = rank_combos(villain, hero_range, board, dead, rng)
    if not ranked:
        return HandRange()
    value = _weighted_slice(ranked, villain, 0.0, min(1.0, value_fraction))
    bluffs = _weighted_slice(ranked, villain, max(0.0, 1.0 - bluff_fraction), 1.0)
    return value.union(bluffs)


def checking_range(
    villain: HandRange,
    hero_range: HandRange,
    board: Sequence[int],
    bet_fraction: float,
    dead: Sequence[int] = (),
    rng: Optional[random.Random] = None,
) -> HandRange:
    """What is left after a player checks: the middle, plus a slow-played top."""
    ranked = rank_combos(villain, hero_range, board, dead, rng)
    if not ranked:
        return villain.copy()
    result = HandRange()
    total = sum(villain.weight_of(c) for c, _ in ranked) or 1.0
    running = 0.0
    for combo, _ in ranked:
        weight = villain.weight_of(combo)
        if weight <= 0:
            continue
        position = running / total
        running += weight
        if position < bet_fraction * 0.75:
            result.weights[combo] = weight * 0.35   # traps and slowplays
        else:
            result.weights[combo] = weight
    return result


# ------------------------------------------------------------- full inference
def infer_range(
    state: GameState,
    seat: int,
    hero_range: HandRange,
    model: Optional[PlayerModel] = None,
    dead: Sequence[int] = (),
    rng: Optional[random.Random] = None,
) -> HandRange:
    """Villain's current range, from their preflop line and every action since."""
    rng = rng or random.Random()
    villain = assign_preflop_range(state, seat, model).without_cards(dead)
    contexts = replay(state)
    fold_bias = model.fold_bias() if model else 0.0
    aggression = 1.0
    if model and model.aggression_factor:
        aggression = max(0.6, min(1.8, model.aggression_factor / 1.6))

    for context in contexts:
        if context.street == PREFLOP or context.seat != seat:
            continue
        board = list(state.board[: STREET_BOARD_CARDS[context.street]])
        if len(board) < 3:
            continue
        hero_slice = hero_range.without_cards(board + list(dead))
        kind = context.kind
        if kind == ActionKind.FOLD:
            return HandRange()
        if kind == ActionKind.CHECK:
            villain = checking_range(villain, hero_slice, board,
                                     bet_fraction=0.55 * aggression, dead=dead, rng=rng)
        elif kind == ActionKind.CALL:
            bet = context.to_call
            price = bet / (context.pot_before + 2 * bet) if bet else 0.0
            mdf = context.pot_before / (context.pot_before + bet) if bet else 1.0
            villain = continuing_range(villain, hero_slice, board, price, mdf=mdf, dead=dead,
                                       fold_bias=fold_bias,
                                       realization=call_realization(bet, context.pot_before,
                                                                    context.street),
                                       rng=rng)
        elif kind.is_aggressive:
            size_ratio = context.bet_size / max(context.pot_before, 1e-9)
            # Bigger bets are more polarised: more nuts, more air, less middle.
            value_fraction = max(0.12, min(0.60, 0.45 / max(0.4, size_ratio) * 0.55)) * aggression
            bluff_fraction = min(0.45, value_fraction * (0.55 + 0.45 * min(1.5, size_ratio)))
            if kind == ActionKind.RAISE and context.to_call > 0:
                value_fraction *= 0.55   # raising into a bet is much stronger
                bluff_fraction *= 0.65
            villain = polarized_range(villain, hero_slice, board, value_fraction,
                                      bluff_fraction, dead=dead, rng=rng)
        if not villain:
            break
    return villain.without_cards(dead)
