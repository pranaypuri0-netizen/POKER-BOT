"""Equity: how often a holding wins, given what the opponents can hold.

Three jobs live here:

* :func:`hand_equity` -- hero's equity against one or more opponent ranges.
  Exact by enumeration when the remaining tree is small, Monte-Carlo otherwise.
* :func:`range_equity_map` -- every combo in a range scored against another
  range on a board.  This is what lets the bot ask "which part of villain's
  range can actually continue?" instead of guessing.
* :func:`hand_potential` -- how hero's equity is distributed over runouts,
  which separates made hands from draws with the same raw equity.
"""

from __future__ import annotations

import random
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from itertools import combinations
from typing import Dict, List, Sequence, Tuple

from .cards import FULL_DECK
from .evaluator import evaluate
from .ranges import Combo, HandRange, RangeSampler

DEFAULT_TRIALS = 8000
#: Enumerate rather than sample when the runout tree is at most this big.
EXACT_RUNOUT_LIMIT = 2000


@dataclass(frozen=True)
class EquityResult:
    win: float
    tie: float
    lose: float
    samples: int
    exact: bool

    @property
    def equity(self) -> float:
        return self.win + self.tie

    def __str__(self) -> str:
        kind = "exact" if self.exact else f"{self.samples:,} sims"
        return f"{self.equity * 100:.1f}% (win {self.win * 100:.1f} / tie {self.tie * 100:.1f}, {kind})"



# ---------------------------------------------------------------- score cache
# One decision ranks the same combos against the same boards over and over --
# once per candidate bet size, per narrowing step, per opponent.  Fixing the
# runouts per board (rather than redrawing them) means those calls can share
# both the runouts and the evaluated scores, which is worth an order of
# magnitude.  Fixed runouts also act as common random numbers: candidate
# actions are compared on the same futures, so the ranking between them is not
# shuffled by sampling noise.
_SCORE_CACHE: Dict[Tuple[int, ...], Dict[Combo, int]] = {}
_RUNOUT_CACHE: Dict[Tuple, List[Tuple[int, ...]]] = {}
_CACHE_LIMIT = 6000


def clear_caches() -> None:
    """Drop the memoised runouts and scores (between hands, or in tests)."""
    _SCORE_CACHE.clear()
    _RUNOUT_CACHE.clear()


def _fixed_runouts(board: Sequence[int], dead: Sequence[int], count: int) -> List[Tuple[int, ...]]:
    """A stable set of runouts for a board: enumerated when small, else sampled."""
    board = tuple(board)
    blocked = tuple(sorted(set(board) | set(dead)))
    to_come = 5 - len(board)
    if to_come <= 0:
        return [()]
    key = (board, blocked, count, to_come)
    cached = _RUNOUT_CACHE.get(key)
    if cached is not None:
        return cached
    deck = [c for c in FULL_DECK if c not in blocked]
    if to_come == 1:
        runouts = [(card,) for card in deck]
    else:
        local = random.Random(hash(key) & 0xFFFFFFFF)
        runouts = [tuple(local.sample(deck, to_come)) for _ in range(count)]
    if len(_RUNOUT_CACHE) > _CACHE_LIMIT:
        _RUNOUT_CACHE.clear()
    _RUNOUT_CACHE[key] = runouts
    return runouts


def _score_table(full_board: Sequence[int]) -> Dict[Combo, int]:
    key = tuple(full_board)
    table = _SCORE_CACHE.get(key)
    if table is None:
        if len(_SCORE_CACHE) > _CACHE_LIMIT:
            _SCORE_CACHE.clear()
        table = {}
        _SCORE_CACHE[key] = table
    return table


def _runouts(board: Sequence[int], dead: Sequence[int]) -> List[Tuple[int, ...]]:
    blocked = set(board) | set(dead)
    remaining = [c for c in FULL_DECK if c not in blocked]
    return list(combinations(remaining, 5 - len(board)))


def hand_equity(
    hero: Sequence[int],
    board: Sequence[int],
    villain_ranges: Sequence[HandRange],
    trials: int = DEFAULT_TRIALS,
    rng: random.Random | None = None,
) -> EquityResult:
    """Hero's share of the pot at showdown against ``villain_ranges``.

    Ties are split by the number of players sharing the pot, so ``equity`` is
    directly usable as "fraction of the pot hero gets".
    """
    rng = rng or random.Random()
    hero = list(hero)
    board = list(board)
    if not villain_ranges:
        raise ValueError("need at least one opponent range")

    samplers = [r.without_cards(hero + board).sampler() for r in villain_ranges]
    for index, sampler in enumerate(samplers):
        if not len(sampler):
            # Every combo is blocked -- treat that opponent as holding anything.
            samplers[index] = HandRange.full().without_cards(hero + board).sampler()

    # A single opponent on a late street is small enough to enumerate exactly.
    if len(samplers) == 1 and len(board) >= 4:
        runouts = _runouts(board, hero)
        if len(runouts) * max(1, len(samplers[0])) <= EXACT_RUNOUT_LIMIT * 60:
            return _exact_heads_up(hero, board, samplers[0], runouts)

    hero_mask = 0
    for card in hero:
        hero_mask |= 1 << card
    for card in board:
        hero_mask |= 1 << card

    blocked = set(hero) | set(board)
    deck = [c for c in FULL_DECK if c not in blocked]
    to_come = 5 - len(board)
    win = tie = 0.0
    sample = rng.sample
    for _ in range(trials):
        used = hero_mask
        villains: List[Combo] = []
        dead_draw = False
        for sampler in samplers:
            combo = sampler.sample(rng, used)
            if combo is None:
                dead_draw = True
                break
            used |= (1 << combo[0]) | (1 << combo[1])
            villains.append(combo)
        if dead_draw:
            continue
        if to_come:
            runout: List[int] = []
            while len(runout) < to_come:
                for card in sample(deck, to_come - len(runout)):
                    if not used >> card & 1:
                        used |= 1 << card
                        runout.append(card)
            full_board = board + runout
        else:
            full_board = board
        hero_score = evaluate(hero + full_board)
        best = hero_score
        sharers = 1
        for combo in villains:
            score = evaluate([combo[0], combo[1]] + full_board)
            if score > best:
                best = score
                sharers = 0
                break
            if score == best:
                sharers += 1
        if best == hero_score:
            if sharers == 1:
                win += 1.0
            else:
                tie += 1.0 / sharers
    total = float(trials)
    return EquityResult(win / total, tie / total, 1.0 - win / total - tie / total, trials, False)


def _exact_heads_up(
    hero: Sequence[int], board: Sequence[int], sampler: RangeSampler, runouts: List[Tuple[int, ...]]
) -> EquityResult:
    hero = list(hero)
    board = list(board)
    hero_mask = 0
    for card in hero + board:
        hero_mask |= 1 << card
    win = tie = total = 0.0
    for combo, mask in zip(sampler.combos, sampler.masks):
        if mask & hero_mask:
            continue
        weight = 1.0
        villain = [combo[0], combo[1]]
        for runout in runouts:
            if any(card in combo for card in runout):
                continue
            full = board + list(runout)
            hero_score = evaluate(hero + full)
            villain_score = evaluate(villain + full)
            total += weight
            if hero_score > villain_score:
                win += weight
            elif hero_score == villain_score:
                tie += weight
    if total == 0:
        return EquityResult(0.5, 0.0, 0.5, 0, True)
    return EquityResult(win / total, tie / total, 1.0 - (win + tie) / total, int(total), True)


def range_equity_map(
    subject: HandRange,
    opponent: HandRange,
    board: Sequence[int],
    dead: Sequence[int] = (),
    runout_samples: int = 40,
    rng: random.Random | None = None,
) -> Dict[Combo, float]:
    """Equity of each combo in ``subject`` against the whole ``opponent`` range.

    Shared runouts keep this cheap: per runout every combo on both sides is
    scored once, the opponent's scores are sorted, and each subject combo is
    placed with a binary search.  Card conflicts *between* the two ranges are
    ignored inside a runout (the standard approximation) -- the bias is a
    fraction of a percent and it buys two orders of magnitude of speed.
    """
    rng = rng or random.Random()
    board = list(board)
    blocked = set(board) | set(dead)
    subject_combos = [c for c in subject.combos() if c[0] not in blocked and c[1] not in blocked]
    opponent_combos = [c for c in opponent.combos() if c[0] not in blocked and c[1] not in blocked]
    if not subject_combos:
        return {}
    if not opponent_combos:
        return {combo: 1.0 for combo in subject_combos}

    opponent_weights = [opponent.weight_of(c) for c in opponent_combos]

    runouts = _fixed_runouts(board, dead, runout_samples)

    totals = {combo: 0.0 for combo in subject_combos}
    for runout in runouts:
        full = board + list(runout)
        table = _score_table(full)
        runout_set = set(runout)
        scored: List[Tuple[float, float]] = []
        live_weight = 0.0
        for combo, weight in zip(opponent_combos, opponent_weights):
            if combo[0] in runout_set or combo[1] in runout_set or weight <= 0:
                continue
            score = table.get(combo)
            if score is None:
                score = evaluate([combo[0], combo[1]] + full)
                table[combo] = score
            scored.append((score, weight))
            live_weight += weight
        if not scored:
            continue
        scored.sort()
        scores = [item[0] for item in scored]
        cumulative = [0.0]
        for _, weight in scored:
            cumulative.append(cumulative[-1] + weight)
        for combo in subject_combos:
            if combo[0] in runout_set or combo[1] in runout_set:
                totals[combo] += 0.5  # blocked runout: neutral, keeps scaling right
                continue
            score = table.get(combo)
            if score is None:
                score = evaluate([combo[0], combo[1]] + full)
                table[combo] = score
            beaten = cumulative[bisect_left(scores, score)]
            tied = cumulative[bisect_right(scores, score)] - beaten
            totals[combo] += (beaten + tied * 0.5) / live_weight
    count = float(len(runouts))
    return {combo: total / count for combo, total in totals.items()}


@dataclass(frozen=True)
class Potential:
    """How hero's equity is spread across runouts."""

    equity: float
    #: Share of runouts where hero ends up ahead at showdown.
    win_share: float
    #: Equity standard deviation across runouts -- high means draw-heavy.
    volatility: float
    #: Share of runouts where hero holds a hand at or near the top of the board.
    nut_share: float


def hand_potential(
    hero: Sequence[int],
    board: Sequence[int],
    opponent: HandRange,
    trials: int = 400,
    rng: random.Random | None = None,
) -> Potential:
    """Split hero's equity into "already good" versus "needs to improve"."""
    rng = rng or random.Random()
    hero = list(hero)
    board = list(board)
    blocked = set(hero) | set(board)
    opponent_combos = [c for c in opponent.combos() if c[0] not in blocked and c[1] not in blocked]
    if not opponent_combos:
        opponent_combos = [c for c in HandRange.full().combos()
                           if c[0] not in blocked and c[1] not in blocked]
    weights = [opponent.weight_of(c) or 1.0 for c in opponent_combos]
    deck = [c for c in FULL_DECK if c not in blocked]
    to_come = 5 - len(board)

    if to_come == 0:
        runouts: List[List[int]] = [[]]
    elif to_come == 1:
        runouts = [[card] for card in deck]
    else:
        runouts = [rng.sample(deck, to_come) for _ in range(min(trials, 120))]

    per_runout: List[float] = []
    nut_runouts = 0.0
    for runout in runouts:
        full = board + runout
        runout_set = set(runout)
        hero_score = evaluate(hero + full)
        beat = tie = live = 0.0
        best_villain = -1
        for combo, weight in zip(opponent_combos, weights):
            if combo[0] in runout_set or combo[1] in runout_set:
                continue
            score = evaluate([combo[0], combo[1]] + full)
            best_villain = max(best_villain, score)
            live += weight
            if hero_score > score:
                beat += weight
            elif hero_score == score:
                tie += weight
        if live <= 0:
            continue
        share = (beat + tie * 0.5) / live
        per_runout.append(share)
        if hero_score >= best_villain:
            nut_runouts += 1.0
    if not per_runout:
        return Potential(0.5, 0.5, 0.0, 0.0)
    mean = sum(per_runout) / len(per_runout)
    variance = sum((x - mean) ** 2 for x in per_runout) / len(per_runout)
    return Potential(
        equity=mean,
        win_share=sum(1 for x in per_runout if x > 0.5) / len(per_runout),
        volatility=variance ** 0.5,
        nut_share=nut_runouts / len(per_runout),
    )
