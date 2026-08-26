"""The expected-value engine shared by every play style.

Postflop the bot does not consult a rule table.  For each action it could take
it builds the opponent's response -- how much of their range folds at the price
being laid, what the rest of it looks like, and what hero's equity is against
*that* -- and prices the action out in chips:

    EV(bet b) = P(fold) * pot
              + P(call) * (equity_vs_callers * (pot + 2b) - b)
              + P(raise) * EV(best response to the raise)

Calls are priced against pot odds with equity realisation and implied odds
folded in.  The style profile only shifts thresholds and sizes; the arithmetic
below is the same for all of them.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from itertools import product
from typing import Dict, List, Optional, Sequence, Tuple

from ..board import AIR, HandAnalysis, MONSTER, TWO_PAIR_PLUS, analyze_board, analyze_hand
from ..equity import hand_equity, hand_potential
from ..gamestate import Action, ActionKind, GameState
from ..equity import range_equity_map
from ..modeling import call_realization, continuing_range, polarized_range, rank_combos
from ..ranges import HandRange
from .base import StyleProfile

#: Bet sizes considered, as a fraction of the pot.
BET_SIZES = (0.33, 0.55, 0.80, 1.25)
#: Raise sizes considered, as a multiple of the bet being faced.
RAISE_MULTIPLES = (2.6, 3.5)
#: Monte-Carlo trials for the equity numbers that drive a decision.
DECISION_TRIALS = 4000


@dataclass
class Situation:
    """Everything the engine needs, gathered once per decision."""

    state: GameState
    hole: List[int]
    board: List[int]
    pot: float
    to_call: float
    stack: float
    effective: float
    in_position: bool
    villains: List[int]
    villain_ranges: Dict[int, HandRange]
    hero_range: HandRange
    equity: float
    analysis: HandAnalysis
    rng: random.Random
    #: How much hero's whole range beats the opponents' on this board, as an
    #: edge over 50%.  Positive means the board favours hero, which is what
    #: makes betting a wide range -- air included -- correct.
    range_advantage: float = 0.0

    @property
    def spr(self) -> float:
        return self.effective / self.pot if self.pot > 0 else float("inf")

    @property
    def streets_left(self) -> int:
        return max(0, 3 - self.state.street)

    @property
    def multiway(self) -> bool:
        return len(self.villains) > 1


# ---------------------------------------------------------------- realisation
def equity_realization(situation: Situation) -> float:
    """How much of raw equity hero actually gets to keep.

    Raw equity assumes the hand runs to showdown for free.  It never does:
    position, stack depth and whether the hand can stand pressure all change how
    much of it survives.
    """
    if situation.streets_left == 0:
        return 1.0
    factor = 1.0
    factor *= 1.04 if situation.in_position else 0.92
    analysis = situation.analysis
    if analysis.has_draw and not analysis.is_made:
        factor *= 1.03 if situation.spr > 2 else 0.97  # draws need depth to pay
    if analysis.bucket == AIR and not analysis.has_draw:
        factor *= 0.80                                  # air rarely gets there
    elif analysis.bucket >= TWO_PAIR_PLUS:
        factor *= 1.02
    if situation.multiway:
        factor *= 0.94
    if situation.spr < 1.0:
        factor = 1.0 + (factor - 1.0) * 0.4             # short: little left to lose
    return max(0.78, min(1.10, factor))


def implied_odds_bonus(situation: Situation, profile: StyleProfile, call_amount: float) -> float:
    """Extra chips a draw expects to win on later streets when it gets there."""
    analysis = situation.analysis
    if situation.streets_left == 0 or analysis.is_made or analysis.outs < 6:
        return 0.0
    remaining = situation.effective - call_amount
    if remaining <= 0:
        return 0.0
    hit_chance = min(0.45, analysis.outs / 47.0 * situation.streets_left)
    collected = min(remaining, situation.pot * (0.55 if situation.in_position else 0.35))
    disguise = 1.0 if analysis.open_ended or analysis.gutshot else 0.7  # flushes are obvious
    return hit_chance * collected * disguise * 0.55 * profile.implied_odds_trust


def reverse_implied_penalty(situation: Situation, call_amount: float) -> float:
    """Cost of calling with a hand that wins small pots and loses big ones."""
    analysis = situation.analysis
    if situation.streets_left == 0 or analysis.bucket >= TWO_PAIR_PLUS:
        return 0.0
    if analysis.is_made and not analysis.has_draw:
        exposure = min(situation.effective - call_amount, situation.pot * 0.5)
        return max(0.0, exposure) * (0.10 if situation.in_position else 0.16)
    return 0.0


# ------------------------------------------------------------- response model
@dataclass
class Response:
    """How one opponent reacts to a given bet."""

    fold: float
    call: float
    raise_: float
    calling_range: HandRange
    raising_range: HandRange


def representing_range(
    situation: Situation,
    bet: float,
    pot_before: float,
    is_raise: bool,
    base: Optional[HandRange] = None,
    call_amount: Optional[float] = None,
) -> HandRange:
    """The range hero's own bet credibly represents at *this* size.

    Built the way a balanced range actually is, rather than as an arbitrary
    slice:

    * the **value** half is the hands that genuinely beat what the opponents
      hold, narrowed further for bigger sizes (only the top of a range bets big);
    * the **bluff** half is capped at ``value * a / (1 - a)`` where ``a`` is the
      price the bet lays.  That is the most bluffing a size can support -- go
      past it and the opponent profits by calling.

    Modelling this honestly is what stops the engine from imagining a
    bluff-heavy overbet range it does not have, and then "getting value" from
    opponents who would never have called.
    """
    hero_range = base if base is not None else situation.hero_range
    if not hero_range:
        return HandRange.parse("top 25%")
    villain_pool = HandRange()
    for candidate in situation.villain_ranges.values():
        villain_pool = villain_pool.union(candidate)
    if not villain_pool:
        villain_pool = HandRange.parse("top 40%")

    dead = situation.hole + situation.board
    ranked = rank_combos(hero_range, villain_pool, situation.board, dead, situation.rng)
    if not ranked:
        return hero_range

    total = sum(hero_range.weight_of(combo) for combo, _ in ranked) or 1.0
    size_ratio = bet / max(pot_before, 1e-9)
    # Bigger bets are made by narrower value ranges; raising narrows it further.
    value_cap = max(0.08, min(0.50, 0.30 / max(0.5, size_ratio)))
    if is_raise:
        value_cap *= 0.6

    represented = HandRange()
    value_weight = 0.0
    for combo, equity in ranked:
        weight = hero_range.weight_of(combo)
        if weight <= 0 or equity < 0.55:
            break
        if value_weight + weight > value_cap * total:
            weight = max(0.0, value_cap * total - value_weight)
            if weight <= 1e-9:
                break
        represented.weights[combo] = weight
        value_weight += weight

    call = bet if call_amount is None else max(0.0, call_amount)
    offered = pot_before + bet
    alpha = call / (offered + call) if call > 0 else 0.0
    budget = value_weight * alpha / max(1e-9, 1.0 - alpha) * 0.9
    spent = 0.0
    for combo, _ in reversed(ranked):
        if spent >= budget:
            break
        weight = min(hero_range.weight_of(combo), budget - spent)
        if weight <= 1e-9:
            continue
        represented.weights[combo] = represented.weights.get(combo, 0.0) + weight
        spent += weight
    if not represented:
        # No value hands at all at this size: the bet is pure bluff, and the
        # response model should treat it that way.
        for combo, _ in reversed(ranked[: max(1, len(ranked) // 10)]):
            represented.weights[combo] = hero_range.weight_of(combo)
    return represented


def model_response(
    situation: Situation,
    seat: int,
    bet: float,
    pot_before: float,
    fold_bias: float = 0.0,
    hero_betting_range: Optional[HandRange] = None,
    call_amount: Optional[float] = None,
) -> Response:
    """Split an opponent's range into folds, calls and raises against ``bet``.

    ``bet`` is what hero puts in; ``call_amount`` is what *this* opponent has to
    put in to see it, which is smaller when they already have chips in the pot.
    Pricing a raise off hero's total instead of the opponent's actual call is
    the classic way to talk yourself into a bad raise.
    """
    villain = situation.villain_ranges[seat]
    if not villain:
        return Response(1.0, 0.0, 0.0, HandRange(), HandRange())
    call = bet if call_amount is None else max(0.0, call_amount)
    offered = pot_before + bet          # the pot villain is being offered
    # Villain's price to call, and the share of their range they have to defend
    # so that hero's bluffs -- which risk ``bet`` to win ``pot_before`` -- do not
    # print automatically.
    price = call / (offered + call) if call > 0 else 0.0
    mdf = pot_before / (pot_before + bet) if bet > 0 else 1.0
    hero_range = hero_betting_range if hero_betting_range is not None else situation.hero_range
    dead = situation.hole + situation.board
    total = villain.total_weight() or 1.0

    realization = call_realization(bet, pot_before, situation.state.street)
    continuing = continuing_range(villain, hero_range, situation.board, price, mdf=mdf,
                                  dead=dead, fold_bias=fold_bias, realization=realization,
                                  rng=situation.rng)

    # --- can hero's range actually support a bet this big? ------------------
    # At a bet of b into p a balanced range can carry bluffs equal to
    # value * b/(p+b).  Carrying more than that means the bet is over-bluffed,
    # and the opponent may profitably defend past the minimum defence
    # frequency -- though never past what the pot odds justify, so a hand with
    # no equity still folds however bluffy hero's range is.
    if call > 0 and continuing and hero_range:
        support = range_support(situation, hero_range, continuing, call, offered)
        if support < 0.95:
            relaxed = min(1.0, mdf / max(0.15, support))
            continuing = continuing_range(villain, hero_range, situation.board, price,
                                          mdf=relaxed, dead=dead, fold_bias=fold_bias,
                                          realization=realization, rng=situation.rng)

    continue_weight = continuing.total_weight()
    fold = max(0.0, min(0.97, 1.0 - continue_weight / total))

    # The very top of a continuing range raises rather than calls.
    raising = HandRange()
    if continuing and call > 0:
        raising = polarized_range(continuing, hero_range, situation.board,
                                  value_fraction=0.16, bluff_fraction=0.16 * 0.35,
                                  dead=dead, rng=situation.rng)
    raise_weight = raising.total_weight()
    calling = HandRange({c: w - raising.weight_of(c) for c, w in continuing.weights.items()
                         if w - raising.weight_of(c) > 1e-9})
    call_p = max(0.0, calling.total_weight() / total)
    raise_p = max(0.0, raise_weight / total)
    return Response(fold, call_p, raise_p, calling, raising)


def range_support(
    situation: Situation,
    hero_range: HandRange,
    continuing: HandRange,
    bet: float,
    pot_before: float,
) -> float:
    """How credible a bet of ``bet`` into ``pot_before`` is, in ``[0, 1]``.

    1.0 means hero's range holds enough value hands to bluff at this size at a
    balanced frequency.  Below that the bet is over-bluffed for its size, and
    the opponent should fold proportionally less often.
    """
    if not hero_range or not continuing:
        return 1.0
    equities = range_equity_map(hero_range, continuing, situation.board,
                                dead=situation.hole + situation.board,
                                runout_samples=16, rng=situation.rng)
    if not equities:
        return 1.0
    value_weight = 0.0
    bluff_weight = 0.0
    for combo, equity in equities.items():
        weight = hero_range.weight_of(combo)
        if equity >= 0.55:
            value_weight += weight
        else:
            bluff_weight += weight
    if bluff_weight <= 1e-9:
        return 1.0
    alpha = bet / (pot_before + bet)
    supportable = value_weight * alpha / max(1e-9, 1.0 - alpha)
    return max(0.0, min(1.0, supportable / bluff_weight))


def _equity_against(situation: Situation, ranges: Sequence[HandRange], trials: int) -> float:
    live = [r for r in ranges if r]
    if not live:
        return 1.0
    result = hand_equity(situation.hole, situation.board, live, trials=trials, rng=situation.rng)
    return result.equity


# ------------------------------------------------------------------- pricing
def ev_of_bet(
    situation: Situation,
    bet: float,
    profile: StyleProfile,
    fold_biases: Dict[int, float],
    hero_betting_range: Optional[HandRange] = None,
    trials: int = DECISION_TRIALS // 2,
) -> Tuple[float, Dict[str, float]]:
    """EV of putting ``bet`` more chips in, as a bet or as a raise."""
    state = situation.state
    pot = situation.pot
    is_raise = situation.to_call > 0
    hero_total = state.hero.committed + bet
    calls_owed = {seat: max(0.0, min(hero_total - state.players[seat].committed,
                                     state.players[seat].stack))
                  for seat in situation.villains}
    represented = representing_range(situation, bet, pot, is_raise, hero_betting_range,
                                     call_amount=min(calls_owed.values(), default=bet))
    responses = {
        seat: model_response(situation, seat, bet, pot,
                             fold_biases.get(seat, 0.0), represented,
                             call_amount=calls_owed[seat])
        for seat in situation.villains
    }

    # Enumerate which opponents continue.  Two or three opponents is eight
    # branches at worst -- cheap, and much better than assuming they act alike.
    seats = list(responses)
    branches: List[Tuple[float, List[HandRange], bool, float]] = []
    if len(seats) <= 3:
        for combo in product(("fold", "call", "raise"), repeat=len(seats)):
            probability = 1.0
            callers: List[HandRange] = []
            raised = False
            extra_in = 0.0
            for seat, outcome in zip(seats, combo):
                response = responses[seat]
                if outcome == "fold":
                    probability *= response.fold
                elif outcome == "call":
                    probability *= response.call
                    callers.append(response.calling_range)
                    extra_in += calls_owed[seat]
                else:
                    probability *= response.raise_
                    callers.append(response.raising_range)
                    extra_in += calls_owed[seat]
                    raised = True
            if probability > 1e-4:
                branches.append((probability, callers, raised, extra_in))
    else:
        fold_all = 1.0
        for response in responses.values():
            fold_all *= response.fold
        branches.append((fold_all, [], False, 0.0))
        branches.append((1.0 - fold_all, [responses[s].calling_range for s in seats],
                         False, sum(calls_owed.values())))

    ev = 0.0
    fold_probability = 0.0
    called_equity_sum = 0.0
    called_weight = 0.0
    for probability, callers, raised, extra_in in branches:
        if not callers:
            fold_probability += probability
            ev += probability * pot
            continue
        equity = _equity_against(situation, callers, trials)
        if raised:
            # Villain raises; hero either folds or continues, whichever is better.
            raise_to = bet * 3.0
            extra = max(0.0, min(raise_to - bet, situation.effective - bet))
            final_pot = pot + bet + extra_in + 2 * extra
            call_branch = equity * final_pot - bet - extra
            ev += probability * max(-bet, call_branch)
        else:
            final_pot = pot + bet + extra_in
            realization = equity_realization(situation) if situation.streets_left else 1.0
            # Chips still behind are worth something: an edge over the calling
            # range keeps paying on later streets.  Without this the engine
            # would rather shove now than bet small and keep worse hands in.
            behind = max(0.0, situation.effective - bet)
            future = 0.0
            if behind > 0 and situation.streets_left > 0:
                extra = min(behind, final_pot * 0.65 * situation.streets_left)
                future = extra * (2.0 * equity - 1.0) * 0.5
            ev += probability * (equity * realization * final_pot - bet + future)
            called_equity_sum += probability * equity
            called_weight += probability
    detail = {
        "bet": bet,
        "fold_equity": fold_probability,
        "mdf": pot / (pot + bet) if bet > 0 else 1.0,
        "hero_total": hero_total,
        "equity_when_called": called_equity_sum / called_weight if called_weight else 0.0,
        "pot": pot,
    }
    return ev, detail


def ev_of_call(situation: Situation, profile: StyleProfile,
               trials: int = DECISION_TRIALS) -> Tuple[float, Dict[str, float]]:
    """EV of calling the current bet, with realisation and implied odds."""
    call_amount = min(situation.to_call, situation.stack)
    pot_after = situation.pot + call_amount
    # Hero only reaches showdown against hands that were willing to bet.
    equity = _equity_against(situation, list(situation.villain_ranges.values()), trials)
    realization = equity_realization(situation)
    raw = equity * realization * pot_after - call_amount
    implied = implied_odds_bonus(situation, profile, call_amount)
    reverse = reverse_implied_penalty(situation, call_amount)
    required = call_amount / pot_after if pot_after else 1.0
    return raw + implied - reverse, {
        "call": call_amount,
        "equity": equity,
        "required_equity": required,
        "realization": realization,
        "implied_odds": implied,
        "reverse_implied": -reverse,
    }


def ev_of_check(situation: Situation,
                trials: int = DECISION_TRIALS) -> Tuple[float, Dict[str, float]]:
    """EV of checking: hero's realised share of the pot as it stands."""
    equity = _equity_against(situation, list(situation.villain_ranges.values()), trials)
    realization = equity_realization(situation)
    # Checking does not win the pot outright, but it does keep hero's share of
    # it alive at no cost -- and it keeps a weak hand out of a raise.
    return equity * realization * situation.pot, {
        "equity": equity,
        "realization": realization,
        "pot": situation.pot,
    }


# --------------------------------------------------------------- bluff choice
def bluff_quality(situation: Situation) -> float:
    """0..1 -- how good a bluffing candidate hero's hand is.

    Good bluffs have outs when called, block the hands that continue, and have
    no showdown value to give up.  Bad bluffs are the ones that could have won
    by checking.
    """
    analysis = situation.analysis
    score = 0.0
    if analysis.flush_draw:
        score += 0.45 if not analysis.nut_flush_draw else 0.55
    if analysis.open_ended:
        score += 0.40
    elif analysis.gutshot:
        score += 0.22
    if analysis.backdoor_flush:
        score += 0.12
    if analysis.backdoor_straight:
        score += 0.06
    score += 0.10 * len(analysis.blockers)
    if analysis.overcards == 2:
        score += 0.10
    if analysis.is_made:
        score -= 0.35  # showdown value: betting turns it into a bluff for nothing
    # On a board that hits hero's range much harder than the opponent's, the
    # whole range gets to bet -- that is what a range advantage buys.
    score += max(0.0, situation.range_advantage) * 1.2
    return max(0.0, min(1.0, score))


def balanced_bluff_frequency(bet: float, pot: float) -> float:
    """The bluff-to-value ratio that makes a bluff-catcher indifferent."""
    if bet <= 0:
        return 0.0
    return bet / (pot + bet)


def required_bluff_success(bet: float, pot: float) -> float:
    """How often a bluff of this size has to work just to break even."""
    if bet <= 0:
        return 0.0
    return bet / (pot + bet)


#: An all-in is only a real option while it is within this multiple of the pot.
#: Beyond it a shove is not a bet anyone makes -- it is a way of folding out
#: every hand you beat -- so it is left out of the grid entirely.
MAX_SHOVE_POT_RATIO = 2.5


def candidate_bet_sizes(situation: Situation, profile: StyleProfile) -> List[float]:
    """Legal bet sizes worth pricing, as chips hero puts in on top of a call.

    A grid of pot fractions, plus the all-in when the stacks are shallow enough
    for it to be a genuine size rather than a 17x-pot overbet.
    """
    pot = situation.pot
    max_bet = max(0.0, min(situation.stack, situation.effective))
    if max_bet <= 0:
        return []
    sizes: List[float] = []
    for fraction in BET_SIZES:
        amount = pot * fraction * profile.bet_size
        if 0 < amount < max_bet:
            sizes.append(round(amount, 2))
    if max_bet <= pot * MAX_SHOVE_POT_RATIO or not sizes:
        sizes.append(round(max_bet, 2))
    seen: set[float] = set()
    unique = []
    for amount in sizes:
        if amount not in seen and amount > 0:
            seen.add(amount)
            unique.append(amount)
    return unique


def build_situation(
    state: GameState,
    villain_ranges: Dict[int, HandRange],
    hero_range: HandRange,
    rng: random.Random,
    trials: int = DECISION_TRIALS,
) -> Situation:
    hero = state.hero
    villains = [seat for seat in villain_ranges if not state.players[seat].folded]
    analysis = analyze_hand(hero.hole, state.board)
    situation = Situation(
        state=state,
        hole=list(hero.hole),
        board=list(state.board),
        pot=state.pot,
        to_call=state.to_call(hero.seat),
        stack=hero.stack,
        effective=state.effective_stack(hero.seat),
        in_position=_hero_in_position(state, villains),
        villains=villains,
        villain_ranges=villain_ranges,
        hero_range=hero_range,
        equity=0.0,
        analysis=analysis,
        rng=rng,
    )
    situation.equity = _equity_against(situation, list(villain_ranges.values()), trials)
    situation.range_advantage = _range_advantage(situation)
    return situation


def _range_advantage(situation: Situation) -> float:
    """Hero's range equity against the opponents' ranges, minus 50%."""
    if not situation.board or not situation.hero_range:
        return 0.0
    pool = HandRange()
    for candidate in situation.villain_ranges.values():
        pool = pool.union(candidate)
    if not pool:
        return 0.0
    equities = range_equity_map(situation.hero_range, pool, situation.board,
                                dead=situation.hole + situation.board,
                                runout_samples=16, rng=situation.rng)
    if not equities:
        return 0.0
    weight_total = 0.0
    weighted = 0.0
    for combo, equity in equities.items():
        weight = situation.hero_range.weight_of(combo)
        weighted += equity * weight
        weight_total += weight
    if weight_total <= 0:
        return 0.0
    return weighted / weight_total - 0.5


def _hero_in_position(state: GameState, villains: Sequence[int]) -> bool:
    """Hero is in position if every live opponent acts before hero postflop."""
    from ..gamestate import positional_index

    hero_index = positional_index(state.hero.position, state.num_players)
    return all(
        positional_index(state.players[seat].position, state.num_players) < hero_index
        for seat in villains
    )


def summarize_texture(board: Sequence[int]) -> str:
    return analyze_board(board).describe()


def potential_note(situation: Situation) -> str:
    if not situation.villain_ranges or situation.streets_left == 0:
        return ""
    opponent = next(iter(situation.villain_ranges.values()))
    potential = hand_potential(situation.hole, situation.board, opponent,
                               rng=situation.rng)
    return (f"equity is {'draw-heavy' if potential.volatility > 0.28 else 'stable'} "
            f"(ahead on {potential.win_share * 100:.0f}% of runouts, "
            f"nutted on {potential.nut_share * 100:.0f}%)")


def is_monster(analysis: HandAnalysis) -> bool:
    return analysis.bucket >= MONSTER


def make_action(kind: ActionKind, amount: float = 0.0) -> Action:
    return Action(kind, amount)


def clamp_to_legal(state: GameState, seat: int, kind: ActionKind, target: float) -> Optional[Action]:
    """Snap a desired bet/raise onto the legal range, or ``None`` if illegal.

    Amounts are rounded to a clean chip increment on the way -- nobody bets
    10.73, and a tidy number is also harder to read information from.
    """
    for option in state.legal_actions(seat):
        if option.kind != kind:
            continue
        if kind in (ActionKind.BET, ActionKind.RAISE):
            amount = max(option.min_amount, min(option.max_amount, target))
            step = state.big_blind * (0.5 if amount < state.big_blind * 20 else 1.0)
            if step > 0 and option.min_amount < option.max_amount:
                rounded = round(amount / step) * step
                if option.min_amount - 1e-9 <= rounded <= option.max_amount + 1e-9:
                    amount = rounded
            return Action(kind, round(amount, 2))
        return Action(kind)
    return None
