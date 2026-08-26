"""The by-the-book play style.

Preflop it plays the charts in :mod:`poker.charts`, mixing at the frequencies
the charts specify and switching to jam/fold maths when the stacks get short.
Postflop it drops the charts entirely and prices every legal action through the
EV engine, then applies the discipline a book player is supposed to have:

* bet for value only with hands that beat the range that calls;
* bluff only with hands that have outs or blockers, and only at the frequency
  that keeps the betting range balanced;
* call only when the equity beats the pot odds after realisation;
* fold when it does not, however pretty the hand looks.
"""

from __future__ import annotations

import random
from typing import Dict, List, Optional, Tuple

from .. import charts
from ..board import TWO_PAIR_PLUS, analyze_board
from ..cards import chips
from ..gamestate import Action, ActionKind, GameState, PREFLOP, STREET_NAMES
from ..modeling import replay
from ..opponent import OpponentBook, assign_preflop_range
from ..ranges import HandRange, hand_code
from .base import BY_THE_BOOK, Candidate, Decision, Strategy, StyleProfile
from . import engine as ev


class ByTheBookStrategy(Strategy):
    """Solid, balanced, textbook poker."""

    def __init__(
        self,
        profile: StyleProfile = BY_THE_BOOK,
        book: Optional[OpponentBook] = None,
        rng: Optional[random.Random] = None,
        trials: int = ev.DECISION_TRIALS,
    ):
        super().__init__(profile, rng)
        self.book = book or OpponentBook()
        self.trials = trials
        # Hero's own perceived range is needed several times per decision and
        # costs a full range ranking, so it is computed once per game position.
        self._hero_range_cache: Tuple[Optional[tuple], Optional[HandRange]] = (None, None)

    # ------------------------------------------------------------------ entry
    def decide(self, state: GameState) -> Decision:
        hero = state.hero
        if len(hero.hole) != 2:
            raise ValueError("hero needs two hole cards before the bot can act")
        if state.hand_over:
            raise ValueError("the hand is over; there is nothing to decide")
        if state.to_act is not None and state.to_act != hero.seat:
            # Advice given out of turn is advice about the wrong pot: the amount
            # owed and the actions still to come in front of hero are both wrong.
            waiting = state.players[state.to_act]
            raise ValueError(
                f"it is {waiting.name}'s turn ({waiting.position}), not hero's")
        if state.street == PREFLOP:
            return self._preflop(state)
        return self._postflop(state)

    # --------------------------------------------------------------- preflop
    def _preflop(self, state: GameState) -> Decision:
        hero = state.hero
        combo = tuple(sorted(hero.hole))
        code = hand_code(*hero.hole)
        bucket = charts.bucket_of(hero.position)
        big_blind = state.big_blind
        effective_bb = state.effective_stack(hero.seat) / big_blind
        to_call = state.to_call(hero.seat)
        reasoning: List[str] = []

        contexts = [c for c in replay(state) if c.street == PREFLOP]
        raises = [c for c in contexts if c.kind.is_aggressive]
        limpers = [c for c in contexts if c.kind == ActionKind.CALL and not raises]
        callers_after_raise = [
            c for c in contexts if c.kind == ActionKind.CALL and raises
            and contexts.index(c) > contexts.index(raises[0])
        ]
        raise_count = len(raises)
        opener = raises[0] if raises else None
        opener_bucket = (charts.bucket_of(state.players[opener.seat].position)
                         if opener else charts.MIDDLE)
        facing_all_in = any(state.players[c.seat].all_in for c in raises)

        reasoning.append(
            f"{code} in the {hero.position} ({bucket}), {effective_bb:.0f}bb effective, "
            f"{raise_count} raise(s) and {len(limpers)} limper(s) before hero"
        )

        # --- short stacks: jam or fold, no postflop play to speak of ---------
        if effective_bb <= 15:
            decision = self._short_stack(state, code, bucket, effective_bb, raise_count,
                                         to_call, reasoning)
            if decision is not None:
                return decision

        # --- facing an all-in: price it, do not consult a chart --------------
        if facing_all_in and to_call > 0:
            return self._call_all_in(state, reasoning)

        # --- unopened pot ----------------------------------------------------
        if raise_count == 0:
            if limpers:
                chart = HandRange.parse(charts.LIMP_ISOLATION[bucket])
                if chart.weight_of(combo) > 0 and self.rng.random() < chart.weight_of(combo):
                    size = (3.0 + len(limpers)) * big_blind * self.profile.preflop_size
                    reasoning.append(
                        f"isolating {len(limpers)} limper(s): raise to {chips(size)} "
                        f"(3bb + 1bb per limper) to play a bigger pot in position on them")
                    return self._raise(state, size, "isolate limpers", reasoning, code)
                return self._check_or_fold(state, reasoning,
                                           "not in the isolation range against limpers")
            opening = charts.rfi_range(bucket)
            width = self.profile.open_width
            if width != 1.0:
                opening = HandRange.parse(f"top {opening.percent() * width:.1f}%").union(opening)
            weight = opening.weight_of(combo)
            if weight > 0 and self.rng.random() < weight:
                size = charts.OPEN_SIZES[bucket] * big_blind * self.profile.preflop_size
                reasoning.append(
                    f"{code} is in the {bucket} opening range "
                    f"({opening.percent():.0f}% of hands): raise first in")
                return self._raise(state, size, f"open to {chips(size)}", reasoning, code,
                                   frequency=weight)
            reasoning.append(f"{code} is outside the {bucket} opening range "
                             f"({opening.percent():.0f}%)")
            return self._check_or_fold(state, reasoning, "no reason to enter the pot")

        # --- facing a single raise (possibly with cold callers) --------------
        if raise_count == 1:
            chart = (charts.SQUEEZE if callers_after_raise
                     else charts.vs_open_chart(bucket, opener_bucket))
            label = "squeeze" if callers_after_raise else "three-bet"
            value = HandRange.parse(chart["value"])
            bluff = HandRange.parse(chart["bluff"]).scaled(self.profile.three_bet_bluff_rate)
            calling = HandRange.parse(chart["call"])
            size = self._three_bet_size(state, opener, len(callers_after_raise))
            reasoning.append(
                f"facing a {opener_bucket} open"
                + (f" and {len(callers_after_raise)} caller(s)" if callers_after_raise else "")
                + f"; chart: {label} {HandRange.parse(chart['value']).union(HandRange.parse(chart['bluff'])).percent():.0f}%, "
                f"call {calling.percent():.0f}%")
            return self._chart_decision(state, combo, code, value, bluff, calling, size,
                                        label, reasoning)

        # --- facing a three-bet ---------------------------------------------
        if raise_count == 2:
            in_position = charts.is_in_position(
                bucket, charts.bucket_of(state.players[raises[-1].seat].position))
            chart = charts.VS_THREE_BET[in_position]
            value = HandRange.parse(chart["value"])
            bluff = HandRange.parse(chart["bluff"]).scaled(self.profile.three_bet_bluff_rate)
            calling = HandRange.parse(chart["call"])
            size = self._four_bet_size(state, raises[-1])
            reasoning.append(
                f"facing a three-bet {'in' if in_position else 'out of'} position; "
                f"four-bet {value.union(bluff).percent():.0f}%, call {calling.percent():.0f}%")
            return self._chart_decision(state, combo, code, value, bluff, calling, size,
                                        "four-bet", reasoning)

        # --- facing a four-bet or worse --------------------------------------
        value = HandRange.parse(charts.VS_FOUR_BET["value"])
        calling = HandRange.parse(charts.VS_FOUR_BET["call"])
        size = min(state.hero.committed + state.hero.stack,
                   state.current_bet * 2.2)
        reasoning.append("facing a four-bet: only the very top of the range continues")
        return self._chart_decision(state, combo, code, value, HandRange(), calling, size,
                                    "five-bet", reasoning)

    # ------------------------------------------------------- preflop helpers
    def _chart_decision(
        self,
        state: GameState,
        combo: Tuple[int, int],
        code: str,
        value: HandRange,
        bluff: HandRange,
        calling: HandRange,
        raise_to: float,
        label: str,
        reasoning: List[str],
    ) -> Decision:
        raise_weight = min(1.0, value.weight_of(combo) + bluff.weight_of(combo))
        call_weight = calling.weight_of(combo)
        margin = self.profile.call_equity_margin
        if margin:
            call_weight = max(0.0, call_weight - margin)
        roll = self.rng.random()
        if raise_weight > 0 and roll < raise_weight:
            kind = "value" if value.weight_of(combo) >= bluff.weight_of(combo) else "semi-bluff"
            reasoning.append(f"{code} is a {kind} {label} here"
                             + (f" ({raise_weight * 100:.0f}% of the time)"
                                if raise_weight < 0.999 else ""))
            return self._raise(state, raise_to, f"{label} to {chips(raise_to)}", reasoning, code,
                               frequency=raise_weight)
        if call_weight > 0 and roll < raise_weight + call_weight * (1 - raise_weight):
            reasoning.append(f"{code} is a call"
                             + (f" ({call_weight * 100:.0f}% of the time)"
                                if call_weight < 0.999 else ""))
            return self._call(state, reasoning, code, frequency=call_weight)
        reasoning.append(f"{code} is not in the continuing range: fold")
        return self._check_or_fold(state, reasoning, "outside the chart")

    def _three_bet_size(self, state: GameState, opener, callers: int) -> float:
        """3x the open in position, 4x out of position, plus a blind per caller."""
        open_to = opener.entry.action.amount
        in_position = charts.is_in_position(
            charts.bucket_of(state.hero.position),
            charts.bucket_of(state.players[opener.seat].position))
        multiple = 3.0 if in_position else 4.0
        size = open_to * multiple + callers * open_to
        return size * self.profile.preflop_size

    def _four_bet_size(self, state: GameState, three_bet) -> float:
        three_bet_to = three_bet.entry.action.amount
        in_position = charts.is_in_position(
            charts.bucket_of(state.hero.position),
            charts.bucket_of(state.players[three_bet.seat].position))
        return three_bet_to * (2.2 if in_position else 2.5) * self.profile.preflop_size

    def _short_stack(
        self, state: GameState, code: str, bucket: str, effective_bb: float,
        raise_count: int, to_call: float, reasoning: List[str],
    ) -> Optional[Decision]:
        combo = tuple(sorted(state.hero.hole))
        if raise_count == 0 and to_call <= state.big_blind:
            jam = charts.shove_range(bucket, effective_bb)
            if jam is None:
                return None
            reasoning.append(
                f"{effective_bb:.0f}bb effective: too shallow to raise-fold, so this is a "
                f"jam-or-fold spot ({jam.percent():.0f}% jamming range from {bucket})")
            if jam.weight_of(combo) > 0:
                target = state.hero.committed + state.hero.stack
                return self._raise(state, target, "all-in", reasoning, code)
            return self._check_or_fold(state, reasoning, "outside the jamming range")
        if raise_count >= 1 and to_call > 0:
            calling = charts.call_shove_range(effective_bb)
            if to_call >= state.hero.stack * 0.7:
                reasoning.append(
                    f"{effective_bb:.0f}bb and facing a raise of {chips(to_call)}: this is "
                    f"effectively a stack-off decision")
                if calling.weight_of(combo) > 0:
                    return self._call(state, reasoning, code)
                return self._call_all_in(state, reasoning)
        return None

    def _call_all_in(self, state: GameState, reasoning: List[str]) -> Decision:
        """Price a call against the shover's range instead of a chart."""
        hero = state.hero
        to_call = min(state.to_call(hero.seat), hero.stack)
        pot_after = state.pot + to_call
        required = to_call / pot_after if pot_after else 1.0
        villain_ranges = self._villain_ranges(state)
        from ..equity import hand_equity

        equity = hand_equity(hero.hole, state.board, list(villain_ranges.values()),
                             trials=self.trials, rng=self.rng).equity
        reasoning.append(
            f"calling {chips(to_call)} into {chips(pot_after)} needs {required * 100:.1f}% equity; "
            f"hero has {equity * 100:.1f}% against their range")
        margin = self.profile.call_margin
        if equity >= required + margin:
            return self._call(state, reasoning, hand_code(*hero.hole), equity=equity,
                              ranges=self._range_summary(state, villain_ranges))
        reasoning.append("the price is wrong: fold")
        return self._check_or_fold(state, reasoning, "not enough equity to call",
                                   equity=equity,
                                   ranges=self._range_summary(state, villain_ranges))

    # -------------------------------------------------------------- postflop
    def _postflop(self, state: GameState) -> Decision:
        hero = state.hero
        reasoning: List[str] = []
        texture = analyze_board(state.board)
        villain_ranges = self._villain_ranges(state)
        hero_range = self._hero_range(state)

        situation = ev.build_situation(state, villain_ranges, hero_range, self.rng, self.trials)
        analysis = situation.analysis
        profile = self.profile

        reasoning.append(f"{STREET_NAMES[state.street]}: {texture.describe()}")
        reasoning.append(
            f"pot {chips(situation.pot)}, {chips(situation.effective)} behind "
            f"(SPR {situation.spr:.1f}), hero is {'in' if situation.in_position else 'out of'} position")

        fold_biases = {seat: self.book.get(state.players[seat].name).fold_bias()
                       for seat in situation.villains}
        hero_betting_range = self._hero_betting_range(situation)
        candidates: List[Candidate] = []

        # ---- passive options
        if situation.to_call > 0:
            candidates.append(Candidate(Action(ActionKind.FOLD), "fold", 0.0,
                                        {"cost": 0.0}, "give up the pot, lose nothing more"))
            call_ev, call_detail = ev.ev_of_call(situation, profile, self.trials)
            pot_odds = call_detail["required_equity"]
            mdf = situation.pot / (situation.pot + situation.to_call) if situation.pot else 0.0
            reasoning.append(
                f"facing {chips(situation.to_call)} into {chips(situation.pot)}: needs "
                f"{pot_odds * 100:.1f}% to call, hero has {situation.equity * 100:.1f}% "
                f"(realisation {call_detail['realization']:.2f})")
            reasoning.append(
                f"defending less than {mdf * 100:.0f}% of hero's range against this size "
                f"would let the bet print automatically")
            note = "price is right" if call_ev > 0 else "price is wrong"
            if call_detail["implied_odds"] > 0.05:
                note += f", +{call_detail['implied_odds']:.2g} implied"
            candidates.append(Candidate(ev.clamp_to_legal(state, hero.seat, ActionKind.CALL, 0)
                                        or Action(ActionKind.CALL),
                                        f"call {chips(min(situation.to_call, hero.stack))}",
                                        call_ev, call_detail, note))
        else:
            check_ev, check_detail = ev.ev_of_check(situation, self.trials)
            candidates.append(Candidate(Action(ActionKind.CHECK), "check", check_ev,
                                        check_detail, "keep the pot small, realise equity"))

        # ---- aggressive options
        quality = ev.bluff_quality(situation)
        for target in self._candidate_targets(situation, profile):
            kind = ActionKind.RAISE if situation.to_call > 0 else ActionKind.BET
            action = ev.clamp_to_legal(state, hero.seat, kind, target)
            if action is None:
                continue
            invested = action.amount - hero.committed
            if invested <= 0:
                continue
            bet_ev, detail = ev.ev_of_bet(situation, invested, profile, fold_biases,
                                          hero_betting_range, trials=max(800, self.trials // 3))
            equity_called = detail["equity_when_called"]
            is_value = equity_called >= profile.value_threshold
            label_kind = "value" if is_value else "bluff"
            note = (f"{detail['fold_equity'] * 100:.0f}% fold equity, "
                    f"{equity_called * 100:.0f}% when called ({label_kind})")
            viable = True
            if not is_value:
                # This bet is called only by better, so it is a bluff.  A bluff
                # needs a hand that wants to fold out equity it is behind to,
                # and it has to stay inside a balanced frequency.
                allowed = ev.balanced_bluff_frequency(invested, situation.pot) * profile.bluff_ratio
                # A small bluff has to work far less often than a big one, so
                # it can be made with a weaker hand.  Scaling the bar by the
                # break-even frequency is what lets the bot bet a third of the
                # pot with air and still refuse to shove with it.
                floor = profile.bluff_quality_floor * (
                    ev.required_bluff_success(invested, situation.pot) / 0.5)
                if quality < floor:
                    note += f" - needs to work {ev.required_bluff_success(invested, situation.pot) * 100:.0f}%; too poor a bluffing candidate"
                    viable = False
                elif analysis.is_made and analysis.bucket >= TWO_PAIR_PLUS:
                    note += " - has showdown value, betting turns it into a bluff"
                    viable = False
                elif self.rng.random() > min(1.0, allowed + quality * 0.35):
                    note += f" - balanced bluff frequency at this size is {allowed * 100:.0f}%"
                    viable = False
            fraction = invested / situation.pot if situation.pot else 0.0
            label = (f"{'raise to' if kind == ActionKind.RAISE else 'bet'} "
                     f"{chips(action.amount)} ({fraction * 100:.0f}% pot)")
            if action.amount >= hero.committed + hero.stack - 1e-6:
                label += " ALL-IN"
            candidates.append(Candidate(action, label, bet_ev, detail, note, viable))

        # ---- commitment: with a big hand and a low SPR, get the money in
        if (situation.spr < 1.2 and situation.equity >= profile.stack_off_threshold
                and analysis.bucket >= TWO_PAIR_PLUS):
            reasoning.append(
                f"SPR is {situation.spr:.1f} with {situation.equity * 100:.0f}% equity: "
                f"hero is committed, so the plan is to get the stacks in")

        best = self._choose(candidates)
        reasoning.append(self._explain_choice(situation, best, analysis))
        note = ev.potential_note(situation)
        if note:
            reasoning.append(note)

        return Decision(
            action=best.action,
            label=best.label,
            reasoning=reasoning,
            candidates=candidates,
            equity=situation.equity,
            hand_description=analysis.describe(),
            villain_ranges=self._range_summary(state, villain_ranges),
        )

    def _candidate_targets(self, situation: ev.Situation, profile: StyleProfile) -> List[float]:
        """The "raise to" / "bet to" amounts worth pricing."""
        state = situation.state
        hero = state.hero
        ceiling = hero.committed + hero.stack
        if situation.to_call <= 0:
            return [min(ceiling, hero.committed + amount)
                    for amount in ev.candidate_bet_sizes(situation, profile)]
        # Facing a bet: raise to a multiple of it, and consider the shove only
        # while it is still a sane size relative to the pot.
        faced = state.current_bet
        targets = [faced * multiple * profile.raise_size for multiple in ev.RAISE_MULTIPLES]
        targets.append(faced + situation.pot * 0.75 * profile.raise_size)
        shove_cost = ceiling - hero.committed
        if shove_cost <= situation.pot * ev.MAX_SHOVE_POT_RATIO:
            targets.append(ceiling)
        return [t for t in sorted(set(round(t, 2) for t in targets)) if t <= ceiling + 1e-9]

    # --------------------------------------------------------------- helpers
    def _choose(self, candidates: List[Candidate]) -> Candidate:
        allowed = [c for c in candidates if c.viable] or candidates
        return max(allowed, key=lambda c: c.ev)

    def _explain_choice(self, situation, best: Candidate, analysis) -> str:
        if best.action.kind == ActionKind.FOLD:
            return "every continuing line loses chips against this range: fold"
        if best.action.kind == ActionKind.CHECK:
            if analysis.bucket >= TWO_PAIR_PLUS:
                return "checking keeps their bluffs in and their folds out of the pot"
            return "no profitable bet: check and realise equity"
        if best.action.kind == ActionKind.CALL:
            return f"calling is worth {best.ev:+.2g} chips against folding"
        equity_called = best.detail.get("equity_when_called", 0.0)
        if equity_called >= self.profile.value_threshold:
            return (f"betting gets called by worse often enough to be value: "
                    f"{equity_called * 100:.0f}% equity against the calling range")
        return (f"semi-bluff: {best.detail.get('fold_equity', 0) * 100:.0f}% fold equity now, "
                f"{analysis.outs} outs when called")

    def _villain_ranges(self, state: GameState) -> Dict[int, HandRange]:
        from ..modeling import infer_range

        dead = list(state.hero.hole) + list(state.board)
        hero_range = self._hero_range(state)
        ranges: Dict[int, HandRange] = {}
        for player in state.players:
            if player.is_hero or player.folded:
                continue
            model = self.book.get(player.name)
            if state.street == PREFLOP:
                ranges[player.seat] = assign_preflop_range(state, player.seat, model).without_cards(dead)
            else:
                ranges[player.seat] = infer_range(state, player.seat, hero_range, model,
                                                  dead=dead, rng=self.rng)
        return ranges

    def _hero_range(self, state: GameState) -> HandRange:
        """The range hero's own line represents, from the opponents' point of view."""
        key = (id(state), state.street, len(state.log), len(state.board))
        cached_key, cached = self._hero_range_cache
        if cached_key == key and cached is not None:
            return cached
        result = self._compute_hero_range(state)
        self._hero_range_cache = (key, result)
        return result

    def _compute_hero_range(self, state: GameState) -> HandRange:
        base = assign_preflop_range(state, state.hero.seat, None)
        if state.street == PREFLOP or not base:
            return base
        from ..modeling import infer_range

        # Narrow hero's perceived range by hero's own postflop actions, judged
        # against a neutral opponent -- this is what villains can actually read.
        return infer_range(state, state.hero.seat, HandRange.parse("top 40%"), None,
                           dead=list(state.board), rng=self.rng)

    def _hero_betting_range(self, situation: ev.Situation) -> HandRange:
        """What hero's bet represents -- drives the opponents' fold decision."""
        from ..modeling import polarized_range

        hero_range = situation.hero_range
        if not hero_range:
            return HandRange.parse("top 25%")
        return polarized_range(hero_range, HandRange.parse("top 40%"), situation.board,
                               value_fraction=0.35, bluff_fraction=0.20,
                               dead=situation.hole + situation.board, rng=self.rng)

    def _range_summary(self, state: GameState, ranges: Dict[int, HandRange]) -> Dict[str, str]:
        return {state.players[seat].name: hand_range.describe(10)
                for seat, hand_range in ranges.items() if hand_range}

    # ------------------------------------------------------- action builders
    def _raise(self, state: GameState, target: float, label: str, reasoning: List[str],
               code: str, frequency: float = 1.0) -> Decision:
        hero = state.hero
        kind = ActionKind.RAISE if state.current_bet > 0 else ActionKind.BET
        action = ev.clamp_to_legal(state, hero.seat, kind, target)
        if action is None:  # cannot raise (already all-in or capped): call instead
            return self._call(state, reasoning, code, frequency=frequency)
        if action.amount >= hero.committed + hero.stack - 1e-6:
            label += " ALL-IN"
        return Decision(action=action, label=f"{kind.name.lower()} to {chips(action.amount)}",
                        reasoning=reasoning, hand_description=code, frequency=frequency)

    def _call(self, state: GameState, reasoning: List[str], code: str,
              frequency: float = 1.0, equity: Optional[float] = None,
              ranges: Optional[Dict[str, str]] = None) -> Decision:
        hero = state.hero
        amount = min(state.to_call(hero.seat), hero.stack)
        action = ev.clamp_to_legal(state, hero.seat, ActionKind.CALL, amount)
        if action is None:
            return self._check_or_fold(state, reasoning, "nothing to call")
        return Decision(action=action, label=f"call {chips(amount)}", reasoning=reasoning,
                        hand_description=code, frequency=frequency, equity=equity,
                        villain_ranges=ranges or {})

    def _check_or_fold(self, state: GameState, reasoning: List[str], why: str,
                       equity: Optional[float] = None,
                       ranges: Optional[Dict[str, str]] = None) -> Decision:
        hero = state.hero
        if state.to_call(hero.seat) <= 0:
            return Decision(action=Action(ActionKind.CHECK), label="check", reasoning=reasoning,
                            hand_description=why, equity=equity, villain_ranges=ranges or {})
        return Decision(action=Action(ActionKind.FOLD), label="fold", reasoning=reasoning,
                        hand_description=why, equity=equity, villain_ranges=ranges or {})
