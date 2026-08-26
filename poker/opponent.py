"""Opponent models.

Two things live here:

* :class:`PlayerModel` -- running stats on a villain (VPIP, PFR, aggression,
  fold-to-c-bet) and the style label they imply.  Stats start empty and are
  blended in slowly, so the bot plays the book against a stranger and drifts
  towards exploitation only once the sample justifies it.
* :func:`assign_preflop_range` / :func:`narrow_postflop` -- turning a villain's
  observed actions into an actual range of combos.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from . import charts
from .gamestate import ActionKind, GameState, PREFLOP
from .ranges import HandRange

#: Below this many hands the stats are noise; the book ranges carry the read.
MIN_SAMPLE = 25


@dataclass
class PlayerModel:
    """Running read on one opponent."""

    name: str
    hands: int = 0
    voluntarily_in: int = 0
    preflop_raises: int = 0
    three_bets: int = 0
    three_bet_chances: int = 0
    postflop_bets: int = 0
    postflop_calls: int = 0
    postflop_folds: int = 0
    cbet_faced: int = 0
    cbet_folded: int = 0
    showdowns: List[str] = field(default_factory=list)

    # ------------------------------------------------------------- statistics
    @property
    def vpip(self) -> Optional[float]:
        return self.voluntarily_in / self.hands if self.hands else None

    @property
    def pfr(self) -> Optional[float]:
        return self.preflop_raises / self.hands if self.hands else None

    @property
    def three_bet_pct(self) -> Optional[float]:
        return self.three_bets / self.three_bet_chances if self.three_bet_chances else None

    @property
    def aggression_factor(self) -> Optional[float]:
        """Bets and raises per call -- 1.0 is passive, 3.0+ is a maniac."""
        if not self.postflop_calls:
            return None if not self.postflop_bets else 4.0
        return self.postflop_bets / self.postflop_calls

    @property
    def fold_to_cbet(self) -> Optional[float]:
        return self.cbet_folded / self.cbet_faced if self.cbet_faced else None

    @property
    def reliable(self) -> bool:
        return self.hands >= MIN_SAMPLE

    def style(self) -> str:
        if not self.reliable:
            return "unknown"
        vpip, pfr = self.vpip or 0.0, self.pfr or 0.0
        if vpip < 0.18:
            return "nit" if pfr / max(vpip, 1e-9) > 0.6 else "rock"
        if vpip > 0.38:
            return "lag" if pfr / max(vpip, 1e-9) > 0.55 else "fish"
        return "tag"

    # ------------------------------------------------------------ adjustments
    def range_scale(self) -> float:
        """Multiplier on chart range width, 1.0 = plays the book.

        Blended towards 1.0 by sample size so a three-hand read cannot make the
        bot do something silly.
        """
        if not self.hands:
            return 1.0
        observed = self.vpip or 0.22
        raw = observed / 0.24  # 24% VPIP is the reference "book" opener
        confidence = min(1.0, self.hands / 60.0)
        return 1.0 + (max(0.45, min(2.4, raw)) - 1.0) * confidence

    def fold_bias(self) -> float:
        """How much more (>0) or less (<0) often this player folds than a
        rational opponent would.  Feeds straight into the fold-equity model."""
        bias = 0.0
        fold_to_cbet = self.fold_to_cbet
        if fold_to_cbet is not None and self.cbet_faced >= 12:
            bias += (fold_to_cbet - 0.50) * min(1.0, self.cbet_faced / 30.0)
        style = self.style()
        if style in ("nit", "rock"):
            bias += 0.08
        elif style in ("fish", "lag"):
            bias -= 0.10
        return max(-0.25, min(0.25, bias))

    def describe(self) -> str:
        if not self.hands:
            return f"{self.name}: no reads yet (playing them as a book regular)"
        bits = [f"{self.hands} hands", f"style {self.style()}"]
        if self.vpip is not None:
            bits.append(f"VPIP {self.vpip * 100:.0f}%")
        if self.pfr is not None:
            bits.append(f"PFR {self.pfr * 100:.0f}%")
        if self.aggression_factor is not None:
            bits.append(f"AF {self.aggression_factor:.1f}")
        if self.fold_to_cbet is not None:
            bits.append(f"fold-to-cbet {self.fold_to_cbet * 100:.0f}%")
        return f"{self.name}: " + ", ".join(bits)


class OpponentBook:
    """All the models for a table."""

    def __init__(self) -> None:
        self.models: Dict[str, PlayerModel] = {}

    def get(self, name: str) -> PlayerModel:
        if name not in self.models:
            self.models[name] = PlayerModel(name=name)
        return self.models[name]

    def observe_hand(self, state: GameState) -> None:
        """Fold one finished hand's actions into the stats.

        Counted per hand, not per action: a player who calls a raise and then
        calls a three-bet was voluntarily in the pot once, not twice.
        """
        entered: set[int] = set()
        raised: set[int] = set()
        faced_raise: set[int] = set()
        three_bet: set[int] = set()
        seen_raise = False

        for player in state.players:
            if not player.is_hero:
                self.get(player.name).hands += 1

        for entry in state.log:
            player = state.players[entry.seat]
            kind = entry.action.kind
            if entry.street == PREFLOP:
                if seen_raise and kind in (ActionKind.FOLD, ActionKind.CALL, ActionKind.RAISE):
                    faced_raise.add(entry.seat)
                    if kind == ActionKind.RAISE:
                        three_bet.add(entry.seat)
                if kind in (ActionKind.CALL, ActionKind.BET, ActionKind.RAISE):
                    entered.add(entry.seat)
                if kind == ActionKind.RAISE:
                    raised.add(entry.seat)
                    seen_raise = True
            elif not player.is_hero:
                model = self.get(player.name)
                if kind.is_aggressive:
                    model.postflop_bets += 1
                elif kind == ActionKind.CALL:
                    model.postflop_calls += 1
                elif kind == ActionKind.FOLD:
                    model.postflop_folds += 1

        for seat in entered:
            if not state.players[seat].is_hero:
                self.get(state.players[seat].name).voluntarily_in += 1
        for seat in raised:
            if not state.players[seat].is_hero:
                self.get(state.players[seat].name).preflop_raises += 1
        for seat in faced_raise:
            if not state.players[seat].is_hero:
                self.get(state.players[seat].name).three_bet_chances += 1
        for seat in three_bet:
            if not state.players[seat].is_hero:
                self.get(state.players[seat].name).three_bets += 1


# --------------------------------------------------------------- range assignment
def _scaled(text: str, scale: float) -> HandRange:
    return _scaled_range(HandRange.parse(text), scale)


def assign_preflop_range(
    state: GameState, seat: int, model: Optional[PlayerModel] = None
) -> HandRange:
    """The range a villain's preflop line is consistent with."""
    player = state.players[seat]
    bucket = charts.bucket_of(player.position)
    scale = model.range_scale() if model else 1.0

    preflop = [e for e in state.log if e.street == PREFLOP and e.seat == seat]
    kinds = [e.action.kind for e in preflop]
    raises_before_first_action = 0
    aggressive_seen = 0
    my_first_index = None
    for index, entry in enumerate(state.log):
        if entry.street != PREFLOP:
            break
        if entry.seat == seat and my_first_index is None:
            my_first_index = index
            raises_before_first_action = aggressive_seen
        if entry.action.kind.is_aggressive:
            aggressive_seen += 1

    raise_count = sum(1 for k in kinds if k == ActionKind.RAISE)
    called = ActionKind.CALL in kinds

    if raise_count == 0 and not called:
        return HandRange.full() if not kinds else HandRange.parse("random")

    if raise_count >= 1:
        if raises_before_first_action == 0:
            # Opened the pot.  A later re-raise means the top of that range.
            opening = _scaled(charts.RFI_RANGES[bucket], scale)
            if raise_count >= 2:  # opened then four-bet
                return HandRange.parse(charts.VS_FOUR_BET["value"]).union(
                    HandRange.parse(charts.VS_THREE_BET[True]["value"])
                )
            return opening
        opener_bucket = _first_raiser_bucket(state, seat)
        if raises_before_first_action == 1:
            chart = charts.vs_open_chart(bucket, opener_bucket)
            three_bet = charts.combined(chart, "value", "bluff")
            return _scaled_range(three_bet, scale)
        if raises_before_first_action == 2:
            return _scaled_range(
                HandRange.parse(charts.VS_FOUR_BET["value"]).union(
                    HandRange.parse(charts.VS_FOUR_BET["call"])
                ), scale)
        return HandRange.parse("KK+, AKs")

    # Called: either flatting an open, defending a blind, or limping.
    if raises_before_first_action == 0:
        # Limp/call in an unraised pot -- weak and capped almost everywhere.
        limp = "22-99, A2s-AJs, K5s-KQs, Q7s-QJs, J7s+, T7s+, 96s+, 86s+, 75s+, 65s, 54s, " \
               "A2o-AJo, K8o-KQo, Q9o+, J9o+, T9o, 98o"
        return _scaled(limp, scale)
    opener_bucket = _first_raiser_bucket(state, seat)
    chart = charts.vs_open_chart(bucket, opener_bucket)
    calling = HandRange.parse(chart["call"])
    if raises_before_first_action >= 2:  # called a three-bet
        return _scaled_range(HandRange.parse(charts.VS_THREE_BET[True]["call"]), scale)
    return _scaled_range(calling, scale)


def _scaled_range(hand_range: HandRange, scale: float) -> HandRange:
    """Widen or tighten a chart range by ``scale``, keeping its shape.

    Widening keeps every chart hand and adds the next best ones; tightening
    keeps only the strongest slice.  Both walk the playability order, so a
    loose player still has the premiums and a nit still has AA.
    """
    if abs(scale - 1.0) < 0.05:
        return hand_range
    target = max(0.5, min(100.0, hand_range.percent() * scale))
    reshaped = HandRange.parse(f"top {target:.1f}%")
    return hand_range.union(reshaped) if scale > 1 else reshaped


def _first_raiser_bucket(state: GameState, before_seat: int) -> str:
    for entry in state.log:
        if entry.street != PREFLOP:
            break
        if entry.action.kind.is_aggressive:
            return charts.bucket_of(state.players[entry.seat].position)
    return charts.MIDDLE
