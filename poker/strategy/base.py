"""Strategy framework: play styles, decisions, and the interface between them.

A :class:`StyleProfile` is a set of dials, not a set of rules.  Every style runs
the same expected-value engine; what changes is how much thin value it takes,
how often it bluffs, how much it respects aggression and how it sizes.  That is
what makes adding "aggressive" and "conservative" later a matter of numbers
rather than a second bot.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from ..gamestate import Action, GameState


@dataclass(frozen=True)
class StyleProfile:
    """The dials that separate one play style from another."""

    name: str
    description: str

    # ------------------------------------------------------------- preflop
    #: Multiplier on chart range widths (1.0 = play the chart exactly).
    open_width: float = 1.0
    #: Multiplier on how often the chart's three-bet bluffs actually fire.
    three_bet_bluff_rate: float = 1.0
    #: Extra equity (in absolute terms) demanded before calling a raise.
    call_equity_margin: float = 0.0
    #: Multiplier on standard open / three-bet / four-bet sizes.
    preflop_size: float = 1.0

    # ------------------------------------------------------------ postflop
    #: Equity against villain's *calling* range needed to bet for value.
    value_threshold: float = 0.55
    #: Ceiling on how much of a betting range may be bluffs, relative to the
    #: game-theoretically balanced amount for the size chosen.
    bluff_ratio: float = 1.0
    #: Minimum bluff quality (blockers, outs, backdoors) required to fire.
    bluff_quality_floor: float = 0.30
    #: Multiplier on chosen bet size.
    bet_size: float = 1.0
    #: Extra equity demanded before calling a bet.  Positive folds more.
    call_margin: float = 0.0
    #: How much of the theoretical implied-odds bonus to actually count on.
    implied_odds_trust: float = 1.0
    #: How willing the style is to put the whole stack in on a marginal edge.
    stack_off_threshold: float = 0.62
    #: Multiplier on raise sizes postflop.
    raise_size: float = 1.0

    def __str__(self) -> str:
        return f"{self.name}: {self.description}"


#: The default style: solid, balanced, textbook fundamentals.  Bets when it has
#: the best of it, folds when the price is wrong, bluffs at roughly the
#: frequency that makes an opponent's bluff-catchers indifferent -- no more.
BY_THE_BOOK = StyleProfile(
    name="by-the-book",
    description="solid, balanced fundamentals: chart preflop, EV and pot odds postflop",
)

#: Registry -- aggressive and conservative styles slot in here later without
#: touching the engine.
STYLES: Dict[str, StyleProfile] = {BY_THE_BOOK.name: BY_THE_BOOK}


def register_style(profile: StyleProfile) -> StyleProfile:
    STYLES[profile.name] = profile
    return profile


def get_style(name: str) -> StyleProfile:
    if name not in STYLES:
        known = ", ".join(sorted(STYLES))
        raise KeyError(f"unknown play style {name!r}; available: {known}")
    return STYLES[name]


@dataclass
class Candidate:
    """One action the bot considered, with the maths behind it."""

    action: Action
    label: str
    ev: float
    #: Named numbers behind the EV, shown when the user asks why.
    detail: Dict[str, float] = field(default_factory=dict)
    note: str = ""
    #: False when discipline rules the action out regardless of its EV -- a
    #: bluff with no equity, or turning a hand with showdown value into one.
    #: Kept in the report so the reasoning is visible rather than silently
    #: dropped.
    viable: bool = True

    def __str__(self) -> str:
        mark = "" if self.viable else " [ruled out]"
        return (f"{self.label:<16} EV {self.ev:+7.2f}{mark}"
                + (f"  {self.note}" if self.note else ""))


@dataclass
class Decision:
    """What to do, and everything needed to justify it."""

    action: Action
    label: str
    reasoning: List[str] = field(default_factory=list)
    candidates: List[Candidate] = field(default_factory=list)
    equity: Optional[float] = None
    hand_description: str = ""
    villain_ranges: Dict[str, str] = field(default_factory=dict)
    #: When the chosen line is a mix, the frequency this action is taken at.
    frequency: float = 1.0

    def report(self, verbose: bool = True) -> str:
        lines = [f"ACTION: {self.label}"]
        if self.frequency < 0.999:
            lines[0] += f"   (mixed: {self.frequency * 100:.0f}% of the time)"
        if self.hand_description:
            lines.append(f"  hand: {self.hand_description}")
        if self.equity is not None:
            lines.append(f"  equity vs their range: {self.equity * 100:.1f}%")
        for name, text in self.villain_ranges.items():
            lines.append(f"  {name} range: {text}")
        for reason in self.reasoning:
            lines.append(f"  - {reason}")
        if verbose and self.candidates:
            lines.append("  considered:")
            for candidate in sorted(self.candidates, key=lambda c: (not c.viable, -c.ev)):
                lines.append(f"    {candidate}")
        return "\n".join(lines)


class Strategy:
    """Base class for a play style's decision maker."""

    def __init__(self, profile: StyleProfile, rng: Optional[random.Random] = None):
        self.profile = profile
        self.rng = rng or random.Random()

    def decide(self, state: GameState) -> Decision:  # pragma: no cover - interface
        raise NotImplementedError
