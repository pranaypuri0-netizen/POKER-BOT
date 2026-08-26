"""Hand ranges: the 169 hand grid, standard range notation, and weighted combos.

A *combo* is a concrete two card holding stored as a sorted ``(int, int)``
tuple.  A :class:`HandRange` maps combos to weights in ``[0, 1]``, so a range
can say "3-bet AJs 50% of the time" rather than pretending poker is a set of
yes/no rules.

Supported notation (comma or whitespace separated, case insensitive)::

    AA  AKs  AKo  AK          pair / suited / offsuit / both
    22+  ATs+  KQo+           "and better", walking up the grid
    JJ-88  A5s-A2s  T9s-76s   explicit spans
    AhKd  AhKh                exact combos
    top 15%                   the strongest N% of the 169 hand grid
    AJs:0.5                   an explicit weight on any token above
    random / any              all 1326 combos
"""

from __future__ import annotations

import random
import re
from typing import Dict, Iterable, Iterator, List, Sequence, Tuple

from .cards import RANK_CHARS, card_str, parse_cards
from .preflop_strength import HAND_EQUITY_VS_RANDOM, HAND_STRENGTH_ORDER

Combo = Tuple[int, int]


class RangeParseError(ValueError):
    """Raised when range notation cannot be understood."""


def _rank_index(char: str) -> int:
    idx = RANK_CHARS.find(char.upper())
    if idx < 0:
        raise RangeParseError(f"unknown rank {char!r}")
    return idx


def hand_code(card_a: int, card_b: int) -> str:
    """Concrete combo -> grid label, e.g. ``(As, Kd)`` -> ``"AKo"``."""
    rank_a, rank_b = card_a >> 2, card_b >> 2
    high, low = max(rank_a, rank_b), min(rank_a, rank_b)
    if rank_a == rank_b:
        return RANK_CHARS[high] * 2
    suited = "s" if card_a & 3 == card_b & 3 else "o"
    return RANK_CHARS[high] + RANK_CHARS[low] + suited


def code_combos(code: str) -> List[Combo]:
    """All concrete combos for a grid label: 6 pairs, 4 suited, 12 offsuit."""
    code = code.strip()
    high, low = _rank_index(code[0]), _rank_index(code[1])
    combos: List[Combo] = []
    if high == low:
        for suit_a in range(4):
            for suit_b in range(suit_a + 1, 4):
                combos.append((high * 4 + suit_a, high * 4 + suit_b))
        return combos
    if high < low:
        high, low = low, high
    kind = code[2].lower() if len(code) > 2 else ""
    if kind in ("s", ""):
        for suit in range(4):
            combos.append(tuple(sorted((high * 4 + suit, low * 4 + suit))))
    if kind in ("o", ""):
        for suit_a in range(4):
            for suit_b in range(4):
                if suit_a != suit_b:
                    combos.append(tuple(sorted((high * 4 + suit_a, low * 4 + suit_b))))
    return combos


def all_codes() -> List[str]:
    """The 169 grid labels."""
    codes: List[str] = []
    for high in range(12, -1, -1):
        for low in range(12, -1, -1):
            if high == low:
                codes.append(RANK_CHARS[high] * 2)
            elif high > low:
                codes.append(RANK_CHARS[high] + RANK_CHARS[low] + "s")
            else:
                codes.append(RANK_CHARS[low] + RANK_CHARS[high] + "o")
    return codes


ALL_CODES = all_codes()
CODE_COMBOS: Dict[str, List[Combo]] = {code: code_combos(code) for code in ALL_CODES}
TOTAL_COMBOS = 1326


def _expand_plus(token: str) -> List[str]:
    """``"22+"`` / ``"ATs+"`` / ``"KQo+"`` -> the list of grid labels it covers."""
    body = token[:-1]
    if len(body) == 2 and body[0].upper() == body[1].upper():
        low = _rank_index(body[0])
        return [RANK_CHARS[r] * 2 for r in range(low, 13)]
    if len(body) < 2:
        raise RangeParseError(f"cannot expand {token!r}")
    high, low = _rank_index(body[0]), _rank_index(body[1])
    if high < low:
        high, low = low, high
    kinds = [body[2].lower()] if len(body) > 2 else ["s", "o"]
    out: List[str] = []
    for kind in kinds:
        # "and better" on a non-pair walks the kicker up towards the high card
        for kicker in range(low, high):
            out.append(RANK_CHARS[high] + RANK_CHARS[kicker] + kind)
    return out


def _expand_span(token: str) -> List[str]:
    left, right = token.split("-", 1)
    left, right = left.strip(), right.strip()
    if len(left) == 2 and left[0].upper() == left[1].upper():
        high, low = _rank_index(left[0]), _rank_index(right[0])
        if high < low:
            high, low = low, high
        return [RANK_CHARS[r] * 2 for r in range(low, high + 1)]
    if len(left) < 3 or len(right) < 3 or left[2].lower() != right[2].lower():
        raise RangeParseError(f"cannot expand span {token!r}")
    kind = left[2].lower()
    left_high, left_low = _rank_index(left[0]), _rank_index(left[1])
    right_high, right_low = _rank_index(right[0]), _rank_index(right[1])
    if left_high == right_high:
        # fixed high card, kicker span: A5s-A2s
        low, high = sorted((left_low, right_low))
        return [RANK_CHARS[left_high] + RANK_CHARS[k] + kind for k in range(low, high + 1)]
    if left_high - left_low == right_high - right_low:
        # fixed gap, sliding pair: T9s-76s
        gap = left_high - left_low
        low, high = sorted((left_high, right_high))
        return [RANK_CHARS[h] + RANK_CHARS[h - gap] + kind for h in range(low, high + 1)]
    raise RangeParseError(f"cannot expand span {token!r}")


def _playability(code: str) -> float:
    """Raw all-in equity nudged towards how well a hand actually plays.

    Equity against a random hand is the right yardstick for an all-in, but it
    ranks 77 above AQs and 22 above 76s -- true at showdown, wrong for building
    an opening range.  Suitedness, connectedness and high kickers all raise how
    much of that equity gets realised; small pairs realise less because they
    fold most flops.
    """
    equity = HAND_EQUITY_VS_RANDOM[code]
    high, low = _rank_index(code[0]), _rank_index(code[1])
    if high == low:
        return equity - (0.020 if high <= 4 else 0.0)
    bonus = 0.022 if code[2] == "s" else 0.0
    gap = high - low
    if gap == 1:
        bonus += 0.012
    elif gap == 2:
        bonus += 0.006
    elif gap >= 5:
        bonus -= 0.010
    if low >= 8:  # a broadway kicker keeps its value postflop
        bonus += 0.008
    return equity + bonus


#: The 169 hands ordered for *range building* rather than for all-in equity.
PLAYABILITY_ORDER = sorted(ALL_CODES, key=lambda c: -_playability(c))
PLAYABILITY_RANK = {code: i for i, code in enumerate(PLAYABILITY_ORDER)}


def top_percent_codes(percent: float) -> List[str]:
    """The strongest ``percent``% of all hands, by combo count, not label count."""
    target = TOTAL_COMBOS * max(0.0, min(100.0, percent)) / 100.0
    chosen: List[str] = []
    used = 0
    for code in PLAYABILITY_ORDER:
        count = len(CODE_COMBOS[code])
        if used + count / 2 > target and chosen:
            break
        chosen.append(code)
        used += count
        if used >= target:
            break
    return chosen


class HandRange:
    """A weighted set of concrete combos."""

    __slots__ = ("weights",)

    def __init__(self, weights: Dict[Combo, float] | None = None):
        self.weights: Dict[Combo, float] = dict(weights or {})

    # ---------------------------------------------------------------- build
    @classmethod
    def parse(cls, text: str) -> "HandRange":
        result = cls()
        if not text:
            return result
        # "top 22%" arrives as two whitespace separated tokens; glue it back.
        text = re.sub(r"(?i)\btop\s+([0-9.]+)\s*%?", r"top\1%", text)
        tokens = [t for t in text.replace(",", " ").split() if t]
        for token in tokens:
            weight = 1.0
            if ":" in token:
                token, weight_text = token.split(":", 1)
                try:
                    weight = float(weight_text)
                except ValueError as exc:
                    raise RangeParseError(f"bad weight in {token!r}") from exc
            result._add_token(token, weight)
        return result

    @classmethod
    def full(cls) -> "HandRange":
        return cls.parse("random")

    @classmethod
    def from_codes(cls, codes: Iterable[str], weight: float = 1.0) -> "HandRange":
        result = cls()
        for code in codes:
            for combo in CODE_COMBOS[code]:
                result.weights[combo] = weight
        return result

    def _add_token(self, token: str, weight: float) -> None:
        lowered = token.lower()
        if lowered in ("random", "any", "all", "100%"):
            for code in ALL_CODES:
                for combo in CODE_COMBOS[code]:
                    self.weights[combo] = weight
            return
        if lowered.startswith("top") or lowered.endswith("%"):
            digits = lowered.replace("top", "").replace("%", "").strip()
            try:
                percent = float(digits)
            except ValueError as exc:
                raise RangeParseError(f"bad percentage token {token!r}") from exc
            for code in top_percent_codes(percent):
                for combo in CODE_COMBOS[code]:
                    self.weights[combo] = weight
            return
        # exact combo like AhKd (two ranks each followed by a real suit char)
        if len(token) == 4 and token[1].lower() in "cdhs" and token[3].lower() in "cdhs":
            cards = parse_cards(token)
            self.weights[tuple(sorted(cards))] = weight
            return
        codes: List[str]
        if token.endswith("+"):
            codes = _expand_plus(token)
        elif "-" in token:
            codes = _expand_span(token)
        else:
            codes = [token.upper()] if len(token) < 3 else [token[:2].upper() + token[2].lower()]
            if len(token) == 2 and token[0].upper() != token[1].upper():
                codes = [token.upper() + "s", token.upper() + "o"]
        for code in codes:
            if code not in CODE_COMBOS:
                raise RangeParseError(f"unknown hand {code!r} (from token {token!r})")
            for combo in CODE_COMBOS[code]:
                self.weights[combo] = weight

    # ----------------------------------------------------------- inspection
    def __len__(self) -> int:
        return len(self.weights)

    def __bool__(self) -> bool:
        return bool(self.weights)

    def __iter__(self) -> Iterator[Combo]:
        return iter(self.weights)

    def __contains__(self, combo: Combo) -> bool:
        return tuple(sorted(combo)) in self.weights

    def weight_of(self, combo: Combo) -> float:
        return self.weights.get(tuple(sorted(combo)), 0.0)

    def total_weight(self) -> float:
        return sum(self.weights.values())

    def percent(self) -> float:
        """Share of all 1326 combos, weights included."""
        return 100.0 * self.total_weight() / TOTAL_COMBOS

    def combos(self) -> List[Combo]:
        return list(self.weights)

    def codes(self) -> List[str]:
        """Grid labels present, strongest first."""
        present = {hand_code(*combo) for combo in self.weights}
        return [code for code in PLAYABILITY_ORDER if code in present]

    # ---------------------------------------------------------- transforms
    def copy(self) -> "HandRange":
        return HandRange(self.weights)

    def union(self, other: "HandRange") -> "HandRange":
        merged = dict(self.weights)
        for combo, weight in other.weights.items():
            merged[combo] = max(merged.get(combo, 0.0), weight)
        return HandRange(merged)

    def remove(self, other: "HandRange") -> "HandRange":
        return HandRange({c: w for c, w in self.weights.items() if c not in other.weights})

    def scaled(self, factor: float) -> "HandRange":
        return HandRange({c: w * factor for c, w in self.weights.items()})

    def without_cards(self, dead: Sequence[int]) -> "HandRange":
        """Card removal: drop every combo blocked by a known card."""
        blocked = set(dead)
        return HandRange({c: w for c, w in self.weights.items()
                          if c[0] not in blocked and c[1] not in blocked})

    def filtered(self, predicate) -> "HandRange":
        return HandRange({c: w for c, w in self.weights.items() if predicate(c)})

    def normalized(self) -> "HandRange":
        peak = max(self.weights.values(), default=0.0)
        if peak <= 0:
            return self.copy()
        return HandRange({c: w / peak for c, w in self.weights.items()})

    # ------------------------------------------------------------ sampling
    def sampler(self) -> "RangeSampler":
        return RangeSampler(self)

    def sample(self, rng: random.Random, blocked_mask: int = 0) -> Combo | None:
        return self.sampler().sample(rng, blocked_mask)

    def __repr__(self) -> str:
        return f"<HandRange {len(self.weights)} combos, {self.percent():.1f}%>"

    def describe(self, max_codes: int = 14) -> str:
        codes = self.codes()
        shown = ", ".join(codes[:max_codes])
        if len(codes) > max_codes:
            shown += f", +{len(codes) - max_codes} more"
        return f"{self.percent():.1f}% ({len(self.weights)} combos): {shown}"


class RangeSampler:
    """Pre-flattened range for tight Monte-Carlo loops."""

    __slots__ = ("combos", "masks", "cumulative", "total")

    def __init__(self, hand_range: HandRange):
        self.combos: List[Combo] = []
        self.masks: List[int] = []
        self.cumulative: List[float] = []
        running = 0.0
        for combo, weight in hand_range.weights.items():
            if weight <= 0:
                continue
            running += weight
            self.combos.append(combo)
            self.masks.append((1 << combo[0]) | (1 << combo[1]))
            self.cumulative.append(running)
        self.total = running

    def __len__(self) -> int:
        return len(self.combos)

    def sample(self, rng: random.Random, blocked_mask: int = 0) -> Combo | None:
        """Draw a combo that avoids ``blocked_mask``; ``None`` if the range is dead."""
        if not self.combos:
            return None
        from bisect import bisect_left

        for _ in range(24):  # rejection sampling is far cheaper than re-weighting
            index = bisect_left(self.cumulative, rng.random() * self.total)
            if index >= len(self.combos):
                index = len(self.combos) - 1
            if not self.masks[index] & blocked_mask:
                return self.combos[index]
        # Dense blockers: fall back to an exact scan over what is still legal.
        legal = [i for i, mask in enumerate(self.masks) if not mask & blocked_mask]
        if not legal:
            return None
        return self.combos[rng.choice(legal)]


def combo_str(combo: Combo) -> str:
    return card_str(combo[0]) + card_str(combo[1])
