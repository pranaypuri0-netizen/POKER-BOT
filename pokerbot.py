"""A Texas Hold'em bot that plays by the book -- single file edition.

Generated from the poker package by tools/build_single_file.py; the package
is the source of truth, this is the copy-and-run version.  Standard library
only, Python 3.10+.

    python3 pokerbot.py                 play; you enter the cards, it decides
    python3 pokerbot.py --players 9
    python3 pokerbot.py --help

Or import it:

    from pokerbot import ByTheBookStrategy, GameState, Action, ActionKind, parse_cards

    state = GameState([100] * 6, small_blind=0.5, big_blind=1.0, hero_seat=1)
    state.hero.hole = parse_cards("AhKh")
    state.apply(Action(ActionKind.RAISE, 3.0))          # UTG opens
    print(ByTheBookStrategy().decide(state).report())
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import re
import sys
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
from enum import IntEnum
from itertools import combinations, product
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple


# --------------------------------------------------------------------------
# Cards   (poker/cards.py)
# --------------------------------------------------------------------------

# Card primitives.
#
# A card is a plain ``int`` in ``[0, 52)`` so that decks, ranges and Monte-Carlo
# loops stay allocation-free and fast:
#
#     card = rank * 4 + suit
#     rank = card >> 2      # 0 = deuce ... 12 = ace
#     suit = card & 3       # 0=c 1=d 2=h 3=s
#
# Everything user facing goes through :func:`parse_cards` / :func:`card_str`,
# which speak the usual ``"AsKd"`` notation.

RANK_CHARS = "23456789TJQKA"
SUIT_CHARS = "cdhs"
SUIT_SYMBOLS = {"c": "♣", "d": "♦", "h": "♥", "s": "♠"}

NUM_CARDS = 52
FULL_DECK: List[int] = list(range(NUM_CARDS))

_RANK_INDEX = {c: i for i, c in enumerate(RANK_CHARS)}
_RANK_INDEX.update({c.lower(): i for i, c in enumerate(RANK_CHARS)})
_SUIT_INDEX = {c: i for i, c in enumerate(SUIT_CHARS)}
_SUIT_INDEX.update({c.upper(): i for i, c in enumerate(SUIT_CHARS)})


class CardParseError(ValueError):
    """Raised when a string cannot be read as a card."""


def make_card(rank: int, suit: int) -> int:
    return rank * 4 + suit


def rank_of(card: int) -> int:
    return card >> 2


def suit_of(card: int) -> int:
    return card & 3


def card_from_str(text: str) -> int:
    """``"As"`` -> int.  Rank first, suit second; case insensitive."""
    text = text.strip()
    if len(text) != 2:
        raise CardParseError(f"{text!r} is not a card (expected 2 characters like 'As')")
    rank_char, suit_char = text[0], text[1]
    if rank_char not in _RANK_INDEX:
        # tolerate "10h"-style typos by pointing at the fix
        raise CardParseError(f"{text!r}: unknown rank {rank_char!r} (use one of {RANK_CHARS}, T for ten)")
    if suit_char not in _SUIT_INDEX:
        raise CardParseError(f"{text!r}: unknown suit {suit_char!r} (use one of {SUIT_CHARS})")
    return make_card(_RANK_INDEX[rank_char], _SUIT_INDEX[suit_char])


def card_str(card: int) -> str:
    return RANK_CHARS[card >> 2] + SUIT_CHARS[card & 3]


def card_pretty(card: int) -> str:
    return RANK_CHARS[card >> 2] + SUIT_SYMBOLS[SUIT_CHARS[card & 3]]


def cards_str(cards: Iterable[int]) -> str:
    return " ".join(card_str(c) for c in cards)


def cards_pretty(cards: Iterable[int]) -> str:
    return " ".join(card_pretty(c) for c in cards)


def parse_cards(text: str) -> List[int]:
    """Parse ``"AsKd"``, ``"As Kd"``, ``"as,kd"`` ... into a list of cards.

    Duplicate cards are rejected -- that is nearly always a typo, and silently
    accepting one would corrupt every equity number downstream.
    """
    if text is None:
        return []
    cleaned = "".join(ch for ch in text if not ch.isspace() and ch not in ",;|")
    if not cleaned:
        return []
    if len(cleaned) % 2 != 0:
        raise CardParseError(f"{text!r} has a dangling character; cards come in rank+suit pairs")
    cards = [card_from_str(cleaned[i:i + 2]) for i in range(0, len(cleaned), 2)]
    seen: set[int] = set()
    for card in cards:
        if card in seen:
            raise CardParseError(f"duplicate card {card_str(card)} in {text!r}")
        seen.add(card)
    return cards


def deck_without(dead: Sequence[int]) -> List[int]:
    """The remaining deck once ``dead`` cards are removed."""
    blocked = set(dead)
    return [c for c in FULL_DECK if c not in blocked]


def cards_mask(cards: Iterable[int]) -> int:
    """52-bit occupancy mask -- fast conflict checks in hot loops."""
    mask = 0
    for card in cards:
        mask |= 1 << card
    return mask


def chips(amount: float) -> str:
    """Format a chip amount without lying about it.

    ``f"{10.5:.2g}"`` renders as "10", which is a bad thing for a bet size to
    do, so round to two decimals and drop trailing zeros instead.
    """
    rounded = round(float(amount) + 0.0, 2)
    if rounded == int(rounded):
        return str(int(rounded))
    return f"{rounded:.2f}".rstrip("0").rstrip(".")


# --------------------------------------------------------------------------
# Hand evaluator   (poker/evaluator.py)
# --------------------------------------------------------------------------

# Exact 5-to-7 card hand evaluator.
#
# ``evaluate(cards)`` returns a single ``int``; bigger is better and equal ints
# mean a genuine chop.  The layout is::
#
#     score = category << 20 | k1 << 16 | k2 << 12 | k3 << 8 | k4 << 4 | k5
#
# with ranks 0..12 packed four bits at a time, most significant kicker first.
# Unused kicker slots are zero, which is safe because two hands in the same
# category always fill exactly the same slots.
#
# The evaluator is direct (no 21-combination loop): suits are counted for the
# flush check and ranks are counted for the pair structure, so a seven card hand
# costs one pass over the cards plus a couple of table lookups.

HIGH_CARD = 0
PAIR = 1
TWO_PAIR = 2
THREE_OF_A_KIND = 3
STRAIGHT = 4
FLUSH = 5
FULL_HOUSE = 6
FOUR_OF_A_KIND = 7
STRAIGHT_FLUSH = 8

CATEGORY_NAMES = [
    "High Card",
    "Pair",
    "Two Pair",
    "Three of a Kind",
    "Straight",
    "Flush",
    "Full House",
    "Four of a Kind",
    "Straight Flush",
]


def _build_straight_table() -> List[int]:
    """mask of 13 rank bits -> rank index of the straight's high card, else -1."""
    table = [-1] * (1 << 13)
    for mask in range(1 << 13):
        high = -1
        # 5-high wheel: A(12) 5(3) 4(2) 3(1) 2(0)
        if mask & 0b1000000001111 == 0b1000000001111:
            high = 3
        for top in range(4, 13):
            window = 0b11111 << (top - 4)
            if mask & window == window:
                high = top
        table[mask] = high
    return table


STRAIGHT_HIGH = _build_straight_table()


def _build_pack_tables() -> tuple:
    """mask -> its top N ranks already packed into the score's kicker slots.

    Doing this with lookups instead of a loop is worth it: the evaluator is the
    hottest function in the whole program by an order of magnitude.
    """
    pack5 = [0] * (1 << 13)
    pack3 = [0] * (1 << 13)
    pack2 = [0] * (1 << 13)
    pack1 = [0] * (1 << 13)
    for mask in range(1 << 13):
        ranks = [rank for rank in range(12, -1, -1) if mask >> rank & 1]
        value = 0
        for slot in range(5):
            value = value << 4 | (ranks[slot] if slot < len(ranks) else 0)
        pack5[mask] = value
        value = 0
        for slot in range(3):
            value = value << 4 | (ranks[slot] if slot < len(ranks) else 0)
        pack3[mask] = value
        pack2[mask] = pack3[mask] >> 4
        pack1[mask] = pack3[mask] >> 8
    return pack5, pack3, pack2, pack1


PACK5, PACK3, PACK2, PACK1 = _build_pack_tables()


def _top_ranks(mask: int, count: int) -> List[int]:
    """The ``count`` highest set rank bits, high first."""
    out: List[int] = []
    for rank in range(12, -1, -1):
        if mask >> rank & 1:
            out.append(rank)
            if len(out) == count:
                break
    return out


def _score(category: int, kickers: Sequence[int]) -> int:
    value = category
    for slot in range(5):
        value = value << 4 | (kickers[slot] if slot < len(kickers) else 0)
    return value


def evaluate(cards: Sequence[int]) -> int:
    """Score the best five card hand inside ``cards`` (5, 6 or 7 cards)."""
    rank_counts = _ZERO_RANKS[:]
    suit_counts = [0, 0, 0, 0]
    suit_masks = [0, 0, 0, 0]
    rank_mask = 0
    for card in cards:
        rank = card >> 2
        suit = card & 3
        rank_counts[rank] += 1
        suit_counts[suit] += 1
        suit_masks[suit] |= 1 << rank
        rank_mask |= 1 << rank

    # A flush needs five of one suit, so at most one suit can qualify.
    if suit_counts[0] >= 5 or suit_counts[1] >= 5 or suit_counts[2] >= 5 or suit_counts[3] >= 5:
        for suit in range(4):
            if suit_counts[suit] >= 5:
                flush_mask = suit_masks[suit]
                straight_high = STRAIGHT_HIGH[flush_mask]
                if straight_high >= 0:
                    return STRAIGHT_FLUSH << 20 | straight_high << 16
                return FLUSH << 20 | PACK5[flush_mask]

    quads = -1
    trips = -1
    trips2 = -1
    pair = -1
    pair2 = -1
    for rank in range(12, -1, -1):
        count = rank_counts[rank]
        if count < 2:
            continue
        if count == 4:
            quads = rank
        elif count == 3:
            if trips < 0:
                trips = rank
            elif trips2 < 0:
                trips2 = rank
        else:
            if pair < 0:
                pair = rank
            elif pair2 < 0:
                pair2 = rank

    if quads >= 0:
        return FOUR_OF_A_KIND << 20 | quads << 16 | PACK1[rank_mask & ~(1 << quads)] << 12

    if trips >= 0 and (pair >= 0 or trips2 >= 0):
        # Second trips plays as the pair; only its top two cards can be used.
        kicker_pair = pair if pair > trips2 else trips2
        return FULL_HOUSE << 20 | trips << 16 | kicker_pair << 12

    straight_high = STRAIGHT_HIGH[rank_mask]
    if straight_high >= 0:
        return STRAIGHT << 20 | straight_high << 16

    if trips >= 0:
        return THREE_OF_A_KIND << 20 | trips << 16 | PACK2[rank_mask & ~(1 << trips)] << 8

    if pair2 >= 0:
        rest = rank_mask & ~(1 << pair) & ~(1 << pair2)
        return TWO_PAIR << 20 | pair << 16 | pair2 << 12 | PACK1[rest] << 8

    if pair >= 0:
        return PAIR << 20 | pair << 16 | PACK3[rank_mask & ~(1 << pair)] << 4

    return HIGH_CARD << 20 | PACK5[rank_mask]


_ZERO_RANKS = [0] * 13


def category_of(score: int) -> int:
    return score >> 20


def category_name(score: int) -> str:
    return CATEGORY_NAMES[score >> 20]


def kickers_of(score: int) -> Tuple[int, ...]:
    return tuple(score >> shift & 0xF for shift in (16, 12, 8, 4, 0))


def describe(score: int) -> str:
    """Readable hand name, e.g. ``"Two Pair, Aces and Nines"``."""
    category = score >> 20
    k = kickers_of(score)
    name = lambda r: RANK_CHARS[r]  # noqa: E731 - terse on purpose, used a lot below
    plural = {
        12: "Aces", 11: "Kings", 10: "Queens", 9: "Jacks", 8: "Tens", 7: "Nines",
        6: "Eights", 5: "Sevens", 4: "Sixes", 3: "Fives", 2: "Fours", 1: "Threes", 0: "Deuces",
    }
    if category == STRAIGHT_FLUSH:
        return "Royal Flush" if k[0] == 12 else f"Straight Flush, {name(k[0])} high"
    if category == FOUR_OF_A_KIND:
        return f"Four of a Kind, {plural[k[0]]}"
    if category == FULL_HOUSE:
        return f"Full House, {plural[k[0]]} full of {plural[k[1]]}"
    if category == FLUSH:
        return f"Flush, {name(k[0])} high"
    if category == STRAIGHT:
        return f"Straight, {name(k[0])} high"
    if category == THREE_OF_A_KIND:
        return f"Three of a Kind, {plural[k[0]]}"
    if category == TWO_PAIR:
        return f"Two Pair, {plural[k[0]]} and {plural[k[1]]}"
    if category == PAIR:
        return f"Pair of {plural[k[0]]}"
    return f"High Card, {name(k[0])}"


def best_five(cards: Sequence[int]) -> List[int]:
    """The actual five cards making the best hand (for display only -- slow path)."""

    if len(cards) <= 5:
        return list(cards)
    return list(max(combinations(cards, 5), key=evaluate))


def compare(hand_a: Sequence[int], hand_b: Sequence[int]) -> int:
    """-1 / 0 / +1 for ``hand_b`` better, chop, ``hand_a`` better."""
    score_a, score_b = evaluate(hand_a), evaluate(hand_b)
    return (score_a > score_b) - (score_a < score_b)


def hand_repr(cards: Iterable[int]) -> str:
    return " ".join(card_str(c) for c in cards)


# --------------------------------------------------------------------------
# Preflop strength table (generated)   (poker/preflop_strength.py)
# --------------------------------------------------------------------------

# All-in equity of every starting hand against one random hand.
#
# Generated by tools/gen_preflop_strength.py (40,000 trials per hand).
# Do not edit by hand -- rerun the generator instead.

HAND_EQUITY_VS_RANDOM = {
    "AA": 0.8542,
    "KK": 0.8220,
    "QQ": 0.7997,
    "JJ": 0.7739,
    "TT": 0.7523,
    "99": 0.7215,
    "88": 0.6909,
    "AKs": 0.6719,
    "77": 0.6587,
    "AQs": 0.6574,
    "AKo": 0.6562,
    "AJs": 0.6557,
    "ATs": 0.6469,
    "AQo": 0.6448,
    "AJo": 0.6376,
    "KQs": 0.6332,
    "66": 0.6324,
    "KJs": 0.6290,
    "A9s": 0.6279,
    "ATo": 0.6230,
    "A8s": 0.6210,
    "KTs": 0.6186,
    "A7s": 0.6100,
    "KQo": 0.6099,
    "KJo": 0.6088,
    "A9o": 0.6082,
    "55": 0.6052,
    "QJs": 0.6031,
    "K9s": 0.6016,
    "KTo": 0.6003,
    "A5s": 0.5991,
    "A6s": 0.5980,
    "A8o": 0.5965,
    "QTs": 0.5929,
    "A4s": 0.5898,
    "A7o": 0.5895,
    "K8s": 0.5873,
    "A3s": 0.5839,
    "K9o": 0.5804,
    "QJo": 0.5797,
    "A2s": 0.5787,
    "JTs": 0.5776,
    "A6o": 0.5775,
    "K7s": 0.5775,
    "A5o": 0.5743,
    "QTo": 0.5730,
    "Q9s": 0.5727,
    "44": 0.5705,
    "K6s": 0.5669,
    "A4o": 0.5654,
    "K8o": 0.5609,
    "A3o": 0.5600,
    "Q8s": 0.5590,
    "K5s": 0.5582,
    "J9s": 0.5571,
    "K4s": 0.5559,
    "Q9o": 0.5546,
    "JTo": 0.5535,
    "K7o": 0.5474,
    "A2o": 0.5460,
    "Q7s": 0.5441,
    "K3s": 0.5434,
    "K6o": 0.5434,
    "J8s": 0.5424,
    "T9s": 0.5423,
    "Q6s": 0.5383,
    "K5o": 0.5355,
    "33": 0.5348,
    "J9o": 0.5343,
    "K2s": 0.5337,
    "Q8o": 0.5323,
    "Q5s": 0.5285,
    "Q4s": 0.5228,
    "K4o": 0.5220,
    "T8s": 0.5214,
    "J7s": 0.5193,
    "T9o": 0.5189,
    "Q7o": 0.5162,
    "J8o": 0.5143,
    "K3o": 0.5143,
    "Q3s": 0.5133,
    "Q6o": 0.5071,
    "98s": 0.5064,
    "22": 0.5064,
    "Q5o": 0.5047,
    "Q2s": 0.5045,
    "J6s": 0.5031,
    "K2o": 0.5026,
    "J7o": 0.5021,
    "T7s": 0.5010,
    "J5s": 0.4969,
    "97s": 0.4950,
    "T8o": 0.4936,
    "J4s": 0.4933,
    "T6s": 0.4923,
    "Q4o": 0.4913,
    "98o": 0.4840,
    "Q3o": 0.4836,
    "J3s": 0.4789,
    "J6o": 0.4786,
    "87s": 0.4785,
    "T7o": 0.4779,
    "J2s": 0.4753,
    "96s": 0.4745,
    "Q2o": 0.4732,
    "T5s": 0.4721,
    "T4s": 0.4682,
    "97o": 0.4677,
    "J5o": 0.4653,
    "J4o": 0.4628,
    "95s": 0.4607,
    "T6o": 0.4607,
    "86s": 0.4586,
    "T3s": 0.4556,
    "J3o": 0.4544,
    "76s": 0.4519,
    "87o": 0.4496,
    "T2s": 0.4479,
    "85s": 0.4459,
    "96o": 0.4455,
    "T5o": 0.4427,
    "J2o": 0.4422,
    "94s": 0.4394,
    "75s": 0.4360,
    "86o": 0.4345,
    "T4o": 0.4335,
    "65s": 0.4330,
    "93s": 0.4308,
    "84s": 0.4294,
    "T3o": 0.4258,
    "76o": 0.4249,
    "95o": 0.4236,
    "92s": 0.4219,
    "T2o": 0.4198,
    "74s": 0.4187,
    "85o": 0.4149,
    "54s": 0.4143,
    "64s": 0.4117,
    "83s": 0.4093,
    "75o": 0.4071,
    "94o": 0.4066,
    "82s": 0.4032,
    "73s": 0.4016,
    "93o": 0.3980,
    "53s": 0.3971,
    "65o": 0.3971,
    "84o": 0.3960,
    "63s": 0.3948,
    "92o": 0.3896,
    "43s": 0.3870,
    "64o": 0.3844,
    "74o": 0.3842,
    "54o": 0.3803,
    "72s": 0.3796,
    "62s": 0.3753,
    "52s": 0.3736,
    "42s": 0.3703,
    "83o": 0.3701,
    "63o": 0.3680,
    "82o": 0.3672,
    "73o": 0.3671,
    "32s": 0.3630,
    "53o": 0.3627,
    "43o": 0.3516,
    "52o": 0.3435,
    "72o": 0.3424,
    "62o": 0.3417,
    "42o": 0.3283,
    "32o": 0.3220,
}

#: The 169 starting hands, strongest first.
HAND_STRENGTH_ORDER = list(HAND_EQUITY_VS_RANDOM)

#: 0 = strongest hand, 168 = weakest.
HAND_RANK = {code: i for i, code in enumerate(HAND_STRENGTH_ORDER)}


# --------------------------------------------------------------------------
# Ranges   (poker/ranges.py)
# --------------------------------------------------------------------------

# Hand ranges: the 169 hand grid, standard range notation, and weighted combos.
#
# A *combo* is a concrete two card holding stored as a sorted ``(int, int)``
# tuple.  A :class:`HandRange` maps combos to weights in ``[0, 1]``, so a range
# can say "3-bet AJs 50% of the time" rather than pretending poker is a set of
# yes/no rules.
#
# Supported notation (comma or whitespace separated, case insensitive)::
#
#     AA  AKs  AKo  AK          pair / suited / offsuit / both
#     22+  ATs+  KQo+           "and better", walking up the grid
#     JJ-88  A5s-A2s  T9s-76s   explicit spans
#     AhKd  AhKh                exact combos
#     top 15%                   the strongest N% of the 169 hand grid
#     AJs:0.5                   an explicit weight on any token above
#     random / any              all 1326 combos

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


# --------------------------------------------------------------------------
# Equity   (poker/equity.py)
# --------------------------------------------------------------------------

# Equity: how often a holding wins, given what the opponents can hold.
#
# Three jobs live here:
#
# * :func:`hand_equity` -- hero's equity against one or more opponent ranges.
#   Exact by enumeration when the remaining tree is small, Monte-Carlo otherwise.
# * :func:`range_equity_map` -- every combo in a range scored against another
#   range on a board.  This is what lets the bot ask "which part of villain's
#   range can actually continue?" instead of guessing.
# * :func:`hand_potential` -- how hero's equity is distributed over runouts,
#   which separates made hands from draws with the same raw equity.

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


# --------------------------------------------------------------------------
# Board texture and hand classification   (poker/board.py)
# --------------------------------------------------------------------------

# Board texture and made-hand classification.
#
# The strategy layer needs to answer questions a solver answers implicitly:
# is this board dry or wet, who does it favour, and what exactly is hero
# holding -- a made hand, a draw, or air with backdoor outs.

# Made-hand buckets, coarse enough to reason about and fine enough to bet with.
AIR = 0
WEAK_PAIR = 1          # bottom pair / weak underpair, ace high with backdoors
MEDIUM_PAIR = 2        # middle pair, weak top pair
STRONG_PAIR = 3        # good top pair, overpair
TWO_PAIR_PLUS = 4      # two pair, sets
MONSTER = 5            # straights, flushes, boats and better

BUCKET_NAMES = {
    AIR: "air",
    WEAK_PAIR: "weak pair",
    MEDIUM_PAIR: "medium pair",
    STRONG_PAIR: "strong pair",
    TWO_PAIR_PLUS: "two pair+",
    MONSTER: "monster",
}


@dataclass(frozen=True)
class BoardTexture:
    cards: Tuple[int, ...]
    paired: bool
    trips: bool
    suit_counts: Tuple[int, ...]
    flush_possible: bool          # three or more of a suit are out
    flush_draw_possible: bool     # exactly two of a suit are out
    straight_possible: bool
    connectedness: float          # 0 = disconnected, 1 = four to a straight
    high_card: int
    broadway_count: int
    wetness: float                # 0 = dry (K72r), 1 = soaking (JT9ss)

    @property
    def street(self) -> str:
        return {0: "preflop", 3: "flop", 4: "turn", 5: "river"}[len(self.cards)]

    def describe(self) -> str:
        if not self.cards:
            return "preflop"
        parts: List[str] = []
        parts.append("paired" if self.paired else "unpaired")
        top_suit = max(self.suit_counts)
        parts.append({1: "rainbow", 2: "two-tone", 3: "monotone", 4: "monotone", 5: "monotone"}[top_suit])
        if self.connectedness >= 0.66:
            parts.append("connected")
        elif self.connectedness >= 0.33:
            parts.append("semi-connected")
        parts.append(f"{RANK_CHARS[self.high_card]}-high")
        wet = "dry" if self.wetness < 0.33 else ("wet" if self.wetness > 0.6 else "medium")
        return f"{', '.join(parts)} ({wet}, wetness {self.wetness:.2f})"


def analyze_board(board: Sequence[int]) -> BoardTexture:
    cards = tuple(board)
    if not cards:
        return BoardTexture(cards, False, False, (0, 0, 0, 0), False, False, False, 0.0, 0, 0, 0.0)

    ranks = sorted((c >> 2 for c in cards), reverse=True)
    rank_set = set(ranks)
    counts: dict[int, int] = {}
    for rank in ranks:
        counts[rank] = counts.get(rank, 0) + 1
    suit_counts = [0, 0, 0, 0]
    for card in cards:
        suit_counts[card & 3] += 1
    top_suit = max(suit_counts)

    paired = any(count >= 2 for count in counts.values())
    trips = any(count >= 3 for count in counts.values())

    # Connectedness: the densest five-rank window the board sits in.
    best_window = 0
    for low in range(0, 9):
        window = set(range(low, low + 5))
        best_window = max(best_window, len(rank_set & window))
    if 12 in rank_set:  # ace plays low for the wheel too
        best_window = max(best_window, len({r for r in rank_set if r <= 3} | {12}) )
    connectedness = max(0.0, (best_window - 1) / 3.0) if len(cards) >= 3 else 0.0
    connectedness = min(1.0, connectedness)

    straight_possible = _straight_possible(cards)
    broadway = sum(1 for rank in ranks if rank >= 8)

    wetness = 0.0
    wetness += 0.34 * min(1.0, connectedness)
    if top_suit >= 3:
        wetness += 0.34
    elif top_suit == 2:
        wetness += 0.20
    if straight_possible:
        wetness += 0.18
    if broadway >= 2:
        wetness += 0.08
    if paired:
        wetness -= 0.10  # paired boards hit fewer continuing hands
    wetness = max(0.0, min(1.0, wetness))

    return BoardTexture(
        cards=cards,
        paired=paired,
        trips=trips,
        suit_counts=tuple(suit_counts),
        flush_possible=top_suit >= 3,
        flush_draw_possible=top_suit == 2,
        straight_possible=straight_possible,
        connectedness=connectedness,
        high_card=ranks[0],
        broadway_count=broadway,
        wetness=wetness,
    )


def _straight_possible(board: Sequence[int]) -> bool:
    """Could any two hole cards make a straight with this board?"""
    ranks = {c >> 2 for c in board}
    for low in range(-1, 9):
        window = set(range(low, low + 5)) if low >= 0 else {12, 0, 1, 2, 3}
        if len(ranks & window) >= 3:
            return True
    return False


@dataclass
class HandAnalysis:
    """Everything the strategy layer wants to know about hero's holding."""

    score: int
    category: int
    bucket: int
    pair_kind: str = ""            # "top", "over", "middle", "bottom", "pocket", ""
    kicker: int = -1
    flush_draw: bool = False
    nut_flush_draw: bool = False
    backdoor_flush: bool = False
    open_ended: bool = False
    gutshot: bool = False
    backdoor_straight: bool = False
    overcards: int = 0
    uses_both_cards: bool = False
    outs: int = 0
    blockers: List[str] = field(default_factory=list)

    @property
    def has_draw(self) -> bool:
        return self.flush_draw or self.open_ended or self.gutshot

    @property
    def is_made(self) -> bool:
        return self.bucket >= MEDIUM_PAIR

    def describe(self) -> str:

        parts = [describe(self.score)]
        if self.pair_kind:
            parts[0] += f" ({self.pair_kind})"
        draws = []
        if self.nut_flush_draw:
            draws.append("nut flush draw")
        elif self.flush_draw:
            draws.append("flush draw")
        if self.open_ended:
            draws.append("open-ended")
        elif self.gutshot:
            draws.append("gutshot")
        if self.backdoor_flush:
            draws.append("bd flush")
        if self.backdoor_straight:
            draws.append("bd straight")
        if draws:
            parts.append(" + ".join(draws))
        if self.outs:
            parts.append(f"{self.outs} outs")
        if self.blockers:
            parts.append("blocks " + "/".join(self.blockers))
        return " | ".join(parts)


def analyze_hand(hole: Sequence[int], board: Sequence[int]) -> HandAnalysis:
    """Classify hero's holding on this board."""
    hole = list(hole)
    board = list(board)
    if not board:
        # Preflop there is no board to classify against; a pocket pair is the
        # only "made" hand there is.
        paired = hole[0] >> 2 == hole[1] >> 2
        return HandAnalysis(score=0, category=PAIR if paired else 0,
                            bucket=STRONG_PAIR if paired else AIR)

    score = evaluate(hole + board)
    category = category_of(score)
    texture = analyze_board(board)
    board_ranks = sorted((c >> 2 for c in board), reverse=True)
    hole_ranks = sorted((c >> 2 for c in hole), reverse=True)

    analysis = HandAnalysis(score=score, category=category, bucket=AIR)

    # -------------------------------------------------------------- draws
    suit_counts = [0, 0, 0, 0]
    for card in hole + board:
        suit_counts[card & 3] += 1
    for suit in range(4):
        hole_in_suit = sum(1 for c in hole if c & 3 == suit)
        if suit_counts[suit] == 4 and hole_in_suit >= 1 and len(board) < 5:
            analysis.flush_draw = True
            highest_missing = max(
                (r for r in range(12, -1, -1) if (r * 4 + suit) not in hole + board), default=-1
            )
            hole_high = max((c >> 2 for c in hole if c & 3 == suit), default=-1)
            analysis.nut_flush_draw = hole_high > highest_missing
        elif suit_counts[suit] == 3 and hole_in_suit >= 1 and len(board) == 3:
            analysis.backdoor_flush = True

    open_ended, gutshot, backdoor = _straight_draws(hole, board)
    analysis.open_ended = open_ended
    analysis.gutshot = gutshot and not open_ended
    analysis.backdoor_straight = backdoor and not (open_ended or gutshot)

    # ------------------------------------------------------------- made hands
    if category >= STRAIGHT:
        analysis.bucket = MONSTER
    elif category in (THREE_OF_A_KIND, TWO_PAIR):
        analysis.bucket = TWO_PAIR_PLUS
        # Two pair using only the board plus one card is far weaker than it looks.
        analysis.uses_both_cards = _uses_both(hole, board, score)
        if category == TWO_PAIR and not analysis.uses_both_cards:
            analysis.bucket = STRONG_PAIR
    elif category == PAIR:
        analysis.bucket, analysis.pair_kind, analysis.kicker = _classify_pair(hole_ranks, board_ranks)
    else:
        analysis.overcards = sum(1 for r in hole_ranks if r > board_ranks[0])
        if analysis.overcards == 2 and hole_ranks[0] >= 11:
            analysis.bucket = AIR

    if category in (FULL_HOUSE, FOUR_OF_A_KIND, STRAIGHT_FLUSH, FLUSH, STRAIGHT):
        analysis.uses_both_cards = _uses_both(hole, board, score)

    # ------------------------------------------------------------------ outs
    outs = 0
    if analysis.flush_draw:
        outs += 9
    if analysis.open_ended:
        outs += 8 if not analysis.flush_draw else 6  # avoid double counting suited outs
    elif analysis.gutshot:
        outs += 4 if not analysis.flush_draw else 3
    if analysis.bucket == AIR and analysis.overcards and not analysis.has_draw:
        outs += 3 * analysis.overcards
    analysis.outs = outs
    analysis.blockers = _blockers(hole, board, texture)
    return analysis


def _classify_pair(hole_ranks: List[int], board_ranks: List[int]) -> Tuple[int, str, int]:
    top_board = board_ranks[0]
    if hole_ranks[0] == hole_ranks[1]:  # pocket pair
        if hole_ranks[0] > top_board:
            return STRONG_PAIR, "over", -1
        if hole_ranks[0] > board_ranks[-1]:
            return MEDIUM_PAIR, "pocket (middle)", -1
        return WEAK_PAIR, "pocket (under)", -1
    paired_rank = next((r for r in hole_ranks if r in board_ranks), None)
    if paired_rank is None:
        return AIR, "", -1
    kicker = next(r for r in hole_ranks if r != paired_rank)
    if paired_rank == top_board:
        if kicker >= 11 or kicker == 12:
            return STRONG_PAIR, "top pair, good kicker", kicker
        if kicker >= 8:
            return STRONG_PAIR, "top pair, medium kicker", kicker
        return MEDIUM_PAIR, "top pair, weak kicker", kicker
    if paired_rank >= board_ranks[min(1, len(board_ranks) - 1)]:
        return MEDIUM_PAIR, "middle pair", kicker
    return WEAK_PAIR, "bottom pair", kicker


def _uses_both(hole: Sequence[int], board: Sequence[int], score: int) -> bool:
    """Does hero's hand actually improve on what the board alone makes?"""
    if len(board) < 5:
        return True
    return score > evaluate(list(board))


def _straight_draws(hole: Sequence[int], board: Sequence[int]) -> Tuple[bool, bool, bool]:
    """``(open_ended, gutshot, backdoor)`` -- straight draws only.

    Counted by dealing every remaining card rather than by pattern matching, so
    odd shapes (double gutshots, a board that already holds four to a straight)
    come out right without a table of special cases.
    """
    if len(board) >= 5:
        return False, False, False
    if category_of(evaluate(list(hole) + list(board))) >= STRAIGHT:
        return False, False, False
    known = set(hole) | set(board)
    improving = 0
    for card in FULL_DECK:
        if card in known:
            continue
        if category_of(evaluate(list(hole) + list(board) + [card])) == STRAIGHT:
            improving += 1
    ranks_hitting = improving / 4.0
    open_ended = ranks_hitting >= 1.75      # two distinct ranks complete it
    gutshot = 0 < ranks_hitting < 1.75
    backdoor = False
    if not open_ended and not gutshot and len(board) == 3:
        # Three to a straight inside one five-rank window, using a hole card.
        all_ranks = {c >> 2 for c in list(hole) + list(board)}
        for low in range(0, 9):
            window = set(range(low, low + 5))
            if len(all_ranks & window) >= 3 and any((c >> 2) in window for c in hole):
                backdoor = True
                break
    return open_ended, gutshot, backdoor


def _blockers(hole: Sequence[int], board: Sequence[int], texture: BoardTexture) -> List[str]:
    """Which parts of villain's range hero's own cards make less likely."""
    out: List[str] = []
    hole_ranks = [c >> 2 for c in hole]
    if texture.cards:
        top = texture.high_card
        if top in hole_ranks:
            out.append("top pair")
        if 12 in hole_ranks and texture.high_card != 12:
            out.append("overpair/AX")
    if texture.flush_possible or texture.flush_draw_possible:
        flush_suit = max(range(4), key=lambda s: texture.suit_counts[s])
        for card in hole:
            if card & 3 == flush_suit and card >> 2 >= 10:
                out.append("nut flush")
                break
    return out


# --------------------------------------------------------------------------
# Preflop charts   (poker/charts.py)
# --------------------------------------------------------------------------

# Preflop reference charts -- the "book" the bot plays by.
#
# Positions collapse into six buckets so one set of charts covers 6-max and
# full-ring tables:
#
#     EARLY   UTG / UTG+1 / UTG+2 / LJ
#     MIDDLE  HJ
#     CUTOFF  CO
#     BUTTON  BTN (and the heads-up button)
#     SB, BB  the blinds
#
# Ranges are written in the notation :mod:`poker.ranges` understands, and a
# trailing ``:x`` is a frequency -- ``"AJs:0.5"`` means three-bet it half the
# time.  Those mixes are what stop the bot from being trivially readable.
#
# Everything here assumes roughly 100bb.  Short stacks are handled separately by
# :func:`shove_range`, deep stacks by the strategy layer's SPR logic.

EARLY, MIDDLE, CUTOFF, BUTTON, SB, BB = "EARLY", "MIDDLE", "CUTOFF", "BUTTON", "SB", "BB"
BUCKET_ORDER = [EARLY, MIDDLE, CUTOFF, BUTTON, SB, BB]

_POSITION_BUCKETS = {
    "UTG": EARLY, "UTG+1": EARLY, "UTG+2": EARLY, "MP": EARLY, "MP1": EARLY,
    "MP2": EARLY, "MP3": EARLY, "LJ": EARLY, "HJ": MIDDLE, "CO": CUTOFF,
    "BTN": BUTTON, "BTN/SB": BUTTON, "SB": SB, "BB": BB,
}


def bucket_of(position: str) -> str:
    return _POSITION_BUCKETS.get(position.upper(), MIDDLE)


def is_in_position(hero_bucket: str, villain_bucket: str) -> bool:
    """Does hero act after villain postflop?"""
    order = {SB: 0, BB: 1, EARLY: 2, MIDDLE: 3, CUTOFF: 4, BUTTON: 5}
    return order[hero_bucket] > order[villain_bucket]


# ---------------------------------------------------------------- opening
#: Raise-first-in ranges.  Percentages land near the standard 6-max defaults:
#: ~15% UTG, ~19% HJ, ~26% CO, ~44% BTN, ~40% SB.
RFI_RANGES: Dict[str, str] = {
    EARLY: "55+, A8s+, A5s-A4s, KTs+, QTs+, J9s+, T9s, 98s, AJo+, KQo",
    MIDDLE: "55+, A7s+, A5s-A2s, K9s+, Q9s+, J8s+, T8s+, 97s+, 87s, 76s, ATo+, KJo+, QJo",
    CUTOFF: ("33+, A2s+, K7s+, Q8s+, J8s+, T7s+, 96s+, 86s+, 75s+, 65s, 54s, "
             "A9o+, A5o, KTo+, QTo+, JTo"),
    BUTTON: ("22+, A2s+, K4s+, Q6s+, J7s+, T6s+, 96s+, 85s+, 74s+, 64s+, 53s+, "
             "A2o+, K8o+, Q9o+, J9o+, T9o, 98o"),
    SB: ("22+, A2s+, K5s+, Q7s+, J7s+, T7s+, 96s+, 86s+, 75s+, 65s, 54s, "
         "A7o+, A5o-A4o, K9o+, Q9o+, J9o+, T9o"),
    BB: "22+, A2s+, K2s+, Q4s+, J6s+, T6s+, 95s+, 85s+, 74s+, 64s+, 54s, A2o+, K8o+, Q9o+, J9o+, T9o",
}

#: Standard open sizes in big blinds.  Bigger from the small blind because
#: being out of position costs equity that extra fold equity has to pay for.
OPEN_SIZES: Dict[str, float] = {
    EARLY: 2.5, MIDDLE: 2.5, CUTOFF: 2.5, BUTTON: 2.5, SB: 3.0, BB: 3.0,
}


# ------------------------------------------------------------- facing a raise
# Keyed (hero bucket, opener bucket).  "value" three-bets for value, "bluff"
# three-bets as a semi-bluff (blocker-driven), "call" flats.
VS_OPEN: Dict[Tuple[str, str], Dict[str, str]] = {
    # ---- in position against an early open: tight, mostly flatting
    (CUTOFF, EARLY): {
        "value": "QQ+, AKs, AKo, AQs:0.5",
        "bluff": "A5s-A3s, KJs:0.4",
        "call": "JJ-77, AQs:0.5, AJs, ATs, KQs, KJs, QJs, JTs, T9s, AQo",
    },
    (BUTTON, EARLY): {
        "value": "QQ+, AKs, AKo, AQs:0.6",
        "bluff": "A5s-A2s, KJs:0.4, QJs:0.3",
        "call": "JJ-55, AQs:0.4, AJs, ATs, KQs, KJs, KTs, QJs, QTs, JTs, T9s, 98s, AQo, AJo, KQo",
    },
    (SB, EARLY): {
        "value": "QQ+, AKs, AKo, AQs, JJ:0.5",
        "bluff": "A5s-A3s, KJs:0.3",
        "call": "JJ:0.5, TT-88, AJs, ATs, KQs, QJs, JTs",
    },
    (BB, EARLY): {
        "value": "QQ+, AKs, AKo, AQs:0.6, JJ:0.4",
        "bluff": "A5s-A2s, K9s:0.3, 76s:0.2",
        "call": ("JJ:0.6, TT-22, AQs:0.4, AJs, ATs, A9s-A6s, KQs, KJs, KTs, K9s, QJs, QTs, Q9s, "
                 "JTs, J9s, T9s, T8s, 98s, 87s, 76s, 65s, AQo, AJo, ATo, KQo, KJo, QJo, JTo"),
    },
    # ---- against a middle open: a little wider
    (CUTOFF, MIDDLE): {
        "value": "JJ+, AKs, AKo, AQs",
        "bluff": "A5s-A3s, KJs:0.5, QJs:0.3",
        "call": "TT-66, AJs, ATs, KQs, KJs, QJs, JTs, T9s, AQo",
    },
    (BUTTON, MIDDLE): {
        "value": "JJ+, AKs, AKo, AQs",
        "bluff": "A5s-A2s, KTs:0.4, QTs:0.3, 87s:0.2",
        "call": "TT-55, AJs, ATs, KQs, KJs, KTs, QJs, QTs, JTs, T9s, 98s, AQo, AJo, KQo",
    },
    (SB, MIDDLE): {
        "value": "JJ+, AKs, AKo, AQs, AQo:0.4",
        "bluff": "A5s-A3s, KJs:0.4, KTs:0.3",
        "call": "TT-88, AJs, ATs, KQs, QJs, JTs",
    },
    (BB, MIDDLE): {
        "value": "JJ+, AKs, AKo, AQs, TT:0.4",
        "bluff": "A5s-A2s, K9s:0.4, Q9s:0.2, 76s:0.3, 65s:0.2",
        "call": ("TT:0.6, 99-22, AJs, ATs, A9s-A2s, KQs, KJs, KTs, K9s, QJs, QTs, Q9s, JTs, J9s, "
                 "T9s, T8s, 98s, 87s, 76s, 65s, 54s, AQo, AJo, ATo, A9o, KQo, KJo, KTo, QJo, QTo, JTo"),
    },
    # ---- against a cutoff open
    (BUTTON, CUTOFF): {
        "value": "TT+, AKs, AKo, AQs, AQo:0.5, AJs:0.5",
        "bluff": "A5s-A2s, K9s:0.5, QTs:0.4, JTs:0.3, 87s:0.3",
        "call": "99-44, AJs:0.5, ATs, A9s, KQs, KJs, KTs, QJs, QTs, JTs, T9s, 98s, AJo, KQo",
    },
    (SB, CUTOFF): {
        "value": "TT+, AKs, AKo, AQs, AQo, AJs:0.5",
        "bluff": "A5s-A2s, KJs:0.5, KTs:0.4, QJs:0.3",
        "call": "99-77, AJs:0.5, ATs, KQs, QJs, JTs, T9s",
    },
    (BB, CUTOFF): {
        "value": "TT+, AKs, AKo, AQs, AQo:0.6, AJs:0.4",
        "bluff": "A5s-A2s, K9s:0.5, Q9s:0.3, J9s:0.3, 87s:0.4, 76s:0.3, 65s:0.3",
        "call": ("99-22, AJs:0.6, ATs, A9s-A2s, KQs, KJs, KTs, K9s, K8s, QJs, QTs, Q9s, JTs, J9s, "
                 "T9s, T8s, 98s, 97s, 87s, 76s, 65s, 54s, AQo:0.4, AJo, ATo, A9o, A8o, KQo, KJo, "
                 "KTo, K9o, QJo, QTo, Q9o, JTo, J9o, T9o"),
    },
    # ---- against a button or small blind steal: defend hard
    (SB, BUTTON): {
        "value": "99+, AKs, AKo, AQs, AQo, AJs, ATs:0.5, KQs",
        "bluff": "A5s-A2s, KJs, KTs, QJs, QTs:0.5, JTs:0.5",
        "call": "88-66, ATs:0.5, A9s, KJo:0.5, QJo:0.3",
    },
    (BB, BUTTON): {
        "value": "99+, AKs, AKo, AQs, AQo, AJs, AJo:0.4, KQs",
        "bluff": "A5s-A2s, K9s:0.6, Q9s:0.4, J9s:0.4, T8s:0.3, 98s:0.4, 87s:0.4, 76s:0.4, 65s:0.4",
        "call": ("88-22, ATs, A9s-A2s, KJs, KTs, K9s-K2s, QJs, QTs, Q9s-Q6s, JTs, J9s, J8s, T9s, "
                 "T8s, T7s, 98s, 97s, 87s, 86s, 76s, 75s, 65s, 64s, 54s, AJo:0.6, ATo, A9o-A2o, "
                 "KQo, KJo, KTo, K9o, K8o, QJo, QTo, Q9o, JTo, J9o, T9o, T8o, 98o, 87o"),
    },
    (BB, SB): {
        "value": "88+, AKs, AKo, AQs, AQo, AJs, AJo:0.5, KQs, KJs:0.5",
        "bluff": "A5s-A2s, K9s:0.5, Q9s:0.4, J9s:0.4, T8s:0.4, 98s:0.4, 87s:0.4, 76s:0.4, 65s:0.4",
        "call": ("77-22, ATs, A9s-A2s, KJs:0.5, KTs, K9s-K2s, QJs, QTs, Q9s-Q5s, JTs, J9s, J7s+, "
                 "T9s, T8s, T7s, 98s, 97s, 87s, 86s, 76s, 75s, 65s, 64s, 54s, 53s, AJo:0.5, ATo, "
                 "A9o-A2o, KQo, KJo, KTo, K9o, K8o, K7o, QJo, QTo, Q9o, Q8o, JTo, J9o, J8o, T9o, "
                 "T8o, 98o, 97o, 87o, 76o"),
    },
}

#: Fallback when a (hero, opener) pair has no explicit chart: three-bet the top
#: slice and flat the next one, widened by how late hero acts.
_FALLBACK_WIDTH = {EARLY: 0.55, MIDDLE: 0.7, CUTOFF: 0.9, BUTTON: 1.15, SB: 0.85, BB: 1.4}


def vs_open_chart(hero_bucket: str, opener_bucket: str) -> Dict[str, str]:
    chart = VS_OPEN.get((hero_bucket, opener_bucket))
    if chart is not None:
        return chart
    width = _FALLBACK_WIDTH.get(hero_bucket, 0.8)
    looseness = {EARLY: 0.8, MIDDLE: 0.95, CUTOFF: 1.1, BUTTON: 1.25, SB: 1.15, BB: 1.2}
    factor = width * looseness.get(opener_bucket, 1.0)
    return {
        "value": f"top {3.5 * factor:.1f}%",
        "bluff": "A5s-A2s:0.6, KJs:0.3",
        "call": f"top {14 * factor:.1f}%",
    }


# ------------------------------------------------------------ facing a 3-bet
#: Keyed by whether hero (the original raiser) will be in position postflop.
VS_THREE_BET = {
    True: {   # hero in position
        "value": "QQ+, AKs, AKo",
        "bluff": "A5s-A4s:0.5, AJs:0.2, KQs:0.2",
        "call": "JJ-77, AQs, AJs, ATs, KQs, KJs, QJs, JTs, T9s, AQo:0.5",
    },
    False: {  # hero out of position -- fold more, four-bet more
        "value": "QQ+, AKs, AKo, JJ:0.5",
        "bluff": "A5s-A3s:0.6, KQs:0.15",
        "call": "JJ:0.5, TT-88, AQs, AJs, KQs, QJs:0.5, JTs:0.5",
    },
}

#: Facing a four-bet: a very small window jams or calls, everything else folds.
VS_FOUR_BET = {
    "value": "KK+, AKs:0.7",
    "call": "QQ, AKo:0.6, AKs:0.3, JJ:0.3",
}

#: Cold-calling a raise *and* a call in front, or squeezing over them.
SQUEEZE = {
    "value": "TT+, AKs, AKo, AQs",
    "bluff": "A5s-A3s, KJs:0.3, QJs:0.2, 76s:0.2",
    "call": "99-22, AJs, ATs, KQs, KJs, QJs, JTs, T9s, 98s, 87s",
}

#: Isolating limpers: raise these, size up one big blind per limper.
LIMP_ISOLATION = {
    EARLY: "77+, ATs+, KJs+, QJs, AJo+, KQo",
    MIDDLE: "55+, A8s+, KTs+, QTs+, JTs, T9s, ATo+, KJo+",
    CUTOFF: "33+, A5s+, K9s+, Q9s+, J9s+, T8s+, 98s, 87s, A9o+, KTo+, QJo",
    BUTTON: "22+, A2s+, K7s+, Q8s+, J8s+, T8s+, 97s+, 87s, 76s, A7o+, K9o+, QTo+, JTo",
    SB: "22+, A4s+, K8s+, Q9s+, J9s+, T9s, 98s, A8o+, KTo+, QJo",
    BB: "44+, A7s+, K9s+, Q9s+, J9s+, T9s, ATo+, KJo+",
}


# ------------------------------------------------------- short stack push/fold
#: Rough Nash jamming ranges by effective stack in big blinds, unopened pot.
#: Keys are the stack ceiling; the first key at or above the stack applies.
_SHOVE_TABLE = [
    (6, {
        EARLY: "22+, A2s+, K7s+, Q9s+, JTs, A7o+, KTo+",
        MIDDLE: "22+, A2s+, K5s+, Q8s+, J9s+, T9s, A5o+, K9o+, QTo+",
        CUTOFF: "22+, A2s+, K2s+, Q6s+, J8s+, T8s+, 98s, A2o+, K8o+, Q9o+, JTo",
        BUTTON: "22+, A2s+, K2s+, Q2s+, J5s+, T6s+, 96s+, 86s+, 75s+, 65s, A2o+, K5o+, Q8o+, J8o+, T8o, 98o",
        SB: "22+, A2s+, K2s+, Q2s+, J4s+, T5s+, 95s+, 85s+, 74s+, 64s+, 54s, A2o+, K4o+, Q7o+, J7o+, T7o, 97o, 87o",
        BB: "22+, A2s+, K2s+, Q4s+, J6s+, T7s+, 97s+, 87s, A2o+, K7o+, Q9o+, J9o+",
    }),
    (10, {
        EARLY: "44+, A7s+, A5s-A4s, KTs+, QJs, AJo+, KQo",
        MIDDLE: "33+, A4s+, K9s+, QTs+, JTs, ATo+, KJo+",
        CUTOFF: "22+, A2s+, K7s+, Q9s+, J9s+, T9s, A8o+, KTo+, QJo",
        BUTTON: "22+, A2s+, K4s+, Q7s+, J8s+, T8s+, 98s, 87s, A4o+, K9o+, QTo+, JTo",
        SB: "22+, A2s+, K2s+, Q6s+, J7s+, T7s+, 97s+, 87s, 76s, A2o+, K7o+, Q9o+, J9o+, T9o",
        BB: "22+, A2s+, K5s+, Q8s+, J8s+, T8s+, 98s, A5o+, K9o+, QTo+",
    }),
    (15, {
        EARLY: "77+, ATs+, KQs, AQo+",
        MIDDLE: "66+, A9s+, KJs+, AJo+",
        CUTOFF: "44+, A7s+, A5s-A4s, KTs+, QJs, ATo+, KQo",
        BUTTON: "22+, A2s+, K8s+, QTs+, JTs, T9s, A8o+, KJo+",
        SB: "22+, A2s+, K7s+, Q9s+, J9s+, T9s, 98s, A5o+, K9o+, QTo+, JTo",
        BB: "44+, A7s+, KTs+, QJs, ATo+, KQo",
    }),
]


def shove_range(bucket: str, effective_bb: float) -> Optional[HandRange]:
    """Open-jamming range for a short stack, or ``None`` if too deep to jam."""
    for ceiling, table in _SHOVE_TABLE:
        if effective_bb <= ceiling:
            return HandRange.parse(table[bucket])
    return None


#: Calling a jam is tighter than making one -- no fold equity to collect.
CALL_SHOVE = {
    6: "22+, A2s+, K5s+, Q8s+, J9s+, T9s, A4o+, K9o+, QTo+, JTo",
    10: "22+, A2s+, K9s+, QTs+, JTs, A8o+, KJo+",
    15: "44+, A8s+, KJs+, QJs, ATo+, KQo",
    25: "66+, ATs+, KQs, AQo+",
}


def call_shove_range(effective_bb: float) -> HandRange:
    for ceiling in sorted(CALL_SHOVE):
        if effective_bb <= ceiling:
            return HandRange.parse(CALL_SHOVE[ceiling])
    return HandRange.parse("88+, AQs+, AKo")


# ----------------------------------------------------------------- utilities
def rfi_range(bucket: str) -> HandRange:
    return HandRange.parse(RFI_RANGES[bucket])


def chart_range(text: str) -> HandRange:
    return HandRange.parse(text)


def combined(chart: Dict[str, str], *keys: str) -> HandRange:
    """Union of several chart entries, e.g. value + bluff three-bets."""
    result = HandRange()
    for key in keys:
        if chart.get(key):
            result = result.union(HandRange.parse(chart[key]))
    return result


# --------------------------------------------------------------------------
# Game state and betting engine   (poker/gamestate.py)
# --------------------------------------------------------------------------

# No-limit Hold'em state: seats, streets, betting and pots.
#
# This is the model both the text interface and (later) the webcam front-end
# drive.  It owns the rules -- what a legal action is, what the pot is, when a
# street ends -- so the strategy layer only ever has to answer "what should hero
# do with *this* state".
#
# All chip amounts are plain numbers in whatever unit you start the session with;
# the CLI uses big blinds by default, which keeps the strategy thresholds honest.

PREFLOP, FLOP, TURN, RIVER, SHOWDOWN = 0, 1, 2, 3, 4
STREET_NAMES = ["preflop", "flop", "turn", "river", "showdown"]
STREET_BOARD_CARDS = [0, 3, 4, 5, 5]


class ActionKind(IntEnum):
    FOLD = 0
    CHECK = 1
    CALL = 2
    BET = 3
    RAISE = 4
    POST = 5  # blinds and antes

    @property
    def is_aggressive(self) -> bool:
        return self in (ActionKind.BET, ActionKind.RAISE)


@dataclass(frozen=True)
class Action:
    kind: ActionKind
    #: For BET/RAISE this is the total amount the player is *at* after acting,
    #: not the increment -- the same convention as a poker room's "raise to".
    amount: float = 0.0

    def __str__(self) -> str:
        # The way a poker room says it: you "bet 5", but you "raise to 12".
        if self.kind == ActionKind.BET:
            return f"bet {chips(self.amount)}"
        if self.kind == ActionKind.RAISE:
            return f"raise to {chips(self.amount)}"
        if self.kind == ActionKind.CALL:
            return f"call {chips(self.amount)}"
        if self.kind == ActionKind.POST:
            return f"post {chips(self.amount)}"
        return self.kind.name.lower()


@dataclass
class LoggedAction:
    street: int
    seat: int
    action: Action
    all_in: bool = False

    def __str__(self) -> str:
        return f"{self.action}" + (" (all-in)" if self.all_in else "")


# Seat labels, from the button backwards, for each table size.
def position_names(num_players: int) -> List[str]:
    """Position labels in *seating* order starting from the small blind."""
    if num_players < 2:
        raise ValueError("need at least 2 players")
    if num_players == 2:
        return ["BTN/SB", "BB"]
    early = {
        3: [], 4: [], 5: ["UTG"], 6: ["UTG", "HJ"], 7: ["UTG", "LJ", "HJ"],
        8: ["UTG", "UTG+1", "LJ", "HJ"], 9: ["UTG", "UTG+1", "UTG+2", "LJ", "HJ"],
        10: ["UTG", "UTG+1", "UTG+2", "MP", "LJ", "HJ"],
    }.get(num_players)
    if early is None:
        early = [f"MP{i}" for i in range(1, num_players - 4)]
    names = ["SB", "BB"] + early
    if num_players >= 4:
        names.append("CO")
    names.append("BTN")
    return names[:num_players] if len(names) >= num_players else names


#: How late a seat acts *postflop*: 0.0 = small blind (first), 1.0 = button (last).
def positional_index(seat_position: str, num_players: int) -> float:
    names = position_names(num_players)
    try:
        return names.index(seat_position) / max(1, len(names) - 1)
    except ValueError:
        return 0.5


@dataclass
class Player:
    seat: int
    name: str
    stack: float
    position: str = ""
    is_hero: bool = False
    hole: List[int] = field(default_factory=list)
    folded: bool = False
    all_in: bool = False
    #: Chips put in on the current street.
    committed: float = 0.0
    #: Chips put in across the whole hand.
    total_committed: float = 0.0
    acted_this_street: bool = False
    #: False once a player has faced only an undersized all-in raise.
    may_raise: bool = True

    @property
    def active(self) -> bool:
        """Still has cards and chips behind."""
        return not self.folded and not self.all_in

    @property
    def contesting(self) -> bool:
        """Still has cards, all-in or not."""
        return not self.folded

    def __str__(self) -> str:
        state = "folded" if self.folded else ("all-in" if self.all_in else f"{self.stack:g}")
        return f"{self.name} [{self.position}] {state}"


@dataclass
class LegalAction:
    kind: ActionKind
    min_amount: float = 0.0
    max_amount: float = 0.0

    def __str__(self) -> str:
        if self.kind in (ActionKind.BET, ActionKind.RAISE):
            return f"{self.kind.name.lower()} {self.min_amount:g}-{self.max_amount:g}"
        if self.kind == ActionKind.CALL:
            return f"call {self.min_amount:g}"
        return self.kind.name.lower()


class GameState:
    """A single hand in progress."""

    def __init__(
        self,
        stacks: Sequence[float],
        small_blind: float = 0.5,
        big_blind: float = 1.0,
        ante: float = 0.0,
        names: Optional[Sequence[str]] = None,
        hero_seat: int = 0,
        button_seat: Optional[int] = None,
    ):
        count = len(stacks)
        if count < 2:
            raise ValueError("need at least 2 players")
        self.small_blind = small_blind
        self.big_blind = big_blind
        self.ante = ante
        self.hero_seat = hero_seat
        positions = position_names(count)
        names = names or [f"P{i}" for i in range(count)]
        self.players: List[Player] = [
            Player(seat=i, name=names[i], stack=float(stacks[i]), position=positions[i],
                   is_hero=(i == hero_seat))
            for i in range(count)
        ]
        # Seat 0 is the small blind, so the button is the last seat (heads-up:
        # seat 0 is the button and posts the small blind).
        self.button_seat = button_seat if button_seat is not None else (0 if count == 2 else count - 1)
        self.board: List[int] = []
        self.street = PREFLOP
        self.pot_carried = 0.0        # chips from completed streets
        self.current_bet = 0.0
        self.last_raise_size = big_blind
        self.aggressor_seat: Optional[int] = None
        self.preflop_aggressor: Optional[int] = None
        self.street_aggressor: Optional[int] = None
        self.log: List[LoggedAction] = []
        self.to_act: Optional[int] = None
        self.hand_over = False
        self._post_blinds()

    # ------------------------------------------------------------------ setup
    def _post_blinds(self) -> None:
        count = len(self.players)
        if self.ante:
            for player in self.players:
                self._commit(player, min(self.ante, player.stack))
        sb_seat, bb_seat = (0, 1) if count >= 2 else (0, 0)
        self._commit(self.players[sb_seat], min(self.small_blind, self.players[sb_seat].stack))
        self._commit(self.players[bb_seat], min(self.big_blind, self.players[bb_seat].stack))
        self.current_bet = self.big_blind
        self.last_raise_size = self.big_blind
        self.to_act = 0 if count == 2 else (2 % count)

    def _commit(self, player: Player, amount: float) -> None:
        amount = min(amount, player.stack)
        player.stack -= amount
        player.committed += amount
        player.total_committed += amount
        if player.stack <= 1e-9:
            player.stack = 0.0
            player.all_in = True

    # ------------------------------------------------------------- inspection
    @property
    def hero(self) -> Player:
        return self.players[self.hero_seat]

    @property
    def pot(self) -> float:
        """Everything in the middle, including the current street's bets."""
        return self.pot_carried + sum(p.committed for p in self.players)

    @property
    def num_players(self) -> int:
        return len(self.players)

    def contesting_players(self) -> List[Player]:
        return [p for p in self.players if p.contesting]

    def active_players(self) -> List[Player]:
        return [p for p in self.players if p.active]

    def opponents_of(self, seat: int) -> List[Player]:
        return [p for p in self.players if p.seat != seat and p.contesting]

    def to_call(self, seat: int) -> float:
        return max(0.0, self.current_bet - self.players[seat].committed)

    def effective_stack(self, seat: int) -> float:
        """Smallest stack hero can actually win or lose against a live opponent."""
        player = self.players[seat]
        rivals = [p for p in self.opponents_of(seat) if not p.folded]
        if not rivals:
            return player.stack
        return min(player.stack, max(p.stack for p in rivals))

    def spr(self, seat: int) -> float:
        """Stack-to-pot ratio -- the single best predictor of how deep to go."""
        pot = self.pot
        if pot <= 0:
            return float("inf")
        return self.effective_stack(seat) / pot

    def street_log(self, street: Optional[int] = None) -> List[LoggedAction]:
        street = self.street if street is None else street
        return [entry for entry in self.log if entry.street == street]

    def aggressive_actions(self, street: int) -> List[LoggedAction]:
        return [e for e in self.street_log(street) if e.action.kind.is_aggressive]

    # ------------------------------------------------------------- legality
    def legal_actions(self, seat: int) -> List[LegalAction]:
        player = self.players[seat]
        if not player.active:
            return []
        options: List[LegalAction] = []
        owed = self.to_call(seat)
        if owed > 0:
            options.append(LegalAction(ActionKind.FOLD))
            options.append(LegalAction(ActionKind.CALL, min(owed, player.stack), min(owed, player.stack)))
        else:
            options.append(LegalAction(ActionKind.CHECK))
        max_to = player.committed + player.stack
        if max_to > self.current_bet + 1e-9 and player.may_raise:
            kind = ActionKind.RAISE if self.current_bet > 0 else ActionKind.BET
            min_to = self.current_bet + self.last_raise_size
            if kind == ActionKind.BET:
                min_to = max(self.big_blind, self.last_raise_size)
            # A short stack can always shove even below the minimum raise.
            min_to = min(min_to, max_to)
            options.append(LegalAction(kind, min_to, max_to))
        return options

    def is_legal(self, seat: int, action: Action) -> bool:
        for option in self.legal_actions(seat):
            if option.kind != action.kind:
                continue
            if action.kind in (ActionKind.BET, ActionKind.RAISE):
                return option.min_amount - 1e-9 <= action.amount <= option.max_amount + 1e-9
            return True
        return False

    # ---------------------------------------------------------------- acting
    def apply(self, action: Action, seat: Optional[int] = None) -> None:
        """Apply ``action`` for ``seat`` (defaults to whoever is to act)."""
        seat = self.to_act if seat is None else seat
        if seat is None:
            raise ValueError("nobody is to act")
        if not self.is_legal(seat, action):
            legal = ", ".join(str(o) for o in self.legal_actions(seat))
            raise ValueError(f"illegal action {action} for seat {seat}; legal: {legal}")
        player = self.players[seat]
        player.acted_this_street = True

        if action.kind == ActionKind.FOLD:
            player.folded = True
        elif action.kind == ActionKind.CHECK:
            pass
        elif action.kind == ActionKind.CALL:
            self._commit(player, self.to_call(seat))
        else:
            target = min(action.amount, player.committed + player.stack)
            raise_size = target - self.current_bet
            player.may_raise = False
            if raise_size >= self.last_raise_size - 1e-9:
                # An undersized all-in neither raises the minimum nor reopens
                # the betting for players who have already acted.
                self.last_raise_size = raise_size
                for other in self.players:
                    if other.seat != seat and other.active:
                        other.acted_this_street = False
                        other.may_raise = True
            self._commit(player, target - player.committed)
            self.current_bet = max(self.current_bet, player.committed)
            self.aggressor_seat = seat
            self.street_aggressor = seat
            if self.street == PREFLOP:
                self.preflop_aggressor = seat

        self.log.append(LoggedAction(self.street, seat, action, all_in=player.all_in))
        self._advance_turn()

    def _advance_turn(self) -> None:
        if len(self.contesting_players()) <= 1:
            self.hand_over = True
            self.to_act = None
            return
        if self._street_complete():
            self._close_street()
            return
        count = len(self.players)
        seat = (self.to_act + 1) % count if self.to_act is not None else 0
        for _ in range(count):
            player = self.players[seat]
            if player.active and (not player.acted_this_street or self.to_call(seat) > 0):
                self.to_act = seat
                return
            seat = (seat + 1) % count
        self._close_street()

    def _street_complete(self) -> bool:
        active = self.active_players()
        if not active:
            return True
        if len(self.contesting_players()) <= 1:
            return True
        if len(active) == 1 and self.to_call(active[0].seat) <= 0:
            # Everyone else is all-in and the last player has matched.
            return True
        for player in active:
            if not player.acted_this_street:
                return False
            if self.to_call(player.seat) > 1e-9:
                return False
        return True

    def _close_street(self) -> None:
        self.pot_carried += sum(p.committed for p in self.players)
        for player in self.players:
            player.committed = 0.0
            player.acted_this_street = False
            player.may_raise = True
        self.current_bet = 0.0
        self.last_raise_size = self.big_blind
        self.street_aggressor = None
        self.to_act = None
        if self.street >= RIVER:
            self.street = SHOWDOWN
            self.hand_over = True

    def start_street(self, street: int, new_cards: Sequence[int]) -> None:
        """Deal the next street and hand the action to the first live seat."""
        if street <= self.street and street != PREFLOP:
            raise ValueError(f"cannot go back to {STREET_NAMES[street]}")
        self.street = street
        self.board.extend(new_cards)
        expected = STREET_BOARD_CARDS[street]
        if len(self.board) != expected:
            raise ValueError(
                f"{STREET_NAMES[street]} needs {expected} board cards, have {len(self.board)}"
            )
        self.current_bet = 0.0
        self.last_raise_size = self.big_blind
        for player in self.players:
            player.committed = 0.0
            player.acted_this_street = False
            player.may_raise = True
        if len(self.active_players()) <= 1:
            self.to_act = None
            return
        # Postflop the first live seat left of the button acts first; heads-up
        # that is the big blind, everywhere else the small blind.
        seat = 1 if len(self.players) == 2 else 0
        for _ in range(len(self.players)):
            if self.players[seat].active:
                self.to_act = seat
                return
            seat += 1
        self.to_act = None

    # ------------------------------------------------------------------ pots
    def side_pots(self) -> List[Dict[str, object]]:
        """Main pot and side pots as ``{"amount": x, "eligible": [seats]}``."""
        contributions = {p.seat: p.total_committed for p in self.players if p.total_committed > 0}
        pots: List[Dict[str, object]] = []
        while contributions:
            level = min(contributions.values())
            eligible = sorted(seat for seat in contributions if not self.players[seat].folded)
            amount = level * len(contributions)
            if amount > 0:
                # Layers with the same eligible players are one pot -- dead
                # blinds should not show up as a string of tiny side pots.
                if pots and pots[-1]["eligible"] == eligible:
                    pots[-1]["amount"] += amount
                else:
                    pots.append({"amount": amount, "eligible": eligible})
            contributions = {seat: value - level for seat, value in contributions.items()
                             if value - level > 1e-9}
        return pots

    # ------------------------------------------------------------------ view
    def summary(self) -> str:
        lines = [
            f"{STREET_NAMES[self.street]}  board: {cards_str(self.board) or '-'}  "
            f"pot: {chips(self.pot)}  to call: {chips(self.to_call(self.hero_seat))}"
        ]
        for player in self.players:
            marker = "*" if player.is_hero else " "
            turn = "<" if player.seat == self.to_act else " "
            dealer = "(D)" if player.seat == self.button_seat else "   "
            lines.append(
                f" {marker}{turn} {player.position:<6}{dealer} {player.name:<10} "
                f"stack {player.stack:7.2f}  in {player.total_committed:6.2f}  "
                + ("folded" if player.folded else ("ALL-IN" if player.all_in else ""))
            )
        lines.append("  * = you,  < = to act,  (D) = dealer button")
        return "\n".join(lines)


# --------------------------------------------------------------------------
# Opponent models   (poker/opponent.py)
# --------------------------------------------------------------------------

# Opponent models.
#
# Two things live here:
#
# * :class:`PlayerModel` -- running stats on a villain (VPIP, PFR, aggression,
#   fold-to-c-bet) and the style label they imply.  Stats start empty and are
#   blended in slowly, so the bot plays the book against a stranger and drifts
#   towards exploitation only once the sample justifies it.
# * :func:`assign_preflop_range` / :func:`narrow_postflop` -- turning a villain's
#   observed actions into an actual range of combos.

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
    bucket = bucket_of(player.position)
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
            opening = _scaled(RFI_RANGES[bucket], scale)
            if raise_count >= 2:  # opened then four-bet
                return HandRange.parse(VS_FOUR_BET["value"]).union(
                    HandRange.parse(VS_THREE_BET[True]["value"])
                )
            return opening
        opener_bucket = _first_raiser_bucket(state, seat)
        if raises_before_first_action == 1:
            chart = vs_open_chart(bucket, opener_bucket)
            three_bet = combined(chart, "value", "bluff")
            return _scaled_range(three_bet, scale)
        if raises_before_first_action == 2:
            return _scaled_range(
                HandRange.parse(VS_FOUR_BET["value"]).union(
                    HandRange.parse(VS_FOUR_BET["call"])
                ), scale)
        return HandRange.parse("KK+, AKs")

    # Called: either flatting an open, defending a blind, or limping.
    if raises_before_first_action == 0:
        # Limp/call in an unraised pot -- weak and capped almost everywhere.
        limp = "22-99, A2s-AJs, K5s-KQs, Q7s-QJs, J7s+, T7s+, 96s+, 86s+, 75s+, 65s, 54s, " \
               "A2o-AJo, K8o-KQo, Q9o+, J9o+, T9o, 98o"
        return _scaled(limp, scale)
    opener_bucket = _first_raiser_bucket(state, seat)
    chart = vs_open_chart(bucket, opener_bucket)
    calling = HandRange.parse(chart["call"])
    if raises_before_first_action >= 2:  # called a three-bet
        return _scaled_range(HandRange.parse(VS_THREE_BET[True]["call"]), scale)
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
            return bucket_of(state.players[entry.seat].position)
    return MIDDLE


# --------------------------------------------------------------------------
# Range inference   (poker/modeling.py)
# --------------------------------------------------------------------------

# Turning an action history into a range.
#
# The bot never guesses "villain probably has a flush draw".  It starts from the
# preflop chart their line implies and then, for every postflop action, keeps the
# part of that range which taking the action makes sense with:
#
# * facing a bet, a rational player continues with the hands that beat the pot
#   odds they are being offered, and folds the rest -- so a call keeps the top
#   ``MDF`` slice and a fold keeps nothing;
# * a bet or raise is polarised -- the top of the range for value plus a slice of
#   the bottom as bluffs, with the middle checking;
# * a check keeps everything but down-weights the very top, because most players
#   bet their strongest hands most of the time.
#
# "Top" always means top *by equity against hero's own range on that board*, not
# by some static hand ranking, which is what makes the inference board aware.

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


# --------------------------------------------------------------------------
# Play styles and decisions   (poker/strategy/base.py)
# --------------------------------------------------------------------------

# Strategy framework: play styles, decisions, and the interface between them.
#
# A :class:`StyleProfile` is a set of dials, not a set of rules.  Every style runs
# the same expected-value engine; what changes is how much thin value it takes,
# how often it bluffs, how much it respects aggression and how it sizes.  That is
# what makes adding "aggressive" and "conservative" later a matter of numbers
# rather than a second bot.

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


# --------------------------------------------------------------------------
# The EV engine   (poker/strategy/engine.py)
# --------------------------------------------------------------------------

# The expected-value engine shared by every play style.
#
# Postflop the bot does not consult a rule table.  For each action it could take
# it builds the opponent's response -- how much of their range folds at the price
# being laid, what the rest of it looks like, and what hero's equity is against
# *that* -- and prices the action out in chips:
#
#     EV(bet b) = P(fold) * pot
#               + P(call) * (equity_vs_callers * (pot + 2b) - b)
#               + P(raise) * EV(best response to the raise)
#
# Calls are priced against pot odds with equity realisation and implied odds
# folded in.  The style profile only shifts thresholds and sizes; the arithmetic
# below is the same for all of them.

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


# --------------------------------------------------------------------------
# The by-the-book play style   (poker/strategy/by_the_book.py)
# --------------------------------------------------------------------------

# The by-the-book play style.
#
# Preflop it plays the charts in :mod:`poker.charts`, mixing at the frequencies
# the charts specify and switching to jam/fold maths when the stacks get short.
# Postflop it drops the charts entirely and prices every legal action through the
# EV engine, then applies the discipline a book player is supposed to have:
#
# * bet for value only with hands that beat the range that calls;
# * bluff only with hands that have outs or blockers, and only at the frequency
#   that keeps the betting range balanced;
# * call only when the equity beats the pot odds after realisation;
# * fold when it does not, however pretty the hand looks.

class ByTheBookStrategy(Strategy):
    """Solid, balanced, textbook poker."""

    def __init__(
        self,
        profile: StyleProfile = BY_THE_BOOK,
        book: Optional[OpponentBook] = None,
        rng: Optional[random.Random] = None,
        trials: int = DECISION_TRIALS,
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
        bucket = bucket_of(hero.position)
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
        opener_bucket = (bucket_of(state.players[opener.seat].position)
                         if opener else MIDDLE)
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
                chart = HandRange.parse(LIMP_ISOLATION[bucket])
                if chart.weight_of(combo) > 0 and self.rng.random() < chart.weight_of(combo):
                    size = (3.0 + len(limpers)) * big_blind * self.profile.preflop_size
                    reasoning.append(
                        f"isolating {len(limpers)} limper(s): raise to {chips(size)} "
                        f"(3bb + 1bb per limper) to play a bigger pot in position on them")
                    return self._raise(state, size, "isolate limpers", reasoning, code)
                return self._check_or_fold(state, reasoning,
                                           "not in the isolation range against limpers")
            opening = rfi_range(bucket)
            width = self.profile.open_width
            if width != 1.0:
                opening = HandRange.parse(f"top {opening.percent() * width:.1f}%").union(opening)
            weight = opening.weight_of(combo)
            if weight > 0 and self.rng.random() < weight:
                size = OPEN_SIZES[bucket] * big_blind * self.profile.preflop_size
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
            chart = (SQUEEZE if callers_after_raise
                     else vs_open_chart(bucket, opener_bucket))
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
            in_position = is_in_position(
                bucket, bucket_of(state.players[raises[-1].seat].position))
            chart = VS_THREE_BET[in_position]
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
        value = HandRange.parse(VS_FOUR_BET["value"])
        calling = HandRange.parse(VS_FOUR_BET["call"])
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
        in_position = is_in_position(
            bucket_of(state.hero.position),
            bucket_of(state.players[opener.seat].position))
        multiple = 3.0 if in_position else 4.0
        size = open_to * multiple + callers * open_to
        return size * self.profile.preflop_size

    def _four_bet_size(self, state: GameState, three_bet) -> float:
        three_bet_to = three_bet.entry.action.amount
        in_position = is_in_position(
            bucket_of(state.hero.position),
            bucket_of(state.players[three_bet.seat].position))
        return three_bet_to * (2.2 if in_position else 2.5) * self.profile.preflop_size

    def _short_stack(
        self, state: GameState, code: str, bucket: str, effective_bb: float,
        raise_count: int, to_call: float, reasoning: List[str],
    ) -> Optional[Decision]:
        combo = tuple(sorted(state.hero.hole))
        if raise_count == 0 and to_call <= state.big_blind:
            jam = shove_range(bucket, effective_bb)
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
            calling = call_shove_range(effective_bb)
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

        situation = build_situation(state, villain_ranges, hero_range, self.rng, self.trials)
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
            call_ev, call_detail = ev_of_call(situation, profile, self.trials)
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
            candidates.append(Candidate(clamp_to_legal(state, hero.seat, ActionKind.CALL, 0)
                                        or Action(ActionKind.CALL),
                                        f"call {chips(min(situation.to_call, hero.stack))}",
                                        call_ev, call_detail, note))
        else:
            check_ev, check_detail = ev_of_check(situation, self.trials)
            candidates.append(Candidate(Action(ActionKind.CHECK), "check", check_ev,
                                        check_detail, "keep the pot small, realise equity"))

        # ---- aggressive options
        quality = bluff_quality(situation)
        for target in self._candidate_targets(situation, profile):
            kind = ActionKind.RAISE if situation.to_call > 0 else ActionKind.BET
            action = clamp_to_legal(state, hero.seat, kind, target)
            if action is None:
                continue
            invested = action.amount - hero.committed
            if invested <= 0:
                continue
            bet_ev, detail = ev_of_bet(situation, invested, profile, fold_biases,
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
                allowed = balanced_bluff_frequency(invested, situation.pot) * profile.bluff_ratio
                # A small bluff has to work far less often than a big one, so
                # it can be made with a weaker hand.  Scaling the bar by the
                # break-even frequency is what lets the bot bet a third of the
                # pot with air and still refuse to shove with it.
                floor = profile.bluff_quality_floor * (
                    required_bluff_success(invested, situation.pot) / 0.5)
                if quality < floor:
                    note += f" - needs to work {required_bluff_success(invested, situation.pot) * 100:.0f}%; too poor a bluffing candidate"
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
        note = potential_note(situation)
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

    def _candidate_targets(self, situation: Situation, profile: StyleProfile) -> List[float]:
        """The "raise to" / "bet to" amounts worth pricing."""
        state = situation.state
        hero = state.hero
        ceiling = hero.committed + hero.stack
        if situation.to_call <= 0:
            return [min(ceiling, hero.committed + amount)
                    for amount in candidate_bet_sizes(situation, profile)]
        # Facing a bet: raise to a multiple of it, and consider the shove only
        # while it is still a sane size relative to the pot.
        faced = state.current_bet
        targets = [faced * multiple * profile.raise_size for multiple in RAISE_MULTIPLES]
        targets.append(faced + situation.pot * 0.75 * profile.raise_size)
        shove_cost = ceiling - hero.committed
        if shove_cost <= situation.pot * MAX_SHOVE_POT_RATIO:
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

        # Narrow hero's perceived range by hero's own postflop actions, judged
        # against a neutral opponent -- this is what villains can actually read.
        return infer_range(state, state.hero.seat, HandRange.parse("top 40%"), None,
                           dead=list(state.board), rng=self.rng)

    def _hero_betting_range(self, situation: Situation) -> HandRange:
        """What hero's bet represents -- drives the opponents' fold decision."""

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
        action = clamp_to_legal(state, hero.seat, kind, target)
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
        action = clamp_to_legal(state, hero.seat, ActionKind.CALL, amount)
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


# --------------------------------------------------------------------------
# Table configuration   (poker/config.py)
# --------------------------------------------------------------------------

# The table you are actually sitting at.
#
# Everything the bot needs to know about the game -- who is playing, what they
# have in front of them, the blinds, and where you are sitting -- lives in one
# :class:`TableConfig` object.  Nothing is hard-coded in the interface, so any of
# it can be set on the command line, answered in the setup questions, edited
# mid-session, or saved to a file and loaded again next time.
#
# The rules that keep a table legal live in :meth:`TableConfig.validate`, so a
# bad table is caught once, in one place, with a message that says how to fix it.
#
# Position is two separate questions, and keeping them separate is what stops
# "I am on the button" from being heard as "put me on the button forever":
#
# * :attr:`TableConfig.button_index` says which *player* has the dealer button
#   right now.  Naming your position just moves that button so you are sitting
#   where you said, and the button carries on moving from there.
# * :attr:`TableConfig.position_mode` says what happens between hands --
#   ``"rotate"`` passes the button on like a real dealer, ``"fixed"`` keeps you
#   in :attr:`TableConfig.fixed_position` for drilling one seat, and ``"ask"``
#   asks you before every hand.

MIN_PLAYERS = 2
MAX_PLAYERS = 10

#: What happens to your position between hands.
POSITION_MODES = ("rotate", "fixed", "ask")


class ConfigError(ValueError):
    """Raised when a table would not be a legal game."""


def button_of(order: Sequence[int]) -> int:
    """The seat holding the button in a seating order that starts at the blind.

    The small blind leads the order, so the button is the seat behind it --
    except heads-up, where the button *is* the small blind.
    """
    return order[0] if len(order) == 2 else order[-1]


@dataclass
class Seat:
    """One player at the table."""

    name: str
    stack: float
    #: Dealt out of the next hand without leaving the table.
    sitting_out: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "stack": self.stack, "sitting_out": self.sitting_out}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Seat":
        return cls(name=str(data["name"]), stack=float(data["stack"]),
                   sitting_out=bool(data.get("sitting_out", False)))


@dataclass
class TableConfig:
    """Every setting for a session, in one editable place."""

    seats: List[Seat] = field(default_factory=list)
    #: Index into ``seats`` of the player the bot is advising -- you.
    hero_index: int = 0
    small_blind: float = 0.5
    big_blind: float = 1.0
    ante: float = 0.0
    style: str = "by-the-book"
    #: Monte-Carlo trials per decision: higher is steadier and slower.
    trials: int = 4000
    seed: Optional[int] = None
    #: What happens between hands: "rotate" passes the button on, "fixed" keeps
    #: you in :attr:`fixed_position`, "ask" asks you before every hand.
    position_mode: str = "rotate"
    #: The position you are held in when ``position_mode`` is "fixed".
    fixed_position: Optional[str] = None
    #: Index into ``seats`` of the player holding the dealer button.  Anchored
    #: to the *player*, not to a slot in a filtered list, so the button keeps
    #: pointing at the same person when someone sits out or joins.
    button_index: int = 0
    #: True once you have said where you are sitting and that hand is still to
    #: be dealt, so the rotation does not move the button out from under it.
    button_pinned: bool = False

    # ------------------------------------------------------------- factories
    @classmethod
    def default(cls, players: int = 6, stack: float = 100.0, hero_name: str = "HERO") -> "TableConfig":
        seats = [Seat(hero_name, stack)] + [Seat(f"P{i}", stack) for i in range(1, players)]
        return cls(seats=seats)

    # ------------------------------------------------------------ properties
    @property
    def hero(self) -> Seat:
        return self.seats[self.hero_index]

    @property
    def player_count(self) -> int:
        return len(self.seats)

    def playing_indices(self) -> List[int]:
        """Seats dealt into the next hand: chips in front of them, not sat out."""
        return [i for i, seat in enumerate(self.seats)
                if seat.stack > 0 and not seat.sitting_out]

    def seat_named(self, name: str) -> Optional[int]:
        """Index of a seat by name, case insensitive."""
        target = name.strip().lower()
        for index, seat in enumerate(self.seats):
            if seat.name.lower() == target:
                return index
        return None

    def positions(self) -> List[str]:
        """Position labels for the players who are in the next hand."""
        return position_names(len(self.playing_indices()))

    def position_labels(self) -> List[str]:
        """As :meth:`positions`, but safe on a table nobody can be dealt into.

        Settings are edited half-finished -- two players out of chips, a seat
        being added -- and a position question must still be answerable then,
        so this never raises the way :meth:`positions` would.
        """
        return position_names(max(len(self.playing_indices()), MIN_PLAYERS))

    # ------------------------------------------------------------ validation
    def validate(self) -> None:
        """Raise :class:`ConfigError` if this table could not be played."""
        self.validate_structure()
        self.validate_playable()

    def validate_structure(self) -> None:
        """Check the settings that no amount of buying chips could fix.

        Split out from the chip checks because the two need different
        treatment: a duplicate name is a mistake to correct before starting,
        while being out of chips is just poker, and is handled at the table.
        """
        count = len(self.seats)
        if not MIN_PLAYERS <= count <= MAX_PLAYERS:
            raise ConfigError(
                f"a table needs {MIN_PLAYERS} to {MAX_PLAYERS} players, this one has {count}")
        if not 0 <= self.hero_index < count:
            raise ConfigError(f"hero seat {self.hero_index} is not one of the {count} seats")
        names = [seat.name.strip().lower() for seat in self.seats]
        if "" in names:
            raise ConfigError("every player needs a name")
        duplicates = {name for name in names if names.count(name) > 1}
        if duplicates:
            raise ConfigError("two players share a name: " + ", ".join(sorted(duplicates))
                              + " -- the reads are kept per name, so they must be distinct")
        for seat in self.seats:
            if seat.stack < 0:
                raise ConfigError(f"{seat.name} has a negative stack ({seat.stack})")
        if self.big_blind <= 0:
            raise ConfigError("the big blind must be greater than zero")
        if self.small_blind < 0:
            raise ConfigError("the small blind cannot be negative")
        if self.small_blind > self.big_blind:
            raise ConfigError(
                f"the small blind ({self.small_blind:g}) is bigger than the big blind "
                f"({self.big_blind:g})")
        if self.ante < 0:
            raise ConfigError("the ante cannot be negative")
        if self.trials < 50:
            raise ConfigError("trials below 50 would make the equity numbers meaningless")
        if self.position_mode not in POSITION_MODES:
            raise ConfigError(
                f"{self.position_mode!r} is not a position mode; use "
                f"{' / '.join(repr(mode) for mode in POSITION_MODES)}, or name a position "
                f"({', '.join(self.position_labels())}) to say where you are sitting now")
        if self.position_mode == "fixed" and not self.matches_position(self.fixed_position or ""):
            raise ConfigError(
                f"{self.fixed_position!r} is not a position at a "
                f"{len(self.position_labels())}-handed table; use one of "
                f"{', '.join(self.position_labels())}")

    def validate_playable(self) -> None:
        """Check the things that a rebuy or a seat change can fix."""
        playing = self.playing_indices()
        if len(playing) < MIN_PLAYERS:
            broke = [s.name for s in self.seats if s.stack <= 0]
            detail = f" ({', '.join(broke)} out of chips)" if broke else ""
            raise ConfigError(f"only {len(playing)} player(s) can be dealt in{detail}")
        if self.hero_index not in playing:
            reason = "sitting out" if self.hero.sitting_out else "out of chips"
            raise ConfigError(f"{self.hero.name} cannot be dealt in -- {reason}")

    def problems(self) -> Optional[str]:
        """The validation message, or ``None`` when the table is playable."""
        try:
            self.validate()
        except ConfigError as exc:
            return str(exc)
        return None

    def structural_problems(self) -> Optional[str]:
        """As :meth:`problems`, but ignoring anything a rebuy would fix."""
        try:
            self.validate_structure()
        except ConfigError as exc:
            return str(exc)
        return None

    # ----------------------------------------------------------- seat order
    def hand_seat_order(self, hero_position: Optional[str] = None) -> List[int]:
        """Seats for the next hand, in order from the small blind.

        The returned list maps a game seat number to an index into ``seats``.
        ``hero_position`` overrides the configured position mode for this hand.
        """
        playing = self.playing_indices()
        count = len(playing)
        if count < MIN_PLAYERS:
            raise ConfigError(f"only {count} player(s) can be dealt in")

        wanted = hero_position or (self.fixed_position
                                   if self.position_mode == "fixed" else None)
        # Hero may be broke or sitting out -- the table still has a seating
        # order, it just cannot be anchored on a player who is not in the hand.
        hero_slot = playing.index(self.hero_index) if self.hero_index in playing else None
        if wanted and hero_slot is not None:
            pointer = (hero_slot - self._label_index(wanted, count)) % count
        else:
            pointer = self._first_slot(playing)
        return [playing[(pointer + i) % count] for i in range(count)]

    def resolve_position(self, label: str, count: Optional[int] = None) -> str:
        """The table's own spelling of ``label``, or a :class:`ConfigError`.

        Heads-up the button and the small blind are one seat, written
        "BTN/SB" -- but people type "BTN", so half a label matches too.
        """
        labels = position_names(count) if count else self.position_labels()
        want = label.strip().upper().replace(" ", "")
        if want in labels:
            return want
        for candidate in labels:
            if want in candidate.split("/"):
                return candidate
        raise ConfigError(f"{label!r} is not a position at a {len(labels)}-handed table; "
                          f"use one of {', '.join(labels)}")

    def matches_position(self, label: str) -> bool:
        """True when ``label`` names a seat at this table."""
        try:
            self.resolve_position(label)
        except ConfigError:
            return False
        return True

    def _label_index(self, label: str, count: int) -> int:
        """Where ``label`` sits in the seating order at a ``count``-handed table."""
        return position_names(count).index(self.resolve_position(label, count))

    def _first_slot(self, playing: List[int]) -> int:
        """Slot in ``playing`` that takes seat 0 of the hand.

        Seat 0 posts the small blind, which is the live player one seat round
        from the button -- except heads-up, where the button posts the small
        blind and so takes seat 0 itself.  Seats that are not in the hand are
        stepped over, exactly as a dealer steps over an empty chair.
        """
        total = len(self.seats)
        if not total or not playing:
            return 0
        start = self.button_index % total
        if len(playing) != 2:
            start += 1
        for step in range(total):
            seat = (start + step) % total
            if seat in playing:
                return playing.index(seat)
        return 0

    def note_button(self, order: Sequence[int]) -> None:
        """Remember who dealt ``order``, so rotation resumes from that seat.

        A fixed position, or a position typed for one hand, moves the button
        without going through :meth:`advance_button`.  Recording it here is what
        stops the next rotation from carrying on from a seat nobody dealt.
        """
        if order:
            self.button_index = button_of(order)
            # The hand you asked to be seated for has now been dealt, so the
            # button is free to move on again.
            self.button_pinned = False

    def seat_hero_at(self, label: str) -> None:
        """Move the button so that you are in ``label`` for the next hand.

        This is what naming a position means: you are telling the bot where you
        are sitting *now*, not asking to be nailed there.  The button carries on
        moving from here unless ``position_mode`` says otherwise.
        """
        playing = self.playing_indices()
        count = len(playing)
        if count < MIN_PLAYERS:
            raise ConfigError(f"only {count} player(s) can be dealt in")
        if self.hero_index not in playing:
            reason = "sitting out" if self.hero.sitting_out else "out of chips"
            raise ConfigError(f"{self.hero.name} is not in the next hand -- {reason}")
        pointer = (playing.index(self.hero_index) - self._label_index(label, count)) % count
        self.button_index = button_of([playing[(pointer + i) % count] for i in range(count)])
        self.button_pinned = True

    def advance_button(self) -> None:
        """Pass the button to the next live seat, the way a dealer would."""
        if self.button_pinned:
            # Someone has just said where they are sitting, and that answer is
            # about the hand still to come -- moving now would answer it wrong.
            self.button_pinned = False
            return
        playing = self.playing_indices()
        total = len(self.seats)
        if not playing or not total:
            return
        for step in range(1, total + 1):
            seat = (self.button_index + step) % total
            if seat in playing:
                self.button_index = seat
                return

    def hero_position(self, order: List[int]) -> str:
        """Hero's position in a seating order, or "" when not in the hand."""
        if self.hero_index not in order:
            return ""
        return position_names(len(order))[order.index(self.hero_index)]

    # ------------------------------------------------------------ persistence
    def to_dict(self) -> Dict[str, Any]:
        return {
            "seats": [seat.to_dict() for seat in self.seats],
            "hero_index": self.hero_index,
            "small_blind": self.small_blind,
            "big_blind": self.big_blind,
            "ante": self.ante,
            "style": self.style,
            "trials": self.trials,
            "seed": self.seed,
            "position_mode": self.position_mode,
            "fixed_position": self.fixed_position,
            "button_index": self.button_index,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TableConfig":
        mode = str(data.get("position_mode", "rotate"))
        fixed = data.get("fixed_position")
        if mode not in POSITION_MODES:
            # Files written before position was split in two stored a bare
            # label to mean "keep me there", which is what "fixed" means now.
            mode, fixed = "fixed", mode.upper()
        config = cls(
            seats=[Seat.from_dict(item) for item in data.get("seats", [])],
            hero_index=int(data.get("hero_index", 0)),
            small_blind=float(data.get("small_blind", 0.5)),
            big_blind=float(data.get("big_blind", 1.0)),
            ante=float(data.get("ante", 0.0)),
            style=str(data.get("style", "by-the-book")),
            trials=int(data.get("trials", 4000)),
            seed=data.get("seed"),
            position_mode=mode,
            fixed_position=str(fixed).upper() if fixed else None,
            button_index=int(data.get("button_index", 0)),
        )
        if "button_index" not in data and "sb_pointer" in data:
            # The old pointer counted playing seats from the small blind.
            playing = config.playing_indices()
            if playing:
                pointer = int(data["sb_pointer"]) % len(playing)
                config.button_index = button_of(
                    [playing[(pointer + i) % len(playing)] for i in range(len(playing))])
        if config.seed is not None:
            config.seed = int(config.seed)
        return config

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.write_text(json.dumps(self.to_dict(), indent=2) + "\n")
        return target

    @classmethod
    def load(cls, path: str | Path) -> "TableConfig":
        source = Path(path)
        try:
            data = json.loads(source.read_text())
        except FileNotFoundError:
            raise ConfigError(f"no settings file at {source}")
        except json.JSONDecodeError as exc:
            raise ConfigError(f"{source} is not valid JSON: {exc}")
        if not isinstance(data, dict):
            raise ConfigError(f"{source} should hold a settings object, not a {type(data).__name__}")
        try:
            return cls.from_dict(data)
        except (KeyError, TypeError, ValueError) as exc:
            raise ConfigError(f"{source} is missing or has a bad setting: {exc}")

    # ------------------------------------------------------------------ view
    def position_summary(self) -> str:
        """One line saying where you are and what happens to that next hand."""
        if self.position_mode == "fixed":
            return f"held in the {self.fixed_position} every hand"
        if self.position_mode == "ask":
            return "asked before every hand"
        playing = self.playing_indices()
        if len(playing) < MIN_PLAYERS or self.hero_index not in playing:
            return "the button moves every hand"
        here = self.hero_position(self.hand_seat_order())
        return f"you are in the {here} next hand, then the button moves on"

    def describe(self) -> str:
        """The whole table as a readable block -- what ``settings`` shows you."""
        playing = self.playing_indices()
        order = self.hand_seat_order() if len(playing) >= MIN_PLAYERS else []
        # button_index can point at someone who is sitting out, so the button
        # worth showing is the one the seating order actually implies.
        button = button_of(order) if order else None
        labels = position_names(len(order)) if order else []
        position_of = {seat_index: labels[i] for i, seat_index in enumerate(order)}

        lines = [
            f"  blinds     {self.small_blind:g}/{self.big_blind:g}"
            + (f" with a {self.ante:g} ante" if self.ante else ""),
            f"  style      {self.style}",
            f"  position   {self.position_mode} -- {self.position_summary()}",
            f"  thinking   {self.trials:,} trials per decision"
            + (f", seed {self.seed}" if self.seed is not None else ""),
            "",
            f"  {'seat':<4} {'player':<14} {'stack':>10}  {'bb':>7}  next hand",
        ]
        for index, seat in enumerate(self.seats):
            marker = "*" if index == self.hero_index else " "
            where = position_of.get(index, "sitting out" if seat.sitting_out else "no chips")
            if index == button and index in position_of:
                where += "  (D)"
            big_blinds = seat.stack / self.big_blind if self.big_blind else 0.0
            lines.append(f"  {marker}{index:<3} {seat.name:<14} {seat.stack:>10.2f}  "
                         f"{big_blinds:>6.1f}  {where}")
        lines.append("")
        lines.append("  * = you,  (D) = dealer button")
        return "\n".join(lines)


# --------------------------------------------------------------------------
# Text interface   (poker/cli.py)
# --------------------------------------------------------------------------

# Text interface: you deal, the bot decides.
#
# The bot drives the table itself -- it knows the blinds, the positions, whose
# turn it is and what the legal actions are -- so all you have to type is what
# you see: your cards, the board, and what each opponent did.  When it is hero's
# turn the bot recommends a play and explains it; press enter to take it, or type
# something else to overrule it.
#
# Nothing about the table is fixed.  Set it up when you start, change it with
# ``settings`` at any prompt, and ``save`` it so the next session starts where
# this one left off::
#
#     python3 -m poker                                  answer the setup questions
#     python3 -m poker --no-setup                       skip them, use the defaults
#     python3 -m poker --players 9 --stack 200 --bb 2
#     python3 -m poker --stacks 120,80,55 --names me,Ana,Bo --position BTN
#     python3 -m poker --config mytable.json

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
                print(f"  {player.name}: {describe(hands[player.seat])}")
                continue
            cards = ask_cards(f"  {player.name}'s cards (enter if they did not show): ", 2,
                              forbidden=self.seen_cards, allow_blank=True)
            if cards:
                player.hole = cards
                self.seen_cards.update(cards)
                hands[player.seat] = evaluate(cards + state.board)
                print(f"    {cards_pretty(cards)} -- {describe(hands[player.seat])}")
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


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------

if __name__ == "__main__":
    raise SystemExit(main())
