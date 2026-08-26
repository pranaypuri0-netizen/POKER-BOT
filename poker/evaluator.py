"""Exact 5-to-7 card hand evaluator.

``evaluate(cards)`` returns a single ``int``; bigger is better and equal ints
mean a genuine chop.  The layout is::

    score = category << 20 | k1 << 16 | k2 << 12 | k3 << 8 | k4 << 4 | k5

with ranks 0..12 packed four bits at a time, most significant kicker first.
Unused kicker slots are zero, which is safe because two hands in the same
category always fill exactly the same slots.

The evaluator is direct (no 21-combination loop): suits are counted for the
flush check and ranks are counted for the pair structure, so a seven card hand
costs one pass over the cards plus a couple of table lookups.
"""

from __future__ import annotations

from typing import Iterable, List, Sequence, Tuple

from .cards import RANK_CHARS, card_str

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
    from itertools import combinations

    if len(cards) <= 5:
        return list(cards)
    return list(max(combinations(cards, 5), key=evaluate))


def compare(hand_a: Sequence[int], hand_b: Sequence[int]) -> int:
    """-1 / 0 / +1 for ``hand_b`` better, chop, ``hand_a`` better."""
    score_a, score_b = evaluate(hand_a), evaluate(hand_b)
    return (score_a > score_b) - (score_a < score_b)


def hand_repr(cards: Iterable[int]) -> str:
    return " ".join(card_str(c) for c in cards)
