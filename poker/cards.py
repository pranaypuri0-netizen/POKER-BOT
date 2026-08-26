"""Card primitives.

A card is a plain ``int`` in ``[0, 52)`` so that decks, ranges and Monte-Carlo
loops stay allocation-free and fast:

    card = rank * 4 + suit
    rank = card >> 2      # 0 = deuce ... 12 = ace
    suit = card & 3       # 0=c 1=d 2=h 3=s

Everything user facing goes through :func:`parse_cards` / :func:`card_str`,
which speak the usual ``"AsKd"`` notation.
"""

from __future__ import annotations

from typing import Iterable, List, Sequence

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
