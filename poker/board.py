"""Board texture and made-hand classification.

The strategy layer needs to answer questions a solver answers implicitly:
is this board dry or wet, who does it favour, and what exactly is hero
holding -- a made hand, a draw, or air with backdoor outs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Sequence, Tuple

from .cards import FULL_DECK, RANK_CHARS
from .evaluator import (
    FLUSH, FOUR_OF_A_KIND, FULL_HOUSE, PAIR, STRAIGHT, STRAIGHT_FLUSH,
    THREE_OF_A_KIND, TWO_PAIR, category_of, evaluate,
)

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
        from .evaluator import describe as describe_score

        parts = [describe_score(self.score)]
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
