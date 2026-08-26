"""Preflop reference charts -- the "book" the bot plays by.

Positions collapse into six buckets so one set of charts covers 6-max and
full-ring tables:

    EARLY   UTG / UTG+1 / UTG+2 / LJ
    MIDDLE  HJ
    CUTOFF  CO
    BUTTON  BTN (and the heads-up button)
    SB, BB  the blinds

Ranges are written in the notation :mod:`poker.ranges` understands, and a
trailing ``:x`` is a frequency -- ``"AJs:0.5"`` means three-bet it half the
time.  Those mixes are what stop the bot from being trivially readable.

Everything here assumes roughly 100bb.  Short stacks are handled separately by
:func:`shove_range`, deep stacks by the strategy layer's SPR logic.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

from .ranges import HandRange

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
