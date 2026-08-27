"""A Texas Hold'em decision engine that plays by the book.

Quick start::

    from poker import ByTheBookStrategy, GameState, Action, ActionKind, parse_cards

    state = GameState([100] * 6, small_blind=0.5, big_blind=1.0, hero_seat=1)
    state.hero.hole = parse_cards("AhKh")
    state.apply(Action(ActionKind.RAISE, 3.0))     # UTG opens
    ...
    print(ByTheBookStrategy().decide(state).report())

Or just run the text interface::

    python3 -m poker
"""

from .cards import card_str, cards_str, parse_cards
from .config import ConfigError, Seat, TableConfig
from .evaluator import describe as describe_hand, evaluate
from .equity import hand_equity
from .gamestate import (
    Action, ActionKind, FLOP, GameState, PREFLOP, RIVER, STREET_NAMES, TURN,
)
from .opponent import OpponentBook, PlayerModel
from .ranges import HandRange
from .strategy.base import BY_THE_BOOK, Decision, StyleProfile, get_style
from .strategy.by_the_book import ByTheBookStrategy

__version__ = "0.1.0"

__all__ = [
    "Action", "ActionKind", "BY_THE_BOOK", "ByTheBookStrategy", "ConfigError", "Decision", "FLOP",
    "GameState", "HandRange", "OpponentBook", "PREFLOP", "PlayerModel",
    "RIVER", "STREET_NAMES", "Seat", "StyleProfile", "TURN", "TableConfig", "card_str",
    "cards_str", "describe_hand", "evaluate", "get_style", "hand_equity", "parse_cards",
]
