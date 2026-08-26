import itertools
import random

from poker.cards import parse_cards
from poker.evaluator import (
    FLUSH, FOUR_OF_A_KIND, FULL_HOUSE, HIGH_CARD, PAIR, STRAIGHT,
    STRAIGHT_FLUSH, THREE_OF_A_KIND, TWO_PAIR, category_of, describe, evaluate,
)


def cat(text):
    return category_of(evaluate(parse_cards(text)))


def test_categories():
    assert cat("AsKsQsJsTs") == STRAIGHT_FLUSH
    assert cat("5s4s3s2sAs") == STRAIGHT_FLUSH
    assert cat("7c7d7h7sKd") == FOUR_OF_A_KIND
    assert cat("7c7d7hKsKd") == FULL_HOUSE
    assert cat("As9s7s4s2s") == FLUSH
    assert cat("AsKdQcJhTs") == STRAIGHT
    assert cat("5h4d3c2sAs") == STRAIGHT
    assert cat("7c7d7hKs2d") == THREE_OF_A_KIND
    assert cat("7c7dKsKd2h") == TWO_PAIR
    assert cat("7c7dKs9d2h") == PAIR
    assert cat("Ac9d7s5h3c") == HIGH_CARD


def test_wheel_is_the_worst_straight():
    assert evaluate(parse_cards("5h4d3c2sAs")) < evaluate(parse_cards("6h5d4c3s2h"))


def test_seven_cards_pick_the_best_five():
    # Board makes a flush; the pair is irrelevant.
    assert cat("As9s7s4s2s KdKh") == FLUSH
    # Trips plus a pair on a seven card hand is a full house.
    assert cat("7c7d7hKsKd2c3d") == FULL_HOUSE
    # Two trips: the lower one plays as the pair.
    seven = evaluate(parse_cards("9c9d9hKsKdKh2c"))
    assert category_of(seven) == FULL_HOUSE
    assert describe(seven) == "Full House, Kings full of Nines"


def test_kickers_matter():
    assert evaluate(parse_cards("AcAdKs9d2h")) > evaluate(parse_cards("AcAdQs9d2h"))
    assert evaluate(parse_cards("AcAdKsQd9h")) > evaluate(parse_cards("AcAdKsQd8h"))
    assert evaluate(parse_cards("AcAdKsQd9h")) == evaluate(parse_cards("AhAsKdQc9s"))


def test_seven_card_matches_brute_force():
    rng = random.Random(7)
    deck = list(range(52))
    for _ in range(300):
        hand = rng.sample(deck, 7)
        brute = max(evaluate(c) for c in itertools.combinations(hand, 5))
        assert evaluate(hand) == brute
