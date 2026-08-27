"""No-limit Hold'em state: seats, streets, betting and pots.

This is the model both the text interface and (later) the webcam front-end
drive.  It owns the rules -- what a legal action is, what the pot is, when a
street ends -- so the strategy layer only ever has to answer "what should hero
do with *this* state".

All chip amounts are plain numbers in whatever unit you start the session with;
the CLI uses big blinds by default, which keeps the strategy thresholds honest.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Dict, List, Optional, Sequence

from .cards import cards_str, chips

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
