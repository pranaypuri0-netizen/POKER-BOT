"""The table you are actually sitting at.

Everything the bot needs to know about the game -- who is playing, what they
have in front of them, the blinds, and where you are sitting -- lives in one
:class:`TableConfig` object.  Nothing is hard-coded in the interface, so any of
it can be set on the command line, answered in the setup questions, edited
mid-session, or saved to a file and loaded again next time.

The rules that keep a table legal live in :meth:`TableConfig.validate`, so a
bad table is caught once, in one place, with a message that says how to fix it.

Position is two separate questions, and keeping them separate is what stops
"I am on the button" from being heard as "put me on the button forever":

* :attr:`TableConfig.button_index` says which *player* has the dealer button
  right now.  Naming your position just moves that button so you are sitting
  where you said, and the button carries on moving from there.
* :attr:`TableConfig.position_mode` says what happens between hands --
  ``"rotate"`` passes the button on like a real dealer, ``"fixed"`` keeps you
  in :attr:`TableConfig.fixed_position` for drilling one seat, and ``"ask"``
  asks you before every hand.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .gamestate import position_names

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
