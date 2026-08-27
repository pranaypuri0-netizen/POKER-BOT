"""The table you are actually sitting at.

Everything the bot needs to know about the game -- who is playing, what they
have in front of them, the blinds, and where you are sitting -- lives in one
:class:`TableConfig` object.  Nothing is hard-coded in the interface, so any of
it can be set on the command line, answered in the setup questions, edited
mid-session, or saved to a file and loaded again next time.

The rules that keep a table legal live in :meth:`TableConfig.validate`, so a
bad table is caught once, in one place, with a message that says how to fix it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from .gamestate import position_names

MIN_PLAYERS = 2
MAX_PLAYERS = 10


class ConfigError(ValueError):
    """Raised when a table would not be a legal game."""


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
    #: "rotate" moves the button every hand; any position label ("BTN", "CO",
    #: "SB", ...) keeps you there; "ask" asks before each hand.
    position_mode: str = "rotate"
    #: Which of the playing seats posts the small blind next hand.
    sb_pointer: int = 0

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
        if self.position_mode not in ("rotate", "ask"):
            labels = position_names(max(len(self.playing_indices()), MIN_PLAYERS))
            if self.position_mode not in labels:
                raise ConfigError(
                    f"{self.position_mode!r} is not a position at a {len(labels)}-handed table; "
                    f"use one of {', '.join(labels)}, or 'rotate' / 'ask'")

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

        wanted = hero_position or (self.position_mode
                                   if self.position_mode not in ("rotate", "ask") else None)
        # Hero may be broke or sitting out -- the table still has a seating
        # order, it just cannot be anchored on a player who is not in the hand.
        hero_slot = playing.index(self.hero_index) if self.hero_index in playing else None
        if wanted and hero_slot is not None:
            labels = position_names(count)
            if wanted not in labels:
                raise ConfigError(
                    f"{wanted!r} is not a position at a {count}-handed table; "
                    f"use one of {', '.join(labels)}")
            # Put hero on the seat that carries the position they asked for.
            pointer = (hero_slot - labels.index(wanted)) % count
        else:
            pointer = self.sb_pointer % count
        return [playing[(pointer + i) % count] for i in range(count)]

    def advance_button(self) -> None:
        """Move the blinds one seat on, the way a dealer would."""
        playing = self.playing_indices()
        if playing:
            self.sb_pointer = (self.sb_pointer + 1) % len(playing)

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
            "sb_pointer": self.sb_pointer,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TableConfig":
        config = cls(
            seats=[Seat.from_dict(item) for item in data.get("seats", [])],
            hero_index=int(data.get("hero_index", 0)),
            small_blind=float(data.get("small_blind", 0.5)),
            big_blind=float(data.get("big_blind", 1.0)),
            ante=float(data.get("ante", 0.0)),
            style=str(data.get("style", "by-the-book")),
            trials=int(data.get("trials", 4000)),
            seed=data.get("seed"),
            position_mode=str(data.get("position_mode", "rotate")),
            sb_pointer=int(data.get("sb_pointer", 0)),
        )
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
    def describe(self) -> str:
        """The whole table as a readable block -- what ``settings`` shows you."""
        playing = self.playing_indices()
        order = self.hand_seat_order() if len(playing) >= MIN_PLAYERS else []
        del playing
        labels = position_names(len(order)) if order else []
        position_of = {seat_index: labels[i] for i, seat_index in enumerate(order)}

        lines = [
            f"  blinds     {self.small_blind:g}/{self.big_blind:g}"
            + (f" with a {self.ante:g} ante" if self.ante else ""),
            f"  style      {self.style}",
            f"  position   {self.position_mode}"
            + ("  (button moves every hand)" if self.position_mode == "rotate" else ""),
            f"  thinking   {self.trials:,} trials per decision"
            + (f", seed {self.seed}" if self.seed is not None else ""),
            "",
            f"  {'seat':<4} {'player':<14} {'stack':>10}  {'bb':>7}  position",
        ]
        for index, seat in enumerate(self.seats):
            marker = "*" if index == self.hero_index else " "
            where = position_of.get(index, "sitting out" if seat.sitting_out else "no chips")
            big_blinds = seat.stack / self.big_blind if self.big_blind else 0.0
            lines.append(f"  {marker}{index:<3} {seat.name:<14} {seat.stack:>10.2f}  "
                         f"{big_blinds:>6.1f}  {where}")
        lines.append("")
        lines.append("  * = you")
        return "\n".join(lines)
