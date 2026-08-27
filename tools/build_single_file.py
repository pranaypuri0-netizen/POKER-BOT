"""Build a single-file, copy-pasteable version of the bot.

Concatenates the package in dependency order, strips the intra-package
imports, hoists the standard-library ones to the top, and rewrites the two
module-qualified references (``charts.`` and ``ev.``) now that everything
shares one namespace.

    python3 tools/build_single_file.py [output.py]

The result is byte-for-byte generated from the package, so the single file
never drifts from the real source -- rerun this instead of editing it.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Dependency order: every module only refers to ones above it.
MODULES = [
    ("poker/cards.py", "Cards"),
    ("poker/evaluator.py", "Hand evaluator"),
    ("poker/preflop_strength.py", "Preflop strength table (generated)"),
    ("poker/ranges.py", "Ranges"),
    ("poker/equity.py", "Equity"),
    ("poker/board.py", "Board texture and hand classification"),
    ("poker/charts.py", "Preflop charts"),
    ("poker/gamestate.py", "Game state and betting engine"),
    ("poker/opponent.py", "Opponent models"),
    ("poker/modeling.py", "Range inference"),
    ("poker/strategy/base.py", "Play styles and decisions"),
    ("poker/strategy/engine.py", "The EV engine"),
    ("poker/strategy/by_the_book.py", "The by-the-book play style"),
    ("poker/config.py", "Table configuration"),
    ("poker/cli.py", "Text interface"),
]

HEADER = '''"""A Texas Hold'em bot that plays by the book -- single file edition.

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
'''

RELATIVE_IMPORT = re.compile(r"^\s*from \.")
ABSOLUTE_IMPORT = re.compile(r"^\s*(?:import |from (?!\.)\w[\w.]* import )")
TRAILING_MAIN = re.compile(r'if __name__ == "__main__":\s*\n\s*raise SystemExit\(main\(\)\)\s*$')


def strip_docstring(text: str) -> tuple[str, str]:
    """Split a module's leading docstring off from its body."""
    stripped = text.lstrip()
    if not stripped.startswith('"""'):
        return "", text
    end = stripped.index('"""', 3) + 3
    return stripped[:end], stripped[end:].lstrip("\n")


def collect(path: Path) -> tuple[str, set[str], str]:
    docstring, body = strip_docstring(path.read_text())
    imports: set[str] = set()
    kept: list[str] = []
    lines = body.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index]
        is_relative = bool(RELATIVE_IMPORT.match(line))
        is_absolute = bool(ABSOLUTE_IMPORT.match(line))
        if line.strip() == "from __future__ import annotations":
            index += 1
            continue
        if is_relative or is_absolute:
            # An import can run over several lines inside parentheses; take the
            # whole statement, not just the line the keyword sits on.
            statement = [line]
            depth = line.count("(") - line.count(")")
            while depth > 0 and index + 1 < len(lines):
                index += 1
                statement.append(lines[index])
                depth += lines[index].count("(") - lines[index].count(")")
            if is_absolute:
                imports.add(" ".join(part.strip() for part in statement).replace("( ", "(")
                            .replace(" )", ")"))
            index += 1
            continue
        kept.append(line)
        index += 1
    return docstring, imports, "\n".join(kept).strip("\n")


def merge_imports(statements: set[str]) -> str:
    """One line per module, so the single file does not open with duplicates."""
    plain: set[str] = set()
    from_names: dict[str, set[str]] = {}
    for statement in statements:
        if statement.startswith("import "):
            plain.add(statement)
            continue
        module, _, names = statement.partition(" import ")
        module = module[len("from "):].strip()
        cleaned = names.strip().strip("()")
        from_names.setdefault(module, set()).update(
            name.strip() for name in cleaned.split(",") if name.strip())

    lines = sorted(plain)
    for module in sorted(from_names):
        names = ", ".join(sorted(from_names[module], key=str.lower))
        line = f"from {module} import {names}"
        if len(line) > 88:
            wrapped = ",\n    ".join(sorted(from_names[module], key=str.lower))
            line = f"from {module} import (\n    {wrapped},\n)"
        lines.append(line)
    return "\n".join(lines)


def banner(title: str) -> str:
    rule = "#" + " " + "-" * 74
    return f"\n\n{rule}\n# {title}\n{rule}\n"


def comment_block(docstring: str) -> str:
    inner = docstring.strip('"').strip("\n")
    return "\n".join(("# " + line).rstrip() for line in inner.splitlines())


def main() -> None:
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "pokerbot.py"
    imports: set[str] = set()
    sections: list[str] = []

    for relative, title in MODULES:
        docstring, module_imports, body = collect(ROOT / relative)
        imports |= module_imports
        # The package's module boundaries become one namespace here.
        body = re.sub(r"(?<![\w.])charts\.", "", body)
        body = re.sub(r"(?<![\w.])ev\.", "", body)
        body = body.replace("describe_score", "describe").replace("describe_hand", "describe")
        body = TRAILING_MAIN.sub("", body).rstrip() + "\n"
        sections.append(banner(f"{title}   ({relative})") + "\n" + comment_block(docstring)
                        + "\n\n" + body)

    text = (HEADER + "\nfrom __future__ import annotations\n\n"
            + merge_imports(imports) + "\n"
            + "".join(sections)
            + '\n\n' + "#" + " " + "-" * 74 + "\n# Entry point\n"
            + "#" + " " + "-" * 74 + "\n\n"
            + 'if __name__ == "__main__":\n    raise SystemExit(main())\n')
    out_path.write_text(text)
    print(f"wrote {out_path} ({len(text.splitlines()):,} lines)")


if __name__ == "__main__":
    main()
