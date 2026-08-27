# Poker bot

A no-limit Texas Hold'em decision engine that plays by the book, explains every
decision it makes, and is built so that a webcam front-end can be dropped in
later without touching the poker.

You feed it the cards and the betting; it tells you what to do and why.

```
$ python3 -m poker

hand #1  --  hero is in the BTN with 100 behind
your two cards (e.g. AhKd): AhKh
  A♥ K♥
P3 [UTG]: f
P4 [HJ]: f
P5 [CO]: r 3

ACTION: raise to 9
  hand: AKs
  - AKs in the BTN (BUTTON), 100bb effective, 1 raise(s) and 0 limper(s) before hero
  - facing a CUTOFF open; chart: three-bet 6%, call 8%
  - AKs is a value three-bet here
```

Nothing outside the Python standard library is required.  Python 3.10 or newer.

## Two copies of the same code

`pokerbot.py` is the whole engine in one file -- paste it into a single `.py`
and run it.  The `poker/` package is the same code split into modules, and it is
what the tests and tools import.  The single file is generated from the package
by `tools/build_single_file.py`, so the two never drift; rerun that after
changing the package rather than editing `pokerbot.py` by hand.

## Running it

```bash
python3 pokerbot.py                    # the single-file version
python3 -m poker                       # the package -- identical behaviour
python3 -m pytest -q                   # the test suite
python3 tools/selfplay.py --hands 300 --opponent mixed    # play it against bots
```

## Setting up your table

Starting it asks about the game you are actually in -- how many players, what
everyone has in front of them, the blinds, and where you are sitting.  Every
question offers the current value, so pressing enter through it takes seconds.

Skip the questions with `--no-setup`, or answer them up front:

```bash
python3 -m poker --players 9 --stack 200 --bb 2 --ante 0.25
python3 -m poker --stacks 120,80,55 --names me,Ana,Bo    # you are always first
python3 -m poker --position BTN        # you are on the button right now
python3 -m poker --config mytable.json # a table you saved earlier
```

| flag | what it sets |
| --- | --- |
| `--players N` | seats at the table (2-10) |
| `--stack N` | the same stack for everyone |
| `--stacks a,b,c` | a different stack per player, you first |
| `--names a,b,c` | player names, you first |
| `--bb` `--sb` `--ante` | the blinds (the small blind defaults to half the big one) |
| `--position` | where you are sitting now (see below) |
| `--style` `--trials` `--seed` | how the bot plays and how hard it thinks |
| `--config FILE` | load a saved table; flags still layer on top |
| `--no-setup` | do not ask the setup questions |

Nothing is fixed once you start.  Type `settings` at any prompt to change it:

```
settings> stack Ana 82.50      someone's chips were wrong
settings> bb 4                 the blinds went up
settings> add Sam 100          a new player sat down
settings> remove Bo            and Bo left
settings> sitout Ana           deal her out for a bit
settings> me Ana               you moved seats
settings> position CO          you are in the cutoff this hand
settings> save mytable.json    keep it for next time
```

Every edit is checked before it is applied, so the table can never end up in a
state that is not a legal game -- and a correction typed in the middle of a hand
is held back and applied once that hand settles, rather than being overwritten
by the result.  Changes that move seats around (`add`, `remove`, `me`, `sitout`)
wait until the hand finishes, because the hand in progress is paying out to the
seats it was dealt to.

## Where you are sitting

Position is two questions, not one, and `--position` / `settings> position`
answer either:

| you type | what it means |
| --- | --- |
| `position BTN` | you are on the button **right now** -- and it keeps moving |
| `position rotate` | pass the button on every hand (the default) |
| `position fixed BTN` | deal you the button every hand, for drilling one seat |
| `position ask` | ask which position you are in before every hand |

Naming a position seats you there for the next hand and then the button carries
on round the table, the way it does in a real game -- being dealt the same seat
every hand is something you have to ask for with `fixed`.

The button is tracked by *player*, not by a count of seats, so it stays with the
person holding it when someone sits out, busts or joins: they are stepped over
the way a dealer steps over an empty chair, and they get the button back in
their turn.  Each hand starts with the seating laid out so you can see it move:

```
hand #4  --  you are me in the HJ with 98 behind (98bb)
  SB P3 98.5 | BB P4 99 | UTG P5 100 | HJ *me 98 | CO P1 101.5 | BTN(D) P2 99.5

...

next hand: you are in the UTG next hand, then the button moves on
```

Two other things worth knowing at the table: `undo` takes back the last action
you entered, which is what you want the moment you mistype an opponent's bet;
and a card that is already in play this hand is refused rather than quietly
producing a wrong recommendation.

The bot drives the table itself: it knows the blinds, the positions, whose turn
it is and which actions are legal, so all you type is what you see.

| you type | means |
| --- | --- |
| `f` / `x` / `c` | fold / check / call |
| `b 5` | bet 5 |
| `r 12` | raise **to** 12, the way a poker room says it |
| `allin` | the rest of the stack |
| `bet pot` / `bet 2/3` / `bet 75%` | sized off the pot |
| `raise 3x` | three times the bet being faced |
| `bet 12bb` | counted in big blinds |
| *enter* | on hero's turn, take the recommendation |
| `undo` | take back the last action entered |
| `settings` / `save` | change the table, write it to a file |
| `why` / `ranges` / `reads` / `table` | reasoning, opponent ranges, stats, chip counts |

## How it decides

**Preflop is charted.** Opening, three-betting, four-betting, squeezing,
isolating limpers and short-stack jamming all come from
[`poker/charts.py`](poker/charts.py), keyed by position bucket.  The charts mix
where real charts mix -- `AJs:0.5` means three-bet it half the time -- so the
bot is not trivially readable.  Below 15bb it stops consulting charts written
for 100bb and switches to jam-or-fold.

**Postflop is priced, not charted.** For every legal action the engine builds
the opponent's response and works out what the action is worth in chips:

```
EV(bet b) = P(fold) x pot
          + P(call) x (equity vs the callers x (pot + b + calls) - b + future value)
          + P(raise) x EV(best response to the raise)
```

The pieces behind that are the interesting part:

- **Ranges, not guesses.** Each opponent starts on the chart range their preflop
  line implies, then every action since narrows it.  A call keeps the part of
  the range that beat the price it was offered; a bet keeps a polarised top and
  bottom; a check keeps the middle and thins out the top.  "Top" always means
  top *by equity on this board*, so the read is board aware.
- **Minimum defence frequency.** Against a bet of `b` into `p` a player only
  has to defend `p / (p + b)` of their range.  Assuming they defend more than
  that is how bots talk themselves into bad bluffs, so the model does not.
- **Range support.** A bet is only credible if the range making it holds enough
  value hands to justify its bluffs -- at most `value x b/(p+b)` of them.  Bet
  bigger than your range can support and the model has the opponent look you
  up, which is what stops the engine inventing overbet shoves it cannot back.
- **Equity realisation.** Raw equity assumes a free run to showdown.  Position,
  stack depth, whether the hand is a draw and how many players are in all
  change how much of it survives, and implied and reverse-implied odds are
  priced separately on top.
- **Bluff discipline.** A bet that is called by better is a bluff, and the bot
  only bluffs with hands that have outs or blockers, at roughly the frequency
  that keeps its betting range balanced.  Hands with showdown value check.

Every one of those numbers is in the decision report, so you can disagree with
it on the evidence.

## Play styles

The engine is one set of arithmetic driven by a `StyleProfile` -- a set of
dials for thin value, bluff frequency, sizing, and how much aggression it
respects:

```python
StyleProfile(name="by-the-book", value_threshold=0.55, bluff_ratio=1.0, ...)
```

`by-the-book` is implemented today.  **Aggressive** and **conservative** are the
next step and are a matter of moving those dials, not writing a second bot --
register a profile in `poker/strategy/base.py` and pass `--style` to the CLI.

## Where the webcam goes

The card reader replaces exactly one thing: the `ask_cards` prompts in
[`poker/cli.py`](poker/cli.py).  Everything below that speaks in card integers
and a `GameState`, so a vision layer only has to produce `[int]` card lists and
call `state.apply(...)` with what it sees.  Nothing in the strategy layer knows
or cares where the cards came from.

## Layout

| file | what it does |
| --- | --- |
| `poker/cards.py` | cards as ints, parsing, pretty printing |
| `poker/evaluator.py` | 7-card hand evaluator (~320k hands/second) |
| `poker/equity.py` | Monte-Carlo and exact equity, range-vs-range equity maps |
| `poker/ranges.py` | range notation, weighted combos, the 169-hand grid |
| `poker/preflop_strength.py` | generated all-in equity table (see `tools/`) |
| `poker/charts.py` | the preflop book |
| `poker/config.py` | the table: players, stacks, blinds, position, validation |
| `poker/board.py` | board texture, made hands, draws, blockers |
| `poker/gamestate.py` | seats, streets, betting rules, side pots |
| `poker/opponent.py` | VPIP/PFR/aggression reads, preflop range assignment |
| `poker/modeling.py` | street-by-street range narrowing |
| `poker/strategy/engine.py` | the EV engine |
| `poker/strategy/by_the_book.py` | the play style built on it |
| `poker/cli.py` | the text interface |
| `tools/selfplay.py` | plays the bot against scripted opponents |
| `tools/gen_preflop_strength.py` | regenerates the equity table |

## Does it work?

The pieces are checked separately, because a poker bot that is wrong somewhere
in the middle still produces confident-looking output:

- the **evaluator** is verified against brute-force best-of-21 on random seven
  card hands;
- **equity** is checked against textbook matchups -- AA vs KK 82%, 77 vs AKo
  55%, AKs against a random hand 67%, and exact enumeration on the river;
- the **betting engine** is tested on min-raises, the big blind's option,
  undersized all-ins that do not reopen the action, and side pots;
- **chart frequencies** land near standard solver defaults: UTG opens 15%, CO
  27%, BTN 42%, and the big blind defends 45% against a button open;
- the **response model** is pinned by a test asserting the thing that has to be
  true -- as the bet size goes up, more of the opponent's range folds and
  what is left calling gets stronger.

End to end, `tools/selfplay.py` deals real cards and plays full hands against
scripted opponents.  Over 500 hands each (95% intervals; the variance is large
because one cooler moves the number a long way):

| opponents | win rate |
| --- | --- |
| calling stations | +577 +/- 530 bb/100 |
| mixed table | +485 +/- 471 bb/100 |
| random | +257 +/- 306 bb/100 |
| maniacs | +123 +/- 242 bb/100 |
| nits | +25 +/- 52 bb/100 *(1500 hands)* |

The first four numbers are enormous because those opponents are far worse than
anyone you will actually play.  The last one is the honest one: against a table
of five players who fold everything, there is almost nothing to win, and
breaking even there is the expected result rather than a disappointment.
