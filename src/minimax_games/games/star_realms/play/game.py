"""A game between a person and a bot, as the play page holds it.

The engine is the domain: this only mirrors `match.play_match`'s loop, with
one seat's decisions coming from the person instead of a bot. After each of
the person's decisions the bot plays for as long as it is its turn, so the
page is only ever shown on the person's turn or at the end.

The bot plays with automatic play, as in `play_match`; the person without
it (`rules.apply`), every action theirs, with Play all (`play_all`) to take
the automatic ones in one click (docs/star-realms.md, Harness).
"""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from minimax_games.games.star_realms import rules, transcript
from minimax_games.games.star_realms.action import Action, EndTurn
from minimax_games.games.star_realms.bots import Bot
from minimax_games.games.star_realms.play.engine import Engine, named
from minimax_games.games.star_realms.play.labels import describe
from minimax_games.games.star_realms.state import GameState
from minimax_games.games.star_realms.view import observe


@dataclass
class Game:
    """One game in progress: `seat` (0 or 1) is the person's, the other
    `bot`'s, built for this game as `bot_name`. `decisions` lists every
    decision applied, by both players, as its index into
    `rules.legal_actions` of the state it was taken in. `bot_turn` is the
    bot's last turn, described line by line (`labels.describe`). The game
    is saved to `path` as it goes (`replay` reads it)."""

    seed: int
    bot_name: str
    seat: int
    bot: Bot
    state: GameState
    path: Path
    decisions: list[int] = field(default_factory=list)
    bot_turn: list[str] = field(default_factory=list)


def start(
    seed: int, bot_name: str, bot: Bot, seat: int, path: Path, engine: Engine | None
) -> Game:
    """A new game dealt from `seed`, and the bot's first turn played (with
    automatic play) if it moves first, saved to `path` as it goes: a JSON
    Lines file whose first line holds the seed, the bot, the person's seat,
    `manual` (the person plays without automatic play) and `engine` (the
    commit it is played on, null when not known), and each later line one
    decision, by its index into
    `rules.legal_actions` (with the engine's description of it, for a
    reader)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    header = {
        "seed": seed,
        "bot": bot_name,
        "seat": seat,
        "manual": True,
        "engine": None if engine is None else asdict(engine),
    }
    path.write_text(json.dumps(header) + "\n", encoding="utf-8")
    lines: list[str] = []
    state = _settle(rules.new_game(seed), seat, _recorder(seat, lines))
    played = Game(seed, bot_name, seat, bot, state, path, bot_turn=lines)
    _bot_plays(played)
    return played


@dataclass(frozen=True, slots=True)
class Replayed:
    """A saved game replayed: who played it, and the state it reached."""

    seed: int
    bot: str
    seat: int
    state: GameState


class ReplayError(Exception):
    """A saved game that doesn't replay on this engine: one of its decisions
    is no longer a legal action, as when the rules changed after it was
    played."""


def replay(path: Path, *, current: Engine | None) -> Replayed:
    """The game saved at `path` (`start`), replayed through the engine from
    its seed and decisions, to where it ended or was left. A file whose
    header says `manual` was played as `start` plays now, the person's turns
    without automatic play; one without it (saved before the page had
    manual play) had automatic play on both seats.

    A decision that indexes past the legal actions raises `ReplayError`,
    naming the file, the decision's line, the engine the file was played on
    and `current`, the engine replaying it, so the reader knows which
    commit to check out. (A decision still in range on changed rules can
    name another action, and isn't detected.)"""
    header, *decisions = (
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
    )
    seat = header["seat"] if header.get("manual", False) else None
    state = _settle(rules.new_game(header["seed"]), seat)
    for line, decision in enumerate(decisions, start=2):
        actions = rules.legal_actions(state)
        index = decision["index"]
        if not 0 <= index < len(actions):
            played = header.get("engine")
            raise ReplayError(
                f"{path}, line {line}: decision {index} is not one of the"
                f" {len(actions)} legal actions; the game was played on"
                f" {named(None if played is None else Engine(**played))},"
                f" this engine is {named(current, 'not a git checkout')}"
            )
        state = _settle(rules.apply(state, actions[index]), seat)
    return Replayed(header["seed"], header["bot"], header["seat"], state)


def _recorder(seat: int, lines: list[str]) -> rules.OnAction:
    """Adds the bot's automatic actions (the player's not in `seat`) to
    `lines`."""

    def record(state: GameState, action: Action) -> None:
        if state.current != seat:
            lines.append(describe(action, state) + " (automatic)")

    return record


def _settle(
    state: GameState, seat: int | None, on_action: rules.OnAction | None = None
) -> GameState:
    """`state` with automatic play applied unless it is the person's turn
    (`seat`; None when both seats play automatically, as `advance` does):
    the person's turn is left as the bare rules leave it."""
    return state if state.current == seat else rules.auto_play(state, on_action)


def _apply(game: Game, index: int) -> None:
    action = rules.legal_actions(game.state)[index]
    if game.state.current != game.seat:
        game.bot_turn.append(describe(action, game.state))
    saved = {"index": index, "action": transcript.describe(action, game.state)}
    with game.path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(saved) + "\n")
    game.state = _settle(
        rules.apply(game.state, action), game.seat, _recorder(game.seat, game.bot_turn)
    )
    game.decisions.append(index)


def _bot_plays(game: Game) -> None:
    """The bot's decisions, as long as it is its turn and the game goes on."""
    while rules.winner(game.state) is None and game.state.current != game.seat:
        actions = rules.legal_actions(game.state)
        chosen = game.bot.choose(observe(game.state, game.state.current), actions)
        _apply(game, actions.index(chosen))


def take(game: Game, at: int, index: int) -> bool:
    """Apply the person's decision `index`, offered after `at` decisions,
    if it is still theirs to make, then the bot's turn if it has come: a
    stale offer (a page from before the last decision, a second click) or
    a game over changes nothing. Whether it was applied."""
    actions = rules.legal_actions(game.state)
    if (
        at != len(game.decisions)
        or game.state.current != game.seat
        or not 0 <= index < len(actions)
    ):
        return False
    if isinstance(actions[index], EndTurn):
        game.bot_turn = []
    _apply(game, index)
    _bot_plays(game)
    return True


def _next_automatic(state: GameState) -> int | None:
    """The index of the first legal action the engine would take
    automatically (`rules.automatic`), as `rules.auto_play` takes them, if
    any."""
    actions = rules.legal_actions(state)
    return next(
        (i for i, action in enumerate(actions) if rules.automatic(state, action)),
        None,
    )


def can_play_all(game: Game) -> bool:
    """Whether it is the person's turn and Play all would play something."""
    return game.state.current == game.seat and _next_automatic(game.state) is not None


def play_all(game: Game, at: int) -> bool:
    """Play all, offered after `at` decisions: apply, one at a time and each
    saved as its own decision, every action the engine would take
    automatically from here (`rules.auto_play`), and nothing else. A stale
    offer changes nothing, as in `take`. Whether it was applied."""
    if at != len(game.decisions) or game.state.current != game.seat:
        return False
    while (index := _next_automatic(game.state)) is not None:
        _apply(game, index)
    return True
