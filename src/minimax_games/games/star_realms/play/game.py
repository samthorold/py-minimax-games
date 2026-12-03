"""A game between a person and a bot, as the play page holds it.

The engine is the domain: this only mirrors `match.play_match`'s loop, with
one seat's decisions coming from the person instead of a bot. After each of
the person's decisions the bot plays for as long as it is its turn, so the
page is only ever shown on the person's turn or at the end.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

from minimax_games.games.star_realms import rules, transcript
from minimax_games.games.star_realms.action import Action, EndTurn
from minimax_games.games.star_realms.bots import Bot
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


def start(seed: int, bot_name: str, bot: Bot, seat: int, path: Path) -> Game:
    """A new game dealt from `seed`, automatic play applied, and the bot's
    first turn played if it moves first, saved to `path` as it goes: a
    JSON Lines file whose first line holds the seed, the bot and the
    person's seat, and each later line one decision, by its index into
    `rules.legal_actions` (with the engine's description of it, for a
    reader)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    header = {"seed": seed, "bot": bot_name, "seat": seat}
    path.write_text(json.dumps(header) + "\n", encoding="utf-8")
    lines: list[str] = []
    state = rules.auto_play(rules.new_game(seed), _recorder(seat, lines))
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


def replay(path: Path) -> Replayed:
    """The game saved at `path` (`start`), replayed through the engine from
    its seed and decisions, to where it ended or was left."""
    header, *decisions = (
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
    )
    state = rules.auto_play(rules.new_game(header["seed"]))
    for decision in decisions:
        state = rules.advance(state, rules.legal_actions(state)[decision["index"]])
    return Replayed(header["seed"], header["bot"], header["seat"], state)


def _recorder(seat: int, lines: list[str]) -> rules.OnAction:
    """Adds the bot's automatic actions (the player's not in `seat`) to
    `lines`."""

    def record(state: GameState, action: Action) -> None:
        if state.current != seat:
            lines.append(describe(action, state) + " (automatic)")

    return record


def _apply(game: Game, index: int) -> None:
    action = rules.legal_actions(game.state)[index]
    if game.state.current != game.seat:
        game.bot_turn.append(describe(action, game.state))
    saved = {"index": index, "action": transcript.describe(action, game.state)}
    with game.path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(saved) + "\n")
    game.state = rules.advance(game.state, action, _recorder(game.seat, game.bot_turn))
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
