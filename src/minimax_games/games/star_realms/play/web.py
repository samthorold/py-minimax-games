"""The play page's web adapter: routes, thin handlers and rendering.

`create_app` builds the app from what it depends on; `main.main` reads the
config and calls it.

Routes: `GET /` (the new-game form), `POST /games` (deal a game, 303 to
its page), `GET /games/{id}` (the board), `POST /games/{id}/actions` (take
one offered action, the bot's turn if it comes, 303 back to the board),
`POST /games/{id}/play-all` (Play all: the person's automatic actions,
303 back to the board).
Every page is whole and boosted (`hx-boost`), so a click swaps in the next
board.
"""

import secrets
import threading
from collections.abc import Callable, Mapping
from pathlib import Path

from jinja2 import Environment, PackageLoader, select_autoescape
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException
from starlette.requests import Request
from starlette.responses import HTMLResponse, RedirectResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from minimax_games.games.star_realms import rules
from minimax_games.games.star_realms.bots import Bot
from minimax_games.games.star_realms.play import game
from minimax_games.games.star_realms.play.board import board
from minimax_games.games.star_realms.play.engine import Engine
from minimax_games.games.star_realms.view import observe

STATIC = Path(__file__).parent / "static"

templates = Environment(
    loader=PackageLoader("minimax_games.games.star_realms.play"),
    autoescape=select_autoescape(),
)


def _render(name: str, status_code: int = 200, **context: object) -> HTMLResponse:
    return HTMLResponse(
        templates.get_template(name).render(**context), status_code=status_code
    )


def create_app(
    runs: Path,
    bots: Mapping[str, Callable[[int], Bot]],
    new_seed: Callable[[], int],
    games: dict[str, game.Game],
    engine: Engine | None,
) -> Starlette:
    """The app: games saved under `runs`, against the bots in `bots` (each
    built from a seed; the first is the new-game form's default), a fresh
    game's seed from `new_seed` when none is
    given. Games in progress are held in memory, in `games`, keyed by an id
    in the URL. Each saved game records `engine`, the commit it is played
    on (None when it isn't known)."""
    lock = threading.Lock()

    def found(request: Request) -> game.Game:
        try:
            return games[request.path_params["id"]]
        except KeyError:
            raise HTTPException(404, "no such game") from None

    def index(request: Request) -> Response:
        return _render("index.html", bots=list(bots))

    async def create(request: Request) -> Response:
        form = await request.form()
        name = str(form.get("bot"))
        seat = str(form.get("seat", "0"))
        seed = str(form.get("seed") or new_seed())
        if name not in bots or seat not in ("0", "1") or not seed.isdigit():
            raise HTTPException(400, "choose a bot, a seat and a seed of digits")
        game_id = secrets.token_hex(8)
        path = runs / f"seed-{seed}-{game_id}.jsonl"
        # Each seat's bot is built from the seed plus its seat, as the
        # tournament builds them, so the game replays on its own.
        bot = bots[name](int(seed) + 1 - int(seat))
        started = await run_in_threadpool(
            game.start, int(seed), name, bot, int(seat), path, engine
        )
        games[game_id] = started
        return RedirectResponse(f"/games/{game_id}", status_code=303)

    def show(request: Request) -> Response:
        played = found(request)
        view = observe(played.state, played.seat)
        actions = (
            rules.legal_actions(played.state)
            if played.state.current == played.seat
            else ()
        )
        return _render(
            "game.html",
            game=played,
            board=board(view, actions),
            at=len(played.decisions),
            play_all=game.can_play_all(played),
            path=request.url.path,
            winner=rules.winner(played.state),
        )

    async def act(request: Request) -> Response:
        played = found(request)
        form = await request.form()
        at, index = str(form.get("at", "")), str(form.get("index", ""))
        if not (at.isdigit() and index.isdigit()):
            raise HTTPException(400, "no action chosen")

        def taking() -> None:
            with lock:
                game.take(played, int(at), int(index))

        # The bot's turn runs here, off the event loop; the lock keeps a
        # second click from interleaving with it.
        await run_in_threadpool(taking)
        return RedirectResponse(f"/games/{request.path_params['id']}", 303)

    async def play_all(request: Request) -> Response:
        played = found(request)
        form = await request.form()
        at = str(form.get("at", ""))
        if not at.isdigit():
            raise HTTPException(400, "no decision count")

        def playing() -> None:
            with lock:
                game.play_all(played, int(at))

        # Off the event loop, as `act`: the lock may be held by a bot's turn.
        await run_in_threadpool(playing)
        return RedirectResponse(f"/games/{request.path_params['id']}", 303)

    return Starlette(
        routes=[
            Route("/", index),
            Route("/games", create, methods=["POST"]),
            Route("/games/{id}", show),
            Route("/games/{id}/actions", act, methods=["POST"]),
            Route("/games/{id}/play-all", play_all, methods=["POST"]),
            Mount("/static", StaticFiles(directory=STATIC), name="static"),
        ]
    )
