"""The play page's entry point (`task play`): read the config from the
environment, build the app from it and serve it on localhost.

Config (each optional):

- `PLAY_HOST`: the address to listen on, `127.0.0.1` by default (local only).
- `PLAY_PORT`: the port, 8000 by default.
- `PLAY_RUNS`: where games are saved, `runs/play` by default (gitignored).
"""

import os
import random
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from minimax_games.games.star_realms.bots import BenchmarkBot, Bot
from minimax_games.games.star_realms.cli import BENCHMARK_ONLY, BOTS, configured
from minimax_games.games.star_realms.play import engine

CHAMPION = "planner:pf01"
"""The bot offered first: the current champion (docs/star-realms.md)."""


@dataclass(frozen=True, slots=True)
class Config:
    host: str
    port: int
    runs: Path


def read_config(environ: Mapping[str, str]) -> Config:
    """The config in `environ` (`os.environ` when run), with local defaults."""
    return Config(
        host=environ.get("PLAY_HOST", "127.0.0.1"),
        port=int(environ.get("PLAY_PORT", "8000")),
        runs=Path(environ.get("PLAY_RUNS", "runs/play")),
    )


def _bot(name: str, seed: int) -> Bot:
    """The bot `name`, built from `seed` as the tournament builds it."""
    bot = configured(name)(seed)
    assert not isinstance(bot, BenchmarkBot), f"{name} sees the whole state"
    return bot


def offered_bots() -> dict[str, Callable[[int], Bot]]:
    """The bots a person can play, by name: the champion first, then every
    bot the tournament accepts except the benchmark-only ones, which see
    the whole state."""
    names = [CHAMPION, *(name for name in BOTS if name not in BENCHMARK_ONLY)]
    return {name: partial(_bot, name) for name in names}


def main() -> None:
    import uvicorn

    from minimax_games.games.star_realms.play.web import create_app

    config = read_config(os.environ)
    app = create_app(
        runs=config.runs,
        bots=offered_bots(),
        new_seed=lambda: random.randrange(2**31),
        games={},
        # Read once: the engine serving the page is the one it was started
        # with, whatever the checkout changes to after.
        engine=engine.current(Path(__file__).parent),
    )
    print(f"Play at http://{config.host}:{config.port}/", flush=True)
    uvicorn.run(app, host=config.host, port=config.port)


if __name__ == "__main__":
    main()
