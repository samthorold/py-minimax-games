"""The engine a game is played on: the git commit of the checkout the play
page runs from, so a saved game can be replayed on the rules it was played
under after they change (docs/star-realms.md, Playing a bot)."""

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class Engine:
    """The checkout's commit, and whether its tree had uncommitted changes
    (`dirty`), when the engine might differ from the commit's."""

    commit: str
    dirty: bool


def current(directory: Path) -> Engine | None:
    """The engine of the git checkout `directory` is in: its HEAD commit,
    dirty when `git status` shows any change (untracked files included,
    since a new module changes the engine as much as an edited one). None
    when it isn't in a checkout, or git isn't installed.

    Git's own variables (`GIT_DIR`, `GIT_INDEX_FILE`, set when a hook runs
    this) are dropped, so the checkout is found from `directory` alone."""
    environ = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(directory), *args],
            check=True,
            capture_output=True,
            text=True,
            env=environ,
        ).stdout.strip()

    try:
        commit = git("rev-parse", "HEAD")
        changes = git("status", "--porcelain")
    except (OSError, subprocess.CalledProcessError):
        return None
    return Engine(commit, dirty=bool(changes))


def named(engine: Engine | None, missing: str = "not recorded") -> str:
    """`engine` as an error names it: its commit, marked when dirty, or
    `missing` when there is none."""
    if engine is None:
        return missing
    return f"{engine.commit} (dirty)" if engine.dirty else engine.commit
