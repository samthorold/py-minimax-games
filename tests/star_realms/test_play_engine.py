"""The engine a saved game records: the commit of the checkout the play page
runs from (docs/star-realms.md, Playing a bot)."""

import os
import subprocess
from pathlib import Path

from minimax_games.games.star_realms.play.engine import Engine, current


def git(checkout: Path, *args: str) -> str:
    return subprocess.run(
        [
            "git",
            "-C",
            str(checkout),
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@t",
            *args,
        ],
        check=True,
        capture_output=True,
        text=True,
        # Not the repo a hook running these tests was called from.
        env={k: v for k, v in os.environ.items() if not k.startswith("GIT_")},
    ).stdout.strip()


def test_outside_a_git_checkout_the_engine_is_not_known(tmp_path: Path) -> None:
    assert current(tmp_path) is None


def test_the_engine_is_the_checkouts_commit_and_whether_it_has_changes(
    tmp_path: Path,
) -> None:
    git(tmp_path, "init", "-q")
    rules = tmp_path / "rules.py"
    rules.write_text("A = 1\n")
    git(tmp_path, "add", "rules.py")
    git(tmp_path, "commit", "-q", "-m", "rules")
    commit = git(tmp_path, "rev-parse", "HEAD")
    inside = tmp_path / "package"
    inside.mkdir()

    assert current(inside) == Engine(commit, dirty=False)

    rules.write_text("A = 2\n")

    assert current(inside) == Engine(commit, dirty=True)
