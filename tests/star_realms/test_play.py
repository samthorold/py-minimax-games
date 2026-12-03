"""The local page to play a bot, driven through Starlette's test client as a
browser drives it (docs/star-realms.md, Harness)."""

import random
import re
from pathlib import Path

from starlette.testclient import TestClient

from minimax_games.games.star_realms import rules
from minimax_games.games.star_realms.action import Copy, EndTurn, PlayCard
from minimax_games.games.star_realms.bots import HeuristicBot, RandomBot
from minimax_games.games.star_realms.card import Faction
from minimax_games.games.star_realms.catalogue import CATALOGUE
from minimax_games.games.star_realms.effect import CopyShip
from minimax_games.games.star_realms.play.game import Game, replay
from minimax_games.games.star_realms.play.labels import details, label
from minimax_games.games.star_realms.play.main import Config, offered_bots, read_config
from minimax_games.games.star_realms.play.web import create_app
from minimax_games.games.star_realms.state import GameState, PlayerState
from minimax_games.games.star_realms.view import observe, sample_world

BOTS = {"random": RandomBot, "heuristic": lambda seed: HeuristicBot()}

PUBLISHED = [*CATALOGUE, *(faction.value for faction in Faction), "Star Realms"]
"""Every card's published name (`cards.toml`'s `name`), the factions' names
and the game's title: none may appear on the page."""


def published_in(text: str) -> list[str]:
    """The published names in `text`, case ignored."""
    return [name for name in PUBLISHED if name.lower() in text.lower()]


OFFERED = re.compile(r'name="index" value="(\d+)"')


def client(
    runs: Path, games: dict[str, Game] | None = None, seed: int = 7
) -> TestClient:
    return TestClient(
        create_app(
            runs=runs,
            bots=BOTS,
            new_seed=lambda: seed,
            games={} if games is None else games,
        )
    )


def offered(page: str) -> list[int]:
    """The indexes into `rules.legal_actions` the page offers to click."""
    return [int(index) for index in OFFERED.findall(page)]


def at(page: str) -> str:
    """The count of decisions the page's actions were offered after."""
    found = re.search(r'name="at" value="(\d+)"', page)
    assert found is not None
    return found.group(1)


def test_the_front_page_starts_a_game_against_any_of_the_bots(tmp_path: Path) -> None:
    page = client(tmp_path).get("/")
    assert page.status_code == 200
    assert 'action="/games"' in page.text
    for name in BOTS:
        assert f'<option value="{name}"' in page.text
    assert 'name="seed"' in page.text
    assert 'name="seat"' in page.text


def test_without_a_seed_a_game_is_dealt_from_a_fresh_one(tmp_path: Path) -> None:
    games: dict[str, Game] = {}
    client(tmp_path, games, seed=123).post(
        "/games", data={"seed": "", "seat": "0", "bot": "random"}
    )
    (played,) = games.values()
    assert played.seed == 123


def test_a_new_game_shows_the_humans_hand_by_neutral_labels(tmp_path: Path) -> None:
    page = client(tmp_path).post(
        "/games", data={"seed": "7", "seat": "0", "bot": "random"}
    )
    assert page.status_code == 200
    hand = rules.auto_play(rules.new_game(7)).players[0].hand
    for card in hand:
        assert label(card) in page.text


def test_the_page_offers_every_legal_action_and_takes_the_one_clicked(
    tmp_path: Path,
) -> None:
    games: dict[str, Game] = {}
    browser = client(tmp_path, games)
    page = browser.post("/games", data={"seed": "7", "seat": "0", "bot": "random"})
    (played,) = games.values()
    before = played.state
    actions = rules.legal_actions(before)
    assert sorted(offered(page.text)) == list(range(len(actions)))
    assert not isinstance(actions[0], EndTurn)

    browser.post(f"{page.url.path}/actions", data={"at": at(page.text), "index": "0"})

    assert played.state == rules.advance(before, actions[0])


def test_a_second_click_on_a_stale_page_changes_nothing(tmp_path: Path) -> None:
    games: dict[str, Game] = {}
    browser = client(tmp_path, games)
    page = browser.post("/games", data={"seed": "7", "seat": "0", "bot": "random"})
    (played,) = games.values()
    form = {"at": at(page.text), "index": "0"}
    browser.post(f"{page.url.path}/actions", data=form)
    after = played.state

    again = browser.post(f"{page.url.path}/actions", data=form)

    assert again.status_code == 200
    assert played.state == after
    assert len(played.decisions) == 1


def bot_turn(page: str) -> list[str]:
    """The lines of the bot's last turn, as the page lists them."""
    found = re.search(r'<ol class="bot-turn">(.*?)</ol>', page, re.DOTALL)
    assert found is not None
    return [line.strip() for line in re.findall(r"<li>(.*?)</li>", found.group(1))]


def test_ending_the_turn_plays_the_bots_whole_turn_and_lists_it(
    tmp_path: Path,
) -> None:
    games: dict[str, Game] = {}
    browser = client(tmp_path, games)
    page = browser.post("/games", data={"seed": "7", "seat": "0", "bot": "random"})
    (played,) = games.values()
    end = rules.legal_actions(played.state).index(EndTurn())

    page = browser.post(
        f"{page.url.path}/actions", data={"at": at(page.text), "index": str(end)}
    )

    assert played.state.current == 0
    assert played.state.turn == 3
    assert bot_turn(page.text)[-1] == "The bot ends the turn"
    assert offered(page.text)


def play_through(browser: TestClient, games: dict[str, Game], seat: int) -> list[str]:
    """Play a whole game in `seat` against the heuristic, always clicking the
    first action offered, checking each page offers exactly the legal
    actions. Every page shown, in order."""
    page = browser.post(
        "/games", data={"seed": "11", "seat": str(seat), "bot": "heuristic"}
    )
    (played,) = games.values()
    pages = [page.text]
    for _ in range(5000):
        assert page.status_code == 200
        legal = rules.legal_actions(played.state)
        if rules.winner(played.state) is not None:
            assert offered(page.text) == []
            return pages
        assert played.state.current == seat
        assert sorted(offered(page.text)) == list(range(len(legal)))
        page = browser.post(
            f"/games/{page.url.path.split('/')[-1]}/actions",
            data={"at": at(page.text), "index": str(offered(page.text)[0])},
        )
        pages.append(page.text)
    raise AssertionError("no winner after 5000 decisions")


def test_a_whole_game_is_played_to_a_winner_through_the_page(
    tmp_path: Path,
) -> None:
    for seat in (0, 1):
        games: dict[str, Game] = {}
        pages = play_through(client(tmp_path, games), games, seat)
        (played,) = games.values()
        winner = rules.winner(played.state)
        assert winner is not None
        expected = "You win" if winner == seat else "The bot wins"
        assert expected in pages[-1]


def section(page: str, name: str) -> str:
    """The markup of the page's section of class `name`."""
    found = re.search(rf'<section class="{name}">(.*?)</section>', page, re.DOTALL)
    assert found is not None, name
    return found.group(1)


def test_the_board_shows_what_the_person_can_see(tmp_path: Path) -> None:
    games: dict[str, Game] = {}
    browser = client(tmp_path, games)
    page = browser.post("/games", data={"seed": "5", "seat": "0", "bot": "heuristic"})
    (played,) = games.values()
    while played.state.turn < 12:
        page = browser.post(
            f"{page.url.path}/actions",
            data={"at": at(page.text), "index": str(offered(page.text)[0])},
        )
    view = observe(played.state, 0)
    you, bot = view.players
    text = page.text
    for player, name in ((you, "you"), (bot, "opponent")):
        side = section(text, name)
        assert f"Authority {player.authority}" in side
        assert f"Deck {player.deck_size}" in side
        assert f"Discard {len(player.discard)}" in side
        for card in player.bases:
            assert label(card) in side
    assert f"Hand {bot.hand_size}" in section(text, "opponent")
    for card in bot.discard:
        assert label(card) in section(text, "opponent")
    for card in you.hand + you.in_play:
        assert label(card) in section(text, "you")
    assert f"Trade {view.trade}" in section(text, "you")
    assert f"Combat {view.combat}" in section(text, "you")
    row = section(text, "market")
    for card in view.trade_row:
        assert label(card) in row
    assert f"Reserve {view.explorers}" in row


def test_the_page_shows_nothing_hidden_from_the_person(tmp_path: Path) -> None:
    """Swapping in any world the person's view can't tell apart (the bot's
    hand, both decks' order, the Trade Deck's order, drawn again) leaves
    the page as it was."""
    games: dict[str, Game] = {}
    browser = client(tmp_path, games)
    page = browser.post("/games", data={"seed": "5", "seat": "1", "bot": "heuristic"})
    (played,) = games.values()
    while played.state.turn < 8:
        page = browser.post(
            f"{page.url.path}/actions",
            data={"at": at(page.text), "index": str(offered(page.text)[0])},
        )
    shown = browser.get(page.url.path).text
    real = played.state
    worlds = [sample_world(observe(real, 1), random.Random(seed)) for seed in range(5)]
    assert any(world.players[0].hand != real.players[0].hand for world in worlds)
    assert any(world.players[0].deck != real.players[0].deck for world in worlds)
    assert any(world.trade_deck != real.trade_deck for world in worlds)
    for world in worlds:
        played.state = world
        assert browser.get(page.url.path).text == shown


def test_no_page_of_a_whole_game_holds_a_published_name(tmp_path: Path) -> None:
    for seat in (0, 1):
        games: dict[str, Game] = {}
        browser = client(tmp_path, games)
        pages = [browser.get("/").text, *play_through(browser, games, seat)]
        for page in pages:
            assert published_in(page) == []


def test_the_saved_game_replays_to_the_same_end_through_the_engine(
    tmp_path: Path,
) -> None:
    games: dict[str, Game] = {}
    play_through(client(tmp_path, games), games, seat=1)
    (played,) = games.values()
    (saved,) = tmp_path.glob("*.jsonl")

    replayed = replay(saved)

    assert replayed.seed == 11
    assert replayed.bot == "heuristic"
    assert replayed.seat == 1
    assert replayed.state == played.state
    assert rules.winner(replayed.state) == rules.winner(played.state)


def test_an_abandoned_game_is_saved_as_far_as_it_went(tmp_path: Path) -> None:
    games: dict[str, Game] = {}
    browser = client(tmp_path, games)
    page = browser.post("/games", data={"seed": "7", "seat": "0", "bot": "random"})
    browser.post(f"{page.url.path}/actions", data={"at": at(page.text), "index": "0"})
    (played,) = games.values()
    (saved,) = tmp_path.glob("*.jsonl")

    assert replay(saved).state == played.state


def test_the_config_comes_from_the_environment_with_local_defaults() -> None:
    assert read_config({}) == Config(
        host="127.0.0.1", port=8000, runs=Path("runs/play")
    )
    assert read_config(
        {"PLAY_HOST": "0.0.0.0", "PLAY_PORT": "9001", "PLAY_RUNS": "elsewhere"}
    ) == Config(host="0.0.0.0", port=9001, runs=Path("elsewhere"))


def test_the_bots_offered_are_the_champion_first_then_every_fair_bot() -> None:
    names = list(offered_bots())
    assert names[0] == "planner:pf01"
    assert "cheat" not in names
    assert {"random", "heuristic", "planner", "ismcts"} <= set(names)


def test_the_champion_plays_its_turn_on_the_page(tmp_path: Path) -> None:
    games: dict[str, Game] = {}
    app = create_app(
        runs=tmp_path, bots=offered_bots(), new_seed=lambda: 3, games=games
    )
    page = TestClient(app).post(
        "/games", data={"seed": "3", "seat": "1", "bot": "planner:pf01"}
    )
    assert bot_turn(page.text)[-1] == "The bot ends the turn"
    assert offered(page.text)


def test_in_the_second_seat_the_bot_has_played_its_first_turn(
    tmp_path: Path,
) -> None:
    games: dict[str, Game] = {}
    page = client(tmp_path, games).post(
        "/games", data={"seed": "7", "seat": "1", "bot": "random"}
    )
    (played,) = games.values()
    assert played.state.current == 1
    assert bot_turn(page.text)[-1] == "The bot ends the turn"
    assert offered(page.text)


# What the page shows of a card instead of its name.


def test_every_distinct_card_has_its_own_label() -> None:
    labels = [label(card) for card in CATALOGUE.values()]
    assert len(set(labels)) == len(labels)


def test_no_label_or_card_text_holds_a_published_name() -> None:
    for card in CATALOGUE.values():
        assert published_in(label(card)) == [], card.name
        assert published_in(details(card)) == [], card.name


def test_published_in_finds_names_whatever_their_case() -> None:
    assert set(published_in("a RAM and a viper")) == {"Ram", "Viper"}


def test_a_copying_card_in_play_is_labelled_as_itself_copying_the_other() -> None:
    needle = next(c for c in CATALOGUE.values() if CopyShip() in c.primary)
    ram = CATALOGUE["Ram"]
    deck = (CATALOGUE["Scout"],) * 5
    state = GameState(
        players=(
            PlayerState(50, deck, hand=(needle,), in_play=(ram,)),
            PlayerState(50, deck),
        ),
        rng_seed=0,
    )
    state = rules.advance(state, PlayCard(needle))
    state = rules.advance(state, Copy(ram))
    (copy,) = (c for c in state.players[0].in_play if c not in (needle, ram))

    assert label(copy) == f"{label(needle)}, copying [{label(ram)}]"


def test_a_card_with_nothing_on_play_is_labelled_by_its_scrap() -> None:
    (card,) = (c for c in CATALOGUE.values() if not c.primary)
    assert label(card) == "slate outpost 3: scrap for 5 combat"
