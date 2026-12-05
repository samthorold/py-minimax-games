"""The local page to play a bot, driven through Starlette's test client as a
browser drives it (docs/star-realms.md, Harness)."""

import json
import random
import re
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from minimax_games.games.star_realms import rules
from minimax_games.games.star_realms.action import Copy, EndTurn, PlayCard
from minimax_games.games.star_realms.bots import HeuristicBot, RandomBot
from minimax_games.games.star_realms.catalogue import CATALOGUE
from minimax_games.games.star_realms.effect import (
    Choice,
    Combat,
    CopyShip,
    DrawPerFactionCard,
)
from minimax_games.games.star_realms.play.engine import Engine
from minimax_games.games.star_realms.play.game import Game, ReplayError, replay
from minimax_games.games.star_realms.play.labels import colour, details, name
from minimax_games.games.star_realms.play.main import Config, offered_bots, read_config
from minimax_games.games.star_realms.play.web import create_app
from minimax_games.games.star_realms.state import GameState, PlayerState
from minimax_games.games.star_realms.view import observe, sample_world

BOTS = {"random": RandomBot, "heuristic": lambda seed: HeuristicBot()}


OFFERED = re.compile(r'name="index" value="(\d+)"')


ENGINE = Engine(commit="0123abc", dirty=False)
"""The engine the test app says it runs on."""


def client(
    runs: Path,
    games: dict[str, Game] | None = None,
    seed: int = 7,
    engine: Engine | None = ENGINE,
) -> TestClient:
    return TestClient(
        create_app(
            runs=runs,
            bots=BOTS,
            new_seed=lambda: seed,
            games={} if games is None else games,
            engine=engine,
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
    for bot in BOTS:
        assert f'<option value="{bot}"' in page.text
    assert 'name="seed"' in page.text
    assert 'name="seat"' in page.text


def test_without_a_seed_a_game_is_dealt_from_a_fresh_one(tmp_path: Path) -> None:
    games: dict[str, Game] = {}
    client(tmp_path, games, seed=123).post(
        "/games", data={"seed": "", "seat": "0", "bot": "random"}
    )
    (played,) = games.values()
    assert played.seed == 123


def test_a_new_game_shows_the_humans_cards_by_engine_name(tmp_path: Path) -> None:
    games: dict[str, Game] = {}
    page = client(tmp_path, games).post(
        "/games", data={"seed": "7", "seat": "0", "bot": "random"}
    )
    assert page.status_code == 200
    (played,) = games.values()
    mine = played.state.players[0]
    assert mine.hand + mine.in_play
    for card in mine.hand + mine.in_play:
        assert f'<div class="name">{card.name}</div>' in page.text


def test_the_persons_turn_starts_with_nothing_played_for_them(
    tmp_path: Path,
) -> None:
    for seat in (0, 1):
        games: dict[str, Game] = {}
        page = client(tmp_path, games).post(
            "/games", data={"seed": "7", "seat": str(seat), "bot": "random"}
        )
        (played,) = games.values()
        mine = played.state.players[seat]
        assert played.state.current == seat
        assert mine.hand
        assert mine.in_play == ()
        actions = rules.legal_actions(played.state)
        assert any(rules.automatic(played.state, action) for action in actions)
        for card in mine.hand:
            assert PlayCard(card) in actions
            assert "Play" in tile(section(page.text, "you"), name(card))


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

    assert played.state == rules.apply(before, actions[0])


def test_play_all_plays_what_automatic_play_would_and_leaves_the_rest(
    tmp_path: Path,
) -> None:
    games: dict[str, Game] = {}
    browser = client(tmp_path, games)
    page = browser.post("/games", data={"seed": "5", "seat": "1", "bot": "heuristic"})
    (played,) = games.values()
    scout, post = CATALOGUE["Scout"], CATALOGUE["Trading Post"]
    person = played.state.players[1].replace(hand=(scout, post, scout))
    played.state = played.state.replace(players=(played.state.players[0], person))
    page = browser.get(page.url.path)
    assert f'action="{page.url.path}/play-all"' in page.text
    before, decided = played.state, len(played.decisions)
    automatic = []
    expected = rules.auto_play(before, lambda state, action: automatic.append(action))
    assert automatic

    page = browser.post(f"{page.url.path}/play-all", data={"at": at(page.text)})

    assert played.state == expected
    assert len(played.decisions) == decided + len(automatic)
    assert played.state.players[1].hand == (post,)
    assert PlayCard(post) in rules.legal_actions(played.state)
    assert sorted(offered(page.text)) == list(
        range(len(rules.legal_actions(played.state)))
    )
    assert "/play-all" not in page.text


def test_play_all_on_a_stale_page_changes_nothing(tmp_path: Path) -> None:
    games: dict[str, Game] = {}
    browser = client(tmp_path, games)
    page = browser.post("/games", data={"seed": "7", "seat": "0", "bot": "random"})
    (played,) = games.values()
    form = {"at": at(page.text)}
    browser.post(f"{page.url.path}/play-all", data=form)
    after, decided = played.state, len(played.decisions)
    assert decided

    browser.post(f"{page.url.path}/play-all", data=form)

    assert played.state == after
    assert len(played.decisions) == decided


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
    assert any(line.endswith("(automatic)") for line in bot_turn(page.text))
    assert played.state.players[0].in_play == ()
    assert offered(page.text)


def test_the_bots_turn_names_its_cards_by_engine_name(tmp_path: Path) -> None:
    page = client(tmp_path).post(
        "/games", data={"seed": "7", "seat": "1", "bot": "random"}
    )
    named = [
        card for line in bot_turn(page.text) for card in re.findall(r"\[(.*?)\]", line)
    ]
    assert named
    assert set(named) <= set(CATALOGUE)
    assert "The bot buys [Trade Pod]" in bot_turn(page.text)


def play_through(
    browser: TestClient, games: dict[str, Game], seat: int, play_all: bool = False
) -> list[str]:
    """Play a whole game in `seat` against the heuristic, always clicking the
    first action offered (Play all first, when `play_all` and the page
    offers it), checking each page offers exactly the legal actions. Every
    page shown, in order."""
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
        if play_all and "/play-all" in page.text:
            page = browser.post(f"{page.url.path}/play-all", data={"at": at(page.text)})
        else:
            page = browser.post(
                f"{page.url.path}/actions",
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
    for player, whose in ((you, "you"), (bot, "opponent")):
        side = section(text, whose)
        assert f"Authority {player.authority}" in side
        assert f"Deck {player.deck_size}" in side
        assert f"Discard {len(player.discard)}" in side
        for card in player.bases:
            assert name(card) in side
    assert f"Hand {bot.hand_size}" in section(text, "opponent")
    for card in bot.discard:
        assert name(card) in section(text, "opponent")
    for card in you.hand + you.in_play:
        assert name(card) in section(text, "you")
    assert f"Trade {view.trade}" in section(text, "you")
    assert f"Combat {view.combat}" in section(text, "you")
    row = section(text, "market")
    for card in view.trade_row:
        assert name(card) in row
    assert f"Reserve {view.explorers}" in row


def tile(page: str, name: str) -> str:
    """The markup of the first tile named `name` on `page`, blanks between
    tags removed."""
    page = re.sub(r">\s+<", "><", page)
    start = page.index(f'<div class="name">{name}</div>')
    end = page.find('<div class="name">', start + 1)
    return page[start : end if end >= 0 else None]


def test_a_tile_shows_cost_kind_defence_and_each_ability_in_its_band(
    tmp_path: Path,
) -> None:
    games: dict[str, Game] = {}
    browser = client(tmp_path, games)
    page = browser.post("/games", data={"seed": "7", "seat": "0", "bot": "random"})
    (played,) = games.values()
    frigate, station = CATALOGUE["Imperial Frigate"], CATALOGUE["Battle Station"]
    played.state = played.state.replace(trade_row=(frigate, station))

    text = section(browser.get(page.url.path).text, "market")

    ship = tile(text, "Imperial Frigate")
    assert '<span class="cost" title="cost 3">3</span>' in ship
    assert '<div class="kind">Star Empire ship</div>' in ship
    assert "defence" not in ship.split('<div class="details">')[0]
    assert (
        '<div class="band play"><span class="tag">Play</span>'
        '<span class="chip combat" title="4 combat">4</span>'
        '<span class="words">opponent discards 1</span></div>'
    ) in ship
    assert (
        '<div class="band ally"><span class="tag">Ally</span>'
        '<span class="chip combat" title="2 combat">2</span></div>'
    ) in ship
    assert (
        '<div class="band scrap"><span class="tag">Scrap</span>'
        '<span class="chip draw" title="draw 1">1</span></div>'
    ) in ship
    assert f'<div class="details">{details(frigate)}</div>' in ship

    base = tile(text, "Battle Station")
    assert '<div class="kind">Machine Cult outpost</div>' in base
    assert '<span class="defence" title="defence 5">5</span>' in base
    assert 'class="band play"' not in base
    assert 'class="band ally"' not in base
    assert '<span class="chip combat" title="5 combat">5</span>' in base


def test_every_tile_carries_its_popup_and_the_page_loads_what_places_it(
    tmp_path: Path,
) -> None:
    """A popup is placed in the window by the page's script, out of reach of
    any zone's overflow, so a Trade Row tile's text shows in full (#255)."""
    games: dict[str, Game] = {}
    browser = client(tmp_path, games)
    page = browser.post("/games", data={"seed": "7", "seat": "0", "bot": "random"})

    tiles = page.text.count('<div class="tile ')
    assert tiles > 0
    assert page.text.count('<div class="details">') == tiles
    assert '<script src="/static/popup.js"></script>' in page.text
    script = browser.get("/static/popup.js")
    assert script.status_code == 200
    assert ".details" in script.text


def test_a_choice_shows_its_options_either_side_of_an_or(tmp_path: Path) -> None:
    games: dict[str, Game] = {}
    browser = client(tmp_path, games)
    page = browser.post("/games", data={"seed": "7", "seat": "0", "bot": "random"})
    (played,) = games.values()
    played.state = played.state.replace(trade_row=(CATALOGUE["Blob World"],))

    planet = tile(section(browser.get(page.url.path).text, "market"), "Blob World")

    assert (
        '<span class="chip combat" title="5 combat">5</span>'
        '<span class="or">or</span>'
        '<span class="words">draw 1 per Blob card played</span>'
    ) in planet


def test_the_page_shows_nothing_hidden_from_the_person(tmp_path: Path) -> None:
    """Swapping in any world the person's view can't tell apart (the bot's
    hand, both decks' order, the Trade Deck's order, drawn again) leaves
    the page as it was.

    The person's hand keeps the order they drew it in: the view forgets it
    (a multiset), but it isn't hidden from them, and it orders the legal
    actions the buttons name by index."""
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
        bot, person = world.players
        person = person.replace(hand=real.players[1].hand)
        played.state = world.replace(players=(bot, person))
        assert browser.get(page.url.path).text == shown


@pytest.mark.parametrize(("seat", "play_all"), [(0, False), (1, False), (0, True)])
def test_the_saved_game_replays_to_the_same_end_through_the_engine(
    tmp_path: Path, seat: int, play_all: bool
) -> None:
    games: dict[str, Game] = {}
    play_through(client(tmp_path, games), games, seat=seat, play_all=play_all)
    (played,) = games.values()
    (saved,) = tmp_path.glob("*.jsonl")

    replayed = replay(saved, current=ENGINE)

    assert json.loads(saved.read_text().splitlines()[0])["manual"] is True
    assert replayed.seed == 11
    assert replayed.bot == "heuristic"
    assert replayed.seat == seat
    assert replayed.state == played.state
    assert rules.winner(replayed.state) == rules.winner(played.state)


@pytest.mark.parametrize(
    ("engine", "recorded"),
    [
        (Engine("0123abc", dirty=False), {"commit": "0123abc", "dirty": False}),
        (Engine("4567def", dirty=True), {"commit": "4567def", "dirty": True}),
        (None, None),
    ],
)
def test_a_saved_game_records_the_engine_it_was_played_on(
    tmp_path: Path, engine: Engine | None, recorded: dict[str, object] | None
) -> None:
    client(tmp_path, engine=engine).post(
        "/games", data={"seed": "7", "seat": "0", "bot": "random"}
    )
    (saved,) = tmp_path.glob("*.jsonl")

    assert json.loads(saved.read_text().splitlines()[0])["engine"] == recorded


@pytest.mark.parametrize(
    ("recorded", "named"),
    [
        ({"engine": {"commit": "0123abc", "dirty": False}}, "0123abc"),
        ({"engine": {"commit": "0123abc", "dirty": True}}, "0123abc (dirty)"),
        ({"engine": None}, "not recorded"),
        ({}, "not recorded"),
    ],
)
@pytest.mark.parametrize("index", [999, -1])
def test_a_decision_no_longer_legal_names_the_file_line_and_both_engines(
    tmp_path: Path, recorded: dict[str, object], named: str, index: int
) -> None:
    header = {"seed": 11, "bot": "random", "seat": 0, "manual": True, **recorded}
    saved = tmp_path / "seed-11-old.jsonl"
    saved.write_text(
        "\n".join(json.dumps(line) for line in [header, {"index": 0}, {"index": index}])
        + "\n"
    )

    with pytest.raises(ReplayError) as failed:
        replay(saved, current=Engine("4567def", dirty=False))

    message = str(failed.value)
    assert str(saved) in message
    assert "line 3" in message
    assert f"played on {named}" in message
    assert "this engine is 4567def" in message


def test_a_game_saved_before_manual_play_still_replays(tmp_path: Path) -> None:
    """A header without `manual`: automatic play on both seats, as every
    decision went through `rules.advance`."""
    chooser = random.Random(3)
    state = rules.auto_play(rules.new_game(11))
    lines = [json.dumps({"seed": 11, "bot": "random", "seat": 0})]
    for _ in range(300):
        actions = rules.legal_actions(state)
        if not actions:
            break
        index = chooser.randrange(len(actions))
        lines.append(json.dumps({"index": index}))
        state = rules.advance(state, actions[index])
    assert state.turn > 3
    saved = tmp_path / "old.jsonl"
    saved.write_text("\n".join(lines) + "\n")

    assert replay(saved, current=ENGINE).state == state


def test_an_abandoned_game_is_saved_as_far_as_it_went(tmp_path: Path) -> None:
    games: dict[str, Game] = {}
    browser = client(tmp_path, games)
    page = browser.post("/games", data={"seed": "7", "seat": "0", "bot": "random"})
    browser.post(f"{page.url.path}/actions", data={"at": at(page.text), "index": "0"})
    (played,) = games.values()
    (saved,) = tmp_path.glob("*.jsonl")

    assert replay(saved, current=ENGINE).state == played.state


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
    assert {"random", "heuristic", "investor", "planner", "ismcts"} <= set(names)


def test_the_champion_plays_its_turn_on_the_page(tmp_path: Path) -> None:
    games: dict[str, Game] = {}
    app = create_app(
        runs=tmp_path,
        bots=offered_bots(),
        new_seed=lambda: 3,
        games=games,
        engine=ENGINE,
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


# What the page shows of a card: its engine name, faction and colour.


def test_each_faction_is_named_as_the_engine_names_it_in_its_colour() -> None:
    expected = {
        "Blob Fighter": ("Blob", "green"),
        "Cutter": ("Trade Federation", "blue"),
        "Corvette": ("Star Empire", "yellow"),
        "Junkyard": ("Machine Cult", "red"),
    }
    for engine, (faction, hue) in expected.items():
        card = CATALOGUE[engine]
        assert colour(card) == hue
        assert details(card).startswith(f"cost {card.cost}, {faction} ")
    assert colour(CATALOGUE["Scout"]) == "plain"
    assert details(CATALOGUE["Scout"]).startswith("cost 0, ship.")


def test_an_ability_that_counts_a_faction_names_it() -> None:
    card = CATALOGUE["Blob World"]
    assert Choice(((Combat(5),), (DrawPerFactionCard(),))) in card.primary
    assert "draw 1 per Blob card played" in details(card)


def test_a_copying_card_in_play_is_named_as_itself_copying_the_other() -> None:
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

    assert name(copy) == "Stealth Needle, copying Ram"
