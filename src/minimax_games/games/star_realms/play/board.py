"""The board the play page renders: a view model built from the person's
view of the game (`view.observe`) and their legal actions, never from the
state, so the page can't show what the person can't see.

Each legal action becomes a button on the card it belongs to (a card in
hand, in play, in the Trade Row, among the opponent's bases or in the
discard pile), so a turn reads card by card; the engine's choices (an "or",
a scrap, a target) are separate legal actions already, so each is its own
button. Actions that belong to no one card (attacking the opponent, ending
the turn, the multi-card choices) are buttons of the turn.
"""

from collections import Counter
from dataclasses import dataclass
from typing import assert_never

from minimax_games.games.star_realms.action import (
    Acquire,
    AcquireFreeShip,
    AcquireOnTop,
    Action,
    AttackBase,
    AttackPlayer,
    Choose,
    Copy,
    DestroyTarget,
    Discard,
    EndTurn,
    PlayCard,
    Recycle,
    Scrap,
    ScrapAndDraw,
    ScrapDiscardCard,
    ScrapHandCard,
    ScrapTradeRowCard,
    UseAlly,
    UseBase,
)
from minimax_games.games.star_realms.card import Card
from minimax_games.games.star_realms.catalogue import EXPLORER
from minimax_games.games.star_realms.play.labels import (
    Chip,
    chips,
    colour,
    details,
    kind,
    name,
    shorts,
)
from minimax_games.games.star_realms.view import PlayerView, View


@dataclass(frozen=True, slots=True)
class Button:
    """One legal action to click: `index` into `rules.legal_actions`."""

    index: int
    text: str


@dataclass(frozen=True, slots=True)
class Tile:
    """A distinct card in a pile, `count` copies of it, with the buttons of
    the actions that belong to it: its page name, faction colour, cost,
    kind (faction and type), defence (bases), its play, ally and scrap
    abilities as chips, and its full text (`details`)."""

    name: str
    colour: str
    cost: int
    kind: str
    defence: int | None
    play: tuple[Chip, ...]
    ally: tuple[Chip, ...]
    scrap: tuple[Chip, ...]
    details: str
    count: int
    buttons: tuple[Button, ...]


@dataclass(frozen=True, slots=True)
class Side:
    """One player's side of the board. `hand` holds the person's own hand,
    empty for the opponent's, whose hand is only `hand_size`."""

    authority: int
    hand_size: int
    deck_size: int
    discard_size: int
    hand: tuple[Tile, ...]
    in_play: tuple[Tile, ...]
    bases: tuple[Tile, ...]
    discard: tuple[Tile, ...]


@dataclass(frozen=True, slots=True)
class Board:
    you: Side
    opponent: Side
    row: tuple[Tile, ...]
    reserve: int
    reserve_tile: Tile
    trade: int
    combat: int
    your_turn: bool
    turn_buttons: tuple[Button, ...]


type Place = tuple[str, Card]
"""Where a button goes: a pile's name and a card in it."""


def _cards(cards: tuple[Card, ...]) -> str:
    return "; ".join(f"[{name(card)}]" for card in cards)


def _button(action: Action, view: View) -> tuple[Place | None, str]:
    """Where `action`'s button goes (None for the turn's own buttons) and
    its text."""
    mine = view.players[view.observer]
    match action:
        case PlayCard(card):
            return ("hand", card), "Play"
        case Discard(card):
            return ("hand", card), "Discard"
        case ScrapHandCard(card):
            return ("hand", card), "Scrap from hand"
        case UseAlly(card):
            return _in_play(card, mine), f"Ally: {shorts(card.ally, card)}"
        case UseBase(card):
            return _in_play(card, mine), f"Use: {shorts(card.primary, card)}"
        case Scrap(card):
            return _in_play(card, mine), f"Scrap for {shorts(card.scrap, card)}"
        case Choose(card, option):
            return _in_play(card, mine), f"Choose {shorts(option, card)}"
        case Copy(card):
            return _in_play(card, mine), "Copy this"
        case Acquire(card):
            return _market(card), f"Buy for {card.cost}"
        case AcquireOnTop(card):
            return _market(card), f"Buy for {card.cost} onto your deck"
        case AcquireFreeShip(card):
            return _market(card), "Take free onto your deck"
        case ScrapTradeRowCard(card):
            return ("row", card), "Scrap from the row"
        case AttackBase(card):
            return ("their bases", card), f"Attack for {card.defense}"
        case DestroyTarget(card):
            return ("their bases", card), "Destroy"
        case ScrapDiscardCard(card):
            return ("discard", card), "Scrap from discard"
        case AttackPlayer():
            return None, f"Attack the bot for {view.combat}"
        case Recycle(cards):
            return None, f"Discard {_cards(cards)}, draw {len(cards)}"
        case ScrapAndDraw(hand, discard):
            n = len(hand) + len(discard)
            if not n:
                return None, "Scrap nothing"
            parts = [f"{_cards(hand)} from hand"] if hand else []
            parts += [f"{_cards(discard)} from discard"] if discard else []
            return None, f"Scrap {' and '.join(parts)}, draw {n}"
        case EndTurn():
            return None, "End turn"
        case _:
            assert_never(action)


def _in_play(card: Card, mine: PlayerView) -> Place:
    return ("bases" if card in mine.bases else "in play", card)


def _market(card: Card) -> Place:
    return ("reserve" if card == EXPLORER else "row", card)


def _tiles(
    pile: str, cards: tuple[Card, ...], buttons: dict[Place, list[Button]]
) -> tuple[Tile, ...]:
    """`cards` as tiles, one per distinct card in their order, with the
    buttons placed on them."""
    return tuple(
        Tile(
            name=name(card),
            colour=colour(card),
            cost=card.cost,
            kind=kind(card),
            defence=card.defense,
            play=chips(card.primary, card),
            ally=chips(card.ally, card),
            scrap=chips(card.scrap, card),
            details=details(card),
            count=count,
            buttons=tuple(buttons.get((pile, card), ())),
        )
        for card, count in Counter(cards).items()
    )


def board(view: View, actions: tuple[Action, ...]) -> Board:
    """The board for `view`'s observer, with `actions` (the legal actions,
    empty when it isn't the observer's turn) as buttons."""
    buttons: dict[Place, list[Button]] = {}
    turn: list[Button] = []
    for index, action in enumerate(actions):
        place, text = _button(action, view)
        if place is None:
            turn.append(Button(index, text))
        else:
            buttons.setdefault(place, []).append(Button(index, text))
    mine, theirs = view.players[view.observer], view.players[1 - view.observer]
    you = Side(
        authority=mine.authority,
        hand_size=mine.hand_size,
        deck_size=mine.deck_size,
        discard_size=len(mine.discard),
        hand=_tiles("hand", mine.hand, buttons),
        in_play=_tiles("in play", mine.in_play, buttons),
        bases=_tiles("bases", mine.bases, buttons),
        discard=_tiles("discard", mine.discard, buttons),
    )
    opponent = Side(
        authority=theirs.authority,
        hand_size=theirs.hand_size,
        deck_size=theirs.deck_size,
        discard_size=len(theirs.discard),
        hand=(),
        in_play=_tiles("their ships", theirs.in_play, buttons),
        bases=_tiles("their bases", theirs.bases, buttons),
        discard=_tiles("their discard", theirs.discard, buttons),
    )
    (reserve_tile,) = _tiles("reserve", (EXPLORER,), buttons)
    return Board(
        you=you,
        opponent=opponent,
        row=_tiles("row", view.trade_row, buttons),
        reserve=view.explorers,
        reserve_tile=reserve_tile,
        trade=view.trade,
        combat=view.combat,
        your_turn=view.current == view.observer,
        turn_buttons=tuple(turn),
    )
