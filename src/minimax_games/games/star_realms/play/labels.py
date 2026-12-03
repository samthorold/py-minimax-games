"""What the play page shows of a card: what it does, never its published name.

The engine's cards carry the published game's names (`Card.name`), which
the page never shows (docs/star-realms.md, Harness). Instead each card gets
a colour for its faction and a short label of our own, made from its cost,
its kind and what it does.
"""

from typing import assert_never

from minimax_games.games.star_realms import rules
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
from minimax_games.games.star_realms.card import Card, CardType, Faction
from minimax_games.games.star_realms.catalogue import CATALOGUE
from minimax_games.games.star_realms.effect import (
    AcquireShipFreeOnTop,
    AllyForAllFactions,
    Authority,
    Choice,
    Combat,
    CopyShip,
    DestroyBase,
    DiscardThenDraw,
    Draw,
    DrawIfBases,
    DrawPerFactionCard,
    Effect,
    NextShipOnTop,
    OpponentDiscards,
    ScrapFromHand,
    ScrapHandOrDiscard,
    ScrapThenDraw,
    ScrapTradeRow,
    ShipsGainCombat,
    Trade,
)
from minimax_games.games.star_realms.state import GameState

COLOURS: dict[Faction | None, str] = {
    Faction.BLOB: "orange",
    Faction.TRADE_FEDERATION: "teal",
    Faction.STAR_EMPIRE: "violet",
    Faction.MACHINE_CULT: "slate",
    None: "plain",
}
"""Each faction's colour on the page, our own choice; unaligned cards are
"plain"."""


def colour(card: Card) -> str:
    """The colour the page shows for `card`'s faction."""
    return COLOURS[card.faction]


def short(effect: Effect, card: Card) -> str:
    """`effect`, one of `card`'s, in a few plain words, e.g. "3 trade"."""
    match effect:
        case Trade(amount):
            return f"{amount} trade"
        case Combat(amount):
            return f"{amount} combat"
        case Authority(amount):
            return f"{amount} authority"
        case Draw(cards):
            return f"draw {cards}"
        case OpponentDiscards(cards):
            return f"opponent discards {cards}"
        case DestroyBase():
            return "destroy a base"
        case ScrapHandOrDiscard(cards):
            return f"scrap {cards} from hand or discard"
        case ScrapTradeRow(cards):
            return f"scrap {cards} from the row"
        case NextShipOnTop():
            return "next ship bought on top of deck"
        case Choice(options):
            return " or ".join(shorts(option, card) for option in options)
        case AcquireShipFreeOnTop():
            return "a free ship from the row on top of deck"
        case DrawIfBases(bases, cards):
            return f"draw {cards} with {bases} bases"
        case DrawPerFactionCard():
            return f"draw 1 per {colour(card)} card played"
        case DiscardThenDraw(cards):
            return f"discard up to {cards}, draw as many"
        case ScrapThenDraw(cards):
            return f"scrap up to {cards} from hand or discard, draw as many"
        case ScrapFromHand():
            return "scrap a card from hand"
        case CopyShip():
            return "copy another ship played"
        case ShipsGainCombat(amount):
            return f"ships played gain {amount} combat"
        case AllyForAllFactions():
            return "an ally of every colour"
        case _:
            assert_never(effect)


def shorts(effects: tuple[Effect, ...], card: Card) -> str:
    """`effects`, `card`'s, joined: "4 authority, 2 trade"."""
    return ", ".join(short(effect, card) for effect in effects)


def _kind(card: Card) -> str:
    return "" if card.type is CardType.SHIP else f" {card.type.value}"


def label(card: Card) -> str:
    """`card`'s label on the page, e.g. "teal 2: 4 authority, 2 trade": its
    colour, its kind (bases and outposts), its cost and what it does when
    played, or, for a card that does nothing when played, its scrap
    ability. A copy a card has made of another in play (`rules.original`)
    is labelled as the card copying the other."""
    if card.name not in CATALOGUE:
        copier = rules.original(card)
        copied = card.name.removeprefix(f"{copier.name} (").removesuffix(")")
        return f"{label(copier)}, copying [{label(CATALOGUE[copied])}]"
    does = (
        shorts(card.primary, card)
        if card.primary
        else f"scrap for {shorts(card.scrap, card)}"
    )
    return f"{colour(card)}{_kind(card)} {card.cost}: {does}"


def details(card: Card) -> str:
    """Everything `card` is and does, in plain words, e.g. "cost 3, violet
    outpost, defence 4. Play: 2 combat. Ally: 2 combat. Scrap: 4 trade"."""
    kind = card.type.value
    if card.defense is not None:
        kind += f", defence {card.defense}"
    parts = [f"cost {card.cost}, {colour(card)} {kind}"]
    for name, effects in (
        ("Play", card.primary),
        ("Ally", card.ally),
        ("Scrap", card.scrap),
    ):
        if effects:
            parts.append(f"{name}: {shorts(effects, card)}")
    return ". ".join(parts)


def _cards(cards: tuple[Card, ...]) -> str:
    return "; ".join(f"[{label(card)}]" for card in cards)


def describe(action: Action, state: GameState, who: str = "The bot") -> str:
    """`action`, taken by `who` in `state` (before it), in plain words and
    labels, with nothing the other player can't see: a card drawn or a
    Trade Row refill is not named."""
    match action:
        case PlayCard(card):
            return f"{who} plays [{label(card)}]"
        case UseAlly(card):
            ally = shorts(card.ally, card)
            return f"{who} uses [{label(card)}]'s ally ability: {ally}"
        case UseBase(card):
            return f"{who} uses [{label(card)}]: {shorts(card.primary, card)}"
        case Scrap(card):
            return f"{who} scraps [{label(card)}] for {shorts(card.scrap, card)}"
        case Acquire(card):
            return f"{who} buys [{label(card)}]"
        case AcquireOnTop(card):
            return f"{who} buys [{label(card)}] onto the top of their deck"
        case AcquireFreeShip(card):
            return f"{who} takes [{label(card)}] free onto the top of their deck"
        case AttackPlayer():
            before = state.players[1 - state.current].authority
            after = before - state.combat
            return f"{who} attacks for {state.combat} (authority {before} to {after})"
        case AttackBase(card):
            return f"{who} attacks and destroys [{label(card)}]"
        case DestroyTarget(card):
            return f"{who} destroys [{label(card)}] without combat"
        case Discard(card):
            return f"{who} discards [{label(card)}]"
        case ScrapHandCard(card):
            return f"{who} scraps [{label(card)}] from hand"
        case ScrapDiscardCard(card):
            return f"{who} scraps [{label(card)}] from the discard pile"
        case ScrapTradeRowCard(card):
            return f"{who} scraps [{label(card)}] from the Trade Row"
        case Choose(card, option):
            return f"{who} chooses {shorts(option, card)} from [{label(card)}]"
        case Recycle(cards):
            return f"{who} discards {_cards(cards)} and draws {len(cards)}"
        case Copy(card):
            return f"{who} copies [{label(card)}]"
        case ScrapAndDraw(hand, discard):
            scrapped = len(hand) + len(discard)
            if not scrapped:
                return f"{who} scraps nothing"
            parts = [f"{_cards(hand)} from hand"] if hand else []
            parts += [f"{_cards(discard)} from the discard pile"] if discard else []
            return f"{who} scraps {' and '.join(parts)} and draws {scrapped}"
        case EndTurn():
            return f"{who} ends the turn"
        case _:
            assert_never(action)
