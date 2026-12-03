"""What the play page shows of a card: its name, faction and abilities.

A card goes by the engine's name (`Card.name`, from `cards.toml`) and its
faction by the engine's (`Faction.value`), in a colour of our own
(`COLOURS`; docs/star-realms.md, Harness); its abilities are shown as chips
(`chips`) and in plain words (`details`, `describe`).
"""

from dataclasses import dataclass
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
from minimax_games.games.star_realms.card import Card, Faction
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
    Faction.BLOB: "green",
    Faction.TRADE_FEDERATION: "blue",
    Faction.STAR_EMPIRE: "yellow",
    Faction.MACHINE_CULT: "red",
    None: "plain",
}
"""Each faction's colour on the page; unaligned cards are "plain"."""


def colour(card: Card) -> str:
    """The colour the page shows for `card`'s faction."""
    return COLOURS[card.faction]


def faction(card: Card) -> str:
    """`card`'s faction's name, as the engine names it, "" for an unaligned
    card."""
    return "" if card.faction is None else card.faction.value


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
            return f"draw 1 per {faction(card)} card played"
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
            return "an ally of every faction"
        case _:
            assert_never(effect)


def shorts(effects: tuple[Effect, ...], card: Card) -> str:
    """`effects`, `card`'s, joined: "4 authority, 2 trade"."""
    return ", ".join(short(effect, card) for effect in effects)


@dataclass(frozen=True, slots=True)
class Chip:
    """One piece of an ability's band on a card tile. `kind` is "trade",
    "combat", "authority" or "draw" for an amount shown by its symbol and
    `text` its number; "words" for any other effect, in plain words; "or"
    between a choice's options. `title` is the chip in words, for hover."""

    kind: str
    text: str
    title: str = ""


def chips(effects: tuple[Effect, ...], card: Card) -> tuple[Chip, ...]:
    """`effects`, `card`'s, as the chips of a band: an amount of trade,
    combat, authority or cards drawn by its symbol and number, anything else
    in words, a choice's options either side of an "or"."""
    out: list[Chip] = []
    for effect in effects:
        match effect:
            case Trade(amount):
                out.append(Chip("trade", str(amount), short(effect, card)))
            case Combat(amount):
                out.append(Chip("combat", str(amount), short(effect, card)))
            case Authority(amount):
                out.append(Chip("authority", str(amount), short(effect, card)))
            case Draw(cards):
                out.append(Chip("draw", str(cards), short(effect, card)))
            case Choice(options):
                for i, option in enumerate(options):
                    if i:
                        out.append(Chip("or", "or"))
                    out.extend(chips(option, card))
            case _:
                out.append(Chip("words", short(effect, card)))
    return tuple(out)


def kind(card: Card) -> str:
    """`card`'s faction and kind, e.g. "Star outpost", or "ship" for an
    unaligned ship."""
    return " ".join(filter(None, (faction(card), card.type.value)))


def name(card: Card) -> str:
    """`card`'s name on the page, the engine's (`Card.name`). A copy a card
    has made of another in play (`rules.original`) is named as the card
    copying the other: "Stealth Needle, copying Ram"."""
    if card.name not in CATALOGUE:
        copier = rules.original(card)
        copied = card.name.removeprefix(f"{copier.name} (").removesuffix(")")
        return f"{copier.name}, copying {copied}"
    return card.name


def details(card: Card) -> str:
    """Everything `card` is and does, in plain words, e.g. "cost 3, Star
    outpost, defence 4. Play: 2 combat. Ally: 2 combat. Scrap: 4 trade"."""
    what = kind(card)
    if card.defense is not None:
        what += f", defence {card.defense}"
    parts = [f"cost {card.cost}, {what}"]
    for band, effects in (
        ("Play", card.primary),
        ("Ally", card.ally),
        ("Scrap", card.scrap),
    ):
        if effects:
            parts.append(f"{band}: {shorts(effects, card)}")
    return ". ".join(parts)


def _cards(cards: tuple[Card, ...]) -> str:
    return "; ".join(f"[{name(card)}]" for card in cards)


def describe(action: Action, state: GameState, who: str = "The bot") -> str:
    """`action`, taken by `who` in `state` (before it), in plain words and
    page names, with nothing the other player can't see: a card drawn or a
    Trade Row refill is not named."""
    match action:
        case PlayCard(card):
            return f"{who} plays [{name(card)}]"
        case UseAlly(card):
            ally = shorts(card.ally, card)
            return f"{who} uses [{name(card)}]'s ally ability: {ally}"
        case UseBase(card):
            return f"{who} uses [{name(card)}]: {shorts(card.primary, card)}"
        case Scrap(card):
            return f"{who} scraps [{name(card)}] for {shorts(card.scrap, card)}"
        case Acquire(card):
            return f"{who} buys [{name(card)}]"
        case AcquireOnTop(card):
            return f"{who} buys [{name(card)}] onto the top of their deck"
        case AcquireFreeShip(card):
            return f"{who} takes [{name(card)}] free onto the top of their deck"
        case AttackPlayer():
            before = state.players[1 - state.current].authority
            after = before - state.combat
            return f"{who} attacks for {state.combat} (authority {before} to {after})"
        case AttackBase(card):
            return f"{who} attacks and destroys [{name(card)}]"
        case DestroyTarget(card):
            return f"{who} destroys [{name(card)}] without combat"
        case Discard(card):
            return f"{who} discards [{name(card)}]"
        case ScrapHandCard(card):
            return f"{who} scraps [{name(card)}] from hand"
        case ScrapDiscardCard(card):
            return f"{who} scraps [{name(card)}] from the discard pile"
        case ScrapTradeRowCard(card):
            return f"{who} scraps [{name(card)}] from the Trade Row"
        case Choose(card, option):
            return f"{who} chooses {shorts(option, card)} from [{name(card)}]"
        case Recycle(cards):
            return f"{who} discards {_cards(cards)} and draws {len(cards)}"
        case Copy(card):
            return f"{who} copies [{name(card)}]"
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
