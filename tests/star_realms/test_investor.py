"""The investor (docs/star-realms.md, the ladder of baselines): the heuristic,
valuing cards for a long game while the game is long."""

import dataclasses

from minimax_games.games.star_realms import rules
from minimax_games.games.star_realms.action import (
    Acquire,
    AcquireOnTop,
    Action,
    Choose,
    Discard,
    EndTurn,
)
from minimax_games.games.star_realms.bots import HeuristicBot, InvestorBot
from minimax_games.games.star_realms.card import Card
from minimax_games.games.star_realms.catalogue import CATALOGUE, EXPLORER, SCOUT, VIPER
from minimax_games.games.star_realms.effect import (
    Combat,
    Draw,
    ScrapHandOrDiscard,
    Trade,
)
from minimax_games.games.star_realms.view import View, observe

VIEW = observe(rules.new_game(seed=1), 0)

TRADE_BOT = CATALOGUE["Trade Bot"]  # cost 1: 1 trade, scrap from hand or discard
FIGHTER = CATALOGUE["Blob Fighter"]  # cost 1: 3 combat; ally: draw 1
PATROL_MECH = CATALOGUE["Patrol Mech"]  # 3 trade or 5 combat


def late() -> View:
    """VIEW in the observer's 15th turn, after the heuristic's economy turns."""
    return dataclasses.replace(VIEW, turn=29)


def with_starters(starters: int, view: View) -> View:
    """`view`, the observer owning `starters` Scouts and Explorers to make up
    ten cards, all yet to be drawn."""
    me = view.players[view.observer]
    cards = (SCOUT,) * starters + (EXPLORER,) * (10 - starters)
    me = dataclasses.replace(me, hand=(), unseen=cards, discard=(), in_play=())
    players = (me, view.players[1]) if view.observer == 0 else (view.players[0], me)
    return dataclasses.replace(view, players=players)


def against(authority: int, view: View) -> View:
    """`view`, the opponent at `authority`."""
    them = dataclasses.replace(view.players[1 - view.observer], authority=authority)
    players = (view.players[0], them) if view.observer == 0 else (them, view.players[1])
    return dataclasses.replace(view, players=players)


def investor(*actions: Action, view: View) -> Action:
    return InvestorBot().choose(view, actions)


def heuristic(*actions: Action, view: View) -> Action:
    return HeuristicBot().choose(view, actions)


def test_while_the_game_is_long_the_investor_buys_scrapping_over_combat():
    buys = (Acquire(FIGHTER), Acquire(TRADE_BOT), EndTurn())
    assert heuristic(*buys, view=late()) == Acquire(FIGHTER)
    assert investor(*buys, view=late()) == Acquire(TRADE_BOT)


def test_the_game_stops_being_long_with_at_most_two_starters_left():
    buys = (Acquire(FIGHTER), Acquire(TRADE_BOT), EndTurn())
    assert investor(*buys, view=with_starters(3, late())) == Acquire(TRADE_BOT)
    for starters in (2, 0):
        view = with_starters(starters, late())
        assert investor(*buys, view=view) == heuristic(*buys, view=view)
        assert investor(*buys, view=view) == Acquire(FIGHTER)


def test_while_the_game_is_long_the_investors_or_choices_take_trade():
    trade, combat = Choose(PATROL_MECH, (Trade(3),)), Choose(PATROL_MECH, (Combat(5),))
    assert heuristic(trade, combat, view=late()) == combat
    assert investor(trade, combat, view=late()) == trade
    early = dataclasses.replace(VIEW, turn=1)
    for short in (with_starters(2, early), against(20, early)):
        assert heuristic(trade, combat, view=short) == trade
        assert investor(trade, combat, view=short) == combat


def test_while_the_game_is_long_the_investor_keeps_trade_over_combat():
    discards = (Discard(SCOUT), Discard(VIPER))
    assert heuristic(*discards, view=late()) == Discard(SCOUT)
    assert investor(*discards, view=late()) == Discard(VIPER)
    for short in (with_starters(2, late()), against(20, late())):
        assert investor(*discards, view=short) == Discard(SCOUT)


def investment(card: Card) -> int:
    """What the investor counts in `card` beyond the heuristic: its primary
    trade, the cards it draws and its scraps from hand or discard pile."""
    played = card.primary + card.ally
    trade = sum(e.amount for e in card.primary if isinstance(e, Trade))
    draws = sum(e.cards for e in played if isinstance(e, Draw))
    return trade + draws + sum(isinstance(e, ScrapHandOrDiscard) for e in played)


def play(seed: int, investor_seat: int) -> tuple[list[list[Card]], list[int]]:
    """A game from `seed`, the investor in `investor_seat` against the
    heuristic: each seat's buys in its own turns 1-8, and the Vipers and
    Scouts each owns at the end."""
    bots = [HeuristicBot(), HeuristicBot()]
    bots[investor_seat] = InvestorBot()
    early: list[list[Card]] = [[], []]
    state = rules.auto_play(rules.new_game(seed))
    while rules.winner(state) is None:
        view = observe(state, state.current)
        action = bots[state.current].choose(view, rules.legal_actions(state))
        if isinstance(action, Acquire | AcquireOnTop) and (state.turn + 1) // 2 <= 8:
            early[state.current].append(action.card)
        state = rules.advance(state, action)
    starters = []
    for seat in (0, 1):
        me = observe(state, seat).players[seat]
        owned = me.hand + me.unseen + me.in_play + me.discard + me.bases
        starters.append(sum(c in (SCOUT, VIPER) for c in owned))
    return early, starters


def test_the_investor_thins_its_deck_and_buys_to_invest_early():
    """Seed 3, the investor moving first: it ends with fewer Vipers and
    Scouts than the heuristic, and its buys in its first 8 turns carry more
    trade, draw and scrapping each than the heuristic's."""
    early, starters = play(3, investor_seat=0)
    assert starters[0] < starters[1]
    invested = [sum(map(investment, buys)) / len(buys) for buys in early]
    assert invested[0] > invested[1]


def test_the_game_stops_being_long_with_the_opponent_at_20_authority_or_below():
    buys = (Acquire(FIGHTER), Acquire(TRADE_BOT), EndTurn())
    assert investor(*buys, view=against(21, late())) == Acquire(TRADE_BOT)
    for authority in (20, 5):
        view = against(authority, late())
        assert investor(*buys, view=view) == heuristic(*buys, view=view)
        assert investor(*buys, view=view) == Acquire(FIGHTER)
