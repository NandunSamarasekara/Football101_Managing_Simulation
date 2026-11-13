"""tests/test_orders.py — Tests for order types, validation, and semantics."""
from __future__ import annotations

import pytest

from engine.models import Ball, BallState, Player, Team, Vec2
from engine.orders import Order, OrderType, TeamOrders
from engine.simulation import simulate_turn, MatchState
from engine.formations import load_formation, place_team


def make_test_player(**overrides) -> Player:
    defaults = dict(
        id="p1",
        name="Test Player",
        position="CM",
        team_id="team_home",
        pos=Vec2(50.0, 34.0),
        speed=60,
        passing=70,
        dribbling=65,
        tackling=55,
        ball_control=68,
        finishing=60,
        positioning=72,
        aggression=50,
        stamina=75,
        strength=60,
        aerial=55,
        energy=100.0,
        role_id="cm",
    )
    defaults.update(overrides)
    return Player(**defaults)


class TestOrderValidation:
    def test_more_than_three_orders_raises(self):
        orders = [
            Order(player_id=f"p{i}", type=OrderType.RUN, target_pos=Vec2(50.0, 30.0))
            for i in range(4)
        ]
        with pytest.raises(ValueError, match="at most 3 orders"):
            TeamOrders(tactic="balanced", orders=orders)

    def test_three_orders_allowed(self):
        orders = [
            Order(player_id=f"p{i}", type=OrderType.RUN, target_pos=Vec2(50.0, 30.0))
            for i in range(3)
        ]
        to = TeamOrders(tactic="balanced", orders=orders)
        assert len(to.orders) == 3

    def test_dribble_by_non_carrier_ignored_or_pending(self):
        # A non-carrier given DRIBBLE order does not move with ball unless they get it
        roles = load_formation("4-3-3")
        home_players = [make_test_player(id=f"h_{r.id}", role_id=r.id, position=r.position, team_id="home") for r in roles]
        away_players = [make_test_player(id=f"a_{r.id}", role_id=r.id, position=r.position, team_id="away") for r in roles]

        home_team = Team(id="home", name="Home FC", players=home_players)
        away_team = Team(id="away", name="Away FC", players=away_players)
        place_team(home_team, roles, "home")
        place_team(away_team, roles, "away")

        # Ball carried by GK, but ST gets DRIBBLE order
        ball = Ball(pos=home_players[0].pos, state=BallState.CARRIED, carrier_id=home_players[0].id)
        state = MatchState(home_team=home_team, away_team=away_team, ball=ball)

        st_player = next(p for p in home_players if p.role_id == "st")
        dribble_order = Order(player_id=st_player.id, type=OrderType.DRIBBLE, target_pos=Vec2(100.0, 34.0))
        orders_home = TeamOrders(tactic="balanced", orders=[dribble_order])

        result = simulate_turn(state, orders_home=orders_home)
        # GK still had the ball or lost it, ST did not teleport or corrupt ball
        assert result.snapshots[0].ball_pos is not None
        assert st_player.id != result.snapshots[0].carrier_id

