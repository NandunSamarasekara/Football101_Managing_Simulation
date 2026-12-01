"""ui/bot.py — Very simple computer manager used for the non-human side."""
from __future__ import annotations

import random

import engine.config as cfg
from engine.models import MatchState, Team, Vec2
from engine.orders import Order, OrderType, TeamOrders
from engine.physics import shot_distance


def attacking_goal_x(state: MatchState, team_id: str) -> float:
    is_home = team_id == state.home_team.id
    return cfg.PITCH_WIDTH if state.home_attacks_positive_x == is_home else 0.0


def bot_orders(team: Team, state: MatchState, rng: random.Random) -> TeamOrders:
    orders: list[Order] = []
    carrier_id = state.ball.carrier_id
    carrier = next((p for p in team.players if p.id == carrier_id), None)
    if carrier is not None:
        goal_x = attacking_goal_x(state, team.id)
        if shot_distance(carrier.pos, goal_x) <= cfg.SHOOT_MAX_RANGE and rng.random() < 0.65:
            orders.append(Order(player_id=carrier.id, type=OrderType.SHOOT))
        else:
            mates = [p for p in team.players if p.id != carrier.id]
            if mates and rng.random() < 0.70:
                # prefer teammates that are further up the pitch
                fwd = 1.0 if goal_x > cfg.PITCH_WIDTH / 2 else -1.0
                ahead = [p for p in mates if (p.pos.x - carrier.pos.x) * fwd > 0] or mates
                target = rng.choice(ahead)
                kind = OrderType.LONG_PASS if carrier.pos.distance_to(target.pos) > 22.0 else OrderType.SHORT_PASS
                orders.append(Order(player_id=carrier.id, type=kind, target_player_id=target.id))
            else:
                dx = 15.0 if goal_x > cfg.PITCH_WIDTH / 2 else -15.0
                tx = min(max(carrier.pos.x + dx, 0.0), cfg.PITCH_WIDTH)
                orders.append(Order(player_id=carrier.id, type=OrderType.DRIBBLE,
                                    target_pos=Vec2(tx, carrier.pos.y)))
    return TeamOrders(tactic=team.tactic, orders=orders)
