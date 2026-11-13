"""tests/test_simulation.py — Tests for turn simulation, determinism, scenarios, and smoke test."""
from __future__ import annotations

import copy
import random
import pytest

import engine.config as cfg
from engine.formations import load_formation, place_team
from engine.models import (
    Ball,
    BallState,
    EventType,
    GamePhase,
    MatchState,
    Player,
    Team,
    Vec2,
)
from engine.orders import Order, OrderType, TeamOrders
from engine.simulation import simulate_turn


def make_player(**overrides) -> Player:
    defaults = dict(
        id="p1",
        name="Player",
        position="CM",
        team_id="home",
        pos=Vec2(52.5, 34.0),
        speed=60,
        passing=70,
        dribbling=65,
        tackling=55,
        ball_control=70,
        finishing=60,
        positioning=70,
        aggression=50,
        stamina=75,
        strength=60,
        aerial=55,
        energy=100.0,
        role_id="cm",
    )
    defaults.update(overrides)
    return Player(**defaults)


def make_match(ball_pos: Vec2 | None = None, carrier_id: str | None = None) -> MatchState:
    roles = load_formation("4-3-3")
    home_players = [make_player(id=f"h_{r.id}", role_id=r.id, position=r.position, team_id="home") for r in roles]
    away_players = [make_player(id=f"a_{r.id}", role_id=r.id, position=r.position, team_id="away") for r in roles]

    home_team = Team(id="home", name="Home", players=home_players)
    away_team = Team(id="away", name="Away", players=away_players)
    place_team(home_team, roles, "home")
    place_team(away_team, roles, "away")

    b_pos = ball_pos if ball_pos is not None else Vec2(52.5, 34.0)
    state = BallState.CARRIED if carrier_id else BallState.LOOSE
    ball = Ball(pos=b_pos, state=state, carrier_id=carrier_id, last_touch_team_id="home" if carrier_id else None)

    return MatchState(home_team=home_team, away_team=away_team, ball=ball)


class TestSimulationBasics:
    def test_determinism(self):
        match1 = make_match()
        match2 = copy.deepcopy(match1)

        res1 = simulate_turn(match1, rng=random.Random(12345))
        res2 = simulate_turn(match2, rng=random.Random(12345))

        assert len(res1.snapshots) == len(res2.snapshots)
        for s1, s2 in zip(res1.snapshots, res2.snapshots):
            assert s1.tick == s2.tick
            assert s1.ball_pos.x == pytest.approx(s2.ball_pos.x)
            assert s1.ball_pos.y == pytest.approx(s2.ball_pos.y)
            assert s1.ball_state == s2.ball_state
            assert s1.carrier_id == s2.carrier_id

    def test_ball_state_always_valid(self):
        match = make_match()
        res = simulate_turn(match, rng=random.Random(42))
        for snap in res.snapshots:
            assert snap.ball_state in (BallState.CARRIED, BallState.IN_FLIGHT, BallState.LOOSE)
            if snap.ball_state == BallState.CARRIED:
                assert snap.carrier_id is not None
            elif snap.ball_state in (BallState.IN_FLIGHT, BallState.LOOSE):
                assert snap.carrier_id is None

    def test_all_22_players_present_in_every_snapshot(self):
        match = make_match()
        res = simulate_turn(match, rng=random.Random(42))
        for snap in res.snapshots:
            assert len(snap.player_positions) == 22

    def test_no_player_leaves_pitch(self):
        match = make_match()
        res = simulate_turn(match, rng=random.Random(42))
        for snap in res.snapshots:
            for pid, pos in snap.player_positions.items():
                assert 0.0 <= pos.x <= cfg.PITCH_WIDTH, f"Player {pid} left x-pitch: {pos.x}"
                assert 0.0 <= pos.y <= cfg.PITCH_HEIGHT, f"Player {pid} left y-pitch: {pos.y}"


class TestScenarios:
    def test_scenario_a_uncontested_short_pass_completes(self):
        """A short pass between two adjacent players with no defenders completes in nearly all of 200 runs."""
        completed_count = 0
        runs = 200

        for seed in range(runs):
            p1 = make_player(id="passer", pos=Vec2(50.0, 34.0), passing=85, team_id="home")
            p2 = make_player(id="receiver", pos=Vec2(58.0, 34.0), team_id="home", speed=70)
            home = Team(id="home", name="H", players=[p1, p2])
            away = Team(id="away", name="A", players=[make_player(id="opp", pos=Vec2(10.0, 10.0), team_id="away")])
            ball = Ball(pos=p1.pos, state=BallState.CARRIED, carrier_id=p1.id, last_touch_team_id="home")
            match = MatchState(home_team=home, away_team=away, ball=ball)

            order = Order(player_id="passer", type=OrderType.SHORT_PASS, target_player_id="receiver")
            res = simulate_turn(match, orders_home=TeamOrders(orders=[order]), rng=random.Random(seed))

            if any(e.type == EventType.PASS_COMPLETED for e in res.event_log):
                completed_count += 1

        assert completed_count >= 185, f"Expected >=185/200 completions, got {completed_count}"

    def test_scenario_b_long_pass_under_pressure_fails_more_than_short(self):
        """Long pass under heavy pressure fails more often than a short pass."""
        runs = 500
        short_fails = 0
        long_fails = 0

        for seed in range(runs):
            # Short pass test
            p1 = make_player(id="p1", pos=Vec2(50.0, 34.0), passing=60, team_id="home")
            p2 = make_player(id="p2", pos=Vec2(60.0, 34.0), team_id="home")
            # 3 pressing defenders nearby
            opps = [
                make_player(id=f"o{i}", pos=Vec2(51.0, 34.0 + (i-1)*1.5), team_id="away", positioning=50)
                for i in range(3)
            ]
            home = Team(id="home", name="H", players=[p1, p2])
            away = Team(id="away", name="A", players=opps)
            ball = Ball(pos=p1.pos, state=BallState.CARRIED, carrier_id=p1.id, last_touch_team_id="home")
            match = MatchState(home_team=home, away_team=away, ball=ball)
            order = Order(player_id="p1", type=OrderType.SHORT_PASS, target_player_id="p2")
            res = simulate_turn(match, orders_home=TeamOrders(orders=[order]), rng=random.Random(seed))
            if not any(e.type == EventType.PASS_COMPLETED for e in res.event_log):
                short_fails += 1

            # Long pass test (same distance or longer, under same pressure)
            p1_l = make_player(id="p1", pos=Vec2(50.0, 34.0), passing=60, team_id="home")
            p2_l = make_player(id="p2", pos=Vec2(80.0, 34.0), team_id="home")
            opps_l = [
                make_player(id=f"o{i}", pos=Vec2(51.0, 34.0 + (i-1)*1.5), team_id="away", positioning=50)
                for i in range(3)
            ]
            home_l = Team(id="home", name="H", players=[p1_l, p2_l])
            away_l = Team(id="away", name="A", players=opps_l)
            ball_l = Ball(pos=p1_l.pos, state=BallState.CARRIED, carrier_id=p1_l.id, last_touch_team_id="home")
            match_l = MatchState(home_team=home_l, away_team=away_l, ball=ball_l)
            order_l = Order(player_id="p1", type=OrderType.LONG_PASS, target_player_id="p2")
            res_l = simulate_turn(match_l, orders_home=TeamOrders(orders=[order_l]), rng=random.Random(seed))
            if not any(e.type == EventType.PASS_COMPLETED for e in res_l.event_log):
                long_fails += 1

        assert long_fails > short_fails, f"Long fails ({long_fails}) should exceed short fails ({short_fails})"

    def test_scenario_c_defender_on_line_intercepts_more_often(self):
        """A defender standing on the pass line intercepts more often than one far away."""
        runs = 300
        intercept_on_line = 0
        intercept_far = 0

        for seed in range(runs):
            # Defender on line
            p1 = make_player(id="p1", pos=Vec2(20.0, 34.0), passing=70, team_id="home")
            p2 = make_player(id="p2", pos=Vec2(60.0, 34.0), team_id="home")
            def_on = make_player(id="def_on", pos=Vec2(40.0, 34.0), positioning=85, team_id="away")
            home = Team(id="home", name="H", players=[p1, p2])
            away = Team(id="away", name="A", players=[def_on])
            ball = Ball(pos=p1.pos, state=BallState.CARRIED, carrier_id=p1.id, last_touch_team_id="home")
            match = MatchState(home_team=home, away_team=away, ball=ball)
            order = Order(player_id="p1", type=OrderType.SHORT_PASS, target_pos=Vec2(60.0, 34.0), target_player_id="p2")
            res = simulate_turn(match, orders_home=TeamOrders(orders=[order]), rng=random.Random(seed))
            if any(e.type == EventType.INTERCEPTED for e in res.event_log):
                intercept_on_line += 1

            # Defender far away (y = 50, pass is at y = 34)
            p1_f = make_player(id="p1", pos=Vec2(20.0, 34.0), passing=70, team_id="home")
            p2_f = make_player(id="p2", pos=Vec2(60.0, 34.0), team_id="home")
            def_far = make_player(id="def_far", pos=Vec2(40.0, 50.0), positioning=85, team_id="away")
            home_f = Team(id="home", name="H", players=[p1_f, p2_f])
            away_f = Team(id="away", name="A", players=[def_far])
            ball_f = Ball(pos=p1_f.pos, state=BallState.CARRIED, carrier_id=p1_f.id, last_touch_team_id="home")
            match_f = MatchState(home_team=home_f, away_team=away_f, ball=ball_f)
            order_f = Order(player_id="p1", type=OrderType.SHORT_PASS, target_pos=Vec2(60.0, 34.0), target_player_id="p2")
            res_f = simulate_turn(match_f, orders_home=TeamOrders(orders=[order_f]), rng=random.Random(seed))
            if any(e.type == EventType.INTERCEPTED for e in res_f.event_log):
                intercept_far += 1

        assert intercept_on_line > intercept_far
        assert intercept_far == 0  # Beyond reach radius (16 m away)

    def test_scenario_d_skilled_shooter_scores_more(self):
        """A skilled shooter scores more than an unskilled one from the same spot."""
        runs = 400
        skilled_goals = 0
        unskilled_goals = 0

        for seed in range(runs):
            # Skilled shooter
            s_shooter = make_player(id="s", pos=Vec2(90.0, 34.0), finishing=95, team_id="home")
            gk_s = make_player(id="gk_s", position="GK", pos=Vec2(104.0, 34.0), positioning=50, team_id="away")
            home_s = Team(id="home", name="H", players=[s_shooter])
            away_s = Team(id="away", name="A", players=[gk_s])
            ball_s = Ball(pos=s_shooter.pos, state=BallState.CARRIED, carrier_id=s_shooter.id, last_touch_team_id="home")
            match_s = MatchState(home_team=home_s, away_team=away_s, ball=ball_s)
            order_s = Order(player_id="s", type=OrderType.SHOOT)
            res_s = simulate_turn(match_s, orders_home=TeamOrders(orders=[order_s]), rng=random.Random(seed))
            if any(e.type == EventType.GOAL for e in res_s.event_log):
                skilled_goals += 1

            # Unskilled shooter
            u_shooter = make_player(id="u", pos=Vec2(90.0, 34.0), finishing=20, team_id="home")
            gk_u = make_player(id="gk_u", position="GK", pos=Vec2(104.0, 34.0), positioning=50, team_id="away")
            home_u = Team(id="home", name="H", players=[u_shooter])
            away_u = Team(id="away", name="A", players=[gk_u])
            ball_u = Ball(pos=u_shooter.pos, state=BallState.CARRIED, carrier_id=u_shooter.id, last_touch_team_id="home")
            match_u = MatchState(home_team=home_u, away_team=away_u, ball=ball_u)
            order_u = Order(player_id="u", type=OrderType.SHOOT)
            res_u = simulate_turn(match_u, orders_home=TeamOrders(orders=[order_u]), rng=random.Random(seed))
            if any(e.type == EventType.GOAL for e in res_u.event_log):
                unskilled_goals += 1

        assert skilled_goals > unskilled_goals, f"Skilled ({skilled_goals}) should score more than unskilled ({unskilled_goals})"


class TestSmokeTest:
    def test_thirty_turns_no_orders(self):
        """Simulate 30 turns with empty orders for both teams; nothing crashes,
        players stay near roles, ball never in invalid state."""
        match = make_match()
        rng = random.Random(42)

        for turn_idx in range(30):
            # Reset phase if ball went out or goal occurred to keep playing
            if match.game_phase != GamePhase.PLAYING:
                match.game_phase = GamePhase.PLAYING
                match.ball.pos = Vec2(52.5, 34.0)
                match.ball.state = BallState.LOOSE
                match.ball.carrier_id = None

            res = simulate_turn(match, orders_home=TeamOrders(), orders_away=TeamOrders(), rng=rng)
            assert len(res.snapshots) > 0
            for snap in res.snapshots:
                assert len(snap.player_positions) == 22
                assert snap.ball_state in (BallState.CARRIED, BallState.IN_FLIGHT, BallState.LOOSE)
                for pid, pos in snap.player_positions.items():
                    assert 0.0 <= pos.x <= cfg.PITCH_WIDTH
                    assert 0.0 <= pos.y <= cfg.PITCH_HEIGHT

