"""tests/test_setpieces.py — Tests for throw-in, goal kick, corner, free kick, penalty, and kickoff."""
from __future__ import annotations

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
from engine.setpieces import (
    CornerAttackChoice,
    CornerDefendChoice,
    FreeKickAttackChoice,
    FreeKickDefendChoice,
    GoalKickAttackChoice,
    GoalKickDefendChoice,
    PenaltyAttackChoice,
    PenaltyDefendChoice,
    ThrowInAttackChoice,
    ThrowInDefendChoice,
    place_players_for_setpiece,
    resolve_corner,
    resolve_free_kick,
    resolve_goal_kick,
    resolve_penalty,
    resolve_throw_in,
)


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
        finishing=65,
        positioning=70,
        aggression=50,
        stamina=75,
        strength=65,
        aerial=65,
        energy=100.0,
        role_id="cm",
    )
    defaults.update(overrides)
    return Player(**defaults)


def make_setpiece_match(phase: GamePhase, restart_pos: Vec2, restart_team_id: str = "home") -> MatchState:
    roles = load_formation("4-3-3")
    home_players = [make_player(id=f"h_{r.id}", role_id=r.id, position=r.position, team_id="home") for r in roles]
    away_players = [make_player(id=f"a_{r.id}", role_id=r.id, position=r.position, team_id="away") for r in roles]

    home_team = Team(id="home", name="Home", players=home_players)
    away_team = Team(id="away", name="Away", players=away_players)
    place_team(home_team, roles, "home")
    place_team(away_team, roles, "away")

    ball = Ball(pos=restart_pos, state=BallState.LOOSE)
    state = MatchState(
        home_team=home_team,
        away_team=away_team,
        ball=ball,
        game_phase=phase,
        restart_team_id=restart_team_id,
        restart_pos=restart_pos,
        home_attacks_positive_x=True,
    )
    place_players_for_setpiece(state, phase)
    return state


class TestThrowIn:
    def test_throw_in_restart_team_and_bounds(self):
        state = make_setpiece_match(GamePhase.THROW_IN, Vec2(40.0, 0.0), "home")
        res = resolve_throw_in(state, ThrowInAttackChoice(), ThrowInDefendChoice(), random.Random(42))

        assert res.next_phase == GamePhase.PLAYING
        assert 0.0 <= res.ball_pos.x <= cfg.PITCH_WIDTH
        assert 0.0 <= res.ball_pos.y <= cfg.PITCH_HEIGHT

    def test_long_throw_rejected_when_strength_low(self):
        state = make_setpiece_match(GamePhase.THROW_IN, Vec2(40.0, 0.0), "home")
        weak_p = next(p for p in state.home_team.players if p.position.upper() != "GK")
        weak_p.strength = cfg.LONG_THROW_MIN_STRENGTH - 10

        choice = ThrowInAttackChoice(taker_id=weak_p.id, long_throw=True)
        with pytest.raises(ValueError, match="strength"):
            resolve_throw_in(state, choice, ThrowInDefendChoice(), random.Random(42))


class TestGoalKick:
    def test_goal_kick_distance_comparison(self):
        """Long goal kick lands further on average than short in 500 seeded runs."""
        runs = 500
        short_distances = []
        long_distances = []

        gk_pos = Vec2(5.5, 34.0)

        for s in range(runs):
            state_s = make_setpiece_match(GamePhase.GOAL_KICK, gk_pos, "home")
            res_s = resolve_goal_kick(state_s, GoalKickAttackChoice(kind="short"), GoalKickDefendChoice(), random.Random(s))
            short_distances.append(res_s.ball_pos.distance_to(gk_pos))

            state_l = make_setpiece_match(GamePhase.GOAL_KICK, gk_pos, "home")
            res_l = resolve_goal_kick(state_l, GoalKickAttackChoice(kind="long_to_zone", zone="CENTRE"), GoalKickDefendChoice(), random.Random(s))
            long_distances.append(res_l.ball_pos.distance_to(gk_pos))

        avg_short = sum(short_distances) / runs
        avg_long = sum(long_distances) / runs
        assert avg_long > avg_short

    def test_high_press_raises_interceptions_on_short_gk(self):
        runs = 500
        gk_pos = Vec2(5.5, 34.0)
        ints_normal = 0
        ints_press = 0

        for s in range(runs):
            st_norm = make_setpiece_match(GamePhase.GOAL_KICK, gk_pos, "home")
            res_norm = resolve_goal_kick(st_norm, GoalKickAttackChoice(kind="short"), GoalKickDefendChoice(press_high=False), random.Random(s))
            if any(e.type == EventType.INTERCEPTED for e in res_norm.events):
                ints_normal += 1

            st_press = make_setpiece_match(GamePhase.GOAL_KICK, gk_pos, "home")
            res_press = resolve_goal_kick(st_press, GoalKickAttackChoice(kind="short"), GoalKickDefendChoice(press_high=True), random.Random(s))
            if any(e.type == EventType.INTERCEPTED for e in res_press.events):
                ints_press += 1

        assert ints_press > ints_normal


class TestCornerKick:
    def test_short_corner_returns_to_playing(self):
        state = make_setpiece_match(GamePhase.CORNER, Vec2(105.0, 0.0), "home")
        res = resolve_corner(state, CornerAttackChoice(delivery="SHORT"), CornerDefendChoice(), random.Random(42))
        assert res.next_phase == GamePhase.PLAYING
        assert res.ball_state == BallState.CARRIED

    def test_more_box_runners_increase_attacker_wins(self):
        """Over 1000 runs, more box runners increase attacker aerial wins."""
        runs = 1000
        wins_few = 0
        wins_many = 0

        corner_pos = Vec2(105.0, 0.0)
        for s in range(runs):
            st_few = make_setpiece_match(GamePhase.CORNER, corner_pos, "home")
            runners_few = [st_few.home_team.players[0].id]
            res_few = resolve_corner(st_few, CornerAttackChoice(box_runners=runners_few), CornerDefendChoice(), random.Random(s))
            if any(e.type in (EventType.SHOT, EventType.GOAL) for e in res_few.events):
                wins_few += 1

            st_many = make_setpiece_match(GamePhase.CORNER, corner_pos, "home")
            runners_many = [p.id for p in st_many.home_team.players[1:5]]
            res_many = resolve_corner(st_many, CornerAttackChoice(box_runners=runners_many), CornerDefendChoice(), random.Random(s))
            if any(e.type in (EventType.SHOT, EventType.GOAL) for e in res_many.events):
                wins_many += 1

        assert wins_many > wins_few


class TestFreeKick:
    def test_wall_of_five_blocks_more_than_wall_of_zero(self):
        runs = 500
        fk_pos = Vec2(85.0, 34.0)
        blocks_zero = 0
        blocks_five = 0

        for s in range(runs):
            st0 = make_setpiece_match(GamePhase.FREE_KICK, fk_pos, "home")
            res0 = resolve_free_kick(st0, FreeKickAttackChoice(kind="DIRECT_SHOT"), FreeKickDefendChoice(wall_size=0), random.Random(s))
            if any(e.type == EventType.INTERCEPTED and e.details.get("action") == "wall_block" for e in res0.events):
                blocks_zero += 1

            st5 = make_setpiece_match(GamePhase.FREE_KICK, fk_pos, "home")
            res5 = resolve_free_kick(st5, FreeKickAttackChoice(kind="DIRECT_SHOT"), FreeKickDefendChoice(wall_size=5), random.Random(s))
            if any(e.type == EventType.INTERCEPTED and e.details.get("action") == "wall_block" for e in res5.events):
                blocks_five += 1

        assert blocks_zero == 0
        assert blocks_five > 50

    def test_direct_shot_rejected_beyond_max_distance(self):
        fk_pos = Vec2(50.0, 34.0) # > 32m to goal line at 105
        state = make_setpiece_match(GamePhase.FREE_KICK, fk_pos, "home")
        with pytest.raises(ValueError, match="DIRECT_SHOT illegal"):
            resolve_free_kick(state, FreeKickAttackChoice(kind="DIRECT_SHOT"), FreeKickDefendChoice(), random.Random(42))

    def test_defenders_positioned_at_least_nine_metres(self):
        fk_pos = Vec2(85.0, 34.0)
        state = make_setpiece_match(GamePhase.FREE_KICK, fk_pos, "home")
        for p in state.away_team.players:
            assert p.pos.distance_to(fk_pos) >= (cfg.WALL_MIN_DIST - 1e-4)


class TestPenalty:
    def test_penalty_conversion_rate_in_realistic_band(self):
        """Over 2000 seeded runs, overall conversion rate falls in [0.70, 0.85]."""
        runs = 2000
        goals = 0
        pen_pos = Vec2(94.0, 34.0)

        for s in range(runs):
            rng = random.Random(s)
            state = make_setpiece_match(GamePhase.PENALTY, pen_pos, "home")
            # Random choices for shooter and keeper
            atk = PenaltyAttackChoice(
                direction=rng.choice(["LEFT", "CENTRE", "RIGHT"]),
                power=rng.choice(["PLACED", "POWER"]),
            )
            dfn = PenaltyDefendChoice(dive=rng.choice(["LEFT", "CENTRE", "RIGHT", "STAY"]))
            res = resolve_penalty(state, atk, dfn, rng)
            if any(e.type == EventType.GOAL for e in res.events):
                goals += 1

        rate = goals / runs
        assert 0.70 <= rate <= 0.85, f"Penalty conversion rate {rate:.3f} outside [0.70, 0.85]"

    def test_power_misses_more_than_placed(self):
        runs = 1000
        pen_pos = Vec2(94.0, 34.0)
        placed_misses = 0
        power_misses = 0

        for s in range(runs):
            st_pl = make_setpiece_match(GamePhase.PENALTY, pen_pos, "home")
            res_pl = resolve_penalty(st_pl, PenaltyAttackChoice(direction="CENTRE", power="PLACED"), PenaltyDefendChoice(dive="STAY"), random.Random(s))
            if any(e.type == EventType.BALL_OUT for e in res_pl.events):
                placed_misses += 1

            st_pw = make_setpiece_match(GamePhase.PENALTY, pen_pos, "home")
            res_pw = resolve_penalty(st_pw, PenaltyAttackChoice(direction="CENTRE", power="POWER"), PenaltyDefendChoice(dive="STAY"), random.Random(s))
            if any(e.type == EventType.BALL_OUT for e in res_pw.events):
                power_misses += 1

        assert power_misses > placed_misses

