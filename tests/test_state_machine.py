"""tests/test_state_machine.py — Tests for GamePhase transitions, restart rules, and match clock."""
from __future__ import annotations

import pytest

import engine.config as cfg
from engine.formations import load_formation, place_team
from engine.models import (
    Ball,
    BallState,
    Event,
    EventType,
    GamePhase,
    MatchState,
    Player,
    Team,
    Vec2,
)
from engine.state_machine import (
    IllegalTransitionError,
    advance_phase,
    is_in_penalty_box,
    update_match_clock,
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


def make_test_match() -> MatchState:
    roles = load_formation("4-3-3")
    home_players = [make_player(id=f"h_{r.id}", role_id=r.id, position=r.position, team_id="home") for r in roles]
    away_players = [make_player(id=f"a_{r.id}", role_id=r.id, position=r.position, team_id="away") for r in roles]

    home_team = Team(id="home", name="Home", players=home_players)
    away_team = Team(id="away", name="Away", players=away_players)
    place_team(home_team, roles, "home")
    place_team(away_team, roles, "away")

    ball = Ball(pos=Vec2(52.5, 34.0), state=BallState.CARRIED, carrier_id=home_players[0].id, last_touch_team_id="home")
    return MatchState(
        home_team=home_team,
        away_team=away_team,
        ball=ball,
        game_phase=GamePhase.PLAYING,
        home_attacks_positive_x=True,
    )


class TestStateMachineTransitions:
    def test_ball_out_sideline_gives_throw_in_for_other_team(self):
        state = make_test_match()
        # Home touches last, ball exits top touchline
        state.ball.pos = Vec2(40.0, -1.0)
        state.ball.last_touch_team_id = "home"

        evt = Event(type=EventType.BALL_OUT, tick=0, details={"last_touch_team_id": "home", "pos": state.ball.pos})
        advance_phase(state, evt)

        assert state.game_phase == GamePhase.THROW_IN
        assert state.restart_team_id == "away"
        assert state.restart_pos.y == 0.0
        assert state.restart_pos.x == 40.0

    def test_ball_out_goal_line_by_defender_gives_corner(self):
        state = make_test_match()
        # Home attacks +x (defends 0, away defends 105)
        # Away defender touches last, ball exits over 105 goal line
        state.ball.pos = Vec2(106.0, 10.0)
        state.ball.last_touch_team_id = "away"

        evt = Event(type=EventType.BALL_OUT, tick=0, details={"last_touch_team_id": "away", "pos": state.ball.pos})
        advance_phase(state, evt)

        assert state.game_phase == GamePhase.CORNER
        assert state.restart_team_id == "home"
        assert state.restart_pos.x == 105.0
        assert state.restart_pos.y == 0.0

    def test_ball_out_goal_line_by_attacker_gives_goal_kick(self):
        state = make_test_match()
        # Home attacker touches last, ball exits over 105 goal line
        state.ball.pos = Vec2(106.0, 10.0)
        state.ball.last_touch_team_id = "home"

        evt = Event(type=EventType.BALL_OUT, tick=0, details={"last_touch_team_id": "home", "pos": state.ball.pos})
        advance_phase(state, evt)

        assert state.game_phase == GamePhase.GOAL_KICK
        assert state.restart_team_id == "away"
        assert state.restart_pos.x == (105.0 - 5.5)

    def test_foul_outside_box_gives_free_kick(self):
        state = make_test_match()
        foul_pos = Vec2(50.0, 34.0)
        fouler = state.away_team.players[0]

        evt = Event(type=EventType.FOUL, tick=0, player_ids=[fouler.id], details={"location": foul_pos})
        advance_phase(state, evt)

        assert state.game_phase == GamePhase.FREE_KICK
        assert state.restart_team_id == "home"
        assert state.restart_pos == foul_pos

    def test_foul_by_defending_team_in_own_box_gives_penalty(self):
        state = make_test_match()
        # Away defends 105 (box is [88.5, 105], y in [13.84, 54.16])
        foul_pos = Vec2(95.0, 30.0)
        away_fouler = state.away_team.players[0]

        evt = Event(type=EventType.FOUL, tick=0, player_ids=[away_fouler.id], details={"location": foul_pos})
        advance_phase(state, evt)

        assert state.game_phase == GamePhase.PENALTY
        assert state.restart_team_id == "home"
        assert state.restart_pos.x == (105.0 - cfg.PENALTY_SPOT_DIST)

    def test_goal_gives_kickoff_for_conceding_team_and_resets_anchors(self):
        state = make_test_match()
        goal_evt = Event(type=EventType.GOAL, tick=0, details={"team_id": "home"})
        advance_phase(state, goal_evt)

        assert state.game_phase == GamePhase.KICKOFF
        assert state.restart_team_id == "away"
        assert state.ball.pos.x == pytest.approx(cfg.PITCH_WIDTH / 2.0)
        assert state.ball.pos.y == pytest.approx(cfg.PITCH_HEIGHT / 2.0)

    def test_illegal_transition_raises(self):
        state = make_test_match()
        # Direct from THROW_IN to FULL_TIME is illegal without trigger
        state.game_phase = GamePhase.THROW_IN
        illegal_evt = Event(type=EventType.FULL_TIME, tick=0)
        with pytest.raises(IllegalTransitionError):
            advance_phase(state, illegal_evt)

    def test_half_time_swaps_sides_and_triggers_kickoff(self):
        state = make_test_match()
        assert state.home_attacks_positive_x is True
        assert state.half == 1

        ht_evt = Event(type=EventType.HALF_TIME, tick=0)
        advance_phase(state, ht_evt)

        assert state.game_phase == GamePhase.KICKOFF
        assert state.half == 2
        assert state.home_attacks_positive_x is False


class TestMatchClock:
    def test_clock_triggers_half_time(self):
        state = make_test_match()
        # Advance clock to half-time threshold
        # 2700 match seconds / 9.0 = 300 real seconds
        events = update_match_clock(state, dt_real_seconds=300.0)
        assert any(e.type == EventType.HALF_TIME for e in events)
        assert state.half == 2
        assert state.game_phase == GamePhase.KICKOFF



class TestWhistleWaitsForRestart:
    @pytest.mark.parametrize("phase", [GamePhase.THROW_IN, GamePhase.FREE_KICK, GamePhase.CORNER, GamePhase.KICKOFF])
    def test_time_up_during_dead_ball_does_not_raise_and_waits(self, phase):
        state = make_test_match()
        state.game_phase = phase
        state.clock_seconds = cfg.HALF_TIME_SECONDS / cfg.MATCH_SECONDS_PER_TURN_SCALE + 1.0
        assert update_match_clock(state, 0.5) == []
        assert state.game_phase == phase and state.half == 1

        state.game_phase = GamePhase.PLAYING          # restart done, play resumes
        out = update_match_clock(state, 0.5)
        assert [e.type for e in out] == [EventType.HALF_TIME]
        assert state.half == 2

    def test_full_time_during_set_piece_waits_then_ends_match(self):
        state = make_test_match()
        state.half = 2
        state.game_phase = GamePhase.FREE_KICK
        state.clock_seconds = cfg.FULL_TIME_SECONDS / cfg.MATCH_SECONDS_PER_TURN_SCALE + 1.0
        assert update_match_clock(state, 0.5) == []
        state.game_phase = GamePhase.PLAYING
        update_match_clock(state, 0.5)
        assert state.game_phase == GamePhase.FULL_TIME
