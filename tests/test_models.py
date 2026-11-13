"""tests/test_models.py — Tests for Vec2 and related models."""
from __future__ import annotations

import math
import pytest
from engine.models import Vec2, BallState, Ball, Player, Team


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_test_player(**overrides) -> Player:
    """Return a Player with sensible defaults; override any field via kwargs."""
    defaults = dict(
        id="p1",
        name="Test Player",
        position="CM",
        team_id="team_a",
        pos=Vec2(52.5, 34.0),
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
    )
    defaults.update(overrides)
    return Player(**defaults)


# ---------------------------------------------------------------------------
# Vec2 — arithmetic
# ---------------------------------------------------------------------------

class TestVec2Arithmetic:
    def test_add(self):
        a = Vec2(1.0, 2.0)
        b = Vec2(3.0, 4.0)
        result = a + b
        assert result.x == pytest.approx(4.0)
        assert result.y == pytest.approx(6.0)

    def test_sub(self):
        a = Vec2(5.0, 7.0)
        b = Vec2(2.0, 3.0)
        result = a - b
        assert result.x == pytest.approx(3.0)
        assert result.y == pytest.approx(4.0)

    def test_mul_scalar(self):
        v = Vec2(3.0, 4.0)
        result = v * 2.0
        assert result.x == pytest.approx(6.0)
        assert result.y == pytest.approx(8.0)

    def test_rmul_scalar(self):
        v = Vec2(3.0, 4.0)
        result = 2.0 * v
        assert result.x == pytest.approx(6.0)
        assert result.y == pytest.approx(8.0)

    def test_truediv_scalar(self):
        v = Vec2(6.0, 8.0)
        result = v / 2.0
        assert result.x == pytest.approx(3.0)
        assert result.y == pytest.approx(4.0)

    def test_neg(self):
        v = Vec2(1.0, -2.0)
        result = -v
        assert result.x == pytest.approx(-1.0)
        assert result.y == pytest.approx(2.0)

    def test_frozen(self):
        v = Vec2(1.0, 2.0)
        with pytest.raises((AttributeError, TypeError)):
            v.x = 99.0  # type: ignore[misc]

    def test_dot_product(self):
        a = Vec2(1.0, 0.0)
        b = Vec2(0.0, 1.0)
        assert a.dot(b) == pytest.approx(0.0)
        assert Vec2(2.0, 3.0).dot(Vec2(4.0, 5.0)) == pytest.approx(23.0)


# ---------------------------------------------------------------------------
# Vec2 — geometric
# ---------------------------------------------------------------------------

class TestVec2Geometric:
    def test_length_zero(self):
        assert Vec2(0.0, 0.0).length() == pytest.approx(0.0)

    def test_length_known(self):
        # 3-4-5 triangle
        assert Vec2(3.0, 4.0).length() == pytest.approx(5.0)

    def test_distance_to(self):
        a = Vec2(0.0, 0.0)
        b = Vec2(3.0, 4.0)
        assert a.distance_to(b) == pytest.approx(5.0)
        assert b.distance_to(a) == pytest.approx(5.0)

    def test_distance_to_self_is_zero(self):
        v = Vec2(10.0, 20.0)
        assert v.distance_to(v) == pytest.approx(0.0)

    def test_normalized_unit_length(self):
        v = Vec2(3.0, 4.0)
        n = v.normalized()
        assert n.length() == pytest.approx(1.0)

    def test_normalized_direction(self):
        v = Vec2(5.0, 0.0)
        n = v.normalized()
        assert n.x == pytest.approx(1.0)
        assert n.y == pytest.approx(0.0)

    def test_normalized_zero_vector(self):
        n = Vec2(0.0, 0.0).normalized()
        assert n.x == pytest.approx(0.0)
        assert n.y == pytest.approx(0.0)

    def test_symmetry(self):
        a = Vec2(10.0, 5.0)
        b = Vec2(2.0, 8.0)
        assert a.distance_to(b) == pytest.approx(b.distance_to(a))

    def test_triangle_inequality(self):
        a = Vec2(0.0, 0.0)
        b = Vec2(3.0, 0.0)
        c = Vec2(3.0, 4.0)
        assert a.distance_to(c) <= a.distance_to(b) + b.distance_to(c) + 1e-9


# ---------------------------------------------------------------------------
# BallState
# ---------------------------------------------------------------------------

class TestBallState:
    def test_all_states_distinct(self):
        states = {BallState.CARRIED, BallState.IN_FLIGHT, BallState.LOOSE}
        assert len(states) == 3

    def test_ball_defaults(self):
        ball = Ball(pos=Vec2(52.5, 34.0))
        assert ball.state is BallState.LOOSE
        assert ball.carrier_id is None
        assert ball.is_aerial is False


# ---------------------------------------------------------------------------
# Player
# ---------------------------------------------------------------------------

class TestPlayer:
    def test_make_test_player(self):
        p = make_test_player()
        assert p.id == "p1"
        assert 0 <= p.speed <= 100
        assert p.energy == pytest.approx(100.0)

    def test_override(self):
        p = make_test_player(speed=99, energy=50.0)
        assert p.speed == 99
        assert p.energy == pytest.approx(50.0)

    def test_all_skills_in_range(self):
        p = make_test_player()
        for attr in ("speed", "passing", "dribbling", "tackling", "ball_control",
                     "finishing", "positioning", "aggression", "stamina", "strength", "aerial"):
            val = getattr(p, attr)
            assert 0 <= val <= 100, f"{attr}={val} out of range"

    def test_current_order_default_none(self):
        p = make_test_player()
        assert p.current_order is None


# ---------------------------------------------------------------------------
# Team
# ---------------------------------------------------------------------------

class TestTeam:
    def test_team_creation(self):
        t = Team(id="team_a", name="Alpha FC")
        assert t.players == []
        assert t.formation_name == "4-3-3"

    def test_team_with_players(self):
        p = make_test_player(team_id="team_b")
        t = Team(id="team_b", name="Beta United", players=[p])
        assert len(t.players) == 1
        assert t.players[0].name == "Test Player"
