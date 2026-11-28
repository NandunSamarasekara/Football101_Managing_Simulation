"""tests/test_physics.py — Tests for ball_exit_point."""
from __future__ import annotations

import pytest

import engine.config as cfg
from engine.models import Vec2
from engine.physics import ball_exit_point

W, H = cfg.PITCH_WIDTH, cfg.PITCH_HEIGHT


def test_inside_returns_none():
    assert ball_exit_point(Vec2(10.0, 10.0), Vec2(20.0, 30.0)) is None


def test_on_the_line_is_still_inside():
    assert ball_exit_point(Vec2(10.0, 10.0), Vec2(10.0, 0.0)) is None
    assert ball_exit_point(Vec2(100.0, 10.0), Vec2(W, 10.0)) is None


@pytest.mark.parametrize("prev,cur,expected_y", [
    (Vec2(50.0, 5.0), Vec2(50.0, -5.0), 0.0),
    (Vec2(50.0, H - 5.0), Vec2(50.0, H + 5.0), H),
])
def test_sideline_exit_snaps_to_line(prev, cur, expected_y):
    point, kind = ball_exit_point(prev, cur)
    assert kind == "sideline"
    assert point.y == expected_y
    assert point.x == pytest.approx(50.0)


@pytest.mark.parametrize("prev,cur,expected_x", [
    (Vec2(3.0, 20.0), Vec2(-7.0, 20.0), 0.0),
    (Vec2(W - 3.0, 20.0), Vec2(W + 7.0, 20.0), W),
])
def test_goal_line_exit_snaps_to_line(prev, cur, expected_x):
    point, kind = ball_exit_point(prev, cur)
    assert kind == "goal_line"
    assert point.x == expected_x
    assert point.y == pytest.approx(20.0)


def test_diagonal_exit_reports_first_line_crossed():
    # Heading to the top-right corner region, crosses the sideline (y=0) well before x=W.
    point, kind = ball_exit_point(Vec2(W - 20.0, 4.0), Vec2(W + 5.0, -10.0))
    assert kind == "sideline"
    assert point.y == 0.0 and 0.0 < point.x < W

    # Same idea but the goal line comes first.
    point, kind = ball_exit_point(Vec2(W - 2.0, 30.0), Vec2(W + 10.0, 40.0))
    assert kind == "goal_line"
    assert point.x == W


def test_shot_distance_is_2d_to_goal_centre():
    from engine.physics import shot_distance
    # 25 m from the goal line but on the touchline: ~42 m away in 2D, so out of range.
    d = shot_distance(Vec2(W - 25.0, 0.0), W)
    assert d == pytest.approx((25.0 ** 2 + cfg.GOAL_MOUTH_Y_CENTER ** 2) ** 0.5)
    assert d > cfg.SHOOT_MAX_RANGE
    assert shot_distance(Vec2(W - 20.0, cfg.GOAL_MOUTH_Y_CENTER), W) == pytest.approx(20.0)
