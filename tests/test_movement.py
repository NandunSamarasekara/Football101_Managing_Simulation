"""tests/test_movement.py — Tests for role target calculation and player step movement."""
from __future__ import annotations

import pytest

from engine.formations import load_formation
from engine.models import Player, Team, Vec2
from engine.movement import compute_target, step_toward
import engine.config as cfg


def make_test_player(**overrides) -> Player:
    defaults = dict(
        id="p1",
        name="Test Player",
        position="LB",
        team_id="team_home",
        pos=Vec2(20.0, 10.0),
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
        role_id="lb",
    )
    defaults.update(overrides)
    return Player(**defaults)


class TestComputeTarget:
    @pytest.fixture
    def roles_433(self):
        return load_formation("4-3-3")

    def test_lb_target_x_attacking_greater_than_defending(self, roles_433):
        lb_role = next(r for r in roles_433 if r.id == "lb")
        player = make_test_player(role_id="lb")
        ball = Vec2(52.5, 34.0)

        # Attacking (home has ball)
        target_attack = compute_target(
            player, lb_role, "home", ball,
            possession_team_id="team_home",
            tactic="balanced",
            phase_blend=1.0,
        )
        # Defending (opponent has ball)
        target_defend = compute_target(
            player, lb_role, "home", ball,
            possession_team_id="team_away",
            tactic="balanced",
            phase_blend=0.0,
        )

        assert target_attack.x > target_defend.x

    def test_high_press_raises_outfield_target_x_vs_low_block(self, roles_433):
        cm_role = next(r for r in roles_433 if r.id == "lcm")
        player = make_test_player(role_id="lcm", position="CM")
        ball = Vec2(52.5, 34.0)

        target_hp = compute_target(
            player, cm_role, "home", ball,
            possession_team_id="team_home",
            tactic="high_press",
        )
        target_lb = compute_target(
            player, cm_role, "home", ball,
            possession_team_id="team_home",
            tactic="low_block",
        )

        assert target_hp.x > target_lb.x

    def test_targets_stay_within_max_roam_and_pitch(self, roles_433):
        for role in roles_433:
            player = make_test_player(role_id=role.id, position=role.position)
            # Extreme ball positions
            for ball_pos in [Vec2(0.0, 0.0), Vec2(105.0, 68.0), Vec2(105.0, 0.0), Vec2(0.0, 68.0)]:
                target = compute_target(
                    player, role, "home", ball_pos,
                    possession_team_id="team_home",
                    tactic="high_press",
                )
                assert 0.0 <= target.x <= cfg.PITCH_WIDTH
                assert 0.0 <= target.y <= cfg.PITCH_HEIGHT

                # Check max_roam_m from anchor pitch pos
                from engine.formations import to_pitch
                anchor_pitch = to_pitch(role.anchor, "home")
                assert target.distance_to(anchor_pitch) <= role.max_roam_m + 1e-6


class TestStepToward:
    def test_never_overshoots(self):
        p = make_test_player(pos=Vec2(10.0, 10.0), speed=100)
        target = Vec2(10.5, 10.0)
        # Even with large dt that could cover 9 m, it should land exactly at target
        new_pos = step_toward(p, target, dt=2.0, sprinting=True)
        assert new_pos.x == pytest.approx(target.x)
        assert new_pos.y == pytest.approx(target.y)

    def test_faster_player_covers_more_distance(self):
        fast = make_test_player(pos=Vec2(0.0, 0.0), speed=90)
        slow = make_test_player(pos=Vec2(0.0, 0.0), speed=20)
        target = Vec2(100.0, 0.0)

        new_fast = step_toward(fast, target, dt=1.0)
        new_slow = step_toward(slow, target, dt=1.0)

        dist_fast = new_fast.distance_to(fast.pos)
        dist_slow = new_slow.distance_to(slow.pos)
        assert dist_fast > dist_slow

    def test_low_energy_slows_player(self):
        fresh = make_test_player(pos=Vec2(0.0, 0.0), speed=70, energy=100.0)
        tired = make_test_player(pos=Vec2(0.0, 0.0), speed=70, energy=10.0)
        target = Vec2(100.0, 0.0)

        new_fresh = step_toward(fresh, target, dt=1.0)
        new_tired = step_toward(tired, target, dt=1.0)

        assert new_fresh.distance_to(fresh.pos) > new_tired.distance_to(tired.pos)

