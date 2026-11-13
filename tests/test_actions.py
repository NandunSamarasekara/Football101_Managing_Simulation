"""tests/test_actions.py — Comprehensive tests for engine/actions.py.

Uses a fixed seed (42) for all randomised tests so the suite is deterministic.
"""
from __future__ import annotations

import math
import random

import pytest

from engine.actions import (
    ball_carry_loss_chance,
    interception_chance,
    pass_error_radius,
    resolve_loose_ball,
    resolve_pass_landing,
)
from engine.models import Ball, BallState, Player, Vec2
import engine.config as cfg


# ---------------------------------------------------------------------------
# Shared factory (mirrors the one in test_models.py so each test file is
# self-contained and importable independently)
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


FIXED_SEED = 42


# ===========================================================================
# Test group 1 — pass_error_radius
# ===========================================================================

class TestPassErrorRadius:
    """Higher skill → smaller radius; longer distance → larger radius;
    more pressure → larger radius."""

    def test_higher_skill_gives_smaller_radius(self):
        skilled   = make_test_player(passing=90)
        unskilled = make_test_player(passing=20)
        distance = 20.0

        r_skilled   = pass_error_radius(skilled,   distance, 0, "short_pass")
        r_unskilled = pass_error_radius(unskilled, distance, 0, "short_pass")

        assert r_skilled < r_unskilled, (
            f"Skilled passer should have smaller error: {r_skilled:.3f} < {r_unskilled:.3f}"
        )

    def test_longer_distance_gives_larger_radius(self):
        passer = make_test_player(passing=70)

        r_short = pass_error_radius(passer, 10.0, 0, "short_pass")
        r_long  = pass_error_radius(passer, 40.0, 0, "short_pass")

        assert r_long > r_short, (
            f"Longer pass should have larger error: {r_long:.3f} > {r_short:.3f}"
        )

    def test_more_pressure_gives_larger_radius(self):
        passer   = make_test_player(passing=70)
        distance = 20.0

        r_no_pressure   = pass_error_radius(passer, distance, 0, "short_pass")
        r_with_pressure = pass_error_radius(passer, distance, 3, "short_pass")

        assert r_with_pressure > r_no_pressure, (
            f"Pressure should increase error: {r_with_pressure:.3f} > {r_no_pressure:.3f}"
        )

    def test_long_pass_noticeably_larger_than_short(self):
        """PASS_TYPE_ERROR_FACTOR ensures long > short at same skill/distance."""
        passer   = make_test_player(passing=70)
        distance = 25.0

        r_short = pass_error_radius(passer, distance, 0, "short_pass")
        r_long  = pass_error_radius(passer, distance, 0, "long_pass")

        # long_pass factor is > 1 so must be strictly larger
        assert r_long > r_short

    def test_zero_skill_uses_min_accuracy(self):
        """A 0-skill passer still returns a finite error (MIN_PASSING_ACCURACY floor)."""
        passer = make_test_player(passing=0)
        r = pass_error_radius(passer, 10.0, 0, "short_pass")
        assert r > 0.0
        # With min accuracy, factor = (1 - MIN_PASSING_ACCURACY)
        expected = 10.0 * (1.0 - cfg.MIN_PASSING_ACCURACY)
        assert r == pytest.approx(expected, rel=1e-6)

    def test_radius_is_non_negative(self):
        passer = make_test_player(passing=100)
        r = pass_error_radius(passer, 15.0, 0, "short_pass")
        assert r >= 0.0


# ===========================================================================
# Test group 2 — resolve_pass_landing
# ===========================================================================

class TestResolvePassLanding:
    """Over 10 k samples:
    - Every landing point lies within the error radius.
    - Average landing distance from target is less for a skilled passer.
    """

    N_SAMPLES = 10_000

    def _sample_distances(self, passer: Player, target: Vec2, pass_type: str) -> list[float]:
        rng = random.Random(FIXED_SEED)
        distances = []
        for _ in range(self.N_SAMPLES):
            landing = resolve_pass_landing(passer, target, pass_type, 0, rng)
            distances.append(landing.distance_to(target))
        return distances

    def test_all_landings_within_error_radius(self):
        passer   = make_test_player(passing=50)
        target   = Vec2(70.0, 34.0)
        distance = passer.pos.distance_to(target)
        radius   = pass_error_radius(passer, distance, 0, "short_pass")

        rng = random.Random(FIXED_SEED)
        for _ in range(self.N_SAMPLES):
            landing = resolve_pass_landing(passer, target, "short_pass", 0, rng)
            dist_from_target = landing.distance_to(target)
            assert dist_from_target <= radius + 1e-9, (
                f"Landing {dist_from_target:.4f} m outside radius {radius:.4f} m"
            )

    def test_skilled_passer_lands_closer_on_average(self):
        target   = Vec2(70.0, 34.0)
        skilled   = make_test_player(id="s", pos=Vec2(52.5, 34.0), passing=90)
        unskilled = make_test_player(id="u", pos=Vec2(52.5, 34.0), passing=20)

        avg_skilled   = sum(self._sample_distances(skilled,   target, "short_pass")) / self.N_SAMPLES
        avg_unskilled = sum(self._sample_distances(unskilled, target, "short_pass")) / self.N_SAMPLES

        assert avg_skilled < avg_unskilled, (
            f"Skilled avg {avg_skilled:.3f} should be less than unskilled avg {avg_unskilled:.3f}"
        )

    def test_landing_distribution_is_centred(self):
        """Mean offset should be near zero (unbiased disk sampling)."""
        passer = make_test_player(passing=50)
        target = Vec2(70.0, 34.0)
        rng    = random.Random(FIXED_SEED)

        x_offsets = []
        y_offsets = []
        for _ in range(self.N_SAMPLES):
            landing = resolve_pass_landing(passer, target, "short_pass", 0, rng)
            x_offsets.append(landing.x - target.x)
            y_offsets.append(landing.y - target.y)

        mean_x = sum(x_offsets) / self.N_SAMPLES
        mean_y = sum(y_offsets) / self.N_SAMPLES

        # With 10 k samples the mean should be within ~5 % of the radius
        distance = passer.pos.distance_to(target)
        radius   = pass_error_radius(passer, distance, 0, "short_pass")
        tol      = radius * 0.10

        assert abs(mean_x) < tol, f"mean_x={mean_x:.4f} too far from 0"
        assert abs(mean_y) < tol, f"mean_y={mean_y:.4f} too far from 0"


# ===========================================================================
# Test group 3 — interception_chance
# ===========================================================================

class TestInterceptionChance:
    """Defender on the line beats one far away; 0 beyond reach;
    aerial/long pass lower than ground pass."""

    def _make_pass(self):
        """A horizontal pass from (10, 34) to (40, 34) through the centre."""
        return Vec2(10.0, 34.0), Vec2(40.0, 34.0)

    def test_on_line_beats_far_defender(self):
        start, end = self._make_pass()
        # Defender standing on the pass line
        on_line  = make_test_player(id="on",  pos=Vec2(25.0, 34.0), positioning=80)
        # Defender far away
        far_away = make_test_player(id="far", pos=Vec2(25.0, 50.0), positioning=80)

        chance_on  = interception_chance(on_line,  start, end, "short_pass")
        chance_far = interception_chance(far_away, start, end, "short_pass")

        assert chance_on > chance_far, (
            f"On-line {chance_on:.3f} should exceed far {chance_far:.3f}"
        )

    def test_zero_beyond_reach_radius(self):
        start, end = self._make_pass()
        far = make_test_player(pos=Vec2(25.0, 34.0 + cfg.INTERCEPT_REACH_RADIUS + 0.1))

        assert interception_chance(far, start, end, "short_pass") == pytest.approx(0.0)

    def test_aerial_pass_lower_than_ground(self):
        start, end = self._make_pass()
        # Defender right on the line
        defender = make_test_player(pos=Vec2(25.0, 34.0), positioning=80)

        ground_chance = interception_chance(defender, start, end, "short_pass")
        # long_pass simulates aerial reduction
        long_chance   = interception_chance(defender, start, end, "long_pass")

        assert long_chance < ground_chance, (
            f"Long/aerial {long_chance:.3f} should be less than ground {ground_chance:.3f}"
        )

    def test_chance_clamped_to_max(self):
        start, end = self._make_pass()
        # Perfect defender directly on the pass line
        defender = make_test_player(pos=Vec2(25.0, 34.0), positioning=100)
        chance = interception_chance(defender, start, end, "short_pass")
        assert chance <= cfg.MAX_INTERCEPT_CHANCE

    def test_chance_non_negative(self):
        start, end = self._make_pass()
        defender = make_test_player(pos=Vec2(25.0, 34.0), positioning=0)
        assert interception_chance(defender, start, end, "short_pass") >= 0.0

    def test_degenerate_pass_zero_length(self):
        """A zero-length pass should not raise."""
        point    = Vec2(25.0, 34.0)
        defender = make_test_player(pos=Vec2(25.0, 34.0))
        chance   = interception_chance(defender, point, point, "short_pass")
        assert 0.0 <= chance <= cfg.MAX_INTERCEPT_CHANCE


# ===========================================================================
# Test group 4 — ball_carry_loss_chance
# ===========================================================================

class TestBallCarryLossChance:
    """More pressure and lower ball_control increase loss chance;
    output stays within [0, CARRY_MAX_LOSS_CHANCE]."""

    def test_more_pressure_increases_chance(self):
        carrier = make_test_player(ball_control=60, energy=100.0)
        low  = ball_carry_loss_chance(carrier, nearby_opponents=0, is_sprinting=False)
        high = ball_carry_loss_chance(carrier, nearby_opponents=3, is_sprinting=False)
        assert high > low

    def test_lower_ball_control_increases_chance(self):
        skilled   = make_test_player(ball_control=90, energy=100.0)
        unskilled = make_test_player(ball_control=20, energy=100.0)

        chance_skilled   = ball_carry_loss_chance(skilled,   1, False)
        chance_unskilled = ball_carry_loss_chance(unskilled, 1, False)

        assert chance_unskilled > chance_skilled

    def test_sprinting_increases_chance(self):
        # ball_control=20 so the base formula stays positive and sprint penalty is visible
        carrier = make_test_player(ball_control=20, energy=100.0)
        no_sprint = ball_carry_loss_chance(carrier, 0, is_sprinting=False)
        sprinting = ball_carry_loss_chance(carrier, 0, is_sprinting=True)
        assert sprinting > no_sprint

    def test_low_energy_increases_chance(self):
        # ball_control=20 keeps the base value positive so fatigue penalty shows through
        fresh    = make_test_player(ball_control=20, energy=100.0)
        fatigued = make_test_player(ball_control=20, energy=cfg.CARRY_FATIGUE_THRESHOLD - 1.0)

        chance_fresh    = ball_carry_loss_chance(fresh,   0, False)
        chance_fatigued = ball_carry_loss_chance(fatigued, 0, False)

        assert chance_fatigued > chance_fresh

    def test_output_within_bounds(self):
        # Extreme high-pressure scenario
        carrier = make_test_player(ball_control=0, energy=0.0)
        chance  = ball_carry_loss_chance(carrier, nearby_opponents=10, is_sprinting=True)
        assert 0.0 <= chance <= cfg.CARRY_MAX_LOSS_CHANCE

    def test_output_non_negative_high_skill(self):
        # Very skilled player with no pressure — could go negative without clamp
        carrier = make_test_player(ball_control=100, energy=100.0)
        chance  = ball_carry_loss_chance(carrier, 0, False)
        assert chance >= 0.0


# ===========================================================================
# Test group 5 — resolve_loose_ball
# ===========================================================================

class TestResolveLooseBall:
    """Faster player wins when clearly closer; None when everyone out of reach;
    determinism check."""

    def _make_ball(self, pos: Vec2, is_aerial: bool = False) -> Ball:
        return Ball(pos=pos, state=BallState.LOOSE, is_aerial=is_aerial)

    def test_faster_clearly_closer_wins(self):
        ball    = self._make_ball(Vec2(50.0, 34.0))
        fast    = make_test_player(id="fast",  pos=Vec2(52.0, 34.0), speed=90, energy=100.0)
        slow    = make_test_player(id="slow",  pos=Vec2(48.0, 34.0), speed=20, energy=100.0)

        rng    = random.Random(FIXED_SEED)
        winner = resolve_loose_ball(ball, [fast, slow], rng)
        assert winner == "fast"

    def test_clearly_closer_wins_regardless_of_speed(self):
        """Player 1 m away always beats player 10 m away even if slower."""
        ball    = self._make_ball(Vec2(50.0, 34.0))
        close   = make_test_player(id="close", pos=Vec2(51.0, 34.0), speed=40, energy=100.0)
        distant = make_test_player(id="far",   pos=Vec2(60.0, 34.0), speed=99, energy=100.0)

        rng    = random.Random(FIXED_SEED)
        winner = resolve_loose_ball(ball, [close, distant], rng)
        assert winner == "close"

    def test_returns_none_when_all_out_of_reach(self):
        ball   = self._make_ball(Vec2(50.0, 34.0))
        far    = make_test_player(id="far", pos=Vec2(50.0 + cfg.LOOSE_BALL_MAX_REACH + 1.0, 34.0))

        rng    = random.Random(FIXED_SEED)
        winner = resolve_loose_ball(ball, [far], rng)
        assert winner is None

    def test_returns_none_with_empty_player_list(self):
        ball   = self._make_ball(Vec2(50.0, 34.0))
        rng    = random.Random(FIXED_SEED)
        winner = resolve_loose_ball(ball, [], rng)
        assert winner is None

    def test_single_player_wins(self):
        ball   = self._make_ball(Vec2(50.0, 34.0))
        player = make_test_player(id="only", pos=Vec2(52.0, 34.0))
        rng    = random.Random(FIXED_SEED)
        winner = resolve_loose_ball(ball, [player], rng)
        assert winner == "only"

    def test_determinism_same_seed_same_result(self):
        """Two calls with the same seed must return the same winner."""
        ball  = self._make_ball(Vec2(50.0, 34.0))
        # Two players close enough to contest
        p1 = make_test_player(id="p1", pos=Vec2(50.5, 34.0), speed=60, energy=100.0)
        p2 = make_test_player(id="p2", pos=Vec2(50.6, 34.0), speed=60, energy=100.0)

        result_a = resolve_loose_ball(ball, [p1, p2], random.Random(99))
        result_b = resolve_loose_ball(ball, [p1, p2], random.Random(99))

        assert result_a == result_b, "Same seed must produce the same winner"

    def test_different_seeds_can_differ(self):
        """In a contested situation, different seeds may produce different winners.

        We test many seeds and expect at least two distinct outcomes, confirming
        the random factor actually influences the result.
        """
        ball  = self._make_ball(Vec2(50.0, 34.0))
        # Identical speed/distance — always contested
        p1 = make_test_player(id="p1", pos=Vec2(50.5, 34.0), speed=60, energy=100.0,
                               ball_control=50)
        p2 = make_test_player(id="p2", pos=Vec2(50.5, 34.0), speed=60, energy=100.0,
                               ball_control=50)

        outcomes = set()
        for seed in range(200):
            winner = resolve_loose_ball(ball, [p1, p2], random.Random(seed))
            if winner is not None:
                outcomes.add(winner)

        assert len(outcomes) == 2, (
            "With equal players and many seeds, both should win at least once"
        )

    def test_aerial_ball_uses_aerial_skill(self):
        """An aerial ball should factor in strength + aerial, not just ball_control."""
        ball    = self._make_ball(Vec2(50.0, 34.0), is_aerial=True)
        # p_aerial is good in the air but poor on ground
        p_aerial  = make_test_player(id="aerial", pos=Vec2(51.0, 34.0),
                                     speed=60, aerial=99, strength=99, ball_control=10,
                                     energy=100.0)
        # p_ground is good on ground but poor in the air
        p_ground  = make_test_player(id="ground", pos=Vec2(51.0, 34.0),
                                     speed=60, aerial=10, strength=10, ball_control=99,
                                     energy=100.0)

        aerial_wins = 0
        for seed in range(500):
            winner = resolve_loose_ball(ball, [p_aerial, p_ground], random.Random(seed))
            if winner == "aerial":
                aerial_wins += 1

        # Aerial specialist should win more than half the time
        assert aerial_wins > 300, (
            f"Aerial specialist won only {aerial_wins}/500 times"
        )
