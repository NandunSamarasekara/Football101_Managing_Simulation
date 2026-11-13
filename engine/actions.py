"""engine/actions.py — Pass, carry, and loose-ball resolution.

All functions are pure (no global state mutations) and accept an injected
`rng: random.Random` for determinism.  No Pygame or UI imports are allowed.

Public API
----------
pass_error_radius(passer, distance, pressure_count) -> float
resolve_pass_landing(passer, target, pass_type, defenders_nearby, rng) -> Vec2
interception_chance(defender, pass_start, pass_end, pass_type) -> float
ball_carry_loss_chance(carrier, nearby_opponents, is_sprinting) -> float
resolve_loose_ball(ball, players, rng) -> str | None
"""
from __future__ import annotations

import math
import random
from typing import Sequence

import engine.config as cfg
from engine.models import Ball, BallState, Player, Vec2
from engine.physics import clamp, point_to_segment_distance


# ---------------------------------------------------------------------------
# 3.1  pass_error_radius
# ---------------------------------------------------------------------------

def pass_error_radius(
    passer: Player,
    distance: float,
    pressure_count: int,
    pass_type: str = "short_pass",
) -> float:
    """Return the radius (metres) of the error circle around the intended target.

    Parameters
    ----------
    passer:
        The player making the pass.
    distance:
        Distance in metres from passer to intended target.
    pressure_count:
        Number of defenders within pressuring distance of the passer.
    pass_type:
        ``"short_pass"`` or ``"long_pass"``.  Long passes always produce a
        noticeably larger error than short passes at the same skill/distance
        because ``PASS_TYPE_ERROR_FACTOR["long_pass"]`` > 1.

    Returns
    -------
    float
        Error radius ≥ 0.  Higher skill → smaller radius.
    """
    # Accuracy: skill fraction clamped so it never reaches 1.0 (which would
    # give zero error — unrealistic).
    accuracy = max(cfg.MIN_PASSING_ACCURACY, passer.passing / 100.0)

    pressure_factor = 1.0 + pressure_count * cfg.PRESSURE_ERROR_PER_DEFENDER
    type_factor = cfg.PASS_TYPE_ERROR_FACTOR.get(pass_type, 1.0)

    return distance * (1.0 - accuracy) * pressure_factor * type_factor


# ---------------------------------------------------------------------------
# 3.2  resolve_pass_landing
# ---------------------------------------------------------------------------

def resolve_pass_landing(
    passer: Player,
    target: Vec2,
    pass_type: str,
    defenders_nearby: int,
    rng: random.Random,
) -> Vec2:
    """Return the actual landing point of a pass.

    Samples uniformly inside the error circle (√r for uniform area):

        r_actual = error_radius * sqrt(U[0,1])
        θ        = U[0, 2π)
    """
    distance = passer.pos.distance_to(target)
    radius = pass_error_radius(passer, distance, defenders_nearby, pass_type)

    # Uniform disk sampling
    r = radius * math.sqrt(rng.random())
    theta = rng.uniform(0.0, 2.0 * math.pi)

    offset = Vec2(r * math.cos(theta), r * math.sin(theta))
    return target + offset


# ---------------------------------------------------------------------------
# 3.3  interception_chance
# ---------------------------------------------------------------------------

def interception_chance(
    defender: Player,
    pass_start: Vec2,
    pass_end: Vec2,
    pass_type: str = "short_pass",
) -> float:
    """Return the probability [0, MAX_INTERCEPT_CHANCE] that *defender* intercepts.

    Algorithm
    ---------
    1. Compute the defender's perpendicular distance to the pass segment.
    2. If > INTERCEPT_REACH_RADIUS → return 0.
    3. Otherwise build a base chance from:
       - positioning component: (positioning / 100) * INTERCEPT_POSITIONING_WEIGHT
       - closeness component:   (1 - dist/reach) * INTERCEPT_CLOSENESS_WEIGHT
    4. Apply a reduction factor for aerial / long passes.
    5. Clamp to [0, MAX_INTERCEPT_CHANCE].
    """
    dist = point_to_segment_distance(defender.pos, pass_start, pass_end)

    if dist > cfg.INTERCEPT_REACH_RADIUS:
        return 0.0

    closeness = 1.0 - (dist / cfg.INTERCEPT_REACH_RADIUS)  # 1 when on the line, 0 at edge

    positioning_component = (defender.positioning / 100.0) * cfg.INTERCEPT_POSITIONING_WEIGHT
    closeness_component   = closeness * cfg.INTERCEPT_CLOSENESS_WEIGHT

    base_chance = positioning_component + closeness_component

    # Aerial / long passes are harder to intercept on the ground
    if pass_type == "long_pass":
        base_chance *= cfg.LONG_PASS_INTERCEPT_REDUCTION
    # An aerial flag on the ball (or explicit aerial pass type) reduces further
    if "aerial" in pass_type:
        base_chance *= cfg.AERIAL_INTERCEPT_REDUCTION

    return clamp(base_chance, 0.0, cfg.MAX_INTERCEPT_CHANCE)


# ---------------------------------------------------------------------------
# 3.4  ball_carry_loss_chance
# ---------------------------------------------------------------------------

def ball_carry_loss_chance(
    carrier: Player,
    nearby_opponents: int,
    is_sprinting: bool,
) -> float:
    """Return the probability [0, CARRY_MAX_LOSS_CHANCE] that the carrier loses the ball.

    Formula
    -------
        loss = base
             + nearby_opponents * CARRY_PRESSURE_PENALTY
             + (CARRY_SPRINT_PENALTY if sprinting)
             + (CARRY_FATIGUE_PENALTY if energy < CARRY_FATIGUE_THRESHOLD)
             - carrier.ball_control * CARRY_BALL_CONTROL_REDUCTION
    """
    loss = cfg.CARRY_BASE_LOSS_CHANCE
    loss += nearby_opponents * cfg.CARRY_PRESSURE_PENALTY
    if is_sprinting:
        loss += cfg.CARRY_SPRINT_PENALTY
    if carrier.energy < cfg.CARRY_FATIGUE_THRESHOLD:
        loss += cfg.CARRY_FATIGUE_PENALTY
    loss -= carrier.ball_control * cfg.CARRY_BALL_CONTROL_REDUCTION

    return clamp(loss, 0.0, cfg.CARRY_MAX_LOSS_CHANCE)


# ---------------------------------------------------------------------------
# 3.5  resolve_loose_ball
# ---------------------------------------------------------------------------

def resolve_loose_ball(
    ball: Ball,
    players: Sequence[Player],
    rng: random.Random,
) -> str | None:
    """Return the id of the player who wins the loose ball, or None.

    Algorithm
    ---------
    1. Filter to players within LOOSE_BALL_MAX_REACH.
    2. For each, compute reach_time = distance / effective_speed
       where effective_speed = max(speed * (energy / 100), MIN_EFFECTIVE_SPEED).
    3. Sort ascending by reach_time.
    4. If the fastest and second-fastest are within CONTEST_TIME_MARGIN,
       hold a weighted contest (strength + aerial for aerial balls,
       ball_control otherwise) with a random factor.
    5. Otherwise the fastest wins outright.
    6. If nobody is in range, return None.
    """
    candidates: list[tuple[float, Player]] = []  # (reach_time, player)

    for player in players:
        dist = ball.pos.distance_to(player.pos)
        if ball.intended_receiver_id and player.id == ball.intended_receiver_id:
            dist = max(0.0, dist - cfg.RECEIVER_PROXIMITY_BONUS)
        if dist > cfg.LOOSE_BALL_MAX_REACH:
            continue
        effective_speed = max(
            player.speed * (player.energy / 100.0),
            cfg.MIN_EFFECTIVE_SPEED,
        )
        reach_time = dist / effective_speed
        candidates.append((reach_time, player))

    if not candidates:
        return None

    # Sort by reach time (ascending)
    candidates.sort(key=lambda x: x[0])

    winner_time, winner = candidates[0]

    if len(candidates) == 1:
        return winner.id

    second_time, second = candidates[1]

    if second_time - winner_time <= cfg.CONTEST_TIME_MARGIN:
        # Contested — weighted score + random factor
        def contest_score(p: Player) -> float:
            if ball.is_aerial:
                skill = float(p.strength + p.aerial)
            else:
                skill = float(p.ball_control)
            if ball.intended_receiver_id and p.id == ball.intended_receiver_id:
                skill += 100.0
            random_component = rng.random() * cfg.LOOSE_BALL_CONTEST_RANDOM_WEIGHT
            deterministic    = (skill / 200.0) * (1.0 - cfg.LOOSE_BALL_CONTEST_RANDOM_WEIGHT)
            return deterministic + random_component

        scores = {winner.id: contest_score(winner), second.id: contest_score(second)}
        return max(scores, key=lambda k: scores[k])

    return winner.id
