"""engine/movement.py — Role-based auto-movement, step logic, and collision avoidance.

No Pygame or UI imports allowed here.
"""
from __future__ import annotations

import engine.config as cfg
from engine.formations import RoleData, from_pitch, get_role, to_pitch
from engine.models import Ball, Player, Team, Vec2
from engine.physics import clamp


def step_toward(
    player: Player,
    target: Vec2,
    dt: float,
    sprinting: bool = False,
) -> Vec2:
    """Return the new position after moving toward target for dt seconds.

    speed_mps = MIN_SPEED + (player.speed / 100) * (MAX_SPEED - MIN_SPEED)
    scaled by an energy factor, with a sprint multiplier. Never overshoots.
    """
    speed_mps = cfg.MIN_SPEED_MPS + (player.speed / 100.0) * (
        cfg.MAX_SPEED_MPS - cfg.MIN_SPEED_MPS
    )

    # Low energy slows a player down
    # At 100 energy: factor = 1.0. At 0 energy: factor = 0.5
    energy_factor = 0.5 + 0.5 * clamp(player.energy / 100.0, 0.0, 1.0)
    speed_mps *= energy_factor

    if sprinting:
        speed_mps *= cfg.SPRINT_MULTIPLIER

    max_dist = speed_mps * dt
    to_target = target - player.pos
    dist = to_target.length()

    if dist <= max_dist or dist == 0.0:
        return target

    return player.pos + to_target.normalized() * max_dist


def compute_target(
    player: Player,
    role: RoleData,
    team: Team | str,
    ball: Ball | Vec2,
    possession_team_id: str | None,
    tactic: cfg.TacticConfig | str,
    phase_blend: float | None = None,
) -> Vec2:
    """Compute role-based pitch target position (metres) for a player.

    Formula:
    phase_offset = attack_offset if team has ball else defence_offset (smooth blend)
    ball_pull = (ball_local - (0.5, 0.5)) * ball_shift
    target_local = anchor + phase_offset + ball_pull + (tactic.line_shift_x, 0)
    target_local.y = lerp(target_local.y, 0.5, tactic.compactness)
    GK: clamp x to near own goal.
    Then clamp target to within max_roam_m of anchor and inside pitch.
    """
    # 1. Resolve team side and team id
    if isinstance(team, str):
        team_side = team
        team_id = team
    else:
        team_id = team.id
        team_side = getattr(team, "side", "away" if team_id in ("away", "team_b") else "home")

    # 2. Resolve tactic config
    if isinstance(tactic, str):
        tactic_cfg = cfg.TACTICS.get(tactic, cfg.TACTICS["balanced"])
    else:
        tactic_cfg = tactic

    # 3. Resolve ball position and local normalized coordinate
    if isinstance(ball, Ball):
        ball_pos = ball.pos
    else:
        ball_pos = ball
    ball_local = from_pitch(ball_pos, team_side)

    # 4. Phase blend: 1.0 = attack, 0.0 = defence
    team_has_ball = (possession_team_id is not None and possession_team_id == team_id)
    if phase_blend is None:
        phase_blend = 1.0 if team_has_ball else 0.0

    aoff = role.attack_offset
    doff = role.defence_offset
    blended_offset_x = doff.x + (aoff.x - doff.x) * phase_blend
    blended_offset_y = doff.y + (aoff.y - doff.y) * phase_blend

    # 5. Ball pull
    ball_pull_x = (ball_local.x - 0.5) * role.ball_shift.x
    ball_pull_y = (ball_local.y - 0.5) * role.ball_shift.y

    # 6. Tactic shift (outfield only)
    is_gk = role.position.upper() == "GK"
    shift_x = 0.0 if is_gk else tactic_cfg.line_shift_x

    # 7. Local target
    target_local_x = role.anchor.x + blended_offset_x + ball_pull_x + shift_x
    target_local_y = role.anchor.y + blended_offset_y + ball_pull_y

    # Compactness: pull y toward 0.5
    target_local_y = target_local_y + (0.5 - target_local_y) * tactic_cfg.compactness

    # GK x clamping in local coords
    if is_gk:
        target_local_x = min(target_local_x, cfg.GK_MAX_X_NORM)
        target_local_x = max(0.0, target_local_x)

    # 8. Convert to pitch metres
    target_pitch = to_pitch(Vec2(target_local_x, target_local_y), team_side)

    # 9. Clamp to within max_roam_m of anchor in pitch metres
    anchor_pitch = to_pitch(role.anchor, team_side)
    delta = target_pitch - anchor_pitch
    if delta.length() > role.max_roam_m:
        target_pitch = anchor_pitch + delta.normalized() * role.max_roam_m

    # 10. Clamp to pitch boundaries
    return Vec2(
        clamp(target_pitch.x, 0.0, cfg.PITCH_WIDTH),
        clamp(target_pitch.y, 0.0, cfg.PITCH_HEIGHT),
    )


def find_pressers(
    team: Team,
    roles: list[RoleData],
    tactic: cfg.TacticConfig,
    opponent_carrier: Player | None,
) -> set[str]:
    """Return IDs of at most 2 nearest players eligible to auto-press."""
    if opponent_carrier is None:
        return set()

    candidates: list[tuple[float, str]] = []
    for player in team.players:
        # GK does not auto-press out
        role = get_role(roles, player.role_id)
        if role is None or role.position.upper() == "GK":
            continue
        eff_radius = role.press_radius_m * tactic.press_radius_mult
        if eff_radius <= 0:
            continue
        dist = player.pos.distance_to(opponent_carrier.pos)
        if dist <= eff_radius:
            candidates.append((dist, player.id))

    candidates.sort(key=lambda x: x[0])
    return {pid for _, pid in candidates[: cfg.MAX_PRESSERS_PER_TEAM]}


def apply_collision_avoidance(players: list[Player]) -> None:
    """Push same-team players apart if closer than MIN_TEAMMATE_SPACING."""
    n = len(players)
    for i in range(n):
        for j in range(i + 1, n):
            p1 = players[i]
            p2 = players[j]
            delta = p2.pos - p1.pos
            dist = delta.length()
            if 0.0 < dist < cfg.MIN_TEAMMATE_SPACING:
                overlap = (cfg.MIN_TEAMMATE_SPACING - dist) * 0.5
                push = delta.normalized() * overlap
                p1.pos = Vec2(
                    clamp(p1.pos.x - push.x, 0.0, cfg.PITCH_WIDTH),
                    clamp(p1.pos.y - push.y, 0.0, cfg.PITCH_HEIGHT),
                )
                p2.pos = Vec2(
                    clamp(p2.pos.x + push.x, 0.0, cfg.PITCH_WIDTH),
                    clamp(p2.pos.y + push.y, 0.0, cfg.PITCH_HEIGHT),
                )
