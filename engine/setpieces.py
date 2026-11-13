"""engine/setpieces.py — Set piece engine (Throw-in, Goal Kick, Corner, Free Kick, Penalty, Kickoff).

Set pieces are mini-turns resolved in one call from attacker and defender choices.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

import engine.config as cfg
from engine.actions import (
    interception_chance,
    pass_error_radius,
    resolve_loose_ball,
    resolve_pass_landing,
)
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
from engine.physics import clamp
from engine.state_machine import advance_phase, get_defending_goal_x, is_in_penalty_box, reset_to_kickoff


# ---------------------------------------------------------------------------
# Choice Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class ThrowInAttackChoice:
    taker_id: str | None = None
    target_player_id: str | None = None
    long_throw: bool = False


@dataclass
class ThrowInDefendChoice:
    marking: str = "loose"              # "tight" | "loose"


@dataclass
class GoalKickAttackChoice:
    kind: str = "short"                 # "short" | "long_to_zone" | "target_player"
    target_player_id: str | None = None
    zone: str | None = None             # "LEFT" | "CENTRE" | "RIGHT"


@dataclass
class GoalKickDefendChoice:
    press_high: bool = False


@dataclass
class CornerAttackChoice:
    taker_id: str | None = None
    delivery: str = "NEAR_POST"         # "NEAR_POST" | "FAR_POST" | "SHORT" | "EDGE_OF_BOX"
    box_runners: list[str] = field(default_factory=list) # up to 4 players


@dataclass
class CornerDefendChoice:
    marking: str = "ZONAL"              # "ZONAL" | "MAN" | "MIXED"
    near_post_man: bool = True
    counter_outlets: list[str] = field(default_factory=list) # 0 to 2 players


@dataclass
class FreeKickAttackChoice:
    taker_id: str | None = None
    kind: str = "DIRECT_SHOT"           # "DIRECT_SHOT" | "CROSS_TO_BOX" | "SHORT_PASS"
    target_player_id: str | None = None
    delivery: str | None = None         # "NEAR_POST" | "FAR_POST" if CROSS_TO_BOX


@dataclass
class FreeKickDefendChoice:
    wall_size: int = 3                  # 0 to 5 players
    keeper_side: str = "CENTRE"         # "LEFT" | "CENTRE" | "RIGHT" | "GUESS_NONE"


@dataclass
class PenaltyAttackChoice:
    shooter_id: str | None = None
    direction: str = "CENTRE"           # "LEFT" | "CENTRE" | "RIGHT"
    power: str = "PLACED"               # "PLACED" | "POWER"


@dataclass
class PenaltyDefendChoice:
    dive: str = "CENTRE"                # "LEFT" | "CENTRE" | "RIGHT" | "STAY"


@dataclass
class SetPieceResult:
    events: list[Event]
    ball_pos: Vec2
    ball_state: BallState
    next_phase: GamePhase
    player_positions: dict[str, Vec2]


# ---------------------------------------------------------------------------
# Helper positioning functions
# ---------------------------------------------------------------------------

def _get_teams(state: MatchState) -> tuple[Team, Team]:
    """Return (attacking_team, defending_team) for the current set piece."""
    if state.restart_team_id == state.home_team.id:
        return state.home_team, state.away_team
    return state.away_team, state.home_team


def suggest_wall_size(distance_to_goal: float, angle_rad: float = 0.0) -> int:
    """Auto-suggest free-kick wall size (0 to 5) based on distance and angle."""
    if distance_to_goal > cfg.DIRECT_FK_MAX_DIST:
        return 0
    elif distance_to_goal > 26.0:
        return 2
    elif distance_to_goal > 21.0:
        return 3
    elif distance_to_goal > 16.0:
        return 4
    else:
        return 5


def place_players_for_setpiece(state: MatchState, setpiece_type: GamePhase) -> None:
    """Position all on-pitch players legally according to the set piece rules."""
    atk_team, def_team = _get_teams(state)
    target_goal_x = get_defending_goal_x(def_team.id, state)
    ball_pos = state.ball.pos if state.ball.pos is not None else Vec2(52.5, 34.0)

    if setpiece_type == GamePhase.THROW_IN:
        # Move teammates towards throw-in point, opponents nearby
        for p in atk_team.players:
            if p.pos.distance_to(ball_pos) > 25.0:
                p.pos = p.pos + (ball_pos - p.pos).normalized() * 8.0
        for p in def_team.players:
            if p.pos.distance_to(ball_pos) < 2.0:
                p.pos = ball_pos + (p.pos - ball_pos).normalized() * 2.5

    elif setpiece_type == GamePhase.GOAL_KICK:
        # GK in box with ball
        gk = next((p for p in atk_team.players if p.position.upper() == "GK"), atk_team.players[0] if atk_team.players else None)
        if gk:
            gk.pos = ball_pos
        # Defenders outside box unless high press is chosen
        for p in def_team.players:
            if is_in_penalty_box(p.pos, get_defending_goal_x(atk_team.id, state)):
                p.pos = Vec2(
                    cfg.PENALTY_BOX_DEPTH + 2.0 if get_defending_goal_x(atk_team.id, state) <= 0 else (cfg.PITCH_WIDTH - cfg.PENALTY_BOX_DEPTH - 2.0),
                    p.pos.y,
                )

    elif setpiece_type == GamePhase.CORNER:
        # Attacking box runners and defending markers in/near the penalty box
        box_center = Vec2(
            6.0 if target_goal_x <= 0 else (cfg.PITCH_WIDTH - 6.0),
            cfg.PITCH_HEIGHT / 2.0,
        )
        for i, p in enumerate(atk_team.players[:4]):
            p.pos = box_center + Vec2(1.5 * (i - 2), 2.0 * (i % 2))
        for i, p in enumerate(def_team.players[:6]):
            p.pos = box_center + Vec2(1.0 * (i - 3), 1.5 * (i % 2))

    elif setpiece_type == GamePhase.FREE_KICK:
        # Enforce 9.15m minimum distance for all defending players
        for p in def_team.players:
            d = p.pos.distance_to(ball_pos)
            if d < cfg.WALL_MIN_DIST:
                if d == 0.0:
                    p.pos = ball_pos + Vec2(cfg.WALL_MIN_DIST, 0.0)
                else:
                    p.pos = ball_pos + (p.pos - ball_pos).normalized() * (cfg.WALL_MIN_DIST + 0.1)

    elif setpiece_type == GamePhase.PENALTY:
        # Shooter at spot, keeper on line, everyone else outside box
        gk = next((p for p in def_team.players if p.position.upper() == "GK"), def_team.players[0] if def_team.players else None)
        if gk:
            gk.pos = Vec2(target_goal_x, cfg.PITCH_HEIGHT / 2.0)
        for p in atk_team.players + def_team.players:
            if gk and p.id == gk.id:
                continue
            if is_in_penalty_box(p.pos, target_goal_x):
                # Push outside box
                push_x = cfg.PENALTY_BOX_DEPTH + 1.0 if target_goal_x <= 0 else (cfg.PITCH_WIDTH - cfg.PENALTY_BOX_DEPTH - 1.0)
                p.pos = Vec2(push_x, p.pos.y)

    elif setpiece_type == GamePhase.KICKOFF:
        reset_to_kickoff(state, state.restart_team_id or state.home_team.id)


# ---------------------------------------------------------------------------
# 3.1 Throw-in Resolver
# ---------------------------------------------------------------------------

def resolve_throw_in(
    state: MatchState,
    atk_choice: ThrowInAttackChoice,
    def_choice: ThrowInDefendChoice,
    rng: random.Random,
) -> SetPieceResult:
    events: list[Event] = []
    atk_team, def_team = _get_teams(state)
    ball_pos = state.restart_pos or state.ball.pos

    # Select taker
    taker = None
    if atk_choice.taker_id:
        taker = next((p for p in atk_team.players if p.id == atk_choice.taker_id), None)
    if taker is None:
        # Nearest eligible outfield player
        outfield = [p for p in atk_team.players if p.position.upper() != "GK"]
        taker = min(outfield or atk_team.players, key=lambda p: p.pos.distance_to(ball_pos))

    taker.pos = ball_pos

    if atk_choice.long_throw:
        if taker.strength < cfg.LONG_THROW_MIN_STRENGTH:
            raise ValueError(
                f"Player {taker.name} has strength {taker.strength} < {cfg.LONG_THROW_MIN_STRENGTH}, long throw illegal"
            )
        # Aimed toward box
        target_goal_x = get_defending_goal_x(def_team.id, state)
        box_x = 12.0 if target_goal_x <= 0 else (cfg.PITCH_WIDTH - 12.0)
        target = Vec2(box_x, cfg.PITCH_HEIGHT / 2.0)
        pass_type = "long_pass"
        is_aerial = True
    else:
        # Short throw to teammate
        target_p = None
        if atk_choice.target_player_id:
            target_p = next((p for p in atk_team.players if p.id == atk_choice.target_player_id), None)
        if target_p is None:
            teammates = [p for p in atk_team.players if p.id != taker.id]
            target_p = min(teammates, key=lambda p: p.pos.distance_to(ball_pos))
        target = target_p.pos
        pass_type = "short_pass"
        is_aerial = False

    events.append(Event(type=EventType.PASS_STARTED, tick=0, player_ids=[taker.id], details={"kind": "throw_in"}))

    landing = resolve_pass_landing(taker, target, pass_type, 0, rng)
    landing = Vec2(clamp(landing.x, 0.5, cfg.PITCH_WIDTH - 0.5), clamp(landing.y, 0.5, cfg.PITCH_HEIGHT - 0.5))

    state.ball.pos = landing
    state.ball.state = BallState.LOOSE
    state.ball.intended_receiver_id = atk_choice.target_player_id
    state.ball.is_aerial = is_aerial
    state.ball.last_touch_team_id = atk_team.id

    # Interception check
    intercepted = False
    for opp in def_team.players:
        p_int = interception_chance(opp, ball_pos, landing, pass_type)
        if def_choice.marking == "tight":
            p_int = clamp(p_int + cfg.TIGHT_MARKING_INTERCEPT_BONUS, 0.0, cfg.MAX_INTERCEPT_CHANCE)
        if rng.random() < p_int:
            state.ball.state = BallState.CARRIED
            state.ball.carrier_id = opp.id
            state.ball.pos = opp.pos
            state.ball.last_touch_team_id = def_team.id
            events.append(Event(type=EventType.INTERCEPTED, tick=0, player_ids=[opp.id]))
            intercepted = True
            break

    if not intercepted:
        winner_id = resolve_loose_ball(state.ball, atk_team.players + def_team.players, rng)
        if winner_id:
            winner = next(p for p in atk_team.players + def_team.players if p.id == winner_id)
            state.ball.state = BallState.CARRIED
            state.ball.carrier_id = winner.id
            state.ball.pos = winner.pos
            state.ball.last_touch_team_id = winner.team_id
            events.append(Event(type=EventType.BALL_WON, tick=0, player_ids=[winner.id]))
            if winner.team_id == atk_team.id:
                events.append(Event(type=EventType.PASS_COMPLETED, tick=0, player_ids=[winner.id]))

    advance_phase(state, Event(type=EventType.PASS_STARTED, tick=0))
    all_players = atk_team.players + def_team.players
    return SetPieceResult(
        events=events,
        ball_pos=state.ball.pos,
        ball_state=state.ball.state,
        next_phase=state.game_phase,
        player_positions={p.id: p.pos for p in all_players},
    )


# ---------------------------------------------------------------------------
# 3.2 Goal Kick Resolver
# ---------------------------------------------------------------------------

def resolve_goal_kick(
    state: MatchState,
    atk_choice: GoalKickAttackChoice,
    def_choice: GoalKickDefendChoice,
    rng: random.Random,
) -> SetPieceResult:
    events: list[Event] = []
    atk_team, def_team = _get_teams(state)
    ball_pos = state.restart_pos or state.ball.pos

    gk = next((p for p in atk_team.players if p.position.upper() == "GK"), atk_team.players[0])
    gk.pos = ball_pos
    events.append(Event(type=EventType.PASS_STARTED, tick=0, player_ids=[gk.id], details={"kind": "goal_kick"}))

    target_goal_x = get_defending_goal_x(def_team.id, state)
    opp_half_x = 75.0 if target_goal_x > 50 else 30.0

    if atk_choice.kind == "short":
        # Pass to nearby defender
        defenders = [p for p in atk_team.players if p.id != gk.id and p.pos.distance_to(ball_pos) < 30.0]
        target_p = defenders[0] if defenders else atk_team.players[1]
        landing = resolve_pass_landing(gk, target_p.pos, "short_pass", 0, rng)
        is_aerial = False
        pass_type = "short_pass"
    elif atk_choice.kind == "long_to_zone":
        zone_y = 17.0 if atk_choice.zone == "LEFT" else (51.0 if atk_choice.zone == "RIGHT" else 34.0)
        target = Vec2(opp_half_x, zone_y)
        landing = resolve_pass_landing(gk, target, "long_pass", 0, rng)
        is_aerial = True
        pass_type = "long_pass"
    else:  # target_player
        target_p = next((p for p in atk_team.players if p.id == atk_choice.target_player_id), atk_team.players[-1])
        landing = resolve_pass_landing(gk, target_p.pos, "long_pass", 0, rng)
        is_aerial = True
        pass_type = "long_pass"

    landing = Vec2(clamp(landing.x, 1.0, cfg.PITCH_WIDTH - 1.0), clamp(landing.y, 1.0, cfg.PITCH_HEIGHT - 1.0))
    state.ball.pos = landing
    state.ball.state = BallState.LOOSE
    state.ball.is_aerial = is_aerial
    state.ball.last_touch_team_id = atk_team.id

    # Interception (high press boosts interception on short passes)
    intercepted = False
    if atk_choice.kind == "short" and def_choice.press_high:
        for opp in def_team.players:
            p_int = clamp(interception_chance(opp, ball_pos, landing, pass_type) + cfg.HIGH_PRESS_GK_INTERCEPT_BONUS, 0.0, cfg.MAX_INTERCEPT_CHANCE)
            if rng.random() < p_int:
                state.ball.state = BallState.CARRIED
                state.ball.carrier_id = opp.id
                state.ball.pos = opp.pos
                state.ball.last_touch_team_id = def_team.id
                events.append(Event(type=EventType.INTERCEPTED, tick=0, player_ids=[opp.id]))
                intercepted = True
                break

    if not intercepted:
        winner_id = resolve_loose_ball(state.ball, atk_team.players + def_team.players, rng)
        if winner_id:
            winner = next(p for p in atk_team.players + def_team.players if p.id == winner_id)
            state.ball.state = BallState.CARRIED
            state.ball.carrier_id = winner.id
            state.ball.pos = winner.pos
            state.ball.last_touch_team_id = winner.team_id
            events.append(Event(type=EventType.BALL_WON, tick=0, player_ids=[winner.id]))

    advance_phase(state, Event(type=EventType.PASS_STARTED, tick=0))
    all_players = atk_team.players + def_team.players
    return SetPieceResult(
        events=events,
        ball_pos=state.ball.pos,
        ball_state=state.ball.state,
        next_phase=state.game_phase,
        player_positions={p.id: p.pos for p in all_players},
    )


# ---------------------------------------------------------------------------
# 3.3 Corner Kick Resolver
# ---------------------------------------------------------------------------

def resolve_corner(
    state: MatchState,
    atk_choice: CornerAttackChoice,
    def_choice: CornerDefendChoice,
    rng: random.Random,
) -> SetPieceResult:
    events: list[Event] = []
    atk_team, def_team = _get_teams(state)
    ball_pos = state.restart_pos or state.ball.pos

    outfield = [p for p in atk_team.players if p.position.upper() != "GK"]
    taker = next((p for p in atk_team.players if p.id == atk_choice.taker_id), None)
    if taker is None:
        taker = max(outfield or atk_team.players, key=lambda p: p.passing)
    taker.pos = ball_pos
    events.append(Event(type=EventType.PASS_STARTED, tick=0, player_ids=[taker.id], details={"kind": "corner"}))

    target_goal_x = get_defending_goal_x(def_team.id, state)
    opp_goal_y = cfg.PITCH_HEIGHT / 2.0

    if atk_choice.delivery == "SHORT":
        # Short pass to teammate
        teammates = [p for p in atk_team.players if p.id != taker.id]
        receiver = min(teammates, key=lambda p: p.pos.distance_to(ball_pos))
        state.ball.pos = receiver.pos
        state.ball.state = BallState.CARRIED
        state.ball.carrier_id = receiver.id
        state.ball.last_touch_team_id = atk_team.id
        events.append(Event(type=EventType.PASS_COMPLETED, tick=0, player_ids=[receiver.id]))
        advance_phase(state, Event(type=EventType.PASS_STARTED, tick=0))
        all_players = atk_team.players + def_team.players
        return SetPieceResult(events, state.ball.pos, state.ball.state, state.game_phase, {p.id: p.pos for p in all_players})

    # Aerial Delivery
    if atk_choice.delivery == "NEAR_POST":
        target = Vec2(3.0 if target_goal_x <= 0 else (cfg.PITCH_WIDTH - 3.0), opp_goal_y - 4.0 if ball_pos.y < opp_goal_y else opp_goal_y + 4.0)
    elif atk_choice.delivery == "FAR_POST":
        target = Vec2(4.0 if target_goal_x <= 0 else (cfg.PITCH_WIDTH - 4.0), opp_goal_y + 4.0 if ball_pos.y < opp_goal_y else opp_goal_y - 4.0)
    else:  # EDGE_OF_BOX
        target = Vec2(16.0 if target_goal_x <= 0 else (cfg.PITCH_WIDTH - 16.0), opp_goal_y)

    landing = resolve_pass_landing(taker, target, "long_pass", 0, rng)
    landing = Vec2(clamp(landing.x, 0.0, cfg.PITCH_WIDTH), clamp(landing.y, 0.0, cfg.PITCH_HEIGHT))
    state.ball.pos = landing
    state.ball.state = BallState.LOOSE
    state.ball.is_aerial = True
    state.ball.last_touch_team_id = atk_team.id

    # Check small foul chance in box
    if rng.random() < cfg.CORNER_BOX_FOUL_CHANCE:
        # Foul by defender -> penalty; by attacker -> free kick
        is_def_foul = rng.random() < 0.5
        fouler = def_team.players[0] if is_def_foul else atk_team.players[0]
        victim = atk_team.players[0] if is_def_foul else def_team.players[0]
        foul_evt = Event(type=EventType.FOUL, tick=0, player_ids=[fouler.id, victim.id], details={"location": landing})
        events.append(foul_evt)
        advance_phase(state, foul_evt)
        all_players = atk_team.players + def_team.players
        return SetPieceResult(events, state.ball.pos, state.ball.state, state.game_phase, {p.id: p.pos for p in all_players})

    # Near post man block bonus
    if atk_choice.delivery == "NEAR_POST" and def_choice.near_post_man and rng.random() < cfg.NEAR_POST_BLOCK_BONUS:
        # Near post defender clears
        clearer = def_team.players[0]
        state.ball.pos = Vec2(cfg.PITCH_WIDTH / 2.0, landing.y)
        state.ball.state = BallState.LOOSE
        events.append(Event(type=EventType.INTERCEPTED, tick=0, player_ids=[clearer.id], details={"action": "near_post_clearance"}))
        advance_phase(state, Event(type=EventType.PASS_STARTED, tick=0))
        all_players = atk_team.players + def_team.players
        return SetPieceResult(events, state.ball.pos, state.ball.state, state.game_phase, {p.id: p.pos for p in all_players})

    # Aerial contest among runners and defenders
    atk_outfield = [p for p in atk_team.players if p.position.upper() != "GK"]
    def_outfield = [p for p in def_team.players if p.position.upper() != "GK"]
    runners = [p for p in atk_team.players if p.id in atk_choice.box_runners] or atk_outfield[:4]
    defenders = def_outfield[:5] or def_team.players[:5]

    def aerial_score(p: Player, is_attacker: bool) -> float:
        base = (
            p.aerial * cfg.CORNER_W_AERIAL
            + p.strength * cfg.CORNER_W_STRENGTH
            + p.positioning * cfg.CORNER_W_POSITIONING
        )
        if not is_attacker:
            if def_choice.marking == "ZONAL":
                base += 10.0
            elif def_choice.marking == "MAN":
                base += 8.0
        return base + rng.uniform(-15.0, 15.0)

    best_atk = max(runners, key=lambda p: aerial_score(p, True))
    best_def = max(defenders, key=lambda p: aerial_score(p, False))

    if aerial_score(best_atk, True) >= aerial_score(best_def, False):
        # Attacker wins -> Header shot
        shot_evt = Event(type=EventType.SHOT, tick=0, player_ids=[best_atk.id], details={"action": "header"})
        events.append(shot_evt)
        # GK Save check
        gk = next((p for p in def_team.players if p.position.upper() == "GK"), None)
        save_chance = clamp(
            cfg.GK_SAVE_BASE + (gk.positioning / 100.0) * cfg.GK_SAVE_SKILL_WEIGHT * 10.0 - cfg.HEADER_ACCURACY_PENALTY,
            0.15,
            0.85,
        ) if gk else 0.5
        if rng.random() > save_chance:
            # Goal!
            goal_evt = Event(type=EventType.GOAL, tick=0, player_ids=[best_atk.id], details={"team_id": atk_team.id})
            events.append(goal_evt)
            if atk_team.id == state.home_team.id:
                state.score = (state.score[0] + 1, state.score[1])
            else:
                state.score = (state.score[0], state.score[1] + 1)
            advance_phase(state, goal_evt)
        else:
            # Saved / Loose
            events.append(Event(type=EventType.SAVE, tick=0, player_ids=[gk.id if gk else "gk"]))
            state.ball.state = BallState.LOOSE
            state.ball.pos = Vec2(target_goal_x + (3.0 if target_goal_x <= 0 else -3.0), opp_goal_y)
            advance_phase(state, Event(type=EventType.PASS_STARTED, tick=0))
    else:
        # Defender clears
        clear_x = 45.0 if target_goal_x <= 0 else 60.0
        state.ball.pos = Vec2(clear_x, rng.uniform(10.0, 58.0))
        state.ball.state = BallState.LOOSE
        events.append(Event(type=EventType.BALL_WON, tick=0, player_ids=[best_def.id], details={"action": "clearance"}))
        advance_phase(state, Event(type=EventType.PASS_STARTED, tick=0))

    all_players = atk_team.players + def_team.players
    return SetPieceResult(events, state.ball.pos, state.ball.state, state.game_phase, {p.id: p.pos for p in all_players})


# ---------------------------------------------------------------------------
# 3.4 Free Kick Resolver
# ---------------------------------------------------------------------------

def resolve_free_kick(
    state: MatchState,
    atk_choice: FreeKickAttackChoice,
    def_choice: FreeKickDefendChoice,
    rng: random.Random,
) -> SetPieceResult:
    events: list[Event] = []
    atk_team, def_team = _get_teams(state)
    ball_pos = state.restart_pos or state.ball.pos

    target_goal_x = get_defending_goal_x(def_team.id, state)
    dist_to_goal = abs(ball_pos.x - target_goal_x)

    outfield = [p for p in atk_team.players if p.position.upper() != "GK"]
    taker = next((p for p in atk_team.players if p.id == atk_choice.taker_id), None)
    if taker is None:
        taker = max(outfield or atk_team.players, key=lambda p: p.finishing)
    taker.pos = ball_pos
    events.append(Event(type=EventType.PASS_STARTED, tick=0, player_ids=[taker.id], details={"kind": "free_kick"}))

    if atk_choice.kind == "DIRECT_SHOT":
        if dist_to_goal > cfg.DIRECT_FK_MAX_DIST:
            raise ValueError(
                f"Distance to goal {dist_to_goal:.1f}m > {cfg.DIRECT_FK_MAX_DIST}m, DIRECT_SHOT illegal"
            )

        events.append(Event(type=EventType.SHOT, tick=0, player_ids=[taker.id], details={"kind": "direct_free_kick"}))
        # Wall block check
        curve_skill = (taker.finishing + taker.passing) / 200.0
        block_chance = def_choice.wall_size * cfg.WALL_BLOCK_PER_PLAYER * (1.0 - curve_skill * 0.5)
        if rng.random() < block_chance:
            # Blocked by wall
            state.ball.pos = ball_pos + (Vec2(target_goal_x, cfg.PITCH_HEIGHT / 2.0) - ball_pos).normalized() * cfg.WALL_MIN_DIST
            state.ball.state = BallState.LOOSE
            events.append(Event(type=EventType.INTERCEPTED, tick=0, details={"action": "wall_block"}))
            advance_phase(state, Event(type=EventType.PASS_STARTED, tick=0))
            all_players = atk_team.players + def_team.players
            return SetPieceResult(events, state.ball.pos, state.ball.state, state.game_phase, {p.id: p.pos for p in all_players})

        # Shot accuracy
        accuracy = max(0.1, (taker.finishing * 0.7 + taker.passing * 0.3) / 100.0 - (dist_to_goal / 60.0))
        is_on_target = rng.random() < accuracy

        if is_on_target:
            gk = next((p for p in def_team.players if p.position.upper() == "GK"), None)
            shot_side = "LEFT" if rng.random() < 0.5 else "RIGHT"
            save_bonus = cfg.FK_KEEPER_SIDE_BONUS if def_choice.keeper_side == shot_side else 0.0
            save_chance = clamp(
                cfg.GK_SAVE_BASE + (gk.positioning / 100.0) * cfg.GK_SAVE_SKILL_WEIGHT * 10.0 + save_bonus,
                0.20,
                0.90,
            ) if gk else 0.5

            if rng.random() > save_chance:
                # Goal!
                goal_evt = Event(type=EventType.GOAL, tick=0, player_ids=[taker.id], details={"team_id": atk_team.id})
                events.append(goal_evt)
                if atk_team.id == state.home_team.id:
                    state.score = (state.score[0] + 1, state.score[1])
                else:
                    state.score = (state.score[0], state.score[1] + 1)
                advance_phase(state, goal_evt)
            else:
                # Saved
                events.append(Event(type=EventType.SAVE, tick=0, player_ids=[gk.id if gk else "gk"]))
                state.ball.state = BallState.LOOSE
                state.ball.pos = Vec2(target_goal_x + (2.0 if target_goal_x <= 0 else -2.0), cfg.PITCH_HEIGHT / 2.0)
                advance_phase(state, Event(type=EventType.PASS_STARTED, tick=0))
        else:
            # Miss
            state.ball.pos = Vec2(target_goal_x, cfg.PITCH_HEIGHT / 2.0 + rng.uniform(-10.0, 10.0))
            state.ball.state = BallState.LOOSE
            out_evt = Event(type=EventType.BALL_OUT, tick=0, details={"last_touch_team_id": atk_team.id})
            events.append(out_evt)
            advance_phase(state, out_evt)

    elif atk_choice.kind == "CROSS_TO_BOX":
        # Resolve as corner
        corner_choice = CornerAttackChoice(taker_id=taker.id, delivery=atk_choice.delivery or "NEAR_POST")
        corner_def = CornerDefendChoice()
        return resolve_corner(state, corner_choice, corner_def, rng)

    else:  # SHORT_PASS
        teammates = [p for p in atk_team.players if p.id != taker.id]
        receiver = min(teammates, key=lambda p: p.pos.distance_to(ball_pos))
        landing = resolve_pass_landing(taker, receiver.pos, "short_pass", 0, rng)
        state.ball.pos = landing
        state.ball.state = BallState.CARRIED
        state.ball.carrier_id = receiver.id
        state.ball.last_touch_team_id = atk_team.id
        events.append(Event(type=EventType.PASS_COMPLETED, tick=0, player_ids=[receiver.id]))
        advance_phase(state, Event(type=EventType.PASS_STARTED, tick=0))

    all_players = atk_team.players + def_team.players
    return SetPieceResult(events, state.ball.pos, state.ball.state, state.game_phase, {p.id: p.pos for p in all_players})


# ---------------------------------------------------------------------------
# 3.5 Penalty Resolver
# ---------------------------------------------------------------------------

def resolve_penalty(
    state: MatchState,
    atk_choice: PenaltyAttackChoice,
    def_choice: PenaltyDefendChoice,
    rng: random.Random,
) -> SetPieceResult:
    events: list[Event] = []
    atk_team, def_team = _get_teams(state)
    target_goal_x = get_defending_goal_x(def_team.id, state)

    # Shooter selection: default best finishing
    shooter = None
    if atk_choice.shooter_id:
        shooter = next((p for p in atk_team.players if p.id == atk_choice.shooter_id), None)
    if shooter is None:
        shooter = max(atk_team.players, key=lambda p: p.finishing)

    gk = next((p for p in def_team.players if p.position.upper() == "GK"), def_team.players[0])

    events.append(Event(type=EventType.SHOT, tick=0, player_ids=[shooter.id], details={"kind": "penalty"}))

    # 1. Miss roll
    miss_chance = cfg.BASE_PEN_MISS - shooter.finishing * cfg.PEN_FINISHING_W
    if atk_choice.power == "POWER":
        miss_chance += cfg.POWER_MISS_PENALTY
    miss_chance = clamp(miss_chance, 0.02, 0.50)

    if rng.random() < miss_chance:
        # Off target miss
        state.ball.pos = Vec2(target_goal_x, cfg.PITCH_HEIGHT / 2.0 + (10.0 if atk_choice.direction == "RIGHT" else -10.0))
        state.ball.state = BallState.LOOSE
        out_evt = Event(type=EventType.BALL_OUT, tick=0, details={"last_touch_team_id": atk_team.id})
        events.append(out_evt)
        advance_phase(state, out_evt)
        all_players = atk_team.players + def_team.players
        return SetPieceResult(events, state.ball.pos, state.ball.state, state.game_phase, {p.id: p.pos for p in all_players})

    # 2. Shot on target — check keeper save
    if def_choice.dive == atk_choice.direction:
        # Keeper guessed direction
        save_chance = cfg.BASE_PEN_SAVE + gk.positioning * cfg.PEN_GK_POSITIONING_W
        if atk_choice.power == "POWER":
            save_chance -= cfg.POWER_SAVE_REDUCTION
        save_chance = clamp(save_chance, 0.15, 0.85)
    else:
        # Wrong way dive
        save_chance = cfg.PEN_UNLUCKY_SAVE_CHANCE

    if rng.random() < save_chance:
        # Saved!
        events.append(Event(type=EventType.SAVE, tick=0, player_ids=[gk.id, shooter.id]))
        # Rebound loose in box
        rebound_x = target_goal_x + (5.0 if target_goal_x <= 0 else -5.0)
        state.ball.pos = Vec2(rebound_x, cfg.PITCH_HEIGHT / 2.0 + rng.uniform(-3.0, 3.0))
        state.ball.state = BallState.LOOSE
        state.ball.carrier_id = None
        winner_id = resolve_loose_ball(state.ball, atk_team.players + def_team.players, rng)
        if winner_id:
            winner = next(p for p in atk_team.players + def_team.players if p.id == winner_id)
            state.ball.state = BallState.CARRIED
            state.ball.carrier_id = winner.id
            state.ball.pos = winner.pos
            state.ball.last_touch_team_id = winner.team_id
            events.append(Event(type=EventType.BALL_WON, tick=0, player_ids=[winner.id]))

        advance_phase(state, Event(type=EventType.SAVE, tick=0))
    else:
        # Goal!
        goal_evt = Event(type=EventType.GOAL, tick=0, player_ids=[shooter.id], details={"team_id": atk_team.id})
        events.append(goal_evt)
        if atk_team.id == state.home_team.id:
            state.score = (state.score[0] + 1, state.score[1])
        else:
            state.score = (state.score[0], state.score[1] + 1)
        advance_phase(state, goal_evt)

    all_players = atk_team.players + def_team.players
    return SetPieceResult(events, state.ball.pos, state.ball.state, state.game_phase, {p.id: p.pos for p in all_players})


# ---------------------------------------------------------------------------
# 3.6 Kickoff Resolver
# ---------------------------------------------------------------------------

def resolve_kickoff(state: MatchState) -> SetPieceResult:
    events: list[Event] = []
    restart_team_id = state.restart_team_id or state.home_team.id
    reset_to_kickoff(state, restart_team_id)

    # Transition to PLAYING
    events.append(Event(type=EventType.PASS_STARTED, tick=0, details={"action": "kickoff"}))
    advance_phase(state, events[-1])

    all_players = state.home_team.players + state.away_team.players
    return SetPieceResult(
        events=events,
        ball_pos=state.ball.pos,
        ball_state=state.ball.state,
        next_phase=state.game_phase,
        player_positions={p.id: p.pos for p in all_players},
    )
