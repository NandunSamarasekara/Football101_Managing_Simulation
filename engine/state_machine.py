"""engine/state_machine.py — Game phase state machine, transitions, and match clock.

Controls all transitions between match phases (KICKOFF, PLAYING, set pieces, FULL_TIME).
"""
from __future__ import annotations

from typing import Any

import engine.config as cfg
from engine.formations import load_formation, place_team
from engine.models import Ball, BallState, Event, EventType, GamePhase, MatchState, Vec2


class IllegalTransitionError(ValueError):
    """Raised when an invalid phase transition is attempted."""
    pass


def is_in_penalty_box(pos: Vec2, defending_goal_x: float) -> bool:
    """Return True if pos is inside the penalty box defending the goal at defending_goal_x."""
    if not (cfg.PENALTY_BOX_Y_MIN <= pos.y <= cfg.PENALTY_BOX_Y_MAX):
        return False
    if defending_goal_x <= 0.0:
        return 0.0 <= pos.x <= cfg.PENALTY_BOX_DEPTH
    else:
        return (cfg.PITCH_WIDTH - cfg.PENALTY_BOX_DEPTH) <= pos.x <= cfg.PITCH_WIDTH


def get_defending_goal_x(team_id: str, state: MatchState) -> float:
    """Return the x-coordinate (0.0 or 105.0) of the goal the given team is defending."""
    is_home = (team_id == state.home_team.id)
    if state.home_attacks_positive_x:
        # Home defends 0, away defends 105
        return 0.0 if is_home else cfg.PITCH_WIDTH
    else:
        # Home defends 105, away defends 0
        return cfg.PITCH_WIDTH if is_home else 0.0


def reset_to_kickoff(state: MatchState, restart_team_id: str) -> None:
    """Reset ball to center spot and players to their half formation anchors."""
    state.ball.pos = Vec2(cfg.PITCH_WIDTH / 2.0, cfg.PITCH_HEIGHT / 2.0)
    state.ball.velocity = Vec2(0.0, 0.0)
    state.ball.state = BallState.CARRIED
    state.ball.target = None
    state.ball.intended_receiver_id = None
    state.ball.last_touch_team_id = restart_team_id

    # Place teams
    home_side = "home" if state.home_attacks_positive_x else "away"
    away_side = "away" if state.home_attacks_positive_x else "home"

    home_roles = load_formation(state.home_team.formation_name)
    away_roles = load_formation(state.away_team.formation_name)
    place_team(state.home_team, home_roles, home_side)
    place_team(state.away_team, away_roles, away_side)

    # Carrier is ST of restart team
    restart_team = state.home_team if restart_team_id == state.home_team.id else state.away_team
    st = next((p for p in restart_team.players if p.role_id == "st"), restart_team.players[0] if restart_team.players else None)
    if st:
        st.pos = state.ball.pos
        state.ball.carrier_id = st.id
    else:
        state.ball.state = BallState.LOOSE
        state.ball.carrier_id = None

    state.restart_team_id = restart_team_id
    state.restart_pos = state.ball.pos
    state.possession_team_id = restart_team_id


def _transition_ball_out(state: MatchState, event: Event) -> GamePhase:
    last_touch_team = event.details.get("last_touch_team_id") or state.ball.last_touch_team_id or state.home_team.id
    ball_pos = event.details.get("pos") or state.ball.pos
    bx, by = ball_pos.x, ball_pos.y

    # Determine other team
    other_team_id = state.away_team.id if last_touch_team == state.home_team.id else state.home_team.id

    # The ball is dead: drop any in-flight pass metadata.
    state.ball.velocity = Vec2(0.0, 0.0)
    state.ball.target = None
    state.ball.intended_receiver_id = None
    state.ball.is_aerial = False

    # Sideline exit (Throw-in)
    if by <= 0.0 or by >= cfg.PITCH_HEIGHT:
        state.game_phase = GamePhase.THROW_IN
        state.restart_team_id = other_team_id
        state.restart_pos = Vec2(max(0.0, min(cfg.PITCH_WIDTH, bx)), 0.0 if by <= 0.0 else cfg.PITCH_HEIGHT)
        state.restart_reason = "throw_in"
        state.ball.pos = state.restart_pos
        state.ball.state = BallState.LOOSE
        state.ball.carrier_id = None
        return GamePhase.THROW_IN

    # Goal line exit (Corner or Goal Kick)
    goal_line_x = 0.0 if bx <= 0.0 else cfg.PITCH_WIDTH
    defending_team_id = state.home_team.id if get_defending_goal_x(state.home_team.id, state) == goal_line_x else state.away_team.id
    attacking_team_id = state.away_team.id if defending_team_id == state.home_team.id else state.home_team.id

    if last_touch_team == defending_team_id:
        # Defending team touched last -> Corner for attackers
        state.game_phase = GamePhase.CORNER
        state.restart_team_id = attacking_team_id
        corner_y = 0.0 if by < (cfg.PITCH_HEIGHT / 2.0) else cfg.PITCH_HEIGHT
        state.restart_pos = Vec2(goal_line_x, corner_y)
        state.restart_reason = "corner"
        state.ball.pos = state.restart_pos
        state.ball.state = BallState.LOOSE
        state.ball.carrier_id = None
        return GamePhase.CORNER
    else:
        # Attacking team touched last -> Goal Kick for defenders
        state.game_phase = GamePhase.GOAL_KICK
        state.restart_team_id = defending_team_id
        gk_x = 5.5 if goal_line_x == 0.0 else (cfg.PITCH_WIDTH - 5.5)
        state.restart_pos = Vec2(gk_x, cfg.PITCH_HEIGHT / 2.0)
        state.restart_reason = "goal_kick"
        state.ball.pos = state.restart_pos
        state.ball.state = BallState.LOOSE
        state.ball.carrier_id = None
        return GamePhase.GOAL_KICK


def _transition_foul(state: MatchState, event: Event) -> GamePhase:
    foul_loc = event.details.get("location") or state.ball.pos
    fouler_id = event.player_ids[0] if event.player_ids else None

    # Determine fouler team
    fouler_team_id: str
    if fouler_id:
        is_home_fouler = any(p.id == fouler_id for p in state.home_team.players)
        fouler_team_id = state.home_team.id if is_home_fouler else state.away_team.id
    else:
        fouler_team_id = state.away_team.id

    victim_team_id = state.away_team.id if fouler_team_id == state.home_team.id else state.home_team.id
    defending_goal_x = get_defending_goal_x(fouler_team_id, state)

    # Check if inside fouler's defending penalty box
    if is_in_penalty_box(foul_loc, defending_goal_x):
        # Penalty!
        state.game_phase = GamePhase.PENALTY
        state.restart_team_id = victim_team_id
        pen_spot_x = cfg.PENALTY_SPOT_DIST if defending_goal_x <= 0.0 else (cfg.PITCH_WIDTH - cfg.PENALTY_SPOT_DIST)
        state.restart_pos = Vec2(pen_spot_x, cfg.PITCH_HEIGHT / 2.0)
        state.restart_reason = "penalty"
        state.ball.pos = state.restart_pos
        state.ball.state = BallState.LOOSE
        state.ball.carrier_id = None
        return GamePhase.PENALTY
    else:
        # Free kick
        state.game_phase = GamePhase.FREE_KICK
        state.restart_team_id = victim_team_id
        state.restart_pos = foul_loc
        state.restart_reason = "free_kick"
        state.ball.pos = foul_loc
        state.ball.state = BallState.LOOSE
        state.ball.carrier_id = None
        return GamePhase.FREE_KICK


def advance_phase(state: MatchState, trigger_event: Event) -> MatchState:
    """The central transition function for the game state machine.

    Parameters
    ----------
    state:
        The current MatchState, mutated and returned.
    trigger_event:
        The event that causes the state change.
    """
    cur_phase = state.game_phase
    ev_type = trigger_event.type

    # Transitions from PLAYING
    if cur_phase == GamePhase.PLAYING:
        if ev_type == EventType.BALL_OUT:
            _transition_ball_out(state, trigger_event)
            return state
        elif ev_type == EventType.FOUL:
            _transition_foul(state, trigger_event)
            return state
        elif ev_type == EventType.GOAL:
            scoring_team_id = trigger_event.details.get("team_id") or state.possession_team_id or state.home_team.id
            conceding_team_id = state.away_team.id if scoring_team_id == state.home_team.id else state.home_team.id
            state.game_phase = GamePhase.KICKOFF
            state.restart_reason = "goal"
            reset_to_kickoff(state, conceding_team_id)
            return state
        elif ev_type == EventType.HALF_TIME:
            state.game_phase = GamePhase.KICKOFF
            state.half = 2
            state.home_attacks_positive_x = not state.home_attacks_positive_x
            state.restart_reason = "half_time"
            # Second half: away team kicks off (or whoever didn't kick off 1st half)
            reset_to_kickoff(state, state.away_team.id)
            return state
        elif ev_type == EventType.FULL_TIME:
            state.game_phase = GamePhase.FULL_TIME
            state.restart_reason = "full_time"
            state.ball.state = BallState.LOOSE
            state.ball.carrier_id = None
            return state

    # Transitions from KICKOFF
    elif cur_phase == GamePhase.KICKOFF:
        if ev_type in (EventType.PASS_STARTED, EventType.BALL_WON, EventType.CARRY_LOST):
            state.game_phase = GamePhase.PLAYING
            return state

    # Transitions from Set Pieces (after resolution)
    elif cur_phase in (GamePhase.THROW_IN, GamePhase.GOAL_KICK, GamePhase.CORNER, GamePhase.FREE_KICK, GamePhase.PENALTY):
        if ev_type in (EventType.PASS_STARTED, EventType.BALL_WON, EventType.SAVE, EventType.BALL_LOOSE):
            state.game_phase = GamePhase.PLAYING
            return state
        elif ev_type == EventType.GOAL:
            scoring_team_id = trigger_event.details.get("team_id") or state.restart_team_id or state.home_team.id
            conceding_team_id = state.away_team.id if scoring_team_id == state.home_team.id else state.home_team.id
            state.game_phase = GamePhase.KICKOFF
            state.restart_reason = "goal"
            reset_to_kickoff(state, conceding_team_id)
            return state
        elif ev_type == EventType.BALL_OUT:
            _transition_ball_out(state, trigger_event)
            return state
        elif ev_type == EventType.FOUL:
            _transition_foul(state, trigger_event)
            return state

    # Illegal transition
    raise IllegalTransitionError(
        f"Illegal transition from phase {cur_phase.name} via event {ev_type.name}"
    )


def update_match_clock(state: MatchState, dt_real_seconds: float) -> list[Event]:
    """Advance simulated match clock by dt_real_seconds and emit HALF_TIME or FULL_TIME if thresholds passed."""
    state.clock_seconds += dt_real_seconds
    total_match_seconds = state.clock_seconds * cfg.MATCH_SECONDS_PER_TURN_SCALE
    state.match_minute = int(total_match_seconds / 60.0)

    events_out: list[Event] = []

    # The whistle only blows during open play.  If a set piece or kick-off is pending
    # when the time is up, play on: the half/match ends after the next open-play turn
    # (stoppage time) instead of illegally interrupting the restart.
    if state.game_phase != GamePhase.PLAYING:
        return events_out

    if state.half == 1 and total_match_seconds >= cfg.HALF_TIME_SECONDS:
        ht_evt = Event(type=EventType.HALF_TIME, tick=0, details={"minute": state.match_minute})
        events_out.append(ht_evt)
        advance_phase(state, ht_evt)

    elif state.half == 2 and total_match_seconds >= cfg.FULL_TIME_SECONDS:
        ft_evt = Event(type=EventType.FULL_TIME, tick=0, details={"minute": state.match_minute})
        events_out.append(ft_evt)
        advance_phase(state, ft_evt)

    return events_out

