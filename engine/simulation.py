"""engine/simulation.py — 10-second (20 ticks of 0.5s) simulation loop.

No Pygame or UI imports allowed here.
Fully deterministic given an injected random.Random.
"""
from __future__ import annotations

import copy
import math
import random
from typing import Sequence

import engine.config as cfg
import engine.events as events
from engine.actions import (
    ball_carry_loss_chance,
    interception_chance,
    pass_error_radius,
    resolve_loose_ball,
    resolve_pass_landing,
)
from engine.formations import RoleData, get_role, load_formation
from engine.models import (
    Ball,
    BallState,
    Event,
    EventType,
    GamePhase,
    MatchState,
    Player,
    Team,
    TickSnapshot,
    TurnResult,
    Vec2,
)
from engine.movement import (
    apply_collision_avoidance,
    compute_target,
    find_pressers,
    step_toward,
)
from engine.orders import Order, OrderType, TeamOrders
from engine.physics import ball_exit_point, clamp, shot_distance
from engine.state_machine import advance_phase, get_defending_goal_x, update_match_clock


def _get_player_by_id(players: Sequence[Player], player_id: str | None) -> Player | None:
    if player_id is None:
        return None
    for p in players:
        if p.id == player_id:
            return p
    return None


def order_problem(order: Order, team: Team, state: MatchState) -> str | None:
    """Return why *order* cannot be carried out this turn, or None if it is valid.

    Rules (checked against the state at the start of the turn):
    - the player must belong to the team giving the order;
    - pass / dribble / shoot need the player to have the ball; shoot also needs range;
    - tackle needs an opponent to have the ball (and the tackler not to);
    - run / dribble need a target position; passes need a target player or position.
    """
    player = _get_player_by_id(team.players, order.player_id)
    if player is None:
        return "player is not on this team"
    if player.id in state.red_cards:
        return "player has been sent off"

    ball = state.ball
    has_ball = ball.state == BallState.CARRIED and ball.carrier_id == player.id
    opp_has_ball = False
    if ball.state == BallState.CARRIED and ball.carrier_id is not None:
        opp_has_ball = _get_player_by_id(team.players, ball.carrier_id) is None

    t = order.type
    if t in (OrderType.SHORT_PASS, OrderType.LONG_PASS):
        if not has_ball:
            return "player does not have the ball"
        if order.target_pos is None and order.target_player_id is None:
            return "pass needs a target player or position"
        if order.target_player_id is not None and _get_player_by_id(
            state.home_team.players + state.away_team.players, order.target_player_id
        ) is None:
            return "pass target player does not exist"
    elif t == OrderType.DRIBBLE:
        if not has_ball:
            return "player does not have the ball"
        if order.target_pos is None:
            return "dribble needs a target position"
    elif t == OrderType.SHOOT:
        if not has_ball:
            return "player does not have the ball"
        is_home = team.id == state.home_team.id
        goal_x = get_defending_goal_x(state.away_team.id if is_home else state.home_team.id, state)
        if shot_distance(player.pos, goal_x) > cfg.SHOOT_MAX_RANGE:
            return f"too far from goal to shoot (max {cfg.SHOOT_MAX_RANGE:.0f} m)"
    elif t == OrderType.TACKLE:
        if not opp_has_ball:
            return "no opponent has the ball"
    elif t == OrderType.RUN:
        if order.target_pos is None:
            return "run needs a target position"
    return None


def simulate_turn(
    state: MatchState,
    orders_home: TeamOrders | None = None,
    orders_away: TeamOrders | None = None,
    rng: random.Random | None = None,
) -> TurnResult:
    """Simulate a single 10-second turn (20 ticks of 0.5s).

    Parameters
    ----------
    state:
        The current MatchState, mutated during simulation.
    orders_home:
        Orders and tactic for home team (at most 3 orders).
    orders_away:
        Orders and tactic for away team (at most 3 orders).
    rng:
        Random number generator for determinism.
    """
    if rng is None:
        rng = random.Random()

    if orders_home is None:
        orders_home = TeamOrders(tactic=state.home_team.tactic)
    if orders_away is None:
        orders_away = TeamOrders(tactic=state.away_team.tactic)

    state.home_team.tactic = orders_home.tactic
    state.away_team.tactic = orders_away.tactic

    home_tactic_cfg = cfg.TACTICS.get(orders_home.tactic, cfg.TACTICS["balanced"])
    away_tactic_cfg = cfg.TACTICS.get(orders_away.tactic, cfg.TACTICS["balanced"])

    # Load formations
    try:
        home_roles = load_formation(state.home_team.formation_name)
    except Exception:
        home_roles = load_formation("4-3-3")

    try:
        away_roles = load_formation(state.away_team.formation_name)
    except Exception:
        away_roles = load_formation("4-3-3")

    home_role_by_id = {r.id: r for r in home_roles}
    away_role_by_id = {r.id: r for r in away_roles}

    snapshots: list[TickSnapshot] = []
    event_log: list[Event] = []

    # Validate and map orders by player_id.  Invalid orders are dropped up front (so they can
    # never fire later in the turn) and reported with an ORDER_REJECTED event.
    order_by_player_id: dict[str, Order] = {}
    for team_orders, team_obj in ((orders_home, state.home_team), (orders_away, state.away_team)):
        for o in team_orders.orders:
            problem = order_problem(o, team_obj, state)
            if problem is not None:
                event_log.append(Event(
                    type=EventType.ORDER_REJECTED, tick=0, player_ids=[o.player_id],
                    details={"order": o.type.name, "reason": problem},
                ))
            else:
                order_by_player_id[o.player_id] = o

    all_players = state.home_team.players + state.away_team.players

    # Initialize phase blends if not present
    for p in all_players:
        if p.id not in state.phase_blends:
            state.phase_blends[p.id] = 0.5

    # Pass in-flight start point tracking
    pass_start_pos: Vec2 = state.ball.pos

    # player_id -> last tick on which they may not re-collect a ball they just lost
    recent_losers: dict[str, int] = {}

    for tick in range(cfg.TICKS_PER_TURN):
        if state.game_phase != GamePhase.PLAYING:
            break

        tick_events: list[Event] = []

        # (1) Update possession_team_id
        if state.ball.state == BallState.CARRIED:
            carrier = _get_player_by_id(all_players, state.ball.carrier_id)
            if carrier is not None:
                state.possession_team_id = carrier.team_id
                state.ball.last_touch_team_id = carrier.team_id
            else:
                state.possession_team_id = None
        elif state.ball.state == BallState.IN_FLIGHT:
            state.possession_team_id = state.ball.last_touch_team_id
        else:
            state.possession_team_id = None

        # Update phase blends smoothly over PHASE_BLEND_TICKS
        step_blend = 1.0 / cfg.PHASE_BLEND_TICKS
        for p in state.home_team.players:
            target_blend = 1.0 if state.possession_team_id == state.home_team.id else 0.0
            cur = state.phase_blends.get(p.id, 0.5)
            if cur < target_blend:
                state.phase_blends[p.id] = min(target_blend, cur + step_blend)
            elif cur > target_blend:
                state.phase_blends[p.id] = max(target_blend, cur - step_blend)

        for p in state.away_team.players:
            target_blend = 1.0 if state.possession_team_id == state.away_team.id else 0.0
            cur = state.phase_blends.get(p.id, 0.5)
            if cur < target_blend:
                state.phase_blends[p.id] = min(target_blend, cur + step_blend)
            elif cur > target_blend:
                state.phase_blends[p.id] = max(target_blend, cur - step_blend)

        carrier = _get_player_by_id(all_players, state.ball.carrier_id) if state.ball.state == BallState.CARRIED else None
        home_carrier = carrier if (carrier and carrier.team_id == state.home_team.id) else None
        away_carrier = carrier if (carrier and carrier.team_id == state.away_team.id) else None

        home_pressers = find_pressers(state.home_team, home_roles, home_tactic_cfg, away_carrier)
        away_pressers = find_pressers(state.away_team, away_roles, away_tactic_cfg, home_carrier)

        # A loose ball is chased by the nearest players of each team.
        loose_chasers: set[str] = set()
        if state.ball.state == BallState.LOOSE:
            for team in (state.home_team, state.away_team):
                by_dist = sorted(team.players, key=lambda pl: pl.pos.distance_to(state.ball.pos))
                picked = 0
                for pl in by_dist:
                    if pl.position.upper() == "GK" and pl.pos.distance_to(state.ball.pos) > cfg.LOOSE_BALL_GK_CHASE_RADIUS:
                        continue
                    loose_chasers.add(pl.id)
                    picked += 1
                    if picked >= cfg.LOOSE_BALL_CHASERS_PER_TEAM:
                        break

        # (2) Handle pending carrier orders (passes / shots) before movement
        players_shuffled = list(all_players)
        rng.shuffle(players_shuffled)

        for p in players_shuffled:
            order = order_by_player_id.get(p.id)
            if not order or order.executed:
                continue

            is_carrier = (state.ball.state == BallState.CARRIED and state.ball.carrier_id == p.id)

            if order.type in (OrderType.SHORT_PASS, OrderType.LONG_PASS):
                if is_carrier:
                    target_pos: Vec2
                    if order.target_pos is not None:
                        target_pos = order.target_pos
                    elif order.target_player_id is not None:
                        target_p = _get_player_by_id(all_players, order.target_player_id)
                        target_pos = target_p.pos if target_p else p.pos
                    else:
                        target_pos = p.pos + Vec2(10.0, 0.0)

                    opp_team = state.away_team if p.team_id == state.home_team.id else state.home_team
                    def_count = sum(1 for opp in opp_team.players if opp.pos.distance_to(p.pos) <= cfg.NEARBY_OPPONENT_RADIUS)

                    pass_type_str = "long_pass" if order.type == OrderType.LONG_PASS else "short_pass"
                    landing = resolve_pass_landing(p, target_pos, pass_type_str, def_count, rng)
                    # A wayward pass may land outside the pitch (ball goes out of play).
                    m = cfg.OUT_OF_BOUNDS_MARGIN
                    landing = Vec2(clamp(landing.x, -m, cfg.PITCH_WIDTH + m), clamp(landing.y, -m, cfg.PITCH_HEIGHT + m))

                    pass_start_pos = p.pos
                    state.ball.state = BallState.IN_FLIGHT
                    state.ball.carrier_id = None
                    state.ball.target = landing
                    state.ball.intended_receiver_id = order.target_player_id
                    state.ball.is_aerial = (order.type == OrderType.LONG_PASS)
                    state.ball.last_touch_team_id = p.team_id
                    order.executed = True

                    evt = Event(
                        type=EventType.PASS_STARTED,
                        tick=tick,
                        player_ids=[p.id],
                        details={"landing": landing, "pass_type": pass_type_str, "intended_receiver_id": order.target_player_id},
                    )
                    tick_events.append(evt)
                    event_log.append(evt)

            elif order.type == OrderType.SHOOT:
                if is_carrier:
                    is_home = (p.team_id == state.home_team.id)
                    goal_x = get_defending_goal_x(state.away_team.id if is_home else state.home_team.id, state)
                    aim_point = Vec2(goal_x, cfg.GOAL_MOUTH_Y_CENTER)

                    dist_to_goal = shot_distance(p.pos, goal_x)
                    if dist_to_goal <= cfg.SHOOT_MAX_RANGE:
                        accuracy = max(cfg.MIN_PASSING_ACCURACY, p.finishing / 100.0)
                        err_radius = dist_to_goal * (1.0 - accuracy) * 0.35
                        r_err = err_radius * math.sqrt(rng.random())
                        th = rng.uniform(0.0, 2.0 * math.pi)
                        shot_landing = aim_point + Vec2(r_err * math.cos(th), r_err * math.sin(th))

                        order.executed = True
                        shoot_evt = Event(type=EventType.SHOT, tick=tick, player_ids=[p.id], details={"landing": shot_landing})
                        tick_events.append(shoot_evt)
                        event_log.append(shoot_evt)

                        is_on_target = (cfg.GOAL_Y_MIN <= shot_landing.y <= cfg.GOAL_Y_MAX)
                        opp_team = state.away_team if is_home else state.home_team
                        opp_gk = next((pl for pl in opp_team.players if pl.position.upper() == "GK"), None)

                        if is_on_target and opp_gk:
                            save_chance = clamp(
                                cfg.GK_SAVE_BASE + (opp_gk.positioning / 100.0) * cfg.GK_SAVE_SKILL_WEIGHT * 10.0 + (dist_to_goal / cfg.SHOOT_MAX_RANGE) * 0.15,
                                0.10,
                                0.85,
                            )
                            if rng.random() < save_chance:
                                save_evt = Event(type=EventType.SAVE, tick=tick, player_ids=[opp_gk.id, p.id])
                                tick_events.append(save_evt)
                                event_log.append(save_evt)

                                state.ball.state = BallState.LOOSE
                                state.ball.carrier_id = None
                                state.ball.pos = Vec2(
                                    clamp(opp_gk.pos.x + rng.uniform(-2, 2), 1.0, cfg.PITCH_WIDTH - 1.0),
                                    clamp(opp_gk.pos.y + rng.uniform(-2, 2), 1.0, cfg.PITCH_HEIGHT - 1.0),
                                )
                                loose_evt = Event(type=EventType.BALL_LOOSE, tick=tick, player_ids=[opp_gk.id])
                                tick_events.append(loose_evt)
                                event_log.append(loose_evt)
                            else:
                                # Goal!
                                goal_evt = Event(type=EventType.GOAL, tick=tick, player_ids=[p.id], details={"team_id": p.team_id})
                                tick_events.append(goal_evt)
                                event_log.append(goal_evt)
                                if is_home:
                                    state.score = (state.score[0] + 1, state.score[1])
                                else:
                                    state.score = (state.score[0], state.score[1] + 1)
                                state.ball.pos = Vec2(goal_x, clamp(shot_landing.y, cfg.GOAL_Y_MIN, cfg.GOAL_Y_MAX))
                                advance_phase(state, goal_evt)
                                break
                        elif is_on_target and not opp_gk:
                            # Goal!
                            goal_evt = Event(type=EventType.GOAL, tick=tick, player_ids=[p.id], details={"team_id": p.team_id})
                            tick_events.append(goal_evt)
                            event_log.append(goal_evt)
                            if is_home:
                                state.score = (state.score[0] + 1, state.score[1])
                            else:
                                state.score = (state.score[0], state.score[1] + 1)
                            state.ball.pos = Vec2(goal_x, clamp(shot_landing.y, cfg.GOAL_Y_MIN, cfg.GOAL_Y_MAX))
                            advance_phase(state, goal_evt)
                            break
                        else:
                            # Miss - ball out
                            miss_evt = Event(type=EventType.BALL_OUT, tick=tick, player_ids=[p.id], details={"last_touch_team_id": p.team_id, "pos": shot_landing})
                            tick_events.append(miss_evt)
                            event_log.append(miss_evt)
                            state.ball.pos = shot_landing
                            advance_phase(state, miss_evt)
                            break

        if state.game_phase != GamePhase.PLAYING:
            snapshots.append(TickSnapshot(
                tick=tick,
                player_positions={pl.id: pl.pos for pl in all_players},
                ball_pos=state.ball.pos,
                ball_state=state.ball.state,
                carrier_id=state.ball.carrier_id,
                events=tick_events,
            ))
            break

        # (2 & 3) Compute movement targets and move players
        sprinting_players: set[str] = set()

        for p in all_players:
            if p.tackle_recovery > 0:
                p.tackle_recovery -= 1
                continue
            if p.tackle_cooldown > 0:
                p.tackle_cooldown -= 1

            is_home = (p.team_id == state.home_team.id)
            roles = home_roles if is_home else away_roles
            role = get_role(roles, p.role_id)
            team_obj = state.home_team if is_home else state.away_team
            tactic_cfg = home_tactic_cfg if is_home else away_tactic_cfg
            pressers = home_pressers if is_home else away_pressers
            opp_carrier = away_carrier if is_home else home_carrier

            order = order_by_player_id.get(p.id)
            target: Vec2
            sprinting = False

            if order and order.type == OrderType.RUN and order.target_pos:
                target = order.target_pos
                sprinting = True
                sprinting_players.add(p.id)
            elif order and order.type == OrderType.DRIBBLE and state.ball.carrier_id == p.id and order.target_pos:
                target = order.target_pos
            elif order and order.type == OrderType.TACKLE and opp_carrier:
                target = opp_carrier.pos
                sprinting = True
                sprinting_players.add(p.id)
            elif p.id in loose_chasers:
                target = state.ball.pos
                sprinting = True
                sprinting_players.add(p.id)
            elif p.id in pressers and opp_carrier:
                target = opp_carrier.pos
                sprinting = True
                sprinting_players.add(p.id)
            elif role:
                target = compute_target(
                    p,
                    role,
                    team_obj,
                    state.ball,
                    state.possession_team_id,
                    tactic_cfg,
                    state.phase_blends.get(p.id, 0.5),
                )
            else:
                target = p.pos

            is_dribbler = (state.ball.carrier_id == p.id)
            dt = cfg.DT
            new_pos = step_toward(p, target, dt, sprinting=sprinting)

            if is_dribbler:
                p.pos = p.pos + (new_pos - p.pos) * cfg.DRIBBLE_SPEED_MULTIPLIER
            else:
                p.pos = new_pos

            if is_dribbler:
                # The ball carrier may run over a boundary line (ball goes out); the exit is
                # handled in the boundary check below, which snaps them back onto the line.
                m = cfg.OUT_OF_BOUNDS_MARGIN
                p.pos = Vec2(clamp(p.pos.x, -m, cfg.PITCH_WIDTH + m), clamp(p.pos.y, -m, cfg.PITCH_HEIGHT + m))
            else:
                p.pos = Vec2(clamp(p.pos.x, 0.0, cfg.PITCH_WIDTH), clamp(p.pos.y, 0.0, cfg.PITCH_HEIGHT))

        apply_collision_avoidance(state.home_team.players)
        apply_collision_avoidance(state.away_team.players)

        # (4) Update ball
        prev_ball_pos = state.ball.pos
        if state.ball.state == BallState.CARRIED:
            carrier = _get_player_by_id(all_players, state.ball.carrier_id)
            if carrier:
                state.ball.pos = carrier.pos
        elif state.ball.state == BallState.IN_FLIGHT and state.ball.target:
            speed = cfg.LONG_PASS_SPEED_MPS if state.ball.is_aerial else cfg.PASS_SPEED_MPS
            step = speed * cfg.DT
            dist = state.ball.pos.distance_to(state.ball.target)

            # (5) Interception check
            opp_team = state.away_team if state.ball.last_touch_team_id == state.home_team.id else state.home_team
            intercepted = False

            defenders = list(opp_team.players)
            rng.shuffle(defenders)

            for opp in defenders:
                pass_type_str = "long_pass" if state.ball.is_aerial else "short_pass"
                p_int = interception_chance(opp, pass_start_pos, state.ball.target, pass_type_str)
                if rng.random() < p_int:
                    state.ball.pos = opp.pos
                    state.ball.state = BallState.CARRIED
                    state.ball.carrier_id = opp.id
                    state.ball.last_touch_team_id = opp.team_id
                    state.ball.target = None
                    state.ball.intended_receiver_id = None
                    intercepted = True
                    int_evt = Event(type=EventType.INTERCEPTED, tick=tick, player_ids=[opp.id])
                    tick_events.append(int_evt)
                    event_log.append(int_evt)
                    break

            if not intercepted:
                next_pos = state.ball.target if (dist <= step or dist == 0.0) else (
                    state.ball.pos + (state.ball.target - state.ball.pos).normalized() * step
                )
                if ball_exit_point(state.ball.pos, next_pos) is not None:
                    # The ball leaves the pitch this tick: nobody can win it; the boundary check handles it.
                    state.ball.pos = next_pos
                elif dist <= step or dist == 0.0:
                    state.ball.pos = state.ball.target
                    state.ball.state = BallState.LOOSE
                    state.ball.target = None

                    loose_evt = Event(type=EventType.BALL_LOOSE, tick=tick, details={"pos": state.ball.pos})
                    tick_events.append(loose_evt)
                    event_log.append(loose_evt)

                    intended_receiver_id = state.ball.intended_receiver_id
                    winner_id = resolve_loose_ball(state.ball, all_players, rng)
                    state.ball.intended_receiver_id = None

                    if winner_id:
                        winner = _get_player_by_id(all_players, winner_id)
                        if winner:
                            state.ball.state = BallState.CARRIED
                            state.ball.carrier_id = winner.id
                            state.ball.last_touch_team_id = winner.team_id

                            won_evt = Event(type=EventType.BALL_WON, tick=tick, player_ids=[winner.id])
                            tick_events.append(won_evt)
                            event_log.append(won_evt)

                            if intended_receiver_id and winner.id == intended_receiver_id:
                                comp_evt = Event(type=EventType.PASS_COMPLETED, tick=tick, player_ids=[winner.id])
                                tick_events.append(comp_evt)
                                event_log.append(comp_evt)
                else:
                    state.ball.pos = state.ball.pos + (state.ball.target - state.ball.pos).normalized() * step

        # (6) Loose ball in open play: whoever has reached it contests possession
        if state.ball.state == BallState.LOOSE:
            nearby = [
                pl for pl in all_players
                if pl.pos.distance_to(state.ball.pos) <= cfg.LOOSE_BALL_PICKUP_RADIUS
                and recent_losers.get(pl.id, -1) < tick
            ]
            winner_id = resolve_loose_ball(state.ball, nearby, rng) if nearby else None
            winner = _get_player_by_id(all_players, winner_id)
            if winner is not None:
                state.ball.state = BallState.CARRIED
                state.ball.carrier_id = winner.id
                state.ball.pos = winner.pos
                state.ball.last_touch_team_id = winner.team_id
                state.ball.intended_receiver_id = None
                won_evt = Event(type=EventType.BALL_WON, tick=tick, player_ids=[winner.id])
                tick_events.append(won_evt)
                event_log.append(won_evt)

        # (7) Carrier loss check
        if state.ball.state == BallState.CARRIED and state.ball.carrier_id:
            carrier = _get_player_by_id(all_players, state.ball.carrier_id)
            if carrier:
                opp_team = state.away_team if carrier.team_id == state.home_team.id else state.home_team
                nearby_opps = sum(1 for opp in opp_team.players if opp.pos.distance_to(carrier.pos) <= cfg.NEARBY_OPPONENT_RADIUS)
                is_spr = carrier.id in sprinting_players
                loss_prob = ball_carry_loss_chance(carrier, nearby_opps, is_spr)

                if rng.random() < loss_prob:
                    state.ball.state = BallState.LOOSE
                    state.ball.carrier_id = None
                    recent_losers[carrier.id] = tick + cfg.LOOSE_BALL_LOSER_COOLDOWN_TICKS
                    cl_evt = Event(type=EventType.CARRY_LOST, tick=tick, player_ids=[carrier.id])
                    tick_events.append(cl_evt)
                    event_log.append(cl_evt)
                    bl_evt = Event(type=EventType.BALL_LOOSE, tick=tick, details={"pos": state.ball.pos})
                    tick_events.append(bl_evt)
                    event_log.append(bl_evt)

        # (8) Tackle resolution & Foul detection
        if state.ball.state == BallState.CARRIED and state.ball.carrier_id:
            carrier = _get_player_by_id(all_players, state.ball.carrier_id)
            if carrier:
                opp_team = state.away_team if carrier.team_id == state.home_team.id else state.home_team
                opp_tactic_cfg = away_tactic_cfg if carrier.team_id == state.home_team.id else home_tactic_cfg
                potential_tacklers = [
                    t for t in opp_team.players
                    if t.tackle_recovery == 0 and t.tackle_cooldown == 0 and t.pos.distance_to(carrier.pos) <= cfg.TACKLE_RADIUS
                ]
                rng.shuffle(potential_tacklers)

                for tackler in potential_tacklers:
                    diff = (tackler.tackling - carrier.dribbling) / 100.0
                    rand_mod = rng.uniform(-cfg.TACKLE_RANDOM_RANGE / 2.0, cfg.TACKLE_RANDOM_RANGE / 2.0)
                    success_prob = clamp(cfg.TACKLE_BASE_SUCCESS + diff * cfg.TACKLE_SKILL_WEIGHT + rand_mod, 0.05, 0.95)
                    tackle_won = (rng.random() < success_prob)

                    # Check foul
                    def_goal_x = get_defending_goal_x(opp_team.id, state)
                    # The carrier faces the goal their team attacks, so "from behind" is relative to that.
                    carrier_attacks_pos_x = (state.home_attacks_positive_x == (carrier.team_id == state.home_team.id))
                    foul_res = events.check_foul(
                        tackler=tackler,
                        ball_carrier=carrier,
                        tackle_succeeded=tackle_won,
                        tactic=opp_tactic_cfg,
                        location=carrier.pos,
                        rng=rng,
                        carrier_heading=Vec2(1.0 if carrier_attacks_pos_x else -1.0, 0.0),
                        defending_team=opp_team,
                        goal_line_x=def_goal_x,
                    )

                    if foul_res is not None:
                        # Foul detected — tackle is voided
                        tackler.tackle_cooldown = cfg.TACKLE_COOLDOWN_TICKS
                        disc_events = events.apply_discipline(state, foul_res, tick=tick)
                        for de in disc_events:
                            tick_events.append(de)
                            event_log.append(de)

                        advance_phase(state, disc_events[0])
                        snapshots.append(TickSnapshot(
                            tick=tick,
                            player_positions={pl.id: pl.pos for pl in all_players},
                            ball_pos=state.ball.pos,
                            ball_state=state.ball.state,
                            carrier_id=state.ball.carrier_id,
                            events=tick_events,
                        ))
                        break

                    if tackle_won:
                        tackler.tackle_cooldown = cfg.TACKLE_COOLDOWN_TICKS
                        state.ball.state = BallState.CARRIED
                        state.ball.carrier_id = tackler.id
                        state.ball.last_touch_team_id = tackler.team_id
                        state.ball.pos = tackler.pos

                        tw_evt = Event(type=EventType.TACKLE_WON, tick=tick, player_ids=[tackler.id, carrier.id])
                        tick_events.append(tw_evt)
                        event_log.append(tw_evt)
                        bw_evt = Event(type=EventType.BALL_WON, tick=tick, player_ids=[tackler.id])
                        tick_events.append(bw_evt)
                        event_log.append(bw_evt)
                        break
                    else:
                        tackler.tackle_recovery = cfg.TACKLE_RECOVERY_TICKS
                        tackler.tackle_cooldown = cfg.TACKLE_COOLDOWN_TICKS
                        tl_evt = Event(type=EventType.TACKLE_LOST, tick=tick, player_ids=[tackler.id, carrier.id])
                        tick_events.append(tl_evt)
                        event_log.append(tl_evt)

        if state.game_phase != GamePhase.PLAYING:
            break

        # (9) Boundary check
        exit_info = ball_exit_point(prev_ball_pos, state.ball.pos)
        if exit_info is not None:
            exit_pos, exit_kind = exit_info
            bx, by = exit_pos.x, exit_pos.y
            if exit_kind == "goal_line" and cfg.GOAL_Y_MIN <= by <= cfg.GOAL_Y_MAX:
                if bx >= cfg.PITCH_WIDTH:
                    scoring_team = state.home_team if state.home_attacks_positive_x else state.away_team
                    conceding_team = state.away_team if scoring_team.id == state.home_team.id else state.home_team
                    if scoring_team.id == state.home_team.id:
                        state.score = (state.score[0] + 1, state.score[1])
                    else:
                        state.score = (state.score[0], state.score[1] + 1)

                    g_evt = Event(type=EventType.GOAL, tick=tick, details={"team_id": scoring_team.id})
                    tick_events.append(g_evt)
                    event_log.append(g_evt)
                    advance_phase(state, g_evt)
                    snapshots.append(TickSnapshot(
                        tick=tick,
                        player_positions={pl.id: pl.pos for pl in all_players},
                        ball_pos=state.ball.pos,
                        ball_state=state.ball.state,
                        carrier_id=state.ball.carrier_id,
                        events=tick_events,
                    ))
                    break
                elif bx <= 0.0:
                    scoring_team = state.away_team if state.home_attacks_positive_x else state.home_team
                    conceding_team = state.home_team if scoring_team.id == state.away_team.id else state.away_team
                    if scoring_team.id == state.home_team.id:
                        state.score = (state.score[0] + 1, state.score[1])
                    else:
                        state.score = (state.score[0], state.score[1] + 1)

                    g_evt = Event(type=EventType.GOAL, tick=tick, details={"team_id": scoring_team.id})
                    tick_events.append(g_evt)
                    event_log.append(g_evt)
                    advance_phase(state, g_evt)
                    snapshots.append(TickSnapshot(
                        tick=tick,
                        player_positions={pl.id: pl.pos for pl in all_players},
                        ball_pos=state.ball.pos,
                        ball_state=state.ball.state,
                        carrier_id=state.ball.carrier_id,
                        events=tick_events,
                    ))
                    break

            # Ball out of bounds: snap the ball onto the line it crossed, and pull anyone
            # (e.g. a dribbler who ran over the line) back inside the pitch.
            state.ball.pos = exit_pos
            for pl in all_players:
                pl.pos = Vec2(clamp(pl.pos.x, 0.0, cfg.PITCH_WIDTH), clamp(pl.pos.y, 0.0, cfg.PITCH_HEIGHT))
            out_evt = Event(
                type=EventType.BALL_OUT,
                tick=tick,
                details={"last_touch_team_id": state.ball.last_touch_team_id, "pos": exit_pos, "kind": exit_kind},
            )
            tick_events.append(out_evt)
            event_log.append(out_evt)
            advance_phase(state, out_evt)
            snapshots.append(TickSnapshot(
                tick=tick,
                player_positions={pl.id: pl.pos for pl in all_players},
                ball_pos=state.ball.pos,
                ball_state=state.ball.state,
                carrier_id=state.ball.carrier_id,
                events=tick_events,
            ))
            break

        # (10) Energy drain
        for p in all_players:
            tactic_cfg = home_tactic_cfg if p.team_id == state.home_team.id else away_tactic_cfg
            is_spr = p.id in sprinting_players
            base_drain = cfg.ENERGY_DRAIN_SPRINT if is_spr else cfg.ENERGY_DRAIN_BASE
            p.energy = clamp(p.energy - base_drain * tactic_cfg.stamina_drain_mult, 0.0, 100.0)

        # (11) Append snapshot
        snapshots.append(TickSnapshot(
            tick=tick,
            player_positions={pl.id: pl.pos for pl in all_players},
            ball_pos=state.ball.pos,
            ball_state=state.ball.state,
            carrier_id=state.ball.carrier_id,
            events=tick_events,
        ))

    # Update match clock
    clock_events = update_match_clock(state, dt_real_seconds=cfg.DT * len(snapshots))
    for ce in clock_events:
        event_log.append(ce)

    return TurnResult(snapshots=snapshots, final_state=state, event_log=event_log)
