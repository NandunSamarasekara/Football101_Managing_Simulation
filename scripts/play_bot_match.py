"""scripts/play_bot_match.py — Autonomous bot match with text-mode commentary and post-match stats."""
from __future__ import annotations

import argparse
import random

import engine.config as cfg
from engine.formations import load_formation, place_team
from engine.match import MatchController
from engine.models import EventType, GamePhase, Player, Team, Vec2
from engine.orders import Order, OrderType, TeamOrders
from engine.physics import shot_distance
from engine.setpieces import (
    CornerAttackChoice,
    CornerDefendChoice,
    FreeKickAttackChoice,
    FreeKickDefendChoice,
    GoalKickAttackChoice,
    GoalKickDefendChoice,
    PenaltyAttackChoice,
    PenaltyDefendChoice,
    ThrowInAttackChoice,
    ThrowInDefendChoice,
)


def make_player(pid: str, name: str, role_id: str, position: str, team_id: str) -> Player:
    is_gk = (position.upper() == "GK")
    is_st = (position.upper() == "ST")
    is_w = (position.upper() in ("LW", "RW"))
    is_mid = (position.upper() in ("CM", "CDM"))

    finishing = 82 if is_st else (72 if is_w else (62 if is_mid else (15 if is_gk else 40)))
    passing = 75 if is_mid else (72 if is_w else (65 if is_st else (50 if is_gk else 60)))

    return Player(
        id=pid,
        name=name,
        position=position,
        team_id=team_id,
        pos=Vec2(0.0, 0.0),
        speed=68 if (is_w or is_st) else 60,
        passing=passing,
        dribbling=72 if (is_w or is_st) else 62,
        tackling=70 if position in ("CB", "LB", "RB") else 55,
        ball_control=72 if (is_mid or is_st or is_w) else 60,
        finishing=finishing,
        positioning=72,
        aggression=55,
        stamina=85,
        strength=70,
        aerial=65,
        energy=100.0,
        role_id=role_id,
    )


def create_team(team_id: str, team_name: str, tactic: str) -> Team:
    roles = load_formation("4-3-3")
    prefix = "H" if team_id == "home" else "A"
    players = [
        make_player(f"{team_id}_{r.id}", f"{prefix}-{r.position}", r.id, r.position, team_id)
        for r in roles
    ]
    return Team(id=team_id, name=team_name, players=players, formation_name="4-3-3", tactic=tactic)


def bot_orders(team: Team, controller: MatchController, rng: random.Random) -> TeamOrders:
    orders: list[Order] = []
    ball = controller.state.ball

    # If carrier is on this team, decide what to do
    if ball.carrier_id and any(p.id == ball.carrier_id for p in team.players):
        carrier = next(p for p in team.players if p.id == ball.carrier_id)
        is_home = (team.id == controller.state.home_team.id)
        target_goal_x = 105.0 if controller.state.home_attacks_positive_x == is_home else 0.0
        dist_to_goal = shot_distance(carrier.pos, target_goal_x)

        if dist_to_goal <= cfg.SHOOT_MAX_RANGE and rng.random() < 0.65:
            orders.append(Order(player_id=carrier.id, type=OrderType.SHOOT))
        else:
            teammates = [p for p in team.players if p.id != carrier.id]
            if teammates and rng.random() < 0.70:
                target_p = rng.choice(teammates)
                pass_type = OrderType.LONG_PASS if carrier.pos.distance_to(target_p.pos) > 22.0 else OrderType.SHORT_PASS
                orders.append(Order(player_id=carrier.id, type=pass_type, target_player_id=target_p.id))
            else:
                fwd_x = carrier.pos.x + (15.0 if target_goal_x > 50 else -15.0)
                orders.append(Order(player_id=carrier.id, type=OrderType.DRIBBLE, target_pos=Vec2(fwd_x, carrier.pos.y)))

    return TeamOrders(tactic=team.tactic, orders=orders)


def bot_setpiece_choice(phase: GamePhase, team_id: str, is_attacker: bool, controller: MatchController, rng: random.Random):
    team = controller.state.home_team if team_id == controller.state.home_team.id else controller.state.away_team

    if phase == GamePhase.THROW_IN:
        if is_attacker:
            outfield = [p for p in team.players if p.position.upper() != "GK"]
            taker = outfield[0]
            teammates = [p for p in team.players if p.id != taker.id]
            return ThrowInAttackChoice(taker_id=taker.id, target_player_id=rng.choice(teammates).id)
        return ThrowInDefendChoice(marking=rng.choice(["tight", "loose"]))

    elif phase == GamePhase.GOAL_KICK:
        if is_attacker:
            return GoalKickAttackChoice(kind=rng.choice(["short", "long_to_zone"]), zone=rng.choice(["LEFT", "CENTRE", "RIGHT"]))
        return GoalKickDefendChoice(press_high=rng.choice([True, False]))

    elif phase == GamePhase.CORNER:
        if is_attacker:
            runners = [p.id for p in team.players[:4]]
            return CornerAttackChoice(delivery=rng.choice(["NEAR_POST", "FAR_POST", "SHORT", "EDGE_OF_BOX"]), box_runners=runners)
        return CornerDefendChoice(marking=rng.choice(["ZONAL", "MAN", "MIXED"]), near_post_man=True)

    elif phase == GamePhase.FREE_KICK:
        if is_attacker:
            best_finisher = max(team.players, key=lambda p: p.finishing)
            ball_pos = controller.state.restart_pos or controller.state.ball.pos
            opp_def_x = 105.0 if (team.id == "home") == controller.state.home_attacks_positive_x else 0.0
            dist = abs(ball_pos.x - opp_def_x)
            if dist <= cfg.DIRECT_FK_MAX_DIST and rng.random() < 0.60:
                return FreeKickAttackChoice(taker_id=best_finisher.id, kind="DIRECT_SHOT")
            return FreeKickAttackChoice(taker_id=best_finisher.id, kind="CROSS_TO_BOX")
        return FreeKickDefendChoice(wall_size=rng.randint(2, 5), keeper_side=rng.choice(["LEFT", "CENTRE", "RIGHT"]))

    elif phase == GamePhase.PENALTY:
        if is_attacker:
            best_finisher = max(team.players, key=lambda p: p.finishing)
            return PenaltyAttackChoice(shooter_id=best_finisher.id, direction=rng.choice(["LEFT", "CENTRE", "RIGHT"]), power=rng.choice(["PLACED", "POWER"]))
        return PenaltyDefendChoice(dive=rng.choice(["LEFT", "CENTRE", "RIGHT"]))

    return None


def play_match(seed: int = 42, verbose: bool = True) -> tuple[tuple[int, int], dict]:
    home = create_team("home", "Arsenal Red", "possession")
    away = create_team("away", "Chelsea Blue", "high_press")

    controller = MatchController()
    controller.start(home, away, seed=seed)
    rng = random.Random(seed)

    if verbose:
        print("=" * 70)
        print(f" MATCH KICKOFF: {home.name} vs {away.name} (Seed: {seed})")
        print("=" * 70)

    step_count = 0
    max_steps = 250

    while controller.state.game_phase != GamePhase.FULL_TIME and step_count < max_steps:
        step_count += 1
        phase = controller.state.game_phase

        if phase == GamePhase.PLAYING:
            h_orders = bot_orders(home, controller, rng)
            a_orders = bot_orders(away, controller, rng)
            res = controller.submit_turn(h_orders, a_orders)
            events = res.event_log
        else:
            atk_id = controller.state.restart_team_id or "home"
            h_choice = bot_setpiece_choice(phase, "home", atk_id == "home", controller, rng)
            a_choice = bot_setpiece_choice(phase, "away", atk_id == "away", controller, rng)
            res = controller.submit_setpiece(h_choice, a_choice)
            events = res.events

        if verbose:
            for ev in events:
                minute = ev.details.get("minute", controller.state.match_minute)
                actors = f" [{', '.join(ev.player_ids)}]" if ev.player_ids else ""
                det = ""
                if ev.type == EventType.GOAL:
                    scoring_team = home.name if ev.details.get("team_id") == "home" else away.name
                    det = f" *** GOAL for {scoring_team}! ({controller.state.score[0]} - {controller.state.score[1]}) ***"
                elif ev.type == EventType.YELLOW_CARD:
                    det = " (Yellow Card)"
                elif ev.type == EventType.RED_CARD:
                    det = " (RED CARD - SENT OFF!)"
                elif ev.type == EventType.FOUL:
                    det = f" (Foul at {ev.details.get('location')})"
                elif ev.type == EventType.SAVE:
                    det = " (Great save by the keeper!)"
                elif ev.type == EventType.SHOT:
                    det = " (Shot on goal)"
                elif ev.type == EventType.HALF_TIME:
                    det = " --- HALF TIME ---"

                if ev.type in (EventType.GOAL, EventType.YELLOW_CARD, EventType.RED_CARD, EventType.FOUL, EventType.SAVE, EventType.SHOT, EventType.HALF_TIME):
                    print(f"[{minute:02d}'] {ev.type.name}{actors}{det}")

    summary = controller.match_log.summary()

    if verbose:
        print("=" * 70)
        print(f" FULL TIME: {home.name} {summary['score'][0]} - {summary['score'][1]} {away.name}")
        print("=" * 70)
        print(f"Possession: {home.name} {summary['possession_pct']['home']}% - {summary['possession_pct']['away']}% {away.name}")
        print(f"Shots:      {home.name} {summary['shots']['home']} - {summary['shots']['away']} {away.name}")
        print(f"Fouls:      {home.name} {summary['fouls']['home']} - {summary['fouls']['away']} {away.name}")
        print(f"Yellows:    {home.name} {summary['yellow_cards']['home']} - {summary['yellow_cards']['away']} {away.name}")
        print(f"Reds:       {home.name} {summary['red_cards']['home']} - {summary['red_cards']['away']} {away.name}")
        print("=" * 70)

    return summary["score"], summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulate autonomous bot matches.")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 101, 777], help="List of random seeds to run")
    args = parser.parse_args()

    for s in args.seeds:
        play_match(seed=s, verbose=True)
        print()


if __name__ == "__main__":
    main()
