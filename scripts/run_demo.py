"""scripts/run_demo.py — Text demonstration of two 4-3-3 teams playing 3 turns."""
from __future__ import annotations

import random

from engine.formations import load_formation, place_team
from engine.models import Ball, BallState, GamePhase, MatchState, Player, Team, Vec2
from engine.orders import Order, OrderType, TeamOrders
from engine.simulation import simulate_turn


def create_player(pid: str, name: str, role_id: str, position: str, team_id: str) -> Player:
    return Player(
        id=pid,
        name=name,
        position=position,
        team_id=team_id,
        pos=Vec2(0.0, 0.0),
        speed=65,
        passing=72,
        dribbling=68,
        tackling=60,
        ball_control=70,
        finishing=65,
        positioning=70,
        aggression=55,
        stamina=80,
        strength=65,
        aerial=60,
        energy=100.0,
        role_id=role_id,
    )


def setup_match() -> MatchState:
    roles = load_formation("4-3-3")

    home_players = [
        create_player(f"home_{r.id}", f"H-{r.position}", r.id, r.position, "home")
        for r in roles
    ]
    away_players = [
        create_player(f"away_{r.id}", f"A-{r.position}", r.id, r.position, "away")
        for r in roles
    ]

    home_team = Team(id="home", name="Red Dragons FC", players=home_players, formation_name="4-3-3", tactic="possession")
    away_team = Team(id="away", name="Blue Knights FC", players=away_players, formation_name="4-3-3", tactic="high_press")

    place_team(home_team, roles, "home")
    place_team(away_team, roles, "away")

    # Center-mid has the ball at kickoff
    cm_home = next(p for p in home_players if p.role_id == "cdm")
    ball = Ball(pos=cm_home.pos, state=BallState.CARRIED, carrier_id=cm_home.id, last_touch_team_id="home")

    return MatchState(home_team=home_team, away_team=away_team, ball=ball)


def main() -> None:
    print("=" * 60)
    print("   FOOTBALL MANAGER 101 — 3-TURN SIMULATION DEMO")
    print("=" * 60)

    rng = random.Random(42)
    state = setup_match()

    cm_home = next(p for p in state.home_team.players if p.role_id == "cdm")
    rw_home = next(p for p in state.home_team.players if p.role_id == "rw")
    st_home = next(p for p in state.home_team.players if p.role_id == "st")

    # Turn 1: CM passes to RW
    orders_turn1 = TeamOrders(
        tactic="possession",
        orders=[Order(player_id=cm_home.id, type=OrderType.SHORT_PASS, target_player_id=rw_home.id)],
    )

    # Turn 2: RW dribbles forward
    orders_turn2 = TeamOrders(
        tactic="possession",
        orders=[Order(player_id=rw_home.id, type=OrderType.DRIBBLE, target_pos=Vec2(85.0, 58.0))],
    )

    # Turn 3: ST shoots at goal
    orders_turn3 = TeamOrders(
        tactic="possession",
        orders=[Order(player_id=st_home.id, type=OrderType.SHOOT)],
    )

    turns = [
        ("Turn 1 (Kickoff Short Pass: CM -> RW)", orders_turn1, TeamOrders(tactic="high_press")),
        ("Turn 2 (Attacking Drive: RW Dribbles)", orders_turn2, TeamOrders(tactic="high_press")),
        ("Turn 3 (Final Third: ST Shot)", orders_turn3, TeamOrders(tactic="high_press")),
    ]

    for turn_num, (title, o_home, o_away) in enumerate(turns, 1):
        print(f"\n--- {title} ---")
        if state.game_phase != GamePhase.PLAYING:
            print(f"Match phase {state.game_phase.name}, resetting ball to center.")
            state.game_phase = GamePhase.PLAYING
            cm = next(p for p in state.home_team.players if p.role_id == "cdm")
            state.ball.pos = cm.pos
            state.ball.state = BallState.CARRIED
            state.ball.carrier_id = cm.id

        result = simulate_turn(state, orders_home=o_home, orders_away=o_away, rng=rng)

        print(f"Elapsed clock: {result.final_state.clock_seconds:.1f}s | Score: Home {result.final_state.score[0]} - {result.final_state.score[1]} Away")
        print("\nEvents:")
        if result.event_log:
            for ev in result.event_log:
                actors = f" players={ev.player_ids}" if ev.player_ids else ""
                det = f" {ev.details}" if ev.details else ""
                print(f"  [Tick {ev.tick:02d}] {ev.type.name}{actors}{det}")
        else:
            print("  (No discrete match events)")

        print("\nBall position per tick:")
        for s in result.snapshots:
            carrier_str = f"Carried by {s.carrier_id}" if s.carrier_id else f"{s.ball_state.name}"
            print(f"  Tick {s.tick:02d}: ({s.ball_pos.x:5.1f}m, {s.ball_pos.y:5.1f}m) [{carrier_str}]")

    print("\n" + "=" * 60)
    print("Demo completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()
