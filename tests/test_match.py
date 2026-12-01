"""tests/test_match.py — Tests for MatchController, prompt flow, defaults, full bot match, and determinism."""
from __future__ import annotations

import copy
import random
import pytest

from engine.formations import load_formation, place_team
from engine.match import MatchController, default_choice
from engine.models import EventType, GamePhase, Player, Team, Vec2
from engine.orders import TeamOrders
from engine.setpieces import CornerAttackChoice, CornerDefendChoice


def make_player(**overrides) -> Player:
    defaults = dict(
        id="p1",
        name="Player",
        position="CM",
        team_id="home",
        pos=Vec2(52.5, 34.0),
        speed=60,
        passing=70,
        dribbling=65,
        tackling=55,
        ball_control=70,
        finishing=65,
        positioning=70,
        aggression=50,
        stamina=75,
        strength=65,
        aerial=65,
        energy=100.0,
        role_id="cm",
    )
    defaults.update(overrides)
    return Player(**defaults)


def create_teams() -> tuple[Team, Team]:
    roles = load_formation("4-3-3")
    home_players = [make_player(id=f"h_{r.id}", role_id=r.id, position=r.position, team_id="home") for r in roles]
    away_players = [make_player(id=f"a_{r.id}", role_id=r.id, position=r.position, team_id="away") for r in roles]

    home = Team(id="home", name="Home", players=home_players)
    away = Team(id="away", name="Away", players=away_players)
    place_team(home, roles, "home")
    place_team(away, roles, "away")
    return home, away


class TestMatchController:
    def test_submitting_orders_in_wrong_phase_raises(self):
        controller = MatchController()
        home, away = create_teams()
        controller.start(home, away, seed=42)

        # Game starts in KICKOFF
        assert controller.state.game_phase == GamePhase.KICKOFF
        with pytest.raises(ValueError, match="Cannot submit normal turn in phase KICKOFF"):
            controller.submit_turn(TeamOrders(), TeamOrders())

    def test_timeout_uses_defaults(self):
        controller = MatchController()
        home, away = create_teams()
        controller.start(home, away, seed=42)

        # Kickoff with None defaults
        res_kickoff = controller.submit_setpiece(None, None)
        assert res_kickoff.next_phase == GamePhase.PLAYING

        # Normal turn with None defaults
        res_turn = controller.submit_turn(None, None)
        assert res_turn is not None
        assert len(res_turn.snapshots) > 0

    def test_determinism_full_bot_match(self):
        """Same seed and choices give identical match log."""
        def run_sim(seed: int):
            controller = MatchController()
            home, away = create_teams()
            controller.start(home, away, seed=seed)

            # Run 15 turns
            for _ in range(15):
                phase = controller.state.game_phase
                if phase == GamePhase.FULL_TIME:
                    break
                elif phase == GamePhase.PLAYING:
                    controller.submit_turn(None, None)
                else:
                    controller.submit_setpiece(None, None)
            return controller.match_log

        log1 = run_sim(999)
        log2 = run_sim(999)

        assert log1.final_score == log2.final_score
        assert len(log1.events) == len(log2.events)
        for e1, e2 in zip(log1.events, log2.events):
            assert e1.type == e2.type
            assert e1.tick == e2.tick
            assert e1.player_ids == e2.player_ids

    @pytest.mark.parametrize("seed", [101, 202, 303])
    def test_full_bot_match_integrity(self, seed: int):
        """Full simulated match with bot runs to FULL_TIME, consistent score and events."""
        controller = MatchController()
        home, away = create_teams()
        controller.start(home, away, seed=seed)

        max_steps = 150
        steps = 0
        while controller.state.game_phase != GamePhase.FULL_TIME and steps < max_steps:
            steps += 1
            prompt = controller.current_prompt()
            phase = controller.state.game_phase

            if phase == GamePhase.PLAYING:
                controller.submit_turn(None, None)
            elif phase in (GamePhase.THROW_IN, GamePhase.GOAL_KICK, GamePhase.CORNER, GamePhase.FREE_KICK, GamePhase.PENALTY, GamePhase.KICKOFF):
                controller.submit_setpiece(None, None)

        assert controller.state.game_phase == GamePhase.FULL_TIME
        log = controller.match_log
        assert log is not None

        # Verify event consistency
        # 1. Number of GOAL events matches score sum
        goal_events = [e for e in log.events if e.type == EventType.GOAL]
        assert len(goal_events) == (log.final_score[0] + log.final_score[1])



@pytest.mark.parametrize("seed", [31, 38, 54, 57])
def test_full_bot_match_completes_without_crashing(seed):
    """Regression: these seeds used to crash (whistle during set piece, or a team reduced to 1 player)."""
    import random
    from ui.bot import bot_orders
    from ui.teams import create_team

    c = MatchController()
    c.start(create_team("home", "H", "possession"), create_team("away", "A", "high_press"), seed=seed)
    rng = random.Random(seed + 1)
    for _ in range(600):
        if c.state.game_phase == GamePhase.FULL_TIME:
            break
        if c.state.game_phase == GamePhase.PLAYING:
            c.submit_turn(bot_orders(c.state.home_team, c.state, rng), bot_orders(c.state.away_team, c.state, rng))
        else:
            c.submit_setpiece()
    assert c.state.game_phase == GamePhase.FULL_TIME


def test_bots_never_issue_orders_the_engine_rejects():
    import random
    from ui.bot import bot_orders
    from ui.teams import create_team

    rejected = []
    for seed in range(6):
        c = MatchController()
        c.start(create_team("home", "H", "possession"), create_team("away", "A", "high_press"), seed=seed)
        rng = random.Random(seed + 1)
        for _ in range(400):
            if c.state.game_phase == GamePhase.FULL_TIME:
                break
            if c.state.game_phase == GamePhase.PLAYING:
                res = c.submit_turn(bot_orders(c.state.home_team, c.state, rng), bot_orders(c.state.away_team, c.state, rng))
                rejected += [e.details for e in res.event_log if e.type == EventType.ORDER_REJECTED]
            else:
                c.submit_setpiece()
    assert rejected == []
