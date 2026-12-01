"""tests/test_events.py — Tests for foul formulas, card progression, 10/9-man rosters, and GK nomination."""
from __future__ import annotations

import random
import pytest

import engine.config as cfg
from engine.events import (
    FoulResult,
    FoulSeverity,
    apply_discipline,
    check_foul,
    nominate_goalkeeper,
)
from engine.formations import load_formation, place_team
from engine.models import (
    Ball,
    BallState,
    EventType,
    GamePhase,
    MatchState,
    Player,
    Team,
    Vec2,
)
from engine.simulation import simulate_turn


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
        finishing=60,
        positioning=70,
        aggression=50,
        stamina=75,
        strength=60,
        aerial=55,
        energy=100.0,
        role_id="cm",
    )
    defaults.update(overrides)
    return Player(**defaults)


def make_match() -> MatchState:
    roles = load_formation("4-3-3")
    home_players = [make_player(id=f"h_{r.id}", role_id=r.id, position=r.position, team_id="home") for r in roles]
    away_players = [make_player(id=f"a_{r.id}", role_id=r.id, position=r.position, team_id="away") for r in roles]

    home_team = Team(id="home", name="Home", players=home_players)
    away_team = Team(id="away", name="Away", players=away_players)
    place_team(home_team, roles, "home")
    place_team(away_team, roles, "away")

    ball = Ball(pos=Vec2(52.5, 34.0), state=BallState.CARRIED, carrier_id=home_players[0].id, last_touch_team_id="home")
    return MatchState(home_team=home_team, away_team=away_team, ball=ball, game_phase=GamePhase.PLAYING)


class TestFoulProbability:
    def test_higher_aggression_increases_foul_chance(self):
        carrier = make_player(id="c", pos=Vec2(50.0, 34.0))
        tackler_calm = make_player(id="t1", pos=Vec2(49.0, 34.0), aggression=10, tackling=60)
        tackler_wild = make_player(id="t2", pos=Vec2(49.0, 34.0), aggression=95, tackling=60)
        tactic = cfg.TACTICS["balanced"]

        runs = 2000
        fouls_calm = sum(1 for s in range(runs) if check_foul(tackler_calm, carrier, False, tactic, carrier.pos, random.Random(s)) is not None)
        fouls_wild = sum(1 for s in range(runs) if check_foul(tackler_wild, carrier, False, tactic, carrier.pos, random.Random(s)) is not None)

        assert fouls_wild > fouls_calm

    def test_failed_tackle_fouls_more_than_successful(self):
        carrier = make_player(id="c", pos=Vec2(50.0, 34.0))
        tackler = make_player(id="t", pos=Vec2(49.0, 34.0), aggression=60, tackling=60)
        tactic = cfg.TACTICS["balanced"]

        runs = 2000
        fouls_success = sum(1 for s in range(runs) if check_foul(tackler, carrier, True, tactic, carrier.pos, random.Random(s)) is not None)
        fouls_failed = sum(1 for s in range(runs) if check_foul(tackler, carrier, False, tactic, carrier.pos, random.Random(s)) is not None)

        assert fouls_failed > fouls_success

    def test_tactic_foul_chance_mult_scales(self):
        carrier = make_player(id="c", pos=Vec2(50.0, 34.0))
        tackler = make_player(id="t", pos=Vec2(49.0, 34.0), aggression=60, tackling=60)

        runs = 2000
        fouls_high_press = sum(1 for s in range(runs) if check_foul(tackler, carrier, False, cfg.TACTICS["high_press"], carrier.pos, random.Random(s)) is not None)
        fouls_possession = sum(1 for s in range(runs) if check_foul(tackler, carrier, False, cfg.TACTICS["possession"], carrier.pos, random.Random(s)) is not None)

        # high_press foul_chance_mult is 1.3, possession is 0.8
        assert fouls_high_press > fouls_possession


class TestCardsAndDiscipline:
    def test_second_yellow_becomes_red_and_removes_player(self):
        match = make_match()
        player = match.home_team.players[1]
        assert len(match.home_team.players) == 11

        foul1 = FoulResult(fouler_id=player.id, victim_id="opp", location=Vec2(50, 34), severity=FoulSeverity.YELLOW)
        events1 = apply_discipline(match, foul1)
        assert any(e.type == EventType.YELLOW_CARD for e in events1)
        assert len(match.home_team.players) == 11
        assert player.id not in match.red_cards

        foul2 = FoulResult(fouler_id=player.id, victim_id="opp", location=Vec2(50, 34), severity=FoulSeverity.YELLOW)
        events2 = apply_discipline(match, foul2)
        assert any(e.type == EventType.RED_CARD for e in events2)
        assert player.id in match.red_cards
        # Player is removed from pitch
        assert len(match.home_team.players) == 10
        assert not any(p.id == player.id for p in match.home_team.players)

    def test_straight_red_ejects_player(self):
        match = make_match()
        player = match.away_team.players[2]
        foul = FoulResult(fouler_id=player.id, victim_id="opp", location=Vec2(50, 34), severity=FoulSeverity.RED)
        events = apply_discipline(match, foul)

        assert any(e.type == EventType.RED_CARD for e in events)
        assert player.id in match.red_cards
        assert len(match.away_team.players) == 10

    def test_ten_and_nine_man_teams_simulate_without_crashing(self):
        match = make_match()
        # Remove 1 home player and 2 away players
        del match.home_team.players[-1]
        del match.away_team.players[-1]
        del match.away_team.players[-1]

        assert len(match.home_team.players) == 10
        assert len(match.away_team.players) == 9

        # Simulate 20 turns
        rng = random.Random(42)
        for _ in range(20):
            res = simulate_turn(match, rng=rng)
            assert res is not None

    def test_gk_red_card_nominates_outfield_keeper(self):
        match = make_match()
        gk = next(p for p in match.home_team.players if p.position.upper() == "GK")
        foul = FoulResult(fouler_id=gk.id, victim_id="opp", location=Vec2(10, 34), severity=FoulSeverity.RED)
        apply_discipline(match, foul)

        assert len(match.home_team.players) == 10
        # Check that a new GK has been nominated among remaining players
        new_gk = next((p for p in match.home_team.players if p.position.upper() == "GK"), None)
        assert new_gk is not None
        assert new_gk.id != gk.id



class TestBehindIsRelativeToAttackingDirection:
    def test_behind_flips_with_carrier_heading(self):
        from engine.events import check_is_behind
        from engine.models import Vec2
        carrier = Vec2(50.0, 34.0)
        behind_for_plus_x = Vec2(47.0, 34.0)     # tackler on the -x side
        assert check_is_behind(behind_for_plus_x, carrier, Vec2(1.0, 0.0)) is True
        assert check_is_behind(behind_for_plus_x, carrier, Vec2(-1.0, 0.0)) is False  # carrier heading -x faces the tackler
        behind_for_minus_x = Vec2(53.0, 34.0)
        assert check_is_behind(behind_for_minus_x, carrier, Vec2(-1.0, 0.0)) is True
