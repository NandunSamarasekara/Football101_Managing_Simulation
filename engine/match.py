"""engine/match.py — MatchController, TurnPrompt, MatchLog, and default choices.

Coordinates match turns, set pieces, manager choice collection, and post-match summaries.
"""
from __future__ import annotations

import copy
import random
from dataclasses import dataclass, field
from typing import Any

import engine.config as cfg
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
    TurnResult,
    Vec2,
)
from engine.orders import TeamOrders
from engine.setpieces import (
    CornerAttackChoice,
    CornerDefendChoice,
    FreeKickAttackChoice,
    FreeKickDefendChoice,
    GoalKickAttackChoice,
    GoalKickDefendChoice,
    PenaltyAttackChoice,
    PenaltyDefendChoice,
    SetPieceResult,
    ThrowInAttackChoice,
    ThrowInDefendChoice,
    place_players_for_setpiece,
    resolve_corner,
    resolve_free_kick,
    resolve_goal_kick,
    resolve_kickoff,
    resolve_penalty,
    resolve_throw_in,
    suggest_wall_size,
)
from engine.simulation import simulate_turn
from engine.state_machine import get_defending_goal_x, reset_to_kickoff


@dataclass
class TurnPrompt:
    phase: GamePhase
    attacking_team_id: str
    defending_team_id: str
    expected_choice_type_atk: str
    expected_choice_type_def: str
    legal_takers: list[str]
    legal_options: dict[str, Any]
    time_limit_seconds: float = 30.0


@dataclass
class MatchLog:
    home_team_id: str
    away_team_id: str
    final_score: tuple[int, int]
    events: list[Event] = field(default_factory=list)
    possession_ticks: dict[str, int] = field(default_factory=lambda: {"home": 0, "away": 0})
    shots: dict[str, int] = field(default_factory=lambda: {"home": 0, "away": 0})
    fouls: dict[str, int] = field(default_factory=lambda: {"home": 0, "away": 0})
    yellow_cards: dict[str, int] = field(default_factory=lambda: {"home": 0, "away": 0})
    red_cards: dict[str, int] = field(default_factory=lambda: {"home": 0, "away": 0})

    def summary(self) -> dict[str, Any]:
        tot_pos = self.possession_ticks["home"] + self.possession_ticks["away"]
        home_pos_pct = round((self.possession_ticks["home"] / tot_pos * 100.0), 1) if tot_pos > 0 else 50.0
        away_pos_pct = round((self.possession_ticks["away"] / tot_pos * 100.0), 1) if tot_pos > 0 else 50.0

        return {
            "score": self.final_score,
            "possession_pct": {self.home_team_id: home_pos_pct, self.away_team_id: away_pos_pct},
            "shots": self.shots,
            "fouls": self.fouls,
            "yellow_cards": self.yellow_cards,
            "red_cards": self.red_cards,
            "total_events": len(self.events),
        }


def default_choice(phase: GamePhase, state: MatchState, team_id: str) -> Any:
    """Generate sensible automatic choices if a manager submits nothing or times out."""
    atk_team_id = state.restart_team_id or state.home_team.id
    is_attacker = (team_id == atk_team_id)
    team = state.home_team if team_id == state.home_team.id else state.away_team
    opp_team = state.away_team if team_id == state.home_team.id else state.home_team

    if phase == GamePhase.PLAYING:
        return TeamOrders(tactic=team.tactic)

    elif phase == GamePhase.THROW_IN:
        if is_attacker:
            outfield = [p for p in team.players if p.position.upper() != "GK"]
            ball_pos = state.restart_pos or state.ball.pos
            taker = min(outfield or team.players, key=lambda p: p.pos.distance_to(ball_pos))
            teammates = [p for p in team.players if p.id != taker.id]
            target_p = min(teammates, key=lambda p: p.pos.distance_to(ball_pos))
            return ThrowInAttackChoice(taker_id=taker.id, target_player_id=target_p.id, long_throw=False)
        return ThrowInDefendChoice(marking="loose")

    elif phase == GamePhase.GOAL_KICK:
        if is_attacker:
            return GoalKickAttackChoice(kind="short")
        return GoalKickDefendChoice(press_high=False)

    elif phase == GamePhase.CORNER:
        if is_attacker:
            taker = team.players[-1]
            runners = [p.id for p in team.players[:4]]
            return CornerAttackChoice(taker_id=taker.id, delivery="NEAR_POST", box_runners=runners)
        return CornerDefendChoice(marking="ZONAL", near_post_man=True)

    elif phase == GamePhase.FREE_KICK:
        ball_pos = state.restart_pos or state.ball.pos
        target_goal_x = get_defending_goal_x(opp_team.id, state)
        dist = abs(ball_pos.x - target_goal_x)
        if is_attacker:
            best_finisher = max(team.players, key=lambda p: p.finishing)
            if dist <= cfg.DIRECT_FK_MAX_DIST:
                return FreeKickAttackChoice(taker_id=best_finisher.id, kind="DIRECT_SHOT")
            else:
                return FreeKickAttackChoice(taker_id=best_finisher.id, kind="CROSS_TO_BOX")
        wall_size = suggest_wall_size(dist)
        return FreeKickDefendChoice(wall_size=wall_size, keeper_side="CENTRE")

    elif phase == GamePhase.PENALTY:
        if is_attacker:
            best_finisher = max(team.players, key=lambda p: p.finishing)
            return PenaltyAttackChoice(shooter_id=best_finisher.id, direction="CENTRE", power="PLACED")
        return PenaltyDefendChoice(dive="CENTRE")

    return None


class MatchController:
    """Orchestrates match initialization, prompt generation, and turn/set-piece resolution."""

    def __init__(self) -> None:
        self.state: MatchState | None = None
        self.rng: random.Random = random.Random()
        self.match_log: MatchLog | None = None

    def start(self, home_team: Team, away_team: Team, seed: int = 42) -> MatchState:
        """Initialize a new match with the given teams and fixed seed."""
        self.rng = random.Random(seed)

        home_roles = load_formation(home_team.formation_name)
        away_roles = load_formation(away_team.formation_name)
        place_team(home_team, home_roles, "home")
        place_team(away_team, away_roles, "away")

        ball = Ball(pos=Vec2(cfg.PITCH_WIDTH / 2.0, cfg.PITCH_HEIGHT / 2.0))
        self.state = MatchState(
            home_team=home_team,
            away_team=away_team,
            ball=ball,
            game_phase=GamePhase.KICKOFF,
            restart_team_id=home_team.id,
            home_attacks_positive_x=True,
        )
        reset_to_kickoff(self.state, home_team.id)

        self.match_log = MatchLog(
            home_team_id=home_team.id,
            away_team_id=away_team.id,
            final_score=(0, 0),
        )
        return self.state

    def current_prompt(self) -> TurnPrompt:
        """Return metadata describing what choices the UI should prompt managers for next."""
        if self.state is None:
            raise RuntimeError("Match has not been started. Call start() first.")

        phase = self.state.game_phase
        atk_team_id = self.state.restart_team_id or self.state.home_team.id
        def_team_id = self.state.away_team.id if atk_team_id == self.state.home_team.id else self.state.home_team.id
        atk_team = self.state.home_team if atk_team_id == self.state.home_team.id else self.state.away_team

        # Position players for upcoming set piece if needed
        if phase not in (GamePhase.PLAYING, GamePhase.FULL_TIME):
            place_players_for_setpiece(self.state, phase)

        if phase == GamePhase.PLAYING:
            return TurnPrompt(
                phase=phase,
                attacking_team_id=atk_team_id,
                defending_team_id=def_team_id,
                expected_choice_type_atk="TeamOrders",
                expected_choice_type_def="TeamOrders",
                legal_takers=[p.id for p in atk_team.players],
                legal_options={"max_orders": 3},
            )

        elif phase == GamePhase.THROW_IN:
            outfield = [p.id for p in atk_team.players if p.position.upper() != "GK"]
            return TurnPrompt(
                phase=phase,
                attacking_team_id=atk_team_id,
                defending_team_id=def_team_id,
                expected_choice_type_atk="ThrowInAttackChoice",
                expected_choice_type_def="ThrowInDefendChoice",
                legal_takers=outfield,
                legal_options={"long_throw_min_strength": cfg.LONG_THROW_MIN_STRENGTH},
            )

        elif phase == GamePhase.GOAL_KICK:
            gk = [p.id for p in atk_team.players if p.position.upper() == "GK"]
            return TurnPrompt(
                phase=phase,
                attacking_team_id=atk_team_id,
                defending_team_id=def_team_id,
                expected_choice_type_atk="GoalKickAttackChoice",
                expected_choice_type_def="GoalKickDefendChoice",
                legal_takers=gk or [atk_team.players[0].id],
                legal_options={"kinds": ["short", "long_to_zone", "target_player"], "zones": ["LEFT", "CENTRE", "RIGHT"]},
            )

        elif phase == GamePhase.CORNER:
            return TurnPrompt(
                phase=phase,
                attacking_team_id=atk_team_id,
                defending_team_id=def_team_id,
                expected_choice_type_atk="CornerAttackChoice",
                expected_choice_type_def="CornerDefendChoice",
                legal_takers=[p.id for p in atk_team.players],
                legal_options={
                    "deliveries": ["NEAR_POST", "FAR_POST", "SHORT", "EDGE_OF_BOX"],
                    "markings": ["ZONAL", "MAN", "MIXED"],
                    "max_runners": 4,
                },
            )

        elif phase == GamePhase.FREE_KICK:
            ball_pos = self.state.restart_pos or self.state.ball.pos
            opp_def_x = get_defending_goal_x(def_team_id, self.state)
            dist = abs(ball_pos.x - opp_def_x)
            direct_legal = dist <= cfg.DIRECT_FK_MAX_DIST
            kinds = ["CROSS_TO_BOX", "SHORT_PASS"]
            if direct_legal:
                kinds.append("DIRECT_SHOT")
            return TurnPrompt(
                phase=phase,
                attacking_team_id=atk_team_id,
                defending_team_id=def_team_id,
                expected_choice_type_atk="FreeKickAttackChoice",
                expected_choice_type_def="FreeKickDefendChoice",
                legal_takers=[p.id for p in atk_team.players],
                legal_options={"kinds": kinds, "suggested_wall": suggest_wall_size(dist), "max_wall": 5},
            )

        elif phase == GamePhase.PENALTY:
            return TurnPrompt(
                phase=phase,
                attacking_team_id=atk_team_id,
                defending_team_id=def_team_id,
                expected_choice_type_atk="PenaltyAttackChoice",
                expected_choice_type_def="PenaltyDefendChoice",
                legal_takers=[p.id for p in atk_team.players],
                legal_options={
                    "directions": ["LEFT", "CENTRE", "RIGHT"],
                    "powers": ["PLACED", "POWER"],
                    "dives": ["LEFT", "CENTRE", "RIGHT", "STAY"],
                },
            )

        else:  # KICKOFF or FULL_TIME
            return TurnPrompt(
                phase=phase,
                attacking_team_id=atk_team_id,
                defending_team_id=def_team_id,
                expected_choice_type_atk="None",
                expected_choice_type_def="None",
                legal_takers=[],
                legal_options={},
            )

    def submit_turn(self, home_orders: TeamOrders | None = None, away_orders: TeamOrders | None = None) -> TurnResult:
        """Resolve a 10s simulated turn when phase is PLAYING."""
        if self.state is None:
            raise RuntimeError("Match not started.")
        if self.state.game_phase != GamePhase.PLAYING:
            raise ValueError(f"Cannot submit normal turn in phase {self.state.game_phase.name}.")

        if home_orders is None:
            home_orders = default_choice(GamePhase.PLAYING, self.state, self.state.home_team.id)
        if away_orders is None:
            away_orders = default_choice(GamePhase.PLAYING, self.state, self.state.away_team.id)

        res = simulate_turn(self.state, orders_home=home_orders, orders_away=away_orders, rng=self.rng)
        self._record_events(res.event_log, res.snapshots)
        return res

    def submit_setpiece(self, home_choice: Any = None, away_choice: Any = None) -> SetPieceResult:
        """Resolve a mini-turn set piece when phase is not PLAYING."""
        if self.state is None:
            raise RuntimeError("Match not started.")
        phase = self.state.game_phase
        if phase == GamePhase.PLAYING:
            raise ValueError("Cannot submit set piece choice when game phase is PLAYING.")
        if phase == GamePhase.FULL_TIME:
            raise ValueError("Match is already FULL_TIME.")

        atk_team_id = self.state.restart_team_id or self.state.home_team.id
        is_home_atk = (atk_team_id == self.state.home_team.id)

        atk_choice = (home_choice if is_home_atk else away_choice) or default_choice(phase, self.state, atk_team_id)
        def_team_id = self.state.away_team.id if is_home_atk else self.state.home_team.id
        def_choice = (away_choice if is_home_atk else home_choice) or default_choice(phase, self.state, def_team_id)

        place_players_for_setpiece(self.state, phase)

        if phase == GamePhase.THROW_IN:
            if not isinstance(atk_choice, ThrowInAttackChoice) or not isinstance(def_choice, ThrowInDefendChoice):
                raise ValueError(f"Expected ThrowInAttackChoice and ThrowInDefendChoice, got {type(atk_choice)} / {type(def_choice)}")
            res = resolve_throw_in(self.state, atk_choice, def_choice, self.rng)

        elif phase == GamePhase.GOAL_KICK:
            if not isinstance(atk_choice, GoalKickAttackChoice) or not isinstance(def_choice, GoalKickDefendChoice):
                raise ValueError(f"Expected GoalKickAttackChoice and GoalKickDefendChoice, got {type(atk_choice)} / {type(def_choice)}")
            res = resolve_goal_kick(self.state, atk_choice, def_choice, self.rng)

        elif phase == GamePhase.CORNER:
            if not isinstance(atk_choice, CornerAttackChoice) or not isinstance(def_choice, CornerDefendChoice):
                raise ValueError(f"Expected CornerAttackChoice and CornerDefendChoice, got {type(atk_choice)} / {type(def_choice)}")
            res = resolve_corner(self.state, atk_choice, def_choice, self.rng)

        elif phase == GamePhase.FREE_KICK:
            if not isinstance(atk_choice, FreeKickAttackChoice) or not isinstance(def_choice, FreeKickDefendChoice):
                raise ValueError(f"Expected FreeKickAttackChoice and FreeKickDefendChoice, got {type(atk_choice)} / {type(def_choice)}")
            res = resolve_free_kick(self.state, atk_choice, def_choice, self.rng)

        elif phase == GamePhase.PENALTY:
            if not isinstance(atk_choice, PenaltyAttackChoice) or not isinstance(def_choice, PenaltyDefendChoice):
                raise ValueError(f"Expected PenaltyAttackChoice and PenaltyDefendChoice, got {type(atk_choice)} / {type(def_choice)}")
            res = resolve_penalty(self.state, atk_choice, def_choice, self.rng)

        elif phase == GamePhase.KICKOFF:
            res = resolve_kickoff(self.state)

        else:
            raise ValueError(f"Unknown set piece phase {phase.name}")

        self._record_events(res.events)
        return res

    def _record_events(self, events: list[Event], snapshots: list[Any] | None = None) -> None:
        if self.match_log is None or self.state is None:
            return
        self.match_log.final_score = self.state.score
        for e in events:
            # Tag match minute
            e.details["minute"] = self.state.match_minute
            self.match_log.events.append(e)

            if e.type == EventType.SHOT:
                pid = e.player_ids[0] if e.player_ids else None
                team_k = "home" if any(p.id == pid for p in self.state.home_team.players) else "away"
                self.match_log.shots[team_k] = self.match_log.shots.get(team_k, 0) + 1
            elif e.type == EventType.FOUL:
                pid = e.player_ids[0] if e.player_ids else None
                team_k = "home" if any(p.id == pid for p in self.state.home_team.players) else "away"
                self.match_log.fouls[team_k] = self.match_log.fouls.get(team_k, 0) + 1
            elif e.type == EventType.YELLOW_CARD:
                pid = e.player_ids[0] if e.player_ids else None
                team_k = "home" if any(p.id == pid for p in self.state.home_team.players) else "away"
                self.match_log.yellow_cards[team_k] = self.match_log.yellow_cards.get(team_k, 0) + 1
            elif e.type == EventType.RED_CARD:
                pid = e.player_ids[0] if e.player_ids else None
                team_k = "home" if any(p.id == pid for p in self.state.home_team.players) else "away"
                self.match_log.red_cards[team_k] = self.match_log.red_cards.get(team_k, 0) + 1

        if snapshots:
            for s in snapshots:
                if s.carrier_id:
                    k = "home" if any(p.id == s.carrier_id for p in self.state.home_team.players) else "away"
                    self.match_log.possession_ticks[k] += 1

