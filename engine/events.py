"""engine/events.py — Fouls, card severity calculation, and discipline resolution."""
from __future__ import annotations

import random
from dataclasses import dataclass
from enum import Enum, auto

import engine.config as cfg
from engine.models import Event, EventType, MatchState, Player, Team, Vec2
from engine.physics import clamp


class FoulSeverity(Enum):
    NORMAL = auto()
    YELLOW = auto()
    RED    = auto()


@dataclass
class FoulResult:
    fouler_id: str
    victim_id: str
    location: Vec2
    severity: FoulSeverity
    denied_scoring_opportunity: bool = False


def check_is_behind(tackler_pos: Vec2, carrier_pos: Vec2, carrier_heading: Vec2 | None = None) -> bool:
    """Return True if tackler approaches the carrier from behind.

    If carrier heading is not provided, assumes carrier is facing opponent's goal or +x.
    """
    to_carrier = carrier_pos - tackler_pos
    if to_carrier.length() == 0.0:
        return False

    if carrier_heading is not None and carrier_heading.length() > 0.0:
        heading = carrier_heading.normalized()
    else:
        # Default heading: rightward towards goal (+x)
        heading = Vec2(1.0, 0.0)

    # Dot product of approach direction with carrier heading: positive means tackling from behind
    dot = to_carrier.normalized().dot(heading)
    return dot > cfg.BEHIND_ANGLE_THRESHOLD


def is_denying_goal_opportunity(
    carrier: Player,
    defending_team: Team,
    goal_line_x: float,
) -> bool:
    """Return True if carrier is in goal scoring zone with < 2 defenders closer to goal."""
    dist_to_goal = abs(carrier.pos.x - goal_line_x)
    if dist_to_goal > cfg.GOAL_SCORING_ZONE:
        return False

    # Count defending players closer to the goal line than carrier
    defenders_closer = 0
    for d in defending_team.players:
        if abs(d.pos.x - goal_line_x) < dist_to_goal:
            defenders_closer += 1

    return defenders_closer < 2


def check_foul(
    tackler: Player,
    ball_carrier: Player,
    tackle_succeeded: bool,
    tactic: cfg.TacticConfig,
    location: Vec2,
    rng: random.Random,
    carrier_heading: Vec2 | None = None,
    defending_team: Team | None = None,
    goal_line_x: float = 105.0,
) -> FoulResult | None:
    """Determine if a tackle results in a foul and calculate severity.

    Formula:
    foul_chance = BASE_FOUL
                + tackler.aggression * AGGRESSION_W
                + (0 if tackle_succeeded else FAILED_TACKLE_BONUS)
                + (BEHIND_TACKLE_BONUS if from behind)
                - tackler.tackling * SKILL_W
    foul_chance *= tactic.foul_chance_mult
    clamp to [0, MAX_FOUL_CHANCE]
    """
    is_behind = check_is_behind(tackler.pos, ball_carrier.pos, carrier_heading)

    foul_chance = (
        cfg.BASE_FOUL
        + tackler.aggression * cfg.AGGRESSION_W
        + (0.0 if tackle_succeeded else cfg.FAILED_TACKLE_BONUS)
        + (cfg.BEHIND_TACKLE_BONUS if is_behind else 0.0)
        - tackler.tackling * cfg.SKILL_W
    )
    foul_chance *= tactic.foul_chance_mult
    foul_chance = clamp(foul_chance, 0.0, cfg.MAX_FOUL_CHANCE)

    if rng.random() >= foul_chance:
        return None

    # Determine severity (NORMAL, YELLOW, or RED)
    dogso = False
    if defending_team is not None:
        dogso = is_denying_goal_opportunity(ball_carrier, defending_team, goal_line_x)

    # Base card chances
    red_chance = cfg.CARD_BASE_RED
    if dogso:
        red_chance += cfg.DOGSO_RED_BONUS
    if is_behind:
        red_chance += cfg.CARD_BEHIND_RED_BONUS

    yellow_chance = cfg.CARD_BASE_YELLOW + (tackler.aggression * cfg.CARD_AGGRESSION_W)
    if is_behind:
        yellow_chance += cfg.CARD_BEHIND_BONUS

    roll = rng.random()
    if roll < red_chance:
        severity = FoulSeverity.RED
    elif roll < (red_chance + yellow_chance):
        severity = FoulSeverity.YELLOW
    else:
        severity = FoulSeverity.NORMAL

    return FoulResult(
        fouler_id=tackler.id,
        victim_id=ball_carrier.id,
        location=location,
        severity=severity,
        denied_scoring_opportunity=dogso,
    )


def nominate_goalkeeper(team: Team) -> Player | None:
    """NOMINATE_KEEPER Rule:

    When a team loses its GK to a red card (or has no GK), nominate the outfield
    player with the highest combined positioning + strength + aerial skills.
    That player's position is reassigned to 'GK'.
    """
    if not team.players:
        return None
    gk = next((p for p in team.players if p.position.upper() == "GK"), None)
    if gk is not None:
        return gk

    # Pick best candidate
    best_candidate = max(
        team.players,
        key=lambda p: (p.positioning * 1.5 + p.strength + p.aerial),
    )
    best_candidate.position = "GK"
    return best_candidate


def apply_discipline(
    state: MatchState,
    foul: FoulResult,
    tick: int = 0,
) -> list[Event]:
    """Record foul and card progression, updating state and team rosters.

    If a player receives a second yellow or straight red, they are removed from
    the pitch roster and placed in state.red_cards. If a GK is sent off,
    an outfield player is nominated as keeper.
    """
    events: list[Event] = []
    pid = foul.fouler_id

    # 1. Increment foul count
    state.fouls_committed[pid] = state.fouls_committed.get(pid, 0) + 1
    events.append(Event(
        type=EventType.FOUL,
        tick=tick,
        player_ids=[foul.fouler_id, foul.victim_id],
        details={"location": foul.location, "severity": foul.severity.name},
    ))

    # 2. Check cards
    team = state.home_team if any(p.id == pid for p in state.home_team.players) else state.away_team

    if foul.severity == FoulSeverity.RED:
        state.red_cards.add(pid)
        events.append(Event(type=EventType.RED_CARD, tick=tick, player_ids=[pid], details={"reason": "straight_red"}))
        _eject_player(team, pid)
    elif foul.severity == FoulSeverity.YELLOW:
        cur_yellows = state.yellow_cards.get(pid, 0) + 1
        state.yellow_cards[pid] = cur_yellows
        events.append(Event(type=EventType.YELLOW_CARD, tick=tick, player_ids=[pid], details={"count": cur_yellows}))
        if cur_yellows >= 2:
            state.red_cards.add(pid)
            events.append(Event(type=EventType.RED_CARD, tick=tick, player_ids=[pid], details={"reason": "second_yellow"}))
            _eject_player(team, pid)

    return events


def _eject_player(team: Team, player_id: str) -> None:
    """Remove ejected player from pitch and nominate outfield keeper if GK was ejected."""
    ejected_gk = False
    for i, p in enumerate(team.players):
        if p.id == player_id:
            if p.position.upper() == "GK":
                ejected_gk = True
            del team.players[i]
            break

    if ejected_gk and team.players:
        nominate_goalkeeper(team)
