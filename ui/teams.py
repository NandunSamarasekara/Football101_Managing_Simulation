"""ui/teams.py — Default squads used by the UI (skills are hard-coded for now)."""
from __future__ import annotations

from engine.formations import load_formation
from engine.models import Player, Team, Vec2

SURNAMES = {
    "home": ["Alvarez", "Brandt", "Costa", "Dubois", "Eriksen", "Fofana",
             "Garcia", "Haaland", "Ito", "Jansen", "Kovac"],
    "away": ["Abara", "Bianchi", "Chukwu", "Dahl", "Evans", "Ferrari",
             "Gomez", "Hughes", "Ivanov", "Jones", "Keita"],
}


def _make_player(pid: str, name: str, role_id: str, position: str, team_id: str) -> Player:
    pos = position.upper()
    is_gk, is_st = pos == "GK", pos == "ST"
    is_w = pos in ("LW", "RW")
    is_mid = pos in ("CM", "LCM", "RCM", "CDM")
    is_def = pos in ("CB", "LCB", "RCB", "LB", "RB")
    return Player(
        id=pid, name=name, position=position, team_id=team_id, pos=Vec2(0.0, 0.0),
        speed=68 if (is_w or is_st) else 60,
        passing=75 if is_mid else (72 if is_w else (65 if is_st else (50 if is_gk else 60))),
        dribbling=72 if (is_w or is_st) else 62,
        tackling=70 if is_def else 55,
        ball_control=72 if (is_mid or is_st or is_w) else 60,
        finishing=82 if is_st else (72 if is_w else (62 if is_mid else (15 if is_gk else 40))),
        positioning=72, aggression=55, stamina=85, strength=70, aerial=65,
        energy=100.0, role_id=role_id,
    )


def create_team(team_id: str, team_name: str, tactic: str, formation: str = "4-3-3") -> Team:
    roles = load_formation(formation)
    names = SURNAMES[team_id]
    players = [
        _make_player(f"{team_id}_{r.id}", names[i % len(names)], r.id, r.position, team_id)
        for i, r in enumerate(roles)
    ]
    return Team(id=team_id, name=team_name, players=players,
                formation_name=formation, tactic=tactic)
