"""engine/formations.py — Formation loader, coordinate converters, and team placement.

Coordinate convention
---------------------
Formation data uses team-local normalised coordinates:
  x=0  own goal line,  x=1  opponent's goal line
  y=0  team's LEFT touchline,  y=1  team's RIGHT touchline
  (facing the opponent's goal)

Home team (attacks toward +x):  pitch = (x_norm * W,  y_norm * H)
Away team (mirrors both axes):   pitch = ((1-x_norm)*W, (1-y_norm)*H)
  — so the away team's "left" stays geometrically opposite to home's "left".
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import engine.config as cfg
from engine.models import Player, Team, Vec2

_FORMATIONS_DIR = Path(__file__).parent.parent / "data" / "formations"


@dataclass(frozen=True)
class RoleData:
    id: str                  # e.g. "lb", "gk"
    position: str            # display position e.g. "LB", "GK"
    anchor: Vec2             # normalised [0,1]²; team-local
    attack_offset: Vec2      # added when team has ball (normalised)
    defence_offset: Vec2     # added when opponent has ball (normalised)
    ball_shift: Vec2         # (kx,ky); scales ball displacement from centre
    press_radius_m: float    # metres; auto-press if opp carrier within this
    max_roam_m: float        # metres; target clamped this far from anchor


def to_pitch(local: Vec2, team_side: str) -> Vec2:
    """Convert team-local normalised [0,1]² → pitch metres."""
    if team_side == "home":
        return Vec2(local.x * cfg.PITCH_WIDTH, local.y * cfg.PITCH_HEIGHT)
    elif team_side == "away":
        return Vec2((1.0 - local.x) * cfg.PITCH_WIDTH,
                    (1.0 - local.y) * cfg.PITCH_HEIGHT)
    else:
        raise ValueError(f"Unknown team_side '{team_side}', expected 'home' or 'away'")


def from_pitch(pitch: Vec2, team_side: str) -> Vec2:
    """Inverse of to_pitch: pitch metres → team-local normalised [0,1]²."""
    if team_side == "home":
        return Vec2(pitch.x / cfg.PITCH_WIDTH, pitch.y / cfg.PITCH_HEIGHT)
    elif team_side == "away":
        return Vec2(1.0 - pitch.x / cfg.PITCH_WIDTH,
                    1.0 - pitch.y / cfg.PITCH_HEIGHT)
    else:
        raise ValueError(f"Unknown team_side '{team_side}', expected 'home' or 'away'")


def load_formation(name: str) -> list[RoleData]:
    """Load a formation by name (e.g. '4-3-3') from data/formations/."""
    path = _FORMATIONS_DIR / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(f"Formation file not found: {path}")

    with path.open(encoding="utf-8") as fh:
        raw = json.load(fh)

    roles_raw = raw.get("roles", [])

    if len(roles_raw) != 11:
        raise ValueError(
            f"Formation '{name}' must have exactly 11 roles, got {len(roles_raw)}"
        )

    ids = [r["id"] for r in roles_raw]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Formation '{name}' has duplicate role ids: {ids}")

    gk_count = sum(1 for r in roles_raw if r.get("position", "").upper() == "GK")
    if gk_count != 1:
        raise ValueError(
            f"Formation '{name}' must have exactly 1 GK, found {gk_count}"
        )

    roles: list[RoleData] = []
    for r in roles_raw:
        ax, ay = r["anchor"]
        aox, aoy = r["attack_offset"]
        dox, doy = r["defence_offset"]
        bsx, bsy = r["ball_shift"]
        pr = float(r["press_radius_m"])
        mr = float(r["max_roam_m"])

        for name_v, v in [("anchor_x", ax), ("anchor_y", ay)]:
            if not (0.0 <= v <= 1.0):
                raise ValueError(
                    f"Role '{r['id']}': {name_v}={v} outside [0,1]"
                )
        if pr < 0 or mr < 0:
            raise ValueError(
                f"Role '{r['id']}': press_radius_m and max_roam_m must be >= 0"
            )

        roles.append(RoleData(
            id=r["id"],
            position=r["position"],
            anchor=Vec2(ax, ay),
            attack_offset=Vec2(aox, aoy),
            defence_offset=Vec2(dox, doy),
            ball_shift=Vec2(bsx, bsy),
            press_radius_m=pr,
            max_roam_m=mr,
        ))

    return roles


def place_team(team: Team, roles: list[RoleData], team_side: str) -> None:
    """Set each player's pos and role_id based on the formation roles."""
    role_by_id = {r.id: r for r in roles}
    # If players don't have role_id assigned, assign in order if lengths match
    unassigned = [p for p in team.players if not p.role_id]
    if unassigned and len(team.players) == len(roles):
        for p, r in zip(team.players, roles):
            p.role_id = r.id
            p.position = r.position

    for player in team.players:
        role = role_by_id.get(player.role_id)
        if role is not None:
            player.pos = to_pitch(role.anchor, team_side)


def get_role(roles: list[RoleData], role_id: str) -> RoleData | None:
    """Return the RoleData with the given id, or None."""
    for r in roles:
        if r.id == role_id:
            return r
    return None

