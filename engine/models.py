"""engine/models.py — Core data models for the football-manager engine.

No Pygame or UI imports allowed here.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any


# ---------------------------------------------------------------------------
# Vec2 — immutable 2-D vector (metres)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Vec2:
    """Immutable 2-D vector in metres.

    Origin is the top-left corner of the pitch.
    x increases to the right, y increases downward.
    """
    x: float
    y: float

    # -- Arithmetic ----------------------------------------------------------

    def __add__(self, other: Vec2) -> Vec2:
        return Vec2(self.x + other.x, self.y + other.y)

    def __sub__(self, other: Vec2) -> Vec2:
        return Vec2(self.x - other.x, self.y - other.y)

    def __mul__(self, scalar: float) -> Vec2:
        return Vec2(self.x * scalar, self.y * scalar)

    def __rmul__(self, scalar: float) -> Vec2:
        return Vec2(self.x * scalar, self.y * scalar)

    def __truediv__(self, scalar: float) -> Vec2:
        return Vec2(self.x / scalar, self.y / scalar)

    def __neg__(self) -> Vec2:
        return Vec2(-self.x, -self.y)

    # -- Geometric helpers ---------------------------------------------------

    def length(self) -> float:
        """Euclidean length of this vector."""
        return math.hypot(self.x, self.y)

    def distance_to(self, other: Vec2) -> float:
        """Euclidean distance from this point to *other*."""
        return (self - other).length()

    def normalized(self) -> Vec2:
        """Return a unit vector in the same direction; (0, 0) → (0, 0)."""
        mag = self.length()
        if mag == 0.0:
            return Vec2(0.0, 0.0)
        return Vec2(self.x / mag, self.y / mag)

    def dot(self, other: Vec2) -> float:
        """Dot product."""
        return self.x * other.x + self.y * other.y

    def __repr__(self) -> str:
        return f"Vec2({self.x:.3f}, {self.y:.3f})"


# ---------------------------------------------------------------------------
# BallState
# ---------------------------------------------------------------------------

class BallState(Enum):
    """Describes the current state of the ball."""
    CARRIED   = auto()   # held by a player (carrier_id is set)
    IN_FLIGHT = auto()   # travelling through air after a pass/shot
    LOOSE     = auto()   # on the ground, not controlled by anyone


# ---------------------------------------------------------------------------
# Ball
# ---------------------------------------------------------------------------

@dataclass
class Ball:
    """The match ball.

    For IN_FLIGHT balls, `target`, `intended_receiver_id`, and `is_aerial`
    carry additional information about the in-flight trajectory.
    """
    pos: Vec2
    velocity: Vec2 = field(default_factory=lambda: Vec2(0.0, 0.0))
    state: BallState = BallState.LOOSE
    carrier_id: str | None = None
    last_touch_team_id: str | None = None

    # IN_FLIGHT metadata (None unless state == BallState.IN_FLIGHT)
    target: Vec2 | None = None
    intended_receiver_id: str | None = None
    is_aerial: bool = False


# ---------------------------------------------------------------------------
# Player
# ---------------------------------------------------------------------------

@dataclass
class Player:
    """A single player on the pitch.

    Skills are integers in the range [0, 100].
    `energy` is a mutable float in [0, 100] representing current stamina.
    `current_order` holds the manager instruction for this tick (or None).
    """
    id: str
    name: str
    position: str       # e.g. "LB", "ST", "GK"
    team_id: str
    pos: Vec2

    # -- Skills (0–100) ------------------------------------------------------
    speed:        int = 50
    passing:      int = 50
    dribbling:    int = 50
    tackling:     int = 50
    ball_control: int = 50
    finishing:    int = 50
    positioning:  int = 50
    aggression:   int = 50
    stamina:      int = 50
    strength:     int = 50
    aerial:       int = 50

    # -- Mutable state -------------------------------------------------------
    energy: float = 100.0          # depletes during the match
    current_order: Any | None = None  # set each turn by the manager or AI
    role_id: str = ""              # formation role ID e.g. "lb", "gk"
    tackle_cooldown: int = 0       # ticks until can tackle again (0 = ready)
    tackle_recovery: int = 0       # ticks of recovery after failed tackle


# ---------------------------------------------------------------------------
# Team
# ---------------------------------------------------------------------------

@dataclass
class Team:
    """One of the two competing teams."""
    id: str
    name: str
    players: list[Player] = field(default_factory=list)
    formation_name: str = "4-3-3"
    tactic: str = "balanced"       # e.g. "attacking", "defensive", "balanced"


# ---------------------------------------------------------------------------
# Match phase & simulation events
# ---------------------------------------------------------------------------

class GamePhase(Enum):
    KICKOFF   = auto()
    PLAYING   = auto()
    THROW_IN  = auto()
    GOAL_KICK = auto()
    CORNER    = auto()
    FREE_KICK = auto()
    PENALTY   = auto()
    FULL_TIME = auto()


class EventType(Enum):
    PASS_STARTED   = auto()
    PASS_COMPLETED = auto()
    INTERCEPTED    = auto()
    BALL_LOOSE     = auto()
    BALL_WON       = auto()
    CARRY_LOST     = auto()
    TACKLE_WON     = auto()
    TACKLE_LOST    = auto()
    SHOT           = auto()
    SAVE           = auto()
    GOAL           = auto()
    BALL_OUT       = auto()
    FOUL           = auto()
    YELLOW_CARD    = auto()
    RED_CARD       = auto()
    HALF_TIME      = auto()
    FULL_TIME      = auto()
    ORDER_REJECTED = auto()   # a manager order was invalid and ignored (details: order, reason)


@dataclass
class Event:
    type: EventType
    tick: int
    player_ids: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class TickSnapshot:
    tick: int
    player_positions: dict[str, Vec2]   # player_id -> pitch pos
    ball_pos: Vec2
    ball_state: BallState
    carrier_id: str | None
    events: list[Event] = field(default_factory=list)


@dataclass
class MatchState:
    home_team: Team
    away_team: Team
    ball: Ball
    score: tuple[int, int] = field(default_factory=lambda: (0, 0))
    clock_seconds: float = 0.0
    game_phase: GamePhase = field(default_factory=lambda: GamePhase.PLAYING)
    possession_team_id: str | None = None
    phase_blends: dict[str, float] = field(default_factory=dict)

    # Task 3 additions
    restart_team_id: str | None = None
    restart_pos: Vec2 | None = None
    restart_reason: str | None = None
    yellow_cards: dict[str, int] = field(default_factory=dict)
    red_cards: set[str] = field(default_factory=set)
    fouls_committed: dict[str, int] = field(default_factory=dict)
    match_minute: int = 0
    half: int = 1
    home_attacks_positive_x: bool = True

    @property
    def red_card(self) -> set[str]:
        return self.red_cards


@dataclass
class TurnResult:
    snapshots: list[TickSnapshot]
    final_state: MatchState
    event_log: list[Event]
