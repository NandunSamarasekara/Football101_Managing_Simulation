"""engine/orders.py — Order types, Order, and TeamOrders validation."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto

from engine.models import Vec2


class OrderType(Enum):
    RUN        = auto()
    SHORT_PASS = auto()
    LONG_PASS  = auto()
    DRIBBLE    = auto()
    TACKLE     = auto()
    SHOOT      = auto()


@dataclass
class Order:
    """A single instruction from the manager to one player."""
    player_id:        str
    type:             OrderType
    target_pos:       Vec2 | None = None
    target_player_id: str | None  = None
    executed:         bool        = False   # set True once the one-off action fires


@dataclass
class TeamOrders:
    """Manager instructions for a single turn. Maximum 3 orders per turn."""
    tactic: str = "balanced"
    orders: list[Order] = field(default_factory=list)

    def __post_init__(self) -> None:
        if len(self.orders) > 3:
            raise ValueError(
                f"TeamOrders allows at most 3 orders per turn, got {len(self.orders)}"
            )

