"""engine/physics.py — Ball movement and geometric helpers.

No Pygame or UI imports allowed here.
All helpers are pure functions; randomness is never introduced here.
"""
from __future__ import annotations

from engine.models import Vec2


def point_to_segment_distance(point: Vec2, seg_start: Vec2, seg_end: Vec2) -> float:
    """Return the shortest distance from *point* to the line segment [seg_start, seg_end].

    Uses the standard projection formula; falls back to endpoint distances when
    the segment has zero length or the projection lies outside [0, 1].
    """
    seg = seg_end - seg_start
    seg_len_sq = seg.dot(seg)

    if seg_len_sq == 0.0:
        # Degenerate segment: treat as a point
        return point.distance_to(seg_start)

    # Parameter t of the closest point on the infinite line
    t = (point - seg_start).dot(seg) / seg_len_sq
    t = max(0.0, min(1.0, t))

    closest = seg_start + seg * t
    return point.distance_to(closest)


def clamp(value: float, lo: float, hi: float) -> float:
    """Return *value* clamped to [lo, hi]."""
    return max(lo, min(hi, value))
