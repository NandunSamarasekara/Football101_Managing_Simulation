"""engine/physics.py — Ball movement and geometric helpers.

No Pygame or UI imports allowed here.
All helpers are pure functions; randomness is never introduced here.
"""
from __future__ import annotations

import engine.config as cfg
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


def ball_exit_point(prev: Vec2, cur: Vec2) -> tuple[Vec2, str] | None:
    """Return where the ball crossed the pitch boundary moving from *prev* to *cur*.

    Returns ``None`` if *cur* is still inside the pitch (the boundary itself counts
    as inside).  Otherwise returns ``(point, kind)`` where *point* lies exactly on
    the first boundary line crossed and *kind* is ``"sideline"`` (y = 0 or
    PITCH_HEIGHT) or ``"goal_line"`` (x = 0 or PITCH_WIDTH).
    """
    w, h = cfg.PITCH_WIDTH, cfg.PITCH_HEIGHT
    if 0.0 <= cur.x <= w and 0.0 <= cur.y <= h:
        return None

    d = cur - prev
    # (t along the segment, kind, boundary value, axis)
    candidates: list[tuple[float, str, float, str]] = []
    if cur.x < 0.0 and d.x != 0.0:
        candidates.append(((0.0 - prev.x) / d.x, "goal_line", 0.0, "x"))
    if cur.x > w and d.x != 0.0:
        candidates.append(((w - prev.x) / d.x, "goal_line", w, "x"))
    if cur.y < 0.0 and d.y != 0.0:
        candidates.append(((0.0 - prev.y) / d.y, "sideline", 0.0, "y"))
    if cur.y > h and d.y != 0.0:
        candidates.append(((h - prev.y) / d.y, "sideline", h, "y"))

    if not candidates:  # degenerate (e.g. started outside): snap the current point
        point = Vec2(clamp(cur.x, 0.0, w), clamp(cur.y, 0.0, h))
        kind = "goal_line" if (cur.x < 0.0 or cur.x > w) else "sideline"
        return point, kind

    t, kind, value, axis = min(candidates, key=lambda c: max(c[0], 0.0))
    t = clamp(t, 0.0, 1.0)
    point = prev + d * t
    if axis == "x":
        point = Vec2(value, clamp(point.y, 0.0, h))
    else:
        point = Vec2(clamp(point.x, 0.0, w), value)
    return point, kind


def shot_distance(pos: Vec2, goal_x: float) -> float:
    """Straight-line distance from *pos* to the centre of the goal mouth at x = *goal_x*.

    This is the single definition of "shooting range": the engine, the UI and the bots
    all compare it against ``cfg.SHOOT_MAX_RANGE``.
    """
    return pos.distance_to(Vec2(goal_x, cfg.GOAL_MOUTH_Y_CENTER))
