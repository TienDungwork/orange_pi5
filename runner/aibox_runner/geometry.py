"""Normalized-coordinate geometry shared by the rules."""
from __future__ import annotations

from typing import Any

Point = tuple[float, float]


def to_points(raw: Any) -> list[Point]:
    """[{x,y}, ...] | [[x,y], ...] | {"points"/"polygon"/"line": [...]} -> [(x, y), ...] (clamped to 0..1).

    Values > 1 are treated as pixels only when `raw` is a dict carrying width/height; otherwise clamped.
    """
    width = height = None
    if isinstance(raw, dict):
        width, height = raw.get("width"), raw.get("height")
        raw = raw.get("points") or raw.get("polygon") or raw.get("line") or raw.get("pointPolygon")
    if not isinstance(raw, (list, tuple)):
        return []
    pts: list[Point] = []
    for p in raw:
        if isinstance(p, dict):
            x, y = p.get("x"), p.get("y")
        elif isinstance(p, (list, tuple)) and len(p) >= 2:
            x, y = p[0], p[1]
        else:
            continue
        try:
            fx, fy = float(x), float(y)
        except (TypeError, ValueError):
            continue
        pts.append((fx, fy))
    if width and height and any(x > 1.0 or y > 1.0 for x, y in pts):
        pts = [(x / float(width), y / float(height)) for x, y in pts]
    return [(min(max(x, 0.0), 1.0), min(max(y, 0.0), 1.0)) for x, y in pts]


def polygon_or_none(raw: Any) -> list[Point] | None:
    pts = to_points(raw)
    return pts if len(pts) >= 3 else None


def line_or_none(raw: Any) -> tuple[Point, Point] | None:
    pts = to_points(raw)
    if len(pts) < 2 or pts[0] == pts[1]:
        return None
    return (pts[0], pts[1])


def in_polygon(pt: Point, poly: list[Point] | None) -> bool:
    """Ray casting. No polygon = whole frame (always inside). Points on the frame edge (foot y=1.0) count."""
    if not poly:
        return True
    x, y = pt
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if (yi > y) != (yj > y):
            xin = (xj - xi) * (y - yi) / (yj - yi) + xi
            if x < xin:
                inside = not inside
        j = i
    if inside:
        return True
    # boundary tolerance: polygon edges drawn on the frame border (y=1.0) must include clamped foot points
    return any(_dist_to_segment(pt, poly[i], poly[(i + 1) % n]) < 1e-3 for i in range(n))


def _dist_to_segment(p: Point, a: Point, b: Point) -> float:
    ax, ay = a
    bx, by = b
    px, py = p
    dx, dy = bx - ax, by - ay
    L = dx * dx + dy * dy
    t = 0.0 if L == 0 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / L))
    cx, cy = ax + t * dx, ay + t * dy
    return ((px - cx) ** 2 + (py - cy) ** 2) ** 0.5


def side(line: tuple[Point, Point], p: Point) -> float:
    """Cross product of A->B with A->P. In image coordinates (y down) > 0 means P is on the right-hand side of
    A->B as seen on screen (e.g. below a left-to-right line)."""
    (ax, ay), (bx, by) = line
    return (bx - ax) * (p[1] - ay) - (by - ay) * (p[0] - ax)


def _segments_intersect(p1: Point, p2: Point, q1: Point, q2: Point) -> bool:
    def orient(a: Point, b: Point, c: Point) -> float:
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    d1, d2 = orient(q1, q2, p1), orient(q1, q2, p2)
    d3, d4 = orient(p1, p2, q1), orient(p1, p2, q2)
    return ((d1 > 0) != (d2 > 0)) and d1 != 0 and d2 != 0 and ((d3 > 0) != (d4 > 0) or d3 == 0 or d4 == 0)


def crossed(line: tuple[Point, Point], prev: Point, cur: Point) -> str | None:
    """Did the movement prev->cur cross the segment A-B? Returns "a_to_b" (left -> right side of A->B on screen),
    "b_to_a" (right -> left) or None. A point exactly on the line does not count as having crossed yet."""
    if not _segments_intersect(prev, cur, line[0], line[1]):
        return None
    return "a_to_b" if side(line, prev) < 0 < side(line, cur) else "b_to_a"


def points_json(pts: list[Point] | tuple[Point, ...]) -> list[dict[str, float]]:
    return [{"x": round(x, 5), "y": round(y, 5)} for x, y in pts]
