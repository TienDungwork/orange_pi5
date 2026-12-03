"""heatmap (bản đồ nhiệt): where people / vehicles are, accumulated over time."""
from __future__ import annotations

from ..geometry import in_polygon
from ..protocol import Obj
from .base import Event, Rule


class Heatmap(Rule):
    """Bản đồ nhiệt: every processed frame adds the frame's duration (time since the previous frame, capped at
    `max_gap_s`) to the grid cell under each tracked object's ground point (bottom centre of the box: where the
    person stands / the vehicle touches the road), per class. Cells = presence seconds; the per-minute counter
    buckets carry them to the API (sparse), which keeps hourly grids. Held (predicted) boxes are skipped. No events.
    Optional polygon limits the area (ground point inside)."""
    type = "heatmap"
    event_type = "heatmap"
    title = "Bản đồ nhiệt"
    severity = "info"
    default_confidence = 0.4
    grid = (48, 27)   # 16:9 cells (~40 px at 1080p); the grid is normalised, so any frame shape maps onto it
    max_gap_s = 1.0

    def __init__(self, rule, ctx=None):
        super().__init__(rule, ctx)
        self._last_now: float | None = None
        self.frames = 0
        self.seconds = 0.0

    def reset(self) -> None:
        super().reset()
        self._last_now = None

    def cell(self, o: Obj) -> int:
        gw, gh = self.grid
        x = min(max(o.x + o.w / 2, 0.0), 0.999999)
        y = min(max(o.y + o.h, 0.0), 0.999999)
        return int(y * gh) * gw + int(x * gw)

    def on_frame(self, ts_ms: int, now: float, objs: list[Obj]) -> list[Event]:
        dt = 0.0 if self._last_now is None else min(self.max_gap_s, max(0.0, now - self._last_now))
        self._last_now = now
        if dt <= 0:
            return []
        cells: dict[str, dict[int, float]] = {}
        for o in objs:
            if o.held:
                continue
            if self.polygon and not in_polygon((o.x + o.w / 2, o.y + o.h), self.polygon):
                continue
            c = cells.setdefault(o.cls, {})
            i = self.cell(o)
            c[i] = c.get(i, 0.0) + dt
        self.frames += 1
        self.seconds += dt
        if cells:
            self.counters.add_heat(self.id, self.camera_id, ts_ms, self.grid, cells)
        return []
