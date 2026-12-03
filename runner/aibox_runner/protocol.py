"""Engine <-> runner JSON-lines protocol (ARCHITECTURE §5)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Obj:
    x: float
    y: float
    w: float
    h: float
    cls: str
    conf: float
    track: int
    held: bool = False
    # centre of the tracker's unsmoothed box (engine cx/cy); None = older engine -> centre of the displayed box
    cx: float | None = None
    cy: float | None = None
    # this frame's detection box (engine rx..rh; None = held / older engine): event images, no display smoothing lag
    raw: tuple[float, float, float, float] | None = None

    @property
    def key(self) -> tuple[str, int]:
        """Tracks are unique per camera *and class*."""
        return (self.cls, self.track)

    @property
    def foot(self) -> tuple[float, float]:
        return (self.x + self.w / 2.0, self.y + self.h)

    @property
    def ground(self) -> tuple[float, float]:
        """Bottom centre of this frame's detection box (where a person / vehicle touches the ground)."""
        if self.raw is not None:
            x, y, w, h = self.raw
            return (x + w / 2.0, y + h)
        return self.foot

    @property
    def anchor(self) -> tuple[float, float]:
        """The point rules test against lines and zones: the bbox centre (product rule: a line counts when the box
        centre crosses it, a zone holds an object whose box centre is inside). Taken from the tracker's unsmoothed
        box — the displayed box is smoothed and trails a moving person."""
        if self.cx is not None and self.cy is not None:
            return (self.cx, self.cy)
        return self.center

    @property
    def center(self) -> tuple[float, float]:
        return (self.x + self.w / 2.0, self.y + self.h / 2.0)

    def bbox(self) -> dict[str, float]:
        c = lambda v: min(1.0, max(0.0, float(v)))  # noqa: E731
        return {"x": c(self.x), "y": c(self.y), "w": c(self.w), "h": c(self.h)}

    def frame_bbox(self) -> dict[str, float]:
        """The box as detected in this frame (falls back to the displayed, smoothed box)."""
        if self.raw is None:
            return self.bbox()
        c = lambda v: min(1.0, max(0.0, float(v)))  # noqa: E731
        x, y, w, h = self.raw
        return {"x": c(x), "y": c(y), "w": c(w), "h": c(h)}


@dataclass
class Boxes:
    cam: str
    ts: int
    w: int
    h: int
    objs: list[Obj]


@dataclass
class Attr:
    cam: str
    track: int
    kind: str
    cls: str | None = None
    vec: list[float] | None = None
    text: str | None = None
    conf: float | None = None
    q: float | None = None
    ts: int | None = None
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class Snap:
    req: str
    ok: bool
    path: str | None = None
    error: str | None = None
    ts: int | None = None  # epoch ms of the snapped frame (same clock as boxes ts)


@dataclass
class CamState:
    cam: str
    up: bool
    restarts: int = 0
    error: str | None = None


@dataclass
class ModelsMsg:
    loaded: list[str]
    failed: dict[str, str]


@dataclass
class Stat:
    data: dict[str, Any]


@dataclass
class Log:
    level: str
    msg: str


@dataclass
class EmbedResult:
    """Reply to the runner extension {"cmd":"embed"} (employee photo -> face embedding)."""
    req: str
    ok: bool
    vec: list[float] | None = None
    error: str | None = None


Message = Boxes | Attr | Snap | CamState | ModelsMsg | Stat | Log | EmbedResult


def _f(v: Any, default: float = 0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def parse_obj(o: dict[str, Any]) -> Obj:
    return Obj(x=_f(o.get("x")), y=_f(o.get("y")), w=_f(o.get("w")), h=_f(o.get("h")),
               cls=str(o.get("cls") or "object"), conf=_f(o.get("conf")), track=int(o.get("track", -1)),
               held=bool(o.get("held", False)),
               cx=_f(o["cx"]) if o.get("cx") is not None else None, cy=_f(o["cy"]) if o.get("cy") is not None else None,
               raw=(_f(o["rx"]), _f(o["ry"]), _f(o["rw"]), _f(o["rh"])) if o.get("rw") is not None else None)


def parse_line(line: str) -> Message | None:
    """One stdout line -> message. Returns None for blank / non-JSON / unknown lines (caller logs them)."""
    line = line.strip()
    if not line or line[0] != "{":
        return None
    try:
        d = json.loads(line)
    except json.JSONDecodeError:
        return None
    if not isinstance(d, dict):
        return None
    t = d.get("t")
    if t == "boxes":
        return Boxes(cam=str(d.get("cam")), ts=int(d.get("ts") or 0), w=int(d.get("w") or 0), h=int(d.get("h") or 0),
                     objs=[parse_obj(o) for o in d.get("objs") or [] if isinstance(o, dict)])
    if t == "attr":
        return Attr(cam=str(d.get("cam")), track=int(d.get("track", -1)), kind=str(d.get("kind") or ""),
                    cls=d.get("cls"), vec=d.get("vec"), text=d.get("text"),
                    conf=None if d.get("conf") is None else _f(d.get("conf")),
                    q=None if d.get("q") is None else _f(d.get("q")),
                    ts=None if d.get("ts") is None else int(d["ts"]), raw=d)
    if t == "snap":
        return Snap(req=str(d.get("req")), ok=bool(d.get("ok")), path=d.get("path"), error=d.get("error"),
                    ts=int(d["ts"]) if isinstance(d.get("ts"), (int, float)) else None)
    if t == "camstate":
        return CamState(cam=str(d.get("cam")), up=bool(d.get("up")), restarts=int(d.get("restarts") or 0),
                        error=d.get("error"))
    if t == "models":
        return ModelsMsg(loaded=[str(m) for m in d.get("loaded") or []],
                         failed={str(k): str(v) for k, v in (d.get("failed") or {}).items()})
    if t == "stat":
        return Stat({k: v for k, v in d.items() if k != "t"})
    if t == "log":
        return Log(level=str(d.get("level") or "info"), msg=str(d.get("msg") or ""))
    if t == "embed":
        return EmbedResult(req=str(d.get("req")), ok=bool(d.get("ok")), vec=d.get("vec"), error=d.get("error"))
    return None


def dumps(cmd: dict[str, Any]) -> str:
    return json.dumps(cmd, ensure_ascii=False, separators=(",", ":"))
