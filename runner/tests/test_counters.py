"""§8.2 per-minute counters: line_cross in/out, crowd max/avg, bucket rollover, spool/resend."""
import json
import time

from aibox_runner.api import ApiError
from aibox_runner.counters import BUCKET_MS, CounterStore, bucket_of, iso_minute
from aibox_runner.rules import CameraRules
from aibox_runner.rules.counting import CrowdCount, LineCross
from aibox_runner.protocol import Boxes
from aibox_runner.mqtt import LiveView

from conftest import T0, person, run_frames

M0 = bucket_of(T0) + BUCKET_MS  # a minute boundary after T0
LINE = [{"x": 0.0, "y": 0.5}, {"x": 1.0, "y": 0.5}]


def mk(cls, config, rid=7, store=None):
    r = cls({"id": rid, "camera_id": 3, "type": cls.type, "config": config})
    if store is not None:
        r.counters = store
    return r


def walk(track, down=True, n=6):
    """Frames moving a person across y=0.5 (down = A->B for a left-to-right line)."""
    ys = [0.3 + 0.08 * i for i in range(n)]
    return [[person(track, y=y)] for y in (ys if down else ys[::-1])]


class Sink:
    def __init__(self):
        self.calls, self.fail = [], None

    def __call__(self, items):
        if self.fail is not None:
            raise self.fail
        self.calls.append(items)

    @property
    def items(self):
        return [it for c in self.calls for it in c]


# ------------------------------------------------------------------ line_cross
def test_line_cross_counts_both_directions_independent_of_cooldown():
    store = CounterStore()
    # direction filter + long per-track cooldown: one event per person (track 1 crosses 3 times), every crossing counted
    r = mk(LineCross, {"line": LINE, "direction": "a_to_b", "cooldown_s": 3600, "track_cooldown_s": 3600,
                       "rebounce_s": 0}, store=store)  # walk() turns around within a second
    ev = []
    t = M0
    for i in range(3):          # track 1 goes down/up 3 times
        ev += run_frames(r, walk(1, True), start=t); t += 1000
        ev += run_frames(r, walk(1, False), start=t); t += 1000
    for k in range(4):          # 4 more people going down
        ev += run_frames(r, walk(10 + k, True), start=t); t += 1000
    assert [e.track for e in ev] == [1, 10, 11, 12, 13]  # the rule cooldown no longer drops other people ...
    assert r.counts == {"a_to_b": 7, "b_to_a": 3}
    items = store.take(include_partial=True)
    assert len(items) == 1
    it = items[0]
    assert (it["rule_id"], it["camera_id"], it["in_count"], it["out_count"]) == (7, 3, 7, 3)  # ... counts are not
    assert it["bucket_start"] == iso_minute(M0) and it["bucket_start"].endswith(":00Z")
    assert it["samples"] == 0 and it["max_count"] == 0
    assert r.texts == [f"{r.name}: Vào 7 · Ra 3"]
    assert store.take(include_partial=True) == []  # taken once only


def test_line_cross_held_boxes_do_not_count():
    store = CounterStore()
    r = mk(LineCross, {"line": LINE}, store=store)
    run_frames(r, [[person(1, y=0.3 + 0.08 * i, held=True)] for i in range(6)], start=M0)
    assert store.take(include_partial=True) == []


def test_today_resets_at_local_midnight():
    store = CounterStore()
    store.add_cross(1, 3, M0, "a_to_b")
    store.add_cross(1, 3, M0, "b_to_a")
    assert store.today(1, M0) == (1, 1)
    assert store.today(1, M0 + 86_400_000) == (0, 0)
    store.add_cross(1, 3, M0 + 86_400_000, "a_to_b")
    assert store.today(1, M0 + 86_400_000) == (1, 0)


# ------------------------------------------------------------------ crowd_count
def test_crowd_max_avg_ignores_held(square):
    store = CounterStore()
    r = mk(CrowdCount, {"polygon": square, "max_count": 10}, store=store)
    counts = [1, 3, 2, 4, 0]
    frames = [[person(i, x=0.3 + 0.05 * i) for i in range(n)]
              + [person(50, x=0.5, held=True), person(60, x=0.05)]  # held inside + one outside: never counted
              for n in counts]
    run_frames(r, frames, start=M0)
    [it] = store.take(include_partial=True)
    assert it["max_count"] == 4 and it["samples"] == 5
    assert abs(it["avg_count"] - sum(counts) / 5) < 1e-6
    assert it["in_count"] == it["out_count"] == 0
    assert "Trong vùng" in r.texts[0]


def test_bucket_rollover(square):
    store = CounterStore(grace_s=5)
    r = mk(CrowdCount, {"polygon": square}, rid=8, store=store)
    run_frames(r, [[person(1)]] * 10, start=M0 + 50_000)                             # 50.0..50.9 s -> minute 0
    run_frames(r, [[person(1), person(2, x=0.4)]] * 20, start=M0 + BUCKET_MS + 1000)  # minute 1
    # minute 0 not complete before its end + grace
    assert store.take(now_ms=M0 + BUCKET_MS + 2000) == []
    done = store.take(now_ms=M0 + BUCKET_MS + 6000)
    assert [(i["bucket_start"], i["max_count"], i["samples"]) for i in done] == [(iso_minute(M0), 1, 10)]
    rest = store.take(now_ms=M0 + 2 * BUCKET_MS + 6000)
    assert [(i["bucket_start"], i["max_count"], i["avg_count"], i["samples"]) for i in rest] == \
        [(iso_minute(M0 + BUCKET_MS), 2, 2.0, 20)]


def test_late_frame_for_flushed_minute_is_a_new_delta():
    store = CounterStore()
    store.add_cross(1, 3, M0 + 1000, "a_to_b")
    assert len(store.take(now_ms=M0 + 2 * BUCKET_MS)) == 1
    store.add_cross(1, 3, M0 + 59_000, "a_to_b")  # late frame of the same minute
    [it] = store.take(now_ms=M0 + 2 * BUCKET_MS)
    assert it["in_count"] == 1                       # only the new delta, never the 1st one again


# ------------------------------------------------------------------ spool / resend
def test_spool_retry_and_mark_sent(tmp_path):
    sink = Sink()
    store = CounterStore(tmp_path / "counters", send=sink)
    store.add_cross(1, 3, M0, "a_to_b")
    store.add_sample(2, 3, M0, 4)
    sink.fail = ApiError("down")                         # API unreachable: stays spooled
    assert store.flush(now_ms=M0 + 2 * BUCKET_MS) is False
    assert len(list((tmp_path / "counters" / "pending").glob("*.json"))) == 1
    store.add_cross(1, 3, M0 + BUCKET_MS, "b_to_a")    # next minute while still down
    assert store.flush(now_ms=M0 + 3 * BUCKET_MS) is False
    assert len(list((tmp_path / "counters" / "pending").glob("*.json"))) == 2
    assert sink.calls == []

    sink.fail = None                                     # API back: both files, oldest first, exactly once
    assert store.flush(now_ms=M0 + 4 * BUCKET_MS) is True
    assert [len(c) for c in sink.calls] == [2, 1]
    assert [(i["rule_id"], i["in_count"], i["out_count"], i["max_count"]) for i in sink.items] == \
        [(1, 1, 0, 0), (2, 0, 0, 4), (1, 0, 1, 0)]
    assert list((tmp_path / "counters" / "pending").glob("*.json")) == []
    assert len(list((tmp_path / "counters" / "sent").glob("*.json"))) == 2
    store.flush(now_ms=M0 + 5 * BUCKET_MS)
    assert len(sink.calls) == 2                          # nothing resent


def test_spool_survives_restart_and_partial_flush(tmp_path):
    sink = Sink()
    sink.fail = ApiError("down")
    a = CounterStore(tmp_path, send=sink)
    a.add_cross(1, 3, M0 + 5000, "a_to_b")
    a.flush(include_partial=True)                        # shutdown: current partial minute spooled
    b = CounterStore(tmp_path, send=sink)                # "restart"
    assert b.today(1, M0 + 6000) == (1, 0)               # today's live totals persisted
    sink.fail = None
    assert b.flush() is True
    assert [i["in_count"] for i in sink.items] == [1]


def test_spool_drops_older_than_7_days_and_rejects_4xx(tmp_path):
    sink = Sink()
    store = CounterStore(tmp_path, send=sink)
    old = tmp_path / "pending" / "0000000000001-1-000001.json"
    old.write_text(json.dumps({"created": time.time() - 8 * 86400, "items": [{"rule_id": 1}]}), encoding="utf-8")
    store.add_cross(1, 3, M0, "a_to_b")
    sink.fail = ApiError("bad", status_code=422)
    assert store.flush(now_ms=M0 + 2 * BUCKET_MS) is True
    assert not old.exists() and store.dropped == 1
    assert len(list((tmp_path / "rejected").glob("*.json"))) == 1
    assert sink.calls == []


def test_unwritable_spool_keeps_items_in_memory(tmp_path, monkeypatch):
    store = CounterStore(tmp_path, send=Sink())
    store.add_cross(1, 3, M0, "a_to_b")
    store.add_sample(1, 3, M0, 3)
    store.add_sample(1, 3, M0, 1)

    def boom(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(store, "_write", boom)
    store.flush(now_ms=M0 + 2 * BUCKET_MS)
    [it] = store.take(include_partial=True)
    assert (it["in_count"], it["max_count"], it["avg_count"], it["samples"]) == (1, 3, 2.0, 2)


# ------------------------------------------------------------------ LiveView texts
def test_liveview_texts_include_live_counters(square):
    store = CounterStore()
    line = mk(LineCross, {"line": LINE}, rid=1, store=store)
    crowd = mk(CrowdCount, {"polygon": square, "max_count": 5}, rid=2, store=store)
    rs = CameraRules("3", [line, crowd])
    lv = LiveView()
    payload = None
    for i, objs in enumerate(walk(1, True)):
        msg = Boxes(cam="3", ts=M0 + i * 100, w=1920, h=1080, objs=objs)
        rs.on_boxes(msg)
        payload = lv.build(msg, rs, now=float(i))
    texts = [t["text"] for t in payload["texts"]]
    assert texts == [f"{line.name}: Vào 1 · Ra 0", f"{crowd.name} · Trong vùng: 1/5"]
    assert set(payload["texts"][0]) == {"x", "y", "text", "color", "bgColor"}
