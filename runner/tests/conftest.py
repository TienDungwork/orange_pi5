import sys
from pathlib import Path

import pytest

RUNNER = Path(__file__).resolve().parents[1]
if str(RUNNER) not in sys.path:
    sys.path.insert(0, str(RUNNER))

from aibox_runner.protocol import Obj  # noqa: E402

T0 = 1_760_000_000_000  # epoch ms


def person(track, x=0.5, y=0.5, w=0.05, h=0.2, conf=0.9, held=False, cls="person"):
    """Box whose centre (the point rules test) is (x, y)."""
    return Obj(x=x - w / 2, y=y - h / 2, w=w, h=h, cls=cls, conf=conf, track=track, held=held)


def run_frames(rule, frames, fps=10, start=T0):
    """frames: list of obj lists. Returns all events."""
    events = []
    for i, objs in enumerate(frames):
        events += rule.process(start + int(i * 1000 / fps), objs)
    return events


@pytest.fixture
def square():
    return [{"x": 0.2, "y": 0.2}, {"x": 0.8, "y": 0.2}, {"x": 0.8, "y": 0.8}, {"x": 0.2, "y": 0.8}]
