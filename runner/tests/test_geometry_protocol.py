import json

from aibox_runner.geometry import crossed, in_polygon, line_or_none, polygon_or_none, to_points
from aibox_runner.protocol import Attr, Boxes, CamState, EmbedResult, Log, ModelsMsg, Snap, Stat, dumps, parse_line


def test_points_formats():
    assert to_points([{"x": 0.1, "y": 0.2}, [0.3, 0.4]]) == [(0.1, 0.2), (0.3, 0.4)]
    assert to_points({"points": [[2, 3]], "width": 4, "height": 6}) == [(0.5, 0.5)]
    assert to_points([[1.5, -1]]) == [(1.0, 0.0)]
    assert polygon_or_none([[0, 0], [1, 1]]) is None
    assert line_or_none([[0, 0], [0, 0]]) is None


def test_in_polygon():
    sq = polygon_or_none([[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]])
    assert in_polygon((0.5, 0.5), sq)
    assert not in_polygon((0.1, 0.5), sq)
    assert in_polygon((0.1, 0.5), None)  # no polygon = whole frame
    edge = polygon_or_none([[0, 0.5], [1, 0.5], [1, 1], [0, 1]])
    assert in_polygon((0.5, 1.0), edge)  # foot clamped to the bottom edge counts


def test_crossed_direction():
    line = ((0.0, 0.5), (1.0, 0.5))  # drawn left to right
    assert crossed(line, (0.5, 0.4), (0.5, 0.6)) == "a_to_b"  # top -> bottom
    assert crossed(line, (0.5, 0.6), (0.5, 0.4)) == "b_to_a"
    assert crossed(line, (0.5, 0.4), (0.5, 0.45)) is None
    short = ((0.4, 0.5), (0.6, 0.5))
    assert crossed(short, (0.9, 0.4), (0.9, 0.6)) is None  # outside the segment


def test_parse_messages():
    b = parse_line('{"t":"boxes","cam":"3","ts":1760000000123,"w":1920,"h":1080,"objs":[{"x":0.1,"y":0.2,"w":0.05,"h":0.2,"cls":"person","conf":0.82,"track":17,"held":false}]}')
    assert isinstance(b, Boxes) and b.cam == "3" and b.ts == 1760000000123
    o = b.objs[0]
    assert (o.cls, o.track, o.held, o.key) == ("person", 17, False, ("person", 17))
    assert abs(o.foot[0] - 0.125) < 1e-9 and abs(o.foot[1] - 0.4) < 1e-9
    a = parse_line('{"t":"attr","cam":"3","track":17,"kind":"face_emb","vec":[0.1,0.2],"q":0.9}')
    assert isinstance(a, Attr) and a.vec == [0.1, 0.2] and a.q == 0.9 and a.cls is None
    p = parse_line('{"t":"attr","cam":"7","track":4,"kind":"plate","text":"30A12345","conf":0.93}')
    assert p.text == "30A12345" and p.conf == 0.93
    s = parse_line('{"t":"snap","req":"ev-123","path":"/dev/shm/aibox/ev-123.jpg","ok":true}')
    assert isinstance(s, Snap) and s.ok and s.path.endswith("ev-123.jpg")
    assert isinstance(parse_line('{"t":"camstate","cam":"3","up":true,"restarts":0}'), CamState)
    m = parse_line('{"t":"models","loaded":["person_det"],"failed":{"vehicle_det":"file not found"}}')
    assert isinstance(m, ModelsMsg) and m.failed == {"vehicle_det": "file not found"}
    st = parse_line('{"t":"stat","decoded_fps":320.1,"per_cam":{"3":{"proc":10,"dec":10}}}')
    assert isinstance(st, Stat) and st.data["per_cam"]["3"]["proc"] == 10
    assert isinstance(parse_line('{"t":"log","level":"warn","msg":"x"}'), Log)
    assert isinstance(parse_line('{"t":"embed","req":"face-1","ok":true,"vec":[1]}'), EmbedResult)


def test_parse_garbage():
    for line in ("", "hello", "{bad json", "[1,2]", '{"t":"unknown"}', "READY models=1"):
        assert parse_line(line) is None


def test_dumps_compact_utf8():
    s = dumps({"cmd": "camera", "name": "Cổng"})
    assert json.loads(s)["name"] == "Cổng" and " " not in s and "\n" not in s
