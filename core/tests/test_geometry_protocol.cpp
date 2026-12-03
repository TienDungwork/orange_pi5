// Port of runner/tests/test_geometry_protocol.py (+ coercion helpers).
#include <cmath>

#include "helpers.hpp"

using namespace t;

static bool pts_eq(const std::vector<Point>& a, const std::vector<Point>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (std::fabs(a[i].x - b[i].x) > 1e-12 || std::fabs(a[i].y - b[i].y) > 1e-12) return false;
    return true;
}

TEST_CASE("points_formats") {
    CHECK(pts_eq(to_points(json::parse(R"([{"x":0.1,"y":0.2},[0.3,0.4]])")), {{0.1, 0.2}, {0.3, 0.4}}));
    CHECK(pts_eq(to_points(json::parse(R"({"points":[[2,3]],"width":4,"height":6})")), {{0.5, 0.5}}));
    CHECK(pts_eq(to_points(json::parse("[[1.5,-1]]")), {{1.0, 0.0}}));
    CHECK(!polygon_or_none(json::parse("[[0,0],[1,1]]")));
    CHECK(!line_or_none(json::parse("[[0,0],[0,0]]")));
}

TEST_CASE("in_polygon") {
    auto sq = polygon_or_none(json::parse("[[0.2,0.2],[0.8,0.2],[0.8,0.8],[0.2,0.8]]"));
    CHECK(in_polygon({0.5, 0.5}, sq));
    CHECK(!in_polygon({0.1, 0.5}, sq));
    CHECK(in_polygon({0.1, 0.5}, std::nullopt));  // no polygon = whole frame
    auto edge = polygon_or_none(json::parse("[[0,0.5],[1,0.5],[1,1],[0,1]]"));
    CHECK(in_polygon({0.5, 1.0}, edge));  // foot clamped to the bottom edge counts
}

TEST_CASE("crossed_direction") {
    Line line{{0.0, 0.5}, {1.0, 0.5}};
    CHECK(crossed(line, {0.5, 0.4}, {0.5, 0.6}) == "a_to_b");
    CHECK(crossed(line, {0.5, 0.6}, {0.5, 0.4}) == "b_to_a");
    CHECK(crossed(line, {0.5, 0.4}, {0.5, 0.45}).empty());
    Line shortl{{0.4, 0.5}, {0.6, 0.5}};
    CHECK(crossed(shortl, {0.9, 0.4}, {0.9, 0.6}).empty());
}

TEST_CASE("parse_messages") {
    auto b = parse_line(R"({"t":"boxes","cam":"3","ts":1760000000123,"w":1920,"h":1080,"objs":[{"x":0.1,"y":0.2,"w":0.05,"h":0.2,"cls":"person","conf":0.82,"track":17,"held":false}]})");
    REQUIRE(b);
    const Boxes& bx = std::get<Boxes>(*b);
    CHECK(bx.cam == "3");
    CHECK(bx.ts == 1760000000123LL);
    const Obj& o = bx.objs[0];
    CHECK(o.cls == "person");
    CHECK(o.track == 17);
    CHECK(!o.held);
    CHECK(o.key() == TrackKey{"person", 17});
    CHECK(std::fabs(o.foot().x - 0.125) < 1e-9);
    CHECK(std::fabs(o.foot().y - 0.4) < 1e-9);
    auto a = parse_line(R"({"t":"attr","cam":"3","track":17,"kind":"face_emb","vec":[0.1,0.2],"q":0.9})");
    const Attr& at = std::get<Attr>(*a);
    CHECK(at.vec == std::vector<float>{0.1f, 0.2f});
    CHECK(at.q == 0.9);
    CHECK(!at.cls);
    auto p = parse_line(R"({"t":"attr","cam":"7","track":4,"kind":"plate","text":"30A12345","conf":0.93})");
    CHECK(std::get<Attr>(*p).text == std::optional<std::string>("30A12345"));
    CHECK(std::get<Attr>(*p).conf == 0.93);
    auto s = parse_line(R"({"t":"snap","req":"ev-123","path":"/dev/shm/aibox/ev-123.jpg","ok":true})");
    CHECK(std::get<Snap>(*s).ok);
    CHECK(ends_with(*std::get<Snap>(*s).path, "ev-123.jpg"));
    CHECK(std::holds_alternative<CamState>(*parse_line(R"({"t":"camstate","cam":"3","up":true,"restarts":0})")));
    auto m = parse_line(R"({"t":"models","loaded":["person_det"],"failed":{"vehicle_det":"file not found"}})");
    CHECK(std::get<ModelsMsg>(*m).failed == std::map<std::string, std::string>{{"vehicle_det", "file not found"}});
    auto st = parse_line(R"({"t":"stat","decoded_fps":320.1,"per_cam":{"3":{"proc":10,"dec":10}}})");
    CHECK(std::get<Stat>(*st).data["per_cam"]["3"]["proc"] == 10);
    CHECK(std::holds_alternative<Log>(*parse_line(R"({"t":"log","level":"warn","msg":"x"})")));
    CHECK(std::holds_alternative<EmbedResult>(*parse_line(R"({"t":"embed","req":"face-1","ok":true,"vec":[1]})")));
    // engine v0.8+ fields: unsmoothed centre, raw box
    auto r = parse_line(R"({"t":"boxes","cam":"3","ts":1,"objs":[{"x":0.1,"y":0.2,"w":0.1,"h":0.2,"cls":"head","conf":0.5,"track":2,"cx":0.3,"cy":0.4,"rx":0.11,"ry":0.21,"rw":0.09,"rh":0.19}]})");
    const Obj& ro = std::get<Boxes>(*r).objs[0];
    CHECK(ro.anchor().x == 0.3);
    CHECK(ro.frame_bbox() == BBox{0.11, 0.21, 0.09, 0.19});
    CHECK(ro.ground().y == doctest::Approx(0.40));
}

TEST_CASE("parse_garbage") {
    for (const char* line : {"", "hello", "{bad json", "[1,2]", R"({"t":"unknown"})", "READY models=1"})
        CHECK(!parse_line(line));
}

TEST_CASE("dumps_compact_utf8") {
    std::string s = dumps({{"cmd", "camera"}, {"name", "Cổng"}});
    CHECK(json::parse(s)["name"] == "Cổng");
    CHECK(s.find(' ') == std::string::npos);
    CHECK(s.find('\n') == std::string::npos);
    CHECK(s.find("Cổng") != std::string::npos);  // ensure_ascii=False
}

TEST_CASE("python coercion helpers") {
    CHECK(py_str(json(12)) == "12");
    CHECK(py_str(json(1.5)) == "1.5");
    CHECK(py_str(json(3.0)) == "3.0");
    CHECK(py_str(json()) == "None");
    CHECK(py_float(json("0.4")) == 0.4);
    CHECK(!py_float(json("x")));
    CHECK(py_round(0.12345, 4) == 0.1235);  // 0.12345 is 0.123450000000000004... in binary
    CHECK(py_round(2.675, 2) == 2.67);      // binary 2.67499999...
    CHECK(py_round_int(2.5) == 2);
    CHECK(py_round_int(3.5) == 4);
    CHECK(casefold("Kế Toán ĐẠI") == "kế toán đại");
    CHECK(iso_utc(1760000000123LL) == "2025-10-09T08:53:20.123Z");
    CHECK(b64decode(b64encode("\xff\xd8xyz")) == "\xff\xd8xyz");
    CHECK(shlex_split("python3 'a b' \"c d\" e") == std::vector<std::string>{"python3", "a b", "c d", "e"});
    CHECK(safe_name("r1-cam3/x y") == "r1-cam3_x_y");
}
