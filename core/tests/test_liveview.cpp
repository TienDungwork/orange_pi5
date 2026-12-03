// Ports of test_rules.py liveview identity tests and test_events_mqtt.py test_liveview_payload (real Intrusion rule),
// LiveView of the non-face functions (C3).
#include "helpers.hpp"
#include "liveview.hpp"

using namespace t;


TEST_CASE("liveview_identity_labels_and_colours") {
    auto ctx = ctx_rules();
    ctx->employees[0]["category"] = "vip";
    std::shared_ptr<FaceRecognition> r = mk<FaceRecognition>(
        {{"min_stranger_votes", 2}, {"min_stranger_span_s", 0}, {"similarity", 0.6}, {"alert_on", "known"}, {"min_votes", 2}}, 1,
        ctx);
    CameraRules cr("3", {r});
    auto frame = [](long long ts) { return Boxes{"3", ts, 1920, 1080, {person(1), person(2), person(3), person(4)}}; };
    using D = std::pair<std::string, std::optional<std::string>>;
    cr.on_boxes(frame(T0));
    const D stranger{"Người lạ", IDENTITY_COLORS.at("stranger")};
    CHECK(cr.display(person(1)) == stranger);  // just appeared, no face yet: a stranger
    CHECK(cr.display(head(4)) == stranger);    // any head track too (good or bad)
    for (int i = 0; i < 2; ++i) {
        cr.on_attr(face(1, unit(1), T0 + i));       // employee A, tagged VIP
        cr.on_attr(face(2, unit(3), T0 + i));       // employee B (staff)
        cr.on_attr(face(3, unit(70 + i), T0 + i));  // unknown
    }
    CHECK(cr.display(person(1)) == D{"VIP · Nguyễn Văn A", IDENTITY_COLORS.at("vip")});
    CHECK(cr.display(person(2)) == D{"Trần Thị B · NV02", IDENTITY_COLORS.at("staff")});
    CHECK(cr.display(person(3)) == D{"Người lạ", IDENTITY_COLORS.at("stranger")});
    cr.on_boxes(frame(T0 + 11000));  // track 4: never a face
    CHECK(cr.display(person(4)) == stranger);
    // without face rules: the Vietnamese class name, no track id
    CameraRules plain("3", {});
    plain.on_boxes(frame(T0));
    CHECK(plain.display(person(1)) == D{"Người", std::nullopt});
}

TEST_CASE("liveview_payload_identity_and_violation_colour") {
    auto ctx = ctx_rules();
    ctx->employees[1]["category"] = "blacklist";
    std::shared_ptr<FaceRecognition> r =
        mk<FaceRecognition>({{"similarity", 0.6}, {"alert_on", "known"}, {"min_votes", 2}}, 1, ctx);
    CameraRules cr("3", {r});
    Boxes msg{"3", T0, 1920, 1080, {person(2)}};
    cr.on_boxes(msg);
    for (int i = 0; i < 2; ++i) cr.on_attr(face(2, unit(2), T0 + i));
    auto p = LiveView(0.0).build(msg, &cr, 1.0);
    REQUIRE(p);
    const json& b = (*p)["bounding_boxes"][0];
    CHECK(b["label"] == "DS đen · Trần Thị B");
    CHECK((b["color"] == IDENTITY_COLORS.at("blacklist") || b["color"] == ALERT_COLOR));
    CHECK(b["identity"]["category"] == "blacklist");
    CHECK(b["identity"]["employee_id"] == 12);
}

TEST_CASE("liveview_payload") {
    std::shared_ptr<Rule> r = std::make_shared<Intrusion>(
        json{{"id", 12}, {"camera_id", 3}, {"type", "intrusion"}, {"config", {{"polygon", square()}, {"min_duration_s", 0}}}},
        nullptr);
    CameraRules rs("3", {r});
    LiveView lv(0.3);
    Obj inside = person(1), outside = person(2, 0.05), weak = person(3, 0.9, 0.5, 0.05, 0.2, 0.2);
    Boxes msg{"3", T0, 1920, 1080, {inside, outside, weak}};
    rs.on_boxes(msg);
    auto p = lv.build(msg, &rs, 0.0);
    REQUIRE(p);
    CHECK((*p)["camera_id"] == 3);
    CHECK((*p)["timestamp"] == static_cast<double>(T0) / 1000.0);
    CHECK((*p)["alert"] == true);
    std::vector<std::string> labels;
    std::map<std::string, std::string> colors;
    for (const auto& b : (*p)["bounding_boxes"]) {
        labels.push_back(b["label"]);
        colors[b["label"]] = b["color"];
    }
    CHECK(labels == std::vector<std::string>{"Người"});  // outside the zone and weak track hidden
    CHECK(colors["Người"] == "#ef4444");
    CHECK((*p)["polygons"][0]["points"][0] == json{{"x", 0.2}, {"y", 0.2}});
    CHECK(!(*p)["polygons"][0]["label"].get<std::string>().empty());
    CHECK((*p)["labels"] == json{"person"});
    // hysteresis: track 1 drops below min_conf but stays visible
    Boxes msg2{"3", T0 + 100, 1920, 1080, {person(1, 0.5, 0.5, 0.05, 0.2, 0.1)}};
    auto p2 = lv.build(msg2, &rs, 0.1);
    REQUIRE(p2);
    REQUIRE((*p2)["bounding_boxes"].size() == 1);
    CHECK((*p2)["bounding_boxes"][0]["track_id"] == 1);
    // empty frame passes through once so the overlay clears
    LiveView lv2(0.3, 10);
    CHECK(lv2.build(Boxes{"4", T0, 1, 1, {person(1)}}, nullptr, 0.0));
    CHECK(!lv2.build(Boxes{"4", T0, 1, 1, {person(1)}}, nullptr, 1.0));
    auto e = lv2.build(Boxes{"4", T0, 1, 1, {}}, nullptr, 2.0);
    REQUIRE(e);
    CHECK((*e)["bounding_boxes"].empty());
    CHECK((*e)["camera_id"] == 4);
}

TEST_CASE("liveview: a held box only bridges a track already shown (2026-10-26)") {
    LiveView lv(0.0);
    Obj phantom = person(7), seen = person(8, 0.7);
    phantom.held = true;  // a track that first appears as the tracker's prediction: never drawn
    std::vector<const Obj*> shown;
    auto p = lv.build(Boxes{"5", T0, 1, 1, {phantom, seen}}, nullptr, 0.0, &shown);
    REQUIRE(p);
    REQUIRE((*p)["bounding_boxes"].size() == 1);
    CHECK((*p)["bounding_boxes"][0]["track_id"] == 8);
    CHECK(shown.size() == 1);
    seen.held = true;  // lost for a moment: still drawn, as a prediction of a track already shown
    auto p2 = lv.build(Boxes{"5", T0 + 100, 1, 1, {phantom, seen}}, nullptr, 0.1);
    REQUIRE(p2);
    REQUIRE((*p2)["bounding_boxes"].size() == 1);
    CHECK((*p2)["bounding_boxes"][0]["track_id"] == 8);
}

// C3: non-face classes keep their class colour (vehicle_det car / motorbike, fire_smoke), a decided plate is the label
// of every track of the vehicle, scene rules put their counters in the texts, line rules draw the line with the counts
TEST_CASE("liveview: a line-only function shows the objects near its line (2026-10-27)") {
    std::shared_ptr<Rule> line = std::make_shared<LineCross>(
        json{{"id", 2}, {"camera_id", 3}, {"type", "line_cross"},
             {"config", {{"line", {{{"x", 0.2}, {"y", 0.5}}, {{"x", 0.8}, {"y", 0.5}}}}, {"classes", {"car"}}}}},
        std::make_shared<RuleContext>());
    CameraRules rs("3", {line});
    CHECK(!rs.hidden(obj_at(0.45, 0.5, 0.1, 0.1, "car", 0.9, 1)));   // centre 0.05 from the line
    CHECK(rs.hidden(obj_at(0.45, 0.1, 0.1, 0.1, "car", 0.9, 2)));    // far above it
    CHECK(rs.hidden(obj_at(0.0, 0.45, 0.04, 0.1, "car", 0.9, 3)));   // beside the end of the segment
    CHECK(!rs.hidden(obj_at(0.45, 0.45, 0.1, 0.1, "person", 0.9, 4)));  // not counted, but inside the band
    CHECK(rs.hidden(obj_at(0.45, 0.0, 0.1, 0.1, "person", 0.9, 5)));
}

TEST_CASE("liveview: vehicles, plates, fire, texts and lines of the non-face rules (C3)") {
    auto ctx = std::make_shared<RuleContext>();
    ctx->plates = {{{"plate", "30A-123.45"}, {"list", "black"}, {"owner", "X"}}};
    std::shared_ptr<Rule> plate = std::make_shared<PlateRecognition>(
        json{{"id", 1}, {"camera_id", 3}, {"type", "plate_recognition"}, {"config", {{"alert_on", "blacklist"}}}}, ctx);
    std::shared_ptr<Rule> line = std::make_shared<LineCross>(
        json{{"id", 2}, {"camera_id", 3}, {"type", "line_cross"},
             {"config", {{"line", {{{"x", 0.0}, {"y", 0.5}}, {{"x", 1.0}, {"y", 0.5}}}}, {"classes", {"car", "motorbike"}}}}},
        ctx);
    std::shared_ptr<Rule> fire = std::make_shared<FireSmoke>(
        json{{"id", 3}, {"camera_id", 3}, {"type", "fire_smoke"}, {"config", {{"min_frames", 1}}}}, ctx);
    CameraRules rs("3", {plate, line, fire});
    LiveView lv(0.3, 0);
    Obj car = obj_at(0.1, 0.1, 0.2, 0.2, "car", 0.9, 4), moto = obj_at(0.6, 0.6, 0.05, 0.1, "motorbike", 0.9, 5),
        flame = obj_at(0.8, 0.1, 0.1, 0.1, "fire", 0.9, 6);
    Boxes msg = boxes_msg(T0, {car, moto, flame});
    rs.on_boxes(msg);
    for (int i = 0; i < 2; ++i) rs.on_attr(plate_attr(4, "30A12345", 0.9, "car", T0 + i));
    rs.on_boxes(boxes_msg(T0 + 50, {car, moto, flame}));  // the event (blacklist alert) goes out with the next frame
    auto p = lv.build(boxes_msg(T0 + 100, {car, moto, flame}), &rs, 1.0);
    REQUIRE(p);
    std::map<int, json> b;
    for (const auto& x : (*p)["bounding_boxes"]) b[x["track_id"].get<int>()] = x;
    REQUIRE(b.size() == 3);
    CHECK(b[4]["label"] == "30A-123.45");
    CHECK(b[4]["color"] == ALERT_COLOR);  // blacklisted plate
    CHECK(b[5]["label"] == "Xe máy");
    CHECK(b[5]["color"] == CLASS_COLORS.at("motorbike"));
    CHECK(b[5]["class_id"] == CLASS_IDS.at("motorbike"));
    CHECK(b[6]["label"] == "Lửa");
    CHECK(b[6]["color"] == ALERT_COLOR);  // fire seen: violating
    CHECK((*p)["texts"].size() == 1);     // the line rule's "Vào 0 · Ra 0"
    CHECK((*p)["texts"][0]["text"].get<std::string>().find("Vào 0") != std::string::npos);
    bool line_shape = false;
    for (const auto& sh : (*p)["polygons"]) line_shape = line_shape || sh["rule_id"] == 2;
    CHECK(line_shape);
    CHECK((*p)["labels"] == json{"car", "fire", "motorbike"});
}

// 2026-10-24: a plate camera's LiveView shows the plate on the vehicle box during its pass, not "car 1139": the best read
// so far with " ?" from the first read, the decided plate on every linked track; before any read the Vietnamese class
// name. 2026-10-26: a box whose centre left the zone is hidden, labelled or not
TEST_CASE("liveview: plate label from the first read, hidden outside the zone (2026-10-24, 2026-10-26)") {
    auto ctx = std::make_shared<RuleContext>();
    std::shared_ptr<Rule> plate = std::make_shared<PlateRecognition>(
        json{{"id", 1}, {"camera_id", 3}, {"type", "plate_recognition"}, {"config", {{"polygon", square()}}}}, ctx);
    CameraRules rs("3", {plate});
    LiveView lv(0.0, 0);
    auto label_of = [&](const Boxes& m, int track) -> std::optional<std::string> {
        rs.on_boxes(m);
        auto p = lv.build(m, &rs, static_cast<double>(m.ts) / 1000.0);
        if (!p) return std::nullopt;
        for (const auto& b : (*p)["bounding_boxes"])
            if (b["track_id"] == track) return b["label"].get<std::string>();
        return std::nullopt;
    };
    Obj in = obj_at(0.4, 0.4, 0.2, 0.2, "car", 0.9, 7), out = obj_at(0.85, 0.85, 0.1, 0.1, "car", 0.9, 7);
    CHECK(label_of(boxes_msg(T0, {in}), 7) == "Ô tô");  // no read yet: the class name, no track id
    CHECK(!label_of(boxes_msg(T0 + 50, {out}), 7));    // outside the zone, nothing read: hidden
    label_of(boxes_msg(T0 + 100, {in}), 7);
    rs.on_attr(plate_attr(7, "9C355", 0.9, "car", T0 + 100));  // not a plate layout: not shown
    CHECK(label_of(boxes_msg(T0 + 120, {in}), 7) == "Ô tô");
    rs.on_attr(plate_attr(7, "30A12345", 0.6, "car", T0 + 130));  // unsure
    CHECK(label_of(boxes_msg(T0 + 150, {in}), 7) == "30A-123.45 ?");  // the best read, not decided
    rs.on_attr(plate_attr(7, "30A12345", 0.9, "car", T0 + 200));  // sure: decided
    CHECK(label_of(boxes_msg(T0 + 250, {in}), 7) == "30A-123.45");
    CHECK(!label_of(boxes_msg(T0 + 300, {out}), 7));                   // left the zone: hidden though labelled
    CHECK(label_of(boxes_msg(T0 + 320, {in}), 7) == "30A-123.45");    // back inside: shown with its plate
    // a second class track of the same vehicle (class flip, IoU link) gets the plate too, also hidden outside
    Obj flip_in = obj_at(0.4, 0.4, 0.2, 0.2, "motorbike", 0.9, 8), flip_out = obj_at(0.85, 0.85, 0.1, 0.1, "motorbike", 0.9, 8);
    CHECK(label_of(boxes_msg(T0 + 350, {in, flip_in}), 8) == "30A-123.45");
    CHECK(!label_of(boxes_msg(T0 + 400, {out, flip_out}), 8));
}

template <class R>
static std::shared_ptr<Rule> counting_rule(std::shared_ptr<CounterStore> store, int id, const char* type, const json& cfg) {
    auto r = std::make_shared<R>(json{{"id", id}, {"camera_id", 3}, {"type", type}, {"name", type}, {"config", cfg}}, nullptr);
    r->counters = std::move(store);
    return r;
}

// 2026-10-27: the counting functions publish their live counters as structured "counters" for the Nx counter objects
// (the web keeps its texts): today's line counts with the per-class split, anchored at the line midpoint / the zone's
// top-left corner (a second counter on the same spot goes below), sent when they change and every counters_period_s
TEST_CASE("liveview: counters of the counting functions for the Nx counter objects (2026-10-27)") {
    auto store = std::make_shared<CounterStore>();
    auto line = counting_rule<LineCross>(store, 2, "line_cross",
                                         {{"line", {{{"x", 0.2}, {"y", 0.5}}, {{"x", 0.8}, {"y", 0.5}}}},
                                          {"classes", {"car", "motorbike"}}});
    auto crowd = counting_rule<CrowdCount>(store, 4, "crowd_count", {{"polygon", square()}, {"max_count", 20}});
    auto parking = counting_rule<ParkingOccupancy>(store, 5, "parking_occupancy", {{"polygon", square()}});
    auto fire = counting_rule<FireSmoke>(store, 6, "fire_smoke", json::object());  // counts nothing
    CameraRules rs("3", {line, crowd, parking, fire});
    LiveView lv(0.0, 0);
    json counters;
    double sent_at = -1;
    auto step = [&](long long ts, const std::vector<Obj>& objs) {
        Boxes m = boxes_msg(ts, objs);
        rs.on_boxes(m);
        auto p = lv.build(m, &rs, static_cast<double>(ts - T0) / 1000.0);
        REQUIRE(p);
        if (!p->contains("counters")) return false;
        counters = (*p)["counters"];
        sent_at = static_cast<double>(ts - T0) / 1000.0;
        // after the web fields, keys in a fixed order
        CHECK(liveview_dumps(*p).find(R"(,"counters":[{"rule_id":2,"type":"line_cross","name":"line_cross","anchor":{"x":0.5,"y":0.5},"values":)") != std::string::npos);
        CHECK((*p)["texts"].size() == 3);  // the web's texts are unchanged
        return true;
    };
    CHECK(step(T0, {}));  // first frame: sent
    REQUIRE(counters.size() == 3);
    CHECK(counters[0]["values"] == json{{"in", 0}, {"out", 0}});
    CHECK(!step(T0 + 100, {}));  // unchanged within the period: not sent
    for (int i = 0; i < 6; ++i)  // a car crosses the line downwards (A->B = in)
        step(T0 + 200 + 100 * i, {obj_at(0.45, 0.25 + 0.08 * i, 0.1, 0.1, "car", 0.9, 4)});
    CHECK(sent_at > 0.2);  // sent on the change
    REQUIRE(counters.size() == 3);
    CHECK(counters[0]["rule_id"] == 2);
    CHECK(counters[0]["type"] == "line_cross");
    CHECK(counters[0]["anchor"] == json{{"x", 0.5}, {"y", 0.5}});
    CHECK(counters[0]["values"] == json{{"in", 1}, {"out", 0}});
    CHECK(counters[0]["classes"] == json{{"car", {{"in", 1}, {"out", 0}}}});
    CHECK(counters[1]["rule_id"] == 4);
    CHECK(counters[1]["anchor"] == json{{"x", 0.2}, {"y", 0.2}});
    CHECK(counters[1]["values"] == json{{"count", 0}, {"max", 20}});
    CHECK(counters[2]["rule_id"] == 5);
    CHECK(counters[2]["anchor"] == json{{"x", 0.2}, {"y", 0.27}});  // same zone corner: below the crowd counter
    CHECK(counters[2]["values"] == json{{"parked", 0}, {"capacity", 10}, {"free", 10}});
    // nothing changes: sent again once counters_period_s passed
    const double last = sent_at;
    long long ts = T0 + 800;
    while (!step(ts, {obj_at(0.45, 0.65, 0.1, 0.1, "car", 0.9, 4)})) ts += 100;
    CHECK(sent_at - last >= LiveView::counters_period_s);
    CHECK(sent_at - last < LiveView::counters_period_s + 0.15);
    // no counting function: no "counters" key at all
    CameraRules none("3", {fire});
    auto p = LiveView(0.0, 0).build(boxes_msg(T0, {}), &none, 0.0);
    REQUIRE(p);
    CHECK(!p->contains("counters"));
}

// 2026-10-28: every box carries the functions concerning it ("rules", for the Nx "Function" / "Zone" / "Line" object
// attributes): zone functions whose zone holds its centre (+ the dwell), line functions near their line (+ the
// direction once crossed), whole-frame functions of its class; key order after "identity"
TEST_CASE("liveview: box rules - functions, zone / line names, dwell and crossing direction (2026-10-28)") {
    auto ctx = std::make_shared<RuleContext>();
    std::shared_ptr<Rule> zone = std::make_shared<Intrusion>(
        json{{"id", 12}, {"camera_id", 3}, {"type", "intrusion"}, {"name", "Cổng A"},
             {"config", {{"polygon", square()}, {"min_duration_s", 0}}}},
        ctx);
    std::shared_ptr<Rule> line = std::make_shared<LineCross>(
        json{{"id", 2}, {"camera_id", 3}, {"type", "line_cross"}, {"name", "Line B"},
             {"config", {{"line", {{{"x", 0.2}, {"y", 0.5}}, {{"x", 0.8}, {"y", 0.5}}}}, {"classes", {"person"}}}}},
        ctx);
    std::shared_ptr<Rule> plate = std::make_shared<PlateRecognition>(
        json{{"id", 3}, {"camera_id", 3}, {"type", "plate_recognition"}, {"config", json::object()}}, ctx);
    std::shared_ptr<Rule> fire = std::make_shared<FireSmoke>(
        json{{"id", 4}, {"camera_id", 3}, {"type", "fire_smoke"}, {"config", {{"min_frames", 1}}}}, ctx);
    CameraRules rs("3", {zone, line, plate, fire});
    LiveView lv(0.0, 0);
    Obj car = obj_at(0.05, 0.05, 0.1, 0.1, "car", 0.9, 7), flame = obj_at(0.85, 0.05, 0.1, 0.1, "fire", 0.9, 8);
    Obj far = person(9, 0.5, 0.92);  // outside the zone, far from the line: hidden, no rules
    std::optional<json> p;
    const double ys[] = {0.42, 0.45, 0.55, 0.57, 0.58};  // person 1 walks down across the line (A->B), inside the zone
    for (int i = 0; i < 5; ++i) {
        Boxes m = boxes_msg(T0 + 500LL * i, {person(1, 0.5, ys[i]), car, flame, far});
        rs.on_boxes(m);
        p = lv.build(m, &rs, 0.5 * i);
        REQUIRE(p);
    }
    std::map<int, json> b;
    for (const auto& x : (*p)["bounding_boxes"]) b[x["track_id"].get<int>()] = x;
    REQUIRE(b.size() == 3);
    CHECK(!b.count(9));
    CHECK(b[1]["rules"] == json::parse(R"([{"rule_id":12,"type":"intrusion","zone":"Cổng A","dwell_s":2},
                                          {"rule_id":2,"type":"line_cross","line":"Line B","dir":"a_to_b"}])"));
    CHECK(b[7]["rules"] == json::parse(R"([{"rule_id":3,"type":"plate_recognition"}])"));  // whole frame, its class
    CHECK(b[8]["rules"] == json::parse(R"([{"rule_id":4,"type":"fire_smoke"}])"));
    const std::string s = liveview_dumps(*p);
    CHECK(s.find(R"("track_id":1,"rules":[{"rule_id":12,"type":"intrusion","zone":"Cổng A","dwell_s":2},{"rule_id":2,"type":"line_cross","line":"Line B","dir":"a_to_b"}]})") !=
          std::string::npos);
    CHECK(json::parse(s) == *p);
    // before the crossing: the line function without "dir"; just entered: dwell 0
    CameraRules fresh("3", {zone, line});
    zone->reset();
    line->reset();
    Boxes m0 = boxes_msg(T0 + 10000, {person(21, 0.5, 0.45)});
    fresh.on_boxes(m0);
    auto c = fresh.concerns(person(21, 0.5, 0.45));
    REQUIRE(c.size() == 2);
    CHECK(c[0]["dwell_s"] == 0);
    CHECK(!c[1].contains("dir"));
    CHECK(c[1]["line"] == "Line B");
}

TEST_CASE("liveview: box rules leave out idle functions and other classes (2026-10-28)") {
    auto ctx = std::make_shared<RuleContext>();
    // zone function without a drawn zone: idle
    std::shared_ptr<Rule> loiter = std::make_shared<Loitering>(
        json{{"id", 5}, {"camera_id", 3}, {"type", "loitering"}, {"config", json::object()}}, ctx);
    // outside its schedule (a window on no day): inactive
    std::shared_ptr<Rule> fire = std::make_shared<FireSmoke>(
        json{{"id", 6}, {"camera_id", 3}, {"type", "fire_smoke"},
             {"config", json::parse(R"({"schedule":[{"days":[],"start":"00:00","end":"24:00"}]})")}},
        ctx);
    // vehicles only: a person inside its zone is shown (inside a drawn zone) but not concerned
    std::shared_ptr<Rule> parking = std::make_shared<IllegalParking>(
        json{{"id", 7}, {"camera_id", 3}, {"type", "illegal_parking"}, {"config", {{"polygon", square()}}}}, ctx);
    CameraRules rs("3", {loiter, fire, parking});
    Obj walker = person(1), flame = obj_at(0.85, 0.05, 0.1, 0.1, "fire", 0.9, 2);
    Boxes m = boxes_msg(T0, {walker, flame});
    rs.on_boxes(m);
    auto p = LiveView(0.0, 0).build(m, &rs, 0.0);
    REQUIRE(p);
    std::map<int, json> b;
    for (const auto& x : (*p)["bounding_boxes"]) b[x["track_id"].get<int>()] = x;
    REQUIRE(b.size() == 2);
    CHECK(!b[1].contains("rules"));
    CHECK(!b[2].contains("rules"));
    CHECK(rs.concerns(obj_at(0.4, 0.4, 0.2, 0.2, "car", 0.9, 3)) ==
          json::parse(R"([{"rule_id":7,"type":"illegal_parking","zone":""}])"));  // no name given: "" (Nx names it)
}
