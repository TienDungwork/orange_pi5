// central mode (Smart VMS): S3 signing, VMS config parsing, runtime config, event / bbox encoding, VmsPlane flow
#include <regex>

#include "helpers.hpp"
#include "vms/s3.hpp"
#include "vms/vms_config.hpp"
#include "vms/vms_encode.hpp"
#include "vms/vms_plane.hpp"

using namespace aibox;
using namespace aibox::vms;
using namespace t;

namespace {

const char* CAMS = R"({"organization_id":116,"company_id":116,"cameras":[
 {"id":"aaaa-1","code":"116_79-81tqh","zone_id":358,"status":"ONLINE","ai_modules":["PLATE"],
  "rtsp_url":"rtsp://u:p@192.168.1.250:18554/c116_79-81tqh_detect",
  "restream_urls":{"PLATE":"rtsp://u:p@192.168.1.250:18554/c116_79-81tqh_detect"}},
 {"id":"bbbb-2","code":"116_loi-vao-nha-tron","zone_id":357,"ai_modules":"[\"ZONE\"]",
  "rtsp_url":"rtsp://u:p@192.168.1.250:18554/c116_loi-vao-nha-tron_detect"},
 {"id":"cccc-3","code":"116_san-cot-co","zone_id":357,"ai_modules":["CROWD_DETECTION","FACE_RETAIL"],
  "rtsp_url":"rtsp://u:p@192.168.1.250:18554/c116_san-cot-co_detect"},
 {"id":"dddd-4","code":"116_other","zone_id":357,"ai_modules":["COUNTING_RETAIL"],"rtsp_url":"rtsp://x/y"}]})";

const char* PLATE_ZONES = R"({"camera_code":"116_79-81tqh","ai_zones":[
 {"id":"z-rev","code":"REVERSE_DIRECTION","name":"REVERSE_DIRECTION","shape_type":"line_crossing","is_active":true,
  "points":[{"x":0.49,"y":0.59},{"x":0.93,"y":0.71},{"x":0.94,"y":0.69},{"x":0.50,"y":0.57}],
  "line":{"points":[{"x":0.5,"y":0.58},{"x":0.94,"y":0.70}]},"direction_point":{"x":0.69,"y":0.69}},
 {"id":"z-plate","code":"PLATE","name":"PLATE","is_active":true,
  "points":[{"x":0.2,"y":0.87},{"x":0.57,"y":0.45},{"x":0.9,"y":0.5},{"x":0.9,"y":0.95}]}],"camera_id":"aaaa-1"})";

const char* ZONE_ZONES = R"({"camera_code":"116_loi-vao-nha-tron","ai_zones":[
 {"id":"z-1","code":"POLY_774111","name":"POLY_774111","is_active":true,
  "points":[{"x":0.55,"y":0.51},{"x":0.64,"y":0.33},{"x":0.15,"y":0.42}]},
 {"id":"z-2","code":"POLY_OFF","name":"off","is_active":false,"points":[{"x":0,"y":0},{"x":1,"y":0},{"x":1,"y":1}]}]})";

VmsSettings settings() {
    VmsSettings s;
    s.organization_id = "116";
    s.send_mode = 1;
    return s;
}

json base() {
    return {{"models", json::array({{{"id", "vehicle_det"}}})}, {"settings", {{"events", {{"save_image", true}}}}}};
}

const json* rule_of(const json& cfg, const std::string& type, long long cam = -1) {
    for (const json& r : cfg["rules"])
        if (r["type"] == type && (cam < 0 || r["camera_id"] == cam)) return &r;
    return nullptr;
}

json plate_event(const std::string& rule_id, json extra) {
    return {{"source_event_id", "r" + rule_id + "-cam1-t7-1"},
            {"camera_code", "116_79-81tqh"},
            {"ai_rule_id", std::stoll(rule_id)},
            {"event_type", "plate"},
            {"occurred_at", "2026-11-25T08:09:10.123Z"},
            {"details", {{"rule_type", "plate_recognition"}, {"track_id", 7}, {"class", "car"}, {"confidence", 0.91},
                         {"extra", extra}}}};
}

class FakeBus : public Publisher {
public:
    bool online = true;
    std::vector<std::tuple<std::string, json, int>> sent;
    bool publish(const std::string& t, const std::string& b, int q) override {
        if (!online) return false;
        sent.emplace_back(t, json::parse(b), q);
        return true;
    }
    bool connected() override { return online; }
};

class FakeS3 : public Uploader {
public:
    int fail_status = 0;  // 0 = ok
    std::vector<std::pair<std::string, size_t>> puts;
    std::mutex mu;
    PutResult put(const std::string& key, const std::string& jpeg) override {
        std::lock_guard<std::mutex> lk(mu);
        puts.emplace_back(key, jpeg.size());
        if (fail_status) return {false, fail_status, "x"};
        return {true, 200, ""};
    }
};

}  // namespace

TEST_CASE("vms s3: sha256, hmac, SigV4 PUT headers, object key") {
    CHECK(sha256_hex("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(sha256_hex("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(sha256_hex(std::string(1000, 'a')) == "41edece42d63e8d9bf515a9ba6932e1c20cbc9f5a5d134645adb5db1b9737ea3");
    CHECK(hex(hmac_sha256("Jefe", "what do ya want for nothing?")) ==
          "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843");
    S3Config c{"http://192.168.1.250:18646", "vms-captures", "us-east-1", "atin", "testsecret"};
    const std::string body = "\xff\xd8hello\xff\xd9";
    auto h = sigv4_put_headers(c, "192.168.1.250:18646", "/vms-captures/plate/2026-11-25/camera_x/abc.jpg", body,
                               1795594150);
    CHECK(h[1] == "x-amz-content-sha256: ac39d47c7b92ef8b2393ffff158c34707441867980f143f41f076b3bc8a6a6a1");
    CHECK(h[2] == "x-amz-date: 20261125T080910Z");
    CHECK(h[3] ==
          "Authorization: AWS4-HMAC-SHA256 Credential=atin/20261125/us-east-1/s3/aws4_request, "
          "SignedHeaders=content-type;host;x-amz-content-sha256;x-amz-date, "
          "Signature=758c3644e39a024cff9994b56f233d81c34f436a99ef86452603ab1077191053");
    // 23:30 UTC = the next day in Vietnam; the camera id is sanitized
    const std::string key = object_key("plate", "2d82/a29e", 1795649400);
    CHECK(std::regex_match(key, std::regex(R"(plate/2026-11-26/camera_2d82_a29e/[0-9a-f]{32}\.jpg)")));
}

TEST_CASE("vms config: camera list, aliases, zone filter, main stream, zones and lines") {
    auto cams = parse_camera_list(json::parse(CAMS), {});
    REQUIRE(cams.size() == 3);  // COUNTING_RETAIL only: not served
    CHECK(cams[0].url == "rtsp://u:p@192.168.1.250:18554/c116_79-81tqh");
    CHECK(cams[1].modules == std::vector<std::string>{"ZONE"});  // ai_modules as a JSON string
    CHECK(cams[2].modules == std::vector<std::string>{"CROWD_DETECTION"});
    CHECK(parse_camera_list(json::parse(CAMS), {"358"}).size() == 1);
    CHECK(canonical_module("anpr") == "PLATE");
    CHECK(canonical_module("VIRTUAL-FENCE") == "ZONE");
    CHECK(canonical_module("FIRE_SMOKE") == "FIRE");
    CHECK(canonical_module("FACE_RETAIL").empty());
    CHECK(main_stream("rtsp://h/a_detect?x=1") == "rtsp://h/a?x=1");
    auto z = parse_zones(json::parse(PLATE_ZONES));
    REQUIRE(z.size() == 1);  // the line-crossing shape is not a polygon
    CHECK(z[0].code == "PLATE");
    CHECK(parse_zones(json::parse(ZONE_ZONES)).size() == 1);  // inactive dropped
}

TEST_CASE("vms directory: runtime config from retained topics, stable ids, violation state") {
    Directory d(settings());
    CHECK(!d.has_cameras());
    CHECK(!d.on_message("smart_vms/cameras/116_79-81tqh/ai_zones/PLATE", PLATE_ZONES));  // camera not known yet
    CHECK(d.on_message("smart_vms/cameras/company/116", CAMS));
    CHECK(d.on_message("smart_vms/cameras/116_loi-vao-nha-tron/ai_zones/ZONE", ZONE_ZONES));
    CHECK(!d.on_message("smart_vms/cameras/116_x/ai_zones/FACE_RETAIL", "{}"));
    std::map<std::string, long long> ids;
    json cfg = d.runtime_config(base(), ids);
    REQUIRE(cfg["cameras"].size() == 3);
    CHECK(cfg["models"][0]["id"] == "vehicle_det");
    CHECK(starts_with(cfg["version"].get<std::string>(), "vms-"));
    const long long plate_cam = ids.at("camera:116_79-81tqh");
    const json* plate = rule_of(cfg, "plate_recognition", plate_cam);
    REQUIRE(plate);
    CHECK((*plate)["config"]["logic"] == "aioc");
    CHECK((*plate)["config"]["send_mode"] == 1);
    CHECK((*plate)["config"]["polygon"].size() == 4);
    CHECK((*plate)["config"]["name"] == "PLATE");
    const json* ww = rule_of(cfg, "wrong_way", plate_cam);
    REQUIRE(ww);  // REVERSE_DIRECTION from the zones payload (no lines topic)
    CHECK((*ww)["is_enabled"] == true);
    CHECK((*ww)["config"]["point"]["x"] == 0.69);
    CHECK(rule_of(cfg, "no_helmet", plate_cam)->at("is_enabled") == true);  // no state: allowed
    const json* intr = rule_of(cfg, "intrusion");
    REQUIRE(intr);
    CHECK(d.rule_ref(py_str((*intr)["id"]))->zone_code == "POLY_774111");
    CHECK(rule_of(cfg, "crowd_count") == nullptr);  // no zone drawn yet: no rule
    {  // a PLATE camera without its PLATE polygon: nothing runs (the VMS app reads no plate there either)
        Directory d2(settings());
        d2.on_message("smart_vms/cameras/company/116", CAMS);
        std::map<std::string, long long> ids2;
        json c2 = d2.runtime_config(base(), ids2);
        CHECK(rule_of(c2, "plate_recognition") == nullptr);
        CHECK(rule_of(c2, "no_helmet") == nullptr);
    }
    // the VMS turns violations off for the camera; ids stay the same
    CHECK(d.on_message("smart_vms/ai_config/state/aaaa-1/PLATE/violations",
                       R"({"camera_id":"aaaa-1","module_enabled":true,"allowed_codes":["WRONG_WAY"]})"));
    json cfg2 = d.runtime_config(base(), ids);
    CHECK(ids.at("camera:116_79-81tqh") == plate_cam);
    CHECK(rule_of(cfg2, "no_helmet", plate_cam)->at("is_enabled") == false);
    CHECK(rule_of(cfg2, "wrong_way", plate_cam)->at("is_enabled") == true);
    CHECK(rule_of(cfg2, "plate_recognition", plate_cam)->at("id") == (*plate)["id"]);
    CHECK(cfg2["version"] != cfg["version"]);
}

TEST_CASE("vms encode: PLATE event and violation, ZONE, CROWD, bbox") {
    RuleRef ref{"PLATE", "aaaa-1", "116_79-81tqh", "z-plate", "PLATE", "PLATE", ""};
    json extra = {{"plate", "72H06436"}, {"status", "DETECTED"}, {"plate_color", "YELLOW"}, {"direction", nullptr},
                  {"vehicle_type", "CAR"}, {"manufacturer", "Thaco"}, {"color", nullptr}, {"total_number_of_seats", 40}};
    auto m = encode_event(plate_event("101", extra), ref, "116", {"vehicle/k1.jpg", std::string("plate/k2.jpg")});
    REQUIRE(m);
    CHECK(m->topic == "smart_vms/ai_events/PLATE");
    json expect = json::parse(R"({"ai_modules":"PLATE","camera_id":"aaaa-1","camera_code":"116_79-81tqh",
      "organization_id":116,"event_time":"2026-11-25T08:09:10.123000+00:00","entity_type":"VEHICLE",
      "snapshot_url":"vehicle/k1.jpg","plate_crop_url":"plate/k2.jpg",
      "payload":{"direction":null,"vehicle":{"license_plate":{"text":"72H06436","status":"DETECTED","plate_color":"YELLOW",
        "image":"plate/k2.jpg","crop_url":"plate/k2.jpg"},"vehicle_type":"CAR","car_type":null,"manufacturer":"Thaco",
        "color":null,"total_number_of_seats":40}}})");
    CHECK(m->body == expect);
    // a violation without a plate (the motorbike never reached the plate zone), image upload failed
    json vx = {{"plate", nullptr},
               {"vehicle_type", "MOTORBIKE"},
               {"violation_type_code", "OVERLOAD_PASSENGER"},
               {"violation_evidence", {{"rider_count", 3}, {"max_riders", 2}}}};
    auto v = encode_event(plate_event("102", vx), ref, "116", {"", std::nullopt});
    REQUIRE(v);
    CHECK(v->body["snapshot_url"] == "");
    CHECK(v->body["payload"]["violation_type_code"] == "OVERLOAD_PASSENGER");
    CHECK(v->body["payload"]["violation_evidence"]["rider_count"] == 3);
    CHECK(v->body["payload"]["vehicle"]["license_plate"]["status"] == "NOT_DETECTED");
    CHECK(v->body["payload"]["vehicle"]["license_plate"]["text"].is_null());
    CHECK(v->body["payload"]["vehicle"]["license_plate"]["image"].is_null());

    RuleRef zref{"ZONE", "bbbb-2", "116_loi-vao-nha-tron", "z-1", "POLY_774111", "Cổng", ""};
    json ze = plate_event("201", {{"dwell_s", 2}});
    ze["details"]["class"] = "person";
    auto z = encode_event(ze, zref, "116", {"zone/k.jpg", std::nullopt});
    REQUIRE(z);
    CHECK(z->topic == "smart_vms/ai_events/ZONE");
    CHECK(z->body["entity_type"] == "PERSON");
    CHECK(z->body["payload"]["zone_id"] == "POLY_774111");
    CHECK(z->body["payload"]["zone_name"] == "Cổng");

    RuleRef cref{"CROWD_DETECTION", "cccc-3", "116_san-cot-co", "z-9", "POLY_9", "Sân", ""};
    auto c = encode_event(plate_event("301", {{"count", 12}, {"max_count", 10}}), cref, "116", {"anomaly/k.jpg", {}});
    REQUIRE(c);
    CHECK(c->topic == "smart_vms/ai_events/CROWD_DETECTION");
    CHECK(c->body["submodule_code"] == "CROWD_DETECTION");
    CHECK(c->body["payload"]["type"] == "CROWD_THRESHOLD_EXCEEDED");
    CHECK(c->body["payload"]["person_count"] == 12);
    CHECK(c->body["payload"]["threshold"] == 10);
    CHECK(c->body["payload"]["zone_id"] == "z-9");
    CHECK(image_categories(ref) == std::pair<std::string, std::string>{"vehicle", "plate"});
    CHECK(image_categories(cref).first == "anomaly");

    VmsCamera cam{"aaaa-1", "116_79-81tqh", "79-81", "rtsp://x", {"PLATE"}, {{"PLATE", "PLATE"}}};
    json lv = {{"camera_id", 1},
               {"timestamp", 1795594150.5},
               {"bounding_boxes", json::array({{{"x", 0.1}, {"y", 0.2}, {"w", 0.3}, {"h", 0.4}, {"label", "72H06436"},
                                                {"confidence", 0.9}, {"class_id", 3}, {"color", "#ff0000"}, {"track_id", 7}}})}};
    auto b = encode_bbox(lv, cam, "116");
    CHECK(b.topic == "smart_vms/ai/bbox/116_79-81tqh");
    CHECK(b.body["ai_modules"] == "PLATE");
    CHECK(b.body["detections"][0]["class"] == "Xe máy");
    CHECK(b.body["detections"][0]["label"] == "72H06436");
    CHECK(b.body["detections"][0]["bbox"] == json::array({0.1, 0.2, 0.4, 0.6}));
    // with a PLATE polygon: only the vehicles anchored inside (anchor of this box: (0.25, 0.552))
    cam.plate_polygon = json::array({{{"x", 0.2}, {"y", 0.5}}, {{"x", 0.3}, {"y", 0.5}}, {{"x", 0.3}, {"y", 0.6}}, {{"x", 0.2}, {"y", 0.6}}});
    CHECK(encode_bbox(lv, cam, "116").body["detections"].size() == 1);
    cam.plate_polygon = json::array({{{"x", 0.5}, {"y", 0.5}}, {{"x", 0.9}, {"y", 0.5}}, {{"x", 0.9}, {"y", 0.9}}});
    CHECK(encode_bbox(lv, cam, "116").body["detections"].empty());
}

TEST_CASE("vms plane: config, event upload + publish, retries, bbox rate") {
    const std::string dir = tmpdir();
    VmsSettings s = settings();
    s.base_config = dir + "/base.json";
    s.state_dir = dir;
    s.bbox_fps = 1000;
    FakeBus bus;
    FakeS3 s3;
    VmsPlane p(s, &bus, &s3);
    int changes = 0;
    p.set_on_change([&] { changes++; });
    CHECK_THROWS_AS(p.get_config(), ApiError);  // no base bundle
    REQUIRE(write_file(s.base_config, dumps(base())));
    CHECK_THROWS_AS(p.get_config(), ApiError);  // no camera list yet
    p.on_message("smart_vms/cameras/company/116", CAMS);
    p.on_message("smart_vms/cameras/116_79-81tqh/ai_zones/PLATE", PLATE_ZONES);
    CHECK(changes == 2);
    json cfg = p.get_config();
    CHECK(file_exists(dir + "/vms_ids.json"));
    const std::string rid = py_str(rule_of(cfg, "plate_recognition")->at("id"));

    OutgoingEvent ev;
    ev.name = "ev1";
    ev.payload = plate_event(rid, {{"plate", "72H06436"}, {"vehicle_type", "CAR"}});
    ev.image = "JPEG-FULL";
    ev.crop = "JPEG-PLATE";
    ev.crop_label = "plate_crop";
    p.publish_event(ev);
    REQUIRE(s3.puts.size() == 2);
    REQUIRE(bus.sent.size() == 1);
    auto [topic, body, qos] = bus.sent[0];
    CHECK(topic == "smart_vms/ai_events/PLATE");
    CHECK(qos == 1);
    CHECK(starts_with(body["snapshot_url"].get<std::string>(), "vehicle/"));
    CHECK(starts_with(body["plate_crop_url"].get<std::string>(), "plate/"));
    CHECK(body["camera_id"] == "aaaa-1");

    // S3 down: retried with the same keys, then sent without the image
    s3.fail_status = 503;
    s3.puts.clear();
    ev.name = "ev2";
    CHECK_THROWS_AS(p.publish_event(ev), ApiError);
    const std::string first_key = s3.puts[0].first;
    CHECK_THROWS_AS(p.publish_event(ev), ApiError);
    CHECK((s3.puts[2].first == first_key || s3.puts[3].first == first_key));
    p.publish_event(ev);  // 3rd pass: sent without images
    CHECK(bus.sent.size() == 2);
    CHECK(std::get<1>(bus.sent[1])["snapshot_url"] == "");
    // S3 refuses the key (4xx): no retry, sent without the image at once
    s3.fail_status = 403;
    ev.name = "ev3";
    p.publish_event(ev);
    CHECK(bus.sent.size() == 3);
    // broker offline: retryable error, nothing lost
    s3.fail_status = 0;
    bus.online = false;
    ev.name = "ev4";
    CHECK_THROWS_AS(p.publish_event(ev), ApiError);
    bus.online = true;
    p.publish_event(ev);
    CHECK(bus.sent.size() == 4);
    // a rule the VMS no longer has: dropped (no exception)
    ev.payload["ai_rule_id"] = 999999;
    ev.name = "ev5";
    p.publish_event(ev);
    CHECK(bus.sent.size() == 4);

    // bbox: the VMS camera only, "no detections" once
    const std::string cam = py_str(cfg["cameras"][0]["id"]);
    json lv = {{"timestamp", 1.0}, {"bounding_boxes", json::array({{{"x", 0.6}, {"y", 0.5}, {"w", 0.1}, {"h", 0.2}, {"class_id", 2}, {"track_id", 1}}})}};  // in the PLATE zone
    json empty = {{"timestamp", 3.0}, {"bounding_boxes", json::array()}};  // > 1 s later: no coasting
    p.publish_live(cam, lv);
    p.publish_live(cam, empty);
    p.publish_live(cam, empty);
    p.publish_live("424242", lv);
    CHECK(bus.sent.size() == 6);
    CHECK(std::get<0>(bus.sent[4]) == "smart_vms/ai/bbox/" + cfg["cameras"][0]["code"].get<std::string>());
    CHECK(std::get<2>(bus.sent[4]) == 0);
    CHECK(std::get<1>(bus.sent[5])["detections"].empty());
    CHECK(p.metrics()["events_sent"] == 4);
    rm_rf(dir);
}

TEST_CASE("vms directory: zones published under the camera's old code are matched by camera_id") {
    Directory d(settings());
    d.on_message("smart_vms/cameras/company/116", CAMS);
    std::string zones = PLATE_ZONES;
    // the VMS publishes the zones of 116_79-81tqh (renamed) under its old code 79-81tqh
    CHECK(d.on_message("smart_vms/cameras/79-81tqh/ai_zones/PLATE", zones));
    CHECK(d.on_message("smart_vms/cameras/79-81tqh/ai_zones/PLATE/lines",
                       R"({"camera_code":"79-81tqh","camera_id":"aaaa-1","lines":[{"id":"l1","code":"REVERSE_DIRECTION",
                           "name":"REVERSE_DIRECTION","line":{"points":[{"x":0.1,"y":0.5},{"x":0.9,"y":0.5}]},
                           "point":{"x":0.5,"y":0.3},"direction_vector":[0,-1],"ai_modules":"PLATE"}],"total":1})"));
    // another camera's PLATE zones under this camera's code: not used
    d.on_message("smart_vms/cameras/116_79-81tqh/ai_zones/PLATE",
                 R"({"camera_id":"zzzz","ai_zones":[{"code":"PLATE","name":"PLATE","points":[[0,0],[0.1,0],[0.1,0.1]]}]})");
    std::map<std::string, long long> ids;
    json cfg = d.runtime_config(base(), ids);
    const long long cam = ids.at("camera:116_79-81tqh");
    const json* plate = rule_of(cfg, "plate_recognition", cam);
    REQUIRE(plate);
    CHECK((*plate)["config"]["polygon"].size() == 4);
    const json* ww = rule_of(cfg, "wrong_way", cam);
    REQUIRE(ww);  // from the lines topic (preferred over the line shape in the zones payload)
    CHECK((*ww)["config"]["point"]["y"] == 0.3);
}

TEST_CASE("vms bbox smoother: alpha-beta, coasting, reset") {
    BboxSmoother sm;
    auto box = [](double x, double t) {
        (void)t;
        return json::array({{{"x", x}, {"y", 0.5}, {"w", 0.1}, {"h", 0.1}, {"track_id", 4}, {"class_id", 2}}});
    };
    // a box moving 0.01 per 50 ms frame: the filter follows it, with a jittered measurement it moves less than it
    double t = 0, x = 0.2;
    json out;
    for (int i = 0; i < 40; ++i, t += 0.05, x += 0.01) out = sm.apply(box(x + (i % 2 ? 0.004 : -0.004), t), t);
    const double last_x = out[0]["x"].get<double>();
    CHECK(std::abs(last_x - (x - 0.01)) < 0.01);
    // the track disappears: coasts 3 frames, then gone
    for (int i = 0; i < 3; ++i) {
        t += 0.05;
        out = sm.apply(json::array(), t);
        REQUIRE(out.size() == 1);
        CHECK(out[0]["x"].get<double>() > last_x);
    }
    t += 0.05;
    CHECK(sm.apply(json::array(), t).empty());
    // after a gap the track restarts from the measurement; untracked boxes pass as they are
    json b = box(0.7, 0);
    b.push_back({{"x", 0.1}, {"y", 0.1}, {"w", 0.1}, {"h", 0.1}, {"track_id", -1}});
    out = sm.apply(b, t + 5);
    REQUIRE(out.size() == 2);
    CHECK(out[0]["x"] == 0.7);
}

TEST_CASE("vms pacer: jitter clock evens out bursty arrivals") {
    JitterClock c(0.3);
    // frames every 50 ms arriving with 30-90 ms of varying lag: play-out spacing stays close to the frame spacing
    double prev = -1, worst = 0;
    for (int i = 0; i < 400; ++i) {
        const double pts = 1000 + i * 0.05;
        const double lag = 0.03 + ((i * 37) % 7) * 0.01;
        const double at = c.play_at(pts, pts + lag);
        CHECK(at >= pts + lag);
        CHECK(at <= pts + lag + 0.3);
        if (i > 200 && prev > 0) worst = std::max(worst, std::abs((at - prev) - 0.05));
        prev = at;
    }
    CHECK(worst < 0.03);
    CHECK(c.delay() < 0.3);
    // a jump in time resyncs
    const double at = c.play_at(5000, 5000.05);
    CHECK(at < 5000.4);
}

TEST_CASE("vms bbox: half-way frame") {
    json a = {{"timestamp", 1.0}, {"detections", json::array({{{"id", "obj_1"}, {"bbox", {0.1, 0.1, 0.2, 0.2}}}})}};
    json b = {{"timestamp", 1.08},
              {"detections", json::array({{{"id", "obj_1"}, {"bbox", {0.2, 0.1, 0.3, 0.2}}}, {{"id", "obj_2"}, {"bbox", {0.5, 0.5, 0.6, 0.6}}}})}};
    json m = midpoint_bbox(a, b);
    CHECK(m["timestamp"].get<double>() == doctest::Approx(1.04));
    CHECK(m["detections"][0]["bbox"] == json::array({0.15, 0.1, 0.25, 0.2}));
    CHECK(m["detections"][1]["bbox"] == json::array({0.5, 0.5, 0.6, 0.6}));  // new: as is
}
