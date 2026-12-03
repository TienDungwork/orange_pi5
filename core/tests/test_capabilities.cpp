// Port of runner/tests/test_capabilities.py (+ the planning half of test_high_v09 face_functions_take_a_head_detector).
#include "capabilities.hpp"
#include "rules/registry.hpp"
#include "core.hpp"
#include "helpers.hpp"

using namespace t;

namespace caps {
const json PERSON = json::parse(R"({"id": "person_det", "type": "yolo_det", "stage": "frame", "files": {"2": "p_b2.cix", "8": "p_b8.cix"},
  "input": {"width": 640, "height": 384}, "output": {"format": "yolo11_normboxes_int8"},
  "classes": ["person"], "provides": ["detect:person"], "cost_ms": 2.2})");
const json COCO = json::parse(R"({"id": "coco_det", "type": "yolo_det", "stage": "frame", "files": {"8": "coco.cix"},
  "classes": ["person", "bicycle", "car", "motorbike", "bus", "truck"],
  "provides": ["detect:person", "detect:bicycle", "detect:car", "detect:motorbike", "detect:bus", "detect:truck"], "cost_ms": 3.0})");
const json VEHICLE = json::parse(R"({"id": "vehicle_det", "type": "yolo_det", "stage": "frame", "files": {"8": "v.cix"},
  "classes": ["bicycle", "car", "motorbike", "bus", "truck"],
  "provides": ["detect:bicycle", "detect:car", "detect:motorbike", "detect:bus", "detect:truck"], "cost_ms": 2.4})");
const json FACE_DET = json::parse(R"({"id": "face_det", "type": "face_det", "stage": "crop", "crop_of": ["person"], "files": {"1": "f.cix"},
  "provides": ["face:detect"], "cost_ms": 1.0})");
const json FACE_EMB = json::parse(R"({"id": "face_emb", "type": "embedding", "stage": "crop", "after": "face_det", "files": {"1": "e.cix"},
  "output": {"dim": 512}, "provides": ["face:embed"], "cost_ms": 1.5})");
const json PLATE_DET = json::parse(R"({"id": "plate_det", "type": "yolo_det", "stage": "crop", "crop_of": ["car", "motorbike", "bus", "truck"],
  "files": {"1": "pd.cix"}, "classes": ["plate"], "provides": ["plate:detect"]})");
const json PLATE_OCR = json::parse(R"({"id": "plate_ocr", "type": "ocr_ctc", "stage": "crop", "after": "plate_det", "files": {"1": "po.cix"},
  "provides": ["plate:read"]})");
const json FIRE = json::parse(R"({"id": "fire_smoke", "type": "yolo_det", "stage": "lowfps", "fps": 2, "files": {"4": "fs.cix"},
  "classes": ["fire", "smoke"], "provides": ["detect:fire", "detect:smoke"]})");
const std::vector<json> ALL = {PERSON, COCO, VEHICLE, FACE_DET, FACE_EMB, PLATE_DET, PLATE_OCR, FIRE};
}  // namespace caps
using namespace caps;

static json rule(const std::string& t, json cfg = json::object(), int id = 0) {
    return {{"id", id ? id : static_cast<int>(std::hash<std::string>()(t) % 1000)}, {"camera_id", 3}, {"type", t},
            {"config", cfg}, {"is_enabled", true}};
}

static std::vector<std::string> ids(const std::vector<json>& ms) {
    std::vector<std::string> out;
    for (const auto& m : ms) out.push_back(m["id"].get<std::string>());
    return out;
}

using SV = std::vector<std::string>;

TEST_CASE("person_only_prefers_cheapest_single_cap_model") {
    auto [sel, missing] = select_models({"detect:person"}, ALL);
    CHECK(ids(sel) == SV{"person_det"});
    CHECK(missing.empty());
}

TEST_CASE("single_model_for_several_capabilities") {
    auto [sel, missing] = select_models({"detect:person", "detect:car"}, ALL);
    CHECK(ids(sel) == SV{"coco_det"});
}

TEST_CASE("plan_camera_mixed_rules") {
    json cam = {{"id", 3}, {"rtsp_url", "rtsp://127.0.0.1:8554/cam_3"}, {"fps", 25}};
    std::vector<json> rules = {rule("intrusion", {{"confidence", 0.6}, {"fps", 8}}),
                               rule("illegal_parking", {{"classes", {"car"}}, {"confidence", 0.4}}), rule("face_recognition"),
                               rule("fire_smoke", {{"confidence", 0.35}})};
    auto p = plan_camera(cam, rules, ALL);
    CHECK(p.models == SV{"coco_det"});
    CHECK(p.classes["coco_det"] == SV{"person", "car"});
    CHECK(p.crop_models == SV{"face_det", "face_emb"});
    CHECK(p.lowfps_models == SV{"fire_smoke"});
    CHECK(p.classes["fire_smoke"] == SV{"fire", "smoke"});
    CHECK(p.conf == 0.35);
    // coco_det serves intrusion (fps 8), parking and the face rule ("theo camera"): no fps_max -> the face type cap 20
    CHECK(p.model_fps == std::map<std::string, double>{{"coco_det", 20.0}, {"fire_smoke", 2.0}});
    CHECK(p.fps == 20);  // camera decode rate = the fastest detector
    CHECK(plan_camera({{"id", 4}}, {rule("intrusion")}, ALL).fps == AUTO_FPS_MAX_MODEL);
    CHECK(plan_camera({{"id", 4}}, {}, ALL).fps == 0);
    CHECK(p.missing.empty());
}

TEST_CASE("plan_plate_pulls_dependencies_and_order") {
    auto p = plan_camera({{"id", 1}, {"fps", 5}}, {rule("plate_recognition", {{"classes", {"car"}}})}, ALL);
    CHECK(p.crop_models == SV{"plate_det", "plate_ocr"});
    CHECK(p.models == SV{"vehicle_det"});
    CHECK(p.classes["vehicle_det"] == SV{"car"});
    CHECK(p.fps == 5);  // camera fps 5 caps every detector
    CHECK(p.model_fps["vehicle_det"] == 5);
}

TEST_CASE("after_dependency_added_automatically") {
    auto [sel, missing] = select_models({"face:embed"}, ALL);
    auto i = ids(sel);
    for (const char* m : {"face_det", "face_emb", "person_det"}) CHECK(std::find(i.begin(), i.end(), m) != i.end());
    CHECK(missing.empty());
}

TEST_CASE("missing_and_failed_models") {
    auto p = plan_camera({{"id", 1}}, {rule("vehicle_detect"), rule("intrusion")}, {PERSON});
    CHECK(p.models == SV{"person_det"});
    CHECK(p.missing == SV{"detect:car", "detect:motorbike"});  // bus / truck are "car" now
    REQUIRE(p.rules_missing.size() == 1);
    CHECK(p.rules_missing.begin()->second == SV{"detect:car", "detect:motorbike"});
    auto p2 = plan_camera({{"id", 1}}, {rule("vehicle_detect"), rule("intrusion")}, ALL, {"coco_det"});
    auto m = p2.models;
    std::sort(m.begin(), m.end());
    CHECK(m == SV{"person_det", "vehicle_det"});
}

TEST_CASE("explicit_requires_from_api_wins") {
    json r = rule("intrusion");
    r["requires"] = {"detect:car"};
    CHECK(plan_camera({{"id", 1}}, {r}, ALL).needed == SV{"detect:car"});
    json v = rule("vehicle_detect", {{"classes", {"car"}}});
    v["requires"] = {"detect:car", "detect:motorbike", "detect:bus", "detect:truck"};
    CHECK(plan_camera({{"id", 1}}, {v}, ALL).needed == SV{"detect:car"});
}

TEST_CASE("model_command_paths") {
    json cmd = model_command(PERSON, "/var/lib/aibox/models");
    CHECK(cmd == json::parse(R"({"cmd": "model", "id": "person_det", "type": "yolo_det", "stage": "frame",
        "files": {"2": "/var/lib/aibox/models/p_b2.cix", "8": "/var/lib/aibox/models/p_b8.cix"},
        "input": {"width": 640, "height": 384}, "output": {"format": "yolo11_normboxes_int8"}, "classes": ["person"]})"));
    CHECK(model_command(FACE_EMB, "/m")["after"] == "face_det");
    CHECK(model_command({{"id", "x"}, {"files", {{"1", "/abs/x.cix"}}}}, "/m")["files"] == json{{"1", "/abs/x.cix"}});
}

TEST_CASE("plate_vehicle_attr_is_optional") {
    json vattr = {{"id", "vehicle_attr"}, {"type", "vehicle_attr"}, {"stage", "crop"}, {"crop_of", {"car"}},
                  {"files", {{"1", "va.cix"}}}, {"provides", {"vehicle:attr"}}};
    auto all2 = ALL;
    all2.push_back(vattr);
    auto with_attr = plan_camera({{"id", 1}}, {rule("plate_recognition", {{"classes", {"car"}}})}, all2);
    CHECK(std::find(with_attr.crop_models.begin(), with_attr.crop_models.end(), "vehicle_attr") != with_attr.crop_models.end());
    CHECK(with_attr.missing.empty());
    auto without = plan_camera({{"id", 1}}, {rule("plate_recognition", {{"classes", {"car"}}})}, ALL);
    CHECK(std::find(without.crop_models.begin(), without.crop_models.end(), "vehicle_attr") == without.crop_models.end());
    CHECK(without.missing.empty());
    CHECK(without.rules_missing.empty());
}

TEST_CASE("plate_rule_asks_for_1080p_decode") {
    auto hd = std::make_pair(1920, 1080);
    CHECK(rule_type("plate_recognition")->decode_snap == hd);
    CHECK(rule_type("face_recognition")->decode_snap == hd);
    CHECK(rule_type("tailgating")->decode_snap == hd);
    CHECK(rule_type("face_attendance")->auto_fps_max == 20.0);
    CHECK(rule_type("vehicle_access")->auto_fps_max == 20.0);
    CHECK(!rule_type("intrusion")->auto_fps_max);
    CHECK(!rule_type("intrusion")->decode_snap);
}

TEST_CASE("face_functions_take_a_head_detector_else_coco6") {
    json face = json::parse(R"({"id": "face_det", "type": "face_det", "stage": "crop", "crop_of": ["person", "head"], "provides": ["face:detect"]})");
    json emb = json::parse(R"({"id": "face_emb", "type": "embedding", "stage": "crop", "after": "face_det", "provides": ["face:embed"]})");
    json coco = json::parse(R"({"id": "coco6_det", "type": "yolo_det", "stage": "frame", "classes": ["person", "car"],
        "provides": ["detect:person", "detect:car"]})");
    json head = json::parse(R"({"id": "head_det", "type": "yolo_det", "stage": "frame", "classes": ["head", "head"],
        "class_quality": ["good", "bad"], "provides": ["detect:head"]})");
    json r = {{"id", 1}, {"type", "face_recognition"}, {"config", json::object()}};
    auto p = plan_camera({{"id", 3}}, {r}, {coco, head, face, emb});
    CHECK(p.models == SV{"head_det"});
    CHECK(p.classes["head_det"] == SV{"head", "head"});
    CHECK(p.missing.empty());
    p = plan_camera({{"id", 3}}, {r}, {coco, face, emb});  // no head model: person boxes
    CHECK(p.models == SV{"coco6_det"});
    CHECK(p.classes["coco6_det"] == SV{"person"});
    json intr = {{"id", 2}, {"type", "intrusion"}, {"config", {{"polygon", json::parse(R"([{"x":0,"y":0},{"x":1,"y":0},{"x":1,"y":1}])")}}}};
    p = plan_camera({{"id", 3}}, {intr}, {head, face, emb});  // other functions: no model -> idle
    CHECK(p.missing == SV{"detect:person"});
    CHECK(p.models.empty());
    // class_quality is forwarded to the engine
    CHECK(model_command(head, "/m")["class_quality"] == json{"good", "bad"});
}

TEST_CASE("plate_interval only for zone plate readers") {
    CHECK(!plate_interval({rule("face_recognition")}));
    CHECK(!plate_interval({rule("plate_recognition")}));
    CHECK(plate_interval({rule("plate_recognition", {{"polygon", square()}})}) == 0.15);
    CHECK(!plate_interval({rule("plate_recognition", {{"polygon", square()}}), rule("vehicle_access")}));
}

// 2026-10-23 routing (docs/ARCHITECTURE.md §2.1): one model per pipeline, each at its own rate per camera.
//   face  head_det -> face_det -> face_emb   20 fps | vehicle  vehicle_det -> plate_det -> plate_ocr  20 fps
//   person  coco6 (person only)              15 fps | fire  fire_smoke                               15 fps
// Fixtures shaped like models/manifest.yaml.
namespace box {
const json COCO6 = json::parse(R"({"id": "coco6_det", "type": "yolo_det", "stage": "frame", "files": {"8": "c.cix"},
  "classes": ["person", "bicycle", "car", "motorbike", "bus", "truck"], "provides": ["detect:person"], "fps_max": 15,
  "cost_ms": 2.3})");
const json HEAD = json::parse(R"({"id": "head_det", "type": "yolo_det", "stage": "frame", "classes": ["head", "head"],
  "class_quality": ["bad", "good"], "provides": ["detect:head"], "fps_max": 20, "cost_ms": 2.3})");
const json VEH = json::parse(R"({"id": "vehicle_det", "type": "yolo_det", "stage": "frame", "files": {"8": "v.cix"},
  "output": {"format": "yolo11_dfl_p34"}, "classes": ["car", "motorbike"], "provides": ["detect:car", "detect:motorbike"],
  "fps_max": 20, "cost_ms": 7.6})");
const json FIRE = json::parse(R"({"id": "fire_smoke", "type": "yolo_det", "stage": "frame", "classes": ["fire", "smoke"],
  "provides": ["detect:fire", "detect:smoke"], "fps_max": 15, "cost_ms": 7.0})");
const json FDET = json::parse(R"({"id": "face_det", "type": "face_det", "stage": "crop", "crop_of": ["person", "head"], "provides": ["face:detect"]})");
const json FEMB = json::parse(R"({"id": "face_emb", "type": "embedding", "stage": "crop", "after": "face_det", "provides": ["face:embed"]})");
const json PDET = json::parse(R"({"id": "plate_det", "type": "plate_det", "stage": "crop", "crop_of": ["car", "motorbike"],
  "classes": ["plate"], "provides": ["plate:detect"]})");
const json POCR = json::parse(R"({"id": "plate_ocr", "type": "plate_ocr", "stage": "crop", "after": "plate_det", "provides": ["plate:read"]})");
const std::vector<json> BOX = {COCO6, HEAD, VEH, FDET, FEMB, PDET, POCR, FIRE};  // manifest order
std::vector<json> without(const std::string& id) {
    std::vector<json> out;
    for (const auto& m : BOX)
        if (m["id"] != id) out.push_back(m);
    return out;
}
SV sorted(SV v) {
    std::sort(v.begin(), v.end());
    return v;
}
using MF = std::map<std::string, double>;
}  // namespace box

TEST_CASE("legacy vehicle classes: bus / truck -> car, bicycle dropped") {
    CHECK(normalize_classes({"car", "bus", "truck", "motorbike", "bicycle"}) == SV{"car", "motorbike"});
    CHECK(normalize_classes({"truck"}) == SV{"car"});
    CHECK(normalize_classes({"bicycle"}).empty());
    CHECK(normalize_classes({"person", "bus"}) == SV{"person", "car"});
    // requirements, also inside alternatives; the old "detect:vehicle|" marker of the plate readers is dropped
    CHECK(normalize_requires({"detect:vehicle|detect:car", "detect:vehicle|detect:motorbike", "detect:vehicle|detect:bus",
                              "detect:vehicle|detect:truck", "plate:detect", "plate:read"}) ==
          SV{"detect:car", "detect:motorbike", "plate:detect", "plate:read"});
    CHECK(normalize_requires({"detect:head|detect:person", "face:detect"}) == SV{"detect:head|detect:person", "face:detect"});
    CHECK(normalize_requires({"detect:bicycle", "detect:person"}) == SV{"detect:person"});
    // rule configs saved before: a rule for buses only now asks for cars; bicycle-only falls back to the defaults
    CHECK(rule_requires(rule("vehicle_detect", {{"classes", {"bus", "truck"}}})) == SV{"detect:car"});
    CHECK(rule_requires(rule("vehicle_detect", {{"classes", {"bicycle"}}})) == SV{"detect:car", "detect:motorbike"});
    CHECK(rule_requires(rule("vehicle_detect")) == SV{"detect:car", "detect:motorbike"});
    CHECK(rule_requires(rule("illegal_parking")) == SV{"detect:car"});
    CHECK(rule_requires(rule("parking_occupancy")) == SV{"detect:car"});
    CHECK(rule_requires(rule("plate_recognition")) == SV{"detect:car", "detect:motorbike", "plate:detect", "plate:read"});
    CHECK(rule_requires(rule("speed", {{"classes", {"car"}}, {"read_plate", true}})) ==
          SV{"detect:car", "plate:detect", "plate:read"});
    CHECK(rule_requires(rule("line_cross", {{"classes", {"person", "truck"}}})) == SV{"detect:person", "detect:car"});
    // an older API's requirements are normalised too (classes not set)
    json r = rule("plate_recognition");
    r["requires"] = {"detect:vehicle|detect:car", "detect:vehicle|detect:bus", "plate:detect", "plate:read"};
    CHECK(rule_requires(r) == SV{"detect:car", "plate:detect", "plate:read"});
}

TEST_CASE("coco6 is the person detector only") {
    using namespace box;
    CHECK(usable_classes(COCO6) == SV{"person"});
    CHECK(usable_classes(VEH) == SV{"car", "motorbike"});
    CHECK(usable_classes(HEAD) == SV{"head", "head"});  // channel order and duplicates kept
    CHECK(usable_classes(json::parse(R"({"classes": ["a", "b"], "provides": ["x:y"]})")) == SV{"a", "b"});
    auto p = plan_camera({{"id", 1}}, {rule("intrusion")}, BOX);
    CHECK(p.models == SV{"coco6_det"});
    CHECK(p.classes["coco6_det"] == SV{"person"});
    CHECK(p.model_fps == MF{{"coco6_det", 15.0}});
    CHECK(p.fps == 15);
    // a person function never brings vehicles: line crossing for people and cars = coco6 + vehicle_det
    p = plan_camera({{"id", 1}}, {rule("line_cross", {{"classes", {"person", "car"}}})}, BOX);
    CHECK(sorted(p.models) == SV{"coco6_det", "vehicle_det"});
    CHECK(p.classes["coco6_det"] == SV{"person"});
    CHECK(p.classes["vehicle_det"] == SV{"car"});
    CHECK(p.model_fps == MF{{"coco6_det", 15.0}, {"vehicle_det", 20.0}});  // each pipeline at its own rate
    CHECK(p.fps == 20);
}

TEST_CASE("every vehicle function takes vehicle_det, no coco6 fallback") {
    using namespace box;
    for (const char* t : {"plate_recognition", "vehicle_access", "vehicle_detect", "illegal_parking", "speed", "parking_occupancy"}) {
        CAPTURE(t);
        auto p = plan_camera({{"id", 1}}, {rule(t)}, BOX);
        CHECK(p.models == SV{"vehicle_det"});
        CHECK(p.missing.empty());
        CHECK(p.model_fps == MF{{"vehicle_det", 20.0}});
        CHECK(p.fps == 20);
    }
    auto p = plan_camera({{"id", 1}}, {rule("plate_recognition")}, BOX);
    CHECK(p.classes["vehicle_det"] == SV{"car", "motorbike"});
    CHECK(p.crop_models == SV{"plate_det", "plate_ocr"});
    CHECK(p.needed == SV{"detect:car", "detect:motorbike", "plate:detect", "plate:read"});
    // legacy bus / truck config -> the car class of vehicle_det
    p = plan_camera({{"id", 1}}, {rule("vehicle_access", {{"classes", {"bus", "truck"}}})}, BOX);
    CHECK(p.models == SV{"vehicle_det"});
    CHECK(p.classes["vehicle_det"] == SV{"car"});
    // speed without plates: no crop models
    p = plan_camera({{"id", 1}}, {rule("speed")}, BOX);
    CHECK(p.crop_models.empty());
    // vehicle_det missing (file) or failed to load: vehicle functions have no model (coco6 is person only)
    p = plan_camera({{"id", 1}}, {rule("plate_recognition")}, without("vehicle_det"));
    CHECK(p.models.empty());
    CHECK(p.missing == SV{"detect:car", "detect:motorbike"});
    p = plan_camera({{"id", 1}}, {rule("plate_recognition")}, BOX, {"vehicle_det"});
    CHECK(p.models.empty());
    CHECK(p.missing == SV{"detect:car", "detect:motorbike"});
}

TEST_CASE("face functions take head_det; coco6 person boxes only on a box without it") {
    using namespace box;
    for (const char* t : {"face_recognition", "face_attendance", "unauthorized_person", "tailgating"}) {
        CAPTURE(t);
        auto p = plan_camera({{"id", 1}}, {rule(t)}, BOX);
        CHECK(p.models == SV{"head_det"});
        CHECK(p.crop_models == SV{"face_det", "face_emb"});
        CHECK(p.model_fps == MF{{"head_det", 20.0}});
    }
    // documented fallback: head_det absent / failed -> coco6 person boxes (at the person pipeline's rate)
    auto p = plan_camera({{"id", 1}}, {rule("face_recognition")}, without("head_det"));
    CHECK(p.models == SV{"coco6_det"});
    CHECK(p.classes["coco6_det"] == SV{"person"});
    CHECK(p.model_fps == MF{{"coco6_det", 15.0}});
    CHECK(plan_camera({{"id", 1}}, {rule("face_recognition")}, BOX, {"head_det"}).models == SV{"coco6_det"});
}

TEST_CASE("fire / smoke is its own pipeline at 15 fps") {
    using namespace box;
    auto p = plan_camera({{"id", 1}}, {rule("fire_smoke")}, BOX);
    CHECK(p.models == SV{"fire_smoke"});
    CHECK(p.lowfps_models.empty());
    CHECK(p.classes["fire_smoke"] == SV{"fire", "smoke"});
    CHECK(p.model_fps == MF{{"fire_smoke", 15.0}});
}

TEST_CASE("one camera, four pipelines: decode once at the fastest rate, each model at its own") {
    using namespace box;
    std::vector<json> rules = {rule("face_recognition", json::object(), 1), rule("intrusion", json::object(), 2),
                               rule("plate_recognition", json::object(), 3), rule("fire_smoke", json::object(), 4)};
    auto p = plan_camera({{"id", 1}}, rules, BOX);
    CHECK(sorted(p.models) == SV{"coco6_det", "fire_smoke", "head_det", "vehicle_det"});
    CHECK(sorted(p.crop_models) == SV{"face_det", "face_emb", "plate_det", "plate_ocr"});
    CHECK(p.classes["coco6_det"] == SV{"person"});
    CHECK(p.classes["vehicle_det"] == SV{"car", "motorbike"});
    CHECK(p.model_fps == MF{{"coco6_det", 15.0}, {"fire_smoke", 15.0}, {"head_det", 20.0}, {"vehicle_det", 20.0}});
    CHECK(p.fps == 20);
    CHECK(p.missing.empty());
    // the camera's own fps caps everything; so does the source rate
    p = plan_camera({{"id", 1}, {"fps", 10}}, rules, BOX);
    CHECK(p.model_fps == MF{{"coco6_det", 10.0}, {"fire_smoke", 10.0}, {"head_det", 10.0}, {"vehicle_det", 10.0}});
    CHECK(p.fps == 10);
    p = plan_camera({{"id", 1}}, rules, BOX, {}, 16.5);
    CHECK(p.model_fps == MF{{"coco6_det", 15.0}, {"fire_smoke", 15.0}, {"head_det", 16.5}, {"vehicle_det", 16.5}});
    CHECK(p.fps == 16.5);
}

TEST_CASE("rule fps sets its model's rate, capped by the model") {
    using namespace box;
    // explicit fps on the person rule: coco6 at 5, the face pipeline untouched
    auto p = plan_camera({{"id", 1}}, {rule("intrusion", {{"fps", 5}}, 1), rule("face_recognition", json::object(), 2)}, BOX);
    CHECK(p.model_fps == MF{{"coco6_det", 5.0}, {"head_det", 20.0}});
    CHECK(p.fps == 20);
    // two rules on one model: the faster one wins; one "theo camera" rule = the model cap
    p = plan_camera({{"id", 1}}, {rule("intrusion", {{"fps", 5}}, 1), rule("loitering", {{"fps", 8}}, 2)}, BOX);
    CHECK(p.model_fps == MF{{"coco6_det", 8.0}});
    p = plan_camera({{"id", 1}}, {rule("intrusion", {{"fps", 5}}, 1), rule("loitering", json::object(), 2)}, BOX);
    CHECK(p.model_fps == MF{{"coco6_det", 15.0}});
    // above the cap: the cap
    p = plan_camera({{"id", 1}}, {rule("intrusion", {{"fps", 25}}, 1)}, BOX);
    CHECK(p.model_fps == MF{{"coco6_det", 15.0}});
    // a lower face fps lowers the camera decode rate too
    p = plan_camera({{"id", 1}}, {rule("face_attendance", {{"fps", 12}}, 1), rule("intrusion", {{"fps", 6}}, 2)}, BOX);
    CHECK(p.model_fps == MF{{"coco6_det", 6.0}, {"head_det", 12.0}});
    CHECK(p.fps == 12);
}

TEST_CASE("the shipped manifest routes every pipeline and loads in the core") {
    std::string text;
    REQUIRE(read_file(std::string(AIBOX_REPO_DIR) + "/models/manifest.yaml", text));
    // no YAML parser in the core (the API sends the manifest as JSON): check the routing keys by text
    auto has = [&](const std::string& s) { return text.find(s) != std::string::npos; };
    CHECK(has("provides: [detect:person]           # vehicles come from vehicle_det"));
    CHECK(has("provides: [detect:car, detect:motorbike]"));
    CHECK(!has("detect:vehicle"));
    CHECK(!has("detect:bus"));
    CHECK(has("crop_of: [car, motorbike]"));
}
