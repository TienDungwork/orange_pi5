from aibox_runner.capabilities import model_command, plan_camera, select_models

PERSON = {"id": "person_det", "type": "yolo_det", "stage": "frame", "files": {"2": "p_b2.cix", "8": "p_b8.cix"},
          "input": {"width": 640, "height": 384}, "output": {"format": "yolo11_normboxes_int8"},
          "classes": ["person"], "provides": ["detect:person"], "cost_ms": 2.2}
COCO = {"id": "coco_det", "type": "yolo_det", "stage": "frame", "files": {"8": "coco.cix"},
        "classes": ["person", "bicycle", "car", "motorbike", "bus", "truck"],
        "provides": ["detect:person", "detect:bicycle", "detect:car", "detect:motorbike", "detect:bus", "detect:truck"],
        "cost_ms": 3.0}
VEHICLE = {"id": "vehicle_det", "type": "yolo_det", "stage": "frame", "files": {"8": "v.cix"},
           "classes": ["bicycle", "car", "motorbike", "bus", "truck"],
           "provides": ["detect:bicycle", "detect:car", "detect:motorbike", "detect:bus", "detect:truck"], "cost_ms": 2.4}
FACE_DET = {"id": "face_det", "type": "face_det", "stage": "crop", "crop_of": ["person"], "files": {"1": "f.cix"},
            "provides": ["face:detect"], "cost_ms": 1.0}
FACE_EMB = {"id": "face_emb", "type": "embedding", "stage": "crop", "after": "face_det", "files": {"1": "e.cix"},
            "output": {"dim": 512}, "provides": ["face:embed"], "cost_ms": 1.5}
PLATE_DET = {"id": "plate_det", "type": "yolo_det", "stage": "crop", "crop_of": ["car", "motorbike", "bus", "truck"],
             "files": {"1": "pd.cix"}, "classes": ["plate"], "provides": ["plate:detect"]}
PLATE_OCR = {"id": "plate_ocr", "type": "ocr_ctc", "stage": "crop", "after": "plate_det", "files": {"1": "po.cix"},
             "provides": ["plate:read"]}
FIRE = {"id": "fire_smoke", "type": "yolo_det", "stage": "lowfps", "fps": 2, "files": {"4": "fs.cix"},
        "classes": ["fire", "smoke"], "provides": ["detect:fire", "detect:smoke"]}
ALL = [PERSON, COCO, VEHICLE, FACE_DET, FACE_EMB, PLATE_DET, PLATE_OCR, FIRE]


def rule(t, **cfg):
    return {"id": hash(t) % 1000, "camera_id": 3, "type": t, "config": cfg, "is_enabled": True}


def test_person_only_prefers_cheapest_single_cap_model():
    sel, missing = select_models(["detect:person"], ALL)
    assert [m["id"] for m in sel] == ["person_det"] and not missing


def test_single_model_for_several_capabilities():
    sel, _ = select_models(["detect:person", "detect:car"], ALL)
    assert [m["id"] for m in sel] == ["coco_det"]


def test_plan_camera_mixed_rules():
    cam = {"id": 3, "rtsp_url": "rtsp://127.0.0.1:8554/cam_3", "fps": 25}
    rules = [rule("intrusion", confidence=0.6, fps=8), rule("illegal_parking", classes=["car"], confidence=0.4),
             rule("face_recognition"), rule("fire_smoke", confidence=0.35)]
    p = plan_camera(cam, rules, ALL)
    assert p.models == ["coco_det"]
    assert p.classes["coco_det"] == ["person", "car"]
    assert p.crop_models == ["face_det", "face_emb"]
    assert p.lowfps_models == ["fire_smoke"]
    assert p.classes["fire_smoke"] == ["fire", "smoke"]
    assert p.conf == 0.35
    assert p.fps == 8  # max over rules that set fps (unset = "theo camera"), capped by camera fps 25
    assert plan_camera({"id": 4}, [rule("intrusion")], ALL).fps == 0  # nothing set: every source frame
    assert not p.missing


def test_plan_plate_pulls_dependencies_and_order():
    p = plan_camera({"id": 1, "fps": 5}, [rule("plate_recognition", classes=["car"])], ALL)
    assert p.crop_models == ["plate_det", "plate_ocr"]
    assert p.models == ["vehicle_det"] and p.classes["vehicle_det"] == ["car"]
    assert p.fps == 5


def test_after_dependency_added_automatically():
    sel, missing = select_models(["face:embed"], ALL)
    ids = [m["id"] for m in sel]
    assert "face_det" in ids and "face_emb" in ids and "person_det" in ids and not missing


def test_missing_and_failed_models():
    p = plan_camera({"id": 1}, [rule("vehicle_detect"), rule("intrusion")], [PERSON])
    assert p.models == ["person_det"]
    assert p.missing == ["detect:bus", "detect:car", "detect:motorbike", "detect:truck"]
    assert list(p.rules_missing.values()) == [["detect:car", "detect:motorbike", "detect:bus", "detect:truck"]]
    # coco failed in the engine -> fall back to person_det + vehicle_det
    p2 = plan_camera({"id": 1}, [rule("vehicle_detect"), rule("intrusion")], ALL, unavailable={"coco_det"})
    assert sorted(p2.models) == ["person_det", "vehicle_det"]


def test_explicit_requires_from_api_wins():
    r = rule("intrusion")
    r["requires"] = ["detect:car"]
    assert plan_camera({"id": 1}, [r], ALL).needed == ["detect:car"]
    # config.classes narrows the catalog's all-vehicle requires
    v = rule("vehicle_detect", classes=["car"])
    v["requires"] = ["detect:car", "detect:motorbike", "detect:bus", "detect:truck"]
    assert plan_camera({"id": 1}, [v], ALL).needed == ["detect:car"]


def test_model_command_paths():
    cmd = model_command(PERSON, "/var/lib/aibox/models")
    assert cmd == {"cmd": "model", "id": "person_det", "type": "yolo_det", "stage": "frame",
                   "files": {"2": "/var/lib/aibox/models/p_b2.cix", "8": "/var/lib/aibox/models/p_b8.cix"},
                   "input": {"width": 640, "height": 384}, "output": {"format": "yolo11_normboxes_int8"},
                   "classes": ["person"]}
    assert model_command(FACE_EMB, "/m")["after"] == "face_det"
    assert model_command({"id": "x", "files": {"1": "/abs/x.cix"}}, "/m")["files"] == {"1": "/abs/x.cix"}


def test_plate_vehicle_attr_is_optional():
    vattr = {"id": "vehicle_attr", "type": "vehicle_attr", "stage": "crop", "crop_of": ["car"], "files": {"1": "va.cix"},
             "provides": ["vehicle:attr"]}
    with_attr = plan_camera({"id": 1}, [rule("plate_recognition", classes=["car"])], ALL + [vattr])
    assert "vehicle_attr" in with_attr.crop_models and not with_attr.missing
    without = plan_camera({"id": 1}, [rule("plate_recognition", classes=["car"])], ALL)
    assert "vehicle_attr" not in without.crop_models and not without.missing and not without.rules_missing


def test_plate_rule_asks_for_1080p_decode():
    from aibox_runner.rules import RULE_TYPES
    assert RULE_TYPES["plate_recognition"].decode_snap == (1920, 1080)
    assert RULE_TYPES["face_recognition"].decode_snap == RULE_TYPES["tailgating"].decode_snap == (1920, 1080)
    assert RULE_TYPES["face_attendance"].auto_fps_max == RULE_TYPES["vehicle_access"].auto_fps_max == 15.0
    assert RULE_TYPES["intrusion"].auto_fps_max is None
    assert getattr(RULE_TYPES["intrusion"], "decode_snap", None) is None
