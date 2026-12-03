from __future__ import annotations

import json
import math
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import cv2


ROOT = Path(__file__).resolve().parent
UPLOAD_DIR = ROOT / "uploads"
OUTPUT_DIR = ROOT / "outputs"

UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

# Qwen2-VL: patch 28x28 — tăng pixel khi detect để bbox chính xác hơn (mặc định thường thấp).
QWEN28 = 28
DETECTION_MIN_PIXELS = 512 * QWEN28 * QWEN28
DETECTION_MAX_PIXELS = 1280 * QWEN28 * QWEN28

# Canvas AOT Dual-QPC (smart_resize 354x536 → 364x532). Model hay trả pixel trên canvas này.
AOT_VISION_HEIGHT = int(os.getenv("QAIC_VISION_HEIGHT", "364"))
AOT_VISION_WIDTH = int(os.getenv("QAIC_VISION_WIDTH", "532"))


def _smart_resize(height: int, width: int, factor: int = QWEN28,
                  min_pixels: int = 3136, max_pixels: int = 193648) -> tuple[int, int]:
    """Giống qwen_vl_utils.smart_resize (không phụ thuộc package)."""
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = max(factor, math.ceil(height * beta / factor) * factor)
        w_bar = max(factor, math.ceil(width * beta / factor) * factor)
    return int(h_bar), int(w_bar)


def vision_canvas_size() -> tuple[int, int]:
    """(height, width) canvas mà AOT vision encoder nhìn thấy."""
    return _smart_resize(AOT_VISION_HEIGHT, AOT_VISION_WIDTH)


# Gợi ý từ khóa kích hoạt chế độ grounding/bbox (QA thuần không cần chứa các từ này).
DETECTION_HINTS_VI = (
    "bbox",
    "khung",
    "đánh dấu",
    "vẽ",
    "tìm ",
    " tìm",
    "highlight",
    "khoanh",
    "khoanh vùng",
    "xác định vị trí",
    "phát hiện",
    "nhận diện",
    "định vị",
    "đóng khung",
    "grounding",
    "vùng quan tâm",
)
DETECTION_HINTS_EN = (
    "bbox",
    "bounding box",
    "detect",
    "detection",
    "find all",
    "locate",
    "mark ",
    "highlight",
    "ground",
    "localize",
    "segment box",
)


def ensure_detection_intent(user_prompt: str) -> bool:
    """True nếu người dùng muốn trích bbox/grounding (không dùng intent cho câu hỏi mô tả thuần)."""
    lowered = user_prompt.lower().strip()
    if any(hint in lowered for hint in DETECTION_HINTS_EN):
        return True
    if any(hint in lowered for hint in DETECTION_HINTS_VI):
        return True
    # "tìm" đứng một mình hoặc "tìm xe" — tránh match nhầm "tìm hiểu" bằng word boundary đơn giản
    if re.search(r"(^|\s)tìm(\s|$)", lowered):
        return True
    return False


def parse_json_payload(raw_text: str) -> dict[str, Any] | None:
    candidates = []

    fenced = re.findall(r"```json\s*(.*?)\s*```", raw_text, flags=re.DOTALL | re.IGNORECASE)
    candidates.extend(fenced)

    generic_fenced = re.findall(r"```\s*(.*?)\s*```", raw_text, flags=re.DOTALL)
    candidates.extend(generic_fenced)

    candidates.append(raw_text)

    for candidate in candidates:
        # Ưu tiên array nếu '[' xuất hiện trước '{' (format list bbox_2d của Qwen)
        first_obj = candidate.find("{")
        first_arr = candidate.find("[")
        prefer_array = first_arr != -1 and (first_obj == -1 or first_arr < first_obj)
        snippets = (
            [extract_outer_json_array(candidate), extract_outer_json(candidate)]
            if prefer_array
            else [extract_outer_json(candidate), extract_outer_json_array(candidate)]
        )
        for snippet in snippets:
            if not snippet:
                continue
            try:
                parsed = json.loads(snippet)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                return parsed
            if isinstance(parsed, list):
                return {"objects": parsed, "answer": ""}

    return None


def extract_outer_json(text: str) -> str | None:
    start = text.find("{")
    if start == -1:
        return None

    depth = 0
    for idx in range(start, len(text)):
        char = text[idx]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : idx + 1]
    return None


def extract_outer_json_array(text: str) -> str | None:
    start = text.find("[")
    if start == -1:
        return None

    depth = 0
    in_string = False
    escape = False
    for idx in range(start, len(text)):
        char = text[idx]
        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "[":
            depth += 1
        elif char == "]":
            depth -= 1
            if depth == 0:
                return text[start : idx + 1]
    return None


def denormalize_qwen_bbox(bbox: list[float], width: int, height: int) -> list[int]:
    x1, y1, x2, y2 = [float(v) for v in bbox]
    x1 = int(round(x1 / 1000.0 * width))
    y1 = int(round(y1 / 1000.0 * height))
    x2 = int(round(x2 / 1000.0 * width))
    y2 = int(round(y2 / 1000.0 * height))
    return [x1, y1, x2, y2]


def _clip_xyxy(x1: int, y1: int, x2: int, y2: int, width: int, height: int) -> list[int] | None:
    x1 = max(0, min(x1, width - 1))
    y1 = max(0, min(y1, height - 1))
    x2 = max(0, min(x2, width - 1))
    y2 = max(0, min(y2, height - 1))
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def _map_xyxy(
    x1: float, y1: float, x2: float, y2: float,
    src_w: int, src_h: int, dst_w: int, dst_h: int,
) -> list[int]:
    return [
        int(round(x1 * dst_w / src_w)),
        int(round(y1 * dst_h / src_h)),
        int(round(x2 * dst_w / src_w)),
        int(round(y2 * dst_h / src_h)),
    ]


def sanitize_bbox(bbox: list[float | int], width: int, height: int) -> list[int] | None:
    """
    Chuẩn hóa bbox về pixel ảnh gốc.

    AOT Dual-QPC hay trả pixel trên canvas vision cố định (vd. 532x364), không phải 0–1000.
    Heuristic:
    1) Nếu bbox khớp canvas AOT (và vượt kích thước ảnh gốc) → map canvas → gốc
    2) Else nếu max ≤ 1100 → scale 0–1000 (chuẩn Qwen)
    3) Else → pixel tuyệt đối trên ảnh gốc
    """
    if len(bbox) != 4:
        return None

    try:
        nums = [float(v) for v in bbox]
    except (TypeError, ValueError):
        return None

    x1, y1, x2, y2 = nums
    if x2 <= x1 or y2 <= y1:
        return None

    proc_h, proc_w = vision_canvas_size()
    fits_proc = (
        x1 >= -1
        and y1 >= -1
        and x2 <= proc_w * 1.05
        and y2 <= proc_h * 1.05
    )
    exceeds_orig = x2 > width * 1.02 or y2 > height * 1.02
    canvas_differs = abs(proc_w - width) > 2 or abs(proc_h - height) > 2

    # AOT: pixel trên canvas vision (532x364) — không phải 0–1000
    if fits_proc and canvas_differs and exceeds_orig:
        mapped = _map_xyxy(x1, y1, x2, y2, proc_w, proc_h, width, height)
        return _clip_xyxy(*mapped, width, height)

    if max(nums) <= 1100.0:
        clamped = [max(0.0, min(1000.0, n)) for n in nums]
        nx1, ny1, nx2, ny2 = denormalize_qwen_bbox(clamped, width, height)
        return _clip_xyxy(nx1, ny1, nx2, ny2, width, height)

    return _clip_xyxy(int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2)), width, height)


def draw_bboxes(image_path: Path, objects: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError("Không thể đọc ảnh đầu vào.")

    height, width = image.shape[:2]
    rendered_objects: list[dict[str, Any]] = []

    for obj in objects:
        bbox = obj.get("bbox_2d") or obj.get("bbox") or obj.get("box") or obj.get("bounding_box")
        if isinstance(bbox, dict):
            # Một số model trả {"xmin","ymin","xmax","ymax"} hoặc {x,y,w,h}
            if all(k in bbox for k in ("xmin", "ymin", "xmax", "ymax")):
                bbox = [bbox["xmin"], bbox["ymin"], bbox["xmax"], bbox["ymax"]]
            elif all(k in bbox for k in ("x", "y", "w", "h")):
                bbox = [
                    bbox["x"],
                    bbox["y"],
                    bbox["x"] + bbox["w"],
                    bbox["y"] + bbox["h"],
                ]
        if not isinstance(bbox, list):
            continue

        clean_bbox = sanitize_bbox(bbox, width, height)
        if not clean_bbox:
            continue

        x1, y1, x2, y2 = clean_bbox
        # Chỉ cần bbox trên ảnh; không hiển thị tên class. JSON vẫn có key label (rỗng) để giữ schema.
        label = str(obj.get("label") or "").strip()
        rendered_objects.append({"label": label, "bbox": clean_bbox})

        cv2.rectangle(image, (x1, y1), (x2, y2), (52, 211, 153), 2)

    output_name = f"annotated_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid4().hex[:8]}.jpg"
    output_path = OUTPUT_DIR / output_name
    cv2.imwrite(str(output_path), image)
    return output_name, rendered_objects


def extract_objects_from_raw_text(raw_text: str) -> list[dict[str, Any]]:
    """Fallback: tìm bbox_2d / bbox / cặp (x,y),(x,y) trong output khi JSON lỗi."""
    out: list[dict[str, Any]] = []
    seen: set[tuple[float, float, float, float]] = set()

    def _add(bbox_vals: list[float], label: str = "object") -> None:
        key = tuple(round(v, 2) for v in bbox_vals)
        if key in seen:
            return
        seen.add(key)
        out.append({"label": label, "bbox": bbox_vals})

    bbox_key_pattern = r'["\']?(?:bbox_2d|bbox|box)["\']?\s*:\s*\[\s*([-\d.]+)\s*,\s*([-\d.]+)\s*,\s*([-\d.]+)\s*,\s*([-\d.]+)\s*\]'
    for m in re.finditer(bbox_key_pattern, raw_text, flags=re.IGNORECASE):
        ctx = raw_text[max(0, m.start() - 500) : m.start()]
        label = "object"
        for lm in re.finditer(r'["\']?label["\']?\s*:\s*["\']([^"\']+)["\']', ctx):
            label = lm.group(1)
        _add([float(m.group(i)) for i in range(1, 5)], label)

    # Qwen2-VL đôi khi trả (x1,y1),(x2,y2) thay vì JSON
    for m in re.finditer(
        r"\(\s*([-\d.]+)\s*,\s*([-\d.]+)\s*\)\s*,\s*\(\s*([-\d.]+)\s*,\s*([-\d.]+)\s*\)",
        raw_text,
    ):
        _add([float(m.group(i)) for i in range(1, 5)])

    return out


def expand_detection_user_query(user_prompt: str) -> str:
    """Giữ nguyên mô tả đối tượng; prompt Locate được build ở bước sau (tránh bọc 2 lần)."""
    return user_prompt.strip()


def build_detection_instruction(user_prompt: str) -> str:
    """Prompt grounding theo format chính thức Qwen2-VL."""
    target = user_prompt.strip() or "the object"
    return (
        f"Locate every {target} in this image and output the bbox coordinates in JSON format. "
        'Return a JSON list like: [{"bbox_2d":[x1,y1,x2,y2],"label":"..."}]. '
        "bbox_2d uses the 0-1000 scale (top-left to bottom-right)."
    )


def build_detection_instruction_retry(user_prompt: str) -> str:
    """Prompt dự phòng — ngắn hơn, đúng mẫu Locate của Qwen."""
    target = user_prompt.strip() or "the object"
    return (
        f"Locate {target} in this image and output the bbox coordinates in JSON format."
    )


def normalize_detection_objects(raw_objects: Any) -> list[dict[str, Any]]:
    """Chuẩn hóa objects từ JSON model (bbox / bbox_2d / box / list lồng)."""
    if not isinstance(raw_objects, list):
        return []

    normalized: list[dict[str, Any]] = []
    for obj in raw_objects:
        if not isinstance(obj, dict):
            continue

        bbox = (
            obj.get("bbox_2d")
            or obj.get("bbox")
            or obj.get("box")
            or obj.get("bounding_box")
        )
        if isinstance(bbox, dict):
            if all(k in bbox for k in ("xmin", "ymin", "xmax", "ymax")):
                bbox = [bbox["xmin"], bbox["ymin"], bbox["xmax"], bbox["ymax"]]
            elif all(k in bbox for k in ("x", "y", "w", "h")):
                bbox = [bbox["x"], bbox["y"], bbox["x"] + bbox["w"], bbox["y"] + bbox["h"]]

        if not isinstance(bbox, list) or len(bbox) != 4:
            continue

        label = str(obj.get("label") or obj.get("name") or obj.get("category") or "object").strip()
        normalized.append({"label": label, "bbox": bbox})

    return normalized


def collect_objects_from_parsed(parsed: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not isinstance(parsed, dict):
        return []

    if isinstance(parsed.get("objects"), list):
        return normalize_detection_objects(parsed["objects"])

    # Một số output Qwen trả list dưới key khác
    for key in ("detections", "results", "items"):
        if isinstance(parsed.get(key), list):
            objs = normalize_detection_objects(parsed[key])
            if objs:
                return objs

    # Một số output chỉ có bbox_2d ở root
    root_bbox = parsed.get("bbox_2d") or parsed.get("bbox")
    if isinstance(root_bbox, list) and len(root_bbox) == 4:
        return normalize_detection_objects(
            [{"label": str(parsed.get("label") or "object"), "bbox_2d": root_bbox}]
        )

    return []


def build_qa_instruction(user_prompt: str) -> str:
    return (
        "Bạn là trợ lý thị giác AI, trả lời ngắn gọn, đúng nội dung ảnh, ưu tiên tiếng Việt tự nhiên. "
        f"Câu hỏi: {user_prompt}"
    )
