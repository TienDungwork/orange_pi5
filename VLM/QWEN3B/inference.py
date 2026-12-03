from __future__ import annotations

import base64
import json
import mimetypes
import time
from pathlib import Path
from typing import Any

from model_loader import ModelLoadError, get_engine_client
from utils import (
    build_detection_instruction,
    build_detection_instruction_retry,
    build_qa_instruction,
    collect_objects_from_parsed,
    draw_bboxes,
    ensure_detection_intent,
    expand_detection_user_query,
    extract_objects_from_raw_text,
    parse_json_payload,
)


def _image_to_data_url(image_path: Path) -> str:
    mime, _ = mimetypes.guess_type(str(image_path))
    if not mime or not mime.startswith("image/"):
        mime = "image/jpeg"
    b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


class VisionInferenceService:
    """Web giữ nguyên; engine = vLLM-QAIC (torch_qaic device)."""

    def __init__(self) -> None:
        self.engine = get_engine_client()

    def _generate(self, image_path: Path, prompt: str, max_new_tokens: int = 768) -> dict:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": _image_to_data_url(image_path)}},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        return self.engine.chat(messages, max_tokens=max_new_tokens)

    def _run_detection(
        self,
        image_path: Path,
        query_for_detection: str,
    ) -> tuple[str, list[dict[str, Any]], dict[str, Any] | None, float]:
        engine_latency = 0.0
        out = self._generate(
            image_path,
            build_detection_instruction(query_for_detection),
            max_new_tokens=1536,
        )
        raw = out["text"]
        if out.get("latency_s") is not None:
            engine_latency += float(out["latency_s"])
        parsed = parse_json_payload(raw)
        objects = collect_objects_from_parsed(parsed)
        if not objects:
            objects = extract_objects_from_raw_text(raw)

        if objects:
            return raw, objects, parsed, engine_latency

        out_retry = self._generate(
            image_path,
            build_detection_instruction_retry(query_for_detection),
            max_new_tokens=1536,
        )
        raw_retry = out_retry["text"]
        if out_retry.get("latency_s") is not None:
            engine_latency += float(out_retry["latency_s"])
        parsed_retry = parse_json_payload(raw_retry)
        objects_retry = collect_objects_from_parsed(parsed_retry)
        if not objects_retry:
            objects_retry = extract_objects_from_raw_text(raw_retry)

        combined_raw = raw if not objects_retry else f"{raw}\n--- retry ---\n{raw_retry}"
        return combined_raw, objects_retry, parsed_retry or parsed, engine_latency

    def analyze(
        self,
        image_path: Path,
        user_prompt: str,
        task_mode: str | None = None,
    ) -> dict[str, Any]:
        task = (task_mode or "").strip().lower()
        if task in ("qa", "ask", "vqa"):
            detection_mode = False
        elif task in ("detection", "detect", "bbox", "grounding"):
            detection_mode = True
        else:
            detection_mode = ensure_detection_intent(user_prompt)

        t0 = time.perf_counter()
        if detection_mode:
            query_for_detection = (
                expand_detection_user_query(user_prompt)
                if task in ("detection", "detect", "bbox", "grounding")
                else user_prompt
            )
            raw, objects, parsed, engine_latency = self._run_detection(
                image_path, query_for_detection
            )
            wall_s = round(time.perf_counter() - t0, 3)

            if parsed is None and not objects:
                output_name, clean_objects = draw_bboxes(image_path, [])
                return {
                    "mode": "detection",
                    "answer": (
                        "Mình chưa tách được JSON bbox từ model. "
                        "Bạn thử diễn đạt rõ đối tượng cần tìm, hoặc xem phần output raw của model bên dưới."
                    ),
                    "raw_output": raw,
                    "bbox_json": {"objects": []},
                    "result_image": output_name,
                    "parse_ok": False,
                    "latency_s": wall_s,
                    "engine_latency_s": round(engine_latency, 3) if engine_latency else None,
                }

            output_name, clean_objects = draw_bboxes(image_path, objects)
            answer = ""
            if isinstance(parsed, dict):
                answer = str(parsed.get("answer") or "")
            if not answer:
                answer = f"Đã tìm thấy {len(clean_objects)} đối tượng."

            parse_ok = (parsed is not None) or (len(clean_objects) > 0)
            return {
                "mode": "detection",
                "answer": answer,
                "raw_output": raw,
                "bbox_json": {"objects": clean_objects},
                "result_image": output_name,
                "parse_ok": parse_ok,
                "latency_s": wall_s,
                "engine_latency_s": round(engine_latency, 3) if engine_latency else None,
            }

        out = self._generate(image_path, build_qa_instruction(user_prompt), max_new_tokens=512)
        wall_s = round(time.perf_counter() - t0, 3)
        answer = out["text"]
        return {
            "mode": "qa",
            "answer": answer,
            "raw_output": answer,
            "bbox_json": {"objects": []},
            "result_image": None,
            "parse_ok": True,
            "latency_s": wall_s,
            "engine_latency_s": out.get("latency_s"),
        }


service = VisionInferenceService()


def run_inference(image_path: Path, user_prompt: str, task_mode: str | None = None) -> dict[str, Any]:
    try:
        result = service.analyze(image_path, user_prompt, task_mode=task_mode)
    except ModelLoadError:
        raise
    result["bbox_json_pretty"] = json.dumps(result["bbox_json"], ensure_ascii=False, indent=2)
    result["engine"] = "vllm-qaic"
    return result
