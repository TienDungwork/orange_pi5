from __future__ import annotations

from datetime import datetime
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from inference import run_inference
from utils import UPLOAD_DIR

app = FastAPI(title="Qwen2.5-VL-3B QAIC Vision App")

templates = Jinja2Templates(directory="templates")
app.mount("/static", StaticFiles(directory="static"), name="static")
app.mount("/uploads", StaticFiles(directory="uploads"), name="uploads")
app.mount("/outputs", StaticFiles(directory="outputs"), name="outputs")


def save_upload(file: UploadFile) -> Path:
    suffix = Path(file.filename or "image.jpg").suffix or ".jpg"
    filename = f"upload_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid4().hex[:8]}{suffix}"
    target_path = UPLOAD_DIR / filename

    with target_path.open("wb") as f:
        f.write(file.file.read())

    return target_path


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse(
        request,
        "index.html",
        {
            "history": [],
        },
    )


@app.post("/api/chat")
async def chat(
    image: UploadFile = File(...),
    prompt: str = Form(...),
    task_mode: str = Form("qa"),
):
    if not prompt.strip():
        return JSONResponse(status_code=400, content={"error": "Prompt không được để trống"})

    if not image.content_type or not image.content_type.startswith("image/"):
        return JSONResponse(status_code=400, content={"error": "Vui lòng upload file ảnh hợp lệ"})

    mode_norm = (task_mode or "qa").strip().lower()
    if mode_norm not in ("qa", "detection"):
        return JSONResponse(
            status_code=400,
            content={"error": "task_mode phải là 'qa' hoặc 'detection'"},
        )

    try:
        saved_image = save_upload(image)
        inference_result = run_inference(saved_image, prompt, task_mode=mode_norm)

        payload = {
            "prompt": prompt,
            "task_mode": mode_norm,
            "answer": inference_result["answer"],
            "mode": inference_result["mode"],
            "parse_ok": inference_result.get("parse_ok", True),
            "bbox_json": inference_result["bbox_json"],
            "bbox_json_pretty": inference_result["bbox_json_pretty"],
            "uploaded_image_url": f"/uploads/{saved_image.name}",
            "result_image_url": f"/outputs/{inference_result['result_image']}" if inference_result["result_image"] else None,
            "raw_output": inference_result["raw_output"],
            "latency_s": inference_result.get("latency_s"),
            "engine_latency_s": inference_result.get("engine_latency_s"),
        }
        return JSONResponse(content=payload)
    except Exception as exc:  # noqa: BLE001
        return JSONResponse(status_code=500, content={"error": f"Lỗi xử lý: {exc}"})


@app.get("/api/qaic-util")
async def qaic_util():
    from qaic_stats import fetch_qaic_stats

    stats = fetch_qaic_stats()
    if not stats.get("ok"):
        return JSONResponse(status_code=503, content=stats)
    return stats


@app.get("/health")
async def health():
    from model_loader import get_engine_client

    try:
        engine = get_engine_client().health()
        return {"status": "ok", "backend": "vllm-qaic", "engine": engine}
    except Exception as exc:  # noqa: BLE001
        return JSONResponse(
            status_code=503,
            content={"status": "degraded", "backend": "vllm-qaic", "error": str(exc)},
        )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8060, reload=True)
