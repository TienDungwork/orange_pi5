#!/usr/bin/env python3
"""OpenAI-compatible server: AOT Dual-QPC (vision encode + lang decode) trên QAIC.

Tối ưu thật theo Qualcomm:
- AOT QPC (kernel native)
- Dual-QPC: vision encoder riêng + language decoder riêng
- Quant: MXFP6 weights + MXINT8 KV cache
"""
from __future__ import annotations

import argparse
import base64
import io
import os
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

os.environ.setdefault("QAIC_VISIBLE_DEVICES", "0")
os.environ.setdefault("VLLM_TARGET_DEVICE", "qaic")

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from PIL import Image
from pydantic import BaseModel, Field
import uvicorn

from vllm import LLM, SamplingParams


def _b64_to_image(data_url: str) -> Image.Image:
    raw = data_url
    if "," in raw and raw.startswith("data:"):
        raw = raw.split(",", 1)[1]
    img = Image.open(io.BytesIO(base64.b64decode(raw))).convert("RGB")
    return img


def _build_prompt(question: str) -> str:
    placeholder = "<|vision_start|><|image_pad|><|vision_end|>"
    return (
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        f"<|im_start|>user\n{placeholder}{question}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


class ChatMessage(BaseModel):
    role: str
    content: Any


class ChatRequest(BaseModel):
    model: str | None = None
    messages: list[ChatMessage]
    max_tokens: int = 256
    temperature: float = 0.0


class Engines:
    vision: LLM | None = None
    lang: LLM | None = None
    model_id: str = "Qwen/Qwen2.5-VL-3B-Instruct"


ENG = Engines()


def create_engines(model: str, max_model_len: int, seq_len: int) -> None:
    # Qualcomm Dual-QPC example resolution (smart_resize -> 364x532, vision_size=247)
    # 1 card / 8 NSP: pack Dual-QPC bằng cách chia core theo workload
    # (vision encode nhẹ, lang decode nóng) + MXFP6/MXINT8 — không phải cắt giả.
    height = [354]
    width = [536]
    vision_size = 247  # (26*38)//4 after smart_resize
    mm_kwargs = {
        "min_pixels": 4 * 28 * 28,
        "max_pixels": 364 * 532,
        "fps": 1,
    }
    base_qaic = {
        "height": height,
        "width": width,
        "split_model_io": True,
        "kv_offload": True,
        "mm_processor_kwargs": {
            "min_pixels": mm_kwargs["min_pixels"],
            "max_pixels": mm_kwargs["max_pixels"],
        },
    }

    # Vision encoder trước (pooling) — AOT QPC trên 2 NSP
    vision_args = {
        "model": model,
        "runner": "pooling",
        "max_model_len": 1024,
        "long_prefill_token_threshold": 1024,
        "enable_prefix_caching": False,
        "mm_processor_kwargs": mm_kwargs,
        "limit_mm_per_prompt": {"image": 1, "video": 0, "audio": 0},
        "mm_processor_cache_gb": 0,
        "max_num_seqs": 1,
        "async_scheduling": False,
        "additional_config": {
            "device_group": [0],
            "override_qaic_config": {**base_qaic, "num_cores": 2},
        },
    }

    # Language decoder: 6 NSP + MXFP6 weights + MXINT8 KV
    lang_args = {
        "model": model,
        "max_model_len": max_model_len,
        "long_prefill_token_threshold": seq_len,
        "enable_prefix_caching": False,
        "mm_processor_kwargs": mm_kwargs,
        "limit_mm_per_prompt": {"image": 1, "video": 0, "audio": 0},
        "mm_processor_cache_gb": 0,
        "enable_mm_embeds": True,
        "max_num_seqs": 1,
        "quantization": "mxfp6",
        "kv_cache_dtype": "mxint8",
        "additional_config": {
            "device_group": [0],
            "override_qaic_config": {
                **base_qaic,
                "num_cores": 6,
                "vision_size": vision_size,
            },
        },
    }

    print("[qaic-aot] Loading vision encoder (AOT QPC)...", flush=True)
    ENG.vision = LLM(**vision_args)
    print("[qaic-aot] Loading language decoder (MXFP6/MXINT8)...", flush=True)
    ENG.lang = LLM(**lang_args)
    ENG.model_id = model
    print("[qaic-aot] Ready.", flush=True)


def run_vlm(image: Image.Image, question: str, max_tokens: int) -> str:
    assert ENG.vision is not None and ENG.lang is not None
    prompt = _build_prompt(question)
    req_id = f"uuid_{uuid.uuid4().hex[:8]}"
    vision_inputs = [
        {
            "prompt": prompt,
            "multi_modal_data": {"image": image},
            "multi_modal_uuids": {"image": req_id},
        }
    ]
    vision_out = ENG.vision.encode(vision_inputs, pooling_task="embed")
    embed = vision_out[0].outputs.data

    lang_inputs = [
        {
            "prompt": prompt,
            "multi_modal_data": {
                "image": {
                    "image_embeds": embed,
                    "image_grid_thw": torch.tensor([[-1, -1, -1]]),
                }
            },
            "multi_modal_uuids": {"image": req_id},
        }
    ]
    sp = SamplingParams(temperature=0.0, max_tokens=max_tokens, stop_token_ids=[151643])
    outs = ENG.lang.generate(lang_inputs, sampling_params=sp)
    return outs[0].outputs[0].text.strip()


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield


app = FastAPI(title="QAIC AOT Dual-QPC OpenAI Server", lifespan=lifespan)


@app.get("/health")
def health():
    ok = ENG.lang is not None and ENG.vision is not None
    return {"status": "ok" if ok else "starting", "mode": "aot-dual-qpc", "model": ENG.model_id}


@app.get("/v1/models")
def models():
    return {
        "object": "list",
        "data": [{"id": ENG.model_id, "object": "model", "owned_by": "qaic-aot"}],
    }


@app.post("/v1/chat/completions")
def chat(req: ChatRequest):
    if ENG.lang is None or ENG.vision is None:
        raise HTTPException(503, "Engine chưa sẵn sàng")

    # Lấy text + image cuối cùng từ messages
    question = ""
    image: Image.Image | None = None
    for msg in req.messages:
        content = msg.content
        if isinstance(content, str):
            question = content
            continue
        if isinstance(content, list):
            for part in content:
                if not isinstance(part, dict):
                    continue
                ptype = part.get("type")
                if ptype == "text":
                    question = str(part.get("text") or question)
                elif ptype == "image_url":
                    url = (part.get("image_url") or {}).get("url") or ""
                    if url.startswith("data:"):
                        image = _b64_to_image(url)
                    elif url.startswith("file://"):
                        image = Image.open(url[7:]).convert("RGB")

    if image is None:
        raise HTTPException(400, "Cần image_url (data URL) cho VLM")
    if not question.strip():
        raise HTTPException(400, "Prompt trống")

    t0 = time.time()
    try:
        text = run_vlm(image, question.strip(), max_tokens=max(1, req.max_tokens))
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(500, f"QAIC AOT infer lỗi: {exc}") from exc
    dt = time.time() - t0

    return JSONResponse(
        {
            "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": ENG.model_id,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "latency_s": round(dt, 3),
            },
        }
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8001)
    p.add_argument("--max-model-len", type=int, default=2048)
    p.add_argument("--seq-len", type=int, default=128)
    args = p.parse_args()

    create_engines(args.model, args.max_model_len, args.seq_len)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
