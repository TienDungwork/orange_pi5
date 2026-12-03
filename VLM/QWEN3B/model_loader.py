from __future__ import annotations

import os
from dataclasses import dataclass

import httpx


@dataclass(frozen=True)
class EngineConfig:
    base_url: str = os.getenv("QAIC_ENGINE_URL", "http://127.0.0.1:8001/v1").rstrip("/")
    model_id: str = os.getenv("QAIC_MODEL_ID", "Qwen/Qwen2.5-VL-3B-Instruct")
    timeout_s: float = float(os.getenv("QAIC_ENGINE_TIMEOUT", "600"))


class ModelLoadError(RuntimeError):
    pass


class QaicEngineClient:
    """Client tới vLLM-QAIC OpenAI-compatible server (device=qaic)."""

    def __init__(self, config: EngineConfig | None = None) -> None:
        self.config = config or EngineConfig()

    def health(self) -> dict:
        url = self.config.base_url.replace("/v1", "") + "/health"
        try:
            with httpx.Client(timeout=10.0) as client:
                r = client.get(url)
                r.raise_for_status()
                return {"ok": True, "status_code": r.status_code, "engine": self.config.base_url}
        except Exception as exc:  # noqa: BLE001
            # fallback: models endpoint
            try:
                with httpx.Client(timeout=10.0) as client:
                    r = client.get(f"{self.config.base_url}/models")
                    r.raise_for_status()
                    return {"ok": True, "models": r.json(), "engine": self.config.base_url}
            except Exception as exc2:  # noqa: BLE001
                raise ModelLoadError(
                    "QAIC engine chưa sẵn sàng.\n"
                    f"- URL: {self.config.base_url}\n"
                    f"- health: {exc}\n"
                    f"- models: {exc2}"
                ) from exc2

    def chat(self, messages: list[dict], max_tokens: int = 512) -> dict:
        payload = {
            "model": self.config.model_id,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.0,
        }
        with httpx.Client(timeout=self.config.timeout_s) as client:
            r = client.post(f"{self.config.base_url}/chat/completions", json=payload)
            if r.status_code >= 400:
                raise ModelLoadError(f"QAIC engine lỗi HTTP {r.status_code}: {r.text[:1000]}")
            data = r.json()
        try:
            text = data["choices"][0]["message"]["content"].strip()
        except Exception as exc:  # noqa: BLE001
            raise ModelLoadError(f"Phản hồi engine không hợp lệ: {data}") from exc
        usage = data.get("usage") or {}
        latency_s = usage.get("latency_s")
        try:
            latency_s = float(latency_s) if latency_s is not None else None
        except (TypeError, ValueError):
            latency_s = None
        return {"text": text, "latency_s": latency_s, "usage": usage}


_client: QaicEngineClient | None = None


def get_engine_client() -> QaicEngineClient:
    global _client
    if _client is None:
        _client = QaicEngineClient()
    return _client


# tương thích tên cũ trong code khác nếu có
def get_model_loader() -> QaicEngineClient:
    return get_engine_client()
