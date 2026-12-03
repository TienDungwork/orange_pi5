"""AI Box API client (role ai-worker). Login like the old zone-guard backend.py; re-login once on 401."""
from __future__ import annotations

import json
import logging
import threading
from typing import Any

import httpx

LOG = logging.getLogger("aibox.api")


class ApiError(Exception):
    def __init__(self, message: str, status_code: int | None = None, body: str = ""):
        super().__init__(message)
        self.status_code = status_code
        self.body = body

    @property
    def retryable(self) -> bool:
        # 4xx = the API rejected this payload; resending the same body cannot succeed
        c = self.status_code
        return c is None or c >= 500 or c in (401, 403, 408, 429)


def unwrap(payload: Any) -> Any:
    """Accept bare payloads and the `{data: ...}` envelope."""
    if isinstance(payload, dict) and set(payload) <= {"data", "success", "message", "status", "code"} and "data" in payload:
        return payload["data"]
    return payload


class ApiClient:
    def __init__(self, base_url: str, *, token: str | None = None, username: str | None = None,
                 password: str | None = None, timeout: float = 10.0, transport: httpx.BaseTransport | None = None):
        self.base_url = base_url.rstrip("/")
        self._static_token = token
        self._token = token
        self.username, self.password = username, password
        self._lock = threading.RLock()
        self.client = httpx.Client(base_url=self.base_url, timeout=timeout, transport=transport)

    def close(self) -> None:
        self.client.close()

    # ------------------------------------------------------------------ auth
    def _login(self) -> None:
        if self._static_token:
            self._token = self._static_token
            return
        if not self.username:
            raise ApiError("no AIBOX_WORKER_TOKEN and no AI_WORKER_USERNAME/AI_WORKER_PASSWORD configured")
        try:
            r = self.client.post("/api/v1/auth/login", json={"username": self.username, "password": self.password or ""})
        except httpx.HTTPError as exc:
            raise ApiError(f"login failed: {exc}") from exc
        if r.status_code >= 400:
            raise ApiError(f"login failed: HTTP {r.status_code}", r.status_code, r.text[:500])
        body = unwrap(r.json())
        token = body.get("access_token") or body.get("accessToken") if isinstance(body, dict) else None
        if not token:
            raise ApiError("login succeeded but access_token is missing")
        self._token = str(token)

    def request(self, method: str, path: str, **kwargs) -> Any:
        with self._lock:
            if not self._token:
                self._login()
            token = self._token
        for attempt in range(2):
            try:
                r = self.client.request(method, path, headers={"Authorization": f"Bearer {token}"}, **kwargs)
            except httpx.HTTPError as exc:
                raise ApiError(f"{method} {path}: {exc}") from exc
            if r.status_code == 401 and attempt == 0 and not self._static_token:
                with self._lock:
                    self._login()
                    token = self._token
                continue
            if r.status_code >= 400:
                raise ApiError(f"{method} {path}: HTTP {r.status_code}", r.status_code, r.text[:500])
            if not r.content:
                return {}
            try:
                return unwrap(r.json())
            except json.JSONDecodeError:
                return {}
        return {}

    # ------------------------------------------------------------------ runtime endpoints
    def get_config(self) -> dict[str, Any]:
        cfg = self.request("GET", "/api/v1/runtime/config")
        if not isinstance(cfg, dict):
            raise ApiError("runtime/config: expected an object")
        return cfg

    def post_status(self, status: dict[str, Any]) -> None:
        self.request("POST", "/api/v1/runtime/status", json=status)

    def post_event(self, payload: dict[str, Any]) -> Any:
        return self.request("POST", "/api/v1/events", json=payload)

    def post_counters(self, items: list[dict[str, Any]]) -> Any:
        """§8.2 per-minute counters; the API upserts by (rule_id, bucket_start) adding the counts."""
        return self.request("POST", "/api/v1/runtime/counters", json={"items": items})

    def post_attendance(self, items: list[dict[str, Any]]) -> Any:
        """Cumulative face-attendance records; the API merges them idempotently (see attendance.py)."""
        return self.request("POST", "/api/v1/runtime/attendance", json={"items": items})

    def pending_faces(self) -> list[dict[str, Any]]:
        items = self.request("GET", "/api/v1/runtime/pending-faces")
        if isinstance(items, dict):
            items = items.get("items") or items.get("faces") or []
        return [i for i in items if isinstance(i, dict)] if isinstance(items, list) else []

    def post_face_embeddings(self, items: list[dict[str, Any]]) -> Any:
        """{items:[{face_id, status: ok|no_face|error, embedding, error}]} -> {updated, unknown}"""
        return self.request("POST", "/api/v1/runtime/face-embeddings", json={"items": items})

    def get_bytes(self, path_or_url: str) -> bytes:
        """Download an image referenced by pending-faces (relative /storage/... or absolute URL)."""
        with self._lock:
            if not self._token:
                self._login()
            token = self._token
        try:
            r = self.client.get(path_or_url, headers={"Authorization": f"Bearer {token}"})
        except httpx.HTTPError as exc:
            raise ApiError(f"GET {path_or_url}: {exc}") from exc
        if r.status_code >= 400:
            raise ApiError(f"GET {path_or_url}: HTTP {r.status_code}", r.status_code)
        return r.content
