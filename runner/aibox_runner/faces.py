"""Employee photo -> face embedding through the engine (only when an embedding model is loaded).

GET /api/v1/runtime/pending-faces -> [{id, employee_id, image_url, image_path (absolute, same box), status}]
engine: {"cmd":"embed","req":"face-<id>","path":"<snap_dir>/face-<id>.jpg","model":"<embedding model id>"}
     -> {"t":"embed","req":"face-<id>","ok":true,"vec":[...]}  | {"ok":false,"error":"no_face"}
POST /api/v1/runtime/face-embeddings {"items":[{face_id, status: ok|no_face|error, embedding, error}]}
"""
from __future__ import annotations

import base64
import logging
import os
from pathlib import Path
from typing import Any

from .protocol import EmbedResult

LOG = logging.getLogger("aibox.faces")


def embedding_models(models: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [m for m in models if m.get("type") == "embedding" or "face:embed" in (m.get("provides") or [])]


def face_pipeline_models(models: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """face:detect + face:embed providers (loaded whenever available so employee photos can be enrolled)."""
    return [m for m in models if {"face:detect", "face:embed"} & set(m.get("provides") or [])]


class FaceEnroller:
    def __init__(self, api, engine, snap_dir: str, timeout: float = 5.0):
        self.api = api
        self.engine = engine
        self.snap_dir = Path(snap_dir)
        self.timeout = timeout
        self.done = 0
        self.batch = 20

    def _image(self, item: dict[str, Any]) -> bytes | None:
        if item.get("image_path") and os.path.exists(item["image_path"]):
            return Path(item["image_path"]).read_bytes()
        if item.get("image_base64"):
            return base64.b64decode(item["image_base64"])
        url = item.get("image_url") or item.get("url")
        if url:
            return self.api.get_bytes(str(url))
        return None

    def run_once(self, model_id: str) -> int:
        """Returns the number of results posted (0 = nothing to do or not possible)."""
        items = self.api.pending_faces()
        if not items:
            return 0
        self.snap_dir.mkdir(parents=True, exist_ok=True)
        results = []
        for item in items[:self.batch]:
            fid = item.get("id")
            path = self.snap_dir / f"face-{fid}.jpg"
            try:
                data = self._image(item)
                if not data:
                    results.append({"face_id": fid, "status": "error", "embedding": None, "error": "image not available"})
                    continue
                path.write_bytes(data)
                res = self.engine.request({"cmd": "embed", "req": f"face-{fid}", "path": str(path), "model": model_id},
                                          self.timeout)
                if not isinstance(res, EmbedResult):
                    LOG.warning("face %s: no embed reply from engine (retry next round)", fid)
                    break  # engine busy or without embed support: do not block on every photo
                if res.ok and res.vec:
                    results.append({"face_id": fid, "status": "ok", "embedding": [float(v) for v in res.vec], "error": None})
                else:
                    results.append({"face_id": fid, "embedding": None, "error": res.error,
                                    "status": "no_face" if (res.error or "no_face") == "no_face" else "error"})
            except Exception as exc:
                LOG.warning("face %s: %s", fid, exc)
            finally:
                try:
                    path.unlink()
                except OSError:
                    pass
        if results:
            self.api.post_face_embeddings(results)
            self.done += len(results)
            LOG.info("posted %d face embeddings", len(results))
        return len(results)
