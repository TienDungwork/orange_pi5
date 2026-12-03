"""Parse NSP / DRAM từ qaic-util -q."""
from __future__ import annotations

import re
import subprocess
from typing import Any


_RE = {
    "nsp_total": re.compile(r"Nsp Total:\s*(\d+)", re.I),
    "nsp_free": re.compile(r"Nsp Free:\s*(\d+)", re.I),
    "dram_total": re.compile(r"Dram Total:\s*(\d+)\s*KB", re.I),
    "dram_free": re.compile(r"Dram Free:\s*(\d+)\s*KB", re.I),
    "status": re.compile(r"^\s*Status:\s*(\S+)", re.I | re.M),
}


def _kb_to_gb(kb: int) -> float:
    return round(kb / (1024 * 1024), 2)


def fetch_qaic_stats() -> dict[str, Any]:
    try:
        proc = subprocess.run(
            ["sg", "qaic", "-c", "/opt/qti-aic/tools/qaic-util -q"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        text = proc.stdout or proc.stderr or ""
        if proc.returncode != 0 and not text.strip():
            return {"ok": False, "error": f"qaic-util exit {proc.returncode}"}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": str(exc)}

    vals: dict[str, Any] = {}
    for key, pat in _RE.items():
        m = pat.search(text)
        if not m:
            continue
        vals[key] = m.group(1) if key == "status" else int(m.group(1))

    if "nsp_total" not in vals or "dram_total" not in vals:
        return {"ok": False, "error": "Không parse được NSP/DRAM", "raw_tail": text[-500:]}

    nsp_total = int(vals["nsp_total"])
    nsp_free = int(vals.get("nsp_free", 0))
    nsp_used = max(0, nsp_total - nsp_free)
    dram_total = int(vals["dram_total"])
    dram_free = int(vals.get("dram_free", 0))
    dram_used = max(0, dram_total - dram_free)

    return {
        "ok": True,
        "status": vals.get("status", "unknown"),
        "nsp": {
            "used": nsp_used,
            "free": nsp_free,
            "total": nsp_total,
            "pct": round(100.0 * nsp_used / nsp_total, 1) if nsp_total else 0.0,
        },
        "dram": {
            "used_kb": dram_used,
            "free_kb": dram_free,
            "total_kb": dram_total,
            "used_gb": _kb_to_gb(dram_used),
            "free_gb": _kb_to_gb(dram_free),
            "total_gb": _kb_to_gb(dram_total),
            "pct": round(100.0 * dram_used / dram_total, 1) if dram_total else 0.0,
        },
    }
