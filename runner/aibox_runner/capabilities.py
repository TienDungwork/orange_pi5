"""Capability resolution: rules require capabilities, models provide them (ARCHITECTURE §2/§3).

Per camera: collect the capabilities its enabled rules need, then greedily pick models covering the most
still-uncovered capabilities (one COCO detector giving detect:person + detect:car beats two detectors), ties broken
by lower cost_ms. `after:` dependencies and `crop_of:` parent detectors are pulled in automatically.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Iterable

from .rules import RULE_TYPES, rule_optional, rule_requires


@dataclass
class CameraPlan:
    camera_id: str
    models: list[str] = field(default_factory=list)          # stage frame
    crop_models: list[str] = field(default_factory=list)     # stage crop, dependency order
    lowfps_models: list[str] = field(default_factory=list)   # stage lowfps
    classes: dict[str, list[str]] = field(default_factory=dict)
    conf: float = 0.5
    fps: float = 10.0
    needed: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    rules_missing: dict[str, list[str]] = field(default_factory=dict)

    @property
    def model_ids(self) -> list[str]:
        return self.models + self.lowfps_models + self.crop_models


def _provides(m: dict[str, Any]) -> set[str]:
    return {str(p) for p in m.get("provides") or []}


def resolve_alternatives(caps: Iterable[str], models: list[dict[str, Any]], unavailable: Iterable[str] = ()) -> list[str]:
    """"a|b" (any of): the first alternative an available model provides (e.g. face functions take head boxes from a
    head detector, else person boxes from coco6), else the first one."""
    bad = set(unavailable)
    have = set().union(*(_provides(m) for m in models if str(m.get("id")) not in bad)) if models else set()
    out: list[str] = []
    for c in caps:
        if "|" in c:
            alts = [a.strip() for a in c.split("|") if a.strip()]
            c = next((a for a in alts if a in have), alts[0] if alts else c)
        if c not in out:
            out.append(c)
    return out


def _cost(m: dict[str, Any]) -> float:
    try:
        return float(m.get("cost_ms") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def select_models(needed: Iterable[str], models: list[dict[str, Any]], unavailable: Iterable[str] = ()) -> tuple[list[dict[str, Any]], set[str]]:
    """Greedy set cover. Returns (selected models, uncovered capabilities)."""
    bad = set(unavailable)
    pool = [m for m in models if str(m.get("id")) not in bad]
    by_id = {str(m.get("id")): m for m in pool}
    uncovered = set(needed)
    selected: list[dict[str, Any]] = []
    sel_ids: set[str] = set()

    def add(m: dict[str, Any]) -> None:
        mid = str(m.get("id"))
        if mid in sel_ids:
            return
        selected.append(m)
        sel_ids.add(mid)
        uncovered.difference_update(_provides(m))

    def best_for(caps: set[str]) -> dict[str, Any] | None:
        cands = [m for m in pool if str(m.get("id")) not in sel_ids and _provides(m) & caps]
        if not cands:
            return None
        # most capabilities covered, then frame stage (shared by every rule), then cheapest, then fewest extras
        return max(cands, key=lambda m: (len(_provides(m) & caps), m.get("stage", "frame") == "frame",
                                         -_cost(m), -len(_provides(m) - caps)))

    while uncovered:
        m = best_for(uncovered)
        if m is None:
            break
        add(m)

    # dependencies: after -> the producing model; crop_of -> a detector of those classes
    changed = True
    while changed:
        changed = False
        for m in list(selected):
            dep = m.get("after")
            if dep and str(dep) not in sel_ids and str(dep) in by_id:
                add(by_id[str(dep)])
                changed = True
            parents = {f"detect:{c}" for c in m.get("crop_of") or []}
            have = set().union(*(_provides(x) for x in selected)) if selected else set()
            if parents and not parents & have:
                p = best_for(parents)
                if p is not None:
                    add(p)
                    changed = True
    return selected, uncovered


def _crop_order(crops: list[dict[str, Any]]) -> list[str]:
    ids = [str(m.get("id")) for m in crops]
    after = {str(m.get("id")): str(m.get("after")) for m in crops if m.get("after")}
    out: list[str] = []

    def visit(i: str, depth: int = 0) -> None:
        if i in out or depth > 10:
            return
        if i in after and after[i] in ids:
            visit(after[i], depth + 1)
        out.append(i)

    for i in ids:
        visit(i)
    return out


def plan_camera(camera: dict[str, Any], rules: list[dict[str, Any]], models: list[dict[str, Any]],
                unavailable: Iterable[str] = ()) -> CameraPlan:
    """rules: this camera's enabled rules (raw API dicts)."""
    cid = str(camera.get("id"))
    plan = CameraPlan(camera_id=cid)
    needed: list[str] = []
    confs, fpss = [], []
    for r in rules:
        for cap in rule_requires(r):
            if cap not in needed:
                needed.append(cap)
        cfg = r.get("config") if isinstance(r.get("config"), dict) else {}
        cls = RULE_TYPES.get(str(r.get("type")))
        default_conf = cls.default_confidence if cls else 0.5
        try:
            confs.append(float(cfg.get("confidence", default_conf)))
        except (TypeError, ValueError):
            confs.append(default_conf)
        try:
            if cfg.get("fps"):  # unset = "theo camera"
                fpss.append(float(cfg["fps"]))
        except (TypeError, ValueError):
            pass
    needed = resolve_alternatives(needed, models, unavailable)
    plan.needed = list(needed)
    optional = [c for r in rules for c in rule_optional(r) if c not in needed]
    selected, missing = select_models(needed + optional, models, unavailable)
    missing -= set(optional)  # optional capabilities without a model are simply not used
    plan.missing = sorted(missing)
    for r in rules:
        miss = [c for c in resolve_alternatives(rule_requires(r), models, unavailable) if c in missing]
        if miss:
            plan.rules_missing[str(r.get("id"))] = miss
    det_classes = {c.split(":", 1)[1] for c in needed if c.startswith("detect:")}
    for m in selected:
        parents = {str(c) for c in m.get("crop_of") or []}
        if parents and not parents & det_classes:  # crop model whose parent class no rule asked for explicitly
            det_classes |= parents
    crops = []
    for m in selected:
        mid, stage = str(m.get("id")), str(m.get("stage") or "frame")
        if stage == "crop":
            crops.append(m)
            continue
        (plan.lowfps_models if stage == "lowfps" else plan.models).append(mid)
        mcls = [str(c) for c in m.get("classes") or []]
        wanted = [c for c in mcls if c in det_classes]
        plan.classes[mid] = wanted or mcls
    plan.crop_models = _crop_order(crops)
    plan.conf = round(max(0.05, min(confs)) if confs else 0.5, 3)
    fps = max(fpss) if fpss else 0.0  # 0 = every frame of the source (the runner caps it at AUTO_FPS_MAX)
    try:
        cam_fps = float(camera.get("fps") or 0)
    except (TypeError, ValueError):
        cam_fps = 0.0
    if cam_fps > 0:
        fps = min(fps, cam_fps) if fps > 0 else cam_fps
    plan.fps = fps
    return plan


def model_command(m: dict[str, Any], models_dir: str) -> dict[str, Any]:
    """Manifest entry -> engine {"cmd":"model"} with absolute file paths."""
    files = {}
    for batch, path in (m.get("files") or {}).items():
        p = str(path)
        files[str(batch)] = p if os.path.isabs(p) or p.startswith("/") else f"{models_dir.rstrip('/')}/{p}"
    cmd: dict[str, Any] = {"cmd": "model", "id": str(m.get("id")), "type": m.get("type"),
                           "stage": m.get("stage") or "frame", "files": files}
    for k in ("input", "output", "classes", "class_quality", "crop_of", "after", "fps"):
        if m.get(k) is not None:
            cmd[k] = m[k]
    return cmd
