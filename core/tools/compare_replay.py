#!/usr/bin/env python3
"""Diff the replay outputs of the Python runner (replay_py.py) and aibox-core (aibox-core-replay).

Lines are grouped by (kind, input line index) and compared as multisets; floats match within --tol (cosine
similarities are float32 sums in a different order). Prints a summary per kind and the first differences.

    python core/tools/compare_replay.py py.jsonl cpp.jsonl [--tol 2e-4]
"""
from __future__ import annotations

import argparse
import collections
import json
import sys


def norm(v, tol):
    if isinstance(v, bool) or v is None or isinstance(v, str):
        return v
    if isinstance(v, (int, float)):
        return round(float(v) / tol) * tol if isinstance(v, float) or tol else v
    if isinstance(v, list):
        return [norm(x, tol) for x in v]
    if isinstance(v, dict):
        return {k: norm(x, tol) for k, x in sorted(v.items())}
    return v


def close(a, b, tol):
    if isinstance(a, bool) or isinstance(b, bool) or a is None or b is None or isinstance(a, str) or isinstance(b, str):
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) <= tol
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(close(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(close(a[k], b[k], tol) for k in a)
    return a == b


def load(path, vehicle_ties=False):
    groups = collections.defaultdict(list)
    counts = collections.Counter()
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            counts[d["k"]] += 1
            if vehicle_ties and d["k"] == "event" and len(d.get("keys") or []) > 1:
                # one vehicle seen as two tracks in the same frame (car + truck): Python picks the event box from a
                # set (hash order, differs between runs: PYTHONHASHSEED); compare everything but the chosen track
                for fld in ("track", "cls", "bbox", "conf", "source_event_id"):
                    d.pop(fld, None)
                if isinstance(d.get("extra"), dict):
                    d["extra"].pop("vehicle_class", None)  # the class of that chosen box
            groups[(d["k"], d.get("i", -1))].append(d)
    return groups, counts


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("py")
    ap.add_argument("cpp")
    ap.add_argument("--tol", type=float, default=2e-4)
    ap.add_argument("--show", type=int, default=10)
    ap.add_argument("--vehicle-ties", action="store_true", help="ignore the track picked among same-frame tracks of one vehicle")
    a = ap.parse_args()
    gp, cp = load(a.py, a.vehicle_ties)
    gc, cc = load(a.cpp, a.vehicle_ties)
    bad = collections.Counter()
    bad_type = collections.Counter()
    shown = 0
    for key in sorted(set(gp) | set(gc), key=lambda k: (k[1], k[0])):
        x = sorted(gp.get(key, []), key=lambda d: json.dumps(norm(d, 1e-3), sort_keys=True))
        y = sorted(gc.get(key, []), key=lambda d: json.dumps(norm(d, 1e-3), sort_keys=True))
        if len(x) == len(y) and all(close(p, q, a.tol) for p, q in zip(x, y)):
            continue
        bad[key[0]] += 1
        if key[0] == "event":  # which rule family differs
            for t in {d.get("rule_type") for d in x + y}:
                bad_type[t] += 1
        if shown < a.show:
            shown += 1
            print(f"DIFF {key[0]} at input line {key[1]}:\n  py : {json.dumps(x, ensure_ascii=False)[:1500]}\n"
                  f"  cpp: {json.dumps(y, ensure_ascii=False)[:1500]}")
    kinds = sorted(set(cp) | set(cc))
    print("kind        python    c++   differing groups")
    for k in kinds:
        print(f"{k:10s} {cp[k]:7d} {cc[k]:7d}   {bad[k]}")
    types_py = collections.Counter(d.get("rule_type") for (k, _), ds in gp.items() if k == "event" for d in ds)
    types_cpp = collections.Counter(d.get("rule_type") for (k, _), ds in gc.items() if k == "event" for d in ds)
    if types_py or types_cpp:
        print("events by rule type      python    c++   differing lines")
        for t in sorted(set(types_py) | set(types_cpp), key=str):
            print(f"  {str(t):20s} {types_py[t]:7d} {types_cpp[t]:7d}   {bad_type[t]}")
    ok = not bad
    print("IDENTICAL" if ok else "DIFFERENT")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
