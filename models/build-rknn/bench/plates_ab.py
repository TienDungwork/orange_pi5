"""Plate-read quality of eng_load runs (plates.jsonl): per run, the vehicle tracks that got a text, how many of them
have a well-formed Vietnamese plate as their best read, the best-read confidence, and how stable the reads of a track
are (share of its reads equal to its most common text). Stdlib only.
python3 plates_ab.py RUN_DIR [RUN_DIR ...]"""
import json
import re
import statistics as st
import sys
from collections import Counter, defaultdict

# 2 digits province + series (1-2 letters, or letter+digit for motorbikes) + 4-5 digits; '-' / '.' / ' ' ignored
VN = re.compile(r"^\d{2}[A-Z]{1,2}\d?\d{4,5}$")


def norm(t):
    return re.sub(r"[^0-9A-Z]", "", str(t).upper())


for d in sys.argv[1:]:
    tr = defaultdict(list)
    for ln in open(d + "/plates.jsonl"):
        o = json.loads(ln)
        tr[(o["cam"], o["track"])].append((norm(o["text"]), float(o.get("conf") or 0)))
    n = len(tr)
    best = {k: max(v, key=lambda x: x[1]) for k, v in tr.items()}
    ok = [k for k, b in best.items() if VN.match(b[0])]
    hi = [k for k in ok if best[k][1] >= 0.7]
    stab = [Counter(t for t, _ in v).most_common(1)[0][1] / len(v) for v in tr.values() if len(v) >= 2]
    reads = sum(len(v) for v in tr.values())
    print(f"{d.rstrip('/').split('/')[-1]:24s} reads {reads:5d} | tracks {n:4d} | well-formed best {len(ok):4d} "
          f"({100 * len(ok) / max(1, n):4.1f} %) | well-formed & conf>=0.7 {len(hi):4d} ({100 * len(hi) / max(1, n):4.1f} %) "
          f"| best conf median {st.median([b[1] for b in best.values()]) if best else 0:.3f} "
          f"| read agreement (>=2 reads) {st.mean(stab) if stab else 0:.2f}")
