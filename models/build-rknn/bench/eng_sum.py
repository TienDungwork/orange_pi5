import json, sys
for d in sys.argv[1:]:
    try:
        r = json.load(open(d + "/result.json"))
    except Exception as e:
        print(d, "NO RESULT", e)
        continue
    v, p, s = r["veh_fps"], r["ppl_fps"], r.get("stat_last") or {}
    c = s.get("crop") or {}
    print("## %s: veh min/mean %.1f/%.1f (n=%d) ppl min %.1f | NPU c0/c1/c2 p50,p90 %s %s %s | engine npu_busy %s | e2e p95 %s | temp %s | memavail %s | cpu %s" % (
        d, min(v.values()), sum(v.values()) / len(v), len(v), min(p.values()), r.get("npu0_p50_p90"), r.get("npu1_p50_p90"),
        r.get("npu2_p50_p90"), r.get("npu_busy_p50"), r.get("e2e_p95_p50"), r.get("temp_max"), r.get("memavail_min"), s.get("cpu")))
    print("   attr/s", {k: round(x, 2) for k, x in r["attr_per_s"].items()}, "crop_npu", s.get("crop_npu_busy"), "dropped", s.get("crop_dropped"))
    print("   ", {k: {kk: vv for kk, vv in x.items() if kk in ("items", "out", "dropped", "dropped_first", "queue")} for k, x in c.items()})
