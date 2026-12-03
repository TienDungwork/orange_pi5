# MAC utilisation per model from rkprof output (RKNN perf detail): uv run --no-project python macs.py DIR_OF_TXT
import re, sys, glob, os
# Sum MACs of conv/matmul ops from RKNN perf-detail tables; utilisation vs 1 core peak (INT8 1024 MAC/clk, FP16 256, 1 GHz)
for fn in sorted(glob.glob(sys.argv[1] + "/*.txt")):
    macs = 0; t_conv = 0; t_all = 0; ddr_kb = 0; low = []
    run = None; ops = {}
    for ln in open(fn, encoding="utf-8", errors="ignore"):
        m = re.match(r"PERF_RUN (\d+)", ln)
        if m: run = int(m.group(1))
        m = re.match(r"\s*(\d+)\s+(\S+)\s+(\S+)\s+(NPU|CPU|GPU)\s+(.*)", ln)
        if not m: continue
        op, dt, tgt, rest = m.group(2), m.group(3), m.group(4), m.group(5)
        shapes = re.findall(r"\(([\d,]+)\)", rest)
        tm = re.search(r"\s(\d+)\s+[\d.]*/?[\d.]*/?[\d.]*\s+\d", rest)
        cols = rest.split()
        # Time(us) is the column after Cycles a/b/c
        ti = None
        for i, c in enumerate(cols):
            if re.fullmatch(r"\d+/\d+/\d+", c): ti = int(cols[i + 1]); break
        if ti is None: continue
        t_all += ti; ops[op] = ops.get(op, 0) + ti
        if op.startswith("Conv") and len(shapes) >= 3:
            w = [int(x) for x in shapes[1].split(",")]
            o = [int(x) for x in shapes[-1].split(",")] if False else None
            outs = re.findall(r"\(([\d,]+)\)", rest)
            # output shape = first shape after the input group; take the shape with 4 dims that follows weight/bias
            o4 = [s for s in outs[2:] if s.count(",") == 3]
            if not o4: continue
            o = [int(x) for x in o4[0].split(",")]
            dw = w[0] == 1 and w[1] == o[1] and o[1] > 1
            mac = o[0] * o[1] * o[2] * o[3] * (1 if dw else w[1]) * w[2] * w[3]
            macs += mac; t_conv += ti
    peak = (256 if "fp16" in fn else 1024) * 1e3  # MAC per us at 1 GHz
    name = os.path.basename(fn)[:-4]
    top = sorted(ops.items(), key=lambda x: -x[1])[:5]
    print(f"{name:36s} GMAC {macs/1e9:5.2f} | ops sum {t_all/1e3:5.2f} ms (conv {t_conv/1e3:5.2f}) run {run/1e3 if run else 0:5.2f} ms"
          f" | MAC util whole {macs/(t_all*peak)*100:4.1f}% conv-only {macs/(t_conv*peak)*100:4.1f}% | top {[(k, round(v/t_all*100)) for k,v in top]}")
