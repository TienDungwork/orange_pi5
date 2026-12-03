#!/usr/bin/env bash
# On a production box: run tools/verify.sh in the aibox-core-ci container with sources copied into a tmpfs (all build
# output stays in RAM: the box's USB disk is already saturated by the video pipeline), idle IO priority, low CPU
# priority. Only the small logs are copied back to ~/aibox-dev/out.
#   bash ~/aibox-dev/core/tools/pi_verify.sh strict tests ...      (stages as in verify.sh)
set -euo pipefail
SRC=${SRC:-$HOME/aibox-dev}
mkdir -p "$SRC/out"
exec docker run --rm --name aibox-core-verify --cpu-shares=128 \
  --tmpfs /work:rw,exec,size=${TMPFS:-2500m} --memory=${MEM:-3500m} \
  -e LOOPS="${LOOPS:-20}" -e FUZZ_S="${FUZZ_S:-600}" -e SOAK_S="${SOAK_S:-1800}" -e JOBS="${JOBS:-3}" -e KEEP="${KEEP:-}" \
  -v "$SRC:/src:ro" -v "$SRC/out:/out" aibox-core-ci bash -c '
    rm -rf /out/logs; cp -r /src/core /src/runner /work/ && cd /work/core && rm -rf build-* verify-out
    OUT=/work/out bash tools/verify.sh "$@"; rc=$?
    mkdir -p /out/logs && find /work/out -maxdepth 1 -name "*.log" -size -20M -exec cp {} /out/logs/ \;
    for d in /work/out/replay-*; do [ -f "$d.log" ] && cp "$d.log" /out/logs/; done
    [ -f /work/out/soak/mem.jsonl ] && cp /work/out/soak/mem.jsonl /work/out/soak/time.log /out/logs/ 2>/dev/null
    [ -f /work/out/aibox-core ] && mkdir -p /out/bin && cp /work/out/aibox-core /out/bin/
    exit $rc' verify "$@"
