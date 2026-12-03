#!/usr/bin/env bash
# Replay comparison: the same engine stdout through the Python runner and aibox-core.
#   bash tools/run_replay.sh [BUILD_DIR] [OUT_DIR]     (cwd = core/; needs python3 + numpy + Pillow + httpx)
# Scenarios: a synthetic face scenario (tools/gen_scenario.py), the C2 zone / counting / plate scenario
# (tools/gen_scenario_c2.py) and, if present, OUT_DIR/fake/{config,engine}.*
set -euo pipefail
BUILD=${1:-build}
OUT=${2:-replay-out}
mkdir -p "$OUT"
python3 tools/gen_scenario.py "$OUT/synth" --seconds 180
python3 tools/gen_scenario_c2.py "$OUT/c2" --seconds ${C2_SECONDS:-300}
status=0
for sc in "$OUT"/*/; do
  sc=${sc%/}
  [ -f "$sc/config.json" ] && [ -f "$sc/engine.jsonl" ] || continue
  echo "== $(basename "$sc")"
  python3 tools/replay_py.py --config "$sc/config.json" --input "$sc/engine.jsonl" > "$sc/py.jsonl"
  "$BUILD/aibox-core-replay" --config "$sc/config.json" --input "$sc/engine.jsonl" --spool "$(mktemp -d)" > "$sc/cpp.jsonl"
  echo "-- strict"
  python3 tools/compare_replay.py "$sc/py.jsonl" "$sc/cpp.jsonl" --show 3 || true
  # the decision: everything equal except the track Python picks (set order = PYTHONHASHSEED) among same-frame
  # tracks of one vehicle
  echo "-- vehicle ties normalised"
  python3 tools/compare_replay.py "$sc/py.jsonl" "$sc/cpp.jsonl" --vehicle-ties || status=1
done
exit $status
