#!/usr/bin/env bash
# Memory-safety / parity verification of aibox-core, run inside Dockerfile.ci (cwd-independent):
#   bash core/tools/verify.sh [stage ...]    stages: strict tests replay asan tsan valgrind soak tidy libfuzzer (default all)
# Env: LOOPS (20), FUZZ_S (600), SOAK_S (1800), JOBS (4). Build dirs core/build-*; delete them afterwards.
set -uo pipefail
CORE="$(cd "$(dirname "$0")/.." && pwd)"
cd "$CORE"
LOOPS=${LOOPS:-20}
FUZZ_S=${FUZZ_S:-600}
SOAK_S=${SOAK_S:-1800}
JOBS=${JOBS:-4}
OUT=${OUT:-$CORE/verify-out}
mkdir -p "$OUT"
stages=("$@")
[ ${#stages[@]} -eq 0 ] && stages=(strict tests replay package asan asan-stb tsan valgrind soak tidy)  # libfuzzer: needs libclang-rt-18-dev
N="ionice -c3 nice -n 19"
# a throwaway broker for the MQTT bus test, in the container's own network namespace (never the box's broker)
if command -v mosquitto > /dev/null; then
  printf 'listener 18830 127.0.0.1\nallow_anonymous true\npersistence false\n' > /tmp/aibox-test-mosq.conf
  mosquitto -c /tmp/aibox-test-mosq.conf -d && export AIBOX_TEST_MQTT_PORT=18830 && sleep 0.5
fi

build() {  # dir, cmake args...
  local d=$1
  shift
  $N cmake -S . -B "$d" "$@" > "$OUT/$(basename "$d").cmake.log" 2>&1 || { echo "cmake failed ($d)"; tail -20 "$OUT/$(basename "$d").cmake.log"; return 1; }
  if ! $N cmake --build "$d" -j"$JOBS" -- -k > "$OUT/$(basename "$d").build.log" 2>&1; then
    echo "build FAILED ($d):"
    grep -E "error|warning" "$OUT/$(basename "$d").build.log" | sort | uniq | head -400
    return 1
  fi
  echo "build ok ($d): $(grep -c 'warning:' "$OUT/$(basename "$d").build.log") warnings"
}

loop_tests() {  # binary label [env...]
  local bin=$1 label=$2
  shift 2
  local ok=0 fail=0 hang=0
  for i in $(seq 1 "$LOOPS"); do
    env "$@" timeout 300 $N "$bin" > "$OUT/$label.run.log" 2>&1
    rc=$?
    if [ $rc -eq 0 ] && ! grep -qE "DEADLYSIGNAL|ERROR: (Address|Thread|Leak)Sanitizer|runtime error|WARNING: ThreadSanitizer" "$OUT/$label.run.log"; then
      ok=$((ok + 1))
    else
      [ $rc -eq 124 ] && hang=$((hang + 1))
      fail=$((fail + 1))
      cp "$OUT/$label.run.log" "$OUT/$label.fail.$i.log"
      echo "  $label run $i rc=$rc: $(grep -m4 -E 'DEADLYSIGNAL|Sanitizer|runtime error|TEST CASE|ERROR: |FATAL' "$OUT/$label.run.log" | cut -c1-200 | tr '\n' '|')"
    fi
  done
  echo "== $label: $LOOPS x full suite: $ok ok, $fail failed ($hang hangs)"
  grep -m1 "test cases" "$OUT/$label.run.log"
}

replay() {  # build dir, label [env...]
  local d=$1 label=$2
  shift 2
  env "$@" $N bash tools/run_replay.sh "$d" "$OUT/replay-$label" > "$OUT/replay-$label.log" 2>&1
  echo "== replay ($label): $(grep -E 'IDENTICAL|DIFFERENT' "$OUT/replay-$label.log" | tr '\n' ' ')"
  grep -E "^(== |-- |apply|attendance|counters|decided|engine|event|lv|lvraw|  [a-z_]+ +[0-9]) " "$OUT/replay-$label.log" | sed 's/^/   /'
  grep -E "Sanitizer|runtime error|DEADLY" "$OUT/replay-$label.log" | head -5
}

ASAN_ENV=(ASAN_OPTIONS=detect_leaks=1:halt_on_error=1:abort_on_error=0:detect_stack_use_after_return=1:strict_string_checks=1
          UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1)
TSAN_ENV=(TSAN_OPTIONS=halt_on_error=1:second_deadlock_stack=1)

for st in "${stages[@]}"; do
  echo "######## $st"
  case $st in
    strict) build build-rel -DCMAKE_BUILD_TYPE=RelWithDebInfo -DAIBOX_CORE_STRICT=ON
            grep "aibox-core: JPEG" "$OUT/build-rel.cmake.log"
            ls -la build-rel/aibox-core build-rel/aibox-core-tests | awk '{print "   " $5, $9}' ;;
    package)  # deployable Release binary for this box: libturbojpeg / libstdc++ / libgcc static, libcurl shared
      build build-deploy -DCMAKE_BUILD_TYPE=Release -DAIBOX_CORE_STATIC=ON -DAIBOX_CORE_TESTS=OFF || continue
      grep "aibox-core: JPEG" "$OUT/build-deploy.cmake.log"
      strip -o "$OUT/aibox-core" build-deploy/aibox-core
      ls -la "$OUT/aibox-core" | awk '{print "   size", $5}'
      file "$OUT/aibox-core" 2>/dev/null | sed 's/^/   /'
      echo "   needed: $(readelf -d "$OUT/aibox-core" | grep NEEDED | sed 's/.*\[\(.*\)\]/\1/' | tr '\n' ' ')"
      "$OUT/aibox-core" --help 2>&1 | head -3 | sed 's/^/   /'
      [ -n "${KEEP:-}" ] || rm -rf build-deploy ;;
    external)  # recorded scenarios mounted at /src/replays/<name>/{config.json,engine.jsonl} -> /out/replays/<name>.cpp.jsonl
      mkdir -p /out/replays
      for sc in /src/replays/*/; do
        n=$(basename "$sc")
        /usr/bin/time -f "%e s, %M kB max RSS" build-rel/aibox-core-replay --config "$sc/config.json" --input "$sc/engine.jsonl" \
          --spool "$(mktemp -d)" > "/out/replays/$n.cpp.jsonl" 2> "$OUT/replay-ext-$n.log"
        echo "== external replay $n rc=$?: $(grep -c '"k":"decided"' "/out/replays/$n.cpp.jsonl") decided lines, $(tail -1 "$OUT/replay-ext-$n.log")"
      done ;;
    tests) loop_tests build-rel/aibox-core-tests release ;;
    replay) replay build-rel release ;;
    asan) build build-asan -DCMAKE_BUILD_TYPE=Debug -DAIBOX_CORE_SANITIZE=asan || continue
          loop_tests build-asan/aibox-core-tests asan "${ASAN_ENV[@]}"
          replay build-asan asan "${ASAN_ENV[@]}"
          env "${ASAN_ENV[@]}" timeout $((FUZZ_S + 120)) $N build-asan/aibox-core-fuzz "$FUZZ_S" 7 > "$OUT/fuzz-asan.log" 2>&1
          echo "== random fuzz (asan) rc=$?: $(tail -1 "$OUT/fuzz-asan.log")"
          grep -m5 -E "Sanitizer|runtime error|DEADLY" "$OUT/fuzz-asan.log"
          # C2: random configs of every rule type, polygons, engine lines through a real Core
          env "${ASAN_ENV[@]}" timeout $((FUZZ_S + 120)) $N build-asan/aibox-core-fuzz-rules --seconds "$FUZZ_S" --seed 11 \
            --spool "$(mktemp -d)" > "$OUT/fuzz-rules-asan.log" 2>&1
          echo "== rule fuzz (asan) rc=$?: $(grep '"seconds"' "$OUT/fuzz-rules-asan.log")"
          grep -m5 -E "Sanitizer|runtime error|DEADLY|terminate" "$OUT/fuzz-rules-asan.log"
          [ -n "${KEEP:-}" ] || rm -rf build-asan ;;
    asan-stb)  # the stb_image / stb_image_write JPEG path (boxes built without libturbojpeg): fuzz only
          build build-asan-stb -DCMAKE_BUILD_TYPE=Debug -DAIBOX_CORE_SANITIZE=asan -DAIBOX_CORE_TURBOJPEG=OFF -DAIBOX_CORE_TESTS=OFF || continue
          env "${ASAN_ENV[@]}" timeout $((FUZZ_S + 120)) $N build-asan-stb/aibox-core-fuzz "$FUZZ_S" 11 > "$OUT/fuzz-asan-stb.log" 2>&1
          echo "== random fuzz (asan, stb JPEG) rc=$?: $(tail -1 "$OUT/fuzz-asan-stb.log")"
          grep -m5 -E "Sanitizer|runtime error|DEADLY" "$OUT/fuzz-asan-stb.log"
          [ -n "${KEEP:-}" ] || rm -rf build-asan-stb ;;
    tsan) build build-tsan -DCMAKE_BUILD_TYPE=Debug -DAIBOX_CORE_SANITIZE=tsan || continue
          loop_tests build-tsan/aibox-core-tests tsan "${TSAN_ENV[@]}"
          replay build-tsan tsan "${TSAN_ENV[@]}"
          [ -n "${KEEP:-}" ] || rm -rf build-tsan ;;
    valgrind)
      $N valgrind --tool=memcheck --leak-check=full --show-leak-kinds=definite,indirect --errors-for-leak-kinds=definite,indirect \
        --error-exitcode=99 --trace-children=no --child-silent-after-fork=yes \
        build-rel/aibox-core-tests > "$OUT/valgrind-tests.log" 2>&1
      echo "== valgrind tests rc=$?: $(grep -E 'ERROR SUMMARY|definitely lost|indirectly lost|test cases' "$OUT/valgrind-tests.log" | tr -s ' ' | tr '\n' '|')"
      sc="$OUT/replay-release/synth"
      $N valgrind --tool=memcheck --leak-check=full --show-leak-kinds=definite,indirect --errors-for-leak-kinds=definite,indirect \
        --error-exitcode=99 build-rel/aibox-core-replay --config "$sc/config.json" --input "$sc/engine.jsonl" --spool "$(mktemp -d)" \
        > /dev/null 2> "$OUT/valgrind-replay.log"
      echo "== valgrind replay rc=$?: $(grep -E 'ERROR SUMMARY|definitely lost|indirectly lost' "$OUT/valgrind-replay.log" | tr -s ' ' | tr '\n' '|')"
      sc="$OUT/replay-release/c2"  # C2 rules
      $N valgrind --tool=memcheck --leak-check=full --show-leak-kinds=definite,indirect --errors-for-leak-kinds=definite,indirect \
        --error-exitcode=99 build-rel/aibox-core-replay --config "$sc/config.json" --input "$sc/engine.jsonl" --spool "$(mktemp -d)" \
        > /dev/null 2> "$OUT/valgrind-replay-c2.log"
      echo "== valgrind replay c2 rc=$?: $(grep -E 'ERROR SUMMARY|definitely lost|indirectly lost' "$OUT/valgrind-replay-c2.log" | tr -s ' ' | tr '\n' '|')" ;;
    soak)
      python3 tools/gen_scenario.py "$OUT/soak" --seconds "$SOAK_S" --per-step 3 | tail -1
      /usr/bin/time -v build-rel/aibox-core-replay --config "$OUT/soak/config.json" --input "$OUT/soak/engine.jsonl" \
        --spool "$(mktemp -d)" --mem-out "$OUT/soak/mem.jsonl" --mem-every 10 > "$OUT/soak/cpp.jsonl" 2> "$OUT/soak/time.log"
      echo "== soak rc=$?: $(grep -E 'Maximum resident|Elapsed|User time' "$OUT/soak/time.log" | tr -s ' ' | tr '\n' '|')"
      python3 - "$OUT/soak/mem.jsonl" <<'EOF'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
n = len(rows)
def q(i): return rows[min(n - 1, max(0, i))]
print(f"   {n} samples over {rows[-1]['t_s'] - rows[0]['t_s']:.0f} s simulated")
for k in ("rss_kb", "tracks", "vote_entries", "decided", "fired_as", "history_frames", "history_boxes", "first_seen"):
    v = [r[k] for r in rows]
    print(f"   {k:15s} first {v[0]:>8} | 10% {q(n // 10)[k]:>8} | 50% {q(n // 2)[k]:>8} | 90% {q(9 * n // 10)[k]:>8} | last {v[-1]:>8} | max {max(v):>8}")
half = [r["rss_kb"] for r in rows[n // 4:]]
print(f"   rss growth over the last 3/4 of the run: {max(half) - half[0]} kB")
EOF
      ;;
    soak-c2)  # C2 rules (zone / counting / people / vehicles / plates), 3x the track churn; all rules' state sizes
      python3 tools/gen_scenario_c2.py "$OUT/soak-c2" --seconds "$SOAK_S" --scale 3 --seed 5 | tail -1
      start=$(date +%s)
      build-rel/aibox-core-replay --config "$OUT/soak-c2/config.json" --input "$OUT/soak-c2/engine.jsonl" \
        --spool "$(mktemp -d)" --quiet 1 --rss-every 20000 > /dev/null 2> "$OUT/soak-c2/rss.log"
      echo "== soak-c2 rc=$? in $(( $(date +%s) - start )) s"
      grep '"rss_kb"' "$OUT/soak-c2/rss.log" > "$OUT/soak-c2-rss.log"
      python3 - "$OUT/soak-c2-rss.log" <<'EOF'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
n = len(rows)
print(f"   {n} samples over {rows[-1]['sim_s'] - rows[0]['sim_s']:.0f} s simulated, {rows[-1]['lines']} lines")
for k in ("rss_kb", "track_state"):
    v = [r[k] for r in rows]
    print(f"   {k:12s} first {v[0]:>8} | 25% {v[n // 4]:>8} | 50% {v[n // 2]:>8} | 75% {v[3 * n // 4]:>8} | last {v[-1]:>8} | max {max(v):>8}")
q = [r["rss_kb"] for r in rows[n // 4:]]
print(f"   rss growth over the last 3/4 of the run: {max(q) - q[0]} kB")
EOF
      rm -f "$OUT/soak-c2/engine.jsonl" ;;
    tidy)
      files=$(ls src/*.cpp src/rules/*.cpp)
      $N clang-tidy -p build-rel --quiet --checks='-*,bugprone-*,cppcoreguidelines-owning-memory,clang-analyzer-*,-bugprone-easily-swappable-parameters,-bugprone-narrowing-conversions' \
        --header-filter="$CORE/src/.*" $files > "$OUT/tidy.log" 2>&1
      echo "== clang-tidy: $(grep -cE 'warning:|error:' "$OUT/tidy.log") findings"
      grep -E "warning:|error:" "$OUT/tidy.log" | sed 's|.*/core/||' | sort | uniq -c | sort -rn | head -40 ;;
    libfuzzer)
      CC=clang CXX=clang++ build build-fuzz -DCMAKE_BUILD_TYPE=Debug -DAIBOX_CORE_SANITIZE=asan -DAIBOX_CORE_LIBFUZZER=ON -DAIBOX_CORE_TESTS=OFF -DAIBOX_CORE_STRICT=OFF || continue
      mkdir -p "$OUT/corpus"
      [ -f "$OUT/replay-release/synth/engine.jsonl" ] && head -400 "$OUT/replay-release/synth/engine.jsonl" | split -l 1 - "$OUT/corpus/l"
      env "${ASAN_ENV[@]}" timeout $((FUZZ_S + 120)) $N build-fuzz/aibox-core-libfuzzer -max_total_time="$FUZZ_S" -max_len=8192 \
        -print_final_stats=1 "$OUT/corpus" > "$OUT/libfuzzer.log" 2>&1
      echo "== libFuzzer rc=$?: $(grep -E 'stat::number_of_executed_units|stat::peak_rss_mb|cov:' "$OUT/libfuzzer.log" | tail -3 | tr '\n' '|')"
      grep -m5 -E "Sanitizer|runtime error|DEADLY|crash-" "$OUT/libfuzzer.log"
      [ -n "${KEEP:-}" ] || rm -rf build-fuzz ;;
    *) echo "unknown stage $st" ;;
  esac
done
echo "######## done"
