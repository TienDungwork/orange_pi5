#!/usr/bin/env bash
# Inside the dev container (cwd = core/): start a throwaway mosquitto on a spare port in the container's own network
# namespace (never the box's broker), then run the test binary N times.
#   bash tools/c2_test.sh BUILD_DIR [N] [extra doctest args]
set -uo pipefail
BUILD=${1:-build}
N=${2:-1}
shift 2 || true
PORT=${AIBOX_TEST_MQTT_PORT:-18830}
printf 'listener %s 127.0.0.1\nallow_anonymous true\npersistence false\n' "$PORT" > /tmp/c2-mosq.conf
mosquitto -c /tmp/c2-mosq.conf -d
sleep 0.5
export AIBOX_TEST_MQTT_PORT=$PORT
fail=0
for i in $(seq 1 "$N"); do
  if ! "$BUILD/aibox-core-tests" "$@" > /tmp/c2-test-$i.log 2>&1; then
    fail=$((fail + 1))
    echo "run $i FAILED"; grep -E "ERROR|SUMMARY|runtime error|WARNING: ThreadSanitizer|LeakSanitizer" -A6 /tmp/c2-test-$i.log | head -60
  fi
done
tail -3 /tmp/c2-test-1.log
echo "runs: $N failed: $fail"
pkill mosquitto || true
exit $((fail > 0))
