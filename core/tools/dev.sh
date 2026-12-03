#!/usr/bin/env bash
# Build / test aibox-core in the dev container (Debian 12 + deps, see Dockerfile.dev). Run from anywhere:
#   core/tools/dev.sh image            build the aibox-core-dev image
#   core/tools/dev.sh build [args]     cmake configure + build (extra cmake args, e.g. -DAIBOX_CORE_TURBOJPEG=OFF)
#   core/tools/dev.sh test             build + ctest
#   core/tools/dev.sh replay           build + run the replay comparison (tools/run_replay.sh)
#   core/tools/dev.sh sh CMD...        run a command in the container (cwd = core/)
set -euo pipefail
CORE="$(cd "$(dirname "$0")/.." && pwd)"
REPO="$(cd "$CORE/.." && pwd)"
IMAGE=aibox-core-dev
BUILD=${AIBOX_CORE_BUILD:-build}
run() { docker run --rm -v "$REPO:/src" -w /src/core -e AIBOX_CORE_BUILD="$BUILD" "$IMAGE" bash -c "$*"; }
cmd=${1:-test}
shift || true
case "$cmd" in
  image) docker build -t "$IMAGE" -f "$CORE/Dockerfile.dev" "$CORE" ;;
  build) run "cmake -S . -B $BUILD $* >/dev/null && cmake --build $BUILD -j\$(nproc) 2>&1 | grep -E 'error|warning|Error' | head -80; test \${PIPESTATUS[0]} -eq 0" ;;
  test) run "cmake -S . -B $BUILD $* >/dev/null && cmake --build $BUILD -j\$(nproc) 2>&1 | grep -E 'error|warning|Error' | head -80; test \${PIPESTATUS[0]} -eq 0 && ctest --test-dir $BUILD --output-on-failure" ;;
  replay) run "cmake -S . -B $BUILD >/dev/null && cmake --build $BUILD -j\$(nproc) --target aibox-core-replay >/dev/null && bash tools/run_replay.sh $BUILD" ;;
  sh) run "$*" ;;
  *) echo "unknown command $cmd" >&2; exit 2 ;;
esac
