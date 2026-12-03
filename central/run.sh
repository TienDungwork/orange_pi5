#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ENV_FILE="${AIBOX_CENTRAL_ENV:-$ROOT/central/central.env}"
# shellcheck disable=SC1090
set -a; source "$ENV_FILE"; set +a
export AIBOX_MODE=central
export AIBOX_CENTRAL_ENV="$ENV_FILE"
export AIBOX_MODELS_DIR="${AIBOX_MODELS_DIR:-$ROOT/models}"
export VMS_BASE_CONFIG="${VMS_BASE_CONFIG:-$ROOT/central/base.json}"

ENGINE_BIN="${AIBOX_ENGINE_BIN:-$ROOT/engine/build/aibox-engine}"
CORE_BIN="${AIBOX_CORE_BIN:-$ROOT/core/build/aibox-core}"

if [[ ! -x "$CORE_BIN" ]]; then
  echo "missing $CORE_BIN — build core first" >&2
  exit 1
fi
if [[ ! -x "$ENGINE_BIN" && -z "${AIBOX_FAKE_ENGINE:-}" ]]; then
  echo "missing $ENGINE_BIN — build engine, or set AIBOX_FAKE_ENGINE=1" >&2
  exit 1
fi

mkdir -p "${AIBOX_SPOOL_DIR:-$ROOT/var/spool}" "${AIBOX_SNAP_DIR:-$ROOT/var/snap}"

args=(--env-file "$ENV_FILE" --models-dir "$AIBOX_MODELS_DIR" --spool-dir "${AIBOX_SPOOL_DIR:-$ROOT/var/spool}" --snap-dir "${AIBOX_SNAP_DIR:-$ROOT/var/snap}")
if [[ -n "${AIBOX_FAKE_ENGINE:-}" ]]; then
  args+=(--fake-engine "$ROOT/runner/tools/fake_engine.py")
else
  args+=(--engine-cmd "$ENGINE_BIN")
fi
# Extra CLI args after run.sh, e.g. ./central/run.sh --cameras 1,2
args+=("$@")

echo "central: mqtt=${VMS_MQTT_HOST:-?}:${VMS_MQTT_PORT:-?} zones=${VMS_ZONE_IDS:-} rtsp_host=${VMS_RTSP_HOST:-?} dry_run=${VMS_DRY_RUN:-0} models=$AIBOX_MODELS_DIR"
exec "$CORE_BIN" "${args[@]}"
