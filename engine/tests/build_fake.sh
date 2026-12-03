#!/usr/bin/env bash
# Fake-NPU build without CMake (x86 / WSL): tests/build_fake.sh [out_dir] [--stb]  -> aibox-engine, face_test, dfl_test, rate_test, lazybuf_test, plate_gate_test, attr_gate_test, track_stage_test, track_replay, nv12_test
#   --stb  use the vendored stb_image_write instead of libjpeg
# With CMake: cmake -S engine -B engine/build-fake -DAIBOX_FAKE_NPU=ON && cmake --build engine/build-fake
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
out="${1:-$here/build-fake}"
mkdir -p "$out"
jpeg=(-DAIBOX_HAVE_LIBJPEG -ljpeg)
[[ "${2:-}" == "--stb" ]] && jpeg=()
g++ -std=c++17 -O2 -Wall -Wextra -pthread -DAIBOX_FAKE_NPU \
  -I"$here/src" -I"$here/third_party" \
  "$here"/src/main.cpp "$here"/src/camera.cpp "$here"/src/npu.cpp "$here"/src/scheduler.cpp \
  "$here"/src/crop.cpp "$here"/src/cpu_model.cpp "$here"/src/image.cpp "$here"/src/snapshot.cpp "$here"/src/vdec.cpp "$here"/src/mvx.cpp "$here"/src/osd.cpp "$here"/src/models/model.cpp \
  "$here"/src/models/yolo_det.cpp "$here"/src/models/face.cpp "$here"/src/models/plate.cpp "$here"/src/models/stub.cpp \
  "${jpeg[@]}" -o "$out/aibox-engine"
echo "built $out/aibox-engine"
g++ -std=c++17 -O2 -Wall -Wextra -pthread -DAIBOX_FAKE_NPU -I"$here/src" -I"$here/third_party" \
  "$here"/tests/face_test.cpp "$here"/src/image.cpp "$here"/src/npu.cpp "$here"/src/models/face.cpp \
  "${jpeg[@]}" -o "$out/face_test"
echo "built $out/face_test (run it: face/alignment unit checks)"
g++ -std=c++17 -O2 -Wall -Wextra -pthread -DAIBOX_FAKE_NPU -I"$here/src" -I"$here/third_party"   "$here"/tests/dfl_test.cpp "$here"/src/models/yolo_det.cpp "$here"/src/models/face.cpp "$here"/src/models/plate.cpp "$here"/src/models/model.cpp "$here"/src/npu.cpp   "$here"/src/image.cpp -o "$out/dfl_test"
echo "built $out/dfl_test (run it: yolo11_dfl_int8 decoder checks)"
g++ -std=c++17 -O2 -Wall -Wextra -I"$here/src" "$here"/tests/rate_test.cpp -o "$out/rate_test"
echo "built $out/rate_test (run it: per-model frame gate checks)"
g++ -std=c++17 -O2 -Wall -Wextra -pthread -I"$here/src" "$here"/tests/lazybuf_test.cpp -o "$out/lazybuf_test"
echo "built $out/lazybuf_test (run it: lazy detector buffers / frame-pool trim checks)"
g++ -std=c++17 -O2 -Wall -Wextra -I"$here/src" "$here"/tests/plate_gate_test.cpp -o "$out/plate_gate_test"
echo "built $out/plate_gate_test (run it: plate read policy checks)"
g++ -std=c++17 -O2 -Wall -Wextra -I"$here/src" "$here"/tests/attr_gate_test.cpp -o "$out/attr_gate_test"
echo "built $out/attr_gate_test (run it: vehicle attribute once-per-track policy checks)"
g++ -std=c++17 -O2 -Wall -Wextra -I"$here/src" -I"$here/third_party" "$here"/tests/track_stage_test.cpp -o "$out/track_stage_test"
echo "built $out/track_stage_test (run it: tracking stage checks)"
# -fno-schedule-insns*: gcc 13 on aarch64 (pi6) hits an internal compiler error in ocsort.hpp otherwise
g++ -std=c++17 -O2 -fno-schedule-insns -fno-schedule-insns2 -Wall -Wextra -I"$here/src" -I"$here/third_party" "$here"/tests/track_replay.cpp -o "$out/track_replay"
echo "built $out/track_replay (tracker replay of --dump-dets recordings)"
g++ -std=c++17 -O2 -Wall -Wextra -I"$here/src" "$here"/tests/nv12_test.cpp "$here"/src/image.cpp -o "$out/nv12_test"
echo "built $out/nv12_test (run it: NV12 -> RGB helpers; --vpu f.nv12 f.rgb W H vs the VPU's RGB)"
