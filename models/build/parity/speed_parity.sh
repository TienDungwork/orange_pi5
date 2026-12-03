#!/usr/bin/env bash
# pi5 (~/tuyen/rknn2): NPU cost of the parity models with the C rkbench (no Python overhead).
#   1-core latency p50 (1 thread, pinned) | throughput with 9 contexts (3 per core) | core-ms per item = 3000 / items/s
set -u
cd "$(dirname "$0")"
B=$HOME/tuyen/xaphuong/bench/load-20261123/rkbench
echo "model | 1-core ms p50 | items/s (9 ctx) | core-ms/item"
for f in out/parity/*.rknn out/yolo11s_veh2c_416x256_b1_int8.rknn release2/kpt_plate_320_b1_int8.rknn \
         out/car_attr_240_b1_fp16.rknn out/yolo11n_coco6dfl_640x384_b1_int8.rknn; do
  [ -s "$f" ] || continue
  a=$($B $f 1 6 pin 2>/dev/null | grep RESULT | sed -E 's/.*call ms p50 ([0-9.]+).*/\1/')
  b=$($B $f 9 8 pin 2>/dev/null | grep RESULT | sed -E 's/.*\| ([0-9.]+) items\/s.*/\1/')
  echo "$(basename $f) | $a | $b | $(python3 -c "print(round(3000/$b,2))" 2>/dev/null)"
done
