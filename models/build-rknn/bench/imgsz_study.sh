#!/usr/bin/env bash
# pi5: vehicle_det / coco6 at 16:9 input sizes: convert INT8, NPU cost, accuracy vs the pi6-size FP32 reference.
set -u
cd "$(dirname "$0")"
PY="env PYTHONDONTWRITEBYTECODE=1 $HOME/hq-test/kptconv/rkconv/bin/python"
S=src; X=exp; mkdir -p calib out study
F=$S/build-yolo11n-coco6-dfl/frames; V=$S/build-vehicledet/frames
for s in 416x256 480x288 640x384; do W=${s%x*}; H=${s#*x}
  [ -s calib/veh$s.npy ] || $PY mkcalib.py calib/veh$s.npy $W $H 0 "$V/xe1/*.jpg:120" "$V/traffic/*.jpg:120" "$V/gate/*.jpg:100" "$V/vds/*.jpg:100" "$V/kcn/*.jpg:24"
done
for s in 448x256 512x288 640x384; do W=${s%x*}; H=${s#*x}
  [ -s calib/coco$s.npy ] || $PY mkcalib.py calib/coco$s.npy $W $H 0 "$F/ngon_*.jpg:60" "$F/ngon2_*.jpg:60" "$F/tiepquy_*.jpg:60" "$F/hcm_*.jpg:75" "$F/thanhxuan_*.jpg:75" "$F/mot1703_*.jpg:75" "$F/mot1708_*.jpg:75"
done
c() { o=$1; shift; [ -s out/$o ] && return; echo "== $o $(date +%T)"; nice -n 5 $PY convert.py --out out/$o "$@" > out/$o.log 2>&1 || { echo FAIL $o; tail -3 out/$o.log; }; }
for s in 416x256 480x288 640x384; do c yolo11s_veh2c_${s}_b1_int8.rknn --onnx $X/veh/model/veh2c_${s}_b1.onnx --calib calib/veh$s.npy --calib-kind u8 --n 464; done
for s in 448x256 512x288 640x384; do c yolo11n_coco6dfl_${s}_b1_int8.rknn --onnx $X/coco/model/yolo11n_coco6dfl_${s}_b1.onnx --calib calib/coco$s.npy --calib-kind u8 --n 453; done
B=$HOME/tuyen/xaphuong/bench/load-20261123/rkbench
echo "### NPU cost (b1): 1-core latency ms | 6 contexts items/s | core-ms/item"
for f in out/yolo11s_veh2c_320x320_b1_int8.rknn out/yolo11s_veh2c_416x256_b1_int8.rknn out/yolo11s_veh2c_480x288_b1_int8.rknn out/yolo11s_veh2c_640x384_b1_int8.rknn \
         out/yolo11n_coco6dfl_448x256_b1_int8.rknn out/yolo11n_coco6dfl_512x288_b1_int8.rknn out/yolo11n_coco6dfl_640x384_b1_int8.rknn; do
  a=$($B $f 1 6 pin 2>/dev/null | grep RESULT | sed -E 's/.*call ms p50 ([0-9.]+).*/\1/')
  b=$($B $f 6 8 pin 2>/dev/null | grep RESULT | sed -E 's/.*\| ([0-9.]+) items\/s.*/\1/')
  echo "$(basename $f) | $a | $b | $(python3 -c "print(round(2700/$b,2))")"
done
echo "### vehicle accuracy vs FP32 640x384 (pi6 size), 124 held-out frames"
VE="$S/build-vehicledet/eval/*/*.jpg"
[ -s study/veh_ref.npz ] || $PY deteval.py ref $X/veh/model/veh2c_640x384_b1.onnx 640 384 "$VE" study/veh_ref.npz
for s in 320x320 416x256 480x288 640x384; do W=${s%x*}; H=${s#*x}
  $PY deteval.py run $X/veh/model/veh2c_${s}_b1.onnx $W $H study/veh_ref.npz
  python3 deteval.py run out/yolo11s_veh2c_${s}_b1_int8.rknn $W $H study/veh_ref.npz 2>/dev/null | grep recall
done
echo "### person accuracy vs FP32 coco6 640x384 (pi6), person class, 210 frames"
PE="$F/*[05].jpg"
[ -s study/ppl_ref.npz ] || $PY deteval.py ref $X/coco/model/yolo11n_coco6dfl_640x384_b1.onnx 640 384 "$PE" study/ppl_ref.npz 0
for s in 448x256 512x288 640x384; do W=${s%x*}; H=${s#*x}
  $PY deteval.py run $X/coco/model/yolo11n_coco6dfl_${s}_b1.onnx $W $H study/ppl_ref.npz 0
  python3 deteval.py run out/yolo11n_coco6dfl_${s}_b1_int8.rknn $W $H study/ppl_ref.npz 0 2>/dev/null | grep recall
done
echo "STUDY DONE $(date +%T)"
