#!/usr/bin/env bash
# pi5: build the new RKNN models of the pi6 merge (vehicle_det veh2c 320, head_det 320, face_det p26, car_attr).
# Toolkit: the existing rknn-toolkit2 2.3.2 venv on this box, used read-only (no .pyc written).
set -u
cd "$(dirname "$0")"
PY="env PYTHONDONTWRITEBYTECODE=1 $HOME/hq-test/kptconv/rkconv/bin/python"
S=src; mkdir -p calib out
F=$S/build-yolo11n-coco6-dfl/frames; V=$S/build-vehicledet/frames
[ -s calib/veh320.npy ] || $PY mkcalib.py calib/veh320.npy 320 320 0 "$V/xe1/*.jpg:120" "$V/traffic/*.jpg:120" "$V/gate/*.jpg:100" "$V/vds/*.jpg:100" "$V/kcn/*.jpg:24"
[ -s calib/head320.npy ] || $PY mkcalib.py calib/head320.npy 320 320 0 "$F/ngon_*.jpg:60" "$F/ngon2_*.jpg:60" "$F/tiepquy_*.jpg:60" "$F/hcm_*.jpg:75" "$F/thanhxuan_*.jpg:75" "$F/mot1703_*.jpg:75" "$F/mot1708_*.jpg:75"
[ -s calib/face320.npy ] || $PY mkcalib.py calib/face320.npy 320 320 0 "$HOME/hq-test/kptconv/calib/*.jpg:400"
[ -s calib/car240.npy ] || $PY mkcalib.py calib/car240.npy 240 240 -1 "$S/build-alpr/samples/car_attr_calib_240/*.jpg:100"
c() { o=$1; shift; [ -s out/$o ] && { echo "have $o"; return; }; echo "== $o $(date +%T)"
      nice -n 5 $PY convert.py --out out/$o "$@" > out/$o.log 2>&1 && echo "ok $o" || { echo "FAIL $o"; tail -5 out/$o.log; }; }
c yolo11s_veh2c_320x320_b1_int8.rknn --onnx $S/build-vehicledet/model/veh2c_320x320_b1.onnx --calib calib/veh320.npy --calib-kind u8 --n 464
c yolo11n_headdfl_320x320_b1_int8.rknn --onnx $S/build-headdet/model/headdfl_320x320_b2.onnx --batch 1 --calib calib/head320.npy --calib-kind u8 --n 453
c p26_320_b1_int8.rknn --onnx $S/facepose/build/model/pose26raw_320_b1.onnx --calib calib/face320.npy --calib-kind u8 --n 400
c car_attr_240_b1_fp16.rknn --onnx $S/build-alpr/model/car_attr_240_b1.onnx --quant fp16
c car_attr_240_b1_int8.rknn --onnx $S/build-alpr/model/car_attr_240_b1.onnx --calib calib/car240.npy --calib-kind u8 --n 100
ls -la out/*.rknn
echo "MODELS DONE $(date +%T)"
