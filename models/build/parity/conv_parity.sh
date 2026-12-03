#!/usr/bin/env bash
# pi5 (~/tuyen/rknn2): convert the server_aioc graphs (export_parity.py -> src/parity/*.onnx) to RKNN and time them.
# Toolkit: the existing rknn-toolkit2 2.3.2 venv on the box, used read-only (no .pyc written).
# Calibration stacks: vehicle = the box's vehicle frames (as veh2c); crops = gen_crops.py output copied to calib/parity/.
set -u
cd "$(dirname "$0")"
PY="env PYTHONDONTWRITEBYTECODE=1 $HOME/hq-test/kptconv/rkconv/bin/python"
S=src/parity; V=src/build-vehicledet/frames; P=calib/parity; mkdir -p calib out/parity
VSRC=("$V/xe1/*.jpg:120" "$V/traffic/*.jpg:120" "$V/gate/*.jpg:100" "$V/vds/*.jpg:100" "$V/kcn/*.jpg:24")
[ -s calib/veh640x640.npy ] || $PY mkcalib.py calib/veh640x640.npy 640 640 0 "${VSRC[@]}"
c() { o=$1; shift; [ -s out/parity/$o ] && { echo "have $o"; return; }; echo "== $o $(date +%T)"
      nice -n 5 $PY convert.py --out out/parity/$o "$@" > out/parity/$o.log 2>&1 && echo "ok $o" || { echo "FAIL $o"; tail -5 out/parity/$o.log; }; }
for s in 416x256 640x384 640x640; do c veh4c_${s}_b1_int8.rknn --onnx $S/veh4c_${s}_b1.onnx --calib calib/veh$s.npy --calib-kind u8 --n 464; done
# crop models: only once their calibration stacks exist (gen_crops.py + mkcalib.py)
# digits: calibrated on 400 sharp plates only (gen_crops set1 plates whose FP32 text is a Vietnamese layout): 38/52
# hand-read plates exact vs 37/52 with all plates (incl. blurred ones) in the stack, FP16 37/52 (2.4x the cost)
[ -s $P/digit320_sharp.npy ] && c digit_yl11s_320_b1_int8.rknn --onnx $S/digit_yl11s_320_b1.onnx --calib $P/digit320_sharp.npy --calib-kind u8 --n 400
[ -s $P/helmet320.npy ] && c helmet_y26n_320_b1_int8.rknn --onnx $S/helmet_y26n_320_b1.onnx --calib $P/helmet320.npy --calib-kind u8 --n 400
[ -s $P/helmet320.npy ] && c helmet_y11n_320_b1_int8.rknn --onnx $S/helmet_y11n_320_b1.onnx --calib $P/helmet320.npy --calib-kind u8 --n 400
[ -s $P/bike240.npy ]   && c bike_b0_240_b1_int8.rknn --onnx $S/bike_b0_240_b1.onnx --calib $P/bike240.npy --calib-kind u8 --n 300
[ -s $P/car240.npy ]    && c attr_b0_240_b1_int8.rknn --onnx $S/attr_b0_240_b1.onnx --calib $P/car240.npy --calib-kind u8 --n 300
c bike_b0_240_b1_fp16.rknn --onnx $S/bike_b0_240_b1.onnx --quant fp16
c attr_b0_240_b1_fp16.rknn --onnx $S/attr_b0_240_b1.onnx --quant fp16
echo "CONV DONE $(date +%T)"
