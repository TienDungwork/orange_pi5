#!/bin/bash
# A/B on one stream: camera "det" = plate_det 512 -> po_d, camera "kpt" = plate_kpt 320 -> po_k (same engine, same time)
# Plates only (vehicle_det -> pd/pk -> po_d/po_k); compare the "plate" attrs per camera (det vs kpt) afterwards.
# usage: MODELS=dir ENGINE=build/aibox-engine EXTRA="--no-plate-kpt-roi" plate_kpt_ab.sh <seconds> <out prefix> [url]
# MODELS holds yolo11s_veh2c_320x320_b1_int8.rknn, plate_512_b1_int8.rknn, kpt_plate_320_b1_int8.rknn, digit_256_b1_int8.rknn
T=${1:-90}; OUT=${2:-ab}; URL=${3:-rtsp://192.168.1.198:28537/ve7}
M=${MODELS:-$HOME/tuyen/aibox-kpt/models}; ENGINE=${ENGINE:-$HOME/tuyen/aibox-kpt/build/aibox-engine}; SNAP=${SNAP:-/tmp/aibox-kpt-snap}
mkdir -p $SNAP   # never the live engine's /dev/shm/aibox
{
echo '{"cmd":"model","id":"vehicle_det","type":"yolo_det","stage":"frame","files":{"1":"'$M'/yolo11s_veh2c_320x320_b1_int8.rknn"},"input":{"width":320,"height":320,"layout":"NHWC"},"output":{"format":"yolo11_dfl_int8"},"classes":["car","motorbike"]}'
echo '{"cmd":"model","id":"pd","type":"plate_det","stage":"crop","crop_of":["car","motorbike"],"files":{"1":"'$M'/plate_512_b1_int8.rknn"},"input":{"width":512,"height":512,"layout":"NHWC"},"output":{"format":"yolo11_dfl_p34"},"classes":["plate"]}'
echo '{"cmd":"model","id":"pk","type":"plate_kpt","stage":"crop","crop_of":["car","motorbike"],"files":{"1":"'$M'/kpt_plate_320_b1_int8.rknn"},"input":{"width":320,"height":320,"layout":"NHWC"},"output":{"format":"yolo11_pose_kpt4"},"classes":["plate"]}'
echo '{"cmd":"model","id":"po_d","type":"plate_ocr","stage":"crop","after":"pd","files":{"1":"'$M'/digit_256_b1_int8.rknn"},"input":{"width":256,"height":256,"layout":"NHWC"},"output":{"format":"yolo11_dfl_p34"}}'
echo '{"cmd":"model","id":"po_k","type":"plate_ocr","stage":"crop","after":"pk","files":{"1":"'$M'/digit_256_b1_int8.rknn"},"input":{"width":256,"height":256,"layout":"NHWC"},"output":{"format":"yolo11_dfl_p34"}}'
echo '{"cmd":"camera","id":"det","url":"'$URL'","fps":20,"models":["vehicle_det"],"crop_models":["pd","po_d"],"conf":0.25}'
echo '{"cmd":"camera","id":"kpt","url":"'$URL'","fps":20,"models":["vehicle_det"],"crop_models":["pk","po_k"],"conf":0.25}'
sleep $T
echo '{"cmd":"quit"}'
} | MALLOC_MMAP_THRESHOLD_=131072 MALLOC_ARENA_MAX=2 timeout $((T+30)) $ENGINE --snap-dir $SNAP --osd-cams none --stat-interval 10 $EXTRA > $OUT.jsonl 2> $OUT.log
echo exit $?
grep -c '"kind":"plate"' $OUT.jsonl
