#!/usr/bin/env bash
# AOT Dual-QPC + MXFP6/MXINT8 — tối ưu thật, không cắt NSP giả tạo
set -euo pipefail
export VIRTUAL_ENV=/home/atin-ct1/ntiendung/qualcomm/VLM/vllm-qaic-aot
export PATH="$VIRTUAL_ENV/bin:$PATH"
export PYTHONPATH=/home/atin-ct1/ntiendung/qualcomm/VLM/QWEN3B/.dnsfix
export HF_HOME=/home/atin-ct1/ntiendung/qualcomm/VLM/hf-cache
export QEFF_HOME=/home/atin-ct1/ntiendung/qualcomm/VLM/qeff-cache
export VLLM_CONFIG_ROOT=/home/atin-ct1/ntiendung/qualcomm/VLM/vllm-config
export LD_LIBRARY_PATH=/opt/qti-aic/dev/lib/x86_64:${LD_LIBRARY_PATH:-}
export QAIC_VISIBLE_DEVICES=0
export VLLM_TARGET_DEVICE=qaic
export VLLM_QAIC_MAX_CPU_THREADS=8
export OMP_NUM_THREADS=8
mkdir -p "$VLLM_CONFIG_ROOT" "$QEFF_HOME"
cd /home/atin-ct1/ntiendung/qualcomm/VLM
exec python qaic_aot_server.py \
  --host 0.0.0.0 \
  --port 8001 \
  --model Qwen/Qwen2.5-VL-3B-Instruct \
  --max-model-len 2048 \
  --seq-len 128
