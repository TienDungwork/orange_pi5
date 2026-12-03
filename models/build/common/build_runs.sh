#!/bin/bash
# Build CIX variants in parallel on the CUDA builder. Each variant runs in its own run_<name>/ dir
# (GBuilder writes graph.json into the cwd, needed later by cixprofiler), with model/ and datasets/ symlinked.
# Root inside the container so cixbuild can chmod its tools; outputs chowned back. No container networking.
cd "$(dirname "$0")"
IMG=tuyennt268/cix-builder:ubuntu22.04-x86_64-cix-cuda
U=$(id -u):$(id -g)
build() {
  local t0=$(date +%s) r=run_$1
  mkdir -p $r && ln -sfn ../model $r/model && ln -sfn ../datasets $r/datasets && cp cfg/$1.cfg $r/
  docker run --rm --network none --gpus all -v "$PWD:/workspace" -w /workspace/$r $IMG \
    bash -lc "cixbuild $1.cfg; chown -R $U /workspace" > build_$1.log 2>&1
  [ -f $r/$1.cix ] && mv $r/$1.cix . ; [ -f $r/graph.json ] && mv $r/graph.json graph_$1.json
  echo "$1 | $(( $(date +%s)-t0 ))s | $(grep -E "Total errors" build_$1.log | tail -1) | $(grep -oE "qinfos.*" build_$1.log | tail -1)"
}
for v in "$@"; do build $v & done
wait
ls -la *.cix
