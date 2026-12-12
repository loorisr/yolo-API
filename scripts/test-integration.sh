#!/usr/bin/env bash
# Run the real-model integration test locally.
#
# Uses ORT_LIB_PATH when set; otherwise downloads the same glibc ONNX Runtime
# wheel as CI into a temporary directory. MODEL_PATH defaults to the bundled
# n model.
set -euo pipefail
cd "$(dirname "$0")/.."

ORT_VERSION=${ORT_VERSION:-1.31.1}
MODEL_PATH=${MODEL_PATH:-models/yolo26n.onnx}
export MODEL_PATH

if [[ -z "${ORT_LIB_PATH:-}" ]]; then
  tmp=$(mktemp -d)
  trap 'rm -rf "$tmp"' EXIT
  arch=$(uname -m)
  case "$arch" in
    x86_64) pip_arch=x86_64 ;;
    aarch64 | arm64) pip_arch=aarch64 ;;
    *) echo "unsupported architecture: $arch" >&2; exit 1 ;;
  esac
  python3 -m pip download --quiet --no-deps --only-binary=:all: \
    --platform "manylinux_2_28_${pip_arch}" --python-version 3.12 \
    -d "$tmp" "onnxruntime==${ORT_VERSION}"
  unzip -q -j "$tmp"/onnxruntime-*.whl 'onnxruntime/capi/libonnxruntime.so*' -d "$tmp/lib"
  ORT_LIB_PATH=$(find "$tmp/lib" -name 'libonnxruntime.so*' | head -1)
  export ORT_LIB_PATH
fi

go test -count=1 -run TestORTDetectBus -v ./internal/detector/
