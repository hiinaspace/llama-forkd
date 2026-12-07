#!/usr/bin/env bash
# Build forkd against an existing llama.cpp checkout with libllama.so built.
# Usage: LLAMA_CPP_DIR=/path/to/llama.cpp ./cpp/build.sh
set -euo pipefail

LLAMA_CPP_DIR="${LLAMA_CPP_DIR:?Set LLAMA_CPP_DIR to your llama.cpp checkout}"
LLAMA_LIB_DIR="${LLAMA_LIB_DIR:-$LLAMA_CPP_DIR/build/bin}"
EXTRA_RPATH_LINK="${EXTRA_RPATH_LINK:-}"

RPATH_FLAGS=(-Wl,-rpath,"$LLAMA_LIB_DIR")
if [[ -n "$EXTRA_RPATH_LINK" ]]; then
  RPATH_FLAGS+=(-Wl,-rpath-link,"$EXTRA_RPATH_LINK")
fi

g++ -O2 -std=c++17 \
  -I "$LLAMA_CPP_DIR/include" \
  -I "$LLAMA_CPP_DIR/ggml/include" \
  -I "$LLAMA_CPP_DIR/vendor" \
  cpp/forkd.cpp \
  -L "$LLAMA_LIB_DIR" \
  "${RPATH_FLAGS[@]}" \
  -lllama -lggml -lggml-base \
  -o cpp/forkd

echo "Built cpp/forkd"
