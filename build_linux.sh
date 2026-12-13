#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${WTIVO_BUILD_DIR:-${ROOT}/_build_linux}"
JOBS="${WTIVO_BUILD_JOBS:-$(nproc 2>/dev/null || echo 4)}"

echo "[WTiVo] Configuring multithreaded native CPU weld (Linux)..."
CMAKE_ARGS=(
  -S "${ROOT}/cpp"
  -B "${BUILD_DIR}"
  -DCMAKE_BUILD_TYPE=Release
)
if command -v ninja >/dev/null 2>&1; then
  CMAKE_ARGS+=(-G Ninja)
fi

cmake "${CMAKE_ARGS[@]}"
cmake --build "${BUILD_DIR}" --config Release -j "${JOBS}"

mkdir -p "${ROOT}/native"
if [[ -f "${BUILD_DIR}/libwtivo_fast_weld_mt.so" ]]; then
  cp -f "${BUILD_DIR}/libwtivo_fast_weld_mt.so" "${ROOT}/native/libwtivo_fast_weld_mt.so"
elif [[ -f "${BUILD_DIR}/wtivo_fast_weld_mt.so" ]]; then
  cp -f "${BUILD_DIR}/wtivo_fast_weld_mt.so" "${ROOT}/native/libwtivo_fast_weld_mt.so"
else
  echo "[WTiVo] ERROR: Built shared library not found in ${BUILD_DIR}" >&2
  exit 1
fi

echo
echo "[WTiVo] Native Linux library installed in:"
echo "${ROOT}/native/libwtivo_fast_weld_mt.so"
