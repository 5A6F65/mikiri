#!/usr/bin/env bash
# Builds mikiri.wasm + mikiri.mjs (WASM SIMD128) via Emscripten (emcc / emcmake).
# Default: single-threaded (works everywhere including Chrome extensions without COOP/COEP).
# Optional: pass --pthreads to enable SharedArrayBuffer thread pool for web apps.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MIKIRI_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
OUT_DIR="${SCRIPT_DIR}/dist"

USE_PTHREADS=0
if [[ "${1:-}" == "--pthreads" ]]; then
  USE_PTHREADS=1
fi

if ! command -v emcc >/dev/null 2>&1; then
  echo "error: Emscripten (emcc) not found in PATH. Install emsdk and source emsdk_env.sh first." >&2
  exit 1
fi

mkdir -p "${OUT_DIR}"

EXPORTED_FUNCTIONS='[
  "_malloc","_free",
  "_mikiri_wasm_abi_version",
  "_mikiri_last_error",
  "_mikiri_model_load_bytes","_mikiri_model_destroy","_mikiri_model_info","_mikiri_model_ring_info",
  "_mikiri_ring_create","_mikiri_ring_wrap_external","_mikiri_ring_clone","_mikiri_ring_reset",
  "_mikiri_ring_position","_mikiri_ring_valid_length","_mikiri_ring_storage_bytes","_mikiri_ring_destroy",
  "_mikiri_workspace_create","_mikiri_workspace_destroy",
  "_mikiri_advance_v2","_mikiri_probe_v2",
  "_mikiri_session_create_v2","_mikiri_session_destroy","_mikiri_session_reset_hand",
  "_mikiri_session_cache_bytes","_mikiri_session_export_cache","_mikiri_session_import_cache",
  "_mikiri_session_feed_json","_mikiri_session_probe_json",
  "_mikiri_session_apply_and_project","_mikiri_session_consume_pending_riichi_json",
  "_mikiri_session_project_probe","_mikiri_session_format_external_result_json",
  "_mikiri_riichi_private_distances"
]'
EXPORTED_FUNCTIONS_COMPACT="$(echo "${EXPORTED_FUNCTIONS}" | tr -d '[:space:]')"

EXTRA_FLAGS=()
OUT_NAME="mikiri.mjs"
if [[ "${USE_PTHREADS}" -eq 1 ]]; then
  EXTRA_FLAGS+=(-pthread -sPTHREAD_POOL_SIZE=navigator.hardwareConcurrency)
  OUT_NAME="mikiri_mt.mjs"
fi

emcc -std=c++17 -O3 -msimd128 -fexceptions -fno-rtti \
  -I"${MIKIRI_ROOT}/src" \
  "${MIKIRI_ROOT}/src/mikiri/core/model.cpp" \
  "${MIKIRI_ROOT}/src/mikiri/core/sha256.cpp" \
  "${MIKIRI_ROOT}/src/mikiri/core/gemm.cpp" \
  "${MIKIRI_ROOT}/src/mikiri/core/runtime.cpp" \
  "${MIKIRI_ROOT}/src/mikiri/core/c_api.cpp" \
  "${MIKIRI_ROOT}/src/mikiri/riichi/dp_distance.cpp" \
  "${MIKIRI_ROOT}/src/mikiri/riichi/projection.cpp" \
  "${MIKIRI_ROOT}/src/mikiri/riichi/bots.cpp" \
  "${MIKIRI_ROOT}/src/mikiri/riichi/mjai_session.cpp" \
  "${MIKIRI_ROOT}/src/mikiri/riichi/session_cache.cpp" \
  "${MIKIRI_ROOT}/src/mikiri/riichi/session_c_api.cpp" \
  "${SCRIPT_DIR}/src/wasm_exports.cpp" \
  -sFORCE_FILESYSTEM=1 --pre-js "${SCRIPT_DIR}/src/config.js" \
  -sMODULARIZE=1 \
  -sEXPORT_ES6=1 \
  -sALLOW_MEMORY_GROWTH=1 \
  -sINITIAL_MEMORY=67108864 \
  -sMAXIMUM_MEMORY=1073741824 \
  -sEXPORTED_FUNCTIONS="${EXPORTED_FUNCTIONS_COMPACT}" \
  -sEXPORTED_RUNTIME_METHODS='["UTF8ToString","stringToUTF8","lengthBytesUTF8","HEAP8","HEAP16","HEAP32","HEAPU8","HEAPU16","HEAPF32"]' \
  "${EXTRA_FLAGS[@]}" \
  -o "${OUT_DIR}/${OUT_NAME}"

cp "${MIKIRI_ROOT}/mikiri.json" "${OUT_DIR}/mikiri.json"
echo "Built ${OUT_DIR}/${OUT_NAME}"
