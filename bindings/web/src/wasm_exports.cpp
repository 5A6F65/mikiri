// Emscripten WASM SIMD128 entry points for Mikiri.
// Re-exports the exact C ABI from core/c_api.h and riichi/session_c_api.h so browsers
// can run either full WASM SIMD128 inference or WASM-encoder + WebGPU-transformer hybrid mode.

#include "mikiri/core/c_api.h"
#include "mikiri/riichi/session_c_api.h"

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#define MIKIRI_WASM_KEEP EMSCRIPTEN_KEEPALIVE
#else
#define MIKIRI_WASM_KEEP
#endif

extern "C" {

// Anchor symbol ensuring the linker preserves all required C ABI symbols.
MIKIRI_WASM_KEEP int32_t mikiri_wasm_abi_version(void) {
    return 1;
}

}  // extern "C"
