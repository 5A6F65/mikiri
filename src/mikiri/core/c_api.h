// Stable C ABI for Mikiri core inference (shared by Python ctypes, Emscripten WASM, and native callers).
#pragma once

#include <stddef.h>
#include <stdint.h>

// CMake defines mikiri_c_EXPORTS only while compiling the shared target.
#if defined(_MSC_VER) && defined(mikiri_c_EXPORTS)
#define MIKIRI_API __declspec(dllexport)
#else
#define MIKIRI_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct mikiri_model_t mikiri_model_t;
typedef struct mikiri_ring_t mikiri_ring_t;
typedef struct mikiri_workspace_t mikiri_workspace_t;

typedef struct mikiri_model_info_t {
    int32_t layers;
    int32_t width;
    int32_t keys;
    int32_t tile_keys;
    int32_t slots;
    int32_t cell_vocab;
    int32_t tile_families;
    int32_t global_actions;
    int32_t actions;
    int32_t window;
    int32_t players;
    int32_t physical_tiles;
    int32_t has_outcome;
    int32_t ending_classes;
    int32_t opponents;
    int32_t tile_danger_classes;
    int32_t value_bins;
    float value_min;
    float value_max;
    float temperature_unit;
} mikiri_model_info_t;

typedef struct mikiri_ring_info_t {
    int32_t temporal_kv_heads;
    int32_t temporal_head_dim;
    int32_t is_bf16;
    uint8_t model_sha256[32];
} mikiri_ring_info_t;

// Thread-local last error string (empty if last call succeeded).
MIKIRI_API const char* mikiri_last_error(void);

// File paths are UTF-8, including on Windows.
MIKIRI_API mikiri_model_t* mikiri_model_load_file(const char* path);
MIKIRI_API mikiri_model_t* mikiri_model_load_bytes(const uint8_t* data, size_t size);
MIKIRI_API void mikiri_model_destroy(mikiri_model_t* model);
MIKIRI_API int32_t mikiri_model_info(const mikiri_model_t* model, mikiri_model_info_t* out_info);

MIKIRI_API int32_t mikiri_model_ring_info(const mikiri_model_t* model, mikiri_ring_info_t* out_info);
MIKIRI_API mikiri_ring_t* mikiri_ring_create(const mikiri_model_t* model);
// Wrap caller-owned ring storage in place without copying; caller must keep
// `external_bytes` alive until `mikiri_ring_destroy` is called. The caller
// validates the event prefix and supplies the saved position and package digest.
MIKIRI_API mikiri_ring_t* mikiri_ring_wrap_external(
    const mikiri_model_t* model,
    uint8_t* external_bytes,
    size_t num_bytes,
    int64_t position,
    const uint8_t model_sha256[32]
);
MIKIRI_API mikiri_ring_t* mikiri_ring_clone(const mikiri_ring_t* ring);
MIKIRI_API void mikiri_ring_reset(mikiri_ring_t* ring);
MIKIRI_API int64_t mikiri_ring_position(const mikiri_ring_t* ring);
MIKIRI_API int32_t mikiri_ring_valid_length(const mikiri_ring_t* ring);
MIKIRI_API size_t mikiri_ring_storage_bytes(const mikiri_ring_t* ring);
MIKIRI_API void mikiri_ring_destroy(mikiri_ring_t* ring);

MIKIRI_API mikiri_workspace_t* mikiri_workspace_create(void);
MIKIRI_API void mikiri_workspace_destroy(mikiri_workspace_t* ws);

// Returns 0 on success, non-zero on failure (see mikiri_last_error()).
// Outcome buffers are [frames, actions, ending_classes], [frames, physical_tiles, opponents,
// tile_danger_classes], [frames, value_bins] and [frames] respectively, with a leading
// batch dimension for advance_batch. Pass NULL when with_outcome == 0.
MIKIRI_API int32_t mikiri_advance_v2(
    const mikiri_model_t* model,
    mikiri_ring_t* ring,
    mikiri_workspace_t* ws,
    const int16_t* cells,
    const uint8_t* legal_masks,
    int32_t frames,
    int32_t with_outcome,
    float* out_logits,
    float* out_probs,
    float* out_outcome_actions,
    float* out_outcome_tiles,
    float* out_outcome_value_probs,
    float* out_outcome_temperature
);

MIKIRI_API int32_t mikiri_probe_v2(
    const mikiri_model_t* model,
    const mikiri_ring_t* parent_ring,
    mikiri_workspace_t* ws,
    const int16_t* cells,
    const uint8_t* legal_masks,
    int32_t frames,
    int32_t with_outcome,
    float* out_logits,
    float* out_probs,
    float* out_outcome_actions,
    float* out_outcome_tiles,
    float* out_outcome_value_probs,
    float* out_outcome_temperature
);

MIKIRI_API int32_t mikiri_advance_batch_v2(
    const mikiri_model_t* model,
    mikiri_ring_t* const* rings,
    int32_t batch_size,
    mikiri_workspace_t* ws,
    const int16_t* cells,
    const uint8_t* legal_masks,
    int32_t frames,
    int32_t with_outcome,
    float* out_logits,
    float* out_probs,
    float* out_outcome_actions,
    float* out_outcome_tiles,
    float* out_outcome_value_probs,
    float* out_outcome_temperature
);

#ifdef __cplusplus
}
#endif
