// Stable C ABI for Mikiri MJAI Riichi sessions (4P & 3P), shared by WASM, Python, and CLI.
#pragma once

#include "mikiri/core/c_api.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

MIKIRI_API int32_t mikiri_load_bots(void);
// Writes finish bonuses in raw points, raw points per pt and pt per model value unit.
// 1 on success, 0 for a rank-only bot without a raw-score equivalent, -1 on error.
MIKIRI_API int32_t mikiri_bot_scoring_v2(int32_t players, const char* bot, double* places, int32_t* points_per_pt, double* pt_per_unit);
MIKIRI_API const char* mikiri_bot_id(int32_t players, size_t index);

// Model-free projection. shape receives [keys, slots, actions].
typedef struct mikiri_projector_t mikiri_projector_t;
MIKIRI_API mikiri_projector_t* mikiri_projector_create_v2(int32_t players, int32_t seat, int32_t east_only,
                                                          const char* bot, int32_t* shape);
MIKIRI_API void mikiri_projector_destroy(mikiri_projector_t* projector);
// Apply one event, or probe it without changing the table. Returns thread-local
// JSON null for a marker, {held, actions} for a frame, or NULL on error.
MIKIRI_API const char* mikiri_projector_step(mikiri_projector_t* projector, const char* event, int32_t probe,
                                             int16_t* cells, uint8_t* mask);

typedef struct mikiri_session_t mikiri_session_t;

MIKIRI_API mikiri_session_t* mikiri_session_create_v2(
    const mikiri_model_t* model,
    int32_t seat,
    int32_t east_only,
    const char* bot,
    int32_t top_k
);

MIKIRI_API void mikiri_session_destroy(mikiri_session_t* session);
MIKIRI_API void mikiri_session_reset_hand(mikiri_session_t* session);

// Replay the prefix with mikiri_session_apply_and_project (NULL output buffers
// skip projection). Export into a caller-owned buffer of exactly cache_bytes.
// Import returns 1 on a hit, 0 on a miss without modifying the session, -1 on error.
MIKIRI_API size_t mikiri_session_cache_bytes(const mikiri_session_t* session);
MIKIRI_API int32_t mikiri_session_export_cache(const mikiri_session_t* session, uint8_t* dst, size_t size);
MIKIRI_API int32_t mikiri_session_import_cache(mikiri_session_t* session, const uint8_t* src, size_t size);

// Feeds one MJAI JSON object or array of objects; returns a thread-local JSON response string
// (or NULL on error; inspect mikiri_last_error()).
MIKIRI_API const char* mikiri_session_feed_json(
    mikiri_session_t* session,
    const char* mjai_json,
    int32_t with_outcome
);

// Read-only what-if branch probe over MJAI JSON without mutating session state or RingHistory.
MIKIRI_API const char* mikiri_session_probe_json(
    const mikiri_session_t* session,
    const char* mjai_json,
    int32_t with_outcome
);

// Applies one MJAI event without running inference and writes current [keys*slots] int16 cells + [actions] uint8 mask.
// Useful for observation parity tests and WebGPU JS frontends that run only the encoder in WASM.
MIKIRI_API int32_t mikiri_session_apply_and_project(
    mikiri_session_t* session,
    const char* mjai_json,
    int16_t* out_cells,
    uint8_t* out_mask,
    int32_t* out_should_emit,
    int32_t* out_reset_ring
);

// Hybrid backend helper: if an atomic riichi discard is pending and `mjai_event_json` is the viewer's own `reach`,
// consumes it, updates table state, and returns the cached `dahai` StepAnalysisResult JSON.
// Returns "" (empty string) when not a pending riichi echo, or NULL on error.
MIKIRI_API const char* mikiri_session_consume_pending_riichi_json(
    mikiri_session_t* session,
    const char* mjai_event_json,
    int32_t frames_consumed
);

// Hybrid backend helper: projects a read-only probe branch (event object or array) into caller buffers
// without mutating live table state or RingHistory.
MIKIRI_API int32_t mikiri_session_project_probe(
    const mikiri_session_t* session,
    const char* mjai_json,
    int32_t max_frames,
    int16_t* out_cells,
    uint8_t* out_masks,
    int32_t* out_frames,
    int32_t* out_reset_ring
);

// Hybrid backend helper: formats externally computed logits/probs (and optional outcome decoder outputs)
// using the native Riichi action translator, top-k builder, and atomic riichi pending-discard tracker.
MIKIRI_API const char* mikiri_session_format_external_result_json(
    mikiri_session_t* session,
    const float* logits,
    const float* probabilities,
    const uint8_t* legal_mask,
    int32_t frames_consumed,
    int32_t is_live_write,
    const char* probe_events_json,       // NULL unless is_live_write == 0
    const float* outcome_action_probs,   // optional (NULL if no outcome)
    const float* outcome_tile_danger,
    const float* outcome_value_probs,
    const float* outcome_temperature
);

// Direct zero-table distance test entry point.
MIKIRI_API int32_t mikiri_riichi_private_distances(
    const int32_t* hand34,
    const uint16_t* melds4,
    int32_t meld_count,
    int32_t seat_wind,
    int32_t round_wind,
    int32_t is_3p,
    int8_t* out_tile_struct,  // [34 * 16]
    int8_t* out_seat_yaku,    // [16]
    uint64_t* out_waits       // [35] (0..33 = after discard, 34 = current)
);

#ifdef __cplusplus
}
#endif
