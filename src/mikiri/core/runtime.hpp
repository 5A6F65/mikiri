// Mikiri stateful ring KV history, read-only probe, and (B, T) inference runner.
#pragma once

#include "mikiri/core/model.hpp"

#include <cstdint>
#include <memory>
#include <vector>

namespace mikiri {

namespace riichi { class MjaiSession; }

inline constexpr float kAlpha = 0.003f;
constexpr float MASKED_LOGIT = -1.0e30f;

// Per-viewer sliding KV ring buffer: [layers, 2, keys * kv_heads, window - 1, head_dim].
// Stored in BF16 when model matrix_dtype == BF16 (7.55 MB for 6L x 512, W=64), or FP32 for FP32 models.
class RingHistory {
public:
    explicit RingHistory(const MikiriModel& model);
    RingHistory(const MikiriModel& model, uint8_t* storage, size_t size, int64_t position,
                const uint8_t model_sha256[32]);
    RingHistory(const RingHistory& other);
    RingHistory& operator=(const RingHistory&) = delete;
    RingHistory(RingHistory&&) noexcept = default;
    RingHistory& operator=(RingHistory&&) noexcept = default;

    void reset();
    RingHistory clone() const { return *this; }

    int64_t position() const { return position_; }
    int32_t valid_length() const;
    DType dtype() const { return dtype_; }
    const ActorSpec& spec() const { return spec_; }
    size_t storage_bytes() const;
    const Sha256::Digest& identity() const { return identity_; }

private:
    friend class riichi::MjaiSession;
    friend class MikiriRunner;
    void write_kv(int32_t layer, int32_t stream, int32_t slot, const float* k_vec, const float* v_vec);
    void read_kv(int32_t layer, int32_t stream, int32_t slot, float* k_out, float* v_out) const;
    void advance_counters(int32_t steps);

    void allocate_storage();
    size_t slot_bytes() const;
    size_t packed_bytes(int64_t position) const;
    void pack(uint8_t* dst) const;
    void unpack(const uint8_t* src, int64_t position);
    size_t byte_offset(int32_t layer, int32_t is_val, int32_t stream, int32_t slot) const;

    ActorSpec spec_;
    DType dtype_;
    int64_t position_ = 0;
    Sha256::Digest identity_;
    // Projection-only sessions never allocate KV. A borrowed ring leaves owned_ empty.
    std::vector<uint8_t> owned_;
    uint8_t* data_ = nullptr;
};

struct ForwardResult {
    int32_t batch = 0;
    int32_t frames = 0;
    int32_t actions = 0;
    std::vector<float> logits;          // [B, T, A]
    std::vector<float> probabilities;   // [B, T, A]

    bool has_outcome = false;
    int32_t ending_classes = 0;
    int32_t physical_tiles = 0;
    int32_t opponents = 0;
    int32_t tile_danger_classes = 0;
    std::vector<float> outcome_action_probs;  // [B, T, A, C_e]
    std::vector<float> outcome_value_probs;  // [B, T, value_bins]
    std::vector<float> outcome_temperature;  // [B, T]
    std::vector<float> outcome_tile_danger;   // [B, T, physical_tiles, opponents, tile_danger_classes]
};

// Reusable caller-owned scratch memory (zero hot-loop heap reallocations once warm).
struct Workspace {
    std::vector<float> rows;
    std::vector<float> norm_buf;
    std::vector<float> qkv_buf;
    std::vector<float> attn_out;
    std::vector<float> ffn_buf;
    std::vector<float> head_buf;
    std::vector<float> temp_k;
    std::vector<float> temp_v;
    std::vector<float> scores;

    // Outcome decoder taps (only populated when with_outcome == true).
    std::vector<float> tap_temporal_k;  // [L, B, T, K, H_kv, d]
    std::vector<float> tap_temporal_v;  // [L, B, T, K, H_kv, d]
    std::vector<float> tap_spatial_k;   // [L, B, T, K, H_s, d_s]
    std::vector<float> tap_spatial_v;   // [L, B, T, K, H_s, d_s]
    std::vector<float> out_rows;
    std::vector<float> out_norm;
    std::vector<float> out_q;
    std::vector<float> out_attn;
    std::vector<float> out_ffn;
    std::vector<float> out_head;
};

// Stateless, thread-safe executor borrowing an immutable MikiriModel.
class MikiriRunner {
public:
    explicit MikiriRunner(std::shared_ptr<const MikiriModel> model);

    const MikiriModel& model() const { return *model_; }
    RingHistory new_ring() const { return RingHistory(*model_); }

    // Advance one viewer stream by T consecutive frames (T=1 live play, T>1 chunked review).
    void advance(
        RingHistory& ring,
        const int16_t* cells,        // [T, keys, slots]
        const uint8_t* legal_masks,  // [T, actions] (0 or 1)
        int32_t frames,
        bool with_outcome,
        Workspace& ws,
        ForwardResult& out
    ) const;

    // Read-only branch probe over a parent ring (never mutates or clones parent storage).
    void probe(
        const RingHistory& parent,
        const int16_t* cells,        // [T, keys, slots]
        const uint8_t* legal_masks,  // [T, actions]
        int32_t frames,
        bool with_outcome,
        Workspace& ws,
        ForwardResult& out
    ) const;

    // Cross-seat batched forward: B independent rings x T frames per ring.
    // All linear projections run as one [B * T * K, D] GEMM per layer.
    void advance_batch(
        const std::vector<RingHistory*>& rings,
        const int16_t* cells,        // [B, T, keys, slots]
        const uint8_t* legal_masks,  // [B, T, actions]
        int32_t frames,
        bool with_outcome,
        Workspace& ws,
        ForwardResult& out
    ) const;

private:
    void run_batch_impl(
        int32_t B,
        const RingHistory* const* read_rings,
        RingHistory* const* write_rings,  // nullptr elements mean read-only probe
        const int16_t* cells,
        const uint8_t* legal_masks,
        int32_t T,
        bool with_outcome,
        Workspace& ws,
        ForwardResult& out
    ) const;

    void temporal_attention(
        int32_t B, int32_t T, const RingHistory* const* rings, int32_t layer,
        const float* queries, int32_t query_stride, const float* keys, const float* values, int32_t kv_stride,
        float* output, Workspace& ws
    ) const;

    void run_outcome_decoder(
        int32_t B,
        int32_t T,
        const RingHistory* const* read_rings,
        const int16_t* cells,
        const uint8_t* legal_masks,
        Workspace& ws,
        ForwardResult& out
    ) const;

    std::shared_ptr<const MikiriModel> model_;
};

}  // namespace mikiri
