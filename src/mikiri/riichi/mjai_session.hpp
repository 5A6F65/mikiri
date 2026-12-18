// Stateful 4P/3P MJAI session bridging MJAI event streams, projection, and MikiriRunner.
#pragma once

#include "mikiri/core/json_lite.hpp"
#include "mikiri/core/model.hpp"
#include "mikiri/core/runtime.hpp"
#include "mikiri/riichi/dp_distance.hpp"
#include "mikiri/riichi/table_state.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace mikiri::riichi {

struct ActionCandidate {
    int32_t action_id = -1;
    float probability = 0.0f;
    float logit = 0.0f;
    std::string label;        // e.g. "reach+dahai 5mr (tedashi)", "pon 3p", "none"
    std::string mjai_json;    // canonical MJAI event JSON for this action
    std::vector<float> outcome_probs;  // empty unless with_outcome=true
};

struct SessionStepResult {
    bool acted = false;             // true when viewer has a legal non-NOOP decision (or pending riichi dahai)
    int32_t frames_consumed = 0;    // number of semantic observation frames advanced through the actor
    int32_t chosen_action = -1;
    std::string reply_mjai_json;    // canonical MJAI reply (empty if acted==false)
    std::vector<ActionCandidate> top_k;
    bool has_outcome = false;
    int32_t physical_tiles = 0;
    int32_t opponents = 0;
    int32_t tile_danger_classes = 0;
    std::vector<float> value_probs;
    float temperature = 0;
    std::vector<float> tile_danger;  // [physical_tiles, opponents, tile_danger_classes]

    std::string to_json() const;
};

void load_bots();
const char* bot_id(int32_t players, size_t index);
std::array<int32_t, 4> bot_weights(int32_t players, const std::string& id);

struct ProjectionConfig {
    int32_t seat;
    bool east_only;
    std::string bot;
};

class MjaiProjector {
public:
    MjaiProjector(int32_t players, const ProjectionConfig& cfg);
    const RiichiTableState& state() const { return state_; }
    int32_t seat() const { return cfg_.seat; }
    bool apply(const JsonValue& ev, bool& reset);
    void project_current(int16_t* out_cells, uint8_t* out_mask);
    std::string decision_json(const uint8_t* mask) const;

protected:
    struct DistanceCacheKey {
        std::array<int32_t, 34> hand34{};
        std::array<uint16_t, 4> melds{65535, 65535, 65535, 65535};
        int32_t meld_count = 0;
        int32_t seat_wind = 0;
        int32_t round_wind = 0;
        int32_t kita_count = 0;
        bool is_3p = false;

        bool operator==(const DistanceCacheKey& other) const {
            return meld_count == other.meld_count &&
                   seat_wind == other.seat_wind &&
                   round_wind == other.round_wind &&
                   kita_count == other.kita_count &&
                   is_3p == other.is_3p &&
                   melds == other.melds &&
                   hand34 == other.hand34;
        }
    };

    struct DistanceCacheSlot {
        DistanceCacheKey key{};
        PrivateDistanceResult result{};
        bool valid = false;
    };

    RiichiTableState initial_state(int32_t players) const;
    const PrivateDistanceResult& ensure_distances();
    void invalidate_distances() { active_dist_slot_ = -1; }
    void clear_distance_cache() {
        active_dist_slot_ = -1;
        dist_cache_[0].valid = false;
        dist_cache_[1].valid = false;
    }
    void apply_event_to_state(const JsonValue& ev, RiichiTableState& st, bool& reset_ring, bool& emit_frame) const;
    std::string action_to_mjai_json(int32_t action_id, const RiichiTableState& st, bool for_live_reply) const;

    ProjectionConfig cfg_;
    std::array<int32_t, 4> weights_;
    RiichiTableState state_;
    std::array<DistanceCacheSlot, 2> dist_cache_{};
    int32_t active_dist_slot_ = -1;
};

struct SessionConfig : ProjectionConfig {
    explicit SessionConfig(const std::string& bot) : ProjectionConfig{0, false, bot} {}

    int32_t top_k = 8;
};

class MjaiSession : private MjaiProjector {
public:
    MjaiSession(std::shared_ptr<const MikiriModel> model, const SessionConfig& cfg);

    using MjaiProjector::state;
    using MjaiProjector::seat;
    using MjaiProjector::project_current;
    const RingHistory& ring() const { return ring_; }
    void reset_hand_context();

    // Feed a single MJAI event JSON object OR a JSON array of MJAI events.
    // Advances the actor's RingHistory on every semantic frame and returns the final decision/analysis.
    SessionStepResult feed_json(std::string_view mjai_json, bool with_outcome = false);

    // Read-only what-if branch probe over a JSON event or array without mutating session state or RingHistory.
    SessionStepResult probe_json(std::string_view mjai_json, bool with_outcome = false) const;

    // Apply one MJAI event to state_ without running neural inference (returns whether a semantic frame should be emitted).
    bool apply_event_only(const JsonValue& ev);

    // Replay the authoritative events with apply_event_only before importing.
    // A rejected cache leaves both the replayed table and the ring untouched.
    size_t cache_bytes() const;
    void export_cache(uint8_t* dst, size_t size) const;
    bool import_cache(const uint8_t* src, size_t size);

    // Hybrid external-backend helpers (used by WebGPU/Reference frontends driving neural inference outside C++):
    // 1. If pending atomic riichi discard matches viewer's own `reach` event, consume it and emit the cached `dahai`.
    bool consume_pending_riichi_json(std::string_view mjai_event_json, int32_t frames_consumed, SessionStepResult& out);
    // 2. Project a read-only what-if probe branch (object or array) without mutating session state or RingHistory.
    void project_probe_branch(
        std::string_view mjai_json,
        int32_t max_frames,
        int16_t* out_cells,
        uint8_t* out_masks,
        int32_t& out_frames,
        bool& out_reset_ring
    ) const;
    // 3. Build a canonical StepAnalysisResult from externally computed logits/probs (and optional outcome arrays).
    SessionStepResult format_external_result(
        const float* logits,
        const float* probabilities,
        const uint8_t* legal_mask,
        int32_t frames_consumed,
        bool is_live_write,
        std::string_view probe_events_json,
        const float* outcome_action_probs,
        const float* outcome_tile_danger,
        const float* outcome_value_probs,
        const float* outcome_temperature
    );

private:
    void record_event(const JsonValue& ev, bool emitted);
    Sha256::Digest cache_key(int32_t pending_action) const;
    void require_current_ring() const;
    bool consume_pending_riichi(const JsonValue& ev, int32_t frames_consumed, SessionStepResult& out);

    std::string action_to_label(int32_t action_id, const RiichiTableState& st) const;
    SessionStepResult build_result_from_forward(
        const ForwardResult& fwd,
        const RiichiTableState& st,
        const uint8_t* mask,
        int32_t frames_consumed,
        bool is_live_write,
        int32_t* pending_out
    ) const;

    std::shared_ptr<const MikiriModel> model_;
    MikiriRunner runner_;
    int32_t top_k_;
    RingHistory ring_;
    Workspace ws_;
    int32_t pending_riichi_ = -1;
    Sha256 opening_;
    Sha256 prefix_;
    int64_t source_position_ = 0;
};

}  // namespace mikiri::riichi
