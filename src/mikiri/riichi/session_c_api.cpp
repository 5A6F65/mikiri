#include "mikiri/riichi/session_c_api.h"
#include "mikiri/core/c_api_internal.hpp"
#include "mikiri/core/model.hpp"
#include "mikiri/core/runtime.hpp"
#include "mikiri/riichi/dp_distance.hpp"
#include "mikiri/riichi/mjai_session.hpp"

#include <exception>
#include <memory>
#include <stdexcept>
#include <string>

struct mikiri_projector_t {
    mikiri::riichi::MjaiProjector table;
};

struct mikiri_session_t {
    mikiri::riichi::MjaiSession session;
    mikiri_session_t(std::shared_ptr<const mikiri::MikiriModel> m, const mikiri::riichi::SessionConfig& cfg)
        : session(std::move(m), cfg) {}
};

namespace {

thread_local std::string g_session_reply;

}  // namespace

extern "C" {

const char* mikiri_bot_id(int32_t players, size_t index) {
    mikiri::clear_last_error();
    try {
        return mikiri::riichi::bot_id(players, index);
    } catch (const std::exception& e) {
        mikiri::set_last_error(e.what());
        return nullptr;
    }
}

int32_t mikiri_bot_scoring_v2(int32_t players, const char* bot, double* places, int32_t* points_per_pt, double* pt_per_unit) {
    mikiri::clear_last_error();
    try {
        if (!bot || !places || !points_per_pt || !pt_per_unit) throw std::invalid_argument("mikiri: missing scoring argument");
        const auto weights = mikiri::riichi::bot_weights(players, bot);
        const double raw = weights[players - 1];
        if (raw == 0) return 0;
        const double unit = (players == 3 ? 17500.0 : 12500.0) / raw;
        const double normalization = players == 3 ? 2.0 : 1.5;
        double total = raw;
        for (int i = 1; i < players; ++i) total += weights[i - 1];
        // Each rank boundary separates i places above it from players-i below.
        for (int rank = 0; rank < players; ++rank) {
            double bonus = 0;
            for (int i = 1; i < players; ++i) {
                bonus += double(weights[i - 1]) * (rank < i ? players - i : -i);
            }
            places[rank] = bonus * unit;
        }
        const int32_t scale = players == 3 ? 10500 : 10000;
        *points_per_pt = scale;
        *pt_per_unit = unit * total / (normalization * scale);
        return 1;
    } catch (const std::exception& e) {
        mikiri::set_last_error(e.what());
        return -1;
    }
}

int32_t mikiri_load_bots() {
    mikiri::clear_last_error();
    try {
        mikiri::riichi::load_bots();
        return 0;
    } catch (const std::exception& e) {
        mikiri::set_last_error(e.what());
        return -1;
    }
}

mikiri_projector_t* mikiri_projector_create_v2(int32_t players, int32_t seat, int32_t east_only,
                                            const char* bot, int32_t* shape) {
    mikiri::clear_last_error();
    try {
        if (!bot || !shape) throw std::runtime_error("mikiri: null projector settings or shape");
        auto* projector = new mikiri_projector_t{
            {players, {seat, east_only != 0, bot}}};
        const auto& state = projector->table.state();
        shape[0] = state.keys();
        shape[1] = state.slots();
        shape[2] = state.actions();
        return projector;
    } catch (const std::exception& e) {
        mikiri::set_last_error(e.what());
        return nullptr;
    }
}

void mikiri_projector_destroy(mikiri_projector_t* projector) {
    delete projector;
}

const char* mikiri_projector_step(mikiri_projector_t* projector, const char* event, int32_t probe,
                                  int16_t* cells, uint8_t* mask) {
    mikiri::clear_last_error();
    try {
        if (!projector || !event || !cells || !mask) throw std::runtime_error("mikiri: null projection argument");
        auto step = [&](mikiri::riichi::MjaiProjector& table) {
            bool reset;
            if (!table.apply(mikiri::parse_json(event), reset)) return std::string("null");
            table.project_current(cells, mask);
            return table.decision_json(mask);
        };
        if (probe) {
            auto branch = projector->table;
            g_session_reply = step(branch);
        } else {
            g_session_reply = step(projector->table);
        }
        return g_session_reply.c_str();
    } catch (const std::exception& e) {
        mikiri::set_last_error(e.what());
        return nullptr;
    }
}

mikiri_session_t* mikiri_session_create_v2(
    const mikiri_model_t* model,
    int32_t seat,
    int32_t east_only,
    const char* bot,
    int32_t top_k
) {
    mikiri::clear_last_error();
    try {
        if (!model) {
            mikiri::set_last_error("mikiri: null model");
            return nullptr;
        }
        if (!bot) throw std::runtime_error("mikiri: missing bot");
        mikiri::riichi::SessionConfig cfg(bot);
        cfg.seat = seat;
        cfg.east_only = (east_only != 0);
        cfg.top_k = top_k > 0 ? top_k : 8;
        return new mikiri_session_t(model->model, cfg);
    } catch (const std::exception& e) {
        mikiri::set_last_error(e.what());
        return nullptr;
    } catch (...) {
        mikiri::set_last_error("mikiri: unknown exception in mikiri_session_create_v2");
        return nullptr;
    }
}

void mikiri_session_destroy(mikiri_session_t* session) {
    delete session;
}

void mikiri_session_reset_hand(mikiri_session_t* session) {
    if (session) session->session.reset_hand_context();
}

size_t mikiri_session_cache_bytes(const mikiri_session_t* session) {
    return session ? session->session.cache_bytes() : 0;
}

int32_t mikiri_session_export_cache(const mikiri_session_t* session, uint8_t* dst, size_t size) {
    mikiri::clear_last_error();
    try {
        if (!session) throw std::runtime_error("mikiri: null session");
        session->session.export_cache(dst, size);
        return 0;
    } catch (const std::exception& e) {
        mikiri::set_last_error(e.what());
        return -1;
    }
}

int32_t mikiri_session_import_cache(mikiri_session_t* session, const uint8_t* src, size_t size) {
    mikiri::clear_last_error();
    try {
        if (!session) throw std::runtime_error("mikiri: null session");
        return session->session.import_cache(src, size) ? 1 : 0;
    } catch (const std::exception& e) {
        mikiri::set_last_error(e.what());
        return -1;
    }
}

const char* mikiri_session_feed_json(
    mikiri_session_t* session,
    const char* mjai_json,
    int32_t with_outcome
) {
    mikiri::clear_last_error();
    try {
        if (!session || !mjai_json) {
            mikiri::set_last_error("mikiri: null session or mjai_json");
            return nullptr;
        }
        auto res = session->session.feed_json(mjai_json, with_outcome != 0);
        g_session_reply = res.to_json();
        return g_session_reply.c_str();
    } catch (const std::exception& e) {
        mikiri::set_last_error(e.what());
        return nullptr;
    } catch (...) {
        mikiri::set_last_error("mikiri: unknown exception in mikiri_session_feed_json");
        return nullptr;
    }
}

const char* mikiri_session_probe_json(
    const mikiri_session_t* session,
    const char* mjai_json,
    int32_t with_outcome
) {
    mikiri::clear_last_error();
    try {
        if (!session || !mjai_json) {
            mikiri::set_last_error("mikiri: null session or mjai_json");
            return nullptr;
        }
        auto res = session->session.probe_json(mjai_json, with_outcome != 0);
        g_session_reply = res.to_json();
        return g_session_reply.c_str();
    } catch (const std::exception& e) {
        mikiri::set_last_error(e.what());
        return nullptr;
    } catch (...) {
        mikiri::set_last_error("mikiri: unknown exception in mikiri_session_probe_json");
        return nullptr;
    }
}

int32_t mikiri_session_apply_and_project(
    mikiri_session_t* session,
    const char* mjai_json,
    int16_t* out_cells,
    uint8_t* out_mask,
    int32_t* out_should_emit,
    int32_t* out_reset_ring
) {
    mikiri::clear_last_error();
    try {
        if (!session || !mjai_json) {
            mikiri::set_last_error("mikiri: null session or mjai_json");
            return -1;
        }
        auto ev = mikiri::parse_json(mjai_json);
        const std::string& t = ev.at("type").as_string("type");
        const bool is_reset = (t == "start_game" || t == "start_kyoku");
        const bool emit = session->session.apply_event_only(ev);
        if (out_reset_ring) *out_reset_ring = is_reset ? 1 : 0;
        if (out_should_emit) *out_should_emit = emit ? 1 : 0;
        if (emit && (out_cells || out_mask)) {
            session->session.project_current(out_cells, out_mask);
        }
        return 0;
    } catch (const std::exception& e) {
        mikiri::set_last_error(e.what());
        return -1;
    } catch (...) {
        mikiri::set_last_error("mikiri: unknown exception in mikiri_session_apply_and_project");
        return -1;
    }
}

const char* mikiri_session_consume_pending_riichi_json(
    mikiri_session_t* session,
    const char* mjai_event_json,
    int32_t frames_consumed
) {
    mikiri::clear_last_error();
    try {
        if (!session || !mjai_event_json) {
            mikiri::set_last_error("mikiri: null session or mjai_event_json");
            return nullptr;
        }
        mikiri::riichi::SessionStepResult res;
        if (!session->session.consume_pending_riichi_json(mjai_event_json, frames_consumed, res)) {
            g_session_reply.clear();
            return g_session_reply.c_str();
        }
        g_session_reply = res.to_json();
        return g_session_reply.c_str();
    } catch (const std::exception& e) {
        mikiri::set_last_error(e.what());
        return nullptr;
    } catch (...) {
        mikiri::set_last_error("mikiri: unknown exception in mikiri_session_consume_pending_riichi_json");
        return nullptr;
    }
}

int32_t mikiri_session_project_probe(
    const mikiri_session_t* session,
    const char* mjai_json,
    int32_t max_frames,
    int16_t* out_cells,
    uint8_t* out_masks,
    int32_t* out_frames,
    int32_t* out_reset_ring
) {
    mikiri::clear_last_error();
    try {
        if (!session || !mjai_json || !out_frames) {
            mikiri::set_last_error("mikiri: null argument in mikiri_session_project_probe");
            return -1;
        }
        int32_t frames = 0;
        bool reset_ring = false;
        session->session.project_probe_branch(mjai_json, max_frames, out_cells, out_masks, frames, reset_ring);
        *out_frames = frames;
        if (out_reset_ring) *out_reset_ring = reset_ring ? 1 : 0;
        return 0;
    } catch (const std::exception& e) {
        mikiri::set_last_error(e.what());
        return -1;
    } catch (...) {
        mikiri::set_last_error("mikiri: unknown exception in mikiri_session_project_probe");
        return -1;
    }
}

const char* mikiri_session_format_external_result_json(
    mikiri_session_t* session,
    const float* logits,
    const float* probabilities,
    const uint8_t* legal_mask,
    int32_t frames_consumed,
    int32_t is_live_write,
    const char* probe_events_json,
    const float* outcome_action_probs,
    const float* outcome_tile_danger,
    const float* outcome_value_probs,
    const float* outcome_temperature
) {
    mikiri::clear_last_error();
    try {
        if (!session || !logits || !probabilities || !legal_mask) {
            mikiri::set_last_error("mikiri: null argument in mikiri_session_format_external_result_json");
            return nullptr;
        }
        auto res = session->session.format_external_result(
            logits,
            probabilities,
            legal_mask,
            frames_consumed,
            is_live_write != 0,
            probe_events_json ? std::string_view(probe_events_json) : std::string_view{},
            outcome_action_probs,
            outcome_tile_danger, outcome_value_probs, outcome_temperature
        );
        g_session_reply = res.to_json();
        return g_session_reply.c_str();
    } catch (const std::exception& e) {
        mikiri::set_last_error(e.what());
        return nullptr;
    } catch (...) {
        mikiri::set_last_error("mikiri: unknown exception in mikiri_session_format_external_result_json");
        return nullptr;
    }
}

int32_t mikiri_riichi_private_distances(
    const int32_t* hand34,
    const uint16_t* melds4,
    int32_t meld_count,
    int32_t seat_wind,
    int32_t round_wind,
    int32_t is_3p,
    int8_t* out_tile_struct,
    int8_t* out_seat_yaku,
    uint64_t* out_waits
) {
    mikiri::clear_last_error();
    try {
        if (!hand34 || !melds4 || !out_tile_struct || !out_seat_yaku || !out_waits) {
            mikiri::set_last_error("mikiri: null pointer in mikiri_riichi_private_distances");
            return -1;
        }
        auto r = mikiri::riichi::compute_private_distances(
            hand34, melds4, meld_count, seat_wind, round_wind, is_3p != 0);
        for (int t = 0; t < 34; ++t) {
            for (int f = 0; f < mikiri::riichi::NUM_DISTANCE_FAMILIES; ++f) {
                out_tile_struct[t * mikiri::riichi::NUM_DISTANCE_FAMILIES + f] = r.tile_struct[t][f];
            }
        }
        for (int f = 0; f < mikiri::riichi::NUM_DISTANCE_FAMILIES; ++f) out_seat_yaku[f] = r.seat_yaku[f];
        for (int t = 0; t < 34; ++t) out_waits[t] = r.waits_after_discard[t];
        out_waits[34] = r.waits_current;
        return 0;
    } catch (const std::exception& e) {
        mikiri::set_last_error(e.what());
        return -1;
    } catch (...) {
        mikiri::set_last_error("mikiri: unknown exception in mikiri_riichi_private_distances");
        return -1;
    }
}

}  // extern "C"
