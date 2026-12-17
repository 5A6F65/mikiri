#include "mikiri/core/c_api.h"
#include "mikiri/core/c_api_internal.hpp"
#include "mikiri/core/model.hpp"
#include "mikiri/core/runtime.hpp"

#include <cstring>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

struct mikiri_ring_t {
    mikiri::RingHistory ring;
    explicit mikiri_ring_t(mikiri::RingHistory r) : ring(std::move(r)) {}
};

struct mikiri_workspace_t {
    mikiri::Workspace ws;
    mikiri::ForwardResult result;
};

namespace {

thread_local std::string g_last_error;

void clear_error() {
    g_last_error.clear();
}

void set_error(const std::exception& e) {
    g_last_error = e.what();
}

void copy_result(
    const mikiri::ForwardResult& res,
    int32_t with_outcome,
    float* out_logits,
    float* out_probs,
    float* out_outcome_actions,
    float* out_outcome_tiles,
    float* out_outcome_value_probs,
    float* out_outcome_temperature
) {
    if (out_logits) {
        std::memcpy(out_logits, res.logits.data(), res.logits.size() * sizeof(float));
    }
    if (out_probs) {
        std::memcpy(out_probs, res.probabilities.data(), res.probabilities.size() * sizeof(float));
    }
    if (with_outcome && res.has_outcome) {
        if (out_outcome_actions) {
            std::memcpy(
                out_outcome_actions, res.outcome_action_probs.data(), res.outcome_action_probs.size() * sizeof(float));
        }
        if (out_outcome_value_probs) {
            std::memcpy(out_outcome_value_probs, res.outcome_value_probs.data(), res.outcome_value_probs.size() * sizeof(float));
        }
        if (out_outcome_temperature) {
            std::memcpy(out_outcome_temperature, res.outcome_temperature.data(), res.outcome_temperature.size() * sizeof(float));
        }
        if (out_outcome_tiles) {
            std::memcpy(
                out_outcome_tiles, res.outcome_tile_danger.data(), res.outcome_tile_danger.size() * sizeof(float));
        }
    }
}

}  // namespace

namespace mikiri {

void clear_last_error() {
    g_last_error.clear();
}

void set_last_error(const std::string& msg) {
    g_last_error = msg;
}

}  // namespace mikiri

extern "C" {

const char* mikiri_last_error(void) {
    return g_last_error.c_str();
}

mikiri_model_t* mikiri_model_load_file(const char* path) {
    clear_error();
    try {
        if (!path) throw std::runtime_error("mikiri: null path");
        return new mikiri_model_t(mikiri::MikiriModel::load_file(path));
    } catch (const std::exception& e) {
        set_error(e);
        return nullptr;
    }
}

mikiri_model_t* mikiri_model_load_bytes(const uint8_t* data, size_t size) {
    clear_error();
    try {
        return new mikiri_model_t(mikiri::MikiriModel::load_bytes(data, size));
    } catch (const std::exception& e) {
        set_error(e);
        return nullptr;
    }
}

void mikiri_model_destroy(mikiri_model_t* model) {
    delete model;
}

int32_t mikiri_model_info(const mikiri_model_t* model, mikiri_model_info_t* out_info) {
    clear_error();
    if (!model || !out_info) {
        g_last_error = "mikiri: null argument to mikiri_model_info";
        return -1;
    }
    const auto& m = model->model->manifest();
    out_info->layers = m.actor.layers;
    out_info->width = m.actor.width;
    out_info->keys = m.actor.keys;
    out_info->tile_keys = m.actor.tile_keys;
    out_info->slots = m.actor.slots;
    out_info->cell_vocab = m.actor.cell_vocab;
    out_info->tile_families = m.actor.tile_families;
    out_info->global_actions = m.actor.global_actions;
    out_info->actions = m.actor.actions;
    out_info->window = m.actor.window;
    out_info->players = m.riichi.players;
    out_info->physical_tiles = m.riichi.physical_tiles;
    out_info->value_bins = m.outcome.value_bins;
    out_info->value_min = m.outcome.value_min;
    out_info->value_max = m.outcome.value_max;
    out_info->temperature_unit = m.outcome.temperature_unit;
    out_info->has_outcome = m.outcome.present ? 1 : 0;
    out_info->ending_classes = m.outcome.present ? m.outcome.ending_classes : 0;
    out_info->opponents = m.outcome.present ? m.outcome.opponents : (m.riichi.players - 1);
    out_info->tile_danger_classes = m.outcome.present ? m.outcome.tile_danger_classes : 0;
    return 0;
}

int32_t mikiri_model_ring_info(const mikiri_model_t* model, mikiri_ring_info_t* out_info) {
    clear_error();
    if (!model || !out_info) {
        g_last_error = "mikiri: null argument to mikiri_model_ring_info";
        return -1;
    }
    const auto& m = model->model->manifest();
    out_info->temporal_kv_heads = m.actor.temporal_kv_heads;
    out_info->temporal_head_dim = m.actor.temporal_head_dim;
    out_info->is_bf16 = (m.matrix_dtype == mikiri::DType::BF16) ? 1 : 0;
    const auto& digest = model->model->identity();
    std::memcpy(out_info->model_sha256, digest.data(), digest.size());
    return 0;
}

mikiri_ring_t* mikiri_ring_create(const mikiri_model_t* model) {
    clear_error();
    try {
        if (!model) throw std::runtime_error("mikiri: null model");
        return new mikiri_ring_t(model->runner.new_ring());
    } catch (const std::exception& e) {
        set_error(e);
        return nullptr;
    }
}

mikiri_ring_t* mikiri_ring_wrap_external(
    const mikiri_model_t* model,
    uint8_t* external_bytes,
    size_t num_bytes,
    int64_t position,
    const uint8_t model_sha256[32]
) {
    clear_error();
    try {
        if (!model) throw std::runtime_error("mikiri: null model");
        return new mikiri_ring_t(mikiri::RingHistory(
            *model->model, external_bytes, num_bytes, position, model_sha256));
    } catch (const std::exception& e) {
        set_error(e);
        return nullptr;
    }
}

mikiri_ring_t* mikiri_ring_clone(const mikiri_ring_t* ring) {
    clear_error();
    try {
        if (!ring) throw std::runtime_error("mikiri: null ring");
        return new mikiri_ring_t(ring->ring.clone());
    } catch (const std::exception& e) {
        set_error(e);
        return nullptr;
    }
}

void mikiri_ring_reset(mikiri_ring_t* ring) {
    if (ring) ring->ring.reset();
}

int64_t mikiri_ring_position(const mikiri_ring_t* ring) {
    return ring ? ring->ring.position() : -1;
}

int32_t mikiri_ring_valid_length(const mikiri_ring_t* ring) {
    return ring ? ring->ring.valid_length() : -1;
}

size_t mikiri_ring_storage_bytes(const mikiri_ring_t* ring) {
    return ring ? ring->ring.storage_bytes() : 0;
}

void mikiri_ring_destroy(mikiri_ring_t* ring) {
    delete ring;
}

mikiri_workspace_t* mikiri_workspace_create(void) {
    return new mikiri_workspace_t();
}

void mikiri_workspace_destroy(mikiri_workspace_t* ws) {
    delete ws;
}

int32_t mikiri_advance_v2(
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
) {
    clear_error();
    try {
        if (!model || !ring || !ws || !cells || !legal_masks) {
            throw std::runtime_error("mikiri: null argument to mikiri_advance_v2");
        }
        model->runner.advance(
            ring->ring, cells, legal_masks, frames, with_outcome != 0, ws->ws, ws->result);
        copy_result(ws->result, with_outcome, out_logits, out_probs, out_outcome_actions, out_outcome_tiles,
                    out_outcome_value_probs, out_outcome_temperature);
        return 0;
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    }
}

int32_t mikiri_probe_v2(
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
) {
    clear_error();
    try {
        if (!model || !parent_ring || !ws || !cells || !legal_masks) {
            throw std::runtime_error("mikiri: null argument to mikiri_probe_v2");
        }
        model->runner.probe(
            parent_ring->ring, cells, legal_masks, frames, with_outcome != 0, ws->ws, ws->result);
        copy_result(ws->result, with_outcome, out_logits, out_probs, out_outcome_actions, out_outcome_tiles,
                    out_outcome_value_probs, out_outcome_temperature);
        return 0;
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    }
}

int32_t mikiri_advance_batch_v2(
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
) {
    clear_error();
    try {
        if (!model || !rings || batch_size <= 0 || !ws || !cells || !legal_masks) {
            throw std::runtime_error("mikiri: invalid argument to mikiri_advance_batch_v2");
        }
        std::vector<mikiri::RingHistory*> ptrs(static_cast<size_t>(batch_size));
        for (int32_t b = 0; b < batch_size; ++b) {
            if (!rings[b]) throw std::runtime_error("mikiri: null ring in batch");
            ptrs[static_cast<size_t>(b)] = &rings[b]->ring;
        }
        model->runner.advance_batch(
            ptrs, cells, legal_masks, frames, with_outcome != 0, ws->ws, ws->result);
        copy_result(ws->result, with_outcome, out_logits, out_probs, out_outcome_actions, out_outcome_tiles,
                    out_outcome_value_probs, out_outcome_temperature);
        return 0;
    } catch (const std::exception& e) {
        set_error(e);
        return -1;
    }
}

}  // extern "C"
