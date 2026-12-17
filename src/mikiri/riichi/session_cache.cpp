#include "mikiri/riichi/mjai_session.hpp"

#include <array>
#include <cstring>
#include <stdexcept>

namespace mikiri::riichi {
namespace {

// The same bytes name a prefix whether events arrive individually or in
// batches. Object keys are ordered by JsonValue's map. Every variable-length
// item carries its length so embedded separators cannot change boundaries.
void append_length(Sha256& hash, uint64_t n) {
    hash.update(&n, sizeof(n));
}

void append_string(Sha256& hash, const std::string& text) {
    append_length(hash, text.size());
    hash.update(text.data(), text.size());
}

void append_value(Sha256& hash, const JsonValue& value) {
    const auto kind = static_cast<uint8_t>(value.kind);
    hash.update(&kind, 1);
    switch (value.kind) {
        case JsonValue::Kind::Null: break;
        case JsonValue::Kind::Bool: hash.update(&value.bool_val, sizeof(bool)); break;
        case JsonValue::Kind::Number: hash.update(&value.num_val, sizeof(double)); break;
        case JsonValue::Kind::String: append_string(hash, value.str_val); break;
        case JsonValue::Kind::Array:
            append_length(hash, value.arr_val.size());
            for (const auto& item : value.arr_val) append_value(hash, item);
            break;
        case JsonValue::Kind::Object:
            append_length(hash, value.obj_val.size());
            for (const auto& [key, item] : value.obj_val) {
                append_string(hash, key);
                append_value(hash, item);
            }
            break;
    }
}

void append_conditioning(Sha256& hash, const std::array<int32_t, 4>& weights, int32_t players) {
    hash.update(&kAlpha, sizeof(kAlpha));
    hash.update(weights.data(), players * sizeof(int32_t));
}

constexpr std::array<uint8_t, 8> CACHE_TAG{'M', 'I', 'K', 'I', 'R', 'I', 'K', 1};
struct CacheHeader {
    std::array<uint8_t, 8> tag;
    Sha256::Digest package;
    Sha256::Digest key;
    int32_t pending_action;
};
static_assert(sizeof(CacheHeader) == 76);

}  // namespace

void MjaiSession::record_event(const JsonValue& ev, bool emitted) {
    const auto& type = ev.at("type").as_string();
    if (type == "start_game") {
        opening_ = Sha256{};
        append_value(opening_, ev);
        prefix_ = opening_;
    } else {
        if (type == "start_kyoku") prefix_ = opening_;
        append_value(prefix_, ev);
    }
    if (emitted) {
        append_conditioning(prefix_, weights_, state_.players);
        ++source_position_;
    }
}

Sha256::Digest MjaiSession::cache_key(int32_t pending_action) const {
    Sha256 hash = prefix_;
    hash.update(model_->identity().data(), model_->identity().size());
    hash.update(&cfg_.seat, sizeof(cfg_.seat));
    hash.update(&cfg_.east_only, sizeof(cfg_.east_only));
    append_conditioning(hash, weights_, state_.players);
    hash.update(&source_position_, sizeof(source_position_));
    hash.update(&pending_action, sizeof(pending_action));
    return hash.digest();
}

void MjaiSession::require_current_ring() const {
    if (ring_.position() != source_position_) {
        throw std::runtime_error("mikiri: replayed frames require a matching cache or a fresh feed");
    }
}

size_t MjaiSession::cache_bytes() const {
    return sizeof(CacheHeader) + ring_.packed_bytes(source_position_);
}

void MjaiSession::export_cache(uint8_t* dst, size_t size) const {
    require_current_ring();
    if (!dst || size != cache_bytes()) throw std::runtime_error("mikiri: wrong cache output buffer");
    const CacheHeader header{CACHE_TAG, model_->identity(), cache_key(pending_riichi_), pending_riichi_};
    std::memcpy(dst, &header, sizeof(header));
    ring_.pack(dst + sizeof(header));
}

bool MjaiSession::import_cache(const uint8_t* src, size_t size) {
    if (!src || size != cache_bytes()) return false;
    CacheHeader header;
    std::memcpy(&header, src, sizeof(header));
    if (header.tag != CACHE_TAG || header.package != model_->identity() ||
        header.key != cache_key(header.pending_action)) return false;
    // Position, layout and valid length come entirely from replay and the model.
    ring_.unpack(src + sizeof(header), source_position_);
    pending_riichi_ = header.pending_action;
    return true;
}

}  // namespace mikiri::riichi
