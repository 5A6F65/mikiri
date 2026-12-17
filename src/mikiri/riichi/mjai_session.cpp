#include "mikiri/riichi/mjai_session.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <stdexcept>

namespace mikiri::riichi {
namespace {

inline int32_t parse_wind_char(std::string_view w) {
    if (w == "E") return 0;
    if (w == "S") return 1;
    if (w == "W") return 2;
    if (w == "N") return 3;
    throw std::runtime_error("mikiri::riichi: invalid bakaze wind '" + std::string(w) + "'");
}

inline int32_t require_seat(int32_t s, int32_t players, const char* field) {
    if (s < 0 || s >= players) {
        throw std::runtime_error(std::string("mikiri::riichi: ") + field + " seat out of range");
    }
    return s;
}

int32_t parse_ryukyoku_reason(std::string_view reason) {
    if (reason == "nagashi_mangan" || reason == "nagashimangan" || reason == "nagashi") return END_NAGASHI;
    if (reason == "suucha_riichi" || reason == "four_riichis") return END_FOUR_RIICHIS;
    if (reason == "sanchahou" || reason == "sanchaho" || reason == "three_rons") return END_THREE_RONS;
    if (reason == "suukaikan" || reason == "suukansanra" || reason == "four_kans") return END_FOUR_KANS;
    if (reason == "suufon_renda" || reason == "sufuurenta" || reason == "four_winds") return END_FOUR_WINDS;
    if (reason == "kyuushu_kyuuhai" || reason == "kyushu_kyuhai" || reason == "kyuushu") return END_KYUUSHU;
    return END_EXHAUSTIVE;
}

int32_t viewer_best_claim_priority(const RiichiTableState& st, int32_t viewer, const PrivateDistanceResult& dist) {
    if (st.phase != PHASE_CLAIM_DISCARD && st.phase != PHASE_CLAIM_AFTER_KAN &&
        st.phase != PHASE_CLAIM_AFTER_KITA) {
        return 0;
    }
    if (st.claim_from == viewer || st.claim_tile < 0) return 0;
    const int32_t ct = tile37_to_type(st.claim_tile);
    if (ct < 0) return 0;
    const SeatState& vs = st.seats[viewer];
    const bool furiten = st.claim_viewer_was_furiten;
    if (!furiten && ((dist.waits_current >> ct) & 1ull) && has_valid_yaku(st, viewer, ct, false)) return 3;  // RON
    if (st.phase == PHASE_CLAIM_DISCARD && !vs.riichi && !vs.riichi_declared && st.live_wall > 0) {
        int32_t h34[34] = {};
        vs.fill_hand34(h34);
        if (h34[ct] >= 2) return 2;  // PON / OPEN_KAN
        if (!st.is_3p() && ((st.claim_from + 1) % st.players == viewer) && ct < 27) {
            const int32_t rank = ct % 9;
            const int32_t base = (ct / 9) * 9;
            auto has_pair = [&](int32_t r1, int32_t r2) {
                return r1 >= 0 && r2 <= 8 && h34[base + r1] > 0 && h34[base + r2] > 0;
            };
            if (has_pair(rank + 1, rank + 2) || has_pair(rank - 1, rank + 1) || has_pair(rank - 2, rank - 1)) {
                return 1;  // CHI
            }
        }
    }
    return 0;
}

inline uint16_t pack_meld(int32_t action, int32_t target, int32_t src_rel) {
    return static_cast<uint16_t>((action & 127) | ((target & 63) << 7) | ((src_rel & 3) << 13));
}

std::string json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 2);
    out.push_back('"');
    for (char c : s) {
        if (c == '"' || c == '\\') {
            out.push_back('\\');
            out.push_back(c);
        } else {
            out.push_back(c);
        }
    }
    out.push_back('"');
    return out;
}

std::string fmt_float(float v) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.6g", static_cast<double>(v));
    return std::string(buf);
}

void apply_terminal_settlement(const JsonValue& ev, RiichiTableState& st) {
    const int32_t P = st.players;
    if (ev.has("scores") && ev.at("scores").is_array()) {
        const auto& sc = ev.at("scores").as_array("scores");
        if (static_cast<int32_t>(sc.size()) >= P) {
            for (int32_t s = 0; s < P; ++s) {
                st.seats[s].score = sc[static_cast<size_t>(s)].as_i32("scores[]") / 100;
            }
            return;
        }
    }
    if (ev.has("deltas") && ev.at("deltas").is_array()) {
        const auto& dl = ev.at("deltas").as_array("deltas");
        if (static_cast<int32_t>(dl.size()) >= P) {
            for (int32_t s = 0; s < P; ++s) {
                st.seats[s].score += dl[static_cast<size_t>(s)].as_i32("deltas[]") / 100;
            }
        }
    }
}

void remove_tile_from_hand(SeatState& seat, int32_t t37) {
    if (t37 < 0 || t37 >= 37) return;
    if (seat.hand37[t37] > 0) --seat.hand37[t37];
}

void update_discard_furiten(SeatState& seat, const PrivateDistanceResult& dist) {
    uint64_t seen = 0;
    for (int32_t i = 0; i < seat.river_count; ++i) {
        const int32_t tt = tile37_to_type(seat.river[i].tile37);
        if (tt >= 0) seen |= (uint64_t(1) << tt);
    }
    seat.furiten_by_discard = ((dist.waits_current & seen) != 0);
}

}  // namespace

std::string SessionStepResult::to_json() const {
    std::ostringstream oss;
    oss << "{\"acted\":" << (acted ? "true" : "false")
        << ",\"frames_consumed\":" << frames_consumed
        << ",\"chosen_action\":" << chosen_action
        << ",\"reply\":" << (reply_mjai_json.empty() ? "null" : reply_mjai_json)
        << ",\"top_k\":[";
    for (size_t i = 0; i < top_k.size(); ++i) {
        if (i) oss << ",";
        const auto& c = top_k[i];
        oss << "{\"action_id\":" << c.action_id
            << ",\"prob\":" << fmt_float(c.probability)
            << ",\"logit\":" << fmt_float(c.logit)
            << ",\"label\":" << json_escape(c.label)
            << ",\"mjai\":" << (c.mjai_json.empty() ? "null" : c.mjai_json);
        if (!c.outcome_probs.empty()) {
            oss << ",\"outcome\":[";
            for (size_t j = 0; j < c.outcome_probs.size(); ++j) {
                if (j) oss << ",";
                oss << fmt_float(c.outcome_probs[j]);
            }
            oss << "]";
        }
        oss << "}";
    }
    oss << "]";
    if (has_outcome) {
        oss << ",\"temperature\":" << fmt_float(temperature) << ",\"value_probs\":[";
        for (size_t i = 0; i < value_probs.size(); ++i) {
            if (i) oss << ",";
            oss << fmt_float(value_probs[i]);
        }
        oss << "]";
        oss << ",\"tile_danger\":{\"physical_tiles\":" << physical_tiles
            << ",\"opponents\":" << opponents
            << ",\"classes\":" << tile_danger_classes
            << ",\"probs\":[";
        for (size_t i = 0; i < tile_danger.size(); ++i) {
            if (i) oss << ",";
            oss << fmt_float(tile_danger[i]);
        }
        oss << "]}";
    }
    oss << "}";
    return oss.str();
}

MjaiSession::MjaiSession(std::shared_ptr<const MikiriModel> model, const SessionConfig& cfg)
    : MjaiProjector(model->riichi().players, cfg),
      model_(std::move(model)), runner_(model_), top_k_(cfg.top_k), ring_(runner_.new_ring()) {}

MjaiProjector::MjaiProjector(int32_t players, const ProjectionConfig& cfg) : cfg_(cfg) {
    if ((players != 3 && players != 4) || cfg_.seat < 0 || cfg_.seat >= players) {
        throw std::runtime_error("mikiri::riichi: viewer seat out of range for table");
    }
    weights_ = bot_weights(players, cfg.bot);
    state_ = initial_state(players);
}

RiichiTableState MjaiProjector::initial_state(int32_t P) const {
    RiichiTableState state;
    state.players = P;
    state.east_only = cfg_.east_only;
    state.live_wall = (P == 3) ? 55 : 70;
    for (int32_t s = 0; s < P; ++s) {
        state.seats[s].init_wind = s;
        state.seats[s].seat_wind = s;
        state.seats[s].score = (P == 3) ? 350 : 250;
        state.seats[s].reward = weights_;
    }
    return state;
}

void MjaiSession::reset_hand_context() {
    ring_.reset();
    pending_riichi_ = -1;
    source_position_ = 0;
    const uint8_t reset = 0xff;
    prefix_.update(&reset, 1);
    invalidate_distances();
}

const PrivateDistanceResult& MjaiProjector::ensure_distances() {
    if (!dist_valid_) {
        const SeatState& vs = state_.seats[cfg_.seat];
        int32_t h34[34] = {};
        vs.fill_hand34(h34);
        uint16_t melds[4] = {65535, 65535, 65535, 65535};
        for (int32_t m = 0; m < vs.meld_count; ++m) melds[m] = vs.melds[m].packed;
        cached_dist_ = compute_private_distances(
            h34, melds, vs.meld_count, vs.seat_wind, state_.round_wind, state_.is_3p(), vs.kita_count);
        dist_valid_ = true;
    }
    return cached_dist_;
}

void MjaiProjector::project_current(int16_t* out_cells, uint8_t* out_mask) {
    const auto& dist = ensure_distances();
    if (out_cells) project_actor_observation(state_, cfg_.seat, dist, out_cells);
    if (out_mask) compute_legal_mask(state_, cfg_.seat, dist, out_mask);
}

bool MjaiProjector::apply(const JsonValue& ev, bool& reset_ring) {
    bool emit_frame = false;
    apply_event_to_state(ev, state_, reset_ring, emit_frame);
    const auto& type = ev.at("type").as_string();
    if (reset_ring) {
        invalidate_distances();
    } else if (ev.has("actor") && !ev.at("actor").is_null() && ev.at("actor").as_i32() == cfg_.seat &&
               (type == "tsumo" || type == "dahai" || type == "chi" || type == "pon" ||
                type == "daiminkan" || type == "ankan" || type == "kakan" || type == "kita")) {
        invalidate_distances();
    }
    return emit_frame && !state_.viewer_hand_incomplete;
}

bool MjaiSession::apply_event_only(const JsonValue& ev) {
    bool reset = false;
    const bool emitted = apply(ev, reset);
    if (reset) reset_hand_context();
    const auto& type = ev.at("type").as_string();
    if (emitted || (type == "reach" && ev.at("actor").as_i32() == cfg_.seat)) pending_riichi_ = -1;
    record_event(ev, emitted);
    return emitted;
}

void MjaiProjector::apply_event_to_state(
    const JsonValue& ev, RiichiTableState& st, bool& reset_ring, bool& emit_frame
) const {
    reset_ring = false;
    emit_frame = false;
    const std::string& type = ev.at("type").as_string("mjai.type");
    const int32_t P = st.players;

    if (type == "start_game") {
        st = initial_state(P);
        reset_ring = true;
        return;
    }
    if (type == "end_game" || type == "end_kyoku") {
        return;
    }

    if (type == "start_kyoku") {
        reset_ring = true;
        st.round_wind = parse_wind_char(ev.at("bakaze").as_string("bakaze"));
        st.dealer = require_seat(ev.at("oya").as_i32("oya"), P, "oya");
        const int32_t kyoku = ev.at("kyoku").as_i32("kyoku");
        if (kyoku < 1) throw std::runtime_error("mikiri::riichi: kyoku must be >= 1");
        st.round_num = kyoku - 1;
        st.honba = std::max(0, ev.at("honba").as_i32("honba"));
        st.kyotaku = std::max(0, ev.at("kyotaku").as_i32("kyotaku"));
        st.live_wall = (P == 3) ? 55 : 70;
        st.phase = PHASE_TURN;
        st.focus = st.dealer;
        st.turn_kind = TURN_NONE;
        st.ended = END_NONE;
        st.is_haitei = false;
        st.first_turn_uninterrupted = true;
        st.next_tsumo_is_rinshan = false;
        st.last_draw = -1;
        st.claim_tile = -1;
        st.claim_from = -1;
        st.won_tile = -1;
        st.hide_pending_kan_dora = false;
        st.viewer_hand_incomplete = false;
        st.dora_count = 1;
        st.dora_indicators = {-1, -1, -1, -1, -1};
        st.dora_indicators[0] = parse_mjai_tile(ev.at("dora_marker").as_string("dora_marker"));

        const auto& scores = ev.at("scores").as_array("scores");
        const auto& tehais = ev.at("tehais").as_array("tehais");
        if (static_cast<int32_t>(scores.size()) < P || static_cast<int32_t>(tehais.size()) < P) {
            throw std::runtime_error("mikiri::riichi: scores/tehais length smaller than player count");
        }
        const int32_t first_dealer = ((st.dealer - (kyoku - 1)) % P + P) % P;
        for (int32_t s = 0; s < P; ++s) {
            SeatState& seat = st.seats[s];
            seat.init_wind = (s - first_dealer + P) % P;
            seat.seat_wind = (s - st.dealer + P) % P;
            seat.score = scores[static_cast<size_t>(s)].as_i32("scores[]") / 100;
            seat.riichi = false;
            seat.riichi_declared = false;
            seat.double_riichi = false;
            seat.double_riichi_pending = false;
            seat.ippatsu = false;
            seat.concealed = true;
            seat.furiten_by_discard = false;
            seat.furiten_by_pass = false;
            seat.nagashi_possible = true;
            seat.shown = false;
            seat.kita_count = 0;
            seat.hand37.fill(0);
            seat.meld_count = 0;
            for (auto& m : seat.melds) m = MeldRecord{};
            seat.river_count = 0;
            seat.passed.fill(false);
            seat.after_riichi.fill(false);
            seat.since_discard.fill(false);
            seat.reward = weights_;
            for (const auto& tv : tehais[static_cast<size_t>(s)].as_array("tehais[]")) {
                const int32_t t37 = parse_mjai_tile(tv.as_string("tehai"));
                if (t37 >= 0) {
                    ++seat.hand37[t37];
                } else if (s == cfg_.seat) {
                    st.viewer_hand_incomplete = true;
                }
            }
        }
        return;
    }

    if (type == "dora") {
        if (st.dora_count < 5) {
            st.dora_indicators[st.dora_count++] = parse_mjai_tile(ev.at("dora_marker").as_string("dora_marker"));
        }
        st.hide_pending_kan_dora = false;
        return;
    }

    if (type == "reach_accepted") {
        const int32_t actor = require_seat(ev.at("actor").as_i32("actor"), P, "actor");
        st.seats[actor].riichi = true;
        st.seats[actor].riichi_declared = false;
        st.seats[actor].double_riichi = st.seats[actor].double_riichi_pending;
        st.seats[actor].double_riichi_pending = false;
        st.seats[actor].ippatsu = true;
        st.seats[actor].score -= 10;
        ++st.kyotaku;
        return;
    }

    // Record viewer pass / temporary pass furiten when a claim window closes.
    if (st.phase == PHASE_CLAIM_DISCARD || st.phase == PHASE_CLAIM_AFTER_KAN ||
        st.phase == PHASE_CLAIM_AFTER_KITA) {
        const bool closing = (type == "tsumo" || type == "chi" || type == "pon" ||
                              type == "daiminkan" || type == "hora" || type == "ryukyoku");
        if (closing && st.claim_tile >= 0 && st.claim_from != cfg_.seat) {
            int32_t carried_prio = 0;
            int32_t event_actor = (ev.has("actor") && !ev.at("actor").is_null()) ? ev.at("actor").as_i32("actor") : -1;
            if (type == "hora") carried_prio = 3;
            else if (type == "pon" || type == "daiminkan") carried_prio = 2;
            else if (type == "chi") carried_prio = 1;

            const bool viewer_acted = (event_actor == cfg_.seat) &&
                (type == "hora" || type == "chi" || type == "pon" || type == "daiminkan");
            if (!viewer_acted) {
                const SeatState& vs = st.seats[cfg_.seat];
                int32_t h34[34] = {};
                vs.fill_hand34(h34);
                uint16_t melds[4] = {65535, 65535, 65535, 65535};
                for (int32_t m = 0; m < vs.meld_count; ++m) melds[m] = vs.melds[m].packed;
                const auto dist = compute_private_distances(
                    h34, melds, vs.meld_count, vs.seat_wind, st.round_wind, st.is_3p(), vs.kita_count);
                const int32_t best_prio = viewer_best_claim_priority(st, cfg_.seat, dist);
                const int32_t ct = tile37_to_type(st.claim_tile);
                if (best_prio == 3) {
                    st.seats[cfg_.seat].furiten_by_pass = true;
                }
                if (best_prio > 0 && best_prio >= carried_prio && ct >= 0 && type != "ryukyoku") {
                    st.seats[cfg_.seat].passed[ct] = true;
                }
            }
        }
    }

    if (type == "tsumo") {
        const int32_t actor = require_seat(ev.at("actor").as_i32("actor"), P, "actor");
        const int32_t t37 = parse_mjai_tile(ev.at("pai").as_string("pai"));
        const bool was_rinshan = st.next_tsumo_is_rinshan;
        if (st.phase == PHASE_CLAIM_AFTER_KITA || st.phase == PHASE_CLAIM_AFTER_KAN) {
            for (int32_t s = 0; s < P; ++s) st.seats[s].ippatsu = false;
            st.first_turn_uninterrupted = false;
        }
        if (st.live_wall > 0) --st.live_wall;
        st.is_haitei = !was_rinshan && (st.live_wall == 0);
        st.phase = PHASE_TURN;
        st.focus = actor;
        st.claim_tile = -1;
        st.claim_from = -1;
        st.hide_pending_kan_dora = false;
        st.last_draw = t37;
        if (actor == cfg_.seat) {
            if (t37 >= 0) {
                ++st.seats[actor].hand37[t37];
            } else {
                st.viewer_hand_incomplete = true;
            }
        }
        st.seats[actor].passed.fill(false);
        if (!st.seats[actor].riichi && !st.seats[actor].riichi_declared) {
            st.seats[actor].furiten_by_pass = false;
        }
        st.turn_kind = was_rinshan ? TURN_RINSHAN : TURN_DRAW;
        st.next_tsumo_is_rinshan = false;
        emit_frame = true;
        return;
    }

    if (type == "reach") {
        const int32_t actor = require_seat(ev.at("actor").as_i32("actor"), P, "actor");
        st.seats[actor].riichi_declared = true;
        st.seats[actor].double_riichi_pending = (st.first_turn_uninterrupted && st.seats[actor].river_count == 0);
        // Under atomic riichi, `reach` does NOT emit a separate decision frame; the subsequent dahai closes the turn.
        return;
    }

    if (type == "dahai") {
        const int32_t actor = require_seat(ev.at("actor").as_i32("actor"), P, "actor");
        const int32_t t37 = parse_mjai_tile(ev.at("pai").as_string("pai"));
        const bool tsumogiri = ev.at("tsumogiri").as_bool("tsumogiri");
        SeatState& seat = st.seats[actor];
        const int32_t tt = tile37_to_type(t37);
        if (actor == cfg_.seat) remove_tile_from_hand(seat, t37);
        const bool is_riichi_decl = seat.riichi_declared && !seat.riichi;
        if (seat.river_count < 32) {
            seat.river[seat.river_count++] = RiverEntry{t37, tsumogiri, is_riichi_decl, false};
        }
        if (tt >= 0 && !(tt >= 27 || tt % 9 == 0 || tt % 9 == 8)) {
            seat.nagashi_possible = false;
        }
        seat.ippatsu = false;
        seat.since_discard.fill(false);
        if (tt >= 0) {
            for (int32_t s = 0; s < P; ++s) {
                if (st.seats[s].riichi || st.seats[s].riichi_declared) {
                    st.seats[s].after_riichi[tt] = true;
                }
                if (s != actor) {
                    st.seats[s].since_discard[tt] = true;
                }
            }
        }
        if (seat.river_count >= 1 && actor == (st.dealer + P - 1) % P) {
            st.first_turn_uninterrupted = false;
        }
        st.phase = PHASE_CLAIM_DISCARD;
        st.focus = actor;
        st.claim_tile = t37;
        st.claim_from = actor;
        st.last_draw = -1;
        st.turn_kind = TURN_NONE;
        st.next_tsumo_is_rinshan = false;
        st.claim_viewer_was_furiten =
            st.seats[cfg_.seat].furiten_by_discard || st.seats[cfg_.seat].furiten_by_pass;
        if (actor == cfg_.seat) {
            int32_t h34[34] = {};
            seat.fill_hand34(h34);
            uint16_t melds[4] = {65535, 65535, 65535, 65535};
            for (int32_t m = 0; m < seat.meld_count; ++m) melds[m] = seat.melds[m].packed;
            const auto dist = compute_private_distances(
                h34, melds, seat.meld_count, seat.seat_wind, st.round_wind, st.is_3p(), seat.kita_count);
            update_discard_furiten(seat, dist);
        } else if (tt >= 0) {
            // Only mark furiten_by_pass immediately when viewer completes without a legal RON window
            // (e.g. no yaku); if a legal RON window is open, furiten_by_pass is set when passing it.
            const SeatState& vs = st.seats[cfg_.seat];
            int32_t h34[34] = {};
            vs.fill_hand34(h34);
            const uint64_t waits = compute_wait_mask(h34, st.is_3p());
            if ((waits >> tt) & 1ull) {
                uint16_t melds[4] = {65535, 65535, 65535, 65535};
                for (int32_t m = 0; m < vs.meld_count; ++m) melds[m] = vs.melds[m].packed;
                const auto dist = compute_private_distances(
                    h34, melds, vs.meld_count, vs.seat_wind, st.round_wind, st.is_3p(), vs.kita_count);
                if (viewer_best_claim_priority(st, cfg_.seat, dist) != 3) {
                    st.seats[cfg_.seat].furiten_by_pass = true;
                }
            }
        }
        emit_frame = true;
        return;
    }

    if (type == "chi" || type == "pon" || type == "daiminkan") {
        const int32_t actor = require_seat(ev.at("actor").as_i32("actor"), P, "actor");
        const int32_t target = require_seat(ev.at("target").as_i32("target"), P, "target");
        const int32_t t37 = parse_mjai_tile(ev.at("pai").as_string("pai"));
        if (t37 < 0) {
            throw std::runtime_error("mikiri::riichi: call pai must be a known tile");
        }
        const auto& consumed = ev.at("consumed").as_array("consumed");
        const size_t expected_consumed = (type == "daiminkan") ? 3u : 2u;
        if (consumed.size() != expected_consumed) {
            throw std::runtime_error("mikiri::riichi: invalid consumed tile count for " + type);
        }
        std::array<int32_t, 3> consumed_t37{};
        const int32_t target_type = tile37_to_type(t37);
        bool has_red = tile37_is_red(t37);
        int32_t min_type = target_type;
        int32_t max_type = target_type;
        for (size_t ci = 0; ci < consumed.size(); ++ci) {
            const int32_t c37 = parse_mjai_tile(consumed[ci].as_string("consumed[]"));
            if (c37 < 0) {
                throw std::runtime_error("mikiri::riichi: consumed call tile must be known");
            }
            consumed_t37[ci] = c37;
            has_red |= tile37_is_red(c37);
            const int32_t ct = tile37_to_type(c37);
            min_type = std::min(min_type, ct);
            max_type = std::max(max_type, ct);
        }
        if (type == "chi") {
            const int32_t c0 = tile37_to_type(consumed_t37[0]);
            const int32_t c1 = tile37_to_type(consumed_t37[1]);
            const bool valid_seq =
                min_type >= 0 && max_type < 27 && (min_type / 9 == max_type / 9) &&
                (max_type - min_type == 2) && (c0 != c1) && (c0 != target_type) && (c1 != target_type);
            if (!valid_seq) {
                throw std::runtime_error("mikiri::riichi: chi tiles must form a valid consecutive suit sequence");
            }
        } else {
            for (size_t ci = 0; ci < consumed.size(); ++ci) {
                if (tile37_to_type(consumed_t37[ci]) != target_type) {
                    throw std::runtime_error("mikiri::riichi: " + type + " tiles must share the same tile type");
                }
            }
        }

        st.first_turn_uninterrupted = false;
        for (int32_t s = 0; s < P; ++s) st.seats[s].ippatsu = false;

        // Mark discarded tile in target's river as called away.
        SeatState& tseat = st.seats[target];
        if (tseat.river_count > 0) {
            tseat.river[tseat.river_count - 1].called_away = true;
            tseat.nagashi_possible = false;
        }

        SeatState& seat = st.seats[actor];
        seat.concealed = false;
        if (!seat.riichi && !seat.riichi_declared) {
            seat.furiten_by_pass = false;
        }
        if (actor == cfg_.seat) {
            for (size_t ci = 0; ci < consumed.size(); ++ci) {
                remove_tile_from_hand(seat, consumed_t37[ci]);
            }
        }
        if (seat.meld_count < 4) {
            MeldRecord& mr = seat.melds[seat.meld_count++];
            mr.active = true;
            mr.target_type = target_type;
            mr.target_is_red = tile37_is_red(t37);
            mr.contains_red = has_red;
            mr.from_relative = (target - actor + P) % P;
            if (type == "chi") {
                mr.is_chi = true;
                mr.chi_low_type = min_type;
                const int32_t offset = mr.target_type - min_type;  // 0=low, 1=mid, 2=high
                const int32_t m_act = 78 + offset * 2 + (has_red ? 1 : 0);
                mr.packed = pack_meld(m_act, mr.target_type, mr.from_relative);
            } else if (type == "pon") {
                mr.is_pon = true;
                mr.packed = pack_meld(has_red ? 76 : 75, mr.target_type, mr.from_relative);
            } else {
                mr.is_kan = true;
                mr.packed = pack_meld(77, mr.target_type, mr.from_relative);
            }
        }
        st.claim_tile = -1;
        st.claim_from = -1;
        st.last_draw = -1;
        st.focus = actor;
        if (type == "daiminkan") {
            st.phase = PHASE_TURN;
            st.turn_kind = TURN_NONE;
            st.next_tsumo_is_rinshan = true;
            // Rinshan tsumo follows immediately.
        } else {
            st.phase = PHASE_TURN;
            st.turn_kind = TURN_CALL;
            st.next_tsumo_is_rinshan = false;
            emit_frame = true;
        }
        return;
    }

    if (type == "ankan" || type == "kakan") {
        const int32_t actor = require_seat(ev.at("actor").as_i32("actor"), P, "actor");
        int32_t k_t37 = -1;
        bool has_red = false;
        std::array<int32_t, 4> ankan_t37{};
        if (type == "ankan") {
            const auto& consumed = ev.at("consumed").as_array("consumed");
            if (consumed.size() != 4u) {
                throw std::runtime_error("mikiri::riichi: ankan requires 4 consumed tiles");
            }
            int32_t first_tt = -1;
            for (size_t ci = 0; ci < 4u; ++ci) {
                const int32_t c37 = parse_mjai_tile(consumed[ci].as_string("consumed[]"));
                if (c37 < 0) {
                    throw std::runtime_error("mikiri::riichi: ankan consumed tile must be known");
                }
                const int32_t ct = tile37_to_type(c37);
                if (ci == 0) first_tt = ct;
                else if (ct != first_tt) {
                    throw std::runtime_error("mikiri::riichi: ankan tiles must share the same tile type");
                }
                ankan_t37[ci] = c37;
                k_t37 = c37;
                has_red |= tile37_is_red(c37);
            }
        } else {
            k_t37 = parse_mjai_tile(ev.at("pai").as_string("pai"));
            if (k_t37 < 0) {
                throw std::runtime_error("mikiri::riichi: kakan pai must be a known tile");
            }
        }

        SeatState& seat = st.seats[actor];
        const int32_t tt = tile37_to_type(k_t37);
        if (type == "ankan") {
            if (actor == cfg_.seat) {
                for (int32_t c37 : ankan_t37) remove_tile_from_hand(seat, c37);
            }
            if (seat.meld_count < 4) {
                MeldRecord& mr = seat.melds[seat.meld_count++];
                mr.active = true;
                mr.is_kan = true;
                mr.is_closed_kan = true;
                mr.contains_red = has_red;
                mr.target_type = tt;
                mr.from_relative = 0;
                mr.packed = pack_meld(37 + tt, tt, 0);
            }
        } else {
            if (actor == cfg_.seat) remove_tile_from_hand(seat, k_t37);
            for (int32_t m = 0; m < seat.meld_count; ++m) {
                MeldRecord& mr = seat.melds[m];
                if (mr.active && mr.is_pon && mr.target_type == tt) {
                    const bool pon_had_hand_red = mr.contains_red && !mr.target_is_red;
                    mr.is_pon = false;
                    mr.is_kan = true;
                    mr.is_added_kan = true;
                    mr.hand_red = pon_had_hand_red || tile37_is_red(k_t37);
                    mr.contains_red |= tile37_is_red(k_t37);
                    mr.packed = pack_meld(37 + tt, tt, mr.from_relative);
                    break;
                }
            }
        }
        st.phase = PHASE_CLAIM_AFTER_KAN;
        st.focus = actor;
        st.claim_tile = k_t37;
        st.claim_from = actor;
        st.last_draw = -1;
        st.turn_kind = TURN_NONE;
        st.next_tsumo_is_rinshan = true;
        st.claim_viewer_was_furiten =
            st.seats[cfg_.seat].furiten_by_discard || st.seats[cfg_.seat].furiten_by_pass;
        emit_frame = true;
        return;
    }

    if (type == "kita") {
        const int32_t actor = require_seat(ev.at("actor").as_i32("actor"), P, "actor");
        SeatState& seat = st.seats[actor];
        ++seat.kita_count;
        if (actor == cfg_.seat) remove_tile_from_hand(seat, 30);
        for (int32_t s = 0; s < P; ++s) {
            if (s != actor) {
                if (st.seats[s].riichi || st.seats[s].riichi_declared) {
                    st.seats[s].after_riichi[30] = true;
                }
                st.seats[s].since_discard[30] = true;
            }
        }
        st.phase = PHASE_CLAIM_AFTER_KITA;
        st.focus = actor;
        st.claim_tile = 30;
        st.claim_from = actor;
        st.last_draw = -1;
        st.turn_kind = TURN_NONE;
        st.next_tsumo_is_rinshan = true;
        st.claim_viewer_was_furiten =
            st.seats[cfg_.seat].furiten_by_discard || st.seats[cfg_.seat].furiten_by_pass;
        if (actor != cfg_.seat) {
            const SeatState& vs = st.seats[cfg_.seat];
            int32_t h34[34] = {};
            vs.fill_hand34(h34);
            const uint64_t waits = compute_wait_mask(h34, true);
            if ((waits >> 30) & 1ull) {
                uint16_t melds[4] = {65535, 65535, 65535, 65535};
                for (int32_t m = 0; m < vs.meld_count; ++m) melds[m] = vs.melds[m].packed;
                const auto dist = compute_private_distances(
                    h34, melds, vs.meld_count, vs.seat_wind, st.round_wind, true, vs.kita_count);
                if (viewer_best_claim_priority(st, cfg_.seat, dist) != 3) {
                    st.seats[cfg_.seat].furiten_by_pass = true;
                }
            }
        }
        emit_frame = true;
        return;
    }

    if (type == "hora") {
        const int32_t actor = require_seat(ev.at("actor").as_i32("actor"), P, "actor");
        const int32_t target = require_seat(ev.at("target").as_i32("target"), P, "target");
        st.phase = PHASE_HAND_END;
        st.ended = (actor == target) ? END_TSUMO : END_RON;
        st.focus = st.dealer;
        st.turn_kind = TURN_NONE;
        const int32_t fallback_won = (actor == target) ? st.last_draw
                                                       : (st.claim_tile >= 0 ? st.claim_tile : st.won_tile);
        st.won_tile = ev.has("pai") ? parse_mjai_tile(ev.at("pai").as_string("pai")) : fallback_won;
        st.claim_tile = -1;
        st.claim_from = -1;
        st.kyotaku = 0;
        apply_terminal_settlement(ev, st);
        if (actor == cfg_.seat) {
            st.seats[actor].shown = true;
        }
        if (ev.has("tehai") && ev.at("tehai").is_array()) {
            const auto& arr = ev.at("tehai").as_array("tehai");
            bool any_known = false;
            int32_t known_count = 0;
            std::array<int32_t, 37> h{};
            for (const auto& tv : arr) {
                const int32_t t37 = parse_mjai_tile(tv.as_string("tehai"));
                if (t37 >= 0) {
                    ++h[t37];
                    ++known_count;
                    any_known = true;
                }
            }
            if (any_known) {
                const int32_t expected_without_won = 13 - 3 * st.seats[actor].meld_count;
                if (actor == target && st.won_tile >= 0 && known_count == expected_without_won) {
                    ++h[st.won_tile];
                }
                if (actor != cfg_.seat) {
                    st.seats[actor].hand37 = h;
                }
                st.seats[actor].shown = true;
            }
        }
        if (ev.has("tehais") && ev.at("tehais").is_array()) {
            const auto& th = ev.at("tehais").as_array("tehais");
            if (static_cast<int32_t>(th.size()) >= P) {
                for (int32_t s = 0; s < P; ++s) {
                    if (!th[static_cast<size_t>(s)].is_array()) continue;
                    const auto& arr = th[static_cast<size_t>(s)].as_array("tehais[]");
                    bool any_known = false;
                    std::array<int32_t, 37> h{};
                    for (const auto& tv : arr) {
                        const int32_t t37 = parse_mjai_tile(tv.as_string("tehai"));
                        if (t37 >= 0) { ++h[t37]; any_known = true; }
                    }
                    if (any_known) {
                        st.seats[s].hand37 = h;
                        st.seats[s].shown = true;
                    }
                }
            }
        }
        emit_frame = true;
        return;
    }

    if (type == "ryukyoku") {
        st.phase = PHASE_HAND_END;
        st.ended = ev.has("reason") ? parse_ryukyoku_reason(ev.at("reason").as_string("reason")) : END_EXHAUSTIVE;
        st.focus = st.dealer;
        st.turn_kind = TURN_NONE;
        st.claim_tile = -1;
        st.claim_from = -1;
        apply_terminal_settlement(ev, st);
        if (ev.has("tehais") && ev.at("tehais").is_array()) {
            const auto& th = ev.at("tehais").as_array("tehais");
            if (static_cast<int32_t>(th.size()) >= P) {
                for (int32_t s = 0; s < P; ++s) {
                    if (!th[static_cast<size_t>(s)].is_array()) continue;
                    const auto& arr = th[static_cast<size_t>(s)].as_array("tehais[]");
                    bool any_known = false;
                    std::array<int32_t, 37> h{};
                    for (const auto& tv : arr) {
                        const int32_t t37 = parse_mjai_tile(tv.as_string("tehai"));
                        if (t37 >= 0) { ++h[t37]; any_known = true; }
                    }
                    if (any_known) {
                        st.seats[s].hand37 = h;
                        st.seats[s].shown = true;
                    }
                }
            }
        }
        emit_frame = true;
        return;
    }
}

std::string MjaiSession::action_to_label(int32_t action_id, const RiichiTableState& st) const {
    const bool is_3p = st.is_3p();
    const int32_t F = st.tile_families();
    const int32_t gbase = st.tile_keys() * F;
    if (action_id >= gbase) {
        constexpr const char* GLOBALS[4] = {"pass", "kyuushu", "dummy", "noop"};
        return GLOBALS[action_id - gbase];
    }
    const int32_t row = action_id / F;
    const int32_t fam = action_id % F;
    const int32_t tt = row_to_tile_type(row, is_3p);
    const std::string t_ord = format_mjai_tile(tt);
    const int32_t rid = tile_type_red_id(tt);
    const std::string t_red = (rid >= 0) ? format_mjai_tile(rid) : t_ord;
    switch (fam) {
        case 0: return "dahai " + t_ord + " (tedashi)";
        case 1: return "dahai " + t_red + " (tedashi)";
        case 2: return "dahai " + t_ord + " (tsumogiri)";
        case 3: return "dahai " + t_red + " (tsumogiri)";
        case 4: return "reach+dahai " + t_ord + " (tedashi)";
        case 5: return "reach+dahai " + t_red + " (tedashi)";
        case 6: return "reach+dahai " + t_ord + " (tsumogiri)";
        case 7: return "reach+dahai " + t_red + " (tsumogiri)";
        case 8: return "kan " + t_ord;
        case 9: return "tsumo " + t_ord;
        case 10: return "ron " + t_ord;
        case 11: return "pon " + t_ord;
        case 12: return "pon " + t_ord + " (red)";
        case 13: return "daiminkan " + t_ord;
        case 14: return is_3p ? "kita N" : ("chi_low " + t_ord);
        case 15: return "chi_mid " + t_ord;
        case 16: return "chi_high " + t_ord;
        case 17: return "chi_low " + t_ord + " (red)";
        case 18: return "chi_mid " + t_ord + " (red)";
        case 19: return "chi_high " + t_ord + " (red)";
        default: return "unknown";
    }
}

std::string MjaiProjector::action_to_mjai_json(int32_t action_id, const RiichiTableState& st, bool for_live_reply) const {
    const bool is_3p = st.is_3p();
    const int32_t F = st.tile_families();
    const int32_t gbase = st.tile_keys() * F;
    const int32_t seat = cfg_.seat;
    const SeatState& vs = st.seats[seat];

    if (action_id == gbase + 0) return "{\"type\":\"none\"}";
    if (action_id == gbase + 1) return "{\"type\":\"ryukyoku\",\"actor\":" + std::to_string(seat) + ",\"reason\":\"kyuushu\"}";
    if (action_id >= gbase) return "";

    const int32_t row = action_id / F;
    const int32_t fam = action_id % F;
    const int32_t tt = row_to_tile_type(row, is_3p);
    const int32_t rid = tile_type_red_id(tt);

    if (fam >= 4 && fam <= 7) {
        if (for_live_reply) {
            return "{\"type\":\"reach\",\"actor\":" + std::to_string(seat) + "}";
        }
        const bool red = (fam == 5 || fam == 7);
        const bool tsumogiri = (fam == 6 || fam == 7);
        const int32_t t37 = (red && rid >= 0) ? rid : tt;
        return "{\"type\":\"reach_dahai\",\"actor\":" + std::to_string(seat) +
               ",\"pai\":" + json_escape(format_mjai_tile(t37)) +
               ",\"tsumogiri\":" + (tsumogiri ? "true" : "false") + "}";
    }
    if (fam <= 3) {
        const bool red = (fam == 1 || fam == 3);
        const bool tsumogiri = (fam == 2 || fam == 3);
        const int32_t t37 = (red && rid >= 0) ? rid : tt;
        return "{\"type\":\"dahai\",\"actor\":" + std::to_string(seat) +
               ",\"pai\":" + json_escape(format_mjai_tile(t37)) +
               ",\"tsumogiri\":" + (tsumogiri ? "true" : "false") + "}";
    }
    if (fam == 8) {
        // Check if added kan or closed kan.
        for (int32_t m = 0; m < vs.meld_count; ++m) {
            if (vs.melds[m].active && vs.melds[m].is_pon && vs.melds[m].target_type == tt) {
                const int32_t t37 = (rid >= 0 && vs.hand37[rid] > 0) ? rid : tt;
                const std::string c0 =
                    (vs.melds[m].contains_red && rid >= 0) ? format_mjai_tile(rid) : format_mjai_tile(tt);
                const std::string c_ord = format_mjai_tile(tt);
                return "{\"type\":\"kakan\",\"actor\":" + std::to_string(seat) +
                       ",\"pai\":" + json_escape(format_mjai_tile(t37)) +
                       ",\"consumed\":[" + json_escape(c0) + "," + json_escape(c_ord) + "," + json_escape(c_ord) + "]}";
            }
        }
        std::ostringstream oss;
        oss << "{\"type\":\"ankan\",\"actor\":" << seat << ",\"consumed\":[";
        int32_t emitted = 0;
        if (rid >= 0 && vs.hand37[rid] > 0) {
            oss << json_escape(format_mjai_tile(rid));
            ++emitted;
        }
        while (emitted < 4) {
            if (emitted) oss << ",";
            oss << json_escape(format_mjai_tile(tt));
            ++emitted;
        }
        oss << "]}";
        return oss.str();
    }
    if (fam == 9) {
        return "{\"type\":\"hora\",\"actor\":" + std::to_string(seat) +
               ",\"target\":" + std::to_string(seat) +
               ",\"pai\":" + json_escape(format_mjai_tile(st.last_draw)) + "}";
    }
    if (fam == 10) {
        return "{\"type\":\"hora\",\"actor\":" + std::to_string(seat) +
               ",\"target\":" + std::to_string(st.claim_from) +
               ",\"pai\":" + json_escape(format_mjai_tile(st.claim_tile)) + "}";
    }
    if (fam == 11 || fam == 12) {
        const std::string c0 = (fam == 12 && rid >= 0) ? format_mjai_tile(rid) : format_mjai_tile(tt);
        const std::string c1 = format_mjai_tile(tt);
        return "{\"type\":\"pon\",\"actor\":" + std::to_string(seat) +
               ",\"target\":" + std::to_string(st.claim_from) +
               ",\"pai\":" + json_escape(format_mjai_tile(st.claim_tile)) +
               ",\"consumed\":[" + json_escape(c0) + "," + json_escape(c1) + "]}";
    }
    if (fam == 13) {
        std::ostringstream oss;
        oss << "{\"type\":\"daiminkan\",\"actor\":" << seat
            << ",\"target\":" << st.claim_from
            << ",\"pai\":" << json_escape(format_mjai_tile(st.claim_tile)) << ",\"consumed\":[";
        int32_t emitted = 0;
        if (rid >= 0 && vs.hand37[rid] > 0) { oss << json_escape(format_mjai_tile(rid)); ++emitted; }
        while (emitted < 3) {
            if (emitted) oss << ",";
            oss << json_escape(format_mjai_tile(tt));
            ++emitted;
        }
        oss << "]}";
        return oss.str();
    }
    if (is_3p && fam == 14) {
        return "{\"type\":\"kita\",\"actor\":" + std::to_string(seat) + ",\"pai\":\"N\"}";
    }
    if (!is_3p && fam >= 14 && fam <= 19) {
        const bool use_red = (fam >= 17);
        const int32_t pos = (fam - 14) % 3;  // 0=low, 1=mid, 2=high
        const int32_t low_t = tt - pos;
        int32_t c_types[2];
        int32_t ci = 0;
        for (int32_t off = 0; off < 3; ++off) {
            if (low_t + off != tt) c_types[ci++] = low_t + off;
        }
        auto pick_tile = [&](int32_t ct) {
            const int32_t cr = tile_type_red_id(ct);
            if (use_red && cr >= 0 && vs.hand37[cr] > 0) return format_mjai_tile(cr);
            return format_mjai_tile(ct);
        };
        return "{\"type\":\"chi\",\"actor\":" + std::to_string(seat) +
               ",\"target\":" + std::to_string(st.claim_from) +
               ",\"pai\":" + json_escape(format_mjai_tile(st.claim_tile)) +
               ",\"consumed\":[" + json_escape(pick_tile(c_types[0])) + "," + json_escape(pick_tile(c_types[1])) + "]}";
    }
    return "{\"type\":\"none\"}";
}

std::string MjaiProjector::decision_json(const uint8_t* mask) const {
    std::string result = "{\"held\":[";
    bool first = true;
    for (int32_t tile = 0; tile < 37; ++tile) {
        if (state_.seats[cfg_.seat].hand37[tile] > 0) {
            if (!first) result += ',';
            result += std::to_string(tile);
            first = false;
        }
    }
    result += "],\"actions\":[";
    first = true;
    for (int32_t id = 0; id < state_.actions(); ++id) {
        if (!mask[id]) continue;
        const auto event = action_to_mjai_json(id, state_, false);
        if (event.empty()) continue;
        if (!first) result += ',';
        result += "[" + std::to_string(id) + "," + event + "]";
        first = false;
    }
    return result + "]}";
}

SessionStepResult MjaiSession::build_result_from_forward(
    const ForwardResult& fwd,
    const RiichiTableState& st,
    const uint8_t* mask,
    int32_t frames_consumed,
    bool is_live_write,
    int32_t* pending_out
) const {
    SessionStepResult res;
    res.frames_consumed = frames_consumed;
    const int32_t A = st.actions();
    const int32_t NOOP_ID = A - 1;
    const size_t last_off = static_cast<size_t>(fwd.frames - 1) * A;

    if (fwd.has_outcome) {
        res.has_outcome = true;
        const size_t bins = static_cast<size_t>(model_->outcome().value_bins);
        res.value_probs.assign(fwd.outcome_value_probs.end() - bins, fwd.outcome_value_probs.end());
        res.temperature = fwd.outcome_temperature.back();
        res.physical_tiles = fwd.physical_tiles;
        res.opponents = fwd.opponents;
        res.tile_danger_classes = fwd.tile_danger_classes;
        const size_t td_stride = static_cast<size_t>(fwd.physical_tiles) * fwd.opponents * fwd.tile_danger_classes;
        const size_t td_off = static_cast<size_t>(fwd.frames - 1) * td_stride;
        res.tile_danger.assign(
            fwd.outcome_tile_danger.begin() + static_cast<ptrdiff_t>(td_off),
            fwd.outcome_tile_danger.begin() + static_cast<ptrdiff_t>(td_off + td_stride)
        );
    }

    if (mask[NOOP_ID]) {
        res.acted = false;
        return res;
    }

    // Collect and rank legal candidates by probability descending.
    std::vector<int32_t> legal_ids;
    for (int32_t a = 0; a < A; ++a) {
        if (mask[a]) legal_ids.push_back(a);
    }
    if (legal_ids.empty()) {
        res.acted = false;
        return res;
    }
    std::sort(legal_ids.begin(), legal_ids.end(), [&](int32_t a, int32_t b) {
        return fwd.probabilities[last_off + static_cast<size_t>(a)] >
               fwd.probabilities[last_off + static_cast<size_t>(b)];
    });

    res.acted = true;
    res.chosen_action = legal_ids.front();
    res.reply_mjai_json = action_to_mjai_json(res.chosen_action, st, true);

    // If the policy picked an atomic riichi discard, cache the chosen discard for the immediate MJAI follow-up.
    const int32_t F = st.tile_families();
    if (is_live_write && pending_out && res.chosen_action < st.tile_keys() * F) {
        const int32_t fam = res.chosen_action % F;
        if (fam >= 4 && fam <= 7) {
            *pending_out = res.chosen_action;
        }
    }

    const size_t k_lim = std::min<size_t>(legal_ids.size(), static_cast<size_t>(std::max(1, top_k_)));
    res.top_k.reserve(k_lim);
    for (size_t i = 0; i < k_lim; ++i) {
        const int32_t aid = legal_ids[i];
        ActionCandidate cand;
        cand.action_id = aid;
        cand.probability = fwd.probabilities[last_off + static_cast<size_t>(aid)];
        cand.logit = fwd.logits[last_off + static_cast<size_t>(aid)];
        cand.label = action_to_label(aid, st);
        cand.mjai_json = action_to_mjai_json(aid, st, false);
        if (fwd.has_outcome) {
            const size_t c_e = static_cast<size_t>(fwd.ending_classes);
            const size_t base = (last_off + static_cast<size_t>(aid)) * c_e;
            cand.outcome_probs.assign(
                fwd.outcome_action_probs.begin() + static_cast<ptrdiff_t>(base),
                fwd.outcome_action_probs.begin() + static_cast<ptrdiff_t>(base + c_e)
            );
        }
        res.top_k.push_back(std::move(cand));
    }
    return res;
}

SessionStepResult MjaiSession::feed_json(std::string_view mjai_json, bool with_outcome) {
    require_current_ring();
    JsonValue parsed = parse_json(mjai_json);
    std::vector<const JsonValue*> events;
    if (parsed.is_array()) {
        for (const auto& item : parsed.as_array("events")) events.push_back(&item);
    } else if (parsed.is_object()) {
        events.push_back(&parsed);
    } else {
        throw std::runtime_error("mikiri::riichi: expected MJAI JSON object or array");
    }

    const int32_t K = state_.keys();
    const int32_t S = state_.slots();
    const int32_t A = state_.actions();

    std::vector<int16_t> chunk_cells;
    std::vector<uint8_t> chunk_masks;
    int32_t chunk_frames = 0;
    ForwardResult last_fwd;
    std::vector<uint8_t> last_mask(static_cast<size_t>(A), 0);
    int32_t total_frames = 0;
    bool has_active_frame = false;

    auto flush_chunk = [&]() {
        if (chunk_frames == 0) return;
        runner_.advance(ring_, chunk_cells.data(), chunk_masks.data(), chunk_frames, with_outcome, ws_, last_fwd);
        std::memcpy(last_mask.data(), chunk_masks.data() + static_cast<size_t>(chunk_frames - 1) * A, static_cast<size_t>(A));
        total_frames += chunk_frames;
        has_active_frame = true;
        chunk_cells.clear();
        chunk_masks.clear();
        chunk_frames = 0;
    };

    for (size_t ei = 0; ei < events.size(); ++ei) {
        const JsonValue* ev = events[ei];
        const bool is_last_ev = (ei + 1 == events.size());
        const auto& type = ev->at("type").as_string("type");
        if (type == "start_game" || type == "start_kyoku") {
            flush_chunk();
            has_active_frame = false;
        }
        if (pending_riichi_ >= 0 && type == "reach") {
            flush_chunk();
            SessionStepResult cached;
            if (consume_pending_riichi(*ev, total_frames, cached)) {
                if (is_last_ev) return cached;
                continue;
            }
        }
        if (apply_event_only(*ev)) {
            const auto& dist = ensure_distances();
            const size_t c_off = chunk_cells.size();
            const size_t m_off = chunk_masks.size();
            chunk_cells.resize(c_off + static_cast<size_t>(K) * S);
            chunk_masks.resize(m_off + static_cast<size_t>(A));
            project_actor_observation(state_, cfg_.seat, dist, chunk_cells.data() + c_off);
            compute_legal_mask(state_, cfg_.seat, dist, chunk_masks.data() + m_off);
            ++chunk_frames;
        }
    }

    flush_chunk();
    if (!has_active_frame) {
        SessionStepResult idle;
        idle.frames_consumed = total_frames;
        return idle;
    }
    return build_result_from_forward(last_fwd, state_, last_mask.data(), total_frames, true, &pending_riichi_);
}

SessionStepResult MjaiSession::probe_json(std::string_view mjai_json, bool with_outcome) const {
    require_current_ring();
    JsonValue parsed = parse_json(mjai_json);
    std::vector<const JsonValue*> events;
    if (parsed.is_array()) {
        for (const auto& item : parsed.as_array("events")) events.push_back(&item);
    } else if (parsed.is_object()) {
        events.push_back(&parsed);
    } else {
        throw std::runtime_error("mikiri::riichi: expected MJAI JSON object or array");
    }

    RiichiTableState branch = state_;
    const int32_t K = branch.keys();
    const int32_t S = branch.slots();
    const int32_t A = branch.actions();

    std::vector<int16_t> cells;
    std::vector<uint8_t> masks;
    int32_t frames = 0;

    for (const JsonValue* ev : events) {
        bool reset_ring = false, emit_frame = false;
        apply_event_to_state(*ev, branch, reset_ring, emit_frame);
        if (reset_ring) {
            throw std::runtime_error("mikiri::riichi: probe_json cannot cross start_kyoku/start_game boundaries");
        }
        if (emit_frame && !branch.viewer_hand_incomplete) {
            const SeatState& vs = branch.seats[cfg_.seat];
            int32_t h34[34] = {};
            vs.fill_hand34(h34);
            uint16_t melds[4] = {65535, 65535, 65535, 65535};
            for (int32_t m = 0; m < vs.meld_count; ++m) melds[m] = vs.melds[m].packed;
            auto dist = compute_private_distances(h34, melds, vs.meld_count, vs.seat_wind, branch.round_wind, branch.is_3p(), vs.kita_count);
            const size_t c_off = cells.size();
            const size_t m_off = masks.size();
            cells.resize(c_off + static_cast<size_t>(K) * S);
            masks.resize(m_off + static_cast<size_t>(A));
            project_actor_observation(branch, cfg_.seat, dist, cells.data() + c_off);
            compute_legal_mask(branch, cfg_.seat, dist, masks.data() + m_off);
            ++frames;
        }
    }
    if (frames == 0) return SessionStepResult{};

    Workspace local_ws;
    ForwardResult fwd;
    runner_.probe(ring_, cells.data(), masks.data(), frames, with_outcome, local_ws, fwd);
    return build_result_from_forward(
        fwd, branch, masks.data() + static_cast<size_t>(frames - 1) * A, frames, false, nullptr);
}

bool MjaiSession::consume_pending_riichi_json(
    std::string_view mjai_event_json, int32_t frames_consumed, SessionStepResult& out
) {
    if (pending_riichi_ < 0) return false;
    return consume_pending_riichi(parse_json(mjai_event_json), frames_consumed, out);
}

bool MjaiSession::consume_pending_riichi(const JsonValue& ev, int32_t frames_consumed, SessionStepResult& out) {
    if (!ev.is_object() || ev.at("type").as_string("type") != "reach" ||
        ev.at("actor").as_i32("actor") != cfg_.seat) return false;
    const int32_t chosen = pending_riichi_;
    apply_event_only(ev);
    out = SessionStepResult{};
    out.acted = true;
    out.frames_consumed = frames_consumed;
    out.chosen_action = chosen;
    // The four riichi discard families immediately follow the four ordinary ones.
    out.reply_mjai_json = action_to_mjai_json(chosen - 4, state_, true);
    return true;
}

void MjaiSession::project_probe_branch(
    std::string_view mjai_json,
    int32_t max_frames,
    int16_t* out_cells,
    uint8_t* out_masks,
    int32_t& out_frames,
    bool& out_reset_ring
) const {
    JsonValue parsed = parse_json(mjai_json);
    std::vector<const JsonValue*> events;
    if (parsed.is_array()) {
        for (const auto& item : parsed.as_array("events")) events.push_back(&item);
    } else if (parsed.is_object()) {
        events.push_back(&parsed);
    } else {
        throw std::runtime_error("mikiri::riichi: expected MJAI JSON object or array");
    }

    RiichiTableState branch = state_;
    const int32_t K = branch.keys();
    const int32_t S = branch.slots();
    const int32_t A = branch.actions();

    int32_t frames = 0;
    out_reset_ring = false;
    for (const JsonValue* ev : events) {
        bool reset_ring = false, emit_frame = false;
        apply_event_to_state(*ev, branch, reset_ring, emit_frame);
        if (reset_ring) {
            throw std::runtime_error("mikiri::riichi: probe_json cannot cross start_kyoku/start_game boundaries");
        }
        if (emit_frame && !branch.viewer_hand_incomplete) {
            if (frames >= max_frames) {
                throw std::runtime_error("mikiri::riichi: probe branch exceeded max_frames buffer capacity");
            }
            const SeatState& vs = branch.seats[cfg_.seat];
            int32_t h34[34] = {};
            vs.fill_hand34(h34);
            uint16_t melds[4] = {65535, 65535, 65535, 65535};
            for (int32_t m = 0; m < vs.meld_count; ++m) melds[m] = vs.melds[m].packed;
            auto dist = compute_private_distances(h34, melds, vs.meld_count, vs.seat_wind, branch.round_wind, branch.is_3p(), vs.kita_count);
            if (out_cells) {
                project_actor_observation(branch, cfg_.seat, dist, out_cells + static_cast<size_t>(frames) * K * S);
            }
            if (out_masks) {
                compute_legal_mask(branch, cfg_.seat, dist, out_masks + static_cast<size_t>(frames) * A);
            }
            ++frames;
        }
    }
    out_frames = frames;
}

SessionStepResult MjaiSession::format_external_result(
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
) {
    if (!logits || !probabilities || !legal_mask) {
        throw std::runtime_error("mikiri::riichi: null logits/probabilities/legal_mask in format_external_result");
    }
    const int32_t A = state_.actions();
    ForwardResult fwd;
    fwd.frames = 1;
    fwd.actions = A;
    fwd.logits.assign(logits, logits + A);
    fwd.probabilities.assign(probabilities, probabilities + A);
    if (outcome_action_probs || outcome_tile_danger || outcome_value_probs || outcome_temperature) {
        if (!outcome_action_probs || !outcome_tile_danger || !outcome_value_probs || !outcome_temperature) {
            throw std::runtime_error("mikiri::riichi: all four outcome heads must be provided");
        }
        if (!model_->has_outcome()) {
            throw std::runtime_error("mikiri::riichi: model has no outcome decoder");
        }
        const auto& oc = model_->outcome();
        const auto& rc = model_->riichi();
        fwd.has_outcome = true;
        fwd.ending_classes = oc.ending_classes;
        fwd.physical_tiles = rc.physical_tiles;
        fwd.opponents = oc.opponents;
        fwd.tile_danger_classes = oc.tile_danger_classes;
        const size_t oa_elems = static_cast<size_t>(A) * static_cast<size_t>(oc.ending_classes);
        const size_t td_elems = static_cast<size_t>(rc.physical_tiles) *
                                static_cast<size_t>(oc.opponents) *
                                static_cast<size_t>(oc.tile_danger_classes);
        fwd.outcome_value_probs.assign(outcome_value_probs, outcome_value_probs + oc.value_bins);
        fwd.outcome_temperature.assign(1, *outcome_temperature);
        fwd.outcome_action_probs.assign(outcome_action_probs, outcome_action_probs + oa_elems);
        fwd.outcome_tile_danger.assign(outcome_tile_danger, outcome_tile_danger + td_elems);
    }

    if (!is_live_write && !probe_events_json.empty()) {
        JsonValue parsed = parse_json(probe_events_json);
        RiichiTableState branch = state_;
        auto apply_one = [&](const JsonValue& ev) {
            bool reset_ring = false, emit_frame = false;
            apply_event_to_state(ev, branch, reset_ring, emit_frame);
            if (reset_ring) {
                throw std::runtime_error("mikiri::riichi: probe_json cannot cross start_kyoku/start_game boundaries");
            }
        };
        if (parsed.is_array()) {
            for (const auto& item : parsed.as_array("events")) apply_one(item);
        } else if (parsed.is_object()) {
            apply_one(parsed);
        } else {
            throw std::runtime_error("mikiri::riichi: expected MJAI JSON object or array");
        }
        return build_result_from_forward(fwd, branch, legal_mask, frames_consumed, false, nullptr);
    }

    return build_result_from_forward(
        fwd, state_, legal_mask, frames_consumed, is_live_write, is_live_write ? &pending_riichi_ : nullptr);
}

}  // namespace mikiri::riichi
