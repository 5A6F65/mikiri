// Zero-dependency 4P Riichi & 3P Sanma table state, observation projection, and legal mask.
#pragma once

#include "mikiri/riichi/dp_distance.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <string_view>

namespace mikiri::riichi {

// Canonical internal phases.
constexpr int32_t PHASE_TURN = 0;
constexpr int32_t PHASE_CLAIM_DISCARD = 1;
constexpr int32_t PHASE_CLAIM_AFTER_KAN = 2;
constexpr int32_t PHASE_HAND_END = 3;
constexpr int32_t PHASE_CLAIM_AFTER_KITA = 4;  // 3P Sanma only

// Turn kinds.
constexpr int32_t TURN_NONE = 0;
constexpr int32_t TURN_DRAW = 1;
constexpr int32_t TURN_RINSHAN = 2;
constexpr int32_t TURN_CALL = 3;
constexpr int32_t TURN_RIICHI = 4;

// Hand-end types.
constexpr int32_t END_NONE = 0;
constexpr int32_t END_RON = 1;
constexpr int32_t END_TSUMO = 2;
constexpr int32_t END_EXHAUSTIVE = 3;
constexpr int32_t END_NAGASHI = 4;
constexpr int32_t END_FOUR_RIICHIS = 5;
constexpr int32_t END_THREE_RONS = 6;
constexpr int32_t END_FOUR_KANS = 7;
constexpr int32_t END_FOUR_WINDS = 8;
constexpr int32_t END_KYUUSHU = 9;

// Native tile37 helpers:
//   0..33 = ordinary tile types (0..8=1m..9m, 9..17=1p..9p, 18..26=1s..9s, 27..33=E,S,W,N,P,F,C)
//   34 = 5mr, 35 = 5pr, 36 = 5sr; -1 = absent / unknown.
inline int32_t tile37_to_type(int32_t t37) {
    if (t37 < 0) return -1;
    if (t37 < 34) return t37;
    if (t37 == 34) return 4;
    if (t37 == 35) return 13;
    if (t37 == 36) return 22;
    return -1;
}

inline bool tile37_is_red(int32_t t37) {
    return t37 >= 34 && t37 <= 36;
}

inline int32_t tile_type_red_id(int32_t type) {
    if (type == 4) return 34;
    if (type == 13) return 35;
    if (type == 22) return 36;
    return -1;
}

int32_t parse_mjai_tile(std::string_view s);
std::string format_mjai_tile(int32_t t37);

// Canonical dora indicator -> dora tile type mapping (34 types).
int32_t indicator_to_dora_type(int32_t ind_type, bool is_3p);

struct MeldRecord {
    uint16_t packed = 65535;  // Bit-packed meld (for dp_distance)
    bool active = false;
    bool is_chi = false;
    bool is_pon = false;
    bool is_kan = false;
    bool is_closed_kan = false;
    bool is_added_kan = false;
    bool contains_red = false;
    bool target_is_red = false;
    bool hand_red = false;  // added kan with red five from hand
    int32_t target_type = -1;
    int32_t chi_low_type = -1;  // lowest tile type for chi
    int32_t from_relative = 0;  // 0=self, 1=next, 2=across, 3=prev
};

struct RiverEntry {
    int32_t tile37 = -1;
    bool tsumogiri = false;
    bool riichi_decl = false;
    bool called_away = false;
};

struct SeatState {
    int32_t init_wind = 0;    // persistent seat identity 0..P-1
    int32_t seat_wind = 0;    // current round wind 0..P-1
    int32_t score = 250;      // hundred-point units (250 = 25000)
    bool riichi = false;
    bool riichi_declared = false;
    bool double_riichi = false;
    bool double_riichi_pending = false;
    bool ippatsu = false;
    bool concealed = true;
    bool furiten_by_discard = false;
    bool furiten_by_pass = false;
    bool nagashi_possible = true;
    bool shown = false;
    int32_t kita_count = 0;   // 3P Sanma extracted North count

    std::array<int32_t, 37> hand37{};  // populated only for viewer (or revealed at hand end)
    int32_t meld_count = 0;
    std::array<MeldRecord, 4> melds{};
    int32_t river_count = 0;
    std::array<RiverEntry, 32> river{};

    std::array<bool, 34> passed{};
    std::array<bool, 34> after_riichi{};
    std::array<bool, 34> since_discard{};
    std::array<int32_t, 4> reward{};  // reward weights (1..12; 0 = ABSENT_ID)

    void fill_hand34(int32_t out[34]) const {
        for (int t = 0; t < 34; ++t) out[t] = hand37[t];
        out[4] += hand37[34];
        out[13] += hand37[35];
        out[22] += hand37[36];
    }

    int32_t hand_size() const {
        int32_t s = 0;
        for (int t = 0; t < 37; ++t) s += hand37[t];
        return s;
    }

    int32_t kan_count() const {
        int32_t c = 0;
        for (int m = 0; m < meld_count; ++m) {
            if (melds[m].active && melds[m].is_kan) ++c;
        }
        return c;
    }
};

struct RiichiTableState {
    int32_t players = 4;      // 4 (4P Riichi) or 3 (3P Sanma)
    bool east_only = false;
    bool use_red_fives = true;

    int32_t round_wind = 0;   // 0=East, 1=South, 2=West, 3=North
    int32_t round_num = 0;    // 0..P-1 within wind
    int32_t honba = 0;
    int32_t kyotaku = 0;      // number of 1000-pt sticks (each = 10 hundred-pt units)
    int32_t dealer = 0;
    int32_t live_wall = 70;   // 70 for 4P, 55 for 3P
    int32_t phase = PHASE_TURN;
    int32_t focus = 0;
    int32_t turn_kind = TURN_NONE;
    int32_t ended = END_NONE;
    bool is_haitei = false;
    bool first_turn_uninterrupted = true;
    bool next_tsumo_is_rinshan = false;
    bool claim_viewer_was_furiten = false;
    bool viewer_hand_incomplete = false;

    int32_t last_draw = -1;     // tile37 drawn by focus seat
    int32_t claim_tile = -1;    // tile37 currently claimable
    int32_t claim_from = -1;    // seat that discarded/kanned/kita'd claim_tile
    int32_t won_tile = -1;      // tile37 won on at hand end

    int32_t dora_count = 0;
    std::array<int32_t, 5> dora_indicators{-1, -1, -1, -1, -1};
    bool hide_pending_kan_dora = false;

    std::array<SeatState, 4> seats{};

    bool is_3p() const { return players == 3; }
    int32_t keys() const { return is_3p() ? 31 : 39; }
    int32_t tile_keys() const { return is_3p() ? 27 : 34; }
    int32_t slots() const { return is_3p() ? 60 : 72; }
    int32_t tile_families() const { return is_3p() ? 15 : 20; }
    int32_t actions() const { return tile_keys() * tile_families() + 4; }
    int32_t total_round_index() const { return round_wind * players + round_num; }
    int32_t round_limit() const { return east_only ? (players - 1) : (2 * players - 1); }
    int32_t target_score() const { return is_3p() ? 400 : 300; }  // 40000 for 3P, 30000 for 4P
};

// Reversal categories [seat][target_rel_0..P-2][route_0..2] (0=already ahead, 1..15=class, -1=impossible).
void compute_reversal_classes(const RiichiTableState& st, int32_t out[4][3][3]);

// Exact actor observation projection: writes [keys * slots] int16 field IDs.
void project_actor_observation(
    const RiichiTableState& st,
    int32_t viewer,
    const PrivateDistanceResult& dist,
    int16_t* out_cells
);

// Exact legal action mask: writes [actions] uint8 (0 or 1).
void compute_legal_mask(
    const RiichiTableState& st,
    int32_t viewer,
    const PrivateDistanceResult& dist,
    uint8_t* out_mask
);

// Exact Riichi/Sanma yaku eligibility check for a structurally complete winning hand.
bool has_valid_yaku(
    const RiichiTableState& st,
    int32_t viewer,
    int32_t win_type,
    bool is_tsumo
);

// Map row index [0..tile_keys-1] <-> canonical tile type [0..33].
int32_t row_to_tile_type(int32_t row, bool is_3p);
int32_t tile_type_to_row(int32_t type, bool is_3p);

}  // namespace mikiri::riichi
