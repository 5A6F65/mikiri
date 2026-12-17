#include "mikiri/riichi/dp_distance.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>

namespace mikiri::riichi {
namespace {

constexpr int INF = DIST_INF;

struct Rows {
    std::array<std::array<int, 2>, 5> cost{};
};

inline Rows inf_rows() {
    Rows r;
    for (auto& c : r.cost) c = {INF, INF};
    return r;
}

inline Rows combine(const Rows& a, const Rows& b) {
    Rows res = inf_rows();
    for (int k = 0; k <= 4; ++k) {
        for (int i = 0; i <= k; ++i) {
            res.cost[k][0] = std::min(res.cost[k][0], a.cost[i][0] + b.cost[k - i][0]);
            res.cost[k][1] = std::min({
                res.cost[k][1],
                a.cost[i][0] + b.cost[k - i][1],
                a.cost[i][1] + b.cost[k - i][0],
            });
        }
    }
    return res;
}

inline int complete(const Rows& a, const Rows& b, int k) {
    int res = INF;
    for (int i = 0; i <= k; ++i) {
        res = std::min({res, a.cost[i][0] + b.cost[k - i][1], a.cost[i][1] + b.cost[k - i][0]});
    }
    return std::min(res, INF);
}

inline std::array<Rows, 4> complements(const std::array<Rows, 4>& rows) {
    const Rows left = combine(rows[0], rows[1]);
    const Rows right = combine(rows[2], rows[3]);
    return {
        combine(rows[1], right),
        combine(rows[0], right),
        combine(left, rows[3]),
        combine(left, rows[2]),
    };
}

inline bool is_orphan(int tile) {
    return tile >= 27 || tile % 9 == 0 || tile % 9 == 8;
}

inline bool is_terminal(int tile) {
    return tile < 27 && (tile % 9 == 0 || tile % 9 == 8);
}

inline bool is_green(int tile) {
    return tile == 19 || tile == 20 || tile == 21 || tile == 23 || tile == 25 || tile == 32;
}

inline int group_of(int tile) {
    return tile < 27 ? tile / 9 : 3;
}

// Capacity-aware pung/pair DP over `len` ranks (up to 9).
Rows pung_dp(const int* hand, const int* cap, int len) {
    int n3 = 0, n2_only = 0, c1 = 0, c2 = 0, c3 = 0, best_cap2 = -1;
    for (int r = 0; r < len; ++r) {
        if (cap[r] >= 3) {
            ++n3;
            c1 += (hand[r] >= 1);
            c2 += (hand[r] >= 2);
            c3 += (hand[r] >= 3);
        } else if (cap[r] == 2) {
            ++n2_only;
            best_cap2 = std::max(best_cap2, std::min(hand[r], 2));
        }
    }
    Rows res = inf_rows();
    for (int k = 0; k <= 4; ++k) {
        if (n3 < k) continue;
        const int pung_sav = std::min(c1, k) + std::min(c2, k) + std::min(c3, k);
        res.cost[k][0] = std::min(3 * k - pung_sav, INF);
        const int pair3 = (n3 > k) ? ((c1 > k ? 1 : 0) + (c2 > k ? 1 : 0)) : -1;
        const int pair2 = (n2_only > 0) ? best_cap2 : -1;
        const int best_pair = std::max(pair3, pair2);
        if (best_pair >= 0) {
            res.cost[k][1] = std::min(3 * k + 2 - pung_sav - best_pair, INF);
        }
    }
    return res;
}

// Exact missing-tile cost for `num_sets` pungs and one pair under `cap` over `len` tiles.
int pung_pair_cost(const int* hand, const int* cap, int len, int num_sets) {
    int n3 = 0, n2_only = 0, c1 = 0, c2 = 0, c3 = 0, best_cap2 = -1;
    for (int r = 0; r < len; ++r) {
        if (cap[r] >= 3) {
            ++n3;
            c1 += (hand[r] >= 1);
            c2 += (hand[r] >= 2);
            c3 += (hand[r] >= 3);
        } else if (cap[r] == 2) {
            ++n2_only;
            best_cap2 = std::max(best_cap2, std::min(hand[r], 2));
        }
    }
    if (n3 < num_sets) return INF;
    const int pung_sav = std::min(c1, num_sets) + std::min(c2, num_sets) + std::min(c3, num_sets);
    const int pair3 = (n3 > num_sets) ? ((c1 > num_sets ? 1 : 0) + (c2 > num_sets ? 1 : 0)) : -1;
    const int pair2 = (n2_only > 0) ? best_cap2 : -1;
    const int best_pair = std::max(pair3, pair2);
    if (best_pair < 0) return INF;
    return std::min(3 * num_sets + 2 - pung_sav - best_pair, INF);
}

// Exact missing-tile cost for `num_sets` pungs and one pair over a masked subset of 34 tiles.
int pung_pair_cost_masked(const int hand[34], const int cap[34], const bool mask[34], int num_sets) {
    int n3 = 0, n2_only = 0, c1 = 0, c2 = 0, c3 = 0, best_cap2 = -1;
    for (int t = 0; t < 34; ++t) {
        if (!mask[t]) continue;
        if (cap[t] >= 3) {
            ++n3;
            c1 += (hand[t] >= 1);
            c2 += (hand[t] >= 2);
            c3 += (hand[t] >= 3);
        } else if (cap[t] == 2) {
            ++n2_only;
            best_cap2 = std::max(best_cap2, std::min(hand[t], 2));
        }
    }
    if (n3 < num_sets) return INF;
    const int pung_sav = std::min(c1, num_sets) + std::min(c2, num_sets) + std::min(c3, num_sets);
    const int pair3 = (n3 > num_sets) ? ((c1 > num_sets ? 1 : 0) + (c2 > num_sets ? 1 : 0)) : -1;
    const int pair2 = (n2_only > 0) ? best_cap2 : -1;
    const int best_pair = std::max(pair3, pair2);
    if (best_pair < 0) return INF;
    return std::min(3 * num_sets + 2 - pung_sav - best_pair, INF);
}

// Exact [3] costs (pair, 1 set, 1 set + pair) for a 9-rank suit under arbitrary capacity.
std::array<int, 3> capped_suit_01_triple(const int h[9], const int c[9]) {
    int n3 = 0, n2 = 0, n2_only = 0, c1 = 0, c2 = 0, c3 = 0;
    int best_pair0 = -1, best_cap2 = -1;
    for (int r = 0; r < 9; ++r) {
        if (c[r] >= 2) {
            ++n2;
            best_pair0 = std::max(best_pair0, std::min(h[r], 2));
        }
        if (c[r] >= 3) {
            ++n3;
            c1 += (h[r] >= 1);
            c2 += (h[r] >= 2);
            c3 += (h[r] >= 3);
        } else if (c[r] == 2) {
            ++n2_only;
            best_cap2 = std::max(best_cap2, std::min(h[r], 2));
        }
    }
    const int pair_cost = (n2 > 0) ? (2 - best_pair0) : INF;

    const int pung_sav1 = std::min(c1, 1) + std::min(c2, 1) + std::min(c3, 1);
    const int pung_s1p0 = (n3 >= 1) ? (3 - pung_sav1) : INF;
    const int pair3_1 = (n3 > 1) ? ((c1 > 1 ? 1 : 0) + (c2 > 1 ? 1 : 0)) : -1;
    const int pair2_1 = (n2_only > 0) ? best_cap2 : -1;
    const int best_pair1 = std::max(pair3_1, pair2_1);
    const int pung_s1p1 = (n3 >= 1 && best_pair1 >= 0) ? (5 - pung_sav1 - best_pair1) : INF;

    int run_s1p0 = INF;
    int run_s1p1 = INF;
    for (int start = 0; start < 7; ++start) {
        if (c[start] < 1 || c[start + 1] < 1 || c[start + 2] < 1) continue;
        const int miss = (h[start] == 0 ? 1 : 0) + (h[start + 1] == 0 ? 1 : 0) + (h[start + 2] == 0 ? 1 : 0);
        run_s1p0 = std::min(run_s1p0, miss);
        int rem_pair = -1;
        for (int r = 0; r < 9; ++r) {
            const int in_run = (r >= start && r < start + 3) ? 1 : 0;
            const int rc = c[r] - in_run;
            if (rc >= 2) {
                const int rh = std::max(h[r] - in_run, 0);
                rem_pair = std::max(rem_pair, std::min(rh, 2));
            }
        }
        if (rem_pair >= 0) {
            run_s1p1 = std::min(run_s1p1, miss + 2 - rem_pair);
        }
    }
    return {
        std::min(pair_cost, INF),
        std::min(std::min(pung_s1p0, run_s1p0), INF),
        std::min(std::min(pung_s1p1, run_s1p1), INF),
    };
}

std::array<int, 3> pung_pair_01_triple(const int* h, const int* c, int len) {
    const Rows tbl = pung_dp(h, c, len);
    return {tbl.cost[0][1], tbl.cost[1][0], tbl.cost[1][1]};
}

constexpr int ST_SIZE = 5 * 5 * 5 * 2;
inline int st_idx(int c1, int c2, int sets, int pair) {
    return (((c1 * 5 + c2) * 5 + sets) * 2 + pair);
}

// Exact physical 9-rank suit DP enforcing target[r] <= cap[r] for all r in 0..8, sets <= max_sets.
Rows physical_suit_dp(const int hand[9], const int cap[9], bool allow_pung, int max_sets = 4) {
    std::array<uint8_t, ST_SIZE> cur, nxt;
    cur.fill(INF);
    cur[st_idx(0, 0, 0, 0)] = 0;

    for (int r = 0; r < 9; ++r) {
        nxt.fill(INF);
        const int hr = hand[r];
        const int cr = cap[r];
        const int max_s = (r <= 6) ? max_sets : 0;
        for (int c1 = 0; c1 <= max_sets; ++c1) {
            for (int c2 = 0; c2 <= max_sets - c1; ++c2) {
                const int carry = c1 + c2;
                if (carry > cr) continue;
                for (int sets = carry; sets <= max_sets; ++sets) {
                    for (int pair = 0; pair <= 1; ++pair) {
                        const uint8_t base = cur[st_idx(c1, c2, sets, pair)];
                        if (base >= INF) continue;
                        const int rem_sets = max_sets - sets;
                        const int max_pung = allow_pung ? std::min(1, rem_sets) : 0;
                        const int max_pair = 1 - pair;
                        for (int pg = 0; pg <= max_pung; ++pg) {
                            const int s_lim = std::min(max_s, rem_sets - pg);
                            for (int pr = 0; pr <= max_pair; ++pr) {
                                const int base_need = carry + 3 * pg + 2 * pr;
                                if (base_need > cr) continue;
                                const int s_cap = std::min(s_lim, cr - base_need);
                                for (int s = 0; s <= s_cap; ++s) {
                                    const int need = base_need + s;
                                    const int add = need > hr ? (need - hr) : 0;
                                    const uint8_t nc = static_cast<uint8_t>(std::min<int>(INF, base + add));
                                    const int ni = st_idx(s, c1, sets + pg + s, pair + pr);
                                    if (nc < nxt[ni]) nxt[ni] = nc;
                                }
                            }
                        }
                    }
                }
            }
        }
        cur = nxt;
    }

    Rows res = inf_rows();
    for (int sets = 0; sets <= max_sets; ++sets) {
        res.cost[sets][0] = cur[st_idx(0, 0, sets, 0)];
        res.cost[sets][1] = cur[st_idx(0, 0, sets, 1)];
    }
    return res;
}

// Physical suit DP requiring at least one duplicate sequence (seq_start >= 2 at some rank r <= 6).
Rows physical_duplicate_dp(const int hand[9], const int cap[9], int max_sets = 4) {
    std::array<uint8_t, ST_SIZE * 2> cur, nxt;
    cur.fill(INF);
    cur[st_idx(0, 0, 0, 0) * 2 + 0] = 0;

    for (int r = 0; r < 9; ++r) {
        nxt.fill(INF);
        const int hr = hand[r];
        const int cr = cap[r];
        const int max_s = (r <= 6) ? max_sets : 0;
        for (int c1 = 0; c1 <= max_sets; ++c1) {
            for (int c2 = 0; c2 <= max_sets - c1; ++c2) {
                const int carry = c1 + c2;
                if (carry > cr) continue;
                for (int sets = carry; sets <= max_sets; ++sets) {
                    for (int pair = 0; pair <= 1; ++pair) {
                        for (int dup = 0; dup <= 1; ++dup) {
                            const uint8_t base = cur[st_idx(c1, c2, sets, pair) * 2 + dup];
                            if (base >= INF) continue;
                            const int rem_sets = max_sets - sets;
                            const int max_pung = std::min(1, rem_sets);
                            const int max_pair = 1 - pair;
                            for (int pg = 0; pg <= max_pung; ++pg) {
                                const int s_lim = std::min(max_s, rem_sets - pg);
                                for (int pr = 0; pr <= max_pair; ++pr) {
                                    const int base_need = carry + 3 * pg + 2 * pr;
                                    if (base_need > cr) continue;
                                    const int s_cap = std::min(s_lim, cr - base_need);
                                    for (int s = 0; s <= s_cap; ++s) {
                                        const int need = base_need + s;
                                        const int add = need > hr ? (need - hr) : 0;
                                        const int ndup = dup | (s >= 2 ? 1 : 0);
                                        const uint8_t nc = static_cast<uint8_t>(std::min<int>(INF, base + add));
                                        const int ni = st_idx(s, c1, sets + pg + s, pair + pr) * 2 + ndup;
                                        if (nc < nxt[ni]) nxt[ni] = nc;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        cur = nxt;
    }

    Rows res = inf_rows();
    for (int sets = 2; sets <= max_sets; ++sets) {
        res.cost[sets][0] = cur[st_idx(0, 0, sets, 0) * 2 + 1];
        res.cost[sets][1] = cur[st_idx(0, 0, sets, 1) * 2 + 1];
    }
    return res;
}

// Unrestricted tanyao DP.
Rows unrestricted_tanyao_suit_dp(const int hand[9]) {
    std::array<uint8_t, ST_SIZE> cur, nxt;
    cur.fill(INF);
    cur[st_idx(0, 0, 0, 0)] = 0;

    for (int idx = 0; idx < 7; ++idx) {
        nxt.fill(INF);
        const int hr = hand[idx + 1];
        const int max_s = (idx <= 4) ? 4 : 0;
        for (int c1 = 0; c1 <= 4; ++c1) {
            for (int c2 = 0; c2 <= 4 - c1; ++c2) {
                const int carry = c1 + c2;
                for (int sets = carry; sets <= 4; ++sets) {
                    for (int pair = 0; pair <= 1; ++pair) {
                        const uint8_t base = cur[st_idx(c1, c2, sets, pair)];
                        if (base >= INF) continue;
                        const int rem_sets = 4 - sets;
                        const int max_pair = 1 - pair;
                        for (int pg = 0; pg <= rem_sets; ++pg) {
                            const int s_lim = std::min(max_s, rem_sets - pg);
                            for (int pr = 0; pr <= max_pair; ++pr) {
                                for (int s = 0; s <= s_lim; ++s) {
                                    const int need = carry + 3 * pg + 2 * pr + s;
                                    const int add = need > hr ? (need - hr) : 0;
                                    const uint8_t nc = static_cast<uint8_t>(std::min<int>(INF, base + add));
                                    const int ni = st_idx(s, c1, sets + pg + s, pair + pr);
                                    if (nc < nxt[ni]) nxt[ni] = nc;
                                }
                            }
                        }
                    }
                }
            }
        }
        cur = nxt;
    }

    Rows res = inf_rows();
    for (int sets = 0; sets <= 4; ++sets) {
        res.cost[sets][0] = cur[st_idx(0, 0, sets, 0)];
        res.cost[sets][1] = cur[st_idx(0, 0, sets, 1)];
    }
    return res;
}

// Capacity-exact outside wing DP (11 legal (runs, pung, pair) choices for {terminal, mid, inner}).
Rows capped_outside_wing_dp(int h0, int h1, int h2, int c0, int c1, int c2) {
    Rows res = inf_rows();
    for (int a = 0; a <= 4; ++a) {
        if (a > c1 || a > c2) continue;
        const int cost12 = std::max(a - h1, 0) + std::max(a - h2, 0);
        for (int t = 0; t <= 1; ++t) {
            if (a + t > 4) continue;
            for (int p = 0; p <= 1; ++p) {
                const int u0 = a + 3 * t + 2 * p;
                if (u0 > 4 || u0 > c0) continue;
                const int total = std::max(u0 - h0, 0) + cost12;
                res.cost[a + t][p] = std::min(res.cost[a + t][p], std::min(total, INF));
            }
        }
    }
    return res;
}

Rows capped_outside_suit_dp(const int hand[9], const int cap[9]) {
    const Rows left = capped_outside_wing_dp(hand[0], hand[1], hand[2], cap[0], cap[1], cap[2]);
    const Rows right = capped_outside_wing_dp(hand[8], hand[7], hand[6], cap[8], cap[7], cap[6]);
    return combine(left, right);
}

int gates_cost_suit(const int hand[9]) {
    constexpr int base[9] = {3, 1, 1, 1, 1, 1, 1, 1, 3};
    int best = INF;
    for (int extra = 0; extra < 9; ++extra) {
        int cost = 0;
        for (int r = 0; r < 9; ++r) {
            const int need = base[r] + (r == extra ? 1 : 0);
            cost += std::max(need - hand[r], 0);
        }
        best = std::min(best, cost);
    }
    return best;
}

bool is_complete_sets(int c[9]) {
    for (int r = 0; r < 9; ++r) {
        int rem = c[r] % 3;
        if (rem == 0) continue;
        if (r > 6 || c[r + 1] < rem || c[r + 2] < rem) return false;
        c[r + 1] -= rem;
        c[r + 2] -= rem;
    }
    return true;
}

bool is_complete_suit(const int hand[9]) {
    int sum = 0;
    for (int r = 0; r < 9; ++r) sum += hand[r];
    const int rem = sum % 3;
    if (rem == 1) return false;
    int tmp[9];
    if (rem == 0) {
        std::memcpy(tmp, hand, sizeof(tmp));
        return is_complete_sets(tmp);
    }
    for (int p = 0; p < 9; ++p) {
        if (hand[p] < 2) continue;
        std::memcpy(tmp, hand, sizeof(tmp));
        tmp[p] -= 2;
        if (is_complete_sets(tmp)) return true;
    }
    return false;
}

uint64_t compute_wait_mask_capped(const int32_t hand34[34], const int32_t exposed34[34], bool is_3p) {
    uint64_t raw = compute_wait_mask(hand34, is_3p);
    if (!exposed34) return raw;
    uint64_t filtered = 0;
    for (int t = 0; t < 34; ++t) {
        if (((raw >> t) & 1ull) && (hand34[t] + exposed34[t] < 4)) {
            filtered |= (uint64_t(1) << t);
        }
    }
    return filtered;
}

}  // namespace

uint64_t compute_wait_mask(const int32_t hand34[34], bool is_3p) {
    int sizes[3] = {0, 0, 0};
    bool valid[3] = {false, false, false};
    for (int s = 0; s < 3; ++s) {
        for (int r = 0; r < 9; ++r) sizes[s] += hand34[9 * s + r];
        valid[s] = is_complete_suit(hand34 + 9 * s);
    }
    int honor_bad = 0, honor_pairs = 0, suit_heads = 0, pairs = 0, missing = 0, orphan_tiles = 0;
    for (int s = 0; s < 3; ++s) suit_heads += (sizes[s] % 3 == 2);
    for (int t = 0; t < 34; ++t) {
        pairs += (hand34[t] == 2);
        if (t >= 27) {
            honor_bad += (hand34[t] == 1 || hand34[t] == 4);
            honor_pairs += (hand34[t] == 2);
        }
        if (is_orphan(t)) {
            missing += (hand34[t] == 0);
            orphan_tiles += hand34[t];
        }
    }
    uint64_t result = 0;
    for (int t = 0; t < 34; ++t) {
        if (is_3p && t >= 1 && t <= 7) continue;
        if (hand34[t] >= 4) continue;
        bool normal = false;
        if (t < 27) {
            const int s = t / 9;
            int tmp[9];
            std::memcpy(tmp, hand34 + 9 * s, sizeof(tmp));
            ++tmp[t % 9];
            normal = is_complete_suit(tmp) && valid[(s + 1) % 3] && valid[(s + 2) % 3] && honor_bad == 0 &&
                     suit_heads - (sizes[s] % 3 == 2) + ((sizes[s] + 1) % 3 == 2) + honor_pairs == 1;
        } else {
            const int next = hand34[t] + 1;
            normal = valid[0] && valid[1] && valid[2] && next != 1 && next != 4 &&
                     honor_bad - (hand34[t] == 1 || hand34[t] == 4) == 0 &&
                     suit_heads + honor_pairs - (hand34[t] == 2) + (next == 2) == 1;
        }
        const bool seven = (pairs - (hand34[t] == 2) + (hand34[t] == 1) == 7);
        const bool orphan = is_orphan(t) && orphan_tiles + 1 == 14 && (missing - (hand34[t] == 0) == 0);
        if (normal || seven || orphan) result |= (uint64_t(1) << t);
    }
    return result;
}

PrivateDistanceResult compute_private_distances(
    const int32_t hand34[34],
    const uint16_t melds[4],
    int32_t meld_count,
    int32_t seat_wind,
    int32_t round_wind,
    bool is_3p,
    int32_t kita_count
) {
    if (meld_count < 0 || meld_count > 4) {
        throw std::invalid_argument("mikiri::riichi: meld_count out of range [0, 4]");
    }
    if (seat_wind < 0 || seat_wind > 3 || round_wind < 0 || round_wind > 3) {
        throw std::invalid_argument("mikiri::riichi: seat_wind or round_wind out of range [0, 3]");
    }
    int size = 0;
    for (int t = 0; t < 34; ++t) {
        if (hand34[t] < 0 || hand34[t] > 4) {
            throw std::invalid_argument("mikiri::riichi: hand34 count out of range [0, 4]");
        }
        size += hand34[t];
    }

    const int num_sets = 4 - meld_count;
    const int kind = (size % 3 == 2) ? 1 : 0;
    const std::array<int, 5> yakuhai_targets = {31, 32, 33, 27 + seat_wind, 27 + round_wind};

    // Parse declared melds.
    std::array<int, 4> low = {-1, -1, -1, -1};
    std::array<int, 4> pung_target = {-1, -1, -1, -1};
    std::array<bool, 4> pon_mask = {false, false, false, false};
    std::array<int, 4> pon_target = {-1, -1, -1, -1};
    std::array<int32_t, 34> exposed{};
    std::array<bool, 34> pung_tiles{};
    bool outside_allowed = true, tanyao_allowed = true, toitoi_allowed = true;
    bool yakuhai_held = false;
    std::array<bool, 3> flush_allowed = {true, true, true};
    std::array<bool, 3> pure_flush_allowed = {true, true, true};
    bool closed = true;
    bool chi_any = false;
    int kan_count = 0;
    int closed_kan_count = 0;

    for (int m = 0; m < meld_count; ++m) {
        if (melds[m] == 65535) continue;
        const int action = melds[m] & 127;
        const int target = (melds[m] >> 7) & 63;
        const int source = (melds[m] >> 13) & 3;
        if (target < 0 || target >= 34) {
            throw std::invalid_argument("mikiri::riichi: packed meld target out of range [0, 33]");
        }
        const int chi_pos = (action == 78 || action == 79) ? 0
                          : (action == 80 || action == 81) ? 1
                          : (action == 82 || action == 83) ? 2 : -1;
        const bool is_chi = chi_pos >= 0;
        const bool is_pon = (action == 75 || action == 76);
        const bool is_kan = (action >= 37 && action < 71) || action == 77;
        if (!is_chi && !is_pon && !is_kan) {
            throw std::invalid_argument("mikiri::riichi: unknown packed meld action");
        }
        const bool is_closed_kan = (action >= 37 && action < 71 && source == 0);
        const int base = is_chi ? (target - chi_pos) : target;
        if (is_chi) {
            if (base < 0 || base + 2 >= 27 || (base / 9) != ((base + 2) / 9)) {
                throw std::invalid_argument("mikiri::riichi: packed chi meld sequence out of suit bounds");
            }
            low[m] = base;
            chi_any = true;
            for (int r = 0; r < 3; ++r) ++exposed[base + r];
        } else {
            pung_target[m] = target;
            pung_tiles[target] = true;
            exposed[target] += 3 + (is_kan ? 1 : 0);
            if (is_pon) {
                pon_mask[m] = true;
                pon_target[m] = target;
            }
        }
        closed &= is_closed_kan;
        kan_count += is_kan ? 1 : 0;
        closed_kan_count += is_closed_kan ? 1 : 0;

        const bool edge = is_chi ? (base % 9 == 0 || base % 9 == 6) : is_orphan(base);
        outside_allowed &= edge;
        tanyao_allowed &= !edge;
        toitoi_allowed &= !is_chi;
        for (int s = 0; s < 3; ++s) {
            flush_allowed[s] = flush_allowed[s] && (base >= 27 || base / 9 == s);
            pure_flush_allowed[s] = pure_flush_allowed[s] && (base < 27 && base / 9 == s);
        }
        for (int tv : yakuhai_targets) yakuhai_held |= (!is_chi && target == tv);
    }
    std::array<int32_t, 34> owned = exposed;
    if (is_3p) {
        pure_flush_allowed[0] = false;
        owned[30] += std::max(kita_count, 0);
    }

    std::array<int, 34> capacity{};
    for (int t = 0; t < 34; ++t) {
        capacity[t] = (is_3p && t >= 1 && t <= 7) ? 0 : std::max(4 - owned[t], 0);
    }
    std::array<bool, 3> suit_blocked = {false, false, false};
    for (int s = 0; s < 3; ++s) {
        if (is_3p && s == 0) continue;
        for (int r = 0; r < 9; ++r) {
            if (capacity[9 * s + r] < 4) suit_blocked[s] = true;
        }
    }

    auto suit_normal_dp = [&](const int sh[9], int s) -> Rows {
        if (is_3p && s == 0) return pung_dp(sh, capacity.data(), 9);
        if (suit_blocked[s]) return physical_suit_dp(sh, capacity.data() + 9 * s, true, 3);
        constexpr int cap4[9] = {4, 4, 4, 4, 4, 4, 4, 4, 4};
        return physical_suit_dp(sh, cap4, true, 4);
    };

    auto suit_tanyao_dp = [&](const int sh[9], int s) -> Rows {
        if (is_3p && s == 0) {
            Rows r = inf_rows();
            r.cost[0][0] = 0;
            return r;
        }
        if (suit_blocked[s]) {
            int tcap[9] = {
                0, capacity[9 * s + 1], capacity[9 * s + 2], capacity[9 * s + 3], capacity[9 * s + 4],
                capacity[9 * s + 5], capacity[9 * s + 6], capacity[9 * s + 7], 0,
            };
            return physical_suit_dp(sh, tcap, true, 3);
        }
        return unrestricted_tanyao_suit_dp(sh);
    };

    auto suit_seq_only_dp = [&](const int sh[9], int s) -> Rows {
        if (is_3p && s == 0) {
            Rows r = inf_rows();
            r.cost[0][0] = 0;
            r.cost[0][1] = std::min(std::max(2 - sh[0], 0), std::max(2 - sh[8], 0));
            return r;
        }
        constexpr int cap4[9] = {4, 4, 4, 4, 4, 4, 4, 4, 4};
        return physical_suit_dp(sh, cap4, false, 4);
    };

    auto suit_dup_dp = [&](const int sh[9], int s) -> Rows {
        if (is_3p && s == 0) return inf_rows();
        if (suit_blocked[s]) {
            int dcap[9];
            for (int r = 0; r < 9; ++r) dcap[r] = (capacity[9 * s + r] < 4) ? 0 : 4;
            return physical_duplicate_dp(sh, dcap, 3);
        }
        constexpr int cap4[9] = {4, 4, 4, 4, 4, 4, 4, 4, 4};
        return physical_duplicate_dp(sh, cap4, 4);
    };

    // Base rows across all 4 groups (3 suits + honors).
    std::array<Rows, 4> base_norm{}, base_out{}, base_pinfu{};
    std::array<Rows, 3> base_tan{}, base_dup{};
    std::array<int, 3> base_gates = {INF, INF, INF};

    for (int s = 0; s < 3; ++s) {
        base_norm[s] = suit_normal_dp(hand34 + 9 * s, s);
        base_out[s] = capped_outside_suit_dp(hand34 + 9 * s, capacity.data() + 9 * s);
        base_tan[s] = suit_tanyao_dp(hand34 + 9 * s, s);
        if (meld_count == 0) {
            base_pinfu[s] = suit_seq_only_dp(hand34 + 9 * s, s);
            if (!(is_3p && s == 0)) base_gates[s] = gates_cost_suit(hand34 + 9 * s);
        } else {
            base_pinfu[s] = inf_rows();
        }
        if (closed && num_sets >= 2) {
            base_dup[s] = suit_dup_dp(hand34 + 9 * s, s);
        } else {
            base_dup[s] = inf_rows();
        }
    }
    base_norm[3] = pung_dp(hand34 + 27, capacity.data() + 27, 7);
    base_out[3] = base_norm[3];
    const Rows base_winds = pung_dp(hand34 + 27, capacity.data() + 27, 4);
    const Rows base_dragons = pung_dp(hand34 + 31, capacity.data() + 31, 3);

    auto make_pinfu_honors = [&](const int h7[7]) -> Rows {
        Rows r = inf_rows();
        r.cost[0][0] = 0;
        for (int w = 0; w < 4; ++w) {
            if (w != seat_wind && w != round_wind) {
                r.cost[0][1] = std::min(r.cost[0][1], std::max(2 - h7[w], 0));
            }
        }
        return r;
    };
    base_pinfu[3] = make_pinfu_honors(hand34 + 27);

    const auto norm_comps = complements(base_norm);
    const auto out_comps = complements(base_out);
    const auto pinfu_comps = complements(base_pinfu);
    const std::array<Rows, 3> suited_comp = {
        combine(base_norm[1], base_norm[2]),
        combine(base_norm[0], base_norm[2]),
        combine(base_norm[0], base_norm[1]),
    };
    const Rows suited_all_base = combine(base_norm[0], suited_comp[0]);
    const std::array<Rows, 3> tan_comp = {
        combine(base_tan[1], base_tan[2]),
        combine(base_tan[0], base_tan[2]),
        combine(base_tan[0], base_tan[1]),
    };
    const Rows pinfu_suited_all = combine(combine(base_pinfu[0], base_pinfu[1]), base_pinfu[2]);
    const std::array<Rows, 3> suited_wind_comp = {
        combine(suited_comp[0], base_winds),
        combine(suited_comp[1], base_winds),
        combine(suited_comp[2], base_winds),
    };

    // Precompute peikou dup_other_comp[g] (g=0..3).
    std::array<Rows, 4> dup_other_comp{};
    for (int g = 0; g < 4; ++g) {
        dup_other_comp[g] = inf_rows();
        if (!(closed && num_sets >= 2)) continue;
        for (int s = 0; s < 3; ++s) {
            if (s == g || (is_3p && s == 0)) continue;
            int r0 = -1, r1 = -1;
            for (int q = 0; q < 4; ++q) {
                if (q != g && q != s) {
                    if (r0 < 0) r0 = q;
                    else r1 = q;
                }
            }
            const Rows cand = combine(base_dup[s], combine(base_norm[r0], base_norm[r1]));
            for (int n = 0; n <= 4; ++n) {
                dup_other_comp[g].cost[n][0] = std::min(dup_other_comp[g].cost[n][0], cand.cost[n][0]);
                dup_other_comp[g].cost[n][1] = std::min(dup_other_comp[g].cost[n][1], cand.cost[n][1]);
            }
        }
    }

    // Precompute base yakuhai honor rows (for suited edits).
    auto compute_yakuhai_honors = [&](const int h7[7], int& out_missing) -> Rows {
        if (yakuhai_held) {
            out_missing = 0;
            return pung_dp(h7, capacity.data() + 27, 7);
        }
        int best_t = yakuhai_targets[0];
        for (int tv : yakuhai_targets) {
            if (h7[tv - 27] > h7[best_t - 27]) best_t = tv;
        }
        const int idx = best_t - 27;
        out_missing = std::max(3 - h7[idx], 0);
        int rh[7], rc[7];
        for (int r = 0; r < 7; ++r) {
            rh[r] = h7[r];
            rc[r] = capacity[27 + r];
        }
        rh[idx] = std::max(rh[idx] - 3, 0);
        rc[idx] = std::max(rc[idx] - 3, 0);
        return pung_dp(rh, rc, 7);
    };
    int base_yaku_missing = 0;
    const Rows base_yaku_honors = compute_yakuhai_honors(hand34 + 27, base_yaku_missing);
    const std::array<Rows, 3> yaku_comp = {
        combine(suited_comp[0], base_yaku_honors),
        combine(suited_comp[1], base_yaku_honors),
        combine(suited_comp[2], base_yaku_honors),
    };
    const int free_y = yakuhai_held ? num_sets : std::max(num_sets - 1, 0);

    // Precompute the 19 capacity-exact forced routes (0..6 sanshoku_doujun, 7..15 sanshoku_doukou, 16..18 ittsu).
    struct Route {
        std::array<int, 34> need{};
        std::array<int, 34> rem_hand{};
        std::array<int, 34> rem_cap{};
        std::array<std::array<int, 3>, 4> base_triple{};
        std::array<std::array<int, 3>, 4> other{};
        int missing = 0;
        int free_sets = 0;
        bool valid = true;
    };
    std::array<Route, 19> routes{};
    for (int r = 0; r < 19; ++r) {
        Route& rt = routes[r];
        int done = 0;
        for (int block = 0; block < 3; ++block) {
            const bool triple = (r >= 7 && r < 16);
            const int start = (r < 7) ? (9 * block + r)
                            : triple ? (9 * block + r - 7)
                                     : (9 * (r - 16) + 3 * block);
            bool matched = false;
            for (int v : (triple ? pung_target : low)) matched |= (v == start);
            done += matched ? 1 : 0;
            if (!matched) {
                if (triple) {
                    rt.need[start] += 3;
                } else {
                    for (int off = 0; off < 3; ++off) ++rt.need[start + off];
                }
            }
        }
        rt.free_sets = num_sets - (3 - done);
        if (rt.free_sets < 0 || rt.free_sets > 1) {
            rt.valid = false;
            continue;
        }
        for (int t = 0; t < 34; ++t) {
            if (rt.need[t] > capacity[t]) {
                rt.valid = false;
                break;
            }
            rt.missing += std::max(rt.need[t] - hand34[t], 0);
            rt.rem_hand[t] = std::max(hand34[t] - rt.need[t], 0);
            rt.rem_cap[t] = capacity[t] - rt.need[t];
        }
        if (!rt.valid) continue;
        for (int s = 0; s < 3; ++s) {
            rt.base_triple[s] = capped_suit_01_triple(rt.rem_hand.data() + 9 * s, rt.rem_cap.data() + 9 * s);
        }
        rt.base_triple[3] = pung_pair_01_triple(rt.rem_hand.data() + 27, rt.rem_cap.data() + 27, 7);
        for (int g = 0; g < 4; ++g) {
            auto& oth = rt.other[g];
            oth = {INF, INF, INF};
            for (int s = 0; s < 4; ++s) {
                if (s == g) continue;
                for (int j = 0; j < 3; ++j) oth[j] = std::min(oth[j], rt.base_triple[s][j]);
                for (int p = 0; p < 4; ++p) {
                    if (p != g && p != s) oth[2] = std::min(oth[2], rt.base_triple[s][0] + rt.base_triple[p][1]);
                }
            }
        }
    }

    // Whole-hand masks and meld eligibility flags for yakuman & shousangen.
    bool mask_all[34], mask_term[34], mask_non_drg[34], mask_non_wind[34];
    for (int t = 0; t < 34; ++t) {
        mask_all[t] = true;
        mask_term[t] = is_terminal(t);
        mask_non_drg[t] = (t < 31);
        mask_non_wind[t] = (t < 27 || t >= 31);
    }
    int dragon_pungs = 0, wind_pungs = 0;
    for (int t = 27; t < 34; ++t) {
        if (t < 31) wind_pungs += pung_tiles[t] ? 1 : 0;
        else dragon_pungs += pung_tiles[t] ? 1 : 0;
    }
    bool honors_only_melds = true, term_melds_ok = !chi_any, green_melds_ok = true;
    for (int t = 0; t < 34; ++t) {
        if (exposed[t] > 0) {
            if (t < 27) honors_only_melds = false;
            if (!is_terminal(t)) term_melds_ok = false;
            if (!is_green(t)) green_melds_ok = false;
        }
    }
    constexpr int GREEN_TILES[6] = {19, 20, 21, 23, 25, 32};

    auto pair_cost_over = [&](const int h[34], const bool mask[34]) -> int {
        int best = -1;
        for (int t = 0; t < 34; ++t) {
            if (mask[t] && capacity[t] >= 2) {
                best = std::max(best, std::min(h[t], 2));
            }
        }
        return best >= 0 ? (2 - best) : INF;
    };

    // Evaluate all 16 families for one hand (delta == 0 -> seat, or single-tile edit at `tile`).
    auto eval_lane = [&](int tile, int delta) -> std::array<int, NUM_DISTANCE_FAMILIES> {
        std::array<int, NUM_DISTANCE_FAMILIES> out{};
        out.fill(INF);

        int h[34];
        std::memcpy(h, hand34, sizeof(h));
        if (delta != 0) h[tile] += delta;
        const int g = (delta == 0) ? 3 : group_of(tile);

        const Rows local_norm = (delta == 0)
            ? base_norm[3]
            : (g < 3 ? suit_normal_dp(h + 9 * g, g) : pung_dp(h + 27, capacity.data() + 27, 7));
        const Rows local_winds = (delta == 0 || g < 3 || tile >= 31)
            ? base_winds
            : pung_dp(h + 27, capacity.data() + 27, 4);
        const Rows local_dragons = (delta == 0 || tile < 31)
            ? base_dragons
            : pung_dp(h + 31, capacity.data() + 31, 3);

        // 0. Standard
        out[0] = complete(local_norm, norm_comps[g], num_sets);

        // 1. Chiitoi
        if (meld_count == 0) {
            int k1 = 0, k2 = 0;
            for (int t = 0; t < 34; ++t) {
                k1 += (h[t] >= 1);
                k2 += (h[t] >= 2);
            }
            out[1] = 7 - k2 + std::max(7 - k1, 0);
        }

        // 2. Tanyao
        if (tanyao_allowed) {
            if (g < 3) {
                const Rows local_tan = suit_tanyao_dp(h + 9 * g, g);
                out[2] = complete(local_tan, tan_comp[g], num_sets);
            } else {
                out[2] = complete(base_tan[0], tan_comp[0], num_sets);
            }
        }

        // 3. Yakuhai
        if (yakuhai_held || num_sets > 0) {
            if (g < 3) {
                out[3] = std::min(base_yaku_missing + complete(local_norm, yaku_comp[g], free_y), INF);
            } else {
                int y_miss = 0;
                const Rows y_hon = (delta == 0) ? base_yaku_honors : compute_yakuhai_honors(h + 27, y_miss);
                if (delta == 0) y_miss = base_yaku_missing;
                out[3] = std::min(y_miss + complete(suited_all_base, y_hon, free_y), INF);
            }
        }

        // 4. Pinfu
        if (meld_count == 0) {
            if (g < 3) {
                const Rows local_pf = suit_seq_only_dp(h + 9 * g, g);
                out[4] = complete(local_pf, pinfu_comps[g], 4);
            } else {
                const Rows pf_h = (delta == 0) ? base_pinfu[3] : make_pinfu_honors(h + 27);
                out[4] = std::min(pinfu_suited_all.cost[4][1], pinfu_suited_all.cost[4][0] + pf_h.cost[0][1]);
            }
        }

        // 5. Honitsu & 6. Chinitsu
        {
            const Rows& hon_r = (g == 3) ? local_norm : base_norm[3];
            for (int s = 0; s < 3; ++s) {
                const Rows& sr = (g == s) ? local_norm : base_norm[s];
                if (flush_allowed[s]) out[5] = std::min(out[5], complete(sr, hon_r, num_sets));
                if (pure_flush_allowed[s]) out[6] = std::min(out[6], sr.cost[num_sets][1]);
            }
        }

        // Shared capacity-exact all-pung + pair cost (used by toitoi, sanankou, suuankou).
        const int pure_cost = pung_pair_cost_masked(h, capacity.data(), mask_all, num_sets);

        // 7. Toitoi
        if (toitoi_allowed) out[7] = pure_cost;

        // 8. Outside
        if (outside_allowed) {
            const Rows local_out = (g < 3)
                ? capped_outside_suit_dp(h + 9 * g, capacity.data() + 9 * g)
                : local_norm;
            out[8] = complete(local_out, out_comps[g], num_sets);
        }

        // 9. Ittsu, 10. Sanshoku doujun, 11. Sanshoku doukou
        for (int r = 0; r < 19; ++r) {
            const Route& rt = routes[r];
            if (!rt.valid) continue;
            int missing = rt.missing;
            std::array<int, 3> loc = rt.base_triple[g];
            if (delta != 0) {
                const int need = rt.need[tile];
                missing += std::max(need - h[tile], 0) - std::max(need - hand34[tile], 0);
                if (g < 3) {
                    int rh[9];
                    for (int rk = 0; rk < 9; ++rk) rh[rk] = rt.rem_hand[9 * g + rk];
                    rh[tile - 9 * g] = std::max(h[tile] - need, 0);
                    loc = capped_suit_01_triple(rh, rt.rem_cap.data() + 9 * g);
                } else {
                    int rh[7];
                    for (int rk = 0; rk < 7; ++rk) rh[rk] = rt.rem_hand[27 + rk];
                    rh[tile - 27] = std::max(h[tile] - need, 0);
                    loc = pung_pair_01_triple(rh, rt.rem_cap.data() + 27, 7);
                }
            }
            const auto& oth = rt.other[g];
            const int tail = (rt.free_sets == 0)
                ? std::min(loc[0], oth[0])
                : std::min({loc[2], oth[2], loc[0] + oth[1], loc[1] + oth[0]});
            const int cost = std::min(missing + tail, INF);
            const int fam = (r < 7) ? 10 : (r < 16) ? 11 : 9;
            out[fam] = std::min(out[fam], cost);
        }

        // 12. Peikou
        if (closed && num_sets >= 2) {
            int best_pk = complete(local_norm, dup_other_comp[g], num_sets);
            if (g < 3) {
                const Rows local_dup = suit_dup_dp(h + 9 * g, g);
                best_pk = std::min(best_pk, complete(local_dup, norm_comps[g], num_sets));
            }
            out[12] = best_pk;
        }

        // 13. Sanankou
        {
            int best_sa = INF;
            if (num_sets + closed_kan_count >= 3) best_sa = std::min(best_sa, pure_cost);
            if (closed && num_sets >= 1 && (num_sets - 1 + closed_kan_count) >= 3) {
                const int k_rem = num_sets - 1;
                for (int s = (is_3p ? 1 : 0); s < 3; ++s) {
                    for (int start = 0; start < 7; ++start) {
                        const int t0 = 9 * s + start;
                        if (capacity[t0] < 1 || capacity[t0 + 1] < 1 || capacity[t0 + 2] < 1) continue;
                        const int miss = (h[t0] == 0 ? 1 : 0) + (h[t0 + 1] == 0 ? 1 : 0) + (h[t0 + 2] == 0 ? 1 : 0);
                        int rem_h[34], rem_c[34];
                        std::memcpy(rem_h, h, sizeof(rem_h));
                        std::memcpy(rem_c, capacity.data(), sizeof(rem_c));
                        for (int off = 0; off < 3; ++off) {
                            rem_h[t0 + off] = std::max(rem_h[t0 + off] - 1, 0);
                            --rem_c[t0 + off];
                        }
                        const int rem_cost = pung_pair_cost_masked(rem_h, rem_c, mask_all, k_rem);
                        best_sa = std::min(best_sa, std::min(miss + rem_cost, INF));
                    }
                }
            }
            out[13] = best_sa;
        }

        // 14. Shousangen
        {
            const int free_s = num_sets - (2 - dragon_pungs);
            if (dragon_pungs <= 2 && free_s >= 0) {
                int pn[3], prn[3], sum_pn = 0;
                for (int d = 0; d < 3; ++d) {
                    const int dt = 31 + d;
                    pn[d] = pung_tiles[dt] ? 0 : std::max(3 - h[dt], 0);
                    prn[d] = pung_tiles[dt] ? INF : std::max(2 - h[dt], 0);
                    sum_pn += pn[d];
                }
                int d_cost = INF;
                for (int d = 0; d < 3; ++d) d_cost = std::min(d_cost, sum_pn - pn[d] + prn[d]);
                int r_cost = INF;
                for (int take = 0; take <= free_s; ++take) {
                    const int c = (g < 3)
                        ? (local_norm.cost[take][0] + suited_wind_comp[g].cost[free_s - take][0])
                        : (suited_all_base.cost[take][0] + local_winds.cost[free_s - take][0]);
                    r_cost = std::min(r_cost, c);
                }
                out[14] = std::min(d_cost + r_cost, INF);
            }
        }

        // 15. Unified Yakuman (minimum over all 9 structural yakuman).
        {
            int yk = INF;

            // 15.1 Kokushi musou (respecting owned-copy capacity such as Sanma kita)
            if (meld_count == 0) {
                bool cap_all_1 = true, cap_any_2 = false;
                int ok = 0, op = 0;
                for (int t = 0; t < 34; ++t) {
                    if (is_orphan(t)) {
                        cap_all_1 &= (capacity[t] >= 1);
                        cap_any_2 |= (capacity[t] >= 2);
                        ok += (h[t] > 0);
                        op += (h[t] >= 2);
                    }
                }
                if (cap_all_1 && cap_any_2) {
                    yk = std::min(yk, 14 - ok - (op > 0 ? 1 : 0));
                }
            }

            // 15.2 Suuankou
            if (closed) yk = std::min(yk, pure_cost);

            // 15.3 Daisangen
            {
                const int free_d = num_sets - (3 - dragon_pungs);
                if (free_d == 0 || free_d == 1) {
                    int drg_miss = 0;
                    for (int d = 0; d < 3; ++d) {
                        if (!pung_tiles[31 + d]) drg_miss += std::max(3 - h[31 + d], 0);
                    }
                    if (free_d == 0) {
                        yk = std::min(yk, drg_miss + pair_cost_over(h, mask_non_drg));
                    } else {
                        const int rest1 = (g < 3)
                            ? complete(local_norm, suited_wind_comp[g], 1)
                            : complete(suited_all_base, local_winds, 1);
                        yk = std::min(yk, drg_miss + rest1);
                    }
                }
            }

            // 15.4 Suushiihou (daisuushii & shousuushii)
            {
                int wpn[4], wprn[4], sum_wpn = 0;
                for (int w = 0; w < 4; ++w) {
                    const int wt = 27 + w;
                    wpn[w] = pung_tiles[wt] ? 0 : std::max(3 - h[wt], 0);
                    wprn[w] = pung_tiles[wt] ? INF : std::max(2 - h[wt], 0);
                    sum_wpn += wpn[w];
                }
                if (num_sets - (4 - wind_pungs) == 0) {
                    yk = std::min(yk, sum_wpn + pair_cost_over(h, mask_non_wind));
                }
                const int free_sw = num_sets - (3 - wind_pungs);
                if (wind_pungs <= 3 && (free_sw == 0 || free_sw == 1)) {
                    int small_w = INF;
                    for (int w = 0; w < 4; ++w) small_w = std::min(small_w, sum_wpn - wpn[w] + wprn[w]);
                    if (free_sw == 0) {
                        yk = std::min(yk, small_w);
                    } else {
                        int non_w_1 = local_dragons.cost[1][0];
                        for (int s = 0; s < 3; ++s) {
                            non_w_1 = std::min(non_w_1, (g == s ? local_norm : base_norm[s]).cost[1][0]);
                        }
                        yk = std::min(yk, small_w + non_w_1);
                    }
                }
            }

            // 15.5 Tsuuiisou (standard + 7 honor pairs)
            if (honors_only_melds) {
                yk = std::min(yk, pung_pair_cost(h + 27, capacity.data() + 27, 7, num_sets));
                if (meld_count == 0) {
                    int h7p = 0;
                    for (int t = 27; t < 34; ++t) h7p += std::max(2 - h[t], 0);
                    yk = std::min(yk, h7p);
                }
            }

            // 15.6 Chinroutou
            if (term_melds_ok) {
                yk = std::min(yk, pung_pair_cost_masked(h, capacity.data(), mask_term, num_sets));
            }

            // 15.7 Ryuuiisou
            if (green_melds_ok) {
                int gh[6], gc[6];
                for (int i = 0; i < 6; ++i) {
                    gh[i] = h[GREEN_TILES[i]];
                    gc[i] = capacity[GREEN_TILES[i]];
                }
                for (int r = 0; r <= num_sets; ++r) {
                    if (r > gc[0] || r > gc[1] || r > gc[2]) break;
                    const int miss = std::max(r - gh[0], 0) + std::max(r - gh[1], 0) + std::max(r - gh[2], 0);
                    int rgh[6], rgc[6];
                    for (int i = 0; i < 6; ++i) {
                        const int use = (i < 3) ? r : 0;
                        rgh[i] = std::max(gh[i] - use, 0);
                        rgc[i] = gc[i] - use;
                    }
                    const int rem = pung_pair_cost(rgh, rgc, 6, num_sets - r);
                    yk = std::min(yk, miss + rem);
                }
            }

            // 15.8 Chuuren poutou
            if (meld_count == 0) {
                for (int s = (is_3p ? 1 : 0); s < 3; ++s) {
                    const int gc = (delta != 0 && g == s) ? gates_cost_suit(h + 9 * s) : base_gates[s];
                    yk = std::min(yk, gc);
                }
            }

            // 15.9 Suukantsu (no chi)
            if (!chi_any) {
                int kakan_miss = 0;
                for (int m = 0; m < meld_count; ++m) {
                    if (pon_mask[m]) kakan_miss += std::max(1 - h[pon_target[m]], 0);
                }
                int n4 = 0, qc1 = 0, qc2 = 0, qc3 = 0, qc4 = 0;
                for (int t = 0; t < 34; ++t) {
                    if (capacity[t] == 4) {
                        ++n4;
                        qc1 += (h[t] >= 1);
                        qc2 += (h[t] >= 2);
                        qc3 += (h[t] >= 3);
                        qc4 += (h[t] >= 4);
                    }
                }
                if (n4 >= num_sets) {
                    const int quad_sav = std::min(qc1, num_sets) + std::min(qc2, num_sets) +
                                         std::min(qc3, num_sets) + std::min(qc4, num_sets);
                    const int q_pair_sav = (n4 > num_sets) ? ((qc1 > num_sets ? 1 : 0) + (qc2 > num_sets ? 1 : 0)) : -1;
                    if (q_pair_sav >= 0) {
                        yk = std::min(yk, kakan_miss + 4 * num_sets + 2 - quad_sav - q_pair_sav);
                    }
                }
            }

            out[15] = std::min(yk, INF);
        }

        for (int& v : out) v = std::min(v, INF);
        return out;
    };

    auto encode_cat = [&](int v) -> int8_t {
        if (v >= INF) return DISTANCE_UNREACHABLE;
        return static_cast<int8_t>(kind * 9 + std::min(v, 8));
    };

    PrivateDistanceResult out{};
    const auto seat_raw = eval_lane(0, 0);
    for (int f = 0; f < NUM_DISTANCE_FAMILIES; ++f) {
        out.seat_yaku[f] = encode_cat(seat_raw[f]);
    }

    const int delta = kind ? -1 : 1;
    for (int t = 0; t < 34; ++t) {
        if (is_3p && t >= 1 && t <= 7) {
            out.tile_struct[t].fill(-1);
            continue;
        }
        const bool possible = kind ? (hand34[t] > 0) : (hand34[t] + owned[t] < 4);
        if (!possible) {
            out.tile_struct[t].fill(-1);
            continue;
        }
        const auto tile_raw = eval_lane(t, delta);
        for (int f = 0; f < NUM_DISTANCE_FAMILIES; ++f) {
            out.tile_struct[t][f] = encode_cat(tile_raw[f]);
        }
    }

    out.waits_current = compute_wait_mask_capped(hand34, owned.data(), is_3p);
    for (int t = 0; t < 34; ++t) {
        if (hand34[t] > 0 && !(is_3p && t >= 1 && t <= 7)) {
            int cand[34];
            std::memcpy(cand, hand34, sizeof(cand));
            --cand[t];
            out.waits_after_discard[t] = compute_wait_mask_capped(cand, owned.data(), is_3p);
        } else {
            out.waits_after_discard[t] = out.waits_current;
        }
    }
    return out;
}

}  // namespace mikiri::riichi
