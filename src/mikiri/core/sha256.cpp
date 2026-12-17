#include "mikiri/core/sha256.hpp"

#include <algorithm>
#include <cstring>

namespace mikiri {
namespace {

constexpr uint32_t K[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
};

uint32_t rotate_right(uint32_t x, unsigned n) {
    return (x >> n) | (x << (32 - n));
}

}  // namespace

void Sha256::compress(const uint8_t* block) {
    uint32_t w[64]{};
    for (int i = 0; i < 16; ++i) {
        for (int j = 0; j < 4; ++j) w[i] = (w[i] << 8) | block[4 * i + j];
    }
    for (int i = 16; i < 64; ++i) {
        const uint32_t x = w[i - 15], y = w[i - 2];
        const uint32_t s0 = rotate_right(x, 7) ^ rotate_right(x, 18) ^ (x >> 3);
        const uint32_t s1 = rotate_right(y, 17) ^ rotate_right(y, 19) ^ (y >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    auto [a, b, c, d, e, f, g, h] = state_;
    for (int i = 0; i < 64; ++i) {
        const uint32_t sum1 = rotate_right(e, 6) ^ rotate_right(e, 11) ^ rotate_right(e, 25);
        const uint32_t sum0 = rotate_right(a, 2) ^ rotate_right(a, 13) ^ rotate_right(a, 22);
        const uint32_t t1 = h + sum1 + ((e & f) ^ (~e & g)) + K[i] + w[i];
        const uint32_t t2 = sum0 + ((a & b) ^ (a & c) ^ (b & c));
        h = g;
        g = f;
        f = e;
        e = d + t1;
        d = c;
        c = b;
        b = a;
        a = t1 + t2;
    }
    const uint32_t result[] = {a, b, c, d, e, f, g, h};
    for (int i = 0; i < 8; ++i) state_[i] += result[i];
}

void Sha256::update(const void* data, size_t bytes) {
    auto src = static_cast<const uint8_t*>(data);
    const size_t used = bytes_ % 64;
    bytes_ += bytes;
    if (used) {
        const size_t take = std::min(bytes, 64 - used);
        std::memcpy(buffer_.data() + used, src, take);
        if (used + take == 64) compress(buffer_.data());
        src += take;
        bytes -= take;
    }
    while (bytes >= 64) {
        compress(src);
        src += 64;
        bytes -= 64;
    }
    if (bytes) std::memcpy(buffer_.data(), src, bytes);
}

Sha256::Digest Sha256::digest() const {
    Sha256 final = *this;
    uint8_t padding[72] = {0x80};
    const size_t length_offset = 64 - ((bytes_ + 8) % 64);
    const uint64_t bits = bytes_ * 8;
    for (int i = 0; i < 8; ++i) padding[length_offset + i] = static_cast<uint8_t>(bits >> (56 - 8 * i));
    final.update(padding, length_offset + 8);
    Digest result;
    for (size_t i = 0; i < result.size(); ++i) {
        result[i] = static_cast<uint8_t>(final.state_[i / 4] >> (24 - 8 * (i % 4)));
    }
    return result;
}

}  // namespace mikiri
