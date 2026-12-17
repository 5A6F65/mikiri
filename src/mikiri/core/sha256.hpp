// Incremental SHA-256 for immutable package and event-prefix identities.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace mikiri {

class Sha256 {
public:
    using Digest = std::array<uint8_t, 32>;
    void update(const void* data, size_t bytes);
    Digest digest() const;

private:
    void compress(const uint8_t* block);
    std::array<uint32_t, 8> state_{
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    };
    std::array<uint8_t, 64> buffer_{};
    uint64_t bytes_ = 0;
};

}  // namespace mikiri
