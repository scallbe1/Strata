// Exact host-side widening of the native Strata embedding sidecars.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
namespace fnx {
inline void decode_bf16_row(const uint8_t* src, int n, float* dst) {
    for (int j = 0; j < n; ++j) {
        const uint32_t bits = ((uint32_t) src[j * 2] | ((uint32_t) src[j * 2 + 1] << 8)) << 16;
        std::memcpy(dst + j, &bits, sizeof(bits));
    }
}
// Matches native Strata's fp8_e4m3_dequant_row, including its NaN-as-zero rule.
inline void decode_fp8_row(const uint8_t* src, int n, float scale, float* dst) {
    struct Table {
        float v[256];
        Table() {
            for (int x = 0; x < 256; ++x) {
                const int e = (x >> 3) & 15, m = x & 7;
                const float f = e == 15 && m == 7 ? 0.0f :
                    e == 0 ? std::ldexp((float) m / 8.0f, -6) :
                    std::ldexp(1.0f + (float) m / 8.0f, e - 7);
                v[x] = x & 128 ? -f : f;
            }
        }
    };
    static const Table table;
    for (int j = 0; j < n; ++j) dst[j] = table.v[src[j]] * scale;
}
} // namespace fnx
