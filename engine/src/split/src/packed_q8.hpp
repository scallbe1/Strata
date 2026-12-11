// Read-only geometry of Strata native Q8_0 packs. No CUDA dependency.
#pragma once
#include <cstdint>
#include <istream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fnx {
struct PackedQ8Layout {
    uint64_t matrix, blob, total;
    std::vector<uint64_t> offsets;
};

inline PackedQ8Layout packed_q8_layout(std::istream& in, uint64_t file_bytes,
                                      int layers = 48, int experts = 512, int hidden = 2560, int ff = 640) {
    if (layers <= 0 || experts <= 0 || hidden <= 0 || ff <= 0 || hidden % 32 || ff % 32)
        throw std::runtime_error("packed Q8: invalid geometry");
    const uint64_t matrix = (uint64_t) hidden / 32 * 34 * ff;
    const uint64_t blob = matrix * 3;
    PackedQ8Layout out{matrix, blob, (uint64_t) layers * experts * blob, {}};
    std::string line;
    if (!std::getline(in, line) ||
        (line.rfind("# strata native experts v3:", 0) != 0 && line.rfind("# strata native experts v4:", 0) != 0))
        throw std::runtime_error("packed Q8: expected untransformed native_experts.txt v3/v4");
    const bool legacy_v3 = line.rfind("# strata native experts v3:", 0) == 0;
    while (std::getline(in, line)) {
        const auto first = line.find_first_not_of(" \t\r");
        if (first == std::string::npos || line[first] == '#') continue;
        std::istringstream row(line);
        uint64_t l, gu, dn, off, size;
        if (!(row >> l >> gu >> dn >> off >> size) ||
            l != out.offsets.size() || l >= (uint64_t) layers || gu != 8 || dn != 8 ||
            off != l * experts * blob || size != blob)
            throw std::runtime_error("packed Q8: incompatible role geometry or layer offset");
        row >> std::ws;
        if (!row.eof() || !legacy_v3) {
            uint64_t g, u, d;
            if (!(row >> g >> u >> d)) throw std::runtime_error("packed Q8: invalid index row");
            std::string shard, extra;
            if (row >> shard && row >> extra) throw std::runtime_error("packed Q8: invalid index row");
        }
        out.offsets.push_back(off);
    }
    if (out.offsets.size() != (size_t) layers || out.total != file_bytes)
        throw std::runtime_error("packed Q8: expert file length or layer count mismatch");
    return out;
}
}  // namespace fnx
