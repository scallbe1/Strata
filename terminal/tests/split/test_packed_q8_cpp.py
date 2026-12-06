"""Compile the host-side packed Q8 layout contract without CUDA."""
import pathlib
import shutil
import subprocess
import tempfile
import unittest

SRC = pathlib.Path(__file__).resolve().parents[3] / "engine/src/split/src"


@unittest.skipUnless(shutil.which("g++"), "requires g++")
class PackedQ8Cpp(unittest.TestCase):
    def test_index_and_strided_tensor(self):
        code = r'''
#include "packed_q8.hpp"
#include "gguf.hpp"
#include <cassert>
#include <sstream>
int main() {
    std::istringstream s("# strata native experts v3:\n0 8 8 0 3264 0 0 0\n1 8 8 6528 3264 0 0 0\n");
    auto p = fnx::packed_q8_layout(s, 13056, 2, 2, 32, 32);
    assert(p.matrix == 1088 && p.blob == 3264 && p.offsets[1] == 6528);
    std::ostringstream legacy;
    legacy << "# strata native experts v3: layer gu_type d_type offset blob_bytes\n";
    for (int l = 0; l < 48; ++l) legacy << l << " 8 8 " << (uint64_t)l * 2673868800ULL << " 5222400\n";
    std::istringstream real(legacy.str());
    const auto actual = fnx::packed_q8_layout(real, 128345702400ULL);
    assert(actual.blob == 5222400 && actual.offsets.back() == 47 * 2673868800ULL);
    std::istringstream truncated("# strata native experts v3:\n0 8 8 0 3264 0\n");
    try { fnx::packed_q8_layout(truncated, 6528, 1, 2, 32, 32); return 2; } catch (const std::runtime_error&) {}
    fnx::Tensor t;
    t.expert_stride = p.blob;
    assert(t.matrix_stride() == 3264);
    std::istringstream bad("# strata native experts v5:\n");
    try { fnx::packed_q8_layout(bad, 0); return 1; } catch (const std::runtime_error&) {}
}
'''
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp)
            (p / "test.cpp").write_text(code)
            subprocess.run(["g++", "-std=c++17", "-DFNX_27B=0", "-I", str(SRC), str(p/"test.cpp"),
                            str(SRC/"gguf.cpp"), "-pthread", "-o", str(p/"test")], check=True)
            subprocess.run([str(p/"test")], check=True)

    def test_native_bf16_projection_storage_abi(self):
        code = r'''
#include "model.hpp"
#include <cassert>
#include <type_traits>
int main() {
    using fnx::Q8S;
    static_assert(sizeof(Q8S) == 2 * sizeof(void*));
    static_assert(std::is_trivially_copyable<Q8S>::value);
    int8_t q = 0;
    uint16_t d = 0x3f80;  // BF16 1.0
    assert(!Q8S{}.native_bf16());
    assert(!(Q8S{&q, &d}.native_bf16()));
    Q8S native{reinterpret_cast<int8_t*>(&d), nullptr};
    assert(native.native_bf16());
    assert(*reinterpret_cast<uint16_t*>(native.q) == 0x3f80);
}
'''
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp)
            (p / "test.cpp").write_text(code)
            subprocess.run(["g++", "-std=c++17", "-DFNX_27B=0", "-DFNX_NCARD=4", "-I", str(SRC),
                            str(p / "test.cpp"), "-o", str(p / "test")], check=True)
            subprocess.run([str(p / "test")], check=True)
