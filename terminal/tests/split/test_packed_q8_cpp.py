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
