import pathlib
import shutil
import subprocess
import tempfile
import unittest

SRC = pathlib.Path(__file__).resolve().parents[3] / "engine/src/split/src"

@unittest.skipUnless(shutil.which("g++"), "requires g++")
class EmbeddingRowsCpp(unittest.TestCase):
    def test_bf16_and_fp8_exact_values(self):
        code = r'''
#include "embedding_rows.hpp"
#include "tensor_convert.hpp"
#include <cassert>
#include <cmath>
int main() {
    const uint8_t bf[] = {0x80, 0x3f, 0x00, 0xc0, 0x01, 0x00, 0x00, 0x80};
    float out[8];
    fnx::decode_bf16_row(bf, 4, out);
    assert(out[0] == 1 && out[1] == -2 && out[2] == std::ldexp(1.f, -133));
    assert(out[3] == 0 && std::signbit(out[3]));
    assert(fnx::conv::packed_float32_consumer("blk.0.ffn_gate_inp_shexp.weight"));
    assert(fnx::conv::packed_float32_consumer("blk.0.hc_attn_norm.weight"));
    assert(!fnx::conv::packed_float32_consumer("blk.0.ffn_gate_shexp.weight"));
    assert(!fnx::conv::packed_float32_consumer("token_embd.weight"));
    fnx::Tensor t;
    t.name = "blk.0.ffn_gate_inp_shexp.weight";
    t.type = fnx::T_BF16; t.ne[0] = 4; t.ne[1] = t.ne[2] = t.ne[3] = 1;
    t.nbytes = sizeof bf; t.data = bf;
    std::vector<uint8_t> widened;
    fnx::conv::convert(t, fnx::T_F32, widened);
    assert(t.nbytes == 16 && t.type == fnx::T_F32 && t.shard == -1);
    assert(std::memcmp(widened.data(), out, 16) == 0);
    const uint8_t fp[] = {0x38, 0xb8, 0x01, 0x7e, 0x7f, 0x80, 0x08, 0x40};
    fnx::decode_fp8_row(fp, 8, 2.0f, out);
    assert(out[0] == 2 && out[1] == -2 && out[2] == std::ldexp(1.f, -8));
    assert(out[3] == 896 && out[4] == 0 && std::signbit(out[5]));
    assert(out[6] == std::ldexp(1.f, -5) && out[7] == 4);
}
'''
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp)
            (p/"test.cpp").write_text(code)
            subprocess.run(["g++", "-std=c++17", "-DFNX_27B=0", "-I", str(SRC), str(p/"test.cpp"), str(SRC/"gguf.cpp"), "-pthread", "-o", str(p/"test")], check=True)
            subprocess.run([str(p/"test")], check=True)
