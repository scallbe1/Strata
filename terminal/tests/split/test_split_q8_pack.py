import io
import unittest
from tools.split_q8_pack import _parse_layout, q8_matrix_bytes, Q8ExpertLayout


class PackedQ8(unittest.TestCase):
    def setUp(self):
        self.blob = q8_matrix_bytes(32, 32) * 3
        self.text = ("# strata native experts v3: layer gu_type d_type offset blob_bytes gate_off up_off down_off\n"
                     f"0 8 8 0 {self.blob} 0 0 0\n"
                     f"1 8 8 {2*self.blob} {self.blob} 0 0 0\n")

    def parse(self, text=None, size=None):
        return _parse_layout(self.text if text is None else text, 4*self.blob if size is None else size,
                             layers=2, experts=2, hidden=32, ff=32)

    def test_exact_raw_slices(self):
        layout = self.parse()
        role_size = self.blob // 3
        raw = b"".join(bytes([i])*role_size for i in range(12))
        for layer in range(2):
            for expert in range(2):
                for i, role in enumerate(("gate", "up", "down")):
                    self.assertEqual(layout.read_role(io.BytesIO(raw), layer, expert, role),
                                     bytes([(layer*2+expert)*3+i])*role_size)

    def test_rejects_invalid_layouts(self):
        for text in (self.text.replace("v3:", "v5:"), self.text.replace("0 8 8", "0 8 2"),
                     self.text.replace(f"1 8 8 {2*self.blob}", "1 8 8 0"), self.text.splitlines()[0]):
            with self.assertRaises(ValueError):
                self.parse(text=text)
        with self.assertRaises(ValueError):
            self.parse(size=4*self.blob-1)

    def test_legacy_v3_actual_q8_index(self):
        blob = 5222400
        layer_stride = 2673868800
        total = 128345702400
        header = "# strata native experts v3: layer gu_type d_type offset blob_bytes"
        index = header + "\n" + "\n".join(f"{l} 8 8 {l*layer_stride} {blob}" for l in range(48))
        layout = _parse_layout(index, total, layers=48, experts=512, hidden=2560, ff=640)
        self.assertEqual(layout.span(47, 511, "down"), (total - 1740800, 1740800))
        for invalid in (index.replace("v3:", "v4:"), index.replace("0 8 8 0 5222400", "0 8 8 0 5222400 0")):
            with self.assertRaises(ValueError):
                _parse_layout(invalid, total, layers=48, experts=512, hidden=2560, ff=640)

    def test_checked_access(self):
        layout = self.parse()
        with self.assertRaises(IndexError):
            layout.span(2, 0, "gate")
        with self.assertRaises(ValueError):
            layout.read_role(io.BytesIO(b""), 0, 0, "gate")
        with self.assertRaises(ValueError):
            layout.span(0, 0, "other")

    def test_production_geometry(self):
        role = q8_matrix_bytes(2560, 640)
        self.assertEqual(role, q8_matrix_bytes(640, 2560))
        self.assertAlmostEqual(48 * 512 * 3 * role / (1<<30), 119.53125)


if __name__ == "__main__":
    unittest.main()
