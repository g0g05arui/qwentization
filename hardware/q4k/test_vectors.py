#!/usr/bin/env python3
"""Layout and program tests; RTL/gate equivalence is checked by run_baseline."""
import tempfile
from pathlib import Path
import unittest

from vectors import decode_reference, generate, pack_codes, pack_metadata


class LayoutTests(unittest.TestCase):
    def test_every_metadata_value_at_every_position(self):
        for j in range(8):
            for value in range(64):
                scales, mins = [0] * 8, [0] * 8
                scales[j], mins[j] = value, 63 - value
                block = b"\0" * 4 + pack_metadata(scales, mins) + bytearray(128)
                self.assertEqual(decode_reference(block)[:2], (scales, mins))

    def test_every_code_at_every_position(self):
        for i in range(256):
            for value in range(16):
                codes = [0] * 256
                codes[i] = value
                block = bytearray(16) + pack_codes(codes)
                self.assertEqual(decode_reference(block)[2], codes)

    def test_programs_compute_identical_results(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            packed = generate(root / "packed", 471, 16, "packed", directed=True)
            plain = generate(root / "plain", 471, 16, "predecoded", directed=True)
            self.assertEqual((root / "packed/expected.hex").read_bytes(),
                             (root / "plain/expected.hex").read_bytes())
            self.assertEqual(packed["cycles"] // 16, 584)
            self.assertEqual(plain["cycles"] // 16, 440)


if __name__ == "__main__":
    unittest.main()
