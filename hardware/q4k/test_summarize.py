#!/usr/bin/env python3
"""Check energy units and reject invalid timing/activity normalization."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import summarize


class SummaryTests(unittest.TestCase):
    def setUp(self):
        # Keep temporary test data inside the ignored experiment build directory.
        build = Path(__file__).resolve().parent / "build"
        build.mkdir(exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=build)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        (self.root / "synthesis.log").write_text("Chip area for module 'test': 10.0\n")
        for mode, cycles in [("packed", 584), ("predecoded", 440)]:
            folder = self.root / f"{mode}_471"
            folder.mkdir()
            manifest = dict(mode=mode, seed=471, blocks=1, subblocks=8,
                            cycles=cycles, begin_ps=8000, end_ps=8000 + cycles * 2000,
                            clock_period_ps=2000)
            (folder / "manifest.json").write_text(json.dumps(manifest))
            (folder / "power.json").write_text(json.dumps({
                "Total": {"internal": 1e-3, "switching": 1e-3, "leakage": 1e-6},
            }))
            (folder / "openroad.log").write_text(
                "worst slack max 100.0\nvcd 1000\nunannotated 0\n")
            (folder / "gate_simulation.log").write_text(
                f"PASS outputs=8 cycles={cycles} begin_ps=8000 end_ps={manifest['end_ps']}\n")

    def summarize(self):
        with patch("sys.argv", ["summarize", "--results", str(self.root)]):
            with contextlib.redirect_stdout(io.StringIO()):
                summarize.main()

    def test_energy_units(self):
        self.summarize()
        result = json.loads((self.root / "summary.json").read_text())
        # 2 mW * (584 * 2 ns) = 2336 pJ per completed block.
        self.assertAlmostEqual(result["packed"]["mean_dynamic_pj_per_block"], 2336)
        self.assertAlmostEqual(result["incremental_unpacking"]["mean_dynamic_pj_per_block"], 576)

    def test_reject_inconsistent_simulation_duration(self):
        (self.root / "packed_471/gate_simulation.log").write_text(
            "PASS outputs=8 cycles=584 begin_ps=8000 end_ps=999999\n")
        with self.assertRaisesRegex(RuntimeError, "time-window mismatch"):
            self.summarize()

    def test_reject_timing_violation(self):
        (self.root / "packed_471/openroad.log").write_text(
            "worst slack max -1.0\nvcd 1000\nunannotated 0\n")
        with self.assertRaisesRegex(RuntimeError, "Clock target not met"):
            self.summarize()

    def test_reject_missing_activity(self):
        (self.root / "packed_471/openroad.log").write_text(
            "worst slack max 100.0\nvcd 999\nunannotated 1\n")
        with self.assertRaisesRegex(RuntimeError, "Incomplete VCD"):
            self.summarize()


if __name__ == "__main__":
    unittest.main()
