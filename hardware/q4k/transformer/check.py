#!/usr/bin/env python3
"""Verify the transformer, map it to ASAP7, and verify the mapped cells."""
import json
from pathlib import Path
import random
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from vectors import pack_codes, pack_metadata, word
from run_baseline import merge_libraries

BUILD = HERE / "build"


def run(command, name):
    result = subprocess.run(list(map(str, command)), capture_output=True, text=True)
    (BUILD / name).write_text(result.stdout + result.stderr)
    if result.returncode:
        sys.exit((result.stdout + result.stderr)[-5000:])


def main():
    BUILD.mkdir(exist_ok=True)
    rng, cases = random.Random(471), []
    # Exhaust all metadata values and code values, at every sub-block position.
    for block in range(256):
        scales = [rng.randrange(64) for _ in range(8)]
        mins = [rng.randrange(64) for _ in range(8)]
        codes = [rng.randrange(16) for _ in range(256)]
        if block < 64:
            scales = [(block + 7*j) % 64 for j in range(8)]
            mins = [(63 - block + 11*j) % 64 for j in range(8)]
        if block < 16:
            codes = [(block + i + i//32) % 16 for i in range(256)]
        meta = int.from_bytes(pack_metadata(scales, mins), "little")
        packed = pack_codes(codes)
        for j in range(8):
            for group in range(8):
                raw = word(packed[32*(j//2)+4*group:32*(j//2)+4*group+4])
                expected = word(codes[32*j+4*group:32*j+4*group+4])
                value = (j << 172) | (meta << 76) | (raw << 44)
                value |= (expected << 12) | (scales[j] << 6) | mins[j]
                cases.append(f"{value:044x}\n")
    vectors = BUILD / "vectors.hex"
    vectors.write_text("".join(cases))
    liberty, _ = merge_libraries()  # reuse the pinned baseline library setup
    script = BUILD / "synth.ys"
    script.write_text(f"""
read_liberty -lib {liberty}
read_verilog -sv {HERE / 'q4k_transformer.sv'}
synth -top q4k_transformer -flatten
dfflibmap -liberty {liberty}
abc -liberty {liberty}
clean
check -assert
stat -liberty {liberty}
write_verilog -noattr -noexpr {BUILD / 'mapped.v'}
design -reset
read_liberty -ignore_miss_func -ignore_miss_dir {liberty}
write_verilog {BUILD / 'cells.v'}
""")
    run(["yosys", "-s", script], "synthesis.log")
    for name, sources in [
        ("rtl", [HERE / "q4k_transformer.sv"]),
        ("gate", [BUILD / "mapped.v", BUILD / "cells.v"]),
    ]:
        binary = BUILD / name
        run(["iverilog", "-g2012", "-s", "testbench", "-o", binary,
             *sources, HERE / "testbench.sv"], f"{name}_compile.log")
        run(["vvp", binary, f"+vectors={vectors}", f"+count={len(cases)}"], f"{name}_test.log")
        print((BUILD / f"{name}_test.log").read_text().splitlines()[0])
    (HERE / "checks.json").write_text(json.dumps({
        "packets_per_simulation": len(cases), "weights_per_packet": 4,
        "rtl": "passed", "mapped_cells": "passed",
        "tested": ["all 8 sub-blocks", "all 64 metadata values", "all 16 codes",
                   "random inputs", "full-rate throughput", "bubbles", "backpressure", "reset"],
        "transformer_energy": "not measured; not integrated with baseline arithmetic",
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
