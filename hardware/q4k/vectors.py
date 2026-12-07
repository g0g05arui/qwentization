#!/usr/bin/env python3
"""Independent Q4_K layout reference and instruction stream generator."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random

NOP, MOV, AND, OR, SRL, SLL, ADD, MUL, DP4A = range(9)
NAMES = ["nop", "mov", "and", "or", "srl", "sll", "add", "mul", "dp4a"]
MASK = (1 << 32) - 1


def pack_metadata(scales, mins):
    """Inverse of ggml's get_scale_min_k4; no decoding algorithm shared."""
    packed = bytearray(12)
    for j in range(4):
        packed[j] = scales[j] | ((scales[j + 4] >> 4) << 6)
        packed[j + 4] = mins[j] | ((mins[j + 4] >> 4) << 6)
        packed[j + 8] = (scales[j + 4] & 15) | ((mins[j + 4] & 15) << 4)
    return packed


def pack_codes(codes):
    packed = bytearray(128)
    for group in range(4):
        for lane in range(32):
            packed[group * 32 + lane] = codes[group * 64 + lane] | (codes[group * 64 + lane + 32] << 4)
    return packed


def decode_reference(block):
    """Direct reference corresponding to ggml's Q4_K layout."""
    metadata, packed = block[4:16], block[16:]
    scales, mins, codes = [], [], []
    for j in range(8):
        if j < 4:
            scale, minimum = metadata[j] & 63, metadata[j + 4] & 63
        else:
            scale = (metadata[j + 4] & 15) | ((metadata[j - 4] >> 6) << 4)
            minimum = (metadata[j + 4] >> 4) | ((metadata[j] >> 6) << 4)
        scales.append(scale)
        mins.append(minimum)
        codes.extend((packed[(j // 2) * 32 + i] >> (4 * (j % 2))) & 15 for i in range(32))
    return scales, mins, codes


def word(values):
    return int.from_bytes(bytes(v & 255 for v in values), "little")


class Program:
    def __init__(self):
        self.instructions = []
        self.expected = []
        self.counts = Counter()
        self.registers = [0] * 8
        self.phase = "setup"
        self.phases = Counter()

    def emit(self, op, dst=0, a=0, b=0, data=None, commit=False):
        encoded = (op << 43) | (dst << 40) | (a << 37) | (b << 34)
        encoded |= (int(data is not None) << 33) | (int(commit) << 32) | ((data or 0) & MASK)
        self.instructions.append(f"{encoded:012x}\n")
        self.counts[NAMES[op]] += 1
        self.phases[self.phase] += 1
        av, bv = self.registers[a], self.registers[b] if data is None else data & MASK
        signed = lambda x: x - (1 << 32) if x & (1 << 31) else x
        if op == MOV: value = bv
        elif op == AND: value = av & bv
        elif op == OR: value = av | bv
        elif op == SRL: value = av >> (bv & 31)
        elif op == SLL: value = av << (bv & 31)
        elif op == ADD: value = av + bv
        elif op == MUL: value = signed(av) * signed(bv)
        elif op == DP4A:
            value = 0
            for k in range(4):
                x = (bv >> (8 * k)) & 255
                value += ((av >> (8 * k)) & 255) * (x - 256 if x >= 128 else x)
        else: value = 0
        if op != NOP:
            self.registers[dst] = value & MASK

    def subblock(self, block, xs, j, expected_codes, scale, minimum, predecoded):
        meta, qs = block[4:16], block[16:]
        self.phase = "metadata"
        if predecoded:
            self.emit(MOV, 2, data=scale)
            self.emit(MOV, 3, data=minimum)
        elif j < 4:
            self.emit(MOV, 2, data=meta[j])
            self.emit(AND, 2, a=2, data=63)
            self.emit(MOV, 3, data=meta[j + 4])
            self.emit(AND, 3, a=3, data=63)
        else:
            self.emit(MOV, 2, data=meta[j + 4])
            self.emit(AND, 2, a=2, data=15)
            self.emit(MOV, 6, data=meta[j - 4])
            self.emit(SRL, 6, a=6, data=6)
            self.emit(SLL, 6, a=6, data=4)
            self.emit(OR, 2, a=2, b=6)
            self.emit(MOV, 3, data=meta[j + 4])
            self.emit(SRL, 3, a=3, data=4)
            self.emit(MOV, 7, data=meta[j])
            self.emit(SRL, 7, a=7, data=6)
            self.emit(SLL, 7, a=7, data=4)
            self.emit(OR, 3, a=3, b=7)
        self.phase = "accumulator_setup"
        self.emit(MOV, 0, data=0)
        self.emit(MOV, 1, data=0)
        self.emit(MOV, 7, data=0x01010101)
        for g in range(8):
            self.phase = "codes"
            if predecoded:
                self.emit(MOV, 4, data=word(expected_codes[g * 4:g * 4 + 4]))
            else:
                offset = (j // 2) * 32 + g * 4
                self.emit(MOV, 4, data=word(qs[offset:offset + 4]))
                if j & 1:
                    self.emit(SRL, 4, a=4, data=4)
                self.emit(AND, 4, a=4, data=0x0F0F0F0F)
            self.phase = "dot_products"
            self.emit(MOV, 5, data=word(xs[g * 4:g * 4 + 4]))
            self.emit(DP4A, 6, a=4, b=5)
            self.emit(ADD, 0, a=0, b=6)
            self.emit(DP4A, 6, a=7, b=5)
            self.emit(ADD, 1, a=1, b=6)
        self.phase = "scale_correction"
        self.emit(MUL, 6, a=0, b=2)
        self.emit(MUL, 7, a=1, b=3, commit=True)
        expected_a = scale * sum(q * x for q, x in zip(expected_codes, xs))
        expected_b = minimum * sum(xs)
        assert self.registers[6:8] == [expected_a & MASK, expected_b & MASK]
        self.expected.append(f"{expected_a & MASK:08x} {expected_b & MASK:08x}\n")


def workload(seed, blocks, directed=False):
    """Yield packed blocks and their logical values in measurement order."""
    rng = random.Random(seed)
    for index in range(blocks):
        scales = [rng.randrange(64) for _ in range(8)]
        mins = [rng.randrange(64) for _ in range(8)]
        codes = [rng.randrange(16) for _ in range(256)]
        xs = [rng.randrange(-128, 128) for _ in range(256)]
        if directed:
            case = index % 8
            if case < 4:
                scales = [0 if case == 0 else 63] * 8
                mins = [63] * 8
                codes = [0 if case == 1 else 15] * 256
                xs = [-128 if case < 3 else 127] * 256
            elif case == 4:
                scales = [1 << (j % 6) for j in range(8)]
                mins = [63 ^ s for s in scales]
                codes = [i % 16 for i in range(256)]
                xs = [-128 if i & 1 else 127 for i in range(256)]
            elif case == 5:
                xs = [0] * 256
        # Real layout including two untouched FP16 global scales. Those scales
        # are deliberately excluded from the integer core's energy boundary.
        block = bytes.fromhex("003c003c") + pack_metadata(scales, mins) + pack_codes(codes)
        assert len(block) == 144
        assert decode_reference(block) == (scales, mins, codes)
        yield block, xs, codes, scales, mins


def generate(out, seed, blocks, mode, directed=False):
    out.mkdir(parents=True, exist_ok=True)
    program = Program()
    for block, xs, codes, scales, mins in workload(seed, blocks, directed):
        for j in range(8):
            program.subblock(block, xs[j * 32:j * 32 + 32], j,
                             codes[j * 32:j * 32 + 32], scales[j], mins[j],
                             predecoded=(mode == "predecoded"))
    (out / "program.hex").write_text("".join(program.instructions))
    (out / "expected.hex").write_text("".join(program.expected))
    manifest = {
        "seed": seed, "blocks": blocks, "mode": mode, "directed": directed,
        "subblocks": len(program.expected), "cycles": len(program.instructions),
        "instructions": dict(program.counts), "phases": dict(program.phases),
        "clock_period_ps": 2000, "begin_ps": 8000,
        "end_ps": 8000 + 2000 * len(program.instructions),
        "workload": "synthetic uniformly sampled codes, metadata, and signed INT8 activations",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=471)
    parser.add_argument("--blocks", type=int, default=16)
    parser.add_argument("--mode", choices=["packed", "predecoded"], default="packed")
    parser.add_argument("--directed", action="store_true")
    args = parser.parse_args()
    print(json.dumps(generate(args.out, args.seed, args.blocks, args.mode, args.directed), indent=2))
