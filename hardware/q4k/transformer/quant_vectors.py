"""Descriptor-driven GGML operand streams and an independent binary32 reference."""
from dataclasses import dataclass
import random
import struct

from measure_fp import FMA, half
from quant_program import metadata_program, weight_program
from vectors import pack_codes, pack_metadata, word

LLAMA_REVISION = "a4d4f2fd4ec85ec6a0a9ece4870416c1b6cc24f5"
IQ_TABLE = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)


@dataclass(frozen=True)
class Address:
    """Start byte and bit contributions from the logical index."""
    base: int
    byte: tuple = ()
    bit: tuple = ()
    lsb: int = 0

    def select(self, index):
        def weighted(terms):
            return sum(((index >> shift) & mask) * stride for shift, mask, stride in terms)
        return self.base + weighted(self.byte), self.lsb + weighted(self.bit)


@dataclass(frozen=True)
class Scale:
    low: Address | None = None
    high: Address | None = None
    mask: int = 0
    bias: int = 0
    signed: bool = False
    literal: int = 1

    def packet(self, block, group):
        low, lp = self.low.select(group) if self.low else (0, 0)
        high, hp = self.high.select(group) if self.high else (0, 0)
        raw = block[low] if self.low else self.literal
        extension = word(block[high:high+2]) if self.high else 0
        extended_mask = 3 if self.high else 0
        return (raw | (extension << 8) | (lp << 24) | (hp << 27) |
                ((self.mask if self.low else 255) << 31) | (extended_mask << 39) |
                (self.bias << 41) | (self.signed << 47))


@dataclass(frozen=True)
class Format:
    size: int
    weights: int
    group: int
    bits: int
    low: Address
    d: int = 0
    offset: int | None = None
    high: Address | None = None
    high_bits: int = 0
    bias: int = 0
    signed: bool = False
    table: bool = False
    local: tuple = (Scale(),)
    minimum: tuple = ()


LOW_32 = ((0, 15, 1),)
BIT_32 = ((4, 1, 4),)
LOW_K = ((0, 31, 1), (6, 3, 32))
BIT_K = ((5, 1, 4),)
SCALES_K = (
    Scale(Address(4, ((0, 3, 1),)), mask=63),
    Scale(Address(12, ((0, 3, 1),)), Address(4, ((0, 3, 1),), lsb=6), mask=15),
)
MINS_K = (
    Scale(Address(8, ((0, 3, 1),)), mask=63),
    Scale(Address(12, ((0, 3, 1),), lsb=4), Address(8, ((0, 3, 1),), lsb=6), mask=15),
)
FORMATS = {
    "Q8_0": Format(34, 32, 32, 8, Address(2, ((0, 31, 1),)), signed=True),
    "Q4_0": Format(18, 32, 32, 4, Address(2, LOW_32, BIT_32), bias=8),
    "Q4_1": Format(20, 32, 32, 4, Address(4, LOW_32, BIT_32), offset=2),
    "Q4_K": Format(144, 256, 32, 4, Address(16, LOW_K, BIT_K),
                   offset=2, local=SCALES_K, minimum=MINS_K),
    "Q5_K": Format(176, 256, 32, 4, Address(48, LOW_K, BIT_K),
                   offset=2, high=Address(16, ((0, 31, 1),), ((5, 7, 1),)),
                   high_bits=1, local=SCALES_K, minimum=MINS_K),
    "Q6_K": Format(210, 256, 16, 4, Address(0, ((0, 63, 1), (7, 1, 64)), ((6, 1, 4),)),
                   d=208, high=Address(128, ((0, 31, 1), (7, 1, 32)), ((5, 3, 2),)),
                   high_bits=2, bias=32, local=(Scale(Address(192, ((0, 15, 1),)), mask=255, signed=True),)),
    "IQ4_XS": Format(136, 256, 32, 4, Address(8, ((0, 15, 1), (5, 7, 16)), BIT_32),
                     table=True, local=(Scale(Address(4, ((1, 3, 1),), ((0, 1, 4),)),
                                              Address(2, bit=((0, 7, 2),)), mask=15, bias=32),)),
    "IQ4_NL": Format(18, 32, 32, 4, Address(2, LOW_32, BIT_32), table=True),
}


def pack_block(fmt, codes, local, minimum, d_raw, m_raw):
    """Encode by logical groups, independently of the operand-stream addresses."""
    d, m = d_raw.to_bytes(2, "little"), m_raw.to_bytes(2, "little")
    if fmt == "Q8_0":
        return d + bytes(q & 255 for q in codes)
    if fmt == "Q4_K":
        return d + m + pack_metadata(local, minimum) + pack_codes(codes)
    if fmt == "Q5_K":
        high = bytearray(32)
        for i, q in enumerate(codes):
            high[i % 32] |= (q >> 4) << (i // 32)
        return d + m + pack_metadata(local, minimum) + high + pack_codes([q & 15 for q in codes])
    if fmt == "Q6_K":
        low, high = bytearray(128), bytearray(64)
        for i, q in enumerate(codes):
            half_block, i = divmod(i, 128)
            plane, lane = divmod(i, 32)
            low[64 * half_block + 32 * (plane % 2) + lane] |= (q & 15) << (4 * (plane // 2))
            high[32 * half_block + lane] |= (q >> 4) << (2 * plane)
        return bytes(low + high) + bytes(s & 255 for s in local) + d
    low = bytearray()
    for i in range(0, len(codes), 32):
        low.extend(codes[i+j] | (codes[i+j+16] << 4) for j in range(16))
    if fmt == "IQ4_XS":
        biased = [s + 32 for s in local]
        high = sum((q >> 4) << (2 * i) for i, q in enumerate(biased)).to_bytes(2, "little")
        scales = bytes((biased[i] & 15) | ((biased[i+1] & 15) << 4) for i in range(0, 8, 2))
        return d + high + scales + low
    return d + (m if fmt == "Q4_1" else b"") + low


def encode_block(layout, block, activations, activation_meta):
    groups = layout.weights // layout.group
    use_min = bool(layout.minimum)
    use_offset = layout.offset is not None and not use_min
    d = word(block[layout.d:layout.d+2])
    m = word(block[layout.offset:layout.offset+2]) if layout.offset is not None else 0
    flags = int(layout.signed or layout.table) | (layout.table << 1) | (use_min << 2) | (use_offset << 3)
    yield (d | (m << 16) | (layout.bias << 32) | (((1 << layout.bits) - 1) << 40) |
           (((1 << layout.high_bits) - 1) << 48) | (layout.bits << 56) |
           ((groups - 1) << 60) | ((layout.group // 4 - 1) << 65) | (flags << 69)), []
    for g in range(groups):
        first = g * layout.group
        sx, dx = activation_meta[first // 32]
        s = layout.local[g // 4 if len(layout.local) > 1 else 0].packet(block, g)
        minimum = layout.minimum[g // 4].packet(block, g) if use_min else 0
        yield s | (minimum << 48) | (dx << 96) | (sx << 112), metadata_program(s, minimum)
        indices = range(first, first + layout.group, 4)
        if layout.table:
            # Keep both nibble planes from the same loaded word adjacent.
            half_group = layout.group // 2
            indices = [i + plane for i in range(first, first + half_group, 4)
                       for plane in (0, half_group)]
        for i in indices:
            lo, lp = layout.low.select(i)
            hi, hp = layout.high.select(i) if layout.high else (0, 0)
            high_word = word(block[hi:hi+4]) if layout.high else 0
            reuse = layout.table and lp == 4
            packet = (word(block[lo:lo+4]) | (high_word << 32) |
                      (word(activations[i:i+4]) << 64) | (lp << 96) | (hp << 99) | (reuse << 102))
            yield packet, [] if reuse else weight_program(layout, lp, hp)


def block_vectors(fmt, rng, directed_index):
    layout = FORMATS[fmt]
    size, group_size = layout.weights, layout.group
    groups = size // group_size
    has_min = fmt in ("Q4_K", "Q5_K")
    lo = -128 if fmt == "Q8_0" else 0
    hi = 127 if fmt == "Q8_0" else (1 << (layout.bits + layout.high_bits)) - 1
    s_lo, s_hi = {"Q4_K": (0, 63), "Q5_K": (0, 63), "Q6_K": (-128, 127),
                  "IQ4_XS": (-32, 31)}.get(fmt, (1, 1))
    if directed_index is not None:
        t = directed_index
        codes = [lo + (j * (1 + 2*t) + t) % (hi - lo + 1) for j in range(size)]
        xs = [(-128, 127, -13, 1, 63)[(j + t) % 5] for j in range(size)]
        local = [s_lo if (j+t) % 2 else s_hi for j in range(groups)]
        mins = [63 if has_min and (j+t) % 2 else 0 for j in range(groups)]
    else:
        codes = [rng.randint(lo, hi) for _ in range(size)]
        xs = [rng.randint(-127, 127) for _ in range(size)]
        local = [rng.randint(s_lo, s_hi) for _ in range(groups)]
        mins = [rng.randrange(64) if has_min else 0 for _ in range(groups)]
    d_raw, d = half(rng.uniform(.5, 1) * 2**rng.randrange(-12, -5))
    m_raw, m = half(rng.uniform(-1, 1) if layout.offset is not None else 0.0)
    block = pack_block(fmt, codes, local, mins, d_raw, m_raw)
    assert len(block) == layout.size
    activation_meta, dxs, sxs = [], [], []
    for k in range(size // 32):
        value = (0.0, 2**-24, .25, .125)[directed_index] if directed_index is not None else (
            rng.uniform(.5, 1) * 2**rng.randrange(-9, -2)
        )
        x_raw, dx = half(value)
        sx_raw, sx = half(dx * sum(xs[k*32:k*32+32]) if fmt == "Q4_1" else 0.0)
        activation_meta.append((sx_raw, x_raw))
        dxs.append(dx)
        sxs.append(sx)
    if layout.table:
        codes = [IQ_TABLE[q] for q in codes]
    elif fmt in ("Q4_0", "Q6_K"):
        bias = 8 if fmt == "Q4_0" else 32
        codes = [q - bias for q in codes]
    a = b = 0.0
    for g in range(groups):
        first = g * group_size
        qg, xg = codes[first:first+group_size], xs[first:first+group_size]
        a = FMA(dxs[first // 32], local[g] * sum(q*x for q, x in zip(qg, xg)), a)
        if has_min:
            b = FMA(dxs[first // 32], mins[g] * sum(xg), b)
    result = FMA(d, a, 0.0)
    if has_min:
        result = FMA(-m, b, result)
    elif fmt == "Q4_1":
        result = FMA(m, sxs[0], result)
    return list(encode_block(layout, block, xs, activation_meta)), struct.pack(">f", result).hex()


def generate_program(directory, formats, mode, seed, period, directed=False):
    rng = random.Random(seed)
    packets = [(1 << 128) | word(IQ_TABLE)]  # runtime codebook configuration
    outputs, instructions, seen = [], [], {}
    for fmt in formats:
        index = seen.get(fmt, 0)
        block, result = block_vectors(fmt, rng, index if directed and index < 4 else None)
        seen[fmt] = index + 1
        for packet, program in block:
            packets.append(packet)
            instructions.extend(program)
        outputs.append(result)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "program.hex").write_text("".join(f"{packet:033x}\n" for packet in packets))
    (directory / "uops.hex").write_text("".join(f"{instruction:013x}\n" for instruction in instructions))
    (directory / "expected.hex").write_text("\n".join(outputs) + "\n")
    return dict(mode=mode, seed=seed, blocks=len(outputs), subblocks=len(outputs),
                outputs=len(outputs), unpack_uops=len(instructions), clock_period_ps=period)
