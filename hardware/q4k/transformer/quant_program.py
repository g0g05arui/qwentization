"""Lower packed operands to generic 32-bit integer instructions."""

SHR, SHL, AND, OR, AND_OR, ADD, PRMT = range(7)
RAW_LO, RAW_HI, TABLE0, TABLE1, TABLE2, TABLE3, IMM = range(6, 13)
WEIGHTS, REUSABLE, METADATA = range(6, 9)


class Program:
    def __init__(self):
        self.instructions = []

    def emit(self, op, dest, a, b=IMM, c=IMM, immediate=0):
        self.instructions.append(
            (op << 48) | (dest << 44) | (a << 40) | (b << 36) | (c << 32) |
            (immediate & 0xffffffff)
        )

    def shift(self, dest, src, right):
        """Return src directly when the compile-time shift is zero."""
        if not right:
            return src
        self.emit(SHR if right > 0 else SHL, dest, src, immediate=abs(right))
        return dest

    def finish(self):
        self.instructions[-1] |= 1 << 51
        return self.instructions


def metadata_program(scale, minimum):
    hi = (scale >> 39) & 3
    low_mask, low_pos = (scale >> 31) & 255, (scale >> 24) & 7
    min_mask, min_pos = (minimum >> 31) & 255, (minimum >> 24) & 7
    bias = (scale >> 41) & 63
    if low_mask == 255 and not min_mask:
        return []  # signed byte load, or literal scale

    program = Program()
    dest = METADATA if not (hi or bias) else 0
    low = program.shift(0, RAW_LO, low_pos)
    if min_mask and min_pos != low_pos:
        high_low = program.shift(1, RAW_LO, min_pos)
        program.emit(AND, 0, low, immediate=low_mask)
        program.emit(AND_OR, dest, high_low, c=0, immediate=min_mask << 16)
    else:
        program.emit(AND, dest, low, immediate=low_mask | (min_mask << 16))
    if hi:
        # The descriptor gives the source positions of the two fragments.
        # K scale and minimum share the same high-fragment position.
        high_mask = hi | (((minimum >> 39) & 3) << 16)
        high = program.shift(1, RAW_HI, ((scale >> 27) & 15) - 4)
        program.emit(AND_OR, 0 if bias else METADATA, high, c=0, immediate=high_mask << 4)
    if bias:
        program.emit(ADD, METADATA, 0, immediate=-bias)
    return program.finish()


def weight_program(layout, low_pos, high_pos):
    if layout.bits == 8 and not layout.high_bits and not layout.table:
        return []  # byte-aligned load feeds the MAC directly
    if layout.table:
        # Match llama.cpp's PRMT lowering across all eight nibbles in a word.
        # Both output words are used, with selectors 0x6420 and 0x7531.
        program = Program()
        program.emit(AND, 0, RAW_LO, immediate=0x88888888)
        program.shift(0, 0, 1)
        program.emit(OR, 0, 0, immediate=0x32103210)
        program.shift(1, RAW_LO, 16)
        program.shift(2, 0, 16)
        program.emit(PRMT, 3, TABLE0, TABLE1, RAW_LO)
        program.emit(PRMT, 4, TABLE2, TABLE3, RAW_LO)
        program.emit(PRMT, 3, 3, 4, 0)
        program.emit(PRMT, 4, TABLE0, TABLE1, 1)
        program.emit(PRMT, 5, TABLE2, TABLE3, 1)
        program.emit(PRMT, 4, 4, 5, 2)
        program.emit(PRMT, WEIGHTS, 3, 4, immediate=0x6420)
        program.emit(PRMT, REUSABLE, 3, 4, immediate=0x7531)
        return program.finish()

    program = Program()
    low = program.shift(0, RAW_LO, low_pos)
    mask = ((1 << layout.bits) - 1) * 0x01010101
    if layout.high_bits:
        high = program.shift(1, RAW_HI, high_pos - layout.bits)
        high_mask = (((1 << layout.high_bits) - 1) << layout.bits) * 0x01010101
        program.emit(AND, 1, high, immediate=high_mask)
        program.emit(AND_OR, WEIGHTS, low, c=1, immediate=mask)
    else:
        program.emit(AND, WEIGHTS, low, immediate=mask)
    return program.finish()
