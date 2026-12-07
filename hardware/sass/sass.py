#!/usr/bin/env python3
# SASS-subset baseline: kernel parser, bit-exact ISA emulator, synthetic rows, independent references.
# kernels/*.sass replay llama.cpp's mul_mat_vec_q loop body (H100 sm_90) in SASS order and registers.
import ctypes, random, re, struct, sys
from collections import namedtuple
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "q4k"))
from vectors import decode_reference, pack_codes, pack_metadata  # noqa: E402

HERE, LOGS = Path(__file__).resolve().parent, Path(__file__).resolve().parents[2] / "results/llama_pc_20261112_185727"
RZ, NREGS, MASK, ONE, NEG0 = 63, 56, 0xFFFFFFFF, 0x3F800000, 0x80000000  # Q4_K uses R0..R53 -> 56 (8-reg granules)
OPS = "NOP MOV LD LOP3 SHF PRMT IMAD IMADHI IDP4A ISETP I2FP H2F FFMA FMUL FADD ST".split()
WEIGHTS, THREADS = 4096, 128  # one row; each thread runs one unrolled body (2 calls x 16 weights)
VARIANTS = {"full": set(), "no_metadata": {"meta"}, "no_mapping": {"map"}, "codes_only": {"meta", "map"}}
Ins = namedtuple("Ins", "op d a b c imm pred mod data", defaults=(RZ, RZ, RZ, RZ, 0, 0, 0, 0))

# ***** binary32 helpers (FTZ, round-to-nearest-even) *****
_fmaf = ctypes.CDLL(None).fmaf
_fmaf.argtypes, _fmaf.restype = [ctypes.c_float] * 3, ctypes.c_float
f32 = lambda b: struct.unpack("<f", struct.pack("<I", b & MASK))[0]
bits = lambda v: struct.unpack("<I", struct.pack("<f", v))[0]
ftz = lambda b: b & NEG0 if (b >> 23) & 0xFF == 0 else b
half = lambda h: bits(struct.unpack("<e", struct.pack("<H", h & 0xFFFF))[0])
hbits = lambda v: int.from_bytes(struct.pack("<e", v), "little")
i2f = lambda v: bits(float(v - (1 << 32) if v >> 31 else v))
s8 = lambda x: x - 256 if x & 128 else x
def fma(a, b, c):
  r = bits(_fmaf(*(f32(ftz(v)) for v in (a, b, c))))
  assert (r >> 23) & 0xFF != 0xFF, "Inf/NaN"
  return ftz(r)

# ***** ISA: semantics implemented by sass_baseline.sv *****
ALU = {
  "MOV": lambda a, b, c, m, x: b, "LD": lambda a, b, c, m, x: x, "SHF": lambda a, b, c, m, x: c >> (b & 31),
  "LOP3": lambda a, b, c, m, x: sum((m >> ((a >> i & 1) << 2 | (b >> i & 1) << 1 | c >> i & 1) & 1) << i for i in range(32)),
  "PRMT": lambda a, b, c, m, x: sum(((c << 32 | a) >> 8 * (b >> 4 * k & 7) & 255) << 8 * k for k in range(4)),
  "IMAD": lambda a, b, c, m, x: a * b + c, "IMADHI": lambda a, b, c, m, x: (a * b >> 32) + c,
  "IDP4A": lambda a, b, c, m, x: c + sum(s8(a >> 8 * k & 255) * s8(b >> 8 * k & 255) for k in range(4)),
  "I2FP": lambda a, b, c, m, x: i2f(a), "H2F": lambda a, b, c, m, x: half(a >> 16 if m else a),
  "FFMA": lambda a, b, c, m, x: fma(a, b, c ^ m << 31), "FMUL": lambda a, b, c, m, x: fma(a, b, NEG0),
  "FADD": lambda a, b, c, m, x: fma(a, ONE, b)}

def execute(prog):
  r, p0, out, off = [0] * 64, False, [], 0
  for i in prog:
    a, b, c = r[i.a], i.data if i.imm else r[i.b], r[i.c]
    off += i.pred and not p0
    if i.op == "ISETP": p0 = (a ^ NEG0) > (b ^ NEG0)  # signed >
    elif i.op == "ST": out.append(a)
    elif i.op in ALU and (not i.pred or p0) and i.d < NREGS: r[i.d] = ALU[i.op](a, b, c, i.mod, i.data) & MASK
  return out, off

def encode(i):
  w = OPS.index(i.op)
  for v, n in zip(i[1:], (6, 6, 6, 6, 1, 1, 8, 32)): assert 0 <= v < 1 << n, i; w = w << n | v
  return f"{w:018x}"

def parse(text, data=0):
  "one SASS instruction (nvdisasm syntax) -> Ins"
  text = text.rstrip(" ;").replace(".reuse", "")
  pred = int(text.startswith("@P0 "))
  name, _, rest = text.removeprefix("@P0 ").partition(" ")
  x = [s.strip() for s in rest.split(",")]
  R = lambda s: RZ if s in ("RZ", "-RZ") else int(s.lstrip("-")[1:])
  I = lambda op, *args, **kw: Ins(op, *args, pred=pred, **kw)
  if name.startswith("LDG"): return I("LD", R(x[0]), imm=1, data=data)
  if name == "UMOV": return I("NOP")  # UR6 = 0x01010101 reaches IDP4A as an immediate; UMOV only takes an issue slot
  if name == "MOV": return I("MOV", R(x[0]))
  if name == "LOP3.LUT":
    imm = x[2].startswith("0x")
    return I("LOP3", R(x[0]), R(x[1]), RZ if imm else R(x[2]), R(x[3]), imm, mod=int(x[4], 16), data=int(x[2], 16) if imm else 0)
  if name == "SHF.R.U32.HI": assert x[1] == "RZ"; return I("SHF", R(x[0]), c=R(x[3]), imm=1, data=int(x[2], 16))
  if name == "PRMT": return I("PRMT", R(x[0]), R(x[1]), c=R(x[3]), imm=1, data=int(x[2], 16))
  if name in ("IMAD", "IMAD.MOV.U32"): return I("IMAD", *map(R, x))
  # SASS adds the pair {Rc+1:Rc}; Rc is always 0 here and the multiplier 2^30, so only Rc+1 matters
  if name == "IMAD.HI.U32": return I("IMADHI", R(x[0]), R(x[1]), c=R(x[3]) + 1, imm=1, data=int(x[2], 16))
  if name == "IDP.4A.S8.S8":
    ur = x[2] == "UR6"
    return I("IDP4A", R(x[0]), R(x[1]), RZ if ur else R(x[2]), R(x[3]), ur, data=0x01010101 * ur)
  if name == "ISETP.GT.AND": return I("ISETP", a=R(x[2]), imm=1, data=int(x[3], 16))
  if name == "I2FP.F32.S32": return I("I2FP", R(x[0]), R(x[1]))
  if name == "HADD2.F32": return I("H2F", R(x[0]), R(x[2].split(".")[0]), mod=int(x[2].endswith("H1_H1")))
  if name == "FFMA.FTZ": return I("FFMA", *map(R, x), mod=int(x[3][0] == "-"))
  if name == "FMUL.FTZ" and x[2][0] == "R": return I("FMUL", R(x[0]), R(x[1]), R(x[2]))
  if name == "FMUL.FTZ": return I("FMUL", R(x[0]), R(x[1]), imm=1, data=bits(float(x[2])))
  if name == "FADD.FTZ": return I("FADD", R(x[0]), R(x[1]), R(x[2]))
  raise ValueError(text)

# ***** kernel files *****
Line = namedtuple("Line", "pc sass skip load tags patch")

def listing(log):
  "{pc: SASS} of mul_mat_vec_q in an NVBit log"
  lines = (LOGS / log).read_text().splitlines()
  start = next(n for n, s in enumerate(lines) if s.startswith("inspecting void mul_mat_vec_q"))
  return {int(m[1]): m[2] for s in lines[start + 1:] if (m := re.match(r"Instr \d+ @ 0x\w+ \((\d+)\) - (.*)", s))}

def kernel(fmt):
  meta, body = {}, []
  for s in (HERE / f"kernels/{fmt.lower()}.sass").read_text().splitlines():
    if s.startswith("."): k, *v = s[1:].split(); meta[k] = v
    elif s.strip() and not s.startswith("#"):
      pc, sass, ann = re.match(r"\s*(\d+) (.*?;)\s*(.*)", s).groups()
      ann, _, patch = ann.partition(" -> ")
      t, tags = ann.split(), {"meta", "map"}
      load = [x for x in t[t.index("load") + 1:] if x not in tags] if "load" in t else None
      body.append(Line(int(pc), sass, "skip" in t, load, tags & set(t), patch or None))
  log = listing(meta["log"][0])
  assert all(log[l.pc] == l.sass for l in body), f"{fmt}: kernel file differs from the NVBit disassembly"
  return meta, body

def role(l):
  if l.tags and not l.patch: return "metadata" if "meta" in l.tags else "mapping"
  return "load" if l.load else "weight_unpack" if l.sass.startswith(("LOP3", "SHF", "PRMT")) else "dot" if l.sass.startswith("IDP") else "fp_epilogue"

# ***** synthetic row (llama.cpp layouts) *****
class Row:
  def __init__(self, fmt, seed, directed=None):
    rng, self.fmt, fix = random.Random(f"{fmt}-{seed}"), fmt, directed in ("max", "min")
    pick = lambda n, hi, top: [top] * n if fix else [rng.randrange(hi) for _ in range(n)]
    scale = lambda lo, hi: hbits(rng.choice([-1, 1]) * rng.uniform(.5, 1) * 2.0 ** rng.randrange(lo, hi))
    self.q8 = []
    for _ in range(WEIGHTS // 32):
      q = {"max": [127] * 32, "min": [-127] * 32}.get(directed) or [rng.randrange(-127, 128) for _ in range(32)]
      d = hbits(rng.uniform(.5, 1) * 2.0 ** rng.randrange(-9, -5))
      self.q8.append((d, hbits(f32(half(d)) * sum(q)), q))
    if fmt == "Q4_K":
      self.blocks = []
      for _ in range(WEIGHTS // 256):
        sc, mn, c = pick(8, 64, 63), pick(8, 64, 63), pick(256, 16, 15)
        self.blocks.append(struct.pack("<HH", scale(-12, -7) & 0x7FFF, scale(-12, -7) & 0x7FFF) + pack_metadata(sc, mn) + pack_codes(c))
    else:
      self.blocks = [struct.pack("<H", scale(-9, -5)) + bytes(c[i] | c[i + 16] << 4 for i in range(16))
                     for c in (pick(32, 16, 15) for _ in range(WEIGHTS // 32))]

  @staticmethod
  def threads(fmt):
    "(block of call A, block of call B, iqs) per thread, as mul_mat_vec_q assigns them"
    per, stride = (16, 8) if fmt == "Q4_K" else (2, 64)
    return [(t // per, t // per + stride, 2 * (t % per)) for t in range(THREADS)]

  def load(self, desc, calls, iqs):
    kind, which, *n = desc
    kbx = calls[which]; raw = self.blocks[kbx]; n = list(map(int, n)) + [0]
    word = lambda off, size=4: int.from_bytes(raw[off:off + size], "little")
    q8w = lambda blk, k: int.from_bytes(bytes(v & 255 for v in self.q8[blk][2][4 * k:4 * k + 4]), "little")
    g, w, K = iqs // 8, iqs // 2 % 4, self.fmt == "Q4_K"
    if kind == "q4": return word(16 + 32 * g + 4 * w + n[0]) if K else word(2 + 4 * iqs + n[0], 2)
    if kind == "q8": return q8w(8 * kbx + 2 * g + n[0], w + n[1]) if K else q8w(kbx, iqs + n[1])
    if kind == "sc": return word(4 + 2 * (g & 1) + n[0], 2)  # uint16 scales: [j], [j+2], [j+4] (or [j-2], [j], [j+2])
    if kind == "d8": return self.q8[8 * kbx + 2 * g + n[0]][0]
    if kind == "ds": return self.q8[kbx][0] | self.q8[kbx][1] << 16
    return word(0, 4 if kind == "dm" else 2)  # dm: {d, dmin}; d4: d

  def call(self, kbx, iqs, variant, acc):
    "one vec_dot call accumulated into acc, from vecdotq.cuh with the compiler's FMA contractions"
    meta, mapping = "meta" not in VARIANTS[variant], "map" not in VARIANTS[variant]
    if self.fmt == "Q4_K":
      (sc, mn, codes), (d, dmin) = decode_reference(self.blocks[kbx]), struct.unpack("<HH", self.blocks[kbx][:4])
      g, w = iqs // 8, iqs // 2 % 4
      pos, sd, sm = [4 * w + k for k in range(4)] + [16 + 4 * w + k for k in range(4)], 0, 0
      for i in range(2):
        d8, _, q = self.q8[8 * kbx + 2 * g + i]
        sd = fma(half(d8), i2f(sum(codes[32 * (2 * g + i) + p] * q[p] for p in pos) * (sc[2 * g + i] if meta else 1) & MASK), sd)
        sm = fma(half(d8), i2f(sum(q[p] for p in pos) * mn[2 * g + i] & MASK), sm)
      return fma(fma(sd, half(d), fma(sm, half(dmin), NEG0) ^ NEG0) if meta else sd, ONE, acc)
    (d8, s, q), qs = self.q8[kbx], self.blocks[kbx][2:]
    sumi = sum((qs[4 * (iqs + i) + k] & 15) * q[4 * (iqs + i) + k] + (qs[4 * (iqs + i) + k] >> 4) * q[16 + 4 * (iqs + i) + k]
               for i in range(2) for k in range(4))
    x = fma(half(d8), i2f(sumi & MASK), fma(half(s), bits(4.0), NEG0) ^ NEG0 if mapping else NEG0)
    return fma(half(int.from_bytes(self.blocks[kbx][:2], "little")), x, acc) if meta else fma(x, ONE, acc)

  def reference(self, variant): return [self.call(b, iqs, variant, self.call(a, iqs, variant, 0)) for a, b, iqs in self.threads(self.fmt)]

def cases(): return [(f, v) for f in ("Q4_K", "Q4_0") for v in kernel(f)[0]["variants"]]

def program(fmt, variant, row):
  "[(role, Ins)] for one row: per thread, lane load (Q4_K), accumulator clear, loop body, store (STS)"
  meta, body = kernel(fmt)
  acc, drop = int(meta["acc"][0][1:]), VARIANTS[variant]
  live = [l for l in body if not l.skip and not (l.tags & drop and not l.patch)]
  out = []
  for a, b, iqs in Row.threads(fmt):
    if "lane" in meta and "meta" not in drop: out.append(("thread", Ins("LD", 21, imm=1, data=iqs // 2)))  # from SR_TID
    out.append(("thread", Ins("IMAD", acc)))
    out += [(role(l), parse(l.patch if l.tags & drop else l.sass, row.load(l.load, {"A": a, "B": b}, iqs) if l.load else 0)) for l in live]
    out.append(("thread", Ins("ST", a=acc)))
  return out

if __name__ == "__main__":
  for fmt, variant in cases():
    row = Row(fmt, 471)
    prog = [i for _, i in program(fmt, variant, row)]
    out, off = execute(prog)
    assert out == row.reference(variant), (fmt, variant)
    print(f"{fmt} {variant:12} {len(prog) * 256 // WEIGHTS:5} instructions/256 weights, {off} predicated off")
