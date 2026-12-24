"""Raw AArch64 + NEON instruction assembler and riskadjust_arm64 kernel emitter.

Builds a standalone <= 65,536 B Apple Silicon Mach-O executable with:
  - ZERO libc/libm imports (direct XNU svc #0x80 syscalls)
  - ZERO x18 usage (enforced by assertion on every GP operand)
  - ZERO reg-31 SP/XZR confusion (strictly separated SP vs XZR helpers)
  - Strict NaN and +-Inf (0x7FF) finiteness checks on BOTH inputs and outputs
  - Private input copy (no mutable file-backed mmap TOCTOU)
  - Output open WITHOUT O_TRUNC + fstat64 (st_dev, st_ino) aliasing check + ftruncate + checked close
  - Mode 1 (RISKSTD1): Direct & Indirect Case-Mix Standardization + Analytical Survey Taylor SEs
    + Fused 4-replicate x 8-double (16-accumulator v16..v31) zero-spill NEON outer-product
    Rao-Wu stratified-cluster PSU bootstrap (SplitMix64 + UMULH)
  - Mode 2 (CMSV2801): Exact Official CMS-HCC V28 128-bit bitmask hierarchy suppression
    (BIC + RBIT + CLZ), NEON 128-bit popcount (CNT.16b + ADDV.16b), 2-profile interleaved
    NEON .2d 8-lane byte-LUT scoring, and branchless disease/disabled interactions.
"""

from __future__ import annotations

import struct

SP = 31
XZR = 31
WZR = 31

COND = {
    "eq": 0x0, "ne": 0x1, "cs": 0x2, "hs": 0x2, "cc": 0x3, "lo": 0x3,
    "mi": 0x4, "pl": 0x5, "vs": 0x6, "vc": 0x7, "hi": 0x8, "ls": 0x9,
    "ge": 0xA, "lt": 0xB, "gt": 0xC, "le": 0xD, "al": 0xE,
}

# XNU macOS ARM64 BSD syscall numbers
SYS_EXIT = 1
SYS_READ = 3
SYS_WRITE = 4
SYS_OPEN = 5
SYS_CLOSE = 6
SYS_MUNMAP = 73
SYS_MMAP = 197
SYS_FTRUNCATE = 201
SYS_FSTAT64 = 339

# Exact deterministic exit codes matching C baselines
EC_OK = 0
EC_USAGE = 1
EC_IN_IO = 2
EC_BAD_FORMAT = 3
EC_NONFINITE_IN = 4
EC_OUT_IO = 5
EC_NONFINITE_OUT = 6
EC_OOM = 7


def _gp(r: int) -> int:
    if not (0 <= r <= 30) or r == 18:
        raise ValueError(f"Illegal GP register x{r} (must be 0..30 and never x18)")
    return r


def _gp_or_zr(r: int) -> int:
    if not (0 <= r <= 31) or r == 18:
        raise ValueError(f"Illegal GP/ZR register x{r}")
    return r


def _gp_or_sp(r: int) -> int:
    if not (0 <= r <= 31) or r == 18:
        raise ValueError(f"Illegal GP/SP register x{r}")
    return r


def _vr(v: int) -> int:
    if not (0 <= v <= 31):
        raise ValueError(f"Illegal SIMD/FP register v{v}")
    return v


class Asm:
    """Minimal, strictly-checked AArch64 + NEON assembler emitting raw 32-bit words."""

    def __init__(self) -> None:
        self.words: list[int] = []
        self.labels: dict[str, int] = {}
        self.fixups: list[tuple[int, str, str, int]] = []
        self.rodata = bytearray()
        self.ro_labels: dict[str, int] = {}

    def pc(self) -> int:
        return len(self.words) * 4

    def emit(self, word: int) -> None:
        self.words.append(word & 0xFFFFFFFF)

    def label(self, name: str) -> None:
        if name in self.labels:
            raise ValueError(f"Duplicate label: {name}")
        self.labels[name] = len(self.words)

    def ro_bytes(self, name: str, data: bytes, align: int = 8) -> None:
        pad = (align - (len(self.rodata) % align)) % align
        self.rodata.extend(b"\x00" * pad)
        self.ro_labels[name] = len(self.rodata)
        self.rodata.extend(data)

    # --- Moves & Immediate Construction ---
    def movz(self, rd: int, imm16: int, shift: int = 0) -> None:
        hw = shift // 16
        assert shift in (0, 16, 32, 48) and 0 <= imm16 <= 0xFFFF
        self.emit(0xD2800000 | (hw << 21) | (imm16 << 5) | _gp(rd))

    def movk(self, rd: int, imm16: int, shift: int = 0) -> None:
        hw = shift // 16
        assert shift in (0, 16, 32, 48) and 0 <= imm16 <= 0xFFFF
        self.emit(0xF2800000 | (hw << 21) | (imm16 << 5) | _gp(rd))

    def movn(self, rd: int, imm16: int, shift: int = 0) -> None:
        hw = shift // 16
        assert shift in (0, 16, 32, 48) and 0 <= imm16 <= 0xFFFF
        self.emit(0x92800000 | (hw << 21) | (imm16 << 5) | _gp(rd))

    def mov_imm64(self, rd: int, val: int) -> None:
        val &= 0xFFFFFFFFFFFFFFFF
        if val == 0xFFFFFFFFFFFFFFFF:
            self.movn(rd, 0, 0)
            return
        chunks = [(val >> (16 * i)) & 0xFFFF for i in range(4)]
        first = True
        for i, c in enumerate(chunks):
            if c != 0 or (i == 3 and first):
                if first:
                    self.movz(rd, c, i * 16)
                    first = False
                else:
                    self.movk(rd, c, i * 16)

    def mov(self, rd: int, rm: int) -> None:
        self.orr(rd, XZR, rm)

    def mov_from_sp(self, rd: int) -> None:
        self.add_imm(rd, SP, 0)

    def mov_to_sp(self, rn: int) -> None:
        self.add_imm(SP, rn, 0)

    # --- Integer Arithmetic & Logic ---
    def add_imm(self, rd: int, rn: int, imm12: int, shift12: int = 0) -> None:
        assert 0 <= imm12 < 4096 and shift12 in (0, 12)
        sh = 1 if shift12 == 12 else 0
        self.emit(0x91000000 | (sh << 22) | (imm12 << 10) | (_gp_or_sp(rn) << 5) | _gp_or_sp(rd))

    def sub_imm(self, rd: int, rn: int, imm12: int, shift12: int = 0) -> None:
        assert 0 <= imm12 < 4096 and shift12 in (0, 12)
        sh = 1 if shift12 == 12 else 0
        self.emit(0xD1000000 | (sh << 22) | (imm12 << 10) | (_gp_or_sp(rn) << 5) | _gp_or_sp(rd))

    def adds_imm(self, rd: int, rn: int, imm12: int) -> None:
        assert 0 <= imm12 < 4096
        self.emit(0xB1000000 | (imm12 << 10) | (_gp_or_sp(rn) << 5) | _gp_or_zr(rd))

    def subs_imm(self, rd: int, rn: int, imm12: int) -> None:
        assert 0 <= imm12 < 4096
        self.emit(0xF1000000 | (imm12 << 10) | (_gp_or_sp(rn) << 5) | _gp_or_zr(rd))

    def cmp_imm(self, rn: int, imm12: int) -> None:
        self.subs_imm(XZR, rn, imm12)

    def add_reg(self, rd: int, rn: int, rm: int, lsl: int = 0) -> None:
        assert 0 <= lsl < 64
        self.emit(0x8B000000 | (_gp(rm) << 16) | (lsl << 10) | (_gp(rn) << 5) | _gp(rd))

    def sub_reg(self, rd: int, rn: int, rm: int, lsl: int = 0) -> None:
        assert 0 <= lsl < 64
        self.emit(0xCB000000 | (_gp(rm) << 16) | (lsl << 10) | (_gp(rn) << 5) | _gp(rd))

    def subs_reg(self, rd: int, rn: int, rm: int, lsl: int = 0) -> None:
        assert 0 <= lsl < 64
        self.emit(0xEB000000 | (_gp(rm) << 16) | (lsl << 10) | (_gp(rn) << 5) | _gp_or_zr(rd))

    def cmp_reg(self, rn: int, rm: int) -> None:
        self.subs_reg(XZR, rn, rm)

    def and_reg(self, rd: int, rn: int, rm: int) -> None:
        self.emit(0x8A000000 | (_gp(rm) << 16) | (_gp_or_zr(rn) << 5) | _gp(rd))

    def bic_reg(self, rd: int, rn: int, rm: int) -> None:
        self.emit(0x8A200000 | (_gp(rm) << 16) | (_gp_or_zr(rn) << 5) | _gp(rd))

    def orr(self, rd: int, rn: int, rm: int, lsl: int = 0) -> None:
        assert 0 <= lsl < 64
        self.emit(0xAA000000 | (_gp(rm) << 16) | (lsl << 10) | (_gp_or_zr(rn) << 5) | _gp(rd))

    def eor_reg(self, rd: int, rn: int, rm: int, shift_type: int = 0, amt: int = 0) -> None:
        assert shift_type in (0, 1) and 0 <= amt < 64
        self.emit(0xCA000000 | (shift_type << 22) | (_gp(rm) << 16) | (amt << 10) | (_gp(rn) << 5) | _gp(rd))

    def tst_reg(self, rn: int, rm: int) -> None:
        self.emit(0xEA000000 | (_gp(rm) << 16) | (_gp(rn) << 5) | XZR)

    def lsl_imm(self, rd: int, rn: int, sh: int) -> None:
        assert 1 <= sh <= 63
        immr = (-sh) & 63
        imms = 63 - sh
        self.emit(0xD3400000 | (immr << 16) | (imms << 10) | (_gp(rn) << 5) | _gp(rd))

    def lsr_imm(self, rd: int, rn: int, sh: int) -> None:
        assert 1 <= sh <= 63
        self.emit(0xD340FC00 | (sh << 16) | (_gp(rn) << 5) | _gp(rd))

    def ubfx(self, rd: int, rn: int, lsb: int, width: int) -> None:
        assert 0 <= lsb < 64 and 1 <= width <= 64 - lsb
        self.emit(0xD3400000 | (lsb << 16) | ((lsb + width - 1) << 10) | (_gp(rn) << 5) | _gp(rd))

    def lslv(self, rd: int, rn: int, rm: int) -> None:
        self.emit(0x9AC02000 | (_gp(rm) << 16) | (_gp(rn) << 5) | _gp(rd))

    def rbit(self, rd: int, rn: int) -> None:
        self.emit(0xDAC00000 | (_gp(rn) << 5) | _gp(rd))

    def clz(self, rd: int, rn: int) -> None:
        self.emit(0xDAC01000 | (_gp(rn) << 5) | _gp(rd))

    def mul(self, rd: int, rn: int, rm: int) -> None:
        self.emit(0x9B007C00 | (_gp(rm) << 16) | (_gp(rn) << 5) | _gp(rd))

    def madd(self, rd: int, rn: int, rm: int, ra: int) -> None:
        self.emit(0x9B000000 | (_gp(rm) << 16) | (_gp(ra) << 10) | (_gp(rn) << 5) | _gp(rd))

    def msub(self, rd: int, rn: int, rm: int, ra: int) -> None:
        self.emit(0x9B008000 | (_gp(rm) << 16) | (_gp(ra) << 10) | (_gp(rn) << 5) | _gp(rd))

    def umulh(self, rd: int, rn: int, rm: int) -> None:
        self.emit(0x9BC07C00 | (_gp(rm) << 16) | (_gp(rn) << 5) | _gp(rd))

    def udiv(self, rd: int, rn: int, rm: int) -> None:
        self.emit(0x9AC00800 | (_gp(rm) << 16) | (_gp(rn) << 5) | _gp(rd))

    def csel(self, rd: int, rn: int, rm: int, cond: str) -> None:
        self.emit(0x9A800000 | (_gp_or_zr(rm) << 16) | (COND[cond] << 12) | (_gp_or_zr(rn) << 5) | _gp(rd))

    def cset(self, rd: int, cond: str) -> None:
        inv = COND[cond] ^ 1
        self.emit(0x9A9F07E0 | (inv << 12) | _gp(rd))

    # --- Loads & Stores (GP) ---
    def ldr_x(self, rt: int, rn: int, off: int = 0) -> None:
        assert off >= 0 and (off & 7) == 0 and (off // 8) < 4096
        self.emit(0xF9400000 | ((off // 8) << 10) | (_gp_or_sp(rn) << 5) | _gp(rt))

    def str_x(self, rt: int, rn: int, off: int = 0) -> None:
        assert off >= 0 and (off & 7) == 0 and (off // 8) < 4096
        self.emit(0xF9000000 | ((off // 8) << 10) | (_gp_or_sp(rn) << 5) | _gp_or_zr(rt))

    def ldr_w(self, rt: int, rn: int, off: int = 0) -> None:
        assert off >= 0 and (off & 3) == 0 and (off // 4) < 4096
        self.emit(0xB9400000 | ((off // 4) << 10) | (_gp_or_sp(rn) << 5) | _gp(rt))

    def str_w(self, rt: int, rn: int, off: int = 0) -> None:
        assert off >= 0 and (off & 3) == 0 and (off // 4) < 4096
        self.emit(0xB9000000 | ((off // 4) << 10) | (_gp_or_sp(rn) << 5) | _gp_or_zr(rt))

    def str_b(self, rt: int, rn: int, off: int = 0) -> None:
        assert 0 <= off < 4096
        self.emit(0x39000000 | (off << 10) | (_gp_or_sp(rn) << 5) | _gp_or_zr(rt))

    def ldr_x_reg(self, rt: int, rn: int, rm: int, shift3: bool = True) -> None:
        s = 1 if shift3 else 0
        self.emit(0xF8606800 | (_gp(rm) << 16) | (s << 12) | (_gp(rn) << 5) | _gp(rt))

    def str_x_reg(self, rt: int, rn: int, rm: int, shift3: bool = True) -> None:
        s = 1 if shift3 else 0
        self.emit(0xF8206800 | (_gp(rm) << 16) | (s << 12) | (_gp(rn) << 5) | _gp_or_zr(rt))

    def ldr_w_reg(self, rt: int, rn: int, rm: int, shift2: bool = True) -> None:
        s = 1 if shift2 else 0
        self.emit(0xB8606800 | (_gp(rm) << 16) | (s << 12) | (_gp(rn) << 5) | _gp(rt))

    def ldp_x(self, rt: int, rt2: int, rn: int, off: int = 0) -> None:
        assert -512 <= off <= 504 and (off & 7) == 0
        imm7 = (off // 8) & 0x7F
        self.emit(0xA9400000 | (imm7 << 15) | (_gp(rt2) << 10) | (_gp_or_sp(rn) << 5) | _gp(rt))

    def stp_x(self, rt: int, rt2: int, rn: int, off: int = 0) -> None:
        assert -512 <= off <= 504 and (off & 7) == 0
        imm7 = (off // 8) & 0x7F
        self.emit(0xA9000000 | (imm7 << 15) | (_gp_or_zr(rt2) << 10) | (_gp_or_sp(rn) << 5) | _gp_or_zr(rt))

    def ldp_x_post(self, rt: int, rt2: int, rn: int, off: int) -> None:
        assert -512 <= off <= 504 and (off & 7) == 0
        imm7 = (off // 8) & 0x7F
        self.emit(0xA8C00000 | (imm7 << 15) | (_gp(rt2) << 10) | (_gp_or_sp(rn) << 5) | _gp(rt))

    def stp_x_pre(self, rt: int, rt2: int, rn: int, off: int) -> None:
        assert -512 <= off <= 504 and (off & 7) == 0
        imm7 = (off // 8) & 0x7F
        self.emit(0xA9800000 | (imm7 << 15) | (_gp_or_zr(rt2) << 10) | (_gp_or_sp(rn) << 5) | _gp_or_zr(rt))

    # --- Loads & Stores (FP/NEON D & Q) ---
    def ldr_d(self, vt: int, rn: int, off: int = 0) -> None:
        assert off >= 0 and (off & 7) == 0 and (off // 8) < 4096
        self.emit(0xFD400000 | ((off // 8) << 10) | (_gp_or_sp(rn) << 5) | _vr(vt))

    def str_d(self, vt: int, rn: int, off: int = 0) -> None:
        assert off >= 0 and (off & 7) == 0 and (off // 8) < 4096
        self.emit(0xFD000000 | ((off // 8) << 10) | (_gp_or_sp(rn) << 5) | _vr(vt))

    def ldr_d_post(self, vt: int, rn: int, off: int) -> None:
        assert -256 <= off <= 255
        self.emit(0xFC400400 | ((off & 0x1FF) << 12) | (_gp(rn) << 5) | _vr(vt))

    def str_d_post(self, vt: int, rn: int, off: int) -> None:
        assert -256 <= off <= 255
        self.emit(0xFC000400 | ((off & 0x1FF) << 12) | (_gp(rn) << 5) | _vr(vt))

    def ldr_d_reg(self, vt: int, rn: int, rm: int, shift3: bool = True) -> None:
        s = 1 if shift3 else 0
        self.emit(0xFC606800 | (_gp(rm) << 16) | (s << 12) | (_gp(rn) << 5) | _vr(vt))

    def str_d_reg(self, vt: int, rn: int, rm: int, shift3: bool = True) -> None:
        s = 1 if shift3 else 0
        self.emit(0xFC206800 | (_gp(rm) << 16) | (s << 12) | (_gp(rn) << 5) | _vr(vt))

    def ldr_q(self, vt: int, rn: int, off: int = 0) -> None:
        assert off >= 0 and (off & 15) == 0 and (off // 16) < 4096
        self.emit(0x3DC00000 | ((off // 16) << 10) | (_gp_or_sp(rn) << 5) | _vr(vt))

    def str_q(self, vt: int, rn: int, off: int = 0) -> None:
        assert off >= 0 and (off & 15) == 0 and (off // 16) < 4096
        self.emit(0x3D800000 | ((off // 16) << 10) | (_gp_or_sp(rn) << 5) | _vr(vt))

    def str_q_post(self, vt: int, rn: int, off: int) -> None:
        assert -256 <= off <= 255
        self.emit(0x3C800400 | ((off & 0x1FF) << 12) | (_gp(rn) << 5) | _vr(vt))

    def ldp_q(self, vt: int, vt2: int, rn: int, off: int = 0) -> None:
        assert -1024 <= off <= 1008 and (off & 15) == 0
        imm7 = (off // 16) & 0x7F
        self.emit(0xAD400000 | (imm7 << 15) | (_vr(vt2) << 10) | (_gp_or_sp(rn) << 5) | _vr(vt))

    def stp_q(self, vt: int, vt2: int, rn: int, off: int = 0) -> None:
        assert -1024 <= off <= 1008 and (off & 15) == 0
        imm7 = (off // 16) & 0x7F
        self.emit(0xAD000000 | (imm7 << 15) | (_vr(vt2) << 10) | (_gp_or_sp(rn) << 5) | _vr(vt))

    def ldp_q_post(self, vt: int, vt2: int, rn: int, off: int) -> None:
        assert -1024 <= off <= 1008 and (off & 15) == 0
        imm7 = (off // 16) & 0x7F
        self.emit(0xACC00000 | (imm7 << 15) | (_vr(vt2) << 10) | (_gp(rn) << 5) | _vr(vt))

    def stp_q_post(self, vt: int, vt2: int, rn: int, off: int) -> None:
        assert -1024 <= off <= 1008 and (off & 15) == 0
        imm7 = (off // 16) & 0x7F
        self.emit(0xAC800000 | (imm7 << 15) | (_vr(vt2) << 10) | (_gp(rn) << 5) | _vr(vt))

    # --- Scalar FP64 ---
    def fadd_d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x1E602800 | (_vr(vm) << 16) | (_vr(vn) << 5) | _vr(vd))

    def fsub_d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x1E603800 | (_vr(vm) << 16) | (_vr(vn) << 5) | _vr(vd))

    def fmul_d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x1E600800 | (_vr(vm) << 16) | (_vr(vn) << 5) | _vr(vd))

    def fdiv_d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x1E601800 | (_vr(vm) << 16) | (_vr(vn) << 5) | _vr(vd))

    def fmadd_d(self, vd: int, vn: int, vm: int, va: int) -> None:
        self.emit(0x1F400000 | (_vr(vm) << 16) | (_vr(va) << 10) | (_vr(vn) << 5) | _vr(vd))

    def fmsub_d(self, vd: int, vn: int, vm: int, va: int) -> None:
        self.emit(0x1F408000 | (_vr(vm) << 16) | (_vr(va) << 10) | (_vr(vn) << 5) | _vr(vd))

    def fsqrt_d(self, vd: int, vn: int) -> None:
        self.emit(0x1E61C000 | (_vr(vn) << 5) | _vr(vd))

    def fcmp_d_zero(self, vn: int) -> None:
        self.emit(0x1E602008 | (_vr(vn) << 5))

    def fcsel_d(self, vd: int, vn: int, vm: int, cond: str) -> None:
        self.emit(0x1E600C00 | (_vr(vm) << 16) | (COND[cond] << 12) | (_vr(vn) << 5) | _vr(vd))

    def fmov_d_x(self, vd: int, rn: int) -> None:
        self.emit(0x9E670000 | (_gp_or_zr(rn) << 5) | _vr(vd))

    def fmov_x_d(self, rd: int, vn: int) -> None:
        self.emit(0x9E660000 | (_vr(vn) << 5) | _gp(rd))

    def ucvtf_d_x(self, vd: int, rn: int) -> None:
        self.emit(0x9E630000 | (_gp(rn) << 5) | _vr(vd))

    # --- Genuine NEON .2d and .16b Vector Instructions ---
    def add_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4EE08400 | (_vr(vm) << 16) | (_vr(vn) << 5) | _vr(vd))

    def fadd_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4E60D400 | (_vr(vm) << 16) | (_vr(vn) << 5) | _vr(vd))

    def fmul_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6E60DC00 | (_vr(vm) << 16) | (_vr(vn) << 5) | _vr(vd))

    def fdiv_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6E60FC00 | (_vr(vm) << 16) | (_vr(vn) << 5) | _vr(vd))

    def fcmgt_2d_zero(self, vd: int, vn: int) -> None:
        self.emit(0x4EE0C800 | (_vr(vn) << 5) | _vr(vd))

    def uminv_4s(self, vd: int, vn: int) -> None:
        self.emit(0x6EB1A800 | (_vr(vn) << 5) | _vr(vd))

    def umov_w_s0(self, rd: int, vn: int) -> None:
        self.emit(0x0E043C00 | (_vr(vn) << 5) | _gp(rd))

    def fmla_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4E60CC00 | (_vr(vm) << 16) | (_vr(vn) << 5) | _vr(vd))

    def fmla_2d_lane(self, vd: int, vn: int, vm: int, lane: int) -> None:
        assert lane in (0, 1) and 0 <= vm <= 31
        self.emit(0x4FC01000 | (vm << 16) | (lane << 11) | (_vr(vn) << 5) | _vr(vd))

    def and_16b(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4E201C00 | (_vr(vm) << 16) | (_vr(vn) << 5) | _vr(vd))

    def eor_16b(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6E201C00 | (_vr(vm) << 16) | (_vr(vn) << 5) | _vr(vd))

    def zero_q(self, vd: int) -> None:
        self.eor_16b(vd, vd, vd)

    def faddp_d(self, vd: int, vn: int) -> None:
        self.emit(0x7E70D800 | (_vr(vn) << 5) | _vr(vd))

    def cnt_16b(self, vd: int, vn: int) -> None:
        self.emit(0x4E205800 | (_vr(vn) << 5) | _vr(vd))

    def addv_16b(self, vd: int, vn: int) -> None:
        self.emit(0x4E31B800 | (_vr(vn) << 5) | _vr(vd))

    def umov_w_b0(self, rd: int, vn: int) -> None:
        self.emit(0x0E013C00 | (_vr(vn) << 5) | _gp(rd))

    def ins_d_x(self, vd: int, lane: int, rn: int) -> None:
        assert lane in (0, 1)
        imm5 = 0x08 if lane == 0 else 0x18
        self.emit(0x4E001C00 | (imm5 << 16) | (_gp(rn) << 5) | _vr(vd))

    def ins_d1_d0(self, vd: int, vn: int) -> None:
        self.emit(0x6E180400 | (_vr(vn) << 5) | _vr(vd))

    def dup_d1_to_d0(self, vd: int, vn: int) -> None:
        """Copy lane 1 of vn.2d into scalar d register vd (DUP Dd, Vn.D[1])."""
        self.emit(0x5E180400 | (_vr(vn) << 5) | _vr(vd))

    # --- Branches, Calls, System ---
    def b(self, label: str) -> None:
        self.fixups.append((len(self.words), label, "b26", 0x14000000))
        self.emit(0x14000000)

    def bl(self, label: str) -> None:
        self.fixups.append((len(self.words), label, "b26", 0x94000000))
        self.emit(0x94000000)

    def b_cond(self, cond: str, label: str) -> None:
        base = 0x54000000 | COND[cond]
        self.fixups.append((len(self.words), label, "b19", base))
        self.emit(base)

    def cbz(self, rt: int, label: str) -> None:
        base = 0xB4000000 | _gp(rt)
        self.fixups.append((len(self.words), label, "b19", base))
        self.emit(base)

    def cbnz(self, rt: int, label: str) -> None:
        base = 0xB5000000 | _gp(rt)
        self.fixups.append((len(self.words), label, "b19", base))
        self.emit(base)

    def ret(self) -> None:
        self.emit(0xD65F03C0)

    def svc80(self) -> None:
        self.emit(0xD4001001)

    def isb(self) -> None:
        self.emit(0xD5033FDF)

    def mrs_cntfrq(self, rd: int) -> None:
        self.emit(0xD53BE000 | _gp(rd))

    def mrs_cntvct(self, rd: int) -> None:
        self.emit(0xD53BE040 | _gp(rd))

    def adr(self, rd: int, ro_label: str) -> None:
        self.fixups.append((len(self.words), ro_label, "adr", 0x10000000 | _gp(rd)))
        self.emit(0x10000000 | _gp(rd))

    def assemble(self) -> tuple[bytes, int]:
        """Resolve all branch and rodata fixups and return (full_bytes, code_len)."""
        code_len = len(self.words) * 4
        # Pad rodata base to 16-byte alignment
        ro_pad = (16 - (code_len % 16)) % 16
        ro_base = code_len + ro_pad

        out = list(self.words)
        for idx, target, kind, base in self.fixups:
            if kind == "adr":
                if target not in self.ro_labels:
                    raise KeyError(f"Undefined rodata label: {target}")
                target_off = ro_base + self.ro_labels[target]
                delta = target_off - (idx * 4)
                if not (-(1 << 20) <= delta < (1 << 20)):
                    raise ValueError(f"ADR out of range to {target}: {delta}")
                immlo = delta & 3
                immhi = (delta >> 2) & 0x7FFFF
                out[idx] = base | (immlo << 29) | (immhi << 5)
            elif kind == "b26":
                if target not in self.labels:
                    raise KeyError(f"Undefined label: {target}")
                diff = self.labels[target] - idx
                if not (-(1 << 25) <= diff < (1 << 25)):
                    raise ValueError(f"B/BL out of range to {target}: {diff}")
                out[idx] = base | (diff & 0x03FFFFFF)
            elif kind == "b19":
                if target not in self.labels:
                    raise KeyError(f"Undefined label: {target}")
                diff = self.labels[target] - idx
                if not (-(1 << 18) <= diff < (1 << 18)):
                    raise ValueError(f"B.cond/CBZ out of range to {target}: {diff}")
                out[idx] = base | ((diff & 0x7FFFF) << 5)
            else:
                raise ValueError(f"Unknown fixup kind: {kind}")

        code_bytes = struct.pack(f"<{len(out)}I", *out)
        return code_bytes + (b"\x00" * ro_pad) + bytes(self.rodata), code_len


def build_riskadjust_machine_code() -> tuple[bytes, int]:
    """Emit the complete ARM64+NEON machine code for riskadjust_arm64."""
    a = Asm()

    # =========================================================================
    # ENTRY POINT (_start): x0 = argc, x1 = argv
    # Fixed global frame at x29 (512 bytes allocated on stack):
    #   [x29, #0]   = argv[1] (in_path)
    #   [x29, #8]   = argv[2] (out_path)
    #   [x29, #16]  = freq (CNTFRQ_EL0)
    #   [x29, #24]  = t_start (CNTVCT_EL0)
    #   [x29, #32]  = in_buf
    #   [x29, #40]  = in_len
    #   [x29, #48]  = in_dev (u64 zero-extended from u32)
    #   [x29, #56]  = in_ino (u64)
    #   [x29, #64..207] = struct stat64 (144 bytes)
    #   [x29, #208..511] = Mode 1 / Mode 2 local state slots!
    # =========================================================================
    a.sub_imm(SP, SP, 512)
    a.mov_from_sp(29)

    # Check argc == 3
    a.cmp_imm(0, 3)
    a.b_cond("ne", "exit_usage")

    a.ldr_x(2, 1, 8)    # argv[1]
    a.ldr_x(3, 1, 16)   # argv[2]
    a.str_x(2, 29, 0)
    a.str_x(3, 29, 8)

    # Read live CNTFRQ_EL0 and CNTVCT_EL0
    a.mrs_cntfrq(4)
    a.isb()
    a.mrs_cntvct(5)
    a.str_x(4, 29, 16)
    a.str_x(5, 29, 24)

    # open(in_path, O_RDONLY=0, 0)
    a.ldr_x(0, 29, 0)
    a.movz(1, 0)
    a.movz(2, 0)
    a.movz(16, SYS_OPEN)
    a.svc80()
    a.b_cond("cs", "exit_in_io")
    a.mov(19, 0)  # x19 = in_fd

    # fstat64(in_fd, x29 + 64)
    a.mov(0, 19)
    a.add_imm(1, 29, 64)
    a.movz(16, SYS_FSTAT64)
    a.svc80()
    a.b_cond("cs", "exit_in_io")

    # Save st_dev (@0, u32), st_ino (@8, u64), st_size (@96, i64)
    a.ldr_w(2, 29, 64 + 0)
    a.ldr_x(3, 29, 64 + 8)
    a.ldr_x(4, 29, 64 + 96)
    a.str_x(2, 29, 48)
    a.str_x(3, 29, 56)
    a.str_x(4, 29, 40)

    # Reject negative size or size < 64
    a.cmp_imm(4, 0)
    a.b_cond("lt", "exit_in_io")
    a.cmp_imm(4, 64)
    a.b_cond("lt", "exit_bad_format")

    # Private input copy via mmap MAP_PRIVATE | MAP_ANON + full read loop + close
    a.mov(0, 4)
    a.bl("fn_alloc_anon")
    a.str_x(0, 29, 32)  # in_buf
    a.mov(20, 0)        # cur ptr
    a.ldr_x(21, 29, 40) # remaining bytes

    a.label("read_in_loop")
    a.cbz(21, "read_in_done")
    a.mov(0, 19)
    a.mov(1, 20)
    a.mov(2, 21)
    a.movz(16, SYS_READ)
    a.svc80()
    a.b_cond("cc", "read_in_ok")
    # Retry on EINTR (errno == 4)
    a.cmp_imm(0, 4)
    a.b_cond("eq", "read_in_loop")
    a.b("exit_in_io")
    a.label("read_in_ok")
    a.cbz(0, "exit_in_io")
    a.add_reg(20, 20, 0)
    a.sub_reg(21, 21, 0)
    a.b("read_in_loop")

    a.label("read_in_done")
    a.mov(0, 19)
    a.movz(16, SYS_CLOSE)
    a.svc80()
    a.b_cond("cs", "exit_in_io")

    # Dispatch on 8-byte magic header
    a.ldr_x(0, 29, 32)
    a.ldr_x(1, 0, 0)
    a.mov_imm64(2, struct.unpack("<Q", b"RISKSTD1")[0])
    a.cmp_reg(1, 2)
    a.b_cond("eq", "mode1_entry")

    a.mov_imm64(2, struct.unpack("<Q", b"CMSV2801")[0])
    a.cmp_reg(1, 2)
    a.b_cond("eq", "mode2_entry")
    a.b("exit_bad_format")

    # =========================================================================
    # MODE 1: RISKSTD1 -- Direct & Indirect Standardization + Taylor SE +
    # Fused 4-Replicate x 8-Double (16-Accumulator v16..v31) Rao-Wu Bootstrap
    #
    # Local slots on [x29, #208..511]:
    #   208: n          216: m          224: k          232: g
    #   240: p_part     248: h          256: p          264: boot_reps
    #   272: seed       280: cols_layer 288: total_cols 296: padded_cols
    #   304: n_tiles    312: out_buf    320: out_bytes  328: n_out_f64
    #   336: w_ptr      344: y_ptr      352: sk_ptr     360: gids_ptr
    #   368: psu_ptr    376: s_start    384: s_npsu     392: psu_mat
    #   400: psu_col    408: pt_tot     416: m4_buf     424: rep4_buf
    #   432: z_buf      440: sum_d      448: sq_d       456: sum_s
    #   464: sq_s       472: pi_b       480: r_ref_b    488: t_comp0
    #   496: rng_state  504: slab_size
    # =========================================================================
    a.label("mode1_entry")
    a.ldr_x(19, 29, 32)  # x19 = in_buf
    a.ldr_w(0, 19, 8);  a.str_x(0, 29, 208)  # n
    a.ldr_w(1, 19, 12); a.str_x(1, 29, 216)  # m
    a.ldr_w(2, 19, 16); a.str_x(2, 29, 224)  # k
    a.ldr_w(3, 19, 20); a.str_x(3, 29, 232)  # g
    a.ldr_w(4, 19, 24); a.str_x(4, 29, 240)  # p_part
    a.ldr_w(5, 19, 28); a.str_x(5, 29, 248)  # h
    a.ldr_w(6, 19, 32); a.str_x(6, 29, 256)  # p
    a.ldr_w(7, 19, 36); a.str_x(7, 29, 264)  # boot_reps
    a.ldr_x(8, 19, 40); a.str_x(8, 29, 272)  # seed

    # Check non-zero dims
    a.cbz(0, "exit_bad_format")
    a.cbz(1, "exit_bad_format")
    a.cbz(2, "exit_bad_format")
    a.cbz(3, "exit_bad_format")
    a.cbz(4, "exit_bad_format")
    a.cbz(5, "exit_bad_format")
    a.cbz(6, "exit_bad_format")

    # Overflow checks: m*n <= 1<<30, g*k <= 1<<22
    a.mul(9, 1, 0)
    a.movz(10, 0x4000, 16)  # 1 << 30
    a.cmp_reg(9, 10)
    a.b_cond("hi", "exit_bad_format")
    a.mul(11, 3, 2)  # g * k
    a.movz(10, 0x40, 16)  # 1 << 22
    a.cmp_reg(11, 10)
    a.b_cond("hi", "exit_bad_format")

    # Exact expected input size: 64 + n*8 + m*n*8 + n*4 + n*p_part*4 + n*4 + h*8
    a.movz(12, 64)
    a.add_reg(12, 12, 0, lsl=3)     # + n*8
    a.add_reg(12, 12, 9, lsl=3)     # + m*n*8
    a.add_reg(12, 12, 0, lsl=2)     # + n*4 (sk)
    a.mul(13, 0, 4)                 # n * p_part
    a.add_reg(12, 12, 13, lsl=2)    # + n*p_part*4
    a.add_reg(12, 12, 0, lsl=2)     # + n*4 (psu)
    a.add_reg(12, 12, 5, lsl=3)     # + h*8 (s_start + s_npsu)
    a.ldr_x(14, 29, 40)
    a.cmp_reg(12, 14)
    a.b_cond("ne", "exit_bad_format")

    # Compute input array pointers
    a.add_imm(15, 19, 64)
    a.str_x(15, 29, 336)            # w_ptr
    a.add_reg(15, 15, 0, lsl=3)
    a.str_x(15, 29, 344)            # y_ptr
    a.add_reg(15, 15, 9, lsl=3)
    a.str_x(15, 29, 352)            # sk_ptr
    a.add_reg(15, 15, 0, lsl=2)
    a.str_x(15, 29, 360)            # gids_ptr
    a.add_reg(15, 15, 13, lsl=2)
    a.str_x(15, 29, 368)            # psu_ptr
    a.add_reg(15, 15, 0, lsl=2)
    a.str_x(15, 29, 376)            # s_start
    a.add_reg(15, 15, 5, lsl=2)
    a.str_x(15, 29, 384)            # s_npsu

    # Validate w[0..n-1] finite and > 0.0, sk < k, psu < p
    a.ldr_x(20, 29, 336)  # w
    a.ldr_x(21, 29, 352)  # sk
    a.ldr_x(22, 29, 368)  # psu
    a.movz(23, 0)         # i
    a.ldr_x(0, 29, 208)   # n
    a.ldr_x(2, 29, 224)   # k
    a.ldr_x(6, 29, 256)   # p
    a.movz(10, 0x7FF)
    a.label("m1_val_obs")
    a.cmp_reg(23, 0)
    a.b_cond("ge", "m1_val_obs_done")
    a.ldr_x_reg(11, 20, 23)
    a.ubfx(12, 11, 52, 11)
    a.cmp_reg(12, 10)
    a.b_cond("eq", "exit_nonfinite_in")
    a.fmov_d_x(0, 11)
    a.fcmp_d_zero(0)
    a.b_cond("le", "exit_nonfinite_in")
    a.ldr_w_reg(12, 21, 23)
    a.cmp_reg(12, 2)
    a.b_cond("hs", "exit_bad_format")
    a.ldr_w_reg(12, 22, 23)
    a.cmp_reg(12, 6)
    a.b_cond("hs", "exit_bad_format")
    a.add_imm(23, 23, 1)
    a.b("m1_val_obs")
    a.label("m1_val_obs_done")

    # Validate y[0..m*n-1] finite
    a.ldr_x(0, 29, 344)
    a.ldr_x(1, 29, 216)
    a.ldr_x(2, 29, 208)
    a.mul(1, 1, 2)
    a.bl("fn_check_finite_f64")
    a.cbz(0, "exit_nonfinite_in")

    # Validate gids[0..n*p_part-1] < g
    a.ldr_x(20, 29, 360)
    a.ldr_x(0, 29, 208)
    a.ldr_x(1, 29, 240)
    a.mul(1, 0, 1)
    a.ldr_x(2, 29, 232)  # g
    a.movz(3, 0)
    a.label("m1_val_gids")
    a.cmp_reg(3, 1)
    a.b_cond("ge", "m1_val_gids_done")
    a.ldr_w_reg(4, 20, 3)
    a.cmp_reg(4, 2)
    a.b_cond("hs", "exit_bad_format")
    a.add_imm(3, 3, 1)
    a.b("m1_val_gids")
    a.label("m1_val_gids_done")

    # Validate exact contiguous non-overlapping PSU strata partition [0, p):
    # s_npsu[s] >= 2, s_start[s] == cursor, s_npsu[s] <= p - cursor, final cursor == p
    a.ldr_x(20, 29, 376)  # s_start
    a.ldr_x(21, 29, 384)  # s_npsu
    a.ldr_x(5, 29, 248)   # h
    a.ldr_x(6, 29, 256)   # p
    a.movz(7, 0)          # cursor
    a.movz(8, 0)          # s
    a.label("m1_val_str")
    a.cmp_reg(8, 5)
    a.b_cond("ge", "m1_val_str_done")
    a.ldr_w_reg(9, 20, 8)   # s_start[s]
    a.ldr_w_reg(10, 21, 8)  # s_npsu[s]
    a.cmp_imm(10, 2)
    a.b_cond("lo", "exit_bad_format")
    a.cmp_reg(9, 7)
    a.b_cond("ne", "exit_bad_format")
    a.sub_reg(11, 6, 7)     # p - cursor
    a.cmp_reg(10, 11)
    a.b_cond("hi", "exit_bad_format")
    a.add_reg(7, 7, 10)
    a.add_imm(8, 8, 1)
    a.b("m1_val_str")
    a.label("m1_val_str_done")
    a.cmp_reg(7, 6)
    a.b_cond("ne", "exit_bad_format")

    # Compute workspace sizes & allocate output + single workspace slab
    a.ldr_x(1, 29, 216)  # m
    a.ldr_x(2, 29, 224)  # k
    a.ldr_x(3, 29, 232)  # g
    a.ldr_x(6, 29, 256)  # p

    # cols_per_layer = k + g*k
    a.mul(8, 3, 2)
    a.add_reg(8, 8, 2)
    a.str_x(8, 29, 280)  # cols_layer
    # total_cols = (1 + m) * cols_layer
    a.add_imm(9, 1, 1)
    a.mul(9, 9, 8)
    a.str_x(9, 29, 288)  # total_cols
    # padded_cols = (total_cols + 7) & ~7
    a.add_imm(10, 9, 7)
    a.movz(11, 7)
    a.bic_reg(10, 10, 11)
    a.str_x(10, 29, 296)  # padded_cols
    a.lsr_imm(11, 10, 3)
    a.str_x(11, 29, 304)  # n_tiles

    # Output size: 64 + (k + m*k + m + 12*m*g + g) * 8
    a.mul(12, 1, 2)       # m*k
    a.add_reg(12, 12, 2)  # + k
    a.add_reg(12, 12, 1)  # + m
    a.mul(13, 1, 3)       # m*g
    a.movz(14, 12)
    a.madd(12, 13, 14, 12)  # + 12*m*g
    a.add_reg(12, 12, 3)    # + g
    a.str_x(12, 29, 328)    # n_out_f64
    a.lsl_imm(14, 12, 3)
    a.add_imm(14, 14, 64)
    a.str_x(14, 29, 320)    # out_bytes
    a.mov(0, 14)
    a.bl("fn_alloc_anon")
    a.str_x(0, 29, 312)     # out_buf
    a.ldr_x(1, 29, 320)
    a.bl("fn_pretouch")

    # Workspace slab layout (64-byte aligned segments):
    #   psu_mat:  p * padded_cols * 8
    #   psu_col:  p * padded_cols * 8  (layout [tile][p][8])
    #   pt_tot:   padded_cols * 8
    #   m4_buf:   p * 32
    #   rep4_buf: 4 * padded_cols * 8
    #   z_buf:    2 * p * 8
    #   sum_d, sq_d, sum_s, sq_s: 4 * m*g * 8  (each rounded up to 64B)
    #   pi_b, r_ref_b: 2 * k * 8
    a.ldr_x(1, 29, 216)   # m
    a.ldr_x(2, 29, 224)   # k
    a.ldr_x(3, 29, 232)   # g
    a.ldr_x(6, 29, 256)   # p
    a.ldr_x(10, 29, 296)  # padded_cols
    # Overflow-safe check on p * padded_cols * 16 before mmap (exits EC_OOM on wrap)
    a.umulh(15, 6, 10)
    a.cbnz(15, "exit_oom")
    a.mul(11, 6, 10)
    a.lsr_imm(15, 11, 58)
    a.cbnz(15, "exit_oom")
    a.lsl_imm(11, 11, 3)  # sz_psu_mat (multiple of 64)
    a.lsl_imm(12, 10, 3)  # sz_pt_tot (multiple of 64)
    a.lsl_imm(13, 6, 5)   # sz_m4_buf = p * 32
    a.add_imm(13, 13, 63)
    a.movz(15, 63)
    a.bic_reg(13, 13, 15)
    a.lsl_imm(14, 12, 2)  # sz_rep4 = 4 * padded_cols * 8
    a.lsl_imm(7, 6, 4)    # sz_z = 2 * p * 8
    a.add_imm(7, 7, 63)
    a.bic_reg(7, 7, 15)
    a.mul(8, 1, 3)        # m*g
    a.lsl_imm(8, 8, 3)
    a.add_imm(8, 8, 63)
    a.bic_reg(8, 8, 15)   # sz_mg_arr
    a.lsl_imm(9, 2, 3)    # k * 8
    a.add_imm(9, 9, 63)
    a.bic_reg(9, 9, 15)   # sz_k_arr

    # Total slab size
    a.add_reg(0, 11, 11)     # psu_mat + psu_col
    a.add_reg(0, 0, 12)      # + pt_tot
    a.add_reg(0, 0, 13)      # + m4_buf
    a.add_reg(0, 0, 14)      # + rep4_buf
    a.add_reg(0, 0, 7)       # + z_buf
    a.add_reg(0, 0, 8, lsl=2)  # + 4 * sz_mg_arr
    a.add_reg(0, 0, 9, lsl=1)  # + 2 * sz_k_arr
    a.str_x(0, 29, 504)
    # Save sizes across call in callee-saved regs x19..x25
    a.mov(19, 11); a.mov(20, 12); a.mov(21, 13); a.mov(22, 14)
    a.mov(23, 7);  a.mov(24, 8);  a.mov(25, 9)
    a.bl("fn_alloc_anon")
    a.ldr_x(1, 29, 504)
    a.bl("fn_pretouch")
    a.str_x(0, 29, 392); a.add_reg(0, 0, 19)  # psu_mat
    a.str_x(0, 29, 400); a.add_reg(0, 0, 19)  # psu_col
    a.str_x(0, 29, 408); a.add_reg(0, 0, 20)  # pt_tot
    a.str_x(0, 29, 416); a.add_reg(0, 0, 21)  # m4_buf
    a.str_x(0, 29, 424); a.add_reg(0, 0, 22)  # rep4_buf
    a.str_x(0, 29, 432); a.add_reg(0, 0, 23)  # z_buf
    a.str_x(0, 29, 440); a.add_reg(0, 0, 24)  # sum_d
    a.str_x(0, 29, 448); a.add_reg(0, 0, 24)  # sq_d
    a.str_x(0, 29, 456); a.add_reg(0, 0, 24)  # sum_s
    a.str_x(0, 29, 464); a.add_reg(0, 0, 24)  # sq_s
    a.str_x(0, 29, 472); a.add_reg(0, 0, 25)  # pi_b
    a.str_x(0, 29, 480)                       # r_ref_b

    # --- START PURE COMPUTE TIMER ---
    a.isb()
    a.mrs_cntvct(0)
    a.str_x(0, 29, 488)  # t_comp0

    # 1. Aggregate n observations into psu_mat[p][padded_cols]
    a.ldr_x(19, 29, 208)  # n
    a.ldr_x(20, 29, 216)  # m
    a.ldr_x(21, 29, 224)  # k
    a.ldr_x(22, 29, 240)  # p_part
    a.ldr_x(23, 29, 280)  # cols_layer
    a.ldr_x(24, 29, 296)  # padded_cols
    a.ldr_x(25, 29, 392)  # psu_mat
    a.ldr_x(26, 29, 336)  # w_ptr
    a.ldr_x(27, 29, 344)  # y_ptr
    a.ldr_x(28, 29, 360)  # gids_ptr

    a.movz(0, 0)  # i = 0
    a.label("m1_agg_i")
    a.cmp_reg(0, 19)
    a.b_cond("ge", "m1_agg_done")
    a.ldr_x(1, 29, 368)
    a.ldr_w_reg(2, 1, 0)    # pi = psu[i]
    a.ldr_x(1, 29, 352)
    a.ldr_w_reg(3, 1, 0)    # ki = sk[i]
    a.ldr_d_reg(0, 26, 0)   # d0 = w[i]

    # row = psu_mat + pi * padded_cols * 8
    a.mul(4, 2, 24)
    a.add_reg(4, 25, 4, lsl=3)  # x4 = row

    # row[ki] += wi
    a.ldr_d_reg(1, 4, 3)
    a.fadd_d(1, 1, 0)
    a.str_d_reg(1, 4, 3)

    # gids base for obs i: x5 = gids_ptr + i * p_part * 4
    a.mul(5, 0, 22)
    a.add_reg(5, 28, 5, lsl=2)

    # For q = 0..p_part-1: row[k + gi*k + ki] += wi
    a.movz(6, 0)
    a.label("m1_agg_wq")
    a.cmp_reg(6, 22)
    a.b_cond("ge", "m1_agg_wq_done")
    a.ldr_w_reg(7, 5, 6)    # gi
    a.madd(8, 7, 21, 21)    # k + gi*k
    a.add_reg(8, 8, 3)      # + ki
    a.ldr_d_reg(1, 4, 8)
    a.fadd_d(1, 1, 0)
    a.str_d_reg(1, 4, 8)
    a.add_imm(6, 6, 1)
    a.b("m1_agg_wq")
    a.label("m1_agg_wq_done")

    # For mi = 0..m-1
    a.movz(9, 0)  # mi
    a.add_reg(10, 4, 23, lsl=3)  # m_row = row + cols_layer*8
    a.label("m1_agg_m")
    a.cmp_reg(9, 20)
    a.b_cond("ge", "m1_agg_m_done")
    a.madd(11, 9, 19, 0)    # mi * n + i
    a.ldr_d_reg(2, 27, 11)  # y[mi*n + i]
    a.fmul_d(2, 2, 0)       # d2 = wy

    a.ldr_d_reg(1, 10, 3)
    a.fadd_d(1, 1, 2)
    a.str_d_reg(1, 10, 3)

    a.movz(6, 0)
    a.label("m1_agg_yq")
    a.cmp_reg(6, 22)
    a.b_cond("ge", "m1_agg_yq_done")
    a.ldr_w_reg(7, 5, 6)
    a.madd(8, 7, 21, 21)
    a.add_reg(8, 8, 3)
    a.ldr_d_reg(1, 10, 8)
    a.fadd_d(1, 1, 2)
    a.str_d_reg(1, 10, 8)
    a.add_imm(6, 6, 1)
    a.b("m1_agg_yq")
    a.label("m1_agg_yq_done")

    a.add_reg(10, 10, 23, lsl=3)
    a.add_imm(9, 9, 1)
    a.b("m1_agg_m")
    a.label("m1_agg_m_done")

    a.add_imm(0, 0, 1)
    a.b("m1_agg_i")
    a.label("m1_agg_done")

    # 2. Transpose psu_mat[p][padded_cols] -> psu_col[t][p][8] AND sum pt_tot[padded_cols] via NEON!
    a.ldr_x(19, 29, 256)  # p
    a.ldr_x(20, 29, 296)  # padded_cols
    a.ldr_x(21, 29, 304)  # n_tiles
    a.ldr_x(22, 29, 392)  # psu_mat
    a.ldr_x(23, 29, 400)  # psu_col
    a.ldr_x(24, 29, 408)  # pt_tot
    a.lsl_imm(25, 20, 3)  # row_stride_bytes = padded_cols * 8

    a.movz(0, 0)  # t = 0..n_tiles-1
    a.label("m1_trans_t")
    a.cmp_reg(0, 21)
    a.b_cond("ge", "m1_trans_done")
    # src_base = psu_mat + t * 64
    a.add_reg(1, 22, 0, lsl=6)
    # dst = psu_col + t * p * 64
    a.mul(2, 0, 19)
    a.add_reg(2, 23, 2, lsl=6)
    # Zero 4 NEON accumulators v16..v19 for pt_tot[t*8..t*8+7]
    a.zero_q(16); a.zero_q(17); a.zero_q(18); a.zero_q(19)
    a.mov(3, 19)  # cnt = p
    a.label("m1_trans_p")
    a.ldp_q(0, 1, 1, 0)
    a.ldp_q(2, 3, 1, 32)
    a.add_reg(1, 1, 25)
    a.stp_q_post(0, 1, 2, 32)
    a.stp_q_post(2, 3, 2, 32)
    a.fadd_2d(16, 16, 0)
    a.fadd_2d(17, 17, 1)
    a.fadd_2d(18, 18, 2)
    a.fadd_2d(19, 19, 3)
    a.subs_imm(3, 3, 1)
    a.b_cond("ne", "m1_trans_p")
    a.add_reg(4, 24, 0, lsl=6)
    a.stp_q(16, 17, 4, 0)
    a.stp_q(18, 19, 4, 32)
    a.add_imm(0, 0, 1)
    a.b("m1_trans_t")
    a.label("m1_trans_done")

    # 3. Point estimates + Analytical Survey Taylor Linearization SEs
    # Output slice pointers computed from out_buf + 64:
    # Let's store output slice pointers cleanly? No, compute base + offset on the fly
    # using x19 = op = out_buf + 64, m, k, g, mg!
    a.ldr_x(19, 29, 312)
    a.add_imm(19, 19, 64)  # ref_pi
    a.ldr_x(20, 29, 216)   # m
    a.ldr_x(21, 29, 224)   # k
    a.ldr_x(22, 29, 232)   # g
    a.ldr_x(23, 29, 408)   # pt_tot (= W_ref)
    a.add_reg(24, 23, 21, lsl=3)  # W_cell = pt_tot + k*8

    # W_tot = sum_{ki=0..k-1} W_ref[ki], ref_pi[ki] = W_ref[ki] / W_tot
    a.fmov_d_x(0, XZR)  # d0 = W_tot
    a.movz(0, 0)
    a.label("m1_wtot_l")
    a.cmp_reg(0, 21)
    a.b_cond("ge", "m1_wtot_d")
    a.ldr_d_reg(1, 23, 0)
    a.fadd_d(0, 0, 1)
    a.add_imm(0, 0, 1)
    a.b("m1_wtot_l")
    a.label("m1_wtot_d")
    a.fmov_x_d(25, 0)  # x25 = W_tot bits (keep d20 = W_tot)
    a.fmov_d_x(20, 25)

    a.movz(0, 0)
    a.label("m1_refpi_l")
    a.cmp_reg(0, 21)
    a.b_cond("ge", "m1_refpi_d")
    a.ldr_d_reg(1, 23, 0)
    a.fdiv_d(1, 1, 20)
    a.str_d_reg(1, 19, 0)
    a.add_imm(0, 0, 1)
    a.b("m1_refpi_l")
    a.label("m1_refpi_d")

    # Helper offset math for output slices (all relative to x19 = ref_pi):
    #   ref_pi:           0                     (k)
    #   ref_rate:         k                     (m*k)
    #   ref_mean:         k + m*k               (m)
    #   crude_rate:       base_mg + 0*mg
    #   direct_rate:      base_mg + 1*mg
    #   indirect_sr:      base_mg + 2*mg
    #   indirect_rate:    base_mg + 3*mg
    #   taylor_se_direct: base_mg + 4*mg
    #   taylor_se_sr:     base_mg + 5*mg
    #   boot_mean_direct: base_mg + 6*mg
    #   boot_se_direct:   base_mg + 7*mg
    #   boot_mean_sr:     base_mg + 8*mg
    #   boot_se_sr:       base_mg + 9*mg
    #   obs_total:        base_mg + 10*mg
    #   exp_total:        base_mg + 11*mg
    #   grp_weight:       base_mg + 12*mg       (g)
    a.mul(25, 20, 21)      # m*k
    a.add_reg(26, 21, 25)  # k + m*k
    a.add_reg(26, 26, 20)  # base_mg = k + m*k + m
    a.mul(27, 20, 22)      # mg = m * g
    # x28 = ptr to crude_rate = ref_pi + base_mg * 8
    a.add_reg(28, 19, 26, lsl=3)

    # Compute grp_weight[0..g-1] at x28 + 12*mg*8
    a.movz(1, 12)
    a.mul(1, 1, 27)
    a.add_reg(2, 28, 1, lsl=3)  # grp_weight ptr
    a.movz(3, 0)  # gi
    a.label("m1_gw_g")
    a.cmp_reg(3, 22)
    a.b_cond("ge", "m1_gw_done")
    a.fmov_d_x(0, XZR)
    a.mul(4, 3, 21)
    a.add_reg(4, 24, 4, lsl=3)  # W_cell + gi*k*8
    a.movz(5, 0)
    a.label("m1_gw_k")
    a.cmp_reg(5, 21)
    a.b_cond("ge", "m1_gw_kd")
    a.ldr_d_reg(1, 4, 5)
    a.fadd_d(0, 0, 1)
    a.add_imm(5, 5, 1)
    a.b("m1_gw_k")
    a.label("m1_gw_kd")
    a.str_d_reg(0, 2, 3)
    a.add_imm(3, 3, 1)
    a.b("m1_gw_g")
    a.label("m1_gw_done")

    # Loop mi = 0..m-1 for ref_rate, ref_mean, group point estimates, and Taylor SEs
    a.movz(0, 0)  # mi -> kept on stack or reg? Let's put mi in x15? Wait: x15 gets clobbered only inside inner!
    # Let's save (mi, gi) cleanly at [sp, #-32]!
    a.sub_imm(SP, SP, 64)
    a.str_x(XZR, SP, 0)   # [sp, 0] = mi
    a.str_x(25, SP, 24)   # [sp, 24] = m*k
    a.str_x(27, SP, 32)   # [sp, 32] = mg
    a.str_x(28, SP, 40)   # [sp, 40] = base_mg_ptr (crude_rate)
    a.str_d(20, SP, 48)   # [sp, 48] = W_tot

    a.label("m1_pt_m")
    a.ldr_x(0, SP, 0)     # mi
    a.ldr_x(1, 29, 216)   # m
    a.cmp_reg(0, 1)
    a.b_cond("ge", "m1_pt_done")

    a.ldr_x(2, 29, 224)   # k
    a.ldr_x(3, 29, 280)   # cols_layer
    a.add_imm(4, 0, 1)
    a.mul(4, 4, 3)
    a.ldr_x(5, 29, 408)   # pt_tot
    a.add_reg(6, 5, 4, lsl=3)   # x6 = Y_ref
    a.add_reg(7, 6, 2, lsl=3)   # x7 = Y_cell
    a.str_x(7, SP, 16)          # [sp, 16] = Y_cell

    # ref_rate[mi*k + ki] = Y_ref[ki] / W_ref[ki]; y_tot = sum Y_ref[ki]
    a.ldr_x(8, 29, 312)
    a.add_imm(8, 8, 64)
    a.add_reg(8, 8, 2, lsl=3)   # ref_rate base
    a.mul(9, 0, 2)
    a.add_reg(8, 8, 9, lsl=3)   # x8 = ref_rate + mi*k*8
    a.str_x(8, SP, 56)          # [sp, 56] = ref_rate_m ptr

    a.fmov_d_x(0, XZR)  # d0 = y_tot
    a.movz(10, 0)
    a.label("m1_rr_k")
    a.cmp_reg(10, 2)
    a.b_cond("ge", "m1_rr_kd")
    a.ldr_d_reg(1, 6, 10)  # Y_ref[ki]
    a.ldr_d_reg(2, 5, 10)  # W_ref[ki]
    a.fadd_d(0, 0, 1)
    a.fdiv_d(1, 1, 2)
    a.str_d_reg(1, 8, 10)
    a.add_imm(10, 10, 1)
    a.b("m1_rr_k")
    a.label("m1_rr_kd")
    a.ldr_d(3, SP, 48)     # W_tot
    a.fdiv_d(0, 0, 3)      # ref_mean[mi]
    # ref_mean ptr = ref_pi + (k + m*k)*8
    a.ldr_x(10, 29, 312)
    a.add_imm(10, 10, 64)
    a.add_reg(10, 10, 2, lsl=3)
    a.ldr_x(11, SP, 24)    # m*k
    a.add_reg(10, 10, 11, lsl=3)
    a.str_d_reg(0, 10, 0)  # ref_mean[mi] = d0
    a.fmov_x_d(12, 0)
    a.str_x(12, SP, 8)     # reuse? Wait: put ref_mean[mi] in d21!
    a.fmov_d_x(21, 12)

    # Loop gi = 0..g-1
    a.str_x(XZR, SP, 8)    # [sp, 8] = gi
    a.label("m1_pt_g")
    a.ldr_x(1, SP, 8)      # gi
    a.ldr_x(2, 29, 232)    # g
    a.cmp_reg(1, 2)
    a.b_cond("ge", "m1_pt_g_done")

    a.ldr_x(3, 29, 224)    # k
    a.ldr_x(4, 29, 408)    # pt_tot
    a.add_reg(4, 4, 3, lsl=3)  # W_cell
    a.mul(5, 1, 3)
    a.add_reg(4, 4, 5, lsl=3)  # x4 = W_cell[gi]
    a.ldr_x(6, SP, 16)         # Y_cell
    a.add_reg(6, 6, 5, lsl=3)  # x6 = Y_cell[gi]
    a.ldr_x(7, 29, 312)
    a.add_imm(7, 7, 64)        # x7 = ref_pi
    a.ldr_x(8, SP, 56)         # x8 = ref_rate_m

    a.fmov_d_x(0, XZR)  # og
    a.fmov_d_x(1, XZR)  # eg
    a.fmov_d_x(2, XZR)  # d_num
    a.fmov_d_x(3, XZR)  # d_den
    a.movz(9, 0)
    a.label("m1_pt_gk")
    a.cmp_reg(9, 3)
    a.b_cond("ge", "m1_pt_gkd")
    a.ldr_d_reg(4, 4, 9)   # wgk
    a.ldr_d_reg(5, 6, 9)   # ygk
    a.ldr_d_reg(6, 8, 9)   # r_k
    a.fadd_d(0, 0, 5)      # og += ygk
    a.fmadd_d(1, 4, 6, 1)  # eg += wgk * r_k
    a.fcmp_d_zero(4)
    a.b_cond("le", "m1_pt_gk_skip")
    a.ldr_d_reg(7, 7, 9)   # pi_k
    a.fdiv_d(8, 5, 4)      # ygk / wgk
    a.fmadd_d(2, 7, 8, 2)  # d_num += pi_k * (ygk / wgk)
    a.fadd_d(3, 3, 7)      # d_den += pi_k
    a.label("m1_pt_gk_skip")
    a.add_imm(9, 9, 1)
    a.b("m1_pt_gk")
    a.label("m1_pt_gkd")

    # idx = mi * g + gi
    a.ldr_x(10, SP, 0)     # mi
    a.ldr_x(11, 29, 232)   # g
    a.ldr_x(12, SP, 8)     # gi
    a.madd(13, 10, 11, 12) # idx
    a.ldr_x(14, SP, 40)    # crude_rate base
    a.ldr_x(15, SP, 32)    # mg

    # Store obs_total (+10*mg), exp_total (+11*mg), crude (+0), direct (+1*mg), sr (+2*mg), ind_rate (+3*mg)
    a.movz(11, 10); a.mul(11, 11, 15); a.add_reg(11, 14, 11, lsl=3)
    a.str_d_reg(0, 11, 13)  # obs_total[idx]
    a.add_reg(11, 11, 15, lsl=3)
    a.str_d_reg(1, 11, 13)  # exp_total[idx]
    a.add_reg(11, 11, 15, lsl=3)  # grp_weight base (+12*mg)
    a.ldr_d_reg(8, 11, 12)  # grp_weight[gi]

    a.fdiv_d(9, 0, 8)       # crude_rate
    a.str_d_reg(9, 14, 13)
    a.fdiv_d(10, 2, 3)      # direct_rate (keep d3 = d_den!)
    a.add_reg(11, 14, 15, lsl=3)
    a.str_d_reg(10, 11, 13)
    a.fdiv_d(11, 0, 1)      # d11 = indirect_sr (keep d1 = eg!)
    a.add_reg(11, 11, 15, lsl=3)
    a.str_d_reg(11, 11, 13)
    a.fmul_d(12, 11, 21)    # indirect_rate = sr * ref_mean[mi]
    a.add_reg(11, 11, 15, lsl=3)
    a.str_d_reg(12, 11, 13)

    # Analytical Survey Taylor Linearization SEs for (mi, gi):
    # d1 = eg, d3 = d_den, d11 = sr_val
    # Compute z_p[pi] and u_p[pi] for pi = 0..p-1 into z_buf[0..p-1] and z_buf[p..2p-1]
    a.mov_imm64(9, 0x3FF0000000000000)  # 1.0
    a.fmov_d_x(13, 9)
    a.fdiv_d(14, 13, 1)     # d14 = inv_eg = 1.0 / eg

    a.ldr_x(19, 29, 256)    # p
    a.ldr_x(20, 29, 296)    # padded_cols
    a.ldr_x(21, 29, 280)    # cols_layer
    a.ldr_x(22, 29, 392)    # psu_mat
    a.ldr_x(23, 29, 432)    # z_buf
    a.add_reg(24, 23, 19, lsl=3)  # u_buf = z_buf + p*8

    # Offsets inside each psu_mat row:
    # pw_off = (k + gi*k) * 8
    # py_off = ((1 + mi)*cols_layer + k + gi*k) * 8
    a.ldr_x(9, 29, 224)     # k
    a.ldr_x(10, SP, 8)      # gi
    a.madd(25, 10, 9, 9)    # k + gi*k
    a.ldr_x(10, SP, 0)      # mi
    a.add_imm(10, 10, 1)
    a.madd(26, 10, 21, 25)  # (1+mi)*cols_layer + k + gi*k
    a.lsl_imm(25, 25, 3)    # pw_off bytes
    a.lsl_imm(26, 26, 3)    # py_off bytes

    a.movz(27, 0)  # pi = 0..p-1
    a.label("m1_tay_p")
    a.cmp_reg(27, 19)
    a.b_cond("ge", "m1_tay_p_done")
    a.mul(10, 27, 20)
    a.add_reg(10, 22, 10, lsl=3)  # prow
    a.add_reg(11, 10, 25)         # pw
    a.add_reg(12, 10, 26)         # py

    a.fmov_d_x(15, XZR)  # zp
    a.fmov_d_x(16, XZR)  # up
    a.movz(15, 0)        # ki
    a.label("m1_tay_k")
    a.cmp_reg(15, 9)
    a.b_cond("ge", "m1_tay_kd")
    a.ldr_d_reg(17, 11, 15)  # pw[ki]
    a.ldr_d_reg(18, 12, 15)  # py[ki]
    a.ldr_d_reg(19, 4, 15)   # W_cell[gi][ki]
    a.fcmp_d_zero(19)
    a.b_cond("le", "m1_tay_k_skip")
    a.ldr_d_reg(22, 6, 15)   # Y_cell[gi][ki]
    a.ldr_d_reg(23, 7, 15)   # ref_pi[ki]
    a.fdiv_d(22, 22, 19)     # rgk = Y_cell / W_cell
    a.fmsub_d(24, 22, 17, 18)  # py - rgk * pw
    a.fmul_d(25, 3, 19)      # d_den * wgk
    a.fdiv_d(23, 23, 25)     # pi_k / (d_den * wgk)
    a.fmadd_d(15, 23, 24, 15)
    a.label("m1_tay_k_skip")
    a.ldr_d_reg(26, 8, 15)   # ref_rate[mi][ki]
    a.fmul_d(26, 26, 11)     # sr_val * r_k
    a.fmsub_d(26, 26, 17, 18)  # py - sr_val * r_k * pw
    a.fadd_d(16, 16, 26)
    a.add_imm(15, 15, 1)
    a.b("m1_tay_k")
    a.label("m1_tay_kd")
    a.fmul_d(16, 16, 14)     # up * inv_eg
    a.str_d_reg(15, 23, 27)  # z_p[pi]
    a.str_d_reg(16, 24, 27)  # u_p[pi]
    a.add_imm(27, 27, 1)
    a.b("m1_tay_p")
    a.label("m1_tay_p_done")

    # Stratified variance sum across h strata
    a.ldr_x(19, 29, 248)  # h
    a.ldr_x(20, 29, 376)  # s_start
    a.ldr_x(21, 29, 384)  # s_npsu
    a.fmov_d_x(15, XZR)   # var_d
    a.fmov_d_x(16, XZR)   # var_s
    a.movz(10, 0)         # s
    a.label("m1_tay_s")
    a.cmp_reg(10, 19)
    a.b_cond("ge", "m1_tay_s_done")
    a.ldr_w_reg(11, 20, 10)  # st
    a.ldr_w_reg(12, 21, 10)  # nh
    a.fmov_d_x(17, XZR)      # zm
    a.fmov_d_x(18, XZR)      # um
    a.movz(14, 0)
    a.label("m1_tay_sm")
    a.cmp_reg(14, 12)
    a.b_cond("ge", "m1_tay_smd")
    a.add_reg(15, 11, 14)
    a.ldr_d_reg(19, 23, 15)
    a.ldr_d_reg(22, 24, 15)
    a.fadd_d(17, 17, 19)
    a.fadd_d(18, 18, 22)
    a.add_imm(14, 14, 1)
    a.b("m1_tay_sm")
    a.label("m1_tay_smd")
    a.ucvtf_d_x(23, 12)      # d23 = (double)nh
    a.fdiv_d(17, 17, 23)     # zm /= nh
    a.fdiv_d(18, 18, 23)     # um /= nh
    a.sub_imm(15, 12, 1)
    a.ucvtf_d_x(24, 15)      # (double)(nh - 1)
    a.fdiv_d(23, 23, 24)     # sc = nh / (nh - 1)

    a.fmov_d_x(25, XZR)      # sd
    a.fmov_d_x(26, XZR)      # ss
    a.movz(14, 0)
    a.label("m1_tay_sv")
    a.cmp_reg(14, 12)
    a.b_cond("ge", "m1_tay_svd")
    a.add_reg(15, 11, 14)
    a.ldr_d_reg(19, 23, 15)
    a.ldr_d_reg(22, 24, 15)
    a.fsub_d(19, 19, 17)
    a.fsub_d(22, 22, 18)
    a.fmadd_d(25, 19, 19, 25)
    a.fmadd_d(26, 22, 22, 26)
    a.add_imm(14, 14, 1)
    a.b("m1_tay_sv")
    a.label("m1_tay_svd")
    a.fmadd_d(15, 23, 25, 15)
    a.fmadd_d(16, 23, 26, 16)
    a.add_imm(10, 10, 1)
    a.b("m1_tay_s")
    a.label("m1_tay_s_done")

    # Finite-preserving variance sqrt: clamp finite negative rounding noise to 0.0,
    # NEVER clamp NaN / +-Inf (propagate to final 0x7FF output guard -> EC_NONFINITE_OUT)
    a.fmov_d_x(27, XZR)
    a.fmov_x_d(11, 15)
    a.ubfx(11, 11, 52, 11)
    a.cmp_imm(11, 0x7FF)
    a.b_cond("eq", "m1_tay_vd_nf")
    a.fcmp_d_zero(15)
    a.fcsel_d(15, 27, 15, "mi")
    a.fsqrt_d(15, 15)
    a.label("m1_tay_vd_nf")

    a.fmov_x_d(11, 16)
    a.ubfx(11, 11, 52, 11)
    a.cmp_imm(11, 0x7FF)
    a.b_cond("eq", "m1_tay_vs_nf")
    a.fcmp_d_zero(16)
    a.fcsel_d(16, 27, 16, "mi")
    a.fsqrt_d(16, 16)
    a.label("m1_tay_vs_nf")

    # Store taylor_se_direct (+4*mg) and taylor_se_sr (+5*mg) at idx = x13
    a.ldr_x(14, SP, 40)
    a.ldr_x(15, SP, 32)
    a.add_reg(14, 14, 15, lsl=5)  # + 4*mg*8 (lsl #5 = *32!)
    a.str_d_reg(15, 14, 13)
    a.add_reg(14, 14, 15, lsl=3)  # + 5*mg*8
    a.str_d_reg(16, 14, 13)

    a.ldr_x(1, SP, 8)
    a.add_imm(1, 1, 1)
    a.str_x(1, SP, 8)
    a.b("m1_pt_g")
    a.label("m1_pt_g_done")

    a.ldr_x(0, SP, 0)
    a.add_imm(0, 0, 1)
    a.str_x(0, SP, 0)
    a.b("m1_pt_m")
    a.label("m1_pt_done")
    a.add_imm(SP, SP, 64)

    # =========================================================================
    # 4. FUSED 4-REPLICATE x 8-DOUBLE (16-ACCUMULATOR v16..v31) RAO-WU BOOTSTRAP!
    # =========================================================================
    a.ldr_x(0, 29, 264)  # boot_reps
    a.cbz(0, "m1_boot_done")

    a.ldr_x(1, 29, 272)
    a.str_x(1, 29, 496)  # rng_state = seed

    # Compute direct_rate_ptr & indirect_sr_ptr for centered variance
    a.ldr_x(2, 29, 216)  # m
    a.ldr_x(3, 29, 224)  # k
    a.ldr_x(4, 29, 232)  # g
    a.mul(5, 2, 3)       # m*k
    a.add_reg(5, 5, 3)
    a.add_reg(5, 5, 2)   # base_mg = k + m*k + m
    a.mul(6, 2, 4)       # mg = m * g
    a.ldr_x(7, 29, 312)
    a.add_imm(7, 7, 64)
    a.add_reg(7, 7, 5, lsl=3)  # crude_rate base

    a.sub_imm(SP, SP, 64)
    a.str_x(XZR, SP, 0)   # [sp, 0] = b_base
    a.str_x(6, SP, 8)     # [sp, 8] = mg
    a.str_x(7, SP, 16)    # [sp, 16] = crude_rate base
    a.add_reg(8, 7, 6, lsl=3)
    a.str_x(8, SP, 24)    # [sp, 24] = direct_rate base
    a.add_reg(8, 8, 6, lsl=3)
    a.str_x(8, SP, 32)    # [sp, 32] = indirect_sr base

    a.label("m1_boot_b4")
    a.ldr_x(0, SP, 0)     # b_base
    a.ldr_x(1, 29, 264)   # boot_reps
    a.cmp_reg(0, 1)
    a.b_cond("ge", "m1_boot_finalize")

    # rem = min(4, boot_reps - b_base)
    a.sub_reg(2, 1, 0)
    a.movz(3, 4)
    a.cmp_reg(2, 3)
    a.csel(2, 2, 3, "lo")
    a.str_x(2, SP, 40)    # [sp, 40] = rem

    # Zero m4_buf (p * 32 bytes) via NEON STP Q
    a.ldr_x(3, 29, 416)   # m4_buf
    a.ldr_x(4, 29, 256)   # p
    a.zero_q(0)
    a.label("m1_zero_m4")
    a.stp_q_post(0, 0, 3, 32)
    a.subs_imm(4, 4, 1)
    a.b_cond("ne", "m1_zero_m4")

    # Generate rem replicates of Rao-Wu multipliers into m4_buf[psu * 4 + r]
    # Load SplitMix64 constants into registers once!
    a.mov_imm64(19, 0x9E3779B97F4A7C15)
    a.mov_imm64(20, 0xBF58476D1CE4E5B9)
    a.mov_imm64(21, 0x94D049BB133111EB)
    a.ldr_x(22, 29, 496)  # rng_state
    a.ldr_x(23, 29, 248)  # h
    a.ldr_x(24, 29, 376)  # s_start
    a.ldr_x(25, 29, 384)  # s_npsu
    a.ldr_x(26, 29, 416)  # m4_buf
    a.ldr_x(27, SP, 40)   # rem

    a.movz(0, 0)  # r = 0..rem-1
    a.label("m1_rng_r")
    a.cmp_reg(0, 27)
    a.b_cond("ge", "m1_rng_done")
    a.add_reg(28, 26, 0, lsl=3)  # m4_buf + r*8
    a.movz(1, 0)  # s = 0..h-1
    a.label("m1_rng_s")
    a.cmp_reg(1, 23)
    a.b_cond("ge", "m1_rng_s_done")
    a.ldr_w_reg(2, 24, 1)  # st
    a.ldr_w_reg(3, 25, 1)  # nh
    a.sub_imm(4, 3, 1)     # d = nh - 1
    a.ucvtf_d_x(0, 3)
    a.ucvtf_d_x(1, 4)
    a.fdiv_d(0, 0, 1)      # d0 = scale = nh / (nh - 1)
    a.label("m1_rng_d")
    a.add_reg(22, 22, 19)          # state += 0x9E37...
    a.eor_reg(5, 22, 22, 1, 30)    # z = state ^ (state >> 30)
    a.mul(5, 5, 20)                # * 0xBF58...
    a.eor_reg(5, 5, 5, 1, 27)      # ^ (z >> 27)
    a.mul(5, 5, 21)                # * 0x94D0...
    a.eor_reg(5, 5, 5, 1, 31)      # ^ (z >> 31)
    a.umulh(6, 5, 3)               # j = (u128(z) * nh) >> 64
    a.add_reg(6, 2, 6)             # psu_idx = st + j
    a.lsl_imm(7, 6, 5)             # psu_idx * 32 bytes
    a.ldr_d_reg(2, 28, 7, shift3=False)
    a.fadd_d(2, 2, 0)
    a.str_d_reg(2, 28, 7, shift3=False)
    a.subs_imm(4, 4, 1)
    a.b_cond("ne", "m1_rng_d")
    a.add_imm(1, 1, 1)
    a.b("m1_rng_s")
    a.label("m1_rng_s_done")
    a.add_imm(0, 0, 1)
    a.b("m1_rng_r")
    a.label("m1_rng_done")
    a.str_x(22, 29, 496)  # save rng_state

    # === 16-ACCUMULATOR (v16..v31) ZERO-SPILL NEON OUTER-PRODUCT GEMM ===
    # Computes rep4_buf[0..3][0..padded_cols-1] = m4_buf^T * psu_col
    a.ldr_x(19, 29, 304)  # n_tiles
    a.ldr_x(20, 29, 256)  # p
    a.ldr_x(21, 29, 400)  # psu_col (walks linearly through all tiles!)
    a.ldr_x(22, 29, 416)  # m4_buf
    a.ldr_x(23, 29, 424)  # rep4_buf[0]
    a.ldr_x(24, 29, 296)
    a.lsl_imm(24, 24, 3)  # rep_stride = padded_cols * 8
    a.add_reg(25, 23, 24) # rep4_buf[1]
    a.add_reg(26, 25, 24) # rep4_buf[2]
    a.add_reg(27, 26, 24) # rep4_buf[3]

    a.movz(0, 0)  # t = 0..n_tiles-1
    a.label("m1_gemm_t")
    a.cmp_reg(0, 19)
    a.b_cond("ge", "m1_gemm_done")
    # Zero all 16 FP64 NEON accumulators v16..v31
    for v in range(16, 32):
        a.zero_q(v)

    a.mov(1, 22)  # x1 = m4_buf ptr
    a.lsr_imm(2, 20, 1)  # x2 = p // 2 pairs
    a.cbz(2, "m1_gemm_p_tail")
    # 2x PSU-unrolled outer-product loop using v0..v5 and v6..v11 to overlap L1 loads & FMA!
    a.label("m1_gemm_p2")
    a.ldp_q_post(4, 5, 1, 32)     # PSU 0 mults: q4={m0,m1}, q5={m2,m3}
    a.ldp_q_post(0, 1, 21, 32)    # PSU 0 cols 0..3
    a.ldp_q_post(2, 3, 21, 32)    # PSU 0 cols 4..7
    a.ldp_q_post(10, 11, 1, 32)   # PSU 1 mults (prefetched while PSU 0 FMAs run!)
    a.ldp_q_post(6, 7, 21, 32)    # PSU 1 cols 0..3
    a.fmla_2d_lane(16, 0, 4, 0)
    a.fmla_2d_lane(17, 1, 4, 0)
    a.fmla_2d_lane(18, 2, 4, 0)
    a.fmla_2d_lane(19, 3, 4, 0)
    a.ldp_q_post(8, 9, 21, 32)    # PSU 1 cols 4..7
    a.fmla_2d_lane(20, 0, 4, 1)
    a.fmla_2d_lane(21, 1, 4, 1)
    a.fmla_2d_lane(22, 2, 4, 1)
    a.fmla_2d_lane(23, 3, 4, 1)
    a.fmla_2d_lane(24, 0, 5, 0)
    a.fmla_2d_lane(25, 1, 5, 0)
    a.fmla_2d_lane(26, 2, 5, 0)
    a.fmla_2d_lane(27, 3, 5, 0)
    a.fmla_2d_lane(28, 0, 5, 1)
    a.fmla_2d_lane(29, 1, 5, 1)
    a.fmla_2d_lane(30, 2, 5, 1)
    a.fmla_2d_lane(31, 3, 5, 1)
    a.fmla_2d_lane(16, 6, 10, 0)
    a.fmla_2d_lane(17, 7, 10, 0)
    a.fmla_2d_lane(18, 8, 10, 0)
    a.fmla_2d_lane(19, 9, 10, 0)
    a.fmla_2d_lane(20, 6, 10, 1)
    a.fmla_2d_lane(21, 7, 10, 1)
    a.fmla_2d_lane(22, 8, 10, 1)
    a.fmla_2d_lane(23, 9, 10, 1)
    a.fmla_2d_lane(24, 6, 11, 0)
    a.fmla_2d_lane(25, 7, 11, 0)
    a.fmla_2d_lane(26, 8, 11, 0)
    a.fmla_2d_lane(27, 9, 11, 0)
    a.fmla_2d_lane(28, 6, 11, 1)
    a.fmla_2d_lane(29, 7, 11, 1)
    a.fmla_2d_lane(30, 8, 11, 1)
    a.fmla_2d_lane(31, 9, 11, 1)
    a.subs_imm(2, 2, 1)
    a.b_cond("ne", "m1_gemm_p2")

    a.label("m1_gemm_p_tail")
    a.ubfx(2, 20, 0, 1)
    a.cbz(2, "m1_gemm_p_done")
    a.ldp_q_post(4, 5, 1, 32)
    a.ldp_q_post(0, 1, 21, 32)
    a.ldp_q_post(2, 3, 21, 32)
    a.fmla_2d_lane(16, 0, 4, 0)
    a.fmla_2d_lane(17, 1, 4, 0)
    a.fmla_2d_lane(18, 2, 4, 0)
    a.fmla_2d_lane(19, 3, 4, 0)
    a.fmla_2d_lane(20, 0, 4, 1)
    a.fmla_2d_lane(21, 1, 4, 1)
    a.fmla_2d_lane(22, 2, 4, 1)
    a.fmla_2d_lane(23, 3, 4, 1)
    a.fmla_2d_lane(24, 0, 5, 0)
    a.fmla_2d_lane(25, 1, 5, 0)
    a.fmla_2d_lane(26, 2, 5, 0)
    a.fmla_2d_lane(27, 3, 5, 0)
    a.fmla_2d_lane(28, 0, 5, 1)
    a.fmla_2d_lane(29, 1, 5, 1)
    a.fmla_2d_lane(30, 2, 5, 1)
    a.fmla_2d_lane(31, 3, 5, 1)
    a.label("m1_gemm_p_done")

    a.stp_q_post(16, 17, 23, 32)
    a.stp_q_post(18, 19, 23, 32)
    a.stp_q_post(20, 21, 25, 32)
    a.stp_q_post(22, 23, 25, 32)
    a.stp_q_post(24, 25, 26, 32)
    a.stp_q_post(26, 27, 26, 32)
    a.stp_q_post(28, 29, 27, 32)
    a.stp_q_post(30, 31, 27, 32)

    a.add_imm(0, 0, 1)
    a.b("m1_gemm_t")
    a.label("m1_gemm_done")

    # Reduce each of the rem replicates in rep4_buf[0..rem-1] into sum_d, sq_d, sum_s, sq_s
    a.ldr_x(19, 29, 216)  # m
    a.ldr_x(20, 29, 224)  # k
    a.ldr_x(21, 29, 232)  # g
    a.ldr_x(22, 29, 280)  # cols_layer
    a.ldr_x(23, 29, 472)  # pi_b
    a.ldr_x(24, 29, 480)  # r_ref_b
    a.ldr_x(25, 29, 440)  # sum_d
    a.ldr_x(26, 29, 448)  # sq_d
    a.ldr_x(27, 29, 456)  # sum_s
    a.ldr_x(28, 29, 464)  # sq_s

    a.movz(0, 0)  # r = 0..rem-1
    a.label("m1_red_r")
    a.ldr_x(1, SP, 40)
    a.cmp_reg(0, 1)
    a.b_cond("ge", "m1_red_r_done")
    # rbuf = rep4_buf + r * padded_cols * 8
    a.ldr_x(2, 29, 296)
    a.mul(2, 0, 2)
    a.ldr_x(3, 29, 424)
    a.add_reg(3, 3, 2, lsl=3)  # x3 = Wr (= rbuf)
    a.add_reg(4, 3, 20, lsl=3) # x4 = Wc (= rbuf + k*8)

    # wt = sum Wr[0..k-1], pi_b[ki] = Wr[ki] / wt
    a.fmov_d_x(0, XZR)
    a.movz(5, 0)
    a.label("m1_r_wt")
    a.cmp_reg(5, 20)
    a.b_cond("ge", "m1_r_wtd")
    a.ldr_d_reg(1, 3, 5)
    a.fadd_d(0, 0, 1)
    a.add_imm(5, 5, 1)
    a.b("m1_r_wt")
    a.label("m1_r_wtd")
    a.movz(5, 0)
    a.label("m1_r_pi")
    a.cmp_reg(5, 20)
    a.b_cond("ge", "m1_r_pid")
    a.ldr_d_reg(1, 3, 5)
    a.fdiv_d(1, 1, 0)
    a.str_d_reg(1, 23, 5)
    a.add_imm(5, 5, 1)
    a.b("m1_r_pi")
    a.label("m1_r_pid")

    # Loop mi = 0..m-1
    a.movz(6, 0)
    a.label("m1_r_m")
    a.cmp_reg(6, 19)
    a.b_cond("ge", "m1_r_md")
    a.add_imm(7, 6, 1)
    a.mul(7, 7, 22)
    a.add_reg(7, 3, 7, lsl=3)   # x7 = Yr
    a.add_reg(8, 7, 20, lsl=3)  # x8 = Yc
    # r_ref_b[ki] = Yr[ki] / Wr[ki]
    a.movz(5, 0)
    a.label("m1_r_rr")
    a.cmp_reg(5, 20)
    a.b_cond("ge", "m1_r_rrd")
    a.ldr_d_reg(1, 7, 5)
    a.ldr_d_reg(2, 3, 5)
    a.fdiv_d(1, 1, 2)
    a.str_d_reg(1, 24, 5)
    a.add_imm(5, 5, 1)
    a.b("m1_r_rr")
    a.label("m1_r_rrd")

    # Loop gi = 0..g-1
    a.movz(9, 0)
    a.mul(10, 6, 21)  # idx = mi * g + gi
    a.ldr_x(14, SP, 24)  # direct_rate base
    a.ldr_x(15, SP, 32)  # indirect_sr base
    a.label("m1_r_g")
    a.cmp_reg(9, 21)
    a.b_cond("ge", "m1_r_gd")
    a.mul(11, 9, 20)
    a.add_reg(12, 4, 11, lsl=3)  # w_gk
    a.add_reg(13, 8, 11, lsl=3)  # y_gk

    a.zero_q(0)  # v0.2d = og
    a.zero_q(1)  # v1.2d = eg
    a.zero_q(2)  # v2.2d = d_num
    a.zero_q(3)  # v3.2d = d_den
    a.movz(5, 0)  # ki
    # Fast NEON .2d 4-stratum paired LDP Q + dual FDIV.2D loop (hides divide latency!)
    a.label("m1_r_k4")
    a.add_imm(11, 5, 4)
    a.cmp_reg(11, 20)
    a.b_cond("hi", "m1_r_k2")
    a.add_reg(11, 12, 5, lsl=3)
    a.ldp_q(4, 5, 11, 0)          # v4={w0,w1}, v5={w2,w3}
    a.fcmgt_2d_zero(12, 4)
    a.fcmgt_2d_zero(13, 5)
    a.and_16b(12, 12, 13)
    a.uminv_4s(12, 12)
    a.umov_w_s0(11, 12)
    a.cbz(11, "m1_r_k2")
    a.add_reg(11, 13, 5, lsl=3)
    a.ldp_q(6, 7, 11, 0)          # v6={y0,y1}, v7={y2,y3}
    a.add_reg(11, 24, 5, lsl=3)
    a.ldp_q(8, 9, 11, 0)          # v8={r0,r1}, v9={r2,r3}
    a.add_reg(11, 23, 5, lsl=3)
    a.ldp_q(10, 11, 11, 0)        # v10={pi0,pi1}, v11={pi2,pi3}
    a.fdiv_2d(14, 6, 4)           # y0..1 / w0..1
    a.fdiv_2d(15, 7, 5)           # y2..3 / w2..3 (overlapped!)
    a.fadd_2d(0, 0, 6)
    a.fmla_2d(1, 4, 8)
    a.fadd_2d(3, 3, 10)
    a.fadd_2d(0, 0, 7)
    a.fmla_2d(1, 5, 9)
    a.fadd_2d(3, 3, 11)
    a.fmla_2d(2, 10, 14)
    a.fmla_2d(2, 11, 15)
    a.add_imm(5, 5, 4)
    a.b("m1_r_k4")

    # Fast NEON .2d 2-stratum vector loop (fdiv.2d + fmla.2d + fadd.2d)
    a.label("m1_r_k2")
    a.add_imm(11, 5, 2)
    a.cmp_reg(11, 20)
    a.b_cond("hi", "m1_r_k_tail_prep")
    a.add_reg(11, 12, 5, lsl=3)   # &w_gk[ki]
    a.ldr_q(4, 11, 0)             # v4 = {w0, w1}
    a.add_reg(11, 13, 5, lsl=3)   # &y_gk[ki]
    a.ldr_q(5, 11, 0)             # v5 = {y0, y1}
    a.add_reg(11, 24, 5, lsl=3)   # &r_ref_b[ki]
    a.ldr_q(6, 11, 0)             # v6 = {r0, r1}
    a.fcmgt_2d_zero(7, 4)         # all-1s iff both w0 > 0 and w1 > 0
    a.uminv_4s(7, 7)
    a.umov_w_s0(11, 7)
    a.cbz(11, "m1_r_k_tail_prep")
    a.add_reg(11, 23, 5, lsl=3)   # &pi_b[ki]
    a.ldr_q(7, 11, 0)             # v7 = {pi0, pi1}
    a.fadd_2d(0, 0, 5)            # og += y
    a.fmla_2d(1, 4, 6)            # eg += w * r_ref
    a.fdiv_2d(8, 5, 4)            # y / w (2 parallel FP64 divs!)
    a.fmla_2d(2, 7, 8)            # d_num += pi * (y / w)
    a.fadd_2d(3, 3, 7)            # d_den += pi
    a.add_imm(5, 5, 2)
    a.b("m1_r_k2")

    a.label("m1_r_k_tail_prep")
    a.faddp_d(0, 0)
    a.faddp_d(1, 1)
    a.faddp_d(2, 2)
    a.faddp_d(3, 3)

    a.label("m1_r_k")
    a.cmp_reg(5, 20)
    a.b_cond("ge", "m1_r_kd")
    a.ldr_d_reg(4, 12, 5)   # wv
    a.ldr_d_reg(5, 13, 5)   # yv
    a.ldr_d_reg(6, 24, 5)   # r_ref_b[ki]
    a.fadd_d(0, 0, 5)
    a.fmadd_d(1, 4, 6, 1)
    a.fcmp_d_zero(4)
    a.b_cond("le", "m1_r_k_skip")
    a.ldr_d_reg(7, 23, 5)   # pi_b[ki]
    a.fdiv_d(8, 5, 4)
    a.fmadd_d(2, 7, 8, 2)
    a.fadd_d(3, 3, 7)
    a.label("m1_r_k_skip")
    a.add_imm(5, 5, 1)
    a.b("m1_r_k")
    a.label("m1_r_kd")

    a.fdiv_d(2, 2, 3)        # dv
    a.fdiv_d(0, 0, 1)        # sv
    a.ldr_d_reg(4, 14, 10)   # direct_rate[idx]
    a.ldr_d_reg(5, 15, 10)   # indirect_sr[idx]
    a.fsub_d(2, 2, 4)        # dd = dv - direct_rate[idx]
    a.fsub_d(0, 0, 5)        # ds = sv - indirect_sr[idx]

    a.ldr_d_reg(6, 25, 10); a.fadd_d(6, 6, 2); a.str_d_reg(6, 25, 10)
    a.ldr_d_reg(7, 26, 10); a.fmadd_d(7, 2, 2, 7); a.str_d_reg(7, 26, 10)
    a.ldr_d_reg(8, 27, 10); a.fadd_d(8, 8, 0); a.str_d_reg(8, 27, 10)
    a.ldr_d_reg(9, 28, 10); a.fmadd_d(9, 0, 0, 9); a.str_d_reg(9, 28, 10)

    a.add_imm(10, 10, 1)
    a.add_imm(9, 9, 1)
    a.b("m1_r_g")
    a.label("m1_r_gd")

    a.add_imm(6, 6, 1)
    a.b("m1_r_m")
    a.label("m1_r_md")

    a.add_imm(0, 0, 1)
    a.b("m1_red_r")
    a.label("m1_red_r_done")

    a.ldr_x(0, SP, 0)
    a.add_imm(0, 0, 4)
    a.str_x(0, SP, 0)
    a.b("m1_boot_b4")

    # Finalize boot_mean_direct (+6*mg), boot_se_direct (+7*mg), boot_mean_sr (+8*mg), boot_se_sr (+9*mg)
    a.label("m1_boot_finalize")
    a.ldr_x(0, 29, 264)   # B
    a.ldr_x(1, SP, 8)     # mg
    a.ldr_x(2, SP, 16)    # crude_rate base
    a.ldr_x(3, SP, 24)    # direct_rate base
    a.ldr_x(4, SP, 32)    # indirect_sr base
    a.movz(5, 6); a.mul(5, 5, 1)
    a.add_reg(6, 2, 5, lsl=3)   # boot_mean_direct (+6*mg)
    a.add_reg(7, 6, 1, lsl=3)   # boot_se_direct   (+7*mg)
    a.add_reg(8, 7, 1, lsl=3)   # boot_mean_sr     (+8*mg)
    a.add_reg(9, 8, 1, lsl=3)   # boot_se_sr       (+9*mg)
    a.ldr_x(19, 29, 440)  # sum_d
    a.ldr_x(20, 29, 448)  # sq_d
    a.ldr_x(21, 29, 456)  # sum_s
    a.ldr_x(22, 29, 464)  # sq_s

    a.ucvtf_d_x(10, 0)    # d10 = (double)B
    a.mov_imm64(10, 0x3FF0000000000000)
    a.fmov_d_x(11, 10)
    a.fdiv_d(11, 11, 10)  # d11 = 1.0 / B
    a.sub_imm(12, 0, 1)   # B - 1
    a.ucvtf_d_x(12, 12)   # d12 = (double)(B - 1)
    a.fmov_d_x(13, XZR)   # d13 = 0.0

    a.movz(14, 0)
    a.label("m1_bf_l")
    a.cmp_reg(14, 1)
    a.b_cond("ge", "m1_bf_d")
    a.ldr_d_reg(0, 19, 14)  # sum_d
    a.ldr_d_reg(1, 20, 14)  # sq_d
    a.ldr_d_reg(2, 21, 14)  # sum_s
    a.ldr_d_reg(3, 22, 14)  # sq_s
    a.fmul_d(4, 0, 11)      # md_off
    a.fmul_d(5, 2, 11)      # ms_off
    a.ldr_d_reg(6, 3, 14)   # direct_rate
    a.ldr_d_reg(7, 4, 14)   # indirect_sr
    a.fadd_d(6, 6, 4)
    a.fadd_d(7, 7, 5)
    a.str_d_reg(6, 6, 14)   # boot_mean_direct
    a.str_d_reg(7, 8, 14)   # boot_mean_sr
    a.cmp_imm(0, 1)
    a.b_cond("le", "m1_bf_skip_se")
    a.fmul_d(8, 4, 4)
    a.fmsub_d(8, 10, 8, 1)  # sq_d - B * md_off^2
    a.fdiv_d(8, 8, 12)
    a.fmov_x_d(11, 8)
    a.ubfx(11, 11, 52, 11)
    a.cmp_imm(11, 0x7FF)
    a.b_cond("eq", "m1_bf_vd_nf")
    a.fcmp_d_zero(8)
    a.fcsel_d(8, 13, 8, "mi")
    a.fsqrt_d(8, 8)
    a.label("m1_bf_vd_nf")
    a.str_d_reg(8, 7, 14)

    a.fmul_d(9, 5, 5)
    a.fmsub_d(9, 10, 9, 3)  # sq_s - B * ms_off^2
    a.fdiv_d(9, 9, 12)
    a.fmov_x_d(11, 9)
    a.ubfx(11, 11, 52, 11)
    a.cmp_imm(11, 0x7FF)
    a.b_cond("eq", "m1_bf_vs_nf")
    a.fcmp_d_zero(9)
    a.fcsel_d(9, 13, 9, "mi")
    a.fsqrt_d(9, 9)
    a.label("m1_bf_vs_nf")
    a.str_d_reg(9, 9, 14)
    a.label("m1_bf_skip_se")
    a.add_imm(14, 14, 1)
    a.b("m1_bf_l")
    a.label("m1_bf_d")
    a.add_imm(SP, SP, 64)

    a.label("m1_boot_done")
    # --- STOP COMPUTE TIMER ---
    a.isb()
    a.mrs_cntvct(19)         # t_comp1
    a.ldr_x(20, 29, 488)     # t_comp0
    a.sub_reg(20, 19, 20)    # comp_ticks
    a.ldr_x(21, 29, 16)      # freq
    a.mov(0, 20)
    a.mov(1, 21)
    a.bl("fn_ticks_to_ns")
    a.mov(22, 0)             # comp_ns
    a.ldr_x(23, 29, 24)      # t_start
    a.sub_reg(23, 19, 23)    # tot_ticks

    # Output finiteness guard on ALL n_out_f64 doubles
    a.ldr_x(0, 29, 312)
    a.add_imm(0, 0, 64)
    a.ldr_x(1, 29, 328)
    a.bl("fn_check_finite_f64")
    a.cbz(0, "exit_nonfinite_out")

    # Fill 64-byte RISKO1\0\0 output header
    a.ldr_x(10, 29, 312)
    a.mov_imm64(11, struct.unpack("<Q", b"RISKO1\x00\x00")[0])
    a.str_x(11, 10, 0)
    a.ldr_x(11, 29, 232); a.str_w(11, 10, 8)   # g
    a.ldr_x(11, 29, 216); a.str_w(11, 10, 12)  # m
    a.ldr_x(11, 29, 224); a.str_w(11, 10, 16)  # k
    a.ldr_x(11, 29, 264); a.str_w(11, 10, 20)  # boot_reps
    a.str_x(21, 10, 24)  # cntfrq_hz
    a.str_x(20, 10, 32)  # compute_ticks
    a.str_x(22, 10, 40)  # compute_ns
    a.str_x(23, 10, 48)  # total_ticks
    a.str_x(XZR, 10, 56)

    # Safe atomic-style output write with inode aliasing check
    a.ldr_x(0, 29, 8)    # out_path
    a.ldr_x(1, 29, 48)   # in_dev
    a.ldr_x(2, 29, 56)   # in_ino
    a.ldr_x(3, 29, 312)  # out_buf
    a.ldr_x(4, 29, 320)  # out_bytes
    a.bl("fn_write_output_safe")
    a.movz(0, EC_OK)
    a.b("fn_sys_exit")

    # =========================================================================
    # MODE 2: CMSV2801 -- Official CMS-HCC V28 128-bit Bitmask Hierarchy +
    # 2-Profile Interleaved NEON .2d 8-Lane Byte-LUT + Branchless Interactions
    #
    # Local slots on [x29, #208..360]:
    #   208: n_profiles  216: coefs_ptr   224: sup_ptr     232: imasks_ptr
    #   240: iflags_ptr  248: prof_ptr    256: out_buf     264: out_bytes
    #   272: byte_lut    280: flag_lut    288: cnt_lut     296: t_comp0
    #   304: total_sup   312: total_act   320: parent_lo   328: parent_hi
    #   336: iany_lo     344: iany_hi     352: scores_ptr
    # =========================================================================
    a.label("mode2_entry")
    a.ldr_x(19, 29, 32)  # in_buf
    a.ldr_w(0, 19, 8)    # n_profiles
    a.ldr_w(1, 19, 12)   # n_segs == 7
    a.ldr_w(2, 19, 16)   # n_hccs == 115
    a.ldr_w(5, 19, 20)   # n_cats == 11
    a.ldr_w(3, 19, 24)   # n_inters == 11
    a.ldr_w(4, 19, 28)   # n_terms == 164
    a.cbz(0, "exit_bad_format")
    a.cmp_imm(1, 7);   a.b_cond("ne", "exit_bad_format")
    a.cmp_imm(2, 115); a.b_cond("ne", "exit_bad_format")
    a.cmp_imm(5, 11);  a.b_cond("ne", "exit_bad_format")
    a.cmp_imm(3, 11);  a.b_cond("ne", "exit_bad_format")
    a.cmp_imm(4, 164); a.b_cond("ne", "exit_bad_format")
    a.str_x(0, 29, 208)

    # Exact expected input length: 64 + 7*164*8 + 128*16 + 11*32 + 64 + n*24 = 11712 + n*24
    a.movz(5, 24)
    a.mul(5, 0, 5)
    a.movz(6, 11712)
    a.add_reg(5, 5, 6)
    a.ldr_x(7, 29, 40)
    a.cmp_reg(5, 7)
    a.b_cond("ne", "exit_bad_format")

    # Save input section pointers
    a.add_imm(8, 19, 64);     a.str_x(8, 29, 216)   # coefs (9184 B)
    a.movz(9, 9184); a.add_reg(8, 8, 9); a.str_x(8, 29, 224)  # sup (2048 B)
    a.add_imm(8, 8, 2048);    a.str_x(8, 29, 232)   # imasks (352 B)
    a.add_imm(8, 8, 352);     a.str_x(8, 29, 240)   # iflags (64 B)
    a.add_imm(8, 8, 64);      a.str_x(8, 29, 248)   # profiles (n * 24 B)

    # Validate all 7*164 = 1148 coefficients finite
    a.ldr_x(0, 29, 216)
    a.movz(1, 1148)
    a.bl("fn_check_finite_f64")
    a.cbz(0, "exit_nonfinite_in")

    # Validate all n_profiles bounds (rhi>>51 == 0, seg < 7, age_sex < 24, meta>>13 == 0)
    a.ldr_x(0, 29, 208)  # n
    a.ldr_x(1, 29, 248)  # profiles ptr
    a.label("m2_val_p")
    a.ldr_x(2, 1, 8)     # rhi
    a.ldr_x(3, 1, 16)    # meta
    a.add_imm(1, 1, 24)
    a.lsr_imm(4, 2, 51)
    a.cbnz(4, "exit_bad_format")
    a.ubfx(4, 3, 0, 3)
    a.cmp_imm(4, 7)
    a.b_cond("hs", "exit_bad_format")
    a.ubfx(4, 3, 3, 5)
    a.cmp_imm(4, 24)
    a.b_cond("hs", "exit_bad_format")
    a.lsr_imm(4, 3, 13)
    a.cbnz(4, "exit_bad_format")
    a.subs_imm(0, 0, 1)
    a.b_cond("ne", "m2_val_p")

    # Allocate output buffer (64 + 168 + n*8) and LUT slab (215040 + 896 + 896 = 216832 -> 229376 B)
    a.ldr_x(0, 29, 208)
    a.lsl_imm(0, 0, 3)
    a.add_imm(0, 0, 232)  # 64 + 56 + 56 + 56 = 232
    a.str_x(0, 29, 264)
    a.bl("fn_alloc_anon")
    a.str_x(0, 29, 256)
    a.ldr_x(1, 29, 264)
    a.bl("fn_pretouch")
    a.add_imm(1, 0, 232)
    a.str_x(1, 29, 352)   # scores_ptr

    a.mov_imm64(0, 229376)
    a.bl("fn_alloc_anon")
    a.mov_imm64(1, 229376)
    a.bl("fn_pretouch")
    a.str_x(0, 29, 272)   # byte_lut (7 * 15 * 256 * 8 = 215040 B)
    a.mov_imm64(1, 215040)
    a.add_reg(0, 0, 1)
    a.str_x(0, 29, 280)   # flag_lut (7 * 16 * 8 = 896 B)
    a.add_imm(0, 0, 896)
    a.str_x(0, 29, 288)   # cnt_lut (7 * 16 * 8 = 896 B)

    # --- START PURE COMPUTE TIMER ---
    a.isb()
    a.mrs_cntvct(0)
    a.str_x(0, 29, 296)   # t_comp0

    # 1. Build parent_lo, parent_hi from suppress_masks[0..114]
    a.ldr_x(1, 29, 224)   # sup_ptr
    a.movz(2, 0)          # parent_lo
    a.movz(3, 0)          # parent_hi
    a.movz(4, 0)          # b = 0..114
    a.movz(5, 1)          # constant 1
    a.label("m2_pm_l")
    a.cmp_imm(4, 115)
    a.b_cond("ge", "m2_pm_d")
    a.lsl_imm(6, 4, 4)
    a.add_reg(6, 1, 6)
    a.ldp_x(7, 8, 6, 0)
    a.orr(7, 7, 8)
    a.cbz(7, "m2_pm_next")
    a.cmp_imm(4, 64)
    a.b_cond("hs", "m2_pm_hi")
    a.lslv(9, 5, 4)
    a.orr(2, 2, 9)
    a.b("m2_pm_next")
    a.label("m2_pm_hi")
    a.sub_imm(10, 4, 64)
    a.lslv(9, 5, 10)
    a.orr(3, 3, 9)
    a.label("m2_pm_next")
    a.add_imm(4, 4, 1)
    a.b("m2_pm_l")
    a.label("m2_pm_d")
    a.str_x(2, 29, 320)
    a.str_x(3, 29, 328)

    # 2. Build data-driven split interaction lists (nodis vs dis) in free slab tail:
    #   [x29, 360] = nodis_tbl (at cnt_lut + 896: 11 * 40 B, entries: m1_lo, m1_hi, m2_lo, m2_hi, j)
    #   [x29, 368] = n_nodis
    #   [x29, 376] = dis_tbl   (at cnt_lut + 1408: 11 * 24 B, entries: m2_lo, m2_hi, j)
    #   [x29, 384] = n_dis
    #   [x29, 336] = nodis_any_lo, [x29, 344] = nodis_any_hi
    #   [x29, 392] = dis_any_lo,   [x29, 400] = dis_any_hi
    a.ldr_x(10, 29, 288)
    a.add_imm(11, 10, 896);  a.str_x(11, 29, 360)   # nodis_tbl
    a.add_imm(12, 10, 1408); a.str_x(12, 29, 376)   # dis_tbl
    a.ldr_x(1, 29, 232)      # imasks_ptr
    a.ldr_x(13, 29, 240)     # iflags_ptr
    a.movz(2, 0); a.movz(3, 0)  # nodis_any_lo, nodis_any_hi
    a.movz(14, 0); a.movz(15, 0)  # dis_any_lo, dis_any_hi
    a.movz(19, 0); a.movz(20, 0)  # n_nodis, n_dis
    a.movz(4, 0)             # j = 0..10
    a.label("m2_ia_l")
    a.cmp_imm(4, 11)
    a.b_cond("ge", "m2_ia_done")
    a.ldp_x(5, 6, 1, 0)      # m1_lo, m1_hi
    a.ldp_x(7, 8, 1, 16)     # m2_lo, m2_hi
    a.add_imm(1, 1, 32)
    a.ldr_w_reg(9, 13, 4)    # iflag[j]
    a.cbnz(9, "m2_ia_is_dis")
    a.stp_x(5, 6, 11, 0)
    a.stp_x(7, 8, 11, 16)
    a.str_x(4, 11, 32)
    a.add_imm(11, 11, 40)
    a.add_imm(19, 19, 1)
    a.orr(2, 2, 7); a.orr(3, 3, 8)
    a.b("m2_ia_next")
    a.label("m2_ia_is_dis")
    a.stp_x(7, 8, 12, 0)
    a.str_x(4, 12, 16)
    a.add_imm(12, 12, 24)
    a.add_imm(20, 20, 1)
    a.orr(14, 14, 7); a.orr(15, 15, 8)
    a.label("m2_ia_next")
    a.add_imm(4, 4, 1)
    a.b("m2_ia_l")
    a.label("m2_ia_done")
    a.str_x(2, 29, 336);  a.str_x(3, 29, 344)
    a.str_x(19, 29, 368); a.str_x(20, 29, 384)
    a.str_x(14, 29, 392); a.str_x(15, 29, 400)

    # 3. Build flag_lut[7][16], cnt_lut[7][16], and byte_lut[7][15][256]
    a.ldr_x(19, 29, 216)  # coefs_ptr
    a.ldr_x(20, 29, 272)  # byte_lut
    a.ldr_x(21, 29, 280)  # flag_lut
    a.ldr_x(22, 29, 288)  # cnt_lut
    a.movz(23, 0)         # s = 0..6
    a.label("m2_lut_s")
    a.cmp_imm(23, 7)
    a.b_cond("ge", "m2_lut_done")

    # c_s = coefs + s * 164 * 8 (1312 B)
    a.movz(0, 1312)
    a.mul(0, 23, 0)
    a.add_reg(24, 19, 0)  # x24 = c_s

    # flag_lut[s][0..15] from c_s[24..27]
    a.lsl_imm(1, 23, 7)   # s * 16 * 8 = s * 128
    a.add_reg(2, 21, 1)   # fl_s
    a.ldr_d(0, 24, 24 * 8)
    a.ldr_d(1, 24, 25 * 8)
    a.ldr_d(2, 24, 26 * 8)
    a.ldr_d(3, 24, 27 * 8)
    a.movz(3, 0)
    a.label("m2_fl_l")
    a.cmp_imm(3, 16)
    a.b_cond("ge", "m2_fl_d")
    a.fmov_d_x(4, XZR)
    a.ubfx(4, 3, 0, 1); a.cbz(4, "m2_fl_b1"); a.fadd_d(4, 4, 0)
    a.label("m2_fl_b1")
    a.ubfx(4, 3, 1, 1); a.cbz(4, "m2_fl_b2"); a.fadd_d(4, 4, 1)
    a.label("m2_fl_b2")
    a.ubfx(4, 3, 2, 1); a.cbz(4, "m2_fl_b3"); a.fadd_d(4, 4, 2)
    a.label("m2_fl_b3")
    a.ubfx(4, 3, 3, 1); a.cbz(4, "m2_fl_b4"); a.fadd_d(4, 4, 3)
    a.label("m2_fl_b4")
    a.str_d_reg(4, 2, 3)
    a.add_imm(3, 3, 1)
    a.b("m2_fl_l")
    a.label("m2_fl_d")

    # cnt_lut[s][0..10]: 0.0, then c_s[143..152]
    a.add_reg(2, 22, 1)   # cl_s
    a.fmov_d_x(0, XZR)
    a.str_d(0, 2, 0)
    a.movz(3, 1)
    a.label("m2_cl_l")
    a.cmp_imm(3, 11)
    a.b_cond("ge", "m2_cl_d")
    a.add_imm(4, 3, 142)
    a.ldr_d_reg(0, 24, 4)
    a.str_d_reg(0, 2, 3)
    a.add_imm(3, 3, 1)
    a.b("m2_cl_l")
    a.label("m2_cl_d")

    # byte_lut[s][0..14][0..255] from c_s[28..142]
    a.add_imm(25, 24, 28 * 8)  # hc = c_s + 28
    a.movz(5, 30720)           # 15 * 256 * 8 = 30720
    a.mul(5, 23, 5)
    a.add_reg(26, 20, 5)       # lut_s
    a.movz(6, 0)               # j = 0..14
    a.label("m2_bl_j")
    a.cmp_imm(6, 15)
    a.b_cond("ge", "m2_bl_jd")
    a.lsl_imm(7, 6, 11)        # j * 256 * 8 = j * 2048
    a.add_reg(8, 26, 7)        # tbl = lut_s + j*2048
    a.fmov_d_x(0, XZR)
    a.str_d(0, 8, 0)           # tbl[0] = 0.0
    a.movz(9, 0)               # bit = 0..7
    a.label("m2_bl_bit")
    a.cmp_imm(9, 8)
    a.b_cond("ge", "m2_bl_bitd")
    a.lsl_imm(10, 6, 3)
    a.add_reg(10, 10, 9)       # hidx = j*8 + bit
    a.fmov_d_x(1, XZR)
    a.cmp_imm(10, 115)
    a.b_cond("hs", "m2_bl_cv0")
    a.ldr_d_reg(1, 25, 10)     # cv = hc[hidx]
    a.label("m2_bl_cv0")
    a.movz(11, 1)
    a.lslv(11, 11, 9)          # step = 1 << bit
    a.movz(12, 0)              # p_idx = 0..step-1
    a.label("m2_bl_p")
    a.cmp_reg(12, 11)
    a.b_cond("ge", "m2_bl_pd")
    a.ldr_d_reg(2, 8, 12)
    a.fadd_d(2, 2, 1)
    a.add_reg(13, 12, 11)
    a.str_d_reg(2, 8, 13)
    a.add_imm(12, 12, 1)
    a.b("m2_bl_p")
    a.label("m2_bl_pd")
    a.add_imm(9, 9, 1)
    a.b("m2_bl_bit")
    a.label("m2_bl_bitd")
    a.add_imm(6, 6, 1)
    a.b("m2_bl_j")
    a.label("m2_bl_jd")

    a.add_imm(23, 23, 1)
    a.b("m2_lut_s")
    a.label("m2_lut_done")

    # =========================================================================
    # HOT LOOP: 2-PROFILE INTERLEAVED NEON .2d SCORING + SINGLE-CYCLE BITOPS!
    # Pinned permanent registers across ALL 1,000,000 profiles:
    #   x19 = prof_ptr (steps +48 B per pair)
    #   x20 = scores_ptr (steps +16 B per pair)
    #   x21 = pairs_rem (n_profiles >> 1)
    #   x22 = sup_ptr
    #   x23 = byte_lut
    #   x24 = parent_lo
    #   x25 = parent_hi
    #   x26 = iany_lo
    #   x27 = iany_hi
    #   x28 = coefs_ptr
    #   d31 = 0.0 (permanent FP64 zero for branchless FCSEL!)
    #   [x29, 304] = total_sup, [x29, 312] = total_act
    # =========================================================================
    a.str_x(XZR, 29, 304)
    a.str_x(XZR, 29, 312)

    a.ldr_x(19, 29, 248)  # prof_ptr
    a.ldr_x(20, 29, 352)  # scores_ptr
    a.ldr_x(21, 29, 208)
    a.lsr_imm(21, 21, 1)  # pairs = n_profiles // 2
    a.ldr_x(22, 29, 224)  # sup_ptr
    a.ldr_x(23, 29, 272)  # byte_lut
    a.ldr_x(24, 29, 320)  # parent_lo
    a.ldr_x(25, 29, 328)  # parent_hi
    a.ldr_x(26, 29, 336)  # iany_lo
    a.ldr_x(27, 29, 344)  # iany_hi
    a.ldr_x(28, 29, 216)  # coefs_ptr
    a.fmov_d_x(31, XZR)   # d31 = 0.0

    # Small stack scratch for pair loop (32 B, zero dead spills):
    #   [sp, 0]  = meta_a  [sp, 8]  = c_a
    #   [sp, 16] = meta_b  [sp, 24] = c_b
    # v30.2d accumulates { total_act, total_sup } in-register with zero per-pair RAM traffic!
    a.zero_q(30)
    a.sub_imm(SP, SP, 32)

    a.cbz(21, "m2_pair_done")
    a.label("m2_pair_loop")

    # --- Load Profile A & Profile B ---
    a.ldp_x(0, 1, 19, 0)     # rlo_a, rhi_a
    a.ldr_x(2, 19, 16)       # meta_a
    a.ldp_x(3, 4, 19, 24)    # rlo_b, rhi_b
    a.ldr_x(5, 19, 40)       # meta_b
    a.add_imm(19, 19, 48)

    # Raw 128-bit NEON popcounts (interleaved A and B, before CC223 recode!)
    a.ins_d_x(8, 0, 0); a.ins_d_x(8, 1, 1)
    a.ins_d_x(9, 0, 3); a.ins_d_x(9, 1, 4)
    a.cnt_16b(8, 8);    a.cnt_16b(9, 9)
    a.addv_16b(8, 8);   a.addv_16b(9, 9)
    a.umov_w_b0(14, 8)  # raw_cnt_a
    a.umov_w_b0(15, 9)  # raw_cnt_b
    a.add_reg(14, 14, 15)  # x14 = raw_cnt_a + raw_cnt_b

    # Official CMS-HCC V28 v3 CC223 conditional clearing rule (transform.py:103-114):
    # Clear CC223 (rhi bit 7, 0x80) unless any of {CC221,222,224,225,226} (mask 0x760) is set.
    a.movz(10, 0x760)
    a.movz(11, 0x80)
    a.tst_reg(1, 10)
    a.bic_reg(12, 1, 11)
    a.csel(1, 12, 1, "eq")
    a.tst_reg(4, 10)
    a.bic_reg(12, 4, 11)
    a.csel(4, 12, 4, "eq")

    # --- 128-bit Hierarchy Suppression for Profile A (init -> final using BIC!) ---
    a.mov(6, 0)           # hlo_a = rlo_a
    a.mov(7, 1)           # hhi_a = rhi_a
    a.and_reg(8, 0, 24)   # alo = rlo_a & parent_lo
    a.cbz(8, "m2_ha_lo_d")
    a.label("m2_ha_lo")
    a.rbit(9, 8)
    a.clz(9, 9)
    a.sub_imm(10, 8, 1)
    a.and_reg(8, 8, 10)
    a.add_reg(10, 22, 9, lsl=4)
    a.ldp_x(11, 12, 10, 0)
    a.bic_reg(6, 6, 11)
    a.bic_reg(7, 7, 12)
    a.cbnz(8, "m2_ha_lo")
    a.label("m2_ha_lo_d")

    a.and_reg(8, 1, 25)   # ahi = rhi_a & parent_hi
    a.cbz(8, "m2_ha_hi_d")
    a.label("m2_ha_hi")
    a.rbit(9, 8)
    a.clz(9, 9)
    a.sub_imm(10, 8, 1)
    a.and_reg(8, 8, 10)
    a.add_imm(9, 9, 64)
    a.add_reg(10, 22, 9, lsl=4)
    a.ldp_x(11, 12, 10, 0)
    a.bic_reg(6, 6, 11)
    a.bic_reg(7, 7, 12)
    a.cbnz(8, "m2_ha_hi")
    a.label("m2_ha_hi_d")

    # --- 128-bit Hierarchy Suppression for Profile B ---
    a.mov(0, 3)           # hlo_b = rlo_b
    a.mov(1, 4)           # hhi_b = rhi_b
    a.and_reg(8, 3, 24)
    a.cbz(8, "m2_hb_lo_d")
    a.label("m2_hb_lo")
    a.rbit(9, 8)
    a.clz(9, 9)
    a.sub_imm(10, 8, 1)
    a.and_reg(8, 8, 10)
    a.add_reg(10, 22, 9, lsl=4)
    a.ldp_x(11, 12, 10, 0)
    a.bic_reg(0, 0, 11)
    a.bic_reg(1, 1, 12)
    a.cbnz(8, "m2_hb_lo")
    a.label("m2_hb_lo_d")

    a.and_reg(8, 4, 25)
    a.cbz(8, "m2_hb_hi_d")
    a.label("m2_hb_hi")
    a.rbit(9, 8)
    a.clz(9, 9)
    a.sub_imm(10, 8, 1)
    a.and_reg(8, 8, 10)
    a.add_imm(9, 9, 64)
    a.add_reg(10, 22, 9, lsl=4)
    a.ldp_x(11, 12, 10, 0)
    a.bic_reg(0, 0, 11)
    a.bic_reg(1, 1, 12)
    a.cbnz(8, "m2_hb_hi")
    a.label("m2_hb_hi_d")

    # Active 128-bit NEON popcounts (A and B interleaved!)
    a.ins_d_x(8, 0, 6); a.ins_d_x(8, 1, 7)
    a.ins_d_x(9, 0, 0); a.ins_d_x(9, 1, 1)
    a.cnt_16b(8, 8);    a.cnt_16b(9, 9)
    a.addv_16b(8, 8);   a.addv_16b(9, 9)
    a.umov_w_b0(3, 8)   # act_cnt_a
    a.umov_w_b0(4, 9)   # act_cnt_b

    # Accumulate {act_sum, sup_sum} into v30.2d in-register (zero RAM load/store!)
    a.add_reg(8, 3, 4)       # act_sum
    a.sub_reg(9, 14, 8)      # sup_sum = raw_sum - act_sum
    a.ins_d_x(28, 0, 8)
    a.ins_d_x(28, 1, 9)
    a.add_2d(30, 30, 28)

    # Decode seg_a (x8), seg_b (x9) and compute c_a (x10), c_b (x11)
    a.ubfx(8, 2, 0, 3)       # seg_a
    a.ubfx(9, 5, 0, 3)       # seg_b
    a.movz(14, 1312)         # 164 * 8
    a.madd(10, 8, 14, 28)    # c_a
    a.madd(11, 9, 14, 28)    # c_b
    a.stp_x(2, 10, SP, 0)    # [sp,0]=meta_a, [sp,8]=c_a
    a.stp_x(5, 11, SP, 16)   # [sp,16]=meta_b, [sp,24]=c_b

    # Base terms packed into NEON .2d accumulators v0, v1, v2, v3 (8 FP64 lanes!)
    a.ubfx(14, 2, 3, 5)      # age_sex_a
    a.ubfx(15, 5, 3, 5)      # age_sex_b
    a.ldr_d_reg(0, 10, 14)
    a.ldr_d_reg(4, 11, 15)
    a.ins_d1_d0(0, 4)        # v0.2d = { age_a, age_b }

    a.ldr_x(14, 29, 280)     # flag_lut
    a.ubfx(15, 2, 8, 4)      # f_a
    a.add_reg(15, 15, 8, lsl=4)  # seg_a*16 + f_a
    a.ldr_d_reg(1, 14, 15)
    a.ubfx(15, 5, 8, 4)      # f_b
    a.add_reg(15, 15, 9, lsl=4)
    a.ldr_d_reg(4, 14, 15)
    a.ins_d1_d0(1, 4)        # v1.2d = { flag_a, flag_b }

    a.ldr_x(14, 29, 288)     # cnt_lut
    a.movz(15, 10)
    a.cmp_reg(3, 15); a.csel(3, 3, 15, "lo")  # min(act_a, 10)
    a.cmp_reg(4, 15); a.csel(4, 4, 15, "lo")  # min(act_b, 10)
    a.add_reg(3, 3, 8, lsl=4)
    a.add_reg(4, 4, 9, lsl=4)
    a.ldr_d_reg(2, 14, 3)
    a.ldr_d_reg(5, 14, 4)
    a.ins_d1_d0(2, 5)        # v2.2d = { cnt_a, cnt_b }
    a.zero_q(3)              # v3.2d = { 0.0, 0.0 }

    # Compute lut_a (x12) and lut_b (x13) = byte_lut + seg * 30720
    a.movz(14, 30720)
    a.madd(12, 8, 14, 23)    # lut_a
    a.madd(13, 9, 14, 23)    # lut_b

    # 15 unrolled byte-LUT lookups into 4 independent NEON .2d accumulators (v0..v3)
    # Rotating temp register pairs (v4,v5), (v6,v7), (v8,v9) to eliminate WAR hazards!
    for j in range(15):
        if j < 8:
            src_a, src_b, shift = 6, 0, j * 8
        else:
            src_a, src_b, shift = 7, 1, (j - 8) * 8
        t0 = 4 + (j % 3) * 2
        t1 = t0 + 1
        a.ubfx(14, src_a, shift, 8)
        a.ubfx(15, src_b, shift, 8)
        a.ldr_d_reg(t0, 12, 14)
        a.ldr_d_reg(t1, 13, 15)
        if j < 14:
            a.add_imm(12, 12, 2048)
            a.add_imm(13, 13, 2048)
        a.ins_d1_d0(t0, t1)
        a.fadd_2d(j & 3, j & 3, t0)

    # Reduce 4 NEON .2d accumulators -> v0.2d = { sc_a, sc_b }
    a.fadd_2d(0, 0, 1)
    a.fadd_2d(2, 2, 3)
    a.fadd_2d(0, 0, 2)
    # Extract sc_b into d1 (d0 already has sc_a!)
    a.dup_d1_to_d0(1, 0)

    # --- Fast-skip + Split Branchless Interactions for Profile A (into d0) ---
    # 1. Disease-disease (nodis) interactions (only 6 in V28!)
    a.and_reg(14, 6, 26)
    a.and_reg(15, 7, 27)
    a.orr(14, 14, 15)
    a.cbz(14, "m2_ia_nodis_done")
    a.ldr_x(10, SP, 8)       # c_a
    a.add_imm(10, 10, 153 * 8)
    a.ldr_x(11, 29, 360)     # nodis_tbl
    a.ldr_x(12, 29, 368)     # n_nodis
    a.cbz(12, "m2_ia_nodis_done")
    a.fmov_d_x(16, XZR)
    a.label("m2_ia_loop")
    a.ldp_x(2, 3, 11, 0)     # m1_lo, m1_hi
    a.ldp_x(4, 5, 11, 16)    # m2_lo, m2_hi
    a.ldr_x(14, 11, 32)      # j
    a.add_imm(11, 11, 40)
    a.and_reg(4, 6, 4); a.and_reg(5, 7, 5); a.orr(4, 4, 5)
    a.and_reg(2, 6, 2); a.and_reg(3, 7, 3); a.orr(2, 2, 3)
    a.cmp_imm(4, 0); a.cset(4, "ne")
    a.cmp_imm(2, 0); a.cset(2, "ne")
    a.tst_reg(4, 2)
    a.ldr_d_reg(4, 10, 14)
    a.fcsel_d(4, 4, 31, "ne")
    a.fadd_d(16, 16, 4)
    a.subs_imm(12, 12, 1)
    a.b_cond("ne", "m2_ia_loop")
    a.fadd_d(0, 0, 16)
    a.label("m2_ia_nodis_done")

    # 2. Disabled interactions for Profile A
    a.ldr_x(13, SP, 0)       # meta_a
    a.ubfx(13, 13, 12, 1)    # disabl_a
    a.cbz(13, "m2_inter_a_done")
    a.ldr_x(14, 29, 392); a.and_reg(14, 6, 14)
    a.ldr_x(15, 29, 400); a.and_reg(15, 7, 15)
    a.orr(14, 14, 15)
    a.cbz(14, "m2_inter_a_done")
    a.ldr_x(10, SP, 8)
    a.add_imm(10, 10, 153 * 8)
    a.ldr_x(11, 29, 376)     # dis_tbl
    a.ldr_x(12, 29, 384)     # n_dis
    a.cbz(12, "m2_inter_a_done")
    a.fmov_d_x(16, XZR)
    a.label("m2_ia_dis_loop")
    a.ldp_x(4, 5, 11, 0)     # m2_lo, m2_hi
    a.ldr_x(14, 11, 16)      # j
    a.add_imm(11, 11, 24)
    a.and_reg(4, 6, 4); a.and_reg(5, 7, 5); a.orr(4, 4, 5)
    a.cmp_imm(4, 0)
    a.ldr_d_reg(4, 10, 14)
    a.fcsel_d(4, 4, 31, "ne")
    a.fadd_d(16, 16, 4)
    a.subs_imm(12, 12, 1)
    a.b_cond("ne", "m2_ia_dis_loop")
    a.fadd_d(0, 0, 16)
    a.label("m2_inter_a_done")

    # --- Fast-skip + Split Branchless Interactions for Profile B (into d1) ---
    a.and_reg(14, 0, 26)
    a.and_reg(15, 1, 27)
    a.orr(14, 14, 15)
    a.cbz(14, "m2_ib_nodis_done")
    a.ldr_x(10, SP, 24)      # c_b
    a.add_imm(10, 10, 153 * 8)
    a.ldr_x(11, 29, 360)     # nodis_tbl
    a.ldr_x(12, 29, 368)     # n_nodis
    a.cbz(12, "m2_ib_nodis_done")
    a.fmov_d_x(16, XZR)
    a.label("m2_ib_loop")
    a.ldp_x(2, 3, 11, 0)
    a.ldp_x(4, 5, 11, 16)
    a.ldr_x(14, 11, 32)
    a.add_imm(11, 11, 40)
    a.and_reg(4, 0, 4); a.and_reg(5, 1, 5); a.orr(4, 4, 5)
    a.and_reg(2, 0, 2); a.and_reg(3, 1, 3); a.orr(2, 2, 3)
    a.cmp_imm(4, 0); a.cset(4, "ne")
    a.cmp_imm(2, 0); a.cset(2, "ne")
    a.tst_reg(4, 2)
    a.ldr_d_reg(4, 10, 14)
    a.fcsel_d(4, 4, 31, "ne")
    a.fadd_d(16, 16, 4)
    a.subs_imm(12, 12, 1)
    a.b_cond("ne", "m2_ib_loop")
    a.fadd_d(1, 1, 16)
    a.label("m2_ib_nodis_done")

    a.ldr_x(13, SP, 16)      # meta_b
    a.ubfx(13, 13, 12, 1)    # disabl_b
    a.cbz(13, "m2_inter_b_done")
    a.ldr_x(14, 29, 392); a.and_reg(14, 0, 14)
    a.ldr_x(15, 29, 400); a.and_reg(15, 1, 15)
    a.orr(14, 14, 15)
    a.cbz(14, "m2_inter_b_done")
    a.ldr_x(10, SP, 24)
    a.add_imm(10, 10, 153 * 8)
    a.ldr_x(11, 29, 376)
    a.ldr_x(12, 29, 384)
    a.cbz(12, "m2_inter_b_done")
    a.fmov_d_x(16, XZR)
    a.label("m2_ib_dis_loop")
    a.ldp_x(4, 5, 11, 0)
    a.ldr_x(14, 11, 16)
    a.add_imm(11, 11, 24)
    a.and_reg(4, 0, 4); a.and_reg(5, 1, 5); a.orr(4, 4, 5)
    a.cmp_imm(4, 0)
    a.ldr_d_reg(4, 10, 14)
    a.fcsel_d(4, 4, 31, "ne")
    a.fadd_d(16, 16, 4)
    a.subs_imm(12, 12, 1)
    a.b_cond("ne", "m2_ib_dis_loop")
    a.fadd_d(1, 1, 16)
    a.label("m2_inter_b_done")

    # Store both scores (sc_a, sc_b) via 128-bit STR Q post-index!
    a.ins_d1_d0(0, 1)
    a.str_q_post(0, 20, 16)

    # Accumulate segment stats (seg_counts, seg_sums, seg_sq_sums) for A and B
    a.ldr_x(10, 29, 256)
    a.add_imm(11, 10, 64)    # seg_counts
    a.add_imm(12, 10, 120)   # seg_sums
    a.add_imm(13, 10, 176)   # seg_sq_sums

    # Profile A (seg_a in x8, sc_a in d0)
    a.ldr_x_reg(14, 11, 8); a.add_imm(14, 14, 1); a.str_x_reg(14, 11, 8)
    a.ldr_d_reg(4, 12, 8);  a.fadd_d(4, 4, 0);    a.str_d_reg(4, 12, 8)
    a.ldr_d_reg(5, 13, 8);  a.fmadd_d(5, 0, 0, 5); a.str_d_reg(5, 13, 8)

    # Profile B (seg_b in x9, sc_b in d1)
    a.ldr_x_reg(14, 11, 9); a.add_imm(14, 14, 1); a.str_x_reg(14, 11, 9)
    a.ldr_d_reg(4, 12, 9);  a.fadd_d(4, 4, 1);    a.str_d_reg(4, 12, 9)
    a.ldr_d_reg(5, 13, 9);  a.fmadd_d(5, 1, 1, 5); a.str_d_reg(5, 13, 9)

    a.subs_imm(21, 21, 1)
    a.b_cond("ne", "m2_pair_loop")
    a.label("m2_pair_done")
    a.add_imm(SP, SP, 32)
    # Flush in-register v30.2d = { total_act, total_sup } once
    a.fmov_x_d(10, 30)
    a.dup_d1_to_d0(29, 30)
    a.fmov_x_d(11, 29)
    a.str_x(10, 29, 312)
    a.str_x(11, 29, 304)

    # --- Odd tail profile if n_profiles & 1 ---
    a.ldr_x(0, 29, 208)
    a.ubfx(0, 0, 0, 1)
    a.cbz(0, "m2_tail_done")

    a.ldp_x(0, 1, 19, 0)     # rlo, rhi
    a.ldr_x(2, 19, 16)       # meta
    a.ins_d_x(8, 0, 0); a.ins_d_x(8, 1, 1)
    a.cnt_16b(8, 8); a.addv_16b(8, 8); a.umov_w_b0(14, 8)

    # Official CMS-HCC V28 v3 CC223 conditional clearing rule on odd tail
    a.movz(10, 0x760)
    a.movz(11, 0x80)
    a.tst_reg(1, 10)
    a.bic_reg(12, 1, 11)
    a.csel(1, 12, 1, "eq")

    a.mov(6, 0); a.mov(7, 1)
    a.and_reg(8, 0, 24)
    a.cbz(8, "m2_ht_lo_d")
    a.label("m2_ht_lo")
    a.rbit(9, 8); a.clz(9, 9)
    a.sub_imm(10, 8, 1); a.and_reg(8, 8, 10)
    a.add_reg(10, 22, 9, lsl=4)
    a.ldp_x(11, 12, 10, 0)
    a.bic_reg(6, 6, 11); a.bic_reg(7, 7, 12)
    a.cbnz(8, "m2_ht_lo")
    a.label("m2_ht_lo_d")

    a.and_reg(8, 1, 25)
    a.cbz(8, "m2_ht_hi_d")
    a.label("m2_ht_hi")
    a.rbit(9, 8); a.clz(9, 9)
    a.sub_imm(10, 8, 1); a.and_reg(8, 8, 10)
    a.add_imm(9, 9, 64)
    a.add_reg(10, 22, 9, lsl=4)
    a.ldp_x(11, 12, 10, 0)
    a.bic_reg(6, 6, 11); a.bic_reg(7, 7, 12)
    a.cbnz(8, "m2_ht_hi")
    a.label("m2_ht_hi_d")

    a.ins_d_x(8, 0, 6); a.ins_d_x(8, 1, 7)
    a.cnt_16b(8, 8); a.addv_16b(8, 8); a.umov_w_b0(3, 8)
    a.sub_reg(9, 14, 3)
    a.ldr_x(10, 29, 312); a.add_reg(10, 10, 3); a.str_x(10, 29, 312)
    a.ldr_x(10, 29, 304); a.add_reg(10, 10, 9); a.str_x(10, 29, 304)

    a.ubfx(8, 2, 0, 3)
    a.movz(14, 1312)
    a.madd(10, 8, 14, 28)    # c_s
    a.ubfx(14, 2, 3, 5)
    a.ldr_d_reg(0, 10, 14)
    a.ldr_x(14, 29, 280)
    a.ubfx(15, 2, 8, 4)
    a.add_reg(15, 15, 8, lsl=4)
    a.ldr_d_reg(1, 14, 15)
    a.fadd_d(0, 0, 1)
    a.ldr_x(14, 29, 288)
    a.movz(15, 10)
    a.cmp_reg(3, 15); a.csel(3, 3, 15, "lo")
    a.add_reg(3, 3, 8, lsl=4)
    a.ldr_d_reg(1, 14, 3)
    a.fadd_d(0, 0, 1)

    a.movz(14, 30720)
    a.madd(12, 8, 14, 23)
    for j in range(15):
        src, shift = (6, j * 8) if j < 8 else (7, (j - 8) * 8)
        a.ubfx(14, src, shift, 8)
        a.ldr_d_reg(1, 12, 14)
        a.fadd_d(0, 0, 1)
        if j < 14:
            a.add_imm(12, 12, 2048)

    a.add_imm(10, 10, 153 * 8)
    a.ldr_x(11, 29, 232)
    a.ldr_x(12, 29, 240)
    a.ubfx(13, 2, 12, 1)
    a.movz(14, 0)
    a.label("m2_it_loop")
    a.ldp_x(2, 3, 11, 0)
    a.ldp_x(4, 5, 11, 16)
    a.add_imm(11, 11, 32)
    a.and_reg(4, 6, 4); a.and_reg(5, 7, 5); a.orr(4, 4, 5)
    a.and_reg(2, 6, 2); a.and_reg(3, 7, 3); a.orr(2, 2, 3)
    a.ldr_w_reg(5, 12, 14)
    a.cmp_imm(5, 0)
    a.csel(2, 13, 2, "ne")
    a.cmp_imm(4, 0); a.cset(4, "ne")
    a.cmp_imm(2, 0); a.cset(2, "ne")
    a.tst_reg(4, 2)
    a.ldr_d_reg(4, 10, 14)
    a.fcsel_d(4, 4, 31, "ne")
    a.fadd_d(0, 0, 4)
    a.add_imm(14, 14, 1)
    a.cmp_imm(14, 11)
    a.b_cond("lo", "m2_it_loop")

    a.str_d_post(0, 20, 8)
    a.ldr_x(10, 29, 256)
    a.add_imm(11, 10, 64)
    a.add_imm(12, 10, 120)
    a.add_imm(13, 10, 176)
    a.ldr_x_reg(14, 11, 8); a.add_imm(14, 14, 1); a.str_x_reg(14, 11, 8)
    a.ldr_d_reg(4, 12, 8);  a.fadd_d(4, 4, 0);    a.str_d_reg(4, 12, 8)
    a.ldr_d_reg(5, 13, 8);  a.fmadd_d(5, 0, 0, 5); a.str_d_reg(5, 13, 8)
    a.label("m2_tail_done")

    # --- STOP COMPUTE TIMER ---
    a.isb()
    a.mrs_cntvct(19)
    a.ldr_x(20, 29, 296)
    a.sub_reg(20, 19, 20)
    a.ldr_x(21, 29, 16)
    a.mov(0, 20)
    a.mov(1, 21)
    a.bl("fn_ticks_to_ns")
    a.mov(22, 0)
    a.ldr_x(23, 29, 24)
    a.sub_reg(23, 19, 23)

    # Output finiteness guard on seg_sums(7) + seg_sq_sums(7) + scores(n_profiles)
    a.ldr_x(0, 29, 256)
    a.add_imm(0, 0, 120)     # starts at seg_sums
    a.ldr_x(1, 29, 208)
    a.add_imm(1, 1, 14)      # 7 + 7 + n_profiles
    a.bl("fn_check_finite_f64")
    a.cbz(0, "exit_nonfinite_out")

    # Fill 64-byte V28O1\0\0\0 header
    a.ldr_x(10, 29, 256)
    a.mov_imm64(11, struct.unpack("<Q", b"V28O1\x00\x00\x00")[0])
    a.str_x(11, 10, 0)
    a.ldr_x(11, 29, 208); a.str_w(11, 10, 8)
    a.movz(11, 7);        a.str_w(11, 10, 12)
    a.str_x(21, 10, 16)
    a.str_x(20, 10, 24)
    a.str_x(22, 10, 32)
    a.str_x(23, 10, 40)
    a.ldr_x(11, 29, 304); a.str_x(11, 10, 48)
    a.ldr_x(11, 29, 312); a.str_x(11, 10, 56)

    a.ldr_x(0, 29, 8)
    a.ldr_x(1, 29, 48)
    a.ldr_x(2, 29, 56)
    a.ldr_x(3, 29, 256)
    a.ldr_x(4, 29, 264)
    a.bl("fn_write_output_safe")
    a.movz(0, EC_OK)
    a.b("fn_sys_exit")

    # =========================================================================
    # HELPER SUBROUTINES & DETERMINISTIC EXIT TRAMPOLINES
    # =========================================================================
    a.label("fn_alloc_anon")
    # x0 = size -> returns mapped zeroed pointer in x0 or exits EC_OOM
    a.mov(1, 0)
    a.movz(0, 0)          # addr = NULL
    a.movz(2, 3)          # PROT_READ | PROT_WRITE
    a.movz(3, 0x1002)     # MAP_PRIVATE | MAP_ANON
    a.movn(4, 0)          # fd = -1
    a.movz(5, 0)          # offset = 0
    a.movz(16, SYS_MMAP)
    a.svc80()
    a.b_cond("cs", "exit_oom")
    a.ret()

    a.label("fn_pretouch")
    # x0 = ptr (preserved), x1 = nbytes -> symmetrically fault in every 4096 B page before timing
    a.cbz(1, "fpt_done")
    a.movz(2, 0)
    a.label("fpt_loop")
    a.cmp_reg(2, 1)
    a.b_cond("hs", "fpt_last")
    a.add_reg(3, 0, 2)
    a.str_b(XZR, 3, 0)
    a.add_imm(2, 2, 1, shift12=12)  # +4096
    a.b("fpt_loop")
    a.label("fpt_last")
    a.sub_imm(2, 1, 1)
    a.add_reg(3, 0, 2)
    a.str_b(XZR, 3, 0)
    a.label("fpt_done")
    a.ret()

    a.label("fn_check_finite_f64")
    # x0 = double *arr, x1 = count -> returns x0 = 1 if all finite (neither NaN nor +-Inf), else 0
    a.movz(2, 0x7FF)
    a.label("fcf_loop")
    a.cbz(1, "fcf_ok")
    a.ldr_x(3, 0, 0)
    a.add_imm(0, 0, 8)
    a.ubfx(3, 3, 52, 11)
    a.cmp_reg(3, 2)
    a.b_cond("eq", "fcf_fail")
    a.sub_imm(1, 1, 1)
    a.b("fcf_loop")
    a.label("fcf_ok")
    a.movz(0, 1)
    a.ret()
    a.label("fcf_fail")
    a.movz(0, 0)
    a.ret()

    a.label("fn_ticks_to_ns")
    # x0 = ticks, x1 = freq -> x0 = (ticks/freq)*1e9 + ((ticks%freq)*1e9)/freq
    a.cbz(1, "ttn_zero")
    a.udiv(2, 0, 1)       # q = ticks / freq
    a.msub(3, 2, 1, 0)    # r = ticks - q * freq
    a.mov_imm64(4, 1_000_000_000)
    a.mul(2, 2, 4)        # q * 1e9
    a.mul(3, 3, 4)        # r * 1e9
    a.udiv(3, 3, 1)       # (r * 1e9) / freq
    a.add_reg(0, 2, 3)
    a.ret()
    a.label("ttn_zero")
    a.movz(0, 0)
    a.ret()

    a.label("fn_write_output_safe")
    # x0=out_path, x1=in_dev, x2=in_ino, x3=buf, x4=len
    # Preserves LR; exits EC_OUT_IO on any failure or inode aliasing!
    a.stp_x_pre(19, 30, SP, -192)
    a.stp_x(20, 21, SP, 16)
    a.stp_x(22, 23, SP, 32)
    a.mov(19, 1)          # in_dev
    a.mov(20, 2)          # in_ino
    a.mov(21, 3)          # buf
    a.mov(22, 4)          # len

    # open(out_path, O_WRONLY | O_CREAT = 0x201, 0644 = 0x1A4) -- NO O_TRUNC!
    a.movz(1, 0x201)
    a.movz(2, 0o644)
    a.movz(16, SYS_OPEN)
    a.svc80()
    a.b_cond("cs", "exit_out_io")
    a.mov(23, 0)          # out_fd

    # fstat64(out_fd, sp + 48)
    a.mov(0, 23)
    a.add_imm(1, SP, 48)
    a.movz(16, SYS_FSTAT64)
    a.svc80()
    a.b_cond("cs", "wos_close_fail")

    # Aliasing check: (out_dev == in_dev && out_ino == in_ino) -> fail BEFORE ftruncate!
    a.ldr_w(5, SP, 48 + 0)
    a.ldr_x(6, SP, 48 + 8)
    a.cmp_reg(5, 19)
    a.b_cond("ne", "wos_no_alias")
    a.cmp_reg(6, 20)
    a.b_cond("eq", "wos_close_fail")
    a.label("wos_no_alias")

    # ftruncate(out_fd, 0)
    a.mov(0, 23)
    a.movz(1, 0)
    a.movz(16, SYS_FTRUNCATE)
    a.svc80()
    a.b_cond("cs", "wos_close_fail")

    # Full write loop
    a.label("wos_write_loop")
    a.cbz(22, "wos_write_done")
    a.mov(0, 23)
    a.mov(1, 21)
    a.mov(2, 22)
    a.movz(16, SYS_WRITE)
    a.svc80()
    a.b_cond("cc", "wos_write_ok")
    a.cmp_imm(0, 4)       # EINTR
    a.b_cond("eq", "wos_write_loop")
    a.b("wos_close_fail")
    a.label("wos_write_ok")
    a.cbz(0, "wos_close_fail")
    a.add_reg(21, 21, 0)
    a.sub_reg(22, 22, 0)
    a.b("wos_write_loop")

    a.label("wos_write_done")
    a.mov(0, 23)
    a.movz(16, SYS_CLOSE)
    a.svc80()
    a.b_cond("cs", "exit_out_io")

    a.ldp_x(22, 23, SP, 32)
    a.ldp_x(20, 21, SP, 16)
    a.ldp_x_post(19, 30, SP, 192)
    a.ret()

    a.label("wos_close_fail")
    a.mov(0, 23)
    a.movz(16, SYS_CLOSE)
    a.svc80()
    a.b("exit_out_io")

    # Deterministic exit trampolines
    a.label("exit_usage");         a.movz(0, EC_USAGE);         a.b("fn_sys_exit")
    a.label("exit_in_io");         a.movz(0, EC_IN_IO);         a.b("fn_sys_exit")
    a.label("exit_bad_format");    a.movz(0, EC_BAD_FORMAT);    a.b("fn_sys_exit")
    a.label("exit_nonfinite_in");  a.movz(0, EC_NONFINITE_IN);  a.b("fn_sys_exit")
    a.label("exit_out_io");        a.movz(0, EC_OUT_IO);        a.b("fn_sys_exit")
    a.label("exit_nonfinite_out"); a.movz(0, EC_NONFINITE_OUT); a.b("fn_sys_exit")
    a.label("exit_oom");           a.movz(0, EC_OOM);           a.b("fn_sys_exit")

    a.label("fn_sys_exit")
    a.movz(16, SYS_EXIT)
    a.svc80()

    return a.assemble()
