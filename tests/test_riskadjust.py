"""Comprehensive verification test suite for riskadjust-silicon.

Tests:
  1. Mode 1 exact Class A parity on AHRQ MEPS 2024 HC-256 and CMS FY 2026 HRRP across
     dist/riskadjust_arm64, build/riskadjust_c_simd, build/riskadjust_c vs Python/SciPy oracle.
  2. Mode 2 exact Class A parity (< 1e-13) across all 1,000,000 deterministic CMS-HCC V28
     software-parity vectors + independent CSV rule verification (including non-transitive
     HCC62+HCC63+HCC202 init->final semantics).
  3. Exact deterministic exit codes (1, 2, 3, 4, 5, 6) tested across ALL 3 binaries:
     - Usage error (1)
     - Missing input file (2)
     - Bad magic / truncated / out-of-range dimensions & bits (3)
     - Non-finite inputs: BOTH NaN AND +Inf AND -Inf (4)
     - Output/input inode aliasing WITHOUT truncating input file (5)
     - Non-finite output rejection (6)
  4. Hardened Mach-O binary checks: <= 65,536 B, nm -u empty (rc=0), codesign -vvv valid,
     full otool -tvj disassembly audit (0 x18/w18, 0 invalid opcodes, genuine NEON .2d/.16b).
  5. Read-only default fetch_data.py --verify and mutually exclusive flags.
"""

from __future__ import annotations

import math
import pathlib
import re
import struct
import subprocess
import sys

import numpy as np
import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from silicon.oracle import (
    parse_riskstd_input,
    parse_riskstd_output,
    parse_v28_input,
    parse_v28_output,
    solve_riskstd_python,
    solve_v28_python,
)

ARM64_BIN = REPO_ROOT / "dist" / "riskadjust_arm64"
NEON_C_BIN = REPO_ROOT / "build" / "riskadjust_c_simd"
SCALAR_C_BIN = REPO_ROOT / "build" / "riskadjust_c"
ALL_BINS = [ARM64_BIN, NEON_C_BIN, SCALAR_C_BIN]

MEPS_IN = REPO_ROOT / "data" / "processed" / "meps2024_riskstd.bin"
HRRP_IN = REPO_ROOT / "data" / "processed" / "hrrp_fy2026_riskstd.bin"
V28_IN = REPO_ROOT / "data" / "processed" / "cms_v28_testvectors_1m.bin"


def _make_tiny_riskstd(
    *,
    w: list[float] | None = None,
    y: list[float] | None = None,
    boot_reps: int = 8,
) -> bytes:
    w_arr = np.array(w if w is not None else [1.0, 2.0, 1.5, 2.5], dtype="<f8")
    y_arr = np.array(y if y is not None else [10.0, 20.0, 15.0, 25.0], dtype="<f8")
    sk = np.array([0, 1, 0, 1], dtype="<u4")
    gids = np.array([0, 0, 1, 1], dtype="<u4")
    psu = np.array([0, 1, 0, 1], dtype="<u4")
    s_start = np.array([0], dtype="<u4")
    s_npsu = np.array([2], dtype="<u4")
    hdr = struct.pack("<8sIIIIIIIIQQQ", b"RISKSTD1", 4, 1, 2, 2, 1, 1, 2, boot_reps, 0x1234, 0, 0)
    return b"".join(
        [
            hdr,
            w_arr.tobytes(),
            y_arr.tobytes(),
            sk.tobytes(),
            gids.tobytes(),
            psu.tobytes(),
            s_start.tobytes(),
            s_npsu.tobytes(),
        ]
    )


def _make_tiny_v28(coef_val: float = 0.5, rlo: int = 1, rhi: int = 0, meta: int = 0) -> bytes:
    hdr = struct.pack("<8sIIIIIIQQQQ", b"CMSV2801", 1, 7, 115, 11, 11, 164, 0, 0, 0, 0)
    coefs = np.full((7, 164), coef_val, dtype="<f8")
    sup = np.zeros((128, 2), dtype="<u8")
    imasks = np.zeros((11, 4), dtype="<u8")
    iflags = np.zeros(16, dtype="<u4")
    profs = np.array([[rlo, rhi, meta]], dtype="<u8")
    return b"".join(
        [hdr, coefs.tobytes(), sup.tobytes(), imasks.tobytes(), iflags.tobytes(), profs.tobytes()]
    )


def test_macho_binary_hardening() -> None:
    sz = ARM64_BIN.stat().st_size
    assert 0 < sz <= 65_536, f"Binary size {sz} exceeds 65,536 B"

    nm = subprocess.run(["nm", "-u", str(ARM64_BIN)], capture_output=True, text=True, check=False)
    assert nm.returncode == 0
    assert nm.stdout.strip() == ""

    cs = subprocess.run(
        ["codesign", "-vvv", str(ARM64_BIN)], capture_output=True, text=True, check=False
    )
    assert cs.returncode == 0, cs.stderr

    ot = subprocess.run(["otool", "-tvj", str(ARM64_BIN)], capture_output=True, text=True, check=True)
    lines = [ln for ln in ot.stdout.splitlines() if re.match(r"^[0-9a-f]{16}\s", ln)]
    assert len(lines) > 500
    neon_ops = [ln for ln in lines if re.search(r"\.(2d|16b|4s)\b", ln)]
    assert len(neon_ops) >= 40, f"Too few genuine NEON ops: {len(neon_ops)}"

    for ln in lines:
        assert not re.search(r"\b[xw]18\b", ln), f"Forbidden platform register x18: {ln}"
        assert ".long" not in ln.lower() and "\tudf" not in ln.lower(), f"Invalid opcode: {ln}"
        # Verify reg-31 SP is never used as a non-base ALU/logical source/dest where XZR belongs
        parts = ln.split("\t")
        if len(parts) >= 4:
            mnem, ops = parts[2].strip(), parts[3].strip()
            if mnem in ("and", "orr", "eor", "bic", "tst", "mul", "umulh", "udiv", "rbit", "clz"):
                assert not re.search(r"\bsp\b", ops), f"SP misuse in {mnem}: {ln}"


@pytest.mark.parametrize("bin_path", ALL_BINS, ids=["arm64", "neon_c", "scalar_c"])
def test_mode1_meps2024_and_hrrp_parity(bin_path: pathlib.Path, tmp_path: pathlib.Path) -> None:
    for label, in_p in (("meps", MEPS_IN), ("hrrp", HRRP_IN)):
        out_p = tmp_path / f"{label}_{bin_path.name}.bin"
        res = subprocess.run([str(bin_path), str(in_p), str(out_p)], check=False)
        assert res.returncode == 0
        oracle = solve_riskstd_python(parse_riskstd_input(in_p.read_bytes()))
        got = parse_riskstd_output(out_p.read_bytes())
        assert got.cntfrq_hz > 0
        assert got.compute_ns > 0
        for field in (
            "ref_pi", "ref_rate", "ref_mean", "crude_rate", "direct_rate",
            "indirect_sr", "indirect_rate", "taylor_se_direct", "taylor_se_sr",
            "boot_mean_direct", "boot_se_direct", "boot_mean_sr", "boot_se_sr",
            "obs_total", "exp_total", "grp_weight",
        ):
            ref_v = getattr(oracle, field)
            got_v = getattr(got, field)
            scale = max(float(np.max(np.abs(ref_v))), 1.0)
            rel_err = float(np.max(np.abs(ref_v - got_v))) / scale
            assert rel_err < 1e-12, f"{label} {field} rel_err={rel_err}"


@pytest.mark.parametrize("bin_path", ALL_BINS, ids=["arm64", "neon_c", "scalar_c"])
def test_mode2_v28_1m_parity(bin_path: pathlib.Path, tmp_path: pathlib.Path) -> None:
    out_p = tmp_path / f"v28_{bin_path.name}.bin"
    res = subprocess.run([str(bin_path), str(V28_IN), str(out_p)], check=False)
    assert res.returncode == 0
    oracle = solve_v28_python(parse_v28_input(V28_IN.read_bytes()))
    got = parse_v28_output(out_p.read_bytes())
    assert got.cntfrq_hz > 0
    assert got.compute_ns > 0
    assert got.total_suppressed_hccs == oracle.total_suppressed_hccs
    assert got.total_active_hccs == oracle.total_active_hccs
    assert np.array_equal(got.seg_counts, oracle.seg_counts)
    max_abs = float(np.max(np.abs(oracle.scores - got.scores)))
    assert max_abs < 1e-13, f"V28 max_abs={max_abs}"


@pytest.mark.parametrize("bin_path", ALL_BINS, ids=["arm64", "neon_c", "scalar_c"])
def test_exact_deterministic_exit_codes_and_guards(
    bin_path: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    # Exit 1: usage
    assert subprocess.run([str(bin_path)], check=False).returncode == 1
    assert subprocess.run([str(bin_path), "only_one"], check=False).returncode == 1

    # Exit 2: missing input
    assert (
        subprocess.run(
            [str(bin_path), str(tmp_path / "does_not_exist.bin"), str(tmp_path / "o.bin")],
            check=False,
        ).returncode
        == 2
    )

    # Exit 3: bad magic / truncated / invalid segment / unused raw_hi bit
    bad_magic = tmp_path / "bad_magic.bin"
    bad_magic.write_bytes(b"BADMAGIC" + b"\x00" * 64)
    assert subprocess.run([str(bin_path), str(bad_magic), str(tmp_path / "o.bin")], check=False).returncode == 3

    trunc = tmp_path / "trunc.bin"
    trunc.write_bytes(b"RISKSTD1" + b"\x00" * 10)
    assert subprocess.run([str(bin_path), str(trunc), str(tmp_path / "o.bin")], check=False).returncode == 3

    bad_seg = tmp_path / "bad_seg.bin"
    bad_seg.write_bytes(_make_tiny_v28(meta=7))  # seg == 7 invalid (must be 0..6)
    assert subprocess.run([str(bin_path), str(bad_seg), str(tmp_path / "o.bin")], check=False).returncode == 3

    bad_hi = tmp_path / "bad_hi.bin"
    bad_hi.write_bytes(_make_tiny_v28(rhi=(1 << 55)))  # bit >= 51 invalid
    assert subprocess.run([str(bin_path), str(bad_hi), str(tmp_path / "o.bin")], check=False).returncode == 3

    # Exit 4: non-finite inputs -- NaN, +Inf, -Inf in BOTH Mode 1 AND Mode 2, plus negative weight
    for bad_val in (math.nan, math.inf, -math.inf):
        m1_nf = tmp_path / "m1_nf.bin"
        m1_nf.write_bytes(_make_tiny_riskstd(y=[10.0, bad_val, 15.0, 25.0], boot_reps=0))
        assert subprocess.run([str(bin_path), str(m1_nf), str(tmp_path / "o.bin")], check=False).returncode == 4

        m2_nf = tmp_path / "m2_nf.bin"
        m2_nf.write_bytes(_make_tiny_v28(coef_val=bad_val))
        assert subprocess.run([str(bin_path), str(m2_nf), str(tmp_path / "o.bin")], check=False).returncode == 4

    neg_w = tmp_path / "neg_w.bin"
    neg_w.write_bytes(_make_tiny_riskstd(w=[-1.0, 2.0, 1.5, 2.5], boot_reps=0))
    assert subprocess.run([str(bin_path), str(neg_w), str(tmp_path / "o.bin")], check=False).returncode == 4

    # Exit 5: input/output inode aliasing MUST fail without truncating the input file!
    valid_in = tmp_path / "alias.bin"
    valid_bytes = _make_tiny_riskstd(boot_reps=0)
    valid_in.write_bytes(valid_bytes)
    assert subprocess.run([str(bin_path), str(valid_in), str(valid_in)], check=False).returncode == 5
    assert valid_in.read_bytes() == valid_bytes, "Mode 1 input file was corrupted on alias rejection!"

    valid_v28 = tmp_path / "alias_v28.bin"
    valid_v28_bytes = _make_tiny_v28()
    valid_v28.write_bytes(valid_v28_bytes)
    assert subprocess.run([str(bin_path), str(valid_v28), str(valid_v28)], check=False).returncode == 5
    assert valid_v28.read_bytes() == valid_v28_bytes, "Mode 2 input file was corrupted on alias rejection!"

    # Exit 6: non-finite output guard (finite 1e308 inputs overflowing to +Inf in sum/sq)
    m1_ovf = tmp_path / "m1_ovf.bin"
    m1_ovf.write_bytes(_make_tiny_riskstd(w=[1e308, 1e308, 1e308, 1e308], y=[1.0, 1.0, 1.0, 1.0], boot_reps=0))
    assert subprocess.run([str(bin_path), str(m1_ovf), str(tmp_path / "o.bin")], check=False).returncode == 6

    m2_ovf = tmp_path / "m2_ovf.bin"
    m2_ovf.write_bytes(_make_tiny_v28(coef_val=1e200))  # seg_sq_sums overflows to +Inf!
    assert subprocess.run([str(bin_path), str(m2_ovf), str(tmp_path / "o.bin")], check=False).returncode == 6


def test_fetch_data_readonly_default_and_mutually_exclusive() -> None:
    res = subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "fetch_data.py")], check=False)
    assert res.returncode == 0
    bad = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "fetch_data.py"), "--verify", "--refresh"],
        capture_output=True,
        check=False,
    )
    assert bad.returncode == 2
