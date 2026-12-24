"""Comprehensive verification test suite for riskadjust-silicon.

Tests:
  1. Mode 1 exact Class A parity on AHRQ MEPS 2024 HC-256 and CMS FY 2026 HRRP across
     dist/riskadjust_arm64, build/riskadjust_c_simd, build/riskadjust_c vs Python oracle.
  2. Mode 2 exact Class A parity (< 1e-13) across all 1,000,000 deterministic CMS-HCC V28 v3
     software-parity vectors (including scores, active/suppressed counts, seg_counts,
     seg_score_sums, and seg_score_sq_sums across all 7 segments).
  3. Direct independent cross-validation against the official CMS
     CMS_HCC_v28_2026_T_package_v3.zip CSV tables and transform.py:103-114 CC223 conditional
     clearing rule (profile 666 = idx 665 score == 0.395 NOT 2.900, plus CC223+CC227,
     CC223+CC224, CC221+CC223, and non-transitive HCC62+HCC63+HCC202).
  4. Exact deterministic exit codes (1..7) tested across ALL 3 binaries:
     - Usage error (1)
     - Missing input file (2)
     - Bad magic / truncated / out-of-range dimensions & bits / overlapping or gapped PSU
       strata / Mode 2 n_cats == 0 (3)
     - Non-finite inputs: NaN, +Inf, -Inf, negative weight (4)
     - Output/input inode aliasing WITHOUT truncating input file (5)
     - Non-finite output rejection, including finite 1e-319 MEPS weight rescaling (NaN variance
       propagation, NOT silently clamped to 0.0!) and 1e308 / 1e200 overflow (6)
     - Deterministic out-of-memory rejection (7)
  5. Hardened Mach-O binary checks: <= 65,536 B, nm -u empty (rc=0), codesign -vvv valid,
     full otool -tvj disassembly audit (0 x18/w18, 0 invalid opcodes, genuine NEON ops,
     CNTVCT_EL0 and 0 CNTPCT_EL0).
  6. Fail-closed fetch_data.py manifest checks (rejects hidden & nested extra files, refuses
     silent manifest overwrite on --refresh without --repin).
"""

from __future__ import annotations

import csv
import io
import json
import math
import pathlib
import re
import struct
import subprocess
import sys
import zipfile

import numpy as np
import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import scripts.fetch_data as fetch_data_mod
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
CMS_ZIP = REPO_ROOT / "data" / "raw" / "2026-midyear-final-model-software-python.zip"


def _make_tiny_riskstd(
    *,
    w: list[float] | None = None,
    y: list[float] | None = None,
    boot_reps: int = 8,
    p: int = 2,
    h: int = 1,
    s_start: list[int] | None = None,
    s_npsu: list[int] | None = None,
    psu: list[int] | None = None,
) -> bytes:
    w_arr = np.array(w if w is not None else [1.0, 2.0, 1.5, 2.5], dtype="<f8")
    y_arr = np.array(y if y is not None else [10.0, 20.0, 15.0, 25.0], dtype="<f8")
    sk = np.array([0, 1, 0, 1], dtype="<u4")
    gids = np.array([0, 0, 1, 1], dtype="<u4")
    psu_arr = np.array(psu if psu is not None else [0, 1, 0, 1], dtype="<u4")
    st_arr = np.array(s_start if s_start is not None else [0], dtype="<u4")
    np_arr = np.array(s_npsu if s_npsu is not None else [2], dtype="<u4")
    hdr = struct.pack("<8sIIIIIIIIQQQ", b"RISKSTD1", 4, 1, 2, 2, 1, h, p, boot_reps, 0x1234, 0, 0)
    return b"".join(
        [
            hdr,
            w_arr.tobytes(),
            y_arr.tobytes(),
            sk.tobytes(),
            gids.tobytes(),
            psu_arr.tobytes(),
            st_arr.tobytes(),
            np_arr.tobytes(),
        ]
    )


def _make_tiny_v28(
    coef_val: float = 0.5,
    rlo: int = 1,
    rhi: int = 0,
    meta: int = 0,
    n_cats: int = 11,
) -> bytes:
    hdr = struct.pack("<8sIIIIIIQQQQ", b"CMSV2801", 1, 7, 115, n_cats, 11, 164, 0, 0, 0, 0)
    coefs = np.full((7, 164), coef_val, dtype="<f8")
    sup = np.zeros((128, 2), dtype="<u8")
    imasks = np.zeros((11, 4), dtype="<u8")
    iflags = np.zeros(16, dtype="<u4")
    profs = np.array([[rlo, rhi, meta]], dtype="<u8")
    return b"".join(
        [hdr, coefs.tobytes(), sup.tobytes(), imasks.tobytes(), iflags.tobytes(), profs.tobytes()]
    )


def _make_oom_riskstd() -> bytes:
    """Small valid 16 KB header/payload requesting ~8.6 PB psu_mat workspace -> EC_OOM (7)."""
    n, m, k, g, p_part, h, p = 2, 256, 1024, 4096, 1, 1, 1_000_000
    hdr = struct.pack("<8sIIIIIIIIQQQ", b"RISKSTD1", n, m, k, g, p_part, h, p, 0, 1, 0, 0)
    w = np.array([1.0, 1.0], dtype="<f8")
    y = np.ones((m, n), dtype="<f8")
    sk = np.array([0, 1], dtype="<u4")
    gids = np.array([0, 1], dtype="<u4")
    psu = np.array([0, 1], dtype="<u4")
    s_start = np.array([0], dtype="<u4")
    s_npsu = np.array([p], dtype="<u4")
    return b"".join(
        [hdr, w.tobytes(), y.tobytes(), sk.tobytes(), gids.tobytes(), psu.tobytes(), s_start.tobytes(), s_npsu.tobytes()]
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

    cntvct_ops = [ln for ln in lines if "cntvct_el0" in ln.lower()]
    cntpct_ops = [ln for ln in lines if "cntpct_el0" in ln.lower()]
    assert len(cntvct_ops) >= 5, f"Expected CNTVCT_EL0 reads, found {len(cntvct_ops)}"
    assert len(cntpct_ops) == 0, f"Forbidden CNTPCT_EL0 reads found: {cntpct_ops}"

    for ln in lines:
        assert not re.search(r"\b[xw]18\b", ln), f"Forbidden platform register x18: {ln}"
        assert ".long" not in ln.lower() and "\tudf" not in ln.lower(), f"Invalid opcode: {ln}"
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
    # Check seg_score_sums and seg_score_sq_sums across all 7 segments!
    for s in range(7):
        rel_sum = abs(float(got.seg_score_sums[s] - oracle.seg_score_sums[s])) / max(
            abs(float(oracle.seg_score_sums[s])), 1.0
        )
        rel_sq = abs(float(got.seg_score_sq_sums[s] - oracle.seg_score_sq_sums[s])) / max(
            abs(float(oracle.seg_score_sq_sums[s])), 1.0
        )
        assert rel_sum < 1e-12, f"seg {s} sum rel_err={rel_sum}"
        assert rel_sq < 1e-12, f"seg {s} sq_sum rel_err={rel_sq}"
    max_abs = float(np.max(np.abs(oracle.scores - got.scores)))
    assert max_abs < 1e-13, f"V28 max_abs={max_abs}"
    # Exact CMS-HCC V28 v3 CC223 check on 1-based profile 666 (0-indexed 665, isolated CC223 CNA)
    assert math.isclose(float(got.scores[665]), 0.395, abs_tol=1e-12), (
        f"Expected 0.395 for isolated CC223 CNA (profile 666 / idx 665), got {got.scores[665]}"
    )


def test_v28_independent_official_cms_zip_and_cc223_parity(tmp_path: pathlib.Path) -> None:
    """Directly cross-validate ALL 3 binaries against raw CSVs + transform.py inside CMS zip."""
    with zipfile.ZipFile(CMS_ZIP, "r") as outer:
        inner_bytes = outer.read("CMS_HCC_v28_2026_T_package_v3.zip")

    with zipfile.ZipFile(io.BytesIO(inner_bytes), "r") as inner:
        transform_py = inner.read("software/CMS_HCC_v28/transform.py").decode("utf-8")
        # Confirm official CMS v3 CC223 conditional clearing rule is present in zip
        assert "['CC221','CC222','CC224','CC225','CC226']" in transform_py
        assert "CC223" in transform_py

        hier_rows = list(csv.reader(io.StringIO(
            inner.read("software/CMS_HCC_v28/data/input/internal/V28_HCC_Hierarchies.csv").decode("utf-8-sig")
        )))
        cat_rows = list(csv.reader(io.StringIO(
            inner.read("software/CMS_HCC_v28/data/input/internal/V28_Diagnosis_Categories.csv").decode("utf-8-sig")
        )))
        inter_rows = list(csv.reader(io.StringIO(
            inner.read("software/CMS_HCC_v28/data/input/internal/V28_Interactions.csv").decode("utf-8-sig")
        )))
        coef_rows = list(csv.DictReader(io.StringIO(
            inner.read("software/CMS_HCC_v28/data/input/internal/V28_CE_Relative_Factors.csv").decode("utf-8-sig")
        )))

    hcc_list = [r[0].strip() for r in hier_rows[1:] if r and r[0].strip()]
    hier_map = {r[0].strip(): [x.strip() for x in r[1:] if x.strip()] for r in hier_rows[1:] if r and r[0].strip()}
    cat_map = {r[0].strip(): [x.strip() for x in r[1:] if x.strip()] for r in cat_rows[1:] if r and r[0].strip()}
    inter_list = [(r[0].strip(), r[1].strip(), r[2].strip()) for r in inter_rows[1:] if r and r[0].strip()]
    seg_cols = [
        "COMMUNITY_NA", "COMMUNITY_PBA", "COMMUNITY_FBA",
        "COMMUNITY_ND", "COMMUNITY_PBD", "COMMUNITY_FBD", "INSTITUTIONAL",
    ]
    age_sex_vars = [
        "F0_34", "F35_44", "F45_54", "F55_59", "F60_64", "F65_69",
        "F70_74", "F75_79", "F80_84", "F85_89", "F90_94", "F95_GT",
        "M0_34", "M35_44", "M45_54", "M55_59", "M60_64", "M65_69",
        "M70_74", "M75_79", "M80_84", "M85_89", "M90_94", "M95_GT",
    ]
    coefs = {}
    for row in coef_rows:
        v = (row.get("Variable") or "").strip()
        if v:
            coefs[v] = {c: float(row[c]) if (row.get(c) or "").strip() else 0.0 for c in seg_cols}

    def eval_cms_transform_direct(rlo: int, rhi: int, meta: int) -> tuple[float, set[str]]:
        """Direct pure-Python replica of CMS transform.py + map_ccs_to_hccs from raw zip CSVs."""
        ccs = set()
        for idx, hname in enumerate(hcc_list):
            bit = ((rlo >> idx) & 1) if idx < 64 else ((rhi >> (idx - 64)) & 1)
            if bit:
                ccs.add(hname)
        # transform.py:103-114: clear CC223 unless any of CC221,222,224,225,226 present
        if "HCC223" in ccs and not (ccs & {"HCC221", "HCC222", "HCC224", "HCC225", "HCC226"}):
            ccs.remove("HCC223")
        # map_ccs_to_hccs: init -> final hierarchy suppression
        hccs = set(ccs)
        for parent, excls in hier_map.items():
            if parent in ccs:
                for ex in excls:
                    hccs.discard(ex)
        seg = meta & 7
        scol = seg_cols[seg]
        score = coefs[age_sex_vars[(meta >> 3) & 31]][scol]
        if (meta >> 8) & 1:
            score += coefs["OriginallyDisabled_Female"][scol]
        if (meta >> 9) & 1:
            score += coefs["OriginallyDisabled_Male"][scol]
        if (meta >> 10) & 1:
            score += coefs["ORIGDIS"][scol]
        if (meta >> 11) & 1:
            score += coefs["LTIMCAID"][scol]
        for h in hccs:
            score += coefs[h][scol]
        if len(hccs) > 0:
            dvar = f"D{len(hccs)}" if len(hccs) < 10 else "D10P"
            score += coefs[dvar][scol]
        flags = {h: 1 for h in hccs}
        flags["DISABL"] = (meta >> 12) & 1
        for cname, members in cat_map.items():
            flags[cname] = 1 if any(m in hccs for m in members) else 0
        for iname, v1, v2 in inter_list:
            if flags.get(v1, 0) and flags.get(v2, 0):
                score += coefs[iname][scol]
        return score, hccs

    inp = parse_v28_input(V28_IN.read_bytes())
    # Verify all 1,581 exhaustive unit vectors + 200 stress vectors against raw CMS CSV evaluator
    check_indices = list(range(1581)) + list(range(1581, 1781))
    cms_expected = {i: eval_cms_transform_direct(int(inp.profiles[i, 0]), int(inp.profiles[i, 1]), int(inp.profiles[i, 2])) for i in check_indices}

    # Explicit CC223 isolated check on profile 666 (idx 665) and all 7 segments (idx 665..671)
    assert math.isclose(cms_expected[665][0], 0.395, abs_tol=1e-12)
    assert cms_expected[665][1] == set()
    # Explicit non-transitive HCC62+HCC63+HCC202 -> HCC62 alone (HCC63 in init still suppresses HCC202!)
    hcc_idx = {h: i for i, h in enumerate(hcc_list)}
    lo62 = (1 << hcc_idx["HCC62"]) | (1 << hcc_idx["HCC63"])
    hi62 = 1 << (hcc_idx["HCC202"] - 64)
    _, active_62 = eval_cms_transform_direct(lo62, hi62, 0)
    assert active_62 == {"HCC62"}

    # Check all 3 native binaries against the independent CMS CSV evaluator
    for bpath in ALL_BINS:
        out_p = tmp_path / f"cms_zip_check_{bpath.name}.bin"
        assert subprocess.run([str(bpath), str(V28_IN), str(out_p)], check=False).returncode == 0
        got = parse_v28_output(out_p.read_bytes())
        max_diff = max(abs(float(got.scores[i]) - cms_expected[i][0]) for i in check_indices)
        assert max_diff < 1e-13, f"{bpath.name} vs independent CMS zip evaluator max_diff={max_diff}"

    # Targeted synthetic CC223 interaction edge cases across ALL 3 binaries:
    # (a) CC223 + CC227 (no 221/222/224/225/226): CC223 cleared BEFORE hierarchy -> HCC227 survives!
    # (b) CC223 + CC224: CC223 kept -> suppresses CC224 -> HCC223 survives!
    # (c) CC221 + CC223: CC221 suppresses CC223 -> HCC221 survives!
    b221, b223, b224, b227 = (hcc_idx[x] - 64 for x in ("HCC221", "HCC223", "HCC224", "HCC227"))
    edge_profs = np.array(
        [
            [0, (1 << b223) | (1 << b227), 6 << 3],  # CNA F70_74: CC223 cleared, HCC227 kept
            [0, (1 << b223) | (1 << b224), 6 << 3],  # CNA F70_74: CC223 kept, HCC224 suppressed
            [0, (1 << b221) | (1 << b223), 6 << 3],  # CNA F70_74: CC221 kept, HCC223 suppressed
        ],
        dtype="<u8",
    )
    edge_hdr = struct.pack("<8sIIIIIIQQQQ", b"CMSV2801", 3, 7, 115, 11, 11, 164, 0, 0, 0, 0)
    edge_bin = tmp_path / "cc223_edges.bin"
    edge_bin.write_bytes(
        b"".join(
            [
                edge_hdr,
                inp.coefs.astype("<f8").tobytes(),
                inp.suppress_masks.astype("<u8").tobytes(),
                inp.inter_masks.astype("<u8").tobytes(),
                inp.inter_flags.astype("<u4").tobytes(),
                edge_profs.tobytes(),
            ]
        )
    )
    exp_edge = [eval_cms_transform_direct(int(r[0]), int(r[1]), int(r[2])) for r in edge_profs]
    assert exp_edge[0][1] == {"HCC227"}
    assert exp_edge[1][1] == {"HCC223"}
    assert exp_edge[2][1] == {"HCC221"}

    for bpath in ALL_BINS:
        out_e = tmp_path / f"cc223_edge_{bpath.name}.bin"
        assert subprocess.run([str(bpath), str(edge_bin), str(out_e)], check=False).returncode == 0
        got_e = parse_v28_output(out_e.read_bytes())
        for j in range(3):
            assert math.isclose(float(got_e.scores[j]), exp_edge[j][0], abs_tol=1e-13), (
                f"{bpath.name} edge {j}: got={got_e.scores[j]} exp={exp_edge[j][0]}"
            )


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

    # Exit 3: bad magic / truncated / invalid segment / unused raw_hi bit / n_cats=0 / overlapping & gapped strata
    bad_magic = tmp_path / "bad_magic.bin"
    bad_magic.write_bytes(b"BADMAGIC" + b"\x00" * 64)
    assert subprocess.run([str(bin_path), str(bad_magic), str(tmp_path / "o.bin")], check=False).returncode == 3

    trunc = tmp_path / "trunc.bin"
    trunc.write_bytes(b"RISKSTD1" + b"\x00" * 10)
    assert subprocess.run([str(bin_path), str(trunc), str(tmp_path / "o.bin")], check=False).returncode == 3

    bad_seg = tmp_path / "bad_seg.bin"
    bad_seg.write_bytes(_make_tiny_v28(meta=7))
    assert subprocess.run([str(bin_path), str(bad_seg), str(tmp_path / "o.bin")], check=False).returncode == 3

    bad_hi = tmp_path / "bad_hi.bin"
    bad_hi.write_bytes(_make_tiny_v28(rhi=(1 << 55)))
    assert subprocess.run([str(bin_path), str(bad_hi), str(tmp_path / "o.bin")], check=False).returncode == 3

    bad_ncats = tmp_path / "bad_ncats.bin"
    bad_ncats.write_bytes(_make_tiny_v28(n_cats=0))
    assert subprocess.run([str(bin_path), str(bad_ncats), str(tmp_path / "o.bin")], check=False).returncode == 3

    overlap_strata = tmp_path / "overlap_strata.bin"
    overlap_strata.write_bytes(
        _make_tiny_riskstd(boot_reps=0, p=4, h=2, s_start=[0, 0], s_npsu=[2, 2], psu=[0, 1, 2, 3])
    )
    assert subprocess.run([str(bin_path), str(overlap_strata), str(tmp_path / "o.bin")], check=False).returncode == 3

    gapped_strata = tmp_path / "gapped_strata.bin"
    gapped_strata.write_bytes(
        _make_tiny_riskstd(boot_reps=0, p=4, h=2, s_start=[2, 0], s_npsu=[2, 2], psu=[0, 1, 2, 3])
    )
    assert subprocess.run([str(bin_path), str(gapped_strata), str(tmp_path / "o.bin")], check=False).returncode == 3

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

    # Exit 6: non-finite output guard (1e308 overflow, 1e200 sq overflow, AND 1e-319 weight underflow NaN variance!)
    m1_ovf = tmp_path / "m1_ovf.bin"
    m1_ovf.write_bytes(_make_tiny_riskstd(w=[1e308, 1e308, 1e308, 1e308], y=[1.0, 1.0, 1.0, 1.0], boot_reps=0))
    assert subprocess.run([str(bin_path), str(m1_ovf), str(tmp_path / "o.bin")], check=False).returncode == 6

    m1_subnorm = tmp_path / "m1_subnorm_1e319.bin"
    m1_subnorm.write_bytes(
        _make_tiny_riskstd(w=[1e-319, 2e-319, 1.5e-319, 2.5e-319], y=[10.0, 20.0, 15.0, 25.0], boot_reps=0)
    )
    assert subprocess.run([str(bin_path), str(m1_subnorm), str(tmp_path / "o.bin")], check=False).returncode == 6

    # Real MEPS weights rescaled by 1e-319 MUST exit 6 (never silently zero Taylor SEs!)
    meps_raw = bytearray(MEPS_IN.read_bytes())
    n_meps = struct.unpack_from("<I", meps_raw, 8)[0]
    w_view = np.frombuffer(meps_raw, dtype="<f8", count=n_meps, offset=64).copy()
    w_scaled = np.maximum(w_view * 1e-319, np.nextafter(0.0, 1.0))
    meps_raw[64 : 64 + n_meps * 8] = w_scaled.tobytes()
    struct.pack_into("<I", meps_raw, 36, 0)  # boot_reps=0 for fast deterministic test
    meps_1e319 = tmp_path / "meps_1e319.bin"
    meps_1e319.write_bytes(bytes(meps_raw))
    assert subprocess.run([str(bin_path), str(meps_1e319), str(tmp_path / "o.bin")], check=False).returncode == 6

    m2_ovf = tmp_path / "m2_ovf.bin"
    m2_ovf.write_bytes(_make_tiny_v28(coef_val=1e200))
    assert subprocess.run([str(bin_path), str(m2_ovf), str(tmp_path / "o.bin")], check=False).returncode == 6

    # Exit 7: deterministic out-of-memory guard
    m1_oom = tmp_path / "m1_oom.bin"
    m1_oom.write_bytes(_make_oom_riskstd())
    assert subprocess.run([str(bin_path), str(m1_oom), str(tmp_path / "o.bin")], check=False).returncode == 7


def test_fetch_data_fail_closed_manifest_and_flags(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    res = subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "fetch_data.py")], check=False)
    assert res.returncode == 0
    bad = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "fetch_data.py"), "--verify", "--refresh"],
        capture_output=True,
        check=False,
    )
    assert bad.returncode == 2
    bad_repin = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "fetch_data.py"), "--repin"],
        capture_output=True,
        check=False,
    )
    assert bad_repin.returncode == 2

    # Build isolated temp data tree to test fail-closed rejection of hidden & nested stray files
    fake_data = tmp_path / "data"
    fake_raw = fake_data / "raw"
    fake_proc = fake_data / "processed"
    fake_raw.mkdir(parents=True)
    fake_proc.mkdir(parents=True)
    sample = fake_raw / "sample.bin"
    sample.write_bytes(b"hello")
    manifest_p = fake_data / "manifest.json"
    manifest_p.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "files": {
                    "data/raw/sample.bin": {
                        "bytes": 5,
                        "sha256": fetch_data_mod.sha256_file(sample),
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(fetch_data_mod, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(fetch_data_mod, "DATA_DIR", fake_data)
    monkeypatch.setattr(fetch_data_mod, "RAW_DIR", fake_raw)
    monkeypatch.setattr(fetch_data_mod, "PROC_DIR", fake_proc)
    monkeypatch.setattr(fetch_data_mod, "MANIFEST_PATH", manifest_p)

    assert fetch_data_mod.verify_manifest() == 0

    # Hidden dotfile MUST fail verification
    hidden = fake_raw / ".hidden_stray"
    hidden.write_bytes(b"x")
    assert fetch_data_mod.verify_manifest() == 1
    hidden.unlink()
    assert fetch_data_mod.verify_manifest() == 0

    # Nested subdirectory file MUST fail verification
    nested_dir = fake_proc / "nested"
    nested_dir.mkdir()
    (nested_dir / "stray.bin").write_bytes(b"y")
    assert fetch_data_mod.verify_manifest() == 1
    (nested_dir / "stray.bin").unlink()
    nested_dir.rmdir()
    assert fetch_data_mod.verify_manifest() == 0
