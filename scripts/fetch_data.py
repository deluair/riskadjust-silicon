#!/usr/bin/env python3
"""Fetch, parse, pack, and verify primary-source datasets for riskadjust-silicon.

Primary Sources (ZERO mock or synthetic patient claims):
  1. AHRQ MEPS 2024 Full-Year Consolidated PUF (HC-256):
     h256dat.zip + h256stu.txt from meps.ahrq.gov
  2. CMS FY 2026 Hospital Readmissions Reduction Program (HRRP, dataset 9n3s-kdb3):
     FY_2026_Hospital_Readmissions_Reduction_Program_Hospital.csv from data.cms.gov
  3. CMS-HCC V28 2026 Midyear/Final Model Software (Python package):
     2026-midyear-final-model-software-python.zip from cms.gov
     (used strictly for official V28 coefficient/hierarchy/interaction tables and
      deterministic software-parity test vectors -- NEVER presented as real patients).

Default mode is read-only `--verify`, enforcing exact file presence and SHA-256
integrity against `data/manifest.json` without touching the network or modifying files.
Use `--refresh` (mutually exclusive with `--verify`) to download raw files (if missing
or with `--force-download`), rebuild all binary kernel inputs, and rewrite manifest.json.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import pathlib
import struct
import sys
import urllib.request
import zipfile
from collections import Counter, defaultdict
from datetime import UTC, datetime

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROC_DIR = DATA_DIR / "processed"
MANIFEST_PATH = DATA_DIR / "manifest.json"

BROWSER_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

PRIMARY_SOURCES: dict[str, dict[str, str]] = {
    "h256dat.zip": {
        "url": "https://meps.ahrq.gov/mepsweb/data_files/pufs/h256/h256dat.zip",
        "referer": "https://meps.ahrq.gov/mepsweb/data_stats/download_data_files_detail.jsp?cboPufNumber=HC-256",
        "agency": "AHRQ MEPS",
    },
    "h256stu.txt": {
        "url": "https://meps.ahrq.gov/mepsweb/data_stats/download_data/pufs/h256/h256stu.txt",
        "referer": "https://meps.ahrq.gov/mepsweb/data_stats/download_data_files_detail.jsp?cboPufNumber=HC-256",
        "agency": "AHRQ MEPS",
    },
    "FY_2026_Hospital_Readmissions_Reduction_Program_Hospital.csv": {
        "url": "https://data.cms.gov/provider-data/api/1/datastore/query/9n3s-kdb3/0/download?format=csv",
        "referer": "https://data.cms.gov/provider-data/dataset/9n3s-kdb3",
        "agency": "CMS Provider Data Catalog (9n3s-kdb3)",
    },
    "2026-midyear-final-model-software-python.zip": {
        "url": "https://www.cms.gov/files/zip/2026-midyear-final-model-software-python.zip",
        "referer": "https://www.cms.gov/medicare/payment/medicare-advantage-rates-statistics/risk-adjustment/2026-model-software/icd-10-mappings",
        "agency": "CMS Risk Adjustment",
    },
}

MEPS_BIN_PATH = PROC_DIR / "meps2024_riskstd.bin"
HRRP_BIN_PATH = PROC_DIR / "hrrp_fy2026_riskstd.bin"
V28_BIN_PATH = PROC_DIR / "cms_v28_testvectors_1m.bin"
V28_TABLES_JSON = PROC_DIR / "cms_v28_tables.json"
SUMMARY_PATH = PROC_DIR / "data_summary.json"

# Fixed-width 1-indexed column positions verified directly against AHRQ h256stu.txt
MEPS_COL_SPECS: dict[str, tuple[int, int]] = {
    "REGION31": (82, 83),
    "REGION53": (86, 87),
    "REGION24": (88, 89),
    "AGELAST": (194, 195),
    "SEX": (202, 202),
    "RTHLTH31": (438, 439),
    "RTHLTH42": (440, 441),
    "RTHLTH53": (442, 443),
    "POVCAT24": (2037, 2037),
    "INSCOV24": (2805, 2805),
    "TOTEXP24": (3195, 3201),
    "TOTSLF24": (3202, 3207),
    "OBTOTV24": (3271, 3273),
    "ERTOT24": (3783, 3784),
    "PERWT24F": (4599, 4610),
    "VARSTR": (4635, 4638),
    "VARPSU": (4639, 4639),
}

MEPS_OUTCOME_NAMES = ["TOTEXP24", "TOTSLF24", "OBTOTV24", "ERTOT24"]
MEPS_GROUP_NAMES = [
    "INS: Any Private",
    "INS: Public Only",
    "INS: Uninsured",
    "POV: Poor/Negative (<100% FPL)",
    "POV: Near Poor (100-124% FPL)",
    "POV: Low Income (125-199% FPL)",
    "POV: Middle Income (200-399% FPL)",
    "POV: High Income (>=400% FPL)",
    "REG: Northeast",
    "REG: Midwest",
    "REG: South",
    "REG: West",
]
MEPS_STRATUM_NAMES = [
    f"{age}_{sex}_{hlth}"
    for age in ("0-17", "18-34", "35-54", "55+")
    for sex in ("M", "F")
    for hlth in ("ExcVG", "GoodFairPoor")
]

# US Census Regions for CMS HRRP state mapping (50 states + DC)
STATE_TO_REGION: dict[str, int] = {
    # 0: Northeast
    "CT": 0, "ME": 0, "MA": 0, "NH": 0, "RI": 0, "VT": 0, "NJ": 0, "NY": 0, "PA": 0,
    # 1: Midwest
    "IL": 1, "IN": 1, "MI": 1, "OH": 1, "WI": 1, "IA": 1, "KS": 1, "MN": 1, "MO": 1,
    "NE": 1, "ND": 1, "SD": 1,
    # 2: South
    "DE": 2, "FL": 2, "GA": 2, "MD": 2, "NC": 2, "SC": 2, "VA": 2, "DC": 2, "WV": 2,
    "AL": 2, "KY": 2, "MS": 2, "TN": 2, "AR": 2, "LA": 2, "OK": 2, "TX": 2,
    # 3: West
    "AZ": 3, "CO": 3, "ID": 3, "MT": 3, "NV": 3, "NM": 3, "UT": 3, "WY": 3, "AK": 3,
    "CA": 3, "HI": 3, "OR": 3, "WA": 3,
}
HRRP_REGION_NAMES = ["Northeast", "Midwest", "South", "West"]
HRRP_MEASURES = [
    "READM-30-AMI-HRRP",
    "READM-30-CABG-HRRP",
    "READM-30-COPD-HRRP",
    "READM-30-HF-HRRP",
    "READM-30-HIP-KNEE-HRRP",
    "READM-30-PN-HRRP",
]

V28_SEGMENT_COLS = [
    "COMMUNITY_NA",
    "COMMUNITY_PBA",
    "COMMUNITY_FBA",
    "COMMUNITY_ND",
    "COMMUNITY_PBD",
    "COMMUNITY_FBD",
    "INSTITUTIONAL",
]
V28_SEGMENT_CODES = ["CNA", "CPA", "CFA", "CND", "CPD", "CFD", "INS"]
V28_AGE_SEX_VARS = [
    "F0_34", "F35_44", "F45_54", "F55_59", "F60_64", "F65_69",
    "F70_74", "F75_79", "F80_84", "F85_89", "F90_94", "F95_GT",
    "M0_34", "M35_44", "M45_54", "M55_59", "M60_64", "M65_69",
    "M70_74", "M75_79", "M80_84", "M85_89", "M90_94", "M95_GT",
]
V28_FLAG_VARS = [
    "OriginallyDisabled_Female",
    "OriginallyDisabled_Male",
    "ORIGDIS",
    "LTIMCAID",
]
V28_COUNT_VARS = ["D1", "D2", "D3", "D4", "D5", "D6", "D7", "D8", "D9", "D10P"]

DEFAULT_BOOT_REPS = 2000
MEPS_BOOT_SEED = 0x20240256A15C0DE1
HRRP_BOOT_SEED = 0x20269B35C0DE0001
V28_N_PROFILES = 1_000_000
V28_VECTOR_SEED = 0x20260028C354CC01


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, referer: str, dest: pathlib.Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": BROWSER_UA,
            "Accept": "*/*",
            "Referer": referer,
        },
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        payload = resp.read()
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.write_bytes(payload)
    tmp.replace(dest)


def _meps_slice(line: str, name: str) -> str:
    start, end = MEPS_COL_SPECS[name]
    return line[start - 1 : end].strip()


def pack_riskstd_input(
    *,
    w: np.ndarray,
    y: np.ndarray,
    stratum_k: np.ndarray,
    group_ids: np.ndarray,
    psu_id: np.ndarray,
    stratum_start: np.ndarray,
    stratum_npsu: np.ndarray,
    boot_reps: int,
    seed: int,
    flags: int = 0,
) -> bytes:
    """Serialize Mode 1 inputs into the exact 64-byte-header RISKSTD1 contract."""
    w = np.ascontiguousarray(w, dtype="<f8")
    y = np.ascontiguousarray(y, dtype="<f8")
    stratum_k = np.ascontiguousarray(stratum_k, dtype="<u4")
    group_ids = np.ascontiguousarray(group_ids, dtype="<u4")
    psu_id = np.ascontiguousarray(psu_id, dtype="<u4")
    stratum_start = np.ascontiguousarray(stratum_start, dtype="<u4")
    stratum_npsu = np.ascontiguousarray(stratum_npsu, dtype="<u4")

    n = int(w.shape[0])
    m = int(y.shape[0])
    k = int(stratum_k.max()) + 1 if n > 0 else 0
    g = int(group_ids.max()) + 1 if n > 0 else 0
    p_part = int(group_ids.shape[1])
    h = int(stratum_start.shape[0])
    p = int(stratum_npsu.sum())

    assert y.shape == (m, n)
    assert stratum_k.shape == (n,)
    assert group_ids.shape == (n, p_part)
    assert psu_id.shape == (n,)
    assert stratum_npsu.shape == (h,)

    header = struct.pack(
        "<8sIIIIIIIIQQQ",
        b"RISKSTD1",
        n,
        m,
        k,
        g,
        p_part,
        h,
        p,
        boot_reps,
        seed,
        flags,
        0,
    )
    assert len(header) == 64
    return b"".join(
        [
            header,
            w.tobytes(),
            y.tobytes(),
            stratum_k.tobytes(),
            group_ids.tobytes(),
            psu_id.tobytes(),
            stratum_start.tobytes(),
            stratum_npsu.tobytes(),
        ]
    )


def build_meps_pack(zip_path: pathlib.Path, stu_path: pathlib.Path) -> dict:
    """Parse AHRQ MEPS 2024 HC-256 ASCII file and emit RISKSTD1 binary pack."""
    stu_text = stu_path.read_text(encoding="latin-1")
    for var, (s_pos, e_pos) in MEPS_COL_SPECS.items():
        token = f"{var} {s_pos}-{e_pos}"
        if token not in stu_text:
            raise ValueError(f"MEPS column spec mismatch: '{token}' missing from h256stu.txt")

    with zipfile.ZipFile(zip_path, "r") as zf, zf.open("h256.dat") as f:
        raw_lines = [ln.decode("ascii") for ln in f]

    total_rows = len(raw_lines)
    pos_wt_rows = 0

    w_list: list[float] = []
    y_rows: list[list[float]] = [[] for _ in MEPS_OUTCOME_NAMES]
    k_list: list[int] = []
    g_list: list[list[int]] = []
    var_keys: list[tuple[int, int]] = []

    for ln in raw_lines:
        wt = float(_meps_slice(ln, "PERWT24F"))
        if wt <= 0.0:
            continue
        pos_wt_rows += 1

        age = int(_meps_slice(ln, "AGELAST"))
        sex = int(_meps_slice(ln, "SEX"))
        hlth = None
        for col in ("RTHLTH53", "RTHLTH42", "RTHLTH31"):
            v = int(_meps_slice(ln, col))
            if 1 <= v <= 5:
                hlth = v
                break
        reg = int(_meps_slice(ln, "REGION24"))
        if reg < 1 or reg > 4:
            for col in ("REGION53", "REGION31"):
                v = int(_meps_slice(ln, col))
                if 1 <= v <= 4:
                    reg = v
                    break
        if hlth is None or reg < 1 or reg > 4:
            continue

        ins = int(_meps_slice(ln, "INSCOV24"))
        pov = int(_meps_slice(ln, "POVCAT24"))
        varstr = int(_meps_slice(ln, "VARSTR"))
        varpsu = int(_meps_slice(ln, "VARPSU"))

        if age <= 17:
            ab = 0
        elif age <= 34:
            ab = 1
        elif age <= 54:
            ab = 2
        else:
            ab = 3
        sex_idx = 0 if sex == 1 else 1
        hlth_idx = 0 if hlth <= 2 else 1  # 0=Exc/VG, 1=Good/Fair/Poor
        k_idx = (ab * 2 + sex_idx) * 2 + hlth_idx

        w_list.append(wt)
        y_rows[0].append(float(int(_meps_slice(ln, "TOTEXP24"))))
        y_rows[1].append(float(int(_meps_slice(ln, "TOTSLF24"))))
        y_rows[2].append(float(int(_meps_slice(ln, "OBTOTV24"))))
        y_rows[3].append(float(int(_meps_slice(ln, "ERTOT24"))))
        k_list.append(k_idx)
        g_list.append([ins - 1, 3 + (pov - 1), 8 + (reg - 1)])
        var_keys.append((varstr, varpsu))

    # Map (VARSTR, VARPSU) to contiguous 0..P-1 grouped by VARSTR
    strata_map: dict[int, set[int]] = defaultdict(set)
    for vs, vp in var_keys:
        strata_map[vs].add(vp)

    sorted_strata = sorted(strata_map.keys())
    psu_to_idx: dict[tuple[int, int], int] = {}
    stratum_start: list[int] = []
    stratum_npsu: list[int] = []
    cursor = 0
    for vs in sorted_strata:
        psus = sorted(strata_map[vs])
        if len(psus) < 2:
            raise ValueError(f"Singleton VARSTR {vs} cannot run Rao-Wu bootstrap")
        stratum_start.append(cursor)
        stratum_npsu.append(len(psus))
        for vp in psus:
            psu_to_idx[(vs, vp)] = cursor
            cursor += 1

    psu_id = np.array([psu_to_idx[k] for k in var_keys], dtype="<u4")
    w_arr = np.array(w_list, dtype="<f8")
    y_arr = np.array(y_rows, dtype="<f8")
    k_arr = np.array(k_list, dtype="<u4")
    g_arr = np.array(g_list, dtype="<u4")

    # Verify zero empty (group, stratum) cells
    cell_counts = np.zeros((12, 16), dtype=np.int64)
    for i in range(len(w_list)):
        ki = int(k_arr[i])
        for q in range(3):
            cell_counts[int(g_arr[i, q]), ki] += 1
    if int(cell_counts.min()) == 0:
        raise ValueError("Empty (group, stratum) cell detected in MEPS 2024 pack")

    packed = pack_riskstd_input(
        w=w_arr,
        y=y_arr,
        stratum_k=k_arr,
        group_ids=g_arr,
        psu_id=psu_id,
        stratum_start=np.array(stratum_start, dtype="<u4"),
        stratum_npsu=np.array(stratum_npsu, dtype="<u4"),
        boot_reps=DEFAULT_BOOT_REPS,
        seed=MEPS_BOOT_SEED,
        flags=0,
    )
    MEPS_BIN_PATH.parent.mkdir(parents=True, exist_ok=True)
    MEPS_BIN_PATH.write_bytes(packed)

    return {
        "source": "AHRQ MEPS 2024 Full-Year Consolidated PUF (HC-256)",
        "raw_total_records": total_rows,
        "positive_weight_records": pos_wt_rows,
        "analytic_n": len(w_list),
        "dropped_missing_health_or_region": pos_wt_rows - len(w_list),
        "weighted_population": float(w_arr.sum()),
        "n_outcomes": len(MEPS_OUTCOME_NAMES),
        "outcomes": MEPS_OUTCOME_NAMES,
        "n_strata_k": len(MEPS_STRATUM_NAMES),
        "strata_names": MEPS_STRATUM_NAMES,
        "n_groups_g": len(MEPS_GROUP_NAMES),
        "group_names": MEPS_GROUP_NAMES,
        "n_partitions": 3,
        "n_varstr": len(sorted_strata),
        "n_psus": cursor,
        "min_cell_n": int(cell_counts.min()),
        "boot_reps": DEFAULT_BOOT_REPS,
        "boot_seed_hex": hex(MEPS_BOOT_SEED),
        "binary_bytes": len(packed),
    }


def build_hrrp_pack(csv_path: pathlib.Path) -> dict:
    """Parse CMS FY 2026 HRRP CSV and emit RISKSTD1 binary pack + condition summary."""
    with csv_path.open("r", newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    measure_to_k = {m: idx for idx, m in enumerate(HRRP_MEASURES)}
    w_list: list[float] = []
    pred_list: list[float] = []
    exp_list: list[float] = []
    k_list: list[int] = []
    g_list: list[list[int]] = []
    hosp_keys: list[tuple[int, str]] = []

    cond_stats: dict[str, dict[str, float | int]] = {}
    by_cond_err: dict[str, list[float]] = defaultdict(list)
    by_cond_pred: dict[str, list[float]] = defaultdict(list)
    by_cond_exp: dict[str, list[float]] = defaultdict(list)
    by_cond_disch_w: dict[str, list[tuple[float, float, float]]] = defaultdict(list)

    all_hospitals = set()
    reported_hospitals = set()
    penalized_hospitals = set()
    max_err_identity_diff = 0.0

    for r in rows:
        fid = r["Facility ID"].strip()
        all_hospitals.add(fid)
        err_s = r["Excess Readmission Ratio"].strip()
        pred_s = r["Predicted Readmission Rate"].strip()
        exp_s = r["Expected Readmission Rate"].strip()
        if err_s in ("", "N/A") or pred_s in ("", "N/A") or exp_s in ("", "N/A"):
            continue

        state = r["State"].strip()
        if state not in STATE_TO_REGION:
            continue
        reg = STATE_TO_REGION[state]
        meas = r["Measure Name"].strip()
        k_idx = measure_to_k[meas]

        err = float(err_s)
        pred = float(pred_s)
        exp = float(exp_s)
        max_err_identity_diff = max(max_err_identity_diff, abs(err - pred / exp))

        reported_hospitals.add(fid)
        if err > 1.0:
            penalized_hospitals.add(fid)

        w_list.append(1.0)
        pred_list.append(pred)
        exp_list.append(exp)
        k_list.append(k_idx)
        g_list.append([reg])
        hosp_keys.append((reg, fid))

        by_cond_err[meas].append(err)
        by_cond_pred[meas].append(pred)
        by_cond_exp[meas].append(exp)

        disch_s = r["Number of Discharges"].strip()
        if disch_s not in ("", "N/A", "Too Few to Report"):
            by_cond_disch_w[meas].append((float(disch_s), pred, exp))

    for meas in HRRP_MEASURES:
        errs = np.array(by_cond_err[meas], dtype=np.float64)
        preds = np.array(by_cond_pred[meas], dtype=np.float64)
        exps = np.array(by_cond_exp[meas], dtype=np.float64)
        dw = by_cond_disch_w[meas]
        d_arr = np.array([x[0] for x in dw], dtype=np.float64)
        dp_arr = np.array([x[1] for x in dw], dtype=np.float64)
        de_arr = np.array([x[2] for x in dw], dtype=np.float64)
        cond_stats[meas] = {
            "n_hospitals_reported": len(errs),
            "n_with_numeric_discharges": len(dw),
            "mean_err": float(errs.mean()),
            "median_err": float(np.median(errs)),
            "pct_err_gt_1": float(100.0 * np.mean(errs > 1.0)),
            "unweighted_oe_ratio": float(preds.sum() / exps.sum()),
            "discharge_weighted_oe_ratio": float((d_arr * dp_arr).sum() / (d_arr * de_arr).sum()),
            "mean_pred_rate_pct": float(preds.mean()),
            "mean_exp_rate_pct": float(exps.mean()),
        }

    # Hospital-clustered bootstrap stratified by 4 Census regions
    reg_hosps: dict[int, set[str]] = defaultdict(set)
    for reg, fid in hosp_keys:
        reg_hosps[reg].add(fid)

    psu_to_idx: dict[tuple[int, str], int] = {}
    stratum_start: list[int] = []
    stratum_npsu: list[int] = []
    cursor = 0
    for reg in range(4):
        fids = sorted(reg_hosps[reg])
        stratum_start.append(cursor)
        stratum_npsu.append(len(fids))
        for fid in fids:
            psu_to_idx[(reg, fid)] = cursor
            cursor += 1

    psu_id = np.array([psu_to_idx[k] for k in hosp_keys], dtype="<u4")
    w_arr = np.array(w_list, dtype="<f8")
    y_arr = np.array([pred_list, exp_list], dtype="<f8")
    k_arr = np.array(k_list, dtype="<u4")
    g_arr = np.array(g_list, dtype="<u4")

    packed = pack_riskstd_input(
        w=w_arr,
        y=y_arr,
        stratum_k=k_arr,
        group_ids=g_arr,
        psu_id=psu_id,
        stratum_start=np.array(stratum_start, dtype="<u4"),
        stratum_npsu=np.array(stratum_npsu, dtype="<u4"),
        boot_reps=DEFAULT_BOOT_REPS,
        seed=HRRP_BOOT_SEED,
        flags=0,
    )
    HRRP_BIN_PATH.write_bytes(packed)

    return {
        "source": "CMS FY 2026 Hospital Readmissions Reduction Program (dataset 9n3s-kdb3, 07/01/2021-06/30/2024)",
        "raw_total_rows": len(rows),
        "total_facilities": len(all_hospitals),
        "reported_hospital_condition_pairs": len(w_list),
        "suppressed_pairs": len(rows) - len(w_list),
        "reported_unique_hospitals": len(reported_hospitals),
        "hospitals_with_any_err_gt_1": len(penalized_hospitals),
        "pct_hospitals_with_any_err_gt_1": round(100.0 * len(penalized_hospitals) / len(reported_hospitals), 2),
        "max_abs_err_minus_pred_over_exp": max_err_identity_diff,
        "regions": HRRP_REGION_NAMES,
        "measures": HRRP_MEASURES,
        "by_condition": cond_stats,
        "boot_reps": DEFAULT_BOOT_REPS,
        "boot_seed_hex": hex(HRRP_BOOT_SEED),
        "binary_bytes": len(packed),
    }


def _splitmix64_array(n: int, seed: int) -> np.ndarray:
    """Vectorized deterministic SplitMix64 generator matching C/ARM64 exact u64 stream."""
    idx = np.arange(1, n + 1, dtype=np.uint64)
    z = (np.uint64(seed) + idx * np.uint64(0x9E3779B97F4A7C15))
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    return z


def parse_cms_v28_tables(outer_zip_path: pathlib.Path) -> dict:
    """Extract official CMS-HCC V28 2026 Midyear/Final tables directly from CMS Python zip."""
    with zipfile.ZipFile(outer_zip_path, "r") as outer:
        inner_bytes = outer.read("CMS_HCC_v28_2026_T_package_v3.zip")

    with zipfile.ZipFile(io.BytesIO(inner_bytes), "r") as inner:
        hier_rows = list(
            csv.reader(
                io.StringIO(
                    inner.read(
                        "software/CMS_HCC_v28/data/input/internal/V28_HCC_Hierarchies.csv"
                    ).decode("utf-8-sig")
                )
            )
        )
        cat_rows = list(
            csv.reader(
                io.StringIO(
                    inner.read(
                        "software/CMS_HCC_v28/data/input/internal/V28_Diagnosis_Categories.csv"
                    ).decode("utf-8-sig")
                )
            )
        )
        inter_rows = list(
            csv.reader(
                io.StringIO(
                    inner.read(
                        "software/CMS_HCC_v28/data/input/internal/V28_Interactions.csv"
                    ).decode("utf-8-sig")
                )
            )
        )
        coef_rows = list(
            csv.DictReader(
                io.StringIO(
                    inner.read(
                        "software/CMS_HCC_v28/data/input/internal/V28_CE_Relative_Factors.csv"
                    ).decode("utf-8-sig")
                )
            )
        )

    hcc_names = [r[0].strip() for r in hier_rows[1:] if r and r[0].strip()]
    assert len(hcc_names) == 115, f"Expected 115 V28 payment HCCs, found {len(hcc_names)}"
    hcc_idx = {name: i for i, name in enumerate(hcc_names)}

    # Build 128-bit suppression bitmasks (suppress_lo, suppress_hi) per HCC index 0..114
    suppress_lo = [0] * 128
    suppress_hi = [0] * 128
    hier_rules: dict[str, list[str]] = {}
    for r in hier_rows[1:]:
        if not r or not r[0].strip():
            continue
        p = r[0].strip()
        pi = hcc_idx[p]
        secs = [x.strip() for x in r[1:] if x.strip()]
        if secs:
            hier_rules[p] = secs
            mlo = 0
            mhi = 0
            for s in secs:
                si = hcc_idx[s]
                if si < 64:
                    mlo |= 1 << si
                else:
                    mhi |= 1 << (si - 64)
            suppress_lo[pi] = mlo
            suppress_hi[pi] = mhi

    # Diagnosis categories -> 128-bit masks
    cat_masks: dict[str, tuple[int, int]] = {}
    cat_order: list[str] = []
    for r in cat_rows[1:]:
        if not r or not r[0].strip():
            continue
        cname = r[0].strip()
        cat_order.append(cname)
        mlo = 0
        mhi = 0
        for h in r[1:]:
            hs = h.strip()
            if hs:
                hi = hcc_idx[hs]
                if hi < 64:
                    mlo |= 1 << hi
                else:
                    mhi |= 1 << (hi - 64)
        cat_masks[cname] = (mlo, mhi)
    assert len(cat_order) == 11

    # Interactions -> (m1_lo, m1_hi, m2_lo, m2_hi, is_disabl_var1)
    inter_names: list[str] = []
    inter_masks: list[list[int]] = []
    inter_flags: list[int] = []
    for r in inter_rows[1:]:
        if not r or not r[0].strip():
            continue
        iname = r[0].strip()
        v1 = r[1].strip()
        v2 = r[2].strip()
        inter_names.append(iname)
        if v1 == "DISABL":
            is_dis = 1
            m1_lo, m1_hi = 0, 0
        elif v1 in cat_masks:
            is_dis = 0
            m1_lo, m1_hi = cat_masks[v1]
        elif v1 in hcc_idx:
            is_dis = 0
            b = hcc_idx[v1]
            m1_lo, m1_hi = (1 << b, 0) if b < 64 else (0, 1 << (b - 64))
        else:
            raise ValueError(f"Unknown interaction var_1: {v1}")

        if v2 in cat_masks:
            m2_lo, m2_hi = cat_masks[v2]
        elif v2 in hcc_idx:
            b = hcc_idx[v2]
            m2_lo, m2_hi = (1 << b, 0) if b < 64 else (0, 1 << (b - 64))
        else:
            raise ValueError(f"Unknown interaction var_2: {v2}")

        inter_masks.append([m1_lo, m1_hi, m2_lo, m2_hi])
        inter_flags.append(is_dis)
    assert len(inter_names) == 11

    # Coefficient table: exact 164 terms x 7 segments
    term_names = V28_AGE_SEX_VARS + V28_FLAG_VARS + hcc_names + V28_COUNT_VARS + inter_names
    assert len(term_names) == 164

    coef_by_var: dict[str, dict[str, float]] = {}
    for row in coef_rows:
        var = (row.get("Variable") or "").strip()
        if not var:
            continue
        vals: dict[str, float] = {}
        for col in V28_SEGMENT_COLS:
            raw_v = (row.get(col) or "").strip()
            vals[col] = float(raw_v) if raw_v != "" else 0.0
        coef_by_var[var] = vals

    missing_terms = [t for t in term_names if t not in coef_by_var]
    if missing_terms:
        raise ValueError(f"Missing CMS V28 coefficient terms: {missing_terms}")

    coefs = np.zeros((7, 164), dtype="<f8")
    for s_idx, col in enumerate(V28_SEGMENT_COLS):
        for t_idx, tname in enumerate(term_names):
            coefs[s_idx, t_idx] = coef_by_var[tname][col]

    return {
        "source": "CMS-HCC V28 2026 Midyear/Final Model Software (CMS_HCC_v28_2026_T_package_v3.zip)",
        "segments": V28_SEGMENT_CODES,
        "segment_columns": V28_SEGMENT_COLS,
        "hcc_names": hcc_names,
        "term_names": term_names,
        "hierarchy_rules": hier_rules,
        "n_nonempty_hierarchy_rules": len(hier_rules),
        "diagnosis_categories": cat_order,
        "interaction_names": inter_names,
        "suppress_lo": suppress_lo,
        "suppress_hi": suppress_hi,
        "inter_masks": inter_masks,
        "inter_flags": inter_flags,
        "coefs": coefs.tolist(),
    }


def build_v28_pack(outer_zip_path: pathlib.Path) -> dict:
    """Build deterministic 1,000,000-profile CMS-HCC V28 software-parity binary pack."""
    tables = parse_cms_v28_tables(outer_zip_path)
    V28_TABLES_JSON.parent.mkdir(parents=True, exist_ok=True)
    V28_TABLES_JSON.write_text(json.dumps(tables, indent=2) + "\n", encoding="utf-8")

    hcc_names: list[str] = tables["hcc_names"]
    hcc_idx = {h: i for i, h in enumerate(hcc_names)}
    hier_rules: dict[str, list[str]] = tables["hierarchy_rules"]
    coefs = np.array(tables["coefs"], dtype="<f8")
    suppress_lo = np.array(tables["suppress_lo"], dtype="<u8")
    suppress_hi = np.array(tables["suppress_hi"], dtype="<u8")
    inter_masks = np.array(tables["inter_masks"], dtype="<u8")  # (11, 4)
    inter_flags = np.array(tables["inter_flags"] + [0] * 5, dtype="<u4")  # padded to 16

    def pack_meta(
        seg: int,
        age_sex: int,
        orig_f: int = 0,
        orig_m: int = 0,
        origdis: int = 0,
        ltimcaid: int = 0,
        disabl: int = 0,
    ) -> int:
        return (
            (seg & 7)
            | ((age_sex & 31) << 3)
            | ((orig_f & 1) << 8)
            | ((orig_m & 1) << 9)
            | ((origdis & 1) << 10)
            | ((ltimcaid & 1) << 11)
            | ((disabl & 1) << 12)
        )

    def bits_from_hccs(names: list[str]) -> tuple[int, int]:
        lo, hi = 0, 0
        for h in names:
            b = hcc_idx[h]
            if b < 64:
                lo |= 1 << b
            else:
                hi |= 1 << (b - 64)
        return lo, hi

    # 1. Exhaustive deterministic software-parity unit vectors
    unit_lo: list[int] = []
    unit_hi: list[int] = []
    unit_meta: list[int] = []

    # 1a. All 7 segments x all 24 age-sex cells with 0 HCCs + disability/Medicaid combos
    for seg in range(7):
        for age_sex in range(24):
            is_female = age_sex < 12
            is_aged = (age_sex % 12) >= 5
            dis = 0 if is_aged else 1
            of = 1 if (is_aged and is_female and seg < 3) else 0
            om = 1 if (is_aged and (not is_female) and seg < 3) else 0
            od = 1 if (is_aged and seg == 6) else 0
            lti = 1 if seg == 6 else 0
            unit_lo.append(0)
            unit_hi.append(0)
            unit_meta.append(pack_meta(seg, age_sex, of, om, od, lti, dis))

    # 1b. Every single one of the 115 payment HCCs isolated across all 7 segments
    for b in range(115):
        lo = (1 << b) if b < 64 else 0
        hi = (1 << (b - 64)) if b >= 64 else 0
        for seg in range(7):
            age_sex = 6 if seg in (0, 1, 2, 6) else 3  # F70_74 or F55_59
            dis = 1 if seg in (3, 4, 5) else 0
            unit_lo.append(lo)
            unit_hi.append(hi)
            unit_meta.append(pack_meta(seg, age_sex, disabl=dis))

    # 1c. Every single one of the 60 official hierarchy rules (parent + ALL its suppressed children)
    for p, secs in hier_rules.items():
        lo, hi = bits_from_hccs([p] + secs)
        for seg in (0, 2, 3, 5, 6):
            age_sex = 7 if seg in (0, 2, 6) else 4
            dis = 1 if seg in (3, 5) else 0
            unit_lo.append(lo)
            unit_hi.append(hi)
            unit_meta.append(pack_meta(seg, age_sex, disabl=dis))

    # 1d. Critical non-transitive init-vs-final edge cases (e.g. HCC62+HCC63+HCC202, HCC191+192+180+253+254)
    tricky_sets = [
        ["HCC62", "HCC63", "HCC202"],
        ["HCC62", "HCC63", "HCC64", "HCC65", "HCC68", "HCC202"],
        ["HCC191", "HCC192", "HCC180", "HCC181", "HCC182", "HCC253", "HCC254"],
        ["HCC397", "HCC398", "HCC399", "HCC202"],
        ["HCC263", "HCC264", "HCC383", "HCC409", "HCC405"],
        ["HCC17", "HCC18", "HCC19", "HCC35", "HCC36", "HCC221", "HCC222", "HCC276", "HCC211", "HCC326", "HCC238"],
    ]
    for hset in tricky_sets:
        lo, hi = bits_from_hccs(hset)
        for seg in range(7):
            unit_lo.append(lo)
            unit_hi.append(hi)
            unit_meta.append(pack_meta(seg, 18 if seg in (0, 1, 2, 6) else 15, disabl=(1 if seg in (3, 4, 5, 6) else 0)))

    # 1e. Every single interaction (both active and inactive) + D1..D10P count boundaries + all 115 HCCs
    inter_probe_sets = [
        ["HCC35", "HCC221"],  # DIABETES_HF_V28
        ["HCC221", "HCC276"],  # HF_CHR_LUNG_V28
        ["HCC221", "HCC326"],  # HF_KIDNEY_V28
        ["HCC276", "HCC211"],  # CHR_LUNG_CARD_RESP_FAIL_V28
        ["HCC221", "HCC238"],  # HF_HCC238_V28
        ["HCC135", "HCC151"],  # gSubUseDisorder_gPsych_V28
        ["HCC17"],  # DISABLED_CANCER_V28
        ["HCC180"],  # DISABLED_NEURO_V28
        ["HCC226"],  # DISABLED_HF_V28
        ["HCC280"],  # DISABLED_CHR_LUNG_V28
        ["HCC379"],  # DISABLED_ULCER_V28
    ]
    for hset in inter_probe_sets:
        lo, hi = bits_from_hccs(hset)
        for seg in range(7):
            for dis in (0, 1):
                unit_lo.append(lo)
                unit_hi.append(hi)
                unit_meta.append(pack_meta(seg, 19 if dis == 0 else 2, disabl=dis))

    # D1 .. D10P exact count test vectors using independent non-suppressing HCCs
    indep_hccs = [
        "HCC1", "HCC2", "HCC6", "HCC17", "HCC35", "HCC48", "HCC49", "HCC50",
        "HCC51", "HCC62", "HCC77", "HCC79", "HCC92", "HCC93", "HCC107",
    ]
    for cnt in range(1, 16):
        lo, hi = bits_from_hccs(indep_hccs[:cnt])
        for seg in range(7):
            unit_lo.append(lo)
            unit_hi.append(hi)
            unit_meta.append(pack_meta(seg, 8, disabl=(1 if seg in (3, 4, 5) else 0)))

    # All 115 raw CCs set simultaneously across all 7 segments
    all115_lo = (1 << 64) - 1
    all115_hi = (1 << 51) - 1
    for seg in range(7):
        unit_lo.append(all115_lo)
        unit_hi.append(all115_hi)
        unit_meta.append(pack_meta(seg, 23, ltimcaid=(1 if seg == 6 else 0), disabl=(1 if seg >= 3 else 0)))

    n_unit = len(unit_lo)
    n_rand = V28_N_PROFILES - n_unit
    assert n_rand > 0

    # 2. Deterministic SplitMix64 stress-test profiles (realistic sparsity mixture: 0..16 raw CCs)
    # Generate 3 u64 words per profile via vectorized SplitMix64 (fast & bit-deterministic)
    r0 = _splitmix64_array(n_rand, V28_VECTOR_SEED)
    r1 = _splitmix64_array(n_rand, V28_VECTOR_SEED ^ 0x55AA55AA55AA55AA)
    r2 = _splitmix64_array(n_rand, V28_VECTOR_SEED ^ 0xA5A5A5A5A5A5A5A5)
    r3 = _splitmix64_array(n_rand, V28_VECTOR_SEED ^ 0x13579BDF2468ACE0)
    r4 = _splitmix64_array(n_rand, V28_VECTOR_SEED ^ 0xFEDCBA9876543210)

    # Sparsity control: ANDing 3-4 independent uniform bitmasks gives p=1/8 (mean ~14 CCs) or p=1/16 (mean ~7 CCs)
    # Mix sparse (p=1/16, 70%), moderate (p=1/8, 25%), and dense (p=1/4, 5%) deterministically
    tier = (r4 & np.uint64(31))
    mask_hi_51 = np.uint64((1 << 51) - 1)
    sparse_lo = r0 & r1 & r2 & r3
    sparse_hi = (r0 ^ r4) & (r1 >> np.uint64(1)) & (r2 >> np.uint64(2)) & (r3 >> np.uint64(3)) & mask_hi_51
    mod_lo = r0 & r1 & r2
    mod_hi = (r0 ^ r4) & (r1 >> np.uint64(1)) & (r2 >> np.uint64(2)) & mask_hi_51
    dense_lo = r0 & r1
    dense_hi = (r0 ^ r4) & (r1 >> np.uint64(1)) & mask_hi_51

    rand_lo = np.where(tier < 22, sparse_lo, np.where(tier < 30, mod_lo, dense_lo)).astype("<u8")
    rand_hi = np.where(tier < 22, sparse_hi, np.where(tier < 30, mod_hi, dense_hi)).astype("<u8")

    # Segment assignment (0..6) with valid age-sex & eligibility flags
    seg_arr = ((r4 >> np.uint64(5)) % np.uint64(7)).astype("<u8")
    sex_bit = ((r4 >> np.uint64(12)) & np.uint64(1))  # 0=F, 1=M
    aged_band = np.uint64(5) + ((r4 >> np.uint64(16)) % np.uint64(7))  # 5..11 (65+..95+)
    dis_band = ((r4 >> np.uint64(16)) % np.uint64(5))  # 0..4 (0-34..60-64)
    ins_band = ((r4 >> np.uint64(16)) % np.uint64(12))  # 0..11 (any age)

    age_band = np.where(seg_arr < 3, aged_band, np.where(seg_arr < 6, dis_band, ins_band))
    age_sex_arr = (sex_bit * np.uint64(12) + age_band).astype("<u8")

    disabl_arr = ((seg_arr >= 3) & (seg_arr < 6)) | ((seg_arr == 6) & (age_band < 5))
    orig_flag = (seg_arr < 3) & (((r4 >> np.uint64(24)) & np.uint64(7)) == 0)
    orig_f = (orig_flag & (sex_bit == 0)).astype("<u8")
    orig_m = (orig_flag & (sex_bit == 1)).astype("<u8")
    origdis = ((seg_arr == 6) & (age_band >= 5) & (((r4 >> np.uint64(28)) & np.uint64(7)) == 0)).astype("<u8")
    ltimcaid = ((seg_arr == 6) & (((r4 >> np.uint64(32)) & np.uint64(1)) == 1)).astype("<u8")

    rand_meta = (
        seg_arr
        | (age_sex_arr << np.uint64(3))
        | (orig_f << np.uint64(8))
        | (orig_m << np.uint64(9))
        | (origdis << np.uint64(10))
        | (ltimcaid << np.uint64(11))
        | (disabl_arr.astype("<u8") << np.uint64(12))
    ).astype("<u8")

    all_lo = np.concatenate([np.array(unit_lo, dtype="<u8"), rand_lo])
    all_hi = np.concatenate([np.array(unit_hi, dtype="<u8"), rand_hi])
    all_meta = np.concatenate([np.array(unit_meta, dtype="<u8"), rand_meta])

    # Interleave into (N, 3) u64 array -> 24 bytes per profile
    profiles = np.empty((V28_N_PROFILES, 3), dtype="<u8")
    profiles[:, 0] = all_lo
    profiles[:, 1] = all_hi
    profiles[:, 2] = all_meta

    header = struct.pack(
        "<8sIIIIIIQQQQ",
        b"CMSV2801",
        V28_N_PROFILES,
        7,
        115,
        11,
        11,
        164,
        0,
        0,
        0,
        0,
    )
    assert len(header) == 64

    packed = b"".join(
        [
            header,
            coefs.tobytes(),
            np.column_stack([suppress_lo, suppress_hi]).astype("<u8").tobytes(),
            inter_masks.astype("<u8").tobytes(),
            inter_flags.tobytes(),
            profiles.tobytes(),
        ]
    )
    V28_BIN_PATH.write_bytes(packed)

    seg_counts = Counter(int(x) for x in (all_meta & np.uint64(7)))
    return {
        "source": tables["source"],
        "disclaimer": (
            "SOFTWARE-PARITY TEST VECTORS ONLY: Profiles are deterministic bitmask test vectors "
            "exercising official CMS-HCC V28 2026 coefficients, 115 HCCs, 60 hierarchy rules, "
            "and 11 interactions -- NOT real patient claims or SynPUF data."
        ),
        "n_profiles": V28_N_PROFILES,
        "n_exhaustive_unit_vectors": n_unit,
        "n_stress_vectors": n_rand,
        "n_segments": 7,
        "segments": V28_SEGMENT_CODES,
        "n_hccs": 115,
        "n_nonempty_hierarchy_rules": tables["n_nonempty_hierarchy_rules"],
        "n_interactions": 11,
        "n_terms_per_segment": 164,
        "segment_profile_counts": {V28_SEGMENT_CODES[s]: seg_counts[s] for s in range(7)},
        "vector_seed_hex": hex(V28_VECTOR_SEED),
        "binary_bytes": len(packed),
    }


def write_manifest() -> dict:
    """Record exact file list and SHA-256 checksums for all raw and processed data artifacts."""
    files: dict[str, dict[str, int | str]] = {}
    tracked = [
        *(RAW_DIR / name for name in sorted(PRIMARY_SOURCES.keys())),
        MEPS_BIN_PATH,
        HRRP_BIN_PATH,
        V28_BIN_PATH,
        V28_TABLES_JSON,
        SUMMARY_PATH,
    ]
    for path in tracked:
        rel = path.relative_to(REPO_ROOT).as_posix()
        files[rel] = {
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }

    manifest = {
        "schema_version": 1,
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sources": PRIMARY_SOURCES,
        "files": files,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def verify_manifest() -> int:
    """Read-only fail-closed verification: enforce exact recursive file set (including hidden
    files and subdirectories) and SHA-256 hashes against data/manifest.json."""
    if not MANIFEST_PATH.exists():
        print(f"FAIL: missing manifest {MANIFEST_PATH}", file=sys.stderr)
        return 1

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    expected: dict[str, dict[str, int | str]] = manifest["files"]

    # Fail-closed top-level data/ check (no stray files or unexpected subdirs)
    allowed_top = {"manifest.json", "benchmark_results.json", "raw", "processed"}
    if DATA_DIR.exists():
        extra_top = sorted(p.name for p in DATA_DIR.iterdir() if p.name not in allowed_top)
        if extra_top:
            print(f"FAIL: unexpected entries in data/: {extra_top}", file=sys.stderr)
            return 1

    # Enforce exact recursive set in data/raw and data/processed (NO hidden files, NO nested dirs)
    actual_rels: set[str] = set()
    unexpected_entries: list[str] = []
    for sub in (RAW_DIR, PROC_DIR):
        if sub.exists():
            for p in sorted(sub.rglob("*")):
                rel = p.relative_to(REPO_ROOT).as_posix()
                if p.is_symlink() or p.is_dir():
                    unexpected_entries.append(rel)
                elif p.is_file():
                    actual_rels.add(rel)
                else:
                    unexpected_entries.append(rel)

    if unexpected_entries:
        print(
            f"FAIL: unexpected directories/symlinks in data/: {unexpected_entries}",
            file=sys.stderr,
        )
        return 1

    expected_rels = set(expected.keys())
    missing = sorted(expected_rels - actual_rels)
    extra = sorted(actual_rels - expected_rels)
    if missing:
        print(f"FAIL: missing tracked data files: {missing}", file=sys.stderr)
        return 1
    if extra:
        print(f"FAIL: unexpected untracked files in data/: {extra}", file=sys.stderr)
        return 1

    for rel, meta in sorted(expected.items()):
        path = REPO_ROOT / rel
        sz = path.stat().st_size
        if sz != meta["bytes"]:
            print(f"FAIL: size mismatch for {rel}: got {sz}, expected {meta['bytes']}", file=sys.stderr)
            return 1
        digest = sha256_file(path)
        if digest != meta["sha256"]:
            print(
                f"FAIL: sha256 mismatch for {rel}: got {digest}, expected {meta['sha256']}",
                file=sys.stderr,
            )
            return 1

    print(f"PASS: verified exact set of {len(expected)} data files against data/manifest.json")
    return 0


def refresh_all(force_download: bool, repin: bool = False) -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROC_DIR.mkdir(parents=True, exist_ok=True)

    for fname, meta in PRIMARY_SOURCES.items():
        dest = RAW_DIR / fname
        if force_download or not dest.exists():
            print(f"Downloading {fname} from {meta['url']} ...")
            download_file(meta["url"], meta["referer"], dest)
        else:
            print(f"Using cached primary download {dest.name} ({dest.stat().st_size:,} B)")

    meps_summary = build_meps_pack(RAW_DIR / "h256dat.zip", RAW_DIR / "h256stu.txt")
    hrrp_summary = build_hrrp_pack(
        RAW_DIR / "FY_2026_Hospital_Readmissions_Reduction_Program_Hospital.csv"
    )
    v28_summary = build_v28_pack(RAW_DIR / "2026-midyear-final-model-software-python.zip")

    summary = {
        "meps_2024": meps_summary,
        "cms_hrrp_fy2026": hrrp_summary,
        "cms_hcc_v28_2026": v28_summary,
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    if MANIFEST_PATH.exists() and not repin:
        # Fail closed: compare newly built/downloaded artifacts against committed pins
        # without silently overwriting data/manifest.json!
        rc = verify_manifest()
        if rc != 0:
            print(
                "FAIL: refreshed data does not match committed data/manifest.json. "
                "Pass --repin explicitly to intentionally update manifest pins.",
                file=sys.stderr,
            )
            return rc
        return 0

    manifest = write_manifest()
    print(f"Built & repinned {len(manifest['files'])} files in {MANIFEST_PATH}")
    return verify_manifest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch and verify riskadjust-silicon datasets.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--verify",
        action="store_true",
        help="Read-only integrity check against data/manifest.json (default).",
    )
    mode.add_argument(
        "--refresh",
        action="store_true",
        help="Download primary-source data (if missing), rebuild binary packs, and verify against committed manifest.json.",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="With --refresh, re-download all raw primary-source files even if present.",
    )
    parser.add_argument(
        "--repin",
        action="store_true",
        help="With --refresh, explicitly overwrite data/manifest.json pins after review.",
    )
    args = parser.parse_args(argv)
    if (args.force_download or args.repin) and not args.refresh:
        parser.error("--force-download and --repin require --refresh")
    if args.refresh:
        return refresh_all(force_download=args.force_download, repin=args.repin)
    return verify_manifest()


if __name__ == "__main__":
    raise SystemExit(main())
