#!/usr/bin/env python3
"""Interleaved multi-rep benchmark harness for riskadjust-silicon.

Runs warmups + interleaved multi-rep measurements across:
  - dist/riskadjust_arm64 (raw Apple Silicon ARM64+NEON Mach-O)
  - build/riskadjust_c_simd (100% fair algorithm-matched -O3 -mcpu=native NEON-C)
  - build/riskadjust_c (matched Scalar-C -O3 -fno-tree-vectorize -fno-slp-vectorize)
  - Python/NumPy baselines (PSU-matmul NumPy + idiomatic per-person NumPy / vectorized NumPy V28;
    3 reps for Python baselines vs 15 interleaved reps for native binaries; pure-Python V28
    row-wise timing explicitly labeled as extrapolated from 10,000 measured profiles)

Records all 3 binary SHA-256 checksums, live CNTFRQ_EL0 per binary, kernel compute_ns,
wall-clock ns, NEON opcode breakdown, oracle parity receipts, and verified empirical
MEPS 2024 / HRRP FY2026 / CMS-HCC V28 2026 summary tables into data/benchmark_results.json.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import platform
import re
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from silicon.oracle import (
    compute_full_reest_taylor_ses,
    compute_raowu_bootstrap_replicates,
    parse_riskstd_input,
    parse_riskstd_output,
    parse_v28_input,
    parse_v28_output,
    solve_riskstd_numpy_per_person_baseline,
    solve_riskstd_python,
    solve_v28_python,
)

ARM64_BIN = REPO_ROOT / "dist" / "riskadjust_arm64"
NEON_C_BIN = REPO_ROOT / "build" / "riskadjust_c_simd"
SCALAR_C_BIN = REPO_ROOT / "build" / "riskadjust_c"

MEPS_IN = REPO_ROOT / "data" / "processed" / "meps2024_riskstd.bin"
HRRP_IN = REPO_ROOT / "data" / "processed" / "hrrp_fy2026_riskstd.bin"
V28_IN = REPO_ROOT / "data" / "processed" / "cms_v28_testvectors_1m.bin"
SUMMARY_JSON = REPO_ROOT / "data" / "processed" / "data_summary.json"
OUT_JSON = REPO_ROOT / "data" / "benchmark_results.json"

N_WARMUP = 2
N_REPS = 15
N_PY_REPS = 3


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cpu_brand() -> str:
    res = subprocess.run(
        ["sysctl", "-n", "machdep.cpu.brand_string"],
        capture_output=True,
        text=True,
        check=False,
    )
    return res.stdout.strip() if res.returncode == 0 and res.stdout.strip() else platform.machine()


def stats_ms(ns_list: list[int]) -> dict[str, float]:
    arr = np.array(ns_list, dtype=np.float64) / 1e6
    return {
        "median_ms": round(float(np.median(arr)), 3),
        "mean_ms": round(float(np.mean(arr)), 3),
        "min_ms": round(float(np.min(arr)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "iqr_ms": round(float(np.percentile(arr, 75) - np.percentile(arr, 25)), 3),
    }


def run_binary(bin_path: pathlib.Path, in_path: pathlib.Path, out_path: pathlib.Path) -> int:
    t0 = time.perf_counter_ns()
    res = subprocess.run([str(bin_path), str(in_path), str(out_path)], check=False)
    t1 = time.perf_counter_ns()
    if res.returncode != 0:
        raise RuntimeError(f"{bin_path.name} exited with rc={res.returncode} on {in_path.name}")
    return t1 - t0


def benchmark_workload(
    name: str,
    in_path: pathlib.Path,
    mode: int,
    tmp_dir: pathlib.Path,
) -> dict:
    engines = [
        ("arm64", ARM64_BIN),
        ("neon_c", NEON_C_BIN),
        ("scalar_c", SCALAR_C_BIN),
    ]
    out_paths = {eng: tmp_dir / f"{name}_{eng}.bin" for eng, _ in engines}

    # Warmup
    for _ in range(N_WARMUP):
        for eng, bpath in engines:
            run_binary(bpath, in_path, out_paths[eng])

    # Interleaved timed reps (rotating engine order each rep to eliminate thermal/cache bias)
    comp_ns: dict[str, list[int]] = {eng: [] for eng, _ in engines}
    wall_ns: dict[str, list[int]] = {eng: [] for eng, _ in engines}
    cntfrq: dict[str, int] = {}

    for rep in range(N_REPS):
        order = engines[rep % 3 :] + engines[: rep % 3]
        for eng, bpath in order:
            w_ns = run_binary(bpath, in_path, out_paths[eng])
            raw_out = out_paths[eng].read_bytes()
            parsed = parse_riskstd_output(raw_out) if mode == 1 else parse_v28_output(raw_out)
            comp_ns[eng].append(int(parsed.compute_ns))
            wall_ns[eng].append(int(w_ns))
            cntfrq[eng] = int(parsed.cntfrq_hz)

    in_bytes = in_path.read_bytes()
    parity: dict[str, dict[str, float | bool]] = {}
    py_timings: dict[str, dict[str, float | int]] = {}

    if mode == 1:
        inp = parse_riskstd_input(in_bytes)
        py_fast_ns: list[int] = []
        oracle = None
        for _ in range(N_PY_REPS):
            t0 = time.perf_counter_ns()
            oracle = solve_riskstd_python(inp)
            py_fast_ns.append(time.perf_counter_ns() - t0)
        py_timings["python_numpy_psu_matmul"] = {**stats_ms(py_fast_ns), "reps": N_PY_REPS}

        py_idio_ns: list[int] = []
        for _ in range(N_PY_REPS):
            t0 = time.perf_counter_ns()
            solve_riskstd_numpy_per_person_baseline(inp)
            py_idio_ns.append(time.perf_counter_ns() - t0)
        py_timings["python_numpy_per_person"] = {**stats_ms(py_idio_ns), "reps": N_PY_REPS}

        assert oracle is not None
        fields = [
            "ref_pi", "ref_rate", "ref_mean", "crude_rate", "direct_rate",
            "indirect_sr", "indirect_rate", "taylor_se_direct", "taylor_se_sr",
            "boot_mean_direct", "boot_se_direct", "boot_mean_sr", "boot_se_sr",
            "obs_total", "exp_total", "grp_weight",
        ]
        for eng, _ in engines:
            out = parse_riskstd_output(out_paths[eng].read_bytes())
            max_rel = max(
                float(np.max(np.abs(getattr(oracle, f) - getattr(out, f))))
                / max(float(np.max(np.abs(getattr(oracle, f)))), 1.0)
                for f in fields
            )
            max_abs_sr = max(
                float(np.max(np.abs(getattr(oracle, f) - getattr(out, f))))
                for f in ("indirect_sr", "taylor_se_sr", "boot_mean_sr", "boot_se_sr")
            )
            parity[eng] = {
                "max_rel_err": max_rel,
                "max_abs_err_sr": max_abs_sr,
            }
    else:
        inp_v28 = parse_v28_input(in_bytes)
        py_v28_ns: list[int] = []
        oracle_v28 = None
        for _ in range(N_PY_REPS):
            t0 = time.perf_counter_ns()
            oracle_v28 = solve_v28_python(inp_v28)
            py_v28_ns.append(time.perf_counter_ns() - t0)
        py_timings["python_numpy_vectorized"] = {**stats_ms(py_v28_ns), "reps": N_PY_REPS}

        # Pure-Python row-by-row probe on 10,000 profiles (explicitly labeled as extrapolated to 1M)
        t0 = time.perf_counter_ns()
        n_probe = 10_000
        coefs = inp_v28.coefs
        sup_lo = inp_v28.suppress_masks[:, 0]
        sup_hi = inp_v28.suppress_masks[:, 1]
        imasks = inp_v28.inter_masks
        iflags = inp_v28.inter_flags[:11]
        parent_bits = [b for b in range(115) if int(sup_lo[b]) or int(sup_hi[b])]
        s_lo_list = [int(sup_lo[b]) for b in range(115)]
        s_hi_list = [int(sup_hi[b]) for b in range(115)]
        c_list = coefs.tolist()
        im_list = imasks.tolist()
        if_list = [int(x) for x in iflags]
        for i in range(n_probe):
            rlo = int(inp_v28.profiles[i, 0])
            rhi = int(inp_v28.profiles[i, 1])
            meta = int(inp_v28.profiles[i, 2])
            if (rhi & 0x760) == 0:
                rhi &= ~0x80
            hlo, hhi = rlo, rhi
            for b in parent_bits:
                has_p = ((rlo >> b) & 1) if b < 64 else ((rhi >> (b - 64)) & 1)
                if has_p:
                    hlo &= ~s_lo_list[b]
                    hhi &= ~s_hi_list[b]
            seg = meta & 7
            cs = c_list[seg]
            sc = cs[(meta >> 3) & 31]
            if (meta >> 8) & 1:
                sc += cs[24]
            if (meta >> 9) & 1:
                sc += cs[25]
            if (meta >> 10) & 1:
                sc += cs[26]
            if (meta >> 11) & 1:
                sc += cs[27]
            tmp = hlo
            while tmp:
                lsb = tmp & -tmp
                sc += cs[28 + lsb.bit_length() - 1]
                tmp ^= lsb
            tmp = hhi
            while tmp:
                lsb = tmp & -tmp
                sc += cs[28 + 64 + lsb.bit_length() - 1]
                tmp ^= lsb
            act = hlo.bit_count() + hhi.bit_count()
            if act > 0:
                sc += cs[142 + min(act, 10)]
            dis = (meta >> 12) & 1
            for j in range(11):
                if (hlo & im_list[j][2]) | (hhi & im_list[j][3]):
                    v1 = dis if if_list[j] else ((hlo & im_list[j][0]) | (hhi & im_list[j][1]))
                    if v1:
                        sc += cs[153 + j]
        probe_ms = (time.perf_counter_ns() - t0) / 1e6
        py_timings["python_scalar_rowwise_extrapolated_1m"] = {
            "measured_profiles": n_probe,
            "measured_10k_ms": round(probe_ms, 3),
            "extrapolated_1m_ms": round(probe_ms * (inp_v28.n_profiles / n_probe), 1),
        }

        assert oracle_v28 is not None
        for eng, _ in engines:
            out_v = parse_v28_output(out_paths[eng].read_bytes())
            parity[eng] = {
                "max_abs_err_scores": float(np.max(np.abs(oracle_v28.scores - out_v.scores))),
                "max_abs_err_seg_sums": float(
                    np.max(np.abs(oracle_v28.seg_score_sums - out_v.seg_score_sums))
                ),
                "exact_suppressed_match": bool(
                    oracle_v28.total_suppressed_hccs == out_v.total_suppressed_hccs
                ),
                "exact_active_match": bool(oracle_v28.total_active_hccs == out_v.total_active_hccs),
                "exact_seg_counts_match": bool(
                    np.array_equal(oracle_v28.seg_counts, out_v.seg_counts)
                ),
            }

    arm_med = stats_ms(comp_ns["arm64"])["median_ms"]
    neon_med = stats_ms(comp_ns["neon_c"])["median_ms"]
    scal_med = stats_ms(comp_ns["scalar_c"])["median_ms"]

    speedups: dict[str, float] = {
        "arm64_vs_neon_c": round(neon_med / arm_med, 2),
        "arm64_vs_scalar_c": round(scal_med / arm_med, 2),
    }
    if mode == 1:
        speedups["arm64_vs_python_per_person"] = round(
            float(py_timings["python_numpy_per_person"]["median_ms"]) / arm_med, 1
        )
        speedups["arm64_vs_python_psu_matmul"] = round(
            float(py_timings["python_numpy_psu_matmul"]["median_ms"]) / arm_med, 1
        )
    else:
        speedups["arm64_vs_python_numpy_vec"] = round(
            float(py_timings["python_numpy_vectorized"]["median_ms"]) / arm_med, 1
        )
        speedups["arm64_vs_python_rowwise_extrapolated"] = round(
            float(py_timings["python_scalar_rowwise_extrapolated_1m"]["extrapolated_1m_ms"])
            / arm_med,
            1,
        )
        speedups["arm64_million_profiles_per_sec"] = round(1.0 / (arm_med / 1000.0), 2)

    return {
        "input_file": in_path.relative_to(REPO_ROOT).as_posix(),
        "input_sha256": sha256_file(in_path),
        "reps": N_REPS,
        "python_reps": N_PY_REPS,
        "warmup": N_WARMUP,
        "cntfrq_hz": cntfrq,
        "compute_ms": {eng: stats_ms(comp_ns[eng]) for eng, _ in engines},
        "wall_ms": {eng: stats_ms(wall_ns[eng]) for eng, _ in engines},
        "python_baselines_ms": py_timings,
        "speedups": speedups,
        "oracle_parity": parity,
    }


def build_empirical_tables(summary: dict, tmp_dir: pathlib.Path) -> dict:
    """Extract verified empirical tables straight from dist/riskadjust_arm64 outputs + Rao-Wu CIs."""
    meps_inp = parse_riskstd_input(MEPS_IN.read_bytes())
    hrrp_inp = parse_riskstd_input(HRRP_IN.read_bytes())
    meps_arm = parse_riskstd_output((tmp_dir / "meps2024_arm64.bin").read_bytes())
    hrrp_arm = parse_riskstd_output((tmp_dir / "hrrp_fy2026_arm64.bin").read_bytes())
    v28_arm = parse_v28_output((tmp_dir / "cms_v28_1m_arm64.bin").read_bytes())

    # Full-re-estimation Taylor linearization SEs & exact Rao-Wu percentile CIs
    meps_full_tse_dir, meps_full_tse_sr = compute_full_reest_taylor_ses(meps_inp)
    meps_reps = compute_raowu_bootstrap_replicates(meps_inp)
    hrrp_full_tse_dir, hrrp_full_tse_sr = compute_full_reest_taylor_ses(hrrp_inp)
    hrrp_reps = compute_raowu_bootstrap_replicates(hrrp_inp)

    # MEPS Private vs Public stratum-by-stratum check + paired Rao-Wu bootstrap gap CI
    W_cell_meps = np.zeros((meps_inp.g, meps_inp.k), dtype=np.float64)
    Y_cell_meps = np.zeros((meps_inp.g, meps_inp.k), dtype=np.float64)
    for q in range(meps_inp.p_part):
        np.add.at(W_cell_meps, (meps_inp.group_ids[:, q], meps_inp.stratum_k), meps_inp.w)
        np.add.at(
            Y_cell_meps,
            (meps_inp.group_ids[:, q], meps_inp.stratum_k),
            meps_inp.w * meps_inp.y[0],
        )
    cell_rate_exp = Y_cell_meps / W_cell_meps
    strata_priv_gt_pub = int((cell_rate_exp[0] > cell_rate_exp[1]).sum())
    strata_pub_gt_priv = int((cell_rate_exp[1] > cell_rate_exp[0]).sum())

    gap_pt = float(meps_arm.direct_rate[0, 0] - meps_arm.direct_rate[0, 1])
    gap_reps = meps_reps["direct_rate"][:, 0, 0] - meps_reps["direct_rate"][:, 0, 1]
    gap_se = float(gap_reps.std(ddof=1))
    gap_ci95 = [round(float(np.percentile(gap_reps, 2.5)), 2), round(float(np.percentile(gap_reps, 97.5)), 2)]

    meps_groups = summary["meps_2024"]["group_names"]
    meps_outcomes = summary["meps_2024"]["outcomes"]
    meps_table: dict[str, list[dict]] = {}
    for mi, oname in enumerate(meps_outcomes):
        rows = []
        for gi, gname in enumerate(meps_groups):
            dr = float(meps_arm.direct_rate[mi, gi])
            tse_d_fix = float(meps_arm.taylor_se_direct[mi, gi])
            tse_d_full = float(meps_full_tse_dir[mi, gi])
            bse_d = float(meps_arm.boot_se_direct[mi, gi])
            sr = float(meps_arm.indirect_sr[mi, gi])
            tse_s_fix = float(meps_arm.taylor_se_sr[mi, gi])
            tse_s_full = float(meps_full_tse_sr[mi, gi])
            bse_s = float(meps_arm.boot_se_sr[mi, gi])
            dir_r = meps_reps["direct_rate"][:, mi, gi]
            sr_r = meps_reps["indirect_sr"][:, mi, gi]
            rows.append(
                {
                    "group": gname,
                    "weighted_pop_millions": round(float(meps_arm.grp_weight[gi]) / 1e6, 2),
                    "crude": round(float(meps_arm.crude_rate[mi, gi]), 4),
                    "direct_std": round(dr, 4),
                    "fixed_ref_taylor_se_direct": round(tse_d_fix, 4),
                    "full_reest_taylor_se_direct": round(tse_d_full, 4),
                    "boot_se_direct": round(bse_d, 4),
                    "boot_pct95_ci_direct": [
                        round(float(np.percentile(dir_r, 2.5)), 4),
                        round(float(np.percentile(dir_r, 97.5)), 4),
                    ],
                    "normal_ci95_direct": [
                        round(dr - 1.959964 * bse_d, 4),
                        round(dr + 1.959964 * bse_d, 4),
                    ],
                    "indirect_sr": round(sr, 4),
                    "indirect_rate": round(float(meps_arm.indirect_rate[mi, gi]), 4),
                    "fixed_ref_taylor_se_sr": round(tse_s_fix, 4),
                    "full_reest_taylor_se_sr": round(tse_s_full, 4),
                    "boot_se_sr": round(bse_s, 4),
                    "boot_pct95_ci_sr": [
                        round(float(np.percentile(sr_r, 2.5)), 4),
                        round(float(np.percentile(sr_r, 97.5)), 4),
                    ],
                }
            )
        meps_table[oname] = rows

    hrrp_regions = summary["cms_hrrp_fy2026"]["regions"]
    hrrp_reg_rows = []
    for gi, rname in enumerate(hrrp_regions):
        obs_p = float(hrrp_arm.obs_total[0, gi])
        obs_e = float(hrrp_arm.obs_total[1, gi])
        poe = obs_p / obs_e
        poe_reps = hrrp_reps["obs_total"][:, 0, gi] / hrrp_reps["obs_total"][:, 1, gi]
        sr_pred = float(hrrp_arm.indirect_sr[0, gi])
        bse_sr = float(hrrp_arm.boot_se_sr[0, gi])
        sr_reps = hrrp_reps["indirect_sr"][:, 0, gi]
        hrrp_reg_rows.append(
            {
                "region": rname,
                "n_pairs": round(float(hrrp_arm.grp_weight[gi])),
                "crude_pred_pct": round(float(hrrp_arm.crude_rate[0, gi]), 4),
                "direct_std_pred_pct": round(float(hrrp_arm.direct_rate[0, gi]), 4),
                "direct_std_exp_pct": round(float(hrrp_arm.direct_rate[1, gi]), 4),
                "fixed_ref_taylor_se_direct_pred": round(float(hrrp_arm.taylor_se_direct[0, gi]), 4),
                "full_reest_taylor_se_direct_pred": round(float(hrrp_full_tse_dir[0, gi]), 4),
                "pred_over_exp_ratio": round(poe, 4),
                "boot_se_pred_over_exp": round(float(poe_reps.std(ddof=1)), 4),
                "boot_pct95_ci_pred_over_exp": [
                    round(float(np.percentile(poe_reps, 2.5)), 4),
                    round(float(np.percentile(poe_reps, 97.5)), 4),
                ],
                "indirect_sr_pred": round(sr_pred, 4),
                "fixed_ref_taylor_se_sr_pred": round(float(hrrp_arm.taylor_se_sr[0, gi]), 4),
                "full_reest_taylor_se_sr_pred": round(float(hrrp_full_tse_sr[0, gi]), 4),
                "boot_se_sr_pred": round(bse_sr, 4),
                "boot_pct95_ci_sr_pred": [
                    round(float(np.percentile(sr_reps, 2.5)), 4),
                    round(float(np.percentile(sr_reps, 97.5)), 4),
                ],
            }
        )

    v28_segs = summary["cms_hcc_v28_2026"]["segments"]
    v28_seg_rows = []
    for s, code in enumerate(v28_segs):
        cnt = int(v28_arm.seg_counts[s])
        mean = float(v28_arm.seg_score_sums[s]) / cnt
        var = max(0.0, float(v28_arm.seg_score_sq_sums[s]) / cnt - mean * mean)
        v28_seg_rows.append(
            {
                "segment": code,
                "n_profiles": cnt,
                "mean_raf": round(mean, 4),
                "sd_raf": round(float(np.sqrt(var)), 4),
            }
        )

    by_cond_clean = {}
    for meas, st in summary["cms_hrrp_fy2026"]["by_condition"].items():
        by_cond_clean[meas] = {
            "n_hospitals_reported": st["n_hospitals_reported"],
            "n_with_numeric_discharges": st["n_with_numeric_discharges"],
            "pct_with_numeric_discharges": round(
                100.0 * st["n_with_numeric_discharges"] / st["n_hospitals_reported"], 1
            ),
            "mean_err": st["mean_err"],
            "median_err": st["median_err"],
            "pct_err_gt_1": st["pct_err_gt_1"],
            "unweighted_pred_over_exp": st["unweighted_oe_ratio"],
            "discharge_weighted_pred_over_exp": st["discharge_weighted_oe_ratio"],
            "mean_pred_rate_pct": st["mean_pred_rate_pct"],
            "mean_exp_rate_pct": st["mean_exp_rate_pct"],
        }

    return {
        "meps_2024": {
            "analytic_n": summary["meps_2024"]["analytic_n"],
            "dropped_missing_health_only": summary["meps_2024"]["dropped_missing_health_or_region"],
            "weighted_pop_millions": round(summary["meps_2024"]["weighted_population"] / 1e6, 2),
            "se_note": (
                "fixed_ref_taylor_se holds internal reference pi_k and r_k fixed (external-standard "
                "dstdize convention); full_reest_taylor_se and boot_se re-estimate internal "
                "reference shares/rates."
            ),
            "private_vs_public_totexp24": {
                "adjusted_gap_usd": round(gap_pt, 2),
                "paired_boot_se_usd": round(gap_se, 2),
                "paired_boot_pct95_ci_usd": gap_ci95,
                "strata_private_gt_public": strata_priv_gt_pub,
                "strata_public_gt_private": strata_pub_gt_priv,
                "total_strata": int(meps_inp.k),
            },
            "ref_means": {
                meps_outcomes[mi]: round(float(meps_arm.ref_mean[mi]), 4)
                for mi in range(len(meps_outcomes))
            },
            "by_outcome": meps_table,
        },
        "cms_hrrp_fy2026": {
            "err_definition": "Excess Readmission Ratio (ERR) = Predicted Readmission Rate / Expected Readmission Rate (Pred/Exp)",
            "penalty_caveat": (
                "pct_hospitals_any_err_gt_1 counts hospitals with ERR > 1.0 on >=1 condition; "
                "actual CMS HRRP payment penalties compare ERR against dual-eligible peer-group "
                "medians and require >=25 eligible discharges."
            ),
            "reported_pairs": summary["cms_hrrp_fy2026"]["reported_hospital_condition_pairs"],
            "reported_hospitals": summary["cms_hrrp_fy2026"]["reported_unique_hospitals"],
            "hospitals_any_err_gt_1": summary["cms_hrrp_fy2026"]["hospitals_with_any_err_gt_1"],
            "pct_hospitals_any_err_gt_1": summary["cms_hrrp_fy2026"]["pct_hospitals_with_any_err_gt_1"],
            "by_region": hrrp_reg_rows,
            "by_condition": by_cond_clean,
        },
        "cms_hcc_v28_2026_software_parity": {
            "disclaimer": summary["cms_hcc_v28_2026"]["disclaimer"],
            "cc223_rule_applied": (
                "CMS-HCC V28 v3 transform.py:103-114 conditional clearing: CC223 cleared unless "
                "at least one of {CC221, CC222, CC224, CC225, CC226} is present."
            ),
            "profile_666_cna_isolated_cc223_score": round(float(v28_arm.scores[665]), 4),
            "n_profiles": int(v28_arm.n_profiles),
            "total_active_hccs": int(v28_arm.total_active_hccs),
            "total_suppressed_hccs": int(v28_arm.total_suppressed_hccs),
            "suppression_rate_pct": round(
                100.0
                * int(v28_arm.total_suppressed_hccs)
                / (int(v28_arm.total_active_hccs) + int(v28_arm.total_suppressed_hccs)),
                2,
            ),
            "by_segment": v28_seg_rows,
        },
    }


def main() -> int:
    summary = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory(prefix="riskadjust_bench_") as td:
        tmp_dir = pathlib.Path(td)
        meps_res = benchmark_workload("meps2024", MEPS_IN, mode=1, tmp_dir=tmp_dir)
        hrrp_res = benchmark_workload("hrrp_fy2026", HRRP_IN, mode=1, tmp_dir=tmp_dir)
        v28_res = benchmark_workload("cms_v28_1m", V28_IN, mode=2, tmp_dir=tmp_dir)
        empirical = build_empirical_tables(summary, tmp_dir)

    disasm = subprocess.run(
        ["otool", "-tvj", str(ARM64_BIN)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    insn_lines = [ln for ln in disasm.splitlines() if re.match(r"^[0-9a-f]{16}\s", ln)]
    neon_lines = [ln for ln in insn_lines if re.search(r"\.(2d|16b|4s)\b", ln)]
    eor16b_lines = [ln for ln in neon_lines if "\teor.16b\t" in ln]
    neon_arith_ops = len(neon_lines) - len(eor16b_lines)

    payload = {
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hardware": {
            "cpu": cpu_brand(),
            "arch": platform.machine(),
            "os": f"macOS {platform.mac_ver()[0]}",
            "python": platform.python_version(),
        },
        "binaries": {
            "arm64": {
                "path": "dist/riskadjust_arm64",
                "bytes": ARM64_BIN.stat().st_size,
                "sha256": sha256_file(ARM64_BIN),
                "total_instructions": len(insn_lines),
                "neon_vector_instructions": len(neon_lines),
                "neon_arithmetic_and_bit_ops": neon_arith_ops,
                "neon_zero_clears_eor16b": len(eor16b_lines),
                "macho_dylib_note": (
                    "Zero imported symbols (nm -u empty, LC_SYMTAB=0); Mach-O carries minimal "
                    "LC_LOAD_DYLIB /usr/lib/libSystem.B.dylib required by macOS dyld."
                ),
            },
            "neon_c": {
                "path": "build/riskadjust_c_simd",
                "bytes": NEON_C_BIN.stat().st_size,
                "sha256": sha256_file(NEON_C_BIN),
                "flags": "clang -O3 -mcpu=native (algorithm-matched NEON intrinsics)",
            },
            "scalar_c": {
                "path": "build/riskadjust_c",
                "bytes": SCALAR_C_BIN.stat().st_size,
                "sha256": sha256_file(SCALAR_C_BIN),
                "flags": "clang -O3 -fno-tree-vectorize -fno-slp-vectorize",
            },
        },
        "workloads": {
            "meps2024_direct_indirect_boot2000": meps_res,
            "cms_hrrp_fy2026_boot2000": hrrp_res,
            "cms_hcc_v28_1m_parity": v28_res,
        },
        "empirical": empirical,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote benchmark receipts to {OUT_JSON}")
    for wk, wd in payload["workloads"].items():
        cm = wd["compute_ms"]
        sp = wd["speedups"]
        print(
            f"  {wk:36s}: ARM64={cm['arm64']['median_ms']:6.2f} ms | "
            f"Matched NEON-C={cm['neon_c']['median_ms']:6.2f} ms ({sp['arm64_vs_neon_c']:.2f}x) | "
            f"Scalar-C={cm['scalar_c']['median_ms']:6.2f} ms ({sp['arm64_vs_scalar_c']:.2f}x)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
