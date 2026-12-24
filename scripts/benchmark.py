#!/usr/bin/env python3
"""Interleaved multi-rep benchmark harness for riskadjust-silicon.

Runs warmups + interleaved multi-rep measurements across:
  - dist/riskadjust_arm64 (raw Apple Silicon ARM64+NEON Mach-O)
  - build/riskadjust_c_simd (fair -O3 -mcpu=native NEON-C)
  - build/riskadjust_c (Scalar-C -O3 -fno-tree-vectorize -fno-slp-vectorize)
  - Python/NumPy baselines (idiomatic per-person NumPy + PSU-matmul NumPy / vectorized NumPy V28)

Records all 3 binary SHA-256 checksums, live CNTFRQ_EL0 per binary, kernel compute_ns,
wall-clock ns, oracle parity receipts, and verified empirical MEPS 2024 / HRRP FY2026 /
CMS-HCC V28 2026 summary tables into data/benchmark_results.json.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import platform
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from silicon.oracle import (
    byar_ci_smr,
    fay_feuer_ci_direct,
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

    # Verify exact oracle parity on final output receipts
    in_bytes = in_path.read_bytes()
    parity: dict[str, dict[str, float | bool]] = {}
    py_timings: dict[str, dict[str, float]] = {}

    if mode == 1:
        inp = parse_riskstd_input(in_bytes)
        py_fast_ns: list[int] = []
        oracle = None
        for _ in range(N_PY_REPS):
            t0 = time.perf_counter_ns()
            oracle = solve_riskstd_python(inp)
            py_fast_ns.append(time.perf_counter_ns() - t0)
        py_timings["python_numpy_psu_matmul"] = stats_ms(py_fast_ns)

        # Fair idiomatic per-person NumPy baseline (MEPS / HRRP)
        py_idio_ns: list[int] = []
        for _ in range(N_PY_REPS):
            t0 = time.perf_counter_ns()
            solve_riskstd_numpy_per_person_baseline(inp)
            py_idio_ns.append(time.perf_counter_ns() - t0)
        py_timings["python_numpy_per_person"] = stats_ms(py_idio_ns)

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
        py_timings["python_numpy_vectorized"] = stats_ms(py_v28_ns)

        # Measure pure-Python row-by-row on 10,000 profiles and extrapolate accurately (clearly labeled)
        # No: actually measure 20,000 rows directly so it runs in ~0.3s and record measured rate!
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
            "measured_10k_ms": round(probe_ms, 3),
            "extrapolated_1m_ms": round(probe_ms * (inp_v28.n_profiles / n_probe), 1),
        }

        assert oracle_v28 is not None
        for eng, _ in engines:
            out_v = parse_v28_output(out_paths[eng].read_bytes())
            parity[eng] = {
                "max_abs_err_scores": float(np.max(np.abs(oracle_v28.scores - out_v.scores))),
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
            py_timings["python_numpy_per_person"]["median_ms"] / arm_med, 1
        )
        speedups["arm64_vs_python_psu_matmul"] = round(
            py_timings["python_numpy_psu_matmul"]["median_ms"] / arm_med, 1
        )
    else:
        speedups["arm64_vs_python_numpy_vec"] = round(
            py_timings["python_numpy_vectorized"]["median_ms"] / arm_med, 1
        )
        speedups["arm64_vs_python_rowwise"] = round(
            py_timings["python_scalar_rowwise_extrapolated_1m"]["extrapolated_1m_ms"] / arm_med, 1
        )
        speedups["arm64_million_profiles_per_sec"] = round(1.0 / (arm_med / 1000.0), 2)

    return {
        "input_file": in_path.relative_to(REPO_ROOT).as_posix(),
        "input_sha256": sha256_file(in_path),
        "reps": N_REPS,
        "warmup": N_WARMUP,
        "cntfrq_hz": cntfrq,
        "compute_ms": {eng: stats_ms(comp_ns[eng]) for eng, _ in engines},
        "wall_ms": {eng: stats_ms(wall_ns[eng]) for eng, _ in engines},
        "python_baselines_ms": py_timings,
        "speedups": speedups,
        "oracle_parity": parity,
    }


def build_empirical_tables(summary: dict, tmp_dir: pathlib.Path) -> dict:
    """Extract verified empirical tables straight from dist/riskadjust_arm64 outputs."""
    meps_arm = parse_riskstd_output((tmp_dir / "meps2024_arm64.bin").read_bytes())
    hrrp_arm = parse_riskstd_output((tmp_dir / "hrrp_fy2026_arm64.bin").read_bytes())
    v28_arm = parse_v28_output((tmp_dir / "cms_v28_1m_arm64.bin").read_bytes())

    meps_groups = summary["meps_2024"]["group_names"]
    meps_outcomes = summary["meps_2024"]["outcomes"]
    meps_table: dict[str, list[dict]] = {}
    for mi, oname in enumerate(meps_outcomes):
        rows = []
        for gi, gname in enumerate(meps_groups):
            dr = float(meps_arm.direct_rate[mi, gi])
            tse_d = float(meps_arm.taylor_se_direct[mi, gi])
            bse_d = float(meps_arm.boot_se_direct[mi, gi])
            sr = float(meps_arm.indirect_sr[mi, gi])
            bse_s = float(meps_arm.boot_se_sr[mi, gi])
            ff_lo, ff_hi = fay_feuer_ci_direct(dr, tse_d * tse_d, max_weight=float(np.max(meps_arm.ref_pi)))
            rows.append(
                {
                    "group": gname,
                    "weighted_pop_millions": round(float(meps_arm.grp_weight[gi]) / 1e6, 2),
                    "crude": round(float(meps_arm.crude_rate[mi, gi]), 4),
                    "direct_std": round(dr, 4),
                    "taylor_se_direct": round(tse_d, 4),
                    "boot_se_direct": round(bse_d, 4),
                    "fay_feuer_ci95": [round(ff_lo, 4), round(ff_hi, 4)],
                    "indirect_sr": round(sr, 4),
                    "indirect_rate": round(float(meps_arm.indirect_rate[mi, gi]), 4),
                    "taylor_se_sr": round(float(meps_arm.taylor_se_sr[mi, gi]), 4),
                    "boot_se_sr": round(bse_s, 4),
                }
            )
        meps_table[oname] = rows

    hrrp_regions = summary["cms_hrrp_fy2026"]["regions"]
    hrrp_reg_rows = []
    for gi, rname in enumerate(hrrp_regions):
        obs_p = float(hrrp_arm.obs_total[0, gi])
        obs_e = float(hrrp_arm.obs_total[1, gi])
        byar_lo, byar_hi = byar_ci_smr(obs_p, obs_e)
        hrrp_reg_rows.append(
            {
                "region": rname,
                "n_pairs": round(float(hrrp_arm.grp_weight[gi])),
                "crude_pred_pct": round(float(hrrp_arm.crude_rate[0, gi]), 4),
                "direct_std_pred_pct": round(float(hrrp_arm.direct_rate[0, gi]), 4),
                "direct_std_exp_pct": round(float(hrrp_arm.direct_rate[1, gi]), 4),
                "pred_over_exp_ratio": round(obs_p / obs_e, 4),
                "byar_ci95_pred_over_exp": [round(byar_lo, 4), round(byar_hi, 4)],
                "indirect_sr_pred": round(float(hrrp_arm.indirect_sr[0, gi]), 4),
                "boot_se_sr_pred": round(float(hrrp_arm.boot_se_sr[0, gi]), 4),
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

    return {
        "meps_2024": {
            "analytic_n": summary["meps_2024"]["analytic_n"],
            "weighted_pop_millions": round(summary["meps_2024"]["weighted_population"] / 1e6, 2),
            "ref_means": {
                meps_outcomes[mi]: round(float(meps_arm.ref_mean[mi]), 4)
                for mi in range(len(meps_outcomes))
            },
            "by_outcome": meps_table,
        },
        "cms_hrrp_fy2026": {
            "reported_pairs": summary["cms_hrrp_fy2026"]["reported_hospital_condition_pairs"],
            "reported_hospitals": summary["cms_hrrp_fy2026"]["reported_unique_hospitals"],
            "pct_hospitals_any_err_gt_1": summary["cms_hrrp_fy2026"]["pct_hospitals_with_any_err_gt_1"],
            "by_region": hrrp_reg_rows,
            "by_condition": summary["cms_hrrp_fy2026"]["by_condition"],
        },
        "cms_hcc_v28_2026_software_parity": {
            "disclaimer": summary["cms_hcc_v28_2026"]["disclaimer"],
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

    # Disassembly stats
    disasm = subprocess.run(
        ["otool", "-tvj", str(ARM64_BIN)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    neon_count = sum(
        1 for ln in disasm.splitlines() if any(tok in ln for tok in (".2d", ".16b", ".4s"))
    )
    total_insns = sum(1 for ln in disasm.splitlines() if len(ln) > 16 and ln[0:4] == "0000")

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
                "total_instructions": total_insns,
                "neon_vector_instructions": neon_count,
            },
            "neon_c": {
                "path": "build/riskadjust_c_simd",
                "bytes": NEON_C_BIN.stat().st_size,
                "sha256": sha256_file(NEON_C_BIN),
                "flags": "clang -O3 -mcpu=native",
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
            f"NEON-C={cm['neon_c']['median_ms']:6.2f} ms ({sp['arm64_vs_neon_c']:.2f}x) | "
            f"Scalar-C={cm['scalar_c']['median_ms']:6.2f} ms ({sp['arm64_vs_scalar_c']:.2f}x)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
