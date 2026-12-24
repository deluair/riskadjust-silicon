#!/usr/bin/env python3
"""Generate dark-mode benchmark/empirical figure and clean hero banner from benchmark_results.json.

Every single plotted metric, count, and annotation is read directly from data/benchmark_results.json.
"""

from __future__ import annotations

import json
import pathlib

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

matplotlib.use("Agg")

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
BENCH_JSON = REPO_ROOT / "data" / "benchmark_results.json"
CHART_PATH = REPO_ROOT / "assets" / "riskadjust_benchmark.png"
HEADER_PATH = REPO_ROOT / "assets" / "header.jpg"

BG = "#0B0F17"
PANEL = "#121826"
GRID = "#222B3E"
TEXT = "#E6EDF7"
MUTED = "#94A3B8"
CYAN = "#22D3EE"
EMERALD = "#34D399"
AMBER = "#FBBF24"
ROSE = "#FB7185"
INDIGO = "#818CF8"
TEAL = "#2DD4BF"


def make_benchmark_chart(data: dict) -> None:
    w_meps = data["workloads"]["meps2024_direct_indirect_boot2000"]
    w_hrrp = data["workloads"]["cms_hrrp_fy2026_boot2000"]
    w_v28 = data["workloads"]["cms_hcc_v28_1m_parity"]
    emp_meps_meta = data["empirical"]["meps_2024"]
    emp_meps = emp_meps_meta["by_outcome"]["TOTEXP24"]
    emp_hrrp_meta = data["empirical"]["cms_hrrp_fy2026"]
    emp_hrrp = emp_hrrp_meta["by_condition"]
    v28_meta = data["empirical"]["cms_hcc_v28_2026_software_parity"]

    plt.rcParams.update(
        {
            "figure.facecolor": BG,
            "axes.facecolor": PANEL,
            "axes.edgecolor": GRID,
            "axes.labelcolor": TEXT,
            "xtick.color": TEXT,
            "ytick.color": TEXT,
            "text.color": TEXT,
            "font.family": "DejaVu Sans",
        }
    )

    fig = plt.figure(figsize=(16.0, 10.0), dpi=180)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], hspace=0.44, wspace=0.26)

    # Panel A (top-left): Median Kernel Latency Comparison (log scale), showing BOTH NumPy baselines
    ax1 = fig.add_subplot(gs[0, 0])
    labels = [
        f"MEPS 2024\n(N={emp_meps_meta['analytic_n']:,}, B=2,000)",
        f"CMS FY26 HRRP\n(N={emp_hrrp_meta['reported_pairs']:,}, B=2,000)",
        f"CMS-HCC V28\n({v28_meta['n_profiles']:,} Profiles)",
    ]
    x = np.arange(len(labels))
    width = 0.165
    arm_vals = [
        w_meps["compute_ms"]["arm64"]["median_ms"],
        w_hrrp["compute_ms"]["arm64"]["median_ms"],
        w_v28["compute_ms"]["arm64"]["median_ms"],
    ]
    neon_vals = [
        w_meps["compute_ms"]["neon_c"]["median_ms"],
        w_hrrp["compute_ms"]["neon_c"]["median_ms"],
        w_v28["compute_ms"]["neon_c"]["median_ms"],
    ]
    scal_vals = [
        w_meps["compute_ms"]["scalar_c"]["median_ms"],
        w_hrrp["compute_ms"]["scalar_c"]["median_ms"],
        w_v28["compute_ms"]["scalar_c"]["median_ms"],
    ]
    py_fast_vals = [
        w_meps["python_baselines_ms"]["python_numpy_psu_matmul"]["median_ms"],
        w_hrrp["python_baselines_ms"]["python_numpy_psu_matmul"]["median_ms"],
        w_v28["python_baselines_ms"]["python_numpy_vectorized"]["median_ms"],
    ]
    py_idio_vals = [
        w_meps["python_baselines_ms"]["python_numpy_per_person"]["median_ms"],
        w_hrrp["python_baselines_ms"]["python_numpy_per_person"]["median_ms"],
        w_v28["python_baselines_ms"]["python_scalar_rowwise_extrapolated_1m"]["extrapolated_1m_ms"],
    ]

    b1 = ax1.bar(x - 2.0 * width, arm_vals, width, label="Raw ARM64+NEON Mach-O", color=CYAN)
    b2 = ax1.bar(x - 1.0 * width, neon_vals, width, label="Matched NEON-C (-O3)", color=INDIGO)
    b3 = ax1.bar(x + 0.0 * width, scal_vals, width, label="Scalar-C (-O3 no-vec)", color=AMBER)
    b4 = ax1.bar(x + 1.0 * width, py_fast_vals, width, label="NumPy (PSU matmul / vec, 3r)", color=TEAL)
    b5 = ax1.bar(x + 2.0 * width, py_idio_vals, width, label="NumPy per-person / py row* (3r)", color=ROSE)

    ax1.set_yscale("log")
    ax1.set_ylabel("Median Compute Latency (ms, log scale)", fontsize=10, fontweight="bold")
    n_reps = w_meps["reps"]
    ax1.set_title(
        f"A. Controlled Kernel Compute Time ({n_reps} Interleaved Native Reps; Pre-Touched)",
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.8)
    ax1.grid(axis="y", color=GRID, linestyle="--", alpha=0.7)
    ax1.set_axisbelow(True)
    ax1.legend(loc="upper left", fontsize=7.2, facecolor=BG, edgecolor=GRID, ncol=2)
    ax1.set_ylim(1, max(py_idio_vals) * 8.0)

    for bars in (b1, b2, b3, b4, b5):
        for bar in bars:
            h = bar.get_height()
            txt = f"{h:.1f}" if h < 100 else f"{h:,.0f}"
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                h * 1.15,
                txt,
                ha="center",
                va="bottom",
                fontsize=6.4,
                color=TEXT,
                fontweight="bold" if bars is b1 else "normal",
            )
    ax1.text(
        0.50,
        -0.21,
        "*V28 row-wise Python extrapolated from 10,000 measured profiles; Python baselines use 3 reps.",
        transform=ax1.transAxes,
        ha="center",
        va="top",
        fontsize=7.3,
        color=MUTED,
    )

    # Panel B (top-right): Controlled Speedup Multipliers vs Matched NEON-C, Scalar-C, and BOTH NumPy baselines
    ax2 = fig.add_subplot(gs[0, 1])
    sp_labels = [
        "MEPS vs Matched NEON-C",
        "HRRP vs Matched NEON-C",
        "V28 1M vs Matched NEON-C",
        "MEPS vs Scalar-C",
        "HRRP vs Scalar-C",
        "V28 1M vs Scalar-C",
        "MEPS vs NumPy (PSU matmul)",
        "MEPS vs NumPy (per-person)",
        "HRRP vs NumPy (PSU matmul)",
        "V28 1M vs NumPy (vec)",
    ]
    sp_vals = [
        w_meps["speedups"]["arm64_vs_neon_c"],
        w_hrrp["speedups"]["arm64_vs_neon_c"],
        w_v28["speedups"]["arm64_vs_neon_c"],
        w_meps["speedups"]["arm64_vs_scalar_c"],
        w_hrrp["speedups"]["arm64_vs_scalar_c"],
        w_v28["speedups"]["arm64_vs_scalar_c"],
        w_meps["speedups"]["arm64_vs_python_psu_matmul"],
        w_meps["speedups"]["arm64_vs_python_per_person"],
        w_hrrp["speedups"]["arm64_vs_python_psu_matmul"],
        w_v28["speedups"]["arm64_vs_python_numpy_vec"],
    ]
    sp_colors = [CYAN, CYAN, CYAN, AMBER, AMBER, AMBER, TEAL, EMERALD, TEAL, EMERALD]
    y_pos = np.arange(len(sp_labels))
    bars_sp = ax2.barh(y_pos, sp_vals, color=sp_colors, height=0.68)
    ax2.set_xscale("log")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(sp_labels, fontsize=8.0)
    ax2.invert_yaxis()
    ax2.axvline(1.0, color=MUTED, linestyle=":", linewidth=1.2)
    ax2.set_xlabel("Controlled Speedup Factor (x faster, log scale)", fontsize=10, fontweight="bold")
    ax2.set_title("B. Raw ARM64+NEON vs Matched NEON-C, Scalar-C & NumPy", fontsize=11, fontweight="bold", pad=10)
    ax2.grid(axis="x", color=GRID, linestyle="--", alpha=0.7)
    ax2.set_axisbelow(True)
    ax2.set_xlim(0.7, max(sp_vals) * 2.8)
    for bar, val in zip(bars_sp, sp_vals, strict=True):
        ax2.text(
            val * 1.10,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.2f}x" if val < 10 else f"{val:.1f}x",
            va="center",
            ha="left",
            fontsize=8.2,
            fontweight="bold",
            color=TEXT,
        )

    # Panel C (bottom-left): MEPS 2024 Crude vs Direct Case-Mix Standardized TOTEXP24 (100% JSON-driven!)
    ax3 = fig.add_subplot(gs[1, 0])
    sel_groups = emp_meps[:8]
    short_names = [
        r["group"]
        .replace("INS: ", "")
        .replace("POV: ", "")
        .replace("Poor/Negative (<100% FPL)", "Poor (<100%)")
        .replace("Near Poor (100-124% FPL)", "Near Poor")
        .replace("Low Income (125-199% FPL)", "Low Income")
        .replace("Middle Income (200-399% FPL)", "Middle Inc")
        .replace("High Income (>=400% FPL)", "High (>=400%)")
        for r in sel_groups
    ]
    crude_v = [r["crude"] for r in sel_groups]
    dir_v = [r["direct_std"] for r in sel_groups]
    ci_lo = [r["direct_std"] - r["boot_pct95_ci_direct"][0] for r in sel_groups]
    ci_hi = [r["boot_pct95_ci_direct"][1] - r["direct_std"] for r in sel_groups]
    xg = np.arange(len(short_names))
    w3 = 0.36
    ax3.bar(xg - w3 / 2, crude_v, w3, label="Crude Weighted Mean ($)", color=MUTED, alpha=0.72)
    ax3.bar(
        xg + w3 / 2,
        dir_v,
        w3,
        yerr=[ci_lo, ci_hi],
        capsize=3,
        error_kw={"ecolor": TEXT, "elinewidth": 1.0},
        label="Direct Case-Mix Standardized (95% Rao-Wu Pct CI)",
        color=CYAN,
    )
    ax3.set_xticks(xg)
    ax3.set_xticklabels(short_names, rotation=24, ha="right", fontsize=8.3)
    ax3.set_ylabel("Annual Healthcare Expenditure ($)", fontsize=10, fontweight="bold")
    ax3.set_title(
        f"C. AHRQ MEPS 2024 (N={emp_meps_meta['analytic_n']:,}): Crude vs Case-Mix Standardized",
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax3.grid(axis="y", color=GRID, linestyle="--", alpha=0.7)
    ax3.set_axisbelow(True)
    ax3.legend(loc="upper right", fontsize=7.4, facecolor=BG, edgecolor=GRID)

    gap_info = emp_meps_meta["private_vs_public_totexp24"]
    priv_r, pub_r = sel_groups[0], sel_groups[1]
    ax3.annotate(
        f"Standardization reversal ({gap_info['strata_private_gt_public']}/{gap_info['total_strata']} strata):\n"
        f"Crude: Pub USD {pub_r['crude']:,.0f} > Priv USD {priv_r['crude']:,.0f}\n"
        f"Std: Priv USD {priv_r['direct_std']:,.0f} > Pub USD {pub_r['direct_std']:,.0f}\n"
        f"Gap USD {gap_info['adjusted_gap_usd']:,.0f} "
        f"(95% CI [{gap_info['paired_boot_pct95_ci_usd'][0]:,.0f}, {gap_info['paired_boot_pct95_ci_usd'][1]:,.0f}])",
        xy=(1.18, dir_v[1] + ci_hi[1] + 150),
        xytext=(-0.42, 11100),
        fontsize=7.1,
        color=AMBER,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": AMBER, "lw": 1.2},
    )
    ax3.set_ylim(0, 15600)

    # Panel D (bottom-right): CMS FY 2026 HRRP Hospitals with ERR > 1.0 (Pred/Exp)
    ax4 = fig.add_subplot(gs[1, 1])
    cond_keys = [
        ("READM-30-AMI-HRRP", "AMI"),
        ("READM-30-CABG-HRRP", "CABG"),
        ("READM-30-COPD-HRRP", "COPD"),
        ("READM-30-HF-HRRP", "Heart Failure"),
        ("READM-30-HIP-KNEE-HRRP", "Hip/Knee*"),
        ("READM-30-PN-HRRP", "Pneumonia"),
    ]
    c_labels = [lbl for _, lbl in cond_keys]
    pct_gt1 = [emp_hrrp[k]["pct_err_gt_1"] for k, _ in cond_keys]
    dw_poe = [emp_hrrp[k]["discharge_weighted_pred_over_exp"] for k, _ in cond_keys]
    xc = np.arange(len(c_labels))
    bars4 = ax4.bar(xc, pct_gt1, width=0.55, color=EMERALD, alpha=0.88, label="% Hospitals with ERR > 1.0")
    ax4.set_xticks(xc)
    ax4.set_xticklabels(c_labels, fontsize=8.8)
    ax4.set_ylabel("% Reporting Hospitals with ERR > 1.0", fontsize=10, fontweight="bold")
    ax4.set_ylim(0, 66)
    ax4.grid(axis="y", color=GRID, linestyle="--", alpha=0.7)
    ax4.set_axisbelow(True)
    ax4.set_title(
        f"D. CMS FY26 HRRP ({emp_hrrp_meta['reported_pairs']:,} Pairs, "
        f"{emp_hrrp_meta['reported_hospitals']:,} Hosps): ERR > 1.0 (Pred/Exp)",
        fontsize=10.8,
        fontweight="bold",
        pad=10,
    )
    for bar, p_val, poe_val in zip(bars4, pct_gt1, dw_poe, strict=True):
        ax4.text(
            bar.get_x() + bar.get_width() / 2,
            p_val + 1.2,
            f"{p_val:.1f}%\n(P/E={poe_val:.3f})",
            ha="center",
            va="bottom",
            fontsize=7.6,
            color=TEXT,
        )
    hk = emp_hrrp["READM-30-HIP-KNEE-HRRP"]
    ax4.text(
        0.50,
        -0.19,
        f"Note: ERR > 1.0 is NOT CMS penalty incidence (peer-group median rule). "
        f"*Hip/Knee discharges reported by {hk['n_with_numeric_discharges']}/{hk['n_hospitals_reported']} "
        f"({hk['pct_with_numeric_discharges']}%) hosps.",
        transform=ax4.transAxes,
        ha="center",
        va="top",
        fontsize=7.2,
        color=MUTED,
    )

    cpu = data["hardware"]["cpu"]
    b_arm = data["binaries"]["arm64"]
    v28_mps = w_v28["speedups"]["arm64_million_profiles_per_sec"]
    fig.suptitle(
        f"riskadjust-silicon | Raw ARM64+NEON Mach-O ({b_arm['bytes']:,} B, "
        f"{b_arm['neon_vector_instructions']} NEON ops: {b_arm['neon_arithmetic_and_bit_ops']} arith + "
        f"{b_arm['neon_zero_clears_eor16b']} clears) on {cpu} | {v28_mps:.1f}M V28/s",
        fontsize=12.5,
        fontweight="bold",
        color=TEXT,
        y=0.975,
    )
    CHART_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(CHART_PATH, dpi=180, facecolor=BG, bbox_inches="tight")
    plt.close(fig)


def make_header_banner(data: dict) -> None:
    w, h = 1400, 420
    img = Image.new("RGB", (w, h), (11, 15, 23))
    draw = ImageDraw.Draw(img)

    for x in range(0, w, 40):
        draw.line([(x, 0), (x, h)], fill=(19, 26, 40), width=1)
    for y in range(0, h, 40):
        draw.line([(0, y), (w, y)], fill=(19, 26, 40), width=1)

    for x in range(w):
        t = x / max(w - 1, 1)
        r = int(34 * (1 - t) + 52 * t)
        g = int(211 * (1 - t) + 211 * t)
        b = int(238 * (1 - t) + 153 * t)
        draw.line([(x, 0), (x, 7)], fill=(r, g, b))

    def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
        candidates = (
            [
                "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
                "/System/Library/Fonts/Helvetica.ttc",
            ]
            if bold
            else [
                "/System/Library/Fonts/Supplemental/Arial.ttf",
                "/System/Library/Fonts/Helvetica.ttc",
            ]
        )
        for p in candidates:
            if pathlib.Path(p).exists():
                return ImageFont.truetype(p, size)
        return ImageFont.load_default()

    f_title = load_font(56, bold=True)
    f_sub = load_font(22, bold=False)
    f_kpi = load_font(31, bold=True)
    f_lbl = load_font(14, bold=False)

    draw.text((64, 52), "riskadjust-silicon", font=f_title, fill=(230, 237, 247))
    draw.text(
        (64, 126),
        "Raw Apple Silicon ARM64+NEON Healthcare Case-Mix Standardization & Official CMS-HCC V28 v3 Engine",
        font=f_sub,
        fill=(148, 163, 184),
    )

    w_meps = data["workloads"]["meps2024_direct_indirect_boot2000"]
    w_hrrp = data["workloads"]["cms_hrrp_fy2026_boot2000"]
    w_v28 = data["workloads"]["cms_hcc_v28_1m_parity"]
    b_arm = data["binaries"]["arm64"]

    cards = [
        (
            f"{b_arm['bytes']:,} B",
            f"0-import Mach-O ({b_arm['neon_vector_instructions']} NEON)",
            f"{b_arm['neon_arithmetic_and_bit_ops']} arith/bit + {b_arm['neon_zero_clears_eor16b']} clears",
            (34, 211, 238),
        ),
        (
            f"{w_meps['speedups']['arm64_vs_scalar_c']:.2f}x / {w_meps['speedups']['arm64_vs_python_psu_matmul']:.1f}x",
            "MEPS vs Scalar-C / PSU NumPy",
            f"{w_meps['speedups']['arm64_vs_neon_c']:.2f}x vs Matched NEON-C",
            (52, 211, 153),
        ),
        (
            f"{w_hrrp['speedups']['arm64_vs_scalar_c']:.2f}x / {w_hrrp['speedups']['arm64_vs_python_psu_matmul']:.0f}x",
            "HRRP vs Scalar-C / PSU NumPy",
            f"{w_hrrp['speedups']['arm64_vs_neon_c']:.2f}x vs Matched NEON-C",
            (251, 191, 36),
        ),
        (
            f"{w_v28['speedups']['arm64_million_profiles_per_sec']:.1f}M / sec",
            "CMS-HCC V28 v3 (1M profiles)",
            f"{w_v28['speedups']['arm64_vs_neon_c']:.2f}x vs Matched NEON-C",
            (129, 140, 248),
        ),
    ]

    f_sub2 = load_font(13, bold=False)
    card_w = 298
    gap = 26
    x0 = 64
    y0 = 206
    card_h = 156
    for idx, (val, lbl, lbl2, accent) in enumerate(cards):
        cx = x0 + idx * (card_w + gap)
        draw.rounded_rectangle(
            [cx, y0, cx + card_w, y0 + card_h],
            radius=12,
            fill=(18, 24, 38),
            outline=(34, 43, 62),
            width=2,
        )
        draw.rectangle([cx, y0, cx + card_w, y0 + 5], fill=accent)
        draw.text((cx + 18, y0 + 30), val, font=f_kpi, fill=accent)
        draw.text((cx + 18, y0 + 88), lbl, font=f_lbl, fill=(226, 232, 240))
        draw.text((cx + 18, y0 + 114), lbl2, font=f_sub2, fill=(148, 163, 184))

    HEADER_PATH.parent.mkdir(parents=True, exist_ok=True)
    img.save(HEADER_PATH, format="JPEG", quality=94)


def main() -> int:
    data = json.loads(BENCH_JSON.read_text(encoding="utf-8"))
    make_benchmark_chart(data)
    make_header_banner(data)
    print(f"Generated {CHART_PATH} ({CHART_PATH.stat().st_size:,} B)")
    print(f"Generated {HEADER_PATH} ({HEADER_PATH.stat().st_size:,} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
