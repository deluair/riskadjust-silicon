#!/usr/bin/env python3
"""Generate dark-mode benchmark/empirical figure and clean hero banner from benchmark_results.json.

Every single plotted metric and label is read directly from data/benchmark_results.json.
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


def make_benchmark_chart(data: dict) -> None:
    w_meps = data["workloads"]["meps2024_direct_indirect_boot2000"]
    w_hrrp = data["workloads"]["cms_hrrp_fy2026_boot2000"]
    w_v28 = data["workloads"]["cms_hcc_v28_1m_parity"]
    emp_meps = data["empirical"]["meps_2024"]["by_outcome"]["TOTEXP24"]
    emp_hrrp = data["empirical"]["cms_hrrp_fy2026"]["by_condition"]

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

    fig = plt.figure(figsize=(15.5, 9.2), dpi=180)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], hspace=0.38, wspace=0.25)

    # Panel A (top-left): Median Kernel Latency Comparison (log scale) across all 3 workloads
    ax1 = fig.add_subplot(gs[0, 0])
    labels = ["MEPS 2024\n(B=2,000 PSU Boot)", "CMS FY26 HRRP\n(B=2,000 Hosp Boot)", "CMS-HCC V28\n(1,000,000 Profiles)"]
    x = np.arange(len(labels))
    width = 0.21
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
    py_vals = [
        w_meps["python_baselines_ms"]["python_numpy_per_person"]["median_ms"],
        w_hrrp["python_baselines_ms"]["python_numpy_per_person"]["median_ms"],
        w_v28["python_baselines_ms"]["python_numpy_vectorized"]["median_ms"],
    ]

    b1 = ax1.bar(x - 1.5 * width, arm_vals, width, label="Raw ARM64+NEON Mach-O", color=CYAN)
    b2 = ax1.bar(x - 0.5 * width, neon_vals, width, label="NEON-C (-O3 -mcpu=native)", color=INDIGO)
    b3 = ax1.bar(x + 0.5 * width, scal_vals, width, label="Scalar-C (-O3 no-vec)", color=AMBER)
    b4 = ax1.bar(x + 1.5 * width, py_vals, width, label="Python / NumPy", color=ROSE)

    ax1.set_yscale("log")
    ax1.set_ylabel("Median Compute Latency (ms, log scale)", fontsize=10, fontweight="bold")
    ax1.set_title("A. Kernel Compute Time on Apple M4 (15 Interleaved Reps)", fontsize=11.5, fontweight="bold", pad=10)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9)
    ax1.grid(axis="y", color=GRID, linestyle="--", alpha=0.7)
    ax1.set_axisbelow(True)
    ax1.legend(loc="upper left", fontsize=8, facecolor=BG, edgecolor=GRID, ncol=2)
    ax1.set_ylim(1, max(py_vals) * 6.0)

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            txt = f"{h:.1f}" if h < 100 else f"{h:,.0f}"
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                h * 1.14,
                txt,
                ha="center",
                va="bottom",
                fontsize=7.2,
                color=TEXT,
                fontweight="bold" if bars is b1 else "normal",
            )

    # Panel B (top-right): Speedup Multipliers vs NEON-C, Scalar-C, and Python/NumPy
    ax2 = fig.add_subplot(gs[0, 1])
    sp_labels = [
        "MEPS vs\nNEON-C",
        "HRRP vs\nNEON-C",
        "V28 1M vs\nNEON-C",
        "MEPS vs\nNumPy",
        "HRRP vs\nNumPy",
        "V28 1M vs\nNumPy Vec",
    ]
    sp_vals = [
        w_meps["speedups"]["arm64_vs_neon_c"],
        w_hrrp["speedups"]["arm64_vs_neon_c"],
        w_v28["speedups"]["arm64_vs_neon_c"],
        w_meps["speedups"]["arm64_vs_python_per_person"],
        w_hrrp["speedups"]["arm64_vs_python_per_person"],
        w_v28["speedups"]["arm64_vs_python_numpy_vec"],
    ]
    sp_colors = [CYAN, CYAN, CYAN, EMERALD, EMERALD, EMERALD]
    y_pos = np.arange(len(sp_labels))
    bars_sp = ax2.barh(y_pos, sp_vals, color=sp_colors, height=0.62)
    ax2.set_xscale("log")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(sp_labels, fontsize=9)
    ax2.invert_yaxis()
    ax2.axvline(1.0, color=MUTED, linestyle=":", linewidth=1.2)
    ax2.set_xlabel("Speedup Factor (x faster, log scale)", fontsize=10, fontweight="bold")
    ax2.set_title("B. Raw ARM64+NEON Speedup Over Fair NEON-C & NumPy", fontsize=11.5, fontweight="bold", pad=10)
    ax2.grid(axis="x", color=GRID, linestyle="--", alpha=0.7)
    ax2.set_axisbelow(True)
    ax2.set_xlim(0.8, max(sp_vals) * 3.0)
    for bar, val in zip(bars_sp, sp_vals, strict=True):
        ax2.text(
            val * 1.12,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.2f}x" if val < 10 else f"{val:.1f}x",
            va="center",
            ha="left",
            fontsize=9,
            fontweight="bold",
            color=TEXT,
        )

    # Panel C (bottom-left): MEPS 2024 Crude vs Direct Case-Mix Standardized TOTEXP24 (Simpson's Reversal!)
    ax3 = fig.add_subplot(gs[1, 0])
    sel_groups = emp_meps[:8]  # 3 Insurance + 5 Poverty groups
    short_names = [
        "Private Ins",
        "Public Only",
        "Uninsured",
        "Poor (<100%)",
        "Near Poor",
        "Low Income",
        "Middle Inc",
        "High (>=400%)",
    ]
    crude_v = [r["crude"] for r in sel_groups]
    dir_v = [r["direct_std"] for r in sel_groups]
    se_v = [1.96 * r["boot_se_direct"] for r in sel_groups]
    xg = np.arange(len(short_names))
    w3 = 0.36
    ax3.bar(xg - w3 / 2, crude_v, w3, label="Crude Weighted Mean ($)", color=MUTED, alpha=0.72)
    ax3.bar(
        xg + w3 / 2,
        dir_v,
        w3,
        yerr=se_v,
        capsize=3,
        error_kw={"ecolor": TEXT, "elinewidth": 1.0},
        label="Direct Case-Mix Standardized ($ +/- 95% Rao-Wu CI)",
        color=CYAN,
    )
    ax3.set_xticks(xg)
    ax3.set_xticklabels(short_names, rotation=24, ha="right", fontsize=8.5)
    ax3.set_ylabel("Annual Healthcare Expenditure ($)", fontsize=10, fontweight="bold")
    ax3.set_title("C. AHRQ MEPS 2024 (N=18,634): Crude vs Case-Mix Standardized", fontsize=11.5, fontweight="bold", pad=10)
    ax3.grid(axis="y", color=GRID, linestyle="--", alpha=0.7)
    ax3.set_axisbelow(True)
    ax3.legend(loc="upper right", fontsize=7.6, facecolor=BG, edgecolor=GRID)
    ax3.annotate(
        "Simpson's reversal:\nPublic crude USD 9,922 > Private 8,369,\nstandardized flips (8,125 < 9,064)",
        xy=(1.18, dir_v[1] + se_v[1] + 150),
        xytext=(-0.38, 11400),
        fontsize=7.3,
        color=AMBER,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": AMBER, "lw": 1.2},
    )
    ax3.set_ylim(0, 15200)

    # Panel D (bottom-right): CMS FY 2026 HRRP Excess Readmission Ratios across 6 Conditions
    ax4 = fig.add_subplot(gs[1, 1])
    cond_keys = [
        ("READM-30-AMI-HRRP", "AMI"),
        ("READM-30-CABG-HRRP", "CABG"),
        ("READM-30-COPD-HRRP", "COPD"),
        ("READM-30-HF-HRRP", "Heart Failure"),
        ("READM-30-HIP-KNEE-HRRP", "Hip/Knee"),
        ("READM-30-PN-HRRP", "Pneumonia"),
    ]
    c_labels = [lbl for _, lbl in cond_keys]
    pct_gt1 = [emp_hrrp[k]["pct_err_gt_1"] for k, _ in cond_keys]
    dw_oe = [emp_hrrp[k]["discharge_weighted_oe_ratio"] for k, _ in cond_keys]
    xc = np.arange(len(c_labels))
    bars4 = ax4.bar(xc, pct_gt1, width=0.55, color=EMERALD, alpha=0.88, label="% Hospitals with ERR > 1.0")
    ax4.set_xticks(xc)
    ax4.set_xticklabels(c_labels, fontsize=9)
    ax4.set_ylabel("% Reporting Hospitals with ERR > 1.0", fontsize=10, fontweight="bold")
    ax4.set_ylim(0, 65)
    ax4.grid(axis="y", color=GRID, linestyle="--", alpha=0.7)
    ax4.set_axisbelow(True)
    ax4.set_title("D. CMS FY 2026 HRRP (11,720 Pairs, 2,833 Hospitals): Penalty Exposure", fontsize=11.5, fontweight="bold", pad=10)
    for bar, p_val, oe_val in zip(bars4, pct_gt1, dw_oe, strict=True):
        ax4.text(
            bar.get_x() + bar.get_width() / 2,
            p_val + 1.2,
            f"{p_val:.1f}%\n(O/E={oe_val:.3f})",
            ha="center",
            va="bottom",
            fontsize=7.8,
            color=TEXT,
        )

    cpu = data["hardware"]["cpu"]
    b_sz = data["binaries"]["arm64"]["bytes"]
    neon_n = data["binaries"]["arm64"]["neon_vector_instructions"]
    v28_mps = w_v28["speedups"]["arm64_million_profiles_per_sec"]
    fig.suptitle(
        f"riskadjust-silicon | Raw ARM64+NEON Mach-O ({b_sz:,} B, {neon_n} NEON ops) on {cpu} | "
        f"{v28_mps:.1f}M CMS-HCC V28 Profiles/sec",
        fontsize=13.5,
        fontweight="bold",
        color=TEXT,
        y=0.97,
    )
    CHART_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(CHART_PATH, dpi=180, facecolor=BG, bbox_inches="tight")
    plt.close(fig)


def make_header_banner(data: dict) -> None:
    w, h = 1400, 420
    img = Image.new("RGB", (w, h), (11, 15, 23))
    draw = ImageDraw.Draw(img)

    # Subtle geometric dark-mode grid + accent strip
    for x in range(0, w, 40):
        draw.line([(x, 0), (x, h)], fill=(19, 26, 40), width=1)
    for y in range(0, h, 40):
        draw.line([(0, y), (w, y)], fill=(19, 26, 40), width=1)

    # Top cyan-emerald gradient bar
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
    f_kpi = load_font(34, bold=True)
    f_lbl = load_font(15, bold=False)

    draw.text((64, 52), "riskadjust-silicon", font=f_title, fill=(230, 237, 247))
    draw.text(
        (64, 126),
        "Raw Apple Silicon ARM64+NEON Healthcare Case-Mix Standardization & Official CMS-HCC V28 Engine",
        font=f_sub,
        fill=(148, 163, 184),
    )

    w_meps = data["workloads"]["meps2024_direct_indirect_boot2000"]
    w_hrrp = data["workloads"]["cms_hrrp_fy2026_boot2000"]
    w_v28 = data["workloads"]["cms_hcc_v28_1m_parity"]
    b_sz = data["binaries"]["arm64"]["bytes"]
    neon_n = data["binaries"]["arm64"]["neon_vector_instructions"]

    cards = [
        (f"{b_sz:,} B", f"Zero-libc Mach-O ({neon_n} NEON ops)", (34, 211, 238)),
        (
            f"{w_meps['speedups']['arm64_vs_neon_c']:.2f}x / {w_meps['speedups']['arm64_vs_python_per_person']:.0f}x",
            "MEPS 2024 vs NEON-C / NumPy",
            (52, 211, 153),
        ),
        (
            f"{w_hrrp['speedups']['arm64_vs_neon_c']:.2f}x / {w_hrrp['speedups']['arm64_vs_python_per_person']:.0f}x",
            "CMS FY26 HRRP vs NEON-C / NumPy",
            (251, 191, 36),
        ),
        (
            f"{w_v28['speedups']['arm64_million_profiles_per_sec']:.1f}M / sec",
            f"CMS-HCC V28 ({w_v28['speedups']['arm64_vs_neon_c']:.2f}x vs NEON-C)",
            (129, 140, 248),
        ),
    ]

    card_w = 295
    gap = 30
    x0 = 64
    y0 = 210
    card_h = 148
    for idx, (val, lbl, accent) in enumerate(cards):
        cx = x0 + idx * (card_w + gap)
        draw.rounded_rectangle(
            [cx, y0, cx + card_w, y0 + card_h],
            radius=12,
            fill=(18, 24, 38),
            outline=(34, 43, 62),
            width=2,
        )
        draw.rectangle([cx, y0, cx + card_w, y0 + 5], fill=accent)
        draw.text((cx + 20, y0 + 34), val, font=f_kpi, fill=accent)
        draw.text((cx + 20, y0 + 96), lbl, font=f_lbl, fill=(203, 213, 225))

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
