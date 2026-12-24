![riskadjust-silicon hero banner](assets/header.jpg)

# riskadjust-silicon

**Raw Apple Silicon ARM64+NEON Healthcare Case-Mix Standardization (`Stata dstdize` / `SAS PROC STDRATE`) & Official CMS-HCC V28 Medicare Advantage Risk-Adjustment Engine.**

`dist/riskadjust_arm64` is a standalone **`16,637`-byte** macOS ARM64 Mach-O executable emitted directly from Python machine-code bytes—with **zero clang/linker**, **zero libc/libm imports** (`nm -u` empty), direct XNU `svc #0x80` syscalls, inline SHA-256 `LC_CODE_SIGNATURE`, **`87` genuine NEON `.2d`/`.16b`/`.4s` vector opcodes**, and two strictly separated, transparent analytical modes:

1. **Mode 1 (`RISKSTD1`) — Direct & Indirect Case-Mix Standardization + Observed-to-Expected (`O/E`) Ratios + Stratified-Cluster Rao-Wu PSU Bootstrap (`B = 2,000`)** on **real primary-source AHRQ MEPS 2024 (`HC-256`)** and **real CMS FY 2026 Hospital Readmissions Reduction Program (`HRRP`, dataset `9n3s-kdb3`)**.
2. **Mode 2 (`CMSV2801`) — Official CMS-HCC V28 (2026 Midyear/Final) Risk-Score Engine (Software Parity Only!)** implementing exact 115-HCC 128-bit bitmask hierarchy suppression (`BIC` + `RBIT` + `CLZ`), `D1..D10P` payment HCC count indicators (`CNT.16B` + `ADDV.16B`), 11 official disease/disabled interactions, and 7 Continuing Enrollee segments (`CNA`, `CPA`, `CFA`, `CND`, `CPD`, `CFD`, `INS`) across **`1,000,000` deterministic software-parity test vectors** (**zero synthetic patient claims presented as real patients!**).

> **Strict Separation & Zero-Mock Notice:** Mode 1 operates exclusively on real public microdata (**AHRQ MEPS 2024 HC-256** and **CMS FY 2026 HRRP**). Mode 2 tests **exhaustive deterministic software parity** against official **CMS-HCC V28 2026 Midyear/Final** published coefficient, hierarchy, and interaction tables (`CMS_HCC_v28_2026_T_package_v3.zip`); its `1,000,000` input bitmasks are explicitly deterministic software-parity test vectors and are **never** presented as real Medicare beneficiary claims or SynPUF patients.

---

## Apple M4 Benchmark Results (15 Interleaved Reps)

Every timing below is taken directly from [`data/benchmark_results.json`](data/benchmark_results.json) on **Apple M4 (`macOS 26.7.5`, arm64)** using 2 warmups followed by **15 interleaved repetitions** (rotating engine order each rep) with live per-binary `CNTFRQ_EL0` recording (`24,000,000 Hz` on `dist/riskadjust_arm64`; `1,000,000,000 Hz` on macOS-SDK-linked C binaries) and overflow-safe `ticks_to_ns` conversion. All three native binaries run the **exact same algorithm**, binary I/O contract, finiteness guards, and timer boundaries (NEON-C is compiled cleanly with `clang -O3 -mcpu=native` using `<arm_neon.h>`, never handicapped).

![riskadjust-silicon benchmark and empirical results](assets/riskadjust_benchmark.png)

### Kernel Compute Latency & Speedup Summary

| Workload | Raw ARM64+NEON (`16,637 B`) | Fair NEON-C (`-O3 -mcpu=native`) | Scalar-C (`-O3 no-vec`) | Python / NumPy Baseline | vs NEON-C | vs Scalar-C | vs Python / NumPy | Oracle Parity (Class A) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **Mode 1: AHRQ MEPS 2024** (`N=18,634`, `B=2,000` Rao-Wu PSU Boot) | **22.21 ms** | 41.26 ms | 47.50 ms | 1,446.59 ms *(per-person)* / 147.14 ms *(PSU matmul)* | **1.86x** | **2.14x** | **65.1x** *(6.6x PSU)* | `max_rel = 2.83e-15` |
| **Mode 1: CMS FY 2026 HRRP** (`N=11,720`, `2,833` hosps, `B=2,000` Boot) | **24.08 ms** | 64.21 ms | 70.26 ms | 2,129.29 ms *(per-person)* / 1,816.60 ms *(PSU matmul)* | **2.67x** | **2.92x** | **88.4x** *(75.4x PSU)* | `max_rel = 9.33e-16` |
| **Mode 2: CMS-HCC V28 Parity** (`1,000,000` profiles, 115 HCCs, 7 segs) | **22.35 ms** (**44.74M/s**) | 37.17 ms | 39.30 ms | 288.24 ms *(NumPy vec)* / ~3,957.4 ms *(row-wise)* | **1.66x** | **1.76x** | **12.9x** *(177.1x row)* | `max_abs = 4.26e-14` |

End-to-end wall-clock medians (including process spawn, private file copy, validation, compute, and atomic-checked output write):
- **MEPS 2024:** ARM64 `25.63 ms` vs NEON-C `44.77 ms` vs Scalar-C `51.03 ms`
- **CMS FY 2026 HRRP:** ARM64 `27.37 ms` vs NEON-C `69.06 ms` vs Scalar-C `74.16 ms`
- **CMS-HCC V28 1M (24 MB in + 8 MB out):** ARM64 `49.22 ms` vs NEON-C `59.53 ms` vs Scalar-C `58.91 ms`

### Binary Provenance & SHA-256 Receipts

| Artifact | Size | Instructions / NEON Ops | SHA-256 |
| :--- | ---: | :--- | :--- |
| `dist/riskadjust_arm64` | **16,637 B** | 1,992 insns / **87 NEON `.2d`/`.16b`/`.4s` ops** (`0` imports, `0` `x18`) | `0b01f122cfc0e644354ce4fb93b2d004f90af38f17131418f0aa6285529acbca` |
| `build/riskadjust_c_simd` | 33,968 B | `clang -O3 -mcpu=native` (`<arm_neon.h>`) | `b99848bb81899351022d5be16428c5bd507e04faadeacc18b48dda0e907b9f82` |
| `build/riskadjust_c` | 33,968 B | `clang -O3 -fno-tree-vectorize -fno-slp-vectorize` | `8e624db1e5ccc94d769053865e6bfafbb0f7da3978314b568e178028dfd188ab` |

---

## Why Hand-Scheduled ARM64+NEON Beats Fair `-O3 -mcpu=native` NEON-C

1. **Mode 1 — Fused 4-Replicate × 8-Double (16-Accumulator `v16..v31`) Zero-Spill Outer-Product Microkernel:**
   - Respondent records are aggregated once into PSU × `(group, stratum)` sufficient statistics and transposed into cache-line-aligned `[tile][psu][8]` strips (`64 B` per PSU).
   - Inside the bootstrap loop, **4 Rao-Wu replicates** are generated simultaneously into an L1-resident `P × 4` multiplier strip via SplitMix64 + single-instruction `UMULH` range reduction, then multiplied across all `P` PSUs using **`16` independent FP64 NEON accumulators (`v16..v31`)** fed by `LDP q4, q5, [x_m], #32` and `LDP q0, q1; LDP q2, q3` (`16 × FMLA.2D v_acc, v_col, v_m[lane]`).
   - This slashes `psu_mat` cache traffic by **4x** vs single-replicate streaming, eliminates every intermediate store inside the `p` loop, and pairs with a **NEON `.2d` `FDIV.2D` + `FMLA.2D`** 2-stratum post-reduction loop (`1.86x` faster on MEPS 2024, `2.67x` faster on HRRP FY 2026).
2. **Mode 2 — Single-Cycle 128-Bit Bitmask Hierarchy + 2-Profile Interleaved NEON `.2d` Scoring:**
   - Official CMS-HCC V28 `init -> final` hierarchy suppression (including non-transitive cross-group rules such as `HCC62 -> {63,64,65,68}` vs `HCC63 -> {64,65,68,202}`) resolves strictly over set parent bits via `RBIT` + `CLZ` + `BIC` (`hcc &= ~suppress[bit]`).
   - Exact 128-bit popcounts for `D1..D10P` execute in 3 NEON instructions (`CNT.16B` + `ADDV.16B` + `UMOV`), while demographic flags (`OrigDis_F/M`, `ORIGDIS`, `LTIMCAID`) and `D0..D10P` resolve via branchless L1 lookup tables.
   - Pairs of profiles `(i, i+1)` execute side-by-side in **4 independent NEON `.2d` accumulators (`v0..v3`, 8 FP64 lanes)** over a data-driven 8-bit byte subset-sum LUT (`15` lookups per profile, `UBFX` byte extraction), followed by data-driven split branchless (`FCSEL`) disease-disease vs disabled interactions—achieving **`44.74 million` profiles/second** on a single Apple M4 core (**`1.66x`** faster than fair NEON-C).

---

## Real Empirical Findings (Verified Directly from `data/benchmark_results.json`)

### 1. AHRQ MEPS 2024 (`HC-256`) — Direct & Indirect Case-Mix Standardization

- **Analytic sample:** `18,634` respondents (`PERWT24F > 0`, non-missing perceived health and Census region out of `19,140` raw records), representing **`338.86 million`** US civilian noninstitutionalized residents across `H = 105` variance strata (`VARSTR`) and `P = 264` PSUs (`VARPSU`).
- **Case-mix strata (`K = 16`):** `4` age bands (`0-17`, `18-34`, `35-54`, `55+`) × `2` sex (`M/F`) × `2` self-rated health (`Excellent/Very Good` vs `Good/Fair/Poor`); minimum cell size `n = 14` across all `192` `(group, stratum)` cells.
- **National reference means:** `TOTEXP24 = $8,348.82`, `TOTSLF24 = $1,118.22`, `OBTOTV24 = 7.11` office visits, `ERTOT24 = 0.2008` ER visits.

#### Total Healthcare Expenditure (`TOTEXP24`) — Classic Health-Economics Simpson's Reversal

| Comparison Group | Weighted Pop | Crude Mean ($) | Direct Case-Mix Std ($) | Taylor SE ($) | Rao-Wu Boot SE ($) | Indirect O/E (`SR`) | Boot SE (`SR`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **INS: Any Private** | 219.58M | $8,369.28 | **$9,064.35** | $276.99 | $287.60 | **1.0895** | 0.0207 |
| **INS: Public Only** | 97.49M | **$9,921.73** | $8,124.76 | $385.97 | $403.80 | **0.9787** | 0.0357 |
| **INS: Uninsured** | 21.80M | $1,108.59 | **$1,189.21** | $140.69 | $146.46 | **0.1568** | 0.0188 |
| **POV: Poor/Negative (<100% FPL)** | 36.51M | $8,349.22 | $7,812.96 | $490.90 | $495.94 | 0.9325 | 0.0609 |
| **POV: Near Poor (100-124% FPL)** | 12.09M | $8,005.90 | $6,878.86 | $616.38 | $629.38 | 0.8657 | 0.0746 |
| **POV: Low Income (125-199% FPL)** | 40.25M | $7,297.69 | $6,742.61 | $393.98 | $419.98 | 0.8268 | 0.0533 |
| **POV: Middle Income (200-399% FPL)** | 94.94M | $8,002.46 | $8,265.46 | $483.95 | $527.28 | 0.9869 | 0.0484 |
| **POV: High Income (>=400% FPL)** | 155.07M | $8,860.35 | **$9,079.11** | $298.98 | $301.56 | **1.0859** | 0.0256 |
| **REG: Northeast** | 57.12M | $9,439.72 | $9,283.94 | $419.70 | $433.53 | 1.1175 | 0.0484 |
| **REG: Midwest** | 69.48M | $9,496.14 | **$9,589.37** | $412.96 | $431.65 | **1.1425** | 0.0454 |
| **REG: South** | 132.09M | $7,063.29 | **$7,010.27** | $256.17 | $266.13 | **0.8407** | 0.0269 |
| **REG: West** | 80.18M | $8,695.28 | $8,755.58 | $553.19 | $561.95 | 1.0575 | 0.0552 |

Key empirical takeaways from MEPS 2024:
- **Insurance Simpson's Reversal:** Unadjusted, Public Only (`$9,921.73`) spends `$1,552.45` (+18.5%) more than Any Private (`$8,369.28`). After direct Age × Sex × Health standardization, the ordering reverses cleanly: Any Private spends **`$9,064.35`** (`SR = 1.0895 ± 0.0207`) vs Public Only **`$8,124.76`** (`SR = 0.9787 ± 0.0357`), a `$939.59` (+11.6%) case-mix-adjusted gap.
- **Uninsured Utilization Compression:** Uninsured individuals spend **84.3% below expected** (`SR = 0.1568 ± 0.0188`) and log **77.8% fewer office visits** (`OBTOTV24` `SR = 0.2221 ± 0.0352`), yet still pay `$581.31` standardized out-of-pocket (`TOTSLF24` `SR = 0.5220`).
- **Out-of-Pocket & ER Divergence:** Case-mix standardized out-of-pocket spending rises monotonically from `$501.41` (Poor, `SR = 0.3960`) to `$1,495.47` (High Income, `SR = 1.3162`), while ER visits show the exact opposite gradient (High Income `ERTOT24` `SR = 0.8142` vs Public Only `0.29` standardized visits).

### 2. CMS FY 2026 Hospital Readmissions Reduction Program (`9n3s-kdb3`)

- **Coverage:** `18,330` rows across `3,055` US acute-care hospitals × `6` clinical conditions (`07/01/2021–06/30/2024`, CMS release modified `2026-01-26`); **`11,720`** non-suppressed hospital-condition pairs across **`2,833`** reporting hospitals (`6,610` pairs suppressed by CMS).
- **Penalty Exposure:** **`83.23%`** (`2,358 / 2,833`) of reporting hospitals have `ERR > 1.0` on at least one condition (`5,643 / 11,720 = 48.15%` of hospital-condition pairs).

| Clinical Condition | Reported Hospitals | Numeric Discharges | Mean ERR | % Hospitals ERR > 1.0 | Unweighted `Pred/Exp` | Discharge-Weighted `Pred/Exp` | Mean Pred Rate |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `READM-30-AMI-HRRP` | 1,736 | 1,240 | 1.0018 | 49.7% | 1.0028 | 1.0015 | 13.42% |
| `READM-30-CABG-HRRP` | 878 | 363 | 1.0018 | 49.9% | 1.0023 | 1.0040 | 10.68% |
| `READM-30-COPD-HRRP` | 2,323 | 1,545 | 1.0011 | 47.2% | 1.0014 | 1.0093 | 18.00% |
| `READM-30-HF-HRRP` | 2,621 | 2,316 | 1.0014 | 48.9% | 1.0018 | 0.9983 | 19.38% |
| `READM-30-HIP-KNEE-HRRP` | 1,447 | 253 | 1.0040 | 47.9% | 1.0064 | 0.9262 | 5.49% |
| `READM-30-PN-HRRP` | 2,715 | 2,320 | 1.0015 | 46.8% | 1.0025 | 1.0091 | 15.60% |

Regional condition-standardized readmission performance (hospital-clustered bootstrap, `B = 2,000`):
- **Northeast** (`1,865` pairs): Direct std Predicted = **`15.23%`**, `Pred/Exp = 1.0112`, Indirect `SR = 1.0162 ± 0.0039` (>4 SE above national benchmark).
- **South** (`4,751` pairs): Direct std Predicted = `15.06%`, `Pred/Exp = 1.0055`, Indirect `SR = 1.0052 ± 0.0021`.
- **Midwest** (`2,824` pairs): Direct std Predicted = `15.02%`, `Pred/Exp = 0.9971`, Indirect `SR = 1.0023 ± 0.0033`.
- **West** (`2,280` pairs): Direct std Predicted = **`14.58%`**, `Pred/Exp = 0.9942`, Indirect `SR = 0.9728 ± 0.0044` (>6 SE below national benchmark).

### 3. Official CMS-HCC V28 2026 Software-Parity Verification (`1,000,000` Test Vectors)

- **Official tables:** Extracted directly from CMS `2026-midyear-final-model-software-python.zip` -> `CMS_HCC_v28_2026_T_package_v3.zip` (`115` payment HCCs, `60` non-empty hierarchy suppression rules, `11` diagnosis categories, `11` disease/disabled interactions, `164` relative factors × `7` CE segments).
- **Test vector coverage:** `1,581` exhaustive boundary/unit vectors (every age-sex cell, every isolated HCC, every hierarchy rule, non-transitive `HCC62+HCC63+HCC202`, every interaction active/inactive, `D1..D10P`, and all-115-HCC saturation) + `998,419` deterministic SplitMix64 stress vectors (`8,982,856` active payment HCCs, `1,333,072` hierarchy-suppressed CCs = `12.92%` suppression rate).
- **Class A parity:** `max |ARM64 - Python Oracle| = 4.26e-14` across all `1,000,000` profiles, with bit-exact agreement on active counts, suppressed counts, and all 7 segment totals.

---

## Quickstart & Reproducibility

```bash
# 1. Verify pinned primary-source data integrity (read-only default; no network)
.venv/bin/python scripts/fetch_data.py

# (Or download fresh primary-source data from meps.ahrq.gov / data.cms.gov / cms.gov and rebuild packs)
# .venv/bin/python scripts/fetch_data.py --refresh

# 2. Run the full hardened verification pipeline (build Mach-O + C baselines + nm/codesign/otool + pytest + ruff)
bash scripts/verify.sh

# 3. Re-run the 15-rep interleaved benchmark suite and regenerate dark-mode charts
.venv/bin/python scripts/benchmark.py
.venv/bin/python scripts/make_charts.py
```

---

## Scope, Limitations & Where We Lose

1. **Strict Separation of Real Data (Mode 1) vs Software-Parity Test Vectors (Mode 2):**
   - Mode 1 produces real US health-economics estimates from AHRQ MEPS 2024 and CMS FY 2026 HRRP.
   - Mode 2 verifies **deterministic computational parity** with CMS-HCC V28 2026 relative-factor and hierarchy tables. Public CMS PUF claims with real ICD-10-CM longitudinal histories are not bundled here; Mode 2 test vectors are explicitly high-morbidity synthetic bitmask stress tests (`mean_RAF ~ 6.9–13.2` by design to exercise `D5..D10P` and multi-condition interactions) and must **never** be interpreted as population Medicare Advantage RAF means.
   - Mode 2 covers all 7 **Continuing Enrollee (CE)** segments (`CNA`, `CPA`, `CFA`, `CND`, `CPD`, `CFD`, `INS`); **New Enrollee (NE)** models, ESRD models, and ICD-10-CM-to-CC string parsing remain outside the binary kernel scope.
2. **MEPS 2024 Noninstitutionalized Population & Coarsened Strata:**
   - MEPS `HC-256` excludes nursing-home and institutionalized populations (who represent substantial Medicare spending) and drops `49` positive-weight respondents missing both self-rated health and Census region (`analytic_n = 18,634`).
   - Direct case-mix strata use `K = 16` (`4` age bands × `2` sex × `2` self-rated health) rather than `K = 24` (`75+` split) or Fair/Poor child splits because uninsured seniors (`n = 13` at age `65+`) and Fair/Poor children would create empty `(group, stratum)` cells under direct standardization.
3. **CMS FY 2026 HRRP Suppression & Discharge-Weight Missingness:**
   - Out of `18,330` hospital-condition pairs, CMS suppresses `6,610` (`36.1%`) due to low volume (`< 25` discharges). Among the `11,720` reported pairs, `3,683` still suppress `Number of Discharges` as `N/A` (particularly `READM-30-HIP-KNEE-HRRP`, where only `253 / 1,447` report numeric discharges—causing the discharge-weighted O/E ratio `0.9262` to diverge sharply from the unweighted hospital average `1.0064` because high-volume orthopedic centers outperform small hospitals!).
   - CMS HRRP `Predicted / Expected` rates are already empirical-Bayes shrunken via hierarchical logistic models; our Mode 1 regional standardization aggregates hospital-level published rates and clusters bootstrap resamples by hospital (`Facility ID`), rather than re-estimating patient-level GLMMs from claims.
4. **Where We Lose (Honest Hardware & Engineering Tradeoffs):**
   - **Apple Silicon macOS only:** `dist/riskadjust_arm64` emits raw macOS ARM64 Mach-O with XNU `svc #0x80` syscalls. It does not run on x86_64 or Linux (use portable `baselines/c/riskadjust_c.c` there).
   - **Single-threaded compute:** Both Mode 1 and Mode 2 run single-core. On multi-million-patient production batches or `B > 50,000` bootstraps, a multi-threaded `pthreads`/GCD C/Rust harness across all M4 performance cores will beat this single-core binary by ~4x–8x.
   - **Wall-clock I/O dominance on Mode 2:** For `1,000,000` V28 profiles (`24 MB` input + `8 MB` output), raw compute is `22.35 ms`, but full-file private read + output write pushes wall-clock median to `49.22 ms` (narrowing the end-to-end wall-clock advantage over NEON-C from `1.66x` compute down to `1.21x` wall-clock). In-memory library callers amortize that I/O; one-shot CLI invocations do not.
   - **High-cardinality `P × G × K` memory footprint:** Mode 1 materializes a dense `[P × (1+M)(K + G*K)]` PSU table (`~2.2 MB` on MEPS, `~2.2 MB` on HRRP). If a user passed `P = 50,000` PSUs × `G = 100` groups × `K = 100` strata, the dense table would blow past L2/RAM; sparse per-observation streaming would win there.
   - **Zero-libc maintenance cost:** Hand-assembling 1,992 instructions buys a `16.6 KB` zero-dependency binary and `1.66x–2.67x` wins over fair `-O3 -mcpu=native` NEON-C, at the cost of significantly higher authoring effort than C.

---

## License

MIT License — Copyright (c) 2026 Md Deluair Hossen.
