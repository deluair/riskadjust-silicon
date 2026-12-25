![riskadjust-silicon hero banner](assets/header.jpg)

# riskadjust-silicon

**Raw Apple Silicon ARM64+NEON Healthcare Case-Mix Standardization (`Stata dstdize` / `SAS PROC STDRATE`) & Official CMS-HCC V28 (v3) Medicare Advantage Risk-Adjustment Engine.**

`dist/riskadjust_arm64` is a standalone **`16,637`-byte** macOS ARM64 Mach-O executable emitted directly from Python machine-code bytes—with **zero clang/linker**, **zero imported symbols** (`nm -u` empty, `LC_SYMTAB` count = `0`; Mach-O header carries only the minimal `/usr/lib/libSystem.B.dylib` load command required by macOS `dyld`, visible in `otool -L`), direct XNU `svc #0x80` syscalls, inline SHA-256 `LC_CODE_SIGNATURE`, **`135` NEON `.2d`/`.16b`/`.4s` vector opcodes** (`108` arithmetic/bitmask/reduction ops + `27` `eor.16b` register clears), and two strictly separated, transparent analytical modes:

1. **Mode 1 (`RISKSTD1`) — Direct & Indirect Case-Mix Standardization + Standardized Ratios (`O/E` on MEPS; `Pred/Exp` on CMS HRRP) + Stratified-Cluster Rao-Wu PSU Bootstrap (`B = 2,000`)** on **real primary-source AHRQ MEPS 2024 (`HC-256`)** and **real CMS FY 2026 Hospital Readmissions Reduction Program (`HRRP`, dataset `9n3s-kdb3`)**.
2. **Mode 2 (`CMSV2801`) — Official CMS-HCC V28 (2026 Midyear/Final, `v3`) Risk-Score Engine (Software Parity Only!)** implementing the exact CMS `transform.py:103-114` **`CC223` conditional clearing rule** (clear `CC223` unless at least one of `{CC221, CC222, CC224, CC225, CC226}` is present), exact 115-HCC 128-bit bitmask hierarchy suppression (`BIC` + `RBIT` + `CLZ`), `D1..D10P` payment HCC count indicators (`CNT.16B` + `ADDV.16B`), 11 official disease/disabled interactions, and 7 Continuing Enrollee segments (`CNA`, `CPA`, `CFA`, `CND`, `CPD`, `CFD`, `INS`) across **`1,000,000` deterministic software-parity test vectors** (**zero synthetic patient claims presented as real patients!**).

> **Strict Separation & Zero-Mock Notice:** Mode 1 operates exclusively on real public microdata (**AHRQ MEPS 2024 HC-256** and **CMS FY 2026 HRRP**). Mode 2 tests **exhaustive deterministic software parity** against official **CMS-HCC V28 2026 Midyear/Final** (`CMS_HCC_v28_2026_T_package_v3.zip`, including `transform.py:103-114` and all 4 internal CSV tables); its `1,000,000` input bitmasks are explicitly deterministic software-parity test vectors and are **never** presented as real Medicare beneficiary claims or SynPUF patients.

---

## Controlled Apple Silicon Benchmark Results (15 Interleaved Native Reps)

Every timing below is taken directly from [`data/benchmark_results.json`](data/benchmark_results.json) on **Apple M4 (`macOS 26.7.5`, arm64)** using 2 warmups followed by **15 interleaved repetitions** for all three native binaries (rotating engine order each rep) and **3 repetitions** for Python/NumPy baselines. *(Original published Apple M5 Max timings and the verified Apple M5 Max Track 5 fair-C re-audit are preserved transparently in the [Pure ARM64+NEON vs. Rust / C (LLVM)](#pure-arm64neon-vs-rust--c-llvm-does-it-make-sense-here) section below.)* All three native binaries read **`CNTVCT_EL0`** with live **`CNTFRQ_EL0`** (`24,000,000 Hz` on `dist/riskadjust_arm64`; `1,000,000,000 Hz` on macOS-SDK-linked C binaries), allocate and **symmetrically pre-touch** all output and workspace pages **outside** the timed compute window, and run the **exact same algorithm**:
- `build/riskadjust_c_simd` (**Fair Matched NEON-C**, `clang -O3 -mcpu=native` with `<arm_neon.h>`) implements the exact same Mode 1 `[tile][p][8]` transpose, L1-resident `P × 4` strip, 16-accumulator `vfmaq_laneq_f64` microkernel, and NEON `.2d` post-reduction, plus the exact same Mode 2 2-profile interleaved NEON `.2d` byte-LUT scoring in an isolated `restrict` hot kernel (`score_v28_hot_neon`) with stepped LUT pointers and hoisted unconditional interaction-coefficient loads (`fcsel`).
- `build/riskadjust_c` (**Scalar-C**, `clang -O3 -fno-tree-vectorize -fno-slp-vectorize`) runs the scalar reference with the same pre-timer allocation and page pre-touch.

![riskadjust-silicon benchmark and empirical results](assets/riskadjust_benchmark.png)

### Kernel Compute Latency & Controlled Speedup Summary

| Workload | Raw ARM64+NEON (`16,637 B`) | Fair Matched NEON-C (`-O3 -mcpu=native`) | Scalar-C (`-O3 no-vec`) | Python / NumPy Baselines *(3 reps)* | vs Matched NEON-C | vs Scalar-C | vs Python / NumPy | Oracle Parity (Class A) |
| :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: | :--- |
| **Mode 1: AHRQ MEPS 2024** (`N=18,634`, `B=2,000` Rao-Wu PSU Boot) | **21.27 ms** | **21.19 ms** | 46.80 ms | 142.12 ms *(PSU matmul)* / 1,455.60 ms *(per-person)* | **1.00x** | **2.20x** | **6.7x** *(PSU)* / **68.4x** *(per-person)* | `max_rel = 2.83e-15` |
| **Mode 1: CMS FY 2026 HRRP** (`N=11,720`, `2,833` hosps, `B=2,000` Boot) | **23.06 ms** | 23.33 ms | 65.08 ms | 1,794.01 ms *(PSU matmul)* / 2,123.51 ms *(per-person)* | **1.01x** | **2.82x** | **77.8x** *(PSU)* / **92.1x** *(per-person)* | `max_rel = 9.33e-16` |
| **Mode 2: CMS-HCC V28 v3 Parity** (`1,000,000` profiles, 115 HCCs, 7 segs) | 22.66 ms (`44.13M/s`) | **21.94 ms** (`45.58M/s`) | 38.32 ms | 248.69 ms *(NumPy vec)* / ~4,027.7 ms *(row-wise, extrapolated from 10k rows)* | **0.97x** *(fair-C wins; M5 Max `0.950x`)* | **1.69x** | **11.0x** *(NumPy vec)* / **177.7x** *(row-wise\*)* | `max_abs = 4.26e-14` (`0.00e+00` fair-C vs ARM64) |

*\*Pure-Python scalar row-wise V28 time (`~4,027.7 ms`) is linearly extrapolated from `10,000` measured profiles (`40.28 ms`). All other timings are directly measured full runs.*

End-to-end wall-clock medians (including process spawn, private file read, input validation, pre-touch, compute, and inode-alias-checked `ftruncate` + write):
- **MEPS 2024:** ARM64 `24.00 ms` vs Fair Matched NEON-C `24.01 ms` vs Scalar-C `49.42 ms`
- **CMS FY 2026 HRRP:** ARM64 `25.55 ms` vs Fair Matched NEON-C `25.99 ms` vs Scalar-C `67.68 ms`
- **CMS-HCC V28 1M (24 MB in + 8 MB out):** ARM64 `32.09 ms` vs Fair Matched NEON-C `31.75 ms` vs Scalar-C `48.62 ms`

### Binary Provenance & SHA-256 Receipts

| Artifact | Size | Instructions / Flags | SHA-256 |
| :--- | ---: | :--- | :--- |
| `dist/riskadjust_arm64` | **16,637 B** | 2,120 insns / **135 NEON ops** (`108` arith/bit + `27` `eor.16b` clears; `0` imports, `0` `x18`, `CNTVCT_EL0`) | `7e039bd7481610e790d1ccdf0b1041f03998c15b2056ff32d49c63502c03b245` |
| `build/riskadjust_c_simd` | 50,656 B | `clang -O3 -mcpu=native` (fair algorithm-matched `<arm_neon.h>`) | `60cdcab1a56b7edb41e9a5218f911f778f79519f89abe56e6690863d8745af61` |
| `build/riskadjust_c` | 33,968 B | `clang -O3 -fno-tree-vectorize -fno-slp-vectorize` | `00fe1cc5f932ddd34d943bb54043cef52a62010c61687965edcba0a6f48ba384` |

---

## Architecture & Honest Controlled Performance Analysis

1. **Mode 1 — Parity With Matched `-O3 -mcpu=native` NEON-C (`1.00x–1.01x`), `2.20x–2.82x` Over Scalar-C:**
   - Respondent records are aggregated once into PSU × `(group, stratum)` sufficient statistics and transposed into 64-byte-aligned `[tile][psu][8]` strips.
   - Inside the bootstrap loop, **4 Rao-Wu replicates** are generated into a compact `P × 4` multiplier strip via SplitMix64 + `UMULH` range reduction and multiplied across `P` PSUs using **`16` FP64 NEON accumulators (`v16..v31`)** with 2x PSU unrolling (`LDP Q` + `FMLA.2D` by lane), followed by a 4-stratum paired `LDP Q` + dual `FDIV.2D` reduction loop.
   - When the exact same strip layout, 16-accumulator tiling, and NEON `.2d` reduction are compiled in C with Apple Clang `-O3 -mcpu=native`, hand-assembled ARM64 matches C performance (`21.27 vs 21.19 ms` on MEPS; `23.06 vs 23.33 ms` on HRRP on Apple M4; `19.39 vs 19.39 ms` and `21.17 vs 21.64 ms` on Apple M5 Max) while using **one-third the binary size** (`16.6 KB` vs `50.7 KB`) and **zero C runtime or linker**.
2. **Mode 2 — Fair-C Beats Raw ARM64 Once Ternary Load Hoisting Unblocks `fcsel` (`0.950x` M5 Max / `0.97x` M4, Bit-Exact):**
   - Official CMS-HCC V28 v3 `CC223` conditional clearing executes branchlessly (`TST` + `BIC` + `CSEL`) prior to `init -> final` 128-bit hierarchy suppression (`RBIT` + `CLZ` + `BIC`) and NEON 128-bit popcounts (`CNT.16B` + `ADDV.16B` + `UMOV`).
   - Pairs of profiles `(i, i+1)` score side-by-side in **4 independent NEON `.2d` accumulators (`v0..v3`, 8 FP64 lanes)** using rotating temp register pairs across 15 byte-LUT lookups, in-register `v30.2d` active/suppressed counters (zero per-pair RAM traffic), and split branchless (`FCSEL`) disease-disease vs disabled interactions.
   - The original C baseline (`29.49 ms` vs `20.56 ms` ARM64, `1.43x` on M5 Max) suffered a Clang codegen handicap rather than an algorithmic deficiency: `add += (v1 && v2) ? c_inter[nodis_tbl[idx].j] : 0.0` prevented Clang from speculating the load across the ternary guard, forcing data-dependent `b.eq` branch mispredictions (`~7.9 ms` penalty across 1M profiles), compounded by `220` stack spills in monolithic `run_mode2_v28` without `restrict`. Extracting `score_v28_hot_neon()` with a compact `restrict` `V28Ctx`, stepped `lut_a`/`lut_b += 256`, and hoisted unconditional `double cv = ci[...];` enables `fcsel` and reduces stack/FP memory ops to `56`, flipping Mode 2 to **`0.950x`** on Apple M5 Max (`18.33 ms` vs `19.30 ms` ARM64) and **`0.97x`** on Apple M4 (`21.94 ms` vs `22.66 ms` ARM64) with **bit-exact `0.00e+00`** parity vs `dist/riskadjust_arm64`.

---

## Real Empirical Findings (Verified Directly from `data/benchmark_results.json`)

### 1. AHRQ MEPS 2024 (`HC-256`) — Direct & Indirect Case-Mix Standardization

- **Analytic sample:** `18,634` respondents (`PERWT24F > 0` with non-missing self-rated health out of `18,683` positive-weight records / `19,140` raw records; all **`49` excluded positive-weight respondents lacked self-rated health only**, `0` lacked Census region), representing **`338.86 million`** US civilian noninstitutionalized residents across `H = 105` variance strata (`VARSTR`) and `P = 264` PSUs (`VARPSU`).
- **Case-mix strata (`K = 16`):** `4` age bands (`0-17`, `18-34`, `35-54`, `55+`) × `2` sex (`M/F`) × `2` self-rated health (`Excellent/Very Good` vs `Good/Fair/Poor`); minimum cell size `n = 14` across all `192` `(group, stratum)` cells.
- **National reference means:** `TOTEXP24 = $8,348.82`, `TOTSLF24 = $1,118.22`, `OBTOTV24 = 7.11` office visits, `ERTOT24 = 0.2008` ER visits.
- **Standard Error & CI Disclosure:** The binary kernel's `taylor_se` implements **fixed-reference-standard Taylor linearization** (holding reference weights $\pi_k$ and rates $r_k$ fixed, matching external-standard `Stata dstdize` / `SAS PROC STDRATE`). Because MEPS uses an **internal** reference population, we also report **full-re-estimation Taylor linearization SEs** (differentiating through $\hat{\pi}_k$ and $\hat{r}_k$) alongside **Rao-Wu PSU bootstrap SEs and 95% percentile CIs** (`B = 2,000`), which closely agree with full-re-estimation linearization (e.g., Private `TOTEXP24` direct SE: fixed-ref `$276.99` vs full-re-est `$290.61` vs Rao-Wu boot `$287.60`; Private indirect SR SE: fixed-ref `0.0330` vs full-re-est `0.0210` vs Rao-Wu boot `0.0207`).

#### Total Healthcare Expenditure (`TOTEXP24`) — Case-Mix Standardization Reversal

| Comparison Group | Weighted Pop | Crude Mean ($) | Direct Std ($) | Fixed-Ref Taylor SE ($) | Full-Reest Taylor SE ($) | Rao-Wu Boot SE ($) | Rao-Wu 95% Pct CI ($) | Indirect O/E (`SR`) | Full-Reest / Boot SE (`SR`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: |
| **INS: Any Private** | 219.58M | $8,369.28 | **$9,064.35** | $276.99 | $290.61 | $287.60 | [$8,489, $9,627] | **1.0895** | 0.0210 / 0.0207 |
| **INS: Public Only** | 97.49M | **$9,921.73** | $8,124.76 | $385.97 | $394.00 | $403.80 | [$7,376, $8,896] | **0.9787** | 0.0357 / 0.0357 |
| **INS: Uninsured** | 21.80M | $1,108.59 | **$1,189.21** | $140.69 | $141.10 | $146.46 | [$926, $1,486] | **0.1568** | 0.0184 / 0.0188 |
| **POV: Poor/Negative (<100% FPL)** | 36.51M | $8,349.22 | $7,812.96 | $490.90 | $489.56 | $495.94 | [$6,838, $8,782] | 0.9325 | 0.0607 / 0.0609 |
| **POV: Near Poor (100-124% FPL)** | 12.09M | $8,005.90 | $6,878.86 | $616.38 | $614.31 | $629.38 | [$5,735, $8,158] | 0.8657 | 0.0746 / 0.0746 |
| **POV: Low Income (125-199% FPL)** | 40.25M | $7,297.69 | $6,742.61 | $393.98 | $411.10 | $419.98 | [$5,940, $7,587] | 0.8268 | 0.0521 / 0.0533 |
| **POV: Middle Income (200-399% FPL)** | 94.94M | $8,002.46 | $8,265.46 | $483.95 | $497.68 | $527.28 | [$7,295, $9,291] | 0.9869 | 0.0460 / 0.0484 |
| **POV: High Income (>=400% FPL)** | 155.07M | $8,860.35 | **$9,079.11** | $298.98 | $308.07 | $301.56 | [$8,496, $9,670] | **1.0859** | 0.0256 / 0.0256 |
| **REG: Northeast** | 57.12M | $9,439.72 | $9,283.94 | $419.70 | $426.89 | $433.53 | [$8,467, $10,156] | 1.1175 | 0.0485 / 0.0484 |
| **REG: Midwest** | 69.48M | $9,496.14 | **$9,589.37** | $412.96 | $430.64 | $431.65 | [$8,742, $10,389] | **1.1425** | 0.0452 / 0.0454 |
| **REG: South** | 132.09M | $7,063.29 | **$7,010.27** | $256.17 | $265.09 | $266.13 | [$6,493, $7,518] | **0.8407** | 0.0268 / 0.0269 |
| **REG: West** | 80.18M | $8,695.28 | $8,755.58 | $553.19 | $559.24 | $561.95 | [$7,738, $9,904] | 1.0575 | 0.0559 / 0.0552 |

Key empirical takeaways from MEPS 2024:
- **Insurance Case-Mix Standardization Reversal (Not Strict Simpson's Paradox):** Unadjusted, Public Only (`$9,921.73`) spends `$1,552.45` (+18.5%) more than Any Private (`$8,369.28`). After direct Age × Sex × Health standardization, the aggregate ordering flips: Any Private spends **`$9,064.35`** (`SR = 1.0895 ± 0.0207`) vs Public Only **`$8,124.76`** (`SR = 0.9787 ± 0.0357`), an unrounded adjusted gap of **`$939.58`**. Two caveats matter: (i) Private exceeds Public in **`12 / 16`** strata while Public still exceeds Private in **`4 / 16`** strata (so this is a standardization reversal rather than strict Simpson's paradox across every stratum), and (ii) the paired Rao-Wu PSU bootstrap (`B = 2,000`) gives the `$939.58` gap an SE of **`$487.47`** and a **95% percentile CI of `[-$10.29, +$1,907.22]`**, which narrowly spans zero.
- **Uninsured Utilization Compression:** Uninsured individuals spend **84.3% below expected** (`TOTEXP24` `SR = 0.1568 ± 0.0188`) and log **77.8% fewer office visits** (`OBTOTV24` `SR = 0.2221 ± 0.0352`), yet still pay `$581.31` standardized out-of-pocket (`TOTSLF24` `SR = 0.5220 ± 0.0698`).
- **Out-of-Pocket & ER Gradients:** Case-mix standardized out-of-pocket spending (`TOTSLF24`) dips slightly from Poor (`$501.41`, `SR = 0.3960`) to Near Poor (`$484.98`, `SR = 0.4101`) before rising sharply through Low (`$805.34`), Middle (`$984.43`), and High Income (`$1,495.47`, `SR = 1.3162`). ER visits (`ERTOT24`) show the inverse gradient within both groupings: across poverty tiers, Poor (`SR = 1.2659`, `0.2588` std visits) exceeds High Income (`SR = 0.8142`, `0.1629` std visits); across insurance groups, Public Only (`SR = 1.3318`, `0.2892` std visits) exceeds Any Private (`SR = 0.8580`, `0.1726` std visits).

### 2. CMS FY 2026 Hospital Readmissions Reduction Program (`9n3s-kdb3`)

- **Coverage:** `18,330` rows across `3,055` US acute-care hospitals × `6` clinical conditions (`07/01/2021–06/30/2024`, CMS release modified `2026-01-26`); **`11,720`** non-suppressed hospital-condition pairs across **`2,833`** reporting hospitals (`6,610` pairs suppressed by CMS).
- **ERR Definition & Payment Penalty Caveat:** CMS's Excess Readmission Ratio (`ERR`) is the ratio of **Predicted Readmission Rate to Expected Readmission Rate (`Pred / Exp`)**—NOT Observed-to-Expected (`O/E`). While **`83.23%`** (`2,358 / 2,833`) of reporting hospitals have `ERR > 1.0` on at least one condition (`5,643 / 11,720 = 48.15%` of pairs), **this is NOT actual CMS payment penalty incidence**: CMS HRRP payment adjustments compare each hospital's `ERR` against its **dual-eligible peer-group median** (not `1.0`), require `>= 25` eligible discharges per condition, and weight excess readmissions by condition DRG payments (capped at 3%).

| Clinical Condition | Reported Hospitals | Numeric Discharges (`%`) | Mean ERR | % Hospitals `ERR > 1.0` | Unweighted `Pred/Exp` | Discharge-Weighted `Pred/Exp` | Mean Pred Rate |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `READM-30-AMI-HRRP` | 1,736 | 1,240 (71.4%) | 1.0018 | 49.7% | 1.0028 | 1.0015 | 13.42% |
| `READM-30-CABG-HRRP` | 878 | 363 (41.3%) | 1.0018 | 49.9% | 1.0023 | 1.0040 | 10.68% |
| `READM-30-COPD-HRRP` | 2,323 | 1,545 (66.5%) | 1.0011 | 47.2% | 1.0014 | 1.0093 | 18.00% |
| `READM-30-HF-HRRP` | 2,621 | 2,316 (88.4%) | 1.0014 | 48.9% | 1.0018 | 0.9983 | 19.38% |
| `READM-30-HIP-KNEE-HRRP` | 1,447 | **253 (17.5%)** | 1.0040 | 47.9% | 1.0064 | **0.9262\*** | 5.49% |
| `READM-30-PN-HRRP` | 2,715 | 2,320 (85.5%) | 1.0015 | 46.8% | 1.0025 | 1.0091 | 15.60% |

*\*Selection caveat: Only `253 / 1,447` (`17.5%`) of hip/knee reporting hospitals publish numeric discharge counts, so the `0.9262` discharge-weighted `Pred/Exp` ratio confounds hospital volume with reporting selection.*

Regional condition-standardized readmission performance (hospital-clustered Rao-Wu bootstrap, `B = 2,000`, 95% percentile CIs):
- **Northeast** (`1,865` pairs): Direct std Predicted = **`15.23%`**, `Pred/Exp = 1.0112` (95% CI `[1.0063, 1.0160]`), Indirect `SR = 1.0162 ± 0.0039` (95% CI `[1.0088, 1.0236]`).
- **South** (`4,751` pairs): Direct std Predicted = `15.06%`, `Pred/Exp = 1.0055` (95% CI `[1.0030, 1.0080]`), Indirect `SR = 1.0052 ± 0.0021` (95% CI `[1.0010, 1.0092]`).
- **Midwest** (`2,824` pairs): Direct std Predicted = `15.02%`, `Pred/Exp = 0.9971` (95% CI `[0.9938, 1.0005]`), Indirect `SR = 1.0023 ± 0.0033` (95% CI `[0.9958, 1.0086]`).
- **West** (`2,280` pairs): Direct std Predicted = **`14.58%`**, `Pred/Exp = 0.9942` (95% CI `[0.9901, 0.9985]`), Indirect `SR = 0.9728 ± 0.0044` (95% CI `[0.9643, 0.9819]`).

### 3. Official CMS-HCC V28 2026 (`v3`) Software-Parity Verification (`1,000,000` Test Vectors)

- **Official tables & rules:** Extracted directly from CMS `2026-midyear-final-model-software-python.zip` -> `CMS_HCC_v28_2026_T_package_v3.zip` (`115` payment HCCs, `60` non-empty hierarchy suppression rules, `11` diagnosis categories, `11` disease/disabled interactions, `164` relative factors × `7` CE segments, plus the `transform.py:103-114` **`CC223` conditional clearing rule**).
- **Test vector coverage:** `1,581` exhaustive boundary/unit vectors (every age-sex cell, every isolated HCC including `CC223` profile 666 / `idx=665` scoring `0.395`, every hierarchy rule, non-transitive `HCC62+HCC63+HCC202`, every interaction active/inactive, `D1..D10P`, and all-115-HCC saturation) + `998,419` deterministic SplitMix64 stress vectors (`8,937,097` active payment HCCs, `1,378,831` recoded/hierarchy-suppressed CCs = `13.37%` total reduction rate across `50,591` profiles affected by `CC223` recoding).
- **Class A parity:** `max |ARM64 - Python Oracle| = 4.26e-14` across all `1,000,000` profiles (`max |seg_score_sums diff| = 0.0`), with independent cross-validation directly against raw CMS zip CSVs + `transform.py` logic (`< 1e-13`) on all `1,581` unit vectors + `200` stress vectors + targeted `CC223` interaction edge cases (`CC223+CC227`, `CC223+CC224`, `CC221+CC223`).

---

## Quickstart & Reproducibility (Fresh Clone)

```bash
# 1. Install pinned Python environment
uv sync

# 2. Download gitignored primary-source data from meps.ahrq.gov / data.cms.gov / cms.gov,
#    rebuild binary packs, and verify EVERY file against committed data/manifest.json pins
#    (fails closed if any hash differs; pass --repin only to intentionally update pins)
.venv/bin/python scripts/fetch_data.py --refresh

# (Once data/raw/ is populated, default read-only offline verification takes <1s:)
# .venv/bin/python scripts/fetch_data.py

# 3. Run the full hardened verification pipeline
#    (manifest + Mach-O & matched C builds + nm/codesign/otool + pytest + ruff + live SHA-256 + leak audit)
bash scripts/verify.sh

# 4. Re-run the 15-rep interleaved benchmark suite and regenerate dark-mode charts
.venv/bin/python scripts/benchmark.py
.venv/bin/python scripts/make_charts.py
```

---

## Scope, Limitations & Where We Lose

1. **Strict Separation of Real Data (Mode 1) vs Software-Parity Test Vectors (Mode 2):**
   - Mode 1 produces real US health-economics estimates from AHRQ MEPS 2024 and CMS FY 2026 HRRP.
   - Mode 2 verifies **deterministic computational parity** with CMS-HCC V28 2026 (`v3`) relative-factor, recoding, and hierarchy logic. Public CMS PUF claims with real ICD-10-CM longitudinal histories are not bundled here; Mode 2 test vectors are explicitly high-morbidity synthetic bitmask stress tests (`mean_RAF ~ 6.9–12.8` by design to exercise `D5..D10P` and multi-condition interactions) and must **never** be interpreted as population Medicare Advantage RAF means.
   - Mode 2 covers all 7 **Continuing Enrollee (CE)** segments (`CNA`, `CPA`, `CFA`, `CND`, `CPD`, `CFD`, `INS`); **New Enrollee (NE)** models, ESRD models, and ICD-10-CM-to-CC string parsing remain outside the binary kernel scope.
2. **MEPS 2024 Noninstitutionalized Population & Coarsened Strata:**
   - MEPS `HC-256` excludes nursing-home and institutionalized populations (who represent substantial Medicare spending) and drops `49` positive-weight respondents missing self-rated health (`0` missing region; `analytic_n = 18,634`).
   - Direct case-mix strata use `K = 16` (`4` age bands × `2` sex × `2` self-rated health) rather than `K = 24` (`75+` split) or Fair/Poor child splits because uninsured seniors (`n = 13` at age `65+`) and Fair/Poor children would create empty `(group, stratum)` cells under direct standardization.
3. **CMS FY 2026 HRRP Suppression & Discharge-Weight Selection:**
   - Out of `18,330` hospital-condition pairs, CMS suppresses `6,610` (`36.1%`) due to low volume (`< 25` discharges). Among the `11,720` reported pairs, `3,683` still suppress `Number of Discharges` as `N/A`—most sharply for `READM-30-HIP-KNEE-HRRP`, where only `253 / 1,447` (`17.5%`) report numeric discharges, confounding discharge-weighted `Pred/Exp` (`0.9262`) with reporting selection relative to the unweighted average (`1.0064`).
   - CMS HRRP `Predicted` and `Expected` rates are already empirical-Bayes shrunken via hierarchical logistic models; our Mode 1 regional standardization aggregates hospital-level published rates and clusters bootstrap resamples by hospital (`Facility ID`), rather than re-estimating patient-level GLMMs from claims.
4. **Where We Lose (Honest Hardware & Engineering Tradeoffs):**
   - **Apple Silicon macOS only:** `dist/riskadjust_arm64` emits raw macOS ARM64 Mach-O with XNU `svc #0x80` syscalls. It does not run on x86_64 or Linux (use portable `baselines/c/riskadjust_c.c` there).
   - **No compute speed edge over fair algorithm-matched NEON-C on Mode 1 or Mode 2:** Once `riskadjust_c_simd.c` uses the exact same `P × 4` strip and 16-accumulator tiling on Mode 1 (`1.00x–1.01x`), plus hoisted unconditional interaction-coefficient loads (`fcsel`) and an isolated `restrict` hot kernel on Mode 2 (`0.950x` on Apple M5 Max; `0.97x` on Apple M4), Apple Clang `-O3 -mcpu=native` matches Mode 1 and **beats** hand-emitted ARM64 by `3%–5%` on Mode 2 with bit-exact parity. Raw ARM64's advantages here are binary footprint (`16.6 KB` vs `50.7 KB`), zero external toolchain/libc dependency, and bare-metal auditability.
   - **Single-threaded compute:** Both Mode 1 and Mode 2 run single-core. On multi-million-patient production batches or `B > 50,000` bootstraps, a multi-threaded `pthreads`/GCD C/Rust harness across multiple performance cores will outperform this single-core binary.
   - **Wall-clock I/O overhead on Mode 2:** For `1,000,000` V28 profiles (`24 MB` input + `8 MB` output), raw compute is `22.66 ms` on M4 (`20.56 ms` on M5 Max), while full-file private read + output write pushes wall-clock median to `32.09 ms` (vs `31.75 ms` for fair NEON-C, `0.99x` wall-clock).
   - **High-cardinality `P × G × K` memory footprint:** Mode 1 materializes dense `[P × (1+M)(K + G*K)]` PSU tables (`~2.2 MB` on MEPS and HRRP). On extreme sparse `P × G × K` problems, sparse per-observation streaming would use less memory.
   - **Zero-libc maintenance cost:** Hand-assembling `2,120` instructions yields a `16.6 KB` zero-import binary, but fair `-O3 -mcpu=native` C now matches or beats its compute latency at far lower authoring and maintenance effort.

---

## Pure ARM64+NEON vs. Rust / C (LLVM): Does It Make Sense Here?

> **Empirical Verdict (`riskadjust-silicon` — `RECLASSIFIED_PARITY` / Fair-C Wins):** **No for peak kernel speed (`0.950×` on Apple M5 Max, `0.97×` on Apple M4 against fair `-O3 -mcpu=native` NEON-C); yes only for ultra-compact zero-import Mach-O packaging (`16,637 B`) and bare-metal auditability.**
>
> **Fair-C Re-Audit Disclosure (100% Transparency):** The original published benchmark reported a **`1.43×`** Mode 2 win on Apple M5 Max (`20.56 ms` ARM64 vs `29.49 ms` `orig_c_simd`; live M5 Max re-run `19.30 ms` vs `27.39 ms` = `1.419×`, with `-mcpu=native` already present in `scripts/verify.sh:21-22`). Disassembly audit (`otool -tvj`) proved this was an **LLVM non-speculative ternary load + spill handicap** on an identical algorithm—not a hand-assembly win: `add += (v1 && v2) ? c_inter[nodis_tbl[idx].j] : 0.0` (and `v2 ? c_inter[dis_tbl[idx].j] : 0.0`) forbade Clang from speculating the load across the ternary guard, emitting data-dependent `b.eq` branches (~`7.9 ms` misprediction penalty across 1M profiles), compounded by `220` stack spills in monolithic `run_mode2_v28` without `restrict`. Hoisting `double cv = ci[...];` ahead of the ternary inside an isolated `restrict` `score_v28_hot_neon()` with stepped LUT pointers enables branchless `fcsel` and flips the result in C's favor on **both** Apple M5 Max (**`18.33 ms` vs `19.30 ms`, `0.950×`**, wall `0.952×`) and Apple M4 (**`21.94 ms` vs `22.66 ms`, `0.97×`**), with **BIT-EXACT parity (`max_abs = 0.00e+00`, `max_rel = 0.00e+00`)** across all `1,000,000` scores, 7 `seg_counts`, 7 `seg_sums`, and 7 `seg_sq_sums`. For production, cross-platform (`x86_64`/Linux), or multi-threaded deployments, standard Rust (`std::arch::aarch64`) or C (`<arm_neon.h>`) is strictly preferred.

| Comparison Dimension | Raw ARM64+NEON (this binary) | Matched NEON-C / LLVM (`-O3 -mcpu=native`) | Scalar-C (`-O3` no-vec) | High-Level Baseline |
| :--- | :--- | :--- | :--- | :--- |
| **Original Published M5 Max** (`CMS-HCC V28 1M`, `orig_c_simd`) | `20.56 ms` (`1.00×`) | `29.49 ms` (`1.43×`; live M5 Max `27.39 / 19.30 ms = 1.419×`, non-speculative ternary load + 220 spills) | `34.46 ms` (`1.68×`) | `229.76 ms` NumPy vec (`11.2×`) / `3,933 ms` row (`191×`) |
| **Verified M5 Max Fair-C Re-Audit** (`CMS-HCC V28 1M`, `RECLASSIFIED_PARITY`) | `19.30 ms` (`1.00×`) | **`18.33 ms` (`0.950×`, fair-C wins; BIT-EXACT `0.00e+00` parity)** | — | — |
| **Current Live Apple M4 Fair-C** (`CMS-HCC V28 1M`; MEPS `1.00×`, HRRP `1.01×`) | `22.66 ms` (`1.00×`) | **`21.94 ms` (`0.97×`, fair-C wins; BIT-EXACT `0.00e+00` parity)** | `38.32 ms` (`1.69×`) | `248.69 ms` NumPy vec (`11.0×`) / `4,028 ms` row (`177.7×`) |
| **Binary Footprint & Imports** | **`16,637 B`**, `135` NEON ops (`108` arith/bit + `27` `eor.16b`), **`0` libc/libm imports** | `50,656 B` (`clang`/LLVM; same backend as `rustc`) | `33,968 B` (`libm`) | Runtime + packages (`100+ MiB`) |
| **Portability, Safety & Multi-Core** | macOS Apple Silicon only; manual ABI/register/bounds audit; single-core | Cross-platform (`arm64`/`x86_64`), memory-safe in Rust, trivial `rayon`/`pthread` | Cross-platform; compiler-checked | Cross-platform; rapid prototyping |

*Cross-suite context (66 dual-audited Apple Silicon repos, `n = 62` algorithm-matched NEON-C baselines):* original published ratios showed a `1.005×` median (`1.025×` geomean, `9` clear wins `>= 1.20×`), but live Track 5 fair-C re-audit of all `9` `ARM64_CLEAR_WIN` repos on Apple M5 Max reclassified **`0 / 9`** as surviving clear wins (`RECLASSIFIED_PARITY`, fair C winning `7 / 10` audited repos), moving the 62-repo suite to **`0.990×` median**, **`0.9573×` geomean**, **IQR `[0.910×, 1.030×]`**, `0` clear wins `>= 1.20×`, `10` modest wins `1.10×–1.19×`, `28` ties `0.95×–1.09×`, and `24` LLVM wins `< 0.95×`. Across the program, **nearly 100% of the compute speedup over Python/Stata/SciPy comes from leaving interpreted runtimes, redesigning algorithms, and writing clean 128-bit NEON vectorization** — all of which Rust or C captures with full portability and zero assembly maintenance cost.

---

## License

MIT License — Copyright (c) 2026 Md Deluair Hossen.
