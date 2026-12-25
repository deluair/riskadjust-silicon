/*
 * riskadjust_c_simd.c -- 100% Fair Matched NEON-C SIMD baseline for riskadjust-silicon
 * Compiled with: clang -O3 -mcpu=native -Wall -Wextra
 *
 * Implements the EXACT same algorithms and memory layout as dist/riskadjust_arm64:
 *   - Mode 1: PSU sufficient-stat transpose into [tile][p][8] strips, L1-resident P x 4
 *     multiplier strip (m4_buf), 4-replicate x 8-double (16-accumulator float64x2_t)
 *     outer-product microkernel (vfmaq_laneq_f64), and NEON .2d 2-stratum post-reduction.
 *   - Mode 2: Official CMS-HCC V28 v3 CC223 conditional clearing rule, 128-bit init->final
 *     hierarchy suppression, NEON 128-bit popcount (vcntq_u8 + vaddvq_u8), 2-profile
 *     interleaved NEON .2d 4-accumulator byte-LUT scoring in an isolated restrict hot
 *     kernel (stepped LUT pointers), branchless flag/count LUTs, and split fast-skip
 *     disease/disabled interactions with hoisted unconditional coefficient loads (fcsel).
 *   - Identical pre-timer workspace allocation + symmetric page pre-touch, timer boundaries,
 *     0x7FF finiteness guards (no NaN variance clamping), inode-alias check, and exit codes 0..7.
 */

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

enum ExitCode {
    EC_OK = 0,
    EC_USAGE = 1,
    EC_IN_IO = 2,
    EC_BAD_FORMAT = 3,
    EC_NONFINITE_IN = 4,
    EC_OUT_IO = 5,
    EC_NONFINITE_OUT = 6,
    EC_OOM = 7
};

typedef struct {
    uint64_t m1_lo, m1_hi, m2_lo, m2_hi;
    uint64_t j;
} NodisInter;

typedef struct {
    uint64_t m2_lo, m2_hi;
    uint64_t j;
} DisInter;

typedef struct {
    const uint64_t * __restrict profiles;
    const double * __restrict coefs;
    const uint64_t * __restrict sup;
    const double * __restrict byte_lut;
    const double * __restrict flag_lut;
    const double * __restrict cnt_lut;
    double * __restrict scores;
    uint64_t * __restrict seg_counts;
    double * __restrict seg_sums;
    double * __restrict seg_sq_sums;
    const NodisInter * __restrict nodis_tbl;
    const DisInter * __restrict dis_tbl;
    uint64_t parent_lo, parent_hi;
    uint64_t nodis_any_lo, nodis_any_hi;
    uint64_t dis_any_lo, dis_any_hi;
    uint32_t n_profiles;
    int n_nodis;
    int n_dis;
} V28Ctx;

static inline uint64_t read_cntfrq(void) {
#if defined(__aarch64__)
    uint64_t v;
    __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(v));
    return v;
#else
    return 1000000000ULL;
#endif
}

static inline uint64_t read_cntvct(void) {
#if defined(__aarch64__)
    uint64_t v;
    __asm__ volatile("isb\n\tmrs %0, cntvct_el0" : "=r"(v));
    return v;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
#endif
}

static inline uint64_t ticks_to_ns(uint64_t ticks, uint64_t freq) {
    if (freq == 0) return 0;
    return (ticks / freq) * 1000000000ULL + ((ticks % freq) * 1000000000ULL) / freq;
}

static inline int is_finite_f64(double x) {
    uint64_t bits;
    memcpy(&bits, &x, sizeof(bits));
    return ((bits >> 52) & 0x7FFULL) != 0x7FFULL;
}

static inline double safe_sqrt_var(double v) {
    if (!is_finite_f64(v)) return v; /* propagate NaN / +-Inf to output guard */
    return sqrt(v < 0.0 ? 0.0 : v);
}

static void pretouch_pages(void *ptr, size_t nbytes) {
    volatile uint8_t *p = (volatile uint8_t *)ptr;
    for (size_t off = 0; off < nbytes; off += 4096) {
        p[off] = 0;
    }
    if (nbytes > 0) p[nbytes - 1] = 0;
}

static int check_all_finite(const double *arr, size_t n) {
    for (size_t i = 0; i < n; i++) {
        if (!is_finite_f64(arr[i])) return 0;
    }
    return 1;
}

static int read_full(int fd, uint8_t *buf, size_t n) {
    size_t got = 0;
    while (got < n) {
        ssize_t r = read(fd, buf + got, n - got);
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) return -1;
        got += (size_t)r;
    }
    return 0;
}

static int write_output_safe(const char *out_path, const struct stat *in_st,
                             const uint8_t *buf, size_t len) {
    int out_fd = open(out_path, O_WRONLY | O_CREAT, 0644);
    if (out_fd < 0) return EC_OUT_IO;

    struct stat out_st;
    if (fstat(out_fd, &out_st) != 0) {
        close(out_fd);
        return EC_OUT_IO;
    }
    if (out_st.st_dev == in_st->st_dev && out_st.st_ino == in_st->st_ino) {
        close(out_fd);
        return EC_OUT_IO;
    }
    if (ftruncate(out_fd, 0) != 0) {
        close(out_fd);
        return EC_OUT_IO;
    }
    size_t sent = 0;
    while (sent < len) {
        ssize_t w = write(out_fd, buf + sent, len - sent);
        if (w < 0) {
            if (errno == EINTR) continue;
            close(out_fd);
            return EC_OUT_IO;
        }
        if (w == 0) {
            close(out_fd);
            return EC_OUT_IO;
        }
        sent += (size_t)w;
    }
    if (close(out_fd) != 0) return EC_OUT_IO;
    return EC_OK;
}

static inline uint64_t splitmix64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static int run_mode1_riskstd(const uint8_t *in_buf, size_t in_len,
                             const char *out_path, const struct stat *in_st,
                             uint64_t t_start, uint64_t freq) {
    uint32_t n, m, k, g, p_part, h, p, boot_reps;
    uint64_t seed, flags;
    memcpy(&n, in_buf + 8, 4);
    memcpy(&m, in_buf + 12, 4);
    memcpy(&k, in_buf + 16, 4);
    memcpy(&g, in_buf + 20, 4);
    memcpy(&p_part, in_buf + 24, 4);
    memcpy(&h, in_buf + 28, 4);
    memcpy(&p, in_buf + 32, 4);
    memcpy(&boot_reps, in_buf + 36, 4);
    memcpy(&seed, in_buf + 40, 8);
    memcpy(&flags, in_buf + 48, 8);
    (void)flags;

    if (n == 0 || m == 0 || k == 0 || g == 0 || p_part == 0 || h == 0 || p == 0) {
        return EC_BAD_FORMAT;
    }
    if ((uint64_t)m * n > (1ULL << 30) || (uint64_t)g * k > (1ULL << 22)) {
        return EC_BAD_FORMAT;
    }

    size_t expected = 64
        + (size_t)n * 8
        + (size_t)m * n * 8
        + (size_t)n * 4
        + (size_t)n * p_part * 4
        + (size_t)n * 4
        + (size_t)h * 4
        + (size_t)h * 4;
    if (in_len != expected) return EC_BAD_FORMAT;

    const uint8_t *ptr = in_buf + 64;
    const double *w = (const double *)ptr; ptr += (size_t)n * 8;
    const double *y = (const double *)ptr; ptr += (size_t)m * n * 8;
    const uint32_t *sk = (const uint32_t *)ptr; ptr += (size_t)n * 4;
    const uint32_t *gids = (const uint32_t *)ptr; ptr += (size_t)n * p_part * 4;
    const uint32_t *psu = (const uint32_t *)ptr; ptr += (size_t)n * 4;
    const uint32_t *s_start = (const uint32_t *)ptr; ptr += (size_t)h * 4;
    const uint32_t *s_npsu = (const uint32_t *)ptr;

    for (uint32_t i = 0; i < n; i++) {
        if (!is_finite_f64(w[i]) || w[i] <= 0.0) return EC_NONFINITE_IN;
        if (sk[i] >= k || psu[i] >= p) return EC_BAD_FORMAT;
    }
    if (!check_all_finite(y, (size_t)m * n)) return EC_NONFINITE_IN;
    for (size_t i = 0; i < (size_t)n * p_part; i++) {
        if (gids[i] >= g) return EC_BAD_FORMAT;
    }
    /* Enforce exact contiguous non-overlapping PSU strata partition [0, p) */
    uint64_t cursor = 0;
    for (uint32_t s = 0; s < h; s++) {
        if (s_npsu[s] < 2) return EC_BAD_FORMAT;
        if ((uint64_t)s_start[s] != cursor) return EC_BAD_FORMAT;
        if ((uint64_t)s_npsu[s] > (uint64_t)p - cursor) return EC_BAD_FORMAT;
        cursor += s_npsu[s];
    }
    if (cursor != p) return EC_BAD_FORMAT;

    /* Allocate ALL output and workspace buffers OUTSIDE the compute timer */
    size_t n_out_f64 = (size_t)k + (size_t)m * k + (size_t)m + 12ULL * m * g + (size_t)g;
    if (n_out_f64 > (SIZE_MAX - 64) / 8) return EC_OOM;
    size_t out_bytes = 64 + n_out_f64 * 8;

    size_t gk = (size_t)g * k;
    size_t stride_ref = (size_t)k;
    size_t cols_per_layer = stride_ref + gk;
    if (cols_per_layer > SIZE_MAX / (size_t)(1 + m)) return EC_OOM;
    size_t total_cols = (size_t)(1 + m) * cols_per_layer;
    size_t padded_cols = (total_cols + 7ULL) & ~7ULL;
    size_t n_tiles = padded_cols >> 3;
    if (padded_cols > SIZE_MAX / sizeof(double) / (size_t)p) return EC_OOM;

    size_t psu_mat_elems = (size_t)p * padded_cols;
    size_t mg = (size_t)m * g;

    uint8_t *out_buf = (uint8_t *)calloc(1, out_bytes);
    double *psu_mat = (double *)calloc(psu_mat_elems, sizeof(double));
    double *psu_col = (double *)calloc(psu_mat_elems, sizeof(double));
    double *pt_tot = (double *)calloc(padded_cols, sizeof(double));
    double *z_buf = (double *)calloc((size_t)p * 2, sizeof(double));
    double *m4_buf = boot_reps > 0 ? (double *)calloc((size_t)p * 4, sizeof(double)) : NULL;
    double *rep4_buf = boot_reps > 0 ? (double *)calloc(4 * padded_cols, sizeof(double)) : NULL;
    double *sum_d = boot_reps > 0 ? (double *)calloc(mg, sizeof(double)) : NULL;
    double *sq_d = boot_reps > 0 ? (double *)calloc(mg, sizeof(double)) : NULL;
    double *sum_s = boot_reps > 0 ? (double *)calloc(mg, sizeof(double)) : NULL;
    double *sq_s = boot_reps > 0 ? (double *)calloc(mg, sizeof(double)) : NULL;
    double *pi_b = boot_reps > 0 ? (double *)calloc(k, sizeof(double)) : NULL;
    double *r_ref_b = boot_reps > 0 ? (double *)calloc(k, sizeof(double)) : NULL;

    if (!out_buf || !psu_mat || !psu_col || !pt_tot || !z_buf ||
        (boot_reps > 0 && (!m4_buf || !rep4_buf || !sum_d || !sq_d || !sum_s || !sq_s || !pi_b || !r_ref_b))) {
        free(out_buf); free(psu_mat); free(psu_col); free(pt_tot); free(z_buf);
        free(m4_buf); free(rep4_buf); free(sum_d); free(sq_d); free(sum_s); free(sq_s);
        free(pi_b); free(r_ref_b);
        return EC_OOM;
    }

    /* Symmetric page pre-touch across all 3 binaries BEFORE compute timer */
    pretouch_pages(out_buf, out_bytes);
    pretouch_pages(psu_mat, psu_mat_elems * sizeof(double));
    pretouch_pages(psu_col, psu_mat_elems * sizeof(double));
    pretouch_pages(pt_tot, padded_cols * sizeof(double));
    pretouch_pages(z_buf, (size_t)p * 2 * sizeof(double));
    if (boot_reps > 0) {
        pretouch_pages(m4_buf, (size_t)p * 4 * sizeof(double));
        pretouch_pages(rep4_buf, 4 * padded_cols * sizeof(double));
        pretouch_pages(sum_d, mg * sizeof(double));
        pretouch_pages(sq_d, mg * sizeof(double));
        pretouch_pages(sum_s, mg * sizeof(double));
        pretouch_pages(sq_s, mg * sizeof(double));
        pretouch_pages(pi_b, (size_t)k * sizeof(double));
        pretouch_pages(r_ref_b, (size_t)k * sizeof(double));
    }

    uint64_t t_comp0 = read_cntvct();

    /* 1. Aggregate persons into PSU sufficient statistics */
    for (uint32_t i = 0; i < n; i++) {
        uint32_t pi = psu[i];
        uint32_t ki = sk[i];
        double wi = w[i];
        double *row = psu_mat + (size_t)pi * padded_cols;
        row[ki] += wi;
        for (uint32_t q = 0; q < p_part; q++) {
            uint32_t gi = gids[(size_t)i * p_part + q];
            row[stride_ref + (size_t)gi * k + ki] += wi;
        }
        for (uint32_t mi = 0; mi < m; mi++) {
            double wy = wi * y[(size_t)mi * n + i];
            double *m_row = row + (size_t)(1 + mi) * cols_per_layer;
            m_row[ki] += wy;
            for (uint32_t q = 0; q < p_part; q++) {
                uint32_t gi = gids[(size_t)i * p_part + q];
                m_row[stride_ref + (size_t)gi * k + ki] += wy;
            }
        }
    }

    /* 2. Transpose psu_mat[p][padded_cols] -> psu_col[tile][p][8] & sum pt_tot via NEON */
    for (size_t t = 0; t < n_tiles; t++) {
        const double *src = psu_mat + t * 8;
        double *dst = psu_col + t * (size_t)p * 8;
#if defined(__aarch64__)
        float64x2_t a0 = vdupq_n_f64(0.0);
        float64x2_t a1 = vdupq_n_f64(0.0);
        float64x2_t a2 = vdupq_n_f64(0.0);
        float64x2_t a3 = vdupq_n_f64(0.0);
        for (uint32_t pi = 0; pi < p; pi++) {
            float64x2_t v0 = vld1q_f64(src + 0);
            float64x2_t v1 = vld1q_f64(src + 2);
            float64x2_t v2 = vld1q_f64(src + 4);
            float64x2_t v3 = vld1q_f64(src + 6);
            src += padded_cols;
            vst1q_f64(dst + 0, v0);
            vst1q_f64(dst + 2, v1);
            vst1q_f64(dst + 4, v2);
            vst1q_f64(dst + 6, v3);
            dst += 8;
            a0 = vaddq_f64(a0, v0);
            a1 = vaddq_f64(a1, v1);
            a2 = vaddq_f64(a2, v2);
            a3 = vaddq_f64(a3, v3);
        }
        vst1q_f64(pt_tot + t * 8 + 0, a0);
        vst1q_f64(pt_tot + t * 8 + 2, a1);
        vst1q_f64(pt_tot + t * 8 + 4, a2);
        vst1q_f64(pt_tot + t * 8 + 6, a3);
#else
        double acc[8] = {0};
        for (uint32_t pi = 0; pi < p; pi++) {
            for (int c = 0; c < 8; c++) {
                dst[c] = src[c];
                acc[c] += src[c];
            }
            src += padded_cols;
            dst += 8;
        }
        memcpy(pt_tot + t * 8, acc, 8 * sizeof(double));
#endif
    }

    double *op = (double *)(out_buf + 64);
    double *ref_pi = op; op += k;
    double *ref_rate = op; op += (size_t)m * k;
    double *ref_mean = op; op += m;
    double *crude_rate = op; op += mg;
    double *direct_rate = op; op += mg;
    double *indirect_sr = op; op += mg;
    double *indirect_rate = op; op += mg;
    double *taylor_se_direct = op; op += mg;
    double *taylor_se_sr = op; op += mg;
    double *boot_mean_direct = op; op += mg;
    double *boot_se_direct = op; op += mg;
    double *boot_mean_sr = op; op += mg;
    double *boot_se_sr = op; op += mg;
    double *obs_total = op; op += mg;
    double *exp_total = op; op += mg;
    double *grp_weight = op;

    const double *W_ref = pt_tot;
    const double *W_cell = pt_tot + stride_ref;
    double W_tot = 0.0;
    for (uint32_t ki = 0; ki < k; ki++) W_tot += W_ref[ki];
    for (uint32_t ki = 0; ki < k; ki++) ref_pi[ki] = W_ref[ki] / W_tot;

    for (uint32_t gi = 0; gi < g; gi++) {
        double wg = 0.0;
        for (uint32_t ki = 0; ki < k; ki++) wg += W_cell[(size_t)gi * k + ki];
        grp_weight[gi] = wg;
    }

    for (uint32_t mi = 0; mi < m; mi++) {
        const double *Y_ref = pt_tot + (size_t)(1 + mi) * cols_per_layer;
        const double *Y_cell = Y_ref + stride_ref;
        double y_tot = 0.0;
        for (uint32_t ki = 0; ki < k; ki++) {
            ref_rate[(size_t)mi * k + ki] = Y_ref[ki] / W_ref[ki];
            y_tot += Y_ref[ki];
        }
        ref_mean[mi] = y_tot / W_tot;

        for (uint32_t gi = 0; gi < g; gi++) {
            double og = 0.0, eg = 0.0, d_num = 0.0, d_den = 0.0;
            for (uint32_t ki = 0; ki < k; ki++) {
                double wgk = W_cell[(size_t)gi * k + ki];
                double ygk = Y_cell[(size_t)gi * k + ki];
                og += ygk;
                eg += wgk * ref_rate[(size_t)mi * k + ki];
                if (wgk > 0.0) {
                    d_num += ref_pi[ki] * (ygk / wgk);
                    d_den += ref_pi[ki];
                }
            }
            size_t idx = (size_t)mi * g + gi;
            obs_total[idx] = og;
            exp_total[idx] = eg;
            crude_rate[idx] = og / grp_weight[gi];
            direct_rate[idx] = d_num / d_den;
            indirect_sr[idx] = og / eg;
            indirect_rate[idx] = indirect_sr[idx] * ref_mean[mi];

            /* Fixed-reference-standard survey Taylor linearization SEs */
            double *z_p = z_buf;
            double *u_p = z_buf + p;
            double sr_val = indirect_sr[idx];
            double inv_eg = 1.0 / eg;
            for (uint32_t pi = 0; pi < p; pi++) {
                const double *prow = psu_mat + (size_t)pi * padded_cols;
                const double *pw = prow + stride_ref + (size_t)gi * k;
                const double *py = prow + (size_t)(1 + mi) * cols_per_layer + stride_ref + (size_t)gi * k;
                double zp = 0.0, up = 0.0;
                for (uint32_t ki = 0; ki < k; ki++) {
                    double wgk = W_cell[(size_t)gi * k + ki];
                    if (wgk > 0.0) {
                        double rgk = Y_cell[(size_t)gi * k + ki] / wgk;
                        zp += (ref_pi[ki] / (d_den * wgk)) * (py[ki] - rgk * pw[ki]);
                    }
                    up += py[ki] - (sr_val * ref_rate[(size_t)mi * k + ki]) * pw[ki];
                }
                z_p[pi] = zp;
                u_p[pi] = up * inv_eg;
            }
            double var_d = 0.0, var_s = 0.0;
            for (uint32_t s = 0; s < h; s++) {
                uint32_t st = s_start[s];
                uint32_t nh = s_npsu[s];
                double zm = 0.0, um = 0.0;
                for (uint32_t j = 0; j < nh; j++) {
                    zm += z_p[st + j];
                    um += u_p[st + j];
                }
                zm /= (double)nh;
                um /= (double)nh;
                double sc = (double)nh / (double)(nh - 1);
                double sd = 0.0, ss = 0.0;
                for (uint32_t j = 0; j < nh; j++) {
                    double dz = z_p[st + j] - zm;
                    double du = u_p[st + j] - um;
                    sd += dz * dz;
                    ss += du * du;
                }
                var_d += sc * sd;
                var_s += sc * ss;
            }
            taylor_se_direct[idx] = safe_sqrt_var(var_d);
            taylor_se_sr[idx] = safe_sqrt_var(var_s);
        }
    }

    /* 3. Fused 4-Replicate x 8-Double (16-Accumulator NEON) Rao-Wu PSU Bootstrap */
    if (boot_reps > 0) {
        uint64_t rng = seed;
        for (uint32_t b_base = 0; b_base < boot_reps; b_base += 4) {
            uint32_t rem = boot_reps - b_base;
            if (rem > 4) rem = 4;

            memset(m4_buf, 0, (size_t)p * 4 * sizeof(double));
            for (uint32_t r = 0; r < rem; r++) {
                for (uint32_t s = 0; s < h; s++) {
                    uint32_t st = s_start[s];
                    uint32_t nh = s_npsu[s];
                    double sc = (double)nh / (double)(nh - 1);
                    for (uint32_t d = 0; d < nh - 1; d++) {
                        uint64_t z = splitmix64_next(&rng);
                        uint32_t j = (uint32_t)(((__uint128_t)z * (uint64_t)nh) >> 64);
                        m4_buf[(size_t)(st + j) * 4 + r] += sc;
                    }
                }
            }

            /* 16-accumulator (4-replicate x 8-double) outer-product GEMM matching ARM64 */
            double *r0_out = rep4_buf + 0 * padded_cols;
            double *r1_out = rep4_buf + 1 * padded_cols;
            double *r2_out = rep4_buf + 2 * padded_cols;
            double *r3_out = rep4_buf + 3 * padded_cols;
            const double *col_ptr = psu_col;

            for (size_t t = 0; t < n_tiles; t++) {
#if defined(__aarch64__)
                float64x2_t c00 = vdupq_n_f64(0.0), c01 = vdupq_n_f64(0.0), c02 = vdupq_n_f64(0.0), c03 = vdupq_n_f64(0.0);
                float64x2_t c10 = vdupq_n_f64(0.0), c11 = vdupq_n_f64(0.0), c12 = vdupq_n_f64(0.0), c13 = vdupq_n_f64(0.0);
                float64x2_t c20 = vdupq_n_f64(0.0), c21 = vdupq_n_f64(0.0), c22 = vdupq_n_f64(0.0), c23 = vdupq_n_f64(0.0);
                float64x2_t c30 = vdupq_n_f64(0.0), c31 = vdupq_n_f64(0.0), c32 = vdupq_n_f64(0.0), c33 = vdupq_n_f64(0.0);
                const double *mp = m4_buf;
                for (uint32_t pi = 0; pi < p; pi++) {
                    float64x2_t m01 = vld1q_f64(mp + 0);
                    float64x2_t m23 = vld1q_f64(mp + 2);
                    mp += 4;
                    float64x2_t v0 = vld1q_f64(col_ptr + 0);
                    float64x2_t v1 = vld1q_f64(col_ptr + 2);
                    float64x2_t v2 = vld1q_f64(col_ptr + 4);
                    float64x2_t v3 = vld1q_f64(col_ptr + 6);
                    col_ptr += 8;
                    c00 = vfmaq_laneq_f64(c00, v0, m01, 0);
                    c01 = vfmaq_laneq_f64(c01, v1, m01, 0);
                    c02 = vfmaq_laneq_f64(c02, v2, m01, 0);
                    c03 = vfmaq_laneq_f64(c03, v3, m01, 0);
                    c10 = vfmaq_laneq_f64(c10, v0, m01, 1);
                    c11 = vfmaq_laneq_f64(c11, v1, m01, 1);
                    c12 = vfmaq_laneq_f64(c12, v2, m01, 1);
                    c13 = vfmaq_laneq_f64(c13, v3, m01, 1);
                    c20 = vfmaq_laneq_f64(c20, v0, m23, 0);
                    c21 = vfmaq_laneq_f64(c21, v1, m23, 0);
                    c22 = vfmaq_laneq_f64(c22, v2, m23, 0);
                    c23 = vfmaq_laneq_f64(c23, v3, m23, 0);
                    c30 = vfmaq_laneq_f64(c30, v0, m23, 1);
                    c31 = vfmaq_laneq_f64(c31, v1, m23, 1);
                    c32 = vfmaq_laneq_f64(c32, v2, m23, 1);
                    c33 = vfmaq_laneq_f64(c33, v3, m23, 1);
                }
                vst1q_f64(r0_out + 0, c00); vst1q_f64(r0_out + 2, c01);
                vst1q_f64(r0_out + 4, c02); vst1q_f64(r0_out + 6, c03);
                vst1q_f64(r1_out + 0, c10); vst1q_f64(r1_out + 2, c11);
                vst1q_f64(r1_out + 4, c12); vst1q_f64(r1_out + 6, c13);
                vst1q_f64(r2_out + 0, c20); vst1q_f64(r2_out + 2, c21);
                vst1q_f64(r2_out + 4, c22); vst1q_f64(r2_out + 6, c23);
                vst1q_f64(r3_out + 0, c30); vst1q_f64(r3_out + 2, c31);
                vst1q_f64(r3_out + 4, c32); vst1q_f64(r3_out + 6, c33);
#else
                double acc[4][8] = {{0}};
                for (uint32_t pi = 0; pi < p; pi++) {
                    const double *mp = m4_buf + (size_t)pi * 4;
                    for (int r = 0; r < 4; r++) {
                        double mr = mp[r];
                        for (int c = 0; c < 8; c++) acc[r][c] += mr * col_ptr[c];
                    }
                    col_ptr += 8;
                }
                memcpy(r0_out, acc[0], 8 * sizeof(double));
                memcpy(r1_out, acc[1], 8 * sizeof(double));
                memcpy(r2_out, acc[2], 8 * sizeof(double));
                memcpy(r3_out, acc[3], 8 * sizeof(double));
#endif
                r0_out += 8; r1_out += 8; r2_out += 8; r3_out += 8;
            }

            /* Reduce each of the rem replicates using matched NEON .2d 2-stratum vector loop */
            for (uint32_t r = 0; r < rem; r++) {
                const double *rbuf = rep4_buf + (size_t)r * padded_cols;
                const double *Wr = rbuf;
                const double *Wc = rbuf + stride_ref;
                double wt = 0.0;
                for (uint32_t ki = 0; ki < k; ki++) wt += Wr[ki];
                for (uint32_t ki = 0; ki < k; ki++) pi_b[ki] = Wr[ki] / wt;

                for (uint32_t mi = 0; mi < m; mi++) {
                    const double *Yr = rbuf + (size_t)(1 + mi) * cols_per_layer;
                    const double *Yc = Yr + stride_ref;
                    for (uint32_t ki = 0; ki < k; ki++) r_ref_b[ki] = Yr[ki] / Wr[ki];
                    for (uint32_t gi = 0; gi < g; gi++) {
                        const double *w_gk = Wc + (size_t)gi * k;
                        const double *y_gk = Yc + (size_t)gi * k;
                        uint32_t ki = 0;
                        double og = 0.0, eg = 0.0, d_num = 0.0, d_den = 0.0;
#if defined(__aarch64__)
                        float64x2_t vog = vdupq_n_f64(0.0);
                        float64x2_t veg = vdupq_n_f64(0.0);
                        float64x2_t vdn = vdupq_n_f64(0.0);
                        float64x2_t vdd = vdupq_n_f64(0.0);
                        float64x2_t vzero = vdupq_n_f64(0.0);
                        for (; ki + 2 <= k; ki += 2) {
                            float64x2_t vw = vld1q_f64(w_gk + ki);
                            uint64x2_t pos = vcgtq_f64(vw, vzero);
                            if (vminvq_u32(vreinterpretq_u32_u64(pos)) == 0) break;
                            float64x2_t vy = vld1q_f64(y_gk + ki);
                            float64x2_t vr = vld1q_f64(r_ref_b + ki);
                            float64x2_t vpi = vld1q_f64(pi_b + ki);
                            vog = vaddq_f64(vog, vy);
                            veg = vfmaq_f64(veg, vw, vr);
                            vdn = vfmaq_f64(vdn, vpi, vdivq_f64(vy, vw));
                            vdd = vaddq_f64(vdd, vpi);
                        }
                        og = vaddvq_f64(vog);
                        eg = vaddvq_f64(veg);
                        d_num = vaddvq_f64(vdn);
                        d_den = vaddvq_f64(vdd);
#endif
                        for (; ki < k; ki++) {
                            double wv = w_gk[ki];
                            double yv = y_gk[ki];
                            og += yv;
                            eg += wv * r_ref_b[ki];
                            if (wv > 0.0) {
                                d_num += pi_b[ki] * (yv / wv);
                                d_den += pi_b[ki];
                            }
                        }
                        double dv = d_num / d_den;
                        double sv = og / eg;
                        size_t idx = (size_t)mi * g + gi;
                        double dd = dv - direct_rate[idx];
                        double ds = sv - indirect_sr[idx];
                        sum_d[idx] += dd;
                        sq_d[idx] += dd * dd;
                        sum_s[idx] += ds;
                        sq_s[idx] += ds * ds;
                    }
                }
            }
        }

        double inv_B = 1.0 / (double)boot_reps;
        for (size_t idx = 0; idx < mg; idx++) {
            double md_off = sum_d[idx] * inv_B;
            double ms_off = sum_s[idx] * inv_B;
            boot_mean_direct[idx] = direct_rate[idx] + md_off;
            boot_mean_sr[idx] = indirect_sr[idx] + ms_off;
            if (boot_reps > 1) {
                double vd = (sq_d[idx] - (double)boot_reps * md_off * md_off) / (double)(boot_reps - 1);
                double vs = (sq_s[idx] - (double)boot_reps * ms_off * ms_off) / (double)(boot_reps - 1);
                boot_se_direct[idx] = safe_sqrt_var(vd);
                boot_se_sr[idx] = safe_sqrt_var(vs);
            }
        }
    }

    uint64_t t_comp1 = read_cntvct();
    uint64_t comp_ticks = t_comp1 - t_comp0;
    uint64_t comp_ns = ticks_to_ns(comp_ticks, freq);
    uint64_t tot_ticks = t_comp1 - t_start;

    int rc;
    if (!check_all_finite((const double *)(out_buf + 64), n_out_f64)) {
        rc = EC_NONFINITE_OUT;
    } else {
        memcpy(out_buf, "RISKO1\0\0", 8);
        memcpy(out_buf + 8, &g, 4);
        memcpy(out_buf + 12, &m, 4);
        memcpy(out_buf + 16, &k, 4);
        memcpy(out_buf + 20, &boot_reps, 4);
        memcpy(out_buf + 24, &freq, 8);
        memcpy(out_buf + 32, &comp_ticks, 8);
        memcpy(out_buf + 40, &comp_ns, 8);
        memcpy(out_buf + 48, &tot_ticks, 8);
        uint64_t zero = 0;
        memcpy(out_buf + 56, &zero, 8);
        rc = write_output_safe(out_path, in_st, out_buf, out_bytes);
    }

    free(out_buf); free(psu_mat); free(psu_col); free(pt_tot); free(z_buf);
    free(m4_buf); free(rep4_buf); free(sum_d); free(sq_d); free(sum_s); free(sq_s);
    free(pi_b); free(r_ref_b);
    return rc;
}

static __attribute__((always_inline)) inline uint32_t neon_popcnt128(uint64_t lo, uint64_t hi) {
#if defined(__aarch64__)
    uint64x2_t v = {lo, hi};
    return (uint32_t)vaddvq_u8(vcntq_u8(vreinterpretq_u8_u64(v)));
#else
    return (uint32_t)(__builtin_popcountll(lo) + __builtin_popcountll(hi));
#endif
}

static __attribute__((always_inline)) inline void apply_v28_recode_and_hier(
    uint64_t rlo, uint64_t rhi,
    uint64_t parent_lo, uint64_t parent_hi,
    const uint64_t * __restrict sup,
    uint64_t *out_hlo, uint64_t *out_hhi
) {
    /* Official CMS-HCC V28 v3 CC223 conditional clearing rule (transform.py:103-114) */
    if ((rhi & 0x760ULL) == 0ULL) {
        rhi &= ~0x80ULL;
    }
    uint64_t hlo = rlo;
    uint64_t hhi = rhi;
    uint64_t alo = rlo & parent_lo;
    while (alo) {
        int b = __builtin_ctzll(alo);
        alo &= alo - 1;
        hlo &= ~sup[b * 2];
        hhi &= ~sup[b * 2 + 1];
    }
    uint64_t ahi = rhi & parent_hi;
    while (ahi) {
        int b = 64 + __builtin_ctzll(ahi);
        ahi &= ahi - 1;
        hlo &= ~sup[b * 2];
        hhi &= ~sup[b * 2 + 1];
    }
    *out_hlo = hlo;
    *out_hhi = hhi;
}

static __attribute__((always_inline)) inline double add_interactions_split(
    double sc, uint64_t hlo, uint64_t hhi, uint64_t disabl,
    const double * __restrict ci,
    uint64_t nodis_any_lo, uint64_t nodis_any_hi,
    const NodisInter * __restrict nodis_tbl, int n_nodis,
    uint64_t dis_any_lo, uint64_t dis_any_hi,
    const DisInter * __restrict dis_tbl, int n_dis
) {
    if ((hlo & nodis_any_lo) | (hhi & nodis_any_hi)) {
        double add = 0.0;
        for (int idx = 0; idx < n_nodis; idx++) {
            uint64_t v2 = (hlo & nodis_tbl[idx].m2_lo) | (hhi & nodis_tbl[idx].m2_hi);
            uint64_t v1 = (hlo & nodis_tbl[idx].m1_lo) | (hhi & nodis_tbl[idx].m1_hi);
            /* Unconditional load before ternary allows Clang to emit branchless fcsel */
            double cv = ci[nodis_tbl[idx].j];
            add += (v1 && v2) ? cv : 0.0;
        }
        sc += add;
    }
    if (disabl && ((hlo & dis_any_lo) | (hhi & dis_any_hi))) {
        double add = 0.0;
        for (int idx = 0; idx < n_dis; idx++) {
            uint64_t v2 = (hlo & dis_tbl[idx].m2_lo) | (hhi & dis_tbl[idx].m2_hi);
            double cv = ci[dis_tbl[idx].j];
            add += v2 ? cv : 0.0;
        }
        sc += add;
    }
    return sc;
}

static __attribute__((noinline)) void score_v28_hot_neon(
    const V28Ctx * __restrict ctx,
    uint64_t * __restrict out_total_sup,
    uint64_t * __restrict out_total_act
) {
    const uint64_t * __restrict profiles = ctx->profiles;
    const double * __restrict coefs = ctx->coefs;
    const uint64_t * __restrict sup = ctx->sup;
    const double * __restrict byte_lut = ctx->byte_lut;
    const double * __restrict flag_lut = ctx->flag_lut;
    const double * __restrict cnt_lut = ctx->cnt_lut;
    double * __restrict scores = ctx->scores;
    uint64_t * __restrict seg_counts = ctx->seg_counts;
    double * __restrict seg_sums = ctx->seg_sums;
    double * __restrict seg_sq_sums = ctx->seg_sq_sums;
    const NodisInter * __restrict nodis_tbl = ctx->nodis_tbl;
    const DisInter * __restrict dis_tbl = ctx->dis_tbl;
    const uint64_t parent_lo = ctx->parent_lo;
    const uint64_t parent_hi = ctx->parent_hi;
    const uint64_t nodis_any_lo = ctx->nodis_any_lo;
    const uint64_t nodis_any_hi = ctx->nodis_any_hi;
    const uint64_t dis_any_lo = ctx->dis_any_lo;
    const uint64_t dis_any_hi = ctx->dis_any_hi;
    const uint32_t n_profiles = ctx->n_profiles;
    const int n_nodis = ctx->n_nodis;
    const int n_dis = ctx->n_dis;

    uint64_t total_sup = 0, total_act = 0;
    uint32_t i = 0;

    /* 2-profile interleaved NEON .2d scoring matching dist/riskadjust_arm64 */
    for (; i + 1 < n_profiles; i += 2) {
        const uint64_t *p = profiles + (size_t)i * 3;
        uint64_t rlo_a = p[0];
        uint64_t rhi_a = p[1];
        uint64_t meta_a = p[2];
        uint64_t rlo_b = p[3];
        uint64_t rhi_b = p[4];
        uint64_t meta_b = p[5];

        uint32_t raw_sum = neon_popcnt128(rlo_a, rhi_a) + neon_popcnt128(rlo_b, rhi_b);

        uint64_t hlo_a, hhi_a, hlo_b, hhi_b;
        apply_v28_recode_and_hier(rlo_a, rhi_a, parent_lo, parent_hi, sup, &hlo_a, &hhi_a);
        apply_v28_recode_and_hier(rlo_b, rhi_b, parent_lo, parent_hi, sup, &hlo_b, &hhi_b);

        uint32_t act_a = neon_popcnt128(hlo_a, hhi_a);
        uint32_t act_b = neon_popcnt128(hlo_b, hhi_b);
        uint32_t act_sum = act_a + act_b;
        total_act += (uint64_t)act_sum;
        total_sup += (uint64_t)(raw_sum - act_sum);

        uint32_t seg_a = (uint32_t)(meta_a & 7ULL);
        uint32_t seg_b = (uint32_t)(meta_b & 7ULL);
        const double *c_a = coefs + (size_t)seg_a * 164;
        const double *c_b = coefs + (size_t)seg_b * 164;
        const double *lut_a = byte_lut + (size_t)seg_a * (15 * 256);
        const double *lut_b = byte_lut + (size_t)seg_b * (15 * 256);

        uint32_t cc_a = act_a > 10 ? 10 : act_a;
        uint32_t cc_b = act_b > 10 ? 10 : act_b;

#if defined(__aarch64__)
        float64x2_t v0 = {c_a[(meta_a >> 3) & 31ULL], c_b[(meta_b >> 3) & 31ULL]};
        float64x2_t v1 = {flag_lut[seg_a * 16 + ((meta_a >> 8) & 15ULL)],
                          flag_lut[seg_b * 16 + ((meta_b >> 8) & 15ULL)]};
        float64x2_t v2 = {cnt_lut[seg_a * 16 + cc_a], cnt_lut[seg_b * 16 + cc_b]};
        float64x2_t v3 = vdupq_n_f64(0.0);

        #define ACC_BYTE_STEP(VA, VB, SH, VACC) do { \
            float64x2_t _t = {lut_a[((VA) >> (SH)) & 0xFFULL], \
                              lut_b[((VB) >> (SH)) & 0xFFULL]}; \
            lut_a += 256; \
            lut_b += 256; \
            (VACC) = vaddq_f64((VACC), _t); \
        } while (0)

        ACC_BYTE_STEP(hlo_a, hlo_b, 0,  v0);
        ACC_BYTE_STEP(hlo_a, hlo_b, 8,  v1);
        ACC_BYTE_STEP(hlo_a, hlo_b, 16, v2);
        ACC_BYTE_STEP(hlo_a, hlo_b, 24, v3);
        ACC_BYTE_STEP(hlo_a, hlo_b, 32, v0);
        ACC_BYTE_STEP(hlo_a, hlo_b, 40, v1);
        ACC_BYTE_STEP(hlo_a, hlo_b, 48, v2);
        ACC_BYTE_STEP(hlo_a, hlo_b, 56, v3);
        ACC_BYTE_STEP(hhi_a, hhi_b, 0,  v0);
        ACC_BYTE_STEP(hhi_a, hhi_b, 8,  v1);
        ACC_BYTE_STEP(hhi_a, hhi_b, 16, v2);
        ACC_BYTE_STEP(hhi_a, hhi_b, 24, v3);
        ACC_BYTE_STEP(hhi_a, hhi_b, 32, v0);
        ACC_BYTE_STEP(hhi_a, hhi_b, 40, v1);
        {
            float64x2_t _t = {lut_a[(hhi_a >> 48) & 0xFFULL],
                              lut_b[(hhi_b >> 48) & 0xFFULL]};
            v2 = vaddq_f64(v2, _t);
        }
        #undef ACC_BYTE_STEP

        float64x2_t vsum = vaddq_f64(vaddq_f64(v0, v1), vaddq_f64(v2, v3));
        double sc_a = vgetq_lane_f64(vsum, 0);
        double sc_b = vgetq_lane_f64(vsum, 1);
#else
        double sc_a = c_a[(meta_a >> 3) & 31ULL] + flag_lut[seg_a * 16 + ((meta_a >> 8) & 15ULL)] + cnt_lut[seg_a * 16 + cc_a];
        double sc_b = c_b[(meta_b >> 3) & 31ULL] + flag_lut[seg_b * 16 + ((meta_b >> 8) & 15ULL)] + cnt_lut[seg_b * 16 + cc_b];
        for (int j = 0; j < 8; j++) {
            sc_a += lut_a[(hlo_a >> (j * 8)) & 0xFFULL];
            sc_b += lut_b[(hlo_b >> (j * 8)) & 0xFFULL];
            lut_a += 256;
            lut_b += 256;
        }
        for (int j = 0; j < 7; j++) {
            sc_a += lut_a[(hhi_a >> (j * 8)) & 0xFFULL];
            sc_b += lut_b[(hhi_b >> (j * 8)) & 0xFFULL];
            lut_a += 256;
            lut_b += 256;
        }
#endif

        sc_a = add_interactions_split(
            sc_a, hlo_a, hhi_a, (meta_a >> 12) & 1ULL, c_a + 153,
            nodis_any_lo, nodis_any_hi, nodis_tbl, n_nodis,
            dis_any_lo, dis_any_hi, dis_tbl, n_dis
        );
        sc_b = add_interactions_split(
            sc_b, hlo_b, hhi_b, (meta_b >> 12) & 1ULL, c_b + 153,
            nodis_any_lo, nodis_any_hi, nodis_tbl, n_nodis,
            dis_any_lo, dis_any_hi, dis_tbl, n_dis
        );

#if defined(__aarch64__)
        float64x2_t vout = {sc_a, sc_b};
        vst1q_f64(scores + i, vout);
#else
        scores[i] = sc_a;
        scores[i + 1] = sc_b;
#endif
        seg_counts[seg_a] += 1;
        seg_sums[seg_a] += sc_a;
        seg_sq_sums[seg_a] += sc_a * sc_a;
        seg_counts[seg_b] += 1;
        seg_sums[seg_b] += sc_b;
        seg_sq_sums[seg_b] += sc_b * sc_b;
    }

    /* Odd tail profile */
    if (i < n_profiles) {
        const uint64_t *p = profiles + (size_t)i * 3;
        uint64_t rlo = p[0];
        uint64_t rhi = p[1];
        uint64_t meta = p[2];

        uint32_t raw_cnt = neon_popcnt128(rlo, rhi);
        uint64_t hlo, hhi;
        apply_v28_recode_and_hier(rlo, rhi, parent_lo, parent_hi, sup, &hlo, &hhi);
        uint32_t act_cnt = neon_popcnt128(hlo, hhi);
        total_act += act_cnt;
        total_sup += (raw_cnt - act_cnt);

        uint32_t seg = (uint32_t)(meta & 7ULL);
        const double *c = coefs + (size_t)seg * 164;
        const double *lut = byte_lut + (size_t)seg * (15 * 256);
        uint32_t cc = act_cnt > 10 ? 10 : act_cnt;

        double sc = c[(meta >> 3) & 31ULL]
                  + flag_lut[seg * 16 + ((meta >> 8) & 15ULL)]
                  + cnt_lut[seg * 16 + cc];
        for (int j = 0; j < 8; j++) {
            sc += lut[(hlo >> (j * 8)) & 0xFFULL];
            lut += 256;
        }
        for (int j = 0; j < 7; j++) {
            sc += lut[(hhi >> (j * 8)) & 0xFFULL];
            lut += 256;
        }
        sc = add_interactions_split(
            sc, hlo, hhi, (meta >> 12) & 1ULL, c + 153,
            nodis_any_lo, nodis_any_hi, nodis_tbl, n_nodis,
            dis_any_lo, dis_any_hi, dis_tbl, n_dis
        );
        scores[i] = sc;
        seg_counts[seg] += 1;
        seg_sums[seg] += sc;
        seg_sq_sums[seg] += sc * sc;
    }

    *out_total_sup = total_sup;
    *out_total_act = total_act;
}

static int run_mode2_v28(const uint8_t *in_buf, size_t in_len,
                         const char *out_path, const struct stat *in_st,
                         uint64_t t_start, uint64_t freq) {
    uint32_t n_profiles, n_segs, n_hccs, n_cats, n_inters, n_terms;
    memcpy(&n_profiles, in_buf + 8, 4);
    memcpy(&n_segs, in_buf + 12, 4);
    memcpy(&n_hccs, in_buf + 16, 4);
    memcpy(&n_cats, in_buf + 20, 4);
    memcpy(&n_inters, in_buf + 24, 4);
    memcpy(&n_terms, in_buf + 28, 4);

    if (n_profiles == 0 || n_segs != 7 || n_hccs != 115 || n_cats != 11 ||
        n_inters != 11 || n_terms != 164) {
        return EC_BAD_FORMAT;
    }
    size_t expected = 64
        + (size_t)7 * 164 * 8
        + (size_t)128 * 2 * 8
        + (size_t)11 * 4 * 8
        + (size_t)16 * 4
        + (size_t)n_profiles * 24;
    if (in_len != expected) return EC_BAD_FORMAT;

    const uint8_t *ptr = in_buf + 64;
    const double *coefs = (const double *)ptr; ptr += 7 * 164 * 8;
    const uint64_t *sup = (const uint64_t *)ptr; ptr += 128 * 2 * 8;
    const uint64_t *imasks = (const uint64_t *)ptr; ptr += 11 * 4 * 8;
    const uint32_t *iflags = (const uint32_t *)ptr; ptr += 16 * 4;
    const uint64_t *profiles = (const uint64_t *)ptr;

    if (!check_all_finite(coefs, 7 * 164)) return EC_NONFINITE_IN;

    const uint64_t hi_invalid_mask = ~((1ULL << 51) - 1ULL);
    for (uint32_t i = 0; i < n_profiles; i++) {
        uint64_t rhi = profiles[(size_t)i * 3 + 1];
        uint64_t meta = profiles[(size_t)i * 3 + 2];
        if ((rhi & hi_invalid_mask) != 0) return EC_BAD_FORMAT;
        if ((meta & 7ULL) >= 7ULL) return EC_BAD_FORMAT;
        if (((meta >> 3) & 31ULL) >= 24ULL) return EC_BAD_FORMAT;
        if ((meta >> 13) != 0ULL) return EC_BAD_FORMAT;
    }

    size_t out_bytes = 64 + 7 * 8 + 7 * 8 + 7 * 8 + (size_t)n_profiles * 8;
    size_t lut_bytes = (size_t)7 * 15 * 256 * sizeof(double);
    uint8_t *out_buf = (uint8_t *)calloc(1, out_bytes);
    double *byte_lut = (double *)calloc(7 * 15 * 256, sizeof(double));
    double *flag_lut = (double *)calloc(7 * 16, sizeof(double));
    double *cnt_lut = (double *)calloc(7 * 16, sizeof(double));
    if (!out_buf || !byte_lut || !flag_lut || !cnt_lut) {
        free(out_buf); free(byte_lut); free(flag_lut); free(cnt_lut);
        return EC_OOM;
    }
    pretouch_pages(out_buf, out_bytes);
    pretouch_pages(byte_lut, lut_bytes);
    pretouch_pages(flag_lut, 7 * 16 * sizeof(double));
    pretouch_pages(cnt_lut, 7 * 16 * sizeof(double));

    uint64_t *seg_counts = (uint64_t *)(out_buf + 64);
    double *seg_sums = (double *)(out_buf + 64 + 56);
    double *seg_sq_sums = (double *)(out_buf + 64 + 112);
    double *scores = (double *)(out_buf + 64 + 168);

    uint64_t t_comp0 = read_cntvct();

    uint64_t parent_lo = 0, parent_hi = 0;
    for (int b = 0; b < 115; b++) {
        if ((sup[b * 2] | sup[b * 2 + 1]) != 0) {
            if (b < 64) parent_lo |= (1ULL << b);
            else parent_hi |= (1ULL << (b - 64));
        }
    }

    NodisInter nodis_tbl[11];
    DisInter dis_tbl[11];
    int n_nodis = 0, n_dis = 0;
    uint64_t nodis_any_lo = 0, nodis_any_hi = 0;
    uint64_t dis_any_lo = 0, dis_any_hi = 0;
    for (int j = 0; j < 11; j++) {
        uint64_t m1_lo = imasks[j * 4 + 0], m1_hi = imasks[j * 4 + 1];
        uint64_t m2_lo = imasks[j * 4 + 2], m2_hi = imasks[j * 4 + 3];
        if (iflags[j] == 0) {
            nodis_tbl[n_nodis++] = (NodisInter){m1_lo, m1_hi, m2_lo, m2_hi, (uint64_t)j};
            nodis_any_lo |= m2_lo;
            nodis_any_hi |= m2_hi;
        } else {
            dis_tbl[n_dis++] = (DisInter){m2_lo, m2_hi, (uint64_t)j};
            dis_any_lo |= m2_lo;
            dis_any_hi |= m2_hi;
        }
    }

    for (int s = 0; s < 7; s++) {
        const double *c_s = coefs + (size_t)s * 164;
        double *fl = flag_lut + (size_t)s * 16;
        for (int f = 0; f < 16; f++) {
            double v = 0.0;
            if (f & 1) v += c_s[24];
            if (f & 2) v += c_s[25];
            if (f & 4) v += c_s[26];
            if (f & 8) v += c_s[27];
            fl[f] = v;
        }
        double *cl = cnt_lut + (size_t)s * 16;
        cl[0] = 0.0;
        for (int cc = 1; cc <= 10; cc++) cl[cc] = c_s[142 + cc];

        const double *hc = c_s + 28;
        for (int j = 0; j < 15; j++) {
            double *tbl = byte_lut + ((size_t)s * 15 + j) * 256;
            tbl[0] = 0.0;
            for (int bit = 0; bit < 8; bit++) {
                int hidx = j * 8 + bit;
                double cv = (hidx < 115) ? hc[hidx] : 0.0;
                int step = 1 << bit;
                for (int p_idx = 0; p_idx < step; p_idx++) {
                    tbl[p_idx + step] = tbl[p_idx] + cv;
                }
            }
        }
    }

    uint64_t total_sup = 0, total_act = 0;
    V28Ctx ctx = {
        .profiles = profiles,
        .coefs = coefs,
        .sup = sup,
        .byte_lut = byte_lut,
        .flag_lut = flag_lut,
        .cnt_lut = cnt_lut,
        .scores = scores,
        .seg_counts = seg_counts,
        .seg_sums = seg_sums,
        .seg_sq_sums = seg_sq_sums,
        .nodis_tbl = nodis_tbl,
        .dis_tbl = dis_tbl,
        .parent_lo = parent_lo,
        .parent_hi = parent_hi,
        .nodis_any_lo = nodis_any_lo,
        .nodis_any_hi = nodis_any_hi,
        .dis_any_lo = dis_any_lo,
        .dis_any_hi = dis_any_hi,
        .n_profiles = n_profiles,
        .n_nodis = n_nodis,
        .n_dis = n_dis,
    };
    score_v28_hot_neon(&ctx, &total_sup, &total_act);

    uint64_t t_comp1 = read_cntvct();
    uint64_t comp_ticks = t_comp1 - t_comp0;
    uint64_t comp_ns = ticks_to_ns(comp_ticks, freq);
    uint64_t tot_ticks = t_comp1 - t_start;

    int rc;
    if (!check_all_finite(seg_sums, 7) || !check_all_finite(seg_sq_sums, 7) ||
        !check_all_finite(scores, n_profiles)) {
        rc = EC_NONFINITE_OUT;
    } else {
        memcpy(out_buf, "V28O1\0\0\0", 8);
        memcpy(out_buf + 8, &n_profiles, 4);
        memcpy(out_buf + 12, &n_segs, 4);
        memcpy(out_buf + 16, &freq, 8);
        memcpy(out_buf + 24, &comp_ticks, 8);
        memcpy(out_buf + 32, &comp_ns, 8);
        memcpy(out_buf + 40, &tot_ticks, 8);
        memcpy(out_buf + 48, &total_sup, 8);
        memcpy(out_buf + 56, &total_act, 8);
        rc = write_output_safe(out_path, in_st, out_buf, out_bytes);
    }

    free(cnt_lut);
    free(flag_lut);
    free(byte_lut);
    free(out_buf);
    return rc;
}

int main(int argc, char **argv) {
    if (argc != 3) return EC_USAGE;

    uint64_t freq = read_cntfrq();
    uint64_t t_start = read_cntvct();

    int in_fd = open(argv[1], O_RDONLY);
    if (in_fd < 0) return EC_IN_IO;

    struct stat in_st;
    if (fstat(in_fd, &in_st) != 0) {
        close(in_fd);
        return EC_IN_IO;
    }
    if (in_st.st_size < 0) {
        close(in_fd);
        return EC_IN_IO;
    }
    if (in_st.st_size < 64) {
        close(in_fd);
        return EC_BAD_FORMAT;
    }
    size_t in_len = (size_t)in_st.st_size;
    uint8_t *in_buf = (uint8_t *)malloc(in_len);
    if (!in_buf) {
        close(in_fd);
        return EC_OOM;
    }
    if (read_full(in_fd, in_buf, in_len) != 0) {
        free(in_buf);
        close(in_fd);
        return EC_IN_IO;
    }
    if (close(in_fd) != 0) {
        free(in_buf);
        return EC_IN_IO;
    }

    int rc;
    if (memcmp(in_buf, "RISKSTD1", 8) == 0) {
        rc = run_mode1_riskstd(in_buf, in_len, argv[2], &in_st, t_start, freq);
    } else if (memcmp(in_buf, "CMSV2801", 8) == 0) {
        rc = run_mode2_v28(in_buf, in_len, argv[2], &in_st, t_start, freq);
    } else {
        rc = EC_BAD_FORMAT;
    }

    free(in_buf);
    return rc;
}
