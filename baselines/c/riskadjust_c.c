/*
 * riskadjust_c.c -- Matched Scalar-C reference baseline for riskadjust-silicon
 * Compiled with: clang -O3 -fno-tree-vectorize -fno-slp-vectorize -Wall -Wextra
 *
 * Implements identical RISKSTD1 (Mode 1) and CMSV2801 (Mode 2, including CMS-HCC V28 v3
 * CC223 conditional clearing rule) contracts, identical SplitMix64 + UMULH Rao-Wu PSU
 * bootstrap, identical finiteness (NaN / +-Inf 0x7FF) guards on inputs and outputs,
 * identical pre-timer workspace allocation + symmetric page pre-touch, private input copy,
 * open-without-O_TRUNC + fstat (st_dev, st_ino) aliasing check + ftruncate + checked close,
 * and exact deterministic exit codes 0..7.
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

    /* Validate inputs */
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
    if (total_cols > SIZE_MAX / sizeof(double) / (size_t)p) return EC_OOM;

    size_t psu_mat_elems = (size_t)p * total_cols;
    size_t mg = (size_t)m * g;

    uint8_t *out_buf = (uint8_t *)calloc(1, out_bytes);
    double *psu_mat = (double *)calloc(psu_mat_elems, sizeof(double));
    double *pt_tot = (double *)calloc(total_cols, sizeof(double));
    double *z_buf = (double *)calloc((size_t)p * 2, sizeof(double));
    double *m_row = boot_reps > 0 ? (double *)calloc(p, sizeof(double)) : NULL;
    double *rep_buf = boot_reps > 0 ? (double *)calloc(total_cols, sizeof(double)) : NULL;
    double *sum_d = boot_reps > 0 ? (double *)calloc(mg, sizeof(double)) : NULL;
    double *sq_d = boot_reps > 0 ? (double *)calloc(mg, sizeof(double)) : NULL;
    double *sum_s = boot_reps > 0 ? (double *)calloc(mg, sizeof(double)) : NULL;
    double *sq_s = boot_reps > 0 ? (double *)calloc(mg, sizeof(double)) : NULL;
    double *pi_b = boot_reps > 0 ? (double *)calloc(k, sizeof(double)) : NULL;
    double *r_ref_b = boot_reps > 0 ? (double *)calloc(k, sizeof(double)) : NULL;

    if (!out_buf || !psu_mat || !pt_tot || !z_buf ||
        (boot_reps > 0 && (!m_row || !rep_buf || !sum_d || !sq_d || !sum_s || !sq_s || !pi_b || !r_ref_b))) {
        free(out_buf); free(psu_mat); free(pt_tot); free(z_buf);
        free(m_row); free(rep_buf); free(sum_d); free(sq_d); free(sum_s); free(sq_s);
        free(pi_b); free(r_ref_b);
        return EC_OOM;
    }

    /* Symmetric page pre-touch across all 3 binaries BEFORE compute timer */
    pretouch_pages(out_buf, out_bytes);
    pretouch_pages(psu_mat, psu_mat_elems * sizeof(double));
    pretouch_pages(pt_tot, total_cols * sizeof(double));
    pretouch_pages(z_buf, (size_t)p * 2 * sizeof(double));
    if (boot_reps > 0) {
        pretouch_pages(m_row, (size_t)p * sizeof(double));
        pretouch_pages(rep_buf, total_cols * sizeof(double));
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
        double *row = psu_mat + (size_t)pi * total_cols;
        row[ki] += wi;
        for (uint32_t q = 0; q < p_part; q++) {
            uint32_t gi = gids[(size_t)i * p_part + q];
            row[stride_ref + (size_t)gi * k + ki] += wi;
        }
        for (uint32_t mi = 0; mi < m; mi++) {
            double wy = wi * y[(size_t)mi * n + i];
            double *m_layer = row + (size_t)(1 + mi) * cols_per_layer;
            m_layer[ki] += wy;
            for (uint32_t q = 0; q < p_part; q++) {
                uint32_t gi = gids[(size_t)i * p_part + q];
                m_layer[stride_ref + (size_t)gi * k + ki] += wy;
            }
        }
    }

    /* 2. Sum across PSUs for point totals */
    for (uint32_t pi = 0; pi < p; pi++) {
        const double *row = psu_mat + (size_t)pi * total_cols;
        for (size_t c = 0; c < total_cols; c++) pt_tot[c] += row[c];
    }

    /* Output slices */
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
                const double *prow = psu_mat + (size_t)pi * total_cols;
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

    /* 3. Rao-Wu Stratified-Cluster PSU Bootstrap (L1-resident P-strip, zero B*P alloc) */
    if (boot_reps > 0) {
        uint64_t rng = seed;
        for (uint32_t b = 0; b < boot_reps; b++) {
            memset(m_row, 0, (size_t)p * sizeof(double));
            for (uint32_t s = 0; s < h; s++) {
                uint32_t st = s_start[s];
                uint32_t nh = s_npsu[s];
                double sc = (double)nh / (double)(nh - 1);
                for (uint32_t d = 0; d < nh - 1; d++) {
                    uint64_t z = splitmix64_next(&rng);
                    uint32_t j = (uint32_t)(((__uint128_t)z * (uint64_t)nh) >> 64);
                    m_row[st + j] += sc;
                }
            }

            memset(rep_buf, 0, total_cols * sizeof(double));
            for (uint32_t pi = 0; pi < p; pi++) {
                double mp = m_row[pi];
                if (mp == 0.0) continue;
                const double *prow = psu_mat + (size_t)pi * total_cols;
                for (size_t c = 0; c < total_cols; c++) {
                    rep_buf[c] += mp * prow[c];
                }
            }
            const double *Wr = rep_buf;
            const double *Wc = rep_buf + stride_ref;
            double wt = 0.0;
            for (uint32_t ki = 0; ki < k; ki++) wt += Wr[ki];
            for (uint32_t ki = 0; ki < k; ki++) pi_b[ki] = Wr[ki] / wt;

            for (uint32_t mi = 0; mi < m; mi++) {
                const double *Yr = rep_buf + (size_t)(1 + mi) * cols_per_layer;
                const double *Yc = Yr + stride_ref;
                for (uint32_t ki = 0; ki < k; ki++) r_ref_b[ki] = Yr[ki] / Wr[ki];
                for (uint32_t gi = 0; gi < g; gi++) {
                    double og = 0.0, eg = 0.0, d_num = 0.0, d_den = 0.0;
                    const double *w_gk = Wc + (size_t)gi * k;
                    const double *y_gk = Yc + (size_t)gi * k;
                    for (uint32_t ki = 0; ki < k; ki++) {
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

    free(out_buf); free(psu_mat); free(pt_tot); free(z_buf);
    free(m_row); free(rep_buf); free(sum_d); free(sq_d); free(sum_s); free(sq_s);
    free(pi_b); free(r_ref_b);
    return rc;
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
    if (!out_buf || !byte_lut) {
        free(out_buf); free(byte_lut);
        return EC_OOM;
    }
    pretouch_pages(out_buf, out_bytes);
    pretouch_pages(byte_lut, lut_bytes);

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

    for (int s = 0; s < 7; s++) {
        const double *hc = coefs + s * 164 + 28;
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
    for (uint32_t i = 0; i < n_profiles; i++) {
        uint64_t rlo = profiles[(size_t)i * 3 + 0];
        uint64_t rhi = profiles[(size_t)i * 3 + 1];
        uint64_t meta = profiles[(size_t)i * 3 + 2];

        uint32_t raw_cnt = (uint32_t)(__builtin_popcountll(rlo) + __builtin_popcountll(rhi));

        /* Official CMS-HCC V28 v3 CC223 conditional clearing rule (transform.py:103-114):
         * Clear CC223 (bit 71 -> rhi bit 7, 0x80) unless any of {CC221,222,224,225,226}
         * (rhi bits {5,6,8,9,10}, mask 0x760) is present, BEFORE hierarchy suppression. */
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

        uint32_t act_cnt = (uint32_t)(__builtin_popcountll(hlo) + __builtin_popcountll(hhi));
        total_act += act_cnt;
        total_sup += (raw_cnt - act_cnt);

        uint32_t seg = (uint32_t)(meta & 7ULL);
        uint32_t age_sex = (uint32_t)((meta >> 3) & 31ULL);
        const double *c = coefs + (size_t)seg * 164;

        double sc = c[age_sex];
        if ((meta >> 8) & 1ULL) sc += c[24];
        if ((meta >> 9) & 1ULL) sc += c[25];
        if ((meta >> 10) & 1ULL) sc += c[26];
        if ((meta >> 11) & 1ULL) sc += c[27];

        const double *lut = byte_lut + (size_t)seg * (15 * 256);
        sc += lut[0 * 256 + ((hlo >> 0) & 0xFF)]
            + lut[1 * 256 + ((hlo >> 8) & 0xFF)]
            + lut[2 * 256 + ((hlo >> 16) & 0xFF)]
            + lut[3 * 256 + ((hlo >> 24) & 0xFF)]
            + lut[4 * 256 + ((hlo >> 32) & 0xFF)]
            + lut[5 * 256 + ((hlo >> 40) & 0xFF)]
            + lut[6 * 256 + ((hlo >> 48) & 0xFF)]
            + lut[7 * 256 + ((hlo >> 56) & 0xFF)]
            + lut[8 * 256 + ((hhi >> 0) & 0xFF)]
            + lut[9 * 256 + ((hhi >> 8) & 0xFF)]
            + lut[10 * 256 + ((hhi >> 16) & 0xFF)]
            + lut[11 * 256 + ((hhi >> 24) & 0xFF)]
            + lut[12 * 256 + ((hhi >> 32) & 0xFF)]
            + lut[13 * 256 + ((hhi >> 40) & 0xFF)]
            + lut[14 * 256 + ((hhi >> 48) & 0xFF)];

        if (act_cnt > 0) {
            uint32_t cc = act_cnt > 10 ? 10 : act_cnt;
            sc += c[142 + cc];
        }

        uint64_t disabl = (meta >> 12) & 1ULL;
        for (int j = 0; j < 11; j++) {
            uint64_t v2 = (hlo & imasks[j * 4 + 2]) | (hhi & imasks[j * 4 + 3]);
            if (!v2) continue;
            uint64_t v1 = iflags[j] ? disabl : ((hlo & imasks[j * 4 + 0]) | (hhi & imasks[j * 4 + 1]));
            if (v1) sc += c[153 + j];
        }

        scores[i] = sc;
        seg_counts[seg] += 1;
        seg_sums[seg] += sc;
        seg_sq_sums[seg] += sc * sc;
    }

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
