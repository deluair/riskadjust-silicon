"""Independent Python/NumPy reference oracle for riskadjust-silicon.

Implements:
  - Mode 1 (RISKSTD1): Direct & Indirect Case-Mix Standardization, Predicted-to-Expected /
    Observed-to-Expected Standardized Ratios, Fixed-Reference-Standard Stratified-Cluster
    Taylor Linearization SEs, Full-Re-estimation Linearization SEs, and exact Stratified-Cluster
    Rao-Wu PSU Bootstrap (SplitMix64 + UMULH range reduction).
  - Mode 2 (CMSV2801): Exact CMS-HCC V28 (2026 Midyear/Final, v3) CC223 conditional clearing
    rule (transform.py:103-114), 115-HCC hierarchy suppression (init -> final semantics matching
    official CMS Python software), D1..D10P payment HCC count indicators, 11 disease/disabled
    interactions, and 7-segment Continuing Enrollee (CNA/CPA/CFA/CND/CPD/CFD/INS) RAF scoring.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass

import numpy as np

RISKSTD_IN_MAGIC = b"RISKSTD1"
RISKSTD_OUT_MAGIC = b"RISKO1\x00\x00"
V28_IN_MAGIC = b"CMSV2801"
V28_OUT_MAGIC = b"V28O1\x00\x00\x00"

MASK64 = (1 << 64) - 1


@dataclass
class RiskStdInput:
    n: int
    m: int
    k: int
    g: int
    p_part: int
    h: int
    p: int
    boot_reps: int
    seed: int
    flags: int
    w: np.ndarray
    y: np.ndarray
    stratum_k: np.ndarray
    group_ids: np.ndarray
    psu_id: np.ndarray
    stratum_start: np.ndarray
    stratum_npsu: np.ndarray


@dataclass
class RiskStdOutput:
    g: int
    m: int
    k: int
    boot_reps: int
    cntfrq_hz: int
    compute_ticks: int
    compute_ns: int
    total_ticks: int
    ref_pi: np.ndarray
    ref_rate: np.ndarray
    ref_mean: np.ndarray
    crude_rate: np.ndarray
    direct_rate: np.ndarray
    indirect_sr: np.ndarray
    indirect_rate: np.ndarray
    taylor_se_direct: np.ndarray
    taylor_se_sr: np.ndarray
    boot_mean_direct: np.ndarray
    boot_se_direct: np.ndarray
    boot_mean_sr: np.ndarray
    boot_se_sr: np.ndarray
    obs_total: np.ndarray
    exp_total: np.ndarray
    grp_weight: np.ndarray


@dataclass
class V28Input:
    n_profiles: int
    n_segs: int
    n_hccs: int
    n_cats: int
    n_inters: int
    n_terms: int
    flags: int
    coefs: np.ndarray          # (7, 164) f64
    suppress_masks: np.ndarray # (128, 2) u64
    inter_masks: np.ndarray    # (11, 4) u64
    inter_flags: np.ndarray    # (16,) u32
    profiles: np.ndarray       # (N, 3) u64: raw_lo, raw_hi, meta


@dataclass
class V28Output:
    n_profiles: int
    n_segs: int
    cntfrq_hz: int
    compute_ticks: int
    compute_ns: int
    total_ticks: int
    total_suppressed_hccs: int
    total_active_hccs: int
    seg_counts: np.ndarray
    seg_score_sums: np.ndarray
    seg_score_sq_sums: np.ndarray
    scores: np.ndarray


def parse_riskstd_input(buf: bytes) -> RiskStdInput:
    if len(buf) < 64:
        raise ValueError("Input shorter than 64-byte header")
    magic, n, m, k, g, p_part, h, p, boot_reps, seed, flags, _res = struct.unpack(
        "<8sIIIIIIIIQQQ", buf[:64]
    )
    if magic != RISKSTD_IN_MAGIC:
        raise ValueError(f"Bad RISKSTD1 magic: {magic!r}")
    off = 64

    def take(count: int, dtype: str) -> np.ndarray:
        nonlocal off
        itemsize = np.dtype(dtype).itemsize
        end = off + count * itemsize
        arr = np.frombuffer(buf, dtype=dtype, count=count, offset=off).copy()
        off = end
        return arr

    w = take(n, "<f8")
    y = take(m * n, "<f8").reshape(m, n)
    stratum_k = take(n, "<u4")
    group_ids = take(n * p_part, "<u4").reshape(n, p_part)
    psu_id = take(n, "<u4")
    stratum_start = take(h, "<u4")
    stratum_npsu = take(h, "<u4")
    if off != len(buf):
        raise ValueError(f"Size mismatch: parsed {off} B, file has {len(buf)} B")

    return RiskStdInput(
        n=n, m=m, k=k, g=g, p_part=p_part, h=h, p=p,
        boot_reps=boot_reps, seed=seed, flags=flags,
        w=w, y=y, stratum_k=stratum_k, group_ids=group_ids,
        psu_id=psu_id, stratum_start=stratum_start, stratum_npsu=stratum_npsu,
    )


def parse_riskstd_output(buf: bytes) -> RiskStdOutput:
    if len(buf) < 64:
        raise ValueError("Output shorter than 64-byte header")
    magic, g, m, k, boot_reps, cntfrq_hz, compute_ticks, compute_ns, total_ticks, _res = (
        struct.unpack("<8sIIIIQQQQQ", buf[:64])
    )
    if magic != RISKSTD_OUT_MAGIC:
        raise ValueError(f"Bad RISKO1 magic: {magic!r}")
    off = 64

    def take(shape: tuple[int, ...]) -> np.ndarray:
        nonlocal off
        count = 1
        for d in shape:
            count *= d
        arr = np.frombuffer(buf, dtype="<f8", count=count, offset=off).reshape(shape).copy()
        off += count * 8
        return arr

    ref_pi = take((k,))
    ref_rate = take((m, k))
    ref_mean = take((m,))
    crude_rate = take((m, g))
    direct_rate = take((m, g))
    indirect_sr = take((m, g))
    indirect_rate = take((m, g))
    taylor_se_direct = take((m, g))
    taylor_se_sr = take((m, g))
    boot_mean_direct = take((m, g))
    boot_se_direct = take((m, g))
    boot_mean_sr = take((m, g))
    boot_se_sr = take((m, g))
    obs_total = take((m, g))
    exp_total = take((m, g))
    grp_weight = take((g,))
    if off != len(buf):
        raise ValueError(f"RISKO1 size mismatch: parsed {off} B, file has {len(buf)} B")

    return RiskStdOutput(
        g=g, m=m, k=k, boot_reps=boot_reps,
        cntfrq_hz=cntfrq_hz, compute_ticks=compute_ticks,
        compute_ns=compute_ns, total_ticks=total_ticks,
        ref_pi=ref_pi, ref_rate=ref_rate, ref_mean=ref_mean,
        crude_rate=crude_rate, direct_rate=direct_rate,
        indirect_sr=indirect_sr, indirect_rate=indirect_rate,
        taylor_se_direct=taylor_se_direct, taylor_se_sr=taylor_se_sr,
        boot_mean_direct=boot_mean_direct, boot_se_direct=boot_se_direct,
        boot_mean_sr=boot_mean_sr, boot_se_sr=boot_se_sr,
        obs_total=obs_total, exp_total=exp_total, grp_weight=grp_weight,
    )


def parse_v28_input(buf: bytes) -> V28Input:
    if len(buf) < 64:
        raise ValueError("Input shorter than 64-byte header")
    (
        magic, n_profiles, n_segs, n_hccs, n_cats, n_inters, n_terms,
        flags, _r0, _r1, _r2,
    ) = struct.unpack("<8sIIIIIIQQQQ", buf[:64])
    if magic != V28_IN_MAGIC:
        raise ValueError(f"Bad CMSV2801 magic: {magic!r}")
    off = 64

    def take(count: int, dtype: str) -> np.ndarray:
        nonlocal off
        itemsize = np.dtype(dtype).itemsize
        arr = np.frombuffer(buf, dtype=dtype, count=count, offset=off).copy()
        off += count * itemsize
        return arr

    coefs = take(n_segs * n_terms, "<f8").reshape(n_segs, n_terms)
    suppress_masks = take(128 * 2, "<u8").reshape(128, 2)
    inter_masks = take(n_inters * 4, "<u8").reshape(n_inters, 4)
    inter_flags = take(16, "<u4")
    profiles = take(n_profiles * 3, "<u8").reshape(n_profiles, 3)
    if off != len(buf):
        raise ValueError(f"CMSV2801 size mismatch: parsed {off} B, file has {len(buf)} B")

    return V28Input(
        n_profiles=n_profiles, n_segs=n_segs, n_hccs=n_hccs,
        n_cats=n_cats, n_inters=n_inters, n_terms=n_terms,
        flags=flags, coefs=coefs, suppress_masks=suppress_masks,
        inter_masks=inter_masks, inter_flags=inter_flags, profiles=profiles,
    )


def parse_v28_output(buf: bytes) -> V28Output:
    if len(buf) < 64:
        raise ValueError("Output shorter than 64-byte header")
    (
        magic, n_profiles, n_segs, cntfrq_hz, compute_ticks, compute_ns,
        total_ticks, total_suppressed, total_active,
    ) = struct.unpack("<8sIIQQQQQQ", buf[:64])
    if magic != V28_OUT_MAGIC:
        raise ValueError(f"Bad V28O1 magic: {magic!r}")
    off = 64
    seg_counts = np.frombuffer(buf, dtype="<u8", count=n_segs, offset=off).copy()
    off += n_segs * 8
    seg_score_sums = np.frombuffer(buf, dtype="<f8", count=n_segs, offset=off).copy()
    off += n_segs * 8
    seg_score_sq_sums = np.frombuffer(buf, dtype="<f8", count=n_segs, offset=off).copy()
    off += n_segs * 8
    scores = np.frombuffer(buf, dtype="<f8", count=n_profiles, offset=off).copy()
    off += n_profiles * 8
    if off != len(buf):
        raise ValueError(f"V28O1 size mismatch: parsed {off} B, file has {len(buf)} B")
    return V28Output(
        n_profiles=n_profiles, n_segs=n_segs, cntfrq_hz=cntfrq_hz,
        compute_ticks=compute_ticks, compute_ns=compute_ns,
        total_ticks=total_ticks, total_suppressed_hccs=total_suppressed,
        total_active_hccs=total_active, seg_counts=seg_counts,
        seg_score_sums=seg_score_sums, seg_score_sq_sums=seg_score_sq_sums,
        scores=scores,
    )


def generate_raowu_multipliers(
    boot_reps: int,
    p: int,
    stratum_start: np.ndarray,
    stratum_npsu: np.ndarray,
    seed: int,
) -> np.ndarray:
    """Exact SplitMix64 + UMULH Rao-Wu PSU multiplier matrix M of shape (B, P)."""
    M = np.zeros((boot_reps, p), dtype=np.float64)
    state = int(seed) & MASK64
    h = int(stratum_start.shape[0])
    starts = [int(x) for x in stratum_start]
    npsus = [int(x) for x in stratum_npsu]

    for b in range(boot_reps):
        row = M[b]
        for s in range(h):
            st = starts[s]
            nh = npsus[s]
            scale = nh / (nh - 1)
            for _ in range(nh - 1):
                state = (state + 0x9E3779B97F4A7C15) & MASK64
                z = state
                z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
                z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
                z = (z ^ (z >> 31)) & MASK64
                j = (z * nh) >> 64
                row[st + j] += scale
    return M


def _safe_sqrt_var(v: float) -> float:
    """Square root of variance that clamps tiny finite negative rounding noise to 0,
    while propagating NaN / +-Inf to callers instead of silently zeroing them."""
    if not math.isfinite(v):
        return v
    return math.sqrt(max(0.0, v))


def _safe_sqrt_var_arr(arr: np.ndarray) -> np.ndarray:
    """Vectorized finite-preserving variance sqrt (never clamps NaN/Inf to 0.0)."""
    out = arr.astype(np.float64, copy=True)
    finite_neg = np.isfinite(out) & (out < 0.0)
    out[finite_neg] = 0.0
    return np.where(np.isfinite(out), np.sqrt(np.where(np.isfinite(out), out, 0.0)), out)


def compute_full_reest_taylor_ses(inp: RiskStdInput) -> tuple[np.ndarray, np.ndarray]:
    """Stratified-cluster Taylor linearization SEs re-estimating internal reference pi_k and r_k.

    Unlike the binary kernel's fixed-reference-standard Taylor SEs (which hold pi_k and r_k
    fixed as an external standard), this differentiates through both the group cell rates and
    the internal reference population weights/rates to match the Rao-Wu PSU bootstrap target.
    """
    m, k, g, p_part, h, p = inp.m, inp.k, inp.g, inp.p_part, inp.h, inp.p
    w, y, sk, gids, psu = inp.w, inp.y, inp.stratum_k, inp.group_ids, inp.psu_id

    W_ref_p = np.zeros((p, k), dtype=np.float64)
    Y_ref_p = np.zeros((m, p, k), dtype=np.float64)
    np.add.at(W_ref_p, (psu, sk), w)
    for mi in range(m):
        np.add.at(Y_ref_p[mi], (psu, sk), w * y[mi])

    W_cell_p = np.zeros((p, g, k), dtype=np.float64)
    Y_cell_p = np.zeros((m, p, g, k), dtype=np.float64)
    for q in range(p_part):
        gq = gids[:, q]
        np.add.at(W_cell_p, (psu, gq, sk), w)
        for mi in range(m):
            np.add.at(Y_cell_p[mi], (psu, gq, sk), w * y[mi])

    W_ref = W_ref_p.sum(axis=0)
    W_tot = float(W_ref.sum())
    ref_pi = W_ref / W_tot
    Y_ref = Y_ref_p.sum(axis=1)
    ref_rate = Y_ref / W_ref[None, :]

    W_cell = W_cell_p.sum(axis=0)
    Y_cell = Y_cell_p.sum(axis=1)
    cell_rate = np.divide(
        Y_cell, W_cell[None, :, :], out=np.zeros_like(Y_cell), where=W_cell[None, :, :] > 0.0
    )
    active = W_cell > 0.0
    pi_active = np.where(active, ref_pi[None, :], 0.0)
    pi_denom = pi_active.sum(axis=1)
    direct_rate = (cell_rate * pi_active[None, :, :]).sum(axis=2) / pi_denom[None, :]

    obs_total = Y_cell.sum(axis=2)
    exp_total = np.einsum("gk,mk->mg", W_cell, ref_rate)
    indirect_sr = obs_total / exp_total

    se_direct = np.zeros((m, g), dtype=np.float64)
    se_sr = np.zeros((m, g), dtype=np.float64)
    coeff_dir = np.divide(
        pi_active, W_cell, out=np.zeros_like(W_cell), where=active
    ) / pi_denom[:, None]

    for mi in range(m):
        for gi in range(g):
            # Direct: dR_g/d(cell) + dR_g/d(W_ref_k)
            z_cell = np.sum(
                coeff_dir[gi][None, :]
                * (Y_cell_p[mi, :, gi, :] - cell_rate[mi, gi][None, :] * W_cell_p[:, gi, :]),
                axis=1,
            )
            w_ref_deriv = np.where(
                active[gi],
                (cell_rate[mi, gi] - direct_rate[mi, gi]) / (W_tot * pi_denom[gi]),
                0.0,
            )
            z_full = z_cell + np.sum(w_ref_deriv[None, :] * W_ref_p, axis=1)

            # Indirect SR: dSR/d(group) + dSR/d(r_ref_k)
            u_grp = np.sum(
                Y_cell_p[mi, :, gi, :]
                - (indirect_sr[mi, gi] * ref_rate[mi])[None, :] * W_cell_p[:, gi, :],
                axis=1,
            )
            u_ref = np.sum(
                (indirect_sr[mi, gi] * (W_cell[gi] / W_ref))[None, :]
                * (Y_ref_p[mi] - ref_rate[mi][None, :] * W_ref_p),
                axis=1,
            )
            u_full = (u_grp - u_ref) / exp_total[mi, gi]

            var_d = 0.0
            var_s = 0.0
            for s in range(h):
                st = int(inp.stratum_start[s])
                nh = int(inp.stratum_npsu[s])
                zf = z_full[st : st + nh]
                uf = u_full[st : st + nh]
                scale = nh / (nh - 1)
                var_d += scale * float(np.sum((zf - zf.mean()) ** 2))
                var_s += scale * float(np.sum((uf - uf.mean()) ** 2))
            se_direct[mi, gi] = _safe_sqrt_var(var_d)
            se_sr[mi, gi] = _safe_sqrt_var(var_s)
    return se_direct, se_sr


def compute_raowu_bootstrap_replicates(inp: RiskStdInput) -> dict[str, np.ndarray]:
    """Return full (B, M, G) Rao-Wu replicate distributions for percentile CIs & paired gaps."""
    m, k, g, p_part, p, B = inp.m, inp.k, inp.g, inp.p_part, inp.p, inp.boot_reps
    W_ref_p = np.zeros((p, k), dtype=np.float64)
    Y_ref_p = np.zeros((m, p, k), dtype=np.float64)
    np.add.at(W_ref_p, (inp.psu_id, inp.stratum_k), inp.w)
    for mi in range(m):
        np.add.at(Y_ref_p[mi], (inp.psu_id, inp.stratum_k), inp.w * inp.y[mi])

    W_cell_p = np.zeros((p, g, k), dtype=np.float64)
    Y_cell_p = np.zeros((m, p, g, k), dtype=np.float64)
    for q in range(p_part):
        gq = inp.group_ids[:, q]
        np.add.at(W_cell_p, (inp.psu_id, gq, inp.stratum_k), inp.w)
        for mi in range(m):
            np.add.at(Y_cell_p[mi], (inp.psu_id, gq, inp.stratum_k), inp.w * inp.y[mi])

    M_mat = generate_raowu_multipliers(B, p, inp.stratum_start, inp.stratum_npsu, inp.seed)
    W_ref_b = M_mat @ W_ref_p
    pi_b = W_ref_b / W_ref_b.sum(axis=1, keepdims=True)
    W_cell_b = (M_mat @ W_cell_p.reshape(p, g * k)).reshape(B, g, k)
    active_b = W_cell_b > 0.0
    pi_act_b = np.where(active_b, pi_b[:, None, :], 0.0)
    pi_den_b = pi_act_b.sum(axis=2)

    dir_reps = np.empty((B, m, g), dtype=np.float64)
    sr_reps = np.empty((B, m, g), dtype=np.float64)
    obs_reps = np.empty((B, m, g), dtype=np.float64)
    for mi in range(m):
        Y_ref_b = M_mat @ Y_ref_p[mi]
        r_ref_b = Y_ref_b / W_ref_b
        Y_cell_b = (M_mat @ Y_cell_p[mi].reshape(p, g * k)).reshape(B, g, k)
        c_rate_b = np.divide(Y_cell_b, W_cell_b, out=np.zeros_like(Y_cell_b), where=active_b)
        dir_reps[:, mi, :] = (c_rate_b * pi_act_b).sum(axis=2) / pi_den_b
        obs_b = Y_cell_b.sum(axis=2)
        exp_b = np.einsum("bgk,bk->bg", W_cell_b, r_ref_b)
        obs_reps[:, mi, :] = obs_b
        sr_reps[:, mi, :] = obs_b / exp_b

    return {
        "direct_rate": dir_reps,
        "indirect_sr": sr_reps,
        "obs_total": obs_reps,
    }


def solve_riskstd_python(inp: RiskStdInput) -> RiskStdOutput:
    """Reference NumPy/SciPy solver for Mode 1 (Direct/Indirect Standardization + Rao-Wu)."""
    m, k, g, p_part, h, p, B = (
        inp.m, inp.k, inp.g, inp.p_part, inp.h, inp.p, inp.boot_reps
    )
    w = inp.w
    y = inp.y
    sk = inp.stratum_k
    gids = inp.group_ids
    psu = inp.psu_id

    # Pre-aggregate PSU x reference-stratum (P, K) and PSU x (G, K) sufficient stats
    # W_ref_p[p, k], Y_ref_p[m, p, k]
    W_ref_p = np.zeros((p, k), dtype=np.float64)
    Y_ref_p = np.zeros((m, p, k), dtype=np.float64)
    np.add.at(W_ref_p, (psu, sk), w)
    for mi in range(m):
        np.add.at(Y_ref_p[mi], (psu, sk), w * y[mi])

    W_cell_p = np.zeros((p, g, k), dtype=np.float64)
    Y_cell_p = np.zeros((m, p, g, k), dtype=np.float64)
    for q in range(p_part):
        gq = gids[:, q]
        np.add.at(W_cell_p, (psu, gq, sk), w)
        for mi in range(m):
            np.add.at(Y_cell_p[mi], (psu, gq, sk), w * y[mi])

    # Point totals
    W_ref = W_ref_p.sum(axis=0)  # (K,)
    W_tot = float(W_ref.sum())
    ref_pi = W_ref / W_tot
    Y_ref = Y_ref_p.sum(axis=1)  # (M, K)
    ref_rate = Y_ref / W_ref[None, :]
    ref_mean = Y_ref.sum(axis=1) / W_tot

    W_cell = W_cell_p.sum(axis=0)        # (G, K)
    Y_cell = Y_cell_p.sum(axis=1)        # (M, G, K)
    grp_weight = W_cell.sum(axis=1)      # (G,)
    obs_total = Y_cell.sum(axis=2)       # (M, G)
    crude_rate = obs_total / grp_weight[None, :]

    # Direct standardization: R_g^{dir} = sum_k pi_k * (Y_{g,k} / W_{g,k})
    cell_rate = np.divide(
        Y_cell, W_cell[None, :, :], out=np.zeros_like(Y_cell), where=W_cell[None, :, :] > 0.0
    )
    pi_active = np.where(W_cell > 0.0, ref_pi[None, :], 0.0)
    pi_denom = pi_active.sum(axis=1)  # (G,)
    direct_rate = (cell_rate * pi_active[None, :, :]).sum(axis=2) / pi_denom[None, :]

    # Indirect standardization: E_g = sum_k W_{g,k} * r_k, SR_g = O_g / E_g
    exp_total = np.einsum("gk,mk->mg", W_cell, ref_rate)
    indirect_sr = obs_total / exp_total
    indirect_rate = indirect_sr * ref_mean[:, None]

    # Fixed-reference-standard stratified-cluster survey Taylor linearization SEs
    # (holds reference pi_k and r_k fixed, matching external-standard dstdize;
    #  see compute_full_reest_taylor_ses and Rao-Wu bootstrap for internal-reference uncertainty)
    taylor_se_direct = np.zeros((m, g), dtype=np.float64)
    taylor_se_sr = np.zeros((m, g), dtype=np.float64)

    # Direct PSU score z_p[m, g, p] = sum_k (pi_k / W_{g,k}) * (Y_{p,g,k} - r_{g,k} * W_{p,g,k})
    coeff_dir = np.divide(
        pi_active, W_cell, out=np.zeros_like(W_cell), where=W_cell > 0.0
    ) / pi_denom[:, None]  # (G, K)

    for mi in range(m):
        for gi in range(g):
            z_p = np.sum(
                coeff_dir[gi][None, :]
                * (Y_cell_p[mi, :, gi, :] - cell_rate[mi, gi][None, :] * W_cell_p[:, gi, :]),
                axis=1,
            )
            u_p = (
                np.sum(
                    Y_cell_p[mi, :, gi, :]
                    - (indirect_sr[mi, gi] * ref_rate[mi])[None, :] * W_cell_p[:, gi, :],
                    axis=1,
                )
                / exp_total[mi, gi]
            )
            var_d = 0.0
            var_s = 0.0
            for s in range(h):
                st = int(inp.stratum_start[s])
                nh = int(inp.stratum_npsu[s])
                zf = z_p[st : st + nh]
                uf = u_p[st : st + nh]
                scale = nh / (nh - 1)
                var_d += scale * float(np.sum((zf - zf.mean()) ** 2))
                var_s += scale * float(np.sum((uf - uf.mean()) ** 2))
            taylor_se_direct[mi, gi] = _safe_sqrt_var(var_d)
            taylor_se_sr[mi, gi] = _safe_sqrt_var(var_s)

    # Stratified-cluster Rao-Wu PSU Bootstrap (B replicates)
    boot_mean_direct = np.zeros((m, g), dtype=np.float64)
    boot_se_direct = np.zeros((m, g), dtype=np.float64)
    boot_mean_sr = np.zeros((m, g), dtype=np.float64)
    boot_se_sr = np.zeros((m, g), dtype=np.float64)

    if B > 0:
        M_mat = generate_raowu_multipliers(B, p, inp.stratum_start, inp.stratum_npsu, inp.seed)
        # Replicate reference totals: (B, K) and (M, B, K)
        W_ref_b = M_mat @ W_ref_p  # (B, K)
        W_tot_b = W_ref_b.sum(axis=1, keepdims=True)  # (B, 1)
        pi_b = W_ref_b / W_tot_b  # (B, K)

        # Replicate group-cell weights: (B, G, K)
        W_cell_b = (M_mat @ W_cell_p.reshape(p, g * k)).reshape(B, g, k)
        active_b = W_cell_b > 0.0
        pi_act_b = np.where(active_b, pi_b[:, None, :], 0.0)
        pi_den_b = pi_act_b.sum(axis=2)  # (B, G)

        for mi in range(m):
            Y_ref_b = M_mat @ Y_ref_p[mi]  # (B, K)
            r_ref_b = Y_ref_b / W_ref_b    # (B, K)
            Y_cell_b = (M_mat @ Y_cell_p[mi].reshape(p, g * k)).reshape(B, g, k)

            c_rate_b = np.divide(
                Y_cell_b, W_cell_b, out=np.zeros_like(Y_cell_b), where=active_b
            )
            dir_b = (c_rate_b * pi_act_b).sum(axis=2) / pi_den_b  # (B, G)

            obs_b = Y_cell_b.sum(axis=2)  # (B, G)
            exp_b = np.einsum("bgk,bk->bg", W_cell_b, r_ref_b)
            sr_b = obs_b / exp_b  # (B, G)

            boot_mean_direct[mi] = dir_b.mean(axis=0)
            boot_mean_sr[mi] = sr_b.mean(axis=0)
            if B > 1:
                boot_se_direct[mi] = dir_b.std(axis=0, ddof=1)
                boot_se_sr[mi] = sr_b.std(axis=0, ddof=1)

    return RiskStdOutput(
        g=g, m=m, k=k, boot_reps=B,
        cntfrq_hz=0, compute_ticks=0, compute_ns=0, total_ticks=0,
        ref_pi=ref_pi, ref_rate=ref_rate, ref_mean=ref_mean,
        crude_rate=crude_rate, direct_rate=direct_rate,
        indirect_sr=indirect_sr, indirect_rate=indirect_rate,
        taylor_se_direct=taylor_se_direct, taylor_se_sr=taylor_se_sr,
        boot_mean_direct=boot_mean_direct, boot_se_direct=boot_se_direct,
        boot_mean_sr=boot_mean_sr, boot_se_sr=boot_se_sr,
        obs_total=obs_total, exp_total=exp_total, grp_weight=grp_weight,
    )


def solve_riskstd_numpy_per_person_baseline(inp: RiskStdInput) -> RiskStdOutput:
    """Standard idiomatic NumPy/Python baseline computing Rao-Wu bootstrap per person.

    Used purely as the fair idiomatic Python/NumPy benchmark baseline (whereas
    solve_riskstd_python uses the exact PSU-sufficient-stat matrix formulation).
    """
    m, k, g, p_part, h, p, B = (
        inp.m, inp.k, inp.g, inp.p_part, inp.h, inp.p, inp.boot_reps
    )
    out = solve_riskstd_python(
        RiskStdInput(
            n=inp.n, m=m, k=k, g=g, p_part=p_part, h=h, p=p,
            boot_reps=0, seed=inp.seed, flags=inp.flags,
            w=inp.w, y=inp.y, stratum_k=inp.stratum_k,
            group_ids=inp.group_ids, psu_id=inp.psu_id,
            stratum_start=inp.stratum_start, stratum_npsu=inp.stratum_npsu,
        )
    )
    if B == 0:
        return out

    M_mat = generate_raowu_multipliers(B, p, inp.stratum_start, inp.stratum_npsu, inp.seed)
    sk = inp.stratum_k
    gids = inp.group_ids
    psu = inp.psu_id
    w = inp.w
    y = inp.y
    gk_idx = [gids[:, q] * k + sk for q in range(p_part)]
    n_cells = g * k

    sum_dir = np.zeros((m, g), dtype=np.float64)
    sq_dir = np.zeros((m, g), dtype=np.float64)
    sum_sr = np.zeros((m, g), dtype=np.float64)
    sq_sr = np.zeros((m, g), dtype=np.float64)

    for b in range(B):
        wb = w * M_mat[b, psu]
        W_ref = np.bincount(sk, weights=wb, minlength=k)
        pi_b = W_ref / W_ref.sum()
        W_cell = np.zeros(n_cells, dtype=np.float64)
        for q in range(p_part):
            W_cell += np.bincount(gk_idx[q], weights=wb, minlength=n_cells)
        W_cell_2d = W_cell.reshape(g, k)
        act = W_cell_2d > 0.0
        pi_act = np.where(act, pi_b[None, :], 0.0)
        pi_den = pi_act.sum(axis=1)

        for mi in range(m):
            wy = wb * y[mi]
            r_ref = np.bincount(sk, weights=wy, minlength=k) / W_ref
            Y_cell = np.zeros(n_cells, dtype=np.float64)
            for q in range(p_part):
                Y_cell += np.bincount(gk_idx[q], weights=wy, minlength=n_cells)
            Y_cell_2d = Y_cell.reshape(g, k)
            c_rate = np.divide(Y_cell_2d, W_cell_2d, out=np.zeros_like(Y_cell_2d), where=act)
            d_b = (c_rate * pi_act).sum(axis=1) / pi_den
            sr_b = Y_cell_2d.sum(axis=1) / (W_cell_2d @ r_ref)
            sum_dir[mi] += d_b
            sq_dir[mi] += d_b * d_b
            sum_sr[mi] += sr_b
            sq_sr[mi] += sr_b * sr_b

    out.boot_reps = B
    out.boot_mean_direct = sum_dir / B
    out.boot_mean_sr = sum_sr / B
    if B > 1:
        out.boot_se_direct = _safe_sqrt_var_arr((sq_dir - B * out.boot_mean_direct**2) / (B - 1))
        out.boot_se_sr = _safe_sqrt_var_arr((sq_sr - B * out.boot_mean_sr**2) / (B - 1))
    return out


def solve_v28_python(inp: V28Input) -> V28Output:
    """Vectorized NumPy reference oracle for Mode 2 (exact CMS-HCC V28 2026 v3 scoring)."""
    n = inp.n_profiles
    coefs = inp.coefs  # (7, 164)
    sup_lo = inp.suppress_masks[:, 0]
    sup_hi = inp.suppress_masks[:, 1]
    imasks = inp.inter_masks  # (11, 4)
    iflags = inp.inter_flags[:11]

    raw_lo = np.ascontiguousarray(inp.profiles[:, 0])
    raw_hi = np.ascontiguousarray(inp.profiles[:, 1])
    meta = np.ascontiguousarray(inp.profiles[:, 2])

    # Popcount table for bytes (fast vectorized popcount)
    pop_lut = np.array([x.bit_count() for x in range(256)], dtype=np.uint8)

    def popcnt64(arr: np.ndarray) -> np.ndarray:
        bview = arr.view(np.uint8).reshape(-1, 8)
        return pop_lut[bview].sum(axis=1, dtype=np.int64)

    raw_cnt = popcnt64(raw_lo) + popcnt64(raw_hi)

    # Official CMS-HCC V28 v3 conditional CC223 clearing rule (transform.py:103-114):
    # Clear CC223 (bit 71 -> raw_hi bit 7, 0x80) unless at least one of
    # {CC221, CC222, CC224, CC225, CC226} (raw_hi bits {5,6,8,9,10}, mask 0x760) is present.
    # Runs BEFORE map_ccs_to_hccs hierarchy suppression.
    cc223_cond_mask = np.uint64(0x760)
    cc223_clear_mask = np.uint64(~0x80 & MASK64)
    rec_hi = np.where((raw_hi & cc223_cond_mask) == 0, raw_hi & cc223_clear_mask, raw_hi)

    # Exact CMS init -> final hierarchy suppression on recoded CCs
    hcc_lo = raw_lo.copy()
    hcc_hi = rec_hi.copy()
    for b in range(inp.n_hccs):
        slo = int(sup_lo[b])
        shi = int(sup_hi[b])
        if slo == 0 and shi == 0:
            continue
        if b < 64:
            has_parent = (raw_lo & np.uint64(1 << b)) != 0
        else:
            has_parent = (rec_hi & np.uint64(1 << (b - 64))) != 0
        if slo != 0:
            hcc_lo = np.where(has_parent, hcc_lo & np.uint64(~slo & MASK64), hcc_lo)
        if shi != 0:
            hcc_hi = np.where(has_parent, hcc_hi & np.uint64(~shi & MASK64), hcc_hi)

    act_cnt = popcnt64(hcc_lo) + popcnt64(hcc_hi)
    total_active = int(act_cnt.sum())
    total_suppressed = int((raw_cnt - act_cnt).sum())

    # Decode metadata
    seg = (meta & np.uint64(7)).astype(np.int64)
    age_sex = ((meta >> np.uint64(3)) & np.uint64(31)).astype(np.int64)
    orig_f = ((meta >> np.uint64(8)) & np.uint64(1)).astype(np.float64)
    orig_m = ((meta >> np.uint64(9)) & np.uint64(1)).astype(np.float64)
    origdis = ((meta >> np.uint64(10)) & np.uint64(1)).astype(np.float64)
    ltimcaid = ((meta >> np.uint64(11)) & np.uint64(1)).astype(np.float64)
    disabl = ((meta >> np.uint64(12)) & np.uint64(1)) != 0

    # Base demographic + disability/Medicaid terms (0..27)
    scores = coefs[seg, age_sex].copy()
    scores += orig_f * coefs[seg, 24]
    scores += orig_m * coefs[seg, 25]
    scores += origdis * coefs[seg, 26]
    scores += ltimcaid * coefs[seg, 27]

    # 115 payment HCCs via 8-bit byte LUT (exact additive sum in FP64)
    hcc_coefs = np.zeros((7, 120), dtype=np.float64)
    hcc_coefs[:, :115] = coefs[:, 28:143]
    bit_mat = ((np.arange(256, dtype=np.uint16)[:, None] >> np.arange(8, dtype=np.uint16)[None, :]) & 1).astype(np.float64)
    byte_lut = np.empty((7, 15, 256), dtype=np.float64)
    for j in range(15):
        byte_lut[:, j, :] = hcc_coefs[:, j * 8 : j * 8 + 8] @ bit_mat.T

    lo_bytes = hcc_lo.view(np.uint8).reshape(n, 8)
    hi_bytes = hcc_hi.view(np.uint8).reshape(n, 8)
    for j in range(8):
        scores += byte_lut[seg, j, lo_bytes[:, j]]
    for j in range(7):
        scores += byte_lut[seg, 8 + j, hi_bytes[:, j]]

    # Payment HCC count indicators D1..D9, D10P (terms 143..152)
    cnt_clipped = np.minimum(act_cnt, 10)
    has_cnt = cnt_clipped > 0
    scores[has_cnt] += coefs[seg[has_cnt], 142 + cnt_clipped[has_cnt]]

    # 11 official V28 interactions (terms 153..163)
    for j in range(11):
        m1_lo, m1_hi, m2_lo, m2_hi = (
            np.uint64(imasks[j, 0]),
            np.uint64(imasks[j, 1]),
            np.uint64(imasks[j, 2]),
            np.uint64(imasks[j, 3]),
        )
        v2 = ((hcc_lo & m2_lo) | (hcc_hi & m2_hi)) != 0
        if int(iflags[j]) == 1:
            active = disabl & v2
        else:
            v1 = ((hcc_lo & m1_lo) | (hcc_hi & m1_hi)) != 0
            active = v1 & v2
        scores[active] += coefs[seg[active], 153 + j]

    seg_counts = np.bincount(seg, minlength=7).astype(np.uint64)
    seg_sums = np.bincount(seg, weights=scores, minlength=7).astype(np.float64)
    seg_sq_sums = np.bincount(seg, weights=scores * scores, minlength=7).astype(np.float64)

    return V28Output(
        n_profiles=n, n_segs=7,
        cntfrq_hz=0, compute_ticks=0, compute_ns=0, total_ticks=0,
        total_suppressed_hccs=total_suppressed,
        total_active_hccs=total_active,
        seg_counts=seg_counts,
        seg_score_sums=seg_sums,
        seg_score_sq_sums=seg_sq_sums,
        scores=scores,
    )
