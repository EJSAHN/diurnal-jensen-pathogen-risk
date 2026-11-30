"""Core mathematical library for Diurnal Jensen Sign-Reversal Analysis (v2, post-external-review).

Implements:
  - Generalized and Yan-Hunt (a=1) Beta thermal performance curves r(T)
  - Exact analytical derivatives r'(T), r''(T), r'''(T) and inflection points T_inf1, T_inf2
  - Leading-order sinusoidal diurnal Jensen diagnostic (1/16) r''(T_bar) DTR^2 and exact variance form (1/2) r''(T_bar) Var(T)
  - Leading-order asymmetric-warming trend-bias diagnostic (DTR contraction + skewness-gradient terms)
  - Zero-hourly Gauss-Chebyshev q-point quadrature (GC2, GC3, GC4, GC24), high-precision sinusoidal
    reference integral (Qref, 128-pt), zero-parameter mean-anchored 3-point quadrature (GC3-M) for
    3-input (T_24, T_min, T_max) workflows, and continuous Parton-Logan (1981) daytime-sine /
    nighttime-exponential diurnal temperature wave
  - Local mean-solar day-window slicing (solar_offset_hours, to_daily_windows)
  - Exact two-sided paired sign-flip permutation test and Wilcoxon signed-rank helper
"""
from __future__ import annotations

import itertools
import math
from typing import Dict, Tuple

import numpy as np
from scipy import stats


def beta_exponents(t_min: np.ndarray, t_opt: np.ndarray, t_max: np.ndarray, a: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    """Return Beta TPC exponents (a_arr, b_arr) with b = a * (T_opt - T_min) / (T_max - T_opt)."""
    t_min = np.asarray(t_min, dtype=np.float64)
    t_opt = np.asarray(t_opt, dtype=np.float64)
    t_max = np.asarray(t_max, dtype=np.float64)
    a_arr = np.full_like(t_opt, float(a), dtype=np.float64)
    b_arr = a_arr * (t_opt - t_min) / (t_max - t_opt)
    return a_arr, b_arr


def beta_inflection_points(
    t_min: np.ndarray,
    t_opt: np.ndarray,
    t_max: np.ndarray,
    a: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Closed-form interior inflection points (T_inf1, T_inf2, delta_inf) of the Beta TPC.

    For general a > 0, b = a * (T_opt - T_min) / (T_max - T_opt), when a + b > 1:
        delta_inf = ((T_max - T_min) / (a + b)) * sqrt(a * b / (a + b - 1))
        T_inf1 = T_opt - delta_inf   (strictly inside (T_min, T_opt) iff b > 1)
        T_inf2 = T_opt + delta_inf   (strictly inside (T_opt, T_max) iff a > 1)

    Notes on boundary behavior:
      - If b <= 1, there is NO interior lower inflection (T_inf1 = NaN; concave on (T_min, T_opt]).
      - When a == 1 (Yan-Hunt), r(T) is strictly concave on (T_inf1, T_max) and hits zero with finite
        negative left derivative at T_max (boundary kink, NOT an interior inflection); T_inf2 is returned
        as T_max solely to mark the upper boundary of the interior concave interval (T_inf1, T_max).
      - If a < 1, T_inf2 = NaN (no interior upper inflection).
    """
    t_min = np.asarray(t_min, dtype=np.float64)
    t_opt = np.asarray(t_opt, dtype=np.float64)
    t_max = np.asarray(t_max, dtype=np.float64)
    a_arr, b_arr = beta_exponents(t_min, t_opt, t_max, a=a)
    ab = a_arr + b_arr
    valid = ab > 1.0
    with np.errstate(invalid="ignore", divide="ignore"):
        delta = np.where(valid, ((t_max - t_min) / ab) * np.sqrt((a_arr * b_arr) / (ab - 1.0)), np.nan)
    t_inf1 = np.where((b_arr > 1.0) & valid, t_opt - delta, np.nan)
    if abs(a - 1.0) < 1e-12:
        t_inf2 = np.where(valid, t_max, np.nan)
    else:
        t_inf2 = np.where((a_arr > 1.0) & valid, t_opt + delta, np.nan)
    return t_inf1, t_inf2, delta


def beta_tpc(
    temp: np.ndarray,
    t_min: np.ndarray | float,
    t_opt: np.ndarray | float,
    t_max: np.ndarray | float,
    a: float = 1.0,
) -> np.ndarray:
    """Evaluate Yan-Hunt (a=1) or generalized Beta thermal performance curve r(T) in [0, 1]."""
    temp = np.asarray(temp, dtype=np.float64)
    t_min_a = np.asarray(t_min, dtype=np.float64)
    t_opt_a = np.asarray(t_opt, dtype=np.float64)
    t_max_a = np.asarray(t_max, dtype=np.float64)
    b = a * (t_opt_a - t_min_a) / (t_max_a - t_opt_a)

    inside = (temp > t_min_a) & (temp < t_max_a)
    u = np.where(inside, temp - t_min_a, 1.0)
    v = np.where(inside, t_max_a - temp, 1.0)
    u_opt = t_opt_a - t_min_a
    v_opt = t_max_a - t_opt_a
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        log_r = a * np.log(v / v_opt) + b * np.log(u / u_opt)
        r = np.where(inside, np.exp(log_r), 0.0)
    return np.clip(r, 0.0, 1.0)


def beta_tpc_derivatives(
    temp: np.ndarray,
    t_min: float,
    t_opt: float,
    t_max: float,
    a: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact r(T), r'(T), r''(T), r'''(T) on (T_min, T_max) and 0 outside."""
    temp = np.asarray(temp, dtype=np.float64)
    b = a * (t_opt - t_min) / (t_max - t_opt)
    inside = (temp > t_min) & (temp < t_max)
    u = np.where(inside, temp - t_min, 1.0)
    v = np.where(inside, t_max - temp, 1.0)

    r = beta_tpc(temp, t_min, t_opt, t_max, a=a)
    g1 = (b / u) - (a / v)
    h = (b * (b - 1.0)) / (u ** 2) - (2.0 * a * b) / (u * v) + (a * (a - 1.0)) / (v ** 2)
    h1 = (
        (-2.0 * b * (b - 1.0)) / (u ** 3)
        + 2.0 * a * b * (1.0 / (u ** 2 * v) - 1.0 / (u * v ** 2))
        + (2.0 * a * (a - 1.0)) / (v ** 3)
    )

    r1 = np.where(inside, r * g1, 0.0)
    r2 = np.where(inside, r * h, 0.0)
    r3 = np.where(inside, r * (g1 * h + h1), 0.0)
    return r, r1, r2, r3


def theorem1_bias_approx(
    t_bar: np.ndarray,
    dtr: np.ndarray,
    t_min: float,
    t_opt: float,
    t_max: float,
    a: float = 1.0,
) -> np.ndarray:
    """Leading-order sinusoidal diurnal Jensen diagnostic: (1/16) * r''(T_bar) * DTR^2.

    Exact sign agreement with E[r(T)] - r(T_bar) is guaranteed only when the entire daily
    temperature support [T_min_day, T_max_day] stays inside a single convex or concave interval,
    or asymptotically as DTR -> 0.
    """
    _, _, r2, _ = beta_tpc_derivatives(t_bar, t_min, t_opt, t_max, a=a)
    return (1.0 / 16.0) * r2 * (np.asarray(dtr, dtype=np.float64) ** 2)


def jensen_variance_approx(
    t_bar: np.ndarray,
    var_t: np.ndarray,
    t_min: float,
    t_opt: float,
    t_max: float,
    a: float = 1.0,
    mu3_t: np.ndarray | None = None,
) -> np.ndarray:
    """Leading-order moment expansion (1/2) r''(T_bar) Var(T) [+ (1/6) r'''(T_bar) E[(T-T_bar)^3]]."""
    _, _, r2, r3 = beta_tpc_derivatives(t_bar, t_min, t_opt, t_max, a=a)
    out = 0.5 * r2 * np.asarray(var_t, dtype=np.float64)
    if mu3_t is not None:
        out = out + (1.0 / 6.0) * r3 * np.asarray(mu3_t, dtype=np.float64)
    return out


def theorem2_trend_bias_components(
    t_bar: np.ndarray,
    dtr: np.ndarray,
    dt_bar: np.ndarray,
    ddtr: np.ndarray,
    t_min: float,
    t_opt: float,
    t_max: float,
    a: float = 1.0,
) -> Dict[str, np.ndarray]:
    """Leading-order trend-bias diagnostic under asymmetric warming (asymptotic in small DTR).

    Returns dict with:
      - daily_slope: r'(T_bar) * dT_bar/dt
      - dtr_contraction_term: (1/8) * r''(T_bar) * DTR * dDTR/dt
      - skewness_gradient_term: (1/16) * r'''(T_bar) * DTR^2 * dT_bar/dt
      - total_trend_bias: dtr_contraction_term + skewness_gradient_term
      - predicted_hourly_slope: daily_slope + total_trend_bias
    """
    _, r1, r2, r3 = beta_tpc_derivatives(t_bar, t_min, t_opt, t_max, a=a)
    dtr_a = np.asarray(dtr, dtype=np.float64)
    dt_a = np.asarray(dt_bar, dtype=np.float64)
    dd_a = np.asarray(ddtr, dtype=np.float64)
    daily_slope = r1 * dt_a
    term_dtr = (1.0 / 8.0) * r2 * dtr_a * dd_a
    term_skew = (1.0 / 16.0) * r3 * (dtr_a ** 2) * dt_a
    total_bias = term_dtr + term_skew
    return {
        "daily_slope": daily_slope,
        "dtr_contraction_term": term_dtr,
        "skewness_gradient_term": term_skew,
        "total_trend_bias": total_bias,
        "predicted_hourly_slope": daily_slope + total_bias,
    }


def gauss_chebyshev_nodes(q: int) -> np.ndarray:
    """Return q Gauss-Chebyshev Type I nodes cos((2k-1)*pi/(2q)) for k=1..q."""
    k = np.arange(1, q + 1, dtype=np.float64)
    return np.cos((2.0 * k - 1.0) * math.pi / (2.0 * q))


def eval_gauss_chebyshev_daily(
    day_tmin: np.ndarray,
    day_tmax: np.ndarray,
    t_min_p: float,
    t_opt_p: float,
    t_max_p: float,
    q: int = 3,
    a: float = 1.0,
) -> np.ndarray:
    """Zero-hourly q-point Gauss-Chebyshev daily mean suitability from daily (T_min, T_max)."""
    t_mid = 0.5 * (day_tmin + day_tmax)
    half_dtr = 0.5 * (day_tmax - day_tmin)
    nodes = gauss_chebyshev_nodes(q)  # (q,)
    temps = t_mid[..., None] + half_dtr[..., None] * nodes
    vals = beta_tpc(temps, t_min_p, t_opt_p, t_max_p, a=a)
    return np.mean(vals, axis=-1)


def gc3_mean_anchored_weights(
    day_tmin: np.ndarray,
    day_tmax: np.ndarray,
    day_t24: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Zero-parameter mean-anchored 3-point Gauss-Chebyshev (GC3-M) weights (w1, w2, w3).

    Uses the exact 3 interior GC3 nodes T_k = T_mid + (DTR/2)*x_k for x = (+sqrt(3)/2, 0, -sqrt(3)/2)
    with non-negative weights (1/3 - alpha, 1/3, 1/3 + alpha), where
        alpha = clip((2 / sqrt(3)) * (T_mid - T_24) / max(DTR, 1e-6), -1/3, 1/3).
    Properties:
      - sum(w_k) == 1 and w_k >= 0 always; all nodes stay strictly inside [T_min, T_max].
      - sum(w_k * T_k) == T_24 exactly whenever |T_mid - T_24| <= (sqrt(3)/6) * DTR (~0.2887 * DTR).
      - Reduces identically to standard GC3 when T_24 == T_mid (alpha == 0).
    """
    t_min = np.asarray(day_tmin, dtype=np.float64)
    t_max = np.asarray(day_tmax, dtype=np.float64)
    t_24 = np.asarray(day_t24, dtype=np.float64)
    t_mid = 0.5 * (t_min + t_max)
    dtr = np.maximum(t_max - t_min, 1e-6)
    alpha = np.clip((2.0 / math.sqrt(3.0)) * (t_mid - t_24) / dtr, -1.0 / 3.0, 1.0 / 3.0)
    w1 = (1.0 / 3.0) - alpha  # weight on upper node (+sqrt(3)/2)
    w2 = np.full_like(alpha, 1.0 / 3.0)  # weight on middle node (0)
    w3 = (1.0 / 3.0) + alpha  # weight on lower node (-sqrt(3)/2)
    return w1, w2, w3


def eval_gc3_mean_daily(
    day_tmin: np.ndarray,
    day_tmax: np.ndarray,
    day_t24: np.ndarray,
    t_min_p: float,
    t_opt_p: float,
    t_max_p: float,
    a: float = 1.0,
) -> np.ndarray:
    """Zero-parameter 3-input (T_24, T_min, T_max) mean-anchored Gauss-Chebyshev (GC3-M)."""
    t_mid = 0.5 * (day_tmin + day_tmax)
    half_dtr = 0.5 * (day_tmax - day_tmin)
    nodes = gauss_chebyshev_nodes(3)  # (+sqrt(3)/2, 0, -sqrt(3)/2)
    w1, w2, w3 = gc3_mean_anchored_weights(day_tmin, day_tmax, day_t24)
    r1 = beta_tpc(t_mid + half_dtr * nodes[0], t_min_p, t_opt_p, t_max_p, a=a)
    r2 = beta_tpc(t_mid + half_dtr * nodes[1], t_min_p, t_opt_p, t_max_p, a=a)
    r3 = beta_tpc(t_mid + half_dtr * nodes[2], t_min_p, t_opt_p, t_max_p, a=a)
    return w1 * r1 + w2 * r2 + w3 * r3


def eval_sine_ref_daily(
    day_tmin: np.ndarray,
    day_tmax: np.ndarray,
    t_min_p: float,
    t_opt_p: float,
    t_max_p: float,
    n_pts: int = 128,
    a: float = 1.0,
) -> np.ndarray:
    """High-resolution sinusoidal integral reference (Qref; uniform midpoint grid on [0, pi],
    equivalent to n_pts-node Gauss-Chebyshev). Default n_pts=128; n_pts=24 reproduces GC24."""
    t_mid = 0.5 * (day_tmin + day_tmax)
    half_dtr = 0.5 * (day_tmax - day_tmin)
    theta = (np.arange(n_pts, dtype=np.float64) + 0.5) * (math.pi / n_pts)
    nodes = np.cos(theta)
    temps = t_mid[..., None] + half_dtr[..., None] * nodes
    vals = beta_tpc(temps, t_min_p, t_opt_p, t_max_p, a=a)
    return np.mean(vals, axis=-1)


# Backwards-compatible alias explicitly denoting 24-node Gauss-Chebyshev
eval_sine24_daily = lambda day_tmin, day_tmax, t_min_p, t_opt_p, t_max_p, n_pts=24, a=1.0: eval_sine_ref_daily(
    day_tmin, day_tmax, t_min_p, t_opt_p, t_max_p, n_pts=n_pts, a=a
)


def daylength_hours(lat_deg: float, doy: np.ndarray) -> np.ndarray:
    """Astronomical photoperiod (hours) using Forsythe et al. (1995) / CBM solar declination."""
    doy_a = np.asarray(doy, dtype=np.float64)
    theta = 0.2163108 + 2.0 * np.arctan(0.9671396 * np.tan(0.00860 * (doy_a - 186.0)))
    phi = np.arcsin(0.39795 * np.cos(theta))
    lat_rad = math.radians(lat_deg)
    arg = (math.sin(math.radians(0.8333)) + math.sin(lat_rad) * np.sin(phi)) / (
        math.cos(lat_rad) * np.cos(phi)
    )
    arg = np.clip(arg, -1.0, 1.0)
    day_len = 24.0 - (24.0 / math.pi) * np.arccos(arg)
    return np.clip(day_len, 4.0, 20.0)


def parton_logan_hourly_profile(
    day_tmin: np.ndarray,
    day_tmax: np.ndarray,
    lat_deg: float,
    doy: np.ndarray,
    a_lag: float = 1.86,
    b_lag: float = -0.17,
    c_decay: float = 2.20,
    hrs: np.ndarray | None = None,
) -> np.ndarray:
    """Continuous Parton & Logan (1981) daytime-sine / nighttime-exponential diurnal wave (v2).

    v2 fix (post-review): nocturnal cooling duration is set to the exact sunset-to-Tmin interval
        nl_eff = (24 - dl) + b_lag = (24 - t_ss) + t_min_h,
    guaranteeing exact C^0 continuity at BOTH sunset (t_ss) and morning minimum (t_min_h = t_sr + b_lag)
    for any b_lag (eliminating the v1 flat plateau when b_lag > 0 and morning jump when b_lag < 0).

    Parameters
    ----------
    day_tmin, day_tmax : shape (N_days,)
    lat_deg : site latitude in degrees
    doy : day of year (1..366), shape (N_days,)
    a_lag : lag (hours) of T_max after solar noon (default 1.86 h, Parton & Logan 1981)
    b_lag : lag (hours) of T_min after sunrise (default -0.17 h)
    c_decay : nighttime exponential decay constant (default 2.20)
    hrs : optional 1D array of local solar hours in [0, 24); defaults to 0.5, 1.5, ..., 23.5.

    Returns
    -------
    hourly_t : shape (N_days, len(hrs))
    """
    day_tmin = np.asarray(day_tmin, dtype=np.float64)
    day_tmax = np.asarray(day_tmax, dtype=np.float64)
    dtr = day_tmax - day_tmin
    dl = daylength_hours(lat_deg, doy)  # (N_days,)

    t_sr = 12.0 - 0.5 * dl  # sunrise hour (solar time)
    t_ss = 12.0 + 0.5 * dl  # sunset hour (solar time)
    t_min_h = np.clip(t_sr + b_lag, 0.25, t_ss - 1.0)  # hour of minimum temperature
    denom_day = np.maximum(dl + 2.0 * a_lag - 2.0 * b_lag, 2.0)

    # Exact duration of the nocturnal cooling interval from t_ss across midnight to t_min_h
    nl_eff = np.maximum((24.0 - t_ss) + t_min_h, 2.0)

    # Temperature at sunset from the daytime sine arch
    frac_ss = np.clip((t_ss - t_min_h) / denom_day, 0.0, 1.0)
    t_sunset = day_tmin + dtr * np.sin(math.pi * frac_ss)

    if hrs is None:
        hrs_row = (np.arange(24, dtype=np.float64) + 0.5)[None, :]  # (1, 24)
    else:
        hrs_row = np.asarray(hrs, dtype=np.float64)[None, :]

    t_min_col = t_min_h[:, None]
    t_ss_col = t_ss[:, None]
    dl_col = denom_day[:, None]
    nl_col = nl_eff[:, None]

    is_day = (hrs_row >= t_min_col) & (hrs_row <= t_ss_col)
    day_phase = np.clip((hrs_row - t_min_col) / dl_col, 0.0, 1.0)
    t_day = day_tmin[:, None] + dtr[:, None] * np.sin(math.pi * day_phase)

    # Continuous nocturnal exponential decay from T_sunset (z=0 at t_ss) to T_min (z=1 at t_min_h)
    t_after_ss = np.where(hrs_row > t_ss_col, hrs_row - t_ss_col, (24.0 - t_ss_col) + hrs_row)
    z_night = np.clip(t_after_ss / nl_col, 0.0, 1.0)
    if abs(c_decay) < 1e-6:
        decay = 1.0 - z_night
    else:
        exp_full = math.exp(-c_decay)
        decay = (np.exp(-c_decay * z_night) - exp_full) / (1.0 - exp_full)
    t_night = day_tmin[:, None] + (t_sunset[:, None] - day_tmin[:, None]) * decay

    return np.where(is_day, t_day, t_night)


def parton_logan_unit_shape(
    lat_deg: float,
    doy: np.ndarray,
    a_lag: float = 1.86,
    b_lag: float = -0.17,
    c_decay: float = 2.20,
) -> np.ndarray:
    """Return dimensionless hourly diurnal shape s(d, h) in [0, 1] such that T = T_min + DTR * s."""
    zeros = np.zeros(len(doy), dtype=np.float64)
    ones = np.ones(len(doy), dtype=np.float64)
    return parton_logan_hourly_profile(zeros, ones, lat_deg, doy, a_lag=a_lag, b_lag=b_lag, c_decay=c_decay)


def solar_offset_hours(lon_deg: float) -> int:
    """Whole-hour local mean solar time offset from UTC (round(lon / 15); |error| <= 30 min).

    Mean solar time avoids daylight-saving 23 h / 25 h discontinuities while placing the day
    boundary near local midnight (physical nocturnal cooling regime).
    """
    return int(round(float(lon_deg) / 15.0))


def to_daily_windows(
    c100_utc_1d: np.ndarray,
    lon_deg: float,
    utc_dates: "pd.DatetimeIndex",
    mode: str = "local_solar",
):
    """Re-cut a UTC hourly series into 24-hour day windows (local_solar or utc)."""
    import pandas as pd

    x = np.asarray(c100_utc_1d)
    n_days = len(utc_dates)
    assert len(x) == 24 * n_days, "hourly series must cover whole UTC days"
    if mode == "utc":
        return x, utc_dates, 0
    if mode != "local_solar":
        raise ValueError(f"unknown day-window mode: {mode}")

    off = solar_offset_hours(lon_deg)
    if off == 0:
        return x, utc_dates, 0
    start = (-off) % 24
    n_out = n_days - 1
    seg = x[start : start + 24 * n_out]
    first_local = utc_dates[0] if off < 0 else utc_dates[0] + pd.Timedelta(days=1)
    day_dates = pd.date_range(first_local, periods=n_out, freq="D")
    return seg, day_dates, off


def exact_sign_flip_pvalue(diffs: np.ndarray) -> Tuple[float, int, int]:
    """Exact two-sided paired sign-flip permutation P-value across K independent clusters.

    Returns (p_value, n_positive, K). Note minimum achievable P = 2 / 2^K for K <= 20.
    """
    x = np.asarray(diffs, dtype=np.float64)
    k = len(x)
    assert 1 <= k <= 20, f"Exact enumeration supports 1 <= K <= 20, got {k}"
    obs = abs(float(np.mean(x)))
    n_pos = int(np.sum(x > 0.0))
    n_ge = 0
    total = 1 << k
    for signs in itertools.product((-1.0, 1.0), repeat=k):
        val = abs(float(np.dot(x, signs)) / k)
        if val >= obs - 1e-15:
            n_ge += 1
    return float(n_ge / total), n_pos, k


def wilcoxon_pvalue(diffs: np.ndarray) -> float:
    """Exact two-sided Wilcoxon signed-rank P-value (handles all-zero edge case cleanly)."""
    x = np.asarray(diffs, dtype=np.float64)
    if np.all(np.abs(x) < 1e-15):
        return 1.0
    res = stats.wilcoxon(x, alternative="two-sided", method="exact")
    return float(res.pvalue)
