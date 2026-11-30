"""Day-1 Numerical Unit Tests (UT1-UT5, v2 post-external-review).

Tests:
  UT1: Analytical r', r'', r''' and T_inf1, T_inf2 vs numerical derivatives/root-finding (< 1e-10),
       O(DTR^4) small-amplitude convergence, PLUS explicit finite-amplitude counterexample showing
       why T_bar < T_inf1 alone is NOT a sufficient condition for positive bias when the daily wave
       crosses T_inf1 (requires full support inside the convex interval).
  UT2: Synthetic asymmetric warming trend reversals confirming leading-order Theorem 2 diagnostic
       in small-amplitude regime, PLUS explicit finite-amplitude counterexample proving Eq. 6 is a
       leading-order diagnostic rather than an exact sufficient condition.
  UT3: 3-point and 4-point Gauss-Chebyshev polynomial exactness (degree <= 5 and <= 7), exact
       K=12 sign-flip P = 2/4096, AND explicit cardinal-truncation discrepancy between GC3 and
       adaptive continuous sinusoidal quadrature (scipy.integrate.quad) for sharp truncation.
  UT5: Zero-parameter mean-anchored GC3-M exact mean preservation & strict [T_min, T_max] bounds,
       and exact C^0 continuity of v2 Parton-Logan at both sunset and morning minimum for any b_lag.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from env_setup import bootstrap_env

PROJECT_ROOT = bootstrap_env()

import numpy as np
from scipy import integrate, optimize
from importlib import import_module

dj = import_module("02_diurnal_jensen_lib")


def run_ut1() -> dict:
    test_cases = [
        ("left_skew_yh", 5.0, 25.0, 35.0, 1.0),
        ("steep_left_yh", 2.0, 24.0, 30.0, 1.0),
        ("mild_left_yh", 0.0, 22.0, 38.0, 1.0),
        ("generalized_a2_left", 5.0, 25.0, 35.0, 2.0),
        ("generalized_a2_sym", 10.0, 20.0, 30.0, 2.0),
    ]
    max_r1_err = max_r2_err = max_r3_err = max_tinf1_err = max_tinf2_err = 0.0

    h1 = 1e-4
    for _, tmin, topt, tmax, a in test_cases:
        grid = np.linspace(tmin + 0.15 * (tmax - tmin), tmax - 0.15 * (tmax - tmin), 41)
        _, r1, r2, r3 = dj.beta_tpc_derivatives(grid, tmin, topt, tmax, a=a)

        f0 = lambda x: dj.beta_tpc(x, tmin, topt, tmax, a=a)
        f1 = lambda x: dj.beta_tpc_derivatives(x, tmin, topt, tmax, a=a)[1]
        f2 = lambda x: dj.beta_tpc_derivatives(x, tmin, topt, tmax, a=a)[2]
        num_r1 = (-f0(grid + 2 * h1) + 8 * f0(grid + h1) - 8 * f0(grid - h1) + f0(grid - 2 * h1)) / (12 * h1)
        num_r2 = (-f1(grid + 2 * h1) + 8 * f1(grid + h1) - 8 * f1(grid - h1) + f1(grid - 2 * h1)) / (12 * h1)
        num_r3 = (-f2(grid + 2 * h1) + 8 * f2(grid + h1) - 8 * f2(grid - h1) + f2(grid - 2 * h1)) / (12 * h1)

        max_r1_err = max(max_r1_err, float(np.max(np.abs(r1 - num_r1))))
        max_r2_err = max(max_r2_err, float(np.max(np.abs(r2 - num_r2))))
        max_r3_err = max(max_r3_err, float(np.max(np.abs(r3 - num_r3))))

        t_inf1, t_inf2, _ = dj.beta_inflection_points(tmin, topt, tmax, a=a)
        root1 = optimize.brentq(
            lambda x: float(dj.beta_tpc_derivatives(np.array([x]), tmin, topt, tmax, a=a)[2][0]),
            tmin + 1e-4, topt - 1e-4, xtol=1e-13, rtol=1e-13,
        )
        max_tinf1_err = max(max_tinf1_err, abs(float(t_inf1) - root1))
        if a > 1.0:
            root2 = optimize.brentq(
                lambda x: float(dj.beta_tpc_derivatives(np.array([x]), tmin, topt, tmax, a=a)[2][0]),
                topt + 1e-4, tmax - 1e-4, xtol=1e-13, rtol=1e-13,
            )
            max_tinf2_err = max(max_tinf2_err, abs(float(t_inf2) - root2))
        else:
            assert abs(float(t_inf1) - (2.0 * topt - tmax)) < 1e-14

    # Convergence rate O(DTR^4) vs adaptive quadrature
    tmin, topt, tmax, a = 2.0, 24.0, 30.0, 1.0
    conv_slopes = {}
    for label, t_bar in [("convex_T11", 11.0), ("concave_T23", 23.0)]:
        dtrs = np.array([2.0, 1.0, 0.5, 0.25], dtype=np.float64)
        errs = []
        for d in dtrs:
            exact_val = integrate.quad(
                lambda th: float(dj.beta_tpc(t_bar + 0.5 * d * math.cos(th), tmin, topt, tmax, a=a)),
                0.0, math.pi, epsabs=1e-13, epsrel=1e-13,
            )[0] / math.pi
            approx_val = float(dj.beta_tpc(t_bar, tmin, topt, tmax, a=a)) + float(
                dj.theorem1_bias_approx(t_bar, d, tmin, topt, tmax, a=a)
            )
            errs.append(abs(exact_val - approx_val))
        conv_slopes[label] = round(float(np.polyfit(np.log(dtrs), np.log(errs), 1)[0]), 4)

    # Explicit finite-amplitude inflection-crossing counterexample (flagged in independent review):
    # Curve (2, 24, 30), a=1 -> T_inf1 = 18.0 C. At mu=17.9 C (< T_inf1) and D=10 C, daily range [12.9, 22.9]
    # stays strictly inside (2, 30) yet crosses T_inf1=18.0 -> exact bias is NEGATIVE despite r''(mu) > 0!
    mu_ce, d_ce = 17.9, 10.0
    exact_bias_ce = integrate.quad(
        lambda th: float(dj.beta_tpc(mu_ce + 0.5 * d_ce * math.cos(th), tmin, topt, tmax, a=a)),
        0.0, math.pi, epsabs=1e-13, epsrel=1e-13,
    )[0] / math.pi - float(dj.beta_tpc(mu_ce, tmin, topt, tmax, a=a))
    approx_bias_ce = float(dj.theorem1_bias_approx(mu_ce, d_ce, tmin, topt, tmax, a=a))
    assert exact_bias_ce < 0.0 < approx_bias_ce, "Expected inflection-crossing sign-reversal counterexample!"

    # Strict support Jensen guarantee verification: if [mu - D/2, mu + D/2] subset (T_min, T_inf1), bias > 0 strictly
    mu_strict, d_strict = 12.0, 8.0  # [8.0, 16.0] subset (2.0, 18.0)
    exact_strict_conv = integrate.quad(
        lambda th: float(dj.beta_tpc(mu_strict + 0.5 * d_strict * math.cos(th), tmin, topt, tmax, a=a)),
        0.0, math.pi, epsabs=1e-13, epsrel=1e-13,
    )[0] / math.pi - float(dj.beta_tpc(mu_strict, tmin, topt, tmax, a=a))
    assert exact_strict_conv > 0.0

    assert max_r1_err < 1e-10 and max_r2_err < 1e-10 and max_r3_err < 1e-8
    assert max_tinf1_err < 1e-11 and max_tinf2_err < 1e-11
    assert all(3.95 <= s <= 4.05 for s in conv_slopes.values())

    return {
        "status": "PASS",
        "max_r1_err": max_r1_err,
        "max_r2_err": max_r2_err,
        "max_r3_err": max_r3_err,
        "max_tinf1_err": max_tinf1_err,
        "max_tinf2_err": max_tinf2_err,
        "asymptotic_order_slopes": conv_slopes,
        "counterexample_inflection_crossing": {
            "curve": [2.0, 24.0, 30.0],
            "t_inf1": 18.0,
            "mu": mu_ce,
            "dtr": d_ce,
            "leading_order_approx": round(approx_bias_ce, 8),
            "exact_sine_bias": round(exact_bias_ce, 8),
        },
    }


def run_ut2() -> dict:
    tmin, topt, tmax, a = 5.0, 24.0, 32.0, 1.0
    years = np.arange(30, dtype=np.float64)
    theta = (np.arange(240, dtype=np.float64) + 0.5) * (math.pi / 240.0)
    cos_th = np.cos(theta)[None, :]

    # Case A: warming above T_opt + DTR contraction -> exact trend sign reversal
    t_bar_y = 24.4 + 0.02 * years
    dtr_y = 12.0 - 0.10 * years
    r_hourly_y = np.mean(dj.beta_tpc(t_bar_y[:, None] + 0.5 * dtr_y[:, None] * cos_th, tmin, topt, tmax, a=a), axis=1)
    r_daily_y = dj.beta_tpc(t_bar_y, tmin, topt, tmax, a=a)
    slope_hourly = float(np.polyfit(years, r_hourly_y, 1)[0])
    slope_daily = float(np.polyfit(years, r_daily_y, 1)[0])
    th2_mid = dj.theorem2_trend_bias_components(
        float(np.mean(t_bar_y)), float(np.mean(dtr_y)), 0.02, -0.10, tmin, topt, tmax, a=a
    )
    ratio = float(th2_mid["total_trend_bias"] / th2_mid["daily_slope"])
    assert slope_daily < 0.0 < slope_hourly and ratio < -1.0

    # Small-amplitude quantitative agreement
    t_small = 24.4 + 0.01 * years
    dtr_small = 2.0 - 0.02 * years
    rh_s = np.mean(dj.beta_tpc(t_small[:, None] + 0.5 * dtr_small[:, None] * cos_th, tmin, topt, tmax, a=a), axis=1)
    rd_s = dj.beta_tpc(t_small, tmin, topt, tmax, a=a)
    emp_bias_slope = float(np.polyfit(years, rh_s - rd_s, 1)[0])
    pred_bias_slope = float(
        dj.theorem2_trend_bias_components(
            float(np.mean(t_small)), float(np.mean(dtr_small)), 0.01, -0.02, tmin, topt, tmax, a=a
        )["total_trend_bias"]
    )
    rel_err = abs(emp_bias_slope - pred_bias_slope) / abs(emp_bias_slope)
    assert rel_err < 0.02

    # Explicit finite-amplitude counterexample proving Eq. 6 is a leading-order diagnostic,
    # NOT an exact sufficient condition: curve (2, 24, 30), mu=16.2, D=20, mudot=0.02, Ddot=-0.20
    c_min, c_opt, c_max = 2.0, 24.0, 30.0
    mu_c, d_c, mudot_c, ddot_c = 16.2, 20.0, 0.02, -0.20
    th2_ce = dj.theorem2_trend_bias_components(mu_c, d_c, mudot_c, ddot_c, c_min, c_opt, c_max, a=1.0)
    ratio_ce = float(th2_ce["total_trend_bias"] / th2_ce["daily_slope"])
    exact_slope_ce = integrate.quad(
        lambda th: float(
            dj.beta_tpc_derivatives(np.array([mu_c + 0.5 * d_c * math.cos(th)]), c_min, c_opt, c_max, a=1.0)[1][0]
            * (mudot_c + 0.5 * ddot_c * math.cos(th))
        ),
        0.0, math.pi, epsabs=1e-12, epsrel=1e-12,
    )[0] / math.pi
    daily_slope_ce = float(th2_ce["daily_slope"])
    assert ratio_ce < -1.0 and daily_slope_ce > 0.0 and exact_slope_ce > 0.0

    return {
        "status": "PASS",
        "caseA_daily_slope": slope_daily,
        "caseA_hourly_slope": slope_hourly,
        "caseA_leading_order_ratio": ratio,
        "small_amp_rel_err": rel_err,
        "counterexample_finite_amplitude_eq6": {
            "curve": [c_min, c_opt, c_max],
            "mu": mu_c,
            "dtr": d_c,
            "mudot": mudot_c,
            "ddot": ddot_c,
            "leading_order_ratio": round(ratio_ce, 5),
            "daily_slope": round(daily_slope_ce, 8),
            "exact_integral_slope": round(exact_slope_ce, 8),
        },
    }


def run_ut3() -> dict:
    nodes3 = dj.gauss_chebyshev_nodes(3)
    theta = (np.arange(10000, dtype=np.float64) + 0.5) * (math.pi / 10000.0)
    x_exact = np.cos(theta)

    max_deg5_err = max(abs(float(np.mean(x_exact ** deg)) - float(np.mean(nodes3 ** deg))) for deg in range(6))
    deg6_err = abs(float(np.mean(x_exact ** 6)) - float(np.mean(nodes3 ** 6)))
    assert max_deg5_err < 1e-13 and deg6_err > 1e-3

    nodes4 = dj.gauss_chebyshev_nodes(4)
    max_deg7_err = max(abs(float(np.mean(x_exact ** deg)) - float(np.mean(nodes4 ** deg))) for deg in range(8))
    assert max_deg7_err < 1e-13

    p_unanimous, n_pos, k = dj.exact_sign_flip_pvalue(np.ones(12))
    assert k == 12 and n_pos == 12 and abs(p_unanimous - (2.0 / 4096.0)) < 1e-15

    # Explicit cardinal-truncation discrepancy test (curve (10,20,25), day [5, 35]):
    # confirms smooth polynomial exactness does NOT imply zero single-day error under hard truncation,
    # while Qref (n_pts=128) converges closely to adaptive quad.
    gc3_trunc = float(dj.eval_gauss_chebyshev_daily(np.array([5.0]), np.array([35.0]), 10.0, 20.0, 25.0, q=3)[0])
    qref_trunc = float(dj.eval_sine_ref_daily(np.array([5.0]), np.array([35.0]), 10.0, 20.0, 25.0, n_pts=128)[0])
    quad_trunc = integrate.quad(
        lambda th: float(dj.beta_tpc(20.0 + 15.0 * math.cos(th), 10.0, 20.0, 25.0, a=1.0)),
        0.0, math.pi, epsabs=1e-12, epsrel=1e-12,
    )[0] / math.pi
    assert abs(gc3_trunc - quad_trunc) > 0.10
    assert abs(qref_trunc - quad_trunc) < 5e-4

    return {
        "status": "PASS",
        "gc3_max_err_deg0_to_5": max_deg5_err,
        "gc3_deg6_err": deg6_err,
        "gc4_max_err_deg0_to_7": max_deg7_err,
        "exact_sign_flip_k12_min_p": p_unanimous,
        "truncation_stress_case": {
            "gc3": round(gc3_trunc, 6),
            "qref_128": round(qref_trunc, 6),
            "adaptive_quad": round(quad_trunc, 6),
            "qref_128_abs_err": round(abs(qref_trunc - quad_trunc), 6),
        },
    }


def run_ut5() -> dict:
    """UT5: GC3-M exact mean preservation & bounds + v2 Parton-Logan C^0 continuity."""
    # 1. GC3-M exactness on linear functions and strict [T_min, T_max] bounds
    t_min = np.array([10.0, 5.0, 12.0, 0.0])
    t_max = np.array([22.0, 25.0, 24.0, 20.0])
    # Asymmetries inside |T_mid - T_24| <= (sqrt(3)/6)*DTR (~0.2887*DTR)
    t_24 = np.array([14.8, 13.0, 19.2, 7.5])
    w1, w2, w3 = dj.gc3_mean_anchored_weights(t_min, t_max, t_24)
    nodes = dj.gauss_chebyshev_nodes(3)
    t_mid = 0.5 * (t_min + t_max)
    half = 0.5 * (t_max - t_min)
    t1, t2, t3 = t_mid + half * nodes[0], t_mid + half * nodes[1], t_mid + half * nodes[2]
    rec_mean = w1 * t1 + w2 * t2 + w3 * t3
    max_mean_err = float(np.max(np.abs(rec_mean - t_24)))
    assert max_mean_err < 1e-13
    assert np.all(w1 >= -1e-15) and np.all(w2 >= -1e-15) and np.all(w3 >= -1e-15)
    assert np.all(t1 < t_max) and np.all(t3 > t_min)

    # 2. v2 Parton-Logan C^0 continuity at sunset (t_ss) AND morning minimum (t_min_h) for b_lag < 0 and b_lag > 0
    max_boundary_jump = 0.0
    eps = 1e-7
    for lat in (-35.0, 0.0, 52.0):
        for doy in (15.0, 172.0):
            dl = float(dj.daylength_hours(lat, np.array([doy]))[0])
            t_sr = 12.0 - 0.5 * dl
            t_ss = 12.0 + 0.5 * dl
            for a_lag, b_lag, c_dec in [(1.86, -0.17, 2.20), (2.20, +1.50, 1.50), (1.50, +0.50, 3.00)]:
                t_min_h = max(0.25, min(t_sr + b_lag, t_ss - 1.0))
                probe = np.array([t_min_h - eps, t_min_h + eps, t_ss - eps, t_ss + eps])
                vals = dj.parton_logan_hourly_profile(
                    np.array([10.0]), np.array([26.0]), lat, np.array([doy]),
                    a_lag=a_lag, b_lag=b_lag, c_decay=c_dec, hrs=probe,
                )[0]
                jump_min = abs(float(vals[1] - vals[0]))
                jump_ss = abs(float(vals[3] - vals[2]))
                max_boundary_jump = max(max_boundary_jump, jump_min, jump_ss)
    assert max_boundary_jump < 1e-4, f"Parton-Logan boundary discontinuity: {max_boundary_jump}"

    return {
        "status": "PASS",
        "gc3m_max_mean_preservation_err": max_mean_err,
        "pl_v2_max_boundary_jump_eps1e7": round(max_boundary_jump, 9),
    }


def main():
    res = {
        "UT1_derivatives_inflections_O_DTR4_and_counterexample": run_ut1(),
        "UT2_asymmetric_warming_diagnostic_and_counterexample": run_ut2(),
        "UT3_gauss_chebyshev_exactness_truncation_and_sign_flip": run_ut3(),
        "UT5_gc3m_mean_preservation_and_pl_continuity": run_ut5(),
    }
    out_dir = PROJECT_ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "unit_test_results.json"
    out_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(res, indent=2))
    print("ALL UNIT TESTS (UT1, UT2, UT3, UT5) PASSED!")


if __name__ == "__main__":
    main()
