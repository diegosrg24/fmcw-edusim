"""PB6c part 1 -- signed displacement from a REAL stepped-frequency record with a DECLARED positive range band (`dsp_sfcw_motion.displacement_from_sfcw_real`). SYNTHETIC.

Everything is an EXAMPLE (laboratory-like SFCW band 2.1475 GHz / 5.05 MHz / N = 100 / T_step 0.5 ms; scaled scene c = 1000 m/s); only the 0.2 Hz oscillation is the researcher's case. Truth enters
ONLY to build the oracles and AFTER the estimates.

ORACLES (independent of fmcwsim.dsp_sfcw_motion / dsp_motion / dsp_sfcw): (1) numpy direct summation of the real step vector y_k = Re z_k with the Hann weights of scipy; (2) the closed-form
kernel K(u) = sum w_k cos(2 pi (k - k_w) u / M) / sum w and the DERIVED direct / mirror decomposition p = (D + Mi) / 2 (module docstring R1-R2) re-written here; (3) an EXACT record built without
any fmcwsim physics module: z_k(t) = a_k exp(-j 2 pi f_k tau(t) + j theta) with tau = 2 R(t_r) / c, t_r the retarded-time fixed point (closed form, `test_ext_b3_common.retarded_time`);
(4) the E5 mixer of the lab SFCW scene (real channel == the I channel of the I/Q run, bit for bit) through the I/Q route of the SAME scene as the cross-check; (5) scipy.special / numpy for the
Bessel and noise statements. Tolerances are DERIVED (the term beside each assertion) or labelled EMPIRICAL.
"""
import dataclasses
import functools
import math
from types import MappingProxyType

import numpy as np
import pytest
import scipy.signal.windows as sw
import scipy.special as sp

import test_ext_b3_common as K
from fmcwsim import adc
from fmcwsim import dsp_record as R
from fmcwsim import dsp_sfcw as SF
from fmcwsim import dsp_sfcw_motion as SM
from fmcwsim import ext_chain as ec
from fmcwsim import ext_reference as xr
from fmcwsim import waveform as wf

TWO_PI = 2.0 * math.pi
C0 = K.C0
X_R, PHI, R0, THETA = 3.0e-3, 0.8, 1.5, 0.9
PLAN_LAB = K.lab_plan("coherent", rmax=6.0)
# a 32-step geometry with the same cell (0.2965 m) and a SHORT unambiguous range (9.49 m): the mirror of a target at 0.5 m is only 3.4 cells from 0, so rho is ~ 6e-3 (NOT negligible)
PLAN_NEAR = SF.SfcwPlan(2.1475e9, 15.8e6, 32, 0.5e-3, "coherent", 1.0e-6, 3.0, min_samples_per_dwell=1)


# ---------------------------------------------------------------------------------------------------------------------------------- oracles
def kernel(plan, n_fft):
    """K(u) of the periodic Hann (scipy), as a function of u in padded bins: real, symmetric about k_w = N / 2."""
    n = plan.n_steps
    w = sw.get_window("hann", n, fftbins=True)
    k = np.arange(n)
    kw = np.sum(k * w) / np.sum(w)
    return (lambda u: float(np.sum(w * np.cos(TWO_PI * (k - kw) * u / n_fft)) / np.sum(w))), w, kw


def exact_z(plan, n_sweeps, range_fn, theta=THETA, a_k=None):
    """The settled dwell values of an oscillating / moving point target (one sample at the middle of every dwell), EXACT: z = a_k exp(-j 2 pi f_k tau + j theta), tau = 2 R(t_r) / c."""
    n_steps, t_step = plan.n_steps, plan.t_step_s
    n = n_steps * n_sweeps
    t = (np.arange(n) + 0.5) * t_step
    tr = K.retarded_time(range_fn, t, plan.c_mps)
    tau = 2.0 * range_fn(tr) / plan.c_mps
    k = np.arange(n) % n_steps
    fk = plan.f0_hz + k * plan.df_hz
    a = np.ones(n_steps) if a_k is None else np.asarray(a_k, dtype=float)
    return a[k] * np.exp(-2j * math.pi * fk * tau + 1j * theta), 1.0 / t_step, t_step / 2.0


def osc_fn(r0=R0, x_r=X_R, f=K.FM, phi=PHI):
    return K.sin_range(r0, x_r, f, phi)


@functools.lru_cache(maxsize=None)
def exact_pair(which, theta=THETA, a_taper=False):
    """(z, fs, t0) of the exact record of the scene `which` ('lab' | 'near'), 500 sweeps (5 periods of 0.2 Hz)."""
    plan = PLAN_LAB if which == "lab" else PLAN_NEAR
    r0 = R0 if which == "lab" else 0.5
    a = None
    if a_taper:
        a = plan.f0_hz / (plan.f0_hz + np.arange(plan.n_steps) * plan.df_hz)                  # a_k ~ 1 / f_k: the radar-equation-like taper of the lab-like example (-19 % over the band)
    return exact_z(plan, 500, osc_fn(r0), theta, a)


def routes(which, theta=THETA, a_taper=False, centroid="weights", step_amplitudes=None, band=None, max_mirror_ratio=0.2, **kw):
    plan = PLAN_LAB if which == "lab" else PLAN_NEAR
    r0 = R0 if which == "lab" else 0.5
    band = band or ((1.2, 1.8) if which == "lab" else (0.35, 0.65))
    z, fs, t0 = exact_pair(which, theta, a_taper)
    iq = SM.displacement_from_sfcw(R.from_arrays(z, fs, t0), plan, dc="none", centroid="weights", range_m=r0)
    re = SM.displacement_from_sfcw_real(R.from_arrays(z.real.copy(), fs, t0), plan, range_band_m=band, dc="none", centroid=centroid, step_amplitudes=step_amplitudes, range_m=r0,
                                        max_mirror_ratio=max_mirror_ratio, **kw)
    return iq, re


def predicted_difference(plan, res, fn, theta):
    """First-order series x_real - x_iq of the mirror (module docstring R2), re-derived here: -(lambda / 4 pi)(arg(1 + mu_n) - mean), mu_n = K(x_n + m) / K(x_n - m) exp(-2 j theta +
    j 8 pi R_n / lambda_eff), with R_n the exact range of the reflection instant of the received instant t_n of the estimate (retarded-time fixed point) and K the scipy-Hann kernel."""
    kf, _, _ = kernel(plan, res.n_fft)
    tn = np.asarray(res.t_s)
    rn = fn(K.retarded_time(fn, tn, plan.c_mps))
    x = 2.0 * res.n_fft * plan.df_hz * rn / plan.c_mps
    m = res.bin_index
    mu = np.array([kf(xx + m) / kf(xx - m) for xx in x]) * np.exp(-2j * theta + 8j * math.pi * rn / res.wavelength_m)
    ang = np.angle(1.0 + mu)
    return -(res.wavelength_m / (4.0 * math.pi)) * (ang - ang.mean()), mu


def lead_m(x_r, f, name_w, t_step):
    """Amplitude loss of the weighted sweep average (1/2) x_r omega^2 sigma_t^2 (independent re-derivation of the PB3 term, flat amplitude)."""
    n = name_w.size
    c = np.sum(np.arange(n) * name_w) / np.sum(name_w)
    s2 = float(np.sum(name_w * (np.arange(n) - c) ** 2) / np.sum(name_w))
    return 0.5 * x_r * (TWO_PI * f) ** 2 * s2 * t_step ** 2


# =============================================================================================================== R1 / R2: the bin of a real step vector
@pytest.mark.parametrize("n_fft", [100, 256])
def test_real_bin_is_the_sum_of_a_direct_and_a_mirror_term_closed_form(n_fft):
    """p[m] = sum w y_k exp(+j 2 pi k m / M) / sum w by DIRECT numpy summation of y = Re z equals (D + Mi) / 2 with D, Mi the closed forms of the module docstring (R1) and the scipy-Hann
    kernel, for targets anywhere in the lower half of the range: exact algebra, tolerance = 4 N eps of the sums (DERIVED: N terms of modulus <= 1 each carrying a few roundings)."""
    plan = PLAN_LAB
    kf, w, kw = kernel(plan, n_fft)
    k = np.arange(plan.n_steps)
    fk = plan.f0_hz + k * plan.df_hz
    tol = 1.0e-12                                                                      # N eps ~ 2e-14 per sum, a few sums: 1e-12 is 50 x that (DERIVED, generous)
    for r in (0.31, 1.5, 2.77, 6.0, 13.9):
        for m in (3, 10, 37):
            y = np.cos(-4.0 * math.pi * fk * r / C0 + THETA)
            p = np.sum(w * y * np.exp(2j * math.pi * k * m / n_fft)) / np.sum(w)
            x = 2.0 * n_fft * plan.df_hz * r / C0
            d = 0.5 * np.exp(1j * (THETA - 4.0 * math.pi * plan.f0_hz * r / C0 - TWO_PI * kw * (x - m) / n_fft)) * kf(x - m)
            mi = 0.5 * np.exp(1j * (-THETA + 4.0 * math.pi * plan.f0_hz * r / C0 + TWO_PI * kw * (x + m) / n_fft)) * kf(x + m)
            assert abs(p - (d + mi)) < tol, (r, m, abs(p - (d + mi)))


def test_phase_error_of_the_mirror_obeys_the_exact_arcsin_bound_and_the_first_order_law():
    """arg p = arg D + arg(1 + mu) (exact) with mu = Mi / D: |arg(1 + mu)| <= arcsin|mu| for |mu| < 1 (exact) and |arg(1 + mu) - Im mu| <= |mu|^2 / (2 (1 - |mu|)) (the tail of ln(1 + mu); DERIVED). The
    ratio rho = |K(x + m)| / |K(x - m)| of the module is the oracle's own: `SM.mirror_ratio` against the scipy kernel at many positions."""
    plan = PLAN_NEAR
    n_fft = 64
    kf, w, kw = kernel(plan, n_fft)
    k = np.arange(plan.n_steps)
    fk = plan.f0_hz + k * plan.df_hz
    lam = C0 / (plan.f0_hz + kw * plan.df_hz)
    m = 2
    seen = 0
    for r in np.linspace(0.45, 0.62, 25):
        y = np.cos(-4.0 * math.pi * fk * r / C0 + THETA)
        z = np.exp(-4j * math.pi * fk * r / C0 + 1j * THETA)
        p = np.sum(w * y * np.exp(2j * math.pi * k * m / n_fft))
        dd = 0.5 * np.sum(w * z * np.exp(2j * math.pi * k * m / n_fft))
        mu = p / dd - 1.0
        x = 2.0 * n_fft * plan.df_hz * r / C0
        rho = abs(kf(x + m) / kf(x - m))
        assert abs(abs(mu) - rho) < 1e-12 and abs(mu) < 1.0
        err = float(np.angle(1.0 + mu))
        assert abs(err) <= math.asin(abs(mu)) + 1e-15
        assert abs(err - mu.imag) <= abs(mu) ** 2 / (2.0 * (1.0 - abs(mu))) + 1e-15
        phi_pred = -2.0 * THETA + 8.0 * math.pi * r / lam                                    # the phase of mu (module R1)
        assert abs(np.angle(mu * np.sign(kf(x + m) / kf(x - m)) * np.exp(-1j * phi_pred)) ) < 1e-9
        got = SM.mirror_ratio(w, plan, n_fft, m, np.array([r]))[0]
        assert got == pytest.approx(rho, rel=1e-9)
        seen += 1
    assert seen == 25


def test_the_sensitivity_to_the_displacement_vanishes_when_the_mirror_coincides_with_the_line():
    """d(arg p)/dR = -(4 pi / lambda_eff)[1 - 2 rho (rho + cos Phi) / (1 + rho^2 + 2 rho cos Phi)] (EXACT, derived in the module docstring R2). At rho = 1 it is 0 (R = c/(4 df): the line and its
    conjugate coincide, y_k = +-a cos(...) carries no sign information) and for rho > 1 it has the sign of the MIRROR. Checked by central finite differences of the direct sum (numpy): the
    finite-difference step 1e-7 m limits the relative truncation error to (h 4 pi / lambda)^2 / 6 ~ 1e-13 (DERIVED)."""
    plan = PLAN_LAB
    n_fft = plan.n_steps
    kf, w, kw = kernel(plan, n_fft)
    k = np.arange(plan.n_steps)
    fk = plan.f0_hz + k * plan.df_hz
    lam = C0 / (plan.f0_hz + kw * plan.df_hz)

    def argp(r, m):
        y = np.cos(-4.0 * math.pi * fk * r / C0 + THETA)
        return np.angle(np.sum(w * y * np.exp(2j * math.pi * k * m / n_fft)))

    h = 1.0e-7
    r_c = plan.unambiguous_range_m / 2.0                                              # c / (4 df): x = M / 2, the line and its image at the same bin m = M / 2
    slope0 = (argp(r_c + h, n_fft // 2) - argp(r_c - h, n_fft // 2)) / (2 * h)
    assert abs(slope0) < 1e-6 * 4.0 * math.pi / lam                                  # zero sensitivity (the direct slope is -4 pi / lambda = -100.6 rad/m)
    hk = 1.0e-5                                                                      # step for d s / dR of the kernel ratio (smooth on the scale of a cell, 0.3 m): relative error (hk 3.4 /m)^2 ~ 1e-9
    for r, m in ((1.5, 5), (1.5, 6), (0.9, 3), (2.2, 8)):
        def s_of(rr):
            xx = 2.0 * n_fft * plan.df_hz * rr / C0
            return kf(xx + m) / kf(xx - m)
        s = s_of(r)
        ds = (s_of(r + hk) - s_of(r - hk)) / (2 * hk)
        mu = s * np.exp(1j * (-2.0 * THETA + 8.0 * math.pi * r / lam))
        mu_prime = (ds / s + 8j * math.pi / lam) * mu                               # d mu / dR (the kernel ratio varies with R too: near a null of K(x + m) its log-derivative is large)
        pred = -4.0 * math.pi / lam + float(np.imag(mu_prime / (1.0 + mu)))         # d arg D / dR + d arg(1 + mu) / dR  (EXACT)
        fd = (argp(r + h, m) - argp(r - h, m)) / (2 * h)
        assert fd == pytest.approx(pred, rel=1e-7), (r, m, fd, pred)
        # the constant-rho form of the docstring is the part -(4 pi / lambda)(1 - 2 rho (rho + cos Phi) / (...)) of this slope
        rho = abs(s)
        cphi = math.cos(-2.0 * THETA + 8.0 * math.pi * r / lam + (math.pi if s < 0 else 0.0))
        const_rho = -(4.0 * math.pi / lam) * (1.0 - 2.0 * rho * (rho + cphi) / (1.0 + rho ** 2 + 2.0 * rho * cphi))
        assert const_rho - (-4.0 * math.pi / lam) == pytest.approx(float(np.imag(1j * (8.0 * math.pi / lam) * mu / (1.0 + mu))), rel=1e-9, abs=1e-12)
    # rho > 1 (the image nearer to the bin than the line): the slope has the sign of the MIRROR, +4 pi / lambda to first order. Line at c/(4 df) - 0.4 cell, bin at its image (M - x).
    m_img = n_fft // 2 + 2
    r = r_c - 0.4 * plan.resolution_cell_m
    sl = (argp(r + h, m_img) - argp(r - h, m_img)) / (2 * h)
    x = 2.0 * n_fft * plan.df_hz * r / C0
    assert abs(kf(x + m_img)) > abs(kf(x - m_img))                                  # rho > 1 here (the bin is 1.6 bins from the image, 2.4 from the line? checked by the kernel)
    assert sl > 0.0                                                                 # the sign of the mirror (an approaching-looking reading of a receding...): the direct slope is NEGATIVE


# ======================================================================================================== exact-record oracle: sign, truth, cross-check
def test_receding_oscillation_gives_a_positive_displacement_real_route_equals_the_iq_route_to_the_mirror_term_lab():
    """EXACT record (retarded-time oracle, flat amplitude, no quantization) of the lab oscillation: the REAL route reproduces the exact displacement and the I/Q route of the SAME record. Signed test:
    the receding half-period (dR/dt > 0) has a POSITIVE displacement: the recovered series is positively correlated with R(t) - R_mean (and NOT with its mirror). Budget for |x_real - truth|:
    the I/Q-route budget (curvature lead + off-bin time-correction residual, DERIVED as in PB3) + the mirror bound reported by the route (DERIVED)."""
    iq, re = routes("lab")
    fn = osc_fn()
    t = np.asarray(re.t_s)
    truth = K.truth_at(t, R0, X_R, K.FM, PHI)
    x_re, x_iq = np.asarray(re.displacement_m), np.asarray(iq.displacement_m)
    assert np.array_equal(t, np.asarray(iq.t_s)) and re.bin_index == iq.bin_index and re.wavelength_m == iq.wavelength_m
    assert float(np.corrcoef(x_re, truth)[0, 1]) > 0.999999                          # signed: positive correlation with the receding displacement
    assert float(np.mean(x_re * truth)) > 0.0
    w = sw.get_window("hann", PLAN_LAB.n_steps, fftbins=True)
    lead = lead_m(X_R, K.FM, w, K.LAB_T)
    dt = float(re.time_correction_s)
    v_pk = TWO_PI * K.FM * X_R
    t_res = v_pk * dt * 0.5 + 1e-12                                                  # the off-bin residual is at most half of dt at half a grid step (module warning: 0.24 here); generous, DERIVED upper bound
    err_re = float(np.max(np.abs(x_re - truth)))
    assert err_re <= lead + t_res + re.mirror_displacement_bound_m
    assert float(np.max(np.abs(x_iq - truth))) <= lead + t_res
    # the mirror bound is a bound, not an estimate: the actual difference is far below it
    diff = x_re - x_iq
    assert float(np.max(np.abs(diff))) <= re.mirror_displacement_bound_m
    pred, mu = predicted_difference(PLAN_LAB, re, fn, THETA)
    # EMPIRICAL residual: observed 1.3e-8 .. 2.9e-8 m (lab) over theta in {0, 0.9, 1.9}: the quadratic phase of the intra-sweep motion leaks into the far (10-cell) sidelobe at which the mirror
    # is read (HYPOTHESIS, not verified); floor 5e-8 m + 5 % of the predicted peak
    assert float(np.max(np.abs(diff - pred))) <= 5.0e-8 + 0.05 * float(np.max(np.abs(pred)))
    assert re.mirror_ratio_band_max >= float(np.max(np.abs(mu)))                       # the band worst case contains the actual ratio
    assert type(re) is SM.SfcwRealDisplacementResult and isinstance(re, SM.SfcwDisplacementResult) and type(iq) is SM.SfcwDisplacementResult


@pytest.mark.parametrize("theta", [0.0, 0.9, 1.9, 2.9])
def test_the_mirror_cost_is_predicted_in_the_near_geometry_where_rho_is_percent_level(theta):
    """32-step geometry, target at 0.5 m (S = 3.4 cells from 0): rho_hat = 6.3e-3. The real-minus-I/Q series equals the first-order mirror prediction -(lambda / 4 pi)(arg(1 + mu) - mean) of the
    scipy-kernel oracle (peak 1e-5 m, depending on the unknown theta through Phi_0), the route's bound holds with margin, and the predicted fundamental bias rho J1(2 beta) / beta bounds the relative
    amplitude error of the fitted oscillation (J1 from scipy.special). Residual: EMPIRICAL 5 % of the predicted peak + 5e-8 m (observed <= 2.6 %)."""
    iq, re = routes("near", theta=theta)
    fn = osc_fn(0.5)
    diff = np.asarray(re.displacement_m) - np.asarray(iq.displacement_m)
    pred, mu = predicted_difference(PLAN_NEAR, re, fn, theta)
    peak = float(np.max(np.abs(pred)))
    assert peak > 5.0e-6                                                             # the mirror is a REAL effect here (> 5 um of a 3 mm oscillation)
    assert float(np.max(np.abs(diff - pred))) <= 5.0e-8 + 0.05 * peak
    assert float(np.max(np.abs(diff))) <= re.mirror_displacement_bound_m and float(np.max(np.abs(mu))) <= re.mirror_ratio_band_max
    assert re.mirror_ratio_at_estimate == pytest.approx(float(np.mean(np.abs(mu))), rel=0.05)      # ESTIMATE at the refined peak of the reference sweep vs the mean true ratio (EMPIRICAL 5 %)
    # fundamental: amplitude of the fit
    o_iq = SM.analyze_sfcw_oscillation(iq, f_bracket_hz=(0.1, 0.4), t_ref_s=0.0)
    o_re = SM.analyze_sfcw_oscillation(re, f_bracket_hz=(0.1, 0.4), t_ref_s=0.0)
    beta = 4.0 * math.pi * X_R / re.wavelength_m
    bound_rel = 2.0 * float(np.max(np.abs(mu))) * abs(sp.jv(1, 2.0 * beta)) / beta
    rel = abs(o_re.fit.amplitude_m - o_iq.fit.amplitude_m) / X_R
    assert rel <= bound_rel * 1.05 + 1e-6                                           # first order in rho, the factor 2 of the doubled Doppler of the image (5 % and 1e-6: second-order terms and the fit's own floor, EMPIRICAL)
    assert re.mirror_fundamental_bias_rel(X_R) == pytest.approx(2.0 * re.mirror_ratio_band_max * abs(sp.jv(1, 2.0 * beta)) / beta, rel=1e-9)      # the series of J1 against scipy
    assert re.mirror_fundamental_bias_rel(X_R) <= re.mirror_amplitude_bias_bound_rel + 1e-15


def test_analysis_of_the_real_result_recovers_f_amplitude_and_the_signed_phase():
    """`analyze_sfcw_oscillation` accepts the real result (subclass) and the fitted PHASE is the mechanical phase phi_m of R = R_mean + x_r sin(2 pi f t + phi_m) (the sign of the phase fixes
    the sign of the displacement: a sign error would give phi_m + pi). Budget: the I/Q-route budget of PB3 (lead 6e-5 relative of the amplitude, phase: quantization-free) + the mirror bound."""
    iq, re = routes("lab")
    o = SM.analyze_sfcw_oscillation(re, f_bracket_hz=(0.1, 0.4), t_ref_s=0.0)
    assert abs(o.fit.f_hz - K.FM) < 1.0e-6                                           # EMPIRICAL (observed 8e-8 Hz) far below the resolution 1/T_obs = 0.04 Hz
    w = sw.get_window("hann", PLAN_LAB.n_steps, fftbins=True)
    assert abs(o.fit.amplitude_m - X_R) <= lead_m(X_R, K.FM, w, K.LAB_T) + 0.5 * TWO_PI * K.FM * X_R * re.time_correction_s * 0.0 + re.mirror_amplitude_bias_bound_rel * X_R + 1e-9
    assert float(abs(K.wrap(o.fit.phase_rad - PHI))) <= re.mirror_phase_bound_rad / (4 * math.pi * X_R / re.wavelength_m) * 2 + 1.0e-3      # phase: mirror phase bound / beta, EMPIRICAL 1 mrad (as PB3: delay terms)
    assert o.fit.amplitude_m > 0.0 and re.label == "SYNTHETIC" and "ESTIMATES" in re.validity_note and "DECLARATION" in re.validity_note


@pytest.mark.parametrize("v_sign", [+1, -1])
def test_constant_velocity_target_signed_slope_in_the_declared_band(v_sign):
    """A target moving at v = +- 1 mm/s (v > 0 RECEDING) for 25 s (sweeps of 50 ms): the recovered displacement has the slope +v (receding: positive) resp. -v. The slope is the least-squares slope of the
    series vs the instants of the estimate; the exact scene is the retarded-time oracle. Tolerance: the series is exact to the DERIVED first-order range-Doppler coupling (a constant offset: no
    slope effect) and the mirror, whose slope-equivalent is (8 pi v / lambda) rho (lambda / 4 pi) = 2 v rho (rho = 4.4e-4 band max): 1e-3 relative is above 2 rho (DERIVED)."""
    v = 1.0e-3 * v_sign
    plan = PLAN_LAB
    fn = lambda t: R0 + v * np.asarray(t, dtype=float)               # noqa: E731
    z, fs, t0 = exact_z(plan, 500, fn)
    re = SM.displacement_from_sfcw_real(R.from_arrays(z.real.copy(), fs, t0), plan, range_band_m=(1.2, 1.8), dc="none", range_m=R0)
    t = np.asarray(re.t_s)
    slope = float(np.polyfit(t, np.asarray(re.displacement_m), 1)[0])
    assert slope * v_sign > 0.0
    assert slope == pytest.approx(v, rel=2.0e-3 + 2.0 * re.mirror_ratio_band_max)       # 2e-3: the arc beta = 4 pi (25 mm) / lambda ~ 2.5 rad adds the mirror harmonics (2 rho of the slope, DERIVED) + the wavelength
    #                                                                                      of the sweep centroid vs the exact (0, derived 2nd order), EMPIRICAL margin


def test_a_wrong_band_declaration_flips_the_sign_and_the_record_cannot_tell(tmp_path=None):
    """R3: the real record of a RECEDING target at c/(2 df) - R0 (28.2 m, beyond the plan's R_max: the premise of the declaration is violated) is, up to a constant phase, the record of a target at
    R0 APPROACHING. Declared band at R0 => the route returns the NEGATIVE of the true displacement: the sign IS the declaration. The I/Q route, which has no such ambiguity, returns the true
    sign for the same scene (declared range 28.2 m). The two real records agree to the constant phase: Re z' = Re(e^{j c} z(v -> -v)): shown by the recovered slope."""
    plan = PLAN_LAB
    u = plan.unambiguous_range_m
    v = 1.0e-3
    fn_far = lambda t: (u - R0) + v * np.asarray(t, dtype=float)       # noqa: E731  receding, at 28.18 m
    fn_near = lambda t: R0 - v * np.asarray(t, dtype=float)           # noqa: E731  approaching, at 1.5 m
    z_far, fs, t0 = exact_z(plan, 500, fn_far)
    z_near, _, _ = exact_z(plan, 500, fn_near)
    re_far = SM.displacement_from_sfcw_real(R.from_arrays(z_far.real.copy(), fs, t0), plan, range_band_m=(1.2, 1.8), dc="none", range_m=R0)
    re_near = SM.displacement_from_sfcw_real(R.from_arrays(z_near.real.copy(), fs, t0), plan, range_band_m=(1.2, 1.8), dc="none", range_m=R0)
    t = np.asarray(re_far.t_s)
    s_far = float(np.polyfit(t, np.asarray(re_far.displacement_m), 1)[0])
    s_near = float(np.polyfit(t, np.asarray(re_near.displacement_m), 1)[0])
    assert s_far < 0.0 and s_near < 0.0                                               # both negative: the receding target at the mirror position reads as an approaching one at R0
    assert s_far == pytest.approx(s_near, rel=2.0e-3 + 4.0 * re_far.mirror_ratio_band_max)
    iq_far = SM.displacement_from_sfcw(R.from_arrays(z_far, fs, t0), plan, dc="none", range_m=u - R0)
    assert float(np.polyfit(t, np.asarray(iq_far.displacement_m), 1)[0]) == pytest.approx(v, rel=2e-3)      # the I/Q route has the true sign


# ==================================================================================================================== taper (R4)
def test_amplitude_taper_scale_error_is_predicted_and_removed_by_a_declared_taper():
    """a_k ~ 1 / f_k (-19 % over the lab-like band): the 'weights' centroid leaves the relative scale error df (k_g - k_w) / f_w with k_g the centroid of w a (independent numpy, first-order cumulant,
    DERIVED); `centroid='declared_taper'` with the DECLARED a_k removes it to the next-order term. A 'measured_taper' centroid does not exist for a real record (REFUSED 'centroid'). The amplitude is
    the fit of `analyze_sfcw_oscillation`; budget: lead (6e-5) + mirror bound + the third-cumulant remainder (EMPIRICAL 2e-5)."""
    plan = PLAN_LAB
    a = plan.f0_hz / (plan.f0_hz + np.arange(plan.n_steps) * plan.df_hz)
    w = sw.get_window("hann", plan.n_steps, fftbins=True)
    k = np.arange(plan.n_steps)
    kw, kg = np.sum(k * w) / np.sum(w), np.sum(k * w * a) / np.sum(w * a)
    f_w = plan.f0_hz + kw * plan.df_hz
    scale = plan.df_hz * (kg - kw) / f_w
    assert -2e-3 < scale < -1e-3                                                     # the example of the docstring: about -1.3e-3
    iq_ref = None
    _, re_w = routes("lab", a_taper=True)
    _, re_d = routes("lab", a_taper=True, centroid="declared_taper", step_amplitudes=a)
    lead = 6.4e-5                                                                    # relative (1/2)(2 pi f sigma_t)^2 of the module docstring for 0.2 Hz, Hann, T_step 0.5 ms
    o_w = SM.analyze_sfcw_oscillation(re_w, f_bracket_hz=(0.1, 0.4), t_ref_s=0.0)
    o_d = SM.analyze_sfcw_oscillation(re_d, f_bracket_hz=(0.1, 0.4), t_ref_s=0.0)
    mir = re_w.mirror_amplitude_bias_bound_rel
    assert abs(o_w.fit.amplitude_m / X_R - 1.0 - scale) <= lead + mir + 2.0e-5
    assert abs(o_d.fit.amplitude_m / X_R - 1.0) <= lead + mir + 2.0e-5
    assert abs(re_d.weight_centroid_step - kg) < 1e-12 and re_d.weight_centroid_mode == "declared_taper" and re_w.weight_centroid_mode == "weights"
    assert math.isnan(re_w.taper_scale_error_rel) and any("cannot be MEASURED" in x for x in re_w.warnings)      # NOT_EVALUATED, stated
    z, fs, t0 = exact_pair("lab", THETA, True)
    with pytest.raises(SM.SfcwMotionRefusal) as e:
        SM.displacement_from_sfcw_real(R.from_arrays(z.real.copy(), fs, t0), plan, range_band_m=(1.2, 1.8), dc="none", centroid="measured_taper")
    assert e.value.parameter == "centroid"
    for kw_ in (dict(centroid="declared_taper"), dict(step_amplitudes=a)):
        with pytest.raises(SM.SfcwMotionRefusal) as e:
            SM.displacement_from_sfcw_real(R.from_arrays(z.real.copy(), fs, t0), plan, range_band_m=(1.2, 1.8), dc="none", **kw_)
        assert e.value.parameter == "step_amplitudes"
    del iq_ref


# ========================================================================================================== E5 scene (real channel == I channel)
@functools.lru_cache(maxsize=None)
def e5_lab_pair(n=K.LAB_NS):
    t1 = K.osc_spec(R0, X_R, K.FM, PHI)
    w = wf.SteppedFrequencyWaveform(K.LAB_F0, K.LAB_DF, K.LAB_N, K.LAB_T)
    out = []
    for iq in (K.iqm.IQConfig(), None):
        sc = ec.Scenario(K.sfcw_scene([t1], w, "coherent", iq=iq), K.LAB_FS, n, K.LAB_T0, "b6c_lab_sfcw", None, None, ec.ADCSpec(adc.ADCConfig(12, 0.25)), (), masked_policy="refuse")
        out.append(ec.run(sc, with_truth=False))
    return tuple(out)


def test_e5_scene_real_channel_is_the_i_channel_and_the_real_route_matches_the_iq_route_of_the_same_scene():
    """E5 mixer (difference channel), 12-bit ADC: the real record is bit for bit the I channel of the I/Q record (so Re z of the SAME scene), and the real route agrees with the I/Q route to the DERIVED
    budget: mirror bound (reported) + quantization (the real bin sees only the I codes: |e| <= Delta / 2 against |bin| >= min|z_bin|, series twice; the I/Q route: PB3 budget)."""
    run_iq, run_re = e5_lab_pair()
    assert np.array_equal(np.asarray(run_re.record.samples), np.asarray(run_iq.record.samples).real) and not run_re.record.is_iq
    plan = K.lab_plan("coherent")
    iq = SM.displacement_from_sfcw(run_iq.record, plan, dc="none", centroid="weights")
    re = SM.displacement_from_sfcw_real(run_re.record, plan, range_band_m=(1.0, 2.0), dc="none")
    x_iq, x_re = np.asarray(iq.displacement_m), np.asarray(re.displacement_m)
    assert re.bin_index == iq.bin_index and np.array_equal(np.asarray(re.t_s), np.asarray(iq.t_s))
    delta = run_re.record.delta_v["i"] if "i" in run_re.record.delta_v else float(next(iter(run_re.record.delta_v.values())))
    q_re = 2.0 * (re.wavelength_m / (4.0 * math.pi)) * math.asin(min(1.0, 0.5 * delta / float(np.min(np.abs(re.z_bin_v)))))
    q_iq = K.quant_phase_bound_m(delta, float(np.min(np.abs(iq.z_bin_v))), iq.wavelength_m)
    assert float(np.max(np.abs(x_re - x_iq))) <= re.mirror_displacement_bound_m + q_re + q_iq
    truth = K.truth_at(np.asarray(re.t_s), R0, X_R, K.FM, PHI)
    assert float(np.corrcoef(x_re, truth)[0, 1]) > 0.9999
    o = SM.analyze_sfcw_oscillation(re, f_bracket_hz=(0.1, 0.4), t_ref_s=0.0)
    o_i = SM.analyze_sfcw_oscillation(iq, f_bracket_hz=(0.1, 0.4), t_ref_s=0.0)
    assert abs(o.fit.f_hz - K.FM) < 1.0e-5 and abs(o.fit.amplitude_m - o_i.fit.amplitude_m) <= re.mirror_amplitude_bias_bound_rel * X_R + 2.0 * q_re / 2.0 + q_iq     # fundamental differences <= the bounds above
    assert float(abs(K.wrap(o.fit.phase_rad - PHI))) < 0.01                          # positive displacement for a receding step <=> phase phi_m (no pi offset); EMPIRICAL 10 mrad


def test_estimate_is_bit_identical_when_ground_truth_or_adc_reference_is_altered_or_absent():
    """CRITICAL ESTIMATOR RULE: the real route reads only samples + instants + flags. The pre-quantization reference x_ref_v altered / removed, the record rebuilt from the bare array, and the run
    repeated WITH the ground-truth object give a bit-identical estimate; a ground-truth / simulation object and an I/Q record are REFUSED by the parameter name."""
    run_iq, run_re = e5_lab_pair(10000)
    rec = run_re.record
    plan = K.lab_plan("coherent")
    kw = dict(range_band_m=(1.0, 2.0), dc="none")
    ref = SM.displacement_from_sfcw_real(rec, plan, **kw)
    alt = dataclasses.replace(rec, x_ref_v=MappingProxyType({k: v + 1.0 for k, v in rec.x_ref_v.items()}))
    gone = dataclasses.replace(rec, x_ref_v=MappingProxyType({}))
    bare = R.from_arrays(np.asarray(rec.samples), rec.fs, rec.t_s[0])
    for r in (alt, gone, bare):
        out = SM.displacement_from_sfcw_real(r, plan, **kw)
        assert np.array_equal(np.asarray(out.displacement_m), np.asarray(ref.displacement_m)) and np.array_equal(np.asarray(out.z_bin_v), np.asarray(ref.z_bin_v))
    t1 = K.osc_spec(R0, X_R, K.FM, PHI)
    w = wf.SteppedFrequencyWaveform(K.LAB_F0, K.LAB_DF, K.LAB_N, K.LAB_T)
    sc = ec.Scenario(K.sfcw_scene([t1], w, "coherent", iq=None), K.LAB_FS, 10000, K.LAB_T0, "b6c_truth", None, None, ec.ADCSpec(adc.ADCConfig(12, 0.25)), (), masked_policy="refuse")
    with_truth = ec.run(sc, with_truth=True)
    assert with_truth.truth is not None
    out = SM.displacement_from_sfcw_real(with_truth.record, plan, **kw)
    assert np.array_equal(np.asarray(out.displacement_m), np.asarray(ref.displacement_m))
    for bad in (with_truth.truth, with_truth.mixer, t1.trajectory, sc):
        with pytest.raises(SM.SfcwMotionRefusal) as e:
            SM.displacement_from_sfcw_real(bad, plan, **kw)
        assert e.value.parameter == "record"
    with pytest.raises(SM.SfcwMotionRefusal) as e:
        SM.displacement_from_sfcw_real(run_iq.record, plan, **kw)
    assert e.value.parameter == "record" and "displacement_from_sfcw" in str(e.value)


# ======================================================================================================================= refusals
def test_declared_band_refusals_are_named_and_the_iq_route_still_refuses_a_real_record():
    z, fs, t0 = exact_pair("lab")
    rec = R.from_arrays(z.real.copy(), fs, t0)
    plan = PLAN_LAB
    u = plan.unambiguous_range_m
    cell = plan.resolution_cell_m
    cases = [
        (dict(range_band_m=None), "range_band_m"), (dict(range_band_m=(1.5,)), "range_band_m"), (dict(range_band_m=(1.8, 1.2)), "range_band_m"), (dict(range_band_m=(0.0, 1.0)), "range_band_m"),
        (dict(range_band_m=(float("nan"), 1.0)), "range_band_m"), (dict(range_band_m=(1.0, 7.0)), "range_band_m"),                         # beyond plan.max_range_m = 6 m
        (dict(range_band_m=(0.2, 1.0)), "range_band_m"),                                                                                    # 2 R_lo = 0.4 m < edge cells (2 x 0.297 m = 0.594 m): the image at DC
        (dict(range_band_m=(1.2, 1.8), max_mirror_ratio=1e-6), "range_band_m"),                                                           # policy limit below the worst case
        (dict(range_band_m=(1.2, 1.8), max_mirror_ratio=0.9), "max_mirror_ratio"), (dict(range_band_m=(1.2, 1.8), max_mirror_ratio=-1.0), "max_mirror_ratio"),
        (dict(range_band_m=(1.2, 1.8), range_m=3.0), "range_m"), (dict(range_band_m=(1.2, 1.8), bin_index=40), "bin_index"),
        (dict(range_band_m=(1.2, 1.8), centroid="hann"), "centroid"), (dict(range_band_m=(1.2, 1.8), window="nope"), "window"), (dict(range_band_m=(1.2, 1.8), n_fft=10), "n_fft"),
        (dict(range_band_m=(1.2, 1.8), idle_s=-1.0), "idle_s"),
    ]
    for kw, par in cases:
        with pytest.raises(SM.SfcwMotionRefusal) as e:
            SM.displacement_from_sfcw_real(rec, plan, **{"dc": "none", **kw})
        assert e.value.parameter == par, (kw, e.value)
    # the premise: the plan must declare every target in the lower half
    plan_wide = dataclasses.replace(plan, max_range_m=0.6 * u)
    with pytest.raises(SM.SfcwMotionRefusal) as e:
        SM.displacement_from_sfcw_real(rec, plan_wide, range_band_m=(1.2, 1.8), dc="none")
    assert e.value.parameter == "plan" and "c/(4 df)" in str(e.value)
    with pytest.raises(SM.SfcwMotionRefusal) as e:
        SM.displacement_from_sfcw_real(rec, "plan", range_band_m=(1.2, 1.8), dc="none")
    assert e.value.parameter == "plan"
    # the band reaching c/(4 df) (the line and its image coincide)
    plan_hi = dataclasses.replace(plan, max_range_m=0.49 * u)
    with pytest.raises(SM.SfcwMotionRefusal) as e:
        SM.displacement_from_sfcw_real(rec, plan_hi, range_band_m=(0.4 * u, 0.5 * u), dc="none")
    assert e.value.parameter == "range_band_m" and cell > 0
    # a data-driven refusal: the default dc='fit' of the shared chain is REFUSED for the small arc of the lab case, by the SAME named parameter as the I/Q route
    with pytest.raises(SM.SfcwMotionRefusal) as e:
        SM.displacement_from_sfcw_real(rec, plan, range_band_m=(1.2, 1.8), range_m=R0)
    assert e.value.parameter == "dc"
    # the accepted I/Q-route refusal of a real record is UNCHANGED (parameter 'record', the PB3 wording)
    with pytest.raises(SM.SfcwMotionRefusal) as e:
        SM.displacement_from_sfcw(rec, plan, dc="none")
    assert e.value.parameter == "record" and "REFUSED" in str(e.value) and "sign" in str(e.value)
    assert set(SM.__all__) == {"SfcwMotionRefusal", "SfcwDisplacementResult", "SfcwOscillation", "displacement_from_sfcw", "analyze_sfcw_oscillation", "effective_wavelength_sfcw",
                               "weight_centroid_step", "bin_phase_law_rad"}                                                                # the pinned PB3 API is untouched; the real route is a module attribute


def test_premise_violation_cannot_be_detected_from_a_real_record_and_costs_percent_level_amplitude():
    """The scaled heterogeneous reference scene has a static line at 0.675 m > c/(4 df) = 0.5 m, so its CONJUGATE image falls at 0.325 m, next to the oscillating target (0.3 m). With a plan that
    DECLARES the premise (max_range_m 0.45 m < 0.5 m) the route runs and nothing in the record shows the violation; the fitted amplitude differs from the I/Q route's (same scene, same 'weights'
    centroid, an I/Q record has no mirror) by MORE than the route's own mirror bound allows (EMPIRICAL demonstration of the stated limit; observed -1.5 %). The single-target scaled scene, where the
    premise holds, agrees to the bound."""
    plan0 = xr.by_name("ref_sfcw_iq_single_scaled_noif").scenario.dsp[0].params["plan"]
    plan = dataclasses.replace(plan0, max_range_m=0.45)
    out = {}
    for tag in ("single", "multi"):
        ri, rr = xr.by_name(f"ref_sfcw_iq_{tag}_scaled_noif"), xr.by_name(f"ref_sfcw_real_{tag}_scaled_noif")
        p = dict(ri.scenario.dsp[0].params)
        di = SM.displacement_from_sfcw(ri.run(with_truth=False).record, plan, dc="none", centroid="weights", window="hann", n_fft=p["n_fft"], range_m=p["range_m"])
        dr = SM.displacement_from_sfcw_real(rr.run(with_truth=False).record, plan, range_band_m=(0.15, 0.35), dc="none", window="hann", n_fft=p["n_fft"], range_m=p["range_m"], max_mirror_ratio=0.05)
        ai = SM.analyze_sfcw_oscillation(di, f_bracket_hz=p["f_bracket_hz"], t_ref_s=0.0).fit.amplitude_m
        ar = SM.analyze_sfcw_oscillation(dr, f_bracket_hz=p["f_bracket_hz"], t_ref_s=0.0).fit.amplitude_m
        out[tag] = (ar / ai - 1.0, dr.mirror_amplitude_bias_bound_rel)
    assert abs(out["single"][0]) <= out["single"][1]                                  # premise holds: inside the DERIVED first-order bound
    assert abs(out["multi"][0]) > out["multi"][1]                                  # premise violated: outside it, silently


def test_noise_mapping_of_a_real_channel_to_the_bin_variance_total_and_quadrature_parts():
    """MC (numpy): white Gaussian REAL noise of variance v per sample (n_d = 1) on the step vector: E|e_bin|^2 = v sum(w^2) / sum(w)^2 (the mapping of the route, exact) and the quadrature part (the one
    that carries the phase) is (v / 2)(sum(w^2) - sum(w^2 cos(2 alpha_k + c))) / sum(w)^2 with alpha_k the step phase: half of the total ON AVERAGE, differing by the kernel of w^2 at twice the
    bin position (asym below, derived). Statistical tolerance DERIVED: the sample variance of 20000 draws has relative std sqrt(2 / n) = 1 % for a real Gaussian component, 4 sigma = 4 %."""
    rng = np.random.default_rng(20261128)
    plan = PLAN_LAB
    w = sw.get_window("hann", plan.n_steps, fftbins=True)
    k = np.arange(plan.n_steps)
    fk = plan.f0_hz + k * plan.df_hz
    v = 1.0
    nrep = 20000
    sw_ = np.sum(w)
    m = 5
    e = np.exp(2j * math.pi * k * m / plan.n_steps)
    noise = rng.normal(0.0, math.sqrt(v), size=(nrep, plan.n_steps))
    bins = (noise * (w * e)).sum(axis=1) / sw_
    tot = float(np.mean(np.abs(bins) ** 2))
    tot_pred = v * np.sum(w ** 2) / sw_ ** 2
    assert tot == pytest.approx(tot_pred, rel=0.04)
    from fmcwsim import dsp_slowtime as _st
    assert _st.range_bin_noise_variance(v, w, plan.n_steps) == pytest.approx(tot_pred, rel=1e-12)       # the function the route calls, with the real-channel variance in place of the total I + Q
    r = 1.5
    d = 0.5 * np.sum(w * np.exp(-4j * math.pi * fk * r / C0 + 1j * THETA) * e)
    u = d / abs(d)
    quad = float(np.mean((bins * np.conj(u)).imag ** 2))
    beta_k = 2.0 * math.pi * k * m / plan.n_steps                                  # the DFT phasor of the bin (the noise is real: only it enters the projection)
    arg_d = float(np.angle(d))
    quad_pred = 0.5 * v * (np.sum(w ** 2) - np.sum(w ** 2 * np.cos(2.0 * beta_k - 2.0 * arg_d))) / sw_ ** 2
    assert quad == pytest.approx(quad_pred, rel=0.04)
    asym = abs(np.sum(w ** 2 * np.exp(2j * beta_k))) / np.sum(w ** 2)               # |kernel of w^2 at twice the bin|: the departure of the quadrature share from one half (DERIVED)
    assert abs(quad_pred / (0.5 * tot_pred) - 1.0) <= asym + 1e-12 and asym < 0.05




# ====================================================================================== indicators, selection inside the band, guard texts
def independent_ratio_max(plan, res, lo, hi):
    """rho_band_max re-derived with the scipy-Hann kernel: max over the target positions within half a cell of the selected bin (and inside the band) of |K(x + m)| / |K(x - m)|."""
    kf, _, _ = kernel(plan, res.n_fft)
    spacing = plan.c_mps / (2.0 * res.n_fft * plan.df_hz)
    r_bin = res.bin_index * spacing
    rr = np.linspace(max(lo, r_bin - 0.5 * plan.resolution_cell_m), min(hi, r_bin + 0.5 * plan.resolution_cell_m), 201)
    x = 2.0 * res.n_fft * plan.df_hz * rr / C0
    return float(max(abs(kf(xx + res.bin_index) / kf(xx - res.bin_index)) for xx in x))


@pytest.mark.parametrize("which,band", [("lab", (1.2, 1.8)), ("near", (0.35, 0.65))])
def test_reported_bounds_are_the_derived_formulas_of_an_independent_kernel_ratio(which, band):
    plan = PLAN_LAB if which == "lab" else PLAN_NEAR
    _, re = routes(which, band=band)
    rho = independent_ratio_max(plan, re, *band)
    assert re.mirror_ratio_band_max == pytest.approx(rho, rel=1e-9)
    assert re.mirror_phase_bound_rad == pytest.approx(math.asin(rho), rel=1e-12)
    assert re.mirror_displacement_bound_m == pytest.approx(2.0 * re.wavelength_m / (4.0 * math.pi) * math.asin(rho), rel=1e-12)
    assert re.mirror_amplitude_bias_bound_rel == pytest.approx(2.0 * rho, rel=1e-12) and re.max_mirror_ratio == 0.2
    assert re.mirror_s_min_distance_cells == pytest.approx(min(2.0 * band[0], plan.unambiguous_range_m - 2.0 * band[1]) / plan.resolution_cell_m, rel=1e-12)
    assert re.band_m == band and "DECLARED" in re.band_basis and re.mirror_ratio_at_estimate <= rho
    txt = " ".join(re.conditions)
    for key in ("mirror image", "DECLARATION of the band", "REAL record (PB6c route)"):
        assert key in txt, key


def test_the_bin_is_chosen_inside_the_declared_band_even_if_a_stronger_line_lies_outside():
    """A STATIC line three times stronger at 4.45 m (15 cells from the oscillating target, inside plan.max_range_m = 6 m): the real route with band (1.2, 1.8) selects the oscillating target's bin
    (1.48 m), the band (4.0, 5.0) selects the static line, and the oscillation is recovered despite the line (Hann leakage at 15 cells; correlation with the exact truth > 0.999, amplitude within
    1 %, EMPIRICAL: observed 0.1 %)."""
    plan = PLAN_LAB
    fn = osc_fn()
    z1, fs, t0 = exact_z(plan, 500, fn)
    n = z1.size
    k = np.arange(n) % plan.n_steps
    z_static = 3.0 * np.exp(-4j * math.pi * (plan.f0_hz + k * plan.df_hz) * 4.45 / C0 + 0.3j)
    rec = R.from_arrays((z1 + z_static).real.copy(), fs, t0)
    re = SM.displacement_from_sfcw_real(rec, plan, range_band_m=(1.2, 1.8), dc="none")
    assert abs(re.bin_range_m - 1.5) <= 0.5 * plan.resolution_cell_m and "strongest bin" in re.bin_selection
    truth = K.truth_at(np.asarray(re.t_s), R0, X_R, K.FM, PHI)
    assert float(np.corrcoef(np.asarray(re.displacement_m), truth)[0, 1]) > 0.999
    o = SM.analyze_sfcw_oscillation(re, f_bracket_hz=(0.1, 0.4), t_ref_s=0.0)
    assert abs(o.fit.amplitude_m / X_R - 1.0) < 0.01
    st = SM.displacement_from_sfcw_real(rec, plan, range_band_m=(4.0, 5.0), dc="none")
    assert abs(st.bin_range_m - 4.45) <= plan.resolution_cell_m and float(np.max(np.abs(np.asarray(st.displacement_m)))) < 0.5 * X_R      # the static line barely moves


def test_guard_texts_and_the_policy_limit_are_tight():
    """Each refusal says WHY (the parameter name alone is not enough to tell the guards apart) and the policy limit sits exactly at the derived worst-case ratio: 3e-4 < rho_band_max = 4.4e-4 is
    refused, 5e-4 runs."""
    z, fs, t0 = exact_pair("lab")
    rec = R.from_arrays(z.real.copy(), fs, t0)
    plan = PLAN_LAB
    u = plan.unambiguous_range_m

    def refusal(p, **kw):
        with pytest.raises(SM.SfcwMotionRefusal) as e:
            SM.displacement_from_sfcw_real(rec, p, **{"dc": "none", **kw})
        return e.value

    assert "plan.max_range_m" in str(refusal(plan, range_band_m=(1.0, 7.0)))
    assert "main-lobe edge" in str(refusal(plan, range_band_m=(0.2, 1.0)))
    plan_hi = dataclasses.replace(plan, max_range_m=0.49 * u)
    assert "main-lobe edge" in str(refusal(plan_hi, range_band_m=(0.40 * u, 0.49 * u)))
    assert "c/(4 df)" in str(refusal(dataclasses.replace(plan, max_range_m=0.6 * u), range_band_m=(1.2, 1.8)))
    assert "max_mirror_ratio" in str(refusal(plan, range_band_m=(1.2, 1.8), max_mirror_ratio=3.0e-4))
    ok = SM.displacement_from_sfcw_real(rec, plan, range_band_m=(1.2, 1.8), dc="none", range_m=R0, max_mirror_ratio=5.0e-4)
    assert ok.max_mirror_ratio == 5.0e-4 and 3.0e-4 < ok.mirror_ratio_band_max < 5.0e-4


def test_declared_taper_uses_the_declared_amplitudes_for_the_intra_sweep_time_correction_too():
    """dt = df T_step sigma_g^2 / f_w with g = w a (the declared a_k) and f_w = f0 + k_g df: independent numpy value; the 'weights' mode uses g = w."""
    plan = PLAN_LAB
    a = plan.f0_hz / (plan.f0_hz + np.arange(plan.n_steps) * plan.df_hz)
    w = sw.get_window("hann", plan.n_steps, fftbins=True)
    k = np.arange(plan.n_steps)
    _, re_d = routes("lab", a_taper=True, centroid="declared_taper", step_amplitudes=a)
    _, re_w = routes("lab", a_taper=True)
    for res, g in ((re_d, w * a), (re_w, w)):
        kg = np.sum(k * g) / np.sum(g)
        s2 = np.sum(g * (k - kg) ** 2) / np.sum(g)
        assert res.time_correction_s == pytest.approx(plan.df_hz * K.LAB_T * s2 / (plan.f0_hz + kg * plan.df_hz), rel=1e-12)
        assert res.sigma_g2_steps2 == pytest.approx(s2, rel=1e-12) and res.wavelength_m == pytest.approx(C0 / (plan.f0_hz + kg * plan.df_hz), rel=1e-12)
