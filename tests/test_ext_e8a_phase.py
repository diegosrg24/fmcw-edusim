"""Extension E8a: fmcwsim/dsp_phase.py - phase processing of a complex (I/Q) digitalized record. SYNTHETIC (EXAMPLE values).

Oracles, none sharing code with the module under test:
  O1 closed forms and exact phases: wrapped arctangent from math.atan2, the exact quadratic / sinusoidal phase whose 2 pi crossings are
     counted by an integer floor((phi + pi) / 2 pi) (no unwrapping code involved), numpy.unwrap;
  O2 the exact Rician-phase pdf integrated by scipy.integrate.quad (variance of the phase of A + w) and Monte Carlo draws;
  O3 the derived circle-fit statistics: for N equally spaced points of a full circle with radial noise sigma the LS centre variance is
     2 sigma^2 / N per component (J^T J = diag(N/2, N/2, N)); the radial residual gives sigma_hat;
  O4 closed forms of the detrending residual (a quadratic after a linear LS on a symmetric uniform grid: c2 (T/2)^2 (u^2 - mean u^2)) and
     numpy.polyfit in the scaled variable;
  O5 dsp_radar signed relations (phase of a receding target decreases at -4 pi v / lambda).
Tolerances are DERIVED (justification beside each) or labelled EMPIRICAL / NUMERICAL.
"""
import dataclasses
import inspect
import math

import numpy as np
import pytest
from scipy import integrate, special

from fmcwsim import dsp_phase as P
from fmcwsim import dsp_record as R
from fmcwsim import dsp_slowtime as ST

EPS = float(np.finfo(float).eps)
TWO_PI = 2.0 * math.pi
FS = 1000.0


def rec_of(z, fs=FS, t0=0.0):
    return R.from_arrays(np.asarray(z, dtype=complex), fs, t0)


def unwrap_tol(n, phi_max):
    """DERIVED: exp(1j phi) is correct to ~1 ulp; arctan2 adds ~1 ulp; each wrapped step has error <= 4 eps pi and the N steps accumulate
    linearly; the float argument phi itself carries eps |phi|."""
    return 8.0 * n * EPS * math.pi + 8.0 * EPS * phi_max


# ============================================================================================================ arctan phase
def test_arctan_phase_equals_math_atan2_and_maps_minus_pi_to_plus_pi():
    rng = np.random.default_rng(11)
    z = rng.normal(size=500) + 1j * rng.normal(size=500)
    res = P.arctan_phase(rec_of(z))
    oracle = np.array([math.atan2(c.imag, c.real) for c in z])
    assert np.max(np.abs(res.phase_rad - oracle)) <= 4.0 * EPS * math.pi
    assert np.all(res.phase_rad > -math.pi) and np.all(res.phase_rad <= math.pi)
    assert np.allclose(res.magnitude, [math.hypot(c.real, c.imag) for c in z], rtol=4 * EPS, atol=0)
    # Q = -0.0 with I < 0: math.atan2 gives -pi, the convention of the module is (-pi, pi]
    zz = np.array([complex(-1.0, -0.0), 1j, -1j, 1.0 + 0j, complex(-1.0, 0.0)])
    assert math.atan2(-0.0, -1.0) == -math.pi
    r = P.arctan_phase(rec_of(zz))
    assert list(r.phase_rad) == [math.pi, math.pi / 2, -math.pi / 2, 0.0, math.pi]
    # a negative-real axis is the only place the wrap matters: exact values
    assert r.n == 5 and r.label == "SYNTHETIC"


def test_arctan_phase_flags_low_magnitude_samples_and_carries_the_status():
    z = np.exp(1j * np.linspace(0, 3, 100))
    z[10] *= 0.01
    z[40] *= 0.05
    r = P.arctan_phase(rec_of(z))
    assert r.n_low_magnitude == 2 and r.low_magnitude[10] and r.low_magnitude[40] and not r.low_magnitude[11]
    assert r.magnitude_median == pytest.approx(1.0, abs=1e-12)
    assert not r.input_certified and any("not certified" in w or "input_certified" in w for w in r.warnings)
    assert r.input_status.source == "arrays" and r.dt_s == 1.0 / FS and r.t_s[3] == 3.0 / FS


def test_slow_time_series_is_accepted_with_t_equal_m_t_rep():
    vals = np.exp(1j * 0.3 * np.arange(20))
    s = ST.slow_time_series_from_array(vals, 0.0125)
    r = P.arctan_phase(s)
    assert r.dt_s == 0.0125 and r.source_kind == "SlowTimeSeries" and np.allclose(r.t_s, 0.0125 * np.arange(20), rtol=0, atol=1e-18)
    assert np.max(np.abs(r.phase_rad - np.angle(np.exp(1j * 0.3 * np.arange(20))))) <= 4.0 * EPS * math.pi


def test_real_record_zero_sample_and_wrong_types_are_refused():
    real = R.from_arrays(np.cos(np.linspace(0, 20, 200)), FS)
    for fn in (P.arctan_phase, P.unwrap_phase, P.estimate_dc_offset, P.compensate_dc_offset):
        with pytest.raises(P.PhaseRefusal) as ei:
            fn(real)
        assert ei.value.parameter == "record" and "no unique phase" in str(ei.value)
    with pytest.raises(P.PhaseRefusal) as ei:
        P.remove_polynomial_drift(real, order=1)
    assert ei.value.parameter == "record"
    z = np.exp(1j * np.arange(10) * 0.2)
    z[4] = 0.0
    with pytest.raises(P.PhaseRefusal) as ei:
        P.arctan_phase(rec_of(z))
    assert ei.value.parameter == "record" and "zero" in str(ei.value)
    for bad in (np.exp(1j * np.arange(10)), [1, 2, 3], None):
        with pytest.raises(P.PhaseRefusal) as ei:
            P.arctan_phase(bad)
        assert ei.value.parameter == "record"


# ================================================================================================================== unwrap
def _expected_cycles(phi):
    """O1: the integer number of 2 pi turns that separate the exact phase from its wrapped value (no unwrapping algorithm involved)."""
    return np.floor((phi + math.pi) / TWO_PI).astype(np.int64)


@pytest.mark.parametrize("sign", [+1.0, -1.0])
def test_unwrap_of_a_known_quadratic_phase_counts_and_locates_every_correction(sign):
    n = 3000
    k = np.arange(n, dtype=float)
    a = 4.0e-4                                         # max step a (2 n) = 2.4 rad < pi
    phi = sign * a * k ** 2
    res = P.unwrap_phase(rec_of(np.exp(1j * phi)))
    tol = unwrap_tol(n, float(np.max(np.abs(phi))))
    assert np.max(np.abs(res.phase_unwrapped - phi)) <= tol
    # numpy.unwrap as a second oracle. EMPIRICAL margin 4 x tol: np.unwrap accumulates the rounding of (ddmod - dd) in a cumsum and is itself
    # off by 4.5e-11 at 3600 rad (measured against the exact phase, where this module is within 4e-15)
    assert np.max(np.abs(res.phase_unwrapped - np.unwrap(np.angle(np.exp(1j * phi))))) <= 4.0 * tol
    cyc = _expected_cycles(phi)
    idx = np.flatnonzero(np.diff(cyc) != 0)
    assert res.n_corrections == idx.size and idx.size >= 100          # the case is not trivial
    assert np.array_equal(res.correction_after_index, idx)
    assert np.all(res.correction_cycles == (1 if sign > 0 else -1))      # +2 pi added when the phase increases through (2m+1) pi
    assert np.array_equal(res.cycle_offset, cyc) and res.cycle_offset[0] == 0
    # exact bookkeeping identity phi = psi + 2 pi cycle_offset
    assert np.max(np.abs(res.phase_unwrapped - (res.phase_wrapped + TWO_PI * res.cycle_offset))) <= 8.0 * n * EPS * math.pi
    assert res.status == "UNWRAPPED" and res.flagged_steps.size == 0
    assert res.max_abs_step_rad == pytest.approx(float(np.max(np.abs(np.diff(phi)))), abs=16 * EPS * float(np.max(np.abs(phi))))
    assert res.step_margin_rad == pytest.approx(math.pi - res.max_abs_step_rad, abs=1e-15)
    with pytest.raises(ValueError):
        res.phase_unwrapped[0] = 1.0                                   # read-only arrays
    with pytest.raises(dataclasses.FrozenInstanceError):
        res.n = 3


@pytest.mark.parametrize("beta", [2.0, 10.0, 25.0])
def test_unwrap_of_a_sinusoidal_phase_modulation_beta_above_pi_needs_only_the_step_condition(beta):
    """beta sin(2 pi f_m t), f_m = 0.2 Hz (period 5 s, the laboratory case), 5 periods, f_s = 50 Hz: max step = beta 2 pi f_m / f_s =
    0.0251 beta rad < pi for every beta here (beta = 25: 0.63 rad); beta > pi is therefore unwrapped exactly although the phase swings
    through several turns."""
    fs, fm, t_obs = 50.0, 0.2, 25.0
    t = np.arange(int(fs * t_obs)) / fs
    phi = beta * np.sin(TWO_PI * fm * t)
    res = P.unwrap_phase(rec_of(np.exp(1j * phi), fs))
    assert np.max(np.abs(res.phase_unwrapped - phi)) <= unwrap_tol(t.size, beta)
    cyc = _expected_cycles(phi)
    assert res.n_corrections == int(np.count_nonzero(np.diff(cyc) != 0))
    assert np.array_equal(res.correction_after_index, np.flatnonzero(np.diff(cyc) != 0))
    assert np.array_equal(res.cycle_offset, cyc)
    # the signs alternate with the direction of the crossings: +1 while rising through (2m+1) pi, -1 while falling
    assert np.array_equal(res.correction_cycles, np.sign(np.diff(cyc))[np.diff(cyc) != 0])
    if beta < math.pi:
        assert res.n_corrections == 0
    else:
        assert res.n_corrections >= 2
    assert res.max_abs_step_rad < 0.0251 * beta + 1e-3 and res.step_margin_rad > math.pi - 0.7


def test_the_step_condition_is_a_hypothesis_not_a_result_an_undersampled_phase_is_unwrapped_wrongly_with_a_comfortable_margin():
    """A true step of 1.2 pi is observed as -0.8 pi: the unwrap is WRONG (it returns the opposite slope) and the observed margin is 0.2 pi,
    far from alarming. The data cannot prove the condition; the DECLARED speed bound does catch it (dsp_phase refuses it)."""
    n = 200
    phi = 1.2 * math.pi * np.arange(n)
    res = P.unwrap_phase(rec_of(np.exp(1j * phi)))
    assert res.max_abs_step_rad == pytest.approx(0.8 * math.pi, abs=1e-6) and res.step_margin_rad == pytest.approx(0.2 * math.pi, abs=1e-6)
    assert res.status == "UNWRAPPED"                       # nothing flagged: the failure is invisible in the data
    assert (res.phase_unwrapped[-1] - res.phase_unwrapped[0]) / (n - 1) < 0                     # true slope is +1.2 pi
    lam, fs = 0.14, 50.0
    v_true = 1.2 * math.pi * lam / (4 * math.pi) * fs                                              # = 0.3 lambda f_s
    vlim = lam * fs / 4.0
    assert v_true > vlim and P.max_unwrap_speed_mps(lam, 1 / fs) == pytest.approx(vlim, rel=1e-12)
    with pytest.raises(P.PhaseRefusal) as ei:
        P.unwrap_phase(rec_of(np.exp(1j * phi), fs), wavelength_m=lam, declared_max_speed_mps=v_true)
    assert ei.value.parameter == "declared_max_speed_mps"
    with pytest.raises(P.PhaseRefusal) as ei:
        P.unwrap_phase(rec_of(np.exp(1j * phi), fs), wavelength_m=lam, declared_max_speed_mps=vlim)         # equality: not strictly below
    assert ei.value.parameter == "declared_max_speed_mps"
    ok = P.unwrap_phase(rec_of(np.exp(1j * 0.5 * np.arange(50)), fs), wavelength_m=lam, declared_max_speed_mps=0.99 * vlim)
    assert ok.declared_speed_status == "SATISFIED" and ok.speed_limit_mps == pytest.approx(vlim, rel=1e-12)
    with pytest.raises(P.PhaseRefusal) as ei:
        P.unwrap_phase(rec_of(np.exp(1j * 0.5 * np.arange(50)), fs), declared_max_speed_mps=0.1)
    assert ei.value.parameter == "wavelength_m"
    assert "valid iff every TRUE phase step" in ok.conditions


def test_steps_near_pi_are_refused_or_flagged_with_the_margin_reported():
    n = 40
    step = 0.98 * math.pi
    phi = step * np.arange(n)
    z = np.exp(1j * phi)
    with pytest.raises(P.PhaseRefusal) as ei:
        P.unwrap_phase(rec_of(z))
    assert ei.value.parameter == "step_margin"
    res = P.unwrap_phase(rec_of(z), on_ambiguous="flag")
    assert res.status == "UNWRAPPED_WITH_AMBIGUOUS_STEPS" and np.array_equal(res.flagged_steps, np.arange(n - 1))
    assert res.max_abs_step_rad == pytest.approx(step, abs=1e-12) and res.step_margin_rad == pytest.approx(0.02 * math.pi, abs=1e-12)
    assert res.threshold_rad == pytest.approx(0.9 * math.pi, rel=1e-15)
    assert any("ambiguous" in w for w in res.warnings)
    # declared noise: the limit becomes pi - 4 sigma_step with sigma_step = sqrt(1/SNR) (MODEL): 0.98 pi is then inside it
    nv = 2.0e-4                                                               # SNR = 1 / 2e-4 = 5000 -> sigma_step = 0.0141
    sstep = math.sqrt(1.0 / (1.0 / nv))
    res2 = P.unwrap_phase(rec_of(z), noise_variance_v2=nv)
    assert res2.threshold_rad == pytest.approx(math.pi - 4.0 * sstep, rel=1e-12) and res2.flagged_steps.size == 0
    assert res2.margin_sigmas == pytest.approx((math.pi - step) / sstep, rel=1e-9)
    assert res2.noise.status == "EVALUATED"
    # a noise declaration that makes the model NOT_EVALUATED falls back to the policy threshold and says so
    res3 = P.unwrap_phase(rec_of(z * 0.1), noise_variance_v2=0.05, on_ambiguous="flag")
    assert res3.noise.status == "NOT_EVALUATED" and res3.threshold_rad == pytest.approx(0.9 * math.pi, rel=1e-15)
    assert any("NOT_EVALUATED" in w for w in res3.warnings)


def test_unwrap_parameter_refusals_and_minimum_length():
    z = np.exp(1j * 0.1 * np.arange(20))
    for kw, p in (({"on_ambiguous": "ignore"}, "on_ambiguous"), ({"min_margin_fraction": 0.0}, "min_margin_fraction"),
                  ({"min_margin_fraction": 1.0}, "min_margin_fraction"), ({"wavelength_m": -1.0}, "wavelength_m"),
                  ({"noise_variance_v2": -1.0}, "noise_variance_v2")):
        with pytest.raises(P.PhaseRefusal) as ei:
            P.unwrap_phase(rec_of(z), **kw)
        assert ei.value.parameter == p
    with pytest.raises(P.PhaseRefusal) as ei:
        P.unwrap_phase(rec_of(z[:2]))
    assert ei.value.parameter == "record"


def test_signed_phase_of_a_receding_target_decreases_at_minus_4_pi_v_over_lambda():
    """O5: the echo phase is -4 pi R / lambda: a constant v > 0 (receding) gives an unwrapped slope -4 pi v / lambda (negative)."""
    lam, fs, v = 0.14, 200.0, 0.3                      # |v| < lambda fs / 4 = 7 m/s
    t = np.arange(400) / fs
    phase = -2.0 * TWO_PI * (v * t) / lam
    res = P.unwrap_phase(rec_of(np.exp(1j * phase), fs), wavelength_m=lam, declared_max_speed_mps=v)
    d = P.detrend_phase(res, order=1)
    assert d.mean_rate_rad_per_s == pytest.approx(-4.0 * math.pi * v / lam, rel=1e-9) and d.mean_rate_rad_per_s < 0
    assert d.rms_residual_rad <= 1e-9
    approaching = P.unwrap_phase(rec_of(np.exp(-1j * phase), fs))
    assert P.detrend_phase(approaching, order=1).mean_rate_rad_per_s > 0


# ================================================================================================================ DC offset
def _arc(span, n, amp, dc, phi0=0.3, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    phi = phi0 + np.linspace(0.0, span, n, endpoint=span < TWO_PI - 1e-12)
    z = amp * np.exp(1j * phi) + dc
    if noise:
        z = z + noise * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    return z, phi


@pytest.mark.parametrize("method", ["circle_algebraic", "circle_geometric"])
@pytest.mark.parametrize("span", [TWO_PI, math.pi, math.pi / 2, 0.6])
def test_circle_fit_recovers_a_known_offset_noise_free_on_any_arc(method, span):
    """DERIVED tolerance: the SVD least squares has a centre error ~ eps (A + |D|) / sagitta_rel with sagitta_rel = 1 - cos(span / 2) (the arc
    carries the centre information in its curvature); safety factor 2e3."""
    dc, amp = 0.7 - 0.3j, 1.3
    z, _ = _arc(span, 200, amp, dc)
    est = P.estimate_dc_offset(rec_of(z), method=method, min_arc_rad=0.1)
    sag = 1.0 - math.cos(min(span, TWO_PI) / 2.0)
    tol = 2.0e3 * EPS * (amp + abs(dc)) / sag
    assert abs(est.offset - dc) <= tol and abs(est.radius - amp) <= tol
    assert est.arc_coverage_rad == pytest.approx(min(span, TWO_PI), abs=0.05 if span >= TWO_PI else 1e-9)
    assert est.status == "IDENTIFIED" and est.converged and est.method == method
    assert "indistinguishable" in est.interpretation or "cannot tell them apart" in est.interpretation


def test_noisy_full_circle_centre_variance_is_2_sigma_squared_over_n_and_the_model_covariance_agrees():
    """O3: N equally spaced points on a full circle, radial noise sigma: J^T J = diag(N/2, N/2, N) -> var(centre component) = 2 sigma^2 / N.
    The sample std over M trials has relative error 1/sqrt(2 (M-1)) = 4.1 % (M = 300): 5 sigma = 21 % -> tolerance 25 %. The MODEL covariance
    uses sigma_hat from N - 3 degrees of freedom: relative error 1/sqrt(2 (N-3)) = 4.4 % -> 5 sigma = 22 % -> tolerance 25 %."""
    n, sig, amp, dc, m = 256, 0.02, 1.0, 0.4 + 0.25j, 300
    theory = sig * math.sqrt(2.0 / n)
    rng = np.random.default_rng(5)
    errs, sds = [], []
    for _ in range(m):
        phi = TWO_PI * np.arange(n) / n + rng.uniform(0, TWO_PI)
        z = amp * np.exp(1j * phi) + dc + sig * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
        e = P.estimate_dc_offset(rec_of(z))
        errs.append(e.offset - dc)
        sds.append((e.std_offset_re, e.std_offset_im))
    errs = np.array(errs)
    for part in (errs.real, errs.imag):
        assert abs(np.std(part, ddof=1) / theory - 1.0) <= 0.25
        assert abs(np.mean(part)) <= 5.0 * theory / math.sqrt(m)
    assert abs(np.mean(sds) / theory - 1.0) <= 0.25


def test_identifiability_is_reported_and_weak_fits_are_refused_unless_strict_false():
    dc = 0.2 + 0.1j
    # (a) a short arc with noise: curvature is not measurable
    z, _ = _arc(0.3, 200, 1.0, dc, noise=0.01, seed=2)
    with pytest.raises(P.PhaseRefusal) as ei:
        P.estimate_dc_offset(rec_of(z))
    assert ei.value.parameter == "identifiability" and "arc coverage" in str(ei.value)
    weak = P.estimate_dc_offset(rec_of(z), strict=False)
    assert weak.status == "WEAKLY_IDENTIFIED" and weak.reasons and weak.arc_coverage_rad < P.MIN_ARC_RAD
    assert max(weak.std_offset_re, weak.std_offset_im) >= 0.1 * weak.radius          # the MODEL covariance says it is not determined
    # (b) radius below the noise: the trajectory is a noisy point
    z2, _ = _arc(TWO_PI, 200, 0.01, dc, noise=0.01, seed=3)
    with pytest.raises(P.PhaseRefusal) as ei:
        P.estimate_dc_offset(rec_of(z2))
    assert ei.value.parameter == "identifiability" and "radius" in str(ei.value)
    # (c) a point (no AC part): offset and signal are the same number
    with pytest.raises(P.PhaseRefusal) as ei:
        P.estimate_dc_offset(rec_of(np.full(30, 0.3 + 0.2j)))
    assert ei.value.parameter == "record" and "single point" in str(ei.value)
    # (d) collinear points (a real-axis motion): no circle
    with pytest.raises(P.PhaseRefusal) as ei:
        P.estimate_dc_offset(rec_of(np.linspace(-1, 1, 40) + 0j))
    assert ei.value.parameter == "record" and "collinear" in str(ei.value)
    # parameter refusals
    for kw, p in (({"method": "x"}, "method"), ({"strict": 1}, "strict"), ({"min_arc_rad": 0.0}, "min_arc_rad")):
        with pytest.raises(P.PhaseRefusal) as ei:
            P.estimate_dc_offset(rec_of(_arc(TWO_PI, 50, 1, dc)[0]), **kw)
        assert ei.value.parameter == p
    with pytest.raises(P.PhaseRefusal) as ei:
        P.estimate_dc_offset(rec_of(_arc(TWO_PI, 50, 1, dc)[0][:4]))
    assert ei.value.parameter == "record"


def test_an_offset_and_a_static_target_are_the_same_constant_the_fit_returns_their_sum():
    """Two different splits of the static component give the SAME digitalized series, hence the same estimate: the circle centre is the total
    static complex component (hardware offset + static returns)."""
    phi = np.linspace(0, 5, 300)
    sig = 0.8 * np.exp(1j * phi)
    hw, static = 0.30 + 0.10j, 0.25 - 0.40j
    scene_a = sig + hw + static                                   # hardware 0.30+0.10j, static reflector 0.25-0.40j
    scene_b = sig + (0.10 + 0.20j) + (0.45 - 0.50j)               # another split of the SAME total 0.55 - 0.30j
    assert np.max(np.abs(scene_a - scene_b)) <= 8 * EPS * 2.0      # the digitalized series are the same to rounding
    ea, eb = P.estimate_dc_offset(rec_of(scene_a)), P.estimate_dc_offset(rec_of(scene_b))
    assert abs(ea.offset - (hw + static)) <= 1e-9 and abs(eb.offset - ea.offset) <= 1e-9
    assert ea.interpretation.startswith("total STATIC complex component")


def test_the_mean_is_the_centre_only_for_whole_cycles_and_removes_the_signals_own_phasor_on_a_partial_arc():
    dc, amp = 0.5 + 0.4j, 1.0
    z, _ = _arc(TWO_PI, 4000, amp, dc)                         # whole cycle, uniform
    m = P.estimate_dc_offset(rec_of(z), method="mean")
    assert abs(m.offset - dc) <= 1e-12 and any("averages to zero" in r for r in m.reasons)
    span, n = math.pi / 2, 4000
    z2, phi2 = _arc(span, n, amp, dc)
    m2 = P.estimate_dc_offset(rec_of(z2), method="mean")
    # O1: mean of exp(j phi) over a uniform arc of length span is exp(j phi_mid) sinc(span / 2): |.| = sin(span/2)/(span/2) = 0.9003 for pi/2;
    # Riemann error of n points <= amp span / n (derived)
    bias = abs(m2.offset - dc)
    assert bias == pytest.approx(amp * math.sin(span / 2) / (span / 2), abs=2.0 * amp * span / n) and bias > 0.85
    c = P.compensate_dc_offset(rec_of(z2), strict=True, min_arc_rad=0.5)
    ph = np.asarray(np.angle(c.samples))
    assert np.max(np.abs(ph - np.angle(np.exp(1j * phi2)))) <= 1e-9                    # the circle centre preserves the phase
    cm = P.compensate_dc_offset(rec_of(z2), method="mean")
    assert np.max(np.abs(np.angle(cm.samples) - np.angle(np.exp(1j * phi2)))) > 0.3     # the mean destroys it


def test_compensation_with_a_given_offset_is_exact_and_round_trips_to_a_record():
    z, _ = _arc(TWO_PI, 128, 1.0, 0.3 - 0.1j)
    rec = rec_of(z, 500.0, 0.25)
    c = P.compensate_dc_offset(rec, 0.3 - 0.1j)
    assert np.array_equal(c.samples, z - (0.3 - 0.1j)) and c.estimate is None and c.offset == 0.3 - 0.1j
    assert any("no longer quantized" in w for w in c.warnings)
    r2 = c.to_record()
    assert np.array_equal(r2.t_s, rec.t_s) and r2.fs == rec.fs and not r2.input_certified
    with pytest.raises(P.PhaseRefusal) as ei:
        P.compensate_dc_offset(rec, 0.3, method="mean")
    assert ei.value.parameter == "offset"
    with pytest.raises(P.PhaseRefusal) as ei:
        P.compensate_dc_offset(rec, "x")
    assert ei.value.parameter == "offset"
    fitted = P.compensate_dc_offset(rec)
    assert fitted.estimate is not None and abs(fitted.offset - (0.3 - 0.1j)) <= 1e-9
    series = P.compensate_dc_offset(ST.slow_time_series_from_array(z, 0.01), 0.1)
    with pytest.raises(P.PhaseRefusal) as ei:
        series.to_record()
    assert ei.value.parameter == "source"


# ================================================================================================================= detrend
def _unwrapped_of(phi, fs, t0=0.0):
    return P.unwrap_phase(rec_of(np.exp(1j * phi), fs, t0))


def test_detrend_removes_an_exact_polynomial_and_matches_numpy_polyfit():
    """The record starts at t0 = 2.5 s (not 0): the time scaling of the Legendre basis and the chord rate must use t[-1] - t[0], not t[-1]."""
    fs, n, t0 = 100.0, 400, 2.5
    t = t0 + np.arange(n) / fs
    c0, c1, c2 = 0.4, -3.0, 1.2
    phi = c0 + c1 * t + c2 * t ** 2
    u = _unwrapped_of(phi, fs, t0)
    assert np.array_equal(u.t_s, t) or np.max(np.abs(u.t_s - t)) <= 8 * EPS * float(t[-1])
    tol = unwrap_tol(n, float(np.max(np.abs(phi)))) + 1e3 * EPS * float(np.max(np.abs(phi)))
    d2 = P.detrend_phase(u, order=2)
    assert np.max(np.abs(d2.detrended)) <= tol and np.max(np.abs(d2.trend - u.phase_unwrapped)) <= tol
    tt = (2.0 * t - (t[0] + t[-1])) / (t[-1] - t[0])
    for order in (0, 1, 2, 3):
        d = P.detrend_phase(u, order=order)
        oracle = np.polyval(np.polyfit(tt, u.phase_unwrapped, order), tt)           # O4 independent implementation
        assert np.max(np.abs(d.trend - oracle)) <= 1e4 * EPS * float(np.max(np.abs(phi)))
        # the documented convention: Legendre coefficients on u = (2 t - (t_first + t_last)) / (t_last - t_first) in [-1, 1]
        leg = np.polynomial.legendre.legfit(tt, u.phase_unwrapped, order)
        assert np.max(np.abs(d.coefficients - leg)) <= 1e4 * EPS * float(np.max(np.abs(phi)))
        assert np.max(np.abs(d.detrended + d.trend - u.phase_unwrapped)) <= 4 * EPS * float(np.max(np.abs(phi)))
        assert abs(float(np.mean(d.detrended))) <= 1e4 * EPS * float(np.max(np.abs(phi)))      # LS residual is orthogonal to the constant
    d1 = P.detrend_phase(u, order=1)
    # O4 closed form: after a linear LS on a symmetric uniform grid the quadratic leaves c2 (T/2)^2 (u^2 - mean u^2), u = 2 (t - t_mid)/T
    half = (t[-1] - t[0]) / 2.0
    expect = c2 * half ** 2 * (tt ** 2 - float(np.mean(tt ** 2)))
    assert np.max(np.abs(d1.detrended - expect)) <= 1e4 * EPS * float(np.max(np.abs(phi)))
    assert d1.mean_rate_rad_per_s == pytest.approx(c1 + c2 * (t[0] + t[-1]), rel=1e-9)         # chord slope of the LS line = mean derivative
    assert d1.rms_removed_rad > 0 and d1.rms_residual_rad == pytest.approx(float(math.sqrt(np.mean(expect ** 2))), rel=1e-6)
    assert any("constant velocity" in w for w in d1.warnings) and "cannot tell them apart" in d1.removed_note


def test_detrend_refuses_a_wrapped_phase_bad_orders_and_short_records():
    fs = 100.0
    phi = 0.3 * np.arange(30)
    u = _unwrapped_of(phi, fs)
    for bad in (np.angle(np.exp(1j * phi)), u.phase_wrapped, rec_of(np.exp(1j * phi), fs)):
        with pytest.raises(P.PhaseRefusal) as ei:
            P.detrend_phase(bad)
        assert ei.value.parameter == "unwrapped"
    for order in (-1, 10, 1.5, True, "1"):
        with pytest.raises(P.PhaseRefusal) as ei:
            P.detrend_phase(u, order=order)
        assert ei.value.parameter == "order"
    short = _unwrapped_of(0.1 * np.arange(4), fs)
    with pytest.raises(P.PhaseRefusal) as ei:
        P.detrend_phase(short, order=3)
    assert ei.value.parameter == "order"
    assert P.detrend_phase(short, order=2).order == 2


def test_polynomial_drift_removal_of_i_and_q_equals_numpy_polyfit_and_has_no_default_order():
    fs, n = 100.0, 600
    t = np.arange(n) / fs
    drift = (0.5 + 0.2 * t - 0.03 * t ** 2) + 1j * (-0.3 + 0.1 * t + 0.01 * t ** 2)
    sig = 0.4 * np.exp(1j * TWO_PI * 5.0 * t)                           # 30 cycles: nearly orthogonal to a quadratic
    z = sig + drift
    r = P.remove_polynomial_drift(rec_of(z, fs), order=2)
    tt = (2.0 * t - (t[0] + t[-1])) / (t[-1] - t[0])
    ref = np.polyval(np.polyfit(tt, z.real, 2), tt) + 1j * np.polyval(np.polyfit(tt, z.imag, 2), tt)      # O4
    assert np.max(np.abs(r.drift - ref)) <= 1e4 * EPS * float(np.max(np.abs(z)))
    assert np.array_equal(r.samples, z - r.drift)
    # the drift is a quadratic, so the LS fit reproduces it exactly and what is left over differs from the signal by MINUS the LS fit of the signal
    # itself (linearity): the cost of the method is the signal's own projection on the polynomial subspace (O4, independent polyfit)
    fit_sig = np.polyval(np.polyfit(tt, sig.real, 2), tt) + 1j * np.polyval(np.polyfit(tt, sig.imag, 2), tt)
    assert np.max(np.abs(r.samples - (sig - fit_sig))) <= 1e4 * EPS * float(np.max(np.abs(z)))
    assert 1e-3 < float(np.max(np.abs(fit_sig))) < 0.05 * 0.4          # EMPIRICAL: ~3 % of the amplitude here (not zero, not large)
    assert any("slow motion phase" in w for w in r.warnings)
    with pytest.raises(TypeError):
        P.remove_polynomial_drift(rec_of(z, fs))
    for order in (-1, 10, True):
        with pytest.raises(P.PhaseRefusal) as ei:
            P.remove_polynomial_drift(rec_of(z, fs), order=order)
        assert ei.value.parameter == "order"


# ============================================================================================================= phase noise
def _rician_pdf(th, s):
    """O2: pdf of arg(A + w), w circular complex Gaussian, s = A^2 / E|w|^2 (closed form of the phase of a Rician variable)."""
    c = math.cos(th)
    return (math.exp(-s) / (2 * math.pi)
            + math.sqrt(s) * c / (2 * math.sqrt(math.pi)) * math.exp(-s * math.sin(th) ** 2) * (1.0 + special.erf(math.sqrt(s) * c)))


def _exact_phase_var(s):
    return integrate.quad(lambda x: x * x * _rician_pdf(x, s), -math.pi, math.pi, limit=400, points=[0.0])[0]


def test_the_exact_rician_phase_pdf_is_checked_against_monte_carlo():
    s, n = 10.0, 400000
    assert integrate.quad(lambda x: _rician_pdf(x, s), -math.pi, math.pi, limit=400, points=[0.0])[0] == pytest.approx(1.0, abs=1e-9)
    rng = np.random.default_rng(3)
    w = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) * math.sqrt(0.5 / s)
    mc = float(np.var(np.angle(1.0 + w)))
    assert mc == pytest.approx(_exact_phase_var(s), rel=5.0 * math.sqrt(2.0 / n))       # relative std of a variance = sqrt(2/n): 5 sigma


@pytest.mark.parametrize("snr", [10.0, 30.0, 100.0, 1000.0])
def test_phase_noise_model_is_the_first_order_variance_and_converges_to_the_exact_one(snr):
    m = P.phase_noise_model(1.0, 1.0 / snr, wavelength_m=0.14)
    assert m.status == "EVALUATED" and m.snr_linear == pytest.approx(snr, rel=1e-12)
    assert m.std_rad == pytest.approx(math.sqrt(1.0 / (2.0 * snr)), rel=1e-12) and m.step_std_rad == pytest.approx(math.sqrt(2) * m.std_rad, rel=1e-12)
    assert m.displacement_std_m == pytest.approx(0.14 * m.std_rad / (4 * math.pi), rel=1e-12)
    exact = _exact_phase_var(snr)
    # DERIVED + measured here: the first-order variance 1/(2 SNR) underestimates the exact one by ~0.6 / SNR relative (5.6 % at SNR = 10)
    assert abs(m.std_rad ** 2 / exact - 1.0) <= 0.6 / snr + 0.005 and abs(m.std_rad ** 2 / exact - 1.0) <= 0.06
    assert "MODEL" in P.KINDS["phase_noise_model"]


def test_phase_noise_model_is_not_evaluated_below_the_snr_threshold():
    m = P.phase_noise_model(1.0, 0.2)                      # SNR = 5 < 10
    assert m.status == "NOT_EVALUATED" and math.isnan(m.std_rad) and "Rician" in m.reason and m.displacement_std_m is None
    assert math.isnan(m.unwrap_error_probability(1.0))
    assert P.phase_noise_model(1.0, 0.2, snr_min_linear=4.0).status == "EVALUATED"
    for args in ((0.0, 1.0), (1.0, 0.0), (1.0, -1.0), (float("nan"), 1.0)):
        with pytest.raises(P.PhaseRefusal):
            P.phase_noise_model(*args)


def test_wrong_unwrap_step_probability_model_against_monte_carlo():
    """MODEL: P = Q((pi - d)/s) + Q((pi + d)/s), s = sqrt(2) std. The step error is not exactly Gaussian: the model is compared with 1e6 Monte
    Carlo draws to 5 sigma_MC + 10 % (EMPIRICAL: measured 3 % at this operating point)."""
    snr, d, nmc = 100.0, 2.9, 1_000_000
    m = P.phase_noise_model(1.0, 1.0 / snr)
    rng = np.random.default_rng(7)
    sg = math.sqrt(0.5 / snr)
    w0 = (rng.standard_normal(nmc) + 1j * rng.standard_normal(nmc)) * sg
    w1 = (rng.standard_normal(nmc) + 1j * rng.standard_normal(nmc)) * sg
    raw = np.angle(np.exp(1j * d) * (1 + w1)) - np.angle(1 + w0)
    step = (raw + math.pi) % TWO_PI - math.pi
    p_mc = float(np.mean(np.abs(step - d) > 1.0))
    p = m.unwrap_error_probability(d)
    assert abs(p_mc - p) <= 5.0 * math.sqrt(p_mc / nmc) + 0.10 * p
    assert m.unwrap_error_probability(0.0) == pytest.approx(2.0 * 0.5 * math.erfc(math.pi / (m.step_std_rad * math.sqrt(2))), rel=1e-12)
    assert m.unwrap_error_probability(-d) == m.unwrap_error_probability(d)
    with pytest.raises(P.PhaseRefusal):
        m.unwrap_error_probability(math.pi)


def _exact_wrong_step_probability(snr, d, n=400001):
    """O2 (E8TM-06): EXACT P(wrong unwrap step) of two independent samples whose phase errors have the exact Rician-phase density (closed form above, vectorised),
    true step d: P(d + e2 - e1 > pi) + P(d + e2 - e1 < -pi), by trapezoidal convolution on a 4e5-point grid (grid error ~ h^2 ~ 1e-10 absolute, << the 1e-4 values)."""
    th = np.linspace(-math.pi, math.pi, n)
    c = np.cos(th)
    p = np.exp(-snr) / TWO_PI + math.sqrt(snr) * c / (2.0 * math.sqrt(math.pi)) * np.exp(-snr * np.sin(th) ** 2) * (1.0 + special.erf(math.sqrt(snr) * c))
    cdf = integrate.cumulative_trapezoid(p, th, initial=0.0)
    cdf /= cdf[-1]
    up = np.interp(th + (math.pi - d), th, cdf, right=1.0)             # P(e2 <= e1 + pi - d)
    lo = np.interp(th - (math.pi + d), th, cdf, left=0.0)              # P(e2 <= e1 - pi - d)
    return float(np.trapezoid(p * (1.0 - up), th) + np.trapezoid(p * lo, th))


@pytest.mark.parametrize("snr,ratio_lo,ratio_hi", [(10.0, 4.0, 4.8), (30.0, 1.45, 1.8)])
def test_the_gaussian_wrong_step_probability_understates_the_exact_rician_one_at_the_four_sigma_limit(snr, ratio_lo, ratio_hi):
    """E8TM-06: at the policy limit d = pi - STEP_SIGMAS sigma_step the Gaussian model understates the exact (Rician-phase) probability. The bands are the values measured with the
    exact-density oracle (SNR 10: x4.4, SNR 30: x1.6; EMPIRICAL bands of +-9 %, the oracle itself is accurate to 1e-6 relative) and document the docstring statement."""
    m = P.phase_noise_model(1.0, 1.0 / snr)
    d = math.pi - P.STEP_SIGMAS * m.step_std_rad
    p_exact, p_model = _exact_wrong_step_probability(snr, d), m.unwrap_error_probability(d)
    assert ratio_lo <= p_exact / p_model <= ratio_hi, (p_exact, p_model)
    assert p_model == pytest.approx(0.5 * math.erfc(P.STEP_SIGMAS / math.sqrt(2.0)), rel=1e-3)      # the Gaussian one-sided 4-sigma tail 3.17e-5 (the far side pi + d is 1e-30)
    for dd in (2.0, 2.5, 3.0):                                                       # not conservative at any step inside the policy range (SNR 10)
        if snr == 10.0:
            assert _exact_wrong_step_probability(snr, dd) > m.unwrap_error_probability(dd)


def test_the_exact_wrong_step_oracle_agrees_with_monte_carlo():
    snr, nmc = 10.0, 3_000_000
    d = math.pi - 4.0 / math.sqrt(snr)
    rng = np.random.default_rng(11)
    sg = math.sqrt(0.5 / snr)
    w0 = (rng.standard_normal(nmc) + 1j * rng.standard_normal(nmc)) * sg
    w1 = (rng.standard_normal(nmc) + 1j * rng.standard_normal(nmc)) * sg
    e = np.angle(1.0 + w1) - np.angle(1.0 + w0)                   # e2 - e1 with the exact Rician phase errors (the true phases are removed)
    p_mc = float(np.mean(np.abs(d + e) > math.pi))
    p_ex = _exact_wrong_step_probability(snr, d)
    assert abs(p_mc - p_ex) <= 5.0 * math.sqrt(p_ex / nmc)         # binomial std of the MC estimate: 5 sigma


# ================================================================================ independence from ground truth and metadata
@dataclasses.dataclass
class Truth:
    """Ground truth kept apart from the digitalized record: used only AFTER the estimate, in the test."""
    beta: float
    f_m: float
    offset: complex


def _scene(truth, fs=50.0, t_obs=25.0, noise=0.01, seed=4):
    t = np.arange(int(fs * t_obs)) / fs
    rng = np.random.default_rng(seed)
    z = np.exp(1j * truth.beta * np.sin(TWO_PI * truth.f_m * t)) + truth.offset
    z = z + noise * (rng.standard_normal(t.size) + 1j * rng.standard_normal(t.size))
    return rec_of(z, fs)


def _estimate(rec):
    comp = P.compensate_dc_offset(rec)
    u = P.unwrap_phase(comp.to_record())
    return comp.offset, u.phase_unwrapped, u.n_corrections


def test_estimates_depend_only_on_the_digitalized_record_never_on_the_truth_object():
    truth = Truth(beta=8.0, f_m=0.2, offset=0.35 - 0.2j)
    rec = _scene(truth)
    off1, ph1, n1 = _estimate(rec)
    truth.beta, truth.f_m, truth.offset = 99.0, 7.0, 5.0 + 5.0j              # alter the ground truth AFTER the record exists
    off2, ph2, n2 = _estimate(rec)
    assert off1 == off2 and n1 == n2 and np.array_equal(ph1, ph2)
    off3, ph3, n3 = _estimate(_scene(Truth(8.0, 0.2, 0.35 - 0.2j)))          # a fresh, identical record, truth object absent from the call
    assert off1 == off3 and np.array_equal(ph1, ph3)
    # evaluation only: after the estimate the truth is used to score it
    truth0 = Truth(8.0, 0.2, 0.35 - 0.2j)
    assert abs(off3 - truth0.offset) <= 5e-3 and n3 >= 4
    # no estimator accepts a truth-like parameter
    banned = ("truth", "true_", "displacement", "position", "velocity", "range_m", "ground")
    for fn in (P.arctan_phase, P.unwrap_phase, P.estimate_dc_offset, P.compensate_dc_offset, P.detrend_phase, P.remove_polynomial_drift):
        for name in inspect.signature(fn).parameters:
            assert not any(b in name for b in banned), (fn.__name__, name)
    assert "declared_max_speed_mps" in inspect.signature(P.unwrap_phase).parameters          # a HYPOTHESIS about the scene, documented as such
    assert "HYPOTHESIS" in P.unwrap_phase.__doc__


def test_results_state_label_scope_units_kinds_conventions_and_are_read_only():
    z, _ = _arc(TWO_PI, 100, 1.0, 0.2)
    rec = rec_of(z)
    objs = [P.arctan_phase(rec), P.unwrap_phase(rec), P.estimate_dc_offset(rec), P.compensate_dc_offset(rec),
            P.detrend_phase(P.unwrap_phase(rec)), P.remove_polynomial_drift(rec, order=1)]
    for o in objs:
        assert o.label == "SYNTHETIC" and "E8a" in o.scope and o.units and o.kinds and o.conventions and o.validity_note
        for f in dataclasses.fields(o):
            v = getattr(o, f.name)
            if isinstance(v, np.ndarray):
                assert not v.flags.writeable, (type(o).__name__, f.name)
    assert "EXACT" in P.KINDS["arctan_phase"] and "ESTIMATE" in P.KINDS["dc_offset"] and "MODEL" in P.KINDS["phase_noise_model"]
    assert "HYPOTHESIS" in P.unwrap_phase.__doc__ and "indistinguishable" in P.__doc__.lower() and "REAL record has no unique phase" in P.__doc__
