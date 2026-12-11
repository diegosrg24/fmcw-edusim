"""PB3 fix pass -- SFCW motion: the sweep-average amplitude loss (PB3-R2), the numeric content of the reported conditions and indicators (PB3-R4: unwrap limit, |f_D| N T_step,
intra-sweep criteria, dwell-time mismatch, off-bin loss, jitter warning, noise mapping with unequal dwell counts). SYNTHETIC.

Oracles (independent of fmcwsim/dsp_sfcw_motion.py): scipy periodic windows (test_ext_b3_common), direct numpy weighted sums, closed forms re-derived in the docstring of each test.
Tolerances: DERIVED (the term beside the assertion) or labelled EMPIRICAL.
"""
import math
import re

import numpy as np
import pytest

import test_ext_b3_common as K
import test_ext_b3_scaled as S
import test_ext_b3_sfcw_motion as T
from fmcwsim import dsp_motion as M
from fmcwsim import dsp_record as R
from fmcwsim import dsp_sfcw as SF
from fmcwsim import dsp_sfcw_motion as SM

SCALED_PLAN = SF.SfcwPlan(1000.0, 500.0, 8, 2.0e-3, "coherent", 1.0e-3, 0.45, 1000.0, min_samples_per_dwell=1)


def exact_sweep_average_loss(f, n=100, t_step=K.LAB_T, name="hann"):
    """1 - sum g cos(2 pi f (k - k_c) T) / sum g: the exact relative amplitude loss of the g-weighted average of a sinusoid (numpy direct sum; weights symmetric about the centroid k_c)."""
    g = K.np_window(name, n)
    kc = np.sum(np.arange(n) * g) / np.sum(g)
    return float(1.0 - np.sum(g * np.cos(2.0 * math.pi * f * (np.arange(n) - kc) * t_step)) / np.sum(g))


@pytest.fixture(scope="module")
def lab():
    run, specs, res = T.run_sfcw("single", 12, n=10000, centroid="weights")
    return run, res


# ================================================================================================ PB3-R2: the sweep-average amplitude loss
def test_sweep_average_loss_indicators_are_the_derived_closed_form(lab):
    """sigma_t = sqrt(sigma_g^2) T_step with sigma_g^2 the variance of the periodic Hann weights (numpy), L(f) = (1/2)(2 pi f sigma_t)^2 (DERIVED upper bound from 1 - cos x <= x^2/2).
    Lab sweep (EXAMPLE): sigma_t = 9.04 ms, L(0.2 Hz) = 6.4e-5 = lead_amplitude / x_r of the existing curvature oracle; the exact weighted-cosine loss is below the bound and, at
    2 pi f sigma_t = 0.011, within the next-order relative gap (2 pi f sigma_t)^2 kurt / 12 << 1e-3."""
    run, res = lab
    sigma_t = math.sqrt(T.sigma_g2_steps(100)) * K.LAB_T
    assert res.sweep_average_sigma_t_s == pytest.approx(sigma_t, rel=1e-12)
    assert sigma_t == pytest.approx(9.04e-3, rel=2e-3)
    period = K.LAB_SWEEP
    assert res.sweep_average_amplitude_loss_nyquist_rel == pytest.approx(0.5 * (2.0 * math.pi * 0.5 / period * sigma_t) ** 2, rel=1e-12)
    loss = res.sweep_average_amplitude_loss_rel(K.FM)
    assert loss == pytest.approx(0.5 * (2.0 * math.pi * K.FM * sigma_t) ** 2, rel=1e-12) and loss == pytest.approx(6.4e-5, rel=0.02)
    assert loss * T.X_R == pytest.approx(T.lead_amplitude_m(T.X_R, K.FM), rel=1e-9)                # the same term as the independent curvature oracle of the PB3 tests
    exact = exact_sweep_average_loss(K.FM)
    assert exact <= loss and exact >= loss * (1.0 - 1e-3)
    # the bound is an upper bound at every frequency up to the sweep Nyquist (direct sum), and f^2 scaling / independence of the amplitude hold by construction
    for f in (0.2, 1.0, 3.0, 10.0):
        assert exact_sweep_average_loss(f) <= SM.sweep_average_amplitude_loss(sigma_t, f) * (1.0 + 1e-12)
    assert res.sweep_average_amplitude_loss_rel(2.0 * K.FM) == pytest.approx(4.0 * loss, rel=1e-12)
    assert SM.sweep_average_amplitude_loss(0.0, 5.0) == 0.0 and SM.sweep_average_amplitude_loss(1.0e-3, 0.0) == 0.0
    for bad in ({"sigma_t_s": -1.0, "f_hz": 1.0}, {"sigma_t_s": 1.0, "f_hz": float("nan")}, {"sigma_t_s": 1.0, "f_hz": True}):
        with pytest.raises(SM.SfcwMotionRefusal):
            SM.sweep_average_amplitude_loss(**bad)
    txt = " ".join(res.conditions)
    assert "sweep average" in txt and "NOT corrected" in txt and "stationary_sweep" in res.hypotheses and "sigma_t" in res.hypotheses["stationary_sweep"]
    assert res.units["sweep_average_sigma_t_s"].startswith("s") and res.kinds["sweep_average_amplitude_loss_nyquist_rel"] == "bound"


def synthetic_oscillation(x_r, f_m, n_sweeps=100):
    r_fn = lambda t: 0.4 + x_r * np.sin(2.0 * math.pi * f_m * np.asarray(t))                  # noqa: E731
    rec, t = T.synthetic_record(r_fn, n_sweeps)
    res = SM.displacement_from_sfcw(rec, SCALED_PLAN, window="hann", n_fft=64, dc="none", time_correction=True)
    return res


@pytest.mark.parametrize("x_r", (0.0025, 0.005))
def test_sweep_average_loss_coexists_with_a_small_intra_sweep_status_and_is_the_fitted_amplitude_bias(x_r):
    """Closed-form scene (c = 1000 m/s, N = 8, T_step = 2 ms, sweep 16 ms), f_m = 8 Hz: v_pk = 0.13 / 0.25 m/s gives a coupling bias of 1.5 / 3.0 mm (< 0.1 cell = 12.5 mm), |f_D| N T_step
    = 0.015 / 0.03 and an edge defocus below 1 rad: intra_sweep_status SMALL; yet the fitted amplitude is LOW by the exact weighted-cosine loss L = 1.1 % of x_r (independent of x_r).
    The reported bound is above it (and above 1e-3: flagged in the statement). Oracle of the amplitude: the first-order (in the bin phase) reading
    x_hat(t_c) = sum g_k (f_k / f_w) x(t_k) / sum g, because the step phase is -4 pi f_k x / c (DERIVED); its sinusoid amplitude is x_r |sum g (f_k / f_w) exp(j w u_k)| / sum g
    = x_r (1 - L + a SMALLER positive coupling term (1/2)(df w T sigma_g^2 / f_w)^2 = 5.5e-4 here) (numpy direct sum). Residual budget: the off-bin residual of the first-order time
    correction (v_pk dt loss, independent re-derivation) and 1e-8 m."""
    res = synthetic_oscillation(x_r, 8.0)
    osc = SM.analyze_sfcw_oscillation(res, f_bracket_hz=(5.0, 12.0), t_ref_s=0.0)
    assert res.intra_sweep_status == "SMALL" and res.coupling_bias_max_m < 0.1 * res.resolution_cell_m
    L_exact = exact_sweep_average_loss(osc.fit.f_hz, n=8, t_step=2.0e-3)
    assert osc.sweep_average_amplitude_loss_rel == pytest.approx(res.sweep_average_amplitude_loss_rel(osc.fit.f_hz), rel=1e-12)
    assert 1.0e-3 < L_exact <= osc.sweep_average_amplitude_loss_rel and L_exact == pytest.approx(osc.sweep_average_amplitude_loss_rel, rel=0.05)
    dt = 500.0 * 2.0e-3 * T.sigma_g2_steps(8) / res.phase_reference_hz
    off_cells = (abs(res.bin_range_m - 0.4) + x_r) / res.resolution_cell_m
    t_res = 2.0 * math.pi * 8.0 * x_r * dt * T.offbin_loss(64, off_cells, n=8)
    g = K.np_window("hann", 8)
    k = np.arange(8)
    kc = np.sum(g * k) / np.sum(g)
    wm = 2.0 * math.pi * osc.fit.f_hz
    a_lin = x_r * abs(np.sum(g * ((1000.0 + k * 500.0) / (1000.0 + kc * 500.0)) * np.exp(1j * wm * (k - kc) * 2.0e-3))) / np.sum(g)
    assert abs(osc.fit.amplitude_m - a_lin) <= t_res + 1.0e-8
    assert x_r - osc.fit.amplitude_m > 0.5 * x_r * L_exact                                  # the bias is real, not inside the budget
    assert x_r * (1.0 - osc.sweep_average_amplitude_loss_rel) - 1.0e-8 <= osc.fit.amplitude_m   # the reported bound is a bound on the amplitude loss (the coupling term only reduces it)
    assert "sweep average lowers the fitted amplitude" in osc.statement and f"ABOVE {SM.SWEEP_AVERAGE_LOSS_WARN_REL:g}" in osc.statement


def test_the_lab_case_loss_is_negligible_and_not_flagged():
    run, specs, res = T.run_sfcw("single", 12)                                                    # 25 s = 5 periods: the fit needs them
    osc = SM.analyze_sfcw_oscillation(res, f_bracket_hz=(0.1, 0.4), t_ref_s=0.0)
    assert osc.sweep_average_amplitude_loss_rel == pytest.approx(6.4e-5, rel=0.02) and "ABOVE" not in osc.statement and "sweep average lowers" in osc.statement


# ================================================================================================ PB3-R4: numeric content of the reports
def test_conditions_report_the_unwrap_limit_and_the_doppler_distortion_ratio(lab):
    """The conditions text carries the unwrap speed limit lambda_eff / (4 T_sweep) and |f_D| N T_step = 2 |v| f_c N T_step / c at the ESTIMATED peak speed (the E8b criterion, limit 0.25):
    both parsed from the printed text (6 / 3 significant digits: relative rounding <= 5e-6 / 2e-3) and compared with independent closed forms."""
    run, res = lab
    txt = " ".join(res.conditions)
    lam = res.wavelength_m
    m = re.search(r"\|v\|max < ([0-9.eE+-]+) m/s with lambda_eff = ([0-9.eE+-]+) m", txt)
    assert m is not None
    assert float(m.group(1)) == pytest.approx(lam / (4.0 * K.LAB_SWEEP), rel=5e-6) and float(m.group(2)) == pytest.approx(lam, rel=5e-6)
    assert lam == pytest.approx(K.C0 / (K.LAB_F0 + 50.0 * K.LAB_DF), rel=1e-14)                  # c / (f0 + N/2 df): independent of the text
    assert float(m.group(1)) == pytest.approx(0.6245676, rel=5e-6)                                 # c / (f0 + 50 df) / (4 x 50 ms) in closed form (EXAMPLE band): 0.1249135 m / 0.2 s
    m2 = re.search(r"\|f_D\| N T_step = ([0-9.eE+-]+) \(limit 0\.25", txt)
    assert m2 is not None
    f_c = K.LAB_F0 + 0.5 * (K.LAB_N - 1) * K.LAB_DF
    want = abs(2.0 * res.peak_speed_estimate_mps * f_c / K.C0) * K.LAB_N * K.LAB_T
    assert float(m2.group(1)) == pytest.approx(want, rel=2e-3) and float(m2.group(1)) == pytest.approx(res.doppler_distortion_ratio, rel=2e-3)
    assert f"|v| < {res.velocity_limit_mps:.4g} m/s" in txt and res.velocity_limit_mps == pytest.approx(K.C0 / (8.0 * f_c * K.LAB_N * K.LAB_T), rel=1e-12)
    # the printed limit tracks the sweep interval: an idle time lowers it (T_sweep = N T_step + idle)
    rec, t = T.synthetic_record(lambda tt: 0.4 + 0.02 * np.sin(2.0 * math.pi * 2.0 * np.asarray(tt)), 60, idle_samples=8, poison=1.0e6)
    r2 = SM.displacement_from_sfcw(rec, SCALED_PLAN, window="hann", n_fft=64, dc="none", idle_s=4.0e-3)
    m3 = re.search(r"\|v\|max < ([0-9.eE+-]+) m/s", " ".join(r2.conditions))
    assert float(m3.group(1)) == pytest.approx(r2.wavelength_m / (4.0 * 0.020), rel=5e-6)


@pytest.mark.parametrize("bias_cell,ddr,defocus,expected", [
    (0.05, 0.10, 0.30, "SMALL"),
    (0.0999, 0.2499, 0.9999, "SMALL"),
    (0.10, 0.10, 0.30, "LARGE"),            # coupling-bias criterion alone (0.1 cell)
    (0.05, 0.25, 0.30, "LARGE"),            # Doppler-distortion criterion alone (|f_D| N T_step < 1/4)
    (0.05, 0.10, 1.00, "LARGE"),            # edge-defocus criterion alone (< 1 rad)
    (0.05, 0.30, 1.50, "LARGE")])
def test_intra_sweep_status_applies_each_of_the_three_E8b_criteria_independently(bias_cell, ddr, defocus, expected):
    """E8b: SMALL iff bias < 0.1 cell AND |f_D| N T_step < 1/4 AND defocus < 1 rad. Each criterion alone flips the status (the bias one is the only one reachable by a plan: below)."""
    cell = 0.297
    assert SM._intra_status(bias_cell * cell, cell, ddr, defocus) == expected


@pytest.mark.parametrize("plan", (K.lab_plan(), S.plan(), SCALED_PLAN))
@pytest.mark.parametrize("kg_offset", (0.0, -0.5, -3.0))
def test_the_bias_criterion_implies_the_other_two_for_stepped_plans(plan, kg_offset):
    """DERIVED algebra (why the Doppler / defocus guards are not separately reachable by a plan): with f_c = f0 + (N-1) df / 2 and f_w = f0 + k_g df,
    bias / cell = |f_D| N T_step f_w / f_c   and   defocus = (pi / 2) |f_D| N T_step N df / f_c   with |f_D| N T_step = ddr (identities, numpy);
    then bias < 0.1 cell gives ddr < 0.1 f_c / f_w and defocus < (pi/20) (N df / f_w) (f_w / f_c ...) < 1 for k_g >= (N-1)/2 - 3 (checked on the three plans)."""
    N = plan.n_steps
    kg = (N - 1) / 2.0 + kg_offset
    f_w = plan.f0_hz + kg * plan.df_hz
    f_c = plan.f0_hz + 0.5 * (N - 1) * plan.df_hz
    if f_w <= 0:
        pytest.skip("non-positive f_w")
    v = 0.0999 * plan.resolution_cell_m * plan.df_hz / (plan.t_step_s * f_w)              # bias = 0.0999 cell
    bias = abs(SF.range_doppler_coupling_bias_m(v, plan, centroid_step=kg))
    ddr = SF.doppler_distortion_ratio(v, plan)
    defocus = SF.defocus_edge_phase_rad(v, plan)
    assert bias / plan.resolution_cell_m == pytest.approx(0.0999, rel=1e-12)
    assert bias / plan.resolution_cell_m == pytest.approx(ddr * f_w / f_c, rel=1e-12)
    assert defocus == pytest.approx(0.5 * math.pi * ddr * N * plan.df_hz / f_c, rel=1e-12)
    if kg_offset >= -0.5:
        assert ddr < 0.25 and defocus < 1.0
        assert SM._intra_status(bias, plan.resolution_cell_m, ddr, defocus) == "SMALL"


def test_the_reference_sweep_dwell_time_mismatch_is_the_offset_of_the_window_centre(lab):
    """Lab scene (EXAMPLE): one sample per dwell at u = T_step / 2, settled window [settle, T_step): centre (settle + T_step) / 2 = T_step / 2 + settle / 2: the mean in-window u differs
    by settle / 2 = 0.5 us (closed form; 1e-6 relative covers the rounding of the instants t ~ 12 s, eps t = 3e-15 s). The scaled scene (samples at 1.25 and 1.75 ms in [1, 2) ms) is exactly
    centred: 0."""
    run, res = lab
    plan = K.lab_plan()
    assert res.dwell_time_mismatch_s == pytest.approx(0.5 * plan.settle_s, rel=1e-6) and res.dwell_time_mismatch_s > 0.0
    run2, res2 = S.scaled_result()
    assert res2.dwell_time_mismatch_s == pytest.approx(0.0, abs=1.0e-12)


@pytest.mark.parametrize("n_fft", (100, 400))
def test_the_offbin_time_correction_loss_indicator_is_the_independent_rederivation(n_fft):
    """time_correction_offbin_loss_max = 1 - sigma_eff^2 / sigma_g^2 at half a padded bin (alpha = pi / n_fft rad per step), g = w (centroid='weights'): independent numpy
    re-derivation (offbin_loss of the PB3 tests, off_cells = N / (2 n_fft)). The warning appears iff the loss exceeds dsp_motion.OFFBIN_LOSS_WARN."""
    run, specs, res = T.run_sfcw("single", 12, n=10000, centroid="weights", n_fft=n_fft)
    want = T.offbin_loss(n_fft, 0.5 * K.LAB_N / n_fft)
    assert res.time_correction_offbin_loss_max == pytest.approx(want, rel=1e-9) and want > 0.0
    assert any("time correction exact only with the line on the selected bin" in w for w in res.warnings) == (want > M.OFFBIN_LOSS_WARN)
    assert res.time_correction_offbin_loss_max < 0.3                                          # finite and a fraction (a non-physical value would be a failed formula)


def continuous_record(r_fn, n_sweeps, fs=2400.0, t0=0.1234e-3, c=1000.0, f0=1000.0, df=500.0, n_steps=8, t_step=2.0e-3):
    """Closed-form I/Q record on a sample grid that is NOT periodic in the sweep (fs = 2400 Hz: 38.4 samples per 16 ms sweep, window of 1 ms = 2.4 samples): dwell value
    exp(-j 4 pi f_k R(t_i) / c) with k the dwell of the sample (c, f0, df, T_step of the scaled scene). t0 is chosen so that no sample sits on a settle boundary."""
    period = n_steps * t_step
    n = int(n_sweeps * period * fs)
    t = t0 + np.arange(n) / fs
    s = np.floor(t / period)
    k = np.clip(np.floor((t - s * period) / t_step).astype(int), 0, n_steps - 1)
    z = np.exp(-4j * math.pi * (f0 + k * df) * r_fn(t) / c)
    return R.from_arrays(z, fs, t0), t


def test_a_sweep_grid_that_is_not_periodic_warns_about_the_jitter_and_uses_the_minimum_dwell_count_for_the_noise():
    """fs = 2400 Hz against a 16 ms sweep: the in-window sample times of a dwell shift from sweep to sweep (unequal counts 2 / 3 per dwell, the mean in-window time of the g weights
    varies by 5 us > 1e-3 T_step = 2 us, independent numpy centroid below): the uniform-axis jitter warning is raised (and absent in the periodic lab case), the dwell counts are
    reported as min < max, and the declared per-sample variance V maps to the bin as V sum(w^2) / (n_dmin sum(w)^2) with n_dmin = 2 (the LARGEST variance, conservative), not with the
    maximum count: oracle in numpy (dsp_sfcw_motion docstring; the MODEL sigma_x = (lambda / 4 pi) sqrt(1 / (2 SNR)))."""
    r_fn = lambda t: 0.4 + 0.01 * np.sin(2.0 * math.pi * 1.0 * np.asarray(t))               # noqa: E731
    rec, t = continuous_record(r_fn, 100)
    V = 4.0e-8
    g8 = K.np_window("hann", 8)
    res = SM.displacement_from_sfcw(rec, SCALED_PLAN, window="hann", n_fft=64, dc="none", noise_variance_v2=V)
    assert res.dwell_samples_min == 2 and res.dwell_samples_max == 3
    assert any("sweep reference instant varies" in w for w in res.warnings)
    m = re.search(r"varies by up to ([0-9.eE+-]+) s", " ".join(res.warnings))
    # independent jitter: per used sweep, the g-weighted centroid of the dwell-local mean in-window times (u in [settle, T_step)), against the first used sweep (numpy, from the instants)
    period, T_step, settle = 16.0e-3, 2.0e-3, 1.0e-3
    cen = []
    for n in np.asarray(res.sweep_numbers):
        rel = t - n * period
        ok = (rel >= 0.0) & (rel < period)
        kk = np.floor(rel[ok] / T_step).astype(int)
        u = rel[ok] - kk * T_step
        inw = u >= settle
        mean_u = np.array([np.mean(u[inw & (kk == j)]) for j in range(8)])
        cen.append(np.sum(g8 * (np.arange(8) * T_step + mean_u)) / np.sum(g8))
    jit = float(np.max(np.abs(np.array(cen) - cen[0])))
    assert float(m.group(1)) == pytest.approx(jit, rel=5e-3) and jit > 1.0e-3 * T_step           # 5.2 us > 1e-3 T_step = 2 us
    w = g8
    amp = float(np.median(np.abs(np.asarray(res.z_bin_v))))

    def want(nd):
        v_bin = V / nd * float(np.sum(w ** 2)) / float(np.sum(w)) ** 2
        return res.wavelength_m / (4.0 * math.pi) * math.sqrt(1.0 / (2.0 * amp ** 2 / v_bin))
    assert res.displacement.displacement_noise_std_m == pytest.approx(want(2), rel=1e-9)
    assert abs(want(2) - want(3)) > 0.1 * want(2)                                                # the test discriminates the two choices
    lab_res = T.run_sfcw("single", 12, n=10000)[2]
    assert not any("sweep reference instant varies" in w_ for w_ in lab_res.warnings)


def test_the_stage_7_3_branch_of_the_noise_mapping_also_uses_the_minimum_dwell_count():
    """PB3-R4 residual: the Stage 7.3 branch (no noise_variance_v2 declared; the record carries an analog sigma and a VALID 7.3 status) maps the record variance with the same
    unequal-dwell rule as the declared branch. Record: the closed-form non-periodic-grid scene (dwell counts 2 / 3), quantized by an 8-bit bipolar ADC (V_ref = 2 V, Delta = FS / 2^N =
    4 / 256 V, independent closed form) per channel with analog sigma = 0.05 V (alpha = Delta / sigma = 0.31: VALID by adc_noise, checked on the record). The total complex variance
    is the DERIVED sum over I and Q of sigma^2 + Delta^2 / 12 (Stage 7.3 model, re-derived here from the ADC parameters); v_bin = V sum(w^2) / (n_dmin sum(w)^2) with n_dmin = 2
    (numpy), sigma_x = (lambda / 4 pi) sqrt(1 / (2 SNR)). The test discriminates n_dmin from n_dmax (the two predictions differ by more than 10 %) and from the declared-branch
    value computed WITHOUT the Delta^2 / 12 term."""
    from fmcwsim import adc
    r_fn = lambda t: 0.4 + 0.01 * np.sin(2.0 * math.pi * 1.0 * np.asarray(t))               # noqa: E731
    rec0, t = continuous_record(r_fn, 100)
    z = np.asarray(rec0.samples)
    cfg = adc.ADCConfig(8, 2.0)
    rec = R.from_adc_output((adc.quantize(z.real, cfg), adc.quantize(z.imag, cfg)), 2400.0, 0.1234e-3, analog_noise_sigma_v=0.05)
    assert rec.input_status.validity_7_3 == "VALID"
    delta = 2.0 * 2.0 / 2 ** 8
    V = 2.0 * (0.05 ** 2 + delta ** 2 / 12.0)
    res = SM.displacement_from_sfcw(rec, SCALED_PLAN, window="hann", n_fft=64, dc="none")             # no noise_variance_v2: the Stage 7.3 information is used
    assert res.dwell_samples_min == 2 and res.dwell_samples_max == 3 and res.displacement.noise_status == "EVALUATED"
    w = K.np_window("hann", 8)
    amp = float(np.median(np.abs(np.asarray(res.z_bin_v))))

    def want(var, nd):
        v_bin = var / nd * float(np.sum(w ** 2)) / float(np.sum(w)) ** 2
        return res.wavelength_m / (4.0 * math.pi) * math.sqrt(1.0 / (2.0 * amp ** 2 / v_bin))
    assert res.displacement.displacement_noise_std_m == pytest.approx(want(V, 2), rel=1e-9)
    assert abs(want(V, 2) - want(V, 3)) > 0.1 * want(V, 2)
    assert abs(want(V, 2) - want(2.0 * 0.05 ** 2, 2)) > 1.0e-3 * want(V, 2)                        # the Delta^2 / 12 term is part of the mapped variance
