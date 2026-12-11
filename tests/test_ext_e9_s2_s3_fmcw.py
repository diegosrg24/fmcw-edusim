"""E9 scenarios S2 and S3 -- scaled FMCW chains (c = 1000 m/s, f0 = 1 kHz, B = 4 kHz, T_c = 10 ms; every number an EXAMPLE, not a physical radar).

S2  sawtooth (T_rep = 12.25 ms, f_s = 8 kHz, 98 samples per chirp): an OSCILLATING target (R = 0.9 m, x_r = 3 cm, f_m = 2 Hz, 5.4 periods in 220 chirps) and a STATIC
    target (R = 0.4 m, Gamma = 0.6) -> E5 I/Q mixer -> 12-bit ADC -> range-time map, slow-time displacement of the 0.9 m range bin, range-Doppler map (Stage 8).
    No IF chain: an oscillating echo on a swept carrier is REFUSED by ext_if ('waveform'); the combination is in the support matrix.
S3  triangle (T_rep = 20 ms): a CONSTANT-VELOCITY target (R = 0.3 m, v = +0.3 m/s receding) and an OSCILLATING target (R = 0.9 m): up / down beats and the time-varying
    beat by the STFT ridge against the accepted Stage 5 theory; the up / down pair gives the range / Doppler decoupling (-S tau + f_D and +S tau + f_D).

Oracles (independent of ext_chain): the accepted Stage 5 beat arrays (theory), scipy window DTFTs, exact kinematics of the trajectories (after the estimates), the E8c-derived
terms of the window time correction (kappa x_r^2, 1/2 x_r omega^2 sigma_w^2). Tolerances are DERIVED (the term beside each assertion) or labelled EMPIRICAL.
"""
import dataclasses
import math

import numpy as np
import pytest
import scipy.signal.windows as sw

import test_ext_e9_common as K
from fmcwsim import dsp_tf as TF
from fmcwsim import ext_chain as ec
from fmcwsim import ext_if as ei
from fmcwsim import motion_target as mt

EPS = K.EPS
W = K.SAW
STATIC_R, OSC_R = 0.4, 0.9
NREP_S2 = 220
NS2 = NREP_S2 * 98


def window_variance_s2(n=60, fs=K.FS_IF):
    w = sw.get_window("hann", n, fftbins=True)
    k = np.arange(n)
    return float(np.sum(w * (k - n / 2.0) ** 2) / np.sum(w)) / fs ** 2


def hann_leak_ratio(n, delta_bins):
    """|W(delta)| / |W(0)| of the periodic Hann window of n samples at a frequency offset delta_bins (bins of f_s / n): exact DTFT sum (numpy)."""
    w = sw.get_window("hann", n, fftbins=True)
    k = np.arange(n)
    return float(abs(np.sum(w * np.exp(-2j * math.pi * delta_bins * k / n))) / np.sum(w))


def s2_dsp():
    p = dict(t_rep_s=W.T_rep, t_keep_start_s=K.KEEP[0], t_keep_stop_s=K.KEEP[1], slope_hz_per_s=K.S_SAW, c_mps=K.CS)
    return (ec.DSPStep("rt", "range_time", dict(p, n_fft=1024)),
            ec.DSPStep("disp", "fmcw_displacement", dict(p, n_fft=1024, dc="none", range_m=OSC_R, ramp_start_hz=W.cfg.f0, fit_bracket_hz=(1.5, 2.6), t_ref_s=0.0)),
            ec.DSPStep("rd", "range_doppler", dict(p, wavelength_m=0.2857, n_fft_range=512, n_peaks=4)))


@pytest.fixture(scope="module")
def s2():
    specs = [K.osc_spec(OSC_R, 0.03, 2.0, 0.9), mt.MotionTargetSpec(mt.StaticTrajectory(STATIC_R), 0.6, 1.0)]
    sc = ec.Scenario(K.scaled_mix(W, specs), K.FS_IF, NS2, 0.0, "s2", None, None, ec.ADCSpec(K.ADC_S), s2_dsp(), masked_policy="placeholder_zero")
    return ec.run(sc)


# ======================================================================================================= S2
def test_s2_masked_placeholders_are_explicit_and_outside_the_kept_window(s2):
    idx = np.asarray(s2.masked_indices)
    assert idx.size == 2 * NREP_S2 and set((idx % 98).tolist()) == {0, 80}                      # the chirp-start and the ramp-end instants only (E3b uncertain instants)
    kept = (np.arange(98) >= 20) & (np.arange(98) < 80)
    assert not np.any(kept[idx % 98])                                                          # the kept fast-time window [2.5, 10) ms never contains a placeholder
    assert any("EXPLICIT placeholder" in w for w in s2.warnings) and s2.status("masked").status == "NOT_EVALUATED"
    assert np.all(np.asarray(s2.record.samples)[idx] == 0.0)                                   # ADC code 0 of the 0 V placeholder
    assert s2.record.is_iq and s2.record.N == NS2


def test_s2_masked_samples_are_refused_without_the_explicit_policy():
    specs = [K.osc_spec(OSC_R, 0.03, 2.0, 0.9)]
    sc = ec.Scenario(K.scaled_mix(W, specs), K.FS_IF, 980, 0.0, "m", None, None, ec.ADCSpec(K.ADC_S))
    with pytest.raises(ec.ExtChainRefusal) as ex:
        ec.run(sc)
    assert ex.value.parameter == "masked_policy"


def test_s2_displacement_of_the_oscillating_bin_vs_truth_with_the_derived_error_budget(s2):
    res = s2.dsp["disp"].results
    d, fit = res["displacement"], res["fit"]
    ev = ec.evaluate(s2, target=0, at_reflection=True).steps["disp"]
    x_r, f_m = 0.03, 2.0
    f_eff = K.CS / d.wavelength_m
    kappa = K.S_SAW / (K.CS * f_eff)
    lead = 0.5 * x_r * (2 * math.pi * f_m) ** 2 * window_variance_s2()
    # leakage of the (stronger, range law) static line into the 0.9 m bin: DERIVED from the Hann DTFT at the line separation (+- the osc excursion) and the amplitude ratio
    df = 2.0 * K.S_SAW * (OSC_R - STATIC_R) / K.CS                                              # Hz
    bins = df * 60 / K.FS_IF
    dbins = 2.0 * K.S_SAW * x_r / K.CS * 60 / K.FS_IF
    rho_w = max(hann_leak_ratio(60, bins + e) for e in np.linspace(-dbins, dbins, 41))
    zt = np.abs(s2.mixer.target_complex_difference_v)
    kept = np.zeros(NS2, dtype=bool)
    kept[(np.arange(NS2) % 98 >= 20) & (np.arange(NS2) % 98 < 80)] = True
    rho = float(np.max(zt[1][kept]) / np.min(zt[0][kept])) * rho_w
    leak = 2.0 * (d.wavelength_m / (4 * math.pi)) * math.asin(min(rho, 1.0))
    delta = K.ADC_S.step_v
    quant = 2.0 * (d.wavelength_m / (4 * math.pi)) * math.asin(min(1.0, K.quant_vec_bound(delta) / float(np.min(zt[0][kept]) * 0.5)))
    # the window-time lead term enters ONCE (E8c second-order amplitude loss of the weighted window mean; the earlier margin factor 3 was unjustified and is removed)
    # budget looseness (stated): the observed error is ~0.1 of this sum, dominated by the worst-case leakage term; the timing of the at_reflection shift is NOT tested here but in
    # test_s2_at_reflection_* below (single oscillating target, no leakage), where the budget is far tighter (observed 0.3 of it)
    bound = kappa * x_r ** 2 + lead + leak + quant + 1e-9
    assert rho < 0.1 and ev.errors["displacement_max_abs_m"] <= bound, (ev.errors, bound, leak)
    assert ev.errors["displacement_max_abs_m"] > 0.0
    # the same error budget applies to the fitted line: amplitude within the displacement bound, frequency within 1e-3 of the line (far below the 1 / T_obs = 0.37 Hz resolution)
    assert abs(fit.amplitude_m - x_r) <= bound and abs(fit.f_hz - f_m) <= 1.0e-3 * f_m
    assert fit.periods == pytest.approx(5.39, abs=0.02) and fit.conditions.periods_status == "ADEQUATE"
    assert d.indicators.migration_status == "WITHIN_CELL" and d.ambiguity_status == "OBSERVED_STEPS_BELOW_LIMIT" and d.speed_ratio < 0.1
    assert ev.uncertainty["resolution_hz"] == pytest.approx(1.0 / fit.t_obs_s, rel=1e-12)


def test_s2_range_time_map_and_range_doppler_map_find_both_targets(s2):
    rt = s2.dsp["rt"].results["range_time_map"]
    cell = K.CS / (2.0 * K.S_SAW * 60 / K.FS_IF)
    assert rt.matrix.n_fast == 60 and rt.values.shape[0] == NREP_S2           # the kept window (60 samples, Hann) and one profile per chirp
    st8 = s2.dsp["rd"].results["stage8"]
    assert st8.input_certified is False and any("Nyquist" in x for x in st8.input_status.reasons_not_certified)
    assert st8.record is not None and np.array_equal(st8.record.samples, s2.record.samples)   # Stage 8 consumed exactly the digitalized record
    pos = [p for p in st8.peaks if p.range_m > 0.0]                                             # I/Q signed range: R > 0 is a physical target
    grid = K.CS / (2.0 * K.S_SAW) * K.FS_IF / 512                                               # padded grid spacing of the range axis
    stat = max((p for p in pos if abs(p.range_m - STATIC_R) <= grid + 1e-12), key=lambda p: p.amplitude_v)           # the static line: one grid step (a grid maximum)
    assert abs(stat.velocity_mps) <= 1e-9                                                       # zero Doppler of a static target (exactly the zero bin)
    v_cell = 0.2857 / (2.0 * NREP_S2 * W.T_rep)                                                 # velocity cell lambda / (2 M T_rep) (exact relation of the slow-time DFT)
    osc = [p for p in pos if abs(p.range_m - p.coupling_bias_m - OSC_R) <= 0.03 + grid]         # the oscillating line: inside its excursion (+ grid), apparent range minus the coupling bias
    assert osc and all(abs(p.velocity_mps) <= 2.0 * math.pi * 2.0 * 0.03 + 1.5 * v_cell for p in osc)    # its Doppler never exceeds the peak speed 2 pi f_m x_r (+ cell)
    assert max(p.amplitude_v for p in osc) > 0.1 * stat.amplitude_v and st8.separability.range_axis.threshold_units["in_phase"] <= OSC_R - STATIC_R

def test_s2_oscillating_swept_target_through_an_if_chain_is_refused_by_name():
    from fmcwsim import if_cascade as cas, if_filter as flt
    specs = [K.osc_spec(OSC_R, 0.03, 2.0, 0.9)]
    chain = cas.IFChain(lpf=flt.design("butterworth", 2, 3000.0))
    sc = ec.Scenario(K.scaled_mix(W, specs), K.FS_IF, 980, 3 * 2.0 ** -24, "r", None, ec.IFSpec(chain, output_tolerance_v=5.0), None)
    with pytest.raises(Exception) as ex:
        ec.run(sc)
    assert getattr(ex.value, "parameter", None) == "waveform"


# ======================================================================================================= S3
NREP_S3 = 20
NS3 = NREP_S3 * 160


@pytest.fixture(scope="module")
def s3():
    cv = mt.MotionTargetSpec(mt.ConstantVelocityTrajectory(0.3, 0.3), 1.0, 1.0)
    osc = K.osc_spec(OSC_R, 0.03, 2.0, 0.9, 0.6)
    L, hop = 64, 8
    dsp = (ec.DSPStep("ridge", "stft_ridge", dict(segment_length=L, hop=hop)),)
    sc = ec.Scenario(K.scaled_mix(K.TRI, [cv, osc]), K.FS_IF, NS3, 0.0, "s3", None, None, ec.ADCSpec(K.ADC_S), dsp, masked_policy="placeholder_zero")
    return ec.run(sc)


def test_s3_ridge_follows_the_theoretical_beat_of_the_constant_velocity_target_on_settled_segments(s3):
    ridge = s3.dsp["ridge"].results["ridge"]
    th = ei.theoretical_beats(s3.mixer)                                                         # THEORY: accepted Stage 5 per-target beat (signed)
    tt = np.asarray(ridge.time_s)
    f_th = np.interp(tt, th.t_s, th.beat_hz[0])
    T_c = K.TRI.cfg.Tc
    tau_max = 2.0 * 0.45 / K.CS                                                                 # the farthest echo of the CV target in the record (R(0.4 s) = 0.42 m) + margin
    L, hop = ridge.segment_length, ridge.hop
    half = 0.5 * L / K.FS_IF
    u = np.mod(tt, 2.0 * T_c)
    ramp_start = np.where(u < T_c, 0.0, T_c)
    settled = (tt - half - (np.floor(tt / T_c) * T_c) >= tau_max) & (tt + half - (np.floor(tt / T_c) * T_c) <= T_c)
    ok = settled & (np.asarray(ridge.status) == "EVALUATED")
    assert ok.sum() >= 20
    err = np.asarray(ridge.freq_hz)[ok] - f_th[ok]
    # DERIVED terms: (i) the theoretical beat drifts S 2 v / c per second inside a segment; the estimate is the weighted mean, the theory is read at the segment centre -> <= half of the
    # drift over the segment; (ii) f_D enters through the exact Stage 5 beat already; (iii) the osc line leaks through the Hann sidelobes (separation >= 3 bins): EMPIRICAL factor 3 on its
    # DERIVED size rho_w x amplitude ratio x bin
    drift = K.S_TRI * 2.0 * 0.3 / K.CS * (L / K.FS_IF) / 2.0
    bin_hz = K.FS_IF / L
    zt = np.abs(s3.mixer.target_complex_difference_v)
    rho = float(np.nanmax(zt[1]) / np.nanmin(zt[0])) * hann_leak_ratio(L, 3.0)
    tol = drift + 3.0 * rho * bin_hz + 1e-9
    assert np.max(np.abs(err)) <= tol, (np.max(np.abs(err)), tol, drift, rho)
    # up ramps: negative beat (-S tau + f_D), down ramps: positive beat (+S tau + f_D): the signs of the digitalized ridge
    up = ok & (ridge.time_s % (2 * T_c) < T_c)
    dn = ok & (ridge.time_s % (2 * T_c) >= T_c)
    assert np.all(np.asarray(ridge.freq_hz)[up] < 0.0) and np.all(np.asarray(ridge.freq_hz)[dn] > 0.0)
    assert up.sum() >= 5 and dn.sum() >= 5
    assert ridge.input_certified is False and ridge.is_iq


def test_s3_up_down_pair_separates_range_and_doppler(s3):
    ridge = s3.dsp["ridge"].results["ridge"]
    tt, ff = np.asarray(ridge.time_s), np.asarray(ridge.freq_hz)
    st = np.asarray(ridge.status)
    T_c, L = K.TRI.cfg.Tc, ridge.segment_length
    half = 0.5 * L / K.FS_IF
    rampno = np.floor(tt / T_c).astype(int)
    loc = tt - rampno * T_c
    good = (st == "EVALUATED") & (loc - half >= 2 * 0.45 / K.CS) & (loc + half <= T_c)
    pairs = []
    for k in range(0, NREP_S3 * 2 - 1, 2):                                                       # an up ramp k and the down ramp k + 1 right after it
        a = good & (rampno == k)
        b = good & (rampno == k + 1)
        if a.any() and b.any():
            pairs.append((tt[a].mean(), ff[a].mean(), ff[b].mean(), tt[b].mean()))
    assert len(pairs) >= 10
    tm = np.array([(p[0] + p[3]) / 2 for p in pairs])
    s_tau = np.array([(p[2] - p[1]) / 2.0 for p in pairs])                                       # (f_dn - f_up) / 2 = S tau (the f_D terms cancel to first order)
    f_d = np.array([(p[1] + p[2]) / 2.0 for p in pairs])
    # AFTER the estimates: the exact delay of the constant-velocity target from the scene (truth object, separate)
    gt_tau = np.interp(tm, s3.t_dense_s, np.asarray(s3.truth.dense.delay_s)[0])
    gt_fd = np.interp(tm, s3.t_dense_s, np.asarray(s3.truth.dense.doppler_hz)[0])
    # DERIVED: S tau drift between the two ramps (S 2 v / c x T_c = 12 Hz is NOT negligible: the pair is read at the mean time, the mean over the pair is exact for a linear drift), the f_D
    # difference between the up (carrier 1 -> 3 kHz) and down (3 -> 1 kHz) segments, the segment drift of each, and the leakage; sum with the EMPIRICAL leakage term of the ridge test
    drift_seg = K.S_TRI * 2.0 * 0.3 / K.CS * (L / K.FS_IF)
    fd_spread = 2.0 * 0.3 * 5000.0 / K.CS                                                         # |f_D| <= 2 v f_tx,max / c (carrier <= 5 kHz)
    zt = np.abs(s3.mixer.target_complex_difference_v)
    leak = 2.0 * 3.0 * float(np.nanmax(zt[1]) / np.nanmin(zt[0])) * hann_leak_ratio(L, 3.0) * K.FS_IF / L
    tol = drift_seg + fd_spread + leak
    assert np.max(np.abs(s_tau - K.S_TRI * gt_tau)) <= tol
    # the range follows: R = c (f_dn - f_up) / (4 S) from the digitalized beats (the Stage 8 relation R = c f_b / (2 S) per ramp); error = c tol / (4 S) in metres (derived)
    r_hat = K.CS * s_tau / (2.0 * K.S_TRI)
    r_true = K.CS * gt_tau / 2.0
    assert np.max(np.abs(r_hat - r_true)) <= K.CS * tol / (2.0 * K.S_TRI)
    assert np.all(np.abs(f_d) <= fd_spread + tol) and np.max(np.abs(gt_fd)) <= fd_spread          # Doppler small against S tau (first-order cancellation is legitimate here)



# ======================================================================================================= review fixes E9-R5: timing of the at_reflection shift, ramp_start_time_s, exclude_uncertain
@pytest.fixture(scope="module")
def s2_osc_only():
    """ONE oscillating target (no static line, hence no leakage term): the error budget is tight, so a timing error of the at_reflection shift is visible."""
    sc = ec.Scenario(K.scaled_mix(W, [K.osc_spec(OSC_R, 0.03, 2.0, 0.9)]), K.FS_IF, NS2, 0.0, "s2o", None, None, ec.ADCSpec(K.ADC_S), (s2_dsp()[1],), masked_policy="placeholder_zero")
    return ec.run(sc)


def test_s2_at_reflection_removes_the_quasi_static_delay_in_a_delay_dominated_case(s2_osc_only):
    r = s2_osc_only
    d = r.dsp["disp"].results["displacement"]
    e_rx = ec.evaluate(r).steps["disp"].errors["displacement_max_abs_m"]
    e_rf = ec.evaluate(r, at_reflection=True).steps["disp"].errors["displacement_max_abs_m"]
    x_r, f_m = 0.03, 2.0
    w = 2.0 * math.pi * f_m
    kappa = K.S_SAW * d.wavelength_m / K.CS ** 2                                                        # S / (c f_eff), f_eff = c / lambda_eff (E8c time-correction term)
    lead = 0.5 * x_r * w ** 2 * window_variance_s2()
    zt = np.abs(r.mixer.target_complex_difference_v[0])
    kept = (np.arange(NS2) % 98 >= 20) & (np.arange(NS2) % 98 < 80)
    quant = 2.0 * (d.wavelength_m / (4.0 * math.pi)) * math.asin(min(1.0, K.quant_vec_bound(K.ADC_S.step_v) / float(np.min(zt[kept]))))      # worst case |sum w e| <= sum w |e|
    budget = kappa * x_r ** 2 + lead + quant + 1e-9
    # DERIVED: the recovered series is x(t - s) with s = tau / 2 = R / c (the quasi-static delay to the reflection instant); against x(t) the difference of two sinusoids of the same
    # frequency has the amplitude 2 x_r sin(w s / 2) (s at the mean range; the +- 3 cm excursion changes it by 3 %, inside the budget); the other terms are the budget
    s = OSC_R / K.CS
    delay_err = 2.0 * x_r * math.sin(w * s / 2.0)
    assert abs(e_rx - delay_err) <= budget, (e_rx, delay_err, budget)
    assert delay_err > budget                            # the delay alone exceeds the whole worst-case budget (3.4e-4 m against 3.0e-4 m, of which 1.7e-4 m is the crude worst-case quantization term): delay-dominated
    assert e_rf <= budget, (e_rf, budget)                # with the shift only the estimator terms remain
    assert e_rf < 0.5 * e_rx                             # the shift is the REFLECTION delay tau / 2: not 0 (error unchanged), not tau (error not reduced), not of the other sign (doubled)


def test_s2_ramp_start_time_declares_the_instant_at_which_the_carrier_equals_ramp_start_hz(s2_osc_only):
    r = s2_osc_only
    base = r.dsp["disp"].results["displacement"]
    p0 = dict(r.scenario.dsp[0].params)
    f_eff_base = K.CS / base.wavelength_m
    for rt in (1.0e-3, -2.0e-3):
        # the same physical carrier declared at another instant: f(t_rel) = r_hz + S (t_rel - r_t) with r_hz = f0 + S r_t is the SAME ramp
        d = ec.apply_dsp(r.record, ec.DSPStep("x", "fmcw_displacement", dict(p0, ramp_start_hz=W.cfg.f0 + K.S_SAW * rt, ramp_start_time_s=rt))).results["displacement"]
        # DERIVED: the carrier is a sum of 4 terms of size <= 5 kHz, rounded to <= 4 eps relative; the displacement is linear in lambda_eff = c / f_eff, so <= 1e-14 relative; margin 10
        assert d.wavelength_m == pytest.approx(base.wavelength_m, rel=1e-13)
        assert np.max(np.abs(d.displacement_m - base.displacement_m)) <= 1e-13 * np.max(np.abs(base.displacement_m))
    # r_t = 0 with ramp_start_hz raised by S r_t is another carrier: f_eff rises by exactly S r_t (the sign of r_t matters; a wrong sign would give 2 S r_t)
    rt = 1.0e-3
    d = ec.apply_dsp(r.record, ec.DSPStep("x", "fmcw_displacement", dict(p0, ramp_start_hz=W.cfg.f0 + K.S_SAW * rt))).results["displacement"]
    assert K.CS / d.wavelength_m == pytest.approx(f_eff_base + K.S_SAW * rt, rel=1e-12)


def test_exclude_uncertain_reaches_the_e3b_echoes_and_the_e5_mixer():
    # the chirp-start instants are 'uncertain' (exact boundary): excluded (NaN) by default, kept (finite) with exclude_uncertain=False in both the E3b echoes and the E5 RF phasor
    sc = ec.Scenario(K.scaled_mix(W, [K.osc_spec(OSC_R, 0.03, 2.0, 0.9)]), K.FS_IF, 980, 0.0, "u", None, None, ec.ADCSpec(K.ADC_S), masked_policy="placeholder_zero")
    r_t, r_f = ec.run(sc), ec.run(sc, exclude_uncertain=False)
    unc = np.asarray(r_t.mixer.uncertain)
    assert unc.sum() == 20 and np.array_equal(unc, np.asarray(r_f.mixer.uncertain))
    for get in (lambda r: r.mixer.coherent_rf_phasor_v, lambda r: r.mixer.echo_frequency_hz, lambda r: r.echoes.stage3.phasor):
        a, b = np.asarray(get(r_t)).reshape(-1), np.asarray(get(r_f)).reshape(-1)
        assert a.size == unc.size and np.array_equal(~np.isfinite(a), unc) and np.all(np.isfinite(b))
        assert np.array_equal(a[~unc], b[~unc])                                                       # nothing else changes
    # the digital record is still masked at those instants (the mixer output stays NaN there): the explicit policy is still needed
    assert r_f.masked_indices.size == 20
    with pytest.raises(ec.ExtChainRefusal) as ex:
        ec.run(dataclasses.replace(sc, masked_policy="refuse"), exclude_uncertain=False)
    assert ex.value.parameter == "masked_policy"
