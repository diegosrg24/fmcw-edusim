"""PB3 -- oscillatory displacement from a digitalized I/Q SFCW record, end to end: E3b scene -> E5 mixer (difference channel) -> E7 ADC -> dsp_record -> dsp_sfcw_motion. SYNTHETIC.

Scene (EXAMPLES; only the 0.2 Hz is the researcher's): a laboratory-like SFCW band (f0 = 2.1475 GHz, df = 5.05 MHz, N = 100, T_step = 0.5 ms, sweep 50 ms), a target at 1.5 m with
x_r = 3 mm, f_m = 0.2 Hz, phi_m = 0.8 rad, 25 s = 5 periods (500 sweeps), one sample per dwell. The estimator sees ONLY `run.record` (digitalized levels). Truth: the exact
retarded-time displacement of the sinusoidal trajectory (closed-form fixed point, independent of every fmcwsim module), used AFTER the estimates.
ORACLES (independent): numpy direct summation of the per-target step vectors (E5 per-target phasors) for the leakage of a second line, the retarded-time fixed point, scipy windows, the
closed-form curvature / taper / time-correction terms re-derived here.
Tolerances: DERIVED (the term beside each assertion) or labelled EMPIRICAL. The CRB-type values are MODEL (white Gaussian noise of known variance), compared only where their hypothesis holds.
"""
import dataclasses
import math
from types import MappingProxyType

import numpy as np
import pytest

import test_ext_b3_common as K
from fmcwsim import adc
from fmcwsim import dsp_motion as M
from fmcwsim import dsp_record as R
from fmcwsim import dsp_sfcw as SF
from fmcwsim import dsp_sfcw_motion as SM
from fmcwsim import ext_chain as ec
from fmcwsim import motion_target as mt

EPS = K.EPS
X_R, PHI, R0 = 3.0e-3, 0.8, 1.5
OMEGA = 2.0 * math.pi * K.FM
V_PK = OMEGA * X_R
SIGMA_T2 = None


def sigma_g2_steps(n=100, name="hann", a=None):
    """Variance (steps^2) of the weights about their centroid: independent numpy."""
    w = K.np_window(name, n) * (1.0 if a is None else np.asarray(a))
    c = np.sum(np.arange(n) * w) / np.sum(w)
    return float(np.sum(w * (np.arange(n) - c) ** 2) / np.sum(w))


def lead_amplitude_m(x_r, f, name="hann", a=None):
    """Amplitude loss of a sinusoid read through the weighted average over the sweep: 1/2 x_r omega^2 sigma_t^2, sigma_t^2 = sigma_g^2 T_step^2 (DERIVED: the mean of x(t_k) weighted by g is
    x(t_c) + 1/2 x''(t_c) sigma_t^2)."""
    return 0.5 * x_r * (2.0 * math.pi * f) ** 2 * sigma_g2_steps(100, name, a) * K.LAB_T ** 2


def offbin_loss(n_fft, off_cells, name="hann", n=100):
    """1 - sigma_eff^2 / sigma_g^2 of the first-order time correction for a line `off_cells` from the bin (independent re-derivation of the E8TM-03 argument for the step axis):
    sigma_eff^2 = sum w cos(alpha u) u^2 / sum w cos(alpha u), alpha = 2 pi (offset in padded bins) / n_fft."""
    w = K.np_window(name, n)
    u = np.arange(n) - np.sum(np.arange(n) * w) / np.sum(w)
    alpha = 2.0 * math.pi * (off_cells * n_fft / n) / n_fft
    s0 = np.sum(w * u * u) / np.sum(w)
    return float(1.0 - (np.sum(w * np.cos(alpha * u) * u * u) / np.sum(w * np.cos(alpha * u))) / s0)


def sweeps_of(run, nums, n_steps=K.LAB_N):
    """Per-target dwell values (simulation side, ORACLE ONLY; one sample per dwell, sample i = dwell i): (n_targets, n_used_sweeps, N)."""
    zt = np.asarray(run.mixer.target_complex_difference_v)
    nsw = zt.shape[1] // n_steps
    return zt[:, :nsw * n_steps].reshape(zt.shape[0], nsw, n_steps)[:, np.asarray(nums), :]


def run_sfcw(key="single", bits=12, imp=None, centroid="measured_taper", range_m=None, conv="coherent", n=K.LAB_NS, **kw):
    run, specs = K.lab_run(key, bits=bits, imp=imp, n=n, conv=conv)
    res = SM.displacement_from_sfcw(run.record, K.lab_plan(conv), dc="none", centroid=centroid, range_m=range_m, **kw)
    return run, specs, res


@pytest.fixture(scope="module")
def single():
    return run_sfcw("single", 12)


@pytest.fixture(scope="module")
def single16():
    return run_sfcw("single", 16)


# =================================================================================================================== the laboratory case
def test_lab_case_systematic_budget_at_16_bits_is_the_derived_curvature_term(single16):
    """16-bit ADC (Delta = 7.6e-6 V): the quantization is negligible and the recovered series equals the exact retarded-time truth to the DERIVED terms: the curvature of the weighted
    window average (1/2 x_r omega^2 sigma_t^2 = 1.9e-7 m), the off-bin time-correction residual (v_pk dt loss, independent re-derivation), the quantization asin bound and the second-order
    taper residual (measured-taper centroid: first order exact). The observed error is within the budget AND not far below it (the terms are the real error, not a loose cover)."""
    run, specs, res = single16
    x = np.asarray(res.displacement_m)
    truth = K.truth_at(np.asarray(res.t_s), R0, X_R, K.FM, PHI)
    err = float(np.max(np.abs(x - truth)))
    off = (abs(res.bin_range_m - R0) + X_R) / K.LAB_CELL
    a_k = np.mean(np.abs(sweeps_of(run, res.sweep_numbers)[0]), axis=0)                  # ORACLE amplitudes of the analog dwell values (measured-taper weights g = w a)
    kg = K.centroid_np("hann", 100, a_k)
    dt = K.LAB_DF * K.LAB_T * sigma_g2_steps(100, "hann", a_k) / (K.LAB_F0 + kg * K.LAB_DF)
    lead = lead_amplitude_m(X_R, K.FM, a=a_k)
    t_res = V_PK * dt * offbin_loss(res.n_fft, off) + 1e-12
    quant = K.quant_phase_bound_m(K.adc.ADCConfig(16, 0.25).step_v, float(np.min(np.abs(res.z_bin_v))), res.wavelength_m)
    budget = lead + t_res + quant + 1.0e-9
    assert err <= budget, (err, budget, lead, t_res, quant)
    assert err >= 0.3 * lead                                            # the curvature term is real: the series error is not much smaller than the derived term
    assert err < 3.0e-6 * 0.1                                           # and 1e-4 of the 3 mm amplitude (a scale error of the wavelength of 1e-4 would exceed it)
    assert res.time_correction_applied and res.time_correction_s == pytest.approx(dt, rel=1e-3)             # dt = df T sigma_g^2 / f_w, independent numpy value (16-bit |z_k| vs analog: 1e-3)


def test_lab_case_recovers_frequency_amplitude_phase_and_reports_the_conditions(single):
    run, specs, res = single
    osc = SM.analyze_sfcw_oscillation(res, f_bracket_hz=(0.1, 0.4), t_ref_s=0.0)
    fit = osc.fit
    assert res.n_sweeps_used == 499 and res.n_sweeps_dropped_leading == 1 and res.n_sweeps_dropped_trailing == 0
    assert fit.periods == pytest.approx(4.99, abs=0.02) and fit.conditions.periods_status == "MARGINAL"        # 499 complete sweeps: 4.99 periods, just under the recommended 5 (policy of dsp_motion)
    assert res.t_obs_s == pytest.approx(499 * K.LAB_SWEEP, rel=1e-12)
    # bin selection: from the DIGITALIZED data, reported, within half a bin of the line
    assert "strongest bin" in res.bin_selection and abs(res.bin_range_m - R0) <= 0.5 * K.LAB_CELL and res.selected_is_local_maximum
    assert res.straddle_status == "WITHIN_MAINLOBE" and abs(res.straddle_cells) < 0.5 * K.LAB_CELL / K.LAB_CELL and res.near_dc_guard is False
    # derived budget on the fitted parameters: curvature (amplitude loss), quantization bound (series bound twice), declared f resolution
    lead = lead_amplitude_m(X_R, K.FM)
    quant = K.quant_phase_bound_m(run.record.delta_v["i"], float(np.min(np.abs(res.z_bin_v))), res.wavelength_m)
    assert abs(fit.amplitude_m - X_R) <= lead + 2.0 * quant + 1e-9
    assert abs(fit.f_hz - K.FM) <= 1.0e-6 * K.FM * 10                                 # EMPIRICAL (observed 4e-8 Hz) far below the resolution 1/T_obs = 0.04 Hz
    assert float(abs(K.wrap(fit.phase_rad - PHI))) <= 2.0 * quant / X_R + 1.0e-3      # phase: quantization bound / amplitude + the EMPIRICAL 1 mrad (reflection delay 6e-9 rad, dt 4e-5 rad)
    assert osc.spectrum.peak_hz == pytest.approx(K.FM, abs=osc.spectrum.peak_bias_bound_hz + osc.spectrum.grid_spacing_hz) and osc.spectrum.resolution_hz == pytest.approx(1.0 / res.t_obs_s)
    # the uncertainty quantities are separate and the physical resolution is 1 / T_obs
    assert osc.uncertainty.frequency_resolution_hz == pytest.approx(1.0 / res.t_obs_s, rel=1e-12)
    # the unwrap bookkeeping and the conditions (sweep-rate unwrap criterion, intra-sweep motion, settle policy, real record)
    assert res.unwrap_n_corrections == 0 and res.unwrap_margin_rad > 3.0 and res.displacement.max_step_rad < 0.02
    assert res.displacement.speed_limit_mps == pytest.approx(res.wavelength_m / (4.0 * K.LAB_SWEEP), rel=1e-12)
    assert res.peak_speed_estimate_mps == pytest.approx(V_PK, rel=0.02)
    txt = " ".join(res.conditions)
    for key in ("periods", "unwrap valid iff", "intra-sweep", "ONE range bin", "settled dwell windows", "REAL record is REFUSED", "effective wavelength"):
        assert key in txt, key
    assert osc.conditions.unwrap_status == "OK" and "1/T_obs" in osc.statement and "CRB-type values are MODEL" in osc.statement
    assert res.intra_sweep_status == "SMALL" and res.coupling_bias_max_m == pytest.approx(abs(SF.range_doppler_coupling_bias_m(res.peak_speed_estimate_mps, res.plan, res.weight_centroid_step)), rel=1e-12)
    f_w = K.LAB_F0 + res.weight_centroid_step * K.LAB_DF
    assert res.doppler_distortion_ratio == pytest.approx(2.0 * V_PK * f_w / K.C0 * K.LAB_N * K.LAB_T, rel=0.02)      # |f_D| N T_step with f_D = 2 v f_w / c (E8b criterion, < 1/4)
    assert res.coupling_bias_over_cell < 1e-2 and res.doppler_distortion_ratio < 0.25 and res.migration_status == "WITHIN_CELL"
    assert res.coupling_bias_max_m == pytest.approx(V_PK * K.LAB_T * f_w / K.LAB_DF, rel=0.02)                      # the derived v T_step f_w / df
    assert res.settle_s >= res.tau_max_s and res.dwell_samples_min == res.dwell_samples_max == 1
    assert res.input_certified is False and res.label == "SYNTHETIC" and "ESTIMATES" in res.validity_note


def test_effective_wavelength_is_the_derived_one_and_the_taper_option_removes_the_band_scale_error(single):
    """lambda_eff = c / (f0 + k_g df). With the default 'weights' centroid the amplitude-taper (a_k ~ 1/f_k, -19 % over the band) leaves the DERIVED relative scale error
    df (k_g - k_w) / f_w = -1.45e-3 of the displacement, REPORTED (taper_scale_error_rel, from the digitalized |z_k|) and verified here against the independent numpy centroid of the
    E5 per-target amplitudes; 'measured_taper' removes it (amplitude error -4.5e-6 m -> -1.4e-7 m, the curvature floor)."""
    run, specs, res_t = single
    plan = K.lab_plan()
    res_w = SM.displacement_from_sfcw(run.record, plan, dc="none", centroid="weights")
    a_k = np.mean(np.abs(sweeps_of(run, res_w.sweep_numbers)[0]), axis=0)             # ORACLE: per-target amplitudes of the analog dwell values
    kg_np = K.centroid_np("hann", 100, a_k)
    f_w = K.LAB_F0 + 50.0 * K.LAB_DF
    scale_np = K.LAB_DF * (kg_np - 50.0) / f_w
    assert res_w.taper_scale_error_rel == pytest.approx(scale_np, rel=2e-3)            # the digitalized |z_k| (12 bit) reproduces the analog taper to 0.2 %
    assert res_w.wavelength_m == pytest.approx(K.C0 / f_w, rel=1e-14) and res_w.weight_centroid_mode == "weights"
    assert res_t.wavelength_m == pytest.approx(K.C0 / (K.LAB_F0 + kg_np * K.LAB_DF), rel=2e-4) and res_t.weight_centroid_mode == "measured_taper"
    assert any("amplitude taper" in w for w in res_w.warnings) and not any("amplitude taper" in w for w in res_t.warnings)
    fw = SM.analyze_sfcw_oscillation(res_w, f_bracket_hz=(0.1, 0.4)).fit
    ft = SM.analyze_sfcw_oscillation(res_t, f_bracket_hz=(0.1, 0.4)).fit
    lead = lead_amplitude_m(X_R, K.FM)
    assert fw.amplitude_m - X_R == pytest.approx(X_R * scale_np - lead, abs=2.0e-7)      # the uncorrected error is the derived scale error (minus the curvature floor)
    assert abs(ft.amplitude_m - X_R) <= lead + 2.0e-7 and abs(fw.amplitude_m - X_R) > 10.0 * abs(ft.amplitude_m - X_R)
    # band-centre or f0 wavelengths would be grossly wrong (derivation (a)): -> 0.1 % / 11 % of the displacement
    assert abs(K.C0 / res_w.plan.f_centre_hz / res_w.wavelength_m - 1.0) > 1.0e-3 and abs(K.C0 / K.LAB_F0 / res_w.wavelength_m - 1.0) > 0.1     # the periodic Hann: df / (2 f_w) = 1.05e-3 away from the band-centre wavelength


def test_time_correction_follows_the_derived_intra_sweep_shift_in_the_scaled_scene():
    """Scaled SFCW (c = 1000 m/s, N = 8, T_step = 2 ms, 2 Hz, x_r = 3 cm, v_pk = 0.377 m/s): the first-order shift dt = df T sigma_g^2 / f_w = 0.69 ms moves the reading by v dt = 2.6e-4 m.
    Without it the series error is a sinusoid of amplitude v_pk dt (plus the other terms); with it the error drops to the curvature / off-bin / quantization terms (DERIVED)."""
    import test_ext_b3_scaled as S
    run, res_on = S.scaled_result(time_correction=True)
    res_off = S.scaled_result(time_correction=False)[1]
    truth_on = K.truth_at(np.asarray(res_on.t_s), S.R0, S.X_R, S.F_M, S.PHI, c=S.C)
    e_on = np.asarray(res_on.displacement_m) - truth_on
    e_off = np.asarray(res_off.displacement_m) - K.truth_at(np.asarray(res_off.t_s), S.R0, S.X_R, S.F_M, S.PHI, c=S.C)
    a_k = np.mean(np.abs(sweeps_of(run, res_on.sweep_numbers, 8)[0]), axis=0)                  # ORACLE amplitudes (measured-taper weights g = w a)
    kg = K.centroid_np("hann", 8, a_k)
    sg2 = sigma_g2_steps(8, "hann", a_k)
    dt = S.DF * S.T_STEP * sg2 / (S.F0 + kg * S.DF)
    v_pk = 2.0 * math.pi * S.F_M * S.X_R
    assert res_on.time_correction_s == pytest.approx(dt, rel=1e-3) and res_off.time_correction_applied is False and res_off.time_correction_s == pytest.approx(dt, rel=1e-3)
    sig_t2 = sg2 * S.T_STEP ** 2
    lead = 0.5 * S.X_R * (2.0 * math.pi * S.F_M) ** 2 * sig_t2
    quant = K.quant_phase_bound_m(run.record.delta_v["i"], float(np.min(np.abs(res_on.z_bin_v))), res_on.wavelength_m)
    off_cells = (abs(res_on.bin_range_m - S.R0) + S.X_R) / (S.C / (2 * 8 * S.DF))
    t_res = v_pk * dt * offbin_loss(res_on.n_fft, off_cells, n=8) + 1e-12
    budget = lead + t_res + quant
    assert np.max(np.abs(e_on)) <= budget + 1e-9, (np.max(np.abs(e_on)), budget)
    assert abs(float(np.max(np.abs(e_off))) - v_pk * dt) <= budget + 1e-9                  # the uncorrected error is the derived v dt, within the same budget
    assert np.max(np.abs(e_off)) > 2.5 * np.max(np.abs(e_on))


# ================================================================================================================ quantization floor
@pytest.mark.parametrize("bits", (6, 8, 10, 14))
def test_quantization_floor_against_the_recovered_amplitude_error(bits):
    """Recovered-amplitude error against the ADC resolution. DETERMINISTIC bound (every dwell value has |e| <= Delta / sqrt 2, the bin value |e_bin| <= Delta / sqrt 2, phase asin of it):
    always covers; plus the curvature floor. The CRB-type MODEL (white noise of variance Delta^2 / 12 per channel) is a fair description from 8 bit up (observed |error + curvature| / sigma =
    3.1, 2.6, 1.4 at 8, 10, 14 bit) and UNDERSTATES the 6-bit case (6.9 sigma: at coarse resolution the quantization error of a slowly varying signal is correlated and does not average
    like white noise). EMPIRICAL assertion: 10 sigma at every resolution (the 5 sigma statement is made for the dithered record, next test)."""
    run, specs, res = run_sfcw("single", bits)
    delta = run.record.delta_v["i"]
    zmin = float(np.min(np.abs(res.z_bin_v)))
    osc = SM.analyze_sfcw_oscillation(res, f_bracket_hz=(0.1, 0.4), t_ref_s=0.0, noise_std_m=None)
    amp_err = osc.fit.amplitude_m - X_R
    lead = lead_amplitude_m(X_R, K.FM)
    bound = K.quant_phase_bound_m(delta, zmin, res.wavelength_m) + lead + 1e-9
    assert abs(amp_err) <= bound, (bits, amp_err, bound)
    res2 = SM.displacement_from_sfcw(run.record, K.lab_plan(), dc="none", centroid="measured_taper", noise_variance_v2=2.0 * delta ** 2 / 12.0)
    fit2 = SM.analyze_sfcw_oscillation(res2, f_bracket_hz=(0.1, 0.4), t_ref_s=0.0)
    sig_a = fit2.fit.uncertainty.crb_std_amplitude_m
    assert fit2.uncertainty.estimator_status == "EVALUATED" and sig_a > 0.0
    assert abs(amp_err + lead) <= 10.0 * sig_a, (bits, amp_err, sig_a)
    # the MODEL amplitude sigma of the 4-parameter fit is the displacement noise std times sqrt(2 / N) (single sinusoid + constant, N >> 1): consistency of the reported quantities
    assert sig_a == pytest.approx(fit2.fit.noise_std_m * math.sqrt(2.0 / res2.displacement.n), rel=0.35)


def test_the_quantization_error_decreases_with_the_ADC_resolution_to_the_curvature_floor():
    """6 -> 16 bits: the maximum series error falls (6 bit: 4e-5 m, 10 bit: 5e-6, 16 bit: 2.3e-7 = the curvature floor 1.9e-7 + terms); monotone within a factor 2 of noise (EMPIRICAL)."""
    errs = []
    for bits in (6, 10, 16):
        _, _, res = run_sfcw("single", bits)
        errs.append(float(np.max(np.abs(np.asarray(res.displacement_m) - K.truth_at(np.asarray(res.t_s), R0, X_R, K.FM, PHI)))))
    assert errs[0] > 4.0 * errs[1] > 10.0 * errs[2] > 0.0 or (errs[0] > 2.0 * errs[1] and errs[1] > 2.0 * errs[2])
    assert errs[2] <= lead_amplitude_m(X_R, K.FM) * 2.0


def test_dithered_quantizer_is_white_enough_for_the_crb_type_model():
    """TPDF dither of 1 LSB decorrelates the quantization error: total per-channel variance = Delta^2/12 (quantizer) + Delta^2/6 (TPDF: two uniforms of width 1 LSB) = Delta^2/4, complex
    Delta^2/2. The amplitude and frequency errors (after the DERIVED curvature offset) are within 5 sigma of the MODEL CRB computed by dsp_motion from that declared variance."""
    run, specs, res0 = run_sfcw("single", 12, imp="dither")
    delta = run.record.delta_v["i"]
    res = SM.displacement_from_sfcw(run.record, K.lab_plan(), dc="none", centroid="measured_taper", noise_variance_v2=0.5 * delta ** 2)
    osc = SM.analyze_sfcw_oscillation(res, f_bracket_hz=(0.1, 0.4), t_ref_s=0.0)
    fit = osc.fit
    assert osc.uncertainty.estimator_status == "EVALUATED"
    lead = lead_amplitude_m(X_R, K.FM)
    sa, sf, sp = osc.uncertainty.crb_std_amplitude_m, osc.uncertainty.crb_std_f_hz, osc.uncertainty.crb_std_phase_rad
    assert abs(fit.amplitude_m - X_R + lead) <= 5.0 * sa, (fit.amplitude_m - X_R + lead, sa)
    assert abs(fit.f_hz - K.FM) <= 5.0 * sf + 1e-9 and abs(float(K.wrap(fit.phase_rad - PHI))) <= 5.0 * sp + 1.0e-4


def test_adc_impairments_do_not_move_the_recovered_motion_beyond_the_derived_bound():
    """E7 gain error (+2 % / -1 %), offset (3 / -2 mV), TPDF dither and a random DNL (0.2 LSB) per channel. DERIVED: a constant offset of the dwell values is a bin-0 component (the Hann
    window confines it to bins 0, +-1) and does not enter the line bin; the image of the gain imbalance sits at the mirror range; what remains is the conversion error, bounded per sample by
    Delta / 2 (quantization) + 1 LSB (TPDF peak) + max |INL| (the transfer curve of the test: oracle) -> the same asin bound with that error; the statement is the bound, not an equality."""
    run, specs, res = run_sfcw("single", 12, imp="impaired")
    cfg = adc.ADCConfig(12, 0.25)
    inl = max(float(np.max(np.abs(an_inl(cfg, 11)))), float(np.max(np.abs(an_inl(cfg, 12)))))
    delta = cfg.step_v
    e_max = (0.5 + 1.0 + inl) * delta
    zmin = float(np.min(np.abs(res.z_bin_v))) * 0.97
    bound = 2.0 * (res.wavelength_m / (4.0 * math.pi)) * math.asin(min(1.0, math.sqrt(2.0) * e_max / zmin)) + lead_amplitude_m(X_R, K.FM) + 1e-9
    err = float(np.max(np.abs(np.asarray(res.displacement_m) - K.truth_at(np.asarray(res.t_s), R0, X_R, K.FM, PHI))))
    assert err <= bound, (err, bound, inl)
    # offset immunity: the profile bin of the line carries no more than the quantization-level residual of the 3 mV / -2 mV offsets
    ideal = SM.displacement_from_sfcw(K.lab_run("single", bits=12)[0].record, K.lab_plan(), dc="none", centroid="measured_taper")
    assert abs(np.asarray(res.z_bin_v)[0]) > 0.0 and res.bin_index == ideal.bin_index
    assert err < 5.0 * 4.0e-6                                    # EMPIRICAL sanity: a few micrometres (observed 3.6e-6), 0.1 % of the amplitude
    assert res.input_certified is False


def an_inl(cfg, seed):
    from fmcwsim import adc_nonideal as an
    lin = an.static_linearity(an.transfer_random_dnl(cfg, 0.2, seed))
    return np.asarray(lin.inl_absolute_lsb)


# ============================================================================================================= second target / leakage
def predicted_leak_error(run, res, other, name="hann", main=0):
    """First-order prediction of the displacement error caused by the complex leakage D_n of the line `other` into the selected bin: arg(a_n + D_n) - arg(a_n) ~ Im(D_n / a_n); the
    series is -(lambda / 4 pi) (that - its mean). ORACLE: per-target analog dwell values of E5 and direct numpy summation of the profile bin. Returns (prediction, rho_max, second-order bound)."""
    zs = sweeps_of(run, res.sweep_numbers)
    m, M_ = res.bin_index, res.n_fft
    a = np.array([K.direct_bin(zs[main][n], m, M_, name) for n in range(zs.shape[1])])
    d = np.array([K.direct_bin(zs[other][n], m, M_, name) for n in range(zs.shape[1])])
    u = d / a
    ph = np.imag(u)
    pred = -(res.wavelength_m / (4.0 * math.pi)) * (ph - np.mean(ph))
    rho = float(np.max(np.abs(u)))
    second = (res.wavelength_m / (4.0 * math.pi)) * 2.0 * rho ** 2 / (1.0 - rho)
    return pred, rho, second


def taper_terms_sfcw(run, res, j, x_r, f, phi, r0):
    """DERIVED error series of a recovery with the default 'weights' centroid for the target j (oracle: the E5 per-target dwell amplitudes a_k, g = w a): the scale error
    rel x(t), rel = df (k_g - k_w) / f_w (x_hat = x f_g / f_w), and the time-axis error v(t) (t_true - t_applied), t_true = (k_g - k_w) T_step + df T_step sigma_g^2 / f_g (the g centroid and the
    quadratic-phase shift of g) and t_applied = the result's own time_correction_s (the weights-only sigma_w^2 / f_w)."""
    zs = sweeps_of(run, res.sweep_numbers)[j]
    a = np.mean(np.abs(zs), axis=0)
    kg, kw = K.centroid_np("hann", 100, a), K.centroid_np("hann", 100)
    f_w, f_g = K.LAB_F0 + kw * K.LAB_DF, K.LAB_F0 + kg * K.LAB_DF
    t_true = (kg - kw) * K.LAB_T + K.LAB_DF * K.LAB_T * sigma_g2_steps(100, "hann", a) / f_g
    t_app = float(res.time_correction_s)
    tr = K.retarded_time(K.sin_range(r0, x_r, f, phi), np.asarray(res.t_s))
    xs = K.sin_range(r0, x_r, f, phi)(tr)
    xs = xs - np.mean(xs)
    vs = 2.0 * math.pi * f * x_r * np.cos(2.0 * math.pi * f * tr + phi)
    return K.LAB_DF * (kg - kw) / f_w * xs + vs * (t_true - t_app)


def test_second_static_line_hann_leakage_is_predicted_by_the_first_order_model():
    """A STATIC line 2.5 cells away (a Hann sidelobe): its leakage D into the selected bin is a complex CONSTANT that the small arc of the laboratory case cannot identify (dc='none' is the
    declared hypothesis). 16-bit ADC (quantization negligible). The error series equals the first-order prediction -(lambda / 4 pi) Im(D / a_n) (oracle: E5 per-target dwell values, numpy
    direct summation) + the DERIVED taper terms of the clean target (`taper_terms_sfcw`: the default 'weights' centroid; a measured taper would be contaminated by the second line at first
    order) up to the DERIVED residual: second order in |D/a| (|arg(1 + u) - Im u| <= |u|^2 / (1 - |u|), two such terms), the curvature floor, the quantization bound and the time-correction
    residual."""
    run, specs, res = run_sfcw("static2", 16, centroid="weights")
    pred, rho, second = predicted_leak_error(run, res, 1)
    tap = taper_terms_sfcw(run, res, 0, X_R, K.FM, PHI, R0)
    err = np.asarray(res.displacement_m) - K.truth_at(np.asarray(res.t_s), R0, X_R, K.FM, PHI)
    quant = K.quant_phase_bound_m(run.record.delta_v["i"], float(np.min(np.abs(res.z_bin_v))), res.wavelength_m)
    other = lead_amplitude_m(X_R, K.FM) + 2.0 * 3.0e-7 + 1e-9
    resid = float(np.max(np.abs(err - (pred - np.mean(pred)) - tap)))
    assert resid <= second + quant + other, (resid, second, quant, other)
    assert float(np.max(np.abs(pred))) > 4.0e-6                # the leakage is a REAL effect here (> 4 um: 20 x the curvature floor 1.9e-7 m)
    assert resid <= 0.25 * float(np.max(np.abs(pred)))          # and the first-order model EXPLAINS at least 75 % of it (EMPIRICAL; observed >= 90 %)
    assert float(np.max(np.abs(err - tap))) > 0.5 * float(np.max(np.abs(pred)))          # control: without the leakage term the error would NOT be explained
    assert 0.002 < rho < 0.1                                  # the Hann sidelobe at 2.5 cells x the amplitude ratio (E5 amplitudes): informative, below the 0.1 first-order domain
    assert float(np.max(np.abs(err))) <= 2.0 * (res.wavelength_m / (4.0 * math.pi)) * math.asin(rho) + quant + other + float(np.max(np.abs(tap)))      # the worst-case phase bound asin(rho)
    assert res.straddle_status == "WITHIN_MAINLOBE" and abs(res.bin_range_m - R0) < 0.5 * K.LAB_CELL


def test_second_oscillating_line_is_recovered_and_its_leakage_predicted():
    """Two oscillating targets (1.5 m / 3 mm / 0.2 Hz and 2.24 m / 2 mm / 0.35 Hz, 2.5 cells apart; 16 bit): the line in the strongest bin gets the first-order prediction of the
    leakage of the other (time-varying D_n) + its derived taper terms; the second line, selected by its DECLARED range, is recovered with its own frequency and amplitude, its error
    predicted the same way (the leakage of the 3 mm line onto it)."""
    run, specs, res1 = run_sfcw("osc2", 16, centroid="weights")
    pred, rho, second = predicted_leak_error(run, res1, 1)
    tap = taper_terms_sfcw(run, res1, 0, X_R, K.FM, PHI, R0)
    err = np.asarray(res1.displacement_m) - K.truth_at(np.asarray(res1.t_s), R0, X_R, K.FM, PHI)
    quant = K.quant_phase_bound_m(run.record.delta_v["i"], float(np.min(np.abs(res1.z_bin_v))), res1.wavelength_m)
    rest = lead_amplitude_m(X_R, K.FM) + 2.0 * 3.0e-7 + 1e-9
    resid = float(np.max(np.abs(err - (pred - np.mean(pred)) - tap)))
    assert resid <= second + quant + rest, (resid, second, quant, rest)
    assert resid <= 0.25 * float(np.max(np.abs(pred))) and float(np.max(np.abs(pred))) > 4.0e-6 and res1.bin_index == 5
    # the second line, declared range (not the strongest bin): its OWN oscillation (0.35 Hz, 2 mm)
    r2 = 1.5 + 2.5 * K.LAB_CELL
    res2 = SM.displacement_from_sfcw(run.record, K.lab_plan(), dc="none", centroid="weights", range_m=r2)
    assert res2.bin_index != res1.bin_index and "DECLARED range_m" in res2.bin_selection and abs(res2.bin_range_m - r2) <= 0.5 * K.LAB_CELL + 1e-12
    pred2, rho2, second2 = predicted_leak_error(run, res2, 0, main=1)
    tap2 = taper_terms_sfcw(run, res2, 1, 2.0e-3, 0.35, 0.3, r2)
    err2 = np.asarray(res2.displacement_m) - K.truth_at(np.asarray(res2.t_s), r2, 2.0e-3, 0.35, 0.3)
    quant2 = K.quant_phase_bound_m(run.record.delta_v["i"], float(np.min(np.abs(res2.z_bin_v))), res2.wavelength_m)
    resid2 = float(np.max(np.abs(err2 - (pred2 - np.mean(pred2)) - tap2)))
    assert resid2 <= second2 + quant2 + lead_amplitude_m(2.0e-3, 0.35) + 2.0 * 3.0e-7 + 1e-9, (resid2, second2)
    assert resid2 <= 0.25 * float(np.max(np.abs(pred2)))
    fit2 = SM.analyze_sfcw_oscillation(res2, f_bracket_hz=(0.25, 0.5), t_ref_s=0.0).fit
    assert abs(fit2.f_hz - 0.35) <= 5.0e-4 and rho2 < 0.1 and abs(fit2.amplitude_m - 2.0e-3) <= float(np.max(np.abs(pred2))) + float(np.max(np.abs(tap2))) + quant2 + 1e-8

# ========================================================================================================== conditions and observation
def test_short_record_is_flagged_insufficient_and_the_crb_is_not_evaluated():
    """12.5 s = 2.5 periods (250 sweeps): the fit is returned but flagged INSUFFICIENT_OBSERVATION (< 3 periods, dsp_motion policy) and the CRB-type values are NOT_EVALUATED."""
    run, specs, res = run_sfcw("single", 12, n=25000)
    osc = SM.analyze_sfcw_oscillation(res, f_bracket_hz=(0.1, 0.4), t_ref_s=0.0, noise_std_m=1.0e-6)
    assert res.n_sweeps_used == 249 and osc.fit.status == "INSUFFICIENT_OBSERVATION" and osc.conditions.periods_status == "INSUFFICIENT"
    assert osc.uncertainty.estimator_status == "NOT_EVALUATED"
    assert abs(osc.fit.f_hz - K.FM) < 0.01 * K.FM                                # the noise-free record still gives f to 1 %: resolution 1/T_obs = 0.08 Hz


def test_the_observation_conditions_use_the_sweep_interval_and_the_effective_wavelength(single):
    run, specs, res = single
    osc = SM.analyze_sfcw_oscillation(res, f_bracket_hz=(0.1, 0.4), t_ref_s=0.0)
    c = osc.conditions
    assert c.dt_s == pytest.approx(K.LAB_SWEEP, rel=1e-12) and c.wavelength_m == pytest.approx(res.wavelength_m, rel=1e-14)
    assert c.speed_limit_mps == pytest.approx(res.wavelength_m / (4.0 * K.LAB_SWEEP), rel=1e-12) and c.unwrap_status == "OK"
    assert c.max_phase_step_rad == pytest.approx(4.0 * math.pi / res.wavelength_m * 2.0 * X_R * math.sin(math.pi * K.FM * K.LAB_SWEEP), rel=2e-3)
    assert c.samples_per_period == pytest.approx(100.0, rel=1e-5) and c.sampling_status == "OK"


def synthetic_record(r_fn, n_sweeps, idle_samples=0, poison=0.0, fs=2000.0, n_steps=8, df=500.0, f0=1000.0, c=1000.0, t_step=2.0e-3):
    """Closed-form I/Q record (plain array): dwell value exp(-j 4 pi f_k R(t) / c) at 4 samples per dwell (u = 0.25, 0.75, 1.25, 1.75 ms), `idle_samples` junk samples after every sweep."""
    per = n_steps * 4 + idle_samples
    n = n_sweeps * per
    t = 0.25e-3 + np.arange(n) / fs
    z = np.zeros(n, dtype=complex)
    for s in range(n_sweeps):
        for k in range(n_steps):
            for q in range(4):
                i = s * per + k * 4 + q
                z[i] = np.exp(-4j * math.pi * (f0 + k * df) * r_fn(t[i]) / c)
        if idle_samples:
            z[s * per + n_steps * 4: (s + 1) * per] = poison
    return R.from_arrays(z, fs, 0.25e-3), t


def test_idle_time_between_sweeps_is_excluded_and_the_sweep_interval_includes_it():
    """idle_s declared: the sweep interval is N T_step + idle; the idle samples (junk, 1e6 V) are never used; the recovered series equals the closed-form quasi-static displacement
    (oracle: sin) with the DERIVED curvature / time terms; and the same record WITHOUT the idle samples declared (idle_s = 0) REFUSES or is wrong in a reported way."""
    r_fn = lambda t: 0.4 + 0.02 * np.sin(2.0 * math.pi * 2.0 * np.asarray(t))                       # noqa: E731
    rec_idle, t = synthetic_record(r_fn, 60, idle_samples=8, poison=1.0e6)
    plan = SF.SfcwPlan(1000.0, 500.0, 8, 2.0e-3, "coherent", 1.0e-3, 0.45, 1000.0, min_samples_per_dwell=1)
    res = SM.displacement_from_sfcw(rec_idle, plan, window="hann", n_fft=64, dc="none", idle_s=4.0e-3, time_correction=True)
    assert res.sweep_interval_s == pytest.approx(0.020, rel=1e-12) and res.n_sweeps_used == 60 and res.idle_s == 4.0e-3
    assert np.max(np.abs(res.z_bin_v)) < 10.0                                                      # no junk sample entered a bin
    assert np.all(np.diff(np.asarray(res.t_s)) == pytest.approx(0.020, rel=1e-12))
    x = np.asarray(res.displacement_m)
    tr = r_fn(np.asarray(res.t_s))
    tr = tr - tr.mean()
    lam = res.wavelength_m
    # DERIVED terms of this noise-free closed-form scene (instantaneous R, no retardation): curvature, off-bin residual of the time correction, second-order in the phase average
    sig_t2 = sigma_g2_steps(8) * (2.0e-3) ** 2
    lead = 0.5 * 0.02 * (2 * math.pi * 2.0) ** 2 * sig_t2
    dt = 500.0 * 2.0e-3 * sigma_g2_steps(8) / (1000.0 + 4.0 * 500.0)
    off_cells = (abs(res.bin_range_m - 0.4) + 0.02) / (1000.0 / (2 * 8 * 500.0))
    t_res = 2.0 * math.pi * 2.0 * 0.02 * dt * offbin_loss(64, off_cells, n=8)             # v_pk dt x the off-bin loss of the first-order time correction (independent re-derivation)
    assert float(np.max(np.abs(x - tr))) <= lead + t_res + 1.0e-9, (np.max(np.abs(x - tr)), lead, t_res)
    assert float(np.max(np.abs(x - tr))) >= 0.3 * lead                                      # the curvature term is the real error scale (not a loose cover)
    assert res.t_obs_s == pytest.approx(60 * 0.020, rel=1e-12)
    # idle not declared: the plan's dwell lattice no longer matches the record: the processor does not guess (a sweep interval 16 ms instead of 20 ms drifts against the record)
    with pytest.raises(SM.SfcwMotionRefusal) as e:
        SM.displacement_from_sfcw(rec_idle, plan, window="hann", n_fft=64, dc="none", idle_s=0.0)
    assert e.value.parameter == "step_margin"                       # the junk-contaminated, mis-timed bins have phase steps near pi: the unwrap margin refuses, nothing is returned silently


def test_unwrap_ambiguity_is_refused_and_flaggable():
    """A record whose true sweep-to-sweep phase step exceeds the unwrap margin: |v| T_sweep > lambda_eff / 4. Scaled scene: lambda_eff = 0.333 m, T_sweep = 16 ms: v_max = 5.2 m/s; the
    closed-form target oscillates at 9 Hz with 0.16 m (v_pk = 9.0 m/s). The default REFUSES with parameter 'step_margin'; on_ambiguous='flag' returns the result flagged."""
    r_fn = lambda t: 0.4 + 0.1 * np.sin(2.0 * math.pi * 9.0 * np.asarray(t))                       # noqa: E731
    rec, t = synthetic_record(r_fn, 80)
    plan = SF.SfcwPlan(1000.0, 500.0, 8, 2.0e-3, "coherent", 1.0e-3, 0.45, 1000.0, min_samples_per_dwell=1)
    with pytest.raises(SM.SfcwMotionRefusal) as e:
        SM.displacement_from_sfcw(rec, plan, window="hann", n_fft=64, dc="none")
    assert e.value.parameter == "step_margin"
    res = SM.displacement_from_sfcw(rec, plan, window="hann", n_fft=64, dc="none", on_ambiguous="flag", search_range_m=(0.2, 0.45))
    assert res.displacement.ambiguity_status == "AMBIGUOUS_STEPS_FLAGGED"


def test_declared_speed_bound_above_the_unwrap_limit_is_refused():
    run, specs, res = run_sfcw("single", 12, n=10000)
    lim = res.displacement.speed_limit_mps
    with pytest.raises(SM.SfcwMotionRefusal) as e:
        SM.displacement_from_sfcw(run.record, K.lab_plan(), dc="none", declared_max_speed_mps=1.01 * lim)
    assert e.value.parameter == "declared_max_speed_mps"
    ok = SM.displacement_from_sfcw(run.record, K.lab_plan(), dc="none", declared_max_speed_mps=0.5 * lim)
    assert ok.displacement.unwrap.declared_speed_status == "SATISFIED"


# ===================================================================================================================== refusals
def test_refusals_are_named():
    run, specs, res = run_sfcw("single", 12, n=10000)
    rec, plan = run.record, K.lab_plan()
    cases = [(dict(record=R.from_arrays(np.asarray(rec.samples).real, K.LAB_FS, K.LAB_T0), plan=plan), "record"),                # REAL record
             (dict(record=rec, plan="plan"), "plan"), (dict(record=np.asarray(rec.samples), plan=plan), "record"),
             (dict(record=rec, plan=plan, window="kaiser"), "window"), (dict(record=rec, plan=plan, centroid="x"), "centroid"),
             (dict(record=rec, plan=plan, idle_s=-1.0), "idle_s"), (dict(record=rec, plan=plan, n_fft=50), "n_fft"), (dict(record=rec, plan=plan, time_correction=1), "time_correction"),
             (dict(record=rec, plan=plan, bin_index=5, range_m=1.5), "bin_index"), (dict(record=rec, plan=plan, bin_index=1000), "bin_index"),
             (dict(record=rec, plan=plan, range_m=100.0), "range_m"), (dict(record=rec, plan=plan, search_range_m=(5.0, 1.0)), "search_range_m"),
             (dict(record=rec, plan=plan, dc="auto"), "dc"), (dict(record=rec, plan=plan, noise_variance_v2=-1.0), "noise_variance_v2"),
             (dict(record=rec, plan=plan, on_ambiguous="x"), "on_ambiguous")]
    for kw, param in cases:
        with pytest.raises(SM.SfcwMotionRefusal) as e:
            SM.displacement_from_sfcw(dc=kw.pop("dc", "none"), **kw)
        assert e.value.parameter == param, (param, e.value)
    with pytest.raises(SM.SfcwMotionRefusal) as e:                                           # the REAL-record refusal is this module's own, with the reason for the SIGNED displacement
        SM.displacement_from_sfcw(R.from_arrays(np.asarray(rec.samples).real, K.LAB_FS, K.LAB_T0), plan, dc="none")
    assert e.value.parameter == "record" and "signed displacement" in str(e.value) and "conjugate-symmetric" in str(e.value)
    # the circle fit REFUSES the small arc of the laboratory case, with the dsp_motion parameter name
    with pytest.raises(SM.SfcwMotionRefusal) as e:
        SM.displacement_from_sfcw(rec, plan)                      # default dc = 'fit'
    assert e.value.parameter in ("dc", "identifiability")
    # a plan that does not match the record: wrong dwell time -> some dwell holds no sample -> incomplete sweeps -> REFUSED, never filled
    bad = dataclasses.replace(plan, t_step_s=0.4e-3, settle_s=1.0e-6)                       # 0.4 ms dwells against 0.5 ms sample spacing: every fifth dwell holds no sample
    with pytest.raises(SM.SfcwMotionRefusal) as e:
        SM.displacement_from_sfcw(rec, bad, dc="none")
    assert e.value.parameter == "sweeps"
    worse = dataclasses.replace(plan, t_step_s=0.55e-3, settle_s=1.0e-6)                    # 0.55 ms dwells: every dwell has samples but they belong to the wrong frequency step: the phases are garbage
    with pytest.raises(SM.SfcwMotionRefusal) as e:                                          # and the explicit unwrap refuses (it is the margin check that catches it, never a silent result)
        SM.displacement_from_sfcw(rec, worse, dc="none")
    assert e.value.parameter == "step_margin"
    # fewer than 8 complete sweeps
    short = K.lab_run("single", n=800)[0].record                                     # 8 sweeps, the first one partial: 7 complete sweeps (< 8)
    with pytest.raises(SM.SfcwMotionRefusal) as e:
        SM.displacement_from_sfcw(short, plan, dc="none")
    assert e.value.parameter == "sweeps"


def test_truth_and_simulation_objects_never_reach_the_estimator():
    run, specs, res = run_sfcw("single", 12, n=10000)
    plan = K.lab_plan()
    for bad in (specs[0], specs[0].trajectory, run.mixer, run, run.mixer.channels(), np.asarray(run.record.samples)):
        with pytest.raises(SM.SfcwMotionRefusal) as e:
            SM.displacement_from_sfcw(bad, plan, dc="none")
        assert e.value.parameter == "record", type(bad)
    with pytest.raises(SM.SfcwMotionRefusal) as e:
        SM.analyze_sfcw_oscillation(res.displacement)
    assert e.value.parameter == "result"
    with pytest.raises(SM.SfcwMotionRefusal) as e:
        SM.analyze_sfcw_oscillation(specs[0])
    assert e.value.parameter == "result"


def test_the_estimate_does_not_depend_on_the_ground_truth_or_the_adc_reference():
    """Bit-identical estimates when the pre-quantization reference `x_ref_v` (never an estimator input) is altered or removed, when the record is rebuilt from the bare arrays (no ADC
    information) and when the run is repeated WITH the ground truth object created after the estimates (E9 with_truth=True)."""
    run, specs, res = run_sfcw("single", 12, n=10000)
    rec = run.record
    plan = K.lab_plan()
    alt = dataclasses.replace(rec, x_ref_v=MappingProxyType({k: v + 1.0 for k, v in rec.x_ref_v.items()}))
    gone = dataclasses.replace(rec, x_ref_v=MappingProxyType({}))
    bare = R.from_arrays(np.asarray(rec.samples), rec.fs, rec.t_s[0])
    ref = np.asarray(res.displacement_m)
    for r in (alt, gone, bare):
        out = SM.displacement_from_sfcw(r, plan, dc="none", centroid="measured_taper")
        assert np.array_equal(np.asarray(out.displacement_m), ref) and np.array_equal(np.asarray(out.z_bin_v), np.asarray(res.z_bin_v)) and np.array_equal(np.asarray(out.t_s), np.asarray(res.t_s))
    assert bare.input_certified is False and bare.delta_v == {}
    cfg = K.sfcw_scene(list(specs), K.LAB_W, "coherent")
    sc = ec.Scenario(cfg, K.LAB_FS, 10000, K.LAB_T0, "b3_truth", None, None, ec.ADCSpec(K.LAB_ADC), (), masked_policy="refuse")
    with_truth = ec.run(sc, with_truth=True)
    assert with_truth.truth is not None and np.array_equal(np.asarray(with_truth.record.samples), np.asarray(rec.samples))
    out = SM.displacement_from_sfcw(with_truth.record, plan, dc="none", centroid="measured_taper")
    assert np.array_equal(np.asarray(out.displacement_m), ref)


def test_gapped_interior_sweeps_are_refused_and_edge_sweeps_are_dropped_and_counted():
    run, specs, res = run_sfcw("single", 12, n=10000)
    rec = run.record
    plan = K.lab_plan()
    base = SM.displacement_from_sfcw(rec, plan, dc="none")
    # a record starting in the middle of sweep 0 and ending in the middle of sweep 99: the two partial sweeps are dropped and counted
    cut = dataclasses.replace(rec, samples=rec.samples[37:9963], t_s=rec.t_s[37:9963], N=9926, T_obs=9926 / rec.fs, bin_spacing=rec.fs / 9926, valid=rec.valid[37:9963],
                              codes=MappingProxyType({k: v[37:9963] for k, v in rec.codes.items()}), saturated=MappingProxyType({k: v[37:9963] for k, v in rec.saturated.items()}))
    out = SM.displacement_from_sfcw(cut, plan, dc="none")
    assert out.n_sweeps_dropped_leading == 1 and out.n_sweeps_dropped_trailing == 1 and out.n_sweeps_used == base.n_sweeps_used - 1
    # a saturated sample inside an INTERIOR sweep: that sweep is unusable and the series would be non-uniform: REFUSED, not interpolated
    sat = {k: np.array(v, copy=True) for k, v in rec.saturated.items()}
    sat["i"][3050] = True
    bad = dataclasses.replace(rec, saturated=MappingProxyType(sat))
    with pytest.raises(SM.SfcwMotionRefusal) as e:
        SM.displacement_from_sfcw(bad, plan, dc="none")
    assert e.value.parameter == "sweeps" and "INSIDE" in str(e.value)
    # a saturated sample in the LAST sweep: dropped as an edge sweep and counted
    sat2 = {k: np.array(v, copy=True) for k, v in rec.saturated.items()}
    sat2["i"][9950] = True
    edge = SM.displacement_from_sfcw(dataclasses.replace(rec, saturated=MappingProxyType(sat2)), plan, dc="none")
    assert edge.n_sweeps_dropped_trailing >= 1 and edge.n_sweeps_used == base.n_sweeps_used - 1


def test_warm_up_dwells_are_excluded_by_the_record_flag_and_never_filled():
    run, specs, res = run_sfcw("single", 12, n=10000)
    rec = run.record
    st = dataclasses.replace(rec.input_status, n_warm_up=550)                                       # the first 550 samples (5.5 sweeps) are warm-up (declared by the record)
    out = SM.displacement_from_sfcw(dataclasses.replace(rec, input_status=st), K.lab_plan(), dc="none")
    assert out.n_sweeps_dropped_leading == 6 and out.sweep_numbers[0] == 6                           # sweeps 0 ... 5 hold a warm-up dwell
    base = SM.displacement_from_sfcw(rec, K.lab_plan(), dc="none")
    assert np.array_equal(np.asarray(out.z_bin_v), np.asarray(base.z_bin_v)[5:])                    # the remaining sweeps are the same bin values (nothing filled, nothing changed)


def test_sweep_axis_is_uniform_and_the_bin_series_is_the_profile_bin(single):
    run, specs, res = single
    t = np.asarray(res.t_s)
    assert np.max(np.abs(np.diff(t) - K.LAB_SWEEP)) <= 64 * EPS * float(np.max(np.abs(t)))
    # the bin series IS the profile bin of every sweep (dsp_sfcw.range_profile of the sweep): spot check against a direct call on a one-sweep sub-record
    n = int(res.sweep_numbers[100])
    rec = run.record
    i0, i1 = n * 100 - 2, n * 100 + 102
    sub = dataclasses.replace(rec, samples=rec.samples[i0:i1], t_s=rec.t_s[i0:i1], N=i1 - i0, T_obs=(i1 - i0) / rec.fs, bin_spacing=rec.fs / (i1 - i0), valid=rec.valid[i0:i1],
                              codes=MappingProxyType({k: v[i0:i1] for k, v in rec.codes.items()}), saturated=MappingProxyType({k: v[i0:i1] for k, v in rec.saturated.items()}),
                              x_ref_v=MappingProxyType({}))
    plan_n = dataclasses.replace(K.lab_plan(), t_origin_s=n * K.LAB_SWEEP)
    prof = SF.range_profile(sub, plan_n, window="hann", combine="sweep_index", sweep_index=0)
    assert np.array_equal(np.asarray(res.z_bin_v)[100], np.asarray(prof.profile)[res.bin_index])


# ============================================================================================================= scenes: intra-sweep motion
def test_fast_target_is_flagged_as_large_intra_sweep_motion_and_range_migration():
    """Scaled scene, 5 Hz, x_r = 4 cm: v_pk = 1.26 m/s: the DERIVED coupling bias v T_step f_w / df = 15 mm exceeds 0.1 cell (12.5 mm): intra_sweep_status LARGE with a warning; 1 Hz with x_r = 0.1 m
    (excursion 0.2 m > the 0.125 m cell): MIGRATES."""
    import test_ext_b3_scaled as S
    run, res = S.scaled_result(f_m=5.0, x_r=0.04, n_sweeps=170, time_correction=True, on_ambiguous="flag")
    v_pk = 2.0 * math.pi * 5.0 * 0.04
    bias = v_pk * S.T_STEP * (S.F0 + 4.0 * S.DF) / S.DF
    assert bias > 0.1 * res.resolution_cell_m and res.intra_sweep_status == "LARGE" and any("intra-sweep motion is LARGE" in w for w in res.warnings)
    assert res.coupling_bias_max_m == pytest.approx(bias, rel=0.1)
    run2, res2 = S.scaled_result(f_m=1.0, x_r=0.1, n_sweeps=130, time_correction=True)
    assert res2.migration_status == "MIGRATES" and res2.excursion_over_cell > 1.0 and any("range migration" in w for w in res2.warnings)




# ===================================================================================================== bin location indicators, noise mapping
def test_bin_outside_the_main_lobe_and_near_dc_are_flagged():
    """A DECLARED bin 3 cells from the line is outside the Hann main lobe (first null 2 cells): the real kernel K < 0 there and the phase law no longer holds (a pi flip), the straddle
    indicator says OUTSIDE_MAINLOBE with a warning; bin 1 is within the DC main lobe (static offsets and leakage are indistinguishable from a line)."""
    run, specs, res = run_sfcw("single", 12, n=10000)
    plan = K.lab_plan()
    off = SM.displacement_from_sfcw(run.record, plan, dc="none", bin_index=res.bin_index + 3)
    assert off.straddle_status == "OUTSIDE_MAINLOBE" and off.straddle_cells == pytest.approx(res.straddle_cells - 3.0, abs=1e-6)       # the same line, the bin moved by 3 cells (n_fft = N: 1 bin = 1 cell)
    assert any("outside the main lobe edge" in w for w in off.warnings) and "DECLARED bin_index" in off.bin_selection and off.mainlobe_edge_cells == pytest.approx(2.0, abs=0.05)
    assert res.straddle_status == "WITHIN_MAINLOBE" and not any("outside the main lobe edge" in w for w in res.warnings)
    dc = SM.displacement_from_sfcw(run.record, plan, dc="none", bin_index=1)
    assert dc.near_dc_guard is True and any("DC main lobe" in w for w in dc.warnings) and res.near_dc_guard is False
    assert off.selected_is_local_maximum is False and any("not a local maximum" in w for w in off.warnings)


def test_noise_variance_is_mapped_to_the_bin_value_by_the_window_and_the_dwell_averaging():
    """The declared per-sample complex variance V (V^2) becomes v_bin = V sum(w^2) / (n_d (sum w)^2) for independent samples averaged over the n_d samples of a dwell (EXACT for white
    noise), then sigma_x = (lambda / 4 pi) sqrt(1 / (2 SNR)), SNR = median|z|^2 / v_bin (dsp_phase MODEL): oracle in numpy, lab scene (n_d = 1) and the scaled scene (n_d = 2)."""
    V = 4.0e-8
    run, specs, res0 = run_sfcw("single", 12, n=10000)
    r1 = SM.displacement_from_sfcw(run.record, K.lab_plan(), dc="none", noise_variance_v2=V)
    w = K.np_window("hann", 100)
    v_bin = V * float(np.sum(w ** 2)) / float(np.sum(w)) ** 2
    amp = float(np.median(np.abs(np.asarray(r1.z_bin_v))))
    want = r1.wavelength_m / (4.0 * math.pi) * math.sqrt(1.0 / (2.0 * amp ** 2 / v_bin))
    assert r1.dwell_samples_min == 1 and r1.displacement.displacement_noise_std_m == pytest.approx(want, rel=1e-9)
    import test_ext_b3_scaled as S
    run2, res2 = S.scaled_result(noise_variance_v2=V)
    w8 = K.np_window("hann", 8)
    v8 = V / 2.0 * float(np.sum(w8 ** 2)) / float(np.sum(w8)) ** 2                          # n_d = 2 samples per dwell window (u = 1.25, 1.75 ms)
    amp2 = float(np.median(np.abs(np.asarray(res2.z_bin_v))))
    want2 = res2.wavelength_m / (4.0 * math.pi) * math.sqrt(1.0 / (2.0 * amp2 ** 2 / v8))
    assert res2.dwell_samples_min == res2.dwell_samples_max == 2 and res2.displacement.displacement_noise_std_m == pytest.approx(want2, rel=1e-9)
    # without a declared variance and without Stage 7.3 information the model is NOT_EVALUATED (never a silent default)
    assert res0.displacement.noise_status == "NOT_EVALUATED" and any("noise variance unknown" in w_ for w_ in res0.warnings)
