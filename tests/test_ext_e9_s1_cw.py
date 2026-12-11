"""E9 scenario S1 -- laboratory-class CW I/Q chain: 0.2 Hz oscillating target -> mixer (+ seeded noise) -> IF chain (DC-coupled LPF, and AC-coupling HPF + LPF)
-> 12-bit ADC (ideal and with jitter / offset / gain error / DNL-INL / dither) -> E8c recovery of displacement, frequency, amplitude and spectrum.

Observation: 5 periods of the 0.2 Hz motion (T_obs = 25 s, resolution 1 / T_obs = 0.04 Hz) at f_s = 40 Hz (200 samples per period; the phase step
4 pi x_r / lambda 2 pi f_m / f_s = 0.0038 rad << pi). Carrier 2.4 GHz-class (lambda = 0.1249 m), x_r = 3 mm (beta = 0.30 rad): EXAMPLES; only f_m = 0.2 Hz is
the researcher's case.

ORACLE (independent of ext_chain, ext_mixer, ext_if, dsp_motion): the closed-form steady-state response of the chain to the Jacobi-Anger input
z = a exp(-j beta sin(2 pi f_m t + phi)) (scipy.special.jv lines times the chain transfer function of scipy's own analog designs), the displacement chain
x = -(lambda / 4 pi)(unwrap arg z - mean) written out with numpy, and an independent least-squares sinusoid fit. The ground truth (the trajectory of the
scene) enters only to BUILD the oracle and after the estimates.
"""
import dataclasses
import math

import numpy as np
import pytest

import test_ext_e9_common as K
from fmcwsim import adc
from fmcwsim import adc_nonideal as an
from fmcwsim import dsp_motion as M
from fmcwsim import ext_chain as ec
from fmcwsim import ext_if as ei
from fmcwsim import if_cascade as cas
from fmcwsim import if_filter as flt

EPS = K.EPS
KEY_THROUGH = "displacement_max_abs_m_vs_truth_through_chain_at_f_m"
BR = (0.15, 0.25)


def dsp_disp(**kw):
    p = dict(wavelength_m=K.LAM, dc="none", fit_bracket_hz=BR, t_ref_s=0.0)
    p.update(kw)
    return (ec.DSPStep("disp", "cw_displacement", p),)


def dsp_side(**kw):
    p = dict(wavelength_m=K.LAM, f_bracket_hz=BR, t_ref_s=0.0)
    p.update(kw)
    return (ec.DSPStep("side", "cw_sidebands", p),)


@pytest.fixture(scope="module")
def clean_dc():
    """DC-coupled LPF chain, ideal 12-bit ADC, noise-free."""
    return ec.run(K.lab(K.ifs(K.LP1), ec.ADCSpec(K.ADC_DC), dsp_disp() + dsp_side(), name="s1a"))


def oracle_x(run_, chain):
    a = K.a_of(run_)
    t = np.asarray(run_.t_s)
    z = K.ja_record(t, a, K.BETA, K.F_M, K.PHI_M, chain)
    return a, z, K.x_from_z(z)


# ======================================================================================================= S1-A noise-free, DC-coupled
def test_the_run_exposes_every_intermediate_and_its_own_support_matrix(clean_dc):
    r = clean_dc
    names = [s.stage for s in r.stages]
    assert names[:9] == ["generator", "tx", "antenna", "echoes", "noise", "mixer", "if", "adc", "record"] and "dsp:disp" in names and "dsp:side" in names
    assert r.status("if").status == "EVALUATED" and r.status("noise").status == "NOT_REQUESTED" and r.status("generator").status == "NOT_REQUESTED"
    assert r.status("mixer").status == "EVALUATED" and "bound_status" in r.status("mixer").detail
    assert r.certified is False and any("oscillating row" in x for x in r.certification_reasons)
    assert r.echoes.stage3.amplitudes.shape == (1, 1000) and r.mixer.z_signal_v.shape == (1000,) and r.if_.architecture == "iq"
    assert r.record.is_iq and r.record.N == 1000 and r.record.fs == 40.0 and not r.record.input_certified
    assert r.eirp_w == pytest.approx(r.echoes.stage3.eirp_w, rel=0) and r.tx_frequency_hz.shape == (1000,)
    assert r.if_.bound_status == "DERIVED_CONDITIONAL" and r.label == "SYNTHETIC"
    assert r.truth is not None and r.truth.role.startswith("GROUND TRUTH") and r.truth.nominal.displacement_m.shape == (1, 1000)
    assert "support matrix of this run" in r.report() and "certified: False" in r.report()


def test_observation_conditions_are_met_and_stated(clean_dc):
    fit = clean_dc.dsp["disp"].results["fit"]
    assert fit.periods == pytest.approx(5.0, abs=1e-3) and fit.periods >= 4.0                       # >= 4 periods
    assert fit.conditions.periods_status == "MARGINAL" or fit.conditions.periods_status == "ADEQUATE"
    assert fit.conditions.sampling_status == "OK" and fit.conditions.unwrap_status == "OK"
    assert fit.frequency_resolution_hz == pytest.approx(1.0 / 25.0, rel=1e-12)
    d = clean_dc.dsp["disp"].results["displacement"]
    assert d.ambiguity_status == "OBSERVED_STEPS_BELOW_LIMIT" and d.speed_ratio < 0.01              # |v|max T_s << lambda / 4
    assert "periods" in d.conditions and "T_obs" in d.conditions


def test_noise_free_dc_coupled_displacement_equals_the_chain_oracle_to_the_derived_quantization_bound(clean_dc):
    r = clean_dc
    a, z_or, x_or = oracle_x(r, K.LP1)
    d = r.dsp["disp"].results["displacement"]
    delta = K.ADC_DC.step_v
    b_chain = float(np.nanmax(r.if_.output_error_bound_v["I"]))                                      # declared analog bound (DERIVED_CONDITIONAL)
    zmin = float(np.min(np.abs(z_or)))
    # DERIVED: |z_hat - z_or| <= Delta/sqrt(2) (quantizer) + sqrt(2) b_chain (two channels), so |phase error| <= asin(eps / |z|min) and |x error| <= lambda/(4 pi) that;
    # the series have their own mean removed (twice the bound at most)
    eps_v = K.quant_vec_bound(delta) + math.sqrt(2.0) * b_chain
    bound = 2.0 * K.LAM / (4.0 * math.pi) * math.asin(eps_v / zmin)
    err = np.max(np.abs(d.displacement_m - x_or))
    assert err <= bound, (err, bound)
    assert err > 0.0 and bound < 5e-4 * K.X_R * 10             # the bound is informative (small against the 3 mm motion); the error is not trivially zero
    # a different chain (no LPF) would NOT match: the oracle discriminates (LPF phase lag 16 degrees at 0.2 Hz = 0.8 mm)
    _, _, x_nolpf = oracle_x(r, None)
    assert np.max(np.abs(d.displacement_m - x_nolpf)) > 50.0 * bound


def test_noise_free_recovery_of_frequency_amplitude_and_spectrum_against_the_oracle_and_the_truth(clean_dc):
    r = clean_dc
    a, z_or, x_or = oracle_x(r, K.LP1)
    res = r.dsp["disp"].results
    fit, spec = res["fit"], res["spectrum"]
    t = np.asarray(r.t_s)
    a_or, phi_or, _ = K.ls_sinusoid(x_or, t, K.F_M)
    delta = K.ADC_DC.step_v
    sig_q = (K.LAM / (4.0 * math.pi)) * (delta / math.sqrt(12.0)) / float(np.mean(np.abs(z_or)))      # white quantization noise in the displacement domain (MODEL)
    sig_amp = sig_q * math.sqrt(2.0 / t.size)                                                          # CRB-type amplitude std of a sinusoid in white noise (MODEL)
    sig_f = K.crb_f(sig_q, a_or, t.size, 40.0)                                                         # CRB-type frequency std (MODEL)
    assert abs(fit.amplitude_m - a_or) <= 5.0 * sig_amp                                               # one realization: 5 sigma
    assert abs(fit.f_hz - K.F_M) <= max(5.0 * sig_f, 4.0 * math.sqrt(EPS) * 0.01)
    assert abs(math.remainder(fit.phase_rad - phi_or, 2 * math.pi)) <= 5.0 * sig_q / a_or * math.sqrt(2.0 / t.size) + 1e-9
    # evaluation against the TRUTH (after the estimates): the chain attenuates and delays the line (|H| = 0.9992, 16 degrees), O(beta^2) arg nonlinearity
    ev = ec.evaluate(r).steps["disp"]
    h = K.chain_h(K.LP1, [K.F_M])[0]
    assert abs(fit.amplitude_m / K.X_R - abs(h)) <= 3.0e-3                                              # |H(0.2 Hz)| = 0.9992 plus O(beta^2) harmonic content (observed 1e-3)
    assert abs(ev.errors["frequency_hz"]) <= 1.0 / 25.0 * 1e-3                                         # far below the resolution cell 1/T_obs: NOT a resolution claim
    # the spectrum of the recovered motion: peak at f_m within the DERIVED bias bound + grid; resolution is 1 / T_obs whatever the padding
    assert spec.resolution_hz == pytest.approx(1.0 / 25.0, rel=1e-12) and spec.pad_factor >= 1.0
    assert abs(spec.peak_hz - K.F_M) <= spec.peak_bias_bound_hz + spec.grid_spacing_hz
    assert abs(spec.peak_amplitude_m / a_or - 1.0) < 0.02                                              # EMPIRICAL (scalloping-corrected amplitude of the first line; leakage of the image and mean)
    assert ev.uncertainty["resolution_hz"] == pytest.approx(0.04, rel=1e-12) and ev.conditions["periods"] >= 4.0
    assert ev.errors["displacement_max_abs_m"] < 0.35 * K.X_R                                          # the raw truth differs by the 16 degree chain lag (sin 16 deg = 0.28): stated, not hidden
    # after the chain's own analytic response at f_m (|H|, arg H applied to the TRUE sinusoid) only the O(beta^2) nonlinearity of arg(z) and the quantization remain
    # (EMPIRICAL bound 0.1 beta^2 x_r; observed 0.016 beta^2 x_r = 4.3 um)
    assert ev.errors["displacement_max_abs_m_vs_truth_through_chain_at_f_m"] <= 0.1 * K.BETA ** 2 * K.X_R
    assert ev.uncertainty["chain_gain_at_f_m"] == pytest.approx(abs(h), rel=1e-12) and ev.uncertainty["chain_phase_at_f_m_rad"] == pytest.approx(float(np.angle(h)), abs=1e-12)


def test_truth_is_used_only_after_the_estimate_and_never_changes_it(clean_dc):
    sc = clean_dc.scenario
    r2 = ec.run(sc, with_truth=False)
    assert r2.truth is None
    d1, d2 = clean_dc.dsp["disp"].results["displacement"], r2.dsp["disp"].results["displacement"]
    assert np.array_equal(d1.displacement_m, d2.displacement_m) and np.array_equal(clean_dc.record.samples, r2.record.samples)
    assert clean_dc.dsp["disp"].results["fit"].f_hz == r2.dsp["disp"].results["fit"].f_hz
    # altered truth: replace the truth object, re-apply the step to the record: identical
    fake = dataclasses.replace(clean_dc.truth, dense=None, nominal=None)
    r3 = dataclasses.replace(clean_dc, truth=fake)
    again = ec.apply_dsp(r3.record, sc.dsp[0])
    assert np.array_equal(again.results["displacement"].displacement_m, d1.displacement_m)
    # the estimators refuse a ground-truth object by name
    for bad in (clean_dc.truth, clean_dc.truth.nominal, sc.mixer.scene, clean_dc.echoes):
        with pytest.raises(ec.ExtChainRefusal) as ex:
            ec.apply_dsp(bad, sc.dsp[0])
        assert ex.value.parameter == "source"
    with pytest.raises(ec.ExtChainRefusal) as ex:
        ec.apply_dsp(np.zeros(10, dtype=complex), sc.dsp[0])
    assert ex.value.parameter == "source"


# ======================================================================================================= S1-B seeded noise
def test_seeded_noise_recovery_is_within_the_model_crb_and_reproducible():
    sc = K.lab(None, ec.ADCSpec(K.ADC_DC), dsp_disp(), noise=K.noise_ins(5), name="s1b")
    r = ec.run(sc)
    r_again = ec.run(sc)
    assert np.array_equal(r.record.samples, r_again.record.samples)                                    # same seed, bitwise
    r_other = ec.run(dataclasses.replace(sc, mixer=dataclasses.replace(sc.mixer, noise=K.noise_ins(6))))
    assert not np.array_equal(r.record.samples, r_other.record.samples)                                # another seed, another realization
    assert len(r.noise) >= 1 and r.status("noise").status == "EVALUATED"
    t = np.asarray(r.t_s)
    a = K.a_of(r)
    z_or = K.ja_record(t, a, K.BETA, K.F_M, K.PHI_M, None)
    a_or, phi_or, _ = K.ls_sinusoid(K.x_from_z(z_or), t, K.F_M)
    # MODEL (white-equivalent noise at the signal frequency): per-channel PSD e^2 over [0, 10 Hz] -> variance e^2 f_s / 2 per channel in the sample sequence;
    # the phase noise of the tangential channel is sigma_ch / |z|; displacement std lambda/(4 pi) sigma_ch/|z| (first order, SNR >> 10)
    sig_ch = math.sqrt(K.NOISE_E2 * 40.0 / 2.0)
    zbar = float(np.mean(np.abs(z_or)))
    sig_x = (K.LAM / (4.0 * math.pi)) * sig_ch / zbar
    n = t.size
    res = r.dsp["disp"].results
    fit = res["fit"]
    sig_amp = sig_x * math.sqrt(2.0 / n)
    sig_f = K.crb_f(sig_x, a_or, n, 40.0)                                                              # CRB frequency std of a real sinusoid in white noise (MODEL)
    assert abs(fit.amplitude_m - a_or) <= 5.0 * sig_amp                                                # 5 sigma, one realization
    assert abs(fit.f_hz - K.F_M) <= 5.0 * sig_f
    d = res["displacement"]
    resid = d.displacement_m - K.x_from_z(z_or)
    assert 0.5 * sig_x <= float(np.std(resid)) <= 2.0 * sig_x                                           # the displacement noise is the MODEL value within a factor 2 (EMPIRICAL)
    # the estimator's own MODEL uncertainty needs a DECLARED variance; none was given, so it says so instead of inventing one
    assert res["uncertainty"].estimator_status == "NOT_EVALUATED"
    sc2 = dsp_disp(noise_variance_v2=2.0 * sig_ch ** 2, fit_noise_std_m=sig_x)
    r2 = ec.apply_dsp(r.record, sc2[0])
    u = r2.results["uncertainty"]
    assert u.estimator_status == "EVALUATED" and u.crb_std_amplitude_m == pytest.approx(sig_amp, rel=0.1)
    assert abs(r2.results["fit"].amplitude_m - a_or) <= 5.0 * u.crb_std_amplitude_m and "NO CERTIFIED BOUND" in u.hypotheses.upper()
    assert r.certified is False and any("noise" in x for x in r.certification_reasons)


# ======================================================================================================= S1-C AC coupling, HPF distortion
def test_hpf_distortion_of_the_0p2_hz_line_is_stated_and_matches_the_closed_form():
    ei_ = ei
    f = np.array([K.F_M, 2 * K.F_M])
    h_ext = ei_.chain_transfer_on(K.HPF_ONLY, f)[0]
    fc = 0.05
    want = 1j * f / (1j * f + fc)                                                                     # closed form, first-order high-pass
    assert np.max(np.abs(h_ext - want)) < 1e-13
    assert abs(want[0]) == pytest.approx(4.0 / math.sqrt(17.0), rel=1e-15) and np.angle(want[0]) == pytest.approx(math.atan(fc / K.F_M), rel=1e-12)
    # 0.2 Hz line: -0.26 dB amplitude and +14.04 degrees of phase lead; the second harmonic (0.4 Hz) is distorted less (0.9923): the line RATIO changes by 1.0229
    assert abs(want[1]) / abs(want[0]) == pytest.approx(1.0229, abs=2e-4)


def test_ac_coupled_chain_sidebands_follow_the_jacobi_anger_lines_times_the_chain_response():
    sc = K.lab(K.ifs(K.CH_AC, tol=1e-2), ec.ADCSpec(K.ADC_AC), dsp_side(), name="s1c")
    r = ec.run(sc)
    sb = r.dsp["side"].results["sidebands"]
    a = K.a_of(r)
    n_or, c_or = K.ja_lines(a, K.BETA, K.F_M, K.PHI_M, K.CH_AC, n_max=6)
    # the measured lines (V) equal the analytic lines: |L_n| = |a J_n(beta) H(n f_m)| to the line noise (estimated) times 6
    orders = np.asarray(sb.orders)
    for n in (1, 2, 3):
        i_m = int(np.flatnonzero(orders == n)[0])
        i_o = int(np.flatnonzero(n_or == n)[0])
        assert abs(sb.line_magnitude_v[i_m] - abs(c_or[i_o])) <= 6.0 * sb.sigma_line_v + 1e-4 * abs(c_or[i_o]), n
    assert sb.significant_orders[:2] == (1, 2) and sb.status == "IDENTIFIED" and sb.phase_status == "MOD_PI"
    # the recovered amplitude equals what the SAME estimator returns on the analytic (distorted) record: the bias is the chain's, not the estimator's
    t = np.asarray(r.t_s)
    from fmcwsim import dsp_record as R
    z_model = K.ja_record(t, a, K.BETA, K.F_M, K.PHI_M, K.CH_AC)
    sb_model = M.sideband_fit(R.from_arrays(z_model, 40.0, 0.0), wavelength_m=K.LAM, f_bracket_hz=BR, t_ref_s=0.0)
    rel = sb.sigma_line_v / abs(c_or[int(np.flatnonzero(n_or == 2)[0])])                              # beta follows the J2 / J1 ratio: its relative error is sigma_line / |L2|
    assert abs(sb.x_r_m / sb_model.x_r_m - 1.0) <= 6.0 * rel + 1e-9
    # chain distortion of the recovered amplitude (stated; measured with the SAME estimator on the analytic record): HPF alone +2.25 %, LPF alone -1.19 %, cascade +1.04 % (the 0.4 Hz line is
    # attenuated less than the 0.2 Hz line by the HPF, more by the LPF), independent of the estimator
    assert 0.005 < sb_model.x_r_m / K.X_R - 1.0 < 0.02 and abs(sb.x_r_m / K.X_R - 1.0) < 0.02
    assert abs(sb.f_hz - K.F_M) < 1e-4 and "NOT_EVALUATED" not in sb.phase_status
    # no unwrap and no DC handling were needed (DC is removed by the chain and the sidebands are immune to it)
    assert r.dsp["side"].input_certified is False


# ======================================================================================================= S1-D ADC impairments
def _imp(seed=3):
    cfg = K.ADC_AC
    return an.Impairments(jitter=an.JitterSpec("gaussian", 10.0e-3, seed=seed), gain_offset=an.GainOffsetSpec(0.02, 3.0e-3),
                          dither=an.DitherSpec("tpdf", 1.0, False, 7), transfer=an.transfer_random_dnl(cfg, 0.2, 11))


def test_adc_impairments_enter_through_the_dense_analog_record_and_are_recorded():
    sc = K.lab(K.ifs(K.CH_AC, tol=1e-2), ec.ADCSpec(K.ADC_AC, impairments_i=_imp(), oversample=8), dsp_side(), name="s1d", t0=1.0)
    r = ec.run(sc)
    ref = ec.run(K.lab(K.ifs(K.CH_AC, tol=1e-2), ec.ADCSpec(K.ADC_AC), dsp_side(), name="s1c2", t0=1.0))
    out = r.adc.i
    assert set(out.active) == {"jitter", "gain_offset", "dither", "transfer"} and r.oversample == 8 and r.guard > 0
    assert r.interp_error_estimate_v is not None and r.interp_error_estimate_v < 1e-9                  # ESTIMATE of the spline interpolation error (V), not a bound
    from scipy.interpolate import CubicSpline
    ts, ys = np.asarray(r.t_dense_s), np.asarray(r.analog["I"])
    cs = CubicSpline(ts[::2], ys[::2])
    est_i = float(np.max(np.abs(cs(ts[1:-1:2]) - ys[1:-1:2]))) / 16.0                                     # independent evaluation of the documented estimate (I channel)
    est_q = float(np.max(np.abs(CubicSpline(ts[::2], np.asarray(r.analog["Q"])[::2])(ts[1:-1:2]) - np.asarray(r.analog["Q"])[1:-1:2]))) / 16.0
    assert r.interp_error_estimate_v == pytest.approx(max(est_i, est_q), rel=1e-9)
    assert r.t_dense_s.size == 8 * 1000 + 2 * r.guard and r.nominal_slice[0] == r.guard
    assert any("ESTIMATE" in w for w in r.warnings)
    assert r.certified is False and any("impairments are active" in x for x in r.certification_reasons)
    # the quantizer input is (1 + eps) v_sampler + o + dither (E7 order): check on the recorded arrays
    go = out.impairments.gain_offset
    assert np.allclose(out.v_input_v - out.dither_v, (1.0 + go.gain_error) * out.v_sampler_v + go.offset_v, rtol=0, atol=8 * EPS * 0.5)
    # the sampling error is the jitter: |v_sampler - x_ref| ~ |dx/dt| delta (first order): its rms vs the MODEL jitter error power, EMPIRICAL factor 2
    sig_v = float(np.sqrt(np.mean(out.sampling_error_v ** 2)))
    dz = np.gradient(np.asarray(r.analog["I"])[r.nominal_slice], 1.0 / 40.0)
    model = 10.0e-3 * float(np.sqrt(np.mean(dz ** 2)))
    assert 0.5 * model <= sig_v <= 2.0 * model
    # recovery: the estimator sees only the levels; beta changes by the added (noise-like) lines; gain error and offset cannot change beta (A free, DC-immune)
    sb, sb_ref = r.dsp["side"].results["sidebands"], ref.dsp["side"].results["sidebands"]
    assert sb.status == "IDENTIFIED" and abs(sb.f_hz - K.F_M) < 5e-4
    assert abs(sb.x_r_m / sb_ref.x_r_m - 1.0) < 0.1                                                    # EMPIRICAL: noise-like impairments (jitter 10 ms, TPDF dither, DNL 0.2 LSB) perturb the J2 line
    assert sb.sigma_line_v > sb_ref.sigma_line_v                                                       # the impairments raise the line noise floor
    # level offset of the record equals the analytic offset (V): the DC of the record is shifted by o + eps mean, not by the motion
    # tolerance DERIVED: the transfer curve moves a level by at most its peak INL (endpoint reference) + 1 LSB (quantization / dither mean)
    inl = an.static_linearity(out.impairments.transfer).peak_inl_endpoint_lsb
    assert abs(np.mean(r.record.samples.real) - ((1.0 + go.gain_error) * np.mean(out.v_sampler_v) + go.offset_v)) <= (inl + 1.0) * K.ADC_AC.step_v


def test_impairments_without_a_dense_record_are_refused_by_name():
    imp = an.Impairments(jitter=an.JitterSpec("gaussian", 1e-3, seed=1))
    with pytest.raises(ec.ExtChainRefusal) as ex:
        ec.run(K.lab(None, ec.ADCSpec(K.ADC_AC, impairments_i=imp, oversample=1), t0=1.0))
    assert ex.value.parameter == "adc.oversample"
    with pytest.raises(ec.ExtChainRefusal) as ex:                         # a guard before t0 = 0 would need t < 0
        ec.run(K.lab(None, ec.ADCSpec(K.ADC_AC, impairments_i=imp, oversample=8), t0=0.0))
    assert ex.value.parameter == "t0_s"


def test_short_observation_is_flagged_not_hidden():
    r = ec.run(K.lab(K.ifs(K.LP1), ec.ADCSpec(K.ADC_DC), dsp_disp(), n_periods=2.0, name="short"))
    fit = r.dsp["disp"].results["fit"]
    assert fit.status == "INSUFFICIENT_OBSERVATION" and fit.conditions.periods_status == "INSUFFICIENT"
    assert r.dsp["disp"].results["uncertainty"].estimator_status == "NOT_EVALUATED"




# ======================================================================================================= S1-E noisy AC-coupled chain, dense record without impairments
def test_seeded_noise_through_the_ac_coupled_chain_changes_the_sidebands_within_the_estimated_line_noise():
    sc = K.lab(K.ifs(K.CH_AC, tol=1e-2), ec.ADCSpec(K.ADC_AC), dsp_side(), noise=K.noise_ins(9), name="s1e")
    clean = ec.run(dataclasses.replace(sc, mixer=dataclasses.replace(sc.mixer, noise=None)))
    noisy = ec.run(sc)
    sb_n, sb_c = noisy.dsp["side"].results["sidebands"], clean.dsp["side"].results["sidebands"]
    assert noisy.if_.noise_status.startswith("NOT_CERTIFIED") and noisy.status("noise").status == "EVALUATED"
    # the noisy analog record is the signal output plus the FILTERED noise (linearity, E6); the noise-free part is seed independent
    sig = np.asarray(noisy.if_.outputs["I"].output_v)
    tot = np.asarray(noisy.if_.total_output["I"])
    assert np.array_equal(sig, np.asarray(clean.if_.outputs["I"].output_v), equal_nan=True)
    assert np.allclose(tot - sig, np.asarray(noisy.if_.noise_output["I"]), atol=4 * EPS * np.max(np.abs(tot)), equal_nan=True)
    # the line noise floor rises (estimated from the residual), and beta moves by at most a few line sigmas of the weakest used line (J2 / J1 = beta / 4)
    assert sb_n.sigma_line_v > sb_c.sigma_line_v
    l2 = float(np.abs(sb_c.line_complex[list(sb_c.orders).index(2)]))
    assert abs(sb_n.x_r_m / sb_c.x_r_m - 1.0) <= 6.0 * sb_n.sigma_line_v / l2                              # DERIVED: beta follows |L2| / |L1|; 6 sigma, one seeded realization
    assert abs(sb_n.f_hz - K.F_M) <= 5.0 * K.crb_f(sb_n.sigma_line_v / math.sqrt(2.0), float(np.abs(sb_c.line_complex[list(sb_c.orders).index(1)])), 1000, 40.0) + 1e-5


def test_dense_analog_record_without_impairments_samples_the_same_nominal_instants():
    base = ec.run(K.lab(K.ifs(K.LP1), ec.ADCSpec(K.ADC_DC), dsp_disp(), name="o1"))
    dense = ec.run(K.lab(K.ifs(K.LP1), ec.ADCSpec(K.ADC_DC, oversample=4), dsp_disp(), name="o4"))
    assert dense.oversample == 4 and dense.guard == 0 and dense.t_dense_s.size == 4000 and dense.interp_error_estimate_v is None
    assert np.array_equal(np.asarray(dense.t_s), np.asarray(base.t_s))
    # same nominal instants, the chain integrated on a 4x finer grid: the analog values differ by the two declared bounds (DERIVED), the codes by at most that over Delta + 1
    ya = np.asarray(base.analog["I"])
    yb = np.asarray(dense.analog["I"])[dense.nominal_slice]
    b = float(np.nanmax(base.if_.output_error_bound_v["I"]) + np.nanmax(dense.if_.output_error_bound_v["I"]))
    assert np.max(np.abs(ya - yb)) <= b
    assert np.max(np.abs(np.asarray(base.record.samples) - np.asarray(dense.record.samples))) <= math.sqrt(2.0) * (b + K.ADC_DC.step_v)


def test_dense_analog_callable_refuses_extrapolation_and_its_error_estimate_is_the_documented_one():
    t = np.linspace(0.0, 4.0, 401)
    y = np.sin(2.0 * np.pi * 0.5 * t)
    d = ec._DenseAnalog(t, y, "I")
    assert np.max(np.abs(d(t) - y)) <= 8 * EPS
    for tq in (np.array([-1e-9]), np.array([4.0 + 1e-9])):
        with pytest.raises(ec.ExtChainRefusal) as ex:
            d(tq)
        assert ex.value.parameter == "adc.jitter"
    # the ESTIMATE: coarse spline (every 2nd node) error at the omitted nodes / 16 -- independent evaluation with scipy
    from scipy.interpolate import CubicSpline
    coarse = CubicSpline(t[::2], y[::2])
    want = float(np.max(np.abs(coarse(t[1:-1:2]) - y[1:-1:2]))) / 16.0
    assert d.estimate == pytest.approx(want, rel=1e-12) and 0.0 < d.estimate < 1e-8
    # and it is a sane (not a bound) estimate of the true spline error at half-nodes (cubic spline of a smooth tone: error ~ h^4)
    mid = 0.5 * (t[:-1] + t[1:])
    true_err = float(np.max(np.abs(d(mid[5:-5]) - np.sin(2.0 * np.pi * 0.5 * mid[5:-5]))))
    assert 0.05 * d.estimate <= true_err <= 20.0 * d.estimate


def test_the_analog_record_that_reaches_the_adc_is_the_chain_output_with_its_filtered_noise():
    sc = K.lab(K.ifs(K.CH_AC, tol=1e-2), ec.ADCSpec(K.ADC_AC), (), noise=K.noise_ins(9), name="an")
    r = ec.run(sc)
    tot = np.asarray(r.if_.total_output["I"])
    assert np.array_equal(np.asarray(r.analog["I"]), tot, equal_nan=True) and not np.array_equal(np.asarray(r.analog["I"]), np.asarray(r.if_.outputs["I"].output_v), equal_nan=True)
    ex = ec.run(dataclasses.replace(sc, if_spec=dataclasses.replace(sc.if_spec, noise="exclude")))
    assert np.array_equal(np.asarray(ex.analog["I"]), np.asarray(ex.if_.outputs["I"].output_v), equal_nan=True) and ex.if_.noise_output["I"] is None





def test_aperture_deterministic_jitter_and_independent_clocks_are_carried_through_the_dense_record():
    delta = np.linspace(-2.0e-3, 2.0e-3, 1000)
    imp = an.Impairments(jitter=an.JitterSpec("deterministic", delta_s=delta), aperture=an.ApertureSpec(t_a_s=0.02, position="centered", n_nodes=16))
    sc = K.lab(K.ifs(K.LP1), ec.ADCSpec(K.ADC_DC, impairments_i=imp, oversample=8, clock="common"), dsp_disp(), name="ap", t0=1.0)
    r = ec.run(sc)
    assert set(r.adc.i.active) == {"jitter", "aperture"} and r.guard >= int(math.ceil(0.02 * 320)) + 2                    # guard sized from the declared aperture / jitter extent
    assert r.adc.q.delta_s is not None and np.array_equal(np.asarray(r.adc.i.delta_s), np.asarray(r.adc.q.delta_s))     # clock 'common': one jitter realization
    assert r.adc.i.aperture_status.startswith("EVALUATED")
    # E7 aperture model: the boxcar average of a tone of f_m is attenuated by sinc(f_m t_a): 0.2 Hz x 20 ms -> 1 - 1e-5: invisible; the record is still the displacement of the motion
    ev = ec.evaluate(r).steps["disp"]
    assert ev.errors["displacement_max_abs_m_vs_truth_through_chain_at_f_m"] <= 0.1 * K.BETA ** 2 * K.X_R + 2.0e-3 * 2.0 * math.pi * K.F_M * K.X_R   # + |delta| max x speed (first-order jitter)
    gj = an.Impairments(jitter=an.JitterSpec("gaussian", 5.0e-3, seed=4))
    r2 = ec.run(K.lab(K.ifs(K.LP1), ec.ADCSpec(K.ADC_DC, impairments_i=gj, oversample=8, clock="independent"), (), name="ind", t0=1.0))
    di, dq = np.asarray(r2.adc.i.delta_s), np.asarray(r2.adc.q.delta_s)
    assert not np.array_equal(di, dq) and abs(np.corrcoef(di, dq)[0, 1]) < 0.2                                            # independent clocks: independent realizations


def test_guard_of_the_dense_record_is_sized_for_8_sigma_of_gaussian_jitter_and_the_declared_aperture():
    dt = 1.0 / 320.0
    g = an.Impairments(jitter=an.JitterSpec("gaussian", 10.0e-3, seed=3))
    # POLICY (stated): the dense record extends over 8 sigma (P(|delta| > 8 sigma) = 1.2e-15 per sample) plus 2 nodes for the spline support
    assert ec._guard_samples(ec.ADCSpec(K.ADC_AC, impairments_i=g, oversample=8), dt) == int(math.ceil(8.0 * 10.0e-3 / dt)) + 2
    a = an.Impairments(aperture=an.ApertureSpec(t_a_s=0.05, position="trailing", n_nodes=8))
    assert ec._guard_samples(ec.ADCSpec(K.ADC_AC, impairments_i=a, oversample=8), dt) == int(math.ceil(0.05 / dt)) + 2
    assert ec._guard_samples(ec.ADCSpec(K.ADC_AC, oversample=8), dt) == 0
    # the REALIZED jitter of a run always fits inside the guard (else the spline would have refused it): check on a seed sweep (no run needed: the realization is E7's)
    for seed in range(40):
        d = an.JitterSpec("gaussian", 10.0e-3, seed=seed).realize(1000)
        assert np.max(np.abs(d)) <= 8.0 * 10.0e-3


# ======================================================================================================= review fixes E9-R1 / R2 / R3: chain gain, noise exclusion, AC coupling
def through_chain_error(r, chain):
    """INDEPENDENT recomputation of evaluate()'s small-signal reference error: d_eff(t) = |h1| x_r sin(2 pi f_m (t + arg h1 / w) + phi_m) with h1 = H(f_m) / H(0) from scipy's OWN
    analog designs (K.chain_h), the closed-form trajectory (not the ground-truth object), both series mean-removed (the convention of compare_displacement)."""
    h = K.chain_h(chain, [K.F_M, 0.0])
    h1 = h[0] / h[1]
    d = r.dsp["disp"].results["displacement"]
    t = np.asarray(d.t_s)
    d_eff = abs(h1) * K.X_R * np.sin(K.TWO_PI * K.F_M * (t + np.angle(h1) / (K.TWO_PI * K.F_M)) + K.PHI_M)
    return float(np.max(np.abs(np.asarray(d.displacement_m) - (d_eff - np.mean(d_eff)))))


def test_through_chain_reference_is_relative_to_the_dc_gain_and_matches_an_independent_recomputation():
    # E9-R1: arg(z) does not depend on a scalar gain, so the reference must use H(f_m) / H(0). The unity and the gain-10 DC-coupled chains give the SAME reference error
    g10 = cas.IFChain(lpf=flt.design("butterworth", 2, 1.0), gain_v=10.0)
    runs = ((ec.run(K.lab(K.ifs(K.LP1), ec.ADCSpec(K.ADC_DC), dsp_disp(), name="g1")), K.LP1, 1.0),
            (ec.run(K.lab(K.ifs(g10), ec.ADCSpec(adc.ADCConfig(12, 0.125)), dsp_disp(), name="g10")), g10, 10.0))
    vals = []
    for r, chain, g in runs:
        ev = ec.evaluate(r).steps["disp"]
        want = through_chain_error(r, chain)
        # DERIVED: the two evaluations of H (accepted if_cascade vs scipy.signal.freqs) agree to 1e-12 relative, so d_eff differs by <= 1e-14 m; margin 100
        assert ev.errors[KEY_THROUGH] == pytest.approx(want, rel=0.0, abs=1e-12)
        assert ev.errors[KEY_THROUGH] <= 0.1 * K.BETA ** 2 * K.X_R                                     # EMPIRICAL (observed 0.016 beta^2 x_r), as in the unity-gain test
        h = K.chain_h(chain, [K.F_M])[0]
        assert ev.uncertainty["chain_dc_gain"] == pytest.approx(g, rel=1e-12)
        assert ev.uncertainty["chain_gain_at_f_m"] == pytest.approx(abs(h), rel=1e-12)
        assert ev.uncertainty["chain_relative_gain_at_f_m"] == pytest.approx(abs(h) / g, rel=1e-12)
        assert ev.uncertainty["chain_phase_at_f_m_rad"] == pytest.approx(float(np.angle(h)), abs=1e-12) and ev.conditions["chain_coupling"] == "DC-COUPLED"
        vals.append(ev.errors[KEY_THROUGH])
    # arg(z) is invariant under the scalar gain and the ADC range scales with it (0.125 / 0.0125 V: the same codes), so the two recoveries are the same series to
    # rounding: DERIVED tolerance 1e-15 m (about 10^3 eps x_r; observed 5e-18 m). The reference errors are therefore equal too.
    d1, d10 = (np.asarray(r.dsp["disp"].results["displacement"].displacement_m) for r, _, _ in runs)
    assert np.max(np.abs(d1 - d10)) <= 1e-15 and abs(vals[0] - vals[1]) <= 1e-15


def test_noise_exclusion_is_reported_as_not_evaluated_and_the_record_is_noise_free():
    # E9-R2: IFSpec(noise='exclude') leaves the E4 realization out of the record
    sc = K.lab(K.ifs(K.LP1, noise="exclude"), ec.ADCSpec(K.ADC_DC), dsp_disp(), noise=K.noise_ins(5), name="excl")
    r = ec.run(sc)
    clean = ec.run(dataclasses.replace(sc, mixer=dataclasses.replace(sc.mixer, noise=None)))
    assert np.array_equal(np.asarray(r.record.samples), np.asarray(clean.record.samples))               # the record IS noise-free (bitwise the noise-free run)
    st = r.status("noise")
    assert st.status == "NOT_EVALUATED" and "EXCLUDED" in st.detail and "noise-free" in st.detail
    assert ei.NOISE_NOTE_EXCLUDED in r.warnings and r.noise == () and len(r.mixer.noise_contributions) >= 1       # the realization stays in run.mixer, not in the record
    assert "noise: NOT_EVALUATED" in r.report()
    # filtered (default) and no-noise runs keep their statuses
    filt = ec.run(dataclasses.replace(sc, if_spec=dataclasses.replace(sc.if_spec, noise="filter")))
    assert filt.status("noise").status == "EVALUATED" and len(filt.noise) >= 1 and ei.NOISE_NOTE_EXCLUDED not in filt.warnings
    assert not np.array_equal(np.asarray(filt.record.samples), np.asarray(clean.record.samples))
    assert clean.status("noise").status == "NOT_REQUESTED"
    # an excluded request without any noise block is not a noise report at all
    quiet = ec.run(dataclasses.replace(clean.scenario, if_spec=dataclasses.replace(sc.if_spec, noise="exclude")))
    assert quiet.status("noise").status == "NOT_REQUESTED" and ei.NOISE_NOTE_EXCLUDED not in quiet.warnings


@pytest.fixture(scope="module")
def ac_run():
    """AC-coupled chain (HPF 0.05 Hz + LPF 1 Hz, G_v = 100), sidebands + a circle-fit displacement (explicit strict_dc=False: the 0.57 rad arc is below the 1.57 rad guard)."""
    steps = dsp_side() + dsp_disp(dc="fit", strict_dc=False)
    return ec.run(K.lab(K.ifs(K.CH_AC, tol=1e-2), ec.ADCSpec(K.ADC_AC), steps, name="ac"))


def test_ac_coupled_cw_displacement_with_dc_none_is_refused_by_name_and_the_estimator_shows_why(ac_run):
    # E9-R3: the chain has H(0) = 0 (DC line removed): the 'no static component' hypothesis is contradicted by the chain itself
    with pytest.raises(ec.ExtChainRefusal) as ex:
        K.lab(K.ifs(K.CH_AC, tol=1e-2), ec.ADCSpec(K.ADC_AC), dsp_disp(), name="acdc")
    assert ex.value.parameter == "dc" and "AC-coupled" in str(ex.value)
    q_only = ec.IFSpec(K.LP1, chain_q=K.CH_AC, output_tolerance_v=1e-2, initial_state="periodic", period_s=1.0 / K.F_M)       # either branch blocks
    with pytest.raises(ec.ExtChainRefusal) as ex:
        K.lab(q_only, ec.ADCSpec(K.ADC_AC), dsp_disp(), name="acq")
    assert ex.value.parameter == "dc"
    assert ec.Scenario(K.lab().mixer, 40.0, 1000, 0.0, "ok", None, K.ifs(K.LP1), ec.ADCSpec(K.ADC_DC), dsp_disp()).dsp[0].params["dc"] == "none"      # DC-coupled: accepted
    # only the explicit hypothesis dc='none' is refused: the route default (dc='fit'), the sidebands and a declared calibrated offset are not the refused combination
    for params in (dict(wavelength_m=K.LAM), dict(wavelength_m=K.LAM, dc="fit"), dict(wavelength_m=K.LAM, dc=0.1 + 0.2j)):
        s_ok = ec.Scenario(K.lab().mixer, 40.0, 1000, 0.0, "okf", None, K.ifs(K.CH_AC, tol=1e-2), ec.ADCSpec(K.ADC_AC), (ec.DSPStep("d", "cw_displacement", params),))
        assert s_ok.dsp[0].params.get("dc", "fit") != "none"
    assert ec.Scenario(K.lab().mixer, 40.0, 1000, 0.0, "oks", None, K.ifs(K.CH_AC, tol=1e-2), ec.ADCSpec(K.ADC_AC), dsp_side()).dsp[0].route == "cw_sidebands"
    # why: the SAME estimator applied directly to the AC-coupled record (no scenario guard) returns an amplitude several times the true one (observed 6.6 x; EMPIRICAL > 3 x)
    wrong = ec.apply_dsp(ac_run.record, dsp_disp()[0]).results["fit"]
    assert wrong.amplitude_m > 3.0 * K.X_R
    # the circle-fit alternative is allowed but flagged as NOT validated, and the run says so
    assert any("NOT validated" in w and "AC-coupled" in w for w in ac_run.warnings)
    fit = ac_run.dsp["disp"].results["fit"]
    assert abs(fit.amplitude_m / K.X_R - 1.0) > 0.03                                                    # EMPIRICAL (observed -6.0 %): the HPF / LPF response distorts the circle


def test_ac_coupled_evaluation_reports_the_hpf_distortion_and_not_evaluates_the_through_chain_reference(ac_run):
    ev = ec.evaluate(ac_run).steps["disp"]
    assert KEY_THROUGH not in ev.errors and ev.conditions["through_chain_reference"].startswith("NOT_EVALUATED") and ev.conditions["chain_coupling"].startswith("AC-COUPLED")
    h = K.chain_h(K.CH_AC, [K.F_M, 0.0])
    assert ev.uncertainty["chain_dc_gain"] == 0.0 and ev.uncertainty["chain_gain_at_f_m"] == pytest.approx(abs(h[0]), rel=1e-12)
    assert ev.uncertainty["chain_phase_at_f_m_rad"] == pytest.approx(float(np.angle(h[0])), abs=1e-12) and "chain_relative_gain_at_f_m" not in ev.uncertainty
    # the sideband step of the same run: evaluate() reports the chain's line-ratio distortion, the x_r error with its own sign, and the f error
    es = ec.evaluate(ac_run).steps["side"]
    sb = ac_run.dsp["side"].results["sidebands"]
    assert es.errors["x_r_m"] == pytest.approx(sb.x_r_m - K.X_R, rel=0, abs=1e-18) and es.errors["x_r_rel"] == pytest.approx(sb.x_r_m / K.X_R - 1.0, rel=1e-12)
    assert es.errors["frequency_hz"] == pytest.approx(sb.f_hz - K.F_M, rel=0, abs=1e-15)
    hh = K.chain_h(K.CH_AC, [K.F_M, 2.0 * K.F_M])
    ratio = abs(hh[1]) / abs(hh[0])                                                                      # closed form of the lines J2 H(2 f_m) / J1 H(f_m) distortion
    assert es.uncertainty["chain_line_ratio_2_to_1"] == pytest.approx(ratio, rel=1e-12) and es.conditions["chain_coupling"].startswith("AC-COUPLED")
    assert es.uncertainty["chain_dc_gain"] == 0.0 and "AC-coupled" in es.statement and "chain_line_ratio_2_to_1" in es.statement
    # the recovered amplitude carries that factor: x_r_hat / x_r = ratio to O(beta^2) x |ratio - 1| (first order in beta; EMPIRICAL constant 1, observed 0.4) + 6 line sigmas of |L2|
    n_or, c_or = K.ja_lines(K.a_of(ac_run), K.BETA, K.F_M, K.PHI_M, K.CH_AC, n_max=6)
    l2 = abs(c_or[int(np.flatnonzero(n_or == 2)[0])])
    assert abs(sb.x_r_m / K.X_R - ratio) <= K.BETA ** 2 * abs(ratio - 1.0) + 6.0 * sb.sigma_line_v / l2
    assert abs(ratio - 1.0) > 5e-3                                                                       # the distortion is large enough for the test to discriminate (1.08 %)


# ======================================================================================================= review fixes E9-R5: route defaults and the declared analog noise reach the estimators
def test_fit_defaults_and_overrides_of_the_displacement_route(clean_dc):
    d = clean_dc.dsp["disp"].results["displacement"]
    f4 = M.fit_oscillation(d, n_params=4, f_bracket_hz=BR, t_ref_s=0.0)
    f3 = M.fit_oscillation(d, n_params=3, f_bracket_hz=BR, t_ref_s=0.0)
    got = clean_dc.dsp["disp"].results["fit"]
    assert got.n_params == 4 and got.f_hz == f4.f_hz and got.amplitude_m == f4.amplitude_m                    # the route default is the 4-parameter fit (with the constant)
    assert f3.n_params == 3 and (f3.f_hz != f4.f_hz or f3.amplitude_m != f4.amplitude_m)                      # the 3-parameter fit is a different estimate: the default is observable
    o3 = ec.apply_dsp(clean_dc.record, dsp_disp(fit_n_params=3)[0]).results["fit"]
    assert o3.n_params == 3 and o3.f_hz == f3.f_hz and o3.amplitude_m == f3.amplitude_m


def test_declared_analog_noise_sigma_reaches_the_record_validity_and_the_displacement_noise_model():
    # Stage 7.3 validity of the record needs the DECLARED rms of the analog noise at the quantizer input (never invented): absent -> NOT_EVALUATED
    r0 = ec.run(K.lab(K.ifs(K.LP1), ec.ADCSpec(K.ADC_DC), dsp_disp(), name="sg0"))
    assert r0.record.input_status.validity_7_3 == "NOT_EVALUATED" and r0.record.input_status.analog_noise_sigma_v is None
    assert r0.dsp["disp"].results["displacement"].noise_status == "NOT_EVALUATED"
    sig = 3.0e-6                                                      # V rms: about Delta / 2 (Delta = 6.1 uV), inside the Stage 7.3 model validity (alpha = Delta / sigma = 2)
    r1 = ec.run(K.lab(K.ifs(K.LP1), ec.ADCSpec(K.ADC_DC, analog_noise_sigma_v=sig), dsp_disp(), name="sg1"))
    st = r1.record.input_status
    assert st.validity_7_3 == "VALID" and dict(st.analog_noise_sigma_v) == {"i": sig, "q": sig}
    d1 = r1.dsp["disp"].results["displacement"]
    assert d1.noise_status == "EVALUATED" and math.isfinite(d1.displacement_noise_std_m) and d1.displacement_noise_std_m > 0.0
    # MODEL order of magnitude: (lambda / 4 pi) sqrt(sigma^2 + Delta^2 / 12) / |z| (per-channel noise and quantization on the tangential component); EMPIRICAL factor 2
    zbar = float(np.mean(np.abs(np.asarray(r1.record.samples))))
    model = (K.LAM / (4.0 * math.pi)) * math.sqrt(sig ** 2 + K.ADC_DC.step_v ** 2 / 12.0) / zbar
    assert 0.5 * model <= d1.displacement_noise_std_m <= 2.0 * model
    # a sigma outside the model validity is reported as such (the record carries the declared value, the status says why it is not used)
    r2 = ec.run(K.lab(K.ifs(K.LP1), ec.ADCSpec(K.ADC_DC, analog_noise_sigma_v=1.0e-7), dsp_disp(), name="sg2"))
    assert r2.record.input_status.validity_7_3 == "OUT_OF_VALIDITY" and r2.dsp["disp"].results["displacement"].noise_status == "NOT_EVALUATED"