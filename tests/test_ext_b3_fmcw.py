"""PB3 -- verification of the SAWTOOTH / TRIANGLE chain  E3b scene -> E5 mixer -> E7 ADC -> dsp_record -> dsp_motion  for OSCILLATING targets at the 0.2 Hz laboratory case. SYNTHETIC.

Scene (EXAMPLES; only the 0.2 Hz is the researcher's): waveform.example_lab_like (f0 = 2.1475 GHz, B = 505 MHz, T_c = 20 ms, S = 2.525e10 Hz/s), target at 1.5 m, x_r = 3 mm,
phi_m = 0.8 rad, 25 s = 5 periods (1250 sawtooth chirps, or 625 triangle repetitions of 40 ms), f_s = 2 kHz after the E5 difference channel (the RF carrier is never sampled: the
repetition-local-time formulation), the kept fast-time window [2, 19) ms (34 samples, Hann), n_fft = 1024. No IF chain (an oscillating swept echo through an IF chain is REFUSED
until PB1; regression test below). Truth = the exact retarded-time displacement (closed form, independent), used AFTER the estimates.

FINDING (verified here, corrected in dsp_motion.displacement_from_fmcw as the opt-in `taper_correction`): the E8c effective carrier assumes a beat of constant amplitude over the kept
window; the E5 chain gives |beat| ~ 1 / f_TX(t) (the radar equation), -17 % over the window, which moves the effective carrier by S shift = -2.5 MHz (-1.04e-3 of f_eff) and the
displacement scale by the same relative amount (-3.1 um on 3 mm); `taper_correction=True` restores 2e-8 m. Tolerances: DERIVED (term beside each assertion) or EMPIRICAL.
"""
import cmath
import dataclasses
import functools
import math

import numpy as np
import pytest

import test_ext_b3_common as K
import test_ext_e5_common as C5
from fmcwsim import adc
from fmcwsim import adc_nonideal as an
from fmcwsim import dsp_motion as M
from fmcwsim import dsp_record as R
from fmcwsim import dsp_tf as TF
from fmcwsim import ext_chain as ec
from fmcwsim import motion_scene as ms
from fmcwsim import motion_target as mt
from fmcwsim import waveform as wf

EPS = K.EPS
C0 = K.C0
SAW = C5.SAW
CFG = SAW.cfg
S = CFG.B / CFG.Tc
TRI = wf.make_waveform(wf.ChirpConfig(f0=CFG.f0, B=CFG.B, Tc=CFG.Tc, T_idle=0.0, waveform="triangle", K_v=CFG.K_v, V0=CFG.V0))
FS = 2000.0
KEEP = (2.0e-3, 19.0e-3)
KEEP_DN = (22.0e-3, 39.0e-3)
J0, J1 = 4, 38                                     # kept fast-time samples of every repetition: j / f_s in [2, 19) ms
NFFT = 1024
X_R, PHI, R0, FM = 3.0e-3, 0.8, 1.5, 0.2
V_PK = 2.0 * math.pi * FM * X_R
CELL = C0 / (2.0 * S * (J1 - J0) / FS)             # range cell c / (2 S t_fast) = 0.349 m
ADC12 = adc.ADCConfig(12, 0.5)


def carrier(w, keep, ramp):
    """Transmit frequency at the window-centre instant of the analysed ramp (repetition-local time), from the waveform's own inst_frequency (test side)."""
    tc = 0.5 * (keep[0] + keep[1])
    return float(w.inst_frequency(np.array([tc]))[0])


def fmcw_kw(kind="saw", ramp="sawtooth", **over):
    w, keep, slope = (SAW, KEEP, S) if kind == "saw" else (TRI, KEEP if ramp == "triangle_up" else KEEP_DN, S if ramp == "triangle_up" else -S)
    kw = dict(t_rep_s=w.T_rep, t_keep_start_s=keep[0], t_keep_stop_s=keep[1], slope_hz_per_s=slope, carrier_hz_at_window_centre=carrier(w, keep, ramp), ramp=ramp, n_fft=NFFT,
              dc="none", range_m=R0, c_mps=C0, taper_correction=True)
    kw.update(over)
    return kw


@functools.lru_cache(maxsize=None)
def fmcw_run(kind="saw", key="single", bits=12, imp=None):
    w = SAW if kind == "saw" else TRI
    nrep = 1250 if kind == "saw" else 625
    spb = int(round(w.T_rep * FS))
    t1 = K.osc_spec(R0, X_R, FM, PHI)
    if key == "single":
        specs = [t1]
    elif key == "static2":
        specs = [t1, K.static_spec(R0 + 2.5 * CELL)]
    elif key == "osc2":
        specs = [t1, K.osc_spec(R0 + 2.5 * CELL, 2.0e-3, 0.35, 0.3, refl=0.6 * cmath.exp(-0.7j))]
    else:
        raise KeyError(key)
    cfg_adc = adc.ADCConfig(bits, 0.5)
    ims = (None, None)
    if imp == "impaired":
        ims = (an.Impairments(gain_offset=an.GainOffsetSpec(0.02, 3.0e-3), dither=an.DitherSpec("tpdf", 1.0, False, 7), transfer=an.transfer_random_dnl(cfg_adc, 0.2, 11)),
               an.Impairments(gain_offset=an.GainOffsetSpec(-0.01, -2.0e-3), dither=an.DitherSpec("tpdf", 1.0, False, 8), transfer=an.transfer_random_dnl(cfg_adc, 0.2, 12)))
    elif imp == "dither":
        ims = (an.Impairments(dither=an.DitherSpec("tpdf", 1.0, False, 7)), an.Impairments(dither=an.DitherSpec("tpdf", 1.0, False, 9)))
    sc = ec.Scenario(K.sfcw_scene(specs, w, "vco"), FS, nrep * spb, 0.0, "b3_fmcw", None, None, ec.ADCSpec(cfg_adc, impairments_i=ims[0], impairments_q=ims[1]), (),
                     masked_policy="placeholder_zero")
    return ec.run(sc, with_truth=False), tuple(specs), spb


def kept_samples(run, spb, j):
    """ORACLE (simulation side): per-target analog beat samples of every repetition, shape (n_rep, J1 - J0)."""
    z = np.asarray(run.mixer.target_complex_difference_v)[j]
    nrep = z.size // spb
    return z[:nrep * spb].reshape(nrep, spb)[:, J0:J1]


def bin_value(x, f_bin_hz, name="hann"):
    """Windowed single-frequency transform of the kept samples of every repetition (direct numpy sum): sum_n w x e^{-j 2 pi f n / f_s} / sum w."""
    w = K.np_window(name, x.shape[1])
    n = np.arange(x.shape[1])
    return (x * (w * np.exp(-2j * math.pi * f_bin_hz * n / FS))[None, :]).sum(axis=1) / np.sum(w)


def sigma_g2_s2(a):
    """Variance (s^2) of g = w a about its centroid, and the centroid shift from the window centre (s): independent numpy."""
    w = K.np_window("hann", J1 - J0)
    g = w * a
    n = np.arange(J1 - J0)
    xi = np.sum(g * n) / np.sum(g)
    return float(np.sum(g * (n - xi) ** 2) / np.sum(g)) / FS ** 2, float((xi - np.sum(w * n) / np.sum(w)) / FS)


def series_budget(run, spb, d, x_r=X_R, f=FM, j=0):
    """DERIVED budget of |x_hat - truth| for the target j: curvature of the window average 1/2 x_r omega^2 sigma_g^2, quadratic range-video term kappa x_r^2 (E8c), the off-bin residual
    of the first-order time correction (v dt x loss) and the worst-case quantization bound of the bin value."""
    a = np.mean(np.abs(kept_samples(run, spb, j)), axis=0)
    sg2, _ = sigma_g2_s2(a)
    lead = 0.5 * x_r * (2.0 * math.pi * f) ** 2 * sg2
    f_eff = C0 / d.wavelength_m
    kappa = S / (C0 * f_eff) * x_r ** 2
    dt = S * sg2 / f_eff
    t_res = 2.0 * math.pi * f * x_r * dt * 0.02                       # off-bin loss <= 2 % (OFFBIN_LOSS_WARN: the grid is 30 x finer than the window length)
    quant = K.quant_phase_bound_m(run.record.delta_v["i"], float(np.min(np.abs(d.magnitude_v))), d.wavelength_m)
    return lead + kappa + t_res + quant + 1.0e-9, lead, quant


def truth(d, r0=R0, x_r=X_R, f=FM, phi=PHI):
    return K.truth_at(np.asarray(d.t_s), r0, x_r, f, phi)


# ======================================================================================================== the sawtooth, ideal 12-bit
@pytest.fixture(scope="module")
def saw16():
    run, specs, spb = fmcw_run("saw", "single", 16)
    return run, spb, M.displacement_from_fmcw(run.record, **fmcw_kw("saw", "sawtooth"))


def test_sawtooth_lab_case_systematics_at_16_bits_are_the_derived_terms(saw16):
    run, spb, d = saw16
    budget, lead, quant = series_budget(run, spb, d)
    err = float(np.max(np.abs(np.asarray(d.displacement_m) - truth(d))))
    assert err <= budget, (err, budget, lead, quant)
    assert err < 1.0e-6 * 3 and d.indicators.taper_applied is True and d.indicators.taper_amplitude_ratio == pytest.approx(1.19, abs=0.01)
    fit = M.fit_oscillation(d, f_bracket_hz=(0.1, 0.4), t_ref_s=0.0)
    assert abs(fit.amplitude_m - X_R) <= lead + quant + 1.0e-9 and abs(fit.f_hz - FM) <= 1.0e-5 * FM and abs(K.wrap(fit.phase_rad - PHI)) <= 1.0e-3
    assert fit.periods == pytest.approx(5.0, abs=1e-3) and fit.status == "EVALUATED" and d.ambiguity_status == "OBSERVED_STEPS_BELOW_LIMIT"
    assert d.indicators.migration_status == "WITHIN_CELL" and d.indicators.doppler_status == "UNKNOWN_BOUND"


def test_the_demonstrated_defect_the_taper_shifts_the_effective_carrier_by_the_derived_relative_amount(saw16):
    """Without taper_correction the E8c effective carrier ignores the amplitude taper a ~ 1 / f_TX of the beat: the amplitude error is x_r (S shift / f_eff), which dsp_motion reports
    (taper_carrier_shift_rel) and warns about; the independent numpy centroid of the E5 per-target amplitudes reproduces the shift."""
    run, spb, d_t = saw16
    d_0 = M.displacement_from_fmcw(run.record, **fmcw_kw("saw", "sawtooth", taper_correction=False))
    a = np.mean(np.abs(kept_samples(run, spb, 0)), axis=0)
    sg2, shift_np = sigma_g2_s2(a)
    f_eff = C0 / d_0.wavelength_m
    rel_np = S * shift_np / f_eff
    ind = d_0.indicators
    assert ind.taper_applied is False and ind.taper_centroid_shift_s == pytest.approx(shift_np, rel=2e-3) and ind.taper_carrier_shift_rel == pytest.approx(rel_np, rel=2e-3)
    assert any("AMPLITUDE TAPER" in w for w in d_0.warnings) and not any("AMPLITUDE TAPER" in w for w in d_t.warnings)
    f0 = M.fit_oscillation(d_0, f_bracket_hz=(0.1, 0.4))
    ft = M.fit_oscillation(d_t, f_bracket_hz=(0.1, 0.4))
    assert f0.amplitude_m - X_R == pytest.approx(X_R * rel_np, rel=0.03)               # the uncorrected amplitude error IS the derived relative shift (-1.04e-3 of 3 mm)
    assert abs(f0.amplitude_m - X_R) > 50.0 * abs(ft.amplitude_m - X_R)               # the correction removes it (3.1e-6 -> 2e-8 m)
    # the corrected carrier / time axis: the Doppler quadratic shift S sigma_g^2 / f_eff and the taper shift cancel for a ~ 1/f exactly at first order (observed 9e-11 s of 9.9e-5 s)
    assert abs(d_t.indicators.time_correction_s) < 0.01 * abs(shift_np) and d_t.wavelength_m != d_0.wavelength_m
    assert d_t.wavelength_m == pytest.approx(M.effective_wavelength_fmcw(carrier(SAW, KEEP, "sawtooth") + S * shift_np, S, d_t.indicators.bin_range_m, c_mps=C0), rel=5e-3)


def test_taper_correction_is_opt_in_refused_for_real_records_and_inert_for_a_flat_beat():
    """Backward compatibility and contract: the default is the E8c behaviour; a REAL record REFUSES taper_correction ('taper_correction'); for a beat of constant amplitude (the E3b ideal
    phasor, no receive chain) the measured taper shift is zero to the rounding of the mean and the two results agree to 1e-9 m."""
    spec = mt.MotionTargetSpec(mt.SinusoidalTrajectory(R0, X_R, FM, PHI, 0.0), 1.0, 1.0)
    cfg = ms.MotionSceneConfig(SAW, None, None, 1.0, (spec,), "exact", None, 0.0, C0)
    t = np.arange(1250 * 40) / FS
    z = np.asarray(ms.simulate(cfg, t).stage3.phasor)
    rec = R.from_arrays(np.where(np.isfinite(z), z, 0.0), FS, 0.0)
    off = M.displacement_from_fmcw(rec, **fmcw_kw("saw", "sawtooth", taper_correction=False))
    on = M.displacement_from_fmcw(rec, **fmcw_kw("saw", "sawtooth", taper_correction=True))
    assert abs(off.indicators.taper_centroid_shift_s) < 1e-12 and abs(off.indicators.taper_carrier_shift_rel) < 1e-8 and off.indicators.taper_amplitude_ratio == pytest.approx(1.0, abs=1e-9)
    assert not any("AMPLITUDE TAPER" in w for w in off.warnings)
    assert np.max(np.abs(np.asarray(on.displacement_m) - np.asarray(off.displacement_m))) <= 1.0e-9
    real = R.from_arrays(np.where(np.isfinite(z), z, 0.0).real, FS, 0.0)
    with pytest.raises(M.MotionRefusal) as e:
        M.displacement_from_fmcw(real, **fmcw_kw("saw", "sawtooth", beat_sign=-1))
    assert e.value.parameter == "taper_correction" and "only for an I/Q record" in str(e.value)       # the dedicated real-record guard, not the zero-amplitude one
    with pytest.raises(M.MotionRefusal) as e:
        M.displacement_from_fmcw(rec, **fmcw_kw("saw", "sawtooth", taper_correction=1))
    assert e.value.parameter == "taper_correction"
    ind = M.displacement_from_fmcw(real, **fmcw_kw("saw", "sawtooth", beat_sign=-1, taper_correction=False)).indicators
    assert np.isnan(ind.taper_centroid_shift_s) and np.isnan(ind.taper_carrier_shift_rel)         # |x| of a real beat is not its amplitude: NOT_EVALUATED, never a number


# ====================================================================================================== quantization floor / impairments
@pytest.mark.parametrize("bits", (8, 10, 12))
def test_quantization_floor_against_the_recovered_amplitude_error(bits):
    """Amplitude error against the ADC resolution. The deterministic bound (bin error <= Delta / sqrt 2 per sample) always covers. The CRB-type MODEL (white noise, Delta^2/12 per channel,
    declared) describes the undithered quantizer fairly at 8-12 bit (observed |error + curvature| / sigma = 1.6, 0.3, 2.0): EMPIRICAL assertion 5 sigma (the same bound as the dithered record)."""
    run, specs, spb = fmcw_run("saw", "single", bits)
    delta = run.record.delta_v["i"]
    d = M.displacement_from_fmcw(run.record, **fmcw_kw("saw", "sawtooth"))
    fit = M.fit_oscillation(d, f_bracket_hz=(0.1, 0.4), t_ref_s=0.0)
    budget, lead, quant = series_budget(run, spb, d)
    assert abs(fit.amplitude_m - X_R) <= budget
    dn = M.displacement_from_fmcw(run.record, **fmcw_kw("saw", "sawtooth", noise_variance_v2=2.0 * delta ** 2 / 12.0))
    fn = M.fit_oscillation(dn, f_bracket_hz=(0.1, 0.4), t_ref_s=0.0)
    sig = fn.uncertainty.crb_std_amplitude_m
    assert dn.noise_status == "EVALUATED" and sig > 0.0
    assert abs(fit.amplitude_m - X_R + lead) <= 5.0 * sig, (bits, fit.amplitude_m - X_R, sig)


def test_the_quantization_error_decreases_with_resolution_to_the_systematic_floor():
    errs = []
    for bits in (8, 12, 16):
        run, specs, spb = fmcw_run("saw", "single", bits)
        d = M.displacement_from_fmcw(run.record, **fmcw_kw("saw", "sawtooth"))
        errs.append(float(np.max(np.abs(np.asarray(d.displacement_m) - truth(d)))))
    assert errs[0] > 2.0 * errs[1] > 0.0 and errs[1] > 2.0 * errs[2] and errs[2] < 5.0e-7


def test_dithered_quantizer_is_white_enough_for_the_crb_type_model():
    """TPDF dither of 1 LSB: per-channel variance Delta^2/12 + Delta^2/6, complex Delta^2/2: the fitted amplitude / frequency are within 5 sigma of the MODEL CRB (after the derived
    curvature offset); the same fit without dither violates it by far (previous test)."""
    run, specs, spb = fmcw_run("saw", "single", 12, "dither")
    delta = run.record.delta_v["i"]
    d = M.displacement_from_fmcw(run.record, **fmcw_kw("saw", "sawtooth", noise_variance_v2=0.5 * delta ** 2))
    fit = M.fit_oscillation(d, f_bracket_hz=(0.1, 0.4), t_ref_s=0.0)
    u = fit.uncertainty
    assert u.estimator_status == "EVALUATED"
    lead = series_budget(run, spb, d)[1]
    assert abs(fit.amplitude_m - X_R + lead) <= 5.0 * u.crb_std_amplitude_m, (fit.amplitude_m - X_R, u.crb_std_amplitude_m)
    assert abs(fit.f_hz - FM) <= 5.0 * u.crb_std_f_hz + 1e-9 and abs(K.wrap(fit.phase_rad - PHI)) <= 5.0 * u.crb_std_phase_rad + 1e-5


def test_adc_impairments_stay_inside_the_derived_bound():
    """E7 gain (+2 % / -1 %), offset (3 / -2 mV), TPDF dither, random DNL per channel. DERIVED terms: the conversion error bound per sample (0.5 + 1 LSB dither + max |INL| of the transfer
    curves: oracle), the leakage of the constant offset into the line bin (Hann window DTFT at the beat frequency, numpy) and the image of the gain imbalance at the mirror frequency
    (|b / a| x Hann DTFT at 2 f_b)."""
    run, specs, spb = fmcw_run("saw", "single", 12, "impaired")
    d = M.displacement_from_fmcw(run.record, **fmcw_kw("saw", "sawtooth"))
    delta = ADC12.step_v
    inl = max(float(np.max(np.abs(np.asarray(an.static_linearity(an.transfer_random_dnl(adc.ADCConfig(12, 0.5), 0.2, s)).inl_absolute_lsb)))) for s in (11, 12))
    w = K.np_window("hann", J1 - J0)
    n = np.arange(J1 - J0)
    f_b = float(d.indicators.bin_freq_hz)
    off = (3.0e-3 - 2.0e-3j) * abs(np.sum(w * np.exp(-2j * math.pi * f_b * n / FS))) / np.sum(w)
    ba = abs((1.02 - 0.99) / (1.02 + 0.99))                      # |b / a| of the gain imbalance (gain I 1.02, gain Q 0.99)
    img = ba * abs(np.mean(np.abs(kept_samples(run, spb, 0)))) * abs(np.sum(w * np.exp(-2j * math.pi * 2.0 * f_b * n / FS))) / np.sum(w)
    e_conv = (0.5 + 1.0 + inl) * delta
    zmin = float(np.min(np.abs(d.magnitude_v))) * 0.97
    rho = (math.sqrt(2.0) * e_conv + abs(off) + img) / zmin
    bound = 2.0 * (d.wavelength_m / (4.0 * math.pi)) * math.asin(min(rho, 1.0)) + series_budget(run, spb, d)[1] + 1e-9
    err = float(np.max(np.abs(np.asarray(d.displacement_m) - truth(d))))
    assert err <= bound, (err, bound, inl)
    assert abs(off) < 1e-4 and img < 1e-4                         # the offset and the image leak < 1e-4 V into the line bin: the Hann window confines them (DERIVED, numbers of this scene)


# =========================================================================================================== second line / second target
def predicted_leak(run, spb, d, other, main=0):
    """First-order prediction of the leakage of the line `other` into the selected bin: -(lambda / 4 pi) Im(D_n / a_n) (series mean removed); ORACLE per-target beat samples and a direct
    numpy transform at the bin frequency of the result. Returns (prediction, rho_max, second-order bound)."""
    f_bin = float(d.indicators.bin_freq_hz)
    a = bin_value(kept_samples(run, spb, main), f_bin)
    dl = bin_value(kept_samples(run, spb, other), f_bin)
    u = dl / a
    pred = -(d.wavelength_m / (4.0 * math.pi)) * (np.imag(u) - np.mean(np.imag(u)))
    rho = float(np.max(np.abs(u)))
    return pred, rho, (d.wavelength_m / (4.0 * math.pi)) * 2.0 * rho ** 2 / (1.0 - rho)


def taper_terms(run, spb, d, j, x_r, f, phi, r0):
    """DERIVED error series of an estimate made WITHOUT the taper correction, for the target j (oracle amplitudes of the E5 per-target beat samples): the scale error rel x(t) with
    rel = S shift / f_eff and the time-axis error v(t) (t_true - t_applied), t_true = shift + S sigma_g^2 / f_eff (centroid shift + chirp-Doppler quadratic term of g), t_applied =
    the result's own time_correction_s. Returns the series (truth derivative closed form)."""
    a = np.mean(np.abs(kept_samples(run, spb, j)), axis=0)
    sg2, shift = sigma_g2_s2(a)
    f_eff = C0 / d.wavelength_m
    t_true = shift + S * sg2 / f_eff
    t_app = float(d.indicators.time_correction_s)
    t = np.asarray(d.t_s)
    tr = K.retarded_time(K.sin_range(r0, x_r, f, phi), t)
    x_series = K.sin_range(r0, x_r, f, phi)(tr)
    x_series = x_series - np.mean(x_series)
    v_series = 2.0 * math.pi * f * x_r * np.cos(2.0 * math.pi * f * tr + phi)
    return (S * shift / f_eff) * x_series + v_series * (t_true - t_app)


@pytest.mark.parametrize("key,other", (("static2", 1), ("osc2", 1)))
def test_second_line_hann_leakage_is_predicted_by_the_first_order_model(key, other):
    """A second line 2.5 cells away (a STATIC one, or a second OSCILLATING one at 0.35 Hz): its Hann-window leakage into the selected range bin is a complex constant (static) or a
    time-varying term (oscillating). Estimated WITHOUT the taper correction (the measured |beat| would be contaminated by the second line at first order in |u|, so the DERIVED taper
    terms of the clean target are used instead, `taper_terms`). The error series equals  -(lambda / 4 pi) Im(D / a) (oracle: the E5 per-target beat samples, direct numpy transform at the
    bin frequency) + the taper terms, up to the DERIVED residual: second order |u|^2 / (1 - |u|), curvature, quadratic range-video, time-correction residual, quantization bound (16 bit)."""
    run, specs, spb = fmcw_run("saw", key, 16)                       # 16 bit: the quantization error (2e-7 m) is far below the leakage effect, which is then what the model must explain
    d = M.displacement_from_fmcw(run.record, **fmcw_kw("saw", "sawtooth", taper_correction=False))
    pred, rho, second = predicted_leak(run, spb, d, other)
    tap = taper_terms(run, spb, d, 0, X_R, FM, PHI, R0)
    err = np.asarray(d.displacement_m) - truth(d)
    budget, lead, quant = series_budget(run, spb, d)
    resid = float(np.max(np.abs(err - (pred - np.mean(pred)) - tap)))
    assert resid <= second + budget, (resid, second, budget, rho)
    assert float(np.max(np.abs(pred))) > 1.0e-6 and 0.001 < rho < 0.1                      # the leakage is a REAL effect (> 1 um: 4x the 16-bit error floor) in the first-order domain
    assert resid <= 0.25 * float(np.max(np.abs(pred)))                                       # and the model EXPLAINS at least 75 % of it (EMPIRICAL; observed >= 85 %)
    assert float(np.max(np.abs(err - tap))) > 0.5 * float(np.max(np.abs(pred)))                 # without the leakage term the error would NOT be explained (control of the oracle)
    assert d.indicators.migration_status == "WITHIN_CELL" and abs(d.indicators.bin_range_m - R0) < 0.5 * CELL


def test_second_oscillating_line_is_recovered_with_its_own_frequency_and_amplitude():
    run, specs, spb = fmcw_run("saw", "osc2", 16)
    r2 = R0 + 2.5 * CELL
    d2 = M.displacement_from_fmcw(run.record, **fmcw_kw("saw", "sawtooth", range_m=r2, taper_correction=False))
    fit = M.fit_oscillation(d2, f_bracket_hz=(0.25, 0.5), t_ref_s=0.0)
    pred, rho, second = predicted_leak(run, spb, d2, 0, main=1)
    tap = taper_terms(run, spb, d2, 1, 2.0e-3, 0.35, 0.3, r2)
    budget, lead, quant = series_budget(run, spb, d2, x_r=2.0e-3, f=0.35, j=1)
    err = np.asarray(d2.displacement_m) - truth(d2, r2, 2.0e-3, 0.35, 0.3)
    resid = float(np.max(np.abs(err - (pred - np.mean(pred)) - tap)))
    assert resid <= second + budget, (resid, second, budget)
    assert resid <= 0.25 * float(np.max(np.abs(pred)))
    assert abs(fit.f_hz - 0.35) <= 5.0e-4 and abs(d2.indicators.bin_range_m - r2) < 0.5 * CELL
    # the amplitude: the leakage of the 3 mm / 0.2 Hz line is 18 um on this 2 mm line, an error the model predicts (a different frequency: it barely changes the fitted amplitude)
    assert abs(fit.amplitude_m - 2.0e-3) <= float(np.max(np.abs(pred))) + budget + 2.0e-3 * abs(d2.indicators.taper_carrier_shift_rel) + 1e-9

# ====================================================================================================================== the triangle
@pytest.mark.parametrize("ramp", ("triangle_up", "triangle_down"))
def test_triangle_up_and_down_ramps_recover_the_same_oscillation(ramp):
    """Up and down ramps are separate slow-time sequences (one sample per repetition per ramp, interval T_rep = 40 ms, 625 samples = 5 periods): the same 0.2 Hz motion within the
    derived budget; the sign of the time correction follows the sign of the slope (the Doppler quadratic shift S sigma^2 / f_eff is positive on the up ramp and negative on the down ramp,
    the amplitude taper shift is NEGATIVE on the up ramp (a ~ 1/f falls with time) and POSITIVE on the down ramp: their sum cancels for a ~ 1 / f_TX on both ramps)."""
    run, specs, spb = fmcw_run("tri", "single", 16)
    kw = fmcw_kw("tri", ramp)
    d = M.displacement_from_fmcw(run.record, **kw)
    # for the triangle the kept chirp window of the repetition: the budget terms use the slope-signed relations
    a = np.mean(np.abs(kept_samples_tri(run, spb, ramp)), axis=0)
    sg2, shift = sigma_g2_s2(a)
    f_eff = C0 / d.wavelength_m
    lead = 0.5 * X_R * (2.0 * math.pi * FM) ** 2 * sg2
    kappa = S / (C0 * f_eff) * X_R ** 2
    quant = K.quant_phase_bound_m(run.record.delta_v["i"], float(np.min(np.abs(d.magnitude_v))), d.wavelength_m)
    err = float(np.max(np.abs(np.asarray(d.displacement_m) - truth(d))))
    assert err <= lead + kappa + quant + 2.0 * math.pi * FM * X_R * S * sg2 / f_eff * 0.02 + 1e-9, err
    assert d.n == 625 and d.dt_s == pytest.approx(0.04, rel=1e-12) and d.route == "FMCW_SLOW_TIME_" + ramp.upper()
    fit = M.fit_oscillation(d, f_bracket_hz=(0.1, 0.4), t_ref_s=0.0)
    assert abs(fit.amplitude_m - X_R) <= lead + kappa + quant + 1e-9 and abs(fit.f_hz - FM) <= 1e-5 * FM and fit.periods == pytest.approx(5.0, abs=1e-3)
    sign = 1.0 if ramp == "triangle_up" else -1.0
    assert (d.indicators.taper_centroid_shift_s < 0) == (ramp == "triangle_up") and sign * d.indicators.taper_centroid_shift_s < 0
    assert abs(d.indicators.time_correction_s) < 0.05 * abs(d.indicators.taper_centroid_shift_s)


def kept_samples_tri(run, spb, ramp):
    z = np.asarray(run.mixer.target_complex_difference_v)[0]
    nrep = z.size // spb
    z = z[:nrep * spb].reshape(nrep, spb)
    j0, j1 = (J0, J1) if ramp == "triangle_up" else (int(round(KEEP_DN[0] * FS)), int(round(KEEP_DN[1] * FS)))
    return z[:, j0:j1]


def test_the_slow_time_entry_point_equals_the_fmcw_route_on_the_same_range_bin_series():
    """displacement_from_slow_time on the dsp_tf range-bin series equals displacement_from_fmcw (no time / taper correction, the same declared effective wavelength) bit for bit."""
    run, specs, spb = fmcw_run("saw", "single", 12)
    kw = fmcw_kw("saw", "sawtooth", taper_correction=False, time_correction=False)
    d1 = M.displacement_from_fmcw(run.record, **kw)
    lam = d1.wavelength_m
    kw2 = {k: v for k, v in kw.items() if k not in ("carrier_hz_at_window_centre",)}
    kw2["wavelength_m"] = lam
    d1b = M.displacement_from_fmcw(run.record, **kw2)
    rt = TF.range_time_map(run.record, t_rep_s=SAW.T_rep, t_keep_start_s=KEEP[0], t_keep_stop_s=KEEP[1], slope_hz_per_s=S, n_fft=NFFT, c_mps=C0)
    rbp = TF.range_bin_phase_series(rt, range_m=R0)
    d2 = M.displacement_from_slow_time(rbp.series, wavelength_m=lam, time_s=np.asarray(rbp.time_s, dtype=float), dc="none")
    assert np.array_equal(np.asarray(d1b.displacement_m), np.asarray(d2.displacement_m)) and np.array_equal(np.asarray(d1b.t_s), np.asarray(d2.t_s))
    assert np.array_equal(np.asarray(d1.displacement_m), np.asarray(d1b.displacement_m))          # the carrier route and the declared-wavelength route with the same lambda are the same computation


def test_an_oscillating_swept_echo_through_an_if_chain_is_still_refused_by_name():
    """Regression of R-OSC-SWEPT-IF (PB1 has not landed: no dependence on it): the refusal names the waveform."""
    from fmcwsim import if_cascade as cas, if_filter as flt
    chain = cas.IFChain(lpf=flt.design("butterworth", 2, 800.0))
    sc = ec.Scenario(K.sfcw_scene([K.osc_spec(R0, X_R, FM, PHI)], SAW, "vco"), FS, 400, 3 * 2.0 ** -24, "r", None, ec.IFSpec(chain, output_tolerance_v=5.0), None)
    with pytest.raises(Exception) as e:
        ec.run(sc)
    assert getattr(e.value, "parameter", None) == "waveform"



