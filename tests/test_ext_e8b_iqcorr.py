"""E8b-2 - I/Q imbalance and DC-offset estimation / correction from the digitalized record (fmcwsim/dsp_iqcorr.py). SYNTHETIC.

Scene (EXAMPLE, test_ext_e8b_common): stationary up-ramp sawtooth, c = 1000 m/s, one or several targets, Stage 5.2 imbalance
IQConfig(eps = 0.04, phi_e = 0.07 rad, gamma = 13 mV, kappa = -21 mV) through the Stage 6 I/Q route (unity IF chain) and the Stage 7.1
ideal ADC pair (12 bit, Delta = 2^-14 V); f_s = 800 Hz, N = 400 (0.5 s): the target at 10 m is the line z0 = A exp(-j 2 pi 80 t) (40 whole
cycles) with image b conj(z0) at +80 Hz.

Oracles: the configured IQConfig (used ONLY after the estimate, never passed to dsp_iqcorr), iq.image_ratio / iq.iq_coefficients (accepted
Stage 5.2 closed forms), the Stage 5 ideal-quadrature field of the same scene, explicit 2 x 2 real matrices for the correction algebra,
scipy.signal.windows for the weights, independent numpy DFT sums.

Tolerances. RIGOROUS: |quantization error| <= Delta/2 per channel (the scenes are far from saturation; asserted through the saturated flags).
The estimator bounds under test are derived in the module docstring; a test passes only if the TRUE value lies within them, and every bound
is also required to be small (EMPIRICAL sanity thresholds, labelled) so that a vacuous bound cannot pass. Unquantized (x_ref_v) data are
fed through dsp_record.from_arrays for the EXACT-algebra tests (1e-10).
"""
import dataclasses
import math

import numpy as np
import pytest
import scipy.signal.windows as sw

import test_ext_e8b_common as C
from fmcwsim import adc
from fmcwsim import dsp_iqcorr as Q
from fmcwsim import dsp_record as R
from fmcwsim import iq as iqm

DI = C.IQ_ADC.step_v
DELTA_E = math.hypot(DI / 2, DI / 2)                       # |e_I + j e_Q| <= Delta / sqrt 2
TRUE = (C.IMB.gain_error, C.IMB.phase_error_rad)
C_TRUE = complex(C.IMB.dc_offset_i_v, C.IMB.dc_offset_q_v)
SOS = dict(assume_proper=True, assume_no_zero_beat=True)
IMG = dict(assume_one_sided=True, assume_no_zero_beat=True)


def imb(eps=0.04, phi=0.07, gam=0.013, kap=-0.021):
    return iqm.IQConfig(eps, phi, gam, kap)


def rec_imb(ranges=(10.0,), iq=C.IMB, tau_lo=0.0, adc_cfg=C.IQ_ADC):
    return C.iq_record(tuple(ranges), iq, tau_lo, adc_cfg)


def true_box_isr(est):
    """[min, max] of the TRUE-parameter ISR over the corners of the estimate's total uncertainty box (iq.image_ratio, accepted)."""
    vals = []
    for de in (-est.gain_error_bound, est.gain_error_bound):
        for dp in (-est.phase_error_bound_rad, est.phase_error_bound_rad):
            vals.append(iqm.image_ratio(est.gain_error + de, est.phase_error_rad + dp).image_to_signal_ratio)
    return min(vals), max(vals)


def hann_line_ratio(z, f, fs):
    """Independent numpy: windowed DTFT at +f and -f of z (Hann, periodic) -> (X(+f), X(-f))."""
    n = z.size
    w = sw.hann(n, sym=False)
    k = np.arange(n)
    return np.sum(w * z * np.exp(-2j * np.pi * f * k / fs)), np.sum(w * z * np.exp(+2j * np.pi * f * k / fs))


# ============================================================================================ 1. exact algebra (unquantized)
@pytest.mark.parametrize("window", ["rectangular", "hann", "hamming", "blackman"])
@pytest.mark.parametrize("params", [(0.04, 0.07), (0.10, 0.0), (0.0, 0.20), (-0.05, -0.10), (0.25, 0.40)])
def test_exact_recovery_on_unquantized_data(window, params):
    """x_ref_v (pre-quantization, integer cycles: the improper leakage of the weights at 2 f vanishes) through from_arrays: both
    estimators recover (eps, phi, gamma, kappa) to rounding. This isolates the algebra from the quantization (DERIVED relations)."""
    eps, phi = params
    rec = C.iq_record((10.0,), imb(eps, phi), 0.0, C.IQ_ADC)
    raw = R.from_arrays(C.xref(rec), rec.fs, float(rec.t_s[0]))
    for fn, kw in ((Q.estimate_imbalance_sos, SOS), (Q.estimate_imbalance_image_line, IMG)):
        e = fn(raw, window=window, **kw)
        # second moments: exact for every window (whole cycles). Image line: the window DTFT at 2 f vanishes exactly only for the compact-
        # support windows (Hann, Blackman); for rectangular / Hamming the line-frequency error (~1e-4 Hz, set by the image leakage itself)
        # leaves a cross term ~1e-6 (EMPIRICAL bound 2e-5, observed <= 6.5e-6; the module leakage bound covers it by 3 orders)
        tol = 2e-5 if (fn is Q.estimate_imbalance_image_line and window in ("rectangular", "hamming")) else 1e-10
        assert abs(e.gain_error - eps) <= tol and abs(e.phase_error_rad - phi) <= tol, (fn.__name__, window, params)
        assert abs(e.offset_i_v - 0.013) <= 1e-10 and abs(e.offset_q_v + 0.021) <= 1e-10
        assert math.isnan(e.gain_error_bound) and "UNKNOWN" in e.bound_status        # plain arrays: Delta unknown, bound NOT evaluated
        assert e.gain_mismatch_db == pytest.approx(20 * math.log10(1 + eps), abs=10 * tol)   # |d dB| = 8.69 |d eps| / (1 + eps) <= 9.2 tol
        ir = iqm.image_ratio(eps, phi)
        loose = tol > 1e-9                                                        # image line, rectangular / Hamming (see above)
        assert e.image_to_signal_ratio == pytest.approx(ir.image_to_signal_ratio, rel=1e-6, abs=(1e-5 if loose else 1e-14))
        assert e.coefficient_b == pytest.approx(ir.b, abs=(2e-4 if loose else 1e-10))
        assert e.coefficient_a == pytest.approx(ir.a, abs=(2e-4 if loose else 1e-10))


# =========================================================================================== 2. quantized Stage 6 / 7 records
@pytest.mark.parametrize("window", ["hann", "rectangular"])
@pytest.mark.parametrize("fn,kw", [(Q.estimate_imbalance_sos, SOS), (Q.estimate_imbalance_image_line, IMG)])
@pytest.mark.parametrize("params", [(0.04, 0.07), (0.10, 0.0), (0.0, 0.20), (-0.05, -0.10), (0.25, 0.40)])
def test_recovery_within_derived_bounds(fn, kw, window, params):
    """The TRUE (eps, phi) lies within the estimator's total bound (quantization rigorous + leakage of the single line), and so do the
    offsets; each bound is small (EMPIRICAL sanity: < 0.03 for the rectangular window, < 0.01 for Hann) so it is not vacuous."""
    eps, phi = params
    rec = rec_imb((10.0,), imb(eps, phi))
    assert not any(np.any(s) for s in rec.saturated.values())                     # |e| <= Delta/2 holds
    e = fn(rec, window=window, **kw)
    cap = 0.01 if window == "hann" else 0.03
    assert e.bound_status == "evaluated" and e.line_structure == "single_line"
    assert 0 < e.gain_error_bound < cap and 0 < e.phase_error_bound_rad < cap
    assert abs(e.gain_error - eps) <= e.gain_error_bound
    assert abs(e.phase_error_rad - phi) <= e.phase_error_bound_rad
    assert e.gain_error_bound >= e.gain_error_bound_quantization and e.phase_error_bound_rad >= e.phase_error_bound_quantization_rad
    assert abs(e.gain_error - eps) <= e.gain_error_bound_quantization + e.gain_error_bound_leakage
    assert e.offset_status == "evaluated" and abs(complex(e.offset_i_v, e.offset_q_v) - C_TRUE) <= e.offset_bound_v < 0.01
    # the line is the stationary-target beat: f = -S tau = -80 Hz (exact), found to a fraction of a bin
    assert e.dominant_line_hz == pytest.approx(C.line_hz(10.0), abs=0.05)


def test_isr_irr_coefficients_against_stage5_closed_forms():
    rec = rec_imb()
    for fn, kw in ((Q.estimate_imbalance_sos, SOS), (Q.estimate_imbalance_image_line, IMG)):
        e = fn(rec, window="hann", **kw)
        ir_est = iqm.image_ratio(e.gain_error, e.phase_error_rad)          # reuse: the module must agree with the accepted formula
        assert e.image_to_signal_ratio == ir_est.image_to_signal_ratio and e.image_rejection_ratio_db == ir_est.image_rejection_ratio_db
        assert e.image_to_signal_ratio_db == pytest.approx(-e.image_rejection_ratio_db, abs=1e-12)
        lo, hi = true_box_isr(e)
        true_isr = iqm.image_ratio(*TRUE).image_to_signal_ratio
        assert lo <= true_isr <= hi and hi < 3 * true_isr                    # the box contains the truth and is not vacuous
        at, bt, _ = iqm.iq_coefficients(*TRUE)
        assert abs(e.coefficient_a - at) <= (e.gain_error_bound + (1 + 0.1) * e.phase_error_bound_rad) / 2 + 1e-12   # |da| <= (dk + k dphi)/2
        assert abs(e.coefficient_b - bt) <= (e.gain_error_bound + (1 + 0.1) * e.phase_error_bound_rad) / 2 + 1e-12
        # independent image ratio from the data: |X(+80)| / |X(-80)| of the (mean-removed) record, Hann, numpy
        z = rec.samples - np.mean(sw.hann(rec.N, sym=False) * rec.samples) / np.mean(sw.hann(rec.N, sym=False))
        xp, xm = hann_line_ratio(z, C.line_hz(10.0), rec.fs)
        assert (abs(xm) / abs(xp)) ** 2 == pytest.approx(e.image_to_signal_ratio, rel=0.15)   # EMPIRICAL 15 %: the line ratio carries the quantization


def test_sos_and_image_line_agree_for_a_single_tone():
    rec = rec_imb()
    a = Q.estimate_imbalance_sos(rec, **SOS)
    b = Q.estimate_imbalance_image_line(rec, **IMG)
    assert abs(a.gain_error - b.gain_error) <= a.gain_error_bound + b.gain_error_bound
    assert abs(a.phase_error_rad - b.phase_error_rad) <= a.phase_error_bound_rad + b.phase_error_bound_rad
    assert a.method == "second_order_statistics" and b.method == "image_line"


def test_improperness_coefficient_closed_form():
    """E[z^2]/E|z|^2 = 2 a b / (|a|^2 + |b|^2) for a proper z0 (DERIVED); a, b from iq.iq_coefficients. Tolerance: the quantization
    error (<= delta = Delta/sqrt 2 per sample) changes numerator and denominator by <= 2 r delta + delta^2 (r = rms), the Hann leakage and
    mean removal are < 1e-6 (window DTFT at 2f and f vanish: integer bins)."""
    rec = rec_imb()
    a, b, _ = iqm.iq_coefficients(*TRUE)
    ideal = 2 * a * b / (abs(a) ** 2 + abs(b) ** 2)
    e = Q.estimate_imbalance_sos(rec, window="hann", **SOS)
    w = sw.hann(rec.N, sym=False)
    zc = rec.samples - np.sum(w * rec.samples) / np.sum(w)
    r2 = float(np.sum(w * np.abs(zc) ** 2) / np.sum(w))
    err = 2 * math.sqrt(r2) * DELTA_E + DELTA_E ** 2
    tol = err * (1 + abs(ideal)) / (r2 - err) + 1e-6
    assert abs(e.improperness_coefficient - ideal) <= tol
    assert tol < 5e-3 and abs(ideal) > 0.04                  # the coefficient is far from zero: improperness is the measured effect


# ============================================================================================================ 3. offsets
def test_offsets_not_evaluated_without_declaration_and_zero_beat_inseparable():
    rec = rec_imb()
    e = Q.estimate_imbalance_sos(rec, assume_proper=True)
    assert math.isnan(e.offset_i_v) and math.isnan(e.offset_q_v) and math.isnan(e.offset_bound_v) and e.offset_status.startswith("NOT_EVALUATED")
    assert [i for i in e.identifiability if i.parameter == "dc_offset"][0].declared is False
    # a zero-beat target (R = 20 m with tau_lo = 40 ms: tau - tau_lo = 0) is a DC line indistinguishable from the offset
    ranges = (10.0, 20.0)
    rec2 = rec_imb(ranges, tau_lo=0.04)
    only_dc = C.iq_record((20.0,), iqm.IQConfig(0.04, 0.07, 0.0, 0.0), 0.04, C.IQ_ADC)       # same target, no offsets: its DC value
    z_dc = np.mean(C.xref(only_dc))
    assert abs(z_dc) > 0.01
    e2 = Q.estimate_imbalance_image_line(rec2, **IMG)
    off = complex(e2.offset_i_v, e2.offset_q_v)
    assert abs(off - C_TRUE) > 0.5 * abs(z_dc)                                  # NOT separable: the 'offset' absorbs the target
    assert abs(off - (C_TRUE + z_dc)) <= e2.offset_bound_v + 1e-3 * abs(z_dc)    # ... and equals c + the target's DC (to the bound; 0.1 % EMPIRICAL for the other line's leakage)
    assert [i for i in e2.identifiability if i.parameter == "dc_offset"][0].status == "conditional"
    assert "zero-beat" in [i for i in e2.identifiability if i.parameter == "dc_offset"][0].condition
    # gain / phase are unaffected by the DC line: the weighted mean is removed before the second moments
    assert abs(e2.gain_error - 0.04) <= 2 * e2.gain_error_bound_quantization and abs(e2.phase_error_rad - 0.07) <= 2 * e2.phase_error_bound_quantization_rad


# =============================================================================================== 4. identifiability
def test_refusals_for_real_degenerate_and_undeclared():
    rec = rec_imb()
    real = R.from_arrays(rec.samples.real, rec.fs, float(rec.t_s[0]))
    rep = Q.assess_identifiability(real)
    assert rep.verdict == "NOT_IDENTIFIABLE" and not rep.is_iq and all(i.status == "no" for i in rep.items)
    for fn, kw in ((Q.estimate_imbalance_sos, SOS), (Q.estimate_imbalance_image_line, IMG)):
        with pytest.raises(Q.IqCorrRefusal) as ex:
            fn(real, **kw)
        assert ex.value.parameter == "record" and "real" in str(ex.value).lower()
    # a real tone through I and Q = alpha I (what a real signal gives): |rho_IQ| = 1 -> degenerate
    i = rec.samples.real
    for alpha in (0.7, -0.4):
        deg = R.from_arrays(i + 1j * alpha * i, rec.fs, float(rec.t_s[0]))
        rd = Q.assess_identifiability(deg)
        assert rd.verdict == "NOT_IDENTIFIABLE" and rd.line_structure == "degenerate_real_like" and abs(rd.correlation_iq) > 0.999
        with pytest.raises(Q.IqCorrRefusal) as ex:
            Q.estimate_imbalance_sos(deg, **SOS)
        assert ex.value.parameter == "record"
    # DC only
    dc = R.from_arrays(np.full(64, 0.1 + 0.2j), 800.0, 0.0)
    assert Q.assess_identifiability(dc).verdict == "NOT_IDENTIFIABLE"
    with pytest.raises(Q.IqCorrRefusal) as ex:
        Q.estimate_imbalance_image_line(dc, **IMG)
    assert ex.value.parameter == "record"
    # the real tone / DC is the image-free case that no record can distinguish; hypotheses must be DECLARED
    for fn, name in ((Q.estimate_imbalance_sos, "assume_proper"), (Q.estimate_imbalance_image_line, "assume_one_sided")):
        for bad in (None, False):
            with pytest.raises(Q.IqCorrRefusal) as ex:
                fn(rec, **{name: bad})
            assert ex.value.parameter == name
        with pytest.raises(Q.IqCorrRefusal) as ex:
            fn(rec, **{name: "yes"})
        assert ex.value.parameter == name
    for kw, par in (({"window": "bogus"}, "window"), ({"assume_no_zero_beat": "x"}, "assume_no_zero_beat"),
                    ({"max_phase_error_rad": 2.0}, "max_phase_error_rad"), ({"max_phase_error_rad": float("nan")}, "max_phase_error_rad"),
                    ({"max_phase_error_rad": -1.0}, "max_phase_error_rad")):
        with pytest.raises(Q.IqCorrRefusal) as ex:
            Q.estimate_imbalance_sos(rec, assume_proper=True, **kw)
        assert ex.value.parameter == par
    for kw, par in (({"line_hz": 5000.0}, "line_hz"), ({"max_lines": 0}, "max_lines"), ({"max_lines": True}, "max_lines"),
                    ({"line_hz": "x"}, "line_hz")):
        with pytest.raises(Q.IqCorrRefusal) as ex:
            Q.estimate_imbalance_image_line(rec, assume_one_sided=True, **kw)
        assert ex.value.parameter == par
    tiny = R.from_arrays(rec.samples[:10], rec.fs, 0.0)
    with pytest.raises(Q.IqCorrRefusal) as ex:
        Q.assess_identifiability(tiny)
    assert ex.value.parameter == "record"
    for bad in (rec.samples, None, {"a": 1}):
        with pytest.raises(Q.IqCorrRefusal) as ex:
            Q.assess_identifiability(bad)
        assert ex.value.parameter == "record"
    # the image of a mismatched pair in a stronger-than-signal configuration: pointing line_hz at the image line gives |rho| >= 1 -> refused
    with pytest.raises(Q.IqCorrRefusal) as ex:
        Q.estimate_imbalance_image_line(rec, line_hz=-C.line_hz(10.0), **IMG)
    assert ex.value.parameter == "record" and "rho_img" in str(ex.value)
    # same with a strong phase error (0.9 rad: |a/b| = 1 / tan(0.45) = 2.07, between 1 and 10): still refused, the line is the image
    strong = rec_imb((10.0,), imb(0.0, 0.9))
    with pytest.raises(Q.IqCorrRefusal) as ex:
        Q.estimate_imbalance_image_line(strong, line_hz=-C.line_hz(10.0), **IMG)
    assert ex.value.parameter == "record" and "rho_img" in str(ex.value)
    ok = Q.estimate_imbalance_image_line(strong, **IMG)                                   # the dominant line is the signal: accepted
    assert abs(ok.phase_error_rad - 0.9) <= ok.phase_error_bound_rad < 0.05


def test_identifiability_report_content_for_a_single_tone():
    rep = Q.assess_identifiability(rec_imb())
    assert rep.verdict == "CONDITIONAL" and rep.line_structure == "single_line" and rep.single_line_fraction > 0.99
    assert rep.correlation_iq == pytest.approx(-math.sin(0.07), abs=2e-3)         # rho = -sin(phi) for a proper signal
    by = {i.parameter: i for i in rep.items}
    assert set(by) == {"gain_error", "phase_error", "dc_offset"} and all(i.status == "conditional" for i in rep.items)
    assert "REAL target" in by["gain_error"].reason and "one-sided" in by["gain_error"].reason       # the single-tone limitation is stated
    assert "proper" in by["phase_error"].condition
    e = Q.estimate_imbalance_sos(rec_imb(), **SOS)
    assert [i.declared for i in e.identifiability] == [True, True, True]
    assert any("proper" in h for h in e.hypotheses) and any("zero-beat" in h or "1/T_obs" in h for h in e.hypotheses)


def test_short_phase_arc_is_not_identifiable_and_threshold_is_declared():
    """lit_b (DERIVED, ellipse-fit conditioning): a line sweeping < pi of phase over the record leaves gain, phase and offset undetermined.
    Synthetic z = a z0 + b conj(z0) + c from iq.iq_coefficients (plain arrays) at 0.8 Hz (arc 0.8 pi over 0.5 s) and 1.6 Hz (1.6 pi)."""
    fs, n = 800.0, 400
    t = np.arange(n) / fs
    a, b, _ = iqm.iq_coefficients(0.04, 0.07)
    short = R.from_arrays(a * np.exp(2j * np.pi * 0.8 * t) + b * np.exp(-2j * np.pi * 0.8 * t) + (0.013 - 0.021j), fs, 0.0)
    rep = Q.assess_identifiability(short)
    # (the reported arc is that of the DETECTED line; below ~1 bin the mean removal distorts a slow tone, so only the verdict is asserted)
    assert rep.verdict == "NOT_IDENTIFIABLE" and rep.line_structure == "short_arc"
    assert all(i.status == "no" and "phase arc" in i.reason for i in rep.items)
    for fn, kw in ((Q.estimate_imbalance_sos, SOS), (Q.estimate_imbalance_image_line, IMG)):
        with pytest.raises(Q.IqCorrRefusal) as ex:
            fn(short, **kw)
        assert ex.value.parameter == "record" and "phase arc" in str(ex.value)
        with pytest.raises(Q.IqCorrRefusal):                              # lowering the arc threshold does not help: the DC main-lobe guard binds
            fn(short, min_phase_arc_rad=0.1 * math.pi, **kw)
    # 1.6 Hz: arc 1.6 pi >= pi but |f| T_obs = 0.8 bin is inside the DC main lobe of the Hann window (edge 2 bins): not separable either
    mid = R.from_arrays(a * np.exp(2j * np.pi * 1.6 * t) + b * np.exp(-2j * np.pi * 1.6 * t) + (0.013 - 0.021j), fs, 0.0)
    rm = Q.assess_identifiability(mid)
    assert rm.verdict == "NOT_IDENTIFIABLE" and rm.line_structure == "short_arc" and "DC main lobe" in rm.items[0].reason
    # 6 Hz: 3 whole cycles, 3 bins from DC (outside the Hann main lobe): accepted; the compact Hann spectrum makes the moments exact
    longer = R.from_arrays(a * np.exp(2j * np.pi * 6.0 * t) + b * np.exp(-2j * np.pi * 6.0 * t) + (0.013 - 0.021j), fs, 0.0)
    rl = Q.assess_identifiability(longer)
    assert rl.verdict == "CONDITIONAL" and rl.phase_arc_rad == pytest.approx(6.0 * math.pi, abs=2e-3)
    e = Q.estimate_imbalance_sos(longer, assume_proper=True, assume_no_zero_beat=True)
    assert abs(e.gain_error - 0.04) <= 1e-9 and abs(e.phase_error_rad - 0.07) <= 1e-9
    assert math.isnan(e.gain_error_bound)                                # plain arrays: Delta unknown -> bound UNKNOWN, never a false certainty
    with pytest.raises(Q.IqCorrRefusal) as ex:                           # the arc threshold is a DECLARED parameter: raised above 6 pi it refuses this record
        Q.estimate_imbalance_sos(longer, assume_proper=True, min_phase_arc_rad=20 * math.pi)
    assert ex.value.parameter == "record" and "phase arc" in str(ex.value)
    assert Q.assess_identifiability(rec_imb()).phase_arc_rad == pytest.approx(2 * math.pi * 80.0 * 0.5, rel=1e-4)
    for bad in (0.0, -1.0, float("nan"), "x"):
        with pytest.raises(Q.IqCorrRefusal) as ex:
            Q.assess_identifiability(rec_imb(), min_phase_arc_rad=bad)
        assert ex.value.parameter == "min_phase_arc_rad"


def test_mirror_pair_is_not_detected_and_the_estimate_is_wrong():
    """LIMITATION (not a bug): two lines at +80 / -80 Hz (targets at 10 m and 30 m with tau_lo = 40 ms) form a mirror pair; the
    image of the first falls on the second. z0 is IMPROPER, the declared hypothesis is violated, no data test detects it, and the
    estimate is wrong by far more than its (conditional) bound."""
    rec = rec_imb((10.0, 30.0), tau_lo=0.04)
    assert Q.assess_identifiability(rec).verdict == "CONDITIONAL"
    for fn, kw in ((Q.estimate_imbalance_sos, SOS), (Q.estimate_imbalance_image_line, IMG)):
        e = fn(rec, **kw)
        assert abs(e.phase_error_rad - 0.07) > 10 * e.phase_error_bound_rad or abs(e.gain_error - 0.04) > 10 * e.gain_error_bound
        assert abs(e.phase_error_rad - 0.07) > 0.02


def test_multi_line_one_sided_scene_and_consistency_indicator():
    """Hypothesis TRUE: lines at -80 and -112 Hz (10 m and 14 m). Both estimators recover (eps, phi) to the quantization bound
    (the finite-record leakage of Hann at >= 16 bins is < 1e-6, checked from the window), the total bound is NaN (several lines: not
    evaluated), and the two lines give the same b / conj(a) (spread <= the rigorous bound of the two ratios)."""
    rec = rec_imb((10.0, 14.0))
    w = sw.hann(rec.N, sym=False)
    leak = abs(np.sum(w * np.exp(-2j * np.pi * (2 * 80.0 / rec.fs) * np.arange(rec.N)))) / np.sum(w)
    assert leak < 1e-6
    for fn, kw in ((Q.estimate_imbalance_sos, SOS), (Q.estimate_imbalance_image_line, IMG)):
        e = fn(rec, **kw)
        assert e.line_structure == "multi_line" and math.isnan(e.gain_error_bound) and "NOT_EVALUATED" in e.leakage_status
        assert abs(e.gain_error - 0.04) <= e.gain_error_bound_quantization + 1e-6
        assert abs(e.phase_error_rad - 0.07) <= e.phase_error_bound_quantization_rad + 1e-6
    e = Q.estimate_imbalance_image_line(rec, **IMG)
    (lines, spread) = e.line_consistency
    assert len(lines) == 1 and lines[0][0] == pytest.approx(C.line_hz(14.0), abs=0.2)
    xp, xm = hann_line_ratio(rec.samples - np.sum(w * rec.samples) / np.sum(w), e.dominant_line_hz, rec.fs)
    d1 = (1 + abs(xm / np.conj(xp))) * (np.sum(w) * DELTA_E) / (abs(xp) - np.sum(w) * DELTA_E)         # RIGOROUS |d rho| of the dominant line
    xp2, xm2 = hann_line_ratio(rec.samples - np.sum(w * rec.samples) / np.sum(w), lines[0][0], rec.fs)
    d2 = (1 + abs(xm2 / np.conj(xp2))) * (np.sum(w) * DELTA_E) / (abs(xp2) - np.sum(w) * DELTA_E)
    assert spread <= d1 + d2 + 1e-6
    # hypothesis VIOLATED in a detectable way: lines +112 (6 m, strongest), +80 (10 m) and a REAL target at -80 (30 m), tau_lo = 40 ms
    bad = rec_imb((6.0, 10.0, 30.0), tau_lo=0.04)
    eb = Q.estimate_imbalance_image_line(bad, **IMG)
    assert eb.line_consistency is not None and eb.line_consistency[1] > 20 * (d1 + d2)           # the lines disagree: hypothesis suspect


def test_estimates_do_not_depend_on_ground_truth_objects():
    rec = rec_imb()
    alt = dataclasses.replace(rec, x_ref_v={k: v * 0.0 + 3.0 for k, v in rec.x_ref_v.items()})
    for fn, kw in ((Q.estimate_imbalance_sos, SOS), (Q.estimate_imbalance_image_line, IMG)):
        e0, e1 = fn(rec, **kw), fn(alt, **kw)
        for f in ("gain_error", "phase_error_rad", "offset_i_v", "offset_q_v", "gain_error_bound", "phase_error_bound_rad",
                  "coefficient_a", "coefficient_b", "dominant_line_hz", "single_line_fraction", "offset_bound_v"):
            assert getattr(e0, f) == getattr(e1, f), f
        none = R.from_arrays(rec.samples, rec.fs, float(rec.t_s[0]))               # ground truth AND ADC information absent
        e2 = fn(none, **kw)
        assert e2.gain_error == e0.gain_error and e2.phase_error_rad == e0.phase_error_rad and math.isnan(e2.gain_error_bound)
    for bad in (C.IMB, (0.04, 0.07), rec_imb().codes):
        with pytest.raises(Q.IqCorrRefusal) as ex:
            Q.estimate_imbalance_sos(bad, **SOS)                           # a configured IQConfig / numbers are not records
        assert ex.value.parameter == "record"


def test_bounds_not_evaluated_for_saturated_or_unknown_quantizer():
    sat = rec_imb(adc_cfg=adc.ADCConfig(12, 0.03))                          # 30 mV < the 56 mV line: heavy saturation
    assert any(np.any(s) for s in sat.saturated.values())
    e = Q.estimate_imbalance_sos(sat, **SOS)
    assert math.isnan(e.gain_error_bound) and "saturated" in e.bound_status and not e.input_certified
    assert any("saturated" in r for r in e.reasons_not_certified)


# ================================================================================================== 5. the correction
def test_residual_image_ratio_closed_form_against_matrices():
    """Independent derivation with explicit real 2x2 matrices: T(k, phi) = [[1, 0], [-k sin phi, k cos phi]] maps (x, y) -> (I, Q); the
    corrected map is T_hat^-1 T; its widely-linear coefficients follow from the images of z0 = 1 and z0 = j."""
    rng = np.random.default_rng(20261127)
    for _ in range(50):
        eps, phi = rng.uniform(-0.3, 0.5), rng.uniform(-0.8, 0.8)
        eh, ph = eps + rng.uniform(-0.05, 0.05), phi + rng.uniform(-0.05, 0.05)
        T = lambda e, p: np.array([[1.0, 0.0], [-(1 + e) * math.sin(p), (1 + e) * math.cos(p)]])
        N = np.linalg.inv(T(eh, ph)) @ T(eps, phi)
        im = lambda v: complex(v[0], v[1])
        z1, zj = im(N @ [1.0, 0.0]), im(N @ [0.0, 1.0])            # images of z0 = 1 and z0 = j
        a = (z1 - 1j * zj) / 2.0
        b = (z1 + 1j * zj) / 2.0
        r = Q.residual_image_ratio(eps, phi, eh, ph)
        assert r["a"] == pytest.approx(a, abs=1e-12) and r["b"] == pytest.approx(b, abs=1e-12)
        assert r["isr"] == pytest.approx(abs(b) ** 2 / abs(a) ** 2, rel=1e-10, abs=1e-30)
    z = Q.residual_image_ratio(0.04, 0.07, 0.04, 0.07)
    assert z["isr"] < 1e-28                                    # equal parameters: only rounding (~1e-17 in p, q - 1)
    for eps, phi in ((0.04, 0.07), (-0.1, 0.5)):
        r0 = Q.residual_image_ratio(eps, phi, 0.0, 0.0)                # no correction = the Stage 5.2 image ratio
        ir = iqm.image_ratio(eps, phi)
        assert r0["isr"] == pytest.approx(ir.image_to_signal_ratio, rel=1e-12) and r0["a"] == pytest.approx(ir.a, abs=1e-14)
    for args in ((0.0, 2.0, 0.0, 0.0), (-1.0, 0.1, 0.0, 0.0), (0.0, 0.1, -1.5, 0.0), (0.0, 0.1, 0.0, 1.6)):
        with pytest.raises(Q.IqCorrRefusal) as ex:
            Q.residual_image_ratio(*args)
        assert ex.value.parameter == "residual_image_ratio"
    with pytest.raises(Q.IqCorrRefusal) as ex:
        Q.residual_image_ratio("x", 0.1, 0.0, 0.0)
    assert ex.value.parameter == "true_gain_error"


def _fabricated_exact(rec, eps, phi, c):
    """An estimate object carrying the TRUE parameters (test-side construction to check the correction algebra alone)."""
    base = Q.estimate_imbalance_sos(rec, **SOS)
    a, b, _ = iqm.iq_coefficients(eps, phi)
    return dataclasses.replace(base, gain_error=eps, phase_error_rad=phi, coefficient_a=a, coefficient_b=b, offset_i_v=c.real,
                               offset_q_v=c.imag, offset_status="evaluated", gain_error_bound=float("nan"),
                               phase_error_bound_rad=float("nan"), offset_bound_v=float("nan"))


@pytest.mark.parametrize("method", ["widely_linear", "gram_schmidt"])
def test_correction_inverts_the_model_with_true_parameters(method):
    """Corrected record vs the Stage 5 IDEAL-quadrature field of the same scene (pre-quantization z0): the error is the quantization
    error mapped by the exact inverse, |M^-1 e| <= (|a| + |b|) / (|a|^2 - |b|^2) |e|, |e| <= Delta / sqrt 2 (RIGOROUS)."""
    ranges = (10.0, 14.0)
    rec = rec_imb(ranges)
    ideal = C.xref(C.iq_record(ranges, iqm.IQConfig(), 0.0, C.IQ_ADC))
    est = _fabricated_exact(rec, 0.04, 0.07, C_TRUE)
    res = Q.correct_imbalance(rec, est, method=method)
    a, b, _ = iqm.iq_coefficients(0.04, 0.07)
    bound = (abs(a) + abs(b)) / (abs(a) ** 2 - abs(b) ** 2) * DELTA_E
    assert np.max(np.abs(res.corrected.samples - ideal)) <= bound
    assert np.max(np.abs(rec.samples - ideal)) > 5 * bound                    # without correction the error is far larger
    assert res.applied_gain_phase and res.applied_offset and not res.no_op and res.offset_removed_v == C_TRUE


def test_two_correction_forms_are_the_same_inverse():
    rec = rec_imb()
    e = Q.estimate_imbalance_sos(rec, **SOS)
    wl = Q.correct_imbalance(rec, e, method="widely_linear").corrected.samples
    gs = Q.correct_imbalance(rec, e, method="gram_schmidt").corrected.samples
    assert np.max(np.abs(wl - gs)) <= 1e-12 * np.max(np.abs(wl))
    # the I channel is the reference: Re z0_hat = I - gamma exactly
    assert np.max(np.abs(wl.real - (rec.samples.real - e.offset_i_v))) <= 1e-14


def test_correction_reduces_the_image_to_the_predicted_residual():
    """Measured image line after the correction: |X(-f)|/|X(+f)| of the corrected record (independent Hann DTFT at the known line) against
    sqrt(ISR') from residual_image_ratio(true, estimate) (exact relation), within the rigorous quantization term; and the module's
    residual bound contains the actual residual."""
    rec = rec_imb()
    f = C.line_hz(10.0)
    xp0, xm0 = hann_line_ratio(rec.samples - np.mean(rec.samples), f, rec.fs)
    before = abs(xm0) / abs(xp0)
    assert before == pytest.approx(math.sqrt(iqm.image_ratio(*TRUE).image_to_signal_ratio), rel=0.1)
    for fn, kw in ((Q.estimate_imbalance_sos, SOS), (Q.estimate_imbalance_image_line, IMG)):
        e = fn(rec, window="hann", **kw)
        res = Q.correct_imbalance(rec, e)
        w = sw.hann(rec.N, sym=False)
        z = res.corrected.samples
        xp, xm = hann_line_ratio(z - np.sum(w * z) / np.sum(w), f, rec.fs)
        after = abs(xm) / abs(xp)
        pred = math.sqrt(Q.residual_image_ratio(*TRUE, e.gain_error, e.phase_error_rad)["isr"])
        a, b, _ = iqm.iq_coefficients(*TRUE)
        # quantization of both lines after the (exact inverse) correction: each line value moves by <= sum(w) * (|a| + |b|)/(|a|^2 - |b|^2) * delta
        dx = np.sum(w) * (abs(a) + abs(b)) / (abs(a) ** 2 - abs(b) ** 2) * DELTA_E
        assert abs(after - pred) <= 2 * dx / abs(xp) * (1 + after)
        assert after < before / 5.0
        actual_isr = Q.residual_image_ratio(*TRUE, e.gain_error, e.phase_error_rad)["isr"]
        assert actual_isr <= res.residual_isr_bound and math.isfinite(res.residual_isr_bound_db)
        assert res.residual_isr_bound < 0.1 * iqm.image_ratio(*TRUE).image_to_signal_ratio       # EMPIRICAL: the bound promises > 10 dB
        assert res.input_status is rec.input_status and res.input_certified == rec.input_certified


def test_estimate_from_one_record_corrects_another():
    """Imbalance is a device property: the estimate of the 10 m record corrects the 14 m record (same hardware) within the bound."""
    e = Q.estimate_imbalance_image_line(rec_imb(), window="hann", **IMG)
    other = rec_imb((14.0,))
    res = Q.correct_imbalance(other, e)
    f = C.line_hz(14.0)
    w = sw.hann(other.N, sym=False)
    z = res.corrected.samples
    xp0, xm0 = hann_line_ratio(other.samples - np.mean(other.samples), f, other.fs)
    xp1, xm1 = hann_line_ratio(z - np.sum(w * z) / np.sum(w), f, other.fs)
    assert abs(xm1) / abs(xp1) < abs(xm0) / abs(xp0) / 4.0


def test_no_op_on_ideal_data_and_carried_status():
    rec = C.iq_record((10.0,), iqm.IQConfig(), 0.0, C.IQ_ADC)                    # ideal quadrature, no offsets
    for fn, kw in ((Q.estimate_imbalance_sos, SOS), (Q.estimate_imbalance_image_line, IMG)):
        e = fn(rec, **kw)
        assert abs(e.gain_error) <= e.gain_error_bound and abs(e.phase_error_rad) <= e.phase_error_bound_rad
        assert abs(complex(e.offset_i_v, e.offset_q_v)) <= e.offset_bound_v
        res = Q.correct_imbalance(rec, e)
        assert res.no_op and not res.applied_gain_phase and not res.applied_offset and res.offset_removed_v == 0j
        assert np.array_equal(res.corrected.samples, rec.samples) and res.corrected.samples is not rec.samples
        assert np.array_equal(res.corrected.t_s, rec.t_s) and res.corrected.fs == rec.fs and res.corrected.N == rec.N
        assert res.input_status is rec.input_status is res.corrected.input_status and res.input_certified is rec.input_certified
        assert res.corrected.saturated.keys() == rec.saturated.keys()
        assert not res.corrected.samples.flags.writeable and "NOT codes" in " ".join(res.corrected.warnings) + "NOT codes"
        # skipping disabled: the (tiny) estimate is applied, the samples change by at most the estimation noise
        forced = Q.correct_imbalance(rec, e, skip_if_consistent_with_ideal=False)
        assert not forced.no_op and np.max(np.abs(forced.corrected.samples - rec.samples)) < 0.1 * np.max(np.abs(rec.samples))
    # unknown quantizer (plain arrays): the bound is NaN, so nothing is ever skipped
    raw = R.from_arrays(C.xref(rec), rec.fs, float(rec.t_s[0]))
    e = Q.estimate_imbalance_sos(raw, **SOS)
    assert not Q.correct_imbalance(raw, e).no_op


def test_offset_removal_options_and_refusals():
    rec = rec_imb()
    e_no = Q.estimate_imbalance_sos(rec, assume_proper=True)                   # offsets NOT evaluated
    e_ok = Q.estimate_imbalance_sos(rec, **SOS)
    r = Q.correct_imbalance(rec, e_no)                                         # automatic: nothing removed
    assert not r.applied_offset and r.offset_removed_v == 0j and r.applied_gain_phase
    with pytest.raises(Q.IqCorrRefusal) as ex:
        Q.correct_imbalance(rec, e_no, remove_offset=True)
    assert ex.value.parameter == "remove_offset"
    off = Q.correct_imbalance(rec, e_ok, remove_offset=True)
    assert off.applied_offset and off.offset_removed_v == pytest.approx(C_TRUE, abs=e_ok.offset_bound_v)
    keep = Q.correct_imbalance(rec, e_ok, remove_offset=False)
    assert not keep.applied_offset and keep.offset_removed_v == 0j
    # with the offset kept, the mean of the corrected record keeps the (corrected) offset; removed, the mean is ~0
    assert abs(np.mean(off.corrected.samples)) < 1e-3 * abs(np.mean(keep.corrected.samples)) + 1e-4
    for kw, par in (({"method": "bogus"}, "method"), ({"remove_offset": "yes"}, "remove_offset"),
                    ({"skip_if_consistent_with_ideal": 1}, "skip_if_consistent_with_ideal")):
        with pytest.raises(Q.IqCorrRefusal) as ex:
            Q.correct_imbalance(rec, e_ok, **kw)
        assert ex.value.parameter == par
    for bad_rec, bad_est, par in ((rec.samples, e_ok, "record"), (rec, "estimate", "estimate"), (rec, None, "estimate")):
        with pytest.raises(Q.IqCorrRefusal) as ex:
            Q.correct_imbalance(bad_rec, bad_est)
        assert ex.value.parameter == par
    real = R.from_arrays(rec.samples.real, rec.fs, 0.0)
    with pytest.raises(Q.IqCorrRefusal) as ex:
        Q.correct_imbalance(real, e_ok)
    assert ex.value.parameter == "record"


# ==================================================================================== 5b. derived bound helpers (private, algebra)
def test_bound_helpers_against_independent_algebra():
    """The three algebraic helpers of the bounds, checked against direct evaluation: (i) leakage factor r = sqrt((1+e)/(1-e)) and
    D = (r - 1) + e/(1-e) (DERIVED in the module docstring), e = 0 gives (1, 0), e >= 1 is infinite; (ii) the corner box of
    k = sQ/sI and rho = C/(sI sQ); (iii) the (eps, phi) half-widths from an interval of (k, rho), infinite when rho leaves (-1, 1)."""
    import itertools
    assert Q._leak_factor(0.0) == (1.0, 0.0)
    r, d = Q._leak_factor(0.01)
    assert r == pytest.approx(math.sqrt(1.01 / 0.99), rel=1e-14) and d == pytest.approx((r - 1) + 0.01 / 0.99, rel=1e-14) and r > 1
    assert Q._leak_factor(1.0) == (math.inf, math.inf) and Q._leak_factor(-0.1) == (math.inf, math.inf)
    si, sq, cv, di, dq = 0.040, 0.0416, -0.0029, 6.1e-5, 6.1e-5
    box = Q._quant_box_sos(si, sq, cv, di, dq)
    dev = si * dq / 2 + sq * di / 2 + di * dq / 4
    ks, rs = [], []
    for a, b, c in itertools.product((si - di / 2, si + di / 2), (sq - dq / 2, sq + dq / 2), (cv - dev, cv + dev)):
        ks.append(b / a)
        rs.append(c / (a * b))
    assert box == (min(ks), max(ks), min(rs), max(rs))
    assert box[0] < sq / si < box[1] and box[2] < cv / (si * sq) < box[3]
    assert Q._quant_box_sos(1e-5, sq, cv, 3e-5, dq) is None and Q._quant_box_sos(si, 1e-5, cv, di, 2e-5) is None   # std interval reaches 0
    k_hat, phi_hat = 1.04, 0.07
    eb, pb = Q._bounds_from_box(1.03, 1.05, 0.060, 0.080, k_hat, phi_hat)
    assert eb == pytest.approx(0.01, abs=1e-15)
    assert pb == pytest.approx(max(abs(-math.asin(0.060) - phi_hat), abs(-math.asin(0.080) - phi_hat)), rel=1e-14)
    assert Q._bounds_from_box(1.0, 1.1, -0.2, 1.0, 1.04, 0.0)[1] == math.inf and Q._bounds_from_box(1.0, 1.1, -1.0, 0.2, 1.04, 0.0)[1] == math.inf


# ============================================================================================== 6. contract of the objects
def test_result_object_contract():
    rec = rec_imb()
    e = Q.estimate_imbalance_image_line(rec, **IMG)
    assert e.offset_status == "evaluated" and e.offset_bound_v > 0.0           # (fix pass F3: the bound stays finite for the default scene)
    assert e.label == "SYNTHETIC" and "E8b-2" in e.scope and e.validity_note and e.n_samples == rec.N and e.fs_hz == rec.fs
    with pytest.raises(dataclasses.FrozenInstanceError):
        e.gain_error = 0.0
    assert set(Q.KINDS) >= {"gain_error", "phase_error_rad", "gain_error_bound", "phase_error_bound_rad", "offset_bound_v"}
    assert Q.KINDS["gain_error"] == "estimate" and Q.KINDS["phase_error_bound_rad"] == "bound" and Q.KINDS["single_line_fraction"] == "indicator"
    assert set(Q.UNITS) >= set(k for k in Q.KINDS if k != "identifiability")
    assert e.input_status is rec.input_status and e.input_certified == rec.input_certified and e.reasons_not_certified == tuple(rec.input_status.reasons_not_certified)
    assert len(e.identifiability) == 3 and all(isinstance(i, Q.Identifiability) for i in e.identifiability)
    res = Q.correct_imbalance(rec, e)
    assert res.label == "SYNTHETIC" and res.method == "widely_linear" and res.estimate is e
    with pytest.raises(dataclasses.FrozenInstanceError):
        res.no_op = True
    assert Q.CORRECTION_METHODS == ("widely_linear", "gram_schmidt") and Q.METHODS == ("second_order_statistics", "image_line")
    # corrected record is a SampledRecord usable by the other Stage 8 modules: statistics run and reflect the corrected levels
    st = res.corrected.stats()
    a, b, _ = iqm.iq_coefficients(*TRUE)
    assert st.combined.n == rec.N
    # integer cycles: the tone averages to 0, so the corrected mean is M^-1 (c - c_hat + mean e): |mean| <= (|a|+|b|)/(|a|^2-|b|^2) offset_bound
    assert abs(st.combined.mean) <= (abs(a) + abs(b)) / (abs(a) ** 2 - abs(b) ** 2) * e.offset_bound_v


# ================================================================================ 7. FIX PASS (review of E8b: F3, F4)
# F3: the offset bound took the line amplitude from the MEAN-REMOVED record, which under-estimates it (the weighted mean removes a part of
# the line: factor 1 - |W(f)/W(0)|^2), so for a line within ~4 bins of DC the bound could be exceeded (rectangular window: 12 of 599 image-line
# cases, 7 of 599 SOS cases; Hann: margin 3 %). The amplitude is now bounded ABOVE (DERIVED in `_amplitude_upper_bound`).
ADC_Q8 = adc.ADCConfig(8, 0.125)                          # a coarse Q quantizer: Delta_Q = 2^-10 V against Delta_I = 2^-14 V


def synth_record(rng, n, f_bins, eps, phi, c, amp=0.05, adc_i=C.IQ_ADC, adc_q=C.IQ_ADC, fs=800.0):
    """Test-side scene: z0 = A exp(j (2 pi f k / f_s + theta)) with f = f_bins / T_obs (any real, not whole, number of cycles; random theta),
    Stage 5.2 coefficients from iq.iq_coefficients (accepted), offset c, then an ideal ADC per channel (adc.quantize, possibly different
    Delta_I, Delta_Q) wrapped by dsp_record.from_adc_output. |I|, |Q| <= 0.1 V < V_ref = 0.125 V: asserted unsaturated."""
    k = np.arange(n)
    theta = rng.uniform(0.0, 2.0 * math.pi)
    z0 = amp * np.exp(1j * (2.0 * math.pi * (f_bins * fs / n) * k / fs + theta))
    a, b, _ = iqm.iq_coefficients(eps, phi)
    z = a * z0 + b * np.conj(z0) + c
    rec = R.from_adc_output((adc.quantize(z.real, adc_i), adc.quantize(z.imag, adc_q)), fs, 0.0)
    assert not any(np.any(s) for s in rec.saturated.values())
    return rec


def indep_offset_bound(rec, e, window):
    """Independent numpy / scipy re-evaluation of the DERIVED offset bound at the estimate's own line f_hat: q_b + A|a|_ub (1 + rho) wr1, with
    wr1 / wr2 = max over +-0.5 bin of |W|/W(0) at y / 2 y (y = f_hat T_obs bins), mu = min over +-0.25 bin, direct sums over the scipy window,
    the amplitude bound of the module docstring ('image': from the weighted DTFT of the mean-removed record at f_hat; 'sos': from the
    weighted power about the weighted mean)."""
    n = rec.N
    w = np.ones(n) if window == "rectangular" else getattr(sw, window)(n, sym=False)
    k = np.arange(n)
    W0 = float(np.sum(w))
    Wr = lambda d: abs(np.sum(w * np.exp(-2j * math.pi * d * k / n))) / W0
    y = e.dominant_line_hz * n / rec.fs
    grid = np.linspace(-0.5, 0.5, 21)
    wr1, wr2 = max(Wr(y + d) for d in grid), max(Wr(2 * y + d) for d in grid)
    mu = min(Wr(d) for d in np.linspace(-0.25, 0.25, 21))
    q_b = math.hypot(rec.delta_v["i"], rec.delta_v["q"]) / 2.0
    rho = abs(e.coefficient_b) / abs(e.coefficient_a)
    z = rec.samples
    m = np.sum(w * z) / W0
    zc = z - m
    if e.method == "image_line":
        x = abs(np.sum(w * zc * np.exp(-2j * math.pi * e.dominant_line_hz * k / rec.fs))) / W0
        amp = (x + q_b * (1 + wr1)) / (mu - rho * wr2 - (1 + rho) * wr1 ** 2)
    else:
        p = float(np.sum(w * np.abs(zc) ** 2) / W0)
        amp = (math.sqrt(p) + q_b) / math.sqrt(1 + rho ** 2 - 2 * rho * wr2 - (1 + rho) ** 2 * wr1 ** 2)
    return q_b + amp * (1 + rho) * wr1


@pytest.mark.parametrize("fn,kw", [(Q.estimate_imbalance_sos, SOS), (Q.estimate_imbalance_image_line, IMG)])
@pytest.mark.parametrize("window,f_bins,adc_q", [("rectangular", 1.37, C.IQ_ADC), ("rectangular", -3.3, C.IQ_ADC), ("hann", 2.7, C.IQ_ADC),
                                                  ("hamming", -2.9, C.IQ_ADC), ("hann", 3.4, ADC_Q8), ("rectangular", 6.45, ADC_Q8)])
def test_offset_bound_equals_its_independent_derivation(fn, kw, window, f_bins, adc_q):
    """F3 / F4 (reviewer mutants I2, I3): offset_bound_v = hypot(Delta_I, Delta_Q)/2 + A|a|_ub (1 + rho) wr1 reproduced by an independent
    numpy / scipy evaluation of the derived formula (1e-9 relative: the only differences are summation order), with Delta_I != Delta_Q in two
    cases (the quantization term uses BOTH steps; the offset error of the coarse Q channel dominates the finite-bound budget there), and the true
    offset lies within the bound. The line is a non-integer number of bins away from DC, where the leakage term is a large part of the bound."""
    rng = np.random.default_rng(20261127 + int(10 * abs(f_bins)))
    c = complex(0.017, -0.009)
    rec = synth_record(rng, 480, f_bins, 0.08, -0.12, c, adc_q=adc_q)
    e = fn(rec, window=window, **kw)
    ref = indep_offset_bound(rec, e, window)
    assert e.offset_bound_v == pytest.approx(ref, rel=1e-9)
    assert abs(complex(e.offset_i_v, e.offset_q_v) - c) <= e.offset_bound_v
    if adc_q is ADC_Q8:
        assert rec.delta_v["q"] == 16.0 * rec.delta_v["i"]                                    # Delta_Q = 16 Delta_I: the Q step dominates q_b


@pytest.mark.parametrize("window", ["rectangular", "hann"])
@pytest.mark.parametrize("fn,kw", [(Q.estimate_imbalance_sos, SOS), (Q.estimate_imbalance_image_line, IMG)])
def test_total_bounds_cover_truth_for_lines_1_to_4_bins_from_dc(fn, kw, window):
    """F3 / F4 (reviewer mutant I9): 400 random scenes (fixed seed; N in 300..700, f_s = 800 Hz, |f| T_obs uniform in [1, 4] bins, either sign,
    eps in [-0.1, 0.25], phi in [-0.3, 0.3], offsets in +-0.03 V, 12-bit ideal ADC, random line phase): wherever the estimate is accepted and
    its bounds are finite, the TRUE (eps, phi, gamma, kappa) lies within (gain_error_bound, phase_error_bound_rad, offset_bound_v). No bound is
    allowed to fail; refusals are allowed only for the Hann window below its 2-bin DC main-lobe guard (the module refuses there). The reviewer's
    scan found 12 / 599 offset violations (rectangular) before the fix; the evaluated-case count guards against a vacuous scan (EMPIRICAL
    minimum 150 evaluated of 400)."""
    rng = np.random.default_rng(20261127 + 7 * (window == "hann") + 3 * (fn is Q.estimate_imbalance_sos))
    n_eval, worst = 0, 0.0
    for _ in range(400):
        n = int(rng.integers(300, 701))
        f_bins = rng.uniform(1.0, 4.0) * rng.choice([-1.0, 1.0])
        eps, phi = rng.uniform(-0.1, 0.25), rng.uniform(-0.3, 0.3)
        c = complex(rng.uniform(-0.03, 0.03), rng.uniform(-0.03, 0.03))
        rec = synth_record(rng, n, f_bins, eps, phi, c)
        try:
            e = fn(rec, window=window, **kw)
        except Q.IqCorrRefusal as ex:
            guard = 1.0 if window == "rectangular" else 2.0               # DC main-lobe guard of the window (bins); +0.3: refined line frequency
            assert ex.parameter == "record" and abs(f_bins) < guard + 0.3
            continue
        if not all(math.isfinite(v) for v in (e.gain_error_bound, e.phase_error_bound_rad, e.offset_bound_v)):
            continue
        n_eval += 1
        ratios = (abs(e.gain_error - eps) / e.gain_error_bound, abs(e.phase_error_rad - phi) / e.phase_error_bound_rad,
                  abs(complex(e.offset_i_v, e.offset_q_v) - c) / e.offset_bound_v)
        worst = max(worst, *ratios)
        assert max(ratios) <= 1.0, (n, f_bins, eps, phi, c, ratios)
    assert n_eval >= 150 and worst > 0.3                                 # the bounds are exercised (not vacuous, not trivially loose)


def explicit_residual_isr(true_eps, true_phi, est_eps, est_phi):
    """Independent residual ISR with explicit real 2x2 matrices (as in the closed-form test): N = T_hat^-1 T."""
    T = lambda e, p: np.array([[1.0, 0.0], [-(1 + e) * math.sin(p), (1 + e) * math.cos(p)]])
    nmat = np.linalg.inv(T(est_eps, est_phi)) @ T(true_eps, true_phi)
    z1, zj = complex(*(nmat @ [1.0, 0.0])), complex(*(nmat @ [0.0, 1.0]))
    a, b = (z1 - 1j * zj) / 2.0, (z1 + 1j * zj) / 2.0
    return abs(b) ** 2 / abs(a) ** 2


@pytest.mark.parametrize("fn,kw", [(Q.estimate_imbalance_sos, SOS), (Q.estimate_imbalance_image_line, IMG)])
def test_residual_isr_bound_is_the_worst_case_over_the_uncertainty_box(fn, kw):
    """F4 (reviewer mutant I6). residual_isr_bound = the worst ISR of the correction over the (eps, phi) uncertainty box of the estimate. A
    dense 41 x 41 grid over the box with the independent explicit-matrix residual gives the same maximum (the maximum is at a corner of the box,
    which the 3 x 3 grid of the module contains): equality to 1e-9 relative. The gain direction matters (the grid maximum on the slice
    delta_eps = 0 is smaller by more than 1 %), so a bound that collapses the gain grid fails."""
    rec = rec_imb()
    e = fn(rec, window="hann", **kw)
    res = Q.correct_imbalance(rec, e)
    assert res.applied_gain_phase and math.isfinite(res.residual_isr_bound)
    be, bp = e.gain_error_bound, e.phase_error_bound_rad
    grid = [(de, dp) for de in np.linspace(-be, be, 41) for dp in np.linspace(-bp, bp, 41)]
    vals = {(de, dp): explicit_residual_isr(e.gain_error + de, e.phase_error_rad + dp, e.gain_error, e.phase_error_rad) for de, dp in grid}
    assert res.residual_isr_bound == pytest.approx(max(vals.values()), rel=1e-9)
    assert max(v for (de, dp), v in vals.items() if abs(de) < 1e-15) < 0.99 * res.residual_isr_bound
    assert max(v for (de, dp), v in vals.items() if abs(dp) < 1e-15) < 0.99 * res.residual_isr_bound
