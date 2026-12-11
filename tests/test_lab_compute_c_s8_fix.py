"""A1c fix pass, scope 8: the statistics of the converter are those of the QUANTIZER INPUT (the ideal sample after the declared gain error / DC offset), the headline 10-bit examples with
their DC bias are judged correctly, an unchecked bias really removes an earlier bias, and the folding case f_b,max > f_s / 2 is pinned. SYNTHETIC; the 10-bit, 5 V / 1.1 V examples are
EDUCATIONAL examples, not laboratory measurements.

Findings closed here: sci-A1c-F1 (headroom / no-overload / range / regime / measured SQNR / error statistics computed on the pre-offset sample), ui-A1c-F02 (the 'quantization error' plot
showed the DC bias), ui-A1c-F01 (apply_adc_example(bias=False) did not remove a bias), sci-A1c-F3 (two reviewer mutants survived: nyquist_ok with f_s instead of f_s / 2, and an unfolded
alias).

ORACLES (independent of the code under test): numpy on the B8 arrays with the quantizer written from its definition (c = clip(floor(v / Delta + 1/2))), closed forms of the headroom
(20 log10 of the limit over the peak), the fold f -> f mod f_s of the definition of aliasing, the record spectrum of the SAME scene at f_s = 8 kHz (no folding there).
TOLERANCES: closed forms of float64 expressions 1e-9 dB / 1e-12 relative; the error rms against Delta / sqrt(12) is EMPIRICAL (3 %, measured 0.85 %: the relative scatter of the rms of N = 20 090
independent uniform errors is 0.447 / sqrt(N) = 0.32 %, and the errors of a sampled beat are not exactly independent)."""
import math

import numpy as np
import pytest

from fmcwsim import adc as eadc
from fmcwsim import adc_range as ear
from fmcwsim import dsp_spectrum as edsp
from test_lab_compute_c_common import C, K, L, SAW, preset, run_state, scene

pytestmark = pytest.mark.filterwarnings("ignore")

EX5, EX11 = "10 bit, 5 V reference, unipolar", "10 bit, 1.1 V reference, unipolar"


def _quantize(v, delta, cmin, cmax):
    c = np.clip(np.floor(v / delta + 0.5), cmin, cmax)
    return c, c * delta


# ------------------------------------------------------------------------------------------------ ui-A1c-F01
def test_an_unchecked_bias_removes_a_bias_applied_earlier_and_the_state_decides():
    st = preset(SAW)
    biased = K.apply_adc_example(st, EX5)
    assert biased.adc.offset_v == 2.5
    again = K.apply_adc_example(biased, EX5, bias=False)                    # the checkbox unchecked AFTER a biased apply
    assert again.adc.offset_v == 0.0 and again.adc.input_range == "unipolar" and again.adc.n_bits == 10
    back = K.apply_adc_example(again, EX5, bias=True)
    assert back.adc.offset_v == 2.5
    for nm, vref in ((EX5, 5.0), (EX11, 1.1)):
        assert K.apply_adc_example(biased, nm).adc.offset_v == 0.5 * vref
        assert K.apply_adc_example(biased, nm, bias=False).adc.offset_v == 0.0
    # nothing else changes
    assert again.generator == st.generator and again.record == st.record and again.if_chain == st.if_chain and again.dsp == st.dsp


# ------------------------------------------------------------------------------------------------ sci-A1c-F1 / ui-A1c-F02
@pytest.mark.parametrize("name,vref,head_db", [(EX5, 5.0, 5.14), (EX11, 1.1, 2.61)])
def test_the_biased_ten_bit_examples_are_judged_on_the_quantizer_input(name, vref, head_db):
    st = K.apply_adc_example(preset(SAW), name)
    run = run_state(st)
    b8 = run["B8"]
    d = K.derived_quantities("S8", st, run)
    delta = vref / 1024
    x, vin, lvl, codes = (np.asarray(b8.arrays[k]) for k in ("i_x_v", "i_v_input_v", "i_level_v", "i_codes"))
    assert np.allclose(vin, x + 0.5 * vref, rtol=0, atol=1e-15)
    c, lv = _quantize(vin, delta, 0, 1023)                                     # the quantizer written from its definition, on the TRUE converter input
    assert np.array_equal(codes, c.astype(int)) and np.max(np.abs(lvl - lv)) <= 1e-12 * vref
    # range, headroom, regime: on the quantizer input (the pre-offset sample is 2.5 V / 0.55 V below the range and was reported as overloaded)
    hi_lim = 1023.5 * delta
    assert d["i_no_overload"].value is True and d["q_no_overload"].value is True and d["i_n_saturated"].value == 0
    assert d["i_saturation_headroom_db"].value == pytest.approx(20.0 * math.log10(hi_lim / float(vin.max())), abs=1e-9)
    assert d["i_saturation_headroom_db"].value == pytest.approx(head_db, abs=0.01) and d["i_saturation_headroom_db"].value > 0.0
    assert d["i_saturation_headroom_db"].value == ear.saturation_margin(eadc.ADCConfig(10, vref, "unipolar"), float(vin.max()), float(vin.min())).headroom_db
    assert d["i_range_utilization"].value == pytest.approx((vin.max() - vin.min()) / vref, rel=1e-12)
    assert d["i_analog_min_v"].value == float(x.min())                         # the pre-offset sample stays available, named for what it is
    # the quantizer error: LSB / 2 bound and rms ~ LSB / sqrt(12); the bias is NOT an error (it is the separate total deviation)
    e = lvl - vin
    assert np.max(np.abs(e)) <= 0.5 * delta and d["i_error_max_abs_v"].value == pytest.approx(float(np.max(np.abs(e))), rel=1e-12)
    assert d["i_error_rms_v"].value == pytest.approx(math.sqrt(float(np.mean(e ** 2))), rel=1e-12)
    assert abs(d["i_error_rms_v"].value / (delta / math.sqrt(12.0)) - 1.0) <= 0.03                       # EMPIRICAL 3 % (measured 0.85 %, see the module docstring)
    assert abs(d["i_error_mean_v"].value) < 0.1 * delta
    assert d["i_total_deviation_mean_v"].value == pytest.approx(0.5 * vref, rel=1e-3) and d["i_total_deviation_rms_v"].value == pytest.approx(0.5 * vref, rel=1e-3)
    # measured SQNR / ENOB: AC power of the input over the quantizer-error power (independent numpy formula); the old DC-inclusive ratio over the total deviation was -23.7 dB / ENOB -4.2
    exp = 10.0 * math.log10(float(np.mean((vin - np.mean(vin)) ** 2)) / float(np.mean(e ** 2)))
    assert d["i_sqnr_measured_db"].value == pytest.approx(exp, abs=1e-9) and exp > 30.0
    assert d["i_enob_from_measured_sqnr"].value == pytest.approx((exp - 1.76) / 6.02, abs=1e-9 + 2e-3)
    if vref == 5.0:
        assert d["i_sqnr_measured_db"].value == pytest.approx(41.28, abs=0.02)
    # the conditional model sees the biased sine inside the range: regime no_overload (it was 'overload' on the pre-offset sample: a mid-range sine about 0 V of a unipolar converter)
    note = d["i_sqnr_conditional_db"].note
    assert "regime no_overload" in note and ("about 2.50" in note or "about 0.55" in note)             # the sine is centred on the bias (V_ref / 2 + the mean of the beat)
    # the plots: the quantization error plot is the rounding error, the bias is the total-deviation panel
    pe = K.plot_data("s8_error", st, run)
    q = pe.get("quantization error I").y
    assert np.array_equal(q, e) and np.max(np.abs(q)) <= 0.5 * delta
    tot = pe.get("total deviation I").y
    assert np.array_equal(tot, np.asarray(b8.arrays["i_error_v"])) and abs(float(np.mean(tot)) - 0.5 * vref) < 1e-3 * vref
    # the error PSD has no DC line of the bias: it is the PSD of the rounding error against the flat model floor
    ps = K.plot_data("s8_spectra", st, run, {"s8_spectrum_window": "rectangular"})
    psd = ps.get("quantization error PSD I").y
    floor = [h for h in ps.hlines if h.panel == 1][0].y
    assert floor == pytest.approx(delta ** 2 / (6.0 * st.record.fs_hz), rel=1e-12)
    assert psd[0] / floor < 1.0e3 and 0.5 <= float(np.mean(psd)) / floor <= 2.0       # the biased PSD peaked at 2e10 floors before; EMPIRICAL band as the unbiased test
    assert "quantizer input (after gain / offset / dither)" in [s.name for s in ps.series]
    sp = K.plot_data("s8_sampling", st, run)
    assert np.array_equal(sp.get("quantizer input I").y, vin) and sp.get("quantizer input I").style == "markers"


def test_without_the_bias_the_unipolar_converter_is_overloaded_and_the_numbers_say_so():
    st = K.apply_adc_example(preset(SAW), EX5, bias=False)
    run = run_state(st)
    d = K.derived_quantities("S8", st, run)
    x = np.asarray(run["B8"].arrays["i_x_v"])
    vin = np.asarray(run["B8"].arrays["i_v_input_v"])
    assert np.array_equal(vin, x) and d["i_no_overload"].value is False and d["i_saturation_headroom_db"].value < 0.0
    n_neg = int(np.count_nonzero(x < -0.5 * 5.0 / 1024))
    assert d["i_n_saturated"].value == n_neg > 0                                  # exactly the samples below the first decision level (the lower limit -LSB/2)
    assert d["i_error_rms_v"].value > 0.05 and d["i_sqnr_measured_db"].value < 10.0           # clipping dominates; no total-deviation panel: nothing but the converter is declared
    assert len(K.plot_data("s8_error", st, run).panels) == 2


def test_gain_error_and_offset_are_part_of_the_quantizer_input_reference():
    st, run = scene(SAW, ("adc.gain_error", 0.1), ("adc.offset_v", 0.05))
    d = K.derived_quantities("S8", st, run)
    x = np.asarray(run["B8"].arrays["i_x_v"])
    vin = 1.1 * x + 0.05
    delta = 2.0 ** -10
    assert d["i_quantizer_input_max_v"].value == pytest.approx(float(vin.max()), abs=1e-15) and d["i_quantizer_input_min_v"].value == pytest.approx(float(vin.min()), abs=1e-15)
    assert d["i_range_utilization"].value == pytest.approx((vin.max() - vin.min()) / 4.0, rel=1e-12)
    assert d["i_error_rms_v"].value <= 0.5 * delta and d["i_total_deviation_mean_v"].value == pytest.approx(0.1 * float(np.mean(x)) + 0.05, abs=0.5 * delta)


# ------------------------------------------------------------------------------------------------ sci-A1c-F3: folding
def _fold_scene(fs):
    base = L.preset_state("ref_sawtooth_iq_single_scaled_noif")
    st = L.set_fields(base, [("record.fs_hz", fs), ("record.n_samples", int(fs * 2.5)), ("dsp.route", "none")])
    return st, run_state(st)


def _peak(plot, lo_hz=5.0):
    s = [s for s in plot.series if s.name.startswith("quantized levels")][0]
    return float(s.x[np.argmax(np.where(np.abs(s.x) > lo_hz, s.y, -1.0))])


def test_the_beat_above_half_the_sampling_rate_is_folded_and_nyquist_is_flagged():
    st8, run8 = _fold_scene(8000.0)
    d8 = K.derived_quantities("S8", st8, run8)
    fb = d8["nominal_beat_max_hz"].value
    assert fb == pytest.approx(747.756, abs=1e-3) and d8["nyquist_ok"].value is True and d8["alias_of_fb_max_hz"].value == fb            # unfolded: f_b < f_s / 2
    line8 = _peak(K.plot_data("s8_spectra", st8, run8))                                   # the record line at f_s = 8 kHz (no folding there): -734.8 Hz
    assert line8 < 0.0 and abs(abs(line8) - fb) < 15.0
    for fs in (1000.0, 1200.0):                                                           # f_b,max = 747.8 Hz > f_s / 2 = 500 / 600 Hz
        st, run = _fold_scene(fs)
        d = K.derived_quantities("S8", st, run)
        fb_s = d["nominal_beat_max_hz"].value                                             # the nominal beat of THIS scene (it moves by 1e-4 Hz with the record length)
        assert fb_s == pytest.approx(fb, abs=1e-3)
        f = fb_s % fs
        alias = fs - f if f > 0.5 * fs else f                                             # the fold of the definition of aliasing
        assert d["alias_of_fb_max_hz"].value == pytest.approx(alias, abs=1e-9) and alias != fb_s
        assert alias == pytest.approx(fs - fb_s, abs=1e-9)                                # for f_s / 2 < f_b < f_s the alias is f_s - f_b
        assert d["nyquist_ok"].value is False and fb_s > 0.5 * fs                         # f_b,max <= f_s / 2 fails (a mutant that tests f_b <= f_s would say True)
        assert d["nyquist_ok"].status == "MODEL"
        # the record itself: the signed line of the f_s = 8 kHz record folds by f_s (a complex record: fold by one sampling rate), within one cell
        pk = _peak(K.plot_data("s8_spectra", st, run))
        assert abs(pk - (line8 + fs)) <= 1.0 / 2.5 + 1e-9, (fs, pk, line8 + fs)          # one cell = f_s / N = 1 / 2.5 Hz


# ------------------------------------------------------------------------------------------------ the dither is not part of the reference of the quantizer error (mutant R26)
@pytest.mark.parametrize("subtractive", [True, False])
def test_the_quantizer_error_is_referred_to_the_input_without_the_dither(subtractive):
    """TPDF dither of 1 LSB (the laboratory's declared kind). Subtractive: level = c Delta - d and v' = v + d, so level - (v' - d) = Q(v + d) - (v + d) is the PURE rounding error, bounded by
    Delta / 2 (exact); the reference that keeps the dither inside the input would give the rounding error minus d, up to 1.5 LSB. Non-subtractive: level - v = rounding error + dither with
    power Delta^2 (1/12 + 1/6) = Delta^2 / 4 (the variance of the sum of two independent uniforms of width 1 LSB is 2/12 LSB^2: closed form), rms Delta / 2.
    TOLERANCES: the rms of 20 090 samples against its closed form 3 % (subtractive: uniform-error model, measured 0.9 %) / 5 % (non-subtractive, EMPIRICAL)."""
    st, run = scene(SAW, ("adc.dither_amplitude_lsb", 1.0), ("adc.dither_subtractive", subtractive))
    b8 = run["B8"]
    delta = 2.0 ** -10
    d = np.asarray(b8.arrays["i_dither_v"])
    vin, lvl, x = (np.asarray(b8.arrays[k]) for k in ("i_v_input_v", "i_level_v", "i_x_v"))
    assert np.max(np.abs(d)) > 0.9 * delta and np.allclose(vin, x + d, rtol=0, atol=1e-15)                  # the dither is on the input, up to 1 LSB
    pe = K.plot_data("s8_error", st, run)
    e = pe.get("quantization error I").y
    assert np.array_equal(e, lvl - (vin - d))                                                                  # the definition: level minus the input BEFORE the dither
    dq = K.derived_quantities("S8", st, run)
    if subtractive:
        assert np.max(np.abs(e)) <= 0.5 * delta and abs(dq["i_error_rms_v"].value / (delta / math.sqrt(12.0)) - 1.0) <= 0.03
        assert np.max(np.abs(lvl - vin)) > 0.5 * delta                                                         # the dither-inclusive reference would break the bound
    else:
        assert np.max(np.abs(e)) > 0.5 * delta
        assert abs(dq["i_error_rms_v"].value / (0.5 * delta) - 1.0) <= 0.05
