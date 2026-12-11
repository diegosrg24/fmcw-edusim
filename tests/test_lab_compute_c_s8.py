"""A1c compute layer, scope 8 (ADC): every number equals the direct fmcwsim call under the identical configuration and the closed forms of NB-C3 (LSB = FS / 2^N, the quantizer
c = clip(floor(v / Delta + 1/2)), |e| <= Delta / 2, SQNR = 6.02 N + 1.76 dB for a full-scale sine, ENOB, headroom, jitter and aperture first-order models). The 10-bit, 5 V / 1.1 V
examples are SYNTHETIC EDUCATIONAL examples. SYNTHETIC.

TOLERANCES: equalities with the same fmcwsim function are exact; closed forms of float64 expressions: exact when Delta is a power of two (12-bit, 2 V bipolar: Delta = 2^-10 V), else 1e-12
relative; statistical statements carry their derivation (5 standard errors of an rms estimate: 5 / sqrt(2 N) relative for Gaussian jitter)."""
import math
from fractions import Fraction

import numpy as np
import pytest

from fmcwsim import adc as eadc
from fmcwsim import adc_nonideal as eani
from fmcwsim import adc_range as ear
from fmcwsim import dsp_spectrum as edsp
from fmcwsim import dsp_window as edw
from fmcwsim import if_aaf as eaaf
from test_lab_compute_c_common import (C, CWI, CWR, K, L, SAW, SAWR, preset, route_scene, run_state, same, scene)

pytestmark = pytest.mark.filterwarnings("ignore")


def _cfg(st):
    a = st.adc
    return eadc.ADCConfig(a.n_bits, a.v_ref_v, a.input_range)


def _quantize_oracle(x, delta, cmin, cmax):
    """The mid-tread quantizer of NB-C3 written from its definition: c = clip(floor(v / Delta + 1/2), c_min, c_max), v_q = c Delta."""
    c = np.clip(np.floor(x / delta + 0.5), cmin, cmax)
    return c, c * delta


# ------------------------------------------------------------------------------------------------ closed forms of the converter
def test_lsb_full_scale_code_count_and_ranges_follow_the_definitions_exactly():
    st, run = scene(SAW)                                                               # 12 bit, V_ref = 2 V, bipolar
    d = K.derived_quantities("S8", st, run)
    fs_v = Fraction(2) * Fraction(2)
    delta = fs_v / 2 ** 12
    assert d["full_scale_v"].value == float(fs_v) == 4.0 and d["lsb_v"].value == float(delta) == 2.0 ** -10
    assert d["code_count"].value == 4096 and d["code_min"].value == -2048 and d["code_max"].value == 2047
    lo, hi = d["no_overload_range_v"].value
    assert Fraction(lo) == (Fraction(-2048) - Fraction(1, 2)) * delta and Fraction(hi) == (Fraction(2047) + Fraction(1, 2)) * delta
    assert d["sample_period_s"].value == 1.0 / 8000.0 and d["nyquist_hz"].value == 4000.0 and d["sampling_rate_hz"].value == 8000.0
    assert d["observation_time_s"].value == 20090 / 8000.0 and d["sample_count"].value == 20090
    assert d["input_range"].value == "bipolar" and d["n_bits"].value == 12 and d["v_ref_v"].value == 2.0


@pytest.mark.parametrize("name,vref", [("10 bit, 5 V reference, unipolar", 5.0), ("10 bit, 1.1 V reference, unipolar", 1.1)])
def test_the_synthetic_ten_bit_examples_have_the_exact_lsb_and_code_range(name, vref):
    ex = {e.name: e for e in K.adc_examples()}[name]
    assert ex.n_bits == 10 and ex.v_ref_v == vref and ex.input_range == "unipolar" and ex.code_count == 1024 and "SYNTHETIC" in ex.note and ex.label == "SYNTHETIC"
    assert ex.lsb_v == vref / 1024 and ex.full_scale_v == vref and ex.bias_v == vref / 2
    assert Fraction(ex.lsb_v) == Fraction(vref) / 1024 or ex.lsb_v == pytest.approx(vref / 1024, rel=1e-15)
    cfg = eadc.ADCConfig(10, vref, "unipolar")
    assert (cfg.code_min, cfg.code_max) == (0, 1023) and ex.lsb_v == cfg.step_v
    assert 5.0 / 1024 == 0.0048828125 and ex.lsb_v * 1024 == pytest.approx(vref, rel=1e-15)


def test_examples_agree_with_the_text_layer_and_apply_only_the_adc_fields():
    from fmcwsim import lab_text_c as T
    assert set(K.ADC_EXAMPLES) == set(T.S8_EXAMPLES) and all(dict(K.ADC_EXAMPLES[k]) == dict(T.S8_EXAMPLES[k]) for k in K.ADC_EXAMPLES)
    st = preset(SAW)
    for name, p in K.ADC_EXAMPLES.items():
        new = K.apply_adc_example(st, name)
        assert (new.adc.n_bits, new.adc.v_ref_v, new.adc.input_range) == (p["n_bits"], p["v_ref_v"], "unipolar") and new.adc.offset_v == p["v_ref_v"] / 2
        assert new.adc.enabled and new.generator == st.generator and new.if_chain == st.if_chain and new.dsp == st.dsp and new.record == st.record
        nb = K.apply_adc_example(st, name, bias=False)
        assert nb.adc.offset_v == 0.0 and nb.adc.n_bits == 10
    with pytest.raises(L.LabRefusal) as e:
        K.apply_adc_example(st, "12 bit, 3 V reference")
    assert e.value.parameter == "example"


@pytest.mark.parametrize("name", ["10 bit, 5 V reference, unipolar", "10 bit, 1.1 V reference, unipolar"])
def test_example_converters_through_the_chain_quantize_with_the_declared_lsb(name):
    st0 = preset(SAW)
    st = K.apply_adc_example(st0, name)
    run = run_state(st)
    pd = K.plot_data("s8_quantized", st, run)
    assert pd.evaluated
    ex = {e.name: e for e in K.adc_examples()}[name]
    delta, vref = ex.lsb_v, ex.v_ref_v
    lvl, x = pd.get("quantized level I").y, pd.get("ideal sample I").y
    cmax = 1023
    c, lv = _quantize_oracle(pd.get("quantizer input I").y, delta, 0, cmax)
    assert np.array_equal(pd.get("code I").y, c.astype(int)) and np.max(np.abs(lvl - lv)) <= 1e-12 * ex.full_scale_v
    codes = pd.get("code I").y
    assert codes.min() >= 0 and codes.max() <= cmax
    d = K.derived_quantities("S8", st, run)
    # the range statistics are those of the QUANTIZER INPUT x + V_ref / 2 (A1c fix pass, sci-A1c-F1), not of the sample before the offset: exact expectations, no disjunction
    vin = pd.get("quantizer input I").y
    assert np.allclose(vin, x + 0.5 * vref, rtol=0, atol=1e-15)                           # v' = (1 + 0) x + V_ref / 2
    assert d["i_quantizer_input_min_v"].value == float(vin.min()) and d["i_quantizer_input_max_v"].value == float(vin.max())
    assert d["i_range_utilization"].value == pytest.approx((vin.max() - vin.min()) / ex.full_scale_v, rel=1e-12)
    hi_lim = (1023 + 0.5) * delta
    assert vin.min() > -0.5 * delta and vin.max() < hi_lim                                # the biased beat is inside the converter range (independent check on the arrays)
    assert d["i_no_overload"].value is True and d["i_n_saturated"].value == 0 and not np.any(codes == 0) and not np.any(codes == cmax)
    exp_head = 20.0 * math.log10(hi_lim / float(vin.max()))                              # upper side limits: the lower side is far (the minimum is positive)
    assert d["i_saturation_headroom_db"].value == pytest.approx(exp_head, abs=1e-9) and d["i_saturation_headroom_db"].value > 0.0
    assert d["i_saturation_headroom_db"].value == ear.saturation_margin(eadc.ADCConfig(10, vref, "unipolar"), float(vin.max()), float(vin.min())).headroom_db
    assert d["lsb_v"].value == delta and d["code_count"].value == 1024
    # the 1.1 V reference has a 4.55 times finer step but a 4.55 times smaller range: the same beat uses MORE of it
    if "1.1" in name:
        assert d["i_range_utilization"].value > 0.3
        assert d["i_saturation_headroom_db"].value == pytest.approx(2.61, abs=0.01)         # measured by the reviewer on the same scene (+2.61 dB); the closed form above is the oracle
    else:
        assert d["i_range_utilization"].value < 0.2
        assert d["i_saturation_headroom_db"].value == pytest.approx(5.14, abs=0.01)         # (+5.14 dB)


def test_a_zero_mean_beat_into_a_unipolar_converter_without_bias_is_clipped_and_flagged():
    st = K.apply_adc_example(preset(SAW), "10 bit, 1.1 V reference, unipolar", bias=False)
    run = run_state(st)
    d = K.derived_quantities("S8", st, run)
    assert "unipolar_bias_warning" in d and "clipped at code 0" in d["unipolar_bias_warning"].value
    assert d["i_n_saturated"].value > 0 and d["i_no_overload"].value is False and d["i_saturation_headroom_db"].value <= 0.0
    pe = K.plot_data("s8_error", st, run)
    assert any(m.name.startswith("saturated samples") for m in pe.markers)
    e = pe.get("quantization error I").y
    assert np.max(np.abs(e)) > 0.5 * d["lsb_v"].value                                   # clipped samples exceed LSB/2


# ------------------------------------------------------------------------------------------------ plot 1: analog waveform and sampling instants
def test_sampling_plot_shows_the_analog_arrays_of_b8_and_ideal_samples_at_the_nominal_instants():
    st, run = scene(SAW)
    b8 = run["B8"]
    pd = K.plot_data("s8_sampling", st, run)
    assert pd.evaluated and len(pd.panels) == 2 and [p.title.split("(")[-1] for p in pd.panels] == ["I)", "Q)"]
    assert pd.get("analog I").y is b8.arrays["analog_i_v"] and pd.get("analog I").x is b8.arrays["t_dense_s"]
    xs = pd.get("ideal sample I")
    assert xs.x is b8.arrays["t_nominal_s"] and xs.y is b8.arrays["i_x_v"] and xs.style == "markers"
    # oracle: with oversample 1 and no impairments the ideal sample IS the analog value at the nominal instant
    assert np.array_equal(pd.get("analog I").y, xs.y) and np.array_equal(pd.get("analog Q").y, pd.get("ideal sample Q").y)
    assert np.allclose(xs.x, st.record.t0_s + np.arange(st.record.n_samples) / st.record.fs_hz, rtol=0, atol=1e-12)
    assert pd.x_range_hint == (xs.x[0], xs.x[63])                                      # the initial window: the first 64 nominal samples (option s8_view_samples)
    pd2 = K.plot_data("s8_sampling", st, run, {"s8_view_samples": 10})
    assert pd2.x_range_hint == (xs.x[0], xs.x[9])
    hl = {h.name: h.y for h in pd.hlines}
    lo, hi = b8.derived["i_no_overload_range_v"].value
    assert hl["upper no-overload limit I"] == hi and hl["lower no-overload limit Q"] == b8.derived["q_no_overload_range_v"].value[0]
    mi = b8.arrays["masked_indices"]
    t = b8.arrays["t_dense_s"]
    n_runs = len(K._runs(t, np.isin(np.arange(t.size), mi)))
    assert len(pd.regions) == min(400, n_runs) and n_runs > 400 and any("first 400" in n for n in pd.notes)        # the display cap of 400 shaded runs is announced, never silent
    assert pd.derived["nominal_beat_max_hz"].status == "MODEL" and pd.derived["alias_of_fb_max_hz"].value == pd.derived["nominal_beat_max_hz"].value


def test_dense_grid_ideal_samples_are_every_oversample_th_analog_value_and_jitter_moves_the_instants():
    st, run = scene(SAW, ("record.oversample", 4))
    pd = K.plot_data("s8_sampling", st, run)
    a, x = pd.get("analog I"), pd.get("ideal sample I")
    assert a.y.size == 4 * x.y.size and np.array_equal(a.y[::4], x.y) and np.allclose(a.x[::4], x.x, rtol=0, atol=1e-12)
    assert "actual sample I" not in [s.name for s in pd.series]                          # no sampling impairment: no jitter series
    # a gaussian jitter of sigma = 2 us: the instants actually used differ from the nominal ones by sigma_t
    sig = 2.0e-6
    stj = preset(SAW, ("record.oversample", 4), ("adc.jitter_sigma_s", sig), ("record.t0_s", 0.01))
    runj = run_state(stj)
    pj = K.plot_data("s8_sampling", stj, runj)
    act = pj.get("actual sample I")
    nom = pj.get("ideal sample I")
    dt = act.x - nom.x
    n = dt.size
    assert abs(np.std(dt) / sig - 1.0) <= 5.0 / math.sqrt(2.0 * n)                      # 5 standard errors of a standard deviation of a Gaussian: sigma / sqrt(2 N)
    assert abs(np.mean(dt)) <= 5.0 * sig / math.sqrt(n)
    assert pj.derived["jitter_snr_db"].value == pytest.approx(-20.0 * math.log10(2.0 * math.pi * pj.derived["nominal_beat_max_hz"].value * sig), rel=1e-12)
    assert pj.derived["jitter_snr_db"].status == "MODEL" and "first order" in pj.derived["jitter_snr_db"].note


# ------------------------------------------------------------------------------------------------ plot 2: sampled and quantized waveform
def test_quantized_plot_is_the_definition_of_the_quantizer_and_the_codes_are_integers_in_range():
    st, run = scene(SAW)
    pd = K.plot_data("s8_quantized", st, run)
    assert pd.evaluated and len(pd.panels) == 4
    delta = 2.0 ** -10
    for ch in ("I", "Q"):
        x, lv, code = pd.get(f"ideal sample {ch}").y, pd.get(f"quantized level {ch}").y, pd.get(f"code {ch}").y
        c, v = _quantize_oracle(x, delta, -2048, 2047)
        assert np.array_equal(code, c.astype(int)) and np.array_equal(lv, v)           # exact: Delta is a power of two
        assert code.dtype.kind in "iu" and code.min() >= -2048 and code.max() <= 2047
        assert np.max(np.abs(lv - x)) <= 0.5 * delta                                    # inside the no-overload range the error is at most LSB/2
        assert pd.get(f"quantized level {ch}").style == "steps" and pd.get(f"code {ch}").kind == "indicator"
    assert pd.get("quantized level I").y is run["B8"].arrays["i_level_v"]
    xi = pd.get("ideal sample I").y
    assert pd.derived["lsb_v"].value == delta and pd.derived["i_range_utilization"].value == pytest.approx((xi.max() - xi.min()) / 4.0, rel=1e-15)     # no offset: the quantizer input IS the sample


def test_impairments_add_the_quantizer_input_series_and_gain_offset_move_it_as_defined():
    st, run = scene(SAW, ("adc.gain_error", 0.1), ("adc.offset_v", 0.05))
    pd = K.plot_data("s8_quantized", st, run)
    x, vi = pd.get("ideal sample I").y, pd.get("quantizer input I").y
    assert np.allclose(vi, (1.0 + 0.1) * x + 0.05, rtol=0, atol=1e-15)                    # v' = (1 + eps) v + v_os
    assert pd.get("quantizer input I").kind == "realization"
    d = K.derived_quantities("S8", st, run)
    assert d["i_active_impairments"].value                                                 # the engine names the active impairments
    pe = K.plot_data("s8_error", st, run)
    e = pe.get("quantization error I").y
    delta = 2.0 ** -10
    # the QUANTIZER error is the rounding error of the converter's own input: inside LSB/2 whatever the gain / offset (fix pass, ui-A1c-F02); the declared deviation is a separate series
    assert np.max(np.abs(e)) <= 0.5 * delta and np.array_equal(e, pd.get("quantized level I").y - vi)
    tot = pe.get("total deviation I")
    assert np.array_equal(tot.y, run["B8"].arrays["i_error_v"]) and np.max(np.abs(tot.y)) > 0.5 * delta and "gain error" in tot.note and len(pe.panels) == 4
    # exact: total = level - x = (level - v') + (v' - x) = e + (eps x + v_os)
    assert np.allclose(tot.y, e + (0.1 * x + 0.05), rtol=0, atol=1e-15)
    assert d["i_total_deviation_rms_v"].value == pytest.approx(math.sqrt(float(np.mean(tot.y ** 2))), rel=1e-12) and d["i_total_deviation_rms_v"].value > 0.05
    assert d["i_error_rms_v"].value == pytest.approx(math.sqrt(float(np.mean(e ** 2))), rel=1e-12) and d["i_error_rms_v"].value <= 0.5 * delta


# ------------------------------------------------------------------------------------------------ plot 3: spectra
def test_spectra_before_and_after_digitization_are_the_direct_dsp_spectrum_calls():
    st, run = scene(SAW)
    b8 = run["B8"]
    pd = K.plot_data("s8_spectra", st, run, {"s8_spectrum_window": "blackman"})
    fs, n = st.record.fs_hz, st.record.n_samples
    w = edw.make_window("blackman", n)
    x = b8.arrays["i_x_v"] + 1j * b8.arrays["q_x_v"]
    q = b8.arrays["i_level_v"] + 1j * b8.arrays["q_level_v"]
    sx, sq = edsp.amplitude_spectrum(x, fs, w, onesided=False), edsp.amplitude_spectrum(q, fs, w, onesided=False)
    assert same(pd.get("ideal samples (before quantization)").y, sx.values) and same(pd.get("quantized levels (after digitization)").y, sq.values)
    assert same(pd.get("ideal samples (before quantization)").x, sx.freq_hz) and pd.x_unit == "Hz"
    # the quantized spectrum differs from the ideal one by at most the spectrum of the error: |X_q - X_x| <= sum(w |e|) / sum(w) <= Delta / 2 for the amplitude scaling (derived)
    assert np.max(np.abs(np.asarray(sq.complex_values) - np.asarray(sx.complex_values))) <= 0.5 * 2.0 ** -10 * (1.0 + 1e-9) * 2          # I and Q errors add: <= Delta/2 + Delta/2
    assert pd.derived["resolution_hz"].value == fs / n and "does not improve" in pd.derived["resolution_hz"].note
    f_pk = lambda s: float(s.freq_hz[int(np.argmax(s.values))])
    assert f_pk(sx) == f_pk(sq)


def test_error_psd_is_compared_with_the_flat_model_floor_and_a_busy_signal_matches_it():
    st, run = scene(SAW)
    pd = K.plot_data("s8_spectra", st, run, {"s8_spectrum_window": "rectangular"})
    fs = st.record.fs_hz
    floor = [h for h in pd.hlines if h.panel == 1][0]
    assert floor.y == edsp.quantization_noise_psd_model(2.0 ** -10, fs, True) == pytest.approx((2.0 ** -20) / (6.0 * fs), rel=1e-12)        # Delta^2 / (6 f_s)
    assert floor.y_unit == "V^2/Hz" and "MODEL" in floor.note
    for ch in ("I", "Q"):
        psd = pd.get(f"quantization error PSD {ch}")
        assert psd.panel == 1 and psd.y_unit == "V^2/Hz" and psd.role == "estimate"
        ratio = float(np.mean(psd.y)) / floor.y
        assert 0.5 <= ratio <= 2.0, ratio                                                # EMPIRICAL band: the uniform-error model holds for this busy chirp beat within a factor 2 (measured ~1)


def test_analog_dense_spectrum_appears_only_on_a_dense_grid():
    st, run = scene(SAW)
    assert "analog (dense grid)" not in [s.name for s in K.plot_data("s8_spectra", st, run).series]
    st4, run4 = scene(SAW, ("record.oversample", 4))
    pd = K.plot_data("s8_spectra", st4, run4)
    s = pd.get("analog (dense grid)")
    assert s.x.size == 4 * st.record.n_samples and s.x[-1] > pd.get("ideal samples (before quantization)").x[-1]        # up to 4 f_s / 2: the part the sampler folds
    assert abs(s.x[0]) == pytest.approx(2.0 * st.record.fs_hz, rel=1e-3)


# ------------------------------------------------------------------------------------------------ plot 4: quantization error
def test_error_series_is_the_b8_error_with_the_lsb_over_two_limits_and_the_model_rms():
    st, run = scene(SAW)
    pd = K.plot_data("s8_error", st, run)
    b8 = run["B8"]
    delta = 2.0 ** -10
    for ch in ("I", "Q"):
        e = pd.get(f"quantization error {ch}")
        assert e.style == "stem" and e.x is b8.arrays["t_nominal_s"] and len(pd.panels) == 2          # no impairment: no total-deviation panel
        assert np.max(np.abs(e.y)) <= 0.5 * delta
        x, lv, vin = b8.arrays[f"{ch.lower()}_x_v"], b8.arrays[f"{ch.lower()}_level_v"], b8.arrays[f"{ch.lower()}_v_input_v"]
        assert np.array_equal(e.y, lv - vin) and np.array_equal(vin, x)                  # definition: level - quantizer input (= the ideal sample when no gain / offset is declared)
        assert np.array_equal(e.y, b8.arrays[f"{ch.lower()}_error_v"])
    hl = {h.name: h.y for h in pd.hlines}
    assert hl["+LSB/2 I"] == 0.5 * delta and hl["-LSB/2 Q"] == -0.5 * delta
    d = pd.derived
    assert d["quantization_noise_power_v2"].value == delta ** 2 / 12.0 and d["quantization_noise_power_v2"].status == "MODEL"
    assert d["quantization_noise_rms_v"].value == pytest.approx(delta / math.sqrt(12.0), rel=1e-15)
    for ch in ("i_", "q_"):
        r = d[f"{ch}error_rms_v"].value / d["quantization_noise_rms_v"].value
        assert 0.7 <= r <= 1.3, r                                                       # EMPIRICAL: the uniform model is valid for a busy, unclipped beat (measured within a few %)
        assert d[f"{ch}error_rms_v"].kind == "estimate" and d[f"{ch}error_mean_v"].kind == "estimate"
        assert abs(d[f"{ch}error_mean_v"].value) < 0.1 * delta
        assert d[f"{ch}error_max_abs_v"].value <= 0.5 * delta


def test_conditional_sqnr_and_enob_follow_the_closed_forms_and_say_what_they_are_conditional_on():
    st, run = scene(SAW)
    N, delta = 12, 2.0 ** -10
    d = K.derived_quantities("S8", st, run)
    assert d["sqnr_full_scale_db"].value == pytest.approx(10.0 * math.log10(1.5 * 4.0 ** N), abs=1e-12) == pytest.approx(6.0206 * N + 1.7609, abs=2e-4)
    assert d["sqnr_full_scale_db"].status == "MODEL"
    # a sine of amplitude A: SQNR = 10 log10 (A^2 / 2 / (Delta^2 / 12))
    for A in (0.25, 1.0, 1.9):
        dd = K.derived_quantities("S8", st, run, {"s8_amplitude_v": A})
        exp = 10.0 * math.log10((A ** 2 / 2.0) / (delta ** 2 / 12.0))
        assert dd["i_sqnr_conditional_db"].value == pytest.approx(exp, abs=1e-9) and dd["i_sqnr_conditional_db"].status == "DERIVED_CONDITIONAL"
        assert dd["i_enob_conditional"].value == pytest.approx((exp - 1.76) / 6.02, abs=2e-3) and dd["i_enob_conditional"].status == "DERIVED_CONDITIONAL"
        assert "CONDITIONAL" in dd["i_sqnr_conditional_db"].note and "never a hardware property" in dd["i_enob_conditional"].note
    full = K.derived_quantities("S8", st, run, {"s8_amplitude_v": 2.0})                 # a FULL-SCALE sine (A = FS / 2): ENOB equals the number of bits
    assert full["i_enob_conditional"].value == pytest.approx(float(N), abs=2e-3)
    assert full["i_sqnr_conditional_db"].value == pytest.approx(d["sqnr_full_scale_db"].value, abs=1e-9)
    assert d["i_sqnr_measured_db"].kind == "estimate" and d["i_enob_from_measured_sqnr"].status == "MODEL"
    # measured SQNR: the AC power of the quantizer input over the power of the quantizer error, written independently with numpy (the B8 row is the DC-inclusive ratio of the sample)
    vin = run["B8"].arrays["i_v_input_v"]
    e = run["B8"].arrays["i_level_v"] - vin
    exp = 10.0 * math.log10(float(np.mean((vin - np.mean(vin)) ** 2)) / float(np.mean(e ** 2)))
    assert d["i_sqnr_measured_db"].value == pytest.approx(exp, abs=1e-9)
    assert d["i_enob_from_measured_sqnr"].value == pytest.approx((exp - 1.76) / 6.02, abs=2e-3)
    # the conditions are reported: a beat of a quarter of the range spans many LSB but is only sine-like for one target
    assert d["i_sqnr_conditions_met"].kind == "indicator"


def test_range_use_and_saturation_headroom_follow_the_definitions():
    st, run = scene(SAW)
    d = K.derived_quantities("S8", st, run)
    x = run["B8"].arrays["i_x_v"]
    lo, hi = float(x.min()), float(x.max())
    assert d["i_analog_min_v"].value == lo and d["i_analog_max_v"].value == hi
    assert d["i_range_utilization"].value == pytest.approx((hi - lo) / 4.0, rel=1e-15)
    U, Lo = 2047.5 * 2.0 ** -10, -2048.5 * 2.0 ** -10
    exp = min(20.0 * math.log10(U / hi), 20.0 * math.log10(abs(Lo) / abs(lo)))
    assert d["i_saturation_headroom_db"].value == pytest.approx(exp, abs=1e-9) and d["i_no_overload"].value is True
    m = ear.saturation_margin(_cfg(st), hi, lo)
    assert d["i_saturation_headroom_db"].value == m.headroom_db
    # a reference that is too small clips: headroom <= 0 and the saturated count equals the engine's
    stc, runc = scene(SAW, ("adc.v_ref_v", 0.1))
    dc = K.derived_quantities("S8", stc, runc)
    assert dc["i_saturation_headroom_db"].value < 0.0 and dc["i_no_overload"].value is False
    assert dc["i_n_saturated"].value == runc["B8"].derived["i_n_saturated"].value == int(np.count_nonzero(runc["B8"].arrays["i_saturated"])) > 0
    pq = K.plot_data("s8_quantized", stc, runc)
    sat = [m for m in pq.markers if m.name == "saturated samples I"][0]
    assert sat.x.size == dc["i_n_saturated"].value


def test_aperture_gain_is_the_sinc_of_the_largest_beat_times_the_aperture():
    ta = 1.0e-4
    st, run = scene(SAW, ("record.oversample", 4), ("adc.aperture_t_a_s", ta), ("record.t0_s", 0.01))
    d = K.derived_quantities("S8", st, run)
    fb = d["nominal_beat_max_hz"].value
    x = math.pi * fb * ta
    assert d["aperture_gain"].value == pytest.approx(math.sin(x) / x, rel=1e-12) and d["aperture_gain"].status == "MODEL"
    assert d["aperture_gain"].value == eani.aperture_gain(fb, ta)


# ------------------------------------------------------------------------------------------------ transfer curve
def test_transfer_curve_is_adc_quantize_and_the_independent_floor_formula():
    st, run = scene(SAW)
    pd = K.plot_data("s8_transfer", st, run, {"s8_transfer_points": 4001, "s8_transfer_scatter": 50})
    cfg = _cfg(st)
    lvl = pd.get("quantized level")
    out = eadc.quantize(lvl.x, cfg)
    assert same(lvl.y, out.level_v) and same(pd.get("error (level - input)").y, out.error_v)
    c, v = _quantize_oracle(lvl.x, 2.0 ** -10, -2048, 2047)
    assert np.array_equal(lvl.y, v)
    err = pd.get("error (level - input)").y
    inside = (lvl.x >= -2048.5 * 2.0 ** -10) & (lvl.x < 2047.5 * 2.0 ** -10)
    assert np.max(np.abs(err[inside])) <= 0.5 * 2.0 ** -10 and np.max(np.abs(err[~inside])) > 0.5 * 2.0 ** -10    # |e| <= LSB/2 inside, larger when clipped
    assert np.array_equal(pd.get("ideal line (output = input)").y, lvl.x)
    sc = [m for m in pd.markers if m.name.startswith("record samples I")][0]
    assert sc.x.size == 50 and np.array_equal(sc.x, run["B8"].arrays["i_x_v"][:50]) and np.array_equal(sc.y, run["B8"].arrays["i_level_v"][:50])
    assert [v.name for v in pd.vlines] == ["lower no-overload limit", "upper no-overload limit"]
    assert pd.x_unit == "V" and pd.panels[0].y_unit == "V"
    p0 = K.plot_data("s8_transfer", st, run, {"s8_transfer_scatter": 0})
    assert not [m for m in p0.markers if m.name.startswith("record")]


# ------------------------------------------------------------------------------------------------ real channel, clocks, CW
def test_real_channel_has_one_unprefixed_channel_and_the_same_quantizer():
    st, run = scene(SAWR)
    for pid in K.PLOT_IDS["S8"]:
        assert K.plot_data(pid, st, run).status == "EVALUATED", pid
    pd = K.plot_data("s8_quantized", st, run)
    assert len(pd.panels) == 2 and {s.name for s in pd.series} >= {"ideal sample", "quantized level", "code"}
    d = K.derived_quantities("S8", st, run)
    assert "sqnr_conditional_db" in d and "i_sqnr_conditional_db" not in d
    ps = K.plot_data("s8_spectra", st, run)
    assert ps.get("ideal samples (before quantization)").x[0] >= 0.0                    # a real record: one-sided spectra
    b8 = run["B8"]
    assert np.array_equal(K.plot_data("s8_error", st, run).get("quantization error").y, b8.arrays["level_v"] - b8.arrays["v_input_v"])


def test_lab_class_cw_adc_example_numbers():
    st, run = scene(CWI)                                                               # 12 bit, V_ref = 12.5 mV, fs = 40 Hz
    d = K.derived_quantities("S8", st, run)
    assert d["lsb_v"].value == 0.025 / 4096 and d["sample_period_s"].value == 0.025 and d["nyquist_hz"].value == 20.0
    for pid in K.PLOT_IDS["S8"]:
        assert K.plot_data(pid, st, run).evaluated


def test_derived_quantities_carry_units_kinds_and_statuses_of_the_vocabulary():
    st, run = scene(SAW)
    d = K.derived_quantities("S8", st, run)
    for v in d.values():
        assert v.status in C.DERIVED_STATUSES and v.kind in K.KINDS and isinstance(v.unit, str) and v.unit
    assert d["lsb_v"].unit == "V" and d["nyquist_hz"].unit == "Hz" and d["sample_period_s"].unit == "s" and d["code_count"].unit == "1"
    assert d["quantization_noise_power_v2"].unit == "V^2" and d["i_saturation_headroom_db"].unit == "dB" and d["i_enob_conditional"].unit == "bit"
    assert d["quantization_psd_model_v2_per_hz"].unit == "V^2/Hz" and d["quantization_psd_model_v2_per_hz"].status == "MODEL"
    assert d["input_certified"].value is False and d["nyquist_status"].status == "NOT_EVALUATED"          # the chain-built record carries no Stage 7 certification
