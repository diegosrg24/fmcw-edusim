"""A0c fix pass 2 (findings sci-A0c-R2-01 ... R2-04): the noisy B7 arrays and their identities with B6 / B8, the Run-button gate of a partial recomputation and of a windowed estimator,
and the four behaviours a reviewer's mutants of lab_chain.py exposed as untested (CW Doppler alias threshold, B7 response grid, B7 beat estimate under noise, sign of the truth LO
frequency). Oracles are INDEPENDENT of lab_chain (direct fmcwsim calls with the same configuration, closed forms, numpy). Tolerances are DERIVED (stated) or EMPIRICAL (value stated). SYNTHETIC."""
import math
import re
import time

import numpy as np
import pytest

import test_lab_chain_common as T
from fmcwsim import ext_chain as ec
from fmcwsim import ext_if as ei
from fmcwsim import lab_chain as C
from fmcwsim import lab_core as L

BLK = L.BLOCKS
NOISE_CW = [("mixer.noise_mode", "envelope"), ("mixer.noise_seed", 11), ("mixer.noise_additive_density_v2_hz", 4.0e-12), ("mixer.noise_additive_band_hz", 15.0), ("dsp.route", "none")]


# ============================================================================== sci-A0c-R2-01: B7 under a seeded noise realization
@pytest.fixture(scope="module")
def noisy_cw():
    st = T.setp(T.preset("ref_cw_iq_single_lab_if"), NOISE_CW)
    return st, C.ChainRunner().run(st, "B9", explicit=True, with_truth=False)


def test_b6_to_b7_to_b8_identity_holds_under_noise(noisy_cw):
    st, run = noisy_cw
    b6, b7, b8 = run["B6"], run["B7"], run["B8"]
    assert all(run.status(b) == "EVALUATED" for b in BLK), [(b, run.status(b)) for b in BLK]
    noise = b6.arrays["i_v"] - b6.arrays["i_signal_v"]
    assert float(np.std(noise)) > 0.0                                                         # a realization is active (a vacuous test would pass with noise off)
    # the E5 channels WITH the realization are the B7 input WITH the realization (bitwise); the signal-only channels are the signal-only B7 input
    assert T.same(b6.arrays["i_v"], b7.arrays["input_with_noise_i_v"]) and T.same(b6.arrays["q_v"], b7.arrays["input_with_noise_q_v"])
    assert T.same(b6.arrays["i_signal_v"], b7.arrays["input_i_v"]) and T.same(b6.arrays["q_signal_v"], b7.arrays["input_q_v"])
    assert not T.same(b6.arrays["i_v"], b7.arrays["input_i_v"])                                  # ... and the two are different arrays, named as such
    # the filtered realization is what the ADC digitizes: output_with_noise == analog == B8 analog == the quantizer input (oversample 1, no impairment)
    assert T.same(b7.arrays["output_with_noise_i_v"], b7.arrays["analog_i_v"]) and T.same(b7.arrays["output_with_noise_q_v"], b7.arrays["analog_q_v"])
    assert T.same(b7.arrays["analog_i_v"], b8.arrays["analog_i_v"]) and T.same(b8.arrays["i_x_v"], b7.arrays["analog_i_v"]) and T.same(b8.arrays["q_x_v"], b7.arrays["analog_q_v"])
    assert not T.same(b7.arrays["output_i_v"], b7.arrays["analog_i_v"])                         # the signal-only output is NOT what the ADC sees: said by the names / kinds below
    assert T.same(b7.arrays["output_with_noise_z_v"], b7.arrays["output_with_noise_i_v"] + 1j * b7.arrays["output_with_noise_q_v"])


def test_b7_noise_arrays_have_kind_realization_and_the_signal_only_arrays_are_named_and_tagged(noisy_cw):
    _, run = noisy_cw
    b7 = run["B7"]
    for nm in ("input_with_noise_i_v", "input_with_noise_q_v", "output_with_noise_i_v", "output_with_noise_q_v", "output_with_noise_z_v", "analog_i_v", "analog_q_v"):
        assert b7.kinds[nm] == "realization", nm
    for plain, explicit in (("input_i_v", "input_signal_i_v"), ("input_q_v", "input_signal_q_v"), ("output_i_v", "output_signal_i_v"), ("output_q_v", "output_signal_q_v"),
                            ("output_z_v", "output_signal_z_v")):
        assert b7.arrays[explicit] is b7.arrays[plain] and b7.kinds[explicit] == b7.kinds[plain] and b7.units[explicit] == b7.units[plain], plain
    assert all(b7.kinds[n] in ("deterministic_value", "representation") for n in ("input_i_v", "output_i_v", "output_z_v"))
    assert any("SIGNAL-ONLY" in n and "input_with_noise" in n for n in b7.notes)                  # the block says which arrays carry the realization
    for nm in ("input_with_noise_i_v", "output_with_noise_i_v", "output_signal_i_v"):
        assert not b7.arrays[nm].flags.writeable and b7.units[nm] == "V"


def test_b7_filtered_noise_is_the_engine_realization_and_is_attenuated_by_the_lowpass(noisy_cw):
    st, run = noisy_cw
    b7 = run["B7"]
    ref = ec.run(C.build_scenario(st, "B9"))                                                    # direct engine call with the identical configuration (the oracle)
    sn = ref.if_.channels(noise=True)
    assert T.same(b7.arrays["output_with_noise_i_v"], sn.output_i_v) and T.same(b7.arrays["input_with_noise_q_v"], sn.input_q_v)
    # DERIVED physical expectation: the second-order Butterworth low-pass (fc = 1 Hz) filters a white noise realization of declared band B = 15 Hz sampled at fs = 40 Hz:
    # std ratio = sqrt(ENBW / B_eff) with ENBW = fc (pi / 4) / sin(pi / 4) = 1.11 Hz, B_eff between 15 and fs / 2 = 20 Hz -> 0.236 ... 0.272 (measured 0.25). The band below is that
    # interval widened by 5 sigma of a variance estimate with N_eff ~ 2 fc T ~ 55 independent samples (sigma_rel(std) = 0.5 sqrt(2 / 55) = 0.095): [0.236 - 0.47 x 0.236 ...]
    n_in = float(np.std(run["B6"].arrays["i_v"] - run["B6"].arrays["i_signal_v"]))
    n_out = float(np.std(b7.arrays["output_with_noise_i_v"] - b7.arrays["output_signal_i_v"]))
    assert 0.12 < n_out / n_in < 0.41, n_out / n_in


@pytest.mark.parametrize("name", [T.SCALED_SAW_IF, "ref_triangle_real_single_scaled_if"])
def test_a_swept_chain_with_an_rf_rate_realization_has_the_same_naming_in_both_architectures(name):
    st = T.setp(T.short(T.preset(name), 4), [("dsp.route", "none"), ("record.fs_hz", 40000.0), ("record.n_samples", 490 * 4), ("rx.noise_enabled", True), ("rx.noise_bandwidth_hz", 2000.0),
                                             ("mixer.noise_mode", "rf"), ("mixer.noise_stage4_budget", True), ("mixer.noise_additive_density_v2_hz", 0.0)])
    run = C.ChainRunner().run(st, "B8", explicit=True, with_truth=False)
    assert run.status("B7") == "EVALUATED"
    b6, b7 = run["B6"], run["B7"]
    sfx = "_i" if st.mixer.architecture == "iq" else ""
    mix, mix_sig = ("i_v", "i_signal_v") if sfx else ("if_v", "if_signal_v")
    assert T.same(b6.arrays[mix], b7.arrays[f"input_with_noise{sfx}_v"]) and T.same(b6.arrays[mix_sig], b7.arrays[f"input_signal{sfx}_v"])
    assert T.same(b7.arrays[f"input_signal{sfx}_v"], b7.arrays[f"input{sfx}_v"])
    assert T.same(b7.arrays[f"output_with_noise{sfx}_v"], b7.arrays[f"analog{sfx}_v"]) and not T.same(b7.arrays[f"output_signal{sfx}_v"], b7.arrays[f"analog{sfx}_v"])
    assert b7.kinds[f"input_with_noise{sfx}_v"] == "realization" and b7.kinds[f"output_signal{sfx}_v"] == "deterministic_value"
    assert any("seeded noise realization" in n for n in b7.notes)


def test_without_a_realization_the_signal_only_arrays_are_the_adc_input_and_no_noise_arrays_exist():
    st = T.setp(T.short(T.preset(T.SCALED_SAW_IF), 30), [("dsp.route", "none")])
    b7 = C.ChainRunner().run(st, "B7", explicit=True, with_truth=False)["B7"]
    assert not [k for k in b7.arrays if "with_noise" in k] and not any("seeded noise realization" in n for n in b7.notes)
    ok = np.isfinite(b7.arrays["output_i_v"])
    assert T.same(b7.arrays["output_i_v"][ok], b7.arrays["analog_i_v"][ok]) and b7.arrays["output_signal_i_v"] is b7.arrays["output_i_v"]
    real = T.short(T.preset("ref_sawtooth_real_single_scaled_if"), 30)
    r7 = C.ChainRunner().run(T.setp(real, [("dsp.route", "none")]), "B7", explicit=True, with_truth=False)["B7"]
    assert r7.arrays["input_signal_v"] is r7.arrays["input_v"] and r7.arrays["output_signal_v"] is r7.arrays["output_v"]


# ============================================================================== sci-A0c-R2-02 / -03: what the Run button gates
def test_the_estimate_of_a_windowed_estimator_uses_the_samples_it_receives():
    st0 = L.preset_state("ref_cw_iq_multi_lab_if")
    assert (st0.dsp.record_start_s, st0.dsp.record_stop_s) == (5.0, 30.0) and st0.dsp.route == "cw_sidebands"
    for n in (4000, 20000):
        st = L.set_field(st0, "record.n_samples", n)
        n_eff = C.dsp_window_samples(st)
        assert n_eff == 1000                                                                     # 25 s at fs = 40 Hz: the estimator never sees the other 3 000 / 19 000 samples
        cls, est = C.gate_cost("B9", st)
        full = L.cost_estimate_s("B9", st)
        assert full - est == pytest.approx(L.dsp_cost_estimate_s(st) - L.dsp_cost_estimate_s(L.set_field(st, "record.n_samples", n_eff)), rel=1e-12)   # the same lab_core DSP model, at n_eff
        assert est < full and (n < 20000 or est < 0.1 * full) and cls == ("run" if est > L.AUTO_BUDGET_S else "auto")
    st = L.set_field(st0, "record.n_samples", 20000)
    assert L.dsp_cost_estimate_s(st) > 40.0 and C.gate_cost("B9", st)[1] < 5.0                  # the superlinear table at 20 000 samples was the false 'estimated 54 s'


def test_the_gated_estimate_brackets_the_measured_cost_of_the_cw_laboratory_records():
    """EMPIRICAL (this machine, one process): the whole chain of the CW lab preset with a 25 s estimator window, run from scratch. The estimate must not UNDER-state the cost by more
    than the factor-3 band of lab_core (the existing band) and must not over-state it by more than one order of magnitude (it did by 2 - 3 before the fix: 54 s vs 1.2 s)."""
    st0 = L.preset_state("ref_cw_iq_multi_lab_if")
    for n in (4000, 20000):
        st = L.set_field(st0, "record.n_samples", n)
        t0 = time.perf_counter()
        run = C.ChainRunner().run(st, "B9", explicit=True, with_truth=False)
        wall = time.perf_counter() - t0
        assert run.status("B9") == "EVALUATED"
        est = C.gate_cost("B9", st)[1]
        assert wall <= 3.0 * est + 0.5, (n, wall, est)                                           # never under-stated beyond the band (measured 0.68 s vs 0.76 s, 1.24 s vs 3.19 s)
        assert est <= 10.0 * max(wall, 0.05), (n, wall, est)                                     # not over-stated by an order of magnitude


@pytest.mark.parametrize("window", [(5.0, 30.0), (0.0, 10.0), (12.34, 13.9), (1.0e-3, 7.0), (24.0, 99.0), (9.999999999, 20.0)])
def test_dsp_window_samples_equals_the_engine_window_count(window):
    """The count of nominal instants t0 + k / fs inside [lo, hi) with the engine's tolerance 1e-9 / fs (independent: numpy searchsorted on the nominal grid, as ext_chain._window_record)."""
    st = L.set_fields(L.preset_state("ref_cw_iq_multi_lab_if"), [("record.n_samples", 1000), ("dsp.record_start_s", window[0]), ("dsp.record_stop_s", window[1])])
    rec = st.record
    t = rec.t0_s + np.arange(rec.n_samples) / rec.fs_hz
    tol = 1.0e-9 / rec.fs_hz
    ref = int(np.searchsorted(t, window[1] - tol, side="left")) - int(np.searchsorted(t, window[0] - tol, side="left"))
    assert C.dsp_window_samples(st) == max(1, ref)


def test_the_window_count_of_the_gate_is_the_count_the_estimator_reports():
    st = L.preset_state("ref_cw_iq_multi_lab_if")
    run = C.ChainRunner().run(st, "B9", explicit=True, with_truth=False)
    note = [w for w in run["B9"].warnings if w.startswith("record_window_s:")]
    assert note, run["B9"].warnings
    got = int(re.search(r"received (\d+) of (\d+) samples", note[0]).group(1))
    assert got == C.dsp_window_samples(st) == 1000 and int(re.search(r"received (\d+) of (\d+) samples", note[0]).group(2)) == st.record.n_samples == 1200
    short = L.set_field(st, "record.n_samples", 1000)                                              # a window that runs past the end of the record is clipped (25 s record: 5 s ... 25 s)
    r2 = C.ChainRunner().run(short, "B9", explicit=True, with_truth=False)
    got2 = int(re.search(r"received (\d+) of", [w for w in r2["B9"].warnings if w.startswith("record_window_s:")][0]).group(1))
    assert got2 == C.dsp_window_samples(short) == 800
    assert C.dsp_window_samples(L.set_fields(st, [("dsp.record_start_s", None), ("dsp.record_stop_s", None)])) == st.record.n_samples


def test_needs_run_text_states_the_model_estimate_and_its_scope():
    st = L.default_state("lab_class_example")
    r = C.ChainRunner()
    run = r.run(st, "B9")
    txt = run["B3"].reasons[0].text
    assert "from scratch" in txt and "model estimate" in txt and "may over-estimate" in txt
    r.run(st, "B9", explicit=True)
    new = L.set_field(st, "mixer.lo_phase_rad", 0.5)
    run2 = r.run(new, "B9")
    assert run2.needs_run == BLK[5:] and "from scratch" in run2["B6"].reasons[0].text            # B6 and the echoes under it are recomputed: the whole cumulative estimate
    assert "upstream block B6 has not been run" in run2["B7"].reasons[0].text
    assert r.gate(new, "B6") == C.gate_cost("B6", new, "B5")


def test_the_isolated_gate_consults_the_cache_of_the_canonical_upstream():
    st = T.short(T.preset(T.SCALED_SAW_IF), 40).with_mode("isolated")
    r = C.ChainRunner()
    first = r.gate(st, "B8")
    assert first[0] in ("auto", "run") and first[1] == pytest.approx(C.gate_cost("B8", L.canonical_state(st, "B8"), None)[1])
    r.run(st, "B8", blocks=("B7",), explicit=True, with_truth=False)
    after = r.gate(st, "B8")
    assert after[1] == pytest.approx(L.cost_estimate_s("B8", L.canonical_state(st, "B8")) - L.cost_estimate_s("B7", L.canonical_state(st, "B8")))
    assert after[1] <= first[1]
    assert r.gate(st, "B7") == ("auto", 0.0)


# ============================================================================== sci-A0c-R2-04: behaviours the reviewer's mutants left untested
@pytest.mark.parametrize("fd", [25.0, 45.0])
def test_cw_alias_warning_is_raised_between_half_fs_and_fs_and_the_sampled_line_folds_exactly(fd):
    """f_D = 25 and 45 Hz at fs = 40 Hz are above fs / 2 = 20 Hz (and 45 above fs): the warning must fire (threshold fs / 2, not fs), name the folded frequency, and the E5 samples must
    really contain the folded line (independent numpy: unwrapped phase slope of the sampled I + jQ)."""
    st0 = T.preset("ref_cw_iq_single_lab_noif")
    tid = st0.targets.enabled[0].id
    lam = st0.propagation.c_mps / st0.generator.f0_hz
    s = L.set_fields(st0, [(f"targets[{tid}].motion", "constant_velocity"), (f"targets[{tid}].velocity_mps", fd * lam / 2.0), (f"targets[{tid}].range_m", 3.0), ("dsp.route", "none")])
    run = C.ChainRunner().run(s, "B8", explicit=True, with_truth=False)
    fs = s.record.fs_hz
    assert fs == 40.0 and run.status("B8") == "EVALUATED"
    warn = [w for w in run["B8"].warnings if "N-ADC-ALIAS" in w]
    assert warn and f"max|f_D| = 2 max|v| / lambda = {fd:.6g} Hz > f_s / 2 = 20 Hz" in warn[0]
    folded = ((-fd + fs / 2) % fs) - fs / 2                                                      # the line sits at -f_D (v > 0 receding), folded to (-fs / 2, fs / 2]
    assert f"folds to |f| = {abs(folded):.6g} Hz" in warn[0]
    z, t = run["B6"].arrays["z_v"], run["B6"].arrays["t_dense_s"]
    slope = np.polyfit(t, np.unwrap(np.angle(z)), 1)[0] / (2.0 * math.pi)
    assert slope == pytest.approx(folded, abs=1.0e-6)                                            # DERIVED: a pure tone sampled at 40 Hz: the unwrapped-phase fit is exact to rounding (1e-9 rad / 25 s)
    assert any(r.parameter == "N-ADC-ALIAS" and r.status == "NOT_EVALUATED" for r in run["B8"].reasons)


def test_cw_alias_warning_is_silent_at_or_below_half_fs_and_names_where_the_fold_happens():
    assert C.cw_alias_warning(10.0, 40.0) is None and C.cw_alias_warning(20.0, 40.0) is None       # strict inequality: f_D = fs / 2 is the Nyquist frequency, not above it
    assert C.cw_alias_warning(20.0000001, 40.0) is not None
    a = C.cw_alias_warning(25.0, 40.0, 1, True)
    assert "oversample = 1" in a and "cannot anti-alias" in a and "folds to |f| = 15 Hz" in a
    b = C.cw_alias_warning(25.0, 40.0, 4, True)                                                   # 25 Hz < f_grid / 2 = 80 Hz: the IF chain acts on the dense grid before the decimation
    assert "dense grid" in b and "NOT_EVALUATED here" in b
    c = C.cw_alias_warning(25.0, 40.0, 4, False)
    assert "there is no IF chain" in c
    d = C.cw_alias_warning(170.0, 40.0, 4, True)                                                  # above f_grid / 2 = 80 Hz: already aliased in the E5 samples
    assert "aliased in the samples themselves" in d and f"folds to |f| = {abs(170.0 - round(170.0 / 40.0) * 40.0):.6g} Hz" in d


def test_b7_response_grid_ends_at_the_dense_nyquist_frequency():
    """The B7 frequency grid is geometric up to f_grid / 2, f_grid = oversample x f_s: the TIME axis of the same block is the independent oracle (f_hi = 1 / (2 dt_dense))."""
    st = T.setp(T.short(T.preset(T.SCALED_SAW_IF), 30), [("dsp.route", "none"), ("record.oversample", 4)])
    b7 = C.ChainRunner().run(st, "B7", explicit=True, with_truth=False)["B7"]
    assert b7.status == "EVALUATED"
    t = b7.arrays["t_dense_s"]
    dt = float(t[1] - t[0])
    f = b7.arrays["response_freq_hz"]
    assert dt == pytest.approx(1.0 / (4 * st.record.fs_hz), rel=1e-12)
    assert f[-1] == pytest.approx(0.5 / dt, rel=1e-12) and f[-1] == pytest.approx(0.5 * 4 * st.record.fs_hz, rel=1e-12)
    assert f[0] == pytest.approx(max(1.0e-4 * f[-1], 1.0e-3), rel=1e-12)
    ratios = f[1:] / f[:-1]
    assert np.allclose(ratios, ratios[0], rtol=1e-12)                                              # geometric
    one_x = T.setp(st, [("record.oversample", 1)])
    f1 = C.ChainRunner().run(one_x, "B7", explicit=True, with_truth=False)["B7"].arrays["response_freq_hz"]
    assert f1[-1] == pytest.approx(0.5 * st.record.fs_hz, rel=1e-12) and f1[-1] * 4 == pytest.approx(f[-1], rel=1e-12)


@pytest.fixture(scope="module")
def noisy_swept():
    st = T.setp(T.short(T.preset(T.SCALED_SAW_IF), 4), [("dsp.route", "none"), ("record.fs_hz", 40000.0), ("record.n_samples", 490 * 4), ("rx.noise_enabled", True), ("rx.noise_bandwidth_hz", 2000.0),
                                                        ("mixer.noise_mode", "rf"), ("mixer.noise_stage4_budget", True), ("mixer.noise_additive_density_v2_hz", 0.0)])
    return st, C.ChainRunner().run(st, "B7", explicit=True, with_truth=False)["B7"]


def test_b7_beat_estimate_under_noise_is_the_engine_estimate_of_the_noisy_channels(noisy_swept):
    st, b7 = noisy_swept
    assert b7.status == "EVALUATED" and any("seeded noise realization" in n for n in b7.notes)
    p = b7.objects["p"]
    assert p.noise_available
    noisy, clean = ei.estimate_beat(p.channels(noise=True)), ei.estimate_beat(p.channels())     # direct engine calls with the identical object (the oracle)
    assert noisy.f_hz != clean.f_hz                                                               # the test is sensitive: the realization moves the fit (measured 1.1e-5 Hz)
    assert b7.value("beat_estimate_hz") == noisy.f_hz and b7.value("beat_estimate_hz") != clean.f_hz
    assert b7.value("beat_resolution_hz") == noisy.resolution_hz
    # the estimate is a tone fit of ONE resolution cell around the theory: the noise does not change the physics of the estimate
    assert abs(b7.value("beat_estimate_hz") - clean.f_hz) <= b7.value("beat_resolution_hz")


def test_the_truth_lo_frequency_is_the_generator_instantaneous_frequency():
    """B6 truth `lo_frequency_hz` = echo frequency - beat: the LO is the (undelayed) generator frequency at the instant (independent: the waveform's inst_frequency). A flipped sign of
    the beat (echo + beat) would be off by 2 f_b (hundreds of Hz here)."""
    st = T.setp(T.short(T.preset(T.SCALED_SAW_IF), 40), [("dsp.route", "none")])
    run = C.ChainRunner().run(st, "B6", explicit=True, with_truth=False)
    b3, b6 = run["B3"], run["B6"]
    t = b3.arrays["t_dense_s"]
    f_gen = T.d_waveform(st).inst_frequency(t)
    lo = b6.truth["lo_frequency_hz"][0]
    ok = np.isfinite(lo)
    assert ok.sum() > 3000
    assert np.max(np.abs(lo[ok] - f_gen[ok])) < 1.0e-9 * st.generator.f0_hz * 4                   # DERIVED: a difference of two ~kHz floats, rounding ~ 4 eps f ~ 1e-12 Hz; bound 4e-6 Hz is generous
    assert abs(float(np.nanmax(np.abs(b6.truth["beat_frequency_hz"][0])))) > 100.0                 # the beat is far from zero: the sign test has teeth
    echo = b6.arrays["echo_frequency_hz"]
    assert np.max(np.abs((echo[0][ok] - b6.truth["beat_frequency_hz"][0][ok]) - f_gen[ok])) < 1.0e-6
    cw = C.ChainRunner().run(T.setp(T.preset("ref_cw_iq_single_lab_noif"), [("dsp.route", "none")]), "B6", explicit=True, with_truth=False)["B6"]
    assert np.all(cw.truth["lo_frequency_hz"] == cw.truth["lo_frequency_hz"].flat[0]) or np.ptp(cw.truth["lo_frequency_hz"]) < 1.0e-6   # CW: a constant LO
    assert cw.truth["lo_frequency_hz"].flat[0] == pytest.approx(T.preset("ref_cw_iq_single_lab_noif").generator.f0_hz, rel=1e-13)
