"""A1a_compute -- scope 1 (signal generation / VCO): the three plots, the derived quantities and the refusals against INDEPENDENT oracles: closed forms written from the definition of
the waveforms, direct fmcwsim calls with a hand-built configuration (tests/test_lab_chain_common.py), numpy / scipy for the spectra. Tolerances are DERIVED (stated) or EMPIRICAL
(measured value stated). SYNTHETIC."""
import math

import numpy as np
import pytest
from scipy import signal as sps

import test_lab_compute_a_common as K
from fmcwsim import dsp_radar as dr
from fmcwsim import lab_core as L
from fmcwsim import wave_spectrum as ws

EPS = float(np.finfo(float).eps)
LAB = {"cw": "ref_cw_iq_single_lab_noif", "sawtooth": "ref_sawtooth_iq_single_lab_noif", "triangle": "ref_triangle_iq_single_lab_noif", "sfcw": "ref_sfcw_iq_single_lab_noif"}
SCL = {"sawtooth": "ref_sawtooth_iq_single_scaled_noif", "triangle": "ref_triangle_iq_single_scaled_noif", "sfcw": "ref_sfcw_iq_single_scaled_noif"}
CASES = [(f"lab_{k}", K.preset(v)) for k, v in LAB.items()] + [(f"scaled_{k}", K.preset(v)) for k, v in SCL.items()] + [("scaled_cw", L.set_field(K.scaled(), "generator.kind", "cw"))]
IDS = [c[0] for c in CASES]
FULL = {"n_cycles": None}                                  # the whole generator view window (the default draws only the first 20 cycles: see test_default_signal_draws_the_first_20_cycles)


def frequency_series(plot):
    return plot.series_named("f(t) commanded frequency")


# ============================================================================== plot 1: instantaneous frequency
@pytest.mark.parametrize("name,state", CASES, ids=IDS)
def test_frequency_equals_the_engine_and_the_definition(name, state):
    p = K.pd("b1.inst_frequency", state)
    assert p.status == "EVALUATED" and p.block == "B1" and p.cost_class == "auto" and p.label == "SYNTHETIC"
    s = frequency_series(p)
    t = K.law_time(state)
    assert s.x.shape == (1201,) and np.array_equal(s.x, t) and s.x_unit == "s" and s.y_unit == "Hz"
    w = K.d_wave(state)
    assert np.array_equal(s.y, w.inst_frequency(t))                                       # the very engine call, bit for bit
    f_ref = K.closed_form_frequency(state, t)
    ok = K.boundary_free(state, t, 1.0e-9 * max(w.T_rep if math.isfinite(w.T_rep) else 1.0, 1e-3))
    f_max = float(w.f_max)
    assert np.max(np.abs(s.y[ok] - f_ref[ok])) <= 8.0 * EPS * f_max + 1e-12              # DERIVED: a few ulp of f0 + S tau (the rounding of the product and the sum)
    assert s.kind == "deterministic_value" and s.panel == 0 and s.transform == "real"


@pytest.mark.parametrize("name,state", [c for c in CASES if "cw" not in c[0] and "sfcw" not in c[0]], ids=[i for i in IDS if "cw" not in i and "sfcw" not in i])
def test_control_voltage_is_the_affine_copy_of_the_frequency(name, state):
    p = K.pd("b1.inst_frequency", state)
    g = state.generator
    v = p.series_named("v(t) control voltage")
    f = frequency_series(p)
    assert v.y_unit == "V" and v.panel == 1 and np.array_equal(v.x, f.x)
    ref = g.v0_v + (f.y - g.f0_hz) / g.k_v_hz_per_v                                          # V = V0 + (f - f0) / K_v, the definition of the linear VCO
    assert np.max(np.abs(v.y - ref)) <= 1e-12 * max(1.0, float(np.max(np.abs(ref))))        # DERIVED: one subtraction and one division of float64 numbers
    swing = g.bandwidth_hz / g.k_v_hz_per_v                                                   # V_pp = B / K_v
    assert g.v0_v <= float(np.min(v.y)) and float(np.max(v.y)) <= g.v0_v + swing * (1.0 + 1e-12) and float(np.max(v.y)) >= g.v0_v + swing * (1.0 - 3.0 / 400.0)   # the last sample before a reset is one sample short of the swing: DERIVED, one sample step is T_rep/400 of the repetition (1201 points over 3 repetitions), i.e. (T_rep/T_c)/400 of the swing, <= 3/400 for the cases here (T_idle < 2 T_c); a vacuous version of this line (literal backslash-n inside a comment) was found by the review
    assert p.derived["voltage_swing"].value == pytest.approx(swing, rel=1e-12)


@pytest.mark.parametrize("name,state", [c for c in CASES if c[0] in ("lab_cw", "lab_sfcw", "scaled_sfcw")], ids=["lab_cw", "lab_sfcw", "scaled_sfcw"])
def test_no_voltage_panel_without_a_continuous_sweep(name, state):
    p = K.pd("b1.inst_frequency", state)
    assert len(p.panels) == 1 and p.names() == ("f(t) commanded frequency",)


def test_frequency_annotations_and_options():
    st = K.lab()
    p = K.pd("b1.inst_frequency", st)
    ann = {a.name: a for a in p.annotations}
    assert ann["f_min"].y == st.generator.f0_hz and ann["f_max"].y == pytest.approx(st.generator.f0_hz + st.generator.bandwidth_hz, rel=1e-15)
    assert ann["f_min"].kind == "hline" and ann["f_min"].y_unit == "Hz"
    q = K.pd("b1.inst_frequency", st, {"show_voltage": False})
    assert len(q.panels) == 1 and "v(t) control voltage" not in q.names()


def test_frequency_custom_window_is_re_evaluated_on_the_requested_grid():
    st = K.lab()
    p = K.pd("b1.inst_frequency", st, {"t_start_s": 0.019, "t_stop_s": 0.021, "n_points": 401})
    s = frequency_series(p)
    t = np.linspace(0.019, 0.021, 401)
    assert np.array_equal(s.x, t) and np.array_equal(s.y, K.d_wave(st).inst_frequency(t))
    assert p.window["n_points"] == 401 and "re-evaluated" in p.window["grid"] and "re-evaluated" in " ".join(p.engine_calls)
    # the reset at t = Tc = 20 ms is visible: the frequency falls by B across it
    jump = s.y[np.searchsorted(s.x, 0.02) - 1] - s.y[np.searchsorted(s.x, 0.02)]
    assert jump == pytest.approx(st.generator.bandwidth_hz, rel=2e-3)                        # one sample step of the ramp (S dt = 25 GHz/s x 5 us = 0.13 MHz) of 505 MHz: 2.5e-4 < 2e-3
    bad = K.A.plot_data("b1.inst_frequency", st, None, {"t_start_s": 0.02, "t_stop_s": 0.01})
    assert bad.status == "REFUSED" and bad.series == () and bad.reasons[0].parameter == "options.t_stop_s"
    with pytest.raises(L.LabRefusal) as e:                                                  # an option outside its bounds / of the wrong type is a LabRefusal of the call
        K.A.plot_data("b1.inst_frequency", st, None, {"n_points": 3})
    assert e.value.parameter == "options.n_points"


def test_default_grid_is_the_block_arrays_themselves():
    st = K.lab()
    run = K.run_upto(st, "B1")
    p = K.A.plot_data("b1.inst_frequency", st, run)
    assert frequency_series(p).x is run["B1"].arrays["law_t_s"] and frequency_series(p).y is run["B1"].arrays["law_frequency_hz"]    # the same objects: no copy


# ============================================================================== derived quantities (units!)
def test_derived_sawtooth_closed_forms():
    st = K.lab()
    g = st.generator
    d = K.A.derived_quantities("scope1_generation", st)
    c = st.propagation.c_mps
    assert set(K.A.S1_DERIVED_KEYS) <= set(d)
    cases = {"f_min": (g.f0_hz, "Hz"), "f_max": (g.f0_hz + g.bandwidth_hz, "Hz"), "span": (g.bandwidth_hz, "Hz"), "slope": (g.bandwidth_hz / g.chirp_s, "Hz/s"),
             "t_rep": (g.chirp_s + g.idle_s, "s"), "wavelength": (c / g.f0_hz, "m"), "voltage_swing": (g.bandwidth_hz / g.k_v_hz_per_v, "V"), "bt_product": (g.bandwidth_hz * g.chirp_s, "1"),
             "range_resolution": (c / (2.0 * g.bandwidth_hz), "m"), "view_window": (g.spectrum_n_samples / g.spectrum_fs_hz, "s")}
    for k, (v, u) in cases.items():
        assert d[k].value == pytest.approx(v, rel=1e-12), k
        assert d[k].unit == u and d[k].status == "EVALUATED", k
    assert d["slope"].value == pytest.approx(25.25e9, rel=1e-12) and d["range_resolution"].value == pytest.approx(0.29683, abs=2e-5)     # the lab-class example: 25.25 GHz/s, 0.297 m
    assert d["unambiguous_range"].status == "NOT_EVALUATED" and d["unambiguous_range"].value is None and "stepped frequency" in d["unambiguous_range"].note
    assert d["view_cover"].value == pytest.approx((g.spectrum_n_samples / g.spectrum_fs_hz) / (g.chirp_s + g.idle_s), rel=1e-12)


def test_derived_triangle_idle_and_scaled_values():
    st = L.set_field(K.preset(LAB["sawtooth"]), "generator.idle_s", 5.0e-3)
    d = K.A.derived_quantities("scope1_generation", st)
    assert d["t_rep"].value == pytest.approx(25.0e-3, rel=1e-12)                              # T_c + T_idle
    tri = K.A.derived_quantities("scope1_generation", K.preset(LAB["triangle"]))
    assert tri["t_rep"].value == pytest.approx(40.0e-3, rel=1e-12)                            # two ramps, no idle time
    sc = K.A.derived_quantities("scope1_generation", K.scaled())
    assert sc["wavelength"].value == pytest.approx(1000.0 / 1000.0, rel=1e-12)                # c / f0 = 1000 m/s / 1 kHz = 1 m
    assert sc["slope"].value == pytest.approx(4000.0 / 10.0e-3, rel=1e-12) and sc["t_rep"].value == pytest.approx(12.25e-3, rel=1e-12)      # B / Tc and Tc + T_idle of the scaled scene


def test_derived_sfcw_uses_the_synthetic_bandwidth():
    st = K.preset(LAB["sfcw"])
    g = st.generator
    d = K.A.derived_quantities("scope1_generation", st)
    c = st.propagation.c_mps
    n, df = g.sfcw_n_steps, g.sfcw_step_hz
    assert d["range_resolution"].value == pytest.approx(c / (2.0 * n * df), rel=1e-12)       # c / (2 N df): the synthetic bandwidth N df, NOT the span (N - 1) df
    assert d["unambiguous_range"].value == pytest.approx(c / (2.0 * df), rel=1e-12) and d["unambiguous_range"].unit == "m"
    assert d["span"].value == pytest.approx((n - 1) * df, rel=1e-12) and d["sfcw_synthetic_bandwidth"].value == pytest.approx(n * df, rel=1e-12)
    assert d["t_rep"].value == pytest.approx(n * g.sfcw_t_step_s, rel=1e-12)
    for k in ("slope", "voltage_swing", "bt_product"):
        assert d[k].status == "NOT_EVALUATED" and d[k].value is None
    assert d["range_resolution"].value == pytest.approx(0.29683, abs=2e-5) and d["unambiguous_range"].value == pytest.approx(29.683, abs=2e-3)   # 0.297 m and 29.7 m (the example)


def test_derived_cw_has_no_bandwidth_and_no_repetition():
    d = K.A.derived_quantities("scope1_generation", K.preset(LAB["cw"]))
    assert d["span"].value == 0.0 and d["f_min"].value == d["f_max"].value == 2.4e9
    for k in ("slope", "t_rep", "range_resolution", "voltage_swing", "bt_product", "unambiguous_range", "view_cover"):
        assert d[k].value is None and d[k].status == "NOT_EVALUATED", k
    assert d["wavelength"].value == pytest.approx(K.C0 / 2.4e9, rel=1e-12)


def test_derived_agree_with_the_neighbouring_block_and_dsp_radar():
    st = K.lab()
    run = K.run_upto(st, "B2")
    d = K.A.derived_quantities("scope1_generation", st, run)
    b1 = run["B1"]
    assert d["f_min"].value == b1.value("f_min_hz") and d["slope"].value == b1.value("slope_hz_per_s")
    assert d["wavelength"].value == float(dr.wavelength(st.generator.f0_hz, st.propagation.c_mps))
    assert d["range_resolution"].value == float(dr.range_resolution_bandwidth(st.generator.bandwidth_hz, st.propagation.c_mps))
    # the isolated mode does not change scope 1 (the generator has no upstream block)
    iso = st.with_mode("isolated")
    p_int, p_iso = K.pd("b1.signal", st), K.A.plot_data("b1.signal", iso)
    assert np.array_equal(p_int.series[0].y, p_iso.series[0].y) and p_iso.mode == "isolated"


# ============================================================================== plot 2: the generated signal
def test_lab_envelope_signal_is_the_closed_form_on_the_first_ramp():
    st = K.lab()
    p = K.pd("b1.signal", st, FULL)
    g = st.generator
    assert p.window["representation"] == "envelope" and p.window["n_samples"] == 4096 and p.window["fs_hz"] == 2.0e9
    i, q = p.series_named("generator signal real part I"), p.series_named("generator signal imaginary part Q")
    n = g.spectrum_n_samples
    t = np.arange(n) / g.spectrum_fs_hz
    assert np.array_equal(i.x, t) and i.x_unit == "s" and i.y_unit == "V" and i.y is q.y                  # one complex array, two views (real / imaginary)
    f_c = 0.5 * (g.f0_hz + g.f0_hz + g.bandwidth_hz)                                           # the band centre convention of the engine
    assert p.window["f_c_hz"] == pytest.approx(f_c, rel=1e-15)
    ref = np.exp(1j * (K.first_ramp_phase(st, t) - 2.0 * np.pi * f_c * t))                    # exp(j (phi - 2 pi f_c t)), phi integrated from the definition
    assert np.max(np.abs(i.y - ref)) < 1e-9                                                   # DERIVED: |phi| reaches 2.7e4 rad: float64 rounding of phi - 2 pi f_c t is ~ 1e4 eps = 2e-12
    assert np.max(np.abs(np.abs(i.y) - 1.0)) < 1e-12                                           # a constant-modulus envelope
    assert np.array_equal(i.values(), i.y.real) and np.array_equal(q.values(), i.y.imag)


def test_signal_derived_window_and_notes():
    p = K.pd("b1.signal", K.lab())
    assert p.derived["representation"].value == "envelope" and p.derived["reference_carrier"].unit == "Hz"
    assert p.derived["reference_carrier"].value == pytest.approx(2.4e9, rel=1e-15)
    assert any("Equivalent baseband" in n for n in p.notes) and "difference-channel" in p.formulation.lower() and p.window["scale"] == "lab_class_example"
    vb = [a for a in p.annotations if a.kind == "vline"]
    assert vb == []                                                                            # a 2 us window holds no repetition boundary (T_rep = 20 ms)


def test_rf_signal_of_the_scaled_scene_is_the_closed_form_over_two_repetitions():
    st = K.scaled_rf()
    g = st.generator
    p = K.pd("b1.signal", st, FULL)
    s = p.series_named("generator signal RF")
    assert p.window["representation"] == "rf" and p.window["n_samples"] == 490 and p.window["fs_hz"] == pytest.approx(20000.0, rel=1e-12) and s.y.dtype.kind == "f"
    t = np.arange(490) / 20000.0
    T = g.chirp_s + g.idle_s                                                                    # 12.25 ms: ramp of 10 ms and idle time of 2.25 ms
    ref = np.cos(K.saw_phase(st, t))                                                          # continuous (vco) phase over the junction, from the definition
    ok = K.boundary_free(st, t, 1.0e-9)
    assert np.max(np.abs(s.y[ok] - ref[ok])) < 1e-9                                           # DERIVED: |phi| <= 2 pi (5 kHz)(24.5 ms) = 770 rad: rounding ~ 1e-13
    bounds = [a.x for a in p.annotations if a.kind == "vline"]
    assert bounds == [pytest.approx(T, rel=1e-12)]                                            # the repetition boundary inside the window is marked
    assert p.derived["window_cycles_at_f_max"].value == pytest.approx(5000.0 * 490 / 20000.0, rel=1e-12)


def test_real_rf_signal_is_the_real_part_of_the_envelope_times_the_carrier():
    rf = K.scaled_rf()
    env = L.set_fields(rf, {"generator.spectrum_representation": "envelope"})
    p_rf, p_env = K.pd("b1.signal", rf, FULL), K.pd("b1.signal", env, FULL)
    f_c = p_env.window["f_c_hz"]
    assert p_env.window["n_samples"] == p_rf.window["n_samples"] and p_env.window["fs_hz"] == p_rf.window["fs_hz"]
    t = p_rf.series[0].x
    z = p_env.series[0].y
    assert np.max(np.abs(p_rf.series[0].y - np.real(z * np.exp(2j * np.pi * f_c * t)))) < 1e-9   # s = Re{envelope exp(j 2 pi f_c t)}; DERIVED: 2 pi f_c t <= 460 rad: rounding ~ 1e-13


def test_modulus_phase_form():
    st = K.lab()
    p = K.pd("b1.signal", st, {"form": "modulus_phase"})
    m, ph = p.series_named("generator signal modulus"), p.series_named("generator signal phase (wrapped)")
    assert len(p.panels) == 2 and m.panel == 0 and ph.panel == 1 and ph.y_unit == "rad" and m.transform == "abs" and ph.transform == "phase_rad"
    assert np.max(np.abs(m.values() - 1.0)) < 1e-12 and np.all(np.abs(ph.values()) <= np.pi)
    z = K.pd("b1.signal", st).series[0].y
    assert np.array_equal(ph.values(), np.angle(z))


def test_scale_by_a_in_is_the_amplitude_of_the_amplifier_input():
    st = K.lab()
    a = float(st.tx.a_in_v)
    unit = K.pd("b1.signal", st).series[0]
    p = K.pd("b1.signal", st, {"scale_by_a_in": True})
    s = p.series[0]
    assert p.window["amplitude_v"] == a and "amplifier input" in s.name
    assert np.max(np.abs(s.y - a * unit.y)) < 1e-12                                            # DERIVED: linear in A; two roundings of a product
    from fmcwsim import transmitter as et
    ref = et.Transmitter(K.d_wave(st), et.TxConfig(0.0, 0.0, 50.0), A_in=a).complex_envelope(unit.x, p.window["f_c_hz"], fs=2.0e9, strict=True, **K.phase_kwargs(st))
    assert np.array_equal(s.y, ref)
    assert K.pd("b1.signal", st).window["amplitude_v"] == 1.0


def test_phase_reset_model_is_a_phase_jump_at_the_repetition_boundary():
    base = K.scaled_view()
    vco = L.set_field(base, "generator.phase_model", "vco")
    rst = L.set_field(base, "generator.phase_model", "reset")
    pv, pr = K.pd("b1.signal", vco, FULL), K.pd("b1.signal", rst, FULL)
    zv, zr = pv.series[0].y, pr.series[0].y
    t = pv.series[0].x
    g = base.generator
    T = g.chirp_s + g.idle_s
    first, second = t < T - 1e-9, t > T + 1e-9
    assert np.max(np.abs(zv[first] - zr[first])) < 1e-12                                        # identical before the boundary
    cycles = g.f0_hz * T + 0.5 * g.bandwidth_hz * g.chirp_s                                     # phase gained over one repetition in cycles: f0 T_rep + B Tc / 2 = 12.25 + 20 = 32.25
    d = np.angle(zr[second] / zv[second])
    ref = np.angle(np.exp(-2j * np.pi * cycles))                                                 # the reset model forgets it: a constant rotation of -2 pi x 32.25 = -90 degrees
    assert np.max(np.abs(np.angle(np.exp(1j * (d - ref))))) < 1e-9
    assert abs(abs(ref) - math.pi / 2) < 1e-9 and abs(cycles - 32.25) < 1e-9
    # and each signal is its own closed form (continuous phase / restarted phase)
    c = np.exp(1j * (K.saw_phase(vco, t) - 2.0 * np.pi * pv.window["f_c_hz"] * t))
    r = np.exp(1j * (K.saw_phase(rst, t) - 2.0 * np.pi * pr.window["f_c_hz"] * t))
    ok = K.boundary_free(vco, t, 1e-9)
    assert np.max(np.abs(zv[ok] - c[ok])) < 1e-9 and np.max(np.abs(zr[ok] - r[ok])) < 1e-9


def test_rf_view_at_the_lab_class_rate_is_refused_with_the_engine_parameter():
    st = L.set_field(K.lab(), "generator.spectrum_representation", "rf")
    for pid in ("b1.signal", "b1.spectrum"):
        p = K.pd(pid, st)
        assert p.status == "REFUSED" and p.series == () and not p.is_current
        assert any(r.parameter == "fs_hz" and r.status == "REFUSED" for r in p.reasons), p.reasons
    assert K.pd("b1.inst_frequency", st).status == "EVALUATED"                                  # the frequency law does not depend on the view
    with pytest.raises(L.LabRefusal):
        K.A.figure_spec(K.pd("b1.signal", st))


# ============================================================================== plot 3: the spectrum
SPEC_CASES = [("lab_envelope", K.lab()), ("scaled_view_envelope", K.scaled_view()), ("scaled_rf", K.scaled_rf()), ("lab_triangle", K.preset(LAB["triangle"])),
              ("scaled_sfcw", L.set_fields(K.preset(SCL["sfcw"]), {"generator.spectrum_fs_hz": 20000.0, "generator.spectrum_n_samples": 1024}))]


@pytest.mark.parametrize("name,state", SPEC_CASES, ids=[c[0] for c in SPEC_CASES])
def test_spectrum_is_the_engine_spectrum_bit_for_bit(name, state):
    p = K.pd("b1.spectrum", state)
    g = state.generator
    w = K.d_wave(state)
    rep = g.spectrum_representation
    fc = None if rep == "rf" else (g.spectrum_f_c_hz if g.spectrum_f_c_hz is not None else ws.baseband_carrier(w))
    kw = dict(representation=rep, n_samples=g.spectrum_n_samples, t0_s=0.0, amplitude_v=1.0, phi0_rad=g.phi0_rad, window=g.spectrum_window, strict=True)
    if not (g.kind == "cw" and g.phase_model == "vco"):
        kw["model"] = g.phase_model
    ref = ws.signal_spectrum(w, g.spectrum_fs_hz, f_c_hz=fc, **kw)
    s = p.series_named("amplitude spectrum")
    assert np.array_equal(s.x, ref.freq_hz) and np.array_equal(s.y, ref.amplitude_spectrum_v) and s.transform == "db20" and s.display_unit() == "dB"
    q = K.pd("b1.spectrum", state, {"quantity": "psd"}).series_named("power spectral density")
    assert np.array_equal(q.y, ref.psd_v2_per_hz) and q.transform == "db10" and q.y_unit == "V^2/Hz"
    assert p.derived["resolution_cell"].value == ref.bin_spacing_hz == pytest.approx(g.spectrum_fs_hz / g.spectrum_n_samples, rel=1e-14)
    assert p.derived["total_power"].value == ref.total_power_v2 and p.derived["grid_spacing"].value == ref.grid_spacing_hz and p.derived["mainlobe_3db"].value == ref.mainlobe_3db_hz


def test_spectrum_of_the_scaled_envelope_is_the_numpy_fft_of_the_closed_form():
    st = K.scaled_view()
    g = st.generator
    p = K.pd("b1.spectrum", st)
    n, fs = g.spectrum_n_samples, g.spectrum_fs_hz
    t = np.arange(n) / fs
    f_c = 0.5 * (g.f0_hz + g.f0_hz + g.bandwidth_hz)
    x = np.exp(1j * (K.saw_phase(st, t) - 2.0 * np.pi * f_c * t))
    w = sps.get_window("hann", n)                                                              # the periodic Hann window of the engine (checked: the symmetric one differs by 3e-3)
    ref = np.abs(np.fft.fftshift(np.fft.fft(x * w))) / np.sum(w)
    s = p.series_named("amplitude spectrum")
    assert np.max(np.abs(s.y - ref)) < 1e-9                                                   # DERIVED: the samples at the idle / ramp junction instants may differ by one rounding of the left-closed rule (<= 1e-12 each); an N = 196 FFT adds eps log2 N
    assert np.max(np.abs(s.x - np.fft.fftshift(np.fft.fftfreq(n, 1.0 / fs)))) <= 4.0 * EPS * fs   # DERIVED: the axis is k fs / n: a few ulp of fs
    assert p.derived["total_power"].value == pytest.approx(1.0, rel=1e-12)                       # |envelope| = 1: the window-weighted power is exactly 1


def test_cw_tone_on_a_bin_reads_its_amplitude_and_zero_db():
    fs, n, k = 2.0e6, 4096, 100
    f0 = k * fs / n
    st = sets(K.preset(LAB["cw"]), {"generator.f0_hz": f0, "generator.spectrum_representation": "rf", "generator.spectrum_fs_hz": fs, "generator.spectrum_n_samples": n,
                                   "generator.spectrum_window": "rectangular", "generator.phi0_rad": 0.4})
    p = K.pd("b1.spectrum", st)
    s = p.series_named("amplitude spectrum")
    j = int(np.argmax(s.y))
    assert s.x[j] == pytest.approx(f0, rel=1e-12) and s.y[j] == pytest.approx(1.0, abs=1e-9) and abs(s.values()[j]) < 1e-7        # a bin-centred tone of peak amplitude 1 V reads 1 V = 0 dB
    others = np.delete(s.y, [j])
    assert np.max(others) < 1e-9                                                               # DERIVED: a tone on a bin has no leakage with the rectangular window; rounding ~ 1e-12
    line = p.series_named("Fourier-series lines")
    assert line.style == "stem" and line.kind == "model_prediction" and line.x[0] == f0 and line.y[0] == 1.0
    assert p.derived["total_power"].value == pytest.approx(0.5, rel=1e-9)                       # A^2 / 2 of a unit-amplitude cosine


def test_db_transforms_are_20_and_10_log10():
    st = K.scaled_view()
    a = K.pd("b1.spectrum", st).series_named("amplitude spectrum")
    ps = K.pd("b1.spectrum", st, {"quantity": "psd"}).series_named("power spectral density")
    with np.errstate(divide="ignore"):
        assert np.array_equal(a.values(), 20.0 * np.log10(a.y)) and np.array_equal(ps.values(), 10.0 * np.log10(ps.y))
    assert ps.y_unit == "V^2/Hz" and a.y_unit == "V"


def test_lines_of_a_whole_repetition_satisfy_parseval_and_are_the_engine_lines():
    st = K.scaled_view()
    g = st.generator
    p = K.pd("b1.spectrum", st)
    ln = p.series_named("Fourier-series lines")
    w = K.d_wave(st)
    ref = ws.line_spectrum(w, g.spectrum_fs_hz, representation="envelope", f_c_hz=ws.baseband_carrier(w), amplitude_v=1.0, phi0_rad=g.phi0_rad, strict=True, model=g.phase_model)
    assert np.array_equal(ln.x, ref.freq_hz) and np.array_equal(ln.y, ref.amplitude_v)
    assert float(np.sum(ln.y ** 2)) == pytest.approx(1.0, rel=1e-9)                              # Parseval: the mean power of a unit-modulus envelope is 1 (DERIVED: DFT of one repetition)
    spacing = np.diff(ln.x)
    assert np.allclose(spacing, 1.0 / (g.chirp_s + g.idle_s), rtol=1e-9)                         # the lines are spaced by 1 / T_rep (T_rep = Tc + T_idle = 12.25 ms)
    assert p.derived["band_power_fraction"].status == "DERIVED_CONDITIONAL" and p.derived["view_cover"].value == pytest.approx(2.0, rel=1e-12)


def test_lab_class_line_spectrum_is_not_evaluated_with_the_engine_reason():
    p = K.pd("b1.spectrum", K.lab())
    assert p.derived["line_spectrum"].status == "NOT_EVALUATED" and "modelling bound" in p.derived["line_spectrum"].note
    assert "Fourier-series lines" not in p.names()
    assert p.derived["band_power_fraction"].status == "NOT_EVALUATED" and p.derived["band_power_fraction"].value is None and "SNAPSHOT" in p.derived["band_power_fraction"].note


def test_snapshot_spectrum_is_a_single_line_at_the_instantaneous_frequency():
    p = K.pd("b1.spectrum", K.lab())
    s = p.series_named("amplitude spectrum")
    g = K.lab().generator
    f_c = 0.5 * (2 * g.f0_hz + g.bandwidth_hz)
    j = int(np.argmax(s.y))
    # S T_obs^2 = 25.25e9 x (2.048e-6)^2 = 1e-4 << 1: the frequency moves by 52 kHz in a window of resolution 488 kHz, so ONE line stands at f(0) - f_c
    assert abs(s.x[j] - (g.f0_hz - f_c)) <= 1.0 * p.derived["resolution_cell"].value
    assert g.bandwidth_hz / g.chirp_s * (g.spectrum_n_samples / g.spectrum_fs_hz) ** 2 < 1e-3 * 1e3   # S T_obs^2 = 1.06e-4 (the text's snapshot criterion: << 1)
    vl = {a.name: a.x for a in p.annotations if a.kind == "vline"}
    assert vl["f_min (nominal band edge)"] == pytest.approx(g.f0_hz - f_c, rel=1e-12) and vl["f_max (nominal band edge)"] == pytest.approx(g.f0_hz + g.bandwidth_hz - f_c, rel=1e-12)


def test_band_density_model_is_the_stationary_phase_plateau_and_only_when_applicable():
    st = L.set_field(K.lab(), "generator.spectrum_window", "rectangular")                 # the plateau model is the RECTANGULAR-window level (see the window tests below)
    p = K.pd("b1.spectrum", st, {"quantity": "psd"})
    m = p.series_named("band density MODEL")
    assert m.kind == "model_prediction" and m.style == "line" and p.derived["band_density_model"].status == "MODEL"
    assert m.y[0] == pytest.approx(1.0 / st.generator.bandwidth_hz, rel=1e-12) and p.derived["band_density_model"].unit == "V^2/Hz"      # envelope density A^2 / B x duty (1 for no idle)
    assert p.derived["time_bandwidth_product"].value == pytest.approx(st.generator.bandwidth_hz * st.generator.chirp_s, rel=1e-12)
    sc = K.pd("b1.spectrum", K.scaled_view(), {"quantity": "psd"})                                # B Tc = 49 < 100: NOT_EVALUATED, no series
    assert "band density MODEL" not in sc.names() and sc.derived["band_density_model"].status == "NOT_EVALUATED" and "NOT_EVALUATED" in sc.derived["band_density_model"].note
    cw = K.pd("b1.spectrum", K.preset(LAB["cw"]), {"quantity": "psd"})
    assert "band_density_model" not in cw.derived                                                 # no continuous sweep: no band model at all


def _long_sweep_state(window):
    """Scaled generator with B T_c = 1000 (T_c = 0.25 s, B = 4 kHz), no idle time, two whole repetitions in the view (f_s = 8 kHz, 4000 samples), envelope about the band centre."""
    st = L.set_fields(K.scaled(), {"generator.chirp_s": 0.25, "generator.idle_s": 0.0})
    st = L.set_fields(st, K.A.suggest_view(st))
    return L.set_field(st, "generator.spectrum_window", window)


def _plateau_slices(window, centres=(0.1, 0.3, 0.5, 0.7, 0.9)):
    """Mean of the plotted PSD in 10 percent slices of the band, in units of the rectangular-window model level 1/B (envelope density A^2/B x duty, duty = 1)."""
    st = _long_sweep_state(window)
    p = K.pd("b1.spectrum", st, {"quantity": "psd"})
    s = p.series_named("power spectral density")
    B = st.generator.bandwidth_hz
    u = (s.x + 0.5 * B) / B                                                        # the envelope axis is f - f_c with f_c = f_0 + B/2 (the band centre): u = 0 at f_0, 1 at f_0 + B
    return p, [float(np.mean(s.y[(u >= c - 0.05) & (u < c + 0.05)]) * B) for c in centres]


def _hann_level(u):
    """Plateau of a Hann window over TWO repetitions in units of 1/B, DERIVED by stationary phase: the frequency at band fraction u is visited at the window fractions u/2 and (1+u)/2, each
    visit carries the energy density w^2/S, and the PSD estimator divides by T_obs <w^2> (<w^2> = 3/8 for the periodic Hann window w = sin^2(pi tau)): level = (4/3)[w^2(u/2) + w^2((1+u)/2)]."""
    w2 = lambda tau: np.sin(np.pi * tau) ** 4
    return (4.0 / 3.0) * (w2(u / 2.0) + w2((1.0 + u) / 2.0))


def test_the_rectangular_window_gives_the_flat_plateau_at_the_model_level():
    p, lv = _plateau_slices("rectangular")
    assert p.derived["band_density_model"].status == "MODEL" and "band density MODEL" in p.names()
    assert max(abs(x - 1.0) for x in lv) < 0.03                                    # EMPIRICAL: measured 1.014 ... 1.000 (the Fresnel ripple of the edge slices; peak-to-peak asymptote 3.5/sqrt(B T_c) = 0.11)


def test_a_time_window_tapers_the_plateau_of_a_sweep_and_the_model_is_not_drawn():
    """The finding (pedagogy review): with the default Hann window the plateau is neither flat nor at the model level; a time window weights each frequency by its value at the time the sweep
    visits it (time-frequency mapping, not leakage)."""
    p, lv = _plateau_slices("hann")
    ref = []
    for c in (0.1, 0.3, 0.5, 0.7, 0.9):
        u = np.linspace(c - 0.05, c + 0.05, 2001)
        ref.append(float(np.mean(_hann_level(u))))
    assert max(abs(a - b) for a, b in zip(lv, ref)) < 0.03                         # EMPIRICAL: measured max deviation 0.018 (Fresnel ripple of the slice means) against the DERIVED formula
    assert lv[2] < 0.75 < 1.2 < lv[0] and lv[4] > 1.2                              # a dip at the band centre (about 2/3), a rise at the edges (about 1.28): not the rectangular level
    d = p.derived["band_density_model"]
    assert d.status == "DERIVED_CONDITIONAL" and "RECTANGULAR" in d.note and "hann" in d.note
    assert "band density MODEL" not in p.names() and any("not drawn" in w and "hann" in w for w in p.warnings)
    for win in ("hamming", "blackman"):
        pw, lw = _plateau_slices(win)
        assert lw[2] < 0.8 and lw[0] > 1.15 and pw.derived["band_density_model"].status == "DERIVED_CONDITIONAL" and "band density MODEL" not in pw.names()      # EMPIRICAL: measured 0.74 / 1.22 and 0.39 / 1.52


def test_the_psd_series_is_the_independent_periodogram_of_the_closed_form_sweep():
    """The plotted PSD equals numpy's FFT periodogram of exp(j(phi - 2 pi f_c t)) with the scipy periodic window, so the plateau shape above is the signal's, not the code's."""
    for win in ("rectangular", "hann"):
        st = _long_sweep_state(win)
        g = st.generator
        n, fs = g.spectrum_n_samples, g.spectrum_fs_hz
        t = np.arange(n) / fs
        S, Tc = g.bandwidth_hz / g.chirp_s, g.chirp_s
        k = np.floor(t / Tc)
        tau = t - k * Tc
        phi = 2.0 * np.pi * (g.f0_hz * tau + 0.5 * S * tau ** 2) + k * 2.0 * np.pi * (g.f0_hz * Tc + 0.5 * g.bandwidth_hz * Tc) + g.phi0_rad
        x = np.exp(1j * (phi - 2.0 * np.pi * (g.f0_hz + 0.5 * g.bandwidth_hz) * t))
        w = sps.get_window(win, n)
        ref = np.abs(np.fft.fftshift(np.fft.fft(x * w))) ** 2 / (fs * np.sum(w ** 2))
        y = K.pd("b1.spectrum", st, {"quantity": "psd"}).series_named("power spectral density").y
        assert np.max(np.abs(y - ref)) < 1e-9 * np.max(ref)                       # DERIVED: the same FFT; the phase at t ~ 1 s reaches 1.5e4 rad: rounding ~ 1e-12 relative


def test_the_line_spectrum_is_the_sampled_repetition_with_an_aliasing_estimate():
    """Review sci-A1a-F4: the lines are those of the SAMPLED repetition (not exact for a chirp); the engine's self-convergence estimate is shown as a derived value, not a bound."""
    st = K.scaled_view()
    p = K.pd("b1.spectrum", st)
    ln = p.series_named("Fourier-series lines")
    assert "SAMPLED repetition" in ln.note and "EXACT" not in ln.note
    g = st.generator
    ref = ws.line_spectrum(K.d_wave(st), g.spectrum_fs_hz, representation="envelope", f_c_hz=ws.baseband_carrier(K.d_wave(st)), amplitude_v=1.0, phi0_rad=g.phi0_rad, strict=True, model=g.phase_model)
    d = p.derived["line_aliasing_estimate"]
    assert ref.aliasing_estimate_v is not None and d.value == ref.aliasing_estimate_v and d.unit == "V" and d.status == "DERIVED_CONDITIONAL" and d.kind == "estimate"
    assert 0.0 < d.value < 0.1 * float(np.max(ln.y))                              # EMPIRICAL: an estimate of the sampled-repetition error (measured 5.8e-3 of a strongest line 0.25)
    cw = K.pd("b1.spectrum", K.preset(LAB["cw"]))
    assert "line_aliasing_estimate" not in cw.derived or cw.derived["line_aliasing_estimate"].value is None     # the CW line is exact: no estimate


def test_spectrum_f_c_set_under_baseband_or_rf_is_reported_as_ignored():
    """Review sci-A1a-F2: generator.spectrum_f_c_hz is read only by the 'envelope' representation; elsewhere it must say so."""
    base = K.scaled_view()
    for rep, fc_used in (("baseband", 3000.0), ("rf", None)):
        st = L.set_fields(base, {"generator.spectrum_representation": rep, "generator.spectrum_f_c_hz": 2200.0})
        st = L.set_fields(st, K.A.suggest_view(st))
        for pid in ("b1.signal", "b1.spectrum", "b2.signals", "b2.spectra"):
            p = K.pd(pid, st)
            assert p.status == "EVALUATED", (rep, pid)
            assert any("spectrum_f_c_hz" in w and "IGNORED" in w and repr(rep) in w for w in p.warnings), (rep, pid, p.warnings)
        fc_shown = K.pd("b1.spectrum", st).window["f_c_hz"]
        assert fc_shown is None if fc_used is None else fc_shown == pytest.approx(fc_used, rel=1e-12)       # baseband: the band centre f_0 + B/2 = 3 kHz, never the 2200 Hz that was set
    env = L.set_fields(base, {"generator.spectrum_f_c_hz": 2200.0})
    assert not any("IGNORED" in w for pid in ("b1.signal", "b1.spectrum", "b2.signals", "b2.spectra") for w in K.pd(pid, env).warnings)       # the envelope representation reads it
    assert K.pd("b1.spectrum", env).window["f_c_hz"] == 2200.0
    assert not any("IGNORED" in w for w in K.pd("b1.spectrum", base).warnings)                                                                   # nothing set: nothing to ignore


def test_default_signal_draws_the_first_20_cycles():
    """Review ped-F5: the default signal plot shows single cycles (I solid, Q dashed), not a filled band. The oracle counts the phase advance of the drawn envelope."""
    st = K.lab()
    full = K.pd("b1.signal", st, FULL)
    p = K.pd("b1.signal", st)
    i, q = p.series_named("generator signal real part I"), p.series_named("generator signal imaginary part Q")
    n = i.x.size
    assert 8 <= n < full.series[0].x.size and p.window["drawn_cycles"] == 20.0 and p.window["n_samples_drawn"] == n and p.window["n_samples"] == 4096
    g = st.generator
    f_c = p.window["f_c_hz"]
    f_start = abs(g.f0_hz - f_c)                                                   # envelope frequency at t = 0 (the chirp moves it by S T^2 = 1e-4 of a cycle only)
    assert n == math.ceil(20.0 * g.spectrum_fs_hz / f_start) + 1
    z = i.y
    cycles = abs(float(np.unwrap(np.angle(z))[-1] - np.unwrap(np.angle(z))[0])) / (2.0 * np.pi)
    assert 20.0 - 1e-3 <= cycles < 20.0 + f_start / g.spectrum_fs_hz + 1e-3        # DERIVED: n - 1 >= 20 f_s / f intervals, one more would exceed 20 cycles by at most one sample step; the chirp moves the count by S T^2 / 2 = 8e-5 cycle
    assert np.array_equal(i.x, full.series[0].x[:n]) and np.array_equal(i.y, full.series[0].y[:n])        # the same data, a prefix
    assert any("first 20 cycles" in nt for nt in p.notes)
    fs_ = K.A.figure_spec(p)
    ls = {l.label: l for pn in fs_.panels for l in pn.lines}
    assert ls[i.name].linestyle == "" and ls[q.name].linestyle == "--"            # I solid (the default), Q dashed
    with pytest.raises(L.LabRefusal):
        K.A.plot_data("b1.signal", st, None, {"n_cycles": 0.5})                    # below one cycle: refused by name, never clamped
    cw = K.pd("b1.signal", L.set_field(K.scaled(), "generator.kind", "cw"))
    assert cw.window["drawn_cycles"] is None and cw.window["n_samples_drawn"] == cw.window["n_samples"]     # a constant envelope has no cycles to count: the whole window


def test_snapshot_marks_say_the_window_is_not_the_band():
    st = K.lab()
    p = K.pd("b1.spectrum", st)
    marks = [a for a in p.annotations if a.kind == "vline"]
    assert marks and all("SNAPSHOT" in a.text for a in marks)
    sw = K.pd("b1.spectrum", K.scaled_view())
    assert [a for a in sw.annotations if a.kind == "vline"] and not any("SNAPSHOT" in a.text for a in sw.annotations)


def test_rf_equivalent_axis_is_the_engine_axis():
    st = K.scaled_view()
    p = K.pd("b1.spectrum", st, {"axis": "rf_equivalent"})
    g = st.generator
    w = K.d_wave(st)
    ref = ws.signal_spectrum(w, g.spectrum_fs_hz, representation="envelope", n_samples=g.spectrum_n_samples, t0_s=0.0, amplitude_v=1.0, model=g.phase_model, phi0_rad=g.phi0_rad,
                             f_c_hz=ws.baseband_carrier(w), window=g.spectrum_window, strict=True, axis="rf_equivalent")
    assert np.array_equal(p.series_named("amplitude spectrum").x, ref.freq_hz) and "RF-equivalent" in p.x_label
    vl = {a.name: a.x for a in p.annotations if a.kind == "vline"}
    assert vl["f_min (nominal band edge)"] == pytest.approx(g.f0_hz, rel=1e-12) and vl["f_max (nominal band edge)"] == pytest.approx(g.f0_hz + g.bandwidth_hz, rel=1e-12)
    bad = K.A.plot_data("b1.spectrum", K.scaled_rf(), None, {"axis": "rf_equivalent"})
    assert bad.status == "REFUSED" and bad.reasons[0].parameter == "options.axis"


def test_resolution_is_one_over_the_window_length_not_the_zero_padding():
    for st in (K.lab(), K.scaled_view()):
        p = K.pd("b1.spectrum", st)
        g = st.generator
        assert p.derived["resolution_cell"].value == pytest.approx(1.0 / p.derived["view_window"].value, rel=1e-14)
        assert p.derived["grid_spacing"].value == p.derived["resolution_cell"].value                 # no padding in the generator view: the two agree; padding would change only the grid
        assert p.window["n_fft"] == g.spectrum_n_samples and "1 / T_obs" in p.derived["resolution_cell"].note


def test_view_helper_suggest_view_gives_whole_repetitions_and_an_exact_line_spectrum():
    sc = K.scaled()
    fit = K.A.suggest_view(sc)
    assert set(fit) == {"generator.spectrum_fs_hz", "generator.spectrum_n_samples"}
    g = sc.generator
    T = g.chirp_s + g.idle_s
    assert fit["generator.spectrum_n_samples"] == 2 * round(fit["generator.spectrum_fs_hz"] * T) and abs(fit["generator.spectrum_fs_hz"] * T - round(fit["generator.spectrum_fs_hz"] * T)) < 1e-9
    f_dev = 0.5 * (g.bandwidth_hz)                                                                # envelope about the band centre: the largest offset is B / 2
    assert fit["generator.spectrum_fs_hz"] > 2.0 * f_dev                                          # the engine's sampling guard
    st = L.set_fields(sc, fit)
    b1 = K.run_upto(st, "B1")["B1"]
    assert b1.arrays.keys() >= {"line_freq_hz", "line_amplitude_v"} and b1.derived["spectrum_aliasing_guard"].value == "SATISFIED"
    lab = K.A.suggest_view(K.lab())                                                               # 2 whole repetitions would need 4e7 samples: a snapshot window
    assert lab == {"generator.spectrum_fs_hz": 2.0e9, "generator.spectrum_n_samples": 4096}
    cw = K.A.suggest_view(K.preset(LAB["cw"]))                                                    # CW envelope about its own frequency: nothing to fit, the user's values stay
    assert cw == {"generator.spectrum_fs_hz": K.preset(LAB["cw"]).generator.spectrum_fs_hz, "generator.spectrum_n_samples": K.preset(LAB["cw"]).generator.spectrum_n_samples}
    rf = K.A.suggest_view(L.set_field(sc, "generator.spectrum_representation", "rf"))
    assert rf["generator.spectrum_fs_hz"] == pytest.approx(20000.0, rel=1e-12) and rf["generator.spectrum_n_samples"] == 490     # the A1a_text experiment 'window against sweep'


# ============================================================================== the four waveform families side by side (each plot, each family)
@pytest.mark.parametrize("name,state", CASES, ids=IDS)
def test_every_family_every_plot_is_evaluated_and_drawable(name, state):
    for pid in K.A.PLOT_IDS["scope1_generation"]:
        p = K.pd(pid, state)
        assert p.status == "EVALUATED", (pid, p.reasons)
        spec = K.A.figure_spec(p)
        assert len(spec.panels) == len(p.panels) and spec.block == "B1" and spec.plot_id == pid
        assert p.window["scale"] == state.scale


def sets(state, items):
    return L.set_fields(state, dict(items))
