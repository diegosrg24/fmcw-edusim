"""A1a_compute -- scope 2 (transmission: amplifier and antenna): the three plots and the derived quantities against INDEPENDENT oracles: the power budget in closed form
(P = A^2 / (2 R), gains counted once), the signals of tx_chain written from the raw fields, the spectra of wave_spectrum called directly, the idealised aperture patterns in closed
form (sinc^2, [2 J1(v) / v]^2 through scipy.special) and their half-power widths / side lobes / directivity. Tolerances are DERIVED (stated) or EMPIRICAL (measured value stated).
SYNTHETIC."""
import math

import numpy as np
import pytest
from scipy import optimize, special

import test_lab_compute_a_common as K
from fmcwsim import lab_core as L
from fmcwsim import wave_spectrum as ws

EPS = float(np.finfo(float).eps)
LAB_C = K.C0


def sets(state, items):
    return L.set_fields(state, dict(items))


def lam_of(state):
    """The wavelength of the pattern: c / f_min (the lowest frequency of the sweep), from the raw state."""
    return state.propagation.c_mps / state.generator.f0_hz


RECT = sets(K.lab(), {"tx.pattern": "rectangular_aperture", "tx.pattern_width_m": 0.44, "tx.pattern_height_m": 0.22})
CIRC = sets(K.lab(), {"tx.pattern": "circular_aperture", "tx.pattern_diameter_m": 0.44, "targets[t1].azimuth_deg": 10.0})


# ============================================================================== derived: the power budget in closed form
def test_power_budget_of_the_default_chain_is_the_closed_form_and_each_gain_counts_once():
    st = K.lab()
    t = st.tx
    d = K.A.derived_quantities("scope2_tx", st)
    g = 10.0 ** (t.gain_db / 20.0)                                                                # amplitude gain of the amplifier
    p_in = t.a_in_v ** 2 / (2.0 * t.r_load_ohm)
    p_t = (g * t.a_in_v) ** 2 / (2.0 * t.r_load_ohm)
    p_rad = t.antenna_efficiency * p_t
    eirp = t.antenna_efficiency * 10.0 ** (t.antenna_directivity_dbi / 10.0) * p_t
    exp = {"a_in": (t.a_in_v, "V"), "a_out": (g * t.a_in_v, "V"), "p_in": (p_in, "W"), "p_t": (p_t, "W"), "p_rad": (p_rad, "W"), "p_loss": ((1.0 - t.antenna_efficiency) * p_t, "W"),
           "eirp": (eirp, "W"), "gain_pa_db": (t.gain_db, "dB"), "u_max": (eirp / (4.0 * math.pi), "W/sr"), "amplitude_gain": (g, "1"), "efficiency": (t.antenna_efficiency, "1"),
           "gain_t_dbi": (t.antenna_directivity_dbi + 10.0 * math.log10(t.antenna_efficiency), "dBi"), "p_t_dbm": (10.0 * math.log10(p_t / 1e-3), "dBm"),
           "eirp_dbm": (10.0 * math.log10(eirp / 1e-3), "dBm")}
    for k, (v, u) in exp.items():
        assert d[k].value == pytest.approx(v, rel=1e-12), k
        assert d[k].unit == u and d[k].status == "EVALUATED", k
    # the lab-class example of the notebook: P_in 0.9 mW, P_t 17.957 mW, P_rad 14.366 mW, EIRP 1.4366 W = 31.573 dBm
    assert d["p_in"].value == pytest.approx(0.9e-3, rel=1e-12) and d["p_t"].value == pytest.approx(17.957e-3, rel=1e-4) and d["eirp"].value == pytest.approx(1.4366, rel=1e-4)
    assert d["eirp_dbm"].value == pytest.approx(31.573, abs=1e-3)
    # each gain once: EIRP[dBm] = P_in[dBm] + G_PA + G_t
    p_in_dbm = 10.0 * math.log10(p_in / 1e-3)
    assert d["eirp_dbm"].value == pytest.approx(p_in_dbm + d["gain_pa_db"].value + d["gain_t_dbi"].value, abs=1e-12)
    # the radiated power does not depend on the directivity (a directive antenna only concentrates it)
    d2 = K.A.derived_quantities("scope2_tx", sets(st, {"tx.antenna_directivity_dbi": 30.0}))
    assert d2["p_rad"].value == d["p_rad"].value and d2["eirp"].value == pytest.approx(d["eirp"].value * 10.0, rel=1e-12)


def test_derived_agree_with_the_independent_transmit_chain():
    st = K.lab()
    b = K.tx_chain_oracle(st).budget()                                                            # tx_chain.TransmitChain written from the raw fields
    d = K.A.derived_quantities("scope2_tx", st)
    for k, v in (("a_out", b.A_out), ("p_t", b.P_t), ("p_rad", b.P_rad), ("eirp", b.eirp), ("gain_t_dbi", b.gain_t_dbi), ("p_in", b.P_in), ("p_loss", b.P_loss)):
        assert d[k].value == v, k                                                                 # the same engine, the same configuration: bit for bit


@pytest.mark.parametrize("edit,expect", [({"tx.gain_db": 19.0}, 10.0 ** (6.0 / 10.0)), ({"tx.antenna_efficiency": 0.4}, 0.5), ({"tx.a_in_v": 0.6}, 4.0)], ids=["gain+6dB", "eta/2", "A_in x2"])
def test_experiments_of_the_text_scale_the_eirp_as_stated(edit, expect):
    base = K.A.derived_quantities("scope2_tx", K.lab())["eirp"].value
    new = K.A.derived_quantities("scope2_tx", sets(K.lab(), edit))["eirp"].value
    assert new / base == pytest.approx(expect, rel=1e-12)


def test_no_declared_chain_only_a_in_acts():
    st = sets(K.lab(), {"tx.chain_declared": False})
    d = K.A.derived_quantities("scope2_tx", st)
    p = 0.3 ** 2 / (2.0 * 50.0)                                                                   # EIRP = P_in = P_t = A_in^2 / (2 R_load) with the engine default load of 50 ohm
    for k in ("p_in", "p_t", "p_rad", "eirp"):
        assert d[k].value == pytest.approx(p, rel=1e-12), k
    assert d["gain_t_dbi"].value == 0.0 and d["gain_pa_db"].value == 0.0 and d["eirp_dbm"].value == pytest.approx(10.0 * math.log10(p / 1e-3), abs=1e-12)
    s = K.pd("b2.signals", st)
    modul = [x for x in s.series if "I" == x.name[-1]]
    assert np.array_equal(modul[0].y, modul[1].y)                                                 # the two signals coincide (0 dB, 0 rad)
    a = K.pd("b2.pattern", st)
    assert np.all(a.arrays["azimuth_gain_dbi"] == 0.0)                                            # 0 dBi everywhere: no directivity declared


# ============================================================================== plot 1: signals before / after
def test_signals_are_the_independent_transmit_chain_bit_for_bit_and_in_closed_form():
    st = K.lab()
    p = K.pd("b2.signals", st)
    g, t = st.generator, st.tx
    n, fs = g.spectrum_n_samples, g.spectrum_fs_hz
    tt = np.arange(n) / fs
    f_c = 0.5 * (2.0 * g.f0_hz + g.bandwidth_hz)
    ch = K.tx_chain_oracle(st)
    kw = K.phase_kwargs(st)
    after = ch.complex_envelope(tt, f_c, fs=fs, strict=True, **kw)
    from fmcwsim import transmitter as et
    before = et.Transmitter(K.d_wave(st), et.TxConfig(0.0, 0.0, t.r_load_ohm), A_in=t.a_in_v).complex_envelope(tt, f_c, fs=fs, strict=True, **kw)
    sb, sa = p.series_named("before TX (amplifier input) I"), p.series_named("after TX (antenna terminals) I")
    assert np.array_equal(sb.y, before) and np.array_equal(sa.y, after) and np.array_equal(sb.x, tt)
    # closed form: before = A_in exp(j (phi - 2 pi f_c t)); after = g A_in exp(j (phi + theta - 2 pi f_c t))
    ref_b = t.a_in_v * np.exp(1j * (K.first_ramp_phase(st, tt) - 2.0 * np.pi * f_c * tt))
    gv = 10.0 ** (t.gain_db / 20.0)
    assert np.max(np.abs(sb.y - ref_b)) < 1e-9                                                     # DERIVED: |phi| up to 2.7e4 rad: rounding ~ 3e-12 x 0.3 V
    assert np.max(np.abs(sa.y - gv * ref_b * np.exp(1j * t.phase_rad))) < 1e-8                      # the same plus one more rounding of g and exp(j theta): 3e-9 relative at most
    ratio = sa.y / sb.y
    assert np.max(np.abs(ratio - gv * np.exp(1j * t.phase_rad))) < 1e-9 * gv                       # DERIVED: a division of two unit-scale complex numbers
    assert np.max(np.abs(np.abs(sa.y) - gv * t.a_in_v)) < 1e-9 and np.max(np.abs(np.abs(sb.y) - t.a_in_v)) < 1e-12


def test_signals_rf_view_is_a_cosine_before_and_after():
    st = K.scaled_rf()
    p = K.pd("b2.signals", st)
    t = st.tx
    tt = np.arange(490) / 20000.0
    ph = K.saw_phase(st, tt)
    b, a = p.series_named("before TX (amplifier input)"), p.series_named("after TX (antenna terminals)")
    gv = 10.0 ** (t.gain_db / 20.0)
    ok = K.boundary_free(st, tt, 1e-9)
    assert np.max(np.abs(b.y[ok] - t.a_in_v * np.cos(ph[ok]))) < 1e-9 * t.a_in_v + 1e-12            # DERIVED: |phi| <= 770 rad: rounding ~ 1e-13
    assert np.max(np.abs(a.y[ok] - gv * t.a_in_v * np.cos(ph[ok] + t.phase_rad))) < 1e-9 * gv * t.a_in_v + 1e-12
    assert len(p.panels) == 1 and b.y_unit == "V" and p.window["representation"] == "rf"
    # a constant insertion phase is a time advance of the carrier: s_after(t) = g s_before(t + theta / (2 pi f)) for a CW signal
    cw = sets(K.scaled_rf(), {"generator.kind": "cw", "generator.spectrum_n_samples": 400, "generator.spectrum_fs_hz": 20000.0})
    pc = K.pd("b2.signals", cw)
    adv = pc.derived["insertion_time_advance"]
    assert adv.unit == "s" and adv.value == pytest.approx(t.phase_rad / (2.0 * math.pi * 1000.0), rel=1e-12)
    ttc = np.arange(400) / 20000.0
    f = 1000.0
    assert np.max(np.abs(pc.series[1].y - gv * 0.01 * np.cos(2 * np.pi * f * (ttc + adv.value) + cw.generator.phi0_rad))) < 1e-9     # amplitude 0.01 V (scaled scene)


def test_signals_modulus_phase_form_shows_the_gain_and_the_phase():
    st = K.lab()
    p = K.pd("b2.signals", st, {"form": "modulus_phase"})
    t = st.tx
    mb, ma = p.series_named("before TX (amplifier input) modulus"), p.series_named("after TX (antenna terminals) modulus")
    pb, pa = p.series_named("before TX (amplifier input) phase (wrapped)"), p.series_named("after TX (antenna terminals) phase (wrapped)")
    assert len(p.panels) == 2 and ma.values()[0] / mb.values()[0] == pytest.approx(10.0 ** (t.gain_db / 20.0), rel=1e-9)
    d = np.angle(np.exp(1j * (pa.values() - pb.values())))
    assert np.max(np.abs(d - t.phase_rad)) < 1e-9                                                  # the transmitter adds the constant theta to the phase


def test_signals_do_not_change_the_frequency_law():
    st = K.lab()
    a = K.pd("b2.signals", st)
    b = K.pd("b2.signals", sets(st, {"tx.gain_db": 30.0, "tx.phase_rad": -1.0}))
    za, zb = a.series[2].y, b.series[2].y
    ratio_phase = np.angle(zb / za)
    # the phase difference is the constant change of theta: the instantaneous frequency (the rate of the phase) is untouched
    assert np.max(np.abs(np.angle(np.exp(1j * (ratio_phase - (-1.0 - 0.7)))))) < 1e-9
    assert np.max(np.abs(np.abs(zb) / np.abs(za) - 10.0 ** ((30.0 - 13.0) / 20.0))) < 1e-9


# ============================================================================== plot 2: spectra before / after
def test_spectra_before_and_after_are_the_engine_spectra_and_differ_by_the_gain():
    st = K.lab()
    p = K.pd("b2.spectra", st)
    g, t = st.generator, st.tx
    w = K.d_wave(st)
    f_c = ws.baseband_carrier(w)
    kw = dict(representation="envelope", n_samples=g.spectrum_n_samples, t0_s=0.0, f_c_hz=f_c, window=g.spectrum_window, strict=True, model=g.phase_model)
    a_out = t.a_in_v * 10.0 ** (t.gain_db / 20.0)
    after = ws.signal_spectrum(w, g.spectrum_fs_hz, amplitude_v=a_out, phi0_rad=g.phi0_rad + t.phase_rad, **kw)
    before = ws.signal_spectrum(w, g.spectrum_fs_hz, amplitude_v=t.a_in_v, phi0_rad=g.phi0_rad, **kw)
    sb, sa = p.series_named("before TX spectrum"), p.series_named("after TX spectrum")
    assert np.array_equal(sa.y, after.amplitude_spectrum_v) and np.array_equal(sb.y, before.amplitude_spectrum_v) and np.array_equal(sa.x, after.freq_hz)
    assert sa.transform == sb.transform == "db20" and sa.y_unit == "V"
    assert p.derived["gain_from_spectra_db"].value == pytest.approx(t.gain_db, abs=1e-6)               # EMPIRICAL: measured 1.3e-11 dB (median)
    assert p.derived["gain_from_spectra_spread_db"].value < 1e-6                                         # EMPIRICAL: measured 3.4e-8 dB (FFT rounding of levels down to -120 dB re the peak)
    assert p.derived["gain_pa_db_engine"].value == t.gain_db and p.derived["gain_from_spectra_db"].kind == "estimate"
    dv = sa.values() - sb.values()
    big = sb.y >= 1e-6 * sb.y.max()
    assert np.max(np.abs(dv[big] - t.gain_db)) < 1e-6                                                    # the curves are parallel: the vertical distance is G_PA at every well-resolved bin


def test_psd_before_after_differ_by_ten_log_g_squared_and_the_total_power_by_g_squared():
    st = K.scaled_view()
    p = K.pd("b2.spectra", st, {"quantity": "psd"})
    sb, sa = p.series_named("before TX spectrum"), p.series_named("after TX spectrum")
    assert sa.transform == "db10" and sa.y_unit == "V^2/Hz"
    big = sb.y >= 1e-9 * sb.y.max()
    d = 10.0 * np.log10(sa.y[big] / sb.y[big])
    assert np.max(np.abs(d - st.tx.gain_db)) < 1e-6                                                      # 10 log10 g^2 = G_PA (PSD scales with the power gain); EMPIRICAL margin 1e-6 dB
    tot_b = float(np.sum(sb.y))
    tot_a = float(np.sum(sa.y))
    assert tot_a / tot_b == pytest.approx(10.0 ** (st.tx.gain_db / 10.0), rel=1e-9)


def test_cw_tone_on_a_bin_reads_a_in_before_and_a_out_after():
    fs, n, k = 2.0e6, 4096, 100
    f0 = k * fs / n
    st = sets(K.preset("ref_cw_iq_single_lab_noif"), {"generator.f0_hz": f0, "generator.spectrum_representation": "rf", "generator.spectrum_fs_hz": fs, "generator.spectrum_n_samples": n,
                                                     "generator.spectrum_window": "rectangular", "tx.chain_declared": True, "tx.gain_db": 20.0, "tx.a_in_v": 0.25})      # the CW preset declares no chain: declare it
    p = K.pd("b2.spectra", st)
    sb, sa = p.series_named("before TX spectrum"), p.series_named("after TX spectrum")
    assert sb.y[np.argmax(sb.y)] == pytest.approx(0.25, abs=1e-9) and sa.y[np.argmax(sa.y)] == pytest.approx(2.5, abs=1e-8)       # a bin-centred tone of peak A reads A: 0.25 V and 10 x 0.25 V
    assert sb.x[np.argmax(sb.y)] == sa.x[np.argmax(sa.y)] and sb.x[np.argmax(sb.y)] == pytest.approx(f0, rel=1e-12)                    # no new frequency
    assert np.max(np.delete(sa.y, np.argmax(sa.y))) < 1e-8
    assert sa.values()[np.argmax(sa.y)] - sb.values()[np.argmax(sb.y)] == pytest.approx(20.0, abs=1e-7)


def test_spectra_share_the_scope_1_window_and_scale_the_scope_1_spectrum():
    st = K.scaled_view()
    s1 = K.pd("b1.spectrum", st).series_named("amplitude spectrum")
    s2 = K.pd("b2.spectra", st)
    after, before = s2.series_named("after TX spectrum"), s2.series_named("before TX spectrum")
    assert np.array_equal(s1.x, after.x) and np.array_equal(s1.x, before.x)
    big = s1.y > 1e-6 * s1.y.max()
    assert np.max(np.abs(before.y[big] / s1.y[big] - st.tx.a_in_v)) < 1e-9 * st.tx.a_in_v + 1e-12      # before = A_in x (unit-amplitude generator spectrum of scope 1)
    assert np.max(np.abs(after.y[big] / s1.y[big] - st.tx.a_in_v * 10.0 ** (st.tx.gain_db / 20.0))) < 1e-8
    assert s2.window["shared_with"].startswith("the generator view window")


def test_isolated_mode_studies_the_transmitter_with_the_canonical_generator():
    st = K.lab()
    ch = sets(st, {"generator.bandwidth_hz": 300.0e6})
    integ = K.pd("b2.signals", st).series[0].y
    integ2 = K.pd("b2.signals", ch).series[0].y
    assert not np.array_equal(integ, integ2)                                                          # integrated: the user's generator feeds the transmitter
    iso1 = K.A.plot_data("b2.signals", st.with_mode("isolated"))
    iso2 = K.A.plot_data("b2.signals", ch.with_mode("isolated"))
    assert np.array_equal(iso1.series[0].y, iso2.series[0].y) and iso1.mode == "isolated" and "ISOLATED" in iso1.standard_upstream
    assert np.array_equal(iso1.series[0].y, integ)                                                    # the canonical generator IS the default one here


# ============================================================================== plot 3: the pattern
def test_rectangular_pattern_cuts_are_the_sinc_squared_closed_form():
    p = K.pd("b2.pattern", RECT)
    lam = lam_of(RECT)
    a, b = RECT.tx.pattern_width_m, RECT.tx.pattern_height_m
    al = p.arrays["angle_rad"]
    assert al.shape == (361,) and al[0] == pytest.approx(-math.pi / 2, rel=1e-15) and al[-1] == pytest.approx(math.pi / 2, rel=1e-15) and p.units["angle_rad"] == "rad"
    f_az = np.sinc(a * np.sin(al) / lam) ** 2                                                           # F = [sinc(a u_y / lambda)]^2, u_y = sin(azimuth)
    f_el = np.sinc(b * np.sin(al) / lam) ** 2
    assert np.max(np.abs(p.arrays["azimuth_power"] - f_az)) < 1e-12 and np.max(np.abs(p.arrays["elevation_power"] - f_el)) < 1e-12       # DERIVED: the same formula in float64
    s = p.series_named("azimuth cut F")
    assert p.x_unit == "deg" and np.array_equal(s.x, np.degrees(al)) and s.transform == "db10" and s.display_unit() == "dB"
    assert s.kind == "model_prediction" and s.values()[180] == 0.0                                      # 0 dB at the boresight
    assert p.series_named("elevation cut F").panel == 1 and len(p.panels) == 2


def test_circular_pattern_cuts_are_the_airy_closed_form():
    p = K.pd("b2.pattern", CIRC)
    lam = lam_of(CIRC)
    d = CIRC.tx.pattern_diameter_m
    al = p.arrays["angle_rad"]
    v = np.pi * d * np.sin(al) / lam
    with np.errstate(invalid="ignore", divide="ignore"):
        ref = np.where(v == 0.0, 1.0, (2.0 * special.j1(v) / v) ** 2)                                  # [2 J1(v) / v]^2 with the limit 1 at v = 0
    assert np.max(np.abs(p.arrays["azimuth_power"] - ref)) < 1e-12 and np.max(np.abs(p.arrays["elevation_power"] - ref)) < 1e-12     # circular: both cuts equal


@pytest.mark.parametrize("state,plane", [(RECT, "az"), (RECT, "el"), (CIRC, "az")], ids=["rect-az", "rect-el", "circ"])
def test_half_power_width_matches_the_closed_form_and_the_plotted_cut(state, plane):
    p = K.pd("b2.pattern", state)
    lam = lam_of(state)
    t = state.tx
    if state.tx.pattern == "rectangular_aperture":
        size = t.pattern_width_m if plane == "az" else t.pattern_height_m
        ref = 2.0 * math.asin(0.442946 * lam / size)                                                    # the constant solves sinc^2(x) = 1/2 (6 digits)
        tol = 1e-5
    else:
        size = t.pattern_diameter_m
        ref = 2.0 * math.asin(0.514497 * lam / size)                                                    # 1.61634 / pi, [2 J1(v)/v]^2 = 1/2
        tol = 1e-5
    key = "hpbw_az" if plane == "az" else "hpbw_el"
    v = p.derived[key]
    assert v.unit == "rad" and v.status == "MODEL" and v.kind == "model_prediction"
    assert v.value == pytest.approx(ref, rel=tol)                                                       # DERIVED: the constant has 6 significant digits: relative error <= 2.5e-6
    # the plotted cut crosses 1/2 where the derived half width says (to the angular grid: 0.5 degree = 8.7e-3 rad)
    al = p.arrays["angle_rad"]
    f = p.arrays["azimuth_power" if plane == "az" else "elevation_power"]
    inside = al[f >= 0.5]
    inside = inside[np.abs(inside) < 0.5 * math.pi]
    width = float(inside.max() - inside.min())
    assert abs(width - v.value) <= math.radians(1.0)                                                    # two grid steps (each crossing is located to within one step of 0.5 degree)


def test_side_lobe_levels_and_directivity_of_the_idealised_apertures():
    pr = K.pd("b2.pattern", RECT)
    x1 = optimize.brentq(lambda x: math.tan(x) - x, 4.4, 4.6)
    assert pr.derived["sll_az_db"].value == pytest.approx(20.0 * math.log10(abs(math.sin(x1) / x1)), abs=1e-9) and pr.derived["sll_az_db"].unit == "dB"       # -13.26 dB
    pc = K.pd("b2.pattern", CIRC)
    v1 = special.jn_zeros(2, 1)[0]
    assert pc.derived["sll_az_db"].value == pytest.approx(20.0 * math.log10(abs(2.0 * special.j1(v1) / v1)), abs=1e-9)                                  # -17.57 dB
    lam = lam_of(RECT)
    d_large = 10.0 * math.log10(4.0 * math.pi * 0.44 * 0.22 / lam ** 2)                                  # D = 4 pi a b / lambda^2 for a large aperture (asymptotic)
    assert abs(pr.derived["d_pattern_dbi"].value - d_large) < 0.1                                        # EMPIRICAL: measured 0.04 dB (the aperture is 3 x 1.5 wavelengths: the asymptote is approximate)
    d_circ = 10.0 * math.log10((math.pi * 0.44 / lam) ** 2)                                              # D = (pi d / lambda)^2
    assert abs(pc.derived["d_pattern_dbi"].value - d_circ) < 0.1
    assert pr.derived["directivity_difference_db"].value == pytest.approx(20.0 - pr.derived["d_pattern_dbi"].value, abs=1e-12)           # declared minus pattern: kept apart


def test_far_field_distance_is_two_d_squared_over_lambda():
    p = K.pd("b2.pattern", RECT)
    assert p.derived["r_far_field"].value == pytest.approx(2.0 * 0.44 ** 2 / lam_of(RECT), rel=1e-12) and p.derived["r_far_field"].unit == "m" and p.derived["r_far_field"].status == "MODEL"


def test_target_on_the_flank_sees_the_pattern_value_and_its_eirp():
    p = K.pd("b2.pattern", CIRC)
    lam = lam_of(CIRC)
    v = math.pi * 0.44 * math.sin(math.radians(10.0)) / lam
    f = (2.0 * special.j1(v) / v) ** 2
    assert p.derived["t1.pattern_factor_tx"].value == pytest.approx(f, rel=1e-12)                       # about -3.4 dB for a target at 10 degrees (the text's experiment)
    assert 10.0 * math.log10(f) == pytest.approx(-3.436, abs=1e-3)
    eirp = K.A.derived_quantities("scope2_tx", CIRC)["eirp"].value
    assert p.derived["t1.eirp_toward_w"].value == pytest.approx(eirp * f, rel=1e-12) and p.derived["t1.eirp_toward_w"].unit == "W"
    assert p.derived["t1.gain_toward_dbi"].value == pytest.approx(p.derived["gain_t_dbi"].value + 10.0 * math.log10(f), abs=1e-12)
    assert p.derived["t1.off_boresight_deg"].value == pytest.approx(10.0, abs=1e-9) and p.derived["t1.off_boresight_deg"].unit == "deg"
    pts = {a.name: a for a in p.annotations if a.kind == "point"}
    az, el = pts["t1 on the azimuth cut"], pts["t1 on the elevation cut"]
    assert az.x == 10.0 and az.x_unit == "deg" and az.y == pytest.approx(10.0 * math.log10(f), abs=1e-12) and az.y_unit == "dB" and az.panel == 0
    assert el.x == 0.0 and el.y == az.y and el.panel == 1                                                # the actual factor at the target's direction, on both cuts
    # the target of the default scene is at 1.5 m, inside the far-field distance 2 d^2 / lambda = 2.77 m of this 0.44 m aperture: the factor is the model value OUTSIDE its domain (review ped-F4 / sci-A1a-F3)
    r_ff = 2.0 * 0.44 ** 2 / lam
    assert 1.5 - 3e-3 < r_ff
    assert pts["t1 on the azimuth cut"].status == "DERIVED_CONDITIONAL" and pts["t1 on the elevation cut"].status == "DERIVED_CONDITIONAL"
    assert "outside the far field" in az.text and any("far field" in w and "t1" in w and f"{r_ff:.4g}" in w for w in p.warnings)
    assert p.derived["t1.pattern_factor_tx"].status == "DERIVED_CONDITIONAL" and "INSIDE THE FAR-FIELD DISTANCE" in p.derived["t1.pattern_factor_tx"].note
    assert p.derived["t1.eirp_toward_w"].status == "DERIVED_CONDITIONAL"
    # beyond the far-field distance the same pattern value is a MODEL (the value itself does not depend on the range)
    far = sets(CIRC, {"targets[t1].range_m": 3.5})
    pf = K.pd("b2.pattern", far)
    ptf = {a.name: a for a in pf.annotations if a.kind == "point"}
    assert 3.5 - 3e-3 > r_ff and ptf["t1 on the azimuth cut"].status == "MODEL" and pf.derived["t1.pattern_factor_tx"].status == "MODEL" and "INSIDE" not in pf.derived["t1.pattern_factor_tx"].note
    assert not any("far field" in w for w in pf.warnings) and pf.derived["t1.pattern_factor_tx"].value == p.derived["t1.pattern_factor_tx"].value
    # no pattern: no aperture, no far-field distance, nothing is flagged
    pn = K.pd("b2.pattern", K.lab())
    assert pn.derived["t1.pattern_factor_tx"].status == "EVALUATED" and not any("far field" in w for w in pn.warnings)


def test_target_above_the_azimuth_cut_is_drawn_below_the_curve():
    st = sets(RECT, {"targets[t1].azimuth_deg": 0.0, "targets[t1].elevation_deg": 8.0})
    p = K.pd("b2.pattern", st)
    lam = lam_of(st)
    f = float(np.sinc(0.22 * math.sin(math.radians(8.0)) / lam) ** 2)                                    # u_z = sin(elevation)
    pts = {a.name: a for a in p.annotations if a.kind == "point"}
    assert pts["t1 on the elevation cut"].y == pytest.approx(10.0 * math.log10(f), abs=1e-12)
    az_curve_at_0 = p.series_named("azimuth cut F").values()[180]
    assert pts["t1 on the azimuth cut"].y < az_curve_at_0 - 1e-6                                          # off the azimuth cut: below its 0 dB boresight point


def test_pattern_none_is_a_flat_zero_db_line_and_not_an_isotropic_statement():
    p = K.pd("b2.pattern", K.lab())
    s = p.series_named("azimuth cut F")
    assert np.all(s.y == 1.0) and np.all(s.values() == 0.0) and s.kind == "deterministic_value" and p.derived["pattern"].value == "none"
    assert any("NOT an isotropic" in n for n in p.notes) and p.derived["hpbw_az"].status == "NOT_EVALUATED" and "no angular information" in p.derived["hpbw_az"].note
    assert p.derived["t1.pattern_factor_tx"].value == 1.0 and p.derived["t1.pattern_factor_tx"].status == "EVALUATED"
    g = K.pd("b2.pattern", K.lab(), {"quantity": "gain_dbi"})
    assert np.all(g.series[0].y == pytest.approx(K.A.derived_quantities("scope2_tx", K.lab())["gain_t_dbi"].value, abs=1e-12))


def test_gain_quantity_is_eta_d_times_the_pattern():
    p = K.pd("b2.pattern", RECT, {"quantity": "gain_dbi"})
    s = p.series_named("azimuth cut gain")
    g_t = 20.0 + 10.0 * math.log10(0.8)
    f = p.arrays["azimuth_power"]
    ok = f > 0
    assert s.y_unit == "dBi" and s.transform == "real"
    assert np.max(np.abs(s.y[ok] - (g_t + 10.0 * np.log10(f[ok])))) < 1e-9                               # G = eta D F in dBi (DERIVED: a log of a float64)
    assert s.y[180] == pytest.approx(g_t, abs=1e-12) and np.all(np.isnan(s.y[~ok]))                      # the nulls are gaps (NaN), never clamped


def test_gain_markers_and_re_evaluated_gain_use_eta_d_not_d():
    p = K.pd("b2.pattern", CIRC, {"quantity": "gain_dbi"})
    g_t = 20.0 + 10.0 * math.log10(0.8)                                                                  # G_t = eta D in dBi (19.03), not the declared D (20 dBi)
    f = K.A.derived_quantities("scope2_tx", CIRC)["t1.pattern_factor_tx"].value
    pts = {a.name: a for a in p.annotations if a.kind == "point"}
    assert pts["t1 on the azimuth cut"].y_unit == "dBi" and pts["t1 on the azimuth cut"].y == pytest.approx(g_t + 10.0 * math.log10(f), abs=1e-12)
    q = K.pd("b2.pattern", RECT, {"quantity": "gain_dbi", "n_angles": 721})
    al = q.arrays["angle_rad"]
    fr = np.sinc(0.44 * np.sin(al) / lam_of(RECT)) ** 2
    ok = fr > 0
    assert np.max(np.abs(q.arrays["azimuth_gain_dbi"][ok] - (g_t + 10.0 * np.log10(fr[ok])))) < 1e-9 and np.all(np.isnan(q.arrays["azimuth_gain_dbi"][~ok]))
    assert q.series_named("azimuth cut gain").y[360] == pytest.approx(g_t, abs=1e-12)


def test_more_angles_re_evaluates_the_pattern_and_resolves_the_nulls():
    p = K.pd("b2.pattern", RECT, {"n_angles": 3601})
    lam = lam_of(RECT)
    al = p.arrays["angle_rad"]
    assert al.size == 3601 and np.max(np.abs(p.arrays["azimuth_power"] - np.sinc(0.44 * np.sin(al) / lam) ** 2)) < 1e-12
    coarse = K.pd("b2.pattern", RECT).arrays["azimuth_power"]
    assert p.arrays["azimuth_power"].min() <= coarse.min() + 1e-15                                       # a finer grid sees the null at least as deep as the coarse one
    assert "re-evaluated" in " ".join(p.engine_calls)


def test_small_aperture_is_refused_with_the_engine_parameter_and_the_chain_stops():
    st = sets(K.lab(), {"tx.pattern": "rectangular_aperture", "tx.pattern_width_m": 0.05})
    for pid in ("b2.pattern", "b2.signals", "b2.spectra"):
        p = K.pd(pid, st)
        assert p.status == "REFUSED" and p.series == () and not p.is_current and p.reasons[0].parameter == "width_m", pid
    with pytest.raises(L.LabRefusal):
        K.A.figure_spec(K.pd("b2.pattern", st))
    d = K.A.derived_quantities("scope2_tx", st)
    assert all(v.status == "REFUSED" and v.value is None for v in d.values()) and set(K.A.S2_DERIVED_KEYS) <= set(d)
    ok = sets(K.lab(), {"tx.pattern": "rectangular_aperture", "tx.pattern_width_m": 0.15})                 # 1.07 wavelengths: accepted
    assert K.pd("b2.pattern", ok).status == "EVALUATED"


def test_an_aperture_of_millions_of_wavelengths_is_refused_at_once_with_the_cost_bound():
    lam = 1000.0 / 24.0e9                                                                              # the scaled scene (c = 1000 m/s) at a 24 GHz generator: lambda = 42 nm
    st = sets(K.scaled(), {"generator.f0_hz": 24.0e9, "tx.pattern": "rectangular_aperture", "tx.pattern_width_m": 0.22, "tx.pattern_height_m": 0.1})
    t0 = __import__("time").perf_counter()
    for pid in K.A.PLOT_IDS["scope2_tx"]:
        p = K.A.plot_data(pid, st)
        assert p.status == "REFUSED" and p.series == () and p.reasons[0].parameter == "width_m" and "wavelengths wide" in p.reasons[0].text and "EMPIRICAL" in p.reasons[0].text, pid
    for pid in K.A.PLOT_IDS["scope3_propagation"]:
        p = K.A.plot_data(pid, st)
        assert p.status == "NOT_EVALUATED" and any(r.parameter == "width_m" for r in p.reasons), pid
    d = K.A.derived_quantities("scope2_tx", st)
    assert all(v.status == "REFUSED" for v in d.values())
    assert __import__("time").perf_counter() - t0 < 1.0                                                # refused without evaluating the quadrature that would take minutes (or exhaust the memory)
    assert 0.22 / lam > K.A.MAX_APERTURE_WAVELENGTHS["rectangular_aperture"]
    ok = sets(K.lab(), {"tx.pattern": "rectangular_aperture", "tx.pattern_width_m": 10.0 * lam_of(K.lab()), "tx.pattern_height_m": 0.22})                  # 10 wavelengths: accepted, well inside the budget
    assert K.pd("b2.pattern", ok).status == "EVALUATED" and K.pd("b2.pattern", ok).elapsed_s < K.A.AUTO_BUDGET_S
    circ = sets(K.lab(), {"tx.pattern": "circular_aperture", "tx.pattern_diameter_m": 100.0 * lam_of(K.lab())})                                        # circular: far cheaper per wavelength
    assert K.pd("b2.pattern", circ).status == "EVALUATED" and K.pd("b2.pattern", circ).elapsed_s < K.A.AUTO_BUDGET_S
    too = sets(K.lab(), {"tx.pattern": "circular_aperture", "tx.pattern_diameter_m": 301.0 * lam_of(K.lab())})
    assert K.pd("b2.pattern", too).status == "REFUSED" and K.pd("b2.pattern", too).reasons[0].parameter == "diameter_m"


def test_target_behind_the_antenna_is_refused_by_name():
    st = sets(RECT, {"targets[t1].azimuth_deg": 120.0})
    p = K.pd("b2.pattern", st)
    assert p.status == "REFUSED" and p.reasons[0].parameter == "direction"


def test_all_three_plots_are_drawable_for_every_scale_and_pattern():
    for st in (K.lab(), K.scaled(), RECT, CIRC, sets(K.scaled_view(), {"tx.pattern": "circular_aperture", "tx.pattern_diameter_m": 1.5, "targets[t1].range_m": 25.0})):   # K1: far field
        for pid in K.A.PLOT_IDS["scope2_tx"]:
            p = K.pd(pid, st)
            assert p.status == "EVALUATED", (pid, p.reasons)
            spec = K.A.figure_spec(p)
            assert spec.block == "B2" and spec.x_unit == ("deg" if pid == "b2.pattern" else ("s" if pid == "b2.signals" else "Hz"))
