"""A1b_text -- review fix pass of fmcwsim/lab_text_b.py: the corrected statements are tied to fmcwsim values / the compute layer, so that they cannot drift back to a false claim.
ped-F01 far-field wording; ped-F02/F03 the default ramp's Doppler and delay-modulation numbers; ped-F04 the X6-2 / X6-3 scene (CW, constant velocity) reproduces the announced numbers and the
default ramp does not; ped-F07 the snapshot window; ped-F08 geometry projection; ped-F10 half wavelength; ped-F13 sidebands are not Doppler; ped-F14 conditional statements; ped-F15 pattern
effects. Tolerances are DERIVED (stated) or EMPIRICAL. SYNTHETIC."""
import math

import numpy as np
import pytest
from scipy import special as sp

import test_lab_compute_b_common as K
from test_lab_text_b_common import all_text as _all_text
from fmcwsim import lab_compute_b as B
from fmcwsim import lab_core as L
from fmcwsim import lab_text_b as T

C0 = K.C0


def plot_text(pid):
    pt = T.plot_text(pid)
    out = []
    for attr in ("question", "axes_units", "amplitude_color", "method", "patterns", "artifacts", "conclusions"):
        v = getattr(pt, attr)
        out.append(v if isinstance(v, str) else " ".join(v))
    return " ".join(out)


def test_the_far_field_predicate_states_that_the_equations_fail_CLOSER_than_the_threshold():
    p = T.PREDICATE_BY_ID["V4-FARFIELD"]
    assert p.meaning.startswith("Closer than this distance") and "Inside the far field" not in p.meaning
    ok = L.set_fields(L.default_state(), {"rx.aperture_size_m": 0.2})
    res = {r.pid: r for r in T.evaluate_validity("B4", ok)}["V4-FARFIELD"]
    assert res.status == "OK"                                                                   # R_min = 1.497 m beyond max(2 d^2 / lambda, 10 lambda) = 1.13 m for d = 0.2 m: INSIDE the validity (the old text said the equations are invalid in the far field)
    big = L.set_fields(L.default_state(), {"rx.aperture_size_m": 0.5})
    assert {r.pid: r for r in T.evaluate_validity("B4", big)}["V4-FARFIELD"].status == "VIOLATED"   # 2 d^2 / lambda = 4.4 m > 1.5 m: CLOSER than the threshold (the near field)
    assert not any("realistic only" in s for b in ("B4", "B5", "B6") for s in _all_text(b))
    assert "evaluated only on the scaled educational scene" in T.PREDICATE_BY_ID["V6-SUM"].meaning


def test_the_default_ramp_doppler_and_delay_numbers_of_the_text_are_the_compute_layer_values():
    st = L.default_state()
    res = K.run6(st)
    pv = B.plot_data("s4.velocity_doppler", st, res)
    pf = B.plot_data("s4.inst_freq", st, res)
    g = st.generator
    vpk = pv.value("t1.peak_speed_mps")
    txt = plot_text("s4.inst_freq") + " " + plot_text("s4.velocity_doppler")
    for tok in ("0.054 Hz", "0.067 Hz", "0.505 Hz"):
        assert tok in txt, tok
    assert pf.value("t1.delay_modulation_beat_hz") == pytest.approx(0.505, abs=5e-4 + 1e-3)    # DERIVED: sampled extrema of 200 samples per period, 1 - cos(pi f_m / f_s) = 1.2e-4 relative; printed to 0.0005
    assert pv.value("t1.peak_doppler_exact_hz") == pytest.approx(0.067, abs=5e-4)               # the exact Doppler of the record peaks at the HIGH end of the ramp
    assert 2.0 * vpk * g.f0_hz / C0 == pytest.approx(0.054, abs=5e-4)                           # and is smallest at the lowest carrier
    assert pv.value("t1.peak_doppler_first_order_band_centre_hz") == pytest.approx(0.0604, abs=5e-5)
    assert pf.value("t1.delay_modulation_beat_hz") > 7.0 * pv.value("t1.peak_doppler_exact_hz")  # the delay term is the larger one at 0.2 Hz (about eight times)
    assert "same shape" in plot_text("s4.velocity_doppler") and "For CW" in plot_text("s4.velocity_doppler") and "ramp modulation" in plot_text("s4.velocity_doppler")
    assert "NOT a Doppler shift" in plot_text("s4.inst_freq") and "invisible at this scale" not in plot_text("s4.inst_freq")
    # the delay term is independent of f_m and the Doppler term is proportional to it
    st2 = L.set_field(st, "targets[t1].osc_frequency_hz", 2.0)
    r2 = K.run6(st2)
    pf2, pv2 = B.plot_data("s4.inst_freq", st2, r2), B.plot_data("s4.velocity_doppler", st2, r2)
    assert pf2.value("t1.delay_modulation_beat_hz") == pytest.approx(pf.value("t1.delay_modulation_beat_hz"), rel=2e-2)            # EMPIRICAL (0.5 % measured: 20 samples per period at f_s = 40 Hz)
    assert pv2.value("t1.peak_doppler_exact_hz") == pytest.approx(10.0 * pv.value("t1.peak_doppler_exact_hz"), rel=3e-2)


def test_x6_2_and_x6_3_reproduce_the_announced_numbers_on_the_cw_constant_velocity_scene_and_not_on_the_ramp():
    x = {e.exp_id: e for e in T.EXPERIMENTS["B6"]}
    lam = C0 / 2.4e9
    v = 0.6                                                                                     # the velocity named in the text
    base = [("targets[t1].motion", "constant_velocity"), ("targets[t1].range_m", 1.5), ("targets[t1].velocity_mps", v), ("targets[t1].reflection_phase_rad", 0.0)]
    cases = {"ideal": [], "gain": [("mixer.iq_gain_error", 10.0 ** (0.1 / 20.0) - 1.0)], "phase": [("mixer.iq_phase_error_rad", math.radians(1.0))],
             "both": [("mixer.iq_gain_error", 10.0 ** (0.1 / 20.0) - 1.0), ("mixer.iq_phase_error_rad", math.radians(1.0))]}
    want = {"gain": -44.80, "phase": -41.18, "both": -39.61}                                    # the numbers of X6-2 (checked against iq.image_ratio by the equations test)
    assert {n: v_ for n, v_, _ in x["X6-2"].numbers} == {"isr_db_0p1_db": -44.80, "isr_db_1_deg": -41.18, "isr_db_both": -39.61}
    for name, items in cases.items():
        st = K.cw(*(base + items))
        res = K.run6(st)
        sp6 = B.plot_data("s6.spectra", st, res, {"inputs": False})
        assert sp6.value("peak_line_hz") == pytest.approx(-2.0 * v / lam, abs=0.04)             # DERIVED: the line sits within a bin (0.04 Hz) of f_D = -9.6 Hz
        if name == "ideal":
            assert sp6.value("image_to_signal_measured_db") < -100.0 and sp6.value("image_free") is True
        else:
            assert sp6.value("image_to_signal_measured_db") == pytest.approx(want[name], abs=0.05)   # EMPIRICAL: the measured ratio agrees with iq.image_ratio to 0.01 dB (hann leakage of the 0.3 % amplitude trend)
    off = K.cw(*(base + [("mixer.iq_dc_offset_i_v", 1.0e-3), ("mixer.iq_dc_offset_q_v", -2.0e-3)]))
    so = B.plot_data("s6.spectra", off, K.run6(off), {"inputs": False, "window": "hann"})
    assert so.value("zero_hz_line_amplitude_v") == pytest.approx(math.hypot(1.0e-3, 2.0e-3), rel=1e-7)   # |1 mV - j 2 mV|; EMPIRICAL 2e-10 relative (Hann: the beat line 240 bins away leaks below 1e-9; a rectangular window leaks 2e-3)
    assert "2.236 mV" in " ".join(x["X6-3"].observe)
    # the default repeated ramp is a comb: the tallest tooth is the multiple of 1 / T_rep nearest to -S tau, and the image readout refuses to call a tooth an image
    st = L.default_state()
    sp6 = B.plot_data("s6.spectra", st, K.run6(st), {"inputs": False})
    g = st.generator
    S = g.bandwidth_hz / g.chirp_s
    tooth = round(-S * 2.0 * 1.5 / C0 * g.t_rep_s) / g.t_rep_s
    assert tooth == -250.0 and sp6.value("peak_line_hz") == pytest.approx(tooth, abs=0.1)
    assert sp6.derived["image_to_signal_measured_db"].status == "NOT_EVALUATED" and "comb member" in sp6.derived["zero_hz_line_amplitude_v"].note
    t6 = plot_text("s6.spectra")
    assert "COMB" in t6 and "-250 Hz" in t6 and "50 Hz" in t6


def test_the_snapshot_window_the_text_describes_is_the_compute_layer_default():
    st = L.default_state()
    res = K.run6(st)
    sg = B.plot_data("s4.signals", st, res)
    assert sg.value("window_fs_hz") == pytest.approx(1.01e9, rel=1e-12)
    assert 1024 / sg.value("window_fs_hz") == pytest.approx(sg.value("window_duration_s"), rel=1e-12) and sg.value("window_duration_s") < 1.1e-6
    sp_ = B.plot_data("s4.spectra", st, res)
    assert sp_.value("resolution_hz") == pytest.approx(986.3e3, rel=1e-3)                        # 1 / T_obs: the "986 kHz" of the text
    line = sp_.trace("echo t1 (oscillating target)")
    k = int(np.argmax(line.y))
    assert line.x[k] == pytest.approx(-252.5e6, abs=1.0e6)                                       # ONE line at the instantaneous offset (-252.5 MHz), not a plateau
    assert "SNAPSHOT" in plot_text("s4.signals") and "SNAPSHOT" in plot_text("s4.spectra") and "plateau" in plot_text("s4.spectra")


def test_the_geometry_text_says_horizontal_projection_and_the_beta_threshold_is_the_bessel_crossing():
    t = plot_text("s4.geometry")
    assert "horizontal projection" in t and "$R\\cos(el)$" in t and "drawn true" in t and "distances and angles are drawn true" not in t
    st = K.cw(("targets[t1].osc_amplitude_m", 14.0e-3))
    pd = B.plot_data("s4.spectra", st, K.run6(st))
    assert pd.value("t1.sideband_measured_db") < 0.0                                             # below the crossing (14.3 mm) the carrier is still the tallest line
    st = K.cw(("targets[t1].osc_amplitude_m", 14.6e-3))
    pd = B.plot_data("s4.spectra", st, K.run6(st))
    assert pd.value("t1.sideband_measured_db") > 0.0                                             # above it a sideband is taller: the text says "above beta = 1.43 rad (x_r above 14.3 mm)"
    assert "J_1$ exceeds $J_0$" in plot_text("s4.spectra")


def test_the_x4_experiments_name_the_half_wavelength_offset_and_sidebands_are_not_doppler_lines():
    x = {e.exp_id: e for e in T.EXPERIMENTS["B4"]}
    steps = " ".join(x["X4-3"].steps)
    assert "move the second one half a wavelength farther" not in steps and "62.5 mm from the first" in steps
    lam = C0 / 2.4e9
    assert lam / 2.0 * 1e3 == pytest.approx(62.5, abs=0.05)
    obs = " ".join(x["X4-1"].observe)
    assert "nothing sits at f_m Hz" not in obs and "phase-modulation sidebands" in obs and "not a Doppler line" in obs
    assert "not a Doppler line" in plot_text("s4.velocity_doppler")
    # quarter-wave opposition and half-wave addition (the claims of the experiment) from the closed form of two phasors with R^-2 amplitudes at 4 m and 4 m + offset
    ratio = {}
    for tag, off in (("quarter", lam / 4.0), ("half", lam / 2.0)):
        a1, a2 = 1.0, (4.0 / (4.0 + off)) ** 2
        ratio[tag] = (a1 * a1 + a2 * a2 + 2.0 * a1 * a2 * math.cos(4.0 * math.pi * off / lam)) / (a1 * a1 + a2 * a2)       # coherent over incoherent power
    assert ratio["quarter"] < 1.0e-3 and ratio["half"] > 1.99                                    # an almost complete null; and twice the incoherent sum
    assert (1.0 - (4.0 / (4.0 + lam / 4.0)) ** 2) == pytest.approx(0.015, abs=1e-3)               # the remaining 1.5 % amplitude difference named in the text

def test_conditional_statements_carry_their_conditions():
    effects = {e.path: e.effect for b in ("B4", "B6") for e in T.control_effects(b)}
    assert effects["mixer.k_m_per_v"].startswith("In the multiplier model") and "conversion-gain model" in effects["mixer.lo_amplitude_v"]
    assert "t_{ref}=t_0=0" in effects["targets[*].osc_phase_rad"]
    assert "t_{ref}=t_0=0" in plot_text("s4.position")
    assert "In the multiplier model, doubling" in plot_text("s6.mixer_out")
    assert "CW at 2.4 GHz" in plot_text("s4.spectra") and "CW at 2.4 GHz" in plot_text("s6.iq_overlay") and "CW at 2.4 GHz" in plot_text("s6.iq_plane")


def test_the_receive_pattern_dimensions_have_an_effect_text_and_the_noise_experiments_state_their_preconditions():
    eff = {e.path: e for e in T.control_effects("B5")}
    for p in ("rx.pattern_width_m", "rx.pattern_height_m", "rx.pattern_diameter_m"):
        assert p in eff and eff[p].block == "B5" and "REFUSED" in eff[p].effect
    assert set(T.effect_invalidation("rx.pattern_width_m")) >= {"B4", "B5", "B6"}                 # B4 reads the receive pattern, as the scope-5 text says for the pattern itself
    x = {e.exp_id: e for e in T.EXPERIMENTS["B5"]}
    assert "rx.noise_enabled" in " ".join(x["X5-1"].steps) and "V5-BAND" in " ".join(x["X5-2"].observe)
    s3 = " ".join(x["X5-3"].steps + x["X5-3"].observe)
    assert "CW" in s3 and "INTEGRATED" in s3 and "NOT_EVALUATED" in s3 and "realization" in s3
    ba = plot_text("s5.before_after")
    assert "sqrt2\\,\\sigma" in ba or "\\sqrt2\\,\\sigma" in ba
    assert "V_{pk}^2/(2\\sigma^2)" in ba and "R-NOISE-ENV-SWEPT" in ba and "R-NOISE-RF-GHZ" in ba


def test_the_b5_experiment_claims_match_the_validity_and_the_noise_state():
    st = L.default_state()
    assert not st.rx.noise_enabled                                                              # the text says: off by default
    on = L.set_fields(st, {"rx.noise_enabled": True})
    res = {r.pid: r for r in T.evaluate_validity("B5", on)}
    assert res["V5-BAND"].status == "VIOLATED"                                                   # a 1 kHz band against the 505 MHz sweep
    assert on.rx.noise_bandwidth_hz == 1.0e3
