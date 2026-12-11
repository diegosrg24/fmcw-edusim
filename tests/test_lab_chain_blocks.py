"""A0c -- the content of each block of the facade against INDEPENDENT oracles: closed forms (waveform law, TX budget, radar range equation, retarded-time kinematics, matched cascade,
Johnson-Nyquist budget, uniform quantizer), scipy (the analog filters), numpy (FFT, the quantizer) and direct fmcwsim calls with a hand-built configuration. Tolerances are
DERIVED (stated) or EMPIRICAL (measured value stated). SYNTHETIC."""
import math

import numpy as np
import pytest
from scipy import signal as sps
from scipy import special

import test_lab_chain_common as T
from fmcwsim import adc as eadc
from fmcwsim import adc_nonideal as ean
from fmcwsim import ext_chain as ec
from fmcwsim import lab_chain as C
from fmcwsim import lab_core as L

K_B = 1.380649e-23
FOUR_PI = 4.0 * math.pi
EPS = float(np.finfo(float).eps)


def one(state, block, **kw):
    """Run up to `block` (explicit) and return that BlockOut (cached by the state)."""
    return C.ChainRunner().run(state, block, explicit=True, blocks=(block,), with_truth=False, **kw)[block]


def saw(**kv):
    st = T.short(T.preset(T.SCALED_SAW), 40)
    return T.setp(st, [("dsp.route", "none")] + list(kv.items()))


def static_saw(r=0.9, **kv):
    return saw(**{"targets[t1].motion": "static", "targets[t1].range_m": r, "targets[t1].reflection_mag": 1.0, "targets[t1].reflection_phase_rad": 0.0}, **kv)


# ============================================================================== B1
def test_b1_cw_tone_on_a_bin_is_the_closed_form():
    fs, n, k = 2.0e6, 4096, 100
    f0 = k * fs / n
    st = T.setp(T.preset("ref_cw_iq_single_lab_noif"), [("generator.f0_hz", f0), ("generator.phi0_rad", 0.4), ("generator.spectrum_representation", "rf"), ("generator.spectrum_fs_hz", fs),
                                                      ("generator.spectrum_n_samples", n), ("generator.spectrum_window", "rectangular")])
    b1 = C.ChainRunner().run(st, "B1", with_truth=False)["B1"]
    assert b1.status == "EVALUATED" and not b1.reasons
    t = np.arange(n) / fs
    x = np.cos(2.0 * np.pi * f0 * t + 0.4)
    assert np.max(np.abs(b1.arrays["window_signal_v"] - x)) < 1e-9                       # DERIVED: 2 pi f0 t reaches 2.6e1 rad: rounding ~ 3e-15; 1e-9 is the engine's own cos / phase sum
    ref = 2.0 * np.abs(np.fft.rfft(x)) / n
    f, a = b1.arrays["spectrum_freq_hz"], b1.arrays["spectrum_amplitude_v"]
    assert a.shape == ref.shape and f[np.argmax(a)] == pytest.approx(f0, rel=1e-12)
    assert np.max(np.abs(a - ref)) < 1e-9 and a.max() == pytest.approx(1.0, abs=1e-9)
    assert b1.value("spectrum_total_power_v2") == pytest.approx(0.5, rel=1e-9)               # A^2 / 2 of a unit-amplitude tone
    assert b1.value("spectrum_resolution_hz") == pytest.approx(fs / n, rel=1e-14)
    law = b1.arrays
    assert np.max(np.abs(law["law_phase_rad"] - (2.0 * np.pi * f0 * law["law_t_s"] + 0.4))) < 1e-9
    assert np.all(law["law_frequency_hz"] == f0)


def test_b1_sawtooth_law_is_the_linear_ramp():
    st = saw()
    b1 = one(st, "B1")
    g = st.generator
    t = b1.arrays["law_t_s"]
    t_rep = g.chirp_s + g.idle_s
    tl = np.mod(t, t_rep)
    ramp = (tl > 1e-9) & (tl < g.chirp_s - 1e-9)
    f = b1.arrays["law_frequency_hz"]
    assert ramp.sum() > 100
    assert np.max(np.abs(f[ramp] - (g.f0_hz + g.bandwidth_hz / g.chirp_s * tl[ramp]))) < 1e-9 * g.bandwidth_hz                   # DERIVED: one multiply-add of float64
    v = b1.arrays["law_control_voltage_v"]
    assert np.max(np.abs(v[ramp] - (g.v0_v + (f[ramp] - g.f0_hz) / g.k_v_hz_per_v))) < 1e-9
    assert b1.value("slope_hz_per_s") == pytest.approx(g.bandwidth_hz / g.chirp_s, rel=1e-14) and b1.value("t_rep_s") == pytest.approx(t_rep, rel=1e-14)
    assert b1.value("control_voltage_swing_v") == pytest.approx(g.bandwidth_hz / g.k_v_hz_per_v, rel=1e-14)
    # the phase of the first ramp (model 'vco'): 2 pi (f0 t + S t^2 / 2) + phi0
    first = (t > 0) & (t < g.chirp_s)
    s = g.bandwidth_hz / g.chirp_s
    assert np.max(np.abs(b1.arrays["law_phase_rad"][first] - 2.0 * np.pi * (g.f0_hz * t[first] + 0.5 * s * t[first] ** 2))) < 1e-9


def test_b1_a_refused_view_window_is_named_and_the_law_survives():
    st = T.setp(saw(), [("generator.spectrum_representation", "rf")])                       # 2 GHz sampling of a 5 kHz chirp is fine; make it refuse: fs below 2 f_max
    st = T.setp(st, [("generator.spectrum_fs_hz", 8000.0)])
    b1 = one(st, "B1")
    assert b1.status == "EVALUATED" and "law_frequency_hz" in b1.arrays and "spectrum_freq_hz" not in b1.arrays
    rs = [r for r in b1.reasons if r.status == "REFUSED"]
    assert rs and rs[0].parameter == "fs_hz" and b1.derived["spectrum_status"].status == "REFUSED"


def test_b1_sfcw_steps_are_the_staircase():
    st = T.preset("ref_sfcw_iq_single_scaled_noif")
    b1 = one(st, "B1")
    g = st.generator
    assert np.allclose(b1.arrays["sfcw_step_frequencies_hz"], g.f0_hz + g.sfcw_step_hz * np.arange(g.sfcw_n_steps), rtol=0, atol=1e-9)
    f = b1.arrays["law_frequency_hz"]
    assert set(np.unique(f)) <= set(b1.arrays["sfcw_step_frequencies_hz"])
    assert b1.value("unambiguous_range_m") == pytest.approx(st.propagation.c_mps / (2.0 * g.sfcw_step_hz), rel=1e-14)


# ============================================================================== B2
def test_b2_transmit_budget_is_the_closed_form():
    st = T.setp(saw(), [("tx.gain_db", 13.0), ("tx.a_in_v", 0.25), ("tx.r_load_ohm", 75.0), ("tx.antenna_directivity_dbi", 18.0), ("tx.antenna_efficiency", 0.7), ("tx.phase_rad", 0.7)])
    b2 = one(st, "B2")
    a_out = 0.25 * 10.0 ** (13.0 / 20.0)
    p_t = a_out ** 2 / (2.0 * 75.0)
    eirp = 0.7 * 10.0 ** (18.0 / 10.0) * p_t
    for nm, v in (("a_out_v", a_out), ("p_in_w", 0.25 ** 2 / 150.0), ("p_t_w", p_t), ("p_rad_w", 0.7 * p_t), ("p_loss_w", 0.3 * p_t), ("eirp_w", eirp)):
        assert b2.value(nm) == pytest.approx(v, rel=1e-12), nm
    assert b2.value("eirp_dbm") == pytest.approx(10.0 * math.log10(eirp) + 30.0, abs=1e-9)
    assert b2.value("gain_t_dbi") == pytest.approx(18.0 + 10.0 * math.log10(0.7), abs=1e-12)
    before, after = b2.arrays["tx_before_signal_v"], b2.arrays["tx_after_signal_v"]
    ratio = after / before
    assert np.max(np.abs(ratio - 10.0 ** (13.0 / 20.0) * np.exp(1j * 0.7))) < 1e-12                       # DERIVED: the amplifier is a gain and a constant insertion phase
    assert np.max(np.abs(np.abs(before) - 0.25)) < 1e-12 and np.max(np.abs(np.abs(after) - a_out)) < 1e-12


def test_b2_unit_amplitude_generator_spectrum_scales_with_the_gain():
    b1, b2 = (one(saw(), b) for b in ("B1", "B2"))
    st = saw()
    assert np.max(b2.arrays["tx_spectrum_amplitude_v"]) == pytest.approx(b1.arrays["spectrum_amplitude_v"].max() * st.tx.a_in_v * 10.0 ** (st.tx.gain_db / 20.0), rel=1e-9)


@pytest.mark.parametrize("kind,extra", [("rectangular_aperture", dict(width=1.8, height=1.35)), ("circular_aperture", dict(diameter=2.1))])
def test_b2_pattern_cuts_are_the_aperture_closed_forms(kind, extra):
    items = [("tx.pattern", kind), ("targets[t1].range_m", 50.0)]                           # K1 (G-02): beyond the far-field distance of either aperture
    items += [("tx.pattern_width_m", extra["width"]), ("tx.pattern_height_m", extra["height"])] if kind == "rectangular_aperture" else [("tx.pattern_diameter_m", extra["diameter"])]
    st = T.setp(saw(), items)
    b2 = one(st, "B2")
    lam = 1000.0 / 1000.0                                                                   # c / f0 (lab_core.pattern_wavelength_m)
    a = b2.arrays["pattern_angle_rad"]
    if kind == "rectangular_aperture":
        az, el = np.sinc(1.8 * np.sin(a) / lam) ** 2, np.sinc(1.35 * np.sin(a) / lam) ** 2
    else:
        v = np.pi * 2.1 * np.abs(np.sin(a)) / lam
        az = el = np.where(v < 1e-8, 1.0, (2.0 * special.j1(np.where(v < 1e-8, 1.0, v)) / np.where(v < 1e-8, 1.0, v)) ** 2)
    front = np.cos(a) >= 0
    assert np.max(np.abs(b2.arrays["pattern_azimuth_power"][front] - az[front])) < 1e-12 and np.max(np.abs(b2.arrays["pattern_elevation_power"][front] - el[front])) < 1e-12
    assert b2.arrays["pattern_azimuth_power"].max() == pytest.approx(1.0, abs=1e-15) and b2.derived["pattern"].status == "MODEL"
    assert b2.value("wavelength_pattern_m") == pytest.approx(lam, rel=1e-14)
    assert b2.derived["pattern_directivity_dbi"].status == "MODEL"


def test_b2_the_per_target_eirp_follows_the_pattern_factor():
    st = T.setp(saw(), [("tx.pattern", "circular_aperture"), ("tx.pattern_diameter_m", 2.1), ("targets[t1].azimuth_deg", 8.0), ("targets[t1].range_m", 50.0)])   # K1: far field
    b2 = one(st, "B2")
    lam = 1.0
    v = np.pi * 2.1 * math.sin(math.radians(8.0)) / lam
    ft = (2.0 * special.j1(v) / v) ** 2
    assert b2.arrays["target_pattern_factor_tx"][0] == pytest.approx(ft, rel=1e-12)
    assert b2.arrays["target_eirp_w"][0] == pytest.approx(ft * b2.value("eirp_w"), rel=1e-14)


# ============================================================================== B3 / B4
def test_b3_static_target_echo_is_the_range_equation_and_the_retarded_time():
    st = static_saw(0.9)
    b3 = one(st, "B3")
    g, t_, tx = st.generator, st.targets.targets[0], st.tx
    c, s = st.propagation.c_mps, g.bandwidth_hz / g.chirp_s
    tau = 2.0 * 0.9 / c
    ok = np.isfinite(b3.arrays["frequency_offsets_hz"][0]) & ~b3.arrays["uncertain"]
    t = b3.arrays["t_dense_s"]
    tl = np.mod(t, g.chirp_s + g.idle_s)
    interior = ok & (tl > tau + 1e-4) & (tl < g.chirp_s - 1e-4)
    assert interior.sum() > 1000
    assert np.max(np.abs(b3.arrays["delays_s"][0][ok] - tau)) < 1e-14 * tau and np.max(np.abs(b3.arrays["reflection_ranges_m"][0][ok] - 0.9)) < 1e-12
    assert np.max(np.abs(b3.arrays["frequency_offsets_hz"][0][interior] - s * tau)) < 1e-6        # Stage 3 sign f_TX - f_echo = +S tau: DERIVED, S tau = 720 Hz carries a few 1e-13 relative rounding
    assert np.max(np.abs(b3.arrays["echo_minus_tx_frequency_hz"][0][interior] + s * tau)) < 1e-6  # the project sign f_echo - f_TX = -S tau (the beat of an up-chirp is NEGATIVE)
    assert np.max(np.abs(b3.arrays["echo_frequency_hz"][0][interior] - (b3.arrays["tx_frequency_hz"][interior] - s * tau))) < 1e-9
    # radar range equation: Q_t = EIRP / (4 pi R^2), Q_b = EIRP sigma / ((4 pi)^2 R^4), a = sqrt(2 Q_b)
    a_out = tx.a_in_v * 10.0 ** (tx.gain_db / 20.0)
    eirp = 10.0 ** (tx.antenna_directivity_dbi / 10.0) * tx.antenna_efficiency * a_out ** 2 / (2.0 * tx.r_load_ohm)
    q_b = eirp * (1.0 * t_.rcs_m2) / (FOUR_PI ** 2 * 0.9 ** 4)
    assert b3.value("eirp_w") == pytest.approx(eirp, rel=1e-12)
    assert np.nanmax(np.abs(b3.arrays["power_densities"][0][ok] / q_b - 1.0)) < 1e-9                      # DERIVED: zeroth order in v/c (the amplitude is evaluated at the range of reflection)
    assert np.nanmax(np.abs(b3.arrays["amplitudes"][0][ok] / math.sqrt(2.0 * q_b) - 1.0)) < 1e-9
    # the lag of an ideal ramp inside one repetition: L = 2 pi (f0 tau + S tau t_l - S tau^2 / 2)
    lag = b3.arrays["phase_lags_rad"][0][interior]
    exp_lag = 2.0 * np.pi * (g.f0_hz * tau + s * tau * tl[interior] - 0.5 * s * tau ** 2)
    d = np.angle(np.exp(1j * (lag - exp_lag)))                                                             # the lag is defined modulo 2 pi
    assert np.max(np.abs(d)) < 1e-9


def test_b3_per_target_phasors_add_up_to_the_coherent_phasor():
    st = T.short(T.preset("ref_sawtooth_iq_multi_scaled_noif"), 30)
    b3 = one(T.setm(st, dsp__route="none"), "B3")
    tp = b3.arrays["target_phasor"]
    assert tp.shape[0] == 3
    ok = np.isfinite(b3.arrays["phasor"])
    scale = np.max(np.abs(b3.arrays["phasor"][ok]))
    assert np.max(np.abs(tp.sum(axis=0)[ok] - b3.arrays["phasor"][ok])) < 1e-12 * scale * 3               # DERIVED: a sum of 3 complex terms: a few ulp of the largest
    assert np.allclose(np.abs(b3.arrays["coherent_power_density"][ok]), b3.arrays["coherent_power_density"][ok])


def test_b3_power_versus_distance_follows_the_inverse_square_and_fourth_laws():
    st = static_saw(0.9)
    b3 = one(st, "B3")
    r = b3.arrays["sweep_range_m"]
    eirp = b3.value("eirp_w")
    assert np.max(np.abs(b3.arrays["sweep_power_density_at_target_w_m2"][0] * FOUR_PI * r ** 2 / eirp - 1.0)) < 1e-12
    assert np.max(np.abs(b3.arrays["sweep_power_density_at_radar_w_m2"][0] * FOUR_PI ** 2 * r ** 4 / (eirp * st.targets.targets[0].rcs_m2) - 1.0)) < 1e-12
    assert r[0] < 0.9 < r[-1] and np.all(np.diff(r) > 0)


def test_b3_sweep_curves_carry_the_tx_pattern_factor_once_and_the_reflection_magnitude():
    """sci-A0c-F1: TX rectangular aperture, target 5 deg off axis, |Gamma| = 0.6 != 1. The two curves are f_t EIRP / (4 pi R^2) and f_t EIRP |Gamma|^2 sigma / (4 pi R^2)^2 (f_t once in each:
    the at-radar curve through Gamma_eff = Gamma sqrt(f_t), the at-target curve explicitly), the same quantities as B2 `target_eirp_w` and the B3 echo power density."""
    lam, w_m, h_m, az, gm = 1.0, 1.8, 1.35, 5.0, 0.6                                                      # lambda = c / f0 = 1 m of the scaled preset (f0 = 1 kHz, c = 1 km/s)
    r_t = 35.0                                                                                             # K1 (G-02): beyond R_ff = 2 (1.8)^2 / 0.2 = 32.4 m (static target)
    st = T.setp(static_saw(r_t), [("tx.pattern", "rectangular_aperture"), ("tx.pattern_width_m", w_m), ("tx.pattern_height_m", h_m), ("targets[t1].azimuth_deg", az),
                                  ("targets[t1].reflection_mag", gm)])
    ft = float(np.sinc(w_m * math.sin(math.radians(az)) / lam) ** 2)                                      # closed form, elevation 0 -> the vertical factor is 1
    assert 0.9 < ft < 0.99                                                                                 # off axis but inside the main lobe: the factor is neither 1 nor negligible
    b2, b3 = one(st, "B2"), one(st, "B3")
    eirp, sigma, r = b3.value("eirp_w"), st.targets.targets[0].rcs_m2, b3.arrays["sweep_range_m"]
    assert b2.arrays["target_pattern_factor_tx"][0] == pytest.approx(ft, rel=1e-12)
    q_t, q_b = b3.arrays["sweep_power_density_at_target_w_m2"][0], b3.arrays["sweep_power_density_at_radar_w_m2"][0]
    assert np.max(np.abs(q_t * FOUR_PI * r ** 2 / (ft * eirp) - 1.0)) < 1e-12                              # DERIVED: a product / quotient of a few float64 operations (a few ulp)
    assert np.max(np.abs(q_b * FOUR_PI ** 2 * r ** 4 / (ft * eirp * gm ** 2 * sigma) - 1.0)) < 1e-12
    assert np.max(np.abs(q_t * FOUR_PI * r ** 2 - b2.arrays["target_eirp_w"][0]) / b2.arrays["target_eirp_w"][0]) < 1e-12        # the curve IS the B2 target EIRP spread over the sphere
    # the echo power density of the E3b result at the target range lies ON the at-radar curve (range of reflection = 0.9 m, f_t once)
    ok = np.isfinite(b3.arrays["power_densities"][0]) & ~b3.arrays["uncertain"]
    q_echo = b3.arrays["power_densities"][0][ok]
    assert np.nanmax(np.abs(q_echo / (ft * eirp * gm ** 2 * sigma / (FOUR_PI ** 2 * r_t ** 4)) - 1.0)) < 1e-9       # DERIVED: zeroth order in v / c of the static target
    assert np.max(np.abs(q_t * FOUR_PI * r ** 2 / (eirp / 1.0) - ft)) < 1e-12                              # and the no-pattern value EIRP / (4 pi R^2) is 1 / f_t times larger (the F1 error)


def test_b3_oscillating_target_has_a_derived_conditional_lag_bound():
    cw = one(T.setm(T.preset("ref_cw_iq_single_lab_noif"), dsp__route="none"), "B3")                       # CW: the lag bound of the oscillating row is DERIVED (E3a delay budget x Stage 3.3 phase budget)
    assert cw.derived["target0.lag_bound_status"].status == "DERIVED_CONDITIONAL" and cw.derived["error_bound_status"].status == "NOT_EVALUATED"
    d = one(saw(), "B3").derived                                                                           # a sawtooth WITH idle time: the slope-mismatch term is not re-derived (E3b): NOT_EVALUATED
    assert d["target0.lag_bound_status"].status == "NOT_EVALUATED" and d["error_bound_status"].status == "NOT_EVALUATED"
    assert one(static_saw(), "B3").derived["error_bound_status"].status == "EVALUATED"


def test_echo_envelope_window_is_the_generator_envelope_at_the_retarded_instants():
    st = T.setp(T.preset("ref_sawtooth_iq_single_lab_noif"), [("targets[t1].motion", "static"), ("targets[t1].range_m", 1.5)])
    fs, n = 2.0e9, 2048
    w = C.echo_envelope_window(st, fs, n)
    g = st.generator
    c, s = st.propagation.c_mps, g.bandwidth_hz / g.chirp_s
    tau = 2.0 * 1.5 / c
    t = w["t_s"]
    assert np.max(np.abs(w["delays_s"][0] - tau)) < 1e-14 * tau and t[0] == pytest.approx(2.0 * tau, rel=1e-6)
    fc = w["f_c_hz"]
    env = lambda x: np.exp(1j * (2.0 * np.pi * (g.f0_hz * x + 0.5 * s * x ** 2) - 2.0 * np.pi * fc * x))      # the ramp envelope about f_c (model 'vco', phi0 = 0)
    assert np.max(np.abs(w["tx_envelope"] - env(t))) < 1e-8                                                      # DERIVED: |arg| ~ 1e4 rad: float64 rounding ~ 1e-12; 1e-8 covers the engine's own phase sum
    assert np.max(np.abs(w["echo_envelopes"][0] - env(t - tau))) < 1e-8
    assert not w["tx_envelope"].flags.writeable and not w["echo_envelopes"].flags.writeable


def test_b4_oscillation_truth_is_the_closed_form_kinematics():
    st = saw()
    b4 = one(st, "B4")
    t_ = st.targets.targets[0]
    t = b4.arrays["t_nominal_s"]
    ph = 2.0 * np.pi * t_.osc_frequency_hz * t + t_.osc_phase_rad
    assert np.max(np.abs(b4.truth["position_m"][0] - (t_.range_m + t_.osc_amplitude_m * np.sin(ph)))) < 1e-12
    assert np.max(np.abs(b4.truth["displacement_m"][0] - t_.osc_amplitude_m * np.sin(ph))) < 1e-12
    assert np.max(np.abs(b4.truth["radial_velocity_mps"][0] - 2.0 * np.pi * t_.osc_frequency_hz * t_.osc_amplitude_m * np.cos(ph))) < 1e-12
    assert b4.value("t1.peak_speed_mps") == pytest.approx(2.0 * np.pi * 2.0 * 0.03, rel=1e-14)
    assert b4.value("t1.excursion_pp_m") == pytest.approx(0.06, rel=1e-14) and b4.value("t1.mechanical_frequency_hz") == 2.0
    assert all(b4.kinds.get(k, "ground_truth") != "estimate" for k in b4.arrays) and set(b4.truth) == {"position_m", "displacement_m", "radial_velocity_mps", "doppler_hz", "delay_s"}


def test_b4_constant_velocity_cw_doppler_is_minus_2v_over_lambda_exactly():
    st = T.setp(T.preset("ref_cw_iq_single_lab_noif"), [("targets[t1].motion", "constant_velocity"), ("targets[t1].velocity_mps", 0.5), ("targets[t1].range_m", 3.0)])
    b4 = one(st, "B4")
    f0, c, v = 2.4e9, 299792458.0, 0.5
    assert np.max(np.abs(b4.truth["doppler_hz"][0] + 2.0 * v * f0 / (c + v))) < 1e-6                         # exact retarded-time Doppler (kappa - 1) f; 1e-6 Hz = 1e-9 relative of 8 Hz
    assert np.max(np.abs(b4.truth["radial_velocity_mps"][0] - v)) < 1e-15
    assert np.max(np.abs(b4.truth["position_m"][0] - (3.0 + v * b4.arrays["t_nominal_s"]))) < 1e-12
    assert b4.value("t1.peak_doppler_first_order_hz") == pytest.approx(2.0 * v / (c / f0), rel=1e-3)         # MODEL at f0; for a CW generator f0 is the carrier


def test_b4_first_order_doppler_is_evaluated_at_the_lowest_frequency_and_the_chirp_doppler_follows_the_instantaneous_carrier():
    """sci-A0c-F3: scaled sawtooth (f0 = 1 kHz, B = 4 kHz, c = 1 km/s), oscillating target: the MODEL value is 2 v_pk / (c / f0) (NOT the band centre) and the engine's truth |f_D|
    exceeds it by about f_max / f0 = 5 at the top of the sweep."""
    st = saw()
    b4 = one(st, "B4")
    g, c, t_ = st.generator, st.propagation.c_mps, st.targets.targets[0]
    v_pk = 2.0 * math.pi * t_.osc_frequency_hz * t_.osc_amplitude_m
    first = b4.value("t1.peak_doppler_first_order_hz")
    assert first == pytest.approx(2.0 * v_pk * g.f0_hz / c, rel=1e-14)                                    # lambda_0 = c / f0, f0 the lowest generator frequency
    assert first != pytest.approx(2.0 * v_pk * (g.f0_hz + 0.5 * g.bandwidth_hz) / c, rel=1e-3)             # not the band centre (which would be 3 f0 here)
    note = b4.derived["t1.peak_doppler_first_order_hz"].note
    assert "LOWEST" in note and "band centre" not in note
    assert "LOWEST" in b2_note(st) and b2_note(st).startswith("c / f0")                                    # the B2 note says the same (the aperture wavelength)
    fd = np.nanmax(np.abs(b4.truth["doppler_hz"][0]))
    f_max = g.f0_hz + g.bandwidth_hz
    assert fd > 4.0 * first                                                                                  # the MODEL value understates the chirp Doppler (EMPIRICAL: measured ratio 4.98 on this grid)
    assert fd <= 2.0 * v_pk * f_max / (c - v_pk)                                                           # DERIVED upper bound: |kappa - 1| <= 2 |v| / (c - |v|) and f_tx <= f_max


def b2_note(st):
    return one(st, "B2").derived["wavelength_pattern_m"].note


def test_b4_and_b8_time_axes_are_the_nominal_grid_when_the_record_is_oversampled_and_guarded():
    """sci-A0c-F4: oversample 4 with ADC jitter / aperture and t0 = 0.05 s (a guard-extended dense grid): B4 truth lives on the n NOMINAL instants t0 + k / fs (not on the dense grid),
    matches the closed-form kinematics there, and the B8 record time is that same grid, bit for bit the B3 `t_nominal_s`."""
    st = T.setp(T.short(T.preset(T.SCALED_SAW), 30), [("dsp.route", "none"), ("adc.jitter_sigma_s", 2.0e-5), ("adc.aperture_t_a_s", 1.0e-5), ("record.oversample", 4), ("record.t0_s", 0.05)])
    run = T.run_state(st)
    n, fs, t0 = st.record.n_samples, st.record.fs_hz, st.record.t0_s
    b3, b4, b8 = run["B3"], run["B4"], run["B8"]
    guard = int(b3.value("guard_samples"))
    assert guard > 0 and int(b3.value("oversample")) == 4
    assert b3.arrays["t_dense_s"].size == 4 * n + 2 * guard                                                 # the dense grid is longer than the nominal one
    t_nom = t0 + np.arange(n, dtype=float) / fs                                                           # independent: the nominal instants of the record
    assert T.same(b3.arrays["t_nominal_s"], t_nom) and T.same(b4.arrays["t_nominal_s"], t_nom) and T.same(b8.arrays["record_t_s"], t_nom)
    t_ = st.targets.targets[0]
    ph = 2.0 * np.pi * t_.osc_frequency_hz * t_nom + t_.osc_phase_rad
    assert b4.truth["position_m"].shape == (1, n) and b4.truth["doppler_hz"].shape == (1, n) and b4.truth["delay_s"].shape == (1, n)
    assert np.max(np.abs(b4.truth["position_m"][0] - (t_.range_m + t_.osc_amplitude_m * np.sin(ph)))) < 1e-12        # DERIVED: sin of an argument of ~ 1e2 rad: a few 1e-14 m
    assert np.max(np.abs(b4.truth["radial_velocity_mps"][0] - 2.0 * np.pi * t_.osc_frequency_hz * t_.osc_amplitude_m * np.cos(ph))) < 1e-12
    assert run.truth is not None and T.same(run.truth.t_s, t_nom) and run.truth.position_m.shape == (1, n)


def test_b4_echo_amplitudes_carry_the_receive_pattern_but_b3_does_not():
    st = T.setp(static_saw(), [("rx.pattern", "circular_aperture"), ("rx.pattern_diameter_m", 1.8), ("rx.pol_factor", 0.5), ("targets[t1].azimuth_deg", 4.0)])
    b3, b4 = one(st, "B3"), one(st, "B4")
    plain = one(T.setp(st, [("rx.pattern", "none"), ("rx.pol_factor", 1.0)]), "B4")
    lam = 1.0
    v = np.pi * 1.8 * math.sin(math.radians(4.0)) / lam
    fr = (2.0 * special.j1(v) / v) ** 2
    ok = np.isfinite(b3.arrays["amplitudes"][0])
    assert T.same(b3.arrays["amplitudes"], plain.arrays["echo_amplitudes"])                               # B3 / B4 without receive factors: ONE E3b result
    ratio = b4.arrays["echo_amplitudes"][0][ok] / b3.arrays["amplitudes"][0][ok]
    assert np.max(np.abs(ratio - math.sqrt(fr * 0.5))) < 1e-12                                            # |Gamma_eff| scales the amplitude (E2): sqrt(f_r PLF)
    assert b4.value("t1.rcs_effective_m2") == pytest.approx(fr * 0.5 * 1.0, rel=1e-12)                      # |Gamma|^2 f_r PLF sigma_ref with |Gamma| = 1, f_t = 1


def test_b4_reuses_the_b3_result_when_no_receive_factor_is_active():
    run = T.run_state(saw())
    assert run["B4"].arrays["echo_amplitudes"] is run["B3"].arrays["amplitudes"] and run["B4"].objects["echoes"] is run["B3"].objects["echoes"]


# ============================================================================== B5
def test_b5_cascade_and_power_relations_are_closed_forms():
    st = saw()
    b5 = one(st, "B5")
    rx = st.rx
    v_p, v_o = b5.arrays["port_voltage_phasor_v"], b5.arrays["output_voltage_phasor_v"]
    ok = np.isfinite(v_o)
    r_m = rx.matching_r_out_ohm or rx.reference_impedance_ohm
    g = math.sqrt(10.0 ** ((rx.lna_gain_db - rx.cable_loss_db) / 10.0) * r_m / rx.reference_impedance_ohm)
    assert np.max(np.abs(np.abs(v_o[ok]) / np.abs(v_p[ok]) - g)) < 1e-12 * g
    ph = np.angle(v_o[ok] / v_p[ok])                                                                        # the phase stage is a LAG: arg v_out = arg v_in - theta
    assert np.max(np.abs(np.angle(np.exp(1j * (ph + rx.phase_stage_rad))))) < 1e-12
    assert np.max(np.abs(b5.arrays["output_power_w"][ok] - np.abs(v_o[ok]) ** 2 / (2.0 * r_m))) < 1e-12 * np.nanmax(b5.arrays["output_power_w"])      # P = |v|^2 / (2 R)
    assert b5.value("total_gain_db") == pytest.approx(rx.lna_gain_db - rx.cable_loss_db, abs=1e-12)
    assert b5.value("total_insertion_phase_rad") == pytest.approx(rx.phase_stage_rad, abs=1e-12)
    assert b5.derived["noise_budget_status"].status == "NOT_EVALUATED"


def test_b5_noise_budget_is_johnson_nyquist():
    st = T.setp(saw(), [("rx.noise_enabled", True), ("rx.noise_bandwidth_hz", 500.0), ("rx.antenna_temperature_k", 250.0), ("rx.lna_noise_figure_db", 2.5), ("rx.matching_r_out_ohm", None)])
    b5 = one(st, "B5")
    t0 = 290.0
    g_lna, g_cab = 10.0 ** (st.rx.lna_gain_db / 10.0), 10.0 ** (-st.rx.cable_loss_db / 10.0)
    te_lna = t0 * (10.0 ** (2.5 / 10.0) - 1.0)
    te_cab = (1.0 - g_cab) / g_cab * 290.0                                                                  # a passive stage at 290 K: Te = (1 / G - 1) T_phys
    t_sys = 250.0 + te_lna + te_cab / g_lna                                                                 # the phase stage is passive with G = 1: Te = 0
    g_tot = g_lna * g_cab
    assert b5.value("system_noise_temperature_k") == pytest.approx(t_sys, rel=1e-12)
    assert b5.value("receiver_noise_temperature_k") == pytest.approx(te_lna + te_cab / g_lna, rel=1e-12)
    assert b5.value("input_noise_power_w") == pytest.approx(K_B * t_sys * 500.0, rel=1e-9)                   # k_B = 1.380649e-23 (exact SI): the engine constant agrees to 1e-9
    assert b5.value("output_noise_power_w") == pytest.approx(K_B * t_sys * 500.0 * g_tot, rel=1e-9)
    assert b5.value("noise_figure_db") == pytest.approx(10.0 * math.log10(1.0 + (te_lna + te_cab / g_lna) / 290.0), abs=1e-9)
    assert b5.derived["system_noise_temperature_k"].status == "MODEL" and b5.value("passive_stage_physical_temperature_k") == 290.0
    snr = b5.arrays["snr_rf_coherent_db"]
    ok = np.isfinite(snr)
    p_av = b5.arrays["coherent_available_power_w"]
    assert ok.any() and np.max(np.abs(snr[ok] - 10.0 * np.log10(p_av[ok] / (K_B * t_sys * 500.0)))) < 1e-9                    # SNR_RF = available coherent power / (k T_sys B) (Stage 4.3): a closed form


# ============================================================================== B6
def test_b6_the_i_q_line_is_at_minus_s_tau():
    st = T.short(T.preset("ref_sawtooth_iq_single_scaled_noif"), 20)
    st = T.setp(st, [("targets[t1].motion", "static"), ("targets[t1].range_m", 0.9), ("dsp.route", "none")])
    b6 = one(st, "B6")
    g, c = st.generator, st.propagation.c_mps
    s = g.bandwidth_hz / g.chirp_s
    tau = 2.0 * 0.9 / c
    spb = int(round((g.chirp_s + g.idle_s) * st.record.fs_hz))
    z = b6.arrays["z_v"]
    t0, t1 = int(round(0.0025 * st.record.fs_hz)), int(round(0.0100 * st.record.fs_hz))                   # the kept window of the reference scenario
    seg = z[spb * 5 + t0: spb * 5 + t1]
    assert np.isfinite(seg).all()
    n_fft = 4096
    spec = np.abs(np.fft.fftshift(np.fft.fft(seg * np.hanning(seg.size), n_fft)))
    f = np.fft.fftshift(np.fft.fftfreq(n_fft, 1.0 / st.record.fs_hz))
    res = st.record.fs_hz / seg.size                                                                       # the resolution cell 1 / T_window
    assert abs(f[np.argmax(spec)] - (-s * tau)) <= res                                                       # DERIVED: the line is -S tau; a window of T resolves 1 / T (zero padding does not improve it)
    assert -s * tau < 0 and f[np.argmax(spec)] < 0                                                           # up-chirp: the I/Q line is at a NEGATIVE frequency (project convention)
    th = b6.truth["beat_frequency_hz"][0][spb * 5 + t0: spb * 5 + t1]
    assert np.nanmax(np.abs(th + s * tau)) < 1e-3 * s * tau                                                  # the scene's own beat (truth side) is -S tau, to the retarded-time correction of order v / c


def test_b6_derived_channels_are_consistent_with_the_complex_signal():
    b6 = one(saw(), "B6")
    z = b6.arrays["z_v"]
    assert T.same(z, b6.arrays["i_v"] + 1j * b6.arrays["q_v"]) and T.same(b6.arrays["magnitude_v"], np.abs(z)) and T.same(b6.arrays["phase_rad"], np.angle(z))
    assert np.nanmax(np.abs(b6.arrays["phase_rad"])) <= math.pi                                              # WRAPPED, never unwrapped here
    assert np.nanmax(b6.arrays["phase_rad"]) <= math.pi and np.nanmin(b6.arrays["phase_rad"]) > -math.pi - 1e-15


def test_b6_the_real_mixer_is_the_in_phase_branch_bit_for_bit():
    st = T.short(T.preset("ref_sawtooth_iq_single_scaled_noif"), 20)
    st = T.setm(st, dsp__route="none")
    iq = one(st, "B6")
    real = one(T.setp(st, [("mixer.architecture", "real")]), "B6")
    assert T.same(real.arrays["if_v"], iq.arrays["i_v"])


def test_b6_total_output_resolves_a_sum_component_of_the_same_amplitude():
    st = T.setp(T.short(T.preset("ref_sawtooth_iq_single_scaled_noif"), 4), [("mixer.output", "total"), ("record.fs_hz", 40000.0), ("record.n_samples", 490 * 4), ("dsp.route", "none")])
    b6 = one(st, "B6")
    assert b6.status == "EVALUATED" and b6.derived["total_output_evaluated"].value is True
    s, d = b6.arrays["sum_component_i_v"], b6.arrays["difference_component_i_v"]
    ok = np.isfinite(s) & np.isfinite(d)
    ratio = math.sqrt(np.mean(s[ok] ** 2)) / math.sqrt(np.mean(d[ok] ** 2))
    assert abs(ratio - b6.value("sum_to_difference_ratio")) < 0.05                                           # EMPIRICAL: measured 0.9755 for rho = 1 (the product of two cosines has equal sum and difference amplitudes)
    assert np.max(np.abs((s + d - b6.arrays["i_v"])[ok])) <= 4 * EPS * np.max(np.abs(b6.arrays["i_v"][ok])) and b6.derived["total_output_evaluated"].status == "EVALUATED"
    off = one(T.setp(st, [("mixer.output", "difference")]), "B6")
    assert off.derived["total_output_evaluated"].value is False and "sum_component_i_v" not in off.arrays
    assert T.same(off.arrays["i_v"], d)


def test_b6_seeded_noise_is_reproducible_and_matches_its_expected_variance():
    st = T.setp(T.preset("ref_cw_iq_single_lab_noif"), [("mixer.noise_mode", "envelope"), ("mixer.noise_seed", 7), ("mixer.noise_additive_density_v2_hz", 4.0e-10),
                                                         ("mixer.noise_additive_band_hz", 19.0), ("dsp.route", "none")])
    a, b = one(st, "B6"), one(st, "B6")
    assert T.same(a.arrays["i_noise_v"], b.arrays["i_noise_v"]) and T.same(a.arrays["i_v"], b.arrays["i_v"])
    other = one(T.setm(st, mixer__noise_seed=8), "B6")
    assert not T.same(a.arrays["i_noise_v"], other.arrays["i_noise_v"]) and T.same(a.arrays["i_signal_v"], other.arrays["i_signal_v"])
    assert T.same(a.arrays["i_v"], a.arrays["i_signal_v"] + a.arrays["i_noise_v"])
    exp, got = a.arrays["noise_expected_difference_variance_v2"], a.arrays["noise_sample_variance_v2"]
    assert exp.size == got.size == 2 and np.all(np.abs(got / exp - 1.0) < 0.35)                              # statistical: 5 sigma of a variance estimate with N_eff >= 500: sigma_rel = sqrt(2 / N_eff) = 6.3 %
    assert a.derived["noise_status"].kind == "indicator" and "additive mixer noise realized" in a.derived["noise_status"].value
    assert a.derived["noise_bound_status"].status == "NOT_EVALUATED" and "NOT_CERTIFIED" in a.derived["noise_bound_status"].value
    assert not T.same(one(T.setm(st, mixer__noise_mode="off"), "B6").arrays["i_v"], a.arrays["i_v"])
    assert one(T.setm(st, mixer__noise_mode="off"), "B6").arrays.get("i_noise_v") is None


def test_b6_the_stage4_budget_is_realized_at_the_if_and_set_aside_when_not_requested():
    st = T.setp(T.preset("ref_cw_iq_single_lab_noif"), [("rx.noise_enabled", True), ("rx.noise_bandwidth_hz", 10.0), ("mixer.noise_mode", "envelope"), ("mixer.noise_stage4_budget", True),
                                                         ("mixer.noise_additive_density_v2_hz", 0.0), ("dsp.route", "none")])
    b6 = one(st, "B6")
    exp, got = b6.arrays["noise_expected_difference_variance_v2"], b6.arrays["noise_sample_variance_v2"]
    assert np.all(np.isfinite(exp)) and np.all(np.abs(got / exp - 1.0) < 0.35)                              # the same statistical band as above (measured 0.97 and 1.09)
    assert b6.derived["noise_bound_status"].status == "NOT_EVALUATED" and not any("SET ASIDE" in w for w in b6.warnings)
    aside = one(T.setp(st, [("mixer.noise_stage4_budget", False), ("mixer.noise_additive_density_v2_hz", 4.0e-10), ("mixer.noise_additive_band_hz", 10.0)]), "B6")
    assert any("SET ASIDE" in w for w in aside.warnings)                                                    # the declared budget is not realized, and the lab SAYS so


def test_b6_an_rf_rate_realization_of_the_budget_on_the_scaled_scene_is_seeded():
    st = T.setp(T.short(T.preset(T.SCALED_SAW), 4), [("dsp.route", "none"), ("record.fs_hz", 40000.0), ("record.n_samples", 490 * 4), ("rx.noise_enabled", True), ("rx.noise_bandwidth_hz", 2000.0),
                                                      ("mixer.noise_mode", "rf"), ("mixer.noise_stage4_budget", True), ("mixer.noise_additive_density_v2_hz", 0.0)])
    assert L.cost_class("B6", st) == "run"                                                                  # an RF-rate realization is class run by declaration
    a = C.ChainRunner().run(st, "B6", explicit=True, with_truth=False)
    assert a.status("B6") == "EVALUATED"
    b = C.ChainRunner().run(st, "B6", explicit=True, with_truth=False)
    assert T.same(a["B6"].arrays["i_noise_v"], b["B6"].arrays["i_noise_v"]) and a["B6"].derived["noise_mode"].value == "rf"
    assert float(np.nanstd(a["B6"].arrays["i_noise_v"])) > 0.0
    assert a["B6"].derived["noise_expected_status"].status == "MODEL"
    gone = C.ChainRunner().run(T.setm(st, mixer__noise_seed=99), "B6", explicit=True, with_truth=False)
    assert not T.same(a["B6"].arrays["i_noise_v"], gone["B6"].arrays["i_noise_v"])


# ============================================================================== B7 (E6 responses against scipy)
@pytest.fixture(scope="module")
def if_run():
    st = T.setp(T.short(T.preset(T.SCALED_SAW_IF), 40), [("dsp.route", "none"), ("if_chain.gain_v", 2.0)])
    return st, C.ChainRunner().run(st, "B7", explicit=True, with_truth=False)["B7"]


def test_b7_frequency_response_is_the_butterworth_closed_form(if_run):
    st, b7 = if_run
    f = b7.arrays["response_freq_hz"]
    wc = 2.0 * np.pi * st.if_chain.lpf_fc_hz
    b, a = sps.butter(st.if_chain.lpf_order, wc, analog=True)
    _, h = sps.freqs(b, a, worN=2.0 * np.pi * f)
    h = 2.0 * h
    assert np.max(np.abs(b7.arrays["response_mag_db"] - 20.0 * np.log10(np.abs(h)))) < 1e-9                                     # both analytic: float64 rounding of a rational function
    assert np.max(np.abs(b7.arrays["response_phase_rad"] - np.unwrap(np.angle(h)))) < 1e-9
    w = 2.0 * np.pi * f
    gd = math.sqrt(2.0) * wc * (wc ** 2 + w ** 2) / (wc ** 4 + w ** 4)                                                         # -d arg H / d omega of the second-order Butterworth (closed form)
    assert np.max(np.abs(b7.arrays["response_group_delay_s"] - gd)) < 1e-9 * gd.max()
    assert b7.arrays["response_group_delay_s"][0] == pytest.approx(math.sqrt(2.0) / wc, rel=1e-6)


def test_b7_impulse_and_step_responses_equal_scipy(if_run):
    st, b7 = if_run
    t = b7.arrays["response_t_s"]
    wc = 2.0 * np.pi * st.if_chain.lpf_fc_hz
    b, a = sps.butter(2, wc, analog=True)
    _, h = sps.impulse((2.0 * b, a), T=t)
    _, y = sps.step((2.0 * b, a), T=t)
    assert np.max(np.abs(b7.arrays["impulse_response_per_s"] - h)) < 1e-6 * np.max(np.abs(h))                              # scipy integrates the state space by an exact matrix exponential: agreement to ~1e-9 relative
    assert np.max(np.abs(b7.arrays["step_response"] - y)) < 1e-6 * 2.0                                                      # the chain includes G_v = 2
    assert b7.value("dc_gain") == pytest.approx(2.0, rel=1e-9) and b7.value("dirac_weight") == 0.0
    assert b7.value("centroid_s") == pytest.approx(math.sqrt(2.0) / wc, rel=1e-6)


def test_b7_an_ac_coupled_chain_has_no_dc_gain():
    st = T.setp(T.short(T.preset(T.SCALED_SAW_IF), 40), [("dsp.route", "none"), ("if_chain.hpf_enabled", True), ("if_chain.hpf_fc_hz", 10.0), ("if_chain.hpf_order", 1), ("if_chain.output_tolerance_v", 20.0)])
    b7 = one(st, "B7")
    assert abs(b7.value("dc_gain")) < 1e-9 and b7.value("dc_blocked") is True and math.isnan(b7.value("centroid_s"))
    wc = 2.0 * np.pi * 10.0
    b, a = sps.butter(1, wc, btype="highpass", analog=True)
    _, h = sps.freqs(b, a, worN=2.0 * np.pi * b7.arrays["response_freq_hz"])
    lp = sps.freqs(*sps.butter(2, 2.0 * np.pi * 3000.0, analog=True), worN=2.0 * np.pi * b7.arrays["response_freq_hz"])[1]
    assert np.max(np.abs(b7.arrays["response_mag_db"] - 20.0 * np.log10(np.abs(h * lp)))) < 1e-9
    assert b7.value("dirac_weight") == 0.0                                                                                      # a strictly proper low-pass in the cascade: no delta at t = 0 (G_v prod D_k)


def test_b7_the_in_band_beat_passes_with_the_first_order_hold_gain():
    st = T.setp(T.short(T.preset(T.SCALED_SAW_IF), 40), [("dsp.route", "none")])
    b7 = one(st, "B7")
    zi = b7.arrays["input_i_v"] + 1j * b7.arrays["input_q_v"]
    zo = b7.arrays["output_z_v"]
    ok = np.isfinite(zo) & ~b7.arrays["warm_up"] & ~b7.arrays["masked"]
    fb = 720.0
    h = 1.0 / math.sqrt(1.0 + (fb / 3000.0) ** 4)
    pred = h * float(np.sinc(fb / st.record.fs_hz)) ** 2                                                                       # |H(f_b)| sinc^2(f_b / f_grid): the PB5-01 relation of the accepted propagator
    got = float(np.median(np.abs(zo[ok]) / np.abs(zi[ok])))
    assert abs(got - pred) < 0.01 * pred                                                                                       # EMPIRICAL: measured 0.9698 vs 0.9720 (0.2 %); the engine states image terms of ~1 % at oversample = 1
    assert any("sinc^2" in w for w in b7.warnings)


def test_b7_the_beat_is_estimated_from_the_filtered_samples_and_compared_afterwards():
    st = T.setp(T.short(T.preset(T.SCALED_SAW_IF), 40), [("dsp.route", "none"), ("targets[t1].motion", "static"), ("targets[t1].range_m", 0.9)])
    b7 = one(st, "B7")
    s = st.generator.bandwidth_hz / st.generator.chirp_s
    assert abs(b7.value("beat_estimate_hz") + s * 2.0 * 0.9 / st.propagation.c_mps) <= b7.value("beat_resolution_hz")        # DERIVED: one resolution cell 1 / T_window
    assert b7.derived["beat_estimate_hz"].kind == "estimate" and b7.derived["beat_theory_window_mean_hz"].kind == "ground_truth"
    th = b7.truth["theory_beat_hz"][0]
    tl = np.mod(b7.arrays["t_dense_s"], st.generator.chirp_s + st.generator.idle_s)
    inside = np.isfinite(th) & (tl > 2.0 * 0.9 / st.propagation.c_mps + 1e-4) & (tl < st.generator.chirp_s - 1e-4)
    assert inside.sum() > 1000 and np.max(np.abs(th[inside] + s * 2.0 * 0.9 / st.propagation.c_mps)) < 1e-6          # the scene's own beat on the interior of the ramp is -S tau (the first tau of a ramp sees the previous segment)
    assert b7.derived["beat_theory_window_mean_hz"].status == "EVALUATED" and len(b7.value("beat_theory_window_mean_hz")) == 1


# ============================================================================== B8 (uniform quantizer)
@pytest.fixture(scope="module")
def adc_run():
    st = T.setp(T.short(T.preset(T.SCALED_SAW_IF), 40), [("dsp.route", "none")])
    return st, C.ChainRunner().run(st, "B8", explicit=True, with_truth=False)["B8"]


def test_b8_codes_levels_and_errors_are_the_uniform_quantizer(adc_run):
    st, b8 = adc_run
    a = st.adc
    delta = 2.0 * a.v_ref_v / 2 ** a.n_bits
    for ch in ("i", "q"):
        x = b8.arrays[f"{ch}_x_v"]
        codes = np.clip(np.floor(x / delta + 0.5), -(2 ** (a.n_bits - 1)), 2 ** (a.n_bits - 1) - 1).astype(np.int64)
        assert np.array_equal(b8.arrays[f"{ch}_codes"], codes)
        assert T.same(b8.arrays[f"{ch}_level_v"], codes * delta)
        ns = ~b8.arrays[f"{ch}_saturated"]
        assert np.max(np.abs(b8.arrays[f"{ch}_error_v"][ns])) <= delta / 2.0 * (1.0 + 4 * EPS)                                  # |e| <= Delta / 2 inside the no-overload range (exact, to the rounding of v / Delta)
        assert b8.value(f"{ch}_step_v") == delta and b8.value(f"{ch}_full_scale_v") == 2.0 * a.v_ref_v
        assert b8.value(f"{ch}_uniform_noise_power_v2") == pytest.approx(delta ** 2 / 12.0, rel=1e-14)
        assert b8.value(f"{ch}_full_scale_sine_sqnr_db") == pytest.approx(10.0 * math.log10(1.5) + 20.0 * a.n_bits * math.log10(2.0), abs=1e-12)
    assert b8.derived["i_uniform_noise_power_v2"].status == "MODEL" and b8.derived["i_sqnr_sine_model_db"].status == "MODEL"


def test_b8_snr_enob_and_the_saturation_flags_are_closed_forms(adc_run):
    st, b8 = adc_run
    delta = 2.0 * st.adc.v_ref_v / 2 ** st.adc.n_bits
    x, e = b8.arrays["i_x_v"], b8.arrays["i_error_v"]
    meas = 10.0 * math.log10(np.mean(x ** 2) / np.mean(e ** 2))
    assert b8.value("i_sqnr_measured_db") == pytest.approx(meas, abs=1e-9)
    assert b8.value("i_enob_from_measured_sqnr") == pytest.approx((meas - 1.76) / 6.02, abs=0.01)                          # the engine's constants 1.7609 / 6.0206 differ from 1.76 / 6.02 by < 0.01 ENOB
    peak = b8.value("i_level_peak_v")
    assert peak == float(np.max(np.abs(b8.arrays["i_level_v"]))) and b8.value("i_sqnr_sine_model_db") == pytest.approx(10.0 * math.log10((peak ** 2 / 2.0) / (delta ** 2 / 12.0)), abs=1e-9)
    assert b8.value("i_n_saturated") == int(b8.arrays["i_saturated"].sum()) == 0
    assert b8.derived["i_enob_from_measured_sqnr"].status == "MODEL" and "CONDITIONAL" in b8.derived["i_enob_from_measured_sqnr"].note


def test_b8_saturation_is_flagged_not_hidden():
    st = T.setp(T.short(T.preset(T.SCALED_SAW), 40), [("dsp.route", "none"), ("adc.v_ref_v", 0.01)])                           # a full scale far below the signal
    b8 = one(st, "B8")
    n = b8.value("i_n_saturated")
    assert n > 0 and n == int(b8.arrays["i_saturated"].sum()) and b8.value("n_saturated_record") >= n
    assert np.max(b8.arrays["i_codes"]) == 2 ** (st.adc.n_bits - 1) - 1 and np.min(b8.arrays["i_codes"]) == -(2 ** (st.adc.n_bits - 1))
    assert b8.derived["input_certified"].value is False


def test_b8_impairments_equal_a_direct_convert_iq_with_hand_built_specs():
    st = T.setp(T.short(T.preset(T.SCALED_SAW), 30), [("dsp.route", "none"), ("adc.gain_error", 0.01), ("adc.offset_v", 0.002), ("adc.dither_amplitude_lsb", 0.5), ("adc.impairment_seed", 7)])
    run = C.ChainRunner().run(st, "B8", explicit=True, with_truth=False)
    b6, b8 = run["B6"], run["B8"]
    z = b6.objects["r5"]
    xi, xq = (np.where(np.isfinite(a), a, 0.0) for a in (z.i_v, z.q_v))
    imp = ean.Impairments(ean.JitterSpec(), ean.ApertureSpec(), ean.GainOffsetSpec(0.01, 0.002), ean.DitherSpec("tpdf", 0.5, False, seed=7))
    out = ean.convert_iq(xi, xq, T.d_grid(st)[1], eadc.ADCConfig(12, 2.0, "bipolar"), None, imp, None, clock="common")
    assert T.same(b8.arrays["i_codes"], out.i.codes) and T.same(b8.arrays["q_codes"], out.q.codes) and T.same(b8.arrays["i_dither_v"], out.i.dither_v)
    assert b8.value("i_active_impairments") == ("gain_offset", "dither") and b8.derived["i_active_impairments"].kind == "indicator"
    clean = one(T.setp(st, [("adc.gain_error", 0.0), ("adc.offset_v", 0.0), ("adc.dither_amplitude_lsb", 0.0)]), "B8")
    assert not T.same(clean.arrays["i_codes"], b8.arrays["i_codes"]) and clean.value("i_active_impairments") == ()


def test_b8_the_digitalized_record_is_the_levels_and_nothing_else(adc_run):
    st, b8 = adc_run
    rec = b8.objects["record"]
    assert T.same(rec.samples, b8.arrays["i_level_v"] + 1j * b8.arrays["q_level_v"]) and b8.arrays["record_samples"] is not None
    assert rec.input_certified is False and b8.derived["input_certified"].value is False and "x_ref_v" not in b8.arrays
    assert b8.derived["nyquist_status"].status == "NOT_EVALUATED"


def test_b8_aliasing_is_flagged_as_not_evaluated_with_the_engine_text():
    st = T.setp(T.short(T.preset(T.SCALED_SAW), 40), [("dsp.route", "none"), ("record.fs_hz", 4000.0), ("record.n_samples", 49 * 30)])        # T_rep f_s = 49 samples; f_b = 720 Hz < f_s / 2 = 2000 Hz
    st2 = T.setp(st, [("targets[t1].range_m", 2.9)])                                                                                          # f_b = S 2 R / c = 2320 Hz > f_s / 2
    b8 = one(st2, "B8")
    assert any("ALIASING" in r.text and r.parameter == "N-ADC-ALIAS" and r.status == "NOT_EVALUATED" for r in b8.reasons)
    assert b8.derived["nominal_beat_max_hz"].value > st2.record.fs_hz / 2.0
    assert not any(r.parameter == "N-ADC-ALIAS" for r in one(st, "B8").reasons)


# ============================================================================== B9
def test_b9_oscillation_estimate_next_to_the_truth():
    run = T.run_preset(T.SCALED_SAW_IF)
    b9 = run["B9"]
    f, amp = b9.value("disp.fit_f_hz"), b9.value("disp.fit_amplitude_m")
    t_ = run.state.targets.targets[0]
    assert abs(f - t_.osc_frequency_hz) <= 1.0 / (run.state.record.n_samples / run.state.record.fs_hz)                       # DERIVED: within the resolution 1 / T_obs
    assert abs(amp / t_.osc_amplitude_m - 1.0) < 0.03                                                                        # EMPIRICAL: measured 1.2 % (the filtered, quantized record, 5 periods)
    assert b9.derived["disp.fit_f_hz"].kind == "estimate" and b9.derived["disp.fit_f_hz"].status == "EVALUATED"
    for k in ("crb_std_f_hz", "crb_std_amplitude_m"):
        assert b9.derived[f"disp.{k}"].status == "MODEL"
    assert set(b9.truth) >= {"displacement_m"} and not any("truth" in k for k in b9.arrays)
    disp = b9.arrays["disp.displacement_m"]
    assert disp.shape == b9.arrays["disp.displacement_t_s"].shape and np.nanmax(np.abs(disp - np.nanmean(disp))) < 2.0 * t_.osc_amplitude_m


def test_b9_cw_displacement_and_sidebands_recover_the_laboratory_oscillation():
    run = T.run_preset("ref_cw_iq_single_lab_noif")
    b9 = run["B9"]
    assert b9.status == "EVALUATED" and {"disp", "side"} == set(b9.objects["dsp"])
    assert abs(b9.value("disp.fit_f_hz") - 0.2) < 1e-4 and abs(b9.value("disp.fit_amplitude_m") / 3.0e-3 - 1.0) < 1.0e-4         # EMPIRICAL: measured 1e-7 Hz and 3.5e-6 relative on this noise-free ideal-ADC record
    x_r = b9.derived["side.sidebands.x_r_m"].value
    assert abs(x_r / 3.0e-3 - 1.0) < 5.0e-3                                                                                  # EMPIRICAL: measured 1.2e-3 (a Jacobi-Anger fit of the lines)


def test_b9_the_record_spectrum_line_is_at_the_beat():
    run = T.run_preset(T.SCALED_SAW_IF)
    b9 = run["B9"]
    f, a = b9.arrays["record_spectrum_freq_hz"], b9.arrays["record_spectrum_amplitude_v"]
    s, tau = 4000.0 / 0.01, 2.0 * 0.9 / 1000.0
    dev = 2.0 * 0.03 * s / 1000.0                                                                                              # the oscillation moves the beat by S 2 x_r / c = 24 Hz
    assert abs(f[np.argmax(a)] - (-s * tau)) <= dev                                                                            # DERIVED: the peak stays within the beat excursion
    assert b9.derived["record_spectrum_resolution_hz"].value == pytest.approx(run.state.record.fs_hz / run.state.record.n_samples, rel=1e-12)


def test_b9_range_doppler_peak_of_a_constant_velocity_target():
    st = T.short(T.preset(T.SCALED_SAW), 40)
    st = T.setp(st, [("targets[t1].motion", "constant_velocity"), ("targets[t1].range_m", 0.6), ("targets[t1].velocity_mps", 0.3), ("dsp.route", "range_doppler")])
    b9 = one(st, "B9")
    assert b9.status == "EVALUATED"
    cell, vres = b9.value("range_doppler.range_resolution_m"), b9.value("range_doppler.velocity_resolution_mps")
    r_peak, v_peak = float(b9.arrays["range_doppler.peak_range_m"][0]), float(b9.arrays["range_doppler.peak_velocity_mps"][0])
    t_obs = st.record.n_samples / st.record.fs_hz
    r_mid = 0.6 + 0.3 * 0.5 * t_obs
    assert abs(r_peak - r_mid) <= cell and abs(v_peak - 0.3) <= vres                                                           # DERIVED: one resolution cell (range migration 0.15 m < one cell 0.167 m)
    assert cell == pytest.approx(st.propagation.c_mps / (2.0 * 4.0e5 * 0.0075), rel=1e-9)                                    # c / (2 S t_fast)
    assert b9.arrays["range_doppler.map_magnitude_v"].shape == (b9.arrays["range_doppler.map_velocity_mps"].size, b9.arrays["range_doppler.map_range_m"].size)
    assert b9.derived["range_doppler.input_certified"].value is False


def test_b9_sfcw_profile_peaks_at_the_target_range():
    st = T.setp(T.short(T.preset("ref_sfcw_iq_single_scaled_noif"), 10), [("dsp.route", "sfcw_profile"), ("targets[t1].motion", "static"), ("targets[t1].range_m", 0.5)])
    b9 = one(st, "B9")
    rg, pm = b9.arrays["sfcw_profile.sfcw_range_m"], b9.arrays["sfcw_profile.sfcw_profile_magnitude_v"]
    cell = st.propagation.c_mps / (2.0 * st.generator.sfcw_n_steps * st.generator.sfcw_step_hz)
    assert abs(rg[np.argmax(pm)] - 0.5) <= cell and b9.value("sfcw_profile.sfcw_resolution_cell_m") == pytest.approx(cell, rel=1e-9)
    assert b9.value("sfcw_profile.sfcw_unambiguous_range_m") == pytest.approx(st.propagation.c_mps / (2.0 * st.generator.sfcw_step_hz), rel=1e-9)


def test_b9_range_time_map_follows_the_oscillating_target():
    st = T.preset(T.SCALED_SAW)
    st = T.setm(st, dsp__route="range_time")
    b9 = one(st, "B9")
    assert b9.status == "EVALUATED" and "range_time.track_range_m" in b9.arrays
    r = b9.arrays["range_time.track_range_m"]
    cell = b9.value("range_time.range_resolution_m")
    t_ = st.targets.targets[0]
    assert np.nanmax(np.abs(r - t_.range_m)) <= cell                                                                         # the track stays within one range cell of the mean range (excursion 3 cm << cell)
    assert b9.arrays["range_time.map_magnitude_v"].shape[0] == b9.arrays["range_time.map_time_s"].size


def test_b9_stft_ridge_and_the_helper_views_consume_the_record_only():
    st = T.short(T.preset(T.SCALED_SAW), 40)
    st = T.setp(st, [("dsp.route", "stft_ridge"), ("dsp.stft_segment_length", 128), ("dsp.stft_hop", 64)])
    run = C.ChainRunner().run(st, "B9", explicit=True, with_truth=False)
    b9 = run["B9"]
    assert b9.status == "EVALUATED" and "stft_ridge.ridge_freq_hz" in b9.arrays
    rec = run["B8"].objects["record"]
    v = C.stft_view(rec, 64, 32)
    assert v.values.shape == (v.freq_hz.size, v.time_s.size) or v.values.shape == (v.time_s.size, v.freq_hz.size)
    sp = C.record_spectrum(rec, "hann")
    assert sp["freq_hz"].size == rec.samples.size and sp["resolution_hz"] == pytest.approx(rec.fs / rec.samples.size, rel=1e-12)
    with pytest.raises(L.LabRefusal):
        C.cfar_view(b9, "range_doppler", (8, 8), (2, 2), 1e-4)


def test_b9_cfar_view_refuses_a_noise_free_dynamic_range_by_name_and_runs_when_raised_knowingly():
    st = T.setp(T.short(T.preset("ref_triangle_iq_single_scaled_noif"), 20), [("dsp.route", "range_doppler")])
    run = C.ChainRunner().run(st, "B9", explicit=True, with_truth=False)
    with pytest.raises(L.LabRefusal) as ei:                                                                                      # a noise-free Stage 7 record: the training sums are dominated by the strong cell
        C.cfar_view(run["B9"], "range_doppler", (6, 6), (1, 1), 1.0e-3)
    assert ei.value.parameter == "sum_rtol"
    det = C.cfar_view(run["B9"], "range_doppler", (6, 6), (1, 1), 1.0e-3, sum_rtol=0.2)                                         # raised knowingly (the measured worst case is 7.1e-2)
    assert det.status == "EVALUATED" and det.pfa == 1.0e-3 and det.pfa_design_status == "NOT_EVALUATED"                         # no declared noise-only region: the design P_fa is NOT_EVALUATED (engine text)
    assert det.detections.shape == run["B9"].arrays["range_doppler.map_magnitude_v"].shape
    with pytest.raises(L.LabRefusal) as ei:
        C.cfar_view(run["B9"], "range_doppler", (6, 6), (1, 1), 2.0)
    assert ei.value.parameter


def test_b9_every_route_of_the_lab_runs_or_is_refused_by_name():
    base = T.short(T.preset(T.SCALED_SAW), 40)
    for route in ("fmcw_displacement", "range_time", "range_doppler", "stft_ridge", "iq_identifiability"):
        run = C.ChainRunner().run(T.setm(base, dsp__route=route), "B9", explicit=True, with_truth=False)
        b9 = run["B9"]
        assert b9.status in ("EVALUATED", "REFUSED") and (b9.status == "EVALUATED" or all(r.parameter for r in b9.reasons if r.status == "REFUSED")), (route, b9.reasons)
    run = C.ChainRunner().run(T.setm(base, dsp__route="cw_displacement"), "B9", explicit=True, with_truth=False)
    assert run.status("B9") == "REFUSED" and run["B9"].reasons[0].parameter == "dsp.route"                                    # L-ROUTE-WAVEFORM: the lab rule, no engine call
    assert run.status("B8") == "EVALUATED"
