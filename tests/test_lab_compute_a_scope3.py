"""A1a_compute -- scope 3 (propagation): the three plots and the derived quantities against INDEPENDENT oracles: the round-trip delay 2R/c and the exact constant-velocity law
tau = 2 R(t) / (c + v), the echo phase -4 pi R / lambda, the frequency offset -S tau + f_D (with the reset jump of about B and the sign of a receding target), the range equation
(Q_t = EIRP / (4 pi R^2), Q_b = EIRP sigma / ((4 pi)^2 R^4)) in closed form, the Stage 3 phasor identity of the delayed copies (an independent motion_scene.simulate), and the
oscillating 0.2 Hz case. Tolerances are DERIVED (stated) or EMPIRICAL (measured value stated). SYNTHETIC."""
import math

import numpy as np
import pytest

import test_lab_chain_common as T
import test_lab_compute_a_common as K
from fmcwsim import lab_core as L
from fmcwsim import motion_scene as ems

EPS = float(np.finfo(float).eps)
C = K.C0
FOUR_PI = 4.0 * math.pi


def sets(state, items):
    return L.set_fields(state, dict(items))


def static(base=None, r=1.5, **kv):
    items = {"targets[t1].motion": "static", "targets[t1].range_m": r}
    items.update(kv)
    return sets(base if base is not None else K.lab(), items)


def moving(base=None, r=1.5, v=1.0, **kv):
    items = {"targets[t1].motion": "constant_velocity", "targets[t1].range_m": r, "targets[t1].velocity_mps": v}
    items.update(kv)
    return sets(base if base is not None else K.lab(), items)


def eirp_of(state):
    t = state.tx
    g = 10.0 ** (t.gain_db / 20.0)
    p_t = (g * t.a_in_v) ** 2 / (2.0 * t.r_load_ohm)
    return t.antenna_efficiency * 10.0 ** (t.antenna_directivity_dbi / 10.0) * p_t if t.chain_declared else t.a_in_v ** 2 / (2.0 * 50.0)


def slope(state):
    return state.generator.bandwidth_hz / state.generator.chirp_s


# ============================================================================== derived quantities
def test_derived_global_closed_forms_of_the_default_oscillating_scene():
    st = K.lab()
    d = K.A.derived_quantities("scope3_propagation", st)
    g, t = st.generator, st.targets.targets[0]
    c = st.propagation.c_mps
    lam = c / g.f0_hz
    v_pk = 2.0 * math.pi * t.osc_frequency_hz * t.osc_amplitude_m                                  # the peak speed of R(t) = R0 + x_r sin(2 pi f_m t + phi_m)
    r_lo, r_hi = t.range_m - t.osc_amplitude_m, t.range_m + t.osc_amplitude_m
    exp = {"lam": (lam, "m"), "v_peak": (v_pk, "m/s"), "f_d_peak": (2.0 * v_pk / lam, "Hz"), "tau_min": (2.0 * r_lo / c, "s"), "tau_max": (2.0 * r_hi / c, "s"),
           "beat_static_min": (2.0 * slope(st) * r_lo / c, "Hz"), "beat_static_max": (2.0 * slope(st) * r_hi / c, "Hz"), "r_period": (c * g.chirp_s / 2.0, "m"), "eirp": (eirp_of(st), "W")}
    for k, (v, u) in exp.items():
        assert d[k].value == pytest.approx(v, rel=1e-12), k
        assert d[k].unit == u and d[k].status == "EVALUATED", k
    assert set(K.A.S3_DERIVED_KEYS) <= set(d)
    assert d["f_d_peak"].value == pytest.approx(0.054, abs=5e-4) and 2.0 * slope(st) * 1.5 / c == pytest.approx(252.67, abs=5e-3)    # the numbers of the text: 0.054 Hz and 252.67 Hz
    assert d["r_far_field"].status == "NOT_EVALUATED" and "no transmit pattern" in d["r_far_field"].note


def test_derived_cw_has_no_slope_no_repetition():
    d = K.A.derived_quantities("scope3_propagation", K.preset("ref_cw_iq_single_lab_noif"))
    for k in ("beat_static_min", "beat_static_max", "r_period"):
        assert d[k].status == "NOT_EVALUATED" and d[k].value is None, k
    assert d["lam"].value == pytest.approx(C / 2.4e9, rel=1e-12)


def test_derived_per_target_values_of_a_static_target():
    st = static(r=1.5, **{"targets[t1].reflection_mag": 0.5, "targets[t1].reflection_phase_rad": 0.0, "targets[t1].rcs_m2": 2.0})
    d = K.A.derived_quantities("scope3_propagation", st)
    R, c = 1.5, st.propagation.c_mps
    tau = 2.0 * R / c
    assert d["t1.delay_s"].value == pytest.approx(tau, rel=1e-12) and d["t1.delay_s"].unit == "s"
    assert d["t1.reflection_range_m"].value == pytest.approx(R, rel=1e-12) and d["t1.round_trip_check_m"].value == pytest.approx(c * tau / 2.0, rel=1e-12)
    eirp = eirp_of(st)
    qt = eirp / (FOUR_PI * R ** 2)
    sigma = 0.5 ** 2 * 2.0                                                                          # sigma = |Gamma|^2 sigma_ref
    qb = eirp * sigma / (FOUR_PI ** 2 * R ** 4)
    assert d["t1.power_density_target_w_m2"].value == pytest.approx(qt, rel=1e-12) and d["t1.power_density_target_w_m2"].unit == "W/m^2"
    assert d["t1.power_density_radar_w_m2"].value == pytest.approx(qb, rel=1e-12)
    assert d["t1.amplitude_wm"].value == pytest.approx(math.sqrt(2.0 * qb), rel=1e-12) and d["t1.amplitude_wm"].unit == "W^0.5/m"
    assert d["t1.echo_minus_tx_hz"].value == pytest.approx(-2.0 * slope(st) * R / c, abs=1e-5)       # -S tau (DERIVED: ulp of 2.4e9 Hz differences ~ 5e-7 Hz)
    assert d["t1.doppler_hz"].value == 0.0 and d["t1.doppler_hz"].kind == "ground_truth" and d["t1.delay_offset_hz"].value == d["t1.echo_minus_tx_hz"].value
    assert d["t1.spreading_loss_one_way_db"].value == pytest.approx(20.0 * math.log10(R), abs=1e-12) and d["t1.spreading_loss_echo_db"].value == pytest.approx(40.0 * math.log10(R), abs=1e-12)
    assert d["t_probe"].value == pytest.approx(0.01, rel=1e-15) and d["lam_probe"].value == pytest.approx(c / d["f_tx_probe"].value, rel=1e-12)       # mid-ramp: f = 2.4 GHz


def test_first_target_quantities_are_the_range_equation_at_its_mean_range():
    st = K.lab()
    t = st.targets.targets[0]
    d = K.A.derived_quantities("scope3_propagation", st)
    eirp = eirp_of(st)
    R = t.range_m
    sigma = t.reflection_mag ** 2 * t.rcs_m2
    qt, qb = eirp / (FOUR_PI * R ** 2), eirp * sigma / (FOUR_PI ** 2 * R ** 4)
    assert d["r_first"].value == R and d["r_first"].unit == "m" and d["r_first"].kind == "parameter"
    assert d["q_t_first"].value == pytest.approx(qt, rel=1e-12) and d["q_t_first"].unit == "W/m^2"
    assert d["q_b_first"].value == pytest.approx(qb, rel=1e-12) and d["a_b_first"].value == pytest.approx(math.sqrt(2.0 * qb), rel=1e-12) and d["a_b_first"].unit == "W^0.5/m"
    assert d["q_t_first"].value == pytest.approx(5.081e-2, rel=1e-3)                                               # Q_t(1.5 m) = EIRP / (4 pi R^2): the NB-B2 number
    lam = st.propagation.c_mps / st.generator.f0_hz
    tau = 2.0 * R / st.propagation.c_mps
    ref = (2.0 * math.pi * st.generator.f0_hz * tau) % (2.0 * math.pi)                                              # the CW phase lag at f_min, mod 2 pi
    assert d["phase_cw_first"].value == pytest.approx(ref, abs=1e-6) and d["phase_cw_first"].unit == "rad"           # DERIVED: |2 pi f tau| = 150 rad: the reduction mod 2 pi loses ~ 150 eps
    assert 4.0 * math.pi * R / lam == pytest.approx(2.0 * math.pi * st.generator.f0_hz * tau, rel=1e-12)
    none = K.A.derived_quantities("scope3_propagation", sets(K.lab(), {"targets[t1].enabled": False}))
    assert all(v.value is None for v in none.values())


def test_spreading_doubling_the_range_costs_6_and_12_db_counted_once_each():
    a = K.A.derived_quantities("scope3_propagation", static(r=1.5))
    b = K.A.derived_quantities("scope3_propagation", static(r=3.0))
    assert b["t1.spreading_loss_one_way_db"].value - a["t1.spreading_loss_one_way_db"].value == pytest.approx(20.0 * math.log10(2.0), abs=1e-9)      # 6.0206 dB
    assert b["t1.spreading_loss_echo_db"].value - a["t1.spreading_loss_echo_db"].value == pytest.approx(40.0 * math.log10(2.0), abs=1e-9)           # 12.0412 dB
    assert a["t1.power_density_target_w_m2"].value / b["t1.power_density_target_w_m2"].value == pytest.approx(4.0, rel=1e-12)
    assert a["t1.power_density_radar_w_m2"].value / b["t1.power_density_radar_w_m2"].value == pytest.approx(16.0, rel=1e-12)
    assert b["t1.delay_s"].value / a["t1.delay_s"].value == pytest.approx(2.0, rel=1e-12) and b["t1.echo_minus_tx_hz"].value / a["t1.echo_minus_tx_hz"].value == pytest.approx(2.0, rel=1e-9)


def test_constant_velocity_delay_is_the_exact_retarded_time_law_and_the_sign_of_a_receding_target():
    st = moving(r=1.5, v=1.0, **{"targets[t1].reflection_phase_rad": 0.0})
    c = st.propagation.c_mps
    d = K.A.derived_quantities("scope3_propagation", st, None, {"t_probe_s": 0.01})
    tp, R0, v = 0.01, 1.5, 1.0
    tau = 2.0 * (R0 + v * tp) / (c + v)                                                              # exact for a straight trajectory; R(t) at the reception instant
    assert d["t1.delay_s"].value == pytest.approx(tau, rel=1e-12) and d["t_probe"].value == tp
    t_r = (c * tp - R0) / (c + v)                                                                      # instant of reflection
    assert d["t1.reflection_range_m"].value == pytest.approx(R0 + v * t_r, rel=1e-12)
    assert d["t1.round_trip_check_m"].value == pytest.approx(c * tau / 2.0, rel=1e-12)                 # the delay counted ONCE
    f_tx = d["f_tx_probe"].value
    dop = -2.0 * v / (c + v) * (f_tx)                                                                  # exact: (kappa - 1) f_TX(t_tx), with the f_TX of the instant of transmission
    f_tx_tx = st.generator.f0_hz + slope(st) * (tp - tau)                                              # f(t - tau) on the first ramp
    assert d["t1.doppler_hz"].value == pytest.approx(-2.0 * v / (c + v) * f_tx_tx, rel=1e-9) and d["t1.doppler_hz"].value < 0.0     # receding (v > 0) lowers the frequency
    assert abs(d["t1.doppler_hz"].value - dop) < 1e-3 * abs(dop)                                       # f_TX(t) vs f_TX(t - tau) differ by S tau = 253 Hz of 2.4e9: 1e-7 relative
    assert d["t1.delay_offset_hz"].value == pytest.approx(-slope(st) * tau, abs=1e-4)                  # the delay part is -S tau
    first_order = -2.0 * v / (c / f_tx_tx)                                                              # -2 v / lambda
    assert abs(d["t1.doppler_hz"].value / first_order - 1.0) < 2.0 * v / c                             # the first-order formula is accurate to the order of v / c


def test_echo_phase_is_minus_four_pi_r_over_lambda_for_cw_and_includes_arg_gamma_with_its_sign():
    st = sets(K.preset("ref_cw_iq_single_lab_noif"), {"targets[t1].motion": "static", "targets[t1].range_m": 1.5, "targets[t1].reflection_phase_rad": 0.0})
    d = K.A.derived_quantities("scope3_propagation", st, None, {"t_probe_s": 0.001})
    lam = st.propagation.c_mps / st.generator.f0_hz
    lag = 4.0 * math.pi * 1.5 / lam                                                                    # L = 2 pi f tau = 4 pi R / lambda
    assert d["t1.phase_lag_rad"].value == pytest.approx(lag, rel=1e-12) and d["t1.phase_lag_rad"].unit == "rad"
    assert d["t1.echo_phase_wrapped_rad"].value == pytest.approx(float(np.angle(np.exp(-1j * lag))), abs=1e-9)        # DERIVED: |L| = 151 rad: wrapping loses ~ 151 eps
    st2 = sets(st, {"targets[t1].reflection_phase_rad": 0.9})
    d2 = K.A.derived_quantities("scope3_propagation", st2, None, {"t_probe_s": 0.001})
    assert d2["t1.phase_lag_rad"].value == pytest.approx(lag - 0.9, rel=1e-12)                       # phase_lag = psi - arg Gamma (Stage 3)
    st3 = sets(st, {"targets[t1].range_m": 1.5 + lam / 2.0})                                          # a half wavelength more range adds 2 pi
    d3 = K.A.derived_quantities("scope3_propagation", st3, None, {"t_probe_s": 0.001})
    assert d3["t1.phase_lag_rad"].value - d["t1.phase_lag_rad"].value == pytest.approx(2.0 * math.pi, abs=1e-9)


def test_oscillating_target_derived_are_flagged_conditional_and_say_why():
    d = K.A.derived_quantities("scope3_propagation", K.lab())
    assert d["t1.phase_lag_rad"].status == "DERIVED_CONDITIONAL" and "NOT_EVALUATED" in d["t1.phase_lag_rad"].note
    assert d["t1.delay_s"].status == "EVALUATED"


def test_unknown_derived_option_is_refused_and_a_probe_at_a_boundary_is_not_evaluated():
    with pytest.raises(L.LabRefusal) as e:
        K.A.derived_quantities("scope3_propagation", K.lab(), None, {"bogus": 1})
    assert e.value.parameter == "options.bogus"
    st = static()
    d = K.A.derived_quantities("scope3_propagation", st, None, {"t_probe_s": 0.02})                     # exactly the ramp reset: uncertain
    assert d["t1.phase_lag_rad"].status == "NOT_EVALUATED" and d["t1.phase_lag_rad"].value is None and "uncertain" in d["t1.phase_lag_rad"].note


# ============================================================================== plot 3: frequencies
def freq_series(p, tid="t1"):
    return p.series_named(f"f_echo - f_TX {tid}")


def test_static_sawtooth_offset_is_minus_s_tau_with_the_sign_of_the_project():
    st = static(r=1.5)
    p = K.pd("b3.frequencies", st)
    s = freq_series(p)
    c = st.propagation.c_mps
    ref = -slope(st) * 2.0 * 1.5 / c
    ok = np.isfinite(s.y)
    inside = ok & K.boundary_free(st, s.x, 20.0e-9)                                                      # away from the first tau after a reset
    assert np.max(np.abs(s.y[inside] - ref)) < 1e-5                                                    # DERIVED: f(t) - f(t - tau) of 2.7e9 Hz numbers: ~ 8 eps f_max = 5e-6 Hz
    assert s.y_unit == "Hz" and s.x_unit == "s" and p.x_unit == "s" and ref == pytest.approx(-252.67, abs=5e-3)
    assert ref < 0.0                                                                                    # f_echo - f_TX = -S tau on an up-ramp
    # the Stage 3 offset f_TX - f_echo has the opposite sign: the plot reports the project sign
    scene = T.d_scene(st)
    off = ems.simulate(scene, s.x, exclude_uncertain=True).stage3.frequency_offsets_hz[0]
    assert np.array_equal(s.y, -off, equal_nan=True)
    ft = p.series_named("f_TX(t)")
    assert np.array_equal(ft.y, K.d_wave(st).inst_frequency(s.x)) and np.max(np.abs(p.series_named("f_echo t1").y[inside] - (ft.y[inside] + ref))) < 1e-5


def test_reset_zoom_shows_the_jump_of_b_in_the_first_tau_after_the_junction():
    st = static(r=1.5)
    p = K.pd("b3.frequencies", st, {"span": "reset_zoom", "n_points": 1201})
    s = freq_series(p)
    c, B = st.propagation.c_mps, st.generator.bandwidth_hz
    tau = 2.0 * 1.5 / c
    tb = st.generator.chirp_s                                                                           # the junction after the first repetition
    assert s.x[0] < tb < s.x[-1] and p.window["span"] == "reset_zoom" and "junction" in p.window["description"]
    fin = np.isfinite(s.y)
    before = fin & (s.x < tb)
    during = fin & (s.x >= tb) & (s.x < tb + tau * (1.0 - 1e-6))
    after = fin & (s.x > tb + tau * (1.0 + 1e-6))
    assert before.any() and during.any() and after.any()
    s_tau = slope(st) * tau
    assert np.max(np.abs(s.y[before] + s_tau)) < 1e-5 and np.max(np.abs(s.y[after] + s_tau)) < 1e-5
    assert np.max(np.abs(s.y[during] - (B - s_tau))) < 1e-5                                           # the echo of the PREVIOUS ramp: f(t - tau) - f(t) = B - S tau, positive and huge
    frac = np.count_nonzero(during) / np.count_nonzero(fin & (s.x >= tb))
    assert frac == pytest.approx(1.0 / 8.0, abs=0.01)                                                  # the window runs 8 delays after the junction (the first one carries the jump)
    assert p.window["n_uncertain"] >= 1 and p.derived["n_uncertain_instants"].value == p.window["n_uncertain"]       # the instants at the junction are masked, never repaired
    assert np.count_nonzero(~np.isfinite(s.y)) == p.window["n_uncertain"]


def test_triangle_offset_flips_sign_on_the_down_ramp():
    st = static(K.preset("ref_triangle_iq_single_lab_noif"), r=1.5)
    p = K.pd("b3.frequencies", st)
    s = freq_series(p)
    Tc = st.generator.chirp_s
    ref = -slope(st) * 2.0 * 1.5 / st.propagation.c_mps
    up = np.isfinite(s.y) & (np.mod(s.x, 2 * Tc) > 1e-6) & (np.mod(s.x, 2 * Tc) < Tc - 1e-6)
    dn = np.isfinite(s.y) & (np.mod(s.x, 2 * Tc) > Tc + 1e-6) & (np.mod(s.x, 2 * Tc) < 2 * Tc - 1e-6)
    assert up.any() and dn.any()
    assert np.max(np.abs(s.y[up] - ref)) < 1e-5 and np.max(np.abs(s.y[dn] + ref)) < 1e-5            # -S tau up, +S tau down (DERIVED as above)


def test_sfcw_offset_is_zero_in_a_dwell_and_the_sweep_span_at_the_junction():
    st = static(K.preset("ref_sfcw_iq_single_lab_noif"), r=1.5)
    g = st.generator
    p = K.pd("b3.frequencies", st, {"span": "reset_zoom"})
    s = freq_series(p)
    tb = g.sfcw_n_steps * g.sfcw_t_step_s
    tau = 2.0 * 1.5 / st.propagation.c_mps
    fin = np.isfinite(s.y)
    settled = fin & (s.x > tb + tau * 1.01)
    junction = fin & (s.x >= tb) & (s.x < tb + tau * 0.99)
    assert np.max(np.abs(s.y[settled])) < 1e-5                                                          # a settled dwell: the echo has the frequency being transmitted
    assert np.max(np.abs(s.y[junction] - (g.sfcw_n_steps - 1) * g.sfcw_step_hz)) < 1e-4                # f(t - tau) - f(t) = +(N - 1) df at the wrap of the sweep (DERIVED: 5e8 Hz differences, ulp 6e-8)


def test_cw_static_has_no_offset_and_a_moving_target_a_constant_doppler_of_the_right_sign():
    cw = K.preset("ref_cw_iq_single_lab_noif")
    s0 = freq_series(K.pd("b3.frequencies", sets(cw, {"targets[t1].motion": "static"})))
    assert np.max(np.abs(s0.y)) < 1e-5 and np.all(np.isfinite(s0.y))
    v = 1.0
    st = sets(cw, {"targets[t1].motion": "constant_velocity", "targets[t1].velocity_mps": v, "targets[t1].range_m": 1.5})
    s = freq_series(K.pd("b3.frequencies", st))
    c = st.propagation.c_mps
    ref = -2.0 * v / (c + v) * 2.4e9                                                                    # (kappa - 1) f for a CW signal, exact
    assert np.max(np.abs(s.y - ref)) < 1e-4 and ref == pytest.approx(-2.0 * v / (c / 2.4e9), rel=1e-8) and ref < 0.0
    appr = freq_series(K.pd("b3.frequencies", sets(st, {"targets[t1].velocity_mps": -v, "targets[t1].range_m": 100.0})))     # 25 s of approach from 100 m: R stays positive (a target that would reach the radar is REFUSED by the engine)
    assert np.max(np.abs(appr.y + ref)) < 1e-3 and np.mean(appr.y) > 0.0                               # approaching (v < 0): the frequency rises (not exactly symmetric: c + v)


def test_decomposition_into_delay_and_doppler_parts():
    st = moving(r=1.5, v=2.0)
    p = K.pd("b3.frequencies", st, {"decompose": True})
    tot, dop, dly = freq_series(p), p.series_named("Doppler part t1"), p.series_named("delay part t1")
    assert dop.kind == "ground_truth" and dop.panel == 2 and len(p.panels) == 3 and dly.panel == tot.panel == 1
    assert np.array_equal(dly.y, tot.y - dop.y, equal_nan=True)
    gt = ems.ground_truth(T.d_scene(st), tot.x)
    assert np.array_equal(dop.y, gt.doppler_hz[0])
    ok = np.isfinite(tot.y) & K.boundary_free(st, tot.x, 20.0e-9)
    c = st.propagation.c_mps
    assert np.max(np.abs(dop.y[ok] + 2.0 * 2.0 * K.d_wave(st).inst_frequency(tot.x[ok]) / (c + 2.0))) < 5e-3 * 1e-3 + 1e-2     # |-2 v f / (c + v)| ~ 28.7 Hz, f(t_tx) vs f(t): S tau / f = 1e-7: 3e-6 Hz; 1e-2 Hz margin
    assert np.max(np.abs(dly.y[ok] + slope(st) * 2.0 * (1.5 + 2.0 * tot.x[ok]) / (c + 2.0))) < 5e-2   # -S tau(t), tau = 2 R(t) / (c + v); EMPIRICAL margin 5e-2 Hz (the Doppler of t_tx vs t is 3e-6 Hz)


def test_oscillating_case_offset_swings_at_the_mechanical_frequency_mostly_by_the_range_term():
    st = K.lab()                                                                                         # 3 mm at 0.2 Hz, the researcher's case
    p = K.pd("b3.frequencies", st, {"span": "custom", "t_start_s": 0.0, "t_span_s": 5.0, "n_points": 1201, "decompose": True, "absolute": False})
    t = p.series_named("f_echo - f_TX t1").x
    dly, dop = p.series_named("delay part t1"), p.series_named("Doppler part t1")
    ok = np.isfinite(dly.y)
    x_r, f_m, c, S = 3.0e-3, 0.2, st.propagation.c_mps, slope(st)
    # range term: -S tau(t), tau = 2 R(t) / c: amplitude 2 S x_r / c (0.505 Hz); the Doppler part is 0.054 Hz at most: about ten times smaller
    amp_delay = 0.5 * (np.max(dly.y[ok]) - np.min(dly.y[ok]))
    assert amp_delay == pytest.approx(2.0 * S * x_r / c, rel=2e-2)                                      # EMPIRICAL margin 2 %: the 1201 samples of a 5 s period miss the exact extrema by < 0.1 %
    assert 0.5 * (np.max(dly.y[ok]) + np.min(dly.y[ok])) == pytest.approx(-2.0 * S * 1.5 / c, abs=2e-3)   # the mean is -S tau(R0) = -252.67 Hz
    v_pk = 2.0 * math.pi * f_m * x_r
    assert np.max(np.abs(dop.y)) <= 2.0 * v_pk / (c / st.generator.f0_hz) * (1.0 + 2e-3) * (st.generator.f0_hz + st.generator.bandwidth_hz) / st.generator.f0_hz   # <= 2 v_pk f_max / c (first order)
    assert 0.5 * 2.0 * v_pk * st.generator.f0_hz / c < np.max(np.abs(dop.y)) and np.max(np.abs(dop.y)) < 0.15 * amp_delay    # between the Doppler at f_min (0.054 Hz) and at f_max (0.067 Hz); about 8 times below the range term
    spec = np.abs(np.fft.rfft(dly.y[ok] - np.mean(dly.y[ok])))
    freqs = np.fft.rfftfreq(ok.sum(), d=(t[1] - t[0]))
    assert freqs[int(np.argmax(spec))] == pytest.approx(f_m, abs=1.0 / 5.0)                              # the swing is at the MECHANICAL frequency (resolution 1 / 5 s)
    # the Doppler part is the derivative of the range term: it is -2 v(t)/lambda, in quadrature with the range swing
    corr = np.corrcoef(np.gradient(dly.y[ok], t[ok]), dop.y[ok])[0, 1]
    assert abs(corr) > 0.99


def test_mechanical_span_draws_whole_periods_of_the_difference_only_and_shows_the_printed_swing():
    """Review ped-F1 / ped-F6: the text now says the offset of the 3 mm, 0.2 Hz case swings by 0.51 Hz peak (range term 2 S x_r / c = 0.505 Hz in quadrature with the 0.054 Hz Doppler term), 5.1 Hz for
    3 cm; the span 'mechanical' draws whole periods of f_m (5 s) and no ramp panel."""
    st = K.lab()
    c, S, f_m = st.propagation.c_mps, slope(st), 0.2
    lam = c / st.generator.f0_hz
    for x_r, n_per in ((3.0e-3, 1.0), (0.03, 2.0)):
        s2 = sets(st, {"targets[t1].osc_amplitude_m": x_r})
        p = K.pd("b3.frequencies", s2, {"span": "mechanical", "n_periods": n_per, "n_points": 2001})
        assert p.status == "EVALUATED" and len(p.panels) == 1 and p.panels[0].title == "echo minus transmitted frequency" and "f_TX(t)" not in p.names()      # the ramp panel is not drawn
        s = p.series_named("f_echo - f_TX t1")
        assert s.x[0] == pytest.approx(st.record.t0_s, abs=1e-15) and s.x[-1] - s.x[0] == pytest.approx(n_per / f_m, rel=1e-12) and p.window["span"] == "mechanical"
        assert "mechanical period" in p.window["description"] and any("span 'mechanical'" in w for w in p.warnings)
        ok = np.isfinite(s.y)
        half_swing = 0.5 * (np.max(s.y[ok]) - np.min(s.y[ok]))
        delay_term, dop_term = 2.0 * S * x_r / c, 2.0 * (2.0 * math.pi * f_m * x_r) / lam
        expect = math.hypot(delay_term, dop_term)                                                 # two terms in quadrature (retarded-time model to first order)
        assert half_swing == pytest.approx(expect, rel=0.02)                                      # EMPIRICAL margin 2 %: 2001 samples per 5 s; the Doppler follows f_TX(t_tx) (0.054 to 0.067 Hz), a 10 percent effect on the quadrature sum 1e-2
        assert 0.5 * (np.max(s.y[ok]) + np.min(s.y[ok])) == pytest.approx(-2.0 * S * 1.5 / c, abs=0.02 * dop_term + 0.02)     # around the mean offset -S tau(R_0) = -252.7 Hz
        assert delay_term > 8.0 * dop_term                                                        # mostly range modulation (the printed 'about ten times')
    assert 0.505 < 2.0 * S * 3.0e-3 / c < 0.506 and 5.05 < 2.0 * S * 0.03 / c < 5.06            # the numbers quoted in lab_text_a
    q = K.pd("b3.frequencies", static(), {"span": "mechanical"})
    assert q.status == "REFUSED" and q.reasons[0].parameter == "options.span" and "oscillating" in q.reasons[0].text
    with pytest.raises(L.LabRefusal):
        K.A.plot_data("b3.frequencies", st, None, {"n_periods": 0.0})


def test_far_field_flags_on_the_power_distance_plot_and_the_derived_quantities():
    """Review sci-A1a-F3: with a transmit aperture the far-field distance R_ff = 2 d^2 / lambda qualifies Q_t, Q_b, a_b of a target closer than it (DERIVED_CONDITIONAL, a note and a warning) and is
    drawn as a vertical line; beyond it the quantities stay EVALUATED; without a pattern nothing is flagged."""
    base = sets(K.lab(), {"tx.pattern": "rectangular_aperture", "tx.pattern_width_m": 0.6, "tx.pattern_height_m": 0.6, "targets[t1].range_m": 0.5, "targets[t1].osc_amplitude_m": 1.0e-3})
    lam = C / base.generator.f0_hz
    r_ff = 2.0 * 0.6 ** 2 / lam                                                                    # 5.16 m: the closed form of the finding
    near = K.pd("b3.power_distance", base)
    d = near.derived
    assert d["r_far_field"].value == pytest.approx(r_ff, rel=1e-12)
    for k in ("q_t_first", "q_b_first", "a_b_first", "t1.power_density_target_w_m2", "t1.power_density_radar_w_m2", "t1.amplitude_wm"):
        assert d[k].status == "DERIVED_CONDITIONAL" and "INSIDE THE FAR-FIELD DISTANCE" in d[k].note, k
    assert any("far field" in w and "t1" in w for w in near.warnings)
    assert not [a for a in near.annotations if a.kind == "vline"]                                  # the default sweep ends at four times the farthest target (2 m): R_ff = 5.2 m is outside it, no line
    wide = K.pd("b3.power_distance", base, {"r_max_m": 20.0})
    vl = [a for a in wide.annotations if a.kind == "vline"]
    assert len(vl) == 1 and vl[0].x == pytest.approx(r_ff, rel=1e-12) and vl[0].x_unit == "m" and vl[0].status == "MODEL"
    far = K.pd("b3.power_distance", sets(base, {"targets[t1].range_m": 8.0}), {"r_max_m": 20.0})
    assert all(far.derived[k].status == "EVALUATED" and "INSIDE" not in far.derived[k].note for k in ("q_t_first", "q_b_first", "a_b_first", "t1.power_density_radar_w_m2"))
    assert not any("far field" in w for w in far.warnings) and len([a for a in far.annotations if a.kind == "vline"]) == 1
    assert far.derived["q_t_first"].value == pytest.approx(eirp_of(base) / (4.0 * math.pi * 8.0 ** 2), rel=1e-9)           # the value is not changed by the flag, only its standing
    none = K.pd("b3.power_distance", K.lab())
    assert none.derived["q_t_first"].status == "EVALUATED" and not any("far field" in w for w in none.warnings) and not [a for a in none.annotations if a.kind == "vline"]


def test_multi_target_frequency_plot_has_one_curve_per_target_and_each_its_own_offset():
    st = K.preset("ref_sawtooth_iq_multi_lab_noif")
    p = K.pd("b3.frequencies", st)
    assert len([n for n in p.names() if n.startswith("f_echo - f_TX")]) == 3
    c = st.propagation.c_mps
    w = K.d_wave(st)
    for i, tg in enumerate(st.targets.targets):
        s = freq_series(p, tg.id)
        ok = np.isfinite(s.y) & K.boundary_free(st, s.x, 20.0e-9)
        if tg.motion == "oscillating":
            continue
        v = tg.velocity_mps if tg.motion == "constant_velocity" else 0.0
        tau = 2.0 * (tg.range_m + v * s.x) / (c + v)                                                        # exact retarded-time delay of a straight trajectory
        f_tx_tx = w.inst_frequency(s.x - tau)                                                               # f_TX at the instant of transmission
        ref = (f_tx_tx - w.inst_frequency(s.x)) + (-2.0 * v / (c + v)) * f_tx_tx                          # f_echo - f_TX = [f(t - tau) - f(t)] + f_D, f_D = -2 v f(t_tx) / (c + v)
        assert np.max(np.abs(s.y[ok] - ref[ok])) < 1e-4, tg.id                                              # DERIVED: ulp of 2.7e9 Hz differences ~ 5e-7 Hz; 1e-4 Hz margin for the exact-law arithmetic
    assert {a.name for a in p.annotations} == set()


def test_record_span_is_coarse_and_warns_for_repeating_waveforms():
    p = K.pd("b3.frequencies", K.lab(), {"span": "record"})
    assert p.window["t_stop_s"] == pytest.approx(K.lab().record.t_obs_s, rel=1e-12) and any("aliased" in w for w in p.warnings)
    cw = K.pd("b3.frequencies", K.preset("ref_cw_iq_single_lab_noif"), {"span": "record"})
    assert not cw.warnings


def test_reset_zoom_needs_a_repeating_waveform():
    p = K.pd("b3.frequencies", K.preset("ref_cw_iq_single_lab_noif"), {"span": "reset_zoom"})
    assert p.status == "REFUSED" and p.reasons[0].parameter == "options.span"
    q = K.pd("b3.frequencies", K.lab(), {"span": "custom"})
    assert q.status == "REFUSED" and q.reasons[0].parameter == "options.t_span_s"


def test_frequencies_agree_with_the_record_length_b3_at_the_same_instants():
    st = K.scaled()                                                                                      # a scaled B3 is cost class 'auto'
    run = K.run_upto(st, "B3")
    b3 = run["B3"]
    assert b3.status == "EVALUATED"
    fs, k0, n = st.record.fs_hz, 200, 400
    p = K.pd("b3.frequencies", st, {"span": "custom", "t_start_s": st.record.t0_s + k0 / fs, "t_span_s": (n - 1) / fs, "n_points": n})
    s = freq_series(p)
    ref = b3.array("echo_minus_tx_frequency_hz")[0, k0:k0 + n]
    both = np.isfinite(s.y) & np.isfinite(ref)
    assert both.sum() > 0.9 * n and np.max(np.abs(s.y[both] - ref[both])) < 1e-9 * max(1.0, float(np.max(np.abs(ref[both]))))       # the same engine at the same instants (the grids differ by ulp)
    assert p.source == "view_evaluation"
    # the plot also agrees with the neighbouring scope's frequency law
    law = K.pd("b1.inst_frequency", st).series_named("f(t) commanded frequency")
    ft = p.series_named("f_TX(t)")
    assert np.array_equal(ft.y, K.d_wave(st).inst_frequency(ft.x)) and law.y.size == 1201


# ============================================================================== plot 2: power against range
def test_power_density_curves_are_the_range_equation_in_closed_form():
    st = K.lab()
    p = K.pd("b3.power_distance", st)
    t = st.targets.targets[0]
    eirp = eirp_of(st)
    r = p.arrays["sweep_range_m"]
    sigma = t.reflection_mag ** 2 * t.rcs_m2
    qt = p.series_named("Q_t at the target (boresight)")
    qb = p.series_named("Q_b backscattered t1")
    assert qt.x_unit == "m" and p.x_log and qt.transform == "db10" and qt.display_unit() == "dB" and qt.y_unit == "W/m^2"
    assert np.max(np.abs(qt.y / (eirp / (FOUR_PI * r ** 2)) - 1.0)) < 1e-12                          # DERIVED: a few float64 operations
    assert np.max(np.abs(qb.y / (eirp * sigma / (FOUR_PI ** 2 * r ** 4)) - 1.0)) < 1e-12
    assert r.size == 121 and r[0] == pytest.approx(0.25 * (1.5 - 0.003), rel=1e-12) and r[-1] == pytest.approx(4.0 * 1.503, rel=1e-12)
    # slopes on the log axes: -20 dB / decade and -40 dB / decade (6.02 dB and 12.04 dB per doubling)
    dec = np.log10(r[1:] / r[:-1])
    assert np.max(np.abs(np.diff(qt.values()) / dec + 20.0)) < 1e-8 and np.max(np.abs(np.diff(qb.values()) / dec + 40.0)) < 1e-8      # DERIVED: dB of a ratio of float64 numbers
    assert np.allclose(qt.values() - qb.values(), 10.0 * np.log10(FOUR_PI * r ** 2 / sigma), atol=1e-9)                     # Q_b / Q_t = sigma / (4 pi R^2): the second, independent spreading


def test_markers_sit_on_the_curves_at_the_target_ranges():
    st = K.preset("ref_sawtooth_iq_multi_lab_noif")
    p = K.pd("b3.power_distance", st)
    eirp = eirp_of(st)
    pts = {a.name: a for a in p.annotations if a.kind == "point"}
    assert len(pts) == 6
    for tg in st.targets.targets:
        sigma = tg.reflection_mag ** 2 * tg.rcs_m2
        a, b = pts[f"Q_t at {tg.id}"], pts[f"Q_b at {tg.id}"]
        assert a.x == tg.range_m and a.y == pytest.approx(eirp / (FOUR_PI * tg.range_m ** 2), rel=1e-12) and a.y_unit == "W/m^2" and a.transform == "db10"
        assert b.y == pytest.approx(eirp * sigma / (FOUR_PI ** 2 * tg.range_m ** 4), rel=1e-12)
    # the figure draws them as markers on the curves (db10 of the unit W/m^2)
    fig = K.A.figure_spec(p)
    marks = [l for l in fig.lines() if l.trace.name.startswith("Q_b at")]
    assert len(marks) == 3 and all(l.transform == "db10" for l in marks)


def test_cross_section_eirp_and_pattern_move_the_curves_as_the_equation_says():
    base = K.pd("b3.power_distance", static())
    qb0, qt0 = base.series_named("Q_b backscattered t1").values(), base.series_named("Q_t at the target (boresight)").values()
    big = K.pd("b3.power_distance", static(**{"targets[t1].rcs_m2": 10.0}))
    assert np.max(np.abs(big.series_named("Q_b backscattered t1").values() - qb0 - 10.0)) < 1e-9 and np.array_equal(big.series_named("Q_t at the target (boresight)").values(), qt0)   # 10 x sigma: +10 dB on Q_b only
    hot = K.pd("b3.power_distance", sets(static(), {"tx.gain_db": 16.0103}))
    assert np.max(np.abs(hot.series_named("Q_t at the target (boresight)").values() - qt0 - 3.0103)) < 1e-9                            # +3.0103 dB of power gain: both curves by the same dB
    gam = K.pd("b3.power_distance", static(**{"targets[t1].reflection_mag": 0.35}))
    assert np.max(np.abs(gam.series_named("Q_b backscattered t1").values() - (qb0 + 20.0 * math.log10(0.35 / 0.7)))) < 1e-9          # sigma = |Gamma|^2 sigma_ref
    pat = sets(static(), {"tx.pattern": "circular_aperture", "tx.pattern_diameter_m": 0.44, "targets[t1].azimuth_deg": 10.0})
    pp = K.pd("b3.power_distance", pat)
    f = K.pd("b2.pattern", pat).derived["t1.pattern_factor_tx"].value
    assert np.max(np.abs(pp.series_named("Q_b backscattered t1").values() - (qb0 + 10.0 * math.log10(f)))) < 1e-9                    # the pattern factor enters Q_b through Gamma_eff
    assert np.array_equal(pp.series_named("Q_t at the target (boresight)").values(), qt0)                                              # ... and not the boresight Q_t
    tow = pp.series_named("Q_t toward t1")
    assert tow.kind == "model_prediction" and np.max(np.abs(tow.values() - (qt0 + 10.0 * math.log10(f)))) < 1e-9
    assert "Q_t toward t1" not in K.pd("b3.power_distance", pat, {"pattern_toward_target": False}).names()


def test_power_plot_reuses_the_b3_arrays_when_the_result_is_current_and_recomputes_otherwise():
    st = K.scaled()
    run = K.run_upto(st, "B3")
    p = K.A.plot_data("b3.power_distance", st, run)
    assert p.source == "block_result" and p.arrays["sweep_range_m"] is run["B3"].arrays["sweep_range_m"]          # the same objects
    q = K.pd("b3.power_distance", st)
    assert q.source == "view_evaluation" and np.array_equal(q.arrays["sweep_range_m"], p.arrays["sweep_range_m"]) and np.array_equal(q.arrays["power_density_radar_w_m2"], p.arrays["power_density_radar_w_m2"])
    other = sets(st, {"targets[t1].range_m": 1.2})
    r = K.A.plot_data("b3.power_distance", other, run)                                                             # a result of ANOTHER configuration is ignored, never reused
    assert r.source == "view_evaluation" and not r.stale and r.state_hash != p.state_hash
    assert r.arrays["sweep_range_m"][0] == pytest.approx(0.25 * 1.2, rel=1e-12) or r.arrays["sweep_range_m"][0] != p.arrays["sweep_range_m"][0]


def test_a_custom_range_grid_is_never_taken_from_the_b3_result_and_a_pattern_never_reuses_it():
    st = K.scaled()
    run = K.run_upto(st, "B3")
    p = K.A.plot_data("b3.power_distance", st, run, {"n_points": 41, "r_min_m": 0.2, "r_max_m": 5.0})
    assert p.source == "view_evaluation" and p.arrays["sweep_range_m"].size == 41 and p.arrays["sweep_range_m"][0] == 0.2
    pat = sets(st, {"tx.pattern": "circular_aperture", "tx.pattern_diameter_m": 1.5, "targets[t1].azimuth_deg": 12.0, "targets[t1].range_m": 25.0})   # K1: far field
    run2 = K.run_upto(pat, "B3")
    q = K.A.plot_data("b3.power_distance", pat, run2)
    assert q.source == "view_evaluation"                                                                     # with a pattern the B3 arrays carry f_t(angles): the plot recomputes them
    moved = sets(pat, {"targets[t1].azimuth_deg": 20.0})
    r = K.A.plot_data("b3.power_distance", moved, run2)                                                      # the B3 hash does not see the angle: the OLD result must not be reused
    ref = K.A.plot_data("b3.power_distance", moved)
    assert np.array_equal(r.series_named("Q_b backscattered t1").y, ref.series_named("Q_b backscattered t1").y)
    assert not np.array_equal(r.series_named("Q_b backscattered t1").y, q.series_named("Q_b backscattered t1").y)


def test_lab_class_b3_is_run_class_but_the_plots_are_not():
    st = K.lab()
    assert L.cost_class("B3", st) == "run"
    run = K.run_upto(st, "B3")
    assert run["B3"].status == "NEEDS_RUN"
    for pid in K.A.PLOT_IDS["scope3_propagation"]:
        p = K.A.plot_data(pid, st, run)
        assert p.status == "EVALUATED" and p.cost_class == "auto" and p.source == "view_evaluation" and p.elapsed_s < K.A.AUTO_BUDGET_S, pid
    t = T.short(K.preset("ref_sawtooth_iq_single_lab_noif"), 20)                                                   # a short record makes B3 auto: the same arrays
    b3 = K.run_upto(t, "B3")["B3"]
    assert b3.status == "EVALUATED"
    p = K.pd("b3.power_distance", t)
    assert np.array_equal(p.arrays["sweep_range_m"], b3.arrays["sweep_range_m"]) and np.array_equal(p.arrays["power_density_radar_w_m2"], b3.arrays["sweep_power_density_at_radar_w_m2"])
    assert np.array_equal(p.arrays["power_density_target_w_m2"], b3.arrays["sweep_power_density_at_target_w_m2"])


def test_custom_range_grid_is_re_evaluated():
    st = static()
    p = K.pd("b3.power_distance", st, {"n_points": 41, "r_min_m": 0.5, "r_max_m": 20.0})
    r = p.arrays["sweep_range_m"]
    assert r.size == 41 and r[0] == 0.5 and r[-1] == pytest.approx(20.0, rel=1e-12) and np.allclose(np.log10(r[1:] / r[:-1]), np.log10(40.0) / 40.0, rtol=1e-9)
    bad = K.A.plot_data("b3.power_distance", st, None, {"r_min_m": 5.0, "r_max_m": 1.0})
    assert bad.status == "REFUSED" and bad.reasons[0].parameter == "options.r_max_m"


# ============================================================================== plot 1: original and propagated signals
def test_static_copy_is_the_transmitted_envelope_delayed_by_two_r_over_c_with_the_carrier_phase():
    st = static(r=1.5, **{"targets[t1].reflection_phase_rad": 0.0})
    p = K.pd("b3.signals", st)
    w = p.window
    fs, n, t0, fc = w["fs_hz"], w["n_samples"], w["t_start_s"], w["f_c_hz"]
    t = p.arrays["t_s"]
    assert np.array_equal(t, t0 + np.arange(n) / fs) and p.series_named("transmitted real part").x_unit == "s"
    tau = 2.0 * 1.5 / st.propagation.c_mps
    assert np.max(np.abs(p.arrays["delays_s"][0] - tau)) <= 8.0 * EPS * tau                              # DERIVED: a few ulp of 2 R / c
    phi = lambda x: K.first_ramp_phase(st, x)
    tx = np.exp(1j * (phi(t) - 2.0 * np.pi * fc * t))
    echo = np.exp(1j * (phi(t - tau) - 2.0 * np.pi * fc * t))                                              # the envelope about f_c of cos(phi(t - tau)): the PHYSICAL echo
    assert np.max(np.abs(p.arrays["tx_envelope"] - tx)) < 1e-9 and np.max(np.abs(p.arrays["echo_envelopes"][0] - echo)) < 1e-9      # DERIVED: |phi| ~ 3e4 rad: rounding ~ 1e-11
    assert np.array_equal(p.series_named("echo t1 real part").values(), p.arrays["echo_envelopes"][0].real)
    # without the carrier phase the copy is the transmitted envelope shifted by tau
    q = K.pd("b3.signals", st, {"carrier_phase": False})
    shifted = np.exp(1j * (phi(t - tau) - 2.0 * np.pi * fc * (t - tau)))
    assert np.max(np.abs(q.arrays["echo_envelopes"][0] - shifted)) < 1e-9
    assert np.max(np.abs(p.arrays["echo_envelopes"][0] - q.arrays["echo_envelopes"][0] * np.exp(-2j * np.pi * fc * tau))) < 1e-9
    assert tau * fs >= 5.0 and w["description"].startswith("lab-class")                                    # the delay of 10 ns is resolved by the default window (5 samples at 5 GS/s)


def test_cw_delay_is_the_constant_phase_minus_four_pi_r_over_lambda():
    st = sets(K.preset("ref_cw_iq_single_lab_noif"), {"targets[t1].motion": "static", "targets[t1].range_m": 1.5, "targets[t1].reflection_phase_rad": 0.0})
    p = K.pd("b3.signals", st)
    lam = st.propagation.c_mps / st.generator.f0_hz
    ratio = p.arrays["echo_envelopes"][0] / p.arrays["tx_envelope"]
    assert np.max(np.abs(ratio - ratio[0])) < 1e-9                                                          # a constant phase offset (the envelope of a CW signal about its own frequency is constant)
    assert np.max(np.abs(np.angle(ratio * np.exp(1j * 4.0 * np.pi * 1.5 / lam)))) < 1e-9                   # -4 pi R / lambda (mod 2 pi); DERIVED: |4 pi R / lambda| = 151 rad
    mp = K.pd("b3.signals", st, {"form": "modulus_phase"})
    assert np.max(np.abs(mp.series_named("echo t1 modulus").values() - 1.0)) < 1e-12 and len(mp.panels) == 2


def test_amplitude_mode_is_the_stage_3_phasor_identity_and_the_coherent_sum():
    st = K.preset("ref_sawtooth_iq_multi_lab_noif")
    p = K.pd("b3.signals", st, {"apply_amplitudes": True})
    t = p.arrays["t_s"]
    scene = T.d_scene(st)                                                                                   # an independent MotionSceneConfig from the raw fields (no E2 factor: pattern none)
    r = ems.simulate(scene, t, exclude_uncertain=True).stage3
    tx = p.arrays["tx_envelope"]
    z = p.arrays["echo_envelopes"]
    sc = float(np.max(np.abs(tx * r.phasor)))
    tot = np.sum(z, axis=0)
    assert np.max(np.abs(tot - tx * r.phasor)) < 1e-12 * sc                                                # the sum of the copies is the envelope times the Stage 3 coherent phasor (DERIVED: measured 1e-14 absolute at 0.04)
    for i in range(3):
        assert np.max(np.abs(np.abs(z[i]) - r.amplitudes[i])) < 1e-12 * float(np.max(r.amplitudes[i]))       # |copy_i| = a_i = sqrt(2 Q_b,i)
    s = p.series_named("coherent sum real part")
    assert np.array_equal(s.y, np.where(np.isfinite(tot), tot, np.nan + 1j * np.nan), equal_nan=True) or np.max(np.abs(s.y - tot)) < 1e-15
    assert s.y_unit == "W^0.5/m" and "transmitted real part" not in p.names()
    powers = np.abs(tot) ** 2 / 2.0
    assert np.max(np.abs(powers - r.coherent_power_density)) < 1e-9 * float(np.max(r.coherent_power_density))     # Q_coh = |z|^2 / 2 (Stage 3)


def test_each_copy_amplitude_falls_as_one_over_r_squared():
    st = static(r=1.0)
    st2 = static(r=2.0)
    win = {"apply_amplitudes": True, "fs_hz": 5.0e9, "n_samples": 200, "t0_s": 3.0e-8}                    # the same window for both ranges
    a1 = np.abs(K.pd("b3.signals", st, win).arrays["echo_envelopes"][0])
    a2 = np.abs(K.pd("b3.signals", st2, win).arrays["echo_envelopes"][0])
    assert np.max(np.abs(a1 / a2 - 4.0)) < 1e-9                                                              # the wave amplitude of the echo falls as R^-2 (power as R^-4)


def test_oscillating_delay_follows_the_quasi_static_law_to_the_order_of_v_over_c():
    st = K.lab()
    p = K.pd("b3.signals", st)
    t = p.arrays["t_s"]
    tg = st.targets.targets[0]
    r_t = tg.range_m + tg.osc_amplitude_m * np.sin(2.0 * np.pi * tg.osc_frequency_hz * t + tg.osc_phase_rad)
    tau = p.arrays["delays_s"][0]
    assert np.max(np.abs(tau / (2.0 * r_t / st.propagation.c_mps) - 1.0)) < 1e-10                          # DERIVED: |tau - 2 R(t) / c| <= 2 R v / c^2 ~ 1e-19 s, 1e-11 relative
    assert float(np.ptp(tau)) < 1e-12                                                                         # over 60 ns the delay moves by < 1 ps: it is the PHASE that shows it


def test_uncertain_instants_at_a_junction_are_masked_not_repaired():
    st = static()
    T_rep = st.generator.chirp_s
    p = K.pd("b3.signals", st, {"t0_s": T_rep - 30.0e-9, "n_samples": 300, "fs_hz": 5.0e9})
    unc = p.arrays["uncertain"]
    assert unc.any() and p.window["n_uncertain"] == int(unc.sum()) and p.derived["n_uncertain_instants"].value == int(unc.sum())
    z = p.arrays["echo_envelopes"][0]
    assert np.all(np.isnan(z[unc])) and np.all(np.isfinite(z[~unc]))
    tx = p.arrays["tx_envelope"]
    assert np.all(np.isfinite(tx))                                                                           # the transmitted envelope has no uncertainty


def test_window_defaults_are_fitted_to_each_scale_and_the_engine_guard_accepts_them():
    for st, lab in ((K.lab(), True), (K.scaled(), False)):
        p = K.pd("b3.signals", st)
        w = p.window
        assert p.status == "EVALUATED" and w["scale"] == st.scale
        f_dev = 0.5 * st.generator.bandwidth_hz                                                              # envelope about the band centre
        assert w["fs_hz"] > 2.0 * f_dev                                                                       # the sampling guard of the engine (it would have refused)
        assert (w["t_stop_s"] - w["t_start_s"]) >= 5.0 * w["tau_max_s"] and p.arrays["delays_s"].min() * w["fs_hz"] >= 2.0
        assert w["description"].startswith("lab-class" if lab else "scaled")
    sc = K.pd("b3.signals", K.scaled())
    assert sc.window["tau_max_s"] == pytest.approx(2.0 * 0.93 / 1000.0, rel=1e-12)                       # 2 (0.9 + 0.03) m / 1000 m/s


def test_sampling_below_the_guard_is_refused_with_the_engine_parameter():
    p = K.pd("b3.signals", K.lab(), {"fs_hz": 1.0e8})
    assert p.status == "REFUSED" and p.series == () and p.reasons[0].status == "REFUSED"
    assert p.reasons[0].parameter == "options.fs_hz" and "alias" in p.reasons[0].text


def test_sfcw_default_window_straddles_the_first_step_boundary():
    st = static(K.preset("ref_sfcw_iq_single_lab_noif"), r=1.5)
    p = K.pd("b3.signals", st)
    tstep = st.generator.sfcw_t_step_s
    assert p.window["t_start_s"] < tstep < p.window["t_stop_s"]
    z = p.arrays["echo_envelopes"][0]
    tau = 2.0 * 1.5 / st.propagation.c_mps
    t = p.arrays["t_s"]
    # before the boundary + tau the echo still carries the first step (frequency f0), after it the second (f0 + df): the envelope phase advances at different rates
    fin = np.isfinite(z)
    dphi = np.angle(z[1:] / z[:-1]) * p.window["fs_hz"] / (2.0 * np.pi)
    f_c = p.window["f_c_hz"]
    early = fin[1:] & fin[:-1] & (t[1:] < tstep)
    late = fin[1:] & fin[:-1] & (t[:-1] > tstep + tau)
    assert early.any() and late.any()
    assert np.max(np.abs(dphi[early] - (st.generator.f0_hz - f_c))) < 1e5 and np.max(np.abs(dphi[late] - (st.generator.f0_hz + st.generator.sfcw_step_hz - f_c))) < 1e5   # a step of 5.05 MHz; per-sample phase unwrapping error < 1e5 Hz


# ============================================================================== refusals, statuses, isolated mode
@pytest.mark.parametrize("edit,param", [({"propagation.delay_model": "first_order"}, "delay_model"), ({"propagation.delay_model": "stop_and_hop"}, "delay_model"),
                                        ({"propagation.clutter": "requested"}, "clutter")], ids=["first_order", "stop_and_hop", "clutter"])
def test_named_refusals_stop_scope_3_and_name_the_parameter(edit, param):
    st = sets(K.lab(), edit)
    for pid in K.A.PLOT_IDS["scope3_propagation"]:
        p = K.pd(pid, st)
        assert p.status in ("REFUSED", "NOT_EVALUATED") and p.series == () and not p.is_current, pid
        assert any(r.parameter == param for r in p.reasons), (pid, p.reasons)
    d = K.A.derived_quantities("scope3_propagation", st)
    assert all(v.value is None and v.status in ("REFUSED", "NOT_EVALUATED") for v in d.values()) and set(K.A.S3_DERIVED_KEYS) == set(d)


def test_an_upstream_refusal_makes_scope_3_not_evaluated_and_a_current_refused_result_decides():
    st = sets(K.lab(), {"tx.pattern": "rectangular_aperture", "tx.pattern_width_m": 0.05})                 # B2 REFUSED (aperture below one wavelength)
    p = K.pd("b3.frequencies", st)
    assert p.status == "NOT_EVALUATED" and any("upstream block B2" in r.text for r in p.reasons) and any(r.parameter == "width_m" for r in p.reasons)
    run = K.run_upto(sets(K.scaled(), {"propagation.delay_model": "first_order"}), "B3")
    q = K.A.plot_data("b3.power_distance", sets(K.scaled(), {"propagation.delay_model": "first_order"}), run)
    # VAL fix sci-VAL-02: the delay model is a parameter of the PROPAGATION block: B2 (the transmitter) never reads it and stays EVALUATED, B3 owns the engine's refusal (parameter delay_model)
    assert run["B2"].status == "EVALUATED"
    assert q.status == run["B3"].status == "REFUSED" and q.reasons == run["B3"].reasons and any(r.parameter == "delay_model" for r in q.reasons)


def test_a_current_not_evaluated_b3_result_decides_and_its_reasons_are_the_runners():
    # VAL fix sci-VAL-02 made the delay model a B3-only refusal; the NOT_EVALUATED path of B3 is exercised by an upstream B2 refusal (aperture below one wavelength, parameter width_m)
    st = sets(K.lab(), {"tx.pattern": "rectangular_aperture", "tx.pattern_width_m": 0.05})
    run = K.run_upto(st, "B3")
    assert run["B2"].status == "REFUSED" and run["B3"].status == "NOT_EVALUATED"
    for pid in ("b3.power_distance", "b3.frequencies", "b3.signals"):
        q = K.A.plot_data(pid, st, run)
        # the result handed in is CURRENT and NOT_EVALUATED: the plot returns that block's own reasons (the runner's), not the ones the validation gate would rebuild
        assert q.status == "NOT_EVALUATED" and q.series == () and q.reasons == run["B3"].reasons, pid
    gate = K.A.plot_data("b3.power_distance", st)                                                         # no result: the validation gate decides
    assert gate.status == "NOT_EVALUATED" and gate.reasons != run["B3"].reasons and any(r.source.startswith("lab_core.validate") for r in gate.reasons)


def test_no_enabled_target_is_not_evaluated():
    st = sets(K.lab(), {"targets[t1].enabled": False})
    for pid in K.A.PLOT_IDS["scope3_propagation"]:
        p = K.pd(pid, st)
        assert p.status in ("REFUSED", "NOT_EVALUATED") and p.series == (), pid


def test_isolated_mode_uses_the_canonical_upstream_and_the_users_targets():
    st = K.lab()
    mod = sets(st, {"generator.bandwidth_hz": 200.0e6, "tx.gain_db": 20.0})
    a = K.A.plot_data("b3.frequencies", st.with_mode("isolated"))
    b = K.A.plot_data("b3.frequencies", mod.with_mode("isolated"))
    assert np.array_equal(a.series[0].y, b.series[0].y) and a.mode == "isolated" and "ISOLATED" in a.standard_upstream      # the user's generator / transmitter do not reach an isolated B3
    c = K.A.plot_data("b3.frequencies", mod)
    assert not np.array_equal(a.series[0].y, c.series[0].y)                                                              # integrated: they do
    d = K.A.plot_data("b3.frequencies", sets(st, {"targets[t1].range_m": 2.0}).with_mode("isolated"))
    assert not np.array_equal(freq_series(a).y, freq_series(d).y)                                                      # the targets are shared: they always reach the block
    pa = K.A.plot_data("b3.power_distance", st.with_mode("isolated"))
    pb = K.A.plot_data("b3.power_distance", sets(st, {"tx.gain_db": 25.0}).with_mode("isolated"))
    assert np.array_equal(pa.series[1].y, pb.series[1].y)                                                                # the canonical transmitter fixes the EIRP in an isolated study


def test_every_family_every_scope_3_plot_is_evaluated_and_drawable():
    names = ["ref_cw_iq_single_lab_noif", "ref_sawtooth_iq_single_lab_noif", "ref_triangle_iq_single_lab_noif", "ref_sfcw_iq_single_lab_noif", "ref_sawtooth_iq_multi_lab_noif",
             "ref_sawtooth_iq_single_scaled_noif", "ref_triangle_iq_multi_scaled_noif", "ref_sfcw_iq_multi_scaled_noif", "ref_cw_iq_multi_lab_noif"]
    for n in names:
        st = K.preset(n)
        for pid in K.A.PLOT_IDS["scope3_propagation"]:
            p = K.pd(pid, st)
            assert p.status == "EVALUATED", (n, pid, p.reasons)
            spec = K.A.figure_spec(p)
            assert spec.block == "B3" and spec.x_log == (pid == "b3.power_distance")
