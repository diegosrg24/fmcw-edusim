"""A1a_text - exact boundaries of the validity predicates of scopes 1-3 (fmcwsim/lab_text_a.py) against the engine's own comparison (>= against >), the extent of the target
ranges over the record window for constant-velocity and oscillating targets, the policy thresholds, and the pinned public identifiers of the nine plots. SYNTHETIC."""
import math

import numpy as np
import pytest

from fmcwsim import antenna_pattern as ap
from fmcwsim import lab_chain as C
from fmcwsim import radar_equation as rq
from fmcwsim import wave_spectrum as ws
from fmcwsim import waveform as wf
from test_lab_text_a_common import L, T

LAB = L.default_state()
LAM = 299792458.0 / 2.1475e9


def status(sid, key, state):
    return {r.key: r for r in T.evaluate_validity(sid, state)}[key]


def test_the_public_plot_identifiers_are_pinned():
    assert dict(T.PLOT_IDS) == {"scope1_generation": ("b1.inst_frequency", "b1.signal", "b1.spectrum"), "scope2_tx": ("b2.signals", "b2.spectra", "b2.pattern"),
                                "scope3_propagation": ("b3.signals", "b3.power_distance", "b3.frequencies")}
    assert dict(T.SCOPE_BLOCKS) == {"scope1_generation": "B1", "scope2_tx": "B2", "scope3_propagation": "B3"}
    assert T.STATUSES == ("SATISFIED", "NOT_SATISFIED", "NOT_APPLICABLE", "NOT_EVALUATED") and T.CONDITION_KINDS == ("HARD", "MODEL", "ADVISORY")


def test_range_extent_follows_the_record_window_for_every_motion():
    # constant velocity: the range at the first and at the last instant of the record (t_ref = 0), either sign of the velocity
    T_obs = LAB.record.t_obs_s
    assert T_obs == pytest.approx(25.0)
    for v, lo, hi in ((1.0, 1.5, 26.5), (-0.05, 1.5 - 0.05 * 25.0, 1.5)):
        st = L.set_fields(LAB, {"targets[t1].motion": "constant_velocity", "targets[t1].velocity_mps": v})
        vals, _ = T.scope_variables(st, "scope3_propagation")
        assert (vals["R_min_scene"], vals["R_max_scene"]) == pytest.approx((lo, hi), rel=1e-14)
        assert vals["tau_max"] == pytest.approx(2 * hi / 299792458.0, rel=1e-14)
    # a later first instant t0 moves both ends
    st = L.set_fields(LAB, {"targets[t1].motion": "constant_velocity", "targets[t1].velocity_mps": 1.0, "record.t0_s": 10.0})
    vals, _ = T.scope_variables(st, "scope3_propagation")
    assert (vals["R_min_scene"], vals["R_max_scene"]) == pytest.approx((11.5, 36.5), rel=1e-14)
    # oscillating: mean +- amplitude; static: the range; several targets: the extreme over all enabled ones; a disabled target is ignored
    st = L.add_target(LAB, L.TargetSpec(id="t2", motion="static", range_m=40.0)) if hasattr(L, "TargetSpec") else LAB
    vals, _ = T.scope_variables(st, "scope3_propagation")
    assert (vals["R_min_scene"], vals["R_max_scene"]) == pytest.approx((1.5 - 3e-3, 40.0), rel=1e-14)
    assert vals["v_peak"] == pytest.approx(2 * math.pi * 0.2 * 3e-3, rel=1e-14)                  # the largest speed of the scene (the static target has none)
    off = L.set_fields(st, {"targets[t2].enabled": False})
    vals, _ = T.scope_variables(off, "scope3_propagation")
    assert vals["R_max_scene"] == pytest.approx(1.5 + 3e-3, rel=1e-14)


def test_the_direction_condition_reads_the_worst_target_of_several():
    base = L.set_fields(LAB, {"tx.pattern": "rectangular_aperture", "tx.pattern_width_m": 0.44})
    st = L.add_target(base, L.TargetSpec(id="t2", motion="static", range_m=3.0, azimuth_deg=100.0))
    assert status("scope2_tx", "pattern_direction", st).status == "NOT_SATISFIED"            # the second target is behind the antenna; the first is on the boresight
    st = L.add_target(base, L.TargetSpec(id="t2", motion="static", range_m=3.0, azimuth_deg=60.0))
    assert status("scope2_tx", "pattern_direction", st).status == "SATISFIED"
    # the exact edge: 90 degrees is the grazing plane that the engine accepts (u_x within 1e-12 of 0)
    st = L.set_fields(base, {"targets[t1].azimuth_deg": 90.0})
    assert status("scope2_tx", "pattern_direction", st).status == "SATISFIED"
    ap.RectangularAperturePattern(0.44, 0.22, LAM).power_pattern(ap.direction_from_angles(math.radians(90.0), 0.0))


def test_time_bandwidth_boundary_is_inclusive_like_the_engine():
    st = L.set_fields(L.default_state("scaled_educational"), {"generator.bandwidth_hz": 100.0, "generator.chirp_s": 1.0})
    w = C.build_waveform(st)
    assert w.bandwidth * w.cfg.Tc == 100.0
    assert ws.stationary_phase_prediction(w).model_validity_status == "MODEL_APPLICABLE"
    assert status("scope1_generation", "bt_product", st).status == "SATISFIED"


def test_sampling_boundary_is_exclusive_like_the_engine():
    st0 = L.set_fields(LAB, {"generator.spectrum_representation": "rf"})
    f_max = C.build_waveform(st0).f_max
    st = L.set_fields(st0, {"generator.spectrum_fs_hz": 2.0 * f_max})                     # fs = 2 f_max exactly: the guard refuses fs <= 2 f_max
    assert status("scope1_generation", "view_sampling", st).status == "NOT_SATISFIED"
    with pytest.raises(ws.WaveSpectrumRefusal):
        ws.signal_spectrum(C.build_waveform(st), 2.0 * f_max, representation="rf", n_samples=64)
    # one unit in the last place above the threshold is NOT decided by the engine the same way: the guard works on the ROUNDED instants k / f_s (waveform.sampling_guard documents a
    # band of relative width of order eps |t0| f_s around 2 f_max, 1e-16 here); a relative margin of 1e-9 is far outside it
    fs = 2.0 * f_max * (1.0 + 1.0e-9)
    st = L.set_fields(st0, {"generator.spectrum_fs_hz": fs})
    assert status("scope1_generation", "view_sampling", st).status == "SATISFIED"
    ws.signal_spectrum(C.build_waveform(st), fs, representation="rf", n_samples=64)


def _binary_scene():
    """f0 100 Hz, B 300 Hz, T_c 0.25 s, no idle: T_rep and the sampling rates are exact binary fractions, so that the boundaries are hit exactly."""
    return L.set_fields(L.default_state("scaled_educational"), {"generator.f0_hz": 100.0, "generator.bandwidth_hz": 300.0, "generator.chirp_s": 0.25, "generator.idle_s": 0.0,
                                                                  "generator.k_v_hz_per_v": 1000.0, "generator.spectrum_representation": "rf", "generator.spectrum_fs_hz": 1024.0,
                                                                  "generator.spectrum_n_samples": 256})


def test_window_coverage_boundary_is_inclusive_and_agrees_with_the_engine_record():
    st = _binary_scene()
    sp = ws.signal_spectrum(C.build_waveform(st), 1024.0, representation="rf", n_samples=256)
    assert sp.n_reps_in_record == 1.0
    assert status("scope1_generation", "window_covers_repetition", st).status == "SATISFIED"
    assert status("scope1_generation", "window_covers_repetition", L.set_fields(st, {"generator.spectrum_n_samples": 255})).status == "NOT_SATISFIED"


def test_memory_boundary_is_the_engines_modelling_bound():
    st = _binary_scene()
    maxs = ws.MAX_SAMPLES
    assert maxs == 1 << 22
    at = L.set_fields(st, {"generator.spectrum_fs_hz": float(4 * maxs), "generator.spectrum_n_samples": maxs})       # n_full = f_s T_rep = 2^22 exactly
    assert T.scope_variables(at, "scope1_generation")[0]["n_full"] == maxs
    assert status("scope1_generation", "sweep_fits_memory", at).status == "SATISFIED"
    sp = ws.signal_spectrum(C.build_waveform(at), float(4 * maxs), representation="rf", n_samples=maxs)
    assert sp.n_samples == maxs
    over = L.set_fields(st, {"generator.spectrum_fs_hz": float(4 * maxs + 4), "generator.spectrum_n_samples": 256})
    assert status("scope1_generation", "sweep_fits_memory", over).status == "NOT_SATISFIED"
    with pytest.raises(ws.WaveSpectrumRefusal):
        ws.signal_spectrum(C.build_waveform(over), float(4 * maxs + 4), representation="rf", n_samples=maxs + 1)


def test_aperture_boundary_is_inclusive_like_the_engine_and_far_field_boundary_is_strict():
    lam = C.pattern_wavelength_m(LAB)
    st = L.set_fields(LAB, {"tx.pattern": "rectangular_aperture", "tx.pattern_width_m": lam, "tx.pattern_height_m": 0.5})
    assert status("scope2_tx", "pattern_aperture", st).status == "SATISFIED"
    ap.RectangularAperturePattern(lam, 0.5, lam)                                          # exactly one wavelength is accepted by the engine
    r_ff = rq.far_field_distance(0.44, lam)
    st = L.set_fields(LAB, {"tx.pattern": "circular_aperture", "tx.pattern_diameter_m": 0.44, "targets[t1].motion": "static", "targets[t1].range_m": r_ff})
    res = status("scope2_tx", "far_field", st)
    assert res.value == 1.0 and res.status == "NOT_SATISFIED"                              # R > R_ff is strict: at R = R_ff the far field has not started
    assert status("scope3_propagation", "far_field_range", st).status == "NOT_SATISFIED"      # the same rule in scope 3
    st = L.set_fields(st, {"targets[t1].range_m": float(np.nextafter(r_ff, np.inf))})
    assert status("scope2_tx", "far_field", st).status == "SATISFIED"
    assert status("scope3_propagation", "far_field_range", st).status == "SATISFIED"


def test_the_one_decibel_policy_threshold_of_the_directivity_condition():
    st = L.set_fields(LAB, {"tx.pattern": "rectangular_aperture", "tx.pattern_width_m": 1.0, "tx.pattern_height_m": 0.5})
    d_pat = 10 * math.log10(ap.RectangularAperturePattern(1.0, 0.5, LAM).directivity())
    for off, ok in ((0.99, True), (1.01, False), (-0.99, True), (-1.01, False)):
        s = L.set_fields(st, {"tx.antenna_directivity_dbi": d_pat + off})
        assert (status("scope2_tx", "directivity_consistent", s).status == "SATISFIED") == ok, off


def test_the_first_order_doppler_and_narrowband_thresholds_are_the_stated_policies():
    sc = L.default_state("scaled_educational")
    for v, ok in ((9.0, True), (11.0, False)):                                            # beta = 0.009 and 0.011 against the 1e-2 policy
        st = L.set_fields(sc, {"targets[t1].motion": "constant_velocity", "targets[t1].velocity_mps": v})
        assert (status("scope3_propagation", "first_order_doppler", st).status == "SATISFIED") == ok
    for b, ok in ((50.0e6, True), (230.0e6, False)):                                      # fractional bandwidth 0.0232 and 0.0946 / 0.1 boundary: 230 MHz of (2.1475 + 0.115) GHz = 0.1017
        st = L.set_fields(LAB, {"tx.pattern": "circular_aperture", "tx.pattern_diameter_m": 0.44, "generator.bandwidth_hz": b})
        frac = b / (2.1475e9 + b / 2)
        assert (status("scope2_tx", "narrowband_pattern", st).status == "SATISFIED") == (frac <= 0.1) == ok
