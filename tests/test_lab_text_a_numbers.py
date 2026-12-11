"""A1a_text - the predicates, derived quantities, control effects and experiments of scopes 1-3 (fmcwsim/lab_text_a.py) against the ENGINE: every validity condition flips exactly
where the engine accepts or refuses (or, for a MODEL / ADVISORY condition, exactly where the stated quantity crosses its stated threshold); every number that a control effect or an
experiment prints is reproduced by direct fmcwsim calls. SYNTHETIC."""
import itertools
import math

import numpy as np
import pytest

from fmcwsim import antenna as an
from fmcwsim import antenna_pattern as ap
from fmcwsim import dsp_radar as dr
from fmcwsim import dsp_sfcw as sf
from fmcwsim import lab_chain as C
from fmcwsim import motion_scene as ms
from fmcwsim import motion_target as mt
from fmcwsim import moving_target as mv
from fmcwsim import radar_equation as rq
from fmcwsim import target as tg
from fmcwsim import transmitter as tx
from fmcwsim import tx_chain as ch
from fmcwsim import wave_spectrum as ws
from fmcwsim import waveform as wf
from test_lab_text_a_common import EPS, L, T, make_state

LAB = L.default_state()
LAM = 299792458.0 / 2.1475e9


def status(sid, key, state):
    return {r.key: r for r in T.evaluate_validity(sid, state)}[key]


def S(*items, scale="lab_class_example"):
    return make_state(*items, scale=scale)


# ====================================================================================================== scope 1 predicates against the engine
@pytest.mark.parametrize("rep,fc", [("rf", None), ("envelope", None), ("baseband", None), ("envelope", 2.1475e9)])
def test_view_sampling_flips_exactly_where_the_engine_refuses(rep, fc):
    base = [("generator.spectrum_representation", rep)]
    if fc is not None:
        base.append(("generator.spectrum_f_c_hz", fc))
    st0 = S(*base)
    vals, _ = T.scope_variables(st0, "scope1_generation")
    thr = 2.0 * vals["f_dev_view"]
    w = C.build_waveform(st0)
    for factor, accepted in ((1.001, True), (0.999, False)):
        st = L.set_fields(st0, {"generator.spectrum_fs_hz": factor * thr})
        res = status("scope1_generation", "view_sampling", st)
        assert (res.status == "SATISFIED") == accepted
        kw = {"f_c_hz": fc if fc is not None else ws.baseband_carrier(w)} if rep == "envelope" else {}
        try:
            ws.signal_spectrum(w, factor * thr, representation=rep, n_samples=64, strict=True, **kw)
            engine_accepts = True
        except ws.WaveSpectrumRefusal:
            engine_accepts = False
        assert engine_accepts == accepted, (rep, fc, factor)


def test_the_window_coverage_and_memory_conditions_use_the_engines_record_composition():
    st = S(("generator.spectrum_representation", "rf"), ("generator.spectrum_fs_hz", 20000.0), ("generator.spectrum_n_samples", 490), scale="scaled_educational")
    w = C.build_waveform(st)
    sp = ws.signal_spectrum(w, 20000.0, representation="rf", n_samples=490)
    vals, _ = T.scope_variables(st, "scope1_generation")
    assert vals["cover"] == pytest.approx(sp.n_reps_in_record, rel=1e-14) and vals["cover"] == pytest.approx(2.0)
    assert vals["T_obs_view"] == pytest.approx(sp.t_obs_s, rel=1e-15)
    assert status("scope1_generation", "window_covers_repetition", st).status == "SATISFIED"
    short = L.set_fields(st, {"generator.spectrum_n_samples": 100})
    assert status("scope1_generation", "window_covers_repetition", short).status == "NOT_SATISFIED"
    # memory: the engine refuses a record above its modelling bound; the predicate says the same
    big = L.set_fields(st, {"generator.spectrum_fs_hz": 1.0e9})
    assert status("scope1_generation", "sweep_fits_memory", big).status == "NOT_SATISFIED"
    with pytest.raises(ws.WaveSpectrumRefusal):
        ws.signal_spectrum(w, 1.0e9, representation="rf", n_reps=1)
    assert status("scope1_generation", "sweep_fits_memory", st).status == "SATISFIED"
    n_full = T.scope_variables(big, "scope1_generation")[0]["n_full"]
    assert n_full == pytest.approx(1.0e9 * 12.25e-3) and n_full > ws.MAX_SAMPLES


def test_the_time_bandwidth_condition_flips_at_the_engines_policy_threshold():
    for tc, applicable in ((0.0249, False), (0.0251, True)):
        st = S(("generator.bandwidth_hz", 4000.0), ("generator.f0_hz", 1000.0), ("generator.chirp_s", tc), ("generator.k_v_hz_per_v", 1000.0), scale="scaled_educational")
        res = status("scope1_generation", "bt_product", st)
        pred = ws.stationary_phase_prediction(C.build_waveform(st))
        assert (res.status == "SATISFIED") == (pred.model_validity_status == "MODEL_APPLICABLE") == applicable
        assert res.value == pytest.approx(4000.0 * tc, rel=1e-14)
    assert status("scope1_generation", "bt_product", S(("generator.kind", "cw"))).status == "NOT_APPLICABLE"


def test_the_phase_model_condition_is_exactly_the_L_PHASE_MODEL_finding_for_all_sixteen_pairs():
    for kind, model in itertools.product(("cw", "sawtooth", "triangle", "sfcw"), ("vco", "reset", "continuous", "coherent")):
        st = L.default_state()
        st = L.set_fields(st, {"generator.kind": kind, "generator.phase_model": model})
        res = status("scope1_generation", "phase_model_pair", st)
        refused = any(f.id == "L-PHASE-MODEL" and f.block == "B1" for f in L.validate(st).findings)
        assert (res.status == "NOT_SATISFIED") == refused, (kind, model)
    # and the engine really refuses an example pair
    with pytest.raises(ValueError):
        wf.CWWaveform(1e3).phase(np.array([0.0]), model="reset")


def test_the_sfcw_conditions_flip_where_the_sfcw_plan_refuses():
    base = dict([("generator.kind", "sfcw"), ("generator.f0_hz", 1000.0), ("generator.sfcw_step_hz", 500.0), ("generator.sfcw_n_steps", 8), ("generator.sfcw_t_step_s", 2.5e-3)])
    for R, ok_unamb in ((0.5, True), (1.5, False)):                                  # c = 1000 m/s: c / (2 df) = 1 m
        st = L.set_fields(L.default_state("scaled_educational"), {**base, "targets[t1].range_m": R, "targets[t1].osc_amplitude_m": 0.0})
        res = status("scope1_generation", "sfcw_unambiguous", st)
        w = C.build_waveform(st)
        try:
            sf.SfcwPlan.from_waveform(w, phase_convention="continuous", settle_s=1.0e-3, max_range_m=R, c_mps=1000.0)
            plan_ok = True
        except sf.SfcwRefusal as e:
            assert e.parameter == "max_range_m"
            plan_ok = False
        assert (res.status == "SATISFIED") == plan_ok == ok_unamb
    for R, ok_dwell in ((0.1, True), (0.5, True), (2.0, False)):                    # 2 R / c = 4 ms > 2.5 ms for R = 2 m (the unambiguous condition is a separate matter)
        st = L.set_fields(L.default_state("scaled_educational"), {**base, "targets[t1].range_m": R, "targets[t1].osc_amplitude_m": 0.0})
        res = status("scope1_generation", "sfcw_dwell_settling", st)
        w = C.build_waveform(st)
        tau = 2 * R / 1000.0
        try:
            sf.SfcwPlan(w.f0, w.df, w.N, w.T_step, "continuous", settle_s=tau * (1 + 1e-9), max_range_m=0.0, c_mps=1000.0)    # the settled window starts after the delay (R_max set to 0: only the dwell rule)
            plan_ok = tau * (1 + 1e-9) < w.T_step
        except sf.SfcwRefusal as e:
            assert e.parameter == "settle_s"
            plan_ok = False
        assert (res.status == "SATISFIED") == plan_ok == ok_dwell
    assert status("scope1_generation", "sfcw_dwell_settling", LAB).status == "NOT_APPLICABLE"


# ====================================================================================================== scope 2 predicates
def test_the_aperture_condition_is_the_engines_one_wavelength_refusal():
    lam = LAM
    for factor, ok in ((0.999, False), (1.001, True)):
        for kind, fields in (("rectangular_aperture", ("tx.pattern_width_m",)), ("circular_aperture", ("tx.pattern_diameter_m",))):
            st = L.set_fields(LAB, {"tx.pattern": kind, fields[0]: factor * lam, **({"tx.pattern_height_m": 0.5} if kind.startswith("rect") else {})})
            res = status("scope2_tx", "pattern_aperture", st)
            try:
                if kind.startswith("rect"):
                    ap.RectangularAperturePattern(factor * lam, 0.5, lam)
                else:
                    ap.CircularAperturePattern(factor * lam, lam)
                engine = True
            except ap.PatternRefusal:
                engine = False
            assert (res.status == "SATISFIED") == engine == ok, (kind, factor)
    assert status("scope2_tx", "pattern_aperture", LAB).status == "NOT_APPLICABLE"


def test_the_direction_condition_is_the_front_half_space_of_the_pattern():
    pat = ap.RectangularAperturePattern(0.44, 0.22, LAM)
    for az, ok in ((89.0, True), (91.0, False), (-120.0, False), (0.0, True)):
        st = L.set_fields(LAB, {"tx.pattern": "rectangular_aperture", "tx.pattern_width_m": 0.44, "targets[t1].azimuth_deg": az})
        res = status("scope2_tx", "pattern_direction", st)
        try:
            pat.power_pattern(ap.direction_from_angles(math.radians(az), 0.0))
            engine = True
        except ap.PatternRefusal as e:
            assert e.parameter == "direction"
            engine = False
        assert (res.status == "SATISFIED") == engine == ok, az


def test_far_field_and_directivity_consistency_use_the_engine_numbers():
    st = L.set_fields(LAB, {"tx.pattern": "rectangular_aperture", "tx.pattern_width_m": 1.0, "tx.pattern_height_m": 0.5})
    vals, _ = T.scope_variables(st, "scope2_tx")
    r_ff = rq.far_field_distance(1.0, LAM)
    assert vals["R_far_field"] == pytest.approx(r_ff, rel=1e-14) and r_ff == pytest.approx(2 * 1.0 ** 2 / LAM, rel=1e-14)
    assert vals["R_far_margin"] == pytest.approx(vals["R_min_scene"] / r_ff, rel=1e-14)
    assert status("scope2_tx", "far_field", st).status == "NOT_SATISFIED"                         # 1.5 m < 14.3 m
    far = L.set_fields(st, {"targets[t1].range_m": 20.0})
    assert status("scope2_tx", "far_field", far).status == "SATISFIED"
    # the declared directivity (20 dBi default) against the pattern's own D = 4 pi / Omega (engine quadrature)
    d_pat = ap.RectangularAperturePattern(1.0, 0.5, LAM).directivity()
    assert vals["D_pattern_dbi"] == pytest.approx(10 * math.log10(d_pat), rel=1e-14)
    res = status("scope2_tx", "directivity_consistent", st)
    assert res.value == pytest.approx(20.0 - 10 * math.log10(d_pat), rel=1e-12)
    assert (res.status == "SATISFIED") == (abs(res.value) <= 1.0)
    match = L.set_fields(st, {"tx.antenna_directivity_dbi": 10 * math.log10(d_pat) + 0.5})
    assert status("scope2_tx", "directivity_consistent", match).status == "SATISFIED"
    assert status("scope2_tx", "directivity_consistent", L.set_fields(st, {"tx.chain_declared": False})).status == "NOT_APPLICABLE"


def test_the_narrowband_condition_is_the_fractional_bandwidth_of_the_engine_waveform():
    st = L.set_fields(LAB, {"tx.pattern": "circular_aperture", "tx.pattern_diameter_m": 0.44})
    res = status("scope2_tx", "narrowband_pattern", st)
    w = C.build_waveform(st)
    frac = (w.f_max - w.f_min) / (0.5 * (w.f_min + w.f_max))
    assert res.value == pytest.approx(frac, rel=1e-14) and res.status == "NOT_SATISFIED"            # 505 MHz of 2.4 GHz is 21 percent
    narrow = L.set_fields(st, {"generator.bandwidth_hz": 50.0e6})
    assert status("scope2_tx", "narrowband_pattern", narrow).status == "SATISFIED"
    # the stated reason: the beamwidth scales as lambda, i.e. by f_max / f_min - 1 across the sweep (exact for the small-angle width)
    lo = ap.CircularAperturePattern(0.44, 299792458.0 / w.f_min).beamwidth_3db("azimuth")
    hi = ap.CircularAperturePattern(0.44, 299792458.0 / w.f_max).beamwidth_3db("azimuth")
    assert lo / hi - 1.0 == pytest.approx(w.f_max / w.f_min - 1.0, rel=0.02)


# ====================================================================================================== scope 3 predicates
def test_refusal_conditions_are_exactly_the_laboratory_refusals_by_named_parameter():
    for path, value, parameter, key in (("propagation.delay_model", "first_order", "delay_model", "delay_model_exact"), ("propagation.delay_model", "stop_and_hop", "delay_model", "delay_model_exact"),
                                        ("propagation.clutter", "requested", "clutter", "no_clutter")):
        st = L.set_fields(LAB, {path: value})
        assert status("scope3_propagation", key, st).status == "NOT_SATISFIED"
        rep = L.validate(st)
        assert any(f.parameter == parameter and f.status == "REFUSED" and f.block == "B3" for f in rep.findings)
        assert not rep.blocks["B3"].runnable
    for key in ("delay_model_exact", "no_clutter"):
        assert status("scope3_propagation", key, LAB).status == "SATISFIED"


def test_subluminal_and_positive_range_follow_the_engine_refusals():
    sc = L.default_state("scaled_educational")
    for v, ok in ((900.0, True), (1500.0, False)):
        st = L.set_fields(sc, {"targets[t1].motion": "constant_velocity", "targets[t1].velocity_mps": v})
        res = status("scope3_propagation", "subluminal", st)
        try:
            mv.MovingEcho(tx.Transmitter(wf.CWWaveform(1e3), tx.TxConfig(0, 0, 50.0), 1.0), mv.MovingPointTarget(1.0, v), c=1000.0)
            engine = True
        except ValueError:
            engine = False
        assert (res.status == "SATISFIED") == engine == ok
    chain = ch.TransmitChain(wf.CWWaveform(1e3), tx.TxConfig(0, 0, 50.0), an.AntennaConfig(), 1.0)
    for R, ok in ((0.0, False), (0.5, True)):
        st = L.set_fields(LAB, {"targets[t1].motion": "static", "targets[t1].range_m": R})
        res = status("scope3_propagation", "range_positive", st)
        try:
            rq.RadarEquation(chain, tg.PointTarget(R, 1.0), 1.0)
            engine = True
        except ValueError:
            engine = False
        assert (res.status == "SATISFIED") == engine == ok


def test_first_order_doppler_condition_is_the_relative_error_of_the_formula():
    for v in (5.0, 20.0):                                                             # beta = 0.005 and 0.02 in the scaled scene (c = 1000 m/s)
        beta = v / 1000.0
        st = L.set_fields(L.default_state("scaled_educational"), {"targets[t1].motion": "constant_velocity", "targets[t1].velocity_mps": v})
        res = status("scope3_propagation", "first_order_doppler", st)
        first = dr.doppler_from_velocity(v, 1000.0 / 1000.0)                             # lambda = c / f = 1 m at 1 kHz
        exact = dr.doppler_exact(v, 1000.0, 1000.0)
        rel = abs(first / exact - 1.0)
        assert rel == pytest.approx(beta, rel=1e-12)                                      # the relative error of the first-order formula IS beta (DERIVED)
        assert res.value == pytest.approx(beta, rel=1e-12)
        assert (res.status == "SATISFIED") == (rel <= 1e-2)


def test_range_alias_and_far_field_use_the_engine_numbers():
    sc = L.default_state("scaled_educational")                                          # T_rep 12.25 ms, c = 1000 m/s
    w = C.build_waveform(sc)
    assert T.scope_variables(sc, "scope3_propagation")[0]["R_period"] == pytest.approx(tg.repetition_range_period(w, 1000.0), rel=1e-15)
    for R, ok in ((2.0, True), (7.0, False)):
        st = L.set_fields(sc, {"targets[t1].range_m": R, "targets[t1].osc_amplitude_m": 0.0})
        assert (status("scope3_propagation", "range_alias", st).status == "SATISFIED") == ok
    st = L.set_fields(LAB, {"tx.pattern": "circular_aperture", "tx.pattern_diameter_m": 0.44})
    res = status("scope3_propagation", "far_field_range", st)
    assert res.value == pytest.approx(1.497 / rq.far_field_distance(0.44, LAM), rel=1e-12)
    assert status("scope3_propagation", "far_field_range", LAB).status == "NOT_APPLICABLE"
    cw = L.set_fields(LAB, {"generator.kind": "cw"})
    assert status("scope3_propagation", "range_alias", cw).status == "NOT_APPLICABLE"          # CW has no repetition range


def test_the_sfcw_echo_in_dwell_condition_of_scope_3():
    base = {"generator.kind": "sfcw", "generator.f0_hz": 1000.0, "generator.sfcw_step_hz": 500.0, "generator.sfcw_n_steps": 8, "generator.sfcw_t_step_s": 2.5e-3, "targets[t1].osc_amplitude_m": 0.0}
    for R, ok in ((0.1, True), (2.0, False)):
        st = L.set_fields(L.default_state("scaled_educational"), {**base, "targets[t1].range_m": R})
        assert (status("scope3_propagation", "echo_in_dwell", st).status == "SATISFIED") == ok


# ====================================================================================================== derived quantities against the engine
def test_scope_1_derived_values_are_the_engines():
    d = T.derived_values("scope1_generation", LAB)
    w = C.build_waveform(LAB)
    assert (d["f_min"], d["f_max"], d["span"], d["t_rep"]) == (w.f_min, w.f_max, w.bandwidth, w.T_rep)
    assert d["slope"] == w.cfg.slope == 25.25e9 and d["voltage_swing"] == pytest.approx(5.0) and d["bt_product"] == pytest.approx(505e6 * 0.02)
    assert d["wavelength"] == pytest.approx(dr.wavelength(w.f_min, 299792458.0), rel=1e-15)
    assert d["range_resolution"] == pytest.approx(dr.range_resolution(w.cfg.slope, w.cfg.Tc, 299792458.0), rel=1e-14)
    assert d["unambiguous_range"] is None                                              # not a stepped waveform
    sfcw = L.set_fields(LAB, {"generator.kind": "sfcw"})
    ds = T.derived_values("scope1_generation", sfcw)
    plan = sf.SfcwPlan.from_waveform(C.build_waveform(sfcw), phase_convention="continuous", settle_s=1e-6, max_range_m=5.0)
    assert ds["range_resolution"] == pytest.approx(plan.resolution_cell_m, rel=1e-14) and ds["unambiguous_range"] == pytest.approx(plan.unambiguous_range_m, rel=1e-14)
    assert ds["t_rep"] == pytest.approx(plan.t_sweep_s) == pytest.approx(0.05) and ds["slope"] is None
    assert 0.29 < ds["range_resolution"] < 0.30 and ds["unambiguous_range"] == pytest.approx(29.68, abs=0.01)
    cw = T.derived_values("scope1_generation", L.set_fields(LAB, {"generator.kind": "cw"}))
    assert cw["span"] == 0.0 and cw["range_resolution"] is None and math.isinf(cw["t_rep"])


def test_scope_2_derived_values_are_the_transmit_chain_budget():
    st = L.set_fields(LAB, {"tx.pattern": "rectangular_aperture", "tx.pattern_width_m": 0.44})
    d = T.derived_values("scope2_tx", st)
    chain = ch.TransmitChain(wf.make_waveform(wf.example_lab_like()), tx.TxConfig(13.0, 0.7, 50.0), an.AntennaConfig(20.0, 0.8), A_in=0.3)
    b = chain.budget()
    for key, val in (("a_in", b.A_in), ("a_out", b.A_out), ("p_in", b.P_in), ("p_t", b.P_t), ("p_rad", b.P_rad), ("p_loss", b.P_loss), ("eirp", b.eirp), ("gain_pa_db", 13.0), ("gain_t_dbi", b.gain_t_dbi)):
        assert d[key] == pytest.approx(val, rel=1e-13), key
    assert d["eirp_dbm"] == pytest.approx(b.dbm("eirp"), rel=1e-13) and d["p_t_dbm"] == pytest.approx(b.dbm("P_t"), rel=1e-13)
    assert d["u_max"] == pytest.approx(b.eirp / (4 * math.pi), rel=1e-13)
    pat = ap.RectangularAperturePattern(0.44, 0.22, LAM)
    assert d["hpbw_az"] == pytest.approx(pat.beamwidth_3db("azimuth"), rel=1e-13) and d["hpbw_el"] == pytest.approx(pat.beamwidth_3db("elevation"), rel=1e-13)
    assert d["d_pattern_dbi"] == pytest.approx(10 * math.log10(pat.directivity()), rel=1e-13) and d["r_far_field"] == pytest.approx(rq.far_field_distance(0.44, LAM), rel=1e-14)
    assert b.eirp == pytest.approx(1.4365888667775937, rel=1e-13)


def test_scope_3_derived_values_are_the_engines():
    d = T.derived_values("scope3_propagation", LAB)
    R_lo, R_hi = 1.5 - 3e-3, 1.5 + 3e-3
    assert d["tau_min"] == pytest.approx(tg.round_trip_delay(R_lo, 299792458.0), rel=1e-14) and d["tau_max"] == pytest.approx(tg.round_trip_delay(R_hi, 299792458.0), rel=1e-14)
    peak = mt.SinusoidalTrajectory(1.5, 3e-3, 0.2, 0.8).max_speed
    assert d["v_peak"] == pytest.approx(peak, rel=1e-14)
    assert d["f_d_peak"] == pytest.approx(abs(dr.doppler_from_velocity(peak, LAM)), rel=1e-13) and d["f_d_peak"] == pytest.approx(0.054, abs=5e-4)       # "0.054 Hz" of the plot text
    assert d["beat_static_min"] == pytest.approx(25.25e9 * 2 * R_lo / 299792458.0, rel=1e-12) and d["beat_static_max"] > d["beat_static_min"]
    assert d["r_period"] == pytest.approx(299792458.0 * 0.02 / 2, rel=1e-15)
    assert d["eirp"] == pytest.approx(1.4365888667775937, rel=1e-13) and d["r_far_field"] is None and d["lam"] == pytest.approx(LAM, rel=1e-14)
    # the range equation at the mean range of the first target, through the engine directly (Gamma = 0.7 exp(0.9 j), sigma_ref = 1 m^2 of the default target)
    chain = ch.TransmitChain(wf.make_waveform(wf.example_lab_like()), tx.TxConfig(13.0, 0.7, 50.0), an.AntennaConfig(20.0, 0.8), A_in=0.3)
    eq = rq.RadarEquation(chain, tg.PointTarget(1.5, 0.7 * np.exp(0.9j)), 1.0, 299792458.0)
    assert d["r_first"] == 1.5 and d["q_t_first"] == pytest.approx(eq.power_density_at_target, rel=1e-13) and d["q_b_first"] == pytest.approx(eq.power_density_at_radar, rel=1e-13)
    assert d["a_b_first"] == pytest.approx(eq.wave_amplitude_at_radar, rel=1e-13)
    tau = tg.round_trip_delay(1.5, 299792458.0)
    assert d["phase_cw_first"] == pytest.approx((2 * math.pi * 2.1475e9 * tau) % (2 * math.pi), abs=1e-6)       # 8 eps |phi| ~ 1e-13 rad for the products; margin for the reduction
    assert 0.0 <= d["phase_cw_first"] < 2 * math.pi
    # a transmit pattern enters through the effective reflection (the factor f_t of the first target), exactly as in the radar equation of the engine
    st = L.set_fields(LAB, {"tx.pattern": "circular_aperture", "tx.pattern_diameter_m": 0.44, "targets[t1].azimuth_deg": 10.0})
    dp = T.derived_values("scope3_propagation", st)
    f10 = ap.CircularAperturePattern(0.44, LAM).power_pattern(ap.direction_from_angles(math.radians(10.0), 0.0))
    assert dp["q_t_first"] == pytest.approx(d["q_t_first"], rel=1e-13)                                  # the density at the target does not depend on Gamma
    assert dp["q_b_first"] / d["q_b_first"] == pytest.approx(f10, rel=1e-12)                            # the backscattered density carries sigma = |Gamma_eff|^2 sigma_ref, |Gamma_eff|^2 = f_t |Gamma|^2


# ====================================================================================================== control effects: the printed claims
def test_k_v_and_v0_change_only_the_voltage_trace():
    t = np.linspace(0.0, 0.05, 2001)
    base = wf.example_lab_like()
    import dataclasses
    other = dataclasses.replace(base, K_v=5.0e7, V0=1.0)
    f1, f2 = wf.inst_frequency(t, base), wf.inst_frequency(t, other)
    assert np.max(np.abs(f1 - f2)) <= 2 * np.spacing(base.f_max)                       # identical up to the unit in the last place of 2.65 GHz (4.8e-7 Hz)
    v1, v2 = wf.control_voltage(t, base), wf.control_voltage(t, other)
    assert np.max(np.abs(v1 - v2)) > 1.0 and other.V_pp == pytest.approx(base.V_pp * 101e6 / 5e7)
    for path, val in (("generator.k_v_hz_per_v", 5.0e7), ("generator.v0_v", 1.0)):
        assert not T.CONTROL_EFFECTS["scope1_generation"][[e.path for e in T.CONTROL_EFFECTS["scope1_generation"]].index(path)].numerically_downstream


def test_carrier_bandwidth_ramp_and_idle_effects():
    import dataclasses
    base = wf.example_lab_like()
    c = 299792458.0
    # f0: wavelength, Doppler and phase rate move; slope, resolution, static beat do not
    up = dataclasses.replace(base, f0=base.f0 + 4.0e8)
    assert dr.wavelength(up.f0, c) / dr.wavelength(base.f0, c) == pytest.approx(base.f0 / up.f0, rel=1e-14)
    assert dr.doppler_from_velocity(1.0, dr.wavelength(up.f0, c)) / dr.doppler_from_velocity(1.0, dr.wavelength(base.f0, c)) == pytest.approx(up.f0 / base.f0, rel=1e-14)
    assert up.slope == base.slope and dr.range_resolution_bandwidth(up.B, c) == dr.range_resolution_bandwidth(base.B, c)
    assert dr.beat_frequency(1.5, 0.0, up.slope, 0.1, c) == dr.beat_frequency(1.5, 0.0, base.slope, 0.2, c)
    # B: slope, beat proportional; resolution inverse
    half = dataclasses.replace(base, B=base.B / 2)
    assert half.slope == base.slope / 2 and dr.range_resolution_bandwidth(half.B, c) == pytest.approx(2 * dr.range_resolution_bandwidth(base.B, c), rel=1e-15)
    assert dr.beat_frequency(1.5, 0.0, half.slope, 0.1, c) == pytest.approx(0.5 * dr.beat_frequency(1.5, 0.0, base.slope, 0.1, c), rel=1e-15)
    assert base.slope == pytest.approx(25.25e9) and half.slope == pytest.approx(12.625e9)               # the numbers of the experiment 'halve_bandwidth'
    assert dr.range_resolution_bandwidth(base.B, c) == pytest.approx(0.297, abs=5e-4) and dr.range_resolution_bandwidth(half.B, c) == pytest.approx(0.594, abs=5e-4)
    # T_c: slope inverse, resolution unchanged, the Doppler Nyquist velocity falls with T_rep
    long_ = dataclasses.replace(base, Tc=2 * base.Tc)
    assert long_.slope == base.slope / 2 and dr.range_resolution_bandwidth(long_.B, c) == dr.range_resolution_bandwidth(base.B, c)
    assert dr.doppler_nyquist_velocity(0.14, long_.T_rep) == pytest.approx(dr.doppler_nyquist_velocity(0.14, base.T_rep) / 2, rel=1e-15)
    # idle: T_rep grows, the duty falls, the ramp is the same
    idle = dataclasses.replace(base, T_idle=base.Tc / 4)
    assert idle.T_rep == pytest.approx(1.25 * base.T_rep) and ws.stationary_phase_prediction(wf.make_waveform(idle)).ramp_power_fraction == pytest.approx(0.8, rel=1e-14)
    t = np.linspace(0, base.Tc, 100, endpoint=False)
    assert np.array_equal(wf.inst_frequency(t, idle), wf.inst_frequency(t, base))


def test_phase_model_effect_is_a_ninety_degree_jump_in_the_scaled_scene():
    sc = wf.example_scaled("sawtooth")
    w = wf.make_waveform(sc)
    t = np.array([sc.T_rep])
    assert (wf.phase_analytic(t, sc, "vco", 0.0) - wf.phase_analytic(t, sc, "reset", 0.0))[0] % (2 * math.pi) == pytest.approx(math.pi / 2, abs=1e-9)      # 32.25 cycles: a quarter cycle
    tt = np.linspace(0.0, 0.05, 400)
    assert np.array_equal(w.inst_frequency(tt), wf.inst_frequency(tt, sc))                                          # the frequency law does not depend on the phase model
    assert wf.phase_per_repetition(sc) / (2 * math.pi) == pytest.approx(32.25, rel=1e-15)


def test_tx_control_effects_are_the_printed_ratios():
    w = wf.CWWaveform(1e3)
    a = ch.TransmitChain(w, tx.TxConfig(13.0, 0.7, 50.0), an.AntennaConfig(20.0, 0.8), A_in=0.3).budget()
    up = ch.TransmitChain(w, tx.TxConfig(19.0, 0.7, 50.0), an.AntennaConfig(20.0, 0.8), A_in=0.3).budget()
    assert up.A_out / a.A_out == pytest.approx(1.995, abs=5e-4) and up.P_t / a.P_t == pytest.approx(3.98, abs=5e-3) and up.eirp / a.eirp == pytest.approx(3.98, abs=5e-3)
    half = ch.TransmitChain(w, tx.TxConfig(13.0, 0.7, 50.0), an.AntennaConfig(20.0, 0.4), A_in=0.3).budget()
    assert half.eirp / a.eirp == pytest.approx(0.5, rel=1e-13) and half.P_rad / a.P_rad == pytest.approx(0.5, rel=1e-13) and half.P_t == a.P_t and half.A_out == a.A_out
    assert a.P_loss / a.P_t == pytest.approx(0.2) and half.P_loss / half.P_t == pytest.approx(0.6)
    assert 10 * math.log10(half.eirp / a.eirp) == pytest.approx(-3.0103, abs=1e-4)
    # a_in scales the voltage and the power by its square; r_load: powers scale as 1/R at fixed voltage, the voltage is unchanged
    big = ch.TransmitChain(w, tx.TxConfig(13.0, 0.7, 50.0), an.AntennaConfig(20.0, 0.8), A_in=0.6).budget()
    assert big.A_out / a.A_out == pytest.approx(2.0) and big.P_t / a.P_t == pytest.approx(4.0)
    r100 = ch.TransmitChain(w, tx.TxConfig(13.0, 0.7, 100.0), an.AntennaConfig(20.0, 0.8), A_in=0.3).budget()
    assert r100.A_out == a.A_out and r100.P_t / a.P_t == pytest.approx(0.5) and r100.eirp / a.eirp == pytest.approx(0.5)
    chain_a = ch.TransmitChain(w, tx.TxConfig(13.0, 0.7, 50.0), an.AntennaConfig(20.0, 0.8), A_in=0.3)
    chain_r = ch.TransmitChain(w, tx.TxConfig(13.0, 0.7, 100.0), an.AntennaConfig(20.0, 0.8), A_in=0.3)
    qa = rq.RadarEquation(chain_a, tg.PointTarget(3.0, 0.7), 1.0).power_density_at_radar
    qr = rq.RadarEquation(chain_r, tg.PointTarget(3.0, 0.7), 1.0).power_density_at_radar
    assert qr / qa == pytest.approx(0.5, rel=1e-13)
    # directivity: the same number of dB, the radiated power unchanged
    d30 = ch.TransmitChain(w, tx.TxConfig(13.0, 0.7, 50.0), an.AntennaConfig(30.0, 0.8), A_in=0.3).budget()
    assert d30.P_rad == a.P_rad and 10 * math.log10(d30.eirp / a.eirp) == pytest.approx(10.0, abs=1e-12)


def test_the_target_angle_does_not_change_the_propagation_delay_but_the_pattern_weight():
    base = L.set_fields(LAB, {"tx.pattern": "circular_aperture", "tx.pattern_diameter_m": 0.44})
    delays, amps = [], []
    for az in (0.0, 10.0):
        st = L.set_fields(base, {"targets[t1].azimuth_deg": az})
        cfg, effs = C.build_scene(st, rx_factors=False)
        res = ms.simulate(cfg, np.array([0.004, 0.012]))
        delays.append(res.stage3.delays_s.copy())
        amps.append(res.stage3.power_densities.copy())
    assert np.array_equal(delays[0], delays[1])                                          # B3 does not read the angles (lab_core)
    ratio = amps[1] / amps[0]
    f10 = ap.CircularAperturePattern(0.44, LAM).power_pattern(ap.direction_from_angles(math.radians(10.0), 0.0))
    assert np.allclose(ratio, f10, rtol=1e-12)                                          # the echo POWER density scales with F (Gamma_eff = Gamma sqrt(F))
    assert 10 * math.log10(f10) == pytest.approx(-3.44, abs=0.01)                      # "about -3.4 dB" of the experiment text
    assert 2 * math.degrees(math.asin(0.514497 * LAM / 0.44)) / 2 == pytest.approx(9.39, abs=0.01)         # the half-power direction "9.4 degrees"


def test_propagation_and_target_control_effects():
    c = 299792458.0
    # c: delay and wavelength scale together; S tau scales as 1/c
    assert tg.round_trip_delay(1.5, 1000.0) / tg.round_trip_delay(1.5, c) == pytest.approx(c / 1000.0, rel=1e-14)
    S_ = 25.25e9
    assert S_ * tg.round_trip_delay(1.5, c) == pytest.approx(252.67, abs=0.01)           # "about -252.7 Hz" (the printed example)
    assert S_ * tg.round_trip_delay(3.0, c) == pytest.approx(505.35, abs=0.01) and tg.round_trip_delay(1.5, c) == pytest.approx(10.007e-9, abs=1e-12)
    assert tg.round_trip_delay(3.0, c) == pytest.approx(20.014e-9, abs=1e-12)
    # the velocity: the Doppler of the printed example
    assert abs(dr.doppler_from_velocity(1.0, LAM)) == pytest.approx(14.33, abs=0.01)
    # oscillation: peak speed, peak Doppler, phase excursion, delay swing
    for x_r, f_dop, phase in ((3e-3, 0.054, 0.270), (0.03, 0.540, 2.700)):
        tr = mt.SinusoidalTrajectory(1.5, x_r, 0.2, 0.8)
        assert tr.max_speed == pytest.approx(2 * math.pi * 0.2 * x_r)
        assert abs(dr.doppler_from_velocity(tr.max_speed, LAM)) == pytest.approx(f_dop, abs=6e-4)
        assert 4 * math.pi * x_r / LAM == pytest.approx(phase, abs=1e-3)
    assert 4 * math.pi * 0.03 / LAM == pytest.approx(2.70, abs=0.005)
    assert 37.0e-3 < mt.SinusoidalTrajectory(1.5, 0.03, 0.2, 0.8).max_speed < 38.0e-3                        # "37.7 mm/s"
    # reflection magnitude and the cross-section: the echo power density scales with |Gamma|^2 sigma_ref
    chain = ch.TransmitChain(wf.make_waveform(wf.example_lab_like()), tx.TxConfig(13.0, 0.7, 50.0), an.AntennaConfig(20.0, 0.8), A_in=0.3)
    q1 = rq.RadarEquation(chain, tg.PointTarget(2.0, 0.5), 1.0).power_density_at_radar
    q2 = rq.RadarEquation(chain, tg.PointTarget(2.0, 1.0), 1.0).power_density_at_radar
    q3 = rq.RadarEquation(chain, tg.PointTarget(2.0, 0.5), 10.0).power_density_at_radar
    assert q2 / q1 == pytest.approx(4.0, rel=1e-13) and q3 / q1 == pytest.approx(10.0, rel=1e-13)
    # the scaled scene: the delay of a target at 1.5 m is 3 ms
    assert tg.round_trip_delay(1.5, 1000.0) == pytest.approx(3.0e-3, rel=1e-14)


# ====================================================================================================== experiments: the printed numbers
def test_scope_1_experiment_numbers():
    ex = {e.key: e for e in T.EXPERIMENTS["scope1_generation"]}
    st = L.set_fields(L.default_state(ex["halve_bandwidth"].base), dict(ex["halve_bandwidth"].set))
    d = T.derived_values("scope1_generation", st)
    assert d["slope"] == pytest.approx(12.625e9) and d["range_resolution"] == pytest.approx(0.5937, abs=1e-3)
    sw = L.set_fields(L.default_state("scaled_educational"), dict(ex["window_vs_sweep"].set))
    vals, _ = T.scope_variables(sw, "scope1_generation")
    assert vals["cover"] == pytest.approx(2.0) and vals["BTc"] == pytest.approx(40.0) and vals["f_min"] == 1000.0 and vals["f_max"] == 5000.0
    assert status("scope1_generation", "bt_product", sw).status == "NOT_SATISFIED"                                # "flagged as not applicable"
    assert status("scope1_generation", "window_covers_repetition", sw).status == "SATISFIED"
    w = C.build_waveform(sw)
    sp = ws.signal_spectrum(w, 20000.0, representation="rf", n_samples=490, window="hann")
    f = sp.freq_hz
    inband = (f >= 1000.0) & (f <= 5000.0)
    assert np.sum(sp.psd_v2_per_hz[inband]) / np.sum(sp.psd_v2_per_hz) > 0.85                                     # the spectrum fills 1 to 5 kHz: EMPIRICAL share 0.89 at B Tc = 40 (Fresnel skirts and Hann leakage carry the rest)
    short = ws.signal_spectrum(w, 20000.0, representation="rf", n_samples=40, window="hann")                      # 2 ms: only the part of the band swept in 2 ms
    swept = (1000.0, 1000.0 + wf.example_scaled("sawtooth").slope * 2e-3)
    assert short.t_obs_s == pytest.approx(2e-3) and swept[1] == pytest.approx(1800.0)
    ph = L.set_fields(L.default_state("scaled_educational"), dict(ex["phase_reset"].set))
    assert ph.generator.phase_model == "reset" and status("scope1_generation", "phase_model_pair", ph).status == "SATISFIED"
    cw = L.set_fields(L.default_state(), dict(ex["cw_limit"].set))
    dcw = T.derived_values("scope1_generation", cw)
    assert dcw["span"] == 0.0 and dcw["range_resolution"] is None
    sf_st = L.set_fields(L.default_state(), dict(ex["sfcw_same_bandwidth"].set))
    ds = T.derived_values("scope1_generation", sf_st)
    assert ds["range_resolution"] == pytest.approx(0.2968, abs=1e-4) and ds["unambiguous_range"] == pytest.approx(29.68, abs=0.01) and ds["t_rep"] == pytest.approx(0.05)
    assert sf_st.generator.sfcw_n_steps * sf_st.generator.sfcw_step_hz == pytest.approx(505e6)


def test_scope_2_experiment_numbers():
    ex = {e.key: e for e in T.EXPERIMENTS["scope2_tx"]}
    base = T.derived_values("scope2_tx", LAB)
    g = T.derived_values("scope2_tx", L.set_fields(LAB, dict(ex["gain_plus_6db"].set)))
    assert g["a_out"] / base["a_out"] == pytest.approx(1.995, abs=1e-3) and g["p_t"] / base["p_t"] == pytest.approx(3.98, abs=5e-3) and g["eirp"] / base["eirp"] == pytest.approx(3.98, abs=5e-3)
    e = T.derived_values("scope2_tx", L.set_fields(LAB, dict(ex["efficiency_half"].set)))
    assert e["eirp"] / base["eirp"] == pytest.approx(0.5, rel=1e-13) and e["p_t"] == base["p_t"] and e["p_loss"] / e["p_t"] == pytest.approx(0.6)
    r = T.derived_values("scope2_tx", L.set_fields(LAB, dict(ex["rect_aperture"].set)))
    assert math.degrees(r["hpbw_az"]) == pytest.approx(16.2, abs=0.1) and math.degrees(r["hpbw_el"]) == pytest.approx(32.6, abs=0.1) and r["hpbw_az"] < r["hpbw_el"]
    pat = ap.RectangularAperturePattern(0.44, 0.22, LAM)
    assert pat.sidelobe_level_db("azimuth") == pytest.approx(-13.26, abs=0.01)
    c = L.set_fields(LAB, dict(ex["circular_off_boresight"].set))
    assert c.targets.targets[0].azimuth_deg == 10.0
    n = T.derived_values("scope2_tx", L.set_fields(LAB, dict(ex["no_chain"].set)))
    assert n["eirp"] == pytest.approx(0.0009, rel=1e-13) and n["eirp_dbm"] == pytest.approx(-0.458, abs=0.001) and n["p_in"] == n["p_t"] == n["eirp"]
    assert 10 * math.log10(base["eirp"] / n["eirp"]) == pytest.approx(32.0, abs=0.1)
    assert n["gain_t_dbi"] == 0.0 and n["a_out"] == n["a_in"]


def test_scope_3_experiment_numbers():
    ex = {e.key: e for e in T.EXPERIMENTS["scope3_propagation"]}
    c = 299792458.0
    base = T.derived_values("scope3_propagation", LAB)
    d = T.derived_values("scope3_propagation", L.set_fields(LAB, dict(ex["double_range"].set)))
    assert d["tau_min"] == pytest.approx(tg.round_trip_delay(3.0 - 3e-3, c), rel=1e-14) and d["beat_static_min"] == pytest.approx(25.25e9 * 2 * (3.0 - 3e-3) / c, rel=1e-12)    # closest approach 2.997 m; the text quotes the mean range 3.0 m: 20.0 ns and 505 Hz
    assert d["beat_static_min"] / base["beat_static_min"] == pytest.approx((3.0 - 3e-3) / (1.5 - 3e-3), rel=1e-12)
    chain = ch.TransmitChain(wf.make_waveform(wf.example_lab_like()), tx.TxConfig(13.0, 0.7, 50.0), an.AntennaConfig(20.0, 0.8), A_in=0.3)
    e1, e2 = (rq.RadarEquation(chain, tg.PointTarget(R, 0.7), 1.0, c) for R in (1.5, 3.0))
    assert 10 * math.log10(e1.power_density_at_target / e2.power_density_at_target) == pytest.approx(6.02, abs=0.005)
    assert 10 * math.log10(e1.power_density_at_radar / e2.power_density_at_radar) == pytest.approx(12.04, abs=0.005)
    m = L.set_fields(LAB, dict(ex["receding_target"].set))
    dm = T.derived_values("scope3_propagation", m)
    assert dm["v_peak"] == 1.0 and abs(dr.doppler_from_velocity(1.0, LAM)) == pytest.approx(14.33, abs=0.01)
    o = T.derived_values("scope3_propagation", L.set_fields(LAB, dict(ex["oscillation_amplitude"].set)))
    assert o["v_peak"] == pytest.approx(0.0377, abs=1e-4) and o["f_d_peak"] == pytest.approx(0.540, abs=0.001)
    sc = L.default_state("scaled_educational")
    assert sc.propagation.c_mps == 1000.0
    for key, parameter in (("refused_delay_model", "delay_model"), ("refused_clutter", "clutter")):
        st = L.set_fields(L.default_state(ex[key].base), dict(ex[key].set))
        rep = L.validate(st)
        assert rep.blocks["B3"].status == "REFUSED" and all(rep.blocks[b].status == "NOT_EVALUATED" for b in ("B4", "B5", "B6", "B7", "B8", "B9"))
        assert parameter in {f.parameter for f in rep.findings if f.block == "B3"}


def test_the_default_states_numbers_quoted_in_the_texts():
    """Numbers that the plot explanations and effects quote for the laboratory-class EXAMPLE scene."""
    w = wf.example_lab_like()
    assert w.slope == pytest.approx(25.25e9) and LAM == pytest.approx(0.1396, abs=1e-4)
    vals, _ = T.scope_variables(LAB, "scope1_generation")
    assert vals["S_Tobs2"] == pytest.approx(25.25e9 * (4096 / 2e9) ** 2) and vals["S_Tobs2"] < 0.11                 # the default view is a snapshot: S T_obs^2 = 0.106, the sweep moves a tenth of a resolution cell during the window
    assert vals["T_obs_view"] == pytest.approx(2.048e-6)
    assert vals["n_full"] == pytest.approx(4.0e7) and vals["n_full"] > ws.MAX_SAMPLES                                # the whole lab-class sweep cannot be shown at 2 GHz
    assert (vals["f_max"] - vals["f_min"]) / vals["f_centre"] == pytest.approx(0.2104, abs=1e-3)
    tr = mt.SinusoidalTrajectory(1.5, 3e-3, 0.2, 0.8)
    assert 2 * 3e-3 / 299792458.0 == pytest.approx(20.0e-12, rel=0.01)                                                # "about +-20 ps"
    assert tr.max_speed == pytest.approx(3.77e-3, rel=1e-3)
    assert 4 * math.pi * 3e-3 / LAM == pytest.approx(0.27, abs=0.001)


# ====================================================================================================== numbers added by the fix pass (pedagogy review of A1a)
RAW_S3 = {p.plot_id: p for p in T._S3_PLOTS}                                                      # the data as written (T.plot_text renders symbols as inline LaTeX)
RAW_S2 = {p.plot_id: p for p in T._S2_PLOTS}


def _all_s3_text() -> str:
    parts = []
    for pid in T.PLOT_IDS["scope3_propagation"]:
        p = RAW_S3[pid]
        parts += [*p.patterns, *p.artifacts, *p.conclusions, *p.axes_units]
    parts += [e.expected for e in T.EXPERIMENTS["scope3_propagation"]] + [e.here + " " + e.downstream for e in T.CONTROL_EFFECTS["scope3_propagation"]]
    return " ".join(parts)


def test_the_oscillation_offset_swing_printed_in_the_text_is_the_engines():
    """pedagogy review ped-F1 (BLOCKER): the echo-minus-TX offset of an oscillating target swings by 2 S x_r / c (range term) in quadrature with the Doppler term, about 0.51 Hz peak for 3 mm and
    5.1 Hz for 3 cm (NOT the 0.054 Hz / 0.54 Hz of the Doppler part alone)."""
    import test_lab_chain_common as TC
    c, S_ = 299792458.0, 25.25e9
    t = np.linspace(0.0, 5.0, 4001)
    for x_r, printed, dop_only in ((3.0e-3, 0.51, 0.054), (0.03, 5.1, 0.54)):
        st = LAB if x_r == 3.0e-3 else S(("targets[t1].osc_amplitude_m", x_r))
        r = ms.simulate(TC.d_scene(st), t, exclude_uncertain=True).stage3
        off = -r.frequency_offsets_hz[0]
        off = off[np.isfinite(off)]
        half = 0.5 * (np.max(off) - np.min(off))
        assert half == pytest.approx(printed, rel=0.03)                                           # EMPIRICAL margin 3 %: 4001 samples of the period and the Doppler's f_TX dependence (0.054 ... 0.067 Hz at 3 mm)
        assert half == pytest.approx(math.hypot(2.0 * S_ * x_r / c, dop_only), rel=0.03) and half > 8.0 * dop_only
        assert 0.5 * (np.max(off) + np.min(off)) == pytest.approx(-S_ * 2.0 * 1.5 / c, abs=0.05 * printed + 0.02)
    txt = _all_s3_text()
    assert "0.51 Hz" in txt and "5.1 Hz" in txt and "about 5.1 Hz peak" in txt
    pat = " ".join(RAW_S3["b3.frequencies"].patterns)
    assert "peak equal to the peak Doppler" not in pat and "2 S x_r / c" in pat and "0.054 Hz" in pat and "mechanical" in pat
    assert "about 0.51 Hz peak for 3 mm and 5.1 Hz for 3 cm" in pat and "mostly range modulation" in pat and "0.054 Hz peak for 3 mm" not in pat       # the swing, not the Doppler part alone, is what the sentence claims


def test_the_receding_target_offset_drifts_along_the_ramp_as_printed():
    """pedagogy review ped-F3: for a moving target on a chirp the offset is not constant along a ramp and the Doppler follows the instantaneous transmitted frequency (-14.3 Hz at f_min, -17.7 Hz at
    f_max for 1 m/s); the printed -267.0 -> -273.7 Hz drift of 6.7 Hz."""
    import test_lab_chain_common as TC
    c, S_ = 299792458.0, 25.25e9
    st = S(("targets[t1].motion", "constant_velocity"), ("targets[t1].velocity_mps", 1.0))
    t = np.array([1.0e-4, 19.9e-3])                                                               # inside the first ramp, away from the junction at 20 ms (tau = 10 ns)
    r = ms.simulate(TC.d_scene(st), t, exclude_uncertain=True).stage3
    off = -r.frequency_offsets_hz[0]
    ref = [-S_ * 2.0 * (1.5 + 1.0 * tt) / (c + 1.0) - 2.0 * 1.0 / (c + 1.0) * (2.1475e9 + S_ * tt) for tt in t]       # -S tau + f_D with the instantaneous f_TX (closed form, exact for constant velocity to 1e-9)
    assert off == pytest.approx(ref, abs=0.01)                                                     # DERIVED: tau and f_TX differ from the closed form by S tau ~ 1e-7 relative: 3e-5 Hz; margin 0.01 Hz
    assert off[0] == pytest.approx(-267.0, abs=0.1) and off[1] == pytest.approx(-273.7, abs=0.1) and off[0] - off[1] == pytest.approx(6.7, abs=0.15)
    assert -2.0 * 1.0 / (c + 1.0) * 2.1475e9 == pytest.approx(-14.3, abs=0.05) and -2.0 * 1.0 / (c + 1.0) * 2.6525e9 == pytest.approx(-17.7, abs=0.05)
    pat = " ".join(RAW_S3["b3.frequencies"].patterns)
    assert "STATIC target" in pat and "-17.7 Hz at f_max" in pat
    exp = {e.key: e for e in T.EXPERIMENTS["scope3_propagation"]}["receding_target"].expected
    assert "-14.3 Hz" in exp and "-17.7 Hz" in exp and "6.7 Hz" in exp and "-267.0 Hz" in exp and "-273.7 Hz" in exp
    # with a FIXED nominal wavelength the printed first-order Doppler understates the shift at f_max by (f_max - f_min) / f_max = 19 percent (not v/c)
    assert (2.6525e9 - 2.1475e9) / 2.6525e9 == pytest.approx(0.19, abs=0.005)


def test_scope_2_far_field_experiments_now_satisfy_their_own_condition():
    """pedagogy review ped-F4: the experiments that quote beamwidth and an off-boresight value put the target beyond the far-field distance 2 d^2 / lambda of the 0.44 m aperture."""
    for key in ("rect_aperture", "circular_off_boresight"):
        st = T.experiment_state("scope2_tx", key)
        assert status("scope2_tx", "far_field", st).status == "SATISFIED", key
        assert status("scope2_tx", "far_field", st).value == pytest.approx((3.0 - 3e-3) / (2.0 * 0.44 ** 2 / LAM), rel=1e-9)
        assert status("scope2_tx", "narrowband_pattern", st).status == "NOT_SATISFIED"         # stays flagged, and the experiment says so
    ex = {e.key: e for e in T.EXPERIMENTS["scope2_tx"]}
    assert all("far-field distance" in ex[k].expected and "stays flagged" in ex[k].expected for k in ("rect_aperture", "circular_off_boresight"))
    st0 = make_state_circ_default()
    assert status("scope2_tx", "far_field", st0).status == "NOT_SATISFIED"                    # at the default 1.5 m the same aperture is inside its far-field distance (what the review found)


def make_state_circ_default():
    return S(("tx.pattern", "circular_aperture"), ("tx.pattern_diameter_m", 0.44), ("targets[t1].azimuth_deg", 10.0))


def test_echo_density_ratio_and_load_scaling_statements():
    """pedagogy review ped-F7 / ped-F8: Q_b/Q_t(boresight) = sigma F_tx / (4 pi R^2); the echo power density scales as 1/R_load and the wave amplitude as R_load^(-1/2)."""
    st = S(("tx.pattern", "circular_aperture"), ("tx.pattern_diameter_m", 0.44), ("targets[t1].azimuth_deg", 10.0))
    d = T.derived_values("scope3_propagation", st)
    f10 = ap.CircularAperturePattern(0.44, LAM).power_pattern(ap.direction_from_angles(math.radians(10.0), 0.0))
    sigma = 0.7 ** 2 * 1.0                                                                          # |Gamma|^2 sigma_ref of the default target
    assert d["q_b_first"] / d["q_t_first"] == pytest.approx(sigma * f10 / (4.0 * math.pi * 1.5 ** 2), rel=1e-12)
    assert d["q_b_first"] / d["q_t_first"] != pytest.approx(sigma / (4.0 * math.pi * 1.5 ** 2), rel=1e-3)      # the old sentence (no F_tx) is wrong by the factor 0.45
    assert "sigma F_tx/(4 pi R^2)" in " ".join(RAW_S3["b3.power_distance"].patterns)
    d1 = T.derived_values("scope3_propagation", S(("tx.r_load_ohm", 50.0)))
    d2 = T.derived_values("scope3_propagation", S(("tx.r_load_ohm", 100.0)))
    assert d2["q_b_first"] / d1["q_b_first"] == pytest.approx(0.5, rel=1e-12) and d2["a_b_first"] / d1["a_b_first"] == pytest.approx(math.sqrt(0.5), rel=1e-12)
    eff = " ".join(e.here + " " + e.downstream for e in T.CONTROL_EFFECTS["scope2_tx"] if e.path == "tx.r_load_ohm")
    assert "1/R_load" in eff and "R_load^(-1/2)" in eff and "scales with 1/R_load as well" not in eff


def test_notation_and_status_wording_fixes_of_the_review():
    """pedagogy review ped-F9 / ped-F10 / ped-F11 / ped-F12: the decibel value G_PA and the power ratio G_p are different symbols; nothing claims a validation or acceptance the project has not made;
    the insertion phase and the stepped-frequency lines carry their conditions."""
    eq = {e.key: e for e in T.equations_of("scope2_tx")}
    assert "G_p=g^2" in eq["amp_gain"].latex and "G_{PA}=g^2" not in eq["amp_gain"].latex and "G_p\\,P_{in}" in eq["power_out"].latex
    assert any(u.symbol == "G_p" for u in T.SCOPE_2.units) and "G_PA = g^2" not in " ".join(T.all_strings("scope2_tx"))
    allt = " ".join(" ".join(T.all_strings(sid)) for sid in T.SCOPE_IDS)
    assert "validated against closed forms" not in allt and "the validated idealized pattern" not in allt and "accepted Stage 3 / E3b" not in allt
    assert "checked against closed forms" in RAW_S2["b2.pattern"].title
    ph = {e.path: e for e in T.CONTROL_EFFECTS["scope2_tx"]}["tx.phase_rad"].here
    assert "CW or narrow-band" in ph and "varies with f(t)" in ph
    assert "depends on f(t)" in RAW_S2["b2.signals"].amplitude_color
    sp = " ".join({p.plot_id: p for p in T._S1_PLOTS}["b1.spectrum"].patterns)
    assert "larger than about 1/T_step" in sp and "overlap into one band" in sp
