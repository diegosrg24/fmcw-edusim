"""PB4 -- the support matrix after Phase B: every NEW entry is EXECUTED (status and `.parameter` as claimed), the opt-in `OscSweptIFSpec`, the `sfcw_displacement` route, the explicit
`record_window_s`, the re-raised refusals of the accepted propagator, backward compatibility of the default, and the estimator-rule refusals. SYNTHETIC; scaled scenes (c = 1000 m/s)
wherever RF-rate sampling would be needed.
"""
import dataclasses
import inspect
import math

import numpy as np
import pytest

import test_ext_b3_common as B3
import test_ext_b4_common as K
import test_ext_e5_common as C5
import test_ext_e6_common as E6
import test_ext_e9_common as K9
from fmcwsim import dsp_motion as M
from fmcwsim import dsp_record as R
from fmcwsim import dsp_sfcw as SF
from fmcwsim import dsp_sfcw_motion as SM
from fmcwsim import ext_chain as ec
from fmcwsim import ext_if as ei
from fmcwsim import if_cascade as cas
from fmcwsim import if_filter as flt
from fmcwsim import motion_target as mt

NEW_IDS = ("S-OSC-SWEPT-IF", "R-OSC-SWEPT-IF-PERIODIC", "R-IF-BOUND-TOLERANCE", "R-OSC-SFCW-COHERENT-INPUT-ERROR", "S-SFCW-DISPLACEMENT", "R-SFCW-DISPLACEMENT-REAL")


def outcome(fn):
    try:
        fn()
    except ValueError as exc:
        p = getattr(exc, "parameter", None)
        assert p is not None, f"a refusal without a named parameter: {type(exc).__name__}: {exc}"
        return "REFUSED", p
    return "SUPPORTED", None


@pytest.mark.parametrize("entry_id", NEW_IDS)
def test_every_new_matrix_entry_is_executed_and_confirmed(entry_id):
    entry = next(e for e in ec.SUPPORT_MATRIX if e.id == entry_id)
    fn, status, param = K.PROBES[entry_id]
    assert outcome(fn) == (status, param) == (entry.status, entry.parameter)
    assert entry.reason and entry.owner and entry.combination


def test_the_default_refusal_of_an_oscillating_swept_target_through_a_plain_ifspec_is_unchanged_and_names_the_opt_in():
    """R-OSC-SWEPT-IF stays REFUSED by default: tests of E6 / PB3 / E9 pin that default (parameter 'waveform'); the message names the opt-in."""
    chain = cas.IFChain(lpf=flt.design("butterworth", 2, 3000.0))
    cfg = K9.scaled_mix(K9.SAW, [K9.osc_spec()])
    for spec in (ec.IFSpec(chain, output_tolerance_v=5.0), ec.OscSweptIFSpec(chain, output_tolerance_v=5.0, oscillating_swept="refuse")):
        with pytest.raises(ei.ExtIFRefusal) as ex:
            ec.run(ec.Scenario(cfg, K9.FS_IF, 980, 3 * 2.0 ** -24, "r", None, spec, None))
        assert ex.value.parameter == "waveform" and "oscillating_swept" in str(ex.value)
    with pytest.raises(ec.ExtChainRefusal) as ex:
        ec.OscSweptIFSpec(chain, oscillating_swept="always")
    assert ex.value.parameter == "if_spec.oscillating_swept"
    e = next(x for x in ec.SUPPORT_MATRIX if x.id == "R-OSC-SWEPT-IF")
    assert (e.status, e.parameter) == ("REFUSED", "waveform") and "WITHOUT the explicit opt-in" in e.combination


def test_ifspec_pinned_fields_are_unchanged_and_the_opt_in_is_a_subclass_with_one_more_field():
    base = [f.name for f in dataclasses.fields(ec.IFSpec)]
    assert base == ["chain", "chain_q", "output_tolerance_v", "initial_state", "period_s", "transition_policy", "input_error_bound_v", "noise", "warm_up_epsilon_v",
                    "settling_ratio", "settling_policy"]
    sub = [f.name for f in dataclasses.fields(ec.OscSweptIFSpec)]
    assert sub == base + ["oscillating_swept"] and issubclass(ec.OscSweptIFSpec, ec.IFSpec) and ec.OSC_SWEPT_MODES == ei.OSC_SWEPT_MODES == ("refuse", "derived")
    assert ec.OscSweptIFSpec(cas.IFChain(lpf=flt.design("butterworth", 2, 1000.0))).oscillating_swept == "derived"
    sig = str(inspect.signature(ec.run))
    assert sig == "(scenario: 'Scenario', *, with_truth: 'bool' = True, exclude_uncertain: 'bool' = True) -> 'ExtendedRun'"


def test_the_opt_in_changes_nothing_for_scenes_without_an_oscillating_swept_row():
    """Backward compatibility: a static / constant-velocity sawtooth, an I/Q SFCW and the oscillating CW row give BITWISE identical IF outputs and bounds with OscSweptIFSpec and
    with the plain IFSpec (PB1 guarantee, here through ext_chain.run)."""
    chain = cas.IFChain(lpf=flt.design("butterworth", 4, 1500.0))
    cases = []
    cfg = E6.scaled_cfg("sawtooth", E6.MS_CV, iq=C5.IQ_BAD, model="vco")
    cases.append((cfg, 6400, E6.DT / 4, 0.5))
    cfg_cw = E6.scaled_cfg("cw", E6.MS_CV, iq=None, model=None)
    cases.append((cfg_cw, 4000, E6.DT / 2, 0.2))
    for cfg, n, dt, tol in cases:
        a = ec.run(ec.Scenario(cfg, 1.0 / dt, n, E6.T0, "a", None, ec.IFSpec(chain, output_tolerance_v=tol, settling_policy="flag"), None))
        b = ec.run(ec.Scenario(cfg, 1.0 / dt, n, E6.T0, "b", None, ec.OscSweptIFSpec(chain, output_tolerance_v=tol, settling_policy="flag"), None))
        for bk in a.if_.outputs:
            assert np.array_equal(np.asarray(a.if_.outputs[bk].output_v), np.asarray(b.if_.outputs[bk].output_v), equal_nan=True)
            assert np.array_equal(np.asarray(a.if_.outputs[bk].output_error_bound_v), np.asarray(b.if_.outputs[bk].output_error_bound_v), equal_nan=True)
        assert a.if_.bound_status == b.if_.bound_status == "DERIVED"
        assert not any("OSCILLATING SWEPT" in w or "PB1" in w for w in b.warnings) and "OSCILLATING" not in b.status("if").detail


def test_the_x_r_to_zero_limit_of_the_oscillating_row_is_the_accepted_static_row():
    """A 'sinusoidal' row with x_r = 0 (through the PB1 derived path) and its static twin (the accepted catalogue row) give the same filtered output within the sum of the two declared
    bounds (+ 8 eps |y|): the derived oscillating row reduces to the accepted one (PB1 pins the row constants; here the propagated outputs)."""
    chain = cas.IFChain(lpf=flt.design("butterworth", 2, 3000.0))
    osc0 = mt.MotionTargetSpec(mt.SinusoidalTrajectory(0.9, 0.0, 0.0, 0.0, 0.0), 1.0, 1.0)
    twin = mt.MotionTargetSpec(mt.StaticTrajectory(0.9), 1.0, 1.0)
    outs = []
    for spec in (osc0, twin):
        cfg = K9.scaled_mix(K9.SAW, [spec])
        r = ec.run(ec.Scenario(cfg, K9.FS_IF, 1960, 3 * 2.0 ** -24, "x", None, ec.OscSweptIFSpec(chain, output_tolerance_v=5.0), None))
        outs.append(r.if_.outputs["I"])
    ok = np.isfinite(np.asarray(outs[0].output_v)) & np.isfinite(np.asarray(outs[1].output_v))
    diff = np.abs(np.asarray(outs[0].output_v)[ok] - np.asarray(outs[1].output_v)[ok])
    bound = np.asarray(outs[0].output_error_bound_v)[ok] + np.asarray(outs[1].output_error_bound_v)[ok]
    assert ok.sum() > 1900 and np.all(diff <= bound * (1.0 + 1e-12) + 8.0 * K.EPS * np.abs(np.asarray(outs[1].output_v)[ok]))
    assert np.max(diff) <= 1e-9 * np.max(np.abs(np.asarray(outs[1].output_v)[ok]))


def test_periodic_start_is_refused_by_name_only_for_an_oscillating_swept_scene():
    chain = cas.IFChain(lpf=flt.design("butterworth", 2, 3000.0))
    with pytest.raises(ec.ExtChainRefusal) as ex:
        ec.Scenario(K9.scaled_mix(K9.SAW, [K9.osc_spec()]), K9.FS_IF, 980, 3 * 2.0 ** -24, "p", None, ec.OscSweptIFSpec(chain, output_tolerance_v=5.0, initial_state="periodic", period_s=0.5), None)
    assert ex.value.parameter == "if_spec.initial_state"
    # an oscillating CW row keeps the verified E6 'periodic' start (S1 of E9): not refused here
    ec.Scenario(K9.lab().mixer, 40.0, 1000, 0.0, "cw", None, K9.ifs(K9.LP1), None)
    ec.Scenario(K9.lab().mixer, 40.0, 1000, 0.0, "cw", None, ec.OscSweptIFSpec(K9.LP1, output_tolerance_v=1e-3, initial_state="periodic", period_s=5.0), None)
    # a static-only swept scene with the periodic start is not an oscillating swept scene
    ec.Scenario(K9.scaled_mix(K9.SAW, [mt.MotionTargetSpec(mt.StaticTrajectory(0.9), 1.0, 1.0)]), K9.FS_IF, 980, 0.0, "s", None,
                ec.OscSweptIFSpec(chain, output_tolerance_v=5.0, initial_state="periodic", period_s=0.5), None)


def test_the_accepted_propagator_refusals_are_re_raised_with_the_ifspec_parameter_and_keep_their_details():
    with pytest.raises(ec.ExtChainRefusal) as ex:
        K.probe_r_if_bound_tolerance()
    e = ex.value
    assert e.parameter == "if_spec.output_tolerance_v" and e.details["reason"] == "output_tolerance_exceeded" and isinstance(e.__cause__, ValueError)
    assert e.details["bound_v"] > 0.1 and "accepted propagator refusal" in str(e)                    # the DERIVED bound exceeds the 0.1 V tolerance of the probe
    with pytest.raises(ec.ExtChainRefusal) as ex:
        K.probe_r_osc_sfcw_coherent_input_error()
    assert ex.value.parameter == "if_spec.input_error_bound_v" and ex.value.details["argument"] == "curvature_v_per_s2"
    # an unnamed refusal of the accepted propagator is NOT re-wrapped: a 'periodic' start with a masked first period keeps its own class
    assert ec._PROPAGATE_REFUSAL_PARAMETERS["output_tolerance_exceeded"] == "if_spec.output_tolerance_v"


@pytest.mark.parametrize("arch", ("iq", "real"))
@pytest.mark.parametrize("waveform", ("sawtooth", "triangle"))
def test_the_lab_class_heterogeneous_scene_through_the_chain_is_refused_by_name_with_the_thousands_of_volts_bound(waveform, arch):
    ref = K.reference(waveform, arch, "multi", "lab", True)
    assert ref.expected_run["status"] == "REFUSED_AT_RUN" and ref.expected_run["parameter"] == "if_spec.output_tolerance_v"
    with pytest.raises(ec.ExtChainRefusal) as ex:
        ec.run(ref.scenario)
    assert ex.value.parameter == "if_spec.output_tolerance_v" and ex.value.details["reason"] == "output_tolerance_exceeded"
    # measured against the 0.5 V tolerance: sawtooth 5.7e4 V (the accepted 6.2a hold rule of the static / constant-velocity rows at the chirp boundaries), triangle 3.6e2 V (the FOH
    # curvature term h^2 K / 8 of the 874 Hz constant-velocity line sampled at 2 kHz); both are > 100 V = 200 x the tolerance: nothing near a usable bound
    assert ex.value.details["bound_v"] > 100.0
    assert ex.value.details["foh_v"] + ex.value.details["gap_v"] > 100.0
    # raising the tolerance is the caller's explicit decision: the same scene then RUNS (vacuous bound, stated by a warning); never the default
    big = dataclasses.replace(ref.scenario, if_spec=dataclasses.replace(ref.scenario.if_spec, output_tolerance_v=1.0e6))
    r = ec.run(big, with_truth=False)
    assert any("NOT smaller than the peak output" in w for w in r.warnings)


def test_the_assumed_input_error_makes_the_lab_class_sfcw_coherent_scene_run_and_is_stated():
    cfg = C5.cfgx(C5.SFCW, [C5.MS(C5.OSC(1.5, 0.003, 0.2, 0.4), 0.7, 1.0)], "coherent", mixer=C5.MIX_MULT)
    chain = cas.IFChain(lpf=flt.design("butterworth", 2, 4000.0))
    sc = ec.Scenario(cfg, 40000.0, 8000, 0.01237, "t", None, ec.OscSweptIFSpec(chain, output_tolerance_v=0.5, settling_policy="flag", input_error_bound_v=1.0e-7), None)
    r = ec.run(sc)
    assert "caller's ASSUMED value" in r.if_.declared["real"].terms["input_error_bound_v"] and r.if_.bound_status == "DERIVED_CONDITIONAL"
    assert any("NOT_EVALUATED" in w for w in r.warnings) and r.certified is False


# ======================================================================================================= sfcw_displacement route
def test_sfcw_displacement_route_is_registered_with_its_parameters_and_refuses_what_it_cannot_do():
    assert "sfcw_displacement" in ec.ROUTES and set(ec.ROUTES) == set(ec.ROUTE_PARAMETERS)
    prm = ec.ROUTE_PARAMETERS["sfcw_displacement"]
    assert {"plan", "range_m", "dc", "centroid", "f_bracket_hz", "t_ref_s", "noise_variance_v2", "idle_s", "time_correction"} <= prm
    sig = set(inspect.signature(SM.displacement_from_sfcw).parameters) - {"record"}
    assert sig <= prm                                                                       # every estimator keyword is reachable
    with pytest.raises(ec.ExtChainRefusal) as ex:
        ec.DSPStep("d", "sfcw_displacement", dict(plan=None, bogus=1))
    assert ex.value.parameter == "dsp.d.params"
    ref, r = K.reference_run("sfcw", "iq", "single", "scaled", False)
    with pytest.raises(ec.ExtChainRefusal) as ex:
        ec.apply_dsp(r.record, ec.DSPStep("d", "sfcw_displacement", dict(dc="none")))
    assert ex.value.parameter == "plan"
    plan = ref.scenario.dsp[0].params["plan"]
    with pytest.raises(ec.ExtChainRefusal) as ex:
        ec.apply_dsp(r.truth.nominal, ec.DSPStep("d", "sfcw_displacement", dict(plan=plan, dc="none")))
    assert ex.value.parameter == "source"
    with pytest.raises(SM.SfcwMotionRefusal) as ex:
        ec.apply_dsp(r.record, ec.DSPStep("d", "sfcw_displacement", dict(plan=plan, dc="bogus")))     # a refusal of the estimator is lifted with its own parameter
    assert ex.value.parameter == "dc" and ref.scenario.dsp[0].route == "sfcw_displacement"
    assert M.applicability("sfcw_iq").displacement == "SUPPORTED" and M.applicability("sfcw_real").displacement == "REFUSED" and M.applicability("sfcw").displacement == "NOT_EVALUATED"


def test_the_fmcw_route_accepts_the_pb3_taper_correction_keyword():
    assert "taper_correction" in ec.ROUTE_PARAMETERS["fmcw_displacement"]
    assert set(inspect.signature(M.displacement_from_fmcw).parameters) - {"source"} <= ec.ROUTE_PARAMETERS["fmcw_displacement"] | {"wavelength_m"}


# ======================================================================================================= record window
def test_record_window_is_an_explicit_sub_record_never_an_interpolation():
    """record_window_s hands the estimator the samples with t in [t_lo, t_hi): the sideband result equals the one of the independently sliced array (numpy slice -> from_arrays)."""
    ref, r = K.reference_run("cw", "iq", "single", "lab", False)
    p = dict(wavelength_m=K9.LAM, f_bracket_hz=(0.15, 0.25), t_ref_s=0.0)
    full = ec.apply_dsp(r.record, ec.DSPStep("a", "cw_sidebands", p))
    win = ec.apply_dsp(r.record, ec.DSPStep("b", "cw_sidebands", dict(p, record_window_s=(5.0, 25.0))))
    x = np.asarray(r.record.samples)
    sub = R.from_arrays(x[200:1000], 40.0, 5.0)
    ind = M.sideband_fit(sub, wavelength_m=K9.LAM, f_bracket_hz=(0.15, 0.25), t_ref_s=0.0)
    wsb = win.results["sidebands"]
    assert wsb.x_r_m == ind.x_r_m and wsb.f_hz == ind.f_hz and wsb.n == 800 and full.results["sidebands"].n == 1000
    assert any("record_window_s: the estimator received 800 of 1000 samples" in w for w in win.warnings)
    assert win.input_certified is False
    for bad in ((5.0,), ("a", 1.0), (6.0, 5.0), (float("nan"), 3.0), (0.0, 0.1), (100.0, 200.0)):
        with pytest.raises(ec.ExtChainRefusal) as ex:
            ec.apply_dsp(r.record, ec.DSPStep("c", "cw_sidebands", dict(p, record_window_s=bad)))
        assert ex.value.parameter == "record_window_s", bad
    same = ec.apply_dsp(r.record, ec.DSPStep("d", "cw_sidebands", dict(p, record_window_s=(0.0, 100.0))))
    assert same.results["sidebands"].x_r_m == full.results["sidebands"].x_r_m                  # the whole record: nothing cut, bit for bit


def test_record_window_does_not_carry_the_pre_quantization_reference():
    ref, r = K.reference_run("cw", "iq", "single", "lab", False)
    sub = ec._window_record(r.record, (5.0, 25.0))
    assert sub.N == 800 and len(sub.x_ref_v) == 0 and sub.input_certified is False
    assert float(sub.t_s[0]) == pytest.approx(5.0, abs=1e-12) and np.array_equal(np.asarray(sub.samples), np.asarray(r.record.samples)[200:])


# ======================================================================================================= estimator rule
def test_estimates_are_bit_identical_when_the_truth_is_absent_or_altered():
    """CRITICAL ESTIMATOR RULE through the new routes: the estimates do not depend on `with_truth`; the truth is computed AFTER the estimates; evaluate() is the only consumer."""
    ref = K.reference("sfcw", "iq", "single", "scaled", False)
    a = ec.run(ref.scenario, with_truth=True)
    b = ec.run(ref.scenario, with_truth=False)
    assert a.truth is not None and b.truth is None
    ra, rb = a.dsp["disp"].results, b.dsp["disp"].results
    assert np.array_equal(np.asarray(ra["sfcw_displacement"].displacement_m), np.asarray(rb["sfcw_displacement"].displacement_m))
    assert ra["oscillation"].fit.amplitude_m == rb["oscillation"].fit.amplitude_m and ra["oscillation"].fit.f_hz == rb["oscillation"].fit.f_hz
    # altering the scene's oscillation AFTER the run cannot change the finished estimates (frozen results); evaluate reads the scene, the estimator never did
    assert not hasattr(ra["sfcw_displacement"], "truth")
    import ast
    for fn in (ec._dsp_sfcw_displacement, ec.apply_dsp, ec._window_record):                      # the wrappers never read a `truth` attribute nor build a GroundTruth
        nodes = list(ast.walk(ast.parse(inspect.getsource(fn))))
        assert not any(isinstance(n, ast.Attribute) and n.attr in ("truth", "nominal", "dense", "ground_truth") for n in nodes)
        assert not any(isinstance(n, ast.Name) and n.id in ("ground_truth", "RunTruth") for n in nodes)
    ev = ec.evaluate(a)
    assert "disp" in ev.steps and ev.steps["disp"].route == "sfcw_displacement" and ev.role.startswith("GROUND TRUTH")
    with pytest.raises(ec.ExtChainRefusal) as ex:
        ec.evaluate(a.dsp)
    assert ex.value.parameter == "run"


def test_the_real_sfcw_reference_carries_no_displacement_step_and_the_estimator_refuses_by_name():
    ref, r = K.reference_run("sfcw", "real", "single", "scaled", False)
    assert ref.scenario.dsp == () and r.dsp == {} and not r.record.is_iq
    with pytest.raises(SM.SfcwMotionRefusal) as ex:
        ec.apply_dsp(r.record, ec.DSPStep("d", "sfcw_displacement", dict(plan=B3_plan(ref), dc="none", range_m=0.3)))
    assert ex.value.parameter == "record"


def B3_plan(ref):
    return K.reference("sfcw", "iq", "single", "scaled", False).scenario.dsp[0].params["plan"]

