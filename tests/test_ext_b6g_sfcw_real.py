"""PB6g -- the VERIFIED real-record SFCW displacement route (PB6c `dsp_sfcw_motion.displacement_from_sfcw_real`) exposed through `ext_chain` (route 'sfcw_displacement' with the opt-in
`range_band_m`; support-matrix entries S-SFCW-DISPLACEMENT-REAL-BAND / R-SFCW-REAL-BAND / N-SFCW-REAL-PREMISE / R-SFCW-DISPLACEMENT-REAL) and through `ext_reference`
(`reference_scenario(..., sfcw_real_route=True)`). SYNTHETIC; every scene, chain and ADC is an EXAMPLE; laboratory values are UNKNOWN; only the 0.2 Hz oscillation is the researcher's case.

Oracles. The route itself was verified by PB6c against independent oracles (exact retarded-time record, first-order mirror prediction with scipy.special, scipy Hann kernel); here the claim is
re-checked THROUGH the orchestrator against an INDEPENDENT ROUTE: the accepted I/Q route (PB3 `displacement_from_sfcw`) applied to the I/Q twin of the same scene (the real mixer channel is the I
channel of the I/Q mixer, bit for bit: asserted), with the SAME bin, window, centroid ('weights') and dc hypothesis. Derived relation (PB6c, module docstring R2 of dsp_sfcw_motion): the real bin
phase is arg D + arg(1 + mu), |arg(1 + mu)| <= arcsin(rho), so the displacement series differs from the I/Q one by at most 2 (lambda_eff / 4 pi) arcsin(rho) (peak to peak,
`mirror_displacement_bound_m`) and the fundamental amplitude by at most 2 rho (first order) plus the series tail rho^2 / (1 - rho). Ground truth enters only AFTER the estimates (sign, the
amplitude / phase check) and never as an input of an estimator.
"""
import dataclasses
import inspect
import math

import numpy as np
import pytest

import test_ext_b4_common as K4
import test_ext_b3_common as B3
from fmcwsim import dsp_record as R
from fmcwsim import dsp_sfcw_motion as SM
from fmcwsim import ext_chain as ec
from fmcwsim import ext_reference as xr

C_LAB = B3.C0


def twin_route(scene, scale, with_if, rr):
    """The I/Q route on the I/Q twin of the real reference with the SAME declarations (bin from the declared range, window, 'weights' centroid, dc='none'). Returns (result, I/Q ref, I/Q run)."""
    ref_i, run_i = K4.reference_run("sfcw", "iq", scene, scale, with_if)
    p = dict(rr.scenario.dsp[0].params)
    p.pop("range_band_m")
    p.pop("plan")
    for k in ("f_bracket_hz", "t_ref_s"):
        p.pop(k)
    plan = ref_i.scenario.dsp[0].params["plan"]                                       # the I/Q reference's own plan (max_range_m: not used by the I/Q route with a declared range)
    res = SM.displacement_from_sfcw(run_i.record, plan, **p)
    return res, ref_i, run_i


def amp(run, name="disp"):
    return run.dsp[name].results["oscillation"].fit


def check_against_the_iq_route(scene, scale, with_if, *, f_tol_hz):
    rr, run = K4.real_route_reference_run(scene, scale, with_if)
    res_i, ref_i, run_i = twin_route(scene, scale, with_if, rr)
    assert np.array_equal(np.asarray(run.record.samples), np.real(np.asarray(run_i.record.samples)))      # the REAL channel IS the I channel of the I/Q mixer (precondition of the twin)
    sd = run.dsp["disp"].results["sfcw_displacement"]
    assert isinstance(sd, SM.SfcwRealDisplacementResult) and not run.record.is_iq and run_i.record.is_iq
    # (1) series: the real route differs from the I/Q route by at most the DERIVED mirror bound (+ 1e-9 m rounding); the sweeps used are the same
    assert np.array_equal(np.asarray(sd.displacement.t_s), np.asarray(res_i.displacement.t_s))
    diff = np.asarray(sd.displacement.displacement_m) - np.asarray(res_i.displacement.displacement_m)
    assert np.max(np.abs(diff)) <= sd.mirror_displacement_bound_m + 1.0e-9
    # (2) fundamental: amplitude within the first-order mirror bound 2 rho plus the tail rho^2 / (1 - rho); frequency within an EMPIRICAL 1e-6 Hz-class tolerance
    rho = sd.mirror_ratio_band_max
    a_r, a_i = amp(run).amplitude_m, ref_amp_iq(res_i, ref_i)
    assert abs(a_r / a_i - 1.0) <= 2.0 * rho + rho * rho / (1.0 - rho)
    assert abs(amp(run).f_hz - ref_i.oscillation["f_m_hz"]) <= f_tol_hz            # EMPIRICAL (observed <= 2.3e-7 lab, 1.9e-5 scaled): frequency of the NLS fit
    return rr, run, ref_i, run_i, res_i, sd


def ref_amp_iq(res_i, ref_i):
    from fmcwsim import dsp_motion as M
    return M.fit_oscillation(res_i.displacement, n_params=4, f_bracket_hz=(0.1, 0.4) if ref_i.scale == "lab" else (1.5, 2.6), t_ref_s=0.0).amplitude_m


def check_the_signed_shape_after_the_estimate(run, rr, sd, res_i, ref_i, *, corr_margin=1.0e-6):
    """EVALUATION ONLY (after the estimate); PB6g-R4 -- the tolerances are DERIVED from the mirror bound, not windows around 1.
    Slope (truth regression): the displacement series is A cos(dphi) times the truth shape, so slope = (A_r / x_r) cos(dphi); with A_r = A_i (1 + e), |e| <= 2 rho + rho^2 / (1 - rho)
    (PB6c, DERIVED) the slope must lie within that relative bound of the I/Q route's own A_i / x_r, widened by the phase factor 1 - cos(phase bound) (DERIVED): `|slope - A_i / x_r| <= 2 rho +
    rho^2 / (1 - rho) + (1 - cos(phase_bound))`, which is centred on the I/Q route (its own error is NOT in the bound: it is measured, not assumed; in the lab scene it matches the 'weights' taper scale error, in the scaled scenes the measured
    -2.5e-3 shortfall is 160 times the reported taper -1.6e-5 and its cause is NOT identified).
    Correlation: for the same sinusoid shifted by dphi the correlation is cos(dphi): `1 - corr <= (1 - cos(phase_bound)) + corr_margin` with corr_margin EMPIRICAL 1e-6 (ADC quantisation and the
    non-integer record length; observed 1 - corr 1.2e-7 .. 1.5e-7 lab, 3.9e-6 .. 5.0e-6 scaled, floors 1e-7 / 1.5e-5)."""
    slope, corr = sign_and_truth_after_the_estimate(run, rr, sd)
    rho = sd.mirror_ratio_band_max
    a_i_rel = ref_amp_iq(res_i, ref_i) / rr.oscillation["x_r_m"]
    phase_factor = 1.0 - math.cos(sd.mirror_phase_bound_rad)
    assert slope > 0.0 and corr > 0.0                                                                  # signed: receding positive (the sign is the DECLARATION of the band)
    assert abs(slope - a_i_rel) <= 2.0 * rho + rho * rho / (1.0 - rho) + phase_factor, (slope, a_i_rel)
    assert 1.0 - corr <= phase_factor + corr_margin, (corr, phase_factor)
    return slope, corr


def sign_and_truth_after_the_estimate(run, ref_real, sd):
    """EVALUATION ONLY (after the estimate): the recovered series follows the TRUE displacement with the right sign (receding positive) and the right size within the slope of the I/Q route."""
    t = np.asarray(sd.displacement.t_s)
    d = np.asarray(sd.displacement.displacement_m)
    truth = K4.truth_osc(t, ref_real.oscillation, ref_real.scenario.mixer.scene.c)
    d0 = d - np.mean(d)
    slope = float(np.dot(truth, d0) / np.dot(truth, truth))
    corr = float(np.corrcoef(truth, d0)[0, 1])
    return slope, corr


# ====================================================================================================== lab-class (2.1475 GHz, 5.05 MHz steps, N = 100, 0.5 ms dwell: EXAMPLES)
@pytest.mark.parametrize("scene", ("single", "multi"))
def test_lab_class_real_reference_recovers_the_signed_oscillation_and_matches_the_iq_route_within_the_derived_mirror_bound(scene):
    rr, run, ref_i, run_i, res_i, sd = check_against_the_iq_route(scene, "lab", False, f_tol_hz=1.0e-6)
    osc = rr.oscillation
    assert rr.waveform == "sfcw" and rr.architecture == "real" and rr.planned_steps[0]["status"] == "SUPPORTED" and rr.expected_run["status"] == "RUNS"
    assert osc["f_m_hz"] == 0.2 and sd.band_m == (1.2, 1.8) and sd.mirror_ratio_band_max < 1.0e-3 and sd.mirror_displacement_bound_m < 1.0e-5          # PB6c numbers: rho 4.4e-4, 8.8e-6 m
    check_the_signed_shape_after_the_estimate(run, rr, sd, res_i, ref_i)                              # signed (receding > 0): the sign is the DECLARATION of the band; derived tolerances
    # the estimate does not carry the truth: amplitude / phase error stated after the fact, next to the DERIVED mirror bound and the taper scale error common to both routes
    fit = amp(run)
    assert abs(fit.amplitude_m / osc["x_r_m"] - 1.0) <= 2.0e-3 + sd.mirror_amplitude_bias_bound_rel      # EMPIRICAL 2e-3: the -1.3e-3 taper scale error of the 'weights' centroid (PB6c) + rounding
    assert abs(fit.phase_rad - osc["phi_m_rad"]) <= 5.0e-3 + sd.mirror_phase_bound_rad                    # EMPIRICAL 5e-3 rad (observed 4.3e-4 single)


@pytest.mark.parametrize("with_if", (False, True))
def test_scaled_single_real_reference_with_and_without_the_if_chain(with_if):
    rr, run, ref_i, run_i, res_i, sd = check_against_the_iq_route("single", "scaled", with_if, f_tol_hz=1.0e-4)
    assert sd.band_m == pytest.approx((0.27, 0.33)) and rr.scenario.dsp[0].params["plan"].max_range_m == pytest.approx(0.45) and sd.mirror_ratio_band_max < 0.01
    check_the_signed_shape_after_the_estimate(run, rr, sd, res_i, ref_i)                              # derived tolerances (PB6g-R4); the observed slope - 1 is -4.9e-3 (the I/Q route's own -2.5e-3 + real minus I/Q -2.4e-3)
    if with_if:
        assert run.if_ is not None and run.if_.bound_status == "DERIVED_CONDITIONAL" and run.certified is False


def test_declared_taper_is_reachable_through_the_route_and_removes_the_first_order_scale_error():
    """centroid='declared_taper' with `step_amplitudes` (instrument CALIBRATION: the mean |z_k| per step of the I/Q twin record) reaches displacement_from_sfcw_real: the amplitude moves toward the truth
    by about the 'weights' centroid scale error (-1.3e-3, PB6c) -- the sign and the size of the change are derived, the truth is used only to read the result AFTER the estimate."""
    rr, run = K4.real_route_reference_run("single", "lab", False)
    ref_i, run_i = K4.reference_run("sfcw", "iq", "single", "lab", False)
    z = np.asarray(run_i.record.samples).reshape(-1, 100)                       # one sample per dwell (lab): rows = sweeps
    a_k = np.mean(np.abs(z), axis=0)
    p = dict(rr.scenario.dsp[0].params, centroid="declared_taper", step_amplitudes=a_k)
    out = ec.apply_dsp(run.record, ec.DSPStep("d2", "sfcw_displacement", p))
    x_r = rr.oscillation["x_r_m"]
    a_w, a_d = amp(run).amplitude_m, out.results["oscillation"].fit.amplitude_m
    assert abs(a_d / x_r - 1.0) < abs(a_w / x_r - 1.0) and abs(a_d / a_w - 1.0) <= 3.0e-3 and abs(a_d / a_w - 1.0) >= 5.0e-4
    assert out.results["sfcw_displacement"].taper_scale_error_rel != out.results["sfcw_displacement"].taper_scale_error_rel      # NaN: the taper is not MEASURED from a real record
    with pytest.raises(SM.SfcwMotionRefusal) as ex:
        ec.apply_dsp(run.record, ec.DSPStep("d3", "sfcw_displacement", dict(rr.scenario.dsp[0].params, centroid="measured_taper")))
    assert ex.value.parameter == "centroid"


# ====================================================================================================== the premise is DECLARED, not checkable: RUN-ONLY stays where it is violated
def test_scaled_heterogeneous_real_references_stay_run_only_and_the_premise_violation_is_silent():
    for wi in (False, True):
        with pytest.raises(xr.ExtReferenceRefusal) as ex:
            xr.reference_scenario("sfcw", architecture="real", scene="multi", scale="scaled", with_if=wi, sfcw_real_route=True)
        assert ex.value.parameter == "sfcw_real_route" and "0.9506" in str(ex.value) and "SILENT" in str(ex.value)
    ref = xr.reference_scenario("sfcw", architecture="real", scene="multi", scale="scaled", with_if=False)
    assert ref.scenario.dsp == () and ref.planned_steps[0]["status"] == "REFUSED"                      # the default is unchanged: RUN-ONLY
    # N-SFCW-REAL-PREMISE: a caller who DECLARES the premise anyway (plan.max_range_m = 0.45 < c / (4 df) = 0.5 m) gets a result with NO refusal and NO flag, but the static line at 0.675 m has
    # an image in the band: the recovered amplitude differs from the I/Q route by MORE than the mirror bound 2 rho (PB6c measured -1.5 %): the guard cannot see it from one real channel
    run = ec.run(ref.scenario)
    ref_i, run_i = K4.reference_run("sfcw", "iq", "multi", "scaled", False)
    plan = dataclasses.replace(ref_i.scenario.dsp[0].params["plan"], max_range_m=0.45)
    p = dict(plan=plan, range_band_m=(0.27, 0.33), dc="none", n_fft=64, range_m=0.3, f_bracket_hz=(1.5, 2.6), t_ref_s=0.0)
    out = ec.apply_dsp(run.record, ec.DSPStep("d", "sfcw_displacement", p))
    sd = out.results["sfcw_displacement"]
    res_i = SM.displacement_from_sfcw(run_i.record, ref_i.scenario.dsp[0].params["plan"], window="hann", dc="none", centroid="weights", range_m=0.3, n_fft=64)
    a_r = out.results["oscillation"].fit.amplitude_m
    a_i = ref_amp_iq(res_i, xr.reference_scenario("sfcw", architecture="iq", scene="multi", scale="scaled"))
    rho = sd.mirror_ratio_band_max
    # outside the DERIVED first-order bound 2 rho + rho^2 / (1 - rho) of the declared target (the claim is only 'outside the stated bound': no safety factor; observed 1.63e-2 against 1.09e-2);
    # upper cap 3e-2 is EMPIRICAL (observed 1.63e-2: 'a few per cent', not a gross failure; the interferer's image amplitude has no derived bound here)
    assert abs(a_r / a_i - 1.0) > sd.mirror_amplitude_bias_bound_rel + rho * rho / (1.0 - rho) and abs(a_r / a_i - 1.0) < 0.03
    assert not any("premise" in w.lower() or "lower half" in w.lower() for w in out.warnings)                       # no flag
    e = next(x for x in ec.SUPPORT_MATRIX if x.id == "N-SFCW-REAL-PREMISE")
    assert (e.status, e.parameter) == ("NOT_EVALUATED", None) and "SILENT" in e.reason and "-1.5 %" in e.reason


def test_the_unsupported_combinations_of_the_real_route_are_refused_by_name_and_the_plain_route_is_unchanged():
    rr, run = K4.real_route_reference_run("single", "scaled", False)
    step = rr.scenario.dsp[0]
    plan = step.params["plan"]
    p = dict(step.params)

    def apply(**over):
        q = dict(p)
        q.update(over)
        for k in [k for k, v in q.items() if v is None]:
            q.pop(k)
        return ec.apply_dsp(run.record, ec.DSPStep("d", "sfcw_displacement", q))

    ec_names = {}
    for label, over, exc, par in (
            ("plan: the lower-half premise is not declared (max_range_m >= c / (4 df))", dict(plan=dataclasses.replace(plan, max_range_m=0.99)), SM.SfcwMotionRefusal, "plan"),
            ("band wider than plan.max_range_m", dict(range_band_m=(0.1, 0.9)), SM.SfcwMotionRefusal, "range_band_m"),
            ("band not 0 < R_lo < R_hi", dict(range_band_m=(0.33, 0.27)), SM.SfcwMotionRefusal, "range_band_m"),
            ("mirror image in the main lobe (R + R_bin within the main-lobe edge of c / (2 df))", dict(range_band_m=(0.2, 0.4), range_m=0.3), SM.SfcwMotionRefusal, "range_band_m"),
            ("band far from the target (the dominant line is outside it)", dict(range_band_m=(0.05, 0.12), range_m=None, bin_index=None), SM.SfcwMotionRefusal, "range_band_m"),
            ("a search interval of the I/Q route", dict(search_range_m=(0.2, 0.4)), ec.ExtChainRefusal, "search_range_m"),
            ("measured taper of a real record", dict(centroid="measured_taper"), SM.SfcwMotionRefusal, "centroid")):
        with pytest.raises(exc) as ex:
            apply(**over)
        assert ex.value.parameter == par, label
        ec_names[label] = str(ex.value)
    assert "main-lobe" in ec_names["mirror image in the main lobe (R + R_bin within the main-lobe edge of c / (2 df))"]
    # parameters of the real route without a band: refused by name, never ignored
    for k, v in (("max_mirror_ratio", 0.02), ("step_amplitudes", np.ones(plan.n_steps))):
        q = dict(p)
        q.pop("range_band_m")
        q[k] = v
        with pytest.raises(ec.ExtChainRefusal) as ex:
            ec.apply_dsp(run.record, ec.DSPStep("d", "sfcw_displacement", q))
        assert ex.value.parameter == k
    # the plain route (no band) on a real record: the accepted refusal 'record', unchanged (R-SFCW-DISPLACEMENT-REAL)
    q = dict(p)
    q.pop("range_band_m")
    with pytest.raises(SM.SfcwMotionRefusal) as ex:
        ec.apply_dsp(run.record, ec.DSPStep("d", "sfcw_displacement", q))
    assert ex.value.parameter == "record"
    # a declared band with an I/Q record: refused by name (the plain route is the I/Q route)
    ref_i, run_i = K4.reference_run("sfcw", "iq", "single", "scaled", False)
    with pytest.raises(ec.ExtChainRefusal) as ex:
        ec.apply_dsp(run_i.record, ec.DSPStep("d", "sfcw_displacement", dict(p, plan=ref_i.scenario.dsp[0].params["plan"])))
    assert ex.value.parameter == "range_band_m"
    # estimator rule: ground-truth / scene / simulation objects are refused as the data slot
    for bad in (run.truth.nominal, run.truth, run.mixer, run.echoes, run):
        with pytest.raises(ec.ExtChainRefusal) as ex:
            ec.apply_dsp(bad, ec.DSPStep("d", "sfcw_displacement", p))
        assert ex.value.parameter == "source"


def test_the_iq_route_is_unchanged_by_the_new_parameters():
    ref_i, run_i = K4.reference_run("sfcw", "iq", "single", "scaled", False)
    step = ref_i.scenario.dsp[0]
    again = ec.apply_dsp(run_i.record, step)
    a, b = again.results["sfcw_displacement"], run_i.dsp["disp"].results["sfcw_displacement"]
    assert type(a) is SM.SfcwDisplacementResult is type(b) and not isinstance(a, SM.SfcwRealDisplacementResult)
    assert np.array_equal(np.asarray(a.displacement.displacement_m), np.asarray(b.displacement.displacement_m))
    direct = SM.displacement_from_sfcw(run_i.record, **{k: v for k, v in step.params.items() if k in ("window", "n_fft", "dc", "centroid", "range_m")}, plan=step.params["plan"])
    assert np.array_equal(np.asarray(direct.displacement.displacement_m), np.asarray(a.displacement.displacement_m))
    ev = ec.evaluate(run_i).steps["disp"]
    assert not any(k.startswith("mirror") for k in ev.uncertainty) and "real_route" not in ev.conditions
    assert set(inspect.signature(SM.displacement_from_sfcw).parameters) - {"record"} <= ec.ROUTE_PARAMETERS["sfcw_displacement"]
    assert set(inspect.signature(SM.displacement_from_sfcw_real).parameters) - {"record"} <= ec.ROUTE_PARAMETERS["sfcw_displacement"]


# ====================================================================================================== estimator rule and evaluation (AFTER the estimates)
def test_the_real_route_estimate_does_not_depend_on_the_ground_truth_or_on_anything_but_the_samples():
    rr, run = K4.real_route_reference_run("single", "lab", False)
    run2 = ec.run(rr.scenario, with_truth=False)
    assert run.truth is not None and run2.truth is None
    a, b = run.dsp["disp"].results, run2.dsp["disp"].results
    assert np.array_equal(np.asarray(a["sfcw_displacement"].displacement.displacement_m), np.asarray(b["sfcw_displacement"].displacement.displacement_m))
    assert a["oscillation"].fit.amplitude_m == b["oscillation"].fit.amplitude_m and a["oscillation"].fit.f_hz == b["oscillation"].fit.f_hz
    # a record rebuilt from the bare samples (no x_ref_v, no flags beyond the grid) gives the same estimate bit for bit: the route reads samples, instants and flags only
    rec = R.from_arrays(np.asarray(run.record.samples).copy(), float(run.record.fs), float(run.record.t_s[0]))
    c = ec.apply_dsp(rec, rr.scenario.dsp[0])
    assert np.array_equal(np.asarray(c.results["sfcw_displacement"].displacement.displacement_m), np.asarray(a["sfcw_displacement"].displacement.displacement_m))
    import ast
    nodes = list(ast.walk(ast.parse(inspect.getsource(ec._dsp_sfcw_displacement))))
    assert not any(isinstance(n, ast.Attribute) and n.attr in ("truth", "nominal", "dense", "ground_truth") for n in nodes)
    assert not any(isinstance(n, ast.Name) and n.id in ("ground_truth", "RunTruth") for n in nodes)


def test_evaluate_reports_the_mirror_bounds_next_to_the_raw_error_and_states_the_declarations():
    rr, run = K4.real_route_reference_run("single", "lab", False)
    ev = ec.evaluate(run).steps["disp"]
    sd = run.dsp["disp"].results["sfcw_displacement"]
    osc = rr.oscillation
    assert ev.route == "sfcw_displacement"
    assert ev.errors["amplitude_m"] == pytest.approx(amp(run).amplitude_m - osc["x_r_m"], rel=1e-12)
    key = "mirror_real_minus_iq_displacement_bound_m_peak_to_peak"                                      # PB6g-R1: the key says WHAT it bounds (the old name 'mirror_displacement_bound_...' did not)
    assert "mirror_displacement_bound_m_peak_to_peak" not in ev.uncertainty
    assert ev.uncertainty[key] == sd.mirror_displacement_bound_m and ev.uncertainty["mirror_ratio_band_max"] == sd.mirror_ratio_band_max
    assert "real-minus-I/Q mirror contribution ONLY" in ev.statement and "I/Q route's own terms" in ev.statement
    assert "cause is NOT identified" in ev.statement and "lab single scene" in ev.statement           # PB6g-R1b: no unverified attribution of the scaled-scene shortfall to taper / delay
    assert "larger than the mirror bound in the scaled scenes" not in ev.statement
    assert ev.uncertainty["mirror_amplitude_bias_bound_rel"] == pytest.approx(2.0 * sd.mirror_ratio_band_max) and ev.uncertainty["mirror_phase_bound_rad"] == sd.mirror_phase_bound_rad
    assert "REAL-record route" in ev.statement and "DECLARATION" in ev.statement and "silent" in ev.statement
    assert "N-SFCW-REAL-PREMISE" in ev.conditions["real_route"] and "(1.2, 1.8)" in ev.conditions["real_route"]
    # never tighter than the derived uncertainty: the raw displacement error is reported, not replaced by the bound
    assert ev.errors["displacement_max_abs_m"] > 0.0 and run.certified is False


def p2p(x):
    x = np.asarray(x, dtype=float)
    return float(np.max(x) - np.min(x))


@pytest.mark.parametrize("scale", ("scaled", "lab"))
def test_the_mirror_key_bounds_the_real_minus_iq_term_only_and_the_error_versus_truth_also_holds_the_iq_routes_own_terms(scale):
    """PB6g-R1. DERIVED: with the same sweeps, d_real - truth = (d_iq - truth) + (d_real - d_iq), so  p2p(d_real - truth) <= p2p(d_iq - truth) + p2p(d_real - d_iq)  (triangle inequality of the
    peak-to-peak seminorm) and p2p(d_real - d_iq) <= mirror bound (PB6c). The key therefore bounds the error versus truth ONLY up to the I/Q route's own error: the raw peak-to-peak error versus the
    closed-form truth is reported next to it and MAY exceed it (MEASURED here, EMPIRICAL: scaled single 5.0e-4 m against 2.9e-4 m; lab single 1.1e-5 m against 8.8e-6 m)."""
    rr, run = K4.real_route_reference_run("single", scale, False)
    res_i, ref_i, run_i = twin_route("single", scale, False, rr)
    sd = run.dsp["disp"].results["sfcw_displacement"]
    t = np.asarray(sd.displacement.t_s)
    truth = K4.truth_osc(t, rr.oscillation, rr.scenario.mixer.scene.c)
    d_r = np.asarray(sd.displacement.displacement_m)
    d_i = np.asarray(res_i.displacement.displacement_m)
    e_r, e_i = p2p((d_r - d_r.mean()) - (truth - truth.mean())), p2p((d_i - d_i.mean()) - (truth - truth.mean()))
    bound = ec.evaluate(run).steps["disp"].uncertainty["mirror_real_minus_iq_displacement_bound_m_peak_to_peak"]
    assert p2p(d_r - d_i) <= bound + 1.0e-9
    assert e_r <= e_i + bound + 1.0e-9                                                                 # the derived decomposition
    assert e_r > bound                                                                                # the raw error exceeds the key: it is NOT a bound on the error versus truth


# ====================================================================================================== ext_reference: the opt-in and the unchanged defaults
def test_reference_opt_in_builds_the_verified_steps_and_leaves_the_defaults_alone():
    default_names = xr.names()
    assert len(default_names) == len(xr.catalogue()) - sum(1 for r in xr.catalogue() if not r["buildable"])
    for scale, scene, wi in (("lab", "single", False), ("lab", "multi", False), ("scaled", "single", False), ("scaled", "single", True)):
        d = xr.reference_scenario("sfcw", architecture="real", scene=scene, scale=scale, with_if=wi)
        o = xr.reference_scenario("sfcw", architecture="real", scene=scene, scale=scale, with_if=wi, sfcw_real_route=True)
        assert d.name == o.name and d.scenario.dsp == () and [(s["route"], s["status"]) for s in d.planned_steps] == [("sfcw_displacement", "REFUSED")]
        assert "R-SFCW-DISPLACEMENT-REAL" in {s["id"] for s in d.support} and "NOT IMPLEMENTED" in d.planned_steps[0]["reason"] and "RUN-ONLY" in d.planned_steps[0]["reason"]
        assert [(s["route"], s["status"]) for s in o.planned_steps] == [("sfcw_displacement", "SUPPORTED")]
        ids = {s["id"]: s for s in o.support}
        assert ids["S-SFCW-DISPLACEMENT-REAL-BAND"]["status"] == "SUPPORTED" and ids["R-SFCW-REAL-BAND"]["parameter"] == "range_band_m" and ids["N-SFCW-REAL-PREMISE"]["status"] == "NOT_EVALUATED"
        assert "R-SFCW-DISPLACEMENT-REAL" not in ids
        step = o.scenario.dsp[0]
        assert step.route == "sfcw_displacement" and "range_band_m" in step.params and step.params["dc"] == "none" and step.params["centroid"] == "weights"
        assert step.params["plan"].max_range_m < step.params["plan"].c_mps / (4.0 * step.params["plan"].df_hz)
        c = {x.name: x for x in o.checks}
        assert c["real_route_lower_half"].status in ("OK", "MARGINAL") and c["real_route_band_inside_plan"].status == "OK" and "real_route_lower_half" not in {x.name for x in d.checks}
        plain = o.to_plain()
        assert plain["sfcw_real_route"]["range_band_m"] == list(step.params["range_band_m"]) and o.expected_run["status"] == "RUNS"
        assert d.to_plain().get("sfcw_real_route") is None                                                    # the scene itself is the same: only the planned step differs
        assert d.scenario.mixer.scene.targets == o.scenario.mixer.scene.targets and (d.scenario.fs_hz, d.scenario.n_samples, d.scenario.t0_s) == (o.scenario.fs_hz, o.scenario.n_samples, o.scenario.t0_s)
    assert xr.names() == default_names


def test_reference_opt_in_is_refused_by_name_where_it_does_not_apply():
    for kw in (dict(waveform="sfcw", architecture="iq"), dict(waveform="sawtooth", architecture="real"), dict(waveform="cw", architecture="real", scale="lab")):
        with pytest.raises(xr.ExtReferenceRefusal) as ex:
            xr.reference_scenario(kw.pop("waveform"), sfcw_real_route=True, **kw)
        assert ex.value.parameter == "sfcw_real_route"
    with pytest.raises(xr.ExtReferenceRefusal) as ex:
        xr.reference_scenario("sfcw", architecture="real", sfcw_real_route="yes")
    assert ex.value.parameter == "sfcw_real_route"
    assert "sfcw_real_route" in inspect.signature(xr.reference_scenario).parameters and inspect.signature(xr.reference_scenario).parameters["sfcw_real_route"].default is False
    with pytest.raises(xr.ExtReferenceRefusal) as ex:
        xr.reference_scenario("sfcw", architecture="real", scale="lab", with_if=True, sfcw_real_route=True)                  # the unbuildable lab-class IF chain stays refused by its own parameter
    assert ex.value.parameter == "with_if"


# ====================================================================================================== the matrix and the route surface
def test_matrix_entries_and_route_surface():
    e = {x.id: x for x in ec.SUPPORT_MATRIX}
    assert (e["S-SFCW-DISPLACEMENT-REAL-BAND"].status, e["S-SFCW-DISPLACEMENT-REAL-BAND"].parameter) == ("SUPPORTED", None)
    assert (e["R-SFCW-REAL-BAND"].status, e["R-SFCW-REAL-BAND"].parameter) == ("REFUSED", "range_band_m")
    assert (e["R-SFCW-DISPLACEMENT-REAL"].status, e["R-SFCW-DISPLACEMENT-REAL"].parameter) == ("REFUSED", "record")
    rs = e["S-SFCW-DISPLACEMENT-REAL-BAND"].reason
    for key in ("PB6c VERIFIED", "THE SIGN IS A DECLARATION", "arcsin(rho)", "2 rho", "1 %", "8.5e-7 m", "0.2000001", "A = 2.9955e-3", "plan.max_range_m", "unchanged bit for bit"):
        assert key in rs + e["S-SFCW-DISPLACEMENT-REAL-BAND"].combination, key
    old = e["R-SFCW-DISPLACEMENT-REAL"].reason
    assert old.count("is lost") == 1 and "NOT IMPLEMENTED / NOT VERIFIED" in old and "PLAIN route" in old and "POSITIVE RANGE" in old and "RUN-ONLY" in old and "S-SFCW-DISPLACEMENT-REAL-BAND" in old
    # the route list and the parameter sets (Phase A asserts set(ROUTES) == its own table: no route was added)
    assert ec.ROUTES == ("cw_displacement", "cw_sidebands", "fmcw_displacement", "range_time", "range_doppler", "stft_ridge", "sfcw_profile", "iq_identifiability", "sfcw_displacement")
    assert {"range_band_m", "max_mirror_ratio", "step_amplitudes"} <= ec.ROUTE_PARAMETERS["sfcw_displacement"]
    assert not {"range_band_m", "max_mirror_ratio", "step_amplitudes"} & ec.ROUTE_PARAMETERS["sfcw_profile"]
    assert "range_band_m" in K4.PROBES["R-SFCW-REAL-BAND"] or K4.PROBES["R-SFCW-REAL-BAND"][2] == "range_band_m"
    K4.probe_s_sfcw_displacement_real_band()
    K4.probe_n_sfcw_real_premise()                                                                       # PB6g-R3: the NOT_EVALUATED probe is executed here (E9 parametrizes SUPPORTED / REFUSED only)
    with pytest.raises(ec.ExtChainRefusal) as ex:
        ec.DSPStep("d", "sfcw_profile", dict(plan=None, range_band_m=(1.0, 2.0)))
    assert ex.value.parameter == "dsp.d.params"


def test_the_coherent_input_error_entry_states_the_measured_mechanism_and_the_sampling_density():
    """F4 / F5 of PB6c: the 1 / h^2 mechanism is VERIFIED (exponent -2.0, local range -1.9 .. -2.1), the minimal assumed error is h-independent, the refusal is iff 4 e / h^2 > K, and the sampling
    density statement is quantified (>= 10 samples per dwell always refused: measured at 10 and 20 per dwell over eight dwells; 8 per dwell NOT measured over eight dwells; 3 .. 6 window
    dependent; PB6g-R2). The wording of PB4 (SEVERAL times per dwell, SAMPLING DENSITY, ONE sample per dwell) is kept."""
    e = {x.id: x for x in ec.SUPPORT_MATRIX}
    c = e["R-OSC-SFCW-COHERENT-INPUT-ERROR"]
    assert (c.status, c.parameter) == ("REFUSED", "if_spec.input_error_bound_v")
    assert "SEVERAL times per dwell" in c.combination and "SAMPLING DENSITY" in c.reason and "ONE sample per dwell" in c.reason
    assert "not separately verified" not in c.reason and "expected mechanism" not in c.reason
    for key in ("1 / h^2", "-2.0", "-1.9 .. -2.1", "-1.998", "0.016", "statistical only", "EXTRAPOLATED", "h-independent", "6e-11 .. 8e-10 V", "4 e / h^2 > K", "0.093", ">= 10 samples per dwell",
                "measured at 10 and 20 per dwell, eight dwells", "8 samples per dwell (h = 2.5e-5 s) was NOT measured over eight dwells", "window dependent", "ALWAYS refused"):
        assert key in c.reason, key
    assert ">= 8 samples per dwell" not in c.reason and "(h <= 2e-5 s)" not in c.reason                # the overstated threshold is gone (10 per dwell = 2e-5 s, 8 per dwell = 2.5e-5 s)
    s = e["S-OSC-SWEPT-IF"].reason
    assert "SEVERAL times per dwell" in s and "10 and 20 samples per dwell" in s and "observed over eight dwells" in s and "3 .. 6 per dwell depend on the window" in s
    assert "from 8 samples per dwell" not in s and "ALL windows refused at 10 and 20 samples per dwell (8 per dwell: refused in the matrix probe" in s
