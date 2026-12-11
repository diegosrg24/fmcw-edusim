"""PB4 -- END-TO-END SFCW chain for the 0.2 Hz oscillation: reference scenarios `ref_sfcw_*` ->  generation -> TX -> propagation -> echoes -> E5 mixer -> [IF chain, PB1 opt-in] -> E7 ADC -> record ->
dsp_sfcw_motion.displacement_from_sfcw (PB3: per-sweep profile, one range bin, explicit unwrap, lambda_eff = c / (f0 + k_g df)) -> evaluate (truth AFTER the estimates). SYNTHETIC.

LAB class (f0 = 2.1475 GHz, df = 5.05 MHz, N = 100, T_step = 0.5 ms: sweep 50 ms; ONE sample per dwell; 5 periods = 25 s = 50 000 samples at 2 kHz: the RF carrier is never sampled, the E5
difference channel gives the settled dwell values). The lab-class SFCW through an IF chain is not buildable (it would need several samples per dwell over 25 s: > 2^16 samples, REFUSED
with_if); the chain is exercised on the SCALED scene (c = 1000 m/s, f0 = 1 kHz, df = 500 Hz, N = 8, T_step = 4 ms, 2 Hz, 3 cm, 32 samples per dwell at 8 kHz, 3 kHz chain).

Oracles (independent of ext_chain / dsp_sfcw_motion): the exact retarded-time displacement, the E5 per-target settled dwell values + numpy direct summation of the profile bin with scipy windows
(the PB3 oracles re-derived in test_ext_b4_common), the PB3 budget terms (curvature of the weighted sweep average, off-bin time-correction residual, quantization asin bound).
"""
import math

import numpy as np
import pytest

import test_ext_b3_common as B3
import test_ext_b4_common as K
from fmcwsim import dsp_sfcw_motion as SM
from fmcwsim import ext_chain as ec

TWO_PI = 2.0 * math.pi


def get(waveform_args):
    ref, run = K.reference_run("sfcw", *waveform_args)
    res = run.dsp["disp"].results["sfcw_displacement"]
    return ref, run, res, run.dsp["disp"].results["oscillation"]


def truth_series(res, ref):
    return K.truth_osc(np.asarray(res.t_s), ref.oscillation, ref.scenario.mixer.scene.c)


# ======================================================================================================= LAB
def test_lab_iq_single_target_recovers_the_oscillation_within_the_derived_budget_and_reports_the_conditions():
    ref, run, res, osc = get(("iq", "single", "lab", False, 12))
    fit = osc.fit
    budget, lead, quant = K.sfcw_budget(run, ref, res)
    err = float(np.max(np.abs(np.asarray(res.displacement_m) - truth_series(res, ref))))
    assert err <= budget, (err, budget, lead, quant)
    assert abs(fit.amplitude_m - 3.0e-3) <= lead + 2.0 * quant + 1.0e-9                                   # PB3 criterion: curvature + the quantization bound (twice)
    assert abs(fit.f_hz - 0.2) <= 1.0e-4 * (1.0 / res.t_obs_s)                                            # EMPIRICAL: 1e-4 of the resolution 1 / T_obs (observed 1e-6)
    assert abs(B3.wrap(fit.phase_rad - 0.8)) <= 2.0 * quant / 3.0e-3 + 1.0e-3                              # quantization bound / x_r + the EMPIRICAL 1 mrad (reflection delay, time correction)
    assert res.n_sweeps_used == 499 and res.n_sweeps_dropped_leading == 1 and fit.periods == pytest.approx(4.99, abs=0.02)
    assert "strongest bin" in res.bin_selection or "DECLARED range_m" in res.bin_selection
    assert abs(res.bin_range_m - 1.5) <= 0.5 * res.resolution_cell_m and res.straddle_status == "WITHIN_MAINLOBE" and res.migration_status == "WITHIN_CELL"
    assert res.unwrap_n_corrections == 0 and res.unwrap_margin_rad > 3.0 and res.intra_sweep_status == "SMALL" and res.input_certified is False
    ev = ec.evaluate(run).steps["disp"]
    assert ev.errors["displacement_max_abs_m"] == pytest.approx(err, abs=1.0e-9)               # EMPIRICAL 1e-9 m: two independent retarded-time solvers (observed 1e-11 m)
    assert ev.errors["amplitude_m"] == fit.amplitude_m - 3.0e-3
    assert ev.uncertainty["resolution_hz"] == pytest.approx(1.0 / res.t_obs_s, rel=1e-12) and ev.uncertainty["wrap_ambiguity_m"] == res.displacement.absolute_ambiguity_m
    assert abs(ev.errors["frequency_hz"]) < ev.uncertainty["resolution_hz"] and ev.conditions["unwrap_corrections"] == 0 and "observation_statement" in ev.conditions
    assert ev.uncertainty["taper_scale_error_rel_reported"] == pytest.approx(res.taper_scale_error_rel, rel=1e-12)


def test_lab_iq_multi_target_error_is_the_first_order_leakage_of_the_static_and_constant_velocity_lines():
    """static (3 cells) + constant velocity (6 cells, +0.05 m/s) + oscillating; the 'weights' centroid (a measured taper would be contaminated by the other lines at first order): the error series
    equals the PB3 first-order leakage model summed over the two lines + the DERIVED taper terms of the clean target, up to the second-order + budget residual."""
    ref, run, res, osc = get(("iq", "multi", "lab", False, 12))
    pred, rho, second = K.sfcw_leakage_prediction(run, ref, res, others=(1, 2))
    tap = K.sfcw_taper_series(run, ref, res)
    err = np.asarray(res.displacement_m) - truth_series(res, ref)
    budget, lead, quant = K.sfcw_budget(run, ref, res)
    resid = float(np.max(np.abs(err - (pred - np.mean(pred)) - tap)))
    assert resid <= second + budget + 2.0 * 3.0e-7, (resid, second, budget, rho)
    assert 5.0e-4 < rho < 0.1 and float(np.max(np.abs(pred))) > 1.0e-6                                      # a REAL effect in the first-order domain
    assert resid <= max(0.25 * float(np.max(np.abs(pred))), budget + 6.0e-7)                              # the model explains it (EMPIRICAL 75 %) down to the budget floor
    n_st, t_step, df, f0, spd, first = K.sfcw_geometry(ref)
    a_k = np.mean(np.abs(K.sfcw_dwell_values(run, ref, res.sweep_numbers)[0]), axis=0)
    rel = df * (B3.centroid_np("hann", n_st, a_k) - B3.centroid_np("hann", n_st)) / (f0 + B3.centroid_np("hann", n_st) * df)
    # the REPORTED taper scale error is measured from the digitalized |z_k|: the other lines contaminate it at first order (observed 7 %): EMPIRICAL 15 %; the clean-target oracle is used below
    assert res.weight_centroid_mode == "weights" and res.taper_scale_error_rel == pytest.approx(rel, rel=0.15) and res.straddle_status == "WITHIN_MAINLOBE"
    assert abs(osc.fit.f_hz - 0.2) <= 1.0e-3 * (1.0 / res.t_obs_s)
    assert abs(osc.fit.amplitude_m - 3.0e-3) <= float(np.max(np.abs(pred))) + float(np.max(np.abs(tap))) + budget + second


def test_lab_real_record_has_no_displacement_step_and_the_estimator_refuses_by_name():
    ref, run = K.reference_run("sfcw", "real", "single", "lab", False, 12)
    assert run.dsp == {} and not run.record.is_iq and ref.scenario.dsp == () and [p["status"] for p in ref.planned_steps] == ["REFUSED"]
    plan = K.reference("sfcw", "iq", "single", "lab", False, 12).scenario.dsp[0].params["plan"]
    with pytest.raises(SM.SfcwMotionRefusal) as ex:
        ec.apply_dsp(run.record, ec.DSPStep("d", "sfcw_displacement", dict(plan=plan, dc="none", range_m=1.5)))
    assert ex.value.parameter == "record"


@pytest.mark.parametrize("bits", (8, 12))
def test_lab_quantization_floor_follows_the_adc_resolution(bits):
    ref, run, res, osc = get(("iq", "single", "lab", False, bits))
    budget, lead, quant = K.sfcw_budget(run, ref, res)
    assert abs(osc.fit.amplitude_m - 3.0e-3) <= lead + 2.0 * quant + 1.0e-9
    err = float(np.max(np.abs(np.asarray(res.displacement_m) - truth_series(res, ref))))
    assert err <= budget
    if bits == 8:
        ref12, run12, res12, _ = get(("iq", "single", "lab", False, 12))
        err12 = float(np.max(np.abs(np.asarray(res12.displacement_m) - truth_series(res12, ref12))))
        assert err > 2.0 * err12                                                                          # the floor decreases with the resolution (observed 20x)


# ======================================================================================================= SCALED (no chain / through the chain)
@pytest.mark.parametrize("with_if", (False, True))
def test_scaled_iq_single_target_through_and_without_the_chain(with_if):
    ref, run, res, osc = get(("iq", "single", "scaled", with_if, 12))
    budget, lead, quant = K.sfcw_budget(run, ref, res)
    err = float(np.max(np.abs(np.asarray(res.displacement_m) - truth_series(res, ref))))
    assert abs(osc.fit.amplitude_m - 0.03) <= budget and err <= budget + 0.5 * lead
    assert abs(osc.fit.f_hz - 2.0) <= 1.0e-3 * 2.0 and osc.fit.periods == pytest.approx(5.0, abs=0.1)
    assert res.unwrap_n_corrections == 0 and res.input_certified is False and res.straddle_status == "WITHIN_MAINLOBE"
    if with_if:
        # the dwell is SETTLED through the 3 kHz chain (unity DC gain): the recovered amplitude equals the no-chain one to the quantization bounds + the EMPIRICAL 1 per mille of x_r
        ref0, run0, res0, osc0 = get(("iq", "single", "scaled", False, 12))
        b0 = K.sfcw_budget(run0, ref0, res0)[2]
        assert abs(osc.fit.amplitude_m - osc0.fit.amplitude_m) <= 2.0 * (quant + b0) + 1.0e-3 * 0.03
        assert run.if_.bound_status == "DERIVED_CONDITIONAL" and run.if_.settling_short is True and run.certified is False
        assert any("PB1 DERIVED_CONDITIONAL" in w for w in run.warnings) and len(run.if_.dwells["I"]) >= 8
        assert all(d.dc_level is False and math.isnan(d.predicted_output_v) for d in run.if_.dwells["I"] if d.settled)      # PB1-D8: no DC prediction for an oscillating row's dwell


@pytest.mark.parametrize("with_if", (False, True))
def test_scaled_iq_multi_target_leakage_model_and_taper_terms(with_if):
    """static (3 cells) + constant velocity (0.9 m, +0.02 m/s) + oscillating (0.3 m, 2 Hz, 3 cm), 8 steps of 4 ms: the same first-order model as the lab scene, with and without the chain."""
    ref, run, res, osc = get(("iq", "multi", "scaled", with_if, 12))
    pred, rho, second = K.sfcw_leakage_prediction(run, ref, res, others=(1, 2))
    tap = K.sfcw_taper_series(run, ref, res)
    err = np.asarray(res.displacement_m) - truth_series(res, ref)
    budget, lead, quant = K.sfcw_budget(run, ref, res)
    resid = float(np.max(np.abs(err - (pred - np.mean(pred)) - tap)))
    chain_room = 2.0e-3 * 0.03 if with_if else 0.0                                                       # EMPIRICAL 2 per mille of x_r: the in-dwell settling residual of the 3 kHz chain (DC gain 1)
    assert resid <= second + budget + chain_room + 2.0e-4 * 0.03, (resid, second, budget)
    assert 5.0e-4 < rho < 0.1 and float(np.max(np.abs(pred))) > 1.0e-6
    assert abs(osc.fit.f_hz - 2.0) <= 1.0e-2 * 2.0 and res.weight_centroid_mode == "weights"


def test_scaled_real_record_through_the_chain_is_refused_for_the_signed_displacement_by_name():
    ref, run = K.reference_run("sfcw", "real", "single", "scaled", True, 12)
    plan = K.reference("sfcw", "iq", "single", "scaled", True, 12).scenario.dsp[0].params["plan"]
    assert not run.record.is_iq and run.if_.bound_status == "DERIVED_CONDITIONAL"
    with pytest.raises(SM.SfcwMotionRefusal) as ex:
        ec.apply_dsp(run.record, ec.DSPStep("d", "sfcw_displacement", dict(plan=plan, dc="none", range_m=0.3)))
    assert ex.value.parameter == "record"


def test_at_reflection_compares_with_the_motion_at_the_reflection_instants_by_the_derived_quasi_static_delay():
    """evaluate(at_reflection=True) compares the series with the motion at t - tau / 2 (tau = 2 R / c): in the scaled scene (R = 0.3 m, c = 1000 m/s: tau = 0.6 ms) the two errors differ by
    the quasi-static delay term x(t) - x(t - tau / 2) ~ v(t) tau / 2, whose peak is v_pk tau / 2 = 2 pi f_m x_r (R / c) (DERIVED, first order); in the lab scene it is 3.8e-3 x 5e-9 s = 2e-11 m."""
    ref, run, res, osc = get(("iq", "single", "scaled", False, 12))
    e0 = ec.evaluate(run).steps["disp"]
    e1 = ec.evaluate(run, at_reflection=True).steps["disp"]
    d = res.displacement
    t = np.asarray(res.t_s)
    tau_half = ref.oscillation["R_mean_m"] / ref.scenario.mixer.scene.c
    v_pk = TWO_PI * ref.oscillation["f_m_hz"] * ref.oscillation["x_r_m"]
    osc = ref.oscillation
    x_rec = K.truth_osc(t, osc, ref.scenario.mixer.scene.c)                                                   # R at the REFLECTION instant t_r = t - tau / 2 (exact retarded-time root, mean removed)
    plain = osc["x_r_m"] * np.sin(TWO_PI * osc["f_m_hz"] * t + osc["phi_m_rad"])                               # R at the RECEPTION instant t (the default truth of evaluate)
    x_rcv = plain - np.mean(plain)
    assert float(np.max(np.abs(x_rcv - x_rec))) == pytest.approx(v_pk * tau_half, rel=0.1)                   # the quasi-static delay term: first order v_pk tau / 2 (EMPIRICAL 10 %: curvature, tau(R(t)))
    err0 = float(np.max(np.abs(np.asarray(d.displacement_m) - x_rcv)))
    err1 = float(np.max(np.abs(np.asarray(d.displacement_m) - x_rec)))
    assert e0.errors["displacement_max_abs_m"] == pytest.approx(err0, abs=1.0e-9)                             # evaluate = the independent recomputations (EMPIRICAL 1e-9 m: two retarded-time solvers)
    assert e1.errors["displacement_max_abs_m"] == pytest.approx(err1, abs=1.0e-9)
    assert abs(err0 - err1) > 0.2 * v_pk * tau_half                                                          # the two references are really different here (they differ by 2e-11 m in the lab scene)


# ======================================================================================================= estimator rule
def test_sfcw_estimates_do_not_depend_on_the_ground_truth():
    ref = K.reference("sfcw", "iq", "single", "scaled", True, 12)
    a = ec.run(ref.scenario, with_truth=True)
    b = ec.run(ref.scenario, with_truth=False)
    assert a.truth is not None and b.truth is None
    ra, rb = a.dsp["disp"].results, b.dsp["disp"].results
    assert np.array_equal(np.asarray(ra["sfcw_displacement"].displacement_m), np.asarray(rb["sfcw_displacement"].displacement_m))
    assert ra["oscillation"].fit.amplitude_m == rb["oscillation"].fit.amplitude_m and np.array_equal(np.asarray(a.record.samples), np.asarray(b.record.samples))



