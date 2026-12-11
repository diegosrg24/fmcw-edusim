"""PB4 -- END-TO-END sawtooth / triangle chain for the 0.2 Hz oscillation:  generation -> TX -> propagation -> echoes (coherent sum) -> E5 mixer -> [IF chain, PB1 opt-in] -> E7 ADC ->
digitalized record -> dsp_motion.displacement_from_fmcw  -> ext_chain.evaluate (truth AFTER the estimates).  SYNTHETIC; every value but 0.2 Hz an EXAMPLE.

Scenes: the reference scenarios of fmcwsim/ext_reference.py. LAB class (2.1475 GHz / 505 MHz / 20 ms chirp, 1.5 m, 3 mm, 0.2 Hz, 5 periods = 25 s = 50 000 samples at 2 kHz: the RF carrier is
never sampled, the E5 difference channel is used) and SCALED (c = 1000 m/s, 2 Hz, 3 cm, 0.9 m; 20 000 samples at 8 kHz). Heavy records (50 000 samples) are needed because 5 periods of 0.2 Hz
last 25 s and the beat of a 505 MHz / 20 ms sweep is 252 Hz (f_s >= 2 kHz).

Oracles (independent of ext_chain / ext_reference): the exact retarded-time displacement (closed form, test side), the E5 per-target beat samples + numpy direct transforms (first-order
leakage), scipy's own analog designs (chain response; the FOH node-sequence equivalent response derived in test_ext_b4_common), the PB3 budget terms re-derived. Every tolerance is DERIVED
(the term is written beside the assertion) or labelled EMPIRICAL.
"""
import dataclasses
import math

import numpy as np
import pytest

import test_ext_b3_common as B3
import test_ext_b4_common as K
from fmcwsim import dsp_motion as M
from fmcwsim import ext_chain as ec

TWO_PI = 2.0 * math.pi
C0 = K.C0
LAB_STEPS = {"sawtooth": ("disp",), "triangle": ("disp_up", "disp_down")}


def wrap(x):
    return B3.wrap(x)


def results(run, step):
    r = run.dsp[step].results
    return r["displacement"], r["fit"]


def truth_of(d, ref, c):
    return K.truth_osc(np.asarray(d.t_s), ref.oscillation, c)


# ======================================================================================================= LAB: single oscillating target, I/Q, no IF chain
@pytest.mark.parametrize("waveform", ("sawtooth", "triangle"))
def test_lab_iq_single_noif_recovers_the_oscillation_within_the_derived_budget(waveform):
    ref, run = K.reference_run(waveform, "iq", "single", "lab", False, 12)
    ev = ec.evaluate(run)
    osc = ref.oscillation
    assert run.status("if").status == "NOT_REQUESTED" and run.status("adc").status == "EVALUATED" and run.certified is False
    for step in LAB_STEPS[waveform]:
        d, fit = results(run, step)
        budget, lead, quant, sg2 = K.fmcw_budget(run, ref, step, d)
        err = float(np.max(np.abs(np.asarray(d.displacement_m) - truth_of(d, ref, C0))))
        assert err <= budget, (step, err, budget, lead, quant)                                    # series error: the derived terms (curvature, range video, time residual, quantization)
        assert abs(fit.amplitude_m - osc["x_r_m"]) <= budget
        assert abs(fit.f_hz - osc["f_m_hz"]) <= 1.0e-4 * (1.0 / d.t_obs_s)                       # EMPIRICAL: observed 1e-7 of the resolution 1/T_obs = 0.04 Hz; the resolution is the physical limit
        assert abs(wrap(fit.phase_rad - osc["phi_m_rad"])) <= 1.0e-3                              # EMPIRICAL (as PB3): quantization bound / x_r + the reflection delay
        assert fit.periods == pytest.approx(5.0, abs=1e-3) and d.indicators.taper_applied is True and d.ambiguity_status == "OBSERVED_STEPS_BELOW_LIMIT"
        e = ev.steps[step]
        assert e.errors["amplitude_m"] == fit.amplitude_m - osc["x_r_m"] and e.errors["frequency_hz"] == fit.f_hz - osc["f_m_hz"]       # evaluate = the same arithmetic, after the estimate
        assert e.uncertainty["resolution_hz"] == pytest.approx(1.0 / d.t_obs_s, rel=1e-12) and e.uncertainty["wrap_ambiguity_m"] == d.absolute_ambiguity_m
        assert abs(e.errors["frequency_hz"]) < e.uncertainty["resolution_hz"] and "chain_scale_error_m_first_order" not in e.uncertainty


@pytest.mark.parametrize("bits", (8, 12))
def test_the_quantization_floor_of_the_lab_sawtooth_follows_the_adc_resolution(bits):
    """Amplitude error against the ADC resolution (the undithered quantizer): within the derived budget, whose quantization term is the deterministic asin bound; the 8-bit error is larger
    than the 12-bit one (the floor), and neither goes below the systematic curvature floor."""
    ref, run = K.reference_run("sawtooth", "iq", "single", "lab", False, bits)
    d, fit = results(run, "disp")
    budget, lead, quant, sg2 = K.fmcw_budget(run, ref, "disp", d)
    assert abs(fit.amplitude_m - 3.0e-3) <= budget and quant == pytest.approx(B3.quant_phase_bound_m(run.adc.i.config.step_v, float(np.min(np.abs(d.magnitude_v))), d.wavelength_m), rel=1e-12)
    errs = [float(np.max(np.abs(np.asarray(results(K.reference_run("sawtooth", "iq", "single", "lab", False, b)[1], "disp")[0].displacement_m)
                               - truth_of(d, ref, C0)))) for b in (8, 12)]
    assert errs[0] > 2.0 * errs[1]                                                                 # the quantization floor decreases with the resolution (observed 6x)


# ======================================================================================================= LAB: through the IF chain (PB1 opt-in)
@pytest.mark.parametrize("waveform", ("sawtooth", "triangle"))
def test_lab_iq_single_through_the_chain_the_error_is_the_derived_chain_group_delay_scale_term(waveform):
    """Through the 800 Hz Butterworth chain (OscSweptIFSpec, PB1 DERIVED_CONDITIONAL declared inputs) the recovered amplitude is x_r (1 - S tau_g / f_eff): the beat read at the window centre was
    generated tau_g earlier, when the transmit carrier was lower by S tau_g, while the DECLARED carrier at the window centre assumes no delay (DERIVED here; first order). tau_g is the group delay of
    the NODE sequence of the FOH propagation at the beat frequency (Poisson sum of the analog response, scipy's own design: the images at fs +- f_b are 0.4 % and move tau_g by 0.4 %). Declaring
    the carrier f_TX - S tau_g (the chain delay is instrument knowledge, not truth) removes it."""
    ref0, run0 = K.reference_run(waveform, "iq", "single", "lab", False, 12)
    ref, run = K.reference_run(waveform, "iq", "single", "lab", True, 12)
    chain = ref.scenario.if_spec.chain
    ev = ec.evaluate(run)
    assert run.if_.bound_status == "DERIVED_CONDITIONAL" and run.status("if").status == "EVALUATED" and "OSCILLATING SWEPT" in run.status("if").detail
    assert any("PB1 DERIVED_CONDITIONAL" in w for w in run.warnings) and run.certified is False
    assert any("NOT smaller than the peak output" in w for w in run.warnings)              # the bound is stated NOT informative at the 2 kHz grid (never hidden)
    for step in LAB_STEPS[waveform]:
        d1, f1 = results(run, step)
        d0, f0 = results(run0, step)
        spb, j0, j1, S = K.fmcw_geometry(ref, step)
        f_eff = C0 / d1.wavelength_m
        tau_d = K.group_delay_discrete(chain, abs(float(d1.indicators.bin_freq_hz)), ref.scenario.fs_hz)
        pred = -ref.oscillation["x_r_m"] * S * tau_d / f_eff
        budget0, lead0, quant0, _ = K.fmcw_budget(run0, ref, step, d0)
        budget1, lead1, quant1, _ = K.fmcw_budget(run, ref, step, d1)
        diff = f1.amplitude_m - f0.amplitude_m
        assert abs(pred) > 5.0e-6 and abs(diff - pred) <= 0.02 * abs(pred) + budget0 + budget1, (step, diff, pred)       # first order; 2 % = EMPIRICAL room for the O(S tau_g / f)^2 and image terms; + the two quantization budgets
        assert np.sign(diff) == np.sign(pred) == -np.sign(S)                                                                # up ramp: smaller; down ramp: larger
        # evaluate() reports the analog-response version of the same term beside the raw error, never tighter
        e = ev.steps[step]
        assert e.uncertainty["chain_scale_error_m_first_order"] == pytest.approx(-ref.oscillation["x_r_m"] * S * e.uncertainty["chain_group_delay_s_at_f_b"] / f_eff, rel=1e-12)
        assert abs(e.uncertainty["chain_scale_error_m_first_order"] - pred) <= 0.02 * abs(pred)
        assert e.uncertainty["chain_delay_error_m_first_order"] == pytest.approx(TWO_PI * 0.2 * 3.0e-3 * e.uncertainty["chain_group_delay_s_at_f_b"], rel=1e-12)
        assert abs(e.errors["amplitude_m"] - (diff + (f0.amplitude_m - 3.0e-3))) <= 1e-18 + 1e-12 and e.conditions["chain_coupling"] == "DC-COUPLED"
        assert abs(e.errors["amplitude_m"]) > 5.0 * abs(f0.amplitude_m - 3.0e-3)           # the chain term dominates the noIF error: it is NOT hidden in a tolerance
        # the raw series error contains the scale term; the error against the truth delayed by tau_g is reported next to it
        assert e.errors["displacement_max_abs_m"] > 0.8 * abs(pred) and "displacement_max_abs_m_vs_truth_delayed_by_chain_group_delay" in e.errors
        # independent recomputation of the delayed-truth error: the exact retarded-time displacement of the oscillation evaluated tau_g EARLIER (the chain delays the motion), mean removed
        tg = e.uncertainty["chain_group_delay_s_at_f_b"]
        assert tg > 0.0
        fn = B3.sin_range(ref.oscillation["R_mean_m"], ref.oscillation["x_r_m"], ref.oscillation["f_m_hz"], ref.oscillation["phi_m_rad"])
        xd = fn(B3.retarded_time(fn, np.asarray(d1.t_s) - tg, C0))
        indep = float(np.max(np.abs(np.asarray(d1.displacement_m) - (xd - np.mean(xd)))))
        assert e.errors["displacement_max_abs_m_vs_truth_delayed_by_chain_group_delay"] == pytest.approx(indep, abs=1.0e-9)         # EMPIRICAL 1e-9 m: two independent retarded-time solvers
        # corrected declaration: the carrier at the window centre minus S tau_g restores the noIF level (derived budgets + the 2 % room)
        base = dict(ref.scenario.dsp[[s.name for s in ref.scenario.dsp].index(step)].params)
        base["carrier_hz_at_window_centre"] = base["carrier_hz_at_window_centre"] - S * tau_d
        base.pop("range_m", None)
        out = ec.apply_dsp(run.record, ec.DSPStep("fix", "fmcw_displacement", dict(base, range_m=ref.oscillation["R_mean_m"])))
        fix = out.results["fit"]
        assert abs(fix.amplitude_m - 3.0e-3) <= 0.02 * abs(pred) + budget1, (fix.amplitude_m - 3.0e-3, pred)
        assert abs(fix.amplitude_m - 3.0e-3) < 0.3 * abs(f1.amplitude_m - 3.0e-3)


def test_lab_sawtooth_through_the_chain_frequency_and_phase_are_recovered_and_the_delay_is_first_order():
    ref, run = K.reference_run("sawtooth", "iq", "single", "lab", True, 12)
    d, fit = results(run, "disp")
    e = ec.evaluate(run).steps["disp"]
    assert abs(fit.f_hz - 0.2) <= 1.0e-4 * (1.0 / d.t_obs_s) and abs(wrap(fit.phase_rad - 0.8)) <= 2.0e-3 + 2.0 * math.pi * 0.2 * e.uncertainty["chain_group_delay_s_at_f_b"]
    # the delayed-truth error is the series error minus the delay term: its max is below the raw error plus the first-order delay size
    assert e.errors["displacement_max_abs_m_vs_truth_delayed_by_chain_group_delay"] <= e.errors["displacement_max_abs_m"] + e.uncertainty["chain_delay_error_m_first_order"]


# ======================================================================================================= LAB: heterogeneous scene (static + constant velocity + oscillating)
@pytest.mark.parametrize("waveform", ("sawtooth", "triangle"))
def test_lab_iq_multi_target_error_is_the_first_order_leakage_of_the_static_and_constant_velocity_lines(waveform):
    """static (4.5 cells) + constant velocity (7 cells, v = +0.05 m/s) + oscillating, no IF chain, no taper correction (the measured |beat| would be contaminated by the other lines at first order,
    so the DERIVED taper terms of the clean target are used). The error series equals -(lambda / 4 pi) Im(D / a) summed over the two other lines (oracle: E5 per-target samples, numpy direct
    transforms at the bin frequency) + the taper terms, up to the DERIVED residual: second order |u|^2 / (1 - |u|), curvature, range video, quantization bound."""
    ref, run = K.reference_run(waveform, "iq", "multi", "lab", False, 12)
    assert run.mixer.oscillating_indices == (0,) and run.mixer.target_complex_difference_v.shape[0] == 3
    for step in LAB_STEPS[waveform]:
        d, fit = results(run, step)
        assert d.indicators.taper_applied is False
        pred, rho, second = K.leakage_prediction(run, ref, step, d, others=(1, 2))
        tap, shift, sg2 = K.taper_series(run, ref, step, d)
        err = np.asarray(d.displacement_m) - truth_of(d, ref, C0)
        budget, lead, quant, _ = K.fmcw_budget(run, ref, step, d)
        resid = float(np.max(np.abs(err - (pred - np.mean(pred)) - tap)))
        assert resid <= second + budget, (step, resid, second, budget, rho)
        assert 0.0005 < rho < 0.1 and float(np.max(np.abs(pred))) > 3.0e-7                      # the leakage is in the first-order domain (rho < 0.1) and is a REAL effect, not noise
        assert resid <= max(0.25 * float(np.max(np.abs(pred))), 2.0 * budget)                   # the model explains it (EMPIRICAL 75 %) down to the budget floor
        assert abs(fit.f_hz - 0.2) <= 1.0e-3 * (1.0 / d.t_obs_s) and abs(fit.amplitude_m - 3.0e-3) <= float(np.max(np.abs(pred))) + float(np.max(np.abs(tap))) + budget + second
        assert d.indicators.migration_status == "WITHIN_CELL"
    # the three lines are separate range cells: the second and third lines sit at the declared separations
    assert min(c.value for c in ref.checks if c.name == "min_target_separation_cells") >= 4.5 - 1e-9


# ======================================================================================================= LAB: real architecture
@pytest.mark.parametrize("with_if", (False, True))
@pytest.mark.parametrize("waveform", ("sawtooth", "triangle"))
def test_lab_real_record_recovers_the_oscillation_with_a_declared_beat_sign(waveform, with_if):
    """REAL channel: the signed displacement needs the DECLARED beat_sign (HYPOTHESIS, f_b = -S tau + f_D has the sign of -S). The same scene's I/Q twin without taper correction is the reference:
    the real-minus-I/Q amplitude difference is bounded by the DERIVED image leakage of the conjugate line (Hann DTFT at 2 f_b, numpy; first order) + the two quantization budgets (+ the chain scale
    term, equal in both, cancels)."""
    refr, runr = K.reference_run(waveform, "real", "single", "lab", with_if, 12)
    refi, runi = K.reference_run(waveform, "iq", "single", "lab", with_if, 12)
    for step in LAB_STEPS[waveform]:
        dr, fr = results(runr, step)
        di, fi = results(runi, step)
        spb, j0, j1, S = K.fmcw_geometry(refr, step)
        fs = refr.scenario.fs_hz
        f_b = abs(float(dr.indicators.bin_freq_hz))
        rho_img = K.hann_ratio(j1 - j0, 2.0 * f_b / fs)
        img = 2.0 * (dr.wavelength_m / (4.0 * math.pi)) * math.asin(min(1.0, rho_img))          # worst-case phase perturbation of the conjugate line in the selected bin
        budget_r = 2.0 * K.fmcw_budget(runi, refi, step, di)[0]
        # the I/Q twin WITH taper correction vs the real record WITHOUT: the taper defect (-1.04e-3 x_r) is the reported indicator of the real record's I/Q-equivalent
        p_i = dict(next(s for s in refi.scenario.dsp if s.name == step).params, taper_correction=False)
        taper_rel = float(ec.apply_dsp(runi.record, ec.DSPStep("nt", "fmcw_displacement", p_i)).results["displacement"].indicators.taper_carrier_shift_rel)
        assert math.isnan(dr.indicators.taper_carrier_shift_rel) and not dr.indicators.taper_applied              # NOT_EVALUATED for a real record, never a number
        err_amp = fr.amplitude_m - 3.0e-3
        allow = abs(taper_rel) * 3.0e-3 + img + budget_r
        assert abs(err_amp - (fi.amplitude_m - 3.0e-3)) <= allow, (step, err_amp, fi.amplitude_m - 3.0e-3, allow, img)
        assert abs(fr.f_hz - 0.2) <= 1.0e-3 * (1.0 / dr.t_obs_s) and dr.route.startswith("FMCW")
        assert abs(wrap(fr.phase_rad - 0.8)) <= 2.0e-3 + (TWO_PI * 0.2 * 4.0e-4 if with_if else 0.0) + img / 3.0e-3
    sc = runr.scenario
    assert sc.architecture == "real" and all(s.params["beat_sign"] == (-1 if s.params["slope_hz_per_s"] > 0 else 1) for s in sc.dsp)


def test_a_wrong_declared_beat_sign_is_refused_by_name_for_a_real_record():
    ref, run = K.reference_run("sawtooth", "real", "single", "lab", False, 12)
    p = dict(ref.scenario.dsp[0].params, beat_sign=1)
    with pytest.raises(M.MotionRefusal) as ex:
        ec.apply_dsp(run.record, ec.DSPStep("w", "fmcw_displacement", p))
    assert ex.value.parameter == "beat_sign"
    p = dict(ref.scenario.dsp[0].params)
    p.pop("beat_sign")
    with pytest.raises(M.MotionRefusal) as ex:
        ec.apply_dsp(run.record, ec.DSPStep("w", "fmcw_displacement", p))
    assert ex.value.parameter == "beat_sign"


# ======================================================================================================= SCALED
def window_variance_s2(n=60, fs=8000.0):
    import scipy.signal.windows as sw
    w = sw.get_window("hann", n, fftbins=True)
    k = np.arange(n)
    return float(np.sum(w * (k - n / 2.0) ** 2) / np.sum(w)) / fs ** 2


def scaled_budget(run, ref, step, d, leak=0.0):
    osc = ref.oscillation
    spb, j0, j1, S = K.fmcw_geometry(ref, step)
    f_eff = 1000.0 / d.wavelength_m
    kappa = abs(S) / (1000.0 * f_eff) * osc["x_r_m"] ** 2
    lead = 0.5 * osc["x_r_m"] * (TWO_PI * osc["f_m_hz"]) ** 2 * window_variance_s2(j1 - j0, ref.scenario.fs_hz)
    quant = B3.quant_phase_bound_m(run.record.delta_v["i"], float(np.min(np.abs(d.magnitude_v))), d.wavelength_m)
    return kappa + lead + quant + leak + 1.0e-9, lead


@pytest.mark.parametrize("waveform", ("sawtooth", "triangle"))
def test_scaled_iq_single_noif_and_through_the_chain(waveform):
    """Scaled scene (c = 1000 m/s, 2 Hz, 3 cm at 0.9 m): the no-chain error is the derived window / range-video / quantization budget (E9 S2 terms); through the chain the amplitude moves by the
    derived group-delay scale term (FOH node sequence, 3 kHz chain, f_b = 720 Hz of 8 kHz)."""
    ref0, run0 = K.reference_run(waveform, "iq", "single", "scaled", False, 12)
    ref1, run1 = K.reference_run(waveform, "iq", "single", "scaled", True, 12)
    for step in LAB_STEPS[waveform]:
        d0, f0 = results(run0, step)
        d1, f1 = results(run1, step)
        b0, lead = scaled_budget(run0, ref0, step, d0)
        b1, _ = scaled_budget(run1, ref1, step, d1)
        assert abs(f0.amplitude_m - 0.03) <= b0 and float(np.max(np.abs(np.asarray(d0.displacement_m) - truth_of(d0, ref0, 1000.0)))) <= b0 + 0.5 * lead + 1.0e-3 * 0.03
        assert abs(f0.f_hz - 2.0) <= 1.0e-3 * 2.0 and f0.periods == pytest.approx(5.0, abs=0.03)
        spb, j0, j1, S = K.fmcw_geometry(ref1, step)
        tau_d = K.group_delay_discrete(ref1.scenario.if_spec.chain, abs(float(d1.indicators.bin_freq_hz)), ref1.scenario.fs_hz)
        pred = -0.03 * S * tau_d / (1000.0 / d1.wavelength_m)
        assert abs((f1.amplitude_m - f0.amplitude_m) - pred) <= 0.05 * abs(pred) + b0 + b1, (step, f1.amplitude_m - f0.amplitude_m, pred)      # 5 %: EMPIRICAL (observed < 1 %)
    assert run1.if_.bound_status == "DERIVED_CONDITIONAL" and run1.certified is False


@pytest.mark.parametrize("with_if", (False, True))
@pytest.mark.parametrize("waveform", ("sawtooth", "triangle"))
def test_scaled_heterogeneous_scene_leakage_model_and_derived_chain_term(waveform, with_if):
    """static (0.4 m, 3 cells below) + constant velocity (1.6 m, +0.2 m/s) + oscillating (0.9 m, 2 Hz, 3 cm), with and without the chain (tolerance 20 V: the bound is stated vacuous). The
    residual of (error - first-order leakage - taper terms - chain scale term) is inside the derived second-order + budget terms."""
    ref, run = K.reference_run(waveform, "iq", "multi", "scaled", with_if, 12)
    for step in LAB_STEPS[waveform]:
        d, fit = results(run, step)
        pred, rho, second = K.leakage_prediction(run, ref, step, d, others=(1, 2))
        tap, shift, sg2 = K.taper_series(run, ref, step, d)
        spb, j0, j1, S = K.fmcw_geometry(ref, step)
        chain_term = 0.0
        if with_if:
            tau_d = K.group_delay_discrete(ref.scenario.if_spec.chain, abs(float(d.indicators.bin_freq_hz)), ref.scenario.fs_hz)
            chain_term = -0.03 * S * tau_d / (1000.0 / d.wavelength_m)
        err = np.asarray(d.displacement_m) - truth_of(d, ref, 1000.0)
        budget, lead = scaled_budget(run, ref, step, d)
        resid = float(np.max(np.abs(err - (pred - np.mean(pred)) - tap)))
        scale_term_series = abs(chain_term) * 1.0                                                  # the chain scale term multiplies x(t): at most |chain_term| in the series (|x|/x_r <= 1)
        assert resid <= second + budget + scale_term_series * 1.05 + 1.0e-4 * 0.03, (step, resid, second, budget, chain_term)
        assert 0.001 < rho < 0.2 and abs(fit.f_hz - 2.0) <= 0.01 * 2.0
        if with_if:
            assert abs(fit.amplitude_m - 0.03) <= float(np.max(np.abs(pred))) + float(np.max(np.abs(tap))) + abs(chain_term) * 1.05 + budget + second
    if with_if:
        assert run.status("if").status == "EVALUATED" and run.if_.bound_status == "DERIVED_CONDITIONAL"
        # the 'not informative' warning is exactly the comparison of the declared bound with the peak output (independent recomputation), never a fixed text
        vacuous = [float(np.nanmax(np.asarray(o.output_error_bound_v)[~np.asarray(o.masked)])) >= float(np.nanmax(np.abs(np.asarray(o.output_v)[~np.asarray(o.masked)])))
                   for o in run.if_.outputs.values()]
        assert any("NOT smaller than the peak output" in w for w in run.warnings) == any(vacuous)


def test_scaled_real_heterogeneous_scene_through_the_chain_runs_and_recovers_the_frequency():
    ref, run = K.reference_run("sawtooth", "real", "multi", "scaled", True, 12)
    d, fit = results(run, "disp")
    assert not run.record.is_iq and abs(fit.f_hz - 2.0) <= 0.01 * 2.0 and abs(fit.amplitude_m - 0.03) <= 0.03 * 0.5      # EMPIRICAL 50 %: a real record + a 3-line scene: see the I/Q tests for the derived budgets
    assert ec.evaluate(run).steps["disp"].conditions["chain_coupling"] == "DC-COUPLED"


# ======================================================================================================= estimator rule and evaluation after the estimate
def test_estimates_through_the_chain_do_not_depend_on_the_truth_and_the_truth_object_is_never_an_input():
    ref = K.reference("sawtooth", "iq", "single", "scaled", True, 12)
    a = ec.run(ref.scenario, with_truth=True)
    b = ec.run(ref.scenario, with_truth=False)
    assert a.truth is not None and b.truth is None
    da, fa = results(a, "disp")
    db, fb = results(b, "disp")
    assert np.array_equal(np.asarray(da.displacement_m), np.asarray(db.displacement_m)) and fa.amplitude_m == fb.amplitude_m and fa.f_hz == fb.f_hz
    assert np.array_equal(np.asarray(a.record.samples), np.asarray(b.record.samples))
    with pytest.raises(ec.ExtChainRefusal) as ex:
        ec.apply_dsp(a.truth.dense, ec.DSPStep("x", "fmcw_displacement", dict(ref.scenario.dsp[0].params)))
    assert ex.value.parameter == "source"
    with pytest.raises(ec.ExtChainRefusal) as ex:
        ec.apply_dsp(a.record, ec.DSPStep("x", "fmcw_displacement", dict(ref.scenario.dsp[0].params, t_ref_s=a.truth)))
    assert ex.value.parameter == "source"
    # the evaluation belongs to the run that carries the scene; the finished estimates are frozen
    with pytest.raises(dataclasses.FrozenInstanceError):
        fa.amplitude_m = 0.0
    assert not np.asarray(da.displacement_m).flags.writeable


def test_the_evaluation_statement_never_claims_an_accuracy():
    ref, run = K.reference_run("sawtooth", "iq", "single", "lab", True, 12)
    e = ec.evaluate(run).steps["disp"]
    assert "certified" not in e.statement.lower().replace("never certified", "") and "guarantee" not in e.statement.lower()
    assert e.label == "SYNTHETIC" and e.errors["amplitude_m"] != 0.0 and e.uncertainty["resolution_hz"] > abs(e.errors["frequency_hz"])

