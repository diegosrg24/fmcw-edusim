"""PB4 fix pass -- ADDED tests (nothing existing is weakened) that pin behaviours which the first PB4 suite left unpinned (reviewer mutants R01, R07, R08, R13, R14 survived):

* the half-open contract of `record_window_s`: [t_lo, t_hi) (a sample AT t_hi is excluded, a sample at t_lo is kept);
* `fit_n_params` reaches the SFCW fit (passthrough, and an invalid value is refused by the estimator's own name);
* `evaluate()` reports the SFCW displacement rms of the error series (independent numpy rms), not the maximum;
* the status rules of the configuration checks of ext_reference: '<' checks are OK below HALF the limit and MARGINAL between half and the limit; the target-separation limit is 2.5 cells;
* the sampling-density qualification of R-OSC-SFCW-COHERENT-INPUT-ERROR (refused at several samples per dwell, not refused at one);
* the real SFCW reference scenarios are RUN-ONLY (no recovery step), and the matrix entry says NOT IMPLEMENTED / NOT VERIFIED rather than 'sign lost' (PB4-R1).

SYNTHETIC. Oracles are closed forms / numpy; every tolerance is DERIVED or labelled EMPIRICAL where it appears.
"""
import math

import numpy as np
import pytest

import test_ext_b3_common as B3
import test_ext_b4_common as K
import test_ext_e5_common as C5
from fmcwsim import dsp_sfcw_motion as SM
from fmcwsim import ext_chain as ec
from fmcwsim import ext_reference as xr
from fmcwsim import if_cascade as cas
from fmcwsim import if_filter as flt


# ======================================================================================================= record_window_s: [t_lo, t_hi)
def test_record_window_is_half_open_a_sample_at_t_hi_is_excluded_and_one_at_t_lo_is_kept():
    """The CW lab record has t_k = k / 40 s (t0 = 0, 1000 samples). Window (5, 20): the samples k = 200 .. 799 (600 samples; k = 800 is AT t_hi = 20.0 and is EXCLUDED). Moving t_hi by a
    quarter of a sample past 20.0 (20.0125 s) admits k = 800 (601 samples); moving t_lo past 5.0 (5.0125) drops k = 200 (599 samples). Exact integer counts: DERIVED from the grid."""
    ref, r = K.reference_run("cw", "iq", "single", "lab", False)
    fs = float(r.record.fs)
    assert fs == 40.0 and r.record.N == 1000 and float(r.record.t_s[0]) == 0.0
    sub = ec._window_record(r.record, (5.0, 20.0))
    assert sub.N == 600 and float(sub.t_s[0]) == pytest.approx(5.0, abs=1e-12) and float(sub.t_s[-1]) == pytest.approx(799 / fs, abs=1e-12)
    assert np.array_equal(np.asarray(sub.samples), np.asarray(r.record.samples)[200:800])
    assert ec._window_record(r.record, (5.0, 20.0125)).N == 601                      # the sample at 20.0 s is inside once t_hi is beyond it
    low = ec._window_record(r.record, (5.0125, 20.0))
    assert low.N == 599 and float(low.t_s[0]) == pytest.approx(201 / fs, abs=1e-12)


# ======================================================================================================= fit_n_params of the SFCW route
def test_the_sfcw_route_passes_fit_n_params_to_the_fit_and_an_invalid_value_is_refused_by_the_estimator():
    ref, r = K.reference_run("sfcw", "iq", "single", "scaled", False)
    p = dict(ref.scenario.dsp[0].params)
    assert r.dsp["disp"].results["oscillation"].fit.n_params == 4                                 # the default
    for n_par in (3, 4):
        out = ec.apply_dsp(r.record, ec.DSPStep("d", "sfcw_displacement", dict(p, fit_n_params=n_par)))
        assert out.results["oscillation"].fit.n_params == n_par
    three = ec.apply_dsp(r.record, ec.DSPStep("d", "sfcw_displacement", dict(p, fit_n_params=3))).results["oscillation"].fit
    four = r.dsp["disp"].results["oscillation"].fit
    assert three.n_params != four.n_params and (three.amplitude_m, three.f_hz) != (four.amplitude_m, four.f_hz)    # a different model: a different fit
    with pytest.raises(SM.SfcwMotionRefusal) as ex:                                              # the invalid value is the ESTIMATOR's refusal, lifted with its own name
        ec.apply_dsp(r.record, ec.DSPStep("d", "sfcw_displacement", dict(p, fit_n_params=5)))
    assert ex.value.parameter == "n_params"


# ======================================================================================================= evaluate(): the SFCW rms
def test_evaluate_reports_the_rms_of_the_sfcw_displacement_error_series_not_its_maximum():
    """displacement_rms_m = sqrt(mean(err^2)) with err = x_hat - (truth - mean(truth)). evaluate() (default at_reflection=False) compares with the motion at the RECEPTION instants t, so the
    oracle is the closed-form sinusoid R(t) = R_mean + x_r sin(2 pi f_m (t - t_ref) + phi_m) evaluated at the estimate's own instants (B3.sin_range, independent of ext_chain; the quasi-static
    delay R / c, large in the c = 1000 m/s scaled scene, is part of the error by the documented convention). Both statistics recomputed with numpy; tolerance 1e-9 m: the oracle and
    evaluate() evaluate the SAME closed form in double precision (DERIVED: agreement to rounding, ~1e-15 m; 1e-9 m leaves a wide margin). A sinusoidal-like error has rms < max (strictly)."""
    ref, run = K.reference_run("sfcw", "iq", "single", "scaled", False)
    res = run.dsp["disp"].results["sfcw_displacement"]
    o = ref.oscillation
    fn = B3.sin_range(o["R_mean_m"], o["x_r_m"], o["f_m_hz"], o["phi_m_rad"], o["t_ref_s"])
    r_t = fn(np.asarray(res.t_s))
    truth = r_t - np.mean(r_t)
    err = np.asarray(res.displacement_m) - truth
    ev = ec.evaluate(run).steps["disp"].errors
    rms, mx = float(np.sqrt(np.mean(err ** 2))), float(np.max(np.abs(err)))
    assert ev["displacement_rms_m"] == pytest.approx(rms, abs=1.0e-9)
    assert ev["displacement_max_abs_m"] == pytest.approx(mx, abs=1.0e-9)
    assert ev["displacement_rms_m"] < ev["displacement_max_abs_m"] and mx - rms > 1.0e-6        # distinguishable from the maximum at this scene (observed gap of tens of micrometres)


# ======================================================================================================= configuration check status rules
def _spec(sep=None, step_pi=None):
    """A minimal configuration spec for ext_reference._checks. unwrap_phase_step = 4 pi v_max t_slow / lambda: t_slow is chosen for the requested step (in units of pi)."""
    f_m, x_r, lam = 0.2, 3.0e-3, 0.14
    v_max = 2.0 * math.pi * f_m * x_r
    t_slow = 0.25 if step_pi is None else step_pi * math.pi * lam / (4.0 * math.pi * v_max)
    return dict(f_m=f_m, x_r=x_r, c=3.0e8, n=4000, fs=1.0 / t_slow, t_slow=t_slow, lambda_eff=lam, cell_m=None, beat_hz=None, separation_cells=sep, cw_beta=None, dwell_samples=None)


def by_name(checks):
    return {c.name: c for c in checks}


@pytest.mark.parametrize("step_pi, status", [(0.2, "OK"), (0.45, "OK"), (0.55, "MARGINAL"), (0.7, "MARGINAL"), (0.95, "MARGINAL"), (1.05, "VIOLATED")])
def test_a_less_than_check_is_OK_below_half_the_limit_marginal_below_the_limit_violated_beyond(step_pi, status):
    """'<' rule of _rel_check on the unwrap phase step (limit pi): OK if value < 0.5 limit, MARGINAL if 0.5 limit <= value < limit, VIOLATED otherwise (the documented half-limit margin)."""
    c = by_name(xr._checks(_spec(step_pi=step_pi)))["unwrap_phase_step"]
    assert c.value == pytest.approx(step_pi * math.pi, rel=1e-12) and c.limit == math.pi and c.status == status


@pytest.mark.parametrize("sep, status", [(1.0, "VIOLATED"), (1.5, "VIOLATED"), (2.0, "VIOLATED"), (2.4, "VIOLATED"), (2.5, "MARGINAL"), (3.0, "MARGINAL"), (3.9, "MARGINAL"), (4.0, "OK"), (6.0, "OK")])
def test_the_target_separation_limit_is_2p5_cells_and_4_cells_is_the_recommended_margin(sep, status):
    c = by_name(xr._checks(_spec(sep=sep)))["min_target_separation_cells"]
    assert c.limit == 2.5 and c.relation == ">=" and c.value == sep and c.status == status


def test_every_reference_less_than_check_obeys_the_half_limit_rule_and_the_separation_limit_is_2p5():
    """The rule restated independently over ALL reference scenarios (the checks are read from the built scenario)."""
    seen_sep = 0
    for name in xr.names():
        for c in xr.by_name(name).checks:
            if c.relation == "<" and c.name != "frequency_resolution" and c.name != "phase_excursion_beta" and math.isfinite(c.value):
                want = "VIOLATED" if c.value >= c.limit else ("OK" if c.value < 0.5 * c.limit else "MARGINAL")
                assert c.status == want, (name, c.name, c.value, c.limit, c.status)
            if c.name == "min_target_separation_cells":
                seen_sep += 1
                assert c.limit == 2.5 and (c.status == "OK") == (c.value >= 4.0) and (c.status == "VIOLATED") == (c.value < 2.5), (name, c.value, c.status)
    assert seen_sep >= 8                                                       # the heterogeneous references


# ======================================================================================================= R-OSC-SFCW-COHERENT-INPUT-ERROR: the sampling density
def _pb1_sfcw_scene(fs, n, t0, chain_hz):
    cfg = C5.cfgx(C5.SFCW, [C5.MS(C5.OSC(1.5, 0.003, 0.2, 0.4), 0.7, 1.0)], "coherent", mixer=C5.MIX_MULT)
    chain = cas.IFChain(lpf=flt.design("butterworth", 2, chain_hz))
    return ec.Scenario(cfg, fs, n, t0, "t", None, ec.OscSweptIFSpec(chain, output_tolerance_v=5.0, settling_policy="flag"), None)


def test_the_coherent_input_error_refusal_depends_on_the_sampling_density_one_sample_per_dwell_runs():
    """The same oscillating SFCW 'coherent' scene (2.1475 GHz, 0.2 ms dwell), no assumed input_error_bound_v: REFUSED when sampled at 40 kHz (8 samples per dwell, the matrix probe), NOT refused
    at ONE sample per dwell (5 kHz, the settled dwell values; the E5 difference channel), where it runs with a DERIVED_CONDITIONAL bound that is stated as non-informative against the peak
    output. The matrix text names this sampling condition (PB4-R2)."""
    w = C5.SFCW
    t_step = float(w.T_step)
    with pytest.raises(ValueError) as ex:
        ec.run(_pb1_sfcw_scene(40000.0, 8000, 0.01237, 4000.0))
    assert ex.value.parameter == "if_spec.input_error_bound_v"
    r = ec.run(_pb1_sfcw_scene(1.0 / t_step, 400, t_step / 2.0, 800.0))                 # 1 sample per dwell
    assert r.if_.bound_status == "DERIVED_CONDITIONAL" and r.certified is False
    assert any("NOT smaller than the peak output" in x for x in r.warnings)             # the bound is stated as non-informative here, not hidden
    e = next(x for x in ec.SUPPORT_MATRIX if x.id == "R-OSC-SFCW-COHERENT-INPUT-ERROR")
    assert "SEVERAL times per dwell" in e.combination and "SAMPLING DENSITY" in e.reason and "ONE sample per dwell" in e.reason and e.status == "REFUSED"
    s = next(x for x in ec.SUPPORT_MATRIX if x.id == "S-OSC-SWEPT-IF")
    assert "SEVERAL times per dwell" in s.reason


# ======================================================================================================= R-SFCW-DISPLACEMENT-REAL: run-only
def test_the_real_sfcw_reference_scenarios_are_run_only_and_the_matrix_says_not_implemented_not_that_the_sign_is_lost():
    """PB4-R1. The six real SFCW references have NO recovery step (their `planned` displacement step is REFUSED, 'record'), so test_ext_b4_all runs them with an empty estimator loop: the
    ONLY scenarios in that situation (every other reference, real CW included, has at least one SUPPORTED step). The matrix entry stays REFUSED ('record') but is worded NOT IMPLEMENTED / NOT
    VERIFIED (a signed route with a DECLARED positive range exists as reviewer evidence only)."""
    run_only = [n for n in xr.names() if not any(s["status"] == "SUPPORTED" for s in xr.by_name(n).planned_steps)]
    real_sfcw = [n for n in xr.names() if xr.by_name(n).waveform == "sfcw" and xr.by_name(n).architecture == "real"]
    assert sorted(run_only) == sorted(real_sfcw) and len(run_only) == 6
    for n in run_only:
        ref = xr.by_name(n)
        assert ref.scenario.dsp == () and [(s["route"], s["status"]) for s in ref.planned_steps] == [("sfcw_displacement", "REFUSED")]
        assert "NOT IMPLEMENTED" in ref.planned_steps[0]["reason"] and "RUN-ONLY" in ref.planned_steps[0]["reason"]
        assert "R-SFCW-DISPLACEMENT-REAL" in {s["id"] for s in ref.support}
    e = next(x for x in ec.SUPPORT_MATRIX if x.id == "R-SFCW-DISPLACEMENT-REAL")
    assert (e.status, e.parameter) == ("REFUSED", "record")
    assert "NOT IMPLEMENTED / NOT VERIFIED" in e.reason and "RUN-ONLY" in e.reason and "POSITIVE RANGE" in e.reason
    assert "not a proof that the sign is lost" in e.reason and e.reason.count("is lost") == 1      # the sign loss is mentioned only to deny that it is proven
