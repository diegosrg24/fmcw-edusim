"""PB4 -- END-TO-END CW chain for the 0.2 Hz oscillation (the researcher's laboratory case): reference scenarios `ref_cw_*` (2.4 GHz carrier, 1.5 m, 3 mm I/Q or 10 mm real, 5 periods = 25 s at
40 Hz = 1000 samples; the 2.4 GHz carrier is never sampled: the I/Q baseband of the difference channel). generation -> TX -> propagation -> echoes -> E5 mixer -> [E6 chain] -> E7 ADC (12 bit)
-> digitalized record -> dsp_motion (cw_displacement / cw_sidebands) -> evaluate (truth after the estimates). SYNTHETIC; every value but 0.2 Hz an EXAMPLE.

Oracle (independent of ext_chain / ext_reference): the SAME estimator (dsp_motion.sideband_fit, the accepted-and-verified E8c function) on the ANALYTIC record: the E5 noise-free analog channel
(the per-target phasors written by the mixer) through scipy.signal.lsim of scipy's own analog design of the chain, from rest, WITHOUT the ADC; and, for the single target, the closed-form
Jacobi-Anger x chain response. The pipeline-minus-oracle difference is then the effect of the ADC (quantization) only, bounded by the DERIVED line-noise propagation 5 sigma_line / (a |J1'(beta)|) (lambda / 4 pi);
the pipeline-minus-truth error is the oracle's own estimator bias (chain line-ratio distortion, cv-line leakage) plus that term.
"""
import math

import numpy as np
import pytest
import scipy.special as spsp

import test_ext_b4_common as K
import test_ext_e9_common as K9
from fmcwsim import dsp_motion as M
from fmcwsim import dsp_record as R
from fmcwsim import ext_chain as ec

LAM = K9.LAM
TWO_PI = 2.0 * math.pi


def analog_channel(run, ref):
    """ORACLE: the analog channel the ADC should have seen, WITHOUT any ADC: the E5 noise-free channel, through the chain (scipy lsim from rest) when the scenario has one."""
    t = np.asarray(run.t_dense_s)
    m = run.mixer
    x = np.asarray(m.z_signal_v) if ref.architecture == "iq" else np.asarray(m.if_signal_v)
    if ref.with_if:
        chain = ref.scenario.if_spec.chain
        n_pre = 0
        if ref.scene == "single":                       # the single-target input is periodic (5 s = 200 samples): the E6 start is the STEADY state: 3 periods of pre-roll make the zero-state response steady
            n_pre = 600
            x = np.concatenate([np.tile(x[:200], 3), x])
            t = float(t[0]) + (np.arange(x.size) - n_pre) / ref.scenario.fs_hz
        if ref.architecture == "iq":
            y = K.lsim_complex(chain, t, x)
        else:
            import scipy.signal as sps
            import test_ext_e6_common as E6
            b, a = E6.scipy_chain_tf(chain)
            y = sps.lsim((b, a), x, t - float(t[0]), interp=True)[1]
        return y[n_pre:]
    return x


def sideband_oracle(run, ref):
    """dsp_motion.sideband_fit on the analytic record (same parameters, same window as the scenario's step)."""
    p = dict(next(s for s in ref.scenario.dsp if s.name == "side").params)
    win = p.pop("record_window_s", None)
    x = analog_channel(run, ref)
    t = np.asarray(run.t_s)
    rec = R.from_arrays(x, ref.scenario.fs_hz, float(t[0]))
    if win is not None:
        rec = ec._window_record(rec, win)
    return M.sideband_fit(rec, **p), rec


def beta_error_m(delta_v, a_amp, beta):
    """DERIVED worst-case x_r error of the ADC: every line amplitude L_n = (1/N) sum z e^{-j n w t} moves by at most max|e| = Delta / sqrt 2 (I/Q pair error bound; no overload) and the sideband
    estimate uses the ratio of two lines, so |d beta| <= 2 (Delta / sqrt 2) / (a |J1'(beta)|) (first order in the perturbation) and d x_r = (lambda / 4 pi) d beta. A deterministic bound,
    NOT the 5 sigma MODEL value (the undithered quantizer error of a slow signal is correlated: observed 4 x the 5 sigma line-noise value)."""
    return (LAM / (4.0 * math.pi)) * 2.0 * (delta_v / math.sqrt(2.0)) / (a_amp * abs(spsp.jvp(1, beta)))

# ======================================================================================================= I/Q single target
@pytest.mark.parametrize("with_if", (False, True))
def test_iq_single_target_displacement_equals_the_closed_form_chain_oracle_within_the_derived_quantization_bound(with_if):
    ref, run = K.reference_run("cw", "iq", "single", "lab", with_if, 12)
    d = run.dsp["disp"].results["displacement"]
    t = np.asarray(run.t_s)
    chain = ref.scenario.if_spec.chain if with_if else None
    a = K9.a_of(run)
    z = K9.ja_record(t, a, K9.BETA, K9.F_M, K9.PHI_M, chain)                    # Jacobi-Anger lines x chain response (scipy.signal.freqs), exact steady state ('periodic' start)
    x_or = K9.x_from_z(z)
    delta = run.record.delta_v["i"]
    b = float(np.max(np.asarray(run.if_.outputs["I"].output_error_bound_v))) if with_if else 0.0
    zmin = float(np.min(np.abs(z)))
    q = 2.0 * (LAM / (4.0 * math.pi)) * math.asin(min(1.0, (delta / math.sqrt(2.0) + math.sqrt(2.0) * b) / zmin))
    err_or = float(np.max(np.abs(np.asarray(d.displacement_m) - (x_or - np.mean(x_or)))))
    assert err_or <= q, (err_or, q)                                              # pipeline vs oracle: the quantization (and the declared chain bound) only
    ev = ec.evaluate(run).steps["disp"]
    assert ev.errors["amplitude_m"] == run.dsp["disp"].results["fit"].amplitude_m - 3.0e-3
    if with_if:
        # the raw error contains the chain lag (16 degrees at 0.2 Hz: 0.86 mm of 3 mm, unhidden); the truth through the chain's own response is within the EMPIRICAL 0.1 beta^2 x_r (E9)
        assert ev.errors["displacement_max_abs_m"] > 5.0e-4
        assert ev.errors["displacement_max_abs_m_vs_truth_through_chain_at_f_m"] <= 0.1 * K9.BETA ** 2 * 3.0e-3 + q
        assert ev.conditions["chain_coupling"] == "DC-COUPLED" and run.if_.bound_status == "DERIVED_CONDITIONAL"
    else:
        assert ev.errors["displacement_max_abs_m"] <= q + 0.1 * K9.BETA ** 2 * 3.0e-3
    fit = run.dsp["disp"].results["fit"]
    sigma = fit.uncertainty
    assert abs(fit.f_hz - 0.2) < 0.04 * 1e-4 and fit.periods == pytest.approx(5.0, abs=1e-3)       # EMPIRICAL 1e-4 of the resolution 1 / T_obs = 0.04 Hz
    assert abs(fit.amplitude_m - 3.0e-3 * (abs(K9.chain_h(chain, [0.2])[0]) if with_if else 1.0)) <= q + 0.1 * K9.BETA ** 2 * 3.0e-3


def test_iq_single_target_reference_equals_the_e9_laboratory_run_bit_for_bit():
    ref, run = K.reference_run("cw", "iq", "single", "lab", True, 12)
    e9 = ec.run(K9.lab(K9.ifs(K9.LP1), ec.ADCSpec(K9.ADC_DC)))
    assert np.array_equal(np.asarray(run.record.samples), np.asarray(e9.record.samples)) and np.array_equal(np.asarray(run.t_s), np.asarray(e9.t_s))


@pytest.mark.parametrize("scene", ("single", "multi"))
@pytest.mark.parametrize("with_if", (False, True))
def test_iq_sidebands_equal_the_estimator_on_the_analytic_record_and_the_truth_error_is_its_bias(scene, with_if):
    ref, run = K.reference_run("cw", "iq", scene, "lab", with_if, 12)
    sb = run.dsp["side"].results["sidebands"]
    sbo, rec = sideband_oracle(run, ref)
    beta = 4.0 * math.pi * 3.0e-3 / LAM
    a = float(np.mean(np.abs(analog_channel(run, ref)))) if scene == "single" else float(np.abs(np.mean(np.asarray(run.mixer.target_complex_difference_v)[0])))
    room = beta_error_m(run.record.delta_v["i"], a, beta)
    assert abs(sb.x_r_m - sbo.x_r_m) <= room, (sb.x_r_m, sbo.x_r_m, room)                  # the ADC (quantization) is the only difference
    assert abs(sb.f_hz - sbo.f_hz) <= 1.0e-3 * (1.0 / sb.t_obs_s) and sb.status == "IDENTIFIED"
    ev = ec.evaluate(run).steps["side"]
    assert ev.errors["x_r_m"] == sb.x_r_m - 3.0e-3 and ev.uncertainty["resolution_hz"] == pytest.approx(1.0 / sb.t_obs_s, rel=1e-12)
    if with_if:
        # the chain distorts the line ratio: x_r_hat / x_r - 1 ~ |H(2 f_m)| / |H(f_m)| - 1 (first order in beta; E9-D7), reported by evaluate beside the error, not corrected
        lr = ev.uncertainty["chain_line_ratio_2_to_1"]
        assert lr == pytest.approx(abs(K9.chain_h(ref.scenario.if_spec.chain, [0.4])[0]) / abs(K9.chain_h(ref.scenario.if_spec.chain, [0.2])[0]), rel=1e-9)
        if scene == "single":
            assert abs(ev.errors["x_r_rel"] - (lr - 1.0)) <= 0.004 + room / 3.0e-3
    if scene == "multi":
        # the heterogeneous scene: the static line is DC (immune), the weak constant-velocity line (f_D = -0.5 Hz) perturbs the sidebands: the truth error is the oracle's own bias + the ADC room
        assert abs(ev.errors["x_r_m"] - (sbo.x_r_m - 3.0e-3)) <= room and abs(ev.errors["x_r_rel"]) < 0.05
        assert run.mixer.target_complex_difference_v.shape[0] == 3 and ref.scenario.mixer.scene.oscillating_indices == (0,)
        f_d = float(np.nanmean(np.asarray(run.mixer.doppler_frequency_hz)[2])) if np.asarray(run.mixer.doppler_frequency_hz).ndim == 2 else None
        if f_d is not None:
            assert f_d == pytest.approx(-2.0 * 0.5 * LAM / 2.0 / LAM, rel=1e-3)               # f_D = -2 v / lambda = -0.5 Hz (exact first order)
    if with_if and scene == "multi":
        assert any("record_window_s" in w for w in run.dsp["side"].warnings)               # the start-up transient left outside the analysed window, stated


def test_iq_signed_displacement_sign_receding_is_positive():
    """R(t) = R_mean + x_r sin(.) with v > 0 receding: the recovered displacement follows the truth with positive correlation (the echo phase is -4 pi R / lambda: the estimator undoes it)."""
    ref, run = K.reference_run("cw", "iq", "single", "lab", False, 12)
    d = run.dsp["disp"].results["displacement"]
    truth = K.truth_osc(np.asarray(d.t_s), ref.oscillation, K.C0)
    assert float(np.corrcoef(np.asarray(d.displacement_m), truth)[0, 1]) > 0.9999


# ======================================================================================================= real channel
@pytest.mark.parametrize("scene", ("single", "multi"))
@pytest.mark.parametrize("with_if", (False, True))
def test_real_channel_sidebands_equal_the_estimator_on_the_analytic_record_and_the_signed_displacement_is_refused(scene, with_if):
    ref, run = K.reference_run("cw", "real", scene, "lab", with_if, 12)
    sb = run.dsp["side"].results["sidebands"]
    sbo, rec = sideband_oracle(run, ref)
    assert sb.kind == "real" and sb.phase_status == "NOT_EVALUATED" and sb.phase_rad is None and not run.record.is_iq
    beta = 4.0 * math.pi * 1.0e-2 / LAM
    a = float(np.max(np.abs(analog_channel(run, ref))))
    room = 3.0 * beta_error_m(next(iter(run.record.delta_v.values())), a, beta)                                                  # EMPIRICAL factor 3 for the nuisance phase of the real fit (see beta_error_m)
    assert abs(sb.x_r_m - sbo.x_r_m) <= room and abs(sb.f_hz - sbo.f_hz) <= 1.0e-3 * (1.0 / sb.t_obs_s), (sb.x_r_m, sbo.x_r_m, room)
    ev = ec.evaluate(run).steps["side"]
    assert abs(ev.errors["x_r_rel"]) < 0.25                                                  # EMPIRICAL: |.|-based from two harmonics; the estimator's own bias (derived by the oracle) dominates
    assert abs(ev.errors["x_r_m"] - (sbo.x_r_m - 1.0e-2)) <= room
    with pytest.raises(M.MotionRefusal) as ex:
        ec.apply_dsp(run.record, ec.DSPStep("d", "cw_displacement", dict(wavelength_m=LAM, dc="none")))
    assert ex.value.parameter == "record" and M.applicability("cw_real").displacement == "REFUSED"
    assert run.dsp.keys() == {"side"} and [p["status"] for p in ref.planned_steps if p["name"] == "disp"] == ["REFUSED"]


def test_real_channel_reports_the_absolute_amplitude_identically_for_a_target_in_antiphase():
    """The sign / phase is not observable from a real channel: a target oscillating in antiphase (phi_m + pi) gives the same |.|-amplitude (within the estimator room)."""
    import cmath
    import dataclasses
    from fmcwsim import motion_target as mt
    ref, run = K.reference_run("cw", "real", "single", "lab", False, 12)
    case = mt.laboratory_oscillation_case(range_mean_m=1.5, amplitude_m=1.0e-2, frequency_hz=0.2, carrier_hz=2.4e9, phase_rad=0.8 + math.pi, reflection=0.7 * cmath.exp(0.9j))
    sc2 = ec.laboratory_scenario(case, n_periods=5.0, fs_hz=40.0, iq=None, chain=ref.scenario.mixer.chain)
    sc2 = dataclasses.replace(sc2, adc=ref.scenario.adc, dsp=ref.scenario.dsp, if_spec=None)
    r2 = ec.run(sc2)
    sb, sb2 = run.dsp["side"].results["sidebands"], r2.dsp["side"].results["sidebands"]
    assert abs(sb2.x_r_m / sb.x_r_m - 1.0) <= 0.05                                         # EMPIRICAL (as E9-S7): the 12-bit quantization of the weak odd / even harmonics


# ======================================================================================================= estimator rule, noise, limits
def test_cw_estimates_do_not_depend_on_the_truth():
    ref = K.reference("cw", "iq", "single", "lab", True, 12)
    a = ec.run(ref.scenario, with_truth=True)
    b = ec.run(ref.scenario, with_truth=False)
    assert a.truth is not None and b.truth is None
    for nm in ("disp", "side"):
        ra, rb = a.dsp[nm].results, b.dsp[nm].results
        key = "displacement" if nm == "disp" else "sidebands"
        if nm == "disp":
            assert np.array_equal(np.asarray(ra[key].displacement_m), np.asarray(rb[key].displacement_m)) and ra["fit"].amplitude_m == rb["fit"].amplitude_m
        else:
            assert ra[key].x_r_m == rb[key].x_r_m and ra[key].f_hz == rb[key].f_hz
    with pytest.raises(ec.ExtChainRefusal) as ex:
        ec.apply_dsp(a.truth.nominal, ec.DSPStep("x", "cw_sidebands", dict(wavelength_m=LAM, f_bracket_hz=(0.15, 0.25))))
    assert ex.value.parameter == "source"



def test_the_static_limit_of_the_lab_scene_is_a_constant_phasor():
    """x_r -> 0 limit: the same lab scene with an UNMODULATED target (StaticTrajectory at the mean range) gives a constant I/Q phasor: the recorded samples differ from their mean by at most
    one quantization step (no oscillation is invented), while the oscillating record varies by many steps."""
    import cmath
    import dataclasses
    from fmcwsim import motion_target as mt
    ref, run = K.reference_run("cw", "iq", "single", "lab", False, 12)
    scene = dataclasses.replace(ref.scenario.mixer.scene, targets=(mt.MotionTargetSpec(mt.StaticTrajectory(1.5), 0.7 * cmath.exp(0.9j), 1.0),))
    sc = dataclasses.replace(ref.scenario, mixer=dataclasses.replace(ref.scenario.mixer, scene=scene), dsp=())
    r0 = ec.run(sc)
    z = np.asarray(r0.record.samples)
    delta = r0.record.delta_v["i"]
    assert float(np.max(np.abs(z - np.mean(z)))) <= delta                                    # a constant phasor quantized: |error| <= Delta / sqrt 2 per sample, mean-removed <= Delta
    x = np.asarray(run.record.samples)
    assert float(np.max(np.abs(x - np.mean(x)))) > 100.0 * delta                              # the oscillating record: the I/Q phasor swings by beta |a| = 0.0026 V >> Delta = 6.1e-6 V




