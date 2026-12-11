"""E9 -- support matrix (every entry is EXECUTED), real-channel limitations (S7), unsupported combinations (S8), certification rules and the generator / TX stage (E1 + Stage 2).

The module-level `ext_chain.SUPPORT_MATRIX` makes claims; this file triggers each of them and asserts the claimed status and `.parameter`, so no entry is unverified
(`test_every_matrix_entry_has_a_probe_and_the_probe_confirms_it`). SYNTHETIC; scaled scenes (c = 1000 m/s) wherever RF-rate sampling would be needed.
"""
import cmath
import dataclasses
import math

import numpy as np
import pytest

import test_ext_e5_common as C5
import test_ext_e6_common as E6
import test_ext_e9_common as K
from fmcwsim import adc
from fmcwsim import adc_nonideal as an
from fmcwsim import dsp_motion as M
from fmcwsim import ext_chain as ec
from fmcwsim import ext_if as ei
from fmcwsim import ext_mixer as em
from fmcwsim import if_cascade as cas
from fmcwsim import if_filter as flt
from fmcwsim import iq as iqm
from fmcwsim import motion_scene as ms
from fmcwsim import motion_target as mt
from fmcwsim import stage6 as S6
from fmcwsim import wave_spectrum as ws

EPS = K.EPS


def outcome(fn):
    """('SUPPORTED', None) when fn runs, else ('REFUSED', parameter) of the raised refusal (a ValueError carrying `.parameter`)."""
    try:
        fn()
    except ValueError as exc:
        p = getattr(exc, "parameter", None)
        assert p is not None, f"a refusal without a named parameter: {type(exc).__name__}: {exc}"
        return "REFUSED", p
    return "SUPPORTED", None


# ------------------------------------------------------------------------------------------------------------------------------ probes
def _p_lab():
    return ec.run(K.lab(K.ifs(K.CH_AC, tol=1e-2), ec.ADCSpec(K.ADC_AC), (ec.DSPStep("s", "cw_sidebands", dict(wavelength_m=K.LAM, f_bracket_hz=(0.15, 0.25))),)))


def _p_ac_displacement():
    sc = K.lab(None, None)
    ec.Scenario(sc.mixer, 40.0, 1000, 0.0, "ac", None, K.ifs(K.CH_AC, tol=1e-2), ec.ADCSpec(K.ADC_AC), (ec.DSPStep("d", "cw_displacement", dict(wavelength_m=K.LAM, dc="none")),))


def _p_cv_if():
    kinds = ("cw", "sawtooth", "triangle", "sfcw")
    span = {"sawtooth": (6400, E6.DT / 4), "triangle": (6400, E6.DT / 4), "cw": (4000, E6.DT / 2), "sfcw": (8000, 2.0e-6)}
    model = {"sawtooth": "vco", "triangle": "vco", "cw": None, "sfcw": "coherent"}
    tol = {"sawtooth": 0.5, "triangle": 0.2, "cw": 0.2, "sfcw": 1.0}
    chain = cas.IFChain(lpf=flt.design("butterworth", 4, 1500.0))
    for kind in kinds:
        for iq in (None, C5.IQ_BAD):
            n, dt = span[kind]
            cfg = E6.scaled_cfg(kind, E6.MS_CV, iq=iq, model=model[kind])
            r = ec.run(ec.Scenario(cfg, 1.0 / dt, n, E6.T0, "cv", None, ec.IFSpec(chain, output_tolerance_v=tol[kind], settling_policy="flag"), None))
            assert r.if_.bound_status == "DERIVED" and r.status("if").status == "EVALUATED"


def _p_osc_swept_noif():
    cfg = K.scaled_mix(K.SAW, [K.osc_spec()])
    ec.run(ec.Scenario(cfg, K.FS_IF, 980, 3 * 2.0 ** -24, "o", None, None, ec.ADCSpec(K.ADC_S)))


def _p_osc_swept_if():
    chain = cas.IFChain(lpf=flt.design("butterworth", 2, 3000.0))
    ec.run(ec.Scenario(K.scaled_mix(K.SAW, [K.osc_spec()]), K.FS_IF, 980, 3 * 2.0 ** -24, "o", None, ec.IFSpec(chain, output_tolerance_v=5.0), None))


def _p_if_total():
    cfg = E6.scaled_cfg("sawtooth", E6.MS_CV, iq=None, model="vco", output="total")
    ec.run(ec.Scenario(cfg, 1.0 / (E6.DT / 4), 6400, E6.T0, "t", None, ec.IFSpec(cas.IFChain(lpf=flt.design("butterworth", 2, 1500.0)), output_tolerance_v=0.5), None))


def _p_noise_env_swept():
    K.scaled_mix(K.SAW, [K.osc_spec()], noise=em.NoiseInsertion("envelope", 3, additive_density_v2_hz=1e-9, additive_band_hz=100.0))


def _p_noise_rf_ghz():
    ec.run(K.lab(None, None, noise=em.NoiseInsertion("rf", 3, stage4_budget=True), stage4_noise=C5.noise_cfg(10.0, fc=C5.F0)))


def _p_real_signed():
    ec.run(K.lab(K.ifs(K.LP1), ec.ADCSpec(K.ADC_DC), (ec.DSPStep("d", "cw_displacement", dict(wavelength_m=K.LAM, dc="none")),), iq=None))


def _rd(**kw):
    p = dict(t_rep_s=K.SAW.T_rep, t_keep_start_s=K.KEEP[0], t_keep_stop_s=K.KEEP[1], slope_hz_per_s=K.S_SAW, wavelength_m=0.2857, c_mps=K.CS)
    p.update(kw)
    sc = ec.Scenario(K.scaled_mix(K.SAW, [K.osc_spec()]), K.FS_IF, 98 * 20, 0.0, "rd", None, None, ec.ADCSpec(K.ADC_S), (ec.DSPStep("rd", "range_doppler", p),),
                     masked_policy="placeholder_zero")
    return ec.run(sc)


def _p_clutter():
    _rd(clutter="a model")


def _p_iq_corr():
    _rd(iq_imbalance_correction=True)


def _p_truth_estimator():
    r = ec.run(K.lab(K.ifs(K.LP1), ec.ADCSpec(K.ADC_DC)))
    ec.apply_dsp(r.truth.nominal, ec.DSPStep("d", "cw_displacement", dict(wavelength_m=K.LAM, dc="none")))


def _p_dsp_no_adc():
    ec.Scenario(K.lab(None, None).mixer, 40.0, 1000, 0.0, "x", None, None, None, (ec.DSPStep("d", "cw_displacement", dict(wavelength_m=K.LAM)),))


def _p_jitter_array():
    imp = an.Impairments(jitter=an.JitterSpec("gaussian", 1e-3, seed=1))
    ec.Scenario(K.lab(None, None).mixer, 40.0, 1000, 1.0, "x", None, None, ec.ADCSpec(K.ADC_AC, impairments_i=imp, oversample=1))


def _p_certified():
    ec.Scenario(K.lab(None, None).mixer, 40.0, 1000, 0.0, "x", None, None, None, require_certified_bounds=True)


def _p_legacy_iq_moving():
    cfg = E6.scaled_cfg("sawtooth", E6.MS_CV, iq=C5.IQ_BAD, model="vco")
    sc = ec.Scenario(cfg, 1.0 / (E6.DT / 4), 6400, E6.T0, "l", None, ec.IFSpec(cas.IFChain(lpf=flt.design("butterworth", 2, 1500.0)), output_tolerance_v=1.0), None)
    ec.legacy_stage6_config(sc)


def _p_legacy_osc():
    ec.legacy_stage5_config(K.lab().mixer)


def _p_sfcw_settling():
    import test_ext_e9_s4_s5_s6 as T
    slow = cas.IFChain(lpf=flt.design("butterworth", 2, 150.0))
    sc = dataclasses.replace(T.sfcw_scenario(slow), if_spec=ec.IFSpec(slow, output_tolerance_v=1e-2, settling_ratio=0.1, settling_policy="refuse"))
    ec.run(sc)


def _p_sfcw_real():
    import test_ext_e9_s4_s5_s6 as T
    ec.run(T.sfcw_scenario(None, iq=None))


PROBES = {
    "S-CW-OSC-IQ-IF-ADC-DSP": (_p_lab, "SUPPORTED", None), "S-CV-IF": (_p_cv_if, "SUPPORTED", None),
    "R-AC-DISPLACEMENT": (_p_ac_displacement, "REFUSED", "dc"), "S-OSC-SWEPT-NOIF": (_p_osc_swept_noif, "SUPPORTED", None), "R-OSC-SWEPT-IF": (_p_osc_swept_if, "REFUSED", "waveform"),
    "R-IF-TOTAL": (_p_if_total, "REFUSED", "output"), "R-NOISE-ENV-SWEPT": (_p_noise_env_swept, "REFUSED", "waveform"),
    "R-NOISE-RF-GHZ": (_p_noise_rf_ghz, "REFUSED", "fs_hz"), "R-REAL-SIGNED": (_p_real_signed, "REFUSED", "record"),
    "R-CLUTTER": (_p_clutter, "REFUSED", "clutter"), "R-IQ-CORRECTION-RD": (_p_iq_corr, "REFUSED", "iq_imbalance_correction"),
    "R-GROUND-TRUTH-ESTIMATOR": (_p_truth_estimator, "REFUSED", "source"), "R-DSP-NO-ADC": (_p_dsp_no_adc, "REFUSED", "adc"),
    "R-JITTER-ARRAY": (_p_jitter_array, "REFUSED", "adc.oversample"), "R-CERTIFIED-INTO-UNCERTIFIED": (_p_certified, "REFUSED", "require_certified_bounds"),
    "R-LEGACY-IQ-MOVING": (_p_legacy_iq_moving, "REFUSED", "stage6"), "R-LEGACY-OSC": (_p_legacy_osc, "REFUSED", "targets"),
    "R-SFCW-SETTLING": (_p_sfcw_settling, "REFUSED", "settling"), "R-SFCW-REAL": (_p_sfcw_real, "REFUSED", "record"),
}
# PB4 (Phase B integration): the matrix gained six entries (S-OSC-SWEPT-IF, R-OSC-SWEPT-IF-PERIODIC, R-IF-BOUND-TOLERANCE, R-OSC-SFCW-COHERENT-INPUT-ERROR, S-SFCW-DISPLACEMENT,
# R-SFCW-DISPLACEMENT-REAL); their probes live in tests/test_ext_b4_common.py. The probe of R-OSC-SWEPT-IF above is UNCHANGED: the entry is still REFUSED, parameter 'waveform', for a plain
# IFSpec (the default); the supported pathway is the separate entry S-OSC-SWEPT-IF (explicit opt-in OscSweptIFSpec).
import test_ext_b4_common as B4  # noqa: E402

PROBES.update(B4.PROBES)
NOT_EVALUATED = ("N-OSC-BOUND", "N-NOISE-BOUND", "N-RECORD-CERTIFIED", "N-CHAIN-REFERENCE", "N-NOISE-EXCLUDED")


@pytest.mark.parametrize("entry", [e for e in ec.SUPPORT_MATRIX if e.status != "NOT_EVALUATED"], ids=lambda e: e.id)
def test_every_matrix_entry_has_a_probe_and_the_probe_confirms_it(entry):
    fn, want_status, want_param = PROBES[entry.id]
    status, param = outcome(fn)
    assert (status, param) == (want_status, want_param) == (entry.status, entry.parameter), entry.id


def test_matrix_is_complete_immutable_and_every_not_evaluated_entry_is_demonstrated():
    ids = [e.id for e in ec.SUPPORT_MATRIX]
    assert len(ids) == len(set(ids)) and set(ids) == set(PROBES) | set(NOT_EVALUATED)
    assert all(e.status in ec.MATRIX_STATUSES for e in ec.SUPPORT_MATRIX)
    assert ec.support_matrix() is ec.SUPPORT_MATRIX and isinstance(ec.SUPPORT_MATRIX, tuple)
    with pytest.raises(dataclasses.FrozenInstanceError):
        ec.SUPPORT_MATRIX[0].status = "REFUSED"
    # N-OSC-BOUND / N-NOISE-BOUND / N-RECORD-CERTIFIED: the fields say so
    r = ec.run(K.lab(K.ifs(K.LP1), ec.ADCSpec(K.ADC_DC), noise=K.noise_ins(2), name="n"))
    assert r.if_.bound_status == "DERIVED_CONDITIONAL" and "EXCLUDES" in r.if_.bound_terms["output_error_bound_v"]
    assert r.if_.noise_status.startswith("NOT_CERTIFIED") and all(v is not None for v in r.if_.noise_output.values())          # a filtered realization exists, with NO bound
    assert not hasattr(r.if_, "noise_error_bound_v")
    assert r.record.input_certified is False and r.certified is False
    assert any("Nyquist" in x for x in r.record.input_status.reasons_not_certified)
    assert "NaN" in r.mixer.bound_status and r.echoes.error_bound_status.startswith("NOT_EVALUATED")                     # E3b / E5: no numerical bound for an oscillating row
    # N-CHAIN-REFERENCE: the small-signal through-chain reference needs H(0) != 0 (AC coupling -> NOT_EVALUATED with the reason, no number)
    rac = ec.run(K.lab(K.ifs(K.CH_AC, tol=1e-2), ec.ADCSpec(K.ADC_AC), (ec.DSPStep("d", "cw_displacement", dict(wavelength_m=K.LAM, dc="fit", strict_dc=False, fit_bracket_hz=(0.15, 0.25))),), name="n"))
    evd = ec.evaluate(rac).steps["d"]
    assert "displacement_max_abs_m_vs_truth_through_chain_at_f_m" not in evd.errors and evd.conditions["through_chain_reference"].startswith("NOT_EVALUATED")
    # N-NOISE-EXCLUDED: the realization is not in the record; the stage says NOT_EVALUATED (not EVALUATED, not NOT_REQUESTED)
    rex = ec.run(K.lab(K.ifs(K.LP1, noise="exclude"), ec.ADCSpec(K.ADC_DC), noise=K.noise_ins(2), name="x"))
    assert rex.status("noise").status == "NOT_EVALUATED" and "EXCLUDED" in rex.status("noise").detail and rex.noise == ()


def test_matrix_entries_are_documented_with_reason_and_owner():
    for e in ec.SUPPORT_MATRIX:
        assert e.reason and e.owner and e.combination and e.status in ("SUPPORTED", "REFUSED", "NOT_EVALUATED")
        assert (e.parameter is None) == (e.status != "REFUSED")


# ======================================================================================================= S7 real channel
def lab_real(phase=K.PHI_M, amp=0.01, **kw):
    case = mt.laboratory_oscillation_case(range_mean_m=1.5, phase_rad=phase, reflection=0.7 * cmath.exp(0.9j), amplitude_m=amp)
    sc = ec.laboratory_scenario(case, n_periods=5, fs_hz=40.0, iq=None, chain=C5.EX_CHAIN, **kw)
    return case, sc


def test_s7_real_channel_refuses_the_signed_displacement_and_reports_the_absolute_amplitude():
    case, sc = lab_real(if_spec=K.ifs(K.LP1), adc=ec.ADCSpec(K.ADC_DC),
                        dsp=(ec.DSPStep("side", "cw_sidebands", dict(wavelength_m=K.LAM, f_bracket_hz=(0.15, 0.25), t_ref_s=0.0)),))
    r = ec.run(sc)
    assert not r.record.is_iq and r.scenario.architecture == "real"
    sb = r.dsp["side"].results["sidebands"]
    beta = case.phase_excursion_rad
    # (i) the |.|-quantities ARE recovered: f and x_r = beta lambda / (4 pi) from two same-parity harmonics, no sign, no phase
    assert sb.kind == "real" and sb.status in ("IDENTIFIED", "FLAGGED") and sb.phase_status == "NOT_EVALUATED" and sb.phase_rad is None
    assert abs(sb.f_hz - K.F_M) <= 1e-3
    # oracle: the SAME estimator on the analytic real record Re{a sum_n (-1)^n J_n(beta) e^{j n phi} H(n f_m) e^{j n w t}} (the LPF distortion is the chain's)
    from fmcwsim import dsp_record as R
    t = np.asarray(r.t_s)
    x_model = np.real(K.ja_record(t, _a_real(r, beta), beta, K.F_M, K.PHI_M, K.LP1))
    sb_m = M.sideband_fit(R.from_arrays(x_model, 40.0, 0.0), wavelength_m=K.LAM, f_bracket_hz=(0.15, 0.25), t_ref_s=0.0)
    assert abs(sb.x_r_m / sb_m.x_r_m - 1.0) <= 0.05                       # EMPIRICAL: line noise of the quantized real record (12 bit) on the weak odd / even harmonics
    assert abs(sb.x_r_m / 0.01 - 1.0) <= 0.15                              # vs the truth: |.|-based, LPF-distorted high harmonics (labelled, not a bound)
    # (ii) the signed displacement is REFUSED, by name
    step = ec.DSPStep("d", "cw_displacement", dict(wavelength_m=K.LAM, dc="none"))
    with pytest.raises(M.MotionRefusal) as ex:
        ec.apply_dsp(r.record, step)
    assert ex.value.parameter == "record"
    assert M.applicability("cw_real").displacement == "REFUSED"
    # (iii) the sign is not observable: a target oscillating in antiphase (phi_m + pi) gives the SAME |.|-amplitude
    case2, sc2 = lab_real(phase=K.PHI_M + math.pi, if_spec=K.ifs(K.LP1), adc=ec.ADCSpec(K.ADC_DC), dsp=sc.dsp)
    sb2 = ec.run(sc2).dsp["side"].results["sidebands"]
    assert abs(sb2.x_r_m / sb.x_r_m - 1.0) <= 0.05


def _a_real(r, beta):
    """Complex amplitude a of z = a exp(-j beta sin(.)) of the real run's analog I channel: the real mixer output equals Re z (E5), so fit a = A e^{j psi} by least squares
    on the noise-free analog channel (simulation side, ORACLE only)."""
    t = np.asarray(r.t_dense_s)
    x = np.asarray(r.mixer.if_signal_v)
    basis = np.exp(-1j * beta * np.sin(K.TWO_PI * K.F_M * t + K.PHI_M))
    g = np.column_stack([basis.real, -basis.imag])           # x = Re(a basis) = a_r Re(basis) - a_i Im(basis)
    (ar, ai), *_ = np.linalg.lstsq(g, x, rcond=None)
    return complex(ar, ai)


def test_s7_real_fmcw_record_needs_a_declared_beat_sign():
    specs = [K.osc_spec(0.9, 0.03, 2.0, 0.9)]
    p = dict(t_rep_s=K.SAW.T_rep, t_keep_start_s=K.KEEP[0], t_keep_stop_s=K.KEEP[1], slope_hz_per_s=K.S_SAW, c_mps=K.CS, n_fft=1024, dc="none", range_m=0.9, ramp_start_hz=1000.0)
    sc = ec.Scenario(K.scaled_mix(K.SAW, specs, iq=None), K.FS_IF, 98 * 60, 0.0, "rf", None, None, ec.ADCSpec(K.ADC_S),
                     (ec.DSPStep("d", "fmcw_displacement", p),), masked_policy="placeholder_zero")
    with pytest.raises(M.MotionRefusal) as ex:
        ec.run(sc)
    assert ex.value.parameter in ("beat_sign", "record")


# ======================================================================================================= S8 unsupported combinations
def test_s8_refusals_name_the_parameter_and_never_fall_back_silently():
    # an unknown DSP parameter, route, duplicate step names, bad specs
    with pytest.raises(ec.ExtChainRefusal) as ex:
        ec.DSPStep("x", "cw_displacement", dict(wavelength_m=1.0, bogus=1))
    assert ex.value.parameter == "dsp.x.params"
    with pytest.raises(ec.ExtChainRefusal) as ex:
        ec.DSPStep("x", "nope")
    assert ex.value.parameter == "dsp.route"
    s = ec.DSPStep("x", "cw_displacement", dict(wavelength_m=K.LAM))
    with pytest.raises(ec.ExtChainRefusal) as ex:
        ec.Scenario(K.lab().mixer, 40.0, 1000, 0.0, "d", None, None, ec.ADCSpec(K.ADC_DC), (s, s))
    assert ex.value.parameter == "dsp"
    for bad, par in ((dict(fs_hz=-1.0), "fs_hz"), (dict(n_samples=3), "n_samples"), (dict(masked_policy="x"), "masked_policy"), (dict(mixer=None), "mixer"),
                     (dict(generator=1), "generator"), (dict(antenna_factors=(1,)), "antenna_factors")):
        base = dict(mixer=K.lab().mixer, fs_hz=40.0, n_samples=1000)
        base.update(bad)
        with pytest.raises(ec.ExtChainRefusal) as ex:
            ec.Scenario(**base)
        assert ex.value.parameter == par
    with pytest.raises(ec.ExtChainRefusal) as ex:
        ec.ADCSpec(adc.ADCConfig(12, 1.0), oversample=0)
    assert ex.value.parameter == "adc.oversample"
    with pytest.raises(ec.ExtChainRefusal) as ex:
        ec.GeneratorSpec(1e9, "envelope", n_samples=100)
    assert ex.value.parameter == "generator.f_c_hz"
    with pytest.raises(ec.ExtChainRefusal) as ex:
        ec.run("not a scenario")
    assert ex.value.parameter == "scenario"
    # the real architecture has one ADC channel
    with pytest.raises(ec.ExtChainRefusal) as ex:
        ec.Scenario(K.lab(iq=None).mixer, 40.0, 1000, 0.0, "r", None, None, ec.ADCSpec(K.ADC_DC, config_q=K.ADC_DC))
    assert ex.value.parameter == "adc.config_q"
    with pytest.raises(ec.ExtChainRefusal) as ex:
        ec.Scenario(K.lab(iq=None).mixer, 40.0, 1000, 0.0, "r", None, ec.IFSpec(K.LP1, chain_q=K.LP1))
    assert ex.value.parameter == "if_spec.chain_q"


def test_s8_estimator_never_receives_the_scene_or_the_truth_even_nested():
    r = ec.run(K.lab(K.ifs(K.LP1), ec.ADCSpec(K.ADC_DC)))
    step = ec.DSPStep("d", "cw_displacement", dict(wavelength_m=K.LAM, dc="none"))
    for bad in (r, r.truth, r.truth.dense, r.echoes, r.mixer, r.scenario, [r.truth], {"k": (r.echoes,)}):
        with pytest.raises(ec.ExtChainRefusal) as ex:
            ec.apply_dsp(bad, step)
        assert ex.value.parameter == "source"
    # a truth object smuggled in the PARAMETERS is refused too
    smuggle = ec.DSPStep("d", "cw_displacement", dict(wavelength_m=K.LAM, dc="none", declared_max_speed_mps=1.0))
    ec.apply_dsp(r.record, smuggle)
    sneaky = dataclasses.replace(smuggle, params={"wavelength_m": K.LAM, "dc": "none", "declared_max_speed_mps": r.truth})
    with pytest.raises(ec.ExtChainRefusal) as ex:
        ec.apply_dsp(r.record, sneaky)
    assert ex.value.parameter == "source"
    # the module does not import the ground truth into any estimator path: the DSP wrappers only see (record, params)
    import inspect
    src = inspect.getsource(ec._ROUTE_FUNCTIONS["cw_displacement"])
    assert "truth" not in src and "ground_truth" not in src


# ======================================================================================================= certification
@pytest.mark.parametrize("variant", ["osc", "noise", "impairments", "no_if"])
def test_certified_bound_is_refused_for_every_uncertified_configuration(variant):
    cv = [mt.MotionTargetSpec(mt.ConstantVelocityTrajectory(1.0, 0.002), 1.0, 1.0)]
    scene = ms.laboratory_scene_config(K.LAB, extra_targets=())
    mix = K.lab().mixer
    if variant != "osc":
        scene = ms.MotionSceneConfig(mt.laboratory_oscillation_case().cw_waveform(), None, None, 1.0, tuple(cv), "exact", None, 0.0, C5.C0)
        mix = em.ExtendedMixerConfig(scene, C5.rx_ant(), C5.MIX_CG, chain=C5.EX_CHAIN, iq=C5.IQ_IDEAL,
                                     noise=K.noise_ins(1) if variant == "noise" else None)
    ifs = K.ifs(K.LP1) if variant != "no_if" else None
    imp = an.Impairments(gain_offset=an.GainOffsetSpec(0.01, 1e-4)) if variant == "impairments" else None
    with pytest.raises(ec.ExtChainRefusal) as ex:
        ec.Scenario(mix, 40.0, 1000, 0.0, "c", None, ifs, ec.ADCSpec(K.ADC_DC, impairments_i=imp), require_certified_bounds=True)
    assert ex.value.parameter == "require_certified_bounds"


def test_certified_bound_request_is_accepted_for_the_accepted_rows_and_the_run_is_still_not_certified():
    cfg = E6.scaled_cfg("cw", E6.MS_CV, iq=C5.IQ_BAD)                       # accepted rows: constant-velocity CW, I/Q, scaled scene (RF-rate record)
    chain = cas.IFChain(lpf=flt.design("butterworth", 4, 1500.0))
    sc = ec.Scenario(cfg, 1.0 / (E6.DT / 2), 4000, E6.T0, "c", None, ec.IFSpec(chain, output_tolerance_v=0.2), ec.ADCSpec(adc.ADCConfig(12, 64.0)), require_certified_bounds=True)
    assert sc.uncertified_reasons() == ()
    r = ec.run(sc)
    assert r.if_.bound_status == "DERIVED" and r.certified is False
    assert any("no Stage 7 Nyquist" in x for x in r.certification_reasons)


# ======================================================================================================= generator / TX stage (E1 + Stage 2)
def test_generator_window_of_the_lab_carrier_is_the_stage2_signal_and_its_spectrum_is_consistent():
    sc = dataclasses.replace(K.lab(None, None, tx_config=C5.TXC, antenna_config=C5.ANT), generator=ec.GeneratorSpec(20.0e9, "rf", n_samples=4096))
    r = ec.run(sc)
    g = r.generator
    chain = sc.mixer.scene.build_chain()
    x = np.asarray(g.tx_signal_v)
    t = np.asarray(g.t_s)
    # TX voltage: g A_in cos(2 pi f0 t + theta): an independent closed form (phi0 = 0, no phase model)
    a_out = math.sqrt(10.0 ** (C5.TXC.gain_db / 10.0)) * sc.mixer.scene.A_in
    th = C5.TXC.phase_rad
    assert g.a_out_v == pytest.approx(a_out, rel=1e-14) and g.theta_rad == th
    want = a_out * np.cos(K.TWO_PI * K.LAB.carrier_hz * t + th + sc.mixer.scene.phi0)
    assert np.max(np.abs(x - want)) <= 8 * EPS * a_out * (1.0 + K.TWO_PI * K.LAB.carrier_hz * t[-1])          # DERIVED: phase rounding 4 eps |phi|
    assert np.max(np.abs(np.asarray(g.generator_signal_v) - np.cos(K.TWO_PI * K.LAB.carrier_hz * t + sc.mixer.scene.phi0))) <= 8 * EPS * (1.0 + K.TWO_PI * K.LAB.carrier_hz * t[-1])
    # E1 Parseval (exact) and the power of a sampled cosine (derived Dirichlet bound)
    sp = g.spectrum
    assert sp.total_power_v2 == pytest.approx(float(np.mean(x ** 2)), rel=1e-12)
    n = x.size
    w0 = K.TWO_PI * K.LAB.carrier_hz / 20.0e9
    assert abs(sp.total_power_v2 / (a_out ** 2 / 2.0) - 1.0) <= 1.0 / (n * abs(math.sin(w0))) + 1e-12            # |mean cos^2 - 1/2| <= 1 / (2 n |sin w0|)
    # the line is at f0 within one bin of 1 / T_obs, with the amplitude of the TX voltage
    import scipy.fft as sfft
    X = 2.0 * sfft.rfft(x) / x.size                                                                           # independent one-sided DFT of the Stage 2 voltage (rectangular window)
    ca = np.asarray(sp.complex_amplitude_v)
    assert np.max(np.abs(ca[1:-1] - X[1:-1])) <= 1e-9 * np.max(np.abs(X))                                     # E1 complex amplitudes = the DFT of the SAME record: amplitude AND phase (theta, phi0)
    k = int(np.argmax(sp.amplitude_spectrum_v))
    assert abs(float(sp.freq_hz[k]) - K.LAB.carrier_hz) <= sp.bin_spacing_hz and sp.amplitude_spectrum_v[k] <= a_out * (1.0 + 1e-9)
    assert abs(g.eirp_w / r.eirp_w - 1.0) <= 1e-15 and g.budget.eirp == g.eirp_w
    # EIRP from the configuration (independent): P_t = G_PA A^2 / (2 R_load), EIRP = eta D P_t
    p_t = 10.0 ** (C5.TXC.gain_db / 10.0) * sc.mixer.scene.A_in ** 2 / (2.0 * C5.TXC.R_load)
    assert r.eirp_w == pytest.approx(0.8 * 10.0 ** (C5.ANT.directivity_dbi / 10.0) * p_t, rel=1e-12)
    assert r.status("generator").status == "EVALUATED"


def test_generator_window_of_the_scaled_chirp_envelope_and_the_band_power():
    w = K.SAW
    sc = ec.Scenario(K.scaled_mix(w, [K.osc_spec()]), K.FS_IF, 980, 3 * 2.0 ** -24, "g", ec.GeneratorSpec(80000.0, "envelope", n_reps=4, f_c_hz=3000.0))
    r = ec.run(sc)
    g = r.generator
    env = np.asarray(g.tx_envelope_v)
    assert np.iscomplexobj(env) and np.max(np.abs(np.abs(env) - g.a_out_v)) <= 4 * EPS * g.a_out_v                  # |s_hat| = A_out (constant envelope)
    sp = g.spectrum
    assert sp.total_power_v2 == pytest.approx(g.a_out_v ** 2, rel=1e-12)                                          # Parseval of a constant-envelope record
    inband = ws.power_in_band(sp, -2000.0 - 200.0, 2000.0 + 200.0).power_v2 / sp.total_power_v2
    assert inband >= 0.9                                                                                          # EMPIRICAL: 4 chirps of time-bandwidth 40: skirts outside B + 10 %
    assert g.line_status.startswith("EVALUATED") and g.line_spectrum is not None
    assert r.tx_frequency_hz.shape == r.t_dense_s.shape
    # the TX frequency of the scene on the analog grid is the generator's instantaneous frequency (accepted Stage 1), bitwise
    assert np.array_equal(np.asarray(r.tx_frequency_hz), np.asarray(w.inst_frequency(np.asarray(r.t_dense_s))))




def test_s8_rf_rate_noise_of_a_swept_lo_at_ghz_is_refused_on_the_if_rate_grid():
    cfg = C5.cfgx(C5.SAW, [C5.MS(C5.STATIC(1.5), 1.0, 1.0)], "vco", noise=em.NoiseInsertion("rf", 3, stage4_budget=True), stage4_noise=C5.noise_cfg(10.0, fc=C5.F0 * 0.9))
    sc = ec.Scenario(cfg, 1.0e5, 1024, 1.0e-3, "g", None, None, None)
    with pytest.raises(ValueError) as ex:
        ec.run(sc)
    assert getattr(ex.value, "parameter", None) == "fs_hz"
    # and the envelope-rate alternative is refused for the swept LO by name (E5), never silently replaced
    with pytest.raises(ValueError) as ex2:
        em.ExtendedMixerConfig(cfg.scene, cfg.antenna, cfg.mixer, chain=cfg.chain, noise=em.NoiseInsertion("envelope", 3, additive_density_v2_hz=1e-9, additive_band_hz=100.0))
    assert ex2.value.parameter == "waveform"


# ======================================================================================================= result-object pattern and API stability
def test_result_objects_follow_the_project_pattern():
    r = ec.run(K.lab(K.ifs(K.LP1), ec.ADCSpec(K.ADC_DC)))
    assert dataclasses.is_dataclass(r) and r.label == "SYNTHETIC" and r.scope and r.validity_note and r.role.startswith("SIMULATION side")
    with pytest.raises(dataclasses.FrozenInstanceError):
        r.oversample = 3
    for a in (r.t_s, r.t_dense_s, r.tx_frequency_hz, r.masked_indices, r.analog["I"], r.analog["Q"]):
        assert not a.flags.writeable
    for k in ("t_s", "t_dense_s", "analog_v", "codes", "level_v", "interp_error_estimate_v", "truth_displacement_m"):
        assert k in r.units
    assert set(("scenario", "generator", "echoes", "truth", "mixer", "noise", "if_", "adc", "record", "dsp", "support", "certified")) <= set(r.kinds)
    assert r.conventions["truth"] and r.conventions["estimator_input"] and r.conventions["certified"] == "never: see certification_reasons"
    assert r.truth.label == "SYNTHETIC" and r.truth.role.startswith("GROUND TRUTH")
    out = ec.apply_dsp(r.record, ec.DSPStep("d", "cw_displacement", dict(wavelength_m=K.LAM, dc="none")))
    assert out.label == "SYNTHETIC" and out.input_certified is False and not out.results["displacement"].displacement_m.flags.writeable
    with pytest.raises(TypeError):
        out.results["x"] = 1                                                                      # MappingProxyType
    ev = ec.evaluate(r).steps
    assert ev == {} and ec.evaluate(ec.run(K.lab(K.ifs(K.LP1), ec.ADCSpec(K.ADC_DC), (ec.DSPStep("d", "cw_displacement", dict(wavelength_m=K.LAM, dc="none")),)))).label == "SYNTHETIC"


def test_public_api_signatures_are_stable():
    import inspect
    sig = {n: str(inspect.signature(getattr(ec, n))) for n in ("run", "apply_dsp", "evaluate", "patterned_targets", "legacy_stage5_config", "legacy_stage6_config", "laboratory_scenario",
                                                           "support_matrix")}
    assert sig["run"] == "(scenario: 'Scenario', *, with_truth: 'bool' = True, exclude_uncertain: 'bool' = True) -> 'ExtendedRun'"
    assert sig["apply_dsp"] == "(source, step: 'DSPStep') -> 'DSPOutput'"
    assert sig["evaluate"] == "(run_: 'ExtendedRun', *, target: 'int' = 0, at_reflection: 'bool' = False) -> 'RunEvaluation'"
    assert sig["patterned_targets"] == "(items, tx_pattern, rx_pattern, pol_factor=1.0)"
    assert sig["legacy_stage5_config"] == "(mixer: '_em.ExtendedMixerConfig') -> '_s5.Stage5Config'"
    assert sig["legacy_stage6_config"] == "(scenario: 'Scenario') -> '_s6.Stage6Config'"
    assert sig["laboratory_scenario"].startswith("(case=None, *, n_periods: 'float' = 5.0, fs_hz: 'float' = 40.0, iq=None, if_spec=None, adc=None, dsp=(), noise=None, stage4_noise=None")
    fields = {c.__name__: [f.name for f in dataclasses.fields(c)] for c in (ec.Scenario, ec.GeneratorSpec, ec.IFSpec, ec.ADCSpec, ec.DSPStep)}
    assert fields["Scenario"] == ["mixer", "fs_hz", "n_samples", "t0_s", "name", "generator", "if_spec", "adc", "dsp", "antenna_factors", "masked_policy", "require_certified_bounds"]
    assert fields["GeneratorSpec"] == ["fs_hz", "representation", "n_samples", "n_reps", "t0_s", "window", "f_c_hz", "strict"]
    assert fields["IFSpec"] == ["chain", "chain_q", "output_tolerance_v", "initial_state", "period_s", "transition_policy", "input_error_bound_v", "noise", "warm_up_epsilon_v",
                                "settling_ratio", "settling_policy"]
    assert fields["ADCSpec"] == ["config", "config_q", "impairments_i", "impairments_q", "clock", "oversample", "analog_noise_sigma_v"]
    assert fields["DSPStep"] == ["name", "route", "params"]
    assert set(ec.ROUTES) == set(ec.ROUTE_PARAMETERS) and set(ec.__all__) >= {"run", "Scenario", "evaluate", "apply_dsp", "SUPPORT_MATRIX"}
