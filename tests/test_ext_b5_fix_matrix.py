"""PB5 fix pass -- PB5-01 .. PB5-04 (support-matrix scope and the two new run() indicators). SYNTHETIC; scaled swept scenes (c = 1000 m/s) wherever a quick, exactly known beat is needed.

PB5-01  the IF output of a swept record is the chain response to the first-order hold (FOH) of the E5 NODES: its exact node-sampled complex gain of a line is
        G = sum_k H(f + k f_grid) sinc^2(f / f_grid + k) (independent re-derivation: the FOH kernel is the triangle of width 2 / f_grid, whose transform is sinc^2; scipy.signal analog
        designs for H); sinc^2(f / f_grid) is the first-order value that the run warning quotes.
PB5-02  a swept beat above f_s / 2 is aliased with no other flag: run() warns (matrix entry N-ADC-ALIAS); the record line is where the closed form of the alias puts it.
PB5-03  the 'bound NOT smaller than the peak output' indicator is on every chain path (static / constant-velocity rows included), the lab-class static twin is REFUSED at the
        reference tolerance and the matrix says so.
PB5-04  R-REAL-SIGNED is CW only: a real sawtooth record with a declared beat_sign recovers the SIGNED displacement.
"""
import dataclasses
import math

import numpy as np
import pytest

import test_ext_b4_common as K
import test_ext_e6_common as E6
import test_ext_e9_common as K9
from fmcwsim import ext_chain as ec
from fmcwsim import ext_reference as xr
from fmcwsim import if_cascade as cas
from fmcwsim import if_filter as flt
from fmcwsim import motion_target as mt

S_SAW = K9.S_SAW                                  # 4e5 Hz/s (B = 4 kHz, Tc = 10 ms)
CS = K9.CS                                        # 1000 m/s
T_REP = float(K9.SAW.T_rep)                       # 12.25 ms
CHAIN = cas.IFChain(lpf=flt.design("butterworth", 2, 3000.0))


def entry(i):
    return next(e for e in ec.SUPPORT_MATRIX if e.id == i)


def static_scene(r_m, fs, spb, oversample=1, chain=None, tol=1.0e6, n_rep=20):
    cfg = K9.scaled_mix(K9.SAW, [mt.MotionTargetSpec(mt.StaticTrajectory(r_m), 1.0, 1.0)])
    ifs = ec.IFSpec(chain, output_tolerance_v=tol, settling_policy="flag") if chain is not None else None
    return ec.Scenario(cfg, fs, spb * n_rep, 3 * 2.0 ** -24, "b5", None, ifs, ec.ADCSpec(K9.ADC_S, oversample=oversample), masked_policy="placeholder_zero")


def ls_line(t, z, f):
    """Complex amplitude of z ~ g exp(j 2 pi f t) (independent least squares, a known f)."""
    e = np.exp(2j * math.pi * f * t)
    return np.vdot(e, z) / np.vdot(e, e)


# ======================================================================================================= the matrix text (PB5-01, PB5-03, PB5-04, PB5-02)
def test_the_matrix_states_the_oracle_scope_the_tolerance_condition_the_cw_only_limit_and_the_alias_indicator():
    s = entry("S-OSC-SWEPT-IF")
    assert s.status == "SUPPORTED" and "SEVERAL times per dwell" in s.reason                                    # the PB4 wording is kept
    for key in ("ORACLE SCOPE", "first-order hold", "E5 NODE", "sinc^2", "oversample >= 4", "physical analog-filter output"):
        assert key in s.reason, key
    c = entry("S-CV-IF")
    assert c.status == "SUPPORTED" and c.parameter is None
    for key in ("CONDITIONAL ON IFSpec.output_tolerance_v", "R-IF-BOUND-TOLERANCE", "NOT smaller than the peak output", "1e3 to 2e5 V", "first-order hold of the E5 NODES"):
        assert key in c.reason, key
    r = entry("R-REAL-SIGNED")
    assert (r.status, r.parameter) == ("REFUSED", "record") and "CW" in r.combination and "NOT a property of FMCW" in r.reason and "beat_sign" in r.reason
    a = entry("N-ADC-ALIAS")
    assert (a.status, a.parameter) == ("NOT_EVALUATED", None) and "WARNED" in a.reason and "NOT_EVALUATED" in a.reason and "oversample" in a.reason
    # the pinned PB4 wording of R-SFCW-DISPLACEMENT-REAL is untouched
    assert entry("R-SFCW-DISPLACEMENT-REAL").reason.count("is lost") == 1


# ======================================================================================================= PB5-01: the node gain
@pytest.mark.parametrize("oversample", (1, 4))
def test_the_swept_if_output_gain_is_the_exact_foh_image_sum_and_the_warning_quotes_its_first_order_value(oversample):
    """Scaled sawtooth, static target at 1.8 m (f_b = -S 2 R / c = -1440 Hz), 8 kHz, 2nd-order 3 kHz Butterworth. The kept samples of one repetition (after the 1.5 ms settling of the
    chain, not at a transition) are fitted by a line; the ratio of the filtered to the unfiltered line must equal sum_k H(f + k f_grid) sinc^2(f / f_grid + k) (the FOH kernel
    transform; H from scipy's own analog design; k = -2000 ... 2000: the tail is O(k^-4)). TOLERANCE 1e-7 (relative): DERIVED, the code is exact to 5e-11 at oversample 4 and 1.2e-8 at
    oversample 1 with a +-60 truncation, the remaining difference is the O(1e-9) tail of the oracle."""
    r_m, fs = 1.8, 8000.0
    r = ec.run(static_scene(r_m, fs, 98, oversample, CHAIN))
    f_b = -S_SAW * 2.0 * r_m / CS
    f_grid = oversample * fs
    td, zin = np.asarray(r.t_dense_s), np.asarray(r.mixer.z_v)
    zout = np.asarray(r.analog["I"]) + 1j * np.asarray(r.analog["Q"])
    t0, tau = 5 * T_REP, 2.0 * r_m / CS
    m = (td > t0 + tau + 1.5e-3) & (td < t0 + 9.5e-3)
    assert m.sum() >= 30 * oversample
    gain = ls_line(td[m] - t0, zout[m], f_b) / ls_line(td[m] - t0, zin[m], f_b)
    k = np.arange(-2000, 2001)
    want = np.sum(K9.chain_h(CHAIN, f_b + k * f_grid) * np.sinc(f_b / f_grid + k) ** 2)
    assert abs(gain - want) <= 1.0e-7 * abs(want), (gain, want)
    # first-order value of the warning: sinc^2(f_b / f_grid); the exact gain differs from H(f_b) sinc^2 by the image terms only
    g1 = float(np.sinc(abs(f_b) / f_grid) ** 2)
    h = K9.chain_h(CHAIN, [f_b])[0]
    assert abs(abs(gain) / abs(h) - g1) <= (2.0e-2 if oversample == 1 else 2.0e-4)
    note = [w for w in r.warnings if "first-order hold" in w]
    assert len(note) == 1 and f"sinc^2(f_b / f_grid) = {g1:.4f}" in note[0] and "exact node-sampled gain" in note[0]


def test_no_node_gain_note_when_the_deviation_is_below_1e_3_and_none_for_cw():
    """R = 0.2 m, oversample 4: f_b = 160 Hz, 1 - sinc^2(160 / 32000) = (pi x)^2 / 3 = 8e-5 < 1e-3 -> no note. CW (Doppler only) has no ramp beat."""
    r = ec.run(static_scene(0.2, 8000.0, 98, 4, CHAIN))
    assert not any("first-order hold" in w for w in r.warnings)
    ref = xr.reference_scenario("cw", architecture="iq", scene="single", scale="lab", with_if=True)
    rc = ec.run(ref.scenario)
    assert not any("first-order hold" in w or "N-ADC-ALIAS" in w for w in rc.warnings)


# ======================================================================================================= PB5-02: aliasing
def alias_of(f, fs):
    """Closed form: the frequency a tone f folds to when sampled at fs, in (-fs/2, fs/2]."""
    return (f + 0.5 * fs) % fs - 0.5 * fs


def record_line_hz(run, fs, tau, rep=8, t_lo=1.0e-3, t_hi=3.0e-3):
    """Frequency of the strongest line of the I/Q record in the kept window of repetition `rep` (local times tau + t_lo ... Tc - ...), zero-padded DFT (independent numpy)."""
    t = np.asarray(run.t_s)
    z = np.asarray(run.record.samples)
    t0 = rep * T_REP
    m = (t > t0 + tau + t_lo) & (t < t0 + 10.0e-3 - 0.2e-3)
    n = 4096
    spec = np.abs(np.fft.fft(z[m] * np.hanning(m.sum()), n))
    f = np.fft.fftfreq(n, 1.0 / fs)
    return float(f[int(np.argmax(spec))]), int(m.sum())


def test_a_beat_above_half_the_sampling_rate_is_warned_and_the_record_line_is_where_the_closed_form_alias_puts_it():
    fs, r_m = 4000.0, 3.0                                       # 2.4 kHz beat, f_s / 2 = 2 kHz
    tau = 2.0 * r_m / CS
    f_true = -S_SAW * tau                                        # f_b = -S tau (project convention): -2400 Hz
    r = ec.run(static_scene(r_m, fs, 49))
    w = [x for x in r.warnings if "N-ADC-ALIAS" in x]
    assert len(w) == 1 and "2400 Hz > f_s / 2 = 2000 Hz" in w[0] and "AFTER the sampling" in w[0] and "with its sign flipped" in w[0]
    f_alias = alias_of(f_true, fs)
    assert f_alias == pytest.approx(1600.0) and f"|f| = {abs(f_alias):.6g} Hz" in w[0]
    f_rec, n_win = record_line_hz(r, fs, tau)
    assert n_win >= 10 and abs(f_rec - f_alias) <= 100.0, (f_rec, f_alias)            # +1600 Hz (the true line is at -2400 Hz): the sign is flipped; 100 Hz < one DFT cell of 10 samples (400 Hz)
    assert f_rec > 0.0 > f_true
    # a beat of 800 Hz (R = 1 m) is below f_s / 2: no indicator, and the line is at the true -800 Hz
    r1 = ec.run(static_scene(1.0, fs, 49))
    assert not any("N-ADC-ALIAS" in x for x in r1.warnings)
    f1, _ = record_line_hz(r1, fs, 2.0 / CS)
    assert abs(f1 - (-800.0)) <= 100.0


def test_the_dense_grid_changes_the_message_and_an_unfiltered_or_weakly_filtered_beat_still_folds():
    fs, r_m = 4000.0, 3.0
    tau = 2.0 * r_m / CS
    f_alias = alias_of(-S_SAW * tau, fs)
    # oversample 4, no chain: the decimation to the nominal instants folds the beat (nothing filters it)
    r = ec.run(static_scene(r_m, fs, 49, 4))
    w = [x for x in r.warnings if "N-ADC-ALIAS" in x]
    assert len(w) == 1 and "there is no IF chain" in w[0] and "AFTER the sampling" not in w[0]
    assert abs(record_line_hz(r, fs, tau)[0] - f_alias) <= 100.0
    # oversample 4 with a 3 kHz chain: the chain acts on the dense grid; its attenuation at 2.4 kHz is NOT_EVALUATED by the run and, for this chain (|H| = 0.84), the line still folds
    rc = ec.run(static_scene(r_m, fs, 49, 4, CHAIN))
    wc = [x for x in rc.warnings if "N-ADC-ALIAS" in x]
    assert len(wc) == 1 and "dense grid" in wc[0] and "NOT_EVALUATED here" in wc[0]
    h = abs(K9.chain_h(CHAIN, [2400.0])[0])
    assert h > 0.8 and abs(record_line_hz(rc, fs, tau)[0] - f_alias) <= 100.0
    # oversample 1 with the same chain: it acts after the sampling, 'AFTER the sampling' is stated
    r1 = ec.run(static_scene(r_m, fs, 49, 1, CHAIN))
    assert any("N-ADC-ALIAS" in x and "AFTER the sampling" in x for x in r1.warnings)


def test_the_nominal_ramp_beat_is_s_tau_max_plus_the_largest_doppler_and_skips_non_ramp_waveforms():
    """Closed form f_b,max = S tau_max + max |f_D| (S = B / Tc of the declared chirp); NaN (masked) delays / Dopplers are skipped; CW and SFCW give None (no ramp beat)."""
    import types
    tau = np.array([[1.0e-3, np.nan, 2.0e-3], [3.0e-3, 2.5e-3, np.nan]])
    fd = np.array([[0.0, np.nan, -7.0], [5.0, np.nan, 2.0]])
    echoes = types.SimpleNamespace(stage3=types.SimpleNamespace(delays_s=tau))
    r5 = types.SimpleNamespace(doppler_frequency_hz=fd)
    for w, s in ((K9.SAW, 4.0e3 / 10.0e-3), (K9.TRI, K9.TRI.cfg.B / K9.TRI.cfg.Tc)):
        sc = types.SimpleNamespace(mixer=types.SimpleNamespace(scene=types.SimpleNamespace(waveform=w)))
        assert ec._nominal_ramp_beat(sc, echoes, r5) == pytest.approx(s * 3.0e-3 + 7.0, rel=1e-14)
    assert ec._nominal_ramp_beat(sc, types.SimpleNamespace(stage3=types.SimpleNamespace(delays_s=np.full((1, 3), np.nan))), r5) is None
    for w in (xr.reference_scenario("cw").scenario.mixer.scene.waveform, xr.reference_scenario("sfcw", scale="scaled").scenario.mixer.scene.waveform):
        sc = types.SimpleNamespace(mixer=types.SimpleNamespace(scene=types.SimpleNamespace(waveform=w)))
        assert ec._nominal_ramp_beat(sc, echoes, r5) is None


def test_the_alias_indicator_never_changes_the_record_or_the_estimates():
    """A warning only: the digital record of a warned scene is bit-identical with with_truth True / False (the indicator is simulation-side and feeds no estimator)."""
    a = ec.run(static_scene(3.0, 4000.0, 49), with_truth=True)
    b = ec.run(static_scene(3.0, 4000.0, 49), with_truth=False)
    assert np.array_equal(np.asarray(a.record.samples), np.asarray(b.record.samples)) and a.warnings == b.warnings


# ======================================================================================================= PB5-03: the vacuous-bound indicator on the static / constant-velocity path
def vacuous_flags(run):
    out = []
    for o in run.if_.outputs.values():
        ok = ~np.asarray(o.masked)
        out.append(float(np.nanmax(np.asarray(o.output_error_bound_v)[ok])) >= float(np.nanmax(np.abs(np.asarray(o.output_v)[ok]))))
    return out


def test_the_not_informative_bound_warning_is_on_the_static_path_and_is_the_comparison_of_the_bound_with_the_peak():
    r = ec.run(static_scene(1.8, 8000.0, 98, 1, CHAIN))
    assert r.if_.bound_status == "DERIVED" and not r.scenario.osc_swept_if()
    flags = vacuous_flags(r)
    assert all(flags)                                                         # 0.29 V bound against a 0.06 V peak (measured), recomputed here from the run arrays
    msgs = [w for w in r.warnings if "NOT smaller than the peak output" in w]
    assert len(msgs) == len(flags) and all("DERIVED output bound" in w for w in msgs)
    assert not any("PB1" in w or "OSCILLATING SWEPT" in w for w in r.warnings)       # no oscillating-row text on a static path
    # the converse: a constant-velocity CW row of E6 has a bound many orders below the peak -> no indicator
    cfg = E6.scaled_cfg("cw", E6.MS_CV, iq=None, model=None)
    rc = ec.run(ec.Scenario(cfg, 1.0 / (E6.DT / 2), 4000, E6.T0, "cv", None, ec.IFSpec(cas.IFChain(lpf=flt.design("butterworth", 4, 1500.0)), output_tolerance_v=0.2, settling_policy="flag"), None))
    assert not any(vacuous_flags(rc)) and not any("NOT smaller than the peak output" in w for w in rc.warnings)


def test_the_lab_class_static_twin_is_refused_at_the_reference_tolerance_and_runs_with_a_stated_vacuous_bound_when_the_tolerance_is_raised():
    """R-IF-BOUND-TOLERANCE reaches the STATIC row of the lab-class sawtooth (S-CV-IF is conditional on the tolerance, PB5-03): the derived bound is ~1e3 V to 2e5 V against a peak of 0.1 V."""
    ref = xr.reference_scenario("sawtooth", architecture="iq", scene="single", scale="lab", with_if=True)
    sc, scn = ref.scenario, ref.scenario.mixer.scene
    static = (mt.MotionTargetSpec(mt.StaticTrajectory(1.5), scn.targets[0].reflection, 1.0),)
    base = dataclasses.replace(sc, mixer=dataclasses.replace(sc.mixer, scene=dataclasses.replace(scn, targets=static)), dsp=())
    assert not base.osc_swept_if()
    with pytest.raises(ec.ExtChainRefusal) as ex:
        ec.run(dataclasses.replace(base, if_spec=ec.IFSpec(sc.if_spec.chain, output_tolerance_v=0.5, settling_policy="flag")))
    assert ex.value.parameter == "if_spec.output_tolerance_v"
    r = ec.run(dataclasses.replace(base, if_spec=ec.IFSpec(sc.if_spec.chain, output_tolerance_v=1.0e7, settling_policy="flag")))
    bmax = max(float(np.nanmax(np.asarray(o.output_error_bound_v)[~np.asarray(o.masked)])) for o in r.if_.outputs.values())
    ymax = max(float(np.nanmax(np.abs(np.asarray(o.output_v)[~np.asarray(o.masked)]))) for o in r.if_.outputs.values())
    assert 1.0e3 <= bmax <= 1.0e6 and ymax < 0.5 and bmax > 1.0e3 * ymax                 # '1e3 to 2e5 V' of the matrix entry (this scene: the sawtooth hold bound)
    assert any("NOT smaller than the peak output" in w for w in r.warnings) and r.certified is False


# ======================================================================================================= PB5-04: R-REAL-SIGNED is CW only
def test_a_real_sawtooth_record_with_a_declared_beat_sign_recovers_the_signed_displacement():
    ref, run = K.reference_run("sawtooth", "real", "single", "scaled", False, 12)
    assert not run.record.is_iq
    d = K.disp(run)
    x = K.truth_osc(np.asarray(d.t_s), ref.oscillation, 1000.0)                             # evaluation only, AFTER the estimate
    est = np.asarray(d.displacement_m)
    corr = float(np.corrcoef(est, x)[0, 1])
    assert corr > 0.999 and float(np.corrcoef(-est, x)[0, 1]) < -0.999                      # the SIGN is recovered (a real CW channel cannot: R-REAL-SIGNED)
    assert float(np.max(np.abs(est - x))) <= 0.08 * ref.oscillation["x_r_m"]                 # EMPIRICAL (observed 1.4 % of x_r)
    # a wrong declared beat_sign is refused by name
    st = ref.scenario.dsp[0]
    bad = dict(st.params)
    bad["beat_sign"] = -bad["beat_sign"]
    with pytest.raises(ValueError) as ex:
        ec.apply_dsp(run.record, ec.DSPStep("bad", st.route, bad))
    assert getattr(ex.value, "parameter", None) == "beat_sign"
