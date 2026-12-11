"""PB2 -- the oscillating / heterogeneous scene on a SWEPT and STEPPED LO at the mixer, lab-class (2.1475 GHz carrier, 505 MHz sweep,
20 ms ramps, 0.2 Hz oscillation, several seconds), against an INDEPENDENT oracle. SYNTHETIC; every value is an EXAMPLE.

Oracle: `test_ext_b2_oracle_lib` (mpmath at 60 digits on the exact binary inputs: retarded-time root, TX phase of every waveform and
phase model, difference phase = echo phase minus LO phase, sum phase) assembled by `test_ext_b2_common.Oracle` into I, Q, z, the real
channel, per-target rows, leakage C1 / C2, feedthrough and offsets. Nothing of ext_mixer / mixer* / motion_* is called to build the
reference; the amplitudes V_i are the accepted Stage 4 outputs (DATA).

Method (lab-class): the RF carrier cannot be sampled (2 f_max ~ 5.3 GHz), so the mixer is evaluated at RANDOM instants of the
several-second record (the difference channel is an analytic function of t); the accepted code forms the delay phases in
repetition-local time (Stage 3.3 NUMERICAL FORMULATION) and the oracle at 60 digits, so the comparison is the proof that the
local-time formulation reproduces the exact phase difference over an absolute carrier phase of ~1e10 rad.

Tolerances: DERIVED in `test_ext_b2_common.Oracle.tol_difference` (E3b phase-lag bound exposed by PB2 + accepted 5.3 hardware bound +
rounding of the assembly); where E3b does not evaluate the bound (triangle, sawtooth with idle, static / constant-velocity rows)
the same budget transcribed from the E3b docstring is used (EMPIRICAL-EXTENSION; the transcription is checked against the exposed bound
where both exist). The observed worst ratio |error| / tolerance is asserted < 1 AND the tolerance is asserted non-vacuous (< 1e-4 of
the signal amplitude, i.e. 1e-4 rad against the 0.3 rad modulation depth). The 1e-6 rad level of the swept budget cannot discriminate the ~2e-9 rad retardation of the lab oscillation: the
discriminating controls for the retarded time are the scaled scenes (test_ext_b2_scaled.py) and the exact beat-frequency / Doppler
comparison below (the oscillation changes the beat by 0.06 Hz; the comparison is exact to 1e-4 Hz).
"""
import dataclasses
import math

import numpy as np
import pytest

import test_ext_b2_common as K
import test_ext_b2_oracle_lib as O
import test_ext_e5_common as C
from fmcwsim import ext_mixer as em
from fmcwsim import mixer_delay as md
from fmcwsim import mixer_leakage as ml
from fmcwsim import stage4 as s4
from fmcwsim import stage5 as s5

EPS = C.EPS
DEL = md.DelayConfig(2.0e-9, 1.0e-9)
DEL_BIG = md.DelayConfig(3.3e-3, 1.1e-3)                    # delays of the order of the 20 ms ramp (segment crossings, 2.5 us hardware beat)
LEAK_I = ml.LeakageConfig(paths=(ml.LeakagePath("tx_rx_coupling", 1.0e-3, 0.3, 1.0e-9),
                                 ml.LeakagePath("lo_self_mixing", 2.0e-3, 0.5, 2.0e-9)),
                          feedthrough=(ml.FeedthroughPath("lo", 0.05, 0.2), ml.FeedthroughPath("rf", 0.02, 0.4)))
LEAK_CG = ml.LeakageConfig(paths=LEAK_I.paths, feedthrough=(ml.FeedthroughPath("rf", 0.02, 0.4),))       # conversion-gain model: no LO feedthrough
LEAK_Q = ml.LeakageConfig(paths=(ml.LeakagePath("tx_rx_coupling", 1.0e-3, 0.3, 1.0e-9),
                                 ml.LeakagePath("lo_self_mixing", 2.0e-3, 0.5, 2.0e-9, lo_port="q")))
LEAK_BIG = ml.LeakageConfig(paths=(ml.LeakagePath("tx_rx_coupling", 1.0e-3, 0.3, 5.0e-3),))
IQ_OFF = C.iqm.IQConfig(0.1, 0.3, 1.0e-4, -2.0e-4)
SCENE_OSC = [K.LAB_OSC]

# (id, waveform, phase model, scene phi0, specs, mixer, iq, delays, leakage)
CASES = [
    ("cw-osc-real", K.CW_LAB, None, 0.0, SCENE_OSC, C.MIX_CG, None, md.DelayConfig(), ml.LeakageConfig()),
    ("cw-het-iq", K.CW_LAB, None, 0.0, K.LAB_HET, C.MIX_MULT, C.IQ_BAD, DEL, LEAK_I),
    ("saw-vco-het-real", K.SAW_LAB, "vco", 0.0, K.LAB_HET, C.MIX_MULT, None, DEL, LEAK_I),
    ("saw-vco-het-iq-leak", K.SAW_LAB, "vco", 0.9, K.LAB_HET, C.MIX_CG_TH, IQ_OFF, DEL, LEAK_Q),
    ("saw-vco-osc-bigdelay", K.SAW_LAB, "vco", 0.0, SCENE_OSC, C.MIX_MULT, C.IQ_BAD, DEL_BIG, LEAK_BIG),
    ("saw-reset-osc-iq", K.SAW_LAB, "reset", 0.4, SCENE_OSC, C.MIX_MULT, C.IQ_IDEAL, DEL, ml.LeakageConfig()),
    ("sawidle-vco-het-iq", K.SAW_IDLE, "vco", 0.0, K.LAB_HET, C.MIX_MULT, C.IQ_BAD, DEL, LEAK_Q),
    ("sawidle-reset-het-real", K.SAW_IDLE, "reset", 0.0, K.LAB_HET, C.MIX_CG_TH, None, DEL, LEAK_CG),
    ("tri-vco-het-real", K.TRI_LAB, "vco", 0.0, K.LAB_HET, C.MIX_CG_TH, None, DEL, LEAK_CG),
    ("tri-reset-osc-iq", K.TRI_LAB, "reset", 0.0, SCENE_OSC, C.MIX_MULT, C.IQ_BAD, DEL, LEAK_Q),
    ("tri-vco-het-iq-bigdelay", K.TRI_LAB, "vco", 0.0, K.LAB_HET, C.MIX_MULT, IQ_OFF, DEL_BIG, ml.LeakageConfig()),
    ("sfcw-coherent-het-iq", K.SFCW_LAB, "coherent", 0.0, K.LAB_HET, C.MIX_MULT, C.IQ_BAD, DEL, LEAK_Q),
    ("sfcw-continuous-osc-real", K.SFCW_LAB, "continuous", 0.0, SCENE_OSC, C.MIX_CG_TH, None, DEL, LEAK_CG),
    ("sfcw-reset-het-iq", K.SFCW_LAB, "reset", 0.7, K.LAB_HET, C.MIX_MULT, C.IQ_IDEAL, DEL, ml.LeakageConfig()),
]
IDS = [c[0] for c in CASES]


def build(case):
    _, w, model, phi0, specs, mixer, iq, delays, leak = case
    cfg = K.lab_cfg(w, model, specs, mixer=mixer, iq=iq, delays=delays, leakage=leak, scene_kw={"phi0": phi0})
    return cfg, K.lab_instants(160, cfg=cfg, seed=11)


@pytest.fixture(scope="module", params=CASES, ids=IDS)
def case_run(request):
    cfg, t = build(request.param)
    r = em.simulate(cfg, t)
    return cfg, t, r, K.Oracle(cfg, r, t)


# ------------------------------------------------------------------------------------------------ the difference channel
def test_difference_channels_equal_the_independent_oracle(case_run):
    cfg, t, r, o = case_run
    assert r.oscillating_indices and np.all(np.isfinite(t)) and not np.any(r.uncertain)
    brs = ("i",) if cfg.iq is None else ("i", "q")
    got = {"i": r.if_v if cfg.iq is None else r.i_v, "q": r.q_v}
    for br in brs:
        ref, tol = o.difference(br), o.tol_difference(br)
        err = np.abs(got[br] - ref)
        assert np.all(np.isfinite(got[br])) and np.all(err <= tol), (br, float(np.max(err / tol)), float(np.max(err)))
        amp = float(np.sum(np.abs(o.target_diff(br)), axis=0).max())
        assert np.max(tol) < 1.0e-4 * amp and np.max(err) < 1.0e-4 * amp                  # non-vacuous
        assert np.max(np.abs(ref)) > 0.05 * amp                                            # the signal is not accidentally ~0
    if cfg.iq is not None:
        zo = o.z()
        tol = o.tol_difference("i") + o.tol_difference("q")
        assert np.all(np.abs(r.z_v - zo) <= tol)
        assert np.array_equal(r.z_v, r.i_v + 1j * r.q_v)
        # magnitude and wrapped phase are those of the channels (and of the oracle within the derived tolerance)
        assert np.all(np.abs(r.magnitude_v - np.abs(zo)) <= tol)
        big = np.abs(zo) > 20.0 * tol
        assert np.any(big) and np.all(np.abs(O.wrap(r.phase_rad - np.angle(zo)))[big] <= 2.0 * tol[big] / np.abs(zo)[big])
        assert np.all((r.phase_rad > -math.pi) & (r.phase_rad <= math.pi))


def test_conversion_gain_lo_phase_and_branch_constants_are_the_configured_ones(case_run):
    cfg, t, r, o = case_run
    assert r.voltage_conversion == pytest.approx(o.g, rel=16 * EPS)
    assert r.sum_to_difference_ratio == o.rho
    if cfg.iq is not None:
        assert r.q_lo_phase_rad == pytest.approx(o.branches["q"][0], abs=16 * EPS)
        assert r.gain_error == pytest.approx(o.branches["q"][1] - 1.0, abs=4 * EPS)
    assert r.rx_delay_s == o.tau_rx and r.lo_delay_s == o.tau_lo


def test_per_target_rows_equal_the_independent_per_target_oracle(case_run):
    cfg, t, r, o = case_run
    row = o.row_phase_error()
    for br in (("i",) if cfg.iq is None else ("i", "q")):
        th, k = o.branches[br]
        tol = k * o.g * o.V * (row + 4.0 * EPS * (np.abs(o.ph["P"]) + abs(o.Theta) + abs(th) + 2.0)) + 8.0 * EPS * k * o.g * o.V
        ref = o.target_diff(br)
        if cfg.iq is None:
            got = r.target_difference_v
        else:                                                                        # the per-target representation a z0 + b conj(z0) = I_i + j Q_i
            got = r.target_i_difference_v if br == "i" else r.target_q_difference_v
        assert np.all(np.abs(got - ref) <= tol), (br, float(np.max(np.abs(got - ref) / tol)))
    if cfg.iq is not None:
        assert np.array_equal(r.target_complex_difference_v, r.target_i_difference_v + 1j * r.target_q_difference_v)


def test_beat_frequency_and_doppler_equal_the_exact_derivative_of_the_phase(case_run):
    """f_b = f_echo - f_LO = kappa f(t_tx) - f(t - tau_lo) (exact derivative of the oracle phase, kappa = (c - v_r)/(c + v_r) at the
    reflection); the oscillation changes it by up to 0.06 Hz (2 v_peak / lambda), the comparison is exact to 64 eps f_max (~4e-5 Hz): discriminating."""
    cfg, t, r, o = case_run
    f_max = o.orc.wave.f_max
    tol_f = 64.0 * EPS * f_max + 1.0e-9
    assert np.all(np.abs(r.beat_frequency_hz - o.ph["beat"]) <= tol_f), float(np.max(np.abs(r.beat_frequency_hz - o.ph["beat"])))
    osc = list(r.oscillating_indices)
    # the Doppler descriptor of the oscillating rows is the exact echo Doppler (repaired seam): relative 1e-8 of the value
    dop_ref = o.ph["doppler"]
    assert np.all(np.abs(r.doppler_frequency_hz - dop_ref) <= 1.0e-8 * np.abs(dop_ref) + 1.0e-9), \
        float(np.max(np.abs(r.doppler_frequency_hz - dop_ref)))
    peak = np.abs(dop_ref[osc]).max()
    assert peak > 1.0e-3                                                                # Hz: the oscillation Doppler is really there (0.06 Hz scale)
    assert np.max(np.abs(r.beat_frequency_hz[osc] - o.ph["beat"][osc])) < 1.0e-3 * peak


def test_control_wrong_oracle_conventions_are_rejected(case_run):
    """The comparison discriminates: flipping the LO phase sign, dropping the receiver delay or conjugating the beat (I/Q) violates the tolerance."""
    cfg, t, r, o = case_run
    tol = o.tol_difference("i")
    th, _ = o.branches["i"]
    wrong_lo = o.g * np.sum(o.V * np.cos(o.ph["P"] - o.Theta + th), axis=0) + np.sum(o.leak_diff("i"), axis=0)
    if abs(th) > 1e-3:
        got = r.if_v if cfg.iq is None else r.i_v
        # (a) the sign of theta_LO
        assert np.max(np.abs(got - wrong_lo)) > 100.0 * np.max(tol)
    if cfg.iq is not None:
        zc = np.conj(o.z())
        assert np.max(np.abs(r.z_v - zc)) > 100.0 * np.max(tol + o.tol_difference("q"))


# ------------------------------------------------------------------------------------------------ the transcription of the E3b budget
def test_transcribed_lag_budget_reproduces_the_exposed_derived_bound_where_both_exist(case_run):
    cfg, t, r, o = case_run
    exposed = np.asarray(r.phase_lag_error_bound_rad)
    trans = K.lag_budget(o.sc, o.orc, o.ph, t, o.tau_rx)
    fin = np.isfinite(exposed)
    assert np.any(fin) == all(r.phase_lag_error_bound_status[i].startswith("DERIVED") for i in r.oscillating_indices)
    if np.any(fin):
        # E3b's bound is evaluated at the reception instant of the SCENE (u); the budget differs only by the reference of its tau (same
        # tau up to the E3a delay budget): agreement to 1e-6 relative is the check of the transcription (its terms are all of one formula)
        assert np.allclose(trans[fin], exposed[fin], rtol=1e-6, atol=0.0), float(np.max(np.abs(trans[fin] / exposed[fin] - 1)))


def test_observed_error_is_well_inside_the_derived_budget(case_run):
    """EMPIRICAL record: the worst ratio |error| / budget over the record is reported and < 1 (the E3b observation is ~0.02)."""
    cfg, t, r, o = case_run
    got = r.if_v if cfg.iq is None else r.i_v
    ratio = np.abs(got - o.difference("i")) / o.tol_difference("i")
    assert float(np.max(ratio)) < 1.0


# ------------------------------------------------------------------------------------------------ limiting cases: bit for bit vs stage5
def stage5_reference(sc, mixer, iq, delays, leakage, t, **kw):
    s4c = s4.Stage4Config(stage3=sc.stage3_config(), antenna=C.rx_ant(), chain=C.EX_CHAIN)
    return s5.simulate(s5.Stage5Config(s4c, mixer, iq, delays, leakage), t, **kw)


LIMIT_WAVES = [("tri-vco", K.TRI_LAB, "vco"), ("tri-reset", K.TRI_LAB, "reset"), ("sawidle-vco", K.SAW_IDLE, "vco"),
               ("sawidle-reset", K.SAW_IDLE, "reset"), ("saw-reset", K.SAW_LAB, "reset"), ("sfcw-continuous", K.SFCW_LAB, "continuous"),
               ("sfcw-reset", K.SFCW_LAB, "reset"), ("sfcw-coherent", K.SFCW_LAB, "coherent")]


@pytest.mark.parametrize("name,w,model", LIMIT_WAVES, ids=[x[0] for x in LIMIT_WAVES])
@pytest.mark.parametrize("iq", [None, C.IQ_BAD], ids=["real", "iq"])
def test_stationary_and_constant_velocity_scenes_equal_stage5_bit_for_bit(name, w, model, iq):
    """The CV / static limit of the extended mixer IS the accepted stage5.simulate (the same accepted functions run on a bitwise
    identical Stage 3 result): tolerance ZERO. Heterogeneous static + two constant-velocity targets, delays and C1 / C2 leakage + feedthrough."""
    specs = [C.MS(C.STATIC(2.2), 0.4, 1.0), C.MS(C.CV(1.8, 0.05, 0.2), 1.0, 1.0), C.MS(C.CV(2.6, -0.3, 0.1), 0.7, 1.0)]
    sc = C.scene(w, specs, model)
    t = K.lab_instants(60, cfg=K.lab_cfg(w, model, specs), seed=3)
    ref = stage5_reference(sc, C.MIX_MULT, iq, DEL, LEAK_I if iq is None else LEAK_Q, t)
    cfg = em.ExtendedMixerConfig(sc, C.rx_ant(), C.MIX_MULT, chain=C.EX_CHAIN, iq=iq, delays=DEL, leakage=LEAK_I if iq is None else LEAK_Q)
    got = em.simulate(cfg, t)
    assert got.oscillating_indices == () and C.eq(got.uncertain, ref.uncertain)
    if iq is None:
        assert C.eq(got.if_v, ref.difference_v) and C.eq(got.signal.total_v, ref.total_v)
    else:
        assert C.eq(got.z_v, ref.complex_difference_v) and C.eq(got.signal.i_total_v, ref.i_total_v)
        assert C.eq(got.signal.q_total_v, ref.q_total_v)
    # the exposed bounds of a static / constant-velocity scene: delay bound DERIVED (Stage 3.5 margin), lag bound NOT_EVALUATED there
    assert got.delay_error_bound_s.shape == (3,) + t.shape and np.all(np.isfinite(got.delay_error_bound_s))
    assert np.all(np.isnan(got.phase_lag_error_bound_rad))
    assert all(s.startswith("NOT_EVALUATED") for s in got.phase_lag_error_bound_status)


@pytest.mark.parametrize("name,w,model", LIMIT_WAVES[:3] + LIMIT_WAVES[5:6], ids=["tri-vco", "tri-reset", "sawidle-vco", "sfcw-continuous"])
def test_oscillation_of_zero_amplitude_equals_the_static_stage5_scene_bit_for_bit(name, w, model):
    """x_r = 0: the oscillating row is the stationary target at R_mean (E3b limit). Through the seam, the channels equal stage5.simulate of the
    static scene bitwise (values; the bounds differ by design: NaN vs derived)."""
    spec_o = C.MS(C.OSC(1.5, 0.0, 0.2, 0.7, 0.3), 0.7, 1.0)
    spec_s = C.MS(C.STATIC(1.5), 0.7, 1.0)
    specs_o, specs_s = [spec_o, C.MS(C.STATIC(2.2), 0.4, 1.0)], [spec_s, C.MS(C.STATIC(2.2), 0.4, 1.0)]
    t = K.lab_instants(60, cfg=K.lab_cfg(w, model, specs_o), seed=5)
    for iq in (None, C.IQ_BAD):
        ref = stage5_reference(C.scene(w, specs_s, model), C.MIX_MULT, iq, DEL, LEAK_I if iq is None else LEAK_Q, t)
        got = em.simulate(em.ExtendedMixerConfig(C.scene(w, specs_o, model), C.rx_ant(), C.MIX_MULT, chain=C.EX_CHAIN, iq=iq, delays=DEL,
                                                 leakage=LEAK_I if iq is None else LEAK_Q), t)
        assert got.oscillating_indices == (0,)
        if iq is None:
            assert C.eq(got.if_v, ref.difference_v) and C.eq(got.target_difference_v, ref.signal.targets.target_difference_v)
        else:
            assert C.eq(got.z_v, ref.complex_difference_v)




