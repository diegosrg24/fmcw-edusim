"""PB6d (1) -- the COMPLETE mixer output (difference + sum + RF-scale feedthrough) of an oscillating / heterogeneous scene at LAB-CLASS parameters
(2.1475 GHz carrier, 505 MHz sweep, 20 ms ramp, 0.2 Hz oscillation), in short WINDOWS sampled at RF rate, against the independent 60-digit oracle.
SYNTHETIC; every number is an EXAMPLE except the 0.2 Hz oscillation frequency.

Why windows. PB2 verified the complete output only on SCALED scenes (c = 1000 m/s, kHz carriers) because a several-second record of a GHz sweep cannot be
sampled at RF rate. Here the SAME E5 route (`ext_mixer.simulate(..., output='total')`, the accepted sampling guard included) runs at the true lab-class
carrier on 2 us windows (24000 samples at 12 GHz: the guard needs 2 (f_max + f_hi) = 10.61 GHz), placed at representative instants: the start of the record,
mid-ramp, ramp restart, the end of the ramp into the idle time, the triangle apex, an SFCW dwell boundary and an SFCW repetition boundary, the displacement
PEAK and ZERO CROSSING of the oscillation (v = 0 and |v| = 2 pi f_m x_r), an instant near 1 s and one near 4.9 s. The oracle is evaluated (mpmath, 60 digits) at
~590 instants of each window (a stride-41 comb + contiguous runs at the centre and at both edges of every masked region); the AMPLITUDES come from the closed
form of `AmpOracle` (nothing is data of the code under test). Method statement: RF-rate sampling of windows (this file); the difference-channel
formulation at random instants of the 15 s record is `test_ext_b2_swept.py`; the scaled complete record is `test_ext_b2_scaled.py`.

What a lab-class window can and cannot discriminate (stated, PB2-F2 extended). The retardation of a 3 mm / 0.2 Hz oscillation (2 v dt / c ~ 2e-9 rad of beat
phase) is far below the 1e-6 .. 1e-4 rad budgets; the INSTANTANEOUS DISPLACEMENT is not: a 3 mm range change is 4 pi x_r / lambda = 0.27 rad of echo phase, so the
control that moves the oscillation by a quarter period (displacement peak <-> zero) is rejected by > 100 x the derived tolerance in the difference channel.
Tolerances: DERIVED (`WindowOracle` docstring); the observed worst ratio |error| / tolerance is asserted < 1 and reported in the notes (EMPIRICAL record).
"""
import dataclasses
import math

import numpy as np
import pytest

import test_ext_b2_common as K
import test_ext_b2_oracle_lib as O
import test_ext_b6d_common as B
import test_ext_e5_common as C
from fmcwsim import ext_mixer as em
from fmcwsim import mixer as mx
from fmcwsim import mixer_delay as md
from fmcwsim import mixer_leakage as ml
from fmcwsim import motion_target as mt

EPS = C.EPS
TWO_PI = 2.0 * math.pi
FS = B.FS_RF
N = 24000                                                   # 2 us at 12 GHz
DEL = md.DelayConfig(2.0e-9, 1.0e-9)
IQ_OFF = C.iqm.IQConfig(0.1, 0.3, 1.0e-4, -2.0e-4)
LEAK_Q = ml.LeakageConfig(paths=(ml.LeakagePath("tx_rx_coupling", 1.0e-3, 0.3, 3.3e-9), ml.LeakagePath("lo_self_mixing", 2.0e-3, 0.5, 2.0e-10, lo_port="q")),
                          feedthrough=(ml.FeedthroughPath("lo", 0.05, 0.2), ml.FeedthroughPath("rf", 0.02, 0.4)))
LEAK_I = ml.LeakageConfig(paths=(ml.LeakagePath("tx_rx_coupling", 1.0e-3, 0.3, 3.3e-9), ml.LeakagePath("lo_self_mixing", 2.0e-3, 0.5, 2.0e-10)),
                          feedthrough=(ml.FeedthroughPath("lo", 0.05, 0.2), ml.FeedthroughPath("rf", 0.02, 0.4)))
LEAK_CG = ml.LeakageConfig(paths=LEAK_I.paths, feedthrough=(ml.FeedthroughPath("rf", 0.02, 0.4),))       # conversion-gain mixer: no LO amplitude, no LO feedthrough
MIX_MULT_LATE = mx.MixerConfig("multiplier", k_m_per_v=2.0, lo_amplitude_v=0.5, lo_phase_rad=0.3, sum_phase_tolerance_rad=1.0e-2)

OSC0 = K.LAB_OSC.trajectory                                 # R = 1.5 m + 3 mm sin(2 pi 0.2 (t - 0.3) + 0.7): the researcher's 0.2 Hz, every other value an EXAMPLE
T_PEAK = OSC0.t_ref_s + (math.pi / 2.0 - OSC0.phase_rad) / (TWO_PI * OSC0.frequency_hz)      # displacement = +x_r, v = 0
T_ZERO = OSC0.t_ref_s + (math.pi - OSC0.phase_rad) / (TWO_PI * OSC0.frequency_hz)            # displacement = 0, v = -2 pi f_m x_r (receding < 0)
T_REP_IDLE = 2.0 ** -6 + 2.0 ** -8
T_STEP = float(K.SFCW_LAB.T_step)
T_SFCW_ZERO = (round(T_ZERO / T_STEP) + 0.5) * T_STEP        # mid-dwell instant nearest to the zero crossing

# (id, waveform, phase model, centre instant [s], mixer, iq, leakage, tag)
CASES = [
    ("saw-vco-peak", K.SAW_LAB, "vco", T_PEAK, C.MIX_MULT, C.IQ_BAD, LEAK_Q, "peak"),
    ("saw-vco-zero-crossing", K.SAW_LAB, "vco", T_ZERO, C.MIX_CG_TH, None, LEAK_CG, "zero"),
    ("saw-vco-record-start", K.SAW_LAB, "vco", 0.5 * N / FS, C.MIX_MULT, C.IQ_BAD, LEAK_Q, "start"),
    ("saw-vco-restart", K.SAW_LAB, "vco", 0.4, C.MIX_MULT, IQ_OFF, LEAK_Q, "boundary"),
    ("saw-reset-restart", K.SAW_LAB, "reset", 0.4, C.MIX_MULT, None, LEAK_I, "boundary"),
    ("saw-vco-late-4.9", K.SAW_LAB, "vco", 4.9013, MIX_MULT_LATE, C.IQ_BAD, LEAK_Q, "late"),
    ("sawidle-vco-ramp-to-idle", K.SAW_IDLE, "vco", 3 * T_REP_IDLE + 2.0 ** -6, C.MIX_MULT, C.IQ_BAD, LEAK_Q, "boundary"),
    ("sawidle-vco-restart-late", K.SAW_IDLE, "vco", 200 * T_REP_IDLE, MIX_MULT_LATE, IQ_OFF, LEAK_Q, "boundary late"),
    ("sawidle-reset-peak", K.SAW_IDLE, "reset", T_PEAK, C.MIX_CG_TH, C.IQ_BAD, LEAK_CG, "peak"),
    ("tri-vco-apex", K.TRI_LAB, "vco", 0.1, C.MIX_MULT, C.IQ_BAD, LEAK_Q, "boundary"),
    ("tri-reset-restart-1s", K.TRI_LAB, "reset", 1.0, C.MIX_MULT, None, LEAK_I, "boundary"),
    ("tri-vco-apex-4.9", K.TRI_LAB, "vco", 4.9, MIX_MULT_LATE, C.IQ_BAD, LEAK_Q, "boundary late"),
    ("sfcw-continuous-step-peak", K.SFCW_LAB, "continuous", 4966 * T_STEP, C.MIX_MULT, C.IQ_BAD, LEAK_Q, "boundary"),
    ("sfcw-coherent-repetition-4.9", K.SFCW_LAB, "coherent", 24500 * T_STEP, MIX_MULT_LATE, IQ_OFF, LEAK_Q, "boundary late"),
    ("sfcw-reset-dwell-zero", K.SFCW_LAB, "reset", T_SFCW_ZERO, C.MIX_MULT, None, LEAK_I, "zero"),
    ("cw-peak", K.CW_LAB, None, T_PEAK, C.MIX_MULT, C.IQ_BAD, LEAK_Q, "peak"),
    ("cw-late-4.9", K.CW_LAB, None, 4.9013, MIX_MULT_LATE, None, LEAK_I, "late"),
]
IDS = [c[0] for c in CASES]


def window_instants(tc, n=N, fs=FS):
    return float(tc - 0.5 * n / fs) + np.arange(n) / fs


def build(case, *, t=None, delays=DEL, specs=None, output="total"):
    _, w, model, tc, mixer, iq, leak, _tag = case
    cfg = K.lab_cfg(w, model, K.LAB_HET if specs is None else specs, mixer=mixer, iq=iq, delays=delays, leakage=leak, output=output)
    return cfg, (window_instants(tc) if t is None else t)


def oracle_subset(r, t):
    """Stride-41 comb + 60 contiguous samples at the centre + 24 around every masked region and at both edges of the window (finite instants only)."""
    n = t.size
    fin = np.isfinite(np.asarray(r.z_v if r.architecture == "iq" else r.if_v))
    idx = set(range(0, n, 41)) | set(range(n // 2 - 30, n // 2 + 30)) | set(range(0, 12)) | set(range(n - 12, n))
    for k in np.flatnonzero(~fin):
        idx |= set(range(max(0, k - 12), min(n, k + 13)))
    idx = np.array(sorted(i for i in idx if fin[i]), dtype=int)
    return idx


def code_parts(r, idx):
    """{'diff','sum','feed','total'} per branch from the ACCEPTED result `r.signal` at the instants idx (complex difference for I/Q split into I and Q)."""
    sg = r.signal
    n = r.t_s.size
    pick = lambda a: np.asarray(a)[..., idx]
    if r.architecture == "iq":
        d = np.asarray(sg.complex_difference_v)
        out = {"diff": {"i": d.real[idx], "q": d.imag[idx]}, "sum": {"i": pick(sg.i_sum_v), "q": pick(sg.q_sum_v)},
               "feed": {"i": pick(np.asarray(sg.feedthrough_i_v).reshape((-1, n))), "q": pick(np.asarray(sg.feedthrough_q_v).reshape((-1, n)))},
               "total": {"i": pick(sg.i_total_v), "q": pick(sg.q_total_v)}}
    else:
        out = {"diff": {"i": pick(sg.difference_v)}, "sum": {"i": pick(sg.sum_v)}, "feed": {"i": pick(np.asarray(sg.feedthrough_v).reshape((-1, n)))},
               "total": {"i": pick(sg.total_v)}}
    return out


class W:
    pass


@pytest.fixture(scope="module", params=CASES, ids=IDS)
def win(request):
    case = request.param
    cfg, t = build(case)
    r = em.simulate(cfg, t)
    idx = oracle_subset(r, t)
    o = B.WindowOracle(cfg, r, t, idx)
    w = W()
    w.case, w.cfg, w.t, w.r, w.idx, w.o, w.tag = case, cfg, t, r, idx, o, case[-1]
    w.code = code_parts(r, idx)
    w.brs = ("i",) if cfg.iq is None else ("i", "q")
    return w


# ------------------------------------------------------------------------------------------------------ the complete output
def test_complete_output_i_q_z_equal_the_independent_oracle(win):
    r, o = win.r, win.o
    assert r.output == "total" and r.total_output_evaluated and "evaluated" in r.total_output_note and r.oscillating_indices == (0, 3)
    for br in win.brs:
        ref, tol, got = o.total(br), o.tol_total_lab(br), win.code["total"][br]
        err = np.abs(got - ref)
        assert np.all(np.isfinite(got)) and np.all(err <= tol), (win.case[0], br, float(np.max(err / tol)))
        amp = float(np.max(np.sum(np.abs(o.target_diff(br)), axis=0) + np.sum(np.abs(o.target_sum(br)), axis=0)))
        assert np.max(tol) < 5.0e-3 * amp                                    # non-vacuous: the budget is a few 1e-3 rad, the oscillation is 0.27 rad
        assert np.max(np.abs(ref)) > 0.05 * amp
    if win.cfg.iq is not None:                                              # z = I + jQ of the E5 result, |z| and the WRAPPED phase
        z_or = o.z_total()
        zc = np.asarray(r.z_v)[win.idx]
        tol = o.tol_total_lab("i") + o.tol_total_lab("q")
        assert np.all(np.abs(zc - z_or) <= tol)
        assert np.array_equal(np.asarray(r.z_v), np.asarray(r.i_v) + 1j * np.asarray(r.q_v), equal_nan=True)
        assert np.all(np.abs(np.asarray(r.magnitude_v)[win.idx] - np.abs(z_or)) <= tol)
        big = np.abs(z_or) > 20.0 * tol
        assert np.any(big) and np.all(np.abs(O.wrap(np.asarray(r.phase_rad)[win.idx] - np.angle(z_or)))[big] <= 2.0 * tol[big] / np.abs(z_or)[big])
    else:
        assert np.array_equal(np.asarray(r.if_v)[win.idx], win.code["total"]["i"])


def test_difference_sum_and_feedthrough_components_are_each_equal_to_the_oracle(win):
    o = win.o
    for br in win.brs:
        d_err = np.abs(win.code["diff"][br] - o.difference(br))
        s_err = np.abs(win.code["sum"][br] - o.sum_component(br))
        feed_or = o.feedthrough(br)
        f_err = np.abs(np.sum(win.code["feed"][br], axis=0) - np.sum(feed_or, axis=0)) if feed_or.shape[0] else np.zeros(win.idx.size)
        assert np.all(d_err <= o.tol_difference(br)), (br, "difference", float(np.max(d_err / o.tol_difference(br))))
        assert np.all(s_err <= o.tol_sum_lab(br)), (br, "sum", float(np.max(s_err / o.tol_sum_lab(br))))
        assert np.all(f_err <= o.tol_feed_lab(br) + 1e-300), (br, "feedthrough")
        # every feedthrough PATH separately (rows in the configured order)
        if feed_or.shape[0]:
            assert win.code["feed"][br].shape == feed_or.shape
            row_tol = o.tol_feed_lab(br)                                      # (the sum of the path budgets bounds each path)
            assert np.all(np.abs(win.code["feed"][br] - feed_or) <= row_tol[None, :])
        assert np.max(o.tol_sum_lab(br)) < 5.0e-3 * float(np.max(np.sum(o.V * (o.g * o.rho), axis=0)))     # the sum phase is resolved to a few 1e-3 rad
        # the sum band carries RF-scale terms: at least one sum-term amplitude is a large fraction of the difference amplitude (not accidentally ~0)
        assert np.max(np.abs(o.sum_component(br))) > 0.02 * np.max(np.abs(o.difference(br)))


def test_the_complete_output_is_exactly_difference_plus_sum_plus_feedthrough_of_the_accepted_pieces(win):
    """Accepted-code identity (pairwise summation of three bands: a few eps of the largest term)."""
    for br in win.brs:
        parts = win.code["diff"][br] + win.code["sum"][br] + np.sum(win.code["feed"][br], axis=0)
        scale = np.abs(win.code["diff"][br]) + np.abs(win.code["sum"][br]) + np.sum(np.abs(win.code["feed"][br]), axis=0)
        assert np.all(np.abs(parts - win.code["total"][br]) <= 8.0 * EPS * scale)


def test_the_oscillation_phase_at_the_instant_is_resolved_a_quarter_period_control_is_rejected(win):
    """CONTROL. Shift the phase of every oscillating target by pi / 2 (the oscillation seen a quarter period earlier / later: displacement peak <-> zero crossing). The
    echo phase changes by up to 4 pi x_r / lambda = 0.27 rad (row 0, 3 mm; row 3 has 1 cm): the difference channel of the code must be rejected by the control by more
    than 100 x its derived tolerance at every window (the window instants differ from the control by the displacement at that instant)."""
    o = win.o
    specs = []
    for s in K.LAB_HET:
        tr = s.trajectory
        if isinstance(tr, mt.SinusoidalTrajectory):
            tr = mt.SinusoidalTrajectory(tr.range_mean_m, tr.amplitude_m, tr.frequency_hz, tr.phase_rad + 0.5 * math.pi, tr.t_ref_s)
        specs.append(mt.MotionTargetSpec(tr, s.reflection, s.rcs_ref_m2))
    cfg_c, _ = build(win.case, t=win.t, specs=specs)
    oc = B.WindowOracle(cfg_c, win.r, win.t, win.idx)
    for br in win.brs:
        dd = np.max(np.abs(win.code["diff"][br] - oc.difference(br)))
        assert dd > 100.0 * np.max(o.tol_difference(br)), (br, float(dd), float(np.max(o.tol_difference(br))))


def test_closed_form_amplitude_of_the_window_equals_the_stage4_amplitude(win):
    """The per-target RF amplitudes used by the oracle of this window are the CLOSED FORM (nothing is data): they equal the accepted Stage 4 outputs to 40 eps."""
    assert np.max(np.abs(win.o.V / win.o.V_code - 1.0)) <= 40.0 * EPS


# ------------------------------------------------------------------------------------------------------ masks and guards
def test_masked_instants_are_few_explicit_and_at_the_waveform_boundary(win):
    r, t = win.r, win.t
    z = np.asarray(r.z_v if r.architecture == "iq" else r.if_v)
    nan = np.flatnonzero(~np.isfinite(z))
    assert nan.size <= (3 if ("boundary" in win.tag or win.tag == "start") else 0), (win.case[0], nan.size)
    assert np.array_equal(~np.isfinite(z), np.asarray(r.uncertain))           # NaN <=> the accepted `uncertain` mask (no silent NaN, no silent repair)
    if nan.size:                                                              # all within 3 ns of one segment boundary of the waveform
        assert t[nan[-1]] - t[nan[0]] <= 3.0e-9
        d = O.SceneOracle(win.cfg.scene).phases(t[nan], win.cfg.delays.rx_delay_s, win.cfg.delays.lo_delay_s)["boundary"]
        assert np.all(d <= 3.0e-9)
    if "boundary" in win.tag:
        assert nan.size >= 1                                                  # the window does straddle a boundary


def test_the_sampling_guard_accepts_12_GHz_and_refuses_10_GHz_for_the_complete_output():
    case = CASES[0]
    cfg, _ = build(case)
    t_ok = window_instants(case[3], 4096, 12.0e9)
    em.simulate(cfg, t_ok)
    t_bad = window_instants(case[3], 4096, 10.0e9)                           # 2 (f_max + f_hi) = 10.61 GHz > 10 GHz
    with pytest.raises(em.ExtMixerRefusal) as ei:
        em.simulate(cfg, t_bad)
    assert ei.value.parameter == "output"


def test_late_instants_the_sum_is_explicitly_NaN_beyond_the_certified_phase_domain_and_correct_with_a_relaxed_tolerance():
    """FINDING (documented, not a defect): with the default MixerConfig.sum_phase_tolerance_rad = 1e-3 the accepted mixer evaluates the sum / complete output only
    where its estimate 3 e_phi of the absolute TX phase error is below the tolerance; measured (build_ext/PB6d/scripts/probe_late_cutoff.py) that stops between 5.75 s and
    6.0 s for the lab sweep (sawtooth and SFCW) and near 6.2 s for the 2.4 GHz CW carrier (the estimate grows linearly with t): later windows return NaN (explicit, never a wrong value). With the maximum tolerance 0.1 rad the output is finite and equals the oracle within the DERIVED budget."""
    for w, model, t_late in ((K.SAW_LAB, "vco", 9.0013), (K.CW_LAB, None, 12.0013)):
        cfg = K.lab_cfg(w, model, K.LAB_HET, mixer=C.MIX_MULT, iq=C.IQ_BAD, delays=DEL, leakage=LEAK_Q, output="total")
        t = window_instants(t_late, 4096)
        r = em.simulate(cfg, t)
        assert np.all(np.isnan(np.asarray(r.z_v))) and np.all(np.isfinite(np.asarray(r.signal.complex_difference_v)))     # difference band unaffected
        assert r.total_output_evaluated
        mix = mx.MixerConfig("multiplier", k_m_per_v=2.0, lo_amplitude_v=0.5, lo_phase_rad=0.3, sum_phase_tolerance_rad=0.1)
        cfg2 = K.lab_cfg(w, model, K.LAB_HET, mixer=mix, iq=C.IQ_BAD, delays=DEL, leakage=LEAK_Q, output="total")
        r2 = em.simulate(cfg2, t)
        idx = np.arange(0, 4096, 211)
        assert np.all(np.isfinite(np.asarray(r2.z_v)[idx]))
        o = B.WindowOracle(cfg2, r2, t, idx)
        got = code_parts(r2, idx)
        for br in ("i", "q"):
            assert np.all(np.abs(got["total"][br] - o.total(br)) <= o.tol_total_lab(br)), (w, br)
        assert float(np.max(o.e_phi())) < 0.1 / 3.0                           # the relaxed tolerance is the accepted guard 3 e_phi <= tol (the 'estimate'), not hidden


def test_a_real_and_an_iq_run_of_the_same_scene_share_the_real_equivalent_band():
    """With zero offsets and no Q-port leakage the I branch of the quadrature mixer is the real mixer (REAL_VERSUS_IQ) also at lab-class RF rate: the complete real
    output equals the I channel of the I/Q run bit for bit when only the targets are present."""
    case = CASES[0]
    t = window_instants(case[3], 6000)
    kw = dict(mixer=C.MIX_MULT, delays=DEL, leakage=ml.LeakageConfig(), output="total")
    cr = K.lab_cfg(K.SAW_LAB, "vco", K.LAB_HET, iq=None, **kw)
    ci = K.lab_cfg(K.SAW_LAB, "vco", K.LAB_HET, iq=C.IQ_IDEAL, **kw)
    rr, ri = em.simulate(cr, t), em.simulate(ci, t)
    assert np.array_equal(np.asarray(rr.if_v), np.asarray(ri.i_v), equal_nan=True)
    assert np.array_equal(np.asarray(rr.signal.sum_v), np.asarray(ri.signal.i_sum_v), equal_nan=True)

