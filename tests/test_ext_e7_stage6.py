"""E7 - integration of fmcwsim/adc_nonideal.py with the Stage 6 scene and the Stage 7.2 composition (simulate_stage6). SYNTHETIC.

Scene (EXAMPLE, re-stated from tests/test_stage7_integration.py): c = 1000 m/s, audio-range carrier, sawtooth f0 = 1 kHz, B = 4 kHz,
Tc = 10 ms, tau_rx = 0.25 ms, tau_lo = 0.1 ms, one stationary target at 1 m: |f_b| = S (2 R / c + tau_rx - tau_lo) = 860 Hz. With a UNITY IF chain the
Stage 6 output is the Stage 5 difference field, which inside the first ramp window [2.25 ms, 10.1 ms) is a pure tone A cos(2 pi f_b t + phi): that
makes the sampler an exact oracle (closed form for the jitter, aperture sinc).

References: stage7.simulate (the ideal composition) for the bit-for-bit reduction; stage6.simulate evaluated by the TEST at its own instants for the
jitter composition; closed-form tone for the aperture. Tolerances: X_TOL = 1e-9 V (phases up to 2 pi f t ~ 60 rad: a few eps each, ~1e-12 V, >1000x margin).
"""
import math

import numpy as np
import pytest

from fmcwsim import adc
from fmcwsim import adc_nonideal as nz
from fmcwsim import antenna as an
from fmcwsim import dsp_record as dr
from fmcwsim import if_cascade as CAS
from fmcwsim import if_filter as F
from fmcwsim import iq as iqm
from fmcwsim import mixer as mx
from fmcwsim import mixer_delay as md
from fmcwsim import mixer_leakage as ml
from fmcwsim import receiver as rx
from fmcwsim import rx_chain as rc
from fmcwsim import stage3 as s3
from fmcwsim import stage4 as s4
from fmcwsim import stage5 as s5
from fmcwsim import stage6 as S6
from fmcwsim import stage7 as S7
from fmcwsim import transmitter as tx
from fmcwsim import waveform as wf

C_S = 1000.0
TXC = tx.TxConfig(gain_db=13.0, phase_rad=0.7, R_load=50.0)
ANT = an.AntennaConfig(20.0, 0.8)
EX_CHAIN = rc.ReceiverChainConfig(50.0, (rc.RxStage.from_db("LNA", 20.0), rc.RxStage.from_db("cable", -3.0),
                                         rc.RxStage("1:4 transformer", 1.0, r_out_ohm=200.0),
                                         rc.RxStage("phase stage", 1.0, insertion_phase_rad=math.pi / 3)))
ANT_SA = rx.ReceiveAntennaConfig(10.0, 1.0e3, "constant_aperture")
MULT = mx.MixerConfig("multiplier", k_m_per_v=2.0, lo_amplitude_v=0.5)
TAU_RX, TAU_LO = 0.25e-3, 0.1e-3
F0, BW, TC = 1.0e3, 4.0e3, 10e-3
S_CH = BW / TC
S1_WIN = TC + TAU_LO
LP500 = F.design("butterworth", 4, 500.0)


def cfg5(targets=((1.0, 0.0),), iq=None, kind="sawtooth"):
    w = wf.make_waveform(wf.example_scaled(kind))
    c4 = s4.Stage4Config(stage3=s3.Stage3Config(w, TXC, ANT, 0.3, tuple(s3.TargetSpec(R, v) for R, v in targets),
                                                c=C_S, delay_model="exact"), antenna=ANT_SA, chain=EX_CHAIN, noise=None)
    return s5.Stage5Config(c4, MULT, iq, md.DelayConfig(TAU_RX, TAU_LO), ml.LeakageConfig())


F_B = S_CH * (2.0 * 1.0 / C_S + TAU_RX - TAU_LO)         # 860 Hz, closed form re-derived
UNITY = CAS.IFChain()
CFG_UNITY = S6.Stage6Config(chain=UNITY, stage5=cfg5())
CFG_IQ = S6.Stage6Config(chain=UNITY, stage5=cfg5(iq=iqm.IQConfig()))
ADC8 = adc.ADCConfig(8, 8.0)
T0 = 2.5e-3
X_TOL = 1e-9


def grid(fs, n, t0=T0):
    return t0 + np.arange(n, dtype=float) / fs


def n_in_window(fs, t0=T0):
    return int((S1_WIN - 2e-4 - t0) * fs)


def tone_fit(f, ta=4.0e-3):
    """x(t) = a cos(w t) + b sin(w t) solved from the Stage 5 field at two instants a quarter period apart; A = hypot, phi = atan2(-b, a)."""
    w = 2.0 * math.pi * f
    tb = ta + 0.25 / f
    tc = 5.0e-3
    d = s5.simulate(CFG_UNITY.stage5, np.array([ta, tb, tc])).difference_v
    M = np.array([[math.cos(w * ta), math.sin(w * ta)], [math.cos(w * tb), math.sin(w * tb)]])
    a, b = np.linalg.solve(M, d[:2])
    assert abs(a * math.cos(w * tc) + b * math.sin(w * tc) - d[2]) <= 1e-9
    return float(math.hypot(a, b)), float(math.atan2(-b, a))


AMP, PHI = tone_fit(F_B)


def eq_nan(a, b):
    return np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True)


# ============================================================================================= reduction to the ideal path
@pytest.mark.parametrize("fs", [1300.0, 2100.0])
def test_all_impairments_off_equals_stage7_simulate_bit_for_bit_real_route(fs):
    n = n_in_window(fs)
    mine = nz.simulate_stage6(CFG_UNITY, fs, n, T0, ADC8)
    ref = S7.simulate(CFG_UNITY, fs, n, T0, ADC8).channel("real")
    assert mine.active == () and eq_nan(mine.x_v, ref.x_v)
    assert np.array_equal(mine.codes, ref.codes) and np.array_equal(mine.level_v, ref.level_v)
    assert np.array_equal(mine.error_v, ref.error_v) and np.array_equal(mine.saturated, ref.saturated)
    assert np.array_equal(mine.t_s, grid(fs, n)) and np.array_equal(mine.t_actual_s, mine.t_nominal_s)
    assert mine.analog_error_bound_max_v == ref.analog_error_bound_max_v


def test_all_impairments_off_equals_stage7_simulate_with_an_analog_chain_and_reports_the_stage6_bound():
    """6.2a LPF route at a fine rate (as tests/test_stage7_integration.py): the same codes, the same certified bound, and the bound-over-half-LSB
    warning is carried (the bound ~2e-3 V exceeds Delta/2 = 1.2e-4 V of a 16-bit ADC with V_ref = 8 V)."""
    fs, n, t0 = 2.0 ** 17, 300, 3.0e-3
    cfg = S6.Stage6Config(chain=CAS.IFChain(lpf=LP500), stage5=cfg5(), output_tolerance_v=5.0)
    a16 = adc.ADCConfig(16, 8.0)
    mine = nz.simulate_stage6(cfg, fs, n, t0, a16)
    r7 = S7.simulate(cfg, fs, n, t0, a16).channel("real")
    assert np.array_equal(mine.codes, r7.codes) and eq_nan(mine.x_v, r7.x_v)
    assert mine.analog_error_bound_max_v == r7.analog_error_bound_max_v and mine.analog_error_bound_max_v > 0.5 * a16.step_v
    assert any("certified Stage 6 bound" in w for w in mine.warnings)


def test_all_impairments_off_equals_stage7_simulate_iq_route_and_pair_of_configs():
    fs = 2100.0
    n = n_in_window(fs)
    mine = nz.simulate_stage6(CFG_IQ, fs, n, T0, ADC8)
    ref = S7.simulate(CFG_IQ, fs, n, T0, ADC8)
    for name, ch in (("i", mine.i), ("q", mine.q)):
        r = ref.channel(name)
        assert np.array_equal(ch.codes, r.codes) and np.array_equal(ch.error_v, r.error_v) and eq_nan(ch.x_v, r.x_v)
    pair = (adc.ADCConfig(8, 8.0), adc.ADCConfig(10, 8.0))
    m2 = nz.simulate_stage6(CFG_IQ, fs, n, T0, pair)
    r2 = S7.simulate(CFG_IQ, fs, n, T0, pair)
    assert np.array_equal(m2.i.codes, r2.channel("i").codes) and np.array_equal(m2.q.codes, r2.channel("q").codes)
    assert m2.q.config.n_bits == 10 and m2.i.config.n_bits == 8
    assert np.allclose(m2.z_level_v, r2.channel("i").level_v + 1j * r2.channel("q").level_v, rtol=0, atol=0)


# ================================================================================================ impairments on the Stage 6 scene
def test_jitter_on_stage6_evaluates_the_chain_at_the_perturbed_instants():
    """The sampler value is stage6.simulate(cfg, t_k + delta_k).output_v (the TEST's own call at the perturbed instants), and equals the closed-form
    tone AMP cos(2 pi f_b t' + PHI) within X_TOL. The nominal reference stays the ideal sample."""
    fs = 2100.0
    n = n_in_window(fs)
    delta = np.random.default_rng(0).normal(0.0, 2e-5, n)
    t = grid(fs, n)
    out = nz.simulate_stage6(CFG_UNITY, fs, n, T0, ADC8, nz.Impairments(jitter=nz.JitterSpec("deterministic", delta_s=delta)))
    assert np.all(np.diff(t + delta) > 0)
    assert np.array_equal(out.v_sampler_v, S6.simulate(CFG_UNITY, t + delta).output_v)
    assert np.max(np.abs(out.v_sampler_v - AMP * np.cos(2 * math.pi * F_B * (t + delta) + PHI))) <= X_TOL
    assert np.array_equal(out.x_v, S6.simulate(CFG_UNITY, t).output_v)
    assert np.array_equal(out.t_actual_s, t + delta) and np.array_equal(out.t_nominal_s, t)
    # first-order check against the closed-form derivative (Taylor bound with max|x''| = A w^2, + X_TOL)
    w = 2 * math.pi * F_B
    err = out.sampling_error_v
    xp = -AMP * w * np.sin(w * t + PHI)
    assert np.all(np.abs(err - delta * xp) <= 0.5 * delta ** 2 * AMP * w * w + X_TOL)


def test_aperture_on_stage6_matches_the_closed_form_sinc_and_reports_the_non_pointwise_status():
    fs, n, ta = 2100.0, 10, 2e-4
    out = nz.simulate_stage6(CFG_UNITY, fs, n, T0, ADC8, nz.Impairments(aperture=nz.ApertureSpec(ta, "centered", 8)))
    t = grid(fs, n)
    assert t[0] - ta / 2 >= 2.25e-3 and t[-1] + ta / 2 < S1_WIN                 # the whole window stays inside the pure-tone region
    sinc = math.sin(math.pi * F_B * ta) / (math.pi * F_B * ta)
    assert np.max(np.abs(out.v_sampler_v - AMP * sinc * np.cos(2 * math.pi * F_B * t + PHI))) <= X_TOL
    assert out.aperture_status.startswith("NOT_EVALUATED") and math.isnan(out.aperture_convergence_v)
    assert any("aperture convergence NOT_EVALUATED" in w for w in out.warnings)


def test_gain_offset_dither_transfer_on_stage6_equal_the_same_chain_on_the_ideal_samples():
    """Static impairments are memoryless: simulate_stage6 equals convert() of the ideal Stage 6 samples (same seeds)."""
    fs = 2100.0
    n = n_in_window(fs)
    cfg = adc.ADCConfig(8, 8.0)
    imp = nz.Impairments(gain_offset=nz.GainOffsetSpec(0.03, 0.02), dither=nz.DitherSpec("tpdf", 1.0, seed=5),
                         transfer=nz.transfer_random_dnl(cfg, 0.1, seed=6))
    mine = nz.simulate_stage6(CFG_UNITY, fs, n, T0, cfg, imp)
    x = S7.simulate(CFG_UNITY, fs, n, T0, cfg).channel("real").x_v
    ref = nz.convert(np.asarray(x), grid(fs, n), cfg, imp)
    assert np.array_equal(mine.codes, ref.codes) and np.array_equal(mine.level_v, ref.level_v)
    assert mine.active == ("gain_offset", "dither", "transfer")


def test_iq_common_clock_applies_one_jitter_realization_independent_clock_two():
    fs = 2100.0
    n = n_in_window(fs)
    t = grid(fs, n)
    jit = nz.JitterSpec("gaussian", 2e-5, seed=3)
    com = nz.simulate_stage6(CFG_IQ, fs, n, T0, ADC8, nz.Impairments(jitter=jit), clock="common")
    assert com.clock == "common" and np.array_equal(com.i.delta_s, com.q.delta_s) and np.array_equal(com.i.delta_s, jit.realize(n))
    ri = S6.simulate(CFG_IQ, t + com.i.delta_s)
    assert np.array_equal(com.i.v_sampler_v, ri.deterministic.i.output_v) and np.array_equal(com.q.v_sampler_v, ri.deterministic.q.output_v)
    ind = nz.simulate_stage6(CFG_IQ, fs, n, T0, ADC8, (nz.Impairments(jitter=nz.JitterSpec("gaussian", 2e-5, seed=3)),
                                                      nz.Impairments(jitter=nz.JitterSpec("gaussian", 2e-5, seed=4))), clock="independent")
    assert not np.array_equal(ind.i.delta_s, ind.q.delta_s)
    assert np.array_equal(ind.i.delta_s, jit.realize(n))
    rq = S6.simulate(CFG_IQ, t + ind.q.delta_s)
    assert np.array_equal(ind.q.v_sampler_v, rq.deterministic.q.output_v)
    # independent clock with an IDENTICAL EXPLICIT spec: the realizations coincide, and the record AND the warnings say so (not hidden)
    same = nz.simulate_stage6(CFG_IQ, fs, n, T0, ADC8, (nz.Impairments(jitter=jit), nz.Impairments(jitter=jit)), clock="independent")
    assert np.array_equal(same.i.delta_s, same.q.delta_s) and "IDENTICAL" in same.q.records["jitter"]["clock_note"]
    assert any("identical / perfectly correlated" in w for w in same.i.warnings + same.q.warnings)
    # ONE Impairments with clock='independent' (impairments_q=None, E7-R1): the Q seed is DERIVED, the realizations differ
    one = nz.simulate_stage6(CFG_IQ, fs, n, T0, ADC8, nz.Impairments(jitter=jit), clock="independent")
    assert np.array_equal(one.i.delta_s, jit.realize(n)) and not np.array_equal(one.i.delta_s, one.q.delta_s)
    assert np.array_equal(one.q.delta_s, nz.JitterSpec("gaussian", 2e-5, seed=nz.derive_q_seed(3)).realize(n))
    # ... and the same for the dither of ONE Impairments on the I/Q scene
    dth = nz.simulate_stage6(CFG_IQ, fs, n, T0, ADC8, nz.Impairments(dither=nz.DitherSpec("tpdf", 1.0, seed=11)))
    assert dth.i.records["dither"]["seed"] == 11 and dth.q.records["dither"]["seed"] == nz.derive_q_seed(11)
    assert not np.array_equal(dth.i.dither_v, dth.q.dither_v)
    # a different Q jitter with clock='common' is refused by name
    with pytest.raises(nz.ADCNonidealRefusal) as e:
        nz.simulate_stage6(CFG_IQ, fs, n, T0, ADC8, (nz.Impairments(jitter=jit), nz.Impairments(jitter=nz.JitterSpec("gaussian", 2e-5, seed=9))),
                           clock="common")
    assert e.value.parameter == "impairments_q.jitter"


def test_dsp_record_consumes_the_nominal_grid_and_refuses_the_perturbed_instants():
    fs = 2100.0
    n = n_in_window(fs)
    imp = nz.Impairments(jitter=nz.JitterSpec("gaussian", 3e-5, seed=1), dither=nz.DitherSpec("tpdf", 1.0, True, seed=2))
    out = nz.simulate_stage6(CFG_UNITY, fs, n, T0, ADC8, imp)
    rec = dr.from_adc_output(out.adc_output, fs, T0)
    assert np.array_equal(rec.samples, out.level_v)
    assert np.array_equal(dr.from_arrays(out.level_v, fs, T0, t_s=out.t_s).samples, out.level_v)
    with pytest.raises(dr.Stage8Refusal) as e:                         # the ACTUAL instants are not the uniform grid: DSP refuses them
        dr.from_adc_output(out.adc_output, fs, T0, t_s=out.t_actual_s)
    assert e.value.parameter == "t_s"
    iq = nz.simulate_stage6(CFG_IQ, fs, n, T0, ADC8, imp)
    rec_iq = dr.from_adc_output(iq.adc_pair, fs, T0)
    assert np.array_equal(rec_iq.samples, iq.z_level_v) and np.iscomplexobj(rec_iq.samples)


# ====================================================================================================== refusals
def test_stage6_refusals_name_the_parameter():
    fs = 2100.0
    n = n_in_window(fs)
    with pytest.raises(nz.ADCNonidealRefusal) as e:
        nz.simulate_stage6(CFG_UNITY, fs, 50, 0.0, ADC8)                       # t0 before the window: masked (non-finite) Stage 6 samples
    assert e.value.parameter == "analog" and "never interpolated" in str(e.value)
    with pytest.raises(nz.ADCNonidealRefusal) as e:
        nz.simulate_stage6(CFG_UNITY, fs, n, T0, (ADC8, ADC8))
    assert e.value.parameter == "adc_cfg"
    with pytest.raises(nz.ADCNonidealRefusal) as e:
        nz.simulate_stage6(CFG_UNITY, fs, n, T0, ADC8, (nz.Impairments(), nz.Impairments()))
    assert e.value.parameter == "impairments"
    with pytest.raises(nz.ADCNonidealRefusal) as e:
        nz.simulate_stage6(CFG_IQ, fs, n, T0, "adc")
    assert e.value.parameter == "adc_cfg"
    with pytest.raises(nz.ADCNonidealRefusal) as e:
        nz.simulate_stage6(CFG_IQ, fs, n, T0, ADC8, "imp")
    assert e.value.parameter == "impairments"
    for bad, param in ((0, "n"), (True, "n"), (1.5, "n")):
        with pytest.raises(nz.ADCNonidealRefusal) as e:
            nz.simulate_stage6(CFG_UNITY, fs, bad, T0, ADC8)
        assert e.value.parameter == param
    with pytest.raises(nz.ADCNonidealRefusal) as e:
        nz.simulate_stage6(CFG_UNITY, -fs, n, T0, ADC8)
    assert e.value.parameter == "fs"
    with pytest.raises(nz.ADCNonidealRefusal) as e:
        nz.simulate_stage6("cfg", fs, n, T0, ADC8)
    assert e.value.parameter == "cfg6"
    with pytest.raises(nz.ADCNonidealRefusal) as e:
        nz.Stage6Analog(CFG_UNITY, "i")
    assert e.value.parameter == "channel"
    with pytest.raises(nz.ADCNonidealRefusal) as e:
        nz.simulate_stage6(CFG_IQ, fs, n, T0, ADC8, clock="shared")
    assert e.value.parameter == "clock"
