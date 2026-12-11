"""E9 -- BACKWARD COMPATIBILITY, with its exact SCOPE: the extended path (ext_chain.run = E3b + E5 + E6 + E7 + E8) reproduces stage5.simulate, stage6.simulate (route 6.3),
stage7.simulate and stage8.process from the SAME inputs (`legacy_stage5_config` / `legacy_stage6_config` build the accepted configurations from the Scenario) for
STATIONARY targets (bitwise for the accepted rows), and Stage 5 bitwise also for constant-velocity targets. It does NOT claim reproduction of the accepted Stage 6.2b route for a real
sawtooth with CONSTANT-VELOCITY targets: there the two routes differ (measured peak 0.457 V on 33 V; the Stage 6 bound of about 21 V makes a "sum of declared bounds" criterion
vacuous) and the extended output is compared with the EXACT chain response instead (test_moving_target_real_sawtooth_*).

Tolerances: Stage 5: BITWISE (the E5 seam runs the accepted mixers). Stage 6 (stationary): two propagators of the same chain agree within the SUM of their declared bounds (DERIVED:
each is within its bound of the exact response). Stage 7: equal codes where the analog samples are bitwise equal (the ideal path of E7 is adc.quantize itself). Stage 8: the same
record gives the same map bitwise; the Stage 7 flags are NOT promoted into the E9 record (input_certified stays False: stated, not hidden).
"""
import dataclasses
import math

import numpy as np
import pytest
import scipy.signal as sps

import test_ext_e5_common as C5
import test_ext_e6_common as E6
import test_ext_e8c_common as C8
import test_ext_e9_common as K
from fmcwsim import adc
from fmcwsim import dsp_record as R
from fmcwsim import ext_chain as ec
from fmcwsim import if_cascade as cas
from fmcwsim import if_filter as flt
from fmcwsim import iq as iqm
from fmcwsim import motion_target as mt
from fmcwsim import stage5 as s5
from fmcwsim import stage6 as S6
from fmcwsim import stage7 as S7
from fmcwsim import stage8 as S8

SPAN = {"sawtooth": (6400, E6.DT / 4), "triangle": (6400, E6.DT / 4), "cw": (4000, E6.DT / 2), "sfcw": (8000, 2.0e-6)}
MODEL = {"sawtooth": "vco", "triangle": "vco", "cw": None, "sfcw": "coherent"}


@pytest.mark.parametrize("kind", ["cw", "sawtooth", "triangle", "sfcw"])
@pytest.mark.parametrize("iq", [None, C5.IQ_BAD], ids=["real", "iq"])
def test_stage5_is_reproduced_bitwise_through_ext_chain_run(kind, iq):
    n, dt = SPAN[kind]
    cfg = E6.scaled_cfg(kind, E6.MS_CV, iq=iq, model=MODEL[kind])
    sc = ec.Scenario(cfg, 1.0 / dt, n, E6.T0, "c5", None, None, None)
    r = ec.run(sc)
    ref = s5.simulate(ec.legacy_stage5_config(cfg), np.asarray(r.t_dense_s))
    if iq is None:
        assert np.array_equal(np.asarray(r.mixer.if_signal_v), np.asarray(ref.difference_v), equal_nan=True)
        assert np.array_equal(np.asarray(r.mixer.signal.difference_error_bound_v), np.asarray(ref.difference_error_bound_v), equal_nan=True)
        assert np.array_equal(np.asarray(r.mixer.doppler_frequency_hz), np.asarray(ref.signal.targets.doppler_frequency_hz), equal_nan=True)
    else:
        assert np.array_equal(np.asarray(r.mixer.z_signal_v), np.asarray(ref.complex_difference_v), equal_nan=True)
        assert np.array_equal(np.asarray(r.mixer.doppler_frequency_hz), np.asarray(ref.signal.targets.i_branch.doppler_frequency_hz), equal_nan=True)
    assert np.array_equal(np.asarray(r.mixer.t_s), np.asarray(ref.t_s)) and np.array_equal(np.asarray(r.mixer.uncertain), np.asarray(ref.uncertain))
    assert r.mixer.oscillating_indices == () and r.mixer.bound_status.startswith("numerical bounds are the accepted")


def test_stage6_real_multi_section_chain_agrees_within_the_two_declared_bounds():
    chain = cas.IFChain(hpf=flt.design("butterworth", 1, 100.0, kind="highpass"), lpf=flt.design("butterworth", 2, 1500.0), gain_v=2.0)
    stat = [C5.MS(C5.STATIC(0.3), 1.0, 1.0), C5.MS(C5.STATIC(0.12), 0.5, 1.0)]
    n, dt = SPAN["sawtooth"]
    cfg = E6.scaled_cfg("sawtooth", stat, iq=None, model="vco")
    sc = ec.Scenario(cfg, 1.0 / dt, n, E6.T0, "c6", None, ec.IFSpec(chain, output_tolerance_v=2.0), None)
    r = ec.run(sc)
    cfg6 = ec.legacy_stage6_config(sc)
    r6 = S6.simulate(cfg6, np.asarray(r.t_dense_s))
    y_ext = np.asarray(r.if_.outputs["real"].output_v)
    y_6 = np.asarray(r6.output_v)
    assert np.array_equal(np.isnan(y_ext), np.isnan(y_6))                                           # the same masked instants
    ok = np.isfinite(y_ext)
    b6 = np.asarray(r6.deterministic.output_error_bound_v)
    be = np.asarray(r.if_.outputs["real"].output_error_bound_v)
    diff = np.abs(y_ext[ok] - y_6[ok])
    assert np.all(diff <= (b6[ok] + be[ok]) * (1.0 + 1e-12) + 8 * K.EPS * np.abs(y_6[ok]))
    assert ok.sum() > 6000 and r.if_.bound_status == "DERIVED"
    # the two routes derive the same declared inputs: in fact the outputs are bitwise equal (the 6.3 real route is what E6 propagates)
    assert np.max(diff) <= 1e-9 * np.max(np.abs(y_6[ok]))


@pytest.fixture(scope="module")
def iq_stationary():
    """Stationary I/Q sawtooth, unity chain, ideal 12-bit ADC: accepted Stage 5-7 route AND the extended route, same inputs (E8c stage7_stationary scene)."""
    mix = K.scaled_mix(K.SAW, [mt.MotionTargetSpec(mt.StaticTrajectory(1.0), 1.0, 1.0)], iq=iqm.IQConfig(), a_in=0.3, model=None)
    adc_cfg = adc.ADCConfig(12, 8.0)
    n = 40 * 98
    p = dict(t_rep_s=K.SAW.T_rep, t_keep_start_s=2.0625e-3, t_keep_stop_s=10.0e-3, slope_hz_per_s=K.S_SAW, c_mps=K.CS, wavelength_m=0.2857, n_fft_range=256, n_peaks=3)
    sc = ec.Scenario(mix, K.FS_IF, n, 0.0, "c7", None, ec.IFSpec(cas.IFChain(), output_tolerance_v=0.05), ec.ADCSpec(adc_cfg),
                     (ec.DSPStep("rd", "range_doppler", p),), masked_policy="placeholder_zero")
    r = ec.run(sc)
    cfg6 = ec.legacy_stage6_config(sc)
    r7 = S7.simulate(cfg6, K.FS_IF, n, 0.0, adc_cfg, masked_policy="flag", declared_fb_max_hz=900.0)
    return sc, r, r7, p


def test_stage6_and_stage7_iq_route_reproduce_the_extended_analog_and_codes(iq_stationary):
    sc, r, r7, p = iq_stationary
    for bk, ch7 in (("I", r7.stage6.deterministic.i), ("Q", r7.stage6.deterministic.q)):
        y_e = np.asarray(r.if_.outputs[bk].output_v)
        y_6 = np.asarray(ch7.output_v)
        assert np.array_equal(np.isnan(y_e), np.isnan(y_6))
        ok = np.isfinite(y_e)
        bound = np.asarray(ch7.output_error_bound_v)[ok] + np.asarray(r.if_.outputs[bk].output_error_bound_v)[ok]
        assert np.all(np.abs(y_e[ok] - y_6[ok]) <= bound * (1.0 + 1e-12) + 8 * K.EPS * np.abs(y_6[ok]))
    # codes: Stage 7 'flag' puts code 0 at the masked instants; E9 'placeholder_zero' does the same (explicit); the valid samples quantize the same analog values
    ci, cq = r7.channel("i"), r7.channel("q")
    assert np.array_equal(np.asarray(r.adc.i.codes), np.asarray(ci.codes))
    assert np.array_equal(np.asarray(r.adc.q.codes), np.asarray(cq.codes))
    v = np.asarray(ci.valid)
    assert np.array_equal(np.asarray(r.record.samples)[v], (np.asarray(ci.level_v) + 1j * np.asarray(cq.level_v))[v]) and np.all(np.asarray(r.record.samples)[~v] == 0.0)
    assert np.array_equal(np.asarray(r.masked_indices), np.flatnonzero(~ci.valid))


def test_stage8_map_of_the_extended_record_equals_stage8_of_the_stage7_result_and_flags_are_not_promoted(iq_stationary):
    sc, r, r7, p = iq_stationary
    ext = r.dsp["rd"].results["stage8"]
    leg = S8.process(r7, **p)
    assert np.array_equal(np.asarray(ext.rdmap.values), np.asarray(leg.rdmap.values))                     # the SAME complex map, bitwise
    assert np.array_equal(np.asarray(ext.rdmap.range_m), np.asarray(leg.rdmap.range_m)) and np.array_equal(np.asarray(ext.rdmap.velocity_mps), np.asarray(leg.rdmap.velocity_mps))
    assert [(q.row, q.col, q.range_m, q.velocity_mps) for q in ext.peaks] == [(q.row, q.col, q.range_m, q.velocity_mps) for q in leg.peaks]
    # the accepted Stage 7 route is CERTIFIED (Nyquist satisfied, bound known); the E9 record is built from ADC output and says it is NOT (never promoted)
    assert leg.input_certified is True and ext.input_certified is False
    assert r.record.input_certified is False and r.certified is False
    # the range-Doppler peak: the stationary target at 1.0 m, zero Doppler (same in both)
    best = max(ext.peaks, key=lambda q: q.amplitude_v)
    assert abs(abs(best.range_m) - 1.0) <= 0.5 * K.CS / (2.0 * K.S_SAW) * K.FS_IF / 256 + 1e-12 and abs(best.velocity_mps) <= 1e-9


def test_extended_path_supports_iq_constant_velocity_where_the_accepted_stage6_refuses():
    cfg = E6.scaled_cfg("sawtooth", E6.MS_CV, iq=C5.IQ_BAD, model="vco")
    n, dt = SPAN["sawtooth"]
    chain = cas.IFChain(lpf=flt.design("butterworth", 2, 1500.0))
    sc = ec.Scenario(cfg, 1.0 / dt, n, E6.T0, "x", None, ec.IFSpec(chain, output_tolerance_v=0.5), None)
    with pytest.raises(ec.ExtChainRefusal) as ex:
        ec.legacy_stage6_config(sc)
    assert ex.value.parameter == "stage6" and "I/Q" in str(ex.value)
    r = ec.run(sc)                                                                                    # the extended route runs it (E5 + E6, validated against Stage 5 above)
    assert r.if_.architecture == "iq" and r.if_.bound_status == "DERIVED" and np.any(np.isfinite(r.if_.outputs["I"].output_v))

def test_moving_target_real_sawtooth_extended_output_equals_the_exact_chain_response_not_the_stage6_2b_bound():
    # E9-R6: constant-velocity targets on a real sawtooth through a single 3rd-order Butterworth low-pass. The reference is an INDEPENDENT exact response: scipy.signal.lsim of
    # scipy's own analog design to the first-order-hold input (the E5 samples). lsim smears each DECLARED input discontinuity (chirp start / echo arrival / ramp end) over one
    # sample interval dt, the extended route treats it as a jump: the comparison is made only where that smear has decayed, with a horizon DERIVED from the design's own poles.
    n, dt = 6400, E6.DT / 4
    chain = cas.IFChain(lpf=flt.design("butterworth", 3, 1200.0))
    cfg = E6.scaled_cfg("sawtooth", E6.MS_CV, iq=None, model="vco")
    sc = ec.Scenario(cfg, 1.0 / dt, n, E6.T0, "mv", None, ec.IFSpec(chain, output_tolerance_v=2.0), None)
    r = ec.run(sc)
    t = np.asarray(r.t_dense_s)
    u = np.asarray(r.mixer.if_signal_v, dtype=float)
    assert np.all(np.isfinite(u))                                                       # no masked instant in this record (t0 is off every boundary)
    b, a = sps.butter(3, 2.0 * np.pi * 1200.0, analog=True)
    _, y_ref, _ = sps.lsim((b, a), u, t - t[0], interp=True)
    y = np.asarray(r.if_.outputs["real"].output_v)
    be = np.asarray(r.if_.outputs["real"].output_error_bound_v)
    peak = float(np.max(np.abs(y)))
    # DERIVED horizon: h(t) = sum r_i e^{p_i t} (scipy.signal.residue), |h(t)| <= c_h e^{-sigma t}; the lsim input differs from the jump input by dy <= J_sup on one interval dt, so
    # after a boundary b the two responses differ by <= J_sup dt c_h e^{-sigma (t - b - dt)}; this is <= eps_h for t - b >= T_h
    res, poles, _ = sps.residue(b, a)
    c_h, sigma = float(np.sum(np.abs(res))), -float(np.max(poles.real))
    j_sup = 2.0 * float(np.max(np.abs(u)))
    eps_h = 1.0e-8 * peak
    t_h = dt + math.log(j_sup * dt * c_h / eps_h) / sigma
    bounds = np.concatenate(([t[0]], np.asarray(r.if_.declared["real"].boundaries, dtype=float)))          # the record start is a boundary too (both start at rest)
    ok = np.isfinite(y)
    for bb in bounds:
        ok &= ~((t >= bb) & (t < bb + t_h))
    assert ok.sum() > 1000 and np.isfinite(be[ok]).all()
    err = np.abs(y[ok] - y_ref[ok])
    # (1) DERIVED: both are exact first-order-hold responses of the same samples: they differ by the smear tail <= eps_h plus rounding of two propagations (<= 1e3 eps peak)
    assert float(np.max(err)) <= eps_h + 1.0e3 * K.EPS * peak, (float(np.max(err)), eps_h)
    # (2) DERIVED coverage: the declared E6 bound (distance to the exact CONTINUOUS response) encloses it a fortiori
    assert np.all(err <= be[ok])
    # (3) EMPIRICAL (tight; observed 2.5e-12 V on a 35 V peak): rounding-level agreement
    assert float(np.max(err)) <= 1.0e-10
    assert peak > 20.0 and float(np.max(be[ok])) < 0.05                               # the signal is large and the declared bound small: the comparison is informative