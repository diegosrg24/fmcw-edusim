"""PB3 -- shared scenes and oracles of the SFCW / FMCW oscillating-target tests (no test here except the fixture test). SYNTHETIC.

Everything here is an EXAMPLE (scene, ADC, chains); laboratory values are UNKNOWN; only the 0.2 Hz oscillation frequency is the researcher's case. Oracles are independent of
fmcwsim/dsp_sfcw_motion.py and of dsp_motion: closed forms (the exact retarded-time fixed point of a sinusoidal trajectory), scipy windows, numpy direct summation of the
step vector, the ACCEPTED Stage 5 module (constant-velocity SFCW scene) and the E5 mixer per-target phasors as the reference of the leakage terms. Ground truth (the
trajectories) enters only here, to BUILD the oracles and AFTER the estimates.

Scenes
  LAB SFCW (laboratory-like EXAMPLE band of waveform.example_sfcw_band_matched: f0 = 2.1475 GHz, df = 5.05 MHz, N = 100, synthetic bandwidth 505 MHz) with T_step = 0.5 ms
  (EXAMPLE: the sweep is 50 ms, 100 sweeps per period of the 0.2 Hz motion). ONE sample per dwell at u = T_step / 2 keeps 25 s = 5 periods within 50 000 samples (< 2^16): the
  case needs 5 periods of 5 s and the dwell sampling is the cheapest consistent with the dwell-selection rule (min_samples_per_dwell = 1). The RF carrier is never sampled: the E5
  difference channel (repetition-local time) gives the settled dwell values. Range cell c / (2 N df) = 0.297 m, unambiguous range 29.7 m.
  SCALED SFCW (c = 1000 m/s, f0 = 1 kHz, df = 500 Hz, N = 8, T_step = 2 ms: cell 0.125 m, unambiguous range 1 m, sweep 16 ms) where intra-sweep motion is large enough to be seen.
  LAB SAWTOOTH / TRIANGLE (waveform.example_lab_like: f0 = 2.1475 GHz, B = 505 MHz, T_c = 20 ms; the triangle has T_rep = 40 ms) sampled at f_s = 2 kHz after the E5 difference channel.
"""
import cmath
import functools
import math

import numpy as np
import scipy.signal.windows as sw

import test_ext_e5_common as C5
import test_ext_e9_common as K9
from fmcwsim import adc
from fmcwsim import adc_nonideal as an
from fmcwsim import dsp_sfcw as SF
from fmcwsim import ext_chain as ec
from fmcwsim import iq as iqm
from fmcwsim import motion_target as mt
from fmcwsim import waveform as wf

EPS = float(np.finfo(float).eps)
TWO_PI = 2.0 * math.pi
C0 = C5.C0

# ------------------------------------------------------------------------------------------------------------------ lab SFCW
LAB_F0, LAB_DF, LAB_N, LAB_T = 2.1475e9, 5.05e6, 100, 0.5e-3
LAB_W = wf.SteppedFrequencyWaveform(LAB_F0, LAB_DF, LAB_N, LAB_T)
LAB_SWEEP = LAB_N * LAB_T
LAB_CELL = C0 / (2.0 * LAB_N * LAB_DF)
LAB_NS = 50000                      # 25 s = 5.0 periods of 0.2 Hz (one sample per dwell)
LAB_T0 = LAB_T / 2.0                # u = T_step / 2 in every dwell
LAB_FS = 1.0 / LAB_T
LAB_ADC = adc.ADCConfig(12, 0.25)
FM = 0.2                            # the researcher's oscillation frequency [Hz]


def lab_plan(conv="coherent", rmax=6.0, waveform=LAB_W):
    return SF.SfcwPlan.from_waveform(waveform, phase_convention=conv, settle_s=1.0e-6, max_range_m=rmax, min_samples_per_dwell=1)


def osc_spec(r, x_r, f, phi, refl=0.7 * cmath.exp(0.9j), rcs=1.0):
    return mt.MotionTargetSpec(mt.SinusoidalTrajectory(r, x_r, f, phi, 0.0), refl, rcs)


def static_spec(r, refl=0.5 * cmath.exp(-0.4j), rcs=1.0):
    return mt.MotionTargetSpec(mt.StaticTrajectory(r), refl, rcs)


def retarded_time(range_fn, t, c=C0, n_iter=10):
    """The reflection instant t_r of the echo received at t: c (t - t_r) = R(t_r), by the fixed-point iteration t_r <- t - R(t_r) / c (a contraction with factor |v| / c < 1: the
    unique root). Independent of every fmcwsim module."""
    tr = np.array(t, dtype=float)
    for _ in range(n_iter):
        tr = np.asarray(t, dtype=float) - range_fn(tr) / c
    return tr


def sin_range(r_mean, x_r, f, phi, t_ref=0.0):
    return lambda t: r_mean + x_r * np.sin(TWO_PI * f * (np.asarray(t, dtype=float) - t_ref) + phi)


def truth_at(res_t, r_mean, x_r, f, phi, c=C0):
    """Mean-removed range of the reflection instants of the echoes received at the instants of the estimate (evaluation only, after the estimate)."""
    fn = sin_range(r_mean, x_r, f, phi)
    tr = retarded_time(fn, res_t, c)
    r = fn(tr)
    return r - np.mean(r)


def sfcw_scene(targets, waveform, model, a_in=None, iq=iqm.IQConfig(), scaled=False):
    """ExtendedMixerConfig of the SFCW scene. targets: MotionTargetSpec sequence."""
    if scaled:
        return K9.scaled_mix(waveform, list(targets), model=model, a_in=1.0e-3 if a_in is None else a_in, iq=iq)
    return C5.cfgx(waveform, list(targets), model, mixer=C5.MIX_MULT, iq=iq)


@functools.lru_cache(maxsize=None)
def lab_run(key, bits=12, vref=0.25, n=LAB_NS, conv="coherent", imp=None):
    """(run, targets) of the lab SFCW scene `key`: 'single' | 'static2' | 'osc2'. imp: None | 'impaired' | 'dither' (E7 impairments). The run keeps the E5 mixer result (simulation
    side: used by the ORACLES only); the estimators receive `run.record`."""
    t1 = osc_spec(1.5, 3.0e-3, FM, 0.8)
    if key == "single":
        specs = [t1]
    elif key == "static2":
        specs = [t1, static_spec(1.5 + 2.5 * LAB_CELL)]
    elif key == "osc2":
        specs = [t1, osc_spec(1.5 + 2.5 * LAB_CELL, 2.0e-3, 0.35, 0.3, refl=0.6 * cmath.exp(-0.7j))]
    else:
        raise KeyError(key)
    cfg_adc = adc.ADCConfig(bits, vref)
    ims = (None, None)
    if imp == "impaired":
        ims = (an.Impairments(gain_offset=an.GainOffsetSpec(0.02, 3.0e-3), dither=an.DitherSpec("tpdf", 1.0, False, 7), transfer=an.transfer_random_dnl(cfg_adc, 0.2, 11)),
               an.Impairments(gain_offset=an.GainOffsetSpec(-0.01, -2.0e-3), dither=an.DitherSpec("tpdf", 1.0, False, 8), transfer=an.transfer_random_dnl(cfg_adc, 0.2, 12)))
    elif imp == "dither":
        ims = (an.Impairments(dither=an.DitherSpec("tpdf", 1.0, False, 7)), an.Impairments(dither=an.DitherSpec("tpdf", 1.0, False, 9)))
    w = wf.SteppedFrequencyWaveform(LAB_F0, LAB_DF, LAB_N, LAB_T)
    sc = ec.Scenario(sfcw_scene(specs, w, conv), LAB_FS, n, LAB_T0, "b3_lab_sfcw", None, None, ec.ADCSpec(cfg_adc, impairments_i=ims[0], impairments_q=ims[1]), (), masked_policy="refuse")
    return ec.run(sc, with_truth=False), tuple(specs)


# ----------------------------------------------------------------------------------------------------------- numpy oracles
def np_window(name, n):
    """The periodic window of scipy (independent of fmcwsim.dsp_window): hann / hamming / blackman, or ones."""
    return np.ones(n) if name == "rectangular" else sw.get_window(name, n, fftbins=True)


def direct_bin(zk, m, M, name):
    """p[m] = sum_k w_k z_k exp(+j 2 pi k m / M) / sum w by DIRECT summation (the E8b convention, written out; not an FFT)."""
    n = zk.size
    w = np_window(name, n)
    k = np.arange(n)
    return complex(np.sum(w * zk * np.exp(2j * math.pi * k * m / M)) / np.sum(w))


def step_vector(plan, r_m, theta=0.0, amp=None):
    """z_k = a_k exp(-j 4 pi f_k R / c + j theta): the settled dwell value of a stationary point target (the E8b sign convention, derived there, tested on Stage 5)."""
    k = np.arange(plan.n_steps)
    fk = plan.f0_hz + k * plan.df_hz
    a = np.ones(plan.n_steps) if amp is None else np.asarray(amp, dtype=float)
    return a * np.exp(-4j * math.pi * fk * r_m / plan.c_mps + 1j * theta)


def centroid_np(name, n, a=None):
    w = np_window(name, n)
    if a is not None:
        w = w * np.asarray(a)
    return float(np.sum(np.arange(n) * w) / np.sum(w))


def wrap(x):
    return (np.asarray(x) + math.pi) % (2.0 * math.pi) - math.pi


def quant_phase_bound_m(delta, zmin, lam):
    """Worst-case displacement error of a bin value with a complex error |e| <= Delta / sqrt 2 (each channel <= Delta / 2) and |z| >= zmin (E9: the same argument): the phase error
    is at most asin(|e| / |z|), the displacement error (lambda / 4 pi) times it; the series is a difference of two such terms in the worst case (reference removal): factor 2."""
    return 2.0 * (lam / (4.0 * math.pi)) * math.asin(min(1.0, delta / math.sqrt(2.0) / zmin))


def test_fixtures_are_valid():
    assert abs(LAB_CELL - C0 / (2.0 * 100 * 5.05e6)) < 1e-15 and abs(LAB_CELL - 0.296875) < 1e-3          # c / (2 N df): the cell of the 505 MHz synthetic band
    assert abs(LAB_NS * LAB_T * FM - 5.0) < 1e-12                     # 5.0 periods
    assert LAB_NS < 2 ** 16
    p = lab_plan()
    assert p.min_samples_per_dwell == 1 and p.settle_s == 1e-6 and p.tau_max_s <= p.settle_s
    r, specs = lab_run("single", n=2000)
    assert r.record.is_iq and r.record.N == 2000 and abs(r.record.t_s[0] - LAB_T0) < 1e-18
    z = np.asarray(r.mixer.z_v)
    assert np.all(np.isfinite(z)) and np.max(np.abs(z)) < 0.25            # inside the ADC range
    rt = retarded_time(sin_range(1.5, 3e-3, FM, 0.8), np.array([1.0, 2.0]))
    # c (t - t_r) is a difference of two numbers of size t: its rounding is eps t c (DERIVED tolerance 4 eps t c = 5e-7 m at t = 2 s); R(t_r) itself is exact to v eps t
    assert np.all(np.abs(C0 * (np.array([1.0, 2.0]) - rt) - sin_range(1.5, 3e-3, FM, 0.8)(rt)) < 4.0 * EPS * 2.0 * C0)
    zk = step_vector(p, 1.5)
    assert abs(direct_bin(zk, 5, 100, "hann")) > 0.0
