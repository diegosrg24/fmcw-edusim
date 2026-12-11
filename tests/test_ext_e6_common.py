"""E6 -- shared fixtures and helpers of the IF-chain extension tests (also checks the fixtures themselves). SYNTHETIC.

Everything here is an EXAMPLE (scene, chain, filters, offsets); laboratory values are UNKNOWN; only the 0.2 Hz oscillation
frequency is the researcher's case. Oracles used by the other files are independent of fmcwsim/ext_if.py: scipy.signal (analog
filter designs, impulse, lsim, hilbert), scipy.integrate, scipy.fft, scipy.optimize, scipy.special, closed forms, and the
ACCEPTED 6.x modules (if_motion.propagate_extended, cw_harmonic_prediction, if_filter, if_cascade, if_iq) as the reference.
"""
import cmath
import math

import numpy as np
import scipy.signal as sps

import test_ext_e5_common as C5
from fmcwsim import ext_mixer as em
from fmcwsim import if_cascade as cas
from fmcwsim import if_filter as flt
from fmcwsim import motion_target as mt
from fmcwsim import waveform as wf

EPS = float(np.finfo(float).eps)
TWO_PI = 2.0 * math.pi
C0 = C5.C0

# ------------------------------------------------------------------------------------------------------- filters / chains
LP2 = flt.design("butterworth", 2, 1.0)                      # 1 Hz low-pass (lab oscillation band)
HP1 = flt.design("butterworth", 1, 0.05, kind="highpass")    # AC coupling, f_c = 0.05 Hz (tau = 3.18 s)
CH_LAB = cas.IFChain(hpf=HP1, lpf=LP2, gain_v=10.0)          # HPF -> G_v -> LPF
LP_FAST = flt.design("butterworth", 3, 100.0e3)              # for SFCW dwell tests (tau ~ 1.6 us)
LP_KHZ = flt.design("butterworth", 2, 5.0e3)                 # for the swept (kHz-beat) scenes
CH_KHZ = cas.IFChain(hpf=flt.design("butterworth", 1, 200.0, kind="highpass"), lpf=LP_KHZ, gain_v=100.0)

OFF_IQ = None


def scipy_tf(filt):
    """Independent analog design with scipy for the 6.1 filter `filt` (same family / order / cut-off / kind): (b, a)."""
    wc = TWO_PI * filt.fc_hz
    kind = "low" if filt.kind == "lowpass" else "high"
    if filt.family in ("butterworth", "rc"):
        return sps.butter(filt.order, wc, btype=kind, analog=True)
    if filt.family == "chebyshev1":
        return sps.cheby1(filt.order, filt.ripple_db, wc, btype=kind, analog=True)
    if filt.family == "bessel":
        return sps.bessel(filt.order, wc, btype=kind, analog=True, norm="mag" if filt.bessel_norm == "mag" else "delay")
    raise ValueError(filt.family)


def scipy_chain_tf(chain):
    """Polynomial product of the scipy designs of every section times the gain (independent of if_cascade)."""
    b, a = np.array([float(chain.gain_v)]), np.array([1.0])
    for _name, f in cas.sections(chain, "mixer"):
        bf, af = scipy_tf(f)
        b, a = np.polymul(b, bf), np.polymul(a, af)
    return b, a


# ------------------------------------------------------------------------------------------------------------ lab scene
def lab_result(iq=None, T=15.0, dt=0.025, phase_rad=0.8, reflection=0.7 * cmath.exp(0.9j), leakage=None, delays=None, noise=None,
               amplitude_m=3.0e-3, extra_targets=(), mixer=None, range_mean_m=1.5, A_in=1.0, **kw):
    case = mt.laboratory_oscillation_case(range_mean_m=range_mean_m, phase_rad=phase_rad, reflection=reflection, amplitude_m=amplitude_m)
    kwargs = dict(iq=iq, chain=C5.EX_CHAIN, mixer=mixer, extra_targets=extra_targets, A_in=A_in)
    if leakage is not None:
        kwargs["leakage"] = leakage
    if delays is not None:
        kwargs["delays"] = delays
    if noise is not None:
        kwargs["noise"] = noise
    kwargs.update(kw)
    cfg = em.laboratory_extended_config(case, **kwargs)
    return case, cfg, em.simulate(cfg, C5.lab_t(T, dt))


def test_fixtures_are_valid():
    case, cfg, r = lab_result()
    assert r.label == "SYNTHETIC" and r.if_v.shape == (600,) and np.all(np.isfinite(r.if_v))
    # the scipy oracle designs agree with the 6.1 designs (magnitude and phase at several frequencies): oracle validity
    f = np.array([0.01, 0.1, 0.5, 1.0, 3.0])
    for filt in (LP2, HP1, flt.design("chebyshev1", 3, 2.0, ripple_db=1.0), flt.design("bessel", 4, 2.0),
                 flt.design("bessel", 3, 2.0, bessel_norm="delay"), flt.design("butterworth", 2, 2.0, kind="highpass"),
                 flt.design("rc", 1, 2.0)):
        b, a = scipy_tf(filt)
        _, h = sps.freqs(b, a, worN=TWO_PI * f)
        got = flt.response(filt, f).h
        assert np.max(np.abs(h - got)) <= 1e-9 * np.max(np.abs(h)), (filt.family, filt.kind)
    b, a = scipy_chain_tf(CH_LAB)
    _, h = sps.freqs(b, a, worN=TWO_PI * f)
    assert np.max(np.abs(h - cas.chain_response(CH_LAB, f).h)) <= 1e-9 * np.max(np.abs(h))


# ------------------------------------------------------------------------------------------- scaled swept scenes (EXAMPLES)
# As the accepted Stage 6 tests: a "scaled" propagation speed c = 1000 m/s and the audio-range waveforms of waveform.example_scaled
# make the delays macroscopic (tau = 2 R / c ~ ms), so that beats are kHz-range and the FOH discretization of the accepted
# propagators is meaningful. NOT a physical radar configuration.
C_S = 1000.0
TAU_RX, TAU_LO = 0.25e-3, 0.1e-3
DT = 2.0 ** -17
T0 = 3.0 * 2.0 ** -24
MULT_S = C5.MIX_MULT
ANT_S = None


def scaled_antenna():
    from fmcwsim import receiver as rx
    return rx.ReceiveAntennaConfig(10.0, 1.0e3, "constant_aperture")


def scaled_waveform(kind):
    if kind in ("sawtooth", "triangle"):
        return wf.make_waveform(wf.example_scaled(kind))
    if kind == "cw":
        return wf.example_cw_scaled()
    if kind == "sfcw":
        return wf.example_sfcw_scaled(2.0e-3)
    raise ValueError(kind)


def scaled_cfg(kind, specs, iq=None, *, delays=True, leakage=None, mixer=None, model=None, **kw):
    from fmcwsim import mixer_delay as md
    from fmcwsim import mixer_leakage as ml
    from fmcwsim import motion_scene as ms
    sc = ms.MotionSceneConfig(scaled_waveform(kind), C5.TXC, C5.ANT, 0.3, tuple(specs), phase_model=model, c=C_S)
    return em.ExtendedMixerConfig(sc, scaled_antenna(), C5.MIX_MULT if mixer is None else mixer, chain=C5.EX_CHAIN, iq=iq,
                                  delays=md.DelayConfig(TAU_RX, TAU_LO) if delays else md.DelayConfig(),
                                  leakage=ml.LeakageConfig() if leakage is None else leakage, **kw)


def scaled_t(n, dt=DT / 4, t0=T0):
    return t0 + dt * np.arange(n)


MS_CV = [C5.MS(C5.CV(0.3, 0.2), 1.0, 1.0), C5.MS(C5.CV(1.0, -0.15), 0.6, 1.0)]       # two moving targets (EXAMPLE, scaled c)

