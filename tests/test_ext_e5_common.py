"""E5 -- shared fixtures and helpers of the extended-mixer tests (also checks the fixtures themselves). SYNTHETIC.

Everything here is an EXAMPLE (scene, chain, mixer, noise block); laboratory values are UNKNOWN. Oracles used by the other
files are independent of fmcwsim/ext_mixer.py: closed forms, scipy.fft / scipy.signal / scipy.optimize / scipy.stats, direct
summation, and the ACCEPTED Stage 5 modules (stage5.simulate, mixer_noise) as the reference of the limiting cases.
"""
import cmath
import dataclasses
import math

import numpy as np

from fmcwsim import antenna as an
from fmcwsim import ext_mixer as em
from fmcwsim import iq as iqm
from fmcwsim import mixer as mx
from fmcwsim import mixer_delay as md
from fmcwsim import mixer_leakage as ml
from fmcwsim import motion_scene as ms
from fmcwsim import motion_target as mt
from fmcwsim import receiver as rx
from fmcwsim import rx_chain as rc
from fmcwsim import rx_noise as rn
from fmcwsim import stage4 as s4
from fmcwsim import stage5 as s5
from fmcwsim import target as tg
from fmcwsim import transmitter as tx
from fmcwsim import waveform as wf

EPS = float(np.finfo(float).eps)
C0 = tg.C0
TWO_PI = 2.0 * math.pi
TXC = tx.TxConfig(gain_db=13.0, phase_rad=0.7, R_load=50.0)
ANT = an.AntennaConfig(20.0, 0.8)
A_IN = 0.3
F0 = 2.4e9
CW = wf.CWWaveform(F0)
SAW = wf.make_waveform(wf.example_lab_like())
SFCW = wf.example_sfcw_band_matched()
MS = mt.MotionTargetSpec
STATIC, CV, OSC = mt.StaticTrajectory, mt.ConstantVelocityTrajectory, mt.SinusoidalTrajectory
CHAIN_PHASE = math.pi / 3
EX_CHAIN = rc.ReceiverChainConfig(50.0, (rc.RxStage.from_db("LNA", 20.0), rc.RxStage.from_db("cable", -3.0),
                                         rc.RxStage("phase stage", 1.0, insertion_phase_rad=CHAIN_PHASE)))
MIX_CG = mx.example_conversion_gain_mixer()
MIX_CG_TH = mx.MixerConfig("conversion_gain", conversion_gain_db=-6.0, if_impedance_ohm=50.0, lo_phase_rad=0.3)
MIX_MULT = mx.MixerConfig("multiplier", k_m_per_v=2.0, lo_amplitude_v=0.5, lo_phase_rad=0.3)       # g = 0.5
IQ_IDEAL = iqm.IQConfig()
IQ_BAD = iqm.IQConfig(0.1, 0.3, 1.0e-4, -2.0e-4)


def rx_ant(f_ref=F0, **kw):
    return rx.ReceiveAntennaConfig(gain=10.0, f_ref_hz=f_ref, aperture_size_m=0.22, **kw)


def scene(w, targets, model=None, **kw):
    return ms.MotionSceneConfig(w, TXC, ANT, A_IN, tuple(targets), phase_model=model, **kw)


def cfgx(w, targets, model=None, *, mixer=MIX_CG, antenna=None, chain=EX_CHAIN, scene_kw=None, **kw):
    return em.ExtendedMixerConfig(scene(w, targets, model, **(scene_kw or {})), rx_ant() if antenna is None else antenna,
                                  mixer, chain=chain, **kw)


def noise_cfg(bw=1000.0, fc=F0, nf_db=2.0):
    return rn.NoiseConfig(noise_bandwidth_hz=bw, antenna_temperature_k=290.0, passband_center_hz=fc,
                          stage_noise=(rn.StageNoise.active_nf("LNA", nf_db), rn.StageNoise.passive("cable", 290.0),
                                       rn.StageNoise.passive("phase stage", 290.0)))


CV_SPECS = [MS(CV(8.0, 0.5), 1.0, 1.0), MS(STATIC(10.0), cmath.exp(0.3j) * 0.8, 1.0), MS(CV(9.0, -0.3, 0.2), 0.6, 2.0)]
OSC_SPECS = [MS(OSC(10.0, 0.02, 0.2, 0.4), 0.7 * cmath.exp(1j), 2.0), MS(STATIC(11.0), 0.4 * cmath.exp(-2j), 0.5),
             MS(CV(8.0, 0.5), 1.0, 1.0), MS(OSC(9.0, 0.003, 0.2, 1.0, 0.5), 0.9, 1.0)]


def same(a, b, path=""):
    """Deep equality of result objects: arrays (NaN positions equal), floats (NaN), dicts, dataclasses."""
    if isinstance(a, np.ndarray):
        assert isinstance(b, np.ndarray) and a.shape == b.shape and np.array_equal(a, b, equal_nan=True), path
    elif isinstance(a, float) and math.isnan(a):
        assert isinstance(b, float) and math.isnan(b), path
    elif isinstance(a, dict):
        assert a.keys() == b.keys(), path
        for k in a:
            same(a[k], b[k], path + "." + str(k))
    elif dataclasses.is_dataclass(a) and not isinstance(a, type):
        for f in dataclasses.fields(a):
            if f.name in ("provenance", "stage3", "config", "scene"):
                continue
            same(getattr(a, f.name), getattr(b, f.name), path + "." + f.name)
    else:
        assert a == b, path


def eq(a, b):
    return np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True)


def lab_t(T=15.0, dt=0.025):
    return np.arange(0.0, T, dt)


def uniform_t(n, fs, t0=0.0):
    return t0 + np.arange(n) / fs


def test_fixtures_are_valid():
    c = cfgx(CW, OSC_SPECS)
    assert c.scene.oscillating_indices == (0, 3) and c.architecture == "real"
    r = em.simulate(c, np.array([0.0031, 0.0123]))
    assert r.label == "SYNTHETIC" and r.if_v.shape == (2,) and np.all(np.isfinite(r.if_v))
    assert abs(CHAIN_PHASE - EX_CHAIN.total_insertion_phase_rad) < 1e-15
    g = r.voltage_conversion
    assert g == pytest_approx_g(MIX_CG, r.stage4.output_impedance_ohm)


def pytest_approx_g(mixer, R_RF):
    """g of the conversion-gain model from the CONFIG alone (independent of ext_mixer): sqrt(G_c R_IF / R_RF)."""
    return math.sqrt(10.0 ** (mixer.conversion_gain_db / 10.0) * mixer.if_impedance_ohm / R_RF)
