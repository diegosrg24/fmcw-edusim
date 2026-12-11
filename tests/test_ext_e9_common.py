"""E9 -- shared fixtures and oracles of the integration tests (also checks the fixtures themselves). SYNTHETIC.

Everything here is an EXAMPLE (scene, chains, ADC, noise); laboratory values are UNKNOWN; only the 0.2 Hz oscillation frequency is the researcher's case.
Oracles are independent of fmcwsim/ext_chain.py: closed forms, scipy.special.jv / scipy.signal (the chain transfer function from scipy's OWN analog designs,
test_ext_e6_common), numpy least squares, scipy window DTFTs, the radar range equation written out, and the ACCEPTED Stage 5 / 6 / 7 / 8 modules as the
reference of the limiting cases. Ground truth (the trajectories) enters only here, to BUILD the oracles and AFTER the estimates.
"""
import cmath
import math

import numpy as np
import scipy.signal as sps
import scipy.special as spsp

import test_ext_e5_common as C5
import test_ext_e6_common as E6
import test_ext_e8c_common as C8
from fmcwsim import adc
from fmcwsim import adc_nonideal as an
from fmcwsim import ext_chain as ec
from fmcwsim import ext_mixer as em
from fmcwsim import if_cascade as cas
from fmcwsim import if_filter as flt
from fmcwsim import iq as iqm
from fmcwsim import mixer_delay as md
from fmcwsim import motion_scene as ms
from fmcwsim import motion_target as mt
from fmcwsim import waveform as wf

EPS = float(np.finfo(float).eps)
TWO_PI = 2.0 * math.pi
C0 = C5.C0

# ------------------------------------------------------------------------------------------------ laboratory class (CW, I/Q baseband)
PHI_M = 0.8
LAB = mt.laboratory_oscillation_case(range_mean_m=1.5, phase_rad=PHI_M, reflection=0.7 * cmath.exp(0.9j), amplitude_m=3.0e-3)
F_M = LAB.frequency_hz
LAM = LAB.wavelength_m
BETA = LAB.phase_excursion_rad
X_R = LAB.amplitude_m
LP1 = cas.IFChain(lpf=flt.design("butterworth", 2, 1.0))                                                       # DC-coupled, 1 Hz low-pass
CH_AC = cas.IFChain(hpf=flt.design("butterworth", 1, 0.05, kind="highpass"), lpf=flt.design("butterworth", 2, 1.0), gain_v=100.0)   # AC coupling + LPF
HPF_ONLY = cas.IFChain(hpf=flt.design("butterworth", 1, 0.05, kind="highpass"))
ADC_DC = adc.ADCConfig(12, 0.0125)          # Delta = 2 V_ref / 2^12 = 6.1 uV; the DC-coupled signal peaks at ~0.01 V
ADC_AC = adc.ADCConfig(12, 0.5)             # AC chain with G_v = 100: peak ~0.3 V
NOISE_E2 = 4.0e-9                           # additive one-sided density e^2 [V^2/Hz] per branch over [0, 10 Hz] (EXAMPLE)
NOISE_BAND = 10.0


def noise_ins(seed, e2=NOISE_E2):
    return em.NoiseInsertion("envelope", seed, additive_density_v2_hz=e2, additive_band_hz=NOISE_BAND)


def lab(if_spec=None, adc_spec=None, dsp=(), noise=None, n_periods=5.0, fs=40.0, name="lab", t0=0.0, **kw):
    """The laboratory scene as an E9 Scenario (receiver chain C5.EX_CHAIN, ideal I/Q unless iq=None is passed)."""
    kw.setdefault("iq", C5.IQ_IDEAL)
    sc = ec.laboratory_scenario(LAB, n_periods=n_periods, fs_hz=fs, if_spec=if_spec, adc=adc_spec, dsp=dsp, noise=noise, chain=C5.EX_CHAIN, name=name, **kw)
    import dataclasses
    return dataclasses.replace(sc, t0_s=t0) if t0 else sc


def ifs(chain, tol=1.0e-3, **kw):
    return ec.IFSpec(chain, output_tolerance_v=tol, initial_state="periodic", period_s=1.0 / F_M, **kw)


def chain_h(chain, f_hz):
    """H(j 2 pi f) of a chain from scipy's OWN analog designs (independent of ext_if / if_cascade), for f of either sign."""
    b, a = E6.scipy_chain_tf(chain)
    f = np.atleast_1d(np.asarray(f_hz, dtype=float))
    _, h = sps.freqs(b, a, worN=TWO_PI * np.abs(f))
    return np.where(f >= 0.0, h, np.conj(h))


def ja_lines(a, beta, f_m, phi, chain=None, n_max=14):
    """Lines of z = a exp(-j beta sin(2 pi f_m t + phi)) = a sum_n (-1)^n J_n(beta) exp(j n phi) exp(j 2 pi n f_m t) after the chain (n = -n_max ... n_max)."""
    n = np.arange(-n_max, n_max + 1)
    c = a * ((-1.0) ** n) * spsp.jv(n, beta) * np.exp(1j * n * phi)
    if chain is not None:
        c = c * chain_h(chain, n * f_m)
    return n, c


def ja_record(t, a, beta, f_m, phi, chain=None, n_max=14):
    n, c = ja_lines(a, beta, f_m, phi, chain, n_max)
    return np.exp(1j * TWO_PI * f_m * np.outer(t, n)) @ c


def x_from_z(z, lam=LAM):
    """The estimator chain written out independently: x = -(lambda / 4 pi)(unwrap(arg z) - mean)."""
    p = np.unwrap(np.angle(z))
    return -(lam / (4.0 * math.pi)) * (p - np.mean(p))


def ls_sinusoid(x, t, f, t_ref=0.0):
    """Independent 4-parameter least squares of x ~ A sin(2 pi f (t - t_ref) + phi) + c at a KNOWN f: (A, phi, c)."""
    th = TWO_PI * f * (t - t_ref)
    g = np.column_stack([np.sin(th), np.cos(th), np.ones_like(t)])
    (s, c_, k), *_ = np.linalg.lstsq(g, x, rcond=None)
    return float(math.hypot(s, c_)), float(math.atan2(c_, s)), float(k)


def crb_f(sigma, amp, n, fs):
    """CRB-type std [Hz] of the frequency of a real sinusoid (amplitude amp) in white Gaussian noise (std sigma), n samples at fs: var(omega) >= 24 sigma^2 / (A^2 n (n^2 - 1))
    in rad / sample (the standard single-tone result, MODEL; the E8c tests pin the same Fisher matrix by finite differences)."""
    return fs / (2.0 * math.pi) * math.sqrt(24.0 * sigma ** 2 / (amp ** 2 * n * (n ** 2 - 1.0)))


def quant_vec_bound(delta):
    """|e| <= Delta / sqrt(2) for the I/Q pair (each channel error <= Delta / 2 inside the no-overload range)."""
    return delta / math.sqrt(2.0)


def a_of(run_):
    """The complex amplitude a of z = a exp(-j beta sin(.)) in the noise-free analog E5 channel (simulation side; used by the ORACLE only)."""
    t = np.asarray(run_.t_dense_s)
    z = np.asarray(run_.mixer.z_signal_v)
    return complex(np.mean(z * np.exp(1j * BETA * np.sin(TWO_PI * F_M * t + PHI_M))))


# -------------------------------------------------------------------------------------------------- scaled swept scenes (c = 1000 m/s)
SAW = C8.SAW
TRI = C8.TRI
CS = C8.C_S
FS_IF = C8.FS_IF
S_SAW = SAW.cfg.B / SAW.cfg.Tc
S_TRI = TRI.cfg.B / TRI.cfg.Tc
KEEP = (2.5e-3, 10.0e-3)
A_IN_S = 0.01                   # scene input amplitude: the scaled echoes peak at ~1 V
ADC_S = adc.ADCConfig(12, 2.0)


def scaled_mix(w, specs, iq=iqm.IQConfig(), a_in=A_IN_S, mixer=None, delays=None, model="vco", chain=None, **kw):
    sc = ms.MotionSceneConfig(w, C8.TXC, C8.ANT, a_in, tuple(specs), "exact", model, 0.0, CS)
    return em.ExtendedMixerConfig(sc, C8.ANT_SA, C8.MULT if mixer is None else mixer, chain=C8.EX_CHAIN if chain is None else chain, iq=iq,
                                  delays=delays, **kw)


def osc_spec(r_mean=0.9, x_r=0.03, f_m=2.0, phi=0.9, refl=1.0):
    return mt.MotionTargetSpec(mt.SinusoidalTrajectory(r_mean, x_r, f_m, phi, 0.0), refl, 1.0)


def test_fixtures_are_valid():
    assert abs(F_M - 0.2) < 1e-15 and abs(BETA - 4 * math.pi * X_R / LAM) < 1e-15
    z = ja_record(np.array([0.0, 0.1]), 1.0 + 0j, BETA, F_M, PHI_M)
    ref = np.exp(-1j * BETA * np.sin(TWO_PI * F_M * np.array([0.0, 0.1]) + PHI_M))
    assert np.max(np.abs(z - ref)) < 1e-15                                          # Jacobi-Anger truncation at n_max = 14 is exact to rounding
    h = chain_h(HPF_ONLY, [F_M, -F_M])                                              # closed form of the first-order high-pass: j f / (j f + fc)
    want = 1j * F_M / (1j * F_M + 0.05)
    assert abs(h[0] - want) < 1e-14 and abs(h[1] - np.conj(want)) < 1e-14
    r = ec.run(lab(ifs(LP1), ec.ADCSpec(ADC_DC)))
    assert r.label == "SYNTHETIC" and r.record.is_iq and r.record.N == 1000 and abs(r.record.T_obs - 25.0) < 1e-12

