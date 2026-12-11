"""E8c shared scenes and oracle helpers (no test here). SYNTHETIC EXAMPLE scenes; no hardware statement.

Oracles used by the E8c tests, none sharing code with fmcwsim.dsp_motion:
  analytic phase-modulated I/Q:  z(t) = a exp(j(psi0 - 4 pi d(t) / lambda)) + D,  d(t) = x_r sin(2 pi f_m (t - t_ref) + phi_m)  (numpy only);
  Bessel functions:              mpmath.besselj (40 digits);
  CRB of a real sinusoid + constant: the Fisher matrix built from CENTRAL FINITE DIFFERENCES of the model (not the analytic derivatives of dsp_tone);
  Stage 5 CW / FMCW records of constant-velocity targets (accepted modules), E3b scenes (oscillating targets through the accepted Stage 3.6 machinery).
Ground truth (positions, velocities, the trajectory) is used only here, to BUILD the records and, in the tests, AFTER the estimate.
"""
import math

import mpmath as mp
import numpy as np

from fmcwsim import antenna as an
from fmcwsim import iq as iqm
from fmcwsim import mixer as mx
from fmcwsim import receiver as rx
from fmcwsim import rx_chain as rc
from fmcwsim import stage3 as s3
from fmcwsim import stage4 as s4
from fmcwsim import transmitter as tx
from fmcwsim import waveform as wf

mp.mp.dps = 40
EPS = float(np.finfo(float).eps)
TWO_PI = 2.0 * math.pi
C_LIGHT = 299792458.0
LAM_LAB = C_LIGHT / 2.4e9                      # 0.12491352... m, the EXAMPLE laboratory carrier (2.4 GHz)
C_S = 1000.0                                   # scaled propagation speed of the educational scenes

TXC = tx.TxConfig(gain_db=13.0, phase_rad=0.7, R_load=50.0)
ANT = an.AntennaConfig(20.0, 0.8)
EX_CHAIN = rc.ReceiverChainConfig(50.0, (rc.RxStage.from_db("LNA", 20.0), rc.RxStage.from_db("cable", -3.0),
                                         rc.RxStage("1:4 transformer", 1.0, r_out_ohm=200.0),
                                         rc.RxStage("phase stage", 1.0, insertion_phase_rad=math.pi / 3)))
ANT_SA = rx.ReceiveAntennaConfig(10.0, 1.0e3, "constant_aperture")
MULT = mx.MixerConfig("multiplier", k_m_per_v=2.0, lo_amplitude_v=0.5)
CW_S = wf.example_cw_scaled()                  # 1 kHz carrier: lambda = c / f0 = 1 m for c = 1000 m/s
SAW = wf.make_waveform(wf.example_scaled("sawtooth"))
TRI = wf.make_waveform(wf.example_scaled("triangle"))
FS_IF = 8000.0
MS_SAW = 98                                    # f_s T_rep samples of a sawtooth repetition
MS_TRI = 160


def osc(t, x_r, f_m, phi_m=0.0, t_ref=0.0):
    """d(t) = x_r sin(2 pi f_m (t - t_ref) + phi_m) (m)."""
    return x_r * np.sin(TWO_PI * f_m * (np.asarray(t) - t_ref) + phi_m)


def iq_from_displacement(d, lam, amp=1.0, psi0=0.0, dc=0.0):
    """z = amp exp(j(psi0 - 4 pi d / lambda)) + dc: the project's echo phase -4 pi R / lambda (complex, noise-free)."""
    return amp * np.exp(1j * (psi0 - 4.0 * math.pi * np.asarray(d) / lam)) + dc


def add_noise(z, sigma_total, rng):
    """Circular complex white Gaussian noise of TOTAL variance sigma_total^2 (I and Q variances added)."""
    n = z.size
    s = sigma_total / math.sqrt(2.0)
    return z + s * (rng.standard_normal(n) + 1j * rng.standard_normal(n))


def jn(n, x):
    return float(mp.besselj(n, x))


def fisher_inv_fd(a, var, fs, n, f, theta, fit_dc):
    """Inverse Fisher matrix of (A, theta, f[, c]) of x[k] = A cos(2 pi f k / fs + theta) + c in white Gaussian noise of variance var, with the model
    Jacobian from CENTRAL FINITE DIFFERENCES (independent of the analytic derivatives of dsp_tone.crb_frequency_exact)."""
    k = np.arange(n, dtype=float)

    def model(p):
        out = p[0] * np.cos(TWO_PI * p[2] * k / fs + p[1])
        return out + p[3] if fit_dc else out

    p0 = np.array([a, theta, f, 0.0][:4 if fit_dc else 3])
    steps = np.array([1e-6 * a, 1e-6, 1e-6 * f, 1e-6 * a][:p0.size])
    jac = []
    for i in range(p0.size):
        dp = np.zeros_like(p0)
        dp[i] = steps[i]
        jac.append((model(p0 + dp) - model(p0 - dp)) / (2.0 * steps[i]))
    g = np.vstack(jac)
    return np.linalg.inv(g @ g.T / var)


# ------------------------------------------------------------------------------------------ Stage 5 CW scene (accepted modules)
def stage5_cw(v, n=400, fs=20.0, r_ref=1.0):
    """Stage 5 I/Q mixer output (complex_difference_v) of the scaled CW (f0 = 1 kHz, c = 1000 m/s, lambda = 1 m) and ONE constant-velocity target
    (R = r_ref + v t, v > 0 receding) at t = k / fs (an ideal quadrature mixer with a unity IQ configuration). Returns (z, t)."""
    cfg = s4.Stage4Config(stage3=s3.Stage3Config(CW_S, TXC, ANT, 0.3, (s3.TargetSpec(r_ref, v),), c=C_S, delay_model="exact"), antenna=ANT_SA,
                          chain=EX_CHAIN, noise=None)
    t = np.arange(n) / fs
    r4 = s4.simulate(cfg, t)
    z = np.asarray(iqm.mix_iq(r4, MULT, iqm.IQConfig(), total_output_strict=True).complex_difference_v)
    assert np.all(np.isfinite(z))
    return z, t


def stage5_fmcw(waveform, ms, v, nrep, r_ref=0.9, iq=True):
    """Stage 5 output at every instant of nrep repetitions of a scaled FMCW waveform (constant-velocity target, c = 1000 m/s), as a plain array;
    non-finite (masked) instants are replaced by 0.0 only to build the record (the tests assert none lies in the kept window)."""
    cfg = s4.Stage4Config(stage3=s3.Stage3Config(waveform, TXC, ANT, 0.3, (s3.TargetSpec(r_ref, v),), c=C_S, delay_model="exact"), antenna=ANT_SA,
                          chain=EX_CHAIN, noise=None)
    t = np.arange(nrep * ms) / FS_IF
    r4 = s4.simulate(cfg, t)
    if iq:
        z = np.asarray(iqm.mix_iq(r4, MULT, iqm.IQConfig(), total_output_strict=True).complex_difference_v)
    else:
        z = np.asarray(mx.mix_real(r4, MULT, total_output_strict=True).difference_v)
    bad = ~np.isfinite(z)
    return np.where(bad, 0.0, z), t, np.flatnonzero(bad) % ms
