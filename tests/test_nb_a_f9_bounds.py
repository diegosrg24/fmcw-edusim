"""Increment 1.7 — analytic bounds for the two EMPIRICAL guards left open by review 1.2 F9 (SYNTHETIC numerics).

The two existing guards in tests/test_nb_a_waveform.py are NOT changed. These tests add the derived bounds next to
them, so each guard can be classified as either justified by a bound or tighter than any bound derived here.

F9a — lab-precision guard `err < 1e-3 rad` (test_phase_precision_at_real_radar_frequencies): closed-form phase vs
cumulative trapezoid over one 20 ms lab-like chirp (f0 = 2.1475 GHz, B = 505 MHz, fs = 2 MHz, N = 40 000).
  * In exact arithmetic the error is zero: f is linear in t inside one ramp (no jump in the record), and the
    trapezoid rule is exact for a linear integrand on any grid. Both sides use the same float instants t_k.
  * Rounding, to first order in eps:
    (i) the closed form 2 pi (f0 tau + S tau^2 / 2) carries ~ a few eps |phi_k|;
    (ii) each increment pi (f_j + f_{j+1}) dt carries <= ~8 eps of its value (f through v = V_pp tau / T_c and
        f = f0 + K_v v; V_pp = B / K_v rounded, so the effective slope differs from S by ~2 eps, which costs
        ~2 eps |phi| in total);
    (iii) np.cumsum (np.add.accumulate) is recursive summation, with error <= eps sum_{j<=k} |S_j| for the
        partial sums S_j (standard first-order bound for recursive summation of non-negative terms).
    Bound used: |err_k| <= eps (sum_{j<=k} S_j + 8 S_k + 8 |phi_k|). Its maximum is 1.29e-3 rad (measured on this grid), driven by (iii).
  * RESULT: the 1e-3 rad guard is TIGHTER than this worst-case bound (0.77 of it), so the bound does not
    certify it. The guard stays EMPIRICAL: measured 4.2e-7 rad, about 2400x below it. A random-walk model of the
    summation errors (eps sqrt(N) |phi| ~ 1e-5 rad) is context only, not a bound.
F9b — RMS guard `rel 2e-3` (test_amplitude_scales_signal_not_frequency): chirp f0 = 20 kHz, B = 4 kHz,
T_c = 10 ms, one ramp sampled at 400 kHz (N = 4000).
  * mean(x^2) = (A^2 / 2)(1 + m), m = (1/N) sum_k cos(2 phi_k).
  * Discrete Abel summation (self-contained derivation, no external source): with theta_k = 2 phi_k,
    delta_k = theta_{k+1} - theta_k and z_k = exp(i theta_k), z_k = (z_{k+1} - z_k) c_k with c_k = 1 / (exp(i delta_k) - 1).
    Summation by parts gives
        |sum_{k=0}^{N-1} z_k| <= 1 + |c_0| + |c_{N-2}| + sum_{k=1}^{N-2} |c_k - c_{k-1}|,
    valid whenever exp(i delta_k) != 1. It is computed here from the actual phases (no monotonicity assumption
    needed). For delta in [0.1, 0.12] x 2 pi it evaluates to 4.25, so |m| <= 1.06e-3 (measured |sum z| = 0.28).
  * |sqrt(1 + m) - 1| <= |m| / 2 + m^2 / 2 for |m| <= 1/2. This gives a bound of 5.3e-4 on the relative RMS
    deviation (measured 6.7e-9), so the 2e-3 guard IS justified analytically, with a margin of 3.8x.
"""
import numpy as np

from fmcwsim import waveform as wf

EPS = np.finfo(float).eps


def test_f9a_lab_precision_error_is_within_the_derived_rounding_bound():
    c = wf.example_lab_like()
    t = wf.time_axis(c.Tc, 2e6)
    phi_a = wf.phase_analytic(t, c)
    S = wf.phase_numeric(t, wf.inst_frequency(t, c))
    err = np.abs(phi_a - S)
    assert np.all(np.diff(S) > 0)                            # non-negative increments (premise of (iii))
    bound = EPS * (np.cumsum(np.abs(S)) + 8 * np.abs(S) + 8 * np.abs(phi_a))
    assert np.all(err <= bound)
    # classification recorded in the module docstring: the guard 1e-3 is below the worst-case bound
    assert 1.0e-3 < bound.max() < 2.0e-3 and err.max() < 1.0e-3


def test_f9b_rms_deviation_is_within_the_abel_summation_bound_and_below_the_guard():
    c = wf.ChirpConfig(f0=20e3, B=4e3, Tc=10e-3)
    fs = 400e3
    t = wf.time_axis(c.Tc, fs)
    phi = wf.phase_analytic(t, c)
    theta = 2.0 * phi
    delta = np.diff(theta)
    assert np.all(np.abs(np.exp(1j * delta) - 1) > 0.5)     # far from the singular case exp(i delta) = 1
    cc = 1.0 / (np.exp(1j * delta) - 1.0)
    B_sum = 1.0 + abs(cc[0]) + abs(cc[-1]) + np.sum(np.abs(np.diff(cc)))
    N = t.size
    m_bound = B_sum / N
    assert m_bound <= 0.5
    rel_bound = m_bound / 2 + m_bound ** 2 / 2
    for A in (0.5, 1.0, 3.0):
        x = wf.tx_signal(t, c, A=A, fs=fs)
        dev = abs(np.sqrt(np.mean(x ** 2)) / (A / np.sqrt(2)) - 1)
        assert dev <= rel_bound + 16 * EPS, (A, dev, rel_bound)
    assert abs(np.sum(np.exp(1j * theta))) <= B_sum * (1 + 1e-9)
    assert rel_bound < 2e-3                                   # the existing EMPIRICAL guard is justified
