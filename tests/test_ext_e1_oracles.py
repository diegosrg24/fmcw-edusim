"""E1 independent oracles (no fmcwsim import except in the self-checks at the bottom, which compare an oracle with a brute-force
quadrature of its own definition). Used by tests/test_ext_e1_*.py.

Everything here is DERIVED in-project from the definitions below, using only numpy / scipy.special / fractions:

* one linear chirp piece in complex envelope form: s(u) = exp(j (theta + 2 pi b0 u + pi k u^2)), 0 <= u <= L  (k in Hz/s, b0 in Hz);
  its Fourier transform at offset frequency f, with the substitution w = sqrt(2 |k|) (u + (b0 - f)/k) and the Fresnel integrals of
  scipy.special.fresnel (C(w) = int cos(pi t^2 / 2) dt, S(w) = int sin(pi t^2 / 2) dt):
      int_0^L exp(j (2 pi (b0 - f) u + pi k u^2)) du = exp(-j pi (b0 - f)^2 / k) / sqrt(2 k) [ (C(w2) - C(w1)) + j (S(w2) - S(w1)) ],
      w1 = sqrt(2 k) (b0 - f) / k, w2 = sqrt(2 k) (L + (b0 - f) / k)   (k > 0);  k < 0: complex conjugate of the k > 0 formula with
      (k, b0 - f) -> (-k, -(b0 - f)); k = 0: closed exponential integral.
* sawtooth / triangle Fourier-series coefficients c_m of s_hat(t) = sum_m c_m exp(j 2 pi (m + nu) t / T) are sums of such pieces.
* SFCW: N dwells, each a gated tone; closed exponential integrals, phase of the dwell start re-derived from the DEFINITIONS of the three
  conventions (continuous: phase integral of f; coherent: 2 pi f_k t; reset: restart at phi0).
"""
from __future__ import annotations

import numpy as np
from scipy.special import fresnel

TWO_PI = 2.0 * np.pi


def exp_integral(b, L):
    """int_0^L exp(j 2 pi b u) du (b in Hz, array), safe at b = 0."""
    b = np.asarray(b, dtype=float)
    out = np.empty(b.shape, dtype=complex)
    small = np.abs(b * L) < 1e-12
    out[small] = L
    bb = b[~small]
    out[~small] = (np.exp(1j * TWO_PI * bb * L) - 1.0) / (1j * TWO_PI * bb)
    return out


def chirp_piece_integral(d, k, L):
    """int_0^L exp(j (2 pi d u + pi k u^2)) du for the array of offsets d [Hz] (d = b0 - f), chirp rate k [Hz/s], length L [s]."""
    d = np.asarray(d, dtype=float)
    if k == 0.0:
        return exp_integral(d, L)
    if k < 0.0:
        return np.conj(chirp_piece_integral(-d, -k, L))
    r = np.sqrt(2.0 * k)
    w1 = r * d / k
    w2 = r * (L + d / k)
    s2, c2 = fresnel(w2)
    s1, c1 = fresnel(w1)
    return np.exp(-1j * np.pi * d ** 2 / k) / r * ((c2 - c1) + 1j * (s2 - s1))


def frac_centered(x):
    """x modulo 1 into (-1/2, 1/2]."""
    y = x - np.floor(x)
    return y - 1.0 if y > 0.5 else y


def sawtooth_lines(f0, B, Tc, T_idle, f_c, m, A=1.0, phi0=0.0, model="vco"):
    """(nu, c_m) for the sawtooth envelope s_hat = A exp(j (phi - 2 pi f_c t)); m = integer array of line indices.
    model 'vco': continuous phase; model 'reset': the phase restarts at phi0 every repetition."""
    T = Tc + T_idle
    S = B / Tc
    cyc_end_ramp = f0 * Tc + 0.5 * S * Tc ** 2
    cyc_rep = cyc_end_ramp + f0 * T_idle if model == "vco" else 0.0
    nu = frac_centered(cyc_rep - f_c * T)
    mm = np.asarray(m, dtype=float)
    d1 = (f0 - f_c) - (mm + nu) / T
    ramp = chirp_piece_integral(d1, S, Tc)
    theta_end = TWO_PI * (cyc_end_ramp - f_c * Tc)          # envelope phase at the end of the ramp (relative to the start phase)
    idle = np.exp(1j * theta_end) * np.exp(-1j * TWO_PI * (mm + nu) * Tc / T) * exp_integral(d1, T_idle)
    return nu, A * np.exp(1j * phi0) * (ramp + idle) / T


def triangle_lines(f0, B, Tc, f_c, m, A=1.0, phi0=0.0):
    """(nu, c_m) for the triangle (up ramp then down ramp, continuous phase)."""
    T = 2.0 * Tc
    S = B / Tc
    cyc_up = f0 * Tc + 0.5 * S * Tc ** 2
    cyc_down = (f0 + B) * Tc - 0.5 * S * Tc ** 2
    nu = frac_centered(cyc_up + cyc_down - f_c * T)
    mm = np.asarray(m, dtype=float)
    d1 = (f0 - f_c) - (mm + nu) / T
    up = chirp_piece_integral(d1, S, Tc)
    theta_up = TWO_PI * (cyc_up - f_c * Tc)
    d2 = (f0 + B - f_c) - (mm + nu) / T
    down = np.exp(1j * theta_up) * np.exp(-1j * TWO_PI * (mm + nu) * Tc / T) * chirp_piece_integral(d2, -S, Tc)
    return nu, A * np.exp(1j * phi0) * (up + down) / T


def sfcw_dwell_phases(f0, df, N, T, f_c, model, phi0=0.0):
    """Envelope phase Theta_k [rad] at the START of dwell k (n = 0), re-derived from the definitions of the three conventions."""
    k = np.arange(N)
    fk = f0 + k * df
    if model in ("continuous", "vco"):
        cyc = k * f0 * T + df * T * k * (k - 1) / 2.0          # integral of f over the previous dwells
    elif model == "coherent":
        cyc = fk * k * T                                       # 2 pi f_k t at t = k T
    elif model == "reset":
        cyc = np.zeros(N)
    else:
        raise ValueError(model)
    return phi0 + TWO_PI * (cyc - f_c * k * T)


def sfcw_lines(f0, df, N, T, f_c, m, model, nu, A=1.0, phi0=0.0):
    """c_m of the SFCW envelope over ONE repetition (period N T), for given quasi-periodicity nu: sum of dwell integrals."""
    Tr = N * T
    mm = np.asarray(m, dtype=float)
    k = np.arange(N)
    fk = f0 + k * df
    th = sfcw_dwell_phases(f0, df, N, T, f_c, model, phi0)
    out = np.zeros(mm.shape, dtype=complex)
    for kk in range(N):
        d = (fk[kk] - f_c) - (mm + nu) / Tr
        out += np.exp(1j * th[kk]) * np.exp(-1j * TWO_PI * (mm + nu) * kk * T / Tr) * exp_integral(d, T)
    return A * out / Tr


def sfcw_dtft_oracle(f0, df, N, T, fs, f_c, model, freqs, A=1.0, phi0=0.0):
    """EXACT DTFT (sum over the samples of ONE repetition, M = fs T samples per dwell) of the sampled SFCW envelope at the offset
    frequencies `freqs` [Hz]: a sum of N geometric series (Dirichlet kernels), one per dwell. Requires fs T integer."""
    M = int(round(fs * T))
    assert abs(fs * T - M) < 1e-9
    th = sfcw_dwell_phases(f0, df, N, T, f_c, model, phi0)
    fk = f0 + np.arange(N) * df
    f = np.asarray(freqs, dtype=float)
    out = np.zeros(f.shape, dtype=complex)
    for k in range(N):
        d = (fk[k] - f_c - f) / fs                              # cycles per sample of (tone - analysis frequency)
        start = k * M                                           # first sample index of the dwell
        z = np.exp(1j * TWO_PI * d)
        with np.errstate(invalid="ignore", divide="ignore"):
            geo = np.where(np.abs(z - 1.0) < 1e-14, M, (z ** M - 1.0) / (z - 1.0))
        out += A * np.exp(1j * th[k]) * np.exp(-1j * TWO_PI * f * start / fs) * geo
    return out


def quad_coefficient(sfun, T, mnu, n=2_000_001):
    """Brute-force Fourier coefficient (1/T) int_0^T s(t) exp(-j 2 pi mnu t / T) dt by the trapezoid rule on n points (check of the
    oracles above, independent of Fresnel)."""
    t = np.linspace(0.0, T, n)
    y = sfun(t) * np.exp(-1j * TWO_PI * mnu * t / T)
    return np.trapezoid(y, t) / T


# ----------------------------------------------------------------------------- self-checks of the oracles (quadrature)
def test_oracle_sawtooth_matches_quadrature():
    f0, B, Tc, Ti, f_c = 1.0e3, 800.0, 0.2, 0.05, 1.3e3
    T = Tc + Ti
    S = B / Tc
    m = np.array([-3, 0, 2, 7])
    nu, c = sawtooth_lines(f0, B, Tc, Ti, f_c, m, A=1.7, phi0=0.4)

    def s(t):
        ph = np.where(t < Tc, TWO_PI * (f0 * t + 0.5 * S * t ** 2),
                      TWO_PI * (f0 * Tc + 0.5 * S * Tc ** 2) + TWO_PI * f0 * (t - Tc))
        return 1.7 * np.exp(1j * (0.4 + ph - TWO_PI * f_c * t))

    for mi, ci in zip(m, c):
        q = quad_coefficient(s, T, mi + nu)
        assert abs(q - ci) < 2e-6 * 1.7, (mi, q, ci)


def test_oracle_triangle_matches_quadrature():
    f0, B, Tc, f_c = 1.0e3, 800.0, 0.1, 1.2e3
    T = 2 * Tc
    S = B / Tc
    m = np.array([-4, 0, 1, 5])
    nu, c = triangle_lines(f0, B, Tc, f_c, m)

    def s(t):
        up = TWO_PI * (f0 * t + 0.5 * S * t ** 2)
        u = t - Tc
        dn = TWO_PI * (f0 * Tc + 0.5 * S * Tc ** 2) + TWO_PI * ((f0 + B) * u - 0.5 * S * u ** 2)
        return np.exp(1j * (np.where(t < Tc, up, dn) - TWO_PI * f_c * t))

    for mi, ci in zip(m, c):
        assert abs(quad_coefficient(s, T, mi + nu) - ci) < 2e-6


def test_oracle_sfcw_matches_quadrature():
    f0, df, N, T, f_c = 1.0e3, 500.0, 4, 2.5e-3, 1.7e3
    for model in ("continuous", "coherent", "reset"):
        th = sfcw_dwell_phases(f0, df, N, T, f_c, model)
        Tr = N * T

        def s(t):
            k = np.minimum((t / T).astype(int), N - 1)
            u = t - k * T
            return np.exp(1j * (th[k] + TWO_PI * (f0 + k * df - f_c) * u))

        for nu in (0.0, 0.3):
            m = np.array([-2, 0, 3])
            c = sfcw_lines(f0, df, N, T, f_c, m, model, nu)
            for mi, ci in zip(m, c):
                assert abs(quad_coefficient(s, Tr, mi + nu, n=800_001) - ci) < 5e-6
