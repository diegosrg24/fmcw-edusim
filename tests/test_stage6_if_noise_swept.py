"""Tests of increment 6.4c (optional, D-2 / OQ-5.5-1): swept-LO converted RF noise, fmcwsim/if_noise_swept.py.

Independent oracles (R6.0-07): adaptive quadrature (scipy.integrate.quad) of the LO line integrals on the Stage 1 phase;
FFT of the sampled LO for line weights and tail weights; scipy.signal analog Butterworth designs and freqs_zpk for every
|H|^2; mixer_noise (5.5, accepted) for the CW limiting case; Monte Carlo with Gaussian band-limited RF noise generated in
the test (ideal FFT band mask of white Gaussian noise), mixed with the scaled chirp LO and filtered by the analog chain
in the frequency domain; block means with Student-t intervals, Holm across the checks, seeds fixed here.
Every tolerance is computed in this file. SYNTHETIC.
"""
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import integrate, signal, stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fmcwsim import if_cascade as ic  # noqa: E402
from fmcwsim import if_filter as flt  # noqa: E402
from fmcwsim import if_noise_swept as ns  # noqa: E402
from fmcwsim import mixer as mx  # noqa: E402
from fmcwsim import mixer_noise as mn  # noqa: E402
from fmcwsim import waveform as wf  # noqa: E402

R_RF = 50.0
S0 = 1.0e-6                                   # one-sided RF voltage density [V^2/Hz] (EXAMPLE)
MIX = mx.MixerConfig(model="multiplier", k_m_per_v=1.0, lo_amplitude_v=2.0)     # g = k_m A_LO / 2 = 1
SEED0 = 20261126                              # Monte Carlo seeds fixed in advance (SEED0 + scenario index)
ALPHA = 0.01                                  # family-wise level of the Monte Carlo checks (Holm)


def saw():
    return wf.make_waveform(wf.example_scaled("sawtooth"))      # 1 -> 5 kHz, Tc 10 ms, idle 2.25 ms, 32.25 cycles


def tri():
    return wf.make_waveform(wf.example_scaled("triangle"))      # 1 -> 5 -> 1 kHz, 20 ms, 60 cycles (commensurate)


def saw0():
    return wf.SawtoothFMCW(1.0e3, 4.0e3, 10e-3, 0.0, K_v=1.0e3)  # no idle, 30 cycles (commensurate)


def saw_odd():
    return wf.SawtoothFMCW(1.0e3, 4.0e3, 10.1e-3, 2.3e-3, K_v=1.0e3)  # idle start phase 30.3 cycles (non-integer)


def tri_odd():
    return wf.TriangleFMCW(1.0e3, 4.0e3, 10.1e-3, K_v=1.0e3)          # down-ramp start phase 30.3 cycles


def rfnoise(fa, fb, s0=S0, **kw):
    return mn.MixerNoiseConfig(rf_noise=mn.RFNoiseSpectrum(density_w_hz=s0 / R_RF, f_low_hz=fa, f_high_hz=fb,
                                                           impedance_ohm=R_RF), **kw)


def bw(order, fc, kind="lowpass"):
    return flt.design("butterworth", order, fc, kind=kind)


def scipy_h(spec, f):
    """Complex H of a chain spec [(order, fc, btype), ...] from scipy's own analog Butterworth designs (G_v = 1)."""
    hh = np.ones(np.shape(f), complex)
    w = 2.0 * np.pi * np.asarray(f, float)
    for order, fc, bt in spec:
        z, p, k = signal.butter(order, 2.0 * np.pi * fc, btype=bt, analog=True, output="zpk")
        _, h = signal.freqs_zpk(z, p, k, worN=w)
        hh = hh * h
    return hh


def scipy_h2(spec, f):
    return np.abs(scipy_h(spec, f)) ** 2


def chain_of(spec):
    hp = [bw(o, fc, "highpass") for o, fc, bt in spec if bt == "highpass"]
    lp = [bw(o, fc) for o, fc, bt in spec if bt == "lowpass"]
    return ic.IFChain(hpf=hp[0] if hp else None, lpf=lp[0] if lp else None, post=tuple(lp[1:]))


LP300 = [(4, 300.0, "lowpass")]
BP = [(2, 100.0, "highpass"), (4, 400.0, "lowpass")]
HI = [(4, 7500.0, "highpass"), (4, 9000.0, "lowpass")]


def fft_lines(w, N=2 ** 19):
    """Oracle line coefficients: FFT of exp(j(psi - 2 pi fbar t)) sampled over one period (aliasing ~1e-12 here)."""
    cfg = w.cfg
    T = cfg.T_rep
    t = np.arange(N) * (T / N)
    F = wf.phase_per_repetition(cfg) / (2.0 * np.pi)
    z = np.exp(1j * (wf.phase_analytic(t, cfg, model="vco") - 2.0 * np.pi * (F / T) * t))
    c = np.fft.fft(z) / N
    k = np.fft.fftfreq(N, 1.0 / N).astype(np.int64)
    return k, c, F / T, T


def oracle_weights(w, k_index):
    k, c, fbar, T = fft_lines(w)
    pos = np.mod(np.asarray(k_index), k.size)
    return np.abs(c[pos]) ** 2, fbar, T, k, c


# ----------------------------------------------------------------------------- T01 line coefficients
@pytest.mark.parametrize("make", [saw, tri, saw0, saw_odd, tri_odd])
def test_T01_line_coefficients_vs_adaptive_quadrature(make):
    w = make()
    cfg = w.cfg
    lo = ns._LO(w)
    T = cfg.T_rep
    F = wf.phase_per_repetition(cfg) / (2.0 * np.pi)
    ks = np.array([-60, -25, -3, 0, 4, 17, 40, 55, 120, 400])
    cm = lo.coefficients(ks)
    bounds = [0.0, cfg.Tc, T] if (cfg.waveform == "triangle" or cfg.T_idle > 0) else [0.0, T]
    for k, c in zip(ks, cm):
        nu = F / T + k / T

        def ph(t):
            return wf.phase_analytic(np.array([t]), cfg, model="vco")[0] - 2.0 * np.pi * nu * t
        val, err = 0.0 + 0.0j, 0.0
        for a, b in zip(bounds[:-1], bounds[1:]):
            re, e1 = integrate.quad(lambda t: math.cos(ph(t)), a, b, limit=4000, epsabs=1e-15, epsrel=1e-13)
            im, e2 = integrate.quad(lambda t: math.sin(ph(t)), a, b, limit=4000, epsabs=1e-15, epsrel=1e-13)
            val += re + 1j * im
            err += e1 + e2
        tol = 10.0 * err / T + 1e-13            # quad's own error estimate, 10x margin; 1e-13 rounding floor
        assert abs(c - val / T) <= tol, (k, c, val / T, tol)


# ----------------------------------------------------------------------------- T02 Parseval and certified tails
@pytest.mark.parametrize("make", [saw, tri, saw0])
def test_T02_parseval_and_certified_tail_bounds(make):
    w = make()
    ls = ns.lo_line_spectrum(w)
    assert ls.evaluated and ls.label == "SYNTHETIC"
    wo, fbar, T, k, c = oracle_weights(w, ls.k_index)
    # module weights vs oracle (FFT aliasing <= ~1e-11 for N = 2^19 here: test-side allowance 1e-9)
    assert np.max(np.abs(np.asarray(ls.weights) - wo)) < 1e-9
    assert ls.parseval_sum <= 1.0 + 1e-12
    # weight OUTSIDE the window from the oracle (FFT Parseval: sum of all |c|^2 = 1 exactly up to rounding)
    out = 1.0 - float(np.sum(wo))
    assert out <= ls.tail_weight_bound + 1e-9, (out, ls.tail_weight_bound)
    # lemma 5 checked at several distances, each side separately, against the oracle weights
    lo = ns._LO(w)
    nu = fbar + k / T
    wts = np.abs(c) ** 2
    for d in (60.0, 150.0, 400.0, 1500.0, 6000.0):
        above = float(np.sum(wts[nu >= lo.f_max + d]))
        below = float(np.sum(wts[nu <= lo.f_min - d]))
        b = float(lo.w_tail(d))
        assert above <= b + 1e-10 and below <= b + 1e-10, (d, above, below, b)
    # commensurability: 32.25 cycles -> not; 60 and 30 cycles -> yes
    assert ls.commensurate == (abs(2 * ls.cycles_per_period - round(2 * ls.cycles_per_period)) < 1e-6)
    if ls.commensurate:
        # pair partners satisfy nu_k + nu_l = 0 (to the commensurability tolerance)
        p = np.asarray(ls.pair_partner)
        nu_m = np.asarray(ls.frequencies_hz)
        sel = p >= 0
        assert np.max(np.abs(nu_m[sel] + nu_m[p[sel]])) < 1e-6 / T + 1e-9
        assert ls.coherence_pair_sum > 0.0


# ----------------------------------------------------------------------------- T03 / T04 CW limiting case
@pytest.mark.parametrize("rho", [None, 0.5])
def test_T03_cw_limit_reproduces_mixer_noise(rho):
    f0 = 3000.0
    cw = wf.CWWaveform(f0)
    if rho is None:
        mix = MIX
    else:
        mix = mx.MixerConfig(model="conversion_gain", conversion_gain_db=-6.0, if_impedance_ohm=50.0,
                             sum_to_difference_ratio=rho)
    noise = rfnoise(1000.0, 5200.0)
    f = np.array([0.0, 13.7, 250.0, 777.7, 1500.0, 1999.0, 2100.3, 3500.0, 4100.0, 6000.0, 7900.0, 8150.0, 9999.0])
    r = ns.swept_noise_real(mix, cw, R_RF, noise, 1500.0, f)
    m = mn.mixer_noise_real(mix, cw, R_RF, noise, f)
    assert r.lines_evaluated and not r.commensurate
    assert np.array_equal(r.difference_psd_v2_hz, m.converted_difference_psd_v2_hz)
    assert np.array_equal(r.sum_psd_v2_hz, m.converted_sum_psd_v2_hz)
    assert np.array_equal(r.psd_v2_hz, m.converted_difference_psd_v2_hz + m.converted_sum_psd_v2_hz)
    assert r.voltage_conversion == m.voltage_conversion and r.conversion_gain == m.conversion_gain
    assert np.all(r.psd_error_bound_v2_hz <= 1e-12 * r.cw_equivalent_level_v2_hz)
    # CW: the bracket on [0, f2] collapses to the CW value 2 g^2 s0 (no line leakage)
    inb = f <= 1500.0
    L = 2.0 * m.voltage_conversion ** 2 * S0
    assert r.cw_equivalent_level_v2_hz == pytest.approx(L, rel=4e-16)
    assert np.allclose(r.cw_bracket_low_v2_hz[inb], L, rtol=1e-14)
    assert np.allclose(r.cw_bracket_high_v2_hz[inb], L, rtol=1e-14)


def _gl_integral(fun, edges, n):
    x, wq = np.polynomial.legendre.leggauss(n)
    a, b = edges[:-1], edges[1:]
    mid, half = 0.5 * (a + b), 0.5 * (b - a)
    ff = (mid[:, None] + half[:, None] * x[None, :]).reshape(-1)
    return float(np.sum(half * (fun(ff).reshape(a.size, n) @ wq)))


def test_T04_cw_limit_variance_vs_independent_quadrature():
    f0, fa, fb = 3000.0, 1000.0, 5200.0
    cw = wf.CWWaveform(f0)
    noise = rfnoise(fa, fb)
    spec = BP
    r = ns.swept_noise_real(MIX, cw, R_RF, noise, 1500.0, (), chain_of(spec))
    # oracle: integral of |H_scipy|^2 times the 5.5 PSD (one call on all nodes), edges at every PSD discontinuity
    disc = sorted({0.0, f0 - fb + 0.0 if f0 > fb else 0.0, max(0.0, fa - f0), f0 - fa, fb - f0, f0 + fa, f0 + fb})
    disc = [d for d in disc if d >= 0.0]
    edges = np.unique(np.concatenate([np.linspace(disc[i], disc[i + 1], 400) for i in range(len(disc) - 1)]))

    def integrand(ff):
        p = mn.mixer_noise_real(MIX, cw, R_RF, noise, ff).psd_v2_hz
        return scipy_h2(spec, ff) * p
    v20 = _gl_integral(integrand, edges, 20)
    v10 = _gl_integral(integrand, edges, 10)
    # beyond f0 + fb the PSD is zero: the oracle is complete
    tol = 10.0 * abs(v20 - v10) + 1e-12 * v20 + r.variance_error_bound_v2 + r.variance_quadrature_error_estimate_v2
    assert abs(r.variance_v2 - v20) <= tol, (r.variance_v2, v20, tol)
    assert r.variance_bracket_low_v2 <= r.variance_v2 <= r.variance_bracket_high_v2


# ----------------------------------------------------------------------------- T05 / T06 swept LO vs oracles
def oracle_psd(lam, wts, f, g2, s0, fa, fb, rho2):
    lamc, ff = lam[None, :], f[:, None]
    ind = lambda x: ((x >= fa) & (x <= fb)).astype(float)
    d = g2 * s0 * (ind(lamc + ff) + ind(lamc - ff) * (ff < lamc)) @ wts
    s = rho2 * g2 * s0 * (ind(ff - lamc) * (ff > lamc)) @ wts
    return d, s


@pytest.mark.parametrize("make,fa,fb,f2", [(saw, 150.0, 6000.0, 500.0), (tri, 150.0, 6000.0, 500.0),
                                           (saw, 850.0, 5150.0, 100.0)])
def test_T05_psd_vs_oracle_lines(make, fa, fb, f2):
    w = make()
    f = np.concatenate([np.linspace(0.0, f2, 9), [777.0, 2000.0, 4321.0, 6500.0, 8000.0, 9000.0, 10500.0, 12000.0]])
    r = ns.swept_noise_real(MIX, w, R_RF, rfnoise(fa, fb), f2, f)
    ls = r.line_spectrum
    wo, *_ = oracle_weights(w, ls.k_index)
    lam = np.abs(np.asarray(ls.frequencies_hz))
    d, s = oracle_psd(lam, wo, f, 1.0, S0, fa, fb, 1.0)
    werr = float(np.sum(np.abs(np.asarray(ls.weights) - wo)))
    tol = r.psd_error_bound_v2_hz + 2.0 * S0 * werr + 1e-15
    assert np.all(np.abs(r.difference_psd_v2_hz - d) <= tol)
    assert np.all(np.abs(r.sum_psd_v2_hz - s) <= tol)
    # CW-equivalence (condition C3): the line value lies inside the certified bracket on [0, f2]
    inb = f <= f2
    assert np.all(r.cw_bracket_low_v2_hz[inb] <= r.psd_v2_hz[inb] + r.psd_error_bound_v2_hz[inb])
    assert np.all(r.psd_v2_hz[inb] - r.psd_error_bound_v2_hz[inb] <= r.cw_bracket_high_v2_hz[inb])
    assert np.all(np.isnan(r.cw_bracket_low_v2_hz[~inb]))


@pytest.mark.parametrize("make,fa,fb,f2,spec", [(saw, 150.0, 6000.0, 500.0, BP), (tri, 150.0, 6000.0, 500.0, HI),
                                                (saw, 850.0, 5150.0, 100.0, LP300)])
def test_T06_chain_variance_vs_oracle(make, fa, fb, f2, spec):
    w = make()
    r = ns.swept_noise_real(MIX, w, R_RF, rfnoise(fa, fb), f2, (), chain_of(spec))
    ls = r.line_spectrum
    wo, *_ = oracle_weights(w, ls.k_index)
    lam = np.abs(np.asarray(ls.frequencies_hz))
    z = np.zeros(lam.size)
    iv = [(np.maximum(z, fa - lam), np.maximum(z, fb - lam), 1.0), (np.maximum(z, lam - fb), np.maximum(z, lam - fa), 1.0),
          (lam + fa, lam + fb, 1.0)]
    pts = np.unique(np.concatenate([np.concatenate([a, b]) for a, b, _ in iv] + [np.zeros(1)]))
    fine = np.unique(np.concatenate([pts, np.arange(0.0, pts[-1], 5.0)]))
    vals = {}
    for n in (20, 10):
        x, wq = np.polynomial.legendre.leggauss(n)
        a, b = fine[:-1], fine[1:]
        mid, half = 0.5 * (a + b), 0.5 * (b - a)
        ff = (mid[:, None] + half[:, None] * x[None, :]).reshape(-1)
        I = half * (scipy_h2(spec, ff).reshape(a.size, n) @ wq)
        G = np.concatenate([[0.0], np.cumsum(I)])
        gi = lambda q: G[np.searchsorted(fine, q)]
        vals[n] = S0 * float(sum(np.sum(wo * (gi(bb) - gi(aa))) * kk for aa, bb, kk in iv))
    tol = (r.variance_error_bound_v2 + r.variance_quadrature_error_estimate_v2 + 10.0 * abs(vals[20] - vals[10])
           + S0 * 3.0 * float(np.sum(np.abs(np.asarray(ls.weights) - wo))) * r.h2_total_integral_hz + 1e-14)
    assert abs(r.variance_v2 - vals[20]) <= tol, (r.variance_v2, vals[20], tol)
    assert r.variance_v2 == pytest.approx(r.variance_difference_v2 + r.variance_sum_v2, rel=1e-14)
    assert r.variance_bracket_low_v2 <= r.variance_v2 <= r.variance_bracket_high_v2
    # int_0^inf |H|^2 (Lyapunov in the module) vs scipy quad of the scipy design
    h2s = lambda q: float(scipy_h2(spec, np.array([q]))[0])
    fcs = sorted(fc for _o, fc, _b in spec)
    cuts = [0.0] + [0.5 * fcs[0]] + [2.0 * fc for fc in fcs]
    parts = [integrate.quad(h2s, a, b, limit=500, epsabs=0.0, epsrel=1e-11) for a, b in zip(cuts[:-1], cuts[1:])]
    parts.append(integrate.quad(h2s, cuts[-1], np.inf, limit=500, epsabs=0.0, epsrel=1e-11))
    tot = (sum(p[0] for p in parts), sum(p[1] for p in parts))
    assert r.h2_total_integral_hz == pytest.approx(tot[0], rel=1e-8, abs=10 * tot[1])


# ----------------------------------------------------------------------------- T07 CW equivalence at radar scale
def test_T07_radar_scale_bracket_is_tight_and_lines_refused():
    w = wf.make_waveform(wf.example_lab_like())            # EXAMPLE 2.1475 GHz + 505 MHz, 20 ms (not hardware)
    f_min, f_max, f2, margin = 2.1475e9, 2.1475e9 + 505e6, 1.0e6, 1.0e6
    noise = rfnoise(f_min - f2 - margin, f_max + f2 + margin)
    r = ns.swept_noise_real(MIX, w, R_RF, noise, f2, np.array([0.0, 2.5e5, 1.0e6]), chain_of([(4, 3.0e5, "lowpass")]))
    assert not r.lines_evaluated and "max_lines" in r.lines_reason
    assert np.all(np.isnan(r.psd_v2_hz))
    # expected size of the certified deviation, re-derived here: one side ~ n_X^2/(4 pi^2 T d) for d << B,
    # T = 20 ms, d = 1 MHz, n_X = 2 (ramp and reset jump) -> 5.1e-6 per side; coherence 2 sqrt(W(f_min)) ~ 1.3e-5
    T = 20e-3
    side = 4.0 / (4.0 * math.pi ** 2 * T * margin)
    assert r.cw_relative_deviation_bound < 10.0 * (2.0 * side) + 1e-4
    assert r.cw_relative_deviation_bound < 1e-4
    L = 2.0 * S0
    assert np.all(np.abs(r.cw_bracket_low_v2_hz / L - 1.0) < 1e-4)
    assert np.all(np.abs(r.cw_bracket_high_v2_hz / L - 1.0) < 1e-4)
    # flat RF PSD: the CW-equivalent level is the same at every IF frequency of the band (time-invariant level)
    assert r.cw_equivalent_level_v2_hz == L
    assert r.variance_bracket_low_v2 <= r.cw_equivalent_variance_v2 <= r.variance_bracket_high_v2
    with pytest.raises(ValueError, match="max_lines"):
        ns.swept_noise_real(MIX, w, R_RF, noise, f2, (), lines=True)


def test_T07b_bracket_tightens_with_margin():
    w = saw()
    devs = []
    for margin in (100.0, 300.0, 600.0, 900.0):
        r = ns.swept_noise_real(MIX, w, R_RF, rfnoise(1000.0 - 50.0 - margin, 5000.0 + 50.0 + margin), 50.0,
                                np.array([0.0, 25.0, 50.0]), lines=False)
        devs.append(r.cw_relative_deviation_bound)
    assert all(a > b for a, b in zip(devs[:-1], devs[1:]))


# ----------------------------------------------------------------------------- T08 refusals
def test_T08_refusals():
    w = saw()
    with pytest.raises(ValueError, match="condition C3"):
        ns.swept_noise_real(MIX, w, R_RF, rfnoise(600.0, 6000.0), 500.0)          # f_a >= f_min - f_2
    with pytest.raises(ValueError, match="condition C3"):
        ns.swept_noise_real(MIX, w, R_RF, rfnoise(150.0, 5400.0), 500.0)          # f_b <= f_max + f_2
    with pytest.raises(ValueError, match="condition C3"):
        ns.swept_noise_real(MIX, w, R_RF, rfnoise(150.0, 6000.0), 900.0)          # IF band too wide
    with pytest.raises(ValueError, match="condition C3"):
        ns.swept_noise_real(MIX, w, R_RF, rfnoise(500.0, 6000.0), 500.0)          # margin exactly zero
    ns.swept_noise_real(MIX, w, R_RF, rfnoise(499.0, 6000.0), 500.0)              # just inside: accepted
    with pytest.raises(ValueError, match="SFCW"):
        ns.swept_noise_real(MIX, wf.example_sfcw_scaled(), R_RF, rfnoise(150.0, 6000.0), 500.0)
    mixr = mx.MixerConfig(model="conversion_gain", conversion_gain_db=0.0, sum_to_difference_ratio=0.5)
    with pytest.raises(ValueError, match="rho"):
        ns.swept_noise_real(mixr, w, R_RF, rfnoise(150.0, 6000.0), 500.0)         # f_b - f_a >= 2 f_min
    with pytest.raises(ValueError, match="low-pass"):
        ns.swept_noise_real(MIX, w, R_RF, rfnoise(150.0, 6000.0), 500.0, (), ic.IFChain(hpf=bw(2, 50.0, "highpass")))
    with pytest.raises(ValueError, match="impedance"):
        ns.swept_noise_real(MIX, w, 75.0, rfnoise(150.0, 6000.0), 500.0)
    with pytest.raises(ValueError):
        ns.swept_noise_real(MIX, w, R_RF, rfnoise(150.0, 6000.0), -1.0)
    with pytest.raises(TypeError):
        ns.swept_noise_real(MIX, "saw", R_RF, rfnoise(150.0, 6000.0), 500.0)
    with pytest.raises(ValueError):
        ns.swept_noise_real(MIX, w, R_RF, rfnoise(150.0, 6000.0), 500.0, np.array([-1.0]))
    with pytest.raises(ValueError, match="lines"):
        ns.swept_noise_real(MIX, w, R_RF, rfnoise(150.0, 6000.0), 500.0, lines="yes")
    # CW with rho != 1 and overlapping images: mixer_noise's reason is raised (never a silent value)
    with pytest.raises(ValueError, match="overlap"):
        ns.swept_noise_real(mixr, wf.CWWaveform(1000.0), R_RF, rfnoise(100.0, 5000.0), 50.0)
    # zero RF density converts to exactly zero for any LO (5.5), no condition needed
    z = ns.swept_noise_real(MIX, w, R_RF, rfnoise(600.0, 900.0, s0=0.0), 500.0, np.array([0.0, 100.0]))
    assert np.all(z.psd_v2_hz == 0.0)
    # rf feedthrough declared: PSD inside the RF band NaN, chain variance NOT EVALUATED with a reason
    rf = ns.swept_noise_real(MIX, w, R_RF, rfnoise(150.0, 6000.0, rf_feedthrough_present=True), 500.0,
                             np.array([100.0, 200.0]), chain_of(LP300))
    assert math.isnan(rf.psd_v2_hz[1]) and not math.isnan(rf.psd_v2_hz[0])
    assert not rf.variance_defined and "feedthrough" in rf.variance_reason and math.isnan(rf.variance_v2)


# ----------------------------------------------------------------------------- T09 rho split, T10 metadata
def test_T09_rho_weights_sum_region_only():
    w = saw()
    noise = rfnoise(150.0, 1900.0)            # f_b - f_a < 2 f_min: rho split defined
    f = np.array([0.0, 100.0, 300.0, 2500.0, 4000.0, 6000.0])
    m1 = mx.MixerConfig(model="conversion_gain", conversion_gain_db=0.0, sum_to_difference_ratio=1.0)
    m2 = mx.MixerConfig(model="conversion_gain", conversion_gain_db=0.0, sum_to_difference_ratio=0.5)
    ch = chain_of(HI)
    with pytest.raises(ValueError, match="condition C3"):
        ns.swept_noise_real(m1, w, R_RF, noise, 300.0, f, ch)
    noise = mn.MixerNoiseConfig(rf_noise=mn.RFNoiseSpectrum(density_w_hz=S0 / R_RF, f_low_hz=150.0,
                                                            f_high_hz=5600.0, impedance_ohm=R_RF))
    m3 = mx.MixerConfig(model="conversion_gain", conversion_gain_db=0.0, sum_to_difference_ratio=0.5)
    w2 = wf.SawtoothFMCW(3.0e3, 2.0e3, 10e-3, 2.25e-3, K_v=1.0e3)       # 3 -> 5 kHz: 2 f_min = 6 kHz > 5450 Hz
    a = ns.swept_noise_real(m1, w2, R_RF, noise, 300.0, f, ch)
    b = ns.swept_noise_real(m3, w2, R_RF, noise, 300.0, f, ch)
    assert np.array_equal(a.difference_psd_v2_hz, b.difference_psd_v2_hz)
    assert np.allclose(b.sum_psd_v2_hz, 0.25 * a.sum_psd_v2_hz, rtol=1e-15, atol=0.0)
    assert np.max(a.sum_psd_v2_hz) > 0.1 * a.cw_equivalent_level_v2_hz
    assert b.variance_sum_v2 == pytest.approx(0.25 * a.variance_sum_v2, rel=1e-13)
    assert b.variance_difference_v2 == pytest.approx(a.variance_difference_v2, rel=1e-13)


def test_T10_metadata_and_sides():
    w = saw()
    r = ns.swept_noise_real(MIX, w, R_RF, rfnoise(150.0, 6000.0), 500.0, np.array([0.0, 100.0]), chain_of(LP300))
    assert r.label == "SYNTHETIC" and "SYNTHETIC" in r.validity_note
    numeric = [k for k, v in r.__dict__.items() if isinstance(v, (float, np.ndarray)) and k not in ("provenance",)]
    for k in numeric:
        assert k in r.kinds and k in r.units, k
    assert set(r.kinds.values()) <= {"coordinate", "time_averaged", "bound", "estimate", "deterministic_value",
                                     "indicator", "parameter"}
    assert "one-sided" in r.conventions["real_psd"] and "BOTH" in r.conventions["sides"]
    # the CW-equivalent level is the two-sideband value 2 g^2 s0 (g from mixer_noise, s0 from the spectrum)
    g = mn.mixer_noise_real(MIX, w, R_RF, rfnoise(150.0, 6000.0), (0.0,)).voltage_conversion
    assert r.cw_equivalent_level_v2_hz == pytest.approx(2.0 * g * g * S0, rel=1e-15)
    assert r.variance_power_w == pytest.approx(r.variance_v2 / 50.0, rel=1e-15)
    with pytest.raises(ValueError):
        r.psd_v2_hz[0] = 1.0                   # read-only array
    ls = r.line_spectrum
    assert ls.kinds["weights"] == "deterministic_value" and ls.kinds["tail_weight_bound"] == "bound"


# ----------------------------------------------------------------------------- T12 coherent pair bounds
@pytest.mark.parametrize("make", [saw, tri, saw0])
def test_T12_coherent_pair_bounds_vs_fft_oracle(make):
    """Notes 2.2-2.6: the coherent part exists only for a commensurate LO (2F integer m, pairs k + l = -m); its total
    pair weight sum 2|c_k||c_l| (each pair once, by its member with nu <= 0) computed from the FFT oracle over ALL lines
    must be enclosed by the reported bounds: coherence_pair_sum + tail_weight_bound (in-window pairs + out-of-window
    allowance) and the analytic C_a = coherence_bound_rel. The symmetric window must keep every pair partner inside."""
    w = make()
    ls = ns.lo_line_spectrum(w)
    k, c, fbar, T = fft_lines(w)
    F = fbar * T
    m2 = 2.0 * F
    comm = abs(m2 - round(m2)) < 1e-6
    assert ls.commensurate == comm
    r = ns.swept_noise_real(MIX, w, R_RF, rfnoise(150.0, 6000.0), 500.0, np.array([0.0, 250.0, 500.0]))
    if not comm:
        assert ls.coherence_pair_sum == 0.0 and r.coherence_bound_rel == 0.0
        return
    m = int(round(m2))
    n_fft = k.size
    nu = fbar + k / T
    partner_k = -m - k
    sel = (nu <= 0.0) & (np.abs(partner_k) < n_fft // 2)     # partner present among the FFT lines (no wrap-around)
    total = float(np.sum(2.0 * np.abs(c[sel]) * np.abs(c[np.mod(partner_k[sel], n_fft)])))
    # FFT aliasing of |c| is ~1e-11 relative here (T02); allowance 1e-9 absolute on the sum
    assert total > 0.0
    assert total <= ls.coherence_pair_sum + ls.tail_weight_bound + 1e-9, (total, ls.coherence_pair_sum)
    assert total <= r.coherence_bound_rel + 1e-9, (total, r.coherence_bound_rel)
    # every in-window line has its partner inside the (symmetric) window
    assert np.all(np.asarray(ls.pair_partner) >= 0)
    # the reported relative deviation includes the coherent allowance kmax C_a / 2 (kmax = 2 for rho = 1)
    assert r.cw_relative_deviation_bound >= 0.5 * 2.0 * total


# ----------------------------------------------------------------------------- T11 Monte Carlo
FS = 32000.0
NBLK, BLK = 32, 31360                        # 32 blocks of 0.98 s = 20 x 4 T (sawtooth) = 49 T (triangle)


def mc_scenario(w, fa, fb, specs, seed):
    """Gaussian RF noise with one-sided density S0 on [fa, fb] (ideal FFT mask of white noise), IF = 2 g n cos psi,
    analog chains applied in the frequency domain (exact periodic steady state of the T_rec-periodic record)."""
    N = NBLK * BLK
    rng = np.random.default_rng(seed)
    X = np.fft.rfft(rng.standard_normal(N))
    fbin = np.fft.rfftfreq(N, 1.0 / FS)
    X[(fbin < fa) | (fbin > fb)] = 0.0
    x = np.fft.irfft(X, n=N) * math.sqrt(S0 * FS / 2.0)
    del X
    t = np.arange(N) / FS
    x *= 2.0 * np.cos(wf.phase_analytic(t, w.cfg, model="vco"))       # 2 g cos psi, g = 1
    del t
    XI = np.fft.rfft(x)
    del x
    out = []
    for spec in specs:
        if spec[0] == "band":                  # ideal (brick-wall) band [f1, f2]: block power = band power of S+
            hf = ((fbin >= spec[1]) & (fbin <= spec[2])).astype(float)
        else:
            hf = scipy_h(spec, fbin)
        y = np.fft.irfft(XI * hf, n=N)
        out.append((y.reshape(NBLK, BLK) ** 2).mean(axis=1))
        del y
    return out


def test_T11_monte_carlo_against_derived_variance():
    rows = []
    # chains (variance) and ideal bands (band power of the derived PSD: difference region in the IF band of
    # interest, overlapping difference/sum regions, sum-only region above f_b - f_min + ...)
    scen = [(saw(), 150.0, 6000.0, 500.0, [LP300, BP, HI, ("band", 20.0, 480.0), ("band", 9000.0, 10000.0)]),
            (tri(), 150.0, 6000.0, 500.0, [LP300, HI, ("band", 2000.0, 2600.0)]),
            (saw(), 850.0, 5150.0, 100.0, [LP300, ("band", 0.0, 90.0), ("band", 6200.0, 7000.0)])]
    for i, (w, fa, fb, f2, specs) in enumerate(scen):
        noise = rfnoise(fa, fb)
        blocks = mc_scenario(w, fa, fb, specs, SEED0 + i)
        # aliasing allowance of the sampled product (test-side): LO lines above FS/2 - fb can fold; their weight from
        # the FFT oracle, at most 3 g^2 s0 (f_b - f_a) max|H|^2 per unit weight
        k, c, fbar, T = fft_lines(w, 2 ** 18)
        nu = fbar + k / T
        w_far = float(np.sum(np.abs(c[np.abs(nu) >= FS / 2.0 - fb]) ** 2))
        alias = 3.0 * S0 * (fb - fa) * w_far
        for spec, bm in zip(specs, blocks):
            mean, se = float(bm.mean()), float(bm.std(ddof=1) / math.sqrt(NBLK))
            if spec[0] == "band":
                # derived PSD on the comb grid of the test noise (df = 1/T_rec; every LO line lies on it), summed x df:
                # the test noise, the LO lines and the mask share that grid with closed edges, so the MC expectation of
                # the brick-wall band power equals this sum (up to the folding allowance `alias`) except the DC bin
                # (a real record's DC bin is not doubled: at most S+(0) df <= kmax g^2 s0 df = 2 S0 df); allowance
                # 8 S0 df (4x that) plus the module's own PSD error bound summed
                df = FS / (NBLK * BLK)
                fb_ = np.arange(math.ceil(spec[1] / df - 1e-9), math.floor(spec[2] / df + 1e-9) + 1) * df
                r = ns.swept_noise_real(MIX, w, R_RF, noise, f2, fb_)
                pred = df * float(np.sum(r.psd_v2_hz))
                allow = df * float(np.sum(r.psd_error_bound_v2_hz)) + alias + 8.0 * S0 * df
                dist = max(0.0, abs(mean - pred) - allow)
                p = 2.0 * stats.t.sf(dist / se, NBLK - 1)
                naive = 2.0 * S0 * (spec[2] - spec[1])
                rows.append((i, spec, mean, se, pred, allow, p, naive))
                continue
            r = ns.swept_noise_real(MIX, w, R_RF, noise, f2, (), chain_of(spec))
            # the test RF noise is a comb of spacing df = 1/T_rec (= 0.032 Hz) and every LO line lies on that grid, so
            # the MC expectation is a rectangle-rule sum of each per-line band integral of |H|^2: error per term
            # <= df g^2 s0 (total variation of |H|^2 <= 2 for these Butterworth chains + 2 endpoints), 3 terms per
            # line, sum of weights 1 -> <= 12 g^2 s0 df
            comb = 12.0 * S0 * (FS / (NBLK * BLK))
            allow = r.variance_error_bound_v2 + r.variance_quadrature_error_estimate_v2 + alias + comb
            dist = max(0.0, abs(mean - r.variance_v2) - allow)
            p = 2.0 * stats.t.sf(dist / se, NBLK - 1)
            naive = 2.0 * S0 * r.h2_total_integral_hz             # flat 2 g^2 s0 at every f (NOT the derived value)
            rows.append((i, spec, mean, se, r.variance_v2, allow, p, naive))
    # Holm over all checks
    ps = sorted(range(len(rows)), key=lambda j: rows[j][6])
    m = len(rows)
    rejected = []
    for rank, j in enumerate(ps):
        if rows[j][6] <= ALPHA / (m - rank):
            rejected.append(j)
        else:
            break
    msg = "\n".join(f"scen {r[0]} {r[1]} mc {r[2]:.6e} +- {r[3]:.2e} pred {r[4]:.6e} allow {r[5]:.1e} p {r[6]:.3g}"
                    + f" naive {r[7]:.6e}" for r in rows)
    print("\n" + msg)
    assert not rejected, msg
    # power: every check resolves a factor-2 (sides) error, and the narrow-margin case resolves the line leakage
    for r in rows:
        assert r[4] / 2.0 < r[2] - 6.0 * r[3]
    narrow = [r for r in rows if r[0] == 2 and r[1] is LP300][0]
    assert abs(narrow[7] - narrow[4]) > 4.0 * narrow[3], msg
    assert sum(1 for r in rows if r[1][0] == "band") == 5 and len(rows) == 11


# ----------------------------------------------------------------------------- review resolution (R6.4c-01..04, N1)
def _oracle_variance(spec, lam, terms):
    """int_0^inf |H_scipy|^2 S+ df for line weights per term: terms = [(a, b, weights), ...], each term the integral
    of |H|^2 over [a_k, b_k] times weights_k (S0 = g^2 s0 / g^2 here; caller multiplies by g^2 s0). Composite GL20 and
    GL10 on a 5 Hz grid refined at every interval edge (same oracle construction as T06). Returns (GL20, GL10)."""
    pts = np.unique(np.concatenate([np.concatenate([a, b]) for a, b, _ in terms] + [np.zeros(1)]))
    fine = np.unique(np.concatenate([pts, np.arange(0.0, pts[-1], 5.0)]))
    vals = []
    for n in (20, 10):
        x, wq = np.polynomial.legendre.leggauss(n)
        a, b = fine[:-1], fine[1:]
        mid, half = 0.5 * (a + b), 0.5 * (b - a)
        ff = (mid[:, None] + half[:, None] * x[None, :]).reshape(-1)
        I = half * (scipy_h2(spec, ff).reshape(a.size, n) @ wq)
        G = np.concatenate([[0.0], np.cumsum(I)])
        gi = lambda q: G[np.searchsorted(fine, q)]
        vals.append(float(sum(np.sum(wt * (gi(bb) - gi(aa))) for aa, bb, wt in terms)))
    return vals[0], vals[1]


def test_T13_rho_overlap_ambiguity_is_enclosed():
    """R6.4c-03: for rho != 1 the LO leakage lines whose own sum and difference images overlap (2 lambda <= f_b - f_a)
    have an undefined rho split (5.5 record 3.5). The reported rho_overlap_weight_bound must enclose their weight (FFT
    oracle over ALL lines), and the ALTERNATIVE split (their sum term weighted 1 instead of rho^2), computed here from
    the oracle weights, must lie inside the reported PSD / variance error bounds and brackets. Power: the alternative
    differs from the rho = 1 error bound by more than 10x, so dropping the ambiguity term from the bounds fails."""
    fa, fb, f2, rho = 150.0, 5600.0, 300.0, 0.5
    noise = rfnoise(fa, fb)
    w2 = wf.SawtoothFMCW(3.0e3, 2.0e3, 10e-3, 2.25e-3, K_v=1.0e3)       # 3 -> 5 kHz: 2 f_min = 6 kHz > 5450 Hz
    m_half = mx.MixerConfig(model="conversion_gain", conversion_gain_db=0.0, sum_to_difference_ratio=rho)
    m_one = mx.MixerConfig(model="conversion_gain", conversion_gain_db=0.0, sum_to_difference_ratio=1.0)
    f = np.array([0.0, 100.0, 300.0, 1000.0, 2500.0, 3300.0, 4000.0, 5000.0, 6000.0, 7000.0, 8000.0])
    spec = HI
    b = ns.swept_noise_real(m_half, w2, R_RF, noise, f2, f, chain_of(spec))
    a = ns.swept_noise_real(m_one, w2, R_RF, noise, f2, f, chain_of(spec))
    assert a.rho_overlap_weight_bound == 0.0
    g2s0 = b.voltage_conversion ** 2 * S0
    # (1) certified overlap weight vs the FFT oracle over all lines
    k, c, fbar, T = fft_lines(w2)
    nu_all = fbar + k / T
    w_all = np.abs(c) ** 2
    w_ov_true = float(np.sum(w_all[2.0 * np.abs(nu_all) <= fb - fa]))
    assert w_ov_true > 1e-4                                   # the overlap lines are not negligible here
    assert w_ov_true <= b.rho_overlap_weight_bound + 1e-9, (w_ov_true, b.rho_overlap_weight_bound)
    # (2) PSD: computed split and alternative split, oracle weights on the module's window lines
    ls = b.line_spectrum
    wo, *_ = oracle_weights(w2, ls.k_index)
    lam = np.abs(np.asarray(ls.frequencies_hz))
    ov = 2.0 * lam <= fb - fa
    d, s = oracle_psd(lam, wo, f, b.voltage_conversion ** 2, S0, fa, fb, rho ** 2)
    _, s_alt_part = oracle_psd(lam, wo * ov, f, b.voltage_conversion ** 2, S0, fa, fb, 1.0 - rho ** 2)
    s_alt = s + s_alt_part                                     # overlap lines' sum term weighted 1 instead of rho^2
    werr = float(np.sum(np.abs(np.asarray(ls.weights) - wo)))
    tol = b.psd_error_bound_v2_hz + 2.0 * g2s0 * werr + 1e-15
    assert np.all(np.abs(b.psd_v2_hz - (d + s)) <= tol)
    assert np.all(np.abs(b.psd_v2_hz - (d + s_alt)) <= tol), (b.psd_v2_hz - (d + s_alt), tol)
    assert np.max(np.abs(s_alt - s)) > 10.0 * np.max(a.psd_error_bound_v2_hz)
    inb = f <= f2
    assert np.all(b.cw_bracket_low_v2_hz[inb] <= (d + s_alt)[inb])
    assert np.all((d + s_alt)[inb] <= b.cw_bracket_high_v2_hz[inb])
    # second alternative (the stated bound covers re-weighting EITHER term of an overlap line within [rho^2, 1]): both
    # difference terms of the overlap lines weighted rho^2. At f = 0 every overlap line with lambda > f_a carries both
    # sidebands, so this deviation reaches 2 |1 - rho^2| g^2 s0 x (their weight): the factor 2 of the bound is needed.
    d_ov, _ = oracle_psd(lam, wo * ov, f, b.voltage_conversion ** 2, S0, fa, fb, 0.0)
    alt2 = (d - (1.0 - rho ** 2) * d_ov) + s
    assert np.all(np.abs(b.psd_v2_hz - alt2) <= tol), (b.psd_v2_hz - alt2, tol)
    assert np.all(b.cw_bracket_low_v2_hz[inb] <= alt2[inb]) and np.all(alt2[inb] <= b.cw_bracket_high_v2_hz[inb])
    # (3) variance through the chain: computed and alternative split
    z = np.zeros(lam.size)
    up = (np.maximum(z, fa - lam), np.maximum(z, fb - lam))
    lo = (np.maximum(z, lam - fb), np.maximum(z, lam - fa))
    sm = (lam + fa, lam + fb)
    v_std = _oracle_variance(spec, lam, [(*up, wo), (*lo, wo), (*sm, rho ** 2 * wo)])
    v_alt = _oracle_variance(spec, lam, [(*up, wo), (*lo, wo), (*sm, np.where(ov, 1.0, rho ** 2) * wo)])
    v_std = (g2s0 * v_std[0], g2s0 * v_std[1])
    v_alt = (g2s0 * v_alt[0], g2s0 * v_alt[1])
    for v20, v10 in (v_std, v_alt):
        tolv = (b.variance_error_bound_v2 + b.variance_quadrature_error_estimate_v2 + 10.0 * abs(v20 - v10)
                + g2s0 * 3.0 * werr * b.h2_total_integral_hz + 1e-14)
        assert abs(b.variance_v2 - v20) <= tolv, (b.variance_v2, v20, tolv)
        assert b.variance_bracket_low_v2 <= v20 <= b.variance_bracket_high_v2
    assert abs(v_alt[0] - v_std[0]) > 10.0 * a.variance_error_bound_v2
    assert b.cw_relative_deviation_bound > a.cw_relative_deviation_bound


def test_T14_variance_indicator_when_lines_not_evaluated():
    """R6.4c-02: with a chain but no line spectrum (lines=False, or the max_lines refusal path) the point variance is
    NOT EVALUATED (variance_defined False, NaN, reason naming the cause and the bracket); the bracket stays reported
    (variance_bracket_defined True) and encloses the line value of a full evaluation of the same scene."""
    w = saw()
    noise = rfnoise(150.0, 6000.0)
    full = ns.swept_noise_real(MIX, w, R_RF, noise, 500.0, (), chain_of(LP300))
    assert full.lines_evaluated and full.variance_defined and full.variance_bracket_defined
    assert full.variance_reason == "" and math.isfinite(full.variance_v2)
    for kw, key in (({"lines": False}, "lines=False"), ({"max_lines": 10}, "max_lines")):
        r = ns.swept_noise_real(MIX, w, R_RF, noise, 500.0, (), chain_of(LP300), **kw)
        assert not r.lines_evaluated
        assert not r.variance_defined and math.isnan(r.variance_v2) and math.isnan(r.variance_power_w)
        assert key in r.variance_reason and "NOT EVALUATED" in r.variance_reason and "bracket" in r.variance_reason
        assert r.variance_bracket_defined
        assert 0.0 < r.variance_bracket_low_v2 <= full.variance_v2 <= r.variance_bracket_high_v2 < math.inf
    n = ns.swept_noise_real(MIX, w, R_RF, noise, 500.0, (0.0,))
    assert not n.variance_defined and not n.variance_bracket_defined and n.variance_reason
    fd = ns.swept_noise_real(MIX, w, R_RF, rfnoise(150.0, 6000.0, rf_feedthrough_present=True), 500.0, (),
                             chain_of(LP300))
    assert not fd.variance_defined and not fd.variance_bracket_defined and "feedthrough" in fd.variance_reason


def test_T15_cw_equivalent_variance_is_in_band_reference_only():
    """R6.4c-01: cw_equivalent_variance_v2 = 2 g^2 s0 x int_0^f2 |H|^2 is an in-band reference, not the output
    variance: its kind is not a value kind, its units say so, the relation holds exactly, int_0^f2 |H|^2 agrees with
    scipy quad of scipy's own design, and in the reviewer's LP300 / f_2 = 50 Hz case it is far below the variance."""
    w = saw()
    r = ns.swept_noise_real(MIX, w, R_RF, rfnoise(150.0, 6000.0), 50.0, (), chain_of(LP300))
    assert r.kinds["cw_equivalent_variance_v2"] == "estimate"
    assert "NOT the output variance" in r.units["cw_equivalent_variance_v2"]
    assert r.cw_equivalent_variance_v2 == r.cw_equivalent_level_v2_hz * r.h2_band_integral_hz
    band = integrate.quad(lambda q: float(scipy_h2(LP300, np.array([q]))[0]), 0.0, 50.0, epsabs=0.0, epsrel=1e-12)
    # 6.1 Butterworth design vs scipy's: same tolerance and reason as the Lyapunov total in T06 (rel 1e-8)
    assert r.h2_band_integral_hz == pytest.approx(band[0], rel=1e-8, abs=10 * band[1])
    assert r.variance_defined
    assert r.cw_equivalent_variance_v2 < 0.5 * r.variance_v2
    assert r.variance_bracket_low_v2 <= r.variance_v2 <= r.variance_bracket_high_v2
    assert "ESTIMATED" in r.units["variance_bracket_low_v2"] and "ESTIMATED" in r.units["variance_bracket_high_v2"]


def test_T16_time_average_convention_beat_period_and_excluded_additive():
    """R6.4c-04: commensurability distance |2F - m| and pair beat period T / |2F - m| reported at result level
    (re-derived here from waveform.phase_per_repetition); for the near-commensurate triangle (2F = 120.0001) the
    one-period mean of cos 2 psi (sampled LO, computed here) is non-zero while no coherence bound is reported, which the
    convention text states. R6.4c-N1: a declared additive mixer density is echoed as excluded and does not change the
    PSD."""
    noise = rfnoise(150.0, 6000.0)
    near = wf.TriangleFMCW(1000.0025, 4.0e3, 10e-3, K_v=1.0e3)
    for w in (saw(), tri(), near):
        T = w.cfg.T_rep
        F = wf.phase_per_repetition(w.cfg) / (2.0 * np.pi)
        dist = abs(2.0 * F - round(2.0 * F))
        r = ns.swept_noise_real(MIX, w, R_RF, noise, 500.0, (0.0,), lines=False)
        assert r.commensurability_distance_cycles == pytest.approx(dist, abs=1e-9)
        if dist < 1e-9:                                        # commensurate: beat period >= 1e6 periods (or inf)
            assert r.commensurate and r.pair_beat_period_s > 1e6 * T
        else:
            assert not r.commensurate and r.pair_beat_period_s == pytest.approx(T / dist, rel=1e-6)
    r = ns.swept_noise_real(MIX, near, R_RF, noise, 500.0, (0.0,), lines=False)
    assert r.pair_beat_period_s == pytest.approx(200.0, rel=1e-4) and r.coherence_bound_rel == 0.0
    t = np.arange(2 ** 16) * (near.cfg.T_rep / 2 ** 16)
    one_period = float(np.mean(np.cos(2.0 * wf.phase_analytic(t, near.cfg, model="vco"))))
    assert abs(one_period) > 1e-5                             # finite-record coherent term exists
    conv = r.conventions["time_average"]
    assert "INFINITE-TIME" in conv and "finite record" in conv and "NO reported quantity bounds" in conv
    cw = ns.swept_noise_real(MIX, wf.CWWaveform(3000.0), R_RF, noise, 500.0, (0.0,))
    assert math.isnan(cw.pair_beat_period_s) and math.isnan(cw.commensurability_distance_cycles)
    f = np.array([0.0, 250.0, 3000.0, 7000.0])
    r0 = ns.swept_noise_real(MIX, saw(), R_RF, noise, 500.0, f)
    ra = ns.swept_noise_real(MIX, saw(), R_RF, rfnoise(150.0, 6000.0, additive_density_v2_hz=1e-9,
                                                       additive_band_hz=1.0e4), 500.0, f)
    assert np.array_equal(ra.psd_v2_hz, r0.psd_v2_hz)
    assert ra.excluded_additive_density_v2_hz == 1e-9 and r0.excluded_additive_density_v2_hz == 0.0
