"""Stage 6 increment 6.4b (fmcwsim/if_noise_paths.py): Gaussian sample paths and the filtered SNR. SYNTHETIC.

Independent oracles only (R6.0-07): closed forms (RC low-pass, RC band-pass, OU autocorrelation, arctan tail),
scipy.signal analog designs (butter / cheby1 / bessel, output='zpk') evaluated with scipy.signal.freqs_zpk and
integrated with scipy.integrate.quad, scipy.integrate.quad_vec of e^{As} B S0 B^T e^{A^T s} (on the coordinator's
combined realization AND on scipy's own zpk2ss realization), scipy.linalg Lyapunov on scipy's realization, and Monte
Carlo with chi-square / normal / Bartlett intervals. Every tolerance is computed here, never taken from the module.

Monte Carlo rules (R6.0-18): the seeds below were fixed in this file BEFORE the first run and are never changed
(re-seeding to pass is forbidden); the Monte Carlo hypotheses form ONE family tested with the Holm step-down procedure
at family-wise alpha = 0.01 (ALPHA_FW). Correlation between samples is handled by spacing (stated per test) or by
Bartlett's variance of the sample autocorrelation.
"""
import math
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import signal, stats
from scipy.integrate import quad, quad_vec
from scipy.linalg import expm, solve_continuous_lyapunov

from fmcwsim import if_cascade as IC
from fmcwsim import if_filter as F
from fmcwsim import if_noise_paths as NP

ALPHA_FW = 0.01                      # family-wise alpha of the Monte Carlo family (Holm), stated in advance
SEEDS = {                            # fixed in advance (R6.0-18); never changed after the first run
    "rc_variance": 640201,
    "bandpass_variance": 640202,
    "ou_acf": 640203,
    "stationary_start": 640204,
    "rest_start": 640205,
    "iq": 640206,
    "nonuniform": 640207,
    "nonuniform_grid": 640208,       # generator of the non-uniform grid itself (not of the noise)
}
TWO_PI = 2.0 * math.pi


# ----------------------------------------------------------------------------------------------- independent oracles
def _sp_section(family, order, fc, kind, ripple=None):
    """scipy's own analog design (zpk, rad/s) of one section."""
    wc = TWO_PI * fc
    bt = "low" if kind == "lowpass" else "high"
    if family == "rc":
        if kind == "lowpass":
            return np.zeros(0), np.array([-wc]), wc
        return np.zeros(1), np.array([-wc]), 1.0
    if family == "butterworth":
        return signal.butter(order, wc, btype=bt, analog=True, output="zpk")
    if family == "chebyshev1":
        return signal.cheby1(order, ripple, wc, btype=bt, analog=True, output="zpk")
    if family == "bessel":
        return signal.bessel(order, wc, btype=bt, analog=True, output="zpk", norm="mag")
    raise AssertionError(family)


def _build(spec):
    """spec: dict(hpf=(family, order, fc[, ripple]) or None, lpf=..., post=[...], gain=G). Returns the IFChain (6.1
    designs) and a function giving scipy's zpk for a plane (built independently from the same parameters)."""
    def d61(s, kind):
        fam, order, fc = s[:3]
        rip = s[3] if len(s) > 3 else None
        return F.design(fam, order, fc, kind=kind, ripple_db=rip)

    hpf = d61(spec["hpf"], "highpass") if spec.get("hpf") else None
    lpf = d61(spec["lpf"], "lowpass") if spec.get("lpf") else None
    post = tuple(d61(s, "lowpass") for s in spec.get("post", ()))
    chain = IC.IFChain(hpf=hpf, gain_v=spec.get("gain", 1.0), lpf=lpf, post=post)

    def zpk(plane):
        secs = []
        if plane == "mixer" and spec.get("hpf"):
            secs.append(("highpass", spec["hpf"]))
        if spec.get("lpf"):
            secs.append(("lowpass", spec["lpf"]))
        secs += [("lowpass", s) for s in spec.get("post", ())]
        z, p, k = [], [], float(spec.get("gain", 1.0))
        for kind, s in secs:
            zz, pp, kk = _sp_section(s[0], s[1], s[2], kind, s[3] if len(s) > 3 else None)
            z += list(zz)
            p += list(pp)
            k *= float(kk)
        return np.array(z, complex), np.array(p, complex), k

    corners = sorted({s[2] for key in ("hpf", "lpf") if spec.get(key) for s in [spec[key]]}
                     | {s[2] for s in spec.get("post", ())})
    return chain, zpk, corners


def _h(zpk, f):
    z, p, k = zpk
    _, h = signal.freqs_zpk(z, p, k, worN=TWO_PI * np.atleast_1d(np.asarray(f, float)))
    return h


def _int_0_inf(fun, corners):
    """int_0^inf fun(f) df by scipy quad: [0, F] with breakpoints at the corners, [F, inf) with f = F/u."""
    Fm = 100.0 * max(corners)
    pts = [c for c in corners if 0.0 < c < Fm]
    v1, e1 = quad(fun, 0.0, Fm, points=pts, epsabs=0.0, epsrel=1e-12, limit=1000)
    v2, e2 = quad(lambda u: fun(Fm / u) * Fm / (u * u), 0.0, 1.0, epsabs=0.0, epsrel=1e-12, limit=1000)
    return v1 + v2, e1 + e2


def _int_from(fun, fe, corners):
    """int_{fe}^inf fun(f) df by scipy quad with f = fe/u (breakpoints at fe / corner)."""
    pts = sorted({fe / c for c in corners if 0.0 < fe / c < 1.0})
    v, e = quad(lambda u: fun(fe / u) * fe / (u * u), 0.0, 1.0, points=pts or None, epsabs=0.0, epsrel=1e-12,
                limit=1000)
    return v, e


def _h2_integral(zpk, corners):
    return _int_0_inf(lambda f: float(abs(_h(zpk, f)[0]) ** 2), corners)


def _scipy_ss(zpk, w0=TWO_PI * 1e3):
    """scipy's own realization (zpk2ss, controllable canonical form) built in normalized time s/w0 and scaled back:
    A = w0 A_n, B = w0 B_n, C = C_n (an independent realization of the same transfer)."""
    z, p, k = zpk
    kn = k * w0 ** (len(z) - len(p))
    An, Bn, Cn, Dn = signal.zpk2ss(z / w0, p / w0, kn)
    return w0 * An, w0 * np.asarray(Bn).reshape(-1), np.asarray(Cn).reshape(-1), float(np.asarray(Dn).squeeze())


def _qd_quad_vec(A, B, s0, delta):
    """S0 int_0^delta e^{As} B B^T e^{A^T s} ds by scipy.integrate.quad_vec (independent of Van Loan)."""
    BB = np.outer(B, B)

    def fun(s):
        E = expm(A * s)
        return s0 * (E @ BB @ E.T)

    pts = [delta * x for x in (1e-4, 1e-3, 1e-2, 1e-1) if delta * x > 0]
    val, err = quad_vec(fun, 0.0, delta, epsabs=0.0, epsrel=1e-12, norm="max", points=pts, limit=10000)
    return val, err


def _two_sided_p_chi2(T, dof):
    return float(2.0 * min(stats.chi2.cdf(T, dof), stats.chi2.sf(T, dof)))


def _two_sided_p_norm(z):
    return float(2.0 * stats.norm.sf(abs(z)))


def _bartlett_var(rho, m, N, K=3000):
    """Bartlett's asymptotic variance of the lag-m sample autocorrelation (Box-Jenkins; Brockwell-Davis (7.2.5)):
    (1/N) sum_k [rho(k+m)^2 + rho(k-m) rho(k+m) + 2 rho(m)^2 rho(k)^2 - 4 rho(m) rho(k) rho(k+m)]."""
    k = np.arange(-K, K + 1)
    w = rho(k + m) ** 2 + rho(k - m) * rho(k + m) + 2.0 * rho(m) ** 2 * rho(k) ** 2 - 4.0 * rho(m) * rho(k) * rho(k + m)
    return float(np.sum(w)) / N


def _holm(pvals, alpha):
    """Holm step-down: reject p_(i) while p_(i) <= alpha / (m - i + 1)."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    rej = set()
    for i, (name, p) in enumerate(items):
        if p <= alpha / (m - i):
            rej.add(name)
        else:
            break
    return rej


RC_SPEC = dict(lpf=("rc", 1, 1e3), gain=3.0)
BP_SPEC = dict(hpf=("butterworth", 2, 200.0), lpf=("butterworth", 4, 5e3), gain=-10.0)


# -------------------------------------------------------------------------------------- Monte Carlo family (Holm)
# POWER (R6.4b-05). Minimum detectable effect at 90 % power at the MOST stringent Holm level (two-sided
# alpha_FW / 12: z = 3.34; + z_0.10 = 1.28, i.e. 4.62 standard deviations of the statistic):
#   variance tests (chi-square, sd of the variance ratio sqrt(2/N)): relative variance error 4.6 % (N = 20000,
#     rc_variance), 6.5 % (N = 10000, bandpass_variance, iq_variance_i/q), 10.3 % (M = 4000, stationary_start,
#     rest_start);
#   OU ACF (Bartlett sd): rho error 0.053 at lag 5, 0.080 at lag 10, 0.099 at lag 20;
#   stationary lag covariance: 0.098 in units of sigma^2; I/Q cross covariance: 0.054 in correlation units;
#   non-uniform pair statistic: 0.084 in units of sigma^2 sqrt(1 + rho_i^2) per pair.
# This power is adequate for factor-2, sign, side and step-indexing errors (the mutants), NOT for percent-level
# errors: those are covered by the deterministic exact tests (closed forms, quad, quad_vec), not by Monte Carlo.
# The figures are recomputed from the formulas in test_mc_power_statement.
MC_POWER = {"rc_variance": 0.046, "bandpass_variance": 0.065, "iq_variance_i": 0.065, "iq_variance_q": 0.065,
            "stationary_start_variance": 0.103, "rest_start_variance": 0.103, "ou_acf_lag5": 0.053,
            "ou_acf_lag10": 0.080, "ou_acf_lag20": 0.099, "stationary_start_lag_covariance": 0.098,
            "iq_cross_covariance": 0.054, "nonuniform_pair_covariance": 0.084}
_MC_ORACLE = {}


@lru_cache(maxsize=1)
def _mc_family():
    """All Monte Carlo p-values of the family (computed once). Sizes are modest (runtime); the power of each
    hypothesis is stated in MC_POWER above (R6.4b-05)."""
    p = {}
    # MC-1: RC first-order output variance (closed form e^2 G^2 (pi/2) f_c). Spacing 10 tau_c: lag-1 correlation
    # e^-10 = 4.5e-5, variance inflation of sum y^2 is 1 + 2 sum rho^(2k) = 1 + 4e-9 (negligible): chi-square_N.
    fc, G, e = 1e3, 3.0, 2e-9
    tau = 1.0 / (TWO_PI * fc)
    chain = IC.IFChain(lpf=F.design("rc", 1, fc), gain_v=G)
    N = 20000
    sp = NP.sample_path(chain, np.arange(N) * 10.0 * tau, density_v_per_sqrt_hz=e, seed=SEEDS["rc_variance"],
                        start="stationary")
    sig2 = e * e * G * G * (math.pi / 2.0) * fc
    p["rc_variance"] = _two_sided_p_chi2(float(np.sum(sp.noise_v ** 2)) / sig2, N)
    # MC-2: band-pass chain at the mixer plane (HPF + G + LPF); oracle e^2 int_0^inf |H|^2 df (scipy zpk + quad).
    # Spacing 20 ms; slowest pole |Re p| = 888 1/s: correlation <= ~e^-17.8 (negligible): chi-square_N.
    ch, zpk, corners = _build(BP_SPEC)
    e = 5e-9
    N = 10000
    sp = NP.sample_path(ch, np.arange(N) * 0.02, density_v_per_sqrt_hz=e, plane="mixer",
                        seed=SEEDS["bandpass_variance"], start="stationary")
    sig2 = e * e * _h2_integral(zpk("mixer"), corners)[0]
    p["bandpass_variance"] = _two_sided_p_chi2(float(np.sum(sp.noise_v ** 2)) / sig2, N)
    # MC-3: OU autocorrelation (RC output): rho(m) = exp(-m Delta / tau_c), Delta = tau_c / 10, N = 20000, Bartlett
    # variance (known zero mean; numerator normalised by N - m, denominator by N: no deterministic lag bias).
    fc = 1e3
    tau = 1.0 / (TWO_PI * fc)
    dt = tau / 10.0
    N = 20000
    sp = NP.sample_path(F.design("rc", 1, fc), np.arange(N) * dt, density_v_per_sqrt_hz=1e-8, seed=SEEDS["ou_acf"],
                        start="stationary")
    y = sp.noise_v
    den = float(np.sum(y * y)) / N
    rho = lambda k: np.exp(-np.abs(k) * 0.1)  # noqa: E731
    for m in (5, 10, 20):
        r = float(np.sum(y[:-m] * y[m:])) / (N - m) / den
        p[f"ou_acf_lag{m}"] = _two_sided_p_norm((r - float(rho(m))) / math.sqrt(_bartlett_var(rho, m, N)))
    # MC-4: stationary start, 4000 independent paths from one call; y0 variance (chi-square_M) and the lag
    # covariance E[y0 y1] = R(Delta) (normal, Var(y0 y1) = sigma^4 + R^2 for a Gaussian pair). Oracles: sigma^2 by
    # frequency quadrature, R(Delta) = C_s e^{A_s Delta} P_s C_s^T on scipy's own realization.
    spec = dict(lpf=("butterworth", 2, 2e3), gain=2.0)
    ch, zpk, corners = _build(spec)
    e, M = 3e-9, 4000
    delta = 0.5 / (TWO_PI * 2e3)
    sp = NP.sample_path(ch, np.array([0.0, delta]), density_v_per_sqrt_hz=e, seed=SEEDS["stationary_start"],
                        start="stationary", n_paths=M)
    sig2 = e * e * _h2_integral(zpk("amplifier_input"), corners)[0]
    As, Bs, Cs, _ = _scipy_ss(zpk("amplifier_input"))
    Ps = solve_continuous_lyapunov(As, -0.5 * e * e * np.outer(Bs, Bs))
    R = float(Cs @ expm(As * delta) @ Ps @ Cs)
    y0, y1 = sp.noise_v[:, 0], sp.noise_v[:, 1]
    _MC_ORACLE["lag_rho"] = R / sig2
    p["stationary_start_variance"] = _two_sided_p_chi2(float(np.sum(y0 * y0)) / sig2, M)
    p["stationary_start_lag_covariance"] = _two_sided_p_norm(
        (float(np.mean(y0 * y1)) - R) / math.sqrt((sig2 * sig2 + R * R) / M))
    # MC-5: rest start, 4000 paths, one step Delta = tau_c: Var y1 = sigma^2 (1 - e^-2) (chi-square_M).
    fc, e = 1e3, 1e-8
    tau = 1.0 / (TWO_PI * fc)
    sp = NP.sample_path(F.design("rc", 1, fc), np.array([0.0, tau]), density_v_per_sqrt_hz=e,
                        seed=SEEDS["rest_start"], start="rest", n_paths=M)
    v1 = e * e * (math.pi / 2.0) * fc * (-math.expm1(-2.0))
    p["rest_start_variance"] = _two_sided_p_chi2(float(np.sum(sp.noise_v[:, 1] ** 2)) / v1, M)
    # MC-6: joint I/Q (mismatched chains), real constant S_IQ; spacing 0.5 ms (slowest |Re p| = 4.4e4 1/s, e^-22).
    s_ii, s_qq = 1e-16, 1.3e-16
    s_iq = 0.6 * math.sqrt(s_ii * s_qq)
    chi, zi, ci = _build(dict(lpf=("butterworth", 2, 1e4), gain=1.0))
    chq, zq, cq = _build(dict(lpf=("butterworth", 2, 1.2e4), gain=1.1))
    N = 10000
    iq = NP.iq_sample_paths(chi, chq, np.arange(N) * 5e-4, s_ii_v2_per_hz=s_ii, s_qq_v2_per_hz=s_qq,
                            s_iq_v2_per_hz=s_iq, seed=SEEDS["iq"], start="stationary")
    vi = 2.0 * s_ii * _h2_integral(zi("mixer"), ci)[0]
    vq = 2.0 * s_qq * _h2_integral(zq("mixer"), cq)[0]
    hi, hq = zi("mixer"), zq("mixer")
    riq = 2.0 * s_iq * _int_0_inf(lambda f: float((_h(hi, f)[0] * np.conj(_h(hq, f)[0])).real), ci + cq)[0]
    _MC_ORACLE["iq_rho"] = riq / math.sqrt(vi * vq)
    p["iq_variance_i"] = _two_sided_p_chi2(float(np.sum(iq.i_v ** 2)) / vi, N)
    p["iq_variance_q"] = _two_sided_p_chi2(float(np.sum(iq.q_v ** 2)) / vq, N)
    p["iq_cross_covariance"] = _two_sided_p_norm(
        (float(np.mean(iq.i_v * iq.q_v)) - riq) / math.sqrt((vi * vq + riq * riq) / N))
    # MC-7: non-uniform spacing: 3000 pairs (t_a, t_a + d_i), d_i in [0.05, 2] tau_c; pair bases (10 i + U_i) tau_c,
    # so consecutive pairs are >= 7 tau_c apart (10 - 1 - 2; R6.4b-08) and the cross-pair correlation is <= e^-7 =
    # 9.1e-4 (covariance of products <= 2 e^-14, negligible); z_i = (y_a y_b / sigma^2 - rho_i) / sqrt(1 + rho_i^2),
    # sum / sqrt(M) ~ N(0, 1).
    g = np.random.default_rng(SEEDS["nonuniform_grid"])
    Mp = 3000
    base = (np.arange(Mp) * 10.0 + g.uniform(0.0, 1.0, Mp)) * tau
    dd = (0.05 + 1.95 * g.uniform(0.0, 1.0, Mp)) * tau
    t = np.empty(2 * Mp)
    t[0::2], t[1::2] = base, base + dd
    sp = NP.sample_path(F.design("rc", 1, fc), t, density_v_per_sqrt_hz=e, seed=SEEDS["nonuniform"],
                        start="stationary")
    sig2 = e * e * (math.pi / 2.0) * fc
    rho_i = np.exp(-(t[1::2] - t[0::2]) / tau)
    zz = (sp.noise_v[0::2] * sp.noise_v[1::2] / sig2 - rho_i) / np.sqrt(1.0 + rho_i ** 2)
    p["nonuniform_pair_covariance"] = _two_sided_p_norm(float(np.sum(zz)) / math.sqrt(Mp))
    return p


MC_NAMES = ("rc_variance", "bandpass_variance", "ou_acf_lag5", "ou_acf_lag10", "ou_acf_lag20",
            "stationary_start_variance", "stationary_start_lag_covariance", "rest_start_variance", "iq_variance_i",
            "iq_variance_q", "iq_cross_covariance", "nonuniform_pair_covariance")


def test_mc_family_is_the_declared_family():
    assert set(_mc_family()) == set(MC_NAMES)


@pytest.mark.parametrize("name", MC_NAMES)
def test_monte_carlo_holm(name):
    pv = _mc_family()
    rej = _holm(pv, ALPHA_FW)
    print(f"MC {name}: p = {pv[name]:.4g}; Holm rejections at alpha_FW = {ALPHA_FW}: {sorted(rej)}")
    assert name not in rej


def test_mc_power_statement():
    """Recompute the stated minimum detectable effects (MC_POWER) from the test statistics' standard deviations."""
    _mc_family()                                               # fills _MC_ORACLE (oracle correlations)
    m = len(MC_NAMES)
    k = stats.norm.isf(ALPHA_FW / (2.0 * m)) + stats.norm.isf(0.10)
    rho = lambda j: np.exp(-np.abs(j) * 0.1)  # noqa: E731
    r_lag, r_iq = _MC_ORACLE["lag_rho"], _MC_ORACLE["iq_rho"]
    got = {"rc_variance": k * math.sqrt(2 / 20000), "bandpass_variance": k * math.sqrt(2 / 10000),
           "iq_variance_i": k * math.sqrt(2 / 10000), "iq_variance_q": k * math.sqrt(2 / 10000),
           "stationary_start_variance": k * math.sqrt(2 / 4000), "rest_start_variance": k * math.sqrt(2 / 4000),
           "stationary_start_lag_covariance": k * math.sqrt((1 + r_lag ** 2) / 4000),
           "iq_cross_covariance": k * math.sqrt((1 + r_iq ** 2) / 10000),
           "nonuniform_pair_covariance": k / math.sqrt(3000)}
    for lag in (5, 10, 20):
        got[f"ou_acf_lag{lag}"] = k * math.sqrt(_bartlett_var(rho, lag, 20000))
    assert set(got) == set(MC_POWER) == set(MC_NAMES)
    for name, v in got.items():
        print(f"power {name}: detectable effect {v:.4f} (stated {MC_POWER[name]})")
        assert abs(v - MC_POWER[name]) <= 0.02 * MC_POWER[name] + 5e-4, name


def test_bartlett_oracle_matches_ar1_closed_form():
    # sanity of the test-side oracle: AR(1) closed form (1/N)[(1+phi^2)(1-phi^2m)/(1-phi^2) - 2 m phi^2m]
    phi, N = math.exp(-0.1), 20000
    for m in (5, 10, 20):
        want = ((1 + phi ** 2) * (1 - phi ** (2 * m)) / (1 - phi ** 2) - 2 * m * phi ** (2 * m)) / N
        got = _bartlett_var(lambda k: np.exp(-np.abs(k) * 0.1), m, N)
        assert abs(got - want) <= 1e-9 * want


# ------------------------------------------------------------------------------------- deterministic: variances
@pytest.mark.parametrize("G", [3.0, -4.0])
@pytest.mark.parametrize("plane", ["amplifier_input", "mixer"])
def test_rc_output_variance_closed_form(G, plane):
    fc, e = 1e3, 2e-9
    ch = IC.IFChain(lpf=F.design("rc", 1, fc), gain_v=G)
    want = e * e * G * G * (math.pi / 2.0) * fc
    sp = NP.sample_path(ch, np.array([0.0]), density_v_per_sqrt_hz=e, plane=plane, seed=1)
    assert abs(sp.variance_v2 - want) <= 1e-12 * want
    # category consistent with the plane (R6.0-15, R6.4b-06): additive IF noise at the mixer, e_n at the amp input
    cat = "additive_if" if plane == "mixer" else "amplifier"
    ov = NP.white_output_variance(ch, (NP.WhiteNoiseSource("s", plane, e, cat),))
    assert abs(ov.variance_v2 - want) <= 1e-12 * want
    assert sp.intensity_s0_v2_per_hz == 0.5 * e * e          # two-sided S0 = e^2/2 (R6.0-12)


def test_rc_bandpass_mixer_plane_closed_form():
    # |H|^2 = G^2 (f/a)^2/(1+(f/a)^2) / (1+(f/b)^2): int_0^inf = G^2 (pi/2) b^2/(a+b)  (partial fractions)
    a, b, G, e = 100.0, 3e3, 7.0, 4e-9
    ch = IC.IFChain(hpf=F.design("rc", 1, a, kind="highpass"), gain_v=G, lpf=F.design("rc", 1, b))
    want = e * e * G * G * (math.pi / 2.0) * b * b / (a + b)
    got = NP.sample_path(ch, np.array([0.0]), density_v_per_sqrt_hz=e, plane="mixer", seed=2).variance_v2
    assert abs(got - want) <= 1e-11 * want
    want_amp = e * e * G * G * (math.pi / 2.0) * b              # HPF excluded at the amplifier input plane
    got_amp = NP.sample_path(ch, np.array([0.0]), density_v_per_sqrt_hz=e, plane="amplifier_input", seed=2)
    assert abs(got_amp.variance_v2 - want_amp) <= 1e-11 * want_amp


VAR_SPECS = {
    "butter4": (dict(lpf=("butterworth", 4, 5e3), gain=2.0), "amplifier_input"),
    "cheby5": (dict(lpf=("chebyshev1", 5, 8e3, 0.5), gain=1.0), "amplifier_input"),
    "bessel3_post": (dict(lpf=("bessel", 3, 4e3), post=[("butterworth", 2, 2e4)], gain=5.0), "amplifier_input"),
    "bandpass_mixer": (BP_SPEC, "mixer"),
    "bandpass_amp": (BP_SPEC, "amplifier_input"),
}


@pytest.mark.parametrize("key", sorted(VAR_SPECS))
def test_variance_matches_frequency_quadrature(key):
    spec, plane = VAR_SPECS[key]
    ch, zpk, corners = _build(spec)
    e = 3e-9
    val, err = _h2_integral(zpk(plane), corners)
    want = e * e * val
    tol = max(1e-9, 50.0 * err / val) * want
    got = NP.sample_path(ch, np.array([0.0, 1e-3]), density_v_per_sqrt_hz=e, plane=plane, seed=3).variance_v2
    assert abs(got - want) <= tol, (key, got, want)


# ---------------------------------------------------------------------------------- deterministic: discretization
QD_SPEC = dict(hpf=("butterworth", 2, 100.0), lpf=("butterworth", 3, 3e3), gain=2.0)


@pytest.mark.parametrize("delta", [1e-6, 1e-4, 1e-3, 2e-2])
def test_qd_matches_quad_vec_on_combined_realization(delta):
    ch, _, _ = _build(QD_SPEC)
    ss = IC.combined_state_space(ch, "mixer")                  # the coordinator's realization (not the module's)
    A, B = np.asarray(ss.A), np.asarray(ss.B)
    e = 1.0
    want, err = _qd_quad_vec(A, B, 0.5 * e * e, delta)
    d = NP.discretize(ch, delta, density_v_per_sqrt_hz=e, plane="mixer")
    scale = float(np.max(np.abs(want)))
    assert float(np.max(np.abs(d.q_d - want))) <= 10.0 * float(err) + 1e-9 * scale
    # Phi oracle independent of scipy expm (R6.4b-09): eigendecomposition V e^{Lambda delta} V^-1 (numpy eig; the
    # poles are distinct); tolerance from the conditioning of V (rounding of the similarity transform)
    lam, V = np.linalg.eig(A)
    phi_eig = (V * np.exp(lam * delta)) @ np.linalg.inv(V)
    assert float(np.max(np.abs(phi_eig.imag))) <= 1e-9 * max(1.0, float(np.max(np.abs(phi_eig.real))))
    tol_phi = 1e3 * np.finfo(float).eps * np.linalg.cond(V) * max(1.0, float(np.max(np.abs(phi_eig))))
    assert float(np.max(np.abs(d.phi - phi_eig.real))) <= tol_phi
    assert d.intensity_s0_v2_per_hz == 0.5


@pytest.mark.parametrize("delta", [3e-5, 5e-4, 1e-2])
def test_qd_output_invariants_on_scipy_realization(delta):
    ch, zpk, _ = _build(QD_SPEC)
    As, Bs, Cs, Ds = _scipy_ss(zpk("mixer"))
    assert Ds == 0.0
    e = 2e-9
    s0 = 0.5 * e * e
    Qs, err = _qd_quad_vec(As, Bs, s0, delta)
    v1 = float(Cs @ Qs @ Cs)                                   # Var y(delta) from rest (realization invariant)
    v2 = float(Cs @ expm(As * delta) @ Qs @ Cs)                # E[y(2 delta) y(delta)] from rest (invariant)
    d = NP.discretize(ch, delta, density_v_per_sqrt_hz=e, plane="mixer")
    C = np.asarray(IC.combined_state_space(ch, "mixer").C)
    tol_scale = float(np.sum(np.abs(Cs))) ** 2 * (10.0 * float(err)) + 1e-8 * abs(v1)   # |C E C^T| <= ||C||_1^2 max|E|
    assert abs(float(C @ d.q_d @ C) - v1) <= tol_scale
    assert abs(float(C @ d.phi @ d.q_d @ C) - v2) <= tol_scale + 1e-8 * abs(v2)
    sp = NP.sample_path(ch, np.array([0.0, delta]), density_v_per_sqrt_hz=e, plane="mixer", seed=4, start="rest")
    assert sp.instantaneous_variance_v2[0] == 0.0
    assert abs(sp.instantaneous_variance_v2[1] - v1) <= tol_scale


def test_rest_start_variance_nonuniform_closed_form_rc():
    fc, G, e = 1e3, 1.5, 1e-8
    tau = 1.0 / (TWO_PI * fc)
    g = np.random.default_rng(12345)
    steps = g.uniform(0.01, 3.0, 400) * tau
    steps[[50, 200, 333]] = 50.0 * tau                       # a few very long steps (doubling path)
    t = 0.123 + np.concatenate([[0.0], np.cumsum(steps)])
    ch = IC.IFChain(lpf=F.design("rc", 1, fc), gain_v=G)
    sp = NP.sample_path(ch, t, density_v_per_sqrt_hz=e, seed=5, start="rest")
    sig2 = e * e * G * G * (math.pi / 2.0) * fc
    want = sig2 * -np.expm1(-2.0 * (t - t[0]) / tau)
    assert sp.instantaneous_variance_v2[0] == 0.0
    assert np.all(np.abs(sp.instantaneous_variance_v2 - want) <= 1e-10 * want + 1e-300)


def test_rest_start_variance_nonuniform_butterworth_scipy_realization():
    spec = dict(lpf=("butterworth", 4, 2e3), gain=1.0)
    ch, zpk, _ = _build(spec)
    As, Bs, Cs, _ = _scipy_ss(zpk("amplifier_input"))
    e = 1e-8
    s0 = 0.5 * e * e
    t = np.array([0.0, 7e-6, 4.1e-5, 2.3e-4, 2.5e-4, 1.9e-3])
    sp = NP.sample_path(ch, t, density_v_per_sqrt_hz=e, seed=6, start="rest")
    h2 = lambda s: float(Cs @ expm(As * s) @ Bs) ** 2      # noqa: E731  impulse response of scipy's realization
    for k in range(1, t.size):
        val, err = quad(h2, 0.0, t[k] - t[0], epsabs=0.0, epsrel=1e-12, limit=500)
        want = s0 * val
        assert abs(sp.instantaneous_variance_v2[k] - want) <= s0 * 10.0 * err + 1e-9 * want


def test_stationary_start_constant_variance_and_no_warm_up():
    ch, _, _ = _build(dict(lpf=("chebyshev1", 3, 5e3, 1.0), gain=2.0))
    sp = NP.sample_path(ch, np.linspace(0.0, 1e-3, 50), density_v_per_sqrt_hz=1e-9, seed=7, start="stationary")
    assert np.all(sp.instantaneous_variance_v2 == sp.variance_v2)
    assert not np.any(sp.warm_up)


@pytest.mark.parametrize("tol", [1e-3, 1e-6])
def test_warm_up_mask_rest_start_rc(tol):
    fc = 1e3
    tau = 1.0 / (TWO_PI * fc)
    t = np.arange(200) * 0.13 * tau
    sp = NP.sample_path(F.design("rc", 1, fc), t, density_v_per_sqrt_hz=1e-8, seed=8, start="rest",
                        warm_up_tolerance=tol)
    deficit = np.exp(-2.0 * (t - t[0]) / tau)                 # closed-form variance deficit fraction
    assert np.min(np.abs(deficit - tol) / tol) > 1e-6         # no borderline sample on this grid
    last = int(np.nonzero(deficit > tol)[0][-1])
    want = np.zeros(t.size, bool)
    want[:last + 1] = True
    assert np.array_equal(sp.warm_up, want)


def test_warm_up_mask_oscillatory_chain_is_prefix_of_independent_deficit():
    spec = dict(lpf=("chebyshev1", 4, 3e3, 2.0), gain=1.0)
    ch, zpk, _ = _build(spec)
    As, Bs, Cs, _ = _scipy_ss(zpk("amplifier_input"))
    Ps = solve_continuous_lyapunov(As, -0.5 * np.outer(Bs, Bs))
    sig2 = float(Cs @ Ps @ Cs)
    t = np.linspace(0.0, 3e-3, 301)
    tol = 1e-3
    # deficit of Var y(t) from rest = C e^{At} P e^{A^T t} C^T (P(t) = P - e^{At} P e^{A^T t}), scipy's realization
    deficit = np.array([float(Cs @ expm(As * x) @ Ps @ expm(As * x).T @ Cs) for x in t]) / sig2
    viol = np.nonzero(deficit > tol)[0]
    assert np.min(np.abs(deficit - tol) / tol) > 1e-6
    want = np.zeros(t.size, bool)
    want[:viol[-1] + 1] = True
    sp = NP.sample_path(ch, t, density_v_per_sqrt_hz=1.0, seed=9, start="rest", warm_up_tolerance=tol)
    assert np.array_equal(sp.warm_up, want)
    # d/dt deficit = -S0 h(t)^2 <= 0 (variance from rest = S0 int_0^t h^2): the threshold set is a prefix
    assert np.all(np.diff(deficit) <= 1e-12)
    assert np.array_equal(want, deficit > tol)


# -------------------------------------------------------------------------------------- deterministic: RNG, labels
def test_seed_reproducibility_bitwise_and_different_seeds_differ(monkeypatch):
    ch, _, _ = _build(dict(lpf=("butterworth", 3, 2e3), gain=2.0))
    t = np.linspace(0.0, 5e-3, 400)
    a = NP.sample_path(ch, t, density_v_per_sqrt_hz=1e-9, seed=42, start="stationary")
    b = NP.sample_path(ch, t, density_v_per_sqrt_hz=1e-9, seed=42, start="stationary")
    c = NP.sample_path(ch, t, density_v_per_sqrt_hz=1e-9, seed=43, start="stationary")
    assert a.noise_v.tobytes() == b.noise_v.tobytes()
    assert a.final_state.tobytes() == b.final_state.tobytes()
    assert np.mean(a.noise_v != c.noise_v) > 0.99
    assert a.seed == 42 and c.seed == 43 and "PCG64" in a.rng
    monkeypatch.setattr(NP, "NORMAL_CHUNK", 7)                  # chunking must not change the stream order
    d = NP.sample_path(ch, t, density_v_per_sqrt_hz=1e-9, seed=42, start="stationary")
    assert d.noise_v.tobytes() == a.noise_v.tobytes()


def test_rest_start_first_sample_zero_and_shapes():
    sp = NP.sample_path(F.design("rc", 1, 1e3), np.array([0.0, 1e-4, 3e-4]), density_v_per_sqrt_hz=1e-8, seed=10,
                        start="rest", n_paths=5)
    assert sp.noise_v.shape == (5, 3)
    assert np.all(sp.noise_v[:, 0] == 0.0)
    assert sp.final_state.shape == (5, 1)
    assert sp.warm_up[0]


def test_labels_kinds_readonly():
    sp = NP.sample_path(F.design("rc", 1, 1e3), np.linspace(0, 1e-3, 10), density_v_per_sqrt_hz=1e-8, seed=11,
                        band_edge_hz=5e3)
    assert sp.label == "SYNTHETIC"
    assert sp.kinds["noise_v"] == "realization" and sp.kinds["variance_v2"] == "expected_value"
    assert sp.kinds["warm_up"] == "indicator"
    assert "ONE-SIDED" in sp.conventions["sides"] and "S0 = e^2/2" in sp.conventions["sides"]
    assert "PROJECT ASSUMPTION" in sp.conventions["gaussianity"]
    for arr in (sp.noise_v, sp.t_s, sp.warm_up, sp.instantaneous_variance_v2, sp.final_state,
                sp.stationary_state_covariance):
        with pytest.raises(ValueError):
            arr[...] = 0
    assert sp.scope and sp.validity_note


# ------------------------------------------------------------------------------------------------------ refusals
def _hp():
    return F.design("butterworth", 2, 100.0, kind="highpass")


@pytest.mark.parametrize("chain,plane", [
    (IC.IFChain(hpf=F.design("butterworth", 2, 100.0, kind="highpass")), "mixer"),
    (IC.IFChain(hpf=F.design("butterworth", 2, 100.0, kind="highpass")), "amplifier_input"),
    (IC.IFChain(), "mixer"),
    (F.design("rc", 1, 100.0, kind="highpass"), "mixer"),
])
def test_refuses_non_strictly_proper_chain(chain, plane):
    with pytest.raises(ValueError, match="strictly proper"):
        NP.sample_path(chain, np.array([0.0, 1.0]), density_v_per_sqrt_hz=1e-9, plane=plane, seed=1)
    with pytest.raises(ValueError, match="strictly proper"):
        NP.discretize(chain, 1e-3, density_v_per_sqrt_hz=1e-9, plane=plane)


@pytest.mark.parametrize("kw", [
    dict(t_s=np.array([0.0, 1.0, 1.0])), dict(t_s=np.array([0.0, 2.0, 1.0])), dict(t_s=np.array([0.0, np.nan])),
    dict(t_s=np.zeros((2, 2))), dict(t_s=np.array([])), dict(t_s=np.array([0.0, 1.0]) + 0j),
    dict(density_v_per_sqrt_hz=-1e-9), dict(density_v_per_sqrt_hz=float("nan")), dict(density_v_per_sqrt_hz=True),
    dict(seed=None), dict(seed=-1), dict(seed=True), dict(seed=1.5), dict(plane="rf"), dict(start="periodic"),
    dict(n_paths=0), dict(warm_up_tolerance=0.0), dict(warm_up_tolerance=1.0), dict(band_edge_hz=0.0),
    dict(band_edge_hz=-5.0), dict(white_tolerance=0.1, band_edge_hz=3e3),
])
def test_sample_path_refusals(kw):
    base = dict(t_s=np.linspace(0.0, 1e-3, 5), density_v_per_sqrt_hz=1e-9, seed=1)
    base.update(kw)
    t = base.pop("t_s")
    with pytest.raises(ValueError):
        NP.sample_path(F.design("rc", 1, 1e3), t, **base)


def test_memory_guard(monkeypatch):
    monkeypatch.setattr(NP, "MAX_OUTPUT_ELEMENTS", 99)
    with pytest.raises(ValueError, match="memory"):
        NP.sample_path(F.design("rc", 1, 1e3), np.arange(10.0), density_v_per_sqrt_hz=1e-9, seed=1, n_paths=10)


def test_discretize_refuses_bad_step():
    for d in (0.0, -1e-3, float("inf")):
        with pytest.raises(ValueError):
            NP.discretize(F.design("rc", 1, 1e3), d, density_v_per_sqrt_hz=1e-9)


# ------------------------------------------------------------------------------------- white-approximation fraction
@pytest.mark.parametrize("ratio", [3.0, 30.0])
def test_white_fraction_rc_closed_form(ratio):
    fc = 1e3
    sp = NP.sample_path(F.design("rc", 1, fc), np.array([0.0]), density_v_per_sqrt_hz=1e-9, seed=1,
                        band_edge_hz=ratio * fc)
    want = 1.0 - (2.0 / math.pi) * math.atan(ratio)           # int_{fe}^inf / int_0^inf of 1/(1+(f/fc)^2)
    assert abs(sp.white_approximation_error_fraction - want) <= 1e-8 * want


def test_white_fraction_bandpass_quadrature_and_refusal():
    ch, zpk, corners = _build(BP_SPEC)
    fe = 12e3
    h2 = lambda f: float(abs(_h(zpk("mixer"), f)[0]) ** 2)    # noqa: E731
    tail, et = _int_from(h2, fe, corners)
    tot, eo = _h2_integral(zpk("mixer"), corners)
    want = tail / tot
    sp = NP.sample_path(ch, np.array([0.0]), density_v_per_sqrt_hz=1e-9, plane="mixer", seed=1, band_edge_hz=fe)
    assert abs(sp.white_approximation_error_fraction - want) <= 1e-7 * want + 10.0 * (et + eo) / tot
    with pytest.raises(ValueError, match="white_tolerance"):
        NP.sample_path(ch, np.array([0.0]), density_v_per_sqrt_hz=1e-9, plane="mixer", seed=1, band_edge_hz=fe,
                       white_tolerance=0.5 * want)
    ok = NP.sample_path(ch, np.array([0.0]), density_v_per_sqrt_hz=1e-9, plane="mixer", seed=1, band_edge_hz=fe,
                        white_tolerance=2.0 * want)
    assert ok.white_approximation_error_fraction == sp.white_approximation_error_fraction
    none = NP.sample_path(ch, np.array([0.0]), density_v_per_sqrt_hz=1e-9, plane="mixer", seed=1)
    assert none.white_approximation_error_fraction is None


# ---------------------------------------------------------------------------------------------------------- I/Q
@pytest.mark.parametrize("rho_in", [0.6, -0.35, 0.0])
def test_iq_exact_covariance_vs_quadrature(rho_in):
    s_ii, s_qq = 2e-16, 0.7e-16
    s_iq = rho_in * math.sqrt(s_ii * s_qq)
    chi, zi, ci = _build(dict(hpf=("rc", 1, 50.0), lpf=("butterworth", 3, 8e3), gain=2.0))
    chq, zq, cq = _build(dict(hpf=("rc", 1, 60.0), lpf=("butterworth", 3, 9e3), gain=2.3))
    iq = NP.iq_sample_paths(chi, chq, np.array([0.0, 1e-4]), s_ii_v2_per_hz=s_ii, s_qq_v2_per_hz=s_qq,
                            s_iq_v2_per_hz=s_iq, seed=12, start="stationary")
    vi, ei = _h2_integral(zi("mixer"), ci)
    vq, eq = _h2_integral(zq("mixer"), cq)
    assert abs(iq.variance_i_v2 - 2.0 * s_ii * vi) <= (1e-8 + 50 * ei / vi) * 2.0 * s_ii * vi
    assert abs(iq.variance_q_v2 - 2.0 * s_qq * vq) <= (1e-8 + 50 * eq / vq) * 2.0 * s_qq * vq
    hi, hq = zi("mixer"), zq("mixer")
    x, ex = _int_0_inf(lambda f: float((_h(hi, f)[0] * np.conj(_h(hq, f)[0])).real), ci + cq)
    want = 2.0 * s_iq * x
    scale = math.sqrt(iq.variance_i_v2 * iq.variance_q_v2)
    assert abs(iq.covariance_iq_v2 - want) <= 1e-8 * scale + 50.0 * abs(2.0 * s_iq) * ex
    if rho_in == 0.0:
        assert abs(iq.covariance_iq_v2) <= 1e-12 * scale
    assert iq.kinds["i_v"] == "realization" and iq.kinds["covariance_iq_v2"] == "expected_value"


@pytest.mark.parametrize("s_iq", [1e-17 + 1e-18j, np.array([1e-17, 2e-17]), 2e-16, float("nan")])
def test_iq_refusals(s_iq):
    with pytest.raises(ValueError):
        NP.iq_sample_paths(F.design("rc", 1, 1e3), F.design("rc", 1, 1e3), np.array([0.0, 1e-3]),
                           s_ii_v2_per_hz=1e-16, s_qq_v2_per_hz=1e-16, s_iq_v2_per_hz=s_iq, seed=1)


def test_iq_complex_with_zero_imaginary_part_accepted_and_rest_warm_up():
    iq = NP.iq_sample_paths(F.design("rc", 1, 1e3), F.design("rc", 1, 2e3), np.linspace(0, 2e-3, 30),
                            s_ii_v2_per_hz=1e-16, s_qq_v2_per_hz=1e-16, s_iq_v2_per_hz=3e-17 + 0j, seed=1)
    assert iq.s_iq_v2_per_hz == 3e-17
    assert iq.start == "rest" and iq.warm_up[0] and iq.i_v[0] == 0.0 and iq.q_v[0] == 0.0
    # slowest branch (RC 1 kHz): deficit e^{-2t/tau} <= 1e-3 after t = 3.45 tau = 0.55 ms
    tau = 1.0 / (TWO_PI * 1e3)
    t = iq.t_s
    last = int(np.nonzero(np.exp(-2 * t / tau) > 1e-3)[0][-1])
    assert np.array_equal(np.nonzero(iq.warm_up)[0], np.arange(last + 1))


# ------------------------------------------------------------------------------------------------- observable IF
def test_observable_single_source_equals_sample_path_bitwise():
    ch = IC.IFChain(lpf=F.design("rc", 1, 1e3), gain_v=2.0)
    t = np.linspace(0.0, 2e-3, 101)
    det = 1e-7 * np.sin(TWO_PI * 300.0 * t)
    src = NP.WhiteNoiseSource("additive", "mixer", 3e-9, "additive_if")
    ob = NP.observable_if(ch, t, det, sources=(src,), seed=77, deterministic_provenance="test array")
    sp = NP.sample_path(ch, t, density_v_per_sqrt_hz=3e-9, plane="mixer", seed=77)
    assert ob.noise_v.tobytes() == sp.noise_v.tobytes()
    assert ob.observable_v.tobytes() == (det + sp.noise_v).tobytes()
    assert ob.deterministic_v.tobytes() == det.tobytes()
    assert ob.kinds["deterministic_v"] == "deterministic_value"
    assert ob.kinds["observable_v"] == "realization" and ob.seed == 77
    assert np.array_equal(ob.noise_warm_up, sp.warm_up)
    want = 9e-18 * 4.0 * (math.pi / 2.0) * 1e3
    assert abs(ob.noise_variance_v2 - want) <= 1e-12 * want


def test_observable_masks_stay_masked():
    t = np.linspace(0.0, 1e-3, 20)
    det = np.zeros(20)
    det[[3, 4, 11]] = np.nan
    ob = NP.observable_if(F.design("rc", 1, 1e3), t, det, sources=(NP.WhiteNoiseSource("a", "mixer", 1e-9,
                                                                                       "additive_if"),),
                          seed=5, deterministic_provenance="masked test")
    assert np.array_equal(np.nonzero(ob.masked)[0], [3, 4, 11])
    assert np.all(np.isnan(ob.observable_v[[3, 4, 11]]))
    assert np.all(np.isfinite(ob.observable_v[~ob.masked]))


def test_observable_two_sources_variance_and_order():
    a, b, G = 100.0, 3e3, 5.0
    ch = IC.IFChain(hpf=F.design("rc", 1, a, kind="highpass"), gain_v=G, lpf=F.design("rc", 1, b),
                    e_n_v_per_sqrt_hz=2e-9)
    em = 4e-9
    s1 = NP.WhiteNoiseSource("mixer additive", "mixer", em, "additive_if")
    s2 = NP.amplifier_source(ch)
    t = np.linspace(0.0, 1e-2, 50)
    ob = NP.observable_if(ch, t, np.zeros(50), sources=(s1, s2), seed=3, deterministic_provenance="zeros",
                          start="stationary")
    want = em * em * G * G * (math.pi / 2.0) * b * b / (a + b) + 4e-18 * G * G * (math.pi / 2.0) * b
    assert abs(ob.noise_variance_v2 - want) <= 1e-11 * want
    ob2 = NP.observable_if(ch, t, np.zeros(50), sources=(s1, s2), seed=3, deterministic_provenance="zeros",
                           start="stationary")
    assert ob2.noise_v.tobytes() == ob.noise_v.tobytes()
    ob3 = NP.observable_if(ch, t, np.zeros(50), sources=(s2, s1), seed=3, deterministic_provenance="zeros",
                           start="stationary")
    assert ob3.noise_v.tobytes() != ob.noise_v.tobytes()
    assert ob3.noise_variance_v2 == pytest.approx(ob.noise_variance_v2, rel=1e-14)


def test_observable_from_result_object_and_refusals():
    t = np.linspace(0.0, 1e-3, 10)
    res = SimpleNamespace(output_v=np.ones(10) * 1e-6, t_s=t, kinds={"output_v": "deterministic_value"},
                          warm_up=np.arange(10) < 3)
    src = (NP.WhiteNoiseSource("a", "mixer", 1e-9, "additive_if"),)
    ob = NP.observable_if(F.design("rc", 1, 1e3), t, res, sources=src, seed=1, deterministic_provenance="6.2a")
    assert np.array_equal(ob.deterministic_warm_up, np.arange(10) < 3)
    assert ob.kinds["deterministic_v"] == "deterministic_value"
    with pytest.raises(ValueError):
        NP.observable_if(F.design("rc", 1, 1e3), t + 1.0, res, sources=src, seed=1, deterministic_provenance="x")
    with pytest.raises(ValueError):
        NP.observable_if(F.design("rc", 1, 1e3), t, res, sources=src, seed=1, deterministic_provenance="x",
                         deterministic_kind="estimate")
    for bad in (np.ones(10) + 0j, np.ones(9)):
        with pytest.raises(ValueError):
            NP.observable_if(F.design("rc", 1, 1e3), t, bad, sources=src, seed=1, deterministic_provenance="x")
    with pytest.raises(ValueError):
        NP.observable_if(F.design("rc", 1, 1e3), t, np.ones(10), sources=src, seed=1, deterministic_provenance=" ")
    with pytest.raises(ValueError):
        NP.observable_if(F.design("rc", 1, 1e3), t, np.ones(10), sources=src, seed=1, deterministic_provenance="x",
                         deterministic_kind="realization")
    with pytest.raises(ValueError):
        NP.observable_if(F.design("rc", 1, 1e3), t, np.ones(10), sources=(), seed=1, deterministic_provenance="x")


# ------------------------------------------------------------------------------------------------------ filtered SNR
R_IF = 50.0


def test_snr_tone_rc_closed_form():
    fc, G, e = 1e3, 3.0, 2e-9
    ch = IC.IFChain(lpf=F.design("rc", 1, fc), gain_v=G)
    c = 1e-6 * complex(math.cos(0.3), math.sin(0.3))
    src = (NP.WhiteNoiseSource("additive", "mixer", e, "additive_if"),)
    for fb in (500.0, -500.0):
        s = NP.filtered_snr(ch, case="tone", lo="cw", r_if_ohm=R_IF, noise=src, f_b_hz=fb, amplitude_v=c)
        S = G * G * abs(c) ** 2 / (1.0 + (500.0 / fc) ** 2) / (2.0 * R_IF)
        sig2 = e * e * G * G * (math.pi / 2.0) * fc
        assert s.status == "EVALUATED"
        assert abs(s.signal_power_w - S) <= 1e-12 * S
        assert abs(s.noise_power_w - sig2 / R_IF) <= 1e-12 * sig2 / R_IF
        assert abs(s.snr - S * R_IF / sig2) <= 1e-12 * S * R_IF / sig2
        assert abs(s.snr_db - 10.0 * math.log10(S * R_IF / sig2)) <= 1e-10
        assert s.plane == "chain_output" and s.signal_input_plane == "mixer"
        assert s.included_noise == ("additive",)
        for x in NP.ALWAYS_EXCLUDED:
            assert x in s.excluded_noise
        assert "NOT the total receiver SNR" in s.snr_label


def test_snr_tone_bandpass_two_sources_closed_form():
    a, b, G, em, en = 100.0, 3e3, 5.0, 4e-9, 2e-9
    ch = IC.IFChain(hpf=F.design("rc", 1, a, kind="highpass"), gain_v=G, lpf=F.design("rc", 1, b),
                    e_n_v_per_sqrt_hz=en)
    fb, c = 1e3, 2e-7
    src = (NP.WhiteNoiseSource("mixer additive", "mixer", em, "additive_if"), NP.amplifier_source(ch))
    s = NP.filtered_snr(ch, case="tone", lo="cw", r_if_ohm=R_IF, noise=src, f_b_hz=fb, amplitude_v=c)
    h2 = G * G * (fb / a) ** 2 / (1 + (fb / a) ** 2) / (1 + (fb / b) ** 2)
    S = h2 * c * c / (2 * R_IF)
    sig2 = em * em * G * G * (math.pi / 2) * b * b / (a + b) + en * en * G * G * (math.pi / 2) * b
    assert abs(s.signal_power_w - S) <= 1e-11 * S
    assert abs(s.noise_variance_v2 - sig2) <= 1e-11 * sig2
    assert abs(s.snr - S * R_IF / sig2) <= 1e-11 * S * R_IF / sig2
    assert set(s.included_categories) == {"additive_if", "amplifier"}
    assert "converted_rf noise (not supplied)" in s.excluded_noise


def test_snr_dc_case_and_leakage_reported_separately():
    G, d, L = 4.0, 3e-6, 5e-5
    lp = IC.IFChain(lpf=F.design("rc", 1, 1e3), gain_v=G)
    src = (NP.WhiteNoiseSource("additive", "mixer", 1e-9, "additive_if"),)
    s1 = NP.filtered_snr(lp, case="dc", lo="cw", r_if_ohm=R_IF, noise=src, dc_v=d, leakage_dc_v=L)
    s2 = NP.filtered_snr(lp, case="dc", lo="cw", r_if_ohm=R_IF, noise=src, dc_v=d, leakage_dc_v=10 * L)
    assert abs(s1.signal_power_w - (G * d) ** 2 / R_IF) <= 1e-12 * (G * d) ** 2 / R_IF
    assert s1.signal_power_w == s2.signal_power_w                 # leakage DC is never signal
    br = s1.per_branch["real"]
    assert abs(br["leakage_dc_output_v"] - G * L) <= 1e-12 * G * L
    assert abs(br["leakage_dc_power_w"] - (G * L) ** 2 / R_IF) <= 1e-12 * (G * L) ** 2 / R_IF
    bp = IC.IFChain(hpf=F.design("rc", 1, 10.0, kind="highpass"), gain_v=G, lpf=F.design("rc", 1, 1e3))
    s3 = NP.filtered_snr(bp, case="dc", lo="cw", r_if_ohm=R_IF, noise=src, dc_v=d, leakage_dc_v=L)
    assert s3.signal_power_w == 0.0 and s3.snr == 0.0             # the HPF removes the DC (H(0) = 0)
    assert s3.per_branch["real"]["leakage_dc_output_v"] == 0.0


def test_snr_iq_pair_full_g():
    ci_, cq_ = 1e-6, 0.4e-6 * 1j
    chi = IC.IFChain(lpf=F.design("rc", 1, 1e3), gain_v=2.0)
    chq = IC.IFChain(lpf=F.design("rc", 1, 1.5e3), gain_v=2.2)
    ei, eq = 1e-9, 3e-9
    fb = 400.0
    s = NP.filtered_snr(chi, case="tone", lo="cw", r_if_ohm=R_IF, f_b_hz=fb, amplitude_v=ci_,
                        noise=(NP.WhiteNoiseSource("I add", "mixer", ei, "additive_if"),), chain_q=chq,
                        amplitude_q_v=cq_, noise_q=(NP.WhiteNoiseSource("Q add", "mixer", eq, "additive_if"),))
    SI = 4.0 * abs(ci_) ** 2 / (1 + (fb / 1e3) ** 2) / (2 * R_IF)
    SQ = 2.2 ** 2 * abs(cq_) ** 2 / (1 + (fb / 1.5e3) ** 2) / (2 * R_IF)
    vI = ei * ei * 4.0 * (math.pi / 2) * 1e3
    vQ = eq * eq * 2.2 ** 2 * (math.pi / 2) * 1.5e3
    pair = (SI + SQ) / ((vI + vQ) / R_IF)
    assert abs(s.snr - pair) <= 1e-11 * pair
    assert abs(s.per_branch["I"]["snr"] - SI * R_IF / vI) <= 1e-11 * SI * R_IF / vI
    assert abs(s.per_branch["Q"]["snr"] - SQ * R_IF / vQ) <= 1e-11 * SQ * R_IF / vQ
    mean_of_ratios = 0.5 * (SI * R_IF / vI + SQ * R_IF / vQ)
    assert abs(pair - mean_of_ratios) > 0.1 * pair                  # the pair is not a mean of branch SNRs
    assert s.branches == "iq" and "FULL" in s.iq_convention and "FULL-g" in s.snr_label
    assert set(s.included_noise) == {"I add", "Q add"}


def test_snr_not_evaluated_cases():
    ch = F.design("rc", 1, 1e3)
    s = NP.filtered_snr(ch, case="cw_respiration", lo="cw", r_if_ohm=R_IF)
    assert s.status == "NOT EVALUATED" and s.snr is None and "Stage 8" in s.reason
    s = NP.filtered_snr(ch, case="swept_lo_converted", lo="swept", r_if_ohm=R_IF)
    assert s.status == "NOT EVALUATED" and "6.4c" in s.reason and "OQ-5.5-1" in s.reason
    conv = (NP.WhiteNoiseSource("converted", "mixer", 1e-9, "converted_rf"),)
    s = NP.filtered_snr(ch, case="tone", lo="swept", r_if_ohm=R_IF, noise=conv, f_b_hz=100.0, amplitude_v=1e-6)
    assert s.status == "NOT EVALUATED" and s.snr is None and "6.4c" in s.reason
    s = NP.filtered_snr(ch, case="tone", lo="cw", r_if_ohm=R_IF, noise=conv, f_b_hz=100.0, amplitude_v=1e-6)
    assert s.status == "EVALUATED" and s.snr > 0 and "converted_rf" in s.included_categories


def test_snr_swept_additive_only_label():
    ch = F.design("rc", 1, 1e3)
    s = NP.filtered_snr(ch, case="tone", lo="swept", r_if_ohm=R_IF, f_b_hz=300.0, amplitude_v=1e-6,
                        noise=(NP.WhiteNoiseSource("additive", "mixer", 1e-9, "additive_if"),))
    assert s.status == "EVALUATED"
    assert s.snr_label.startswith("additive-noise-only FMCW")
    assert "NOT the total receiver SNR" in s.snr_label
    assert NP.SWEPT_CONVERTED_EXCLUDED in s.excluded_noise
    assert s.plane == "chain_output"


def test_snr_declared_variance_with_provenance():
    ch = IC.IFChain(lpf=F.design("rc", 1, 1e3), gain_v=2.0)
    dv = NP.DeclaredNoiseVariance(variance_v2=3e-12, provenance="6.4a if_noise filtered variance (example)",
                                  included_noise=("additive IF",), categories=("additive_if",))
    s = NP.filtered_snr(ch, case="tone", lo="cw", r_if_ohm=R_IF, noise=dv, f_b_hz=200.0, amplitude_v=1e-6)
    S = 4.0 * 1e-12 / (1 + 0.04) / (2 * R_IF)
    assert abs(s.snr - S / (3e-12 / R_IF)) <= 1e-11 * S / (3e-12 / R_IF)
    assert s.per_branch["real"]["noise_provenance"].startswith("6.4a")
    with pytest.raises(ValueError):
        NP.DeclaredNoiseVariance(variance_v2=3e-12, provenance="", included_noise=("a",), categories=("additive_if",))
    with pytest.raises(ValueError):
        NP.DeclaredNoiseVariance(variance_v2=3e-12, provenance="p", included_noise=("a",), categories=("thermal",))


@pytest.mark.parametrize("kw", [
    dict(case="tone", f_b_hz=0.0, amplitude_v=1e-6), dict(case="tone", f_b_hz=100.0),
    dict(case="dc", amplitude_v=1e-6, dc_v=1e-6), dict(case="dc"), dict(case="tone", f_b_hz=100.0, amplitude_v=1e-6,
                                                                        r_if_ohm=0.0),
    dict(case="beat", f_b_hz=100.0, amplitude_v=1e-6), dict(case="tone", lo="fmcw", f_b_hz=100.0, amplitude_v=1e-6),
    dict(case="tone", f_b_hz=100.0, amplitude_v=1e-6, amplitude_q_v=1e-6),
    dict(case="tone", f_b_hz=100.0, amplitude_v=1e-6, noise=None),
])
def test_snr_refusals(kw):
    base = dict(lo="cw", r_if_ohm=R_IF, noise=(NP.WhiteNoiseSource("a", "mixer", 1e-9, "additive_if"),))
    base.update(kw)
    with pytest.raises(ValueError):
        NP.filtered_snr(F.design("rc", 1, 1e3), **base)


def test_white_noise_source_validation():
    for kw in (dict(name=""), dict(plane="rf"), dict(density_v_per_sqrt_hz=-1.0), dict(category="flicker"),
               dict(band_edge_hz=0.0)):
        base = dict(name="a", plane="mixer", density_v_per_sqrt_hz=1e-9, category="additive_if")
        base.update(kw)
        with pytest.raises(ValueError):
            NP.WhiteNoiseSource(**base)
    # duplicate names (both sources valid on their own, so the refusal is the duplicate-name rule)
    with pytest.raises(ValueError, match="unique"):
        NP.white_output_variance(F.design("rc", 1, 1e3), (NP.WhiteNoiseSource("a", "mixer", 1e-9, "additive_if"),
                                                          NP.WhiteNoiseSource("a", "amplifier_input", 2e-9,
                                                                              "amplifier")))


@pytest.mark.parametrize("category,plane", [("amplifier", "mixer"), ("additive_if", "amplifier_input"),
                                            ("converted_rf", "amplifier_input")])
def test_category_plane_inconsistency_refused(category, plane):
    # R6.4b-06 / R6.0-15: e_n is referred to the amplifier input, Stage 5 noise to the mixer IF port
    with pytest.raises(ValueError, match="R6.0-15"):
        NP.WhiteNoiseSource("x", plane, 1e-9, category)


@pytest.mark.parametrize("case,lo", [("swept_lo_converted", "cw"), ("cw_respiration", "swept")])
def test_snr_contradictory_case_lo_refused(case, lo):
    with pytest.raises(ValueError, match="contradictory"):
        NP.filtered_snr(F.design("rc", 1, 1e3), case=case, lo=lo, r_if_ohm=R_IF)


# ============================================================================ review resolution (6.4b focused review)
# ---- R6.4b-01: the white-approximation fraction is carried into filtered_snr and observable_if
def _atan_tail(ratio):
    """int_{fe}^inf / int_0^inf of 1/(1+(f/fc)^2), fe = ratio fc (RC closed form)."""
    return 1.0 - (2.0 / math.pi) * math.atan(ratio)


def test_snr_carries_white_fraction_rc_arctan():
    fc, G, e, en = 1e3, 2.0, 2e-9, 1e-9
    ch = IC.IFChain(lpf=F.design("rc", 1, fc), gain_v=G, e_n_v_per_sqrt_hz=en)
    src = NP.WhiteNoiseSource("additive", "mixer", e, "additive_if", band_edge_hz=1e3)
    kw = dict(case="tone", lo="cw", r_if_ohm=R_IF, f_b_hz=300.0, amplitude_v=1e-6)
    s = NP.filtered_snr(ch, noise=(src,), **kw)
    want = _atan_tail(1.0)                                     # = 0.5 exactly
    assert abs(want - 0.5) <= 1e-15
    assert abs(s.white_approximation_error_fraction - want) <= 1e-8 * want
    br = s.per_branch["real"]
    assert abs(br["white_approximation_error_fraction"] - want) <= 1e-8 * want
    assert abs(br["white_approximation_error_fraction_per_source"]["additive"] - want) <= 1e-8 * want
    assert br["band_edges_hz"]["additive"] == 1e3
    assert s.kinds["white_approximation_error_fraction"] == "estimate"
    assert "white-input model" in s.snr_label and "F = 0.5" in s.snr_label and "1/(1 - F) = 2" in s.snr_label
    # two sources, one white to infinity (f = 0 by declaration): F = f_A v_A / (v_A + v_B) (closed forms)
    srcA = NP.WhiteNoiseSource("additive", "mixer", e, "additive_if", band_edge_hz=3e3)
    s2 = NP.filtered_snr(ch, noise=(srcA, NP.amplifier_source(ch)), **kw)
    vA = e * e * G * G * (math.pi / 2.0) * fc
    vB = en * en * G * G * (math.pi / 2.0) * fc
    Fw = _atan_tail(3.0) * vA / (vA + vB)
    assert abs(s2.white_approximation_error_fraction - Fw) <= 1e-8 * Fw
    assert s2.per_branch["real"]["white_approximation_error_fraction_per_source"]["IF amplifier e_n"] is None
    assert f"{1.0 / (1.0 - Fw):.6g}" in s2.snr_label
    # white_tolerance refusal path of filtered_snr
    with pytest.raises(ValueError, match="white_tolerance"):
        NP.filtered_snr(ch, noise=(src,), white_tolerance=0.4, **kw)
    ok = NP.filtered_snr(ch, noise=(src,), white_tolerance=0.6, **kw)
    assert ok.white_approximation_error_fraction == s.white_approximation_error_fraction
    # no band edge: no fraction, and the label says the input is white over all frequencies by declaration
    s0 = NP.filtered_snr(ch, noise=(NP.WhiteNoiseSource("additive", "mixer", e, "additive_if"),), **kw)
    assert s0.white_approximation_error_fraction is None
    assert "white over all frequencies by declaration" in s0.snr_label


def test_snr_white_fraction_iq_pair_aggregate():
    # pair aggregate F = (f_I v_I + f_Q v_Q) / (v_I + v_Q), both branches RC (closed forms)
    chi = IC.IFChain(lpf=F.design("rc", 1, 1e3), gain_v=2.0)
    chq = IC.IFChain(lpf=F.design("rc", 1, 1.5e3), gain_v=2.2)
    ei, eq = 1e-9, 3e-9
    s = NP.filtered_snr(chi, case="tone", lo="cw", r_if_ohm=R_IF, f_b_hz=400.0, amplitude_v=1e-6,
                        noise=(NP.WhiteNoiseSource("I add", "mixer", ei, "additive_if", band_edge_hz=2e3),),
                        chain_q=chq, amplitude_q_v=1e-6,
                        noise_q=(NP.WhiteNoiseSource("Q add", "mixer", eq, "additive_if", band_edge_hz=6e3),))
    vI = ei * ei * 4.0 * (math.pi / 2) * 1e3
    vQ = eq * eq * 2.2 ** 2 * (math.pi / 2) * 1.5e3
    fI, fQ = _atan_tail(2.0), _atan_tail(4.0)
    want = (fI * vI + fQ * vQ) / (vI + vQ)
    assert abs(s.white_approximation_error_fraction - want) <= 1e-8 * want
    assert abs(s.per_branch["I"]["white_approximation_error_fraction"] - fI) <= 1e-8 * fI
    assert abs(s.per_branch["Q"]["white_approximation_error_fraction"] - fQ) <= 1e-8 * fQ


def test_snr_declared_variance_white_fraction_unknown_or_declared():
    ch = IC.IFChain(lpf=F.design("rc", 1, 1e3), gain_v=2.0)
    kw = dict(case="tone", lo="cw", r_if_ohm=R_IF, f_b_hz=200.0, amplitude_v=1e-6)
    dv = NP.DeclaredNoiseVariance(variance_v2=3e-12, provenance="6.4a example", included_noise=("a",),
                                  categories=("additive_if",))
    s = NP.filtered_snr(ch, noise=dv, **kw)
    assert s.white_approximation_error_fraction is None and "UNKNOWN" in s.snr_label
    dv2 = NP.DeclaredNoiseVariance(variance_v2=3e-12, provenance="6.4a example", included_noise=("a",),
                                   categories=("additive_if",), white_approximation_error_fraction=0.2)
    s2 = NP.filtered_snr(ch, noise=dv2, **kw)
    assert s2.white_approximation_error_fraction == 0.2 and "(declared)" in s2.snr_label
    with pytest.raises(ValueError, match="white_tolerance"):
        NP.filtered_snr(ch, noise=dv2, white_tolerance=0.1, **kw)
    with pytest.raises(ValueError):
        NP.DeclaredNoiseVariance(variance_v2=3e-12, provenance="p", included_noise=("a",),
                                 categories=("additive_if",), white_approximation_error_fraction=1.5)


def test_snr_white_tolerance_refuses_a_declared_branch_hidden_in_the_aggregate():
    # white_tolerance applies to EACH declared branch fraction, not only to the aggregate: I declared f = 0.2 with a
    # tiny variance, Q white (f = 0) with a large one, so the aggregate F = 0.2 v_I / (v_I + v_Q) ~ 3e-7 < 0.1
    ch = IC.IFChain(lpf=F.design("rc", 1, 1e3), gain_v=2.0)
    dv = NP.DeclaredNoiseVariance(variance_v2=1e-14, provenance="6.4a example", included_noise=("a",),
                                  categories=("additive_if",), white_approximation_error_fraction=0.2)
    eq = 1e-6
    kw = dict(case="tone", lo="cw", r_if_ohm=R_IF, f_b_hz=200.0, amplitude_v=1e-6, noise=dv, chain_q=ch,
              amplitude_q_v=1e-6, noise_q=(NP.WhiteNoiseSource("Q add", "mixer", eq, "additive_if"),))
    s = NP.filtered_snr(ch, **kw)
    vq = eq * eq * 4.0 * (math.pi / 2.0) * 1e3                  # RC closed form
    want = 0.2 * 1e-14 / (1e-14 + vq)
    assert abs(s.white_approximation_error_fraction - want) <= 1e-9 * want
    assert want < 0.1
    with pytest.raises(ValueError, match="declared variance"):
        NP.filtered_snr(ch, white_tolerance=0.1, **kw)


def test_observable_carries_white_fraction_and_refuses():
    fc, G = 1e3, 2.0
    ch = IC.IFChain(lpf=F.design("rc", 1, fc), gain_v=G)
    eA, eB = 3e-9, 2e-9
    sA = NP.WhiteNoiseSource("add", "mixer", eA, "additive_if", band_edge_hz=3e3)
    sB = NP.WhiteNoiseSource("amp", "amplifier_input", eB, "amplifier")
    t = np.linspace(0.0, 2e-3, 41)
    ob = NP.observable_if(ch, t, np.zeros(41), sources=(sA, sB), seed=21, deterministic_provenance="zeros",
                          start="stationary")
    fA = _atan_tail(3.0)
    assert abs(ob.white_approximation_error_fraction["add"] - fA) <= 1e-8 * fA
    assert ob.white_approximation_error_fraction["amp"] is None
    vA, vB = eA * eA * G * G * (math.pi / 2) * fc, eB * eB * G * G * (math.pi / 2) * fc
    want = fA * vA / (vA + vB)
    assert abs(ob.white_approximation_error_fraction_total - want) <= 1e-8 * want
    assert ob.kinds["white_approximation_error_fraction"] == "estimate"
    with pytest.raises(ValueError, match="white_tolerance"):
        NP.observable_if(ch, t, np.zeros(41), sources=(sA, sB), seed=21, deterministic_provenance="zeros",
                         white_tolerance=0.5 * fA)
    none = NP.observable_if(ch, t, np.zeros(41), sources=(sB,), seed=21, deterministic_provenance="zeros")
    assert none.white_approximation_error_fraction_total is None


def test_white_tolerance_refusal_iq_and_output_variance():
    # R6.4b-04 (ii): the refusal path in iq_sample_paths and white_output_variance (RC tail at f_e = fc is 0.5)
    rc = F.design("rc", 1, 1e3)
    with pytest.raises(ValueError, match="white_tolerance"):
        NP.iq_sample_paths(rc, rc, np.array([0.0, 1e-3]), s_ii_v2_per_hz=1e-16, s_qq_v2_per_hz=1e-16,
                           s_iq_v2_per_hz=0.0, seed=1, band_edge_hz=1e3, white_tolerance=0.4)
    ok = NP.iq_sample_paths(rc, rc, np.array([0.0, 1e-3]), s_ii_v2_per_hz=1e-16, s_qq_v2_per_hz=1e-16,
                            s_iq_v2_per_hz=0.0, seed=1, band_edge_hz=1e3, white_tolerance=0.6)
    assert abs(ok.white_approximation_error_fraction["I"] - 0.5) <= 1e-8
    src = (NP.WhiteNoiseSource("a", "mixer", 1e-9, "additive_if", band_edge_hz=1e3),)
    with pytest.raises(ValueError, match="white_tolerance"):
        NP.white_output_variance(rc, src, white_tolerance=0.4)
    assert abs(NP.white_output_variance(rc, src, white_tolerance=0.6).white_approximation_error_fraction["a"]
               - 0.5) <= 1e-8


# ---- R6.4b-04 (i): I/Q with branches of DIFFERENT state dimensions (block placement)
def test_iq_mismatched_state_dimensions_vs_quadrature():
    s_ii, s_qq = 1.5e-16, 0.8e-16
    s_iq = -0.7 * math.sqrt(s_ii * s_qq)
    chi, zi, ci = _build(dict(lpf=("rc", 1, 2e3), gain=1.5))
    chq, zq, cq = _build(dict(hpf=("rc", 1, 30.0), lpf=("butterworth", 4, 3e3), gain=-2.0))
    ni = IC.combined_state_space(chi, "mixer").A.shape[0]
    nq = IC.combined_state_space(chq, "mixer").A.shape[0]
    assert (ni, nq) == (1, 5)
    t = np.array([0.0, 2e-5, 1.3e-4, 7e-4, 4e-3])
    iq = NP.iq_sample_paths(chi, chq, t, s_ii_v2_per_hz=s_ii, s_qq_v2_per_hz=s_qq, s_iq_v2_per_hz=s_iq, seed=31,
                            start="rest")
    vi, ei = _h2_integral(zi("mixer"), ci)
    vq, eq = _h2_integral(zq("mixer"), cq)
    assert abs(iq.variance_i_v2 - 2 * s_ii * vi) <= (1e-8 + 50 * ei / vi) * 2 * s_ii * vi
    assert abs(iq.variance_q_v2 - 2 * s_qq * vq) <= (1e-8 + 50 * eq / vq) * 2 * s_qq * vq
    hi, hq = zi("mixer"), zq("mixer")
    x, ex = _int_0_inf(lambda f: float((_h(hi, f)[0] * np.conj(_h(hq, f)[0])).real), ci + cq)
    scale = math.sqrt(iq.variance_i_v2 * iq.variance_q_v2)
    assert abs(iq.covariance_iq_v2 - 2 * s_iq * x) <= 1e-8 * scale + 50 * abs(2 * s_iq) * ex
    # rest start: E[y_a(t) y_b(t)] = S_ab int_0^t h_a h_b ds, impulse responses of scipy's OWN realizations
    Ai, Bi, Ci_, _ = _scipy_ss(zi("mixer"))
    Aq, Bq, Cq_, _ = _scipy_ss(zq("mixer"))
    h_i = lambda s: float(Ci_ @ expm(Ai * s) @ Bi)            # noqa: E731
    h_q = lambda s: float(Cq_ @ expm(Aq * s) @ Bq)            # noqa: E731
    for k in range(1, t.size):
        for (a, b, S, fa, fb_) in ((0, 0, s_ii, h_i, h_i), (1, 1, s_qq, h_q, h_q), (0, 1, s_iq, h_i, h_q)):
            val, err = quad(lambda s: fa(s) * fb_(s), 0.0, t[k], epsabs=0.0, epsrel=1e-12, limit=500)
            got = iq.instantaneous_covariance_v2[k][a, b]
            assert abs(got - S * val) <= abs(S) * 10.0 * err + 1e-9 * scale, (k, a, b, got, S * val)


def test_iq_white_fraction_per_branch_on_its_own_chain():
    # R6.4b-01 / R6.4b-04: each branch's white-approximation fraction is computed on ITS OWN chain (two different
    # chains; independent oracles: scipy freqs_zpk + quad for the tail and for the total; RC branch also closed form)
    chi, zi, ci = _build(dict(lpf=("rc", 1, 2e3), gain=1.5))
    chq, zq, cq = _build(dict(hpf=("rc", 1, 30.0), lpf=("butterworth", 4, 3e3), gain=-2.0))
    fe = 2.5e3
    iq = NP.iq_sample_paths(chi, chq, np.array([0.0, 1e-4]), s_ii_v2_per_hz=1e-16, s_qq_v2_per_hz=1e-16,
                            s_iq_v2_per_hz=0.0, seed=1, band_edge_hz=fe)
    want_rc = _atan_tail(fe / 2e3)
    assert abs(iq.white_approximation_error_fraction["I"] - want_rc) <= 1e-8 * want_rc
    for br, zpk, cs in (("I", zi("mixer"), ci), ("Q", zq("mixer"), cq)):
        tail, et = _int_from(lambda f: float(abs(_h(zpk, f)[0]) ** 2), fe, cs)
        tot, eo = _h2_integral(zpk, cs)
        want = tail / tot
        got = iq.white_approximation_error_fraction[br]
        assert abs(got - want) <= 1e-8 * want + 10.0 * (et + eo * want) / tot, (br, got, want)
    assert abs(iq.white_approximation_error_fraction["Q"] - want_rc) > 0.05     # the branches really differ


# ---- R6.4b-04 (iii): I/Q DC SNR with dc_q_v and leakage_dc_q_v
def test_snr_iq_dc_case_and_leakage_q():
    chi = IC.IFChain(lpf=F.design("rc", 1, 1e3), gain_v=2.0)
    chq = IC.IFChain(lpf=F.design("rc", 1, 1.5e3), gain_v=-3.0)
    di, dq, Li, Lq = 2e-6, -1e-6, 4e-5, 7e-5
    ei, eq = 1e-9, 2e-9
    kw = dict(case="dc", lo="cw", r_if_ohm=R_IF, dc_v=di, leakage_dc_v=Li, chain_q=chq, dc_q_v=dq,
              noise=(NP.WhiteNoiseSource("I add", "mixer", ei, "additive_if"),),
              noise_q=(NP.WhiteNoiseSource("Q add", "mixer", eq, "additive_if"),))
    s = NP.filtered_snr(chi, leakage_dc_q_v=Lq, **kw)
    SI, SQ = (2.0 * di) ** 2 / R_IF, (3.0 * dq) ** 2 / R_IF
    vI = ei * ei * 4.0 * (math.pi / 2) * 1e3
    vQ = eq * eq * 9.0 * (math.pi / 2) * 1.5e3
    pair = (SI + SQ) / ((vI + vQ) / R_IF)
    assert abs(s.snr - pair) <= 1e-11 * pair
    assert abs(s.per_branch["Q"]["signal_power_w"] - SQ) <= 1e-12 * SQ
    assert abs(s.per_branch["Q"]["snr"] - SQ * R_IF / vQ) <= 1e-11 * SQ * R_IF / vQ
    assert abs(s.per_branch["Q"]["leakage_dc_output_v"] - (-3.0 * Lq)) <= 1e-12 * 3.0 * Lq
    assert abs(s.per_branch["Q"]["leakage_dc_power_w"] - (3.0 * Lq) ** 2 / R_IF) <= 1e-12 * (3.0 * Lq) ** 2 / R_IF
    s10 = NP.filtered_snr(chi, leakage_dc_q_v=10 * Lq, **kw)
    assert s10.per_branch["Q"]["signal_power_w"] == s.per_branch["Q"]["signal_power_w"]   # never signal
    assert s10.snr == s.snr


# ---- R6.4b-04 (iv): observable_if, rest start, two sources at different planes: union of the warm-ups
def test_observable_rest_two_planes_union_of_warm_ups():
    spec = dict(hpf=("rc", 1, 20.0), lpf=("rc", 1, 3e3), gain=5.0)
    ch, zpk, _ = _build(spec)
    tol = 1e-3
    t = np.linspace(0.0, 0.2, 401)
    s1 = NP.WhiteNoiseSource("mixer additive", "mixer", 4e-9, "additive_if")
    s2 = NP.WhiteNoiseSource("amp e_n", "amplifier_input", 2e-9, "amplifier")
    ob = NP.observable_if(ch, t, np.zeros(t.size), sources=(s1, s2), seed=41, deterministic_provenance="zeros",
                          start="rest", warm_up_tolerance=tol)

    def deficit(plane):
        As, Bs, Cs, _ = _scipy_ss(zpk(plane))
        Ps = solve_continuous_lyapunov(As, -0.5 * np.outer(Bs, Bs))
        return np.array([float(Cs @ expm(As * x) @ Ps @ expm(As * x).T @ Cs) for x in t]) / float(Cs @ Ps @ Cs)

    tau_b = 1.0 / (TWO_PI * 3e3)
    d_amp = np.exp(-2.0 * t / tau_b)                            # RC closed form (HPF excluded at this plane)
    assert np.allclose(d_amp, deficit("amplifier_input"), rtol=1e-6, atol=1e-12)
    d_mix = deficit("mixer")
    for d in (d_amp, d_mix):
        assert np.min(np.abs(d - tol) / tol) > 1e-6             # no borderline sample
    last = max(int(np.nonzero(d_amp > tol)[0][-1]), int(np.nonzero(d_mix > tol)[0][-1]))
    want = np.zeros(t.size, bool)
    want[:last + 1] = True
    assert int(np.nonzero(d_mix > tol)[0][-1]) > int(np.nonzero(d_amp > tol)[0][-1])   # the union is not trivial
    assert np.array_equal(ob.noise_warm_up, want)


# ---- R6.4b-03: continuing a realization with start='explicit'
def test_explicit_start_continues_a_realization_rc():
    fc, G, e = 1e3, 2.0, 1e-8
    tau = 1.0 / (TWO_PI * fc)
    ch = IC.IFChain(lpf=F.design("rc", 1, fc), gain_v=G)
    t1 = np.arange(50) * 0.2 * tau
    seg1 = NP.sample_path(ch, t1, density_v_per_sqrt_hz=e, seed=101, start="rest")
    t2 = t1[-1] + np.arange(60) * 0.2 * tau
    seg2 = NP.sample_path(ch, t2, density_v_per_sqrt_hz=e, seed=102, start="explicit", x0=seg1.final_state)
    assert seg2.noise_v[0] == seg1.noise_v[-1]                  # same state at the junction instant
    assert seg2.start == "explicit" and not np.any(seg2.warm_up)
    # conditional variance given x0: sigma^2 (1 - e^{-2 (t - t0)/tau}) (closed form)
    sig2 = e * e * G * G * (math.pi / 2.0) * fc
    want = sig2 * -np.expm1(-2.0 * (t2 - t2[0]) / tau)
    assert np.all(np.abs(seg2.instantaneous_variance_v2 - want) <= 1e-10 * want + 1e-300)
    # conditional mean: with e = 0 the path is the free response y0 e^{-(t - t0)/tau} (closed form)
    z = NP.sample_path(ch, t2, density_v_per_sqrt_hz=0.0, seed=1, start="explicit", x0=seg1.final_state)
    free = seg1.noise_v[-1] * np.exp(-(t2 - t2[0]) / tau)
    assert np.all(np.abs(z.noise_v - free) <= 1e-12 * abs(seg1.noise_v[-1]))
    # x0 of shape (n,) broadcast to n_paths
    zz = NP.sample_path(ch, t2, density_v_per_sqrt_hz=0.0, seed=1, start="explicit", x0=seg1.final_state,
                        n_paths=3)
    assert zz.noise_v.shape == (3, t2.size) and np.all(zz.noise_v == z.noise_v[None, :])


def test_explicit_start_iq_and_refusals():
    rc1, rc2 = F.design("rc", 1, 1e3), F.design("rc", 1, 2e3)
    kw = dict(s_ii_v2_per_hz=1e-16, s_qq_v2_per_hz=1e-16, s_iq_v2_per_hz=3e-17)
    a = NP.iq_sample_paths(rc1, rc2, np.linspace(0.0, 1e-3, 20), seed=5, start="stationary", **kw)
    b = NP.iq_sample_paths(rc1, rc2, 1e-3 + np.linspace(0.0, 1e-3, 20), seed=6, start="explicit",
                           x0=a.final_state, **kw)
    assert b.i_v[0] == a.i_v[-1] and b.q_v[0] == a.q_v[-1]
    t = np.linspace(0.0, 1e-3, 5)
    base = dict(density_v_per_sqrt_hz=1e-9, seed=1)
    for bad in (dict(start="rest", x0=np.zeros(1)), dict(start="stationary", x0=np.zeros(1)),
                dict(start="explicit"), dict(start="explicit", x0=np.zeros(2)),
                dict(start="explicit", x0=np.array([np.nan])), dict(start="explicit", x0=np.zeros(1) + 1j),
                dict(start="explicit", x0=np.zeros((2, 1)), n_paths=3)):
        with pytest.raises(ValueError):
            NP.sample_path(rc1, t, **base, **bad)
    with pytest.raises(ValueError, match="INDEPENDENT"):
        NP.observable_if(rc1, t, np.zeros(5), sources=(NP.WhiteNoiseSource("a", "mixer", 1e-9, "additive_if"),),
                         seed=1, deterministic_provenance="x", start="explicit")


def test_memory_guard_message_advises_continuation(monkeypatch):
    monkeypatch.setattr(NP, "MAX_OUTPUT_ELEMENTS", 99)
    with pytest.raises(ValueError, match="start='explicit'"):
        NP.sample_path(F.design("rc", 1, 1e3), np.arange(10.0), density_v_per_sqrt_hz=1e-9, seed=1, n_paths=10)


# ---- R6.4b-02: the memory guard counts the real footprint; per-step matrices are not all stored
def _traced_peak(fn):
    import gc
    import tracemalloc
    gc.collect()
    tracemalloc.start()
    try:
        res = fn()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return res, peak


def test_footprint_estimate_bounds_traced_peak_uniform_rest():
    N = 50000
    t = np.arange(N) * 1e-5
    res, peak = _traced_peak(lambda: NP.sample_path(F.design("rc", 1, 1e3), t, density_v_per_sqrt_hz=1e-9,
                                                    seed=1, start="rest"))
    est = NP.estimated_footprint_bytes(N, states=1, unique_steps=res.numerical["unique_steps"])
    print(f"uniform rest RC N={N}: traced peak {peak / 1e6:.2f} MB = {peak / (8 * N):.1f} x 8N; "
          f"estimate {est / 1e6:.2f} MB")
    assert peak <= est
    # the reviewer measured 41 x 8N bytes before the fix (one Python array per sample in the warm-up)
    assert peak <= 16 * 8 * N + 4 * NP.NORMAL_CHUNK * 8


def test_footprint_per_sample_slope_bounded_by_estimate():
    # R6.4b-02: the PER-SAMPLE growth of the traced peak must not exceed the per-sample growth of the guard's
    # estimate. Two record lengths of the same chain, start and spacing: the fixed parts (one cached step, the
    # discretization workspace) cancel in the difference, so the fixed allowance of the estimate cannot hide a
    # per-sample term (e.g. one Python array object per sample, the cause found by the review).
    rc = F.design("rc", 1, 1e3)
    _traced_peak(lambda: NP.sample_path(rc, np.arange(2000) * 1e-5, density_v_per_sqrt_hz=1e-9, seed=1))  # warm-up
    n1, n2 = 20000, 60000
    peaks, ests = [], []
    for N in (n1, n2):
        t = np.arange(N) * 1e-5
        res, peak = _traced_peak(lambda: NP.sample_path(rc, t, density_v_per_sqrt_hz=1e-9, seed=1, start="rest"))
        peaks.append(peak)
        ests.append(NP.estimated_footprint_bytes(N, states=1, unique_steps=res.numerical["unique_steps"]))
        del res
    slope = (peaks[1] - peaks[0]) / (n2 - n1)
    slope_est = (ests[1] - ests[0]) / (n2 - n1)
    print(f"per-sample traced slope {slope:.1f} B/sample; estimate slope {slope_est:.1f} B/sample")
    assert slope <= slope_est


def test_footprint_estimate_bounds_traced_peak_nonuniform_8_states():
    ch, _, _ = _build(dict(lpf=("butterworth", 4, 2e3), post=[("butterworth", 4, 4e3)], gain=1.0))
    assert IC.combined_state_space(ch, "amplifier_input").A.shape[0] == 8
    N = 3000
    g = np.random.default_rng(777)
    t = np.concatenate([[0.0], np.cumsum(g.uniform(1e-5, 5e-4, N - 1))])
    res, peak = _traced_peak(lambda: NP.sample_path(ch, t, density_v_per_sqrt_hz=1e-9, seed=2, start="rest"))
    assert res.numerical["unique_steps"] == N - 1
    assert res.numerical["cached_steps"] == NP.MAX_CACHED_STEPS      # bounded per-step storage (streamed)
    est = NP.estimated_footprint_bytes(N, states=8, unique_steps=N - 1)
    print(f"non-uniform 8 states N={N}: traced peak {peak / 1e6:.2f} MB = {peak / (8 * N):.1f} x 8N; "
          f"estimate {est / 1e6:.2f} MB")
    assert peak <= est


def test_footprint_estimate_bounds_traced_peak_iq_paths():
    rc1, rc2 = F.design("rc", 1, 1e3), F.design("butterworth", 3, 2e3)
    N, M = 4000, 20
    t = np.arange(N) * 1e-5
    res, peak = _traced_peak(lambda: NP.iq_sample_paths(rc1, rc2, t, s_ii_v2_per_hz=1e-16, s_qq_v2_per_hz=1e-16,
                                                        s_iq_v2_per_hz=0.0, seed=3, start="rest", n_paths=M))
    est = NP.estimated_footprint_bytes(N, n_paths=M, outputs=2, states=4, unique_steps=res.numerical["unique_steps"])
    print(f"iq rest N={N} n_paths={M}: traced peak {peak / 1e6:.2f} MB; estimate {est / 1e6:.2f} MB")
    assert peak <= est


def test_footprint_guard_refuses(monkeypatch):
    monkeypatch.setattr(NP, "MAX_FOOTPRINT_BYTES", 2 * 1024 * 1024)
    with pytest.raises(ValueError, match="working memory"):
        NP.sample_path(F.design("rc", 1, 1e3), np.arange(20000) * 1e-5, density_v_per_sqrt_hz=1e-9, seed=1)
    with pytest.raises(ValueError, match="working memory"):
        NP.observable_if(F.design("rc", 1, 1e3), np.arange(20000) * 1e-5, np.zeros(20000),
                         sources=(NP.WhiteNoiseSource("a", "mixer", 1e-9, "additive_if"),), seed=1,
                         deterministic_provenance="x")
