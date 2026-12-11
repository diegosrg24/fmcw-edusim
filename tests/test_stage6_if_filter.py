"""Increment 6.1 - analog filter primitives: pre-registered tests T6.1-01 ... T6.1-16. SYNTHETIC.

Specification: docs/reviews/6.1_filter_primitives_preregistration.md, revision 5 (section 4; tolerances there).
Every oracle is independent of the module under test: closed forms coded HERE, scipy.signal designs / zpk /
freqs_zpk / residue / step (scipy's own realizations), scipy.integrate.quad, and a dense brute-force grid.
No tolerance is read from the module. eps_m = machine epsilon.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import integrate, optimize, signal

from fmcwsim import if_filter as F

EPS = float(np.finfo(float).eps)
TWO_PI = 2.0 * math.pi
RIPPLE = 1.0
FC_UNITY = 1.0 / TWO_PI                       # w_c = 1 rad/s
FC_PHYS = (15e3, 100e3)                       # EXAMPLE physical cutoffs (R6.1D-16)
FCS = (FC_UNITY,) + FC_PHYS


def _families():
    out = [("rc", 1, None, "mag")]
    for n in range(1, 11):
        out += [("butterworth", n, None, "mag"), ("chebyshev1", n, RIPPLE, "mag"), ("bessel", n, None, "mag"),
                ("bessel", n, None, "delay")]
    return out


DESIGNS = _families()
IDS = [f"{f}{'-' + b if f == 'bessel' else ''}-{n}" for f, n, _, b in DESIGNS]


def _mod(fam, n, rip, bn, fc=FC_UNITY, kind="lowpass"):
    return F.design(fam, n, fc, kind=kind, ripple_db=rip, bessel_norm=bn)


def _scipy_zpk(fam, n, rip, bn, fc=FC_UNITY, kind="lowpass"):
    """scipy's own analog design (the oracle)."""
    wc = TWO_PI * fc
    bt = "lowpass" if kind == "lowpass" else "highpass"
    if fam == "rc":
        return (np.array([]), np.array([-wc]), wc) if kind == "lowpass" else (np.array([0.0]), np.array([-wc]), 1.0)
    if fam == "butterworth":
        return signal.butter(n, wc, bt, analog=True, output="zpk")
    if fam == "chebyshev1":
        return signal.cheby1(n, rip, wc, bt, analog=True, output="zpk")
    return signal.bessel(n, wc, bt, analog=True, output="zpk", norm=bn)


def _match(a, b):
    """Max distance of a bijective nearest matching between two pole sets."""
    a, b = np.asarray(a, complex), np.asarray(b, complex)
    assert a.size == b.size
    from scipy.optimize import linear_sum_assignment
    d = np.abs(a[:, None] - b[None, :])
    r, c = linear_sum_assignment(d)
    return float(np.max(d[r, c]))


def _grid(fc, lo=-3.0, hi=3.0, n=300):
    return fc * np.logspace(lo, hi, n)


def _logpole_db(z, p, k, f):
    """Test-side log-pole magnitude in dB (own code) from a zpk in rad/s."""
    jw = 1j * TWO_PI * np.asarray(f, float)[:, None]
    zz = np.asarray(z, complex); pp = np.asarray(p, complex)
    with np.errstate(divide="ignore"):
        lz = np.sum(np.log10(np.abs(jw - zz)), axis=1) if zz.size else 0.0
        return 20.0 * (math.log10(abs(k)) + lz - np.sum(np.log10(np.abs(jw - pp)), axis=1))


def _h_scipy(z, p, k, f):
    return signal.freqs_zpk(z, p, k, worN=TWO_PI * np.asarray(f, float))[1]


# ----------------------------------------------------------------------------- closed-form poles (test-coded)
def _cf_poles(fam, n, rip):
    if fam == "rc":
        return np.array([-1.0 + 0j])
    k = np.arange(1, n + 1)
    if fam == "butterworth":
        return np.exp(1j * math.pi * (2 * k + n - 1) / (2 * n))
    e = math.sqrt(10 ** (rip / 10) - 1)
    a = math.asinh(1 / e) / n
    th = (2 * k - 1) * math.pi / (2 * n)
    return -math.sinh(a) * np.sin(th) + 1j * math.cosh(a) * np.cos(th)


# ============================================================================ T6.1-01 poles
@pytest.mark.parametrize("d", DESIGNS, ids=IDS)
@pytest.mark.parametrize("kind", ["lowpass", "highpass"])
def test_t6_1_01_poles(d, kind):
    fam, n, rip, bn = d
    f = _mod(*d, kind=kind)
    z, p, k = _scipy_zpk(*d, kind=kind)
    wc = 1.0
    tol = 1e-9 * wc if fam == "bessel" else 1e3 * EPS * n * wc
    assert _match(f.poles_rad_s, p) <= tol
    if fam != "bessel":
        cf = _cf_poles(fam, n, rip)
        cf = cf if kind == "lowpass" else 1.0 / cf
        assert _match(f.poles_rad_s, cf) <= tol
    assert np.all(f.poles_rad_s.real < 0)
    assert f.zeros_rad_s.size == (0 if kind == "lowpass" else n)


# ============================================================================ T6.1-02 |H(f_c)|, Bessel delay
@pytest.mark.parametrize("d", DESIGNS, ids=IDS)
@pytest.mark.parametrize("fc", FCS)
def test_t6_1_02_cutoff(d, fc):
    fam, n, rip, bn = d
    f = _mod(*d, fc=fc)
    r = F.response(f, [0.0, fc])
    if fam == "chebyshev1":
        assert abs(r.mag_db[1] - (-RIPPLE)) <= 1e-11
    elif fam == "bessel" and bn == "delay":
        wc = TWO_PI * fc
        assert abs(r.group_delay_s[0] * wc - 1.0) <= 1e-11
    else:
        assert abs(r.mag_db[1] - (-10 * math.log10(2))) <= 1e-11


# ============================================================================ T6.1-03 H(0), max|H|
@pytest.mark.parametrize("d", DESIGNS, ids=IDS)
def test_t6_1_03_dc_and_maxima(d):
    fam, n, rip, bn = d
    f = _mod(*d)
    r0 = F.response(f, [0.0]).mag_db[0]
    if fam == "chebyshev1":
        assert abs(r0 - (-RIPPLE if n % 2 == 0 else 0.0)) <= 1e-11
        wm = np.cos((2 * np.arange(1, math.ceil(n / 2) + 1) - 1) * math.pi / (2 * n))
        rm = F.response(f, wm * f.fc_hz).mag_db
        assert np.max(np.abs(rm)) <= 1e-11
    else:
        assert abs(r0) <= 1e-11


# ============================================================================ T6.1-04 group delay
@pytest.mark.parametrize("d", DESIGNS, ids=IDS)
@pytest.mark.parametrize("fc", FCS)
@pytest.mark.parametrize("kind", ["lowpass", "highpass"])
def test_t6_1_04_group_delay(d, fc, kind):
    fam, n, rip, bn = d
    f = _mod(*d, fc=fc, kind=kind)
    z, p, k = _scipy_zpk(*d, fc=fc, kind=kind)
    fr = _grid(fc)
    w = TWO_PI * fr
    jw = 1j * w[:, None]
    zz = np.asarray(z, complex)
    sz = np.sum(1.0 / (jw - zz), axis=1) if zz.size else 0.0
    tg_or = -np.real(sz - np.sum(1.0 / (jw - np.asarray(p, complex)), axis=1))
    tg = F.response(f, fr).group_delay_s
    tol = 64 * n * EPS * float(np.sum(1.0 / np.abs(np.real(p))))
    assert np.max(np.abs(tg - tg_or)) <= tol
    # secondary: central differences of the scipy phase (ratio of H at w +- h), Richardson
    for j in range(0, fr.size, 15):
        wj = w[j]

        def fd(h):
            H = signal.freqs_zpk(z, p, k, worN=np.array([wj - h, wj + h]))[1]
            return -float(np.angle(H[1] / H[0])) / (2 * h)
        h = 1e-4 * wj
        f1, f2 = fd(h), fd(h / 2)
        rich = (4 * f2 - f1) / 3
        # |Phi| computed test-side from scipy's zpk on the anchored branch (pre-registered formula; re-review N2):
        # Phi = sum arg(jw - z) - sum arg(jw - p), each arg continuous because Re p < 0 and z lies on the jw axis
        phi = abs(float(np.sum(np.angle(1j * wj - zz)) - np.sum(np.angle(1j * wj - np.asarray(p, complex)))))
        assert abs(rich - tg[j]) <= 4 * abs(f1 - f2) + 10 * EPS * (phi + n) / h


# ============================================================================ T6.1-05 noise bandwidth
def _bn_quad(z, p, k, n):
    """Integral over f >= 0 of |H|^2 (Hz) by quad on [0, W] + rigorous tail bound; returns (value, error)."""
    rho = float(np.max(np.abs(p)))
    W = 64.0 * rho
    g = lambda w: float(np.abs(signal.freqs_zpk(z, p, k, worN=np.array([w]))[1][0]) ** 2)
    pts = sorted(set(float(abs(x.imag)) for x in p if 0 < abs(x.imag) < W))
    val, err = integrate.quad(g, 0.0, W, limit=1000, points=pts or None, epsabs=0.0, epsrel=1e-13)
    tail = k ** 2 / ((2 * n - 1) * (W - rho) ** (2 * n - 1))
    return val / TWO_PI, (10 * err + tail) / TWO_PI


@pytest.mark.parametrize("d", DESIGNS, ids=IDS)
@pytest.mark.parametrize("fc", FCS)
def test_t6_1_05_noise_bandwidth(d, fc):
    fam, n, rip, bn = d
    f = _mod(*d, fc=fc)
    nb = F.noise_bandwidth(f)
    assert nb.two_sided_hz == 2.0 * nb.one_sided_hz and nb.reason is None
    closed = None
    if fam == "rc" or (fam == "butterworth" and n == 1):
        closed = (math.pi / 2) * fc
    elif fam == "butterworth":
        closed = (math.pi / (2 * n)) / math.sin(math.pi / (2 * n)) * fc
    elif fam == "chebyshev1" and n == 1:
        closed = (math.pi / 2) * fc / math.sqrt(10 ** (RIPPLE / 10) - 1)
    if closed is not None:
        assert abs(nb.one_sided_hz / closed - 1) <= 1e-10
    else:
        z, p, k = _scipy_zpk(*d, fc=fc)
        val, err = _bn_quad(z, p, k, n)
        assert abs(nb.one_sided_hz - val) <= err + 1e-10 * val


# ============================================================================ T6.1-06 normalizer, HPF
@pytest.mark.parametrize("d", DESIGNS, ids=IDS)
def test_t6_1_06_normalizer(d):
    fam, n, rip, bn = d
    f = _mod(*d)
    nb = F.noise_bandwidth(f)
    z, p, k = _scipy_zpk(*d)
    fr = np.linspace(0, 3 * f.fc_hz, 20001)
    hmax = float(np.max(np.abs(_h_scipy(z, p, k, fr))))
    assert hmax <= 1.0 + 1e-12 and nb.h_max == 1.0
    if fam == "chebyshev1":
        wm = np.cos((2 * np.arange(1, math.ceil(n / 2) + 1) - 1) * math.pi / (2 * n))
        hm = np.abs(_h_scipy(z, p, k, wm * f.fc_hz)) ** 2
        integ = nb.one_sided_hz * nb.h_max ** 2
        alt = integ / hm
        assert np.ptp(alt) / np.mean(alt) <= 1e-12
        assert abs(alt[0] / nb.one_sided_hz - 1.0) <= 1e-12
        if n % 2 == 0:
            assert abs(nb.alt_dc_ref_hz / nb.one_sided_hz - 10 ** (RIPPLE / 10)) <= 1e-12
    fh = _mod(*d, kind="highpass")
    nh = F.noise_bandwidth(fh)
    assert nh.one_sided_hz == math.inf and nh.two_sided_hz == math.inf
    assert nh.reason == "ideal standalone high-pass: infinite integrated white-noise bandwidth"


# ============================================================================ T6.1-07 step response
def _residues_step(z, p, k, kind):
    b, a = signal.zpk2tf(z, p, k)
    r, pr, kk = signal.residue(b, np.polymul(a, [1.0, 0.0]))
    return r, pr


@pytest.mark.parametrize("d", DESIGNS, ids=IDS)
@pytest.mark.parametrize("fc", FCS)
@pytest.mark.parametrize("kind", ["lowpass", "highpass"])
def test_t6_1_07_step(d, kind, fc):
    """At w_c = 1 and the physical cutoffs (resolution: reviewer mutant X18, step without w_c scaling). The oracle is
    scipy's step of scipy's own design at w_c = 1 (an unscaled tf2ss realization at w_c ~ 1e5 rad/s loses ~1e-8);
    the module at f_c is evaluated at the physically equivalent instants t FC_UNITY / f_c (time scaling of an LTI
    filter: s_fc(t) = s_1(w_c t))."""
    fam, n, rip, bn = d
    f = _mod(*d, kind=kind, fc=fc)
    z, p, k = _scipy_zpk(*d, kind=kind)
    t = np.linspace(0.0, 20.0 / FC_UNITY, 2001)
    A, B, C, D = signal.zpk2ss(z, p, k)
    _, y = signal.step((A, B, C, D), T=t)
    s = F.step_response(f, t * FC_UNITY / fc)
    h0_sp = float(np.real(k / np.prod(-np.asarray(p, complex)))) if kind == "lowpass" else float(k)   # scipy H(0) / D
    ref = abs(h0_sp)                                     # test-side reference (review finding 6)
    r, pr = _residues_step(z, p, k, kind)
    keep = np.abs(pr) > 1e-9                             # drop the pole at 0 (H(0) term)
    sa = float(np.sum(np.abs(r[keep])))
    tol = (1e-10 + 1e-14 * sa / ref) * ref
    assert np.max(np.abs(s - y)) <= tol
    if kind == "lowpass":
        assert s[0] == 0.0 or abs(s[0]) <= 1e-14 * sa
        assert abs(F.step_response(f, [1e6 / f.fc_hz])[0] - h0_sp) <= 1e-14
    else:
        assert abs(F.step_response(f, [0.0])[0] - h0_sp) <= 1e-12 * max(1.0, sa)
        assert abs(F.step_response(f, [1e6 / f.fc_hz])[0]) <= 1e-14
    assert np.all(F.step_response(f, [-1.0, -1e-9]) == 0.0)


# ============================================================================ T6.1-08 table values (brute force)
# Section 3 values stored as the PRINTED STRINGS of the pre-registration (revision 5), so that the half-unit of the last
# printed digit is taken from the string (R6.1D-14; review 6.1 finding 2: float repr dropped trailing zeros).
TABLE = {  # family, n, norm: (H0 dB, Hfc dB, tg0 wc, Bn/fc, overshoot %, tpeak fc, ts2 fc, ts1 fc); None = "—"
    ("rc", 1, "mag"): ("0", "-3.0103", "1.00000", "1.57080", "0", None, "0.6226", "0.7329"),
    ("butterworth", 2, "mag"): ("0", "-3.0103", "1.41421", "1.11072", "4.3214", "0.7071", "0.9490", "1.0483"),
    ("butterworth", 3, "mag"): ("0", "-3.0103", "2.00000", "1.04720", "8.1465", "0.7834", "1.0564", "1.4993"),
    ("butterworth", 4, "mag"): ("0", "-3.0103", "2.61313", "1.02617", "10.8302", "0.8909", "1.5713", "1.6589"),
    ("butterworth", 5, "mag"): ("0", "-3.0103", "3.23607", "1.01664", "12.7770", "1.0047", "1.7250", "2.2066"),
    ("butterworth", 6, "mag"): ("0", "-3.0103", "3.86370", "1.01152", "14.2514", "1.1200", "2.2507", "2.7039"),
    ("butterworth", 10, "mag"): ("0", "-3.0103", "6.39245", "1.00412", "17.7696", "1.5789", "3.2738", "4.2049"),
    ("chebyshev1", 1, "mag"): ("0", "-1.0000", None, "3.08697", "0", None, None, None),
    ("chebyshev1", 2, "mag"): ("-1.0000", "-1.0000", "0.99567", "1.25316", "14.5681", "0.5586", "1.1722", "1.3237"),
    ("chebyshev1", 3, "mag"): ("0", "-1.0000", "2.52064", "1.04106", "6.3642", "0.7831", "1.9025", "2.4327"),
    ("chebyshev1", 4, "mag"): ("-1.0000", "-1.0000", "2.69429", "0.97348", "21.8572", "0.9884", "3.0557", "4.0199"),
    ("chebyshev1", 5, "mag"): ("0", "-1.0000", "4.72645", "0.94329", "10.1714", "1.1872", "3.8145", "4.8122"),
    ("chebyshev1", 6, "mag"): ("-1.0000", "-1.0000", "4.45646", "0.92717", "24.8593", "1.3799", "4.9903", "6.5142"),
    ("chebyshev1", 10, "mag"): ("-1.0000", "-1.0000", "8.01013", "0.90407", "27.6483", "2.1192", "7.0411", "10.8235"),
    ("bessel", 2, "mag"): ("0", "-3.0103", "1.36165", "1.15359", "0.4333", "0.7862", "0.5437", "0.5833"),
    ("bessel", 4, "mag"): ("0", "-3.0103", "2.11392", "1.04637", "0.8354", "0.7685", "0.6169", "0.6404"),
    ("bessel", 6, "mag"): ("0", "-3.0103", "2.70340", "1.03859", "0.6418", "0.8266", "0.6981", "0.7201"),
    ("bessel", 10, "mag"): ("0", "-3.0103", None, None, None, None, "0.8344", "0.8600"),
    ("bessel", 4, "delay"): ("0", "-0.6300", "1.00000", "2.21194", "0.8354", "0.3635", "0.2918", "0.3029"),
}
HP_TABLE = {  # family, n: (undershoot %, ts2 fc, ts1 fc), printed strings (section 3 text)
    ("rc", 1): ("0", "0.6226", "0.7329"), ("butterworth", 2): ("20.788", "0.7788", "0.8218"),
    ("butterworth", 4): ("35.020", "1.3878", "1.8522"),
}


def _dec(s):
    """Number of printed decimals of a printed value string."""
    assert isinstance(s, str)
    return len(s.split(".")[1]) if "." in s else 0

def _brute(z, p, k, kind, ref):
    """Different algorithm (R6.1D-06): dense grid >= 1e6 points on [0, 200/w_c] of the residue step response from
    scipy.residue, last violation bracketed on the grid and refined by brentq; t_peak refined on h."""
    b, a = signal.zpk2tf(z, p, k)
    r, pr, _ = signal.residue(b, np.polymul(a, [1.0, 0.0]))
    rh, ph, kh = signal.residue(b, a)                    # impulse response (strictly proper part)
    wc = float(np.max(np.abs(p))) if False else None
    T = 200.0 / WC_REF[0]
    N = 2_000_001
    t = np.linspace(0.0, T, N)
    s_inf = float(np.real(np.sum(r[np.abs(pr) <= 1e-9]))) if np.any(np.abs(pr) <= 1e-9) else 0.0
    rr, pp = r[np.abs(pr) > 1e-9], pr[np.abs(pr) > 1e-9]
    e = np.empty(N)
    for i in range(0, N, 200_000):
        tt = t[i:i + 200_000]
        e[i:i + 200_000] = np.real(np.exp(tt[:, None] * pp[None, :]) @ rr)
    if kind == "lowpass":
        e[0] = -s_inf
    ef = lambda x: float(np.real(np.sum(rr * np.exp(pp * x))))
    hf = lambda x: float(np.real(np.sum(rh * np.exp(ph * x))))
    out = {}
    for dl in (0.02, 0.01):
        thr = dl * ref
        idx = np.flatnonzero(np.abs(e) > thr)
        j = int(idx[-1])
        sgn = math.copysign(1.0, e[j])
        out[dl] = optimize.brentq(lambda x: ef(x) - sgn * thr, t[j], t[j + 1], xtol=1e-15, rtol=4 * EPS)
    if kind == "lowpass":
        j = int(np.argmax(e))
        if e[j] > 0 and 0 < j < N - 1:
            tp = optimize.brentq(hf, t[j - 1], t[j + 1], xtol=1e-15, rtol=4 * EPS)
            out["os"], out["tp"] = ef(tp) / ref, tp
        else:
            out["os"], out["tp"] = 0.0, None
    else:
        j = int(np.argmin(e))
        out["us"] = max(0.0, -float(e[j])) / ref
        if 0 < j < N - 1 and e[j] < 0:
            tm = optimize.brentq(hf, t[j - 1], t[j + 1], xtol=1e-15, rtol=4 * EPS)
            out["us"] = max(0.0, -ef(tm)) / ref
    return out


WC_REF = [1.0]
_BRUTE_CACHE = {}


def _brute_cached(fam, n, rip, bn, kind):
    key = (fam, n, rip, bn, kind)
    if key not in _BRUTE_CACHE:
        z, p, k = _scipy_zpk(fam, n, rip, bn, kind=kind)
        ref = abs(float(np.real(signal.freqs_zpk(z, p, k, worN=[0.0 if kind == "lowpass" else 1e12])[1][0])))
        _BRUTE_CACHE[key] = (_brute(z, p, k, kind, ref), ref)
    return _BRUTE_CACHE[key]


def _half_unit(printed):
    return 0.5 * 10.0 ** (-_dec(printed))


def _pv(s):
    return None if s is None else float(s)


@pytest.mark.parametrize("fc_", FCS)
@pytest.mark.parametrize("key", list(TABLE), ids=[f"{a}-{b}-{c}" for a, b, c in TABLE])
def test_t6_1_08_table_lowpass(key, fc_):
    """Section 3 values at w_c = 1 AND at the physical cutoffs 15 kHz and 100 kHz (R6.1D-16; review finding 1): module
    times in s are scaled test-side by f_c; the brute force runs once at w_c = 1 and is scaled by FC_UNITY."""
    fam, n, bn = key
    rip = RIPPLE if fam == "chebyshev1" else None
    f = _mod(fam, n, rip, bn, fc=fc_)
    fc = fc_
    h0, hfc, tg0, bnf, os_, tp, ts2, ts1 = TABLE[key]
    r = F.response(f, [0.0, fc])
    nb = F.noise_bandwidth(f)
    st = F.settling(f)
    vals = {"h0": (r.mag_db[0], h0), "hfc": (r.mag_db[1], hfc), "tg0": (r.group_delay_s[0] * TWO_PI * fc, tg0),
            "bn": (nb.one_sided_hz / fc, bnf)}
    for name, (m, pv) in vals.items():
        if pv is not None:
            assert abs(m - float(pv)) <= _half_unit(pv) + 1e-12, (name, m, pv)
    br, ref = _brute_cached(fam, n, rip, bn, "lowpass")
    b2, b1 = br[0.02] * FC_UNITY, br[0.01] * FC_UNITY            # brute force in units of t f_c
    if ts2 is not None:
        assert abs(st.t_s_2pct_s * fc - float(ts2)) <= _half_unit(ts2), (st.t_s_2pct_s * fc, ts2)
        assert abs(st.t_s_1pct_s * fc - float(ts1)) <= _half_unit(ts1), (st.t_s_1pct_s * fc, ts1)
    assert abs(st.t_s_2pct_s * fc / b2 - 1) <= 1e-4 and abs(st.t_s_1pct_s * fc / b1 - 1) <= 1e-4
    if os_ is not None:
        assert abs(100 * st.overshoot - float(os_)) <= _half_unit(os_) + 1e-12, (100 * st.overshoot, os_)
    if br["tp"] is None:
        assert st.t_peak_s is None and st.overshoot == 0.0
    else:
        assert abs(st.overshoot / br["os"] - 1) <= 1e-4 and abs(st.t_peak_s * fc / (br["tp"] * FC_UNITY) - 1) <= 1e-4
        if tp is not None:
            assert abs(st.t_peak_s * fc - float(tp)) <= _half_unit(tp), (st.t_peak_s * fc, tp)
    if key == ("chebyshev1", 10, "mag"):
        assert st.grazing_1pct is True
    if key in (("rc", 1, "mag"), ("butterworth", 4, "mag"), ("bessel", 4, "mag")):
        # negative assertion (review finding 5): no extremum at or after the last violation within 1 % of either band
        assert st.grazing_2pct is False and st.grazing_1pct is False


HP_EXTRA = (("chebyshev1", 4),)        # |D| = 10^(-1/20) != 1 (review finding 3): settling and undershoot re |D|


@pytest.mark.parametrize("fc_", FCS)
@pytest.mark.parametrize("key", list(HP_TABLE) + list(HP_EXTRA), ids=[f"{a}-{b}" for a, b in list(HP_TABLE) + list(HP_EXTRA)])
def test_t6_1_08_table_highpass(key, fc_):
    fam, n = key
    rip = RIPPLE if fam == "chebyshev1" else None
    f = _mod(fam, n, rip, "mag", kind="highpass", fc=fc_)
    fc = fc_
    st = F.settling(f)
    assert st.overshoot is None and st.t_peak_s is None
    br, ref = _brute_cached(fam, n, rip, "mag", "highpass")
    if key in HP_TABLE:
        us, ts2, ts1 = HP_TABLE[key]
        assert abs(100 * st.undershoot - float(us)) <= _half_unit(us) + 1e-12
        assert abs(st.t_s_2pct_s * fc - float(ts2)) <= _half_unit(ts2) and abs(st.t_s_1pct_s * fc - float(ts1)) <= _half_unit(ts1)
    else:
        # test-side reference |D| = |H_HP(j inf)| = scipy k (n zeros at 0, n poles): 10^(-r/20) for even-order Chebyshev
        z, p, k = _scipy_zpk(fam, n, rip, "mag", kind="highpass")
        assert abs(ref / abs(k) - 1) <= 1e-12 and abs(ref - 10 ** (-RIPPLE / 20)) <= 1e-12
    assert abs(st.t_s_2pct_s * fc / (br[0.02] * FC_UNITY) - 1) <= 1e-4
    assert abs(st.t_s_1pct_s * fc / (br[0.01] * FC_UNITY) - 1) <= 1e-4
    assert abs(st.undershoot - br["us"]) <= 1e-4 * max(br["us"], 1e-12) + 1e-15

def test_t6_1_08_grazing_scope():
    """Review finding 5: an extremum within 1 % of the band BEFORE the last violation cannot change t_s and must not
    raise the flag (cases from the independent brute force: Chebyshev-7 3 dB HP at 2 %, extremum at 23.455/w_c,
    t_s = 39.278/w_c; Chebyshev-9 3 dB HP at 1 %, 45.93 vs 74.01). Chebyshev-6 1 dB LP at 2 % keeps its flag (lobe
    at 33.967/w_c after t_s = 31.355/w_c, finding F-6.1-01)."""
    assert F.settling(F.design("chebyshev1", 7, FC_UNITY, kind="highpass", ripple_db=3.0)).grazing_2pct is False
    assert F.settling(F.design("chebyshev1", 9, FC_UNITY, kind="highpass", ripple_db=3.0)).grazing_1pct is False
    st6 = F.settling(F.design("chebyshev1", 6, FC_UNITY, ripple_db=1.0))
    assert st6.grazing_2pct is True and abs(st6.t_s_2pct_s - 31.355) <= 5e-3

def test_t6_1_08_qualitative_p2_p4_bessel_bn():
    """P2 and P4 for n = 2 ... 10 from TEST-SIDE values (brute force, scipy zpk); Bessel-mag B_n minimum at n = 5."""
    os_ = {}
    for fam, bn in (("butterworth", "mag"), ("chebyshev1", "mag"), ("bessel", "mag")):
        for n in range(2, 11):
            rip = RIPPLE if fam == "chebyshev1" else None
            os_[(fam, n)] = _brute_cached(fam, n, rip, bn, "lowpass")[0]["os"]
    for n in range(2, 11):
        assert 100 * os_[("bessel", n)] <= 0.84
        assert os_[("bessel", n)] < min(os_[("butterworth", n)], os_[("chebyshev1", n)])
        if n % 2 == 0:
            assert os_[("chebyshev1", n)] > os_[("butterworth", n)]
        else:
            assert os_[("chebyshev1", n)] < os_[("butterworth", n)]
    tg0 = {}
    for n in range(1, 11):
        z, p, k = _scipy_zpk("chebyshev1", n, RIPPLE, "mag")
        tg0[n] = float(np.sum(-np.real(p) / np.abs(p) ** 2))
    for a, b in ((5, 6), (7, 8), (9, 10)):
        assert tg0[b] < tg0[a]
    bw = {n: float(np.sum(np.sin((2 * np.arange(1, n + 1) - 1) * math.pi / (2 * n)))) for n in range(1, 11)}
    assert all(bw[n + 1] > bw[n] for n in range(1, 10))
    bnv = {}
    for n in range(1, 11):
        z, p, k = _scipy_zpk("bessel", n, None, "mag")
        bnv[n] = _bn_quad(z, p, k, n)[0] / FC_UNITY
    assert min(bnv, key=bnv.get) == 5 and bnv[10] > bnv[5]
    # module agrees with the test-side quadrature on the same quantity (T6.1-05 values, R6.1R2-05)
    for n in (5, 10):
        assert abs(F.noise_bandwidth(_mod("bessel", n, None, "mag")).one_sided_hz / FC_UNITY / bnv[n] - 1) <= 1e-8


# ============================================================================ T6.1-09 far magnitude
@pytest.mark.parametrize("d", DESIGNS, ids=IDS)
def test_t6_1_09_far_magnitude(d):
    fam, n, rip, bn = d
    for fc in (FC_UNITY, 100e3):
        f = _mod(*d, fc=fc)
        fr = fc * np.logspace(-2, 5, 141)
        m = F.response(f, fr).mag_db
        if fam == "butterworth" or (fam == "rc"):
            ex = -10 * np.log10(1 + (fr / fc) ** (2 * n))
        else:
            z, p, k = _scipy_zpk(*d, fc=fc)
            ex = 20 * np.log10(np.abs(_h_scipy(z, p, k, fr)))
        assert np.max(np.abs(m - ex)) <= 1e-9


def test_t6_1_09_f15_example_values():
    """F1.5 EXAMPLE: Butterworth-4, f_c = 100 kHz, f0 = 2.1475 GHz: -346.55 dB and -370.64 dB (closed form)."""
    f = _mod("butterworth", 4, None, "mag", fc=100e3)
    m = F.response(f, [2.1475e9, 2 * 2.1475e9]).mag_db
    ex = -10 * np.log10(1 + (np.array([2.1475e9, 4.295e9]) / 100e3) ** 8)
    assert np.max(np.abs(m - ex)) <= 1e-9
    assert abs(m[0] - (-346.55)) <= 0.005 and abs(m[1] - (-370.64)) <= 0.005
    c = _mod("chebyshev1", 4, RIPPLE, "mag", fc=100e3)
    assert abs(F.response(c, [2.1475e9]).mag_db[0] - (-358.75)) <= 0.005


# ============================================================================ T6.1-10 high-pass identity
@pytest.mark.parametrize("d", DESIGNS, ids=IDS)
def test_t6_1_10_highpass(d):
    fam, n, rip, bn = d
    lp, hp = _mod(*d), _mod(*d, kind="highpass")
    fc = lp.fc_hz
    fr = _grid(fc)
    a = F.response(hp, fr).mag_db
    b = F.response(lp, fc * fc / fr).mag_db
    assert np.max(np.abs(a - b)) <= 1e-11
    assert hp.zeros_rad_s.size == n and np.all(hp.zeros_rad_s == 0)
    D = F.state_space(hp).D
    h0 = 10 ** (-RIPPLE / 20) if (fam == "chebyshev1" and n % 2 == 0) else 1.0   # closed form (review finding 6)
    assert abs(D / h0 - 1) <= 1e-14


# ============================================================================ T6.1-11 realization
def _logpole_h(z, p, k, w):
    jw = 1j * w[:, None]
    zz, pp = np.asarray(z, complex), np.asarray(p, complex)
    num = np.prod(jw - zz, axis=1) if zz.size else 1.0
    return k * num / np.prod(jw - pp, axis=1)


@pytest.mark.parametrize("d", DESIGNS, ids=IDS)
@pytest.mark.parametrize("fc", FCS)
@pytest.mark.parametrize("kind", ["lowpass", "highpass"])
def test_t6_1_11_realization(d, fc, kind):
    fam, n, rip, bn = d
    f = _mod(*d, fc=fc, kind=kind)
    ss = F.state_space(f)
    A, B, C, D = ss.A, ss.B, ss.C, ss.D
    assert A.dtype.kind == "f" and B.dtype.kind == "f" and C.dtype.kind == "f" and isinstance(D, float)
    assert A.shape == (n, n) and B.shape == (n,) and C.shape == (n,)
    z, p, k = _scipy_zpk(*d, fc=fc, kind=kind)
    ev = np.linalg.eigvals(A)
    assert _match(ev, p) <= 1e-11 * float(np.max(np.abs(p)))
    wc = TWO_PI * fc
    w = wc * np.logspace(-3, 3, 300)
    # test-side log-pole H in normalized variables (x = w / w_c) from scipy's zpk
    x = w / wc
    pn = np.asarray(p, complex) / wc
    zn = np.asarray(z, complex) / wc
    kn = k / wc ** (len(p) - len(z))
    jx = 1j * x[:, None]

    def logpole(zn, pn, kn):
        lnh = math.log(abs(kn)) + (np.sum(np.log(jx - zn), axis=1) if zn.size else 0) - np.sum(np.log(jx - pn), axis=1)
        return np.exp(lnh) * (1 if kn > 0 else -1)
    H = logpole(zn, pn, kn)
    I = np.eye(n)
    Hs = np.array([C @ np.linalg.solve(1j * wi * I - A, B) for wi in w]) + D
    Hsp = Hs - D
    phi = float(np.max(np.abs(Hs - H)) / np.max(np.abs(H)))
    assert phi <= 1e3 * n * EPS                                     # realization vs scipy's design (global)
    # Pointwise fidelity of the REALIZATION to the design it realizes (D6.1-11 (c): "H from the log-pole form"),
    # test-side log-pole evaluation of the design's declared zpk. Pole accuracy against scipy is T6.1-01 (Bessel
    # tolerance 1e-9 there), so using scipy's zpk here would conflate the two checks (author correction, see the
    # 6.1 implementation record, test-defect TD-01).
    Hd = logpole(np.asarray(f.zeros_rad_s, complex) / wc, np.asarray(f.poles_rad_s, complex) / wc,
                 f.gain / wc ** (n - len(f.zeros_rad_s)))
    rel = np.abs(Hs - Hd) / np.abs(Hd)
    rel_sp = np.abs(Hs - H) / np.abs(H)                             # against scipy's design (original assertion)
    if kind == "lowpass":
        assert D == 0.0 and np.max(rel) <= 1e-12 and np.max(rel_sp) <= 1e-12
    else:
        assert np.max(rel[w >= wc]) <= 1e-12 and np.max(rel_sp[w >= wc]) <= 1e-12 and D != 0.0
    assert np.max(np.abs(Hsp - (H - D))) / np.max(np.abs(H)) <= 1e3 * n * EPS
    assert ss.strictly_proper[0] is A


def test_t6_1_11_hpf10_not_refused():
    for fam, rip, bn in (("butterworth", None, "mag"), ("chebyshev1", RIPPLE, "mag"), ("bessel", None, "mag"),
                         ("bessel", None, "delay")):
        for fc in FCS:
            F.state_space(_mod(fam, 10, rip, bn, fc=fc, kind="highpass"))


# ============================================================================ T6.1-12 input validation
@pytest.mark.parametrize("kw", [
    dict(family="ellip", order=2, fc_hz=1e3), dict(family="rc", order=2, fc_hz=1e3),
    dict(family="butterworth", order=0, fc_hz=1e3), dict(family="butterworth", order=11, fc_hz=1e3),
    dict(family="butterworth", order=2.0, fc_hz=1e3), dict(family="butterworth", order=True, fc_hz=1e3),
    dict(family="butterworth", order=2, fc_hz=0.0), dict(family="butterworth", order=2, fc_hz=-1.0),
    dict(family="butterworth", order=2, fc_hz=math.inf), dict(family="butterworth", order=2, fc_hz=math.nan),
    dict(family="chebyshev1", order=2, fc_hz=1e3), dict(family="chebyshev1", order=2, fc_hz=1e3, ripple_db=0.0),
    dict(family="chebyshev1", order=2, fc_hz=1e3, ripple_db=-1.0),
    dict(family="chebyshev1", order=2, fc_hz=1e3, ripple_db=math.inf),
    dict(family="butterworth", order=2, fc_hz=1e3, ripple_db=1.0),
    dict(family="bessel", order=2, fc_hz=1e3, bessel_norm="phase"),
    dict(family="butterworth", order=2, fc_hz=1e3, kind="bandpass"),
    dict(family="butterworth", order=2, fc_hz=1e-7), dict(family="butterworth", order=2, fc_hz=2e15),   # X15
    dict(family="chebyshev1", order=2, fc_hz=1e3, ripple_db=20.5),   # ripple domain (0, 20] dB (finding 8)
])
def test_t6_1_12_validation(kw):
    with pytest.raises(ValueError):
        F.design(**kw)


def test_t6_1_12_other_entry_points():
    f = _mod("butterworth", 2, None, "mag")
    for bad in ([math.nan], [math.inf], ["a"]):
        with pytest.raises((ValueError, TypeError)):
            F.response(f, bad)
        with pytest.raises((ValueError, TypeError)):
            F.step_response(f, bad)
    for fn in (F.response, F.step_response):
        with pytest.raises(TypeError):
            fn("not a filter", [1.0])
        with pytest.raises(ValueError):
            fn(f, [1e3 + 5e2j])                                          # complex input refused (review note 9)
    F.design("chebyshev1", 2, 1e3, ripple_db=20.0)                       # upper end of the ripple domain accepted
    F.design("butterworth", 2, 1e-6), F.design("butterworth", 2, 1e15)  # f_c domain ends accepted
    for fn in (F.noise_bandwidth, F.settling, F.state_space):
        with pytest.raises(TypeError):
            fn("not a filter")


# ============================================================================ T6.1-13 metadata
def test_t6_1_13_metadata():
    f = _mod("butterworth", 4, None, "mag", fc=15e3)
    r, nb, st, ss = F.response(f, [1e3]), F.noise_bandwidth(f), F.settling(f), F.state_space(f)
    for o in (f, r, nb, st, ss):
        assert o.label == "SYNTHETIC"
    assert F.LABEL == "SYNTHETIC" and "laboratory" in F.SCOPE and "UNKNOWN" in F.SCOPE
    assert r.units["group_delay_s"] == "s" and r.units["phase_rad"] == "rad" and r.units["frequencies_hz"] == "Hz"
    assert r.units["mag_db"].startswith("dB") and F.UNITS["poles_rad_s"] == "rad/s"
    assert r.kinds["mag_db"] == "deterministic_transfer" and nb.kinds["one_sided_hz"] == "noise_statistic_parameter"
    assert st.kinds["settling"] == "descriptive"
    c = F.CONVENTIONS["noise_bandwidth"]
    assert "one-sided" in c and "two-sided" in c and "2 B_n" in c and nb.convention == c
    s = F.CONVENTIONS["settling"]
    assert "LAST violation" in s and "not a mask" in s and "not a mask" in st.definition
    assert "never a validity or warm-up mask" in st.note
    assert "Phi_LP(0) = 0" in F.CONVENTIONS["phase"] and "n pi/2" in F.CONVENTIONS["phase"]
    assert "ripple-band edge" in F.CONVENTIONS["fc"] and "-3 dB" in F.CONVENTIONS["fc"]
    assert "rad/s" in F.CONVENTIONS["frequency"] and "Hz" in F.CONVENTIONS["frequency"]
    assert set(F.FAMILIES) == {"rc", "butterworth", "chebyshev1", "bessel"} and F.FILTER_KINDS == ("lowpass", "highpass")
    from fmcwsim import provenance as pv
    assert r.provenance["fingerprint"] == pv.source_fingerprint() and nb.provenance["fingerprint"] == r.provenance["fingerprint"]
    assert f.bessel_norm is None and _mod("bessel", 3, None, "mag").bessel_norm == "mag"
    assert F.design("bessel", 3, 1e3).bessel_norm == "mag"                       # default normalization
    with pytest.raises(Exception):
        f.order = 3                                                              # frozen


# ============================================================================ T6.1-14 stability / conditioning
def test_t6_1_14_validate_hook():
    with pytest.raises(ValueError):
        F._validate(np.array([1j, -1j]), np.array([]), 1.0, "lowpass")
    with pytest.raises(ValueError):
        F._validate(np.array([0.1 + 1j, 0.1 - 1j]), np.array([]), 1.0, "lowpass")
    F._validate(np.array([-1e-3 + 1j, -1e-3 - 1j]), np.array([]), 1.0, "lowpass")
    with pytest.raises(ValueError):                                      # repeated pole (review note X8)
        F._validate(np.array([-1.0, -1.0]), np.array([]), 1.0, "lowpass")
    with pytest.raises(ValueError):                                      # not conjugate-symmetric (X7)
        F._validate(np.array([-1.0 + 1j, -1.0 - 0.5j]), np.array([]), 1.0, "lowpass")


@pytest.mark.parametrize("d", DESIGNS, ids=IDS)
def test_t6_1_14_section_order(d):
    """S6-ORDER convention (review note X5): real pole first, then conjugate pairs by non-decreasing Q."""
    ss = F.state_space(_mod(*d))
    types = [s["type"] for s in ss.sections]
    assert types == sorted(types, key=lambda x: x != "real")
    qs = [s["Q"] for s in ss.sections if s["type"] == "pair"]
    assert all(b >= a for a, b in zip(qs, qs[1:]))


@pytest.mark.parametrize("kind", ["lowpass", "highpass"])
@pytest.mark.parametrize("fam,n,rip,bn", [("butterworth", 4, None, "mag"), ("chebyshev1", 5, RIPPLE, "mag"),
                                          ("bessel", 10, None, "mag"), ("butterworth", 3, None, "mag")])
def test_t6_1_14_fidelity_hook(kind, fam, n, rip, bn):
    f = _mod(fam, n, rip, bn, fc=15e3, kind=kind)
    ss = F.state_space(f)
    F._fidelity(ss.A, ss.B, ss.C, ss.D, f.poles_rad_s, f.gain, kind, f.fc_hz)       # accepted
    # corrupt the inter-section coupling in A (first nonzero entry below the first block) and a section C entry
    A2 = ss.A.copy()
    blk = 1 if ss.sections[0]["type"] == "real" else 2
    rows, cols = np.nonzero(A2[blk:, :blk])
    assert rows.size > 0
    A2[blk + rows[0], cols[0]] *= 1 + 1e-6
    with pytest.raises(ValueError):
        F._fidelity(A2, ss.B, ss.C, ss.D, f.poles_rad_s, f.gain, kind, f.fc_hz)
    C2 = ss.C.copy()
    j = int(np.flatnonzero(C2[:blk] != 0)[0]) if np.any(C2[:blk] != 0) else int(np.flatnonzero(C2 != 0)[0])
    C2[j] *= 1 + 1e-6
    with pytest.raises(ValueError):
        F._fidelity(ss.A, ss.B, C2, ss.D, f.poles_rad_s, f.gain, kind, f.fc_hz)


def test_t6_1_14_bessel_residual_and_report():
    for n in range(1, 11):
        for bn in ("mag", "delay"):
            c = _mod("bessel", n, None, bn).conditioning
            assert c["root_residual"] <= 1e-12
            assert c["fidelity_phi_r"] <= c["tau_fid"] and c["stability_margin_rad_s"] > 0
    c = _mod("butterworth", 10, None, "mag").conditioning
    assert c["root_residual"] is None and c["cancellation_factor"] > 1


# ============================================================================ T6.1-15 phase
@pytest.mark.parametrize("d", DESIGNS, ids=IDS)
@pytest.mark.parametrize("fc", FCS)
@pytest.mark.parametrize("kind", ["lowpass", "highpass"])
def test_t6_1_15_phase(d, fc, kind):
    fam, n, rip, bn = d
    f = _mod(*d, fc=fc, kind=kind)
    z, p, k = _scipy_zpk(*d, fc=fc, kind=kind)
    fr = _grid(fc)
    ph_s = np.unwrap(np.angle(_h_scipy(z, p, k, fr)))
    # unwrap validity (review finding 7): the TRUE phase increment between grid points, as a sum of principal
    # arguments of factor ratios (each factor turns by less than pi between neighbours), must be below pi
    jw = 1j * TWO_PI * fr
    pa = np.asarray(p, complex)
    inc = -np.sum(np.angle((jw[1:, None] - pa) / (jw[:-1, None] - pa)), axis=1)
    if len(z):
        za = np.asarray(z, complex)
        inc = inc + np.sum(np.angle((jw[1:, None] - za) / (jw[:-1, None] - za)), axis=1)
    assert np.max(np.abs(inc)) < math.pi
    assert np.max(np.abs(np.diff(ph_s) - inc)) <= 1e-9
    lim = 0.0 if kind == "lowpass" else n * math.pi / 2
    ph_s = ph_s + TWO_PI * round((lim - ph_s[0]) / TWO_PI)
    assert abs(ph_s[0] - lim) < math.pi
    ph = F.response(f, fr).phase_rad
    assert np.max(np.abs(ph - ph_s)) <= 8 * n * EPS * math.pi + 1e-13
    if kind == "lowpass":
        assert abs(F.response(f, [1e6 * fc]).phase_rad[0] - (-n * math.pi / 2)) <= 1e-4
        assert F.response(f, [0.0]).phase_rad[0] == 0.0
    else:
        assert abs(F.response(f, [1e-6 * fc]).phase_rad[0] - n * math.pi / 2) <= 1e-4
        assert abs(F.response(f, [1e9 * fc]).phase_rad[0]) <= 1e-4


# ============================================================================ T6.1-16 HP group delay near 0
@pytest.mark.parametrize("d", DESIGNS, ids=IDS)
def test_t6_1_16_hp_group_delay_near_zero(d):
    fam, n, rip, bn = d
    f = _mod(*d, kind="highpass")
    z, p, k = _scipy_zpk(*d, kind="highpass")
    fr = f.fc_hz * np.array([1e-12, 1e-9, 1e-6])
    tg = F.response(f, fr).group_delay_s
    w = TWO_PI * fr
    jw = 1j * w[:, None]
    tg_or = -np.real(np.sum(1.0 / (jw - np.asarray(z, complex)), axis=1) - np.sum(1.0 / (jw - np.asarray(p, complex)), axis=1))
    tol = 64 * n * EPS * float(np.sum(1.0 / np.abs(np.real(p))))
    assert np.all(np.isfinite(tg)) and np.max(np.abs(tg - tg_or)) <= tol
    assert abs(tg[0] - tg[1]) <= 1e-6 * abs(tg[1])                    # continuous at 0+
    r0 = F.response(f, [0.0])
    assert np.isnan(r0.group_delay_s[0]) and np.isnan(r0.phase_rad[0]) and r0.h[0] == 0
    if (fam, n) == ("butterworth", 4):
        assert abs(tg[0] * f.wc_rad_s - 2.6131) <= 5e-5
