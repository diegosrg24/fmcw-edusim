"""Stage 6 - IF and filtering, increment 6.1: ideal analog filter primitives. SYNTHETIC.

Specification (binding): docs/reviews/6.1_filter_primitives_preregistration.md, revision 5 (derivations D6.1-1 ...
D6.1-11, tests T6.1-01 ... T6.1-16), with its independent derivation reviews (bc6a4bc, ad53f44, 8bf37a8).
Implementation record: docs/reviews/6.1_implementation_record.md.

WHAT IT DOES. Designs ideal linear time-invariant analog filters and reports their deterministic transfer
properties: first-order RC, Butterworth, Chebyshev type I and Bessel-Thomson, orders 1 ... 10 (RC: 1), low-pass and
high-pass (s -> w_c^2/s). For a design it gives H(jw), the magnitude in dB by a log-pole sum, the anchored phase,
the group delay, the white-noise bandwidth (one-sided B_n and two-sided beta_n = 2 B_n, normalizer max|H|^2), the
analytic step response, descriptive settling metrics (2 % and 1 %, LAST violation of the band) and one real
state-space realization (series cascade of unity-normalized sections, built from normalized poles and
frequency-scaled; the high-pass direct term D is retained).

CONVENTIONS.
* f in Hz, w = 2 pi f in rad/s; poles and zeros in rad/s; times in s.
* f_c is the -3 dB frequency for RC, Butterworth and Bessel "mag" (default); the ripple-band EDGE for Chebyshev I
  (|H(f_c)| = -ripple dB, not -3 dB); the delay normalization tau_g(0) = 1/w_c for Bessel "delay".
* Phase: continuous branch with Phi_LP(0) = 0 and Phi_HP(0+) = n pi/2; never reduced modulo 2 pi.
* B_n one-sided = integral_0^inf |H(f)|^2 df / max_f |H|^2 (Hz); two-sided beta_n = 2 B_n (project convention D-6).
  An ideal standalone high-pass has infinite integrated white-noise bandwidth: inf with a reason, never a number.
* Settling: t_s(delta) = sup{t >= 0 : |s(t) - s(inf)| > delta |ref|}, ref = H(0) (LP) or D (HP); descriptive step
  metrics only, NEVER a validity or warm-up mask duration (6.2a masks are bound-based).
* Realization: H(jw) = C (jw I - A)^-1 B + D; D = 0 for low-pass, D = H_LP(0) for high-pass. Sections ordered: real
  pole first, then conjugate pairs by increasing pole quality factor Q = |p| / (-2 Re p) (6.1 section-order
  convention; S6-ORDER: the transient growth of e^{At} depends on this order, H does not).

WHAT IT IS NOT. No IF waveform, no radar scene, no noise realization, no SNR, no state propagation (6.2a), no
HPF-LPF cascade (6.3), no laboratory filter (family, order and f_c of the laboratory IF filter are UNKNOWN), no
component tolerances, op-amp limits or parasitic coupling. A successful design does not guarantee accurate state
propagation in a later increment.

scipy.signal is NOT used here (it is the test oracle); scipy.optimize.brentq is used for scalar root refinement.
"""
from __future__ import annotations

import functools
import math
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np
from scipy.optimize import brentq

from . import provenance as pv

EPS = float(np.finfo(float).eps)
FAMILIES = ("rc", "butterworth", "chebyshev1", "bessel")
FILTER_KINDS = ("lowpass", "highpass")
BESSEL_NORMS = ("mag", "delay")
MAX_ORDER = 10
FC_MIN_HZ, FC_MAX_HZ = 1.0e-6, 1.0e15          # numerical domain of the design (ASSUMPTION; overflow guard)
FID_POINTS, FID_DECADES = 300, 3.0              # phi_r grid: 300 log-spaced points on [1e-3, 1e3] f_c
GRAZE_REL = 1.0e-2                              # near-grazing flag: an extremum within 1 % of the band (record I-01)
TAIL_REL = 1.0e-9                               # extremum enumeration horizon: tail <= 1e-9 |ref|
RIPPLE_MAX_DB = 20.0                            # Chebyshev ripple domain (0, 20] dB: settling cost grows ~10x per
#                                                 20 dB of ripple (review 6.1 finding 8; ASSUMPTION, record I-06)

UNITS = MappingProxyType({
    "fc_hz": "Hz", "frequencies_hz": "Hz", "poles_rad_s": "rad/s", "zeros_rad_s": "rad/s", "h": "1 (voltage ratio)",
    "mag_db": "dB re 1 (voltage ratio)", "phase_rad": "rad", "group_delay_s": "s", "one_sided_hz": "Hz",
    "two_sided_hz": "Hz", "alt_dc_ref_hz": "Hz", "t_s": "s", "step": "1 (output / input step height)",
    "t_s_2pct_s": "s", "t_s_1pct_s": "s", "t_peak_s": "s", "overshoot": "1 (fraction of H(0))",
    "undershoot": "1 (fraction of |D|)", "A": "rad/s", "B": "rad/s (input scaling)", "C": "1", "D": "1",
})
KINDS = MappingProxyType({
    "h": "deterministic_transfer", "mag_db": "deterministic_transfer", "phase_rad": "deterministic_transfer",
    "group_delay_s": "deterministic_transfer", "one_sided_hz": "noise_statistic_parameter",
    "two_sided_hz": "noise_statistic_parameter", "alt_dc_ref_hz": "noise_statistic_parameter",
    "step": "deterministic_transfer", "settling": "descriptive", "overshoot": "descriptive",
    "undershoot": "descriptive", "state_space": "realization", "conditioning": "numerical_report",
})
CONVENTIONS = MappingProxyType({
    "frequency": "f in Hz; angular frequency w = 2 pi f in rad/s; poles, zeros and state matrices in rad/s",
    "fc": "rc, butterworth, bessel 'mag' (default): -3 dB frequency; chebyshev1: ripple-band edge "
          "(|H(f_c)| = -ripple dB, not the -3 dB point; ripple domain (0, 20] dB); bessel 'delay': tau_g(0) = 1/w_c",
    "phase": "continuous branch, Phi_LP(0) = 0, Phi_HP(0+) = n pi/2 (zeros at the origin), Phi_LP(inf) = -n pi/2, "
             "Phi_HP(inf) = 0; never reduced modulo 2 pi; HP phase and group delay are NaN at exactly f = 0",
    "group_delay": "tau_g = -dPhi/dw in s (sum of pole and zero terms); it is not the phase delay -Phi/w",
    "noise_bandwidth": "one-sided B_n = integral over f from 0 to inf of |H(f)|^2 df / max|H|^2 (Hz); two-sided "
                       "beta_n = 2 B_n (project convention D-6); normalizer = maximum VALUE of |H|^2 (closed form), "
                       "no single reference frequency; ideal standalone high-pass: infinite (inf, reason)",
    "settling": "t_s(delta) = LAST violation of the band |s(t) - s(inf)| > delta |ref| (ref = H(0) LP, D HP), "
                "delta = 2 % and 1 %; descriptive step-response metric, not a mask duration",
    "realization": "series cascade of unity-normalized controllable-form sections built from NORMALIZED poles and "
                   "frequency-scaled (A = w_c A_n, B = w_c B_n, C = C_n, D = D_n); H(jw) = C (jwI - A)^-1 B + D",
    "section_order": "real pole first (odd order), then conjugate pairs by increasing Q = |p|/(-2 Re p)",
    "magnitude_db": "20 log10|H| by the log-pole sum 20 log10 G + sum 20 log10|jx - z| - sum 20 log10|jx - p|",
})
SCOPE = ("ideal LTI analog filter primitives (design, transfer, group delay, white-noise bandwidth, step response, "
         "descriptive settling, state-space realization); no radar signal, no noise realization, no state "
         "propagation, no laboratory filter (UNKNOWN)")
LABEL = "SYNTHETIC"


@functools.lru_cache(maxsize=1)
def _provenance():
    return MappingProxyType(dict(pv.describe()))


# ----------------------------------------------------------------------------- dataclasses
@dataclass(frozen=True)
class AnalogFilter:
    """An ideal analog filter design (D6.1-1 ... D6.1-5). Poles: LHP, conjugate pairs adjacent (upper member first),
    in section order. SYNTHETIC."""
    family: str
    kind: str
    order: int
    fc_hz: float
    ripple_db: float | None
    bessel_norm: str | None
    poles_rad_s: np.ndarray
    zeros_rad_s: np.ndarray
    gain: float
    conditioning: MappingProxyType
    prototype_poles: np.ndarray            # normalized LOW-PASS prototype poles q_k (w_c = 1 rad/s)
    prototype_gain: float                   # K_n of the normalized low-pass prototype
    h0_lowpass: float                       # H_LP(0) = K_n / prod(-q_k)  (= D of the high-pass)
    units: MappingProxyType = UNITS
    conventions: MappingProxyType = CONVENTIONS
    label: str = LABEL
    scope: str = SCOPE

    @property
    def wc_rad_s(self) -> float:
        return 2.0 * math.pi * self.fc_hz


@dataclass(frozen=True)
class FilterResponse:
    """Steady-state transfer at the requested frequencies. SYNTHETIC; deterministic_transfer."""
    frequencies_hz: np.ndarray
    h: np.ndarray
    mag_db: np.ndarray
    phase_rad: np.ndarray
    group_delay_s: np.ndarray
    units: MappingProxyType = UNITS
    kinds: MappingProxyType = KINDS
    conventions: MappingProxyType = CONVENTIONS
    provenance: MappingProxyType = field(default_factory=dict)
    label: str = LABEL


@dataclass(frozen=True)
class NoiseBandwidth:
    """White-noise bandwidth (D6.1-7). SYNTHETIC; noise_statistic_parameter."""
    one_sided_hz: float
    two_sided_hz: float
    h_max: float
    h_dc: float
    alt_dc_ref_hz: float          # secondary: integral / |H(0)|^2 (differs from B_n only for even-order Chebyshev I)
    reason: str | None
    convention: str = CONVENTIONS["noise_bandwidth"]
    units: MappingProxyType = UNITS
    kinds: MappingProxyType = KINDS
    provenance: MappingProxyType = field(default_factory=dict)
    label: str = LABEL


@dataclass(frozen=True)
class SettlingMetrics:
    """Descriptive step-response metrics (D6.1-8). SYNTHETIC; descriptive; NOT a validity or warm-up mask."""
    kind: str
    final_value: float
    reference_value: float
    overshoot: float | None        # LP: (max s - H(0)) / H(0), >= 0; HP: None
    t_peak_s: float | None         # LP: instant of the maximum of s (None if s never exceeds H(0)); HP: None
    undershoot: float | None       # HP: max(0, -min s) / |D|; LP: None
    t_s_2pct_s: float
    t_s_1pct_s: float
    grazing_2pct: bool             # an extremum of |e| at or after the last violation within GRAZE_REL of the 2 % band
    grazing_1pct: bool
    roundoff_ambiguous_2pct: bool  # an extremum at or after the last violation within eta of the band, D6.1-8 (d)
    roundoff_ambiguous_1pct: bool
    definition: str = CONVENTIONS["settling"]
    note: str = "descriptive step-response metric; never a validity or warm-up mask duration"
    units: MappingProxyType = UNITS
    kinds: MappingProxyType = KINDS
    provenance: MappingProxyType = field(default_factory=dict)
    label: str = LABEL


@dataclass(frozen=True)
class StateSpace:
    """Real realization H(jw) = C (jwI - A)^-1 B + D (D6.1-10). The strictly proper part is (A, B, C) with D = 0.
    A (n, n), B (n,), C (n,), D scalar. SYNTHETIC."""
    A: np.ndarray
    B: np.ndarray
    C: np.ndarray
    D: float
    sections: tuple
    section_order: str
    fidelity_phi_r: float
    units: MappingProxyType = UNITS
    conventions: MappingProxyType = CONVENTIONS
    label: str = LABEL

    @property
    def strictly_proper(self):
        """(A, B, C) of the strictly proper part H_sp = H - D."""
        return self.A, self.B, self.C


# ----------------------------------------------------------------------------- input validation
def _check_family(family):
    if not isinstance(family, str) or family not in FAMILIES:
        raise ValueError(f"family must be one of {FAMILIES}, got {family!r}")


def _check_order(family, order):
    if isinstance(order, bool) or not isinstance(order, (int, np.integer)):
        raise ValueError(f"order must be an int, got {order!r}")
    order = int(order)
    if family == "rc" and order != 1:
        raise ValueError("an RC filter is first order only (order = 1)")
    if not 1 <= order <= MAX_ORDER:
        raise ValueError(f"order must satisfy 1 <= order <= {MAX_ORDER}, got {order}")
    return order


def _check_positive(x, name, lo=0.0, hi=math.inf):
    if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a real number, got {x!r}")
    x = float(x)
    if not math.isfinite(x) or x <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {x!r}")
    if not lo <= x <= hi:
        raise ValueError(f"{name} must lie in [{lo:g}, {hi:g}], got {x!r}")
    return x


# ----------------------------------------------------------------------------- normalized prototypes (w_c = 1)
def _order_sections(poles):
    """Real pole first, then conjugate pairs (upper member first) by increasing Q; exact conjugate symmetry."""
    poles = np.asarray(poles, complex)
    tol = 1e-12 * max(1.0, float(np.max(np.abs(poles))))
    real = sorted(float(p.real) for p in poles if abs(p.imag) <= tol)
    upper = [p for p in poles if p.imag > tol]
    upper.sort(key=lambda p: (abs(p) / (-2.0 * p.real), abs(p)))
    out = [complex(r, 0.0) for r in real]
    for p in upper:
        out += [complex(p.real, p.imag), complex(p.real, -p.imag)]
    if len(out) != len(poles):
        raise ValueError("poles are not conjugate-symmetric")
    return np.array(out, complex)


def _butterworth(n):
    k = np.arange(1, n + 1)
    ang = math.pi * (2 * k + n - 1) / (2 * n)
    p = np.cos(ang) + 1j * np.sin(ang)
    if n % 2 == 1:
        p[(n - 1) // 2] = -1.0 + 0j                  # k = (n+1)/2: exactly -1
    return _order_sections(p), 1.0


def _chebyshev1(n, ripple_db):
    eps2 = math.expm1(ripple_db * math.log(10.0) / 10.0)        # 10^(r/10) - 1 without cancellation
    eps = math.sqrt(eps2)
    a = math.asinh(1.0 / eps) / n
    k = np.arange(1, n + 1)
    th = (2 * k - 1) * math.pi / (2 * n)
    p = -math.sinh(a) * np.sin(th) + 1j * math.cosh(a) * np.cos(th)
    if n % 2 == 1:
        p[(n - 1) // 2] = complex(-math.sinh(a), 0.0)   # theta = pi/2: real pole
    p = _order_sections(p)
    h0 = 1.0 / math.sqrt(1.0 + eps2) if n % 2 == 0 else 1.0
    return p, h0


def _bessel_coeffs(n):
    """Reverse Bessel polynomial theta_n(s) = sum_k (n+k)!/((n-k)! k! 2^k) s^(n-k); highest power first (exact)."""
    return [math.factorial(n + k) // (math.factorial(n - k) * math.factorial(k) * 2 ** k) for k in range(n + 1)]


_POLISH_DIGITS = 50


def _polish(c, r, iters=60):
    """Newton polishing of one root of the polynomial with EXACT integer coefficients c (highest power first), carried
    out in 50-digit decimal arithmetic (complex numbers as pairs of Decimal) and rounded once to double. The root is
    simple (Bessel polynomials have simple roots), so Newton converges quadratically from the np.roots estimate; the
    returned double is then within about one rounding of the exact root (author correction BD-01: polishing in double
    precision left Bessel-10 poles 6e-13 ... 2.5e-12 from a 60-digit reference)."""
    import decimal
    D = decimal.Decimal
    with decimal.localcontext() as ctx:
        ctx.prec = _POLISH_DIGITS
        cd = [D(int(k)) for k in c]
        x, y = D(repr(float(r.real))), D(repr(float(r.imag)))
        tiny = D(10) ** (-(_POLISH_DIGITS - 8))
        for _ in range(iters):
            fr = fi = dr = di = D(0)
            for ck in cd:
                dr, di = dr * x - di * y + fr, dr * y + di * x + fi          # d = d r + f
                fr, fi = fr * x - fi * y + ck, fr * y + fi * x                # f = f r + c_k
            den = dr * dr + di * di
            if den == 0:
                break
            sr, si = (fr * dr + fi * di) / den, (fi * dr - fr * di) / den    # step = f / d
            x, y = x - sr, y - si
            if sr * sr + si * si <= (tiny * tiny) * (x * x + y * y):
                break
        return complex(float(x), float(y))


def _bessel(n, norm):
    c = _bessel_coeffs(n)
    cf = np.array(c, float)
    roots = np.roots(cf)
    tol = 1e-8 * max(1.0, float(np.max(np.abs(roots))))
    pol = []
    for r in roots:
        if abs(r.imag) <= tol:
            pol.append(complex(_polish(c, complex(r.real, 0.0)).real, 0.0))
        elif r.imag > 0:
            q = _polish(c, complex(r))
            pol += [q, q.conjugate()]
    p = _order_sections(np.array(pol, complex))
    if len(p) != n:
        raise ValueError("Bessel root finding failed")
    resid = max(abs(np.polyval(cf, x)) / float(np.sum(np.abs(cf) * np.abs(x) ** np.arange(n, -1, -1)))
                for x in p)
    if norm == "mag":
        lnK = float(np.sum(np.log(np.abs(p))))
        g = lambda w: lnK - float(np.sum(np.log(np.abs(1j * w - p)))) + 0.5 * math.log(2.0)
        hi = 1.0
        while g(hi) > 0.0:
            hi *= 2.0
        w3 = brentq(g, 0.0, hi, xtol=1e-15 * hi, rtol=4.5 * EPS, maxiter=500)
        p = p / w3
        w3_resid = abs(g(w3))
    else:
        w3, w3_resid = None, None
    return p, 1.0, resid, w3, w3_resid


def _prototype(family, order, ripple_db, bessel_norm):
    """Normalized LOW-PASS prototype: poles q_k (w_c = 1), H_LP(0) = h0; K_n = h0 prod(-q_k)."""
    info = {"root_residual": None, "bessel_w3": None, "bessel_w3_residual": None}
    if family == "rc":
        q, h0 = np.array([-1.0 + 0j]), 1.0
    elif family == "butterworth":
        q, h0 = _butterworth(order)
    elif family == "chebyshev1":
        q, h0 = _chebyshev1(order, ripple_db)
    else:
        q, h0, resid, w3, w3r = _bessel(order, bessel_norm)
        info.update(root_residual=float(resid), bessel_w3=w3, bessel_w3_residual=w3r)
    prod = float(np.real(np.prod(-q)))
    return q, h0 * prod, h0, info


def _normalized(filt):
    """(G, z, p) of the NORMALIZED filter H_n(s), s in units of w_c: H(jw) = H_n(j w / w_c)."""
    q = filt.prototype_poles
    if filt.kind == "lowpass":
        return filt.prototype_gain, np.zeros(0, complex), q
    p = _order_sections(1.0 / q)
    return filt.h0_lowpass, np.zeros(filt.order, complex), p


def _ln_abs_h(G, z, p, x):
    """ln|H_n(jx)| by the log-pole sum (x real array). -inf where a zero at the origin is hit."""
    x = np.asarray(x, float)[..., None]
    jx = 1j * x
    with np.errstate(divide="ignore"):
        lz = np.sum(np.log(np.abs(jx - z)), axis=-1) if z.size else 0.0
        return math.log(abs(G)) + lz - np.sum(np.log(np.abs(jx - p)), axis=-1)


def _log10_abs_h(G, z, p, x):
    x = np.asarray(x, float)[..., None]
    jx = 1j * x
    with np.errstate(divide="ignore"):
        lz = np.sum(np.log10(np.abs(jx - z)), axis=-1) if z.size else 0.0
        return math.log10(abs(G)) + lz - np.sum(np.log10(np.abs(jx - p)), axis=-1)


def _phase(G, z, p, x):
    """Anchored continuous phase (D6.1-6): sum of atan2 terms, each continuous in x because Re p < 0."""
    x = np.asarray(x, float)[..., None]
    ph = (0.0 if G > 0 else math.pi) - np.sum(np.arctan2(x - p.imag, -p.real), axis=-1)
    if z.size:
        ph = ph + np.sum(np.arctan2(x - z.imag, -z.real), axis=-1)
    return ph


def _h_complex(G, z, p, x):
    return np.exp(_ln_abs_h(G, z, p, x)) * np.exp(1j * _phase(G, z, p, x))


# ----------------------------------------------------------------------------- realization (D6.1-10)
def _sections(p, kind):
    """Unity-normalized controllable-form sections from normalized poles p (already in section order)."""
    secs, i = [], 0
    while i < len(p):
        if p[i].imag == 0.0:
            a = -p[i].real
            if kind == "lowpass":
                secs.append(("real", np.array([[-a]]), np.array([1.0]), np.array([a]), 0.0, {"a": a, "Q": 0.5}))
            else:
                secs.append(("real", np.array([[-a]]), np.array([1.0]), np.array([-a]), 1.0, {"a": a, "Q": 0.5}))
            i += 1
        else:
            w2 = float(p[i].real ** 2 + p[i].imag ** 2)
            zz = float(-2.0 * p[i].real)
            Q = math.sqrt(w2) / zz
            A = np.array([[0.0, 1.0], [-w2, -zz]])
            B = np.array([0.0, 1.0])
            if kind == "lowpass":
                secs.append(("pair", A, B, np.array([w2, 0.0]), 0.0, {"w2": w2, "z": zz, "Q": Q}))
            else:
                secs.append(("pair", A, B, np.array([-w2, -zz]), 1.0, {"w2": w2, "z": zz, "Q": Q}))
            i += 2
    return secs


def _cascade(secs, g0):
    _, A, B, C, D, _ = secs[0]
    for _, A2, B2, C2, D2, _ in secs[1:]:
        n1, n2 = A.shape[0], A2.shape[0]
        An = np.zeros((n1 + n2, n1 + n2))
        An[:n1, :n1] = A
        An[n1:, n1:] = A2
        An[n1:, :n1] = np.outer(B2, C)
        B = np.concatenate([B, B2 * D])
        C = np.concatenate([D2 * C, C2])
        D = D2 * D
        A = An
    return A, B, g0 * C, g0 * D


def _realize(filt):
    G, z, p = _normalized(filt)
    secs = _sections(p, filt.kind)
    g0 = filt.h0_lowpass
    An, Bn, Cn, Dn = _cascade(secs, g0)
    wc = filt.wc_rad_s
    meta = tuple(MappingProxyType({"type": s[0], **s[5]}) for s in secs)
    return wc * An, wc * Bn, Cn.copy(), float(Dn), meta


def _ss_response(A, B, C, D, w):
    n = A.shape[0]
    I = np.eye(n)
    return np.array([C @ np.linalg.solve(1j * x * I - A, B) for x in w]) + D


def _fidelity(A, B, C, D, poles, gain, kind, f_c):
    """phi_r = max_w |C (jwI - A)^-1 B + D - H(jw)| / max_w |H(jw)| on 300 log-spaced points [1e-3, 1e3] f_c, H from
    the log-pole form of (poles, gain, kind). Raises ValueError above tau_fid = 1e3 n eps (D6.1-11 (c)). Returns
    phi_r. Private hook (R6.1R-04)."""
    A = np.asarray(A, float); B = np.asarray(B, float).ravel(); C = np.asarray(C, float).ravel()
    poles = np.asarray(poles, complex)
    n = poles.size
    f_c = float(f_c)
    wc = 2.0 * math.pi * f_c
    w = wc * np.logspace(-FID_DECADES, FID_DECADES, FID_POINTS)
    zeros = np.zeros(n if kind == "highpass" else 0, complex)
    # log-pole H in normalized variables: H(jw) = G_n prod(jx - z) / prod(jx - p/wc), G_n = gain / wc^(n - nz)
    pn = poles / wc
    Gn = float(gain) / wc ** (n - zeros.size)
    H = _h_complex(Gn, zeros, pn, w / wc)
    Hs = _ss_response(A, B, C, float(D), w)
    phi = float(np.max(np.abs(Hs - H)) / np.max(np.abs(H)))
    tau = 1e3 * n * EPS
    if not phi <= tau:
        raise ValueError(f"realization fidelity phi_r = {phi:.3e} exceeds tau_fid = {tau:.3e} (D6.1-11 (c))")
    return phi


def _validate(poles, zeros, gain, kind):
    """Stability, structure and distinctness checks of a pole/zero/gain set (D6.1-11 (a)); private hook
    (R6.1D-11). Raises ValueError; returns a report dict."""
    if kind not in FILTER_KINDS:
        raise ValueError(f"kind must be one of {FILTER_KINDS}, got {kind!r}")
    p = np.asarray(poles, complex).ravel()
    z = np.asarray(zeros, complex).ravel()
    if p.size == 0 or not np.all(np.isfinite(p)) or not np.all(np.isfinite(z)):
        raise ValueError("poles and zeros must be finite and at least one pole must exist")
    g = float(gain)
    if not math.isfinite(g) or g <= 0.0:
        raise ValueError(f"gain must be finite and > 0, got {gain!r}")
    smax = float(np.max(p.real))
    if not smax < 0.0:
        raise ValueError(f"unstable or marginally stable design: max Re p = {smax!r} (strict stability required)")
    scale = float(np.max(np.abs(p)))
    if np.max(np.abs(np.sort_complex(p) - np.sort_complex(np.conj(p)))) > 1e-12 * scale:
        raise ValueError("poles are not conjugate-symmetric")
    if kind == "lowpass" and z.size:
        raise ValueError("a low-pass design of these families has no finite zeros")
    if kind == "highpass" and (z.size != p.size or np.any(z != 0)):
        raise ValueError("a high-pass design has n zeros at the origin")
    d = np.abs(p[:, None] - p[None, :])
    np.fill_diagonal(d, np.inf)
    sep = float(np.min(d)) / scale if p.size > 1 else math.inf
    if not sep > 1e-8:
        raise ValueError(f"repeated or nearly repeated poles (relative separation {sep:.2e}); not supported")
    return {"stability_margin_rad_s": -smax, "stability_margin_rel": -smax / scale, "min_pole_separation_rel": sep}


# ----------------------------------------------------------------------------- design
def design(family, order, fc_hz, kind="lowpass", ripple_db=None, bessel_norm="mag") -> AnalogFilter:
    """Design an ideal analog filter (D6.1-1 ... D6.1-5, D6.1-11). family in FAMILIES, 1 <= order <= 10 (rc: 1),
    fc_hz in Hz (meaning per family, see CONVENTIONS['fc']), kind 'lowpass' | 'highpass', ripple_db (0 < ripple_db <= 20 dB, required
    for chebyshev1 only), bessel_norm 'mag' (default) | 'delay' (bessel only). Every design is checked for
    stability, pole accuracy and realization fidelity; a failing design raises ValueError."""
    _check_family(family)
    order = _check_order(family, order)
    fc = _check_positive(fc_hz, "fc_hz", FC_MIN_HZ, FC_MAX_HZ)
    if not isinstance(kind, str) or kind not in FILTER_KINDS:
        raise ValueError(f"kind must be one of {FILTER_KINDS}, got {kind!r}")
    if not isinstance(bessel_norm, str) or bessel_norm not in BESSEL_NORMS:
        raise ValueError(f"bessel_norm must be one of {BESSEL_NORMS}, got {bessel_norm!r}")
    if family == "chebyshev1":
        if ripple_db is None:
            raise ValueError("chebyshev1 requires ripple_db > 0 (dB)")
        ripple = _check_positive(ripple_db, "ripple_db", 0.0, RIPPLE_MAX_DB)
    else:
        if ripple_db is not None:
            raise ValueError("ripple_db applies to chebyshev1 only")
        ripple = None
    norm = bessel_norm if family == "bessel" else None
    q, K, h0, info = _prototype(family, order, ripple, norm)
    wc = 2.0 * math.pi * fc
    if kind == "lowpass":
        poles = wc * q
        zeros = np.zeros(0, complex)
        gain = float(K * wc ** order)
    else:
        poles = wc * _order_sections(1.0 / q)
        zeros = np.zeros(order, complex)
        gain = float(h0)
    rep = _validate(poles, zeros, gain, kind)
    filt = AnalogFilter(family, kind, order, fc, ripple, norm, poles, zeros, gain, MappingProxyType({}), q, float(K),
                        float(h0))
    A, B, C, D, _ = _realize(filt)
    phi = _fidelity(A, B, C, D, poles, gain, kind, fc)
    # pointwise relative errors (reported; T6.1-11 asserts LP all w, HP w >= w_c)
    w = wc * np.logspace(-FID_DECADES, FID_DECADES, FID_POINTS)
    G, z, p = _normalized(filt)
    H = _h_complex(G, z, p, w / wc)
    rel = np.abs(_ss_response(A, B, C, D, w) - H) / np.abs(H)
    lp_pw = float(np.max(rel)) if kind == "lowpass" else None
    hp_pw = float(np.max(rel[w >= wc])) if kind == "highpass" else None
    a, _, _ = _step_residues(filt)
    ref = abs(h0)
    cond = dict(rep)
    cond.update(info)
    cond.update({"fidelity_phi_r": phi, "tau_fid": 1e3 * order * EPS, "lp_pointwise_rel": lp_pw,
                 "hp_pointwise_rel_above_fc": hp_pw, "cancellation_factor": float(np.sum(np.abs(a)) / ref),
                 "pole_source": {"rc": "closed form", "butterworth": "closed form D6.1-2",
                                 "chebyshev1": "closed form D6.1-3",
                                 "bessel": "polynomial roots (numpy.roots, then Newton polish in 50-digit decimal "
                                            "arithmetic on the exact integer coefficients) D6.1-4"}[family]})
    return AnalogFilter(family, kind, order, fc, ripple, norm, poles, zeros, gain, MappingProxyType(cond), q,
                        float(K), float(h0))


def _check_filter(filt):
    if not isinstance(filt, AnalogFilter):
        raise TypeError("filt must be an AnalogFilter from design()")


# ----------------------------------------------------------------------------- response (D6.1-6, D6.1-9)
def _freq_array(f_hz, name="f_hz"):
    if np.iscomplexobj(f_hz):
        raise ValueError(f"{name} must be real (complex input refused)")
    f = np.asarray(f_hz, dtype=float)
    if not np.all(np.isfinite(f)):
        raise ValueError(f"{name} must be finite real numbers")
    return f


def response(filt, f_hz) -> FilterResponse:
    """H(j 2 pi f), 20 log10|H| (log-pole sum, robust to very large attenuation), anchored phase (rad) and group
    delay tau_g = -dPhi/dw (s) at the frequencies f_hz (Hz, any sign). High-pass at exactly f = 0: H = 0,
    mag_db = -inf, phase and group delay NaN."""
    _check_filter(filt)
    f = _freq_array(f_hz)
    G, z, p = _normalized(filt)
    x = f / filt.fc_hz                     # = w / w_c
    mag_db = 20.0 * _log10_abs_h(G, z, p, x)
    ph = _phase(G, z, p, x)
    xx = x[..., None]
    tg = np.sum((-p.real) / (p.real ** 2 + (xx - p.imag) ** 2), axis=-1)
    h = np.exp(_ln_abs_h(G, z, p, x)) * np.exp(1j * ph)
    if filt.kind == "highpass":
        at0 = (f == 0.0)
        ph = np.where(at0, np.nan, ph)
        tg = np.where(at0, np.nan, tg)
        h = np.where(at0, 0.0 + 0.0j, h)
    return FilterResponse(f.copy(), h, mag_db, ph, tg / filt.wc_rad_s, provenance=_provenance())


# ----------------------------------------------------------------------------- noise bandwidth (D6.1-7)
def noise_bandwidth(filt) -> NoiseBandwidth:
    """One-sided B_n (Hz) and two-sided beta_n = 2 B_n by the residue sum, normalizer max|H|^2 (closed form).
    Ideal standalone high-pass: inf with a reason."""
    _check_filter(filt)
    h0 = filt.h0_lowpass
    h_max = 1.0                            # by construction of K for every family (D6.1-3, D6.1-7)
    if filt.kind == "highpass":
        reason = "ideal standalone high-pass: infinite integrated white-noise bandwidth"
        return NoiseBandwidth(math.inf, math.inf, h_max, 0.0, math.inf, reason, provenance=_provenance())
    q, K = filt.prototype_poles, filt.prototype_gain
    tot = 0j
    for k, pk in enumerate(q):
        others = np.delete(q, k)
        tot += (K / np.prod(pk - others)) * (K / np.prod(-pk - q))
    integral_norm = 0.5 * float(tot.real)          # integral over f' >= 0 with w_c = 1 (f'_c = 1/(2 pi))
    integral_hz = 2.0 * math.pi * filt.fc_hz * integral_norm
    bn = integral_hz / h_max ** 2
    return NoiseBandwidth(bn, 2.0 * bn, h_max, abs(h0), integral_hz / h0 ** 2, None, provenance=_provenance())


# ----------------------------------------------------------------------------- step response (D6.1-8)
def _step_residues(filt):
    """Normalized time tau = w_c t: e(tau) = s - s(inf) = Re sum a_k exp(p_k tau); returns (a, p, s_inf)."""
    G, z, p = _normalized(filt)
    a = np.empty(p.size, complex)
    for k, pk in enumerate(p):
        den = np.prod(pk - np.delete(p, k))
        if filt.kind == "lowpass":
            a[k] = G / den / pk                    # r_k / p_k
        else:
            a[k] = G * pk ** (filt.order - 1) / den   # residue of H(s)/s, n zeros at 0
    s_inf = filt.h0_lowpass if filt.kind == "lowpass" else 0.0
    return a, p, s_inf


def step_response(filt, t_s) -> np.ndarray:
    """Unit-step response s(t) by the analytic residue sum (t in s; s(t) = 0 for t < 0). LP: s(0) = 0,
    s(inf) = H(0); HP: s(0+) = D, s(inf) = 0."""
    _check_filter(filt)
    t = _freq_array(t_s, "t_s")
    a, p, s_inf = _step_residues(filt)
    tau = (t * filt.wc_rad_s)[..., None]
    with np.errstate(over="ignore", invalid="ignore"):
        e = np.real(np.sum(a * np.exp(p * np.maximum(tau, 0.0)), axis=-1))
    return np.where(t >= 0.0, s_inf + e, 0.0)


def _extrema(a, p, T, ref):
    """Zeros of h = e' on (0, T] (normalized time): the interior extrema of e (D6.1-8 (b)).

    Certified march with Taylor tests of order M = n + 3 about the left end t0 of each interval [t0, t0 + w]:
    d_m = h^(m)(t0) = Re sum_k a_k p_k^(m+1) e^{p_k t0}, |h^(M)(t)| <= L_M(t0) = sum_k |a_k||p_k|^(M+1) e^{Re p_k t0}
    for t >= t0, and a roundoff allowance err_m = 4 n eps sum_k |a_k||p_k|^(m+1) e^{Re p_k t0} on every computed d_m.
      zero-free:  |d_0| - err_0 > sum_{1<=m<M} (|d_m| + err_m) w^m / m! + L_M w^M / M!
      monotone:   |d_1| - err_1 > sum_{2<=m<M} (|d_m| + err_m) w^(m-1) / (m-1)! + L_M w^(M-1) / (M-1)!
    A zero-free interval holds no extremum; a monotone interval holds one iff h changes sign (brentq refines it);
    otherwise w is halved. Flat start (low-pass of order n: h has a zero of order m0 = n - 1 at 0): the initial
    zone (0, u1), where the float h is not certifiable, is skipped after asserting (Taylor bound)
    |e(u1) - e(0)| <= ref / 2, so
    that |e| >= ref / 2 > 2 % ref throughout it: an extremum there can be neither the last violation nor an
    overshoot maximum (e < 0 there)."""
    n = p.size
    M = n + 3
    m_idx = np.arange(M + 1)
    P = p[None, :] ** (m_idx[:, None] + 1)                 # (M+1, n): p^(m+1), m = 0..M
    absP = np.abs(P)
    absa = np.abs(a)
    fact = np.array([math.factorial(m) for m in range(M + 1)], float)
    sig = p.real

    def derivs(t0):
        E = a * np.exp(p * t0)
        d = np.real(P[:M] @ E)
        mag = absP @ (absa * np.exp(sig * t0))
        return d, 4.0 * n * EPS * mag[:M], mag[M]

    def zero_free(d, err, LM, w):
        m = m_idx[1:M]
        return abs(d[0]) - err[0] > float(np.sum((np.abs(d[1:M]) + err[1:M]) * w ** m / fact[1:M])) + LM * w ** M / fact[M]

    def monotone(d, err, LM, w):
        m = m_idx[2:M]
        return abs(d[1]) - err[1] > float(np.sum((np.abs(d[2:M]) + err[2:M]) * w ** (m - 1) / fact[1:M - 1])) \
            + LM * w ** (M - 1) / fact[M - 1]

    h = lambda x: float(np.real(np.sum(a * p * np.exp(p * x))))
    # flat start
    d0, err0, LM0 = derivs(0.0)
    m0 = int(np.argmax(np.abs(d0) > 1e3 * EPS * (absP[:M] @ absa)))
    t = 0.0
    if m0 > 0:
        c = abs(d0[m0])

        def lower_ok(u):
            lo = c * u ** m0 / fact[m0]
            rest = float(sum((abs(d0[m]) + err0[m]) * u ** m / fact[m] for m in range(M) if m != m0))
            return lo - err0[m0] * u ** m0 / fact[m0] > rest + LM0 * u ** M / fact[M]
        u = 1e-6
        while not lower_ok(u):
            u *= 1.25
            if u > T:
                raise RuntimeError("settling: flat start of h could not be certified")
        drift = float(sum((abs(d0[m]) + err0[m]) * u ** (m + 1) / fact[m + 1] for m in range(M))) \
            + LM0 * u ** (M + 1) / math.factorial(M + 1)          # bound on |e(u) - e(0)| = |int_0^u h|
        if not drift <= 0.5 * ref:
            raise RuntimeError("settling: initial uncertified zone too long")
        t = u
    roots = []
    w = max(T * 1e-4, t)
    wmin = 1e-13 * T
    while t < T:
        w = min(w, T - t)
        d, err, LM = derivs(t)
        if zero_free(d, err, LM, w):
            t += w; w *= 1.5
            continue
        if monotone(d, err, LM, w):
            h0, h1 = h(t), h(t + w)
            if h0 == 0.0:
                roots.append(t)
            elif h0 * h1 < 0.0:
                roots.append(brentq(h, t, t + w, xtol=1e-14 * T, rtol=4.5 * EPS, maxiter=500))
            t += w; w *= 1.5
            continue
        w *= 0.5
        if w < wmin:                                   # tangential zero of h (double zero): keep as a candidate
            roots.append(t + 0.5 * wmin); t += wmin; w = 4 * wmin
    return np.array(sorted(set(r for r in roots if 0.0 < r < T)), float)


def _settle(a, p, ref, delta, cand, ecand, eta, efun):
    """Last violation of |e| > delta ref (D6.1-8 (c)); returns (t_s, grazing, roundoff_ambiguous)."""
    thr = delta * ref
    over = np.flatnonzero(np.abs(ecand) > thr + eta)
    m = int(over[-1])
    # flags only from the last violating extremum and the extrema after it (earlier lobes cannot change t_s;
    # review 6.1 finding 5); interior extrema only (not t = 0, not the horizon)
    inner = ecand[max(m, 1):-1]
    grazing = bool(np.any(np.abs(np.abs(inner) / thr - 1.0) <= GRAZE_REL))
    ramb = bool(np.any(np.abs(np.abs(inner) - thr) <= eta))
    s = math.copysign(1.0, ecand[m])
    k = m
    while k + 1 < cand.size and (ecand[k + 1] - s * thr) * s > 0.0:
        k += 1                                       # grazing lobe within eta: continue to the next interval
        s = math.copysign(1.0, ecand[k])
    if k + 1 >= cand.size:
        return float(cand[-1]), grazing, True
    g = lambda x: efun(x) - s * thr
    ts = brentq(g, float(cand[k]), float(cand[k + 1]), xtol=1e-14 * float(cand[-1]), rtol=4.5 * EPS, maxiter=500)
    return float(ts), grazing, ramb


def settling(filt) -> SettlingMetrics:
    """Descriptive step metrics (D6.1-8): LP overshoot and t_peak re H(0); HP undershoot re |D|; t_s at 2 % and 1 %
    as the LAST violation of the band, by extremum enumeration (certified Taylor march, record I-04), roundoff eta and the
    tail stopping rule. Flags (from the last violating extremum and later ones): grazing (within 1 % relative of the
    band) and roundoff_ambiguous (within
    eta). Not a mask duration."""
    _check_filter(filt)
    a, p, s_inf = _step_residues(filt)
    ref = abs(filt.h0_lowpass)                       # H(0) for LP, |D| = H_LP(0) for HP
    sabs = float(np.sum(np.abs(a)))
    smax = float(np.max(p.real))
    T = math.log(TAIL_REL * ref / sabs) / smax if sabs > TAIL_REL * ref else 1.0
    T = max(T, math.log(0.01 * ref / sabs) / smax if sabs > 0.01 * ref else 0.0, 1e-300)
    efun = lambda x: float(np.real(np.sum(a * np.exp(p * x))))
    ext = _extrema(a, p, T, ref)
    cand = np.concatenate([[0.0], ext, [T]])
    ecand = np.array([efun(x) for x in cand])
    if filt.kind == "lowpass":
        ecand[0] = -s_inf                            # s(0) = 0 exactly for a strictly proper low-pass
    eta = 8.0 * EPS * sabs
    wc = filt.wc_rad_s
    res = {}
    for d in (0.02, 0.01):
        # horizon: tail bound sum|a| e^{s_max T} < delta ref strictly beyond Td' = Td + 1e-6/|s_max|
        Td = math.log(d * ref / sabs) / smax + 1e-6 / abs(smax)
        inner = ext[ext < Td]
        c2 = np.concatenate([[0.0], inner, [Td]])
        e2 = np.array([efun(x) for x in c2])
        e2[0] = ecand[0]
        res[d] = _settle(a, p, ref, d, c2, e2, eta, efun)
    if filt.kind == "lowpass":
        pos = ecand[1:-1]
        if pos.size and float(np.max(pos)) > 0.0:
            i = int(np.argmax(pos))
            overshoot, tpk = float(pos[i]) / ref, float(ext[i]) / wc
        else:
            overshoot, tpk = 0.0, None
        under = None
    else:
        sv = ecand[1:-1]
        under = max(0.0, -float(np.min(sv))) / ref if sv.size else 0.0
        overshoot, tpk = None, None
    return SettlingMetrics(filt.kind, float(s_inf), float(filt.h0_lowpass), overshoot, tpk, under,
                           res[0.02][0] / wc, res[0.01][0] / wc, res[0.02][1], res[0.01][1], res[0.02][2],
                           res[0.01][2], provenance=_provenance())


# ----------------------------------------------------------------------------- state space (D6.1-10)
def state_space(filt) -> StateSpace:
    """The one real realization of D6.1-10 (frequency-scaled cascade of unity-normalized sections), with its
    measured fidelity phi_r. D = 0 (LP) or H_LP(0) (HP)."""
    _check_filter(filt)
    A, B, C, D, meta = _realize(filt)
    phi = _fidelity(A, B, C, D, filt.poles_rad_s, filt.gain, filt.kind, filt.fc_hz)
    return StateSpace(A, B, C, D, meta, CONVENTIONS["section_order"], phi)
