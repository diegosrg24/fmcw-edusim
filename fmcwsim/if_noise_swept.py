"""Stage 6, optional increment 6.4c (decision D-2, open question OQ-5.5-1): time-averaged converted RF noise of a
SWEPT (linear-FM) LO at the mixer IF port, and its time-averaged variance through an IFChain. SYNTHETIC.

Record: build_stage6/6.4c/IMPLEMENTATION_NOTES.md (derivation, conventions, status of every statement, tests).
Conventions are those of fmcwsim/mixer_noise.py (increment 5.5): real mixer v_IF = k_m n(t) v_LO(t), voltage
conversion g (5.1: g = k_m A_LO / 2 or sqrt(G_c R_IF / R_RF)), rectangular-white RF noise of one-sided voltage density
s0 = N0 R_RF on [f_a, f_b], one-sided IF PSDs over f >= 0, rho^2 weighting the SUM contributions, every statistic a
TIME AVERAGE of a cyclostationary output. Only the REAL channel; I/Q is not part of 6.4c.

DERIVATION (PROVEN; notes section 2).
(1) LO line spectrum. A continuous-phase ('vco', Stage 1) sawtooth or triangle LO has a T-periodic frequency law
    (T = T_rep). With F = cycles per period (waveform.phase_per_repetition / 2 pi) and fbar = F / T,
        exp(j psi(t)) = sum_k c_k exp(j 2 pi nu_k t),  nu_k = fbar + k / T,
        c_k = (1/T) int_0^T exp(j [psi(t) - 2 pi nu_k t]) dt,  sum_k |c_k|^2 = 1 (Parseval), sum_k |c_k| < inf,
    each segment integral in closed form (Fresnel integrals for a ramp, a sinc for an idle segment).
(2) Time-averaged autocorrelation. Mean value over t of E[v_IF(t+tau) v_IF(t)] = 4 g^2 R_n(tau) M_t{cos psi(t+tau)
    cos psi(t)}. The almost-periodic mean keeps |c_k|^2 terms (INCOHERENT part) and, only when 2F is an integer
    (commensurate LO), the pair terms c_k c_l with nu_k + nu_l = 0 (COHERENT part, l = -m - k, m = 2F).
(3) Incoherent PSD (central value reported here): the CW formula (5.5 record (3.5)/(3.6)) averaged over the LO lines,
        S+(f) = g^2 sum_k |c_k|^2 [ s(lambda_k + f) + s(lambda_k - f) 1{f < lambda_k} + rho^2 s(f - lambda_k) 1{f > lambda_k} ],
    lambda_k = |nu_k|; the first two terms are the DIFFERENCE region (upper and lower RF sidebands), the third the SUM
    region. For a rectangular band: D(f) = g^2 s0 [W(f_a - f, f_b - f) + W(f + f_a, f + f_b)],
    Sigma(f) = rho^2 g^2 s0 W(f - f_b, f - f_a), W(a, b) = sum of |c_k|^2 with lambda_k in [a, b].
    The coherent part adds per pair p a line weight delta_p = 2 Re(c_k c_l e^{2j theta}) at lambda_p (it depends on the
    LO phase theta, unlike CW); |delta_p| <= 2 |c_k| |c_l| is carried as a BOUND, never as the central value.
(4) CW equivalence (the condition C3). If the RF band contains the instantaneous LO band widened by the IF band of
    interest [0, f_2] (f_a < f_min - f_2 and f_b > f_max + f_2), every LO line with nu in [f_a + f, f_b - f] contributes
    both sidebands at s0, hence for 0 <= f <= f_2
        2 g^2 s0 (1 - W_out(f)) <= D_inc(f) <= 2 g^2 s0,   0 <= Sigma_inc(f) <= rho^2 g^2 s0 W_out(f),
    W_out(f) <= W_tail(f_min - f_a - f) + W_tail(f_b - f_max - f) (lemma 5). 2 g^2 s0 is the CW expression with the RF
    PSD at the instantaneous LO frequency: for a flat RF PSD the level does not depend on time. The exact time average
    differs from it only by the LO line leakage outside the instantaneous band (Fresnel edges, reset tails) and, for a
    commensurate LO, by the coherent pair term.
(5) Tail lemma. For nu outside [f_min, f_max], integrating by parts over one period (continuous phase, so the junction
    terms combine): |c_k| <= (1/(2 pi T)) [sum_jumps J / (|f^- - nu| |f^+ - nu|) + sum_ramps B_s / (|f_a,s - nu| |f_b,s - nu|)]
    <= (1/(2 pi T)) sum_i X_i / (d (d + X_i)), d = distance of nu to [f_min, f_max], X_i the jump and sweep spans.
    Lines are spaced 1/T, so the weight of the lines at distance >= d0 on ONE side is at most
        W_tail(d0) = (n_X / (4 pi^2 T^2)) sum_i [ X_i^2 / (d0^2 (d0 + X_i)^2) + T min(1/d0, X_i^2 / (3 d0^3)) ].
(6) Variance through an IFChain (plane 'mixer'): sigma^2 = int_0^inf |H|^2 S+ df = sum_k |c_k|^2 V_CW(lambda_k), the
    CW-LO variance at f0 = lambda_k averaged over the lines; band integrals of |H|^2 by composite Gauss-Legendre on the
    6.1 log-domain magnitude (ESTIMATED error, GL16 vs GL8), int_0^inf |H|^2 by the Lyapunov Gramian of the
    if_cascade realization.

STATUS. Formulas (1)-(6): PROVEN (notes section 2). Truncation and coherence bounds: CERTIFIED for the stated model given
the line coefficients; the coefficients use scipy.special.fresnel (special-function rounding not certified; a
Parseval self-check runs on every call). Band integrals of |H|^2: ESTIMATED error, reported and added to the brackets.
Every number is SYNTHETIC; nothing here is a measurement or a hardware statement.

REFUSED (ValueError, with the reason; never extrapolated): condition C3 violated for the declared if_band_hz; SFCW LOs
(not in 6.4c); rho != 1 when the sum and difference images of the lowest instantaneous LO frequency overlap
(f_b - f_a >= 2 f_min, generalizing 5.5 record 3.5); a chain without a low-pass section (int |H|^2 infinite). For
rho != 1 the per-line rho split is still undefined for the LEAKAGE lines whose own images overlap (2 lambda <=
f_b - f_a, all of them below f_min); their weight is CERTIFIED (W_tail(f_min - (f_b - f_a)/2), tightened by the
computed in-window weight) and the resulting ambiguity 2 |1 - rho^2| g^2 s0 W_ov is ADDED to the PSD error bound, the
CW bracket, the variance error bound (x int |H|^2) and the variance bracket (R6.4c-03). The
continuous-phase ('vco') LO model is ASSUMED (the 'reset' phase model is not represented by a Waveform object; the
caller must not pass a reset-phase scene). NOT INCLUDED: additive mixer noise (waveform independent: use
mixer_noise), amplifier noise e_n (6.4a), LO phase noise, flicker, harmonic folding, non-WSS RF noise.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np
import scipy.linalg as _sl
import scipy.special as _sp

from . import if_cascade as _ic
from . import if_filter as _f
from . import mixer_noise as _mn
from . import provenance as pv
from . import waveform as wf

LABEL = "SYNTHETIC"
TWO_PI = 2.0 * math.pi
U = 2.0 ** -53
COMMENSURATE_TOL_CYCLES = 1.0e-6     # |2F - m| below this: coherent pair terms possible (beat period >= 1e6 T)
TRUNCATION_TOL = 1.0e-6              # default certified line weight left outside the computation window
MAX_LINES = 20000                    # default cap of the line computation (else: bracket only)
PARSEVAL_TOL = 1.0e-9                # self-check tolerance on sum |c_k|^2 (special-function rounding allowance)
GL_FINE, GL_COARSE = 16, 8           # Gauss-Legendre orders (value, error estimate)
GEOM_RATIO = 1.02                    # geometric breakpoint grid of the |H|^2 quadrature
GL_CHUNK = 100000                    # chain_response evaluations per call

SCOPE = ("time-averaged second-order statistics of the CONVERTED RF noise of a swept (sawtooth / triangle, continuous "
         "phase) LO at the real mixer IF port, under the stated condition C3, and its time-averaged variance through an "
         "IFChain; real channel only; no sample path, no SNR, no additive or amplifier noise; NOT detection performance")
VALIDITY_NOTE = ("PROVEN formulas, CERTIFIED truncation/coherence bounds (given the Fresnel line coefficients, Parseval "
                 "self-checked), ESTIMATED |H|^2 quadrature error; RF noise WSS rectangular-white (ASSUMED shape); "
                 "continuous-phase LO; rho split per LO line (PROJECT ASSUMPTION for rho != 1; the ambiguity of the "
                 "lines whose images overlap is bounded and included in every error bound and bracket); "
                 "central values are infinite-time means of the incoherent part (see conventions['time_average']); "
                 "SYNTHETIC")
CONVENTIONS = MappingProxyType({
    "time_average": "the reported central values (psd_*, variance_*) are the INFINITE-TIME (almost-periodic) mean "
                    "over t of the INCOHERENT part of the output statistics. For a commensurate LO (2F integer m) the "
                    "output is T-cyclostationary and an average over whole LO periods equals that mean PLUS the "
                    "coherent pair term (LO-phase dependent), which is enclosed by the error bounds and brackets "
                    "(coherence_pair_sum, coherence_bound_rel). For a non-commensurate LO the output is periodically "
                    "correlated with period nT only when 2nF is an integer, otherwise only almost-periodically; an "
                    "average over one or a few LO periods, or over any finite record, also contains a coherent pair "
                    "term that NO reported quantity bounds (coherence_bound_rel is 0 there); the infinite-time mean is "
                    "approached only over records much longer than the pair beat period pair_beat_period_s = "
                    "T / |2F - m| (R6.4c-04)",
    "real_psd": "one-sided V^2/Hz across R_IF, f >= 0 (5.5 convention; D-6)",
    "sides": "real one-sided density integrated over [0, inf); s0 = one-sided RF voltage density; the difference region "
             "collects BOTH RF sidebands of every LO line (2 g^2 s0 for a flat band, as 5.5 record 3.4)",
    "regions": "difference: s(lambda + f) and s(lambda - f) 1{f < lambda} per LO line lambda; sum: s(f - lambda) "
               "1{f > lambda} (rho^2 weighted); lambda = |nu_k| (5.5 rule applied per line)",
    "lines": "nu_k = fbar + k/T, weights |c_k|^2 (sum 1); incoherent part reported, coherent pair part bounded",
    "cw_equivalent": "2 g^2 s0: CW-LO difference-region level with the RF PSD at the instantaneous LO frequency, "
                     "time-invariant for a flat RF PSD under condition C3",
    "condition_C3": "f_a < f_min - f_2 and f_b > f_max + f_2: the RF band contains the instantaneous LO band widened by "
                    "the IF band of interest [0, f_2] on both sides",
    "chain_plane": "converted noise enters at the mixer IF port: chain_response(chain, f, plane='mixer')",
    "conversion": "g, G_c, rho, R_RF, R_IF exactly as mixer_noise (5.1 / 5.5), validated by mixer_noise's context",
    "excluded": "additive mixer noise (mixer_noise, waveform independent; a declared density is echoed in "
                "excluded_additive_density_v2_hz and must be added separately), amplifier noise e_n (6.4a), LO phase noise, "
                "flicker (D-4), harmonic folding, RF feedthrough content, non-WSS RF noise, I/Q",
})
LINE_UNITS = MappingProxyType({
    "frequencies_hz": "Hz", "weights": "1 (|c_k|^2)", "magnitudes": "1 (|c_k|)", "k_index": "1", "period_s": "s",
    "cycles_per_period": "cycles", "mean_frequency_hz": "Hz", "f_min_hz": "Hz", "f_max_hz": "Hz", "window_hz": "Hz",
    "tail_weight_bound": "1", "parseval_sum": "1", "coherence_pair_sum": "1", "commensurability_distance": "cycles",
    "spans_hz": "Hz",
})
LINE_KINDS = MappingProxyType({
    "frequencies_hz": "coordinate", "weights": "deterministic_value", "magnitudes": "deterministic_value",
    "k_index": "coordinate", "period_s": "parameter", "cycles_per_period": "parameter",
    "mean_frequency_hz": "parameter", "f_min_hz": "parameter", "f_max_hz": "parameter", "window_hz": "parameter",
    "tail_weight_bound": "bound", "parseval_sum": "deterministic_value", "coherence_pair_sum": "bound",
    "commensurate": "indicator", "commensurability_distance": "parameter", "evaluated": "indicator",
    "spans_hz": "parameter",
})
RESULT_UNITS = MappingProxyType({
    "frequencies_hz": "Hz", "psd_v2_hz": "V^2/Hz (one-sided, time-averaged, across R_IF)",
    "difference_psd_v2_hz": "V^2/Hz (one-sided)", "sum_psd_v2_hz": "V^2/Hz (one-sided)",
    "psd_error_bound_v2_hz": "V^2/Hz (absolute)", "psd_defined": "1 (indicator)",
    "cw_equivalent_level_v2_hz": "V^2/Hz (one-sided)",
    "cw_bracket_low_v2_hz": "V^2/Hz", "cw_bracket_high_v2_hz": "V^2/Hz", "tail_bound_rel": "1",
    "variance_v2": "V^2 (chain output)", "variance_difference_v2": "V^2", "variance_sum_v2": "V^2",
    "variance_error_bound_v2": "V^2 (absolute; excludes the |H|^2 quadrature error, reported separately)",
    "variance_quadrature_error_estimate_v2": "V^2",
    "cw_equivalent_variance_v2": "V^2: 2 g^2 s0 x int_0^f2 |H|^2 = cw_equivalent_level_v2_hz x h2_band_integral_hz: "
                                 "in-band [0, f_2] contribution at the CW-equivalent level ONLY; NOT the output variance "
                                 "unless the chain's |H|^2 mass above f_2 is negligible (compare h2_band_integral_hz / "
                                 "h2_total_integral_hz); the output variance is enclosed by variance_bracket_*",
    "variance_bracket_low_v2": "V^2 (bound; analytic leakage terms CERTIFIED, |H|^2 quadrature error ESTIMATED)",
    "variance_bracket_high_v2": "V^2 (bound; analytic leakage terms CERTIFIED, |H|^2 quadrature error ESTIMATED)",
    "rho_overlap_weight_bound": "1 (certified LO-line weight with 2 lambda <= f_b - f_a; 0 when rho = 1)",
    "commensurability_distance_cycles": "cycles (|2F - m|, m = round(2F); NaN for CW)",
    "pair_beat_period_s": "s (T / |2F - m|; inf when 2F is exactly an integer; NaN for CW)",
    "excluded_additive_density_v2_hz": "V^2/Hz (one-sided; declared additive mixer density NOT included here)",
    "h2_band_integral_hz": "Hz (int_0^f2 |H|^2 df, voltage ratio squared x Hz)",
    "h2_total_integral_hz": "Hz (int_0^inf |H|^2 df)", "variance_power_w": "W (variance / R_IF)",
    "if_band_hz": "Hz", "lo_band_hz": "Hz", "rf_band_hz": "Hz", "margin_low_hz": "Hz", "margin_high_hz": "Hz",
    "coherence_bound_rel": "1", "cw_relative_deviation_bound": "1", "voltage_conversion": "1 (g)",
    "conversion_gain": "1 (G_c)", "sum_to_difference_ratio": "1 (rho)", "rf_impedance_ohm": "ohm",
    "if_impedance_ohm": "ohm", "rf_voltage_density_v2_hz": "V^2/Hz (one-sided, s0)",
})
RESULT_KINDS = MappingProxyType({
    "frequencies_hz": "coordinate", "psd_v2_hz": "time_averaged", "difference_psd_v2_hz": "time_averaged",
    "sum_psd_v2_hz": "time_averaged", "psd_error_bound_v2_hz": "bound", "cw_equivalent_level_v2_hz": "time_averaged",
    "cw_bracket_low_v2_hz": "bound", "cw_bracket_high_v2_hz": "bound", "tail_bound_rel": "bound",
    "variance_v2": "time_averaged", "variance_difference_v2": "time_averaged", "variance_sum_v2": "time_averaged",
    "variance_error_bound_v2": "bound", "variance_quadrature_error_estimate_v2": "estimate",
    "cw_equivalent_variance_v2": "estimate", "variance_bracket_low_v2": "bound",
    "variance_bracket_high_v2": "bound", "h2_band_integral_hz": "deterministic_value",
    "h2_total_integral_hz": "deterministic_value", "variance_power_w": "time_averaged", "variance_defined": "indicator",
    "lines_evaluated": "indicator", "commensurate": "indicator", "condition_satisfied": "indicator",
    "if_band_hz": "parameter", "lo_band_hz": "parameter", "rf_band_hz": "parameter", "margin_low_hz": "parameter",
    "margin_high_hz": "parameter", "coherence_bound_rel": "bound", "cw_relative_deviation_bound": "bound",
    "voltage_conversion": "parameter", "conversion_gain": "parameter", "sum_to_difference_ratio": "parameter",
    "rf_impedance_ohm": "parameter", "if_impedance_ohm": "parameter", "rf_voltage_density_v2_hz": "parameter",
    "psd_defined": "indicator", "variance_bracket_defined": "indicator", "rho_overlap_weight_bound": "bound",
    "commensurability_distance_cycles": "parameter", "pair_beat_period_s": "parameter",
    "excluded_additive_density_v2_hz": "parameter",
})

_PROV = None


def _provenance():
    global _PROV
    if _PROV is None:
        _PROV = MappingProxyType(dict(pv.describe()))
    return _PROV


def _ro(a):
    a = np.array(a, copy=True)
    a.setflags(write=False)
    return a


def _pos(x, name, hi=1.0e12):
    if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise TypeError(f"{name} must be a real number (got {type(x).__name__})")
    v = float(x)
    if not (math.isfinite(v) and v > 0.0 and v <= hi):
        raise ValueError(f"{name} must be finite, > 0 and <= {hi:g} (got {v})")
    return v


# ----------------------------------------------------------------------------- LO description
class _LO:
    """Piecewise-linear frequency law of one period of a continuous-phase LO (or one CW line)."""

    def __init__(self, waveform):
        if isinstance(waveform, wf.SteppedFrequencyWaveform):
            raise ValueError("SFCW LO: swept-LO converted noise is NOT EVALUATED for SFCW in 6.4c (piecewise-CW steps "
                             "and their phase conventions are outside this increment); this is not zero")
        if isinstance(waveform, wf.CWWaveform):
            self.kind, self.cw = "CWWaveform", True
            f0 = float(waveform.f0)
            self.T, self.F, self.fbar, self.f_min, self.f_max = math.inf, math.nan, f0, f0, f0
            self.segments, self.spans = (), ()
            return
        if not isinstance(waveform, wf.LinearFMWaveform):
            raise TypeError("waveform must be a waveform.LinearFMWaveform (sawtooth / triangle) or a CWWaveform")
        cfg = waveform.cfg
        f0, B, Tc, Ti = float(cfg.f0), float(cfg.B), float(cfg.Tc), float(cfg.T_idle)
        S = B / Tc
        self.kind, self.cw = type(waveform).__name__ + ":" + cfg.waveform, False
        if cfg.waveform == "sawtooth":
            seg = [(0.0, Tc, f0, S, 0.0)]
            if Ti > 0.0:
                seg.append((Tc, Ti, f0, 0.0, f0 * Tc + 0.5 * B * Tc))
            self.F = f0 * Tc + 0.5 * B * Tc + f0 * Ti
            self.spans = (B, B)                    # ramp sweep B; reset jump B (idle -> ramp is continuous)
        else:
            seg = [(0.0, Tc, f0, S, 0.0), (Tc, Tc, f0 + B, -S, f0 * Tc + 0.5 * B * Tc)]
            self.F = 2.0 * f0 * Tc + B * Tc
            self.spans = (B, B)                    # two ramps of B; f continuous (no jump)
        self.segments = tuple(seg)
        self.T = float(cfg.T_rep)
        self.fbar = self.F / self.T
        self.f_min, self.f_max = f0, f0 + B
        if not (math.isfinite(self.F) and self.F > 0.0):
            raise ValueError("cycles per period not finite")

    def w_tail(self, d0):
        """Certified one-sided bound (lemma 5) on the line weight at distance >= d0 > 0 from [f_min, f_max]."""
        d0 = np.asarray(d0, dtype=float)
        if self.cw:
            return np.zeros(d0.shape)
        nx = len(self.spans)
        out = np.zeros(d0.shape)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            for X in self.spans:
                first = (X / (d0 * (d0 + X))) ** 2
                integ = np.minimum(1.0 / d0, X * X / (3.0 * d0 ** 3))
                out = out + first + self.T * integ
            out = out * (nx / (4.0 * math.pi ** 2 * self.T ** 2))
        out = np.where(d0 > 0.0, out, np.inf)
        return out * (1.0 + 64.0 * U)              # rounding allowance of the bound evaluation itself

    def coefficients(self, k):
        """c_k (complex) for integer array k, closed form per segment (notes 2.1)."""
        k = np.asarray(k, dtype=np.int64)
        kf = k.astype(float)
        nu = self.fbar + kf / self.T
        c = np.zeros(k.shape, complex)
        for (ts, L, fs, S, Phi) in self.segments:
            beta = fs - nu
            if ts == 0.0:
                ph = np.zeros(k.shape)
            else:
                ph = np.mod(Phi - self.fbar * ts, 1.0) - np.mod(kf * (ts / self.T), 1.0)
            c = c + np.exp(2j * math.pi * ph) * _segment_integral(beta, S, L)
        return c / self.T


def _segment_integral(beta, S, L):
    """int_0^L exp(j (2 pi beta u + pi S u^2)) du [s], beta [Hz] array, S [Hz/s] scalar, L [s]."""
    beta = np.asarray(beta, dtype=float)
    if S == 0.0:
        return L * np.exp(1j * math.pi * np.mod(beta * L, 2.0)) * np.sinc(beta * L)
    if S < 0.0:
        return np.conj(_segment_integral(-beta, -S, L))
    r = math.sqrt(2.0 / S)
    s1, c1 = _sp.fresnel(beta * r)                 # scipy returns (S(x), C(x))
    s2, c2 = _sp.fresnel((beta + S * L) * r)
    dE = (c2 - c1) + 1j * (s2 - s1)
    ph = np.exp(-2j * math.pi * np.mod(beta * beta / (2.0 * S), 1.0))
    return ph * dE / math.sqrt(2.0 * S)


# ----------------------------------------------------------------------------- line spectrum
@dataclass(frozen=True)
class LOLineSpectrum:
    """LO line spectrum of a continuous-phase swept LO (deterministic; notes 2.1). frequencies_hz nu_k inside the
    computation window, weights |c_k|^2, magnitudes |c_k|; tail_weight_bound: CERTIFIED bound on the total weight of
    the lines outside the window (lemma 5, both sides); coherence_pair_sum: sum over in-window pairs (nu_k + nu_l = 0)
    of 2 |c_k| |c_l| when commensurate (else 0). evaluated False (with reason) when the window holds more than
    max_lines lines. SYNTHETIC."""
    frequencies_hz: np.ndarray
    weights: np.ndarray
    magnitudes: np.ndarray
    k_index: np.ndarray
    period_s: float
    cycles_per_period: float
    mean_frequency_hz: float
    f_min_hz: float
    f_max_hz: float
    window_hz: tuple
    tail_weight_bound: float
    parseval_sum: float
    commensurate: bool
    commensurability_distance: float
    coherence_pair_sum: float
    pair_partner: np.ndarray            # index (into the arrays) of the partner line, -1 if none
    spans_hz: tuple
    waveform_kind: str
    evaluated: bool
    reason: str
    units: MappingProxyType = LINE_UNITS
    kinds: MappingProxyType = LINE_KINDS
    conventions: MappingProxyType = CONVENTIONS
    label: str = LABEL
    scope: str = SCOPE
    validity_note: str = VALIDITY_NOTE


def _commensurate(lo):
    """(commensurate, m, |2F - m|): pair terms nu_k + nu_l = 0 exist iff 2F is an integer m; float parameters are
    treated as commensurate within COMMENSURATE_TOL_CYCLES (the pair beat period then exceeds 1e6 LO periods)."""
    if lo.cw:
        return False, 0, math.nan
    m2 = 2.0 * lo.F
    m = int(round(m2))
    dist = abs(m2 - m)
    return dist <= COMMENSURATE_TOL_CYCLES, m, dist


def _window_distance(lo, tol):
    """Smallest (doubling then bisection) distance d with 2 W_tail(d) <= tol."""
    d = max(1.0 / lo.T, 1e-3 * (lo.f_max - lo.f_min), 1e-9)
    while 2.0 * float(lo.w_tail(d)) > tol:
        d *= 2.0
        if d > 1e15:
            raise ValueError("truncation tolerance unreachable")
    lo_d, hi_d = d / 2.0, d
    for _ in range(60):
        mid = 0.5 * (lo_d + hi_d)
        if 2.0 * float(lo.w_tail(mid)) > tol:
            lo_d = mid
        else:
            hi_d = mid
    return hi_d


def lo_line_spectrum(waveform, truncation_tol=TRUNCATION_TOL, max_lines=MAX_LINES) -> LOLineSpectrum:
    """Line spectrum of exp(j psi) for a continuous-phase sawtooth / triangle LO (or the single line of a CW LO).
    The window is [f_min - d_W, f_max + d_W] (symmetric [-(f_max + d_W), f_max + d_W] when commensurate, so that
    every pair partner is inside), d_W the smallest distance with certified outside weight <= truncation_tol."""
    lo = _LO(waveform)
    tol = _pos(truncation_tol, "truncation_tol", 0.5)
    if isinstance(max_lines, bool) or int(max_lines) != max_lines or int(max_lines) < 1:
        raise ValueError("max_lines must be an integer >= 1")
    max_lines = int(max_lines)
    if lo.cw:
        one = np.ones(1)
        return LOLineSpectrum(_ro([lo.fbar]), _ro(one), _ro(one), _ro(np.zeros(1, np.int64)), math.inf, math.nan,
                              lo.fbar, lo.f_min, lo.f_max, (lo.fbar, lo.fbar), 0.0, 1.0, False, math.nan, 0.0,
                              _ro(np.full(1, -1)), (), lo.kind, True, "")
    comm, m, dist = _commensurate(lo)
    dW = _window_distance(lo, tol)
    hi = lo.f_max + dW
    lo_edge = -hi if comm else lo.f_min - dW
    k_lo = int(math.ceil((lo_edge - lo.fbar) * lo.T))
    k_hi = int(math.floor((hi - lo.fbar) * lo.T))
    n = k_hi - k_lo + 1
    tail = float(lo.w_tail(hi - lo.f_max) + lo.w_tail(lo.f_min - lo_edge))
    common = dict(period_s=lo.T, cycles_per_period=lo.F, mean_frequency_hz=lo.fbar, f_min_hz=lo.f_min,
                  f_max_hz=lo.f_max, window_hz=(lo_edge, hi), commensurate=comm, commensurability_distance=dist,
                  spans_hz=lo.spans, waveform_kind=lo.kind)
    if n > max_lines:
        e = np.zeros(0)
        return LOLineSpectrum(_ro(e), _ro(e), _ro(e), _ro(np.zeros(0, np.int64)), tail_weight_bound=tail,
                              parseval_sum=math.nan, coherence_pair_sum=math.nan, pair_partner=_ro(np.zeros(0, int)),
                              evaluated=False, reason=f"{n} lines in the window exceed max_lines = {max_lines}: "
                              "line spectrum not computed (use the certified CW bracket)", **common)
    k = np.arange(k_lo, k_hi + 1, dtype=np.int64)
    c = lo.coefficients(k)
    mag = np.abs(c)
    w = mag * mag
    nu = lo.fbar + k.astype(float) / lo.T
    psum = float(np.sum(w))
    if not (psum <= 1.0 + PARSEVAL_TOL and psum >= 1.0 - tail - PARSEVAL_TOL):
        raise RuntimeError(f"Parseval self-check failed: sum |c_k|^2 = {psum!r} in the window, certified outside "
                           f"weight <= {tail!r} (special-function evaluation defect)")
    partner = np.full(n, -1, dtype=np.int64)
    pair_sum = 0.0
    if comm:
        l = -m - k
        inside = (l >= k_lo) & (l <= k_hi)
        partner[inside] = l[inside] - k_lo
        sel = inside & (nu <= 0.0)                 # each pair once, by its non-positive member (self-pair included)
        pair_sum = float(np.sum(2.0 * mag[sel] * mag[partner[sel]]))
        pair_sum *= 1.0 + 4.0 * n * U
    return LOLineSpectrum(_ro(nu), _ro(w), _ro(mag), _ro(k), tail_weight_bound=tail, parseval_sum=psum,
                          coherence_pair_sum=pair_sum, pair_partner=_ro(partner), evaluated=True, reason="", **common)


# ----------------------------------------------------------------------------- chain quadrature
def _as_chain(chain):
    if isinstance(chain, _ic.IFChain):
        return chain
    if isinstance(chain, _f.AnalogFilter):
        return _ic.IFChain(lpf=chain) if chain.kind == "lowpass" else _ic.IFChain(hpf=chain)
    raise TypeError("chain must be an if_cascade.IFChain (or a 6.1 AnalogFilter, wrapped)")


def _h2(chain, f):
    out = np.empty(f.size)
    for i in range(0, f.size, GL_CHUNK):
        r = _ic.chain_response(chain, f[i:i + GL_CHUNK], plane="mixer")
        out[i:i + GL_CHUNK] = 10.0 ** (np.asarray(r.mag_db, float) / 10.0)
    return out


def _total_h2(chain):
    """int_0^inf |H|^2 df = C P C^T / 2 (controllability Gramian of the if_cascade realization); requires D = 0."""
    ss = _ic.combined_state_space(chain, plane="mixer")
    if ss.D != 0.0:
        raise ValueError("the chain is not strictly proper (no low-pass section): int_0^inf |H|^2 df is infinite and "
                         "the swept-LO variance bounds are not defined; add an lpf or a post low-pass section")
    A = np.asarray(ss.A, float)
    B = np.asarray(ss.B, float).reshape(-1, 1)
    C = np.asarray(ss.C, float).reshape(1, -1)
    P = _sl.solve_continuous_lyapunov(A, -B @ B.T)
    v = 0.5 * float((C @ P @ C.T)[0, 0])
    if not (math.isfinite(v) and v > 0.0):
        raise ValueError(f"Lyapunov integral of |H|^2 not finite / positive ({v!r})")
    return v


def _breakpoints(chain, pts):
    """Sorted unique quadrature breakpoints: requested points, 0, a geometric grid and pole neighbourhoods."""
    poles = np.concatenate([np.asarray(fl.poles_rad_s, complex) for _n, fl in _ic.sections(chain, "mixer")])
    re = np.abs(poles.real) / TWO_PI
    im = np.abs(poles.imag) / TWO_PI
    top = float(np.max(pts)) if pts.size else 0.0
    extra = []
    s_min = float(np.min(re))
    if top > 0.0:
        lo_g = min(s_min / 100.0, top)
        ng = int(math.ceil(math.log(top / lo_g) / math.log(GEOM_RATIO))) + 1
        extra.append(lo_g * GEOM_RATIO ** np.arange(ng))
        for kk in range(-4, 5):
            extra.append(im + kk * re)
    allp = np.concatenate([np.zeros(1), pts] + extra)
    allp = allp[(allp >= 0.0) & (allp <= top)]
    return np.unique(allp)


def _cumulative_h2(chain, pts):
    """G(x) = int_0^x |H|^2 df at the sorted unique breakpoints pts (pts[0] = 0) by composite Gauss-Legendre;
    returns (G, err) with err the cumulative |GL16 - GL8| (ESTIMATED error of GL16, conservative)."""
    a, b = pts[:-1], pts[1:]
    if a.size == 0:
        return np.zeros(pts.size), np.zeros(pts.size)
    vals = {}
    for n in (GL_FINE, GL_COARSE):
        x, wq = np.polynomial.legendre.leggauss(n)
        mid, half = 0.5 * (a + b), 0.5 * (b - a)
        f = (mid[:, None] + half[:, None] * x[None, :]).reshape(-1)
        h2 = _h2(chain, f).reshape(a.size, n)
        vals[n] = half * (h2 @ wq)
    I = vals[GL_FINE]
    G = np.concatenate([np.zeros(1), np.cumsum(I)])
    E = np.concatenate([np.zeros(1), np.cumsum(np.abs(I - vals[GL_COARSE]) + 8.0 * U * np.abs(I))])
    return G, E


# ----------------------------------------------------------------------------- result
@dataclass(frozen=True)
class SweptNoiseResult:
    """Time-averaged converted RF noise of a swept LO at the real mixer IF port (notes 2), and its time-averaged
    variance through an IFChain. psd_* from the LO line spectrum (incoherent central value; NaN when the line
    spectrum is not evaluated); cw_* the CW-equivalent level 2 g^2 s0 with its CERTIFIED bracket on [0, f_2] (NaN
    beyond f_2). SYNTHETIC."""
    frequencies_hz: np.ndarray
    psd_v2_hz: np.ndarray
    difference_psd_v2_hz: np.ndarray
    sum_psd_v2_hz: np.ndarray
    psd_error_bound_v2_hz: np.ndarray
    psd_defined: np.ndarray
    cw_equivalent_level_v2_hz: float
    cw_bracket_low_v2_hz: np.ndarray
    cw_bracket_high_v2_hz: np.ndarray
    tail_bound_rel: np.ndarray
    cw_relative_deviation_bound: float
    variance_v2: float
    variance_difference_v2: float
    variance_sum_v2: float
    variance_error_bound_v2: float
    variance_quadrature_error_estimate_v2: float
    cw_equivalent_variance_v2: float
    variance_bracket_low_v2: float
    variance_bracket_high_v2: float
    variance_power_w: float
    h2_band_integral_hz: float
    h2_total_integral_hz: float
    variance_defined: bool
    variance_reason: str
    variance_bracket_defined: bool
    lines_evaluated: bool
    lines_reason: str
    line_spectrum: object
    condition_satisfied: bool
    if_band_hz: float
    lo_band_hz: tuple
    rf_band_hz: tuple
    margin_low_hz: float
    margin_high_hz: float
    commensurate: bool
    coherence_bound_rel: float
    commensurability_distance_cycles: float
    pair_beat_period_s: float
    rho_overlap_weight_bound: float
    excluded_additive_density_v2_hz: float
    voltage_conversion: float
    conversion_gain: float
    sum_to_difference_ratio: float
    rf_impedance_ohm: float
    if_impedance_ohm: float
    rf_voltage_density_v2_hz: float
    waveform_kind: str
    rf_noise_source: str
    units: MappingProxyType = RESULT_UNITS
    kinds: MappingProxyType = RESULT_KINDS
    conventions: MappingProxyType = CONVENTIONS
    provenance: MappingProxyType = field(default_factory=dict)
    label: str = LABEL
    scope: str = SCOPE
    validity_note: str = VALIDITY_NOTE


def _cumw(lam_sorted, w_sorted):
    cw = np.concatenate([np.zeros(1), np.cumsum(w_sorted)])

    def W(a, b):
        a, b = np.asarray(a, float), np.asarray(b, float)
        i1 = np.searchsorted(lam_sorted, b, side="right")
        i0 = np.searchsorted(lam_sorted, a, side="left")
        return np.where(b >= a, cw[i1] - cw[i0], 0.0)
    return W


def swept_noise_real(mixer, waveform, rf_impedance_ohm, noise, if_band_hz, frequencies_hz=(), chain=None, *,
                     lines="auto", truncation_tol=TRUNCATION_TOL, max_lines=MAX_LINES) -> SweptNoiseResult:
    """Time-averaged converted RF noise of a swept (or CW) LO at the real mixer IF port (one-sided PSD at
    frequencies_hz >= 0) and, when `chain` is given, its time-averaged variance at the chain output (plane 'mixer').
    mixer, rf_impedance_ohm, noise: as mixer_noise.mixer_noise_real (MixerNoiseConfig; only rf_noise is used here).
    if_band_hz f_2: upper edge of the IF band of interest [0, f_2]; condition C3 is checked for it and the call is
    REFUSED (ValueError with the reason) when it fails. lines: 'auto' (line spectrum when it fits max_lines),
    True (required), False (CW bracket only)."""
    c = _mn._Ctx(mixer, waveform, rf_impedance_ohm, noise)
    lo = _LO(waveform)
    f2 = _pos(if_band_hz, "if_band_hz")
    f = _mn._freqs(frequencies_hz, True)
    if lines not in ("auto", True, False):
        raise ValueError("lines must be 'auto', True or False")
    ch = None if chain is None else _as_chain(chain)
    if lo.cw and not c.evaluated:
        raise ValueError(c.reason)
    g2, rho2, s0, fa, fb = c.g2, c.rho2, c.s0, c.fa, c.fb
    kmax = 1.0 + max(1.0, rho2)                    # max bracket factor of one LO line (two terms at most)
    nf = f.size
    nanf = np.full(nf, np.nan)
    comm, _m2, cdist = _commensurate(lo)
    beat = math.nan if lo.cw else (math.inf if cdist == 0.0 else lo.T / cdist)     # pair beat period (R6.4c-04)
    base = dict(frequencies_hz=_ro(f), voltage_conversion=c.g, conversion_gain=c.Gc, sum_to_difference_ratio=c.rho,
                rf_impedance_ohm=c.R_RF, if_impedance_ohm=c.R_IF, rf_voltage_density_v2_hz=s0,
                waveform_kind=lo.kind, rf_noise_source=c.source, if_band_hz=f2, lo_band_hz=(lo.f_min, lo.f_max),
                commensurability_distance_cycles=cdist, pair_beat_period_s=beat,
                excluded_additive_density_v2_hz=float(noise.additive_density_v2_hz), provenance=_provenance())
    # ---- no RF noise: exactly zero for any LO (5.5 record 11, R5.5C-08)
    if c.sp is None:
        z = np.zeros(nf)
        zb = np.where(f <= f2, 0.0, np.nan)
        var0 = 0.0 if ch is not None else math.nan
        if ch is not None:
            _total_h2(ch)                          # same refusal rule as with noise
        return SweptNoiseResult(
            psd_v2_hz=_ro(z), difference_psd_v2_hz=_ro(z), sum_psd_v2_hz=_ro(z), psd_error_bound_v2_hz=_ro(z),
            psd_defined=_ro(np.ones(nf, bool)), cw_equivalent_level_v2_hz=0.0, cw_bracket_low_v2_hz=_ro(zb),
            cw_bracket_high_v2_hz=_ro(zb), tail_bound_rel=_ro(zb), cw_relative_deviation_bound=0.0,
            variance_v2=var0, variance_difference_v2=var0, variance_sum_v2=var0, variance_error_bound_v2=var0,
            variance_quadrature_error_estimate_v2=var0, cw_equivalent_variance_v2=var0, variance_bracket_low_v2=var0,
            variance_bracket_high_v2=var0, variance_power_w=var0, h2_band_integral_hz=math.nan,
            h2_total_integral_hz=math.nan, variance_defined=ch is not None,
            variance_reason="" if ch is not None else "no chain given", variance_bracket_defined=ch is not None,
            lines_evaluated=False, rho_overlap_weight_bound=0.0,
            lines_reason="no RF noise (zero converts to zero)", line_spectrum=None, condition_satisfied=True,
            rf_band_hz=(math.nan, math.nan), margin_low_hz=math.nan, margin_high_hz=math.nan, commensurate=comm,
            coherence_bound_rel=0.0, **base)
    # ---- condition C3 (refusal, never extrapolation)
    d_lo2, d_hi2 = lo.f_min - fa - f2, fb - lo.f_max - f2
    if not (d_lo2 > 0.0 and d_hi2 > 0.0):
        raise ValueError(
            f"condition C3 violated: the RF noise band [{fa:.6g}, {fb:.6g}] Hz must contain the instantaneous LO band "
            f"[{lo.f_min:.6g}, {lo.f_max:.6g}] Hz widened by the IF band of interest f_2 = {f2:.6g} Hz on both sides "
            f"(needs f_a < {lo.f_min - f2:.6g} Hz and f_b > {lo.f_max + f2:.6g} Hz); outside it the swept-LO converted "
            "noise is NOT EVALUATED (no extrapolation; OQ-5.5-1)")
    if c.rho != 1.0 and fb - fa >= 2.0 * lo.f_min:
        raise ValueError("rho != 1 and the sum and difference images of the lowest instantaneous LO frequency overlap "
                         f"(f_b - f_a = {fb - fa:.6g} Hz >= 2 f_min = {2.0 * lo.f_min:.6g} Hz): the rho split is "
                         "undefined (5.5 record 3.5 generalized per LO line)")
    # ---- line spectrum
    want = lines is True or lines == "auto"
    ls = lo_line_spectrum(waveform, truncation_tol=truncation_tol, max_lines=max_lines) if want else None
    if lines is True and not ls.evaluated:
        raise ValueError(ls.reason)
    have = ls is not None and ls.evaluated
    lines_reason = "" if have else ("lines=False" if ls is None else ls.reason)
    # ---- rho-split ambiguity of the LO lines whose own images overlap (2 lambda <= f_b - f_a; R6.4c-03). Every such
    # line has |nu| <= h < f_min (refusal above), i.e. lies on the low side at distance >= f_min - h: weight <=
    # W_tail(f_min - h) (CERTIFIED). At one IF frequency a line contributes at most two terms (upper difference + sum,
    # or upper + lower difference); re-assigning either term any weight in [min(1, rho^2), max(1, rho^2)] changes the
    # PSD by at most 2 |1 - rho^2| g^2 s0 per unit line weight.
    h_ov = 0.5 * (fb - fa)
    amb_k = 2.0 * abs(1.0 - rho2)
    w_ov = min(1.0, float(lo.w_tail(lo.f_min - h_ov))) if (amb_k > 0.0 and not lo.cw) else 0.0
    w_ov_lines = w_ov
    if have and amb_k > 0.0:
        lam_all = np.abs(np.asarray(ls.frequencies_hz))
        w_in = float(np.sum(np.asarray(ls.weights)[2.0 * lam_all <= fb - fa])) * (1.0 + 4.0 * lam_all.size * U)
        w_ov_lines = min(w_ov, w_in + ls.tail_weight_bound)
    # ---- analytic CW bracket on [0, f2] (notes 2.4): D_inc in [L (1 - eps), L], Sigma_inc in [0, rho^2 g^2 s0 eps],
    # coherent part (commensurate LO only) at most g^2 s0 kmax C_a in magnitude, C_a = 2 sqrt(W_tail(f_min)).
    L = 2.0 * g2 * s0
    gs = g2 * s0
    C_a = 2.0 * math.sqrt(float(lo.w_tail(lo.f_min))) if comm else 0.0
    inb = f <= f2
    eps = np.where(inb, lo.w_tail(np.where(inb, lo.f_min - fa - f, 1.0)) +
                   lo.w_tail(np.where(inb, fb - lo.f_max - f, 1.0)), np.nan)
    eps = np.minimum(eps, 1.0)
    amb_psd = gs * amb_k * w_ov                    # analytic rho-overlap ambiguity (0 when rho = 1)
    br_lo = np.where(inb, np.maximum(0.0, L * (1.0 - eps) - gs * kmax * C_a - amb_psd), np.nan)
    br_hi = np.where(inb, L + rho2 * gs * eps + gs * kmax * C_a + amb_psd, np.nan)
    eps2 = min(1.0, float(lo.w_tail(d_lo2) + lo.w_tail(d_hi2)))
    dev_rel = max(eps2, 0.5 * rho2 * eps2) + 0.5 * kmax * C_a + 0.5 * amb_k * w_ov
    feed = noise.rf_feedthrough_present
    fmask = feed & (f >= fa) & (f <= fb)
    br_lo, br_hi = np.where(fmask, np.nan, br_lo), np.where(fmask, np.nan, br_hi)
    # ---- PSD from the lines
    if have:
        lam = np.abs(np.asarray(ls.frequencies_hz))
        order = np.argsort(lam, kind="stable")
        W = _cumw(lam[order], np.asarray(ls.weights)[order])
        dpsd = g2 * (s0 * W(fa - f, fb - f) + s0 * W(f + fa, f + fb))
        spsd = rho2 * g2 * (s0 * W(f - fb, f - fa))
        extra = ls.tail_weight_bound * (2.0 if comm else 1.0) + (ls.coherence_pair_sum if comm else 0.0)
        perr = g2 * s0 * kmax * extra + gs * amb_k * w_ov_lines + 8.0 * U * (dpsd + spsd) + _mn.ABS_TERM
        psd = dpsd + spsd
        defined = ~fmask
        psd, dpsd, spsd = (np.where(defined, x, np.nan) for x in (psd, dpsd, spsd))
        perr = np.where(defined, perr, np.nan)
    else:
        psd = dpsd = spsd = perr = nanf
        defined = np.zeros(nf, bool)
    # ---- chain variance
    var = dict(variance_v2=math.nan, variance_difference_v2=math.nan, variance_sum_v2=math.nan,
               variance_error_bound_v2=math.nan, variance_quadrature_error_estimate_v2=math.nan,
               cw_equivalent_variance_v2=math.nan, variance_bracket_low_v2=math.nan,
               variance_bracket_high_v2=math.nan, variance_power_w=math.nan, h2_band_integral_hz=math.nan,
               h2_total_integral_hz=math.nan, variance_defined=False, variance_reason="no chain given",
               variance_bracket_defined=False)
    if ch is not None:
        Ginf = _total_h2(ch)
        if feed:
            var.update(h2_total_integral_hz=Ginf, variance_reason="rf_feedthrough_present: the chain variance "
                       "integrates over the RF band, whose IF content is incomplete (5.5 record 5.3); NOT EVALUATED")
        else:
            var.update(_variance(ch, ls if have else None, lo, f2, g2, rho2, s0, fa, fb, comm, C_a, eps2, kmax, Ginf,
                                 amb_psd, gs * amb_k * w_ov_lines))
            if have:
                var["variance_power_w"] = var["variance_v2"] / c.R_IF
            else:                                  # R6.4c-02: never 'defined' with a NaN value and no reason
                var.update(variance_defined=False, variance_reason=(
                    f"line spectrum not evaluated ({lines_reason}): variance_v2 NOT EVALUATED; only the variance "
                    "bracket (variance_bracket_low_v2 / variance_bracket_high_v2, variance_bracket_defined) and the "
                    "in-band reference cw_equivalent_variance_v2 are reported"))
    return SweptNoiseResult(
        psd_v2_hz=_ro(psd), difference_psd_v2_hz=_ro(dpsd), sum_psd_v2_hz=_ro(spsd), psd_error_bound_v2_hz=_ro(perr),
        psd_defined=_ro(defined), cw_equivalent_level_v2_hz=L, cw_bracket_low_v2_hz=_ro(br_lo),
        cw_bracket_high_v2_hz=_ro(br_hi), tail_bound_rel=_ro(eps), cw_relative_deviation_bound=dev_rel,
        lines_evaluated=have, lines_reason=lines_reason, line_spectrum=ls, condition_satisfied=True,
        rf_band_hz=(fa, fb), margin_low_hz=d_lo2, margin_high_hz=d_hi2, commensurate=comm, coherence_bound_rel=C_a,
        rho_overlap_weight_bound=w_ov_lines, **var, **base)


def _variance(ch, ls, lo, f2, g2, rho2, s0, fa, fb, comm, C_a, eps2, kmax, Ginf, amb_psd, amb_psd_lines):
    """Variance through the chain: line value (if ls) and the CW bracket (notes 2.6). amb_psd / amb_psd_lines: the
    pointwise rho-overlap ambiguity [V^2/Hz] (analytic / tightened by the lines), integrated with int |H|^2."""
    gs = g2 * s0
    L = 2.0 * gs
    if ls is not None:
        lam = np.abs(np.asarray(ls.frequencies_hz))
        z = np.zeros(lam.size)
        u1, u2 = np.maximum(z, fa - lam), np.maximum(z, fb - lam)          # upper sideband interval
        l1, l2 = np.maximum(z, lam - fb), np.maximum(z, lam - fa)          # lower sideband interval
        s1, s2 = lam + fa, lam + fb                                        # sum interval
        req = np.concatenate([u1, u2, l1, l2, s1, s2, np.array([f2])])
    else:
        req = np.array([f2])
    pts = _breakpoints(ch, req)
    G, E = _cumulative_h2(ch, pts)
    gi = lambda x: G[np.searchsorted(pts, x)]
    ei = lambda x: E[np.searchsorted(pts, x)]
    G2, E2 = float(gi(f2)), float(ei(f2))
    if not (float(G[-1]) <= Ginf * (1.0 + 1e-9) + float(E[-1])):
        raise RuntimeError(f"quadrature of |H|^2 ({float(G[-1])!r}) exceeds its Lyapunov total ({Ginf!r})")
    out = dict(h2_band_integral_hz=G2, h2_total_integral_hz=Ginf, variance_defined=True, variance_reason="",
               variance_bracket_defined=True)
    # CW bracket (analytic): in-band [0, f2] with eps(f) <= eps2; out of band at most sup S+ times the |H|^2 mass
    tail_mass = max(0.0, Ginf - G2)
    smax = gs * kmax * (1.0 + C_a)
    low = max(0.0, (L * (1.0 - eps2) - gs * kmax * C_a) * max(0.0, G2 - E2) - amb_psd * Ginf)
    high = (L + rho2 * gs * eps2 + gs * kmax * C_a) * (G2 + E2) + smax * (tail_mass + E2) + amb_psd * Ginf
    out.update(cw_equivalent_variance_v2=L * G2, variance_bracket_low_v2=low, variance_bracket_high_v2=high)
    if ls is not None:
        w = np.asarray(ls.weights)
        vu = gi(u2) - gi(u1)
        vl = gi(l2) - gi(l1)
        vs = gi(s2) - gi(s1)
        qe = (ei(u2) + ei(u1)) + (ei(l2) + ei(l1)) + rho2 * (ei(s2) + ei(s1))
        vdiff = gs * float(np.sum(w * (vu + vl)))
        vsum = rho2 * gs * float(np.sum(w * vs))
        v1 = vu + vl + rho2 * vs
        trunc = gs * kmax * Ginf * ls.tail_weight_bound * (2.0 if comm else 1.0)
        coh = 0.0
        if comm:
            partner = np.asarray(ls.pair_partner)
            mag = np.asarray(ls.magnitudes)
            nu = np.asarray(ls.frequencies_hz)
            sel = (partner >= 0) & (nu <= 0.0)
            pos = partner[sel]
            coh = gs * float(np.sum(2.0 * mag[sel] * mag[pos] * np.maximum(v1[sel], v1[pos])))
        qerr = gs * float(np.sum(w * qe))
        vtot = vdiff + vsum
        out.update(variance_v2=vtot, variance_difference_v2=vdiff, variance_sum_v2=vsum,
                   variance_error_bound_v2=trunc + coh + amb_psd_lines * Ginf + 8.0 * U * vtot + _mn.ABS_TERM,
                   variance_quadrature_error_estimate_v2=qerr)
    return out
