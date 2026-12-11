"""Stage 6 - IF and filtering, increment 6.4a: noise PSD modelling and propagation through the IF chain. SYNTHETIC.

Plan: docs/reviews/6.0_stage6_plan.md D4.1-D4.3 with the BINDING addendum section 11 (R6.0-06, R6.0-12 ... R6.0-15)
and the researcher decisions of section 12 (D-2, D-4, D-6). Shared contracts: build_stage6/CONTRACTS.md. Records:
build_stage6/6.4a/IMPLEMENTATION_NOTES.md (equations, status, tests), DECISIONS_PENDING.md, MUTATION.md.

WHAT IT DOES. Time-averaged SECOND-ORDER statistics (PSD, variance, covariance) of independent zero-mean noise sources
after the ideal LTI IF chain of `if_cascade` (mixer -> [HPF] -> amplifier G_v -> [LPF] -> post sections, R6.0-15).
No sample path (6.4b), no SNR (6.4b), no sampling or folding (Stage 7).

* Sources (`NoiseSource`, piecewise-constant one-sided PSD, V^2/Hz, with a stated input plane):
  (i)   the Stage 5 mixer noise (`stage5_noise_source`, `mixer_noise_source`): pieces and levels are obtained by
        re-evaluating the accepted 5.5 functions (mixer_noise_real / mixer_noise_iq, frozen, unchanged) at interior
        points of the pieces delimited by the 5.5 breakpoints; components converted_difference / converted_sum
        (real) or converted (I/Q), additive, rf_feedthrough_unmodelled (NaN where 5.5 refuses). Converted RF noise
        of a swept LO stays NOT EVALUATED (NaN + the 5.5 reason; D-2, OQ-5.5-1, optional 6.4c);
  (ii)  the amplifier input-referred white density e_n of the IFChain (`amplifier_source`): one-sided e_n^2 over
        [0, inf) at the plane 'amplifier_input' (R6.0-15); a path that is not strictly proper is refused;
  (iii) a caller-declared piecewise-constant one-sided PSD over declared bands (`declared_source`, EXAMPLE).
* `output_psd`: |H(f)|^2 S(f) at the chain output (one-sided, plane stated).
* `output_variance`: per source and component, and the total (sources added in POWER: independence is a PROJECT
  ASSUMPTION, stated in every result). Integrals of |H|^2 per piece: Lyapunov (white over [0, inf): one-sided
  integral = C P C^T / 2, A P + P A^T + B B^T = 0, on if_cascade.combined_state_space), the exact partial-fraction
  formula of H(s)H(-s), or adaptive Gauss-Kronrod (7, 15) quadrature with an ESTIMATED error and, for an infinite
  upper limit, a CERTIFIED analytic tail bound. Never a silent truncation: an undefined input piece (beyond the
  declared band, NaN) whose share of the integral of |H|^2 exceeds eps is refused (or labelled 'truncated-input').
* `chain_noise_bandwidth`: B_n = integral_0^inf |H|^2 df / max|H|^2 (one-sided, Hz) with a CERTIFIED bracket of the
  maximum (branch and bound), beta_n = 2 B_n (two-sided); RC and Butterworth closed forms as named special cases.
  This completes the HPF x LPF band-pass B_n deferred from 6.1.
* `wss_deviation_bound`: CW LO, |var_inst(t) - var_avg| <= 2 sigma_d,out sigma_s,out + sigma_s,out^2 (R6.0-13),
  with sigma_s,out^2 a CERTIFIED analytic upper enclosure of the filtered sum-region (~2 f0) variance. Hypothesis:
  no RF-noise feedthrough (5.5 record 5.3); a declared feedthrough is refused unless its R6.0-12 share is <= eps,
  in which case the share is reported and the bound is stated as conditional on its contribution being negligible.
* `iq_output_spectra`, `iq_output_covariance`: S_IQ,out = H_I H_Q* S_IQ (two-sided) and the zero-lag covariance
  matrix of (I', Q') from the 5.5 I/Q spectral matrix ONLY (the amplifier e_n of the branches is not included:
  `included_sources` / `not_included` say so and how to add it).
* Every value is a STEADY-STATE statistic (valid after the warm-up of a 'rest' start, D-9).

CONVENTIONS (D-6, R6.0-12). Real channel: one-sided PSD S+(f), f >= 0, variance = integral_0^inf |H|^2 S+ df. I/Q:
two-sided S_xy(f) = FT of E[x(t + tau) y(t)], f in R, S_QI = conj(S_IQ); zero-lag covariance = integral over R =
2 Re integral_0^inf. A one-sided white density e^2 is the two-sided (SDE) intensity S0 = e^2 / 2. B_n one-sided,
beta_n = 2 B_n two-sided. Every integral states its sides.

WHAT IT IS NOT. No TX/LO phase noise and no noise on leakage/feedthrough paths (L5-09), no flicker (1/f) noise (D-4),
no converted RF noise for swept LOs (OQ-5.5-1), no nonlinearity, no laboratory value (UNKNOWN). Gaussianity is NOT
used (second-order statistics need none; it is a PROJECT ASSUMPTION of the 6.4b sample paths, R6.0-14).
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np
from scipy import linalg as _sla
from scipy import optimize as _opt

from . import if_cascade as cas
from . import if_filter as flt
from . import iq as iqm
from . import mixer_noise as mn
from . import waveform as wf

LABEL = "SYNTHETIC"
EPS = float(np.finfo(float).eps)
TWO_PI = 2.0 * math.pi
F_MAX_HZ = mn.F_MAX_HZ                 # 5.5 frequency domain (1e12 Hz)
DEFAULT_EPS = 1.0e-6                   # admissible share of integral |H|^2 over undefined input pieces (R6.0-12)
DEFAULT_RTOL = 1.0e-9                  # target relative accuracy of every band integral
MAX_RTOL = 1.0e-2
RTOL_MAX_SEARCH = 1.0e-8               # certified relative bracket of max|H|^2 (branch and bound)
SEP_MIN = 1.0e-6                       # minimum relative pole separation for the partial-fraction formula
QUAD_MAX_INTERVALS = 4000
BB_MAX_INTERVALS = 40000
BB_MAX_ITER = 400
BB_CHUNK = 2048
WSS_SUBDIVISIONS = 256
METHODS = ("auto", "lyapunov", "residue", "quadrature")
TRUNCATION_POLICIES = ("refuse", "label")
SOURCE_PLANES = cas.PLANES             # ("mixer", "amplifier_input")

EXCLUDED_SOURCES = (
    "TX and LO phase noise, and noise carried by leakage / feedthrough paths (L5-09): not modelled",
    "flicker (1/f) noise of the mixer and of the IF amplifier (D-4, L5-09b): excluded",
    "converted RF noise for swept LOs (sawtooth, triangle, SFCW): NOT EVALUATED until optional increment 6.4c "
    "(OQ-5.5-1, decision D-2); an additive-noise-only result is never the total receiver noise",
    "mixer nonlinearity: LO harmonics, harmonic noise folding, reciprocal mixing (L5-09): not modelled",
)
FLICKER_NOTE = (
    "1/f noise is excluded (D-4). In a CW homodyne receiver the respiration (typically ~0.1-0.5 Hz, EXAMPLE) and "
    "heartbeat (typically ~1-2 Hz, EXAMPLE) components lie at very low IF frequencies, where mixer and amplifier "
    "flicker noise is significant (plan D4.3: below ~100 kHz in homodyne receivers, Skolnik sec. 3.10, Jankiraman "
    "sec. 7.2.3). The white-noise variances reported here therefore UNDERSTATE the low-frequency noise of such a "
    "receiver by an UNKNOWN amount and are not a noise floor for respiration or heartbeat sensing.")
STEADY_STATE_NOTE = (
    "Every statistic is that of the STEADY-STATE (stationary) chain output, the input having been applied since "
    "t = -inf (the D4.1 commutation of the time average with the LTI filter holds in steady state). With the D-9 "
    "default initial state 'rest' a record starts from zero output variance and reaches these values only after "
    "the warm-up (warm_up mask of 6.2a / 6.3; an HPF settles slowly); transient (warm-up) statistics belong to 6.3 / "
    "6.4b, never to these values.")
VALIDITY_NOTE = (
    "SYNTHETIC time-averaged second-order statistics (D4.1: the time average of a cyclostationary input commutes "
    "with the LTI filter) of mutually independent zero-mean noise sources (PROJECT ASSUMPTION) through the ideal "
    "IF chain of if_cascade (no loading, D-3). Gaussianity is NOT needed and NOT assumed here (R6.0-14). No sample "
    "path, no SNR, no sampling or folding. " + STEADY_STATE_NOTE + " " + FLICKER_NOTE)
SCOPE = ("noise PSD and variance propagation through the Stage 6 IF chain (6.4a): output PSD, band integrals, output "
         "variance per source and total, chain noise bandwidth, CW WSS deviation bound, filtered I/Q spectral matrix "
         "and covariance; no sample path, no SNR, no laboratory value")

CONVENTIONS = MappingProxyType({
    "sides_real": "real channel: one-sided PSD S+(f) [V^2/Hz], f >= 0; variance = integral_0^inf |H(f)|^2 S+(f) df "
                  "(R6.0-12, D-6)",
    "sides_iq": "I/Q: two-sided spectral matrix, f in R, S_xy(f) = FT of E[x(t+tau) y(t)], S_QI = conj(S_IQ); "
                "S_IQ,out = H_I H_Q* S_IQ; zero-lag covariance = integral over R = 2 Re integral_0^inf (R6.0-12)",
    "sde_intensity": "a one-sided white density e^2 is the two-sided (SDE) intensity S0 = e^2/2; white variance = "
                     "S0 C P C^T = (e^2/2) C P C^T, A P + P A^T + B B^T = 0 (if_cascade.combined_state_space)",
    "noise_bandwidth": "B_n one-sided = integral_0^inf |H|^2 df / max_f |H|^2 (Hz), f_ref = argmax |H| for every "
                       "chain (R6.0-10); beta_n = 2 B_n two-sided (D-6); |H(0)| reported separately",
    "planes": "source planes: 'mixer' (Stage 5 IF port, before the HPF) and 'amplifier_input' (plane of e_n, after "
              "the HPF, R6.0-15); output plane: the chain output (after the last section)",
    "time_average": "Stage 5 statistics are time averages over the LO period; output PSD = |H|^2 S_bar and output "
                    "variance = integral |H|^2 S_bar (D4.1), in steady state",
    "steady_state": "every value is a STEADY-STATE statistic (input applied since t = -inf); after a 'rest' start "
                    "(D-9) it applies only once the warm-up mask has ended; transient statistics: 6.3 / 6.4b",
    "independence": "mixer noise, amplifier e_n and declared sources are mutually independent and zero-mean "
                    "(PROJECT ASSUMPTION): the total variance is the sum of the per-source variances",
    "gaussianity": "not needed: every output is a second-order statistic; Gaussianity is a PROJECT ASSUMPTION of the "
                   "6.4b sample paths only (R6.0-14)",
    "pieces": "piecewise-constant PSD on closed-open pieces [e_i, e_i+1); a NaN level means UNDEFINED there (beyond "
              "the declared band, or refused by 5.5); point values exactly at an edge are those of the right-hand "
              "piece (measure zero, no effect on integrals)",
    "truncation": "share = integral over undefined pieces of |H|^2 / integral over the whole integration range of "
                  "|H|^2; share > eps: refused (ValueError) or reported 'truncated-input' (labelled); 0 < share <= "
                  "eps: ignored and reported (R6.0-12)",
    "errors": "error_v2 fields are ESTIMATED (Gauss-Kronrod difference, partial-fraction rounding model, Lyapunov "
              "residual) except the certified tail part; bounds marked CERTIFIED enclose the stated object under the "
              "stated hypotheses up to a floating-point margin (no interval arithmetic); a quantity that inserts an "
              "ESTIMATED value into a bound formula (deviation_bound_v2, one_sided_bracket_hz) has kind 'estimate'",
    "convergence": "converged / all_converged: False when an adaptive quadrature hit its interval cap; the value is "
                   "then reported with its ESTIMATED error and the method string says '(not converged)'",
})
_BOOL = "1 (bool)"
_LABEL_UNIT = "none (label string)"
UNITS = MappingProxyType({
    "frequencies_hz": "Hz", "edges_hz": "Hz", "levels_v2_hz": "V^2/Hz (one-sided)", "h2": "1 (|H|^2)",
    "input_psd_v2_hz": "V^2/Hz (one-sided, source plane)", "output_psd_v2_hz": "V^2/Hz (one-sided, chain output)",
    "value_hz": "Hz (integral of |H|^2 df)", "error_hz": "Hz", "variance_v2": "V^2", "error_v2": "V^2",
    "total_variance_v2": "V^2", "evaluated_variance_v2": "V^2", "total_error_v2": "V^2",
    "one_sided_hz": "Hz (one-sided B_n)", "two_sided_hz": "Hz (two-sided beta_n = 2 B_n)",
    "integral_hz": "Hz (one-sided integral_0^inf |H|^2 df)", "integral_error_hz": "Hz", "h2_max": "1 (|H|^2)",
    "h2_max_upper": "1 (|H|^2)", "f_at_max_hz": "Hz", "h_dc": "1 (|H(0)|)", "alt_dc_ref_hz": "Hz",
    "one_sided_bracket_hz": "Hz (B_n range induced by the CERTIFIED max|H|^2 bracket only; integral ESTIMATED)",
    "closed_form_hz": "Hz", "closed_form_v2": "V^2", "sigma_d_out_v": "V", "sigma_s_out_v": "V",
    "sigma_s_out_upper_v": "V", "sum_variance_upper_log10_v2": "log10(V^2)", "deviation_bound_v2": "V^2",
    "deviation_bound_certified_v2": "V^2", "time_averaged_converted_variance_v2": "V^2",
    "relative_deviation_bound": "1", "feedthrough_declared": _BOOL, "feedthrough_share": "1",
    "s_ii_v2_hz": "V^2/Hz (two-sided)", "s_qq_v2_hz": "V^2/Hz (two-sided)",
    "s_iq_v2_hz": "V^2/Hz (two-sided, complex)", "covariance_v2": "V^2", "correlation": "1",
    "variance_i_v2": "V^2", "variance_q_v2": "V^2", "error_i_v2": "V^2", "error_q_v2": "V^2", "error_cov_v2": "V^2",
    "total_variance_i_v2": "V^2", "total_variance_q_v2": "V^2", "total_covariance_v2": "V^2",
    "total_correlation": "1", "matrix_v2": "V^2 (2 x 2)", "evaluated_variance_i_v2": "V^2",
    "evaluated_variance_q_v2": "V^2", "evaluated_covariance_v2": "V^2",
    "truncation_fraction": "1", "lo_frequency_hz": "Hz", "half_band_hz": "Hz", "rf_band_hz": "Hz",
    "f1_hz": "Hz", "f2_hz": "Hz", "band_hz": "Hz", "eps": "1", "a": "1 (complex)", "b": "1 (complex)",
    "status": _LABEL_UNIT, "complete": _BOOL, "evaluated": _BOOL, "converged": _BOOL, "all_converged": _BOOL,
    "max_converged": _BOOL, "condition_met": _BOOL, "identical_chains": _BOOL,
})
KINDS = MappingProxyType({
    "frequencies_hz": "coordinate", "edges_hz": "coordinate", "levels_v2_hz": "time_averaged",
    "h2": "deterministic_transfer", "input_psd_v2_hz": "time_averaged", "output_psd_v2_hz": "time_averaged",
    "value_hz": "deterministic_value", "error_hz": "estimate", "variance_v2": "time_averaged",
    "error_v2": "estimate", "total_variance_v2": "time_averaged", "evaluated_variance_v2": "time_averaged",
    "total_error_v2": "estimate",
    "one_sided_hz": "deterministic_value", "two_sided_hz": "deterministic_value", "integral_hz": "deterministic_value",
    "integral_error_hz": "estimate", "h2_max": "deterministic_value", "h2_max_upper": "bound",
    "f_at_max_hz": "coordinate", "h_dc": "deterministic_value", "alt_dc_ref_hz": "deterministic_value",
    "one_sided_bracket_hz": "estimate",
    "sigma_d_out_v": "time_averaged", "sigma_s_out_v": "time_averaged", "sigma_s_out_upper_v": "bound",
    "sum_variance_upper_log10_v2": "bound", "deviation_bound_v2": "estimate",
    "deviation_bound_certified_v2": "bound", "time_averaged_converted_variance_v2": "time_averaged",
    "relative_deviation_bound": "estimate", "feedthrough_declared": "indicator", "feedthrough_share": "indicator",
    "s_ii_v2_hz": "time_averaged", "s_qq_v2_hz": "time_averaged",
    "s_iq_v2_hz": "time_averaged", "covariance_v2": "time_averaged", "correlation": "time_averaged",
    "variance_i_v2": "time_averaged", "variance_q_v2": "time_averaged", "error_i_v2": "estimate",
    "error_q_v2": "estimate", "error_cov_v2": "estimate", "total_variance_i_v2": "time_averaged",
    "total_variance_q_v2": "time_averaged", "total_covariance_v2": "time_averaged",
    "total_correlation": "time_averaged", "matrix_v2": "time_averaged", "evaluated_variance_i_v2": "time_averaged",
    "evaluated_variance_q_v2": "time_averaged", "evaluated_covariance_v2": "time_averaged",
    "truncation_fraction": "indicator", "status": "indicator", "complete": "indicator", "evaluated": "indicator",
    "converged": "indicator", "all_converged": "indicator", "max_converged": "indicator",
    "identical_chains": "indicator",
    "condition_met": "indicator", "lo_frequency_hz": "parameter", "half_band_hz": "parameter",
    "rf_band_hz": "parameter", "f1_hz": "parameter", "f2_hz": "parameter", "band_hz": "parameter",
    "eps": "parameter", "a": "parameter", "b": "parameter",
    "closed_form_hz": "deterministic_value", "closed_form_v2": "deterministic_value",
})

# Gauss-Kronrod (7, 15) nodes and weights (QUADPACK qk15)
_XGK = np.array([0.991455371120812639206854697526329, 0.949107912342758524526189684047851,
                 0.864864423359769072789712788640926, 0.741531185599394439863864773280788,
                 0.586087235467691130294144845693013, 0.405845151377397166906606412076961,
                 0.207784955007898467600689403773245, 0.0])
_WGK = np.array([0.022935322010529224963732008058970, 0.063092092629978553290700663189204,
                 0.104790010322250183839876322541518, 0.140653259715525918745189590510238,
                 0.169004726639267902826583426598550, 0.190350578064785409913256402421014,
                 0.204432940075298892414161999234649, 0.209482141084727828012999174891714])
_WG = np.array([0.129484966168869693270611432679082, 0.279705391489276667901467771423780,
                0.381830050505118944950369775488975, 0.417959183673469387755102040816327])
_X15 = np.concatenate([-_XGK[:7], [0.0], _XGK[6::-1]])
_W15 = np.concatenate([_WGK[:7], [_WGK[7]], _WGK[6::-1]])
_W7 = np.zeros(15)
_W7[[1, 3, 5, 7, 9, 11, 13]] = [_WG[0], _WG[1], _WG[2], _WG[3], _WG[2], _WG[1], _WG[0]]


def _ro(a):
    a = np.array(a, copy=True)
    a.setflags(write=False)
    return a


def _ro_map(d):
    return MappingProxyType(dict(d))


def _meta():
    return dict(units=UNITS, kinds=KINDS, conventions=CONVENTIONS)


# ============================================================================= chain path (poles, gain)
def _as_chain(chain):
    if isinstance(chain, cas.IFChain):
        return chain
    if isinstance(chain, flt.AnalogFilter):
        return cas.IFChain(lpf=chain) if chain.kind == "lowpass" else cas.IFChain(hpf=chain)
    raise ValueError(f"chain must be an if_cascade.IFChain (or a 6.1 AnalogFilter), got {type(chain).__name__}")


class _Path:
    """H(s) = g prod_LP (-p)/(s - p) prod_HP s/(s - p) from `plane` to the chain output (if_cascade.sections order;
    g = G_v prod h0_k). LP: H_k(s) = h0 prod(-p)/(s-p) (H_k(0) = h0); HP: H_k(s) = h0 prod s/(s-p) (H_k(inf) = h0)."""

    def __init__(self, chain, plane):
        secs = cas.sections(chain, plane)
        g = float(chain.gain_v)
        lp, hp = [], []
        for _name, filt in secs:
            g *= float(filt.h0_lowpass)
            (lp if filt.kind == "lowpass" else hp).extend(complex(p) for p in np.ravel(filt.poles_rad_s))
        self.chain, self.plane, self.g = chain, plane, g
        self.names = tuple(n for n, _ in secs)
        self.lp = np.array(lp, complex)
        self.hp = np.array(hp, complex)
        self.poles = np.concatenate([self.lp, self.hp])
        self.is_lp = np.concatenate([np.ones(self.lp.size, bool), np.zeros(self.hp.size, bool)])
        self.D = g if self.lp.size == 0 else 0.0
        self.strictly_proper = self.lp.size > 0
        self._res = None
        self._lyap = None
        self._cache = {}

    def same_as(self, other):
        return (self.g == other.g and self.lp.shape == other.lp.shape and self.hp.shape == other.hp.shape
                and np.array_equal(self.lp, other.lp) and np.array_equal(self.hp, other.hp))


def _lnmag2_phase(path, w):
    """ln|H(jw)|^2 and arg H(jw) at w >= 0 (rad/s), product form (no polynomial evaluation)."""
    w = np.asarray(w, float)
    ln = np.full(w.shape, 2.0 * math.log(abs(path.g)))
    ph = np.full(w.shape, math.pi if path.g < 0.0 else 0.0)
    ww = w[..., None]
    if path.lp.size:
        p = path.lp
        d = (ww - p.imag) ** 2 + p.real ** 2
        ln = ln + np.sum(np.log(np.abs(p) ** 2) - np.log(d), axis=-1)
        ph = ph + np.sum(np.angle(-p) - np.arctan2(ww - p.imag, -p.real), axis=-1)
    if path.hp.size:
        p = path.hp
        d = (ww - p.imag) ** 2 + p.real ** 2
        with np.errstate(divide="ignore"):
            ln = ln + np.sum(np.log(ww ** 2) - np.log(d), axis=-1)
        ph = ph + np.sum(0.5 * math.pi - np.arctan2(ww - p.imag, -p.real), axis=-1)
    return ln, ph


def _h_at(path, s):
    """H(s) at complex s (product form)."""
    s = np.asarray(s, complex)
    v = np.full(s.shape, complex(path.g))
    for p in path.lp:
        v = v * ((-p) / (s - p))
    for p in path.hp:
        v = v * (s / (s - p))
    return v


# ============================================================================= exact integrals
def _lyapunov(path):
    """One-sided integral_0^inf |H(f)|^2 df = (1/2) C P C^T (Parseval: integral over R of |H(f)|^2 df = integral_0^inf
    h(t)^2 dt = C P C^T), P from A P + P A^T + B B^T = 0 on if_cascade.combined_state_space. Exact for a strictly
    proper path; error = Lyapunov residual propagated once plus 64 n eps (ESTIMATED)."""
    if path._lyap is None:
        if not path.strictly_proper:
            path._lyap = (math.inf, 0.0)
        else:
            ss = cas.combined_state_space(path.chain, path.plane)
            A = np.array(ss.A, float)
            B = np.array(ss.B, float)
            C = np.array(ss.C, float)
            if ss.D != 0.0:
                raise ValueError("integration defect: combined_state_space D != 0 for a path with a low-pass section")
            Q = np.outer(B, B)
            P = _sla.solve_continuous_lyapunov(A, -Q)
            P = 0.5 * (P + P.T)
            full = float(C @ P @ C)
            R = A @ P + P @ A.T + Q
            dP = _sla.solve_continuous_lyapunov(A, -R)
            n = A.shape[0]
            err = 0.5 * (abs(float(C @ dP @ C)) + 64.0 * n * EPS * float(np.abs(C) @ np.abs(P) @ np.abs(C)))
            path._lyap = (0.5 * full, err)
    return path._lyap


def _residue_data(path):
    """Partial fractions H(s) = D + sum_k r_k / (s - p_k) (distinct poles), r_k = g num_k prod_{l != k} phi_l(p_k)."""
    if path._res is None:
        p = path.poles
        n = p.size
        if n == 0:
            path._res = (p, np.zeros(0, complex), True)
            return path._res
        diff = p[:, None] - p[None, :]
        scale = np.maximum(np.abs(p)[:, None], np.abs(p)[None, :])
        sep = np.abs(diff) / scale
        np.fill_diagonal(sep, np.inf)
        ok = bool(n < 2 or float(np.min(sep)) > SEP_MIN)
        if not ok:
            path._res = (p, None, False)
            return path._res
        np.fill_diagonal(diff, 1.0)
        num = np.where(path.is_lp[None, :], -p[None, :], p[:, None])
        fac = num / diff
        np.fill_diagonal(fac, 1.0)
        own = np.where(path.is_lp, -p, p)
        r = path.g * own * np.prod(fac, axis=1)
        path._res = (p, r, True)
    return path._res


def _clog1p(z):
    """Accurate complex log(1 + z) for |1 + z| > 0 (principal branch)."""
    z = np.asarray(z, complex)
    x, y = z.real, z.imag
    return 0.5 * np.log1p(x * (2.0 + x) + y * y) + 1j * np.arctan2(y, 1.0 + x)


def _cond(pk, own_poles, other_poles):
    """Relative rounding factor of a residue and of H(-p_k) (ESTIMATED model)."""
    c = 32.0 + 8.0 * (own_poles.size + other_poles.size)
    d = np.abs(pk[:, None] - own_poles[None, :])
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (np.abs(pk)[:, None] + np.abs(own_poles)[None, :]) / d
    t[~np.isfinite(t)] = 0.0
    c = c + 4.0 * np.sum(t, axis=1)
    if other_poles.size:
        s = np.abs(pk[:, None] + other_poles[None, :])
        c = c + 4.0 * np.sum((np.abs(pk)[:, None] + np.abs(other_poles)[None, :]) / s, axis=1)
    return c * EPS


def _residue_integral(p1, p2, f1, f2):
    """integral_{f1}^{f2} H1(f) conj(H2(f)) df (Hz) by the exact partial-fraction formula (PROVEN, notes E3):
    H1 conj(H2) = D1 D2 + sum_k a_k/(jw - p1_k) + sum_l conj(b_l)/(-jw - conj p2_l), a_k = r1_k H2(-p1_k),
    b_l = r2_l H1(-p2_l); integral_{w1}^{w2} dw/(jw - p) = -j [Log(jw2 - p) - Log(jw1 - p)] (Re(jw - p) > 0, so the
    principal Log is continuous). f2 = inf only for two strictly proper paths (the ln w terms cancel exactly).
    Returns (value, rounding estimate) or None when a path has (nearly) repeated poles."""
    q1, r1, ok1 = _residue_data(p1)
    q2, r2, ok2 = _residue_data(p2)
    if not (ok1 and ok2):
        return None
    inf2 = math.isinf(f2)
    if inf2 and not (p1.strictly_proper and p2.strictly_proper):
        return None
    w1 = TWO_PI * f1
    w2 = math.inf if inf2 else TWO_PI * f2

    def dlog(q):
        z1 = 1j * w1 - q
        if inf2:
            return 0.5j * math.pi - np.log(z1)
        return _clog1p(1j * (w2 - w1) / z1)

    val = 0.0 + 0.0j
    err = 0.0
    if not inf2:
        val += p1.D * p2.D * (w2 - w1)
        err += abs(p1.D * p2.D) * (w2 - w1) * 4.0 * EPS
    if q1.size:
        a = r1 * _h_at(p2, -q1)
        t1 = a * (-1j) * dlog(q1)
        val += np.sum(t1)
        err += float(np.sum(np.abs(t1) * _cond(q1, q1, q2)))
    if q2.size:
        b = r2 * _h_at(p1, -q2)
        t2 = np.conj(b * (-1j) * dlog(q2))
        val += np.sum(t2)
        err += float(np.sum(np.abs(t2) * _cond(q2, q2, q1)))
    return complex(val) / TWO_PI, err / TWO_PI


# ============================================================================= quadrature
def _gk_eval(func, a, b):
    c = 0.5 * (a + b)
    h = 0.5 * (b - a)
    x = c[:, None] + h[:, None] * _X15[None, :]
    v = func(x.ravel()).reshape(x.shape)
    K = h * (v @ _W15)
    G = h * (v @ _W7)
    return K, G


def _gk_adaptive(func, pts, rtol):
    """Adaptive Gauss-Kronrod (7, 15) on the partition pts; error = sum |K15 - G7| (ESTIMATED, not a bound)."""
    a = np.asarray(pts[:-1], float)
    b = np.asarray(pts[1:], float)
    K, G = _gk_eval(func, a, b)
    while True:
        e = np.abs(K - G)
        tot = K.sum()
        et = float(e.sum())
        if et <= rtol * abs(tot) or et == 0.0:
            return tot, et, a.size, True
        if a.size >= QUAD_MAX_INTERVALS:
            return tot, et, a.size, False
        k = min(64, a.size)
        idx = np.argpartition(e, -k)[-k:]
        idx = idx[e[idx] > 0.0]
        aa, bb = a[idx], b[idx]
        geo = (aa > 0.0) & (bb > 4.0 * aa)
        m = np.where(geo, np.sqrt(aa * np.where(aa > 0.0, bb, 1.0)), 0.5 * (aa + bb))
        keep = np.ones(a.size, bool)
        keep[idx] = False
        na = np.concatenate([aa, m])
        nb = np.concatenate([m, bb])
        nK, nG = _gk_eval(func, na, nb)
        a = np.concatenate([a[keep], na])
        b = np.concatenate([b[keep], nb])
        K = np.concatenate([K[keep], nK])
        G = np.concatenate([G[keep], nG])


def _partition(paths, f1, f2):
    """Initial partition of [f1, f2] (Hz): pole magnitudes and resonance frequencies, geometric fill (ratio <= 4)."""
    pts = [f1, f2]
    for p in paths:
        if p.poles.size:
            pts += list(np.abs(p.poles) / TWO_PI) + list(p.poles.imag[p.poles.imag > 0.0] / TWO_PI)
    pts = np.unique(np.array([x for x in pts if f1 <= x <= f2], float))
    out = [pts[0]]
    for x in pts[1:]:
        u = out[-1]
        if u > 0.0:
            while x > 4.0 * u:
                u = 4.0 * u
                out.append(u)
        out.append(x)
    return np.unique(np.array(out))


def _tail_bound(path, F):
    """CERTIFIED: integral_F^inf |H(f)|^2 df <= g^2 (1 - P/W)^(-2n) prod_LP |p|^2 W^(1-2r) / ((2r - 1) 2 pi), W = 2 pi F >
    P = max|p|, r = number of low-pass poles >= 1 (notes E5). Returns the bound (Hz)."""
    W = TWO_PI * F
    P = float(np.max(np.abs(path.poles)))
    if not W > P:
        return math.inf
    r = path.lp.size
    n = path.poles.size
    ln = (2.0 * math.log(abs(path.g)) + float(np.sum(np.log(np.abs(path.lp) ** 2))) - 2.0 * n * math.log1p(-P / W)
          + (1.0 - 2.0 * r) * math.log(W) - math.log(2.0 * r - 1.0))
    return math.exp(ln) / TWO_PI


def _quad_integral(p1, p2, f1, f2, rtol):
    """integral_{f1}^{f2} H1 conj(H2) df by adaptive GK15 (scaled log-domain integrand); f2 = inf: finite cutoff plus
    the certified tail bound (Cauchy-Schwarz for a cross integral). Returns (value, error, converged)."""
    same = p1 is p2 or p1.same_as(p2)
    paths = (p1,) if same else (p1, p2)

    def lnmag(f):
        w = TWO_PI * np.asarray(f, float)
        l1, ph1 = _lnmag2_phase(p1, w)
        if same:
            return l1, None
        l2, ph2 = _lnmag2_phase(p2, w)
        return 0.5 * (l1 + l2), ph1 - ph2

    def integrate(a, b):
        pts = _partition(paths, a, b)
        probe = np.concatenate([pts, 0.5 * (pts[:-1] + pts[1:])])
        S = float(np.max(lnmag(probe)[0]))
        if not math.isfinite(S):
            return 0.0, 0.0, True
        if same:
            fn = lambda f: np.exp(lnmag(f)[0] - S)
        else:
            def fn(f):
                lm, dph = lnmag(f)
                return np.exp(lm - S) * np.exp(1j * dph)
        v, e, _n, conv = _gk_adaptive(fn, pts, rtol)
        sc = math.exp(S) if S < 709.0 else math.inf
        return v * sc, e * sc, conv

    if not math.isinf(f2):
        return integrate(f1, f2)
    if not (p1.strictly_proper and p2.strictly_proper):
        return math.inf, 0.0, True
    P = max(float(np.max(np.abs(q.poles))) for q in paths)
    F = max(4.0 * f1, 10.0 * P / TWO_PI, 1.0e-300)
    val, err, conv = integrate(f1, F)
    for _ in range(60):
        T = _tail_bound(p1, F) if same else math.sqrt(_tail_bound(p1, F) * _tail_bound(p2, F))
        if T <= 0.01 * rtol * abs(val) or T == 0.0:
            return val, err + T, conv
        F2 = 16.0 * F
        v2, e2, c2 = integrate(F, F2)
        val, err, conv, F = val + v2, err + e2, conv and c2, F2
    T = _tail_bound(p1, F) if same else math.sqrt(_tail_bound(p1, F) * _tail_bound(p2, F))
    return val, err + T, False


# ============================================================================= band integral (public)
@dataclass(frozen=True)
class BandIntegral:
    """One-sided integral_{f1}^{f2} |H(f)|^2 df (Hz) of the path from `plane` to the chain output. SYNTHETIC.
    method: 'constant' (no section), 'lyapunov' ([0, inf), strictly proper), 'residue' (exact partial-fraction
    formula, float evaluation), 'quadrature' (adaptive GK15 + certified tail), 'divergent' (inf: not strictly
    proper). error_hz is ESTIMATED (plus the CERTIFIED tail part for quadrature to inf)."""
    f1_hz: float
    f2_hz: float
    value_hz: float
    error_hz: float
    method: str
    converged: bool
    plane: str
    error_kind: str = "ESTIMATED"
    sides: str = "one-sided: integral over f in [f1, f2], f >= 0"
    excluded_sources: tuple = EXCLUDED_SOURCES
    units: MappingProxyType = UNITS
    kinds: MappingProxyType = KINDS
    conventions: MappingProxyType = CONVENTIONS
    label: str = LABEL
    scope: str = SCOPE
    validity_note: str = VALIDITY_NOTE


def _check_rtol(rtol):
    r = float(rtol)
    if not (math.isfinite(r) and 0.0 < r <= MAX_RTOL):
        raise ValueError(f"rtol must lie in (0, {MAX_RTOL}], got {rtol!r}")
    return r


def _check_method(method):
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    return method


def _J(path, f1, f2, method="auto", rtol=DEFAULT_RTOL):
    """(value, error, method, converged) of integral_{f1}^{f2} |H|^2 df, cached per path."""
    key = (f1, f2, method, rtol)
    if key in path._cache:
        return path._cache[key]
    if f2 <= f1:
        out = (0.0, 0.0, "empty", True)
    elif path.poles.size == 0:
        out = (math.inf, 0.0, "divergent", True) if math.isinf(f2) else (path.g ** 2 * (f2 - f1), 0.0, "constant",
                                                                          True)
    elif math.isinf(f2) and not path.strictly_proper:
        out = (math.inf, 0.0, "divergent", True)
    elif method == "lyapunov" or (method == "auto" and f1 == 0.0 and math.isinf(f2)):
        if not (f1 == 0.0 and math.isinf(f2)):
            raise ValueError("method 'lyapunov' integrates over [0, inf) only")
        v, e = _lyapunov(path)
        out = (v, e, "lyapunov", True)
    else:
        out = None
        if method in ("auto", "residue"):
            rr = _residue_integral(path, path, f1, f2)
            if rr is None and method == "residue":
                raise ValueError("partial-fraction formula unavailable: (nearly) repeated poles in the path")
            if rr is not None:
                v, e = rr[0].real, rr[1]
                if method == "residue" or (v > 0.0 and e <= rtol * v):
                    out = (v, e, "residue", True)
        if out is None:
            v, e, conv = _quad_integral(path, path, f1, f2, rtol)
            out = (float(np.real(v)), float(e), "quadrature", bool(conv))
    path._cache[key] = out
    return out


def _check_band(f1, f2):
    a, b = float(f1), float(f2)
    if not (math.isfinite(a) and a >= 0.0 and b > a) or math.isnan(b):
        raise ValueError(f"a band needs 0 <= f1 < f2 <= inf, got [{f1!r}, {f2!r}]")
    return a, b


def band_integral(chain, f1_hz, f2_hz=math.inf, *, plane="mixer", method="auto",
                  rtol=DEFAULT_RTOL) -> BandIntegral:
    """One-sided integral_{f1}^{f2} |H(f)|^2 df (Hz) from `plane` to the chain output. method 'auto' picks
    Lyapunov for [0, inf), else the partial-fraction formula when its rounding estimate is <= rtol |value|, else
    adaptive quadrature. Never truncates silently: an infinite integral (path not strictly proper) is inf."""
    chain = _as_chain(chain)
    _check_method(method)
    rtol = _check_rtol(rtol)
    f1, f2 = _check_band(f1_hz, f2_hz)
    path = _Path(chain, plane)
    v, e, m, conv = _J(path, f1, f2, method, rtol)
    return BandIntegral(f1_hz=f1, f2_hz=f2, value_hz=float(v), error_hz=float(e), method=m, converged=conv,
                        plane=plane)


# ============================================================================= maximum of |H|^2 (certified bracket)
def _u0_bound(path, wa, wb):
    """Zero-order CERTIFIED upper bound of ln|H(jw)|^2 on [wa, wb] (rad/s): every factor bounded separately."""
    ub = np.full(wa.shape, 2.0 * math.log(abs(path.g)))
    mag = np.abs(ub)
    for p, lp in zip(path.poles, path.is_lp):
        s2, nu = p.real ** 2, p.imag
        dmin = np.where((wa <= nu) & (nu <= wb), 0.0, np.minimum(np.abs(wa - nu), np.abs(wb - nu)))
        lg = np.log(s2 + dmin ** 2)
        if lp:
            t = math.log(abs(p) ** 2) - lg
        else:
            with np.errstate(divide="ignore"):
                t = np.log(wb ** 2) - lg
        ub = ub + t
        mag = mag + np.abs(t)
    return ub, mag


def _f_fu(path, w):
    """ln|H(jw)|^2, its derivative with respect to u = ln w (w > 0), and the magnitude sum of the log terms (for the
    floating-point margin)."""
    ln, _ = _lnmag2_phase(path, w)
    p = path.poles
    ww = w[:, None]
    g = p.real ** 2 + (ww - p.imag) ** 2
    fu = np.sum(-2.0 * ww * (ww - p.imag) / g, axis=1) + 2.0 * path.hp.size
    mag = (abs(2.0 * math.log(abs(path.g))) + float(np.sum(np.abs(np.log(np.abs(path.lp) ** 2))))
           + np.sum(np.abs(np.log(g)), axis=1) + 2.0 * path.hp.size * np.abs(np.log(w)))
    return ln, fu, mag


def _m2_bound(path, wa, wb):
    """CERTIFIED bound of |d^2 ln|H|^2 / du^2| on [wa, wb] (u = ln w): per pole,
    |tau| <= 2 wb [(2 wb + |nu|) sigma^2 / gmin^2 + |nu| / gmin], tau = -2w[(2w - nu) sigma^2 - nu (w - nu)^2] / g^2
    (notes E7); the zero terms 2 ln w have zero second derivative in u."""
    p = path.poles
    s2, nu = p.real ** 2, p.imag
    a, b = wa[:, None], wb[:, None]
    dmin = np.where((a <= nu) & (nu <= b), 0.0, np.minimum(np.abs(a - nu), np.abs(b - nu)))
    gmin = s2 + dmin ** 2
    return np.sum(2.0 * b * ((2.0 * b + np.abs(nu)) * s2 / gmin ** 2 + np.abs(nu) / gmin), axis=1)


def _h2_max(path, rtol=RTOL_MAX_SEARCH):
    """CERTIFIED bracket of sup_{f >= 0} |H(f)|^2 by branch and bound in u = ln w (notes E7): pieces [0, w_lo]
    (zero-order bound), [w_lo, w_hi] (Taylor bound f(c) + |f_u(c)| h/2 + M2 h^2/8, min with the zero-order bound),
    [w_hi, inf) (analytic tail bound). Returns dict(ln_best, ln_upper, f_at_max_hz, converged, evaluations)."""
    if path.poles.size == 0:
        v = 2.0 * math.log(abs(path.g))
        return dict(ln_best=v, ln_upper=v, f_at_max_hz=0.0, converged=True, evaluations=0)
    n = path.poles.size
    am = np.abs(path.poles)
    Pmin, Pmax = float(np.min(am)), float(np.max(am))
    w_lo = rtol * Pmin / (8.0 * n)
    w_hi = Pmax * 8.0 * n / rtol
    tol = math.log1p(rtol)
    marg = lambda mag: 64.0 * EPS * (1.0 + mag)
    # candidates: 0, w_lo, w_hi, pole magnitudes, resonances
    cand = np.unique(np.concatenate([[0.0, w_lo, w_hi], am, path.poles.imag[path.poles.imag > w_lo]]))
    lc, _ = _lnmag2_phase(path, cand)
    cmag = abs(2.0 * math.log(abs(path.g))) + 2.0 * float(np.sum(np.abs(np.log(am ** 2)))) + 2.0
    i = int(np.flatnonzero(lc >= np.nanmax(lc) - marg(cmag))[0])      # lowest frequency among rounding ties
    best, w_best = float(lc[i]), float(cand[i])
    if not path.strictly_proper:                       # sup may be the limit g^2 at w -> inf
        lim = 2.0 * math.log(abs(path.g))
        if lim > best:
            best, w_best = lim, math.inf
    # tail [w_hi, inf)
    ut = 2.0 * math.log(abs(path.g))
    ut += float(np.sum(np.log(np.abs(path.lp) ** 2) - 2.0 * np.log(w_hi - np.abs(path.lp)))) if path.lp.size else 0.0
    ut += float(np.sum(-2.0 * np.log1p(-np.abs(path.hp) / w_hi))) if path.hp.size else 0.0
    ut += marg(abs(ut))
    # [0, w_lo]
    u0, m0 = _u0_bound(path, np.array([0.0]), np.array([w_lo]))
    u0 = float(u0[0] + marg(m0[0]))
    # log partition of [w_lo, w_hi]
    knots = np.log(np.unique(np.concatenate([[w_lo, w_hi], am[(am > w_lo) & (am < w_hi)],
                                             path.poles.imag[(path.poles.imag > w_lo) & (path.poles.imag < w_hi)]])))
    fine = [knots[0]]
    for x in knots[1:]:
        k = max(1, int(math.ceil((x - fine[-1]) / 0.25)))
        fine += list(np.linspace(fine[-1], x, k + 1)[1:])
    fine = np.array(fine)
    ua, ub = fine[:-1], fine[1:]
    evals = cand.size
    converged = False
    upper_left = -math.inf
    for _it in range(BB_MAX_ITER):
        keep_a, keep_b, upp = [], [], []
        for s in range(0, ua.size, BB_CHUNK):
            a, b = ua[s:s + BB_CHUNK], ub[s:s + BB_CHUNK]
            c = 0.5 * (a + b)
            h = b - a
            w = np.exp(c)
            fc, fu, fmag = _f_fu(path, w)
            evals += w.size
            j = int(np.nanargmax(fc))
            if fc[j] > best + marg(fmag[j]):              # ties within rounding keep the earlier (canonical) point
                best, w_best = float(fc[j]), float(w[j])
            wa, wb = np.exp(a), np.exp(b)
            U0, mag = _u0_bound(path, wa, wb)
            UT = fc + np.abs(fu) * h / 2.0 + _m2_bound(path, wa, wb) * h * h / 8.0
            U = np.minimum(U0, UT) + marg(mag)
            keep_a.append(a)
            keep_b.append(b)
            upp.append(U)
        a = np.concatenate(keep_a)
        b = np.concatenate(keep_b)
        U = np.concatenate(upp)
        k = U > best + tol
        if not k.any():
            converged = True
            upper_left = -math.inf
            break
        upper_left = float(np.max(U[k]))
        if 2 * int(k.sum()) > BB_MAX_INTERVALS:
            break
        a, b = a[k], b[k]
        m = 0.5 * (a + b)
        ua = np.concatenate([a, m])
        ub = np.concatenate([m, b])
    # polish the best point (value only; the bracket is set by the bounds)
    if math.isfinite(w_best) and w_best > 0.0:
        lo_u, hi_u = math.log(w_best) - 0.01, math.log(w_best) + 0.01
        res = _opt.minimize_scalar(lambda u: -float(_lnmag2_phase(path, np.array([math.exp(u)]))[0][0]),
                                   bounds=(lo_u, hi_u), method="bounded", options={"xatol": 1e-13})
        pm = float(_f_fu(path, np.array([math.exp(res.x)]))[2][0])
        if -res.fun > best + marg(pm):
            best, w_best = float(-res.fun), float(math.exp(res.x))
    upper = max(best + tol, upper_left, ut, u0) if not converged else max(best + tol, ut, u0)
    converged = converged and ut <= best + tol and u0 <= best + tol
    return dict(ln_best=best, ln_upper=upper, f_at_max_hz=w_best / TWO_PI, converged=converged, evaluations=evals)


# ============================================================================= chain noise bandwidth
def _closed_form(path, chain, plane):
    secs = cas.sections(chain, plane)
    if len(secs) == 1 and secs[0][1].kind == "lowpass":
        f = secs[0][1]
        if f.family == "rc":
            return 0.5 * math.pi * f.fc_hz, "first-order RC: B_n = (pi/2) f_c"
        if f.family == "butterworth":
            n = f.order
            return f.fc_hz * (math.pi / (2.0 * n)) / math.sin(math.pi / (2.0 * n)), \
                f"Butterworth n = {n}: B_n = f_c (pi/2n) / sin(pi/2n)"
    return math.nan, ""


@dataclass(frozen=True)
class ChainNoiseBandwidth:
    """Noise bandwidth of the chain path from `plane` (D-6, R6.0-10). SYNTHETIC. one_sided_hz = integral_0^inf |H|^2
    df / h2_max (h2_max = attained value at f_at_max_hz; certified bracket [h2_max, h2_max_upper] when
    max_converged); two_sided_hz = 2 one_sided_hz. inf with a reason when the path is not strictly proper.
    one_sided_bracket_hz = (integral_hz / h2_max_upper, integral_hz / h2_max) is induced by the CERTIFIED bracket of
    the MAXIMUM only: integral_hz is a computed value whose error (integral_error_hz) is ESTIMATED, so the bracket is
    NOT a certified enclosure of B_n (kind 'estimate')."""
    one_sided_hz: float
    two_sided_hz: float
    integral_hz: float
    integral_error_hz: float
    integral_method: str
    h2_max: float
    h2_max_upper: float
    max_converged: bool
    f_at_max_hz: float
    h_dc: float
    alt_dc_ref_hz: float
    one_sided_bracket_hz: tuple
    closed_form_hz: float
    closed_form_name: str
    reason: str | None
    plane: str
    sides: str = "B_n one-sided (Hz, normalised by max|H|^2); beta_n = 2 B_n two-sided (D-6)"
    excluded_sources: tuple = EXCLUDED_SOURCES
    units: MappingProxyType = UNITS
    kinds: MappingProxyType = KINDS
    conventions: MappingProxyType = CONVENTIONS
    label: str = LABEL
    scope: str = SCOPE
    validity_note: str = VALIDITY_NOTE


def chain_noise_bandwidth(chain, plane="mixer") -> ChainNoiseBandwidth:
    """B_n = integral_0^inf |H|^2 df / max|H|^2 of the chain path (one-sided, Hz), beta_n = 2 B_n (two-sided), with a
    certified bracket of the maximum (branch and bound); |H(0)| and integral/|H(0)|^2 reported separately. The
    integral is the Lyapunov value C P C^T / 2. Not strictly proper (no low-pass in the path): inf with a reason."""
    chain = _as_chain(chain)
    path = _Path(chain, plane)
    mx = _h2_max(path, RTOL_MAX_SEARCH if path.strictly_proper else 1.0e-6)
    h2m, h2u = math.exp(mx["ln_best"]), math.exp(mx["ln_upper"])
    ln0, _ = _lnmag2_phase(path, np.array([0.0]))
    hdc = math.exp(0.5 * float(ln0[0]))
    cf, cname = _closed_form(path, chain, plane)
    if not path.strictly_proper:
        reason = ("path not strictly proper (no low-pass section after the plane): integral_0^inf |H|^2 df "
                  "diverges; B_n = inf")
        return ChainNoiseBandwidth(math.inf, math.inf, math.inf, 0.0, "divergent", h2m, h2u, mx["converged"],
                                   mx["f_at_max_hz"], hdc, math.inf, (math.inf, math.inf), cf, cname, reason, plane)
    I, e = _lyapunov(path)
    bn = I / h2m
    alt = I / hdc ** 2 if hdc > 0.0 else math.inf
    return ChainNoiseBandwidth(bn, 2.0 * bn, I, e, "lyapunov", h2m, h2u, mx["converged"], mx["f_at_max_hz"], hdc,
                               alt, (I / h2u, I / h2m), cf, cname, None, plane)


# ============================================================================= noise sources
@dataclass(frozen=True)
class NoiseSource:
    """Piecewise-constant one-sided PSD (V^2/Hz) at a stated input plane, per component, on closed-open pieces
    [edges_hz[i], edges_hz[i+1]) covering [0, inf) (last edge inf). A NaN level = UNDEFINED there. SYNTHETIC.
    kind: 'stage5_real' | 'amplifier_white' | 'declared'. evaluated[c] False: NOT EVALUATED (reasons[c])."""
    name: str
    kind: str
    plane: str
    edges_hz: np.ndarray
    components: tuple
    levels_v2_hz: MappingProxyType
    evaluated: MappingProxyType
    reasons: MappingProxyType
    lo_frequency_hz: float = math.nan
    rf_band_hz: tuple | None = None
    waveform_kind: str = ""
    provenance: str = ""
    sides: str = "one-sided, f >= 0 (real channel)"
    excluded_sources: tuple = EXCLUDED_SOURCES
    units: MappingProxyType = UNITS
    kinds: MappingProxyType = KINDS
    conventions: MappingProxyType = CONVENTIONS
    label: str = LABEL
    scope: str = SCOPE
    validity_note: str = VALIDITY_NOTE


@dataclass(frozen=True)
class IQNoiseSource:
    """Piecewise-constant TWO-SIDED I/Q spectral matrix (V^2/Hz) at the mixer IF ports, given on positive-frequency
    pieces [edges_hz[i], edges_hz[i+1]) (last edge inf); negative f by S(-f) = conj S(f) (checked against 5.5 at
    construction). Per component: s_ii, s_qq (real), s_iq (complex). NaN = UNDEFINED. SYNTHETIC."""
    name: str
    kind: str
    plane: str
    edges_hz: np.ndarray
    components: tuple
    s_ii_v2_hz: MappingProxyType
    s_qq_v2_hz: MappingProxyType
    s_iq_v2_hz: MappingProxyType
    evaluated: MappingProxyType
    reasons: MappingProxyType
    a: complex
    b: complex
    lo_frequency_hz: float = math.nan
    rf_band_hz: tuple | None = None
    waveform_kind: str = ""
    provenance: str = ""
    sides: str = "two-sided spectral matrix, f in R; stored on f >= 0 with S(-f) = conj S(f)"
    excluded_sources: tuple = EXCLUDED_SOURCES
    units: MappingProxyType = UNITS
    kinds: MappingProxyType = KINDS
    conventions: MappingProxyType = CONVENTIONS
    label: str = LABEL
    scope: str = SCOPE
    validity_note: str = VALIDITY_NOTE


def _breakpoints(noise, waveform):
    """5.5 breakpoints (record (3.6), (7.2)): |f0 -+ fa|, |f0 -+ fb|, f0, f0 + fa, f0 + fb, f_add, and fa, fb when an
    RF-noise feedthrough is declared; only these can carry a jump of the 5.5 PSD (notes E1)."""
    bp = [0.0]
    sp = noise.rf_noise
    if sp is not None:
        fa, fb = sp.f_low_hz, sp.f_high_hz
        if isinstance(waveform, wf.CWWaveform):
            f0 = float(waveform.f0)
            bp += [abs(f0 - fa), abs(f0 - fb), f0, f0 + fa, f0 + fb]
        if noise.rf_feedthrough_present:
            bp += [fa, fb]
    if noise.additive_band_hz is not None:
        bp.append(float(noise.additive_band_hz))
    e = np.unique(np.array(bp, float))
    if e[-1] >= F_MAX_HZ:
        raise ValueError(f"a 5.5 breakpoint ({e[-1]:.6g} Hz) lies at or beyond the 5.5 domain {F_MAX_HZ:g} Hz")
    return np.concatenate([e, [math.inf]])


def _probe_points(edges, fracs):
    """Interior points of every piece; last piece: 1.5 e + 1 (capped at the 5.5 domain)."""
    k = edges.size - 1
    out = np.empty((k, len(fracs)))
    for i in range(k):
        a, b = edges[i], edges[i + 1]
        if math.isinf(b):
            x0 = min(1.5 * a + 1.0, 0.5 * (a + F_MAX_HZ))
            xs = [a + 2.0 * fr * (x0 - a) for fr in fracs]          # fr = 0.5 -> x0; all points < F_MAX_HZ
        else:
            xs = [a + fr * (b - a) for fr in fracs]
        out[i] = xs
    return out


def _same_nan(x, y):
    return np.array_equal(np.asarray(x), np.asarray(y), equal_nan=True)


def _feed_levels(noise, edges, mids):
    """5.5 record 5.3: an RF-noise feedthrough path refuses the RF noise band [fa, fb] (UNDEFINED, NaN)."""
    sp = noise.rf_noise
    lv = np.zeros(mids.size)
    if noise.rf_feedthrough_present and sp is not None and sp.density_w_hz > 0.0:
        lv = np.where((mids >= sp.f_low_hz) & (mids <= sp.f_high_hz), np.nan, 0.0)
    return lv


def mixer_noise_source(mixer, waveform, rf_impedance_ohm, noise, iq=None, name="mixer"):
    """Piecewise-constant representation of the accepted 5.5 mixer noise (real: one-sided `NoiseSource`; I/Q:
    two-sided `IQNoiseSource`) for the arguments of mixer_noise_real / mixer_noise_iq. Levels are re-evaluated by the
    frozen 5.5 functions at the midpoint of each piece; piecewise constancy is checked at two further interior points
    (an integration defect otherwise). Plane 'mixer'. Swept LO: converted components NOT EVALUATED (5.5 reason)."""
    if not isinstance(noise, mn.MixerNoiseConfig):
        raise ValueError("noise must be a mixer_noise.MixerNoiseConfig")
    edges = _breakpoints(noise, waveform)
    pr = _probe_points(edges, (0.5, 0.25, 0.75))
    mids = pr[:, 0]
    k = mids.size
    f0 = float(waveform.f0) if isinstance(waveform, wf.CWWaveform) else math.nan
    sp = noise.rf_noise
    band = None if sp is None else (sp.f_low_hz, sp.f_high_hz)
    feed = _feed_levels(noise, edges, mids)
    wkind = type(waveform).__name__
    if iq is None:
        rs = [mn.mixer_noise_real(mixer, waveform, rf_impedance_ohm, noise, frequencies_hz=pr[:, j])
              for j in range(3)]
        for comp in ("converted_difference_psd_v2_hz", "converted_sum_psd_v2_hz", "additive_psd_v2_hz"):
            if not (_same_nan(getattr(rs[0], comp), getattr(rs[1], comp))
                    and _same_nan(getattr(rs[0], comp), getattr(rs[2], comp))):
                raise ValueError(f"integration defect: 5.5 {comp} is not constant on the derived pieces")
        r = rs[0]
        comps = ("converted_difference", "converted_sum", "additive", "rf_feedthrough_unmodelled")
        lv = {"converted_difference": r.converted_difference_psd_v2_hz, "converted_sum": r.converted_sum_psd_v2_hz,
              "additive": r.additive_psd_v2_hz, "rf_feedthrough_unmodelled": feed}
        # consistency with the 5.5 total PSD (sum of the components, NaN where 5.5 refuses)
        tot = lv["converted_difference"] + lv["converted_sum"] + lv["additive"] + feed
        if r.converted_evaluated and not _same_nan(np.where(np.isnan(tot), np.nan, r.psd_v2_hz), tot):
            raise ValueError("integration defect: the component decomposition does not reproduce the 5.5 total PSD")
        # the UNDEFINED (NaN) set of the 5.5 total (feedthrough refusal, additive band) must be constant on every piece
        if r.converted_evaluated and not all(np.array_equal(np.isnan(rj.psd_v2_hz), np.isnan(tot)) for rj in rs):
            raise ValueError("integration defect: the 5.5 UNDEFINED set (RF feedthrough / additive band) is not "
                             "constant on the derived pieces")
        ev = {"converted_difference": bool(r.converted_evaluated), "converted_sum": bool(r.converted_evaluated),
              "additive": True, "rf_feedthrough_unmodelled": True}
        rsn = {c: "" for c in comps}
        if not r.converted_evaluated:
            rsn["converted_difference"] = rsn["converted_sum"] = r.converted_reason
        return NoiseSource(name=name, kind="stage5_real", plane="mixer", edges_hz=_ro(edges), components=comps,
                           levels_v2_hz=_ro_map({c: _ro(np.asarray(lv[c], float)) for c in comps}),
                           evaluated=_ro_map(ev), reasons=_ro_map(rsn), lo_frequency_hz=f0, rf_band_hz=band,
                           waveform_kind=wkind, provenance="mixer_noise.mixer_noise_real (5.5, frozen) re-evaluated "
                                                           "at piece midpoints")
    if not isinstance(iq, iqm.IQConfig):
        raise ValueError("iq must be an iq.IQConfig or None")
    cfg_c = dataclasses.replace(noise, additive_density_v2_hz=0.0, additive_density_q_v2_hz=None,
                                additive_band_hz=None, additive_iq_correlation=0.0, rf_feedthrough_present=False)
    cfg_a = dataclasses.replace(noise, rf_noise=None, rf_feedthrough_present=False)
    comps = ("converted", "additive", "rf_feedthrough_unmodelled")
    out = {}
    for cname, cfg in (("converted", cfg_c), ("additive", cfg_a)):
        rr = [mn.mixer_noise_iq(mixer, iq, waveform, rf_impedance_ohm, cfg, frequencies_hz=pr[:, j])
              for j in range(3)]
        rneg = mn.mixer_noise_iq(mixer, iq, waveform, rf_impedance_ohm, cfg, frequencies_hz=-mids)
        for fld in ("s_ii_v2_hz", "s_qq_v2_hz", "s_iq_v2_hz"):
            if not (_same_nan(getattr(rr[0], fld), getattr(rr[1], fld))
                    and _same_nan(getattr(rr[0], fld), getattr(rr[2], fld))):
                raise ValueError(f"integration defect: 5.5 {cname} {fld} is not constant on the derived pieces")
            neg = getattr(rneg, fld)
            if not _same_nan(np.conj(neg) if fld == "s_iq_v2_hz" else neg, getattr(rr[0], fld)):
                raise ValueError(f"integration defect: 5.5 {cname} {fld} is not conjugate-symmetric")
        out[cname] = rr[0]
    rc = out["converted"]
    zero = np.zeros(k)
    sii = {"converted": rc.s_ii_v2_hz, "additive": out["additive"].s_ii_v2_hz, "rf_feedthrough_unmodelled": feed}
    sqq = {"converted": rc.s_qq_v2_hz, "additive": out["additive"].s_qq_v2_hz, "rf_feedthrough_unmodelled": feed}
    siq = {"converted": rc.s_iq_v2_hz, "additive": out["additive"].s_iq_v2_hz,
           "rf_feedthrough_unmodelled": feed + 0j * zero}
    full = mn.mixer_noise_iq(mixer, iq, waveform, rf_impedance_ohm, noise, frequencies_hz=mids)
    if rc.converted_evaluated:
        for fld, dd in (("s_ii_v2_hz", sii), ("s_qq_v2_hz", sqq), ("s_iq_v2_hz", siq)):
            s = dd["converted"] + dd["additive"] + dd["rf_feedthrough_unmodelled"]
            ref = getattr(full, fld)
            fin = np.isfinite(s) & np.isfinite(ref)
            if not (np.array_equal(np.isnan(s), np.isnan(ref))
                    and np.allclose(s[fin], ref[fin], rtol=8 * EPS, atol=0.0)):
                raise ValueError(f"integration defect: the I/Q component decomposition does not reproduce 5.5 {fld}")
        # the UNDEFINED (NaN) set of the full 5.5 matrix must be constant on every piece (feedthrough refusal)
        for j in (1, 2):
            fj = mn.mixer_noise_iq(mixer, iq, waveform, rf_impedance_ohm, noise, frequencies_hz=pr[:, j])
            if not np.array_equal(np.isnan(fj.s_ii_v2_hz), np.isnan(sii["converted"] + sii["additive"] + feed)):
                raise ValueError("integration defect: the 5.5 I/Q UNDEFINED set is not constant on the derived pieces")
    ev = {"converted": bool(rc.converted_evaluated), "additive": True, "rf_feedthrough_unmodelled": True}
    rsn = {c: "" for c in comps}
    if not rc.converted_evaluated:
        rsn["converted"] = rc.converted_reason
    m = lambda d: _ro_map({c: _ro(np.asarray(d[c])) for c in comps})
    return IQNoiseSource(name=name, kind="stage5_iq", plane="mixer", edges_hz=_ro(edges), components=comps,
                         s_ii_v2_hz=m(sii), s_qq_v2_hz=m(sqq), s_iq_v2_hz=m(siq), evaluated=_ro_map(ev),
                         reasons=_ro_map(rsn), a=complex(full.a), b=complex(full.b), lo_frequency_hz=f0,
                         rf_band_hz=band, waveform_kind=wkind,
                         provenance="mixer_noise.mixer_noise_iq (5.5, frozen) re-evaluated at piece midpoints")


def stage5_noise_source(stage5_result, name="mixer"):
    """Noise source of a Stage5Result (real -> NoiseSource, I/Q -> IQNoiseSource). The 5.5 inputs are recovered from
    result.config (mixer, iq, waveform, noise block) and result.rf_noise (the spectrum actually used, declared or
    bridged) with R_RF = result.rf_impedance_ohm, exactly as stage5.simulate builds them; the reconstruction is
    checked by re-evaluating 5.5 at the result's own noise frequencies and bands (equality required)."""
    r = stage5_result
    for attr in ("config", "noise", "rf_noise", "rf_impedance_ohm"):
        if not hasattr(r, attr):
            raise ValueError("stage5_result must be a stage5.Stage5Result")
    if r.noise is None:
        raise ValueError("the Stage 5 result has no noise block (Stage5Config.noise / noise_from_stage4)")
    c = r.config
    noise = c.noise if c.noise is not None else mn.MixerNoiseConfig()
    if r.rf_noise is not None:
        noise = dataclasses.replace(noise, rf_noise=r.rf_noise)
    w = c.stage4.stage3.waveform
    if c.iq is None:
        chk = mn.mixer_noise_real(c.mixer, w, r.rf_impedance_ohm, noise, c.noise_frequencies_hz, c.noise_bands_hz)
        fields_ = ("psd_v2_hz", "band_variance_v2")
    else:
        chk = mn.mixer_noise_iq(c.mixer, c.iq, w, r.rf_impedance_ohm, noise, c.noise_frequencies_hz,
                                c.noise_bands_hz)
        fields_ = ("s_ii_v2_hz", "s_iq_v2_hz", "band_variance_i_v2", "band_covariance_iq_v2")
    for fld in fields_:
        if not _same_nan(getattr(chk, fld), getattr(r.noise, fld)):
            raise ValueError(f"Stage 5 noise reconstruction mismatch in {fld}")
    # scalar fields: not vacuous when the result carries no noise frequencies / bands (both default to ())
    scalars = ("converted_evaluated", "converted_reason", "voltage_conversion", "conversion_gain",
               "sum_to_difference_ratio", "rf_impedance_ohm", "if_impedance_ohm", "lo_frequency_hz", "waveform_kind",
               "rf_noise_source", "rho_split_applied") + (("a", "b") if c.iq is not None else ())
    for fld in scalars:
        x, y = getattr(chk, fld), getattr(r.noise, fld)
        same = (x == y) if isinstance(x, (str, bool, np.bool_)) else _same_nan(complex(x), complex(y))
        if not same:
            raise ValueError(f"Stage 5 noise reconstruction mismatch in {fld}")
    return mixer_noise_source(c.mixer, w, r.rf_impedance_ohm, noise, iq=c.iq, name=name)


def amplifier_source(chain, name="amplifier_e_n"):
    """White input-referred amplifier noise of the IFChain: one-sided e_n^2 [V^2/Hz] over [0, inf) at the plane
    'amplifier_input' (R6.0-15, D4.3; EXAMPLE density). Its output variance needs a strictly proper path."""
    chain = _as_chain(chain)
    e2 = float(chain.e_n_v_per_sqrt_hz) ** 2
    return NoiseSource(name=name, kind="amplifier_white", plane="amplifier_input", edges_hz=_ro([0.0, math.inf]),
                       components=("white",), levels_v2_hz=_ro_map({"white": _ro([e2])}),
                       evaluated=_ro_map({"white": True}), reasons=_ro_map({"white": ""}),
                       provenance="IFChain.e_n_v_per_sqrt_hz (one-sided, amplifier input, EXAMPLE)")


def declared_source(bands, plane="mixer", outside="undefined", name="declared"):
    """Caller-declared (EXAMPLE) piecewise-constant one-sided PSD: bands = sequence of (f1_hz, f2_hz, level_v2_hz),
    non-overlapping, 0 <= f1 < f2 < inf, level finite >= 0. outside: 'undefined' (NaN: the truncation rule applies) or
    'zero' (declared zero outside the bands). Plane 'mixer' or 'amplifier_input'."""
    if plane not in SOURCE_PLANES:
        raise ValueError(f"plane must be one of {SOURCE_PLANES}")
    if outside not in ("undefined", "zero"):
        raise ValueError("outside must be 'undefined' or 'zero'")
    rows = sorted((float(a), float(b), float(v)) for a, b, v in bands)
    if not rows:
        raise ValueError("at least one band (f1, f2, level) is required")
    gap = math.nan if outside == "undefined" else 0.0
    edges, levels = [0.0], []
    for a, b, v in rows:
        if not (math.isfinite(a) and math.isfinite(b) and 0.0 <= a < b):
            raise ValueError(f"every band needs 0 <= f1 < f2 < inf, got [{a}, {b}]")
        if not (math.isfinite(v) and v >= 0.0):
            raise ValueError(f"every level must be finite and >= 0, got {v}")
        if a < edges[-1]:
            raise ValueError("declared bands overlap")
        if a > edges[-1]:
            levels.append(gap)
            edges.append(a)
        levels.append(v)
        edges.append(b)
    levels.append(gap)
    edges.append(math.inf)
    return NoiseSource(name=name, kind="declared", plane=plane, edges_hz=_ro(edges), components=("declared",),
                       levels_v2_hz=_ro_map({"declared": _ro(levels)}), evaluated=_ro_map({"declared": True}),
                       reasons=_ro_map({"declared": ""}), provenance="caller-declared (EXAMPLE)")


# ============================================================================= output PSD
@dataclass(frozen=True)
class OutputPSD:
    """|H(f)|^2 S(f) at the chain output (one-sided, f >= 0). h2 from if_cascade.chain_response (log-domain
    magnitude) for the source plane. Total NaN where any component is undefined or NOT EVALUATED. SYNTHETIC."""
    frequencies_hz: np.ndarray
    h2: np.ndarray
    input_psd_v2_hz: np.ndarray
    output_psd_v2_hz: np.ndarray
    components: MappingProxyType
    evaluated_components: tuple
    source_name: str
    source_plane: str
    output_plane: str = "chain output (after the last section)"
    sides: str = "one-sided, f >= 0"
    excluded_sources: tuple = EXCLUDED_SOURCES
    units: MappingProxyType = UNITS
    kinds: MappingProxyType = KINDS
    conventions: MappingProxyType = CONVENTIONS
    label: str = LABEL
    scope: str = SCOPE
    validity_note: str = VALIDITY_NOTE


def _lookup(edges, levels, f):
    idx = np.clip(np.searchsorted(edges, f, side="right") - 1, 0, levels.size - 1)
    return levels[idx]


def _check_freqs(f_hz, nonneg=True):
    f = np.atleast_1d(np.asarray(f_hz, float)).ravel()
    if not np.all(np.isfinite(f)) or (nonneg and np.any(f < 0.0)):
        raise ValueError("frequencies must be finite" + (" and >= 0 (one-sided)" if nonneg else ""))
    return f


def output_psd(chain, source, f_hz) -> OutputPSD:
    """Output PSD |H(f)|^2 S(f) (one-sided V^2/Hz, chain output) of a real NoiseSource at f_hz >= 0; H is the transfer
    from source.plane to the chain output (if_cascade.chain_response)."""
    chain = _as_chain(chain)
    if not isinstance(source, NoiseSource):
        raise ValueError("source must be a NoiseSource (use iq_output_spectra for an IQNoiseSource)")
    f = _check_freqs(f_hz)
    resp = cas.chain_response(chain, f, plane=source.plane)
    h2 = np.power(10.0, resp.mag_db / 10.0)
    comps, tot_in = {}, np.zeros(f.size)
    for c in source.components:
        lv = _lookup(np.asarray(source.edges_hz), np.asarray(source.levels_v2_hz[c]), f)
        comps[c] = _ro(h2 * lv)
        tot_in = tot_in + lv
    ev = tuple(c for c in source.components if source.evaluated[c])
    return OutputPSD(frequencies_hz=_ro(f), h2=_ro(h2), input_psd_v2_hz=_ro(tot_in), output_psd_v2_hz=_ro(h2 * tot_in),
                     components=_ro_map(comps), evaluated_components=ev, source_name=source.name,
                     source_plane=source.plane)


# ============================================================================= output variance
@dataclass(frozen=True)
class OutputVariance:
    """Time-averaged output variance per (source:component) and total, at the chain output. SYNTHETIC.
    status per row: 'complete' | 'complete (undefined share <= eps ignored)' | 'truncated-input' (labelled) |
    'NOT EVALUATED: <reason>'. total_variance_v2 is NaN when any row is NOT EVALUATED; evaluated_variance_v2 sums
    the evaluated rows only (and says so in total_note). error_v2 ESTIMATED. Sources added in power (independence,
    PROJECT ASSUMPTION). converged[i]: every quadrature of row i converged (True for a NOT EVALUATED row, which carries
    no computation; see status); all_converged over the evaluated rows. Steady-state values (VALIDITY_NOTE)."""
    names: tuple
    variance_v2: np.ndarray
    error_v2: np.ndarray
    status: tuple
    methods: tuple
    truncation_fraction: np.ndarray
    source_planes: tuple
    closed_form_v2: np.ndarray
    closed_form_name: tuple
    total_variance_v2: float
    evaluated_variance_v2: float
    total_error_v2: float
    complete: bool
    total_note: str
    band_hz: tuple
    eps: float
    converged: np.ndarray
    all_converged: bool
    output_plane: str = "chain output (after the last section)"
    sides: str = "one-sided: variance = integral over f >= 0 of |H|^2 S+ (R6.0-12)"
    independence: str = CONVENTIONS["independence"]
    excluded_sources: tuple = EXCLUDED_SOURCES
    units: MappingProxyType = UNITS
    kinds: MappingProxyType = KINDS
    conventions: MappingProxyType = CONVENTIONS
    label: str = LABEL
    scope: str = SCOPE
    validity_note: str = VALIDITY_NOTE


def _check_eps(eps):
    e = float(eps)
    if not (math.isfinite(e) and 0.0 <= e < 1.0):
        raise ValueError(f"eps must lie in [0, 1), got {eps!r}")
    return e


def _pieces(edges, band):
    lo, hi = band
    out = []
    for i in range(edges.size - 1):
        a, b = max(edges[i], lo), min(edges[i + 1], hi)
        if b > a:
            out.append((i, a, b))
    return out


def _component(path, edges, levels, band, eps, truncation, method, rtol, label):
    """(variance, error, status, method set, share, converged) of one component (one-sided levels). The share of an
    undefined piece is NOT defined (treated as 1, refused or labelled) when the reference integral of |H|^2 over the
    range is infinite (path not strictly proper over [f, inf)): a finite undefined piece passing at full gain is
    never 'negligible' against an infinite reference."""
    pcs = _pieces(edges, band)
    var = err = 0.0
    und = 0.0
    used = set()
    all_conv = True
    for i, a, b in pcs:
        lv = float(levels[i])
        if lv == 0.0:
            continue
        v, e, m, conv = _J(path, a, b, method, rtol)
        used.add(m if conv else m + " (not converged)")
        all_conv = all_conv and bool(conv)
        if math.isnan(lv):
            und += v
            continue
        if math.isinf(v):
            raise ValueError(f"{label}: infinite output variance: a white input over [{a:g}, inf) Hz through a path "
                             "that is not strictly proper (no low-pass section after the plane); add a low-pass "
                             "section or restrict to an observation band")
        var += lv * v
        err += lv * e
    if und == 0.0:
        return var, err, "complete", used, 0.0, all_conv
    tot, _e, _m, tconv = _J(path, band[0], band[1], method, rtol)
    all_conv = all_conv and bool(tconv)
    inf_ref = math.isinf(tot)
    share = 1.0 if (math.isinf(und) or inf_ref) else (und / tot if tot > 0.0 else 1.0)
    if share <= eps:
        return var, err, "complete (undefined share <= eps ignored)", used, share, all_conv
    if truncation == "label":
        return var, err, "truncated-input", used, share, all_conv
    extra = (" (the reference integral of |H|^2 over the range is infinite: the share is undefined and treated as 1)"
             if inf_ref and not math.isinf(und) else "")
    raise ValueError(f"{label}: the input PSD is UNDEFINED on pieces carrying a share {share:.3e} > eps = {eps:.3e} "
                     "of integral |H|^2 (beyond the declared band or refused by 5.5): refused (R6.0-12)" + extra
                     + "; restrict the band, extend the declared input band, or use truncation='label'")


def _white_closed_form(chain, plane, level):
    secs = cas.sections(chain, plane)
    if len(secs) == 1 and secs[0][1].kind == "lowpass" and secs[0][1].family in ("rc", "butterworth"):
        f = secs[0][1]
        bn, nm = _closed_form(None, chain, plane)
        return level * float(chain.gain_v) ** 2 * float(f.h0_lowpass) ** 2 * bn, \
            "sigma^2 = e^2 G_v^2 |H(0)|^2 B_n (" + nm + ")"
    return math.nan, ""


def output_variance(chain, sources, *, band_hz=None, eps=DEFAULT_EPS, truncation="refuse", method="auto",
                    rtol=DEFAULT_RTOL) -> OutputVariance:
    """Time-averaged output variance (V^2, chain output) of one or several independent real NoiseSources, per
    component and total: sum over pieces of level x integral_piece |H|^2 df (one-sided), H from each source's plane.
    band_hz = (f1, f2): restrict to an output observation band (default [0, inf)). Undefined pieces: R6.0-12 rule
    (refuse, or truncation='label'). White over [0, inf): Lyapunov; RC / Butterworth closed forms reported."""
    chain = _as_chain(chain)
    if isinstance(sources, (NoiseSource, IQNoiseSource)):
        sources = (sources,)
    sources = tuple(sources)
    if not sources or not all(isinstance(s, NoiseSource) for s in sources):
        raise ValueError("sources must be NoiseSource objects (use iq_output_covariance for an IQNoiseSource)")
    if len({s.name for s in sources}) != len(sources):
        raise ValueError("sources must have distinct names")
    if truncation not in TRUNCATION_POLICIES:
        raise ValueError(f"truncation must be one of {TRUNCATION_POLICIES}")
    _check_method(method)
    rtol = _check_rtol(rtol)
    eps = _check_eps(eps)
    band = (0.0, math.inf) if band_hz is None else _check_band(*band_hz)
    paths = {}
    names, var, err, st, meth, share, planes, cf, cfn, cvg = [], [], [], [], [], [], [], [], [], []
    for s in sources:
        path = paths.setdefault(s.plane, _Path(chain, s.plane))
        for c in s.components:
            label = f"{s.name}:{c}"
            names.append(label)
            planes.append(s.plane)
            lv = np.asarray(s.levels_v2_hz[c], float)
            if not s.evaluated[c]:
                var.append(math.nan), err.append(math.nan), share.append(math.nan)
                st.append("NOT EVALUATED: " + s.reasons[c]), meth.append("none")
                cf.append(math.nan), cfn.append(""), cvg.append(True)
                continue
            v, e, status, used, sh, conv = _component(path, np.asarray(s.edges_hz), lv, band, eps, truncation,
                                                      method, rtol, label)
            var.append(v), err.append(e), st.append(status), meth.append(",".join(sorted(used)) or "none")
            share.append(sh), cvg.append(bool(conv))
            if s.kind == "amplifier_white" and band == (0.0, math.inf):
                x, nm = _white_closed_form(chain, s.plane, float(lv[0]))
            else:
                x, nm = math.nan, ""
            cf.append(x), cfn.append(nm)
    var_a = np.array(var, float)
    ok = np.array([not x.startswith("NOT EVALUATED") for x in st])
    ev_sum = float(np.sum(var_a[ok]))
    complete = bool(ok.all() and all(x != "truncated-input" for x in st))
    total = ev_sum if ok.all() else math.nan
    missing = [n for n, o in zip(names, ok) if not o]
    trunc = [n for n, x in zip(names, st) if x == "truncated-input"]
    note = "all rows evaluated and complete" if complete else (
        "evaluated rows only" + (f"; NOT EVALUATED: {', '.join(missing)}" if missing else "")
        + (f"; truncated-input (labelled, lower than the full-input value): {', '.join(trunc)}" if trunc else ""))
    nconv = [n for n, x in zip(names, cvg) if not x]
    if nconv:
        note += f"; quadrature NOT CONVERGED (value with ESTIMATED error only): {', '.join(nconv)}"
    return OutputVariance(names=tuple(names), variance_v2=_ro(var_a), error_v2=_ro(np.array(err, float)),
                          status=tuple(st), methods=tuple(meth), truncation_fraction=_ro(np.array(share, float)),
                          source_planes=tuple(planes), closed_form_v2=_ro(np.array(cf, float)),
                          closed_form_name=tuple(cfn), total_variance_v2=total, evaluated_variance_v2=ev_sum,
                          total_error_v2=float(np.nansum(np.array(err, float)[ok])), complete=complete,
                          total_note=note, band_hz=band, eps=eps, converged=_ro(np.array(cvg, bool)),
                          all_converged=bool(all(cvg)))


# ============================================================================= WSS deviation bound (CW)
@dataclass(frozen=True)
class WSSDeviation:
    """CW LO stationarity after the chain (D4.2, R6.0-13): |var_inst(t) - var_avg| <= 2 sigma_d,out sigma_s,out +
    sigma_s,out^2. sigma_s_out_upper_v: CERTIFIED analytic upper enclosure of the filtered sum-region (~2 f0) std;
    deviation_bound_v2 uses sigma_d,out = sqrt(computed difference-region variance + its ESTIMATED error), so it is
    the bound formula evaluated with an ESTIMATED input (kind 'estimate', not certified);
    deviation_bound_certified_v2 uses the crude CERTIFIED sigma_d,out <= sqrt(max|H|^2_upper x unfiltered difference
    variance). Additive and amplifier noise (independent of the RF noise) do not enter the deviation. HYPOTHESIS
    (`hypotheses`): no RF-noise feedthrough; a declared feedthrough (5.5 record 5.3, level UNKNOWN) adds up to
    2 sigma_u (sigma_d + sigma_s) and is refused unless its R6.0-12 share of integral |H|^2 is <= eps; then
    feedthrough_share is reported and both bounds are CONDITIONAL on that contribution being negligible. SYNTHETIC."""
    lo_frequency_hz: float
    half_band_hz: float
    condition_met: bool
    sigma_d_out_v: float
    sigma_s_out_v: float
    sigma_s_out_upper_v: float
    sum_variance_upper_log10_v2: float
    deviation_bound_v2: float
    deviation_bound_certified_v2: float
    time_averaged_converted_variance_v2: float
    relative_deviation_bound: float
    statement: str
    feedthrough_declared: bool
    feedthrough_share: float
    eps: float
    hypotheses: str
    sides: str = "one-sided real channel (R6.0-12)"
    excluded_sources: tuple = EXCLUDED_SOURCES
    units: MappingProxyType = UNITS
    kinds: MappingProxyType = KINDS
    conventions: MappingProxyType = CONVENTIONS
    label: str = LABEL
    scope: str = SCOPE
    validity_note: str = VALIDITY_NOTE


def _band_upper_ln(path, f1, f2, nsub=WSS_SUBDIVISIONS):
    """CERTIFIED: ln of an upper bound of integral_{f1}^{f2} |H|^2 df (finite band), zero-order factor bounds on nsub
    uniform subintervals (notes E6)."""
    x = np.linspace(f1, f2, nsub + 1)
    wa, wb = TWO_PI * x[:-1], TWO_PI * x[1:]
    U, mag = _u0_bound(path, wa, wb)
    U = U + 64.0 * EPS * (1.0 + mag)
    t = U + np.log(np.diff(x))
    m = float(np.max(t))
    return m + math.log(float(np.sum(np.exp(t - m)))) + 1e-12


def wss_deviation_bound(chain, source, *, eps=DEFAULT_EPS, rtol=DEFAULT_RTOL) -> WSSDeviation:
    """Deviation of the instantaneous output variance from its time average over the LO cycle for a CW LO and a WSS
    RF noise band (D4.2, R6.0-13). Requires a real 5.5 source (stage5_real) with the converted noise evaluated and
    the WSS condition W = max(f_b - f0, f0 - f_a) < f0 (refused otherwise). DERIVED (notes E8): with d / s the
    difference / sum-region parts of the converted noise, the cross term E[y_d y_s](t) oscillates at 2 f0 with a
    constant complex amplitude (jointly WSS envelopes), so its time average vanishes; W < f0 makes the 5.5 split at
    f0 (converted_difference / converted_sum) coincide with this d / s decomposition; |E[y_d y_s](t)| <= sigma_d
    sigma_s (Cauchy-Schwarz) and 0 <= E[y_s^2](t) <= sigma_s^2.
    HYPOTHESIS: no RF-noise feedthrough. The feedthrough output y_u is driven by the SAME RF noise, so E[y_u y_d] and
    E[y_u y_s] oscillate at f0 and add up to 2 sigma_u (sigma_d + sigma_s), sigma_u UNKNOWN (5.5 record 5.3). A
    declared feedthrough whose R6.0-12 share of integral_0^inf |H|^2 exceeds eps is REFUSED; a share <= eps is
    reported (feedthrough_share) and the result is stated as conditional on its contribution being negligible."""
    chain = _as_chain(chain)
    if not isinstance(source, NoiseSource) or source.kind != "stage5_real":
        raise ValueError("source must be a real Stage 5 NoiseSource (stage5_noise_source / mixer_noise_source)")
    if not math.isfinite(source.lo_frequency_hz):
        raise ValueError("the WSS deviation bound is defined for a CW LO only (swept LO: converted RF noise NOT "
                         "EVALUATED, OQ-5.5-1)")
    if not source.evaluated["converted_difference"]:
        raise ValueError("converted RF noise NOT EVALUATED: " + source.reasons["converted_difference"])
    rtol = _check_rtol(rtol)
    eps = _check_eps(eps)
    f0 = source.lo_frequency_hz
    if source.rf_band_hz is None:
        W = 0.0
    else:
        fa, fb = source.rf_band_hz
        W = max(fb - f0, f0 - fa)
    if not W < f0:
        raise ValueError(f"WSS condition violated: RF noise half-band W = {W:g} Hz >= f0 = {f0:g} Hz (R6.0-13); the "
                         "difference and sum regions overlap and the time-averaged cross term need not vanish")
    path = _Path(chain, "mixer")
    edges = np.asarray(source.edges_hz)
    # RF-noise feedthrough (5.5 record 5.3): R6.0-12 share rule, refusal above eps (review R6.4a-01)
    lf = np.asarray(source.levels_v2_hz["rf_feedthrough_unmodelled"], float) \
        if "rf_feedthrough_unmodelled" in source.components else np.zeros(edges.size - 1)
    feed_declared = bool(np.isnan(lf).any())
    fshare = 0.0
    if feed_declared:
        _v, _e, _st, _u, fshare, _c = _component(path, edges, lf, (0.0, math.inf), eps, "label", "auto", rtol,
                                                 "rf_feedthrough_unmodelled")
        if fshare > eps:
            raise ValueError(f"RF-noise feedthrough declared (5.5 record 5.3): its UNDEFINED band carries a share "
                             f"{fshare:.3e} > eps = {eps:.3e} of integral |H|^2 (R6.0-12); the feedthrough output is "
                             "correlated with the converted noise and adds up to 2 sigma_u (sigma_d + sigma_s) to "
                             "|var_inst - var_avg| with sigma_u UNKNOWN: the R6.0-13 bound is refused")
    ld = np.asarray(source.levels_v2_hz["converted_difference"])
    ls = np.asarray(source.levels_v2_hz["converted_sum"])
    vd, ed, _s, _u, _sh, _c1 = _component(path, edges, ld, (0.0, math.inf), 0.0, "refuse", "auto", rtol,
                                          "converted_difference")
    vs, es, _s2, _u2, _sh2, _c2 = _component(path, edges, ls, (0.0, math.inf), 0.0, "refuse", "auto", rtol,
                                             "converted_sum")
    lns = -math.inf
    unf_d = 0.0
    for i in range(edges.size - 1):
        a, b = edges[i], edges[i + 1]
        if ls[i] > 0.0:
            if math.isinf(b):
                raise ValueError("integration defect: an unbounded sum-region piece")
            t = math.log(ls[i]) + _band_upper_ln(path, a, b)
            lns = float(np.logaddexp(lns, t))
        if ld[i] > 0.0:
            unf_d += ld[i] * (b - a)
    s_up2 = math.exp(lns) if math.isfinite(lns) else 0.0
    s_up = math.sqrt(s_up2)
    sd = math.sqrt(vd + ed)
    mx = _h2_max(path, RTOL_MAX_SEARCH)
    sd_cert = math.sqrt(math.exp(mx["ln_upper"]) * unf_d)
    bound = 2.0 * sd * s_up + s_up2
    bound_c = 2.0 * sd_cert * s_up + s_up2
    avg = vd + vs
    hyp = "no RF-noise feedthrough (5.5 record 5.3)"
    if feed_declared:
        hyp = (f"RF-noise feedthrough DECLARED: its share {fshare:.3e} <= eps = {eps:.3e} of integral |H|^2 "
               "(R6.0-12) is ignored; its contribution 2 sigma_u (sigma_d + sigma_s) (sigma_u UNKNOWN) is NOT "
               "included, so both bounds are CONDITIONAL on it being negligible")
    stmt = ("D4.2 / R6.0-13 (CW LO, WSS RF band, W < f0): |var_inst(t) - var_avg| <= 2 sigma_d,out sigma_s,out + "
            "sigma_s,out^2, DERIVED; sigma_s,out CERTIFIED analytic enclosure of the filtered sum region; "
            "deviation_bound_v2 uses the computed sigma_d,out (ESTIMATED error added; an estimate, not certified); "
            "deviation_bound_certified_v2 uses a crude certified sigma_d,out. Hypothesis: " + hyp)
    return WSSDeviation(lo_frequency_hz=f0, half_band_hz=W, condition_met=True, sigma_d_out_v=sd,
                        sigma_s_out_v=math.sqrt(max(vs, 0.0)), sigma_s_out_upper_v=s_up,
                        sum_variance_upper_log10_v2=lns / math.log(10.0) if math.isfinite(lns) else -math.inf,
                        deviation_bound_v2=bound, deviation_bound_certified_v2=bound_c,
                        time_averaged_converted_variance_v2=avg,
                        relative_deviation_bound=bound / avg if avg > 0.0 else math.inf, statement=stmt,
                        feedthrough_declared=feed_declared, feedthrough_share=float(fshare), eps=eps, hypotheses=hyp)


# ============================================================================= I/Q
@dataclass(frozen=True)
class IQOutputSpectra:
    """Filtered two-sided I/Q spectral matrix at f (any sign): S_II,out = |H_I|^2 S_II, S_QQ,out = |H_Q|^2 S_QQ,
    S_IQ,out = H_I H_Q* S_IQ (R6.0-12). Totals (NaN where undefined or NOT EVALUATED). SYNTHETIC."""
    frequencies_hz: np.ndarray
    s_ii_v2_hz: np.ndarray
    s_qq_v2_hz: np.ndarray
    s_iq_v2_hz: np.ndarray
    source_name: str
    source_plane: str = "mixer"
    output_plane: str = "chain outputs (I and Q branches)"
    sides: str = "two-sided, f in R; S_xy = FT of E[x(t+tau) y(t)]"
    excluded_sources: tuple = EXCLUDED_SOURCES
    units: MappingProxyType = UNITS
    kinds: MappingProxyType = KINDS
    conventions: MappingProxyType = CONVENTIONS
    label: str = LABEL
    scope: str = SCOPE
    validity_note: str = VALIDITY_NOTE


def _iq_levels(source, f):
    """Two-sided levels at f (any sign) by S(-f) = conj S(f)."""
    e = np.asarray(source.edges_hz)
    fa = np.abs(f)
    sii = sum(_lookup(e, np.asarray(source.s_ii_v2_hz[c]), fa) for c in source.components)
    sqq = sum(_lookup(e, np.asarray(source.s_qq_v2_hz[c]), fa) for c in source.components)
    siq = sum(_lookup(e, np.asarray(source.s_iq_v2_hz[c]), fa) for c in source.components)
    siq = np.where(f < 0.0, np.conj(siq), siq)
    return sii, sqq, siq


def iq_output_spectra(chain_i, chain_q, source, f_hz) -> IQOutputSpectra:
    """Filtered two-sided I/Q spectral matrix at f_hz (any sign) for an IQNoiseSource; H(-f) = conj H(f)."""
    ci, cq = _as_chain(chain_i), _as_chain(chain_q)
    if not isinstance(source, IQNoiseSource):
        raise ValueError("source must be an IQNoiseSource (stage5_noise_source of an I/Q Stage 5 result)")
    f = _check_freqs(f_hz, nonneg=False)
    fa = np.abs(f)
    hi = cas.chain_response(ci, fa, plane="mixer").h
    hq = cas.chain_response(cq, fa, plane="mixer").h
    hi = np.where(f < 0.0, np.conj(hi), hi)
    hq = np.where(f < 0.0, np.conj(hq), hq)
    sii, sqq, siq = _iq_levels(source, f)
    return IQOutputSpectra(frequencies_hz=_ro(f), s_ii_v2_hz=_ro(np.abs(hi) ** 2 * sii),
                           s_qq_v2_hz=_ro(np.abs(hq) ** 2 * sqq), s_iq_v2_hz=_ro(hi * np.conj(hq) * siq),
                           source_name=source.name)


@dataclass(frozen=True)
class IQOutputCovariance:
    """Zero-lag covariance matrix of (I', Q') at the chain outputs from the 5.5 I/Q statistics: var_I' =
    2 integral_0^inf |H_I|^2 S_II, var_Q' = 2 integral_0^inf |H_Q|^2 S_QQ, cov = 2 Re integral_0^inf H_I H_Q* S_IQ
    (two-sided levels; R6.0-12). Per component and total (NaN when a component is NOT EVALUATED). SYNTHETIC.
    SCOPE OF THE TOTALS (review R6.4a-02): total_* and matrix_v2 contain ONLY the 5.5 mixer components listed in
    included_sources; the amplifier e_n of the I and Q chains (R6.0-15) and declared sources are NOT included
    (not_included states how to add them). converged per row / all_converged as in OutputVariance."""
    names: tuple
    variance_i_v2: np.ndarray
    variance_q_v2: np.ndarray
    covariance_v2: np.ndarray
    error_i_v2: np.ndarray
    error_q_v2: np.ndarray
    error_cov_v2: np.ndarray
    status: tuple
    truncation_fraction: np.ndarray
    total_variance_i_v2: float
    total_variance_q_v2: float
    total_covariance_v2: float
    total_correlation: float
    matrix_v2: np.ndarray
    evaluated_variance_i_v2: float
    evaluated_variance_q_v2: float
    evaluated_covariance_v2: float
    complete: bool
    total_note: str
    identical_chains: bool
    band_hz: tuple
    eps: float
    converged: np.ndarray
    all_converged: bool
    included_sources: tuple
    not_included: str
    sides: str = "two-sided spectral matrix; zero-lag covariance = integral over R = 2 Re integral_0^inf"
    independence: str = CONVENTIONS["independence"]
    excluded_sources: tuple = EXCLUDED_SOURCES
    units: MappingProxyType = UNITS
    kinds: MappingProxyType = KINDS
    conventions: MappingProxyType = CONVENTIONS
    label: str = LABEL
    scope: str = SCOPE
    validity_note: str = VALIDITY_NOTE


def _K(p1, p2, a, b, method, rtol):
    """integral_a^b H1 conj(H2) df (finite band; complex)."""
    key = ("K", id(p2), a, b, method, rtol)
    if key in p1._cache:
        return p1._cache[key]
    if p1.poles.size == 0 and p2.poles.size == 0:
        out = (complex(p1.g * p2.g * (b - a)), 0.0, True)
    else:
        out = None
        if method in ("auto", "residue"):
            rr = _residue_integral(p1, p2, a, b)
            if rr is None and method == "residue":
                raise ValueError("partial-fraction formula unavailable: (nearly) repeated poles")
            if rr is not None and (method == "residue" or rr[1] <= rtol * abs(rr[0])):
                out = (rr[0], rr[1], True)
        if out is None:
            v, e, c = _quad_integral(p1, p2, a, b, rtol)
            out = (complex(v), float(e), bool(c))
    p1._cache[key] = out
    return out


def iq_output_covariance(chain_i, chain_q, source, *, band_hz=None, eps=DEFAULT_EPS, truncation="refuse",
                         method="auto", rtol=DEFAULT_RTOL) -> IQOutputCovariance:
    """Covariance matrix [[var_I', cov], [cov, var_Q']] of the filtered I/Q pair (I' = h_I * I, Q' = h_Q * Q, both
    from the mixer plane) from an IQNoiseSource. band_hz restricts to |f| in [f1, f2]. Undefined pieces: R6.0-12
    rule per branch (the covariance takes the worse status). Identical chains: H_I H_Q* = |H|^2 (real)."""
    ci, cq = _as_chain(chain_i), _as_chain(chain_q)
    if not isinstance(source, IQNoiseSource):
        raise ValueError("source must be an IQNoiseSource")
    if truncation not in TRUNCATION_POLICIES:
        raise ValueError(f"truncation must be one of {TRUNCATION_POLICIES}")
    _check_method(method)
    rtol = _check_rtol(rtol)
    eps = _check_eps(eps)
    band = (0.0, math.inf) if band_hz is None else _check_band(*band_hz)
    pi, pq = _Path(ci, "mixer"), _Path(cq, "mixer")
    same = pi.same_as(pq)
    if same:
        pq = pi
    edges = np.asarray(source.edges_hz)
    rows = {k: [] for k in ("vi", "vq", "cv", "ei", "eq", "ec", "st", "sh", "cg")}
    for c in source.components:
        label = f"{source.name}:{c}"
        if not source.evaluated[c]:
            for k in ("vi", "vq", "cv", "ei", "eq", "ec", "sh"):
                rows[k].append(math.nan)
            rows["st"].append("NOT EVALUATED: " + source.reasons[c])
            rows["cg"].append(True)
            continue
        sii = 2.0 * np.asarray(source.s_ii_v2_hz[c], float)        # one-sided equivalents of the two-sided levels
        sqq = 2.0 * np.asarray(source.s_qq_v2_hz[c], float)
        siq = np.asarray(source.s_iq_v2_hz[c], complex)
        vi, ei, sti, _u, shi, cgi = _component(pi, edges, sii, band, eps, truncation, method, rtol, label + " (I)")
        vq, eq, stq, _u, shq, cgq = _component(pq, edges, sqq, band, eps, truncation, method, rtol, label + " (Q)")
        cv = ec = 0.0
        cgc = True
        for i, a, b in _pieces(edges, band):
            lv = siq[i]
            if lv == 0 or np.isnan(lv.real) or np.isnan(lv.imag):
                continue
            if math.isinf(b):
                raise ValueError(f"{label}: unbounded I/Q cross piece with a nonzero level (integration defect)")
            if same:
                v, e, _m, kc = _J(pi, a, b, method, rtol)
                K, eK = complex(v), e
            else:
                K, eK, kc = _K(pi, pq, a, b, method, rtol)
            cgc = cgc and bool(kc)
            cv += 2.0 * (lv * K).real
            ec += 2.0 * abs(lv) * eK
        order = ["complete", "complete (undefined share <= eps ignored)", "truncated-input"]
        st = order[max(order.index(sti), order.index(stq))]          # the worse branch status
        for k, x in (("vi", vi), ("vq", vq), ("cv", cv), ("ei", ei), ("eq", eq), ("ec", ec), ("st", st),
                     ("sh", max(shi, shq)), ("cg", bool(cgi and cgq and cgc))):
            rows[k].append(x)
    ok = np.array([not s.startswith("NOT EVALUATED") for s in rows["st"]])
    arr = {k: np.array(rows[k], float) for k in ("vi", "vq", "cv", "ei", "eq", "ec", "sh")}
    evi, evq, evc = (float(np.sum(arr[k][ok])) for k in ("vi", "vq", "cv"))
    if ok.all():
        ti, tq, tc = evi, evq, evc
    else:
        ti = tq = tc = math.nan
    corr = tc / math.sqrt(ti * tq) if (ok.all() and ti > 0.0 and tq > 0.0) else math.nan
    complete = bool(ok.all() and all(s != "truncated-input" for s in rows["st"]))
    names = tuple(f"{source.name}:{c}" for c in source.components)
    missing = [n for n, o in zip(names, ok) if not o]
    note = "all rows evaluated and complete" if complete else (
        "evaluated rows only" + (f"; NOT EVALUATED: {', '.join(missing)}" if missing else "")
        + ("; truncated-input rows present (labelled)" if any(s == "truncated-input" for s in rows["st"]) else ""))
    nconv = [n for n, x in zip(names, rows["cg"]) if not x]
    if nconv:
        note += f"; quadrature NOT CONVERGED (value with ESTIMATED error only): {', '.join(nconv)}"
    not_inc = ("NOT included in total_* / matrix_v2: the amplifier input-referred noise e_n of the I and Q chains "
               "(R6.0-15) and any declared source. To add the amplifier noise (6.6): per branch x in {I, Q}, "
               "output_variance(chain_x, amplifier_source(chain_x)).total_variance_v2 added to the DIAGONAL only "
               "(independent branch amplifiers and independence from the mixer noise: PROJECT ASSUMPTION, zero "
               "cross term)")
    note = ("5.5 mixer noise components only (" + ", ".join(names) + "): " + note + ". " + not_inc)
    return IQOutputCovariance(
        names=names, variance_i_v2=_ro(arr["vi"]), variance_q_v2=_ro(arr["vq"]), covariance_v2=_ro(arr["cv"]),
        error_i_v2=_ro(arr["ei"]), error_q_v2=_ro(arr["eq"]), error_cov_v2=_ro(arr["ec"]), status=tuple(rows["st"]),
        truncation_fraction=_ro(arr["sh"]), total_variance_i_v2=ti, total_variance_q_v2=tq, total_covariance_v2=tc,
        total_correlation=corr, matrix_v2=_ro(np.array([[ti, tc], [tc, tq]])), evaluated_variance_i_v2=evi,
        evaluated_variance_q_v2=evq, evaluated_covariance_v2=evc, complete=complete, total_note=note,
        identical_chains=same, band_hz=band, eps=eps, converged=_ro(np.array(rows["cg"], bool)),
        all_converged=bool(all(rows["cg"])), included_sources=names, not_included=not_inc)


__all__ = ["BandIntegral", "ChainNoiseBandwidth", "NoiseSource", "IQNoiseSource", "OutputPSD", "OutputVariance",
           "WSSDeviation", "IQOutputSpectra", "IQOutputCovariance", "band_integral", "chain_noise_bandwidth",
           "mixer_noise_source", "stage5_noise_source", "amplifier_source", "declared_source", "output_psd",
           "output_variance", "wss_deviation_bound", "iq_output_spectra", "iq_output_covariance",
           "EXCLUDED_SOURCES", "FLICKER_NOTE", "STEADY_STATE_NOTE", "VALIDITY_NOTE", "CONVENTIONS", "UNITS", "KINDS",
           "LABEL"]
