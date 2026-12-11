"""Stage 6 - IF and filtering, increment 6.3: I/Q filtering, AC coupling (DC block), IF cascades, initial states and
transients. SYNTHETIC.

Plan: docs/reviews/6.0_stage6_plan.md D3.1-D3.3 with the binding addendum section 11 (R6.0-03, R6.0-05, R6.0-11,
R6.0-15) and the researcher decisions of section 12 (D-5: AC coupling and its distortion of CW respiration-like
signals belong to 6.3; D-9: default initial state "rest" with a warm-up indicator). Implementation record:
build_stage6/6.3/IMPLEMENTATION_NOTES.md (equations, status of every bound, tests and their oracles).

WHAT IT DOES.
* `propagate_chain`: propagates caller samples through an `if_cascade.IFChain` (mixer -> [HPF] -> G_v -> [LPF] ->
  post sections, R6.0-15) on ANY sample spacing, with the ONE series realization `if_cascade.combined_state_space`
  (no other realization is built). Exact first-order-hold (FOH) discretization per cell by one block matrix
  exponential (Van Loan); y_k = C x_k + D u_k. Initial states "rest" (default, D-9; warm_up indicator from the
  DERIVED tail bound: Theta_bar closed forms inside PROVEN inequalities on the 6.2a CERTIFIED per-section norms),
  "explicit" (caller state, optional state-error bound) and "periodic"
  (x0 = Phi_T x0 + r_T solved exactly for a periodic record). Masks: a NaN / uncertain input sample is masked at the
  output (masked stays masked, never interpolated); declared boundaries (kinks or jumps of the input) and declared
  gap intervals are handled by split cells (one-sided holds + a zero part) whose contribution is bounded.
  Bound fields (kind `bound`): FOH interpolation, gap / hold parts, undefined parts, input sample errors, initial
  state; roundoff is an ESTIMATE.
* `filter_iq`: filters the two PHYSICAL branch voltages of a Stage 5 quadrature-mixer result (signal.i_difference_v
  + gamma and signal.q_difference_v + kappa: the difference region including the configured offsets) with two
  chains; `complex_difference_v` is a representation and is NOT filtered (R6.0-03). Declared input bounds are
  DERIVED from the 6.2a configuration closed forms (`if_chain.constituents`, `if_chain.transition_set`); stationary
  targets, sawtooth or CW only (moving targets, triangle and SFCW are refused: 6.2b / 6.6). Returns the filtered
  pair with its bounds and masks plus the steady-state composed prediction per target (desired, image, image ratio)
  and the DC prediction (R6.0-11).
* `iq_line_response`, `image_ratio`: the composed I/Q formula (R6.0-11, re-derived in the implementation notes and
  consistent with fmcwsim/iq.py's z = a z0 + b conj(z0) + c):
      desired = (1/2) A [a (H_I + H_Q) + conj(b) (H_I - H_Q)]          (line at +f, A = complex amplitude of z0)
      image   = (1/2) conj(A) [conj(a) conj(H_I - H_Q) + b conj(H_I + H_Q)]   (line at -f)
      DC      = H_I(0) gamma + j H_Q(0) kappa
  with H_X evaluated at the SIGNED line frequency f (H(-f) = conj H(f) for a real filter). Identical chains keep
  the 5.2 coefficients (image ratio |b|^2/|a|^2); mismatched chains add a frequency-dependent image that combines
  with the mixer image as an AMPLITUDE (interference), not as a power.
* AC coupling / DC block predictions: `dc_residual` (H(0) = 0 with an HPF), `first_order_settling` (tau = 1/(2 pi
  f_c), 10 % at tau ln 10 = 2.303 tau and 1 % at tau ln 100 = 4.605 tau; Boric-Lubecke 2.3 tau / 4.6 tau),
  `chain_step_response` (exact closed form D + C A^-1 (e^{At} - I) B of the cascade), `step_settling` (descriptive),
  `cw_respiration_prediction` (Jacobi-Anger line spectrum of a sinusoidal-displacement CW baseband and the
  per-harmonic amplitude / phase change |H(n f_r)|, arg H(n f_r) of a chain, with a rigorous truncation bound),
  `stc_prediction` (D3.3 R^4 high-pass shaping EXAMPLE, optional).

R5.4-01 stays OPEN: a DC block removes the DC of leakage, self-mixing and offsets whatever its cause; it does not
identify the cause. R6.0-25 (filter phase / group delay offset not separable from the delay without calibration) is
not addressed. The cascade noise bandwidth is NOT computed here (6.4a).

CONVENTIONS. Time s, frequency Hz (signed for complex lines), angular frequency rad/s, voltages V (instantaneous,
peak), state: coordinates of `combined_state_space(chain, "mixer")` (6.1 section realizations in series, G_v after the
HPF; not volts in general). Input plane: the mixer IF port (Stage 5 node); output plane: the chain output
(open-circuit voltage, ideal cascade, PROJECT ASSUMPTION D-3). The filter adds no shift to the time axis.

CERTIFIED / DERIVED / ESTIMATED. Per section, h1_upper >= ||h_sp||_1 and hsup_upper >= sup|h_sp| are the 6.2a
certified enclosures (`if_chain.modes`, section 5.1 of the 6.2a spec, each x (1 + 1e-9)); every chain norm below is a
PROVEN inequality (Young / total variation of convolutions of finite measures) applied to them. The tail bound uses
the closed form Theta_bar of each section (DERIVED in 6.2a, not one of the certified enclosures). Floating-point
evaluation of the bound formulas and of the matrix exponentials is not enclosed (no interval arithmetic), exactly as
in 6.2a. Declared input quantities are ASSUMED statements of the caller (propagate_chain) or DERIVED configuration
closed forms (filter_iq). Every value is SYNTHETIC; laboratory filters, gains and offsets are UNKNOWN.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations
from types import MappingProxyType

import numpy as np
from scipy.linalg import expm as _expm
from scipy.special import jv as _jv

from . import if_cascade as _cc
from . import if_chain as _ic
from . import if_filter as _f
from . import waveform as _wf

LABEL = "SYNTHETIC"
EPS = float(np.finfo(np.float64).eps)
TWO_PI = 2.0 * math.pi
INITIAL_STATES = ("rest", "explicit", "periodic")
CELL_REGULAR, CELL_SPLIT, CELL_BRIDGE, CELL_ZERO_UNDEFINED = 0, 1, 2, 3
CELL_NAMES = ("regular", "split", "bridge", "zero_undefined")
PERIOD_GRID_ULPS = 8.0            # |t_m - t_0 - T| <= 8 eps max(|t_0|, |t_m|, T): grid alignment of a periodic record

SCOPE = ("deterministic propagation of caller samples through one IF chain of the Stage 6 topology (R6.0-15) with "
         "bounds; I/Q filtering of a Stage 5 quadrature result (difference region, stationary targets, sawtooth or "
         "CW); composed I/Q image prediction; DC-block / AC-coupling predictions; CW respiration line-spectrum "
         "prediction; STC example. No noise (6.4a/6.4b), no sampling or anti-alias analysis (6.5), no moving "
         "targets, triangle or SFCW in filter_iq (6.2b / 6.6), no cascade noise bandwidth (6.4a), no laboratory "
         "filter (UNKNOWN)")

UNITS = MappingProxyType({
    "t_s": "s", "output_v": "V", "input_v": "V", "initial_state": "state coordinates of combined_state_space",
    "x0_bound_v": "2-norm in the state coordinates of combined_state_space (not volts in general; the _v suffix is "
                  "historical)",
    "final_state": "state coordinates of combined_state_space", "foh_error_bound_v": "V", "gap_error_bound_v": "V",
    "undefined_error_bound_v": "V", "input_error_bound_v": "V", "initial_state_error_bound_v": "V",
    "output_error_bound_v": "V", "roundoff_estimate_v": "V", "memory_horizon_s": "s", "masked": "1",
    "input_masked": "1", "gap_masked": "1", "memory_masked": "1", "warm_up": "1", "cell_class": "1",
    "tv_upper": "1", "h1_sp_upper": "1", "hsup_upper": "1/s", "d_chain": "1", "frequency_hz": "Hz (signed)",
    "h": "1 (voltage ratio)", "desired_factor": "1 (complex, multiplies A)",
    "image_factor": "1 (complex, multiplies conj(A))", "image_ratio": "1 (power ratio image/desired)",
    "image_ratio_db": "dB", "dc_v": "V (complex representation gamma' + j kappa')", "complex_output_v":
        "V (complex representation I' + j Q')", "step": "1 (output / input step height)",
    "tau_s": "s", "t_10pct_s": "s", "t_1pct_s": "s", "beta_rad": "rad", "amplitude_v": "V (complex)",
    "f_r_hz": "Hz", "truncation_bound_v": "V", "prediction_window": "1", "steady_window": "1",
    "steady_horizon_s": "s", "prediction_complete": "1", "harmonic_phasor_v": "V (complex phasor, real signal "
        "x(t) = sum_n Re(c_n e^{j 2 pi n f_r t}))",
})
KINDS = MappingProxyType({
    "output_v": "deterministic_value", "initial_state": "deterministic_value", "final_state": "deterministic_value",
    "foh_error_bound_v": "bound", "gap_error_bound_v": "bound", "undefined_error_bound_v": "bound",
    "input_error_bound_v": "bound", "initial_state_error_bound_v": "bound", "output_error_bound_v": "bound",
    "memory_horizon_s": "bound", "roundoff_estimate_v": "estimate", "masked": "indicator",
    "input_masked": "indicator", "gap_masked": "indicator", "memory_masked": "indicator", "warm_up": "indicator",
    "cell_class": "indicator", "t_s": "coordinate", "tv_upper": "bound", "h1_sp_upper": "bound",
    "hsup_upper": "bound", "d_chain": "parameter", "desired_factor": "deterministic_transfer",
    "image_factor": "deterministic_transfer", "image_ratio": "deterministic_transfer",
    "dc_v": "deterministic_value", "complex_output_v": "representation",
    "predicted_complex_steady_v": "deterministic_value", "step": "deterministic_value",
    "prediction_window": "indicator", "steady_window": "indicator", "steady_horizon_s": "bound",
    "prediction_complete": "indicator", "reference_definition": "parameter",
    "settling": "estimate", "harmonic_phasor_v": "deterministic_value", "truncation_bound_v": "bound",
})
CONVENTIONS = MappingProxyType({
    "label": "SYNTHETIC: computed from the stated model and the declared inputs; nothing is measured",
    "topology": _cc.CONVENTIONS["topology"],
    "realization": "if_cascade.combined_state_space(chain, 'mixer') used unchanged (the ONE series realization)",
    "discretization": "exact FOH per regular cell: expm([[A, B, 0], [0, 0, 1], [0, 0, 0]] h) = [[Phi, G1, G2], ...]; "
                      "x_{k+1} = Phi x_k + G1 u_k + G2 (u_{k+1} - u_k)/h; split cells: exact ZOH holds "
                      "expm([[A, B], [0, 0]] w) and a zero-input part e^{A w}",
    "output": "y_k = C x_k + D u_k at the input instants (D = G_v prod D_k)",
    "masks": "masked = input_masked OR gap_masked OR memory_masked; output_v is NaN exactly where masked; "
             "warm_up is an indicator and masks nothing (as in 6.2a)",
    "kinds": "deterministic_value, bound, estimate, indicator never mixed; a bound field is a sum of bounds only",
    "bound": "upper limit in exact arithmetic under the stated hypotheses; floating-point evaluation of the bound "
             "formulas and of expm is not enclosed (as in 6.2a)",
    "sides": "complex I/Q lines at SIGNED frequencies (two-sided); real filters: H(-f) = conj H(f)",
    "iq_representation": "z = (I + gamma) + j (Q + kappa) = a z0 + b conj(z0) + c (fmcwsim/iq.py); z' = I' + j Q' "
                         "is a representation formed from two filtered real voltages",
    "boundary_sample": "a sample exactly at a declared boundary is the right limit u(b+) of the input",
    "time_axis": "the chain adds no shift to the time axis; its delay appears in the waveform",
    "r5_4_01": "R5.4-01 OPEN: a DC block removes DC whatever its cause (leakage, self-mixing, offset); it does not "
               "attribute it",
})
CHAIN_NORMS_NOTE = (
    "Chain norms (PROVEN inequalities applied to the 6.2a CERTIFIED per-section enclosures h1_upper >= ||h_sp,k||_1 "
    "and hsup_upper >= sup|h_sp,k|): h_chain = G_v mu_1 * ... * mu_n, mu_k = D_k delta + h_sp,k; "
    "||h_chain||_TV <= |G_v| prod_k (|D_k| + h1_k) (total variation of a convolution of finite measures); "
    "||h_sp,chain||_1 = ||h_chain||_TV - |D_chain| <= |G_v| [prod_k (|D_k| + h1_k) - prod_k |D_k|]; "
    "sup|h_sp,chain| <= |G_v| sum_{S nonempty} prod_{k not in S} |D_k| min_{k0 in S} hsup_k0 prod_{k in S, k != k0} "
    "h1_k (Young); tail int_tau^inf |h_sp,chain| <= |G_v| sum_k min(Theta_k(tau/n), h1_k) prod_{j != k} "
    "(|D_j| + h1_j) for tau > 0 (the set {s_1 + ... + s_n >= tau} lies in the union of {s_k >= tau/n}); Theta_k = "
    "sum |r| e^{Re(p) tau} / |Re p| is the 6.2a closed form (DERIVED, not a certified enclosure). Floating-point "
    "evaluation is not enclosed.")


# ------------------------------------------------------------------------------------------------- small helpers
def _refusal(message, **details):
    exc = ValueError(message)
    exc.details = MappingProxyType(dict(details))
    return exc


def _ro(a, dtype=None):
    arr = np.array(a, dtype=dtype) if dtype is not None else np.array(a)
    arr.setflags(write=False)
    return arr


def _as_chain(obj, name="chain"):
    """IFChain as is; a bare 6.1 AnalogFilter is wrapped as IFChain(lpf=f) or IFChain(hpf=f)."""
    if isinstance(obj, _cc.IFChain):
        return obj
    if isinstance(obj, _f.AnalogFilter):
        return _cc.IFChain(lpf=obj) if obj.kind == "lowpass" else _cc.IFChain(hpf=obj)
    raise ValueError(f"{name} must be an if_cascade.IFChain (or a 6.1 AnalogFilter), got {type(obj).__name__}")


def _real_scalar(x, name, *, positive=False, nonneg=True, allow_inf=False):
    if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a real number, got {type(x).__name__}")
    v = float(x)
    if math.isnan(v) or (math.isinf(v) and not allow_inf):
        raise ValueError(f"{name} must be finite, got {x!r}")
    if positive and not v > 0.0:
        raise ValueError(f"{name} must be > 0, got {x!r}")
    if nonneg and v < 0.0:
        raise ValueError(f"{name} must be >= 0, got {x!r}")
    return v


def _h_signed(chain, f_hz):
    """H_chain at signed frequencies: chain_response at |f|, conjugated for f < 0 (real filter). Complex array."""
    f = np.atleast_1d(np.asarray(f_hz, dtype=float))
    if not np.all(np.isfinite(f)):
        raise ValueError("frequencies must be finite")
    h = _cc.chain_response(chain, np.abs(f)).h
    return np.where(f < 0.0, np.conj(h), h)


# ------------------------------------------------------------------------------------------------- chain norms
@dataclass(frozen=True, eq=False)
class ChainNorms:
    """Certified-input norm bounds of the chain impulse response h_chain = D_chain delta + h_sp,chain (mixer plane).
    SYNTHETIC; kinds per KINDS (tv_upper, h1_sp_upper, hsup_upper: bound). `sections`: read-only records per section
    (name, D, h1_upper, hsup_upper, poles, residues). `tail(tau)` (callable, vectorized) >= int_tau^inf |h_sp,chain|;
    `periodic_tail(tau, T)` >= sum_{j >= 1} tail(tau + j T). Statement: CHAIN_NORMS_NOTE."""
    gain_v: float
    d_chain: float
    tv_upper: float
    h1_sp_upper: float
    hsup_upper: float
    sections: tuple
    n_sections: int
    note: str = CHAIN_NORMS_NOTE
    kinds: MappingProxyType = KINDS
    units: MappingProxyType = UNITS
    label: str = LABEL

    def _theta_terms(self):
        return [(s["prod_other_tv"], s["theta_w"], s["theta_s"], s["h1_upper"]) for s in self.sections]

    def tail(self, tau):
        """Upper bound of int_tau^inf |h_sp,chain(s)| ds (1); tau in s (array or scalar). h1_sp_upper for tau <= 0."""
        scalar = np.ndim(tau) == 0
        t = np.atleast_1d(np.asarray(tau, dtype=float))
        n = self.n_sections
        out = np.full(t.shape, self.h1_sp_upper)
        if n == 0:
            out[:] = 0.0
            return float(out[0]) if scalar else out
        pos = t > 0.0
        if np.any(pos):
            tp = t[pos] / n
            acc = np.zeros(tp.shape)
            for other, w, s, h1 in self._theta_terms():
                with np.errstate(under="ignore"):
                    th = np.exp(np.multiply.outer(tp, s)) @ w
                acc += other * np.minimum(th, h1)
            out[pos] = np.minimum(abs(self.gain_v) * acc, self.h1_sp_upper)
        return float(out[0]) if scalar else out

    def periodic_tail(self, tau, period_s):
        """Upper bound of sum_{j >= 1} int_{tau + jT}^inf |h_sp,chain| for tau + T >= 0 (closed geometric form of the
        Theta_k terms, without the min with h1_k, which is a valid larger bound)."""
        scalar = np.ndim(tau) == 0
        t = np.atleast_1d(np.asarray(tau, dtype=float))
        n = self.n_sections
        if n == 0:
            out = np.zeros(t.shape)
            return float(out[0]) if scalar else out
        T = float(period_s)
        acc = np.zeros(t.shape)
        for other, w, s, _h1 in self._theta_terms():
            q = np.exp(s * T / n)                       # < 1 (stable poles)
            # sum_{j >= 1} e^{s (tau + j T) / n} = e^{s (tau + T) / n} / (1 - q), evaluated with tau + T >= 0 (no
            # overflow of e^{s tau / n} for tau < 0)
            with np.errstate(under="ignore"):
                acc += other * (np.exp(np.multiply.outer((np.maximum(t, -T) + T) / n, s)) @ (w / (1.0 - q)))
        out = abs(self.gain_v) * acc
        return float(out[0]) if scalar else out


_NORMS_CACHE = {}


def chain_norms(chain) -> ChainNorms:
    """Chain norm bounds from the 6.2a certified per-section enclosures (`if_chain.modes`). See CHAIN_NORMS_NOTE."""
    chain = _as_chain(chain)
    key = id(chain)
    hit = _NORMS_CACHE.get(key)
    if hit is not None and hit[0] is chain:
        return hit[1]
    secs = _cc.sections(chain, "mixer")
    G = float(chain.gain_v)
    recs = []
    for name, filt in secs:
        m = _ic.modes(filt)
        p = np.asarray(m.poles, dtype=complex)
        r = np.asarray(m.residues, dtype=complex)
        sk = p.real.astype(float)
        recs.append({"name": name, "D": float(m.D), "h1_upper": float(m.h1_upper),
                     "hsup_upper": float(m.hsup_upper), "poles": _ro(p), "residues": _ro(r),
                     "theta_w": _ro(np.abs(r) / np.abs(sk)), "theta_s": _ro(sk)})
    n = len(recs)
    tvs = [abs(s["D"]) + s["h1_upper"] for s in recs]
    prod_tv = math.prod(tvs) if n else 1.0
    prod_d = math.prod(abs(s["D"]) for s in recs) if n else 1.0
    tv = abs(G) * prod_tv
    h1sp = abs(G) * max(prod_tv - prod_d, 0.0) if n else 0.0
    hsup = 0.0
    for size in range(1, n + 1):
        for S in combinations(range(n), size):
            pd = math.prod(abs(recs[k]["D"]) for k in range(n) if k not in S)
            best = min(recs[k0]["hsup_upper"] * math.prod(recs[k]["h1_upper"] for k in S if k != k0) for k0 in S)
            hsup += pd * best
    hsup *= abs(G)
    for k, s in enumerate(recs):
        s["prod_other_tv"] = math.prod(tvs[j] for j in range(n) if j != k) if n > 1 else 1.0
    d_chain = G * math.prod(s["D"] for s in recs) if n else G
    out = ChainNorms(gain_v=G, d_chain=float(d_chain), tv_upper=float(tv), h1_sp_upper=float(h1sp),
                     hsup_upper=float(hsup), sections=tuple(MappingProxyType(s) for s in recs), n_sections=n)
    if len(_NORMS_CACHE) > 256:
        _NORMS_CACHE.clear()
    _NORMS_CACHE[key] = (chain, out)
    return out


def memory_horizon(norms: ChainNorms, input_sup_v, eps_v):
    """tau_mem = inf{tau >= 0 : U tail(tau) <= eps} (s), kind bound: the upper end of a bisection of the
    non-increasing closed form run until the bracket ends are adjacent floats (never below the infimum in the
    floating-point evaluation). 0 when U tail(0) <= eps; +inf if U is +inf."""
    U = float(input_sup_v)
    eps = float(eps_v)
    if not (U >= 0.0 and eps > 0.0):
        raise ValueError("memory_horizon needs input_sup_v >= 0 and eps_v > 0")
    if U == 0.0 or norms.n_sections == 0:
        return 0.0
    if not math.isfinite(U):
        return math.inf
    ok = lambda tau: U * norms.tail(tau) <= eps
    if ok(0.0):
        return 0.0
    sig = max(float(np.max(s["theta_s"])) for s in norms.sections)
    lo, hi = 0.0, norms.n_sections / abs(sig)
    while not ok(hi):
        lo, hi = hi, 2.0 * hi
        if not math.isfinite(hi):
            return math.inf
    while True:
        mid = lo + 0.5 * (hi - lo)
        if not (lo < mid < hi):
            break
        if ok(mid):
            hi = mid
        else:
            lo = mid
    return hi


# ------------------------------------------------------------------------------------------------- result types
@dataclass(frozen=True, eq=False)
class ChainOutput:
    """Output of `propagate_chain` (mixer plane -> chain output). SYNTHETIC. Kinds per KINDS; units per UNITS.

    Bound fields (V, kind bound; arrays at t_s): foh_error_bound_v (FOH interpolation on regular cells),
    gap_error_bound_v (split cells: holds and zero parts of boundaries / gaps / uncertain samples), undefined_error_bound_v
    (zero parts of undefined samples), input_error_bound_v (declared sample error x ||h||_TV),
    initial_state_error_bound_v, output_error_bound_v (their sum). Estimate: roundoff_estimate_v. Masks per
    CONVENTIONS["masks"]. memory_horizon_s: tau_mem (kind bound) of the warm-up / memory criterion."""
    t_s: np.ndarray
    input_v: np.ndarray
    output_v: np.ndarray
    initial_state: np.ndarray
    final_state: np.ndarray
    foh_error_bound_v: np.ndarray
    gap_error_bound_v: np.ndarray
    undefined_error_bound_v: np.ndarray
    input_error_bound_v: np.ndarray
    initial_state_error_bound_v: np.ndarray
    output_error_bound_v: np.ndarray
    roundoff_estimate_v: np.ndarray
    masked: np.ndarray
    input_masked: np.ndarray
    gap_masked: np.ndarray
    memory_masked: np.ndarray
    warm_up: np.ndarray
    cell_class: np.ndarray
    memory_horizon_s: float
    initial_state_mode: str
    periodic_details: object
    norms: ChainNorms
    chain: object
    parts: tuple
    cell_counts: MappingProxyType
    declared: MappingProxyType
    validity_note: str
    plane: str = "mixer"
    units: MappingProxyType = UNITS
    kinds: MappingProxyType = KINDS
    conventions: MappingProxyType = CONVENTIONS
    label: str = LABEL
    scope: str = SCOPE


# ------------------------------------------------------------------------------------------------- discretization
class _Disc:
    """Matrix-exponential cache of one realization (exact FOH / ZOH / zero-input maps by width)."""

    def __init__(self, A, B):
        self.A = np.asarray(A, dtype=float)
        self.B = np.asarray(B, dtype=float).reshape(-1)
        self.n = self.A.shape[0]
        self._foh = {}
        self._zoh = {}
        self.expm_calls = 0

    def foh(self, h):
        """(Phi, G1, G2) of the exact FOH step of width h: block expm of [[A, B, 0], [0, 0, 1], [0, 0, 0]] h."""
        v = self._foh.get(h)
        if v is None:
            n = self.n
            M = np.zeros((n + 2, n + 2))
            M[:n, :n] = self.A * h
            M[:n, n] = self.B * h
            M[n, n + 1] = h
            E = _expm(M)
            self.expm_calls += 1
            v = (E[:n, :n].copy(), E[:n, n].copy(), E[:n, n + 1].copy() / h)
            self._foh[h] = v
        return v

    def zoh(self, w):
        """(Phi, G) of an exact hold of width w >= 0: expm of [[A, B], [0, 0]] w (identity, 0 for w = 0)."""
        if w == 0.0:
            return np.eye(self.n), np.zeros(self.n)
        v = self._zoh.get(w)
        if v is None:
            n = self.n
            M = np.zeros((n + 1, n + 1))
            M[:n, :n] = self.A * w
            M[:n, n] = self.B * w
            E = _expm(M)
            self.expm_calls += 1
            v = (E[:n, :n].copy(), E[:n, n].copy())
            self._zoh[w] = v
        return v


# ------------------------------------------------------------------------------------------------- argument checks
def _check_samples(t_s, u_v):
    t = np.asarray(t_s)
    if t.ndim != 1 or t.shape[0] < 1 or t.dtype.kind not in "fi":
        raise ValueError("t_s must be a 1-D real array with at least one instant")
    t = t.astype(np.float64)
    if not np.all(np.isfinite(t)):
        raise ValueError("t_s must be finite")
    if t.shape[0] > 1 and not np.all(np.diff(t) > 0.0):
        raise ValueError("t_s must be strictly increasing")
    u = np.asarray(u_v)
    if u.shape != t.shape or u.dtype.kind not in "fi":
        raise ValueError("u_v must be a real array of the shape of t_s (NaN marks an undefined sample)")
    return t, u.astype(np.float64)


def _check_intervals(gaps):
    out = []
    for g in tuple(gaps):
        if len(g) != 2:
            raise ValueError("gaps must be (g1, g2) pairs")
        g1 = _real_scalar(g[0], "gap start", nonneg=False)
        g2 = _real_scalar(g[1], "gap end", nonneg=False)
        if not g2 > g1:
            raise ValueError(f"gap ({g1!r}, {g2!r}) must have g2 > g1 (zero-width events are boundaries)")
        out.append((g1, g2))
    return tuple(sorted(out))


# ------------------------------------------------------------------------------------------------- propagate_chain
def _runs(mask):
    """Maximal runs (a, b) (inclusive) of True in a bool array."""
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return []
    br = np.flatnonzero(np.diff(idx) > 1)
    starts = np.concatenate([[idx[0]], idx[br + 1]])
    ends = np.concatenate([idx[br], [idx[-1]]])
    return list(zip(starts.tolist(), ends.tolist()))


def _cuts(lo_t, hi_t, bnds, gps):
    """Cut set of [lo_t, hi_t]: declared boundaries b with lo_t <= b <= hi_t and the positive-length intersections
    of the declared gaps (clipped). Returns (min, max) or None."""
    c_lo, c_hi = math.inf, -math.inf
    if bnds.size:
        i0 = int(np.searchsorted(bnds, lo_t, side="left"))
        i1 = int(np.searchsorted(bnds, hi_t, side="right"))
        if i1 > i0:
            c_lo, c_hi = min(c_lo, float(bnds[i0])), max(c_hi, float(bnds[i1 - 1]))
    for g1, g2 in gps:
        if g2 > lo_t and g1 < hi_t:
            c_lo, c_hi = min(c_lo, max(g1, lo_t)), max(c_hi, min(g2, hi_t))
    return None if c_lo == math.inf else (c_lo, c_hi)


def propagate_chain(chain, t_s, u_v, *, initial_state="rest", x0=None, x0_bound_v=None, period_s=None,
                    boundaries=(), gaps=(), uncertain=None, input_sup_v, input_lipschitz_v_per_s,
                    curvature_v_per_s2, input_error_bound_v=0.0, output_tolerance_v, memory_epsilon_v=None,
                    warm_up_epsilon_v=None, check_declarations=True) -> ChainOutput:
    """Propagate caller samples through an IFChain (mixer plane). SYNTHETIC.

    chain: if_cascade.IFChain (or a bare 6.1 AnalogFilter, wrapped). t_s: strictly increasing float instants (any
    spacing). u_v: input samples (V) at t_s; NaN = undefined sample. Declared quantities (ASSUMED statements of the
    caller; necessary conditions are checked against the samples when check_declarations is True):
    input_sup_v >= sup|u| over the record AND over the past used by the warm-up / periodic criteria;
    input_lipschitz_v_per_s (scalar or per-cell (N - 1,) array) >= sup|u'| on each cell off the boundaries and gaps;
    curvature_v_per_s2 (scalar or per-cell array) >= sup|u''| on every regular cell; input_error_bound_v >=
    |sample - u(t_k)| at every valid sample. boundaries: instants where u may have a kink or a jump (a sample exactly
    at a boundary is the right limit u(b+)); gaps: (g1, g2) intervals where only |u| <= input_sup_v is known.

    Steps (exact maps between valid samples): regular cell = exact FOH; split cell (a boundary or gap meets it) =
    exact hold of u_k up to the first cut, zero input between the first and the last cut, exact hold of u_{k+1}
    after the last cut (deviation <= L x hold width, U on the zero part); uncertain run (uncertain flags, or NaN where
    the caller flags it uncertain) = one bridge from the valid left neighbour to the valid right neighbour with the
    same hold / cut rule (split point: the cuts, else the midpoint); undefined run (NaN not flagged uncertain) =
    zero input from the left to the right valid neighbour (deviation U), output memory-masked after it wherever the
    undefined-part bound makes output_error_bound_v exceed output_tolerance_v while the other terms alone do not
    (and, when memory_epsilon_v is given, wherever the undefined-part bound exceeds it; R6.0-05 (ii) forward
    memory mask). Masked samples (uncertain, undefined) and
    samples strictly inside a gap give NaN output (masked stays masked).

    Initial states: "rest" (x = 0 at t_0: the response to an input that is zero before t_0; warm_up = t < t_0 +
    tau_mem with U tail(tau_mem) <= warm_up_epsilon_v, default output_tolerance_v; an indicator), "explicit" (x0 in
    the coordinates of combined_state_space; with x0_bound_v = eta: initial_state_error_bound_v = ||C e^{A (t -
    t_0)}||_2 eta, evaluated), "periodic" (period_s = T with a grid instant t_m = t_0 + T within PERIOD_GRID_ULPS;
    x0 solves (I - Phi_T) x0 = r_T exactly for the periodic extension of the record's first period; the past copies
    of the first-period split parts and the seam mismatch |u_m - u_0| enter the bounds). Refuses (ValueError with
    details["reason"] = "output_tolerance_exceeded") when output_error_bound_v exceeds output_tolerance_v at an
    unmasked instant, and "declaration_contradicted" when a declared bound is violated by the samples."""
    chain = _as_chain(chain)
    if initial_state not in INITIAL_STATES:
        raise ValueError(f"initial_state must be one of {INITIAL_STATES}, got {initial_state!r}")
    t, u = _check_samples(t_s, u_v)
    N = t.shape[0]
    ncell = N - 1
    U = _real_scalar(input_sup_v, "input_sup_v")
    e_in = _real_scalar(input_error_bound_v, "input_error_bound_v")
    tol = _real_scalar(output_tolerance_v, "output_tolerance_v", positive=True)
    mem_eps_given = memory_epsilon_v is not None
    mem_eps = tol if not mem_eps_given else _real_scalar(memory_epsilon_v, "memory_epsilon_v", positive=True)
    wu_eps = tol if warm_up_epsilon_v is None else _real_scalar(warm_up_epsilon_v, "warm_up_epsilon_v",
                                                                positive=True)

    def _per_cell(x, name):
        if isinstance(x, np.ndarray):
            arr = np.asarray(x, dtype=float)
            if arr.shape != (ncell,) or not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
                raise ValueError(f"per-cell {name} must be a finite ({ncell},) array >= 0")
            return arr, "per-cell array"
        v = _real_scalar(x, name)
        return np.full(ncell, v), v

    Lk, L_decl = _per_cell(input_lipschitz_v_per_s, "input_lipschitz_v_per_s")
    K, K_decl = _per_cell(curvature_v_per_s2, "curvature_v_per_s2")
    if uncertain is None:
        unc = np.zeros(N, dtype=bool)
    else:
        unc = np.asarray(uncertain)
        if unc.shape != (N,) or unc.dtype != bool:
            raise ValueError("uncertain must be a bool array of the shape of t_s")
        unc = unc.copy()
    bnds = np.array(sorted(_real_scalar(b, "boundary", nonneg=False) for b in tuple(boundaries)), dtype=float)
    gps = _check_intervals(gaps)

    ss = _cc.combined_state_space(chain, "mixer")
    A, B, C, Dc = np.asarray(ss.A), np.asarray(ss.B), np.asarray(ss.C), float(ss.D)
    n = A.shape[0]
    norms = chain_norms(chain)

    undefined = ~np.isfinite(u) & ~unc
    in_masked = undefined | unc
    uc = np.where(in_masked, 0.0, u)                    # masked values never enter a map
    # input_sup_v bounds the TRUE input; a sample may differ from it by e_in (declared) plus its own rounding, so a
    # sample is inconsistent only above U + e_in + 8 eps |u_k| (same allowance as _check_declared_derivatives;
    # review R6.3-02). U itself (not U + e_in) stays the zero-part deviation.
    sup_viol = np.abs(uc) > U + e_in + 8.0 * EPS * np.abs(uc)
    if check_declarations and np.any(sup_viol):
        k = int(np.flatnonzero(sup_viol)[0])
        raise _refusal(f"declared input_sup_v = {U!r} V (+ input_error_bound_v = {e_in!r} V) is below |u| = "
                       f"{abs(u[k])!r} V at t_s[{k}]",
                       reason="declaration_contradicted", argument="input_sup_v", index=k)
    gap_int = np.zeros(N, dtype=bool)
    for g1, g2 in gps:
        i1 = int(np.searchsorted(t, g1, side="right"))
        i2 = int(np.searchsorted(t, g2, side="left"))
        if i2 > i1:
            gap_int[i1:i2] = True

    # ---------------------------------------------------------------- steps
    cls = np.full(max(ncell, 0), CELL_REGULAR, dtype=np.int64)
    steps = []          # (i0, i1, kind, s1, s2, use_left, use_right, dev)
    covered = np.zeros(max(ncell, 0), dtype=bool)
    for a_, b_ in _runs(in_masked):
        i0 = a_ - 1 if a_ > 0 else 0
        i1 = b_ + 1 if b_ < N - 1 else N - 1
        if i1 <= i0:
            continue
        covered[i0:i1] = True
        lo_t, hi_t = float(t[i0]), float(t[i1])
        left_ok, right_ok = a_ > 0, b_ < N - 1
        Lst = float(np.max(Lk[i0:i1]))
        if np.any(undefined[a_:b_ + 1]):
            steps.append((i0, i1, CELL_ZERO_UNDEFINED, lo_t, hi_t, False, False, U))
            cls[i0:i1] = CELL_ZERO_UNDEFINED
            continue
        cut = _cuts(lo_t, hi_t, bnds, gps)
        if left_ok and right_ok:
            s1, s2 = cut if cut is not None else (0.5 * (lo_t + hi_t),) * 2
        elif right_ok:
            s1, s2 = lo_t, (cut[1] if cut is not None else lo_t)
        elif left_ok:
            s1, s2 = (cut[0] if cut is not None else hi_t), hi_t
        else:
            s1, s2 = lo_t, hi_t
        dev = Lst * max(s1 - lo_t if left_ok else 0.0, hi_t - s2 if right_ok else 0.0)
        if s2 > s1:
            dev = max(dev, U)
        steps.append((i0, i1, CELL_BRIDGE, s1, s2, left_ok, right_ok, dev))
        cls[i0:i1] = CELL_BRIDGE
    for k in np.flatnonzero(~covered):
        k = int(k)
        cut = _cuts(float(t[k]), float(t[k + 1]), bnds, gps)
        if cut is None:
            steps.append((k, k + 1, CELL_REGULAR, 0.0, 0.0, True, True, 0.0))
        else:
            s1, s2 = cut
            dev = float(Lk[k]) * max(s1 - t[k], t[k + 1] - s2)
            if s2 > s1:
                dev = max(dev, U)
            steps.append((k, k + 1, CELL_SPLIT, s1, s2, True, True, float(dev)))
            cls[k] = CELL_SPLIT
    steps.sort(key=lambda s: s[0])
    reg = cls == CELL_REGULAR

    if check_declarations and ncell > 0:
        _check_declared_derivatives(t, uc, reg, Lk, K, e_in)

    # ---------------------------------------------------------------- maps
    disc = _Disc(A, B)
    P_list, P_key = [], {}

    def _pid(key, mat):
        j = P_key.get(key)
        if j is None:
            j = len(P_list)
            P_list.append(mat)
            P_key[key] = j
        return j

    maps = []           # (i0, i1, P index, g)
    for (i0, i1, kind, s1, s2, use_l, use_r, _dev) in steps:
        if n == 0:
            maps.append((i0, i1, -1, None))
            continue
        if kind == CELL_REGULAR:
            h = float(t[i1] - t[i0])
            Phi, G1, G2 = disc.foh(h)
            maps.append((i0, i1, _pid(("foh", h), Phi), G1 * uc[i0] + G2 * (uc[i1] - uc[i0])))
            continue
        w1 = (s1 - t[i0]) if use_l else 0.0
        w3 = (t[i1] - s2) if use_r else 0.0
        w2 = float(t[i1] - t[i0]) - w1 - w3
        Pa, Ga = disc.zoh(float(w1))
        Pb, _ = disc.zoh(float(max(w2, 0.0)))
        Pc, Gc = disc.zoh(float(w3))
        M = Pc @ Pb
        gv = (M @ Ga) * uc[i0] + Gc * uc[i1]
        maps.append((i0, i1, _pid(("hold", float(w1), float(w2), float(w3)), M @ Pa), gv))

    # ---------------------------------------------------------------- initial state
    periodic_details = None
    if initial_state == "rest":
        if x0 is not None or x0_bound_v is not None or period_s is not None:
            raise ValueError("initial_state 'rest' takes no x0, x0_bound_v or period_s")
        x_init = np.zeros(n)
    elif initial_state == "explicit":
        if x0 is None or period_s is not None:
            raise ValueError("initial_state 'explicit' needs x0 (and no period_s)")
        x_init = np.asarray(x0, dtype=float).reshape(-1)
        if x_init.shape != (n,) or not np.all(np.isfinite(x_init)):
            raise ValueError(f"x0 must be a finite array of shape ({n},) in the coordinates of combined_state_space")
        if x0_bound_v is not None:
            _real_scalar(x0_bound_v, "x0_bound_v")
    else:
        if x0 is not None or x0_bound_v is not None:
            raise ValueError("initial_state 'periodic' takes no x0 or x0_bound_v")
        T = _real_scalar(period_s, "period_s", positive=True)
        m = int(np.argmin(np.abs(t - (t[0] + T))))
        tol_t = PERIOD_GRID_ULPS * EPS * max(abs(t[0]), abs(t[m]), T)
        if m < 1 or abs((t[m] - t[0]) - T) > tol_t:
            raise _refusal(f"periodic: no instant t_m = t_0 + T within {PERIOD_GRID_ULPS:g} eps (T = {T!r} s)",
                           reason="period_grid_mismatch", period_s=T)
        if np.any(in_masked[:m + 1]) or np.any(gap_int[:m + 1]):
            raise _refusal("periodic: the first period [t_0, t_0 + T] must contain no masked or gap-interior "
                           "sample", reason="unsupported_initial_state")
        x_init = np.zeros(n)
        cond = 1.0
        if n > 0:
            Phi_T = np.eye(n)
            r = np.zeros(n)
            for (i0, i1, pj, gv) in maps:
                if i1 > m:
                    break
                Pk = P_list[pj]
                r = Pk @ r + gv
                Phi_T = Pk @ Phi_T
            Mt = np.eye(n) - Phi_T
            x_init = np.linalg.solve(Mt, r)
            cond = float(np.linalg.cond(Mt))
        periodic_details = MappingProxyType({"m": m, "period_s": T, "grid_period_s": float(t[m] - t[0]),
                                             "seam_mismatch_v": abs(float(u[m]) - float(u[0])),
                                             "cond_I_minus_PhiT": cond})

    # ---------------------------------------------------------------- recursion
    X = np.full((N, n), np.nan)
    X[0] = x_init
    track = initial_state == "explicit" and x0_bound_v is not None
    rnorm = np.full(N, np.nan)
    if n > 0:
        Cr = C.copy()
        rnorm[0] = float(np.linalg.norm(Cr))
        x = x_init.copy()
        for (i0, i1, pj, gv) in maps:
            Pk = P_list[pj]
            x = Pk @ x + gv
            X[i1] = x
            if track:
                Cr = Cr @ Pk
                rnorm[i1] = float(np.linalg.norm(Cr))
        y = X @ C + Dc * uc
    else:
        y = Dc * uc
    final_state = X[-1].copy()

    # ---------------------------------------------------------------- bounds
    hh = np.diff(t)
    foh_max = float(np.max((hh[reg] ** 2) * K[reg] / 8.0)) if np.any(reg) else 0.0
    foh_b = np.full(N, norms.h1_sp_upper * foh_max)
    inp_b = np.full(N, norms.tv_upper * e_in)
    gap_b = np.zeros(N)
    und_b = np.zeros(N)
    parts = _parts(t, steps, in_masked, gap_int)
    for p in parts:
        j0 = p["end_index"]
        if j0 >= N:
            continue
        w = p["dev_v"] * np.minimum(norms.hsup_upper * (p["g2"] - p["g1"]), norms.tail(t[j0:] - p["g2"]))
        if p["kind"] == "zero_undefined":
            und_b[j0:] += w
        else:
            gap_b[j0:] += w
    init_b = np.zeros(N)
    if track:
        init_b = np.nan_to_num(rnorm, nan=0.0) * float(x0_bound_v)
    if initial_state == "periodic":
        Tg = periodic_details["grid_period_s"]
        m = periodic_details["m"]
        for p in parts:
            if p["g2"] <= t[m]:
                gap_b = gap_b + p["dev_v"] * norms.periodic_tail(t - p["g2"], Tg)
        J = periodic_details["seam_mismatch_v"]
        if J > 0.0:
            init_b = init_b + J * norms.periodic_tail(t - t[m], Tg)
    total = foh_b + gap_b + und_b + inp_b + init_b

    # ---------------------------------------------------------------- masks, warm-up, estimate, acceptance
    gap_masked = gap_int & ~in_masked
    rest_terms = foh_b + gap_b + inp_b + init_b
    over = (und_b > 0.0) & ~(total <= tol) & (rest_terms <= tol)       # the undefined part alone breaks the tolerance
    if mem_eps_given:
        over |= und_b > mem_eps
    memory_masked = over & ~in_masked & ~gap_masked
    masked = in_masked | gap_masked | memory_masked
    tau_mem = memory_horizon(norms, U, wu_eps)
    if initial_state == "rest":
        warm = (t < t[0] + tau_mem) if math.isfinite(tau_mem) else np.ones(N, dtype=bool)
    else:
        warm = np.zeros(N, dtype=bool)
    out = np.where(masked, np.nan, y)
    if n > 0:
        xn = np.abs(np.nan_to_num(X, nan=0.0)) @ np.abs(C)
        xn = np.maximum.accumulate(xn)
    else:
        xn = np.zeros(N)
    round_est = 2.0 * max(n, 1) * EPS * np.sqrt(np.arange(N) + 1.0) * xn + EPS * np.abs(Dc * uc)
    bad = ~masked & ~(total <= tol)
    if np.any(bad):
        k = int(np.flatnonzero(bad)[0])
        raise _refusal(f"output_error_bound_v = {total[k]!r} V exceeds output_tolerance_v = {tol!r} V at t_s[{k}] "
                       f"(foh {foh_b[k]:.3e}, gap {gap_b[k]:.3e}, undefined {und_b[k]:.3e}, input {inp_b[k]:.3e}, "
                       f"initial {init_b[k]:.3e})", reason="output_tolerance_exceeded", index=k,
                       bound_v=float(total[k]), foh_v=float(foh_b[k]), gap_v=float(gap_b[k]),
                       undefined_v=float(und_b[k]), input_v=float(inp_b[k]), initial_v=float(init_b[k]))

    counts = MappingProxyType({nm: int(np.sum(cls == i)) for i, nm in enumerate(CELL_NAMES)})
    declared = MappingProxyType({"input_sup_v": U, "input_lipschitz_v_per_s": L_decl, "curvature_v_per_s2": K_decl,
                                 "input_error_bound_v": e_in, "boundaries": tuple(float(b) for b in bnds),
                                 "gaps": gps, "output_tolerance_v": tol, "memory_epsilon_v": mem_eps,
                                 "warm_up_epsilon_v": wu_eps, "expm_calls": disc.expm_calls,
                                 "status": "ASSUMED (caller statements)"})
    note = ("SYNTHETIC. Bound fields hold in exact arithmetic under the declared (ASSUMED) input statements; they use "
            "the 6.2a CERTIFIED per-section enclosures through the PROVEN chain inequalities of CHAIN_NORMS_NOTE and "
            "the DERIVED Theta_bar tails; floating-point evaluation is not enclosed; roundoff_estimate_v is an "
            "ESTIMATE. Initial state '" + initial_state + "'"
            + (": the response to an input that is ZERO before t_0; warm_up marks where it may differ from the "
               f"response to a past input bounded by input_sup_v by more than {wu_eps:g} V" if initial_state == "rest"
               else "") + ". warm_up masks nothing.")
    return ChainOutput(
        t_s=_ro(t), input_v=_ro(u), output_v=_ro(out), initial_state=_ro(x_init), final_state=_ro(final_state),
        foh_error_bound_v=_ro(foh_b), gap_error_bound_v=_ro(gap_b), undefined_error_bound_v=_ro(und_b),
        input_error_bound_v=_ro(inp_b), initial_state_error_bound_v=_ro(init_b), output_error_bound_v=_ro(total),
        roundoff_estimate_v=_ro(round_est), masked=_ro(masked), input_masked=_ro(in_masked),
        gap_masked=_ro(gap_masked), memory_masked=_ro(memory_masked), warm_up=_ro(warm), cell_class=_ro(cls),
        memory_horizon_s=float(tau_mem), initial_state_mode=initial_state, periodic_details=periodic_details,
        norms=norms, chain=chain, parts=tuple(MappingProxyType(p) for p in parts), cell_counts=counts,
        declared=declared, validity_note=note)


def _parts(t, steps, in_masked, gap_int):
    """Parts [g1, g2] of the gap bound: the non-regular steps, consecutive ones merged only through a masked or
    gap-interior shared sample (so no valid unmasked output sample lies strictly inside a part). Each part: g1, g2
    (s), dev_v (V, max over its steps), kind ('zero_undefined' if it contains an undefined run, else
    'split_or_bridge'), end_index (index of g2)."""
    parts = []
    for (i0, i1, kind, _s1, _s2, _l, _r, dev) in steps:
        if kind == CELL_REGULAR:
            continue
        knd = "zero_undefined" if kind == CELL_ZERO_UNDEFINED else "split_or_bridge"
        if parts and parts[-1]["end_index"] == i0 and (in_masked[i0] or gap_int[i0]):
            p = parts[-1]
            p["g2"] = float(t[i1])
            p["end_index"] = i1
            p["dev_v"] = max(p["dev_v"], float(dev))
            if knd == "zero_undefined":
                p["kind"] = knd
            continue
        parts.append({"g1": float(t[i0]), "g2": float(t[i1]), "dev_v": float(dev), "kind": knd, "end_index": i1})
    return parts


def _check_declared_derivatives(t, u, reg, Lk, K, e_in):
    """Necessary conditions of the declarations on regular cells (fail-closed): |u_{k+1} - u_k| <= L_k h + 2 e_in +
    slack, and for two adjacent regular cells |2nd divided difference| <= max K + 4 (e_in + slack) / (h_- h_+)."""
    h = np.diff(t)
    du = np.diff(u)
    mag = np.maximum(np.abs(u[:-1]), np.abs(u[1:]))
    slack = 8.0 * EPS * mag
    ok1 = ~reg | (np.abs(du) <= Lk * h + 2.0 * e_in + slack)
    if not np.all(ok1):
        k = int(np.flatnonzero(~ok1)[0])
        raise _refusal(f"declared input_lipschitz_v_per_s is contradicted on the regular cell {k} "
                       f"(|du|/h = {abs(du[k]) / h[k]!r} V/s > {Lk[k]!r})", reason="declaration_contradicted",
                       argument="input_lipschitz_v_per_s", index=k)
    if h.shape[0] >= 2:
        both = reg[:-1] & reg[1:]
        hm, hp = h[:-1], h[1:]
        dd2 = 2.0 * (du[1:] / hp - du[:-1] / hm) / (hm + hp)
        Kmax = np.maximum(K[:-1], K[1:])
        lim = Kmax * (1.0 + 1e-9) + 4.0 * (e_in + np.maximum(slack[:-1], slack[1:])) / (hm * hp)
        ok2 = ~both | (np.abs(dd2) <= lim)
        if not np.all(ok2):
            k = int(np.flatnonzero(~ok2)[0])
            raise _refusal(f"declared curvature_v_per_s2 is contradicted at t_s[{k + 1}] (second divided "
                           f"difference {dd2[k]!r} V/s^2 > {lim[k]!r})", reason="declaration_contradicted",
                           argument="curvature_v_per_s2", index=k + 1)


# ------------------------------------------------------------------------------------------------- composed I/Q
@dataclass(frozen=True, eq=False)
class IQLineResponse:
    """Steady-state response of an I/Q pair of chains to complex lines A e^{j 2 pi f t} of z0 (R6.0-11). SYNTHETIC;
    deterministic_transfer. desired' = desired_factor A e^{j w t}; image' = image_factor conj(A) e^{-j w t};
    image_ratio = |image_factor|^2 / |desired_factor|^2 (power, image / desired); image_ratio_mixer = |b|^2/|a|^2
    (unfiltered 5.2 value); dc_v = H_I(0) gamma + j H_Q(0) kappa."""
    frequency_hz: np.ndarray
    h_i: np.ndarray
    h_q: np.ndarray
    coefficient_a: complex
    coefficient_b: complex
    desired_factor: np.ndarray
    image_factor: np.ndarray
    image_ratio: np.ndarray
    image_ratio_db: np.ndarray
    image_ratio_mixer: float
    dc_v: complex
    formula: str = ("desired = (1/2) A [a (H_I + H_Q) + conj(b) (H_I - H_Q)]; image = (1/2) conj(A) [conj(a) "
                    "conj(H_I - H_Q) + b conj(H_I + H_Q)]; DC = H_I(0) gamma + j H_Q(0) kappa; H at the signed "
                    "frequency f of the z0 line (DERIVED, re-derived in IMPLEMENTATION_NOTES section 3)")
    kinds: MappingProxyType = KINDS
    units: MappingProxyType = UNITS
    label: str = LABEL


def iq_line_response(chain_i, chain_q, f_hz, a=1.0, b=0.0, gamma_v=0.0, kappa_v=0.0) -> IQLineResponse:
    """Composed steady-state I/Q response (R6.0-11) of two chains at the signed line frequencies f_hz of z0, with the
    5.2 coefficients a, b (fmcwsim/iq.py: z = a z0 + b conj(z0) + c, c = gamma + j kappa)."""
    ci, cq = _as_chain(chain_i, "chain_i"), _as_chain(chain_q, "chain_q")
    f = np.atleast_1d(np.asarray(f_hz, dtype=float))
    a, b = complex(a), complex(b)
    if not (np.isfinite(a) and np.isfinite(b)) or a == 0:
        raise ValueError("a must be finite and non-zero, b finite")
    hi, hq = _h_signed(ci, f), _h_signed(cq, f)
    s, d = hi + hq, hi - hq
    des = 0.5 * (a * s + np.conj(b) * d)
    img = 0.5 * (np.conj(a) * np.conj(d) + b * np.conj(s))
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.abs(img) ** 2 / np.abs(des) ** 2
        ratio_db = 10.0 * np.log10(ratio)
    h0i = complex(_h_signed(ci, [0.0])[0])
    h0q = complex(_h_signed(cq, [0.0])[0])
    dc = h0i * float(gamma_v) + 1j * h0q * float(kappa_v)
    return IQLineResponse(frequency_hz=_ro(f), h_i=_ro(hi), h_q=_ro(hq), coefficient_a=a, coefficient_b=b,
                          desired_factor=_ro(des), image_factor=_ro(img), image_ratio=_ro(ratio),
                          image_ratio_db=_ro(ratio_db), image_ratio_mixer=abs(b) ** 2 / abs(a) ** 2, dc_v=dc)


def image_ratio(chain_i, chain_q, f_hz, a=1.0, b=0.0):
    """Image-to-desired power ratio after the two chains at the signed frequency f_hz (array). Ideal mixer (a = 1,
    b = 0): |H_I - H_Q|^2 / |H_I + H_Q|^2; general: |a (H_I - H_Q) + conj(b) (H_I + H_Q)|^2 / |a (H_I + H_Q) +
    conj(b) (H_I - H_Q)|^2 (mixer and filter images combine as amplitudes). SYNTHETIC; deterministic_transfer."""
    return iq_line_response(chain_i, chain_q, f_hz, a, b).image_ratio


# ------------------------------------------------------------------------------------------------- filter_iq
@dataclass(frozen=True, eq=False)
class TargetLinePrediction:
    """Steady-state composed prediction for one stationary target line (R6.0-11). SYNTHETIC. frequency_hz: signed
    frequency of the target's z0 line on the constant-beat segments (median of the Stage 5 values outside
    transitions); response: IQLineResponse at that frequency; amplitude_v: |A| of z0 (V) on those segments.
    At frequency_hz = 0 (CW, stationary target) the desired and image "lines" coincide at DC: only their sum is
    observable, so response.image_ratio there is an algebraic quantity, not a measurable image suppression (review
    R6.3-08); the composed steady state (their sum) is still correct."""
    name: str
    frequency_hz: float
    amplitude_v: float
    response: IQLineResponse
    label: str = LABEL


@dataclass(frozen=True, eq=False)
class IQFiltered:
    """Filtered quadrature pair (difference region incl. the configured offsets). SYNTHETIC.

    i, q: ChainOutput of the two physical branch voltages; complex_output_v = I' + j Q' (representation; NaN where
    either branch is masked); predictions: one TargetLinePrediction per target; dc_prediction_v = H_I(0) gamma +
    j H_Q(0) kappa (offsets only; leakage DC lines are not predicted here); predicted_complex_steady_v (kind
    deterministic_value): sum_i [desired_factor_i z0_i(t) + image_factor_i conj(z0_i(t))] + dc_prediction_v, with
    z0_i(t) = target_desired_component_v[i] / a (Stage 5), valid only on constant-frequency segments long after the
    last boundary (transients and leakage lines excluded; prediction_window marks the instants at which every target
    is out of transition and on its constant-beat line; the transient after the start of such a run is NOT removed
    from prediction_window). steady_window (indicator, review R6.3-05): prediction_window minus, after the start of
    every run (window entry, a declared boundary of either branch, or the sample after a masked one), the DERIVED
    memory horizon steady_horizon_s = max over I, Q of memory_horizon(chain_norms(chain), 2 U_b, steady_epsilon_v)
    (U_b = declared input_sup_v of the branch, which bounds both the record and the line + offset input); on it the
    transient of the TRUE chain output is <= steady_epsilon_v (default output_tolerance_v), so |output -
    prediction| <= steady_epsilon_v + output_error_bound_v there when prediction_complete. prediction_complete
    (indicator, review R6.3-04): False when the Stage 5 configuration has leakage difference lines (A_hat > 0),
    which are filtered in i/q but are NOT in predicted_complex_steady_v; prediction_omitted names them.
    declared: the DERIVED input bounds per branch; excluded_regions: the IF regions NOT filtered and NOT bounded here
    (named, never dropped silently)."""
    i: ChainOutput
    q: ChainOutput
    complex_output_v: np.ndarray
    predictions: tuple
    dc_prediction_v: complex
    predicted_complex_steady_v: np.ndarray
    prediction_window: np.ndarray
    steady_window: np.ndarray
    steady_horizon_s: float
    prediction_complete: bool
    prediction_omitted: tuple
    coefficient_a: complex
    coefficient_b: complex
    coefficient_c_v: complex
    image_ratio_mixer: float
    declared: MappingProxyType
    excluded_regions: tuple
    validity_note: str
    units: MappingProxyType = UNITS
    kinds: MappingProxyType = KINDS
    conventions: MappingProxyType = CONVENTIONS
    label: str = LABEL
    scope: str = SCOPE


def _cell_bounds(t, rows, trans):
    """Per-cell (L_cell, K_cell) (V/s, V/s^2; length N - 1) from the 6.2a section 4.3 closed forms (reused through
    the public Constituent fields): L = sum |k| A_hat (w + r), K = sum |k| A_hat (w^2 + Omega_dot + 2 r w + r2), with
    w the outside ceiling, or max(inside, outside) on a cell that meets the constituent's transition set
    (positive-length intersection, 6.2a rule (i) of section 5.2)."""
    N1 = t.shape[0] - 1
    Lc = np.zeros(max(N1, 0))
    Kc = np.zeros(max(N1, 0))
    if N1 <= 0:
        return Lc, Kc
    lo, hi = t[:-1], t[1:]
    for c, ivs in zip(rows, trans):
        meet = np.zeros(N1, dtype=bool)
        for a_, z in ivs:
            k0 = int(np.searchsorted(hi, a_, side="right"))
            k1 = int(np.searchsorted(lo, z, side="left"))
            if k1 > k0:
                meet[k0:k1] = True
        w_out = c.omega_ceiling_out
        w_in = max(c.omega_ceiling_in, c.omega_ceiling_out)
        kt = lambda w: abs(c.k) * c.A_hat * (w * w + c.omega_dot + 2.0 * c.r * w + c.r2)
        lt = lambda w: abs(c.k) * c.A_hat * (w + c.r)
        Kc += np.where(meet, kt(w_in), kt(w_out))
        Lc += np.where(meet, lt(w_in), lt(w_out))
    return Lc, Kc


def _steady_window(t, window, masked, boundaries, horizon_s):
    """Indicator: window & ~masked & (t - s_run >= horizon_s), s_run = start of the current run; a run (re)starts at
    a window entry, at the first sample after a declared boundary b in (t_{k-1}, t_k], and after a masked sample."""
    N = t.shape[0]
    bnd = np.array(sorted(boundaries), dtype=float)
    cnt = np.searchsorted(bnd, t, side="right")
    restart = window.copy()
    if N > 1:
        restart[1:] &= ~window[:-1] | masked[:-1] | (cnt[1:] > cnt[:-1])
    start_idx = np.maximum.accumulate(np.where(restart, np.arange(N), -1))
    steady = window & ~masked & (start_idx >= 0)
    if np.any(steady):
        steady[steady] = (t[steady] - t[start_idx[steady]]) >= horizon_s
    return steady


def filter_iq(chain_i, chain_q, stage5_result, *, initial_state="rest", period_s=None, output_tolerance_v,
              include_offsets=True, memory_epsilon_v=None, warm_up_epsilon_v=None,
              steady_epsilon_v=None) -> IQFiltered:
    """Filter a Stage 5 quadrature-mixer result (Stage5Config.iq set) with two IF chains. SYNTHETIC.

    Inputs (R6.0-03): the physical branch voltages signal.i_difference_v (+ gamma) and signal.q_difference_v
    (+ kappa) (include_offsets=True: the configured offsets are physical DC voltages at the IF output plane and part
    of the difference region, R6.0-02); complex_difference_v is a representation and is not filtered. Sample classes
    as 6.2a section 4.2: undefined = out_of_domain_any, or not uncertain and (domain_defined_all False or a non-finite
    value); uncertain = the Stage 5 uncertain flag (bridged from the valid neighbours). Declared input bounds
    (DERIVED configuration closed forms of 6.2a section 4.3, read through if_chain.constituents / transition_set):
    U = sum |k| A_hat (+ |offset|), U' = sum |k| A_hat (max ceiling + r), per-cell K_cell, boundaries = the ends of
    every difference-region transition set, e_in = max difference_error_bound_v + 2 eps (sum |k| A_hat + |offset|)
    (rounding of the offset addition).
    steady_epsilon_v (default output_tolerance_v): transient level that defines steady_window (see IQFiltered).
    Scope: stationary targets; sawtooth or CW; refused otherwise (moving targets, triangle, SFCW: 6.2b / 6.6)."""
    ci, cq = _as_chain(chain_i, "chain_i"), _as_chain(chain_q, "chain_q")
    st_eps = (_real_scalar(output_tolerance_v, "output_tolerance_v", positive=True) if steady_epsilon_v is None
              else _real_scalar(steady_epsilon_v, "steady_epsilon_v", positive=True))
    r = stage5_result
    cfg = getattr(r, "config", None)
    if cfg is None or getattr(cfg, "iq", None) is None or getattr(r, "architecture", None) != "iq":
        raise ValueError("filter_iq needs a Stage 5 quadrature-mixer result (Stage5Config.iq set); the real channel "
                         "is if_chain.propagate (one filter) or propagate_chain on its samples")
    c3 = cfg.stage4.stage3
    for i, spec in enumerate(c3.targets):
        if float(spec.velocity_mps) != 0.0:
            raise ValueError(f"filter_iq: target {i} moves ({spec.velocity_mps!r} m/s); moving targets in I/Q are "
                             f"not supported in 6.3 (non-affine beat phase: 6.2b moving-target propagation, "
                             f"integrated in 6.6)")
    w = c3.waveform
    if isinstance(w, _wf.CWWaveform):
        wkind = "cw"
    elif isinstance(w, _wf.LinearFMWaveform) and w.cfg.waveform == "sawtooth":
        wkind = "sawtooth"
    else:
        raise ValueError("filter_iq supports sawtooth FMCW and CW only; triangle and SFCW belong to 6.2b / 6.6")
    sig = r.signal
    tg = sig.targets
    t = np.asarray(r.t_s, dtype=np.float64)
    a, b = complex(tg.coefficient_a), complex(tg.coefficient_b)
    cdc = complex(sig.dc_component_v)
    gam, kap = (cdc.real, cdc.imag) if include_offsets else (0.0, 0.0)
    dda = np.asarray(r.domain_defined_all, dtype=bool)
    ood = np.asarray(r.out_of_domain_any, dtype=bool)
    s5unc = np.asarray(r.uncertain, dtype=bool)
    cons = _ic.constituents(r)
    leak_lines = sorted({c.name for c in cons if c.region == "d" and c.A_hat > 0.0
                         and str(c.derivation.get("source", "")).startswith("leakage:")})
    outs = {}
    decl = {}
    for br, arr, ebarr, off, chain in (("I", sig.i_difference_v, sig.i_difference_error_bound_v, gam, ci),
                                       ("Q", sig.q_difference_v, sig.q_difference_error_bound_v, kap, cq)):
        rows = [c for c in cons if c.region == "d" and c.branch == br]
        trans = [_ic.transition_set(r, c) for c in rows]
        U_d = math.fsum(abs(c.k) * c.A_hat for c in rows)
        Lc, Kc = _cell_bounds(t, rows, trans)
        bset = sorted({float(x) for ivs in trans for iv in ivs for x in iv})
        u = np.asarray(arr, dtype=np.float64) + off
        # 6.2a section 4.2 classification: undefined = out_of_domain_any, or not uncertain and (domain_defined_all
        # False or non-finite); uncertain = uncertain flag (and not out of domain)
        und = ood | (~s5unc & (~dda | ~np.isfinite(u)))
        unc = s5unc & ~ood
        u = np.where(und | unc, np.nan, u)
        finite = np.isfinite(u)
        eb = np.asarray(ebarr, dtype=np.float64)
        e_in = (float(np.max(eb[finite])) if np.any(finite) else 0.0) + 2.0 * EPS * (U_d + abs(off))
        U = U_d + abs(off)
        decl[br] = MappingProxyType({"input_sup_v": U,
                                     "lipschitz_max_v_per_s": float(np.max(Lc)) if Lc.size else 0.0,
                                     "curvature_min_v_per_s2": float(np.min(Kc)) if Kc.size else 0.0,
                                     "curvature_max_v_per_s2": float(np.max(Kc)) if Kc.size else 0.0,
                                     "input_error_bound_v": e_in, "boundaries": tuple(bset), "offset_v": off,
                                     "status": "DERIVED (6.2a section 4.3 closed forms via if_chain.constituents)"})
        outs[br] = propagate_chain(chain, t, u, initial_state=initial_state, period_s=period_s, boundaries=bset,
                                   uncertain=unc, input_sup_v=U, input_lipschitz_v_per_s=Lc, curvature_v_per_s2=Kc,
                                   input_error_bound_v=e_in, output_tolerance_v=output_tolerance_v,
                                   memory_epsilon_v=memory_epsilon_v, warm_up_epsilon_v=warm_up_epsilon_v)
    oi, oq = outs["I"], outs["Q"]
    z = np.where(oi.masked | oq.masked, np.nan + 0j, oi.output_v + 1j * oq.output_v)
    # steady-state composed prediction per target
    fdes = np.atleast_2d(np.asarray(tg.target_desired_frequency_hz, dtype=float))
    intr = np.atleast_2d(np.asarray(tg.in_transition, dtype=bool))
    zdes = np.atleast_2d(np.asarray(tg.target_desired_component_v, dtype=complex))
    preds = []
    zss = np.zeros(t.shape, dtype=complex)
    window = np.ones(t.shape, dtype=bool)
    for i in range(fdes.shape[0]):
        ok = np.isfinite(fdes[i]) & ~intr[i]
        if not np.any(ok):
            raise ValueError(f"filter_iq: target {i} has no constant-beat instant in the record")
        f_i = float(np.median(fdes[i][ok]))
        on_line = ok & (np.abs(fdes[i] - f_i) <= 1e-9 * max(1.0, abs(f_i)))
        window &= on_line
        z0 = zdes[i] / a
        amp = float(np.median(np.abs(z0[on_line & np.isfinite(z0)])))
        resp = iq_line_response(ci, cq, [f_i], a, b, gam, kap)
        preds.append(TargetLinePrediction(name=f"target{i + 1}", frequency_hz=f_i, amplitude_v=amp, response=resp))
        zss = zss + resp.desired_factor[0] * z0 + resp.image_factor[0] * np.conj(z0)
    dc_pred = iq_line_response(ci, cq, [0.0], a, b, gam, kap).dc_v
    zss = zss + dc_pred
    # steady window (review R6.3-05): runs of prediction_window restarted at a declared boundary of either branch
    # and after a masked sample; drop the first steady_horizon_s of every run
    tau_st = max(memory_horizon(chain_norms(ch_), 2.0 * decl[br_]["input_sup_v"], st_eps)
                 for br_, ch_ in (("I", ci), ("Q", cq)))
    steady = _steady_window(t, window, oi.masked | oq.masked,
                            set(decl["I"]["boundaries"]) | set(decl["Q"]["boundaries"]), tau_st)
    excluded = ("u: fundamental region (LO / RF feedthrough at ~f0: signal.feedthrough_i_v, feedthrough_q_v) - not "
                "filtered and not bounded here (6.6)",
                "s: sum region (~2 f0: signal.i_sum_v, q_sum_v, leakage sum terms) - not filtered and not bounded "
                "here (6.6; for a single filter: if_chain.residual_bounds)",
                "leakage difference lines are filtered (part of i/q_difference_v) but have no line prediction here "
                "(prediction_complete False when present)")
    note = ("SYNTHETIC. Filtered physical branch voltages of the difference region (with the configured offsets when "
            "include_offsets). Bounds: see ChainOutput.validity_note; declared inputs DERIVED from the configuration "
            "(6.2a closed forms). Predictions are steady-state values on constant-beat segments; R5.4-01 OPEN: an "
            "HPF removes DC from leakage, self-mixing and offsets alike and does not attribute it. steady_window "
            "excludes the DERIVED memory horizon after every run start.")
    if leak_lines:
        note += (" prediction_complete = False: predicted_complex_steady_v EXCLUDES the leakage difference lines "
                 f"{tuple(leak_lines)!r}, which ARE in the filtered output; do not overlay the two as equal.")
    return IQFiltered(i=oi, q=oq, complex_output_v=_ro(z), predictions=tuple(preds), dc_prediction_v=dc_pred,
                      predicted_complex_steady_v=_ro(zss), prediction_window=_ro(window),
                      steady_window=_ro(steady), steady_horizon_s=float(tau_st),
                      prediction_complete=not leak_lines, prediction_omitted=tuple(leak_lines), coefficient_a=a,
                      coefficient_b=b, coefficient_c_v=cdc, image_ratio_mixer=abs(b) ** 2 / abs(a) ** 2,
                      declared=MappingProxyType(decl), excluded_regions=excluded, validity_note=note)


# ------------------------------------------------------------------------------------------------- AC coupling
def dc_residual(chain) -> float:
    """Steady-state DC transfer H_chain(0) (exactly 0 when the chain has an HPF). SYNTHETIC; deterministic_transfer."""
    ch = _as_chain(chain)
    return float(_cc.chain_response(ch, [0.0]).h[0].real)


def first_order_settling(fc_hz) -> MappingProxyType:
    """First-order DC block (RC high-pass), unit input step: s(t) = e^{-t/tau}, tau = 1/(2 pi f_c) (PROVEN closed
    form). Residual 10 % at tau ln 10 (2.303 tau), 1 % at tau ln 100 (4.605 tau) (Boric-Lubecke 2.3 tau / 4.6 tau).
    SYNTHETIC."""
    fc = _real_scalar(fc_hz, "fc_hz", positive=True)
    tau = 1.0 / (TWO_PI * fc)
    return MappingProxyType({"tau_s": tau, "t_10pct_s": tau * math.log(10.0), "t_1pct_s": tau * math.log(100.0),
                             "kind": "deterministic_value", "label": LABEL})


def chain_step_response(chain, t_s) -> np.ndarray:
    """Unit-step response of the chain (mixer plane), exact closed form s(t) = D + C A^{-1} (e^{A t} - I) B for t >= 0
    (A Hurwitz), 0 for t < 0, with the combined_state_space realization (expm per instant). SYNTHETIC;
    deterministic_value (floating-point evaluation)."""
    ch = _as_chain(chain)
    ss = _cc.combined_state_space(ch, "mixer")
    A, B, C, D = np.asarray(ss.A), np.asarray(ss.B), np.asarray(ss.C), float(ss.D)
    t = np.atleast_1d(np.asarray(t_s, dtype=float))
    out = np.zeros(t.shape)
    if A.shape[0] == 0:
        return np.where(t >= 0.0, D, 0.0)
    Ainv_B = np.linalg.solve(A, B)
    CAinv = C @ np.linalg.inv(A)
    for k, tk in enumerate(t):
        if tk >= 0.0:
            out[k] = D + CAinv @ (_expm(A * tk) @ B) - C @ Ainv_B
    return out


def step_settling(chain, levels=(0.10, 0.01), horizon_s=None, n_grid=20001, reference="peak") -> MappingProxyType:
    """Descriptive settling of the chain step response: t(level) = last instant on a dense grid (refined by
    bisection between the grid points around it) with |s(t) - s(inf)| > level * ref. reference="peak" (default):
    ref = sup of |s| on the grid (= |D| = 1 for a unit RC high-pass; for a low-pass with overshoot it is the PEAK, not
    the final value); reference="final": ref = |s(inf)| (refused when s(inf) = 0, e.g. any chain with an HPF). The
    result carries reference_definition (review R6.3-11). Kind estimate (grid-based). SYNTHETIC."""
    ch = _as_chain(chain)
    norms = chain_norms(ch)
    s_inf = dc_residual(ch)
    if horizon_s is None:
        sig = max(float(np.max(s["theta_s"])) for s in norms.sections) if norms.n_sections else -1.0
        horizon_s = 40.0 * max(norms.n_sections, 1) / abs(sig)
    tg = np.linspace(0.0, float(horizon_s), int(n_grid))
    s = chain_step_response(ch, tg)
    if reference == "peak":
        ref = float(np.max(np.abs(s)))
        rdef = "peak: sup_t |s(t)| on the grid"
    elif reference == "final":
        if s_inf == 0.0:
            raise ValueError("step_settling: reference='final' needs s(inf) != 0 (the chain blocks DC)")
        ref = abs(s_inf)
        rdef = "final: |s(inf)| = |H(0)|"
    else:
        raise ValueError("reference must be 'peak' or 'final'")
    res = {"reference": ref, "reference_definition": rdef, "s_inf": s_inf, "horizon_s": float(horizon_s),
           "kind": "estimate", "label": LABEL}
    for lev in levels:
        viol = np.abs(s - s_inf) > lev * ref
        if not np.any(viol):
            res[f"t_{lev:g}"] = 0.0
            continue
        k = int(np.flatnonzero(viol)[-1])
        if k == tg.shape[0] - 1:
            res[f"t_{lev:g}"] = math.inf
            continue
        lo, hi = tg[k], tg[k + 1]
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if abs(chain_step_response(ch, [mid])[0] - s_inf) > lev * ref:
                lo = mid
            else:
                hi = mid
        res[f"t_{lev:g}"] = hi
    return MappingProxyType(res)


# ------------------------------------------------------------------------------------------------- CW respiration
@dataclass(frozen=True, eq=False)
class RespirationPrediction:
    """Jacobi-Anger line spectrum of a CW baseband with sinusoidal displacement and its steady-state change by a
    chain (D3.2, D-5). SYNTHETIC. Model: z(t) = A exp(j beta sin(2 pi f_r t)) = A sum_n J_n(beta) e^{j n w_r t};
    I = Re z, Q = Im z (physical branch voltages of an ideal quadrature CW receiver; a real CW receiver has I only).
    Real-signal phasors x(t) = sum_{n >= 0} Re(c_n e^{j n w_r t}): c_0 = Re(A J_0), c_n = A J_n + conj(A) J_{-n}
    (I); the same with A -> -j A (Q). Filtered: c'_n = H(n f_r) c_n (steady state). amplitude_ratio = |H(n f_r)|,
    phase_change_rad = arg H(n f_r) (continuous branch of chain_response); it is undefined (NaN) where H(n f_r) = 0,
    e.g. at n = 0 with a DC block (HPF), where amplitude_ratio = 0 (review R6.3-07; not a numerical failure).
    truncation_bound_v >= |omitted harmonics|
    at the output: 2 |A| sup|H| sum_{n > N} (beta/2)^n / n! with sup|H| <= ||h||_TV upper (PROVEN: |J_n(x)| <=
    (|x|/2)^n / n!)."""
    harmonics: np.ndarray
    frequency_hz: np.ndarray
    bessel: np.ndarray
    c_i: np.ndarray
    c_q: np.ndarray
    h: np.ndarray
    c_i_filtered: np.ndarray
    c_q_filtered: np.ndarray
    amplitude_ratio: np.ndarray
    phase_change_rad: np.ndarray
    truncation_bound_v: float
    beta_rad: float
    amplitude_v: complex
    f_r_hz: float
    label: str = LABEL
    kinds: MappingProxyType = KINDS
    units: MappingProxyType = UNITS

    def waveforms(self, t_s, filtered=True):
        """(I(t), Q(t)) of the truncated line sum at t_s (s); filtered=True: the steady-state chain output."""
        t = np.asarray(t_s, dtype=float)
        ph = np.exp(1j * TWO_PI * self.f_r_hz * np.multiply.outer(t, self.harmonics))
        ci = self.c_i_filtered if filtered else self.c_i
        cq = self.c_q_filtered if filtered else self.c_q
        return np.real(ph @ ci), np.real(ph @ cq)


def _bessel_tail(x, N):
    """Upper bound of sum_{n > N} x^n / n! (x >= 0): x^{N+1}/(N+1)! / (1 - x/(N+2)) when N + 2 > x."""
    if N + 2 <= x:
        return math.inf
    lead = math.exp((N + 1) * math.log(x) - math.lgamma(N + 2)) if x > 0 else 0.0
    return lead / (1.0 - x / (N + 2))


def cw_respiration_prediction(chain, *, beta_rad, amplitude_v, f_r_hz, n_max=None,
                              truncation_tol=1e-12) -> RespirationPrediction:
    """Per-harmonic prediction of a sinusoidal-displacement CW baseband through `chain` (LPF only vs LPF + HPF: call
    it once per chain). beta_rad = 4 pi d / lambda (peak phase deviation); amplitude_v = complex A (static phase
    included); f_r_hz: respiration-like frequency. n_max None: the smallest N with truncation_bound_v <=
    truncation_tol |A|. SYNTHETIC; a local Jacobi-Anger helper (if_motion is not imported; 6.6 cross-links)."""
    ch = _as_chain(chain)
    beta = _real_scalar(beta_rad, "beta_rad")
    fr = _real_scalar(f_r_hz, "f_r_hz", positive=True)
    A = complex(amplitude_v)
    if not np.isfinite(A):
        raise ValueError("amplitude_v must be finite")
    supH = chain_norms(ch).tv_upper
    x = beta / 2.0
    if n_max is None:
        N = 0
        while _bessel_tail(x, N) * 2.0 * abs(A) * supH > truncation_tol * max(abs(A), 1e-300) and N < 10000:
            N += 1
    else:
        N = int(n_max)
        if N < 0:
            raise ValueError("n_max must be >= 0")
    n = np.arange(N + 1)
    Jp = _jv(n, beta)
    Jm = _jv(-n, beta)

    def phasors(Ac):
        c = Ac * Jp + np.conj(Ac) * Jm
        c = c.astype(complex)
        c[0] = (Ac * Jp[0]).real
        return c

    ci = phasors(A)
    cq = phasors(-1j * A)
    f = n * fr
    resp = _cc.chain_response(ch, f)
    h = resp.h
    trunc = 2.0 * abs(A) * supH * _bessel_tail(x, N)
    return RespirationPrediction(harmonics=_ro(n), frequency_hz=_ro(f), bessel=_ro(Jp), c_i=_ro(ci), c_q=_ro(cq),
                                 h=_ro(h), c_i_filtered=_ro(h * ci), c_q_filtered=_ro(h * cq),
                                 amplitude_ratio=_ro(np.abs(h)), phase_change_rad=_ro(resp.phase_rad),
                                 truncation_bound_v=float(trunc), beta_rad=beta, amplitude_v=A, f_r_hz=fr)


# ------------------------------------------------------------------------------------------------- STC (optional)
def stc_prediction(chain, range_m, *, beat_hz_per_m, amplitude_ref_v, range_ref_m) -> MappingProxyType:
    """D3.3 EXAMPLE (optional): point-target beat amplitude A(R) = amplitude_ref_v (range_ref_m / R)^2 at f_b =
    beat_hz_per_m R (|f_D| << S tau assumed), after the chain: |H(f_b)| A(R). A second-order high-pass well below
    its corner has |H| ~ (f/f_c)^2, so the output is flat in R there (physical direction: gain RISING with f_b; the
    Jankiraman -12 / +12 dB/oct sign contradiction is recorded, not resolved). Returns R, f_b, A_in, A_out and the
    output spread max/min (dB). SYNTHETIC; deterministic_value."""
    ch = _as_chain(chain)
    R = np.atleast_1d(np.asarray(range_m, dtype=float))
    if np.any(~np.isfinite(R)) or np.any(R <= 0.0):
        raise ValueError("range_m must be finite and > 0")
    k = _real_scalar(beat_hz_per_m, "beat_hz_per_m", positive=True)
    A0 = _real_scalar(amplitude_ref_v, "amplitude_ref_v", positive=True)
    R0 = _real_scalar(range_ref_m, "range_ref_m", positive=True)
    fb = k * R
    a_in = A0 * (R0 / R) ** 2
    a_out = np.abs(_cc.chain_response(ch, fb).h) * a_in
    spread = 20.0 * math.log10(float(np.max(a_out)) / float(np.min(a_out)))
    return MappingProxyType({"range_m": _ro(R), "beat_hz": _ro(fb), "amplitude_in_v": _ro(a_in),
                             "amplitude_out_v": _ro(a_out), "spread_out_db": spread,
                             "spread_in_db": 20.0 * math.log10(float(np.max(a_in)) / float(np.min(a_in))),
                             "kind": "deterministic_value", "label": LABEL,
                             "note": "EXAMPLE; point targets (R^-2 voltage, R^-4 power), |f_D| << S tau"})
