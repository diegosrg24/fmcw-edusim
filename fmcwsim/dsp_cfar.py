"""Stage 8 (DSP, increment 8.x) - cell-averaging CFAR (CA-CFAR) detection core on a 1-D or 2-D POWER array. SYNTHETIC.

PURE MATH. No radar objects, no I/O, no Stage 7 objects: the caller passes a real, non-negative power array (for
example |X[k]|^2 of a DFT or of a range-Doppler map) and gets thresholds and detections back. Whether the input is
certified (Stage 7 flags) is the caller's business (the Stage 8 wrappers carry `input_certified`); this module only
refuses what it cannot handle.

WHAT IT IS. Cell-averaging CFAR only. For a cell under test (CUT) the noise level is estimated by the MEAN of N
TRAINING cells around it (a window of guard cells right around the CUT is excluded), and the CUT is declared a
detection when
        power[CUT] > T = alpha * (sum of the training cells) / N,         alpha = N (P_fa^(-1/N) - 1).
NOT here: OS-, GO-, SO-CFAR, clutter models, detection probability P_d, target fluctuation models, any claim about the
physical scene.

STATISTICAL ASSUMPTIONS (the only situation in which P_fa is the design value; HYPOTHESES, not facts about any record)
  H0-a  the N training cells and the CUT are INDEPENDENT and IDENTICALLY distributed;
  H0-b  each cell is EXPONENTIALLY distributed (mean mu, unknown but common) = the square law |z|^2 of a circular complex
        Gaussian sample: P(cell > x) = exp(-x / mu);
  H0-c  no target (and no sidelobe, leakage, clutter or interferer) inside the training window; the CUT holds noise
        only for the design P_fa (H0);
  H0-d  the CUT is not one of the training cells (guard cells absorb the target's own spread).
DERIVATION of alpha (DERIVED in-project; exact under H0-a..d): with Z = (1/N) sum of the training cells and G = N Z/mu ~
Gamma(N, 1), P_fa = P(x > alpha Z) = E[exp(-alpha Z / mu)] = E[exp(-(alpha/N) G)] = (1 + alpha/N)^(-N), the moment-
generating function of the Gamma law; solving gives alpha = N (P_fa^(-1/N) - 1). Equivalently x N / G ~ F(2, 2N) and
P_fa = P(F(2, 2N) > alpha) (an independent route used in the tests). The result does not depend on mu: that is the
'constant false alarm rate'. alpha -> -ln(P_fa) as N -> infinity (known-noise threshold); `threshold_excess_db` is that
threshold-factor excess in dB. It is NOT the P_d-based 'CFAR loss' of the textbooks (that needs a target model).
NOT ASSUMED. P_fa on windowed or coloured noise (adjacent DFT cells of a windowed record are CORRELATED: H0-a fails),
on non-Gaussian noise, with several targets in the training window (the second target is MASKED: the first one raises the
estimate and the threshold: the known CA-CFAR limitation, demonstrated in the tests, not hidden) or at the array edge
with an unequal window. Any measured deviation from the design P_fa is EMPIRICAL.

EDGE HANDLING (stated, never silent). `edge='not_evaluated'` (default): a CUT whose complete training window does not fit
in the array, or contains an invalid (masked) cell, is NOT_EVALUATED (`evaluated` False, threshold NaN, detection False:
read `evaluated`). `edge='truncate'`: the training window is clipped to the array and to the valid cells, N_eff = number of
valid training cells actually used (>= `min_train`), alpha is recomputed for N_eff so the design P_fa stays exact for iid
noise, and the cell is flagged `truncated`. A one-sided window at the edge is a SPECIAL CASE of H0 (still exact for iid
noise) but is more exposed to a target inside the window. MASKED cells are never filled or interpolated: they simply do not
count (`valid` False).

WINDOW GEOMETRY. 1-D: `n_train` training cells per side, `n_guard` guard cells per side, N = 2 n_train. 2-D: per-axis
half-widths; the outer window has half-widths H_k = n_guard_k + n_train_k and the guard window G_k = n_guard_k, the
training cells are the rectangle ring (outer minus guard), N = prod(2 H_k + 1) - prod(2 G_k + 1).

NUMERICS. O(n): window sums come from prefix sums (integral image), independent of the window size. The prefix sums are
formed in chunks of at least 512 cells / 8 window heights (so a strong target does not contaminate the sums of distant cells); the rigorous first-order
bound of recursive summation of non-negative terms (|error| <= gamma_k times the chunk total, gamma_k = k u / (1 - k u),
k the number of cells accumulated in the two cumulative sums, u = 2^-53), times 2 boxes x 4 corners, is returned per cell
(`sum_error_bound`, in power units); the call is REFUSED (parameter 'sum_rtol') when that bound exceeds `sum_rtol` times
the training sum of an evaluated cell (default 1e-3: a relative threshold error e moves P_fa by about alpha e / (1 + alpha / N)
relative, so at most a few percent in the worst case for the default). The bound is a worst case, pessimistic by roughly the
number of accumulated cells; the typical error is orders of magnitude smaller. A 100 dB strong cell is accepted, a 120 dB one is
refused unless sum_rtol is raised explicitly. For integer-valued power below 2^53 / n the sums are exact. The threshold is
alpha * (training_sum / N_eff) with training_sum clamped at 0 (rounding can make an exact 0 slightly negative).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

_U = 2.0 ** -53                                   # unit roundoff of float64
EDGE_MODES = ("not_evaluated", "truncate")
SUM_RTOL_DEFAULT = 1.0e-3
NOISE_ASSUMPTIONS = (
    "independent identically distributed EXPONENTIAL cells (square law of circular complex Gaussian noise)",
    "training window free of targets, sidelobes, leakage, clutter and interferers (no masking)",
    "CUT noise-only with the same mean as the training cells (design P_fa is the H0 false-alarm probability per CUT)",
    "P_fa on windowed or coloured noise is NOT assumed (adjacent cells of a windowed DFT are correlated); deviations EMPIRICAL",
)
VALIDITY_NOTE = ("CA-CFAR only; exact P_fa = design value for iid exponential cells only; masking of a second target by "
                 "the training cells is a property of the method; no clutter model, no P_d")


class Stage8Refusal(ValueError):
    """A case the CA-CFAR core does not support or an invalid parameter. `parameter` names the offending parameter."""

    def __init__(self, parameter: str, message: str):
        super().__init__(f"{parameter}: {message}")
        self.parameter = parameter


# ----------------------------------------------------------------------------------------------- scalar relations
def _pfa(pfa):
    if isinstance(pfa, bool) or not isinstance(pfa, (int, float, np.integer, np.floating)):
        raise Stage8Refusal("pfa", f"must be a real number in (0, 1), got {pfa!r}")
    p = float(pfa)
    if not (0.0 < p < 1.0) or not math.isfinite(p):
        raise Stage8Refusal("pfa", f"must be in (0, 1), got {pfa!r}")
    return p


def _n_int(n, name):
    arr = np.asarray(n)
    if arr.dtype == bool or not np.issubdtype(arr.dtype, np.integer):
        raise Stage8Refusal(name, f"must be integer(s) >= 1, got {n!r}")
    if np.any(arr < 1):
        raise Stage8Refusal(name, "must be >= 1")
    return arr.astype(np.int64)


def ca_cfar_alpha(n_train, pfa):
    """alpha = N (P_fa^(-1/N) - 1) (threshold factor on the MEAN of the N training cells; exact for iid exponential cells).
    Evaluated as N expm1(-ln(P_fa) / N). `n_train` an integer >= 1 or an integer array. Refuses a non-finite result."""
    n = _n_int(n_train, "n_train")
    p = _pfa(pfa)
    with np.errstate(over="ignore"):
        a = n * np.expm1(-math.log(p) / n)
    if not np.all(np.isfinite(a)):
        raise Stage8Refusal("pfa", "alpha is not finite for this (n_train, pfa)")
    return float(a) if a.ndim == 0 else a


def ca_cfar_pfa(n_train, alpha):
    """P_fa = (1 + alpha/N)^(-N): the exact false-alarm probability for iid exponential cells, inverse of `ca_cfar_alpha`."""
    n = _n_int(n_train, "n_train")
    a = np.asarray(alpha, dtype=float)
    if not np.all(np.isfinite(a)) or np.any(a < 0):
        raise Stage8Refusal("alpha", "must be finite and >= 0")
    p = np.exp(-n * np.log1p(a / n))
    return float(p) if p.ndim == 0 else p


def threshold_excess_db(n_train, pfa):
    """10 log10(alpha / (-ln P_fa)) [dB]: how much larger the estimated-noise threshold factor is than the known-noise factor
    -ln(P_fa) (the N -> infinity limit). A threshold-factor excess; NOT the P_d-based CFAR loss (no target model here)."""
    a = ca_cfar_alpha(n_train, pfa)
    return 10.0 * np.log10(a / (-math.log(_pfa(pfa))))


# ----------------------------------------------------------------------------------------------- result
def _ro(a):
    a = np.array(a, copy=True)
    a.setflags(write=False)
    return a


@dataclass(frozen=True)
class CfarResult:
    """CA-CFAR output. Arrays have the shape of the input. Where `evaluated` is False the cell is NOT_EVALUATED: threshold /
    noise_estimate / alpha / sum_error_bound are NaN, n_train_eff is 0 and detections is False (read `evaluated`)."""
    detections: np.ndarray            # bool
    evaluated: np.ndarray             # bool
    threshold: np.ndarray             # power units; alpha * noise_estimate
    noise_estimate: np.ndarray        # power units; mean of the N_eff valid training cells
    n_train_eff: np.ndarray           # int64
    alpha: np.ndarray                 # 1
    truncated: np.ndarray             # bool: evaluated with N_eff < N_nominal
    sum_error_bound: np.ndarray       # power units, rigorous first-order worst case of the training SUM
    pfa: float
    n_train_nominal: int
    edge: str
    window: dict = field(default_factory=dict)
    assumptions: tuple = NOISE_ASSUMPTIONS
    validity_note: str = VALIDITY_NOTE

    def __post_init__(self):
        for name in ("detections", "evaluated", "threshold", "noise_estimate", "n_train_eff", "alpha", "truncated",
                     "sum_error_bound"):
            object.__setattr__(self, name, _ro(getattr(self, name)))

    @property
    def n_detections(self) -> int:
        return int(np.count_nonzero(self.detections))

    @property
    def n_evaluated(self) -> int:
        return int(np.count_nonzero(self.evaluated))


# ----------------------------------------------------------------------------------------------- parameter checks
def _halfwidths(value, ndim, name, *, minimum):
    if isinstance(value, (bool, np.bool_)):
        raise Stage8Refusal(name, f"must be an integer >= {minimum} (or one per axis), got {value!r}")
    if isinstance(value, (int, np.integer)):
        vals = (int(value),) * ndim
    elif isinstance(value, (tuple, list)) and len(value) == ndim and all(
            isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_)) for v in value):
        vals = tuple(int(v) for v in value)
    else:
        raise Stage8Refusal(name, f"must be an integer or a sequence of {ndim} integers, got {value!r}")
    if any(v < minimum for v in vals):
        raise Stage8Refusal(name, f"must be >= {minimum}")
    return vals


def _gamma(k):
    return k * _U / (1.0 - k * _U)


# ----------------------------------------------------------------------------------------------- the detector
def ca_cfar(power, n_train, n_guard, pfa, *, edge="not_evaluated", min_train=None, valid=None, sum_rtol=SUM_RTOL_DEFAULT):
    """CA-CFAR on a 1-D or 2-D POWER array (see the module docstring for the statistical hypotheses).

    power     real, finite, >= 0 on valid cells (cells with `valid` False may hold anything, e.g. NaN: never read).
    n_train   1-D: training cells PER SIDE (int >= 1). 2-D: training half-widths per axis beyond the guard (int or pair).
    n_guard   guard cells per side (1-D int >= 0; 2-D int or pair).
    pfa       design false-alarm probability per CUT in (0, 1), for H0 of the module docstring.
    edge      'not_evaluated' (default) or 'truncate' (see module docstring).
    min_train smallest N_eff accepted in 'truncate' mode (default max(1, N // 2)); ignored in 'not_evaluated' mode.
    valid     optional bool mask; invalid cells are neither training cells nor CUTs (never filled).
    sum_rtol  largest accepted worst-case relative error of a training sum (see NUMERICS); refusal above it.
    Returns a CfarResult. O(n) in the number of cells, independent of the window size."""
    p = _pfa(pfa)
    if edge not in EDGE_MODES:
        raise Stage8Refusal("edge", f"must be one of {EDGE_MODES}")
    a = np.asarray(power)
    if a.ndim not in (1, 2) or a.size == 0:
        raise Stage8Refusal("power", "must be a non-empty 1-D or 2-D array")
    if a.dtype == bool or not (np.issubdtype(a.dtype, np.integer) or np.issubdtype(a.dtype, np.floating)):
        raise Stage8Refusal("power", "must be a real (integer or float) array")
    a = a.astype(float)
    shape = a.shape
    ndim = a.ndim
    if valid is None:
        v = np.ones(shape, dtype=bool)
    else:
        v = np.asarray(valid)
        if v.dtype != bool or v.shape != shape:
            raise Stage8Refusal("valid", "must be a bool array of the same shape as power")
    if np.any(~np.isfinite(a[v])):
        raise Stage8Refusal("power", "non-finite value on a valid cell (mask it with `valid`, it is never filled)")
    if np.any(a[v] < 0.0):
        raise Stage8Refusal("power", "negative power on a valid cell")
    if isinstance(sum_rtol, bool) or not isinstance(sum_rtol, (int, float)) or not (math.isfinite(sum_rtol) and sum_rtol > 0):
        raise Stage8Refusal("sum_rtol", "must be a finite number > 0")

    t = _halfwidths(n_train, ndim, "n_train", minimum=(1 if ndim == 1 else 0))
    g = _halfwidths(n_guard, ndim, "n_guard", minimum=0)
    h = tuple(ti + gi for ti, gi in zip(t, g))
    n_nom = int(np.prod([2 * hk + 1 for hk in h]) - np.prod([2 * gk + 1 for gk in g]))
    if n_nom < 1:
        raise Stage8Refusal("n_train", "the window has no training cell")
    if min_train is None:
        mt = max(1, n_nom // 2)
    else:
        if isinstance(min_train, (bool, np.bool_)) or not isinstance(min_train, (int, np.integer)) or not 1 <= min_train <= n_nom:
            raise Stage8Refusal("min_train", f"must be an integer in [1, N = {n_nom}]")
        mt = int(min_train)
    if edge == "not_evaluated" and any(2 * hk + 1 > nk for hk, nk in zip(h, shape)):
        raise Stage8Refusal("power", f"array {shape} is smaller than the CFAR window {tuple(2 * hk + 1 for hk in h)}; "
                                     "use edge='truncate' or a smaller window")

    # 2-D working layout (1-D -> (n, 1) with zero half-width on the dummy axis)
    a2 = a.reshape(shape[0], -1) if ndim == 2 else a.reshape(-1, 1)
    v2 = v.reshape(a2.shape)
    h2 = h if ndim == 2 else (h[0], 0)
    g2 = g if ndim == 2 else (g[0], 0)
    n0, n1 = a2.shape
    H0, H1 = h2
    G0, G1 = g2
    ap = np.pad(np.where(v2, a2, 0.0), ((H0, H0), (H1, H1)))
    cp = np.pad(v2.astype(np.int64), ((H0, H0), (H1, H1)))

    rows_per_chunk = max(8 * (2 * H0 + 1), -(-512 // n1), 1)
    outer_sum = np.empty((n0, n1))
    guard_sum = np.empty((n0, n1))
    bound = np.empty((n0, n1))
    n_out = np.empty((n0, n1), dtype=np.int64)
    n_gua = np.empty((n0, n1), dtype=np.int64)

    def box(I, hh0, hh1, m):
        r0, r1 = H0 - hh0, H0 + hh0 + 1
        c0, c1 = H1 - hh1, H1 + hh1 + 1
        return (I[r1:r1 + m, c1:c1 + n1] - I[r0:r0 + m, c1:c1 + n1] - I[r1:r1 + m, c0:c0 + n1] + I[r0:r0 + m, c0:c0 + n1])

    for r_lo in range(0, n0, rows_per_chunk):
        r_hi = min(n0, r_lo + rows_per_chunk)
        m = r_hi - r_lo
        sub = ap[r_lo:r_hi + 2 * H0]
        csub = cp[r_lo:r_hi + 2 * H0]
        If = np.zeros((sub.shape[0] + 1, sub.shape[1] + 1))
        Ic = np.zeros(If.shape, dtype=np.int64)
        If[1:, 1:] = np.cumsum(np.cumsum(sub, axis=0), axis=1)
        Ic[1:, 1:] = np.cumsum(np.cumsum(csub, axis=0), axis=1)
        outer_sum[r_lo:r_hi] = box(If, H0, H1, m)
        guard_sum[r_lo:r_hi] = box(If, G0, G1, m)
        n_out[r_lo:r_hi] = box(Ic, H0, H1, m)
        n_gua[r_lo:r_hi] = box(Ic, G0, G1, m)
        k = sub.shape[0] + sub.shape[1]
        total = float(sub.sum())
        bound[r_lo:r_hi] = 8.0 * _gamma(k) * total + _U * np.abs(outer_sum[r_lo:r_hi])

    n_eff = n_out - n_gua
    train_sum = np.maximum(outer_sum - guard_sum, 0.0)
    enough = (n_eff == n_nom) if edge == "not_evaluated" else (n_eff >= mt)
    evaluated = v2 & enough & (n_eff >= 1)

    alpha = np.full((n0, n1), np.nan)
    noise = np.full((n0, n1), np.nan)
    thr = np.full((n0, n1), np.nan)
    ne = np.where(evaluated, n_eff, 0)
    if np.any(evaluated):
        nn = n_eff[evaluated]
        alpha[evaluated] = ca_cfar_alpha(nn, p)
        noise[evaluated] = train_sum[evaluated] / nn
        thr[evaluated] = alpha[evaluated] * noise[evaluated]
        pos = evaluated & (train_sum > 0.0)
        if np.any(pos) and np.any(bound[pos] > sum_rtol * train_sum[pos]):
            worst = float(np.max(bound[pos] / train_sum[pos]))
            raise Stage8Refusal("sum_rtol", f"worst-case relative error of a training sum {worst:.3e} exceeds sum_rtol = "
                                            f"{sum_rtol:.3e} (power dynamic range too large for prefix sums; the bound is a pessimistic worst case. Raise sum_rtol "
                                            "[DetectSpec.sum_rtol in stage8.process] only knowingly: the thresholds of the cells with the smallest "
                                            "training sums can then be dominated by the rounding of the strong cells)")
    det = evaluated & (a2 > thr)                       # NaN threshold -> False
    bound_out = np.where(evaluated, bound, np.nan)
    trunc = evaluated & (n_eff < n_nom)
    window = {"n_train": t, "n_guard": g, "half_width": h, "ndim": ndim, "shape": shape, "min_train": mt}
    return CfarResult(det.reshape(shape), evaluated.reshape(shape), thr.reshape(shape), noise.reshape(shape),
                      ne.reshape(shape), alpha.reshape(shape), trunc.reshape(shape), bound_out.reshape(shape),
                      p, n_nom, edge, window)

