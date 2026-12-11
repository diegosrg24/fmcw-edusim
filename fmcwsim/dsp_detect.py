"""Stage 8 - DSP, increment 8.11: multiple targets and cell-averaging CFAR on the range-Doppler map. SYNTHETIC / educational.

SCOPE (stated in every report(), every result status field and this docstring):
    8.11 PARTIAL: multiple targets + CA-CFAR IMPLEMENTED; clutter DEFERRED (no validated clutter model)
    SCOPE_8_11_STATUS = {'multiple_targets': 'IMPLEMENTED', 'ca_cfar': 'IMPLEMENTED', 'clutter': 'DEFERRED'}
Clutter modelling needs a separately authorized and validated clutter model (none exists in Stages 1-7): any clutter request is
REFUSED naming the parameter (Stage8Refusal.parameter == 'clutter'). Not here either: P_d theory, OS / GO / SO CFAR, target
fluctuation models, I/Q imbalance correction, a certified accuracy bound.

Plan: docs/ROADMAP.md, Stage 8, item 8.11 (authorized subset). Record: build_stage8/8.10_8.11/IMPLEMENTATION_NOTES.md.
Imports: dsp_rdmap (the map), dsp_cfar (the 1-D / 2-D CA-CFAR core), dsp_slowtime (two-target threshold), dsp_window, dsp_radar.

(a) MULTIPLE TARGETS.
  * SEPARABILITY (`separability`). The separable map response of a point target is W_r(x_r) W_d(x_d) (x in bins of 1/t_fast and
    1/(M T_rep)); two targets that differ in ONE coordinate are two lines of the 1-D window DTFT, so the threshold at which two equal
    lines show two maxima is the 1-D one (dsp_slowtime.two_target_doppler_threshold, midpoint-curvature criterion, DERIVED there and
    verified against mpmath roots): rectangular 1.3252 bins in phase (33 % ABOVE the Rayleigh interval of one bin), 0.8296 bins in
    quadrature (17 % below); it grows with the window ENBW (Hann ~2, Blackman ~3 bins). It depends on the relative phase, so it is a
    pair of numbers (phase 0 and pi/2), and a phase of pi gives NO_THRESHOLD (two lobes at any separation, biased): 'two maxima' is
    NOT a resolution guarantee. Converted to metres with the range cell c / (2 |S| t_fast) and to m/s with lambda / (2 M T_rep)
    (EXACT relations; cells are SPACINGS, zero padding does not change them). EXAMPLE parameters; no hardware claim.
  * SIDELOBE MASKING (`masking_report`). A strong target leaks into the cell of a weak one at |W(x)| / |W(0)| of each window (EXACT
    given the window: window_dtft; the weak target's grid cell may be up to +-0.5 bin from the nominal offset, so the SUPREMUM over
    that neighbourhood is taken). The weak target is MASKED when its amplitude relative to the strong one is at or below that leakage
    level (amplitude criterion, EDUCATIONAL: the coherent sum can still show a bump for a favourable phase; the report says so).
    Separable windows: the two leakage levels add in dB.
  * CA-CFAR deals with two close targets badly BY CONSTRUCTION (cell-averaging masking: the strong target raises the noise
    estimate of the weak one's window); the dsp_cfar tests demonstrate the effect in exact arithmetic. TWO different statements:
      - `DetectedTarget.training_contaminated` flags a detection whose training window holds ANOTHER detection: PARTIAL masking only
        (the masked target is still detected). A target that is masked completely is NOT in `targets` and is NOT flagged by it.
      - the MASKING FOOTPRINT (MR-02), two parts, both reported per cell:
        (i) DETECTIONS IN THE WINDOW (EXACT arithmetic of the CA-CFAR rule, no model): for every evaluated cell c, P_D(c) = the power
        of the detected cells inside its training window; the training sum S(c) >= P_D(c) (non-negative cells), so the threshold
        T(c) = alpha S(c) / N >= `masking_floor_v2`(c) = alpha P_D(c) / N: a target of power <= masking_floor_v2(c) at c can NEVER be
        detected, whatever the noise. `masking_loss_db`(c) = 10 log10(S / (S - P_D)) is the threshold rise the detections cause
        (> MASK_LOSS_DB, POLICY 1 dB, puts c in the footprint).
        (ii) ELEVATED BACKGROUND (data-driven, attribution-free; MODEL for its significance): the window SIDELOBE SKIRT of a strong
        target (rectangular window: 1 / (pi x) in amplitude, still far above the noise tens of bins away), coloured noise or clutter
        raise the training sum of cells that hold NO detection; the weak target there is hidden too. `background_elevated`(c) = the
        noise estimate of c exceeds the map-typical level by more than the ELEV_P = 1e-6 tail of the moment-matched Gamma law of the
        estimate (shape N_eff = N / VIF, the same MODEL approximation as pfa_moment_matched); the map-typical level is the median
        estimate over the evaluated cells (`background_reference_v2`: valid when at least half of the evaluated cells are background).
        The sensitivity limit of every cell is its threshold `cfar.threshold`: a target below it is not detected, flagged or not.
        `masking_risk` = (loss > MASK_LOSS_DB) | background_elevated, and a MASKING-RISK warning is issued whenever such a cell is not
        itself a detection. The footprint says where a weak target would be missing without any flag; it does NOT say one is there.

(b) CA-CFAR on the map power (|map|^2, axis 0 = Doppler, axis 1 = range).
  threshold T = alpha (sum of the N training cells)/N, alpha = N (P_fa^(-1/N) - 1) (dsp_cfar; Richards Eqs. 6.134-6.135, CONFIRMED in
  LITERATURE_STATUS, images PDF p. 504; here the derivation by the MGF of the Gamma law is DERIVED in-project).
  STATISTICAL ASSUMPTIONS (the ONLY situation in which P_fa is the design value): H0-a the N training cells and the CUT are
  independent and identically distributed; H0-b exponential cells (square law of a circular complex Gaussian), common unknown mean;
  H0-c no target / sidelobe / leakage / clutter in the training window, the CUT noise only; H0-d the CUT is not a training cell.
  THE INDEPENDENCE ASSUMPTION IS CHECKED, NOT ASSUMED:
    1. PREDICTED from the windows (deterministic, no data): for white input the DFT cells of a windowed, zero-padded record have the
       complex correlation |C(L)| = |sum w^2 exp(-j 2 pi L n / n_fft)| / sum w^2 at a lag of L cells (EXACT; Richards Sec. 5.3.3,
       PDF p. 376-377, CONFIRMED AS PRINTED: windowed bins are correlated; 2/3 at lag 1 for Hann; 2/pi for a rectangular window
       zero padded by 2). The power cells are then correlated by |C|^2 (exact for circular Gaussian). `training_correlation`
       evaluates, for the actual CFAR geometry, the variance inflation factor of the training mean VIF = 1 + (1/N) sum_{i != j}
       |C(i - j)|^2 (N_eff = N / VIF) and the largest CUT-to-training power correlation.
    2. MEASURED on a declared noise-only region of the map (`noise_hypotheses_check`): circularity, exponentiality (coefficient of
       variation), adjacent-cell correlation along both axes and homogeneity of the level, each with a DERIVED 5-sigma-type tolerance.
       Failing to reject is NOT a proof; rejection is decisive.
  `pfa_design_status` is 'EVALUATED' only when the predicted correlation is negligible (VIF - 1 <= 0.05 and CUT-training power
  correlation <= 0.01: POLICY) AND the measured checks are not rejected on a declared noise region; otherwise 'NOT_EVALUATED' with
  the reasons, and the design P_fa is NOT claimed. Example: a Hann-windowed map (lag-1 correlation 2/3) is NOT_EVALUATED; a
  rectangular unpadded map is EVALUATED.
  EMPIRICAL P_fa (`measure_pfa`): the false-alarm rate on many seeded noise-only maps, with a standard error from the BETWEEN-record
  scatter of the per-record rate (cells inside a record are not independent). The deviation from the design value is reported as
  EMPIRICAL, never explained away.
  MODEL-APPROXIMATION `pfa_moment_matched`: with the training mean approximated by a Gamma law of the same mean and variance (shape
  N_eff) and the CUT independent of it, P_fa ~ (1 + alpha / N_eff)^(-N_eff) (DERIVED here; NOT exact). It is returned only when the CUT
  is uncorrelated with the training cells; it is a labelled approximation checked against Monte Carlo in the tests, not a design value.
  Quantization noise and unmodelled spurs violate 'homogeneous Gaussian' and are NOT clutter.

INPUT STATUS. Every result carries the map's Stage 7 flags and `input_certified` (False whenever one is violated or UNKNOWN; plain
arrays are never certified). A detection is a statement about the SYNTHETIC record under the stated hypotheses; Stage 8 produces
NO certified accuracy bound and no certified detection probability.

KINDS. EXACT relation: window correlation, variance inflation, alpha(N, P_fa), cell conversions, leakage of a window. MODEL
approximation: exponential cells, Gamma moment matching. NUMERICAL discretization: FFT rounding, window leakage supremum on a
1/256-bin grid, the two-target threshold root (dsp_slowtime). EDUCATIONAL simplification: point targets, amplitude masking criterion.
EMPIRICAL: measured P_fa, the 0.05 / 0.01 correlation tolerances (POLICY).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
from scipy import ndimage as _ndi
from scipy import signal as _sig
from scipy import stats as _stats

from . import dsp_cfar as _cf
from . import dsp_radar as _dr
from . import dsp_rdmap as _rm
from . import dsp_slowtime as _st
from . import dsp_window as _win

LABEL = "SYNTHETIC"
SCOPE_8_11_STATUS = {"multiple_targets": "IMPLEMENTED", "ca_cfar": "IMPLEMENTED", "clutter": "DEFERRED"}
SCOPE_8_11_TEXT = "8.11 PARTIAL: multiple targets + CA-CFAR IMPLEMENTED; clutter DEFERRED (no validated clutter model)"
SCOPE = ("Stage 8.11 (authorized subset): multiple targets (separability, sidelobe masking, clustered detections) and CA-CFAR on the "
         "range-Doppler map with the independence assumption checked; " + SCOPE_8_11_TEXT)
VIF_TOL = 0.05                 # POLICY: VIF - 1 <= 0.05 -> variance of the noise estimate within 5 % of the iid value; the moment-matched P_fa then
#                                differs from the design by (1 + alpha/N_eff)^(-N_eff) / P_fa - 1 = +3.0 % at N = 16, P_fa = 1e-2 (1.3 % at N = 40,
#                                0.8 % at N = 64; computed: MODEL approximation, MR-05)
CUT_CORR_TOL = 0.01            # POLICY: largest CUT-to-training POWER correlation |C|^2 <= 0.01
ELEV_P = 1.0e-6                # DERIVED significance: per-cell probability that a HOMOGENEOUS background is flagged elevated (MODEL: Gamma law)
MASK_LOSS_DB = 1.0             # POLICY: a detection that raises the threshold of another evaluated cell by more than 1 dB (its power is > 20.6 % of
#                                that cell's training sum) puts the cell in the MASKING-RISK footprint (MR-02)
P_TAIL = 1.0e-6                # DERIVED tail probability per test of the iid / circular checks (family of ~10 tests: ~1e-5 overall)
CV_SIGMAS = 5.0                # |CV - 1| <= 5 / sqrt(n): SE(CV) = 1 / sqrt(n) for exponential cells (delta method, DERIVED)
HOMOGENEITY_SIGMAS = 5.0
MIN_CELLS_CHECK = 100          # POLICY: fewer noise cells than this cannot test the hypotheses: NOT_EVALUATED
MAX_LAG_CHECK = 3
MASK_GRID_STEP_BINS = 1.0 / 256.0
UNITS = MappingProxyType({"power": "V^2 (|map|^2)", "threshold": "V^2", "pfa": "1 (per CUT)", "range_m": "m (apparent)",
                          "velocity_mps": "m/s (v > 0 receding)", "bins": "grid cells of the map axis", "leakage_db": "dB re the strong target"})
KINDS = MappingProxyType({
    "alpha": "EXACT (iid exponential cells)", "window_correlation": "EXACT (white input)", "vif": "EXACT given the correlation model",
    "pfa_moment_matched": "MODEL approximation (Gamma moment matching), labelled; NOT a design value",
    "pfa_measured": "EMPIRICAL (seeded noise-only maps; between-record standard error)",
    "noise_check": "NUMERICAL statistics with DERIVED tolerances; failing to reject is not proof",
    "separability": "NUMERICAL (root of the midpoint curvature, dsp_slowtime); depends on the relative phase",
    "masking": "EXACT leakage of the window; EDUCATIONAL amplitude criterion"})


class Stage8Refusal(ValueError):
    """A case the 8.11 multiple-target / CA-CFAR layer does not support or an invalid parameter. `parameter` names it
    ('clutter' for any clutter request: DEFERRED, no validated clutter model)."""

    def __init__(self, parameter: str, message: str):
        super().__init__(f"{parameter}: {message}")
        self.parameter = parameter


_LOWER = (_cf.Stage8Refusal, _rm.Stage8Refusal, _st.Stage8SlowTimeRefusal, _win.Stage8WindowRefusal, _dr.Stage8Refusal)


def _lift(exc):
    """Re-raise a lower-module refusal with the SAME parameter and its message WITHOUT the 'parameter: ' prefix it already carries (the
    prefix is added once, by this class)."""
    p = getattr(exc, "parameter", "input")
    s = str(exc)
    return Stage8Refusal(p, s[len(p) + 2:] if s.startswith(p + ": ") else s)


def refuse_clutter(clutter=None) -> None:
    """Any clutter request (anything other than None) is REFUSED naming the parameter 'clutter': clutter modelling is DEFERRED, no
    validated clutter model exists in Stages 1-7 (8.11 is PARTIAL)."""
    if clutter is not None:
        raise Stage8Refusal("clutter", "clutter modelling is DEFERRED (no validated clutter model exists in Stages 1-7; it needs a "
                            "separately authorized and validated model). " + SCOPE_8_11_TEXT)


def _num(x, name, *, positive=False, nonneg=False):
    if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise Stage8Refusal(name, f"must be a finite real number, got {x!r}")
    v = float(x)
    if not math.isfinite(v):
        raise Stage8Refusal(name, f"must be finite, got {x!r}")
    if positive and not v > 0.0:
        raise Stage8Refusal(name, f"must be > 0, got {x!r}")
    if nonneg and v < 0.0:
        raise Stage8Refusal(name, f"must be >= 0, got {x!r}")
    return v


def _map(rdmap):
    if not isinstance(rdmap, _rm.RangeDopplerMap):
        raise Stage8Refusal("rdmap", "must be a dsp_rdmap.RangeDopplerMap")
    return rdmap


# ------------------------------------------------------------------------------------------------ window correlation
def window_cell_correlation(window, n_fft, lag) -> float:
    """|C(lag)| = |sum_n w[n]^2 exp(-j 2 pi lag n / n_fft)| / sum_n w[n]^2: magnitude of the complex correlation coefficient between
    two DFT cells `lag` cells apart for WHITE circular input (EXACT: E X[k] conj(X[k + L]) = s^2 sum w^2 exp(+j 2 pi L n / n_fft)).
    The correlation of the POWER cells is |C|^2 (exact for jointly circular Gaussian cells). lag = 0 gives 1."""
    w = np.asarray(window, dtype=float)
    if w.ndim != 1 or w.size < 2 or not np.all(np.isfinite(w)) or not float(np.sum(w * w)) > 0.0:
        raise Stage8Refusal("window", "must be a finite 1-D array with sum(w^2) > 0")
    if isinstance(n_fft, bool) or not isinstance(n_fft, (int, np.integer)) or int(n_fft) < w.size:
        raise Stage8Refusal("n_fft", f"must be an integer >= len(window) = {w.size}, got {n_fft!r}")
    if isinstance(lag, bool) or not isinstance(lag, (int, np.integer)):
        raise Stage8Refusal("lag", f"must be an integer, got {lag!r}")
    n = np.arange(w.size, dtype=np.int64)
    ph = ((int(lag) * n) % int(n_fft)).astype(float) / float(n_fft)          # integer residue before the single division
    return float(abs(np.sum(w * w * np.exp(-2j * math.pi * ph))) / np.sum(w * w))


@dataclass(frozen=True)
class TrainingCorrelation:
    """Predicted correlation structure of the CFAR window for WHITE input (see the module docstring). n_train = N training cells;
    vif = 1 + (1/N) sum_{i != j} |C(i - j)|^2 and n_eff = N / vif (the number of independent exponential cells with the same
    variance of the mean); cut_corr_max / cut_corr_mean = largest / mean of |C|^2 between the CUT and a training cell. ok = both
    within VIF_TOL / CUT_CORR_TOL (POLICY). pfa_moment_matched = (1 + alpha/N_eff)^(-N_eff), a MODEL approximation (None when the
    CUT is correlated with the training cells). All EXACT given the white-input hypothesis."""
    n_train: int
    vif: float
    n_eff: float
    cut_corr_max: float
    cut_corr_mean: float
    vif_tol: float
    cut_corr_tol: float
    ok: bool
    reasons: tuple
    alpha: float
    pfa_design: float
    pfa_moment_matched: object
    axes: tuple
    label: str = LABEL


def _corr_table(window, n_fft, max_lag):
    return np.array([window_cell_correlation(window, n_fft, L) for L in range(max_lag + 1)])


def training_correlation(axes, n_train, n_guard, pfa) -> TrainingCorrelation:
    """Predicted correlation of the CFAR window. axes: a sequence of (window ndarray, n_fft) per axis, in the order of the CFAR
    array (a map: (Doppler, range)); n_train / n_guard: per-axis half-widths (ints or sequences), exactly as dsp_cfar.ca_cfar
    (1-D: n_train cells per side >= 1; 2-D: the rectangle ring beyond the guard). Separable windows: C(dd, dr) = C_d(dd) C_r(dr)."""
    ax = tuple(axes)
    nd = len(ax)
    if nd not in (1, 2):
        raise Stage8Refusal("axes", "one or two axes")
    try:
        t = _cf._halfwidths(n_train, nd, "n_train", minimum=(1 if nd == 1 else 0))
        g = _cf._halfwidths(n_guard, nd, "n_guard", minimum=0)
    except _cf.Stage8Refusal as exc:
        raise _lift(exc) from exc
    h = tuple(a + b for a, b in zip(t, g))
    shape = tuple(2 * hk + 1 for hk in h)
    mask = np.ones(shape, dtype=bool)
    inner = tuple(slice(hk - gk, hk + gk + 1) for hk, gk in zip(h, g))
    mask[inner] = False
    n = int(mask.sum())
    if n < 1:
        raise Stage8Refusal("n_train", "the window has no training cell")
    tabs = []
    for (w, nf), hk in zip(ax, h):
        tabs.append(_corr_table(w, int(nf), 2 * hk))
    p = float(pfa)
    try:
        alpha = float(_cf.ca_cfar_alpha(n, p))
    except _cf.Stage8Refusal as exc:
        raise _lift(exc) from exc
    # training offsets relative to the CUT and their power correlation with it
    idx = np.argwhere(mask) - np.array(h)[None, :]
    cut = np.ones(len(idx))
    for a in range(nd):
        cut = cut * tabs[a][np.abs(idx[:, a])]
    cut2 = cut ** 2
    # pair sum: autocorrelation counts of the training mask times |C(delta)|^2
    mk = mask.astype(float)
    cnt = np.rint(_sig.fftconvolve(mk, mk[(slice(None, None, -1),) * nd], mode="full")).astype(np.int64)
    centre = tuple(s - 1 for s in mk.shape)
    grids = np.indices(cnt.shape).reshape(nd, -1) - np.array(centre)[:, None]
    c2 = np.ones(grids.shape[1])
    for a in range(nd):
        c2 = c2 * tabs[a][np.abs(grids[a])]
    c2 = (c2 ** 2).reshape(cnt.shape)
    zero = np.zeros(nd, dtype=int)
    total = float(np.sum(cnt * c2))
    self_term = float(cnt[centre])                                   # delta = 0: N pairs (i, i) with |C|^2 = 1
    pair_sum = total - self_term
    vif = 1.0 + pair_sum / n
    n_eff = n / vif
    cmax, cmean = float(np.max(cut2)), float(np.mean(cut2))
    reasons = []
    if vif - 1.0 > VIF_TOL:
        reasons.append(f"the training cells are correlated (windowing / zero padding): VIF = {vif:.4g} (> 1 + {VIF_TOL}), N_eff = "
                       f"{n_eff:.4g} of N = {n}")
    if cmax > CUT_CORR_TOL:
        reasons.append(f"the CUT is correlated with its training cells: largest power correlation {cmax:.4g} (> {CUT_CORR_TOL}); "
                       "widen the guard region to the window main lobe")
    approx = None if cmax > CUT_CORR_TOL else float(math.exp(-n_eff * math.log1p(alpha / n_eff)))
    return TrainingCorrelation(n, float(vif), float(n_eff), cmax, cmean, VIF_TOL, CUT_CORR_TOL, not reasons, tuple(reasons), alpha, p,
                               approx, tuple(f"n_fft {int(nf)}" for _, nf in ax))


# ------------------------------------------------------------------------------------------------ data hypotheses check
@dataclass(frozen=True)
class NoiseCheck:
    """Measured check of the CFAR hypotheses on a declared noise-only region (see the module docstring). status CONSISTENT (no
    check rejected: NOT a proof), REJECTED (reasons), NOT_EVALUATED (too few cells). circularity = |mean z^2| / mean |z|^2
    (tolerance sqrt(2 ln(1/p)/n)); cv = std / mean of the power (1 for exponential; tolerance 5/sqrt(n)); lag_correlation[(axis, L)]
    = |sum z_i conj z_{i+L}| / sum |z|^2 (tolerance sqrt(ln(1/p)/n_pairs-normalised)); homogeneity[axis] = ln of the ratio of the
    mean power of the two halves of the region along the axis (tolerance 5 sqrt(1/n1 + 1/n2)). tolerances are DERIVED for iid
    circular Gaussian cells; correlated cells make them anti-conservative (and the correlation checks reject them first)."""
    status: str
    reasons: tuple
    n_cells: int
    mean_power_v2: float
    circularity: float
    circularity_tol: float
    cv: float
    cv_tol: float
    lag_correlation: MappingProxyType
    lag_tol: MappingProxyType
    homogeneity: MappingProxyType
    homogeneity_tol: MappingProxyType
    note: str = "failing to reject is not proof; cells of a windowed map are correlated, which the lag checks reveal"
    label: str = LABEL


def noise_hypotheses_check(rdmap: _rm.RangeDopplerMap, noise_mask) -> NoiseCheck:
    """Check iid / circular / exponential / homogeneous on the cells of `rdmap` selected by the DECLARED bool array `noise_mask`
    (same shape; True = declared noise-only; invalid cells are dropped). The declaration is the caller's: a region that holds a
    target or its sidelobes makes the check fail, as it should. Fewer than MIN_CELLS_CHECK cells: NOT_EVALUATED."""
    r = _map(rdmap)
    nm = np.asarray(noise_mask)
    if nm.dtype != bool or nm.shape != r.values.shape:
        raise Stage8Refusal("noise_mask", f"must be a bool array of the map shape {r.values.shape}")
    m = nm & r.valid
    z = r.values
    n = int(m.sum())
    if n < MIN_CELLS_CHECK:
        return NoiseCheck("NOT_EVALUATED", (f"only {n} noise cells (< {MIN_CELLS_CHECK}): the hypotheses cannot be tested",), n, math.nan,
                          math.nan, math.nan, math.nan, math.nan, MappingProxyType({}), MappingProxyType({}), MappingProxyType({}),
                          MappingProxyType({}))
    zz = z[m]
    p = np.abs(zz) ** 2
    mean_p = float(np.mean(p))
    if not mean_p > 0.0:
        return NoiseCheck("REJECTED", ("the noise region is identically zero",), n, 0.0, math.nan, math.nan, math.nan, math.nan,
                          MappingProxyType({}), MappingProxyType({}), MappingProxyType({}), MappingProxyType({}))
    reasons = []
    circ = float(abs(np.mean(zz * zz)) / mean_p)
    circ_tol = math.sqrt(2.0 * math.log(1.0 / P_TAIL) / n)
    if circ > circ_tol:
        reasons.append(f"not circular: |E z^2| / E|z|^2 = {circ:.4g} > {circ_tol:.4g}")
    cv = float(np.std(p) / mean_p)
    cv_tol = CV_SIGMAS / math.sqrt(n)
    if abs(cv - 1.0) > cv_tol:
        reasons.append(f"not exponential: power coefficient of variation {cv:.4g} (1 expected, tolerance {cv_tol:.4g})")
    lags, lag_tols, homo, homo_tol = {}, {}, {}, {}
    for axis in (0, 1):
        for L in range(1, MAX_LAG_CHECK + 1):
            if r.values.shape[axis] <= L:
                continue
            sl_a = [slice(None), slice(None)]
            sl_b = [slice(None), slice(None)]
            sl_a[axis], sl_b[axis] = slice(0, -L), slice(L, None)
            both = m[tuple(sl_a)] & m[tuple(sl_b)]
            npairs = int(both.sum())
            if npairs < MIN_CELLS_CHECK // 2:
                continue
            za, zb = z[tuple(sl_a)][both], z[tuple(sl_b)][both]
            # sample complex correlation: under iid circular cells E|sum za conj(zb)|^2 = n_p mu^2 and the denominator ~ n_p mu, so
            # |rho| is Rayleigh with P(|rho| > t) = exp(-n_p t^2): t = sqrt(ln(1/p) / n_p)  (DERIVED)
            rho = float(abs(np.sum(za * np.conj(zb))) / math.sqrt(float(np.sum(np.abs(za) ** 2)) * float(np.sum(np.abs(zb) ** 2))))
            tol_l = math.sqrt(math.log(1.0 / P_TAIL) / npairs)
            lags[(axis, L)], lag_tols[(axis, L)] = rho, tol_l
            if rho > tol_l:
                reasons.append(f"adjacent cells correlated along axis {axis} at lag {L}: |rho| = {rho:.4g} > {tol_l:.4g} "
                               "(windowing / zero padding / coloured noise)")
        pos = np.indices(m.shape)[axis][m]
        med = np.median(pos)
        lo, hi = p[pos <= med], p[pos > med]
        if lo.size >= 10 and hi.size >= 10 and np.mean(lo) > 0 and np.mean(hi) > 0:
            lr = float(math.log(np.mean(lo) / np.mean(hi)))
            tol = HOMOGENEITY_SIGMAS * math.sqrt(1.0 / lo.size + 1.0 / hi.size)
            homo[axis], homo_tol[axis] = lr, tol
            if abs(lr) > tol:
                reasons.append(f"level not homogeneous along axis {axis}: ln(mean power ratio of the two halves) = {lr:.4g} "
                               f"(tolerance {tol:.4g}; coloured noise / sidelobes / a target in the region)")
    return NoiseCheck("REJECTED" if reasons else "CONSISTENT", tuple(reasons), n, mean_p, circ, circ_tol, cv, cv_tol,
                      MappingProxyType(lags), MappingProxyType(lag_tols), MappingProxyType(homo), MappingProxyType(homo_tol))


# ------------------------------------------------------------------------------------------------------ CFAR on the map
@dataclass(frozen=True)
class DetectedTarget:
    """A cluster (8-connected group) of CFAR detections reduced to its strongest cell. (row, col) = (Doppler, range) of that cell;
    range_m APPARENT; amplitude_v / power_v2 of the cell; threshold_v2 and ratio_to_noise = power / noise estimate there;
    cluster_cells = size of the cluster (a main lobe spans several cells: one cluster is NOT necessarily one target);
    training_contaminated = another detection lies inside this cell's CFAR window (H0-c violated: this threshold is inflated): PARTIAL
    masking only, the target is still detected. A target masked COMPLETELY is not in the list and carries no flag: see
    MapDetection.masking_risk / masking_floor_v2. masking_loss_db = the threshold rise (dB) the other detections cause at THIS cell
    (0 when none; inf when every training cell is a detection). doppler_ambiguity / migration as in dsp_rdmap.MapPeak. input_certified
    carried."""
    row: int
    col: int
    range_m: float
    velocity_mps: float
    doppler_hz: float
    amplitude_v: float
    power_v2: float
    threshold_v2: float
    ratio_to_noise: float
    cluster_cells: int
    training_contaminated: bool
    range_physical: bool
    doppler_ambiguity: str
    aliases_mps: tuple
    migration_ratio: float
    migration: str
    input_certified: bool
    label: str = LABEL
    masking_loss_db: float = 0.0


@dataclass(frozen=True, eq=False)
class MapDetection:
    """CA-CFAR on a range-Doppler map. cfar = the unchanged dsp_cfar.CfarResult; detections / evaluated = its masks;
    targets = clustered detections (strongest first). status EVALUATED / NOT_EVALUATED (no cell could be evaluated);
    pfa_design_status EVALUATED / NOT_EVALUATED (see the module docstring: the design P_fa is claimed ONLY when the independence
    hypotheses pass) with pfa_design_reasons; training_correlation (predicted) and noise_check (measured, None when no noise region
    was declared). pfa_moment_matched: MODEL approximation (None when not available). scope_8_11_status / scope_8_11 state the
    PARTIAL scope. input_status / input_certified carried from the map.
    MASKING FOOTPRINT (MR-02, see the module docstring), arrays of the map shape: masking_floor_v2 = alpha P_D / N (V^2; EXACT: a
    target at that cell with power <= this value can never be detected; NaN where not evaluated), masking_loss_db = 10 log10(S / (S -
    P_D)) (EXACT threshold rise caused by the detections in the training window; inf when the whole training sum is detections; NaN where
    not evaluated), background_elevated (MODEL significance: the noise estimate exceeds the map-typical level, e.g. a sidelobe skirt) with
    background_reference_v2 (None when fewer than MIN_CELLS_CHECK cells or a zero level), masking_risk = evaluated & (loss >
    masking_loss_tol_db | background_elevated), n_masking_risk_undetected = risk cells that are NOT detections (where a weak target would be
    missing WITHOUT a flag); a MASKING-RISK warning is issued when it is > 0. `training_contaminated` of a target is the PARTIAL-masking
    flag only."""
    cfar: object
    detections: np.ndarray
    evaluated: np.ndarray
    targets: tuple
    status: str
    pfa: float
    n_train: tuple
    n_guard: tuple
    edge: str
    pfa_design_status: str
    pfa_design_reasons: tuple
    training_correlation: TrainingCorrelation
    noise_check: object
    pfa_moment_matched: object
    assumptions: tuple
    input_status: object
    warnings: tuple
    scope_8_11_status: MappingProxyType
    scope_8_11: str
    label: str = LABEL
    masking_floor_v2: object = None
    masking_loss_db: object = None
    masking_risk: object = None
    masking_loss_tol_db: float = MASK_LOSS_DB
    n_masking_risk_undetected: int = 0
    background_elevated: object = None
    background_reference_v2: object = None

    @property
    def input_certified(self) -> bool:
        return self.input_status.input_certified

    @property
    def n_detections(self) -> int:
        return int(np.count_nonzero(self.detections))

    @property
    def n_masking_risk(self) -> int:
        return 0 if self.masking_risk is None else int(np.count_nonzero(self.masking_risk))

    def report(self) -> str:
        tc = self.training_correlation
        c = self.cfar
        out = [f"Stage 8.11 CA-CFAR on the range-Doppler map [{self.label}]", f"SCOPE: {self.scope_8_11}",
               f"scope status: {dict(self.scope_8_11_status)}",
               f"status {self.status}: {self.n_detections} detection cell(s) in {len(self.targets)} cluster(s); evaluated cells "
               f"{c.n_evaluated} of {self.detections.size}; N = {c.n_train_nominal} training cells (half-widths {self.n_train}, guard "
               f"{self.n_guard}), design P_fa = {self.pfa:g}, edge = {self.edge}",
               f"design P_fa status: {self.pfa_design_status}" + (" - " + "; ".join(self.pfa_design_reasons) if self.pfa_design_reasons else ""),
               f"predicted window correlation: VIF = {tc.vif:.4g}, N_eff = {tc.n_eff:.4g}, largest CUT-training power correlation "
               f"{tc.cut_corr_max:.3g}; moment-matched P_fa (MODEL approximation, not a design value) = "
               f"{self.pfa_moment_matched if self.pfa_moment_matched is None else format(self.pfa_moment_matched, '.4g')}"]
        if self.noise_check is None:
            out.append("measured noise check: not requested (no noise-only region declared): the iid / exponential / homogeneous "
                       "hypotheses were NOT tested on data")
        else:
            nc = self.noise_check
            out.append(f"measured noise check on {nc.n_cells} declared noise cells: {nc.status}" + (" - " + "; ".join(nc.reasons) if nc.reasons else ""))
        if self.masking_risk is not None:
            out.append(f"masking footprint: {self.n_masking_risk} evaluated cell(s) have their threshold raised by > {self.masking_loss_tol_db:g} "
                       f"dB by detections in their training window (exact) or sit on an elevated background (sidelobe skirt, coloured noise, "
                       f"clutter; MODEL significance; reference {self.background_reference_v2}), {self.n_masking_risk_undetected} of them are "
                       "not detections: a target there below cfar.threshold would be missing WITHOUT a flag "
                       "(training_contaminated covers partial masking only)")
        for t in self.targets:
            out.append(f"  target: R = {t.range_m:.6g} m (apparent), v = {t.velocity_mps:.6g} m/s, |X| = {t.amplitude_v:.6g} V, power/noise = "
                       f"{t.ratio_to_noise:.4g}, cluster {t.cluster_cells} cell(s), Doppler {t.doppler_ambiguity}, migration {t.migration}"
                       + (", TRAINING WINDOW CONTAMINATED (masking risk)" if t.training_contaminated else ""))
        out.append(f"input_certified = {self.input_certified}")
        out.extend("  not certified: " + r for r in self.input_status.reasons_not_certified)
        out.extend("WARNING: " + w for w in self.warnings)
        out.append("assumptions:")
        out.extend("  - " + a for a in self.assumptions)
        out.append("Stage 8 produces NO certified accuracy bound and no certified detection probability; clutter is DEFERRED.")
        return "\n".join(out)


def _hw_pair(v, name):
    try:
        t = _cf._halfwidths(v, 2, name, minimum=0)
    except _cf.Stage8Refusal as exc:
        raise _lift(exc) from exc
    return t


def masking_footprint(rdmap: _rm.RangeDopplerMap, cfar_result, n_train, n_guard, *, tol_db: float = MASK_LOSS_DB) -> tuple:
    """(masking_floor_v2, masking_loss_db, masking_risk): the MASKING FOOTPRINT of the detections of `cfar_result` on the map (module
    docstring, MR-02; EXACT arithmetic of the CA-CFAR rule). For every evaluated cell c: P_D = power of the detected cells inside its
    training window (outer rectangle minus guard, clipped to the array); S = training sum = noise_estimate N_eff; floor = alpha P_D / N_eff
    (<= the threshold: a target at c with power <= floor can NEVER be detected); loss_db = 10 log10(S / (S - P_D)) (0 without a detection
    in the window, inf when the whole sum is detections); risk = evaluated & loss_db > tol_db. Not-evaluated cells: NaN / NaN / False.
    `n_train`, `n_guard` must be the half-widths the CFAR was run with."""
    r = _map(rdmap)
    tol = _num(tol_db, "tol_db", nonneg=True)
    t = _hw_pair(n_train, "n_train")
    g = _hw_pair(n_guard, "n_guard")
    h = tuple(a + b for a, b in zip(t, g))
    kern = np.ones(tuple(2 * hk + 1 for hk in h))
    kern[tuple(slice(hk - gk, hk + gk + 1) for hk, gk in zip(h, g))] = 0.0
    det = np.asarray(cfar_result.detections, dtype=bool)
    if det.shape != r.values.shape:
        raise Stage8Refusal("cfar_result", f"its shape {det.shape} differs from the map {r.values.shape}")
    pd = _ndi.correlate(np.where(det, r.power, 0.0), kern, mode="constant", cval=0.0)
    ev = np.asarray(cfar_result.evaluated, dtype=bool)
    ne = np.where(ev, np.asarray(cfar_result.n_train_eff, dtype=float), 1.0)
    s = np.where(ev, np.asarray(cfar_result.noise_estimate, dtype=float) * ne, 0.0)
    alpha = np.where(ev, np.asarray(cfar_result.alpha, dtype=float), 0.0)
    rest = np.maximum(s - pd, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        loss = np.where(pd <= 0.0, 0.0, np.where(rest > 0.0, 10.0 * np.log10(np.where(rest > 0.0, s, 1.0) / np.where(rest > 0.0, rest, 1.0)), np.inf))
    floor = np.where(ev, alpha * pd / ne, np.nan)
    loss = np.where(ev, loss, np.nan)
    return floor, loss, ev & (np.nan_to_num(loss, nan=0.0) > tol)


def elevated_background(cfar_result, training_corr: TrainingCorrelation, *, p: float = ELEV_P) -> tuple:
    """(elevated, reference_v2): cells whose CA-CFAR noise estimate exceeds the MAP-TYPICAL level (module docstring, MR-02 part ii). Under
    a homogeneous background the estimate of a cell is modelled by mu Gamma(k) / k with k = N_eff / VIF (the moment-matched law of
    pfa_moment_matched: MODEL); reference_v2 = mu_hat = the median over the evaluated cells of estimate / (median of Gamma(k) / k)
    (valid when at least half of the evaluated cells are background); elevated = evaluated & estimate > mu_hat Q(1 - p; k) / k, which
    a homogeneous map reaches with probability ~ p per cell (MODEL; EMPIRICAL check in the tests). Fewer than MIN_CELLS_CHECK evaluated
    cells or a zero reference: nothing is flagged and reference_v2 is None (NOT_EVALUATED, never a silent zero)."""
    pp = _num(p, "p", positive=True)
    if not pp < 1.0:
        raise Stage8Refusal("p", "must be in (0, 1)")
    ev = np.asarray(cfar_result.evaluated, dtype=bool)
    out = np.zeros(ev.shape, dtype=bool)
    if int(ev.sum()) < MIN_CELLS_CHECK:
        return out, None
    est = np.asarray(cfar_result.noise_estimate, dtype=float)
    k_all = np.where(ev, np.asarray(cfar_result.n_train_eff, dtype=float) / float(training_corr.vif), 1.0)
    ks, inv = np.unique(k_all, return_inverse=True)
    inv = inv.reshape(ev.shape)
    med = np.array([float(_stats.gamma.median(k) / k) for k in ks])[inv]
    q = np.array([float(_stats.gamma.ppf(1.0 - pp, k) / k) for k in ks])[inv]
    ref = float(np.median(est[ev] / med[ev]))
    if not ref > 0.0:
        return out, None
    return ev & (est > ref * q), ref


def extract_targets(rdmap: _rm.RangeDopplerMap, cfar_result, n_train, n_guard, *, _loss=None) -> tuple:
    """Cluster the detections of `cfar_result` (8-connectivity) and reduce every cluster to its strongest cell (see DetectedTarget),
    strongest first. `training_contaminated`: another detection (outside the cluster) inside the cell's outer CFAR window (PARTIAL masking
    only: a completely masked target is not here; see masking_footprint). `masking_loss_db` of a target: the threshold rise at its cell."""
    r = _map(rdmap)
    det = np.asarray(cfar_result.detections)
    lab, nl = _ndi.label(det, structure=np.ones((3, 3), dtype=int))
    if nl == 0:
        return ()
    t = _hw_pair(n_train, "n_train")
    g = _hw_pair(n_guard, "n_guard")
    h = tuple(a + b for a, b in zip(t, g))
    loss_map = masking_footprint(r, cfar_result, t, g)[1] if _loss is None else _loss
    pw = r.power
    out = []
    for i in range(1, nl + 1):
        cells = np.argwhere(lab == i)
        pv = pw[lab == i]
        k = int(np.argmax(pv))
        row, col = int(cells[k][0]), int(cells[k][1])
        win = lab[max(0, row - h[0]):row + h[0] + 1, max(0, col - h[1]):col + h[1] + 1]
        contaminated = bool(np.any((win > 0) & (win != i)))
        fd, v, status, aliases, ratio = _rm._peak_status(r, row, col, math.sqrt(pw[row, col]))
        thr = float(cfar_result.threshold[row, col])
        noise = float(cfar_result.noise_estimate[row, col])
        out.append(DetectedTarget(row, col, float(r.range_m[col]), v, fd, float(math.sqrt(pw[row, col])), float(pw[row, col]), thr,
                                  float(pw[row, col] / noise) if noise > 0 else math.inf, int(len(cells)), contaminated,
                                  bool(r.range_physical[col]), status, aliases, ratio, "MIGRATES" if ratio > 1.0 else "WITHIN_CELL",
                                  r.input_certified, masking_loss_db=float(loss_map[row, col])))
    out.sort(key=lambda d: -d.power_v2)
    return tuple(out)


def ca_cfar_map(rdmap: _rm.RangeDopplerMap, *, n_train, n_guard, pfa, edge="not_evaluated", min_train=None, noise_mask=None,
                sum_rtol=_cf.SUM_RTOL_DEFAULT, clutter=None) -> MapDetection:
    """CA-CFAR on the power of a range-Doppler map (see the module docstring for the statistical hypotheses and how the independence
    is checked). n_train / n_guard: per-axis half-widths (Doppler, range), ints or pairs; the training cells are the rectangle ring
    beyond the guard (dsp_cfar). pfa: design false-alarm probability per CUT. edge: 'not_evaluated' (default) or 'truncate' (see
    dsp_cfar; the correlation prediction is for the NOMINAL window). noise_mask: optional DECLARED noise-only region (bool, map shape)
    for the measured check: without it the data check is NOT done and the design P_fa is NOT_EVALUATED. clutter: REFUSED when not None.
    Invalid cells (a real record's DC / Nyquist range columns) are neither CUTs nor training cells."""
    refuse_clutter(clutter)
    r = _map(rdmap)
    nt, ng = _hw_pair(n_train, "n_train"), _hw_pair(n_guard, "n_guard")
    if noise_mask is not None:
        nm = np.asarray(noise_mask)
        if nm.dtype != bool or nm.shape != r.values.shape:
            raise Stage8Refusal("noise_mask", f"must be a bool array of the map shape {r.values.shape}")
    try:
        res = _cf.ca_cfar(r.power, nt, ng, pfa, edge=edge, min_train=min_train, valid=np.array(r.valid), sum_rtol=sum_rtol)
    except _cf.Stage8Refusal as exc:
        raise _lift(exc) from exc
    tc = training_correlation(((r.window_doppler, r.n_fft_doppler), (r.window_range, r.n_fft_range)), nt, ng, float(pfa))
    nck = None if noise_mask is None else noise_hypotheses_check(r, noise_mask)
    reasons = list(tc.reasons)
    if nck is None:
        reasons.append("no declared noise-only region: the iid / exponential / homogeneous hypotheses were not tested on data")
    elif nck.status != "CONSISTENT":
        reasons.append(f"measured noise check {nck.status}: " + "; ".join(nck.reasons))
    status = "EVALUATED" if res.n_evaluated > 0 else "NOT_EVALUATED: no cell has a complete valid CFAR window"
    pfa_status = "EVALUATED" if not reasons else "NOT_EVALUATED"
    warns = list(r.warnings)
    if edge == "truncate":
        warns.append("edge = 'truncate': cells near the array edge use fewer training cells (alpha recomputed, exact for iid noise); the "
                     "correlation prediction is for the nominal window")
    if res.n_evaluated and res.n_evaluated < res.evaluated.size:
        warns.append(f"{res.evaluated.size - res.n_evaluated} cell(s) NOT_EVALUATED (incomplete CFAR window or invalid cell): read `evaluated`")
    m_floor, m_loss, m_risk_win = masking_footprint(r, res, nt, ng)
    elev, ref_bg = elevated_background(res, tc)
    m_risk = m_risk_win | elev
    for a_ in (m_floor, m_loss, m_risk, elev):
        a_.setflags(write=False)
    targets = extract_targets(r, res, nt, ng, _loss=m_loss)
    n_risk_und = int(np.count_nonzero(m_risk & ~res.detections))
    n_win_und, n_elev_und = int(np.count_nonzero(m_risk_win & ~res.detections)), int(np.count_nonzero(elev & ~res.detections))
    if any(t.training_contaminated for t in targets):
        warns.append("a detection lies inside another detection's CFAR window: cell-averaging MASKING (the strong target raises the "
                     "threshold of the weak one); a weak target there may be missing (this flag covers PARTIAL masking only: the masked "
                     "target is still detected)")
    if n_risk_und:
        warns.append(f"MASKING-RISK: {n_risk_und} evaluated cell(s) that are NOT detections ({100.0 * n_risk_und / max(res.n_evaluated, 1):.3g} % of "
                     f"the evaluated cells) have a raised CFAR threshold: {n_win_und} with detections in their training window (threshold rise "
                     f"> {MASK_LOSS_DB:g} dB, EXACT; a target below masking_floor_v2 can never be detected there), {n_elev_und} with an elevated "
                     "background (sidelobe skirt / coloured noise / clutter; MODEL significance). A weak target there, below `cfar.threshold`, "
                     "would be ABSENT from the detections WITHOUT any flag (a fully masked target has no `training_contaminated`); read "
                     "masking_risk / masking_loss_db / masking_floor_v2 / background_elevated. The footprint is where a weak target would "
                     "be missing, not evidence that one exists")
    if not r.input_certified:
        warns.append("input_certified = False: the detections describe the SYNTHETIC record only (a Stage 7 flag is violated or unknown)")
    return MapDetection(res, np.array(res.detections), np.array(res.evaluated), targets, status, float(pfa), nt, ng, edge, pfa_status,
                        tuple(reasons), tc, nck, tc.pfa_moment_matched, tuple(_cf.NOISE_ASSUMPTIONS) + (
                            "H0-c is NOT checkable from the map: a strong neighbour inside the window masks; the per-target flag covers "
                            "PARTIAL masking only, the masking footprint (masking_risk / masking_floor_v2 / MASKING-RISK warning) shows where "
                            "a weak target would be missing without a flag",),
                        r.input_status, tuple(warns), MappingProxyType(dict(SCOPE_8_11_STATUS)), SCOPE_8_11_TEXT,
                        masking_floor_v2=m_floor, masking_loss_db=m_loss, masking_risk=m_risk, n_masking_risk_undetected=n_risk_und,
                        background_elevated=elev, background_reference_v2=ref_bg)


# --------------------------------------------------------------------------------------------------- measured P_fa
@dataclass(frozen=True)
class PfaMeasurement:
    """EMPIRICAL false-alarm rate of the map CFAR on NOISE-ONLY maps. p_hat = false alarms / evaluated cells (pooled), se_between =
    std of the per-record rate / sqrt(R) (valid because the records are independent; cells inside a record are not), z = (p_hat -
    p_design) / se_between. design_status: the design status of the first map (EVALUATED / NOT_EVALUATED); consistent_fraction =
    fraction of the maps whose measured noise check was CONSISTENT. pfa_moment_matched: the MODEL approximation (None if n/a).
    The deviation is EMPIRICAL: it is reported, not explained away; where design_status is NOT_EVALUATED a deviation is expected."""
    n_records: int
    n_cells_evaluated: int
    n_false_alarms: int
    p_hat: float
    p_design: float
    ratio_to_design: float
    se_between: float
    z: float
    consistent_with_design_5se: bool
    design_status: str
    design_reasons: tuple
    consistent_fraction: float
    pfa_moment_matched: object
    note: str
    scope_8_11: str = SCOPE_8_11_TEXT
    label: str = "EMPIRICAL"


def measure_pfa(maps, *, n_train, n_guard, pfa, noise_only: bool, edge="not_evaluated", min_train=None) -> PfaMeasurement:
    """Run the map CA-CFAR on every map of `maps` (an iterable of RangeDopplerMap, all the SAME geometry, each a SEEDED noise-only
    realization: `noise_only=True` is the caller's DECLARATION and is required) and count the detections as false alarms. The whole
    valid map is declared the noise region of the measured hypothesis check. Needs >= 10 maps. EMPIRICAL (see PfaMeasurement)."""
    if noise_only is not True:
        raise Stage8Refusal("noise_only", "the measurement counts every detection as a false alarm: declare noise_only=True for maps that "
                            "hold no target")
    fa, ev, rates, ok, first, n = 0, 0, [], 0, None, 0
    for mp in maps:
        det = ca_cfar_map(mp, n_train=n_train, n_guard=n_guard, pfa=pfa, edge=edge, min_train=min_train, noise_mask=np.array(mp.valid))
        if first is None:
            first = det
            geom = (mp.values.shape, mp.window_range_name, mp.window_doppler_name, mp.n_fft_range, mp.n_fft_doppler)
        elif (mp.values.shape, mp.window_range_name, mp.window_doppler_name, mp.n_fft_range, mp.n_fft_doppler) != geom:
            raise Stage8Refusal("maps", "all maps must have the same geometry (shape, windows, n_fft)")
        d, e = det.n_detections, det.cfar.n_evaluated
        fa, ev, n = fa + d, ev + e, n + 1
        rates.append(d / e if e else math.nan)
        ok += int(det.noise_check is not None and det.noise_check.status == "CONSISTENT")
    if n < 10 or ev == 0:
        raise Stage8Refusal("maps", f"need at least 10 maps with evaluated cells, got {n} map(s) / {ev} evaluated cell(s)")
    rr = np.array(rates, dtype=float)
    se = float(np.std(rr, ddof=1) / math.sqrt(n))
    p_hat = fa / ev
    z = (p_hat - float(pfa)) / se if se > 0 else math.inf
    note = ("EMPIRICAL: seeded noise-only maps; cells inside a record are correlated by the windows, so the standard error comes from "
            "the between-record scatter; " + ("the design hypotheses hold (status EVALUATED): the design value should be recovered"
                                              if first.pfa_design_status == "EVALUATED" else
                                              "the independence hypotheses do NOT hold (NOT_EVALUATED): the deviation is expected and is a property of the map, "
                                              "not an error of the CFAR core"))
    return PfaMeasurement(n, ev, fa, p_hat, float(pfa), p_hat / float(pfa), se, float(z), bool(abs(z) <= 5.0), first.pfa_design_status,
                          first.pfa_design_reasons, ok / n, first.pfa_moment_matched, note)


# ------------------------------------------------------------------------------------------- multiple targets: separability
@dataclass(frozen=True)
class AxisSeparability:
    """Separability of two EQUAL targets that differ along one axis of the map. rayleigh_cell = one resolution cell (m or m/s);
    threshold_bins[phase_name] = separation (resolution cells) at which two maxima appear (None with status NO_THRESHOLD when
    two lobes exist at any separation: biased, not resolution), threshold_units = the same in m or m/s, ratio_to_rayleigh, status per
    phase; enbw_bins of the window. Depends on the relative phase: 'in_phase' (0) is the hardest case, 'quadrature' (pi/2)."""
    axis: str
    window_name: str
    n_samples: int
    enbw_bins: float
    unit: str
    rayleigh_cell: float
    threshold_bins: MappingProxyType
    threshold_units: MappingProxyType
    ratio_to_rayleigh: MappingProxyType
    status: MappingProxyType
    note: str
    label: str = LABEL


@dataclass(frozen=True)
class SeparabilityReport:
    """Separability thresholds along range and velocity of a map (see the module docstring). Valid for targets of EQUAL amplitude
    that differ along ONE axis; 'two maxima' is NOT a resolution guarantee. scope_8_11 states the PARTIAL scope."""
    range_axis: AxisSeparability
    velocity_axis: AxisSeparability
    scope_8_11_status: MappingProxyType = MappingProxyType(dict(SCOPE_8_11_STATUS))
    scope_8_11: str = SCOPE_8_11_TEXT
    label: str = LABEL


def _axis_sep(axis, window, name, n, cell, unit, phases):
    th, tu, ra, stt = {}, {}, {}, {}
    enbw = float(n * np.sum(window ** 2) / np.sum(window) ** 2)
    for pname, ph in phases.items():
        try:
            t = _st.two_target_doppler_threshold(window, n, phase_rad=ph)
        except _st.Stage8SlowTimeRefusal as exc:
            raise _lift(exc) from exc
        th[pname] = t.threshold_bins
        tu[pname] = None if t.threshold_bins is None else t.threshold_bins * cell
        ra[pname] = t.ratio_to_rayleigh
        stt[pname] = t.status
    return AxisSeparability(axis, name, n, enbw, unit, cell, MappingProxyType(th), MappingProxyType(tu), MappingProxyType(ra),
                            MappingProxyType(stt),
                            "thresholds are in resolution cells (1 cell = 1 / T_obs of the axis); zero padding does not change them")


def separability(rdmap: _rm.RangeDopplerMap, phases=None) -> SeparabilityReport:
    """Two-target separability thresholds along range and velocity for the windows of `rdmap` (see the module docstring).
    phases: mapping {name: relative phase in rad at the record centre}, default {'in_phase': 0, 'quadrature': pi/2}."""
    r = _map(rdmap)
    ph = {"in_phase": 0.0, "quadrature": 0.5 * math.pi} if phases is None else dict(phases)
    if not ph:
        raise Stage8Refusal("phases", "give at least one phase")
    return SeparabilityReport(
        _axis_sep("range", r.window_range, r.window_range_name, r.n_fast, r.range_resolution_m, "m", ph),
        _axis_sep("velocity", r.window_doppler, r.window_doppler_name, r.n_chirps, r.velocity_resolution_mps, "m/s", ph))


# ---------------------------------------------------------------------------------------------- multiple targets: masking
def masking_level_db(window, delta_bins, *, neighbourhood_bins=0.5) -> float:
    """EXACT leakage of a strong target at `delta_bins` (resolution cells of the axis) away: the SUPREMUM of 20 log10(|W(x)| / |W(0)|)
    over |x - delta| <= neighbourhood_bins (the weak target's grid cell may sit that far from the nominal offset; scan step 1/256 bin).
    NEGATIVE dB (0 dB at delta = 0). W = dsp_window.window_dtft of the window array (exact sum)."""
    w = np.asarray(window, dtype=float)
    d = abs(_num(delta_bins, "delta_bins"))
    nb = _num(neighbourhood_bins, "neighbourhood_bins", nonneg=True)
    try:
        w0 = abs(complex(_win.window_dtft(w, np.array([0.0]))[0]))
        x = np.arange(max(0.0, d - nb), d + nb + 0.5 * MASK_GRID_STEP_BINS, MASK_GRID_STEP_BINS)
        mag = np.abs(_win.window_dtft(w, x))
    except _win.Stage8WindowRefusal as exc:
        raise _lift(exc) from exc
    return float(20.0 * math.log10(max(float(np.max(mag)) / w0, 1e-300)))


@dataclass(frozen=True)
class MaskingReport:
    """Sidelobe masking of a weak target by a strong one. delta_range_bins / delta_velocity_bins = the separations in resolution cells,
    leakage_*_db = window leakage of the strong target at that offset (supremum over the neighbourhood), leakage_db = their SUM (separable
    windows), weak_to_strong_db = the declared amplitude ratio, margin_db = weak_to_strong_db - leakage_db, masked = margin_db <= 0
    (amplitude criterion, EDUCATIONAL: a favourable phase can still show a bump, an unfavourable one a dip: the report only says
    that the weak target does not stand above the strong one's leakage). scope_8_11 states the PARTIAL scope."""
    delta_range_bins: float
    delta_velocity_bins: float
    leakage_range_db: float
    leakage_velocity_db: float
    leakage_db: float
    weak_to_strong_db: float
    margin_db: float
    masked: bool
    neighbourhood_bins: float
    note: str
    scope_8_11_status: MappingProxyType = MappingProxyType(dict(SCOPE_8_11_STATUS))
    scope_8_11: str = SCOPE_8_11_TEXT
    label: str = LABEL


def masking_report(rdmap: _rm.RangeDopplerMap, delta_range_m: float, delta_velocity_mps: float, weak_to_strong_db: float, *,
                   neighbourhood_bins: float = 0.5) -> MaskingReport:
    """Is a weak target (amplitude `weak_to_strong_db` dB relative to the strong one, NEGATIVE for weaker) masked by the strong target's
    window leakage at separation (delta_range_m, delta_velocity_mps)? Both separations 0 = the same cell: REFUSED ('delta')."""
    r = _map(rdmap)
    dr_, dv_ = abs(_num(delta_range_m, "delta_range_m")), abs(_num(delta_velocity_mps, "delta_velocity_mps"))
    if dr_ == 0.0 and dv_ == 0.0:
        raise Stage8Refusal("delta", "the two targets are in the same cell: unresolvable by construction")
    wdb = _num(weak_to_strong_db, "weak_to_strong_db")
    br, bv = dr_ / r.range_resolution_m, dv_ / r.velocity_resolution_mps
    lr = masking_level_db(r.window_range, br, neighbourhood_bins=neighbourhood_bins)
    lv = masking_level_db(r.window_doppler, bv, neighbourhood_bins=neighbourhood_bins)
    leak = lr + lv
    margin = wdb - leak
    return MaskingReport(br, bv, lr, lv, leak, wdb, margin, bool(margin <= 0.0), float(neighbourhood_bins),
                         "amplitude criterion: masked when the weak target is at or below the strong target's window leakage at its "
                         "position (supremum over the neighbourhood); the coherent sum can still show a bump or a dip depending on the "
                         "relative phase")
