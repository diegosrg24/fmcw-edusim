"""Stage 8 - DSP, increment 8.10: range-Doppler map of the sampled IF record of repeated chirps. SYNTHETIC / educational.

Plan: docs/ROADMAP.md, Stage 8, item 8.10. Record: build_stage8/8.10_8.11/IMPLEMENTATION_NOTES.md.
Imports: dsp_slowtime (slow-time matrix, per-chirp range FFT), dsp_radar (the single source of the signed radar conventions),
dsp_window, dsp_record, dsp_spectrum. Nothing here detects targets (that is dsp_detect) or touches Stages 1-7.

WHAT IT IS. A two-dimensional windowed transform of the M x K fast-time x slow-time matrix of a repeated-chirp record:
  1) per-chirp range FFT with window w_r (length K, applied BEFORE zero padding to n_fft_range >= K),
  2) per-range-bin slow-time (Doppler) FFT with window w_d (length M, BEFORE zero padding to n_fft_doppler >= M).
The map is `values[d, r]`: axis 0 = Doppler (ascending f_D, i.e. DESCENDING velocity: v = -lambda f_D / 2), axis 1 = range-bin order
of the per-chirp spectrum (I/Q: ascending beat frequency = DESCENDING range for an up ramp S > 0 because R = -c f_b / (2 S);
real channel: ascending |f_b| = ascending range). The axes arrays `range_m`, `velocity_mps`, `doppler_hz`, `beat_freq_hz` are the
truth; nothing assumes an order.

SIGNED CONVENTIONS (dsp_radar; verified against the Stage 5 output by tests/test_stage8_radar.py and re-measured here):
    v = dR/dt, v > 0 RECEDING; f_D = -2 v / lambda (> 0 approaching); complex beat f_b = -S tau + f_D; slow-time phase per chirp
    2 pi f_D T_rep = -4 pi v T_rep / lambda; I/Q line at +f_b.  A REAL channel cannot observe the sign of f_b: the declared
    `beat_sign` (+1 / -1) is a HYPOTHESIS (-1: the up-ramp line is conj(z), the whole range-profile matrix is conjugated before the
    Doppler transform); without it the real route is REFUSED (parameter 'beat_sign').  The range axis of a MOVING target is
    APPARENT (sawtooth range-Doppler coupling R_app - R = -c f_D / (2 S), reported per peak as `coupling_bias_m`, never applied).

NORMALISATION (EXACT; derived here). With X_r[m, k] = sum_n w_r[n] x[m, n] exp(-j 2 pi k n / n_r) and
X[d, k] = sum_m w_d[m] X_r[m, k] exp(-j 2 pi d m / n_d) the map value is  X / (sum(w_r) sum(w_d)) (x 2 for a real one-sided range
spectrum, bins 1 .. n_r/2-1).  A complex tone x[m, n] = A exp(j 2 pi (k0 n / n_r + d0 m / n_d)) centred on a grid cell has
|X| = A sum(w_r) sum(w_d) = A (K CG_r) (M CG_d)  (CG = sum(w)/N the coherent gain) and therefore reads A in the map: the
magnitude normalisation is the PRODUCT of the two coherent gains times K M (`gain`).  A REAL tone A cos(...) in the real channel puts
A/2 in the positive-frequency line (raw (A/2) K M CG_r CG_d) and the doubling restores A.  (The 'A K M CG_r CG_d / 4' form is that
of a tone that is real in BOTH dimensions; the slow-time series of a range bin is complex, so the Doppler transform adds no
factor 1/2.)  The per-cell noise variance of white input noise of variance s^2 (E|x|^2 = s^2) is
        s^2 [sum(w_r^2)/sum(w_r)^2] [sum(w_d^2)/sum(w_d)^2] = s^2 ENBW_r ENBW_d / (K M)      (x 4 for the real one-sided doubling).
dB: `to_db(rdmap, reference_amplitude_v)` = 20 log10(|X| / reference), the reference is a REQUIRED argument (no default).

DYNAMIC RANGE INDICATOR (EDUCATIONAL; two named mechanisms only).  (a) window sidelobes: a strong target leaks along its row /
column at the window peak sidelobe level, so a weaker target there cannot be seen below -PSL = min(-PSL_r, -PSL_d) dB
(EMPIRICAL grid read-off of dsp_window.peak_sidelobe_level_db); (b) the 7.1 quantization floor Delta^2/12 per real ADC channel
(MODEL: uniform / white WITHIN a chirp / signal-independent, no saturation, input spanning many LSB; carried with the Stage 7.3
validity; NOT_EVALUATED when Delta is unknown or a sample saturates) mapped through the formula above.  TWO floors per cell:
  * `noise_floor_v2` (white ACROSS chirps too): s^2 fac_r fac_d, fac = sum(w^2)/sum(w)^2 (the error of a chirp differs from the next:
    rows of a moving scene, or a record with added analog noise);
  * `noise_floor_coherent_v2` (error IDENTICAL in every chirp): s^2 fac_r (sum|w_d| / sum(w_d))^2 = noise_floor_v2 M / ENBW_d for a
    non-negative window.  For a chirp-periodic (stationary) record the quantization error repeats chirp after chirp and adds COHERENTLY
    in the f_D = 0 row (derived: |sum_m w_d[m] E|^2 / sum(w_d)^2 = |E|^2); the stationary scene is the ONLY I/Q route Stage 6 / 7 can
    produce.  Any chirp-to-chirp correlation of the error gives a cell variance <= this value (Cauchy-Schwarz / triangle inequality
    on the weights), so it is the WORST CASE of the model, about 10 log10(M / ENBW_d) dB above the white floor (EXACT given the model).
    Measured on the Stage 7 unity-chain record of the tests: the f_D = 0 row of the error map sits at 0.8 - 1.2 times the coherent
    floor (single realization, EMPIRICAL scatter) and 20 - 45 times above the white one (12-bit and 4-bit, three windows).
The quantization limit and the indicator use the COHERENT (conservative) floor; the white-across-chirps limit is reported separately
(`quantization_limit_white_db`) and every summary / warning says so.  indicator = min over the evaluated mechanisms of the dB distance
of the strongest cell to the mechanism's floor.  The analog noise, DC leakage and any spur are NOT included (they can only lower the
true dynamic range): it is an INDICATOR, neither an upper nor a lower bound, not a specification and not a certified accuracy bound.

RANGE MIGRATION / DOPPLER AMBIGUITY STATUS.  Doppler: unambiguous interval |v| < v_max = lambda / (4 T_rep) (Richards Sec. 3.1.3 blind
Doppler = PRF, CONFIRMED in plan 5.0 / LITERATURE_STATUS; the factor 2 between f_D and v is the project convention); a peak within
10 % of the edge is NEAR_LIMIT; with a declared |v| bound >= v_max the map is AMBIGUOUS; with nothing declared UNKNOWN_BOUND (the map
alone cannot tell: no silent unwrap, aliases listed).  Migration: |v| M T_rep / cell > 1 (DECLARED convention of dsp_radar,
not a theorem) -> MIGRATES: the slow-time model of the bin no longer holds and the peak is smeared; `migration_free_speed_mps` =
cell / (M T_rep) is the largest |v| with ratio <= 1.  Range migration is NOT compensated.

WAVELENGTH.  Velocities use the `wavelength_m` the CALLER declares (no automatic choice); for a chirp the Doppler corresponds to the
instantaneous transmit frequency, so with the nominal centre carrier the velocity scale carries up to (B/2)/(f0 + B/2) relative
error (dsp_slowtime docstring).  The f_D axis (Hz) is exact.

INPUT STATUS.  The Stage 7 flags (Nyquist, analog bound, bound_over_half_lsb, n_saturated, n_masked, n_warm_up, 7.3 validity) of the
record are carried into every map; `input_certified` False whenever one is violated or UNKNOWN (plain arrays are never certified).

KINDS.  EXACT relation: layout / index algebra, normalisation, resolutions, the DFT axes.  MODEL approximation: stop-and-hop slow
time, single target per cell, Delta^2/12, first-order Doppler.  NUMERICAL discretization: FFT rounding ~ eps log2 N, the window
sidelobe read-off (grid 1/64 bin).  EDUCATIONAL simplification: point targets, no I/Q imbalance correction (NOT in the ROADMAP list:
requested -> REFUSED 'iq_imbalance_correction'), no clutter (DEFERRED, see dsp_detect), no range-migration compensation.

LITERATURE (read-only; nothing copied; build_stage8/lit/LITERATURE_STATUS.md).  Richards 2nd ed. Sec. 5.3.1-5.3.3, PDF pp. 369-377
(slow-time DTFT, windowed DFT, noise in the DFT: CONFIRMED / CONFIRMED AS PRINTED there); Sec. 3.1.3 PDF pp. 188-189; Sec. 4.6.5
PDF pp. 277-283 (stretch processing, range-Doppler coupling).  Everything else here is DERIVED in-project.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from . import dsp_radar as _dr
from . import dsp_record as _rec
from . import dsp_slowtime as _st
from . import dsp_spectrum as _sp
from . import dsp_window as _win
from . import stage7 as _s7

LABEL = "SYNTHETIC"
SCOPE = ("Stage 8.10 range-Doppler map (2-D windowed transform, axes in m and m/s, normalisation by the two coherent gains, dB with an "
         "explicit reference, dynamic-range indicator, range-migration and Doppler-ambiguity status; real and I/Q routes); no "
         "detection (dsp_detect), no clutter, no I/Q imbalance correction, no certified accuracy bound")
EDGE_FRACTION = _st.EDGE_FRACTION       # POLICY (shared with dsp_slowtime): |increment| > pi (1 - 0.1) is NEAR_LIMIT
HYPOTHESES = MappingProxyType({
    "model": "stop-and-hop slow time, point targets, constant radial velocity, no range-migration compensation, no clutter",
    "sign": "real channel: the sign of f_b is a declared hypothesis (beat_sign); I/Q: measured (IQ_LINE_SIGN = +1)",
    "ambiguity": "Doppler known modulo 1 / T_rep (|v| >= lambda / (4 T_rep) aliases); no silent unwrap",
    "quantization": "Delta^2/12 floor: uniform / white / signal-independent error, no saturation, input spanning many LSB (MODEL)",
    "uncertainty": "exact resolution / bin spacing only; NO certified accuracy bound",
})
UNITS = MappingProxyType({
    "values": "same unit as the record samples (V), peak amplitude of a bin-centred tone", "range_m": "m (apparent for a moving target)",
    "velocity_mps": "m/s (v > 0 receding)", "doppler_hz": "Hz (f_D > 0 approaching)", "beat_freq_hz": "Hz",
    "db": "dB re the explicit reference amplitude", "noise_floor": "V^2 per cell (power)", "dynamic_range": "dB"})
KINDS = MappingProxyType({
    "layout": "EXACT (index algebra)", "normalisation": "EXACT (product of the two coherent gains)",
    "axes": "EXACT (DFT frequency axes mapped through the dsp_radar relations)", "fft": "NUMERICAL (eps log2 N)",
    "dynamic_range": "EDUCATIONAL indicator: window sidelobes (EMPIRICAL grid read-off) and Delta^2/12 (MODEL)",
    "migration": "MODEL indicator (declared threshold ratio > 1)", "ambiguity": "EXACT relation given the model",
})
CONVENTIONS = MappingProxyType({
    "axes": "values[d, r]: axis 0 Doppler ascending f_D (velocity descending), axis 1 per-chirp spectrum order (see axes arrays)",
    "normalisation": "values = X / (sum(w_r) sum(w_d)) (x2 real one-sided): a bin-centred tone of amplitude A reads A",
    "real_route": "one-sided range spectrum (DC and Nyquist bins invalid: not circular); beat_sign declared (-1 conjugates)",
    "windows": "periodic (DFT-even) names of dsp_window or ndarrays; applied before zero padding; padding never improves resolution",
})
_Q_FACTOR_REAL = 4.0                     # real one-sided doubling: |2 X / sum(w)|^2 = 4 |X|^2 / sum(w)^2 (EXACT)


class Stage8Refusal(ValueError):
    """A case the 8.10 range-Doppler map does not support or an invalid parameter. `parameter` names the offending parameter."""

    def __init__(self, parameter: str, message: str):
        super().__init__(f"{parameter}: {message}")
        self.parameter = parameter


_LOWER = (_st.Stage8SlowTimeRefusal, _sp.Stage8SpectrumRefusal, _win.Stage8WindowRefusal, _dr.Stage8Refusal, _rec.Stage8Refusal)


def _lift(exc):
    """Re-raise a lower-module refusal with the SAME parameter and its message WITHOUT the 'parameter: ' prefix it already carries (the
    prefix is added once, by this class)."""
    p = getattr(exc, "parameter", "input")
    s = str(exc)
    return Stage8Refusal(p, s[len(p) + 2:] if s.startswith(p + ": ") else s)


def _ro(a):
    a = np.array(a, copy=True)
    a.setflags(write=False)
    return a


def _num(x, name, *, positive=False, nonzero=False):
    if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise Stage8Refusal(name, f"must be a finite real number, got {x!r}")
    v = float(x)
    if not math.isfinite(v):
        raise Stage8Refusal(name, f"must be finite, got {x!r}")
    if positive and not v > 0.0:
        raise Stage8Refusal(name, f"must be > 0, got {x!r}")
    if nonzero and v == 0.0:
        raise Stage8Refusal(name, "must be non-zero")
    return v


def _resolve_window(window, n, parameter):
    """(ndarray of length n, name): None -> rectangular; a dsp_window name -> its periodic form; an ndarray of length n -> as given."""
    try:
        if window is None:
            return np.ones(n), "rectangular"
        if isinstance(window, str):
            if window not in _win.WINDOW_NAMES:
                raise Stage8Refusal(parameter, f"unknown window {window!r}; use one of {_win.WINDOW_NAMES}, an ndarray or None")
            return (np.ones(n) if window == "rectangular" else _win.make_window(window, n)), window
        w = np.asarray(window)
        if w.ndim != 1 or w.size != n or np.iscomplexobj(w) or w.dtype == bool or not np.issubdtype(w.dtype, np.number):
            raise Stage8Refusal(parameter, f"an ndarray window must be real, 1-D of length {n}, got shape {w.shape}")
        w = np.asarray(w, dtype=float)
        if not (np.all(np.isfinite(w)) and float(np.sum(w)) > 0.0 and float(np.sum(w * w)) > 0.0):
            raise Stage8Refusal(parameter, "window must be finite with sum(w) > 0")
        return w, "custom"
    except _LOWER as exc:
        raise _lift(exc) from exc


# ------------------------------------------------------------------------------------------------------ result types
@dataclass(frozen=True)
class DynamicRange:
    """Dynamic-range indicator of a map (see the module docstring). window_*: peak sidelobe level (NEGATIVE dB re the mainlobe,
    EMPIRICAL grid read-off) per axis, `window_limit_db` = -max(PSL_r, PSL_d) (None with the reason in window_status when the
    read-off is not possible). quantization_*: the MODEL noise floor of a map cell in V^2 and the strongest cell's power; status
    EVALUATED / NOT_EVALUATED (reason). TWO floors: `noise_floor_v2` = error independent from chirp to chirp (white across chirps),
    `noise_floor_coherent_v2` = error IDENTICAL in every chirp (stationary / chirp-periodic record, f_D = 0 row; the WORST CASE of the
    model, noise_floor_v2 M / ENBW_d). `quantization_limit_db` (and the indicator) use the COHERENT floor; `quantization_limit_white_db`
    is the value if the error decorrelates between chirps. indicator_db = min of the evaluated limits, `limiting` names the mechanism.
    An INDICATOR (analog noise, spurs, clutter not included), neither an upper nor a lower bound, NOT a specification."""
    window_status: str
    psl_range_db: object
    psl_doppler_db: object
    window_limit_db: object
    quantization_status: str
    quantization_reason: str
    noise_floor_v2: object
    strongest_power_v2: float
    quantization_limit_db: object
    indicator_db: object
    limiting: str
    note: str
    noise_floor_coherent_v2: object = None
    quantization_limit_white_db: object = None
    label: str = LABEL


@dataclass(frozen=True)
class AmbiguityStatus:
    """Map-level Doppler-ambiguity and range-migration status. v_max = lambda / (4 T_rep) (unambiguous |v| < v_max); doppler:
    UNKNOWN_BOUND (no declared bound), AMBIGUOUS (declared |v| bound >= v_max) or UNAMBIGUOUS_UNDER_DECLARED_BOUND;
    migration: for the declared bound, ratio = |v| M T_rep / cell and MIGRATES / WITHIN_CELL, else UNKNOWN_BOUND (see the peaks);
    migration_free_speed_mps = cell / (M T_rep). The cell is the range-bin SPACING c / (2 |S| t_fast), not a -3 dB width."""
    v_max_mps: float
    doppler_nyquist_hz: float
    ambiguity_interval_mps: float
    v_declared_max_mps: object
    doppler: str
    cell_m: float
    coherent_distance_per_mps_m: float
    migration_free_speed_mps: float
    migration_ratio_declared: object
    migration: str
    note: str
    label: str = LABEL


@dataclass(frozen=True, eq=False)
class RangeDopplerMap:
    """The 8.10 map. values[d, r] complex (magnitude reads A for a bin-centred tone of amplitude A: see the module docstring),
    range_m[r] (apparent, signed for I/Q), beat_freq_hz[r], doppler_hz[d] / velocity_mps[d] (descending), valid[d, r] (False in
    the real route's DC and Nyquist columns), range_physical[r] (R >= 0). Windows: names, arrays, sum(w), coherent gain CG = sum(w)/N,
    ENBW in bins; gain = sum(w_r) sum(w_d) (the normalisation); resolutions: range_resolution_m (c / (2 |S| t_fast)),
    velocity_resolution_mps, doppler_resolution_hz, grid spacings (NOT resolutions). dynamic_range, ambiguity, input_status /
    input_certified, warnings, provenance. SYNTHETIC; read-only arrays."""
    values: np.ndarray
    range_m: np.ndarray
    beat_freq_hz: np.ndarray
    doppler_hz: np.ndarray
    velocity_mps: np.ndarray
    valid: np.ndarray
    range_physical: np.ndarray
    is_iq: bool
    beat_sign: object
    conjugated: bool
    window_range_name: str
    window_doppler_name: str
    window_range: np.ndarray
    window_doppler: np.ndarray
    sum_w_range: float
    sum_w_doppler: float
    coherent_gain_range: float
    coherent_gain_doppler: float
    enbw_range_bins: float
    enbw_doppler_bins: float
    gain: float
    n_chirps: int
    n_fast: int
    n_fft_range: int
    n_fft_doppler: int
    fs_hz: float
    t_rep_s: float
    t_fast_s: float
    slope_hz_per_s: float
    wavelength_m: float
    c_mps: float
    range_resolution_m: float
    velocity_resolution_mps: float
    doppler_resolution_hz: float
    range_grid_spacing_m: float
    velocity_grid_spacing_mps: float
    dynamic_range: DynamicRange
    ambiguity: AmbiguityStatus
    input_status: object
    warnings: tuple
    provenance: MappingProxyType
    label: str = LABEL
    scope: str = SCOPE
    matrix: object = None                 # the dsp_slowtime.SlowTimeMatrix the map was computed from (layout, exclusions)

    @property
    def input_certified(self) -> bool:
        return self.input_status.input_certified

    @property
    def magnitude(self) -> np.ndarray:
        return np.abs(self.values)

    @property
    def power(self) -> np.ndarray:
        return np.abs(self.values) ** 2

    @property
    def shape(self) -> tuple:
        return self.values.shape

    def cell_of(self, range_m: float, velocity_mps: float) -> tuple:
        """(d, r) of the grid cell nearest to (range_m, velocity_mps) among the VALID cells (the axes are not assumed sorted)."""
        rr = np.where(self.valid.any(axis=0), np.abs(self.range_m - _num(range_m, "range_m")), np.inf)
        return int(np.argmin(np.abs(self.velocity_mps - _num(velocity_mps, "velocity_mps")))), int(np.argmin(rr))

    def summary(self) -> str:
        dr_ = self.dynamic_range
        st = self.input_status
        out = [f"Stage 8.10 range-Doppler map [{self.label}] {'I/Q' if self.is_iq else 'real (beat_sign ' + str(self.beat_sign) + ')'}"
               f": {self.values.shape[0]} Doppler x {self.values.shape[1]} range cells",
               f"windows: range {self.window_range_name} (K = {self.n_fast}, n_fft {self.n_fft_range}, ENBW {self.enbw_range_bins:.4g} "
               f"bins), Doppler {self.window_doppler_name} (M = {self.n_chirps}, n_fft {self.n_fft_doppler}, ENBW "
               f"{self.enbw_doppler_bins:.4g} bins); normalisation gain sum(w_r) sum(w_d) = {self.gain:.9g}",
               f"resolution cells (spacing, NOT accuracy, NOT improved by zero padding): range {self.range_resolution_m:.6g} m, "
               f"velocity {self.velocity_resolution_mps:.6g} m/s ({self.doppler_resolution_hz:.6g} Hz); grid spacing "
               f"{self.range_grid_spacing_m:.6g} m / {self.velocity_grid_spacing_mps:.6g} m/s",
               f"Doppler: v_max = lambda/(4 T_rep) = {self.ambiguity.v_max_mps:.6g} m/s ({self.ambiguity.doppler}); migration: "
               f"{self.ambiguity.migration} (free speed {self.ambiguity.migration_free_speed_mps:.6g} m/s)",
               f"dynamic-range indicator: {dr_.indicator_db if dr_.indicator_db is None else format(dr_.indicator_db, '.4g')} dB "
               f"(limiting: {dr_.limiting}); window {dr_.window_status}; quantization {dr_.quantization_status}"
               + ("" if dr_.quantization_status != "EVALUATED" else
                  f" (limit {dr_.quantization_limit_db:.4g} dB at the chirp-coherent WORST-CASE floor, error identical in every chirp "
                  f"as in a stationary record; {dr_.quantization_limit_white_db:.4g} dB if the error decorrelates between chirps; "
                  "an indicator, NOT an upper bound)"),
               f"input: Nyquist {st.nyquist_status}; bound_over_half_lsb {st.bound_over_half_lsb:.6g}; saturated {st.n_saturated}; "
               f"warm-up {st.n_warm_up}; 7.3 {st.validity_7_3}; input_certified = {self.input_certified}"]
        out.extend("  not certified: " + r for r in st.reasons_not_certified)
        out.extend("WARNING: " + w for w in self.warnings)
        out.append("uncertainty: exact resolution / bin spacing only; Stage 8 produces NO certified accuracy bound")
        return "\n".join(out)


@dataclass(frozen=True)
class MapPeak:
    """One local maximum of the map magnitude. (row, col) = (Doppler, range) indices; range_m is APPARENT (coupling_bias_m =
    -c f_D / (2 S) is the sawtooth bias R_app - R, informational, never applied); doppler_ambiguity: NEAR_LIMIT when |f_D T_rep|
    > 0.5 (1 - 0.1), else UNKNOWN_BOUND / AMBIGUOUS / UNAMBIGUOUS_UNDER_DECLARED_BOUND as the map's; aliases_mps = velocities with
    the same wrapped Doppler (k = -2 .. 2, none preferred); migration_ratio = |v| M T_rep / cell, migration MIGRATES / WITHIN_CELL.
    The position is a GRID cell (no interpolation): its uncertainty statement is the cell spacing."""
    row: int
    col: int
    range_m: float
    velocity_mps: float
    doppler_hz: float
    amplitude_v: float
    power_v2: float
    range_physical: bool
    coupling_bias_m: float
    doppler_ambiguity: str
    aliases_mps: tuple
    migration_ratio: float
    migration: str
    input_certified: bool
    label: str = LABEL


# -------------------------------------------------------------------------------------------------- source helpers
def _steps_of(source):
    """{channel name: Delta (V)} of the ADC channels of a Stage 7 result / record; {} when unknown."""
    if isinstance(source, _s7.Stage7Result):
        return {c.name: float(c.adc_config.step_v) for c in source.channels}
    if isinstance(source, _rec.SampledRecord):
        return {k: float(v) for k, v in source.delta_v.items()}
    return {}


def _quantization_floor(steps, matrix, wr, wd):
    """(status, reason, white floor, coherent floor), floors in V^2 per map cell: the MODEL Delta^2/12 per real channel through the map
    normalisation. white = error independent from chirp to chirp: s^2 fac_r fac_d; coherent = error identical in every chirp (worst case
    over any chirp-to-chirp correlation): s^2 fac_r (sum|w_d| / sum w_d)^2 (module docstring)."""
    st = matrix.input_status
    if not steps:
        return "NOT_EVALUATED", "the ADC step Delta is UNKNOWN (plain data / slow-time matrix): pass quantization_step_v", None, None
    names = matrix.channels
    if any(n not in steps for n in names):
        return "NOT_EVALUATED", f"Delta unknown for channel(s) {[n for n in names if n not in steps]}", None, None
    if st.n_saturated:
        return "NOT_EVALUATED", f"{st.n_saturated} saturated sample(s): the Delta^2/12 hypothesis (no saturation) fails", None, None
    var = sum(steps[n] ** 2 / 12.0 for n in names)             # complex I/Q: E|x|^2 = sum of the channel variances
    rfac = 1.0 if matrix.is_iq else _Q_FACTOR_REAL
    fr = float(np.sum(wr * wr) / np.sum(wr) ** 2)
    fd = float(np.sum(wd * wd) / np.sum(wd) ** 2)
    coh = float(np.sum(np.abs(wd)) / np.sum(wd)) ** 2              # 1 for a non-negative window
    note = ("MODEL Delta^2/12 (uniform, white WITHIN a chirp, independent of the signal; 7.3 validity " + str(st.validity_7_3) + "). Two "
            "floors: noise_floor_v2 assumes the error is independent from chirp to chirp (moving scene, added analog noise); the quantization "
            "error of a chirp-periodic (stationary) record, the ONLY I/Q route of Stage 6 / 7, REPEATS in every chirp and adds coherently in "
            "the f_D = 0 row, about 10 log10(M / ENBW_d) dB higher: noise_floor_coherent_v2 (the worst case over any chirp-to-chirp "
            "correlation). The quantization limit and the indicator use the COHERENT floor")
    return "EVALUATED", note, var * rfac * fr * fd, var * rfac * fr * coh


def _psl(w, label):
    try:
        return float(_win.peak_sidelobe_level_db(w)), None
    except _win.Stage8WindowRefusal as exc:
        return None, f"{label}: {exc}"
    except ValueError as exc:                                  # pragma: no cover - defensive
        return None, f"{label}: {exc}"


def _dynamic_range(values, valid, wr, wd, steps, matrix):
    pr, er = _psl(wr, "range window")
    pd, ed = _psl(wd, "Doppler window")
    if pr is None or pd is None:
        w_status, w_lim = "NOT_EVALUATED: " + "; ".join(e for e in (er, ed) if e), None
    else:
        w_status, w_lim = "EVALUATED (EMPIRICAL grid read-off)", -max(pr, pd)
    power = np.abs(values) ** 2
    strongest = float(np.max(np.where(valid, power, 0.0)))
    q_status, q_reason, floor, floor_coh = _quantization_floor(steps, matrix, wr, wd)
    if floor is not None and floor > 0.0 and strongest > 0.0:
        q_lim = 10.0 * math.log10(strongest / floor_coh)          # the CONSERVATIVE (chirp-coherent) floor limits the indicator
        q_lim_white = 10.0 * math.log10(strongest / floor)
    else:
        q_lim = q_lim_white = None
        if q_status == "EVALUATED":
            q_status, q_reason = "NOT_EVALUATED", "the strongest cell is zero"
    lims = [(w_lim, "window sidelobes"), (q_lim, "quantization floor Delta^2/12 (chirp-coherent worst case)")]
    ev = [(v, n) for v, n in lims if v is not None]
    if ev:
        ind, lim = min(ev, key=lambda t: t[0])
    else:
        ind, lim = None, "NOT_EVALUATED"
    note = ("indicator = min of the window-sidelobe limit and the quantization-limited ratio at the chirp-coherent WORST-CASE floor "
            "(the white-across-chirps value is quantization_limit_white_db); analog noise, DC leakage, spurs and clutter are NOT included "
            "(they can only lower the true dynamic range); an indicator, neither an upper nor a lower bound, not a specification and not a "
            "certified accuracy bound")
    return DynamicRange(w_status, pr, pd, w_lim, q_status, q_reason, floor, strongest, q_lim, ind, lim, note, floor_coh, q_lim_white)


def _ambiguity_status(lam, t_rep, m, cell, v_decl):
    v_max = float(_dr.doppler_nyquist_velocity(lam, t_rep))
    free = cell / (m * t_rep)
    if v_decl is None:
        dop, mig, ratio = "UNKNOWN_BOUND", "UNKNOWN_BOUND", None
        note = ("no declared velocity bound: the map alone cannot tell whether a peak is an alias (aliases are listed per peak) "
                "or whether it migrates (ratio per peak)")
    else:
        vd = _num(v_decl, "v_declared_max_mps", positive=True)
        dop = "AMBIGUOUS" if vd >= v_max else "UNAMBIGUOUS_UNDER_DECLARED_BOUND"
        ratio = float(_dr.range_migration_ratio(vd, m, t_rep, cell))
        mig = "MIGRATES" if ratio > 1.0 else "WITHIN_CELL"
        note = (f"declared |v| <= {vd:.6g} m/s: Doppler {dop}, migration ratio {ratio:.4g} ({mig}); a declared bound is the caller's "
                "statement, not a measurement")
    return AmbiguityStatus(v_max, 0.5 / t_rep, lam / (2.0 * t_rep), None if v_decl is None else float(v_decl), dop, cell,
                           m * t_rep, free, ratio, mig, note)


# ------------------------------------------------------------------------------------------------------- the map
def range_doppler_map(source, *, slope_hz_per_s, wavelength_m, t_rep_s=None, t_keep_start_s=None, t_keep_stop_s=None, t_anchor_s=0.0,
                      exclude_warm_up: bool = True, window_range="hann", window_doppler="hann", n_fft_range=None, n_fft_doppler=None,
                      beat_sign=None, c_mps=_dr.C0, v_declared_max_mps=None, quantization_step_v=None, clutter=None,
                      iq_imbalance_correction=None) -> RangeDopplerMap:
    """The range-Doppler map of a repeated-chirp record.

    source: `stage7.Stage7Result`, `dsp_record.SampledRecord` (both need t_rep_s, t_keep_start_s, t_keep_stop_s; see
    dsp_slowtime.build_slow_time_matrix for the layout policy and the masked / warm-up rules) or an existing
    `dsp_slowtime.SlowTimeMatrix` (the layout arguments must then be None).
    slope_hz_per_s: SIGNED sweep slope S (> 0 up ramp); wavelength_m: the DECLARED wavelength of the velocity scale.
    window_range / window_doppler: a dsp_window name, an ndarray of length K / M, or None (rectangular); n_fft_* >= K / M (zero
    padding after the window; truncation is refused). beat_sign: REQUIRED (+1 / -1) for a real record, forbidden for I/Q.
    v_declared_max_mps: optional declared bound of |v| for the ambiguity / migration status. quantization_step_v: Delta (V) ONLY for a
    source that does not carry it (a Stage 7 result / record with a different Delta: REFUSED, parameter 'quantization_step_v'). clutter / iq_imbalance_correction: any value other than None is REFUSED.
    Refusals (Stage8Refusal.parameter): source, slope_hz_per_s, wavelength_m, c_mps, window_*, n_fft_*, beat_sign, clutter,
    iq_imbalance_correction, quantization_step_v, v_declared_max_mps, plus the parameters of the lower modules (masked, fs*T_rep,
    t_anchor_s, warm_up, ...)."""
    if clutter is not None:
        raise Stage8Refusal("clutter", "clutter modelling is DEFERRED: no validated clutter model exists in Stages 1-7")
    if iq_imbalance_correction is not None:
        raise Stage8Refusal("iq_imbalance_correction", "NOT_EVALUATED: I/Q imbalance correction is not in ROADMAP items 8.1-8.11; the "
                            "I/Q record is used as given")
    slope = _num(slope_hz_per_s, "slope_hz_per_s", nonzero=True)
    lam = _num(wavelength_m, "wavelength_m", positive=True)
    c = _num(c_mps, "c_mps", positive=True)
    q_step = None if quantization_step_v is None else _num(quantization_step_v, "quantization_step_v", positive=True)
    try:
        if isinstance(source, _st.SlowTimeMatrix):
            if any(v is not None for v in (t_rep_s, t_keep_start_s, t_keep_stop_s)) or t_anchor_s != 0.0 or exclude_warm_up is not True:
                raise Stage8Refusal("source", "a SlowTimeMatrix is already laid out: t_rep_s / t_keep_* / t_anchor_s / exclude_warm_up "
                                    "must not be given again")
            matrix, steps = source, {}
        elif isinstance(source, (_s7.Stage7Result, _rec.SampledRecord)):
            if t_rep_s is None or t_keep_start_s is None or t_keep_stop_s is None:
                raise Stage8Refusal("t_rep_s", "t_rep_s, t_keep_start_s and t_keep_stop_s are required for a record / Stage 7 result")
            steps = _steps_of(source)
            matrix = _st.build_slow_time_matrix(source, t_rep_s=t_rep_s, t_keep_start_s=t_keep_start_s, t_keep_stop_s=t_keep_stop_s,
                                                t_anchor_s=t_anchor_s, exclude_warm_up=exclude_warm_up)
        else:
            raise Stage8Refusal("source", "must be a stage7.Stage7Result, a dsp_record.SampledRecord or a dsp_slowtime.SlowTimeMatrix")
        if q_step is not None:
            clash = [n for n in matrix.channels if n in steps and not math.isclose(steps[n], q_step, rel_tol=1e-12, abs_tol=0.0)]
            if clash:
                raise Stage8Refusal("quantization_step_v", f"the source already carries the ADC step Delta of channel(s) {clash} "
                                    f"({[steps[n] for n in clash]} V); the override {q_step!r} V would silently replace it and change the "
                                    "floor and the dynamic-range indicator: omit the argument (it exists only for sources without Delta)")
            steps = {n: q_step for n in matrix.channels}
        k, m = matrix.n_fast, matrix.n_chirps
        wr, wrn = _resolve_window(window_range, k, "window_range")
        wd, wdn = _resolve_window(window_doppler, m, "window_doppler")
        nfr = k if n_fft_range is None else n_fft_range
        nfd = m if n_fft_doppler is None else n_fft_doppler
        for nm, v, lo in (("n_fft_range", nfr, k), ("n_fft_doppler", nfd, m)):
            if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or int(v) < lo:
                raise Stage8Refusal(nm, f"must be an integer >= {lo} (zero padding only; truncation is refused), got {v!r}")
        nfr, nfd = int(nfr), int(nfd)
        iq = bool(matrix.is_iq)
        if iq and beat_sign is not None:
            raise Stage8Refusal("beat_sign", "an I/Q record observes the sign of f_b: beat_sign would be ignored")
        if not iq and (isinstance(beat_sign, bool) or beat_sign not in (1, -1)):
            raise Stage8Refusal("beat_sign", "a REAL record cannot observe the sign of f_b: declare beat_sign = +1 or -1 (a hypothesis); "
                                "without it the signed Doppler is refused")
        prof = _st.range_profiles(matrix, wr, n_fft=nfr, slope_hz_per_s=slope, c_mps=c)
    except _LOWER as exc:
        raise _lift(exc) from exc
    z = np.asarray(prof.values, dtype=complex)                      # (M, n_r): per-chirp amplitude spectra (already / sum(w_r))
    conj = (not iq) and beat_sign == -1
    if conj:
        z = np.conj(z)
    sum_wd = float(np.sum(wd))
    spec = np.fft.fftshift(np.fft.fft(z * wd[:, None], nfd, axis=0), axes=0) / sum_wd      # (n_d, n_r)
    f_d = _sp.frequency_axis_twosided(nfd, 1.0 / matrix.t_rep_s, shifted=True)
    vel = np.asarray(_dr.velocity_from_doppler(f_d, lam), dtype=float)
    f_b = np.asarray(prof.freq_hz, dtype=float)
    rng = np.asarray(prof.range_m, dtype=float)
    valid = np.ones(spec.shape, dtype=bool)
    if prof.onesided:                       # real: the DC bin and (even n_fft only) the Nyquist bin are real Gaussian, not circular
        valid[:, 0] = False
        if nfr % 2 == 0:
            valid[:, -1] = False
    cell = float(_dr.range_resolution(slope, matrix.t_fast_s, c))
    sum_wr = float(np.sum(wr))
    warns = list(prof.warnings)
    if not iq:
        warns.append(f"real record: the sign of f_b is the DECLARED hypothesis beat_sign = {beat_sign:+d} (not measured); DC and Nyquist "
                     "range columns are invalid")
    dyn = _dynamic_range(spec, valid, wr, wd, steps, matrix)
    amb = _ambiguity_status(lam, matrix.t_rep_s, m, cell, v_declared_max_mps)
    if dyn.quantization_status != "EVALUATED":
        warns.append("quantization floor NOT_EVALUATED: " + dyn.quantization_reason)
    else:
        warns.append(f"quantization floor evaluated at the chirp-coherent WORST CASE (error identical in every chirp, as in a stationary / "
                     f"chirp-periodic record, f_D = 0 row): limit {dyn.quantization_limit_db:.4g} dB; the white-across-chirps value "
                     f"{dyn.quantization_limit_white_db:.4g} dB is {dyn.quantization_limit_white_db - dyn.quantization_limit_db:.3g} dB more "
                     "optimistic and holds only where the error decorrelates between chirps; neither is a bound on the analog error")
    prov = dict(getattr(matrix, "provenance", {}))
    prov.update({"stage": "8.10 range-Doppler map", "values": "EXAMPLES; no hardware claim", "wavelength_m": lam,
                 "wavelength_note": "DECLARED by the caller (nominal carrier: see the module docstring for the error)",
                 "route": "iq" if iq else "real"})
    return RangeDopplerMap(
        _ro(spec), _ro(rng), _ro(f_b), _ro(f_d), _ro(vel), _ro(valid), _ro(rng >= 0.0), iq, None if iq else int(beat_sign), bool(conj),
        wrn, wdn, _ro(wr), _ro(wd), sum_wr, sum_wd, sum_wr / k, sum_wd / m, float(k * np.sum(wr * wr) / sum_wr ** 2),
        float(m * np.sum(wd * wd) / sum_wd ** 2), sum_wr * sum_wd, m, k, nfr, nfd, matrix.fs_hz, matrix.t_rep_s, matrix.t_fast_s, slope, lam,
        c, cell, float(_dr.velocity_resolution(lam, m, matrix.t_rep_s)), 1.0 / (m * matrix.t_rep_s),
        cell * k / nfr, float(_dr.velocity_resolution(lam, m, matrix.t_rep_s)) * m / nfd, dyn, amb, matrix.input_status, tuple(warns),
        MappingProxyType(prov), matrix=matrix)


def to_db(rdmap: RangeDopplerMap, reference_amplitude_v: float) -> np.ndarray:
    """20 log10(|map| / reference_amplitude_v) [dB re the reference]. The reference is a REQUIRED explicit amplitude (V): there is no
    default. A zero cell gives -inf (never clipped or replaced); invalid cells are NaN."""
    if not isinstance(rdmap, RangeDopplerMap):
        raise Stage8Refusal("rdmap", "must be a RangeDopplerMap")
    ref = _num(reference_amplitude_v, "reference_amplitude_v", positive=True)
    mag = np.abs(rdmap.values)
    with np.errstate(divide="ignore"):
        out = 20.0 * np.log10(mag / ref)
    return np.where(rdmap.valid, out, np.nan)


def raw_peak_amplitude(amplitude_v, n_fast, n_chirps, cg_range, cg_doppler, *, real_one_sided: bool = False) -> float:
    """EXACT closed form of the UNNORMALISED two-dimensional transform at the centre of a grid cell (derived in the module docstring):
    A K M CG_r CG_d = A sum(w_r) sum(w_d) for a complex tone, half of it for a real tone (positive-frequency line A/2)."""
    a = _num(amplitude_v, "amplitude_v")
    return a * _num(n_fast, "n_fast", positive=True) * _num(n_chirps, "n_chirps", positive=True) * _num(cg_range, "cg_range", positive=True) \
        * _num(cg_doppler, "cg_doppler", positive=True) * (0.5 if real_one_sided else 1.0)


def noise_floor_per_cell_v2(noise_variance_v2, rdmap: RangeDopplerMap) -> float:
    """Expected |map|^2 of a cell for white input noise of variance s^2 = E|x|^2 per sample (V^2; complex for I/Q): s^2 ENBW_r ENBW_d
    / (K M), times 4 for the real one-sided doubling (EXACT given white noise; independent of zero padding)."""
    s2 = _num(noise_variance_v2, "noise_variance_v2")
    if s2 < 0:
        raise Stage8Refusal("noise_variance_v2", "must be >= 0")
    fac = 1.0 if rdmap.is_iq else _Q_FACTOR_REAL
    return s2 * fac * (rdmap.enbw_range_bins / rdmap.n_fast) * (rdmap.enbw_doppler_bins / rdmap.n_chirps)


# ------------------------------------------------------------------------------------------------------- peaks
def _peak_status(rdmap, row, col, amp):
    fd = float(rdmap.doppler_hz[row])
    v = float(rdmap.velocity_mps[row])
    lam, t = rdmap.wavelength_m, rdmap.t_rep_s
    near = abs(fd) * t > 0.5 * (1.0 - EDGE_FRACTION)
    amb = rdmap.ambiguity
    if amb.doppler == "AMBIGUOUS":
        status = "AMBIGUOUS"
    elif near:
        status = "NEAR_LIMIT"
    else:
        status = amb.doppler
    aliases = tuple(float(a) for a in _dr.velocity_aliases(v, t, lam, k_max=2))
    ratio = float(_dr.range_migration_ratio(v, rdmap.n_chirps, t, amb.cell_m))
    return fd, v, status, aliases, ratio


def find_peaks(rdmap: RangeDopplerMap, n_peaks: int = 1, *, exclusion_cells=None, min_power_v2=None) -> tuple:
    """The `n_peaks` strongest local maxima of |map| among the VALID cells, greedily: after a peak is taken a rectangle of
    +-exclusion_cells (Doppler, range) around it is removed (default: the main-lobe edge of each window in grid cells, rounded up).
    Greedy peak picking is NOT detection: sidelobes outside the exclusion are returned as peaks when fewer targets exist (use
    dsp_detect.ca_cfar_map). Peaks are GRID cells (no interpolation). Optional `min_power_v2` stops the search below that power."""
    if not isinstance(rdmap, RangeDopplerMap):
        raise Stage8Refusal("rdmap", "must be a RangeDopplerMap")
    if isinstance(n_peaks, bool) or not isinstance(n_peaks, (int, np.integer)) or n_peaks < 1:
        raise Stage8Refusal("n_peaks", f"must be an integer >= 1, got {n_peaks!r}")
    if exclusion_cells is None:
        try:
            er = math.ceil(_win.mainlobe_edge_bins(rdmap.window_range) * rdmap.n_fft_range / rdmap.n_fast - 1e-9)
            ed = math.ceil(_win.mainlobe_edge_bins(rdmap.window_doppler) * rdmap.n_fft_doppler / rdmap.n_chirps - 1e-9)
        except _win.Stage8WindowRefusal as exc:
            raise Stage8Refusal("window", f"no main-lobe edge for the default exclusion: {exc}; pass exclusion_cells") from exc
        exclusion_cells = (ed, er)
    ex = tuple(exclusion_cells)
    if len(ex) != 2 or any(isinstance(e, bool) or not isinstance(e, (int, np.integer)) or e < 0 for e in ex):
        raise Stage8Refusal("exclusion_cells", "must be a pair of integers >= 0 (Doppler, range)")
    pw = np.where(rdmap.valid, rdmap.power, -1.0)
    thr = None if min_power_v2 is None else _num(min_power_v2, "min_power_v2")
    out = []
    for _ in range(int(n_peaks)):
        flat = int(np.argmax(pw))
        row, col = divmod(flat, pw.shape[1])
        if pw[row, col] < 0.0 or (thr is not None and pw[row, col] < thr):
            break
        amp = float(np.sqrt(pw[row, col]))
        fd, v, status, aliases, ratio = _peak_status(rdmap, row, col, amp)
        out.append(MapPeak(row, col, float(rdmap.range_m[col]), v, fd, amp, float(pw[row, col]), bool(rdmap.range_physical[col]),
                           float(_dr.range_doppler_coupling_bias(fd, rdmap.slope_hz_per_s, rdmap.c_mps)), status, aliases, ratio,
                           "MIGRATES" if ratio > 1.0 else "WITHIN_CELL", rdmap.input_certified))
        pw[max(0, row - ex[0]):row + ex[0] + 1, max(0, col - ex[1]):col + ex[1] + 1] = -1.0
    return tuple(out)
