"""Stage 8 - DSP, increment 8.1: inspection of the SAMPLED IF record produced by Stage 7. SYNTHETIC.

Plan: docs/ROADMAP.md, Stage 8, item 8.1. Record: build_stage8/8.1_8.2/IMPLEMENTATION_NOTES.md.

WHAT IT DOES. `SampledRecord` is the single container Stage 8 modules consume. It is built from
  * a `stage7.Stage7Result` (`from_stage7`): real channel, or an I/Q pair represented as the complex z = level_i + j level_q
    (a MATHEMATICAL representation of two real ADC channels, not a voltage across a load; no I/Q imbalance correction),
  * an `adc.ADCOutput` (or an (I, Q) pair of them) (`from_adc_output`), e.g. a seeded Stage 7.3 realization quantized by
    fmcwsim.adc, or
  * plain arrays (`from_arrays`): samples, f_s and t0; nothing is known about the ADC.
and offers descriptive time-domain statistics (`SampledRecord.stats()`): DC (mean), RMS, AC RMS, peak, crest factor,
saturation fraction and level-histogram occupancy. It performs NO spectral analysis, NO estimation and NO detection.

DATA CONSUMED FROM STAGE 7. The samples ARE the quantized levels (codes * Delta = ChannelResult.level_v) of the valid
samples. The pre-quantization x_v is kept only as the explicit reference `x_ref_v` and is never used by a Stage 8 estimator.
The time grid is t_k = t0 + k / f_s (the float64 expression of Stage 7); `t_s` is bit-identical to the Stage 7 grid
(a slice of it when a run is selected). T_obs = N / f_s and the DFT bin spacing is f_s / N = 1 / T_obs (exact relations).

REFUSALS (`Stage8Refusal`, `.parameter` names the offending parameter; never a silent fallback):
  non-finite samples ('x'); N < 2 ('x'); a non-uniform grid ('t_s' / 'grid'); f_s not finite > 0 ('fs'); masked Stage 7
  samples without an explicit contiguous valid `run` ('run'); a `run` containing masked samples or out of range ('run');
  mixed I/Q validity ('iq_valid'); `exclude_warm_up` when the Stage 6 block gives no warm-up flag ('exclude_warm_up'); a
  non-real / non-numeric input. Masked samples are NEVER filled or interpolated: the run is reported
  (`selection`: start, stop, number of samples excluded) and the rest of the record is left out, not repaired.

INPUT STATUS (Stage 7 flags carried forward, never promoted). `InputStatus` holds Nyquist status (and whether it sits at the
boundary), analog_error_bound_max_v and bound_over_half_lsb (worst channel; the Stage 7 value is a maximum over the WHOLE
valid Stage 7 record, hence an upper bound for a sub-run), n_saturated, n_masked, n_warm_up, and the Stage 7.3 quantization-
noise validity (VALID / OUT_OF_VALIDITY / NOT_EVALUATED) when the caller supplies the analog noise sigma. `input_certified`
is False whenever (a) Nyquist is not SATISFIED, or SATISFIED only AT THE BOUNDARY, (b) bound_over_half_lsb is > 1 or UNKNOWN
(NaN), (c) n_saturated > 0 in the record, or (d) warm-up samples are included (n_warm_up > 0), or (e) (VAL678-F1) the f_b,max behind the Nyquist status was DECLARED by the
caller and is not VERIFIED against the Stage 5 targets (`declared_fb_max_check`: below the derived beat, or not derivable); a value
derived by Stage 6 (if_aaf.fb_max) is not a declaration; `reasons_not_certified` lists every cause. Plain arrays (and ADC outputs without Stage 7 flags) are NEVER certified: their Nyquist status and bound are
UNKNOWN. Every Stage 8 result derived from a record carries this flag and says so.

WHAT IS EXACT, MODEL, DISCRETIZATION, SIMPLIFICATION.
  exact relations: T_obs = N/f_s, bin spacing 1/T_obs, levels = codes * Delta, RMS / mean / peak definitions.
  model approximation: Delta^2/12 (7.3 validity carried, never recomputed as a certificate).
  numerical discretization: floating-point sums (np.mean of squares; error ~ N eps relative, no compensated summation).
  educational simplification: the complex I/Q record z = I + jQ without imbalance, DC-offset or image correction.
Everything is SYNTHETIC; V_ref, N, f_s and the scene are EXAMPLES; no hardware claim.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np

from . import adc as _adc
from . import adc_noise as _adc_noise
from . import stage6 as _s6
from . import if_aaf as _aaf
from . import stage7 as _s7
from . import waveform as _wf

LABEL = "SYNTHETIC"
_EPS = float(np.finfo(float).eps)
GRID_ULP_FACTOR = 4.0       # |t_s - (t0 + k/fs)| <= 4 eps max|t|: two independent evaluations differ by <= 2 ulp(t) (DERIVED)
MIN_SAMPLES = 2

NOT_CERTIFIED_NOTE = ("input_certified = False: a Stage 7 flag is violated or unknown; no result derived from this record "
                      "is a certified accuracy statement (Stage 8 produces no certified accuracy bound)")


class Stage8Refusal(ValueError):
    """A case Stage 8 (record / tone family) does not support or an invalid parameter. `parameter` names it."""

    def __init__(self, parameter: str, message: str):
        super().__init__(f"{parameter}: {message}")
        self.parameter = parameter


FB_CHECK_NOT_APPLICABLE = "NOT_APPLICABLE"                  # Nyquist not evaluated (no f_b,max) or plain data
FB_CHECK_STAGE6 = "DERIVED_BY_STAGE6"                       # f_b,max from if_aaf.fb_max of cfg6.aaf (range_of_interest_m): not a declaration
FB_CHECK_VERIFIED = "VERIFIED_AGAINST_TARGETS"              # DECLARED f_b,max >= the DERIVED beat of the configured stationary targets
FB_CHECK_NOT_VERIFIED = "NOT_VERIFIED"                      # DECLARED and not derivable from the configuration (moving target, SFCW, ...)
FB_CHECK_CONTRADICTED = "CONTRADICTED"                      # DECLARED below the DERIVED beat of the configured targets
DECLARED_FB_RTOL = 4.0 * _EPS    # DERIVED: the derived beat S (2 R / c + tau_rx - tau_lo) is 3-5 correctly rounded operations, so a caller who
                                 # declares exactly the same real number may be 4 eps (relative) above or below it in binary64


def declared_fb_max_check(result):
    """(check, reason) for the f_b,max behind a Stage 7 Nyquist status (VAL678-F1). Stage 7 accepts `declared_fb_max_hz` WITHOUT comparing it
    with the scene, and every I/Q scene needs it (Stage 6 does not analyse I/Q aliasing): a wrong value turns an ALIASED record into
    'Nyquist SATISFIED'. This function compares a DECLARED value with the beat DERIVED from the Stage 5 configuration carried in the result:

        f_b,max(config) = if_aaf.fb_max(S, tau_max, tau_min, tau_rx, tau_lo)  with  tau_i = 2 R_i / c  of the configured STATIONARY targets
        (DERIVED, R6.0-20; |S| = B / T_c of a sawtooth / triangle LinearFMWaveform; the Doppler term is zero for stationary targets).

    FB_CHECK_VERIFIED when declared >= f_b,max(config) (1 - DECLARED_FB_RTOL): the declaration is not below the target beats; certification
    may stand. FB_CHECK_CONTRADICTED when it is below: the record may alias although Nyquist reads SATISFIED; a reason is returned.
    FB_CHECK_NOT_VERIFIED (reason returned) when the configuration does not allow the derivation (moving targets: the beat depends on the
    observation time; SFCW / CW waveform; respiration input; no target): the declaration is an unchecked number and is NOT certified.
    The check covers the beats of the configured TARGET echoes only (leakage, feedthrough, transition and sum components: see the
    Stage 7 `not_guaranteed` list; they are not part of this comparison). FB_CHECK_STAGE6 / NOT_APPLICABLE: nothing was declared."""
    nq = result.nyquist
    src = str(nq.fb_max_source)
    if not src.startswith("DECLARED"):
        return (FB_CHECK_STAGE6 if src.startswith("Stage 6") else FB_CHECK_NOT_APPLICABLE), ""
    declared = float(nq.fb_max_hz)

    def unverified(why):
        return FB_CHECK_NOT_VERIFIED, (f"f_b,max = {declared:.9g} Hz is DECLARED by the caller and cannot be verified against the Stage 5 "
                                       f"configuration ({why}): the Nyquist status rests on an unchecked number")
    try:
        s5 = result.cfg6.stage5
        if s5 is None:
            return unverified("no Stage 5 scene in the configuration")
        c3 = s5.stage4.stage3
        w = c3.waveform
        if not isinstance(w, _wf.LinearFMWaveform):
            return unverified(f"waveform {type(w).__name__}: no range-to-beat mapping implemented for the check")
        targets = tuple(c3.targets)
        if not targets:
            return unverified("no target in the configuration")
        if any(float(t.velocity_mps) != 0.0 for t in targets):
            return unverified("moving target(s): the beat depends on the observation time")
        slope = float(w.cfg.slope)
        taus = [2.0 * float(t.range_m) / float(c3.c) for t in targets]
        bud = _aaf.fb_max(slope, max(taus), tau_min_s=min(taus), tau_rx_s=float(s5.delays.rx_delay_s),
                          tau_lo_s=float(s5.delays.lo_delay_s))
    except (AttributeError, TypeError, ValueError) as exc:
        return unverified(f"derivation failed: {type(exc).__name__}: {exc}")
    derived = float(bud.fb_max_hz)
    if declared >= derived * (1.0 - DECLARED_FB_RTOL):
        return FB_CHECK_VERIFIED, ""
    return FB_CHECK_CONTRADICTED, (f"declared f_b,max = {declared:.9g} Hz is BELOW the beat of the configured stationary targets "
                                   f"(|S| max |tau + tau_rx - tau_lo| = {derived:.9g} Hz, DERIVED): the Nyquist status rests on a wrong "
                                   "declaration and the record may be ALIASED")


def _ro(a):
    a = np.array(a, copy=True)
    a.setflags(write=False)
    return a


def _positive(x, name):
    if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise Stage8Refusal(name, f"must be a finite real number > 0, got {x!r}")
    v = float(x)
    if not (math.isfinite(v) and v > 0.0):
        raise Stage8Refusal(name, f"must be finite and > 0, got {x!r}")
    return v


def _finite(x, name):
    if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise Stage8Refusal(name, f"must be a finite real number, got {x!r}")
    v = float(x)
    if not math.isfinite(v):
        raise Stage8Refusal(name, f"must be finite, got {x!r}")
    return v


def _samples(x, name="x"):
    if np.ma.isMaskedArray(x):
        raise Stage8Refusal(name, "numpy masked array refused: the data underneath a mask must never be used silently; select an "
                                  "explicit contiguous VALID run of the Stage 7 record instead (masked samples are never filled)")
    a = np.asarray(x)
    if a.ndim != 1:
        raise Stage8Refusal(name, f"must be a 1-D array, got shape {a.shape}")
    if a.dtype == bool or not (np.issubdtype(a.dtype, np.number)):
        raise Stage8Refusal(name, "must be real or complex numeric samples")
    a = a.astype(complex if np.iscomplexobj(a) else float)
    if a.size < MIN_SAMPLES:
        raise Stage8Refusal(name, f"N = {a.size} < {MIN_SAMPLES}: a record needs at least two samples")
    if not np.all(np.isfinite(a)):
        raise Stage8Refusal(name, "non-finite samples (NaN / inf); masked Stage 7 samples must be excluded by an explicit "
                                  "`run`, never passed as NaN and never filled")
    return a


def uniform_grid(t0, fs, n):
    """The Stage 7 instants t_k = t0 + k / f_s (the float64 expression of stage7.simulate / if_aaf.ideal_sample)."""
    return t0 + np.arange(n, dtype=float) / fs


# ------------------------------------------------------------------------------------------------------ result types
@dataclass(frozen=True)
class InputStatus:
    """Stage 7 flags carried forward (see the module docstring). nyquist_status in SATISFIED / VIOLATED / NOT_EVALUATED;
    bound NaN = UNKNOWN; validity_7_3 in VALID / OUT_OF_VALIDITY / NOT_EVALUATED (NOT_EVALUATED when the analog noise sigma was
    not supplied); n_warm_up None = UNKNOWN (the Stage 6 block gives no flag). *_stage7 are the whole-record Stage 7 counts.
    fb_max_source (VAL678-F1): where the Stage 7 f_b,max behind nyquist_status comes from ('Stage 6 fb_max ...' DERIVED, 'DECLARED by the
    caller ...', or NOT_EVALUATED); fb_max_check: FB_CHECK_* of `declared_fb_max_check` (a DECLARED value is certified only when it is
    VERIFIED_AGAINST_TARGETS, i.e. not below the beat of the configured stationary targets; otherwise a reason is listed)."""
    source: str
    nyquist_status: str
    nyquist_at_boundary: object
    nyquist_reason: str
    analog_error_bound_max_v: float
    bound_over_half_lsb: float
    n_saturated: int
    n_saturated_stage7: object
    n_masked_stage7: object
    n_warm_up: object
    n_warm_up_stage7: object
    validity_7_3: str
    validity_7_3_reason: str
    analog_noise_sigma_v: object
    reasons_not_certified: tuple
    label: str = LABEL
    fb_max_source: str = "NOT_EVALUATED"
    fb_max_check: str = FB_CHECK_NOT_APPLICABLE

    @property
    def input_certified(self) -> bool:
        return not self.reasons_not_certified


@dataclass(frozen=True)
class Selection:
    """The explicit contiguous run of the Stage 7 record that became the Stage 8 record (reported, never filled)."""
    start: int
    stop: int
    n_stage7: int
    n_excluded_before: int
    n_excluded_after: int
    n_masked_stage7: int
    excluded_warm_up: bool
    reason: str


@dataclass(frozen=True)
class ChannelStats:
    """Descriptive time-domain statistics of one real channel (or of the complex z: then mean is complex, rms =
    sqrt(mean |z|^2), peak = max |z|, min / max are NaN). `rms` includes the DC, `rms_ac` is the population standard
    deviation about the mean (ddof = 0). crest_factor = peak / rms (NaN when rms = 0). n_codes_total is None when the ADC is
    unknown (plain arrays); occupancy_fraction = n_levels_occupied / n_codes_total (None then). `levels` / `counts` is the
    level histogram (sorted distinct levels of the record and their multiplicities)."""
    name: str
    n: int
    mean: object
    rms: float
    rms_ac: float
    peak: float
    minimum: float
    maximum: float
    crest_factor: float
    n_saturated: int
    saturation_fraction: float
    levels: np.ndarray
    counts: np.ndarray
    n_levels_occupied: int
    n_codes_total: object
    occupancy_fraction: object
    span_lsb: object


@dataclass(frozen=True)
class TimeStats:
    """Time-domain statistics of a record: `combined` (the real channel, or the complex z) and `channels` (the real
    channels: 'real', or 'i' and 'q'). saturation_fraction_any: fraction of samples where any channel saturated.
    input_certified / input_status are the record's (never promoted)."""
    combined: ChannelStats
    channels: tuple
    saturation_fraction_any: float
    input_certified: bool
    input_status: InputStatus
    note: str
    label: str = LABEL


@dataclass(frozen=True, eq=False)
class SampledRecord:
    """The sampled IF record. samples (float64 for a real channel, complex128 = level_i + j level_q for an I/Q pair),
    t_s, fs (Hz), N, T_obs = N / fs (s), bin_spacing = fs / N (Hz), valid (all True: the record is a contiguous valid
    run), is_iq, channel names, delta_v / codes / saturated / adc per channel (None when unknown), x_ref_v (the
    pre-quantization reference per channel, never an estimator input), input_status / input_certified, warnings,
    selection (Stage 7 run) and provenance. SYNTHETIC; read-only arrays."""
    samples: np.ndarray
    t_s: np.ndarray
    fs: float
    N: int
    T_obs: float
    bin_spacing: float
    valid: np.ndarray
    is_iq: bool
    channels: tuple
    delta_v: MappingProxyType
    codes: MappingProxyType
    saturated: MappingProxyType
    adc: MappingProxyType
    x_ref_v: MappingProxyType
    input_status: InputStatus
    warnings: tuple
    selection: object
    provenance: MappingProxyType
    label: str = LABEL

    @property
    def input_certified(self) -> bool:
        return self.input_status.input_certified

    @property
    def levels(self) -> np.ndarray:
        """The quantized levels (V): `samples` (complex for an I/Q pair)."""
        return self.samples

    @property
    def t0(self) -> float:
        return float(self.t_s[0])

    def stats(self) -> TimeStats:
        """Descriptive time-domain statistics (8.1)."""
        return _stats(self)

    def summary(self) -> str:
        st = self.input_status
        out = [f"Stage 8.1 sampled record [{self.label}] source={st.source} {'I/Q (complex z = I + jQ)' if self.is_iq else 'real'}",
               f"f_s = {self.fs:.9g} Hz, N = {self.N}, T_obs = {self.T_obs:.9g} s, bin spacing f_s/N = {self.bin_spacing:.9g} Hz, "
               f"t0 = {self.t0:.9g} s",
               f"input: Nyquist {st.nyquist_status}" + (" (AT BOUNDARY)" if st.nyquist_at_boundary else "")
               + f"; bound {st.analog_error_bound_max_v:.6g} V = {st.bound_over_half_lsb:.6g} x Delta/2; saturated "
               f"{st.n_saturated}; masked (Stage 7) {st.n_masked_stage7}; warm-up {st.n_warm_up}; 7.3 {st.validity_7_3}",
               f"input_certified = {self.input_certified}"]
        out.extend("  not certified: " + r for r in st.reasons_not_certified)
        out.extend("WARNING: " + w for w in self.warnings)
        if self.selection is not None:
            s = self.selection
            out.append(f"run: [{s.start}, {s.stop}) of {s.n_stage7} Stage 7 samples ({s.n_excluded_before} before, "
                       f"{s.n_excluded_after} after excluded, never filled): {s.reason}")
        return "\n".join(out)


# ---------------------------------------------------------------------------------------------------------- statistics
def _channel_stats(name, x, codes, sat, n_codes_total, delta):
    n = int(x.size)
    cplx = np.iscomplexobj(x)
    mean = complex(np.mean(x)) if cplx else float(np.mean(x))
    power = float(np.mean(np.abs(x) ** 2))
    rms = math.sqrt(power)
    rms_ac = math.sqrt(max(float(np.mean(np.abs(x - mean) ** 2)), 0.0))
    peak = float(np.max(np.abs(x)))
    mn = math.nan if cplx else float(np.min(x))
    mx = math.nan if cplx else float(np.max(x))
    crest = peak / rms if rms > 0.0 else math.nan
    if cplx:
        lev_src = None
    elif codes is not None:
        lev_src = np.asarray(codes)
    else:
        lev_src = x
    if lev_src is None:
        levels, counts = np.unique(np.stack([x.real, x.imag], axis=1), axis=0, return_counts=True)
        occupied = int(levels.shape[0])
    else:
        levels, counts = np.unique(lev_src, return_counts=True)
        occupied = int(levels.size)
        if codes is not None and delta is not None:
            levels = levels * delta           # levels in V (code * Delta), exactly the Stage 7 level_v values
    nsat = int(np.count_nonzero(sat)) if sat is not None else 0
    span = (float((mx - mn) / delta) if (delta is not None and not cplx) else None)
    return ChannelStats(name, n, mean, rms, rms_ac, peak, mn, mx, crest, nsat, nsat / n, _ro(levels), _ro(counts), occupied,
                        n_codes_total, (occupied / n_codes_total if n_codes_total else None), span)


def _stats(rec: SampledRecord) -> TimeStats:
    chans = []
    for c in rec.channels:
        if rec.is_iq:
            x = rec.samples.real if c == "i" else rec.samples.imag
        else:
            x = rec.samples
        cfg = rec.adc.get(c)
        chans.append(_channel_stats(c, np.asarray(x), rec.codes.get(c), rec.saturated.get(c),
                                    (1 << cfg.n_bits) if cfg is not None else None, rec.delta_v.get(c)))
    comb = chans[0] if not rec.is_iq else _channel_stats("z", rec.samples, None, None, None, None)
    if rec.is_iq:
        anysat = None
        for c in rec.channels:
            s = rec.saturated.get(c)
            if s is not None:
                anysat = s if anysat is None else (anysat | s)
        nsat = int(np.count_nonzero(anysat)) if anysat is not None else 0
        comb = ChannelStats(comb.name, comb.n, comb.mean, comb.rms, comb.rms_ac, comb.peak, comb.minimum, comb.maximum,
                            comb.crest_factor, nsat, nsat / comb.n, comb.levels, comb.counts, comb.n_levels_occupied,
                            None, None, None)
    any_frac = comb.saturation_fraction
    note = ("descriptive statistics of the quantized levels (MODEL-free sample moments); saturated samples distort every "
            "statistic, and a record that is not input_certified carries no accuracy claim")
    return TimeStats(comb, tuple(chans), any_frac, rec.input_certified, rec.input_status, note)


# ------------------------------------------------------------------------------------------------------ construction
def _validity_7_3(sigmas, cfgs, levels_by_ch):
    """Stage 7.3 noise-model validity per channel (adc_noise.noise_model; the quantized levels stand for the deterministic
    level in the overload check: conservative, they include the noise). VALID only if every channel is VALID."""
    if sigmas is None:
        return "NOT_EVALUATED", "analog noise sigma not supplied (analog_noise_sigma_v=None): 7.3 validity UNKNOWN", None
    if cfgs is None or any(c is None for c in cfgs.values()):
        return "NOT_EVALUATED", "no ADC configuration: 7.3 validity cannot be evaluated", None
    names = list(cfgs)
    if isinstance(sigmas, (tuple, list, np.ndarray)):
        if len(sigmas) != len(names):
            raise Stage8Refusal("analog_noise_sigma_v", f"expected {len(names)} value(s) for channels {names}, got {len(sigmas)}")
        sig = dict(zip(names, (float(s) for s in sigmas)))
    else:
        sig = {n: float(sigmas) for n in names}
    for n, s in sig.items():
        if not (math.isfinite(s) and s >= 0.0):
            raise Stage8Refusal("analog_noise_sigma_v", f"channel {n!r}: must be finite and >= 0, got {s!r}")
    found, why = [], []
    for n in names:
        m = _adc_noise.noise_model(sig[n], cfgs[n], mean_v=levels_by_ch[n])
        why.append(f"{n}: {m.status} ({m.reason})")
        found.append(m.status)
    # worst channel wins: OUT_OF_VALIDITY > NOT_EVALUATED > VALID
    stat = (_adc_noise.OUT_OF_VALIDITY if _adc_noise.OUT_OF_VALIDITY in found else
            _adc_noise.NOT_EVALUATED if _adc_noise.NOT_EVALUATED in found else _adc_noise.VALID)
    return stat, "; ".join(why), sig


def _status(source, nyq, at_boundary, nyq_reason, bound, over, nsat, nsat7, nmask7, nwarm, nwarm7, v73, v73_reason, sigmas,
            fb_max_source="NOT_EVALUATED", fb_max_check=FB_CHECK_NOT_APPLICABLE, fb_max_reason=""):
    why = []
    if nyq != "SATISFIED":
        why.append(f"Nyquist status {nyq}: {nyq_reason}")
    elif at_boundary:
        why.append("Nyquist SATISFIED only AT THE BOUNDARY (f_s == 2 f_b,max): amplitude of a tone at f_s/2 is phase dependent")
    if not math.isfinite(over):
        why.append("bound_over_half_lsb UNKNOWN (the Stage 6 certified bound is absent / undefined)")
    elif over > 1.0:
        why.append(f"bound_over_half_lsb = {over:.6g} > 1: the certified Stage 6 bound exceeds Delta/2, individual codes are "
                   "not certified")
    if nsat:
        why.append(f"{nsat} saturated sample(s) in the record")
    if nwarm is None:
        why.append("n_warm_up UNKNOWN (the Stage 6 block gives no warm-up flag): warm-up samples cannot be excluded or counted")
    elif nwarm:
        why.append(f"{nwarm} Stage 6 warm-up sample(s) (chain at rest) included in the record")
    if fb_max_reason:
        why.append(fb_max_reason)
    return InputStatus(source, nyq, at_boundary, nyq_reason, bound, over, int(nsat), nsat7, nmask7, nwarm, nwarm7, v73,
                       v73_reason, sigmas, tuple(why), LABEL, fb_max_source, fb_max_check)


def _record(samples, t, fs, channels, delta, codes, sat, adcs, xref, status, warns, selection, prov):
    n = int(samples.size)
    return SampledRecord(_ro(samples), _ro(t), fs, n, n / fs, fs / n, _ro(np.ones(n, dtype=bool)), len(channels) == 2,
                         tuple(channels), MappingProxyType(dict(delta)), MappingProxyType({k: _ro(v) for k, v in codes.items()}),
                         MappingProxyType({k: _ro(v) for k, v in sat.items()}), MappingProxyType(dict(adcs)),
                         MappingProxyType({k: _ro(v) for k, v in xref.items()}), status, tuple(warns), selection,
                         MappingProxyType(dict(prov)))


def _grid_for_arrays(n, fs, t0, t_s):
    t = uniform_grid(t0, fs, n)
    if t_s is not None:
        ts = np.asarray(t_s)
        if ts.shape != t.shape or not np.issubdtype(ts.dtype, np.floating):
            raise Stage8Refusal("t_s", f"must be a float array of shape {t.shape}, got {ts.shape}")
        if not np.all(np.isfinite(ts)):
            raise Stage8Refusal("t_s", "non-finite instants")
        tol = GRID_ULP_FACTOR * _EPS * float(np.max(np.abs(t)))
        if not np.all(np.abs(ts - t) <= tol):
            raise Stage8Refusal("t_s", "the instants are not the uniform grid t0 + k/f_s (non-uniform sampling): max "
                                f"deviation {float(np.max(np.abs(ts - t))):.3g} s > {tol:.3g} s (4 eps max|t|)")
        t = np.array(ts, dtype=float)       # keep the caller's bits (within the derived tolerance)
    return t


def from_arrays(x, fs, t0=0.0, *, t_s=None) -> SampledRecord:
    """A record from plain arrays: real samples, or complex samples as an I/Q pair z = I + jQ. Nothing is known about the
    ADC: Nyquist NOT_EVALUATED, bound UNKNOWN, input_certified = False. Refuses non-finite samples, N < 2, a non-positive
    or non-finite f_s, and (when `t_s` is given) a grid that is not t0 + k/f_s within 4 eps max|t|."""
    fs = _positive(fs, "fs")
    t0 = _finite(t0, "t0")
    a = _samples(x)
    t = _grid_for_arrays(a.size, fs, t0, t_s)
    iq = np.iscomplexobj(a)
    chans = ("i", "q") if iq else ("real",)
    st = _status("arrays", "NOT_EVALUATED", None, "plain arrays: no Stage 7 f_b,max", math.nan, math.nan, 0, None, None, None,
                 None, "NOT_EVALUATED", "plain arrays: no ADC / noise information", None)
    return _record(a, t, fs, chans, {}, {}, {}, {}, {}, st, (), None,
                   {"source": "plain arrays", "values": "EXAMPLES; no hardware claim"})


def from_adc_output(adc_out, fs, t0=0.0, *, analog_noise_sigma_v=None, t_s=None) -> SampledRecord:
    """A record from an `adc.ADCOutput` (real) or an (I, Q) pair of them (the samples are their level_v, the pre-quantization
    x_v is kept as `x_ref_v`). Stage 7 flags that these objects do not carry (Nyquist, the certified Stage 6 bound) are
    UNKNOWN -> input_certified = False. `analog_noise_sigma_v` (rms of the analog noise at the quantizer input, V; one value
    or one per channel) enables the Stage 7.3 validity status (adc_noise.noise_model)."""
    fs = _positive(fs, "fs")
    t0 = _finite(t0, "t0")
    if isinstance(adc_out, _adc.ADCOutput):
        outs, chans = {"real": adc_out}, ("real",)
    elif (isinstance(adc_out, (tuple, list)) and len(adc_out) == 2 and all(isinstance(o, _adc.ADCOutput) for o in adc_out)):
        outs, chans = {"i": adc_out[0], "q": adc_out[1]}, ("i", "q")
    else:
        raise Stage8Refusal("adc_out", "must be an adc.ADCOutput or an (I, Q) pair of adc.ADCOutput")
    n = int(outs[chans[0]].level_v.size)
    if any(o.level_v.shape != (n,) for o in outs.values()):
        raise Stage8Refusal("adc_out", "ADC outputs must be 1-D arrays of the same length")
    lev = {c: np.asarray(o.level_v, dtype=float) for c, o in outs.items()}
    samples = _samples(lev["real"] if chans == ("real",) else lev["i"] + 1j * lev["q"])
    t = _grid_for_arrays(n, fs, t0, t_s)
    cfgs = {c: o.config for c, o in outs.items()}
    nsat = int(sum(o.n_saturated for o in outs.values())) if chans == ("real",) else int(
        np.count_nonzero(outs["i"].saturated | outs["q"].saturated))
    v73, why73, sig = _validity_7_3(analog_noise_sigma_v, cfgs, lev)
    st = _status("adc_output", "NOT_EVALUATED", None, "ADC output only: no Stage 7 f_b,max", math.nan, math.nan, nsat, None,
                 None, None, None, v73, why73, sig)
    return _record(samples, t, fs, chans, {c: cfgs[c].step_v for c in chans}, {c: outs[c].codes for c in chans},
                   {c: outs[c].saturated for c in chans}, cfgs, {c: outs[c].x_v for c in chans}, st, (), None,
                   {"source": "adc.ADCOutput", "values": "EXAMPLES; no hardware claim"})


def _warm_flags(result, name):
    det = result.stage6.deterministic
    route = result.provenance["stage6_route"]["deterministic"]
    if name == "real":
        blk = det.filtered if route in (_s6.ROUTE_62B, _s6.ROUTE_62B_RESP) else det
    else:
        blk = getattr(det, name)
    w = getattr(blk, "warm_up", None)
    return None if w is None else np.asarray(w, dtype=bool)


def from_stage7(result, *, run=None, exclude_warm_up: bool = False, analog_noise_sigma_v=None) -> SampledRecord:
    """A record from a `stage7.Stage7Result`. The samples are the quantized levels of the valid samples (I/Q: z = level_i +
    j level_q on the pair-valid samples). Masked samples: `run=(start, stop)` must name an explicit contiguous valid run
    (half-open indices into the Stage 7 record); without one, masked samples are refused. `exclude_warm_up=True` starts the
    record after the last warm-up sample of the selection (refused when Stage 6 gives no flag). Mixed I/Q validity is refused.
    The Stage 7 grid is checked to be t0 + k / f_s bit for bit and `t_s` is its slice."""
    if not isinstance(result, _s7.Stage7Result):
        raise Stage8Refusal("result", "must be a stage7.Stage7Result")
    g = result.grid
    fs = _positive(g.fs_hz, "fs")
    n7 = int(g.n)
    t7 = np.asarray(g.t_s, dtype=float)
    if t7.shape != (n7,) or not np.array_equal(t7, uniform_grid(g.t0_s, fs, n7)):
        raise Stage8Refusal("grid", "the Stage 7 grid is not t0 + k/f_s bit for bit (non-uniform or altered)")
    chs = {c.name: c for c in result.channels}
    names = tuple(c.name for c in result.channels)
    if len(names) == 2 and not np.array_equal(chs["i"].valid, chs["q"].valid):
        raise Stage8Refusal("iq_valid", "mixed I/Q validity: the I and Q channels are valid at different samples; refused "
                            "(the pair z = I + jQ is not defined there)")
    valid = np.asarray(result.pair_valid, dtype=bool)
    n_masked7 = int(n7 - np.count_nonzero(valid))
    if run is None:
        if n_masked7:
            raise Stage8Refusal("run", f"{n_masked7} of {n7} Stage 7 samples are masked: select an explicit contiguous valid "
                                "run=(start, stop) (masked samples are never filled or interpolated)")
        start, stop = 0, n7
    else:
        if (not isinstance(run, (tuple, list)) or len(run) != 2
                or any(isinstance(r, bool) or not isinstance(r, (int, np.integer)) for r in run)):
            raise Stage8Refusal("run", f"must be a pair of integers (start, stop), got {run!r}")
        start, stop = int(run[0]), int(run[1])
        if not (0 <= start < stop <= n7):
            raise Stage8Refusal("run", f"need 0 <= start < stop <= {n7}, got ({start}, {stop})")
    warm = {c: _warm_flags(result, c) for c in names}
    warm_any = None
    if all(w is not None and w.shape == (n7,) for w in warm.values()):
        warm_any = np.zeros(n7, dtype=bool)
        for w in warm.values():
            warm_any |= (w & valid)
    if exclude_warm_up:
        if warm_any is None:
            raise Stage8Refusal("exclude_warm_up", "the Stage 6 block gives no warm-up flag: the warm-up samples cannot be "
                                "identified; use run=(start, stop) to exclude an interval you justify")
        idx = np.flatnonzero(warm_any[start:stop])
        if idx.size:
            start = start + int(idx[-1]) + 1
    if stop - start < MIN_SAMPLES:
        raise Stage8Refusal("run", f"the selected run has {stop - start} sample(s) (< {MIN_SAMPLES})")
    if not np.all(valid[start:stop]):
        raise Stage8Refusal("run", "the selected run contains masked samples: choose a contiguous VALID run")
    sl = slice(start, stop)
    lev = {c: np.asarray(chs[c].level_v, dtype=float)[sl] for c in names}
    samples = _samples(lev["real"] if names == ("real",) else lev["i"] + 1j * lev["q"])
    t = t7[sl].copy()
    bound = max((ch.analog_error_bound_max_v for ch in result.channels), default=math.nan)
    if any(math.isnan(ch.analog_error_bound_max_v) for ch in result.channels):
        bound = math.nan
    over = max((ch.bound_over_half_lsb for ch in result.channels), default=math.nan)
    if any(math.isnan(ch.bound_over_half_lsb) for ch in result.channels):
        over = math.nan
    sat = {c: np.asarray(chs[c].saturated)[sl] for c in names}
    nsat = int(np.count_nonzero(np.logical_or.reduce([sat[c] for c in names])))
    nsat7 = int(sum(ch.n_saturated for ch in result.channels))
    nw7 = None if any(ch.n_warm_up is None for ch in result.channels) else int(max(ch.n_warm_up for ch in result.channels))
    nwarm = None if warm_any is None else int(np.count_nonzero(warm_any[sl]))
    cfgs = {c: chs[c].adc_config for c in names}
    v73, why73, sig = _validity_7_3(analog_noise_sigma_v, cfgs, lev)
    nq = result.nyquist
    fbc, fbr = declared_fb_max_check(result)
    st = _status("stage7", nq.status, bool(nq.at_boundary) if nq.at_boundary is not None else None, nq.reason, bound, over,
                 nsat, nsat7, n_masked7, nwarm, nw7, v73, why73, sig, str(nq.fb_max_source), fbc, fbr)
    warns = list(result.warnings)
    if nwarm is None:
        warns.append("n_warm_up UNKNOWN: the Stage 6 block gives no warm-up flag")
    if start != 0 or stop != n7:
        warns.append(f"explicit run [{start}, {stop}) of {n7} Stage 7 samples; the Stage 7 bound is the maximum over the whole "
                     "valid record (an upper bound for the run)")
    reason = ("whole record" if (start == 0 and stop == n7) else "explicit run") + (
        "; warm-up excluded" if exclude_warm_up else "")
    sel = Selection(start, stop, n7, start, n7 - stop, n_masked7, bool(exclude_warm_up), reason)
    prov = {"source": "stage7.Stage7Result", "route": result.route, "stage7_instant_grid": result.provenance.get("instant_grid"),
            "stage7_fingerprint": result.provenance.get("source_fingerprint_sha256"),
            "values": "EXAMPLES; no hardware claim", "iq_representation": ("z = level_i + 1j*level_q (mathematical "
                                                                           "representation of two real ADC channels)"
                                                                           if names != ("real",) else "real channel")}
    return _record(samples, t, fs, names, {c: cfgs[c].step_v for c in names}, {c: np.asarray(chs[c].codes)[sl] for c in names},
                   sat, cfgs, {c: np.asarray(chs[c].x_v, dtype=float)[sl] for c in names}, st, warns, sel, prov)
