"""Stage 6 - IF and filtering, increment 6.5: anti-alias filtering (analog) and ideal-sampler effects. SYNTHETIC.

Plan: docs/reviews/6.0_stage6_plan.md D5 (the anti-alias filter, AAF, is the LAST analog low-pass before the ADC; the
sampling rate f_s is a parametric EXAMPLE; the laboratory ADC is UNKNOWN), R6.0-16 (transition-interval beat ~ B in the
alias table), R6.0-20 (f_b,max uses D_i = tau_i + tau_rx - tau_lo), D6 (ADC, quantization, full scale and clipping are
Stage 7). Contracts: build_stage6/CONTRACTS.md. Record: build_stage6/6.5/IMPLEMENTATION_NOTES.md.

WHAT IT DOES.
* `alias_frequency`: folded (alias) frequency in [0, f_s/2] of a real tone and its Nyquist zone (half-open zones
  [(k-1) f_s/2, k f_s/2), k = 1, 2, ...; even zones are spectrally inverted).
* `fb_max`: the maximum beat frequency f_b,max = |S| max|D_i| + |f_D|max + guard (DERIVED, section 3 of the record)
  with D_i = tau_i + tau_rx - tau_lo (R6.0-20); CW (S = 0): |f_D|max + guard; and the minimum real-channel (lowpass)
  sampling rate 2 f_b,max. `doppler_max_hz` gives |f_D|max for a declared range-rate bound.
* `alias_table`: for every declared out-of-band component (beyond-range echoes, the sawtooth transition beat ~ B,
  feedthrough ~ f0, the sum region ~ 2 f0, leakage tones, user tones) its chain gain (`if_cascade.chain_response`,
  log-domain dB), its alias interval(s), whether it lands in the band of interest and whether its ALIASED part
  (f >= f_s/2) does, and the aliased amplitude |H(f)| A: a PREDICTION for an ideal sampler (deterministic_transfer
  times a declared amplitude), never a sampled result. |H(f)| A is a STEADY-STATE quantity: for a switched burst
  shorter than the low-pass settling scale (the ~|D| sawtooth-reset transition beat) the row is flagged
  (steady_state_applicable = False), no aliased amplitude is reported and a time-domain bound of the burst output
  (in band directly, not an alias; plan R6.0-01 / R6.0-04) is given instead (every burst row, long ones included,
  carries that bound and the folded image of its main lobe). For the swept regions u (feedthrough)
  and s (sum) the quasi-static attenuation OMITS the chirp-reset transient term of R6.0-01 (bounded in 6.2a), which
  is usually the dominant contribution at the sampler.
* `noise_fold_fraction`: integral_{f_s/2}^inf |H|^2 df / integral_0^inf |H|^2 df for a white input (one-sided
  integrals, stated), denominator exact via the Lyapunov equation on `if_cascade.combined_state_space`, the
  [0, f_s/2] band integral exact via the frequency-limited Gramian (matrix logarithm), and an independent direct
  quadrature of the tail (log-domain |H|^2) with an estimated error for very small fractions.
* `design_aaf_requirements`: for a family and order, the cutoff / f_s pairs that give a required attenuation at the
  lowest frequency that aliases into the band of interest (f_s - f_b,max) while keeping a stated in-band droop at
  f_b,max (a trade-off table; no claim about the laboratory filter).
* `ideal_sample`, `tone_signal`, `aliasing_demo`: an IDEAL instantaneous sampler (no quantization, no jitter, no
  aperture, no ADC model: Stage 7) and a three-part demonstration: (a) the samples of an unfiltered out-of-band tone
  equal (to rounding) those of a tone at its alias frequency (phase rule: same phase at the first sample in odd zones,
  negated phase in even zones); (b) with the analog chain BEFORE the sampler the alias amplitude is |H(f)| A (exact
  state-space response, steady state reached; the transient is computed and reported); (c) a digital filter applied
  AFTER sampling receives identical sequences for the alias and for a true in-band tone at the same frequency, so it
  gives identical outputs and cannot separate them.

NOT EQUIVALENT (binding, researcher brief 2026-11-25): digital filtering after sampling is NOT equivalent to analog
anti-aliasing. Once an out-of-band component has been sampled its samples are those of an in-band tone; no operation
on the samples can tell them apart. Only an analog filter acting before the sampler attenuates it.

WHAT IT IS NOT. No ADC, quantization, full scale, clipping, jitter or aperture model (Stage 7); no FFT, estimation or
detection (Stage 8); no laboratory filter or ADC values (UNKNOWN); no measurement. Every number is SYNTHETIC; every
f_s, cutoff, gain and amplitude in examples is an EXAMPLE. The cascade is ideal (no loading, PROJECT ASSUMPTION D-3).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
from numpy.polynomial.legendre import leggauss as _leggauss
from scipy.linalg import expm as _expm
from scipy.linalg import logm as _logm
from scipy.linalg import solve_continuous_lyapunov as _lyap
from scipy.optimize import brentq as _brentq

from . import if_cascade as _cas
from . import if_filter as _f
from . import target as _tg

LABEL = "SYNTHETIC"
EPS = float(np.finfo(float).eps)
C0 = _tg.C0
SCOPE_SAMPLING = "ideal sampler demonstration; quantization and ADC effects are Stage 7"
SCOPE = ("analog anti-alias analysis for a parametric sampling rate f_s (EXAMPLE): alias frequencies, f_b,max, alias "
         "table, white-noise fold fraction, AAF requirement trade-off; predictions only; laboratory filter and ADC "
         "UNKNOWN; " + SCOPE_SAMPLING)
NOT_EQUIVALENT_NOTE = ("digital filtering after sampling is NOT equivalent to analog anti-aliasing: the samples of an "
                       "aliased out-of-band component equal those of a true in-band tone at the alias frequency, so "
                       "any digital filter gives equal outputs for both; only an analog filter before the sampler "
                       "attenuates the out-of-band component")
SOURCES = ("beyond_range_echo", "transition_beat", "feedthrough", "sum_region", "leakage_tone", "user_tone")
ZONE_RATIO_MAX = 2.0 ** 50          # f / f_s above this: the zone index is not exactly representable (refused)
FOLD_SWITCH = 1.0e-6                # fold fraction below this: the direct tail quadrature is reported (relative acc.)
FOLD_CONSISTENCY_REL = 1.0e-7       # |band + tail_q - total| / total above this: numerical failure, refused
QUAD_RTOL = 1.0e-12                 # panel acceptance of the tail quadrature (|Q32 - Q16| <= QUAD_RTOL |Q32|)
QUAD_PANELS = 64                    # geometric panels u in [2^-(k+1), 2^-k], k < QUAD_PANELS, plus [0, 2^-QUAD_PANELS]
QUAD_MAX_DEPTH = 12                 # bisection depth of a panel
BAND_GRID = 513                     # grid points (linear and geometric) for the gain maximum over a component band
DESIGN_GRID_PER_DECADE = 800        # normalized-frequency grid of design_aaf_requirements
TRANSIENT_DECAY = 30.0              # aliasing_demo default start: t_start = TRANSIENT_DECAY / min|Re(pole)|
STEADY_STATE_FACTOR = 30.0          # alias_table: a component of duration d is steady-state applicable only if
#                                     d >= STEADY_STATE_FACTOR / min|Re p| over the low-pass sections (R6.5-01)
BURST_MAINLOBE_K = 1.0              # burst spectral main lobe [f_lo - K/d, f_hi + K/d] (rectangular window nulls)

_GL16 = _leggauss(16)
_GL32 = _leggauss(32)


# ------------------------------------------------------------------------------------------------------- helpers
def _ro(x, dtype=float):
    a = np.array(x, dtype=dtype, copy=True)
    a.setflags(write=False)
    return a


def _real_scalar(x, name, *, lo=None, lo_strict=False, hi=None, allow_neg=True):
    if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a real number, got {x!r}")
    v = float(x)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite, got {x!r}")
    if not allow_neg and v < 0.0:
        raise ValueError(f"{name} must be >= 0, got {x!r}")
    if lo is not None and (v < lo or (lo_strict and v == lo)):
        raise ValueError(f"{name} must be {'>' if lo_strict else '>='} {lo}, got {x!r}")
    if hi is not None and v > hi:
        raise ValueError(f"{name} must be <= {hi}, got {x!r}")
    return v


def _fs(fs_hz):
    return _real_scalar(fs_hz, "fs_hz", lo=0.0, lo_strict=True)


def _freqs(f_hz, name="f_hz"):
    if np.iscomplexobj(f_hz):
        raise ValueError(f"{name} must be real (complex input refused)")
    try:
        f = np.asarray(f_hz, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be real numbers") from exc
    if not np.all(np.isfinite(f)):
        raise ValueError(f"{name} must be finite (NaN / inf refused)")
    if np.any(f < 0.0):
        raise ValueError(f"{name} must be >= 0 (physical frequencies of real tones)")
    return f


def _as_chain(chain):
    """IFChain, or a bare 6.1 AnalogFilter wrapped as IFChain(lpf=f) / IFChain(hpf=f) (CONTRACTS section 2)."""
    if isinstance(chain, _cas.IFChain):
        return chain
    if isinstance(chain, _f.AnalogFilter):
        return _cas.IFChain(lpf=chain) if chain.kind == "lowpass" else _cas.IFChain(hpf=chain)
    raise ValueError(f"chain must be an if_cascade.IFChain (or a 6.1 AnalogFilter), got {type(chain).__name__}")


def _plane(plane):
    if plane not in _cas.PLANES:
        raise ValueError(f"plane must be one of {_cas.PLANES}, got {plane!r}")
    return plane


# ------------------------------------------------------------------------------------------------------- (1) alias
ALIAS_UNITS = MappingProxyType({"frequencies_hz": "Hz", "fs_hz": "Hz", "alias_hz": "Hz", "zone": "1 (index)",
                                "inverted": "bool"})
ALIAS_KINDS = MappingProxyType({"frequencies_hz": "parameter", "fs_hz": "parameter", "alias_hz": "deterministic_value",
                                "zone": "indicator", "inverted": "indicator"})
ALIAS_CONVENTIONS = MappingProxyType({
    "frequency": "physical frequency f >= 0 of a real tone (Hz); f_s > 0 the ideal sampling rate (EXAMPLE)",
    "zones": "Nyquist zone k = 1, 2, ... is the half-open interval [(k-1) f_s/2, k f_s/2); f = m f_s/2 belongs to "
             "zone m + 1",
    "alias": "alias = r if r < f_s/2 (odd zone) else f_s - r (even zone), r = fmod(f, f_s) (exact); one rounding "
             "for f_s - r; the alias lies in [0, f_s/2]",
    "phase_rule": "samples x_k = A cos(2 pi f (t_0 + k/f_s) + phi) equal A cos(2 pi f_a k / f_s + s theta_0), "
                  "theta_0 = 2 pi f t_0 + phi, s = +1 in odd zones, s = -1 in even zones (inverted)",
})


@dataclass(frozen=True)
class AliasResult:
    """Folded frequency and Nyquist zone of real tones for an ideal sampler at fs_hz. SYNTHETIC."""
    frequencies_hz: np.ndarray
    fs_hz: float
    alias_hz: np.ndarray
    zone: np.ndarray
    inverted: np.ndarray
    units: MappingProxyType = ALIAS_UNITS
    kinds: MappingProxyType = ALIAS_KINDS
    conventions: MappingProxyType = ALIAS_CONVENTIONS
    label: str = LABEL
    scope: str = SCOPE
    validity_note: str = ("exact folding of an ideal instantaneous sampler (fmod is exact; f_s - r rounds once); "
                          "f / f_s < 2**50")


def _fold(f, fs):
    r = np.fmod(f, fs)
    m = np.rint((f - r) / fs)
    upper = r >= 0.5 * fs
    alias = np.where(upper, fs - r, r)
    zone = (2.0 * m + 1.0 + upper).astype(np.int64)
    return alias, zone, upper


def alias_frequency(f_hz, fs_hz) -> AliasResult:
    """Alias (folded) frequency in [0, fs/2] and the 1-based Nyquist zone of each real tone frequency f_hz >= 0 for
    an ideal sampler at fs_hz > 0. Even zones are spectrally inverted (`inverted`). SYNTHETIC."""
    fs = _fs(fs_hz)
    f = _freqs(f_hz)
    if np.any(f / fs >= ZONE_RATIO_MAX):
        raise ValueError("f_hz / fs_hz must be < 2**50 (zone index not exactly representable)")
    alias, zone, upper = _fold(f, fs)
    return AliasResult(_ro(f), fs, _ro(alias), _ro(zone, np.int64), _ro(upper, bool))


def _fold_interval(a, b, fs):
    """Image of [a, b] (0 <= a <= b) under the folding map, as merged closed intervals in [0, fs/2]."""
    half = 0.5 * fs
    if b - a >= fs:
        return ((0.0, half),)
    # zone boundaries strictly inside (a, b): at most 3 because b - a < f_s
    k0 = int(math.floor(a / half))
    cuts = [a] + [k * half for k in range(k0 + 1, k0 + 4) if a < k * half < b] + [b]
    pieces = []
    for x, y in zip(cuts[:-1], cuts[1:]):          # each piece lies in one closed zone: the fold is monotone on it
        ax, _, _ = _fold(np.array([x, y]), fs)
        pieces.append((float(min(ax)), float(max(ax))))
    pieces.sort()
    merged = [list(pieces[0])]
    for lo, hi in pieces[1:]:
        if lo <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])
    return tuple((float(lo), float(hi)) for lo, hi in merged)


# ------------------------------------------------------------------------------------------------------- (2) f_b,max
BEAT_UNITS = MappingProxyType({
    "slope_hz_per_s": "Hz/s (|S| used)", "tau_min_s": "s", "tau_max_s": "s", "tau_rx_s": "s", "tau_lo_s": "s",
    "hardware_delay_s": "s (tau_rx - tau_lo)", "d_min_s": "s", "d_max_s": "s", "d_abs_max_s": "s",
    "range_term_hz": "Hz", "doppler_term_hz": "Hz", "guard_hz": "Hz", "fb_max_hz": "Hz",
    "nyquist_rate_min_hz": "Hz (samples/s)",
})
BEAT_KINDS = MappingProxyType({
    "slope_hz_per_s": "parameter", "tau_min_s": "parameter", "tau_max_s": "parameter", "tau_rx_s": "parameter",
    "tau_lo_s": "parameter", "hardware_delay_s": "deterministic_value", "d_min_s": "deterministic_value",
    "d_max_s": "deterministic_value", "d_abs_max_s": "deterministic_value", "range_term_hz": "deterministic_value",
    "doppler_term_hz": "parameter", "guard_hz": "parameter", "fb_max_hz": "bound",
    "nyquist_rate_min_hz": "bound",
})
BEAT_CONVENTIONS = MappingProxyType({
    "beat": "stationary target, one linear segment: f_b = -S D_i, D_i = tau_i + tau_rx - tau_lo (mixer_delay record "
            "(2.9)-(2.10), R6.0-20); with Doppler f_b = -S D_i + f_D; real channel: |f_b| <= |S| |D_i| + |f_D|",
    "fb_max": "f_b,max = |S| max_{tau in [tau_min, tau_max]} |tau + tau_rx - tau_lo| + |f_D|max + guard (DERIVED, "
              "triangle inequality; plan D5 combines J (2.82)/(2.86) and W (4.25), TEXT READ in plan section 1, not "
              "re-read in 6.5); CW (S = 0): |f_D|max + guard",
    "nyquist": "minimum real-channel lowpass sampling rate 2 f_b,max (strict: f_s > 2 f_b,max for a tone at "
               "f_b,max); bandpass sampling and complex (I/Q) sampling not considered",
    "guard": "caller-declared guard band (EXAMPLE), e.g. for filter transition and settling",
})


@dataclass(frozen=True)
class BeatBudget:
    """Maximum beat frequency of a scene and the minimum real-channel Nyquist rate. SYNTHETIC; DERIVED."""
    case: str
    slope_hz_per_s: float
    tau_min_s: float
    tau_max_s: float
    tau_rx_s: float
    tau_lo_s: float
    hardware_delay_s: float
    d_min_s: float
    d_max_s: float
    d_abs_max_s: float
    range_term_hz: float
    doppler_term_hz: float
    guard_hz: float
    fb_max_hz: float
    nyquist_rate_min_hz: float
    status: str = "DERIVED"
    units: MappingProxyType = BEAT_UNITS
    kinds: MappingProxyType = BEAT_KINDS
    conventions: MappingProxyType = BEAT_CONVENTIONS
    label: str = LABEL
    scope: str = SCOPE
    validity_note: str = ("upper bound on |f_b| for stationary or slowly moving point targets with tau_i in "
                          "[tau_min, tau_max] and |f_D| <= the declared maximum; transition-interval beats (~ B) and "
                          "beyond-range echoes are out-of-band components (alias_table), not part of f_b,max")


def doppler_max_hz(v_max_mps, f_rf_max_hz, model="exact") -> float:
    """|f_D|max for range rates |v| <= v_max (m/s) at RF frequencies <= f_rf_max (Hz). 'exact': 2 v f / (c - v), the
    approaching-target magnitude of moving_target's f_D = -(2 v / (c + v)) f (v < 0 approaching), which is the larger
    of the two signs; 'first_order': 2 v f / c. SYNTHETIC; parameter."""
    v = _real_scalar(v_max_mps, "v_max_mps", allow_neg=False)
    f = _real_scalar(f_rf_max_hz, "f_rf_max_hz", allow_neg=False)
    if v >= C0:
        raise ValueError("v_max_mps must be below the speed of light")
    if model == "exact":
        return 2.0 * v * f / (C0 - v)
    if model == "first_order":
        return 2.0 * v * f / C0
    raise ValueError("model must be 'exact' or 'first_order'")


def fb_max(slope_hz_per_s, tau_max_s, *, tau_min_s=0.0, tau_rx_s=0.0, tau_lo_s=0.0, f_doppler_max_hz=0.0,
           guard_hz=0.0) -> BeatBudget:
    """f_b,max = |S| max|D_i| + |f_D|max + guard with D_i = tau_i + tau_rx - tau_lo over tau_i in [tau_min, tau_max]
    (R6.0-20), and the minimum real-channel Nyquist rate 2 f_b,max. slope_hz_per_s = 0: CW, f_b,max = |f_D|max +
    guard. SYNTHETIC; DERIVED (see BEAT_CONVENTIONS)."""
    S = abs(_real_scalar(slope_hz_per_s, "slope_hz_per_s"))
    tmax = _real_scalar(tau_max_s, "tau_max_s", allow_neg=False)
    tmin = _real_scalar(tau_min_s, "tau_min_s", allow_neg=False)
    if tmin > tmax:
        raise ValueError("tau_min_s must be <= tau_max_s")
    trx = _real_scalar(tau_rx_s, "tau_rx_s", allow_neg=False)
    tlo = _real_scalar(tau_lo_s, "tau_lo_s", allow_neg=False)
    fd = _real_scalar(f_doppler_max_hz, "f_doppler_max_hz", allow_neg=False)
    g = _real_scalar(guard_hz, "guard_hz", allow_neg=False)
    hw = trx - tlo
    dmin, dmax = tmin + hw, tmax + hw
    dabs = max(abs(dmin), abs(dmax))
    rng = S * dabs
    fb = rng + fd + g
    return BeatBudget("cw" if S == 0.0 else "fmcw", S, tmin, tmax, trx, tlo, hw, dmin, dmax, dabs, rng, fd, g, fb,
                      2.0 * fb)


# ------------------------------------------------------------------------------------------------------- components
@dataclass(frozen=True)
class OutOfBandComponent:
    """A declared component at the chain input plane: a tone (f_lo_hz == f_hi_hz) or a frequency band swept by the
    component [f_lo_hz, f_hi_hz] (Hz, >= 0); amplitude_v: peak amplitude (V) at the plane of the chain analysis
    (caller-declared EXAMPLE, e.g. from a Stage 5 result); source in SOURCES. duration_s: None for a continuous
    (steady) component, else the duration (s, >= 0) of a switched burst per repetition (e.g. the transition beat,
    d = |D|); repetition_s: the burst repetition period (s, > 0) when known (informational). SYNTHETIC; parameter."""
    name: str
    source: str
    f_lo_hz: float
    f_hi_hz: float
    amplitude_v: float
    derivation: str = "declared by the caller"
    duration_s: object = None
    repetition_s: object = None
    label: str = LABEL

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("component name must be a non-empty string")
        if self.source not in SOURCES:
            raise ValueError(f"source must be one of {SOURCES}, got {self.source!r}")
        lo = _real_scalar(self.f_lo_hz, "f_lo_hz", allow_neg=False)
        hi = _real_scalar(self.f_hi_hz, "f_hi_hz", allow_neg=False)
        if hi < lo:
            raise ValueError("f_hi_hz must be >= f_lo_hz")
        _real_scalar(self.amplitude_v, "amplitude_v", allow_neg=False)
        if self.duration_s is not None:
            _real_scalar(self.duration_s, "duration_s", allow_neg=False)
        if self.repetition_s is not None:
            _real_scalar(self.repetition_s, "repetition_s", lo=0.0, lo_strict=True)

    @property
    def is_tone(self) -> bool:
        return self.f_lo_hz == self.f_hi_hz

    @property
    def is_burst(self) -> bool:
        return self.duration_s is not None


def tone_component(name, f_hz, amplitude_v, source="user_tone", derivation="declared by the caller"):
    """A declared tone (source 'user_tone' or 'leakage_tone', e.g. a leakage beat S tau_L or a spur)."""
    if source not in ("user_tone", "leakage_tone"):
        raise ValueError("tone_component source must be 'user_tone' or 'leakage_tone'")
    f = _real_scalar(f_hz, "f_hz", allow_neg=False)
    return OutOfBandComponent(name, source, f, f, amplitude_v, derivation)


def beyond_range_echo(name, slope_hz_per_s, tau_s, amplitude_v, *, tau_max_s, tau_rx_s=0.0, tau_lo_s=0.0,
                      f_doppler_hz=0.0):
    """Echo of a target beyond the range of interest (tau_s > tau_max_s): a tone at |f_b| = |-S D + f_D|,
    D = tau + tau_rx - tau_lo (signed slope S of the segment, signed Doppler f_D > 0 approaching). SYNTHETIC."""
    S = _real_scalar(slope_hz_per_s, "slope_hz_per_s")
    tau = _real_scalar(tau_s, "tau_s", allow_neg=False)
    tmax = _real_scalar(tau_max_s, "tau_max_s", allow_neg=False)
    if tau <= tmax:
        raise ValueError("a beyond-range echo needs tau_s > tau_max_s (an in-range echo is not out of band)")
    D = tau + _real_scalar(tau_rx_s, "tau_rx_s", allow_neg=False) - _real_scalar(tau_lo_s, "tau_lo_s",
                                                                                 allow_neg=False)
    fd = _real_scalar(f_doppler_hz, "f_doppler_hz")
    f = abs(-S * D + fd)
    return OutOfBandComponent(name, "beyond_range_echo", f, f, amplitude_v,
                              f"|f_b| = |-S D + f_D|, D = tau + tau_rx - tau_lo = {D!r} s (R6.0-20)")


def transition_beat(name, bandwidth_hz, chirp_s, tau_s, amplitude_v, *, tau_rx_s=0.0, tau_lo_s=0.0,
                    waveform="sawtooth", t_idle_s=0.0):
    """Beat inside the transition interval [b, b + |D|) after a segment boundary (R6.0-16), d = |D| < T_c,
    D = tau + tau_rx - tau_lo, S = B / T_c (DERIVED in the record, section 3.3):
    * sawtooth, T_idle = 0: a tone at B - S d (LO on the new ramp, echo still on the old one);
    * sawtooth, T_idle >= d: the end-of-ramp transition (LO in the idle at f0, echo on the ramp) sweeps the band
      [B - S d, B]; the start-of-ramp transition sweeps [0, S d] (in band, not listed);
    * triangle: the apex transition sweeps [0, S d] (in band: there is no transition beat ~ B);
    * sawtooth with 0 < T_idle < d: not derived (refused).
    The transition is a BURST of duration d per repetition (duration_s = d, repetition_s = T_c + T_idle): its
    spectrum spreads by ~1/d around the stated frequencies and, when d is shorter than the low-pass settling scale,
    the steady-state |H(f)| is NOT its suppression (alias_table flags it and reports a time-domain bound instead;
    R6.5-01, plan R6.0-01 / R6.0-04)."""
    B = _real_scalar(bandwidth_hz, "bandwidth_hz", lo=0.0, lo_strict=True)
    Tc = _real_scalar(chirp_s, "chirp_s", lo=0.0, lo_strict=True)
    tau = _real_scalar(tau_s, "tau_s", allow_neg=False)
    D = tau + _real_scalar(tau_rx_s, "tau_rx_s", allow_neg=False) - _real_scalar(tau_lo_s, "tau_lo_s",
                                                                                 allow_neg=False)
    idle = _real_scalar(t_idle_s, "t_idle_s", allow_neg=False)
    d = abs(D)
    if not d < Tc:
        raise ValueError("transition_beat needs |D| < T_c")
    S = B / Tc
    if waveform == "sawtooth":
        if idle == 0.0:
            f = B - S * d
            return OutOfBandComponent(name, "transition_beat", f, f, amplitude_v,
                                      f"sawtooth reset, T_idle = 0: |f| = B - S |D|, |D| = {d!r} s (burst of "
                                      "duration |D| per repetition)", duration_s=d, repetition_s=Tc)
        if idle >= d:
            return OutOfBandComponent(name, "transition_beat", B - S * d, B, amplitude_v,
                                      f"sawtooth end of ramp, T_idle >= |D|: sweep [B - S|D|, B], |D| = {d!r} s "
                                      "(burst of duration |D| per repetition)", duration_s=d, repetition_s=Tc + idle)
        raise ValueError("sawtooth with 0 < T_idle < |D|: transition beat not derived in 6.5 (refused)")
    if waveform == "triangle":
        if idle != 0.0:
            raise ValueError("triangle has no idle time")
        return OutOfBandComponent(name, "transition_beat", 0.0, S * d, amplitude_v,
                                  f"triangle apex: sweep S|D| -> -S|D| (in band; no transition beat ~ B), |D| = {d!r} s",
                                  duration_s=d, repetition_s=Tc)
    raise ValueError("waveform must be 'sawtooth' or 'triangle'")


def feedthrough_component(name, f0_hz, bandwidth_hz, amplitude_v):
    """LO / RF feedthrough at the IF port (fundamental region u, R6.0-02): the instantaneous LO and RF frequencies are
    TX frequencies, so the component lies in [f0, f0 + B] (CW: B = 0, a tone at f0). RF feedthrough of a Doppler-
    shifted echo is offset by |f_D| (Hz), neglected here against f0 (GHz) and not added (R6.5-08); the sum region
    includes it. The chirp reset is a frequency jump whose transient (R6.0-01, bounded in 6.2a) is NOT in the
    quasi-static alias-table row (reset_transient_omitted). SYNTHETIC."""
    f0 = _real_scalar(f0_hz, "f0_hz", lo=0.0, lo_strict=True)
    B = _real_scalar(bandwidth_hz, "bandwidth_hz", allow_neg=False)
    return OutOfBandComponent(name, "feedthrough", f0, f0 + B, amplitude_v,
                              "instantaneous TX frequency in [f0, f0 + B] (fundamental region, R6.0-02); echo "
                              "feedthrough Doppler offset |f_D| neglected")


def sum_component(name, f0_hz, bandwidth_hz, amplitude_v, f_doppler_max_hz=0.0):
    """Sum region s (R6.0-02): f_LO(t) + f_echo(t) with both instantaneous frequencies in the TX band [f0, f0 + B]
    (echo shifted by at most |f_D|max): the band [2 f0 - |f_D|, 2 (f0 + B) + |f_D|] (CW, B = 0: around 2 f0)."""
    f0 = _real_scalar(f0_hz, "f0_hz", lo=0.0, lo_strict=True)
    B = _real_scalar(bandwidth_hz, "bandwidth_hz", allow_neg=False)
    fd = _real_scalar(f_doppler_max_hz, "f_doppler_max_hz", allow_neg=False)
    lo, hi = max(0.0, 2.0 * f0 - fd), 2.0 * (f0 + B) + fd
    return OutOfBandComponent(name, "sum_region", lo, hi, amplitude_v,
                              "f_LO + f_echo, both in the TX band [f0, f0 + B], echo within |f_D|max")


# ------------------------------------------------------------------------------------------------------- (3) table
ROW_UNITS = MappingProxyType({
    "f_lo_hz": "Hz", "f_hi_hz": "Hz", "amplitude_v": "V (peak, at the analysis plane)", "zone_lo": "1 (index)",
    "zone_hi": "1 (index)", "alias_intervals_hz": "Hz", "alias_frequency_hz": "Hz", "gain_db": "dB re 1 V/V",
    "attenuation_db": "dB (re the ideal gain |G_v|)", "aliased_amplitude_v": "V (peak)",
    "steady_state_amplitude_v": "V (peak)", "duration_s": "s", "repetition_s": "s", "settling_scale_s": "s",
    "burst_output_bound_v": "V (peak, chain output)", "burst_alias_intervals_hz": "Hz",
    "steady_state_applicable": "bool", "lands_in_band": "bool", "aliased_into_band": "bool",
    "direct_in_band": "bool", "reset_transient_omitted": "bool",
})
ALIAS_TABLE_CONVENTIONS = MappingProxyType({
    "gain": "chain gain |H_chain(f)| in dB from `plane` (if_cascade.chain_response, log-domain sum; includes G_v); "
            "attenuation_db = 20 log10|G_v| - gain_db (>= 0 because every 6.1 section has max|H| = 1); for a burst "
            "row (steady_state_applicable False) both are the STEADY-STATE FACTOR only, not the suppression of the "
            "burst",
    "tone": "tone rows: exact gain at f, alias frequency and zone, aliased amplitude |H(f)| A (steady-state "
            "prediction for an ideal sampler), only when the component is continuous or lasts long enough "
            "(steady_state_applicable)",
    "band": "band rows (swept components): least attenuation over the band from a grid with both end points "
            "(ESTIMATED, not a certified maximum), folded image as merged intervals, aliased amplitude = grid-maximum "
            "|H| times A (quasi-static ESTIMATE). For the swept regions u (feedthrough) and s (sum) the chirp reset "
            "is a frequency jump: its transient term (plan R6.0-01, bounded in 6.2a) is OMITTED here "
            "(reset_transient_omitted) and is usually the DOMINANT contribution at the sampler, by hundreds of dB "
            "above the quasi-static |H| at GHz",
    "burst": "a component with duration_s = d (e.g. the transition beat, d = |D|) is steady-state applicable only if "
             "d >= STEADY_STATE_FACTOR (30) x settling_scale_s, settling_scale_s = 1 / min|Re p| over the low-pass "
             "sections from `plane` (all sections if none). Otherwise (R6.5-01, plan R6.0-01 / R6.0-04): "
             "aliased_amplitude_v = NaN; steady_state_amplitude_v = |H| A is a factor only; that output is the chain's "
             "own low-frequency (in-band) response to the burst, present in band DIRECTLY, not an alias. For EVERY "
             "burst row (short or long): burst_output_bound_v bounds sup_t |y(t)| of the chain output for ONE "
             "isolated burst of any phase (repetitions superpose, not summed; for a long burst it also covers the "
             "switch-on / switch-off transients, first order in w_c / w, that |H| A omits); burst_alias_intervals_hz "
             "= folded image of the burst main lobe [f_lo - K/d, f_hi + K/d], K = BURST_MAINLOBE_K = 1 "
             "(representation: the sinc sidelobes decay as 1/f, not a strict support; the whole [0, f_s/2] when its "
             "width is >= f_s)",
    "burst_bound": "h = G_v mu_1 * ... * mu_n, mu_k = D_k delta + h_sp,k, ||mu_k|| <= N_k = |D_k| + h1_upper_k; for a "
                   "strictly proper section j: sup|h_j * u| <= A min(d hsup_j, (2 hsup_j + dh1_j) / w) for "
                   "u = A cos(w t + phi) on [0, d] (integration by parts; tone rows only, the d-term alone for swept "
                   "bursts), times |G_v| prod_{k != j} N_k (Young), minimum over j and the trivial A |G_v| prod N_k; "
                   "h1_upper, hsup_upper, dh1_upper: CERTIFIED section enclosures of 6.2a if_chain.modes (x(1 + "
                   "1e-9)); the floating-point product is not enclosed (kind bound, DERIVED)",
    "lands": "lands_in_band: the folded image of the WHOLE component (its direct in-band part included; for a burst "
             "row also the folded image of its main lobe) intersects the closed band of interest [lo, hi]; "
             "aliased_into_band implies lands_in_band",
    "aliased": "aliased_into_band: the folded image of the part of the component at f >= f_s/2 (zones >= 2; for a "
               "burst row the part of its main lobe) intersects the band of interest; AliasTable.landing() and "
               "AliasTable.aliased_into_band() return these rows (direct in-band content excluded, R6.5-02)",
    "direct_in_band": "the component's own frequency range intersects the band of interest (no aliasing needed)",
    "band_of_interest": "[lo, hi] with 0 <= lo < hi <= f_s/2 (Hz)",
    "prediction": "no sample is produced; folding itself happens at the sampler (Stage 7)",
})


@dataclass(frozen=True)
class AliasRow:
    """One component of the alias table (a part of the parent AliasTable; it carries its own SYNTHETIC label, scope
    and validity note for adapters that render rows individually). SYNTHETIC; prediction only."""
    name: str
    source: str
    f_lo_hz: float
    f_hi_hz: float
    amplitude_v: float
    is_tone: bool
    zone_lo: int
    zone_hi: int
    alias_intervals_hz: tuple
    alias_frequency_hz: float
    inverted: object
    gain_db: float
    attenuation_db: float
    aliased_amplitude_v: float
    lands_in_band: bool
    direct_in_band: bool
    gain_basis: str
    derivation: str
    steady_state_amplitude_v: float
    steady_state_applicable: bool
    duration_s: object
    repetition_s: object
    settling_scale_s: float
    burst_output_bound_v: float
    burst_alias_intervals_hz: object
    aliased_into_band: bool
    reset_transient_omitted: bool
    validity_note: str
    kinds: MappingProxyType
    units: MappingProxyType = ROW_UNITS
    conventions: MappingProxyType = ALIAS_TABLE_CONVENTIONS
    label: str = LABEL
    scope: str = SCOPE


@dataclass(frozen=True)
class AliasTable:
    """Alias table of declared out-of-band components for an IF chain and a parametric f_s (EXAMPLE). SYNTHETIC."""
    fs_hz: float
    nyquist_hz: float
    band_of_interest_hz: tuple
    plane: str
    rows: tuple
    units: MappingProxyType = ROW_UNITS
    kinds: MappingProxyType = MappingProxyType({"rows": "deterministic_transfer (tone rows) / estimate (band rows, "
                                                        "burst rows: see each row's kinds)",
                                                "fs_hz": "parameter", "band_of_interest_hz": "parameter"})
    conventions: MappingProxyType = ALIAS_TABLE_CONVENTIONS
    label: str = LABEL
    scope: str = SCOPE
    validity_note: str = ("prediction for an ideal instantaneous sampler after the analog chain; steady state only "
                          "where steady_state_applicable (bursts: time-domain bound instead); swept u / s rows omit "
                          "the chirp-reset transient; ADC, quantization, jitter and aperture are Stage 7; laboratory "
                          "values UNKNOWN")

    def aliased_into_band(self):
        """Rows whose ALIASED part (f >= f_s/2) folds into the band of interest (direct in-band content excluded)."""
        return tuple(r for r in self.rows if r.aliased_into_band)

    def landing(self):
        """Rows whose alias lands in the band of interest: same as aliased_into_band() (R6.5-02; a zone-1 in-band
        component is NOT listed; use row.direct_in_band for it)."""
        return self.aliased_into_band()


_COMMON_KINDS = {"lands_in_band": "indicator", "aliased_into_band": "indicator", "direct_in_band": "indicator",
                 "steady_state_applicable": "indicator", "reset_transient_omitted": "indicator",
                 "amplitude_v": "parameter", "duration_s": "parameter", "repetition_s": "parameter",
                 "settling_scale_s": "deterministic_value", "alias_intervals_hz": "deterministic_value",
                 "burst_output_bound_v": "bound (NaN: not a burst)",
                 "burst_alias_intervals_hz": "representation (None: not a burst)"}
_TONE_KINDS = MappingProxyType(dict(_COMMON_KINDS, **{
    "gain_db": "deterministic_transfer", "attenuation_db": "deterministic_transfer",
    "alias_frequency_hz": "deterministic_value", "aliased_amplitude_v": "deterministic_value",
    "steady_state_amplitude_v": "deterministic_value"}))
_BAND_KINDS = MappingProxyType(dict(_COMMON_KINDS, **{
    "gain_db": "estimate", "attenuation_db": "estimate", "alias_frequency_hz": "deterministic_value",
    "aliased_amplitude_v": "estimate", "steady_state_amplitude_v": "estimate"}))
_BURST_KINDS = MappingProxyType(dict(_COMMON_KINDS, **{
    "gain_db": "estimate (steady-state factor only, not the suppression of the burst)",
    "attenuation_db": "estimate (steady-state factor only, not the suppression of the burst)",
    "alias_frequency_hz": "deterministic_value (centre of the narrowband description)",
    "aliased_amplitude_v": "deterministic_value (NaN by definition: steady state not reached, no aliased "
                           "steady-state amplitude)",
    "steady_state_amplitude_v": "estimate (steady-state factor times A, NOT the burst output)",
    "burst_output_bound_v": "bound", "burst_alias_intervals_hz": "representation (main lobe)"}))


def _band_of_interest(boi, fs):
    if isinstance(boi, (tuple, list, np.ndarray)):
        if len(boi) != 2:
            raise ValueError("band_of_interest_hz must be a scalar f_hi or a pair (f_lo, f_hi)")
        lo = _real_scalar(boi[0], "band_of_interest_hz[0]", allow_neg=False)
        hi = _real_scalar(boi[1], "band_of_interest_hz[1]", allow_neg=False)
    else:
        lo, hi = 0.0, _real_scalar(boi, "band_of_interest_hz", allow_neg=False)
    if not lo < hi:
        raise ValueError("band of interest needs f_lo < f_hi")
    if hi > 0.5 * fs:
        raise ValueError(f"band of interest beyond f_s/2 = {0.5 * fs!r} Hz refused (it cannot be sampled without "
                         "ambiguity by a real lowpass sampler)")
    return lo, hi


def _band_grid(a, b):
    lin = np.linspace(a, b, BAND_GRID)
    lo = a if a > 0.0 else b * 1e-12
    geo = np.geomspace(lo, b, BAND_GRID) if b > 0.0 else np.array([0.0])
    g = np.unique(np.concatenate([lin, geo, [a, b]]))
    return g[(g >= a) & (g <= b)]


def _settling_scale(ch, plane):
    """1 / min|Re p| over the low-pass sections from `plane` (all sections if there is none); 0 for no section."""
    secs = _cas.sections(ch, plane)
    lp = [f for _, f in secs if f.kind == "lowpass"] or [f for _, f in secs]
    if not lp:
        return 0.0
    sigma = min(float(np.min(-np.asarray(f.poles_rad_s).real)) for f in lp)
    return 1.0 / sigma


def _section_norms(ch, plane):
    """Per section (from `plane`): (N_k = |D_k| + h1_upper, hsup_upper, dh1_upper, D_k) from 6.2a if_chain.modes
    (CERTIFIED enclosures of ||h_sp||_1, sup|h_sp|, ||h_sp'||_1, each x (1 + 1e-9))."""
    from . import if_chain as _ich          # lazy: only burst rows need the 6.2a enclosures
    out = []
    for _, filt in _cas.sections(ch, plane):
        m = _ich.modes(filt)
        out.append((abs(float(m.D)) + float(m.h1_upper), float(m.hsup_upper), float(m.dh1_upper), float(m.D)))
    return tuple(out)


def _burst_bound(norms, gain_v, A, d, w, tone):
    """Upper bound on sup_t |y(t)| for an isolated burst u = A cos(w t + phi) on [0, d] (any phi; for a swept burst
    any |u| <= A): see ALIAS_TABLE_CONVENTIONS['burst_bound']."""
    G = abs(float(gain_v))
    Ns = [n[0] for n in norms]
    best = A * G * float(np.prod(Ns)) if Ns else A * G
    for j, (_, hs, dh, D) in enumerate(norms):
        if D != 0.0:
            continue
        rest = float(np.prod(Ns[:j] + Ns[j + 1:])) if len(Ns) > 1 else 1.0
        sec = d * hs
        if tone and w > 0.0:
            sec = min(sec, (2.0 * hs + dh) / w)
        best = min(best, A * G * sec * rest)
    return best


def _hits(ivals, lo_b, hi_b):
    return any(a <= hi_b and b >= lo_b for a, b in ivals)


def alias_table(chain, fs_hz, components, band_of_interest_hz, plane="mixer") -> AliasTable:
    """Per declared component: chain gain (log-domain dB, if_cascade.chain_response from `plane`), Nyquist zones,
    folded image, whether it lands in the band of interest (whole component) and whether its ALIASED part does, and
    the aliased amplitude |H(f)| A (prediction only) when steady state applies; for a switched burst shorter than the
    low-pass settling scale, a time-domain bound of the chain output instead (R6.5-01). SYNTHETIC."""
    ch = _as_chain(chain)
    fs = _fs(fs_hz)
    plane = _plane(plane)
    lo_b, hi_b = _band_of_interest(band_of_interest_hz, fs)
    comps = tuple(components)
    if not comps:
        raise ValueError("components must be a non-empty sequence of OutOfBandComponent")
    for c in comps:
        if not isinstance(c, OutOfBandComponent):
            raise ValueError("every component must be an OutOfBandComponent")
    g_ref = 20.0 * math.log10(abs(float(ch.gain_v)))
    half = 0.5 * fs
    t_set = _settling_scale(ch, plane)
    norms = None
    rows = []
    for c in comps:
        if max(c.f_lo_hz, c.f_hi_hz) / fs >= ZONE_RATIO_MAX:
            raise ValueError(f"component {c.name!r}: f / f_s must be < 2**50")
        _, zones, _ = _fold(np.array([c.f_lo_hz, c.f_hi_hz]), fs)
        ivals = _fold_interval(c.f_lo_hz, c.f_hi_hz, fs)
        lands = _hits(ivals, lo_b, hi_b)
        direct = c.f_lo_hz <= hi_b and c.f_hi_hz >= lo_b
        if c.is_tone:
            r = _cas.chain_response(ch, [c.f_lo_hz], plane)
            gdb = float(r.mag_db[0])
            al, _, inv = _fold(np.array([c.f_lo_hz]), fs)
            fa, inverted, basis, kinds = float(al[0]), bool(inv[0]), "exact at the tone frequency", _TONE_KINDS
            note = "steady-state prediction for an ideal sampler (prediction only)"
        else:
            grid = _band_grid(c.f_lo_hz, c.f_hi_hz)
            r = _cas.chain_response(ch, grid, plane)
            gdb = float(np.max(r.mag_db))
            fa, inverted, basis, kinds = math.nan, None, "grid maximum over the band (ESTIMATED)", _BAND_KINDS
            note = "quasi-static grid ESTIMATE over the swept band"
        ss_amp = float(c.amplitude_v) * 10.0 ** (gdb / 20.0)
        swept_region = (not c.is_tone) and c.source in ("feedthrough", "sum_region")
        if swept_region:
            note += "; the chirp-reset transient (R6.0-01, 6.2a) is omitted and usually dominates at the sampler"
        if c.is_burst:
            d = float(c.duration_s)
            applicable = d >= STEADY_STATE_FACTOR * t_set
        else:
            d, applicable = math.nan, True
        aliased_src = (max(c.f_lo_hz, half), c.f_hi_hz) if c.f_hi_hz >= half else None
        if c.is_burst:
            # every burst row (short or long): time-domain bound of one burst and the folded main lobe; the main-lobe
            # image also enters lands_in_band so that aliased_into_band implies lands_in_band
            if norms is None:
                norms = _section_norms(ch, plane)
            bound = _burst_bound(norms, ch.gain_v, float(c.amplitude_v), d, 2.0 * math.pi * c.f_lo_hz, c.is_tone)
            k_d = BURST_MAINLOBE_K / d if d > 0.0 else math.inf
            b_lo, b_hi = max(0.0, c.f_lo_hz - k_d), c.f_hi_hz + k_d
            burst_iv = ((0.0, half),) if not (b_hi - b_lo < fs) else _fold_interval(b_lo, b_hi, fs)
            lands = lands or _hits(burst_iv, lo_b, hi_b)
            if b_hi >= half:
                a_lo = max(b_lo, half)
                a_iv = ((0.0, half),) if not (b_hi - a_lo < fs) else _fold_interval(a_lo, b_hi, fs)
                aliased = _hits(a_iv, lo_b, hi_b)
            else:
                aliased = False
            if applicable:
                amp = ss_amp
                note += (f"; BURST of duration {d!r} s >= {STEADY_STATE_FACTOR:g} x settling scale {t_set!r} s: steady "
                         "state reached inside the burst, but the switch-on / switch-off transients (first order in "
                         "w_c / w, plan R6.0-01) are NOT in |H| A; burst_output_bound_v bounds the whole output of "
                         "one burst")
            else:
                kinds = _BURST_KINDS
                amp = math.nan
                note = (f"BURST of duration {d!r} s < {STEADY_STATE_FACTOR:g} x settling scale {t_set!r} s: |H(f)| is "
                        "a steady-state factor only (not the suppression of the burst); burst_output_bound_v bounds "
                        "the chain output (in band directly, not an alias)")
        else:
            amp, bound, burst_iv = ss_amp, math.nan, None
            aliased = _hits(_fold_interval(*aliased_src, fs), lo_b, hi_b) if aliased_src is not None else False
        rows.append(AliasRow(
            name=c.name, source=c.source, f_lo_hz=float(c.f_lo_hz), f_hi_hz=float(c.f_hi_hz),
            amplitude_v=float(c.amplitude_v), is_tone=c.is_tone, zone_lo=int(zones[0]), zone_hi=int(zones[1]),
            alias_intervals_hz=ivals, alias_frequency_hz=fa, inverted=inverted, gain_db=gdb,
            attenuation_db=g_ref - gdb, aliased_amplitude_v=amp, lands_in_band=bool(lands),
            direct_in_band=bool(direct), gain_basis=basis, derivation=c.derivation, steady_state_amplitude_v=ss_amp,
            steady_state_applicable=bool(applicable), duration_s=c.duration_s, repetition_s=c.repetition_s,
            settling_scale_s=float(t_set), burst_output_bound_v=float(bound), burst_alias_intervals_hz=burst_iv,
            aliased_into_band=bool(aliased), reset_transient_omitted=bool(swept_region), validity_note=note,
            kinds=kinds))
    return AliasTable(fs, half, (lo_b, hi_b), plane, tuple(rows))


# ------------------------------------------------------------------------------------------------------- (4) fold
FOLD_UNITS = MappingProxyType({
    "fs_hz": "Hz", "nyquist_hz": "Hz", "total_integral_hz": "Hz (integral of |H|^2 over f, V^2/V^2 x Hz)",
    "band_integral_hz": "Hz", "tail_integral_difference_hz": "Hz", "tail_integral_quadrature_hz": "Hz",
    "tail_quadrature_error_estimate_hz": "Hz", "fold_fraction": "1", "fold_fraction_difference": "1",
    "fold_fraction_quadrature": "1", "consistency_rel": "1", "input_psd_v2_per_hz": "V^2/Hz (one-sided)",
    "in_band_variance_v2": "V^2 (variance in [0, f_s/2], NOT in the alias-table band of interest)",
    "folded_variance_v2": "V^2", "tail_quadrature_rel_error_estimate": "1",
})
FOLD_KINDS = MappingProxyType({
    "total_integral_hz": "deterministic_value", "band_integral_hz": "deterministic_value",
    "tail_integral_difference_hz": "deterministic_value", "tail_integral_quadrature_hz": "estimate",
    "tail_quadrature_error_estimate_hz": "estimate", "fold_fraction": "deterministic_value",
    "fold_fraction_difference": "deterministic_value", "fold_fraction_quadrature": "estimate",
    "consistency_rel": "indicator", "input_psd_v2_per_hz": "parameter", "in_band_variance_v2": "expected_value",
    "folded_variance_v2": "expected_value", "tail_quadrature_rel_error_estimate": "estimate",
})
# per-instance kinds (R6.5-03): the reported fold fraction inherits the status of the method that produced it
_FOLD_KINDS_QUAD = MappingProxyType(dict(FOLD_KINDS, **{
    "fold_fraction": "estimate (tail quadrature / exact total)",
    "folded_variance_v2": "estimate (expected value from the tail quadrature)"}))
FOLD_CONVENTIONS = MappingProxyType({
    "sides": "one-sided real integrals over f >= 0 (D-6, R6.0-12): total = integral_0^inf |H(f)|^2 df = "
             "(1/2) C P C^T, band = integral_0^{f_s/2} |H|^2 df = (1/2) C P_W C^T",
    "lyapunov": "A P + P A^T + B B^T = 0 on if_cascade.combined_state_space(chain, plane) (strictly proper chain)",
    "band": "frequency-limited Gramian P_W = S P + P S^H, S = (j / 2 pi) logm((A + jW I)(A - jW I)^-1), W = pi f_s "
            "(exact formula, floating-point evaluation)",
    "tail_quadrature": "integral_{f_s/2}^inf |H|^2 df by Gauss-Legendre (16/32 points) on u = (f_s/2)/f in "
                       "geometric panels with bisection, |H|^2 from the log-domain chain_response; error estimate "
                       "sum |Q32 - Q16| (ESTIMATED)",
    "fold_fraction": "tail / total; the difference form (total - band) / total is reported unless it is below "
                     "FOLD_SWITCH = 1e-6, where the direct tail quadrature (relative accuracy) is reported instead "
                     "(fold_fraction_method)",
    "white_input": "white input of one-sided density S+ (V^2/Hz) at `plane`: output variance S+ x integral; the part "
                   "above f_s/2 would fold into [0, f_s/2] at an ideal sampler (prediction; folding is Stage 7)",
    "plane": "'mixer' (Stage 5 IF node, HPF included) or 'amplifier_input' (plane of e_n, HPF excluded)",
    "kinds": "per instance: fold_fraction and folded_variance_v2 are deterministic_value / expected_value for the "
             "difference form and estimate for the tail quadrature (fold_fraction_method); "
             "tail_quadrature_rel_error_estimate = tail_quadrature_error_estimate_hz / tail_integral_quadrature_hz",
    "in_band": "in_band_variance_v2 (alias nyquist_band_variance_v2) is the output variance in the whole Nyquist "
               "band [0, f_s/2], not in the band of interest of alias_table",
})


@dataclass(frozen=True)
class NoiseFold:
    """White-noise power above f_s/2 that an ideal sampler would fold into [0, f_s/2]. SYNTHETIC; prediction."""
    fs_hz: float
    nyquist_hz: float
    plane: str
    total_integral_hz: float
    band_integral_hz: float
    tail_integral_difference_hz: float
    tail_integral_quadrature_hz: float
    tail_quadrature_error_estimate_hz: float
    fold_fraction: float
    fold_fraction_method: str
    fold_fraction_difference: float
    fold_fraction_quadrature: float
    consistency_rel: float
    input_psd_v2_per_hz: float
    in_band_variance_v2: float
    folded_variance_v2: float
    tail_quadrature_rel_error_estimate: float
    units: MappingProxyType = FOLD_UNITS
    kinds: MappingProxyType = FOLD_KINDS
    conventions: MappingProxyType = FOLD_CONVENTIONS
    label: str = LABEL
    scope: str = SCOPE
    validity_note: str = ("white stationary input at the stated plane, ideal LTI chain, ideal sampler; exact formulas "
                          "evaluated in floating point (rounding not enclosed); the tail quadrature error is an "
                          "estimate; 1/f noise and non-white inputs excluded (6.4a owns the PSD propagation)")

    @property
    def nyquist_band_variance_v2(self) -> float:
        """Output variance in [0, f_s/2] (same value as in_band_variance_v2; R6.5-08 naming)."""
        return self.in_band_variance_v2


def _tail_quadrature(ch, plane, F):
    """integral_F^inf |H(f)|^2 df = integral_0^1 |H(F/u)|^2 F / u^2 du (Gauss-Legendre 16/32, bisection)."""
    lnF = math.log(F)
    ln10 = math.log(10.0)

    def panel(a, b):
        out = []
        for x, w in (_GL16, _GL32):
            u = 0.5 * (b - a) * x + 0.5 * (b + a)
            r = _cas.chain_response(ch, F / u, plane)
            val = np.exp(ln10 * r.mag_db / 10.0 + lnF - 2.0 * np.log(u))
            out.append(0.5 * (b - a) * float(np.sum(w * val)))
        return out[1], abs(out[1] - out[0])

    stack = [(2.0 ** -(k + 1), 2.0 ** -k, 0) for k in range(QUAD_PANELS)] + [(0.0, 2.0 ** -QUAD_PANELS, 0)]
    total, err = 0.0, 0.0
    while stack:
        a, b, depth = stack.pop()
        q, e = panel(a, b)
        if e <= QUAD_RTOL * abs(q) or depth >= QUAD_MAX_DEPTH or e <= 1e-300:
            total += q
            err += e
        else:
            m = 0.5 * (a + b)
            stack.append((a, m, depth + 1))
            stack.append((m, b, depth + 1))
    return total, err


def noise_fold_fraction(chain, fs_hz, plane="mixer", input_psd_v2_per_hz=None) -> NoiseFold:
    """Fraction of the chain's white-noise output power above f_s/2 (one-sided integrals):
    integral_{f_s/2}^inf |H|^2 df / integral_0^inf |H|^2 df; denominator exact via Lyapunov on
    if_cascade.combined_state_space, band integral exact via the frequency-limited Gramian, tail also by a direct
    quadrature. Optional one-sided white input density (V^2/Hz) gives the in-band and folded output variances.
    A chain that is not strictly proper (no low-pass section) has infinite white-noise power: refused. SYNTHETIC."""
    ch = _as_chain(chain)
    fs = _fs(fs_hz)
    plane = _plane(plane)
    ss = _cas.combined_state_space(ch, plane)
    if ss.D != 0.0 or ss.A.shape[0] == 0:
        raise ValueError("the chain is not strictly proper from this plane (no low-pass section): its white-noise "
                         "output power is infinite and no fold fraction exists")
    A, B, C = np.asarray(ss.A), np.asarray(ss.B), np.asarray(ss.C)
    n = A.shape[0]
    P = _lyap(A, -np.outer(B, B))
    total = 0.5 * float(C @ P @ C)
    W = math.pi * fs
    eye = np.eye(n)
    X = np.linalg.solve(A - 1j * W * eye, A + 1j * W * eye)
    S = (1j / (2.0 * math.pi)) * _logm(X)
    PW = S @ P + P @ S.conj().T
    band = 0.5 * float(np.real(C @ PW @ C))
    if not (math.isfinite(total) and total > 0.0 and math.isfinite(band)):
        raise ValueError("numerical failure of the Lyapunov / frequency-limited Gramian evaluation")
    tail_d = total - band
    tail_q, tail_err = _tail_quadrature(ch, plane, 0.5 * fs)
    cons = abs(band + tail_q - total) / total
    if cons > FOLD_CONSISTENCY_REL:
        raise ValueError(f"band integral (Gramian) and tail quadrature inconsistent (relative {cons:.3e}): numerical "
                         "failure, refused")
    frac_d = tail_d / total
    frac_q = tail_q / total
    if frac_d >= FOLD_SWITCH:
        frac, method, kinds = frac_d, "difference (total - band) / total", FOLD_KINDS
    else:
        frac, method, kinds = frac_q, "tail quadrature / total", _FOLD_KINDS_QUAD
    rel_err = tail_err / tail_q if tail_q > 0.0 else math.inf
    if input_psd_v2_per_hz is None:
        psd, var_in, var_fold = math.nan, math.nan, math.nan
    else:
        psd = _real_scalar(input_psd_v2_per_hz, "input_psd_v2_per_hz", allow_neg=False)
        var_in, var_fold = psd * band, psd * frac * total
    return NoiseFold(fs, 0.5 * fs, plane, total, band, tail_d, tail_q, tail_err, frac, method, frac_d, frac_q, cons,
                     psd, var_in, var_fold, rel_err, kinds=kinds)


# ------------------------------------------------------------------------------------------------------- (5) design
DESIGN_UNITS = MappingProxyType({
    "f_b_max_hz": "Hz", "alias_attenuation_db": "dB (re max|H| = 1)", "max_droop_db": "dB (re max|H| = 1)",
    "x_droop": "1 (f / f_c)", "x_stop": "1 (f / f_c)", "fc_min_hz": "Hz", "fs_min_hz": "Hz", "fs_hz": "Hz",
    "fc_max_hz": "Hz", "alias_margin_db": "dB", "droop_at_fc_max_db": "dB",
})
DESIGN_CONVENTIONS = MappingProxyType({
    "attenuation": "a(f) = -20 log10|H_AAF(f)| re max|H| = 1 (every 6.1 design); f_c in the 6.1 meaning of the family "
                   "(if_filter CONVENTIONS['fc'])",
    "lowest_alias_in": "for f_s > 2 f_b,max the lowest frequency that aliases into [0, f_b,max] is f_s - f_b,max",
    "x_droop": "first normalized frequency x = f/f_c where a(x) reaches max_droop_db (a <= max_droop on [0, x_droop]); "
               "0 when a(0) > max_droop (even-order Chebyshev I with max_droop < ripple: infeasible)",
    "x_stop": "last crossing: a(x) >= alias_attenuation_db for every x >= x_stop (grid with root refinement; the "
              "monotonicity beyond x_stop is checked on the grid only, ESTIMATED)",
    "pairs": "droop: f_c >= fc_min = f_b,max / x_droop; alias: f_c <= fc_max(f_s) = (f_s - f_b,max) / x_stop; feasible "
             "iff fc_min <= fc_max and f_s > 2 f_b,max; fs_min = f_b,max (1 + x_stop / x_droop)",
    "margin": "alias_margin_db = a((f_s - f_b,max) / fc_min) - alias_attenuation_db (attenuation reserve with the "
              "highest-selectivity admissible cutoff); droop_at_fc_max_db = a(f_b,max / fc_max)",
    "scope": "requirement on the AAF section alone; further 6.1 sections (max|H| = 1) only add attenuation but also "
             "add in-band droop; no claim about the laboratory filter (UNKNOWN)",
})


_XSTOP_KIND = ("deterministic_value (exact for the monotone stop bands of the four 6.1 low-pass families; "
               "monotonicity beyond x_stop grid-checked, ESTIMATED otherwise)")
DESIGN_KINDS = MappingProxyType({
    "x_droop": "deterministic_value", "x_stop": _XSTOP_KIND, "fc_min_hz": "deterministic_value",
    "fs_min_hz": _XSTOP_KIND, "fc_max_hz": _XSTOP_KIND,
    "feasible": "indicator (exact for the four 6.1 low-pass families; see x_stop)",
    "feasible_any_fs": "indicator", "alias_margin_db": "deterministic_value",
    "droop_at_fc_max_db": "deterministic_value", "order": "parameter", "fs_hz": "parameter",
    "f_b_max_hz": "parameter", "alias_attenuation_db": "parameter", "max_droop_db": "parameter"})
_DESIGN_VALIDITY = ("ideal analog designs of if_filter (6.1); crossings refined by brentq on the log-domain "
                    "response; monotonicity beyond x_stop checked on a grid (exact for the monotone stop bands of the "
                    "6.1 low-pass families); EXAMPLE values only; no claim about the laboratory filter (UNKNOWN)")


@dataclass(frozen=True)
class AAFOrderRequirement:
    """Normalized requirement of one family / order (a part of AAFRequirements; carries its own metadata for
    adapters that render rows individually). SYNTHETIC."""
    family: str
    order: int
    ripple_db: object
    bessel_norm: object
    x_droop: float
    x_stop: float
    fc_min_hz: float
    fs_min_hz: float
    feasible_any_fs: bool
    units: MappingProxyType = DESIGN_UNITS
    kinds: MappingProxyType = DESIGN_KINDS
    conventions: MappingProxyType = DESIGN_CONVENTIONS
    label: str = LABEL
    scope: str = SCOPE
    validity_note: str = _DESIGN_VALIDITY


@dataclass(frozen=True)
class AAFTradeoffRow:
    """One (order, f_s) row of the trade-off table (a part of AAFRequirements; carries its own metadata).
    SYNTHETIC."""
    order: int
    fs_hz: float
    fc_min_hz: float
    fc_max_hz: float
    feasible: bool
    alias_margin_db: float
    droop_at_fc_max_db: float
    reason: str
    units: MappingProxyType = DESIGN_UNITS
    kinds: MappingProxyType = DESIGN_KINDS
    conventions: MappingProxyType = DESIGN_CONVENTIONS
    label: str = LABEL
    scope: str = SCOPE
    validity_note: str = _DESIGN_VALIDITY


@dataclass(frozen=True)
class AAFRequirements:
    """AAF cutoff / sampling-rate trade-off for a family (no claim about the laboratory filter). SYNTHETIC."""
    family: str
    f_b_max_hz: float
    alias_attenuation_db: float
    max_droop_db: float
    orders: tuple
    requirements: tuple
    rows: tuple
    units: MappingProxyType = DESIGN_UNITS
    kinds: MappingProxyType = DESIGN_KINDS
    conventions: MappingProxyType = DESIGN_CONVENTIONS
    label: str = LABEL
    scope: str = SCOPE
    validity_note: str = _DESIGN_VALIDITY


def _atten(filt, x):
    return -np.asarray(_f.response(filt, np.atleast_1d(np.asarray(x, float))).mag_db, float)


def _crossings(filt, droop, att, order):
    x_hi = 10.0 ** (att / (20.0 * order) + 3.0)
    x = np.geomspace(1e-6, x_hi, int(DESIGN_GRID_PER_DECADE * math.log10(x_hi / 1e-6)) + 1)
    a = _atten(filt, x)
    if not a[-1] > att:
        raise ValueError("alias attenuation not reached on the design grid (numerical domain)")

    def fz(level):
        return lambda v: float(_atten(filt, v)[0]) - level

    above = np.nonzero(a > droop)[0]
    if above.size == 0 or above[0] == 0:
        x_droop = 0.0 if (above.size and above[0] == 0) else math.inf
    else:
        i = above[0]
        x_droop = _brentq(fz(droop), x[i - 1], x[i], xtol=1e-15, rtol=4 * EPS, maxiter=200)
    below = np.nonzero(a < att)[0]
    if below.size == 0:
        x_stop = x[0]
    else:
        j = below[-1]
        x_stop = _brentq(fz(att), x[j], x[j + 1], xtol=1e-15, rtol=4 * EPS, maxiter=200)
    return x_droop, x_stop


def design_aaf_requirements(family, order, f_b_max_hz, alias_attenuation_db, max_droop_db, fs_hz=(), *,
                            ripple_db=None, bessel_norm="mag") -> AAFRequirements:
    """For a 6.1 family and order (int or sequence of ints): the cutoff range [fc_min, fc_max(f_s)] that keeps the
    in-band droop at f_b,max within max_droop_db and gives at least alias_attenuation_db at f_s - f_b,max (the lowest
    frequency that aliases into the band of interest), the minimum f_s, and one trade-off row per (order, f_s).
    SYNTHETIC; no claim about the laboratory filter."""
    fb = _real_scalar(f_b_max_hz, "f_b_max_hz", lo=0.0, lo_strict=True)
    att = _real_scalar(alias_attenuation_db, "alias_attenuation_db", lo=0.0, lo_strict=True)
    droop = _real_scalar(max_droop_db, "max_droop_db", lo=0.0, lo_strict=True)
    if droop >= att:
        raise ValueError("max_droop_db must be below alias_attenuation_db")
    orders = (order,) if isinstance(order, (int, np.integer)) and not isinstance(order, bool) else tuple(order)
    if not orders:
        raise ValueError("order must be an int or a non-empty sequence of ints")
    fss = tuple(_fs(v) for v in np.atleast_1d(np.asarray(fs_hz, dtype=float))) if np.size(fs_hz) else ()
    reqs, rows = [], []
    for n in orders:
        filt = _f.design(family, n, 1.0, ripple_db=ripple_db, bessel_norm=bessel_norm)
        xd, xs = _crossings(filt, droop, att, filt.order)
        if xd == 0.0 or not math.isfinite(xd):
            fc_min = math.inf
            fs_min = math.inf
        else:
            fc_min = fb / xd
            fs_min = fb * (1.0 + xs / xd)
        reqs.append(AAFOrderRequirement(family, int(filt.order), ripple_db, filt.bessel_norm, float(xd), float(xs),
                                        float(fc_min), float(fs_min), bool(math.isfinite(fs_min))))
        for fs in fss:
            fc_max = (fs - fb) / xs if fs > fb else 0.0
            if not fs > 2.0 * fb:
                feas, reason = False, "f_s <= 2 f_b,max: the band of interest itself exceeds f_s/2"
            elif not math.isfinite(fc_min):
                feas, reason = False, "droop requirement cannot be met by this family / order (x_droop = 0)"
            elif fc_min <= fc_max:
                feas, reason = True, "fc_min <= fc_max"
            else:
                feas, reason = False, "fc_min > fc_max: raise f_s or the order"
            margin = (float(_atten(filt, (fs - fb) / fc_min)[0]) - att) if (math.isfinite(fc_min) and fs > fb) \
                else -math.inf
            dr = float(_atten(filt, fb / fc_max)[0]) if fc_max > 0.0 else math.inf
            rows.append(AAFTradeoffRow(int(filt.order), fs, float(fc_min), float(fc_max), feas, margin, dr, reason))
    return AAFRequirements(family, fb, att, droop, tuple(int(n) for n in orders), tuple(reqs), tuple(rows))


# ------------------------------------------------------------------------------------------------------- (6) sampling
SAMPLE_UNITS = MappingProxyType({"t_s": "s", "x": "V (instantaneous)", "fs_hz": "Hz", "t0_s": "s"})
SAMPLE_KINDS = MappingProxyType({"t_s": "coordinate", "x": "deterministic_value", "fs_hz": "parameter",
                                 "t0_s": "parameter"})
SAMPLE_CONVENTIONS = MappingProxyType({
    "sampler": "IDEAL instantaneous sampler: x[k] = x(t_k), t_k = t0 + k / f_s (floating point), k = 0 ... n-1; no "
               "quantization, no jitter, no aperture, no ADC model (Stage 7)",
})


@dataclass(frozen=True)
class SampledSequence:
    """Ideal instantaneous samples of a deterministic real signal. SYNTHETIC; ideal sampler demonstration."""
    t_s: np.ndarray
    x: np.ndarray
    fs_hz: float
    t0_s: float
    units: MappingProxyType = SAMPLE_UNITS
    kinds: MappingProxyType = SAMPLE_KINDS
    conventions: MappingProxyType = SAMPLE_CONVENTIONS
    label: str = LABEL
    scope: str = SCOPE_SAMPLING
    validity_note: str = SCOPE_SAMPLING


def tone_signal(f_hz, amplitude_v, phase_rad=0.0):
    """x(t) = A cos(2 pi f t + phi) as a vectorized callable (real tone, EXAMPLE)."""
    f = float(_freqs(f_hz))
    A = _real_scalar(amplitude_v, "amplitude_v", allow_neg=False)
    ph = _real_scalar(phase_rad, "phase_rad")
    return lambda t: A * np.cos(2.0 * math.pi * f * np.asarray(t, float) + ph)


def _count(n):
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError(f"n must be an integer >= 1, got {n!r}")
    return int(n)


def ideal_sample(signal, fs_hz, n, t0_s=0.0) -> SampledSequence:
    """Ideal instantaneous samples x(t0 + k/f_s), k = 0 ... n-1, of a real deterministic signal given as a vectorized
    callable. No quantization, jitter or ADC model (Stage 7). SYNTHETIC."""
    if not callable(signal):
        raise ValueError("signal must be a callable t -> x(t)")
    fs = _fs(fs_hz)
    n = _count(n)
    t0 = _real_scalar(t0_s, "t0_s")
    t = t0 + np.arange(n, dtype=float) / fs
    x = np.asarray(signal(t))
    if np.iscomplexobj(x):
        raise ValueError("the ideal sampler of 6.5 takes a real signal (I/Q is 6.3)")
    x = np.asarray(x, float)
    if x.shape != t.shape or not np.all(np.isfinite(x)):
        raise ValueError("signal(t) must return finite real values of the same shape as t")
    return SampledSequence(_ro(t), _ro(x), fs, t0)


def _digital(b, a):
    b = np.atleast_1d(np.asarray(b, dtype=float))
    a = np.atleast_1d(np.asarray(a, dtype=float))
    if b.ndim != 1 or a.ndim != 1 or b.size == 0 or a.size == 0 or not (np.all(np.isfinite(b)) and
                                                                         np.all(np.isfinite(a))):
        raise ValueError("digital filter coefficients must be finite 1-D sequences")
    if a[0] == 0.0:
        raise ValueError("digital filter a[0] must be non-zero")
    if a.size > 1 and np.any(np.abs(np.roots(a)) >= 1.0):
        raise ValueError("digital filter must be stable (all poles inside the unit circle)")
    return b / a[0], a / a[0]


def digital_filter(b, a, x) -> np.ndarray:
    """Causal digital IIR / FIR filter (direct form II transposed, zero initial state) applied to a sample sequence:
    a function of the sequence ONLY (it never sees the continuous-time signal). EXAMPLE operation after the ideal
    sampler; no fixed-point model. SYNTHETIC."""
    b, a = _digital(b, a)
    x = np.asarray(x, float)
    m = max(b.size, a.size)
    bb = np.zeros(m)
    aa = np.zeros(m)
    bb[:b.size] = b
    aa[:a.size] = a
    z = np.zeros(m)
    y = np.empty_like(x)
    for k, xk in enumerate(x):
        yk = bb[0] * xk + z[0]
        for i in range(1, m):
            z[i - 1] = bb[i] * xk - aa[i] * yk + (z[i] if i < m - 1 else 0.0)
        y[k] = yk
    return _ro(y)


DEMO_UNITS = MappingProxyType({
    "t_s": "s", "f_tone_hz": "Hz", "alias_hz": "Hz", "fs_hz": "Hz", "amplitude_v": "V (peak)", "phase_rad": "rad",
    "theta0_rad": "rad", "samples_unfiltered_v": "V", "samples_alias_tone_v": "V", "max_abs_diff_a_v": "V",
    "rounding_scale_a_v": "V", "analog_output_samples_v": "V", "transient_samples_v": "V",
    "predicted_alias_samples_v": "V", "max_abs_dev_b_v": "V", "max_abs_transient_b_v": "V",
    "h_magnitude": "1", "h_phase_rad": "rad", "h_alias_magnitude": "1", "predicted_alias_amplitude_v": "V",
    "fitted_alias_amplitude_v": "V", "digital_output_alias_v": "V", "digital_output_true_v": "V",
    "max_abs_diff_c_v": "V", "analog_discrimination_db": "dB", "digital_discrimination_db": "dB",
    "digital_b": "1", "digital_a": "1",
})
DEMO_KINDS = MappingProxyType({
    "t_s": "coordinate", "f_tone_hz": "parameter", "alias_hz": "deterministic_value", "fs_hz": "parameter",
    "amplitude_v": "parameter", "phase_rad": "parameter", "theta0_rad": "deterministic_value",
    "zone": "indicator", "samples_unfiltered_v": "deterministic_value", "samples_alias_tone_v": "deterministic_value",
    "max_abs_diff_a_v": "deterministic_value", "rounding_scale_a_v": "estimate",
    "analog_output_samples_v": "deterministic_value", "transient_samples_v": "deterministic_value",
    "predicted_alias_samples_v": "deterministic_value", "max_abs_dev_b_v": "deterministic_value",
    "max_abs_transient_b_v": "deterministic_value", "h_magnitude": "deterministic_transfer",
    "h_phase_rad": "deterministic_transfer", "h_alias_magnitude": "deterministic_transfer",
    "predicted_alias_amplitude_v": "deterministic_value", "fitted_alias_amplitude_v": "estimate",
    "digital_output_alias_v": "deterministic_value", "digital_output_true_v": "deterministic_value",
    "max_abs_diff_c_v": "deterministic_value", "analog_discrimination_db": "deterministic_transfer",
    "digital_discrimination_db": "deterministic_value", "digital_b": "parameter", "digital_a": "parameter",
})
DEMO_CONVENTIONS = MappingProxyType({
    "sampler": SAMPLE_CONVENTIONS["sampler"],
    "phase_rule": ALIAS_CONVENTIONS["phase_rule"],
    "part_a": "unfiltered out-of-band tone vs a tone at its alias frequency with the phase rule: equal samples up "
              "to floating-point rounding (max_abs_diff_a_v; rounding_scale_a_v = A eps (2 pi f max|t_k| + |phi|), "
              "an estimate of the rounding of the argument)",
    "part_b": "tone switched on at t = 0 into the analog chain at rest; exact response y(t) = Re{A e^{j phi} [H "
              "e^{j w t} - C e^{A t} (jwI - A)^-1 B]} from if_cascade.combined_state_space (H = C (jwI - A)^-1 B + D); "
              "prediction A |H(f)| cos(2 pi f_a k / f_s + s (theta_0 + arg H(f))) with H(f) from chain_response "
              "(log domain); samples from t_start (default 30 / min|Re pole|) so the transient (reported) has decayed",
    "part_c": "the same digital filter applied after sampling to the alias sequence and to a true in-band tone at "
              "f_a (phase rule): equal inputs give equal outputs (max_abs_diff_c_v at rounding level); "
              + NOT_EQUIVALENT_NOTE,
    "discrimination": "analog_discrimination_db = 20 log10(|H(f_a)| / |H(f)|): the analog chain separates the tones "
                      "by their continuous-time frequency; digital_discrimination_db = 20 log10(rms(true output) / "
                      "rms(alias output)) = 0 up to rounding",
    "plane": "the tone is applied at `plane` of the chain ('mixer' or 'amplifier_input')",
})


@dataclass(frozen=True)
class AliasingDemo:
    """Ideal-sampler aliasing demonstration (parts a, b, c). SYNTHETIC; ideal sampler demonstration; quantization and
    ADC effects are Stage 7. Digital filtering after sampling is NOT equivalent to analog anti-aliasing."""
    fs_hz: float
    f_tone_hz: float
    alias_hz: float
    zone: int
    inverted: bool
    amplitude_v: float
    phase_rad: float
    t_s: np.ndarray
    theta0_rad: float
    samples_unfiltered_v: np.ndarray
    samples_alias_tone_v: np.ndarray
    max_abs_diff_a_v: float
    rounding_scale_a_v: float
    analog_output_samples_v: np.ndarray
    transient_samples_v: np.ndarray
    predicted_alias_samples_v: np.ndarray
    max_abs_dev_b_v: float
    max_abs_transient_b_v: float
    h_magnitude: float
    h_phase_rad: float
    h_alias_magnitude: float
    predicted_alias_amplitude_v: float
    fitted_alias_amplitude_v: float
    digital_b: np.ndarray
    digital_a: np.ndarray
    digital_output_alias_v: np.ndarray
    digital_output_true_v: np.ndarray
    max_abs_diff_c_v: float
    analog_discrimination_db: float
    digital_discrimination_db: float
    plane: str
    not_equivalent_note: str = NOT_EQUIVALENT_NOTE
    units: MappingProxyType = DEMO_UNITS
    kinds: MappingProxyType = DEMO_KINDS
    conventions: MappingProxyType = DEMO_CONVENTIONS
    label: str = LABEL
    scope: str = SCOPE_SAMPLING
    validity_note: str = (SCOPE_SAMPLING + "; ideal LTI analog chain (no loading, D-3); exact state-space response "
                          "evaluated in floating point; EXAMPLE values")


def aliasing_demo(chain, f_tone_hz, amplitude_v, fs_hz, n, *, phase_rad=0.0, t_start_s=None, digital_b=(0.2,),
                  digital_a=(1.0, -0.8), plane="mixer") -> AliasingDemo:
    """Three-part ideal-sampler demonstration for an out-of-band tone A cos(2 pi f t + phi), f > f_s/2 (see
    DEMO_CONVENTIONS). Default digital filter: first-order IIR y[k] = 0.2 x[k] + 0.8 y[k-1] (EXAMPLE). SYNTHETIC."""
    ch = _as_chain(chain)
    fs = _fs(fs_hz)
    plane = _plane(plane)
    f = float(_freqs(f_tone_hz, "f_tone_hz"))
    A = _real_scalar(amplitude_v, "amplitude_v", lo=0.0, lo_strict=True)
    ph = _real_scalar(phase_rad, "phase_rad")
    n = _count(n)
    if not f > 0.5 * fs:
        raise ValueError("aliasing_demo needs an out-of-band tone f_tone_hz > fs_hz / 2")
    if f / fs >= ZONE_RATIO_MAX:
        raise ValueError("f_tone_hz / fs_hz must be < 2**50")
    al = alias_frequency(f, fs)
    fa, zone, inv = float(al.alias_hz), int(al.zone), bool(al.inverted)
    if fa == 0.0 or fa == 0.5 * fs:
        raise ValueError("degenerate alias (0 or f_s/2): the sample sequence keeps only cos(theta_0); choose another "
                         "tone frequency")
    bd, ad = _digital(digital_b, digital_a)
    ss = _cas.combined_state_space(ch, plane)
    Am, Bm, Cm = np.asarray(ss.A), np.asarray(ss.B), np.asarray(ss.C)
    nst = Am.shape[0]
    if t_start_s is None:
        if nst:
            sigma = float(np.min(-np.linalg.eigvals(Am).real))
            t0 = TRANSIENT_DECAY / sigma
        else:
            t0 = 0.0
    else:
        t0 = _real_scalar(t_start_s, "t_start_s", allow_neg=False)
    t = t0 + np.arange(n, dtype=float) / fs
    s = 1.0 if not inv else -1.0
    theta0 = 2.0 * math.pi * f * t0 + ph
    k = np.arange(n, dtype=float)
    # (a) unfiltered samples vs the alias tone
    x_out = A * np.cos(2.0 * math.pi * f * t + ph)
    x_al = A * np.cos(2.0 * math.pi * fa * k / fs + s * theta0)
    diff_a = float(np.max(np.abs(x_out - x_al)))
    round_a = A * EPS * (2.0 * math.pi * f * float(np.max(np.abs(t))) + abs(ph))
    # (b) exact analog response (state space), sampled
    w = 2.0 * math.pi * f
    if nst:
        R = np.linalg.solve(1j * w * np.eye(nst) - Am, Bm.astype(complex))
        H_ss = complex(Cm @ R) + ss.D
        v = _expm(Am * t0) @ R
        Phi = _expm(Am / fs)
        tr = np.empty(n, complex)
        for i in range(n):
            tr[i] = Cm @ v
            v = Phi @ v
    else:
        H_ss = complex(ss.D)
        tr = np.zeros(n, complex)
    c = A * np.exp(1j * ph)
    y_ss = A * abs(H_ss) * np.cos(w * t + ph + math.atan2(H_ss.imag, H_ss.real))
    y_tr = -np.real(c * tr)
    y = y_ss + y_tr
    r = _cas.chain_response(ch, [f, fa], plane)
    hmag, hph, hmag_a = float(np.abs(r.h[0])), float(r.phase_rad[0]), float(np.abs(r.h[1]))
    pred = A * hmag * np.cos(2.0 * math.pi * fa * k / fs + s * (theta0 + hph))
    dev_b = float(np.max(np.abs(y - pred)))
    tr_b = float(np.max(np.abs(y_tr)))
    M = np.column_stack([np.cos(2.0 * math.pi * fa * k / fs), np.sin(2.0 * math.pi * fa * k / fs)])
    coef, *_ = np.linalg.lstsq(M, y, rcond=None)
    fit_amp = float(math.hypot(coef[0], coef[1]))
    # (c) digital filter after sampling: alias sequence vs true in-band tone at f_a
    d_al = digital_filter(bd, ad, x_out)
    d_true = digital_filter(bd, ad, x_al)
    diff_c = float(np.max(np.abs(d_al - d_true)))
    rms_al = float(np.sqrt(np.mean(d_al ** 2)))
    rms_true = float(np.sqrt(np.mean(d_true ** 2)))
    dig_db = 20.0 * math.log10(rms_true / rms_al) if rms_al > 0.0 and rms_true > 0.0 else math.nan
    ana_db = 20.0 * math.log10(hmag_a / hmag) if hmag > 0.0 else math.inf
    return AliasingDemo(fs, f, fa, zone, inv, A, ph, _ro(t), theta0, _ro(x_out), _ro(x_al), diff_a, round_a, _ro(y),
                        _ro(y_tr), _ro(pred), dev_b, tr_b, hmag, hph, hmag_a, A * hmag, fit_amp, _ro(bd), _ro(ad),
                        d_al, d_true, diff_c, ana_db, dig_db, plane)
