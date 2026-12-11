"""Stage 7 - integrated sampling and quantization (increment 7.2): the Stage 6 output sampled at t_k = t0 + k / f_s and
quantized by the ideal 7.1 quantizer (fmcwsim.adc). SYNTHETIC.

Plan: docs/reviews/7.0_stage7_plan.md (increment 7.2); record: build_stage7/7.2/IMPLEMENTATION_NOTES.md.

One entry point, `simulate(cfg6, fs, n, t0, adc_cfg)`. Like stage5.simulate and stage6.simulate it only COMPOSES blocks
that already exist and contains no scientific algorithm of its own:

    t_k  = t0 + k / f_s, k = 0 ... n-1       (the SAME float expression as if_aaf.ideal_sample)
    r6   = stage6.simulate(cfg6, t)           the Stage 6 output EVALUATED AT THE SAMPLE INSTANTS: the ideal
                                              instantaneous sampler applied to the Stage 6 propagation, accurate to the
                                              certified analog_error_bound_max_v ONLY (Stage 6 composes the analog
                                              chain; aliasing happens here, at the sampler, and nowhere else)
    real: adc.quantize_stage6_output(r6, adc_cfg)                      on r6.output_v
    I/Q : adc.quantize(r6.deterministic.i.output_v, adc_i, t_s=t) and
          adc.quantize(r6.deterministic.q.output_v, adc_q, t_s=t)      two independent real ADCs
    report: Nyquist status from the Stage 6 fb_max (if_aaf.BeatBudget), alias table rows (Stage 6 alias_table, each tone
            row re-checked against if_aaf.alias_frequency), folded-noise fraction (Stage 6 fold), sampling limits and
            provenance.

SUPPORTED ROUTES (anything else is REFUSED, naming the parameter, by `Stage7Refusal.parameter`):
    Stage 6 result with a real output_v (every real-channel route and the CW respiration routes)  -> "real"
    Stage 6 result of a Stage 5 I/Q scene (route 6.3 filter_iq; output_v is None)                  -> "iq"
        adc_cfg = one adc.ADCConfig (used for both channels) or a pair (adc_i, adc_q) of ADCConfig.
NOT supported: cfg6.realization (a seeded noisy realization is Stage 7.3), a pair of ADC configurations for a real
route, cfg6.aaf whose fs_hz differs from the f_s of this call (the alias table would describe another sampler), a
declared_fb_max_hz where Stage 6 already provides f_b,max, masked samples with masked_policy 'refuse'.

WHAT IS GUARANTEED AND WHAT IS NOT (the Nyquist check). f_s >= 2 f_b,max is a condition on the BEAT FREQUENCY of the
in-range point targets of the scene (a DERIVED triangle-inequality bound, real channel). It does NOT guarantee that every
component is alias-free: transition-interval beats, beyond-range echoes, feedthrough (~f0), the sum region (~2 f0),
leakage tones, noise above f_s/2 and I/Q image content are outside it; the analog chain attenuates them by a FINITE
|H(f)| only (alias table rows; fold fraction). The exact list is NOT_GUARANTEED and is repeated in `report()`.

ACCURACY OF THE SAMPLES. x_v equals the TRUE analog chain output only to analog_error_bound_max_v, which is large when f_s
is not much larger than the signal / chain frequencies (example, LP500 chain, t0 = 3 ms, f_s = 1300 Hz: certified bound
19.8 V, actual error 3.18 V against an independent scipy lsim, i.e. 53 % of the 6.02 V tone). Stage 6 refuses such a
bound above cfg6.output_tolerance_v (default 0.05 V: it refuses f_s = 1300 Hz and 5000 Hz with that chain), so a study of
aliasing through a REAL low-pass chain at a coarse f_s needs the caller to OVERRIDE cfg6.output_tolerance_v; the bound is
then reported per channel (bound_over_half_lsb) and a warning is raised when it exceeds Delta / 2. A unity chain has a
negligible bound (~1e-11 V) and is the exact-aliasing case.

LITERATURE STATUS (docstring text only; build_stage7/lit/LITERATURE_STATUS.md; paraphrase and page numbers, no text copied).
Qualitative support for the sampling statements, CONFIRMED in the text layer: Jankiraman, FMCW Radar Design, PDF p. 220
(Nyquist theorem, Fs/2, first Nyquist zone) and PDF p. 222 (folding about Fs/2; a filter ahead of the ADC is needed to remove
other-zone content); Mahafza, PDF p. 223 (spectrum replicas overlap when the sampling period exceeds 1/(2B)). Mahafza
PDF p. 155 (A/D noise q^2/12, prose) corroborates the uniform-error power; its equation glyphs are NEEDS_VISUAL_VERIFICATION and
unused. Richards App. B.2.2 (B.27)-(B.31) are CONFIRMED visually (PDF pp. 847-849), (B.32) is confirmed as printed with an
unresolved 9.54 dB sign discrepancy and is not used; neither is needed by this increment (they belong to 7.3 / 7.4). None of
these sources guarantees that noise, leakage or I/Q images are alias-free: that is the MODEL limitation reported here.

MODEL claims (never measured ADC performance): the uniform-error power Delta^2 / 12 (variance of a uniform variable on
[-Delta/2, Delta/2], DERIVED in 7.1) holds only under the hypotheses of HYPOTHESES (error uniform, independent of the
signal, uncorrelated from sample to sample, input spanning many LSB and not synchronised with the sampling, no
saturation); the additive independent total sigma^2 + Delta^2 / 12 needs the quantization error independent of the
analog noise and is Stage 7.3, not evaluated here.

Not in 7.2: jitter, aperture, DNL / INL, offset, gain error, dither, ENOB, ADC thermal noise, digital filtering,
FFT / estimation / detection (Stage 8). The laboratory ADC (V_ref, N, f_s, range) is UNKNOWN: every value is an EXAMPLE.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from . import adc as _adc
from . import if_aaf as _aaf
from . import provenance as _prov
from . import stage6 as _s6

LABEL = "SYNTHETIC"
ROUTES = ("real", "iq")
MASKED_POLICIES = ("refuse", "flag")
MAX_SAMPLES = 1 << 21        # modelling / memory bound on n (not a hardware statement)
NYQUIST_STATUSES = ("SATISFIED", "VIOLATED", "NOT_EVALUATED")

SCOPE = ("sampling and ideal quantization of the Stage 6 output: Stage 6 evaluated at t0 + k / f_s (ideal instantaneous "
         "sampler) and quantized by the 7.1 ideal quantizer; real channel or two independent real ADCs (I / Q); "
         "composition only; no jitter, aperture, DNL / INL, offset, gain error, dither, ENOB; no FFT / estimation "
         "(Stage 8); laboratory ADC UNKNOWN")
VALIDITY_NOTE = ("SYNTHETIC. The samples are the Stage 6 output at the instants t0 + k / f_s with the analog chain at "
                 "REST at t0 (warm-up counted in n_warm_up) and carry the certified Stage 6 output_error_bound_v "
                 "(analog_error_bound_max_v); the codes are those of the ideal 7.1 quantizer. Delta^2 / 12 is a MODEL "
                 "value (HYPOTHESES). f_s >= 2 f_b,max does not make every component alias-free (NOT_GUARANTEED). "
                 "V_ref, N and f_s are EXAMPLES; no hardware claim; not a measurement")

NOT_GUARANTEED = (
    "f_s >= 2 f_b,max is a condition on the beat frequency of the in-range point targets only (f_b,max = |S| max|D| + "
    "|f_D|max + guard, a DERIVED triangle-inequality bound for the real channel); it says nothing about any other "
    "spectral component.",
    "Out-of-band deterministic components are NOT covered: transition-interval beats (~B), beyond-range echoes, "
    "LO / RF feedthrough (~f0) and the sum region (~2 f0) lie outside f_b,max; each aliases if its frequency exceeds "
    "f_s / 2 and is attenuated only by the finite |H(f)| of the analog chain (alias_rows, when cfg6.aaf declares "
    "them). The u / s regions are not even present in output_v of the 6.3 real-channel route (see route_note).",
    "Noise is not band-limited by the check: white noise above f_s / 2 folds into [0, f_s / 2] with the finite "
    "attenuation of the chain. fold_fraction is a chain property for a one-sided WHITE input at the MIXER plane, not "
    "the fold fraction of the scene's own noise; 1/f noise, TX / LO phase noise and leakage-path noise are excluded "
    "by Stage 6.",
    "Leakage tones, DC and (I/Q) image content are not part of f_b,max. For I/Q each of i and q is a REAL channel "
    "sampled at f_s with the same criterion; the image at -f_b of a mismatched pair is inside [0, f_s / 2] only when "
    "|f_b| < f_s / 2; Stage 6 refuses the AAF analysis of an I/Q scene, so f_b,max, the alias table and the fold "
    "fraction are NOT_EVALUATED unless f_b,max is declared by the caller (declared_fb_max_hz, not derived).",
    "A finite analog anti-alias attenuation never removes aliasing, it only lowers the amplitude of the folded "
    "component; digital filtering after sampling cannot undo it.",
    "At f_s = 2 f_b,max exactly, a tone at f_s / 2 is sampled with a phase-dependent amplitude (A cos(theta) (-1)^k); "
    "if_aaf.alias_frequency places f = f_s / 2 in Nyquist zone 2 (alias f_s / 2): the boundary is not a safe design "
    "point.",
    "The Stage 6 samples are evaluated with the chain at rest at t0 (warm-up flagged), on a grid that is also the "
    "Stage 6 propagation grid: their accuracy is the certified output_error_bound_v (analog_error_bound_max_v), "
    "which is large when f_s is not much larger than the signal frequencies and which Stage 6 refuses above "
    "cfg6.output_tolerance_v (the caller must override that tolerance to study a real low-pass chain at a coarse "
    "f_s). x_v is the ideal sampler applied to the Stage 6 propagation, accurate to that bound only. A bound larger "
    "than Delta / 2 means individual codes are NOT certified.",
    "Not modelled: sampling-clock jitter, aperture, DNL / INL, offset, gain error, dither, ENOB, ADC thermal "
    "noise; the laboratory ADC is UNKNOWN.",
)
HYPOTHESES = MappingProxyType({
    "uniform_noise_power_v2": ("MODEL (DERIVED variance of a uniform variable on [-Delta/2, Delta/2]): requires the "
                               "quantization error uniform, independent of the signal and uncorrelated from sample to "
                               "sample, the input spanning many LSB and not synchronised with the sampling, and no "
                               "saturation (n_saturated = 0). It fails for constant, very small or "
                               "periodic-commensurate inputs and under saturation."),
    "additive_total_noise": ("MODEL, NOT evaluated in 7.2 (Stage 7.3): sigma^2 + Delta^2 / 12 needs the quantization "
                             "error independent of the analog noise."),
    "samples": ("deterministic_value: Stage 6 output at the instants; a deterministic output is NOT a noisy "
                "measurement; the certified bound is analog_error_bound_max_v."),
    "nyquist": ("DERIVED bound-based criterion on f_b,max (Stage 6 fb_max, or DECLARED by the caller); see "
                "NOT_GUARANTEED."),
    "alias_rows": ("deterministic_value: exact fold of if_aaf.alias_frequency of the declared components; the "
                   "attenuation of each row is the finite |H| of the chain (Stage 6 alias_table)."),
    "fold_fraction": ("deterministic_value / estimate (Stage 6 NoiseFold): white one-sided input at the mixer plane; "
                      "a chain property."),
})
UNITS = MappingProxyType({
    "t_s": "s", "fs_hz": "Hz", "n": "1 (samples)", "t0_s": "s", "x_v": "V", "codes": "1 (integer code)",
    "level_v": "V", "error_v": "V", "analog_error_bound_max_v": "V", "fb_max_hz": "Hz",
    "nyquist_rate_min_hz": "Hz (samples/s)", "margin_ratio": "1 (f_s / (2 f_b,max))", "alias_hz": "Hz",
    "uniform_noise_power_v2": "V^2", "span_lsb": "1 (LSB)", "fold_fraction": "1"})
KINDS = MappingProxyType({
    "grid": "coordinate", "stage6": "deterministic_value (Stage 6 result, unchanged)",
    "x_v": "deterministic_value", "codes": "deterministic_value", "level_v": "deterministic_value",
    "error_v": "deterministic_value", "saturated": "deterministic_value",
    "analog_error_bound_max_v": "bound (Stage 6 certified)", "nyquist": "indicator (DERIVED criterion)",
    "alias_rows": "deterministic_value (exact fold) / deterministic_transfer (attenuation)",
    "fold": "deterministic_transfer / estimate (Stage 6 NoiseFold)",
    "uniform_noise_power_v2": "model_prediction", "limits": "parameter", "provenance": "indicator"})
CONVENTIONS = MappingProxyType({
    "instants": "t_k = t0 + k / f_s, k = 0 ... n-1, float64, expression of if_aaf.ideal_sample; strictly increasing",
    "sampler": "ideal instantaneous sampler applied to the Stage 6 propagation: Stage 6 evaluated at t_k, accurate to "
               "analog_error_bound_max_v (no aperture, no jitter)",
    "quantizer": "fmcwsim.adc ideal mid-tread quantizer (7.1), unchanged; codes int64, level = code * Delta",
    "iq": "i and q are quantized by two independent real ADCs from deterministic.i.output_v / .q.output_v",
    "masked": "masked_policy 'refuse' (default) refuses non-finite Stage 6 samples; 'flag' quantizes the finite ones "
              "only: codes = 0 and level / error = NaN at the masked instants are PLACEHOLDERS, valid = False",
    "nyquist": "status SATISFIED if f_s >= 2 f_b,max, VIOLATED otherwise, NOT_EVALUATED without an f_b,max; "
               "strict = f_s > 2 f_b,max; at_boundary = f_s == 2 f_b,max (status stays SATISFIED, but the amplitude of "
               "a tone at f_b,max = f_s/2 is phase dependent: warning + reason)",
    "alias": "if_aaf conventions: zone k = [(k-1) f_s/2, k f_s/2), f = m f_s/2 in zone m + 1; even zones inverted",
})
_LIMITS = MappingProxyType({
    "n": f"integer, 1 <= n <= {MAX_SAMPLES} (modelling / memory bound)",
    "fs": "finite real > 0 (Hz); the grid t0 + k / f_s must be finite and strictly increasing in float64",
    "t0": "finite real (s); out-of-domain instants are masked by Stage 5/6, see masked_policy",
    "adc_cfg": "adc.ADCConfig (real); ADCConfig or a pair (adc_i, adc_q) for I/Q; n_bits 1..30 (7.1)",
    "masked_policy": f"one of {MASKED_POLICIES}",
    "cfg6.aaf.fs_hz": "must equal fs when cfg6.aaf is given",
    "cfg6.realization": "refused (noisy realizations: Stage 7.3)",
    "declared_fb_max_hz": "finite real >= 0 with declared_fb_max_hz / fs < 2**50 (zone index representable in "
                          "if_aaf.alias_frequency); only where Stage 6 gives no f_b,max",
})


WARM_UP_COUPLING_NOTE = ("warm-up flag (VAL678-F3): an INDICATOR t < t0 + tau_mem(epsilon) with epsilon = cfg6.output_tolerance_v (6.2a / 6.2b blocks) or "
                         "cfg6.warm_up_epsilon_v (6.3 blocks; default output_tolerance_v). Raising the tolerance above the certified bound (the documented "
                         "Stage 7 workflow) raises epsilon: n_warm_up = 0 then does NOT mean that the start-up transient of the chain at rest is absent")


class Stage7Refusal(ValueError):
    """A case Stage 7.2 does not support or an invalid parameter. `parameter` names the offending parameter."""

    def __init__(self, parameter: str, message: str):
        super().__init__(f"{parameter}: {message}")
        self.parameter = parameter


def _ro(a):
    a = np.array(a, copy=True)
    a.setflags(write=False)
    return a


def _real(x, name, *, positive=False, nonneg=False):
    if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise Stage7Refusal(name, f"must be a finite real number, got {x!r}")
    v = float(x)
    if not math.isfinite(v):
        raise Stage7Refusal(name, f"must be finite, got {x!r}")
    if positive and not v > 0.0:
        raise Stage7Refusal(name, f"must be > 0, got {x!r}")
    if nonneg and v < 0.0:
        raise Stage7Refusal(name, f"must be >= 0, got {x!r}")
    return v


# ------------------------------------------------------------------------------------------------------ result types
@dataclass(frozen=True)
class SamplingGrid:
    """The instant grid t_k = t0 + k / f_s (float64, the expression of if_aaf.ideal_sample). SYNTHETIC."""
    fs_hz: float
    n: int
    t0_s: float
    t_s: np.ndarray
    formula: str = CONVENTIONS["instants"]


@dataclass(frozen=True)
class NyquistReport:
    """Whether f_s >= 2 f_b,max. status SATISFIED / VIOLATED / NOT_EVALUATED (never hidden); fb_max_source says
    where f_b,max comes from; fb_max_alias is if_aaf.alias_frequency(f_b,max, f_s) (alias == f_b,max exactly when the
    beat is inside [0, f_s/2]); not_guaranteed repeats what the check does NOT cover. DERIVED indicator."""
    status: str
    fs_hz: float
    fb_max_hz: float
    fb_max_source: str
    nyquist_rate_min_hz: float
    margin_ratio: float
    strict: object
    at_boundary: object
    fb_max_alias: object
    reason: str
    not_guaranteed: tuple = NOT_GUARANTEED


@dataclass(frozen=True)
class AliasRowSummary:
    """One declared out-of-band component of the Stage 6 alias table seen from the sampler. For a tone row alias_hz /
    zone / inverted come from if_aaf.alias_frequency and `matches_stage6_row` states that the Stage 6 row agrees
    (exact equality); for a band row alias_hz is NaN and alias_intervals_hz is the Stage 6 image of the band."""
    name: str
    source: str
    f_lo_hz: float
    f_hi_hz: float
    is_tone: bool
    zone_lo: int
    zone_hi: int
    alias_hz: float
    inverted: object
    alias_intervals_hz: tuple
    attenuation_db: float
    aliased_amplitude_v: float
    aliased_into_band: bool
    direct_in_band: bool
    matches_stage6_row: bool


@dataclass(frozen=True)
class ChannelResult:
    """One real ADC channel ('real', 'i' or 'q'). x_v (V, Stage 6 samples, NaN where masked), valid (False where
    masked), codes / level_v / error_v / saturated at full length (PLACEHOLDERS 0 / NaN / NaN / False where invalid),
    adc_output = the unchanged adc.ADCOutput of the VALID samples (its t_s is their instants). analog_error_bound_max_v:
    max Stage 6 output_error_bound_v over the valid samples (V, certified; undefined entries skipped, NaN = UNKNOWN when
    none is defined, with a warning); bound_over_half_lsb = that / (Delta/2);
    n_warm_up: valid samples flagged warm-up by Stage 6 (rest start at t0; None if the block has no flag).
    uniform_noise_power_v2: MODEL Delta^2 / 12 (HYPOTHESES); span_lsb = (max - min) / Delta of the valid samples."""
    name: str
    adc_config: _adc.ADCConfig
    x_v: np.ndarray
    valid: np.ndarray
    codes: np.ndarray
    level_v: np.ndarray
    error_v: np.ndarray
    saturated: np.ndarray
    adc_output: _adc.ADCOutput
    n_valid: int
    n_masked: int
    n_saturated: int
    n_warm_up: object
    analog_error_bound_max_v: float
    bound_over_half_lsb: float
    uniform_noise_power_v2: float
    span_lsb: float


@dataclass(frozen=True)
class Stage7Result:
    """Integrated 7.2 result. stage6 is the unchanged Stage 6 result at the instants; channels the ADC channels
    ('real' or 'i', 'q'); nyquist the Nyquist report; alias_rows / alias_table / fold the aliasing report (None /
    empty with the reason in `statuses` when cfg6.aaf is not given); sampling_limits, provenance, hypotheses,
    not_guaranteed; warnings lists every condition that must not be overlooked (VIOLATED Nyquist, saturation, masked
    samples, bound above half an LSB). SYNTHETIC."""
    route: str
    grid: SamplingGrid
    cfg6: object
    stage6: object
    channels: tuple
    nyquist: NyquistReport
    alias_rows: tuple
    alias_table: object
    fold: object
    statuses: MappingProxyType
    warnings: tuple
    sampling_limits: MappingProxyType
    provenance: MappingProxyType
    hypotheses: MappingProxyType = HYPOTHESES
    not_guaranteed: tuple = NOT_GUARANTEED
    units: MappingProxyType = UNITS
    kinds: MappingProxyType = KINDS
    conventions: MappingProxyType = CONVENTIONS
    label: str = LABEL
    scope: str = SCOPE
    validity_note: str = VALIDITY_NOTE

    def channel(self, name: str) -> ChannelResult:
        for c in self.channels:
            if c.name == name:
                return c
        raise KeyError(f"no channel {name!r}; channels: {[c.name for c in self.channels]}")

    @property
    def pair_valid(self):
        """Samples where every channel is valid."""
        v = self.channels[0].valid
        for c in self.channels[1:]:
            v = v & c.valid
        return v

    def report(self) -> str:
        """Plain-text report: grid, Nyquist status, alias rows, fold fraction, per-channel quantization, warnings,
        NOT_GUARANTEED and provenance. Nothing is omitted when a status is VIOLATED or NOT_EVALUATED."""
        g, nq = self.grid, self.nyquist
        out = [f"Stage 7.2 sampling and quantization [{self.label}] route={self.route}",
               f"grid: f_s = {g.fs_hz:.9g} Hz, n = {g.n}, t0 = {g.t0_s:.9g} s ({g.formula})",
               f"Nyquist: {nq.status}; f_b,max = {nq.fb_max_hz:.9g} Hz ({nq.fb_max_source}); 2 f_b,max = "
               f"{nq.nyquist_rate_min_hz:.9g} Hz; f_s / (2 f_b,max) = {nq.margin_ratio:.9g}; {nq.reason}"]
        for k, v in self.statuses.items():
            out.append(f"status[{k}]: {v}")
        for r in self.alias_rows:
            out.append(f"alias row {r.name!r} ({r.source}): f = [{r.f_lo_hz:.9g}, {r.f_hi_hz:.9g}] Hz, zones "
                       f"{r.zone_lo}..{r.zone_hi}, alias {r.alias_hz:.9g} Hz, inverted {r.inverted}, attenuation "
                       f"{r.attenuation_db:.6g} dB, aliased into band {r.aliased_into_band}")
        if self.fold is not None:
            out.append(f"folded-noise fraction (white input at the mixer plane, chain property): "
                       f"{self.fold.fold_fraction:.6g}")
        for c in self.channels:
            out.append(f"channel {c.name}: N = {c.adc_config.n_bits}, V_ref = {c.adc_config.v_ref_v:.9g} V "
                       f"({c.adc_config.input_range}), Delta = {c.adc_config.step_v:.9g} V; valid {c.n_valid}, masked "
                       f"{c.n_masked}, saturated {c.n_saturated}, warm-up {c.n_warm_up}; Stage 6 bound "
                       f"{c.analog_error_bound_max_v:.6g} V ({c.bound_over_half_lsb:.6g} x Delta/2); MODEL Delta^2/12 "
                       f"= {c.uniform_noise_power_v2:.6g} V^2")
        out.append(WARM_UP_COUPLING_NOTE)
        for w in self.warnings:
            out.append("WARNING: " + w)
        out.append("NOT GUARANTEED:")
        out.extend("  - " + s for s in self.not_guaranteed)
        out.append("MODEL hypotheses:")
        out.extend(f"  - {k}: {v}" for k, v in self.hypotheses.items())
        out.append("provenance:")
        out.extend(f"  - {k}: {v}" for k, v in self.provenance.items())
        out.append(self.validity_note)
        return "\n".join(out)


# ---------------------------------------------------------------------------------------------------- composition
def _adc_configs(route, adc_cfg):
    if route == "real":
        if not isinstance(adc_cfg, _adc.ADCConfig):
            raise Stage7Refusal("adc_cfg", "a real-channel Stage 6 route needs ONE adc.ADCConfig (a pair is only for "
                                           "an I/Q scene)")
        return {"real": adc_cfg}
    if isinstance(adc_cfg, _adc.ADCConfig):
        return {"i": adc_cfg, "q": adc_cfg}
    if (isinstance(adc_cfg, (tuple, list)) and len(adc_cfg) == 2
            and all(isinstance(a, _adc.ADCConfig) for a in adc_cfg)):
        return {"i": adc_cfg[0], "q": adc_cfg[1]}
    raise Stage7Refusal("adc_cfg", "an I/Q scene needs one adc.ADCConfig or a pair (adc_i, adc_q) of adc.ADCConfig")


def _block(route_name, det):
    """The block result that holds output_v with its bound and warm-up flag (as stage6._det_object)."""
    if route_name in (_s6.ROUTE_62B, _s6.ROUTE_62B_RESP):
        return det.filtered
    return det


def _channel(name, x, t, cfg, policy, block, result):
    x = np.asarray(x, dtype=float)
    if x.shape != t.shape:
        raise Stage7Refusal("n", f"Stage 6 channel {name!r} has shape {x.shape}, expected {t.shape}")
    valid = np.isfinite(x)
    n_valid = int(np.count_nonzero(valid))
    n_masked = x.size - n_valid
    if n_masked:
        if policy == "refuse":
            raise Stage7Refusal("masked_policy", f"{n_masked} of {x.size} Stage 6 samples of channel {name!r} are "
                                "masked (non-finite: out of domain, undefined or uncertain); use masked_policy='flag' "
                                "to quantize the finite ones and flag the others, or change t0 / n")
        if n_valid == 0:
            raise Stage7Refusal("t0", f"every Stage 6 sample of channel {name!r} is masked; nothing to quantize")
        out = _adc.quantize(x[valid], cfg, t_s=t[valid])
    elif name == "real":
        out = _adc.quantize_stage6_output(result, cfg)       # the 7.1 entry point for a Stage 6 real output, unchanged
    else:
        out = _adc.quantize(x, cfg, t_s=t)
    codes = np.zeros(x.shape, dtype=np.int64)
    level = np.full(x.shape, np.nan)
    err = np.full(x.shape, np.nan)
    sat = np.zeros(x.shape, dtype=bool)
    codes[valid], level[valid], err[valid], sat[valid] = out.codes, out.level_v, out.error_v, out.saturated
    b = getattr(block, "output_error_bound_v", None)
    bmax = math.nan
    if b is not None:
        bv = np.asarray(b, dtype=float)[valid]
        bv = bv[~np.isnan(bv)]
        if bv.size:
            bmax = float(np.max(bv))
    w = getattr(block, "warm_up", None)
    n_warm = None if w is None else int(np.count_nonzero(np.asarray(w, dtype=bool) & valid))
    xv = x[valid]
    return ChannelResult(name, cfg, _ro(x), _ro(valid), _ro(codes), _ro(level), _ro(err), _ro(sat), out, n_valid,
                         n_masked, out.n_saturated, n_warm, bmax, bmax / (0.5 * cfg.step_v),
                         _adc.uniform_noise_power_v2(cfg), float((np.max(xv) - np.min(xv)) / cfg.step_v))


def _alias_rows(table, fs):
    rows = []
    for r in table.rows:
        lo = _aaf.alias_frequency(r.f_lo_hz, fs)
        hi = _aaf.alias_frequency(r.f_hi_hz, fs)
        if r.is_tone:
            alias, inv = float(lo.alias_hz), bool(lo.inverted)
            match = (alias == float(r.alias_frequency_hz) and int(lo.zone) == int(r.zone_lo)
                     and int(hi.zone) == int(r.zone_hi))
        else:
            alias, inv = math.nan, None
            match = int(lo.zone) == int(r.zone_lo) and int(hi.zone) == int(r.zone_hi)
        rows.append(AliasRowSummary(r.name, r.source, float(r.f_lo_hz), float(r.f_hi_hz), bool(r.is_tone),
                                    int(r.zone_lo), int(r.zone_hi), alias, inv, tuple(r.alias_intervals_hz),
                                    float(r.attenuation_db), float(r.aliased_amplitude_v), bool(r.aliased_into_band),
                                    bool(r.direct_in_band), bool(match)))
    return tuple(rows)


def _check_zone_ratio(f, fs, parameter, what):
    """if_aaf.alias_frequency needs f / f_s < 2**50 (the zone index must be exactly representable) and the Nyquist rate
    2 f must be a finite float: refuse by name instead of letting its ValueError leak (or an infinite 2 f_b,max)."""
    if not (f / fs < _aaf.ZONE_RATIO_MAX and math.isfinite(2.0 * f)):
        raise Stage7Refusal(parameter, f"{what} = {f!r} Hz over f_s = {fs!r} Hz is not representable: the ratio must "
                            "be < 2**50 (Nyquist zone index exactly representable in if_aaf.alias_frequency) and "
                            "2 f_b,max finite; reduce it or raise fs")


def _nyquist(fs, budget, declared):
    if budget is not None:
        fb, src = float(budget.fb_max_hz), "Stage 6 fb_max (if_aaf.BeatBudget, DERIVED)"
        # a declared value was checked in simulate() before any computation; Stage 6 itself refuses its own alias
        # table beyond the same ratio, this is the defensive guard of the Stage 6 value
        _check_zone_ratio(fb, fs, "fs", "Stage 6 f_b,max")
    elif declared is not None:
        fb, src = float(declared), "DECLARED by the caller (declared_fb_max_hz; not derived by the simulator)"
    else:
        return NyquistReport("NOT_EVALUATED", fs, math.nan, "NOT_EVALUATED", math.nan, math.nan, None, None, None,
                             "no f_b,max: cfg6.aaf with range_of_interest_m gives it for a real scene (Stage 6 "
                             "fb_max); I/Q scenes need declared_fb_max_hz")
    need = 2.0 * fb
    ok = fs >= need
    al = _aaf.alias_frequency(fb, fs)
    reason = ("f_s >= 2 f_b,max: the beat of every in-range target lies in [0, f_s/2] (other components: see "
              "not_guaranteed)" if ok else
              "f_s < 2 f_b,max: the target beats ABOVE f_s/2 ALIAS (f_b,max folds to "
              f"{float(al.alias_hz):.9g} Hz, Nyquist zone {int(al.zone)}); the codes below are those of the aliased "
              "signal")
    if ok and fs == need:
        reason += ("; AT THE BOUNDARY f_s == 2 f_b,max: a tone at f_b,max = f_s/2 is sampled with an amplitude that "
                   "depends on its phase (A cos(theta) (-1)^k, it can vanish: all codes 0); only f_s > 2 f_b,max is "
                   "safe (if_aaf convention), so SATISFIED here is the non-strict inequality only")
    return NyquistReport("SATISFIED" if ok else "VIOLATED", fs, fb, src, need,
                         fs / need if need > 0.0 else math.inf, bool(fs > need), bool(fs == need), al, reason)


def simulate(cfg6, fs, n, t0, adc_cfg, *, masked_policy: str = "refuse", declared_fb_max_hz=None) -> Stage7Result:
    """Sample and quantize the Stage 6 output of cfg6 at t_k = t0 + k / f_s (k = 0 ... n-1). Real route: one
    adc.ADCConfig; I/Q route: one ADCConfig or (adc_i, adc_q). Reports Nyquist status, alias table rows, folded-noise
    fraction, limits and provenance; f_s < 2 f_b,max is reported (status VIOLATED + warning), never refused or hidden.
    Refusals (Stage7Refusal, `.parameter`) before any computation: invalid fs / n / t0 / adc_cfg / masked_policy /
    declared_fb_max_hz (including declared_fb_max_hz / fs >= 2**50), cfg6.realization, cfg6.aaf.fs_hz != fs, a declared f_b,max where Stage 6 provides one. Stage 6
    refusals propagate unchanged. SYNTHETIC."""
    if not isinstance(cfg6, _s6.Stage6Config):
        raise Stage7Refusal("cfg6", "must be a stage6.Stage6Config")
    fs = _real(fs, "fs", positive=True)
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or not 1 <= int(n) <= MAX_SAMPLES:
        raise Stage7Refusal("n", f"must be an integer in [1, {MAX_SAMPLES}], got {n!r}")
    n = int(n)
    t0 = _real(t0, "t0")
    if masked_policy not in MASKED_POLICIES:
        raise Stage7Refusal("masked_policy", f"must be one of {MASKED_POLICIES}, got {masked_policy!r}")
    if declared_fb_max_hz is not None:
        declared_fb_max_hz = _real(declared_fb_max_hz, "declared_fb_max_hz", nonneg=True)
        _check_zone_ratio(declared_fb_max_hz, fs, "declared_fb_max_hz", "declared f_b,max")
    if cfg6.realization is not None:
        raise Stage7Refusal("cfg6.realization", "7.2 quantizes the deterministic Stage 6 output only; a seeded noisy "
                            "realization (observable_if) is Stage 7.3 and would be ignored")
    aaf = cfg6.aaf
    if aaf is not None and float(aaf.fs_hz) != fs:
        raise Stage7Refusal("cfg6.aaf.fs_hz", f"{aaf.fs_hz!r} differs from fs = {fs!r}: the alias table and fold "
                            "fraction would describe another sampler; set them equal")
    if declared_fb_max_hz is not None and aaf is not None and aaf.range_of_interest_m is not None:
        raise Stage7Refusal("declared_fb_max_hz", "Stage 6 already provides f_b,max (cfg6.aaf.range_of_interest_m); "
                            "the declared value would be ignored")
    plan = _s6.plan_route(cfg6)
    route = "iq" if plan["deterministic"] == _s6.ROUTE_63_IQ else "real"
    cfgs = _adc_configs(route, adc_cfg)
    t = t0 + np.arange(n, dtype=float) / fs                 # the expression of if_aaf.ideal_sample
    if not (np.all(np.isfinite(t)) and (n == 1 or np.all(np.diff(t) > 0.0))):
        raise Stage7Refusal("t0", "the instants t0 + k / f_s are not finite and strictly increasing in float64 "
                            f"(t0 = {t0!r}, fs = {fs!r}, n = {n}); reduce |t0| / fs or n")
    r6 = _s6.simulate(cfg6, t)
    if not np.array_equal(np.asarray(r6.t_s), t):
        raise Stage7Refusal("t0", "Stage 6 returned instants that differ from t0 + k / f_s")
    det = r6.deterministic
    if route == "real":
        if r6.output_v is None:
            raise Stage7Refusal("cfg6", "this Stage 6 result has no real output_v and is not an I/Q scene")
        chans = (_channel("real", r6.output_v, t, cfgs["real"], masked_policy, _block(plan["deterministic"], det), r6),)
    else:
        chans = (_channel("i", det.i.output_v, t, cfgs["i"], masked_policy, det.i, r6),
                 _channel("q", det.q.output_v, t, cfgs["q"], masked_policy, det.q, r6))
    nq = _nyquist(fs, r6.fb_max, declared_fb_max_hz)
    statuses = {}
    if r6.alias_table is not None:
        rows = _alias_rows(r6.alias_table, fs)
        statuses["alias_rows"] = "EVALUATED (Stage 6 alias_table; tone rows re-checked against if_aaf.alias_frequency)"
    else:
        rows = ()
        statuses["alias_rows"] = ("NOT_EVALUATED: cfg6.aaf not given (no declared out-of-band components)"
                                  + ("; Stage 6 does not analyse an I/Q scene's aliasing" if route == "iq" else ""))
    statuses["fold_fraction"] = ("EVALUATED (Stage 6 noise_fold_fraction, white input at the mixer plane)"
                                 if r6.fold is not None else "NOT_EVALUATED: cfg6.aaf not given")
    statuses["nyquist"] = (nq.status + (": " + nq.reason if nq.status == "NOT_EVALUATED" else "")
                           + (" (AT BOUNDARY: amplitude phase dependent)" if nq.at_boundary else ""))
    warns = []
    if nq.status == "VIOLATED":
        warns.append(f"NYQUIST VIOLATED: f_s = {fs:.9g} Hz < 2 f_b,max = {nq.nyquist_rate_min_hz:.9g} Hz; target "
                     "beats above f_s/2 alias into [0, f_s/2]")
    if nq.status == "NOT_EVALUATED":
        warns.append("Nyquist NOT_EVALUATED: " + nq.reason)
    if nq.at_boundary:
        warns.append(f"NYQUIST AT BOUNDARY: f_s = {fs:.9g} Hz == 2 f_b,max (status SATISFIED, non-strict); a tone at "
                     "f_b,max = f_s/2 is sampled with an amplitude that depends on its phase (A cos(theta) (-1)^k, it "
                     "can vanish); only f_s > 2 f_b,max is safe")
    for c in chans:
        if c.n_saturated:
            warns.append(f"channel {c.name}: {c.n_saturated} saturated sample(s); the Delta^2/12 MODEL does not apply")
        if c.n_masked:
            warns.append(f"channel {c.name}: {c.n_masked} masked sample(s) (placeholders in codes / level / error)")
        if math.isnan(c.analog_error_bound_max_v):
            warns.append(f"channel {c.name}: the Stage 6 certified bound is UNKNOWN (absent or undefined at every valid "
                         "sample); individual codes are NOT certified")
        elif c.analog_error_bound_max_v > 0.5 * c.adc_config.step_v:
            warns.append(f"channel {c.name}: the certified Stage 6 bound {c.analog_error_bound_max_v:.6g} V exceeds "
                         f"Delta/2 = {0.5 * c.adc_config.step_v:.6g} V; individual codes are NOT certified")
    bad = [r.name for r in rows if not r.matches_stage6_row]
    if bad:
        warns.append(f"alias rows {bad} disagree with if_aaf.alias_frequency (inconsistency, investigate)")
    prov = {
        "label": LABEL,
        "source_fingerprint_sha256": _prov.source_fingerprint(),
        "stage6_route": dict(plan),
        "stage6_route_note": r6.route_note,
        "adc": {c.name: f"N={c.adc_config.n_bits}, V_ref={c.adc_config.v_ref_v!r} V, {c.adc_config.input_range}, "
                        f"{c.adc_config.coding}" for c in chans},
        "adc_scope": _adc.SCOPE,
        "route": route,
        "instant_grid": f"t_k = t0 + k/f_s, f_s = {fs!r} Hz, t0 = {t0!r} s, n = {n}",
        "masked_policy": masked_policy,
        "fb_max_source": nq.fb_max_source,
        "labels": {"samples": "deterministic_value", "codes": "deterministic_value (ideal 7.1 quantizer)",
                   "nyquist": "DERIVED (bound-based indicator)", "alias_rows": "deterministic_value (exact fold)",
                   "fold_fraction": "deterministic_transfer / estimate (chain property)",
                   "uniform_noise_power_v2": "MODEL (Delta^2/12; HYPOTHESES)"},
        "values": "EXAMPLES: V_ref, N, f_s and the scene are not laboratory values; laboratory ADC UNKNOWN",
    }
    return Stage7Result(route, SamplingGrid(fs, n, t0, _ro(t)), cfg6, r6, chans, nq, rows, r6.alias_table, r6.fold,
                        MappingProxyType(statuses), tuple(warns), _LIMITS, MappingProxyType(prov))
