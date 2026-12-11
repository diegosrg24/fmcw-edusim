"""Stage 6 - integrated IF chain (increment 6.6): Stage 5 mixer output -> IF chain -> noise statistics -> filtered SNR
-> optional observable realization -> anti-alias analysis. SYNTHETIC.

Record (contract, route table, kinds, cross-checks, carried limitations): docs/reviews/6.6_integration_record.md and
build_stage6/6.6/IMPLEMENTATION_NOTES.md.

One entry point, `simulate(config, t)`. Like stage5.simulate it only COMPOSES the blocks, unchanged, and contains no
scientific algorithm of its own (no new bound, no new transfer, no new statistic):

    r5   = stage5.simulate(config.stage5, t)                                       (kept unchanged inside the result)
    det  = one deterministic block, chosen by the ROUTE TABLE below
    nz   = if_noise.output_variance(chain, sources)                     6.4a, when a Stage 5 noise block or e_n exists
    xc   = if_noise_paths.white_output_variance(chain, white sources)   6.4b Lyapunov cross-check where both apply
    snr  = if_noise_paths.filtered_snr(chain, ..., noise=DeclaredNoiseVariance(6.4a sigma^2, provenance))   optional
    obs  = if_noise_paths.observable_if(chain, t, det.output_v, sources=white sources, seed)            optional
    aaf  = if_aaf.alias_table / noise_fold_fraction / fb_max with components built by the 6.5 constructors   optional

ROUTE TABLE (deterministic IF; anything not listed is REFUSED with a message naming the missing combination):
    Stage 5 real, stationary targets, sawtooth or CW, single-filter chain -> 6.2a if_chain.propagate
    Stage 5 real, moving targets or triangle or SFCW, single-filter chain -> 6.2b if_motion.propagate_extended
    Stage 5 real, stationary sawtooth / CW, multi-section chain (HPF and LPF, gain != 1, post)
                                                                         -> 6.3 if_iq.propagate_chain on the Stage 5
        difference_v samples, with the declared input bounds DERIVED exactly as 6.3 filter_iq derives them for one
        branch (6.2a section 4.3 closed forms read through if_chain.constituents / transition_set, region d, branch
        'real'; per-cell L / K by the 6.3 helper if_iq._cell_bounds; no offset) - see propagate_real_chain
    Stage 5 real, moving targets / triangle / SFCW, multi-section chain  -> REFUSED (6.2b takes ONE filter; the 6.2a
        constituent catalogue covers stationary targets only, so no block derives the declared bounds)
    Stage 5 I/Q, stationary targets, sawtooth or CW, any chain(s)        -> 6.3 if_iq.filter_iq
    Stage 5 I/Q, moving targets / triangle / SFCW                        -> REFUSED (no I/Q block for them)
    CW respiration equivalent IF-node input (R6.1A-06 (a)), single filter -> 6.2b if_motion.filter_equivalent_input
    CW respiration equivalent IF-node input, multi-section chain         -> 6.3 if_iq.propagate_chain with the declared
        bounds DERIVED by 6.2b if_motion.respiration_if_input (closed forms E2)
A single-filter chain is a bare 6.1 AnalogFilter or an IFChain with exactly one section, gain_v == 1 and no post
section (the e_n of the chain is used by the noise route only).

CONFIGURATION RULES (Stage 5 rule C6 carried: no silently ignored parameter): exactly one input (stage5 or
respiration); chain_q only for a Stage 5 I/Q scene; field 'total', transition_policy, residual_tolerance_v and
settling_policy only where the routed block uses them; snr and realization need a noise source; noise_truncation only
with a noise source; AAF include_transition=True / include_sum=True only where the scene has such components and
guard_hz only with range_of_interest_m; range_of_interest_m not with a CW scene (no range-to-beat mapping); every
refusal of the blocks propagates unchanged. residual_tolerance_v defaults to math.inf: the 6.2a / 6.2b residual
bound of the u / s regions is then reported (deterministic.total_deviation_bound_v) and never refused, and
Stage6Result.route_note says so with the size of that bound; the 6.3 real route filters region d only and names the
excluded u / s regions (declared_input['excluded_regions'], route_note). The AAF fold fraction is a chain property
for a one-sided WHITE input at the MIXER plane, not the fold fraction of the scene's own noise.

OTHER REFUSED COMBINATIONS (named in the refusal message): I/Q noise statistics (6.4a iq_output_covariance / 6.4b
iq_sample_paths are not composed here); a realization with the Stage 5 (5.5) mixer-noise PSD (6.4b takes white
densities only); AAF scene components of moving targets or SFCW, and AAF analysis of an I/Q scene. Not wired in this
version: 6.4c (if_noise_swept, swept-LO converted RF noise) - the swept-LO converted rows stay NOT EVALUATED (6.4a),
so the SNR of a swept-LO scene with a Stage 5 noise block is NOT COMPUTED (D-2).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np

from . import if_aaf as _aaf
from . import if_cascade as _cas
from . import if_chain as _ic
from . import if_filter as _flt
from . import if_iq as _iq
from . import if_motion as _mo
from . import if_noise as _na
from . import if_noise_paths as _nb
from . import stage5 as _s5
from . import waveform as _wf

LABEL = "SYNTHETIC"
SCOPE = ("integrated Stage 6: Stage 5 mixer output (or the labelled CW respiration equivalent IF-node input) -> ideal IF "
         "chain (R6.0-15 topology, D-3 no loading) -> time-averaged noise statistics (6.4a) -> filtered SNR (R6.0-06, "
         "6.4b) -> optional seeded observable realization (6.4b) -> analog anti-alias analysis for a declared f_s "
         "(6.5); composition only, no sampling, no ADC, no detection (Stage 7+)")
VALIDITY_NOTE = ("SYNTHETIC composition of unchanged blocks; every output keeps the kind, bounds, masks, warm-up and "
                 "validity note of the block that produced it (see route); a deterministic output is NOT a noisy "
                 "measurement, an expected value is NOT a realization, a realization is ONE draw (seed recorded); "
                 "1/f noise, TX/LO phase noise and leakage-path noise are excluded (see excluded_noise_sources); "
                 "laboratory values UNKNOWN; not a measurement")
ROUTE_62A = "6.2a if_chain.propagate (one 6.1 filter, Stage 5 real channel, stationary sawtooth / CW)"
ROUTE_62B = "6.2b if_motion.propagate_extended (one 6.1 filter; moving targets / triangle / SFCW)"
ROUTE_62B_RESP = "6.2b if_motion.filter_equivalent_input (one 6.1 filter; CW respiration equivalent IF-node input)"
ROUTE_63_RESP = ("6.3 if_iq.propagate_chain (combined_state_space of the chain) with the declared bounds DERIVED by "
                 "6.2b if_motion.respiration_if_input")
ROUTE_63_IQ = "6.3 if_iq.filter_iq (two chains, Stage 5 quadrature mixer, stationary sawtooth / CW)"
ROUTE_63_REAL = ("6.3 if_iq.propagate_chain on the Stage 5 real difference_v with the declared bounds DERIVED as in "
                 "6.3 filter_iq (6.2a if_chain.constituents / transition_set, branch 'real'; stationary sawtooth / CW); "
                 "regions u (feedthrough ~f0) and s (sum ~2 f0) NOT filtered and NOT bounded (see "
                 "declared_input['excluded_regions'])")
EXCLUDED_REGIONS_63_REAL = (
    "u: fundamental region (LO / RF feedthrough at ~f0: Stage 5 signal.feedthrough_v) - not filtered and not bounded "
    "here; output_v is the response to the difference field (region d) only",
    "s: sum region (~2 f0: Stage 5 signal sum terms, leakage sum terms) - not filtered and not bounded here (for a "
    "single filter the 6.2a route reports them as deterministic.residual_bound_v)")
ROUTE_NOISE = "6.4a if_noise.output_variance (sources: Stage 5 noise block via stage5_noise_source, chain e_n)"
ROUTE_XCHECK = "6.4b if_noise_paths.white_output_variance (Lyapunov) on the white sources common to 6.4a"
ROUTE_SNR = "6.4b if_noise_paths.filtered_snr with sigma^2 = 6.4a total (DeclaredNoiseVariance, provenance 6.4a)"
ROUTE_REAL = "6.4b if_noise_paths.observable_if (deterministic part = the routed chain output; white sources)"
ROUTE_AAF = ("6.5 if_aaf.alias_table + noise_fold_fraction (+ fb_max with a range of interest); components from the "
             "6.5 constructors on the Stage 5 configuration and per-target fields; fold fraction of a one-sided WHITE "
             "input at the MIXER plane (a chain property, NOT the fold fraction of the scene's own noise)")
NOT_REQUESTED = "not requested"

UNITS = {
    "config": "none (Stage6Config)",
    "route": "none (block name per output)",
    "t_s": "s (mixer instants, TX-referenced; or the equivalent-input instants)",
    "stage5": "Stage5Result (units in its own map); None for the respiration input",
    "respiration_input": "RespirationIFInput (V, s; units in its own map); None for a Stage 5 scene",
    "deterministic": "routed block result (V at the chain output; units in its own map)",
    "output_v": "V (real-channel chain output, instantaneous; None for I/Q: see deterministic.i / .q)",
    "declared_input": "V, V/s, V/s^2, s (declared input bounds of the routed block and their basis)",
    "noise_sources": "6.4a NoiseSource objects (V^2/Hz one-sided at their plane)",
    "noise": "V^2 (6.4a OutputVariance at the chain output, one-sided integral; NaN total when NOT EVALUATED)",
    "noise_cross_check": "V^2 and dimensionless (6.4a vs 6.4b per common white source)",
    "snr": "dimensionless (6.4b FilteredSNR; powers referred to R_IF)",
    "snr_note": "none (text)",
    "realization": "V (6.4b ObservableIF: one realization at the chain output; seed recorded)",
    "aaf_components": "Hz, V (6.5 OutOfBandComponent rows at the mixer plane)",
    "alias_table": "Hz, dB, V (6.5 AliasTable)",
    "fold": ("dimensionless (6.5 NoiseFold: fraction of the output power above f_s/2 for a one-sided WHITE input at "
             "the MIXER plane - a chain property; not the scene's noise: e_n enters at amplifier_input and the 5.5 "
             "additive noise is band-limited)"),
    "fb_max": "Hz (6.5 BeatBudget)",
    "excluded_noise_sources": "none (text)",
    "route_note": "none (text: caveats of the routed deterministic block that are not visible in output_v)",
}
KINDS = {
    "config": "parameter",
    "route": "indicator",
    "t_s": "coordinate",
    "stage5": "deterministic_value",
    "respiration_input": "deterministic_value",
    "deterministic": "deterministic_value",
    "output_v": "deterministic_value",
    "declared_input": "bound",
    "noise_sources": "parameter",
    "noise": "time_averaged",
    "noise_cross_check": "estimate",
    "snr": "expected_value",
    "snr_note": "indicator",
    "realization": "realization",
    "aaf_components": "parameter",
    "alias_table": "deterministic_transfer",
    "fold": "deterministic_transfer",
    "fb_max": "deterministic_value",
    "excluded_noise_sources": "indicator",
    "route_note": "indicator",
}
CONVENTIONS = {
    "composition": ("stage5.simulate -> one routed deterministic block -> if_noise.output_variance -> "
                    "if_noise_paths.filtered_snr / observable_if -> if_aaf; no recomputation, block results kept "
                    "unchanged"),
    "planes": ("input plane = mixer IF port (Stage 5 IF_PORT); e_n at amplifier_input (R6.0-15); outputs at the "
               "chain output (after the last section); alias table from the mixer plane"),
    "sides": ("real noise one-sided (variance = integral over f >= 0); SDE intensity S0 = e^2/2; B_n one-sided, "
              "beta_n = 2 B_n (D-6, R6.0-12)"),
    "signed_frequency": "beat frequencies signed (complex convention of Stage 5); H(-f) = conj H(f)",
    "masks": "masked stays masked (NaN); warm_up is an indicator (D-9, rest start)",
    "independence": "noise sources independent and zero-mean (PROJECT ASSUMPTION, 6.4a / 6.4b)",
    "snr": ("R6.0-06 filtered SNR of the stated case; an additive-noise-only SNR is never presented as the total "
            "receiver SNR (D-2): when the 6.4a total is NOT EVALUATED the SNR is not computed"),
    "kinds": ("KINDS gives the kind of each Stage6Result field; a field that holds a block result (stage5, "
              "deterministic, noise, snr, realization, alias_table, fold, fb_max) carries that block's own per-field "
              "kinds / units maps, which take precedence for its sub-fields (bounds stay bounds, estimates stay "
              "estimates, a realization stays a realization)"),
}
REFERENCE_PLANES = {"input": "mixer IF port (Stage 5 IF_PORT, across R_IF)",
                    "e_n": "amplifier_input (after the HPF, before G_v; R6.0-15)",
                    "output": "chain output (after the last section, ideal cascade D-3)"}
_FIELDS = ("difference", "total")
_SETTLING = ("refuse", "flag")
_SNR_CASES = ("tone", "dc", "cw_respiration")
_CATEGORY_OF_COMPONENT = {"additive": "additive_if", "converted_difference": "converted_rf",
                          "converted_sum": "converted_rf", "white": "amplifier"}


def _ro(a):
    a = np.array(a, copy=True)
    a.setflags(write=False)
    return a


def _ro_map(d):
    return MappingProxyType(dict(d))


class Stage6Refusal(ValueError):
    """A combination of blocks that no block supports, or a parameter that would be silently ignored."""


# ------------------------------------------------------------------------------------------ configuration types
@dataclass(frozen=True)
class RespirationInput:
    """CW respiration as a LABELLED EQUIVALENT IF-NODE INPUT (R6.1A-06 (a), researcher decision 2026-11-20): the
    parameters of if_motion.respiration_if_input. NOT an end-to-end respiratory target simulation (Stage 3 unchanged).
    EXAMPLE values only."""
    amplitude_v: float
    wavelength_m: float
    displacement_m: float
    rate_hz: float
    phase0_rad: float = 0.0
    dc_v: float = 0.0


@dataclass(frozen=True)
class SNRSpec:
    """Filtered SNR request (R6.0-06, 6.4b filtered_snr). case 'tone': f_b_hz and amplitude_v (complex peak phasor at
    the mixer IF port; steady state STATED by the caller); 'dc': dc_v; 'cw_respiration': passed to 6.4b, which returns
    NOT EVALUATED by design. leakage_dc_v optional (reported, never signal). r_if_ohm only without a Stage 5 scene
    (with one it is Stage 5 if_impedance_ohm, rule C6)."""
    case: str
    f_b_hz: float | None = None
    amplitude_v: complex | None = None
    dc_v: float | None = None
    leakage_dc_v: float | None = None
    r_if_ohm: float | None = None


@dataclass(frozen=True)
class RealizationSpec:
    """One seeded observable realization (6.4b observable_if): integer seed (recorded), start 'rest' (matches the
    rest-started deterministic routes, R6.4b-10 d)."""
    seed: int
    start: str = "rest"


@dataclass(frozen=True)
class AAFSpec:
    """Anti-alias analysis (6.5) for a declared sampling rate fs_hz (EXAMPLE; the laboratory ADC is UNKNOWN).
    band_of_interest_hz = (f_lo, f_hi); range_of_interest_m: R_max of the range of interest (targets beyond it give
    beyond-range-echo rows, and f_b,max is evaluated); include_transition / include_sum: transition-beat and sum-region
    rows from the Stage 5 configuration (None = automatic: included wherever the scene has them, i.e. transition beats
    for sawtooth / triangle and the sum region for every Stage 5 scene; True where the scene has none is REFUSED, rule
    C6; False omits them on purpose); guard_hz: f_b,max guard (EXAMPLE; only with range_of_interest_m, rule C6);
    extra_components: further if_aaf.OutOfBandComponent rows declared by the caller. Feedthrough and leakage rows are
    built from the Stage 5 leakage block automatically (aaf_scene_components)."""
    fs_hz: float
    band_of_interest_hz: tuple
    range_of_interest_m: float | None = None
    include_transition: bool | None = None
    include_sum: bool | None = None
    guard_hz: float = 0.0
    extra_components: tuple = ()

    def __post_init__(self):
        for k in ("include_transition", "include_sum"):
            v = getattr(self, k)
            if v is not None and not isinstance(v, bool):
                raise TypeError(f"{k} must be None or a bool")
        object.__setattr__(self, "extra_components", tuple(self.extra_components))
        if not all(isinstance(x, _aaf.OutOfBandComponent) for x in self.extra_components):
            raise TypeError("extra_components must contain if_aaf.OutOfBandComponent objects")


def _is_filter(x):
    return isinstance(x, _flt.AnalogFilter)


def _as_chain(x, name):
    if isinstance(x, _cas.IFChain):
        return x
    if _is_filter(x):
        return _cas.IFChain(hpf=x) if x.kind == "highpass" else _cas.IFChain(lpf=x)
    raise TypeError(f"{name} must be an if_cascade.IFChain or an if_filter.AnalogFilter")


def single_filter(chain):
    """The one 6.1 filter of a single-filter chain (exactly one section, gain_v == 1, no post), else None."""
    if _is_filter(chain):
        return chain
    secs = [s for s in (chain.hpf, chain.lpf) if s is not None] + list(chain.post)
    if len(secs) == 1 and float(chain.gain_v) == 1.0:
        return secs[0]
    return None


def _waveform_kind(w):
    if isinstance(w, _wf.CWWaveform):
        return "cw"
    if isinstance(w, _wf.LinearFMWaveform):
        return str(w.cfg.waveform)
    if isinstance(w, _wf.SteppedFrequencyWaveform):
        return "sfcw"
    return type(w).__name__


@dataclass(frozen=True)
class Stage6Config:
    """Integrated Stage 6 configuration. chain: if_cascade.IFChain or a bare 6.1 AnalogFilter (wrapped); stage5:
    stage5.Stage5Config, OR respiration: RespirationInput (exactly one); chain_q: Q-branch chain of a Stage 5 I/Q scene
    (None -> chain); field: Stage 5 real-channel field for 6.2a / 6.2b; output_tolerance_v: refusal threshold of the
    deterministic block (an input of the block, never a test tolerance); residual_tolerance_v, transition_policy,
    settling_policy: passed to 6.2a / 6.2b only. residual_tolerance_v DEFAULT math.inf is the explicit 6.2a statement
    "the residual bound of the u / s regions is reported and never refused": output_v is then the response to the
    chosen Stage 5 field and can differ from the response to the full v_IF by up to
    deterministic.total_deviation_bound_v (stated in Stage6Result.route_note); give a finite value to have 6.2a / 6.2b
    refuse instead; noise_truncation: 6.4a truncation rule ('refuse' | 'label'); snr,
    realization, aaf: optional analyses. Validation follows the module docstring (rule C6 carried).
    warm_up_epsilon_v (VAL678-F3; default None): the epsilon of the warm-up INDICATOR (warm_up = t < t0 + tau_mem(epsilon), U tail(tau_mem) <=
    epsilon). It is the epsilon of the 6.3 blocks (if_iq.filter_iq / propagate_chain) only: None -> output_tolerance_v. COUPLING (stated, not
    removed): the 6.2a (if_chain.propagate) and 6.2b (if_motion) blocks take no separate epsilon and use output_tolerance_v, so the flag follows
    the tolerance; when that tolerance is raised above the certified bound (the documented Stage 7 workflow) the flag stops covering the start-up
    transient of the chain at rest (VAL678 test_v6b: 0.82 V deviation at unflagged samples). A non-None value on a 6.2a / 6.2b / respiration route
    is REFUSED (rule C6: it would be ignored). The flag is an indicator, never a bound on the transient."""
    chain: object
    stage5: _s5.Stage5Config | None = None
    respiration: RespirationInput | None = None
    chain_q: object = None
    field: str = "difference"
    output_tolerance_v: float = 0.05
    residual_tolerance_v: float = math.inf
    transition_policy: str | None = None
    settling_policy: str = "refuse"
    noise_truncation: str = "refuse"
    snr: SNRSpec | None = None
    realization: RealizationSpec | None = None
    aaf: AAFSpec | None = None
    warm_up_epsilon_v: float | None = None

    def __post_init__(self):
        object.__setattr__(self, "chain", _as_chain(self.chain, "chain"))
        if self.chain_q is not None:
            object.__setattr__(self, "chain_q", _as_chain(self.chain_q, "chain_q"))
        if (self.stage5 is None) == (self.respiration is None):
            raise Stage6Refusal("Stage6Config needs exactly one input: stage5 (a Stage5Config) or respiration (the "
                                "CW respiration equivalent IF-node input)")
        if self.stage5 is not None and not isinstance(self.stage5, _s5.Stage5Config):
            raise TypeError("stage5 must be a stage5.Stage5Config")
        if self.respiration is not None and not isinstance(self.respiration, RespirationInput):
            raise TypeError("respiration must be a stage6.RespirationInput")
        if self.field not in _FIELDS:
            raise ValueError(f"field must be one of {_FIELDS}")
        if self.settling_policy not in _SETTLING:
            raise ValueError(f"settling_policy must be one of {_SETTLING}")
        if self.noise_truncation not in ("refuse", "label"):
            raise ValueError("noise_truncation must be 'refuse' or 'label'")
        tol = self.output_tolerance_v
        if isinstance(tol, bool) or not isinstance(tol, (int, float)) or not (math.isfinite(tol) and tol > 0):
            raise ValueError("output_tolerance_v must be a finite positive number")
        for name, typ in (("snr", SNRSpec), ("realization", RealizationSpec), ("aaf", AAFSpec)):
            v = getattr(self, name)
            if v is not None and not isinstance(v, typ):
                raise TypeError(f"{name} must be a stage6.{typ.__name__} or None")
        route = plan_route(self)          # refuses unsupported combinations before any computation
        det = route["deterministic"]
        # ---- rule C6: parameters the routed block would ignore
        uses_62 = det in (ROUTE_62A, ROUTE_62B)
        if self.chain_q is not None and det != ROUTE_63_IQ:
            raise Stage6Refusal("rule C6: chain_q is used only for a Stage 5 I/Q scene (6.3 filter_iq); it would be "
                                "ignored")
        if self.field != "difference" and det == ROUTE_63_REAL:
            raise Stage6Refusal(f"rule C6 / unsupported combination: field={self.field!r} through a multi-section "
                                "chain; the declared bounds of the 6.3 propagate_chain route are DERIVED for the "
                                "difference region d only (the u / s regions of the total field are not bounded "
                                "by any multi-section block)")
        if self.field != "difference" and not uses_62:
            raise Stage6Refusal(f"rule C6: field={self.field!r} is used only by the Stage 5 real-channel routes "
                                f"(6.2a / 6.2b); route {det!r} would ignore it")
        if self.transition_policy is not None and not uses_62:
            raise Stage6Refusal("rule C6: transition_policy is used only by 6.2a / 6.2b; it would be ignored")
        if self.residual_tolerance_v != math.inf and not uses_62:
            raise Stage6Refusal("rule C6: residual_tolerance_v is used only by 6.2a / 6.2b; it would be ignored")
        if self.warm_up_epsilon_v is not None:
            e = self.warm_up_epsilon_v
            if isinstance(e, bool) or not isinstance(e, (int, float)) or not (math.isfinite(e) and e > 0):
                raise ValueError("warm_up_epsilon_v must be None or a finite positive number")
            if det not in (ROUTE_63_IQ, ROUTE_63_REAL, ROUTE_63_RESP):
                raise Stage6Refusal(f"rule C6: warm_up_epsilon_v is used only by the 6.3 blocks (if_iq); route {det!r} (6.2a / 6.2b) takes "
                                    "no separate warm-up epsilon, its flag follows output_tolerance_v; it would be ignored")
        if self.settling_policy != "refuse" and det != ROUTE_62B:
            raise Stage6Refusal("rule C6: settling_policy is used only by 6.2b propagate_extended (SFCW); it would "
                                "be ignored")
        has_noise = route["noise"] != NOT_REQUESTED
        if self.noise_truncation != "refuse" and not has_noise:
            raise Stage6Refusal("rule C6: noise_truncation given without a noise source (Stage 5 noise block or "
                                "chain e_n); it would be ignored")
        if self.snr is not None:
            if not has_noise:
                raise Stage6Refusal("an SNR needs a noise source (a Stage 5 noise block or the chain e_n); none is "
                                    "configured")
            if self.snr.case not in _SNR_CASES:
                raise ValueError(f"snr.case must be one of {_SNR_CASES}")
            if self.stage5 is not None and self.snr.r_if_ohm is not None:
                raise Stage6Refusal("rule C6: snr.r_if_ohm is taken from the Stage 5 result (if_impedance_ohm) when "
                                    "a Stage 5 scene is given; the declared value would be ignored")
            if self.stage5 is None and self.snr.r_if_ohm is None:
                raise Stage6Refusal("snr.r_if_ohm is required without a Stage 5 scene (no IF impedance otherwise)")
        if self.realization is not None and not has_noise:
            raise Stage6Refusal("a realization needs a noise source (a Stage 5 noise block or the chain e_n)")


def plan_route(config) -> MappingProxyType:
    """The block used for each output, from the configuration alone; refuses (Stage6Refusal) every combination that
    no block supports, naming it."""
    c = config
    chain = c.chain
    filt = single_filter(chain)
    route = {}
    if c.respiration is not None:
        route["deterministic"] = ROUTE_62B_RESP if filt is not None else ROUTE_63_RESP
        has_s5_noise = False
        iq = False
    else:
        s5c = c.stage5
        c3 = s5c.stage4.stage3
        wkind = _waveform_kind(c3.waveform)
        moving = any(float(s.velocity_mps) != 0.0 for s in c3.targets)
        iq = s5c.iq is not None
        if iq:
            if moving or wkind not in ("sawtooth", "cw"):
                what = "moving targets" if moving else f"the {wkind} waveform"
                raise Stage6Refusal(f"unsupported combination: Stage 5 I/Q architecture with {what}; 6.3 filter_iq "
                                    "covers stationary sawtooth / CW only and 6.2b propagate_extended is real-channel "
                                    "only (no block propagates I/Q with moving targets, triangle or SFCW)")
            route["deterministic"] = ROUTE_63_IQ
        else:
            if filt is None:
                if moving or wkind not in ("sawtooth", "cw"):
                    what = "moving targets" if moving else f"the {wkind} waveform"
                    raise Stage6Refusal(f"unsupported combination: Stage 5 REAL channel with {what} through a "
                                        "multi-section chain (HPF and LPF, gain_v != 1 or post sections); 6.2b "
                                        "propagate_extended takes ONE 6.1 filter and the 6.2a constituent catalogue "
                                        "that derives the declared bounds of if_iq.propagate_chain covers stationary "
                                        "sawtooth / CW only")
                route["deterministic"] = ROUTE_63_REAL
            elif not moving and wkind in ("sawtooth", "cw"):
                route["deterministic"] = ROUTE_62A
            else:
                route["deterministic"] = ROUTE_62B
        has_s5_noise = s5c.noise is not None or s5c.noise_from_stage4
    e_n = float(chain.e_n_v_per_sqrt_hz) > 0.0
    if iq and (has_s5_noise or e_n):
        raise Stage6Refusal("unsupported combination in this 6.6 version: I/Q noise statistics (6.4a "
                            "iq_output_covariance with per-branch e_n, 6.4b iq_sample_paths) are not composed here; "
                            "remove the noise block / e_n or use the real channel")
    route["noise"] = ROUTE_NOISE if (has_s5_noise or e_n) else NOT_REQUESTED
    route["noise_cross_check"] = ROUTE_XCHECK if route["noise"] != NOT_REQUESTED else NOT_REQUESTED
    route["snr"] = ROUTE_SNR if c.snr is not None else NOT_REQUESTED
    if c.realization is not None:
        if has_s5_noise:
            raise Stage6Refusal("unsupported combination: a realization with the Stage 5 (5.5) mixer-noise PSD; 6.4b "
                                "sample paths take white densities only, and no block maps the piecewise / "
                                "time-averaged 5.5 PSD to a white source (realization available for the chain e_n)")
        route["realization"] = ROUTE_REAL
    else:
        route["realization"] = NOT_REQUESTED
    if c.aaf is not None:
        if iq:
            raise Stage6Refusal("unsupported combination in this 6.6 version: AAF analysis of a Stage 5 I/Q scene "
                                "(6.5 alias_table / noise_fold_fraction analyse ONE real chain; no per-branch "
                                "composition here - call them per branch chain)")
        if c.respiration is not None and (c.aaf.range_of_interest_m is not None or c.aaf.include_transition
                                          or c.aaf.include_sum):
            raise Stage6Refusal("rule C6: the respiration equivalent input has no Stage 5 scene; range_of_interest_m, "
                                "include_transition=True and include_sum=True would be ignored (leave them None and "
                                "declare extra_components)")
        if c.aaf.guard_hz != 0.0 and c.aaf.range_of_interest_m is None:
            raise Stage6Refusal("rule C6: guard_hz is used only by f_b,max (range_of_interest_m given); it would be "
                                "ignored")
        if c.stage5 is not None:
            c3 = c.stage5.stage4.stage3
            wkind = _waveform_kind(c3.waveform)
            if any(float(s.velocity_mps) != 0.0 for s in c3.targets) or wkind == "sfcw":
                raise Stage6Refusal("unsupported combination: AAF scene components for moving targets or SFCW; the "
                                    "6.5 constructors are not fed from a Stage 5 result with time-varying delays or "
                                    "stepped frequencies (declare the components and use a stationary scene)")
            if wkind == "cw" and c.aaf.range_of_interest_m is not None:
                raise Stage6Refusal("rule C6: range_of_interest_m with a CW scene; CW has no range-to-beat mapping "
                                    "(S = 0), so beyond-range-echo rows would sit at 0 Hz and f_b,max would be the "
                                    "Doppler / guard budget only (declare the components in extra_components)")
            if c.aaf.include_transition and wkind not in ("sawtooth", "triangle"):
                raise Stage6Refusal(f"rule C6: include_transition=True but the {wkind} waveform has no transition "
                                    "beat; it would be ignored")
        route["aaf"] = ROUTE_AAF
    else:
        route["aaf"] = NOT_REQUESTED
    return MappingProxyType(route)


# ------------------------------------------------------------------------------------------------------ result
@dataclass(frozen=True)
class Stage6Result:
    """Integrated Stage 6 result. Block results are kept unchanged: stage5 (Stage5Result, or None for the respiration
    input), respiration_input (if_motion.RespirationIFInput or None), deterministic (the routed block's result object),
    noise (6.4a OutputVariance), noise_cross_check (6.4a vs 6.4b per common white source), snr (6.4b FilteredSNR),
    realization (6.4b ObservableIF), alias_table / fold (6.5), fb_max (6.5 BeatBudget). route names the block used for
    each output. route_note states the caveats of the routed deterministic block that output_v alone does not show
    (6.2a / 6.2b: whether the residual refusal is disabled and the size of total_deviation_bound_v; 6.3 real route:
    the excluded u / s regions). SYNTHETIC."""
    config: Stage6Config
    route: MappingProxyType
    t_s: np.ndarray
    stage5: object
    respiration_input: object
    deterministic: object
    output_v: object
    declared_input: object
    noise_sources: tuple
    noise: object
    noise_cross_check: MappingProxyType
    snr: object
    snr_note: str
    realization: object
    aaf_components: tuple
    alias_table: object
    fold: object
    fb_max: object
    excluded_noise_sources: tuple
    route_note: str = ""
    validity_note: str = VALIDITY_NOTE
    units: MappingProxyType = field(default_factory=lambda: _ro_map(UNITS))
    kinds: MappingProxyType = field(default_factory=lambda: _ro_map(KINDS))
    conventions: MappingProxyType = field(default_factory=lambda: _ro_map(CONVENTIONS))
    reference_planes: MappingProxyType = field(default_factory=lambda: _ro_map(REFERENCE_PLANES))
    label: str = LABEL
    scope: str = SCOPE


# ------------------------------------------------------------------------------------------------- composition
def declared_real_input(stage5_result):
    """Declared input bounds of the Stage 5 REAL difference field for if_iq.propagate_chain, DERIVED exactly as 6.3
    filter_iq derives them for one branch (no new derivation): the 6.2a section 4.3 configuration closed forms read
    through if_chain.constituents (region 'd', branch 'real') and if_chain.transition_set, per-cell (L, K) by the 6.3
    helper if_iq._cell_bounds; U = fsum |k| A_hat; e_in = max difference_error_bound_v over the valid samples + 2 eps U
    (filter_iq's rounding term with offset 0); boundaries = the ends of every transition set. Sample classes as 6.2a
    section 4.2 (undefined = out_of_domain_any, or not uncertain and (domain_defined_all False or non-finite);
    uncertain = the Stage 5 flag). Returns (u_v, uncertain, record); record holds the declared values and arrays and
    excluded_regions (u: feedthrough ~f0, s: sum ~2 f0 - not filtered and not bounded here, as in filter_iq).
    Stationary sawtooth / CW real-channel results only (the 6.2a catalogue refuses the rest). SYNTHETIC."""
    r = stage5_result
    if getattr(r, "architecture", None) != "real":
        raise Stage6Refusal("declared_real_input needs a Stage 5 REAL-channel result (I/Q: 6.3 filter_iq)")
    t = np.asarray(r.t_s, dtype=np.float64)
    cons = _ic.constituents(r)
    rows = [q for q in cons if q.region == "d" and q.branch == "real"]
    trans = [_ic.transition_set(r, q) for q in rows]
    U = math.fsum(abs(q.k) * q.A_hat for q in rows)
    Lc, Kc = _iq._cell_bounds(t, rows, trans)
    bset = tuple(sorted({float(x) for ivs in trans for iv in ivs for x in iv}))
    u = np.asarray(r.difference_v, dtype=np.float64)
    dda = np.asarray(r.domain_defined_all, dtype=bool)
    ood = np.asarray(r.out_of_domain_any, dtype=bool)
    s5unc = np.asarray(r.uncertain, dtype=bool)
    und = ood | (~s5unc & (~dda | ~np.isfinite(u)))
    unc = s5unc & ~ood
    u = np.where(und | unc, np.nan, u)
    fin = np.isfinite(u)
    eb = np.asarray(r.difference_error_bound_v, dtype=np.float64)
    e_in = (float(np.max(eb[fin])) if np.any(fin) else 0.0) + 2.0 * float(np.finfo(float).eps) * U
    rec = _ro_map({"input_sup_v": U, "input_lipschitz_v_per_s": _ro(Lc), "curvature_v_per_s2": _ro(Kc),
                   "input_error_bound_v": e_in, "boundaries": bset, "constituents": tuple(q.name for q in rows),
                   "excluded_regions": EXCLUDED_REGIONS_63_REAL,
                   "status": ("DERIVED (6.2a section 4.3 closed forms via if_chain.constituents / transition_set; "
                              "per-cell bounds by if_iq._cell_bounds; same composition as 6.3 filter_iq, one real "
                              "branch, no offset)"),
                   "kind": "bound (declared inputs of propagate_chain; ASSUMED statements DERIVED from the "
                           "configuration)"})
    return u, unc, rec


def propagate_real_chain(chain, stage5_result, *, output_tolerance_v, warm_up_epsilon_v=None):
    """Stage 5 REAL difference field through a multi-section IFChain: if_iq.propagate_chain(chain, t, u, ...) with the
    declared inputs of declared_real_input (rest start). Returns (ChainOutput, declared record). SYNTHETIC."""
    u, unc, rec = declared_real_input(stage5_result)
    t = np.asarray(stage5_result.t_s, dtype=np.float64)
    out = _iq.propagate_chain(_as_chain(chain, "chain"), t, u, boundaries=rec["boundaries"], uncertain=unc,
                              input_sup_v=rec["input_sup_v"],
                              input_lipschitz_v_per_s=np.array(rec["input_lipschitz_v_per_s"]),
                              curvature_v_per_s2=np.array(rec["curvature_v_per_s2"]),
                              input_error_bound_v=rec["input_error_bound_v"], output_tolerance_v=output_tolerance_v,
                              warm_up_epsilon_v=warm_up_epsilon_v)
    return out, rec


def _deterministic(c, route, r5, t):
    det = route["deterministic"]
    chain = c.chain
    filt = single_filter(chain)
    tol = float(c.output_tolerance_v)
    if det == ROUTE_62A:
        kw = dict(field=c.field, output_tolerance_v=tol, residual_tolerance_v=c.residual_tolerance_v)
        if c.transition_policy is not None:
            kw["transition_policy"] = c.transition_policy
        res = _ic.propagate(filt, r5, **kw)
        return None, res, res.output_v, None
    if det == ROUTE_62B:
        res = _mo.propagate_extended(filt, r5, field=c.field, transition_policy=c.transition_policy,
                                     output_tolerance_v=tol, residual_tolerance_v=c.residual_tolerance_v,
                                     settling_policy=c.settling_policy)
        return None, res, res.output_v, None
    if det == ROUTE_63_IQ:
        cq = c.chain_q if c.chain_q is not None else chain
        res = _iq.filter_iq(chain, cq, r5, output_tolerance_v=tol, warm_up_epsilon_v=c.warm_up_epsilon_v)
        return None, res, None, res.declared
    if det == ROUTE_63_REAL:
        res, rec = propagate_real_chain(chain, r5, output_tolerance_v=tol, warm_up_epsilon_v=c.warm_up_epsilon_v)
        return None, res, res.output_v, rec
    p = c.respiration
    inp = _mo.respiration_if_input(t, amplitude_v=p.amplitude_v, wavelength_m=p.wavelength_m,
                                   displacement_m=p.displacement_m, rate_hz=p.rate_hz, phase0_rad=p.phase0_rad,
                                   dc_v=p.dc_v)
    if det == ROUTE_62B_RESP:
        res = _mo.filter_equivalent_input(filt, inp, output_tolerance_v=tol)
        return inp, res, res.filtered.output_v, res.declared_bounds_basis
    res = _iq.propagate_chain(chain, np.array(inp.t_s, dtype=np.float64), np.array(inp.u_v, dtype=np.float64),
                              input_sup_v=inp.sup_bound_v, input_lipschitz_v_per_s=inp.lipschitz_bound_v_per_s,
                              curvature_v_per_s2=inp.curvature_bound_v_per_s2, input_error_bound_v=0.0,
                              output_tolerance_v=tol, warm_up_epsilon_v=c.warm_up_epsilon_v)
    return inp, res, res.output_v, inp.bounds_basis


def _noise(c, r5):
    """6.4a sources and variance; 6.4b cross-check on the common white sources (the chain e_n)."""
    chain = c.chain
    src = []
    if r5 is not None and r5.noise is not None:
        src.append(_na.stage5_noise_source(r5))
    if float(chain.e_n_v_per_sqrt_hz) > 0.0:
        src.append(_na.amplifier_source(chain))
    ov = _na.output_variance(chain, tuple(src), truncation=c.noise_truncation)
    xc = {}
    if float(chain.e_n_v_per_sqrt_hz) > 0.0:
        wsrc = _nb.amplifier_source(chain)
        wv = _nb.white_output_variance(chain, (wsrc,))
        idx = [i for i, n in enumerate(ov.names) if n.startswith(src[-1].name + ":")]
        va = float(np.sum(np.asarray(ov.variance_v2)[idx]))
        vb = float(wv.variance_v2)
        # independent method on the 6.4a side (review R6.6-02): the 6.4a residue evaluation of the same e_n source
        # (partial fractions of |H|^2, no Lyapunov), compared with the 6.4b Lyapunov value
        ovr = _na.output_variance(chain, (src[-1],), method="residue")
        vr = float(ovr.total_variance_v2)

        def _rel(x, y):
            m = max(abs(x), abs(y))
            return abs(x - y) / m if m > 0 else 0.0
        xc["amplifier_e_n"] = _ro_map({
            "variance_6_4a_v2": va, "variance_6_4b_v2": vb,
            "relative_difference": _rel(va, vb),
            "error_6_4a_v2": float(np.sum(np.asarray(ov.error_v2)[idx])),
            "methods": (tuple(ov.methods[i] for i in idx), "lyapunov (6.4b combined_state_space)"),
            "plumbing_note": ("when the 6.4a method is 'lyapunov', 6.4a and 6.4b use the SAME method (Lyapunov on "
                              "if_cascade.combined_state_space) in two modules: relative_difference is a consistency "
                              "check of the plumbing (source plane, side convention S0 = e^2/2), not of the method"),
            "variance_6_4a_residue_v2": vr, "error_6_4a_residue_v2": float(np.sum(np.asarray(ovr.error_v2))),
            "methods_independent": (tuple(ovr.methods), "lyapunov (6.4b combined_state_space)"),
            "relative_difference_independent": _rel(vr, vb),
            "kind": ("estimate (variance_6_4a_residue_v2 vs variance_6_4b_v2: agreement of two independent METHODS, "
                     "residue vs Lyapunov; variance_6_4a_v2 vs variance_6_4b_v2: plumbing consistency; not a "
                     "certificate)")})
    if r5 is not None and r5.noise is not None:
        xc["stage5_noise"] = _ro_map({
            "status": "NOT CROSS-CHECKED: the 5.5 PSD is piecewise / time-averaged; 6.4b takes white densities only",
            "kind": "indicator"})
    return tuple(src), ov, MappingProxyType(xc)


def _snr(c, r5, ov):
    s = c.snr
    if not (ov.complete and math.isfinite(float(ov.total_variance_v2))):
        return None, ("NOT COMPUTED: the 6.4a total is NOT EVALUATED (" + str(ov.total_note) + "); an additive-only "
                      "variance is never presented as the receiver noise (D-2)")
    cats = set()
    for n, v in zip(ov.names, np.asarray(ov.variance_v2)):
        comp = n.split(":", 1)[1] if ":" in n else n
        if float(v) == 0.0:
            continue                    # a row that contributes nothing (e.g. converted noise without RF noise)
        if comp not in _CATEGORY_OF_COMPONENT:
            raise Stage6Refusal(f"6.4a row {n!r} has no 6.4b noise category; its variance cannot be labelled in the "
                                "SNR")
        cats.add(_CATEGORY_OF_COMPONENT[comp])
    dnv = _nb.DeclaredNoiseVariance(
        variance_v2=float(ov.total_variance_v2),
        provenance=("6.4a if_noise.output_variance total_variance_v2 (" + ", ".join(ov.methods) + "); rows "
                    + ", ".join(ov.names) + "; each source integrated over its declared pieces (no white "
                    "approximation: fraction 0); truncated-input shares <= eps ignored and reported in "
                    "noise.truncation_fraction / noise.status"),
        included_noise=tuple(ov.names), categories=tuple(sorted(cats)), white_approximation_error_fraction=0.0)
    if c.stage5 is not None:
        r_if = float(r5.if_impedance_ohm)
        lo = "cw" if _waveform_kind(c.stage5.stage4.stage3.waveform) == "cw" else "swept"
    else:
        r_if = float(s.r_if_ohm)
        lo = "cw"
    res = _nb.filtered_snr(c.chain, case=s.case, lo=lo, r_if_ohm=r_if, noise=dnv, f_b_hz=s.f_b_hz,
                           amplitude_v=s.amplitude_v, dc_v=s.dc_v, leakage_dc_v=s.leakage_dc_v,
                           excluded_noise=tuple(ov.excluded_sources))
    if res.status != "EVALUATED":
        return res, f"6.4b filtered_snr returned {res.status}: {res.reason}"
    return res, ("6.4b filtered_snr, sigma^2 = 6.4a total_variance_v2 (DeclaredNoiseVariance; categories of the "
                 "non-zero rows: " + ", ".join(sorted(cats)) + "); a partial SNR, NOT the total receiver SNR (D-2)")


def _peak(x):
    """max |x| over the finite entries (0.0 when there is none)."""
    a = np.abs(np.asarray(x))
    a = a[np.isfinite(a)]
    return float(np.max(a)) if a.size else 0.0


def aaf_scene_components(stage5_config, stage5_result, aaf):
    """The 6.5 out-of-band components of a stationary REAL-channel Stage 5 scene, each built by the 6.5 constructor
    on Stage 5 configuration values and result amplitudes (composition only; no new frequency derivation):
    * per target i (tau_i = 2 R_i / c, tau_rx / tau_lo of the delay block): beyond_range_echo when tau_i > tau_max
      (range_of_interest_m), transition_beat (sawtooth / triangle, include_transition) with the amplitude max |target
      difference envelope|;
    * per leakage path j: a leakage_tone at the Stage 5 beat |leakage_beat_frequency_hz| (one non-zero value
      outside the leakage transitions - a 0 Hz idle-overlap part is direct DC and not listed - else REFUSED) and, for sawtooth / triangle with include_transition, its transition_beat
      with |D_L| = |leakage_differential_delay_s| (tau_rx = tau_lo = 0, so D = tau_L - tau_lo);
    * per feedthrough path: feedthrough_component(f0, B, max feedthrough_amplitude_v);
    * include_sum: sum_component(f0, B, max |target sum amplitude| + sum_j max |leakage sum amplitude|) (sum of peak
      amplitudes: an upper bound of the combined peak).
    Amplitudes are peak values at the mixer plane (V), maxima over the finite samples of the record (EXAMPLE scene).
    Returns (components, fb_max BeatBudget or None)."""
    c3 = stage5_config.stage4.stage3
    w = c3.waveform
    wkind = _waveform_kind(w)
    cprop = float(c3.c)
    sig = stage5_result.signal
    tg = sig.targets
    tau_rx = float(stage5_config.delays.rx_delay_s)
    tau_lo = float(stage5_config.delays.lo_delay_s)
    if wkind == "cw":
        f0, B, Tc, Ti, S = float(w.f_max), 0.0, None, 0.0, 0.0
    else:
        f0, B, Tc, Ti = float(w.cfg.f0), float(w.cfg.B), float(w.cfg.Tc), float(w.cfg.T_idle)
        S = B / Tc
    trans_ok = wkind in ("sawtooth", "triangle")
    inc_tr = trans_ok if aaf.include_transition is None else bool(aaf.include_transition)
    comps = []
    env = np.atleast_2d(np.asarray(tg.target_difference_envelope_v))
    tau_max = None if aaf.range_of_interest_m is None else 2.0 * float(aaf.range_of_interest_m) / cprop
    t_idle = Ti if wkind == "sawtooth" else 0.0
    for i, spec in enumerate(c3.targets):
        tau_i = 2.0 * float(spec.range_m) / cprop
        amp = _peak(env[i])
        if tau_max is not None and tau_i > tau_max:
            comps.append(_aaf.beyond_range_echo(f"target{i} beyond range", S, tau_i, amp, tau_max_s=tau_max,
                                                tau_rx_s=tau_rx, tau_lo_s=tau_lo))
        if inc_tr:
            comps.append(_aaf.transition_beat(f"target{i} transition", B, Tc, tau_i, amp, tau_rx_s=tau_rx,
                                              tau_lo_s=tau_lo, waveform=wkind, t_idle_s=t_idle))
    nleak = len(stage5_config.leakage.paths)
    if nleak:
        fb = np.atleast_2d(np.asarray(sig.leakage_beat_frequency_hz, dtype=float))
        intr = np.atleast_2d(np.asarray(sig.leakage_in_transition, dtype=bool))
        lenv = np.atleast_2d(np.asarray(sig.leakage_difference_envelope_v))
        dl = np.atleast_1d(np.asarray(sig.leakage_differential_delay_s, dtype=float))
        for j in range(nleak):
            f = np.abs(fb[j][~intr[j] & np.isfinite(fb[j])])
            if f.size == 0:
                raise Stage6Refusal(f"AAF: leakage path {j} has no beat sample outside its transitions; declare its "
                                    "component in extra_components")
            fm = float(np.max(f))
            tol_f = 1e-9 * max(1.0, fm)
            if not bool(np.all((np.abs(f - fm) <= tol_f) | (f <= tol_f))):
                raise Stage6Refusal(f"AAF: the beat of leakage path {j} takes more than one non-zero value outside "
                                    "its transitions; declare its component in extra_components")
            amp = _peak(lenv[j])
            comps.append(_aaf.tone_component(f"leak{j} beat", fm, amp, source="leakage_tone",
                                             derivation="Stage 5 leakage_beat_frequency_hz: the one non-zero value "
                                                        "outside the leakage transitions (the 0 Hz part, LO and "
                                                        "leakage both at f0 in an idle overlap, is direct in-band "
                                                        "DC, not listed); amplitude max |leakage difference "
                                                        "envelope|"))
            if inc_tr:
                dj = float(np.max(np.abs(dl[j]))) if dl.ndim == 1 else _peak(dl[j])
                comps.append(_aaf.transition_beat(f"leak{j} transition", B, Tc, dj, amp, waveform=wkind,
                                                  t_idle_s=t_idle))
    for k in range(len(stage5_config.leakage.feedthrough)):
        famp = np.atleast_2d(np.asarray(sig.feedthrough_amplitude_v))
        comps.append(_aaf.feedthrough_component(f"feed{k}", f0, B, _peak(famp[k])))
    if aaf.include_sum is None or aaf.include_sum:          # None = automatic: every Stage 5 scene has one
        amp_s = _peak(tg.sum_amplitude_v)
        if nleak:
            ls = np.atleast_2d(np.asarray(sig.leakage_sum_amplitude_v))
            amp_s += math.fsum(_peak(ls[j]) for j in range(nleak))
        comps.append(_aaf.sum_component("sum region", f0, B, amp_s))
    fbm = None
    if tau_max is not None:
        fbm = _aaf.fb_max(S, tau_max, tau_rx_s=tau_rx, tau_lo_s=tau_lo, guard_hz=aaf.guard_hz)
    return tuple(comps), fbm


def _aaf_analysis(c, r5):
    a = c.aaf
    comps = tuple(a.extra_components)
    fbm = None
    if r5 is not None:
        sc, fbm = aaf_scene_components(c.stage5, r5, a)
        comps = sc + comps
    if not comps:
        raise Stage6Refusal("AAF analysis with no component: declare extra_components or a Stage 5 scene")
    tab = _aaf.alias_table(c.chain, a.fs_hz, comps, a.band_of_interest_hz)
    fold = _aaf.noise_fold_fraction(c.chain, a.fs_hz)
    return comps, tab, fold, fbm


def _det_object(route, det):
    """The block result object that holds the routed real output_v with its own t_s, warm_up and kinds (6.4b
    observable_if carries the warm-up and kind of such an object; review R6.6-05): the 6.2a FilteredIF, the 6.3
    ChainOutput, or the FilteredIF nested in a 6.2b result (.filtered)."""
    if route["deterministic"] in (ROUTE_62B, ROUTE_62B_RESP):
        return det.filtered
    return det


def _route_note(c, route, det):
    """Caveats of the routed deterministic block that output_v alone does not show (reviews R6.6-01 / R6.6-04)."""
    r = route["deterministic"]
    if r in (ROUTE_62A, ROUTE_62B):
        tdb = np.asarray(det.total_deviation_bound_v, dtype=float)
        tdb = tdb[np.isfinite(tdb)]
        mx = float(np.max(tdb)) if tdb.size else float("nan")
        # 6.2a reports the flag itself; 6.2b refuses on residual_tolerance_v the same way (inf = never refused)
        off = bool(det.residual_refusal_disabled) if r == ROUTE_62A else (c.residual_tolerance_v == math.inf)
        head = ("6.2a / 6.2b residual refusal DISABLED (residual_tolerance_v = inf, the Stage6Config default): "
                if off else "6.2a / 6.2b residual refusal active (finite residual_tolerance_v): ")
        return (head + f"output_v is the response to the Stage 5 {det.field!r} field; the response to the full "
                f"v_IF can differ from it by up to deterministic.total_deviation_bound_v (max {mx:.6g} V over the "
                "finite samples; u / s regions in deterministic.residual_bound_v)")
    if r == ROUTE_63_REAL:
        return "6.3 real route: " + "; ".join(EXCLUDED_REGIONS_63_REAL)
    return ""


def simulate(config: Stage6Config, t) -> Stage6Result:
    """Evaluate the integrated Stage 6 chain at the instants t [s] (Stage 5 mixer instants, or the equivalent-input
    instants of the respiration input). Composition only; see the module docstring for the route table."""
    if not isinstance(config, Stage6Config):
        raise TypeError("config must be a Stage6Config")
    c = config
    route = plan_route(c)
    r5 = _s5.simulate(c.stage5, t) if c.stage5 is not None else None
    tt = r5.t_s if r5 is not None else np.array(t, dtype=np.float64)
    inp, det, out, declared = _deterministic(c, route, r5, tt)
    if inp is not None:
        tt = inp.t_s
    src, nz, xc, snr, snr_note, obs = (), None, MappingProxyType({}), None, NOT_REQUESTED, None
    excluded = tuple(_na.EXCLUDED_SOURCES)
    if route["noise"] != NOT_REQUESTED:
        src, nz, xc = _noise(c, r5)
        excluded = tuple(nz.excluded_sources)
    if c.snr is not None:
        snr, snr_note = _snr(c, r5, nz)
    if c.realization is not None:
        if out is None:
            raise Stage6Refusal("a realization needs a real-channel deterministic output")
        obs = _nb.observable_if(c.chain, np.array(tt, dtype=np.float64), _det_object(route, det),
                                sources=(_nb.amplifier_source(c.chain),), seed=c.realization.seed,
                                deterministic_provenance=route["deterministic"], start=c.realization.start)
    comps, tab, fold, fbm = (), None, None, None
    if c.aaf is not None:
        comps, tab, fold, fbm = _aaf_analysis(c, r5)
    return Stage6Result(config=c, route=route, t_s=_ro(tt), stage5=r5, respiration_input=inp, deterministic=det,
                        output_v=out, declared_input=declared, noise_sources=src, noise=nz, noise_cross_check=xc,
                        snr=snr, snr_note=snr_note,
                        realization=obs, aaf_components=comps, alias_table=tab, fold=fold, fb_max=fbm,
                        excluded_noise_sources=excluded, route_note=_route_note(c, route, det))
