"""Stage 5 — integrated mixer (increment 5.6): Stage 4 receiver -> mixer (5.1-5.4) and mixer noise (5.5). SYNTHETIC.

Record (contract, composition, predictions, tests): docs/reviews/5.6_stage5_integration_validation.md.

One entry point, `simulate(config, t)`. It only COMPOSES the accepted blocks, unchanged, and contains no scientific
algorithm and no new arithmetic of its own:
    sig = mixer_leakage.mix_real_leakage(stage4, t, mixer, delays, leakage)     real channel (5.1 + 5.3 + 5.4)
       or mixer_leakage.mix_iq_leakage(stage4, t, mixer, iq, delays, leakage)  quadrature mixer (5.2 + 5.3 + 5.4)
    r4  = sig.targets.stage4          the Stage 4 result the mixer used, at the antenna-port instants u = fl(t - tau_rx)
    sp  = mixer_noise.rf_noise_from_stage4(r4, centre)                          only if noise_from_stage4
    nz  = mixer_noise.mixer_noise_real / mixer_noise_iq(mixer, [iq,] waveform, R_M, noise, f, bands)   if a noise block
The 5.4 entry points contain 5.1-5.3 as exact limiting cases (empty LeakageConfig = 5.3 bit for bit; zero delays = 5.1
/ 5.2 bit for bit on the listed fields), so one composition path covers every accepted block.

WHAT IT IS NOT. Signal outputs are deterministic instantaneous IF voltages at the instants t; noise outputs are
TIME-AVERAGED second-order statistics (no sample path, cyclostationary output, record 5.5). The two are NOT combined:
there is no IF SNR, no IF filter, no sampling, no detection or estimation (Stage 6 and later). Converted RF noise is
evaluated for a CW LO only (NOT EVALUATED, NaN plus reason, for swept LOs); additive mixer noise for every waveform.

INTEGRATION RULES (record 5.6 section 2, amended in section 10.3 after review R5.6): C1 one RF noise spectrum (bridge
OR declared); C2 an RF->IF feedthrough path together with RF noise requires rf_feedthrough_present, and C2b that flag
requires such a path in the leakage block; C6 no silently ignored parameter (bridge centre, noise frequencies or bands
without a noise block); C8 a Stage 4 noise budget is never dropped silently: with a noise block it must be bridged
(noise_from_stage4=True) or explicitly set aside (allow_unbridged_stage4_noise=True); the 5.5 refusals (bridge
predicate, double counting, impedance) and the 5.4 refusals propagate unchanged. Leakage and feedthrough paths carry
no noise (no TX or LO phase noise).
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np

from . import iq as iqm
from . import mixer as mx
from . import mixer_delay as md
from . import mixer_leakage as ml
from . import mixer_noise as mn
from . import provenance as pv
from . import stage4 as s4

IF_PORT = ("mixer IF output across R_IF (per branch for I/Q): deterministic mixer outputs (5.1-5.4, instantaneous "
           "voltages [V] at the mixer instants t, real-valued per branch) and time-averaged noise statistics (5.5, "
           "V^2/Hz and V^2); the two are NOT combined in Stage 5")
SCOPE = ("integrated Stage 5 mixer: Stage 4 receiver output -> real or quadrature mixer with exact delays, leakage and "
         "feedthrough (deterministic, instantaneous) and mixer noise (time-averaged statistics); signal and noise are "
         "NOT combined; no IF SNR, no IF filter, no sampling, no noise sample path, no detection; leakage and "
         "feedthrough paths carry no noise (no TX or LO phase noise)")
VALIDITY_NOTE = ("masks pass through unchanged from the blocks (an instant masked anywhere stays masked); "
                 "out_of_domain_any = False is not a validity certificate (see domain_evaluated); numerical error "
                 "bounds concern the selected models only; leakage and noise coefficients are ASSUMED")
_REAL = ("total_v", "total_error_bound_v", "difference_v", "difference_error_bound_v")
_IQ = ("i_total_v", "q_total_v", "i_total_error_bound_v", "q_total_error_bound_v", "complex_difference_v")
UNITS = {
    "t_s": "s (mixer instants, TX-referenced time axis)",
    "rf_instant_s": "s (antenna-port instants u = fl(t - tau_rx) at which Stage 4 was evaluated)",
    "total_v": "V (instantaneous, across R_IF)", "total_error_bound_v": "V (absolute, numerical)",
    "difference_v": "V (instantaneous difference term, across R_IF)",
    "difference_error_bound_v": "V (absolute, numerical)",
    "i_total_v": "V (instantaneous, I branch, across R_IF)", "q_total_v": "V (instantaneous, Q branch, across R_IF)",
    "i_total_error_bound_v": "V (absolute, numerical)", "q_total_error_bound_v": "V (absolute, numerical)",
    "complex_difference_v": ("V (z = I + jQ of the branch difference outputs as returned by 5.4: target terms, "
                             "configured I/Q offsets, leakage and feedthrough; a representation, not a physical port "
                             "voltage)"),
    "uncertain": "bool", "domain_defined_all": "bool", "out_of_domain_any": "bool",
    "if_impedance_ohm": "ohm", "rf_impedance_ohm": "ohm (mixer RF port = Stage 4 output R_M)",
}
KINDS = {k: ("bound" if "bound" in k else "indicator" if v == "bool" else "coordinate" if k in ("t_s", "rf_instant_s")
             else "parameter" if k.endswith("_ohm") else "deterministic_value") for k, v in UNITS.items()}
KINDS["complex_difference_v"] = "representation"    # same kind as in iq.py / 5.3 / 5.4 (audit B5 F1, record 10.7)
CONVENTIONS = {
    "composition": ("mixer_leakage.mix_real_leakage / mix_iq_leakage -> (targets.stage4) -> "
                    "mixer_noise.rf_noise_from_stage4 (optional) -> mixer_noise.mixer_noise_real / mixer_noise_iq; "
                    "no recomputation"),
    "signal": "deterministic instantaneous voltages at the instants t (blocks 5.1-5.4)",
    "noise": "time-averaged second-order statistics (block 5.5); no sample path; NOT combined with the signal",
    "stage4_instants": "Stage 4 is evaluated at u = fl(t - tau_rx) by the delay block (5.3)",
    "rf_impedance": "the mixer RF port impedance is the Stage 4 output impedance R_M (one source of truth)",
    "iq_branch_gain": ("FULL conversion gain g per branch (iq.py convention, R5.2-04): the Q branch converts with "
                       "(1+eps) g; signal tone power and converted noise power of the I/Q pair are both "
                       "[1 + (1+eps)^2] x one 5.1 mixer (+3.01 dB at eps = 0); a passive RF-only split would be "
                       "g/sqrt(2) per branch and is NOT modelled (audit B5 F3, record 10.7)"),
    "validity": VALIDITY_NOTE,
}


def _ro_map(d):
    return MappingProxyType(dict(d))


def _planes():
    p = dict(ml.REFERENCE_PLANES)
    p.update({"noise_" + k: v for k, v in mn.REFERENCE_PLANES.items()})
    p["IF_PORT"] = IF_PORT
    return p


REFERENCE_PLANES = MappingProxyType(_planes())


@dataclass(frozen=True)
class Stage5Config:
    """Integrated Stage 5 configuration. stage4: stage4.Stage4Config; mixer: mixer.MixerConfig; iq: iq.IQConfig or
    None (single real channel); delays: mixer_delay.DelayConfig (None -> DelayConfig()); leakage:
    mixer_leakage.LeakageConfig (None -> LeakageConfig()); noise: mixer_noise.MixerNoiseConfig or None;
    noise_from_stage4: bridge the RF noise spectrum from the Stage 4 noise budget (rule C1: then noise.rf_noise must be
    None); noise_passband_center_hz: centre passed to the bridge (rule C6: only with noise_from_stage4);
    noise_frequencies_hz / noise_bands_hz: PSD points and observation bands of the noise block (rule C6: only with a
    noise block); allow_unbridged_stage4_noise: rule C8, the Stage 4 noise budget is deliberately NOT carried to the
    IF (only meaningful when Stage 4 has a NoiseConfig, a noise block exists and noise_from_stage4 is False)."""
    stage4: s4.Stage4Config
    mixer: mx.MixerConfig
    iq: iqm.IQConfig | None = None
    delays: md.DelayConfig | None = None
    leakage: ml.LeakageConfig | None = None
    noise: mn.MixerNoiseConfig | None = None
    noise_from_stage4: bool = False
    noise_passband_center_hz: float | None = None
    noise_frequencies_hz: tuple = ()
    noise_bands_hz: tuple = ()
    allow_unbridged_stage4_noise: bool = False

    def __post_init__(self):
        if not isinstance(self.stage4, s4.Stage4Config):
            raise TypeError("stage4 must be a stage4.Stage4Config")
        if not isinstance(self.mixer, mx.MixerConfig):
            raise TypeError("mixer must be a mixer.MixerConfig")
        if self.iq is not None and not isinstance(self.iq, iqm.IQConfig):
            raise TypeError("iq must be an iq.IQConfig or None")
        if self.delays is None:
            object.__setattr__(self, "delays", md.DelayConfig())
        elif not isinstance(self.delays, md.DelayConfig):
            raise TypeError("delays must be a mixer_delay.DelayConfig or None")
        if self.leakage is None:
            object.__setattr__(self, "leakage", ml.LeakageConfig())
        elif not isinstance(self.leakage, ml.LeakageConfig):
            raise TypeError("leakage must be a mixer_leakage.LeakageConfig or None")
        if self.noise is not None and not isinstance(self.noise, mn.MixerNoiseConfig):
            raise TypeError("noise must be a mixer_noise.MixerNoiseConfig or None")
        for k in ("noise_from_stage4", "allow_unbridged_stage4_noise"):
            if not isinstance(getattr(self, k), bool):
                raise TypeError(f"{k} must be a bool")
        object.__setattr__(self, "noise_frequencies_hz", tuple(float(f) for f in self.noise_frequencies_hz))
        object.__setattr__(self, "noise_bands_hz", tuple((float(a), float(b)) for a, b in self.noise_bands_hz))
        if self.noise_from_stage4 and self.noise is not None and self.noise.rf_noise is not None:
            raise ValueError("rule C1: noise_from_stage4=True and a declared noise.rf_noise give two RF noise spectra "
                             "for one port; declare one of them")
        if self.noise_passband_center_hz is not None and not self.noise_from_stage4:
            raise ValueError("rule C6: noise_passband_center_hz is used only by the Stage 4 bridge "
                             "(noise_from_stage4=True); it would be ignored")
        has_noise = self.noise is not None or self.noise_from_stage4
        if not has_noise and (self.noise_frequencies_hz or self.noise_bands_hz):
            raise ValueError("rule C6: noise_frequencies_hz / noise_bands_hz given without a noise block; they would "
                             "be ignored")
        rf_noise = self.noise_from_stage4 or (self.noise is not None and self.noise.rf_noise is not None)
        rf_ft = any(f.source == "rf" for f in self.leakage.feedthrough)
        flag = self.noise is not None and self.noise.rf_feedthrough_present
        if rf_noise and rf_ft and not flag:
            raise ValueError("rule C2: the leakage block has an RF->IF feedthrough path; the RF noise would feed "
                             "through as well, which the noise block does not model: declare "
                             "MixerNoiseConfig(rf_feedthrough_present=True) (overlapping bands are then refused)")
        if flag and not rf_ft:
            raise ValueError("rule C2b: rf_feedthrough_present=True but the leakage block has no RF->IF feedthrough "
                             "path; bands would be refused for a path the signal does not contain")
        if (has_noise and self.stage4.noise is not None and not self.noise_from_stage4
                and not self.allow_unbridged_stage4_noise):
            raise ValueError("rule C8: Stage 4 has a noise budget but the noise block does not bridge it "
                             "(noise_from_stage4=False): the Stage 4 noise would be dropped silently; set "
                             "noise_from_stage4=True, or allow_unbridged_stage4_noise=True to set it aside on purpose")
        if self.allow_unbridged_stage4_noise and not (has_noise and self.stage4.noise is not None
                                                      and not self.noise_from_stage4):
            raise ValueError("rule C6: allow_unbridged_stage4_noise=True has no effect in this configuration")


@dataclass(frozen=True)
class Stage5Result:
    """Integrated Stage 5 result. Block results are kept unchanged (`signal`, `stage4`, `noise`); the other fields are
    the same objects as in the blocks (record 5.6 section 3). Real-channel fields are None for the quadrature mixer and
    vice versa; noise fields are None without a noise block. SYNTHETIC."""
    config: Stage5Config
    architecture: str
    signal: object
    stage4: s4.Stage4Result
    noise: object
    rf_noise: mn.RFNoiseSpectrum | None
    rf_noise_source: str
    t_s: np.ndarray
    rf_instant_s: np.ndarray
    total_v: np.ndarray | None
    total_error_bound_v: np.ndarray | None
    difference_v: np.ndarray | None
    difference_error_bound_v: np.ndarray | None
    i_total_v: np.ndarray | None
    q_total_v: np.ndarray | None
    i_total_error_bound_v: np.ndarray | None
    q_total_error_bound_v: np.ndarray | None
    complex_difference_v: np.ndarray | None
    total_output_evaluated: bool
    total_output_note: str
    uncertain: np.ndarray
    domain_defined_all: np.ndarray
    out_of_domain_any: np.ndarray
    domain_evaluated: MappingProxyType
    noise_converted_evaluated: bool | None
    noise_converted_reason: str | None
    if_impedance_ohm: float
    rf_impedance_ohm: float
    validity_note: str = VALIDITY_NOTE
    units: MappingProxyType = field(default_factory=lambda: _ro_map(UNITS))
    kinds: MappingProxyType = field(default_factory=lambda: _ro_map(KINDS))
    conventions: MappingProxyType = field(default_factory=lambda: _ro_map(CONVENTIONS))
    reference_planes: MappingProxyType = field(default_factory=lambda: REFERENCE_PLANES)
    provenance: MappingProxyType = field(default_factory=lambda: _ro_map({}))
    label: str = "SYNTHETIC"
    scope: str = SCOPE


def simulate(config: Stage5Config, t, *, exclude_uncertain: bool = True,
             total_output_strict: bool = True) -> Stage5Result:
    """Evaluate the integrated Stage 5 chain at the mixer instants t [s] (scalar or array)."""
    if not isinstance(config, Stage5Config):
        raise TypeError("config must be a Stage5Config")
    c = config
    kw = dict(exclude_uncertain=exclude_uncertain, total_output_strict=total_output_strict)
    if c.iq is None:
        sig = ml.mix_real_leakage(c.stage4, t, c.mixer, c.delays, c.leakage, **kw)
    else:
        sig = ml.mix_iq_leakage(c.stage4, t, c.mixer, c.iq, c.delays, c.leakage, **kw)
    tg = sig.targets
    r4 = tg.stage4
    R_M = r4.output_impedance_ohm

    noise_cfg = c.noise
    if c.noise_from_stage4:
        sp = mn.rf_noise_from_stage4(r4, c.noise_passband_center_hz)
        noise_cfg = mn.MixerNoiseConfig(rf_noise=sp) if c.noise is None else dataclasses.replace(c.noise, rf_noise=sp)
    nz = None
    if noise_cfg is not None:
        w = c.stage4.stage3.waveform
        if c.iq is None:
            nz = mn.mixer_noise_real(c.mixer, w, R_M, noise_cfg, c.noise_frequencies_hz, c.noise_bands_hz)
        else:
            nz = mn.mixer_noise_iq(c.mixer, c.iq, w, R_M, noise_cfg, c.noise_frequencies_hz, c.noise_bands_hz)

    de = dict(sig.domain_evaluated)
    de["converted_noise"] = bool(nz.converted_evaluated) if nz is not None else False
    real = c.iq is None
    pick = {f: (getattr(sig, f) if real else None) for f in _REAL}
    pick.update({f: (None if real else getattr(sig, f)) for f in _IQ})
    sp_used = None if noise_cfg is None else noise_cfg.rf_noise
    return Stage5Result(
        config=c, architecture="real" if real else "iq", signal=sig, stage4=r4, noise=nz, rf_noise=sp_used,
        rf_noise_source="none" if sp_used is None else sp_used.source, t_s=sig.t_s, rf_instant_s=tg.rf_instant_s
        if real else tg.i_branch.rf_instant_s, total_output_evaluated=sig.total_output_evaluated,
        total_output_note=sig.total_output_note, uncertain=sig.uncertain, domain_defined_all=sig.domain_defined_all,
        out_of_domain_any=sig.out_of_domain_any, domain_evaluated=MappingProxyType(de),
        noise_converted_evaluated=None if nz is None else nz.converted_evaluated,
        noise_converted_reason=None if nz is None else nz.converted_reason,
        if_impedance_ohm=tg.if_impedance_ohm, rf_impedance_ohm=R_M, provenance=_ro_map(pv.describe()), **pick)
