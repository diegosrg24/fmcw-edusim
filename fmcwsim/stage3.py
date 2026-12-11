"""Stage 3 — integrated simulation interface: Generator -> Transmitter -> Propagation / target scene (increment 3.6).
SYNTHETIC.

One entry point, `simulate(config, t)`, for every waveform family of Stage 1 (sawtooth, triangle, CW, SFCW) and the
authorized Stage 3 target models (stationary and constant-velocity point targets). It only COMPOSES the reviewed
components; it contains no scientific algorithm of its own:
    Stage 1 waveform  ->  Stage 2 `tx_chain.TransmitChain` (amplifier + ideal antenna: EIRP)
                      ->  Stage 3 `moving_scene.MovingScene` (3.5; stationary targets are velocity 0, which
                          reproduces 3.4 `StationaryScene` lags bitwise, record 3.5 J3)
                      ->  per-target 3.3 `MovingEcho.frequency_offset` (comparison quantity, not a beat signal).
Record (model, predictions, verification): docs/reviews/3.6_stage3_integration_validation.md.

WHAT THE OUTPUT IS. Quantities of the wave arriving back at the radar's APERTURE PLANE, compared with the waveform
being transmitted at the same instant t:
    z(t) = sum_i a_i(t) exp(-j L_i(t))  [W^0.5/m]; the combined wave is w(t) = Re{ z(t) exp(j phi_TX(t)) }.
It is NOT a received voltage, an IF or beat signal, a mixer output, a spectrum, a range-Doppler map or a detection.
No receive antenna, load, noise, filter or sampling exists in Stage 3.

CONVENTIONS. v > 0 receding. R_i(t) = R_ref,i + v_i (t - t_ref,i). tau_i(t) of the chosen delay model ('exact'
2 R(t)/(c+v); 'first_order'; 'stop_and_hop'). L_i = phi_TX(t) - phi_TX(t - tau_i) - arg(Gamma_i) (repetition-local,
3.3). Phase model: the Stage 1 generator keyword `model` (chirps 'vco'/'reset', SFCW 'continuous'/'reset'/'coherent',
CW 'vco'); None uses the generator default. |Gamma| enters only a_i (sigma = |Gamma|^2 sigma_ref, 3.2), arg(Gamma)
only L_i. Amplitudes: 3.2 range equation at the range of reflection c tau/2, ZEROTH ORDER in v/c (3.3 S-10).

NUMERICAL VALIDITY. `uncertain` marks instants near a segment boundary where the phase classification is not
reliable (3.3 S-01, the 3.4 echo snap zone; masks of 3.4/3.5). With exclude_uncertain=True (default) every
phase-dependent output is NaN there; masking REFUSES a value, it does not repair it. Under 'stop_and_hop' the
label-dependent fields (delays, ranges of reflection, amplitudes, power densities) are masked as well (review 3.6
R-03); `masked_outputs` lists what is masked. Elsewhere |z - z_exact| <= error_bound, where z_exact is the exact value
OF THE SELECTED delay and amplitude model: it bounds numerical error only, not model error (zeroth order in v/c,
'first_order'/'stop_and_hop' against 'exact'; review 3.6 R-10). Absolute; tested against exact rationals, not proved;
no relative accuracy near a coherent null; SFCW 'coherent' cross-step instants carry no useful accuracy beyond ~1e5 s.
Review 3.6 R-01 (local-time rounding where x and x - tau lie on segments of different slope: triangle apex/valley,
sawtooth ramp/idle) was found OPEN and CORRECTED in increment 3.6c: the 3.4/3.5 bounds add
2 pi ds (D 2 eps |t| + D^2 / 2), D = eps max(|t|, T_rep) (record docs/reviews/3.6c_r01_bound_correction.md).
Non-finite instants give NaN. Configurations
or instants outside the domain (target past the radar, |v| >= c, instants beyond the Stage 1 time limit,
stop-and-hop with CW, unknown phase or delay model) raise ValueError / TypeError from the components when `simulate`
runs; `Stage3Config` itself checks only the types (review 3.6 R-07).
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

import numpy as np

from . import antenna as an
from . import moving_scene as ms
from . import moving_target as mv
from . import provenance as pv
from . import target as tg
from . import transmitter as tx
from . import tx_chain as ch
from . import waveform as wf

UNITS = {
    "t_s": "s", "tx_frequency_hz": "Hz", "eirp_w": "W",
    "delays_s": "s", "reflection_ranges_m": "m", "frequency_offsets_hz": "Hz",
    "amplitudes": "W^0.5/m", "power_densities": "W/m^2", "phase_lags_rad": "rad",
    "phasor": "W^0.5/m (complex, relative to phi_TX(t))", "coherent_power_density": "W/m^2",
    "incoherent_power_density": "W/m^2", "interference_term": "W/m^2", "error_bound": "W^0.5/m",
    "uncertain": "bool",
}
MASKED = ("frequency_offsets_hz", "phase_lags_rad", "phasor", "coherent_power_density", "interference_term")
# 'stop_and_hop' only (review 3.6 R-03): tau uses the repetition label, which Stage 1 may move at uncertain instants
MASKED_STOP_AND_HOP = ("delays_s", "reflection_ranges_m", "amplitudes", "power_densities", "incoherent_power_density")
# error_bound is NaN at uncertain instants whatever exclude_uncertain is: no bound exists there.
# tx_frequency_hz carries the Stage 1 error S eps |t| of a swept frequency at a rounded local instant (3.3 S-16).


@dataclass(frozen=True)
class TargetSpec:
    """One point target. range_m: R_ref >= 0 [m] at t_ref_s [s]; velocity_mps: v [m/s] (> 0 receding, |v| < c);
    reflection: Gamma (complex, |Gamma| <= 1 as in 3.1); rcs_ref_m2: sigma_ref >= 0 [m^2]."""
    range_m: float
    velocity_mps: float = 0.0
    reflection: complex = 1.0
    rcs_ref_m2: float = 1.0
    t_ref_s: float = 0.0

    def point_target(self) -> mv.MovingPointTarget:
        return mv.MovingPointTarget(self.range_m, self.velocity_mps, self.reflection, self.t_ref_s)


@dataclass(frozen=True)
class Stage3Config:
    """Configuration of the integrated Stage 1-3 chain. waveform: a Stage 1 Waveform; tx_config / antenna_config /
    A_in: as Stage 2 `TransmitChain`; targets: TargetSpec items (any number, any order); delay_model: one 3.3 model
    for the scene; phase_model: generator `model` keyword or None (default); phi0: generator phase offset [rad];
    c: propagation speed [m/s]."""
    waveform: wf.Waveform
    tx_config: tx.TxConfig | None = None
    antenna_config: an.AntennaConfig | None = None
    A_in: float = 1.0
    targets: tuple = ()
    delay_model: str = "exact"
    phase_model: str | None = None
    phi0: float = 0.0
    c: float = tg.C0

    def __post_init__(self):
        if not isinstance(self.waveform, wf.Waveform):
            raise TypeError("waveform must be a Stage 1 Waveform")
        tg_ = tuple(self.targets)
        for s in tg_:
            if not isinstance(s, TargetSpec):
                raise TypeError("targets must be TargetSpec items")
        object.__setattr__(self, "targets", tg_)

    def build_chain(self) -> ch.TransmitChain:
        return ch.TransmitChain(self.waveform, self.tx_config, self.antenna_config, A_in=self.A_in)

    def generator_kwargs(self) -> dict:
        kw = {"phi0": self.phi0}
        if self.phase_model is not None:
            kw["model"] = self.phase_model
        return kw


@dataclass(frozen=True)
class Stage3Result:
    """Arrays (read-only) on the instants t; per-target arrays have shape (N,) + t.shape, targets in the INPUT order
    of `config.targets`. Units in `units`; phase-dependent arrays (listed in `masked_outputs`) are NaN where
    `uncertain` is True if exclude_uncertain was True. Every number is SYNTHETIC."""
    config: Stage3Config
    t_s: np.ndarray
    tx_frequency_hz: np.ndarray
    eirp_w: float
    delays_s: np.ndarray
    reflection_ranges_m: np.ndarray
    frequency_offsets_hz: np.ndarray
    amplitudes: np.ndarray
    power_densities: np.ndarray
    phase_lags_rad: np.ndarray
    phasor: np.ndarray
    coherent_power_density: np.ndarray
    incoherent_power_density: np.ndarray
    interference_term: np.ndarray
    error_bound: np.ndarray
    uncertain: np.ndarray
    exclude_uncertain: bool
    units: dict = field(default_factory=lambda: dict(UNITS))
    masked_outputs: tuple = MASKED
    provenance: dict = field(default_factory=dict)
    label: str = "SYNTHETIC"
    scope: str = ("aperture-plane wave relative to the transmitted phase; NOT a received voltage, IF or beat signal, "
                  "mixer output, spectrum, range-Doppler map or detection")


def _ro(a):
    a = np.array(a, copy=True)
    a.setflags(write=False)
    return a


def _input_order(scene: ms.MovingScene, specs) -> list[int]:
    """Canonical index of each input target (stable for duplicates)."""
    canon = [(p.range_ref_m, p.velocity_mps, p.t_ref_s, s, p.reflection.real, p.reflection.imag)
             for p, s in scene.targets]
    used = [False] * len(canon)
    order = []
    for sp in specs:
        p = sp.point_target()
        key = (p.range_ref_m, p.velocity_mps, p.t_ref_s, float(sp.rcs_ref_m2), p.reflection.real, p.reflection.imag)
        for j, k in enumerate(canon):
            if not used[j] and k == key:
                used[j] = True
                order.append(j)
                break
        else:                                                    # pragma: no cover (canonical keys are the inputs)
            raise RuntimeError("target not found in the scene")
    return order


def build_scene(config: Stage3Config) -> ms.MovingScene:
    """The 3.5 scene of the configuration (Stage 2 chain built from the configuration)."""
    return ms.MovingScene(config.build_chain(), [(s.point_target(), s.rcs_ref_m2) for s in config.targets],
                          c=config.c, delay_model=config.delay_model)


def simulate(config: Stage3Config, t, *, exclude_uncertain: bool = True) -> Stage3Result:
    """Evaluate the integrated Stage 1-3 chain at the reception instants t [s] (scalar or array)."""
    if not isinstance(config, Stage3Config):
        raise TypeError("config must be a Stage3Config")
    t = np.asarray(t, dtype=float)
    scene = build_scene(config)
    chain = scene.chain
    kw = config.generator_kwargs()
    order = _input_order(scene, config.targets)
    unc = scene.uncertain(t)

    def per_target(a):
        return a[order] if len(order) else a

    def mask(a):
        return np.where(unc, np.nan, a) if exclude_uncertain else a

    sah = config.delay_model == "stop_and_hop"
    masked = MASKED + (MASKED_STOP_AND_HOP if sah else ())

    def mask_sah(a):
        return mask(a) if sah else a

    off = scene._stack(lambda i, t_: scene.echoes[i].frequency_offset(t_), t)
    out = dict(
        t_s=t,
        tx_frequency_hz=np.asarray(chain.inst_frequency(t), dtype=float),
        delays_s=mask_sah(per_target(scene.delays(t))),
        reflection_ranges_m=mask_sah(per_target(scene._stack(lambda i, t_: scene.echoes[i].range_at_reflection(t_), t))),
        frequency_offsets_hz=mask(per_target(off)),
        amplitudes=mask_sah(per_target(scene.amplitudes(t))),
        power_densities=mask_sah(per_target(scene.power_densities(t))),
        phase_lags_rad=per_target(scene.phase_lags(t, exclude_uncertain=exclude_uncertain, **kw)),
        phasor=scene.phasor(t, exclude_uncertain=exclude_uncertain, **kw),
        coherent_power_density=scene.coherent_power_density(t, exclude_uncertain=exclude_uncertain, **kw),
        incoherent_power_density=mask_sah(scene.incoherent_power_density(t)),
        interference_term=scene.interference_term(t, exclude_uncertain=exclude_uncertain, **kw),
        error_bound=np.asarray(scene.error_bound(t, **kw), dtype=float),    # NaN where uncertain: no bound there
        uncertain=unc,
    )
    out = {k: _ro(v) for k, v in out.items()}
    return Stage3Result(config=config, eirp_w=float(chain.budget().eirp), exclude_uncertain=bool(exclude_uncertain),
                        masked_outputs=masked, provenance=pv.describe(), **out)
