"""PB4 - validated REFERENCE SCENARIOS of the integrated chain (fmcwsim/ext_reference.py). SYNTHETIC. Notes: build_ext/PB4/IMPLEMENTATION_NOTES.md.

Named, parameterized `ext_chain.Scenario` objects for the researcher's oscillation case (f_m = 0.2 Hz, period 5 s; EVERY other value is an EXAMPLE or UNKNOWN: carrier,
sweep, mean range, amplitude, reflections, chains, ADC range and resolution) on each waveform (CW, sawtooth, triangle, SFCW), real and I/Q architecture, one oscillating
target or a heterogeneous scene (static + constant velocity + oscillating), with or without the IF chain, in two scales:

    'lab'     lab-CLASS timing (2.1475 GHz / 505 MHz / 20 ms sweep or 100 x 5.05 MHz steps; CW 2.4 GHz baseband). The RF carrier is NEVER sampled: the E5 difference-channel
              formulation (repetition-local time, Stage 3.3) gives the beat / the settled dwell values on a slow grid (f_s = 2 kHz sawtooth / triangle / SFCW, 40 Hz CW).
    'scaled'  EDUCATIONAL scaling (c = 1000 m/s, kHz carrier) where RF-rate sampling would otherwise be unavoidable (an IF chain on a stepped carrier, the settled-dwell
              staircase through a chain): the oscillation is then 2 Hz (NOT the researcher's 0.2 Hz: the record would exceed 2^16 samples) and stated as such.

Each `ReferenceScenario` carries the `Scenario`, a PLAIN-DATA description for a UI (`description`, `to_plain()`: only dict / list / str / float / int / bool / None), the
observation-time / sampling / unwrap CHECKS computed from the configuration (before any run: record length in periods, 1 / T_obs, samples per period, phase step per slow-time
sample against the unwrap limit lambda / 4, beat against Nyquist, excursion against the range cell, target separation, ...), the list of SUPPORTED / REFUSED / NOT_EVALUATED
stages read from the LIVE `ext_chain.SUPPORT_MATRIX`, the planned DSP steps and the oscillation parameters as GROUND TRUTH (evaluation only; never an estimator input).
Combinations that cannot be built validly are REFUSED (`ExtReferenceRefusal`, `.parameter`); no silent fallback. The six REAL SFCW references are RUN-ONLY by default (the plain
displacement route refuses a real record); the opt-in `sfcw_real_route=True` (PB6g) adds the verified PB6c step with a DECLARED range band where its premise holds.

Classification. exact relation: the bookkeeping of the checks (T_obs = n / f_s, periods = f_m T_obs, resolution 1 / T_obs, phase step 4 pi |v|max T_s / lambda, the beat S 2 R / c).
model approximation: the radar chain of the accepted blocks. numerical discretization: the slow grids. educational simplification: the scaled variants. The effective
wavelengths used by the checks are the nominal c / f (CW), c / f_TX at the window centre (FMCW) and c / (f0 + N df / 2) (SFCW, the band centre: the PB3 fixed-bin law gives
c / (f0 + k_g df) with k_g = N / 2 for Hann, so the check value is within df / 2 / f of it); they are CHECK values, not estimator inputs. Nothing here is certified; laboratory values
are UNKNOWN; no hardware claim; clutter DEFERRED (REFUSED).
"""
from __future__ import annotations

import cmath
import math
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from . import adc as _adc
from . import antenna as _an
from . import dsp_sfcw as _sf
from . import ext_chain as _ec
from . import ext_mixer as _em
from . import if_cascade as _cas
from . import if_filter as _flt
from . import iq as _iq
from . import mixer as _mx
from . import motion_scene as _ms
from . import motion_target as _mt
from . import receiver as _rx
from . import rx_chain as _rc
from . import transmitter as _tx
from . import waveform as _wf

LABEL = "SYNTHETIC"
WAVEFORMS = ("cw", "sawtooth", "triangle", "sfcw")
ARCHITECTURES = ("iq", "real")
SCENES = ("single", "multi")
SCALES = ("lab", "scaled")
CHECK_STATUSES = ("OK", "MARGINAL", "VIOLATED", "NOT_EVALUATED")
F_M_HZ = 0.2                 # the researcher's oscillation frequency [Hz] (period 5 s): the ONLY value of the laboratory case that is not an example
C_LAB = 299792458.0
C_SCALED = 1000.0
MIN_PERIODS, REC_PERIODS = 3.0, 5.0       # dsp_motion observation policy: >= 3 periods, 5 recommended
MAX_SAMPLES = 1 << 16

SCOPE = ("named reference scenarios of the integrated chain for the 0.2 Hz oscillation on CW / sawtooth / triangle / SFCW, real and I/Q, single and heterogeneous scenes, "
         "with their observation / sampling / unwrap checks and the SUPPORTED / REFUSED stages of the live support matrix; synthetic; every value but 0.2 Hz an EXAMPLE")
VALIDITY_NOTE = ("SYNTHETIC EXAMPLES. Laboratory values (carrier, sweep, ranges, amplitudes, reflections, chains, ADC) are UNKNOWN; only the 0.2 Hz oscillation frequency is the "
                 "researcher's case. The checks are computed from the configuration (no run); a VIOLATED check means the recovered quantity is not guaranteed by the stated "
                 "conditions. The oscillation parameters in `oscillation` are GROUND TRUTH for evaluation after the estimates, never an estimator input. No hardware claim; "
                 "clutter DEFERRED; nothing is certified")
UNITS = MappingProxyType({"f_m": "Hz", "x_r": "m (amplitude)", "R_mean": "m", "t_obs": "s", "fs": "Hz", "phase_step": "rad", "speed": "m/s", "beat": "Hz"})
KINDS = MappingProxyType({"scenario": "parameter", "checks": "indicator", "support": "indicator", "oscillation": "ground truth (evaluation only)",
                          "description": "representation"})
CONVENTIONS = MappingProxyType({
    "signs": "R(t) radar-target range, v = dR/dt > 0 receding, f_D = -2 v / lambda, z = I + jQ with the line at +f_b, echo phase -4 pi R / lambda",
    "oscillation": "R(t) = R_mean + x_r sin(2 pi f_m (t - t_ref) + phi_m), x_r >= 0, t_ref = 0 here",
    "checks": "OK: inside the stated condition; MARGINAL: inside by less than the recommended margin; VIOLATED: outside; NOT_EVALUATED: not computable from the configuration"})


class ExtReferenceRefusal(ValueError):
    """A reference scenario that cannot be built validly. `parameter` names the offending argument."""

    def __init__(self, parameter: str, message: str):
        super().__init__(f"{parameter}: {message}")
        self.parameter = parameter


# ====================================================================================================== EXAMPLE configurations
_TXC = _tx.TxConfig(gain_db=13.0, phase_rad=0.7, R_load=50.0)
_ANT = _an.AntennaConfig(20.0, 0.8)
_LAB_RX_CHAIN = _rc.ReceiverChainConfig(50.0, (_rc.RxStage.from_db("LNA", 20.0), _rc.RxStage.from_db("cable", -3.0), _rc.RxStage("phase stage", 1.0, insertion_phase_rad=math.pi / 3)))
_SCALED_RX_CHAIN = _rc.ReceiverChainConfig(50.0, (_rc.RxStage.from_db("LNA", 20.0), _rc.RxStage.from_db("cable", -3.0), _rc.RxStage("1:4 transformer", 1.0, r_out_ohm=200.0),
                                                  _rc.RxStage("phase stage", 1.0, insertion_phase_rad=math.pi / 3)))
_LAB_MIXER = _mx.MixerConfig("multiplier", k_m_per_v=2.0, lo_amplitude_v=0.5, lo_phase_rad=0.3)
_SCALED_MIXER = _mx.MixerConfig("multiplier", k_m_per_v=2.0, lo_amplitude_v=0.5)
_SCALED_ANT = _rx.ReceiveAntennaConfig(10.0, 1.0e3, "constant_aperture")
_LAB_REFL = 0.7 * cmath.exp(0.9j)

# per-waveform scale tables (EXAMPLES). lab FMCW: f_s = 2 kHz (beat 253 Hz at 1.5 m), kept window [2, 19) ms of a 20 ms chirp
_LAB_FS = 2000.0
_LAB_KEEP_UP, _LAB_KEEP_DN = (2.0e-3, 19.0e-3), (22.0e-3, 39.0e-3)
_SCALED_FS_FMCW, _SCALED_FS_SFCW = 8000.0, 8000.0
_SCALED_KEEP = (2.5e-3, 10.0e-3)
_SCALED_KEEP_DN = (12.5e-3, 20.0e-3)
_LAB_SFCW_W = (2.1475e9, 5.05e6, 100, 0.5e-3)          # f0, df, N, T_step (T_step 0.5 ms: ONE sample per dwell over 25 s stays below 2^16; UNKNOWN for a real synthesizer)
_LAB_PHI = 0.8
_SCALED_PHI = 0.9


def _need(value, allowed, name):
    if value not in allowed:
        raise ExtReferenceRefusal(name, f"must be one of {allowed}, got {value!r}")


# ====================================================================================================== result types
@dataclass(frozen=True)
class Check:
    """One observation / sampling / unwrap check of a reference scenario, computed from the configuration. status in CHECK_STATUSES; `relation` is the stated condition
    ('value <relation> limit'); `statement` says what fails if it is violated. kind: indicator."""
    name: str
    value: float
    limit: float
    relation: str
    status: str
    unit: str
    statement: str


@dataclass(frozen=True, eq=False)
class ReferenceScenario:
    """A named reference scenario. scenario: ext_chain.Scenario (run it with `ext_chain.run`, evaluate with `ext_chain.evaluate`); description: plain data for a UI;
    checks: tuple of `Check`; support: tuple of dicts {id, status, parameter, combination} read from the live `ext_chain.SUPPORT_MATRIX`; planned_steps: tuple of dicts
    {name, route, status, reason} (a REFUSED step is described, not placed in the scenario); expected_run: {status, parameter, reason} the outcome of `run` that is known
    from the support matrix (RUNS, or REFUSED_AT_RUN with the named parameter: demonstrated by the tests); oscillation: the GROUND TRUTH oscillation parameters (evaluation only, AFTER
    the estimates). SYNTHETIC."""
    name: str
    waveform: str
    architecture: str
    scene: str
    scale: str
    with_if: bool
    scenario: object
    description: MappingProxyType
    checks: tuple
    support: tuple
    planned_steps: tuple
    oscillation: MappingProxyType
    expected_run: MappingProxyType = None
    units: MappingProxyType = UNITS
    kinds: MappingProxyType = KINDS
    conventions: MappingProxyType = CONVENTIONS
    validity_note: str = VALIDITY_NOTE
    label: str = LABEL
    scope: str = SCOPE

    @property
    def violated(self) -> tuple:
        return tuple(c for c in self.checks if c.status == "VIOLATED")

    def run(self, **kw):
        """ext_chain.run(self.scenario, **kw) (no new physics)."""
        return _ec.run(self.scenario, **kw)

    def to_plain(self) -> dict:
        """The plain-data description (deep copy: dict / list / str / float / int / bool / None only), including checks, support and planned steps."""
        d = _plain(self.description)
        d["checks"] = [dict(name=c.name, value=_f(c.value), limit=_f(c.limit), relation=c.relation, status=c.status, unit=c.unit, statement=c.statement) for c in self.checks]
        d["support"] = [dict(s) for s in self.support]
        d["planned_steps"] = [dict(s) for s in self.planned_steps]
        d["expected_run"] = _plain(self.expected_run)
        d["oscillation_ground_truth_evaluation_only"] = _plain(self.oscillation)
        d["label"] = self.label
        d["scope"] = self.scope
        d["validity_note"] = self.validity_note
        return d


def _f(x):
    x = float(x)
    return x if math.isfinite(x) else None


def _plain(x):
    if isinstance(x, (dict, MappingProxyType)):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, (bool, str)) or x is None:
        return x
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return _f(x)
    if isinstance(x, complex):
        return [_f(x.real), _f(x.imag)]
    raise TypeError(f"not plain data: {type(x).__name__}")


# ====================================================================================================== checks (configuration only)
def _rel_check(name, value, limit, relation, unit, statement, *, margin=None):
    """status of `value relation limit`: '<' (value < limit), '>=' (value >= limit). margin: for '>=' the recommended value (MARGINAL between limit and margin)."""
    if not (math.isfinite(value) and math.isfinite(limit)):
        return Check(name, value, limit, relation, "NOT_EVALUATED", unit, statement)
    if relation == "<=":
        return Check(name, float(value), float(limit), relation, "OK" if value <= limit else "VIOLATED", unit, statement)
    if relation == "<":
        ok = value < limit
        status = "OK" if (ok and value < 0.5 * limit) else ("MARGINAL" if ok else "VIOLATED")
    else:
        ok = value >= limit
        rec = limit if margin is None else margin
        status = "OK" if value >= rec else ("MARGINAL" if ok else "VIOLATED")
    return Check(name, float(value), float(limit), relation, status, unit, statement)


def _checks(sp) -> tuple:
    """The observation / sampling / unwrap checks of a spec (configuration only, no run)."""
    f_m, x_r, c = sp["f_m"], sp["x_r"], sp["c"]
    t_obs = sp["n"] / sp["fs"]
    periods = f_m * t_obs
    t_slow = sp["t_slow"]
    lam = sp["lambda_eff"]
    v_max = 2.0 * math.pi * f_m * x_r
    out = [
        _rel_check("observation_periods", periods, MIN_PERIODS, ">=", "periods", "an amplitude / frequency fit needs several periods (dsp_motion: >= 3, 5 recommended)", margin=REC_PERIODS),
        Check("frequency_resolution", 1.0 / t_obs, f_m, "<", "OK" if 1.0 / t_obs < 0.5 * f_m else ("MARGINAL" if 1.0 / t_obs < f_m else "VIOLATED"), "Hz",
              "the frequency resolution 1 / T_obs must be well below f_m (zero padding does not improve it)"),
        _rel_check("slow_time_samples_per_period", (1.0 / f_m) / t_slow, 2.0, ">=", "samples", "sampling of the displacement series: more than 2 samples per period", margin=10.0),
        _rel_check("unwrap_phase_step", 4.0 * math.pi * v_max * t_slow / lam, math.pi, "<", "rad",
                   "phase increment per slow-time sample below pi, i.e. |v|max T_s < lambda / 4 (no silent unwrap beyond it)"),
        _rel_check("peak_speed_over_c", v_max / c, 1.0, "<", "1", "the retarded-time root is unique only while |v| < c (E3a)"),
    ]
    if sp.get("cell_m"):
        out.append(_rel_check("excursion_over_range_cell", 2.0 * x_r / sp["cell_m"], 1.0, "<", "1",
                              "the peak-to-peak excursion must stay inside one range cell (no range migration of the selected bin)"))
    if sp.get("beat_hz") is not None:
        out.append(_rel_check("beat_over_nyquist", max(sp["beat_hz"]), sp["fs"] / 2.0, "<", "Hz", "every beat line (the farthest target included) must be below f_s / 2 (no alias)"))
    if sp.get("separation_cells") is not None:
        out.append(_rel_check("min_target_separation_cells", sp["separation_cells"], 2.5, ">=", "cells",
                              "targets closer than ~2.5 Hann cells leak into the oscillating bin (the PB3 first-order leakage model applies above ~2.5)", margin=4.0))
    if sp.get("cw_beta") is not None:
        out.append(Check("phase_excursion_beta", sp["cw_beta"], 0.0, ">", "OK" if sp["cw_beta"] > 0.0 else "VIOLATED", "rad",
                         "beta = 4 pi x_r / lambda: the Jacobi-Anger line amplitudes J_n(beta); a REAL channel identifies x_r only through two same-parity harmonics (needs beta ~ 1)"))
    if sp.get("dwell_samples") is not None:
        out.append(_rel_check("samples_per_dwell", float(sp["dwell_samples"]), 1.0, ">=", "samples", "at least min_samples_per_dwell settled samples per dwell (dsp_sfcw)", margin=2.0))
    if sp.get("real_route"):
        rr = sp["real_route"]
        out.append(_rel_check("real_route_lower_half", rr["farthest_target_m"], rr["half_range_m"], "<", "m",
                              "PB6c real-record route: every target must lie in the lower half (0, c / (4 df)) of the unambiguous range (the premise is DECLARED by plan.max_range_m and "
                              "cannot be checked from a real record)"))
        out.append(_rel_check("real_route_band_inside_plan", rr["range_band_m"][1], rr["max_range_m"], "<=", "m", "the declared band must satisfy 0 < R_lo < R_hi <= plan.max_range_m"))
    out.append(_rel_check("record_length", float(sp["n"]), float(MAX_SAMPLES), "<=", "samples", "memory policy of the reference scenarios (2^16 samples)"))
    return tuple(out)


# ====================================================================================================== scene definitions
def _osc(r, x_r, f, phi, refl):
    return _mt.MotionTargetSpec(_mt.SinusoidalTrajectory(r, x_r, f, phi, 0.0), refl, 1.0)


def _targets(sp_kind, scene, osc_spec, cell, r0, *, static_refl, static_gap, cv_refl, cv_gap, cv_v):
    """(target specs, table rows) of a single / heterogeneous scene: oscillating at r0, static at r0 + static_gap cells, constant velocity at r0 + cv_gap cells receding at cv_v."""
    specs = [osc_spec]
    rows = [dict(kind="oscillating", R_mean_m=r0)]
    if scene == "multi":
        specs.append(_mt.MotionTargetSpec(_mt.StaticTrajectory(r0 + static_gap * cell), static_refl, 1.0))
        rows.append(dict(kind="static", R_m=r0 + static_gap * cell, reflection=complex(static_refl)))
        specs.append(_mt.MotionTargetSpec(_mt.ConstantVelocityTrajectory(r0 + cv_gap * cell, cv_v), cv_refl, 1.0))
        rows.append(dict(kind="constant_velocity", R0_m=r0 + cv_gap * cell, v_mps=cv_v, reflection=complex(cv_refl)))
    return specs, rows


def _if_chain(scale, waveform):
    if waveform == "cw":
        return _cas.IFChain(lpf=_flt.design("butterworth", 2, 1.0)), "Butterworth order 2 low-pass, 1 Hz corner (DC-coupled)"
    if scale == "lab":
        return _cas.IFChain(lpf=_flt.design("butterworth", 2, 800.0)), "Butterworth order 2 low-pass, 800 Hz corner (DC-coupled)"
    return _cas.IFChain(lpf=_flt.design("butterworth", 2, 3000.0)), "Butterworth order 2 low-pass, 3 kHz corner (DC-coupled)"


def _lab_cw(architecture, scene, with_if, bits, n_periods):
    amp = 3.0e-3 if architecture == "iq" else 1.0e-2           # a real channel identifies x_r only through two same-parity harmonics: beta ~ 1 (E8c / E9-S7)
    case = _mt.laboratory_oscillation_case(range_mean_m=1.5, amplitude_m=amp, frequency_hz=F_M_HZ, carrier_hz=2.4e9, phase_rad=_LAB_PHI, reflection=_LAB_REFL)
    lam = case.wavelength_m
    extra, rows = [], [dict(kind="oscillating", R_mean_m=1.5)]
    if scene == "multi":
        v = 0.5 * lam / 2.0           # f_D = -2 v / lambda = -0.5 Hz: between the 2nd (0.4 Hz) and 3rd (0.6 Hz) harmonic lines, 2.5 resolution cells from each
        extra = [_mt.MotionTargetSpec(_mt.StaticTrajectory(2.7), 0.3 * cmath.exp(0.4j), 1.0), _mt.MotionTargetSpec(_mt.ConstantVelocityTrajectory(3.2, v), 0.02, 1.0)]
        rows += [dict(kind="static", R_m=2.7, reflection=0.3 * cmath.exp(0.4j)), dict(kind="constant_velocity", R0_m=3.2, v_mps=v, reflection=0.02 + 0j)]
    iq = _iq.IQConfig() if architecture == "iq" else None
    if scene == "multi" and with_if:
        n_periods = max(n_periods, REC_PERIODS) + 1.0          # one leading period leaves the IF chain start-up transient outside the analysed window
    fs = 40.0
    sc0 = _ec.laboratory_scenario(case, n_periods=n_periods, fs_hz=fs, iq=iq, chain=_LAB_RX_CHAIN, extra_targets=tuple(extra))
    n = sc0.n_samples
    chain, chain_text = _if_chain("lab", "cw")
    ifs = None
    if with_if:
        if scene == "single":
            ifs = _ec.IFSpec(chain, output_tolerance_v=1.0e-3, initial_state="periodic", period_s=1.0 / F_M_HZ)
        else:
            ifs = _ec.IFSpec(chain, output_tolerance_v=1.0e-3, initial_state="rest")
    cfg = _adc.ADCConfig(bits, 0.0125 if scene == "single" else 0.025)
    win = (1.0 / F_M_HZ, n / fs) if (scene == "multi" and with_if) else None
    steps, planned = [], []
    p_side = dict(wavelength_m=lam, f_bracket_hz=(0.15, 0.25), t_ref_s=0.0)
    if win is not None:
        p_side["record_window_s"] = win
    if architecture == "iq" and scene == "single":
        p_disp = dict(wavelength_m=lam, dc="none", fit_bracket_hz=(0.15, 0.25), t_ref_s=0.0)
        steps.append(_ec.DSPStep("disp", "cw_displacement", p_disp))
        planned.append(dict(name="disp", route="cw_displacement", status="SUPPORTED", reason="signed displacement; dc='none' is the HYPOTHESIS of no static component (true here)"))
    elif architecture == "iq":
        planned.append(dict(name="disp", route="cw_displacement", status="NOT_PLANNED",
                            reason="a heterogeneous scene has a static component (dc='none' contradicted) and the beta = 0.3 arc is too small for dc='fit': the DC-immune sidebands are used"))
    else:
        planned.append(dict(name="disp", route="cw_displacement", status="REFUSED", reason="REFUSED, parameter 'record': a real channel has no unique phase (R-REAL-SIGNED)"))
    steps.append(_ec.DSPStep("side", "cw_sidebands", p_side))
    planned.append(dict(name="side", route="cw_sidebands", status="SUPPORTED", reason="Jacobi-Anger sidebands (DC-immune); x_r from |.| (the sign is not identifiable for a real channel)"))
    sc = _ec.Scenario(sc0.mixer, fs, n, 0.0, "ref_cw", None, ifs, _ec.ADCSpec(cfg), tuple(steps), masked_policy="refuse")
    beta = 4.0 * math.pi * amp / lam
    spec = dict(waveform="cw", n=n, fs=fs, t_slow=1.0 / fs, lambda_eff=lam, c=C_LAB, f_m=F_M_HZ, x_r=amp, cell_m=None, beat_hz=None, separation_cells=None, cw_beta=beta,
                dwell_samples=None, carrier_hz=2.4e9, record_window_s=win)
    if scene == "multi":
        spec["extra_checks"] = [("cv_line_offset_from_harmonics_hz", 0.1, 1.0 / (n / fs))]
    desc = dict(carrier_hz=2.4e9, wavelength_m=lam, ranges=rows, chain=chain_text if with_if else None, adc_bits=bits, adc_vref_v=cfg.v_ref_v, fs_hz=fs, n_samples=n, t_obs_s=n / fs,
                architecture=architecture, rf_sampling="none (baseband I/Q of the difference channel)", record_window_s=win, initial_state=None if ifs is None else ifs.initial_state)
    return sc, spec, desc, planned, case


def _chirp_waveform(waveform, scale):
    if scale == "lab":
        cfg = _wf.example_lab_like()
        if waveform == "triangle":
            cfg = _wf.ChirpConfig(f0=cfg.f0, B=cfg.B, Tc=cfg.Tc, T_idle=0.0, waveform="triangle", K_v=cfg.K_v, V0=cfg.V0)
        return _wf.make_waveform(cfg)
    return _wf.make_waveform(_wf.example_scaled(waveform))


def _fmcw(waveform, architecture, scene, scale, with_if, bits, n_periods):
    lab = scale == "lab"
    w = _chirp_waveform(waveform, scale)
    c = C_LAB if lab else C_SCALED
    fs = _LAB_FS if lab else _SCALED_FS_FMCW
    t_rep = float(w.T_rep)
    spb = int(round(t_rep * fs))
    if abs(spb - t_rep * fs) > 1e-9:
        raise ExtReferenceRefusal("scale", f"T_rep * f_s = {t_rep * fs!r} is not an integer: the record must hold whole repetitions")
    f_m = F_M_HZ if lab else 2.0
    x_r = 3.0e-3 if lab else 3.0e-2
    r0 = 1.5 if lab else 0.9
    phi = _LAB_PHI if lab else _SCALED_PHI
    s_hz = float(w.cfg.B / w.cfg.Tc)
    keep_up = _LAB_KEEP_UP if lab else _SCALED_KEEP
    keep_dn = _LAB_KEEP_DN if lab else _SCALED_KEEP_DN
    n_rep = int(math.ceil(n_periods / f_m / t_rep - 1e-9))
    n = n_rep * spb
    t_win = keep_up[1] - keep_up[0]
    cell = c / (2.0 * s_hz * t_win)
    refl = _LAB_REFL if lab else 1.0
    if lab:
        specs, rows = _targets("fmcw", scene, _osc(r0, x_r, f_m, phi, refl), cell, r0, static_refl=0.5 * cmath.exp(-0.4j), static_gap=4.5, cv_refl=0.4, cv_gap=7.0, cv_v=0.05)
    else:
        # the static target sits 3 cells BELOW the oscillating one (E9 S2: R = 0.4 m), the constant-velocity one 4.2 cells above (R = 1.6 m, v = +0.2 m/s)
        specs, rows = _targets("fmcw", scene, _osc(r0, x_r, f_m, phi, refl), cell, r0, static_refl=0.6, static_gap=-3.0, cv_refl=1.0, cv_gap=4.2, cv_v=0.2)
    iq = _iq.IQConfig() if architecture == "iq" else None
    a_in = 0.3 if lab else 0.01
    ant_rx = _rx.ReceiveAntennaConfig(gain=10.0, f_ref_hz=2.4e9, aperture_size_m=0.22) if lab else _SCALED_ANT
    scene_cfg = _ms.MotionSceneConfig(w, _TXC, _ANT, a_in, tuple(specs), "exact", "vco", 0.0, c)
    mix = _em.ExtendedMixerConfig(scene_cfg, ant_rx, _LAB_MIXER if lab else _SCALED_MIXER, chain=_LAB_RX_CHAIN if lab else _SCALED_RX_CHAIN, iq=iq)
    vref = 0.5 if lab else 2.0
    cfg = _adc.ADCConfig(bits, vref)
    chain, chain_text = _if_chain(scale, waveform)
    ifs = _ec.OscSweptIFSpec(chain, output_tolerance_v=0.5 if lab else (5.0 if scene == "single" else 20.0), settling_policy="flag") if with_if else None
    # DSP: the slow-time displacement of the oscillating bin (declared range) of each ramp
    f_tx = lambda keep: float(w.inst_frequency(np.array([0.5 * (keep[0] + keep[1])]))[0])           # noqa: E731
    base = dict(t_rep_s=t_rep, t_keep_start_s=keep_up[0], t_keep_stop_s=keep_up[1], slope_hz_per_s=s_hz, c_mps=c, range_m=r0, dc="none", t_ref_s=0.0,
                fit_bracket_hz=(0.1, 0.4) if lab else (1.5, 2.6), n_fft=1024, taper_correction=(architecture == "iq" and scene == "single"))
    steps, planned = [], []
    ramps = [("sawtooth", keep_up, s_hz)] if waveform == "sawtooth" else [("triangle_up", keep_up, s_hz), ("triangle_down", keep_dn, -s_hz)]
    for ramp, keep, slope in ramps:
        p = dict(base, ramp=ramp, t_keep_start_s=keep[0], t_keep_stop_s=keep[1], slope_hz_per_s=slope, carrier_hz_at_window_centre=f_tx(keep))
        if architecture == "real":
            p["beat_sign"] = -1 if slope > 0 else 1        # f_b = -S tau + f_D has the sign of -S (project convention): a DECLARED hypothesis of a real record
        nm = "disp" if waveform == "sawtooth" else ("disp_up" if ramp == "triangle_up" else "disp_down")
        steps.append(_ec.DSPStep(nm, "fmcw_displacement", p))
        planned.append(dict(name=nm, route="fmcw_displacement", status="SUPPORTED",
                            reason=("I/Q: signed displacement of the declared range bin, taper_correction on (PB3)" if architecture == "iq"
                                    else "REAL record: beat_sign = -sign(S) is a DECLARED hypothesis (a wrong sign reverses the displacement)")))
    beat = [2.0 * s_hz * (rows[i].get("R_mean_m", rows[i].get("R_m", rows[i].get("R0_m"))) + (rows[i].get("v_mps", 0.0) * n / fs if rows[i]["kind"] == "constant_velocity" else 0.0)) / c
            for i in range(len(rows))]
    sc = _ec.Scenario(mix, fs, n, 0.0, f"ref_{waveform}", None, ifs, _ec.ADCSpec(cfg), tuple(steps), masked_policy="placeholder_zero")
    f_c = f_tx(keep_up)
    spec = dict(waveform=waveform, n=n, fs=fs, t_slow=t_rep, lambda_eff=c / f_c, c=c, f_m=f_m, x_r=x_r, cell_m=cell, beat_hz=beat, cw_beta=None, dwell_samples=None,
                separation_cells=None if scene == "single" else min(abs(rows[i].get("R_m", rows[i].get("R0_m", r0)) - r0) for i in (1, 2)) / cell)
    desc = dict(waveform=dict(kind=waveform, f0_hz=float(w.cfg.f0), bandwidth_hz=float(w.cfg.B), chirp_s=float(w.cfg.Tc), t_rep_s=t_rep, slope_hz_per_s=s_hz), c_mps=c, ranges=rows,
                chain=chain_text if with_if else None, adc_bits=bits, adc_vref_v=vref, fs_hz=fs, n_samples=n, n_repetitions=n_rep, t_obs_s=n / fs,
                kept_window_s=list(keep_up), range_cell_m=cell, architecture=architecture,
                rf_sampling=("none: the E5 difference channel (repetition-local time) gives the beat on the slow grid" if lab else "scaled scene: c = 1000 m/s, kHz carrier"))
    return sc, spec, desc, planned


REAL_ROUTE_BAND_HALF_WIDTH_M = MappingProxyType({"lab": 0.3, "scaled": 0.03})       # EXAMPLE half-widths of the DECLARED band about the oscillating target's mean range (PB6g)
REAL_ROUTE_MAX_RANGE_FRACTION = 0.9                                                 # plan.max_range_m = 0.9 c / (4 df) for the scaled scene (< c / (4 df): the declared lower-half premise)


def _real_route_ranges(rows, n, fs):
    """Largest range [m] any target of the scene reaches over the record (the oscillating one at its mean range, the constant-velocity one at R0 + v T_obs): the lower-half premise check."""
    t_obs = n / fs
    out = []
    for r in rows:
        if r["kind"] == "oscillating":
            out.append(r["R_mean_m"])
        elif r["kind"] == "static":
            out.append(r["R_m"])
        else:
            out.append(r["R0_m"] + max(r["v_mps"], 0.0) * t_obs)
    return max(out)


def _sfcw(architecture, scene, scale, with_if, bits, n_periods, real_route=False):
    lab = scale == "lab"
    if lab and with_if:
        raise ExtReferenceRefusal("with_if", "the lab-class SFCW through an IF chain needs several samples per dwell (the chain settles inside the dwell) over 5 periods = 25 s, i.e. "
                                              "> 2^16 samples at the 0.5 ms dwell; use scale='scaled' (documented)")
    if lab:
        f0, df, nst, t_step = _LAB_SFCW_W
        w = _wf.SteppedFrequencyWaveform(f0, df, nst, t_step)
        c, fs, x_r, r0, f_m, phi, refl, a_in = C_LAB, 1.0 / t_step, 3.0e-3, 1.5, F_M_HZ, _LAB_PHI, _LAB_REFL, None
        spd = 1
    else:
        w = _wf.example_sfcw_scaled(4.0e-3)
        c, fs, x_r, r0, f_m, phi, refl = C_SCALED, _SCALED_FS_SFCW, 3.0e-2, 0.3, 2.0, _SCALED_PHI, 1.0
        t_step = float(w.T_step)
        spd = int(round(t_step * fs))
    f0, df, nst = float(w.f0), float(w.df), int(w.N)
    t_sweep = nst * t_step
    n_sw = int(math.ceil(n_periods / f_m / t_sweep - 1e-9))
    n = n_sw * nst * spd
    cell = c / (2.0 * nst * df)
    if lab:
        specs, rows = _targets("sfcw", scene, _osc(r0, x_r, f_m, phi, refl), cell, r0, static_refl=0.5 * cmath.exp(-0.4j), static_gap=3.0, cv_refl=0.4, cv_gap=6.0, cv_v=0.05)
    else:
        specs, rows = _targets("sfcw", scene, _osc(r0, x_r, f_m, phi, refl), cell, r0, static_refl=0.5 * cmath.exp(-0.4j), static_gap=3.0, cv_refl=0.5, cv_gap=4.8, cv_v=0.02)
    iq = _iq.IQConfig() if architecture == "iq" else None
    if lab:
        scene_cfg = _ms.MotionSceneConfig(w, _TXC, _ANT, 0.3, tuple(specs), "exact", "coherent", 0.0, c)
        mix = _em.ExtendedMixerConfig(scene_cfg, _rx.ReceiveAntennaConfig(gain=10.0, f_ref_hz=2.4e9, aperture_size_m=0.22), _LAB_MIXER, chain=_LAB_RX_CHAIN, iq=iq)
        vref, rmax = 0.25, 6.0
        t0 = t_step / 2.0
    else:
        scene_cfg = _ms.MotionSceneConfig(w, _TXC, _ANT, 1.0e-3, tuple(specs), "exact", "coherent", 0.0, c)
        mix = _em.ExtendedMixerConfig(scene_cfg, _SCALED_ANT, _SCALED_MIXER, chain=_SCALED_RX_CHAIN, iq=iq)
        vref, rmax = 1.0, 0.99
        t0 = t_step / (2 * spd)
    cfg = _adc.ADCConfig(bits, vref)
    chain, chain_text = _if_chain(scale, "sfcw")
    ifs = _ec.OscSweptIFSpec(chain, output_tolerance_v=5.0, settling_policy="flag") if with_if else None
    real_info = None
    if real_route:
        # PB6g (PB6c verified): the REAL-record route with a DECLARED range band. Its premise is that EVERY target lies in the lower half (0, c / (4 df)) of the unambiguous range: the
        # scene is checked from the configuration and REFUSED (named 'sfcw_real_route') when it is not (the PB6c scaled heterogeneous scene: static line at 0.675 m > 0.5 m, a silent -1.5 %).
        r_far = _real_route_ranges(rows, n, fs)
        half = c / (4.0 * df)
        if not r_far < half:
            raise ExtReferenceRefusal("sfcw_real_route", f"the scene reaches {r_far:.4g} m >= c / (4 df) = {half:.4g} m: the real-record route is sign-safe only when every target lies in the lower "
                                                         "half of the unambiguous range, and a premise violation by another target is SILENT in the recovered amplitude (PB6c: -1.5 % against "
                                                         "the I/Q route for the scaled heterogeneous scene); this reference stays RUN-ONLY")
        if not lab:
            rmax = REAL_ROUTE_MAX_RANGE_FRACTION * half
        real_info = dict(range_band_m=(r0 - REAL_ROUTE_BAND_HALF_WIDTH_M[scale], r0 + REAL_ROUTE_BAND_HALF_WIDTH_M[scale]), max_range_m=rmax, half_range_m=half, farthest_target_m=r_far)
    plan = _sf.SfcwPlan.from_waveform(w, phase_convention="coherent", settle_s=1.0e-6 if lab else 2.0e-3, max_range_m=rmax, c_mps=c, min_samples_per_dwell=1)
    steps, planned = [], []
    if architecture == "iq":
        p = dict(plan=plan, window="hann", n_fft=64 if not lab else None, dc="none", centroid="measured_taper" if scene == "single" else "weights", range_m=r0, f_bracket_hz=(0.1, 0.4) if lab else (1.5, 2.6), t_ref_s=0.0)
        if p["n_fft"] is None:
            del p["n_fft"]
        steps.append(_ec.DSPStep("disp", "sfcw_displacement", p))
        planned.append(dict(name="disp", route="sfcw_displacement", status="SUPPORTED",
                            reason="PB3: per-sweep profile bin at the DECLARED range, explicit unwrap, lambda_eff = c / (f0 + k_g df); dc='none' is a HYPOTHESIS (dc='fit' is refused for the small arc)"))
    elif real_route:
        p = dict(plan=plan, range_band_m=real_info["range_band_m"], window="hann", dc="none", centroid="weights", range_m=r0, f_bracket_hz=(0.1, 0.4) if lab else (1.5, 2.6), t_ref_s=0.0)
        if not lab:
            p["n_fft"] = 64
        steps.append(_ec.DSPStep("disp", "sfcw_displacement", p))
        planned.append(dict(name="disp", route="sfcw_displacement", status="SUPPORTED",
                            reason=f"PB6c real-record route (S-SFCW-DISPLACEMENT-REAL-BAND): the positive range BAND {real_info['range_band_m']} m is DECLARED and fixes the SIGN; plan.max_range_m = "
                                   f"{rmax:g} m < c / (4 df) = {real_info['half_range_m']:g} m declares every target in the lower half (not checkable from a real record: N-SFCW-REAL-PREMISE); "
                                   "mirror bounds reported by evaluate(); dc='none' is a HYPOTHESIS (no static component in the bin); the taper is not measurable ('weights' centroid: first-order "
                                   "scale error)"))
    else:
        planned.append(dict(name="disp", route="sfcw_displacement", status="REFUSED",
                            reason="REFUSED, parameter 'record': the PLAIN route is NOT IMPLEMENTED / NOT VERIFIED for a real SFCW record -- the accepted estimator refuses it (conjugate-symmetric profile); "
                                   "the signed route needing a DECLARED positive range band exists (PB6c, S-SFCW-DISPLACEMENT-REAL-BAND) and is added by reference_scenario(..., sfcw_real_route=True) "
                                   "where its premises hold; this DEFAULT scenario is RUN-ONLY, with no recovery step (R-SFCW-DISPLACEMENT-REAL)"))
    sc = _ec.Scenario(mix, fs, n, t0, "ref_sfcw", None, ifs, _ec.ADCSpec(cfg), tuple(steps), masked_policy="refuse")
    lam = c / (f0 + 0.5 * nst * df)
    beat = None
    spec = dict(waveform="sfcw", n=n, fs=fs, t_slow=t_sweep, lambda_eff=lam, c=c, f_m=f_m, x_r=x_r, cell_m=cell, beat_hz=beat, cw_beta=None, dwell_samples=spd,
                separation_cells=None if scene == "single" else min(abs(rows[i].get("R_m", rows[i].get("R0_m", r0)) - r0) for i in (1, 2)) / cell, real_route=real_info)
    desc = dict(waveform=dict(kind="sfcw", f0_hz=f0, step_hz=df, n_steps=nst, t_step_s=t_step, t_sweep_s=t_sweep), c_mps=c, ranges=rows, chain=chain_text if with_if else None,
                adc_bits=bits, adc_vref_v=vref, fs_hz=fs, samples_per_dwell=spd, n_samples=n, n_sweeps=n_sw, t_obs_s=n / fs, range_cell_m=cell, unambiguous_range_m=c / (2.0 * df),
                architecture=architecture,
                rf_sampling=("none: the E5 difference channel gives the settled dwell values (1 sample per dwell)" if lab else "scaled scene: c = 1000 m/s, kHz carrier, 16 samples per dwell"))
    if real_info is not None:
        desc["sfcw_real_route"] = dict(real_info, status="PB6c route, premise DECLARED (N-SFCW-REAL-PREMISE)")
    return sc, spec, desc, planned


# ====================================================================================================== support list
def _support_ids(waveform, architecture, scene, with_if, scale, real_route=False) -> tuple:
    ids = ["N-OSC-BOUND", "N-RECORD-CERTIFIED", "R-CLUTTER", "R-GROUND-TRUTH-ESTIMATOR"]
    if waveform == "cw":
        ids.append("R-REAL-SIGNED" if architecture == "real" else "S-CW-OSC-IQ-IF-ADC-DSP")
        if with_if:
            ids += ["N-NOISE-BOUND"]
    else:
        if with_if:
            ids += ["S-OSC-SWEPT-IF", "R-OSC-SWEPT-IF", "R-OSC-SWEPT-IF-PERIODIC", "R-IF-TOTAL"]
            if scene == "multi":
                ids.append("S-CV-IF")
            if _lab_multi_swept_if(waveform, scene, scale):
                ids.append("R-IF-BOUND-TOLERANCE")
        else:
            ids.append("S-OSC-SWEPT-NOIF")
        if waveform == "sfcw":
            if architecture == "iq":
                ids.append("S-SFCW-DISPLACEMENT")
            elif real_route:
                ids += ["S-SFCW-DISPLACEMENT-REAL-BAND", "R-SFCW-REAL-BAND", "N-SFCW-REAL-PREMISE"]
            else:
                ids.append("R-SFCW-DISPLACEMENT-REAL")
            if with_if:
                ids.append("R-SFCW-SETTLING")
    return tuple(dict.fromkeys(ids))


def _lab_multi_swept_if(waveform, scene, scale) -> bool:
    """The combination whose run is REFUSED by the accepted propagator: a lab-class sawtooth / triangle with static / constant-velocity rows through the IF chain (R-IF-BOUND-TOLERANCE)."""
    return waveform in ("sawtooth", "triangle") and scene == "multi" and scale == "lab"


def _expected_run(waveform, scene, scale, with_if) -> dict:
    if with_if and _lab_multi_swept_if(waveform, scene, scale):
        return dict(status="REFUSED_AT_RUN", parameter="if_spec.output_tolerance_v",
                    reason="R-IF-BOUND-TOLERANCE: the DERIVED bound of the static / constant-velocity rows on the lab-class 2 kHz grid is 5.7e4 V (sawtooth: the accepted 6.2a hold "
                           "rule at the chirp boundaries) or 3.6e2 V (triangle: the FOH curvature term of the 874 Hz line) against the 0.5 V tolerance; the scaled variant of the "
                           "same scene runs (tolerance 20 V, bound reported)")
    return dict(status="RUNS", parameter=None, reason="every stage of the combination is SUPPORTED in the matrix")


def _support(ids) -> tuple:
    byid = {e.id: e for e in _ec.SUPPORT_MATRIX}
    out = []
    for i in ids:
        e = byid[i]
        out.append(dict(id=e.id, status=e.status, parameter=e.parameter, combination=e.combination))
    return tuple(out)


# ====================================================================================================== public API
def reference_scenario(waveform: str, *, architecture: str = "iq", scene: str = "single", scale: str = "lab", with_if: bool = False, bits: int = 12,
                       n_periods: float = 5.0, sfcw_real_route: bool = False) -> ReferenceScenario:
    """The reference scenario of the 0.2 Hz oscillation (see the module docstring). waveform in WAVEFORMS, architecture 'iq' | 'real', scene 'single' (one oscillating target) |
    'multi' (static + constant velocity + oscillating), scale 'lab' | 'scaled' (CW has no scaled variant: REFUSED 'scale'), with_if: the IF chain (E6; swept / stepped
    waveforms use the PB1 opt-in `OscSweptIFSpec`), bits: ADC resolution (EXAMPLE), n_periods: record length in periods of the oscillation (>= 3 recommended 5). Unbuildable
    combinations are REFUSED with `ExtReferenceRefusal.parameter`. sfcw_real_route (PB6g, opt-in, default False = the unchanged RUN-ONLY references): add the PB6c
    real-record displacement step (route 'sfcw_displacement' with a DECLARED positive range band) to a REAL SFCW reference whose premise holds (every target in the lower half
    (0, c / (4 df)) of the unambiguous range: the lab single / heterogeneous scenes and the scaled single scene, with or without the IF chain); anything else is REFUSED with
    parameter 'sfcw_real_route' (the scaled heterogeneous scene violates the premise: RUN-ONLY). Returns a `ReferenceScenario`; nothing is run."""
    _need(waveform, WAVEFORMS, "waveform")
    _need(architecture, ARCHITECTURES, "architecture")
    _need(scene, SCENES, "scene")
    _need(scale, SCALES, "scale")
    if not isinstance(with_if, bool):
        raise ExtReferenceRefusal("with_if", "must be a bool")
    if isinstance(bits, bool) or not isinstance(bits, (int, np.integer)) or not 4 <= int(bits) <= 24:
        raise ExtReferenceRefusal("bits", f"must be an integer in [4, 24], got {bits!r}")
    n_periods = float(n_periods)
    if not math.isfinite(n_periods) or n_periods <= 0.0:
        raise ExtReferenceRefusal("n_periods", "must be a positive number")
    if not isinstance(sfcw_real_route, bool):
        raise ExtReferenceRefusal("sfcw_real_route", "must be a bool")
    if sfcw_real_route and not (waveform == "sfcw" and architecture == "real"):
        raise ExtReferenceRefusal("sfcw_real_route", "the real-record displacement route applies to the REAL SFCW references only (the I/Q SFCW and every other reference have their own routes)")
    if waveform == "cw" and scale == "scaled":
        raise ExtReferenceRefusal("scale", "the CW lab case is a BASEBAND (difference channel) record at 40 Hz: it needs no RF-rate sampling, so it has no scaled variant")
    if waveform == "cw":
        sc, sp, desc, planned, case = _lab_cw(architecture, scene, with_if, int(bits), n_periods)
        tr = case.spec.trajectory
        osc = dict(R_mean_m=tr.range_mean_m, x_r_m=tr.amplitude_m, f_m_hz=tr.frequency_hz, phi_m_rad=tr.phase_rad, t_ref_s=tr.t_ref_s)
    elif waveform == "sfcw":
        sc, sp, desc, planned = _sfcw(architecture, scene, scale, with_if, int(bits), n_periods, sfcw_real_route)
        tr = sc.mixer.scene.targets[0].trajectory
        osc = dict(R_mean_m=tr.range_mean_m, x_r_m=tr.amplitude_m, f_m_hz=tr.frequency_hz, phi_m_rad=tr.phase_rad, t_ref_s=tr.t_ref_s)
    else:
        sc, sp, desc, planned = _fmcw(waveform, architecture, scene, scale, with_if, int(bits), n_periods)
        tr = sc.mixer.scene.targets[0].trajectory
        osc = dict(R_mean_m=tr.range_mean_m, x_r_m=tr.amplitude_m, f_m_hz=tr.frequency_hz, phi_m_rad=tr.phase_rad, t_ref_s=tr.t_ref_s)
    checks = _checks(sp)
    if sp.get("extra_checks"):
        for nm, val, res in sp["extra_checks"]:
            checks += (_rel_check(nm, val, res, ">=", "Hz", "the constant-velocity Doppler line must be separated from the harmonic lines by > 1 / T_obs", margin=2.0 * res),)
    name = f"ref_{waveform}_{architecture}_{scene}_{scale}_{'if' if with_if else 'noif'}"
    sc = _dataclass_replace_name(sc, name)
    desc.update(name=name, f_m_hz=sp["f_m"], x_r_m=sp["x_r"], t_obs_s=sp["n"] / sp["fs"], periods=sp["f_m"] * sp["n"] / sp["fs"], oscillation_note=(
        "f_m = 0.2 Hz is the researcher's case; the scaled variants use 2 Hz (time-compressed x10, NOT a laboratory frequency)" if scale == "scaled" or waveform != "cw"
        else "f_m = 0.2 Hz (the researcher's case); every other value an EXAMPLE"))
    desc["unknowns"] = ["carrier", "sweep and step parameters", "mean range", "amplitude", "reflections", "IF chain", "ADC range and resolution", "noise", "synthesizer step time"]
    desc["scale_note"] = "lab-class timing on the slow difference-channel grid" if scale == "lab" else "EDUCATIONAL scaling c = 1000 m/s (RF-rate sampling would be unavoidable otherwise)"
    return ReferenceScenario(name, waveform, architecture, scene, scale, bool(with_if), sc, MappingProxyType(desc), checks, _support(_support_ids(waveform, architecture, scene, with_if, scale, sfcw_real_route)),
                             tuple(planned), MappingProxyType(osc), MappingProxyType(_expected_run(waveform, scene, scale, bool(with_if))))


def _dataclass_replace_name(sc, name):
    import dataclasses
    return dataclasses.replace(sc, name=name)


def catalogue() -> tuple:
    """Every combination of the reference scenarios as plain rows {waveform, architecture, scene, scale, with_if, buildable, reason}: cheap (nothing is built beyond the
    validity rules; the unbuildable combinations are those `reference_scenario` REFUSES, with their named parameter)."""
    rows = []
    for w in WAVEFORMS:
        for a in ARCHITECTURES:
            for s in SCENES:
                for sc in SCALES:
                    for wi in (False, True):
                        reason, param = None, None
                        if w == "cw" and sc == "scaled":
                            reason, param = "CW has no scaled variant (baseband record)", "scale"
                        elif w == "sfcw" and sc == "lab" and wi:
                            reason, param = "lab-class SFCW through an IF chain would need > 2^16 samples", "with_if"
                        rows.append(dict(waveform=w, architecture=a, scene=s, scale=sc, with_if=wi, buildable=reason is None, refused_parameter=param, reason=reason))
    return tuple(rows)


def names() -> tuple:
    """Names of the buildable reference scenarios (`reference_scenario(...).name`)."""
    return tuple(f"ref_{r['waveform']}_{r['architecture']}_{r['scene']}_{r['scale']}_{'if' if r['with_if'] else 'noif'}" for r in catalogue() if r["buildable"])


def by_name(name: str, **kw) -> ReferenceScenario:
    """Build the reference scenario called `name` (see `names()`); other keywords go to `reference_scenario`."""
    for r in catalogue():
        if r["buildable"] and name == f"ref_{r['waveform']}_{r['architecture']}_{r['scene']}_{r['scale']}_{'if' if r['with_if'] else 'noif'}":
            return reference_scenario(r["waveform"], architecture=r["architecture"], scene=r["scene"], scale=r["scale"], with_if=r["with_if"], **kw)
    raise ExtReferenceRefusal("name", f"unknown reference scenario {name!r}; see names()")


__all__ = ["ExtReferenceRefusal", "ReferenceScenario", "Check", "reference_scenario", "catalogue", "names", "by_name", "WAVEFORMS", "ARCHITECTURES", "SCENES", "SCALES", "CHECK_STATUSES",
           "F_M_HZ", "UNITS", "KINDS", "CONVENTIONS", "SCOPE", "VALIDITY_NOTE"]









