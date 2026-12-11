"""A1a_text - the PEDAGOGICAL CONTENT of the laboratory scopes 1-3 (generation / VCO, transmission, propagation), as DATA. SYNTHETIC.

Notes: build_lab/A1a_text/IMPLEMENTATION_NOTES.md. This module holds text and small machine-checkable tables; it computes no signal. The view modules render it with
`lab_ui.scope_header` / `lab_ui.plot_explanation`.

What is here (all frozen data):
  * `SCOPE_1`, `SCOPE_2`, `SCOPE_3` (`lab_ui.ScopeText`): objective, scientific question, equations, derivations, unit tables, assumptions, validity conditions,
    correspondence with the scientific notebooks and fmcwsim, interpretation of changes, limitations, references (paraphrase + source + pages), and for EVERY plot the
    SEVEN-item explanation (`lab_ui.PlotText`).
  * `CheckedEquation` (a `lab_ui.Equation` that also carries a Python expression of the same formula; the tests evaluate it against fmcwsim), `ValidityCondition`
    (a validity condition as a predicate: name, formula, the state fields it reads, a boolean expression) with `evaluate_validity(scope_id, state)` so that the view can
    show the conditions EVALUATED on the current state, `ControlEffect` (what a control changes here and downstream; the blocks it invalidates are compared with
    `lab_core.field_registry` by a test), `Experiment` (a realisable state edit with the expected observation), `DerivedSpec` (the derived quantities of the scope).
  * `scope_variables(state, scope_id)`: the numbers a predicate reads, taken from the ENGINE objects (lab_chain builders, waveform, wave_spectrum, antenna_pattern,
    radar_equation, dsp_radar); the only arithmetic is display arithmetic (ratios, sums of kinematics). No physics lives here: where an engine object refuses, the
    variable is absent and the predicate is NOT_EVALUATED with the reason (no silent fallback).

Status vocabulary of a predicate: SATISFIED | NOT_SATISFIED | NOT_APPLICABLE | NOT_EVALUATED. Its KIND says what a failure means: HARD (the engine REFUSES or the model
is undefined), MODEL (the physical description stops being valid: the plot may still be drawn, the conclusion is not supported), ADVISORY (a policy threshold,
EMPIRICAL / educational, never a certified bound). Nothing here is certified; laboratory values are EXAMPLES or UNKNOWN (only the 0.2 Hz oscillation frequency is the
researcher's case); clutter is DEFERRED.

Literature (nothing is copied: paraphrase + source + page numbers; PDF page numbers, Richards has no printed ones): see build_ext/lit_a, lit_b and docs/THEORY_SOURCES.md.

C2a (campaign C, 2026-11-30; build_lab/C2a/IMPLEMENTATION_NOTES.md): scope 2 documents the feed-line loss (equation 'line_loss', derivation, EIRP consistency row 'eirp_consistent' with a
DERIVED rounding bound), the transmit boresight (front half-space judged in the antenna frame; 'boresight_release' is SATISFIED while the laboratory release switch
lab_core.BORESIGHT_ROTATION_RELEASED is on, and names the refusal L-BORESIGHT-ROTATION-PENDING only if it is switched off) and the polarization of the link (equation
'plf_link'); scope 3 marks the target fields it documents but scope 4 owns (`ControlEffect.linked_from`, read-only linked rows) and states the absolute spreading factors (equation
'spreading_absolute') and the propagation-loss / clutter GAPS.

I1 (campaign C, 2026-11-30; build_lab/I1/IMPLEMENTATION_NOTES.md, finding C3-RV-01): the rotated transmit boresight is RELEASED (lab_core.BORESIGHT_ROTATION_RELEASED True, C3). The
scope-2 sentences describe the released behaviour; the four whose truth depends on the switch (the 'Orientation' interpretation item, the orientation limitation and the
ControlEffects of tx.boresight_azimuth_deg / _elevation_deg) are chosen at CALL time (`get_scope_text`, `plot_text`, `control_effect`) from the switch: with the switch off (a
rollback) they state the named refusal L-BORESIGHT-ROTATION-PENDING; with it on they never mention a pending refusal.
"""
from __future__ import annotations

import dataclasses
import html
import math
import re
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
from scipy import special as _special

from . import antenna_pattern as _ap
from . import dsp_radar as _dr
from . import lab_chain as _chain
from . import lab_core as L
from . import radar_equation as _rq
from . import target as _tg
from . import wave_spectrum as _ws
from .lab_core import LabRefusal
from .lab_ui import Correspondence, Derivation, Equation, PlotText, Reference, ScopeText, UnitRow, check_scope_text
from .lab_ui import chip_html as _chip_html

LABEL = "SYNTHETIC"
STATUSES = ("SATISFIED", "NOT_SATISFIED", "NOT_APPLICABLE", "NOT_EVALUATED")
CONDITION_KINDS = ("HARD", "MODEL", "ADVISORY")
EQUATION_STATUSES = ("RELATION", "DEFINITION")
SCOPE_IDS = ("scope1_generation", "scope2_tx", "scope3_propagation")
SCOPE_BLOCKS = MappingProxyType({"scope1_generation": "B1", "scope2_tx": "B2", "scope3_propagation": "B3"})
DOWNSTREAM_NOTE = ("A change in this block invalidates the blocks listed in its ControlEffect.affects (lab_core.field_registry, integrated mode); in ISOLATED mode only this "
                   "block and what is downstream of it in the user's study are recomputed with the canonical standard upstream blocks.")

# ====================================================================================================== data structures


@dataclass(frozen=True)
class CheckedEquation(Equation):
    """A displayed equation (`latex`, `label`, `note` of lab_ui.Equation) plus a machine-evaluable twin.
    key: stable id (unique per module). expr: a Python expression of the SAME relation over the names in `variables` (numpy as `np`, `pi`, `j1`, ...), evaluated by
    `evaluate_equation`; the tests compare it with direct fmcwsim calls (independent oracles). status 'DEFINITION': a convention / definition with no expr (stated, not
    tested numerically). applies_to: waveform kinds the equation applies to ((): every kind)."""
    key: str = ""
    expr: str = ""
    variables: tuple = ()
    applies_to: tuple = ()
    status: str = "RELATION"


@dataclass(frozen=True)
class ValidityCondition:
    """A mathematical validity condition as a predicate. fields: the state paths it reads (for the control tooltips); variables: names of `scope_variables`; expr: a boolean
    expression over them; applies_when: a boolean expression (False -> NOT_APPLICABLE); value_expr / value_unit: the number shown with the verdict.
    kind: HARD (engine refuses) | MODEL (description invalid, conclusion unsupported) | ADVISORY (policy threshold, EMPIRICAL, never a certified bound).
    source: the engine rule it mirrors (a fmcwsim name) or 'DERIVED' / 'POLICY'."""
    key: str
    name: str
    latex: str
    fields: tuple
    variables: tuple
    expr: str
    meaning: str
    if_violated: str
    kind: str = "MODEL"
    value_expr: str = ""
    value_unit: str = ""
    applies_when: str = "True"
    source: str = "DERIVED"

    def sentence(self) -> str:
        return f"{self.name} [{self.kind}]: ${self.latex}$. {math_prose(self.meaning)} If it fails: {math_prose(self.if_violated)}"


@dataclass(frozen=True)
class ConditionResult:
    key: str
    name: str
    kind: str
    status: str
    value: object
    value_unit: str
    text: str
    reason: str = ""


@dataclass(frozen=True)
class ControlEffect:
    """What one control does. path: a lab_core field path ('targets[*].range_m' stands for every target of the scene). here: its effect in this scope. downstream: what the
    later blocks see. affects: the blocks marked stale in INTEGRATED mode (a test compares it with lab_core.field_registry: the text and the invalidation graph cannot drift).
    numerically_downstream: False when the invalidation is conservative (the later numbers do not change: a test shows it with the engine). unchanged: what does not move.
    linked_from: C2a; '' for a control of this scope (or a mirror of the authoritative control, shown here); otherwise the scope that OWNS the control ('scope 4'): the field is documented
    here because it reaches this block, but this scope shows it as a read-only linked row (one authoritative value per field)."""
    path: str
    here: str
    downstream: str
    affects: tuple
    unchanged: str = ""
    numerically_downstream: bool = True
    linked_from: str = ""


@dataclass(frozen=True)
class Experiment:
    """A realisable experiment: `base` scale preset ('lab_class_example' | 'scaled_educational'), `set` {path: value} applied with lab_core.set_fields (a test applies it and
    checks the block is runnable), what to observe and what to expect (qualitative, with the numbers an EXAMPLE scene gives). expect_refused: the named parameter of a
    deliberate refusal (the experiment shows the REFUSED status instead of a plot)."""
    key: str
    title: str
    base: str
    set: tuple
    observe: str
    expected: str
    expect_refused: str = ""


@dataclass(frozen=True)
class DerivedSpec:
    """A derived quantity of the scope: `variable` is its name in `scope_variables`; `source` the fmcwsim object that defines it."""
    key: str
    name: str
    symbol: str
    unit: str
    latex: str
    variable: str
    source: str


# ====================================================================================================== evaluation helpers
def _ns() -> dict:
    return {"np": np, "pi": math.pi, "sqrt": math.sqrt, "j1": _special.j1, "isfinite": math.isfinite, "abs": abs, "min": min, "max": max, "float": float, "len": len,
            "True": True, "False": False, "nan": math.nan, "inf": math.inf, "isnan": math.isnan}


def evaluate_expression(expr: str, values: dict):
    """Evaluate one of THIS module's expression strings over `values`. The strings are module data, never user input; names with a double underscore are refused anyway."""
    if "__" in expr or "import" in expr:
        raise LabRefusal("expr", f"refused expression {expr!r}")
    ns = _ns()
    ns.update(values)
    return eval(expr, {"__builtins__": {}}, ns)                      # noqa: S307 - module-owned data, no builtins, whitelisted namespace


def evaluate_equation(eq: CheckedEquation, values: dict):
    """The value of the expression of a RELATION equation; refused for a DEFINITION and for a missing variable (named)."""
    if eq.status != "RELATION" or not eq.expr:
        raise LabRefusal("equation", f"equation {eq.key!r} is a DEFINITION: it has no expression to evaluate")
    missing = [n for n in eq.variables if n not in values]
    if missing:
        raise LabRefusal("equation", f"equation {eq.key!r} needs the variable(s) {missing}")
    return evaluate_expression(eq.expr, values)


# ====================================================================================================== scope variables (engine-backed)
def _range_extent(state) -> tuple:
    """(closest, farthest) radar-target range [m] over the enabled targets and the record window t0 ... t0 + T_obs (kinematics of lab_chain._trajectory: t_ref = 0), display
    arithmetic of the declared trajectories; (None, None) without a target."""
    en = state.targets.enabled
    if not en:
        return None, None
    t0 = state.record.t0_s
    t1 = t0 + state.record.t_obs_s
    lo, hi = math.inf, 0.0
    for t in en:
        if t.motion == "constant_velocity":
            r0, r1 = t.range_m + t.velocity_mps * t0, t.range_m + t.velocity_mps * t1
            a, b = min(r0, r1), max(r0, r1)
        elif t.motion == "oscillating":
            a, b = t.range_m - t.osc_amplitude_m, t.range_m + t.osc_amplitude_m
        else:
            a = b = t.range_m
        lo, hi = min(lo, a), max(hi, b)
    return lo, hi


def _vars_generator(state) -> tuple:
    """Variables of scope 1 (and the generator view window shared by scope 2). Returns (values, errors, waveform_or_None)."""
    v, err = {}, {}
    g = state.generator
    v["c"] = float(state.propagation.c_mps)
    v["kind"] = g.kind
    v["is_chirp"] = g.kind in ("sawtooth", "triangle")
    v["is_sfcw"] = g.kind == "sfcw"
    v["is_cw"] = g.kind == "cw"
    v["phase_model"] = g.phase_model
    v["phase_model_ok"] = g.phase_model in L.PHASE_MODELS_BY_KIND[g.kind]
    try:
        w = _chain.build_waveform(state)
    except (ValueError, TypeError) as exc:
        err["waveform"] = str(exc)
        return v, err, None
    v["f_min"], v["f_max"], v["span"] = float(w.f_min), float(w.f_max), float(w.bandwidth)
    v["T_rep"] = float(w.T_rep)
    v["f_centre"] = 0.5 * (v["f_min"] + v["f_max"])
    v["lam_min_f"] = float(_dr.wavelength(v["f_min"], v["c"]))
    v["lam_centre"] = float(_dr.wavelength(v["f_centre"], v["c"]))
    if v["is_chirp"]:
        v["B"], v["Tc"], v["T_idle"] = float(g.bandwidth_hz), float(g.chirp_s), float(g.idle_s)
        v["S"] = float(w.cfg.slope)
        v["V_pp"] = float(w.cfg.V_pp)
        v["BTc"] = v["B"] * v["Tc"]
        v["R_res"] = float(_dr.range_resolution_bandwidth(v["B"], v["c"]))
    if v["is_sfcw"]:
        v["N"], v["df"], v["T_step"] = int(w.N), float(w.df), float(w.T_step)
        v["B_syn"] = float(w.synthetic_bandwidth)
        v["R_res"] = v["c"] / (2.0 * v["B_syn"])
        v["R_unamb"] = v["c"] / (2.0 * v["df"])
    # the generator view window (E1) shared with scope 2
    rep = g.spectrum_representation
    v["view_rep"] = rep
    v["fs_view"], v["n_view"] = float(g.spectrum_fs_hz), int(g.spectrum_n_samples)
    v["T_obs_view"] = v["n_view"] / v["fs_view"]
    try:
        if rep == "rf":
            f_c = math.nan
            v["f_dev_view"] = v["f_max"]
        else:
            f_c = float(g.spectrum_f_c_hz) if (rep == "envelope" and g.spectrum_f_c_hz is not None) else float(_ws.baseband_carrier(w))
            v["f_dev_view"] = max(abs(v["f_min"] - f_c), abs(v["f_max"] - f_c))
        v["f_c_view"] = f_c
    except (ValueError, TypeError) as exc:
        err["view"] = str(exc)
    v["n_max"] = int(_ws.MAX_SAMPLES)
    v["bt_min"] = float(_ws.MODEL_MIN_TIME_BANDWIDTH)
    if math.isfinite(v["T_rep"]):
        v["n_full"] = v["fs_view"] * v["T_rep"]
        v["cover"] = v["T_obs_view"] / v["T_rep"]
    else:
        v["n_full"], v["cover"] = math.nan, math.nan
    if v["is_chirp"]:
        v["S_Tobs2"] = v["S"] * v["T_obs_view"] ** 2          # 1 when the sweep inside the window equals the resolution cell 1 / T_obs
    lo, hi = _range_extent(state)
    if lo is not None:
        v["R_min_scene"], v["R_max_scene"] = lo, hi
        v["tau_max"] = float(_dr.delay_from_range(hi, v["c"]))
    return v, err, w


def _tx_pattern_variables(state, v, err):
    t = state.tx
    v["pattern"] = t.pattern
    v["pattern_on"] = t.pattern != "none"
    if not v["pattern_on"]:
        return
    # K1 fix K1-R02: on the scaled scene the far-field CONDITION is judged with the one closed form of the refusal L-PATTERN-FARFIELD and of V4-FARFIELD
    # (lab_core.pattern_farfield_distance_m: max(2 d^2 / lambda(f_hi), N_LAMBDA lambda(f_hi)), R_min over the motion, inclusive boundary R_min >= R_ff as the engine's
    # far_field_indicator), so the chip the learner reads and the refusal cannot disagree. The laboratory-class scene keeps its conventional 2 d^2 / lambda(f0) indicator (unchanged).
    v["ff_engine_rule"] = state.scale in L.PATTERN_FARFIELD_SCALES
    try:
        lam = float(_chain.pattern_wavelength_m(state))
        v["lam_pattern"] = lam
        dims = (t.pattern_width_m, t.pattern_height_m) if t.pattern == "rectangular_aperture" else (t.pattern_diameter_m,)
        v["aperture_min_over_lam"] = min(dims) / lam
        v["aperture_max"] = max(dims)
        v["R_far_field"] = float(_rq.far_field_distance(max(dims), lam))
        if v["ff_engine_rule"]:
            seen = L.canonical_state(state, "B2")                # what the refusal judges (the state itself in integrated mode; ISOLATED: the canonical generator of the scale)
            ff = L.pattern_farfield_distance_m(seen, max(dims)) if seen.tx == t else None
            if ff is not None:                                   # None: no enabled target, v_pk >= c, or B2 does not use this TX: NOT_EVALUATED, never guessed
                v["R_far_field"], v["lam_hi_far_field"] = float(ff[0]), float(ff[1])
                v["R_min_far_field"] = float(L.pattern_farfield_min_range_m(seen))
            else:
                del v["R_far_field"]
        ux = []
        ori = L.antenna_orientation(t)                         # C2a: the front half-space is the ANTENNA's (u_A = R^T u_R, the L-PATTERN-DIRECTION rule); identity: the radar frame
        for tg in state.targets.enabled:
            u = _ap.direction_from_angles(math.radians(tg.azimuth_deg), math.radians(tg.elevation_deg))
            ux.append(float((u if ori is None else ori.to_antenna_frame(u))[0]))
        v["min_ux"] = min(ux) if ux else math.nan
        pat = _chain.tx_pattern(state)
        d_pat = pat.directivity()
        v["D_pattern_dbi"] = 10.0 * math.log10(d_pat) if d_pat else math.nan
        for plane, name in (("azimuth", "hpbw_az_rad"), ("elevation", "hpbw_el_rad")):
            bw = pat.beamwidth_3db(plane)
            v[name] = float(bw) if bw is not None else math.nan
    except (ValueError, TypeError) as exc:
        err["tx_pattern"] = str(exc)


_EPS = float(np.finfo(float).eps)


def eirp_consistency_tolerance(gain_pa_db: float, line_loss_db: float, directivity_dbi: float, efficiency: float, gain_t_dbi: float) -> float:
    """C2a, DERIVED: the relative rounding bound of |EIRP_engine - EIRP_composed| / EIRP. The engine evaluates A_out = 10^((G - L)/20) A_in (equivalent amplifier), P_t = A_out^2 / (2R),
    EIRP = eta 10^(D/10) P_t; the composition evaluates P_in = A_in^2 / (2R), P_PA = 10^(G/10) P_in, P_t = P_PA / 10^(L/10), EIRP = 10^(G_t/10) P_t with G_t = D + 10 log10 eta. A product /
    quotient / sum costs one rounding u = eps/2; 10^(x/k) of an argument with absolute error a has the relative error ln(10) a / k + 2 u (pow and log10 within 1 ulp, the libm assumption);
    the absolute error of each dB argument is at most u x (its magnitude), of G_t at most u (|D| + 3 |10 log10 eta|). Summing both routes: < u (ln(10)/10 (2|G| + 2|L| + 2|D| + 6|10 log10 eta|
    + |G_t|) + 25) <= eps (ln(10)/10 (...) + 16)."""
    e_db = abs(10.0 * math.log10(efficiency)) if efficiency > 0.0 else 0.0
    s = 2.0 * abs(gain_pa_db) + 2.0 * abs(line_loss_db) + 2.0 * abs(directivity_dbi) + 6.0 * e_db + abs(gain_t_dbi)
    return _EPS * (math.log(10.0) / 10.0 * s + 16.0)


def _line_budget_variables(state, v):
    """C2a: the feed-line budget (C1: tx.line_loss_db folded into the EQUIVALENT amplifier gain G_PA - L, so the engine budget's P_t is the power at the antenna terminals) and the EIRP
    consistency check: the EIRP of the engine against the EIRP COMPOSED from the user-facing quantities along the physical path A_in -> P_in -> G_PA -> P_PA -> 1/L -> P_t -> G_t (an
    independent rounding route). Display arithmetic of the engine budget only."""
    t = state.tx
    declared = bool(t.chain_declared)
    l_db = float(t.line_loss_db) if declared else 0.0
    g_db = float(t.gain_db) if declared else float(v["gain_pa_db"])
    if declared:                                                 # without a declared chain there is no amplifier output and no line (lab_compute_a: NOT_EVALUATED with the reason)
        v["L_line_db"], v["G_PA_nominal_db"] = l_db, g_db
        v["P_PA"] = v["P_t"] * 10.0 ** (l_db / 10.0) if l_db != 0.0 else v["P_t"]
        v["P_line"] = v["P_PA"] - v["P_t"]
        v["P_loss_total"] = v["P_line"] + v["P_loss"]
    else:
        v["P_loss_total"] = v["P_loss"]
    p_in = v["A_in"] * v["A_in"] / (2.0 * v["R_load"])
    composed = 10.0 ** (v["G_t_dbi"] / 10.0) * (10.0 ** (g_db / 10.0) * p_in) / 10.0 ** (l_db / 10.0)
    v["eirp_composed"] = composed
    v["eirp_rel_residual"] = abs(v["eirp"] - composed) / v["eirp"] if v["eirp"] > 0.0 else abs(composed)
    v["eirp_tol"] = eirp_consistency_tolerance(g_db, l_db, v["D_dbi"], v["eta"], v["G_t_dbi"])


def _vars_tx(state) -> tuple:
    v, err, w = _vars_generator(state)
    v["chain_declared"] = bool(state.tx.chain_declared)
    # C2a: the transmit boresight (refused while lab_core.BORESIGHT_ROTATION_RELEASED is False) and the polarization of the link (one PLF reaches the engine: lab_chain.effective_plf)
    v["boresight_rotated"] = L.antenna_orientation(state.tx) is not None
    v["rotation_released"] = bool(L.BORESIGHT_ROTATION_RELEASED)
    v["polarization_states"] = state.rx.polarization_model == "states"
    try:
        v["plf_link"] = float(_chain.effective_plf(state))
    except (ValueError, TypeError) as exc:
        err["polarization"] = str(exc)
    if w is not None:
        try:
            cfg, _ = _chain.build_scene(state, rx_factors=False)
            b = cfg.build_chain().budget()
            for name, val in (("A_in", b.A_in), ("A_out", b.A_out), ("P_in", b.P_in), ("P_t", b.P_t), ("P_rad", b.P_rad), ("P_loss", b.P_loss), ("eirp", b.eirp),
                              ("gain_pa_db", b.gain_pa_db), ("D_dbi", b.directivity_dbi), ("G_t_dbi", b.gain_t_dbi), ("eta", b.efficiency), ("R_load", b.R_load)):
                v[name] = float(val)
            v["U_max"] = v["eirp"] / (4.0 * math.pi)
            for name, key in (("eirp_dbm", "eirp"), ("P_t_dbm", "P_t")):
                try:
                    v[name] = float(b.dbm(key))
                except ValueError:
                    pass
            _line_budget_variables(state, v)
        except (ValueError, TypeError) as exc:
            err["chain"] = str(exc)
        _tx_pattern_variables(state, v, err)
        if v.get("ff_engine_rule"):
            if "R_min_far_field" in v and "R_far_field" in v:          # K1 fix K1-R02: the refusal's own R_min and R_ff (lab_core), same operands as L-PATTERN-FARFIELD
                v["R_far_margin"] = v["R_min_far_field"] / v["R_far_field"]
        elif "R_min_scene" in v and "R_far_field" in v:
            v["R_far_margin"] = v["R_min_scene"] / v["R_far_field"]
        if "f_max" in v:
            v["frac_bw"] = (v["f_max"] - v["f_min"]) / v["f_centre"]
    return v, err, w


def _vars_propagation(state) -> tuple:
    v, err, w = _vars_tx(state)
    p = state.propagation
    v["delay_model"], v["clutter"] = p.delay_model, p.clutter
    v["atmospheric_loss"] = v["clutter_return"] = None       # C2a: explicit GAPS (free space only; clutter DEFERRED): present, never a number
    en = state.targets.enabled
    v["n_targets"] = len(en)
    if en:
        v["v_peak"] = max(t.peak_speed_mps for t in en)
        v["beta_peak"] = v["v_peak"] / v["c"]
    reaches = "R_min_scene" in v and not v["R_min_scene"] > 0.0
    if reaches:                                              # a target that reaches the radar is a normal refusal (lab_core L-RANGE-NEGATIVE), not an exception: the condition 'range_positive' says NOT_SATISFIED
        err["range"] = (f"L-RANGE-NEGATIVE: the smallest range of the scene is {v['R_min_scene']:.6g} m <= 0 (a target reaches the radar inside the record); the engine REFUSES the scene "
                        "(parameter range_m), so the delay, Doppler and beat quantities are not evaluated")
    if "R_min_scene" in v and not reaches:
        v["tau_min"] = float(_dr.delay_from_range(v["R_min_scene"], v["c"]))
        v["tau_max"] = float(_dr.delay_from_range(v["R_max_scene"], v["c"]))
    if "v_peak" in v and "lam_min_f" in v:
        v["f_D_peak"] = abs(float(_dr.doppler_from_velocity(v["v_peak"], v["lam_min_f"])))
    if v.get("is_chirp") and "R_min_scene" in v and not reaches:
        for name, rng in (("beat_static_min", v["R_min_scene"]), ("beat_static_max", v["R_max_scene"])):
            v[name] = abs(float(_dr.beat_frequency(rng, 0.0, v["S"], v["lam_min_f"], v["c"])))
    if "R_max_scene" in v and "T_rep" in v and (v.get("is_chirp") or v.get("is_sfcw")):
        v["R_period"] = v["c"] * v["T_rep"] / 2.0
    if en and "eirp" in v:                                   # the range equation at the mean range of the FIRST enabled target (list order), with the transmit pattern factor if one is selected
        try:
            cfg, effs = _chain.build_scene(state, rx_factors=False)
            first = en[0]
            gamma = effs[0].gamma_eff if effs else first.reflection
            eq = _rq.RadarEquation(cfg.build_chain(), _tg.PointTarget(first.range_m, gamma), first.rcs_m2, v["c"])
            v["R_first"] = float(first.range_m)
            v["Q_t_first"], v["Q_b_first"] = float(eq.power_density_at_target), float(eq.power_density_at_radar)
            v["a_b_first"] = float(eq.wave_amplitude_at_radar)
            v["phase_cw_first_rad"] = float((2.0 * math.pi * v["f_min"] * _dr.delay_from_range(first.range_m, v["c"])) % (2.0 * math.pi))
        except (ValueError, TypeError) as exc:
            err["first_target"] = str(exc)
    return v, err, w


_VARIABLE_BUILDERS = {"scope1_generation": _vars_generator, "scope2_tx": _vars_tx, "scope3_propagation": _vars_propagation}


def scope_variables(state, scope_id: str) -> tuple:
    """(values, errors) of the scope: the names the predicates read. `errors` maps a name of what could not be built to the engine's message (those variables are absent)."""
    if scope_id not in _VARIABLE_BUILDERS:
        raise LabRefusal("scope_id", f"unknown scope {scope_id!r} (known: {SCOPE_IDS})")
    v, err, _ = _VARIABLE_BUILDERS[scope_id](state)
    return v, err


def evaluate_validity(scope_id: str, state) -> tuple:
    """The validity conditions of the scope evaluated on `state`: a tuple of ConditionResult (never raises for a refused engine object: the verdict is NOT_EVALUATED with the
    engine's reason; never a silent fallback)."""
    conds = CONDITIONS[scope_id]
    vals, errs = scope_variables(state, scope_id)
    vals = dict(vals, has=frozenset(vals))                                      # 'has' lets an applies_when test the presence of a variable
    out = []
    for c in conds:
        try:
            applies = bool(evaluate_expression(c.applies_when, vals))
        except NameError as exc:
            out.append(ConditionResult(c.key, c.name, c.kind, "NOT_EVALUATED", None, c.value_unit, f"{c.name}: not evaluated", f"missing variable ({exc}); engine: {errs}"))
            continue
        if not applies:
            out.append(ConditionResult(c.key, c.name, c.kind, "NOT_APPLICABLE", None, c.value_unit, f"{c.name}: not applicable to this configuration", ""))
            continue
        missing = [n for n in c.variables if n not in vals]
        if missing:
            why = "; ".join(f"{k}: {m}" for k, m in errs.items()) or "the engine object that provides it could not be built"
            out.append(ConditionResult(c.key, c.name, c.kind, "NOT_EVALUATED", None, c.value_unit, f"{c.name}: not evaluated (missing {missing})", why))
            continue
        ok = bool(evaluate_expression(c.expr, vals))
        val = evaluate_expression(c.value_expr, vals) if c.value_expr else None
        shown = f" ({val:.6g} {c.value_unit})".replace(" )", ")") if isinstance(val, (int, float)) else ""
        out.append(ConditionResult(c.key, c.name, c.kind, "SATISFIED" if ok else "NOT_SATISFIED", val, c.value_unit,
                                   f"{c.name}: {'satisfied' if ok else 'NOT satisfied'}{shown}", "" if ok else c.if_violated))
    return tuple(out)


def derived_values(scope_id: str, state) -> dict:
    """{DerivedSpec.key: value or None} of the scope (None when the engine object that defines it could not be built or the quantity does not exist for this waveform)."""
    vals, _ = scope_variables(state, scope_id)
    return {d.key: vals.get(d.variable) for d in DERIVED[scope_id]}


# ====================================================================================================== quotation guard (text integrity)
_QUOTE_RE = re.compile(r"[\"“”]([^\"“”]+)[\"“”]")


def long_quotations(text: str, max_words: int = 15) -> list:
    """Quoted passages of more than `max_words` words in `text` (the pedagogical text must paraphrase, never copy)."""
    return [m.group(1) for m in _QUOTE_RE.finditer(text) if len(m.group(1).split()) > max_words]


# ====================================================================================================== prose symbols as inline math
# The teaching prose is written with plain symbol names (f_0, T_c, tau, 2 pi ...) so that the data stay readable and the control tooltips stay plain text; the text that is RENDERED in
# HTMLMath (the scope header and the plot explanations) goes through `math_prose`, which turns a fixed list of symbols into inline LaTeX and merges neighbouring symbols into one formula.
_SYMBOL_TOKENS = ("f_0", "f_c", "f_s", "f_m", "f_D", "f_k", "f_t", "f_r", "f_min", "f_max", "f_TX", "f_echo", "f_env", "f_tx", "T_c", "T_rep", "T_idle", "T_step", "T_obs", "K_v", "V_0",
                  "V_pp", "A_in", "A_out", "G_PA", "G_p", "G_t", "P_t", "P_in", "P_rad", "P_loss", "R_load", "R_ff", "R_max", "R_min", "R_p", "R_u", "R_ref", "U_max", "Q_t", "Q_b", "Q_coh",
                  "Q_inc", "x_r", "t_r", "t_tx", "t_ref", "N_view", "B_syn", "sigma_ref", "phi_gen", "phi_m", "phi_0", "a_t", "a_b", "a_i", "tau_i", "tau_max", "tau_min", "D_pattern",
                  "L_i", "G_PA", "N_max")
_GREEK_WORDS = {"tau": r"\tau", "lambda": r"\lambda", "eta": r"\eta", "theta": r"\theta", "sigma": r"\sigma", "Gamma": r"\Gamma", "pi": r"\pi", "kappa": r"\kappa", "beta": r"\beta",
                "psi": r"\psi", "phi": r"\varphi", "Omega": r"\Omega", "Delta": r"\Delta"}
_MATH_SEG = re.compile(r"(\$\$.+?\$\$|\$.+?\$)", re.S)
_B = r"(?<![A-Za-z0-9_.\\{])"
_E = r"(?![A-Za-z0-9_])"


def _symbol_latex(tok: str) -> str:
    head, _, sub = tok.partition("_")
    head = _GREEK_WORDS.get(head, head)
    if not sub:
        return head
    return f"{head}_{{{sub}}}" if len(sub) > 1 else f"{head}_{sub}"


_SYM_RE = re.compile(_B + "(" + "|".join(sorted((re.escape(t) for t in set(_SYMBOL_TOKENS)), key=len, reverse=True)) + r")(\^-?\d)?" + _E)
_GREEK_RE = re.compile(_B + "(" + "|".join(_GREEK_WORDS) + r")(\^-?\d)?" + _E)
_LETTER_BEFORE = re.compile(r"(?<![\w$.])([SBRDNcv]) \$([^$]+)\$")
_LETTER_AFTER = re.compile(r"\$([^$]+)\$ ([SBRDNcv])(?![\w$])")
_MERGES = ((re.compile(r"\$([^$]+)\$ ([=+\-]) \$([^$]+)\$"), r"$\1\2\3$"), (re.compile(r"\$([^$]+)\$ ?/ ?\$([^$]+)\$"), r"$\1/\2$"),
           (re.compile(r"\$([^$]+)\$ \$([^$]+)\$"), r"$\1\\,\2$"))


_PHRASES = ((re.compile(r"(?<![\w$])c/\(2 ?N ?df\)"), r"$c/(2N\\Delta f)$"), (re.compile(r"(?<![\w$])c/\(2 ?df\)"), r"$c/(2\\Delta f)$"), (re.compile(r"(?<![\w$])c/\(2 ?B\)"), r"$c/(2B)$"),
            (re.compile(r"(?<![\w$])B/T_c(?![\w])"), r"$B/T_c$"), (re.compile(r"(?<![\w$])B/K_v(?![\w])"), r"$B/K_v$"), (re.compile(r"(?<![\w$])c T_rep ?/ ?2"), r"$cT_{rep}/2$"),
            (re.compile(r"(?<![\w$])1/(B|R|c)(?![\w])"), r"$1/\1$"), (re.compile(r"(?<![\w$])(-?)2 ?R ?/ ?c(?![\w])"), r"$\g<1>2R/c$"),
            (re.compile(r"(?<![\w$])(-?)2 ?S ?R ?/ ?c(?![\w])"), r"$\g<1>2SR/c$"), (re.compile(r"(?<![\w$])(-?)2 ?v ?/ ?lambda(?![\w])"), r"$\g<1>2v/\\lambda$"),
            (re.compile(r"(?<![\w$])([+\-]?)S tau(?![\w^])"), r"$\g<1>S\\tau$"), (re.compile(r"(?<![\w$])v ?/ ?c(?![\w])"), r"$v/c$"),
            (re.compile(r"(?<![\w$])A\^2 ?/ ?\(2 ?R_load\)"), r"$A^2/(2R_{load})$"), (re.compile(r"(?<![\w$])A\^2 ?/ ?\(2 ?([BR])\)"), r"$A^2/(2\1)$"))


def _tokens_to_math(p: str) -> str:
    p = re.sub(_B + r"\|Gamma\|(\^\d)?" + _E, lambda m: "$|\\Gamma|" + (m.group(1) or "") + "$", p)
    p = re.sub(_B + r"(-?\d+(?:\.\d+)?) pi" + _E, lambda m: "$" + m.group(1) + "\\pi$", p)
    p = re.sub(_B + r"R\^(-?\d)" + _E, lambda m: "$R^{" + m.group(1) + "}$", p)
    p = re.sub(_B + r"A\^2" + _E, "$A^2$", p)
    p = re.sub(_B + r"df" + _E, r"$\\Delta f$", p)
    p = re.sub(_B + r"Delta f" + _E, r"$\\Delta f$", p)
    p = _SYM_RE.sub(lambda m: "$" + _symbol_latex(m.group(1)) + (m.group(2) or "") + "$", p)
    p = _GREEK_RE.sub(lambda m: "$" + _GREEK_WORDS[m.group(1)] + (m.group(2) or "") + "$", p)
    return re.sub(r"(?<![\w$.'\\{])([SBRDNcv])(?![\w$'(])", lambda m: "$" + m.group(1) + "$", p)       # a standalone variable letter


def _plain_to_math(p: str) -> str:
    for rx, rep in _PHRASES:                                       # whole expressions first
        p = rx.sub(rep, p)
    return "".join(q if i % 2 else _tokens_to_math(q) for i, q in enumerate(_MATH_SEG.split(p)))    # then the symbols, outside the formulas just made

def math_prose(s: str) -> str:
    """Plain prose -> prose with the listed symbols as inline LaTeX (`$...$`), segments that are already math are left alone. Pure and idempotent (a second pass changes nothing)."""
    if "$$" in s:
        return s
    parts = _MATH_SEG.split(s)
    s = "".join(p if i % 2 else _plain_to_math(p) for i, p in enumerate(parts))
    for _ in range(6):
        before = s
        s = _LETTER_BEFORE.sub(lambda m: "$" + m.group(1) + "\\," + m.group(2) + "$", s)
        s = _LETTER_AFTER.sub(lambda m: "$" + m.group(1) + "\\," + m.group(2) + "$", s)
        for rx, rep in _MERGES:
            s = rx.sub(rep, s)
        if s == before:
            break
    return s


def _typeset(scope: ScopeText) -> ScopeText:
    """The scope with its RENDERED prose passed through `math_prose` (objective, question, assumptions, interpretation, limitations, equation notes, unit meanings, plot items and the plain
    parts of the derivations). Titles, labels, code names, references and the validity sentences (built with `math_prose` in ValidityCondition.sentence) are not touched."""
    mp = lambda x: math_prose(x) if isinstance(x, str) else tuple(math_prose(s) for s in x)
    plots = tuple(dataclasses.replace(p, **{a: mp(getattr(p, a)) for a, _ in _PLOT_ITEM_ATTRS}) for p in scope.plots)
    return dataclasses.replace(
        scope, objective=mp(scope.objective), question=mp(scope.question), assumptions=mp(scope.assumptions), interpretation=mp(scope.interpretation), limitations=mp(scope.limitations),
        equations=tuple(dataclasses.replace(e, note=math_prose(e.note)) for e in scope.equations), units=tuple(dataclasses.replace(u, meaning=math_prose(u.meaning)) for u in scope.units),
        derivations=tuple(dataclasses.replace(d, body=math_prose(d.body)) for d in scope.derivations), plots=plots)


_PLOT_ITEM_ATTRS = (("question", 1), ("axes_units", 2), ("amplitude_color", 3), ("method", 4), ("patterns", 5), ("artifacts", 6), ("conclusions", 7))


def _walk_strings(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, (tuple, list)):
        for x in obj:
            yield from _walk_strings(x)
    elif hasattr(obj, "__dataclass_fields__"):
        for f in obj.__dataclass_fields__:
            yield from _walk_strings(getattr(obj, f))


def all_strings(scope: ScopeText) -> list:
    return list(_walk_strings(scope))


# ====================================================================================================== SCOPE 1 - signal generation and VCO
S1_ID = "scope1_generation"
S1_PLOT_FREQ, S1_PLOT_SIGNAL, S1_PLOT_SPECTRUM = "b1.inst_frequency", "b1.signal", "b1.spectrum"

_S1_EQUATIONS = (
    CheckedEquation("VCO tuning law", r"f(t)=f_0+K_v\,\big(v(t)-V_0\big),\qquad V_{pp}=\frac{B}{K_v}",
                    "Linear VCO model: the control voltage is an affine copy of the commanded frequency (an educational simplification: real VCOs are nonlinear).",
                    key="vco_law", expr="f0 + Kv*(v - V0)", variables=("f0", "Kv", "v", "V0")),
    CheckedEquation("Voltage swing", r"V_{pp}=\frac{B}{K_v}", "The control-voltage swing that a sweep of B hertz needs.",
                    key="voltage_swing", expr="B/Kv", variables=("B", "Kv"), applies_to=("sawtooth", "triangle")),
    CheckedEquation("Phase and frequency", r"f(t)=\frac{1}{2\pi}\frac{d\varphi}{dt}\quad\Longleftrightarrow\quad \varphi(t)=\varphi(0)+2\pi\int_0^t f(u)\,du",
                    "Definition: frequency is the rate of phase, phase is the accumulated frequency.", key="phase_frequency", status="DEFINITION"),
    CheckedEquation("Phase on a ramp", r"\varphi(\tau)=\varphi_n+2\pi\Big(f_0\tau+\tfrac12 S\tau^2\Big),\qquad S=\frac{B}{T_c}",
                    "Inside one up-ramp, local time tau from the start of the repetition; varphi_n is the phase accumulated before it (continuous 'vco' model).",
                    key="phase_ramp", expr="phi0 + 2*pi*(f0*tau + 0.5*(B/Tc)*tau**2)", variables=("phi0", "f0", "B", "Tc", "tau"), applies_to=("sawtooth", "triangle")),
    CheckedEquation("Sawtooth law", r"f(\tau)=\begin{cases} f_0+S\tau, & 0\le\tau\lt T_c\\ f_0, & T_c\le\tau\lt T_{rep}\end{cases},\qquad T_{rep}=T_c+T_{idle}",
                    "Left-closed segments: at an exact boundary the new segment applies.", key="sawtooth_law",
                    expr="np.where(tau < Tc, f0 + (B/Tc)*tau, f0)", variables=("f0", "B", "Tc", "tau"), applies_to=("sawtooth",)),
    CheckedEquation("Triangle law", r"f(\tau)=\begin{cases} f_0+S\tau, & 0\le\tau\lt T_c\\ f_0+B-S(\tau-T_c), & T_c\le\tau\lt 2T_c\end{cases},\qquad T_{rep}=2T_c",
                    "Up-ramp then down-ramp, no idle time.", key="triangle_law",
                    expr="np.where(tau < Tc, f0 + (B/Tc)*tau, f0 + B - (B/Tc)*(tau - Tc))", variables=("f0", "B", "Tc", "tau"), applies_to=("triangle",)),
    CheckedEquation("Repetition phase (sawtooth)", r"\frac{\Phi_{rep}}{2\pi}=f_0T_{rep}+\frac{B\,T_c}{2}\ \text{cycles}",
                    "Phase accumulated over one repetition by the continuous-phase VCO; a non-integer value makes the signal only quasi-periodic.",
                    key="repetition_phase_sawtooth", expr="f0*(Tc + Tidle) + 0.5*B*Tc", variables=("f0", "B", "Tc", "Tidle"), applies_to=("sawtooth",)),
    CheckedEquation("Stepped frequencies", r"f_k=f_0+k\,\Delta f,\quad k=0,\dots,N-1,\qquad T_{rep}=N\,T_{step}",
                    "Each dwell holds one constant frequency; after step N-1 the sweep repeats.", key="sfcw_steps", expr="f0 + k*df", variables=("f0", "df", "k"),
                    applies_to=("sfcw",)),
    CheckedEquation("Synthetic bandwidth, resolution and unambiguous range", r"B_{syn}=N\,\Delta f,\qquad \delta R=\frac{c}{2N\Delta f},\qquad R_u=\frac{c}{2\Delta f}",
                    "Nominal resolution scale and the range at which the profile repeats (Richards' step formulation); NOT the span (N-1)df of f(t).",
                    key="sfcw_resolution", expr="c/(2*N*df)", variables=("c", "N", "df"), applies_to=("sfcw",)),
    CheckedEquation("Nominal range resolution of a sweep", r"\delta R=\frac{c}{2B}",
                    "A scale (not a -3 dB width, not an accuracy): the finest range separation that a sweep of bandwidth B can distinguish.",
                    key="range_resolution_fmcw", expr="c/(2*B)", variables=("c", "B"), applies_to=("sawtooth", "triangle")),
    CheckedEquation("Wavelength", r"\lambda=\frac{c}{f}", "c is the propagation speed of the scene (1000 m/s in the educationally scaled scenes).", key="wavelength",
                    expr="c/f", variables=("c", "f")),
    CheckedEquation("Real RF signal", r"s(t)=A\cos\varphi(t)", "Peak amplitude A (not RMS); the generator output before the amplifier.", key="real_signal",
                    expr="A*np.cos(phi)", variables=("A", "phi")),
    CheckedEquation("Complex envelope about f_c", r"\hat s(t)=A\,e^{\,j(\varphi(t)-2\pi f_c t)},\qquad f_{env}(t)=f(t)-f_c,\qquad s(t)=\mathrm{Re}\{\hat s(t)\,e^{j2\pi f_c t}\}",
                    "f_c is a CHOICE of the representation (a convention), not a property of the signal; the identity is exact for every f_c.", key="envelope_identity",
                    expr="np.real(A*np.exp(1j*(phi - 2*pi*fc*t))*np.exp(1j*2*pi*fc*t))", variables=("A", "phi", "fc", "t")),
    CheckedEquation("RF spectrum from the envelope spectrum", r"X(f)=\tfrac12\big[S(f-f_c)+S^*(-f-f_c)\big]",
                    "EXACT on the same time grid (S is the spectrum of the envelope, X that of the real signal; the second term is the mirrored negative-frequency image). With the one-sided convention of the plots the factor 1/2 is absorbed by the doubling, so the one-sided RF amplitude at f_c+f equals the envelope amplitude at f when the mirrored term is negligible.",
                    key="rf_envelope_exact", expr="0.5*(s_a + np.conj(s_b))", variables=("s_a", "s_b")),
    CheckedEquation("RF and envelope power", r"P_{rf}=\tfrac12\,P_{env},\qquad \mathrm{PSD}_{rf}(f_c+f)\approx\tfrac12\,\mathrm{PSD}_{env}(f)",
                    "The real signal carries half of the power of its envelope (mean square A^2/2 against A^2); the density relation holds where the mirrored term is negligible.",
                    key="rf_vs_envelope_power", expr="p_env/2", variables=("p_env",)),
    CheckedEquation("Flat band density of a long sweep (model)", r"\mathrm{PSD}_{rf}\approx\frac{A^2}{2B}\,\frac{T_c}{T_{rep}},\qquad \mathrm{PSD}_{env}\approx\frac{A^2}{B}\,\frac{T_c}{T_{rep}}",
                    "Stationary-phase MODEL for a repeated linear sweep with the RECTANGULAR time window; valid for B T_c much larger than 1 and as an average over many bins. A taper (Hann, Hamming, Blackman) multiplies the plateau by the window's squared value at the instant each frequency is visited.", key="plateau_density_rf",
                    expr="A**2/(2*B)*(Tc/Trep)", variables=("A", "B", "Tc", "Trep"), applies_to=("sawtooth", "triangle")),
    CheckedEquation("Resolution cell of a spectrum", r"\Delta f_{res}=\frac{1}{T_{obs}}=\frac{f_s}{N},\qquad \Delta f_{lines}=\frac{1}{T_{rep}}",
                    "Zero padding samples the same spectrum more densely; it never improves the resolution.", key="bin_resolution", expr="fs/N", variables=("fs", "N")),
    CheckedEquation("Sampling condition of the view", r"f_s\gt 2f_{max}\ \ (\text{RF}),\qquad f_s\gt 2\max_t|f(t)-f_c|\ \ (\text{envelope})",
                    "Threshold on the INSTANTANEOUS frequency (the engine's sampling guard); a swept signal is not band-limited, so an accepted rate lowers aliasing but does not exclude it.",
                    key="nyquist_rf", expr="fs > 2*fdev", variables=("fs", "fdev")),
)

_S1_DERIVATIONS = (
    Derivation("Phase of a linear ramp",
               r"Step 1. Inside an up-ramp the commanded frequency is $f(u)=f_0+S u$ with $S=B/T_c$. "
               r"Step 2. Phase is the accumulated frequency, so $\varphi(\tau)=\varphi_n+2\pi\int_0^{\tau}(f_0+S u)\,du$. "
               r"Step 3. The integral of a constant is $f_0\tau$ and of a ramp is $\tfrac12 S\tau^2$, hence $\varphi(\tau)=\varphi_n+2\pi\big(f_0\tau+\tfrac12 S\tau^2\big)$. "
               r"Step 4. Subtracting the carrier ramp $2\pi f_0\tau$ leaves the excess phase $\pi S\tau^2$, a parabola: this is why a chirp is called quadratic-phase. "
               r"Step 5. Differentiating step 3 returns $f_0+S\tau$, which closes the loop. "
               r"Step 6. At the end of the ramp the phase has advanced by $2\pi(f_0 T_c+\tfrac12 B T_c)$; the idle time adds $2\pi f_0T_{idle}$, which gives the repetition phase of the table of equations."),
    Derivation("The RF signal and its complex envelope are the same signal",
               r"Step 1. Write $s=A\cos\varphi=\mathrm{Re}\{A e^{j\varphi}\}$. "
               r"Step 2. Multiply and divide by $e^{j2\pi f_c t}$: $A e^{j\varphi}=\big[A e^{j(\varphi-2\pi f_c t)}\big]e^{j2\pi f_c t}=\hat s\,e^{j2\pi f_c t}$, so $s=\mathrm{Re}\{\hat s\,e^{j2\pi f_c t}\}$ for EVERY $f_c$. "
               r"Step 3. The frequency of $\hat s$ is $f(t)-f_c$: the envelope is the same information moved down by $f_c$, so it can be sampled at a rate set by the sweep span, not by the carrier. "
               r"Step 4. In the Fourier domain $\mathrm{Re}\{z\}=\tfrac12(z+z^*)$ gives $X(f)=\tfrac12[S(f-f_c)+S^*(-f-f_c)]$. "
               r"Step 5. If the two terms do not overlap, the one-sided real spectrum doubles the factor $\tfrac12$, so the amplitude of $X$ at $f_c+f$ equals that of $S$ at $f$, while the power of a real signal is half that of its envelope: $\mathrm{PSD}_{rf}=\mathrm{PSD}_{env}/2$."),
    Derivation("Why a long sweep has a flat spectrum (stationary phase)",
               r"Step 1. A real sweep $A\cos\varphi$ lasts $T_c$ and has energy $A^2T_c/2$ (average power $A^2/2$). "
               r"Step 2. The signal passes each frequency once: it is at frequency $f_0+S t$ at time $t$. Where the sweep is slow in the time-frequency plane (long $T_c$) the stationary-phase argument assigns the time spent near $t$ to the frequency $f_0+St$, so the energy near $f$ is $(A^2/2)\,dt$ with $dt=df/S$. "
               r"Step 3. The energy per hertz is therefore $\dfrac{A^2}{2S}=\dfrac{A^2T_c}{2B}$, uniform over $[f_0,f_0+B]$. "
               r"Step 4. Repeating the sweep every $T_{rep}$ spreads that energy over time: the density in W/Hz per unit time is $\dfrac{A^2}{2B}\dfrac{T_c}{T_{rep}}$. "
               r"Step 5. The argument needs the signal to dwell many cycles at each frequency, that is $B T_c\gg1$; for small $BT_c$ the Fresnel ripple and the edge skirts are not small, and the engine marks the model NOT_EVALUATED below a policy threshold of 100. "
               r"Step 6. The energy assigned to a frequency is the energy of the signal at the time $t=(f-f_0)/S$ it is there; a time window $w(t)$ multiplies the signal amplitude at that time, so the density becomes $w^2(t(f))$ times the plateau (a time-frequency mapping, not leakage). Only $w=1$ (rectangular) gives the flat level; a Hann window over two repetitions gives a plateau that dips at the band centre and rises towards the edges."),
    Derivation("Nominal range resolution c/(2B)",
               r"Step 1. A target at range $R$ delays the echo by $\tau=2R/c$, which shifts the beat frequency by $S\tau=2SR/c$. "
               r"Step 2. Two targets separated by $\Delta R$ differ in beat by $\Delta f_b=2S\,\Delta R/c$. "
               r"Step 3. A record of duration $T_c$ resolves two tones that differ by at least $1/T_c$. "
               r"Step 4. Equating, $2S\,\Delta R/c=1/T_c$ gives $\Delta R=\dfrac{c}{2ST_c}=\dfrac{c}{2B}$. "
               r"Step 5. This is a SCALE set by the swept bandwidth alone: it does not depend on the carrier $f_0$, on $T_c$ or on the amplitude; a window or noise only worsen it."),
    Derivation("Stepped frequency: synthetic bandwidth, resolution and unambiguous range",
               r"Step 1. In dwell $k$ the echo of a target at range $R$ has phase $-2\pi f_k\tau=-2\pi(f_0+k\Delta f)\,2R/c$. "
               r"Step 2. Across the dwells the phase therefore advances by $-4\pi\Delta f R/c$ per step: a sinusoid in the index $k$ whose frequency, in cycles per step, is $-2\Delta f R/c$. "
               r"Step 3. A discrete Fourier transform over $N$ steps resolves frequencies in cycles per step down to $1/N$ (the Dirichlet kernel has its first null at $1/N$), i.e. $\delta R=c/(2N\Delta f)$. "
               r"Step 4. The index frequency is only defined modulo one cycle per step, so ranges that differ by $c/(2\Delta f)$ are indistinguishable: the unambiguous range is $c/(2\Delta f)$. "
               r"Step 5. The relevant bandwidth is $N\Delta f$ (each step stands for a slice of width $\Delta f$), not the span $(N-1)\Delta f$ of the frequency law."),
)

_S1_UNITS = (
    UnitRow("f_0", "start (lowest) frequency of the sweep, or the CW / first-step frequency", "Hz"),
    UnitRow("B", "swept bandwidth of a sawtooth or triangle", "Hz"),
    UnitRow("T_c", "duration of one ramp (of each ramp of the triangle)", "s"),
    UnitRow("T_{idle}", "time held at f_0 after each sawtooth ramp", "s"),
    UnitRow("K_v", "VCO tuning sensitivity (a modelling parameter, UNKNOWN for hardware)", "Hz/V"),
    UnitRow("V_0", "control voltage that produces f_0", "V"),
    UnitRow("\\Delta f", "frequency step of the stepped-frequency waveform", "Hz"),
    UnitRow("N", "number of steps per sweep", "1"),
    UnitRow("T_{step}", "dwell time of each step", "s"),
    UnitRow("\\varphi_0", "generator phase offset", "rad"),
    UnitRow("A", "generator amplitude at the amplifier input (peak, not RMS); the same parameter as A_in of scope 2", "V"),
    UnitRow("f_s", "sampling rate of the generator view window (independent of the IF-rate record)", "Hz"),
    UnitRow("N_{view}", "number of samples of the generator view window", "1"),
    UnitRow("f_c", "reference carrier of the envelope representation", "Hz"),
    UnitRow("c", "propagation speed of the scene", "m/s"),
    UnitRow("S", "chirp slope B / T_c (derived)", "Hz/s"),
    UnitRow("T_{rep}", "repetition period (derived)", "s"),
    UnitRow("f_{min}, f_{max}", "lowest and highest instantaneous frequency (derived)", "Hz"),
    UnitRow("\\lambda", "wavelength c / f (derived)", "m"),
    UnitRow("\\delta R", "nominal range resolution (derived)", "m"),
)
S1_SYMBOL_FIELDS = MappingProxyType({
    "f_0": "generator.f0_hz", "B": "generator.bandwidth_hz", "T_c": "generator.chirp_s", "T_{idle}": "generator.idle_s", "K_v": "generator.k_v_hz_per_v",
    "V_0": "generator.v0_v", "\\Delta f": "generator.sfcw_step_hz", "N": "generator.sfcw_n_steps", "T_{step}": "generator.sfcw_t_step_s", "\\varphi_0": "generator.phi0_rad",
    "A": "tx.a_in_v", "f_s": "generator.spectrum_fs_hz", "N_{view}": "generator.spectrum_n_samples", "f_c": "generator.spectrum_f_c_hz", "c": "propagation.c_mps"})

_S1_CONDITIONS = (
    ValidityCondition("bt_product", "Time-bandwidth product of the sweep", r"B\,T_c\ge 100", ("generator.bandwidth_hz", "generator.chirp_s"), ("BTc", "bt_min"),
                      "BTc >= bt_min", "The flat-band (stationary-phase) description of the spectrum needs the sweep to dwell many cycles at each frequency.",
                      "the band-density MODEL is NOT_EVALUATED (Fresnel ripple and skirts are not small); the spectrum is still computed exactly, only the plateau statement is withdrawn.",
                      kind="MODEL", value_expr="BTc", value_unit="", applies_when="is_chirp", source="wave_spectrum.stationary_phase_prediction (policy threshold 100, EMPIRICAL)"),
    ValidityCondition("view_sampling", "Sampling of the view window", r"f_s>2\max|f(t)-f_c|\ (\text{RF: } f_s>2f_{max})",
                      ("generator.spectrum_fs_hz", "generator.spectrum_representation", "generator.spectrum_f_c_hz"), ("fs_view", "f_dev_view"), "fs_view > 2*f_dev_view",
                      "The window must resolve the instantaneous frequency of the chosen representation (the threshold is the idealised one; within a relative band of about 1e-15 of it the engine's guard on the rounded sampling instants may decide either way).",
                      "the engine REFUSES the spectrum (waveform.sampling_guard); the other blocks are unaffected.", kind="HARD",
                      value_expr="fs_view/(2*f_dev_view) if f_dev_view > 0 else inf", value_unit="x the Nyquist rate", source="waveform.sampling_guard"),
    ValidityCondition("window_covers_repetition", "The window covers a whole repetition", r"T_{obs}=\frac{N_{view}}{f_s}\ge T_{rep}",
                      ("generator.spectrum_n_samples", "generator.spectrum_fs_hz"), ("cover",), "cover >= 1",
                      "Only then does the spectrum show the whole sweep (and the line structure at 1/T_rep).",
                      "the spectrum is a SNAPSHOT of a part of the sweep (a short-time spectrum); it must not be read as the occupied band of the signal.", kind="ADVISORY",
                      value_expr="cover", value_unit="of one repetition", applies_when="isfinite(T_rep)", source="POLICY (educational)"),
    ValidityCondition("sweep_fits_memory", "A whole repetition fits in the view memory", r"f_s\,T_{rep}\le N_{max}=2^{22}",
                      ("generator.spectrum_fs_hz",), ("n_full", "n_max"), "n_full <= n_max",
                      "Samples needed to record one repetition at the chosen rate against the modelling bound of the spectrum interface.",
                      "the whole sweep cannot be shown at this rate: use a shorter sweep or the educationally scaled scene (c = 1000 m/s, kHz carrier).", kind="ADVISORY",
                      value_expr="n_full", value_unit="samples", applies_when="isfinite(T_rep)", source="wave_spectrum.MAX_SAMPLES (modelling bound, not physics)"),
    ValidityCondition("phase_model_pair", "Waveform and phase model are compatible", r"\text{phase model}\in\mathcal M(\text{kind})",
                      ("generator.kind", "generator.phase_model"), ("phase_model_ok",), "phase_model_ok",
                      "CW has the continuous model only; chirps use vco or reset; SFCW also continuous / coherent.",
                      "the engine REFUSES the combination (parameter phase_model).", kind="HARD", source="lab_core.PHASE_MODELS_BY_KIND (probed against MotionSceneConfig)"),
    ValidityCondition("sfcw_unambiguous", "Targets inside the unambiguous range of the steps", r"R_{max}<\frac{c}{2\Delta f}",
                      ("generator.sfcw_step_hz", "targets[*].range_m"), ("R_max_scene", "R_unamb"), "R_max_scene < R_unamb",
                      "The step profile repeats every c/(2 df); a farther target folds onto a nearer one.",
                      "range aliasing in the SFCW processing of scope 9 (the plan is REFUSED there, parameter max_range_m).", kind="ADVISORY",
                      value_expr="R_max_scene/R_unamb", value_unit="of the unambiguous range", applies_when="is_sfcw and 'R_max_scene' in has", source="dsp_sfcw.SfcwPlan"),
    ValidityCondition("sfcw_dwell_settling", "The echo settles inside the dwell", r"\tau_{max}=\frac{2R_{max}}{c}<T_{step}",
                      ("generator.sfcw_t_step_s", "targets[*].range_m"), ("tau_max", "T_step"), "tau_max < T_step",
                      "A settled value of each dwell exists only after the round-trip delay.",
                      "no settled window is left in the dwell (the SFCW plan is REFUSED, parameter settle_s).", kind="ADVISORY",
                      value_expr="tau_max/T_step", value_unit="of the dwell", applies_when="is_sfcw and 'tau_max' in has", source="dsp_sfcw.SfcwPlan"),
)

_S1_DERIVED = (
    DerivedSpec("f_min", "lowest frequency", "f_{min}", "Hz", r"f_{min}=f_0", "f_min", "waveform.Waveform.f_min"),
    DerivedSpec("f_max", "highest frequency", "f_{max}", "Hz", r"f_{max}=f_0+B\ \ (\text{SFCW: } f_0+(N-1)\Delta f)", "f_max", "waveform.Waveform.f_max"),
    DerivedSpec("span", "frequency span", "f_{max}-f_{min}", "Hz", r"\max_t f-\min_t f", "span", "waveform.Waveform.bandwidth"),
    DerivedSpec("slope", "chirp slope", "S", "Hz/s", r"S=B/T_c", "S", "waveform.ChirpConfig.slope"),
    DerivedSpec("t_rep", "repetition period", "T_{rep}", "s", r"T_{rep}", "T_rep", "waveform.Waveform.T_rep"),
    DerivedSpec("wavelength", "wavelength at the lowest frequency", "\\lambda", "m", r"\lambda=c/f_{min}", "lam_min_f", "dsp_radar.wavelength"),
    DerivedSpec("voltage_swing", "control-voltage swing", "V_{pp}", "V", r"V_{pp}=B/K_v", "V_pp", "waveform.ChirpConfig.V_pp"),
    DerivedSpec("bt_product", "time-bandwidth product", "BT_c", "1", r"B T_c", "BTc", "waveform.ChirpConfig.summary"),
    DerivedSpec("range_resolution", "nominal range resolution", "\\delta R", "m", r"c/(2B)\ \ \text{or}\ \ c/(2N\Delta f)", "R_res", "dsp_radar.range_resolution_bandwidth"),
    DerivedSpec("unambiguous_range", "unambiguous range of the steps", "R_u", "m", r"c/(2\Delta f)", "R_unamb", "dsp_sfcw.SfcwPlan.unambiguous_range_m"),
    DerivedSpec("view_window", "length of the view window", "T_{obs}", "s", r"N_{view}/f_s", "T_obs_view", "wave_spectrum.SignalSpectrum.t_obs_s"),
    DerivedSpec("view_cover", "fraction of one repetition seen", "T_{obs}/T_{rep}", "1", r"T_{obs}/T_{rep}", "cover", "wave_spectrum.signal_spectrum"),
)
_ALL = ("B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B9")


def _from(first: str) -> tuple:
    return _ALL[_ALL.index(first):]


_S1_EFFECTS = (
    ControlEffect("generator.kind", "Selects the waveform family: CW (one constant frequency), sawtooth, triangle or stepped frequency. The fields that do not belong to the family are disabled.",
                  "Every later block receives a different transmitted waveform: the frequency offset of the echo (scope 3), the beat (scope 6) and the processing route (scope 9) change with the family; the route of scope 9 must match the waveform.",
                  _ALL),
    ControlEffect("generator.f0_hz", "Moves the whole frequency law up or down (f_min = f_0) and changes the wavelength. The span B, the slope S and the nominal range resolution c/(2B) do not move.",
                  "The Doppler shift f_D = -2v/lambda scales with f_0 and the echo phase -4 pi R / lambda turns faster with range (a millimetre is a larger phase at a higher carrier). The beat of a static target, -S tau, does not change.",
                  _ALL, unchanged="slope S, bandwidth B, range resolution, beat frequency of a static target"),
    ControlEffect("generator.bandwidth_hz", "Changes the slope S = B/T_c, the highest frequency, the control-voltage swing B/K_v and the nominal range resolution c/(2B) (proportional to 1/B).",
                  "The beat frequency of a target at range R is 2 S R / c, so it is proportional to B: a larger B pushes the beat up (IF filter and ADC rate must follow) and improves the range resolution of scope 9. The Doppler shift is unchanged.",
                  _ALL, unchanged="carrier f_0, Doppler shift, repetition period"),
    ControlEffect("generator.chirp_s", "Changes the slope S = B/T_c (inversely), the time-bandwidth product B T_c and the repetition period.",
                  "The beat 2 B R /(c T_c) falls when T_c grows; the slow-time interval T_rep grows, so the largest unambiguous Doppler velocity lambda/(4 T_rep) falls. The nominal range resolution c/(2B) is unchanged.",
                  _ALL, unchanged="bandwidth B, nominal range resolution"),
    ControlEffect("generator.idle_s", "Adds time held at f_0 after each sawtooth ramp: the repetition period grows, the sweep duty T_c/T_rep falls and the spectrum gains a gated tone at f_0.",
                  "The ramp itself is unchanged; the slow-time interval T_rep grows (Doppler ambiguity) and the part of each repetition spent in the idle segment carries no sweep (no useful beat while it lasts).",
                  _ALL, unchanged="slope, bandwidth, beat during the ramp"),
    ControlEffect("generator.k_v_hz_per_v", "Changes only the control-voltage swing V_pp = B/K_v and the voltage trace. The frequency law f(t) does not depend on K_v (the voltage is set to produce the commanded sweep).",
                  "Nothing numerical: every later signal is identical. The blocks are marked stale because K_v belongs to the generator configuration (a conservative invalidation, shown so that you can verify it).",
                  _ALL, unchanged="f(t), phase, spectrum and every later block", numerically_downstream=False),
    ControlEffect("generator.v0_v", "Shifts the control-voltage trace by V_0 (the voltage that produces f_0). The frequency law is unchanged.",
                  "Nothing numerical downstream (conservative invalidation, as for K_v).", _ALL, unchanged="f(t), phase, spectrum and every later block", numerically_downstream=False),
    ControlEffect("generator.sfcw_step_hz", "Sets the step spacing: highest frequency, synthetic bandwidth N df, nominal resolution c/(2 N df) and the unambiguous range c/(2 df) all change.",
                  "The range profile of the stepped-frequency processing (scope 9) is periodic with c/(2 df): a target beyond it folds onto a nearer one.", _ALL),
    ControlEffect("generator.sfcw_n_steps", "Sets the number of steps: sweep duration N T_step, synthetic bandwidth N df and the nominal resolution c/(2 N df).",
                  "More steps give a finer range profile in scope 9 at the price of a longer sweep (slower update, more Doppler distortion).", _ALL),
    ControlEffect("generator.sfcw_t_step_s", "Sets the dwell time: the sweep duration N T_step and the width 1/T_step of each spectral line.",
                  "The dwell must be longer than the round-trip delay for a settled echo value to exist (scope 3, scope 9 plan); a longer dwell means more samples per step and a slower sweep.", _ALL),
    ControlEffect("generator.phase_model", "Chooses how the phase is continued across a repetition: 'vco' continuous (a physical integrator), 'reset' restarts at phi_0 each repetition, SFCW also 'continuous' / 'coherent'.",
                  "The frequency law is identical; the PHASE differs: with 'reset' a phase jump of 2 pi times the fractional part of the repetition phase appears at each junction, which later blocks see as a step in the slow-time phase.",
                  _ALL, unchanged="f(t)"),
    ControlEffect("generator.phi0_rad", "Adds a constant to the phase of the whole signal. The frequency law and the magnitude spectrum are unchanged.",
                  "No frequency anywhere changes. Whether the constant reaches the beat phase depends on the mixer reference (scope 6); the echo is a delayed copy of the same signal.", _ALL,
                  unchanged="f(t), magnitude spectrum"),
    ControlEffect("generator.spectrum_representation", "Chooses how the same signal is sampled and displayed: RF (the real signal, needs fs above twice the highest frequency), envelope (carrier removed about f_c) or baseband (f_c = band centre).",
                  "Only the generator view and the TX window of scope 2 (they share it) change; no later signal changes.", ("B1", "B2"), unchanged="the physical signal and every later block"),
    ControlEffect("generator.spectrum_fs_hz", "Sets the sampling rate of the view window: the visible band (plus or minus fs/2) and, with the sample count, the window length.",
                  "Only the generator view and the TX window of scope 2 change.", ("B1", "B2"), unchanged="every later block"),
    ControlEffect("generator.spectrum_n_samples", "Sets the number of samples of the view window: window length T_obs = N/f_s and resolution 1/T_obs.",
                  "Only the generator view and the TX window of scope 2 change.", ("B1", "B2"), unchanged="every later block"),
    ControlEffect("generator.spectrum_window", "Chooses the spectral window: the rectangular window has the narrowest main lobe and the highest leakage; Hann, Hamming and Blackman trade main-lobe width for side-lobe level. For a swept signal a taper also shapes the plateau of the spectrum (each frequency is weighted by the window at the time it is visited): only the rectangular window gives the flat band-density level.",
                  "Only the generator view and the TX window of scope 2 change.", ("B1", "B2"), unchanged="every later block"),
    ControlEffect("generator.spectrum_f_c_hz", "Sets the reference carrier of the ENVELOPE representation only (None: the band centre); it is IGNORED, with a warning on the plots, under 'baseband' (always the band centre) and 'rf'. It moves the origin of the offset axis and the sampling requirement; the physical signal is unchanged.",
                  "Only the generator view and the TX window of scope 2 change.", ("B1", "B2"), unchanged="the physical signal and every later block"),
    ControlEffect("tx.a_in_v", "The generator amplitude A: the signal and its spectrum scale linearly (x A, plus 20 log10 A dB), the power as A squared. This scope draws the unit-amplitude generator; the amplitude is applied in scope 2.",
                  "The amplitude at the antenna terminals and every echo amplitude scale with A (power with A squared): the signal-to-noise ratio changes; no frequency, delay or phase changes.",
                  _from("B2"), unchanged="f(t), phase, shape of the spectrum"),
)

_S1_EXPERIMENTS = (
    Experiment("halve_bandwidth", "Halve the swept bandwidth", "lab_class_example", (("generator.bandwidth_hz", 252.5e6),),
               "The slope, the highest frequency and the nominal range resolution in the derived table.",
               "S falls from 25.25 GHz/s to 12.63 GHz/s; the nominal range resolution c/(2B) doubles from about 0.297 m to 0.594 m; the carrier and the wavelength do not move."),
    Experiment("window_vs_sweep", "A window shorter and longer than the sweep (educationally scaled scene)", "scaled_educational",
               (("generator.spectrum_representation", "rf"), ("generator.spectrum_fs_hz", 20000.0), ("generator.spectrum_n_samples", 490)),
               "The spectrum plot and the condition 'the window covers a whole repetition'.",
               "Two whole repetitions (24.5 ms) are in view: the spectrum fills 1 to 5 kHz with Fresnel ripple. B T_c is only 40, so the flat-band model is flagged as not applicable. Shorten the window to 40 samples (2 ms) and the spectrum shows only the part of the band swept during that time."),
    Experiment("phase_reset", "Phase continuity: vco against reset", "scaled_educational",
               (("generator.spectrum_representation", "rf"), ("generator.spectrum_fs_hz", 20000.0), ("generator.spectrum_n_samples", 490), ("generator.phase_model", "reset")),
               "The signal plot at the repetition boundary (t = 12.25 ms).",
               "The frequency law is unchanged but the phase jumps by 90 degrees at each reset (32.25 cycles per repetition); with 'vco' the phase is continuous."),
    Experiment("cw_limit", "The CW limit", "lab_class_example", (("generator.kind", "cw"),),
               "The frequency law and the spectrum.", "f(t) is a horizontal line at f_0 and the spectrum is a single line (its width is the window resolution 1/T_obs); there is no bandwidth and no range resolution."),
    Experiment("sfcw_same_bandwidth", "Stepped frequency with the same synthetic bandwidth", "lab_class_example", (("generator.kind", "sfcw"),),
               "The staircase law and the derived table.",
               "100 steps of 5.05 MHz give a synthetic bandwidth of 505 MHz, so the nominal resolution c/(2 N df) is again 0.297 m; the unambiguous range c/(2 df) is 29.7 m; the sweep lasts 50 ms."),
)

_S1_PLOTS = (
    PlotText(
        S1_PLOT_FREQ, "Instantaneous frequency against time",
        question=("Which frequency does the generator command at each instant, and how fast does it sweep? How do f_0, B, T_c, T_idle, the waveform family and the step plan change f(t)?",),
        axes_units=("x: time since the start of a repetition, in seconds (engineering prefix chosen from the visible window); three repetitions are drawn (1 ms for CW).",
                    "y: instantaneous frequency f(t) in hertz. The control voltage v(t) in volts is an affine copy (f = f_0 + K_v (v - V_0)) and may be shown on its own panel."),
        amplitude_color="There is no amplitude or colour scale: the height of a point is the frequency. One trace per quantity; the cursor reads the nearest sample with its unit.",
        method=("The law is evaluated in closed form by the engine (waveform.inst_frequency, sampled on 1201 points); nothing is a spectrum estimate and the carrier is not sampled.",
                "Model: linear VCO (constant K_v), ideal instantaneous resets, left-closed segments (at an exact boundary the new segment applies), no phase noise. These are educational simplifications."),
        patterns=("Sawtooth: a ramp of slope S = B/T_c from f_0 to f_0 + B, then (with idle time) a flat stretch at f_0 and a vertical drop. The rise over the run is the slope.",
                  "Triangle: up-ramp of slope +S then down-ramp of slope -S, period 2 T_c, no idle. Stepped frequency: N constant levels spaced by the step, each T_step long, then a drop of (N-1) steps. CW: one horizontal line.",
                  "The voltage trace has the same shape as f(t): it is the frequency command divided by K_v."),
        artifacts=("The vertical segments at the resets are only the straight line that joins two samples: the law is discontinuous, there is no physical transition drawn.",
                   "The 1201-point grid does not resolve a flyback shorter than a sample; the real VCO has a settling time, a nonlinear K_v and phase noise, none of which is modelled."),
        conclusions=("Valid: the slope, the span, the repetition period, the limits f_min and f_max, the staircase of the step plan, and the affine relation between voltage and frequency.",
                     "Unsupported: the linearity, the tuning accuracy and the settling of a real VCO; that a laboratory oscillator can produce this sweep (UNKNOWN); anything about spectral purity.")),
    PlotText(
        S1_PLOT_SIGNAL, "Generated signal against time (RF and complex envelope)",
        question=("What does the generated signal look like in time, and how does the real RF signal relate to its complex envelope (the equivalent baseband representation)?",),
        axes_units=("x: time inside the generator view window, in seconds, starting at t = 0 (the window length is N_view/f_s and has nothing to do with the IF-rate record of the later blocks).",
                    "y: volts of the unit-amplitude generator output. RF: the real signal cos(phi(t)). Envelope or baseband: the real and imaginary parts (or modulus and phase) of exp(j (phi - 2 pi f_c t)); the reference carrier f_c is stated in the label."),
        amplitude_color="RF: peak plus or minus 1 V (multiply by the amplitude A for the real voltage, scope 2). Envelope: constant modulus 1 V; the two parts oscillate at the offset frequency f - f_c. One colour per trace.",
        method=("The engine samples waveform.phase on t_k = k/f_s (through wave_spectrum, which applies the sampling guard) and forms cos(phi) or exp(j(phi - 2 pi f_c t)). The sampling guard REFUSES a rate that would alias: f_s above twice the highest frequency (RF) or above twice the largest offset from f_c (envelope).",),
        patterns=("RF: an oscillation whose period shortens as the frequency rises. At laboratory-class settings the window is microseconds long, so the frequency hardly changes inside it and you see a nearly constant sinusoid; zoom to see single cycles.",
                  "Envelope: a much slower oscillation at the offset frequency; for a CW signal with f_c = f_0 it is a constant (a point in the I/Q plane). A phase jump (phase model reset, or the coherent / reset conventions of the stepped frequency) is a visible discontinuity at the repetition or dwell boundary."),
        artifacts=("By default only the first 20 cycles at the window start are drawn (option 'cycles drawn'; the spectrum uses the whole window), so single cycles are visible, I solid and Q dashed. With 'cycles drawn' set to none a window of thousands of cycles is drawn as a filled band: the picture is decimated (minimum and maximum envelope) for display only; the cursor readout uses the drawn data.",
                   "A window that is a small fraction of one repetition is a SNAPSHOT: the banner above the plots says so, and the spectrum is then the single line of the instantaneous frequency, not the band.",
                   "The choice of f_c is a convention: the same RF signal has many envelopes, so the envelope phase is meaningful only together with the stated f_c; computing it by subtraction loses precision when the phase is very large."),
        conclusions=("Valid: the phase-frequency relation, the identity s = Re{envelope x carrier}, the sampling requirements, the phase continuity of the chosen model.",
                     "Unsupported: the absolute voltage of a real generator, phase noise, start-up transients, harmonics.")),
    PlotText(
        S1_PLOT_SPECTRUM, "Frequency spectrum of the generated signal",
        question=("Which frequencies does the signal contain, how is its power spread over them, what is the resolution of this picture, and what changes between the RF and the baseband representation?",),
        axes_units=("x: frequency in hertz: the absolute RF frequency for the RF representation, the offset f - f_c for envelope or baseband (f_c is stated in the label).",
                    "y: amplitude spectrum in dB relative to 1 V (a bin-centred tone of peak amplitude A reads A), or the power spectral density in V^2/Hz."),
        amplitude_color="Level in dB: 0 dB is 1 V for the amplitude spectrum. A tone of amplitude A stands at 20 log10 A. The density of a spread signal depends on how the power is spread, not on A alone. One colour per trace.",
        method=("wave_spectrum.signal_spectrum samples the generator, applies the chosen window and calls the project FFT (dsp_spectrum). The resolution cell is exactly 1/T_obs with T_obs = N_view/f_s; zero padding only samples the same spectrum more finely. The RF and the envelope spectra are related exactly: the one-sided RF amplitude equals the envelope amplitude and the RF power density is half the envelope density (negligible mirror overlap).",),
        patterns=("CW: one line at f_0 (RF) or at f_0 - f_c (envelope), as wide as the window resolution.",
                  "Long sweep (window of at least one repetition, B T_c much greater than 1): with the RECTANGULAR window, an almost flat plateau over [f_0, f_0 + B] with density A^2/(2B) times the duty (RF), Fresnel ripple on the plateau and rounded edges with skirts outside the band; most of the power is inside the nominal band (about 92 percent at B T_c = 10, 98 percent at 100, derived in the project). With the default Hann window (and Hamming, Blackman) the plateau is NOT flat: a sweep visits each frequency at one time, so the window weights that frequency by its value at that time (Hann over two repetitions: about 0.67 of the level at the band centre, 1.28 at the edges; Blackman 0.39 and 1.52, EMPIRICAL at B T_c = 1000).",
                  "Repeated sweeps: the lines are spaced by 1/T_rep. A sawtooth with idle time adds a gated tone at f_0. Stepped frequency: N lines at f_0 + k df, each of width about 1/T_step, when df is larger than about 1/T_step (separate lines); for smaller steps the lines overlap into one band.",
                  "Snapshot window: if S T_obs^2 is much smaller than 1 the frequency moves less than one resolution cell during the window and the spectrum is a single line at the instantaneous frequency, not the band of the sweep; the two band-edge markers then show where the nominal band is, not what the window contains (the banner above the plots says SNAPSHOT)."),
        artifacts=("Window leakage: side lobes of the chosen window; a record that is not a whole number of repetitions smears the lines. Ripple on the plateau is the true Fresnel ripple of a finite sweep, not noise.",
                   "For a swept signal a time window TAPERS the plateau (Hann: about 0.67 of the rectangular level at the band centre, 1.28 at the edges for two repetitions). This is the time-frequency mapping of a chirp, not leakage: the same window on a CW tone only changes the side lobes.",
                   "Zero padding makes the curve look smoother, never narrower. Out-of-band skirts fold back (aliasing) when the sampling rate is not much larger than the span: an accepted rate lowers aliasing, it does not remove it.",
                   "Levels many orders of magnitude below the plateau (a relative level of about 1e-16 and below) are rounding of the FFT, not signal."),
        conclusions=("Valid: where the lines or the band lie, the resolution cell, the exact RF-envelope relation, the plateau level A^2/(2B) x duty ONLY with the rectangular window, when B T_c is large and the window covers the sweep (with another window the plateau is shaped by the window, and the level is not the model's).",
                     "Unsupported: that the bandwidth is exactly B (it is about B plus skirts); phase-noise skirts, spurious lines or harmonics of a real VCO; any resolution finer than 1/T_obs; a statement about the whole sweep from a short snapshot.")),
)

_S1_REFERENCES = (
    Reference("M. A. Richards", "Fundamentals of Radar Signal Processing, 2nd ed., section 4.6.1 (linear frequency modulation)", "McGraw-Hill; no printed page numbers", "PDF pp. 265-267",
              "Defines the linear FM pulse by a phase that is quadratic in time, so the instantaneous frequency rises linearly; remarks that the magnitude spectrum becomes nearly rectangular as the time-bandwidth product grows."),
    Reference("M. A. Richards", "Fundamentals of Radar Signal Processing, 2nd ed., section 4.6 (principle of stationary phase for the LFM spectrum)", "McGraw-Hill", "PDF pp. 270-272",
              "Approximates the spectrum of a long linear sweep by a flat magnitude over the swept band with a quadratic spectral phase; an approximation that neglects the ripple and the band-edge skirts."),
    Reference("M. A. Richards", "Fundamentals of Radar Signal Processing, 2nd ed., section 4.8 (the stepped frequency waveform)", "McGraw-Hill", "PDF pp. 294-300",
              "Describes a burst of constant-frequency pulses whose carrier is raised by a fixed step; the total bandwidth is the number of steps times the step, the range profile repeats every c/(2 step)."),
    Reference("M. A. Richards", "Fundamentals of Radar Signal Processing, 2nd ed., section 4.1 and eqs. (1.17)-(1.21) (complex envelope, in-phase and quadrature)", "McGraw-Hill", "PDF pp. 226-227 and 53-55",
              "Introduces the complex envelope of a modulated carrier and the equivalence between a real band-pass waveform and its complex low-pass representation."),
    Reference("B. R. Mahafza", "Radar Systems Analysis and Design Using MATLAB, LFM spectrum with Fresnel integrals", "Chapman and Hall / CRC, 2022", "PDF pp. 75-77",
              "Gives the exact spectrum of a rectangular-envelope linear FM pulse in terms of Fresnel integrals, which shows the in-band ripple and the edge behaviour that the flat-band model omits."),
    Reference("B. R. Mahafza", "Radar Systems Analysis and Design Using MATLAB, stepped frequency waveforms and the inverse DFT range profile", "Chapman and Hall / CRC, 2022", "PDF pp. 284-291",
              "Derives the range profile of a stepped-frequency burst by an inverse discrete Fourier transform over the steps, with resolution c/(2 N step) and unambiguous range c/(2 step)."),
)

_S1_CORRESPONDENCE = (
    Correspondence("NB-A", "§1 model; §3 (Q1) voltage and frequency; §4 (Q2) phase is the integral of frequency", ("waveform.ChirpConfig", "waveform.SawtoothFMCW", "waveform.TriangleFMCW",
                                                                                                                       "waveform.inst_frequency", "waveform.phase_analytic", "waveform.control_voltage")),
    Correspondence("NB-A", "§5 (Q3) the transmitted chirp; §6 (Q4) phase continuity; §7 (Q5) effect of B and T_c", ("waveform.tx_signal", "waveform.phase_per_repetition", "waveform.time_axis")),
    Correspondence("NB-A", "§9c (Q9) the CW reference; §9d (Q10) stepped frequency and its phase conventions", ("waveform.CWWaveform", "waveform.SteppedFrequencyWaveform")),
    Correspondence("NB-A", "§9e (Q11) four waveform laws side by side; §9f (Q12) validity of the model", ("waveform.sampling_guard", "waveform.make_waveform", "waveform.example_lab_like")),
    Correspondence("build_ext/E1 notes", "E1 spectrum interface of the generators (no notebook section yet)", ("wave_spectrum.signal_spectrum", "wave_spectrum.line_spectrum",
                                                                                                              "wave_spectrum.stationary_phase_prediction", "wave_spectrum.baseband_carrier", "dsp_spectrum.amplitude_spectrum")),
    Correspondence("NB-B1", "§6 (Q4) the complex envelope; §8 (Q6) span, bandwidth and sampling rate of the envelope", ("transmitter.Transmitter.complex_envelope", "transmitter.real_from_envelope")),
    Correspondence("NB-LAB engine facade", "scope 1 data of the laboratory", ("lab_chain.build_waveform", "lab_chain.generator_law_grid", "dsp_radar.range_resolution_bandwidth", "dsp_sfcw.SfcwPlan")),
)

_S1_INTERPRETATION = (
    "Modes. In ISOLATED mode the generator is studied with the canonical standard downstream; in INTEGRATED mode a change here also changes the TX, the echoes and everything after them, and the blocks that become obsolete are marked stale until recomputed.",
    "Change B (bandwidth): the slope S = B/T_c changes, the range resolution c/(2B) scales as 1/B, the beat of every target scales as B. The frequency of the carrier and the Doppler shift do not move.",
    "Change T_c (ramp duration): S changes inversely and the slow-time interval changes; resolution stays c/(2B) because B is unchanged. A longer ramp gives a smaller beat for the same range.",
    "Change f_0 (carrier): the wavelength, the Doppler shift and the phase turning rate per metre change; the slope, the bandwidth and the beat of a static target do not.",
    "Change the waveform family: CW has no bandwidth (no range information from frequency, only Doppler); sawtooth and triangle share the slope law (the triangle also has a down-ramp); stepped frequency holds each frequency for a dwell and gets its range information from the phase across the steps.",
    "Change the phase model: the frequency law is identical, the phase is not; the difference is a phase jump at each junction.",
    "Change K_v or V_0: only the voltage trace moves; f(t) and everything downstream is numerically unchanged although the blocks are marked stale.",
    "Change the view (representation, f_s, N_view, window, f_c): only this scope and the TX window of scope 2 change; the signals that travel to the later blocks do not.",
    "Experiments to try are listed in EXPERIMENTS (halve B, window against sweep, vco against reset, the CW limit, stepped frequency of equal bandwidth).",
)

_S1_LIMITATIONS = (
    "Ideal VCO: linear tuning, instantaneous resets, no settling, no phase noise, no amplitude modulation, no harmonics. Real hardware is UNKNOWN and is not claimed.",
    "Laboratory values (2.1475 GHz, 505 MHz, 20 ms, K_v = 101 MHz/V) are EXAMPLES reused from an earlier simulator, not specifications; only the 0.2 Hz oscillation of the target is the researcher's case.",
    "The generator view is a sampled window: a swept signal is not band-limited, so an accepted sampling rate lowers aliasing but does not exclude it; at laboratory-class settings the whole sweep cannot be recorded at a rate that resolves the carrier (the educationally scaled scene exists for that).",
    "The spectrum is the spectrum of a finite record (resolution 1/T_obs), not of an infinite signal; the flat-band description is a MODEL for B T_c much greater than 1.",
    "Amplitude: this scope draws the unit-amplitude generator; the amplitude control is the amplifier-input amplitude of scope 2.",
    "The stepped-frequency waveform here is a continuous-wave model with no off time between dwells and explicit phase conventions; it differs from the pulse-burst waveform of the book.",
)

_S1_ASSUMPTIONS = (
    "Linear VCO: f = f_0 + K_v (v - V_0) with constant K_v (educational simplification).",
    "Ideal, instantaneous voltage resets; no settling transient (educational simplification).",
    "No phase noise, no amplitude modulation, constant amplitude A (educational simplification).",
    "f = (1/2 pi) dphi/dt is an exact definition; the continuous-phase ('vco') model is the physical property of an integrator; the 'reset' model is a textbook idealisation shown for comparison.",
    "The stepped-frequency phase conventions (continuous, coherent, reset) are instrument dependent; none is assumed to be the one.",
    "The generator view is sampled at a rate above the engine's guard; the carrier of the radar scene is never sampled in the later blocks (the repetition-local difference-channel formulation).",
)

SCOPE_1 = _typeset(ScopeText(
    S1_ID, "B1", "Scope 1 - Signal generation and VCO",
    objective=("Learn how a handful of generator parameters (carrier or start frequency, bandwidth, chirp duration, amplitude, phase, step plan) become the three views of one signal: its instantaneous frequency, its waveform and its spectrum, "
               "and learn to tell the real RF signal from its equivalent baseband (complex envelope) representation.",),
    question=("If I change B, T_c, f_0 or the waveform family, what changes in f(t), in s(t) and in the spectrum, what does not, and which of those changes will every later block inherit?",),
    equations=_S1_EQUATIONS, derivations=_S1_DERIVATIONS, units=_S1_UNITS, assumptions=_S1_ASSUMPTIONS,
    validity=tuple(c.sentence() for c in _S1_CONDITIONS), correspondence=_S1_CORRESPONDENCE, interpretation=_S1_INTERPRETATION, limitations=_S1_LIMITATIONS,
    references=_S1_REFERENCES, plots=_S1_PLOTS))

# ====================================================================================================== SCOPE 2 - transmission (TX amplifier and antenna)
S2_ID = "scope2_tx"
S2_PLOT_SIGNALS, S2_PLOT_SPECTRA, S2_PLOT_PATTERN = "b2.signals", "b2.spectra", "b2.pattern"

_S2_EQUATIONS = (
    CheckedEquation("Amplifier gain", r"g=10^{G_{PA}/20},\qquad G_p=g^2=10^{G_{PA}/10}\ \ (\text{matched, one reference impedance})",
                    "G_PA is the gain in decibels (the control), g the voltage ratio and G_p the power ratio; 20 for a voltage ratio, 10 for a power ratio; the power gain is the square of the voltage gain only for matched terminals.", key="amp_gain",
                    expr="10**(G_db/20)", variables=("G_db",)),
    CheckedEquation("Transmitted signal", r"s_{TX}(t)=g\,A_{in}\cos\!\big(\varphi_{gen}(t)+\theta\big)",
                    "The amplifier scales the amplitude and adds a constant insertion phase theta; the frequency law is the generator's.", key="tx_signal",
                    expr="10**(G_db/20)*A_in*np.cos(phi_gen + theta)", variables=("G_db", "A_in", "phi_gen", "theta")),
    CheckedEquation("Effect of the insertion phase", r"\cos(2\pi f t+\theta)=\cos\!\big(2\pi f\,(t+t_\theta)\big),\qquad t_\theta=\frac{\theta}{2\pi f}",
                    "A constant phase is a time advance of the carrier (the waveform arrives t_theta earlier); the frequency does not change.", key="insertion_phase_advance",
                    expr="theta/(2*pi*f)", variables=("theta", "f")),
    CheckedEquation("Input power", r"P_{in}=\frac{A_{in}^2}{2R_{load}}", "Average over carrier cycles of a real cosine of peak amplitude A (not RMS) into a reference impedance R_load.", key="power_in",
                    expr="A_in**2/(2*R)", variables=("A_in", "R")),
    CheckedEquation("Transmitted power", r"P_t=\frac{A_{out}^2}{2R_{load}}=G_p\,P_{in},\qquad A_{out}=gA_{in}",
                    "Carrier power at the antenna terminals (matched terminals: all of it is accepted by the antenna).", key="power_out",
                    expr="(10**(G_db/20)*A_in)**2/(2*R)", variables=("G_db", "A_in", "R")),
    CheckedEquation("Feed-line loss (equivalent amplifier)", r"P_{PA}=G_pP_{in},\qquad P_t=\frac{P_{PA}}{L_{line}},\quad L_{line}=10^{L_{dB}/10}\ \Rightarrow\ P_t=10^{(G_{PA}-L_{dB})/10}\,\frac{A_{in}^2}{2R_{load}}",
                    "A matched dissipative line between the amplifier and the antenna divides the power by L_line; the engine evaluates it as ONE equivalent amplifier of gain G_PA - L_dB (C1 mapping): "
                    "P_t is then the power at the ANTENNA terminals, P_PA the power at the amplifier output, P_PA - P_t the heat of the line. The line's phase is part of theta.", key="line_loss",
                    expr="10**((G_db - L_db)/10)*A_in**2/(2*R)", variables=("G_db", "L_db", "A_in", "R")),
    CheckedEquation("Instantaneous power", r"p(t)=\frac{s_{TX}^2(t)}{R_{load}}\in[0,\,2P_t]",
                    "The instantaneous power of a constant-envelope carrier oscillates between 0 and twice its cycle average; the radar 'peak power' is P_t.", key="power_inst_max",
                    expr="A_out**2/R", variables=("A_out", "R")),
    CheckedEquation("Power in dBm", r"P_{dBm}=10\log_{10}\frac{P}{1\,\mathrm{mW}}", "0 dBm is 1 mW.", key="dbm", expr="10*np.log10(P/1e-3)", variables=("P",)),
    CheckedEquation("Radiated and dissipated power", r"P_{rad}=\eta\,P_t,\qquad P_{loss}=(1-\eta)\,P_t",
                    "Efficiency eta: the fraction of the terminal power that is radiated; the rest heats the antenna.", key="power_rad", expr="eta*P_t", variables=("eta", "P_t")),
    CheckedEquation("Antenna gain", r"G_t=\eta\,D,\qquad G_t[\mathrm{dBi}]=D[\mathrm{dBi}]+10\log_{10}\eta",
                    "Gain = efficiency times directivity; it creates no power: the radiated power is eta P_t whatever D is.", key="gain_t_dbi",
                    expr="D_dbi + 10*np.log10(eta)", variables=("D_dbi", "eta")),
    CheckedEquation("EIRP and peak radiation intensity", r"\mathrm{EIRP}=G_tP_t=\eta DP_t,\qquad U_{max}=\frac{\mathrm{EIRP}}{4\pi}",
                    "EIRP is the input power a lossless isotropic radiator would need for the same peak intensity; it is not a power that flows anywhere.", key="eirp",
                    expr="eta*10**(D_dbi/10)*P_t", variables=("eta", "D_dbi", "P_t")),
    CheckedEquation("Spectrum of the amplified signal", r"|X_{after}(f)|=g\,|X_{before}(f)|,\qquad 20\log_{10}\frac{|X_{after}|}{|X_{before}|}=G_{PA}\ \mathrm{dB}",
                    "A linear, memoryless, constant-gain block scales the whole spectrum by the same factor and creates no new frequency.", key="spectrum_ratio",
                    expr="10**(G_db/20)", variables=("G_db",)),
    CheckedEquation("Rectangular uniform aperture", r"F(\mathbf u)=\Big[\mathrm{sinc}\Big(\frac{a\,u_y}{\lambda}\Big)\,\mathrm{sinc}\Big(\frac{b\,u_z}{\lambda}\Big)\Big]^2,\quad \mathrm{sinc}\,x=\frac{\sin\pi x}{\pi x}",
                    "Normalised power pattern (F = 1 at the boresight) of a uniform a x b aperture; u_y, u_z are direction cosines; front half-space only; no phase.", key="rect_pattern",
                    expr="(np.sinc(a*uy/lam)*np.sinc(b*uz/lam))**2", variables=("a", "b", "uy", "uz", "lam")),
    CheckedEquation("Circular uniform aperture", r"F(\theta)=\Big[\frac{2J_1(v)}{v}\Big]^2,\qquad v=\frac{\pi d\sin\theta}{\lambda}",
                    "Axisymmetric pattern of a uniform circular aperture of diameter d (J_1 is the Bessel function).", key="circ_pattern",
                    expr="(2*j1(pi*d*np.sin(theta)/lam)/(pi*d*np.sin(theta)/lam))**2", variables=("d", "theta", "lam")),
    CheckedEquation("Half-power beamwidth (rectangular)", r"\Theta_{3\,dB}=2\arcsin\!\Big(0.442946\,\frac{\lambda}{a}\Big)\approx0.886\,\frac{\lambda}{a}",
                    "Full width between the half-power points of the principal cut (the constant solves sinc^2(x) = 1/2).", key="rect_hpbw", expr="2*np.arcsin(0.442946*lam/a)", variables=("lam", "a")),
    CheckedEquation("Half-power beamwidth (circular)", r"\Theta_{3\,dB}=2\arcsin\!\Big(0.514497\,\frac{\lambda}{d}\Big)\approx1.029\,\frac{\lambda}{d}",
                    "The constant is 1.61634/pi, where [2 J1(v)/v]^2 = 1/2.", key="circ_hpbw", expr="2*np.arcsin(0.514497*lam/d)", variables=("lam", "d")),
    CheckedEquation("First side lobe (rectangular cut)", r"\mathrm{SLL}_{rect}=20\log_{10}\Big|\frac{\sin x_1}{x_1}\Big|=-13.26\ \mathrm{dB},\quad \tan x_1=x_1,\ x_1=4.4934",
                    "Peak of the first side lobe of the principal cut; it exists in visible space only when the aperture is large enough (sin theta = x_1 lambda /(pi a) must be below 1).", key="rect_sidelobe",
                    expr="20*np.log10(abs(np.sin(4.493409)/4.493409))"),
    CheckedEquation("First side lobe (circular)", r"\mathrm{SLL}_{circ}=20\log_{10}\Big|\frac{2J_1(v_1)}{v_1}\Big|=-17.57\ \mathrm{dB},\quad J_2(v_1)=0,\ v_1=5.1356",
                    "Peak of the first side lobe of the circular pattern.", key="circ_sidelobe", expr="20*np.log10(abs(2*j1(5.135622)/5.135622))"),
    CheckedEquation("Directivity of a large aperture", r"D=\frac{4\pi}{\Omega},\ \ \Omega=\int F\,d\Omega;\qquad D\approx\frac{4\pi ab}{\lambda^2}\ \text{(rect.)},\ \ D\approx\Big(\frac{\pi d}{\lambda}\Big)^2\ \text{(circ.)}",
                    "The integral is the definition; the closed forms are asymptotic (aperture much larger than the wavelength).", key="directivity_large_rect", expr="4*pi*a*b/lam**2",
                    variables=("a", "b", "lam"), applies_to=()),
    CheckedEquation("Gain toward a direction", r"G(\mathbf u)=\eta D\,F(\mathbf u),\qquad \mathrm{EIRP}(\mathbf u)=\mathrm{EIRP}\,F(\mathbf u)",
                    "The pattern gives only the ANGULAR factor; the peak is the declared directivity of the antenna block.", key="gain_toward", expr="eta*10**(D_dbi/10)*F", variables=("eta", "D_dbi", "F")),
    CheckedEquation("Far-field distance", r"R_{ff}=\frac{2d^2}{\lambda}", "Conventional start of the far field of an aperture of largest dimension d.", key="far_field", expr="2*d**2/lam", variables=("d", "lam")),
    CheckedEquation("Effective reflection with the pattern", r"\Gamma_{eff}=\Gamma\sqrt{f_t\,f_r\,\mathrm{PLF}}",
                    "How the transmit factor f_t (and the receive factor f_r and the polarization factor, scope 5) reach the engine: through the reflection factor, so the echo POWER scales with f_t f_r PLF.",
                    key="gamma_eff", expr="gamma*np.sqrt(ft*fr*plf)", variables=("gamma", "ft", "fr", "plf")),
    CheckedEquation("Polarization loss (linear tilt)", r"\mathrm{PLF}=|\langle\mathbf a,\mathbf w\rangle|^2=\cos^2\psi\ \ (\text{two linear states tilted by }\psi);\quad 1/2\ \ (\text{circular against linear})",
                    "Fraction of the power that a receive polarization accepts; with the 'scalar' model it is the receive-side factor rx.pol_factor of scope 5.", key="plf_linear", expr="np.cos(psi)**2", variables=("psi",)),
    CheckedEquation("Polarization loss of the link ('states' model, odd-bounce target)", r"\mathbf w=\overline{\mathbf p_t},\qquad \mathrm{PLF}=\big|\langle\mathbf a_r,\mathbf w\rangle\big|^2=\big|\mathbf p_t^{\mathsf T}\mathbf a_r\big|^2",
                    "p_t is the Jones vector the transmit antenna radiates, a_r the one the receive antenna would radiate. An odd-bounce (identity) target returns the complex conjugate of p_t (the circular sense "
                    "reverses), so the same circular sense on both antennas gives PLF = 0, opposite senses 1, two linear states cos^2 of their tilt, circular against linear 1/2. This DERIVED factor "
                    "REPLACES rx.pol_factor (never both).", key="plf_link", expr="abs(np.dot(p_t, a_r))**2", variables=("p_t", "a_r")),
)

_S2_DERIVATIONS = (
    Derivation("Voltage gain, power gain and the factor 20 against 10",
               r"Step 1. For a cosine of peak amplitude $A$ into a resistance $R$ the cycle-averaged power is $A^2/(2R)$. "
               r"Step 2. With one reference impedance at input and output, an amplitude gain $g$ gives $P_t/P_{in}=(gA_{in})^2/A_{in}^2=g^2$. "
               r"Step 3. Calling that power ratio $G_p=g^2$ and converting to decibels, $G_{PA}=10\log_{10}G_p=10\log_{10}g^2=20\log_{10}g$. "
               r"Step 4. Hence a gain of $G_{PA}$ dB multiplies the voltage by $10^{G_{PA}/20}$ and the power by $10^{G_{PA}/10}$: +6.02 dB doubles the voltage and quadruples the power. "
               r"Step 5. If the input and output impedances differ the relation is $G=g^2R_{in}/R_{load}$; the lab states one matched impedance and does not model the general case."),
    Derivation("From directivity and efficiency to the EIRP: where power is created and where it is not",
               r"Step 1. Let the terminals receive $P_t$. A fraction $\eta$ is radiated, $P_{rad}=\eta P_t$; the rest, $(1-\eta)P_t$, is dissipated. "
               r"Step 2. The radiation intensity is $U(\mathbf u)=U_{max}F(\mathbf u)$ with $F\le 1$, and the total radiated power is $P_{rad}=\int U\,d\Omega=U_{max}\Omega$, so $U_{max}=P_{rad}/\Omega$. "
               r"Step 3. The directivity is the peak intensity divided by the average intensity $P_{rad}/4\pi$, $D=4\pi U_{max}/P_{rad}=4\pi/\Omega$. "
               r"Step 4. The gain refers to the INPUT power: $G_t=4\pi U_{max}/P_t=\eta D$. "
               r"Step 5. The EIRP is $4\pi U_{max}=G_tP_t$. A higher $D$ concentrates the same radiated power in a smaller solid angle; it never increases $P_{rad}$. "
               r"Step 6. Check: integrating $U=\mathrm{EIRP}\,F/4\pi$ over the sphere returns $G_tP_t\,\Omega/4\pi=\eta P_t$ when $D=4\pi/\Omega$. "
               r"Step 7. A matched feed line of loss $L_{line}=10^{L_{dB}/10}$ between the amplifier and the antenna passes $P_t=P_{PA}/L_{line}$ of the amplifier output $P_{PA}=G_pP_{in}$ and heats $P_{PA}-P_t$; since $P_t=(G_p/L_{line})P_{in}$, amplifier and line are ONE equivalent amplifier of $G_{PA}-L_{dB}$ dB (how the engine evaluates it: nothing new is modelled). "
               r"Step 8. Energy balance: $P_{PA}=P_{rad}+(P_{PA}-P_t)+(1-\eta)P_t$, and the EIRP is $G_tG_pP_{in}/L_{line}$: every echo power falls by $L_{dB}$, frequencies, delays and phases do not change."),
    Derivation("The pattern of a uniform aperture is a Fourier transform",
               r"Step 1. In the far field the field in the direction with direction cosine $u$ is the sum of the contributions of the aperture, each with the extra path phase $2\pi y u/\lambda$. "
               r"Step 2. For a uniform line aperture of length $a$ the normalised sum is $E(u)=\frac1a\int_{-a/2}^{a/2}e^{j2\pi yu/\lambda}\,dy=\frac{\sin(\pi a u/\lambda)}{\pi a u/\lambda}=\mathrm{sinc}(au/\lambda)$. "
               r"Step 3. The power pattern is $|E|^2=\mathrm{sinc}^2(au/\lambda)$; a separable $a\times b$ aperture multiplies the two factors, which gives the table of equations. "
               r"Step 4. The first null is at $u=\lambda/a$ (the sinc argument reaches 1), so a larger aperture gives a narrower beam. "
               r"Step 5. The circular aperture integrates over a disc and gives $[2J_1(v)/v]^2$ instead. Both results are scalar theory for the far field, with no obliquity factor and no phase pattern."),
    Derivation("Half-power width and first side lobe of the two idealised patterns",
               r"Step 1. The half-power points satisfy $\mathrm{sinc}^2(x)=1/2$; numerically $x=0.442946$. "
               r"Step 2. With $x=a\sin\theta/\lambda$ the full width is $2\arcsin(0.442946\,\lambda/a)\approx0.886\,\lambda/a$ for a large aperture. "
               r"Step 3. The side lobes of $\mathrm{sinc}$ peak where the derivative of $\sin x/x$ vanishes: $\tan x=x$, first root $x_1=4.4934$, and the level there is $20\log_{10}|\sin x_1/x_1|=-13.26$ dB. "
               r"Step 4. For the circular pattern the half-power condition $2J_1(v)/v=1/\sqrt2$ gives $v=1.61634$, so $\sin\theta=0.514497\,\lambda/d$ and the full width is about $1.029\,\lambda/d$. "
               r"Step 5. Its first side lobe is at the zero of $J_2$, $v_1=5.1356$, with level $-17.57$ dB. "
               r"Step 6. A side lobe is visible only if $\sin\theta=x\lambda/(\pi a)<1$; for a small aperture (a few wavelengths) it does not exist in real space."),
    Derivation("Polarization loss as an overlap of two polarization vectors",
               r"Step 1. Describe the incident wave by a unit Jones vector $\mathbf w$ and the receive antenna by the unit vector $\mathbf a$ of the wave it would radiate. "
               r"Step 2. The open-circuit voltage is proportional to the overlap $\langle\mathbf a,\mathbf w\rangle=\mathbf w\cdot\mathbf a^{*}$, so the accepted power is $\mathrm{PLF}=|\langle\mathbf a,\mathbf w\rangle|^2\in[0,1]$. "
               r"Step 3. For two linear states tilted by $\psi$, $\mathbf w=(1,0)$, $\mathbf a=(\cos\psi,\sin\psi)$ and $\mathrm{PLF}=\cos^2\psi$. "
               r"Step 4. For a circular state $(1,\pm j)/\sqrt2$ against a linear one the overlap has modulus $1/\sqrt2$, so $\mathrm{PLF}=1/2$ (-3 dB). "
               r"Step 5. The lab applies ONE polarization loss factor: either the scalar of the receiver block ('scalar' model) or the factor DERIVED from the two states ('states' model, which replaces the scalar); it reaches the engine once, as a factor of the effective reflection $\Gamma_{eff}=\Gamma\sqrt{f_tf_r\,\mathrm{PLF}}$, and is never applied a second time to the target's own reflection factor $\Gamma$ (no double counting). "
               r"Step 6. With states, the odd-bounce target returns $\mathbf w=\overline{\mathbf p_t}$: for a circular $\mathbf p_t=(1,-j)/\sqrt2$ the echo has the opposite sense, so $\mathrm{PLF}=|\mathbf p_t^{\mathsf T}\mathbf a_r|^2$ is 0 for the same sense on both antennas and 1 for opposite senses."),
)

_S2_UNITS = (
    UnitRow("G_{PA}", "power gain of the transmit amplifier (negative = loss)", "dB"),
    UnitRow("\\theta", "constant insertion phase of the amplifier", "rad"),
    UnitRow("R_{load}", "reference impedance at input, output and antenna terminals (matched)", "ohm"),
    UnitRow("A_{in}", "peak amplitude of the generator signal at the amplifier input (not RMS)", "V"),
    UnitRow("D", "directivity of the transmit antenna (0 dBi is isotropic)", "dBi"),
    UnitRow("\\eta", "radiation efficiency of the antenna, 0 < eta <= 1", "1"),
    UnitRow("a", "width of the rectangular aperture (azimuth direction)", "m"),
    UnitRow("b", "height of the rectangular aperture (elevation direction)", "m"),
    UnitRow("d", "diameter of the circular aperture", "m"),
    UnitRow("g", "voltage gain of the equivalent amplifier 10^((G_PA - L_dB)/20) (derived; 10^(G_PA/20) without a feed line)", "1"),
    UnitRow("G_p", "amplifier power gain as a ratio 10^(G_PA/10) (derived; = g^2 without a feed line, g^2 = G_p / L_line with one)", "1"),
    UnitRow("A_{out}", "peak amplitude at the antenna terminals g A_in (derived)", "V"),
    UnitRow("P_{in}, P_t", "carrier power at the input and at the antenna terminals (derived)", "W"),
    UnitRow("P_{rad}, P_{loss}", "radiated and dissipated power (derived)", "W"),
    UnitRow("G_t", "transmit-antenna power gain eta D (derived)", "dBi"),
    UnitRow("\\mathrm{EIRP}", "equivalent isotropically radiated power G_t P_t (derived)", "W"),
    UnitRow("U_{max}", "peak radiation intensity EIRP/(4 pi) (derived)", "W/sr"),
    UnitRow("F", "normalised power pattern, 1 at the boresight (derived)", "1"),
    UnitRow("\\lambda", "wavelength of the pattern, c / f_min (derived)", "m"),
    UnitRow("L_{dB}", "loss of the feed line between the amplifier and the antenna (0 = no line)", "dB"),
    UnitRow("\\psi_{b}", "azimuth of the transmit boresight in the radar frame (0 = along +x)", "deg"),
    UnitRow("\\epsilon_{b}", "elevation of the transmit boresight in the radar frame", "deg"),
    UnitRow("\\alpha_t", "angle of a linear transmit polarization ('states' model)", "deg"),
    UnitRow("P_{PA}, P_{line}", "power at the amplifier output and heat of the feed line (derived)", "W"),
    UnitRow("\\mathrm{PLF}", "polarization loss factor of the link, 0 ... 1 (derived for 'states', the scalar of scope 5 for 'scalar')", "1"),
)
S2_SYMBOL_FIELDS = MappingProxyType({
    "G_{PA}": "tx.gain_db", "\\theta": "tx.phase_rad", "R_{load}": "tx.r_load_ohm", "A_{in}": "tx.a_in_v", "D": "tx.antenna_directivity_dbi", "\\eta": "tx.antenna_efficiency",
    "a": "tx.pattern_width_m", "b": "tx.pattern_height_m", "d": "tx.pattern_diameter_m", "L_{dB}": "tx.line_loss_db", "\\psi_{b}": "tx.boresight_azimuth_deg",
    "\\epsilon_{b}": "tx.boresight_elevation_deg", "\\alpha_t": "rx.pol_tx_angle_deg"})

# K1 (researcher decision G-02, 2026-12-01): why a transmit aperture pattern is refused on the educationally scaled scene (lab_core L-PATTERN-APERTURE / L-PATTERN-FARFIELD).
# Numbers (scaled reference sweep 1 ... 5 kHz, c = 1000 m/s): lambda(f0) = 1 m; R_ff = max(2 d^2 / lambda(f_hi), 10 lambda(f_hi)) with lambda(f_hi) ~ 0.2 m gives ~10 m for d = 1 m
# and ~40 m for d = 2 m; checked in tests/test_lab_k1_scaled_tx_aperture.py.
_K1_SCALED_PATTERN_NOTE = (
    "On the educationally scaled scene (c = 1000 m/s, carrier of a few kHz) the wavelength is about 1 m, so an aperture is admissible only from about 1 m upwards, and the "
    "far field of such an aperture starts far beyond the scaled targets (on the scaled reference sweep about 10 m for a 1 m aperture and about 40 m for 2 m, against targets near "
    "1 m). The pattern is a far-field (Fraunhofer) result, so the laboratory REFUSES a transmit pattern there by name instead of applying it in the near field: below one "
    "wavelength because of the aperture (L-PATTERN-APERTURE), otherwise because a target is closer than the far-field distance (L-PATTERN-FARFIELD). To study a valid pattern, use "
    "the laboratory-class scene with the targets beyond its far-field distance, or move every scaled target beyond the distance the refusal states.")

# K1 fix K1-R02: the far-field condition of scopes 2 and 3. Laboratory-class scene: the conventional R_min > 2 d^2 / lambda(f0) (unchanged, strict). Scaled scene: the closed form
# of the refusal L-PATTERN-FARFIELD and of V4-FARFIELD (lab_core.pattern_farfield_distance_m), with the engine's inclusive boundary (antenna_pattern.far_field_indicator: R >= R_ff),
# so 'satisfied' is shown exactly when the refusal is absent (tests/test_lab_k1_fixpass.py).
_FAR_FIELD_LATEX = (r"R_{min}>R_{ff}=\frac{2d^2}{\lambda}\quad\text{(scaled scene: }R_{min}\ge R_{ff}=\max\!\Big(\frac{2d^2}{\lambda(f_{hi})},\,10\,\lambda(f_{hi})\Big)"
                    r",\ f_{hi}=f_{max}\frac{c+v_{pk}}{c-v_{pk}}\text{)}")
_FAR_FIELD_EXPR = "R_far_margin > 1 or (ff_engine_rule and R_far_margin >= 1)"
_R_FF_DERIVED_LATEX = r"2d^2/\lambda\ \text{(scaled scene: }\max(2d^2/\lambda(f_{hi}),\,10\,\lambda(f_{hi}))\text{)}"
_FAR_FIELD_SCALED_RULE = (
    "On the educationally scaled scene the condition uses the far-field distance of the engine indicator and of the refusal L-PATTERN-FARFIELD: "
    "R_ff = max(2 d^2 / lambda(f_hi), 10 lambda(f_hi)) at the highest frequency of the sweep including the Doppler factor of the fastest target (N_LAMBDA = 10 is a PROJECT "
    "CONVENTION), R_min the smallest range of the targets over their motion; it is satisfied exactly when the transmit pattern is not refused for the far field.")

_S2_CONDITIONS = (
    ValidityCondition("pattern_aperture", "Aperture of at least one wavelength", r"a,\,b,\,d\ \ge\ \lambda=\frac{c}{f_{min}}",
                      ("tx.pattern", "tx.pattern_width_m", "tx.pattern_height_m", "tx.pattern_diameter_m", "generator.f0_hz"), ("aperture_min_over_lam",), "aperture_min_over_lam >= 1",
                      "The scalar uniform-aperture idealisation is not supported below one wavelength (project convention, judged at the lowest frequency of the sweep).",
                      "the engine REFUSES the pattern (parameter width_m, height_m or diameter_m); enlarge the aperture or raise the carrier.", kind="HARD",
                      value_expr="aperture_min_over_lam", value_unit="wavelengths", applies_when="pattern_on", source="antenna_pattern.MIN_APERTURE_WAVELENGTHS"),
    ValidityCondition("pattern_direction", "Targets in the front half-space of the pattern", r"u_{A,x}=\big(R^{\mathsf T}\mathbf u\big)_x\ \ge 0\quad(\text{boresight }0/0:\ u_x=\cos\epsilon\cos\psi)",
                      ("tx.pattern", "targets[*].azimuth_deg", "targets[*].elevation_deg", "tx.boresight_azimuth_deg", "tx.boresight_elevation_deg"), ("min_ux",), "min_ux >= -1e-12",
                      "The idealised patterns radiate into the front half-space of the ANTENNA only (judged in the antenna frame, u_A = R^T u, R the boresight rotation; the radar frame when the boresight is 0 / 0).",
                      "the engine REFUSES the scene (parameter direction): a target behind the antenna has no pattern value.",
                      kind="HARD", value_expr="min_ux", value_unit="", applies_when="pattern_on", source="antenna_pattern.AntennaPattern.power_pattern / PlacedAntenna"),
    ValidityCondition("boresight_release", "Rotated transmit boresight available", r"(\psi_b,\epsilon_b)=(0,0)\ \ \text{or rotation released}",
                      ("tx.boresight_azimuth_deg", "tx.boresight_elevation_deg", "tx.pattern"), ("boresight_rotated", "rotation_released"), "rotation_released or not boresight_rotated",
                      "The engine supports a rotated boresight (PlacedAntenna with an Orientation); the laboratory released it on 2026-11-30 (C3) once every display that judges a direction "
                      "(the scope-2 / 3 plots and tables, the scope-4 / 5 validity rows) was verified rotation-aware. The condition fails only if the release switch "
                      "lab_core.BORESIGHT_ROTATION_RELEASED is turned off again (a rollback).",
                      "the release switch is off (a rollback): the configuration is REFUSED by name (L-BORESIGHT-ROTATION-PENDING, parameter orientation); set the boresight to 0 / 0 and "
                      "express the orientation by the target angles.",
                      kind="HARD", applies_when="pattern_on", source="lab_core L-BORESIGHT-ROTATION-PENDING"),
    ValidityCondition("eirp_consistent", "EIRP agrees with the power chain", r"\Big|\mathrm{EIRP}-G_t\frac{G_pP_{in}}{L_{line}}\Big|\le\epsilon_{rel}\,\mathrm{EIRP}",
                      ("tx.gain_db", "tx.line_loss_db", "tx.a_in_v", "tx.r_load_ohm", "tx.antenna_directivity_dbi", "tx.antenna_efficiency"), ("eirp_rel_residual", "eirp_tol"),
                      "eirp_rel_residual <= eirp_tol",
                      "The EIRP of the engine (equivalent amplifier G_PA - L_dB, then eta D P_t) equals the EIRP composed along the physical path A_in -> P_in -> G_PA -> P_PA -> 1/L_line -> P_t -> G_t "
                      "to within the DERIVED rounding bound of the two routes (a few parts in 10^15).",
                      "the displayed power rows are not one consistent budget (an internal inconsistency of the laboratory, never expected); no power number of this scope is supported.",
                      kind="MODEL", value_expr="eirp_rel_residual", value_unit="relative", source="tx_chain.PowerBudget (DERIVED rounding bound)"),
    ValidityCondition("far_field", "Targets in the far field of the aperture", _FAR_FIELD_LATEX,
                      ("tx.pattern", "tx.pattern_width_m", "tx.pattern_diameter_m", "targets[*].range_m"), ("R_far_margin", "ff_engine_rule"), _FAR_FIELD_EXPR,
                      "The pattern is a far-field result; the model has no antenna sizes of its own and the engine cannot check it. " + _FAR_FIELD_SCALED_RULE,
                      "the angular factor is applied outside its validity (the picture of the beam is not the field at that range); the conclusion is not supported. On the "
                      "educationally scaled scene the laboratory refuses such a transmit pattern by name (L-PATTERN-FARFIELD) instead of computing it.", kind="MODEL",
                      value_expr="R_far_margin", value_unit="x R_ff", applies_when="pattern_on", source="radar_equation.far_field_distance"),
    ValidityCondition("directivity_consistent", "Declared directivity agrees with the pattern", r"\big|D_{declared}-D_{pattern}\big|\le 1\ \mathrm{dB}",
                      ("tx.antenna_directivity_dbi", "tx.pattern", "tx.pattern_width_m"), ("D_dbi", "D_pattern_dbi"), "abs(D_dbi - D_pattern_dbi) <= 1.0",
                      "The declared directivity (a peak value) and the pattern (an angular shape) are independent inputs; the pattern's own D = 4 pi / Omega is shown for comparison.",
                      "the gain applied at the boresight and the beam drawn are not those of one physical aperture (the lab keeps them separate; the 1 dB threshold is a POLICY, not a bound).", kind="ADVISORY",
                      value_expr="D_dbi - D_pattern_dbi", value_unit="dB", applies_when="pattern_on and chain_declared", source="antenna_pattern.AntennaPattern.directivity (policy threshold)"),
    ValidityCondition("narrowband_pattern", "Pattern valid over the whole sweep", r"\frac{f_{max}-f_{min}}{f_c}\le 0.1",
                      ("generator.bandwidth_hz", "generator.f0_hz", "tx.pattern"), ("frac_bw",), "frac_bw <= 0.1",
                      "The pattern is evaluated at ONE wavelength (lowest frequency of the sweep); the beamwidth scales as lambda, so over a fractional bandwidth b it changes by about the same fraction.",
                      "the angular factor is an approximation across the sweep (a POLICY threshold of 10 percent, EMPIRICAL, not a bound).", kind="ADVISORY",
                      value_expr="frac_bw", value_unit="", applies_when="pattern_on", source="POLICY"),
    _S1_CONDITIONS[1],
)

_S2_DERIVED = (
    DerivedSpec("a_in", "amplitude at the amplifier input", "A_{in}", "V", r"A_{in}", "A_in", "tx_chain.PowerBudget.A_in"),
    DerivedSpec("a_out", "amplitude at the antenna terminals", "A_{out}", "V", r"A_{out}=gA_{in}", "A_out", "tx_chain.PowerBudget.A_out"),
    DerivedSpec("p_in", "input carrier power", "P_{in}", "W", r"A_{in}^2/(2R_{load})", "P_in", "tx_chain.PowerBudget.P_in"),
    DerivedSpec("p_pa_out", "power at the amplifier output", "P_{PA}", "W", r"G_pP_{in}", "P_PA", "tx_chain.PowerBudget.P_t"),
    DerivedSpec("line_loss_db", "feed-line loss", "L_{dB}", "dB", r"10\log_{10}L_{line}", "L_line_db", "transmitter.TxConfig.gain_db"),
    DerivedSpec("p_line_loss", "power dissipated in the feed line", "P_{line}", "W", r"P_{PA}-P_t", "P_line", "tx_chain.PowerBudget.P_t"),
    DerivedSpec("p_t", "transmitted power at the antenna terminals", "P_t", "W", r"G_pP_{in}/L_{line}", "P_t", "tx_chain.PowerBudget.P_t"),
    DerivedSpec("p_t_dbm", "transmitted power in dBm", "P_t", "dBm", r"10\log_{10}(P_t/1\,\mathrm{mW})", "P_t_dbm", "tx_chain.PowerBudget.dbm"),
    DerivedSpec("p_rad", "radiated power", "P_{rad}", "W", r"\eta P_t", "P_rad", "tx_chain.PowerBudget.P_rad"),
    DerivedSpec("p_loss", "power dissipated in the antenna", "P_{loss}", "W", r"(1-\eta)P_t", "P_loss", "tx_chain.PowerBudget.P_loss"),
    DerivedSpec("p_loss_total", "power dissipated in the line and the antenna", "P_{diss}", "W", r"P_{line}+(1-\eta)P_t=P_{PA}-P_{rad}", "P_loss_total", "tx_chain.PowerBudget.P_loss"),
    DerivedSpec("gain_pa_db", "power gain of the equivalent amplifier (amplifier and line)", "G_{PA}-L_{dB}", "dB", r"G_{PA}-L_{dB}", "gain_pa_db", "tx_chain.PowerBudget.gain_pa_db"),
    DerivedSpec("gain_t_dbi", "antenna gain", "G_t", "dBi", r"D+10\log_{10}\eta", "G_t_dbi", "tx_chain.PowerBudget.gain_t_dbi"),
    DerivedSpec("eirp", "EIRP", "\\mathrm{EIRP}", "W", r"G_tP_t", "eirp", "tx_chain.PowerBudget.eirp"),
    DerivedSpec("eirp_dbm", "EIRP in dBm", "\\mathrm{EIRP}", "dBm", r"10\log_{10}(\mathrm{EIRP}/1\,\mathrm{mW})", "eirp_dbm", "tx_chain.PowerBudget.dbm"),
    DerivedSpec("u_max", "peak radiation intensity", "U_{max}", "W/sr", r"\mathrm{EIRP}/4\pi", "U_max", "tx_chain.PowerBudget.eirp"),
    DerivedSpec("d_pattern_dbi", "directivity implied by the pattern", "D_{pattern}", "dBi", r"10\log_{10}(4\pi/\Omega)", "D_pattern_dbi", "antenna_pattern.AntennaPattern.directivity"),
    DerivedSpec("hpbw_az", "half-power beamwidth, azimuth cut", "\\Theta_{az}", "rad", r"\Theta_{3\,dB}", "hpbw_az_rad", "antenna_pattern.AntennaPattern.beamwidth_3db"),
    DerivedSpec("hpbw_el", "half-power beamwidth, elevation cut", "\\Theta_{el}", "rad", r"\Theta_{3\,dB}", "hpbw_el_rad", "antenna_pattern.AntennaPattern.beamwidth_3db"),
    DerivedSpec("r_far_field", "far-field distance of the aperture", "R_{ff}", "m", _R_FF_DERIVED_LATEX, "R_far_field", "radar_equation.far_field_distance"),
    DerivedSpec("plf_link", "polarization loss factor of the link (the one value fed to the echo)", "\\mathrm{PLF}", "1", r"|\mathbf p_t^{\mathsf T}\mathbf a_r|^2\ \text{or the scalar}", "plf_link",
                "lab_chain.effective_plf"),
)

_TARGET_ANGLE_AFFECTS = ("B2", "B3", "B4", "B5", "B6", "B7", "B8", "B9")        # VAL2 fix sci-VAL2-01: B3 carries the TX pattern factor of each echo when tx.pattern is on

# I1 (finding C3-RV-01): the sentences whose truth depends on the laboratory release switch of the rotated boresight (lab_core.BORESIGHT_ROTATION_RELEASED), keyed by the switch value.
# True = the released product (C3, 2026-11-30): the rotation is EVALUATED, nothing is pending. False = a deliberate rollback: the rotation is REFUSED by name (L-BORESIGHT-ROTATION-PENDING,
# lab_core._boresight_display_findings). The module constants hold the True texts; `get_scope_text`, `plot_text` and `control_effect` read the switch at call time.
_BORESIGHT_HERE = ("Azimuth of the transmit boresight in the radar frame (roll fixed at 0; the target angles are radar-frame angles): the pattern factor toward each target becomes F(R^T u), "
                   "the target direction turned into the antenna frame, and the markers of the antenna-frame cuts move to the targets' antenna-frame angles. Active only with a pattern selected.")
_BORESIGHT_EFFECTS = MappingProxyType({
    True: (ControlEffect("tx.boresight_azimuth_deg", _BORESIGHT_HERE,
                         "Each echo power is weighted by the rotated pattern factor (B2 and every echo after it); the direction rows of scopes 4 / 5 judge the front half-space in the rotated "
                         "antenna frame. No delay or frequency change.",
                         _from("B2"), unchanged="delay, Doppler, frequency offset, the signal at the terminals"),
           ControlEffect("tx.boresight_elevation_deg", "Elevation of the transmit boresight in the radar frame (as the azimuth; roll fixed at 0).", "As the boresight azimuth.", _from("B2"),
                         unchanged="delay, Doppler, frequency offset, the signal at the terminals")),
    False: (ControlEffect("tx.boresight_azimuth_deg", _BORESIGHT_HERE + " The laboratory release switch of the rotated boresight is OFF in this build (lab_core.BORESIGHT_ROTATION_RELEASED "
                          "False, a rollback): a value other than 0 with a pattern selected is REFUSED by name (L-BORESIGHT-ROTATION-PENDING).",
                          "While the release switch is off a rotated boresight blocks B2 and every block after it (refused by name); at 0 / 0 nothing changes. No delay or frequency change.",
                          _from("B2"), unchanged="delay, Doppler, frequency offset, the signal at the terminals"),
            ControlEffect("tx.boresight_elevation_deg", "Elevation of the transmit boresight in the radar frame (as the azimuth; roll fixed at 0). While the release switch is off a value other "
                          "than 0 is REFUSED by name like the azimuth (L-BORESIGHT-ROTATION-PENDING).", "As the boresight azimuth.", _from("B2"),
                          unchanged="delay, Doppler, frequency offset, the signal at the terminals")),
})
_S2_EFFECTS = (
    ControlEffect("tx.chain_declared", "True: the amplifier and the antenna below are declared. False: NO transmit chain; the engine default acts (0 dB, 0 dBi, efficiency 1), only A_in acts and EIRP = A_in^2/(2 R_load) with the default 50 ohm load.",
                  "Every echo is weaker by the missing gains (in the default scene by about 32 dB of EIRP); no frequency, delay or phase changes.", _from("B2"), unchanged="frequency law, delay, Doppler"),
    ControlEffect("tx.gain_db", "Multiplies the voltage by 10^(G/20) and the power (P_t, P_rad, EIRP) by 10^(G/10); the frequency law and the shape of the spectrum are unchanged.",
                  "Every echo amplitude scales with the voltage gain and the echo power with the power gain; the receiver noise does not change, so the signal-to-noise ratio moves by the same number of dB; an excessive value can drive the ADC into clipping (scope 8). Beat frequency, delay and Doppler are unchanged.",
                  _from("B2"), unchanged="f(t), delay, Doppler, beat frequency"),
    ControlEffect("tx.phase_rad", "Adds a constant phase to the transmitted wave: a CW or narrow-band carrier is advanced by theta/(2 pi f) (for a sweep the equivalent time advance varies with f(t); the phase advance theta is the constant). The frequency law and the magnitude spectrum are unchanged.",
                  "Every echo carries the same constant. Whether it reaches the beat phase depends on the reference of the mixer (scope 6).", _from("B2"), unchanged="f(t), magnitude spectrum, amplitudes"),
    ControlEffect("tx.r_load_ohm", "The reference impedance of the power convention P = A^2/(2 R): for a given VOLTAGE the powers scale as 1/R_load. The transmitted voltage is unchanged.",
                  "The echo power density follows the EIRP and therefore scales with 1/R_load, and its wave amplitude sqrt(2Q) with R_load^(-1/2); the receiver block has its own reference impedance, so keep the two consistent when comparing powers.", _from("B2"),
                  unchanged="the transmitted voltage, f(t)"),
    ControlEffect("tx.a_in_v", "The generator amplitude at the amplifier input: the voltages scale by the same factor, the powers by its square (+20 log10 A dB).",
                  "Every echo amplitude scales linearly, so the signal-to-noise ratio and the ADC level move; no frequency, delay or phase changes.", _from("B2"), unchanged="f(t), phase, shape of the spectrum"),
    ControlEffect("tx.antenna_directivity_dbi", "The peak gain G_t = eta D and the EIRP change by the same number of dB; the radiated power does not (a higher directivity only concentrates it).",
                  "The echo power density at every target changes by the same number of dB (combined with the pattern factor if a pattern is selected).", _from("B2"), unchanged="P_rad, the signal at the terminals"),
    ControlEffect("tx.antenna_efficiency", "Changes P_rad = eta P_t, P_loss = (1 - eta) P_t, G_t = eta D and the EIRP; the signal at the terminals is unchanged.",
                  "The echo power scales with eta (a lower efficiency is a lower EIRP).", _from("B2"), unchanged="the signal at the terminals, P_t"),
    ControlEffect("tx.pattern", "'none': the angular factor is 1 in every direction (no angular information; this is NOT an isotropic antenna). Rectangular or circular aperture: the idealised far-field pattern, with no phase, is applied to every target. "
                  + _K1_SCALED_PATTERN_NOTE,
                  "Each target's echo power is multiplied by the pattern value in its direction; the angles of the targets (scope 4) now matter.", _from("B2"), unchanged="the signal at the terminals"),
    ControlEffect("tx.pattern_width_m", "Aperture width (azimuth cut): the azimuth beamwidth scales as lambda/width and the side lobes move; a width below one wavelength is REFUSED.",
                  "A target off the boresight sees a different pattern value, so its echo changes; the declared directivity does NOT follow (it is an independent input).", _from("B2"), unchanged="the declared gain, the signal at the terminals"),
    ControlEffect("tx.pattern_height_m", "Aperture height (elevation cut): the elevation beamwidth scales as lambda/height; below one wavelength it is REFUSED.",
                  "As for the width, in elevation.", _from("B2"), unchanged="the declared gain, the signal at the terminals"),
    ControlEffect("tx.pattern_diameter_m", "Aperture diameter of the circular pattern: both cuts have the beamwidth about 1.029 lambda/d; below one wavelength it is REFUSED.",
                  "A target off the boresight sees a different pattern value, so its echo changes.", _from("B2"), unchanged="the declared gain, the signal at the terminals"),
    ControlEffect("tx.line_loss_db", "Loss L of a matched feed line between the amplifier and the antenna: P_t at the antenna terminals = P_PA / 10^(L/10), the line heats P_PA - P_t; the engine evaluates the "
                  "line and the amplifier as ONE equivalent amplifier of gain G_PA - L. The voltage after the line, P_t, P_rad and the EIRP fall by L dB (in power); the frequency law is unchanged.",
                  "Every echo power falls by L dB (amplitude by 10^(-L/20)); delay, Doppler and beat frequency are unchanged. Acts only with a declared transmit chain.", _from("B2"),
                  unchanged="f(t), delay, Doppler, beat frequency, P_PA"),
    _BORESIGHT_EFFECTS[True][0],
    _BORESIGHT_EFFECTS[True][1],
    ControlEffect("rx.polarization_model", "Where the ONE polarization loss factor of the link comes from: 'scalar' = rx.pol_factor of scope 5; 'states' = DERIVED from the transmit state (here) and the receive "
                  "state (scope 5) with an odd-bounce target (polarization.monostatic_link). The derived factor REPLACES the scalar (never both). The table of this scope shows the resulting PLF.",
                  "Every echo power is multiplied by the PLF (amplitude by its square root) from scope 4 on; no delay or frequency changes. The field belongs to the receiver block (shared with scope 5).",
                  _from("B4"), unchanged="the transmitted signal, P_t, EIRP, delay, Doppler"),
    ControlEffect("rx.pol_tx_state", "Polarization state radiated by the transmit antenna ('states' model): linear (see the angle), RHC or LHC (IEEE sense). After the odd-bounce reflection a circular "
                  "state comes back with the OPPOSITE sense: the same sense on the receive antenna gives PLF = 0 (no echo: REFUSED by the zero-echo rule of scope 5), opposite senses PLF = 1, "
                  "circular against linear 1/2.", "Every echo power scales with the derived PLF from scope 4 on.", _from("B4"), unchanged="the transmitted signal, P_t, EIRP, delay, Doppler"),
    ControlEffect("rx.pol_tx_angle_deg", "Angle of a linear transmit polarization from x_t toward y_t ('states' model, linear state): against a linear receive state at angle a_r the PLF is "
                  "cos^2(alpha_t - a_r).", "Every echo power scales with that PLF from scope 4 on.", _from("B4"), unchanged="the transmitted signal, P_t, EIRP, delay, Doppler"),
    ControlEffect("targets[*].azimuth_deg", "Orientation of the target in the radar frame (the transmit boresight is along +x unless rotated): which point of the azimuth cut the target occupies. No effect while the pattern is 'none'.",
                  "The echo power of that target is weighted by the pattern value (scope 3 shows the amplitude of each echo with the TX factor; scope 4 and later also the receive pattern and polarization factor of scope 5). The propagation delay does not depend on the angle.", _TARGET_ANGLE_AFFECTS,
                  unchanged="delay, Doppler, frequency offset"),
    ControlEffect("targets[*].elevation_deg", "As the azimuth, for the elevation cut.", "As the azimuth.", _TARGET_ANGLE_AFFECTS, unchanged="delay, Doppler, frequency offset"),
)

_S2_EXPERIMENTS = (
    Experiment("gain_plus_6db", "Raise the amplifier gain by 6 dB", "lab_class_example", (("tx.gain_db", 19.0),),
               "The two signals and the power table.", "The voltage at the terminals is 1.995 times larger (6 dB is a factor 1.995 in voltage), P_t and the EIRP are 3.98 times larger; the two spectra stay parallel with an offset of 19 dB; the frequency law is identical."),
    Experiment("efficiency_half", "Halve the antenna efficiency", "lab_class_example", (("tx.antenna_efficiency", 0.4),),
               "The power table and the pattern plot.", "The signal at the terminals and P_t do not move; P_rad and the EIRP halve (-3.01 dB); the dissipated power grows from 20 percent to 60 percent of P_t."),
    Experiment("rect_aperture", "A rectangular aperture, wider than tall", "lab_class_example", (("tx.pattern", "rectangular_aperture"), ("tx.pattern_width_m", 0.44), ("targets[t1].range_m", 3.0)),
               "The azimuth and elevation cuts.", "The azimuth cut (0.44 m) is half as wide as the elevation cut (0.22 m): half-power widths about 16 and 33 degrees at the 2.1475 GHz of the example; the first side lobe is -13.3 dB. The target is placed at 3 m, beyond the far-field distance 2 d^2/lambda = 2.8 m of the 0.44 m aperture, so the angular factor is used inside its domain. The chip 'pattern valid over the whole sweep' stays flagged: the pattern is evaluated at the lowest frequency and the 23 percent fractional bandwidth moves the beamwidth, so the widths are those of the idealised pattern at 2.1475 GHz."),
    Experiment("circular_off_boresight", "A circular aperture and a target off the boresight", "lab_class_example",
               (("tx.pattern", "circular_aperture"), ("tx.pattern_diameter_m", 0.44), ("targets[t1].azimuth_deg", 10.0), ("targets[t1].range_m", 3.0)),
               "The target marker on the pattern and the EIRP towards the target.", "The half-power direction of this aperture is 9.4 degrees, so a target at 10 degrees sees a pattern value of about -3.4 dB: its echo power falls by that amount. The target is at 3 m, beyond the far-field distance 2.8 m of the 0.44 m aperture; at the default 1.5 m it would be inside it and the number would be outside the model's domain (the chip 'targets in the far field' would be NOT_SATISFIED). The sweep-validity chip stays flagged as in the rectangular case."),
    Experiment("no_chain", "Remove the transmit chain", "lab_class_example", (("tx.chain_declared", False),),
               "The derived power table.", "Only A_in acts: P_in = P_t = EIRP = 0.9 mW (-0.46 dBm) instead of 1.44 W, a drop of about 32 dB; the two signals coincide and the pattern shows a gain of 0 dBi."),
    Experiment("line_loss_3db", "Insert a 3 dB feed line between the amplifier and the antenna", "lab_class_example", (("tx.line_loss_db", 3.0),),
               "The power table, the 'after TX' signal and the EIRP check of the validity panel.",
               "P_PA stays 17.96 mW; P_t at the antenna falls to 9.00 mW (3 dB is a factor 1.995) and the line heats the other 8.96 mW; P_rad, the EIRP (0.72 W instead of 1.44 W) and the 'after TX' "
               "amplitude (x 0.708) follow; the dissipated total is line + antenna = P_PA - P_rad; the EIRP check stays satisfied; f(t) and the spectrum shape do not move."),
    Experiment("circular_link", "Circular polarization on both antennas, opposite senses", "lab_class_example",
               (("rx.polarization_model", "states"), ("rx.pol_tx_state", "RHC"), ("rx.pol_rx_state", "LHC")),
               "The polarization rows of the derived table (PLF of the link).",
               "PLF = 1 (0 dB): the odd-bounce target reverses the sense, so an LHC receive antenna accepts the whole RHC transmission; with the SAME sense (RHC / RHC) the PLF is 0 and scope 5 "
               "REFUSES the configuration by name (zero echo); a linear receive state accepts 1/2 (-3.01 dB). The transmitted signal and the EIRP do not move: the factor acts on the echo from scope 4 on."),
)

_S2_PLOTS = (
    PlotText(
        S2_PLOT_SIGNALS, "Signal before and after the transmitter",
        question=("What does the transmit chain do to the waveform: its amplitude, its phase and its frequency law? What does it leave untouched?",),
        axes_units=("x: time inside the generator view window, in seconds (the window is shared with scope 1).",
                    "y: volts. Before: the generator signal at the amplifier input (peak amplitude A_in). After: the signal at the antenna terminals, i.e. after the amplifier AND the feed line (peak amplitude g A_in with g = 10^((G_PA - L_dB)/20)). RF representation: the real voltage; envelope or baseband: the real and imaginary parts of the complex envelope about the stated f_c."),
        amplitude_color="The ratio of the two amplitudes is the voltage gain of the equivalent amplifier g = 10^((G_PA - L_dB)/20) (10^(G_PA/20) without a feed line), read exactly with the cursor. A constant phase theta is a rotation of the envelope; for a CW or narrow-band signal it is a time advance theta/(2 pi f) of the RF cycles, for a sweep that equivalent advance depends on f(t) while the phase advance theta stays constant. One colour per trace.",
        method=("tx_chain.TransmitChain (Transmitter and gain-only antenna): s = g A_in cos(phi_gen + theta). The 'before' trace is the same generator through a 0 dB, 0 rad stage. The model is linear, memoryless and has a constant gain, no noise, no delay and matched terminals.",
                "A feed-line loss L_dB is evaluated as ONE equivalent amplifier of gain G_PA - L_dB (the accepted transmitter has no line parameter): the trace is the voltage AFTER the line; the amplifier-output power P_PA and the heat of the line are rows of the derived table.",
                "The antenna adds nothing at the terminals: its directivity and efficiency act on the radiated power, not on this voltage."),
        patterns=("Two traces with the same period (the frequency law is unchanged), the second larger by the factor g and shifted by the constant phase.",
                  "A negative gain in dB shrinks the signal; zero gain and zero phase make the traces coincide. With the transmit chain removed the two coincide."),
        artifacts=("The model has no compression point: an extreme gain simply draws a larger sinusoid, a real amplifier would saturate.",
                   "On a common axis the smaller trace can vanish when g is very large or very small; use the cursor readout, the ratio is exact.",
                   "The instantaneous power of this signal oscillates between 0 and twice the cycle average P_t; only the cycle average is the transmitted power."),
        conclusions=("Valid: the voltage ratio, the constant phase, P_t = A_out^2/(2 R_load) at the antenna terminals, the power lost in a matched feed line, the unchanged frequency law.",
                     "Unsupported: gain flatness across the sweep, compression, AM-PM conversion, harmonics, added noise or phase noise, output mismatch, a frequency-dependent or mismatched line; the limits of a real amplifier and cable are UNKNOWN.")),
    PlotText(
        S2_PLOT_SPECTRA, "Spectra before and after the transmitter",
        question=("Does the transmitter change the frequency content of the signal, or only its level? Where would a nonlinearity show up?",),
        axes_units=("x: frequency in hertz: absolute RF frequency for the RF representation, the offset f - f_c for envelope or baseband.",
                    "y: amplitude spectrum in dB relative to 1 V (20 log10 |X|), the same frequency grid and window for both curves."),
        amplitude_color="The two curves are parallel; their vertical distance is the gain of the equivalent amplifier G_PA - L_dB (the amplifier gain minus the feed-line loss) at every frequency, including the skirts and the numerical floor. One colour per curve.",
        method=("wave_spectrum.signal_spectrum applied, through the project's generator stage, to the same sampled record before and after the Stage 2 transmit chain; both have the window and the resolution 1/T_obs of scope 1. Because the block is linear and memoryless, |X_after| = g |X_before| exactly; a constant insertion phase does not change a magnitude spectrum.",),
        patterns=("A rigid vertical shift of the whole spectrum by G_PA - L_dB dB (G_PA without a feed line): no new frequency, no change of the occupied band.",
                  "With a nonlinear amplifier one would see new lines (harmonics, intermodulation) and spectral regrowth; none of that exists here, so the absence of them is a property of the MODEL, not of an amplifier."),
        artifacts=("The same leakage of the window and the same picket-fence effect appear in both curves.",
                   "Very low levels are rounding of the FFT scaled by the gain; they are not signal.",
                   "The x axis follows the generator view: if the window is a snapshot of the sweep (scope 1), so are these spectra."),
        conclusions=("Valid: linear scaling by the gain, unchanged band, unchanged shape, level in dB.",
                     "Unsupported: harmonic or spurious content of a real amplifier, noise floor, spectral masks and regulatory compliance, any statement at frequencies not contained in the window.")),
    PlotText(
        S2_PLOT_PATTERN, "Antenna radiation pattern (idealised, checked against closed forms; not a hardware model)",
        question=("How is the radiated power distributed in angle, which part of the pattern does each target sit on, and where does the idealised pattern stop being valid?",),
        axes_units=("x: angle off the boresight in degrees, from -90 to +90 (front half-space), for the azimuth cut (elevation 0) and the elevation cut (azimuth 0), both in the ANTENNA frame (the frame of the boresight).",
                    "y: normalised power pattern F in dB (0 dB at the peak) or the directional gain G = eta D F in dBi; markers show the direction of every enabled target at its ANTENNA-frame angles (its own azimuth / elevation while the boresight is 0 / 0)."),
        amplitude_color="0 dB is the peak; minus 3 dB is the half-power point; the nulls go to minus infinity and are drawn as gaps. A pattern 'none' is a flat 0 dB line: factor 1 in every direction, which means no angular information, not an isotropic antenna.",
        method=("antenna_pattern.RectangularAperturePattern or CircularAperturePattern.power_pattern: F = [sinc(a u_y/lambda) sinc(b u_z/lambda)]^2 or [2 J1(v)/v]^2, uniform illumination, scalar far-field theory, evaluated at the single wavelength lambda = c/f_min. The pattern only supplies the angular factor; the peak gain is the declared directivity of the antenna block.",
                "The directivity that the pattern implies (4 pi over the solid angle) is computed independently and shown for comparison; it is not used by the radar scene.",
                "The factor toward each target is antenna_pattern.PlacedAntenna(pattern, Orientation(boresight)).pattern_factor, the very factor B2 and the echoes use; with a rotated boresight the target direction is first turned into the antenna frame (u_A = R^T u). The polarization rows of the table are polarization.monostatic_link (or the scalar of scope 5): the pattern itself carries no polarization."),
        patterns=("A narrower beam for a larger aperture (half-power width 0.886 lambda/a for the rectangle, 1.029 lambda/d for the circle).",
                  "Rectangle: sinc squared, first side lobe -13.3 dB, different widths in the two cuts when a differs from b. Circle: both cuts identical, first side lobe -17.6 dB, which exists in real space only for d larger than about 1.63 wavelengths.",
                  "A target on a flank sees the echo power reduced by the value of the pattern at its angle."),
        artifacts=("Idealised uniform illumination: real antennas have taper, blockage, back lobes and mutual coupling. No radiation behind the antenna is modelled and the pattern has no phase.",
                   "The curve is sampled on 361 angles, so a very narrow null can look shallower than it is.",
                   "Evaluated at one wavelength: across a wide sweep the true beamwidth varies by the fractional bandwidth.",
                   "The declared directivity and the pattern are independent inputs; they agree only if the declared value is about 4 pi over the pattern's solid angle.",
                   "A rotated boresight is drawn in the antenna frame (released 2026-11-30): the cuts are those of the rotated antenna, the markers the targets' antenna-frame angles. "
                   "Only with the release switch off (a rollback, lab_core.BORESIGHT_ROTATION_RELEASED False) is it REFUSED by name, as in the laboratory while its release is pending "
                   "(L-BORESIGHT-ROTATION-PENDING): the plot then shows the refusal, never an unrotated picture."),
        conclusions=("Valid: the beamwidth and side-lobe scale of an ideal uniform aperture, the angular factor applied to a target in the far field, the dependence on aperture and wavelength.",
                     "Unsupported: the pattern of any real antenna (UNKNOWN; a tabulated pattern exists in the engine but is not offered as a lab control), cross-polarisation, the near field, installation effects; this is not a validated hardware model.")),
)

_S2_REFERENCES = (
    Reference("M. A. Richards", "Fundamentals of Radar Signal Processing, 2nd ed., section 1.3 (far-field pattern of an aperture, eqs. (1.5)-(1.9))", "McGraw-Hill; no printed page numbers", "PDF pp. 45-48",
              "Treats the far-field pattern as the Fourier transform of the aperture illumination; for uniform illumination the pattern is a sinc, whose half-power width is about 0.89 wavelengths over the aperture length."),
    Reference("M. A. Richards", "Fundamentals of Radar Signal Processing, 2nd ed., section 1.3.2 (antenna gain, effective aperture, eqs. (1.10)-(1.12))", "McGraw-Hill", "PDF pp. 48-49",
              "Defines the power gain relative to an isotropic radiator, gives the narrow-beam rule of thumb 26 000 over the product of the two half-power widths in degrees, and links gain to effective aperture."),
    Reference("M. A. Richards", "Fundamentals of Radar Signal Processing, 2nd ed., section 1.4.1 (average power of a sinusoid)", "McGraw-Hill", "PDF pp. 58-59",
              "States that the average power of a real cosine of amplitude A into a unit resistance is A squared over two, the convention used for P = A^2/(2R)."),
    Reference("M. I. Skolnik", "Introduction to Radar Systems, 3rd ed., chapter 9 (uniform line and circular apertures; gain, directivity and efficiency)", "McGraw-Hill", "printed pp. 540-551 (PDF pp. 552-563)",
              "Gives the pattern of a uniform line aperture and of a circular aperture, their first side lobes (about -13 dB and -17.5 dB as printed) and the relation gain = efficiency times directivity."),
    Reference("B. R. Mahafza", "Radar Systems Analysis and Design Using MATLAB, antenna parameters (directivity, gain, effective aperture)", "Chapman and Hall / CRC, 2022", "printed pp. 63-65 (PDF pp. 88-90)",
              "Defines directivity as 4 pi over the beam solid angle, gain as efficiency times directivity and the effective aperture as a fraction of the physical one."),
    Reference("B. R. Mahafza", "Radar Systems Analysis and Design Using MATLAB, polarization (definitions)", "Chapman and Hall / CRC, 2022", "printed pp. 71-73 (PDF pp. 96-98)",
              "Defines linear, circular and elliptical polarization and the right/left circular decomposition; the polarization loss factor used here is derived in the project, it is not printed in the library."),
)

_S2_CORRESPONDENCE = (
    Correspondence("NB-B1", "§1 model, units and assumptions; §3 (Q1) does the transmitter preserve f(t) and phi(t); §4 (Q2) the power convention", ("transmitter.TxConfig", "transmitter.Transmitter", "transmitter.sine_power",
                                                                                                                                                              "transmitter.Transmitter.signal")),
    Correspondence("NB-B1", "§5 (Q3) powers and gains along a chain; §9 (Q7) what an ideal transmit antenna does; §10 (Q8) gain from beamwidths", ("antenna.AntennaConfig", "antenna.TransmitAntenna", "antenna.gain_rule_of_thumb",
                                                                                                                                                         "antenna.directivity_uniform_beam")),
    Correspondence("NB-B1", "§6 (Q4) the complex envelope; §11 (Q9) the whole transmit chain", ("tx_chain.TransmitChain", "tx_chain.PowerBudget", "transmitter.Transmitter.complex_envelope")),
    Correspondence("build_ext/E2 notes", "E2 antenna patterns, orientation, polarization (no notebook section yet)", ("antenna_pattern.RectangularAperturePattern", "antenna_pattern.CircularAperturePattern",
                                                                                                                       "antenna_pattern.AntennaPattern.power_pattern", "antenna_pattern.effective_target_reflection",
                                                                                                                       "polarization.polarization_loss_factor", "radar_equation.far_field_distance",
                                                                                                                       "antenna_pattern.PlacedAntenna", "antenna_pattern.Orientation", "polarization.monostatic_link")),
    Correspondence("build_ext/E1 notes", "the TX window is the generator view window (spectra before and after)", ("wave_spectrum.signal_spectrum", "ext_chain.GeneratorSpec")),
    Correspondence("NB-LAB engine facade", "scope 2 data of the laboratory", ("lab_chain.build_scene", "lab_chain.tx_pattern", "lab_chain.pattern_wavelength_m", "lab_chain.placed_antenna",
                                                                              "lab_chain.effective_plf")),
)

# I1 (C3-RV-01): (interpretation item, limitation) of the boresight orientation for each value of the release switch (see _BORESIGHT_EFFECTS)
_S2_ORIENTATION = MappingProxyType({
    True: ("Orientation: the boresight of the transmit pattern can be turned (azimuth, elevation in the radar frame; roll fixed at 0). The factor toward each target, its marker on the "
           "antenna-frame cuts and the direction rows of scopes 4 / 5 then follow the rotated antenna (each target direction is judged in the antenna frame). The target angles stay "
           "radar-frame angles: they equal the antenna-frame angles only while the boresight is 0 / 0.",
           "The boresight orientation has two angles (azimuth, elevation); the roll is fixed at 0 and the polarization states are set independently of the orientation (one Jones vector "
           "per antenna, see the polarization limitation). A rotation moves only the angular factor of the idealised pattern, evaluated at one wavelength."),
    False: ("Orientation: the boresight of the transmit pattern is a control (azimuth, elevation in the radar frame; roll fixed at 0), but the laboratory release switch of the rotation is "
            "OFF in this build (lab_core.BORESIGHT_ROTATION_RELEASED False, a rollback): a rotated boresight is REFUSED by name (L-BORESIGHT-ROTATION-PENDING). Express the orientation "
            "by the target angles.",
            "While the release switch is off a rotated boresight is REFUSED by name (L-BORESIGHT-ROTATION-PENDING); the orientation of the antenna relative to a target is then "
            "expressed by the target's azimuth and elevation (scope 4)."),
})

_S2_INTERPRETATION = (
    "Modes. In ISOLATED mode the amplifier and the antenna are studied with the canonical standard generator; in INTEGRATED mode they use your generator and every change here is inherited by the echoes and by everything after them.",
    "Change the amplifier gain: amplitude x 10^(G/20), power and EIRP x 10^(G/10); the signal-to-noise ratio of the echoes moves with it; the frequency, delay and Doppler do not.",
    "Change the insertion phase: a constant phase of the whole transmitted wave; nothing else moves.",
    "Change A_in: the same as the gain, referred to the input (it is the generator amplitude of scope 1).",
    "Losses and antenna gain: the model has ONE amplifier stage, one matched feed line and one antenna. The feed-line loss L_dB (control) is evaluated as the equivalent amplifier G_PA - L_dB: P_t is the power at the antenna terminals, P_PA - P_t the heat of the line; the ohmic loss of the antenna is the efficiency; the antenna gain is DERIVED (eta D), there is no separate gain control; mismatch loss is not modelled. The table lists P_PA, L, P_t, D, eta, G_t, P_rad, P_loss (line + antenna) and the EIRP, and the validity panel checks that the EIRP equals G_t G_p P_in / L_line.",
    "Polarization: the model selector says where the ONE polarization loss factor comes from: the scalar of scope 5, or the transmit state chosen here against the receive state of scope 5 (odd-bounce target). It is applied once, as part of the effective reflection from scope 4 on, and never a second time to a target's reflection factor (no double counting); the transmitted signal and the EIRP do not depend on it.",
    _S2_ORIENTATION[True][0],
    "Change the directivity or the efficiency: the EIRP changes by the same number of dB; the radiated power changes only with the efficiency.",
    "Select a pattern and enlarge the aperture: the beam narrows (lambda over the size), the side lobes appear, and targets off the boresight lose power; a target on the boresight is unaffected by the pattern.",
    "Move a target in angle (scope 4 control): only the pattern weight of that target changes; its delay and Doppler do not.",
    "Remove the transmit chain: only A_in acts, the EIRP drops by the missing gains and the signal at the terminals equals the generator signal.",
    "Experiments to try are listed in EXPERIMENTS (gain +6 dB, half efficiency, a wide rectangular aperture, a circular aperture with a target off the boresight, no chain, a 3 dB feed line, a circular link).",
)

_S2_LIMITATIONS = (
    "Linear gain model: constant gain and insertion phase over the whole sweep, no compression, saturation, harmonics, AM-PM, noise, phase noise or memory; the transmit chain has no delay.",
    "One reference impedance with matched terminals; reflections, VSWR and the general relation G = g^2 R_in/R_load are not modelled. The feed line is matched, lossy and frequency independent (its phase is part of theta).",
    "Efficiency and directivity are frequency independent; the pattern is evaluated at one wavelength (the lowest frequency).",
    "Only the idealised uniform-aperture patterns (rectangular, circular) are selectable; they are scalar far-field theory, have no phase and no back radiation and are not validated hardware models. A tabulated pattern needs a declared provenance and is not offered here.",
    _S2_ORIENTATION[True][1],
    "Polarization: one Jones vector per antenna, independent of direction; linear and circular states only (no elliptical state, no cross-polar pattern); an odd-bounce (identity) target is the only scattering offered; the PLF has no phase. The scattering matrix of a real target is UNKNOWN.",
    "Amplifier and antenna values are EXAMPLES, not laboratory specifications (UNKNOWN).",
)

_S2_ASSUMPTIONS = (
    "Ideal, linear, memoryless amplifier with constant voltage gain g and constant insertion phase theta (educational simplification).",
    "One real reference impedance at the amplifier input, output and antenna terminals (matched system): the power ratio is G_p = g^2, and G_PA = 10 log10 G_p in dB.",
    "Power convention: carrier power averaged over carrier cycles, P = A^2/(2R), A the PEAK amplitude.",
    "The antenna accepts all of the terminal power (matched) and radiates eta P_t; D and eta do not depend on frequency.",
    "A feed-line loss is a matched, frequency-independent attenuation between the amplifier and the antenna terminals (equivalent amplifier G_PA - L_dB).",
    "Far field, point source; the pattern is a normalised angular factor with no phase and does not change the waveform; the polarization of the link is ONE power factor (scalar, or derived from two fully polarized states).",
    "The antenna adds no delay and does not change the instantaneous frequency or phase of the transmitted waveform.",
)

SCOPE_2 = _SCOPE_2_RAW = (ScopeText(
    S2_ID, "B2", "Scope 2 - Transmission: amplifier and antenna",
    objective=("Understand what the transmit chain does to the generated signal (a linear gain and a constant phase), how the antenna turns the terminal power into radiated power, EIRP and an angular distribution, "
               "and where the linear gain model stops being a physical statement.",),
    question=("When I change the amplifier gain, the feed-line loss, the directivity, the efficiency, the aperture, the boresight or the polarization, what changes in the signal, in its spectrum and in the power sent toward each target, and what stays the same?",),
    equations=_S2_EQUATIONS, derivations=_S2_DERIVATIONS, units=_S2_UNITS, assumptions=_S2_ASSUMPTIONS,
    validity=tuple(c.sentence() for c in _S2_CONDITIONS), correspondence=_S2_CORRESPONDENCE, interpretation=_S2_INTERPRETATION, limitations=_S2_LIMITATIONS,
    references=_S2_REFERENCES, plots=_S2_PLOTS))
SCOPE_2 = _typeset(_SCOPE_2_RAW)                       # the released product (lab_core.BORESIGHT_ROTATION_RELEASED True)
_SCOPE_2_ROLLBACK = []                                 # built once on demand: the scope-2 text of a rollback (switch off), see `_released_view`


def _swap_orientation(items: tuple, index: int) -> tuple:
    """`items` (the interpretation or limitation tuple) with the released orientation sentence replaced by the rollback one (I1, C3-RV-01)."""
    return tuple(_S2_ORIENTATION[False][index] if s == _S2_ORIENTATION[True][index] else s for s in items)


def _scope2_rollback() -> ScopeText:
    if not _SCOPE_2_ROLLBACK:
        _SCOPE_2_ROLLBACK.append(_typeset(dataclasses.replace(_SCOPE_2_RAW, interpretation=_swap_orientation(_S2_INTERPRETATION, 0),
                                                              limitations=_swap_orientation(_S2_LIMITATIONS, 1))))
    return _SCOPE_2_ROLLBACK[0]

# ====================================================================================================== SCOPE 3 - propagation
S3_ID = "scope3_propagation"
S3_PLOT_SIGNALS, S3_PLOT_POWER, S3_PLOT_FREQ = "b3.signals", "b3.power_distance", "b3.frequencies"

_S3_EQUATIONS = (
    CheckedEquation("Round-trip delay", r"\tau=\frac{2R}{c},\qquad R=\frac{c\,\tau}{2}",
                    "The factor 2 is the round trip (out and back) and is counted ONCE, here; the one-way travel time is R/c.", key="round_trip_delay", expr="2*R/c", variables=("R", "c")),
    CheckedEquation("Range of reflection", r"R=\frac{c\,\tau}{2}", "The range at which the wave was reflected (for a moving target: the range at the reflection instant).", key="range_from_delay",
                    expr="c*tau/2", variables=("c", "tau")),
    CheckedEquation("Retarded time (definition)", r"c\,\big(t-t_r\big)=R(t_r),\qquad \tau(t)=2\,(t-t_r),\qquad t_{tx}=t-\tau(t)",
                    "t is the reception instant, t_r the instant of reflection, t_tx the instant of transmission. EXACT for any trajectory; solved by the engine.", key="retarded_time", status="DEFINITION"),
    CheckedEquation("Delay of a constant-velocity target", r"\tau(t)=\frac{2R(t)}{c+v},\qquad R(t)=R_{ref}+v\,(t-t_{ref}),\ \ v\gt 0\ \text{receding}",
                    "Exact solution of the retarded-time equation for a straight trajectory (|v| < c).", key="delay_constant_velocity", expr="2*(R0 + v*(t - tref))/(c + v)",
                    variables=("R0", "v", "t", "tref", "c")),
    CheckedEquation("Echo of a CW transmitter", r"s_{echo}(t)=|\Gamma|\,A\cos\!\big(2\pi f\,(t-\tau)+\varphi_0+\arg\Gamma\big)",
                    "A lossless delayed replica (no spreading loss: the amplitude of the aperture-plane wave is set by the range equation below, not by this factor).", key="echo_cw_signal",
                    expr="abs(gamma)*A*np.cos(2*pi*f*(t - tau) + phi0 + np.angle(gamma))", variables=("gamma", "A", "f", "t", "tau", "phi0")),
    CheckedEquation("Echo frequency inside a ramp", r"f_{echo}(t)=f_{TX}(t-\tau)=f_0+S\,(t-\tau)\qquad(\text{both instants on the same up-ramp})",
                    "The echo is the transmitted law delayed by tau.", key="echo_frequency_ramp", expr="f0 + (B/Tc)*(t - tau)", variables=("f0", "B", "Tc", "t", "tau"), applies_to=("sawtooth", "triangle")),
    CheckedEquation("Frequency offset of a static echo", r"f_{echo}-f_{TX}=-S\tau=-\frac{2SR}{c}",
                    "Project sign: echo minus transmitted frequency; negative for an up-ramp. It is the quantity that the mixer (scope 6) turns into the beat frequency.", key="offset_ramp",
                    expr="-2*S*R/c", variables=("S", "R", "c"), applies_to=("sawtooth", "triangle")),
    CheckedEquation("Doppler shift (first order)", r"f_D=-\frac{2v}{\lambda}", "v = dR/dt > 0 is RECEDING, so the echo frequency drops; first order in v/c.", key="doppler_first_order",
                    expr="-2*v/lam", variables=("v", "lam")),
    CheckedEquation("Doppler factor and exact Doppler shift", r"\kappa=\frac{c-v}{c+v},\qquad f_D=(\kappa-1)\,f_{TX}(t_{tx})=-\frac{2v}{c+v}\,f_{TX}(t_{tx})",
                    "The echo frequency is kappa times the frequency that was transmitted at t_tx (exact for constant velocity).", key="doppler_exact", expr="-(2*v/(c + v))*f_tx", variables=("v", "c", "f_tx")),
    CheckedEquation("Beat sign convention (first order)", r"f_{echo}-f_{TX}=-S\tau+f_D=-\frac{2SR}{c}-\frac{2v}{\lambda}",
                    "Delay and Doppler add; both are negative for a receding target on an up-ramp.", key="beat_first_order", expr="-2*S*R/c - 2*v/lam", variables=("S", "R", "c", "v", "lam"),
                    applies_to=("sawtooth", "triangle")),
    CheckedEquation("Phase lag of a CW echo", r"L=\varphi_{TX}(t)-\varphi_{echo}(t)=2\pi f\tau=\frac{4\pi R}{\lambda}\qquad(\varphi_{echo}\ \text{carries}\ -4\pi R/\lambda)",
                    "Exact for CW; the echo phase turns by a full cycle for every half wavelength of range.", key="phase_lag_cw", expr="4*pi*R/lam", variables=("R", "lam"), applies_to=("cw",)),
    CheckedEquation("Phase lag inside a ramp", r"L=2\pi\Big(f_{TX}(t)\,\tau-\tfrac12S\tau^2\Big)",
                    "Integral of the frequency law over the delay; the second term is the small range-dependent correction of a chirp.", key="phase_lag_ramp",
                    expr="2*pi*(f_t*tau - 0.5*S*tau**2)", variables=("f_t", "tau", "S"), applies_to=("sawtooth", "triangle")),
    CheckedEquation("Power density at the target", r"Q_t=\frac{\mathrm{EIRP}}{4\pi R^2}", "One-way spreading over a sphere of radius R (W/m^2).", key="power_density_target",
                    expr="eirp/(4*pi*R**2)", variables=("eirp", "R")),
    CheckedEquation("Radar cross section", r"\sigma=|\Gamma|^2\sigma_{ref}", "Project definition: |Gamma| enters through sigma, arg(Gamma) only the echo phase.", key="rcs", expr="abs(gamma)**2*sigma_ref",
                    variables=("gamma", "sigma_ref")),
    CheckedEquation("Backscattered power density", r"Q_b=\frac{\sigma\,Q_t}{4\pi R^2}=\frac{\mathrm{EIRP}\,\sigma}{(4\pi)^2R^4}",
                    "Second, independent spreading from the target back to the radar's aperture plane; this is why the echo falls as R^-4 in power.", key="power_density_radar",
                    expr="eirp*sigma/((4*pi)**2*R**4)", variables=("eirp", "sigma", "R")),
    CheckedEquation("Wave amplitude", r"a=\sqrt{2Q}", "Peak amplitude (W^0.5/m) of a sinusoidal wave quantity whose mean square is the cycle-averaged power density Q; falls as 1/R one way and 1/R^2 for the echo. It is not a voltage.",
                    key="wave_amplitude", expr="np.sqrt(2*Q)", variables=("Q",)),
    CheckedEquation("Spreading loss against range", r"\Delta L_{one-way}=20\log_{10}\frac{R}{R_0},\qquad \Delta L_{echo}=40\log_{10}\frac{R}{R_0}",
                    "Doubling the range costs 6.02 dB one way and 12.04 dB for the echo power density: not a factor 2 on top of a factor 2 on the exponent.", key="spreading_db",
                    expr="40*np.log10(R/R0)", variables=("R", "R0")),
    CheckedEquation("Free-space spreading factors (one way, two way)", r"L_{1}=\frac{\mathrm{EIRP}}{Q_t}=4\pi R^2\ [\mathrm{m^2}],\qquad L_{2}=\frac{\mathrm{EIRP}\,\sigma}{Q_b}=\big(4\pi R^2\big)^2\ [\mathrm{m^4}]",
                    "The absolute spreading of one leg and of the two legs together, in dB relative to 1 m^2 and 1 m^4 (the derived rows of every target): free space only, the two legs multiply and each is counted once; no atmospheric loss exists in the model.",
                    key="spreading_absolute", expr="10*np.log10((4*pi*R**2)**2)", variables=("R",)),
    CheckedEquation("Coherent sum of several echoes", r"z(t)=\sum_i a_i\,e^{-jL_i(t)},\qquad Q_{coh}=\frac{|z|^2}{2}=Q_{inc}+\text{interference}",
                    "Each echo has its own delay, amplitude and phase; the power of the sum is not the sum of the powers.", key="coherent_power",
                    expr="abs(np.sum(a*np.exp(-1j*L)))**2/2", variables=("a", "L")),
    CheckedEquation("Range of the repetition", r"R_p=\frac{c\,T_{rep}}{2}", "Targets whose ranges differ by R_p give the same echo FREQUENCY law (a periodic waveform cannot tell them apart by frequency).",
                    key="repetition_range", expr="c*T_rep/2", variables=("c", "T_rep"), applies_to=("sawtooth", "triangle", "sfcw")),
)

_S3_DERIVATIONS = (
    Derivation("Delay of a target in motion (retarded time)",
               r"Step 1. The wave reaches the radar at $t$, left the target at $t_r$ and left the radar at $t_{tx}$. The return leg takes $t-t_r=R(t_r)/c$. "
               r"Step 2. For a straight trajectory $R(t_r)=R_{ref}+v\,(t_r-t_{ref})$ the equation $c\,(t-t_r)=R_{ref}+v\,(t_r-t_{ref})$ is linear in $t_r$: $t_r=\dfrac{c\,t-R_{ref}+v\,t_{ref}}{c+v}$. "
               r"Step 3. The round trip is twice the return leg: $\tau=2(t-t_r)=\dfrac{2\big(v\,t+R_{ref}-v\,t_{ref}\big)}{c+v}=\dfrac{2R(t)}{c+v}$, with $R(t)$ the range at the RECEPTION instant. "
               r"Step 4. For $v\to0$ this is $2R/c$; the quasi-static model $2R(t)/c$ is the first order in $v/c$. "
               r"Step 5. For an oscillating target $R(t_r)$ has no closed inverse and the engine solves the same equation numerically. For a millimetre-scale oscillation the difference between $\tau$ and the quasi-static $2R(t)/c$ is of the order of $2Rv/c^2$, about $10^{-19}$ s in the default scene, while $\tau$ itself swings by $\pm2x_r/c$, about $\pm20$ ps."),
    Derivation("Where the factor 2 belongs, and where it does not",
               r"Step 1. The delay has one round trip: $\tau=2R/c$. The one-way time $R/c$ is never used in addition. "
               r"Step 2. The echo phase is $-2\pi f\tau=-4\pi R/\lambda$: the 2 comes from the round trip, once. A displacement $\delta R$ changes the phase by $4\pi\,\delta R/\lambda$, a full cycle per half wavelength. "
               r"Step 3. The Doppler shift is $-2v/\lambda$: the radial velocity changes the round-trip path at the rate $2v$, so again the 2 is the round trip, once. "
               r"Step 4. The power density falls as $1/R^2$ on the way out and as $1/R^2$ again on the way back; these are two spreading steps, not a round-trip factor, and they multiply: $Q_b\propto R^{-4}$. "
               r"Step 5. The echo power density at the radar therefore doubles its attenuation, in dB, relative to the one-way density: $40\log_{10}R$ against $20\log_{10}R$. "
               r"Step 6. Rule used by the lab: delay, phase and Doppler carry ONE factor 2 each; the two spreading steps are separate; nothing is counted twice."),
    Derivation("Frequency offset and phase lag of an echo on a ramp",
               r"Step 1. The echo is the transmitted signal delayed by $\tau$, so its frequency is $f_{echo}(t)=f_{TX}(t-\tau)$. "
               r"Step 2. On a linear ramp $f_{TX}(t)=f_0+S\,t'$, hence $f_{TX}(t)-f_{echo}(t)=S\tau$ and, with the project sign (echo minus transmitted), $f_{echo}-f_{TX}=-S\tau=-2SR/c$. "
               r"Step 3. The phase lag is the integral of the frequency over the delay: $L=\varphi_{TX}(t)-\varphi_{TX}(t-\tau)=2\pi\int_{t-\tau}^{t}f_{TX}(u)\,du$. "
               r"Step 4. For the linear ramp the integral is $\tau\,f_{TX}(t)-\tfrac12S\tau^2$, so $L=2\pi\big(f_{TX}(t)\tau-\tfrac12S\tau^2\big)$; for $S=0$ (CW) it reduces to $2\pi f\tau=4\pi R/\lambda$. "
               r"Step 5. Within the first $\tau$ after a ramp reset the delayed instant lies in the PREVIOUS ramp, so the offset is about $B-S\tau$, not $-S\tau$: that interval is excluded from any beat estimate."),
    Derivation("Doppler from the retarded-time law",
               r"Step 1. The transmit instant is $t_{tx}(t)=t-\tau(t)$ with $\tau=2R(t)/(c+v)$. "
               r"Step 2. Its rate is $\dfrac{dt_{tx}}{dt}=1-\dfrac{d\tau}{dt}=1-\dfrac{2v}{c+v}=\dfrac{c-v}{c+v}=\kappa$, because $dR/dt=v$. "
               r"Step 3. The echo is the transmitted signal read at the transmit instant, so its phase is $\varphi_{TX}(t_{tx}(t))$ and its frequency is $\dfrac1{2\pi}\dfrac{d}{dt}\varphi_{TX}(t_{tx})=\kappa\,f_{TX}(t_{tx})$. "
               r"Step 4. The shift is $(\kappa-1)f_{TX}=-\dfrac{2v}{c+v}f_{TX}$, which for $|v|\ll c$ is $-2v/\lambda$ with $\lambda=c/f_{TX}$. "
               r"Step 5. Receding ($v>0$) lowers the frequency; the first-order formula with $\lambda=c/f_{TX}(t_{tx})$ has a relative error of the order of $v/c$. "
               r"Step 6. On a chirp $f_{TX}$ changes along the ramp, so $f_D$ is not constant: with a FIXED nominal wavelength $c/f_{min}$ the printed number understates the exact shift by up to $(f_{max}-f_{min})/f_{max}$ (19 percent in the laboratory-class example), an error far larger than $v/c$ and independent of $v$."),
    Derivation("Spreading: one over R squared each way",
               r"Step 1. The radar radiates the equivalent power EIRP; the power crossing a sphere of radius $R$ is spread over $4\pi R^2$, so $Q_t=\mathrm{EIRP}/(4\pi R^2)$. "
               r"Step 2. The target intercepts this density over its cross section and re-radiates: the power of the equivalent isotropic radiator is $P_b=\sigma\,Q_t$. "
               r"Step 3. That power spreads over a second sphere of radius $R$: $Q_b=P_b/(4\pi R^2)=\mathrm{EIRP}\,\sigma/\big((4\pi)^2R^4\big)$. "
               r"Step 4. The wave amplitude $a=\sqrt{2Q}$ therefore falls as $1/R$ on the way out and as $1/R^2$ for the echo. "
               r"Step 5. Doubling $R$ divides $Q_t$ by 4 (-6.02 dB) and $Q_b$ by 16 (-12.04 dB). "
               r"Step 6. The formula is a far-field result: it diverges as $R\to0$ and is not valid inside the far-field distance of the antenna."),
)

_S3_UNITS = (
    UnitRow("c", "propagation speed of the scene (1000 m/s in the educationally scaled scenes)", "m/s"),
    UnitRow("R", "range of the target (static), range at t = 0 (constant velocity) or mean range (oscillating)", "m"),
    UnitRow("v", "radial velocity dR/dt of a constant-velocity target; positive = RECEDING", "m/s"),
    UnitRow("x_r", "amplitude of the oscillation of the target", "m"),
    UnitRow("f_m", "MECHANICAL frequency of the oscillation (not the Doppler frequency)", "Hz"),
    UnitRow("\\phi_m", "initial mechanical phase of the oscillation", "rad"),
    UnitRow("|\\Gamma|", "magnitude of the reflection factor", "1"),
    UnitRow("\\arg\\Gamma", "phase of the reflection factor", "rad"),
    UnitRow("\\sigma_{ref}", "reference radar cross-section", "m^2"),
    UnitRow("\\tau", "round-trip delay (derived)", "s"),
    UnitRow("\\lambda", "wavelength c/f (derived)", "m"),
    UnitRow("f_D", "Doppler shift -2v/lambda (derived)", "Hz"),
    UnitRow("S\\tau", "frequency offset of a static echo on a ramp (derived)", "Hz"),
    UnitRow("L", "phase lag of the echo relative to the transmitted phase (derived)", "rad"),
    UnitRow("Q_t, Q_b", "power density at the target and backscattered at the radar's aperture plane (derived)", "W/m^2"),
    UnitRow("a", "wave amplitude sqrt(2Q) (derived)", "W^0.5/m"),
    UnitRow("\\mathrm{EIRP}", "equivalent isotropically radiated power from scope 2 (derived)", "W"),
    UnitRow("L_1, L_2", "free-space spreading factors 4 pi R^2 (one way) and (4 pi R^2)^2 (two way), shown in dB re 1 m^2 and 1 m^4 (derived)", "m^2, m^4"),
)
S3_SYMBOL_FIELDS = MappingProxyType({
    "c": "propagation.c_mps", "R": "targets[*].range_m", "v": "targets[*].velocity_mps", "x_r": "targets[*].osc_amplitude_m", "f_m": "targets[*].osc_frequency_hz",
    "\\phi_m": "targets[*].osc_phase_rad", "|\\Gamma|": "targets[*].reflection_mag", "\\arg\\Gamma": "targets[*].reflection_phase_rad", "\\sigma_{ref}": "targets[*].rcs_m2"})

_S3_CONDITIONS = (
    ValidityCondition("delay_model_exact", "Exact retarded-time delay model", r"\text{delay model}=\text{exact}",
                      ("propagation.delay_model",), ("delay_model",), "delay_model == 'exact'", "Only the retarded-time delay is supported by the motion scene.",
                      "the engine REFUSES the scene (parameter delay_model): first-order and stop-and-hop are named, not silently substituted.", kind="HARD", source="lab_core L-DELAY-MODEL"),
    ValidityCondition("no_clutter", "No clutter", r"\text{clutter}=\text{none}", ("propagation.clutter",), ("clutter",), "clutter == 'none'",
                      "Clutter is DEFERRED and not implemented.", "the request is REFUSED by name (parameter clutter).", kind="HARD", source="ext_chain.SUPPORT_MATRIX"),
    ValidityCondition("subluminal", "Targets slower than the wave", r"|v|_{max}<c", ("targets[*].velocity_mps", "targets[*].osc_amplitude_m", "propagation.c_mps"), ("v_peak", "c"), "v_peak < c",
                      "The retarded-time equation has a solution only for |v| < c.", "the engine REFUSES the scene (parameter velocity).", kind="HARD", value_expr="v_peak/c", value_unit="of c",
                      applies_when="'v_peak' in has", source="motion_target / moving_target"),
    ValidityCondition("range_positive", "Positive range", r"R_{min}>0", ("targets[*].range_m", "targets[*].osc_amplitude_m"), ("R_min_scene",), "R_min_scene > 0",
                      "The range equation is singular at R = 0 and a target cannot reach the radar.", "the engine REFUSES the scene (parameter range / t_s).", kind="HARD",
                      value_expr="R_min_scene", value_unit="m", applies_when="'R_min_scene' in has", source="radar_equation.RadarEquation"),
    ValidityCondition("first_order_doppler", "First-order Doppler is accurate", r"\frac{|v|_{max}}{c}\le 10^{-2}",
                      ("targets[*].velocity_mps", "propagation.c_mps"), ("beta_peak",), "beta_peak <= 1e-2",
                      "f_D = -2v/lambda is first order in v/c; the engine uses the exact factor, the printed formula does not.",
                      "the first-order Doppler evaluated at the SAME instantaneous frequency differs from the engine's by a relative error of the order of v/c (the threshold is a POLICY, EMPIRICAL). This condition says nothing about the wavelength: on a chirp the nominal value c/f_min understates the Doppler at higher frequencies by up to (f_max - f_min)/f_max, whatever v.", kind="ADVISORY",
                      value_expr="beta_peak", value_unit="", applies_when="'beta_peak' in has", source="POLICY"),
    ValidityCondition("far_field_range", "Targets in the far field of the transmit aperture", _FAR_FIELD_LATEX,
                      ("tx.pattern", "tx.pattern_width_m", "targets[*].range_m"), ("R_far_margin", "ff_engine_rule"), _FAR_FIELD_EXPR,
                      "The spreading laws and the pattern are far-field results; the model has no antenna sizes of its own, so the engine cannot check this. "
                      + _FAR_FIELD_SCALED_RULE,
                      "the power density at that range is outside the far-field model; the conclusion is not supported.", kind="MODEL", value_expr="R_far_margin", value_unit="x R_ff",
                      applies_when="pattern_on and 'R_far_margin' in has", source="radar_equation.far_field_distance"),
    ValidityCondition("range_alias", "Targets inside the range of the repetition", r"R_{max}<\frac{c\,T_{rep}}{2}", ("targets[*].range_m", "generator.chirp_s", "propagation.c_mps"),
                      ("R_max_scene", "R_period"), "R_max_scene < R_period", "A periodic waveform cannot separate ranges that differ by c T_rep/2 by frequency.",
                      "a far target is indistinguishable from a near one by echo frequency (range aliasing).", kind="ADVISORY", value_expr="R_max_scene/R_period", value_unit="of c T_rep / 2",
                      applies_when="'R_period' in has", source="target.repetition_range_period"),
    ValidityCondition("echo_in_dwell", "The echo settles inside one dwell (stepped frequency)", r"\frac{2R_{max}}{c}<T_{step}", ("targets[*].range_m", "generator.sfcw_t_step_s"),
                      ("tau_max", "T_step"), "tau_max < T_step", "A settled value of each dwell exists only after the round-trip delay.",
                      "the stepped-frequency plan of scope 9 is REFUSED (parameter settle_s).", kind="ADVISORY", value_expr="tau_max/T_step", value_unit="of the dwell",
                      applies_when="is_sfcw and 'tau_max' in has", source="dsp_sfcw.SfcwPlan"),
)

_S3_DERIVED = (
    DerivedSpec("tau_min", "round-trip delay of the nearest target", "\\tau_{min}", "s", r"2R_{min}/c", "tau_min", "dsp_radar.delay_from_range"),
    DerivedSpec("tau_max", "round-trip delay of the farthest target", "\\tau_{max}", "s", r"2R_{max}/c", "tau_max", "dsp_radar.delay_from_range"),
    DerivedSpec("lam", "wavelength at the lowest frequency (nominal)", "\\lambda", "m", r"c/f_{min}", "lam_min_f", "dsp_radar.wavelength"),
    DerivedSpec("f_d_peak", "largest Doppler shift (first order, nominal wavelength; the exact value uses the instantaneous frequency)", "|f_D|_{max}", "Hz", r"2|v|_{max}/\lambda", "f_D_peak",
                "dsp_radar.doppler_from_velocity"),
    DerivedSpec("beat_static_min", "frequency offset S tau of the nearest static echo", "S\\tau_{min}", "Hz", r"2SR_{min}/c", "beat_static_min", "dsp_radar.beat_frequency"),
    DerivedSpec("beat_static_max", "frequency offset S tau of the farthest static echo", "S\\tau_{max}", "Hz", r"2SR_{max}/c", "beat_static_max", "dsp_radar.beat_frequency"),
    DerivedSpec("eirp", "EIRP of scope 2", "\\mathrm{EIRP}", "W", r"G_tP_t", "eirp", "tx_chain.PowerBudget.eirp"),
    DerivedSpec("r_period", "range of the repetition", "R_p", "m", r"c\,T_{rep}/2", "R_period", "target.repetition_range_period"),
    DerivedSpec("r_far_field", "far-field distance of the transmit aperture", "R_{ff}", "m", _R_FF_DERIVED_LATEX, "R_far_field", "radar_equation.far_field_distance"),
    DerivedSpec("v_peak", "largest radial speed in the scene", "|v|_{max}", "m/s", r"\max(|v|,\,2\pi f_mx_r)", "v_peak", "motion_target.SinusoidalTrajectory.max_speed"),
    DerivedSpec("r_first", "mean range of the first enabled target (the range of the power-density figures below)", "R_1", "m", r"R_1", "R_first", "radar_equation.RadarEquation.range_m"),
    DerivedSpec("q_t_first", "power density at the first target", "Q_t", "W/m^2", r"\mathrm{EIRP}/(4\pi R^2)", "Q_t_first", "radar_equation.RadarEquation.power_density_at_target"),
    DerivedSpec("q_b_first", "backscattered power density at the radar's aperture plane, first target", "Q_b", "W/m^2", r"\sigma Q_t/(4\pi R^2)", "Q_b_first",
                "radar_equation.RadarEquation.power_density_at_radar"),
    DerivedSpec("a_b_first", "wave amplitude of the echo of the first target (not a voltage)", "a_b", "W^0.5/m", r"\sqrt{2Q_b}", "a_b_first", "radar_equation.RadarEquation.wave_amplitude_at_radar"),
    DerivedSpec("phase_cw_first", "CW phase lag of the first target at the lowest frequency, modulo 2 pi", "L", "rad", r"2\pi f_{min}\tau\ \ (\mathrm{mod}\ 2\pi)", "phase_cw_first_rad",
                "target.Echo.phase_lag"),
    DerivedSpec("atmospheric_loss", "atmospheric / medium loss (GAP: not modelled by the engine; no value is given)", "L_{atm}", "dB", r"\text{not modelled}", "atmospheric_loss",
                "radar_equation.RadarEquation"),
    DerivedSpec("clutter", "clutter return (GAP: DEFERRED; a request is REFUSED by name)", "C", "1", r"\text{DEFERRED}", "clutter_return", "ext_chain.SUPPORT_MATRIX"),
)

_ALL_TARGET_AFFECTS = _from("B3")
_S4_OWNER = "scope 4"
_S3_EFFECTS = (
    ControlEffect("propagation.c_mps", "The speed of the wave: delay 2R/c and wavelength c/f change together (the educationally scaled scene uses 1000 m/s so that the carrier can be sampled).",
                  "Every delay, Doppler shift and phase lag changes; the frequency offset S tau and the beat scale with 1/c. Scope 2 also follows: the wavelength c / f0 at which its aperture pattern is evaluated changes.",
                  ("B2",) + _from("B3"), unchanged="the transmitted signal, the EIRP"),
    ControlEffect("targets[*].azimuth_deg", "Orientation of the target in the radar frame (a field of the target, scope 4; also shown in scope 2): with a TX aperture pattern selected the amplitude of each echo carries the TX pattern factor toward the target, and this scope then shows the angle as a MIRROR of scope 4's control (the same widget, unit and range). No effect while no pattern is selected (then it is a read-only linked row here).",
                  "The echo AMPLITUDE of that target in this scope changes with the pattern value (and in scope 4 and later with the receive pattern); the delay, the Doppler and the offset do not depend on the angle.",
                  _TARGET_ANGLE_AFFECTS, unchanged="delay, Doppler, frequency offset"),
    ControlEffect("targets[*].elevation_deg", "As the azimuth, for the elevation cut (mirrored here only while a TX pattern is selected).", "As the azimuth.", _TARGET_ANGLE_AFFECTS, unchanged="delay, Doppler, frequency offset"),
    ControlEffect("propagation.delay_model", "Only 'exact' (retarded time) is supported; 'first_order' and 'stop_and_hop' are REFUSED by name.",
                  "A refused block blocks every block after it (NOT_EVALUATED).", _from("B3")),
    ControlEffect("propagation.clutter", "Clutter is DEFERRED: 'requested' is REFUSED by name; 'none' is the only supported value.", "A refused block blocks every block after it.", _from("B3")),
    ControlEffect("targets[*].range_m", "Range of the target (mean range for an oscillation): the delay 2R/c grows in proportion; the power densities fall as R^-2 (at the target) and R^-4 (back at the radar). "
                  "The field belongs to the target (scope 4); this scope shows it as a MIRROR of scope 4's control: the same widget, unit, legal range and rail, one value.",
                  "The frequency offset S tau of the echo is proportional to R (a farther target gives a larger beat in scope 6); the echo amplitude falls and the SNR with it.", _ALL_TARGET_AFFECTS,
                  unchanged="the transmitted signal, Doppler of a static target"),
    ControlEffect("targets[*].motion", "Static, constant velocity or oscillating: how the range changes with time (the delay then varies with time).",
                  "A moving target adds a Doppler shift to the offset; an oscillation makes the offset swing at the MECHANICAL frequency.", _ALL_TARGET_AFFECTS, linked_from=_S4_OWNER),
    ControlEffect("targets[*].velocity_mps", "Radial velocity of a constant-velocity target (positive = receding): the Doppler shift -2v/lambda and the drift of the delay.",
                  "The echo frequency moves by f_D (a constant for CW; on a chirp it follows the instantaneous transmitted frequency, 14.3 to 17.7 Hz at 1 m/s in the example) and the slow-time phase of scope 9 changes by -4 pi v T_rep/lambda per repetition.", _ALL_TARGET_AFFECTS, unchanged="power densities (to zeroth order in v/c)", linked_from=_S4_OWNER),
    ControlEffect("targets[*].osc_amplitude_m", "Amplitude x_r of the oscillation: the peak speed 2 pi f_m x_r, the peak Doppler 2 (2 pi f_m x_r)/lambda and the phase excursion 4 pi x_r/lambda grow in proportion.",
                  "The echo phase of scope 6 swings by 4 pi x_r/lambda; an excursion above pi per sample makes phase unwrapping ambiguous in scope 9.", _ALL_TARGET_AFFECTS, linked_from=_S4_OWNER),
    ControlEffect("targets[*].osc_frequency_hz", "The MECHANICAL frequency f_m of the oscillation (the researcher's case is 0.2 Hz): it sets how fast the delay and the Doppler swing; it is not the Doppler frequency.",
                  "The echo-minus-TX offset swings at f_m: the range term with peak 2 S x_r / c (the larger below f_m = S / (2 pi f_c), about 1.7 Hz at laboratory class) and the Doppler term with peak 2 (2 pi f_m x_r)/lambda; the record must cover several periods to estimate it (scope 9).", _ALL_TARGET_AFFECTS, linked_from=_S4_OWNER),
    ControlEffect("targets[*].osc_phase_rad", "The initial mechanical phase: where in its cycle the target starts.", "Shifts the whole swing in time; nothing else.", _ALL_TARGET_AFFECTS, linked_from=_S4_OWNER),
    ControlEffect("targets[*].reflection_mag", "The magnitude of the reflection factor: sigma = |Gamma|^2 sigma_ref and with it the backscattered power density.", "The echo amplitude scales with |Gamma|; no delay or frequency changes.",
                  _ALL_TARGET_AFFECTS, unchanged="delay, Doppler, frequency offset", linked_from=_S4_OWNER),
    ControlEffect("targets[*].reflection_phase_rad", "The phase of the reflection factor: a constant added to the echo phase.", "A constant offset of the echo phase; no delay or frequency changes.", _ALL_TARGET_AFFECTS,
                  unchanged="delay, Doppler, amplitude", linked_from=_S4_OWNER),
    ControlEffect("targets[*].rcs_m2", "The reference cross-section sigma_ref: sigma = |Gamma|^2 sigma_ref, so the backscattered density scales linearly.", "The echo power scales with sigma_ref; no delay or frequency changes.",
                  _ALL_TARGET_AFFECTS, unchanged="delay, Doppler, frequency offset", linked_from=_S4_OWNER),
    ControlEffect("targets[*].enabled", "Adds or removes the target from the scene (the target list belongs to scope 4).", "The coherent sum of echoes changes; the other targets are unaffected. Scope 2 also loses (or gains) the "
                                                                                                                          "readout row of that target (pattern factor and EIRP toward it).", ("B2",) + tuple(_ALL_TARGET_AFFECTS),
                  linked_from=_S4_OWNER),
)
# C2a: the target fields scope 3 documents (they reach the propagation) but shows as READ-ONLY linked rows (the control lives in scope 4): a test compares this with
# lab_compute_a.S3_LINKED_TARGET_FIELDS (the compute layer does not import this module)
S3_LINKED_FIELDS = tuple(e.path.split(".", 1)[1] for e in _S3_EFFECTS if e.linked_from)

_S3_EXPERIMENTS = (
    Experiment("double_range", "Double the range of the target", "lab_class_example", (("targets[t1].range_m", 3.0),),
               "The delayed signal, the power curves and the frequency offset.",
               "The delay doubles from 10.0 ns to 20.0 ns; the offset S tau doubles from about -252.7 Hz to -505.3 Hz; the power density at the target falls by 6.02 dB and the backscattered density by 12.04 dB."),
    Experiment("receding_target", "A target receding at 1 m/s", "lab_class_example", (("targets[t1].motion", "constant_velocity"), ("targets[t1].velocity_mps", 1.0)),
               "The frequency plot and the derived Doppler.",
               "The Doppler shift is about -14.3 Hz at the lowest frequency of the sweep, 2.1475 GHz (a receding target lowers the echo frequency), and grows to about -17.7 Hz at the highest, 2.6525 GHz: it follows the instantaneous transmitted frequency. The offset becomes -S tau(t) + f_D(t): the range grows by 2 cm per ramp, so on every ramp the line drifts by about 6.7 Hz (-267.0 Hz at the ramp start to -273.7 Hz at its end) instead of staying constant."),
    Experiment("oscillation_amplitude", "A larger oscillation of the target", "lab_class_example", (("targets[t1].osc_amplitude_m", 0.03),),
               "The offset trace around its mean.",
               "The mechanical frequency stays 0.2 Hz; the peak speed is 37.7 mm/s, so the Doppler part swings by about 0.54 Hz (0.054 Hz for the laboratory-class 3 mm) and the echo phase by 2.70 rad. The offset around -252.7 Hz swings by about 5.1 Hz peak (0.51 Hz for 3 mm): ten times the Doppler part at this f_m, because the range term 2 S x_r / c dominates (the ratio S / (2 pi f_m f_c) falls as f_m grows). Draw it with the span 'mechanical' and 'delay and Doppler parts'."),
    Experiment("scaled_speed", "The educationally scaled scene (c = 1000 m/s)", "scaled_educational", (),
               "The delay axis of the signals plot.", "The delay of a target at range R is 2R/1000 s, milliseconds instead of nanoseconds, so that the echo can be sampled and drawn; the physics is the same, the numbers are scaled."),
    Experiment("refused_delay_model", "Ask for the first-order delay model", "lab_class_example", (("propagation.delay_model", "first_order"),),
               "The status of the block.", "The block is REFUSED by the named parameter delay_model and every later block is NOT_EVALUATED; the plots are flagged, never drawn as current.", expect_refused="delay_model"),
    Experiment("refused_clutter", "Ask for clutter", "lab_class_example", (("propagation.clutter", "requested"),),
               "The status of the block.", "The request is REFUSED by the named parameter clutter (clutter is DEFERRED, not implemented).", expect_refused="clutter"),
)

_S3_PLOTS = (
    PlotText(
        S3_PLOT_SIGNALS, "Original and propagated (delayed) signals",
        question=("What is the echo of a target in the time domain: how late is it, how much weaker, with what phase, and how are several echoes superposed?",),
        axes_units=("x: time in seconds (engineering prefix chosen from the window); the window is a short snippet at the start of the record, long enough to show the delays of the targets.",
                    "y: the transmitted signal and the delayed copies s(t - tau_i(t)) of the complex envelope about the stated f_c (real and imaginary parts), one copy per enabled target. Unit amplitude unless the figure says that the range-equation amplitudes a_i (W^0.5/m) are applied."),
        amplitude_color="With unit amplitude all copies have the same modulus (a test of shape and delay); with the amplitudes applied, the echo of the farther target is smaller by the square of the range ratio. Colour identifies the target.",
        method=("lab_chain.echo_envelope_window evaluates the transmitted envelope at the retarded instants t - tau_i(t), tau_i from the exact retarded-time model of the motion scene (E3); amplitudes and phase lags come from the Stage 3 / E3b scene (E3b is verified, not formally accepted). The carrier is never sampled: the envelope removes it.",
                "The plotted quantity is a wave at the aperture plane relative to the transmitted phase, not a received voltage.",
                "The derived table lists, per target at the probe instant, the round-trip delay tau, the echo phase -L (wrapped), the exact Doppler shift of the scene and the one-way / two-way spreading factors, all read from the same engine result."),
        patterns=("For a static target the copy is the transmitted waveform shifted to the right by tau = 2R/c; for a ramp the shift shows as a frequency offset (see the frequency plot) and for a CW signal as a constant phase.",
                  "A moving or oscillating target changes tau with time: the copy is slightly stretched or compressed (the Doppler factor kappa); for the laboratory-class 3 mm, 0.2 Hz case the delay changes by only about 20 ps and the phase by about 0.27 rad (beta = 4 pi x_r / lambda at the start frequency 2.1475 GHz; 0.30 rad at the 2.4 GHz band centre used in scopes 4, 6 and 9) (the scaled scene, c = 1 km/s with 30 mm at 2 Hz, swings the delay by about +/-60 microseconds: the delay swing is 2 x_r / c in both).",
                  "Several targets give several copies; their sum is coherent (it depends on the phase lags), not a sum of powers."),
        artifacts=("A delay of nanoseconds needs a sampling finer than about a nanosecond to be seen as a shift; otherwise only the phase of the envelope reveals it.",
                   "The window is a short snippet; the numerical delay precision degrades for instants very large against the delay, so instants of the order of the observation time are used.",
                   "Instants near a segment boundary of the waveform (the reset of a ramp, a step boundary) are marked uncertain and left as gaps, never repaired."),
        conclusions=("Valid: delay = 2R/c, phase -4 pi R / lambda for CW, the coherent superposition of echoes, amplitudes falling as R^-2.",
                     "Unsupported: multipath, clutter, dispersion, atmospheric loss, target extent and aspect dependence, near-field effects; a received voltage (the receiver is scope 5).")),
    PlotText(
        S3_PLOT_POWER, "Power density against propagation distance",
        question=("How fast do the power density at the target and the backscattered density at the radar fall with range, and where do the targets of the scene sit on these curves?",),
        axes_units=("x: range R in metres on a logarithmic axis (from a quarter of the nearest target to four times the farthest).",
                    "y: power density in dB relative to 1 W/m^2 (10 log10 Q): the boresight density Q_t = EIRP/(4 pi R^2) (the transmit pattern factor of a target's direction is not applied to it) and the backscattered density Q_b at the radar's aperture plane, which does carry that factor; one Q_b curve per target (they differ by their cross-sections and directions); markers at the target ranges; with a transmit pattern, a vertical line at the far-field distance R_ff."),
        amplitude_color="Slopes: minus 20 dB per decade for Q_t and minus 40 dB per decade for Q_b. The vertical level is set by the EIRP and by sigma; no colour scale; colour identifies the curve.",
        method=("radar_equation.RadarEquation.power_density_at_target and power_density_at_radar (Richards equations (2.4)-(2.6)) evaluated at 121 log-spaced ranges; EIRP from the transmit chain (amplifier gain and antenna gain each enter once); sigma = |Gamma|^2 sigma_ref; if a transmit pattern is selected its factor enters through the effective reflection.",
                "Free-space spreading only: no atmospheric attenuation, no receive antenna, no losses. The derived table states each target's spreading explicitly: one way 10 log10(EIRP/Q_t) = 10 log10(4 pi R^2) dB re 1 m^2 and two way 10 log10(EIRP sigma/Q_b) = 10 log10((4 pi R^2)^2) dB re 1 m^4, ratios of the engine's own densities; the atmospheric loss and the clutter rows are explicit GAPS (no value)."),
        patterns=("Straight lines on the log-log axes. Doubling the range costs 6.02 dB (Q_t) and 12.04 dB (Q_b). A tenfold larger cross-section lifts Q_b by 10 dB; 3 dB more EIRP lifts both curves by 3 dB.",
                  "At any range Q_b/Q_t = sigma F_tx/(4 pi R^2) (F_tx = 1 without a transmit pattern): the second spreading is independent of the first. Q_t of the plot is the BORESIGHT density; the factor F_tx of the target's direction is applied inside Q_b (through the effective reflection), and the optional curve 'Q_t toward the target' is F_tx Q_t."),
        artifacts=("The sweep is a plotting device, not a trajectory; the curves are also drawn at ranges where the far-field model is invalid and they diverge as R tends to 0.",
                   "At the laboratory-class scale a 3 mm oscillation moves the marker by less than the width of the line (the scaled scene is visible).",
                   "dB hides absolute values: read the cursor for W/m^2. The amplitude sqrt(2 Q) is a wave quantity, not a voltage."),
        conclusions=("Valid: the spreading laws, the dependence on EIRP, sigma and R, the density at the aperture plane in the far field, the one-way and two-way spreading factors (each leg counted once).",
                     "Unsupported: received power in watts (needs a receive aperture, scope 5), signal-to-noise ratio, detectability, atmospheric loss (not modelled: a GAP, no number is given), clutter (DEFERRED), the cross-section of a real shape.")),
    PlotText(
        S3_PLOT_FREQ, "Instantaneous transmitted and echo frequencies",
        question=("At each instant, which frequency is being transmitted and which frequency is returning from each target, how large is the difference and how much of it is due to the delay and how much to the Doppler shift?",),
        axes_units=("x: time in seconds (several repetitions).",
                    "y: frequency in hertz: f_TX(t) and the echo frequencies f_echo,i(t); and, on its own panel because the lines overlap at the scale of gigahertz, the difference f_echo - f_TX in hertz (project sign)."),
        amplitude_color="Frequency values only; one colour per target. In the difference panel the level is the offset: about -S tau on an up-ramp, +S tau on a down-ramp.",
        method=("The Stage 3 / E3b scene gives the transmitted frequency and the offset f_TX - f_echo from the exact retarded-time model; the plotted difference changes the sign to the project convention f_echo - f_TX = -S tau + f_D. Motion enters exactly (the Doppler factor), not through the first-order formula.",),
        patterns=("For a STATIC target, inside an overlap of ramps the offset is a constant -S tau = -2 S R / c: proportional to the range, the same sign as the ramp slope reversed. A farther target has a bigger offset. For a moving target it is not constant along a ramp: S tau follows R(t) and the Doppler term is proportional to the instantaneous transmitted frequency (receding at 1 m/s: f_D from -14.3 Hz at f_min to -17.7 Hz at f_max, and 3.4 Hz more of S tau per ramp), so the line drifts by several hertz on every ramp.",
                  "An oscillating target makes the offset swing around its mean at the MECHANICAL frequency f_m. Two terms swing, in quadrature: the range (delay) term -S tau(t), peak 2 S x_r / c (0.51 Hz for the laboratory-class 3 mm), and the Doppler term f_D(t), peak 2 (2 pi f_m x_r)/lambda (0.054 Hz at f_m = 0.2 Hz). The total swing is mostly range modulation: at the laboratory-class scale about 0.51 Hz peak for 3 mm and 5.1 Hz for 3 cm, against 252.7 Hz of mean offset (the scaled scene: a mean offset of about 720 Hz and a larger swing; read the cursor). To see it, choose the span 'mechanical' (one or more mechanical periods, 5 s at 0.2 Hz) and tick 'delay and Doppler parts'; the default window of three repetitions is 1 percent of a mechanical period and shows only the drift along the ramp.",
                  "Around each reset or corner of the waveform the delayed instant and the present instant lie on different segments for a time tau: the offset is not -S tau there (for a sawtooth without idle time it is about B - S tau in the first tau after the reset). A triangle flips the sign on the down-ramp (+S tau). For stepped frequency the offset is zero inside a settled dwell and minus one step in the first tau of each dwell (plus N-1 steps at the start of a new sweep). A static CW target has zero offset and a moving one a constant f_D."),
        artifacts=("The mean offset (hundreds of hertz) is tiny against the gigahertz axis; the difference trace is the one to read.",
                   "Gaps at the boundaries are instants that the engine marks uncertain: refused, not repaired.",
                   "The picture is not a beat signal: no mixer and no filter act here (scopes 6 and 7)."),
        conclusions=("Valid: f_echo - f_TX = -S tau + f_D, the signs, the proportionality to range, the swing of an oscillating target.",
                     "Unsupported: any statement about noise, phase noise, filtering or the measured beat; multipath; the sign convention of other books (they may define the beat as transmit minus echo).")),
)

_S3_REFERENCES = (
    Reference("M. A. Richards", "Fundamentals of Radar Signal Processing, 2nd ed., section 2.1 (the echo as a delayed, scaled replica), eq. (2.2)", "McGraw-Hill; no printed page numbers", "PDF pp. 90 and 93",
              "Writes the echo of a scatterer as an attenuated copy of the transmitted waveform delayed by the round-trip time, with the range given by c times the delay over two."),
    Reference("M. A. Richards", "Fundamentals of Radar Signal Processing, 2nd ed., section 2.2.1 (radar range equation, eqs. (2.3)-(2.8))", "McGraw-Hill", "PDF pp. 91-93",
              "Builds the received power in steps: the density at the target falls as one over four pi R squared, the target re-radiates a power sigma times that density, which spreads again; the product falls as R to the minus four."),
    Reference("M. A. Richards", "Fundamentals of Radar Signal Processing, 2nd ed., section 2.2.3 (radar cross section, eqs. (2.33)-(2.36))", "McGraw-Hill", "PDF pp. 101-102",
              "Defines the radar cross section through the ratio of reflected to incident power density and relates it to the squared amplitude of the backscattered field."),
    Reference("M. A. Richards", "Fundamentals of Radar Signal Processing, 2nd ed., section 2.6.1-2.6.2 (echo of a moving target, Doppler shift)", "McGraw-Hill", "PDF pp. 147-153",
              "Derives the echo of a target with time-varying range, the exact Doppler factor for constant velocity and the first-order shift 2v/lambda; takes v positive for an approaching target, opposite to this project."),
    Reference("M. A. Richards", "Fundamentals of Radar Signal Processing, 2nd ed., sections 2.2.5 and 2.7.6 (coherent addition; dependence of the cross-section; superposition)", "McGraw-Hill", "PDF pp. 95, 106-111 and 166-167",
              "Explains that echoes of several scatterers add as complex fields, so the combined power is not the sum of the powers, that the cross-section depends on aspect and frequency, and that superposition of fields is the working assumption."),
)

_S3_CORRESPONDENCE = (
    Correspondence("NB-B2", "§3 (Q1) the echo of a stationary point target; §4 (Q2) CW echo against range; §5 (Q3) FMCW and SFCW against the transmitted waveform; §6 (Q4) ranges that give the same echo",
                   ("target.round_trip_delay", "target.range_from_delay", "target.PointTarget", "target.Echo", "target.repetition_range_period")),
    Correspondence("NB-B2", "§11 (Q5) power density at the target and at the radar; §12 (Q6) one over R each way; §13 (Q7) cross-section and reflection factor; §14 (Q8) what an aperture would collect",
                   ("radar_equation.RadarEquation", "radar_equation.rcs_from_reflection", "radar_equation.far_field_distance", "radar_equation.received_power_same_antenna")),
    Correspondence("NB-B2", "§17 the three delay models; §18 (Q9) where the target was when it reflected; §19 (Q10) CW and motion; §20 (Q11) FMCW and SFCW: delay and Doppler combined",
                   ("moving_target.MovingPointTarget", "moving_target.MovingEcho", "moving_target.doppler_first_order", "moving_target.MovingRadarEquation")),
    Correspondence("NB-B2", "§26 (Q14) two stationary echoes; §28 (Q16) a chirp, coherent against incoherent; §39 one interface from generator to scene", ("stage3.simulate", "stage3.Stage3Config", "stage3.TargetSpec",
                                                                                                                                                         "moving_scene.MovingScene")),
    Correspondence("build_ext/E3a notes", "E3a oscillating target and the retarded-time solution (no notebook section yet)", ("motion_target.SinusoidalTrajectory", "motion_target.solve_retarded_time",
                                                                                                                              "motion_target.MotionEcho")),
    Correspondence("build_ext/E3b notes", "E3b heterogeneous motion scene producing a Stage 3 result", ("motion_scene.simulate", "motion_scene.ground_truth")),
    Correspondence("NB-LAB engine facade", "scope 3 data of the laboratory", ("lab_chain.build_scene", "lab_chain.echo_envelope_window", "dsp_radar.doppler_exact", "dsp_radar.beat_frequency")),
)

_S3_INTERPRETATION = (
    "Modes. In ISOLATED mode the propagation is studied with the canonical standard upstream blocks and YOUR targets; in INTEGRATED mode your generator and transmitter feed it. A change of a target (scope 4 controls) moves this scope and everything after it.",
    "Change the range: the delay 2R/c, the frequency offset S tau and the beat follow in proportion; the power density at the target falls as R^-2 and the echo density as R^-4.",
    "Change the velocity: only a Doppler shift -2v/lambda is added and the delay drifts; the amplitude is unchanged to zeroth order in v/c. Receding lowers the echo frequency.",
    "Change the oscillation: the mechanical frequency f_m is not the Doppler frequency; the Doppler frequency swings at f_m with peak 2 (2 pi f_m x_r)/lambda, which for a millimetre-scale motion is far below the mean offset S tau. The range term 2 S x_r / c of -S tau(t) does not depend on f_m, whereas the Doppler term grows with it: their ratio is S / (2 pi f_m f_c), about 8 at f_m = 0.2 Hz at laboratory class (about 11 on the scaled scene), equal to 1 near f_m = S / (2 pi f_c) = 1.7 Hz at laboratory class. At the laboratory-class f_m = 0.2 Hz the range term is therefore about 8 times the Doppler term (about 11 times on the scaled scene at its own f_m = 2 Hz); the Doppler term dominates only above the crossover f_m = S / (2 pi f_c), about 1.7 Hz at laboratory class (about 21 Hz on the scaled scene).",
    "Change the carrier (scope 1): lambda changes, so the Doppler shift and the phase excursion 4 pi x_r/lambda change; the delay and S tau do not.",
    "Change the EIRP, the pattern or the cross-section: only the amplitudes move; delay, offset and Doppler are untouched.",
    "Change c (scaled scene): every delay and the wavelength rescale; the structure is the same.",
    "Loss: there is no separate propagation-loss control, because the engine has no propagation-loss model beyond free space (an explicit GAP, not a hidden zero). The only loss is the free-space spreading of the two legs, set by the range, the cross-section and the EIRP, and it is shown per target as the one-way factor 4 pi R^2 and the two-way factor (4 pi R^2)^2; atmospheric attenuation is not modelled and no loss bound is invented.",
    "One value per field: the target fields belong to scope 4. Here the distance is a MIRROR of scope 4's control (same widget, unit and range), the angles are mirrored while a transmit pattern makes them inputs of this block, and motion, velocity, oscillation, reflection, cross-section and enabled are read-only linked rows: edit them in scope 4.",
    "Refusals are results: a delay model other than exact or any clutter request is REFUSED by name and the blocks after it are NOT_EVALUATED; nothing is substituted.",
    "Experiments to try are listed in EXPERIMENTS (double the range, a receding target, a larger oscillation, the scaled scene, two refusals).",
)

_S3_LIMITATIONS = (
    "Free space, one path per target, a non-dispersive medium, point targets, monostatic geometry, radar at rest, one polarization; no multipath, no clutter (DEFERRED, REFUSED by name), no atmospheric loss.",
    "Far-field model: the spreading laws and the pattern are valid beyond the far-field distance of the antenna; the model has no sizes of its own and cannot check it.",
    "The reflection factor and the cross-section are constants (no aspect, frequency or fluctuation dependence); sigma = |Gamma|^2 sigma_ref is a definition of this project.",
    "Amplitudes use the range equation at the range of reflection, zeroth order in v/c; the first-order Doppler quoted in the text differs from the engine's exact factor by a relative error of the order of v/c at the same frequency, and, evaluated at the nominal wavelength c/f_min on a chirp, by up to (f_max - f_min)/f_max more.",
    "The plotted quantity is an aperture-plane wave relative to the transmitted phase, not a received voltage, an IF signal or a detection.",
    "Instants near a waveform segment boundary are uncertain and left as gaps; the numerical delay precision degrades for instants very large against the delay.",
    "Target distances, speeds and cross-sections are EXAMPLES; only the 0.2 Hz oscillation frequency is the researcher's case.",
)

_S3_ASSUMPTIONS = (
    "Lossless free space with constant propagation speed c; the wave travels out and back at the same speed (monostatic).",
    "Point target with a constant complex reflection factor Gamma (|Gamma| <= 1) and a reference cross-section sigma_ref; sigma = |Gamma|^2 sigma_ref.",
    "The transmitter has been on for all time (no turn-on transient); the radar is at rest.",
    "Exact retarded-time delay; v > 0 is RECEDING; f_D = -2v/lambda to first order; the echo phase is -4 pi R / lambda.",
    "Spreading is spherical: Q_t = EIRP/(4 pi R^2) and Q_b = sigma Q_t/(4 pi R^2) in the far field.",
    "Echoes of several targets add as complex fields (superposition); each has its own delay, amplitude and phase.",
)

SCOPE_3 = _typeset(ScopeText(
    S3_ID, "B3", "Scope 3 - Propagation",
    objective=("See what free-space propagation does to the transmitted signal: a delay of 2R/c, a phase shift, a spreading loss that is applied once on each leg, and a frequency shift when the target moves; "
               "and learn never to count the round trip twice.",),
    question=("When I move or accelerate a target (scope 4 owns the target; its distance is mirrored here), or change the carrier, the EIRP or the propagation speed, how do the delay, the power and the frequency of the returning echo change, and what is the difference between the transmitted and the returning frequency at every instant?",),
    equations=_S3_EQUATIONS, derivations=_S3_DERIVATIONS, units=_S3_UNITS, assumptions=_S3_ASSUMPTIONS,
    validity=tuple(c.sentence() for c in _S3_CONDITIONS), correspondence=_S3_CORRESPONDENCE, interpretation=_S3_INTERPRETATION, limitations=_S3_LIMITATIONS,
    references=_S3_REFERENCES, plots=_S3_PLOTS))

# ====================================================================================================== registries (the public tables)
SCOPE_TEXTS = MappingProxyType({S1_ID: SCOPE_1, S2_ID: SCOPE_2, S3_ID: SCOPE_3})
CONDITIONS = MappingProxyType({S1_ID: _S1_CONDITIONS, S2_ID: _S2_CONDITIONS, S3_ID: _S3_CONDITIONS})
DERIVED = MappingProxyType({S1_ID: _S1_DERIVED, S2_ID: _S2_DERIVED, S3_ID: _S3_DERIVED})
CONTROL_EFFECTS = MappingProxyType({S1_ID: _S1_EFFECTS, S2_ID: _S2_EFFECTS, S3_ID: _S3_EFFECTS})
EXPERIMENTS = MappingProxyType({S1_ID: _S1_EXPERIMENTS, S2_ID: _S2_EXPERIMENTS, S3_ID: _S3_EXPERIMENTS})
SYMBOL_FIELDS = MappingProxyType({S1_ID: S1_SYMBOL_FIELDS, S2_ID: S2_SYMBOL_FIELDS, S3_ID: S3_SYMBOL_FIELDS})
PLOT_IDS = MappingProxyType({S1_ID: (S1_PLOT_FREQ, S1_PLOT_SIGNAL, S1_PLOT_SPECTRUM), S2_ID: (S2_PLOT_SIGNALS, S2_PLOT_SPECTRA, S2_PLOT_PATTERN),
                             S3_ID: (S3_PLOT_SIGNALS, S3_PLOT_POWER, S3_PLOT_FREQ)})
# the fields each scope documents (a test checks that EVERY field of the owning block has a ControlEffect: no undocumented control)
SCOPE_FIELD_PREFIXES = MappingProxyType({S1_ID: ("generator.",), S2_ID: ("tx.",), S3_ID: ("propagation.",)})
__all__ = ["SCOPE_1", "SCOPE_2", "SCOPE_3", "SCOPE_TEXTS", "SCOPE_IDS", "SCOPE_BLOCKS", "PLOT_IDS", "CONDITIONS", "DERIVED", "CONTROL_EFFECTS", "EXPERIMENTS", "SYMBOL_FIELDS",
           "CheckedEquation", "ValidityCondition", "ConditionResult", "ControlEffect", "Experiment", "DerivedSpec", "evaluate_equation", "evaluate_expression", "evaluate_validity",
           "scope_variables", "derived_values", "get_scope_text", "scope_text_of_plot", "plot_text", "equations_of", "validate_all", "long_quotations", "all_strings",
           "control_effect", "experiment_state", "condition_chip_status", "validity_html", "eirp_consistency_tolerance", "S3_LINKED_FIELDS"]


def _released_view(scope: ScopeText) -> ScopeText:
    """I1 (C3-RV-01): the text the panel shows for the CURRENT value of the boresight release switch. Scope 2 with the switch off (a rollback) states the named refusal in its orientation
    sentences; every other case is the module constant itself."""
    if scope.scope_id == S2_ID and not L.BORESIGHT_ROTATION_RELEASED:
        return _scope2_rollback()
    return scope


def get_scope_text(scope_id: str) -> ScopeText:
    if scope_id not in SCOPE_TEXTS:
        raise LabRefusal("scope_id", f"unknown scope {scope_id!r} (known: {SCOPE_IDS})")
    return _released_view(SCOPE_TEXTS[scope_id])


def scope_text_of_plot(plot_id: str) -> ScopeText:
    for t in SCOPE_TEXTS.values():
        if any(p.plot_id == plot_id for p in t.plots):
            return _released_view(t)
    raise LabRefusal("plot_id", f"no scope of scopes 1-3 has the plot {plot_id!r}")


def plot_text(plot_id: str) -> PlotText:
    return scope_text_of_plot(plot_id).plot(plot_id)


def equations_of(scope_id: str) -> tuple:
    return tuple(e for e in get_scope_text(scope_id).equations if isinstance(e, CheckedEquation))


_TARGET_ID_RE = re.compile(r"^targets\[[^\]]+\]\.")


def control_effect(path: str) -> ControlEffect:
    """The documented ControlEffect of a lab_core field path (the path of one target, 'targets[t3].range_m', is looked up as 'targets[*].range_m'); the text of a ControlSpec tooltip.
    Refused (parameter 'path') when no scope of scopes 1-3 documents the control."""
    key = _TARGET_ID_RE.sub("targets[*].", path)
    if not L.BORESIGHT_ROTATION_RELEASED:                # I1 (C3-RV-01): a rollback of the boresight release states the named refusal in the two boresight effects
        for e in _BORESIGHT_EFFECTS[False]:
            if e.path == key:
                return e
    for effects in CONTROL_EFFECTS.values():
        for e in effects:
            if e.path == key:
                return e
    raise LabRefusal("path", f"no ControlEffect is documented for {path!r} in scopes 1-3")


def experiment_state(scope_id: str, key: str):
    """The LabState of an experiment: the base scale preset with the experiment's edits applied atomically (lab_core.set_fields)."""
    for e in EXPERIMENTS[get_scope_text(scope_id).scope_id]:
        if e.key == key:
            return L.set_fields(L.default_state(e.base), dict(e.set))
    raise LabRefusal("experiment", f"scope {scope_id!r} has no experiment {key!r} (known: {[e.key for e in EXPERIMENTS[scope_id]]})")


# the project vocabulary of lab_ui.chip_html for a verdict: a HARD failure is a REFUSAL of the engine, a failed MODEL condition withdraws the description (NOT_EVALUATED: the statement is not
# supported), an ADVISORY (policy) condition is DERIVED_CONDITIONAL and never SUPPORTED: nothing here is certified
_CHIP = MappingProxyType({("SATISFIED", "HARD"): "SUPPORTED", ("SATISFIED", "MODEL"): "MODEL", ("SATISFIED", "ADVISORY"): "DERIVED_CONDITIONAL",
                          ("NOT_SATISFIED", "HARD"): "REFUSED", ("NOT_SATISFIED", "MODEL"): "NOT_EVALUATED", ("NOT_SATISFIED", "ADVISORY"): "NOT_EVALUATED"})


def condition_chip_status(result: ConditionResult) -> str:
    if result.status == "NOT_APPLICABLE":
        return "INFO"
    if result.status == "NOT_EVALUATED":
        return "NOT_EVALUATED"
    return _CHIP[(result.status, result.kind)]


def validity_html(results) -> str:
    """The evaluated validity conditions of a scope as one HTML table (chip in the project vocabulary, the condition, its value and, when it fails, what follows)."""
    rows = []
    for r in results:
        chip = _chip_html(condition_chip_status(r), r.kind.lower())
        val = "" if r.value is None or not isinstance(r.value, (int, float)) else f" ({r.value:.6g} {html.escape(r.value_unit)})".replace(" )", ")")
        why = f"<br><i>{html.escape(r.reason)}</i>" if r.reason else ""
        rows.append(f"<tr><td style='padding:2px 6px;vertical-align:top'>{chip}</td><td style='padding:2px 6px'>{html.escape(r.name)}{val}{why}</td></tr>")
    return f"<table class='lab-validity'>{''.join(rows)}</table>"


def validate_all() -> list:
    """Every problem of the three scope texts: lab_ui's own checks plus the data contract of this module (an empty list means consistent): plot ids as published,
    unique equation keys, RELATION equations with an expression and DEFINITION ones without, condition kinds and statuses, long quotations."""
    out = []
    keys = []
    for sid, t in SCOPE_TEXTS.items():
        out.extend(f"{sid}: {p}" for p in check_scope_text(t))
        if t.block != SCOPE_BLOCKS[sid]:
            out.append(f"{sid}: block {t.block} != {SCOPE_BLOCKS[sid]}")
        if tuple(p.plot_id for p in t.plots) != PLOT_IDS[sid]:
            out.append(f"{sid}: plot ids differ from PLOT_IDS")
        for e in t.equations:
            if not isinstance(e, CheckedEquation):
                out.append(f"{sid}: equation {e.label!r} is not a CheckedEquation")
                continue
            keys.append(e.key)
            if e.status not in EQUATION_STATUSES:
                out.append(f"{sid}: equation {e.key}: status {e.status!r}")
            if (e.status == "RELATION") != bool(e.expr):
                out.append(f"{sid}: equation {e.key}: RELATION needs an expression, DEFINITION must not have one")
        for c in CONDITIONS[sid]:
            if c.kind not in CONDITION_KINDS:
                out.append(f"{sid}: condition {c.key}: kind {c.kind!r}")
        for s in all_strings(t):
            for q in long_quotations(s):
                out.append(f"{sid}: a quotation of more than 15 words: {q[:40]}...")
    dup = sorted({k for k in keys if keys.count(k) > 1})
    if dup:
        out.append(f"duplicate equation keys {dup}")
    return out

