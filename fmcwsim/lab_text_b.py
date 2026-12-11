"""A1b - PEDAGOGICAL CONTENT AS DATA for scopes 4 (targets), 5 (reception RX) and 6 (mixer and I/Q) of the FMCW EduSim laboratory. SYNTHETIC.

NO scientific computation lives here. This module holds TEXT (objective, question, equations, derivations, units, assumptions, limitations, references, the seven-item explanation of
every plot), the VALIDITY CONDITIONS of each scope as machine-checkable predicates (name + formula + the lab fields they read; display arithmetic on a `LabState`, no widgets) and the
per-control description of what changes downstream. The data classes are those of `fmcwsim.lab_ui` (`ScopeText`, `PlotText`, `Equation`, `Derivation`, `UnitRow`, `Correspondence`,
`Reference`); `lab_ui` exports all of them, so no fallback classes are defined here.

Public API (stable once tested):
  SCOPE_4, SCOPE_5, SCOPE_6, SCOPE_TEXTS {'B4','B5','B6' -> ScopeText}, SCOPE_IDS, PLOT_IDS {block -> plot ids}, scope_text(block), plot_text(plot_id), all_plot_texts(),
  scope_header_widget(block), plot_explanation_widget(plot_id)              (widgets: need ipywidgets, delegated to lab_ui)
  ValidityPredicate / PredicateRow / PredicateResult, VALIDITY_PREDICATES {block -> predicates}, validity_predicates(block), evaluate_validity(block, state) -> tuple of PredicateResult,
  worst_status(results), validity_html(results), rel_status(value, limit, relation, margin)
  ControlEffect, CONTROL_EFFECTS {block -> effects}, control_effects(block), control_effect(path), effect_invalidation(path, mode)
  Experiment, EXPERIMENTS {block -> experiments}, experiments_html(block)
  oscillation_figures(state), image_rejection(state), band_centre_hz(state)    (readouts through fmcwsim objects: motion_target.LaboratoryOscillationCase, iq.image_ratio)
  check_all() -> list of problems (empty = consistent)

SIGNED CONVENTIONS (project): R(t) radar-target range, v = dR/dt > 0 RECEDING; Doppler f_D = -2 v / lambda; complex beat f_b = f_echo - f_TX = -S tau + f_D; the I/Q line is at +f_b; echo
phase = -4 pi R / lambda. Oscillation R(t) = R_mean + x_r sin(2 pi f_m (t - t_ref) + phi_m): the mechanical frequency f_m is NOT the Doppler frequency.
Literature: paraphrase + source + page numbers only (docs/THEORY_SOURCES.md, build_ext/lit_a, build_ext/lit_b); no text, page or figure is copied. Notes: build_lab/A1b_text/IMPLEMENTATION_NOTES.md.
"""
from __future__ import annotations

import html
import importlib
import math
import re
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np

from . import antenna_pattern as _ap
from . import dsp_radar as _dr
from . import ext_reference as _er
from . import iq as _iq
from . import lab_core as L
from . import mixer as _mx
from . import motion_target as _mt
from . import receiver as _rx
from . import rx_chain as _rc
from . import rx_noise_time as _rnt
from . import lab_ui as U
from .lab_core import LabRefusal

LABEL = "SYNTHETIC"
BLOCKS_B = ("B4", "B5", "B6")
SCOPE_IDS = MappingProxyType({"B4": "scope4_targets", "B5": "scope5_rx", "B6": "scope6_mixer_iq"})
CHECK_STATUSES = _er.CHECK_STATUSES                                # ('OK', 'MARGINAL', 'VIOLATED', 'NOT_EVALUATED'): the project vocabulary of the observation / sampling checks
BASES = ("EXACT", "DERIVED", "PROJECT_CONVENTION", "ADVISORY")
UNITS = MappingProxyType({"value": "unit of the row", "limit": "unit of the row", "status": "1", "reads": "lab field paths"})
KINDS = MappingProxyType({"predicate": "indicator", "value": "deterministic_value (display arithmetic on the lab state)", "limit": "parameter (a stated condition)",
                          "text": "representation (teaching content)"})
CONVENTIONS = MappingProxyType({
    "signs": L.CONVENTIONS["signs"], "oscillation": L.CONVENTIONS["oscillation"],
    "statuses": "OK: inside the stated condition; MARGINAL: inside by less than the stated margin; VIOLATED: outside; NOT_EVALUATED: not computable (or not applicable) for this configuration",
    "predicates": "a predicate is a stated CONDITION evaluated on the lab state; it certifies nothing; OK is not a validity certificate, VIOLATED names what is not guaranteed",
    "references": "paraphrase + source + page numbers only; PDF page numbers of the library copies (Richards has no printed page numbers)"})
VALIDITY_NOTE = ("SYNTHETIC. Teaching text and display arithmetic only; the numbers shown by the predicates are evaluated on the displayed configuration and are EXAMPLES; laboratory values are "
                 "UNKNOWN (only the 0.2 Hz oscillation frequency is the researcher's case); nothing is certified; clutter is DEFERRED (REFUSED by name).")
SCOPE = ("teaching content of scopes 4-6 (targets, reception, mixer and I/Q): equations, derivations, units, assumptions, validity predicates, control effects, references, the seven-item "
         "explanation of each plot; no numerical engine, no estimator")


# ====================================================================================================== predicate infrastructure
_TARGET_FIELDS = frozenset(L.TargetSpec.specs())
_COMPOSITE = MappingProxyType({"peak_speed_mps": ("motion", "velocity_mps", "osc_frequency_hz", "osc_amplitude_m"), "max_range_m": ("motion", "range_m", "osc_amplitude_m"),
                               "reflection": ("reflection_mag", "reflection_phase_rad")})


def generic_path(path: str) -> str:
    """'targets[t1].range_m' -> 'targets[*].range_m' (every other path unchanged)."""
    return re.sub(r"^targets\[[^\]]*\]\.", "targets[*].", path)


class _TargetView:
    """One enabled target as seen by a predicate: attribute reads are recorded as 'targets[*].<field>' (composite properties record the fields they derive from)."""

    def __init__(self, spec, reader):
        object.__setattr__(self, "_spec", spec)
        object.__setattr__(self, "_reader", reader)

    @property
    def id(self) -> str:
        return self._spec.id

    def __getattr__(self, name):
        if name in _COMPOSITE:
            self._reader.use(*(f"targets[*].{n}" for n in _COMPOSITE[name]))
        elif name in _TARGET_FIELDS:
            self._reader.use(f"targets[*].{name}")
        else:
            raise AttributeError(name)
        return getattr(self._spec, name)


class _Reader:
    """Read-only access to a LabState that RECORDS the lab field paths read (the `reads` of a predicate are tested against `seen`)."""

    def __init__(self, state):
        if not isinstance(state, L.LabState):
            raise LabRefusal("state", f"must be a lab_core.LabState, got {type(state).__name__}")
        self._state = state
        self.seen = set()

    @property
    def state(self):
        return self._state

    def use(self, *paths):
        self.seen.update(paths)

    def get(self, path: str):
        self.seen.add(generic_path(path))
        return L.get_field(self._state, path)

    def targets(self) -> tuple:
        return tuple(_TargetView(t, self) for t in self._state.targets.enabled)


_GEN_FIELDS = ("generator.kind", "generator.f0_hz", "generator.bandwidth_hz", "generator.chirp_s", "generator.idle_s", "generator.sfcw_step_hz", "generator.sfcw_n_steps",
               "generator.sfcw_t_step_s")


def _gen(r: _Reader):
    """The generator block (f_max_hz, t_rep_s and the slope are derived from the fields in _GEN_FIELDS)."""
    r.use(*_GEN_FIELDS)
    return r.state.generator


def rel_status(value: float, limit: float, relation: str, margin=None) -> str:
    """Status of 'value <relation> limit' with the semantics of ext_reference (project vocabulary). '<=': OK / VIOLATED. '<': OK below half the limit, MARGINAL below the limit,
    VIOLATED otherwise. '>': OK / VIOLATED (strict). '>=': OK from `margin` (default: the limit itself), MARGINAL between the limit and the margin, VIOLATED below the limit.
    Non-finite value or limit: NOT_EVALUATED."""
    if not (math.isfinite(value) and math.isfinite(limit)):
        return "NOT_EVALUATED"
    if relation == "<=":
        return "OK" if value <= limit else "VIOLATED"
    if relation == "<":
        if value < limit:
            return "OK" if value < 0.5 * limit else "MARGINAL"
        return "VIOLATED"
    if relation == ">":
        return "OK" if value > limit else "VIOLATED"
    if relation == ">=":
        rec = limit if margin is None else margin
        return "OK" if value >= rec else ("MARGINAL" if value >= limit else "VIOLATED")
    raise LabRefusal("relation", f"must be one of '<', '<=', '>', '>=', got {relation!r}")


_SEVERITY = MappingProxyType({"OK": 0, "MARGINAL": 1, "NOT_EVALUATED": 2, "VIOLATED": 3})


def worst_status(results) -> str:
    """The most severe status of PredicateResult objects (or of status strings): VIOLATED > NOT_EVALUATED > MARGINAL > OK; an empty collection is NOT_EVALUATED."""
    sts = [getattr(x, "status", x) for x in results]
    if not sts:
        return "NOT_EVALUATED"
    return max(sts, key=lambda s: _SEVERITY[s])


@dataclass(frozen=True)
class PredicateRow:
    """One evaluated instance of a predicate (one target, one stage, one side ...): `subject`, `value` and `limit` in `unit`, the `relation` 'value <relation> limit', `status` in
    CHECK_STATUSES and a short `note`."""
    subject: str
    value: float
    limit: float
    relation: str
    unit: str
    status: str
    note: str = ""


@dataclass(frozen=True, eq=False)
class PredicateResult:
    """A validity predicate evaluated on one LabState (kind 'indicator'). `applicable` False: the condition does not concern this configuration (status NOT_EVALUATED, `message` says
    why); `basis`: EXACT | DERIVED | PROJECT_CONVENTION | ADVISORY (what the condition rests on). Nothing is certified."""
    pid: str
    name: str
    formula: str
    reads: tuple
    basis: str
    status: str
    applicable: bool
    rows: tuple
    message: str
    seen: tuple = ()
    units: MappingProxyType = UNITS
    kinds: MappingProxyType = KINDS
    conventions: MappingProxyType = CONVENTIONS
    validity_note: str = VALIDITY_NOTE
    label: str = LABEL
    scope: str = SCOPE


@dataclass(frozen=True, eq=False)
class ValidityPredicate:
    """name + formula + the lab fields it reads + an evaluator. `reads` are lab field paths ('targets[*].range_m' stands for the field of every enabled target); a test checks that the
    evaluator never reads a field that is not declared and that every declared field is read in some configuration. `meaning` says what fails when the condition is violated."""
    pid: str
    name: str
    formula: str
    reads: tuple
    basis: str
    meaning: str
    fn: object = field(repr=False)

    def __post_init__(self):
        if self.basis not in BASES:
            raise LabRefusal("basis", f"must be one of {BASES}, got {self.basis!r}")

    def evaluate(self, state) -> PredicateResult:
        r = _Reader(state)
        rows, message, applicable = self.fn(r)
        rows = tuple(rows)
        st = worst_status(rows) if (rows and applicable) else "NOT_EVALUATED"
        return PredicateResult(self.pid, self.name, self.formula, self.reads, self.basis, st, bool(applicable), rows, message, seen=tuple(sorted(r.seen)))

    def statement(self) -> str:
        """The plain-text line of the scope's validity list: name, formula, reads, basis."""
        return f"{self.name}: {self.formula}  [reads: {', '.join(self.reads)}; basis: {self.basis}]  {self.meaning}"


def _c(r: _Reader) -> float:
    return r.get("propagation.c_mps")


def _t_obs(r: _Reader) -> float:
    return r.get("record.n_samples") / r.get("record.fs_hz")


def _min_range_m(r: _Reader, t) -> float:
    """The smallest range a target reaches inside the record [t0, t0 + T_obs]."""
    if t.motion == "constant_velocity":
        t0 = r.get("record.t0_s")
        t1 = t0 + _t_obs(r)
        return min(t.range_m + t.velocity_mps * t0, t.range_m + t.velocity_mps * t1)
    if t.motion == "oscillating":
        return t.range_m - t.osc_amplitude_m
    return t.range_m


def _lam_min(r: _Reader, g) -> float:
    """The smallest wavelength of the generator band, c / f_max (the demanding case of the sampling and unwrapping rules)."""
    return _c(r) / g.f_max_hz


# ---------------------------------------------------------------------------------------------------- scope 4 predicates
def _p_range_nonneg(r):
    rows = []
    for t in r.targets():
        lo = _min_range_m(r, t)
        rows.append(PredicateRow(t.id, lo, 0.0, ">=", "m", rel_status(lo, 0.0, ">="), f"{t.motion}: the smallest range reached in the record"))
    if not rows:
        return (), "no enabled target", False
    return rows, "", True


def _p_speed_below_c(r):
    c = _c(r)
    rows = [PredicateRow(t.id, t.peak_speed_mps / c, 1.0, "<", "1", rel_status(t.peak_speed_mps / c, 1.0, "<"), f"peak speed {t.peak_speed_mps:.6g} m/s over c") for t in r.targets()]
    if not rows:
        return (), "no enabled target", False
    return rows, "", True


def _p_periods(r):
    t_obs = _t_obs(r)
    rows = []
    for t in r.targets():
        if t.motion != "oscillating":
            continue
        n = t.osc_frequency_hz * t_obs
        rows.append(PredicateRow(t.id, n, _er.MIN_PERIODS, ">=", "periods", rel_status(n, _er.MIN_PERIODS, ">=", _er.REC_PERIODS), f"T_obs = {t_obs:.6g} s; recommended {_er.REC_PERIODS:g}"))
    if not rows:
        return (), "no enabled oscillating target", False
    return rows, "", True


def _slow_time_s(r, g) -> float:
    """The slow-time interval of the waveform family: the record sample interval for CW, the repetition period for the swept / stepped families."""
    if g.kind == "cw":
        return 1.0 / r.get("record.fs_hz")
    return g.t_rep_s


def _p_unwrap(r):
    g = _gen(r)
    lam, ts = _lam_min(r, g), _slow_time_s(r, g)
    rows = []
    for t in r.targets():
        v = t.peak_speed_mps
        step = 4.0 * math.pi * v * ts / lam
        rows.append(PredicateRow(t.id, step, math.pi, "<", "rad", rel_status(step, math.pi, "<"), f"slow-time interval {ts:.6g} s, lambda_min {lam:.6g} m"))
    if not rows:
        return (), "no enabled target", False
    return rows, "", True


def _pattern_size(r, side):
    """The largest dimension [m] of the aperture pattern selected on `side` ('tx' / 'rx'), or None (pattern 'none'). Only the dimensions of the SELECTED pattern are read."""
    pat = r.get(f"{side}.pattern")
    if pat == "rectangular_aperture":
        return max(r.get(f"{side}.pattern_width_m"), r.get(f"{side}.pattern_height_m"))
    if pat == "circular_aperture":
        return r.get(f"{side}.pattern_diameter_m")
    return None


def _aperture_sizes(r, sides) -> list:
    """[(side, d)] of the DECLARED apertures of `sides`: on the receive side the LARGER of the declared size (rx.aperture_size_m) and the selected receive pattern's largest
    dimension (B2p-REV-01 / B2x: both describe the receive aperture; the larger gives the conservative far-field distance 2 d^2 / lambda); on the transmit side the selected
    transmit pattern's largest dimension. A side with neither is not declared (never inferred from the gain)."""
    out = []
    if "rx" in sides:
        ds = [d for d in (r.get("rx.aperture_size_m"), _pattern_size(r, "rx")) if d is not None]
        if ds:
            out.append(("rx", max(ds)))
    if "tx" in sides:
        d = _pattern_size(r, "tx")
        if d is not None:
            out.append(("tx", d))
    return out


def _engine_rx_size(r):
    """B2x fix pass 1 (B2x-REV-01): (built, d) with d the receive aperture size the lab's B5 ENGINE port is given, i.e. `lab_chain.build_receive_antenna(state).aperture_size_m`
    (the ReceiveAntennaConfig with which the engine computes the indicator out_of_domain_any shown in the scope-5 derived quantities). It is ASKED of the lab_chain builder, never
    re-derived here, so the note it feeds disappears by itself once that mapping passes the receive pattern's size to the engine. (False, None) when the builder refuses the state:
    then B5 does not run and there is no engine indicator to compare with. Builds a configuration object only (no engine run)."""
    chain = importlib.import_module(".lab_chain", package=__package__)
    try:
        return True, chain.build_receive_antenna(r.state).aperture_size_m
    except LabRefusal:
        return False, None


def _engine_size_note(d, built, d_engine) -> str:
    """The row-note suffix of a receive row whose size d is NOT the size the engine port is given (B2x-REV-01); '' when they agree or the builder refused the state."""
    if not built or d_engine == d:
        return ""
    given = "no receive aperture size (rx.aperture_size_m None)" if d_engine is None else f"d = {d_engine:.6g} m (rx.aperture_size_m)"
    return (f"; the engine indicator out_of_domain_any of the scope-5 derived quantities is given {given}, not this d, so it does not judge this far field "
            "(a False there is not a far-field verdict)")


# B2x fix pass 2 (B2x-REV-01, downstream impact): the engine masks the IF samples it judges out of domain with the SAME receive size it records for out_of_domain_any, and
# scopes 7-9 consume that masked record (lab_chain B7 `masked` / `n_masked`, the B7 beat estimate, the B8 codes, the B9 displacement). So on a receive row that is VIOLATED
# while the engine is given another (or no) size, those results are NOT masked for this near field. Appended only to such a row (an OK row would not be masked either way).
_DOWNSTREAM_NOTE = ("; the engine also masks the IF record of scopes 7-9 (B7 masked samples and beat estimate, B8 ADC codes, B9 displacement) with that size, so this near field "
                   "does NOT mask them: their EVALUATED results for this state lie outside the model's validity (with this d declared as rx.aperture_size_m the engine masks "
                   "the affected IF samples instead)")


def _far_field_rows(r, sides) -> tuple:
    g = _gen(r)
    c = _c(r)
    ts = list(r.targets())
    if not ts:
        return (), "no enabled target", False
    v_pk = max(t.peak_speed_mps for t in ts)
    if not v_pk < c:
        return (), "peak speed >= c: the far-field frequency f_hi is undefined (see the speed predicate)", False
    f_hi = g.f_max_hz * (c + v_pk) / (c - v_pk)
    lam_hi = c / f_hi
    decl = _aperture_sizes(r, sides)
    if not decl:
        which = "receive or transmit" if "tx" in sides else "receive"
        return (), (f"no aperture size declared (no rx.aperture_size_m and no {which} aperture pattern selected): the far-field indicator is NOT_EVALUATED "
                    "(it is never inferred from the gain)"), False
    rows = []
    extra = {side: (_engine_size_note(d, *_engine_rx_size(r)) if side == "rx" else "") for side, d in decl}
    for t in ts:
        rmin = _min_range_m(r, t)
        for side, d in decl:
            thr = max(2.0 * d * d / lam_hi, _rx.N_LAMBDA * lam_hi)
            stt = rel_status(rmin, thr, ">=")
            down = _DOWNSTREAM_NOTE if (extra[side] and stt == "VIOLATED") else ""
            rows.append(PredicateRow(f"{t.id}/{side}", rmin, thr, ">=", "m", stt, f"d = {d:.6g} m, lambda(f_hi) = {lam_hi:.6g} m" + extra[side] + down))
    return rows, "", True


def _p_far_field(r):
    return _far_field_rows(r, ("rx", "tx"))


def _p_far_field_rx(r):
    return _far_field_rows(r, ("rx",))


def _engine_pattern(p_kind, w, h, d, lam):
    if p_kind == "rectangular_aperture":
        return _ap.RectangularAperturePattern(w, h, lam)
    return _ap.CircularAperturePattern(d, lam)


def _direction_rows(r, sides, block) -> tuple:
    """C2b (C1 residual sci-C1-R01): the direction of each enabled target judged in the ANTENNA frame of each selected pattern, i.e. with its boresight orientation (the L-PATTERN-DIRECTION
    rule of lab_core: AntennaPattern.is_valid_direction(Orientation.to_antenna_frame(u)); engine calls only). The row value is |azimuth| in the antenna frame (the radar-frame azimuth when the
    boresight is 0 / 0: the pre-C2b row exactly). In ISOLATED mode the panel block `block` runs on lab_core.canonical_state: a side replaced there by the canonical block is NOT the one the
    block uses, so its rows are NOT_EVALUATED with that statement (they describe no computed result)."""
    ts = list(r.targets())
    r.use("propagation.c_mps", "generator.f0_hz")
    seen_state = L.canonical_state(r.state, block)                     # what the block runs on (the state itself in integrated mode); 'mode' / 'active_block' are meta, not lab fields
    lam = L.pattern_wavelength_m(seen_state)                           # C2b-RV-02: the wavelength the block builds its patterns at (canonical generator in ISOLATED mode)
    rows, any_pattern = [], False
    for side in sides:
        kind = r.get(f"{side}.pattern")
        if kind == "none":
            continue
        any_pattern = True
        bo_az, bo_el = r.get(f"{side}.boresight_azimuth_deg"), r.get(f"{side}.boresight_elevation_deg")
        try:
            pat = _engine_pattern(kind, r.get(f"{side}.pattern_width_m"), r.get(f"{side}.pattern_height_m"), r.get(f"{side}.pattern_diameter_m"), lam)
        except _ap.PatternRefusal as exc:
            rows.append(PredicateRow(side, math.nan, math.nan, "<=", "deg", "NOT_EVALUATED", f"pattern not constructible ({exc})"))
            continue
        used = getattr(seen_state, side)
        if used != getattr(r.state, side):
            for t in ts:
                rows.append(PredicateRow(f"{t.id}/{side}", math.nan, 90.0, "<=", "deg", "NOT_EVALUATED",
                                         f"ISOLATED study of {block}: the block runs on the CANONICAL {side} block (pattern {used.pattern!r}), not on this {kind.replace('_', ' ')}; "
                                         f"this row describes no computed result (lab_core.canonical_state)"))
            continue
        ori = L.antenna_orientation(getattr(r.state, side))              # None at boresight 0 / 0 (or no pattern): the radar frame is the antenna frame
        for t in ts:
            az = t.azimuth_deg
            el = t.elevation_deg
            u = _ap.direction_from_angles(math.radians(az), math.radians(el))
            if ori is None:
                ok = bool(pat.is_valid_direction(u))
                rows.append(PredicateRow(f"{t.id}/{side}", abs(az), 90.0, "<=", "deg", "OK" if ok else "VIOLATED", f"validity of the {kind.replace('_', ' ')}: {pat.validity}"))
                continue
            u_a = np.asarray(ori.to_antenna_frame(u), dtype=float)
            az_a, _el_a = _ap.angles_from_direction(u_a)
            ok = bool(pat.is_valid_direction(u_a))
            off = math.degrees(float(_ap.PlacedAntenna(pat, ori).off_boresight_angle(u)))
            rows.append(PredicateRow(f"{t.id}/{side}", abs(math.degrees(float(az_a))), 90.0, "<=", "deg", "OK" if ok else "VIOLATED",
                                     f"antenna frame of the rotated {side} boresight ({bo_az:.6g} deg az, {bo_el:.6g} deg el): azimuth {math.degrees(float(az_a)):.6g} deg, {off:.6g} deg off the "
                                     f"boresight; validity of the {kind.replace('_', ' ')}: {pat.validity}"))
    if not any_pattern:
        return (), "no pattern selected on these sides: the angles do not enter any signal", False
    if not rows:
        return (), "no enabled target", False
    return rows, "", True


def _p_direction(r):
    return _direction_rows(r, ("tx", "rx"), "B4")


def _p_direction_rx(r):
    return _direction_rows(r, ("rx",), "B5")


# ---------------------------------------------------------------------------------------------------- scope 5 predicates
def _p_noise_band(r):
    if not r.get("rx.noise_enabled"):
        return (), "the Stage 4 noise budget is not declared (rx.noise_enabled is False)", False
    g = _gen(r)
    bn = r.get("rx.noise_bandwidth_hz")
    exc = (g.f_max_hz - g.f0_hz)
    return [PredicateRow("budget", bn, exc, ">=", "Hz", rel_status(bn, exc, ">="), f"frequency excursion of the {g.kind} generator; a smaller B_n flags the SNR as out of band at some instants")], "", True


def _p_chain_gain(r):
    lna, cab = r.get("rx.lna_gain_db"), -r.get("rx.cable_loss_db")
    lim, cum_lim = _rc.STAGE_GAIN_DB_MAX, _rc.CUMULATIVE_GAIN_DB_MAX
    rows = [PredicateRow("LNA", abs(lna), lim, "<=", "dB", rel_status(abs(lna), lim, "<="), "per-stage power gain"),
            PredicateRow("cable", abs(cab), lim, "<=", "dB", rel_status(abs(cab), lim, "<="), "per-stage power gain (a loss is a negative gain)"),
            PredicateRow("LNA+cable", abs(lna + cab), cum_lim, "<=", "dB", rel_status(abs(lna + cab), cum_lim, "<="), "partial cascade gain")]
    z = r.get("rx.reference_impedance_ohm")
    lo, hi = _rc.IMPEDANCE_RANGE_OHM
    rows.append(PredicateRow("R_ref", z, hi, "<=", "ohm", "OK" if lo <= z <= hi else "VIOLATED", f"inside [{lo:g}, {hi:g}] ohm"))
    zo = r.get("rx.matching_r_out_ohm")
    if zo is not None:
        rows.append(PredicateRow("R_out", zo, hi, "<=", "ohm", "OK" if lo <= zo <= hi else "VIOLATED", f"inside [{lo:g}, {hi:g}] ohm"))
    return rows, "", True


# ---------------------------------------------------------------------------------------------------- scope 6 predicates
def _p_sum_resolved(r):
    if r.get("mixer.output") != "total":
        return (), "mixer.output is 'difference': the sum component is not requested", False
    g = _gen(r)
    c = _c(r)
    ts = list(r.targets())
    r.use("adc.enabled", "record.oversample")
    v_pk = max((t.peak_speed_mps for t in ts), default=0.0)
    if not v_pk < c:
        return (), "peak speed >= c: the sum frequency is undefined (see the speed predicate)", False
    f_hi = g.f_max_hz * max(1.0, (c + v_pk) / (c - v_pk))
    f_sum = g.f_max_hz + f_hi
    grid = r.get("record.fs_hz") * L.dense_factor(r.state)
    return [PredicateRow("sum term", grid, 2.0 * f_sum, ">", "Hz", rel_status(grid, 2.0 * f_sum, ">"), f"dense grid f_s x {L.dense_factor(r.state)}; f_sum = f_max + f_hi = {f_sum:.6g} Hz")], "", True


def _p_beat_nyquist(r):
    g = _gen(r)
    if g.kind == "sfcw":
        return (), "stepped-frequency waveform: the dwell values carry a phase step, not a beat frequency (see the digital-processing scope)", False
    ts = list(r.targets())
    if not ts:
        return (), "no enabled target", False
    c = _c(r)
    lam = c / g.f0_hz
    fs = r.get("record.fs_hz")
    r_max = max(_min_or_max_range(r, t) for t in ts)
    v_max = max(t.peak_speed_mps for t in ts)
    slope = g.slope_hz_per_s
    beat = abs(float(_dr.doppler_from_velocity(v_max, lam)))                                  # the Doppler part (a CW signal has no ramp, so no delay part)
    if slope != 0.0:
        beat += abs(float(_dr.beat_frequency(r_max, 0.0, slope, lam, c)))
    return [PredicateRow("scene", beat, fs / 2.0, "<", "Hz", rel_status(beat, fs / 2.0, "<"), f"S tau_max + |f_D|max with S = {slope:.6g} Hz/s, R_max = {r_max:.6g} m (nominal slope, advisory)")], "", True


def _min_or_max_range(r, t) -> float:
    """The LARGEST range a target reaches in the record (the beat estimate uses the farthest range)."""
    if t.motion == "constant_velocity":
        t0 = r.get("record.t0_s")
        return max(t.range_m + t.velocity_mps * t0, t.range_m + t.velocity_mps * (t0 + _t_obs(r)), 0.0)
    return t.max_range_m


_TINY = 2.2250738585072014e-308


def _p_mixer_domain(r):
    rows = []
    model = r.get("mixer.model")
    if model == "multiplier":
        g = 0.5 * r.get("mixer.k_m_per_v") * r.get("mixer.lo_amplitude_v")
        rows.append(PredicateRow("g^2", g * g, _TINY, ">=", "V^2/V^2", "OK" if (math.isfinite(g * g) and g * g >= _TINY) else "VIOLATED", "(k_m A_LO / 2)^2 must be a finite normal float"))
    else:
        gdb = r.get("mixer.conversion_gain_db")
        rows.append(PredicateRow("G_c", abs(gdb), _mx.GAIN_DB_MAX, "<=", "dB", rel_status(abs(gdb), _mx.GAIN_DB_MAX, "<="), "conversion gain domain"))
        rho = r.get("mixer.sum_to_difference_ratio")
        if rho is not None:
            rows.append(PredicateRow("rho", rho, _mx.RHO_MAX, "<=", "1", rel_status(rho, _mx.RHO_MAX, "<="), "sum / difference ratio domain"))
    z = r.get("mixer.if_impedance_ohm")
    lo, hi = _mx.IMPEDANCE_RANGE_OHM
    rows.append(PredicateRow("R_IF", z, hi, "<=", "ohm", "OK" if lo <= z <= hi else "VIOLATED", f"inside [{lo:g}, {hi:g}] ohm"))
    th = r.get("mixer.lo_phase_rad")
    rows.append(PredicateRow("theta_LO", abs(th), 2.0 * math.pi, "<=", "rad", rel_status(abs(th), 2.0 * math.pi, "<="), "|theta_LO| <= 2 pi"))
    return rows, "", True


def _p_iq_domain(r):
    if r.get("mixer.architecture") != "iq":
        return (), "real architecture: no quadrature branch", False
    eps, phi = r.get("mixer.iq_gain_error"), r.get("mixer.iq_phase_error_rad")
    gi, gq = r.get("mixer.iq_dc_offset_i_v"), r.get("mixer.iq_dc_offset_q_v")
    rows = []
    if 1.0 + eps > 0.0:
        mm = abs(20.0 * math.log10(1.0 + eps))
        rows.append(PredicateRow("gain mismatch", mm, _iq.GAIN_MISMATCH_DB_MAX, "<=", "dB", rel_status(mm, _iq.GAIN_MISMATCH_DB_MAX, "<="), "|20 log10(1 + eps)|"))
    else:
        rows.append(PredicateRow("gain mismatch", math.nan, _iq.GAIN_MISMATCH_DB_MAX, "<=", "dB", "VIOLATED", "1 + eps must be > 0"))
    rows.append(PredicateRow("phase error", abs(phi), math.pi / 2.0, "<", "rad", "OK" if abs(phi) < math.pi / 2.0 else "VIOLATED", "|phi_e| < pi / 2 keeps |a| > |b|"))
    for nm, v in (("offset I", gi), ("offset Q", gq)):
        rows.append(PredicateRow(nm, abs(v), _iq.DC_OFFSET_MAX_V, "<=", "V", rel_status(abs(v), _iq.DC_OFFSET_MAX_V, "<="), "declared threshold"))
    return rows, "", True


def _p_noise_record(r):
    mode = r.get("mixer.noise_mode")
    if mode == "off":
        return (), "no noise realization is requested (mixer.noise_mode is 'off')", False
    fs, n = r.get("record.fs_hz"), r.get("record.n_samples")
    df = fs / n
    rows = []
    if r.get("mixer.noise_stage4_budget"):
        bn = r.get("rx.noise_bandwidth_hz")
        if not r.get("rx.noise_enabled"):
            rows.append(PredicateRow("budget band", math.nan, float(_rnt.MIN_BAND_BINS), ">=", "bins", "NOT_EVALUATED", "the Stage 4 budget is not declared in the receiver block (named refusal L-NOISE-BUDGET)"))
        rows.append(PredicateRow("budget band", bn / df, float(_rnt.MIN_BAND_BINS), ">=", "bins", rel_status(bn / df, float(_rnt.MIN_BAND_BINS), ">="), "B_n / (f_s / n): DFT bins of the band (project policy MIN_BAND_BINS)"))
        if mode == "envelope":
            rows.append(PredicateRow("budget envelope", bn + df, fs, "<=", "Hz", rel_status(bn + df, fs, "<="), "the envelope band must fit in the sampled band: B_n + df <= f_s"))
    if r.get("mixer.noise_additive_density_v2_hz") > 0.0:
        band = r.get("mixer.noise_additive_band_hz")
        if band is None:
            rows.append(PredicateRow("additive band", math.nan, fs / 2.0, "<", "Hz", "NOT_EVALUATED", "an additive density needs a declared band (named refusal 'additive')"))
        else:
            rows.append(PredicateRow("additive band", band, fs / 2.0, "<", "Hz", "OK" if band < fs / 2.0 else "VIOLATED", "below f_s / 2 (named refusal 'fs_hz')"))
            rows.append(PredicateRow("additive bins", band / df, float(_rnt.MIN_BAND_BINS), ">=", "bins", rel_status(band / df, float(_rnt.MIN_BAND_BINS), ">="), "DFT bins of the band (project policy MIN_BAND_BINS)"))
    if not rows:
        return (), "noise requested without a declared source", False
    return rows, "", True


def _vp(pid, name, formula, reads, basis, meaning, fn) -> ValidityPredicate:
    return ValidityPredicate(pid, name, formula, tuple(reads), basis, meaning, fn)


_T = "targets[*]."
_REC = ("record.fs_hz", "record.n_samples", "record.t0_s")
VALIDITY_PREDICATES = MappingProxyType({
    "B4": (
        _vp("V4-RANGE", "range stays non-negative", "R(t) >= 0 for every t of the record", (_T + "motion", _T + "range_m", _T + "velocity_mps", _T + "osc_amplitude_m") + _REC, "EXACT",
            "A negative range is not a radar target: the engine refuses it (MotionRefusal 't_s').", _p_range_nonneg),
        _vp("V4-SPEED", "speed below c", "|v|max / c < 1, |v|max = |v| or 2 pi f_m x_r", (_T + "motion", _T + "velocity_mps", _T + "osc_amplitude_m", _T + "osc_frequency_hz", "propagation.c_mps"), "EXACT",
            "Above c the retarded-time equation has no unique root (MotionRefusal 'velocity').", _p_speed_below_c),
        _vp("V4-PERIODS", "several mechanical periods observed", "f_m T_obs >= 3 (5 recommended), T_obs = n / f_s", (_T + "motion", _T + "osc_frequency_hz", "record.fs_hz", "record.n_samples"), "PROJECT_CONVENTION",
            "An amplitude and frequency fit of an oscillation needs several periods (dsp_motion policy); fewer is not guaranteed.", _p_periods),
        _vp("V4-UNWRAP", "slow-time phase step below pi", "4 pi |v|max T_slow / lambda < pi, i.e. |v|max T_slow < lambda / 4", (_T + "motion", _T + "velocity_mps", _T + "osc_amplitude_m", _T + "osc_frequency_hz", "propagation.c_mps",
                                                                                                                             "record.fs_hz") + _GEN_FIELDS, "DERIVED",
            "Above pi per slow-time sample the phase of the echo cannot be unwrapped without ambiguity.", _p_unwrap),
        _vp("V4-FARFIELD", "targets in the far field of the declared apertures", "R >= max(2 d^2 / lambda(f_hi), 10 lambda(f_hi))", (_T + "motion", _T + "range_m", _T + "velocity_mps", _T + "osc_amplitude_m", _T + "osc_frequency_hz", "rx.aperture_size_m",
                                                                                                                                       "rx.pattern", "rx.pattern_width_m", "rx.pattern_height_m", "rx.pattern_diameter_m", "tx.pattern", "tx.pattern_width_m", "tx.pattern_height_m", "tx.pattern_diameter_m", "propagation.c_mps") + _REC + _GEN_FIELDS,
            "PROJECT_CONVENTION", "Closer than this distance (the near field) the point-target range equation and the aperture patterns are not valid; at or beyond it they are (the engine cannot check it without a declared size). "
            "On the educationally scaled scene a TRANSMIT aperture pattern in this situation is refused by name in scope 2 (L-PATTERN-FARFIELD): its far-field factor would be applied "
            "in the near field.", _p_far_field),
        _vp("V4-DIRECTION", "target directions inside the pattern validity", "the direction (azimuth, elevation) lies in the validity half-space of every selected pattern", (_T + "azimuth_deg", _T + "elevation_deg", "tx.pattern", "tx.pattern_width_m",
                                                                                                                                                                       "tx.pattern_height_m", "tx.pattern_diameter_m", "rx.pattern", "rx.pattern_width_m", "rx.pattern_height_m",
                                                                                                                                                                       "rx.pattern_diameter_m", "propagation.c_mps", "generator.f0_hz",
                                                                                                                                                                       "tx.boresight_azimuth_deg", "tx.boresight_elevation_deg",
                                                                                                                                                                       "rx.boresight_azimuth_deg", "rx.boresight_elevation_deg"), "EXACT",
            "A pattern is idealised for the front half-space of its own boresight (judged in the antenna frame of a rotated boresight); outside it the engine refuses the direction "
            "(PatternRefusal 'direction').", _p_direction),
    ),
    "B5": (
        _vp("V5-FARFIELD", "targets in the far field of the receive aperture", "R >= max(2 d^2 / lambda(f_hi), 10 lambda(f_hi)), d = max(rx.aperture_size_m, largest dimension of the receive pattern)",
            (_T + "motion", _T + "range_m", _T + "velocity_mps", _T + "osc_amplitude_m", _T + "osc_frequency_hz", "rx.aperture_size_m", "rx.pattern", "rx.pattern_width_m", "rx.pattern_height_m",
             "rx.pattern_diameter_m", "propagation.c_mps") + _REC + _GEN_FIELDS, "PROJECT_CONVENTION",
            "The port power A_e0 Q_b is a far-field law; the indicator needs a declared aperture size (rx.aperture_size_m or a selected receive aperture pattern; the larger is used).",
            _p_far_field_rx),
        _vp("V5-BAND", "noise band contains the swept band", "B_n >= f_max - f_min of the generator", ("rx.noise_enabled", "rx.noise_bandwidth_hz") + _GEN_FIELDS, "DERIVED",
            "A narrower B_n flags the RF SNR as out of band at the instants whose echo frequency lies outside it (necessary, not sufficient).", _p_noise_band),
        _vp("V5-GAIN", "chain gain and impedance domain", "|G_k,dB| <= 300, |sum G_dB| <= 600, 1e-9 <= R <= 1e12 ohm", ("rx.lna_gain_db", "rx.cable_loss_db", "rx.reference_impedance_ohm", "rx.matching_r_out_ohm"), "EXACT",
            "Outside this domain the numerical error bounds of the chain are not defined (the engine refuses the chain).", _p_chain_gain),
        _vp("V5-DIRECTION", "target directions inside the receive pattern validity", "the direction lies in the validity half-space of the receive pattern", (_T + "azimuth_deg", _T + "elevation_deg", "rx.pattern", "rx.pattern_width_m",
                                                                                                                                                                   "rx.pattern_height_m", "rx.pattern_diameter_m", "propagation.c_mps", "generator.f0_hz",
                                                                                                                                                                   "rx.boresight_azimuth_deg", "rx.boresight_elevation_deg"), "EXACT",
            "Outside the validity half-space of the receive boresight (the antenna frame of a rotated boresight) the engine refuses the direction (PatternRefusal 'direction').", _p_direction_rx),
    ),
    "B6": (
        _vp("V6-SUM", "sum component resolved by the grid", "f_s x dense factor > 2 (f_max + f_hi)", ("mixer.output", "record.fs_hz", "record.oversample", "adc.enabled", "propagation.c_mps", _T + "motion", _T + "velocity_mps",
                                                                                                         _T + "osc_amplitude_m", _T + "osc_frequency_hz") + _GEN_FIELDS, "DERIVED",
            "Without it the complete unfiltered output is REFUSED (L-MIXER-TOTAL-UNRESOLVED, ExtMixerRefusal 'output'); evaluated only on the scaled educational scene.", _p_sum_resolved),
        _vp("V6-BEAT", "beat below the Nyquist frequency", "S tau_max + |f_D|max < f_s / 2", ("record.fs_hz", "record.t0_s", "record.n_samples", "propagation.c_mps", _T + "motion", _T + "range_m", _T + "velocity_mps", _T + "osc_amplitude_m",
                                                                                                    _T + "osc_frequency_hz") + _GEN_FIELDS, "ADVISORY",
            "A beat above f_s / 2 aliases in the sampled record (nominal slope; the engine reports the exact value at run time).", _p_beat_nyquist),
        _vp("V6-MIXER", "mixer parameter domain", "(k_m A_LO / 2)^2 normal float; |G_c,dB| <= 300; rho <= 1000; R_IF in [1e-9, 1e12] ohm; |theta_LO| <= 2 pi", ("mixer.model", "mixer.k_m_per_v", "mixer.lo_amplitude_v", "mixer.conversion_gain_db",
                                                                                                                                                                  "mixer.sum_to_difference_ratio", "mixer.if_impedance_ohm", "mixer.lo_phase_rad"), "EXACT",
            "Outside it the conversion constant g or its numerical bound is not defined (the engine refuses the mixer).", _p_mixer_domain),
        _vp("V6-IQ", "I/Q imbalance domain", "|20 log10(1 + eps)| <= 40 dB, |phi_e| < pi / 2, |offset| <= 1000 V", ("mixer.architecture", "mixer.iq_gain_error", "mixer.iq_phase_error_rad", "mixer.iq_dc_offset_i_v", "mixer.iq_dc_offset_q_v"), "EXACT",
            "Outside it the widely-linear model z = a z0 + b conj(z0) + c loses |a| > |b| or the declared thresholds (the engine refuses the imbalance).", _p_iq_domain),
        _vp("V6-NOISE", "noise record resolves the declared band", "B / (f_s / n) >= 8 bins; envelope: B_n + f_s / n <= f_s; additive band < f_s / 2", ("mixer.noise_mode", "mixer.noise_stage4_budget", "mixer.noise_additive_density_v2_hz",
                                                                                                                                                             "mixer.noise_additive_band_hz", "rx.noise_bandwidth_hz", "rx.noise_enabled", "record.fs_hz", "record.n_samples"),
            "PROJECT_CONVENTION", "A band holding fewer than MIN_BAND_BINS DFT bins is a few sinusoids, not noise (the engine refuses the record, NoiseTimeRefusal 'n').", _p_noise_record),
    ),
})
PREDICATE_BY_ID = MappingProxyType({p.pid: p for ps in VALIDITY_PREDICATES.values() for p in ps})


def validity_predicates(block: str) -> tuple:
    if block not in VALIDITY_PREDICATES:
        raise LabRefusal("block", f"must be one of {BLOCKS_B}, got {block!r}")
    return VALIDITY_PREDICATES[block]


def evaluate_validity(block: str, state) -> tuple:
    """The predicates of the scope of `block` evaluated on `state` (a LabState): a tuple of PredicateResult (display arithmetic, deterministic, no engine run)."""
    return tuple(p.evaluate(state) for p in validity_predicates(block))


_CHIP = MappingProxyType({"OK": "#1a7f37", "MARGINAL": "#9a6700", "VIOLATED": "#cf222e", "NOT_EVALUATED": "#6e7781"})


def validity_html(results) -> str:
    """A compact HTML table of evaluated predicates (name, formula, status chip, the worst row). Text is escaped; nothing is rendered as math here."""
    rows = []
    for x in results:
        worst = None
        if x.rows:
            worst = max(x.rows, key=lambda q: _SEVERITY[q.status])
        detail = html.escape(x.message) if not x.rows else (f"{html.escape(worst.subject)}: {worst.value:.6g} {html.escape(worst.relation)} {worst.limit:.6g} {html.escape(worst.unit)}" +
                                                            (f" ({html.escape(worst.note)})" if worst.note else ""))
        chip = f'<span class="lab-check lab-check-{x.status}" style="color:#fff;background:{_CHIP[x.status]};padding:0 6px;border-radius:3px">{x.status}</span>'
        rows.append(f"<tr><td>{html.escape(x.name)}</td><td><code>{html.escape(x.formula)}</code></td><td>{chip}</td><td>{detail}</td></tr>")
    return ('<table class="lab-validity"><tr><th>condition</th><th>formula</th><th>status</th><th>detail (most severe row)</th></tr>' + "".join(rows) + "</table>")


# ====================================================================================================== readouts through fmcwsim objects
def band_centre_hz(state) -> float:
    """The band centre of the generator, the carrier of the 'baseband' representation (wave_spectrum.baseband_carrier): f0 for CW, (f0 + f_max) / 2 otherwise."""
    g = state.generator
    return g.f0_hz if g.kind == "cw" else 0.5 * (g.f0_hz + g.f_max_hz)


def oscillation_figures(state) -> dict:
    """{target id: {name: (value, unit)}} of the enabled OSCILLATING targets, from `motion_target.LaboratoryOscillationCase` at the band-centre carrier: peak speed, peak acceleration, first-order
    peak Doppler 2 v_pk / lambda, phase excursion beta = 4 pi x_r / lambda, wavelength, period and the largest slow-time interval lambda / (4 v_pk). The engine objects are the SIMULATION side
    (ground truth of the scene); these figures are for display next to the plots."""
    out = {}
    fc = band_centre_hz(state)
    c = state.propagation.c_mps
    for t in state.targets.enabled:
        if t.motion != "oscillating" or not t.osc_amplitude_m > 0.0:
            continue
        spec = _mt.MotionTargetSpec(_mt.SinusoidalTrajectory(t.range_m, t.osc_amplitude_m, t.osc_frequency_hz, t.osc_phase_rad), t.reflection, t.rcs_m2)
        case = _mt.LaboratoryOscillationCase(spec, fc, c)
        out[t.id] = {"peak_speed_mps": (case.peak_velocity_mps, "m/s"), "peak_acceleration_mps2": (case.peak_acceleration_mps2, "m/s^2"), "peak_doppler_hz": (case.peak_doppler_hz, "Hz"),
                     "phase_excursion_rad": (case.phase_excursion_rad, "rad"), "wavelength_m": (case.wavelength_m, "m"), "period_s": (case.period_s, "s"),
                     "max_slow_time_period_s": (case.max_slow_time_period_s, "s")}
    return out


def image_rejection(state) -> dict:
    """The image-to-signal ratio of the I/Q imbalance of the state from `iq.image_ratio` (a single constant-frequency tone, linear model): {isr, isr_db, irr_db, image_free}. None for a real architecture."""
    m = state.mixer
    if m.architecture != "iq":
        return None
    ir = _iq.image_ratio(m.iq_gain_error, m.iq_phase_error_rad)
    return {"isr": ir.image_to_signal_ratio, "isr_db": ir.image_to_signal_ratio_db, "irr_db": ir.image_rejection_ratio_db, "image_free": ir.image_free}


# ====================================================================================================== what each control changes downstream
@dataclass(frozen=True)
class ControlEffect:
    """What a control of the scope changes. `path`: generic lab field path ('targets[*].range_m' stands for the field of any target); `label`: the name of the control in the text; `effect`:
    what happens to the signal in this scope and downstream (a statement with numbers only where a test checks them); `block`: the lab block that OWNS the field (its invalidation is read live
    from lab_core through `effect_invalidation`, never typed here)."""
    path: str
    label: str
    effect: str
    block: str


def _ce(block, path, label, effect) -> ControlEffect:
    return ControlEffect(path, label, effect, block)


_E4 = (
    _ce("B4", "targets[*].enabled", "enabled", r"A disabled target is not part of the scene: its echo disappears from every later scope (B5 to B9) and the other echoes are unchanged; the coherent sum loses its "
                                             r"interference terms with it. Adding, removing or disabling a target never edits another target."),
    _ce("B4", "targets[*].motion", "motion type", r"Selects the trajectory family. Static: $v=0$, $f_D=0$. Constant velocity: a straight line in range and a constant Doppler shift. Oscillating: a sinusoidal range "
                                                  r"and a Doppler shift that moves with time. Only the fields active for the family are used."),
    _ce("B4", "targets[*].range_m", "range / mean range", r"Range (static), range at $t=0$ (constant velocity) or mean range (oscillating). It sets the delay $\tau=2R/c$ (on a ramp it moves the beat by "
                                                          r"$-S\tau$) and the echo amplitude, which falls as $R^{-2}$: doubling the range lowers the amplitude by 12.04 dB and the power by 12.04 dB."),
    _ce("B4", "targets[*].velocity_mps", "velocity", r"Radial velocity, positive RECEDING. It adds the Doppler shift $f_D\approx-2v/\lambda$ (negative for a receding target) to the echo of that target and moves the "
                                                      r"range linearly; the record must keep $R(t)\ge0$ and $|v|<c$."),
    _ce("B4", "targets[*].osc_amplitude_m", "oscillation amplitude", r"Amplitude $x_r$. The peak velocity $2\pi f_m x_r$, the peak Doppler shift and the phase excursion $4\pi x_r/\lambda$ all grow in "
                                                                     r"proportion to it; the mean delay does not change (the delay excursion is only $2x_r/c$). On a ramp that delay excursion "
                                                                     r"moves the beat by $\pm S\,2x_r/c$ (0.505 Hz for the laboratory-class 3 mm: proportional to $x_r$ and independent of $f_m$), "
                                                                     r"in addition to the Doppler swing $2v_{pk}/\lambda$ (proportional to $x_rf_m$); at 0.2 Hz the delay term is the larger one."),
    _ce("B4", "targets[*].osc_frequency_hz", "mechanical frequency", r"Mechanical frequency $f_m$ (NOT the Doppler frequency). It sets the period $1/f_m$ and the rate at which the Doppler shift moves; the peak "
                                                                     r"velocity and the peak Doppler grow in proportion to $f_m$, while the phase excursion does not depend on it (nor does the delay modulation $\pm S\,2x_r/c$ of the beat on a ramp: "
                                                                     r"only the Doppler part of the beat moves with $f_m$)."),
    _ce("B4", "targets[*].osc_phase_rad", "initial mechanical phase", r"$\varphi_m$ shifts the oscillation in time (with $t_{ref}=t_0=0$, the default, the first sample is at $R_m+x_r\sin\varphi_m$). No peak value, amplitude or "
                                                                       r"spectrum magnitude changes."),
    _ce("B4", "targets[*].reflection_mag", "reflection magnitude", r"$|\Gamma|$ scales the echo amplitude linearly (halving it lowers the amplitude by 6.02 dB) because $\sigma=|\Gamma|^2\sigma_{ref}$; delay, "
                                                                    r"phase and frequency do not change."),
    _ce("B4", "targets[*].reflection_phase_rad", "reflection phase", r"$\arg\Gamma$ adds a constant phase to every echo of that target; amplitude, delay, Doppler and spectrum magnitude are unchanged; the "
                                                                      r"I/Q constellation of scope 6 rotates by the same angle."),
    _ce("B4", "targets[*].rcs_m2", "radar cross section", r"$\sigma_{ref}$ scales the echo POWER linearly and the amplitude as $\sqrt{\sigma_{ref}}$: four times the cross section doubles the amplitude "
                                                          r"(+6.02 dB)."),
    _ce("B4", "targets[*].azimuth_deg", "azimuth", r"Direction of the target as seen by the antennas. It changes an echo ONLY when a transmit or receive pattern other than 'none' is selected (factor "
                                                  r"$\sqrt{f_tf_r}$ on the amplitude); with both patterns 'none' it only moves the marker of the geometry plot. A direction outside the validity of a "
                                                  r"selected pattern is REFUSED (named parameter 'direction')."),
    _ce("B4", "targets[*].elevation_deg", "elevation", r"Same role as the azimuth: it enters the signals only through the antenna pattern factors, never through the delay, the Doppler shift or the phase."),
)

_E5 = (
    _ce("B5", "rx.gain_dbi", "receive antenna gain", r"$G_r$ at the reference frequency. A step of $\Delta G$ dB adds exactly $\Delta G$ dB to every echo power and to the output (+3 dB: amplitude $\times1.41$) "
                                                    r"and does NOT change the noise budget (antenna temperature, noise figure and $B_n$ are separate inputs), so the RF SNR changes by the same $\Delta G$ dB."),
    _ce("B5", "rx.f_ref_hz", "gain reference frequency", r"The frequency at which $G_{ref}$ is stated. With 'constant_gain' it changes nothing; with 'constant_aperture' the aperture $A_{e0}=\lambda_{ref}^2G_{ref}/4\pi$ is "
                                                         r"fixed and the gain at the echo frequency follows $(f/f_{ref})^2$."),
    _ce("B5", "rx.law", "frequency law", r"'constant_gain': $G_r$ fixed, $A_{e0}\propto\lambda^2$, so over the laboratory-class 505 MHz sweep the port power falls by about 1.83 dB from the bottom to the top of the ramp. "
                                         r"'constant_aperture': $A_{e0}$ fixed, flat port power over the sweep. A CW signal sees no difference."),
    _ce("B5", "rx.aperture_size_m", "aperture size", r"Largest aperture dimension $d$ (DECLARED, ASSUMED). It enters only the far-field indicator $R\ge\max(2d^2/\lambda,10\lambda)$; no signal changes. "
                                                     r"With a receive aperture pattern selected, the indicator uses the larger of this size and the pattern's largest dimension."),
    _ce("B5", "rx.lna_gain_db", "LNA gain", r"Multiplies the output power by $10^{G/10}$ (the output voltage by $10^{G/20}$) for every echo. It also lowers the noise contribution of the stages behind it, so the RF SNR "
                                           r"improves only slightly: the cascade equation divides the later stages by $G_{LNA}$."),
    _ce("B5", "rx.cable_loss_db", "cable loss", r"A passive stage behind the LNA: it lowers every output level by the same number of dB and adds the noise temperature $(L-1)T_p/G_{LNA}$ (referred to the antenna port), "
                                               r"which is small because it sits behind the LNA gain."),
    _ce("B5", "rx.phase_stage_rad", "insertion phase", r"A constant phase LAG (not a delay): every output phasor is rotated by $e^{-j\theta}$. Powers, amplitudes and magnitude spectra do not change; the "
                                                       r"phase of the I/Q beat of scope 6 shifts by the same angle."),
    _ce("B5", "rx.matching_r_out_ohm", "impedance-changing stage", r"An optional stage (for example a 1:4 transformer to 200 ohm) that leaves the POWER unchanged and multiplies the VOLTAGE by "
                                                                    r"$\sqrt{R_{out}/R_{in}}$ (a factor 2 for 50 ohm to 200 ohm): it changes the voltage plane, not the power."),
    _ce("B5", "rx.reference_impedance_ohm", "reference impedance", r"The impedance of the antenna port: the same power gives $V_{pk}=\sqrt{2PR}$, so voltages scale as $\sqrt{R}$ while powers do not."),
    _ce("B5", "rx.noise_enabled", "noise budget", r"Declares the Stage 4 noise budget (noise temperature, noise power, RF SNR). The clean signals are unchanged. The budget is an EXPECTED value; a seeded "
                                                 r"realization is chosen in the mixer block (mixer.noise_mode, mixer.noise_seed)."),
    _ce("B5", "rx.noise_bandwidth_hz", "noise bandwidth", r"$B_n$: the noise power $N=kT_{sys}B_n$ grows linearly with it, so ten times the bandwidth lowers the RF SNR by 10 dB and raises the noise rms "
                                                         r"by $\sqrt{10}$. It must contain the swept band or the SNR is flagged out of band."),
    _ce("B5", "rx.antenna_temperature_k", "antenna temperature", r"$T_a$ adds directly to $T_{sys}=T_a+T_{e,tot}$: noise power and RF SNR change in proportion to $T_{sys}$."),
    _ce("B5", "rx.lna_noise_figure_db", "LNA noise figure", r"$T_e=(F-1)T_0$ dominates the receiver temperature: 3 dB gives 288.6 K and 1 dB gives 75.1 K, which changes $T_{sys}$ and the noise power accordingly."),
    _ce("B5", "rx.pattern", "receive pattern", r"With a pattern other than 'none' the echo amplitude of an off-boresight target is multiplied by $\sqrt{f_r}$ (and by the transmit factor); on boresight the factor is 1. "
                                                r"The change appears in the echo amplitudes of scope 4 as well (B4 reads the receive pattern). The selected pattern's largest dimension also "
                                                r"enters the far-field indicators of scopes 4 and 5 (the larger of it and rx.aperture_size_m)."),
    _ce("B5", "rx.pattern_width_m", "rectangular aperture width", r"Width $w$ of the 'rectangular_aperture' receive pattern (used only when that pattern is selected). A wider aperture narrows the beam in the "
                                                                  r"direction of the width: a target off boresight but inside the main lobe (before the first null, $\sin\theta<\lambda/w$) is attenuated more; beyond the first null the sidelobes oscillate, "
                                                                  r"so at a given angle a wider aperture is NOT always the more attenuating one. A boresight target is unchanged. Below one wavelength the "
                                                                  r"scalar uniform-aperture idealization is not supported and the width is REFUSED by name."),
    _ce("B5", "rx.pattern_height_m", "rectangular aperture height", r"Height $h$ of the 'rectangular_aperture' receive pattern: the same role as the width, for the direction of the height. Below one "
                                                                    r"wavelength it is REFUSED by name."),
    _ce("B5", "rx.pattern_diameter_m", "circular aperture diameter", r"Diameter $D$ of the 'circular_aperture' receive pattern (used only when that pattern is selected): a larger diameter narrows "
                                                                      r"the main lobe about the boresight (the attenuation of an off-axis target grows with $D$ only inside the main lobe, before the first null; beyond it the sidelobes oscillate); "
                                                                      r"below one wavelength it is REFUSED by name."),
    _ce("B5", "rx.pol_factor", "polarisation loss factor", r"Multiplies the echo POWER of every target by PLF (the amplitude by $\sqrt{PLF}$); it is applied inside the effective reflection, so the "
                                                           r"echo amplitudes of scope 4 contain it too. It is the 'scalar' polarisation model: with the model 'states' it is INACTIVE and the PLF is derived "
                                                           r"from the polarisation states instead (never both: no double counting)."),
    _ce("B5", "rx.polarization_model", "polarisation model", r"'scalar': the PLF is the input rx.pol_factor. 'states': the PLF is DERIVED by polarization.monostatic_link from the transmit and receive "
                                                             r"polarisation states and an odd-bounce target (identity scattering matrix), $\mathrm{PLF}=|p_t\cdot a_{rx}|^2$ for unit Jones vectors; "
                                                             r"the scalar factor is then inactive. The derived value enters the effective reflection exactly where the scalar did, so scope 4 changes too."),
    _ce("B5", "rx.pol_tx_state", "transmit polarisation state", r"Polarisation radiated by the transmit antenna ('linear' at the stated angle, or 'RHC' / 'LHC'). An odd-bounce target reverses the "
                                                                r"circular sense: one circular antenna used both ways gets PLF = 0 (the echo is REFUSED by name, L-ZERO-ECHO-PLF), the opposite sense PLF = 1; "
                                                                r"circular against linear gives 1/2."),
    _ce("B5", "rx.pol_tx_angle_deg", "transmit polarisation angle", r"Angle of a linear transmit polarisation from $x_t$ toward $y_t$: two linear states $\delta$ apart give "
                                                                    r"$\mathrm{PLF}=\cos^2\delta$ (orthogonal linear states: no echo, REFUSED by name)."),
    _ce("B5", "rx.pol_rx_state", "receive polarisation state", r"Polarisation of the receive antenna, named by the state it would radiate in transmit mode (same name as the reflected wave = matched). "
                                                               r"Changing it scales every echo POWER by the new PLF and changes no frequency or delay."),
    _ce("B5", "rx.pol_rx_angle_deg", "receive polarisation angle", r"Angle of a linear receive polarisation: the PLF follows $\cos^2$ of the angle between the reflected linear state and the "
                                                                   r"receive state."),
    _ce("B5", "rx.boresight_azimuth_deg", "receive boresight azimuth", r"Azimuth of the receive boresight in the radar frame (antenna_pattern.PlacedAntenna): the receive factor $f_r$ of each target "
                                                                       r"is evaluated in the rotated antenna frame, and so is the direction rule V5-DIRECTION. While the laboratory release switch for rotated "
                                                                       r"boresights is off, any value other than 0 is REFUSED by name (L-BORESIGHT-ROTATION-PENDING)."),
    _ce("B5", "rx.boresight_elevation_deg", "receive boresight elevation", r"Elevation of the receive boresight: the same role as its azimuth (roll fixed at 0)."),
    _ce("B6", "mixer.noise_mode", "noise realization mode", r"'off' leaves the clean signal; 'envelope' and 'rf' draw ONE seeded realization at the mixer (block B6): the budget numbers of this scope do not change."),
    _ce("B6", "mixer.noise_seed", "random seed", r"Changes the draw only (it belongs to block B6, so it does not invalidate this scope). The budget does not change; the sample power of different seeds "
                                                 r"scatters around the budget by $1/\sqrt{M_{eff}}$."),
)

_E6 = (
    _ce("B6", "mixer.architecture", "architecture", r"'iq' produces I and Q, so the sign of the beat survives: $z=I+jQ$ has its line at $+f_b$ only. 'real' keeps one channel ($I=\mathrm{Re}\,z$): the spectrum is "
                                                    r"mirrored at $\pm|f_b|$ and the sign of the beat cannot be observed."),
    _ce("B6", "mixer.model", "mixer model", r"'multiplier': $g=k_mA_{LO}/2$ from two physical constants and the sum amplitude equals the difference amplitude (product identity). 'conversion_gain': $g$ from a "
                                            r"conversion gain and the load impedances, independent of the LO amplitude; a sum/difference ratio other than 1 is a phenomenological representation."),
    _ce("B6", "mixer.k_m_per_v", "multiplier constant", r"In the multiplier model $g=k_mA_{LO}/2$ is proportional to it: doubling $k_m$ doubles every IF voltage (+6.02 dB), difference AND sum components; "
                                                        r"frequencies and phases do not change. In the conversion-gain model $k_m$ is not a parameter and the control has no effect."),
    _ce("B6", "mixer.lo_amplitude_v", "LO amplitude", r"In the multiplier model, the same proportionality as $k_m$: doubling $A_{LO}$ doubles the IF voltages (+6.02 dB). The conversion-gain model has no "
                                                      r"LO amplitude and ignores it."),
    _ce("B6", "mixer.conversion_gain_db", "conversion gain", r"$g=\sqrt{G_cR_{IF}/R_{RF}}$: the IF voltage scales as $10^{G_{c,dB}/20}$ (+6 dB of conversion gain about doubles it); frequencies and "
                                                            r"phases do not change. Only the conversion-gain model uses it."),
    _ce("B6", "mixer.sum_to_difference_ratio", "sum / difference ratio", r"Only in the conversion-gain model: scales the SUM component relative to the difference component. It is a "
                                                                          r"phenomenological representation without instantaneous-multiplier meaning; the beat is not changed."),
    _ce("B6", "mixer.if_impedance_ohm", "IF impedance", r"For the conversion-gain model $g\propto\sqrt{R_{IF}}$ (the voltage scales, the tone power is fixed); for the multiplier model the voltage is unchanged "
                                                         r"and only the power $v^2/R_{IF}$ changes."),
    _ce("B6", "mixer.lo_phase_rad", "LO phase", r"Rotates the complex difference by $e^{-j\theta_{LO}}$: $|z|$ and the spectrum do not change; I and Q trade amplitude (the circle of the I/Q plane "
                                                r"rotates about the origin) and the real channel changes as $\cos(\cdot)$, so a zero-beat real output can even vanish."),
    _ce("B6", "mixer.iq_gain_error", "I/Q gain error", r"The Q branch has gain $1+\epsilon$: an image line appears at $-f_b$ with the image-to-signal ratio of the exact formula (0.1 dB, $\epsilon=0.01158$, "
                                                       r"gives -44.8 dB) and the circle of the I/Q plane becomes an ellipse."),
    _ce("B6", "mixer.iq_phase_error_rad", "I/Q phase error", r"Q is not exactly 90 degrees from I: an image line at $-f_b$ (1 degree gives -41.2 dB) and a tilted ellipse in the I/Q plane."),
    _ce("B6", "mixer.iq_dc_offset_i_v", "I offset", r"A constant $\gamma$ added at the IF output: a line at 0 Hz (a false zero-beat component) and a shift of the centre of the I/Q trajectory along I; the beat "
                                                    r"lines do not change."),
    _ce("B6", "mixer.iq_dc_offset_q_v", "Q offset", r"A constant $\kappa$ added at the IF output: a line at 0 Hz and a shift of the centre of the I/Q trajectory along Q."),
    _ce("B6", "mixer.output", "output", r"'difference' keeps only the slow component. 'total' also shows the sum component near $f_{TX}+f_{echo}$ and is REFUSED unless the grid resolves it "
                                        r"(L-MIXER-TOTAL-UNRESOLVED, ExtMixerRefusal 'output'): evaluated only on the scaled educational scene, and it cannot be followed by the IF chain (R-IF-TOTAL)."),
    _ce("B6", "mixer.rx_delay_s", "receiver-path delay", r"Acts only through its difference with the LO-path delay: equal delays translate the record and leave the beat unchanged (NB-C1 section 28); "
                                                         r"a differential delay adds a hardware term to the beat (NB-C1 sections 26-29)."),
    _ce("B6", "mixer.lo_delay_s", "LO-path delay", r"Same role as the receiver-path delay with the opposite sign of the difference: only $\tau_{rx}-\tau_{LO}$ matters."),
    _ce("B6", "mixer.noise_mode", "noise realization mode", r"'off' leaves the clean signal; 'envelope' (CW LO, difference component only) and 'rf' draw ONE seeded realization; the swept-LO envelope case "
                                                           r"is REFUSED by name (R-NOISE-ENV-SWEPT)."),
    _ce("B6", "mixer.noise_seed", "random seed", r"Changes the draw only; the budget and the expected variance do not change. The sample power of one draw scatters by $1/\sqrt{M_{eff}}$ around the expectation."),
    _ce("B6", "mixer.noise_stage4_budget", "realize the receiver budget", r"Realizes the Stage 4 budget declared in the receiver block as one seeded draw (REFUSED if the budget is not declared, "
                                                                          r"L-NOISE-BUDGET); a declared budget that is not realized is set aside explicitly and reported, never realized silently."),
    _ce("B6", "mixer.noise_additive_density_v2_hz", "additive noise density", r"One-sided additive noise per IF branch: raises the floor of I and Q in proportion to the density (a variance, "
                                                                               r"so +10 dB of density is +10 dB of noise power); needs a declared band."),
    _ce("B6", "mixer.noise_additive_band_hz", "additive noise band", r"The band $[0,B]$ of the additive noise: the noise power grows in proportion to $B$; it must stay below $f_s/2$ "
                                                                     r"(L-NOISE-NYQUIST) and hold at least 8 DFT bins."),
    _ce("B6", "mixer.leakage_enabled", "leakage path", r"Adds ONE coherent leakage wave at the mixer RF input (mixer_leakage through ext_mixer, ASSUMED values: the laboratory coupling is UNKNOWN). "
                                                       r"It is mixed like an echo and ADDED to the channel (voltages add): $z=a(z_0+z_L)+b(z_0+z_L)^*+c$. Off: the engine default, no term."),
    _ce("B6", "mixer.leak_mechanism", "leakage mechanism", r"'tx_rx_coupling': a copy of the transmitted wave delayed by the TOTAL delay $d$ from the transmitter to the mixer; its term is "
                                                           r"$z_L=gV_Le^{-j(\psi_d-\psi_{lo}+\theta_{LO}-\theta_L)}$ with $\psi_D=\varphi_{TX}(t)-\varphi_{TX}(t-D)$. 'lo_self_mixing': a copy of the LO port wave delayed by "
                                                           r"$d$ MORE than the LO. With zero differential delay both are constants (a line at 0 Hz); a delayed leak on a ramp is a beat near $-S$ times the differential delay."),
    _ce("B6", "mixer.leak_amplitude_v", "leakage amplitude", r"Peak voltage $V_L$ of the leaked wave at the mixer RF input (ASSUMED EXAMPLE): the leakage term scales in proportion ($g V_L$ in the "
                                                             r"difference channel); the target echoes do not change."),
    _ce("B6", "mixer.leak_phase_rad", "leakage phase", r"Phase $\theta_L$ of the leaked wave (relative to the transmitted phase for the coupling, to the LO port wave for self-mixing): it rotates the "
                                                       r"leakage term only, so its sum with the echoes can grow or shrink; the magnitude of the term does not change."),
    _ce("B6", "mixer.leak_delay_s", "leakage delay", r"Delay of the leaked wave (TOTAL for the coupling, EXTRA after the LO for self-mixing). Only its difference with the LO-path delay acts: zero gives a "
                                                     r"constant (0 Hz), a ramp turns a difference $\Delta$ into a beat of about $-S\Delta$ (like a target at the range $c\Delta/2$). A self-mixing delay whose total "
                                                     r"$\tau_{lo}+d$ exceeds the delay limit of the engine is REFUSED by name (L-LEAKAGE-DELAY)."),
    _ce("B6", "mixer.leak_lo_port", "leaking LO port", r"Self-mixing only: which LO port wave leaks ('i' or 'q'); 'q' needs the I/Q architecture (REFUSED by name in the real one, L-LEAKAGE-Q-PORT-REAL)."),
    _ce("B6", "mixer.feedthrough_enabled", "feedthrough path", r"Adds ONE post-mixer feedthrough at the IF port: an RF-scale term near the carrier, part of the 'total' output only; the "
                                                                r"difference channel excludes it (L-LEAKAGE-FEED-DIFFERENCE), so the plots of the difference channel do not change."),
    _ce("B6", "mixer.feed_source", "feedthrough source", r"'lo': LO feedthrough $a_FA_{LO}\cos(\cdot)$ (multiplier model only, REFUSED by name otherwise: L-LEAKAGE-LO-FEED-MODEL); 'rf': RF "
                                                         r"feedthrough of the received wave (REFUSED with an RF-rate noise source: L-LEAKAGE-RF-FEED-NOISE)."),
    _ce("B6", "mixer.feed_voltage_ratio", "feedthrough ratio", r"Voltage ratio $a_F$ of the feedthrough (ASSUMED EXAMPLE): the feedthrough term scales in proportion; visible in the 'total' output only."),
    _ce("B6", "mixer.feed_phase_rad", "feedthrough phase", r"Phase of the feedthrough term; it rotates that term only (the 'total' output)."),
)
CONTROL_EFFECTS = MappingProxyType({"B4": _E4, "B5": _E5, "B6": _E6})


def control_effects(block: str) -> tuple:
    if block not in CONTROL_EFFECTS:
        raise LabRefusal("block", f"must be one of {BLOCKS_B}, got {block!r}")
    return CONTROL_EFFECTS[block]


def control_effect(path: str, block: str | None = None) -> ControlEffect:
    """The ControlEffect of a lab field path (a concrete target path 'targets[t1].range_m' is mapped to its generic form). `block` restricts the search to one scope."""
    g = generic_path(path)
    for b in ((block,) if block else BLOCKS_B):
        for e in control_effects(b):
            if e.path == g:
                return e
    raise LabRefusal(path, f"no control effect is described for this field (scope {block or 'B4, B5, B6'})")


def effect_invalidation(path: str, mode: str = "integrated") -> tuple:
    """The blocks a change of this control invalidates, read LIVE from lab_core (the exact static answer by field path); a generic target path stands for target 't1'."""
    return L.invalidated_blocks(path.replace("targets[*]", "targets[t1]"), mode)


# ====================================================================================================== experiments to try
@dataclass(frozen=True)
class Experiment:
    """A short experiment with the default scene: what to change (`steps`), what to look at (`observe`) and the numbers the text announces (`numbers`: (name, value, unit); each is checked by
    a test against fmcwsim)."""
    exp_id: str
    title: str
    steps: tuple
    observe: tuple
    numbers: tuple = ()


EXPERIMENTS = MappingProxyType({
    "B4": (
        Experiment("X4-1", "Vibration is not Doppler", (
            "Keep the default oscillating target (mean range 1.5 m, amplitude 3 mm, f_m = 0.2 Hz) and read the peak speed, the peak Doppler and the phase excursion next to the plots.",
            "Raise the mechanical frequency from 0.2 Hz to 2 Hz and compare."), (
            "The peak speed grows from 3.77 mm/s to 37.7 mm/s and the peak Doppler from 0.0604 Hz to 0.604 Hz (CW at the band-centre carrier 2.4 GHz of the default ramp; on the ramp itself the "
            "exact peak follows the instantaneous carrier, 0.054 Hz to 0.067 Hz at 0.2 Hz): both are proportional to f_m.",
            "The phase excursion stays at 0.302 rad: it depends on the amplitude, not on f_m.",
            "In the velocity / Doppler plot the curve repeats at f_m; the Doppler shift itself never exceeds its peak value. There is no Doppler shift of f_m Hz: the lines at +-f_m of a CW spectrum "
            "are phase-modulation sidebands of the carrier, not a Doppler line.",
            "On the ramp the 0.505 Hz oscillation of the first panel of 'Inst. frequencies' is the DELAY modulation S 2 x_r / c: it does not depend on f_m, so it stays when f_m rises to 2 Hz "
            "while the Doppler swing becomes ten times larger."), (
            ("peak_speed_mm_s", 3.77, "mm/s"), ("peak_doppler_hz", 0.0604, "Hz"), ("phase_excursion_rad", 0.302, "rad"), ("peak_speed_mm_s_2hz", 37.7, "mm/s"), ("peak_doppler_hz_2hz", 0.604, "Hz"))),
        Experiment("X4-2", "Range sets delay, beat and amplitude", (
            "Set the range of the default target from 1.5 m to 3 m with the amplitude of the oscillation unchanged.",), (
            "The delay doubles from 10.0 ns to 20.0 ns and the sawtooth beat -S tau doubles from 253 Hz to 505 Hz.",
            "The echo amplitude falls by 12.04 dB (R to the power -2); the echo power falls by the same 12.04 dB (R to the power -4)."), (
            ("amplitude_change_db", -12.04, "dB"), ("delay_ns_1p5m", 10.007, "ns"), ("delay_ns_3m", 20.014, "ns"), ("beat_hz_1p5m", 252.7, "Hz"), ("beat_hz_3m", 505.3, "Hz"))),
        Experiment("X4-3", "Two echoes interfere", (
            "Switch to a CW generator at 2.4 GHz and place two equal static targets, one at 4 m and one a quarter wavelength (31.2 mm) farther.",
            "Then set the offset of the second target to lambda / 2 = 62.5 mm from the first."), (
            "At a quarter wavelength the round trip differs by half a wavelength: the two echoes are in opposition and the coherent power almost vanishes (only the 1.5 % amplitude difference remains).",
            "At half a wavelength they are in phase and the coherent power is twice the incoherent sum."), (
            ("quarter_wavelength_mm", 31.2, "mm"),)),
    ),
    "B5": (
        Experiment("X5-1", "Antenna gain and the frequency law", (
            "Switch the receiver noise budget on (rx.noise_enabled; it is off by default, and then no RF SNR is shown), raise the receive gain by 3 dB, then compare the two frequency laws over "
            "the default 505 MHz sweep.",), (
            "Every echo power and the output power rise by exactly 3 dB (the amplitudes by 1.41), the noise budget stays put, so the RF SNR rises by 3 dB.",
            "With 'constant_gain' the port power at the top of the ramp is 1.83 dB below the bottom of the ramp (A_e0 follows lambda squared); with 'constant_aperture' it is flat."), (
            ("gain_step_db", 3.0, "dB"), ("amplitude_ratio", 1.41, "1"), ("sweep_power_change_db", 1.83, "dB"))),
        Experiment("X5-2", "LNA gain, cable loss and the noise cascade", (
            "Enable the noise budget and raise the LNA gain from 20 dB to 30 dB.",), (
            "The output level rises by 10 dB, while the system temperature falls only from 581.5 K to 578.9 K: the RF SNR improves by about 0.02 dB (the cable noise is divided by a larger LNA gain).",
            "The noise power in a 1 kHz band is about -140.95 dBm.",
            "On the default swept scene the 1 kHz band is narrower than the 505 MHz sweep: the validity list marks V5-BAND VIOLATED and the RF SNR is flagged out of band at the instants outside it. "
            "The temperatures and the dB changes above do not depend on that flag."), (
            ("tsys_k_lna20", 581.5, "K"), ("tsys_k_lna30", 578.9, "K"), ("snr_change_db", 0.0194, "dB"), ("output_change_db", 10.0, "dB"), ("noise_dbm_1khz", -140.95, "dBm"))),
        Experiment("X5-3", "Noise bandwidth and one seeded draw", (
            "A seeded draw is supported for the CW waveform in INTEGRATED mode only: load the CW laboratory preset, switch the noise budget on and choose noise = 'realization' in the display options "
            "of 'Before / after RX'.",
            "Raise the noise bandwidth tenfold, then change the seed several times. With the default echo the RF SNR is of the order of a hundred decibels and the noisy trace cannot be told from the "
            "clean one: lower the SNR first (a much larger noise bandwidth, a longer range or a smaller cross section) until the draw is visible.",), (
            "The noise power rises tenfold, the RF SNR falls by 10 dB and the noise rms rises by 3.16.",
            "Each seed gives a slightly different sample power around the budget; the scatter shrinks as the band-time product grows (1/sqrt(M_eff) of the budget). The budget is the expectation, "
            "not a measurement.",
            "On the swept default scene the draw is NOT_EVALUATED (R-NOISE-ENV-SWEPT): the budget numbers stay available."), (
            ("snr_change_db", -10.0, "dB"), ("rms_ratio", 3.162, "1"))),
    ),
    "B6": (
        Experiment("X6-1", "Conversion constant and LO amplitude", (
            "On the scaled educational scene keep the multiplier model (k_m = 2 per volt, A_LO = 0.5 V) and then double the LO amplitude.",), (
            "g = k_m A_LO / 2 = 0.5; the IF voltage of the difference component is g times the RF peak voltage and doubles (+6.02 dB) when A_LO doubles; the beat frequency does not change.",), (
            ("g", 0.5, "1"), ("lo_doubling_db", 6.02, "dB"))),
        Experiment("X6-2", "How big is the image?", (
            "Use INTEGRATED mode and the CW laboratory preset, make the target a constant-velocity one (0.6 m/s, receding: a single line at f_D = -9.6 Hz), keep the I/Q architecture and set a gain "
            "error of 0.1 dB (epsilon = 0.01158), then a phase error of 1 degree (0.01745 rad), then both. The two-line ratio is defined for ONE constant-frequency tone: on the default repeated "
            "ramp the output is a comb of lines and the readout says NOT_EVALUATED.",), (
            "The image line at -f_b sits 44.8 dB, 41.2 dB and 39.6 dB below the desired line; the I/Q circle becomes an ellipse (equal axes make this visible).",
            "With the ideal pair (no error) the image is at the numerical floor and the model says image_free."), (
            ("isr_db_0p1_db", -44.80, "dB"), ("isr_db_1_deg", -41.18, "dB"), ("isr_db_both", -39.61, "dB"))),
        Experiment("X6-3", "A false line at zero beat", (
            "On the same CW constant-velocity scene (single line at -9.6 Hz) add an I offset of 1 mV and a Q offset of -2 mV.",), (
            "The centre of the I/Q trajectory moves by (1 mV, -2 mV) and a line of 2.236 mV appears at 0 Hz; the beat line does not move.",
            "On the default repeated ramp a line at 0 Hz is generally a member of the comb of the ideal signal and says nothing about an offset: compare with the offset-free record before "
            "concluding."), (
            ("offset_magnitude_mv", 2.236, "mV"),)),
        Experiment("X6-4", "One channel or two", (
            "Switch the architecture from 'iq' to 'real'.",), (
            "The real channel is the I trace of the quadrature pair; the spectrum is mirrored (lines at plus and minus |f_b|), the I/Q plane collapses to a line, and the sign of the beat is lost.",), ()),
    ),
})


def experiments_html(block: str) -> str:
    """The experiments of a scope as escaped HTML (headings and lists; no math delimiters)."""
    if block not in EXPERIMENTS:
        raise LabRefusal("block", f"must be one of {BLOCKS_B}, got {block!r}")
    out = []
    for x in EXPERIMENTS[block]:
        steps = "".join(f"<li>{html.escape(s)}</li>" for s in x.steps)
        obs = "".join(f"<li>{html.escape(s)}</li>" for s in x.observe)
        out.append(f"<h4>{html.escape(x.exp_id)} {html.escape(x.title)}</h4><p><i>Try</i></p><ol>{steps}</ol><p><i>Look at</i></p><ul>{obs}</ul>")
    return '<div class="lab-experiments">' + "".join(out) + "</div>"


# ====================================================================================================== helpers of the content definitions
Eq, Der, Unit, Corr, Ref = U.Equation, U.Derivation, U.UnitRow, U.Correspondence, U.Reference

RICHARDS = ("M. A. Richards", "Fundamentals of Radar Signal Processing, 2nd ed.")
MAHAFZA = ("B. R. Mahafza", "Radar Systems Analysis and Design Using MATLAB, 2022 ed.")
JANKIRAMAN = ("M. Jankiraman", "FMCW Radar Design (Artech House, 2018)")


def _richards(source, pages, paraphrase) -> U.Reference:
    return Ref(RICHARDS[0], RICHARDS[1], "McGraw-Hill; " + source, pages, paraphrase)


def _plot(plot_id, title, question, axes_units, amplitude_color, method, patterns, artifacts, conclusions) -> U.PlotText:
    return U.PlotText(plot_id, title, question, axes_units, amplitude_color, method, patterns, artifacts, conclusions)


def _validity_lines(block) -> tuple:
    return tuple(p.statement() for p in VALIDITY_PREDICATES[block])


def _interpretation(block) -> tuple:
    return tuple(f"{e.label} ({e.path}): {e.effect}" for e in CONTROL_EFFECTS[block] if e.block == block) + tuple(
        f"{e.label} ({e.path}, owned by block {e.block}): {e.effect}" for e in CONTROL_EFFECTS[block] if e.block != block)


# ====================================================================================================== SCOPE 4 - TARGETS
PLOT_IDS_4 = ("s4.geometry", "s4.signals", "s4.inst_freq", "s4.spectra", "s4.position", "s4.velocity_doppler")

_EQ4 = (
    Eq("Trajectories (v > 0 means RECEDING)", r"R(t)=R_0,\qquad R(t)=R_0+v\,(t-t_{\mathrm{ref}}),\qquad R(t)=R_m+x_r\sin\!\big(2\pi f_m(t-t_{\mathrm{ref}})+\varphi_m\big)",
       r"static, constant velocity, oscillation; $R_0$ at $t_{ref}$, $R_m$ the mean range, $x_r$ the amplitude, $f_m$ the MECHANICAL frequency, $\varphi_m$ the initial mechanical phase"),
    Eq("Velocity and acceleration of the oscillation", r"v(t)=2\pi f_mx_r\cos(\cdot),\qquad a(t)=-(2\pi f_m)^2x_r\sin(\cdot)", r"the argument is $2\pi f_m(t-t_{ref})+\varphi_m$"),
    Eq("Retarded time (exact)", r"c\,(t-t_r)=R(t_r),\qquad \tau=2\,(t-t_r),\qquad t_{tx}=t-\tau",
       r"reception at $t$, reflection at $t_r$, transmission at $t_{tx}$; unique root while $|v|<c$"),
    Eq("Delay of a constant-velocity target", r"\tau(t)=\frac{2R(t)}{c+v}", r"closed form of the retarded-time equation for $R(t)=R_0+v(t-t_{ref})$; the quasi-static $2R(t)/c$ is NOT used"),
    Eq("Echo-frequency factor", r"\kappa=\frac{dt_{tx}}{dt}=\frac{1-\beta_r}{1+\beta_r},\qquad \beta_r=\frac{v(t_r)}{c},\qquad f_{echo}=\kappa\,f(t_{tx})",
       r"$v$ is evaluated at the reflection instant"),
    Eq("Instantaneous Doppler shift", r"f_D=f_{echo}-f(t_{tx})=(\kappa-1)f(t_{tx})=-\frac{2\beta_r}{1+\beta_r}f(t_{tx})\approx-\frac{2v}{\lambda}",
       r"negative for a receding target ($v>0$); the project beat of a ramp is $f_{echo}-f_{TX}=-S\tau+f_D$"),
    Eq("Echo phase of a CW signal", r"\varphi_{echo}-\varphi_{TX}=\arg\Gamma-\frac{4\pi R(t_r)}{\lambda}", r"the echo carries the range at the REFLECTION instant"),
    Eq("Peak figures of the oscillation", r"v_{pk}=2\pi f_mx_r,\qquad f_{D,pk}\approx\frac{2v_{pk}}{\lambda}=\beta_\varphi f_m,\qquad \beta_\varphi=\frac{4\pi x_r}{\lambda}",
       r"$\beta_\varphi$ is the peak phase excursion of the echo; $f_m$ and $f_{D,pk}$ are different quantities"),
    Eq("Delay excursion of the oscillation", r"\max_t\tau(t)-\frac{2R_m}{c}=\frac{2x_r}{c}", r"20 ps for 3 mm (laboratory-class scale): invisible as a time shift, 0.30 rad of phase at the laboratory-class 2.4 GHz"),
    Eq("Lines of a phase-modulated echo", r"e^{-j\beta_\varphi\sin\theta}=\sum_{k=-\infty}^{\infty}J_k(\beta_\varphi)\,e^{-jk\theta},\qquad \theta=2\pi f_mt+\varphi_m",
       r"a carrier line and lines at $\pm kf_m$ with amplitudes $|J_k(\beta_\varphi)|$"),
    Eq("Echo amplitude at the radar", r"Q_t=\frac{\mathrm{EIRP}}{4\pi R^2},\quad \sigma=|\Gamma|^2\sigma_{ref},\quad Q_b=\frac{\sigma Q_t}{4\pi R^2},\quad a_b=\sqrt{2Q_b}\propto R^{-2}",
       r"$R$ is the range of reflection $c\tau/2$ (zeroth order in $v/c$); $a=\sqrt{2Q}$ is the peak amplitude of a wave of mean-square $Q$"),
    Eq("Direction and effective reflection", r"u=(\cos el\cos az,\ \cos el\sin az,\ \sin el),\qquad \Gamma_{eff}=\Gamma\sqrt{f_t(u)\,f_r(u)\,\mathrm{PLF}}",
       r"the pattern factors are powers without phase; $\arg\Gamma$ is kept; the range is $|R\,u|=R$ whatever the angles"),
    Eq("Coherent sum of echoes", r"z=\sum_ia_ie^{-jL_i},\qquad \tfrac12|z|^2=\sum_i\tfrac12a_i^2+\sum_{i\lt j}a_ia_j\cos(L_i-L_j)",
       r"$L_i=\psi_i-\arg\Gamma_i$ is the phase lag of echo $i$ (for CW $\psi_i=4\pi R_i/\lambda$); the last sum is the interference term"),
)

_DER4 = (
    Der("Retarded time, echo-frequency factor and Doppler shift",
        r"The wave received at $t$ was reflected at $t_r$ and transmitted at $t_{tx}$; both legs end at the same point at the reflection instant, so $c\,(t-t_r)=R(t_r)$ and $t_{tx}=t_r-R(t_r)/c$. "
        r"Step 1. Differentiate the first relation with respect to $t$ and write $v_r=v(t_r)$, $\beta_r=v_r/c$: $1-\dot t_r=\beta_r\dot t_r$, hence $\dot t_r=1/(1+\beta_r)$. "
        r"Step 2. Differentiate the second relation: $\dot t_{tx}=\dot t_r(1-\beta_r)$, so the transmit time runs at the rate $\kappa=(1-\beta_r)/(1+\beta_r)$. "
        r"Step 3. The echo phase is the transmitted phase evaluated at $t_{tx}(t)$ plus the constant $\arg\Gamma$, so the echo frequency is $f_{echo}=\kappa f(t_{tx})$ and "
        r"$$f_D=f_{echo}-f(t_{tx})=(\kappa-1)f(t_{tx})=-\frac{2\beta_r}{1+\beta_r}f(t_{tx}).$$ "
        r"Step 4. To first order $f_D\approx-2vf/c=-2v/\lambda$: a receding target ($v>0$) lowers the frequency; the correction is $2\beta_r^2f/(1+\beta_r)$. "
        r"The root $t_r$ exists and is unique while $|v|<c$, because $s\mapsto t-R(s)/c$ is then a contraction."),
    Der("Delay of a constant-velocity target",
        r"For $R(t)=R_0+v(t-t_{ref})$ the reflection equation is linear. Write $\delta=t-t_r$ for the one-way return time: $c\delta=R(t-\delta)=R(t)-v\delta$, so $\delta=R(t)/(c+v)$ and "
        r"$$\tau=2\delta=\frac{2R(t)}{c+v}.$$ "
        r"The quasi-static shortcut $\tau_{qs}=2R(t)/c$ differs by $\tau-\tau_{qs}=-\tau_{qs}\,\beta/(1+\beta)$ with $\beta=v/c$, which is why the engine never uses it. "
        r"For a vibration the difference is bounded by $|\tau-\tau_{qs}|\le2v_{max}\delta/c$."),
    Der("Mechanical frequency versus Doppler frequency",
        r"Differentiate $R(t)=R_m+x_r\sin\theta$ with $\theta=2\pi f_mt+\varphi_m$: $v(t)=2\pi f_mx_r\cos\theta$. To first order "
        r"$$f_D(t)=-\frac{2v(t)}{\lambda}=-\frac{4\pi f_mx_r}{\lambda}\cos\theta=-\beta_\varphi f_m\cos\theta .$$ "
        r"The Doppler shift is not a constant: it is a cosine that swings between $\pm f_{D,pk}$ at the mechanical rate $f_m$. The echo phase is $-4\pi R/\lambda=\mathrm{const}-\beta_\varphi\sin\theta$, and "
        r"$\frac1{2\pi}\frac{d}{dt}$ of it gives the same $f_D$. For the laboratory example ($f_m=0.2$ Hz, $x_r=3$ mm, $\lambda=0.1249$ m): $v_{pk}=3.77$ mm/s, $f_{D,pk}=0.0604$ Hz and "
        r"$\beta_\varphi=0.302$ rad, so a 0.2 Hz vibration produces a Doppler excursion of only 0.06 Hz: $f_{D,pk}=\beta_\varphi f_m$. "
        r"For a narrow-band phase modulation ($\beta_\varphi\ll1$) the spectrum is a carrier and two sidebands at $\pm f_m$ of relative amplitude $J_1(\beta_\varphi)/J_0(\beta_\varphi)\approx\beta_\varphi/2$ "
        r"(-16.3 dB here): this is how $f_m$ appears in a spectrum. The delay changes by at most $2x_r/c=20$ ps, so the motion is seen in the phase, not in the timing."),
    Der("From power density to wave amplitude",
        r"Step 1. The transmit chain radiates the equivalent isotropic power EIRP, so the power density at range $R$ is $Q_t=\mathrm{EIRP}/(4\pi R^2)$. "
        r"Step 2. The target is described by its backscatter cross section $\sigma=|\Gamma|^2\sigma_{ref}$: the fictional isotropic power $\sigma Q_t$ spreads over the sphere $4\pi R^2$ on the way back, "
        r"$$Q_b=\frac{\sigma Q_t}{4\pi R^2}=\frac{\sigma\,\mathrm{EIRP}}{(4\pi)^2R^4}.$$ "
        r"Step 3. A sinusoidal wave quantity of cycle-averaged power density $Q$ has the peak amplitude $a=\sqrt{2Q}$, so $a_b=\sqrt{2Q_b}\propto R^{-2}$. "
        r"Doubling $R$ divides $a_b$ by 4 (-12.04 dB) and $Q_b$ by 16 (-12.04 dB). The range used is the range of reflection $R(t_r)=c\tau/2$."),
    Der("Two echoes: interference",
        r"Each echo has the phasor $a_ie^{-jL_i}$ relative to the transmitted phase. With $Q_i=a_i^2/2$ the coherent power density of two echoes is "
        r"$$\tfrac12|a_1e^{-jL_1}+a_2e^{-jL_2}|^2=Q_1+Q_2+2\sqrt{Q_1Q_2}\cos(L_1-L_2).$$ "
        r"The last term is the interference; it averages to zero when $L_1-L_2$ rotates uniformly, and the average power is then the incoherent sum. For CW with equal amplitudes a range difference "
        r"$\Delta R=\lambda/4$ gives $L_1-L_2=\pi$ and a null; $\Delta R=\lambda/2$ gives $4Q_1$, twice the incoherent sum."),
    Der("Geometry and the antenna factor",
        r"The radar is at the origin and a target at distance $R$ in the direction $u$ has the position $\mathbf p=R\,u$, whose norm is $R$ whatever the angles. The delay, the Doppler shift and the phase "
        r"depend on $R(t)$ alone. The angles enter only as the argument of the transmit and receive pattern factors $f_t(u)$, $f_r(u)$ (powers, no phase): the echo is that of a target with the "
        r"effective reflection $\Gamma_{eff}=\Gamma\sqrt{f_tf_r\,\mathrm{PLF}}$, which keeps $\arg\Gamma$. With both patterns 'none', $f_t=f_r=1$ and the angles change nothing."),
)

_UN4 = (
    Unit(r"R(t)", "radar-target range (radial)", "m"), Unit(r"v=dR/dt", "radial velocity, positive receding", "m/s"), Unit(r"a(t)", "radial acceleration", "m/s^2"),
    Unit(r"R_m,\ x_r", "mean range and amplitude of the oscillation", "m"), Unit(r"f_m", "MECHANICAL frequency of the oscillation", "Hz"), Unit(r"\varphi_m", "initial mechanical phase", "rad"),
    Unit(r"c,\ \lambda", "propagation speed and wavelength", "m/s, m"), Unit(r"t,\ t_r,\ t_{tx}", "reception, reflection and transmission instants", "s"),
    Unit(r"\tau", "two-way delay referred to the reception instant", "s"), Unit(r"\kappa", "echo-frequency factor $dt_{tx}/dt$", "1"), Unit(r"f_D", "instantaneous Doppler shift", "Hz"),
    Unit(r"S", "slope of a ramp, $B/T_c$", "Hz/s"), Unit(r"\Gamma,\ \sigma_{ref},\ \sigma", r"reflection factor, reference cross section, cross section $|\Gamma|^2\sigma_{ref}$", "1, m^2, m^2"),
    Unit(r"\mathrm{EIRP},\ Q_t,\ Q_b", "equivalent isotropic power; power densities at the target and at the radar", "W, W/m^2"), Unit(r"a_b", "peak amplitude of the echo wave", "W^0.5/m"),
    Unit(r"\beta_\varphi", r"peak phase excursion of the echo, $4\pi x_r/\lambda$", "rad"), Unit(r"J_k", "Bessel function of the first kind", "1"),
    Unit(r"az,\ el", "azimuth and elevation of the target (used only by the antenna patterns)", "deg"), Unit(r"L_i", "phase lag of echo $i$", "rad"))

SCOPE_4 = U.ScopeText(
    scope_id=SCOPE_IDS["B4"], block="B4", title="Scope 4 - Targets",
    objective=(r"See how a list of radial point targets (stationary, constant velocity or oscillating) becomes a set of echoes: each echo is a delayed, scaled and slightly frequency-shifted copy "
               r"of the transmitted wave. Learn to read the same motion in four languages - range, velocity, delay and phase, frequency - and to keep the MECHANICAL frequency $f_m$ of a vibrating "
               r"target apart from the Doppler shift it produces."),
    question=(r"For the targets I have defined, how late is each echo, how strong, how does its phase and its instantaneous frequency move, and what would a processing chain have to measure to "
              r"recover the motion?"),
    equations=_EQ4, derivations=_DER4, units=_UN4,
    assumptions=(
        r"Point targets with a constant complex reflection factor $\Gamma$ and a constant reference cross section $\sigma_{ref}$: no shape, no extent, no fluctuation.",
        r"Radial motion only; the radar is at rest and monostatic; $R(t)\ge0$; $v=dR/dt>0$ means RECEDING.",
        r"Free space and one propagation speed $c$ (the educational scaled scenes use $c$ = 1000 m/s). The delay model is the exact retarded-time equation; the quasi-static, first-order and "
        r"stop-and-hop shortcuts are REFUSED by name.",
        r"The echo is a lossless delayed replica of the transmitted wave; its amplitude follows the range equation at the range of reflection, to zeroth order in $v/c$ (the amplitude modulation of a "
        r"millimetre vibration is of order $10^{-10}$ and is not modelled).",
        r"One polarisation; the antenna angular factors are the idealised aperture patterns of extension E2 (power factors without phase), used only when a pattern is selected.",
        r"Several echoes add coherently as fields at the radar aperture.",
        r"Clutter, multipath and extended scatterers do not exist in this laboratory: clutter is DEFERRED and a request for it is REFUSED by name (R-CLUTTER).",
        r"Everything is SYNTHETIC: ranges, amplitudes, carrier and reflection factors are EXAMPLES or UNKNOWN; only the 0.2 Hz oscillation frequency is the researcher's case."),
    validity=_validity_lines("B4"),
    correspondence=(
        Corr("NB-B2", "sections 3-6 (stationary echo: delay and CW phase) and 10-14 (echo power: range equation, cross section against reflection factor)",
             ("target.round_trip_delay", "target.PointTarget", "radar_equation.RadarEquation", "radar_equation.rcs_from_reflection")),
        Corr("NB-B2", "sections 17-23 (moving target: exact retarded-time delay, Doppler, amplitude) and 25-28, 32-36 (several stationary or moving targets: phasors, interference)",
             ("moving_target.MovingEcho", "moving_target.MovingPointTarget", "moving_scene.MovingScene", "stage3.simulate")),
        Corr("record:build_ext/E3a", "oscillating trajectory, exact retarded-time solver, mechanical versus Doppler frequency (no scientific-notebook cell exists for the oscillation)",
             ("motion_target.SinusoidalTrajectory", "motion_target.solve_retarded_time", "motion_target.MotionEcho", "motion_target.laboratory_oscillation_case")),
        Corr("record:build_ext/E3b", "heterogeneous scene (static, constant velocity, oscillating) and the SEPARATE ground-truth object",
             ("motion_scene.MotionSceneConfig", "motion_scene.simulate", "motion_scene.ground_truth", "motion_scene.reject_ground_truth")),
        Corr("record:build_ext/PB4", "the validated 0.2 Hz reference scenarios of the integrated chain", ("ext_reference.reference_scenario", "ext_reference.catalogue")),
        Corr("record:build_ext/E2", "idealised aperture patterns and the effective reflection", ("antenna_pattern.effective_target_reflection", "antenna_pattern.direction_from_angles",
                                                                                                 "antenna_pattern.RectangularAperturePattern", "ext_chain.patterned_targets")),
        Corr("record:build_ext/E1", "spectra of the transmitted and echo signals", ("wave_spectrum.signal_spectrum", "wave_spectrum.baseband_carrier", "waveform.inst_frequency"))),
    interpretation=_interpretation("B4"),
    limitations=(
        "Everything in this scope is SYNTHETIC: no value is a laboratory measurement and nothing is certified.",
        "Clutter is DEFERRED and not implemented (REFUSED by name); there is no multipath, no extended or fluctuating target, no non-radial motion and no micro-Doppler of rotating parts.",
        "For a scene with an oscillating target the numerical error bounds of the echo amplitude and of the phasor sum are NOT_EVALUATED (NaN); the delay and phase-lag bounds are "
        "DERIVED_CONDITIONAL, never certified.",
        "The geometry plot draws a one-dimensional (radial) model in two dimensions: it gives no bearing, no cross-range and no lateral velocity.",
        "The far-field indicator needs a DECLARED aperture size (rx.aperture_size_m, or the largest dimension of a selected receive or transmit aperture pattern); it is NOT_EVALUATED "
        "without one and is never inferred from the gain.",
        "The traces of this scope are the simulated TRUTH of the scene (a separate ground-truth object). The processing scopes estimate motion from the digitalized record only and the truth is "
        "drawn beside the estimate afterwards; it is never given to an estimator."),
    references=(
        _richards("sections 2.6.1-2.6.2", "PDF pp. 147-153",
                  "Echo of a moving scatterer: the wave received now was reflected earlier, so delay and Doppler follow from an equation for the reflection instant; for constant radial velocity "
                  "the shift is about 2v/lambda. Richards counts v positive for an approaching target; this laboratory counts it positive for a receding one."),
        _richards("sections 2.2.1 and 2.2.3", "PDF pp. 91-93, 101-102",
                  "Power density at the target, the cross section as a backscatter equivalent and the power density back at the radar; the cross section is defined through the quadratic "
                  "relation between incident and backscattered field."),
        _richards("sections 2.2.5 and 2.7.6, eqs. (2.49)-(2.51)", "PDF pp. 95, 110-111, 166-167",
                  "Echoes of several scatterers add as fields, so the combined power is not the sum of the powers; superposition of the fields is accepted as valid for this purpose."),
        _richards("section 1.3, eqs. (1.5)-(1.9)", "PDF pp. 45-48",
                  "The far-field pattern of an aperture is the Fourier transform of its illumination; the far field starts at a distance of the order of the squared aperture size over the wavelength."),
        Ref(MAHAFZA[0], MAHAFZA[1], "sinusoidal displacement, eqs. (3.122)-(3.131)", "PDF pp. 161-162",
            "A sinusoidal displacement phase-modulates the echo; its spectrum is a carrier plus lines at multiples of the mechanical frequency with Bessel-function amplitudes of the argument "
            "4 pi x / lambda."),
        Ref("Boric-Lubecke et al.", "Doppler Radar Physiological Sensing", "Wiley; eqs. (4.5)-(4.14)", "PDF pp. 85-86",
            "Single-channel CW detection of a displacement: the output depends on the phase 4 pi x / lambda, with null and optimum points every quarter wavelength of range and a linear "
            "small-angle region only for displacements much smaller than lambda over 4 pi.")),
    plots=(
        _plot("s4.geometry", "Radar and target geometry",
              "Where are the radar and the enabled targets, at what radial range and in which direction, and which of them are part of the scene?",
              (r"x: position along the boresight direction [m]; y: position across it [m] (the azimuth is counted from the boresight). The radar is at the origin and the two scales are EQUAL, so "
               r"distances and the azimuth are drawn true for a target at zero elevation (the drawing is the horizontal projection: see the method item).",
               r"A target is drawn at the horizontal projection of $R\,u$: $R$ is its nominal range (the mean range of an oscillation, the range at $t=0$ of a constant velocity) and $u$ the unit "
               r"vector of its azimuth and elevation. A target at elevation $el$ is therefore drawn at $R\cos(el)$ from the radar, INSIDE its dotted range circle, which keeps the true radius $R$ "
               r"(the circle of equal delay): a marker inside its own circle is an elevated target."),
              ("No amplitude is drawn. The colour identifies the target (its id and name are in the legend) and the same target name carries the same colour wherever it is plotted.",
               "A disabled target is not part of the scene: it contributes to no later plot."),
              (r"Pure geometry of the lab state; no signal is computed.",
               r"The physics of the laboratory is RADIAL: only $R(t)$ enters the delay, the Doppler shift and the phase. The azimuth and elevation are used ONLY to evaluate the antenna pattern "
               r"factors $f_t$, $f_r$ of extension E2 when a pattern other than 'none' is selected.",
               "An excursion that is tiny compared with the range (millimetres at 1.5 m in the laboratory-class scene, 30 mm at 0.9 m in the scaled one) is shown as a marker or, if the figure says so, at a stated magnification."),
              ("Targets on the same range circle around the radar (the dotted circle of radius $R$, not the projected marker of an elevated target) have the same delay and, with no pattern, the same echo "
               "amplitude: a radar that measures delay alone cannot tell their directions apart.",
               r"Targets farther along the same ray differ in range, hence in delay ($\tau=2R/c$) and in amplitude ($R^{-2}$).",
               r"With a pattern selected an off-boresight target is attenuated by $\sqrt{f_tf_r}$ but its delay is unchanged."),
              ("This is a two-dimensional drawing (the horizontal projection) of a one-dimensional (radial) model: the drawn distance equals $R$ only at zero elevation, and the delay is always that of "
               "$R$, not of the drawn distance; the bearing is an input of the pattern factor, not something the radar measures.",
               "Marker size and any magnified excursion are display choices, not physical quantities.",
               "A target inside the near field of a declared aperture is flagged by the far-field indicator of the validity list; the drawing does not show the aperture."),
              ("Valid: which targets exist, their nominal ranges, their order by delay, which are enabled, which sit off boresight.",
               "Unsupported: any measurement of angle, cross-range or lateral velocity; occlusion or shadowing; extended or rotating targets; clutter (DEFERRED, REFUSED by name).")),
        _plot("s4.signals", "Incident and reflected signals",
              "What does the incident wave look like at the target and what does each echo look like back at the radar: how late, how much weaker, with what phase?",
              (r"x: time in seconds (the label carries the engineering prefix of the visible window). On a ramp the laboratory-class window is a SHORT SNAPSHOT: 1024 samples at four times the envelope "
               r"bandwidth (1.01 GHz for the laboratory-class ramp), about one microsecond out of a 20 ms ramp; its duration and the fraction of one ramp it covers are derived quantities of the plot. The scaled educational scene opens on its own, much longer window (see the window label).",
               r"y: the real part of the wave quantity in $\mathrm{W}^{1/2}/\mathrm{m}$ (peak amplitude of a wave whose mean square is the power density), or of the complex envelope about the stated "
               r"reference carrier when the carrier is far above the sampling rate; the trace label says which."),
              (r"The height is the instantaneous value; its envelope is $a_t=\sqrt{2Q_t}$ for the incident wave (falling as $1/R$) and $a_b=\sqrt{2Q_b}$ for each echo (falling as $1/R^2$). The two "
               r"differ by many orders of magnitude, so they are drawn on separate panels or normalised, and the label says so.",
               "One colour per target; the transmitted / incident wave has its own colour."),
              (r"The echo is a delayed, scaled copy of the transmitted waveform, $a_b\cos[\varphi_{TX}(t-\tau(t))+\arg\Gamma_{eff}]$, with $\tau(t)$ from the exact retarded-time equation solved for "
               r"every instant and $a_b$ from the range equation at the range of reflection.",
               "Waveforms are the Stage 1 generators; a carrier far above the display rate is represented by its complex envelope (extension E1). The engine's sampling rules apply and a rate that "
               "violates them is REFUSED, never aliased silently.",
               "Instants too close to a ramp boundary for the numerical delay to be trusted are masked (NaN gaps), never repaired."),
              (r"A stationary target gives a copy delayed by $\tau=2R/c$ and nothing else; for a ramp the echo is the same ramp displaced by $\tau$. On the laboratory-class snapshot the delay (10.0 ns) is "
               r"a hundredth of the window (the derived quantity window_over_largest_delay is about 100) and the incident and echo panels are separate and not normalised, so the delay is read "
               r"from the phase offset of the fast oscillation of the envelope between the two traces (with the cursor), not from a visible shift of a ramp edge.",
               r"A constant-velocity target compresses or stretches the copy by the factor $\kappa\approx1-2v/c$: tiny, but it accumulates as phase.",
               r"An oscillating target changes the delay by only $\pm2x_r/c$ (20 ps for 3 mm at the laboratory-class scale): invisible as a time shift, yet $\pm0.30$ rad of phase at the laboratory-class 2.4 GHz. Motion is read from the PHASE of the "
               r"echo, not from its timing."),
              ("Normalising the two amplitudes hides their true ratio, which is far larger than the plot suggests.",
               "A window too short to cover the period of the oscillation shows only a slow drift of the phase.",
               "Masked instants appear as gaps; decimation for display never changes the readout, which uses the full data."),
              ("Valid: delay, relative phase, relative amplitude and their dependence on range, cross section and reflection factor; on the laboratory-class snapshot the sweep itself is not visible (a "
               "microsecond of a 20 ms ramp; the whole sweep is the spectrum of the generator, scope 1).",
               "Unsupported: an absolute received voltage (that needs the receive chain of scope 5), noise, any statement about the receiver; the traces are the simulated scene, not a measurement.")),
        _plot("s4.inst_freq", "Incident and echo instantaneous frequencies",
              "How does the instantaneous frequency of each echo differ from the transmitted frequency, and how much of the difference comes from the delay and how much from the motion?",
              ("x: time [s].",
               "y: frequency in Hz; for a carrier in the GHz range the axis shows the difference to a stated reference or the offset $f_{echo}-f_{TX}$, and its label says which."),
              ("There is no amplitude: the height is the frequency itself. The transmitted law is drawn in its own colour and every echo in the colour of its target; a flat line is a constant frequency.",),
              (r"$f_{TX}(t)$ is the generator's instantaneous frequency; $f_{echo}=\kappa f(t_{tx})$ and $f_D=(\kappa-1)f(t_{tx})$ come from the exact retarded-time solution "
               r"(motion_target.MotionEcho). The project beat is $f_{echo}-f_{TX}=-S\tau+f_D$.",
               r"Stage 3 reports the opposite sign (the frequency OFFSET $f_{TX}-f_{echo}$); this scope uses the project sign everywhere."),
              (r"Sawtooth: the echo is parallel to the transmitted ramp and lies BELOW it by $S\tau$ (253 Hz for 1.5 m with the laboratory-class 505 MHz in 20 ms); doubling the range doubles the gap. "
               r"During the first $\tau$ after a ramp restart the echo still carries the previous ramp, so the offset is large for that short interval.",
               r"CW: the transmitted frequency is flat and the echo differs only by $f_D(t)$: for an oscillation a cosine at $f_m$ with peak $f_{D,pk}$ (0.060 Hz for CW at 2.4 GHz, the band centre of "
               r"the laboratory-class ramp), for a constant velocity a constant $-2v/\lambda$.",
               r"On a ramp the oscillation of the range rides on $-S\tau$ through TWO different terms. (1) The DELAY modulation: $\tau(t)=2R(t)/c$ moves the beat by $S\,\delta\tau$, "
               r"$\pm S\,2x_r/c$ (0.505 Hz for the laboratory-class 3 mm; proportional to $x_r$ and independent of $f_m$) - this is the visible oscillation of the first panel and it is NOT a Doppler shift. "
               r"(2) The Doppler shift $f_D=-2v/\lambda(t)$ of the second panel, proportional to $x_rf_m$, whose peak is 0.054 Hz to 0.067 Hz because it scales with the instantaneous carrier of "
               r"the ramp (2.1475 GHz to 2.6525 GHz). At $f_m=0.2$ Hz the delay term is about eight times the Doppler one; at 2 Hz the Doppler term is ten times larger and exceeds it."),
              ("The absolute axis hides millihertz differences; the difference view is used instead.",
               "Where the echo belongs to the previous repetition the jump is physical, not an artefact; instants whose delay is numerically uncertain are masked.",
               "Instantaneous frequency is a property of the noise-free simulated signal; it is not what a spectral estimator delivers from a finite noisy record."),
              (r"Valid: the sign and size of $-S\tau$ and $f_D$; the statement that $f_D$ varies at $f_m$ but is not equal to $f_m$.",
               r"Unsupported: that a 0.067 Hz Doppler excursion is resolvable in a spectrum (the resolution is $1/T_{obs}$), that the ripple of the first panel is Doppler (it is the delay modulation), "
               r"or that an estimator reaches these values from noisy data.")),
        _plot("s4.spectra", "Spectra of the incident and echo signals",
              "What do the incident and the echo signals look like in frequency, and what survives of the delay, the Doppler shift and the motion?",
              ("x: frequency in Hz (the offset from a stated reference carrier, or the RF-equivalent frequency).",
               "y: amplitude spectrum (a bin-centred tone of peak amplitude A reads A) in the unit of the signal, or in dB relative to the largest peak."),
              ("Height is spectral amplitude; in dB it is 20 log10 relative to the reference stated on the axis. The transmitted spectrum and each echo have their own colour.",
               "A flat plateau is a swept band seen over a whole sweep; a tall narrow line is a tone; the floor is the leakage of the window. On a ramp the laboratory-class window is a SNAPSHOT of about a "
               "microsecond: the sweep then appears as ONE narrow line at the instantaneous offset from the band centre (-252.5 MHz at the start of the laboratory-class ramp), not as a plateau."),
              ("The sampled complex envelope or real signal is windowed and transformed with the engine's spectrum interface (extension E1: dsp_spectrum with the dsp_window windows).",
               r"The resolution is $1/T_{obs}$ of the displayed record (986 kHz for the laboratory-class window of 1024 samples at 1.01 GHz, which is 1 microsecond or about 5e-5 of a 20 ms ramp); zero "
               r"padding only interpolates and never improves it.",
               "Echo spectra are those of the delayed, scaled copies; several echoes are summed coherently before the transform when the coherent view is selected."),
              (r"A delay changes the PHASE of the spectrum (a slope proportional to $\tau$), not its magnitude: one echo has the magnitude spectrum of the transmitted signal, scaled.",
               r"Two echoes of different delay interfere across the band and give a ripple of period $1/\Delta\tau$.",
               r"CW with a vibration (the phasor record): a carrier line and sidebands at $\pm kf_m$ with amplitudes $J_k(\beta_\varphi)$; for CW at 2.4 GHz (the band centre of the laboratory-class ramp) "
               r"$\beta_\varphi=0.302$ and the first sidebands are 16.3 dB below the carrier. The carrier is the line at the mean frequency offset, not always the largest one: above "
               r"$\beta_\varphi=1.43$ rad ($x_r$ above 14.3 mm at the laboratory-class 2.4 GHz; $x_r=\beta_\varphi\lambda/(4\pi)$ scales with the wavelength) $J_1$ exceeds $J_0$, a first sideband is the tallest line and the readout is positive. A constant-velocity target "
               r"moves the whole line by $f_D$."),
              ("Leakage and window shape smear tones; a record that is not a whole number of repetitions leaks.",
               r"The spectrum of a swept signal is not confined to $[f_{min},f_{max}]$: Fresnel ripple and skirts are real.",
               "On a finite window the delayed copy is cut at different instants, so the magnitude spectrum of an echo differs slightly from the transmitted one: the equality holds for the infinite signal.",
               "A 0.06 Hz shift needs an observation time of tens of seconds to be resolved; the dB floor of the display can hide the weak sidebands.",
               "The sideband readout exists for the CW phasor record, not for the ramp snapshot; a one-microsecond snapshot says nothing about the transmitter beyond the instantaneous offset of the line."),
              ("Valid: the occupied band, the line positions and the sideband structure of the simulated signals; that the magnitude alone does not show the delay.",
               "Unsupported: range estimation from this plot alone, detectability in noise, any claim about the receiver or the mixer.")),
        _plot("s4.position", "Position and displacement against time",
              "Where is each target at each instant, and how far does it move?",
              ("x: time [s].",
               r"y: the range $R(t)$ in metres, or the displacement $d(t)=R(t)-R_m$ (oscillation) or $R(t)-R_{ref}$ (static, constant velocity) in metres or millimetres; the label gives the prefix."),
              (r"No amplitude: the vertical position is the range or the displacement. The vertical extent of a sinusoid is its amplitude $x_r$ and its mean level is $R_m$. One colour per target.",),
              ("Analytic trajectories of extension E3a evaluated at the reception instants; no signal is involved.",
               "The curve is the SIMULATED truth of the scene (a separate ground-truth object): the processing scopes estimate the motion from the digitalized record only and the truth is drawn beside "
               "the estimate, never given to an estimator."),
              (r"Static: a horizontal line. Constant velocity: a straight line of slope $v$ (a positive slope means receding). Oscillation: a sinusoid of period $1/f_m=5$ s for the default.",
               r"The mechanical phase $\varphi_m$ sets where on the sinusoid the record starts: with $t_{ref}=t_0=0$ (the default) $R(0)=R_m+x_r\sin\varphi_m$."),
              ("Plotting range and displacement together hides millimetres under metres; the displacement view is for the vibration.",
               r"A constant-velocity target may cross $R=0$ inside a long record: the engine refuses it (MotionRefusal 't_s') and the plot is not drawn for a refused configuration."),
              ("Valid: the shape and size of the simulated motion, its period and its starting point.",
               "Unsupported: that an estimator will recover these values (that is the job of the processing scopes), or that the radar sees the displacement directly: it sees delay and phase.")),
        _plot("s4.velocity_doppler", "Radial velocity and instantaneous Doppler shift",
              "How fast does each target move toward or away from the radar, and what Doppler shift does that produce at each instant?",
              ("x: time [s].",
               r"Upper panel: radial velocity $v(t)=dR/dt$ in m/s (positive RECEDING). Lower panel: instantaneous Doppler shift $f_D(t)$ in Hz (negative for a receding target)."),
              (r"Height is the velocity or the Doppler shift itself. For an oscillation the peak velocity is $2\pi f_mx_r$ and the peak Doppler shift about $2v_{pk}/\lambda$ ($\lambda$ of the "
               r"instantaneous carrier: on a ramp it changes along the ramp). One colour per target.",),
              (r"$v(t)$ is the analytic derivative of the trajectory; $f_D(t)=(\kappa-1)f(t_{tx})$ is the exact Doppler shift of the retarded-time echo, so on a ramp it follows the INSTANTANEOUS "
               r"carrier $f(t_{tx})$; the dotted first-order value $-2v/\lambda_c$ uses the band centre $\lambda_c=c/f_c$ and is what the eye should compare it with. Both are simulated truth.",),
              (r"For CW $f_D$ is a mirror image of $v$ scaled by $2/\lambda$: the two panels have the same shape. On a ramp $f_D$ carries the ramp modulation: the scale $2/\lambda(t)$ follows the "
               r"carrier, so the exact trace is a band that swings at $f_m$ and is modulated at the ramp repetition rate (50 Hz for the laboratory-class ramp, about 82 Hz on the scaled opening scene).",
               r"For the oscillation the velocity is a cosine that leads the displacement by a quarter period; the peak is 3.77 mm/s and the Doppler peak 0.0604 Hz for CW at 2.4 GHz, the band "
               r"centre of the laboratory-class ramp (on the ramp the peak runs from 0.054 Hz to 0.067 Hz). Raising $f_m$ at fixed $x_r$ raises both in proportion while the phase excursion stays constant.",
               "Constant velocity: flat lines; static: zero."),
              (r"On a ramp the exact trace and the dotted first-order line differ by the variation of the carrier (up to 10.5 % either way: the peak of the band centre line, 0.0604 Hz, lies between "
               r"0.054 Hz and 0.067 Hz). This is the model, not an error; the genuinely relativistic term $2\beta_r^2f/(1+\beta_r)$ is a part in $10^{11}$ and is visible only in educational "
               r"scaled scenes with a large $v/c$.",
               r"The slow-time sampling needed to unwrap the phase of such a motion is $|v|_{max}T_{slow}<\lambda/4$ (see the validity list)."),
              (r"Valid: the relation between mechanical frequency, speed and Doppler shift, $f_{D,pk}=\beta_\varphi f_m$.",
               r"Unsupported: calling $f_m$ a Doppler frequency, and reading the Doppler excursion as a spectral line: there is no Doppler shift of $f_m$ Hz; the lines at $\pm f_m$ of a CW "
               r"spectrum are the phase-modulation sidebands of the carrier ($J_1/J_0$), not a Doppler line.")),
    ))

# ====================================================================================================== SCOPE 5 - RECEPTION (RX)
PLOT_IDS_5 = ("s5.echoes_sum", "s5.before_after", "s5.spectra")

_EQ5 = (
    Eq("Effective aperture and the two frequency laws", r"A_{e0}(f)=\frac{\lambda^2\,G_r(f)}{4\pi},\qquad G_r=\mathrm{const}\;\Rightarrow\;A_{e0}\propto f^{-2}",
       r"'constant_gain' keeps $G_r$ fixed; 'constant_aperture' keeps $A_{e0}=\lambda_{ref}^2G_{ref}/4\pi$ fixed; $\lambda=c/f_{echo}$ of each target"),
    Eq("Available and delivered power", r"P_{av,i}=Q_{b,i}\,q_p\,A_{e0}(f_{echo,i}),\qquad P_{del,i}=q_m\,P_{av,i}",
       r"in this laboratory $q_m=1$ and the polarisation loss factor acts inside the effective reflection of the target"),
    Eq("Port phasor and power", r"b=\sum_i\sqrt{q_pA_{e0,i}}\;a_ie^{-jL_i},\qquad P=\tfrac12|b|^2", r"$b$ in $\mathrm{W}^{1/2}$, referred to the transmitted phase; peak convention"),
    Eq("Port voltage", r"v_{port}=\sqrt{R_{ref}}\;b_{del},\qquad V_{pk}=\sqrt{2PR}", r"complex peak amplitude relative to $\varphi_{TX}(t)$; $V_{rms}=V_{pk}/\sqrt2$"),
    Eq("One ideal stage and the cascade", r"v_k=\sqrt{\frac{G_kR_k}{R_{k-1}}}\;e^{-j\theta_k}\,v_{k-1},\qquad G_{tot,dB}=\sum_kG_{k,dB}",
       r"$G_k$ is a POWER gain (a loss of $L$ dB is $G_{dB}=-L$); $\theta_k$ a constant phase lag, not a delay"),
    Eq("Noise temperature of a stage", r"T_e=(F-1)\,T_0,\quad F=10^{NF/10},\ T_0=290\ \mathrm{K};\qquad T_e=(L-1)\,T_p", r"first: an active stage with noise figure $NF$; second: a matched passive loss $L=1/G$ at the physical temperature $T_p$"),
    Eq("Cascade and system temperature", r"T_{e,tot}=\sum_k\frac{T_{e,k}}{\prod_{j\lt k}G_j},\qquad T_{sys}=T_a+T_{e,tot}", r"the order of the stages matters; $T_a$ is the antenna-port temperature"),
    Eq("Noise power and RF SNR", r"N_{in}=k\,T_{sys}\,B_n,\qquad N_{out}=G_{tot}N_{in},\qquad \mathrm{SNR}_{RF}=\frac{P_{av}}{k\,T_{sys}\,B_n}",
       r"$k=1.380649\times10^{-23}$ J/K; $B_n$ the idealised one-sided noise bandwidth; referred to the antenna port"),
    Eq("Statistics of the noise envelope", r"E|n|^2=2R_MN_{out},\qquad \mathrm{Var}(I)=\mathrm{Var}(Q)=R_MN_{out},\qquad V_{rms}=\sqrt{R_MN_{out}}",
       r"peak complex-envelope convention $v=\mathrm{Re}\{ze^{j2\pi f_{ref}t}\}$, $z=I+jQ$; $R_M$ is the output impedance"),
    Eq("Budget versus one realization", r"\frac{\mathrm{std}(\hat P_n)}{P_n}=\frac1{\sqrt{M_{eff}}},\qquad M_{eff}\approx B_n\,T_{obs}",
       r"$\hat P_n$ is the sample power of ONE draw, $P_n$ the budget (expected) power; $M_{eff}$ the effective number of DFT bins of the band"),
    Eq("Coherent and incoherent power", r"P_{coh}=\tfrac12\Big|\sum_ib_i\Big|^2=\sum_iP_i+\sum_{i\lt j}|b_i||b_j|\cos(\phi_i-\phi_j),\qquad P_i=\tfrac12|b_i|^2",
       r"the last sum is the interference term; $\phi_i=\arg b_i$"),
    Eq("A spectral bin above the noise floor", r"\frac{P_{bin,signal}}{P_{bin,noise}}=\mathrm{SNR}_{RF}\;B_nT_{obs}", r"coherent integration over the record: bin width $1/T_{obs}$, $B_nT_{obs}$ bins in the band"),
)

_DER5 = (
    Der("From power density to port power",
        r"By definition the effective aperture $A_e$ of an antenna collects the power $P=Q\,A_e$ from a plane wave of power density $Q$, and the gain is $G=4\pi A_e/\lambda^2$ (matched and co-polarised). "
        r"Hence $A_{e0}=\lambda^2G_r/(4\pi)$ and the available power of echo $i$ is $P_{av,i}=Q_{b,i}\,q_p\,A_{e0}(f_{echo,i})$ with $\lambda=c/f_{echo,i}$: every frequency-dependent factor is evaluated "
        r"at the ECHO frequency of that target (Doppler included), not at the transmitted frequency. With 'constant_gain', $A_{e0}\propto f^{-2}$; over the laboratory-class sweep from 2.1475 GHz to 2.6525 GHz "
        r"the port power therefore drops by $20\log_{10}(2.6525/2.1475)=1.83$ dB. In this laboratory $q_m=1$ and the polarisation loss factor is applied inside the effective reflection of the target."),
    Der("Voltage through a matched stage",
        r"The power at a plane of impedance $R$ is $P=|v|^2/(2R)$ for a complex peak amplitude $v$. An ideal stage of power gain $G$ between planes of impedance $R_{in}$ and $R_{out}$ obeys "
        r"$|v_{out}|^2/(2R_{out})=G\,|v_{in}|^2/(2R_{in})$, so $$|v_{out}|=\sqrt{\frac{G\,R_{out}}{R_{in}}}\;|v_{in}|;$$ a constant insertion phase LAG $\theta$ multiplies the phasor by $e^{-j\theta}$. "
        r"A power factor is never applied as a voltage factor: for equal impedances power scales as $10^{G/10}$ and voltage as $10^{G/20}$. The default chain (LNA +20 dB, cable -3 dB) gives +17 dB: "
        r"power x50.1, voltage x7.08. A 1:4 stage (50 ohm to 200 ohm, $G=1$) doubles the voltage and leaves the power unchanged."),
    Der("Cascade noise temperature (Friis in temperature form)",
        r"Refer the noise of every stage to the antenna port. A stage with input-referred noise temperature $T_{e,k}$ adds the noise power $kT_{e,k}B_n$ at its own input; seen from the antenna port that "
        r"power is divided by the gain of everything before it, $\prod_{j<k}G_j$. Adding the antenna temperature $T_a$, $$T_{sys}=T_a+\sum_k\frac{T_{e,k}}{\prod_{j<k}G_j},\qquad N_{out}=G_{tot}\,kT_{sys}B_n.$$ "
        r"An active stage with noise figure $NF$ has $T_e=(F-1)T_0$ with $F=10^{NF/10}$ and $T_0=290$ K (3 dB: 288.6 K); a matched passive loss $L=1/G$ at the physical temperature $T_p$ has $T_e=(L-1)T_p$. "
        r"For the default chain (LNA 20 dB with NF 3 dB, then a 3 dB cable at 290 K, $T_a=290$ K): $T_{sys}=290+288.6+288.6/100=581.5$ K and $N_{in}=kT_{sys}B_n=8.03\times10^{-18}$ W in 1 kHz "
        r"(-140.95 dBm)."),
    Der("Coherent sum and the interference term",
        r"The port phasor is linear in the echoes, $b=\sum_ib_i$ with $b_i=\sqrt{q_pA_{e0,i}}\,a_ie^{-jL_i}$. The coherent power $P_{coh}=\tfrac12|b|^2$ expands into "
        r"$$\sum_iP_i+\sum_{i<j}|b_i||b_j|\cos(\phi_i-\phi_j),\qquad P_i=\tfrac12|b_i|^2,\ \phi_i=\arg b_i.$$ "
        r"The first sum is the incoherent power; the second is the interference, which oscillates at the difference of the echo frequencies and averages to zero over a whole number of beat periods. "
        r"Because the chain is linear, the output phasor of the whole scene is the sum of the output phasors of the targets: selecting an echo for viewing is a display choice and never removes a target "
        r"from the scene."),
    Der("Budget versus one seeded realization",
        r"The budget fixes second-order statistics. A real band-limited noise waveform of one-sided voltage density $s_0$ over the band $B_n$ has the variance $\sigma^2=s_0B_n=R_MN_{out}$. The complex "
        r"envelope $z=I+jQ$ with $v=\mathrm{Re}\{ze^{j2\pi f_{ref}t}\}$ is circular with $E|z|^2=2\sigma^2$ and $\mathrm{Var}(I)=\mathrm{Var}(Q)=\sigma^2$. The seeded realization is a sum of independent "
        r"Gaussian bin amplitudes whose ENSEMBLE variance is exactly $\sigma^2$, so its mean power over a record equals the budget only on average: by Parseval the sample mean square is a sum over the "
        r"$M_{eff}$ effective bins, a scaled chi-square variable with relative standard deviation $1/\sqrt{M_{eff}}$, $M_{eff}\approx B_nT_{obs}$. One draw therefore lies within a few $1/\sqrt{M_{eff}}$ "
        r"of the budget and is not equal to it; the budget (kind model_prediction) and the draw (kind realization) are different objects and are labelled so."),
    Der("Why a spectral bin can stand above the noise floor",
        r"With the normalised DFT $Z_k=\frac1n\sum_mz_me^{-j2\pi km/n}$, Parseval gives $\sum_k|Z_k|^2=\overline{|z|^2}$. White noise of mean square $2RN$ in the band $B_n$ spreads over "
        r"$n_b=B_n/\Delta f=B_nT_{obs}$ bins, so the mean noise power per bin is $2RN/n_b$. A coherent tone of power $P$ puts $|Z_k|^2=2RP$ in one bin. The ratio of the two is "
        r"$$\frac{2RP}{2RN/n_b}=\mathrm{SNR}_{RF}\,B_nT_{obs},$$ the coherent integration gain of the record. A tone can sit far above the floor of its bin while the RF SNR is below 0 dB."),
)

_UN5 = (
    Unit(r"G_r,\ G_{ref}", "receive antenna power gain (linear) and its value at $f_{ref}$", "1"), Unit(r"A_{e0}", "effective aperture, matched and co-polarised", "m^2"),
    Unit(r"q_p,\ q_m", "polarisation and mismatch factors of the antenna model ($q_m=1$ here)", "1"), Unit(r"Q_b", "power density of the echo at the radar", "W/m^2"),
    Unit(r"f_{echo,i}", "echo frequency of target $i$ (Doppler included)", "Hz"), Unit(r"P_{av},\ P_{del}", "available and delivered power at the antenna port", "W"),
    Unit(r"b", "port power-wave phasor relative to the transmitted phase", "W^0.5"), Unit(r"R_{ref},\ R_k,\ R_M", "reference impedance, impedance after stage $k$, output impedance", "ohm"),
    Unit(r"v,\ V_{pk}", "complex peak voltage amplitude and its magnitude", "V"), Unit(r"G_k,\ G_{tot}", r"power gain of stage $k$ and of the chain (linear; dB = $10\log_{10}$)", "1"),
    Unit(r"\theta_k", "insertion phase LAG of stage $k$", "rad"), Unit(r"NF,\ F", "noise figure and noise factor", "dB, 1"), Unit(r"T_0,\ T_a,\ T_p", "reference, antenna-port and physical temperatures", "K"),
    Unit(r"T_e,\ T_{sys}", "equivalent input noise temperature and system temperature at the antenna port", "K"), Unit(r"k", "Boltzmann constant", "J/K"),
    Unit(r"B_n", "idealised one-sided noise bandwidth", "Hz"), Unit(r"N_{in},\ N_{out}", "noise power at the antenna port and at the output", "W"), Unit(r"\mathrm{SNR}_{RF}", "RF signal-to-noise ratio at the antenna port", "1"),
    Unit(r"M_{eff},\ T_{obs}", "effective number of DFT bins of the noise band; record duration", "1, s"))

SCOPE_5 = U.ScopeText(
    scope_id=SCOPE_IDS["B5"], block="B5", title="Scope 5 - Reception (RX)",
    objective=(r"Follow each echo from the radar aperture to the output of the receive chain: how the antenna turns a power density into an available power and a voltage, how an ideal chain scales and "
               r"rotates it, how several echoes add coherently, and what a noise budget and one seeded noise realization each mean - and why they are not the same thing."),
    question=(r"How much signal, and how much noise, reaches the output of the receive chain for each target and for all targets together, and what changes when I change the antenna, the gains, the "
              r"noise bandwidth or the seed?"),
    equations=_EQ5, derivations=_DER5, units=_UN5,
    assumptions=(
        r"The receive antenna is ideal: passive, linear, no delay and no phase; the mismatch factor is $q_m=1$ and the polarisation loss factor of the laboratory acts in the "
        r"effective reflection of the targets.",
        r"Polarisation: ONE loss factor reaches the engine, either the scalar input (model 'scalar') or the value DERIVED by polarization.monostatic_link (model 'states') from fully polarised "
        r"transmit and receive states and an odd-bounce target (identity scattering matrix): $\mathrm{PLF}=|p_t\cdot a_{rx}|^2$ for unit Jones vectors, so one circular antenna used both ways "
        r"sees no echo and the opposite sense sees all of it. Never both (no double counting). The scattering of a real target, depolarisation, elliptical states and a direction-dependent "
        r"polarisation are not modelled (UNKNOWN for the laboratory).",
        r"A receive pattern is evaluated about its own boresight: the radar x axis, or a rotated boresight (azimuth, elevation; roll 0) through antenna_pattern.PlacedAntenna; the direction "
        r"rule is judged in that antenna frame.",
        r"Far field: the port power $Q_bA_{e0}$ is a far-field law; the indicator needs a DECLARED aperture size $d$ (the larger of rx.aperture_size_m and the largest dimension of a "
        r"selected receive aperture pattern) and is NOT_EVALUATED without one.",
        r"The receive chain is an ordered set of ideal, linear, memoryless stages, flat over the band and matched at real reference impedances; no saturation, no compression, no bandwidth limit and no "
        r"receiver delay (a delay needs the Stage 3 result at $t-\tau_{rx}$ and is deferred).",
        r"Noise is thermal, Gaussian, zero-mean, stationary and white over ONE idealised rectangle of width $B_n$ (classical density $kT$, no zero-point term); the stage noises are uncorrelated and the "
        r"source is matched; the antenna temperature is an input; passive stages are at 290 K (a declared assumption, not a lab field).",
        r"Peak complex-envelope convention for signal and noise: $P=E|x|^2/2$.",
        r"A seeded noise realization is one draw of that model, periodic with the record; it is inserted at the mixer (block B6). Laboratory noise values are UNKNOWN.",
        r"Everything is SYNTHETIC: gains, losses, temperatures and bandwidths are EXAMPLES."),
    validity=_validity_lines("B5"),
    correspondence=(
        Corr("NB-B3", "sections 2-8 (receive antenna: effective aperture and the two frequency laws, far field, port power over a chirp, coherent against incoherent, echo frequency)",
             ("receiver.ReceiveAntennaConfig", "receiver.port_quantities")),
        Corr("NB-B3", "sections 11-16 (delivered power, port voltage, gain budget in dB, phasor through the chain, why there is no receiver delay)",
             ("rx_chain.RxStage", "rx_chain.ReceiverChainConfig", "rx_chain.receive_chain")),
        Corr("NB-B3", "sections 20-27 (noise floor, noise temperature and figure, cascade, RF SNR against range and bandwidth, the factor two of the envelope, mismatch refusal)",
             ("rx_noise.StageNoise", "rx_noise.NoiseConfig", "rx_noise.noise_budget", "rx_noise.rf_snr", "rx_noise.passive_noise_temperature", "rx_noise.noise_temperature_from_db")),
        Corr("NB-B3", "sections 29-33 (the integrated receiver, one example target plane by plane, coherent against incoherent)",
             ("stage4.simulate", "ext_mixer.build_stage4", "motion_scene.receive")),
        Corr("record:build_ext/E4", "seeded time-domain realization of the Stage 4 noise: budget against realization, insertion planes, no double counting",
             ("rx_noise_time.FlatBandNoisePSD", "rx_noise_time.realize_envelope_noise", "rx_noise_time.realize_rf_noise", "rx_noise_time.NoiseRegistry")),
        Corr("record:build_ext/E2", "pattern factors and polarisation loss factor in the effective reflection; the polarisation link of the 'states' model; a rotated boresight",
             ("antenna_pattern.effective_target_reflection", "polarization.polarization_loss_factor", "polarization.monostatic_link", "polarization.PolarizationState",
              "antenna_pattern.PlacedAntenna"))),
    interpretation=_interpretation("B5"),
    limitations=(
        "Everything in this scope is SYNTHETIC: gains, losses, temperatures and bandwidths are EXAMPLES, laboratory noise values are UNKNOWN and nothing is certified.",
        r"$\mathrm{SNR}_{RF}$ is the SNR at the antenna port in the stated $B_n$: it is NOT the SNR after the mixer, the IF filter or the processing, and it is NOT a detection probability.",
        "A noise realization has no bound (N-NOISE-BOUND, NOT_EVALUATED, never certified); the budget is an expected value.",
        "A mismatched source (q_m different from 1) would make the matched-source noise figure meaningless: the laboratory keeps q_m = 1 and does not model mismatch.",
        "For a scene with an oscillating target the Stage 4 numerical bounds of the port phasor and output voltage are NOT_EVALUATED (NaN); the echo-frequency error bound is withheld on those rows.",
        "No receiver delay, no saturation, no phase noise, no 1/f noise, no leakage of the receiver; the chain is ideal and linear.",
        "One seed is one draw: a single noisy trace is not a statistic. Selecting an echo for viewing hides a curve, it never deactivates the physical target."),
    references=(
        _richards("section 1.3.2, eqs. (1.11)-(1.12) and far-field text", "PDF pp. 45, 49",
                  "The effective aperture collects the power density of a wave into a power, and the gain is 4 pi times the effective aperture over lambda squared; the far field starts at a distance of "
                  "the order of the squared aperture size over the wavelength."),
        _richards("section 2.4, eqs. (2.76)-(2.84)", "PDF pp. 142-146",
                  "Thermal noise density kT, the noise bandwidth of the receiver, the equivalent noise temperature of a stage, the noise factor and the SNR form of the range equation; complex receiver "
                  "noise has independent quadratures of equal power."),
        Ref(MAHAFZA[0], MAHAFZA[1], "eqs. (5.118)-(5.136)", "PDF pp. 236-240",
            "Noise figure, effective noise temperature, system temperature and the cascade of stages (Friis); a worked four-stage example."),
        Ref(JANKIRAMAN[0], JANKIRAMAN[1], "eqs. (4.8)-(4.12)", "PDF pp. 95-99",
            "Noise figure of a single stage, of an attenuator and of a cascade in the Friis form."),
        _richards("appendix A.4.3-A.4.5, eq. (A.120)", "PDF pp. 826-832",
                  "White noise through an ideal low-pass filter of width B has an autocorrelation proportional to sinc(B t): samples a Nyquist interval apart are uncorrelated and oversampled "
                  "noise is correlated.")),
    plots=(
        _plot("s5.echoes_sum", "Individual echoes and their coherent sum",
              "How much does each echo contribute at the output of the receive chain, and how do the echoes of several targets combine?",
              ("x: time [s].",
               "y: peak voltage across the output impedance in V (the magnitude of the complex envelope), or power in W or dBm; the label says which. Three viewing modes: ONE target, the SEPARATE "
               "contributions of all enabled targets, or the combined COHERENT received signal."),
              ("Height is the magnitude of the complex phasor referred to the transmitted phase: a flat trace is a steady echo, a ripple is interference.",
               "One colour per target; the coherent sum has its own colour. Selecting a view hides or shows curves only: it never disables the physical target."),
              (r"Each target's port phasor $b_i$ is formed from its echo amplitude, its phase lag and the receive-antenna scale $\sqrt{q_pA_{e0}(f_{echo,i})}$, then propagated through the chain; the "
               r"coherent sum adds the complex phasors, the incoherent sum adds powers.",
               "The polarisation loss factor (the scalar input, or the value derived from the polarisation states) scales the power of EVERY echo by the same factor: the shapes and the "
               "interference pattern do not change, only the level.",
               "The scene is the SAME in the three modes: only the displayed subset changes. Instants masked by the Stage 3 numerical mask are NaN."),
              ("One target: the individual and the coherent traces coincide.",
               r"Two echoes of different echo frequency: the coherent magnitude oscillates between $|a_1-a_2|$ and $a_1+a_2$ at the difference frequency; over whole beat periods its mean power equals "
               r"the incoherent sum; with equal amplitudes it can vanish.",
               r"A weak echo next to a strong one appears as a ripple of relative size $a_2/a_1$ on the coherent trace, not as a separate trace.",
               r"Echo magnitudes follow $R^{-2}$ and the antenna law: with 'constant_gain' a ramp loses 1.83 dB across the laboratory-class sweep."),
              ("A window shorter than the beat period shows part of the oscillation and the coherent sum looks like a drift.",
               "The magnitude hides the phase: two phasors of equal size and opposite phase cancel while each individual trace stays large.",
               r"Amplitudes depend on the declared impedance and on the peak convention ($V_{pk}=\sqrt{2PR}$); masked instants are gaps."),
              ("Valid: the size of each echo at the output, the effect of coherent addition, the dependence on gain, loss, range and antenna law.",
               "Unsupported: detection or resolution statements, anything about noise (see the next plots), and an incoherent reading of the coherent trace over a short window.")),
        _plot("s5.before_after", "Signals before and after the receive chain",
              "What does the receive chain do to each echo and to the sum - how much level, how much phase, and (if a noise budget is declared) how much noise?",
              ("x: time [s] (or the stage index in a per-stage view).",
               "y: peak voltage in V or power in W / dBm, and the phase in rad when the phase panel is shown; the antenna-port values and the output values share the axis so the ratio can be read."),
              ("Height is a peak voltage or a power; the difference of two traces in dB is the gain between their planes. Port and output have different colours; labelled lines mark the noise of "
               "the budget when a budget is declared.",
               r"Two different noise lines exist and are named in the legend: 'noise rms at the output / port (budget)' is the rms $\sigma=\sqrt{R N}$ of ONE quadrature branch (the real passband "
               r"noise), and, in the noise-window panel of a realization, 'noise envelope rms (budget)' is the rms of the COMPLEX envelope, $\sqrt{E|z|^2}=\sqrt2\,\sigma$. The signal axis is a PEAK "
               r"voltage while a noise line is an rms, so the visual ratio is not the SNR: $\mathrm{SNR}_{power}=(V_{pk}/\sqrt2)^2/\sigma^2=V_{pk}^2/(2\sigma^2)$.",
               "'Clean' is the deterministic signal; 'noisy' adds ONE seeded realization and is labelled 'realization'."),
              (r"Port: $v_{port}=\sqrt{R_{ref}}\,b_{del}$. Output: each stage multiplies the phasor by $\sqrt{G_kR_k/R_{k-1}}\,e^{-j\theta_k}$ (rx_chain.receive_chain).",
               "The budget ($T_{sys}$, $N$, SNR) is rx_noise.noise_budget / rf_snr: expected values (kind model_prediction). A realization is drawn by the E4 module with exactly the budget statistics at "
               "the stated plane (kind realization).",
               "If a clean / noisy comparison is not scientifically supported for the configuration (for example a swept envelope realization), the plot says REFUSED or NOT_EVALUATED instead of drawing one."),
              ("The default chain (LNA +20 dB, cable -3 dB) raises the power by 17 dB (x50.1) and the voltage by x7.08; a 1:4 transformer stage doubles the voltage and leaves the power unchanged; the phase "
               "stage rotates the phase by a constant and changes no level.",
               r"The noise rms of the budget is a single number; a realization fluctuates around it and its sample power differs from the budget by about $1/\sqrt{M_{eff}}$.",
               "The SNR of the budget is a ratio of expected powers; a noisy trace shows what that ratio looks like for one draw. With the laboratory-class scene (1 kHz band, 1.5 m) the RF SNR is of the "
               "order of a hundred decibels, so the noisy trace is indistinguishable from the clean one at any plot scale: lower the SNR (a larger noise bandwidth, a longer range, a smaller cross "
               "section) until the draw is visible."),
              ("The chain is ideal: no saturation, no bandwidth limit, no receiver delay; a 'noisy' trace of a large gain does not clip.",
               "Seed, record length and bandwidth change the draw; one noisy trace is not a statistic.",
               "Plane impedances change voltages but not powers: compare powers in dB when the impedances differ.",
               "A seeded draw needs the budget switched on (rx.noise_enabled) and the CW waveform in INTEGRATED mode; on a swept scene (and in isolated mode, whose upstream is the canonical ramp) it is "
               "NOT_EVALUATED (R-NOISE-ENV-SWEPT), at RF rate on a GHz scene REFUSED (R-NOISE-RF-GHZ). A noise band narrower than the sweep (validity V5-BAND) flags the RF SNR as out of band."),
              ("Valid: gains, phase insertion, the difference between budget and realization, the signal level (peak) against the noise rms at the antenna port, read through the SNR formula above.",
               "Unsupported: the SNR after the mixer, the filter or the processing; detection probability; any hardware noise value (laboratory noise values are UNKNOWN); a bound on the noise "
               "(not certified).")),
        _plot("s5.spectra", "Spectra before and after the receive chain",
              "What do the received signals and the noise look like in frequency, and how far does the signal stand above the noise floor?",
              ("x: frequency in Hz (the offset from the stated reference carrier, or the RF-equivalent frequency).",
               "y: amplitude spectrum in V, or spectral level in dB relative to a stated reference; the label states the normalisation (a bin-centred tone reads its peak amplitude)."),
              ("Height is spectral level: a flat floor is noise, a narrow peak a tone, a plateau a swept band. Port, output, noise realization and budget level have different colours: the budget floor "
               "is a smooth line (an expected value), a realization is jagged.",),
              ("Windowed transform of the sampled port and output signals (extension E1 interface). The chain is linear and flat, so the output spectrum is the port spectrum scaled by the total gain and "
               "rotated by the phase.",
               r"Noise: the budget gives the expected power per bin $2RN/n_b$ in the band $B_n$; the realization is the E4 draw."),
              (r"The shape does not change through the chain; the level shifts by $G_{tot}$ dB. The bin-level ratio of signal to floor is $\mathrm{SNR}_{RF}B_nT_{obs}$: a tone can sit tens of dB above "
               r"the floor of its bin while the RF SNR is below 0 dB.",
               "The bins of a realization fluctuate (each bin power is exponentially distributed, its standard deviation equals its mean); averaging bins or records smooths them and the mean floor equals the budget.",
               r"A signal outside the noise band $B_n$ is flagged: the budget is not defined there."),
              ("Window leakage can lift the floor next to a strong line; bins at the band edge carry a fractional share of the noise.",
               "The spectrum of one draw is not the power spectral density: it is one jagged sample of it.",
               "The floor depends on the record length through the bin width, not through the noise power."),
              (r"Valid: the levels and shapes of the simulated spectra, the budget floor and the coherent integration gain $B_nT_{obs}$.",
               "Unsupported: that the bin-level SNR is the SNR of a detector, or that the idealised flat rectangle of width $B_n$ is the shape of a real receiver.")),
    ))

# ====================================================================================================== SCOPE 6 - MIXER AND I/Q
PLOT_IDS_6 = ("s6.rf_lo", "s6.mixer_out", "s6.spectra", "s6.iq_traces", "s6.iq_overlay", "s6.iq_plane")

_EQ6 = (
    Eq("Product identity", r"\cos a\,\cos b=\tfrac12\big[\cos(a-b)+\cos(a+b)\big]", r"the origin of the difference and the sum components"),
    Eq("Mixer output", r"v_{IF}=k_m\,v_{RF}\,v_{LO}=v_{diff}+v_{sum},\qquad v_{LO}=A_{LO}\cos(\varphi_{TX}+\theta_{LO})",
       r"$v_{RF}=\mathrm{Re}\{\tilde v\,e^{j\varphi_{TX}}\}$ with $\tilde v$ the complex peak voltage of the receiver output relative to $\varphi_{TX}$; the LO is a coherent copy of the transmitted phase"),
    Eq("Difference and sum components", r"v_{diff}=g\,\mathrm{Re}\{\tilde v\,e^{-j\theta_{LO}}\},\qquad v_{sum}=g\,\mathrm{Re}\{\tilde v\,e^{j(2\varphi_{TX}+\theta_{LO})}\}",
       r"the difference has no carrier (the beat); the sum oscillates near $f_{TX}+f_{echo}$ with the same amplitude"),
    Eq("Conversion constant", r"g=\tfrac12\,k_mA_{LO}\ \ (\text{multiplier}),\qquad g=\sqrt{G_c\,R_{IF}/R_{RF}}\ \ (\text{conversion gain})",
       r"$G_c$ the conversion (power) gain, $R_{IF}$ the IF load, $R_{RF}$ the receiver output impedance"),
    Eq("Frequencies of the mixer", r"\Delta f=f_{TX}-f_{echo},\qquad f_b=-\Delta f=-S\tau+f_D,\qquad f_{sum}=f_{TX}+f_{echo}",
       r"$f_b$ is the frequency of the complex envelope (echo times conjugate LO); a real channel shows only $|\Delta f|$"),
    Eq("Beat of a ramp (first order)", r"f_b=-\frac{2SR}{c}-\frac{2v}{\lambda},\qquad S=\frac{B}{T_c}", r"$R$ range, $v$ radial velocity (positive receding), $\lambda$ the wavelength"),
    Eq("Beat phase of a CW signal", r"\arg z=\arg\Gamma-\frac{4\pi R(t_r)}{\lambda}-\Theta-\theta_{LO}\quad(\mathrm{mod}\ 2\pi)",
       r"$\Theta$ is the insertion phase of the receive chain; the phase is WRAPPED, never unwrapped here"),
    Eq("Quadrature pair", r"z=I+jQ=a\,z_0+b\,z_0^{*}+c,\quad a=\tfrac12\big[1+(1+\epsilon)e^{-j\varphi_e}\big],\ \ b=\tfrac12\big[1-(1+\epsilon)e^{j\varphi_e}\big],\ \ c=\gamma+j\kappa",
       r"$z_0=g\,\tilde v\,e^{-j\theta_{LO}}$ is the ideal difference envelope; $\epsilon$ gain error of Q, $\varphi_e$ quadrature phase error, $\gamma,\kappa$ offsets"),
    Eq("Image ratio", r"\mathrm{ISR}=\frac{|b|^2}{|a|^2}=\frac{\epsilon^2+4(1+\epsilon)\sin^2(\varphi_e/2)}{(2+\epsilon)^2-4(1+\epsilon)\sin^2(\varphi_e/2)}\approx\frac{\epsilon^2+\varphi_e^2}{4}",
       r"$\mathrm{IRR}_{dB}=-\mathrm{ISR}_{dB}$; a single constant-frequency tone in the linear model"),
    Eq("The I/Q ellipse", r"z_0=r\,e^{j\omega t}\;\Rightarrow\;z=r\,(a\,e^{j\omega t}+b\,e^{-j\omega t}):\quad \text{semi-axes } r(|a|+|b|)\ \text{and}\ r(|a|-|b|)",
       r"a circle only for $b=0$ (ideal quadrature)"),
    Eq("The real channel", r"I=\mathrm{Re}\,z_0=|z_0|\cos(2\pi f_bt+\phi_0)", r"unchanged when $(f_b,\phi_0)\to(-f_b,-\phi_0)$: the sign of the beat is not observable in one real channel"),
)

_DER6 = (
    Der("Product to sum: the difference and the sum component",
        r"Write the RF voltage as $v_{RF}=V\cos(\varphi_{TX}-L-\Theta)$, with $V$ the peak amplitude, $L$ the phase lag of the echo and $\Theta$ the insertion phase of the chain, and the LO as "
        r"$A_{LO}\cos(\varphi_{TX}+\theta_{LO})$. With $\cos a\cos b=\frac12[\cos(a-b)+\cos(a+b)]$, "
        r"$$v_{IF}=\frac{k_mVA_{LO}}2\Big[\cos(L+\Theta+\theta_{LO})+\cos\big(2\varphi_{TX}-L-\Theta+\theta_{LO}\big)\Big].$$ "
        r"The first cosine has no carrier: it is the difference component $v_{diff}=gV\cos(L+\Theta+\theta_{LO})=g\,\mathrm{Re}\{\tilde ve^{-j\theta_{LO}}\}$ with $\tilde v=Ve^{-j(L+\Theta)}$ and $g=k_mA_{LO}/2$. "
        r"The second oscillates near $f_{TX}+f_{echo}$, about twice the carrier, with the same amplitude: it is $v_{sum}$. On a ramp $L$ changes slowly (the beat), so the difference is a slow wave; "
        r"removing the sum component is the job of the IF filter (block B7), not of this block."),
    Der("Beat frequency of a ramp",
        r"The echo of a static target is the transmitted wave delayed by $\tau=2R/c$, so $f_{echo}(t)=f(t-\tau)$. Inside a ramp $f(t)=f_0+St$, hence $f_{echo}=f_{TX}-S\tau$ and, with a Doppler shift, "
        r"$$f_b=f_{echo}-f_{TX}=-S\tau+f_D=-\frac{2SR}{c}-\frac{2v}{\lambda}.$$ "
        r"The phase of $v_{diff}$ is $L+\Theta+\theta_{LO}$ and $L=\varphi_{TX}(t)-\varphi_{TX}(t-\tau)-\arg\Gamma$ grows at the rate $2\pi\Delta f$ with $\Delta f=f_{TX}-f_{echo}=-f_b$. A real channel therefore "
        r"shows the frequency $|\Delta f|$ whichever sign $f_b$ has, while the complex envelope keeps $e^{+j2\pi f_bt}$. For the laboratory-class scene ($S=2.525\times10^{10}$ Hz/s, $R=1.5$ m): $f_b=-253$ Hz."),
    Der("From two real branches to the widely-linear form",
        r"The I branch is the real mixer above: $I_{diff}=\mathrm{Re}\,z_0$ with $z_0=g\,\tilde ve^{-j\theta_{LO}}$. The Q branch uses the LO $A_{LO}\cos(\varphi_{TX}+\theta_{LO}+\pi/2+\varphi_e)$ and the gain "
        r"$1+\epsilon$: $Q_{diff}=(1+\epsilon)\,\mathrm{Re}\{z_0e^{-j(\pi/2+\varphi_e)}\}=(1+\epsilon)\,\mathrm{Im}\{z_0e^{-j\varphi_e}\}$. With $z_0=x+jy$ this is $(1+\epsilon)(y\cos\varphi_e-x\sin\varphi_e)$. "
        r"Form $z=(I_{diff}+\gamma)+j(Q_{diff}+\kappa)$ and substitute $x=(z_0+z_0^*)/2$, $y=(z_0-z_0^*)/(2j)$: "
        r"$$z=\tfrac12\big[1+(1+\epsilon)e^{-j\varphi_e}\big]z_0+\tfrac12\big[1-(1+\epsilon)e^{j\varphi_e}\big]z_0^*+\gamma+j\kappa .$$ "
        r"For ideal quadrature ($\epsilon=\varphi_e=0$) $a=1$, $b=0$ and $z=z_0$: the line sits at $+f_b$ and its sign is preserved. An imbalance adds the image $b\,z_0^*$ at $-f_b$; the offsets add a constant, "
        r"a line at 0 Hz."),
    Der("Image ratio and the shape of the I/Q ellipse",
        r"From the definitions, $|a|^2=\frac14[1+(1+\epsilon)^2+2(1+\epsilon)\cos\varphi_e]$ and $|b|^2=\frac14[1+(1+\epsilon)^2-2(1+\epsilon)\cos\varphi_e]$. With $1+(1+\epsilon)^2=\epsilon^2+2(1+\epsilon)="
        r"(2+\epsilon)^2-2(1+\epsilon)$ and $1-\cos\varphi_e=2\sin^2(\varphi_e/2)$: $|b|^2=\frac14[\epsilon^2+4(1+\epsilon)\sin^2(\varphi_e/2)]$ and $|a|^2=\frac14[(2+\epsilon)^2-4(1+\epsilon)\sin^2(\varphi_e/2)]$, "
        r"which is the ratio of the equation. For small errors $\mathrm{ISR}\approx(\epsilon^2+\varphi_e^2)/4$: 0.1 dB ($\epsilon=0.01158$) gives -44.8 dB and 1 degree gives -41.2 dB (the approximation rounds "
        r"these to about -44.7 dB). A tone $z_0=re^{j\omega t}$ gives $z=r\,(a\,e^{j\omega t}+b\,e^{-j\omega t})$, an ellipse with semi-axes $r(|a|+|b|)$ and $r(|a|-|b|)$; it is a circle only for $b=0$."),
    Der("Why one real channel cannot show the sign of the beat",
        r"The real channel is $I=\mathrm{Re}\,z_0=|z_0|\cos(2\pi f_bt+\phi_0)$. Since $\cos x=\cos(-x)$, the pairs $(f_b,\phi_0)$ and $(-f_b,-\phi_0)$ give the same samples: the spectrum of a real signal is "
        r"symmetric, with lines at $\pm|f_b|$ of half the amplitude each, and an approaching and a receding target of the same $|f_b|$ cannot be told apart. The quadrature pair $z=I+jQ=|z_0|e^{j(2\pi f_bt+\phi_0)}$ "
        r"has a single line at $+f_b$: for $f_b>0$ the peaks of $Q$ come a quarter period AFTER those of $I$ (the point $(I,Q)$ turns counter-clockwise), for $f_b<0$ a quarter period BEFORE (clockwise)."),
)

_UN6 = (
    Unit(r"v_{RF},\ \tilde v", r"RF voltage at the mixer input and its complex peak amplitude relative to $\varphi_{TX}$", "V"), Unit(r"v_{LO},\ A_{LO},\ \theta_{LO}", "local-oscillator voltage, its peak amplitude and constant phase", "V, V, rad"),
    Unit(r"k_m", "multiplier constant", "1/V"), Unit(r"g", "voltage conversion constant of the difference (and sum) term", "1"),
    Unit(r"G_c,\ R_{IF},\ R_{RF}", "conversion power gain, IF load and RF (receiver output) impedance", "1, ohm, ohm"), Unit(r"v_{IF},\ v_{diff},\ v_{sum}", "mixer output, difference and sum components across $R_{IF}$", "V"),
    Unit(r"\varphi_{TX}(t)", "phase of the transmitted signal", "rad"), Unit(r"L,\ \Theta", "phase lag of the echo; insertion phase of the receive chain", "rad"),
    Unit(r"f_{TX},\ f_{echo},\ f_{sum}", "transmitted, echo and sum frequencies", "Hz"), Unit(r"\Delta f,\ f_b", r"frequency difference $f_{TX}-f_{echo}$ and complex beat $f_b=-\Delta f$", "Hz"),
    Unit(r"S,\ \tau,\ f_D", "ramp slope, two-way delay, Doppler shift", "Hz/s, s, Hz"), Unit(r"z=I+jQ,\ z_0", "complex difference of the quadrature pair and its ideal value", "V"),
    Unit(r"\epsilon,\ \varphi_e", "relative gain error of Q and quadrature phase error", "1, rad"), Unit(r"\gamma,\ \kappa", "DC offsets at the I and Q IF outputs", "V"),
    Unit(r"a,\ b,\ c", "coefficients of the widely-linear form ($a$, $b$ dimensionless, $c$ in V)", "1, 1, V"), Unit(r"\mathrm{ISR},\ \mathrm{IRR}", "image-to-signal and image-rejection ratio", "1 (dB)"))

SCOPE_6 = U.ScopeText(
    scope_id=SCOPE_IDS["B6"], block="B6", title="Scope 6 - Mixer and I/Q",
    objective=(r"Understand mixing as multiplication by a copy of the transmitted signal: the product has a slow DIFFERENCE component (the beat, which carries range and Doppler) and a fast SUM component; "
               r"see how quadrature (I and Q) keeps the sign of the beat that one real channel loses, and what gain error, phase error and DC offsets do to the I/Q plane."),
    question=(r"What does the mixer deliver for the echoes of my targets - which lines, at which frequencies, with which amplitudes and phases - and how do the choice of architecture and the "
              r"imperfections of the quadrature pair change what I see?"),
    equations=_EQ6, derivations=_DER6, units=_UN6,
    assumptions=(
        r"The mixer is an ideal multiplier or a fixed-conversion mixer, memoryless and flat in frequency; the LO is a coherent copy of the transmitted phase $\varphi_{TX}$ plus a constant $\theta_{LO}$; "
        r"there is no LO phase noise.",
        r"The RF input is matched and unloaded; the RF voltage is $\mathrm{Re}\{\tilde ve^{j\varphi_{TX}}\}$ across the output impedance of the receive chain.",
        "Nothing is filtered in this block: the sum component is kept where it is evaluated; the IF filter is block B7.",
        r"Quadrature: two identical real mixer cells; the Q branch has the gain $1+\epsilon$ and an LO phase error $\varphi_e$, both constant and frequency independent; DC offsets are additive constants at the IF output.",
        "Receiver-path and LO-path delays are constant and exact; only their difference acts on the beat.",
        r"Leakage (optional, off by default): ONE coherent leakage wave at the mixer RF input (TX-RX coupling or LO self-mixing) and at most ONE post-mixer feedthrough, from mixer_leakage through "
        r"ext_mixer. Every amplitude, phase, delay and ratio is an ASSUMED educational value; the coupling, isolation, leakage delays and mechanisms of the laboratory are UNKNOWN. The leak is "
        r"mixed exactly like an echo and its term is ADDED to the channel, $z=a(z_0+z_L)+b(z_0+z_L)^*+c$ with $z_L=gV_Le^{-j(\psi_d-\psi_{lo}+\theta_{LO}-\theta_L)}$ for the coupling "
        r"($\psi_D=\varphi_{TX}(t)-\varphi_{TX}(t-D)$, $\theta_L$ the leak phase). The feedthrough is an RF-scale term injected at the IF port after the imbalance: part of the 'total' output only.",
        r"A seeded noise realization (envelope rate for a CW LO, or RF rate) is one draw of the Gaussian, zero-mean, stationary, flat-band model; additive mixer noise is one-sided and flat in a declared band.",
        r"PHYSICALLY MODELLED (kind physical_real): the real voltages $v_{diff}$, $v_{sum}$, the total, and the real I and Q branch voltages. BASEBAND EQUIVALENTS (kind representation): the phasors $\tilde v$, "
        r"the complex envelope $z$, $|z|$ and $\arg z$, and the components $a z_0$, $b z_0^*$ and $c$: they are mathematical combinations of two real voltages, not a voltage across one load, and not ADC outputs.",
        "In laboratory-class scenes the RF carrier is never sampled: the mixer inputs are shown as baseband-equivalent phasors relative to $\\varphi_{TX}$ and the sum component is NOT_EVALUATED; real RF-rate "
        "waveforms exist only on the scaled educational scene.",
        "Everything is SYNTHETIC: conversion constants, imbalances, offsets and delays are EXAMPLES."),
    validity=_validity_lines("B6"),
    correspondence=(
        Corr("NB-C1", "sections 2-6 (RF times LO: one product and two components, conversion gain and impedances, stationary CW, near-zero beat, the FMCW beat: magnitude and sign)",
             ("mixer.MixerConfig", "mixer.mix_real", "mixer.example_conversion_gain_mixer")),
        Corr("NB-C1", "sections 16-22 (one real channel against I + jQ, gain and phase errors and the image ratio, the image component, DC offsets, both branches keep their sum components)",
             ("iq.IQConfig", "iq.mix_iq", "iq.image_ratio", "iq.iq_coefficients", "iq.gain_error_from_db")),
        Corr("NB-C1", "sections 26-29 (where the delays act, beat against differential delay, equal delays, receiver against LO delay)", ("mixer_delay.DelayConfig",)),
        Corr("NB-C1", "sections 47-52 (where RF noise lands, the Stage 4 budget at the IF, additive mixer noise, I/Q noise, the sideband picture)", ("mixer_noise.rf_noise_from_stage4", "mixer_noise.MixerNoiseConfig")),
        Corr("NB-C1", "sections 57-59 (the integrated Stage 5 chain and one example scene end to end)", ("stage5.simulate",)),
        Corr("record:build_ext/E5", "the integrated mixer of the motion scene and the seeded noise realizations (the laboratory's mixer entry point)",
             ("ext_mixer.simulate", "ext_mixer.ExtendedMixerConfig", "ext_mixer.NoiseInsertion", "ext_mixer.build_stage4")),
        Corr("NB-C1", "sections 37-44 describe LO leakage, feedthrough and self-mixing: the laboratory offers ONE leakage path and ONE feedthrough of them with ASSUMED values "
                      "(mixer.leakage_enabled and the leak / feed fields), drawn in the mixer output, I/Q traces and I/Q plane",
             ("mixer_leakage.mix_real_leakage", "mixer_leakage.mix_iq_leakage", "mixer_leakage.LeakagePath", "mixer_leakage.FeedthroughPath", "mixer_leakage.LeakageConfig"))),
    interpretation=_interpretation("B6"),
    limitations=(
        "Everything in this scope is SYNTHETIC: conversion constants, imbalances, offsets and delays are EXAMPLES, laboratory values are UNKNOWN and nothing is certified.",
        "Leakage: ONE leakage path and ONE feedthrough only, with ASSUMED values (the laboratory leakage is UNKNOWN); no moving-reflector leakage, no nonlinear or dispersive coupling, no DC "
        "removal or calibration. A leak with zero differential delay is a constant that looks like an offset but passes through the imbalance: the two are NOT separable from a short arc or "
        "from the spectrum alone.",
        "No filter, no IF gain, no sampling and no correction or calibration of the imbalance or of the offsets in this block (the correction belongs to the processing scopes).",
        "The sum component is NOT_EVALUATED in the difference-channel formulation of the laboratory-class scenes; the complete output ('total') is REFUSED unless the grid resolves every sum term "
        "(L-MIXER-TOTAL-UNRESOLVED) and cannot be followed by the IF chain (R-IF-TOTAL).",
        r"The image-to-signal ratio is that of a single constant-frequency tone in the linear model; for a phase-modulated near-zero beat (the CW vibration) the image of a harmonic falls on the desired line "
        r"at the opposite harmonic, so the ISR is not an observable two-line ratio and the imbalance appears as a distortion of the ellipse.",
        "The numerical bounds of the mixer output are NOT_EVALUATED (NaN) for any scene with an oscillating target; a seeded realization has no bound (N-NOISE-BOUND).",
        "Converted noise of a swept LO at the envelope rate is REFUSED by name (R-NOISE-ENV-SWEPT); that is not a statement that it is zero.",
        "The phase of z is wrapped, never unwrapped; a short arc of the I/Q plane cannot identify the offsets and the imbalance (they are not identifiable from it)."),
    references=(
        _richards("section 1.3.3, eqs. (1.17)-(1.21)", "PDF pp. 53-55",
                  "The product of two cosines gives a sum and a difference frequency; an I/Q demodulator forms I + jQ, the complex representation of the real signal, with a sign convention for Q."),
        _richards("section 3.4, Fig. 3.18 and eqs. (3.34)-(3.42)", "PDF pp. 208-212",
                  "Gain and phase imbalance of the quadrature pair make an image component at the conjugate frequency; the image-to-signal power ratio depends on the gain mismatch and the phase "
                  "error; a DC offset appears as a false component at zero frequency."),
        _richards("section 4.6.5, eqs. (4.107)-(4.116)", "PDF pp. 277-282",
                  "Stretch processing: mixing a delayed echo with the transmitted ramp gives a beat frequency proportional to the delay and to the ramp slope, with the sign convention of the "
                  "complex product."),
        Ref(JANKIRAMAN[0], JANKIRAMAN[1], "section 6.5.5 (mixer properties)", "PDF pp. 187-191",
            "Qualitative description of mixer behaviour in an FMCW radar: both sidebands reach the IF port, so image-band noise folds onto the IF frequency, and single- and double-sideband noise "
            "figures differ."),
        Ref("J. Park, O. Boric-Lubecke, V. Lubecke", "Arctangent demodulation with DC offset compensation in quadrature Doppler radar receiver systems (IEEE Trans. Microwave Theory Tech. 55(5), 2007)",
            "journal article", "PDF pp. 2-4",
            "A quadrature receiver gives the phase of the target as the arctangent of Q over I; a DC offset displaces the centre of the I/Q arc and must be compensated, for example by circle fitting.")),
    plots=(
        _plot("s6.rf_lo", "RF and LO input signals",
              "What do the two inputs of the mixer look like - the received RF signal and the local oscillator - and how do they differ?",
              ("x: time [s].",
               r"y: voltage in V across the mixer input: $v_{RF}=\mathrm{Re}\{\tilde ve^{j\varphi_{TX}}\}$ and $v_{LO}=A_{LO}\cos(\varphi_{TX}+\theta_{LO})$. In laboratory-class scenes the carrier is far above "
               r"any sampling rate, so the plot shows the BASEBAND-EQUIVALENT phasors relative to $\varphi_{TX}$ (kind representation); real RF-rate waveforms (kind physical_real) are drawn only on the "
               r"scaled educational scene."),
              ("Height is a peak voltage. The RF amplitude is the echo amplitude through the receive chain and the LO amplitude is $A_{LO}$: they differ by orders of magnitude, so they use separate panels "
               "or axes. One colour per target; the LO has its own colour.",
               "In the conversion-gain model the LO amplitude is not a parameter (the conversion constant is given directly), so there is no LO amplitude to draw."),
              ("RF: the output of the receive chain of scope 5 at the mixer input plane; per-target RF phasors are reconstructed from the receiver result. LO: a coherent copy of the transmitted phase plus "
               r"the constant $\theta_{LO}$ (and the LO-path delay if one is set). The mixer is memoryless: it changes neither input.",),
              (r"RF and LO share the carrier phase $\varphi_{TX}(t)$; the echo is the transmitted wave delayed, so the RF phase lags the LO phase by $L+\Theta+\theta_{LO}$ at each instant; on a ramp this lag "
               r"grows at $2\pi\Delta f$.",
               "A moving or oscillating target modulates the lag: the Doppler shift is the slow drift of the RF phase relative to the LO.",
               "With several targets the RF is the coherent sum of their phasors; the LO is one."),
              ("The envelope representation hides the carrier: an apparent 'frequency' in it is the offset from the reference carrier.",
               "On a coarse grid an RF-rate waveform would alias: the engine refuses it, so no aliased trace appears.",
               "Normalising RF and LO for display changes their apparent ratio."),
              ("Valid: amplitudes, the phase lag between RF and LO, what the mixer receives.",
               "Unsupported: the IF output (see the next plots), noise unless a realization is drawn and labelled, LO phase noise (not modelled); an optional leakage wave is not drawn here: its "
               "term is drawn where it acts, in the mixer output and the I/Q plots.")),
        _plot("s6.mixer_out", "Mixer output",
              "What does the mixer deliver: how large is the difference component, where is the sum component, and what do I and Q add?",
              ("x: time [s].",
               r"y: voltage across the IF load $R_{IF}$ in V: the real difference voltage $v_{diff}$ (and, where the grid resolves it, the sum voltage and the total), or the I and Q branch voltages; "
               "the complex difference envelope is a representation."),
              ("Height is a voltage. For the multiplier the difference and the sum components have the same peak (product identity); the total is their sum and oscillates at the carrier scale. "
               "Colours: difference, sum, total, per-target parts.",),
              (r"The accepted Stage 5 mixer through the extended integration (E5): $v_{IF}=k_mv_{RF}v_{LO}$ with the exact retarded-time scene. The difference component uses stable phase lags only (no "
               "absolute RF phase is subtracted); the sum and the total are evaluated only where the sampling resolves them.",
               r"With a leakage path switched on, the dashed traces are its difference-channel terms as the engine returns them (ASSUMED values) and the dotted 'targets only' trace is the "
               r"DIFFERENCE component of the targets alone. On the difference output (mixer.output = difference) the channel is their SUM (voltages add), checked as the derived "
               r"leakage_composition_residual_v. On the total output (mixer.output = total) the channel also holds the sum components of the targets and of the leak and the feedthrough: "
               r"it is NOT targets plus leakage terms, and that residual row is not computed."),
              (r"The difference component is slow: on a ramp a cosine at $|f_b|$; for CW with a vibration a level $gV\cos\phi_0$ with a small wiggle at $f_m$. A DC level depends on the PHASE: it can even be zero.",
               r"The sum component oscillates near $f_{TX}+f_{echo}$ (about twice the carrier) with the same amplitude; in a laboratory-class scene it is never sampled and the plot says NOT_EVALUATED; "
               "requesting it there is REFUSED.",
               r"In the multiplier model, doubling $A_{LO}$ or $k_m$ doubles every IF voltage (the conversion-gain model has neither parameter); the beat frequency does not move.",
               r"Leakage: with zero differential delay a constant level (a DC step of the channel); with a differential delay $\Delta$ on a ramp a slow wave near $-S\Delta$, like an echo at $c\Delta/2$. "
               r"It scales with the leak amplitude and turns with the leak phase; the target terms do not change."),
              ("A zero-beat difference over a short window looks constant: its level depends on the phase, not only on the target strength.",
               "A complex difference trace is a representation: no single real channel outputs it.",
               "The output is unfiltered: the IF filter is block B7, nothing is removed here.",
               "A constant leakage term and a configured DC offset look alike in this plot; only the configuration says which is which (they enter at different places of the I/Q model)."),
              ("Valid: the size and form of the difference component and its dependence on the mixer constants and the LO phase; the size and place of an ASSUMED leakage term in the channel.",
               "Unsupported: the signal after filtering or sampling, the SNR at the IF, any value of the real laboratory leakage (UNKNOWN), any hardware claim.")),
        _plot("s6.spectra", "Input and output spectra of the mixer",
              "How does the mixer move the lines in frequency, and which extra lines do the architecture and the imperfections add?",
              ("x: frequency in Hz (the RF-equivalent frequency or the offset from a stated reference for the inputs, baseband for the outputs); the inputs and the outputs may be on separate panels because the "
               "RF band sits at the carrier and the output at the beat.",
               "y: amplitude spectrum (a bin-centred tone reads its peak amplitude) or dB relative to a stated reference."),
              ("Height is spectral level. Input: the RF lines or band and the LO. Output: the desired line at $+f_b$ (and the mirror at $-f_b$ for the real channel), the image line, the line at 0 Hz, "
               "the noise floor when a realization is drawn. One colour per spectrum.",),
              ("Windowed transform of the sampled inputs and outputs (extension E1 interface). The complex output $z$ gives a one-sided line, the real channel a symmetric pair.",
               r"The resolution is $1/T_{obs}$; zero padding only interpolates."),
              (r"Frequency translation: every RF line at $f_{echo}$ moves to $f_{echo}-f_{LO}=f_b$. A swept RF band and a swept LO collapse to a narrow beat line (dechirping): its position encodes range and "
               r"Doppler, $f_b=-2SR/c-2v/\lambda$.",
               r"Quadrature: one line at $+f_b$. One real channel: lines at $\pm|f_b|$ of half the amplitude. Imbalance: an extra line at $-f_b$ at the ISR below the desired line. Offsets: a line at 0 Hz, which a "
               r"genuine zero-beat target also produces, so the two cannot be told apart from the spectrum alone.",
               "Several targets: one line per target; the image of a strong target can fall on a weak target at the opposite frequency.",
               r"A long record of REPEATED ramps is periodic, so its output is a COMB of lines at multiples of $1/T_{rep}$ (50 Hz for the laboratory-class ramp) under the sinc envelope of one ramp interior, "
               r"centred at $-S\tau$ (the tallest tooth of the laboratory-class scene is at -250 Hz, the nearest multiple of 50 Hz to $-S\tau$, not at the exact beat). The 'one line per target' statement "
               r"holds for the envelope, not tooth by tooth."),
              ("Leakage and window shape smear the lines; their width is $1/T_{obs}$.",
               r"A beat above $f_s/2$ aliases (see the validity list).",
               "For a phase-modulated CW beat the image of a harmonic falls on the desired line at the opposite harmonic: the ISR is not an observable two-line ratio.",
               "On a repeated-ramp record a line at 0 Hz, or at the mirror of the main tooth, can be a comb member of the IDEAL signal rather than an offset or an image: the 0 Hz and image readouts "
               "are labelled accordingly, and the image-to-signal ratio is read only on a CW scene with a constant velocity."),
              ("Valid: where each line sits and which extra lines each choice creates in the simulated output.",
               "Unsupported: the identification of an offset or an imbalance from the spectrum alone, detectability in noise, filtered or sampled spectra.")),
        _plot("s6.iq_traces", "I and Q traces",
              "How do I and Q vary with time, and what does each tell me about the beat?",
              ("x: time [s].", "y: voltage across the IF load in V, I (in-phase) and Q (quadrature) on the same scale."),
              (r"Height is a voltage. For one ideal target both have the amplitude $|z_0|=gV$ when the antenna law is flat ('constant_aperture'); with the laboratory-class 'constant_gain' law $V$ follows the "
               r"1.83 dB antenna law along each ramp. Offsets raise the baselines; a gain error scales Q. I and Q have their own colours; with the 'real' architecture only I exists.",),
              (r"I is the real and Q the imaginary part of $z=(I_{diff}+\gamma)+j(Q_{diff}+\kappa)$ computed from two real branch voltages by the accepted I/Q mixer; the real channel equals I.",
               "The phase of z is wrapped, never unwrapped."),
              (r"A constant beat gives two sinusoids of equal amplitude a quarter period apart: Q peaks AFTER I for $f_b>0$ and BEFORE I for $f_b<0$, which is how the sign is read.",
               r"CW with a vibration: $I\approx|z_0|[\cos\phi_0+\beta_\varphi\sin\phi_0\sin\theta]$ and $Q\approx|z_0|[\sin\phi_0-\beta_\varphi\cos\phi_0\sin\theta]$ for small $\beta_\varphi$: small wiggles at $f_m$ on "
               r"constant levels, the one in I proportional to $\sin\phi_0$, the one in Q to $\cos\phi_0$.",
               "Gain error: Q larger or smaller; phase error: Q no longer exactly a quarter period from I; offsets: the baselines move.",
               "Leakage (when switched on): the dashed I and Q leakage traces are the parts of I and Q that the ASSUMED leak adds; a zero-delay leak moves both baselines like an offset."),
              (r"At an unlucky static phase one channel sits near its null and shows no wiggle while the other shows it fully: the reason for using both.",
               "A short window shows part of a period. On a repeated-ramp scene the plot OPENS on two ramp repetitions (40 ms for the laboratory-class ramp), because the 25 s record holds thousands of beat "
               "cycles that a plot of a few hundred pixels draws as one solid block; the Reset button of the figure shows the whole record.",
               "Equal amplitudes of I and Q are a property of ideal quadrature, not a guarantee.",
               "These two arrays ARE the I and Q branches of 'Mixer output' (the unfiltered mixer output is I and Q): the two plots differ in what they add (there: the per-target parts and the sum / "
               "difference components; here: the sign-of-beat reading and the beat and imperfection parameters), not in the data; the magnitude and phase are in 'Magnitude and phase of z = I + jQ'."),
              ("Valid: the sign and size of the beat, the effect of the imperfections on each channel.",
               "Unsupported: the displacement from one channel alone when the static phase is unknown; any statement about filtering, sampling or noise unless a labelled realization is shown.")),
        _plot("s6.iq_overlay", "Magnitude and phase of z = I + jQ",
              "What are the magnitude and the phase of the complex beat z = I + jQ? (I and Q themselves are drawn once, in 'I and Q traces', and are not repeated here.)",
              ("x: time [s].", "Panel 1: the magnitude $|z|=\\sqrt{I^2+Q^2}$ in V. Panel 2: the WRAPPED phase $\\arg z$ in rad within $(-\\pi,\\pi]$. A real channel has neither (no Q): the plot says "
               "NOT_EVALUATED and shows the real channel."),
              ("Heights are a magnitude in V (panel 1) and a phase in rad (panel 2). The jumps of $2\\pi$ in the phase are display wraps, not events.",),
              ("$|z|$ and $\\arg z$ are computed from the computed I and Q arrays, never from a model of them; the phase is wrapped (np.angle), not unwrapped.",),
              (r"For one ideal target with a flat antenna law ('constant_aperture') $|z|$ is constant and equal to $gV$; with the laboratory-class 'constant_gain' law $|z|$ follows the 1.83 dB antenna law along "
               r"each ramp (a ripple that is not an imbalance). $\arg z$ is a straight line of slope $2\pi f_b$ (a sawtooth of $2\pi$ wraps), and the sign of the slope is the sign of the beat.",
               r"A vibration on a near-zero beat gives $\arg z=\phi_0-\beta_\varphi\sin\theta$ (up to the constant terms): a sinusoid at $f_m$ of peak $\beta_\varphi$ (0.30 rad for CW at 2.4 GHz, the band "
               r"centre of the laboratory-class ramp), the displacement in disguise, $x=-\lambda\,\Delta\arg z/(4\pi)$.",
               r"Several targets: $|z|$ beats at the difference of the beat frequencies and $\arg z$ is no longer a straight line. Gain or phase error: $|z|$ ripples at $2|f_b|$ with the relative peak $|b|/|a|$."),
              ("Wrapped phase shows jumps; unwrapping needs less than $\\pi$ per sample ($|f_b|<f_s/2$ for a constant beat; $|v|_{max}T_{slow}<\\lambda/4$ for a vibration).",
               "Near a tiny magnitude the phase is undefined and noise dominated.",
               "On a repeated-ramp scene the plot opens on two ramp repetitions (40 ms for the laboratory-class ramp); the whole 25 s record is thousands of beat cycles and draws as a solid block."),
              (r"Valid: the relation between phase and displacement for a single CW target, the sign of the beat, the ripple of $|z|$ as a signature of an imbalance once the antenna law is flat (the "
               r"default law gives a ripple of its own).",
               "Unsupported: that the phase is the displacement when several targets or an offset are present (offsets bias the phase); any unwrapping or estimate: those belong to the processing scopes.")),
        _plot("s6.iq_plane", "I/Q-plane trajectory",
              "What path does the complex difference trace in the I/Q plane, and what do its shape, centre and direction say about the beat and the imperfections?",
              ("x: I [V]; y: Q [V]; the two scales are EQUAL (same span, equal aspect), so a circle is drawn as a circle. Time is the parameter along the curve.",),
              (r"The distance from the origin is $|z|$ and the angle is $\arg z$; marks or colour, if any, give the time order. One colour per trace.",),
              ("Plot of $Q(t)$ against $I(t)$ from the computed channels; no fit and no correction is applied (circle fitting and correction belong to the processing scopes).",),
              (r"Ideal single target: a circle of radius $gV$ about the origin for the continuous phasor (flat antenna law; with the laboratory-class 'constant_gain' law the radius follows the 1.83 dB antenna law "
               r"along each ramp), traversed counter-clockwise for $f_b>0$ and clockwise for $f_b<0$ (a static target on a rising ramp has $f_b=-S\tau<0$: clockwise; an approaching CW target has "
               r"$f_D>0$: counter-clockwise). What is drawn is the record: the samples joined by straight lines, so the circle is seen only if each turn holds enough samples (derived quantity "
               r"samples_per_beat_cycle: about 8 for the laboratory-class scene, a polygon).",
               r"Gain error: an ellipse with the Q axis stretched; phase error: an ellipse with its axes along the diagonals; both: semi-axes $r(|a|\pm|b|)$; offsets: the centre moves to $(\gamma,\kappa)$.",
               r"Leakage (when switched on): a zero-delay leak adds the fixed point $az_L+bz_L^*$ (drawn dashed) and moves the centre by it, like an offset that passes through the imbalance; a "
               r"delayed leak on a ramp adds its own turning phasor.",
               r"CW vibration: a short arc traced back and forth on the circle (peak-to-peak angle $2\beta_\varphi$ = 0.60 rad for CW at 2.4 GHz, the band centre of the laboratory-class ramp); the static phase sets where on the circle it sits. Two targets: a "
               "looped pattern. A real channel gives no plane, only a point moving along the I axis."),
              ("Unequal axis scales would turn a circle into an ellipse and fake an imbalance: the plot forces equal scales.",
               "A fast phasor drawn over a long record is sampled by stride and the points are joined by straight lines: chords fill a ring and leave a hole smaller than the true minimum of $|z|$, "
               "which looks like an imbalance but is not one. A repeated-ramp scene therefore opens on two ramp repetitions (40 ms for the laboratory-class ramp); zoom to a few periods before reading the shape.",
               "Even on that opening window the record holds few samples per turn: the laboratory-class scene samples at 2 kHz a beat of 253 Hz, about 8 samples per cycle (the derived quantity "
               "samples_per_beat_cycle), so the trajectory is an octagon-like polygon through the samples, not a measured circle; the curve also drifts over the window because the record has "
               "no integer number of samples per cycle. Read the shape only from a configuration with many samples per turn (a lower beat or a higher record rate).",
               "A short arc cannot fix the centre: offsets, gain error and phase error are NOT identifiable from it (many circles fit one arc).",
               "The wrapped phase and the time order are not shown unless marked."),
              ("Valid: the geometry of the simulated difference channel and what each imperfection does to it.",
               "Unsupported: that the centre seen on a short arc is the true offset; any correction or calibration; any statement about hardware.")),
    ))

# ====================================================================================================== registries and API
SCOPE_TEXTS = MappingProxyType({"B4": SCOPE_4, "B5": SCOPE_5, "B6": SCOPE_6})
PLOT_IDS = MappingProxyType({"B4": PLOT_IDS_4, "B5": PLOT_IDS_5, "B6": PLOT_IDS_6})
for _t in SCOPE_TEXTS.values():                                   # a broken teaching text fails at import, not in front of the learner
    U.validate_scope_text(_t)


def scope_text(block: str) -> U.ScopeText:
    """The ScopeText of block B4 (targets), B5 (reception) or B6 (mixer and I/Q)."""
    if block not in SCOPE_TEXTS:
        raise LabRefusal("block", f"must be one of {BLOCKS_B}, got {block!r}")
    return SCOPE_TEXTS[block]


def plot_text(plot_id: str) -> U.PlotText:
    """The seven-item PlotText of a plot id (see PLOT_IDS)."""
    for t in SCOPE_TEXTS.values():
        for p in t.plots:
            if p.plot_id == plot_id:
                return p
    raise LabRefusal("plot_id", f"unknown plot id {plot_id!r} (known: {[i for ids in PLOT_IDS.values() for i in ids]})")


def all_plot_texts() -> tuple:
    return tuple(p for b in BLOCKS_B for p in SCOPE_TEXTS[b].plots)


def scope_header_widget(block: str):
    """The scope header (objective, question, collapsed Accordions) of a scope; needs ipywidgets (lab_ui.scope_header)."""
    return U.scope_header(scope_text(block))


def plot_explanation_widget(plot_id: str):
    """The collapsed seven-item explanation of a plot; needs ipywidgets (lab_ui.plot_explanation)."""
    return U.plot_explanation(plot_text(plot_id))


def resolve_function(dotted: str):
    """'motion_target.solve_retarded_time' -> the object of the fmcwsim module (ImportError / AttributeError when it does not exist)."""
    mod, _, rest = dotted.partition(".")
    obj = importlib.import_module("." + mod, package=__package__)
    for part in rest.split("."):
        obj = getattr(obj, part)
    return obj


def check_all() -> list:
    """Consistency problems of the whole module (empty list = consistent): the lab_ui checks of every scope, plot ids against PLOT_IDS, every named fmcwsim function importable, every control path a
    real lab field owned by the stated block, every predicate declared against the registry."""
    out = []
    reg = L.field_registry()
    for b, t in SCOPE_TEXTS.items():
        out.extend(U.check_scope_text(t))
        if tuple(p.plot_id for p in t.plots) != PLOT_IDS[b]:
            out.append(f"{b}: plot ids differ from PLOT_IDS")
        for c in t.correspondence:
            for fn in c.functions:
                try:
                    resolve_function(fn)
                except (ImportError, AttributeError) as exc:
                    out.append(f"{b}: function {fn!r} does not exist ({exc})")
        for e in CONTROL_EFFECTS[b]:
            p = e.path.replace("targets[*]", "targets[t1]")
            if p not in reg:
                out.append(f"{b}: control path {e.path!r} is not a lab field")
            elif reg[p].block != e.block:
                out.append(f"{b}: control {e.path!r} belongs to {reg[p].block}, not {e.block}")
        for pr in VALIDITY_PREDICATES[b]:
            for p in pr.reads:
                if p.replace("targets[*]", "targets[t1]") not in reg:
                    out.append(f"{b}: predicate {pr.pid} reads {p!r}, which is not a lab field")
    return out
