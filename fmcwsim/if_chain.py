"""Stage 6 - IF and filtering, increment 6.2a: deterministic real-channel IF filtering and analog state propagation.
SYNTHETIC.

Specification (binding): docs/reviews/6.2a_if_propagation_preregistration.md, revision 8 plus the post-review
corrections of its section 22.10 (R6.2aP8-02, R6.2aP8-03; researcher procedural exception of 2026-11-24). Revision 8
formally FAILED its independent review; this module is Phase B production code under that exception. Implementation
record: docs/reviews/6.2a_implementation_record.md. Architecture: build_6.2a/IMPLEMENTATION_PLAN.md, public contract:
build_6.2a/API_SHEET.md.

WHAT IT DOES. Propagates the state of one ideal 6.1 filter (fmcwsim.if_filter, used unchanged) driven
by the deterministic real-channel IF voltage of the Stage 5 mixer (`propagate`) or by caller samples
(`propagate_samples`), reports the filtered voltage at the input instants and reports, separately, every bound (with
its certification status in `enclosure_basis`), every estimate and every mask that qualifies it (spec sections 2, 5,
6).

KINDS (spec section 2). deterministic_value / bound / estimate / indicator / coordinate are never mixed. A field of
kind `bound` is a sum of bounds only; an estimate never enters a bound field; where no finite bound is established the
value is +inf, never finite. The six enclosures of spec section 5.1 (||h_sp||_1, ||h_sp'||_1, sup|h_sp|, G, beta,
gamma) are certified upper enclosures multiplied by (1 + 1e-9); floating-point evaluation error of the bound formulas
themselves is not enclosed (no interval arithmetic), and `validity_note` says so. The Theorem U-C REST residual
uses the certified full norms dh1_upper >= ||h_sp'||_1 >= int_0^{t-t0} |h_sp'| and h1_upper >= ||h_sp||_1 >=
int_0^{t-t0} |h_sp| (flag F-8; researcher decision 2026-11-25, option B), so every bound field is built from section
5.1 certified enclosures only (`enclosure_basis`: ENCLOSURE_BASIS_CERTIFIED). The partial-integral enclosures
I0_upper / I1_upper (flag F-PI, `_partial_l1_upper`) are kept as a private, NOT certified diagnostic (ENCLOSURE_STATUS,
F_PI_STATUS_NOTE) and are consumed by no bound field and no refusal.

UNITS. Time s; frequency Hz; angular frequency rad/s; voltages V (peak, instantaneous); state: realization
coordinates of 6.1 (not volts in general); h in 1/s.

IMPLEMENTATION STATUS (layers 1-7 of 7, Phase B). Layer 1: constants, result dataclasses (declared with every field
of spec section 6), exception/details helpers, the section 8.0 type rules, stage 1 (checks A1 ... A18, in the spec
order, restricted per entry point), stage 2 ((2b), (2c), (2c'), (2d), N = 1 rule; (2a) is a fixed call site whose
scope readers are supplied by a later layer), the helper rule of `modes` / `period_enclosures`. Layer 2: the filter
core (6.1 realization used unchanged, residues, modal forms), the four enclosure passes of section 5.1 (h_sp, h_sp',
e^{As}B, gamma) with the termination rule, cap, batch rule and resource-limit refusal, the single enclosure cache and
accessor `_certified`, `modes`, `period_enclosures`, Theta_bar and tau_mem. Layer 3: method P of section 5.2 (Van
Loan cell updates, delta_b guards, the precondition, partition rule (i)-(iii), hold / zero parts, interval-level
zero parts of `zero_intervals`), the bound and estimate rows of section 5.3 (consuming h1_upper and hsup_upper only
through `_certified`), the masks of the zero intervals, stage 4 acceptance, and `propagate_samples` for a REST start
without reconstruction interval. Layer 4: undefined inputs of section 5.7 (sample classes with causes, blocks,
record-edge blocks, reconstruction intervals, P1 / P2 helpers, the policies refuse / mask_to_end / declared_bound,
stage-3 order (3a), (3b), (3e)); `propagate_samples` for a REST start with or without reconstruction intervals.
The record-edge, P1, P2 and Stage 5 classification helpers are wired into `propagate` by layer 7. Layer 5: the
initial states of section 5.6 (REST, EXPLICIT with the optional x0_bound_v, PERIODIC with the record checks, grid
alignment, x*, the accumulated-error bound E_x with the J search, `periodic_details` and the PERIODIC acceptance;
the dc_equilibrium core), the history condition H at (3c), the section 5.5 indicators, and the period-search core
(k*, labels, delta1; the CW refusal); `propagate_samples` for the REST, EXPLICIT and PERIODIC starts. Layer 6: the
Stage 5 reader of section 7.1 (attribute / item access only), the constituent catalogue of section 4.3 (every row,
three delay models, both antenna laws, real / I / Q branch gains, families L, E_i, P_i, B + tau_L, no cross-family
merge, transition sets, U_in, U', K_cell), the single private residual evaluator of section 5.4 (U-C REST, U-C-infinity
with per-family J_F tails, family "undefined"), `residual_bounds`, `constituents`, `transition_set` and
`input_period`. Layer 7: `propagate` on the Stage 5 path (spec sections 4-8): the (2a) scope checks, the Stage 5
field reader and classification of section 4.2, the predicted antenna-memory windows and record-edge blocks, the
section 8 stage-3 order ((3a)-(3e)), the configuration-derived method-P inputs (boundary list, U_in, U', per-cell
K_cell, transition policies "filter" and "gap", e_in from difference_error_bound_v), the four initial states (REST,
EXPLICIT, PERIODIC through the period search, dc_equilibrium), the residual series of the bounded constituents through
the single evaluator (REST or whole past) with the residual refusal, the three undefined-input policies, the
indicators from the boundary clusters, the ledger and the FilteredIF.
"""
from __future__ import annotations

import math
from fractions import Fraction
import struct
from dataclasses import dataclass, replace
from types import MappingProxyType

import numpy as np
from scipy.linalg import expm as _expm

from . import if_filter
from . import waveform as _wf

# ----------------------------------------------------------------------------------------------------------- constants
LABEL = "SYNTHETIC"
EPS_M = float(np.finfo(np.float64).eps)          # machine epsilon of binary64 (epsilon_m of the spec)

# Spec section 5.1 item 6 (L448-L449): the evaluation cap of every enclosure pass. Read from this module attribute at
# each call (never bound as a default argument, never copied at import); part of the enclosure-cache key (layer 2).
ENCLOSURE_MAX_EVALUATIONS = 2 ** 22

# Spec section 2: every enclosure is multiplied by (1 + ENCLOSURE_INFLATION) in exactly one place (layer 2,
# `_certified`); this constant is the factor's increment, not a tolerance.
ENCLOSURE_INFLATION = 1.0e-9

# Spec section 6 L1085 (T-55 (a4)): exact string, single spaces, no line break.
QUALIFICATION = ("Theorem U-C under H(i) on [t_s[0], t]; not qualified by sample classes; the record-qualified bound "
                 "is FilteredIF.residual_bound_v")

# Certification status of the enclosures of this module (code review R6.2aC-01; researcher decision 2026-11-25, F-8).
# The six section 5.1 quantities are certified and are the only enclosures that enter a bound field; the two Theorem U-C
# partial integrals (flag F-PI) are a NOT certified diagnostic that no bound field and no refusal consumes.
ENCLOSURE_STATUS_CERTIFIED = "certified (spec section 5.1)"
ENCLOSURE_STATUS_F_PI = ("DERIVED-AUTHOR partial-integral enclosure (flag F-PI), NOT certified; diagnostic only, "
                         "consumed by no bound field (researcher decision 2026-11-25: F-8)")
ENCLOSURE_STATUS = MappingProxyType({
    "h1_upper": ENCLOSURE_STATUS_CERTIFIED, "dh1_upper": ENCLOSURE_STATUS_CERTIFIED,
    "hsup_upper": ENCLOSURE_STATUS_CERTIFIED, "G": ENCLOSURE_STATUS_CERTIFIED, "beta": ENCLOSURE_STATUS_CERTIFIED,
    "gamma": ENCLOSURE_STATUS_CERTIFIED, "I0_upper": ENCLOSURE_STATUS_F_PI, "I1_upper": ENCLOSURE_STATUS_F_PI})
F_PI_STATUS_NOTE = (
    "I0_upper >= int_0^{t-t0} |h_sp| and I1_upper >= int_0^{t-t0} |h_sp'| (Theorem U-C, REST history) are "
    "DERIVED-AUTHOR partial-integral enclosures (flag F-PI), not section 5.1 enclosures, and are NOT certified. "
    "Researcher decision 2026-11-25 (option B, F-8): no bound field and no refusal consumes them; the REST residual "
    "uses the certified full norms h1_upper / dh1_upper; they remain only as a private diagnostic. Independent "
    "verification (docs/reviews/6.2a_FPI_G1_fix_verification.md) rates "
    "them RIGOROUS WITH CONDITIONS: for 0 < t - t0 < 1e-290 s (and wherever the cell value is below 2^-960) the value "
    "is an exact-rational upper bound of the integral of the modal integrand built from the stored float residues and "
    "poles, and its link to the exact 6.1 rational function rests on a 2^-30 policy margin over the residue "
    "representation error, measured but not proven; elsewhere (the normal branch) it is the Hermite-cell construction "
    "with the section 2 (1 + 1e-9) policy margin, for which the verification found no under-bound but which is not "
    "proven conservative. On every Stage 5 sampling grid all values at t > t0 come from the normal branch.")
# Certification statement of every Theorem U-C REST series (researcher decision 2026-11-25, option B, flag F-8).
F8_STATUS_NOTE = (
    "Theorem U-C REST residual with the certified full norms (flag F-8, researcher decision 2026-11-25): U_i(t) = "
    "M_i[|h_sp(t - t0)| + 2 sum_b |h_sp(t - b)| + |h_sp(0)|] + M_i dh1_upper + M_i' h1_upper, where dh1_upper >= "
    "||h_sp'||_1 >= int_0^{t-t0} |h_sp'| and h1_upper >= ||h_sp||_1 >= int_0^{t-t0} |h_sp| are the section 5.1 "
    "certified enclosures (x (1 + 1e-9)) of the modal object built from the stored 6.1 poles, zeros and gain; the "
    "bound is never below the spec section 5.4 partial-integral form and is larger at early instants. Floating-point "
    "evaluation error (residues, bound formula) is not enclosed (section 2). The partial-integral enclosures "
    "I0_upper / I1_upper (flag F-PI) are a NOT certified diagnostic and enter no bound field (F_PI_STATUS_NOTE).")
# Values of the `enclosure_basis` mappings of FilteredIF and ResidualBounds (per bound field or series).
ENCLOSURE_BASIS_CERTIFIED = ("the only enclosures it contains are section 5.1 certified enclosures (closed forms, "
                             "declared inputs and Stage 5 bounds as stated in validity_note)")
# Kept for traceability (R6.2aC-01); since the F-8 decision of 2026-11-25 no bound field or series is given this basis.
ENCLOSURE_BASIS_F_PI_PENDING = ("includes the F-PI partial-integral enclosures I0_upper / I1_upper: NOT certified, "
                                "researcher acceptance pending (F_PI_STATUS_NOTE)")
ENCLOSURE_BASIS_NONE = "no enclosure"
_FILTERED_BOUND_FIELDS = ("foh_error_bound_v", "gap_error_bound_v", "input_error_bound_v",
                          "initial_state_error_bound_v", "output_error_bound_v", "residual_bound_v",
                          "total_deviation_bound_v", "memory_horizon_s")


def _filtered_enclosure_basis(f_pi_fields=(), empty_fields=()):
    """Read-only {bound field: basis} of a FilteredIF (R6.2aC-01): ENCLOSURE_BASIS_F_PI_PENDING for the fields in
    `f_pi_fields`, ENCLOSURE_BASIS_NONE for `empty_fields` (an empty residual mapping), otherwise
    ENCLOSURE_BASIS_CERTIFIED. memory_horizon_s rests on the closed form Theta_bar (not an enclosure) and is listed
    with ENCLOSURE_BASIS_NONE."""
    out = {}
    for f in _FILTERED_BOUND_FIELDS:
        if f in f_pi_fields:
            out[f] = ENCLOSURE_BASIS_F_PI_PENDING
        elif f in empty_fields or f == "memory_horizon_s":
            out[f] = ENCLOSURE_BASIS_NONE
        else:
            out[f] = ENCLOSURE_BASIS_CERTIFIED
    return MappingProxyType(out)


# Spec section 8 L1458: the ten reason values.
REASON_UNDEFINED_INPUT = "undefined_input"
REASON_NO_USABLE_INSTANT = "no_usable_instant"
REASON_UNDEFINED_HISTORY = "undefined_history"
REASON_OUTPUT_TOLERANCE_EXCEEDED = "output_tolerance_exceeded"
REASON_ENCLOSURE_RESOURCE_LIMIT = "enclosure_resource_limit"
REASON_INVALID_ARGUMENT = "invalid_argument"
REASON_UNSUPPORTED_INITIAL_STATE = "unsupported_initial_state"
REASON_UNDEFINED_INTERVAL_OUTSIDE_RECORD = "undefined_interval_outside_record"
REASON_MEMORY_RESOLUTION = "memory_resolution"
REASON_PERIOD_GRID_MISMATCH = "period_grid_mismatch"
REASONS = (REASON_UNDEFINED_INPUT, REASON_NO_USABLE_INSTANT, REASON_UNDEFINED_HISTORY,
           REASON_OUTPUT_TOLERANCE_EXCEEDED, REASON_ENCLOSURE_RESOURCE_LIMIT, REASON_INVALID_ARGUMENT,
           REASON_UNSUPPORTED_INITIAL_STATE, REASON_UNDEFINED_INTERVAL_OUTSIDE_RECORD, REASON_MEMORY_RESOLUTION,
           REASON_PERIOD_GRID_MISMATCH)

# Spec section 8 A2 (rows MP-04, MS-04, MR-03): supported initial states per entry point, in the order of A2.
SUPPORTED_INITIAL_STATES_PROPAGATE = ("rest", "explicit", "periodic", "dc_equilibrium")
SUPPORTED_INITIAL_STATES_SAMPLES = ("rest", "explicit", "periodic")
SUPPORTED_INITIAL_STATES_RESIDUAL = ("rest",)
# Spec section 8.0 rows MP-03, MP-08, MP-09 / MS-17: mode strings.
FIELDS = ("difference", "total")
TRANSITION_POLICIES = ("filter", "gap")
UNDEFINED_INPUT_POLICIES = ("refuse", "mask_to_end", "declared_bound")

# Spec section 2, kinds table (only the fields that section 2 classifies).
KINDS = MappingProxyType({
    "output_v": "deterministic_value", "initial_state": "deterministic_value", "final_state": "deterministic_value",
    "foh_error_bound_v": "bound", "gap_error_bound_v": "bound", "input_error_bound_v": "bound",
    "initial_state_error_bound_v": "bound", "output_error_bound_v": "bound", "residual_bound_v": "bound",
    "total_deviation_bound_v": "bound", "memory_horizon_s": "bound",
    "roundoff_estimate_v": "estimate", "input_error_estimate_v": "estimate", "output_error_estimate_v": "estimate",
    "masked": "indicator", "input_masked": "indicator", "gap_masked": "indicator", "memory_masked": "indicator",
    "warm_up": "indicator", "reset_memory": "indicator", "sample_class": "indicator",
    "t_s": "coordinate",
})
# Kinds of the FilterModes fields (API sheet 2.1; h1_upper, dh1_upper, hsup_upper are certified enclosures).
MODES_KINDS = MappingProxyType({
    "residues": "value", "poles": "value", "D": "value", "sigma": "value", "K_h": "value",
    "h1_upper": "bound", "dh1_upper": "bound", "hsup_upper": "bound", "theta_bar": "closed_form",
    "enclosure_evaluations": "count", "modal_crosscheck": "estimate", "validity_note": "text",
})

_STATE_UNIT = "6.1 state coordinates (realization of D6.1-10; not volts in general)"
UNITS = MappingProxyType({
    "t_s": "s", "output_v": "V", "initial_state": _STATE_UNIT, "final_state": _STATE_UNIT,
    "foh_error_bound_v": "V", "gap_error_bound_v": "V", "input_error_bound_v": "V",
    "initial_state_error_bound_v": "V", "output_error_bound_v": "V", "residual_bound_v": "V",
    "total_deviation_bound_v": "V", "memory_horizon_s": "s", "roundoff_estimate_v": "V",
    "input_error_estimate_v": "V", "output_error_estimate_v": "V",
    "masked": "1", "input_masked": "1", "gap_masked": "1", "memory_masked": "1", "warm_up": "1",
    "reset_memory": "1", "sample_class": "1 (0 valid, 1 uncertain, 2 undefined)",
    "initial_state_bound_v": "V (2-norm in the 6.1 state coordinates)", "declared_bound_v": "V",
    "undefined_dev_v": "V", "state_norm_max": _STATE_UNIT, "parts.g1": "s", "parts.g2": "s", "parts.dev_p": "V",
    "parts.D_p": "V s", "residues": "1/s", "poles": "rad/s", "D": "1", "sigma": "1/s", "K_h": "1/s",
    "h1_upper": "1", "dh1_upper": "1/s", "hsup_upper": "1/s", "theta_bar": "1", "h": "1/s",
    "frequency": "Hz", "angular_frequency": "rad/s", "G": "s (2-norm of int_0^T e^{As}B ds per unit input)",
    "beta": "1/s", "gamma": "1 (sup_t ||C e^{At}||_2 enclosure)", "kappa_p": "1", "max_power_norm": "1",
    "E_x": _STATE_UNIT, "H": _STATE_UNIT, "T": _STATE_UNIT,
})

CONVENTIONS = MappingProxyType({
    "label": "SYNTHETIC: every value is computed from the stated model and the declared inputs; nothing is measured",
    "kinds": "deterministic_value, bound, estimate, indicator and coordinate are never mixed; a bound field is a sum "
             "of bounds only; an estimate is never added into a bound field; a bound is never the size of the "
             "quantity it bounds",
    "bound": "guaranteed upper limit in exact arithmetic under the stated hypotheses; the six section 5.1 quantities "
             "(||h_sp||_1, ||h_sp'||_1, sup|h_sp|, G, beta, gamma) that enter a bound field are certified upper "
             "enclosures (spec section 5.1) multiplied by (1 + 1e-9); the Theorem U-C REST residual uses the "
             "certified full norms h1_upper / dh1_upper (flag F-8, researcher decision 2026-11-25); the partial "
             "integrals I0_upper and I1_upper (flag F-PI) are a NOT certified diagnostic that enters no bound field "
             "(`enclosure_basis` states the basis of every bound field); floating-point evaluation error of the bound formulas themselves is not enclosed (no interval "
             "arithmetic)",
    "infinite_bound": "where no finite bound is established the bound value is +inf, never a finite number",
    "comparison": "every tolerance predicate is evaluated in its accepting form (accepted only if x <= eps), so a NaN "
                  "refuses or masks",
    "masks": "masked = input_masked OR gap_masked OR memory_masked; output_v is NaN exactly where masked; warm_up "
             "and reset_memory are indicators and mask nothing",
    "realization": "the single real realization of fmcwsim.if_filter.state_space (D6.1-10), used unchanged: no "
                   "re-realization, re-ordering or balancing",
    "time_axis": "the filter adds no shift to the time axis; its delay appears in the waveform",
    "arguments": "spec section 8.0 validation matrix, fail-closed, nothing coerced; refusals are ValueError with a "
                 "read-only mapping `details`",
})

REFERENCE_PLANES = MappingProxyType({
    "input": "mixer IF output port, voltage across R_IF (result.if_impedance_ohm), Stage 5 mixer instants t_s "
             "(TX-referenced time axis); for propagate_samples: the caller's samples at the caller's instants",
    "filter": "ideal LTI voltage transfer H = V_out/V_in of 6.1 (ideal-active: no loading of the mixer port, "
              "unloaded output); H = D + H_sp, D = 0 (low-pass) or h0_lowpass (high-pass)",
    "output": "filter output, open-circuit voltage, at the same instants t_s",
})

SCOPE = ("deterministic real-channel IF filtering and analog state propagation through one ideal 6.1 filter "
         "(SISO, real architecture, stationary targets, sawtooth FMCW or CW); I/Q propagation, moving targets, "
         "triangle and SFCW, noise, sampling, quantization, HPF-LPF cascades and repeated poles are out of scope "
         "(spec section 1)")


# ---------------------------------------------------------------------------------------------------- result types
@dataclass(frozen=True, eq=False)
class FilterModes:
    """Modal data and certified enclosures of one 6.1 filter (spec section 5.1, section 6 `modes`). SYNTHETIC.

    residues (1/s), poles (rad/s): H_sp(s) = sum_k residues[k] / (s - poles[k]) from the 6.1 poles, zeros and gain;
    D: 0 (low-pass) or h0_lowpass (high-pass); sigma = max Re p_k (1/s); K_h = sum |r_k| (1/s), |h_sp(t)| <=
    K_h e^{sigma t}. CERTIFIED (kind bound, each times (1 + 1e-9)): h1_upper >= ||h_sp||_1, dh1_upper >= ||h_sp'||_1
    (1/s), hsup_upper >= sup_{t>=0} |h_sp(t)| (1/s). theta_bar: callable closed form Theta_bar(tau) = sum |r_k|
    e^{sigma_k tau}/|sigma_k|. enclosure_evaluations: {pass key: evaluation count of the pass that produced the
    reported value (stored with the cached pass, flag F-16)}. modal_crosscheck (layer 2, ESTIMATE, no guarantee): the
    difference between the modal sums and `expm` at 50 instants (spec section 5.1 last paragraph). validity_note:
    the floating-point limit of spec section 2. Field names of the residue and pole arrays are not fixed by the spec
    (flag F-7)."""
    residues: np.ndarray
    poles: np.ndarray
    D: float
    sigma: float
    K_h: float
    h1_upper: float
    dh1_upper: float
    theta_bar: object
    hsup_upper: float
    enclosure_evaluations: MappingProxyType
    modal_crosscheck: MappingProxyType
    validity_note: str
    kinds: MappingProxyType = MODES_KINDS
    units: MappingProxyType = UNITS
    label: str = LABEL


@dataclass(frozen=True, eq=False)
class Constituent:
    """One row of the constituent catalogue of spec section 4.3 (configuration closed forms). SYNTHETIC.

    Attribute names of the per-family spacing and of the derivation strings are not fixed by the spec (flag F-7)."""
    name: str
    region: str
    branch: str
    k: float
    A_hat: float
    omega_floor: float
    omega_ceiling_out: float
    omega_ceiling_in: float
    omega_dot: float
    r: float
    r2: float
    families: MappingProxyType
    spacing: MappingProxyType
    derivation: MappingProxyType
    label: str = LABEL


@dataclass(frozen=True, eq=False)
class PeriodInfo:
    """Result of the period search of spec section 5.6 (`input_period`). SYNTHETIC. `label` is the period label of
    the spec (e.g. "periodic with ONE repetition"); the SYNTHETIC data label is `data_label`. Attribute names other
    than `delta1` are not fixed by the spec (flag F-7)."""
    k_star: object
    label: str
    n_c: tuple
    delta1: float
    data_label: str = LABEL


@dataclass(frozen=True, eq=False)
class ResidualBounds:
    """Theorem U-C residual bound series of `residual_bounds` (spec sections 5.4, 6). SYNTHETIC; kind bound.

    `series`: read-only mapping region -> read-only (N,) float64 array (V) at `t_s`; `ledger`: per-constituent records;
    `qualification`: the exact string QUALIFICATION. Containers are not fixed by the spec (flag F-7).

    Certification status (code review R6.2aC-01; researcher decision 2026-11-25, flag F-8): every series is a Theorem
    U-C REST bound built from the certified full norms h1_upper / dh1_upper; `enclosure_basis` maps every series key
    to ENCLOSURE_BASIS_CERTIFIED (ENCLOSURE_BASIS_NONE without a bounded constituent) and `validity_note`
    (= F8_STATUS_NOTE) states the construction."""
    t_s: np.ndarray
    series: MappingProxyType
    ledger: tuple
    enclosure_evaluations: MappingProxyType
    enclosure_basis: MappingProxyType
    validity_note: str = F8_STATUS_NOTE
    qualification: str = QUALIFICATION
    units: MappingProxyType = UNITS
    label: str = LABEL


@dataclass(frozen=True, eq=False)
class FilteredIF:
    """Filtered IF voltage with its bounds, estimates and masks (spec sections 2, 5.3, 6). SYNTHETIC.

    Kinds per KINDS (section 2). Bound fields (V): foh_error_bound_v, gap_error_bound_v, input_error_bound_v,
    initial_state_error_bound_v, output_error_bound_v (= foh + gap + input + initial_state), residual_bound_v (per
    region), total_deviation_bound_v (= output_error_bound_v + sum_r B_r, estimates excluded), memory_horizon_s (s).
    Estimate fields (V, no guarantee): roundoff_estimate_v, input_error_estimate_v, output_error_estimate_v. Every
    array is read-only. Containers that the spec leaves open are recorded as flag F-5 / F-7 in the implementation
    record. `enclosure_basis` (code review R6.2aC-01): read-only {bound field: basis}; since the F-8 decision of
    2026-11-25 every non-empty bound field is ENCLOSURE_BASIS_CERTIFIED (the REST residual uses the certified full
    norms); ENCLOSURE_BASIS_NONE marks an empty residual mapping and memory_horizon_s."""
    t_s: np.ndarray
    output_v: np.ndarray
    initial_state: np.ndarray
    final_state: np.ndarray
    foh_error_bound_v: np.ndarray
    gap_error_bound_v: np.ndarray
    input_error_bound_v: np.ndarray
    initial_state_error_bound_v: np.ndarray
    output_error_bound_v: np.ndarray
    residual_bound_v: MappingProxyType
    total_deviation_bound_v: np.ndarray
    memory_horizon_s: float
    roundoff_estimate_v: np.ndarray
    input_error_estimate_v: np.ndarray
    output_error_estimate_v: np.ndarray
    masked: np.ndarray
    input_masked: np.ndarray
    gap_masked: np.ndarray
    memory_masked: np.ndarray
    warm_up: np.ndarray
    reset_memory: np.ndarray
    sample_class: np.ndarray
    ledger: tuple
    field: str
    input_provenance: str
    initial_state_mode: str
    initial_state_provenance: object
    initial_state_bound_v: object
    kappa_p: object
    max_power_norm: object
    gamma: object
    E_x: object
    J: object
    H: object
    T: object
    periodic_details: object
    undefined_intervals: tuple
    enclosure_evaluations: MappingProxyType
    undefined_input_policy: str
    declared_bound_v: object
    declared_bound_provenance: object
    undefined_dev_v: object
    cell_counts: MappingProxyType
    parts: tuple
    state_norm_max: float
    residual_refusal_disabled: bool
    section_order: str
    validity_note: str
    provenance: MappingProxyType
    enclosure_basis: MappingProxyType
    kinds: MappingProxyType = KINDS
    units: MappingProxyType = UNITS
    conventions: MappingProxyType = CONVENTIONS
    reference_planes: MappingProxyType = REFERENCE_PLANES
    label: str = LABEL
    scope: str = SCOPE


# ------------------------------------------------------------------------------------------- refusals and details
def _ro(mapping):
    """Read-only copy of a mapping (details, records)."""
    return MappingProxyType(dict(mapping))


def _refusal(message, details=None):
    """ValueError carrying a read-only mapping `details` (spec section 8). A refusal without a reason key (spec
    section 8 L1458) carries an empty read-only mapping (flag F-12: the spec states only that it has no "reason"
    key)."""
    exc = ValueError(message)
    exc.details = _ro(details) if details is not None else MappingProxyType({})
    return exc


def _ia(name, why):
    """IA(name): ValueError whose details are exactly {"reason": "invalid_argument", "argument": name}."""
    return _refusal(f"invalid argument {name!r}: {why}",
                    {"reason": REASON_INVALID_ARGUMENT, "argument": name})


def _plain(message):
    """Refusal without a "reason" key ((2a), (2b), (2d), and the other no-reason refusals of section 8)."""
    return _refusal(message)


# ------------------------------------------------------------------------------- section 8.0 type rules (exact types)
def _rreal(x):
    """R-real rule of spec section 8.0 (one helper for every scalar, interval end, boundary and extra boundary, so
    that the overflow-only variant M-V5a cannot arise on a separate path; R6.2aP8-03).

    Accepted: exactly `int`, `float`, `numpy.float64` (no subclass, `bool` excluded); an `int` only if `float(x)` does
    not overflow and `float(x) == x` (exact Python int/float comparison). Returns the normalized value
    float(x) + 0.0 (-0.0 becomes +0.0), or None when x is not R-real. Finiteness and sign are separate checks."""
    t = type(x)
    if t is float or t is np.float64:
        return float(x) + 0.0
    if t is int:
        try:
            f = float(x)
        except OverflowError:
            return None
        if f != x:                       # exact comparison: an int that no float64 represents exactly is refused
            return None
        return f + 0.0
    return None


def _is_mode(x, allowed):
    """Mode-string rule: `type(x) is str` (no subclass, numpy.str_ refused) and x equal to a listed string."""
    return type(x) is str and x in allowed


def _is_text(x):
    """Text rule: `type(x) is str` and len(x) > 0."""
    return type(x) is str and len(x) > 0


def _is_f64_1d(a):
    """F64-1D: `type(a) is numpy.ndarray`, dtype == float64 (native byte order), ndim == 1 (flag F-6: a longdouble
    array passes where longdouble is binary64, spec literal)."""
    return type(a) is np.ndarray and a.dtype == np.dtype("float64") and a.ndim == 1


def _is_b_1d(a):
    """B-1D: `type(a) is numpy.ndarray`, dtype == bool, ndim == 1."""
    return type(a) is np.ndarray and a.dtype == np.dtype("bool") and a.ndim == 1


def _is_seq(x):
    """Seq: `type(x)` exactly tuple or list (a subclass, a named tuple included, is refused)."""
    t = type(x)
    return t is tuple or t is list


def _ro_copy(a):
    """Private read-only copy of a validated array (values bit-identical; no dtype conversion)."""
    c = a.copy()
    c.setflags(write=False)
    return c


def _real_checked(x, name, *, sign, finite=True):
    """R-real, finite and sign check of one scalar argument; returns the normalized value or raises IA(name).
    sign: ">=0" or ">0"."""
    v = _rreal(x)
    if v is None:
        raise _ia(name, "not a real number in the sense of spec section 8.0 (int/float/numpy.float64; bool, "
                        "numpy integer and float32 types, subclasses, inexact ints refused)")
    if finite and not math.isfinite(v):
        raise _ia(name, "not finite")
    if sign == ">0" and not v > 0.0:
        raise _ia(name, "not > 0")
    if sign == ">=0" and not v >= 0.0:
        raise _ia(name, "not >= 0")
    return v


# ------------------------------------------------------------------------------------------------ stage 1 (A1-A18)
_F_ARRAYS = ("poles_rad_s", "zeros_rad_s", "prototype_poles")
_F_FLOATS = ("gain", "prototype_gain", "h0_lowpass")


def _canonical_text(x, allowed):
    """The listed 6.1 constant whose characters equal those of x (str.__eq__ of the base class, so a forged
    `__eq__` of a str subclass is not consulted), or None when there is none. Used only to call `design` with the
    normalized text (flag F-11); with None, `design` refuses (its own check of family / kind / bessel_norm), which is
    the outcome `design` gives for every value that is not one of the listed strings."""
    if isinstance(x, str):
        for a in allowed:
            if str.__eq__(a, x) is True:
                return a
    return None


def _a1_filter(filt):
    """Check A1 (rows MP-01, MS-01, MR-01; helper rule). Returns the private re-designed instance F (arrays set
    read-only); raises IA("filt").

    Refuses unless `type(filt) is fmcwsim.if_filter.AnalogFilter` and filt equals, bit for bit in its pole, zero and
    prototype-pole arrays (numpy.ndarray with the dtype, shape and bytes of F) and in its gain, prototype_gain and
    h0_lowpass (exact `float` with the bits of F), the fresh 6.1 design F = if_filter.design(family, order, fc_hz,
    kind, ripple_db=ripple_db, bessel_norm=b), b = bessel_norm for the Bessel family and "mag" otherwise. `design`
    re-runs the 6.1 checks D6.1-11 (finite, strictly stable, simple poles; pole accuracy; realization fidelity). Any
    exception raised by the reads or by `design` gives the same failure. Later stages use F only, never the caller's
    object."""
    if type(filt) is not if_filter.AnalogFilter:
        raise _ia("filt", "not an instance of exactly fmcwsim.if_filter.AnalogFilter")
    ok = False
    F = None
    try:
        family = _canonical_text(filt.family, if_filter.FAMILIES)
        kind = _canonical_text(filt.kind, if_filter.FILTER_KINDS)
        order = filt.order
        fc_hz = filt.fc_hz
        ripple_db = filt.ripple_db
        if type(family) is str and family == "bessel":
            b = _canonical_text(filt.bessel_norm, if_filter.BESSEL_NORMS)
        else:
            b = "mag"
        F = if_filter.design(family, order, fc_hz, kind, ripple_db=ripple_db, bessel_norm=b)
        ok = True
        for name in _F_ARRAYS:
            a, fa = getattr(filt, name), getattr(F, name)
            if not (type(a) is np.ndarray and a.dtype == fa.dtype and a.shape == fa.shape
                    and a.tobytes() == fa.tobytes()):
                ok = False
                break
        if ok:
            for name in _F_FLOATS:
                v, fv = getattr(filt, name), getattr(F, name)
                if not (type(v) is float and type(fv) is float and struct.pack("<d", v) == struct.pack("<d", fv)):
                    ok = False
                    break
    except Exception:  # noqa: BLE001 - spec A1: any exception raised while checking gives the same failure
        ok = False
    if not ok:
        raise _ia("filt", "not bit-equal to a fresh 6.1 design of its own declared parameters (or design refused)")
    arrays = {name: _ro_copy(getattr(F, name)) for name in _F_ARRAYS}
    return replace(F, **arrays)


def _state_dim(F):
    """n = state dimension of the 6.1 realization of F (D6.1-10: one state per pole; cross-checked against
    state_space(F).A.shape[0] in the layer-1 smoke check)."""
    return int(F.poles_rad_s.shape[0])


def _a2_initial_state(initial_state, supported):
    """Check A2: mode string of the entry point, else "unsupported_initial_state" with the value as passed."""
    if not _is_mode(initial_state, supported):
        raise _refusal(f"unsupported initial_state {initial_state!r}; supported: {supported}",
                       {"reason": REASON_UNSUPPORTED_INITIAL_STATE, "initial_state": initial_state,
                        "supported": supported})
    return initial_state


def _a3_output_tolerance(output_tolerance_v):
    """Check A3 (MP-12, MS-20): R-real, finite, > 0."""
    return _real_checked(output_tolerance_v, "output_tolerance_v", sign=">0")


def _a4_x0(initial_state, x0, provenance, n):
    """Check A4 (MP-05, MP-06, MS-05, MS-06): x0 then provenance; wrong-mode rule outside "explicit"."""
    if initial_state == "explicit":
        if not (_is_f64_1d(x0) and x0.shape == (n,)):
            raise _ia("x0", f"not a float64 one-dimensional numpy array of shape ({n},)")
        if not bool(np.isfinite(x0).all()):
            raise _ia("x0", "an entry is not finite")
        x0n = _ro_copy(x0)
        if not _is_text(provenance):
            raise _ia("provenance", "not a non-empty str")
        return x0n, provenance
    if x0 is not None:
        raise _ia("x0", "given with an initial_state other than 'explicit' (wrong-mode rule)")
    if provenance is not None:
        raise _ia("provenance", "given with an initial_state other than 'explicit' (wrong-mode rule)")
    return None, None


def _a5_x0_bound(initial_state, x0_bound_v):
    """Check A5 (MP-07, MS-07): explicit: None or R-real finite >= 0; otherwise None-only."""
    if initial_state == "explicit":
        if x0_bound_v is None:
            return None
        return _real_checked(x0_bound_v, "x0_bound_v", sign=">=0")
    if x0_bound_v is not None:
        raise _ia("x0_bound_v", "given with an initial_state other than 'explicit' (wrong-mode rule)")
    return None


def _a6_declared(undefined_input_policy, declared_bound_v, declared_bound_provenance):
    """Check A6 (MP-10, MP-11, MS-18, MS-19). Dispatch predicate (flag F-1, open MINOR R6.2aP8-01, reading of the
    review): `type(p) is str and p == "declared_bound"` (the section 8.0 mode-string test). Under the policy:
    declared_bound_v R-real finite > 0, then declared_bound_provenance text; in every other case both None."""
    if type(undefined_input_policy) is str and undefined_input_policy == "declared_bound":
        U = _real_checked(declared_bound_v, "declared_bound_v", sign=">0")
        if not _is_text(declared_bound_provenance):
            raise _ia("declared_bound_provenance", "not a non-empty str")
        return U, declared_bound_provenance
    if declared_bound_v is not None:
        raise _ia("declared_bound_v", "given without undefined_input_policy='declared_bound' (wrong-mode rule)")
    if declared_bound_provenance is not None:
        raise _ia("declared_bound_provenance",
                  "given without undefined_input_policy='declared_bound' (wrong-mode rule)")
    return None, None


def _a7_field_dc(field, initial_state):
    """Check A7 (`propagate`): field is the string "total" and initial_state is "dc_equilibrium" -> IA("field").
    Dispatch predicate as F-1 (exact str); initial_state is already an exact str (A2)."""
    if type(field) is str and field == "total" and initial_state == "dc_equilibrium":
        raise _ia("field", "'total' with initial_state='dc_equilibrium'")


def _a9_mode(value, allowed, name):
    """Check A9 for one parameter: mode string of its row, else IA(name)."""
    if not _is_mode(value, allowed):
        raise _ia(name, f"not one of the mode strings {allowed} (exact str)")
    return value


def _a10_periodic(initial_state, periodic):
    """Check A10 (`propagate_samples`, MS-16): periodic mode -> Seq of exactly three entries (T_p R-real finite > 0;
    delta1 R-real finite >= 0; provenance text); otherwise None-only. Returns (T_p, delta1, provenance) or None."""
    if initial_state == "periodic":
        if not _is_seq(periodic):
            raise _ia("periodic", "not a tuple or list")
        items = tuple(periodic)
        if len(items) != 3:
            raise _ia("periodic", "not exactly three entries")
        T_p = _rreal(items[0])
        if T_p is None or not math.isfinite(T_p) or not T_p > 0.0:
            raise _ia("periodic", "T_p not a real, finite number > 0")
        delta1 = _rreal(items[1])
        if delta1 is None or not math.isfinite(delta1) or not delta1 >= 0.0:
            raise _ia("periodic", "delta1 not a real, finite number >= 0")
        if not _is_text(items[2]):
            raise _ia("periodic", "provenance not a non-empty str")
        return (T_p, delta1, items[2])
    if periodic is not None:
        raise _ia("periodic", "given with an initial_state other than 'periodic' (wrong-mode rule)")
    return None


def _pair_ends(element):
    """A pair (Seq of length 2) with two R-real ends -> (g1, g2) normalized, else None. Finiteness not checked."""
    if not _is_seq(element):
        return None
    items = tuple(element)
    if len(items) != 2:
        return None
    g1, g2 = _rreal(items[0]), _rreal(items[1])
    if g1 is None or g2 is None:
        return None
    return (g1, g2)


def _a11_declared(input_sup_v, input_lipschitz_v_per_s, curvature_v_per_s2, input_error_bound_v, undefined):
    """Check A11 (`propagate_samples`; MS-12, MS-13, MS-14, MS-15, then MS-11 form). Returns
    (U_in, L, curvature, e_in, undefined_form, undefined_value): curvature is a float or a read-only float64 array;
    undefined_form in ("none", "mask", "intervals"). Interval ends: R-real (NaN, inf, reversed, out-of-record ends are
    refused at (2c), not here)."""
    U_in = _real_checked(input_sup_v, "input_sup_v", sign=">=0")
    L = _real_checked(input_lipschitz_v_per_s, "input_lipschitz_v_per_s", sign=">=0")
    if _is_f64_1d(curvature_v_per_s2):
        c = curvature_v_per_s2
        if not bool(np.isfinite(c).all()):
            raise _ia("curvature_v_per_s2", "an entry is not finite")
        if not bool((c >= 0.0).all()):
            raise _ia("curvature_v_per_s2", "an entry is not >= 0")
        K = _ro_copy(c)
    else:
        K = _real_checked(curvature_v_per_s2, "curvature_v_per_s2", sign=">=0")
    e_in = _real_checked(input_error_bound_v, "input_error_bound_v", sign=">=0")
    if undefined is None:
        return U_in, L, K, e_in, "none", None
    if _is_b_1d(undefined):
        return U_in, L, K, e_in, "mask", undefined
    if _is_seq(undefined):
        pairs = []
        for element in tuple(undefined):
            p = _pair_ends(element)
            if p is None:
                raise _ia("undefined", "an element is not a pair of real numbers (section 8.0 R-real rule)")
            pairs.append(p)
        return U_in, L, K, e_in, "intervals", tuple(pairs)
    raise _ia("undefined", "not None, a one-dimensional bool numpy array, or a tuple/list of pairs")


def _flat_instants(x, name):
    """Checks A13 / A14 (MR-05, MS-08): a Seq of R-real finite entries or an F64-1D array with finite entries
    (empty, any order, duplicates allowed). Returns a tuple of normalized floats."""
    if _is_f64_1d(x):
        if not bool(np.isfinite(x).all()):
            raise _ia(name, "an entry is not finite")
        return tuple(float(v) + 0.0 for v in x.tolist())
    if _is_seq(x):
        out = []
        for e in tuple(x):
            v = _rreal(e)
            if v is None:
                raise _ia(name, "an entry is not a real number in the sense of spec section 8.0")
            if not math.isfinite(v):
                raise _ia(name, "an entry is not finite")
            out.append(v)
        return tuple(out)
    raise _ia(name, "neither a tuple/list nor a float64 one-dimensional numpy array")


def _a15_zero_intervals(zero_intervals):
    """Check A15 (MS-10): Seq of pairs with R-real finite ends, g1 < g2, increasing and separated (g2_j < g1_{j+1}).
    Returns a tuple of normalized pairs."""
    if not _is_seq(zero_intervals):
        raise _ia("zero_intervals", "not a tuple or list of pairs")
    pairs = []
    for element in tuple(zero_intervals):
        p = _pair_ends(element)
        if p is None:
            raise _ia("zero_intervals", "an element is not a pair of real numbers (section 8.0 R-real rule)")
        g1, g2 = p
        if not (math.isfinite(g1) and math.isfinite(g2)):
            raise _ia("zero_intervals", "an end is not finite")
        if not g1 < g2:
            raise _ia("zero_intervals", "a pair with g1 >= g2")
        if pairs and not pairs[-1][1] < g1:
            raise _ia("zero_intervals", "pairs not increasing and separated (g2 of a pair >= g1 of the next)")
        pairs.append(p)
    return tuple(pairs)


def _a16_uncertain(uncertain):
    """Check A16 (MS-09): None or B-1D."""
    if uncertain is None or _is_b_1d(uncertain):
        return uncertain
    raise _ia("uncertain", "not None and not a one-dimensional bool numpy array")


def _a17_a18_array(a, name):
    """Checks A17 (`t_s`, MS-02) and A18 (`u_v`, MS-03): F64-1D (no entry is read)."""
    if not _is_f64_1d(a):
        raise _ia(name, "not a float64 one-dimensional numpy array")
    return a


def _a12_residual_tolerance(residual_tolerance_v):
    """Check A12 (`propagate`, MP-13): None, or R-real finite > 0, or exactly +inf. Returns None or the value."""
    if residual_tolerance_v is None:
        return None
    v = _rreal(residual_tolerance_v)
    if v is None:
        raise _ia("residual_tolerance_v", "not None and not a real number in the sense of spec section 8.0")
    if math.isnan(v) or not v > 0.0:     # NaN, -inf, 0, -0.0 and negative values; +inf is accepted
        raise _ia("residual_tolerance_v", "NaN, -inf or not > 0")
    return v


@dataclass(frozen=True)
class _SamplesArgs:
    """Normalized stage-1 values of `propagate_samples` (spec section 8.0 normalized-value rule). Private."""
    F: object
    n: int
    initial_state: str
    eps_y: float
    x0: object
    provenance: object
    x0_bound_v: object
    declared_bound_v: object
    declared_bound_provenance: object
    undefined_input_policy: str
    periodic: object
    input_sup_v: float
    input_lipschitz_v_per_s: float
    curvature_v_per_s2: object
    input_error_bound_v: float
    undefined_form: str
    undefined: object
    boundaries: tuple
    zero_intervals: tuple
    uncertain: object
    t_s: object
    u_v: object


@dataclass(frozen=True)
class _PropagateArgs:
    """Normalized stage-1 values of `propagate`. Private."""
    F: object
    n: int
    initial_state: str
    eps_y: float
    x0: object
    provenance: object
    x0_bound_v: object
    declared_bound_v: object
    declared_bound_provenance: object
    field: str
    transition_policy: str
    undefined_input_policy: str
    residual_tolerance_v: object


@dataclass(frozen=True)
class _ResidualArgs:
    """Normalized stage-1 values of `residual_bounds`. Private."""
    F: object
    initial_state: str
    extra_boundaries: tuple


def _stage1_samples(filt, t_s, u_v, initial_state, x0, provenance, x0_bound_v, boundaries, uncertain,
                    zero_intervals, undefined, input_sup_v, input_lipschitz_v_per_s, curvature_v_per_s2,
                    input_error_bound_v, periodic, undefined_input_policy, declared_bound_v,
                    declared_bound_provenance, output_tolerance_v):
    """Stage 1 of `propagate_samples`: A1, A2, A3, A4, A5, A6, A9, A10, A11, A14, A15, A16, A17, A18 in this order
    (spec section 8 L1452; flag F-2: A14-A16, A18 stay in stage 1). Reads no entry of t_s or u_v."""
    F = _a1_filter(filt)
    n = _state_dim(F)
    init = _a2_initial_state(initial_state, SUPPORTED_INITIAL_STATES_SAMPLES)
    eps_y = _a3_output_tolerance(output_tolerance_v)
    x0n, prov = _a4_x0(init, x0, provenance, n)
    eta = _a5_x0_bound(init, x0_bound_v)
    U, U_prov = _a6_declared(undefined_input_policy, declared_bound_v, declared_bound_provenance)
    policy = _a9_mode(undefined_input_policy, UNDEFINED_INPUT_POLICIES, "undefined_input_policy")
    per = _a10_periodic(init, periodic)
    U_in, L, K, e_in, und_form, und = _a11_declared(input_sup_v, input_lipschitz_v_per_s, curvature_v_per_s2,
                                                    input_error_bound_v, undefined)
    bnd = _flat_instants(boundaries, "boundaries")
    zi = _a15_zero_intervals(zero_intervals)
    unc = _a16_uncertain(uncertain)
    ts = _a17_a18_array(t_s, "t_s")
    uv = _a17_a18_array(u_v, "u_v")
    return _SamplesArgs(F, n, init, eps_y, x0n, prov, eta, U, U_prov, policy, per, U_in, L, K, e_in, und_form,
                        und, bnd, zi, unc, ts, uv)


def _stage1_propagate(filt, field, initial_state, x0, provenance, x0_bound_v, transition_policy,
                      undefined_input_policy, declared_bound_v, declared_bound_provenance, output_tolerance_v,
                      residual_tolerance_v):
    """Stage 1 of `propagate`: A1, A2, A3, A4, A5, A6, A7, A9, A12 in this order. Reads nothing of `result`."""
    F = _a1_filter(filt)
    n = _state_dim(F)
    init = _a2_initial_state(initial_state, SUPPORTED_INITIAL_STATES_PROPAGATE)
    eps_y = _a3_output_tolerance(output_tolerance_v)
    x0n, prov = _a4_x0(init, x0, provenance, n)
    eta = _a5_x0_bound(init, x0_bound_v)
    U, U_prov = _a6_declared(undefined_input_policy, declared_bound_v, declared_bound_provenance)
    _a7_field_dc(field, init)
    fld = _a9_mode(field, FIELDS, "field")
    tp = _a9_mode(transition_policy, TRANSITION_POLICIES, "transition_policy")
    policy = _a9_mode(undefined_input_policy, UNDEFINED_INPUT_POLICIES, "undefined_input_policy")
    eps_u = _a12_residual_tolerance(residual_tolerance_v)
    return _PropagateArgs(F, n, init, eps_y, x0n, prov, eta, U, U_prov, fld, tp, policy, eps_u)


def _stage1_residual(filt, initial_state, t0, extra_boundaries):
    """Stage 1 of `residual_bounds`: A1, A2, A8, A13 in this order (all before `result` is read)."""
    F = _a1_filter(filt)
    init = _a2_initial_state(initial_state, SUPPORTED_INITIAL_STATES_RESIDUAL)
    if t0 is not None:                                       # A8 [REVISAR-DIEGO] (6), section 1 S-8
        raise _ia("t0", "only None is accepted (REST from result.t_s[0])")
    extra = _flat_instants(extra_boundaries, "extra_boundaries")   # A13
    return _ResidualArgs(F, init, extra)


# ------------------------------------------------------------------------------------------------------ stage 2
@dataclass(frozen=True)
class _Record:
    """Instants after (2b): read-only float64 copy, N, and the N = 1 flag of the section 8 N = 1 rule. Private."""
    t_s: np.ndarray
    N: int
    single_instant: bool


def _check_instants(t):
    """Check (2b) on the instants: N = 0, non-finite, non-monotone or repeated instants -> ValueError without a
    reason key. Works on any object read from `result.t_s` (MP-02, MR-02: the result is not type-checked): an object
    that is not a float64 one-dimensional numpy array is refused here without a reason key (flag F-13), so that no
    TypeError or numpy error escapes. Strict increase is tested by comparison (no subtraction, no overflow warning).
    Returns a _Record."""
    if not _is_f64_1d(t):
        raise _plain("instants are not a float64 one-dimensional numpy array (check (2b))")
    N = int(t.shape[0])
    if N == 0:
        raise _plain("empty record: no instant (check (2b))")
    if not bool(np.isfinite(t).all()):
        raise _plain("non-finite instant (check (2b))")
    if N >= 2 and not bool((t[1:] > t[:-1]).all()):
        raise _plain("instants not strictly increasing (non-monotone or repeated; check (2b))")
    return _Record(_ro_copy(t), N, N == 1)


def _check_lengths_samples(a, N):
    """(2b), `propagate_samples` array lengths: u_v, uncertain, boolean undefined: N; per-cell curvature: N - 1."""
    if a.u_v.shape[0] != N:
        raise _plain("u_v length differs from the number of instants (check (2b))")
    if a.uncertain is not None and a.uncertain.shape[0] != N:
        raise _plain("uncertain length differs from the number of instants (check (2b))")
    if a.undefined_form == "mask" and a.undefined.shape[0] != N:
        raise _plain("boolean undefined length differs from the number of instants (check (2b))")
    if isinstance(a.curvature_v_per_s2, np.ndarray) and a.curvature_v_per_s2.shape[0] != N - 1:
        raise _plain("per-cell curvature length differs from N - 1 (check (2b))")


def _check_declared_intervals(intervals, t0, t_last):
    """Check (2c) (`propagate_samples`, D2): every declared interval j, in the order given, must satisfy
    float(t_s[0]) <= g1 < g2 <= float(t_s[-1]) exactly (normalized ends, A11; no tolerance; a NaN end fails). The
    first failing interval raises "undefined_interval_outside_record"."""
    for j, (g1, g2) in enumerate(intervals):
        if not (t0 <= g1 < g2 <= t_last):
            raise _refusal(f"declared undefined interval {j} = ({g1!r}, {g2!r}) is not inside the record "
                           f"[{t0!r}, {t_last!r}] (check (2c))",
                           {"reason": REASON_UNDEFINED_INTERVAL_OUTSIDE_RECORD, "interval_index": j,
                            "interval": (g1, g2), "record_span": (t0, t_last)})


def _check_zero_intervals_record(intervals, t0, t_last):
    """Check (2c') (`propagate_samples`): every zero interval inside the record, compared exactly as in (2c), in the
    order given -> IA("zero_intervals") [REVISAR-DIEGO] (3)."""
    for g1, g2 in intervals:
        if not (t0 <= g1 < g2 <= t_last):
            raise _ia("zero_intervals", "a zero interval is not inside the record (check (2c'))")


def _guard_filter_grid(F, rec):
    """Check (2d), filter-grid guard of spec section 5.3, only for N >= 2 (N = 1 rule): accepted only if
    max_k |p_k| * max_k Delta_k <= 30, evaluated in floating point with the poles of the 6.1 design (accepting
    form; a NaN or overflowed product refuses). No reason key."""
    if rec.single_instant:
        return
    t = rec.t_s
    with np.errstate(over="ignore", invalid="ignore"):
        dmax = float(np.max(t[1:] - t[:-1]))
        pmax = float(np.max(np.abs(F.poles_rad_s)))
        prod = pmax * dmax
    if not prod <= 30.0:
        raise _plain(f"filter-grid guard: max|p| * max(Delta) = {prod!r} > 30 (spec section 5.3; the grid does not "
                     f"resolve the filter's own dynamics)")


@dataclass(frozen=True)
class _SamplesStage2:
    """Stage-2 output of `propagate_samples`: the record and the read-only private copies of the per-instant
    arrays. Private."""
    record: _Record
    u_v: np.ndarray
    uncertain: object
    undefined_mask: object


def _stage2_samples(a):
    """Stage 2 of `propagate_samples` in the order (2b), (2c), (2c'), (2d) (no (2a): no configuration). The N = 1
    rule: (2d) is skipped and `record.single_instant` tells stage 3 to raise "no_usable_instant" at (3b), before
    (3a)."""
    rec = _check_instants(a.t_s)
    _check_lengths_samples(a, rec.N)
    t0, t_last = float(rec.t_s[0]), float(rec.t_s[-1])
    if a.undefined_form == "intervals":
        _check_declared_intervals(a.undefined, t0, t_last)
    _check_zero_intervals_record(a.zero_intervals, t0, t_last)
    _guard_filter_grid(a.F, rec)
    u = _ro_copy(a.u_v)
    unc = _ro_copy(a.uncertain) if a.uncertain is not None else None
    und = _ro_copy(a.undefined) if a.undefined_form == "mask" else None
    return _SamplesStage2(rec, u, unc, und)


def _has_bounded_rows(result):
    """True when the constituent catalogue of spec section 4.3 has at least one row of region u or s (structural,
    read from the configuration only, before the catalogue is built): an s row exists for every target and every
    leakage path, a u row for every LO feedthrough and for every RF feedthrough of an echo or a leakage path. A row
    with A_hat = 0 (e.g. rho = 0) still exists (flag F-L7-2). Attribute / item access only (section 7.1)."""
    targets = result.config.stage4.stage3.targets
    lk = result.signal.leakage
    if len(targets) > 0 or len(lk.paths) > 0:
        return True
    return any(lk.feedthrough[q].source == "lo" for q in range(len(lk.feedthrough)))


def _scope_checks_propagate(result, a):
    """Check (2a) of `propagate` (spec section 8 stage 2, in this order; ValueError without a reason key): I/Q
    architecture (S-2); any target velocity v_i != 0 (S-3; a NaN velocity is refused too); triangle or SFCW waveform
    (S-1); field="total" when `total_output_evaluated` is not True; field="difference" with residual_tolerance_v None
    when u or s constituents exist (`_has_bounded_rows`). Reads the configuration and `total_output_evaluated` only
    (attribute access); no instant and no sample class is read."""
    cfg5 = result.config
    if cfg5.iq is not None:
        raise _plain("propagate: the I/Q architecture is outside the 6.2a scope (S-2; check (2a))")
    cfg3 = cfg5.stage4.stage3
    for i, spec in enumerate(cfg3.targets, start=1):
        if spec.velocity_mps != 0.0:
            raise _plain(f"propagate: target {i} has velocity {spec.velocity_mps!r} m/s; every v_i must be 0 in the "
                         f"6.2a scope (S-3; check (2a))")
    w = cfg3.waveform
    if isinstance(w, _wf.SteppedFrequencyWaveform) or (isinstance(w, _wf.LinearFMWaveform)
                                                        and w.cfg.waveform != "sawtooth"):
        raise _plain("propagate: triangle and SFCW waveforms are outside the 6.2a scope (S-1; check (2a))")
    if a.field == "total" and result.total_output_evaluated is not True:
        raise _plain("propagate: field='total' needs total_output_evaluated = True on the Stage 5 result (the instants "
                     "do not resolve the sum term; check (2a))")
    if a.field == "difference" and a.residual_tolerance_v is None and _has_bounded_rows(result):
        raise _plain("propagate: field='difference' with u or s constituents requires residual_tolerance_v (volts, no "
                     "default; math.inf states that the residual bound is reported and never refused; spec section "
                     "5.4, check (2a))")


def _stage2_propagate(result, a):
    """Stage 2 of `propagate` in the order (2a), (2b) on result.t_s (attribute read; read exceptions propagate
    unchanged), (2d). Returns the _Record."""
    _scope_checks_propagate(result, a)
    rec = _check_instants(result.t_s)
    _guard_filter_grid(a.F, rec)
    return rec


def _stage2_residual(result):
    """Stage 2 of `residual_bounds`: the instants check (2b) on result.t_s ([REVISAR-DIEGO] (5)); N = 1 accepted
    (MR-02). Read exceptions propagate unchanged."""
    return _check_instants(result.t_s)


# ============================================================================ layer 2: filter core (spec section 5.1)
# Pass identifiers, in the fixed order of spec section 5.1 item 6 (h_sp, h_sp', e^{As}B, gamma), and the key under
# which each pass reports its evaluation count (`enclosure_evaluations`, refusal `details["quantity"]`).
_PASS_HSP = "h_sp"
_PASS_DHSP = "h_sp'"
_PASS_EASB = "e^{As}B"
_PASS_GAMMA = "gamma"
_PASS_ORDER = (_PASS_HSP, _PASS_DHSP, _PASS_EASB, _PASS_GAMMA)
_PASS_QUANTITY = MappingProxyType({_PASS_HSP: "h1_upper/hsup_upper", _PASS_DHSP: "dh1_upper",
                                   _PASS_EASB: "G/beta", _PASS_GAMMA: "gamma"})
# The six certified quantities and the pass that produces each (CR-E1 / CR-E2: one producer per quantity).
_CERTIFIED_SOURCE = MappingProxyType({"h1_upper": _PASS_HSP, "hsup_upper": _PASS_HSP, "dh1_upper": _PASS_DHSP,
                                      "G": _PASS_EASB, "beta": _PASS_EASB, "gamma": _PASS_GAMMA})

# Constants of the termination rule of spec section 5.1 (items 2-5); none of them is a tolerance of a bound.
_ENC_REL = 1.0e-6            # item 4: (1 + 1e-6) sup criterion and the 1e-6 (h/T) I_low integral criterion
_ENC_TAIL_REL = 1.0e-9       # item 5: integral tails <= 1e-9 I_low
_ENC_K_FLOOR = 1.0e-10       # item 5: T0 = ln(K / 1e-10) / |sigma|
_ENC_GRID_CELLS = 256.0      # item 2: steps <= T / 256
_ENC_RATE_STEP = 0.25        # item 2: steps <= 1 / (4 rho(s))
_ENC_ROOT_BISECTIONS = 53    # cell bounds: a sign-change piece is bisected 53 times in x = (s - a)/h
_ENC_S_SERIES = 1.0e-8       # S(z) = sinh(z)/z: series 1 + z^2/6 for |z| < 1e-8 (error O(z^4) < 1e-32)
_ENC_CHUNK = 20000           # vectorization block (rows); no effect on any value
_ENC_FULL_GRID_COUNT = 1 << 16   # initial-grid refusal: n0 is counted exactly up to this many cells (flag F-15)


def _up(x):
    """x * (1 + 1e-9): the inflation of spec section 2. It is the ONLY place where the factor multiplies an upper
    value: `_certified` (every reported or consumed certified quantity), `_partial_l1_upper` (the Theorem U-C
    partial-integral enclosures, flag F-PI) and the upper ends of the refusal brackets (`_resource_refusal`,
    `_partial_refusal`) call it (CR-E1)."""
    return x * (1.0 + ENCLOSURE_INFLATION)


def _down(x):
    """x * (1 - 1e-9): the lower end of a refusal bracket widened as spec section 5.1 item 6 states."""
    return x * (1.0 - ENCLOSURE_INFLATION)


def _S(z):
    """S(z) = sinh(z)/z (S(0) = 1), elementwise, real or complex; series 1 + z^2/6 near 0 (spec section 5.1)."""
    z = np.asarray(z)
    with np.errstate(all="ignore"):
        safe = np.where(z == 0, 1.0, z)
        return np.where(np.abs(z) < _ENC_S_SERIES, 1.0 + z * z / 6.0, np.sinh(z) / safe)


def _expo(s, p):
    """(len(s), n) complex matrix of e^{p_k s_i}. Forming one row is one "evaluation" of spec section 5.1."""
    with np.errstate(all="ignore"):
        return np.exp(np.multiply.outer(np.asarray(s, dtype=np.float64), p))


def _modal_sum(a, sk, w):
    """sum_k w_k e^{sigma_k a} for an array a (real, non-increasing in a when every sigma_k < 0 and w_k >= 0)."""
    a = np.asarray(a, dtype=np.float64)
    out = np.empty(a.shape[0])
    with np.errstate(all="ignore"):
        for i0 in range(0, a.shape[0], _ENC_CHUNK):
            out[i0:i0 + _ENC_CHUNK] = np.exp(np.multiply.outer(a[i0:i0 + _ENC_CHUNK], sk)) @ w
    return out


def _finite_max(x):
    """Largest finite entry (-inf when none): a NaN or infinite value is never taken as a certified lower value."""
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    return float(x.max()) if x.size else -math.inf


def _any_max(x):
    """Largest entry for an upper end (+inf when an entry is NaN or +inf; -inf for an empty array)."""
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return -math.inf
    if bool(np.isnan(x).any()):
        return math.inf
    return float(x.max())


class _ThetaBar:
    """Closed form Theta_bar(tau) = sum_k |r_k| e^{sigma_k tau} / |sigma_k| (spec section 5.1; unit 1, tau in s).
    SYNTHETIC. In exact arithmetic Theta_bar(tau) >= Theta(tau) = int_tau^inf |h_sp| and it is non-increasing. It is a
    closed form of the 6.1 poles and residues, NOT one of the six certified enclosures (spec section 2)."""
    __slots__ = ("_w", "_sk")

    def __init__(self, abs_r, sk):
        w = np.asarray(abs_r, dtype=np.float64) / np.abs(np.asarray(sk, dtype=np.float64))
        w.setflags(write=False)
        s = np.array(sk, dtype=np.float64)
        s.setflags(write=False)
        self._w = w
        self._sk = s

    def __call__(self, tau):
        """Theta_bar at tau (s): a float for a scalar tau, a float64 array for an array tau."""
        if isinstance(tau, np.ndarray):
            with np.errstate(all="ignore"):
                return np.exp(np.multiply.outer(tau.astype(np.float64), self._sk)) @ self._w
        t = float(tau)
        return math.fsum(float(w) * math.exp(float(s) * t) for w, s in zip(self._w, self._sk))

    def __repr__(self):
        return f"Theta_bar(<{self._w.shape[0]} modes>)"


class _VectorModes:
    """Modal form of the vector functions of spec section 5.1 from the 6.1 realization (A, B, C) used unchanged:
    A = V diag(lam) W, W = V^{-1}. e^{As}B = sum_k uB_k e^{lam_k s}, uB_k = v_k (w_k^T B) (G, beta pass);
    e^{A^T t} C^T = sum_k uC_k e^{lam_k t}, uC_k = (C v_k) w_k (gamma pass). Complex arithmetic, real functions.
    Private. Roundoff of the eigendecomposition is not enclosed (spec section 2); the `expm` cross-check of
    `_modal_crosscheck` reports it as an ESTIMATE."""
    __slots__ = ("lam", "U_B", "U_C", "un_B", "un_C", "ainvb_norm", "c_norm")

    def __init__(self, A, B, C):
        lam, V = np.linalg.eig(A)
        W = np.linalg.inv(V)
        if not (bool(np.isfinite(lam).all()) and bool(np.isfinite(V).all()) and bool(np.isfinite(W).all())):
            raise _plain("eigendecomposition of the 6.1 realization is not finite (repeated or defective pole; "
                         "spec section 5.4 refusal 'repeated pole')")
        self.lam = lam
        self.U_B = V * (W @ B.astype(np.complex128))[None, :]
        self.U_B = self.U_B.T.copy()                         # rows u_k = v_k (w_k^T B)
        self.U_C = W * (C.astype(np.complex128) @ V)[:, None]  # rows u_k = (C v_k) w_k
        self.un_B = np.linalg.norm(self.U_B, axis=1)
        self.un_C = np.linalg.norm(self.U_C, axis=1)
        self.ainvb_norm = float(np.linalg.norm(np.linalg.solve(A, B)))
        self.c_norm = float(np.linalg.norm(C))


class _FilterCore:
    """Filter-only data of one 6.1 design, built from the private re-designed instance F of check A1 (spec sections
    3, 5.1). SYNTHETIC. Private.

    Attributes: F; key (design key of the enclosure cache); design (read-only mapping family, kind, order, fc_hz,
    ripple_db, bessel_norm: the `design` entry of the refusal details); ss = if_filter.state_space(F) used unchanged
    (no re-realization, re-ordering or balancing; section_order copied); A (n, n), B (n,), C (n,) read-only float64;
    D = 0 (low-pass) or h0_lowpass (high-pass); poles p_k (rad/s, the 6.1 poles); residues r_k (1/s) of
    H_sp = H - D = sum_k r_k/(s - p_k), r_k = gain prod(p_k - z)/prod_{j != k}(p_k - p_j); sigma_k = Re p_k,
    sigma = max sigma_k (1/s); K_h = sum |r_k| (1/s); theta_bar (closed form). Vector modal data (e^{As}B, gamma) are
    formed on first use (`vector()`)."""
    __slots__ = ("F", "key", "design", "ss", "A", "B", "C", "D", "n", "poles", "residues", "sigma_k", "sigma",
                 "K_h", "theta_bar", "section_order", "_vector")

    def __init__(self, F):
        self.F = F
        ss = if_filter.state_space(F)
        self.ss = ss
        self.section_order = ss.section_order
        self.A = _ro_copy(np.array(ss.A, dtype=np.float64))
        self.B = _ro_copy(np.array(ss.B, dtype=np.float64).ravel())
        self.C = _ro_copy(np.array(ss.C, dtype=np.float64).ravel())
        self.n = int(self.A.shape[0])
        self.D = 0.0 if F.kind == "lowpass" else float(F.h0_lowpass)
        p = np.array(F.poles_rad_s, dtype=np.complex128)
        z = np.array(F.zeros_rad_s, dtype=np.complex128)
        r = np.empty(p.shape[0], dtype=np.complex128)
        for k in range(p.shape[0]):
            den = np.prod(p[k] - np.delete(p, k))
            if not (den != 0 and np.isfinite(den)):
                raise _plain("repeated pole: the residue form of spec section 5.1 needs simple poles (section 5.4)")
            r[k] = F.gain * np.prod(p[k] - z) / den
        self.poles = _ro_copy(p)
        self.residues = _ro_copy(r)
        sk = p.real.copy()
        self.sigma_k = _ro_copy(sk)
        self.sigma = float(np.max(sk))
        self.K_h = float(np.sum(np.abs(r)))
        self.theta_bar = _ThetaBar(np.abs(r), sk)
        self.design = MappingProxyType({"family": F.family, "kind": F.kind, "order": F.order, "fc_hz": F.fc_hz,
                                        "ripple_db": F.ripple_db, "bessel_norm": F.bessel_norm})
        self.key = _design_key(F)
        self._vector = None

    def vector(self):
        """The _VectorModes of the realization (formed once)."""
        if self._vector is None:
            self._vector = _VectorModes(self.A, self.B, self.C)
        return self._vector


def _float_bits(x):
    return None if x is None else struct.pack("<d", float(x))


def _design_key(F):
    """Cache key of a design: the 6.1 poles, zeros and gain (spec section 5.1 item 6) plus the declared parameters
    and h0_lowpass (a superset: it can only separate designs, never merge two)."""
    return (F.family, F.kind, F.order, _float_bits(F.fc_hz), _float_bits(F.ripple_db), F.bessel_norm,
            F.poles_rad_s.tobytes(), F.zeros_rad_s.tobytes(), _float_bits(F.gain), _float_bits(F.h0_lowpass))


_CORE_CACHE = {}
_CACHE_MAX = 4096


def _filter_core(F):
    """The _FilterCore of the private instance F (memoized by design key; F is a fresh 6.1 design, A1)."""
    key = _design_key(F)
    core = _CORE_CACHE.get(key)
    if core is None:
        core = _FilterCore(F)
        if len(_CORE_CACHE) >= _CACHE_MAX:
            _CORE_CACHE.pop(next(iter(_CORE_CACHE)))
        _CORE_CACHE[key] = core
    return core


def _horizon_T0(K, sigma, what):
    """Item 5: T0 = ln(K / 1e-10) / |sigma| (s). K is dimensionless; T0 > 0 is DERIVED for every 6.1 design
    (section 5.1, three bounds). A non-finite or non-positive T0 cannot start the pass: refused without a reason key
    (fail closed; never reached by a 6.1 design)."""
    with np.errstate(all="ignore"):
        T0 = math.log(K / _ENC_K_FLOOR) / abs(sigma) if (K > 0.0 and math.isfinite(K)) else math.nan
    if not (math.isfinite(T0) and T0 > 0.0):
        raise _plain(f"enclosure horizon of the {what} pass is not a finite positive time (K = {K!r}); spec "
                     f"section 5.1 item 5")
    return T0


def _graded_grid(T, p, w, limit):
    """Item 2: nodes s_0 = 0, s_{i+1} = min(T, s_i + min(T/256, 1/(4 rho(s_i)))), with the modal-weighted rate
    rho(s) = sum_k w_k |p_k| e^{sigma_k s} / sum_k w_k e^{sigma_k s}. The common factor e^{sigma* s}, sigma* = max of
    sigma_k over w_k > 0, is divided out of numerator and denominator (an identical value in exact arithmetic that
    does not underflow at large s; flag F-14). The nodes depend only on the poles and weights, so n0 is known before g
    is evaluated. Returns (nodes, n0, None), or (None, cells, why) when the grid has more than `limit` cells
    (cells = exact n0 when n0 <= max(limit, 2**16), otherwise the count reached, a lower value; flag F-15) or makes
    no progress in floating point."""
    sk = [float(v) for v in np.real(p)]
    ap = [float(v) for v in np.abs(p)]
    wl = [float(v) for v in w]
    alive = [k for k in range(len(wl)) if wl[k] > 0.0]
    smax = max(sk[k] for k in alive)
    hmax = T / _ENC_GRID_CELLS
    ceiling = max(limit, _ENC_FULL_GRID_COUNT)
    nodes = [0.0]
    x = 0.0
    while x < T:
        num = 0.0
        den = 0.0
        for k in alive:
            e = wl[k] * math.exp((sk[k] - smax) * x)
            num += e * ap[k]
            den += e
        rho = num / den
        xn = x + min(hmax, _ENC_RATE_STEP / rho)
        if xn > T:
            xn = T
        if not xn > x:
            return None, len(nodes) - 1, "the graded grid makes no progress in floating point"
        nodes.append(xn)
        x = xn
        if len(nodes) - 1 > ceiling:
            return None, len(nodes) - 1, "more than this many initial cells (count stopped)"
    n0 = len(nodes) - 1
    if n0 > limit:
        return None, n0, "initial cells"
    return np.array(nodes, dtype=np.float64), n0, None


class _Cells:
    """Current cells of a pass (struct of arrays). a: left ends; h: widths; I_lo: clipped cell lower values of the
    integral (item 1); I_up: cell upper values; sv: cell upper values of the sup; slo: certified cell lower values of
    the sup; ends: rule-specific data."""
    __slots__ = ("a", "h", "I_lo", "I_up", "sv", "slo", "ends")

    def __init__(self, a, h, I_lo, I_up, sv, slo, ends):
        self.a, self.h, self.I_lo, self.I_up, self.sv, self.slo, self.ends = a, h, I_lo, I_up, sv, slo, ends

    @property
    def size(self):
        return int(self.a.shape[0])


def _hermite_cell_bounds(h, g0, d0, g1, d1, M4):
    """Revision-6 scalar cell bounds of spec section 5.1 on [a, a + h] (DERIVED-AUTHOR, Hermite-Genocchi).

    H = cubic Hermite interpolant of (g, g') at the cell ends, in x = (s - a)/h: H(x) = c0 + c1 x + c2 x^2 + c3 x^3.
    |g - H| <= M4 (s - a)^2 (b - s)^2 / 24, M4 = sum_k |c_k||p_k|^4 e^{sigma_k a} >= sup_cell |g''''|.
    Integral: J_lo <= int_cell |H| <= J_up computed exactly on the monotone pieces between the real roots of H' in
    (0, 1); a piece without a sign change gives |P(x_r) - P(x_l)| to both; a piece with a sign change is bisected 53
    times on the sign of H, the bracket [lo, hi] is excluded from J_lo and adds h (hi - lo) max(|H(lo)|, |H(hi)|) to
    J_up. Cell integral in [max(0, J_lo - M4 h^5/720), J_up + M4 h^5/720] (lower end clipped, item 1). Sup: upper
    sup|H| + M4 h^4/384, certified lower value max(0, sup|H| - M4 h^4/384).
    Returns (I_lo, I_up, sv, slo); a non-finite input gives non-finite (never accepted) values."""
    with np.errstate(all="ignore"):
        c0 = g0
        c1 = h * d0
        c2 = 3.0 * (g1 - g0) - h * (2.0 * d0 + d1)
        c3 = 2.0 * (g0 - g1) + h * (d0 + d1)
        qa = 3.0 * c3
        qb = 2.0 * c2
        qc = c1
        disc = qb * qb - 4.0 * qa * qc
        sq = np.sqrt(np.maximum(disc, 0.0))
        q = -0.5 * (qb + np.where(qb >= 0.0, sq, -sq))
        r1 = np.where(qa != 0.0, q / np.where(qa != 0.0, qa, 1.0),
                      np.where(qb != 0.0, -qc / np.where(qb != 0.0, qb, 1.0), np.nan))
        r2 = np.where((qa != 0.0) & (q != 0.0), qc / np.where(q != 0.0, q, 1.0), np.nan)
        r1 = np.where(disc >= 0.0, r1, np.nan)
        r2 = np.where(disc >= 0.0, r2, np.nan)
        r1 = np.where((r1 > 0.0) & (r1 < 1.0), r1, 0.0)
        r2 = np.where((r2 > 0.0) & (r2 < 1.0), r2, 0.0)
        X = np.sort(np.stack([np.zeros_like(h), r1, r2, np.ones_like(h)], axis=1), axis=1)
        C0, C1, C2, C3 = c0[:, None], c1[:, None], c2[:, None], c3[:, None]
        HX = ((C3 * X + C2) * X + C1) * X + C0
        PX = (((C3 / 4.0 * X + C2 / 3.0) * X + C1 / 2.0) * X + C0) * X
        supH = np.max(np.abs(HX), axis=1)
        J_lo = np.zeros_like(h)
        J_up = np.zeros_like(h)
        for j in range(3):
            xl = X[:, j]
            xr = X[:, j + 1]
            Hl = HX[:, j]
            Hr = HX[:, j + 1]
            sc = (np.sign(Hl) * np.sign(Hr)) < 0.0   # sign test free of underflow in Hl * Hr (F-PI verification G5)
            whole = np.abs(PX[:, j + 1] - PX[:, j])
            J_lo += np.where(sc, 0.0, whole)
            J_up += np.where(sc, 0.0, whole)
            if bool(sc.any()):
                ii = np.flatnonzero(sc)
                lo = xl[ii].copy()
                hi = xr[ii].copy()
                sl = np.sign(Hl[ii])
                k0, k1, k2, k3 = c0[ii], c1[ii], c2[ii], c3[ii]
                for _ in range(_ENC_ROOT_BISECTIONS):
                    mid = 0.5 * (lo + hi)
                    hm = ((k3 * mid + k2) * mid + k1) * mid + k0
                    same = np.sign(hm) == sl
                    lo = np.where(same, mid, lo)
                    hi = np.where(same, hi, mid)
                Plo = (((k3 / 4.0 * lo + k2 / 3.0) * lo + k1 / 2.0) * lo + k0) * lo
                Phi_ = (((k3 / 4.0 * hi + k2 / 3.0) * hi + k1 / 2.0) * hi + k0) * hi
                Hlo = ((k3 * lo + k2) * lo + k1) * lo + k0
                Hhi = ((k3 * hi + k2) * hi + k1) * hi + k0
                part = np.abs(Plo - PX[ii, j]) + np.abs(PX[ii, j + 1] - Phi_)
                J_lo[ii] += part
                J_up[ii] += part + (hi - lo) * np.maximum(np.abs(Hlo), np.abs(Hhi))
        E5 = M4 * h ** 5 / 720.0
        E4 = M4 * h ** 4 / 384.0
        I_lo = np.maximum(0.0, h * J_lo - E5)
        I_lo = np.where(np.isnan(J_lo) | np.isnan(E5), np.nan, I_lo)
        I_up = h * J_up + E5
        sv = supH + E4
        slo = np.maximum(supH - E4, 0.0)
    return I_lo, I_up, sv, slo


class _ScalarRule:
    """Scalar g(s) = Re sum_k c_k e^{p_k s} (c = r: h_sp; c = r p: h_sp'), with the Hermite cell bounds. One
    evaluation = one instant; the initial grid costs n0 + 1, a bisection level one per bisected cell (its midpoint)."""
    integral = True

    def __init__(self, c, p):
        self.c = c
        self.cp = c * p
        self.p = p
        self.sk = p.real.copy()
        self.weights = np.abs(c)
        self.w4 = np.abs(c) * np.abs(p) ** 4

    @staticmethod
    def max_cells(remaining):
        return remaining - 1

    @staticmethod
    def initial_cost(n0):
        return n0 + 1

    @staticmethod
    def bisect_cost(nb):
        return nb

    def _ev(self, s):
        g = np.empty(s.shape[0])
        d = np.empty(s.shape[0])
        for i0 in range(0, s.shape[0], _ENC_CHUNK):
            E = _expo(s[i0:i0 + _ENC_CHUNK], self.p)
            with np.errstate(all="ignore"):
                g[i0:i0 + _ENC_CHUNK] = (E @ self.c).real
                d[i0:i0 + _ENC_CHUNK] = (E @ self.cp).real
        return g, d

    def _cells(self, a, h, g0, d0, g1, d1):
        M4 = _modal_sum(a, self.sk, self.w4)
        I_lo, I_up, sv, slo = _hermite_cell_bounds(h, g0, d0, g1, d1, M4)
        return _Cells(a, h, I_lo, I_up, sv, slo, (g0, d0, g1, d1))

    def start(self, nodes):
        g, d = self._ev(nodes)
        cs = self._cells(nodes[:-1].copy(), np.diff(nodes), g[:-1], d[:-1], g[1:], d[1:])
        return cs, _finite_max(np.abs(g))

    def refine(self, cs, mask):
        a = cs.a[mask]
        h = cs.h[mask] * 0.5
        g0, d0, g1, d1 = (e[mask] for e in cs.ends)
        m = a + h
        gm, dm = self._ev(m)
        new = self._cells(np.concatenate([a, m]), np.concatenate([h, h]), np.concatenate([g0, gm]),
                          np.concatenate([d0, dm]), np.concatenate([gm, g1]), np.concatenate([dm, d1]))
        return new, _finite_max(np.abs(gm))


class _VectorRule:
    """Vector g(s) = sum_k u_k e^{p_k s} (rows u_k), f = ||g||_2, with the revision-6 vector cell bounds of spec
    section 5.1 on [m - h/2, m + h/2]:
    * integral (when `integral`): lower end h Re sum_k (q1 + i q2)^T u_k e^{p_k m} S((p_k - i omega0) h/2), clipped at
      0 (item 1); upper end (h/2)[sum_{k,l} u_k^T u_l e^{(p_k + p_l) m} S((p_k + p_l - lambda) h/2)/||g_m|| +
      ||g_m|| S(lambda h/2)] (u_k^T u_l without conjugation, as written), never below the clipped lower end;
    * sup: max(||g_m - d_m h/2||, ||g_m + d_m h/2||) + L2loc h^2/8, L2loc = ||g''(m)|| + (h/2)||g'''(m)|| +
      (h^2/8) sum_k ||u_k|| |p_k|^4 e^{sigma_k (m - h/2)}; certified lower value ||g_m||.
    One evaluation = one instant: the initial nodes and the midpoint of every examined cell; the initial grid costs
    2 n0 + 1, a bisection level two per bisected cell (the children's midpoints)."""

    def __init__(self, U, p, integral):
        self.U = U
        self.p = p
        self.sk = p.real.copy()
        self.integral = integral
        un = np.linalg.norm(U, axis=1)
        self.weights = un
        self.w4 = un * np.abs(p) ** 4
        self.U1 = U * p[:, None]
        self.U2 = U * (p ** 2)[:, None]
        self.U3 = U * (p ** 3)[:, None]
        self.M = U @ U.T                       # M_kl = u_k^T u_l (complex symmetric; no conjugation)
        self.P2 = p[:, None] + p[None, :]

    @staticmethod
    def max_cells(remaining):
        return (remaining - 1) // 2

    @staticmethod
    def initial_cost(n0):
        return 2 * n0 + 1

    @staticmethod
    def bisect_cost(nb):
        return 2 * nb

    def _norms_at(self, s):
        out = np.empty(s.shape[0])
        for i0 in range(0, s.shape[0], _ENC_CHUNK):
            E = _expo(s[i0:i0 + _ENC_CHUNK], self.p)
            with np.errstate(all="ignore"):
                out[i0:i0 + _ENC_CHUNK] = np.linalg.norm((E @ self.U).real, axis=1)
        return out

    def _cells(self, a, h):
        nc = a.shape[0]
        I_lo = np.zeros(nc)
        I_up = np.zeros(nc)
        sv = np.empty(nc)
        fm = np.empty(nc)
        m = a + 0.5 * h
        w4a = _modal_sum(a, self.sk, self.w4)
        p = self.p
        for i0 in range(0, nc, _ENC_CHUNK):
            sl = slice(i0, i0 + _ENC_CHUNK)
            E = _expo(m[sl], p)
            hh = h[sl]
            with np.errstate(all="ignore"):
                gm = (E @ self.U).real
                d1 = (E @ self.U1).real
                d2 = (E @ self.U2).real
                d3 = (E @ self.U3).real
                c0 = np.linalg.norm(gm, axis=1)
                L2loc = (np.linalg.norm(d2, axis=1) + 0.5 * hh * np.linalg.norm(d3, axis=1)
                         + hh ** 2 / 8.0 * w4a[sl])
                half = d1 * (0.5 * hh)[:, None]
                sv[sl] = (np.maximum(np.linalg.norm(gm - half, axis=1), np.linalg.norm(gm + half, axis=1))
                          + L2loc * hh ** 2 / 8.0)
                fm[sl] = c0
                if self.integral:
                    ok = (c0 > 0.0) & np.isfinite(c0)
                    c0s = np.where(ok, c0, 1.0)
                    q1 = gm / c0s[:, None]
                    lam = np.sum(gm * d1, axis=1) / c0s ** 2
                    rr = d1 - np.sum(q1 * d1, axis=1)[:, None] * q1
                    rn = np.linalg.norm(rr, axis=1)
                    q2 = np.where(rn[:, None] > 0.0, rr / np.where(rn > 0.0, rn, 1.0)[:, None], 0.0)
                    w0 = rn / c0s
                    alpha = (q1 + 1j * q2) @ self.U.T
                    z = (p[None, :] - 1j * w0[:, None]) * (0.5 * hh)[:, None]
                    lo = np.real(np.sum(alpha * E * _S(z), axis=1)) * hh
                    zz = (self.P2[None, :, :] - lam[:, None, None]) * (0.5 * hh)[:, None, None]
                    Qc = np.real(np.einsum("ck,kl,cl,ckl->c", E, self.M, E, _S(zz))) * hh / c0s
                    cc = c0s * hh * np.real(_S(lam * hh * 0.5))
                    up = 0.5 * (Qc + cc)
                    lo_c = np.maximum(lo, 0.0)
                    lo_c = np.where(np.isnan(lo), np.nan, lo_c)
                    I_lo[sl] = np.where(ok, lo_c, 0.0)
                    I_up[sl] = np.where(ok, np.where(np.isnan(up), np.nan, np.maximum(up, lo_c)), math.inf)
        return _Cells(a, h, I_lo, I_up, sv, fm, None)

    def start(self, nodes):
        fn = self._norms_at(nodes)
        cs = self._cells(nodes[:-1].copy(), np.diff(nodes))
        return cs, _finite_max(fn)

    def refine(self, cs, mask):
        a = cs.a[mask]
        h = cs.h[mask] * 0.5
        new = self._cells(np.concatenate([a, a + h]), np.concatenate([h, h]))
        return new, -math.inf


@dataclass(frozen=True)
class _PassRecord:
    """Outcome of one accepted pass of spec section 5.1 (cached in _ENC_CACHE). Private.

    `raw_upper`: the certified upper values of the pass BEFORE the (1 + 1e-9) inflation (integral: sum of cell upper
    values + tail(T); sup: max(sup enclosure over [0, T], sup tail(T))). It is read ONLY by `_certified`, which
    multiplies by (1 + 1e-9); no other code may read it (CR-E1, CR-E2). evaluations: count of the pass (initial
    grids, phases 1 and 2, horizon doublings together). interval_s: the accepted horizon T (s)."""
    pass_id: str
    raw_upper: MappingProxyType
    evaluations: int
    interval_s: float
    horizon_start_s: float
    doublings: int
    initial_cells: int
    phase1_levels: int
    phase2_levels: int
    I_low: object
    sup_lower: object
    T_p: object
    cap: object


def _resource_refusal(core, pass_id, T_p, *, evaluations, cap, phase, horizon_s, doublings, unresolved_cells,
                      bracket, sup_bracket, note=""):
    """ValueError "enclosure_resource_limit" of spec section 5.1 item 6 with the details keys in the spec order:
    reason, quantity, design, T_p (G/beta only), evaluations (count reached before the refused batch, <= cap), cap,
    phase, horizon_s, doublings, unresolved_cells, bracket (absent for gamma), sup_bracket (h_sp, e^{As}B and gamma
    passes, phases 1 and 2; absent at the initial grid, flag F-17). Both brackets are widened by (1 -/+ 1e-9). A
    resource limit never says that the design is invalid, and no unconverged enclosure is returned."""
    quantity = _PASS_QUANTITY[pass_id]
    d = {"reason": REASON_ENCLOSURE_RESOURCE_LIMIT, "quantity": quantity, "design": core.design}
    if pass_id == _PASS_EASB:
        d["T_p"] = T_p
    d["evaluations"] = int(evaluations)
    d["cap"] = cap
    d["phase"] = phase
    d["horizon_s"] = float(horizon_s)
    d["doublings"] = int(doublings)
    d["unresolved_cells"] = int(unresolved_cells)
    if pass_id != _PASS_GAMMA:
        lo, hi = bracket
        d["bracket"] = (float(_down(lo)), float(_up(hi)))
    if sup_bracket is not None and pass_id != _PASS_DHSP:
        lo, hi = sup_bracket
        d["sup_bracket"] = (float(_down(lo)), float(_up(hi)))
    msg = (f"enclosure_resource_limit: the {quantity} pass of spec section 5.1 needs more than "
           f"ENCLOSURE_MAX_EVALUATIONS = {cap!r} evaluations ({phase}, {int(evaluations)} evaluations done{note}); "
           f"this is a resource limit, not a statement that the design is invalid; no unconverged enclosure is "
           f"returned")
    return _refusal(msg, d)


def _run_pass(core, pass_id, rule, cap, *, T_start, T_end, want_int, want_sup, int_tail, sup_tail, T_p):
    """Termination rule of spec section 5.1 items 1-6 for one pass (DERIVED-AUTHOR; the values are valid upper
    enclosures on ANY subdivision; the rule controls tightness and cost only).

    Per horizon T: graded initial grid (item 2; cap checked before it is evaluated); phase 1 (item 3, integral passes
    only): while I_low = sum of clipped cell lower values <= 0, bisect every cell; phase 2 (item 4): bisect a cell
    while NOT (sup upper <= (1 + 1e-6) x largest certified lower value of the sup so far) [sup passes] or NOT
    ((upper - lower) of its integral <= 1e-6 (h/T) I_low) [integral passes] (accepting form: a NaN bisects). Every
    batch (initial grid, each level of phases 1 and 2, every doubled-horizon grid) is checked against the cap before
    it is evaluated (batch rule). Horizon (item 5): accepted when integral tail <= 1e-9 I_low and sup tail <= the
    largest certified lower value of the sup; otherwise T is doubled (G/beta: min(2T, T_p); at T = T_p no tail) and
    the computation is repeated; I_low after a doubling = max(previous, new end-of-phase-1 value) (flag F-18).
    Returns a _PassRecord with the raw (non-inflated) certified upper values."""
    used = 0
    doublings = 0
    T = T_start
    I_low_prev = None
    fmax = 0.0                      # f >= 0, so 0 is a certified lower value of the sup
    while True:
        at_end = T_end is not None and T >= T_end
        itail = 0.0 if at_end else int_tail(T)
        stail = 0.0 if at_end else sup_tail(T)

        def refuse(phase, evaluations, unresolved, bracket, sup_bracket, note=""):
            return _resource_refusal(core, pass_id, T_p, evaluations=evaluations, cap=cap, phase=phase,
                                     horizon_s=T, doublings=doublings, unresolved_cells=unresolved,
                                     bracket=bracket, sup_bracket=sup_bracket, note=note)

        # initial grid (item 2), checked against the cap before any evaluation (item 6)
        limit = rule.max_cells(cap - used)
        nodes, n0, why = _graded_grid(T, rule.p, rule.weights, limit)
        if nodes is None:
            raise refuse("initial grid", used, n0, (0.0, math.inf), None, note=f"; initial grid: {n0} cells, {why}")
        nev = rule.initial_cost(n0)
        cs, fnodes = rule.start(nodes)
        fmax = max(fmax, fnodes, _finite_max(cs.slo))
        # phase 1 (item 3)
        ph1 = 0
        I_low = None
        thr = None
        if want_int:
            s_lo = math.fsum(cs.I_lo)
            while not s_lo > 0.0:
                nb = cs.size
                cost = rule.bisect_cost(nb)
                if used + nev + cost > cap:
                    raise refuse("phase 1", used + nev, nb, (s_lo, math.fsum(cs.I_up) + itail),
                                 (fmax, max(_any_max(cs.sv), stail)) if want_sup else None)
                cs, fnew = rule.refine(cs, np.ones(nb, dtype=bool))
                nev += cost
                ph1 += 1
                fmax = max(fmax, fnew, _finite_max(cs.slo))
                s_lo = math.fsum(cs.I_lo)
            I_low = s_lo if I_low_prev is None else max(I_low_prev, s_lo)
            thr = _ENC_REL * I_low / T
        # phase 2 (item 4)
        acc_up = []
        acc_lo = []
        S_up = -math.inf
        ph2 = 0
        while True:
            good = np.ones(cs.size, dtype=bool)
            if want_sup:
                good &= cs.sv <= (1.0 + _ENC_REL) * fmax
            if want_int:
                good &= (cs.I_up - cs.I_lo) <= thr * cs.h
            if bool(good.any()):
                acc_up.append(math.fsum(cs.I_up[good]))
                acc_lo.append(math.fsum(cs.I_lo[good]))
                S_up = max(S_up, _any_max(cs.sv[good]))
            bad = ~good
            nb = int(bad.sum())
            if nb == 0:
                break
            cost = rule.bisect_cost(nb)
            if used + nev + cost > cap:
                raise refuse("phase 2", used + nev, nb,
                             (math.fsum(acc_lo) + math.fsum(cs.I_lo[bad]),
                              math.fsum(acc_up) + math.fsum(cs.I_up[bad]) + itail),
                             (fmax, max(S_up, _any_max(cs.sv[bad]), stail)) if want_sup else None)
            cs, fnew = rule.refine(cs, bad)
            nev += cost
            ph2 += 1
            fmax = max(fmax, fnew, _finite_max(cs.slo))
        used += nev
        # horizon (item 5), accepting form
        accepted = True
        if not at_end:
            if want_int and not (itail <= _ENC_TAIL_REL * I_low):
                accepted = False
            if want_sup and not (stail <= fmax):
                accepted = False
        if accepted:
            break
        I_low_prev = I_low
        T = 2.0 * T if T_end is None else min(2.0 * T, T_end)
        doublings += 1
    raw = {}
    if want_int:
        raw["integral"] = math.fsum(acc_up) + itail
    if want_sup:
        raw["sup"] = max(S_up, stail)
    for v in raw.values():
        if not (math.isfinite(v) and v > 0.0):
            raise _plain(f"the {_PASS_QUANTITY[pass_id]} pass of spec section 5.1 produced a non-finite or "
                         f"non-positive upper value ({v!r}); refused (fail closed)")
    return raw, dict(evaluations=used, interval_s=T, horizon_start_s=T_start, doublings=doublings,
                     initial_cells=n0, phase1_levels=ph1, phase2_levels=ph2, I_low=I_low,
                     sup_lower=fmax if want_sup else None)


def _pass_hsp(core, cap, T_p):
    """h_sp pass (h1_upper, hsup_upper): g = h_sp = Re sum r_k e^{p_k s}; K = (sum |r_k|/|sigma_k|)/|sum r_k/p_k|;
    integral tail Theta_bar(T); sup tail K_h e^{sigma T}."""
    p, r = core.poles, core.residues
    sk = p.real
    lam0 = abs(complex(np.sum(r / p)))                       # |H(0) - D| = |int_0^inf h_sp| > 0
    K = float(np.sum(np.abs(r) / np.abs(sk))) / lam0 if lam0 > 0.0 else math.inf
    T0 = _horizon_T0(K, core.sigma, "h_sp")
    ar = np.abs(r)
    asig = np.abs(sk)
    int_tail = lambda T: math.fsum(ar * np.exp(sk * T) / asig)
    sup_tail = lambda T: core.K_h * math.exp(core.sigma * T)
    raw, info = _run_pass(core, _PASS_HSP, _ScalarRule(r, p), cap, T_start=T0, T_end=None, want_int=True,
                          want_sup=True, int_tail=int_tail, sup_tail=sup_tail, T_p=None)
    return {"h1_upper": raw["integral"], "hsup_upper": raw["sup"]}, info


def _pass_dhsp(core, cap, T_p):
    """h_sp' pass (dh1_upper): g = h_sp' = Re sum r_k p_k e^{p_k s}; K = (sum |r_k p_k|/|sigma_k|)/(max |p_k|
    |sum r_k/p_k|); integral tail sum |r_k p_k| e^{sigma_k T}/|sigma_k|."""
    p, r = core.poles, core.residues
    sk = p.real
    c = r * p
    lam0 = abs(complex(np.sum(r / p)))
    pmax = float(np.max(np.abs(p)))
    K = float(np.sum(np.abs(c) / np.abs(sk))) / (pmax * lam0) if lam0 > 0.0 else math.inf
    T0 = _horizon_T0(K, core.sigma, "h_sp'")
    ac = np.abs(c)
    asig = np.abs(sk)
    int_tail = lambda T: math.fsum(ac * np.exp(sk * T) / asig)
    raw, info = _run_pass(core, _PASS_DHSP, _ScalarRule(c, p), cap, T_start=T0, T_end=None, want_int=True,
                          want_sup=False, int_tail=int_tail, sup_tail=lambda T: 0.0, T_p=None)
    return {"dh1_upper": raw["integral"]}, info


def _pass_easb(core, cap, T_p):
    """e^{As}B pass (G, beta) for one period T_p > 0 (s): g = e^{As}B = sum uB_k e^{lam_k s};
    K = (sum ||u_k||/|sigma_k|)/||A^{-1}B||; interval [0, min(T_p, T)], start min(T_p, T0); integral tail
    sum ||u_k|| (e^{sigma_k T} - e^{sigma_k T_p})/|sigma_k|, sup tail sum ||u_k|| e^{sigma_k T}; no tail at T = T_p."""
    vm = core.vector()
    lam = vm.lam
    sk = lam.real
    sig = float(np.max(sk))
    un = vm.un_B
    K = float(np.sum(un / np.abs(sk))) / vm.ainvb_norm if vm.ainvb_norm > 0.0 else math.inf
    T0 = _horizon_T0(K, sig, "e^{As}B")
    asig = np.abs(sk)
    int_tail = lambda T: math.fsum(un * (np.exp(sk * T) - np.exp(sk * T_p)) / asig)
    sup_tail = lambda T: math.fsum(un * np.exp(sk * T))
    raw, info = _run_pass(core, _PASS_EASB, _VectorRule(vm.U_B, lam, True), cap, T_start=min(T_p, T0), T_end=T_p,
                          want_int=True, want_sup=True, int_tail=int_tail, sup_tail=sup_tail, T_p=T_p)
    return {"G": raw["integral"], "beta": raw["sup"]}, info


def _pass_gamma(core, cap, T_p):
    """gamma pass: g = e^{A^T t} C^T = sum uC_k e^{lam_k t} (||g(t)|| = ||C e^{At}||_2), sup only (no phase 1);
    K = sum ||u_k|| / ||C||_2; sup tail sum ||u_k|| e^{sigma_k T}."""
    vm = core.vector()
    lam = vm.lam
    sk = lam.real
    sig = float(np.max(sk))
    un = vm.un_C
    K = float(np.sum(un)) / vm.c_norm if vm.c_norm > 0.0 else math.inf
    T0 = _horizon_T0(K, sig, "gamma")
    sup_tail = lambda T: math.fsum(un * np.exp(sk * T))
    raw, info = _run_pass(core, _PASS_GAMMA, _VectorRule(vm.U_C, lam, False), cap, T_start=T0, T_end=None,
                          want_int=False, want_sup=True, int_tail=lambda T: 0.0, sup_tail=sup_tail, T_p=None)
    return {"gamma": raw["sup"]}, info


_PASS_RUNNERS = MappingProxyType({_PASS_HSP: _pass_hsp, _PASS_DHSP: _pass_dhsp, _PASS_EASB: _pass_easb,
                                  _PASS_GAMMA: _pass_gamma})

# The single enclosure cache of spec section 5.1 item 6. Key: (design key, pass id, T_p bits or None, cap read at the
# call). A refused pass raises before anything is stored. Values: _PassRecord.
_ENC_CACHE = {}


def _pass_record(core, pass_id, T_p=None):
    """The _PassRecord of a pass, from the cache or computed now. The cap is read from the module attribute
    ENCLOSURE_MAX_EVALUATIONS at this call (a global lookup; never a default argument) and is part of the key, so a
    value computed under one cap is never returned under another."""
    cap = ENCLOSURE_MAX_EVALUATIONS
    if pass_id == _PASS_EASB:
        if not (type(T_p) is float and math.isfinite(T_p) and T_p > 0.0):
            raise _plain("internal: the e^{As}B pass needs a normalized period T_p > 0")
    elif T_p is not None:
        raise _plain("internal: only the e^{As}B pass takes a period")
    key = (core.key, pass_id, _float_bits(T_p), cap)
    rec = _ENC_CACHE.get(key)
    if rec is None:
        raw, info = _PASS_RUNNERS[pass_id](core, cap, T_p)
        rec = _PassRecord(pass_id=pass_id, raw_upper=MappingProxyType(raw), T_p=T_p, cap=cap, **info)
        if len(_ENC_CACHE) >= _CACHE_MAX:
            _ENC_CACHE.pop(next(iter(_ENC_CACHE)))
        _ENC_CACHE[key] = rec
    return rec


def _certified(core, name, T_p=None):
    """THE accessor of the six certified quantities of spec section 5.1 (CR-E1, CR-E2): `name` in "h1_upper",
    "hsup_upper", "dh1_upper", "G", "beta" (with T_p, s), "gamma". Returns the certified upper value of its pass
    multiplied by (1 + 1e-9) (`_up`). Every reporting path (modes, period_enclosures, FilteredIF fields,
    periodic_details, refusal details) and every consumer (bound terms, masks, acceptance comparisons) obtains the
    number through this function and from nowhere else."""
    pass_id = _CERTIFIED_SOURCE[name]
    rec = _pass_record(core, pass_id, T_p)
    return _up(rec.raw_upper[name])


def _enclosure_passes(core, *, hsp=False, dhsp=False, gb_T_p=None, gamma=False):
    """Runs the passes a call needs, in the fixed order of spec section 5.1 item 6 (h_sp, h_sp', e^{As}B for gb_T_p,
    gamma); the first pass over the cap raises and the later passes are not started. Returns the read-only mapping
    {pass key: evaluation count} for `enclosure_evaluations` (the count stored with the pass record, also when the
    record comes from the cache; flag F-16)."""
    out = {}
    if hsp:
        out[_PASS_QUANTITY[_PASS_HSP]] = _pass_record(core, _PASS_HSP).evaluations
    if dhsp:
        out[_PASS_QUANTITY[_PASS_DHSP]] = _pass_record(core, _PASS_DHSP).evaluations
    if gb_T_p is not None:
        out[_PASS_QUANTITY[_PASS_EASB]] = _pass_record(core, _PASS_EASB, gb_T_p).evaluations
    if gamma:
        out[_PASS_QUANTITY[_PASS_GAMMA]] = _pass_record(core, _PASS_GAMMA).evaluations
    return MappingProxyType(out)


# ------------------------------------------- partial-integral enclosures of Theorem U-C (run-1 correction, flag F-PI)
# Theorem U-C (spec section 5.4, history REST) contains int_0^{t - t0} |h_sp'| and int_0^{t - t0} |h_sp|. Section 5.1
# certifies only the full norms, so these two partial integrals get their own upper enclosures, built from the same
# revision-6 Hermite cell bounds of section 5.1 (DERIVED-AUTHOR, flagged decision F-PI of the implementation record;
# NOT section 5.1 certified enclosures: ENCLOSURE_STATUS, F_PI_STATUS_NOTE, code review R6.2aC-01; one producer,
# `_partial_l1_upper`, and one (1 + 1e-9) through `_up`). Researcher decision 2026-11-25 (option B, F-8): kept only as
# a private NOT certified diagnostic; no bound field, no refusal and no public entry point consumes it.
_PARTIAL_L1_REL = 1.0e-7     # cell acceptance: (upper - lower) of the cell integral <= 1e-7 x its certified lower value
_PARTIAL_SOURCE = MappingProxyType({"I0_upper": (_PASS_HSP, "h1_upper"), "I1_upper": (_PASS_DHSP, "dh1_upper")})
_PARTIAL_QUANTITY = MappingProxyType({"I0_upper": "int_0^tau |h_sp| (partial, Theorem U-C)",
                                      "I1_upper": "int_0^tau |h_sp'| (partial, Theorem U-C)"})
# Cache of the accepted cells. Key: (design key, quantity name, cap read at the call). A refused build raises before
# anything is stored. Values: _PartialCells.
_PARTIAL_CACHE = {}


@dataclass(frozen=True)
class _PartialCells:
    """Accepted cells of a partial-integral enclosure on [0, T] (T = accepted horizon of the full-norm pass of the
    same integrand). a, h: left ends and widths (sorted, tiling [0, T]); g0, d0, g1, d1: g and g' at the cell ends;
    M4: sum_k |c_k||p_k|^4 e^{sigma_k a} >= sup_cell |g''''|; rnd: floating-point allowance of the cell (the
    evaluated end values, `_partial_cells`); prefix: prefix[j] = sum_{i < j} (certified cell upper value + rnd of cell
    i), NOT inflated (read only by `_partial_l1_upper`, which applies `_up`). Private."""
    name: str
    T: float
    a: np.ndarray
    h: np.ndarray
    g0: np.ndarray
    d0: np.ndarray
    g1: np.ndarray
    d1: np.ndarray
    M4: np.ndarray
    rnd: np.ndarray
    prefix: np.ndarray
    evaluations: int
    levels: int
    cap: object


def _hermite_partial_upper(h, g0, d0, g1, d1, M4, x):
    """Certified upper value of int_a^{a + x h} |g| on a sub-interval of the cell [a, a + h], 0 <= x <= 1 (arrays).
    Same cubic Hermite interpolant H of `_hermite_cell_bounds` (spec section 5.1, revision 6): int_0^x |H| is
    computed exactly on the monotone pieces between the real roots of H' in (0, x) (a piece with a sign change is
    bisected 53 times and its bracket adds h (hi - lo) max(|H(lo)|, |H(hi)|)), and the remainder
    |g - H| <= M4 (s - a)^2 (b - s)^2 / 24 integrates to M4 h^5 (x^3/3 - x^4/2 + x^5/5) / 24 (= M4 h^5/720 at x = 1).
    The cell that contains tau is therefore split at tau, never counted whole. x = 0 gives exactly 0."""
    with np.errstate(all="ignore"):
        c0 = g0
        c1 = h * d0
        c2 = 3.0 * (g1 - g0) - h * (2.0 * d0 + d1)
        c3 = 2.0 * (g0 - g1) + h * (d0 + d1)
        qa = 3.0 * c3
        qb = 2.0 * c2
        qc = c1
        disc = qb * qb - 4.0 * qa * qc
        sq = np.sqrt(np.maximum(disc, 0.0))
        q = -0.5 * (qb + np.where(qb >= 0.0, sq, -sq))
        r1 = np.where(qa != 0.0, q / np.where(qa != 0.0, qa, 1.0),
                      np.where(qb != 0.0, -qc / np.where(qb != 0.0, qb, 1.0), np.nan))
        r2 = np.where((qa != 0.0) & (q != 0.0), qc / np.where(q != 0.0, q, 1.0), np.nan)
        r1 = np.where(disc >= 0.0, r1, np.nan)
        r2 = np.where(disc >= 0.0, r2, np.nan)
        r1 = np.where((r1 > 0.0) & (r1 < x), r1, 0.0)
        r2 = np.where((r2 > 0.0) & (r2 < x), r2, 0.0)
        X = np.sort(np.stack([np.zeros_like(h), r1, r2, x], axis=1), axis=1)
        C0, C1, C2, C3 = c0[:, None], c1[:, None], c2[:, None], c3[:, None]
        HX = ((C3 * X + C2) * X + C1) * X + C0
        PX = (((C3 / 4.0 * X + C2 / 3.0) * X + C1 / 2.0) * X + C0) * X
        J_up = np.zeros_like(h)
        for j in range(3):
            xl = X[:, j]
            xr = X[:, j + 1]
            Hl = HX[:, j]
            Hr = HX[:, j + 1]
            sc = (np.sign(Hl) * np.sign(Hr)) < 0.0   # sign test free of underflow in Hl * Hr (F-PI verification G5)
            J_up += np.where(sc, 0.0, np.abs(PX[:, j + 1] - PX[:, j]))
            if bool(sc.any()):
                ii = np.flatnonzero(sc)
                lo = xl[ii].copy()
                hi = xr[ii].copy()
                sl = np.sign(Hl[ii])
                k0, k1, k2, k3 = c0[ii], c1[ii], c2[ii], c3[ii]
                for _ in range(_ENC_ROOT_BISECTIONS):
                    mid = 0.5 * (lo + hi)
                    hm = ((k3 * mid + k2) * mid + k1) * mid + k0
                    same = np.sign(hm) == sl
                    lo = np.where(same, mid, lo)
                    hi = np.where(same, hi, mid)
                Plo = (((k3 / 4.0 * lo + k2 / 3.0) * lo + k1 / 2.0) * lo + k0) * lo
                Phi_ = (((k3 / 4.0 * hi + k2 / 3.0) * hi + k1 / 2.0) * hi + k0) * hi
                Hlo = ((k3 * lo + k2) * lo + k1) * lo + k0
                Hhi = ((k3 * hi + k2) * hi + k1) * hi + k0
                J_up[ii] += (np.abs(Plo - PX[ii, j]) + np.abs(PX[ii, j + 1] - Phi_)
                             + (hi - lo) * np.maximum(np.abs(Hlo), np.abs(Hhi)))
        R = M4 * h ** 5 * (x ** 3 / 3.0 - x ** 4 / 2.0 + x ** 5 / 5.0) / 24.0
        out = h * J_up + R
        out = np.where(x > 0.0, out, 0.0)
    return out


def _partial_refusal(core, name, *, evaluations, cap, phase, T, unresolved, bracket):
    """"enclosure_resource_limit" of a partial-integral cell build (spec section 5.1 item 6 form; `quantity` names
    the partial integral; no sup bracket)."""
    d = {"reason": REASON_ENCLOSURE_RESOURCE_LIMIT, "quantity": _PARTIAL_QUANTITY[name], "design": core.design,
         "evaluations": int(evaluations), "cap": cap, "phase": phase, "horizon_s": float(T), "doublings": 0,
         "unresolved_cells": int(unresolved), "bracket": (float(_down(bracket[0])), float(_up(bracket[1])))}
    msg = (f"enclosure_resource_limit: the {_PARTIAL_QUANTITY[name]} cell build needs more than "
           f"ENCLOSURE_MAX_EVALUATIONS = {cap!r} evaluations ({phase}, {int(evaluations)} evaluations done); this is "
           f"a resource limit, not a statement that the design is invalid; no unconverged enclosure is returned")
    return _refusal(msg, d)


def _partial_cells(core, name):
    """The accepted cells of the partial-integral enclosure `name` ("I0_upper": g = h_sp; "I1_upper": g = h_sp'),
    from the cache or built now (DERIVED-AUTHOR, flag F-PI).

    Interval [0, T], T = the accepted horizon of the full-norm pass of the same integrand (that pass is run, or read
    from the single section 5.1 cache, first). Initial cells: the graded grid of section 5.1 item 2 on [0, T]. Cell
    rule (prefix-relative): a cell is accepted when (upper - lower) of its integral <= 1e-7 x its certified (clipped)
    lower value (accepting form: a NaN or a zero lower value bisects). Every accepted cell then satisfies
    upper <= (1 + 1e-7) x lower <= (1 + 1e-7) x int_cell |g| for its certified Hermite value; the returned partial
    values also carry the floating-point allowance rnd (and, at tiny tau, the coefficient bound of
    `_partial_l1_upper`), so they are NOT within (1 + 1e-7) of the partial integral as tau -> 0: the over-estimate
    is on the safe side and can be very large there (F-PI verification G7; after the tiny-tau correction up to about
    6.8e17x against the modal integrand, Chebyshev-I 10 20 dB LPF, I0, tau = 1e-287: G1 fix verification S-03).
    Evaluations: n0 + 1 for the initial grid and one per
    bisected cell, checked against ENCLOSURE_MAX_EVALUATIONS before each batch (cap read at the call, part of the
    key)."""
    cap = ENCLOSURE_MAX_EVALUATIONS
    key = (core.key, name, cap)
    rec = _PARTIAL_CACHE.get(key)
    if rec is not None:
        return rec
    pass_id, _full = _PARTIAL_SOURCE[name]
    T = float(_pass_record(core, pass_id).interval_s)
    p, r = core.poles, core.residues
    rule = _ScalarRule(r if name == "I0_upper" else r * p, p)
    nodes, n0, why = _graded_grid(T, rule.p, rule.weights, rule.max_cells(cap))
    if nodes is None:
        raise _partial_refusal(core, name, evaluations=0, cap=cap, phase="initial grid", T=T, unresolved=n0,
                               bracket=(0.0, math.inf))
    used = rule.initial_cost(n0)
    cs, _f = rule.start(nodes)
    keep = []
    levels = 0
    while True:
        good = (cs.I_up - cs.I_lo) <= _PARTIAL_L1_REL * cs.I_lo
        good &= cs.I_lo > 0.0
        if bool(good.any()):
            keep.append((cs.a[good], cs.h[good], cs.I_up[good]) + tuple(e[good] for e in cs.ends))
        bad = ~good
        nb = int(bad.sum())
        if nb == 0:
            break
        cost = rule.bisect_cost(nb)
        if used + cost > cap:
            # bracket of int_0^T |g| (F-PI verification G6): (0, raw certified full norm of the same integrand);
            # `_partial_refusal` applies the single (1 + 1e-9) through `_up`
            raise _partial_refusal(core, name, evaluations=used, cap=cap, phase="cell refinement", T=T,
                                   unresolved=nb, bracket=(0.0, float(_pass_record(core, pass_id).raw_upper[_full])))
        cs, _f = rule.refine(cs, bad)
        used += cost
        levels += 1
    a = np.concatenate([k[0] for k in keep])
    order = np.argsort(a, kind="stable")
    cols = [np.concatenate([k[i] for k in keep])[order] for i in range(7)]
    a, h, Iup, g0, d0, g1, d1 = cols
    if not (bool(np.isfinite(Iup).all()) and a[0] == 0.0):
        raise _plain(f"the {_PARTIAL_QUANTITY[name]} cell build produced a non-finite cell or does not start at 0; "
                     f"refused (fail closed)")
    M4 = _modal_sum(a, rule.sk, rule.w4)
    # floating-point allowance of the evaluated end values (DERIVED-AUTHOR scale, flag F-PI): |fl(g) - g| <=
    # (n + 4 + max|p| s) eps_m sum_k |c_k| e^{sigma_k s} and the same for g' with |c_k p_k|; the Hermite basis gives
    # |H(fl) - H(exact)| <= dg + h dd / 3 on the cell (|h00| + |h01| = 1, |h10|, |h11| <= 4/27).
    fac = (core.poles.shape[0] + 4.0 + float(np.max(np.abs(p))) * (a + h)) * EPS_M
    rnd = h * fac * (_modal_sum(a, rule.sk, rule.weights)
                     + h * _modal_sum(a, rule.sk, rule.weights * np.abs(p)) / 3.0)
    prefix = np.concatenate([[0.0], np.cumsum(Iup + rnd)])
    for arr in (a, h, g0, d0, g1, d1, M4, rnd, prefix):
        arr.setflags(write=False)
    rec = _PartialCells(name=name, T=T, a=a, h=h, g0=g0, d0=d0, g1=g1, d1=d1, M4=M4, rnd=rnd, prefix=prefix,
                        evaluations=int(used), levels=levels, cap=cap)
    if len(_PARTIAL_CACHE) >= _CACHE_MAX:
        _PARTIAL_CACHE.pop(next(iter(_PARTIAL_CACHE)))
    _PARTIAL_CACHE[key] = rec
    return rec


# Tiny-tau branch of the partial-integral enclosures (F-PI verification G1, researcher decision 2026-11-24, option 1).
# For 0 < tau < _PARTIAL_TINY_TAU, or wherever the cell value is below _PARTIAL_NORMAL_FLOOR (or not finite), the
# value is the exact-rational upward rounding of tau x K_c, K_c >= sum_k |c_k| (|g(s)| <= sum_k |c_k| e^{sigma_k s}
# <= sum_k |c_k| for s >= 0 when every sigma_k < 0), so int_0^tau |g| <= tau K_c. Every step (|c_k| from the exact
# squares of the stored floats, the sum, the product with tau, the conversion to float) is done in Fraction
# arithmetic with upward rounding only; no floating-point arithmetic, rounding mode or FTZ setting enters the value.
# The selection of positive tau is by bit pattern, so DAZ cannot send a subnormal tau to the tau <= 0 branch (S-01).
# Object (S-02): PROVEN for the modal integrand of the stored float residues and poles (I1: both |r||p| and
# |fl(r p)|); the exact 6.1 rational function / realization is covered only through the 2^-30 policy margin (G8).
# The normal path (tau >= 1e-290 and cell value >= 2^-960) keeps its section 2 (1 + 1e-9) policy status.
_PARTIAL_TINY_TAU = 1.0e-290
_PARTIAL_NORMAL_FLOOR = 2.0 ** -960          # ~1.0e-289: cell values below this are replaced by the tiny-tau value
_PARTIAL_COEF_MARGIN = Fraction(1, 2 ** 30)  # policy margin for the residue representation error (G8; measured
#                                              <= 1.02 eps_m sum|c|, NOT proven); the modal object is enclosed exactly
_PARTIAL_COEF_CACHE = {}


# The conversions below use integer arithmetic on IEEE-754 binary64 bit patterns only: float.as_integer_ratio,
# float(Fraction), math.sqrt and math.nextafter are C floating-point code and read a subnormal as 0 under DAZ
# (G1 fix verification S-01; observed: Fraction(5e-324) == 0 with DAZ set).
_F64_INF_BITS = 0x7FF0000000000000


def _f64_bits(x):
    """The int64 bit pattern of the binary64 value x (a copy of its bytes; no arithmetic)."""
    return int(np.asarray(x, dtype=np.float64).reshape(1).view(np.int64)[0])


def _bits_f64(b):
    """The binary64 value with bit pattern b (a copy; no arithmetic)."""
    return np.array([b], dtype=np.int64).view(np.float64)[0]


def _bits_frac(b):
    """Exact Fraction of a finite binary64 bit pattern b (integer decoding)."""
    neg = b < 0
    b &= 0x7FFFFFFFFFFFFFFF
    e = b >> 52
    m = b & ((1 << 52) - 1)
    if e == 0x7FF:
        raise ValueError("non-finite value")
    v = Fraction(m, 1 << 1074) if e == 0 else Fraction(m | (1 << 52)) * (Fraction(2) ** (e - 1075))
    return -v if neg else v


def _frac_up_bits(q):
    """Bit pattern of the smallest binary64 value >= q (q a Fraction >= 0); +inf bits on overflow. Integers only."""
    if q <= 0:
        return 0
    n, d = q.numerator, q.denominator
    if (n << 1022) < d:                                                            # q < 2^-1022: subnormal range
        M = -(-(n << 1074) // d)                                                   # ceil(q 2^1074) <= 2^52
        return M                                                                   # M = 2^52 is the least normal
    E = n.bit_length() - d.bit_length()                                            # 2^E <= q < 2^(E+1) after fix-up
    if (n << max(0, -E)) < (d << max(0, E)):
        E -= 1
    sh = E - 52                                                                    # M = ceil(q / 2^sh) in [2^52, 2^53]
    M = -(-(n << max(0, -sh)) // (d << max(0, sh)))
    if M == 1 << 53:
        M = 1 << 52
        E += 1
    if E > 1023:
        return _F64_INF_BITS
    return ((E + 1023) << 52) | (M - (1 << 52))


def _frac_sqrt_up(q):
    """A Fraction S >= sqrt(q) (q a Fraction >= 0) with relative excess < 2^-1000: S = ceil(sqrt(n d 4^m)) / (d 2^m),
    integer square root only."""
    if q <= 0:
        return Fraction(0)
    n, d = q.numerator, q.denominator
    m = 1100 + d.bit_length()
    X = n * d << (2 * m)
    s = math.isqrt(X)
    if s * s < X:
        s += 1
    return Fraction(s, d << m)


def _partial_coef_upper(core, name):
    """K_c as an exact Fraction (or None when some sigma_k >= 0, i.e. the e^{sigma_k s} <= 1 premise fails): an
    upper bound of sum_k |c_k| for the integrand of `name` ("I0_upper": c = r; "I1_upper": c = r p), built from
    per-term rational upper bounds u_k >= |c_k| (integer square roots of the exact squares of the stored floats,
    decoded from their bit patterns), summed exactly, times (1 + 2^-30). For "I1_upper"
    each term covers both the exact product |r_k||p_k| and the stored float product |fl(r_k p_k)| used by the
    section 5.1 rule, so the bound holds for either reading of the modal integrand."""
    key = (core.key, name)
    if key in _PARTIAL_COEF_CACHE:
        return _PARTIAL_COEF_CACHE[key]
    p = np.asarray(core.poles)
    r = np.asarray(core.residues)
    K = None
    if bool(np.all(np.isfinite(p))) and bool(np.all(np.isfinite(r))) and bool(np.all(p.real < 0.0)):
        cp = r * p
        if bool(np.all(np.isfinite(cp))):
            def fr(x):
                return _bits_frac(_f64_bits(x))

            tot = Fraction(0)
            for k in range(r.shape[0]):
                q = fr(r[k].real) ** 2 + fr(r[k].imag) ** 2
                if name == "I1_upper":
                    q = max(q * (fr(p[k].real) ** 2 + fr(p[k].imag) ** 2), fr(cp[k].real) ** 2 + fr(cp[k].imag) ** 2)
                tot += _frac_sqrt_up(q)
            K = tot * (1 + _PARTIAL_COEF_MARGIN)
    if len(_PARTIAL_COEF_CACHE) >= _CACHE_MAX:
        _PARTIAL_COEF_CACHE.pop(next(iter(_PARTIAL_COEF_CACHE)))
    _PARTIAL_COEF_CACHE[key] = K
    return K


def _partial_tiny_upper(K, tau_bits, full):
    """min(full, binary64 upward rounding of tau x K) for one tau > 0 given by its bit pattern (full when K is None);
    the comparison with full is exact (rationals), so no floating-point comparison of a subnormal is made."""
    if K is None:
        return full
    q = _bits_frac(int(tau_bits)) * K
    if q >= _bits_frac(_f64_bits(full)):
        return full
    return _bits_f64(_frac_up_bits(q))


def _partial_l1_upper(core, name, tau):
    """THE producer of the two partial-integral enclosures of Theorem U-C (flag F-PI; NOT section 5.1 certified
    enclosures: ENCLOSURE_STATUS, R6.2aC-01; since the F-8 decision of 2026-11-25 a private diagnostic only, consumed
    by no bound field):
    "I0_upper" >= int_0^tau |h_sp| and "I1_upper" >= int_0^tau |h_sp'| at every tau of the array `tau` (s, >= 0).
    Value at tau in (0, T]: (1 + 1e-9) x [sum of the certified upper values of the whole cells left of tau + the
    certified upper value of the partial cell [a, tau] (`_hermite_partial_upper`), each cell with its floating-point
    allowance (x rnd on the partial cell)], capped by the certified full norm
    (h1_upper / dh1_upper via `_certified`; a minimum of upper bounds is an upper bound); tau > T: the certified full
    norm; tau <= 0: exactly 0. The (1 + 1e-9) inflation is applied by `_up` only. Tiny tau (F-PI verification G1):
    at 0 < tau < 1e-290, and wherever the cell value is not finite or below 2^-960, the value is instead
    min(full norm, tau x K_c rounded upward in exact rational arithmetic), K_c >= (1 + 2^-30) sum_k |c_k|
    (`_partial_coef_upper`; the full norm when some sigma_k >= 0); no `_up` there, since the bound is exact-rational
    and `_up` is ineffective (and flush-to-zero sensitive) in the subnormal range."""
    pc = _partial_cells(core, name)
    full = _certified(core, _PARTIAL_SOURCE[name][1])
    tau = np.asarray(tau, dtype=np.float64)
    out = np.full(tau.shape, full, dtype=np.float64)
    # positive / zero-or-negative selected by bit pattern, not by float comparison: with DAZ ("denormals are zero")
    # set, a subnormal tau compares equal to 0 (F-PI G1 fix verification S-01); a NaN keeps the full norm
    bits = tau.view(np.int64)                  # same item size: valid for any shape and strides
    nan = np.isnan(tau)
    positive = (bits > 0) & ~nan
    inside = positive & (tau <= pc.T)
    if bool(inside.any()):
        ti = tau[inside]
        j = np.clip(np.searchsorted(pc.a, ti, side="right") - 1, 0, pc.a.shape[0] - 1)
        with np.errstate(all="ignore"):
            x = np.clip((ti - pc.a[j]) / pc.h[j], 0.0, 1.0)
        part = _hermite_partial_upper(pc.h[j], pc.g0[j], pc.d0[j], pc.g1[j], pc.d1[j], pc.M4[j], x) + x * pc.rnd[j]
        val = _up(pc.prefix[j] + part)
        vin = np.where(np.isfinite(val), np.minimum(val, full), full)
        tiny = (ti < _PARTIAL_TINY_TAU) | ~(val >= _PARTIAL_NORMAL_FLOOR)
        if bool(tiny.any()):
            K = _partial_coef_upper(core, name)
            tb = bits[inside]
            for i in np.flatnonzero(tiny):
                vin[i] = _partial_tiny_upper(K, tb[i], full)
        out[inside] = vin
    out[~positive & ~nan] = 0.0
    return out


def _modal_crosscheck(core):
    """ESTIMATE (no guarantee; spec section 5.1 last paragraph): differences between the modal sums used by the
    passes and `scipy.linalg.expm` at 50 instants t_i = i T0/49 on [0, T0] of the h_sp pass: h_sp (residue form vs
    C expm(At) B, 1/s), e^{As}B (modal vs expm(As) B) and C e^{At} (modal vs C expm(At)). Roundoff of the
    eigendecomposition; reported, never added to a bound field."""
    p, r = core.poles, core.residues
    lam0 = abs(complex(np.sum(r / p)))
    K = float(np.sum(np.abs(r) / np.abs(p.real))) / lam0 if lam0 > 0.0 else math.inf
    T0 = _horizon_T0(K, core.sigma, "h_sp")
    t = np.linspace(0.0, T0, 50)
    vm = core.vector()
    with np.errstate(all="ignore"):
        hs = (_expo(t, p) @ r).real
        Ev = _expo(t, vm.lam)
        gB = (Ev @ vm.U_B).real
        gC = (Ev @ vm.U_C).real
    dh = dB = dC = 0.0
    sB = sC = 0.0
    for i, ti in enumerate(t):
        X = _expm(core.A * ti)
        xb = X @ core.B
        cx = core.C @ X
        dh = max(dh, abs(float(hs[i]) - float(core.C @ xb)))
        dB = max(dB, float(np.linalg.norm(gB[i] - xb)))
        dC = max(dC, float(np.linalg.norm(gC[i] - cx)))
        sB = max(sB, float(np.linalg.norm(xb)))
        sC = max(sC, float(np.linalg.norm(cx)))
    return MappingProxyType({"kind": "estimate", "instants": 50, "horizon_s": float(T0),
                             "h_sp_max_abs_diff_per_s": dh, "h_sp_scale_K_h_per_s": core.K_h,
                             "eAsB_max_abs_diff": dB, "eAsB_max_norm": sB,
                             "CeAt_max_abs_diff": dC, "CeAt_max_norm": sC})


def _tau_mem(core, U_in, eps):
    """Memory horizon of spec section 5.5 (filter-only part): tau_mem(eps) = inf{tau >= 0 : U_in Theta_bar(tau) <=
    eps} (s), kind bound. U_in (V) >= 0, eps (V) > 0. Returns 0 when U_in Theta_bar(0) <= eps (accepting form);
    +inf when U_in is +inf; otherwise the UPPER end of a bisection of the non-increasing closed form run until the
    bracket ends are adjacent floats, so the reported value is never below the infimum in the floating-point
    evaluation of Theta_bar (flag F-9)."""
    if not (U_in >= 0.0 and eps > 0.0):
        raise _plain("internal: tau_mem needs U_in >= 0 and eps > 0")
    if U_in == 0.0:
        return 0.0
    if not math.isfinite(U_in):
        return math.inf
    th = core.theta_bar
    ok = lambda tau: U_in * th(tau) <= eps
    if ok(0.0):
        return 0.0
    lo = 0.0
    hi = 1.0 / abs(core.sigma)
    while not ok(hi):
        lo = hi
        hi = 2.0 * hi
        if not math.isfinite(hi):
            return math.inf
    while True:
        mid = lo + 0.5 * (hi - lo)
        if not (lo < mid < hi):
            break
        if ok(mid):
            hi = mid
        else:
            lo = mid
    return hi


_MODES_VALIDITY_NOTE = (
    "SYNTHETIC. h1_upper, dh1_upper and hsup_upper are certified upper enclosures of the section 5.1 passes (cell "
    "bounds with their remainder terms, tails at the accepted horizon), each multiplied by (1 + 1e-9); floating-point "
    "evaluation error of the enclosure formulas themselves is not enclosed (no interval arithmetic). residues, poles, "
    "D, sigma, K_h and theta_bar are closed forms of the 6.1 design. modal_crosscheck is an ESTIMATE (modal sums vs "
    "expm), never a bound.")


# =========================================================== layer 3: method P and its bounds (spec sections 5.2, 5.3)
# Kinds of the non-FOH parts (spec section 6 `parts`): "hold" and "zero" by the table of section 5.2 (a guard sliver,
# a part between two guards and a part without a valid end are all "zero"); "undefined" for a reconstruction interval
# under `declared_bound` (section 5.7 (4); used from layer 4 on).
_PART_HOLD = "hold"
_PART_ZERO = "zero"
_PART_UNDEFINED = "undefined"

# Cell categories (private). REGULAR: FOH cell (spec section 5.2: both end samples valid and no guard meets it; flag
# F-3 / review R6.2aP8-06: and no interval-level zero part meets it). HOLD: special cell with at least one hold part.
# ZERO: special cell whose parts are all zero parts. FILL: cell wholly inside an interval-level zero part (zero_intervals
# of propagate_samples, policy "gap" of propagate): zero input as a whole (section 5.2 "gap" item 1). UNDEFINED: cell
# of a reconstruction interval (section 5.7 (2); layer 4).
_CELL_REGULAR = 0
_CELL_HOLD = 1
_CELL_ZERO = 2
_CELL_FILL = 3
_CELL_UNDEFINED = 4

# Sample classes (spec section 2 `sample_class`, section 4.2, section 5.7 (5)).
_CLASS_VALID = 0
_CLASS_UNCERTAIN = 1
_CLASS_UNDEFINED = 2

# Spec section 5.3: roundoff estimate factor 10^3 eps_m (an ESTIMATE, never a bound).
_ROUNDOFF_FACTOR = 1.0e3


def _no_usable(message):
    """ValueError "no_usable_instant" (spec section 8 (3b), (3e); section 5.3 "no unmasked instant"). The details
    carry only the reason key (further keys are not fixed by the spec)."""
    return _refusal(f"no usable instant: {message}", {"reason": REASON_NO_USABLE_INSTANT})


def _delta_b(b, scale):
    """Guard half-width delta_b = 16 eps_m max(|b|, scale) + 4 ulp(b) (s), evaluated as ONE floating-point sum (spec
    section 6, revision 6 R6.2aP5-03): 16 eps_m max(...) and 4 ulp(b) are exact power-of-two scalings, the sum is the
    only rounding. scale = record span t_{N-1} - t_0 (`propagate_samples`) or T_rep (`propagate`, section 5.2)."""
    return 16.0 * EPS_M * max(abs(b), scale) + 4.0 * math.ulp(b)


class _VanLoanCache:
    """Exact cell updates of spec section 5.2 (Van Loan), one `scipy.linalg.expm` per distinct float width w > 0:
    expm([[A w, B w, 0], [0, 0, 1], [0, 0, 0]]) = [[Phi, Gamma0, Gamma1], [0, 1, 1], [0, 0, 1]], Phi = e^{A w},
    Gamma0 = int_0^w e^{A(w-s)} B ds, Gamma1 = int_0^w e^{A(w-s)} B (s/w) ds. (A, B) is the 6.1 realization used
    unchanged. `calls` counts the expm evaluations of the call (T-42: <= distinct steps + special parts). Private."""
    __slots__ = ("A", "B", "n", "_cache", "calls")

    def __init__(self, A, B):
        self.A = A
        self.B = B
        self.n = int(A.shape[0])
        self._cache = {}
        self.calls = 0

    def get(self, w):
        """(Phi, Gamma0, Gamma1) for the float width w (s), read-only float64 arrays."""
        key = struct.pack("<d", w)
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        if not (math.isfinite(w) and w > 0.0):
            raise _plain(f"internal: method P needs a finite positive width, got {w!r}")
        n = self.n
        M = np.zeros((n + 2, n + 2))
        M[:n, :n] = self.A * w
        M[:n, n] = self.B * w
        M[n, n + 1] = 1.0
        E = _expm(M)                       # module-global lookup at call time (expm counting / monkeypatching)
        self.calls += 1
        Phi = _ro_copy(np.array(E[:n, :n], dtype=np.float64))
        G0 = _ro_copy(np.array(E[:n, n], dtype=np.float64))
        G1 = _ro_copy(np.array(E[:n, n + 1], dtype=np.float64))
        if not (bool(np.isfinite(Phi).all()) and bool(np.isfinite(G0).all()) and bool(np.isfinite(G1).all())):
            raise _plain(f"the Van Loan matrix exponential of width {w!r} s is not finite (spec section 5.2)")
        hit = (Phi, G0, G1)
        self._cache[key] = hit
        return hit


@dataclass(frozen=True)
class _ZeroInterval:
    """One interval-level zero-input part (spec section 5.2 "gap" items 1-4, section 6 `zero_intervals`, section 5.7
    (4) `declared_bound`). [g1, g2] (s) with g1 < g2 inside the record; dev (V) = U_in (zero interval, policy "gap") or
    dev_G (reconstruction interval); D_p = dev (g2 - g1) (V s); kind "zero" or "undefined"; ends_are_boundaries: True
    for a zero interval (its ends join the boundary list, section 6), False for a reconstruction interval (its ends
    are sampling instants, section 5.7 (2)); cell_category of the cells wholly inside. open_lo / open_hi (policy
    "gap" only, run-1 correction of flag F-L7-7): the merged transition interval was cut by the record start / end,
    i.e. its unclipped end lies strictly outside the record; then t0 = g1 (open_lo) or t_{N-1} = g2 (open_hi) is
    strictly inside the unclipped interval: gap_masked when valid, and an open_hi interval releases no memory and
    keeps the interior formula of section 5.3 at t_{N-1}. Zero intervals and reconstruction intervals keep both
    False (strict-inside rule of section 2). D_p always uses the clipped g1, g2. Private."""
    g1: float
    g2: float
    dev: float
    kind: str
    ends_are_boundaries: bool
    cell_category: int
    open_lo: bool = False
    open_hi: bool = False


@dataclass(frozen=True)
class _Guard:
    """Guard of one boundary b: delta_b and the float edges lo = fl(b - delta_b), hi = fl(b + delta_b). Private."""
    b: float
    delta: float
    lo: float
    hi: float


def _guards(boundaries, intervals, scale):
    """The guards of the boundary list: the declared / predicted boundaries plus the ends of the intervals whose
    ends are boundaries (spec section 6 `zero_intervals`). One guard per distinct boundary value (a boundary declared
    twice has one guard, T-05 S8). Sorted by b."""
    blist = list(boundaries)
    for iv in intervals:
        if iv.ends_are_boundaries:
            blist.append(iv.g1)
            blist.append(iv.g2)
    out = []
    for b in sorted(set(blist)):
        d = _delta_b(b, scale)
        out.append(_Guard(b, d, b - d, b + d))
    return tuple(out)


def _check_precondition(t, valid, guards):
    """Precondition of spec section 5.2 (R6.2aP-05), section 8 (3d): a VALID sample closer than delta_b to a boundary
    (strictly inside the open guard (fl(b - delta_b), fl(b + delta_b))) is refused: ValueError without a reason key
    naming the instant and the boundary. Non-valid samples there are allowed (their value is ignored)."""
    for g in guards:
        i0 = int(np.searchsorted(t, g.lo, side="right"))
        i1 = int(np.searchsorted(t, g.hi, side="left"))
        if i1 > i0:
            hit = np.flatnonzero(valid[i0:i1])
            if hit.size:
                k = i0 + int(hit[0])
                raise _plain(f"precondition of spec section 5.2: the valid sample t_s[{k}] = {float(t[k])!r} s lies "
                             f"closer than delta_b = {g.delta!r} s to the boundary {g.b!r} s; the side of the boundary "
                             f"to which it belongs cannot be decided (flag it uncertain, or move the boundary strictly "
                             f"inside a cell)")


def _merge_guards(guards, t0, t_last):
    """Partition rule (ii) of spec section 5.2: guards that overlap or touch are merged into their union (for the
    partition only), then each union is clipped to the record [t0, t_last]; unions of zero length after clipping are
    dropped (rule (iii)). Returns a tuple of (L, H) float pairs in increasing order."""
    merged = []
    for g in sorted(guards, key=lambda q: (q.lo, q.hi)):
        if merged and g.lo <= merged[-1][1]:
            if g.hi > merged[-1][1]:
                merged[-1][1] = g.hi
        else:
            merged.append([g.lo, g.hi])
    out = []
    for L, H in merged:
        Lc = L if L > t0 else t0
        Hc = H if H < t_last else t_last
        if Hc > Lc:
            out.append((Lc, Hc))
    return tuple(out)


def _cells_meeting(t, L, H):
    """Cells [t_k, t_{k+1}] whose intersection with [L, H] (L < H) has positive length: k in range(k0, k1)
    (t_k < H and t_{k+1} > L; spec section 5.2 rule (i))."""
    k0 = max(int(np.searchsorted(t, L, side="right")) - 1, 0)
    k1 = min(int(np.searchsorted(t, H, side="left")), t.shape[0] - 1)
    return k0, k1


def _part_record(g1, g2, kind, dev, D):
    """One `parts` entry (spec section 6; container flag F-7): read-only mapping with exactly the keys "g1", "g2" (s),
    "kind", "dev_p" (V), "D_p" (V s)."""
    return MappingProxyType({"g1": g1, "g2": g2, "kind": kind, "dev_p": dev, "D_p": D})


def _hold_dev(w, U_in, U_prime):
    """Hold part of width w (s): dev_p = min(U' w, 2 U_in) (V), D_p = min(U' w^2 / 2, 2 U_in w) (V s) (spec section
    5.2 table; Lipschitz on the smooth side and the trivial bound 2 U_in)."""
    return min(U_prime * w, 2.0 * U_in), min(U_prime * w * w / 2.0, 2.0 * U_in * w)


def _zero_dev(w, U_in):
    """Zero part of width w (s): dev_p = U_in (V), D_p = U_in w (V s) (spec section 5.2 table)."""
    return U_in, U_in * w


def _cell_pieces(a, b, gpieces, fpieces):
    """Elementary pieces of a special cell [a, b]: the endpoints of the cell, of the merged guards clipped to it
    (gpieces) and of the interval-level zero parts clipped to it (fpieces) cut the cell; each elementary interval is
    labelled "fill" (inside an interval-level part), "guard" (inside a merged guard and not in an interval-level
    part) or "free"; consecutive intervals with one label are joined. Ends are the floats a, b, L, H, g1, g2 shared
    bitwise between neighbours (T-05 contiguity clause). Returns a list of (x0, x1, label)."""
    pts = {a, b}
    for x0, x1 in gpieces:
        pts.add(x0)
        pts.add(x1)
    for x0, x1 in fpieces:
        pts.add(x0)
        pts.add(x1)
    pts = sorted(pts)
    out = []
    for x0, x1 in zip(pts[:-1], pts[1:]):
        if any(F0 <= x0 and x1 <= F1 for F0, F1 in fpieces):
            lab = "fill"
        elif any(G0 <= x0 and x1 <= G1 for G0, G1 in gpieces):
            lab = "guard"
        else:
            lab = "free"
        if out and out[-1][2] == lab:
            out[-1] = (out[-1][0], x1, lab)
        else:
            out.append((x0, x1, lab))
    return out


@dataclass(frozen=True)
class _Partition:
    """The partition of spec section 5.2 for one record. Private.

    category: (N-1,) int8 cell categories (_CELL_*); segments: {cell k: tuple of (x0, x1, source)} for the special
    cells in time order, source = index of the valid end sample of a hold part, or -1 for zero input (zero parts and
    the cell's share of an interval-level part); parts: the non-FOH parts (read-only mappings, F-7) in time order,
    interval-level parts included; guards: the guards of the boundary list; merged: the merged, clipped guard
    unions."""
    category: np.ndarray
    segments: MappingProxyType
    parts: tuple
    guards: tuple
    merged: tuple


def _build_partition(t, valid, guards, intervals, U_in, U_prime):
    """Partition rule (i)-(iii) and the part table of spec section 5.2 (revision 6, R6.2aP5-03), with the "gap" rule
    for interval-level zero parts (items 1-2) and flag F-3 (review R6.2aP8-06: cells meeting an interval-level part
    are not regular; cells wholly inside it get zero input as a whole and form no part of the table).

    A cell is regular if both end samples are valid, no merged guard meets it and no interval-level part meets it.
    Every other cell outside the interval-level parts is special and is cut by `_cell_pieces`:
    * "guard" piece -> zero part (guard sliver; a merged union clipped to the cell, minus the interval-level parts);
    * "free" piece touching a valid end sample -> hold part from that sample (one-sided hold; a free piece that is the
      whole cell takes the valid end; both ends valid with no guard is a regular cell);
    * any other "free" piece (between two guards, or not adjacent to a valid end) -> zero part;
    * "fill" piece -> zero input, covered by the interval-level part (not listed separately).
    Returns a _Partition."""
    N = int(t.shape[0])
    t0 = float(t[0])
    t_last = float(t[-1])
    merged = _merge_guards(guards, t0, t_last)
    cat = np.full(N - 1, _CELL_REGULAR, dtype=np.int8)
    special = ~(valid[:-1] & valid[1:])
    gcells = {}
    for L, H in merged:
        k0, k1 = _cells_meeting(t, L, H)
        for k in range(k0, k1):
            gcells.setdefault(k, []).append((L, H))
    fcells = {}
    wholly = np.zeros(N - 1, dtype=bool)
    # pass 1 (layer 4): every cell wholly inside ANY interval-level part, before any partial cell is registered, so
    # that a cell wholly inside a reconstruction interval is never re-partitioned because another interval (a zero
    # interval listed earlier) ends inside it; the category of the LAST interval listed wins (reconstruction
    # intervals are passed last, so their cells count as "undefined", spec section 6 `cell_counts`)
    for iv in intervals:
        w0 = int(np.searchsorted(t, iv.g1, side="left"))            # first k with t_k >= g1
        w1 = int(np.searchsorted(t, iv.g2, side="right")) - 1       # last k with t_k <= g2
        if w1 > w0:
            cat[w0:w1] = iv.cell_category                           # cells k with g1 <= t_k, t_{k+1} <= g2
            wholly[w0:w1] = True
    # pass 2: cells that an interval-level part meets only partly (its end lies strictly inside the cell)
    for iv in intervals:
        k0, k1 = _cells_meeting(t, iv.g1, iv.g2)
        for k in (k0, k1 - 1):
            if k0 <= k < k1 and not wholly[k]:
                lst = fcells.setdefault(k, [])
                piece = (iv.g1, iv.g2)
                if piece not in lst:
                    lst.append(piece)
    cand = set(np.flatnonzero(special & ~wholly).tolist())
    cand.update(k for k in gcells if not wholly[k])
    cand.update(k for k in fcells if not wholly[k])
    segments = {}
    parts = []                      # (g1, g2, order, record)
    for k in sorted(cand):
        a = float(t[k])
        b = float(t[k + 1])
        va = bool(valid[k])
        vb = bool(valid[k + 1])
        gp = [(L if L > a else a, H if H < b else b) for L, H in gcells.get(k, ())]
        fp = [(g1 if g1 > a else a, g2 if g2 < b else b) for g1, g2 in fcells.get(k, ())]
        pieces = _cell_pieces(a, b, gp, fp)
        segs = []
        has_hold = False
        for x0, x1, lab in pieces:
            w = x1 - x0
            if lab == "fill":
                segs.append((x0, x1, -1))
                continue
            if lab == "guard":
                src = -1
            else:
                ta = x0 == a
                tb = x1 == b
                if ta and tb:
                    if va and vb:
                        raise _plain("internal: a cell with two valid ends and no guard is regular")
                    src = k if va else (k + 1 if vb else -1)
                elif ta and va:
                    src = k
                elif tb and vb:
                    src = k + 1
                else:
                    src = -1
            if src >= 0:
                has_hold = True
                dev, D = _hold_dev(w, U_in, U_prime)
                parts.append((x0, x1, 0, _part_record(x0, x1, _PART_HOLD, dev, D)))
            else:
                dev, D = _zero_dev(w, U_in)
                parts.append((x0, x1, 0, _part_record(x0, x1, _PART_ZERO, dev, D)))
            segs.append((x0, x1, src))
        cat[k] = _CELL_HOLD if has_hold else _CELL_ZERO
        segments[k] = tuple(segs)
    for iv in intervals:
        parts.append((iv.g1, iv.g2, 1, _part_record(iv.g1, iv.g2, iv.kind, iv.dev, iv.dev * (iv.g2 - iv.g1))))
    parts.sort(key=lambda q: (q[0], q[1], q[2]))
    return _Partition(category=cat, segments=MappingProxyType(segments), parts=tuple(q[3] for q in parts),
                      guards=tuple(guards), merged=merged)


@dataclass(frozen=True)
class _PResult:
    """States of method P at every sampling instant (spec section 5.2). X: (N, n) float64, x_k = state at t_k reached
    with the reconstructed input u~ from x_0 (6.1 state coordinates); expm_calls: number of matrix exponentials of
    the call; distinct_widths: number of distinct widths. Private."""
    X: np.ndarray
    expm_calls: int
    distinct_widths: int


@dataclass(frozen=True)
class _AffineMaps:
    """The cell maps of method P for one record: cell k is x <- Ms[midx[k]] x + c[k] (spec section 5.2). Built once
    (`_affine_maps`), applied by `_recurse` from any initial state (REST, EXPLICIT, PERIODIC: the PERIODIC start
    needs the state reached from rest at t_{k_p} before the run from x*, layer 5). Private."""
    Ms: tuple
    midx: tuple
    c: np.ndarray
    n: int
    expm_calls: int
    distinct_widths: int


def _affine_maps(core, t, u, part):
    """Method P of spec section 5.2 (deterministic, exact for the reconstructed input u~ in exact arithmetic):
    * regular cell [t_k, t_{k+1}], Delta_k = t_{k+1} - t_k: x_{k+1} = Phi x_k + Gamma0 u_k + Gamma1 (u_{k+1} - u_k)
      (FOH, linear interpolant);
    * special cell: its segments in time order, a hold part with the constant value of its valid end sample
      (x <- Phi(w) x + Gamma0(w) u_src), a zero part / interval share with zero input (x <- Phi(w) x); consecutive
      zero-input segments are joined into one width (same input, one exponential);
    * a cell wholly inside an interval-level part (FILL / UNDEFINED): x <- Phi(Delta_k) x.
    No value is interpolated across a boundary or a non-valid sample: non-valid samples are never read. One expm per
    distinct float width (`_VanLoanCache`). Every cell update is the affine map x <- M_k x + c_k. Returns the
    _AffineMaps (the maps only; `_recurse` applies them)."""
    N = int(t.shape[0])
    n = core.n
    vl = _VanLoanCache(core.A, core.B)
    dt = t[1:] - t[:-1]
    cat = part.category
    Ms = []
    midx = np.empty(N - 1, dtype=np.int64)
    c = np.zeros((N - 1, n))
    # regular and wholly-inside cells, grouped by distinct Delta (one exponential each)
    plain = np.flatnonzero((cat == _CELL_REGULAR) | (cat == _CELL_FILL) | (cat == _CELL_UNDEFINED))
    if plain.size:
        vals, inv = np.unique(dt[plain], return_inverse=True)
        for j, w in enumerate(vals.tolist()):
            Phi, G0, G1 = vl.get(w)
            Ms.append(Phi)
            sel = plain[inv == j]
            midx[sel] = len(Ms) - 1
            reg = sel[cat[sel] == _CELL_REGULAR]
            if reg.size:
                uk = u[reg]
                du = u[reg + 1] - uk
                c[reg] = np.multiply.outer(uk, G0) + np.multiply.outer(du, G1)
    # special cells: composite affine map of their segments
    for k, segs in part.segments.items():
        M = None
        ck = np.zeros(n)
        runs = []
        for x0s, x1s, src in segs:
            if src < 0 and runs and runs[-1][2] < 0:
                runs[-1] = (runs[-1][0], x1s, -1)
            else:
                runs.append((x0s, x1s, src))
        for x0s, x1s, src in runs:
            Phi, G0, _ = vl.get(x1s - x0s)
            M = Phi if M is None else Phi @ M
            ck = Phi @ ck
            if src >= 0:
                ck = ck + G0 * u[src]
        Ms.append(M)
        midx[k] = len(Ms) - 1
        c[k] = ck
    return _AffineMaps(Ms=tuple(Ms), midx=tuple(midx.tolist()), c=c, n=n, expm_calls=vl.calls,
                       distinct_widths=len(vl._cache))


def _recurse(maps, x0, stop=None):
    """States of method P from x0 (6.1 state coordinates) at t_0 ... t_stop (stop = N - 1 by default): x_0 = x0,
    x_{k+1} = M_k x_k + c_k, the same floating-point operations in the same order whatever x0 is. Returns a float64
    (stop + 1, n) array; a non-finite state is refused (fail closed)."""
    ml = maps.midx
    K = len(ml) if stop is None else int(stop)
    X = np.empty((K + 1, maps.n))
    x = np.array(x0, dtype=np.float64)
    X[0] = x
    Ms = maps.Ms
    c = maps.c
    for k in range(K):
        x = Ms[ml[k]] @ x + c[k]
        X[k + 1] = x
    if not bool(np.isfinite(X).all()):
        raise _plain("method P produced a non-finite state (spec section 5.2); refused (fail closed)")
    return X


def _propagate_cells(core, t, u, part, x0):
    """Method P of spec section 5.2 from x0 over the whole record (`_affine_maps` then `_recurse`). Returns a
    _PResult."""
    maps = _affine_maps(core, t, u, part)
    X = _recurse(maps, x0)
    return _PResult(X=X, expm_calls=maps.expm_calls, distinct_widths=maps.distinct_widths)


def _foh_bound(h1_upper, t, category, curvature):
    """`foh_error_bound_v` of spec section 5.3 (kind bound, V): h1_upper x max over regular cells of
    Delta_k^2 K_cell / 8, K_cell = the scalar curvature (V/s^2) or entry k of the per-cell array. h1_upper is the
    certified enclosure of ||h_sp||_1 (read through `_certified`). Flag F-3 (open MINOR R6.2aP8-06, review reading):
    0.0 when no cell is regular (no cell uses FOH, so no FOH error enters). Returned as a scalar."""
    m = _foh_max(t, category, curvature)
    if m is None:
        return 0.0
    return h1_upper * m


def _foh_max(t, category, curvature):
    """max over the regular cells of Delta_k^2 K_cell / 8 (V; an input-level bound of |u - u~| on a regular cell,
    spec sections 5.3, 5.6), or None when no cell is regular (flag F-3: the callers use 0 for the empty set)."""
    reg = np.flatnonzero(category == _CELL_REGULAR)
    if reg.size == 0:
        return None
    d = t[reg + 1] - t[reg]
    K = curvature[reg] if isinstance(curvature, np.ndarray) else curvature
    return float(np.max(d * d * K / 8.0))


def _gap_bound(core, t, parts, hsup_upper, h1_upper, open_hi=frozenset()):
    """`gap_error_bound_v`(t) of spec section 5.3 (kind bound, V) = sum over the non-FOH parts p of W_p(t):
    * t >= g2: W_p = min{ D_p min(K_h e^{sigma (t - g2)}, h_sup), dev_p min(K_h e^{sigma (t - g2)}
      (1 - e^{sigma (g2 - g1)}) / |sigma|, Theta_bar(t - g2), ||h_sp||_1) };
    * g1 < t < g2 (interval-level parts only): W_p = dev_p min(K_h (1 - e^{sigma (t - g1)}) / |sigma|,
      h_sup (t - g1), ||h_sp||_1);
    * t <= g1: 0.
    h_sup and ||h_sp||_1 are the certified enclosures hsup_upper, h1_upper (`_certified`); K_h, sigma, Theta_bar are
    closed forms of the 6.1 poles and residues. Each expression inside a minimum is an upper bound, so every minimum
    is one. A part with dev_p = 0 or D_p = 0 contributes exactly 0 and is skipped (the value is the same).
    1 - e^{x} is evaluated as -expm1(x). open_hi: (g1, g2) pairs of policy-"gap" interval parts cut by the record
    end (unclipped g2 > t_{N-1} = g2; run-1 correction of flag F-L7-7): t_{N-1} lies inside the unclipped interval
    and takes the interior formula (no instant is "after" such a part). Returns a float64 (N,) array."""
    N = int(t.shape[0])
    out = np.zeros(N)
    K_h = core.K_h
    sig = core.sigma
    asig = -sig
    th = core.theta_bar
    with np.errstate(under="ignore"):
        for p in parts:
            g1, g2, dev, D = p["g1"], p["g2"], p["dev_p"], p["D_p"]
            if p["kind"] != _PART_HOLD and (g1, g2) in open_hi:
                i2 = N                                               # no instant after the unclipped end
            else:
                i2 = int(np.searchsorted(t, g2, side="left"))       # first instant t >= g2
            i1 = int(np.searchsorted(t, g1, side="right"))          # first instant t > g1
            if i1 < i2 and dev != 0.0:
                # only an interval-level part has interior sampling instants: every part of the table of section
                # 5.2 lies inside one cell (a hold part always does)
                if p["kind"] == _PART_HOLD:
                    raise _plain("internal: a hold part has an interior sampling instant")
                s = t[i1:i2] - g1
                out[i1:i2] += dev * np.minimum(np.minimum(K_h * (-np.expm1(sig * s)) / asig, hsup_upper * s),
                                               h1_upper)
            if i2 < N and dev != 0.0 and D != 0.0:
                tau = t[i2:] - g2
                e = np.exp(sig * tau)
                q = -math.expm1(sig * (g2 - g1))
                first = D * np.minimum(K_h * e, hsup_upper)
                second = dev * np.minimum(np.minimum(K_h * e * q / asig, th(tau)), h1_upper)
                out[i2:] += np.minimum(first, second)
    return out


def _zero_interval_masks(core, t, valid, intervals, eps_y):
    """Masks of the interval-level zero parts (spec section 2, section 5.2 "gap" items 3-4, section 5.7 (4)):
    gap_masked = a VALID sample strictly inside an interval (g1 < t < g2); memory_masked = an instant at or after
    the end of an interval (t >= g2) at which m(t) = sum over the intervals with g2 <= t of dev Theta_bar(t - g2)
    is NOT <= eps_y / 2 (accepting form, so NaN masks; release threshold eps_y/2, Departure D-L). m is evaluated at
    every instant from the closed form Theta_bar (not one of the six enclosures). Policy-"gap" intervals cut by the
    record (open_lo / open_hi, run-1 correction of flag F-L7-7) use the UNCLIPPED ends: t0 = g1 (open_lo) and t_{N-1}
    = g2 (open_hi) are inside (gap_masked when valid), and an open_hi interval is not in the memory sum (its
    unclipped g2 lies after every instant). Returns (gap_masked, memory_masked) bool (N,) arrays."""
    N = int(t.shape[0])
    gap = np.zeros(N, dtype=bool)
    mem = np.zeros(N, dtype=bool)
    if not intervals:
        return gap, mem
    for iv in intervals:
        i1 = int(np.searchsorted(t, iv.g1, side="left" if iv.open_lo else "right"))
        i2 = int(np.searchsorted(t, iv.g2, side="right" if iv.open_hi else "left"))
        if i2 > i1:
            gap[i1:i2] |= valid[i1:i2]
    closed = [iv for iv in intervals if not iv.open_hi]
    if not closed:
        return gap, mem
    first = min(iv.g2 for iv in closed)
    i0 = int(np.searchsorted(t, first, side="left"))
    if i0 < N:
        m = np.zeros(N - i0)
        th = core.theta_bar
        with np.errstate(under="ignore"):
            for iv in closed:
                j = int(np.searchsorted(t, iv.g2, side="left"))
                if j < N:
                    m[j - i0:] += iv.dev * th(t[j:] - iv.g2)
        mem[i0:] = ~(m <= 0.5 * eps_y)
    return gap, mem


def _acceptance(eps_y, unmasked, total, terms):
    """Stage 4, acceptance inequality of spec section 5.3 (non-PERIODIC; accepting form): accepted only if the stated
    total (output_error_bound_v + output_error_estimate_v) is <= eps_y at every unmasked instant. No unmasked instant
    -> "no_usable_instant". Refusal: "output_tolerance_exceeded" with details output_tolerance_v, index (the first
    unmasked index with a NaN total if any, else the first unmasked k* where the total is largest), stated_v (the
    total at k*, NaN in the NaN case), terms (read-only mapping of the six named values at k*, flag F-7) and
    largest_term (flag F-22: the name of the largest entry, first in the listed order on a tie, a NaN entry counting
    as the largest)."""
    idx = np.flatnonzero(unmasked)
    if idx.size == 0:
        raise _no_usable("every instant is masked (spec section 5.3)")
    tot = total[idx]
    if bool((tot <= eps_y).all()):
        return
    nan = np.flatnonzero(np.isnan(tot))
    if nan.size:
        k = int(idx[nan[0]])
        stated = math.nan
    else:
        k = int(idx[int(np.argmax(tot))])
        stated = float(total[k])
    tv = {name: float(arr[k]) for name, arr in terms}
    largest = None
    for name, v in tv.items():
        if largest is None:
            largest = name
        elif math.isnan(v) and not math.isnan(tv[largest]):
            largest = name
        elif not math.isnan(tv[largest]) and v > tv[largest]:
            largest = name
    raise _refusal(f"output_tolerance_exceeded: the stated error {stated!r} V at the unmasked instant index {k} "
                   f"exceeds output_tolerance_v = {eps_y!r} V; largest term: {largest} = {tv[largest]!r} V",
                   {"reason": REASON_OUTPUT_TOLERANCE_EXCEEDED, "output_tolerance_v": eps_y, "index": k,
                    "stated_v": stated, "terms": MappingProxyType(tv), "largest_term": largest})


def _ro_arr(a, dtype=np.float64):
    """Read-only contiguous array of the given dtype (result fields)."""
    c = np.array(a, dtype=dtype, copy=True)
    c.setflags(write=False)
    return c


def _ro_const(v, N):
    """Read-only (N,) float64 array with every entry equal to v."""
    return _ro_arr(np.full(N, v, dtype=np.float64))


# ===================================== layer 4: undefined inputs (spec sections 2, 4.2, 5.7 (1)-(5); section 8 stage 3)
# Cause strings of the block records (spec section 5.7 (4), record layout), and the per-sample cause bits. Inside one
# sample the causes are listed in the order of these bits (the order in which sections 4.2 and 5.7 (5) name the
# conditions); across samples, in first-occurrence order (section 5.7 (4)).
_CAUSE_OUT_OF_DOMAIN = "out_of_domain_any"
_CAUSE_DOMAIN_DEFINED_FALSE = "domain_defined_all_false"
_CAUSE_NON_FINITE = "non_finite_sample"
_CAUSE_DECLARED_INTERVAL = "declared_interval"
_CAUSE_RECORD_EDGE = "record_edge"
_CB_OUT_OF_DOMAIN = 1
_CB_DOMAIN_DEFINED_FALSE = 2
_CB_DECLARED = 4
_CB_NON_FINITE = 8
_CAUSE_BITS = ((_CB_OUT_OF_DOMAIN, _CAUSE_OUT_OF_DOMAIN), (_CB_DOMAIN_DEFINED_FALSE, _CAUSE_DOMAIN_DEFINED_FALSE),
               (_CB_DECLARED, _CAUSE_DECLARED_INTERVAL), (_CB_NON_FINITE, _CAUSE_NON_FINITE))
_RANK_DECLARED = 2                     # rank of "declared_interval" in _CAUSE_BITS (tie order of a declared interval)
_RANK_RECORD_EDGE = len(_CAUSE_BITS)   # a record-edge block has no undefined sample; its cause comes last on a tie
# Block-record keys, exactly and in this order (spec section 5.7 (4)).
_RECORD_KEYS = ("a", "b", "g1", "g2", "n_undefined", "n_uncertain", "causes")


def _classify_samples_causes(t, u, uncertain, undefined_form, undefined):
    """Sample classes of `propagate_samples` (spec section 5.7 (5)) and the cause bits of every undefined sample.

    undefined (2) if the instant lies in a declared CLOSED interval [g1', g2'] of `undefined`, or its entry of a boolean
    `undefined` is True (cause bit "declared_interval" for both forms, flag F-L4-2), or the sample is non-finite and
    not flagged uncertain (cause bit "non_finite_sample"); uncertain (1) if flagged and not undefined; valid (0)
    otherwise (precedence undefined > uncertain > valid, section 4.2). No sample value is read except through
    `isfinite`. Returns (cls int64 (N,), flags int8 (N,)); flags != 0 exactly at the undefined samples."""
    N = int(t.shape[0])
    unc = np.zeros(N, dtype=bool) if uncertain is None else uncertain
    flags = np.zeros(N, dtype=np.int8)
    if undefined_form == "mask":
        flags[undefined] |= _CB_DECLARED
    elif undefined_form == "intervals":
        for g1, g2 in undefined:
            i0 = int(np.searchsorted(t, g1, side="left"))           # first instant >= g1'
            i1 = int(np.searchsorted(t, g2, side="right"))          # first instant > g2'
            if i1 > i0:
                flags[i0:i1] |= _CB_DECLARED
    flags[~np.isfinite(u) & ~unc] |= _CB_NON_FINITE
    und = flags != 0
    cls = np.zeros(N, dtype=np.int64)
    cls[unc] = _CLASS_UNCERTAIN
    cls[und] = _CLASS_UNDEFINED
    return cls, flags


def _classify_samples(t, u, uncertain, undefined_form, undefined):
    """Sample classes of `propagate_samples` (spec section 5.7 (5)) without the causes: int64 (N,) array, 0 valid,
    1 uncertain, 2 undefined."""
    return _classify_samples_causes(t, u, uncertain, undefined_form, undefined)[0]


def _classify_stage5(x, uncertain, domain_defined_all, out_of_domain_any):
    """Total classification of spec section 4.2 for the Stage 5 path (`propagate`, wired in layer 7), with the cause
    bits. Rows in this order, the first that applies decides:
    1. undefined (2): `out_of_domain_any` True, whatever `uncertain` and the value are (cause "out_of_domain_any"); or
       `uncertain` False and (`domain_defined_all` False (cause "domain_defined_all_false") or the sample non-finite
       (cause "non_finite_sample"));
    2. uncertain (1): `uncertain` True;
    3. valid (0): otherwise.
    Arguments: the filtered field x and the three Stage 5 flag arrays, all (N,) (bool arrays for the flags). The value
    of x is read only through `isfinite`. Returns (cls int64 (N,), flags int8 (N,))."""
    x = np.asarray(x, dtype=np.float64)
    unc = np.asarray(uncertain, dtype=bool)
    dda = np.asarray(domain_defined_all, dtype=bool)
    ood = np.asarray(out_of_domain_any, dtype=bool)
    N = int(x.shape[0])
    if not (unc.shape == (N,) and dda.shape == (N,) and ood.shape == (N,)):
        raise _plain("internal: Stage 5 flag arrays do not have the length of the filtered field")
    flags = np.zeros(N, dtype=np.int8)
    flags[ood] |= _CB_OUT_OF_DOMAIN
    second = ~unc
    flags[second & ~dda] |= _CB_DOMAIN_DEFINED_FALSE
    flags[second & ~np.isfinite(x)] |= _CB_NON_FINITE
    cls = np.zeros(N, dtype=np.int64)
    cls[unc] = _CLASS_UNCERTAIN
    cls[flags != 0] = _CLASS_UNDEFINED
    return cls, flags


def _runs(mask):
    """Maximal runs of True in a one-dimensional bool array: list of (a, b), inclusive indices, in time order."""
    n = int(mask.shape[0])
    if n == 0:
        return []
    m = np.zeros(n + 2, dtype=np.int8)
    m[1:-1] = mask
    d = np.diff(m)
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1) - 1
    return list(zip(starts.tolist(), ends.tolist()))


@dataclass(frozen=True)
class _Recon:
    """One reconstruction interval G = [g1, g2] of spec section 5.7 (2) / (5): the run of undefined cells k0 ... k1,
    g1 = t_{k0}, g2 = t_{k1+1} (sampling instants, s; not boundaries). `record` is its block record (read-only mapping
    with exactly the keys of _RECORD_KEYS). Private."""
    k0: int
    k1: int
    g1: float
    g2: float
    record: MappingProxyType


@dataclass(frozen=True)
class _Undefined:
    """Undefined-input structure of one record (spec section 5.7). blocks: tuple of (a, b, record_edge) in time order;
    intervals: tuple of _Recon in time order; undefined_cells: (N-1,) bool; a1: first affected index of section 5.7
    (4) (None when there is no reconstruction interval); counts: (valid, uncertain, undefined) ints. Private."""
    blocks: tuple
    intervals: tuple
    undefined_cells: np.ndarray
    a1: object
    counts: tuple


def _undefined_structure(t, cls, flags, *, declared=(), edge_runs=(), per_block):
    """Blocks, reconstruction intervals, block records and a1 of spec section 5.7 (needs N >= 2).

    * Block (item (1)): a maximal run t_a ... t_b of non-valid samples (class uncertain or undefined) that contains an
      undefined sample; or, for `propagate` only, a maximal non-valid edge run without an undefined sample that the
      record-edge rule promotes (`edge_runs`, computed by `_record_edge_runs`; cause "record_edge"; its samples keep
      their class).
    * Cells: a cell [t_k, t_{k+1}] is undefined if an end sample is in a block, or (propagate_samples, item (5)) its
      open interior meets a declared interval: g1' < t_{k+1} and g2' > t_k, exactly in floating point.
    * Reconstruction intervals: `per_block=False` (propagate_samples, item (5)): the maximal runs of undefined cells;
      `per_block=True` (propagate, item (2)): one G = [t_{max(a-1,0)}, t_{min(b+1,N-1)}] per block (two such G share
      at most an end instant). Flag F-L4-3.
    * Record of an interval (item (4) layout): "a", "b" = first sample of its first block and last sample of its last
      block (None, None when it contains no block: declared intervals strictly inside cells); "g1", "g2" its ends;
      "n_undefined", "n_uncertain" = numbers of undefined / uncertain samples with indices a ... b (0, 0 for a = b =
      None); "causes" = cause strings in first-occurrence order (time of the first sample carrying the cause, of the
      record-edge block start, or of the declared interval start g1'; ties in the order of _CAUSE_BITS).
    * a1 (item (4)): 0 if the first block starts at the first sample, otherwise the index after g1 of the first
      reconstruction interval.
    Returns an _Undefined."""
    N = int(t.shape[0])
    if N < 2:
        raise _plain("internal: the undefined-input structure needs N >= 2 (the N = 1 rule refuses earlier)")
    nonvalid = cls != _CLASS_VALID
    undef = cls == _CLASS_UNDEFINED
    cum = np.zeros(N + 1, dtype=np.int64)
    cum[1:] = np.cumsum(undef)
    edge_set = set(edge_runs)
    blocks = []
    in_block = np.zeros(N, dtype=bool)
    for a, b in _runs(nonvalid):
        if cum[b + 1] - cum[a] > 0:
            blocks.append((a, b, False))
        elif (a, b) in edge_set:
            blocks.append((a, b, True))
        else:
            continue
        in_block[a:b + 1] = True
    ucell = in_block[:-1] | in_block[1:]
    dcells = []
    if declared and per_block:
        raise _plain("internal: declared intervals exist only for propagate_samples (cell rule of section 5.7 (5))")
    for g1d, g2d in declared:
        k_lo = max(int(np.searchsorted(t, g1d, side="right")) - 1, 0)    # last k with t_k <= g1'
        k_hi = min(int(np.searchsorted(t, g2d, side="left")) - 1, N - 2)  # last k with t_k < g2'
        if k_hi < k_lo:
            # section 5.7 (5), DERIVED-AUTHOR: an interval admitted by (2c) always meets an open cell interior
            raise _plain(f"internal: declared interval ({g1d!r}, {g2d!r}) meets no open cell interior")
        ucell[k_lo:k_hi + 1] = True
        dcells.append((k_lo, k_hi, g1d))
    if per_block:
        spans = [(max(a - 1, 0), min(b, N - 2), [(a, b, e)]) for a, b, e in blocks]
    else:
        spans = []
        bi = 0
        for k0, k1 in _runs(ucell):
            members = []
            while bi < len(blocks) and blocks[bi][0] <= k1 + 1:
                if blocks[bi][1] > k1 + 1:
                    raise _plain("internal: a block extends beyond its reconstruction interval")
                members.append(blocks[bi])
                bi += 1
            spans.append((k0, k1, members))
        if bi != len(blocks):
            raise _plain("internal: a block lies in no reconstruction interval")
    intervals = []
    for k0, k1, members in spans:
        g1 = float(t[k0])
        g2 = float(t[k1 + 1])
        events = []
        if members:
            a = int(members[0][0])
            b = int(members[-1][1])
            seg = cls[a:b + 1]
            n_und = int((seg == _CLASS_UNDEFINED).sum())
            n_unc = int((seg == _CLASS_UNCERTAIN).sum())
            f = flags[a:b + 1]
            for rank, (bit, name) in enumerate(_CAUSE_BITS):
                hit = np.flatnonzero((f & bit) != 0)
                if hit.size:
                    events.append((float(t[a + int(hit[0])]), rank, name))
            for ma, _mb, edge in members:
                if edge:
                    events.append((float(t[ma]), _RANK_RECORD_EDGE, _CAUSE_RECORD_EDGE))
        else:
            a = b = None
            n_und = n_unc = 0
        for k_lo, k_hi, g1d in dcells:
            if k0 <= k_lo and k_hi <= k1:
                events.append((g1d, _RANK_DECLARED, _CAUSE_DECLARED_INTERVAL))
        events.sort(key=lambda ev: (ev[0], ev[1]))
        causes = tuple(dict.fromkeys(ev[2] for ev in events))
        if not causes:
            raise _plain("internal: a reconstruction interval without a cause")
        record = MappingProxyType({"a": a, "b": b, "g1": g1, "g2": g2, "n_undefined": n_und, "n_uncertain": n_unc,
                                   "causes": causes})
        intervals.append(_Recon(k0, k1, g1, g2, record))
    a1 = None
    if intervals:
        first = intervals[0]
        a1 = 0 if first.record["a"] == 0 else first.k0 + 1
    counts = (int((cls == _CLASS_VALID).sum()), int((cls == _CLASS_UNCERTAIN).sum()), int(undef.sum()))
    return _Undefined(blocks=tuple(blocks), intervals=tuple(intervals), undefined_cells=ucell, a1=a1, counts=counts)


def _undefined_input_refusal(t, und, policy, domain_evaluated):
    """(3a) policy "refuse" with any reconstruction interval (spec section 5.7 (4), section 8): ValueError naming the
    first block (a, b, t_a, t_b and G) or, for an interval without block indices, g1, g2 and cause
    "declared_interval"; the number of intervals and the causes. details (read-only, exactly these keys): "reason" =
    "undefined_input", "policy", "counts" (valid, uncertain, undefined), "blocks" (the block records in time order),
    "domain_evaluated" (`result.domain_evaluated` for propagate; None for propagate_samples)."""
    first = und.intervals[0].record
    if first["a"] is None:
        what = (f"the first reconstruction interval [g1, g2] = [{first['g1']!r}, {first['g2']!r}] s has no block "
                f"indices (cause 'declared_interval')")
    else:
        a, b = first["a"], first["b"]
        what = (f"the first block is t_s[{a}] ... t_s[{b}] = {float(t[a])!r} ... {float(t[b])!r} s with reconstruction "
                f"interval G = [{first['g1']!r}, {first['g2']!r}] s, causes {first['causes']}")
    return _refusal(f"undefined input under undefined_input_policy={policy!r}: {what}; {len(und.intervals)} "
                    f"reconstruction interval(s); sample counts (valid, uncertain, undefined) = {und.counts}",
                    {"reason": REASON_UNDEFINED_INPUT, "policy": policy, "counts": und.counts,
                     "blocks": tuple(r.record for r in und.intervals), "domain_evaluated": domain_evaluated})


# ----------------------------------------- predicted antenna-memory windows (spec section 5.7 (1), (3); layer 7 wires)
@dataclass(frozen=True)
class _JumpWindow:
    """One configuration-predicted antenna-memory window [e, e + memory_s) of target `target` (spec section 4.3
    E_i^J, section 5.7 (1), Lemma W): e = fl(fl(fl(n T_rep) + T_c) + tau_e), tau_e = fl(tau_rx + tau_i) of that
    target (s). Private; the catalogue (layers 6/7) supplies the targets."""
    target: int
    e: float
    tau_e: float


def _window_start(n, T_rep, T_c, tau_e):
    """e = fl(fl(fl(n T_rep) + T_c) + tau_e) (spec section 5.7 (1), evaluation order of revision 7)."""
    return (float(n) * T_rep + T_c) + tau_e


def _jump_windows(target, T_rep, T_c, tau_e, memory_s, t_first, t_last):
    """The E_i^J instants e = n T_rep + T_c + tau_e of one target, for every repetition n whose window can reach
    [t_first, t_last], with two extra repetitions on each side. A superset of repetitions is harmless: each window is
    a true instant of E_i^J and is tested exactly by `_window_meets_span` / `_q_window`. T_rep > 0 (s)."""
    if not (T_rep > 0.0 and math.isfinite(T_rep)):
        raise _plain("internal: the jump family needs a finite T_rep > 0")
    n_lo = math.floor((t_first - memory_s - T_c - tau_e) / T_rep) - 2
    n_hi = math.ceil((t_last - T_c - tau_e) / T_rep) + 2
    return tuple(_JumpWindow(int(target), _window_start(n, T_rep, T_c, tau_e), tau_e) for n in range(n_lo, n_hi + 1))


def _delta_i(x, tau_e, T_rep):
    """Slack of target i (spec section 5.7 (1), revision 6 fix round 2, evaluation order of revision 7):
    delta_i(x) = fl(16 eps_m max(|x|, |fl(x - tau_e)|, T_rep) + 4 ulp(fl(fl(|x| + |fl(x - tau_e)|) + T_rep))) (s).
    An empirical margin, not a certified bound (spec section 5.7 (1))."""
    d = abs(x - tau_e)
    return 16.0 * EPS_M * max(abs(x), d, T_rep) + 4.0 * math.ulp((abs(x) + d) + T_rep)


def _window_meets_span(w, s1, s2, memory_s, T_rep):
    """Record-edge test of spec section 5.7 (1) for one window and the span S = [s1, s2]:
    e < fl(s2 + delta_i(s2)) and fl(e + memory_s) > fl(s1 - delta_i(s1)), delta_i of the window's target."""
    return (w.e < s2 + _delta_i(s2, w.tau_e, T_rep)) and (w.e + memory_s > s1 - _delta_i(s1, w.tau_e, T_rep))


def _record_edge_runs(t, cls, windows, memory_s, T_rep):
    """Record-edge blocks of spec section 5.7 (1) (`propagate` only, and only when the antenna-memory indicator is
    evaluated with memory_s > 0; the caller decides that). A maximal run t_a ... t_b of non-valid samples WITHOUT an
    undefined sample that contains t_0 (a = 0) or t_{N-1} (b = N - 1) is promoted when some predicted window meets the
    closed span S = [t_{max(a-1,0)}, t_{min(b+1,N-1)}] by the test of `_window_meets_span`. Returns a tuple of (a, b).
    The prediction, never the flags alone, decides (mutants M-M7, M-M11)."""
    N = int(t.shape[0])
    undef = cls == _CLASS_UNDEFINED
    out = []
    for a, b in _runs(cls != _CLASS_VALID):
        if a != 0 and b != N - 1:
            continue
        if bool(undef[a:b + 1].any()):
            continue
        s1 = float(t[max(a - 1, 0)])
        s2 = float(t[min(b + 1, N - 1)])
        if any(_window_meets_span(w, s1, s2, memory_s, T_rep) for w in windows):
            out.append((a, b))
    return tuple(out)


def _q_window(t, windows, memory_s, T_rep):
    """Predicate Q of spec section 5.7 (3) (revision 7): some window satisfies e < fl(t_{N-1} + dbar_i) and
    fl(e + memory_s) > fl(t_0 - dbar_i), dbar_i = max(delta_i(t_0), delta_i(t_{N-1})). Returns the earliest such
    window (smallest e, then smallest target index) or None (Q False; CW: no window)."""
    t0 = float(t[0])
    tl = float(t[-1])
    best = None
    for w in windows:
        db = max(_delta_i(t0, w.tau_e, T_rep), _delta_i(tl, w.tau_e, T_rep))
        if w.e < tl + db and w.e + memory_s > t0 - db:
            if best is None or (w.e, w.target) < (best.e, best.target):
                best = w
    return best


def _p1_check(t, windows, memory_s, T_rep):
    """Resolution precondition P1 of spec section 5.7 (3), stage (3d): when Q holds, accepted only if
    max_k Delta_k <= memory_s / 2 (accepting form); otherwise ValueError "memory_resolution" with details
    "max_step_s" (max of numpy.diff(t_s), bitwise), "memory_s", "window" = (e, fl(e + memory_s)) of the earliest window
    satisfying Q."""
    w = _q_window(t, windows, memory_s, T_rep)
    if w is None:
        return
    max_step = float(np.max(t[1:] - t[:-1]))
    if not max_step <= memory_s / 2.0:
        raise _refusal(f"memory_resolution: the largest step {max_step!r} s exceeds memory_s / 2 = {memory_s / 2.0!r} s "
                       f"while a predicted antenna-memory window meets the record (spec section 5.7 (3), P1)",
                       {"reason": REASON_MEMORY_RESOLUTION, "max_step_s": max_step, "memory_s": memory_s,
                        "window": (w.e, w.e + memory_s)})


def _p2_check(t, cls):
    """Precondition P2 of spec section 5.7 (3), stage (3d): an INTERIOR maximal run (a > 0, b < N - 1) of two or
    more consecutive uncertain samples without an undefined sample is refused (ValueError without a reason key). Edge
    runs are exempt (they are decided by the record-edge prediction, `_record_edge_runs`)."""
    N = int(t.shape[0])
    undef = cls == _CLASS_UNDEFINED
    for a, b in _runs(cls != _CLASS_VALID):
        if a > 0 and b < N - 1 and b - a + 1 >= 2 and not bool(undef[a:b + 1].any()):
            raise _plain(f"P2 of spec section 5.7 (3): the interior run t_s[{a}] ... t_s[{b}] of {b - a + 1} uncertain "
                         f"samples without an undefined one; it cannot be decided from the flags whether it lies in an "
                         f"out-of-domain interval")


def _interval_gap_mask(t, valid, pairs):
    """gap_masked of spec section 2 for interval-level parts given as (g1, g2) pairs: a VALID sample strictly inside
    an interval (g1 < t < g2). Returns a bool (N,) array."""
    gap = np.zeros(int(t.shape[0]), dtype=bool)
    for g1, g2 in pairs:
        i1 = int(np.searchsorted(t, g1, side="right"))
        i2 = int(np.searchsorted(t, g2, side="left"))
        if i2 > i1:
            gap[i1:i2] |= valid[i1:i2]
    return gap


def _indicators_samples(t, tau_mem, boundaries, intervals):
    """Indicators of spec section 5.5 for a `propagate_samples` REST start (mask nothing): warm_up = [t0, t0 +
    tau_mem) (t_k < fl(t0 + tau_mem)); reset_memory = union of [b_e, b_e + tau_mem) over the last boundary b_e of each
    boundary cluster. Flag F-21: `propagate_samples` has no constituent families, so each distinct declared boundary
    (and each zero-interval end, which joins the boundary list, section 6) is its own cluster. Layer 5 owns the
    other starts and `propagate`."""
    ends = set(boundaries)
    for iv in intervals:
        if iv.ends_are_boundaries:
            ends.add(iv.g1)
            ends.add(iv.g2)
    return _indicators(t, tau_mem, sorted(ends))


def _indicators(t, tau_mem, cluster_ends):
    """Indicators of spec section 5.5 (kind indicator; they mask nothing), for every start and both entry points:
    warm_up = [t0, t0 + tau_mem) (t_k < fl(t0 + tau_mem); every instant when tau_mem = +inf);
    reset_memory = union over the given last boundaries b_e of the boundary clusters of [b_e, b_e + tau_mem)
    (t_k >= b_e and t_k < fl(b_e + tau_mem)). tau_mem (s) is `memory_horizon_s` (kind bound, the upper end of its
    root search, flag F-9), so neither set is ever shorter than its definition. `propagate` (layer 7) supplies the
    cluster ends from the catalogue families. Flag F-L5-5: the warm_up definition is applied literally for every
    start (the section 5.5 sentence states it without a start condition). Returns (warm_up, reset_memory) bool
    (N,) arrays."""
    N = int(t.shape[0])
    t0 = float(t[0])
    warm = t < (t0 + tau_mem) if math.isfinite(tau_mem) else np.ones(N, dtype=bool)
    reset = np.zeros(N, dtype=bool)
    for b in cluster_ends:
        hi = b + tau_mem
        reset |= (t >= b) & (t < hi)
    return warm, reset


_SAMPLES_VALIDITY_NOTE = (
    "SYNTHETIC. Entry point propagate_samples: the inputs input_sup_v, input_lipschitz_v_per_s, curvature_v_per_s2, "
    "input_error_bound_v, boundaries, uncertain, zero_intervals and undefined are the caller's declarations "
    "(ASSUMED); the sample classes and the containment of every out-of-domain set in the reconstruction intervals are "
    "the caller's hypothesis (ASSUMED). Every enclosure (||h_sp||_1, sup|h_sp|) entering a bound field is a certified "
    "upper enclosure of spec section 5.1 multiplied by (1 + 1e-9); floating-point evaluation error of the bound "
    "formulas themselves is not enclosed (no interval arithmetic). roundoff_estimate_v, input_error_estimate_v and "
    "output_error_estimate_v are ESTIMATES (no guarantee) and never enter a bound field. propagate_samples has no "
    "configuration and no bounded constituent: residual_bound_v is empty and total_deviation_bound_v equals "
    "output_error_bound_v. Zero intervals are interval-level zero parts with dev = input_sup_v; their valid interior "
    "samples are gap_masked and the following instants memory_masked until the memory term is <= eps_y/2. The guard "
    "delta_b = 16 eps_m max(|b|, t_{N-1} - t_0) + 4 ulp(b) is a floating-point coincidence scale, not a bound.")


# ============================= layer 5: initial states, history condition H, section 5.5 indicators (spec sections
# 5.5, 5.6; section 8 (3c), (3d), stage 4 PERIODIC exemption)
_START_REST = "rest"
_START_EXPLICIT = "explicit"
_START_PERIODIC = "periodic"
_START_DC = "dc_equilibrium"

# History causes of "undefined_history" (spec section 5.6, in the order of the conditions (a), (b) of H).
_HISTORY_RECONSTRUCTION = "reconstruction_interval"
_HISTORY_WINDOW = "predicted_window"

# The 14 keys of the PERIODIC refusal details and of `periodic_details` (spec section 5.6), in the spec order.
_PERIODIC_DETAIL_KEYS = ("G", "beta", "W_g", "delta1", "e_u", "H", "T", "J", "kappa_p", "max_power_norm", "gamma",
                         "E_x", "eta_s", "output_tolerance_v")

# Constants of spec section 5.6 (none is a tolerance of a bound).
_ALIGN_ULPS = 4.0            # grid alignment |T_hat - T_p| <= 4 ulp(T_p); record shorter: span < T_p - 4 ulp(T_p)
_J_FIRST = 64                # J = first of 64, 128, ... <= 2**20
_J_MAX = 2 ** 20
_J_T_REL = 1.0e-3            # T(J) <= max(1e-3 H(J), eps_abs)
_EPS_ABS_REL = 1.0e-6        # eps_abs = 1e-6 eps_y / gamma
_ETA_S_FACTOR = 8.0          # eta_s = 8 n eps_m kappa_p (kappa_p ||r0|| + ||x*||) (ESTIMATE)
_POWER_CHUNK = 4096          # powers of Phi are normed in batches of this many (no effect on any value)
_PERIOD_K_MAX = 64           # period search: k* in {1 ... 64}
_PERIOD_INT_TOL = 64.0       # integer test dist(x, Z) <= 64 eps_m max(1, x)
_CE_CROSSCHECK_INSTANTS = 50  # ESTIMATE: modal ||C e^{At}|| vs expm at <= 50 instants

PERIOD_LABEL_ONE = "periodic with ONE repetition"
PERIOD_LABEL_NONE = "no period found with k ≤ 64"


def _period_label(k_star):
    """The period labels of spec section 5.6 (exact strings)."""
    if k_star is None:
        return PERIOD_LABEL_NONE
    if k_star == 1:
        return PERIOD_LABEL_ONE
    return f"periodic with {int(k_star)} repetitions"


@dataclass(frozen=True)
class _StartSpec:
    """The initial-state statement of one call (spec section 5.6), after the checks that decide it. Private.

    mode: "rest", "explicit", "periodic" or "dc_equilibrium". x0: the state at t0 (6.1 state coordinates) for rest
    (zeros), explicit (the caller's x0, read-only) and dc_equilibrium (-A^{-1} B u_DC); None for periodic (x* is
    formed after method P, `_periodic_state`). provenance: the caller's text of x0 (explicit) or of the period
    (periodic). eta: x0_bound_v (explicit; None when not declared). T_p, delta1 (periodic, declared or from the period
    search); k_p, T_hat = fl(t_{k_p} - t0) (periodic, after the grid alignment). dc_scale: ||A^{-1}B||_2 2 e_in
    (dc_equilibrium); u_dc: the median (dc_equilibrium)."""
    mode: str
    x0: object = None
    provenance: object = None
    eta: object = None
    T_p: object = None
    delta1: object = None
    k_p: object = None
    T_hat: object = None
    dc_scale: object = None
    u_dc: object = None
    e_in: object = None


def _start_rest(n):
    """REST (spec section 5.6, row "rest"): x0 = 0 at t0, the stated model state; needs no history."""
    return _StartSpec(mode=_START_REST, x0=_ro_arr(np.zeros(n)))


def _start_explicit(x0, provenance, eta):
    """EXPLICIT (spec section 5.6, row "explicit"): the caller's x0 (normalized at A4) and its provenance; eta =
    x0_bound_v (A5) or None. ASSUMED: a caller statement about the state at t0."""
    return _StartSpec(mode=_START_EXPLICIT, x0=x0, provenance=provenance, eta=eta)


def _ce_norms(core, tau):
    """||C e^{A tau}||_2 (unit 1: output volts per unit of the 6.1 state 2-norm) at each tau >= 0 (s) of a float64
    array, from the modal form of the 6.1 realization used unchanged: C e^{A tau} = sum_k uC_k e^{lam_k tau}
    (`_VectorModes`, the vectors of the gamma pass). A VALUE at each instant (the initial-state terms of spec sections
    5.6 and 6 are formulas of the pointwise norm), NOT an enclosure; its floating-point evaluation error is the limit
    of spec section 2 and is reported as an ESTIMATE by `_ce_crosscheck`. The sum over the modes is elementwise in a
    fixed order (no matrix product across instants), so the value at an instant does not depend on the other
    instants of the array (bit-identity of the mask_to_end truncation, flag F-L4-4)."""
    vm = core.vector()
    tau = np.asarray(tau, dtype=np.float64)
    acc = np.zeros((tau.shape[0], vm.U_C.shape[1]))
    with np.errstate(all="ignore"):
        for k in range(vm.lam.shape[0]):
            e = np.exp(vm.lam[k] * tau)
            acc += (e[:, None] * vm.U_C[k][None, :]).real
        out = np.sqrt(np.sum(acc * acc, axis=1))
    return out


def _ce_crosscheck(core, tau, values):
    """ESTIMATE (no guarantee): the largest relative difference between `_ce_norms` and ||C expm(A tau)||_2 at up to
    50 of the given instants (evenly spaced indices). Reported in `provenance`, never in a bound field."""
    m = int(tau.shape[0])
    if m == 0:
        return MappingProxyType({"kind": "estimate", "instants": 0, "max_rel_diff": 0.0})
    idx = np.unique(np.linspace(0, m - 1, min(m, _CE_CROSSCHECK_INSTANTS)).round().astype(np.int64))
    worst = 0.0
    for i in idx.tolist():
        ref = float(np.linalg.norm(core.C @ _expm(core.A * float(tau[i]))))
        v = float(values[i])
        if ref > 0.0:
            worst = max(worst, abs(v - ref) / ref)
        elif v != 0.0:
            worst = math.inf
    return MappingProxyType({"kind": "estimate", "instants": int(idx.shape[0]), "max_rel_diff": worst})


def _initial_state_bound(core, t, start, per):
    """`initial_state_error_bound_v` (kind bound, V) at every instant of t (spec sections 5.6, 6):
    * rest: 0 (x0 = 0 is the stated model state at t0);
    * explicit: ||C e^{A(t - t0)}||_2 eta when x0_bound_v = eta is declared, otherwise 0 (and `validity_note` says
      that no initial-state error is bounded);
    * periodic: ||C e^{A(t - t0)}||_2 E_x (E_x of `_periodic_state`, which consumes G, beta, gamma through
      `_certified`);
    * dc_equilibrium: ||C e^{A(t - t0)}||_2 ||A^{-1}B||_2 2 e_in.
    t0 = t[0] of the FULL record (the instants passed are those of the record, also on a truncated record).
    Returns (array, crosscheck estimate mapping or None)."""
    N = int(t.shape[0])
    if start.mode == _START_REST:
        return np.zeros(N), None
    if start.mode == _START_EXPLICIT:
        scale = start.eta
    elif start.mode == _START_PERIODIC:
        scale = per.E_x
    else:
        scale = start.dc_scale
    if scale is None or scale == 0.0:
        return np.zeros(N), None
    tau = t - float(t[0])
    ce = _ce_norms(core, tau)
    return ce * scale, _ce_crosscheck(core, tau, ce)


# ------------------------------------------------------------------------------- history condition H (section 5.6)
def _history_condition(t, und, initial_state, policy, *, windows=None, memory_s=None, T_rep=None):
    """History condition H of spec section 5.6, check (3c) of section 8, for a start that infers a history
    (PERIODIC; dc_equilibrium; a non-rest start of `propagate` whose bounded constituents need U-C-infinity).

    (a) the record has no reconstruction interval (`und` = the _Undefined of the record);
    (b) (`propagate` only; windows given only when result.domain_evaluated["antenna_memory"] is True and memory_s >
        0, layer 7) no predicted antenna-memory window e in E_i^J, extended over every past repetition, with
        e < fl(t_{N-1} + delta_i(t_{N-1})) (delta_i of the target of e, section 5.7 (1)). The windows passed must
        contain every repetition from at least one before fl(t0 - delta_i(t0)) - memory_s up to t_{N-1}
        (`_jump_windows` does).
    `propagate_samples` has no configuration: H reduces to (a) (windows=None).
    If H fails: ValueError "undefined_history" with details (exactly, in this order) "reason", "initial_state",
    "policy", "first_block" (the block record of the first reconstruction interval, or None), "history_cause" (tuple
    of "reconstruction_interval" and/or "predicted_window" in the order (a), (b)), "window" ((e, fl(e + memory_s)) of
    the latest window with e < fl(t0 - delta_i(t0)), the smallest target index on a tie, flag F-L5-7; or None)."""
    causes = []
    first = None
    if und is not None and und.intervals:
        causes.append(_HISTORY_RECONSTRUCTION)
        first = und.intervals[0].record
    window = None
    if windows is not None:
        t0 = float(t[0])
        tl = float(t[-1])
        if any(w.e < tl + _delta_i(tl, w.tau_e, T_rep) for w in windows):
            causes.append(_HISTORY_WINDOW)
        best = None
        for w in windows:
            if w.e < t0 - _delta_i(t0, w.tau_e, T_rep):
                if best is None or w.e > best.e or (w.e == best.e and w.target < best.target):
                    best = w
        if best is not None:
            window = (best.e, best.e + memory_s)
    if not causes:
        return
    if first is not None:
        if first["a"] is None:
            what = (f"the first reconstruction interval [{first['g1']!r}, {first['g2']!r}] s (declared interval, no "
                    f"block indices)")
        else:
            what = (f"the first undefined block t_s[{first['a']}] ... t_s[{first['b']}] with reconstruction interval "
                    f"[{first['g1']!r}, {first['g2']!r}] s, causes {first['causes']}")
    else:
        what = (f"the predicted antenna-memory window {window!r} s" if window is not None
                else "a predicted antenna-memory window before t_s[-1]")
    raise _refusal(f"undefined_history: initial_state={initial_state!r} infers a history from the configuration, but "
                   f"that history contains input for which the model does not apply ({what}); refused under "
                   f"undefined_input_policy={policy!r} (spec section 5.6, history condition H, check (3c))",
                   {"reason": REASON_UNDEFINED_HISTORY, "initial_state": initial_state, "policy": policy,
                    "first_block": first, "history_cause": tuple(causes), "window": window})


# ---------------------------------------------------------------------------------------- PERIODIC (section 5.6)
def _periodic_alignment(t, T_p):
    """The two PERIODIC record checks of (3d) (spec section 5.6 "periodic" row, section 8 (3d); revision 8):
    * record shorter than one period: fl(t_{N-1} - t0) < fl(T_p - 4 ulp(T_p)) -> ValueError without a reason key;
    * only when not shorter, grid alignment: k_p = the index k >= 1 minimising |fl(fl(t_k - t0) - T_p)| (smallest k on
      a tie); refused unless |fl(T_hat - T_p)| <= 4 ulp(T_p), T_hat = fl(t_{k_p} - t0), with details exactly
      {"reason": "period_grid_mismatch", "period_s": T_p, "matched_index": k_p, "matched_span_s": T_hat,
      "tolerance_s": 4 ulp(T_p)} [REVISAR-DIEGO] (4).
    The two checks are exclusive. Returns (k_p, T_hat). The residual |T_hat - T_p| <= 4 ulp(T_p) is a floating-point
    evaluation limit of the class of spec section 2 and is not enclosed (spec literal; NOTE R6.2aP8-11, flag F-L5-3)."""
    t0 = float(t[0])
    span = float(t[-1]) - t0
    tol = _ALIGN_ULPS * math.ulp(T_p)
    if span < T_p - tol:
        raise _plain(f"initial_state='periodic': the record (span fl(t_s[-1] - t_s[0]) = {span!r} s) is shorter than "
                     f"one period T_p = {T_p!r} s (spec section 5.6, check (3d))")
    d = np.abs((t[1:] - t0) - T_p)
    k_p = int(np.argmin(d)) + 1
    T_hat = float(t[k_p]) - t0
    if not abs(T_hat - T_p) <= tol:
        raise _refusal(f"period_grid_mismatch: no grid instant t_k (k >= 1) satisfies |fl(t_k - t_0) - T_p| <= 4 ulp(T_p) "
                       f"= {tol!r} s; nearest k_p = {k_p} with fl(t_k_p - t_0) = {T_hat!r} s against T_p = {T_p!r} s "
                       f"(spec section 5.6 grid alignment; an aligned period is t_s[k] - t_s[0])",
                       {"reason": REASON_PERIOD_GRID_MISMATCH, "period_s": T_p, "matched_index": k_p,
                        "matched_span_s": T_hat, "tolerance_s": tol})
    return k_p, T_hat


def _start_periodic(t, T_p, delta1, provenance):
    """PERIODIC start spec after the (3d) record checks (`_periodic_alignment`). T_p (s) and delta1 (V) are the
    caller's declarations (`propagate_samples`, ASSUMED) or the result of the period search (`propagate`, layer 7)."""
    k_p, T_hat = _periodic_alignment(t, T_p)
    return _StartSpec(mode=_START_PERIODIC, provenance=provenance, T_p=T_p, delta1=delta1, k_p=k_p, T_hat=T_hat)


class _PowerNorms:
    """||Phi^m||_2 for m = 0, 1, 2, ... (spec section 5.6: "All powers by explicit SVD (transient growth included)"):
    the powers are formed by repeated multiplication Phi^{m+1} = Phi^m Phi and each is normed by numpy's 2-norm
    (largest singular value, SVD), in batches. norms[0] = ||I||_2 (SVD of the identity, = 1). Private."""
    __slots__ = ("Phi", "P", "norms")

    def __init__(self, Phi):
        self.Phi = Phi
        n = int(Phi.shape[0])
        self.P = np.eye(n)
        self.norms = [float(np.linalg.norm(np.eye(n), 2))]

    def upto(self, m):
        """The list of norms[0 ... m] (extends it as needed)."""
        n = int(self.Phi.shape[0])
        while len(self.norms) <= m:
            cnt = min(_POWER_CHUNK, m + 1 - len(self.norms))
            stack = np.empty((cnt, n, n))
            P = self.P
            for i in range(cnt):
                P = P @ self.Phi
                stack[i] = P
            self.P = P
            with np.errstate(all="ignore"):
                self.norms.extend(np.linalg.norm(stack, ord=2, axis=(1, 2)).tolist())
        return self.norms


def _periodic_J(Phi, G, U, delta1, eps_abs):
    """The accumulated-error sums of spec section 5.6 (all quantities in the 6.1 state 2-norm except where stated):
    H(J) = G sum_{m=1}^{J} ||Phi^{m-1}||_2 min(m delta1, 2U),
    T(J) = G P_J J min(J delta1 q_J (2 - q_J)/(1 - q_J)^2, 2U q_J/(1 - q_J)), q_J = ||Phi^J||_2, P_J = max_{r<J}
    ||Phi^r||_2; J = the first of 64, 128, ..., 2**20 with q_J < 1 and T(J) <= max(1e-3 H(J), eps_abs) (accepting
    form: a NaN does not qualify). G (s) is the certified enclosure read through `_certified` by the caller; U (V) the
    declared input supremum; delta1 (V) >= 0. Flag F-10: when no J <= 2**20 qualifies, the call is refused at (3d)
    (ValueError without a reason key); a finite E_x is never formed without a qualifying J.
    Returns (J, H, T, q_J, P_J, max_power_norm = max_{0 <= m <= J} ||Phi^m||_2)."""
    pw = _PowerNorms(Phi)
    J = _J_FIRST
    while J <= _J_MAX:
        norms = pw.upto(J)
        q = norms[J]
        if q < 1.0:
            head = np.asarray(norms[:J], dtype=np.float64)                # ||Phi^{m-1}||, m = 1 ... J
            m = np.arange(1, J + 1, dtype=np.float64)
            H = G * math.fsum((head * np.minimum(m * delta1, 2.0 * U)).tolist())
            P_J = max(norms[:J])
            first = J * delta1 * q * (2.0 - q) / (1.0 - q) ** 2
            second = 2.0 * U * q / (1.0 - q)
            T = G * P_J * J * min(first, second)
            if T <= max(_J_T_REL * H, eps_abs):
                return J, H, T, q, P_J, max(norms[:J + 1])
        J *= 2
    raise _plain(f"initial_state='periodic': no J in 64, 128, ..., 2**20 satisfies ||Phi^J||_2 < 1 and T(J) <= "
                 f"max(1e-3 H(J), eps_abs) (spec section 5.6); no accumulated-error bound E_x is established, so "
                 f"PERIODIC is refused (check (3d), flag F-10)")


@dataclass(frozen=True)
class _Periodic:
    """The PERIODIC initial state and its accumulated-error statement (spec section 5.6). SYNTHETIC. Private.

    x_star: x* = (I - Phi)^{-1} r0 (state at t0, 6.1 coordinates); r0: state at t_{k_p} reached from rest by method P
    over the cells 0 ... k_p - 1; Phi = e^{A T_hat}. Bounds (kind bound; each a sum / product of certified enclosures
    and closed forms): G, beta (over [0, T_hat], `_certified`), gamma (`_certified`), H, T, E_x; W_g (V s), e_u (V),
    delta1 (V) are the declared or closed-form inputs; kappa_p = ||(I - Phi)^{-1}||_2 (1/sigma_min by SVD),
    max_power_norm, q_J, P_J: numerical values of Phi (SVD); J: a count; eta_s: ESTIMATE (solve and expm roundoff).
    details: the 14-key read-only mapping of spec section 5.6, in the spec order."""
    x_star: np.ndarray
    r0: np.ndarray
    Phi: np.ndarray
    k_p: int
    T_hat: float
    G: float
    beta: float
    gamma: float
    W_g: float
    delta1: float
    e_u: float
    H: float
    T: float
    J: int
    q_J: float
    P_J: float
    kappa_p: float
    max_power_norm: float
    E_x: float
    eta_s: float
    eps_abs: float
    details: MappingProxyType


def _periodic_state(core, t, maps, part, start, *, U, e_u, eps_y):
    """PERIODIC initial state and E_x of spec section 5.6 (formula paragraph "Accumulated error", hold-term
    correction R6.2aP-01, revision 8 alignment). SYNTHETIC.

    * r0 = state at t_{k_p} from rest by method P over the cells 0 ... k_p - 1 (`_recurse` of the record's maps);
    * Phi = e^{A T_hat} (scipy expm of the 6.1 A, used unchanged); kappa_p = ||(I - Phi)^{-1}||_2 = 1/sigma_min(I - Phi)
      (SVD); x* = solve(I - Phi, r0); a numerically singular I - Phi (sigma_min = 0 or non-finite) is refused at (3d)
      without a reason key (flag F-L5-4);
    * G = int_0^{T_hat} ||e^{As}B||_2 ds and beta = sup_{[0, T_hat]} ||e^{As}B||_2 (flag F-4, R6.2aP8-07: over T_hat,
      the span actually propagated) and gamma = sup_{t>=0} ||C e^{At}||_2: the certified enclosures of section 5.1, read
      through `_certified` (CR-E2 consumers);
    * W_g = sum of D_p over the non-FOH parts of the first period (every part with g1 < t_{k_p}; an interval-level part
      that crosses t_{k_p} counts with its whole D_p, an upper value, flag F-L5-2), U = U_in = input_sup_v;
    * e_u = max over regular cells of Delta^2 K_cell/8 + input error bound (passed by the caller; F-3 empty max 0);
    * J, H(J), T(J) by `_periodic_J` with eps_abs = 1e-6 eps_y / gamma;
    * E_x = H + T + kappa_p (G e_u + beta W_g) (bound on ||x* - x_ref(t0)||_2, x_ref = the filter driven by the same
      configuration since -inf);
    * eta_s = 8 n eps_m kappa_p (kappa_p ||r0||_2 + ||x*||_2): ESTIMATE, added to output_error_estimate_v as gamma eta_s.
    Returns a _Periodic."""
    k_p = int(start.k_p)
    T_hat = float(start.T_hat)
    n = core.n
    r0 = _recurse(maps, np.zeros(n), stop=k_p)[k_p]
    Phi = np.array(_expm(core.A * T_hat), dtype=np.float64)
    M = np.eye(n) - Phi
    with np.errstate(all="ignore"):
        sv = np.linalg.svd(M, compute_uv=False)
    smin = float(np.min(sv)) if sv.size else math.nan
    if not (bool(np.isfinite(Phi).all()) and math.isfinite(smin) and smin > 0.0):
        raise _plain(f"initial_state='periodic': I - e^(A T_hat) is numerically singular (smallest singular value "
                     f"{smin!r}); no periodic state is formed (spec section 5.6, check (3d), flag F-L5-4)")
    kappa_p = 1.0 / smin
    x_star = np.linalg.solve(M, r0)
    if not bool(np.isfinite(x_star).all()):
        raise _plain("initial_state='periodic': the periodic state x* is not finite (spec section 5.6, check (3d))")
    G = _certified(core, "G", T_hat)
    beta = _certified(core, "beta", T_hat)
    gamma = _certified(core, "gamma")
    t_kp = float(t[k_p])
    W_g = math.fsum(p["D_p"] for p in part.parts if p["g1"] < t_kp)
    delta1 = float(start.delta1)
    eps_abs = _EPS_ABS_REL * eps_y / gamma
    J, H, T, q_J, P_J, mpn = _periodic_J(Phi, G, U, delta1, eps_abs)
    E_x = H + T + kappa_p * (G * e_u + beta * W_g)
    eta_s = _ETA_S_FACTOR * n * EPS_M * kappa_p * (kappa_p * float(np.linalg.norm(r0)) + float(np.linalg.norm(x_star)))
    details = MappingProxyType({"G": G, "beta": beta, "W_g": W_g, "delta1": delta1, "e_u": e_u, "H": H, "T": T,
                                "J": int(J), "kappa_p": kappa_p, "max_power_norm": mpn, "gamma": gamma, "E_x": E_x,
                                "eta_s": eta_s, "output_tolerance_v": eps_y})
    return _Periodic(x_star=_ro_arr(x_star), r0=_ro_arr(r0), Phi=_ro_arr(Phi), k_p=k_p, T_hat=T_hat, G=G, beta=beta,
                     gamma=gamma, W_g=W_g, delta1=delta1, e_u=e_u, H=H, T=T, J=int(J), q_J=q_J, P_J=P_J,
                     kappa_p=kappa_p, max_power_norm=mpn, E_x=E_x, eta_s=eta_s, eps_abs=eps_abs, details=details)


def _acceptance_periodic(eps_y, unmasked, other_total, per, terms):
    """Stage 4 for a PERIODIC start (spec section 5.6 "Acceptance", section 8 stage 4 exemption): accepted only if
    gamma (E_x + eta_s) + (the other terms of section 5.3) <= eps_y at every unmasked instant (accepting form; a NaN
    refuses). other_total: foh + gap + input bounds + roundoff + input estimate at each instant (the initial-state
    term of the stated total is replaced by its supremum gamma E_x, and gamma eta_s is the PERIODIC estimate). No
    unmasked instant -> "no_usable_instant". Refusal: ValueError whose details are the 14-key mapping WITHOUT a reason
    key; the message gives E_x, kappa_p, max_power_norm, J, H, T and names the largest term at the first unmasked
    instant where the stated total is largest (first NaN instant if any; "initial_state_error_bound_v" names the
    term gamma E_x)."""
    idx = np.flatnonzero(unmasked)
    if idx.size == 0:
        raise _no_usable("every instant is masked (spec section 5.3)")
    g_term = per.gamma * (per.E_x + per.eta_s)
    total = other_total + g_term
    tot = total[idx]
    if bool((tot <= eps_y).all()):
        return
    nan = np.flatnonzero(np.isnan(tot))
    k = int(idx[nan[0]]) if nan.size else int(idx[int(np.argmax(tot))])
    tv = [(name, float(arr[k])) for name, arr in terms]
    tv.insert(3, ("initial_state_error_bound_v", per.gamma * per.E_x))
    tv.append(("gamma_eta_s", per.gamma * per.eta_s))
    largest, lv = tv[0]
    for name, v in tv[1:]:
        if (math.isnan(v) and not math.isnan(lv)) or (not math.isnan(lv) and v > lv):
            largest, lv = name, v
    raise _refusal(f"PERIODIC acceptance (spec section 5.6): gamma (E_x + eta_s) + other terms = {float(total[k])!r} V "
                   f"at the unmasked instant index {k} exceeds output_tolerance_v = {eps_y!r} V; largest term: "
                   f"{largest} = {lv!r} V; E_x = {per.E_x!r}, kappa_p = {per.kappa_p!r}, max_power_norm = "
                   f"{per.max_power_norm!r}, J = {per.J}, H = {per.H!r}, T = {per.T!r} (state 2-norm, 6.1 "
                   f"coordinates)", per.details)


# ------------------------------------------------------------- dc_equilibrium core (section 5.6; layer 7 wires it)
def _start_dc_equilibrium(core, x, valid, e_in):
    """dc_equilibrium start of spec section 5.6 (core; `propagate` only, `field="difference"`; the non-CW and the
    configuration checks of (3d) and the history condition (3c) are layer 7). SYNTHETIC.

    u_DC = the median of the valid samples of the filtered field x (V); refused at (3d) without a reason key unless
    every valid sample is within 2 e_in of u_DC (accepting form, so a NaN refuses), e_in = nanmax
    `difference_error_bound_v` (V, passed by the caller). x0 = -A^{-1} B u_DC (A is invertible for every 6.1 design);
    the output at t0 is C x0 + D u_DC = H(0) u_DC. `initial_state_error_bound_v`(t) = ||C e^{A(t - t0)}||_2
    ||A^{-1}B||_2 2 e_in (`_initial_state_bound`). Returns a _StartSpec."""
    xs = np.asarray(x, dtype=np.float64)[np.asarray(valid, dtype=bool)]
    if xs.size == 0:
        raise _no_usable("dc_equilibrium: no valid sample")
    u_dc = float(np.median(xs))
    if not (math.isfinite(e_in) and e_in >= 0.0):
        raise _plain(f"dc_equilibrium: the input error bound e_in = {e_in!r} V is not a finite number >= 0 (check (3d))")
    with np.errstate(all="ignore"):
        ok = np.abs(xs - u_dc) <= 2.0 * e_in
    if not bool(ok.all()):
        raise _plain(f"dc_equilibrium: a valid sample lies farther than 2 e_in = {2.0 * e_in!r} V from u_DC = {u_dc!r} V; "
                     f"the field is not constant within its error bound (spec section 5.6, check (3d))")
    ainvb = np.linalg.solve(core.A, core.B)
    x0 = -ainvb * u_dc
    scale = float(np.linalg.norm(ainvb)) * (2.0 * e_in)
    return _StartSpec(mode=_START_DC, x0=_ro_arr(x0), dc_scale=scale, u_dc=u_dc, e_in=e_in)


# --------------------------------------------------------- period search core (section 5.6; layer 6 reads N_c,s)
def _is_integer_float(x):
    """Integer test of the period search (spec section 5.6): dist(x, Z) <= 64 eps_m max(1, x), x a float >= 0."""
    return abs(x - float(round(x))) <= _PERIOD_INT_TOL * EPS_M * max(1.0, x)


def _period_search(field, phase_model, n_c, rows, e_in):
    """Period search of spec section 5.6 (addendum 2 13.3, addendum 3 14.2, addendum 4 R6.3A-06), given the float
    values N_c,s of every segment s (carrier cycles per repetition; the caller forms them from the Stage 1 closed form,
    `_read_stage5`: fl(int_segment f dt) for the sawtooth and triangle segments; for SFCW [phi(t + T_rep) - phi(t)] /
    2 pi per step by phase convention, run-1 correction of flag F-L6-5) and the catalogue rows of the FILTERED field
    as (region, k_i, A_hat_i), region
    in "d", "u", "s" (m_i = 0, 1, 2). SYNTHETIC; a closed form, no enclosure.

    * difference field: k* = 1 for the 'vco' and 'reset' sawtooth phase models (other models: no period);
    * total field: the least k* in {1 ... 64} with k* N_c,s integer for every s when u rows exist and 2 k* N_c,s
      integer for every s when s rows exist (integer test `_is_integer_float` on fl(k N_c,s), fl(2k N_c,s); flag
      F-L5-6: the 2k test uses max(1, 2k N_c,s));
    * delta1 = sum_i |k_i| A_hat_i 2 pi max_s dist(k* m_i N_c,s, Z) + 2 e_in (V): the residual below the integer
      threshold is not discarded.
    Returns a PeriodInfo (k_star None, delta1 None and the label "no period found with k <= 64" when none; that label
    is not a claim of aperiodicity). CW has no repetition period: `_periodic_cw_refusal`."""
    n_c = tuple(float(v) for v in n_c)
    regions = {r for r, _k, _a in rows}
    k_star = None
    if field == "difference":
        if phase_model in ("vco", "reset"):
            k_star = 1
    else:
        for k in range(1, _PERIOD_K_MAX + 1):
            ok = True
            for N in n_c:
                if "u" in regions and not _is_integer_float(float(k) * N):
                    ok = False
                    break
                if "s" in regions and not _is_integer_float(float(2 * k) * N):
                    ok = False
                    break
            if ok:
                k_star = k
                break
    if k_star is None:
        return PeriodInfo(k_star=None, label=_period_label(None), n_c=n_c, delta1=None)
    m_of = {"d": 0, "u": 1, "s": 2}
    terms = []
    for region, k_i, A_i in rows:
        m_i = m_of[region]
        worst = 0.0
        for N in n_c:
            x = float(k_star * m_i) * N
            worst = max(worst, abs(x - float(round(x))))
        terms.append(abs(k_i) * A_i * 2.0 * math.pi * worst)
    delta1 = math.fsum(terms) + 2.0 * e_in
    return PeriodInfo(k_star=k_star, label=_period_label(k_star), n_c=n_c, delta1=delta1)


def _periodic_cw_refusal():
    """PERIODIC for a CW waveform (spec section 5.6, R6.2aP-11; check (3d), no reason key): CW has no repetition
    period; the message names "dc_equilibrium"."""
    return _plain("initial_state='periodic' is refused for a CW waveform: CW has no repetition period; for a constant "
                  "difference field use initial_state='dc_equilibrium' (spec section 5.6, check (3d))")


def _no_period_refusal(info):
    """PERIODIC without a period found by the search (spec section 5.6; check (3d), no reason key)."""
    return _plain(f"initial_state='periodic': {info.label} (spec section 5.6 period search; not a claim of "
                  f"aperiodicity); check (3d)")


@dataclass(frozen=True)
class _SamplesEval:
    """Method P and the section 5.3 rows on one (possibly truncated) record of `propagate_samples`. Private.

    Bound quantities (kind bound, V): foh (scalar), gap (array), inp (scalar), init (array); estimate: roundoff
    (scalar). The masks are those of the interval-level parts passed in (`_zero_interval_masks`)."""
    t: np.ndarray
    valid: np.ndarray
    part: object
    X: np.ndarray
    y: np.ndarray
    foh: float
    gap: np.ndarray
    inp: float
    init: np.ndarray
    roundoff: float
    gap_masked: np.ndarray
    memory_masked: np.ndarray
    guards: tuple
    evaluations: MappingProxyType
    expm_calls: int
    distinct_widths: int
    Gamma: float
    x0: np.ndarray
    per: object
    ce_check: object


def _samples_evaluate(a, core, t, u, valid, intervals, extra_boundaries, scale, start):
    """(3d) checks, method P, the section 5.3 rows and the interval masks on the record (t, u, valid). SYNTHETIC.

    intervals: interval-level parts (_ZeroInterval) in the order zero intervals, then reconstruction intervals;
    extra_boundaries: boundary instants that join the boundary list without forming a part here (the ends of zero
    intervals that lie wholly after a truncated record, `mask_to_end`); scale: the delta_b scale (record span, s);
    start: the _StartSpec (layer 5). Order: the delta_b precondition and the enclosure passes ((3d), no fixed order
    inside (3d); PERIODIC adds the e^{As}B pass over T_hat and the gamma pass, in the section 5.1 item 6 order), then
    the PERIODIC state (r0 from rest by method P over the first k_p cells, x*, E_x; its (3d) refusals), then method P
    from x0. Every certified quantity is read through `_certified` (h1_upper, hsup_upper; G, beta, gamma inside
    `_periodic_state`; CR-E2)."""
    periodic = start.mode == _START_PERIODIC
    guards = _guards(tuple(a.boundaries) + tuple(extra_boundaries), intervals, scale)
    _check_precondition(t, valid, guards)                                  # (3d) delta_b precondition
    evaluations = _enclosure_passes(core, hsp=True, gb_T_p=(start.T_hat if periodic else None),
                                    gamma=periodic)                        # (3d) enclosure_resource_limit
    h1 = _certified(core, "h1_upper")
    hsup = _certified(core, "hsup_upper")
    part = _build_partition(t, valid, guards, intervals, a.input_sup_v, a.input_lipschitz_v_per_s)
    maps = _affine_maps(core, t, u, part)
    per = None
    if periodic:
        m = _foh_max(t, part.category, a.curvature_v_per_s2)
        e_u = (0.0 if m is None else m) + a.input_error_bound_v           # input-level (R6.3A-09); F-3 empty max 0
        per = _periodic_state(core, t, maps, part, start, U=a.input_sup_v, e_u=e_u, eps_y=a.eps_y)
        x0 = per.x_star
    else:
        x0 = start.x0
    X = _recurse(maps, x0)
    D = core.D
    y = X @ core.C + D * np.where(valid, u, 0.0)
    foh = _foh_bound(h1, t, part.category, a.curvature_v_per_s2)
    gap = _gap_bound(core, t, part.parts, hsup, h1,
                     open_hi=frozenset((iv.g1, iv.g2) for iv in intervals if iv.open_hi))
    inp = (h1 + abs(D)) * a.input_error_bound_v
    init, ce_check = _initial_state_bound(core, t, start, per)            # REST: 0 (x0 = 0 is the stated state)
    Gamma = float(core.F.conditioning["cancellation_factor"])
    xn = np.linalg.norm(X[valid], axis=1)
    s_y = max(float(np.max(np.abs(y[valid]))), abs(D) * float(np.max(np.abs(u[valid]))),
              float(np.linalg.norm(core.C)) * float(np.max(xn)))
    roundoff = _ROUNDOFF_FACTOR * EPS_M * Gamma * s_y
    gap_masked, memory_masked = _zero_interval_masks(core, t, valid, intervals, a.eps_y)
    return _SamplesEval(t=t, valid=valid, part=part, X=X, y=y, foh=foh, gap=gap, inp=inp, init=init,
                        roundoff=roundoff, gap_masked=gap_masked, memory_masked=memory_masked, guards=guards,
                        evaluations=evaluations, expm_calls=maps.expm_calls, distinct_widths=maps.distinct_widths,
                        Gamma=Gamma, x0=_ro_arr(x0), per=per, ce_check=ce_check)


def _cell_counts(category, extra_undefined=0):
    """`cell_counts` (spec section 6; container flag F-7): regular, hold, zero (zero parts and cells wholly inside a
    zero interval), undefined (cells of the reconstruction intervals, plus every later cell under `mask_to_end`)."""
    return MappingProxyType({"regular": int((category == _CELL_REGULAR).sum()),
                             "hold": int((category == _CELL_HOLD).sum()),
                             "zero": int(((category == _CELL_ZERO) | (category == _CELL_FILL)).sum()),
                             "undefined": int((category == _CELL_UNDEFINED).sum()) + int(extra_undefined)})


def _samples_stage3(a, s2):
    """Stage 3 and stage 4 of `propagate_samples` (spec section 8 total order; sections 5.2-5.7). SYNTHETIC.

    Order: N = 1 -> "no_usable_instant" ((3b) before (3a), N = 1 rule); classification (section 5.7 (5)); blocks and
    reconstruction intervals; (3a) policy "refuse" with any reconstruction interval -> "undefined_input"; (3b) early
    "no_usable_instant" (fewer than two valid samples to propagate: before a1 under "mask_to_end" with a
    reconstruction interval, in the whole record otherwise); (3c) the history condition H of a PERIODIC start (reduced to
    condition (a): no configuration); (3d) the delta_b precondition and the enclosure pass; method P and the bound rows; (3e)
    late "no_usable_instant" of "declared_bound" (no unmasked instant); stage 4 acceptance. Returns a FilteredIF."""
    rec = s2.record
    if rec.single_instant:
        raise _no_usable("the record has one instant (N = 1 rule of spec section 8; check (3b))")
    t = rec.t_s
    u = s2.u_v
    N = rec.N
    und_arg = s2.undefined_mask if a.undefined_form == "mask" else a.undefined
    cls, flags = _classify_samples_causes(t, u, s2.uncertain, a.undefined_form, und_arg)
    declared = a.undefined if a.undefined_form == "intervals" else ()
    us = _undefined_structure(t, cls, flags, declared=declared, per_block=False)
    valid = cls == _CLASS_VALID
    policy = a.undefined_input_policy
    has_ri = len(us.intervals) > 0
    # (3a)
    if has_ri and policy == "refuse":
        raise _undefined_input_refusal(t, us, policy, None)
    # (3b)
    if has_ri and policy == "mask_to_end":
        if int(valid[:us.a1].sum()) < 2:
            raise _no_usable(f"undefined_input_policy='mask_to_end' with a1 = {us.a1}: fewer than two valid samples "
                             f"before a1 to propagate (check (3b))")
    elif int(valid.sum()) < 2:
        raise _no_usable("fewer than two valid samples to propagate (check (3b))")
    # (3c) history condition H (spec section 5.6): propagate_samples evaluates it only for the start that infers a
    # history ("periodic"), and there H reduces to (a) (no configuration, no predicted window)
    if a.initial_state == _START_PERIODIC:
        _history_condition(t, us, a.initial_state, policy)
    # (3d) and later
    if a.initial_state == _START_PERIODIC:
        T_p, delta1, per_prov = a.periodic
        start = _start_periodic(t, T_p, delta1, per_prov)                  # (3d) record shorter / grid alignment
    core = _filter_core(a.F)
    if a.initial_state == _START_REST:
        start = _start_rest(core.n)
    elif a.initial_state == _START_EXPLICIT:
        start = _start_explicit(a.x0, a.provenance, a.x0_bound_v)
    U_in = a.input_sup_v
    zero_ivs = tuple(_ZeroInterval(g1, g2, U_in, _PART_ZERO, True, _CELL_FILL) for g1, g2 in a.zero_intervals)
    if not has_ri:
        return _samples_branch_plain(a, core, t, u, cls, valid, start, zero_ivs)
    if policy == "mask_to_end":
        return _samples_branch_mask_to_end(a, core, t, u, cls, valid, start, zero_ivs, us)
    return _samples_branch_declared(a, core, t, u, cls, valid, start, zero_ivs, us)


_SAMPLES_TERM_NAMES = ("foh_error_bound_v", "gap_error_bound_v", "input_error_bound_v", "initial_state_error_bound_v",
                       "roundoff_estimate_v", "input_error_estimate_v")


def _samples_branch_plain(a, core, t, u, cls, valid, start, zero_ivs):
    """A record without a reconstruction interval (any policy; the policy does not apply): the layer-3 path, and the
    only path a PERIODIC start reaches (a reconstruction interval fails H at (3c), or "refuse" at (3a))."""
    N = int(t.shape[0])
    span = float(t[-1]) - float(t[0])
    ev = _samples_evaluate(a, core, t, u, valid, zero_ivs, (), span, start)
    foh_v = np.full(N, ev.foh)
    inp_v = np.full(N, ev.inp)
    out_bound = foh_v + ev.gap + inp_v + ev.init
    total_dev = out_bound + 0.0                         # no bounded constituent: sum_r B_r is empty
    roundoff_v = np.full(N, ev.roundoff)
    inp_est = np.zeros(N)
    out_est = roundoff_v + inp_est
    per = ev.per
    if per is not None:
        out_est = out_est + per.gamma * per.eta_s       # PERIODIC: eta_s through gamma (ESTIMATE, section 5.6)
    input_masked = ~valid
    masked = input_masked | ev.gap_masked | ev.memory_masked
    output = np.where(masked, math.nan, ev.y)
    if per is None:
        _acceptance(a.eps_y, ~masked, out_bound + out_est,
                    tuple(zip(_SAMPLES_TERM_NAMES, (foh_v, ev.gap, inp_v, ev.init, roundoff_v, inp_est))))
    else:
        other = foh_v + ev.gap + inp_v + roundoff_v + inp_est
        _acceptance_periodic(a.eps_y, ~masked, other, per,
                             (("foh_error_bound_v", foh_v), ("gap_error_bound_v", ev.gap),
                              ("input_error_bound_v", inp_v), ("roundoff_estimate_v", roundoff_v),
                              ("input_error_estimate_v", inp_est)))
    return _samples_result(
        a, core, t, cls, start, ev, output=output, final_state=ev.X[-1], foh_v=foh_v, gap=ev.gap, inp_v=inp_v,
        init=ev.init, out_bound=out_bound, total_dev=total_dev, roundoff_v=roundoff_v, inp_est=inp_est,
        out_est=out_est, input_masked=input_masked, gap_masked=ev.gap_masked, memory_masked=ev.memory_masked,
        masked=masked, intervals=zero_ivs, counts=_cell_counts(ev.part.category), state_norm_max=float(
            np.max(np.linalg.norm(ev.X, axis=1))), undefined_intervals=(), undefined_dev_v=None,
        policy_note="", policy_provenance=MappingProxyType({"applied": False}), span=span)


def _samples_branch_mask_to_end(a, core, t, u, cls, valid, start, zero_ivs, us):
    """Policy "mask_to_end" with at least one reconstruction interval (spec section 5.7 (4)).

    The state is propagated up to the valid sample before a1 and not further: method P, the precondition, the bound
    rows and the masks are evaluated on the record truncated at a1 - 1 (delta_b scale = its span, flag F-L4-4), so
    every field at k < a1 equals that of the same call on the truncated record. Zero intervals that start before
    t_{a1-1} are parts of the truncated record; the ends of the later ones still join the boundary list (their guards
    are clipped to the truncated record). For k >= a1: output_v NaN, memory_masked True, gap_error_bound_v,
    output_error_bound_v and total_deviation_bound_v +inf (residual_bound_v is empty for propagate_samples);
    foh_error_bound_v and input_error_bound_v keep the values of the propagated input; final_state all NaN."""
    N = int(t.shape[0])
    a1 = int(us.a1)
    tp = t[:a1]
    up = u[:a1]
    vp = valid[:a1]
    t_last_p = float(tp[-1])
    span_p = t_last_p - float(tp[0])
    z_in = tuple(iv for iv in zero_ivs if iv.g1 < t_last_p)
    z_out_ends = tuple(e for iv in zero_ivs if not iv.g1 < t_last_p for e in (iv.g1, iv.g2))
    ev = _samples_evaluate(a, core, tp, up, vp, z_in, z_out_ends, span_p, start)
    foh_v = np.full(N, ev.foh)
    inp_v = np.full(N, ev.inp)
    gap = np.full(N, math.inf)
    gap[:a1] = ev.gap
    # REST: 0; EXPLICIT with eta: ||C e^{A(t - t0)}||_2 eta at every instant of the full record (pointwise modal
    # evaluation: the values at k < a1 equal ev.init bitwise; t0 is the same instant)
    init, _ = _initial_state_bound(core, t, start, None)
    out_bound = np.full(N, math.inf)
    out_bound[:a1] = foh_v[:a1] + ev.gap + inp_v[:a1] + ev.init
    total_dev = out_bound + 0.0                         # +inf + 0 = +inf for k >= a1
    roundoff_v = np.full(N, ev.roundoff)
    inp_est = np.zeros(N)
    out_est = roundoff_v + inp_est
    input_masked = ~valid
    gap_full = _interval_gap_mask(t, valid, [(iv.g1, iv.g2) for iv in zero_ivs] + [(r.g1, r.g2) for r in us.intervals])
    gap_masked = gap_full.copy()
    gap_masked[:a1] = ev.gap_masked
    memory_masked = np.ones(N, dtype=bool)
    memory_masked[:a1] = ev.memory_masked
    masked = input_masked | gap_masked | memory_masked
    output = np.full(N, math.nan)
    output[:a1] = np.where(masked[:a1], math.nan, ev.y)
    _acceptance(a.eps_y, ~masked, out_bound + out_est,
                tuple(zip(_SAMPLES_TERM_NAMES, (foh_v, gap, inp_v, init, roundoff_v, inp_est))))
    t_a1 = float(t[a1])
    note = (f" Policy mask_to_end (spec section 5.7 (4)) applied: {len(us.intervals)} reconstruction interval(s); a1 "
            f"= {a1}, t_s[a1] = {t_a1!r} s. The state is propagated up to t_s[a1 - 1] only. For every k >= a1 output_v "
            f"is NaN and memory_masked is True, and gap_error_bound_v, output_error_bound_v, residual_bound_v and "
            f"total_deviation_bound_v are +inf (no bound is established there); foh_error_bound_v and "
            f"input_error_bound_v describe the input propagated before a1. final_state is not defined (all NaN): a "
            f"state that has passed an undefined input carries no guarantee, and the state at t_s[a1 - 1] is not the "
            f"state at the end of the record. For k < a1 every field equals that of the same call on the record "
            f"truncated at a1 - 1 (delta_b scale = the span of that truncated record).")
    prov = MappingProxyType({"applied": True, "policy": "mask_to_end", "reconstruction_intervals": len(us.intervals),
                             "a1": a1, "t_a1_s": t_a1, "propagated_instants": a1,
                             "delta_b_scale_s": span_p})
    return _samples_result(
        a, core, t, cls, start, ev, output=output, final_state=np.full(core.n, math.nan), foh_v=foh_v, gap=gap,
        inp_v=inp_v, init=init, out_bound=out_bound, total_dev=total_dev, roundoff_v=roundoff_v, inp_est=inp_est,
        out_est=out_est, input_masked=input_masked, gap_masked=gap_masked, memory_masked=memory_masked, masked=masked,
        intervals=zero_ivs, counts=_cell_counts(ev.part.category, extra_undefined=N - a1),
        state_norm_max=float(np.max(np.linalg.norm(ev.X, axis=1))),
        undefined_intervals=tuple(r.record for r in us.intervals), undefined_dev_v=None, policy_note=note,
        policy_provenance=prov, span=span_p)


def _samples_branch_declared(a, core, t, u, cls, valid, start, zero_ivs, us):
    """Policy "declared_bound" with at least one reconstruction interval (spec section 5.7 (4); section 5.3).

    dev_G = max(U, U_all), U = declared_bound_v (ASSUMED caller statement |v| <= U on every reconstruction interval;
    never derived from the samples), U_all = input_sup_v (propagate_samples). Each reconstruction interval G = [g1, g2]
    is one interval-level part of kind "undefined" with dev_p = dev_G and D_p = D_G = dev_G (g2 - g1); the state is
    propagated through G with zero input (cells wholly inside G, category "undefined"); its contribution W_G(t) of
    section 5.3 enters gap_error_bound_v at every instant (0 for t <= g1). g1, g2 are sampling instants, not
    boundaries (no guard, no precondition against them). Valid samples strictly inside G are gap_masked; instants at
    or after g2 are memory_masked while m(t) = sum dev Theta_bar(t - g2) (zero intervals with dev = input_sup_v
    included) is not <= eps_y/2. (3e): no unmasked instant -> "no_usable_instant". final_state is finite only if the
    last sample is valid and not memory_masked."""
    N = int(t.shape[0])
    U = a.declared_bound_v
    dev_G = max(U, a.input_sup_v)
    recon_ivs = tuple(_ZeroInterval(r.g1, r.g2, dev_G, _PART_UNDEFINED, False, _CELL_UNDEFINED) for r in us.intervals)
    span = float(t[-1]) - float(t[0])
    intervals = zero_ivs + recon_ivs                    # reconstruction intervals last (their cells count "undefined")
    ev = _samples_evaluate(a, core, t, u, valid, intervals, (), span, start)
    foh_v = np.full(N, ev.foh)
    inp_v = np.full(N, ev.inp)
    out_bound = foh_v + ev.gap + inp_v + ev.init
    total_dev = out_bound + 0.0
    roundoff_v = np.full(N, ev.roundoff)
    inp_est = np.zeros(N)
    out_est = roundoff_v + inp_est
    input_masked = ~valid
    masked = input_masked | ev.gap_masked | ev.memory_masked
    output = np.where(masked, math.nan, ev.y)
    # (3e): the late "no usable instant" of declared_bound (no instant released), before the acceptance inequality
    if not bool((~masked).any()):
        raise _no_usable("undefined_input_policy='declared_bound': no instant is released (every instant is masked; "
                         "check (3e))")
    _acceptance(a.eps_y, ~masked, out_bound + out_est,
                tuple(zip(_SAMPLES_TERM_NAMES, (foh_v, ev.gap, inp_v, ev.init, roundoff_v, inp_est))))
    final_ok = bool(valid[-1]) and not bool(ev.memory_masked[-1])
    if final_ok:
        final_state = ev.X[-1]
        why = "final_state is the state reached with the reconstructed input at t_s[-1] (valid and not memory_masked)."
    else:
        final_state = np.full(core.n, math.nan)
        why = ("final_state is not defined (all NaN): the last sample is "
               + ("not valid" if not bool(valid[-1]) else "memory_masked")
               + ", so no stated bound holds there for an EXPLICIT continuation.")
    note = (f" Policy declared_bound (spec section 5.7 (4)) applied to {len(us.intervals)} reconstruction "
            f"interval(s): declared_bound_v = U = {U!r} V (provenance {a.declared_bound_provenance!r}) is the caller's "
            f"statement |v(s)| <= U on every reconstruction interval (ASSUMED; never derived from the samples). "
            f"dev_G = max(U, U_all) = {dev_G!r} V with U_all = input_sup_v; each reconstruction interval is one "
            f"interval-level part of kind 'undefined' (dev_G, D_G = dev_G (g2 - g1)), propagated with zero input; "
            f"instants at or after its end are memory_masked while the memory term exceeds eps_y/2. " + why)
    prov = MappingProxyType({"applied": True, "policy": "declared_bound",
                             "reconstruction_intervals": len(us.intervals),
                             "declared_bound_v": U, "declared_bound_provenance": a.declared_bound_provenance,
                             "U_all_v": a.input_sup_v, "dev_G_v": dev_G, "status": "ASSUMED (caller declaration)"})
    return _samples_result(
        a, core, t, cls, start, ev, output=output, final_state=final_state, foh_v=foh_v, gap=ev.gap, inp_v=inp_v,
        init=ev.init, out_bound=out_bound, total_dev=total_dev, roundoff_v=roundoff_v, inp_est=inp_est,
        out_est=out_est, input_masked=input_masked, gap_masked=ev.gap_masked, memory_masked=ev.memory_masked,
        masked=masked, intervals=intervals, counts=_cell_counts(ev.part.category),
        state_norm_max=float(np.max(np.linalg.norm(ev.X, axis=1))),
        undefined_intervals=tuple(r.record for r in us.intervals), undefined_dev_v=dev_G, policy_note=note,
        policy_provenance=prov, span=span)


def _initial_state_note(start, per):
    """The `validity_note` sentences of the initial state (spec sections 5.6, 6). Empty for REST."""
    if start.mode == _START_EXPLICIT:
        s = (" Initial state EXPLICIT: x0 (provenance " + repr(start.provenance) + ") is the caller's statement about "
             "the state at t_s[0] in the 6.1 realization coordinates (ASSUMED); it needs no history.")
        if start.eta is None:
            s += (" No x0_bound_v was declared: no initial-state error is bounded (initial_state_error_bound_v is 0 and "
                  "the stated bounds hold only if x0 is the true state).")
        else:
            s += (f" x0_bound_v = eta = {start.eta!r} (ASSUMED caller statement ||x0 - x_true||_2 <= eta): "
                  f"initial_state_error_bound_v(t) = ||C e^(A (t - t0))||_2 eta, evaluated pointwise in the modal form "
                  f"of the 6.1 realization (a value at each instant, not an enclosure).")
        return s
    if start.mode == _START_PERIODIC:
        return (f" Initial state PERIODIC: T_p = {start.T_p!r} s and delta1 = {start.delta1!r} V are the caller's "
                f"declarations (provenance {start.provenance!r}; ASSUMED); the aligned period is T_hat = fl(t_s[k_p] - "
                f"t_s[0]) = {start.T_hat!r} s with k_p = {start.k_p}; the residual |T_hat - T_p| <= 4 ulp(T_p) is a "
                f"floating-point evaluation limit (spec section 2), not enclosed. x* = (I - e^(A T_hat))^(-1) r0 with r0 "
                f"the state reached from rest at t_s[k_p] by method P. E_x = H + T + kappa_p (G e_u + beta W_g) = "
                f"{per.E_x!r} (6.1 state 2-norm) bounds ||x* - x_ref(t0)||_2 for the reference filter driven by the "
                f"same configuration since -inf, with G, beta over [0, T_hat] and gamma the certified enclosures of "
                f"spec section 5.1; initial_state_error_bound_v(t) = ||C e^(A (t - t0))||_2 E_x (pointwise modal "
                f"value). eta_s = {per.eta_s!r} (solve and expm roundoff) is an ESTIMATE, added to "
                f"output_error_estimate_v as gamma eta_s. Acceptance: gamma (E_x + eta_s) + the other terms <= "
                f"output_tolerance_v at every unmasked instant.")
    return ""


def _initial_state_provenance(start, per, ev):
    """The "initial_state" entry of `provenance` (kinds stated; container flag F-7)."""
    out = {"mode": start.mode}
    if start.mode == _START_EXPLICIT:
        out.update({"x0_provenance": start.provenance, "x0_bound_v": start.eta, "status": "ASSUMED (caller statement)"})
    elif start.mode == _START_PERIODIC:
        out.update({"period_s": start.T_p, "delta1_v": start.delta1, "period_provenance": start.provenance,
                    "status": "ASSUMED (caller declaration)", "k_p": start.k_p, "T_hat_s": start.T_hat,
                    "q_J": per.q_J, "P_J": per.P_J, "eps_abs_v": per.eps_abs,
                    "kinds": MappingProxyType({"G": "bound", "beta": "bound", "gamma": "bound", "H": "bound",
                                               "T": "bound", "E_x": "bound", "W_g": "declared/closed form",
                                               "e_u": "bound", "delta1": "declared", "kappa_p": "value (SVD)",
                                               "max_power_norm": "value (SVD)", "J": "count",
                                               "eta_s": "estimate"})})
    if ev.ce_check is not None:
        out["ce_norm_crosscheck"] = ev.ce_check
    return MappingProxyType(out)


def _samples_result(a, core, t, cls, start, ev, *, output, final_state, foh_v, gap, inp_v, init, out_bound, total_dev,
                    roundoff_v, inp_est, out_est, input_masked, gap_masked, memory_masked, masked, intervals, counts,
                    state_norm_max, undefined_intervals, undefined_dev_v, policy_note, policy_provenance, span):
    """Indicators of section 5.5 and the FilteredIF of `propagate_samples` (every array read-only). SYNTHETIC.
    Initial-state fields (spec section 6): initial_state = the x0 used (REST zeros, EXPLICIT the caller's x0, PERIODIC
    x*); initial_state_mode; initial_state_provenance (EXPLICIT: the x0 provenance; PERIODIC: the period provenance,
    flag F-L5-9); initial_state_bound_v (eta of x0_bound_v, or None); PERIODIC: kappa_p, max_power_norm, gamma, E_x, J,
    H, T equal to the entries of periodic_details (the same objects); None otherwise."""
    U_in = a.input_sup_v
    tau = _tau_mem(core, U_in, a.eps_y)
    warm, reset = _indicators_samples(t, tau, a.boundaries, intervals)
    per = ev.per
    pd = per.details if per is not None else None
    provenance = MappingProxyType({
        "entry_point": "propagate_samples", "input_provenance": "samples", "label": LABEL,
        "specification": "docs/reviews/6.2a_if_propagation_preregistration.md, revision 8 + section 22.10",
        "filter": core.design, "realization": "fmcwsim.if_filter.state_space (D6.1-10), used unchanged",
        "declared_inputs": MappingProxyType({"input_sup_v": U_in, "input_lipschitz_v_per_s": a.input_lipschitz_v_per_s,
                                             "curvature_v_per_s2": ("per-cell array" if isinstance(
                                                 a.curvature_v_per_s2, np.ndarray) else a.curvature_v_per_s2),
                                             "input_error_bound_v": a.input_error_bound_v,
                                             "status": "ASSUMED (caller declarations)"}),
        "delta_b_scale_s": span, "boundaries": len(ev.guards), "zero_intervals": len(a.zero_intervals),
        "expm_calls": ev.expm_calls, "distinct_widths": ev.distinct_widths,
        "cancellation_factor": ev.Gamma, "undefined_input_policy": a.undefined_input_policy,
        "undefined_inputs": policy_provenance, "initial_state": _initial_state_provenance(start, per, ev)})
    return FilteredIF(
        t_s=t, output_v=_ro_arr(output), initial_state=_ro_arr(ev.x0), final_state=_ro_arr(final_state),
        foh_error_bound_v=_ro_arr(foh_v), gap_error_bound_v=_ro_arr(gap), input_error_bound_v=_ro_arr(inp_v),
        initial_state_error_bound_v=_ro_arr(init), output_error_bound_v=_ro_arr(out_bound),
        residual_bound_v=MappingProxyType({}), total_deviation_bound_v=_ro_arr(total_dev), memory_horizon_s=tau,
        roundoff_estimate_v=_ro_arr(roundoff_v), input_error_estimate_v=_ro_arr(inp_est),
        output_error_estimate_v=_ro_arr(out_est), masked=_ro_arr(masked, bool), input_masked=_ro_arr(input_masked, bool),
        gap_masked=_ro_arr(gap_masked, bool), memory_masked=_ro_arr(memory_masked, bool),
        warm_up=_ro_arr(warm, bool), reset_memory=_ro_arr(reset, bool), sample_class=_ro_arr(cls, np.int64),
        ledger=(), field=None, input_provenance="samples", initial_state_mode=start.mode,
        initial_state_provenance=start.provenance, initial_state_bound_v=start.eta,
        kappa_p=None if pd is None else pd["kappa_p"], max_power_norm=None if pd is None else pd["max_power_norm"],
        gamma=None if pd is None else pd["gamma"], E_x=None if pd is None else pd["E_x"],
        J=None if pd is None else pd["J"], H=None if pd is None else pd["H"], T=None if pd is None else pd["T"],
        periodic_details=pd, undefined_intervals=undefined_intervals, enclosure_evaluations=ev.evaluations,
        undefined_input_policy=a.undefined_input_policy, declared_bound_v=a.declared_bound_v,
        declared_bound_provenance=a.declared_bound_provenance, undefined_dev_v=undefined_dev_v, cell_counts=counts,
        parts=ev.part.parts, state_norm_max=state_norm_max, residual_refusal_disabled=False,
        section_order=core.section_order,
        validity_note=_SAMPLES_VALIDITY_NOTE + policy_note + _initial_state_note(start, per), provenance=provenance,
        enclosure_basis=_filtered_enclosure_basis(empty_fields=("residual_bound_v",)))


# ================================ layer 6: Stage 5 reading, constituent catalogue (4.3), residual evaluator (5.4)
_DELAY_MODELS = ("exact", "first_order", "stop_and_hop")
_ANTENNA_LAWS = ("constant_gain", "constant_aperture")
_J_F_MAX = 4096              # section 5.4: J_F <= 4096, otherwise refusal
_J_F_REL = 1.0e-3            # section 5.4: tail_F(t1) <= 1e-3 x explicit part at t1
_J_F_EPS_REL = 1.0e-6        # section 5.4: or tail_F(t1) <= 1e-6 eps_u when eps_u is finite
_FAMILY_L = "L"
_FAMILY_UNDEFINED = "undefined"
_HISTORY_REST = "rest"            # Theorem U-C from t0 = t_s[0] (both entry points)
_HISTORY_WHOLE_PAST = "whole_past"  # Theorem U-C-infinity (propagate only, after H of section 5.6 holds)
_BOUNDED_REGIONS = ("u", "s")     # regions bounded by Theorem U for the difference field (section 5.4)
_STOP_HOP_M_SPAN = 3              # labels m examined around the continuous estimate ('stop_and_hop' E_i superset)
_TWO_PI = 2.0 * math.pi


class _Stage5View:
    """The values that layer 6 reads from a Stage 5 result (spec sections 4.1, 4.3, 7.1 (1)). SYNTHETIC. Private.

    Read by attribute and item access only (never `isinstance` or `dataclasses.fields` on the result or a
    sub-result): `result.config` and the `*Config` objects below it (waveform, targets, delay model, antenna, chain,
    mixer, iq), and the closed list of section 7.1 (1): `signal.targets.delays` (DelayConfig), `voltage_conversion` and
    `sum_to_difference_ratio` (real: `signal.targets`; I/Q: `signal.targets.i_branch`), `signal.targets.gain_error`,
    `signal.leakage` (LeakageConfig: paths[j].amplitude_v, feedthrough[q].voltage_ratio) and `signal.leakage_delay_s`
    (P,). EIRP is the configuration-derived scalar `stage3.build_chain().budget().eirp` (W), the value Stage 3 uses.
    No per-instant array other than the instants is read (the instants are read by the caller)."""
    __slots__ = ("c", "waveform", "wkind", "phase_model", "f_min", "f_max", "S", "T_rep", "T_c", "T_step",
                 "seg_min", "offsets", "gen_period", "n_c", "delay_model", "law", "p", "targets", "R_M", "G_tot",
                 "q_m", "q_p", "G_r", "f_ref", "eirp", "tau_rx", "tau_lo", "g", "rho", "branches", "A_LO",
                 "leaks", "feeds", "architecture")


def _read_stage5(result):
    """Builds the _Stage5View of `result` (attribute / item access only; section 7.1). Raises a ValueError without a
    reason key for a waveform, delay model or antenna law outside spec section 4.3."""
    v = _Stage5View()
    cfg5 = result.config
    cfg4 = cfg5.stage4
    cfg3 = cfg4.stage3
    w = cfg3.waveform                     # a Stage 1 Waveform inside Stage3Config (configuration, not a sub-result)
    v.waveform = w
    v.c = float(cfg3.c)
    if isinstance(w, _wf.LinearFMWaveform):
        wc = w.cfg
        v.wkind = "sawtooth" if wc.waveform == "sawtooth" else "triangle"
        v.f_min, v.f_max, v.S = float(wc.f0), float(wc.f_max), float(wc.slope)
        v.T_rep, v.T_c, v.T_step = float(wc.T_rep), float(wc.Tc), None
        v.seg_min = float(_wf.shortest_segment(wc))
        v.offsets = (0.0, v.T_c) if v.T_c < v.T_rep else (0.0,)
        v.gen_period = v.T_rep
        f0, Tc = float(wc.f0), float(wc.Tc)
        if v.wkind == "sawtooth":
            n_c = [f0 * Tc + 0.5 * v.S * Tc * Tc]
            if float(wc.T_idle) > 0.0:
                n_c.append(f0 * float(wc.T_idle))
        else:
            up = f0 * Tc + 0.5 * float(wc.B) * Tc
            n_c = [up, up]
        v.n_c = tuple(n_c)
        default_pm = "vco"
    elif isinstance(w, _wf.SteppedFrequencyWaveform):
        v.wkind = "sfcw"
        v.f_min, v.f_max, v.S = float(w.f_min), float(w.f_max), 0.0
        v.T_rep, v.T_c, v.T_step = float(w.T_rep), None, float(w.T_step)
        v.seg_min = v.T_step
        v.offsets = (0.0,)
        v.gen_period = v.T_step
        v.n_c = None                      # formed below, after the phase convention is resolved (run-1 correction)
        default_pm = "continuous"
    elif isinstance(w, _wf.CWWaveform):
        v.wkind = "cw"
        v.f_min, v.f_max, v.S = float(w.f_min), float(w.f_max), 0.0
        v.T_rep, v.T_c, v.T_step = math.inf, None, None
        v.seg_min = None
        v.offsets = ()
        v.gen_period = None
        v.n_c = ()
        default_pm = "vco"
    else:
        raise _plain("waveform outside spec section 4.3 (sawtooth, triangle, SFCW or CW Stage 1 waveform)")
    v.phase_model = default_pm if cfg3.phase_model is None else cfg3.phase_model
    if v.wkind == "sfcw":
        # N_c,s = carrier cycles per repetition of step s = [phi(t + T_rep) - phi(t)] / 2 pi at a point of dwell s
        # (spec section 5.6; addendum 2 review, Verification 4; Stage 1 SteppedFrequencyWaveform periodicity rule),
        # by phase convention: 'coherent' fl(f_s T_rep) per step; 'continuous' C_rep = fsum_s f_s T_step at every
        # step; 'reset' 0 (the phase restarts each repetition). Flag F-L6-5 revised (run-1 correction).
        fs = [float(f) for f in w.step_frequencies()]
        if v.phase_model == "coherent":
            v.n_c = tuple(f * v.T_rep for f in fs)
        elif v.phase_model == "continuous":
            c_rep = math.fsum(f * v.T_step for f in fs)
            v.n_c = tuple(c_rep for _f in fs)
        elif v.phase_model == "reset":
            v.n_c = tuple(0.0 for _f in fs)
        else:
            raise _plain(f"SFCW phase convention {v.phase_model!r} outside the Stage 1 models (continuous, coherent, "
                         f"reset): carrier cycles per repetition not defined (spec section 5.6)")
    v.delay_model = cfg3.delay_model
    if v.delay_model not in _DELAY_MODELS:
        raise _plain(f"delay model {v.delay_model!r} outside spec section 4.3 {_DELAY_MODELS} (section 5.4 refusal)")
    ant = cfg4.antenna
    v.law = ant.law
    if v.law not in _ANTENNA_LAWS:
        raise _plain(f"antenna law {v.law!r} outside spec section 4.3 {_ANTENNA_LAWS} (section 5.4 refusal)")
    v.p = 1 if v.law == "constant_gain" else 0
    v.targets = tuple(cfg3.targets)
    chain = cfg4.chain
    v.R_M, v.G_tot = float(chain.output_impedance_ohm), float(chain.total_gain)
    v.q_m, v.q_p, v.G_r, v.f_ref = float(ant.mismatch), float(ant.polarization), float(ant.gain), float(ant.f_ref_hz)
    v.eirp = float(cfg3.build_chain().budget().eirp)
    sig = result.signal
    tg = sig.targets
    dly = tg.delays
    v.tau_rx, v.tau_lo = float(dly.rx_delay_s), float(dly.lo_delay_s)
    if cfg5.iq is None:
        v.architecture = "real"
        v.g, v.rho = float(tg.voltage_conversion), float(tg.sum_to_difference_ratio)
        v.branches = (("real", 1.0),)
    else:
        v.architecture = "iq"
        ib = tg.i_branch
        v.g, v.rho = float(ib.voltage_conversion), float(ib.sum_to_difference_ratio)
        v.branches = (("I", 1.0), ("Q", 1.0 + float(tg.gain_error)))
    lo_amp = cfg5.mixer.lo_amplitude_v
    v.A_LO = None if lo_amp is None else float(lo_amp)
    lk = sig.leakage
    ld = sig.leakage_delay_s
    names = lk.path_names
    v.leaks = tuple((names[j], float(lk.paths[j].amplitude_v), float(ld[j])) for j in range(len(lk.paths)))
    fnames = lk.feedthrough_names
    v.feeds = tuple((fnames[q], lk.feedthrough[q].source, float(lk.feedthrough[q].voltage_ratio))
                    for q in range(len(lk.feedthrough)))
    return v


def _boundary_set(v, lo, hi):
    """Stage 1 segment-boundary set B in generator time inside [lo, hi] (s), ascending, distinct: sawtooth n T_rep
    (and n T_rep + T_c when T_idle > 0); triangle n T_rep and n T_rep + T_c; SFCW j T_step; CW empty."""
    if v.gen_period is None or not hi >= lo:
        return np.empty(0)
    P = v.gen_period
    n0 = int(math.floor(lo / P)) - 1
    n1 = int(math.floor(hi / P)) + 1
    n = np.arange(n0, n1 + 1, dtype=np.float64)
    b = np.concatenate([n * P + o for o in v.offsets]) if v.offsets else np.empty(0)
    b = np.unique(b)
    return b[(b >= lo) & (b <= hi)]


class _Family:
    """One boundary family of spec section 4.3 (mixer time, s). SYNTHETIC. Private.

    kind "shift": {b + shift : b in B} (L: shift = tau_lo; B + tau_L,j: shift = tau_L,j); kind "echo": E_i =
    {tau_rx + u* : u* - tau_i(u*) = b} (closed forms of section 4.3 per delay model); kind "label": P_i = {n T_rep +
    tau_rx}; kind "explicit": the family "undefined" (instants given). `spacing` = T_F of section 5.4 (s; None where
    the section defines none). `instants(lo, hi)` returns the distinct instants in [lo, hi], ascending."""
    __slots__ = ("name", "kind", "spacing", "_v", "_shift", "_tgt", "_inst")

    def __init__(self, name, kind, spacing, view, *, shift=None, target=None, instants=None):
        self.name, self.kind, self.spacing, self._v = name, kind, spacing, view
        self._shift, self._tgt = shift, target
        self._inst = None if instants is None else np.unique(np.asarray(instants, dtype=np.float64))

    def _echo_of(self, b):
        """Instants of E_i generated by the boundaries b (array; 'stop_and_hop' with v != 0: a superset over
        neighbouring labels m, section 4.3)."""
        v, (R_ref, vel, t_ref, model) = self._v, self._tgt
        c = v.c
        if model == "exact":
            u = (b * (c + vel) + 2.0 * (R_ref - vel * t_ref)) / (c - vel)
            return v.tau_rx + u
        if model == "first_order":
            u = (b + 2.0 * (R_ref - vel * t_ref) / c) / (1.0 - 2.0 * vel / c)
            return v.tau_rx + u
        if vel == 0.0:                                         # 'stop_and_hop', R_a constant = R_ref
            return v.tau_rx + (b + 2.0 * R_ref / c)
        T = v.T_rep                                            # finite: a family exists only when B is not empty
        out = []
        for bb in np.asarray(b, dtype=np.float64).tolist():
            u_est = (bb + 2.0 * (R_ref - vel * t_ref) / c) / (1.0 - 2.0 * vel / c)
            m_est = int(math.floor(u_est / T))
            for m in range(m_est - _STOP_HOP_M_SPAN, m_est + _STOP_HOP_M_SPAN + 1):
                u = bb + 2.0 * (R_ref + vel * (m * T - t_ref)) / c
                tol = 16.0 * EPS_M * max(abs(u), T)           # Stage 1 coincidence tolerance (waveform.py)
                if m * T - tol <= u < (m + 1) * T + tol:      # label m; a neighbouring label only within tol
                    out.append(v.tau_rx + u)                  # (a superset over neighbouring m is allowed, 4.3)
        return np.asarray(out, dtype=np.float64)

    def _b_range(self, lo, hi):
        """A generator-time interval whose boundaries cover every instant of the family in [lo, hi]."""
        v = self._v
        if self.kind == "shift":
            return lo - self._shift, hi - self._shift
        R_ref, vel, t_ref, model = self._tgt
        c = v.c
        P = v.gen_period
        marg = 2.0 * P + (2.0 * abs(vel) * v.T_rep / c if math.isfinite(v.T_rep) else 0.0)
        # b = u - tau(u), u = x - tau_rx; tau(u) between the values at the two ends (affine or piecewise constant)
        ends = []
        for x in (lo, hi):
            u = x - v.tau_rx
            ra = R_ref + vel * (u - t_ref)
            ends.append(u - 2.0 * ra / (c + vel) if model == "exact" else u - 2.0 * ra / c)
        return min(ends) - marg, max(ends) + marg

    def instants(self, lo, hi):
        v = self._v
        if self.kind == "explicit":
            x = self._inst
        elif self.kind == "label":
            if not math.isfinite(v.T_rep):
                return np.empty(0)
            T = v.T_rep
            n = np.arange(int(math.floor((lo - v.tau_rx) / T)) - 1, int(math.floor((hi - v.tau_rx) / T)) + 2,
                          dtype=np.float64)
            x = n * T + v.tau_rx
        else:
            blo, bhi = self._b_range(lo, hi)
            b = _boundary_set(v, blo, bhi)
            x = b + self._shift if self.kind == "shift" else self._echo_of(b)
            x = np.unique(x)
        x = np.asarray(x, dtype=np.float64)
        return x[(x >= lo) & (x <= hi)]

    def past(self, t, count):
        """The `count` most recent instants <= t (ascending); the family extends to -infinity by its rule."""
        if self.kind == "explicit":
            x = self._inst[self._inst <= t]
            return x[-count:]
        width = (self.spacing if self.spacing else (self._v.gen_period or 1.0)) * (count + 2)
        while True:
            x = self.instants(t - width, t)
            if x.shape[0] >= count:
                return x[-count:]
            width *= 2.0


@dataclass(frozen=True)
class _Row:
    """Private companion of one Constituent: its family objects and its transition-set source."""
    constituent: Constituent
    families: tuple
    source: tuple


@dataclass(frozen=True)
class _Catalogue:
    """The constituent catalogue of spec section 4.3 on [t0, t1] (mixer time). SYNTHETIC. Private."""
    view: object
    t0: float
    t1: float
    rows: tuple


def _cat_refusal(name, why):
    """Section 5.4 refusal: ValueError naming the constituent (no reason key)."""
    return _plain(f"constituent {name!r}: {why} (spec section 5.4 refusal)")


def _target_refusal(v, i, why):
    """Per-target section 5.4 refusal (ValueError, no reason key) naming the published constituents of target i
    (flag F-L6-3 names): 'd:target<i>', 's:target<i>' and 'u:<feed>:target<i>' for every RF feedthrough path (run-1
    correction; the bare 'target<i>' named no published constituent)."""
    nm = f"target{i}"
    names = [f"d:{nm}", f"s:{nm}"] + [f"u:{fname}:{nm}" for (fname, src, _a) in v.feeds if src != "lo"]
    listed = ", ".join(repr(n) for n in names)
    return _plain(f"constituents {listed} (target {i}): {why} (spec section 5.4 refusal)")


def _target_constants(v, i, spec, t0, t1):
    """Per-target constants of section 4.3 (V_hat, kappa, r, r2, |D|_max, R_a,min, R_refl,min) on I_u =
    [fl(t0 - tau_rx), fl(t1 - tau_rx)]. Refusals of section 5.4 name the published constituents of the target
    (`_target_refusal`), in the order: non-finite inputs, kappa <= 0, label n(u1) < n(u0) (stop_and_hop), R_a,min <=
    0, R_refl,min <= 0."""
    name = f"target{i}"
    R_ref, vel, t_ref = float(spec.range_m), float(spec.velocity_mps), float(spec.t_ref_s)
    if not (math.isfinite(R_ref) and math.isfinite(vel) and math.isfinite(t_ref)):
        raise _target_refusal(v, i, "non-finite R_ref, v or t_ref")
    c, model = v.c, v.delay_model
    if model == "exact":
        kappa = (c - vel) / (c + vel)
    elif model == "first_order":
        kappa = 1.0 - 2.0 * vel / c
    else:
        kappa = 1.0
    if not kappa > 0.0:
        raise _target_refusal(v, i, f"kappa = {kappa!r} <= 0")
    u0, u1 = t0 - v.tau_rx, t1 - v.tau_rx

    def R_a(x):
        return R_ref + vel * (x - t_ref)

    if model == "stop_and_hop":
        if math.isfinite(v.T_rep):
            try:
                n0 = int(v.waveform.segment(np.array([u0]))[0][0])
                n1 = int(v.waveform.segment(np.array([u1]))[0][0])
            except ValueError as exc:
                raise _target_refusal(v, i, f"repetition label of the antenna instants not defined ({exc})") from None
            if n1 < n0:
                raise _target_refusal(v, i, f"n(u1) = {n1} < n(u0) = {n0}")
            x0, x1 = n0 * v.T_rep, n1 * v.T_rep
        else:
            x0 = x1 = 0.0                                     # CW: one label n = 0 (flag F-L6-8)
        R_amin = min(R_a(x0), R_a(x1))
        taus = (2.0 * R_a(x0) / c, 2.0 * R_a(x1) / c)
    else:
        R_amin = min(R_a(u0), R_a(u1))
        den = (c + vel) if model == "exact" else c
        taus = (2.0 * R_a(u0) / den, 2.0 * R_a(u1) / den)
    if not R_amin > 0.0:
        raise _target_refusal(v, i, f"R_a,min = {R_amin!r} <= 0")
    R_reflmin = (c / (c + vel)) * R_amin if model == "exact" else R_amin
    if not R_reflmin > 0.0:
        raise _target_refusal(v, i, f"R_refl,min = {R_reflmin!r} <= 0")
    sigma_i = abs(complex(spec.reflection)) ** 2 * float(spec.rcs_ref_m2)
    K = math.sqrt(2.0 * v.R_M * v.G_tot * v.q_m * v.q_p * v.G_r * sigma_i * v.eirp / (4.0 * math.pi)) \
        * c / (4.0 * math.pi)
    if v.p == 0:
        K = K / v.f_ref
    p, S, fmin = v.p, v.S, v.f_min
    if model == "stop_and_hop":
        V_hat = K * fmin ** (-p) / (R_reflmin * R_reflmin)
        r = p * S / fmin
        r2 = r * r + p * (S / fmin) ** 2
    else:
        V_hat = K * (kappa * fmin) ** (-p) / (R_reflmin * R_reflmin)
        r = 2.0 * abs(vel) / R_amin + p * kappa * S / fmin
        r2 = r * r + 2.0 * (vel / R_amin) ** 2 + p * (kappa * S / fmin) ** 2
    D_max = max(abs(taus[0] + v.tau_rx - v.tau_lo), abs(taus[1] + v.tau_rx - v.tau_lo))
    return dict(name=name, R_ref=R_ref, vel=vel, t_ref=t_ref, kappa=kappa, V_hat=V_hat, r=r, r2=r2, D_max=D_max,
                R_amin=R_amin, R_reflmin=R_reflmin, tau_e=v.tau_rx + taus[0])


def _make_constituent(name, region, branch, k, A_hat, floor, ceil_out, ceil_in, odot, r, r2, fams, t0, t1, deriv):
    if floor is not None and not floor > 0.0:
        raise _cat_refusal(name, f"omega = {floor!r} <= 0")
    inst = {f.name: _ro_arr(f.instants(t0, t1)) for f in fams}
    spc = {f.name: f.spacing for f in fams}
    return Constituent(name=name, region=region, branch=branch, k=float(k), A_hat=float(A_hat),
                       omega_floor=None if floor is None else float(floor), omega_ceiling_out=float(ceil_out),
                       omega_ceiling_in=float(ceil_in), omega_dot=float(odot), r=float(r), r2=float(r2),
                       families=MappingProxyType(inst), spacing=MappingProxyType(spc),
                       derivation=MappingProxyType(dict(deriv)))


def _catalogue(result, t0=None, t1=None):
    """The constituent catalogue of spec section 4.3 on the bound interval [t0, t1] (mixer time, s; default the
    record span result.t_s[0] ... result.t_s[-1]). SYNTHETIC; configuration closed forms only (section 7.1), never a
    sampled extremum. Rows: d (target, leakage), s (target, leakage), u (LO feedthrough, RF feedthrough of each echo
    and of each leakage path), per branch (real; or I and Q with k = 1 + gain_error on the Q branch for the d and s
    rows). Returns a _Catalogue. Raises the section 5.4 refusals (ValueError naming the constituent)."""
    v = _read_stage5(result)
    if t0 is None or t1 is None:
        rec = _check_instants(result.t_s)
        t0 = float(rec.t_s[0]) if t0 is None else t0
        t1 = float(rec.t_s[-1]) if t1 is None else t1
    t0, t1 = float(t0), float(t1)
    if not (math.isfinite(t0) and math.isfinite(t1) and t0 <= t1):
        raise _plain("constituents: t0 and t1 must be finite with t0 <= t1")
    S, fmin, fmax = v.S, v.f_min, v.f_max
    has_b = v.gen_period is not None
    famL = _Family(_FAMILY_L, "shift", v.seg_min, v, shift=v.tau_lo) if has_b else None
    tg = []
    for i, spec in enumerate(v.targets, start=1):
        cst = _target_constants(v, i, spec, t0, t1)
        fams = []
        if has_b:
            moving_sh = v.delay_model == "stop_and_hop" and cst["vel"] != 0.0
            sp_E = None if moving_sh else (v.seg_min if v.delay_model == "stop_and_hop" else v.seg_min / cst["kappa"])
            fams.append(_Family(f"E{i}", "echo", sp_E, v,
                                target=(cst["R_ref"], cst["vel"], cst["t_ref"], v.delay_model)))
            if moving_sh:
                fams.append(_Family(f"P{i}", "label", v.T_rep, v))
        tg.append((cst, tuple(fams)))
    lk = []
    for (lname, V_j, tau_L) in v.leaks:
        fam = _Family(f"B+tau_L:{lname}", "shift", v.seg_min, v, shift=tau_L) if has_b else None
        lk.append((lname, V_j, tau_L, fam))
    Lfam = (famL,) if has_b else ()
    rows = []
    g, rho = v.g, v.rho
    for (bname, kb) in v.branches:
        for cst, efams in tg:
            kap, Vh, nm = cst["kappa"], cst["V_hat"], cst["name"]
            der = {"source": f"target:{nm[6:]}", "V_hat": "K_i (kappa_i f_min)^-p / R_refl,min^2 (stop_and_hop: "
                   "K_i f_min^-p / R_refl,min^2)", "R_a,min": repr(cst["R_amin"]),
                   "R_refl,min": repr(cst["R_reflmin"]), "kappa": repr(kap), "|D|_max": repr(cst["D_max"])}
            ci_out = _TWO_PI * (S * cst["D_max"] + abs(1.0 - kap) * fmax)
            ci_in = _TWO_PI * max(fmax - kap * fmin, kap * fmax - fmin)
            fams = Lfam + efams
            rows.append(_Row(_make_constituent(f"d:{nm}", "d", bname, kb, g * Vh, None, ci_out, ci_in,
                                               _TWO_PI * S * (1.0 + kap * kap), cst["r"], cst["r2"], fams, t0, t1,
                                               dict(der, A_hat="g V_hat_i")), fams, ("target", cst)))
        for (lname, V_j, tau_L, fam) in lk:
            fams = Lfam + ((fam,) if fam is not None else ())
            der = {"source": f"leakage:{lname}", "tau_L": repr(tau_L), "A_hat": "g V_j"}
            rows.append(_Row(_make_constituent(f"d:{lname}", "d", bname, kb, g * V_j, None,
                                               _TWO_PI * S * abs(tau_L - v.tau_lo), _TWO_PI * (fmax - fmin),
                                               4.0 * math.pi * S, 0.0, 0.0, fams, t0, t1, der), fams,
                             ("leakage", tau_L)))
        for cst, efams in tg:
            kap, Vh, nm = cst["kappa"], cst["V_hat"], cst["name"]
            fams = Lfam + efams
            der = {"source": f"target:{nm[6:]}", "A_hat": "rho g V_hat_i", "kappa": repr(kap)}
            ce = _TWO_PI * fmax * (1.0 + kap)
            rows.append(_Row(_make_constituent(f"s:{nm}", "s", bname, kb, rho * g * Vh, _TWO_PI * fmin * (1.0 + kap),
                                               ce, ce, _TWO_PI * S * (1.0 + kap * kap), cst["r"], cst["r2"], fams,
                                               t0, t1, der), fams, ("target", cst)))
        for (lname, V_j, tau_L, fam) in lk:
            fams = Lfam + ((fam,) if fam is not None else ())
            der = {"source": f"leakage:{lname}", "tau_L": repr(tau_L), "A_hat": "rho g V_j"}
            ce = 4.0 * math.pi * fmax
            rows.append(_Row(_make_constituent(f"s:{lname}", "s", bname, kb, rho * g * V_j, 4.0 * math.pi * fmin,
                                               ce, ce, 4.0 * math.pi * S, 0.0, 0.0, fams, t0, t1, der), fams,
                             ("leakage", tau_L)))
        for (fname, src, a_q) in v.feeds:
            ce = _TWO_PI * fmax
            if src == "lo":
                if v.A_LO is None:
                    raise _cat_refusal(f"u:{fname}:lo", "LO feedthrough without lo_amplitude_v")
                rows.append(_Row(_make_constituent(f"u:{fname}:lo", "u", bname, 1.0, a_q * v.A_LO, _TWO_PI * fmin,
                                                   ce, ce, _TWO_PI * S, 0.0, 0.0, Lfam, t0, t1,
                                                   {"source": "lo", "A_hat": "a_q A_LO"}), Lfam, ("lo", None)))
                continue
            for cst, efams in tg:
                kap, Vh, nm = cst["kappa"], cst["V_hat"], cst["name"]
                ck = _TWO_PI * kap * fmax
                rows.append(_Row(_make_constituent(f"u:{fname}:{nm}", "u", bname, 1.0, a_q * Vh,
                                                   _TWO_PI * kap * fmin, ck, ck, _TWO_PI * S * kap * kap, cst["r"],
                                                   cst["r2"], efams, t0, t1,
                                                   {"source": f"target:{nm[6:]}", "A_hat": "a_q V_hat_i",
                                                    "kappa": repr(kap)}), efams, ("target", cst)))
            for (lname, V_j, tau_L, fam) in lk:
                fams = (fam,) if fam is not None else ()
                rows.append(_Row(_make_constituent(f"u:{fname}:{lname}", "u", bname, 1.0, a_q * V_j,
                                                   _TWO_PI * fmin, ce, ce, _TWO_PI * S, 0.0, 0.0, fams, t0, t1,
                                                   {"source": f"leakage:{lname}", "A_hat": "a_q V_j",
                                                    "tau_L": repr(tau_L)}), fams, ("leakage", tau_L)))
    return _Catalogue(view=v, t0=t0, t1=t1, rows=tuple(rows))


def _field_rows(cat, field, branch):
    """Catalogue rows of the filtered field in one branch: d rows for "difference"; d, u and s rows for "total"."""
    regions = ("d",) if field == "difference" else ("d", "u", "s")
    return tuple(r for r in cat.rows if r.constituent.branch == branch and r.constituent.region in regions)


def _input_sums(rows):
    """U_in = sum |k| A_hat (V) and U' = sum |k| A_hat (omega_bar^max + r) (V/s) of section 4.3 (configuration
    closed forms, DERIVED)."""
    U_in = math.fsum(abs(r.constituent.k) * r.constituent.A_hat for r in rows)
    U_p = math.fsum(abs(r.constituent.k) * r.constituent.A_hat
                    * (max(r.constituent.omega_ceiling_out, r.constituent.omega_ceiling_in) + r.constituent.r)
                    for r in rows)
    return U_in, U_p


def _k_cell(rows, inside):
    """K_cell = sum |k| A_hat (omega_bar_cell^2 + Omega_dot + 2 r omega_bar_cell + r2) (V/s^2; section 4.3), with
    omega_bar_cell the "inside" ceiling where inside[j] (the cell meets T_j) and the "outside" ceiling otherwise."""
    terms = []
    for r, ins in zip(rows, inside):
        c = r.constituent
        w = c.omega_ceiling_in if ins else c.omega_ceiling_out
        terms.append(abs(c.k) * c.A_hat * (w * w + c.omega_dot + 2.0 * c.r * w + c.r2))
    return math.fsum(terms)


def _transition_intervals(cat, row, lo, hi):
    """T_i = union over b in B of [b + min(tau_lo, tau_e), b + max(tau_lo, tau_e)) (section 4.3) for the intervals
    that meet [lo, hi]; tau_e = tau_rx + tau_i (target; the echo instant of b from E_i) or tau_L,j (leakage). Empty for
    the LO feedthrough and for CW. Returns a tuple of (start, end) float pairs, ascending."""
    v = cat.view
    kind, data = row.source
    if kind == "lo" or v.gen_period is None:
        return ()
    span = 2.0 * v.gen_period + abs(v.tau_lo)
    if kind == "leakage":
        b = _boundary_set(v, lo - span - abs(data), hi + span)
        L, E = b + v.tau_lo, b + data
        pairs = list(zip(L.tolist(), E.tolist()))
    else:
        fam = _Family("E", "echo", None, v, target=(data["R_ref"], data["vel"], data["t_ref"], v.delay_model))
        blo, bhi = fam._b_range(lo, hi)
        b = _boundary_set(v, min(blo, lo - span), max(bhi, hi + span))
        pairs = []
        for bb in b.tolist():
            for e in np.atleast_1d(fam._echo_of(np.array([bb]))).tolist():
                pairs.append((bb + v.tau_lo, e))
    out = []
    for x, y in pairs:
        a, z = min(x, y), max(x, y)
        if z > lo and a <= hi and z > a:
            out.append((float(a), float(z)))
    return tuple(sorted(set(out)))


# ---------------------------------------------------------------------- the private residual evaluator (5.4)
def _hsp_abs(core, tau):
    """|h_sp(tau)| = |Re sum_k r_k e^{p_k tau}| (1/s) for an array tau >= 0 (closed form of the 6.1 poles and
    residues; evaluated in floating point, not enclosed: spec section 2)."""
    tau = np.asarray(tau, dtype=np.float64)
    shape = tau.shape
    flat = tau.reshape(-1)
    out = np.empty(flat.shape[0])
    p, r = core.poles, core.residues
    with np.errstate(all="ignore"):
        for i0 in range(0, flat.shape[0], _ENC_CHUNK):
            out[i0:i0 + _ENC_CHUNK] = np.abs((np.exp(np.multiply.outer(flat[i0:i0 + _ENC_CHUNK], p)) @ r).real)
    return out.reshape(shape)


def _rest_family_sum(core, t, inst):
    """sum over the instants b of `inst` with b <= t of |h_sp(t - b)| at every t (searchsorted "left": t == b
    included)."""
    bs = np.zeros(t.shape[0])
    for b in inst.tolist():
        k = int(np.searchsorted(t, b, side="left"))
        if k < t.shape[0]:
            bs[k:] += _hsp_abs(core, t[k:] - b)
    return bs


def _choose_J(core, fam, t1, M, eps_u, den, name):
    """J_F of section 5.4: the smallest J >= 1 with tail_F(t1) <= 1e-3 x (explicit part at t1 with J terms), or, when
    eps_u is finite, tail_F(t1) <= 1e-6 eps_u; at most 4096, otherwise a refusal naming the constituent. Both
    criteria only choose where the sum is cut; explicit part + tail bounds the whole boundary sum for every J >= 1."""
    past = fam.past(t1, _J_F_MAX)[::-1]                     # most recent first
    vals = _hsp_abs(core, t1 - past)
    expl = 2.0 * M * np.cumsum(vals)
    with np.errstate(all="ignore"):
        tails = 2.0 * M * core.K_h * np.exp(core.sigma * (t1 - past)) / den
    finite_eps = eps_u is not None and math.isfinite(eps_u)
    for j in range(past.shape[0]):
        if tails[j] <= _J_F_REL * expl[j] or (finite_eps and tails[j] <= _J_F_EPS_REL * eps_u):
            return j + 1
    raise _cat_refusal(name, f"family {fam.name!r}: J_F > {_J_F_MAX} (section 5.4 explicit instants)")


def _whole_past_family_sum(core, t, fam, J, den):
    """sum_{j <= J} |h_sp(t - b_{F,j}(t))| + K_h e^{sigma (t - b_{F,J}(t))} / (1 - e^{sigma T_F}) at every t, with
    b_{F,1}(t) > b_{F,2}(t) > ... the instants of F not later than t (section 5.4; factor 2 M_i applied by the
    caller)."""
    first = fam.past(float(t[0]), J)
    inst = fam.instants(float(first[0]), float(t[-1]))
    idx = np.searchsorted(inst, t, side="right")
    out = np.empty(t.shape[0])
    step = max(1, _ENC_CHUNK // max(1, J * core.poles.shape[0]))
    ar = np.arange(J)
    for i0 in range(0, t.shape[0], step):
        tt = t[i0:i0 + step]
        lag = tt[:, None] - inst[idx[i0:i0 + step, None] - 1 - ar[None, :]]
        with np.errstate(all="ignore"):
            out[i0:i0 + step] = (_hsp_abs(core, lag).sum(axis=1)
                                 + core.K_h * np.exp(core.sigma * lag[:, J - 1]) / den)
    return out


def _series_key(region, branch, single):
    return region if single else f"{region}/{branch}"


def _residual_evaluator(core, cat, t_s, *, history, extra_boundaries, eps_u):
    """THE single residual-bound evaluator of spec section 5.4 ("Entry points of the residual bound"): a function of
    the configuration (catalogue `cat`), the filter (`core`), the instants `t_s` and the instants of the family
    "undefined" (`extra_boundaries`) only (section 7.1). SYNTHETIC; kind bound (V).

    For every bounded constituent i (regions u and s; M_i = A_hat_i / omega_i, M_i' = A_hat_i r_i / omega_i +
    A_hat_i Omega_dot_i / omega_i^2):
    * history "rest" (Theorem U-C from t0 = t_s[0]): U_i(t) = M_i [|h_sp(t - t0)| + 2 sum_{b in B_i, t0 <= b <= t}
      |h_sp(t - b)| + |h_sp(0)|] + M_i dh1_upper + M_i' h1_upper: flag F-8, reinstated by the researcher decision
      of 2026-11-25 (option B). The certified full norms dh1_upper >= ||h_sp'||_1 >= int_0^{t-t0} |h_sp'| and
      h1_upper >= ||h_sp||_1 >= int_0^{t-t0} |h_sp| replace the partial integrals of spec section 5.4 L623 (the
      bound is never below that form). The F-PI partial-integral enclosures (`_partial_l1_upper`, NOT certified) are
      no longer consumed here (they were from the run-1 correction RC-1 to this decision);
    * history "whole_past" (Theorem U-C-infinity; only after H of section 5.6 holds, `propagate`): U_i(t) = M_i [2
      (explicit J_F most recent instants <= t + tail_F(t), per family) + |h_sp(0)|] + M_i dh1_upper + M_i' h1_upper;
      J_F per (constituent, family) chosen once at t1 = t_s[-1]; ledger `explicit_counts` {family: J_F};
    * family "undefined" (= extra_boundaries): 2 M_i |h_sp(t - g)| for every t >= g, no truncation, both histories.
    B_r(t) = sum_{i in r} |k_i| U_i(t) + |D| sum_{i in r} |k_i| A_hat_i, per region r (u, s) and branch.
    Inputs: CERTIFIED h1_upper and dh1_upper, read through `_certified` only (CR-E1, CR-E2); K_h, sigma and h_sp are
    closed forms of the 6.1 poles and residues; floating-point evaluation of the formula is not enclosed (section 2).
    Ledger record per bounded constituent and branch (flag F-L6-13, revised): name, region, branch, k, A_hat,
    omega_floor, omega_dot, r, M, M_prime, families, history, explicit_counts, phase_available (`_phase_available`,
    configuration only; addendum 2), label; never `treatment` (added by `propagate`, section 7.1 (9)).
    Returns (series: dict key -> float64 array, ledger: tuple of read-only mappings, contributions: dict key ->
    tuple of (constituent name, float64 array |k_i| U_i(t) + |D| |k_i| A_hat_i)); the contributions only serve the
    naming of the residual refusal (`_residual_check`) and never enter a bound field."""
    t = np.asarray(t_s, dtype=np.float64)
    N = t.shape[0]
    h1 = _certified(core, "h1_upper")
    dh1 = _certified(core, "dh1_upper")
    absD = abs(core.D)
    h0 = abs(float(np.sum(core.residues).real))
    v = cat.view
    single = len(v.branches) == 1
    keys = [_series_key(r, b, single) for (b, _k) in v.branches for r in _BOUNDED_REGIONS]
    acc = {k: np.zeros(N) for k in keys}
    amp = {k: [] for k in keys}
    contrib = {k: [] for k in keys}
    extra = tuple(sorted(float(g) for g in extra_boundaries))
    und = None
    if extra:
        und = _rest_family_sum(core, t, np.asarray(extra, dtype=np.float64))
    t0, t1 = float(t[0]), float(t[-1])
    rest = history == _HISTORY_REST
    if not rest and history != _HISTORY_WHOLE_PAST:
        raise _plain(f"internal: unknown history {history!r}")
    cache = {}
    switch_on = _hsp_abs(core, t - t0) if rest else None
    ledger = []
    for row in cat.rows:
        c = row.constituent
        if c.region not in _BOUNDED_REGIONS:
            continue
        key = _series_key(c.region, c.branch, single)
        w = c.omega_floor
        if w is None or not w > 0.0:
            raise _cat_refusal(c.name, f"omega = {w!r} <= 0")
        M = c.A_hat / w
        Mp = c.A_hat * c.r / w + c.A_hat * c.omega_dot / (w * w)
        bs = np.zeros(N)
        counts = None if rest else {}
        for fam in row.families:
            if rest:
                ck = (id(fam), "rest")
                if ck not in cache:
                    cache[ck] = _rest_family_sum(core, t, fam.instants(t0, t1))
                bs = bs + cache[ck]
            else:
                if fam.spacing is None or not fam.spacing > 0.0:
                    raise _cat_refusal(c.name, f"family {fam.name!r} has no spacing T_F > 0: U-C-infinity is not "
                                               "available (section 5.4)")
                den = -math.expm1(core.sigma * fam.spacing)
                J = _choose_J(core, fam, t1, M, eps_u, den, c.name)
                counts[fam.name] = J
                ck = (id(fam), J)
                if ck not in cache:
                    cache[ck] = _whole_past_family_sum(core, t, fam, J, den)
                bs = bs + cache[ck]
        if und is not None:
            bs = bs + und
        if rest:
            # flag F-8 (researcher decision 2026-11-25): certified full norms in place of the partial integrals
            U = M * (switch_on + 2.0 * bs + h0) + M * dh1 + Mp * h1
        else:
            U = M * (2.0 * bs + h0) + M * dh1 + Mp * h1
        kU = abs(c.k) * U
        acc[key] = acc[key] + kU
        amp[key].append(abs(c.k) * c.A_hat)
        contrib[key].append((c.name, kU + absD * (abs(c.k) * c.A_hat)))
        fam_names = tuple(f.name for f in row.families) + ((_FAMILY_UNDEFINED,) if extra else ())
        ledger.append(_ro({"name": c.name, "region": c.region, "branch": c.branch, "k": c.k, "A_hat": c.A_hat,
                           "omega_floor": w, "omega_dot": c.omega_dot, "r": c.r, "M": M, "M_prime": Mp,
                           "families": fam_names, "history": history,
                           "explicit_counts": None if counts is None else MappingProxyType(counts),
                           "phase_available": _phase_available(row, not single), "label": LABEL}))
    series = {}
    for k in keys:
        series[k] = acc[k] + absD * math.fsum(amp[k])
    return series, tuple(ledger), {k: tuple(v_) for k, v_ in contrib.items()}


# =================================== layer 7: `propagate` on the Stage 5 path (spec sections 4-8; section 8 total order)
_BRANCH_REAL = "real"
_TREATMENT_BOUNDED = "bounded"              # section 5.4: field difference_v, regions u and s
_TREATMENT_FILTERED = "filtered_exact"      # section 5.4: field total_v, every region filtered by method P

_PROPAGATE_VALIDITY_NOTE = (
    "SYNTHETIC. Entry point propagate: the filtered input is the Stage 5 real-channel field named in `field`, read at "
    "the Stage 5 mixer instants t_s (input plane: mixer IF port). U_in, U' and the per-cell curvature K_cell are "
    "configuration closed forms of the constituent catalogue of spec section 4.3 (DERIVED; never sampled extrema); "
    "K_cell uses the 'inside' angular-frequency ceiling (here max(inside, outside), flag F-L7-1) on every cell that "
    "meets a transition set T_i of a filtered constituent. input_error_bound_v = (||h_sp||_1 + |D|) nanmax "
    "difference_error_bound_v (Stage 5 kind bound); total_error_bound_v is treated as an ESTIMATE (spec section 4.1 "
    "fact 4, Departure D-J) and enters input_error_estimate_v only. Sample classes follow spec section 4.2 from the "
    "Stage 5 flags uncertain, domain_defined_all and out_of_domain_any; out_of_domain_any = False is not a validity "
    "certificate (only the indicators that result.domain_evaluated reports as evaluated were evaluated). Where the "
    "antenna-memory indicator is evaluated with memory_s > 0, the containment of every out-of-domain set in the "
    "reconstruction intervals rests on P1, P2 and the record-edge rule of spec section 5.7 (1), (3), whose slack "
    "delta_i is an empirical margin (sampled, not certified). Every section 5.1 enclosure (||h_sp||_1, ||h_sp'||_1, "
    "sup|h_sp|, G, beta, gamma) entering a bound field is a certified upper enclosure multiplied by (1 + 1e-9); the "
    "Theorem U-C REST residual uses the certified full norms h1_upper / dh1_upper (flag F-8, researcher decision "
    "2026-11-25), and enclosure_basis states the basis of every bound field; "
    "floating-point evaluation error of the bound formulas themselves is not enclosed (no interval arithmetic). "
    "roundoff_estimate_v, input_error_estimate_v and output_error_estimate_v are ESTIMATES (no guarantee) and never "
    "enter a bound field. The guard delta_b = 16 eps_m max(|b|, T_rep) + 4 ulp(b) of the predicted boundaries is a "
    "floating-point coincidence scale, not a bound. total_deviation_bound_v = output_error_bound_v + sum_r B_r bounds "
    "the distance to the response to the full v_IF (estimates excluded, reported beside it).")


@dataclass(frozen=True)
class _PropagateInputs:
    """The configuration-derived inputs of method P on the Stage 5 path, in the attribute names that
    `_samples_evaluate` reads (shared method-P code of both entry points). Private.

    boundaries: the predicted boundary list B of spec section 5.2 (s); input_sup_v = U_in (V), input_lipschitz_v_per_s
    = U' (V/s), curvature_v_per_s2 = the per-cell K_cell array (V/s^2): DERIVED closed forms of section 4.3 for the
    filtered field; input_error_bound_v = e_in (V, Stage 5 kind bound); eps_y (V)."""
    boundaries: tuple
    input_sup_v: float
    input_lipschitz_v_per_s: float
    curvature_v_per_s2: np.ndarray
    input_error_bound_v: float
    eps_y: float


@dataclass(frozen=True)
class _Stage5Fields:
    """The per-instant Stage 5 fields read by `propagate` (spec section 4.1), private float64 / bool copies."""
    x: np.ndarray
    e_diff: np.ndarray
    e_total: np.ndarray
    uncertain: np.ndarray
    domain_defined_all: np.ndarray
    out_of_domain_any: np.ndarray
    domain_evaluated: object
    memory_s: object


def _stage5_array(a, name, N, dtype):
    """A private copy of one Stage 5 per-instant array (attribute value `a`), which must be a one-dimensional numpy
    array of length N; otherwise ValueError without a reason key (the result is not type-checked, MP-02; this is the
    shape guard of the read, not an argument rule)."""
    if not (isinstance(a, np.ndarray) and a.ndim == 1 and a.shape[0] == N):
        raise _plain(f"propagate: Stage 5 field {name!r} is not a one-dimensional array of the length of t_s")
    return np.array(a, dtype=dtype, copy=True)


def _read_stage5_fields(result, field, N):
    """Reads the fields of spec section 4.1 (attribute access): the filtered field (`difference_v`, or `total_v` for
    field="total"), `difference_error_bound_v`, `total_error_bound_v`, `uncertain`, `domain_defined_all`,
    `out_of_domain_any`, `domain_evaluated`, and the configuration value ReceiveAntennaConfig.memory_s."""
    x = _stage5_array(result.total_v if field == "total" else result.difference_v, field + "_v", N, np.float64)
    return _Stage5Fields(
        x=x,
        e_diff=_stage5_array(result.difference_error_bound_v, "difference_error_bound_v", N, np.float64),
        e_total=_stage5_array(result.total_error_bound_v, "total_error_bound_v", N, np.float64),
        uncertain=_stage5_array(result.uncertain, "uncertain", N, bool),
        domain_defined_all=_stage5_array(result.domain_defined_all, "domain_defined_all", N, bool),
        out_of_domain_any=_stage5_array(result.out_of_domain_any, "out_of_domain_any", N, bool),
        domain_evaluated=result.domain_evaluated,
        memory_s=result.config.stage4.antenna.memory_s)


def _memory_windows(result, memory_s, t_first, t_last):
    """The configuration-predicted antenna-memory windows of spec section 5.7 (1) (E_i^J, Lemma W) that can reach
    [t_first, t_last], for every target i: e = fl(fl(fl(n T_rep) + T_c) + tau_e), tau_e = fl(tau_rx + tau_i), tau_i =
    fl(2 R_i / c) (the Stage 3 delay of a target with v = 0, all three delay models). Read from the configuration and
    `signal.targets.delays` only. Returns (windows, T_rep): () and None for CW (E_i^J is empty: no frequency jump)."""
    cfg3 = result.config.stage4.stage3
    w = cfg3.waveform
    if not isinstance(w, _wf.LinearFMWaveform):
        return (), None
    T_rep = float(w.cfg.T_rep)
    T_c = float(w.cfg.Tc)
    c = float(cfg3.c)
    tau_rx = float(result.signal.targets.delays.rx_delay_s)
    out = []
    for i, spec in enumerate(cfg3.targets, start=1):
        tau_e = tau_rx + 2.0 * float(spec.range_m) / c
        out.extend(_jump_windows(i, T_rep, T_c, tau_e, memory_s, t_first, t_last))
    return tuple(out), T_rep


def _nanmax_or_inf(a):
    """NaN-ignoring maximum of a float64 array (V); +inf when no entry is a number (no finite bound established)."""
    v = a[~np.isnan(a)]
    return float(np.max(v)) if v.size else math.inf


def _unique_families(rows):
    """The boundary families of the given catalogue rows, each once (by name), in first-occurrence order."""
    seen = {}
    for r in rows:
        for f in r.families:
            if f.name not in seen:
                seen[f.name] = f
    return tuple(seen.values())


def _predicted_boundaries(rows, t0, t1, scale):
    """The boundary list B of spec section 5.2 for the filtered field: every predicted instant of every family of
    its constituents (section 4.3), distinct, ascending. Instants within a guard width outside [t0, t1] are included
    (pad = 4 delta_b at the record scale), because a valid sample closer than delta_b to a predicted boundary is
    refused whichever side of the record the boundary lies on (flag F-L7-4); guards are clipped to the record by the
    partition rule."""
    if not math.isfinite(scale):
        return ()
    pad = 4.0 * _delta_b(max(abs(t0), abs(t1)), scale)
    out = set()
    for f in _unique_families(rows):
        out.update(float(b) for b in f.instants(t0 - pad, t1 + pad).tolist())
    return tuple(sorted(out))


def _k_cell_term(c, w):
    """|k| A_hat (w^2 + Omega_dot + 2 r w + r2) (V/s^2) of one constituent at the angular-frequency ceiling w."""
    return abs(c.k) * c.A_hat * (w * w + c.omega_dot + 2.0 * c.r * w + c.r2)


def _k_cell_meeting(rows, inside):
    """K_cell of section 4.3 for one pattern of transition-set meetings (fsum over the rows, as `_k_cell`): the
    outside ceiling where the cell does not meet T_j, and max(inside, outside) where it does (flag F-L7-1: equal to
    the spec's 'inside' ceiling whenever inside >= outside; never smaller, so K_cell stays an upper bound of |u''| on a
    cell that meets T_j only partly)."""
    terms = []
    for r, ins in zip(rows, inside):
        c = r.constituent
        w = max(c.omega_ceiling_in, c.omega_ceiling_out) if ins else c.omega_ceiling_out
        terms.append(_k_cell_term(c, w))
    return math.fsum(terms)


def _k_cell_cells(t, rows, trans):
    """Per-cell K_cell array (V/s^2, length N - 1) for transition policy "filter" (spec sections 4.3, 5.2, 6): cell
    k meets T_j when the intersection of [t_k, t_{k+1}] with a half-open interval [a, z) of T_j has positive length
    (t_k < z and t_{k+1} > a, rule (i) of section 5.2). Only regular cells consume it (foh_error_bound_v, e_u)."""
    N1 = int(t.shape[0]) - 1
    if N1 <= 0:
        return np.zeros(0)
    if not rows:
        return np.zeros(N1)
    lo = t[:-1]
    hi = t[1:]
    meet = np.zeros((N1, len(rows)), dtype=bool)
    for j, ivs in enumerate(trans):
        for a_, z in ivs:
            k0 = int(np.searchsorted(hi, a_, side="right"))       # first cell with t_{k+1} > a
            k1 = int(np.searchsorted(lo, z, side="left"))         # cells k < k1 have t_k < z
            if k1 > k0:
                meet[k0:k1, j] = True
    pats, inv = np.unique(meet, axis=0, return_inverse=True)
    vals = np.array([_k_cell_meeting(rows, p.tolist()) for p in pats], dtype=np.float64)
    return vals[np.asarray(inv).reshape(-1)]


def _gap_intervals_open(trans, t0, t1):
    """The set G of transition policy "gap" (spec section 5.2): the union of the T_i of the filtered constituents,
    merged into disjoint intervals [g1, g2) and clipped to the record [t0, t1]; pieces of zero length are dropped.
    The unclipped merged ends are kept beside the clipped ones as two flags (run-1 correction, flag F-L7-7):
    open_lo = (unclipped g1 < t0), open_hi = (unclipped g2 > t1). Returns a tuple of (g1, g2, open_lo, open_hi),
    ascending, with the clipped g1, g2."""
    ivs = sorted(iv for tr in trans for iv in tr)
    merged = []
    for a_, z in ivs:
        if merged and a_ <= merged[-1][1]:
            if z > merged[-1][1]:
                merged[-1][1] = z
        else:
            merged.append([a_, z])
    out = []
    for a_, z in merged:
        g1 = a_ if a_ > t0 else t0
        g2 = z if z < t1 else t1
        if g2 > g1:
            out.append((float(g1), float(g2), bool(a_ < t0), bool(z > t1)))
    return tuple(out)


def _gap_intervals(trans, t0, t1):
    """The clipped (g1, g2) pairs of `_gap_intervals_open` (the parts of the set G as reported)."""
    return tuple((g1, g2) for g1, g2, _lo, _hi in _gap_intervals_open(trans, t0, t1))


def _gap_policy_mask(t, valid, G):
    """gap_masked of the policy-"gap" set G (spec section 5.2 "gap" item 3; run-1 correction of flag F-L7-7): a VALID
    sample strictly inside the UNCLIPPED merged interval, g1u < t < g2u. With the clipped ends this is g1 < t < g2,
    plus t = g1 = t0 when open_lo and t = g2 = t_{N-1} when open_hi. G: tuple of (g1, g2, open_lo, open_hi). Returns
    a bool (N,) array."""
    gap = np.zeros(int(t.shape[0]), dtype=bool)
    for g1, g2, lo, hi in G:
        i1 = int(np.searchsorted(t, g1, side="left" if lo else "right"))
        i2 = int(np.searchsorted(t, g2, side="right" if hi else "left"))
        if i2 > i1:
            gap[i1:i2] |= valid[i1:i2]
    return gap


def _cluster_ends(cat, rows, t0, t1, tau_mem):
    """Last boundary b_e of every boundary cluster of spec section 5.5 that can act on [t0, t1]: a cluster is the set
    of instants generated by one Stage 1 waveform boundary b through all families of the filtered constituents
    (shift families b + shift, echo families E_i(b)); b_e is its largest member. Clusters with b_e > t1 are dropped;
    clusters that end before t0 by more than tau_mem are not generated (they cannot reach the record). Empty for CW."""
    v = cat.view
    fams = _unique_families(rows)
    if v.gen_period is None or not fams:
        return ()
    P = v.gen_period
    offs = []
    for f in fams:
        if f.kind == "shift":
            offs.append(abs(f._shift))
        elif f.kind == "echo":
            offs.append(abs(float(f._echo_of(np.array([0.0]))[0])))
        else:
            raise _plain(f"internal: family kind {f.kind!r} has no boundary cluster (v = 0 scope)")
    M = max(offs)
    reach = min(tau_mem, (t1 - t0) + 2.0 * P) if math.isfinite(tau_mem) else 0.0
    B = _boundary_set(v, t0 - reach - M - 2.0 * P, t1 + M + 2.0 * P)
    if B.size == 0:
        return ()
    cols = []
    for f in fams:
        col = B + f._shift if f.kind == "shift" else np.asarray(f._echo_of(B), dtype=np.float64)
        if col.shape != B.shape:
            raise _plain("internal: a family does not map the boundary set one to one (v = 0 scope)")
        cols.append(col)
    be = np.max(np.vstack(cols), axis=0)
    return tuple(sorted(set(float(x) for x in be[be <= t1].tolist())))


def _phase_available(row, iq):
    """`phase_available` of a ledger entry (plan addendum 2, region ledger, phase-field table; container flag F-L7-3,
    revised by the run-1 correction). A configuration-only boolean (catalogue row kind and architecture; no sampled
    array is read): s target-sum rows True (both architectures: the Stage 5 result carries the target-sum phase
    field, per branch for I/Q); s leakage-sum rows True for the real architecture only, False for I/Q ("False for I/Q
    leakage-sum and feedthrough", addendum 2); u rows (LO and RF feedthrough) False. Used by both entry points
    (`_residual_evaluator` for `residual_bounds` and `propagate` difference, `_propagate_ledger` for field total)."""
    c = row.constituent
    if c.region != "s":
        return False
    if row.source[0] == "target":
        return True
    return not iq


def _propagate_ledger(cat, field, bounded_ledger):
    """Ledger of `propagate` (spec sections 5.4, 6, 7.1 (9); container flag F-7): one read-only record per u or s
    constituent and branch, in catalogue order, with `treatment` ("bounded" for field difference, "filtered_exact"
    for field total), `explicit_counts` (J_F per family under U-C-infinity, None otherwise) and `phase_available`.
    Bounded entries extend the records of the shared residual evaluator; filtered entries carry the same keys (M,
    M_prime and history None: no residual bound is formed for a filtered constituent)."""
    if field == "difference":
        out = []
        for e in bounded_ledger:
            d = dict(e)                       # phase_available already set by the shared evaluator
            d["treatment"] = _TREATMENT_BOUNDED
            out.append(_ro(d))
        return tuple(out)
    iq = len(cat.view.branches) > 1
    out = []
    for row in cat.rows:
        c = row.constituent
        if c.region not in _BOUNDED_REGIONS:
            continue
        out.append(_ro({"name": c.name, "region": c.region, "branch": c.branch, "k": c.k, "A_hat": c.A_hat,
                        "omega_floor": c.omega_floor, "omega_dot": c.omega_dot, "r": c.r, "M": None,
                        "M_prime": None, "families": tuple(f.name for f in row.families), "history": None,
                        "explicit_counts": None, "label": LABEL, "treatment": _TREATMENT_FILTERED,
                        "phase_available": _phase_available(row, iq)}))
    return tuple(out)


def _residual_components(k, residual, contrib):
    """Text naming the components of sum_r B_r at instant index k (run-1 correction, spec section 5.4 "ValueError
    naming the constituent", A2-01f): every region/branch key, largest B_r(t_k) first, each with its bounded
    constituents, largest contribution |k_i| U_i(t_k) + |D| |k_i| A_hat_i first. When the sum is NaN only the NaN
    keys and the NaN contributors are named. Naming only: no value here enters a bound field."""
    def val(arr):
        return float(arr[k]) if k < arr.shape[0] else math.nan

    keyvals = [(key, float(residual[key][k])) for key in residual]
    nan_mode = any(math.isnan(x) for _, x in keyvals)
    parts = []
    order = sorted(keyvals, key=lambda kv: (0, 0.0) if math.isnan(kv[1]) else (1, -kv[1]))
    for key, bv in order:
        cs = [(nm, val(arr)) for nm, arr in contrib.get(key, ())]
        if nan_mode:
            if not math.isnan(bv):
                continue
            cs = [(nm, x) for nm, x in cs if math.isnan(x)]
        else:
            cs.sort(key=lambda c: -c[1])
        if not cs and not nan_mode and bv == 0.0:
            continue
        inner = ", ".join(f"{nm!r} = {x!r} V" for nm, x in cs) if cs else "no bounded constituent"
        parts.append(f"region/branch {key!r}: B = {bv!r} V ({inner})")
    return "; ".join(parts) if parts else "no bounded constituent"


def _residual_check(eps_u, unmasked, res_sum, residual, contrib):
    """Residual refusal of spec section 5.4 / section 8 (3d), accepting form (comparison rule of section 8.0):
    accepted only if sum_r B_r <= eps_u at every unmasked instant (a NaN sum refuses); not evaluated when eps_u = +inf
    (residual_refusal_disabled), nor when eps_u is None (allowed by (2a) only when no u or s constituent exists, so
    sum_r B_r is identically 0). ValueError without a reason key naming the instant, the value and the components
    at that instant (`_residual_components`: region/branch keys and their bounded constituents, largest first; the
    NaN contributors for a NaN sum). The reported instant is the first unmasked NaN, otherwise the unmasked argmax."""
    if eps_u is None or not math.isfinite(eps_u):
        return
    idx = np.flatnonzero(unmasked)
    if idx.size == 0:
        return
    vals = res_sum[idx]
    if bool((vals <= eps_u).all()):
        return
    nan = np.flatnonzero(np.isnan(vals))
    k = int(idx[nan[0]]) if nan.size else int(idx[int(np.argmax(vals))])
    raise _plain(f"residual bound: sum_r B_r = {float(res_sum[k])!r} V at the unmasked instant index {k} exceeds "
                 f"residual_tolerance_v = {eps_u!r} V (spec section 5.4, check (3d)); components at that instant: "
                 f"{_residual_components(k, residual, contrib)}; filter field='total' when total_output_evaluated, "
                 f"or state residual_tolerance_v=math.inf to report the bound without refusal")


def _dc_note(start):
    """`validity_note` sentence of the dc_equilibrium start (spec section 5.6)."""
    return (f" Initial state dc_equilibrium (spec section 5.6): CW configuration with every v_i = 0, so the difference "
            f"field is constant by configuration; u_DC = {start.u_dc!r} V is the median of the valid samples of "
            f"difference_v, every valid sample lies within 2 e_in = {2.0 * start.e_in!r} V of it; x0 = -A^(-1) B u_DC "
            f"(output H(0) u_DC); initial_state_error_bound_v(t) = ||C e^(A (t - t0))||_2 ||A^(-1) B||_2 2 e_in "
            f"(pointwise modal value). The history condition H held.")


def _periodic_note_propagate(start, per, info):
    """`validity_note` sentences of a PERIODIC start of `propagate` (spec section 5.6): T_p and delta1 come from the
    period search on the configuration (DERIVED), not from a caller declaration."""
    return (f" Initial state PERIODIC: T_p = k* T_rep = {start.T_p!r} s (k* = {info.k_star}, {info.label}) and "
            f"delta1 = {start.delta1!r} V (2 e_in included) come from the period search of spec section 5.6 on the "
            f"Stage 5 configuration (DERIVED, provenance {start.provenance!r}); the aligned period is T_hat = "
            f"fl(t_s[k_p] - t_s[0]) = {start.T_hat!r} s with k_p = {start.k_p}; the residual |T_hat - T_p| <= 4 ulp(T_p) "
            f"is a floating-point evaluation limit (spec section 2), not enclosed. x* = (I - e^(A T_hat))^(-1) r0 with "
            f"r0 the state reached from rest at t_s[k_p] by method P. E_x = H + T + kappa_p (G e_u + beta W_g) = "
            f"{per.E_x!r} (6.1 state 2-norm) bounds ||x* - x_ref(t0)||_2 for the reference filter driven by the same "
            f"configuration since -inf, with G, beta over [0, T_hat] and gamma the certified enclosures of spec section "
            f"5.1; initial_state_error_bound_v(t) = ||C e^(A (t - t0))||_2 E_x (pointwise modal value). eta_s = "
            f"{per.eta_s!r} (solve and expm roundoff) is an ESTIMATE, added to output_error_estimate_v as gamma eta_s. "
            f"Acceptance: gamma (E_x + eta_s) + the other terms <= output_tolerance_v at every unmasked instant.")


def _propagate_stage3(result, a, rec):
    """Stage 3 and stage 4 of `propagate` (spec section 8 total order; sections 4.1-4.3, 5.2-5.7). SYNTHETIC.

    N = 1 -> "no_usable_instant" at (3b) (N = 1 rule, before (3a)). Classification of section 4.2 from the Stage 5
    flags; record-edge blocks of section 5.7 (1) when result.domain_evaluated["antenna_memory"] is True and memory_s >
    0; one reconstruction interval per block (section 5.7 (2)). (3a) "refuse" with any reconstruction interval ->
    "undefined_input" (details "domain_evaluated" = result.domain_evaluated); (3b) fewer than two valid samples (before
    a1 under "mask_to_end" with a reconstruction interval); (3c) history condition H for "periodic",
    "dc_equilibrium" and an "explicit" start with bounded constituents (condition (b) with the predicted windows);
    (3d) P1 / P2, the section 5.4 catalogue refusals, the period search and the PERIODIC record checks, the
    dc_equilibrium checks, the enclosure passes, the delta_b precondition, method P, the residual series and the
    residual refusal; (3e) "declared_bound" with no instant released; stage 4 the acceptance inequality."""
    if rec.single_instant:
        raise _no_usable("the record has one instant (N = 1 rule of spec section 8; check (3b))")
    t = rec.t_s
    N = rec.N
    t0 = float(t[0])
    tl = float(t[-1])
    s5 = _read_stage5_fields(result, a.field, N)
    cls, flags = _classify_stage5(s5.x, s5.uncertain, s5.domain_defined_all, s5.out_of_domain_any)
    mem_s = s5.memory_s
    mem_on = bool(s5.domain_evaluated["antenna_memory"]) and mem_s is not None and mem_s > 0.0
    windows, T_rep_w = ((), None)
    if mem_on:
        windows, T_rep_w = _memory_windows(result, mem_s, t0, tl)
    edge = _record_edge_runs(t, cls, windows, mem_s, T_rep_w) if (mem_on and windows) else ()
    und = _undefined_structure(t, cls, flags, edge_runs=edge, per_block=True)
    valid = cls == _CLASS_VALID
    policy = a.undefined_input_policy
    has_ri = len(und.intervals) > 0
    # (3a)
    if has_ri and policy == "refuse":
        raise _undefined_input_refusal(t, und, policy, s5.domain_evaluated)
    # (3b)
    trunc = has_ri and policy == "mask_to_end"
    if trunc:
        if int(valid[:und.a1].sum()) < 2:
            raise _no_usable(f"undefined_input_policy='mask_to_end' with a1 = {und.a1}: fewer than two valid samples "
                             f"before a1 to propagate (check (3b))")
    elif int(valid.sum()) < 2:
        raise _no_usable("fewer than two valid samples to propagate (check (3b))")
    # (3c) history condition H (spec section 5.6)
    bounded = a.field == "difference" and _has_bounded_rows(result)
    init = a.initial_state
    if init in (_START_PERIODIC, _START_DC) or (init == _START_EXPLICIT and bounded):
        _history_condition(t, und, init, policy, windows=windows if mem_on else None, memory_s=mem_s, T_rep=T_rep_w)
    # (3d): P1 / P2 (section 5.7 (3))
    if mem_on:
        if windows:
            _p1_check(t, windows, mem_s, T_rep_w)
        _p2_check(t, cls)
    # the record on which method P runs: truncated at a1 - 1 under mask_to_end with a reconstruction interval
    a1 = int(und.a1) if trunc else N
    te = t[:a1] if trunc else t
    t_end = float(te[-1])
    # (3d): catalogue (section 5.4 refusals) on the propagated record
    cat = _catalogue(result, t0, t_end)
    v = cat.view
    if any(r.constituent.region in _BOUNDED_REGIONS for r in cat.rows) != _has_bounded_rows(result):
        raise _plain("internal: the catalogue and the structural u/s test disagree")
    rows = _field_rows(cat, a.field, _BRANCH_REAL)
    U_in, U_p = _input_sums(rows)
    U_all = math.fsum(abs(r.constituent.k) * r.constituent.A_hat for r in cat.rows
                      if r.constituent.branch == _BRANCH_REAL)
    scale = v.T_rep
    trans = tuple(_transition_intervals(cat, r, t0, t_end) for r in rows)
    curvature = _k_cell_cells(te, rows, trans)
    boundaries = _predicted_boundaries(rows, t0, t_end, scale)
    # input error (section 5.3): bound from difference_error_bound_v, estimate from total_error_bound_v (D-J)
    if trunc:
        sel = valid[:a1]
        e_in = _nanmax_or_inf(s5.e_diff[:a1][sel])
        e_tot = _nanmax_or_inf(s5.e_total[:a1][sel])
    else:
        e_in = _nanmax_or_inf(s5.e_diff)
        e_tot = _nanmax_or_inf(s5.e_total)
    core = _filter_core(a.F)
    # (3d): initial-state checks that read the record or the configuration (section 5.6)
    period_info = None
    if init == _START_REST:
        start = _start_rest(core.n)
    elif init == _START_EXPLICIT:
        start = _start_explicit(a.x0, a.provenance, a.x0_bound_v)
    elif init == _START_PERIODIC:
        if v.wkind == "cw":
            raise _periodic_cw_refusal()
        rows3 = tuple((r.constituent.region, r.constituent.k, r.constituent.A_hat) for r in rows)
        period_info = _period_search(a.field, v.phase_model if v.wkind == "sawtooth" else None, v.n_c, rows3, e_in)
        if period_info.k_star is None:
            raise _no_period_refusal(period_info)
        T_p = float(period_info.k_star) * v.T_rep
        prov = (f"DERIVED: period search of spec section 5.6 on the Stage 5 configuration ({period_info.label}); "
                f"T_p = k* T_rep = {period_info.k_star} x {v.T_rep!r} s; delta1 includes 2 e_in")
        start = _start_periodic(t, T_p, period_info.delta1, prov)
    else:
        if v.wkind != "cw":
            raise _plain("initial_state='dc_equilibrium' needs a CW configuration (every v_i = 0), so that the "
                         "difference field is constant by configuration (spec section 5.6, check (3d))")
        start = _start_dc_equilibrium(core, s5.x, valid, e_in)
    periodic = start.mode == _START_PERIODIC
    # (3d): enclosure passes in the section 5.1 item 6 order (h_sp, h_sp' when a residual series is formed, e^{As}B
    # over T_hat and gamma for PERIODIC); later reads come from the single cache (CR-E1, CR-E2)
    evaluations = _enclosure_passes(core, hsp=True, dhsp=a.field == "difference",
                                    gb_T_p=(start.T_hat if periodic else None), gamma=periodic)
    inp_args = _PropagateInputs(boundaries=boundaries, input_sup_v=U_in, input_lipschitz_v_per_s=U_p,
                                curvature_v_per_s2=curvature, input_error_bound_v=e_in, eps_y=a.eps_y)
    zero_ivs = ()
    if a.transition_policy == "gap":
        zero_ivs = tuple(_ZeroInterval(g1, g2, U_in, _PART_ZERO, False, _CELL_FILL, lo, hi)
                         for g1, g2, lo, hi in _gap_intervals_open(trans, t0, t_end))
    declared = has_ri and policy == "declared_bound"
    dev_G = None
    recon_ivs = ()
    if declared:
        dev_G = max(a.declared_bound_v, U_all)
        recon_ivs = tuple(_ZeroInterval(r.g1, r.g2, dev_G, _PART_UNDEFINED, False, _CELL_UNDEFINED)
                          for r in und.intervals)
    intervals = zero_ivs + recon_ivs                     # reconstruction intervals last (their cells: "undefined")
    xe = s5.x[:a1] if trunc else s5.x
    ve = valid[:a1] if trunc else valid
    # (3d): delta_b precondition, method P, the section 5.3 rows and the interval masks
    ev = _samples_evaluate(inp_args, core, te, xe, ve, intervals, (), scale, start)
    h1 = _certified(core, "h1_upper")
    inp_est_scalar = (h1 + abs(core.D)) * e_tot          # ESTIMATE (D-J): never enters a bound field
    foh_v = np.full(N, ev.foh)
    inp_v = np.full(N, ev.inp)
    roundoff_v = np.full(N, ev.roundoff)
    inp_est = np.full(N, inp_est_scalar)
    out_est = roundoff_v + inp_est
    per = ev.per
    if per is not None:
        out_est = out_est + per.gamma * per.eta_s       # PERIODIC: eta_s through gamma (ESTIMATE, section 5.6)
    input_masked = ~valid
    if trunc:
        gap = np.full(N, math.inf)
        gap[:a1] = ev.gap
        init_v, _ = _initial_state_bound(core, t, start, None)   # REST or EXPLICIT (H refuses the others here)
        out_bound = np.full(N, math.inf)
        out_bound[:a1] = foh_v[:a1] + ev.gap + inp_v[:a1] + ev.init
        g_full = _gap_intervals_open(tuple(_transition_intervals(cat, r, t0, tl) for r in rows), t0, tl) \
            if a.transition_policy == "gap" else ()
        gap_masked = (_gap_policy_mask(t, valid, g_full)
                      | _interval_gap_mask(t, valid, [(r.g1, r.g2) for r in und.intervals]))
        gap_masked[:a1] = ev.gap_masked
        memory_masked = np.ones(N, dtype=bool)
        memory_masked[:a1] = ev.memory_masked
        masked = input_masked | gap_masked | memory_masked
        output = np.full(N, math.nan)
        output[:a1] = np.where(masked[:a1], math.nan, ev.y)
    else:
        gap = ev.gap
        init_v = ev.init
        out_bound = foh_v + gap + inp_v + init_v
        gap_masked = ev.gap_masked
        memory_masked = ev.memory_masked
        masked = input_masked | gap_masked | memory_masked
        output = np.where(masked, math.nan, ev.y)
    # (3d): residual series of the bounded constituents (section 5.4) through the single private evaluator
    led = ()
    residual = {}
    res_sum = np.zeros(N)
    history = None
    if a.field == "difference":
        history = _HISTORY_REST if start.mode == _START_REST else _HISTORY_WHOLE_PAST
        extra = tuple(e for r in und.intervals for e in (r.g1, r.g2)) if declared else ()
        series, led, contrib = _residual_evaluator(core, cat, te, history=history, extra_boundaries=extra,
                                                   eps_u=a.residual_tolerance_v)
        for key, s in series.items():
            full = np.full(N, math.inf)
            full[:te.shape[0]] = s
            residual[key] = full
        for key in residual:                             # fixed order of the evaluator keys ("u", then "s")
            res_sum = res_sum + residual[key]
        _residual_check(a.residual_tolerance_v, ~masked, res_sum, residual, contrib)
    total_dev = out_bound + res_sum
    # (3e): the late "no usable instant" of declared_bound (no instant released)
    if declared and not bool((~masked).any()):
        raise _no_usable("undefined_input_policy='declared_bound': no instant is released (every instant is masked; "
                         "check (3e))")
    # stage 4: acceptance inequality (accepting form)
    if per is None:
        _acceptance(a.eps_y, ~masked, out_bound + out_est,
                    tuple(zip(_SAMPLES_TERM_NAMES, (foh_v, gap, inp_v, init_v, roundoff_v, inp_est))))
    else:
        other = foh_v + gap + inp_v + roundoff_v + inp_est
        _acceptance_periodic(a.eps_y, ~masked, other, per,
                             (("foh_error_bound_v", foh_v), ("gap_error_bound_v", gap),
                              ("input_error_bound_v", inp_v), ("roundoff_estimate_v", roundoff_v),
                              ("input_error_estimate_v", inp_est)))
    # final state (sections 5.7 (4), 6)
    if trunc:
        final_state = np.full(core.n, math.nan)
        final_why = (" final_state is not defined (all NaN): a state that has passed an undefined input carries no "
                     "guarantee, and the state at t_s[a1 - 1] is not the state at the end of the record.")
    elif declared:
        if bool(valid[-1]) and not bool(memory_masked[-1]):
            final_state = ev.X[-1]
            final_why = (" final_state is the state reached with the reconstructed input at t_s[-1] (valid and not "
                         "memory_masked).")
        else:
            final_state = np.full(core.n, math.nan)
            final_why = (" final_state is not defined (all NaN): the last sample is "
                         + ("not valid" if not bool(valid[-1]) else "memory_masked")
                         + ", so no stated bound holds there for an EXPLICIT continuation.")
    else:
        final_state = ev.X[-1]
        final_why = ""
    tau = _tau_mem(core, U_in, a.eps_y)
    warm, reset = _indicators(t, tau, _cluster_ends(cat, rows, t0, tl, tau))
    ledger = _propagate_ledger(cat, a.field, led)
    # validity note
    eps_u = a.residual_tolerance_v
    disabled = eps_u is not None and eps_u == math.inf
    note = _PROPAGATE_VALIDITY_NOTE
    if a.field == "difference":
        note += (f" Field difference_v: every u and s constituent is bounded per constituent (ledger treatment "
                 f"'bounded') by Theorem U-C from t_s[0] (REST) or U-C-infinity over the whole past (non-rest start, "
                 f"after the history condition H held); history used: {history}. residual_bound_v is a guarantee "
                 f"under the stated hypotheses, not the size of the residual.")
        if history == _HISTORY_REST and len(led) > 0:
            note += " CERTIFICATION STATUS (enclosure_basis): " + F8_STATUS_NOTE
        if disabled:
            note += (" residual_tolerance_v = math.inf: the residual bound is reported and never refused "
                     "(residual_refusal_disabled = True); with math.inf an accepted output_v of the difference field "
                     "can differ from the response to the full v_IF by as much as total_deviation_bound_v, which is "
                     "of the order of U_in on scaled scenes.")
        elif eps_u is None:
            note += " No u or s constituent exists: sum_r B_r is 0 and no residual refusal applies."
        else:
            note += f" Residual refusal: sum_r B_r <= residual_tolerance_v = {eps_u!r} V at every unmasked instant."
    else:
        note += (" Field total_v (total_output_evaluated): every region is inside the samples and is filtered by "
                 "method P (ledger treatment 'filtered_exact'); no constituent is bounded, residual_bound_v is empty "
                 "and total_deviation_bound_v equals output_error_bound_v.")
        if disabled:
            note += (" residual_tolerance_v = math.inf was given (residual_refusal_disabled = True); no residual "
                     "refusal exists for field total.")
    # machine-readable certification status per bound field (code review R6.2aC-01); since the F-8 decision of
    # 2026-11-25 both histories (REST and whole past) consume the certified full norms only
    if not residual or len(led) == 0:
        # no bounded constituent: the residual series are not built from any enclosure (same as residual_bounds)
        basis = _filtered_enclosure_basis(empty_fields=("residual_bound_v",))
    else:
        basis = _filtered_enclosure_basis()
    if a.transition_policy == "gap":
        note += (f" Transition policy gap (spec section 5.2): {len(zero_ivs)} merged transition interval(s) of the "
                 f"filtered constituents, clipped to the record, are zero-filled as interval-level parts with dev = "
                 f"U_in; their valid interior samples are gap_masked and later instants memory_masked until "
                 f"U_in Theta_bar <= eps_y/2.")
    else:
        note += " Transition policy filter (spec section 5.2, Departure D-K): no instant is masked by the policy."
    if trunc:
        t_a1 = float(t[a1])
        note += (f" Policy mask_to_end (spec section 5.7 (4)) applied: {len(und.intervals)} reconstruction "
                 f"interval(s); a1 = {a1}, t_s[a1] = {t_a1!r} s. The state is propagated up to t_s[a1 - 1] only. For "
                 f"every k >= a1 output_v is NaN and memory_masked is True, and gap_error_bound_v, "
                 f"output_error_bound_v, residual_bound_v and total_deviation_bound_v are +inf (no bound is "
                 f"established there); foh_error_bound_v and input_error_bound_v describe the input propagated before "
                 f"a1. For k < a1 every field equals that of the same call on the record truncated at a1 - 1.")
        policy_prov = MappingProxyType({"applied": True, "policy": "mask_to_end",
                                        "reconstruction_intervals": len(und.intervals), "a1": a1, "t_a1_s": t_a1,
                                        "propagated_instants": a1})
    elif declared:
        note += (f" Policy declared_bound (spec section 5.7 (4)) applied to {len(und.intervals)} reconstruction "
                 f"interval(s): declared_bound_v = U = {a.declared_bound_v!r} V (provenance "
                 f"{a.declared_bound_provenance!r}) is the caller's statement |v(s)| <= U for the complete mixer IF "
                 f"voltage on every reconstruction interval (ASSUMED; never derived from the samples). dev_G = max(U, "
                 f"U_all) = {dev_G!r} V with U_all = sum |k| A_hat over every catalogue row = {U_all!r} V; each "
                 f"reconstruction interval is one interval-level part of kind 'undefined' propagated with zero input; "
                 f"its ends join every bounded constituent as the family 'undefined'.")
        policy_prov = MappingProxyType({"applied": True, "policy": "declared_bound",
                                        "reconstruction_intervals": len(und.intervals),
                                        "declared_bound_v": a.declared_bound_v,
                                        "declared_bound_provenance": a.declared_bound_provenance,
                                        "U_all_v": U_all, "dev_G_v": dev_G, "status": "ASSUMED (caller declaration)"})
    else:
        policy_prov = MappingProxyType({"applied": False})
    note += final_why
    if start.mode == _START_DC:
        note += _dc_note(start)
    elif start.mode == _START_PERIODIC:
        note += _periodic_note_propagate(start, per, period_info)
    else:
        note += _initial_state_note(start, per)
    if start.mode in (_START_PERIODIC, _START_DC) or (start.mode == _START_EXPLICIT and bounded):
        note += " History condition H of spec section 5.6 checked at (3c) and held."
    pd = per.details if per is not None else None
    ist = dict(_initial_state_provenance(start, per, ev))
    if start.mode == _START_DC:
        ist.update({"u_dc_v": start.u_dc, "e_in_v": start.e_in, "dc_scale": start.dc_scale,
                    "kinds": MappingProxyType({"u_dc_v": "value (median of valid samples)", "e_in_v": "bound",
                                               "dc_scale": "bound factor ||A^-1 B||_2 2 e_in"})})
    if period_info is not None:
        ist.update({"status": "DERIVED (period search of spec section 5.6 on the configuration)",
                    "period_search":MappingProxyType({"k_star": period_info.k_star, "label": period_info.label,
                                                       "n_c": period_info.n_c, "delta1_v": period_info.delta1})})
    provenance = MappingProxyType({
        "entry_point": "propagate", "input_provenance": "stage5", "label": LABEL, "field": a.field,
        "specification": "docs/reviews/6.2a_if_propagation_preregistration.md, revision 8 + section 22.10",
        "filter": core.design, "realization": "fmcwsim.if_filter.state_space (D6.1-10), used unchanged",
        "derived_inputs": MappingProxyType({
            "input_sup_v": U_in, "input_lipschitz_v_per_s": U_p, "U_all_v": U_all,
            "curvature_v_per_s2": "per-cell array (K_cell, section 4.3)",
            "curvature_min_v_per_s2": float(np.min(curvature)) if curvature.size else None,
            "curvature_max_v_per_s2": float(np.max(curvature)) if curvature.size else None,
            "status": "DERIVED (configuration closed forms, spec section 4.3)"}),
        "input_error": MappingProxyType({
            "e_in_v": e_in, "e_in_source": "nanmax difference_error_bound_v (Stage 5 kind bound)",
            "e_total_v": e_tot, "e_total_source": "nanmax total_error_bound_v, treated as an ESTIMATE (section 4.1 "
                                                  "fact 4, D-J)",
            "index_set": "valid samples with k < a1" if trunc else "every instant (NaN-ignoring)"}),
        "transition_policy": a.transition_policy, "transition_intervals": sum(len(x) for x in trans),
        "gap_intervals": len(zero_ivs), "delta_b_scale_s": scale, "boundaries": len(ev.guards),
        "expm_calls": ev.expm_calls, "distinct_widths": ev.distinct_widths, "cancellation_factor": ev.Gamma,
        "antenna_memory": MappingProxyType({"evaluated_with_memory": mem_on, "memory_s": mem_s,
                                            "predicted_windows": len(windows),
                                            "record_edge_blocks": len(edge)}),
        "residual": MappingProxyType({"history": history, "residual_tolerance_v": eps_u,
                                      "refusal_disabled": disabled,
                                      "basis": basis["residual_bound_v"]}),
        "undefined_input_policy": policy, "undefined_inputs": policy_prov,
        "initial_state": MappingProxyType(ist)})
    return FilteredIF(
        t_s=t, output_v=_ro_arr(output), initial_state=_ro_arr(ev.x0), final_state=_ro_arr(final_state),
        foh_error_bound_v=_ro_arr(foh_v), gap_error_bound_v=_ro_arr(gap), input_error_bound_v=_ro_arr(inp_v),
        initial_state_error_bound_v=_ro_arr(init_v), output_error_bound_v=_ro_arr(out_bound),
        residual_bound_v=MappingProxyType({k: _ro_arr(s) for k, s in residual.items()}),
        total_deviation_bound_v=_ro_arr(total_dev), memory_horizon_s=tau,
        roundoff_estimate_v=_ro_arr(roundoff_v), input_error_estimate_v=_ro_arr(inp_est),
        output_error_estimate_v=_ro_arr(out_est), masked=_ro_arr(masked, bool), input_masked=_ro_arr(input_masked, bool),
        gap_masked=_ro_arr(gap_masked, bool), memory_masked=_ro_arr(memory_masked, bool),
        warm_up=_ro_arr(warm, bool), reset_memory=_ro_arr(reset, bool), sample_class=_ro_arr(cls, np.int64),
        ledger=ledger, field=a.field, input_provenance="stage5", initial_state_mode=start.mode,
        initial_state_provenance=start.provenance, initial_state_bound_v=start.eta,
        kappa_p=None if pd is None else pd["kappa_p"], max_power_norm=None if pd is None else pd["max_power_norm"],
        gamma=None if pd is None else pd["gamma"], E_x=None if pd is None else pd["E_x"],
        J=None if pd is None else pd["J"], H=None if pd is None else pd["H"], T=None if pd is None else pd["T"],
        periodic_details=pd, undefined_intervals=tuple(r.record for r in und.intervals),
        enclosure_evaluations=evaluations, undefined_input_policy=policy, declared_bound_v=a.declared_bound_v,
        declared_bound_provenance=a.declared_bound_provenance, undefined_dev_v=dev_G,
        cell_counts=_cell_counts(ev.part.category, extra_undefined=(N - a1) if trunc else 0), parts=ev.part.parts,
        state_norm_max=float(np.max(np.linalg.norm(ev.X, axis=1))), residual_refusal_disabled=disabled,
        section_order=core.section_order, validity_note=note, provenance=provenance,
        enclosure_basis=basis)


# ------------------------------------------------------------------------------------------------------- public API
def modes(filt) -> FilterModes:
    """Modal data and certified enclosures of a 6.1 filter (spec sections 5.1, 6). SYNTHETIC.

    Helper rule: check A1 on `filt` (IA("filt")) before any pass. Then the h_sp pass (h1_upper, hsup_upper) and, only
    if it is accepted, the h_sp' pass (dh1_upper) (spec section 5.1 item 6 order). Returns a FilterModes whose
    h1_upper (1), hsup_upper (1/s) and dh1_upper (1/s) are CERTIFIED upper enclosures (kind bound) multiplied by
    (1 + 1e-9), read from the single enclosure cache (`_certified`); residues (1/s), poles (rad/s), D, sigma (1/s),
    K_h (1/s) and theta_bar are closed forms of the 6.1 design; modal_crosscheck is an ESTIMATE.
    Raises ValueError "enclosure_resource_limit" (spec section 5.1 item 6) when a pass needs more than
    ENCLOSURE_MAX_EVALUATIONS evaluations: a resource limit, never a statement that the design is invalid."""
    F = _a1_filter(filt)
    core = _filter_core(F)
    evaluations = _enclosure_passes(core, hsp=True, dhsp=True)
    return FilterModes(
        residues=core.residues, poles=core.poles, D=core.D, sigma=core.sigma, K_h=core.K_h,
        h1_upper=_certified(core, "h1_upper"), dh1_upper=_certified(core, "dh1_upper"), theta_bar=core.theta_bar,
        hsup_upper=_certified(core, "hsup_upper"), enclosure_evaluations=evaluations,
        modal_crosscheck=_modal_crosscheck(core), validity_note=_MODES_VALIDITY_NOTE)


def period_enclosures(filt, T_p):
    """G and beta of spec section 5.1 for one period T_p > 0 (s). SYNTHETIC.

    Returns the read-only mapping {"G": G (s), "beta": beta (1/s), "evaluations": count of the e^{As}B pass,
    "interval_s": the horizon T of section 5.1 item 5 actually used (s, <= T_p)}. G >= int_0^{T_p} ||e^{As}B||_2 ds and
    beta >= sup_{[0, T_p]} ||e^{As}B||_2 are CERTIFIED upper enclosures multiplied by (1 + 1e-9) (`_certified`, the
    same cache that PERIODIC propagation reads). Runs only the e^{As}B pass (gamma is a separate pass).
    Helper rule: A1 on `filt` (IA("filt")), then T_p R-real, finite and > 0 (IA("T_p")), before any pass. Raises
    ValueError "enclosure_resource_limit" (quantity "G/beta", with T_p) when the pass needs more than
    ENCLOSURE_MAX_EVALUATIONS evaluations."""
    F = _a1_filter(filt)
    v = _rreal(T_p)
    if v is None or not math.isfinite(v) or not v > 0.0:
        raise _ia("T_p", "not a real, finite number > 0")
    core = _filter_core(F)
    _enclosure_passes(core, gb_T_p=v)
    rec = _pass_record(core, _PASS_EASB, v)
    return MappingProxyType({"G": _certified(core, "G", v), "beta": _certified(core, "beta", v),
                             "evaluations": rec.evaluations, "interval_s": rec.interval_s})


def constituents(result, t0=None, t1=None) -> tuple:
    """Constituent catalogue of spec section 4.3 on the bound interval [t0, t1] (mixer time, s). SYNTHETIC;
    descriptive (no bound field); configuration closed forms only, never a sampled extremum.

    `result` is a Stage 5 result, read by attribute and item access only (section 7.1: configuration, instants and
    the closed list of section 7.1 (1)). t0, t1: None (default) = result.t_s[0], result.t_s[-1] (flag F-L6-1: the
    spec fixes only the signature); otherwise finite floats with t0 <= t1 (the descriptive helpers are outside the
    section 8.0 audit). Returns one Constituent per catalogue row and branch: name (e.g. "d:target1", "s:leak0",
    "u:feed0:target1"), region (d / u / s), branch ("real", or "I" / "Q"), k (1, or 1 + gain_error on Q for the d and
    s rows), A_hat (V, >= |a_i| on [t0, t1]), omega_floor (rad/s; None for the d rows, which are never bounded),
    omega_ceiling_out / omega_ceiling_in (rad/s), omega_dot (rad/s^2), r (1/s), r2 (1/s^2), families {name: read-only
    instants in [t0, t1] (s)} (L, E<i>, P<i>, "B+tau_L:<path>"; never merged across families, D-B), spacing {name:
    T_F (s) or None}, derivation (strings, key "source" names the target, leakage path or LO).
    Raises the section 5.4 catalogue refusals (ValueError naming the constituent)."""
    return tuple(r.constituent for r in _catalogue(result, t0, t1).rows)


def transition_set(result, constituent):
    """T_i = union over b in B of [b + min(tau_lo, tau_e), b + max(tau_lo, tau_e)) (spec section 4.3), tau_e =
    tau_rx + tau_i (target; the end is the E_i instant generated by b) or tau_L,j (leakage). SYNTHETIC; descriptive.
    Returns the half-open intervals (start, end) (s, tuple of float pairs, ascending; flag F-L6-1) that meet the
    record span [result.t_s[0], result.t_s[-1]]; empty for the LO feedthrough and for CW. `constituent` is a
    Constituent of `constituents(result, ...)` (matched by name and branch)."""
    cat = _catalogue(result)
    for row in cat.rows:
        c = row.constituent
        if c.name == constituent.name and c.branch == constituent.branch:
            return _transition_intervals(cat, row, cat.t0, cat.t1)
    raise _plain(f"transition_set: no constituent {constituent.name!r} (branch {constituent.branch!r}) in the "
                 "catalogue of this result")


def input_period(result, field) -> PeriodInfo:
    """Period search of spec section 5.6 (k*, label, N_c per segment, delta1). SYNTHETIC; closed forms.

    N_c,s = fl(int_segment f dt) of every Stage 1 segment from the closed form (sawtooth: ramp f0 T_c + S T_c^2 / 2,
    idle f0 T_idle when T_idle > 0; triangle: f0 T_c + B T_c / 2 for each ramp). SFCW (run-1 correction, flag
    F-L6-5): the carrier cycles per repetition of each step, [phi(t + T_rep) - phi(t)] / 2 pi, by phase convention:
    'coherent' fl(f_s T_rep) per step, 'continuous' C_rep = fsum_s f_s T_step at every step, 'reset' 0.
    Difference field: k* = 1 for the 'vco' and 'reset' phase models of the SAWTOOTH only (spec wording; flag F-L6-5);
    total field: the least k* <= 64 of `_period_search`. delta1 (V) = sum |k_i| A_hat_i 2 pi max_s dist(k* m_i N_c,s, Z)
    over the catalogue rows of the filtered field, WITHOUT the 2 e_in term (this helper reads no Stage 5 error field,
    section 7.1; `propagate` adds 2 e_in; flag F-L6-4); for I/Q the branch with the largest delta1 is reported.
    CW has no repetition period: ValueError naming "dc_equilibrium" (`_periodic_cw_refusal`)."""
    if field not in FIELDS:
        raise _plain(f"input_period: field must be one of {FIELDS}")
    cat = _catalogue(result)
    v = cat.view
    if v.wkind == "cw":
        raise _periodic_cw_refusal()
    pm = v.phase_model if v.wkind == "sawtooth" else None
    best = None
    for (bname, _k) in v.branches:
        rows = tuple((r.constituent.region, r.constituent.k, r.constituent.A_hat)
                     for r in _field_rows(cat, field, bname))
        info = _period_search(field, pm, v.n_c, rows, 0.0)
        if best is None or (info.delta1 is not None and best.delta1 is not None and info.delta1 > best.delta1):
            best = info
    return best


def residual_bounds(filt, result, *, initial_state="rest", t0=None, extra_boundaries=()) -> ResidualBounds:
    """Theorem U-C residual bound series at result.t_s, REST from result.t_s[0] (spec sections 5.4, 6; D1).
    SYNTHETIC; kind bound (V).

    Order: A1, A2 (initial_state "rest" only), A8 (t0 None only, [REVISAR-DIEGO]), A13 (extra_boundaries), all before
    `result` is read; then (2b) on result.t_s (N = 1 accepted); then only the section 5.4 catalogue refusals
    (ValueError naming the constituent) and "enclosure_resource_limit" (h_sp pass, then h_sp' pass).

    Returns a ResidualBounds: `series` {region: read-only float64 (N,) array at t_s} for regions "u" and "s" (I/Q
    architecture: keys "u/I", "u/Q", "s/I", "s/Q"; flag F-7), each B_r(t) = sum_i |k_i| U_i(t) + |D| sum_i |k_i|
    A_hat_i of Theorem U-C under H(i) on [t_s[0], t] for the bounded (u, s) constituents of the catalogue, with
    extra_boundaries added to every bounded constituent as the family "undefined"; the bound consumes the certified
    section 5.1 full norms dh1_upper >= int_0^{t-t0} |h_sp'| and h1_upper >= int_0^{t-t0} |h_sp| (read through
    `_certified`; flag F-8, researcher decision 2026-11-25, option B) in place of the partial integrals; the F-PI
    partial-integral enclosures (NOT certified) are not consumed. `enclosure_basis` {series key: basis}:
    ENCLOSURE_BASIS_CERTIFIED (ENCLOSURE_BASIS_NONE when the catalogue has no bounded constituent);
    `validity_note` = F8_STATUS_NOTE; `ledger`: one read-only record per bounded constituent and branch (no
    `treatment`: added by `propagate`); `enclosure_evaluations`; `qualification` = the exact string QUALIFICATION. The
    series is a bound under the stated hypotheses, not the size of the residual, and it is not qualified by the
    record's sample classes (FilteredIF.residual_bound_v is the record-qualified bound)."""
    a = _stage1_residual(filt, initial_state, t0, extra_boundaries)
    rec = _stage2_residual(result)
    cat = _catalogue(result, float(rec.t_s[0]), float(rec.t_s[-1]))
    core = _filter_core(a.F)
    evaluations = _enclosure_passes(core, hsp=True, dhsp=True)
    series, ledger, _contrib = _residual_evaluator(core, cat, rec.t_s, history=_HISTORY_REST,
                                                   extra_boundaries=a.extra_boundaries, eps_u=None)
    sb = ENCLOSURE_BASIS_CERTIFIED if len(ledger) > 0 else ENCLOSURE_BASIS_NONE
    return ResidualBounds(t_s=rec.t_s, series=MappingProxyType({k: _ro_arr(s) for k, s in series.items()}),
                          ledger=ledger, enclosure_evaluations=evaluations,
                          enclosure_basis=MappingProxyType({k: sb for k in series}))


def propagate_samples(filt, t_s, u_v, *, initial_state="rest", x0=None, provenance=None, x0_bound_v=None,
                      boundaries=(), uncertain=None, zero_intervals=(), undefined=None,
                      input_sup_v, input_lipschitz_v_per_s, curvature_v_per_s2, input_error_bound_v=0.0,
                      periodic=None, undefined_input_policy="mask_to_end", declared_bound_v=None,
                      declared_bound_provenance=None, output_tolerance_v) -> FilteredIF:
    """Propagate caller samples through the 6.1 filter (spec sections 5.2-5.7, 6). SYNTHETIC.

    Arguments: spec section 8.0 rows MS-01 ... MS-20 (fail-closed, nothing coerced); declared quantities
    (input_sup_v V, input_lipschitz_v_per_s V/s, curvature_v_per_s2 V/s^2, input_error_bound_v V, periodic, x0,
    x0_bound_v, declared_bound_v) are ASSUMED statements of the caller. Validation order: stage 1 (A1, A2, A3, A4, A5,
    A6, A9, A10, A11, A14, A15, A16, A17, A18), stage 2 ((2b), (2c), (2c'), (2d); N = 1 rule), stage 3, stage 4.

    Returns a FilteredIF (SYNTHETIC): output_v = C x_k + D u_k of method P (spec section 5.2) at the valid unmasked
    instants (NaN where masked); bound fields (kind bound, V; sums of certified bounds, enclosures read through the
    single section 5.1 cache): foh_error_bound_v, gap_error_bound_v, input_error_bound_v,
    initial_state_error_bound_v, output_error_bound_v, total_deviation_bound_v; estimate fields (no guarantee):
    roundoff_estimate_v, input_error_estimate_v (0), output_error_estimate_v. Refuses (ValueError) when the stated
    total exceeds output_tolerance_v at an unmasked instant ("output_tolerance_exceeded").

    Undefined inputs (spec section 5.7, layer 4): samples are classified per section 5.7 (5) (declared closed
    intervals, the boolean `undefined` mask, non-finite unflagged samples); reconstruction intervals are the maximal
    runs of undefined cells; the policy 'refuse' raises "undefined_input" (3a), 'mask_to_end' returns the
    truncated-record result up to a_1 and +inf bounds / NaN output / memory_masked after it, 'declared_bound' adds one
    interval-level part of kind "undefined" per reconstruction interval with the ASSUMED bound
    max(declared_bound_v, input_sup_v) (no estimate enters it).

    Initial states (spec section 5.6, layer 5): 'rest' (x0 = 0); 'explicit' (the caller's x0, ASSUMED; with
    x0_bound_v = eta, initial_state_error_bound_v(t) = ||C e^{A(t - t0)}||_2 eta, otherwise 0 and validity_note says
    that no initial-state error is bounded); 'periodic' (periodic = (T_p, delta1, provenance), ASSUMED): (3c) history
    condition H (a) -> "undefined_history" under every policy when the record has a reconstruction interval ("refuse"
    gives "undefined_input" first, at (3a)); (3d) record shorter than T_p (no reason key) and grid alignment
    ("period_grid_mismatch"); x* = (I - e^{A T_hat})^{-1} r0; E_x (bound, the certified G, beta over [0, T_hat] and
    gamma); acceptance gamma (E_x + eta_s) + the other terms <= output_tolerance_v, refusal details = the 14-key mapping
    of periodic_details without a reason key."""
    a = _stage1_samples(filt, t_s, u_v, initial_state, x0, provenance, x0_bound_v, boundaries, uncertain,
                        zero_intervals, undefined, input_sup_v, input_lipschitz_v_per_s, curvature_v_per_s2,
                        input_error_bound_v, periodic, undefined_input_policy, declared_bound_v,
                        declared_bound_provenance, output_tolerance_v)
    s2 = _stage2_samples(a)
    return _samples_stage3(a, s2)


def propagate(filt, result, *, field="difference", initial_state="rest", x0=None, provenance=None, x0_bound_v=None,
              transition_policy="filter", undefined_input_policy="mask_to_end", declared_bound_v=None,
              declared_bound_provenance=None, output_tolerance_v, residual_tolerance_v=None) -> FilteredIF:
    """Propagate the Stage 5 real-channel IF voltage through the 6.1 filter (spec sections 4-7). SYNTHETIC.

    `residual_tolerance_v` is required whenever bounded constituents exist; math.inf is accepted as the explicit
    statement that the residual bound is reported and never refused (residual_refusal_disabled = True): with math.inf
    an accepted output_v of the difference field can differ from the response to the full v_IF by as much as
    total_deviation_bound_v. Validation order: stage 1 (A1, A2, A3, A4, A5, A6, A7, A9, A12), stage 2 ((2a), (2b),
    (2d)), stage 3 ((3a) ... (3e), `_propagate_stage3`), stage 4.

    Inputs read from `result` (attribute access, spec sections 4.1, 7.1): t_s; difference_v (or total_v for
    field="total"); difference_error_bound_v (kind bound) and total_error_bound_v (treated as an ESTIMATE, D-J);
    uncertain, domain_defined_all, out_of_domain_any, domain_evaluated; the configuration below result.config.
    Bound fields: foh_error_bound_v, gap_error_bound_v, input_error_bound_v, initial_state_error_bound_v,
    output_error_bound_v, residual_bound_v, total_deviation_bound_v, memory_horizon_s (V; s), each a sum of bounds
    that consumes the certified enclosures of section 5.1 only through `_certified`, with U_in, U', K_cell DERIVED
    configuration closed forms; +inf where no finite bound is established. Under a REST start the Theorem U-C
    residual uses the certified full norms h1_upper / dh1_upper (flag F-8, researcher decision 2026-11-25), so
    `enclosure_basis` marks every non-empty bound field ENCLOSURE_BASIS_CERTIFIED; the F-PI partial-integral
    enclosures are not consumed. ESTIMATED (never in a bound field):
    roundoff_estimate_v, input_error_estimate_v, output_error_estimate_v. Not certified: the floating-point evaluation
    of the bound formulas (no interval arithmetic) and the slack delta_i of the antenna-memory windows (empirical)."""
    a = _stage1_propagate(filt, field, initial_state, x0, provenance, x0_bound_v, transition_policy,
                          undefined_input_policy, declared_bound_v, declared_bound_provenance, output_tolerance_v,
                          residual_tolerance_v)
    rec = _stage2_propagate(result, a)
    return _propagate_stage3(result, a, rec)
