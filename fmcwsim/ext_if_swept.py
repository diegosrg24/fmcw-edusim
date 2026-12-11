"""Extension PB1 -- DECLARED INPUT BOUNDS OF AN OSCILLATING ECHO ON A SWEPT OR STEPPED CARRIER (sawtooth with or without idle time,
triangle, SFCW) for the E6 IF-chain propagation. SYNTHETIC.

Record: build_ext/PB1/IMPLEMENTATION_NOTES.md (derivations, hypotheses, limits, reuse map), DECISIONS_PENDING.md.

WHAT IT DOES. `ext_if.declared_inputs` / `ext_if.propagate` REFUSE an oscillating target on a swept or stepped waveform
(parameter 'waveform') because the sup / Lipschitz / curvature of that echo and the segment-boundary ("transition") sets were derived
for the oscillating CW echo only. This module derives them for the chirped / stepped carrier and hands them to the ACCEPTED machinery:
the output of the chain is still `if_iq.propagate_chain` (exact first-order-hold maps, certified per-section norms, split cells at the
declared boundaries); this module only supplies the DECLARED INPUT STATEMENTS of the oscillating row (sup U, per-cell Lipschitz L,
per-cell curvature K, boundaries) and the transition intervals. It is reached through `ext_if.propagate(..., oscillating_swept='derived')`
(an explicit opt-in: the default keeps the E6 refusal, see DECISIONS_PENDING PB1-D1).

MODEL (what each statement is).
  EXACT relation       the echo received at the antenna port at u was reflected at t_r, c (u - t_r) = R(t_r) (E3a), transmitted at
                       t_tx = u - tau(u), tau = 2 R(t_r) / c; dt_tx/du = kappa = (1 - beta_r) / (1 + beta_r), beta_r = v(t_r) / c.
                       The difference-band phase of the mixer (accepted 5.3 arrangement, mixer time t, u = t - tau_rx) is
                       Theta(t) = phi_TX(t - tau_lo) - phi_TX(t_tx) + const, so  Theta' / 2 pi = f(t - tau_lo) - kappa f(t_tx).
  MODEL approximation  the echo amplitude a(u) = C f_echo(u)^(-p) R(t_r)^(-2) (E3b: Stage 3.2 range equation at the range of reflection,
                       zeroth order in v / c, times the Stage 4 antenna law f^(-p), p = 1 for 'constant_gain', 0 otherwise). It is
                       VERIFIED on the record (|V| R^2 f_echo^p constant to AMPLITUDE_MODEL_TOL) before it is used, never assumed.
  NUMERICAL            the boundary echo instants E_b (forward retarded-time roots, bracketed Newton on the accepted E3a solver),
  DISCRETIZATION       and, through propagate_chain, the exact FOH discretization.
  EDUCATIONAL          point target, one propagation speed, radar at rest, ideal cascade (E6), ideal waveform (Stage 1).
  SIMPLIFICATION

DERIVED CONSTANTS (per oscillating target, in-project derivations, oracle-checked in tests/test_ext_b1_*.py).
 With beta_m = v_m / c < 1, v_m = 2 pi f_m x_r, a_m = (2 pi f_m)^2 x_r, j_m = (2 pi f_m)^3 x_r, R_lo = R_mean - x_r, R_hi = R_mean + x_r,
 kappa_lo = (1 - beta_m) / (1 + beta_m), kappa_hi = 1 / kappa_lo, f in [f_min, f_max], slope |s| <= S (S = 0 for SFCW):
  |D|max     = max |2 R / c + tau_rx - tau_lo| over R in {R_lo, R_hi}                         (D = t - tau_lo - t_tx, delay differential)
  Outside every transition interval LO and transmit instant are in the SAME segment, so f(t - tau_lo) - f(t_tx) = s D and
     Theta' / 2 pi = s D + (1 - kappa) f(t_tx),      1 - kappa = 2 beta_r / (1 + beta_r)
     omega_out = sup |Theta'|   = 2 pi [ S |D|max + f_max 2 beta_m / (1 - beta_m) ]
     Theta''   = 2 pi [ s (1 - kappa^2) - kappa_t f(t_tx) ],  kappa_t = -2 a_r / (c (1 + beta_r)^3)
     Omega_out = sup |Theta''|  = 2 pi [ S 4 beta_m / (1 - beta_m)^2 + f_max 2 a_m / (c (1 - beta_m)^3) ]
  Inside a transition interval (LO already in the new segment, the transmit instant still in the old one) the two frequencies differ by at
  most the full sweep:
     omega_in  = 2 pi max(f_max - kappa_lo f_min, kappa_hi f_max - f_min)  (the triangle keeps omega_out: f is continuous and S-Lipschitz)
     Omega_in  = 2 pi [ S (1 + kappa_hi^2) + f_max 2 a_m / (c (1 - beta_m)^3) ]   (slopes s_LO and kappa^2 s_tx differ)
  Amplitude a = C f_e^-p R_r^-2 (f_e = kappa f(t_tx), R_r = R(t_r)), l = a'/a = -2 q - p g, q = R_r'/R_r, g = f_e'/f_e, R_r' = v_r / (1 + beta_r):
     g1 = sup |g| <= (kt f_max + kappa_hi^2 S) / (kappa_lo f_min),  kt = 2 a_m / (c (1 - beta_m)^3)
     ktt = sup |kappa_tt| <= (2 / c) [ j_m / (1 - beta_m)^4 + 3 a_m^2 / (c (1 - beta_m)^5) ],  f_e'' = kappa_tt f + 3 kappa kappa_t s
     g2 = sup |g'| <= (ktt f_max + 3 kappa_hi kt S) / (kappa_lo f_min) + g1^2
     r  = sup |l| <= 2 v_m / ((1 - beta_m) R_lo) + p g1
     r2 = sup |a''/a| <= r^2 + 2 q'max + p g2,  q'max = (a_m R_hi + v_m^2 (1 + beta_m)) / ((1 - beta_m)^3 R_lo^2)   (E6, section 2.3)
     A_hat = g_conv C_hat (kappa_lo f_min)^-p / R_lo^2,  C_hat = max over the record of |V_k| R_k^2 f_e,k^p  (spread checked)
  u = Re{a e^{j Theta}}:  |u| <= A_hat,  |u'| <= A (omega + r),  |u''| <= A (omega^2 + Omega + 2 r omega + r2) per cell, with
  (omega, Omega) the 'in' values on a cell that meets a transition interval and the 'out' values elsewhere (as the accepted 6.2a rule).
  Transition intervals: for each Stage 1 boundary b of the generator, [min(b + tau_lo, E_b), max(...)) with E_b = tau_rx + t_a(b),
  t_a - tau(t_a) = b (the reception instant of the wave transmitted at b; strictly increasing in t_a, unique root).

BOUND BASIS (never extended silently). The declared sup / Lipschitz / curvature of the oscillating row are DERIVED here; the numerical error
of the input samples is NOT_EVALUATED by E3b (NaN) and EXCLUDED from the output bound, so the propagated output bound is DERIVED_CONDITIONAL
(conditions: the E3b amplitude model, the record contains only valid unmasked samples at which the sampled E5 input equals the exact input to
rounding, an input-sample error added by the caller if wished) and NEVER certified.

Refusals (ExtIFSweptRefusal, a subclass of ext_if.ExtIFRefusal, with `.parameter`): 'range_mean_m' (R_lo <= 0), 'amplitude_model' (the record
contradicts the model), 't_s' (no certain sample), 'solver' (boundary root not converged), 'trajectory'/'velocity' (E3a refusals, re-labelled),
'waveform' (outside CW / sawtooth / triangle / SFCW).

PERIODIC START (PB6b; record: build_ext/PB6b/IMPLEMENTATION_NOTES.md). `ext_if.propagate(..., initial_state='periodic', period_s=T_p)` presumes that the
input of the chain repeats with T_p. For an oscillating swept / stepped scene this is TRUE (EXACT, DERIVED here, oracle-checked in tests/test_ext_b6b_*.py)
if and only if every ingredient of the difference-band phase Theta(t) = phi_TX(t - tau_lo) - phi_TX(t_tx) + const and of the amplitude repeats:
  (C1) T_p = N T_rep, N >= 1 an integer (the generator repeats: phi_TX(t + T_rep) = phi_TX(t) + Phi_rep for 'vco' / 'continuous', phi_TX(t + T_rep)
       is phi_TX(t) for 'reset', and Phi_rep cancels in the difference of the two phases);
  (C2) f_m T_p = M, M >= 1 an integer, for every oscillating target (R(t_r + T_m) = R(t_r), so the retarded-time root repeats: t_r(t + T_p) = t_r(t) + T_p,
       t_tx(t + T_p) = t_tx(t) + T_p, tau(t + T_p) = tau(t), kappa and the amplitude repeat);
  (C3) every other target has v = 0 (a constant-velocity row has a linearly drifting range, phase and amplitude);
  (C4) SFCW 'coherent' only: df T_p an integer (phi = 2 pi f_k t: a transition pair (k, k') gains 2 pi (f_k - f_k') T_p per T_p, which is a whole number of
       cycles for every pair iff df T_p is an integer; a pair in the SAME dwell is unaffected). The chirp phase models and SFCW 'continuous' / 'reset' need
       no phase condition (the constant per-repetition advance cancels; 'reset' is repetition-local).
Under C1-C4 the exact input u(t + T_p) = u(t) for ALL t (generator boundaries and transition intervals included: they repeat), so the periodic extension of the
first period IS the true past and the accepted `if_iq.propagate_chain` periodic start (x0 = (I - Phi_T)^-1 r_T, split parts of the past copies, seam term) applies
with its own bound. The SEAM is therefore not a discontinuity of the exact input: u(t_0 + T_p) = u(t_0) exactly (the sampled seam mismatch J = |u_m - u_0| is
a rounding quantity, reported in the accepted `periodic_details`); the Stage 1 boundaries and the declared transition intervals of the past copies are the
translates by -j T_p of those of the record and are covered by the accepted split-cell rule. Every other case (non-commensurate oscillation, constant-velocity
row, coherent SFCW with df T_p not an integer, record without the instant t_0 + T_p) is REFUSED, parameter 'initial_state', `.condition` naming the failed
condition: for a non-commensurate scene the true past is NOT the periodic extension (counter-example numbers in the notes) and the seam mismatch J of one
sample pair does not bound the difference.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from types import MappingProxyType

import numpy as np

from . import ext_if as _ei
from . import if_chain as _ic
from . import if_iq as _iq
from . import motion_target as _mt
from . import waveform as _wf

EPS = float(np.finfo(float).eps)
TWO_PI = 2.0 * math.pi
LABEL = "SYNTHETIC"
MODES = ("refuse", "derived")
MAX_ITER = 200
BASIS = ("DERIVED_CONDITIONAL: sup / Lipschitz / curvature / transition intervals of the oscillating swept row are DERIVED in-project "
         "(ext_if_swept module docstring, oracle-checked); the numerical error of the input samples is NOT_EVALUATED by E3b and EXCLUDED; "
         "never certified")


class ExtIFSweptRefusal(_ei.ExtIFRefusal):
    """A combination of the oscillating-swept pathway that is not supported; `.parameter` names the offending parameter."""


# ------------------------------------------------------------------------------------------------------------ constants
def row_constants(*, range_mean_m, amplitude_m, frequency_hz, c, f_min, f_max, slope, p, tau_rx, tau_lo, wkind) -> dict:
    """The DERIVED constants of one oscillating target on a swept / stepped carrier (module docstring), from configuration values only
    (no sampled extremum). `slope` = S (Hz/s, 0 for SFCW), `p` in {0, 1}. Returns a dict (no A_hat: it needs the record). Refusals:
    'range_mean_m' (R_lo <= 0), 'velocity' (beta_m >= 1)."""
    Rm, xr, fm, c = float(range_mean_m), float(amplitude_m), float(frequency_hz), float(c)
    R_lo, R_hi = Rm - xr, Rm + xr
    if not R_lo > 0.0:
        raise ExtIFSweptRefusal("range_mean_m", f"R_mean - x_r = {R_lo!r} m must be > 0")
    w = TWO_PI * fm
    vm, am, jm = w * xr, w * w * xr, w ** 3 * xr
    b = vm / c
    if not b < 1.0:
        raise ExtIFSweptRefusal("velocity", f"beta_max = {b!r} must be < 1")
    S, fmin, fmax = abs(float(slope)), float(f_min), float(f_max)
    k_lo, k_hi = (1.0 - b) / (1.0 + b), (1.0 + b) / (1.0 - b)
    D_max = max(abs(2.0 * R_lo / c + tau_rx - tau_lo), abs(2.0 * R_hi / c + tau_rx - tau_lo))
    kt = 2.0 * am / (c * (1.0 - b) ** 3)
    ktt = (2.0 / c) * (jm / (1.0 - b) ** 4 + 3.0 * am * am / (c * (1.0 - b) ** 5))
    om_out = TWO_PI * (S * D_max + fmax * 2.0 * b / (1.0 - b))
    om_in = max(om_out, TWO_PI * max(fmax - k_lo * fmin, k_hi * fmax - fmin))
    if wkind == "triangle":
        om_in = om_out                                       # f continuous and S-Lipschitz: the outside ceiling holds at every instant
    Om_out = TWO_PI * (S * 4.0 * b / (1.0 - b) ** 2 + fmax * kt)
    Om_in = TWO_PI * (S * (1.0 + k_hi ** 2) + fmax * kt)
    g1 = (kt * fmax + k_hi ** 2 * S) / (k_lo * fmin)
    g2 = (ktt * fmax + 3.0 * k_hi * kt * S) / (k_lo * fmin) + g1 * g1
    r = 2.0 * vm / ((1.0 - b) * R_lo) + p * g1
    qd = (am * R_hi + vm * vm * (1.0 + b)) / ((1.0 - b) ** 3 * R_lo ** 2)
    r2 = r * r + 2.0 * qd + p * g2
    return dict(beta_m=b, v_m=vm, a_m=am, j_m=jm, R_lo=R_lo, R_hi=R_hi, kappa_lo=k_lo, kappa_hi=k_hi, D_max_s=D_max, kappa_t_max=kt,
                kappa_tt_max=ktt, omega_out=om_out, omega_in=om_in, omega_dot_out=Om_out, omega_dot_in=Om_in, g1=g1, g2=g2, r=r, r2=r2,
                p=int(p))


# ------------------------------------------------------------------------------------------------------------ boundary echo instants
def echo_instants(trajectory, b, c, tau_rx=0.0) -> np.ndarray:
    """Mixer-time instants E_b = tau_rx + t_a at which the wave transmitted at the generator-time boundaries `b` (array, s) is received
    from the oscillating `trajectory` (SinusoidalTrajectory): the root of G(t_a) = t_a - tau(t_a) - b, G' = kappa > 0 (unique), bracketed
    by [b + 2 R_lo / c, b + 2 R_hi / c] (tau = 2 R(t_r) / c), bracketed Newton on the ACCEPTED E3a solver (delay_s, kappa), stopping at
    |G| <= 8 eps max(|t_a|, |b|, tau). NUMERICAL discretization (rounding of the absolute instant). Refusals: 'solver', and the E3a
    refusals re-labelled with their parameter."""
    if not isinstance(trajectory, _mt.SinusoidalTrajectory):
        raise ExtIFSweptRefusal("trajectory", "echo_instants needs a SinusoidalTrajectory")
    b = np.atleast_1d(np.asarray(b, dtype=float))
    if b.size == 0:
        return np.empty(0)
    R_lo, R_hi = trajectory.range_mean_m - trajectory.amplitude_m, trajectory.range_mean_m + trajectory.amplitude_m
    if not R_lo > 0.0:
        raise ExtIFSweptRefusal("range_mean_m", f"R_mean - x_r = {R_lo!r} m must be > 0")
    c = float(c)
    lo = b + 2.0 * R_lo / c * (1.0 - 8.0 * EPS)
    hi = b + 2.0 * R_hi / c * (1.0 + 8.0 * EPS)
    ta = 0.5 * (lo + hi)
    done = np.zeros(b.shape, dtype=bool)
    try:
        for _ in range(MAX_ITER):
            sol = _mt.solve_retarded_time(trajectory, ta, c)
            G = ta - np.asarray(sol.delay_s) - b
            lo = np.where(G < 0.0, ta, lo)
            hi = np.where(G > 0.0, ta, hi)
            tol = 8.0 * EPS * np.maximum(np.maximum(np.abs(ta), np.abs(b)), np.asarray(sol.delay_s))
            done = np.abs(G) <= tol
            if done.all():
                break
            new = ta - G / np.asarray(sol.kappa)
            new = np.where((new > lo) & (new < hi), new, 0.5 * (lo + hi))
            ta = np.where(done, ta, new)
    except _mt.MotionRefusal as e:
        raise ExtIFSweptRefusal(e.parameter, str(e).split(": ", 1)[-1]) from e
    if not done.all():
        raise ExtIFSweptRefusal("solver", f"echo instant of {int((~done).sum())} boundaries did not converge in {MAX_ITER} iterations")
    return ta + float(tau_rx)


def transition_intervals(v, trajectory, c, t0, t1) -> tuple:
    """Transition intervals of one oscillating target meeting [t0, t1] (mixer time): union over the Stage 1 boundaries b of
    [min(b + tau_lo, E_b), max(b + tau_lo, E_b)) (positive length only), ascending pairs of floats. `v` is the accepted Stage 5 view
    (if_chain._read_stage5) of the scene WITHOUT its oscillating targets (waveform, tau_rx, tau_lo). Empty for CW."""
    if v.gen_period is None:
        return ()
    R_lo, R_hi = trajectory.range_mean_m - trajectory.amplitude_m, trajectory.range_mean_m + trajectory.amplitude_m
    c = float(c)
    span = 2.0 * v.gen_period
    b_lo = t0 - max(v.tau_lo, v.tau_rx + 2.0 * R_hi / c) - span
    b_hi = t1 - min(v.tau_lo, v.tau_rx + 2.0 * R_lo / c) + span
    b = _ic._boundary_set(v, b_lo, b_hi)
    if b.size == 0:
        return ()
    E = echo_instants(trajectory, b, c, v.tau_rx)
    out = []
    for bb, e in zip((b + v.tau_lo).tolist(), E.tolist()):
        a, z = min(bb, e), max(bb, e)
        if z > t0 and a <= t1 and z > a:
            out.append((float(a), float(z)))
    return tuple(sorted(set(out)))


# ------------------------------------------------------------------------------------------------------------ rows of a result
def oscillating_swept_rows(res, view, *, t0=None, t1=None) -> list:
    """DERIVED rows of the oscillating targets of an E5 result on a swept / stepped waveform (one dict per target, E6 key names kept:
    name, index, A_hat, omega, omega_dot, r, r2, amplitude_spread plus the constants of `row_constants`, `A_hat`, `C_hat`,
    `transitions`). `view` = the Stage 5-shaped view of ext_if._view(res) (oscillating targets removed). The amplitude constant is READ
    from the record through the verified model a = C f_e^-p R_r^-2 (refusal 'amplitude_model'); every other number is a closed form of the
    configuration. Refusals: ExtIFSweptRefusal (module docstring)."""
    sc = res.config.scene
    wk = _ei._wkind(sc.waveform)
    if wk == "cw":
        raise ExtIFSweptRefusal("waveform", "use ext_if._oscillating_rows_cw for a CW carrier")
    v = _ic._read_stage5(view)
    t = np.asarray(res.t_s, dtype=float)
    t0 = float(t[0]) if t0 is None else float(t0)
    t1 = float(t[-1]) if t1 is None else float(t1)
    g = float(res.voltage_conversion)
    c = float(sc.c)
    r3 = res.stage4.stage3
    rows = []
    for j in sc.oscillating_indices:
        tr = sc.targets[j].trajectory
        k = row_constants(range_mean_m=tr.range_mean_m, amplitude_m=tr.amplitude_m, frequency_hz=tr.frequency_hz, c=c, f_min=v.f_min,
                          f_max=v.f_max, slope=v.S, p=v.p, tau_rx=v.tau_rx, tau_lo=v.tau_lo, wkind=wk)
        env = np.abs(np.asarray(res.target_rf_phasor_v[j]))
        Rk = np.asarray(r3.reflection_ranges_m[j], dtype=float)
        fe = np.asarray(res.echo_frequency_hz[j], dtype=float)
        ok = np.isfinite(env) & np.isfinite(Rk) & np.isfinite(fe) & (fe > 0.0) & ~np.asarray(res.uncertain)
        if not np.any(ok):
            raise ExtIFSweptRefusal("t_s", f"oscillating target {j}: no finite, certain sample to read the amplitude from")
        prod = env[ok] * Rk[ok] ** 2 * fe[ok] ** v.p
        pmax = float(np.max(prod))
        spread = float((pmax - np.min(prod)) / pmax) if pmax > 0.0 else 0.0
        if spread > _ei.AMPLITUDE_MODEL_TOL:
            raise ExtIFSweptRefusal("amplitude_model", f"oscillating target {j}: |V| R(t_r)^2 f_echo^{v.p} varies by {spread:.3e} > "
                                                       f"{_ei.AMPLITUDE_MODEL_TOL:g} over the record; the model a ~ f^-p R^-2 the derivation "
                                                       "rests on does not hold")
        A_hat = g * pmax * (k["kappa_lo"] * v.f_min) ** (-v.p) / k["R_lo"] ** 2
        trans = transition_intervals(v, tr, c, t0, t1)
        rows.append(dict(k, name=f"d:osc{j}", index=j, A_hat=A_hat, C_hat=pmax, omega=k["omega_out"], omega_dot=k["omega_dot_out"],
                         amplitude_spread=spread, transitions=trans, waveform=wk))
    return rows


def _run_spans(t, masked):
    """(span_lo, span_hi) per cell: the cell itself, or for a cell of a masked run the span [t_{i0}, t_{i1}] between the valid neighbours of the run
    (propagate_chain bridges the whole run with ONE hold / cut rule, so its cuts and its hold widths refer to that span)."""
    N = t.shape[0]
    lo, hi = t[:-1].copy(), t[1:].copy()
    if masked is None:
        return lo, hi
    m = np.asarray(masked, dtype=bool)
    k = 0
    while k < N:
        if not m[k]:
            k += 1
            continue
        a = k
        while k < N and m[k]:
            k += 1
        b = k - 1
        i0 = a - 1 if a > 0 else 0
        i1 = b + 1 if b < N - 1 else N - 1
        if i1 > i0:
            lo[i0:i1] = t[i0]
            hi[i0:i1] = t[i1]
    return lo, hi


def cell_bounds(t, rows, kfac, masked=None) -> tuple:
    """Per-cell (L, K) additions (V/s, V/s^2; length N - 1) of the oscillating swept rows for a branch factor `kfac` (1, or 1 + eps on Q):
    L = |k| A_hat (w + r), K = |k| A_hat (w^2 + W + 2 r w + r2), (w, W) = the 'in' ceilings on a cell with a positive-length intersection with
    a transition interval [a, z) of the row, the 'out' ceilings elsewhere (accepted 6.2a cell rule, tightened by the derived Omega_out), WITH
    ONE REFINEMENT (DERIVED here): a cell that CONTAINS BOTH ends of every interval it meets (t_k <= a, z <= t_{k+1}) is a split cell whose hold
    parts [t_k, s1] and [s2, t_{k+1}] (s1, s2 = first / last cut = a, z) lie OUTSIDE the interval, so the per-cell Lipschitz used for the hold
    deviation is the 'out' value; the interval itself is covered by the zero part (deviation U, propagate_chain). A cell that meets an
    interval without containing both its ends keeps the 'in' ceiling (regular cell inside the interval, or a hold part inside it). `masked` (bool
    per sample, optional): a RUN of masked samples is bridged by propagate_chain as ONE span [t_i0, t_i1] (valid neighbours), whose cuts are the
    boundaries inside the span, so "contained" then refers to that span (an interval that straddles a masked sample but lies inside the span has
    its hold parts outside it). The curvature of a split / bridged cell is not used by propagate_chain (regular cells only)."""
    t = np.asarray(t, dtype=float)
    N1 = max(t.shape[0] - 1, 0)
    Lc, Kc = np.zeros(N1), np.zeros(N1)
    if N1 == 0:
        return Lc, Kc
    lo, hi = t[:-1], t[1:]
    slo, shi = _run_spans(t, masked)
    for row in rows:
        meet = np.zeros(N1, dtype=bool)
        for a, z in row["transitions"]:
            k0 = int(np.searchsorted(hi, a, side="right"))
            k1 = int(np.searchsorted(lo, z, side="left"))
            if k1 > k0:
                meet[k0:k1] |= ~((slo[k0:k1] <= a) & (z <= shi[k0:k1]))
        w = np.where(meet, row["omega_in"], row["omega_out"])
        W = np.where(meet, row["omega_dot_in"], row["omega_dot_out"])
        A = abs(kfac) * row["A_hat"]
        Lc += A * (w + row["r"])
        Kc += A * (w * w + W + 2.0 * row["r"] * w + row["r2"])
    return Lc, Kc


# ------------------------------------------------------------------------------------------------------------ periodic start (PB6b)
PERIOD_ULPS = 8.0                    # DERIVED: a commensurate pair carries <= ~2 eps relative rounding per factor (decimal f_m, T_rep, T_p, df); the same
#                                      8 eps rule as the accepted `if_iq.PERIOD_GRID_ULPS`. A mismatch below it is a rounding of the INPUT numbers; above it the
#                                      phase of the oscillation shifts by 2 pi (f_m T_p - M) cycles per period and the scene is NOT periodic.
PERIODIC_GUARD_FRACTION = 1.0e-3     # EMPIRICAL (gross-violation guard only): |u_{k+m} - u_k| over the record may not exceed 2 e_in + 1e-3 U; the exact
#                                      mismatch of a commensurate scene is a rounding of the E5 samples (~1e-12 U scaled scenes, ~5e-8 U lab-class 'coherent')
PERIODIC_CONDITIONS = MappingProxyType({
    "period_s": "period_s given, finite, > 0",
    "repetition_commensurate": "C1: T_p = N T_rep with N >= 1 an integer (generator repetition T_rep = Waveform.T_rep)",
    "oscillation_commensurate": "C2: f_m T_p = M with M >= 1 an integer, for every oscillating target (R(t_r + 1 / f_m) = R(t_r))",
    "no_moving_row": "C3: every non-oscillating target has v = 0 (a drifting range repeats neither phase nor amplitude)",
    "sfcw_coherent_phase": "C4 (SFCW 'coherent' only): df T_p an integer (a transition pair (k, k') gains 2 pi (f_k - f_k') T_p per T_p)",
    "phase_model": "the generator phase model is one of the Stage 1 models whose periodicity is derived (chirps 'vco' | 'reset'; SFCW 'continuous' | "
                   "'coherent' | 'reset')",
    "record_periodicity": "EMPIRICAL guard: |u_{k+m} - u_k| <= 2 e_in + 1e-3 U on every pair of the record one period apart",
})
PERIODIC_SEAM = ("the exact input is T_p-periodic (u(t + T_p) = u(t) for all t, boundaries and transition intervals included), so the seam of the periodic "
                 "extension is NOT a discontinuity: the sampled mismatch J = |u_m - u_0| is a rounding quantity (accepted `periodic_details['seam_mismatch_v']`, "
                 "inside the accepted bound); the generator boundaries and the declared transition intervals of the past copies are the translates by -j T_p of "
                 "those of the record (accepted split cells / past copies of propagate_chain)")
PERIODIC_BASIS = ("DERIVED_CONDITIONAL, as the oscillating swept row itself: periodicity of the exact input is DERIVED (C1-C4, oracle-checked); the output bound "
                  "is the accepted `if_iq.propagate_chain` periodic-start bound with the declared inputs of the row; the input-sample error stays "
                  "NOT_EVALUATED (E3b) and EXCLUDED; never certified; the noise realization is NOT periodic and keeps its NOT_CERTIFIED status")
PERIODIC_UNITS = MappingProxyType({"period_s": "s", "repetition_s": "s", "frequency_hz": "Hz", "cycles": "1", "defect_cycles": "1",
                                   "sfcw_step_cycles": "1", "record_defect_v": "V", "record_defect_allowance_v": "V"})
PERIODIC_KINDS = MappingProxyType({"period_s": "parameter", "repetition_s": "parameter", "n_repetitions": "parameter", "oscillation": "deterministic_value",
                                   "sfcw_step_cycles": "deterministic_value", "record_defect_v": "indicator", "record_defect_allowance_v": "bound",
                                   "grid_index": "coordinate", "conditions": "representation"})


class ExtIFPeriodicRefusal(ExtIFSweptRefusal):
    """A periodic start that is not verified for the scene. `.parameter` is 'initial_state' (the condition failed; same name as the PB1-R2 refusal) or
    'period_s' (missing / invalid); `.condition` names the failed condition (key of PERIODIC_CONDITIONS); `.details` carries the numbers."""

    def __init__(self, condition: str, message: str, parameter: str = "initial_state", **details):
        text = message if parameter != "initial_state" else (
            "PB1-D7 stays for this scene (the periodic start is verified only for the commensurate scenes of ext_if_swept.PERIODIC_CONDITIONS; failed "
            f"condition {condition!r}): " + message)
        super().__init__(parameter, text)
        self.condition = condition
        self.details = MappingProxyType(dict(details))


def _near_int(x: float) -> tuple:
    """(n, x - n, ok): the nearest integer, the signed defect and whether |x - n| <= PERIOD_ULPS eps max(|x|, 1) (the rounding of the input numbers)."""
    x = float(x)
    n = float(round(x))
    d = x - n
    return int(n), float(d), bool(abs(d) <= PERIOD_ULPS * EPS * max(abs(x), 1.0))


def _phase_model(sc, wk: str) -> str:
    m = sc.phase_model
    if wk == "sfcw":
        m = "continuous" if m in (None, "vco") else m
        ok = m in _wf.SteppedFrequencyWaveform.MODELS
    else:
        m = "vco" if m is None else m
        ok = m in ("vco", "reset")
    if not ok:
        raise ExtIFPeriodicRefusal("phase_model", f"phase model {m!r} has no derived periodicity for a {wk} waveform")
    return str(m)


@dataclass(frozen=True, eq=False)
class PeriodicStart:
    """Verdict of `periodic_start`: the conditions under which `initial_state='periodic'` is VERIFIED for an oscillating swept / stepped scene (module
    docstring C1-C4), with the numbers that were checked. SYNTHETIC. period_s T_p, repetition_s T_rep, n_repetitions N, oscillation: one record per
    oscillating target {index, frequency_hz, cycles (M), defect_cycles = f_m T_p - M}, static_rows (non-oscillating targets, all with v = 0),
    sfcw_step_cycles df T_p (NaN unless SFCW), sfcw_step_defect_cycles, phase_model (resolved), grid_index m of the sample t_0 + T_p (-1: not on the
    record; the accepted propagator then refuses), record_pairs / record_defect_v / record_defect_allowance_v per branch (indicator: the largest
    |u_{k+m} - u_k| of the valid sample pairs one period apart, and the guard's allowance), conditions {name: statement}, seam (treatment text),
    basis. This object is a CONFIGURATION / RECORD verdict (it reads the scene configuration of the E5 result, never an estimator input)."""
    period_s: float
    repetition_s: float
    n_repetitions: int
    waveform_kind: str
    phase_model: str
    oscillation: tuple
    static_rows: int
    sfcw_step_cycles: float
    sfcw_step_defect_cycles: float
    grid_index: int
    record_pairs: MappingProxyType
    record_defect_v: MappingProxyType
    record_defect_allowance_v: MappingProxyType
    conditions: MappingProxyType = PERIODIC_CONDITIONS
    seam: str = PERIODIC_SEAM
    basis: str = PERIODIC_BASIS
    units: MappingProxyType = PERIODIC_UNITS
    kinds: MappingProxyType = PERIODIC_KINDS
    validity_note: str = ("VERIFIED periodic start of the oscillating swept row for a commensurate scene only; the exact input repeats with T_p, so the "
                          "start is the periodic steady state; every bound is the accepted propagator's (DERIVED_CONDITIONAL, never certified); "
                          "laboratory values are UNKNOWN (0.2 Hz is the researcher's case)")
    label: str = LABEL
    scope: str = ("periodic initial state of the E6 chain propagation for an oscillating swept / stepped scene; no ADC, no detection, no clutter, no "
                  "hardware claim")


def periodic_start(result, period_s, declared=None, *, input_error_bound_v=None) -> PeriodicStart:
    """Verify that `initial_state='periodic'` with `period_s` = T_p is VALID for the oscillating swept / stepped E5 `result` (module docstring C1-C4) and
    return the verdict; otherwise raise ExtIFPeriodicRefusal (parameter 'initial_state', `.condition`; 'period_s' when it is missing or invalid).
    `declared` = the `ext_if.declared_inputs(result, oscillating_swept='derived')` mapping (computed here when omitted); it supplies the samples, the
    declared sup U and the input-sample error for the record guard. EXACT relations (C1-C4) checked on CONFIGURATION numbers to PERIOD_ULPS eps; the record
    guard is EMPIRICAL (PERIODIC_GUARD_FRACTION). Reads the scene configuration of the result (simulation side); it is not an estimator."""
    res = _ei._need_result(result)
    sc = res.config.scene
    w = sc.waveform
    wk = _ei._wkind(w)
    if wk == "cw":
        raise ExtIFSweptRefusal("waveform", "periodic_start is for swept / stepped waveforms (the CW periodic start is the verified E6 one)")
    if period_s is None or isinstance(period_s, bool) or not isinstance(period_s, (int, float, np.integer, np.floating)) \
            or not math.isfinite(float(period_s)) or not float(period_s) > 0.0:
        raise ExtIFPeriodicRefusal("period_s", f"initial_state='periodic' needs period_s, a finite real number > 0 (got {period_s!r})", parameter="period_s")
    T = float(period_s)
    T_rep = float(w.T_rep)
    model = _phase_model(sc, wk)
    # C1: the generator repeats
    N, dN, okN = _near_int(T / T_rep)
    if N < 1 or not okN:
        raise ExtIFPeriodicRefusal("repetition_commensurate", f"period_s = {T!r} s is not an integer number of repetitions (T_rep = {T_rep!r} s: "
                                   f"T_p / T_rep = {T / T_rep!r})", period_s=T, repetition_s=T_rep, ratio=T / T_rep)
    # C2 / C3: every target repeats
    osc = []
    n_static = 0
    for j, spec in enumerate(sc.targets):
        tr = spec.trajectory
        if isinstance(tr, _mt.SinusoidalTrajectory):
            if tr.amplitude_m == 0.0:
                n_static += 1
                continue
            M, dM, okM = _near_int(tr.frequency_hz * T)
            if M < 1 or not okM:
                raise ExtIFPeriodicRefusal("oscillation_commensurate", f"oscillating target {j}: f_m T_p = {tr.frequency_hz * T!r} is not an integer "
                                           f"(f_m = {tr.frequency_hz!r} Hz, T_p = {T!r} s): the retarded-time root, the beat phase and the amplitude do "
                                           "not repeat with T_p, so the periodic extension of the first period is not the true past",
                                           index=j, frequency_hz=tr.frequency_hz, cycles=tr.frequency_hz * T, nearest=M)
            osc.append(MappingProxyType({"index": j, "frequency_hz": float(tr.frequency_hz), "cycles": int(M), "defect_cycles": float(dM)}))
        elif isinstance(tr, _mt.ConstantVelocityTrajectory) and tr.velocity_mps != 0.0:
            raise ExtIFPeriodicRefusal("no_moving_row", f"target {j} has a constant velocity {tr.velocity_mps!r} m/s: its range, beat phase and amplitude "
                                       "drift, so the input does not repeat with T_p", index=j, velocity_mps=tr.velocity_mps)
        else:
            n_static += 1
    # C4: SFCW 'coherent'
    sfcw_cycles = sfcw_defect = math.nan
    if wk == "sfcw":
        sfcw_cycles = float(w.df) * T
        k, sfcw_defect, okk = _near_int(sfcw_cycles)
        sfcw_defect = float(sfcw_defect)
        if model == "coherent" and not okk:
            raise ExtIFPeriodicRefusal("sfcw_coherent_phase", f"SFCW 'coherent' (phi = 2 pi f_k t): df T_p = {sfcw_cycles!r} is not an integer, so a "
                                       "transition pair of dwells gains a non-integer number of cycles per period and the exact input does not repeat",
                                       df_hz=float(w.df), cycles=sfcw_cycles)
    # the record
    decl = declared if declared is not None else _ei.declared_inputs(res, input_error_bound_v=input_error_bound_v, oscillating_swept="derived")
    t = np.asarray(res.t_s, dtype=np.float64)
    m = int(np.argmin(np.abs(t - (t[0] + T))))
    tol_t = _iq.PERIOD_GRID_ULPS * EPS * max(abs(t[0]), abs(t[m]), T)
    if m < 1 or abs((t[m] - t[0]) - T) > tol_t:
        m = -1
    pairs, defect, allow = {}, {}, {}
    for bk, d in decl.items():
        u = np.asarray(d.u_v, dtype=float)
        allow[bk] = float(2.0 * d.input_error_bound_v + PERIODIC_GUARD_FRACTION * d.input_sup_v)
        if m < 1 or u.shape[0] <= m:
            pairs[bk], defect[bk] = 0, math.nan
            continue
        on_grid = np.abs((t[m:] - t[:-m]) - T) <= tol_t
        dd = np.abs(u[m:] - u[:-m])
        ok = on_grid & np.isfinite(dd)
        pairs[bk] = int(ok.sum())
        defect[bk] = float(np.max(dd[ok])) if ok.any() else math.nan
        if ok.any() and defect[bk] > allow[bk]:
            raise ExtIFPeriodicRefusal("record_periodicity", f"branch {bk!r}: the record is not T_p-periodic although the configuration is commensurate "
                                       f"(max |u_(k+m) - u_k| = {defect[bk]!r} V > {allow[bk]!r} V = 2 e_in + {PERIODIC_GUARD_FRACTION:g} U): an "
                                       "ingredient the derivation does not cover is time-varying", branch=bk, defect_v=defect[bk], allowance_v=allow[bk])
    return PeriodicStart(period_s=T, repetition_s=T_rep, n_repetitions=int(N), waveform_kind=wk, phase_model=model, oscillation=tuple(osc),
                         static_rows=int(n_static), sfcw_step_cycles=float(sfcw_cycles), sfcw_step_defect_cycles=float(sfcw_defect), grid_index=int(m),
                         record_pairs=MappingProxyType(pairs), record_defect_v=MappingProxyType(defect),
                         record_defect_allowance_v=MappingProxyType(allow))


@dataclass(frozen=True, eq=False)
class CommonPeriod:
    """The smallest period T_p = N T_rep for which `periodic_start` accepts the scene (None from `common_period` when none <= max_repetitions): period_s,
    repetition_s, n_repetitions N, oscillation_cycles {target index: M}, sfcw_step_cycles (df T_p or NaN). The decimal-rational reading of the
    configuration (each f_m T_rep is read as the nearest fraction within PERIOD_ULPS eps) is EXACT only if the inputs are those decimals. SYNTHETIC."""
    period_s: float
    repetition_s: float
    n_repetitions: int
    oscillation_cycles: MappingProxyType
    sfcw_step_cycles: float
    label: str = LABEL
    units: MappingProxyType = PERIODIC_UNITS
    kinds: MappingProxyType = MappingProxyType({"period_s": "parameter", "n_repetitions": "parameter", "oscillation_cycles": "parameter"})


def common_period(result, *, max_repetitions: int = 100000):
    """Smallest T_p = N T_rep (N <= max_repetitions) that makes the scene's input periodic (C1-C4), or None. Oscillating targets: N f_m T_rep must be an
    integer (each f_m T_rep read as the nearest fraction p / q with q <= max_repetitions and |f_m T_rep - p / q| <= PERIOD_ULPS eps max(|f_m T_rep|, 1), N the
    least common multiple of the q); SFCW 'coherent': also N df T_rep an integer. A moving (v != 0) target, an unknown phase model or a waveform outside
    sawtooth / triangle / SFCW give None. A scene with no oscillating target and no phase condition gives N = 1."""
    res = _ei._need_result(result)
    sc = res.config.scene
    w = sc.waveform
    wk = _ei._wkind(w)
    if wk == "cw":
        return None
    try:
        model = _phase_model(sc, wk)
    except ExtIFPeriodicRefusal:
        return None
    T_rep = float(w.T_rep)
    ratios = {}
    for j, spec in enumerate(sc.targets):
        tr = spec.trajectory
        if isinstance(tr, _mt.SinusoidalTrajectory) and tr.amplitude_m != 0.0:
            ratios[j] = float(tr.frequency_hz) * T_rep
        elif isinstance(tr, _mt.ConstantVelocityTrajectory) and tr.velocity_mps != 0.0:
            return None
    if wk == "sfcw" and model == "coherent":
        ratios["df"] = float(w.df) * T_rep
    N = 1
    for key, q in ratios.items():
        fr = Fraction(q).limit_denominator(int(max_repetitions))
        if fr <= 0 or abs(q - float(fr)) > PERIOD_ULPS * EPS * max(abs(q), 1.0):
            return None
        N = N * fr.denominator // math.gcd(N, fr.denominator)
        if N > max_repetitions:
            return None
    T = N * T_rep
    cyc = {j: int(round(q * N)) for j, q in ratios.items() if j != "df"}
    return CommonPeriod(period_s=float(T), repetition_s=T_rep, n_repetitions=int(N), oscillation_cycles=MappingProxyType(cyc),
                        sfcw_step_cycles=float(w.df) * T if wk == "sfcw" else math.nan)


def describe() -> MappingProxyType:
    """Status of the pathway (text only; no computation)."""
    return MappingProxyType({"basis": BASIS, "label": LABEL, "mode_default": "refuse", "opt_in": "oscillating_swept='derived'",
                             "periodic_start": "VERIFIED for commensurate scenes only (periodic_start; conditions PERIODIC_CONDITIONS); every other "
                                               "case REFUSED, parameter 'initial_state'"})
