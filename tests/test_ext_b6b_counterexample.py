"""PB6b -- WHY the periodic start stays REFUSED for a non-commensurate scene (counter-example with numbers), against the INDEPENDENT oracle.

The refusal is not caution: the ACCEPTED engine (`if_iq.propagate_chain(initial_state='periodic')`) accepts such a record (it cannot know the input is not periodic: the
only mismatch it sees is the seam value J = |u_m - u_0| of ONE sample pair) and reports a bound that the exact response VIOLATES. Scene: sawtooth with idle, f_m T_rep =
1.3 (T_p = T_rep: the oscillation moved by 0.3 cycle per repetition), x_r = 0.2 m (5 rad excursion), low-pass chain; the exact response of the exact input with a 20 ms
pre-roll (>> the 0.1 ms memory of the chain: the TRUE past) is the reference. The DERIVED relation that explains it (and the only thing that can be said without
commensurability) is
    |y_periodic_start - y_true| <= B_periodic(t) + 2 U tail(t - t_0)                      (R)
(the difference of two pasts, both bounded by U, is filtered by the tail of the impulse response; B_periodic = the accepted bound for the periodic extension of the
first period; tail = the proven chain tail bound), i.e. the periodic start of a non-periodic input is worth no more than the 'rest' start (warm-up indicator).
"""
import numpy as np
import pytest

import test_ext_b1_common as B
import test_ext_b6b_common as K
from fmcwsim import ext_if as ei
from fmcwsim import ext_if_swept as ifs
from fmcwsim import ext_mixer as em
from fmcwsim import if_iq as iq

T_REP = 5 * 2.0 ** -9
DT = 2.0 ** -19
PRE = 20.0e-3


def true_past_response(cfg, r, kind, model, chain, pre_s=PRE, refine=2):
    """Exact response (from rest at t_0 - pre_s) of the exact input: the TRUE past of the record (the oracle is not periodic in any way)."""
    scn = B.scene_of(cfg, r, kind, model)
    t = np.asarray(r.t_s)
    npre = int(round(pre_s / DT))
    tt = np.concatenate([t[0] - DT * np.arange(npre, 0, -1), t])
    J = B.jump_instants(scn, tt[0], tt[-1])
    nodes, jmp, idx = B.dense_nodes(tt, refine, J)
    ul, ur = B.exact_input(scn, nodes, jmp)
    return B.oracle_response(chain, nodes, ul, ur, idx)[npre:]


def engine_periodic(r, chain, period_s):
    """The accepted engine's periodic start on the declared inputs of the row (what ei.propagate would run if it did not refuse)."""
    d = ei.declared_inputs(r, oscillating_swept="derived")["real"]
    t = np.asarray(r.t_s)
    o = iq.propagate_chain(chain, t, np.array(d.u_v), initial_state="periodic", period_s=period_s, boundaries=d.boundaries, gaps=d.gaps,
                           uncertain=np.array(d.uncertain), input_sup_v=d.input_sup_v, input_lipschitz_v_per_s=np.array(d.input_lipschitz_v_per_s),
                           curvature_v_per_s2=np.array(d.curvature_v_per_s2), input_error_bound_v=d.input_error_bound_v, output_tolerance_v=1.0e4)
    return d, o


@pytest.mark.parametrize("ratio", [1.3, 1.5, 1.1, 1.001, 0.5])
def test_relation_R_holds_and_names_what_the_periodic_start_of_a_non_periodic_input_is_worth(ratio):
    cfg, r, T_p, kind, model = K.case("saw_idle", cycles_override=ratio, x=0.2, dt=DT, n_periods=2)
    d, o = engine_periodic(r, K.CH_LP, T_p)
    yo = true_past_response(cfg, r, kind, model, K.CH_LP)
    t = np.asarray(r.t_s)
    ym = np.asarray(o.output_v)
    bound = np.asarray(o.output_error_bound_v)
    foh_or = o.norms.h1_sp_upper * (np.diff(t).max() / 2) ** 2 * np.max(d.curvature_v_per_s2) / 8.0
    mismatch = 2.0 * d.input_sup_v * np.asarray(o.norms.tail(t - t[0]))
    dev = np.abs(ym - yo)
    assert np.all(dev <= bound + mismatch + foh_or + 1e-9 * np.max(np.abs(yo)))                     # (R)
    # and the mismatch term is what matters at the start: it decays with the memory of the chain (LP4 1500 Hz: gone after ~2 ms)
    assert mismatch[-1] <= 1e-6 * d.input_sup_v


def test_the_accepted_bound_is_violated_by_the_exact_response_for_f_m_T_rep_1p3():
    """THE counter-example: the accepted engine accepts the record and its output_error_bound_v is violated by the exact response of the exact input.
    Numbers (also in build_ext/PB6b/IMPLEMENTATION_NOTES.md): max |y - y_true| = 6.4 V against a bound of 5.6 V at the worst sample, > 100 samples violated,
    while the seam value J = |u_m - u_0| the engine sees is 0.66 V (10x smaller than the error): the seam of ONE sample pair does not bound a non-periodic past."""
    cfg, r, T_p, kind, model = K.case("saw_idle", cycles_override=1.3, x=0.2, dt=DT, n_periods=2)
    d, o = engine_periodic(r, K.CH_LP, T_p)                                                         # no refusal: the engine cannot see that the input is not periodic
    assert o.initial_state_mode == "periodic" and not np.any(o.warm_up)
    yo = true_past_response(cfg, r, kind, model, K.CH_LP)
    t = np.asarray(r.t_s)
    ym = np.asarray(o.output_v)
    bound = np.asarray(o.output_error_bound_v)
    foh_or = o.norms.h1_sp_upper * (np.diff(t).max() / 2) ** 2 * np.max(d.curvature_v_per_s2) / 8.0
    dev = np.abs(ym - yo)
    viol = dev > bound + foh_or + 1e-9 * np.max(np.abs(yo))
    k = int(np.argmax(dev - bound))
    assert viol.sum() >= 100 and dev[k] - bound[k] > 0.5 and dev.max() > 5.0                       # measured: 118 samples, 6.43 V vs 5.61 V (+ 1.08 V)
    J = o.periodic_details["seam_mismatch_v"]
    assert 0.1 < J < 1.0 and dev.max() > 5.0 * J                                                   # the engine's seam term sees 0.66 V; the error is 6.4 V
    # the violation sits at the start (memory of the chain), where the periodic extension of the first period replaces the true past
    assert np.all(t[viol] - t[0] < 5.0e-3)
    # the exact input itself: the periodic extension is NOT the true past: u(t - T_p) differs from u(t) by a large fraction of the peak
    scn = B.scene_of(cfg, r, kind, model)
    tt = t[0] + np.linspace(0.0, T_p, 20001)[:-1]
    assert np.max(np.abs(scn.u(tt + T_p) - scn.u(tt))) >= 0.1 * np.max(np.abs(scn.u(tt)))
    # the module refuses the same request by name (this is what the oracle justifies)
    with pytest.raises(ifs.ExtIFPeriodicRefusal) as ex:
        ei.propagate(r, K.CH_LP, output_tolerance_v=1.0e4, oscillating_swept="derived", initial_state="periodic", period_s=T_p)
    assert ex.value.parameter == "initial_state" and ex.value.condition == "oscillation_commensurate"


def test_a_commensurate_twin_of_the_counter_example_is_enclosed():
    """Same scene with f_m T_rep = 1 (everything else equal): the periodic start is exact, nothing is violated, J is zero to rounding."""
    cfg, r, T_p, kind, model = K.case("saw_idle", cycles_override=1.0, x=0.2, dt=DT, n_periods=2)
    d, o = engine_periodic(r, K.CH_LP, T_p)
    yo = true_past_response(cfg, r, kind, model, K.CH_LP)
    t = np.asarray(r.t_s)
    foh_or = o.norms.h1_sp_upper * (np.diff(t).max() / 2) ** 2 * np.max(d.curvature_v_per_s2) / 8.0
    dev = np.abs(np.asarray(o.output_v) - yo)
    assert np.all(dev <= np.asarray(o.output_error_bound_v) + foh_or + 1e-9 * np.max(np.abs(yo)))
    assert dev.max() <= 1.0e-3 * np.max(np.abs(yo)) and o.periodic_details["seam_mismatch_v"] <= 1e-9 * d.input_sup_v
    p = ei.propagate(r, K.CH_LP, output_tolerance_v=1.0e4, oscillating_swept="derived", initial_state="periodic", period_s=T_p)
    assert np.array_equal(np.asarray(p.outputs["real"].output_v), ym := np.asarray(o.output_v), equal_nan=True) and ym.size == t.size
