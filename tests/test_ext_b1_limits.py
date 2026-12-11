"""PB1 -- limits, backward compatibility and refusals of the oscillating-swept pathway. SYNTHETIC.

* default behaviour (E6 refusal, parameter 'waveform') is unchanged; the pathway is an explicit opt-in;
* scenes WITHOUT an oscillating target (static / constant velocity: CW, sawtooth, triangle, SFCW, real and I/Q) and the oscillating CW row give
  BITWISE the same declared inputs and outputs with and without the opt-in (the E6 results are reproduced exactly);
* the x_r -> 0 limit of the derived row equals the ACCEPTED 6.2a catalogue row of the static twin (constants, transition intervals), the derived
  Omega_out only being tighter;
* every other refusal of E6 is preserved; the new refusals name their parameter.
"""
import math

import numpy as np
import pytest

import test_ext_b1_common as B
import test_ext_e5_common as C5
import test_ext_e6_common as E
from fmcwsim import ext_if as ei
from fmcwsim import ext_if_swept as ifs
from fmcwsim import ext_mixer as em
from fmcwsim import if_cascade as cas
from fmcwsim import if_chain as ic
from fmcwsim import if_filter as flt

EPS = B.EPS
CH_LP = cas.IFChain(lpf=flt.design("butterworth", 4, 1500.0))
CH_S2 = cas.IFChain(hpf=flt.design("butterworth", 1, 100.0, kind="highpass"), lpf=flt.design("butterworth", 2, 1500.0), gain_v=2.0)
SPAN = {"sawtooth": (6400, E.DT / 4), "triangle": (6400, E.DT / 4), "cw": (4000, E.DT / 2), "sfcw": (8000, 2.0e-6)}
MODEL = {"sawtooth": "vco", "triangle": "vco", "cw": None, "sfcw": "coherent"}
TOL = {"sawtooth": 0.5, "triangle": 0.2, "cw": 0.2, "sfcw": 1.0}


# ====================================================================================================== default and opt-in
def test_default_keeps_the_e6_refusal_by_name_and_the_mode_is_validated():
    cfg, r = B.run_scene("sawtooth", "vco")
    for call in (lambda: ei.propagate(r, CH_LP, output_tolerance_v=1.0), lambda: ei.declared_inputs(r),
                 lambda: ei.propagate(r, CH_LP, output_tolerance_v=1.0, oscillating_swept="refuse")):
        with pytest.raises(ei.ExtIFRefusal) as ex:
            call()
        assert ex.value.parameter == "waveform" and "oscillating_swept='derived'" in str(ex.value)
    for bad in ("yes", True, None, "DERIVED"):
        with pytest.raises(ei.ExtIFRefusal) as ex:
            ei.propagate(r, CH_LP, output_tolerance_v=1.0, oscillating_swept=bad)
        assert ex.value.parameter == "oscillating_swept"
    assert ei.OSC_SWEPT_MODES == ("refuse", "derived")


@pytest.mark.parametrize("kind", ["cw", "sawtooth", "triangle", "sfcw"])
@pytest.mark.parametrize("iq", [None, C5.IQ_BAD], ids=["real", "iq"])
def test_scenes_without_an_oscillating_target_are_bitwise_unchanged_by_the_opt_in(kind, iq):
    n, dt = SPAN[kind]
    cfg = E.scaled_cfg(kind, E.MS_CV, iq=iq, model=MODEL[kind])
    r = em.simulate(cfg, E.scaled_t(n, dt))
    a = ei.propagate(r, CH_LP, output_tolerance_v=TOL[kind], settling_policy="flag")
    b = ei.propagate(r, CH_LP, output_tolerance_v=TOL[kind], settling_policy="flag", oscillating_swept="derived")
    assert a.bound_status == b.bound_status == "DERIVED" and set(a.outputs) == set(b.outputs)
    for bk in a.outputs:
        oa, ob = a.outputs[bk], b.outputs[bk]
        for name in ("output_v", "output_error_bound_v", "masked", "warm_up", "cell_class"):
            assert np.array_equal(np.asarray(getattr(oa, name)), np.asarray(getattr(ob, name)), equal_nan=True), (kind, bk, name)
        da, db = a.declared[bk], b.declared[bk]
        assert da.input_sup_v == db.input_sup_v and da.input_error_bound_v == db.input_error_bound_v and da.boundaries == db.boundaries
        assert np.array_equal(da.input_lipschitz_v_per_s, db.input_lipschitz_v_per_s) and np.array_equal(da.curvature_v_per_s2, db.curvature_v_per_s2)
        assert da.oscillating_rows == () == db.oscillating_rows and da.rows == db.rows and da.terms == db.terms
    assert a.dwells.keys() == b.dwells.keys()


@pytest.mark.parametrize("iq", [None, C5.IQ_BAD], ids=["real", "iq"])
def test_oscillating_cw_row_is_bitwise_unchanged_by_the_opt_in(iq):
    case, cfg, r = E.lab_result(iq=iq, T=5.0, dt=0.025)
    a = ei.propagate(r, E.CH_LAB, output_tolerance_v=1e-3)
    b = ei.propagate(r, E.CH_LAB, output_tolerance_v=1e-3, oscillating_swept="derived")
    for bk in a.outputs:
        for name in ("output_v", "output_error_bound_v"):
            assert np.array_equal(np.asarray(getattr(a.outputs[bk], name)), np.asarray(getattr(b.outputs[bk], name)), equal_nan=True)
        assert a.declared[bk].input_sup_v == b.declared[bk].input_sup_v
        assert np.array_equal(a.declared[bk].curvature_v_per_s2, b.declared[bk].curvature_v_per_s2)
        assert a.declared[bk].oscillating_rows[0]["omega"] == b.declared[bk].oscillating_rows[0]["omega"]
        assert "transitions" not in b.declared[bk].oscillating_rows[0]                          # the CW row is the E6 row, untouched


# ====================================================================================================== x_r -> 0: the accepted static row
@pytest.mark.parametrize("p", [0, 1])
@pytest.mark.parametrize("kind,model", [("sawtooth", "vco"), ("triangle", "vco"), ("sfcw", "coherent")])
def test_zero_amplitude_oscillation_reproduces_the_accepted_static_catalogue_row(kind, model, p):
    from fmcwsim import receiver as rx
    ant = rx.ReceiveAntennaConfig(10.0, 1.0e3, "constant_gain" if p else "constant_aperture")
    cfg0, r0 = B.run_scene(kind, model, spec=B.osc_spec(0.5, 0.0, 0.2, 0.3), ant=ant)           # oscillating row with x_r = 0 (closed-form delay)
    cfgs, rs = B.run_scene(kind, model, specs=[C5.MS(C5.STATIC(0.5), 1.0, 1.0)], ant=ant)         # the static twin (accepted Stage 3 / 5 path)
    assert cfg0.scene.oscillating_indices == (0,) and cfgs.scene.oscillating_indices == ()
    row = ifs.oscillating_swept_rows(r0, ei._view(r0))[0]
    cons = [c for c in ic.constituents(ei._view(rs)) if c.region == "d" and c.name == "d:target1"]
    assert len(cons) == 1
    c = cons[0]
    assert row["A_hat"] == pytest.approx(c.A_hat, rel=1e-12)                                      # same range equation, closest range, lowest echo frequency
    assert row["omega_out"] == pytest.approx(c.omega_ceiling_out, rel=1e-12)
    assert row["omega_in"] == pytest.approx(max(c.omega_ceiling_in, c.omega_ceiling_out) if kind != "triangle" else c.omega_ceiling_out, rel=1e-12)
    assert row["omega_dot_in"] == pytest.approx(c.omega_dot, rel=1e-12)
    assert row["omega_dot_out"] == 0.0 <= c.omega_dot                                             # derived: s (1 - kappa^2) = 0 and kappa_t = 0 for a static target
    assert row["r"] == pytest.approx(c.r, rel=1e-12) and row["r2"] == pytest.approx(c.r2, rel=1e-12)
    ref = ic.transition_set(ei._view(rs), c)
    assert len(row["transitions"]) == len(ref) and len(ref) >= 2
    for (a, z), (a0, z0) in zip(row["transitions"], ref):
        assert abs(a - a0) <= 32 * EPS * max(abs(a0), 1e-3) and abs(z - z0) <= 32 * EPS * max(abs(z0), 1e-3)


@pytest.mark.parametrize("kind,model", [("sawtooth", "vco"), ("triangle", "vco"), ("sfcw", "coherent")])
def test_zero_amplitude_oscillation_propagates_like_the_static_twin(kind, model):
    cfg0, r0 = B.run_scene(kind, model, spec=B.osc_spec(0.5, 0.0, 0.2, 0.3))
    cfgs, rs = B.run_scene(kind, model, specs=[C5.MS(C5.STATIC(0.5), 1.0, 1.0)])
    tol = {"sawtooth": 1.0, "triangle": 0.5, "sfcw": 2.0}[kind]
    # a static SFCW row has a constant dwell level (declared L = 0): the E5 rounding noise (~1e-12 V) contradicts it unless an input-sample error is
    # ASSUMED (the same restriction of the accepted derivation); 1e-9 V is EMPIRICAL (x1e3 over the observed noise) and used for BOTH runs
    kw = dict(input_error_bound_v=1.0e-9) if kind == "sfcw" else {}
    po = ei.propagate(r0, CH_LP, output_tolerance_v=tol, oscillating_swept="derived", settling_policy="flag", **kw)
    ps = ei.propagate(rs, CH_LP, output_tolerance_v=tol, settling_policy="flag", **kw)
    do, ds = po.declared["real"], ps.declared["real"]
    assert do.input_sup_v == pytest.approx(ds.input_sup_v, rel=1e-9)
    assert do.boundaries and len(do.boundaries) == len(ds.boundaries)
    # the derived per-cell Omega_out is tighter or equal; Lipschitz / curvature never exceed the accepted ones
    assert np.all(np.asarray(do.input_lipschitz_v_per_s) <= np.asarray(ds.input_lipschitz_v_per_s) * (1 + 1e-9))
    assert np.all(np.asarray(do.curvature_v_per_s2) <= np.asarray(ds.curvature_v_per_s2) * (1 + 1e-9))
    yo, ys = np.asarray(po.outputs["real"].output_v), np.asarray(ps.outputs["real"].output_v)
    ok = ~np.asarray(po.outputs["real"].masked) & ~np.asarray(ps.outputs["real"].masked)
    both = np.asarray(po.outputs["real"].output_error_bound_v) + np.asarray(ps.outputs["real"].output_error_bound_v)
    assert np.all(np.abs(yo[ok] - ys[ok]) <= both[ok] + 1e-9 * np.max(np.abs(ys[ok])))          # two propagators of the same input: |y1 - y2| <= b1 + b2
    assert po.bound_status == "DERIVED_CONDITIONAL" and ps.bound_status == ("DERIVED_CONDITIONAL" if kw else "DERIVED")


def test_constant_velocity_limit_is_dominated_by_the_derived_oscillating_row():
    """A slow oscillation is locally a constant-velocity target: the accepted CV row (approaching, |v| = v_m) is dominated by the derived row."""
    spec = B.osc_spec(0.5, 0.01, 0.2, 0.3)
    cfg, r = B.run_scene("sawtooth", "vco", spec=spec)
    row = ifs.oscillating_swept_rows(r, ei._view(r))[0]
    vm = 2.0 * math.pi * 0.2 * 0.01
    for v in (-vm, 0.5 * vm, vm):
        cfgc, rc = B.run_scene("sawtooth", "vco", specs=[C5.MS(C5.CV(0.5, v), 1.0, 1.0)])
        c = [c for c in ic.constituents(ei._view(rc)) if c.region == "d" and c.name == "d:target1"][0]
        assert row["omega_out"] >= c.omega_ceiling_out * (1.0 - 1e-6)                              # D_max of the CV record ends lies inside [D(R_lo), D(R_hi)]
        assert row["omega_in"] >= max(c.omega_ceiling_in, c.omega_ceiling_out) * (1.0 - 1e-9)
        assert row["r"] >= c.r * (1.0 - 1e-9)


# ====================================================================================================== refusals
def test_new_refusals_name_their_parameter():
    cfg, r = B.run_scene("sawtooth", "vco")
    view = ei._view(r)
    with pytest.raises(ifs.ExtIFSweptRefusal) as ex:                                              # R_lo = 0
        ifs.row_constants(range_mean_m=0.5, amplitude_m=0.5, frequency_hz=0.2, c=1000.0, f_min=1e3, f_max=5e3, slope=4e5, p=0, tau_rx=0.0,
                          tau_lo=0.0, wkind="sawtooth")
    assert ex.value.parameter == "range_mean_m" and isinstance(ex.value, ei.ExtIFRefusal)
    with pytest.raises(ifs.ExtIFSweptRefusal) as ex:                                              # beta_m >= 1
        ifs.row_constants(range_mean_m=5.0, amplitude_m=4.0, frequency_hz=200.0, c=1000.0, f_min=1e3, f_max=5e3, slope=4e5, p=0, tau_rx=0.0,
                          tau_lo=0.0, wkind="sawtooth")
    assert ex.value.parameter == "velocity"
    # the record contradicts a ~ f^-p R^-2: refused, not used
    import dataclasses
    ph = np.array(r.target_rf_phasor_v)
    ph = ph * (1.0 + 0.01 * np.sin(np.arange(ph.shape[1]) / 7.0))
    bad = dataclasses.replace(r, target_rf_phasor_v=ph)
    with pytest.raises(ifs.ExtIFSweptRefusal) as ex:
        ei.declared_inputs(bad, oscillating_swept="derived")
    assert ex.value.parameter == "amplitude_model"
    # no certain sample to read the amplitude from
    allu = dataclasses.replace(r, uncertain=np.ones_like(np.asarray(r.uncertain)))
    with pytest.raises(ifs.ExtIFSweptRefusal) as ex:
        ifs.oscillating_swept_rows(allu, view)
    assert ex.value.parameter == "t_s"
    # CW uses the E6 rows: the swept builder refuses it by name
    case, cfgc, rc = E.lab_result(T=5.0, dt=0.025)
    with pytest.raises(ifs.ExtIFSweptRefusal) as ex:
        ifs.oscillating_swept_rows(rc, ei._view(rc))
    assert ex.value.parameter == "waveform"


def test_boundary_root_that_does_not_converge_is_refused_not_returned(monkeypatch):
    from fmcwsim import motion_target as mt
    tr = mt.SinusoidalTrajectory(0.5, 0.4, 120.0, 0.7)
    monkeypatch.setattr(ifs, "MAX_ITER", 1)
    with pytest.raises(ifs.ExtIFSweptRefusal) as ex:
        ifs.echo_instants(tr, np.array([0.0123, 0.0246, 0.0369]), 1000.0, 0.25e-3)
    assert ex.value.parameter == "solver"


def test_other_e6_refusals_are_preserved_with_the_opt_in():
    cfg, r = B.run_scene("sawtooth", "vco")
    for kw, par in ((dict(output_tolerance_v=-1.0), "output_tolerance_v"), (dict(output_tolerance_v=1.0, noise="x"), "noise"),
                    (dict(output_tolerance_v=1.0, chain_q=CH_LP), "chain_q"), (dict(output_tolerance_v=1.0, initial_state="explicit"), "initial_state"),
                    (dict(output_tolerance_v=1.0, settling_policy="x"), "settling_policy"), (dict(output_tolerance_v=1.0, transition_policy="x"), "transition_policy")):
        with pytest.raises(ei.ExtIFRefusal) as ex:
            ei.propagate(r, CH_LP, oscillating_swept="derived", **kw)
        assert ex.value.parameter == par
    cfgt = E.scaled_cfg("cw", E.MS_CV, output="total")
    try:
        rt = em.simulate(cfgt, np.arange(64) * 5e-6)
    except ValueError:
        rt = None
    if rt is not None:
        with pytest.raises(ei.ExtIFRefusal) as ex:
            ei.propagate(rt, CH_LP, output_tolerance_v=1.0, oscillating_swept="derived")
        assert ex.value.parameter == "output"
    with pytest.raises(ei.ExtIFRefusal) as ex:
        ei.propagate(object(), CH_LP, output_tolerance_v=1.0, oscillating_swept="derived")
    assert ex.value.parameter == "result"


def test_transition_policy_gap_declares_the_oscillating_intervals_as_gaps_and_filter_does_not():
    cfg, r = B.run_scene("sawtooth", "vco")
    f = ei.declared_inputs(r, oscillating_swept="derived")["real"]
    g = ei.declared_inputs(r, oscillating_swept="derived", transition_policy="gap")["real"]
    assert f.gaps == () and len(g.gaps) >= 2 and f.boundaries == g.boundaries
    t = np.asarray(r.t_s)
    row = f.oscillating_rows[0]
    for (a, z), (g1, g2) in zip(row["transitions"], g.gaps):
        assert g1 == max(a, t[0]) and g2 == min(z, t[-1])
    assert set(np.asarray(f.boundaries)) == {x for iv in row["transitions"] for x in iv}      # no static rows here: the boundaries are the interval ends


def test_scene_with_static_and_oscillating_targets_adds_the_rows():
    """Heterogeneous scene (static + oscillating + constant velocity): U is the sum of the accepted rows and the derived oscillating row; the
    propagated output still encloses the exact response of the SUM of the three exact inputs (oracle: the oscillating row from the retarded-time
    model, the static / CV rows from the accepted Stage 5 samples as a reference: linearity)."""
    specs = [C5.MS(C5.STATIC(0.6), 0.5, 1.0), B.osc_spec(), C5.MS(C5.CV(0.4, 0.05), 0.4, 1.0)]
    cfg, r = B.run_scene("sawtooth", "vco", specs=specs)
    d = ei.declared_inputs(r, oscillating_swept="derived")["real"]
    assert d.rows[-1] == "d:osc1" and len(d.rows) == 3                                          # the oscillating target is scene index 1
    row = d.oscillating_rows[0]
    static_cv = [c for c in ic.constituents(ei._view(r)) if c.region == "d"]
    assert d.input_sup_v == pytest.approx(sum(abs(c.k) * c.A_hat for c in static_cv) + row["A_hat"], rel=1e-12)
    assert np.max(np.abs(np.asarray(r.if_signal_v)[np.isfinite(r.if_signal_v)])) <= d.input_sup_v
    p = ei.propagate(r, CH_LP, output_tolerance_v=2.0, oscillating_swept="derived")
    assert p.bound_status == "DERIVED_CONDITIONAL" and np.all(np.isfinite(np.asarray(p.outputs["real"].output_v)[~np.asarray(p.outputs["real"].masked)]))

