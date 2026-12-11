"""K1 fix pass 1 (findings K1-R01 and K1-R02 of the K1 independent review). SYNTHETIC; every value is an EXAMPLE. No formal acceptance claim.

K1-R01 (MAJOR): the verdict of the K1 refusal L-PATTERN-FARFIELD (B2) reads the target kinematics and the record window, which were not in the B2 block hash, so the shell's
ResultCache reused a B2 result across a scope-4 edit that flips the verdict. Fixed in lab_core._b2_extra_payload (+ _b2_farfield_payload). Asserted here with the shell's own
runner and store (lab_app.AppChainRunner, lab_core.LabStore and its ResultCache): an INCREMENTAL session shows, after every edit, exactly what a FRESH session shows for the same
state, for range / oscillation amplitude / velocity / record t0 edits that cross R_ff in both directions; plus the hash contract (the key exists only where the rule can apply;
the reference hashes of every other state are unchanged).

K1-R02 (MAJOR): the scope-2 'far_field' condition (and the scope-3 'far_field_range' condition) said 'satisfied' while B2 was REFUSED for the far field. Fixed in
lab_text_a._tx_pattern_variables / _vars_tx: on the scaled scene the condition uses lab_core.pattern_farfield_distance_m (the refusal's closed form) with the engine's
inclusive boundary. Asserted here: for every scaled state, pattern and size on a range grid, NOT_SATISFIED <=> L-PATTERN-FARFIELD present (both scopes), and agreement with V4.

ORACLES (independent of lab_core / lab_text_a): the closed form written HERE from the stored fields, checked against the ENGINE's antenna_pattern.far_field_indicator; the FRESH
session as the reference of the incremental one (the defect is a history dependence). Tolerance on a threshold compared with the engine: 16 eps relative (DERIVED as in
tests/test_lab_k1_scaled_tx_aperture.py: <= 8 roundings of <= eps / 2 per evaluation, factor 2 for operation order).
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from fmcwsim import antenna_pattern as AP
from fmcwsim import lab_app as A
from fmcwsim import lab_core as L
from fmcwsim import lab_text_a as TA
from fmcwsim import lab_text_b as TB
from fmcwsim import radar_equation as RQ
from fmcwsim import receiver as RX

SCALED, LAB = "scaled_educational", "lab_class_example"
SAW = "ref_sawtooth_iq_single_scaled_noif"
CW = "edusim_cw_stationary_target"
PATTERN_DIMS = {"rectangular_aperture": ("pattern_width_m", "pattern_height_m"), "circular_aperture": ("pattern_diameter_m",)}
REL = 16 * np.finfo(float).eps


def _with_tx(st, pattern, d):
    return L.set_fields(st, {"tx.pattern": pattern, **{f"tx.{k}": d for k in PATTERN_DIMS[pattern]}})


def _scaled_states():
    return (L.default_state(SCALED),) + tuple(L.preset_state(n) for n in L.preset_names() if L.preset_state(n).scale == SCALED)


def _oracle(st, d):
    """(R_ff [m], R_min over the enabled targets [m], near: bool) written HERE from the stored fields; R_ff checked against the engine's far_field_indicator."""
    c = st.propagation.c_mps
    g = st.generator
    f_max = g.f0_hz + g.bandwidth_hz if g.kind in ("sawtooth", "triangle") else (g.f0_hz if g.kind == "cw" else g.f_max_hz)
    assert f_max == g.f_max_hz
    v, r_min = [], []
    for t in st.targets.enabled:
        if t.motion == "oscillating":
            v.append(2.0 * math.pi * t.osc_frequency_hz * t.osc_amplitude_m)
            r_min.append(t.range_m - t.osc_amplitude_m)
        elif t.motion == "constant_velocity":
            t0, t1 = st.record.t0_s, st.record.t0_s + st.record.n_samples / st.record.fs_hz
            v.append(abs(t.velocity_mps))
            r_min.append(min(t.range_m + t.velocity_mps * t0, t.range_m + t.velocity_mps * t1))
        else:
            v.append(0.0)
            r_min.append(t.range_m)
    v_pk = max(v)
    lam_hi = c / (f_max * (c + v_pk) / (c - v_pk))
    ind = AP.far_field_indicator(d, lam_hi, min(r_min))
    assert math.isclose(ind.threshold_m, max(2.0 * d * d / lam_hi, RX.N_LAMBDA * lam_hi), rel_tol=REL, abs_tol=0.0)
    return ind.threshold_m, min(r_min), not ind.in_far_field


def _status(st, scope, key):
    return {r.key: r for r in TA.evaluate_validity(scope, st)}[key]


# ====================================================================================================== K1-R01: incremental == fresh in the shell's runner
def _shown(state, upto="B3"):
    """What a FRESH session shows for `state` (new store, new cache, new runner)."""
    store = L.LabStore(state)
    run = A.AppChainRunner().run(store.state, upto=upto, cache=store.cache)
    return {b: run.blocks[b].status for b in run.blocks}


def _cv(st, r, v):
    return L.set_fields(st, {"targets[t1].motion": "constant_velocity", "targets[t1].range_m": r, "targets[t1].velocity_mps": v})


SEQUENCES = {
    # name: (start state builder, [(path, value), ...]) - every sequence crosses R_ff in both directions (asserted below, non-vacuous)
    "cw-range-slider": (lambda: L.set_field(_with_tx(L.preset_state(CW), "circular_aperture", 1.0), "targets[t1].range_m", 10.0),
                        [("targets[t1].range_m", 9.5), ("targets[t1].range_m", 10.0), ("targets[t1].range_m", 9.5)]),
    "saw-range": (lambda: L.set_field(_with_tx(L.preset_state(SAW), "rectangular_aperture", 1.0), "targets[t1].range_m", 12.0),
                  [("targets[t1].range_m", 5.0), ("targets[t1].range_m", 12.0)]),
    "saw-osc-amplitude": (lambda: L.set_field(_with_tx(L.preset_state(SAW), "circular_aperture", 1.0), "targets[t1].range_m", 10.5),
                          [("targets[t1].osc_amplitude_m", 0.6), ("targets[t1].osc_amplitude_m", 0.03)]),
    "saw-velocity": (lambda: _cv(_with_tx(L.preset_state(SAW), "circular_aperture", 1.0), 10.5, -0.1),
                     [("targets[t1].velocity_mps", -0.3), ("targets[t1].velocity_mps", -0.1)]),
    "saw-record-t0": (lambda: _cv(_with_tx(L.preset_state(SAW), "circular_aperture", 1.0), 10.5, -0.1),
                      [("record.t0_s", 3.0), ("record.t0_s", 0.0)]),
}


@pytest.mark.parametrize("name", sorted(SEQUENCES))
def test_k1r01_an_incremental_session_shows_what_a_fresh_session_shows_across_the_far_field_boundary(name):
    build, steps = SEQUENCES[name]
    st0 = build()
    store = L.LabStore(st0)
    runner = A.AppChainRunner()
    verdicts = []
    for k in range(len(steps) + 1):
        if k:
            store.set(*steps[k - 1])
        st = store.state
        run = runner.run(st, upto="B3", cache=store.cache)
        inc = {b: run.blocks[b].status for b in run.blocks}
        thr, r_min, near = _oracle(st, 1.0)
        verdicts.append(near)
        assert inc == _shown(st), (name, k, inc, _shown(st))                                  # the history never changes what is shown
        assert (inc["B2"] == "REFUSED") is near, (name, k, inc, thr, r_min)                     # and it is the closed-form verdict
        assert (L.PATTERN_FARFIELD_ID in L.validate(st).ids()) is near
    assert True in verdicts and False in verdicts and verdicts[0] != verdicts[1], (name, verdicts)   # the sequence really crosses R_ff (both directions)


def test_k1r01_the_review_scenario_is_shown_refused_after_the_slider_move():
    """build_lab/K1/verify/rev_app_stale.py, as a test: scaled CW, d = 1 m, R 10 -> 9.5 m (slider-reachable): B2 REFUSED, B3 / B4 NOT_EVALUATED, B2 not reused."""
    st = L.set_field(_with_tx(L.preset_state(CW), "circular_aperture", 1.0), "targets[t1].range_m", 10.0)
    store = L.LabStore(st)
    runner = A.AppChainRunner()
    r0 = runner.run(store.state, upto="B4", cache=store.cache)
    assert [r0.blocks[b].status for b in ("B1", "B2", "B3", "B4")] == ["EVALUATED"] * 4
    store.set("targets[t1].range_m", 9.5)
    r1 = runner.run(store.state, upto="B4", cache=store.cache)
    assert [r1.blocks[b].status for b in ("B1", "B2", "B3", "B4")] == ["EVALUATED", "REFUSED", "NOT_EVALUATED", "NOT_EVALUATED"]
    assert "B2" not in r1.reused                                                                # the 10 m B2 result is not reused for 9.5 m
    assert L.block_hashes(store.state)["B2"] != L.block_hashes(st)["B2"]


def test_k1r01_the_b2_hash_moves_exactly_with_what_b2_shows():
    base = _with_tx(L.preset_state(SAW), "circular_aperture", 1.0)
    h = lambda s: L.block_hashes(s)["B2"]                                                      # noqa: E731
    acc1, acc2 = (L.set_field(base, "targets[t1].range_m", r) for r in (12.0, 20.0))           # both accepted: [] in both -> the SAME B2 hash (no spurious invalidation)
    ref1, ref2 = (L.set_field(base, "targets[t1].range_m", r) for r in (5.0, 6.0))             # both refused, different nearest R_min -> the refusal text differs
    assert not _oracle(acc1, 1.0)[2] and not _oracle(acc2, 1.0)[2] and _oracle(ref1, 1.0)[2] and _oracle(ref2, 1.0)[2]
    assert h(acc1) == h(acc2) and h(ref1) != h(ref2) and h(acc1) != h(ref1)
    assert L._b2_extra_payload(acc1)["tx_farfield"] == [] and L._b2_extra_payload(ref1)["tx_farfield"] == [f.summary for f in L.validate(ref1).by_id(L.PATTERN_FARFIELD_ID)]
    # a record edit (t0) that does not touch the verdict keeps the hash; the review's t0 case (constant velocity) moves it only when the verdict text moves
    assert h(L.set_field(acc1, "record.t0_s", 1.0)) == h(acc1)
    cv = _cv(base, 10.5, -0.1)
    assert h(L.set_field(cv, "record.t0_s", 3.0)) != h(cv)


def test_k1r01_no_key_where_the_rule_cannot_apply_and_every_reference_hash_is_unchanged(monkeypatch):
    """The key is added ONLY on the scaled scene, with a TX pattern, for an aperture the engine accepts (and in the view of B2). Everywhere else the B2 payload and hash are
    the pre-fix ones (oracle: the same uncached hash function with the new payload switched off)."""
    cases = {
        "scaled-0.22-refused-aperture (C1 28th case)": _with_tx(L.preset_state(SAW), "circular_aperture", 0.22),
        "scaled-no-pattern": L.preset_state(SAW),
        "lab-class-pattern-near": _with_tx(L.preset_state("ref_sawtooth_iq_single_lab_noif"), "rectangular_aperture", 1.0),
        "lab-class-pattern-near-isolated": _with_tx(L.preset_state("ref_sawtooth_iq_single_lab_noif"), "rectangular_aperture", 1.0).with_mode("isolated"),
    }
    states = dict(cases)
    for k, st in states.items():
        assert "tx_farfield" not in L._b2_extra_payload(st), k
    before = {k: L._block_hashes_uncached(st) for k, st in states.items()}
    monkeypatch.setattr(L, "_b2_farfield_payload", lambda state: None)
    for k, st in states.items():
        assert L._block_hashes_uncached(st) == before[k], k
    for n in L.preset_names():                                                                  # every preset (all ref_* 0.2 Hz scenarios included) has no TX pattern: no key
        assert "tx_farfield" not in L._b2_extra_payload(L.preset_state(n)), n


def test_k1r01_isolated_mode_hashes_the_verdict_validate_gives():
    """ISOLATED: B2 is judged on canonical_state(state, 'B2') (the canonical generator of the scale); the payload is that verdict, not the user's generator's."""
    st = L.set_field(_with_tx(L.preset_state(CW), "circular_aperture", 1.0), "targets[t1].range_m", 9.5).with_mode("isolated")
    rep = L.validate(st)
    assert L._b2_extra_payload(st)["tx_farfield"] == [f.summary for f in rep.by_id(L.PATTERN_FARFIELD_ID)]
    cs = L.canonical_state(st, "B2")
    assert (L.PATTERN_FARFIELD_ID in rep.ids()) is _oracle(cs, 1.0)[2]


def test_k1r01_the_coupling_is_documented():
    assert any("L-PATTERN-FARFIELD" in s and "record.t0_s" in s and "targets.range_m" in s for s in L.COUPLING_DEPENDS_ON["B2"])


# ====================================================================================================== K1-R02: the scope-2 / scope-3 condition agrees with the refusal
@pytest.mark.parametrize("pattern", sorted(PATTERN_DIMS))
@pytest.mark.parametrize("d", [1.0, 2.0])
def test_k1r02_on_every_scaled_state_the_far_field_conditions_are_not_satisfied_exactly_when_b2_is_refused(pattern, d):
    n = flips = 0
    for st0 in _scaled_states():
        for r in (1.0, 5.0, 9.0, 12.0, 45.0):
            st = L.set_fields(_with_tx(st0, pattern, d), {f"targets[{t.id}].range_m": r for t in st0.targets.enabled})
            thr, r_min, near = _oracle(st, d)
            refused = L.PATTERN_FARFIELD_ID in L.validate(st).ids()
            assert refused is near, (st0.name, r)
            s2 = _status(st, "scope2_tx", "far_field")
            s3 = _status(st, "scope3_propagation", "far_field_range")
            assert s2.status == ("NOT_SATISFIED" if near else "SATISFIED"), (st0.name, r, s2.text)
            assert s3.status == ("NOT_SATISFIED" if near else "SATISFIED"), (st0.name, r, s3.text)
            vals, _ = TA.scope_variables(st, "scope2_tx")
            assert math.isclose(vals["R_far_field"], thr, rel_tol=REL, abs_tol=0.0) and vals["R_min_far_field"] == r_min
            v4 = {x.pid: x for x in TB.evaluate_validity("B4", st)}["V4-FARFIELD"]
            assert (v4.status == "VIOLATED") is near
            n += 1
            flips += near
    assert n == 28 * 5 and 0 < flips < n


def test_k1r02_the_review_examples_and_the_exact_boundary():
    """Review cases (rev_scope2_consistency.out.txt): each was 'satisfied' while REFUSED. Boundary on the scaled CW preset: R_ff = 10 lambda = 10 m exactly (lambda(f_hi) = 1 m,
    static target): at R = 10 m the engine says 'far field' (R >= R_ff) and the refusal is absent, so the condition is satisfied; one ulp below, both flip."""
    for preset, d, r in ((SAW, 1.0, 9.0), (CW, 1.0, 3.0), (CW, 1.0, 5.0), (CW, 1.0, 9.0), (SAW, 2.0, 12.0)):
        st = L.set_field(_with_tx(L.preset_state(preset), "circular_aperture", d), "targets[t1].range_m", r)
        assert L.PATTERN_FARFIELD_ID in L.validate(st).ids()
        assert _status(st, "scope2_tx", "far_field").status == "NOT_SATISFIED", (preset, d, r)
        assert _status(st, "scope3_propagation", "far_field_range").status == "NOT_SATISFIED", (preset, d, r)
    base = _with_tx(L.preset_state(CW), "circular_aperture", 1.0)
    for r, ok in ((10.0, True), (float(np.nextafter(10.0, 0.0)), False)):
        st = L.set_field(base, "targets[t1].range_m", r)
        thr, r_min, near = _oracle(st, 1.0)
        assert thr == 10.0 and near is (not ok)
        assert (L.PATTERN_FARFIELD_ID not in L.validate(st).ids()) is ok
        res = _status(st, "scope2_tx", "far_field")
        assert (res.status == "SATISFIED") is ok and (res.value == 1.0) is ok


def test_k1r02_isolated_mode_agrees_with_the_refusal_it_shows():
    """ISOLATED: B2 is judged with the canonical generator of the scale (lab_core.canonical_state). On the scaled CW preset with d = 2 m and R = 12 m the user's CW generator
    (lambda(f_hi) = 1 m: R_ff = max(8, 10) = 10 m) would accept, the canonical sweep (lambda(f_hi) ~ 0.2 m: R_ff ~ 40 m) refuses: the condition must follow the refusal."""
    seen_disagree = False
    for preset in (SAW, CW):
        for d in (1.0, 2.0):
            for r in (9.0, 12.0, 45.0):
                st = L.set_field(_with_tx(L.preset_state(preset), "circular_aperture", d), "targets[t1].range_m", r).with_mode("isolated")
                refused = L.PATTERN_FARFIELD_ID in L.validate(st).ids()
                assert refused is _oracle(L.canonical_state(st, "B2"), d)[2]
                seen_disagree |= refused is not _oracle(st, d)[2]
                assert _status(st, "scope2_tx", "far_field").status == ("NOT_SATISFIED" if refused else "SATISFIED"), (preset, d, r)
    assert seen_disagree                                                                        # non-vacuous: the user's generator would give another verdict somewhere


def test_k1r02_the_laboratory_class_condition_is_unchanged():
    """Lab-class: the conventional 2 d^2 / lambda(f0) indicator with the strict boundary (tests/test_lab_text_a_boundaries.py, unchanged); no engine rule there."""
    lab = L.preset_state("ref_sawtooth_iq_single_lab_noif")
    st = _with_tx(lab, "circular_aperture", 0.44)
    vals, _ = TA.scope_variables(st, "scope2_tx")
    lam0 = lab.propagation.c_mps / lab.generator.f0_hz
    assert vals["ff_engine_rule"] is False and "R_min_far_field" not in vals
    assert vals["R_far_field"] == float(RQ.far_field_distance(0.44, lam0)) and vals["R_far_margin"] == vals["R_min_scene"] / vals["R_far_field"]


def test_k1r02_the_learner_text_states_the_scaled_rule():
    for scope, key in (("scope2_tx", "far_field"), ("scope3_propagation", "far_field_range")):
        c = {x.key: x for x in TA.CONDITIONS[scope]}[key]
        assert "L-PATTERN-FARFIELD" in c.meaning and "10 lambda(f_hi)" in c.meaning and "f_{hi}" in c.latex and r"10\,\lambda(f_{hi})" in c.latex
        assert c.expr == "R_far_margin > 1 or (ff_engine_rule and R_far_margin >= 1)" and "ff_engine_rule" in c.variables
