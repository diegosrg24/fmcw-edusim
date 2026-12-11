"""B2x (campaign C, 2026-11-30): the far-field indicators of scopes 4 / 5 see the RECEIVE pattern's aperture, and the scaled receive aperture rule is re-enabled. SYNTHETIC;
every value is an EXAMPLE (laboratory antenna sizes are UNKNOWN). No formal acceptance claim.

What changed (fmcwsim/lab_text_b.py, fmcwsim/lab_core.SCALED_APERTURE_SIDES):
  * receive-side far-field size d_rx = max(rx.aperture_size_m, largest dimension of the SELECTED receive pattern) (rectangular: max(width, height); circular: diameter; pattern
    'none': the pattern dimensions are inactive and never enter); the V4/V5-FARFIELD reads include rx.pattern*; the V5 formula and the NOT_EVALUATED message state it.
    This closes B2p-REV-01 (an RX pattern on a scaled state was accepted / acceptable while V4/V5 said 'no aperture size declared') and the PRE-EXISTING lab-class case
    rx.pattern_width_m > rx.aperture_size_m (the indicator used the smaller declared size).
  * B2x had set SCALED_APERTURE_SIDES = ("tx", "rx") (an RX pattern accepted on every scaled state with the rule's 2 m). FIX PASS 3 (B2x-REV-01, MAJOR) GATES it again:
    SCALED_APERTURE_SIDES = ("tx",). lab_chain (not a B2x file) gives the B5 engine port no receive size for a pattern, so the accepted state's scope 7-9 results were shown
    as EVALUATED although the engine masks / refuses them when the same 2 m is declared (tests/test_lab_b2x_gate.py). The inactive receive aperture of a scaled state is 0.22 m
    again, an RX pattern there is REFUSED by name (B1a-REV-02 re-opened, explicit gap) until the owner applies build_lab/B2x/proposed_lab_chain_b5.py. The indicator itself is
    kept and still tested here on the path that stays open: a learner-typed receive aperture of 2 m (>= 1 wavelength) plus an RX pattern, ACCEPTED and FLAGGED (every scaled
    target lies within 2.0 m, while R_ff is 10 m (CW floor) ... 40.03 m).

Oracles (independent of lab_text_b): the ENGINE function antenna_pattern.far_field_indicator(d, lambda, R) (threshold max(2 d^2 / lambda, N_LAMBDA lambda) and its in_far_field
verdict), with lambda(f_hi) = c / (f_max (c + v_pk) / (c - v_pk)) written here from the stored fields (the engine's f_hi definition, see
test_lab_text_b_predicates.test_far_field_threshold_equals_the_engine_threshold); d chosen by hand per case. For the bit-identity of the pattern-'none' states the oracle is the
same build with the receive side of the rule switched ON (SCALED_APERTURE_SIDES = ("tx", "rx"), the B2x state before fix pass 3) and AUDIT's `flat` of the RAW builders
(engine_view patched to the identity). Tolerance on the threshold: 16 eps relative (DERIVED: each evaluation of the same closed form takes <= 8 roundings of <= eps / 2 (c + v, c - v, the product, the
quotient, c / f_hi, d^2, 2 d^2, the division), so the two values differ by at most 8 eps; 16 eps leaves a factor 2 for a different operation order). Everything else EXACT.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

import test_lab_audit_controls as T
from fmcwsim import antenna_pattern as AP
from fmcwsim import lab_chain as C
from fmcwsim import lab_core as L
from fmcwsim import lab_session as S
from fmcwsim import lab_text_b as TB

SCALED, LAB = "scaled_educational", "lab_class_example"
DIMS = ("pattern_width_m", "pattern_height_m", "pattern_diameter_m")
RX_PATTERN_READS = ("rx.pattern", "rx.pattern_width_m", "rx.pattern_height_m", "rx.pattern_diameter_m")
EPS = np.finfo(float).eps
REL = 16 * EPS                                                                               # DERIVED in the module docstring
LAB_REF = "ref_sawtooth_iq_single_lab_noif"
SCALED_PRESETS = tuple(n for n in L.preset_names() if L.preset_state(n).scale == SCALED)
LAB_PRESETS = tuple(n for n in L.preset_names() if L.preset_state(n).scale == LAB)


def _lam_hi(st: L.LabState) -> float:
    c = st.propagation.c_mps
    v = max(t.peak_speed_mps for t in st.targets.enabled)
    return c / (st.generator.f_max_hz * (c + v) / (c - v))


def _far(block: str, st: L.LabState):
    return {r.pid: r for r in TB.evaluate_validity(block, st)}[f"V{block[1]}-FARFIELD"]


def _assert_rx_rows_match_the_engine_indicator(res, st, d):
    """Every t*/rx row: limit = the engine threshold for d (16 eps), and status = the engine's verdict on the row's own range value (EXACT boolean)."""
    lam = _lam_hi(st)
    rows = [x for x in res.rows if x.subject.endswith("/rx")]
    assert [x.subject for x in rows] == [f"{t.id}/rx" for t in st.targets.enabled], (res.pid, res.status, res.message)
    for x in rows:
        eng = AP.far_field_indicator(d, lam, x.value)
        assert math.isclose(x.limit, eng.threshold_m, rel_tol=REL, abs_tol=0.0), (res.pid, x, eng.threshold_m)
        assert (x.status == "OK") is eng.in_far_field and x.status in ("OK", "VIOLATED"), (res.pid, x, eng)
    return rows


def _scaled_states():
    return (L.default_state(SCALED),) + tuple(L.preset_state(n) for n in SCALED_PRESETS)


def _clear_caches():
    for f in (L._preset_cached, L._default_cached, L._default_base, L._canonical_chain):
        f.cache_clear()


@pytest.fixture
def rx_side_on(monkeypatch):
    """The ORACLE build: the B2x state before fix pass 3 (the receive side IN the rule). Yields a function name -> state; caches restored after."""
    def build():
        monkeypatch.setattr(L, "SCALED_APERTURE_SIDES", ("tx", "rx"))
        _clear_caches()
        try:
            return {"default " + s: L.default_state(s) for s in L.SCALES} | {n: L.preset_state(n) for n in L.preset_names()}
        finally:
            monkeypatch.undo()
            _clear_caches()
    return build


def _now():
    return {"default " + s: L.default_state(s) for s in L.SCALES} | {n: L.preset_state(n) for n in L.preset_names()}


# ====================================================================================================== (1) the receive-side size rule, lab-class cases chosen by hand
CASES = [  # (id, fields, d chosen by hand)
    ("rect_width_above_declared", {"rx.pattern": "rectangular_aperture", "rx.pattern_width_m": 1.0, "rx.pattern_height_m": 0.3}, 1.0),
    ("rect_height_is_the_largest", {"rx.pattern": "rectangular_aperture", "rx.pattern_width_m": 0.3, "rx.pattern_height_m": 0.8}, 0.8),
    ("circular_diameter", {"rx.pattern": "circular_aperture", "rx.pattern_diameter_m": 0.9}, 0.9),
    ("declared_size_larger_than_pattern", {"rx.pattern": "rectangular_aperture", "rx.aperture_size_m": 0.5}, 0.5),       # pattern 0.22 x 0.22
    ("pattern_alone_declares", {"rx.pattern": "circular_aperture", "rx.pattern_diameter_m": 0.3, "rx.aperture_size_m": None}, 0.3),
    ("inactive_dims_never_enter", {"rx.pattern_width_m": 5.0, "rx.pattern_height_m": 5.0, "rx.pattern_diameter_m": 5.0}, 0.22),  # pattern 'none'
]


@pytest.mark.parametrize("fields, d", [c[1:] for c in CASES], ids=[c[0] for c in CASES])
def test_the_receive_far_field_size_is_the_larger_of_the_declared_size_and_the_selected_pattern(fields, d):
    st = L.set_fields(L.preset_state(LAB_REF), fields)
    assert not [f for f in L.validate(st).findings if f.status == "REFUSED"], [(f.id, f.parameter) for f in L.validate(st).findings if f.status == "REFUSED"]
    for block in ("B4", "B5"):
        res = _far(block, st)
        rows = _assert_rx_rows_match_the_engine_indicator(res, st, d)
        assert res.applicable and len(rows) == len(st.targets.enabled)
        assert f"d = {d:.6g} m" in rows[0].note
    assert [x.subject for x in _far("B5", st).rows] == [f"{t.id}/rx" for t in st.targets.enabled]       # scope 5: the receive aperture only
    assert [x.subject for x in _far("B4", st).rows] == [f"{t.id}/rx" for t in st.targets.enabled]       # no TX pattern: no transmit row


def test_the_pre_existing_lab_class_defect_is_closed_a_wide_receive_pattern_is_flagged():
    """Pre-existing (not created by B2p): on the lab-class reference a 1 m receive pattern with the declared 0.22 m was judged with 0.22 m (OK at 1.497 m >= 1.13 m) although the
    1 m aperture's far field starts at about 17.7 m. Now VIOLATED (engine verdict), while the 0.22 m pattern alone stays OK (non-vacuous contrast)."""
    base = L.preset_state(LAB_REF)
    assert base.rx.aperture_size_m == 0.22
    wide = L.set_fields(base, {"rx.pattern": "rectangular_aperture", "rx.pattern_width_m": 1.0})
    small = L.set_field(base, "rx.pattern", "rectangular_aperture")
    lam = _lam_hi(base)
    (t,) = base.targets.enabled
    for block in ("B4", "B5"):
        w, s = _far(block, wide), _far(block, small)
        assert w.status == "VIOLATED" and s.status == "OK", (w.status, s.status)
        assert not AP.far_field_indicator(1.0, lam, w.rows[0].value).in_far_field and AP.far_field_indicator(0.22, lam, s.rows[0].value).in_far_field
        assert w.rows[0].value == s.rows[0].value <= t.range_m                               # the same target range; only d differs
        assert 17.0 < w.rows[0].limit < 18.0 and 1.0 < s.rows[0].limit < 1.2


def test_no_declared_size_is_not_evaluated_and_the_message_names_both_sources():
    st = L.set_field(L.preset_state(LAB_REF), "rx.aperture_size_m", None)
    r4, r5 = _far("B4", st), _far("B5", st)
    assert r4.status == r5.status == "NOT_EVALUATED" and r4.rows == r5.rows == ()
    assert "no rx.aperture_size_m and no receive or transmit aperture pattern selected" in r4.message and "never inferred from the gain" in r4.message
    assert "no rx.aperture_size_m and no receive aperture pattern selected" in r5.message
    tx_only = L.set_field(st, "tx.pattern", "circular_aperture")                             # scope 5 ignores the transmit aperture; scope 4 judges it
    assert _far("B5", tx_only).status == "NOT_EVALUATED"
    assert [x.subject for x in _far("B4", tx_only).rows] == [f"{t.id}/tx" for t in st.targets.enabled]


def test_the_v4_v5_statements_declare_the_receive_pattern_reads_and_formula():
    p4, p5 = TB.PREDICATE_BY_ID["V4-FARFIELD"], TB.PREDICATE_BY_ID["V5-FARFIELD"]
    for p in (p4, p5):
        assert set(RX_PATTERN_READS) <= set(p.reads) and "rx.aperture_size_m" in p.reads, p.pid
    assert p5.formula.endswith("d = max(rx.aperture_size_m, largest dimension of the receive pattern)")
    assert not [x for x in p5.reads if x.startswith("tx.")]                                  # scope 5 judges the receive aperture only
    # every RX-pattern read is really read on a state with that pattern (rectangular reads width + height, circular the diameter), and none is read with pattern 'none'
    base = L.preset_state(LAB_REF)
    seen_none = set(p5.evaluate(base).seen)
    assert "rx.pattern" in seen_none and not ({"rx.pattern_width_m", "rx.pattern_height_m", "rx.pattern_diameter_m"} & seen_none)
    assert {"rx.pattern_width_m", "rx.pattern_height_m"} <= set(p5.evaluate(L.set_field(base, "rx.pattern", "rectangular_aperture")).seen)
    assert "rx.pattern_diameter_m" in set(p5.evaluate(L.set_field(base, "rx.pattern", "circular_aperture")).seen)


# ====================================================================================================== (2) the scaled RX pattern: gated by default, flagged when the learner types 2 m
RX_USER_2M = {f"rx.{d}": 2.0 for d in DIMS}                                                  # a learner-typed receive aperture of 2 scaled wavelengths (legal: >= 1 wavelength)


@pytest.mark.parametrize("pattern", ["rectangular_aperture", "circular_aperture"])
def test_on_every_scaled_state_a_typed_2m_rx_pattern_is_accepted_and_v4_v5_farfield_are_violated(pattern):
    """Fix pass 3: the lab's own scaled states hold 0.22 m in the inactive receive aperture again (gate, B2x-REV-01), so the 2 m receive aperture is TYPED here; the indicator
    contract is the B2x one, unchanged: accepted, V4 and V5 VIOLATED at the engine threshold for d = 2 m on all 28 states. The default path is pinned in test_lab_b2x_gate.py."""
    assert L.SCALED_APERTURE_SIDES == ()                                                     # K1 (G-02): the transmit side is out too (was ("tx",)); the receive gate unchanged
    n = 0
    for st in _scaled_states():
        assert {d: getattr(st.rx, d) for d in DIMS} == {d: 0.22 for d in DIMS}, st.name    # the gate: the lab's own state does not carry the receive rule
        new = L.set_field(L.set_fields(st, RX_USER_2M), "rx.pattern", pattern)
        assert st.rx.aperture_size_m is None, st.name                                        # the receive size comes from the pattern alone (2 m, typed)
        refused = [(f.id, f.parameter, f.controls) for f in L.validate(new).findings if f.status == "REFUSED" and any(c.startswith("rx.") for c in f.controls)]
        assert refused == [], (st.name, refused)
        for block in ("B4", "B5"):
            res = _far(block, new)
            rows = _assert_rx_rows_match_the_engine_indicator(res, new, 2.0)
            assert res.status == "VIOLATED" and all(x.status == "VIOLATED" and x.value < x.limit for x in rows), (st.name, block, res.rows)
            assert [x.subject for x in res.rows] == [x.subject for x in rows]               # no TX pattern: only receive rows
        n += 1
    assert n == 28


def test_a_scaled_rx_pattern_runs_and_its_scope_5_panel_inputs_carry_the_violation():
    """The run path (explicit, as the Run button) of the reference scaled preset with a TYPED 2 m RX pattern (fix pass 3: the default path is gated): B5 EVALUATED, and the
    validity list evaluated on the same state is VIOLATED for the far field (computed, not inside the model's validity: the statement the learner reads)."""
    st = L.set_fields(L.preset_state("ref_sawtooth_iq_single_scaled_noif"), {"rx.pattern": "circular_aperture", "rx.pattern_diameter_m": 2.0})
    run = C.run_chain(st, "B5", explicit=True)
    assert all(run.status(b) == "EVALUATED" for b in ("B1", "B2", "B3", "B4", "B5")), {b: run.status(b) for b in L.BLOCKS[:5]}
    assert _far("B5", st).status == "VIOLATED"


# ====================================================================================================== (3) pattern-'none' states: bit-identical to the B2x build (receive side on)
def test_lab_class_states_are_unchanged_and_scaled_states_move_only_the_inactive_receive_apertures(rx_side_on):
    now, off = _now(), rx_side_on()                                                           # off = the B2x build (receive side ON); now = fix pass 3 (gated)
    assert set(now) == set(off) and len(now) == 58
    rx3 = {f"rx.{d}" for d in DIMS}
    tx3 = {f"tx.{d}" for d in DIMS}                                                           # K1 (G-02): the transmit side is out of the rule too (0.22 m now; B2x: 2 m)
    for k in now:
        a, b = now[k], off[k]
        if a.scale == LAB:
            assert a.to_json() == b.to_json(), k                                             # lab-class: EXACT JSON, unchanged
            continue
        fa, fb = L.to_flat(a), L.to_flat(b)
        assert {p for p in set(fa) | set(fb) if fa.get(p) != fb.get(p)} == rx3 | tx3, k
        assert all(fa[p] == 0.22 for p in rx3 | tx3) and all(fb[p] == 2.0 for p in rx3 | tx3), k   # gated: 0.22 m (the field default); B2x: 2 m
        assert a.tx.pattern == b.tx.pattern == "none", k                                     # inactive on both sides
        assert a.rx.pattern == b.rx.pattern == "none" and a.rx.aperture_size_m is None, k


def test_hashes_validation_engine_configuration_and_indicators_of_pattern_none_states_are_bit_identical(rx_side_on, monkeypatch):
    now, off = _now(), rx_side_on()
    for k in now:
        a, b = now[k], off[k]
        assert L.block_hashes(a) == L.block_hashes(b), k
        assert S.config_hash(a) == S.config_hash(b), k
        va, vb = L.validate(a), L.validate(b)
        assert [(f.id, f.block, f.status, str(f.parameter), f.controls) for f in va.findings] == [(f.id, f.block, f.status, str(f.parameter), f.controls) for f in vb.findings], k
        for blk in ("B4", "B5"):                                                              # every validity predicate of scopes 4 / 5, rows and messages included
            assert [(r.pid, r.status, r.rows, r.message) for r in TB.evaluate_validity(blk, a)] == [(r.pid, r.status, r.rows, r.message) for r in TB.evaluate_validity(blk, b)], (k, blk)
    monkeypatch.setattr(L, "engine_view", lambda s: s)                                        # the RAW builders see the raw aperture values (not true by construction)
    assert L.engine_view(now["default " + SCALED]) is now["default " + SCALED]
    for k in now:
        a, b = now[k], off[k]
        assert T.flat(C.build_scenario(a, "B9")) == T.flat(C.build_scenario(b, "B9")), k
        assert T.flat(C.rx_pattern(a)) == T.flat(C.rx_pattern(b)), k


@pytest.mark.parametrize("name", ["ref_sawtooth_iq_single_scaled_noif", "edusim_scaled_sawtooth_single_target"])
def test_a_full_explicit_run_of_a_pattern_none_scaled_state_is_bit_identical(name, rx_side_on):
    a, b = _now()[name], rx_side_on()[name]
    assert a != b                                                                             # non-vacuous: the inactive receive apertures differ (0.22 m vs 2 m)
    ra, rb = C.run_chain(a, "B9", explicit=True), C.run_chain(b, "B9", explicit=True)
    for blk in L.BLOCKS:
        x, y = rb.blocks[blk], ra.blocks[blk]
        assert x.status == y.status and x.state_hash == y.state_hash, blk
        assert set(x.arrays) == set(y.arrays) and all(np.array_equal(x.arrays[k], y.arrays[k], equal_nan=True) for k in x.arrays), blk
        assert {k: (repr(d.value), d.status) for k, d in x.derived.items()} == {k: (repr(d.value), d.status) for k, d in y.derived.items()}, blk
    assert any(ra.status(b_) == "EVALUATED" for b_ in L.BLOCKS)


def test_the_lab_class_pattern_none_indicator_is_the_pre_b2x_closed_form_with_the_declared_size():
    """Independent of the previous comparison: on every lab-class state (pattern 'none' on both sides) V5-FARFIELD is the engine indicator with d = rx.aperture_size_m exactly as
    before B2x, or NOT_EVALUATED when no size is declared."""
    n = 0
    for st in (L.default_state(LAB),) + tuple(L.preset_state(x) for x in LAB_PRESETS):
        assert st.rx.pattern == st.tx.pattern == "none"
        res = _far("B5", st)
        if st.rx.aperture_size_m is None:
            assert res.status == "NOT_EVALUATED", st.name
            continue
        if not res.applicable:                                                                # e.g. no enabled target: nothing to judge
            continue
        _assert_rx_rows_match_the_engine_indicator(res, st, st.rx.aperture_size_m)
        n += 1
    assert n >= 1
