"""B2p (campaign C, 2026-11-30): B1b-OPEN-1 / B1a-REV-02, the scale-aware INACTIVE aperture of every scaled-educational state. SYNTHETIC; every value is an EXAMPLE (no measured antenna).

Before B2p the 27 scaled presets (24 ref_*_scaled_*, 3 edusim_*) held the inactive TX and RX aperture 0.22 m (the lab-class example) while their pattern wavelength is
c / f0 = 1000 m/s / 1 kHz = 1 m, and the scaled DEFAULT scene held it on the RX side: choosing a pattern there was REFUSED by name (antenna_pattern.MIN_APERTURE_WAVELENGTHS = 1,
project convention) and the scope-2 aperture slider needed the widening fallback. B2p applies B1a's rule (lab_core.scaled_aperture_defaults_m: d_s = ceil(d_lab / lambda_lab) *
lambda_s, at least ceil(MIN_APERTURE_WAVELENGTHS) * lambda_s) to every scaled state the lab builds, ONLY on a side whose pattern is 'none' (the aperture fields are then inactive).
Lab-class presets are untouched.

FIX PASS 2 (B2p-REV-01, MAJOR): the rule covers the TRANSMIT side only (lab_core.SCALED_APERTURE_SIDES == ("tx",)). The far-field indicators of scopes 4 / 5 (lab_text_b, not
owned by B2p) do not see a receive PATTERN's aperture, so the receive side of the rule would make an unflagged near-field configuration the lab's default path. An RX pattern on a
scaled state is therefore REFUSED by name again (B1a-REV-02 OPEN). The receive-side machinery stays tested with the side re-enabled by monkeypatch ('rehearsal' tests), and
test_b2p_rev_01_guard_... fails if the receive side is re-enabled while the indicator is still blind.

B2x (2026-11-30): lab_text_b._aperture_sizes now takes the receive-side size as max(rx.aperture_size_m, largest dimension of the selected receive pattern) (the patch of
build_lab/B2p/proposed_text_b.py), so the receive side is RE-ENABLED (SCALED_APERTURE_SIDES == ("tx", "rx")): an RX pattern on every scaled state is ACCEPTED and V4/V5-FARFIELD
are EVALUATED (VIOLATED: the 2 m aperture's far field starts at about 40 m). The tests that pinned the transmit-only fallback were replaced by the assertions of the verified
behaviour (line-by-line table in build_lab/B2x/IMPLEMENTATION_NOTES.md); the former 'rehearsal' tests now run on the real rule; the strict xfail of the residual path was removed.

B2x FIX PASS 3 (B2x-REV-01, MAJOR): the receive side is GATED again (SCALED_APERTURE_SIDES == ("tx",)). lab_chain (not a B2x file) gives the B5 engine port no receive size
for a pattern, so the accepted scaled RX-pattern state showed scope 7-9 results as EVALUATED that the engine masks / refuses when the same 2 m is declared. An RX pattern chosen
on a scaled state the lab builds is REFUSED by name again (B1a-REV-02 re-opened, explicit gap) until the owner applies build_lab/B2x/proposed_lab_chain_b5.py; the lab_text_b
indicator of B2x is kept and tested on the learner-typed 2 m path (the residual tests below). Line-by-line table: build_lab/B2x/IMPLEMENTATION_NOTES.md section 11.

K1 (researcher decision G-02, 2026-12-01): the TRANSMIT side is taken out of the rule as well (SCALED_APERTURE_SIDES == ()): every scaled state the lab builds holds the
historical 0.22 m on both sides again (= the pre-B2p presets; the scaled default = the pre-B1a default). A TX pattern chosen there is REFUSED by name (L-PATTERN-APERTURE, the
historical record); a TX aperture of >= 1 scaled wavelength (the B2p 2 m, typed) is legal as an aperture but REFUSED by name in B2 (L-PATTERN-FARFIELD) because every scaled
target lies in its near field. The rule's code is kept (unused) and is still exercised here by monkeypatching the TX side back in ('rehearsal'). The pins were replaced line by
line (build_lab/K1/IMPLEMENTATION_NOTES.md, section 'Pins').

Oracles (independent of the rule's code): exact rationals (fractions.Fraction) of the stored c and f0; the PRE-B2p state written explicitly (the six aperture fields at 0.22 m, the
field default; the default scene's TX side at B1a's 2 m) and, separately, the same build with the rule switched OFF (SCALED_APERTURE_SIDES = ()); direct antenna_pattern calls;
AUDIT's `flat` of the RAW lab_chain builders (lab_core.engine_view patched to the identity, so the equality is not true by construction); full explicit chain runs compared with
array_equal; the closed-form far-field distance. Every comparison is EXACT (no tolerance) except the rail check (B1b's 4 eps relative tolerance, DERIVED there) and the far-field
limit (16 eps relative, DERIVED below).
"""
from __future__ import annotations

import dataclasses
import math
from fractions import Fraction

import numpy as np
import pytest

import test_lab_audit_controls as T
from fmcwsim import antenna_pattern as AP
from fmcwsim import lab_chain as C
from fmcwsim import lab_compute_a as A
from fmcwsim import lab_core as L
from fmcwsim import lab_text_b as TB
from fmcwsim import lab_ui as U
from fmcwsim import receiver as RX

DIMS = ("pattern_width_m", "pattern_height_m", "pattern_diameter_m")
SIDES = ("tx", "rx")
RULE = ()                                                                                   # K1 (G-02): no side (B2x fix pass 3 had ("tx",); B2x both sides)
B2P_RULE = ("tx",)                                                                          # the B2p / B2x-fix-pass-3 rule, rehearsed by monkeypatch (retained machinery)
TX_2M = {f"tx.{d}": 2.0 for d in DIMS}                                                      # the B2p value, typed by a learner (2 scaled wavelengths)
SCALED, LAB = "scaled_educational", "lab_class_example"
PATHS6 = frozenset(f"{s}.{d}" for s in SIDES for d in DIMS)
TX3 = frozenset(f"tx.{d}" for d in DIMS)
RX3 = frozenset(f"rx.{d}" for d in DIMS)
PATTERN_DIMS = {"rectangular_aperture": ("pattern_width_m", "pattern_height_m"), "circular_aperture": ("pattern_diameter_m",)}
EPS = np.finfo(float).eps
RX_STATES = ["default", "ref_sawtooth_iq_single_scaled_noif", "ref_triangle_iq_multi_scaled_if", "edusim_scaled_sawtooth_single_target"]

SCALED_PRESETS = tuple(n for n in L.preset_names() if L.preset_state(n).scale == SCALED)
LAB_PRESETS = tuple(n for n in L.preset_names() if L.preset_state(n).scale == LAB)


def old_state(st: L.LabState) -> L.LabState:
    """The state as it was BEFORE B2p, written explicitly: a scaled preset held 0.22 m (the field default) on both sides; the scaled default scene held B1a's 2 m on the TX side and
    0.22 m on the RX side; a lab-class state is unchanged."""
    if st.scale != SCALED:
        return st
    old_tx = 2.0 if st.name == L.default_state(SCALED).name else 0.22
    return dataclasses.replace(st, tx=dataclasses.replace(st.tx, **{d: old_tx for d in DIMS}), rx=dataclasses.replace(st.rx, **{d: 0.22 for d in DIMS}))


def scaled_states():
    return (L.default_state(SCALED),) + tuple(L.preset_state(n) for n in SCALED_PRESETS)


def _named(name):
    return L.default_state(SCALED) if name == "default" else L.preset_state(name)


def moved_fields(a: L.LabState, b: L.LabState) -> set:
    fa, fb = L.to_flat(a), L.to_flat(b)
    return {k for k in set(fa) | set(fb) if fa.get(k) != fb.get(k)}


def _clear_caches():
    for f in (L._preset_cached, L._default_cached, L._default_base, L._canonical_chain):
        f.cache_clear()


# ====================================================================================================== inventory and the rule
def test_the_preset_inventory_is_27_scaled_and_29_lab_class_and_no_scaled_preset_has_an_active_pattern():
    """The task's inventory (24 ref_*_scaled_* + 3 edusim_*) and the REPORT the task asks for: a scaled preset with an ACTIVE pattern would keep its aperture; today there is none."""
    assert len(SCALED_PRESETS) == 27 and len(LAB_PRESETS) == 29
    assert sum(n.startswith("ref_") and "_scaled_" in n for n in SCALED_PRESETS) == 24 and sum(n.startswith("edusim_") for n in SCALED_PRESETS) == 3
    active = [(n, s) for n in SCALED_PRESETS for s in SIDES if getattr(L._preset_source(n), s).pattern != "none"]
    assert active == []                                                                     # reported in build_lab/B2p/IMPLEMENTATION_NOTES.md: no active pattern to keep


def test_the_rule_is_the_closed_form_whole_number_of_wavelengths_and_k1_applies_it_to_no_side():
    lab = L.default_state(LAB)
    lam_lab = Fraction(lab.propagation.c_mps) / Fraction(lab.generator.f0_hz)              # EXACT rationals of the stored binary values
    assert L.SCALED_APERTURE_SIDES == RULE == ()                                            # K1 (G-02): both sides hold the historical 0.22 m (refused by name below 1 wavelength)
    for st in scaled_states():
        lam_s = Fraction(st.propagation.c_mps) / Fraction(st.generator.f0_hz)
        assert lam_s == 1, st.name                                                         # every scaled state: 1000 m/s / 1 kHz
        n = max(math.ceil(Fraction("0.22") / lam_lab), math.ceil(AP.MIN_APERTURE_WAVELENGTHS))     # the lab-class EXAMPLE 0.22 m = 1.58 wavelengths -> 2
        assert n == 2
        for side in SIDES:
            blk = getattr(st, side)
            if side not in RULE:                                                           # gated: the field default 0.22 m, below one scaled wavelength (refused by name)
                assert {d: getattr(blk, d) for d in DIMS} == {d: 0.22 for d in DIMS}, (st.name, side)
                assert all(Fraction(getattr(blk, d)) / lam_s < AP.MIN_APERTURE_WAVELENGTHS for d in DIMS), (st.name, side)
                continue
            assert {d: getattr(blk, d) for d in DIMS} == {d: float(n * lam_s) for d in DIMS} == L.scaled_aperture_defaults_m(side, float(lam_s)), (st.name, side)
            for d in DIMS:
                k = Fraction(getattr(blk, d)) / lam_s
                assert k.denominator == 1 and k >= AP.MIN_APERTURE_WAVELENGTHS            # a WHOLE number of scaled wavelengths, valid for the engine
    assert L.scaled_aperture_defaults_m() == L.scaled_aperture_defaults_m("tx") == L.scaled_aperture_defaults_m("rx") == {d: 2.0 for d in DIMS}
    with pytest.raises(L.LabRefusal) as ei:
        L.scaled_aperture_defaults_m("lo")
    assert ei.value.parameter == "side"


def test_every_scaled_state_is_the_pre_b2p_state_except_the_b1a_tx_aperture_of_the_default():
    for st in scaled_states():
        for side in SIDES:
            blk = getattr(st, side)
            assert blk.pattern == "none" and all(not blk.is_active(d) for d in DIMS), (st.name, side)
        old = old_state(st)
        expect = TX3 if st.name == L.default_state(SCALED).name else set()                 # K1: a preset IS its pre-B2p state; the default lost B1a's 2 m TX (0.22 m again)
        assert moved_fields(st, old) == expect, st.name
        assert st.rx.aperture_size_m == old.rx.aperture_size_m                            # the far-field size of ReceiveAntennaConfig (an ACTIVE field) is not an aperture of the rule
        assert L.LabState.from_json(st.to_json()) == st


def test_the_lab_class_presets_and_default_are_the_source_presets_unchanged():
    for n in LAB_PRESETS:
        p = L.preset_state(n)
        assert p == L._preset_source(n), n
        assert {d: (getattr(p.tx, d), getattr(p.rx, d)) for d in DIMS} == {d: (0.22, 0.22) for d in DIMS}, n
    assert L.default_state(LAB) == dataclasses.replace(L.preset_state("ref_sawtooth_iq_single_lab_noif"), name="default " + LAB)


def test_k1_the_rule_is_switched_off_and_the_b2p_rehearsal_moves_exactly_the_tx_apertures(monkeypatch):
    """K1 (G-02). Oracle 2: the current build IS the build with SCALED_APERTURE_SIDES = () (the switch is off): every preset and both defaults hold 0.22 m on all six
    aperture fields. Rehearsal of the retained machinery: with the B2p transmit rule switched back on (monkeypatch ("tx",)) every lab-class state is identical (EXACT JSON) and
    every scaled preset and the scaled default differ in exactly the three TRANSMIT aperture fields, at the rule's 2 m (= the B2p state, oracle 1 for the presets)."""
    now = {n: L.preset_state(n) for n in L.preset_names()}
    now_def = {s: L.default_state(s) for s in L.SCALES}
    for n in L.preset_names():
        assert all(L.get_field(now[n], p) == 0.22 for p in PATHS6), n
    assert all(L.get_field(now_def[s], p) == 0.22 for s in L.SCALES for p in PATHS6)
    try:
        monkeypatch.setattr(L, "SCALED_APERTURE_SIDES", B2P_RULE)
        _clear_caches()
        on = {n: L.preset_state(n) for n in L.preset_names()}
        on_def = {s: L.default_state(s) for s in L.SCALES}
    finally:
        monkeypatch.undo()
        _clear_caches()
    assert L.SCALED_APERTURE_SIDES == () and L.preset_state(SCALED_PRESETS[0]).tx.pattern_width_m == 0.22        # the rehearsal left the switch as it found it
    assert [n for n in LAB_PRESETS if now[n].to_json() != on[n].to_json()] == []
    assert now_def[LAB].to_json() == on_def[LAB].to_json()
    for n in SCALED_PRESETS:
        assert moved_fields(now[n], on[n]) == TX3, n
        assert now[n] == old_state(on[n]), n                                                # oracle 1 (explicit pre-B2p) == the current build
        assert all(L.get_field(on[n], p) == 2.0 for p in TX3) and all(L.get_field(on[n], p) == 0.22 for p in RX3)
    assert moved_fields(now_def[SCALED], on_def[SCALED]) == TX3
    assert all(L.get_field(on_def[SCALED], p) == 2.0 for p in TX3)


# ====================================================================================================== bit identity: the fields are inactive
@pytest.mark.parametrize("i", range(28), ids=lambda i: (("default",) + SCALED_PRESETS)[i])
def test_hashes_validation_and_raw_engine_configuration_are_bit_identical_before_and_after(i, monkeypatch):
    new = scaled_states()[i]
    old = old_state(new)
    assert L.block_hashes(new) == L.block_hashes(old)
    assert all(L.block_hash(new, b) == L.block_hash(old, b) for b in L.BLOCKS)
    vn, vo = L.validate(new), L.validate(old)
    assert [(f.id, f.block, f.status, str(f.parameter), f.controls) for f in vn.findings] == [(f.id, f.block, f.status, str(f.parameter), f.controls) for f in vo.findings]
    # the RAW builders (engine_view patched to the identity: the aperture value really reaches them) hand the engine the same configuration, EXACT (AUDIT's flat)
    monkeypatch.setattr(L, "engine_view", lambda s: s)
    assert L.engine_view(new) is new                                                       # lab_chain looks engine_view up at call time (B1a): the builders now see the raw state
    raw_new, raw_old = T.flat(C.build_scenario(new, "B9")), T.flat(C.build_scenario(old, "B9"))
    assert raw_new == raw_old
    for b in ("tx_pattern", "rx_pattern"):
        assert T.flat(getattr(C, b)(new)) == T.flat(getattr(C, b)(old))                    # pattern 'none': the same (unit) pattern object on either side


def test_the_engine_view_patch_is_effective():
    """Non-vacuity of the raw comparison above: without the patch, engine_view resets the inactive apertures to the declared default, so the builders would see 0.22 m anyway."""
    # K1: the current scaled presets hold the declared default 0.22 m themselves, so the B2p (2 m) state is written explicitly to keep the check non-vacuous
    st = L.set_fields(L.preset_state(SCALED_PRESETS[0]), TX_2M)
    ev = L.engine_view(st)
    assert ev is not st and all(L.get_field(ev, p) == 0.22 for p in PATHS6)
    assert set(L.inactive_leftovers(st)) - set(L.inactive_leftovers(L.preset_state(SCALED_PRESETS[0]))) == TX3   # the three inactive 2 m TX fields differ from the declared default
    assert not set(L.inactive_leftovers(L.preset_state(SCALED_PRESETS[0]))) & PATHS6                            # K1: the preset itself has no aperture leftover


@pytest.mark.parametrize("name", ["ref_sawtooth_iq_single_scaled_if", "ref_triangle_real_multi_scaled_noif", "ref_sfcw_iq_multi_scaled_if", "edusim_cw_stationary_target",
                                  "edusim_two_targets_near_far_vs_cutoff"])
def test_a_full_explicit_run_is_bit_identical_before_and_after(name):
    new = L.preset_state(name)
    old = old_state(new)
    r_new, r_old = C.run_chain(new, "B9", explicit=True), C.run_chain(old, "B9", explicit=True)
    for b in L.BLOCKS:
        a, c = r_old.blocks[b], r_new.blocks[b]
        assert a.status == c.status and a.state_hash == c.state_hash, b
        assert set(a.arrays) == set(c.arrays) and all(np.array_equal(a.arrays[k], c.arrays[k], equal_nan=True) for k in a.arrays), b
        assert {k: (repr(d.value), d.status) for k, d in a.derived.items()} == {k: (repr(d.value), d.status) for k, d in c.derived.items()}, b
    assert any(r_new.status(b) == "EVALUATED" for b in L.BLOCKS)                           # non-vacuous: the chain really ran


# ====================================================================================================== a TX or RX pattern is accepted (B2x: the RX side too)
def _aperture_refusals(st, side):
    return [f for f in L.validate(st).findings if f.status == "REFUSED" and (f.id == "L-PATTERN-APERTURE" or any(c.startswith(f"{side}.pattern_") for c in f.controls))]


def _assert_refused_by_name(st, side, pattern):
    ref = _aperture_refusals(st, side)
    assert ref and all(f.id == "L-PATTERN-APERTURE" for f in ref), (st.name, side, [(f.id, f.parameter) for f in ref])
    assert any(f"{side}.{d}" in f.controls for f in ref for d in PATTERN_DIMS[pattern]), [(f.parameter, f.controls) for f in ref]


@pytest.mark.parametrize("pattern", sorted(PATTERN_DIMS))
def test_k1_a_transmit_pattern_chosen_on_every_scaled_state_is_refused_by_name(pattern):
    """K1 (G-02; replaces B2p's 'no longer refused for its aperture'): on every scaled state the lab builds a TX pattern is REFUSED by name for its 0.22 m aperture
    (L-PATTERN-APERTURE only, the historical behaviour, no far-field finding added). With the B2p 2 m typed the aperture is legal (no L-PATTERN-APERTURE, the lab's engine object is
    the direct antenna_pattern call, EXACT) but the configuration is REFUSED by name in B2 for the near field (L-PATTERN-FARFIELD)."""
    u = AP.direction_from_angles(math.radians(20.0), math.radians(-5.0))
    for st in scaled_states():
        new = L.set_field(st, "tx.pattern", pattern)
        _assert_refused_by_name(new, "tx", pattern)
        assert L.PATTERN_FARFIELD_ID not in L.validate(new).ids(), (st.name, pattern)
        typed = L.set_field(L.set_fields(st, TX_2M), "tx.pattern", pattern)
        assert not [f for f in L.validate(typed).findings if f.id == "L-PATTERN-APERTURE"], (st.name, pattern)
        assert [f.id for f in L.validate(typed).blocks["B2"].findings if f.status == "REFUSED"] == [L.PATTERN_FARFIELD_ID], (st.name, pattern)
        lam = L.pattern_wavelength_m(typed)
        direct = AP.RectangularAperturePattern(2.0, 2.0, lam) if pattern == "rectangular_aperture" else AP.CircularAperturePattern(2.0, lam)
        built = C.tx_pattern(typed)
        assert float(built.power_pattern(u)) == float(direct.power_pattern(u)) < 1.0      # the lab's engine object = the direct engine call (EXACT), a real angular factor
        # the pre-B2p preset (= the current one) was REFUSED by name for this aperture
        if st.name != L.default_state(SCALED).name:
            _assert_refused_by_name(L.set_field(old_state(st), "tx.pattern", pattern), "tx", pattern)


_RX_USER_2M = {f"rx.{d}": 2.0 for d in DIMS}                                                # a learner-typed receive aperture of 2 scaled wavelengths (the path left open)


@pytest.mark.parametrize("pattern", sorted(PATTERN_DIMS))
def test_a_receive_pattern_chosen_on_every_scaled_state_is_refused_by_name_gate_of_fix_pass_3(pattern):
    """B2x fix pass 3 (B2x-REV-01; replaces B2x's 'no longer refused' test): on every scaled state the lab builds an RX pattern is REFUSED by name for its aperture (0.22 m < one
    scaled wavelength), so no near-field receive configuration is computed by default. Non-vacuous contrast: with the 2 m aperture TYPED the same choice is accepted and the lab's
    engine object is the direct antenna_pattern call (EXACT) - the path that stays open until the owner patch, flagged by V4/V5-FARFIELD (residual tests below)."""
    u = AP.direction_from_angles(math.radians(20.0), math.radians(-5.0))
    for st in scaled_states():
        _assert_refused_by_name(L.set_field(st, "rx.pattern", pattern), "rx", pattern)
        typed = L.set_field(L.set_fields(st, _RX_USER_2M), "rx.pattern", pattern)
        assert _aperture_refusals(typed, "rx") == [], (st.name, pattern)
        lam = L.pattern_wavelength_m(typed)
        direct = AP.RectangularAperturePattern(2.0, 2.0, lam) if pattern == "rectangular_aperture" else AP.CircularAperturePattern(2.0, lam)
        assert float(C.rx_pattern(typed).power_pattern(u)) == float(direct.power_pattern(u)) < 1.0


@pytest.mark.parametrize("name", RX_STATES)
def test_a_receive_pattern_on_scaled_states_does_not_run_past_b3_unless_its_aperture_is_typed(name):
    """B2x fix pass 3 (replaces B2x's 'runs through B5'): with an RX pattern chosen on the lab's own scaled state the explicit run (as the Run button) evaluates B1 ... B3, REFUSES
    B4 (the receive pattern enters the echo geometry) and evaluates nothing after it. Non-vacuous contrast: with the 2 m aperture typed, B1 ... B5 are EVALUATED (computed, NOT
    inside the model's validity: flagged VIOLATED by V4/V5-FARFIELD)."""
    new = L.set_field(_named(name), "rx.pattern", "rectangular_aperture")
    _assert_refused_by_name(new, "rx", "rectangular_aperture")
    run = C.run_chain(new, "B5", explicit=True)                                             # explicit: as the Run button (some scaled presets' B3 cost class needs it)
    assert all(run.status(b) == "EVALUATED" for b in ("B1", "B2", "B3")) and run.status("B4") == "REFUSED" and run.status("B5") != "EVALUATED", \
        {b: run.status(b) for b in L.BLOCKS[:5]}
    typed = L.set_field(L.set_fields(_named(name), _RX_USER_2M), "rx.pattern", "rectangular_aperture")
    run = C.run_chain(typed, "B5", explicit=True)
    assert all(run.status(b) == "EVALUATED" for b in ("B1", "B2", "B3", "B4", "B5")), {b: run.status(b) for b in L.BLOCKS[:5]}


@pytest.mark.parametrize("pattern", sorted(PATTERN_DIMS))
def test_the_scaled_tx_apertures_and_the_scope2_rail(pattern):
    """B1b-OPEN-1 (K1 consequence, G-02): on every scaled state with a TX pattern chosen, the declared scope-2 slider rail stays 1 ... 12 wavelengths (the legal apertures). The
    historical 0.22 m lies BELOW it (it is refused by name), so the REAL widget lab_ui builds widens its minimum to show the authoritative value (never clamps it) and keeps the
    declared maximum; the B2p 2 m lies on the declared rail without widening (the widget's rail is exactly the declared one)."""
    n = 0
    for st in scaled_states():
        for vals, on_rail in (({}, False), (TX_2M, True)):
            new = L.set_field(L.set_fields(st, vals) if vals else st, "tx.pattern", pattern)
            specs = {s.path: s for s in A.controls(A.SCOPES[1], new)}
            for d in PATTERN_DIMS[pattern]:
                s = specs[f"tx.{d}"]
                v = getattr(new.tx, d)
                lo, hi = float(s.slider[0]), float(s.slider[1])
                lam = L.pattern_wavelength_m(new)
                assert s.widget == "slider" and math.isclose(lo * s.scale, lam, rel_tol=2e-6) and math.isclose(hi * s.scale, 12.0 * lam, rel_tol=1e-12), (st.name, d, s.slider)
                tol = 4.0 * EPS * max(abs(v / s.scale), abs(lo), abs(hi), 1.0)
                assert (lo - tol <= v / s.scale <= hi + tol) == on_rail, (st.name, d, v, s.slider)
                w = U._make_widget(s, v)[0]
                try:
                    assert math.isclose(w.max, hi, rel_tol=1e-12) and math.isclose(w.value, v / s.scale, rel_tol=1e-12), (st.name, d, w.value, w.max)
                    assert math.isclose(w.min, lo if on_rail else v / s.scale, rel_tol=1e-12), (st.name, d, w.min)
                finally:
                    w.close()
                n += 1
    assert n == 2 * 28 * len(PATTERN_DIMS[pattern])


# ====================================================================================================== the rule itself: active sides kept, lab class untouched, idempotent
def test_the_rule_never_touches_an_active_pattern_side_nor_a_lab_class_state(monkeypatch):
    """B2x fix pass 3: the receive side is gated again (the B2x assertion 'the inactive receive side moves to 2 m' is back to 'nor the receive side'); an ACTIVE side is never
    changed. K1 (G-02): with the real switch (no side) the rule returns every state unchanged (the same object); the B2p transmit rule is REHEARSED below (monkeypatch)."""
    for st in (old_state(L.preset_state("ref_sawtooth_iq_single_scaled_noif")), L.set_fields(L.preset_state("ref_sawtooth_iq_single_scaled_noif"), TX_2M),
               L.default_state(SCALED), L.preset_state("ref_sawtooth_iq_single_lab_noif")):
        assert L._scaled_aperture_rule(st) is st, st.name                                   # K1: SCALED_APERTURE_SIDES == (): nothing to change
    base = old_state(L.preset_state("ref_sawtooth_iq_single_scaled_noif"))
    lab = old_state(L.preset_state("ref_sawtooth_iq_single_lab_noif"))
    monkeypatch.setattr(L, "SCALED_APERTURE_SIDES", B2P_RULE)                               # rehearsal of the retained machinery (no cached builder is called below)
    act = dataclasses.replace(base, tx=dataclasses.replace(base.tx, pattern="rectangular_aperture", pattern_width_m=3.5, pattern_height_m=0.22))
    out = L._scaled_aperture_rule(act)
    assert out is act and {d: getattr(out.rx, d) for d in DIMS} == {d: 0.22 for d in DIMS}       # ACTIVE TX kept, inactive RX NOT moved (gated): nothing to change
    act_rx = dataclasses.replace(base, rx=dataclasses.replace(base.rx, pattern="circular_aperture", pattern_diameter_m=0.22))
    out_rx = L._scaled_aperture_rule(act_rx)
    assert out_rx.rx == act_rx.rx and {d: getattr(out_rx.tx, d) for d in DIMS} == {d: 2.0 for d in DIMS}   # ACTIVE RX kept (even below one wavelength: a physical input)
    out_base = L._scaled_aperture_rule(base)
    assert {d: getattr(out_base.rx, d) for d in DIMS} == {d: 0.22 for d in DIMS} and {d: getattr(out_base.tx, d) for d in DIMS} == {d: 2.0 for d in DIMS}
    both = dataclasses.replace(act, rx=act_rx.rx)
    assert L._scaled_aperture_rule(both) is both                                            # both sides ACTIVE: nothing to change, the same object
    assert L._scaled_aperture_rule(lab) is lab
    done = L.set_fields(base, TX_2M)                                                        # K1: the B2p state is written explicitly (the preset holds 0.22 m now)
    assert L._scaled_aperture_rule(done) is done                                            # idempotent: a state that holds the rule is returned as is


@pytest.mark.parametrize("sides", [RULE, B2P_RULE], ids=["k1", "b2p-rehearsal"])
def test_the_rule_follows_the_wavelength_of_the_state_it_is_applied_to(sides, monkeypatch):
    """Scale-aware per state (lambda_s = pattern_wavelength_m(st)), not the reference preset's wavelength: a synthetic scaled state at f0 = 500 Hz (lambda_s = 1000 / 500 = 2 m
    EXACT) gets ceil(1.58) = 2 of ITS wavelengths = 4 m on the transmit side. Every present scaled preset has lambda_s = 1 m, so this case is synthetic. K1: with the real switch
    (no side) nothing moves; the B2p transmit rule is rehearsed by monkeypatch."""
    base = old_state(L.preset_state("ref_sawtooth_iq_single_scaled_noif"))
    monkeypatch.setattr(L, "SCALED_APERTURE_SIDES", sides)                                  # after the (cached) preset build: the cache never sees the rehearsal
    st = dataclasses.replace(base, generator=dataclasses.replace(base.generator, f0_hz=500.0))
    lam = Fraction(st.propagation.c_mps) / Fraction(st.generator.f0_hz)
    assert lam == 2
    out = L._scaled_aperture_rule(st)
    assert {(s, d): getattr(getattr(out, s), d) for s in SIDES for d in DIMS} == {(s, d): (float(2 * lam) if s in sides else 0.22) for s in SIDES for d in DIMS}


# B2x: the two former 'rehearsal' tests (receive side re-enabled by monkeypatch) are now covered on the REAL rule by
# test_the_rule_is_the_closed_form_whole_number_of_wavelengths_on_both_sides, test_every_scaled_state_carries_the_rule_only_in_its_inactive_aperture_fields,
# test_the_rule_never_touches_an_active_pattern_side_nor_a_lab_class_state, test_the_rule_follows_the_wavelength_of_the_state_it_is_applied_to (RULE == both sides: 4 m on
# both) and test_a_receive_pattern_runs_through_b5_on_scaled_states (every assertion of the rehearsal kept there).
# B2x fix pass 3: the receive side is gated again (RULE == ("tx",)); those tests now pin the gate (4 m on TX, 0.22 m on RX in the wavelength test), and the run of an RX
# pattern through B5 is pinned on the learner-typed 2 m path in test_a_receive_pattern_on_scaled_states_does_not_run_past_b3_unless_its_aperture_is_typed.


# ====================================================================================================== B2p-REV-01: far-field indicators of a pattern chosen on a scaled state
# On the scaled scene every target lies in the NEAR field of a 2 m aperture (R <= 1.6 m << 2 d^2 / lambda). These tests pin what the learner is told. Oracle: the closed form
# R_ff = max(2 d^2 / lambda(f_hi), N_LAMBDA lambda(f_hi)), f_hi = f_max (c + v_pk) / (c - v_pk) (receiver.N_LAMBDA = 10, the accepted engine's project convention), written here
# from the state's stored fields. Tolerance 16 eps relative (DERIVED: the same closed form evaluated twice, <= 7 roundings of <= eps / 2 each in either evaluation, so the two
# values differ by at most 7 eps; 16 eps leaves a factor 2 for a different operation order).
def _r_ff_closed_m(st: L.LabState, d: float) -> float:
    c = st.propagation.c_mps
    v = max(t.peak_speed_mps for t in st.targets.enabled)
    f_hi = st.generator.f_max_hz * (c + v) / (c - v)
    lam = c / f_hi
    return max(2.0 * d * d / lam, RX.N_LAMBDA * lam)


def _far_field(block: str, st: L.LabState):
    return {r.pid: r for r in TB.evaluate_validity(block, st)}[f"V{block[1]}-FARFIELD"]


def _assert_side_rows_violated(res, st, side, d):
    rows = [x for x in res.rows if x.subject.endswith(f"/{side}")]
    assert [x.subject for x in rows] == [f"{t.id}/{side}" for t in st.targets.enabled], (st.name, res.pid, res.status, res.message, res.rows)
    thr = _r_ff_closed_m(st, d)
    for x in rows:
        assert math.isclose(x.limit, thr, rel_tol=16 * EPS, abs_tol=0.0), (st.name, res.pid, x)
        assert x.value < x.limit and x.status == "VIOLATED", (st.name, res.pid, x)
    assert res.status == "VIOLATED", (st.name, res.pid)


def _rx_pattern_dim(st: L.LabState, pattern: str) -> float:
    return max(getattr(st.rx, d) for d in PATTERN_DIMS[pattern])


def test_b2p_rev_01_the_closed_form_oracle_on_the_reference_scaled_preset():
    """Non-vacuity of the oracle: on ref_sawtooth_iq_single_scaled_noif (sawtooth, f_max = f0 + B = 5 kHz, t1 oscillating 0.03 m at 2 Hz, c = 1000 m/s) the 2 m aperture's far-field
    distance is about 40 m while the target stays within 0.87 ... 0.93 m."""
    st = L.preset_state("ref_sawtooth_iq_single_scaled_noif")
    g, (t,) = st.generator, st.targets.enabled
    assert (g.kind, g.f0_hz, g.bandwidth_hz, st.propagation.c_mps, t.motion, t.range_m, t.osc_amplitude_m, t.osc_frequency_hz) == ("sawtooth", 1000.0, 4000.0, 1000.0, "oscillating", 0.9,
                                                                                                                                  0.03, 2.0)
    v = 2.0 * math.pi * 2.0 * 0.03
    f_hi = 5000.0 * (1000.0 + v) / (1000.0 - v)
    assert math.isclose(_r_ff_closed_m(st, 2.0), 2.0 * 4.0 * f_hi / 1000.0, rel_tol=16 * EPS)
    assert 40.0 < _r_ff_closed_m(st, 2.0) < 40.1 and t.range_m + t.osc_amplitude_m < 1.0


@pytest.mark.parametrize("pattern", sorted(PATTERN_DIMS))
def test_b2p_rev_01_a_transmit_pattern_on_every_scaled_state_is_flagged_near_field_in_scope_4(pattern):
    """The TX side: with a TX pattern chosen on any of the 28 scaled states, V4-FARFIELD has one VIOLATED row per enabled target for the 2 m transmit aperture (closed-form limit).
    K1 (G-02): the 2 m is typed (the scaled states hold 0.22 m again); the same near field now also REFUSES B2 by name (L-PATTERN-FARFIELD), the indicator and the refusal agree."""
    for st in scaled_states():
        new = L.set_field(L.set_fields(st, TX_2M), "tx.pattern", pattern)
        _assert_side_rows_violated(_far_field("B4", new), new, "tx", 2.0)
        assert L.validate(new).blocks["B2"].status == "REFUSED" and L.PATTERN_FARFIELD_ID in L.validate(new).ids(), (st.name, pattern)


@pytest.mark.parametrize("pattern", sorted(PATTERN_DIMS))
def test_b2p_rev_01_a_receive_pattern_on_the_lab_class_preset_is_evaluated_through_its_declared_size(pattern):
    """Lab-class contrast: rx.aperture_size_m = 0.22 m is declared there, so V5-FARFIELD is evaluated (row t1/rx, OK at 1.497 m >= the closed-form limit)."""
    st = L.set_field(L.preset_state("ref_sawtooth_iq_single_lab_noif"), "rx.pattern", pattern)
    assert st.rx.aperture_size_m == 0.22
    res = _far_field("B5", st)
    assert [x.subject for x in res.rows] == ["t1/rx"] and res.status == "OK"
    assert math.isclose(res.rows[0].limit, _r_ff_closed_m(st, 0.22), rel_tol=16 * EPS) and res.rows[0].value >= res.rows[0].limit


@pytest.mark.parametrize("pattern", sorted(PATTERN_DIMS))
def test_b2p_rev_01_guard_a_receive_pattern_on_the_labs_own_scaled_states_is_refused_or_flagged(pattern):
    """THE CONTRACT of B2p-REV-01 (fix pass 2), independent of which branch holds: on every scaled state the lab builds (default + 27 presets), choosing an RX pattern is EITHER
    refused by name for its aperture OR accepted with V4-FARFIELD and V5-FARFIELD VIOLATED for the receive aperture (closed-form limit, d = the larger of rx.aperture_size_m and
    the pattern's largest dimension). Never accepted with the indicator missing. Since B2x fix pass 3 (SCALED_APERTURE_SIDES == ("tx",), B2x-REV-01: the engine would not be
    given the pattern's size, so scopes 7-9 would show unmasked near-field results) every state takes the REFUSED branch (counted below, so the VIOLATED branch cannot silently
    take over while lab_chain is unpatched); the VIOLATED branch stays pinned on the learner-typed path (residual tests below)."""
    n_flagged = n_refused = 0
    for st in scaled_states():
        new = L.set_field(st, "rx.pattern", pattern)
        if _aperture_refusals(new, "rx"):
            _assert_refused_by_name(new, "rx", pattern)
            n_refused += 1
            continue
        d = max(new.rx.aperture_size_m or 0.0, _rx_pattern_dim(new, pattern))
        for block in ("B4", "B5"):
            _assert_side_rows_violated(_far_field(block, new), new, "rx", d)
        n_flagged += 1
    assert (n_refused, n_flagged) == (28, 0)                                                # fix pass 3: all 28 scaled states take the REFUSED branch (gate)


def test_b2p_rev_01_residual_a_user_entered_receive_aperture_of_one_wavelength_or_more_is_accepted():
    """The RESIDUAL path (pre-existing, not created by B2p): a learner who types a legal receive aperture (here 2 m) and then chooses an RX pattern is accepted on every scaled
    state; its far-field indication is pinned by the test below (closed by B2x)."""
    for st in scaled_states():
        for pattern in PATTERN_DIMS:
            new = L.set_field(L.set_fields(st, _RX_USER_2M), "rx.pattern", pattern)
            assert _aperture_refusals(new, "rx") == [], (st.name, pattern)


# B2x: the strict xfail (B2p-REV-01 residual OPEN) was removed - the test XPASSed once lab_text_b._aperture_sizes used max(rx.aperture_size_m, receive pattern dimension); its body is
# unchanged and now passes as an ordinary test (the name keeps its B2p node id for traceability; 'open' refers to the B2p finding, now CLOSED).
@pytest.mark.parametrize("pattern", sorted(PATTERN_DIMS))
def test_b2p_rev_01_open_a_user_entered_receive_aperture_on_every_scaled_state_is_flagged_near_field_in_scopes_4_and_5(pattern):
    """The RX side (expected behaviour): with a 2 m receive aperture typed by the learner and an RX pattern chosen on any scaled state, V4-FARFIELD and V5-FARFIELD have one
    VIOLATED row per enabled target for the receive aperture, d = the larger of the declared rx.aperture_size_m (None on every scaled state) and the pattern's largest dimension."""
    for st in scaled_states():
        new = L.set_field(L.set_fields(st, _RX_USER_2M), "rx.pattern", pattern)
        d = max(new.rx.aperture_size_m or 0.0, _rx_pattern_dim(new, pattern))
        assert d == 2.0
        for block in ("B4", "B5"):
            _assert_side_rows_violated(_far_field(block, new), new, "rx", d)
