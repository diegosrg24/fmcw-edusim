"""B1a (campaign C, 2026-11-30): I1-RV-02, the default aperture of the SCALED educational scene. SYNTHETIC; every value is an EXAMPLE (no measured antenna).

Before B1a the default scaled scene held the inactive transmit aperture 0.22 m (the lab-class example) while its pattern wavelength is c / f0 = 1000 m/s / 1 kHz = 1 m: choosing a
transmit pattern in scope 2's essential group was REFUSED by name (antenna_pattern: an aperture below MIN_APERTURE_WAVELENGTHS = 1 wavelength). RULE (lab_core.scaled_aperture_defaults_m):
d_s = ceil(d_lab / lambda_lab) * lambda_s, at least ceil(MIN_APERTURE_WAVELENGTHS) * lambda_s: the lab-class aperture in wavelengths rounded UP to a whole number of scaled
wavelengths (0.22 m / 0.1396 m = 1.58 -> 2 -> 2 m). B1a applied it to the TRANSMIT side of the default scene only; B2p extended it to the 27 scaled presets (B1b-OPEN-1, AUD-01)
and B2x to the RECEIVE side (B1a-REV-02 closed once lab_text_b's far-field indicators saw the receive pattern); B2x FIX PASS 3 (B2x-REV-01, MAJOR)
GATED the receive side again (lab_core.SCALED_APERTURE_SIDES == ("tx",): lab_chain gives the engine no receive size for a pattern, so scopes 7-9 would show unmasked near-field
results; B1a-REV-02 re-opened until the owner patch). The pins were replaced line by line (build_lab/B2x/IMPLEMENTATION_NOTES.md sections 4 and 11). The lab-class default and the lab-class presets are
unchanged; while the pattern is 'none' the field is inactive: hashes, engine configuration and results are bit-identical (EXACT comparisons, no tolerance).
Oracles: closed form with exact rationals (fractions.Fraction of the decimal inputs), direct antenna_pattern calls, the AUDIT's flattened engine configuration, array equality.
K1 (researcher decision G-02, 2026-12-01): the rule is WITHDRAWN from the transmit side as well (lab_core.SCALED_APERTURE_SIDES == ()): the scaled default and every scaled preset
hold the historical 0.22 m again. A TX pattern chosen there is REFUSED by name (L-PATTERN-APERTURE); B1a's 2 m, typed, is legal as an aperture but REFUSED by name for the near
field (L-PATTERN-FARFIELD: the scaled targets near 1 m lie inside the far-field distance of >= 10 m). The rule function is kept (unused) and rehearsed by monkeypatch. Pins replaced
line by line in build_lab/K1/IMPLEMENTATION_NOTES.md.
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

DIMS = ("pattern_width_m", "pattern_height_m", "pattern_diameter_m")
SCALED = "scaled_educational"
LAB = "lab_class_example"
TX_2M = {f"tx.{d}": 2.0 for d in DIMS}                                                  # B1a's scaled TX value (2 scaled wavelengths), typed since K1


def _old_scaled() -> L.LabState:
    """The default scaled scene as it was before B1a: the same state with the lab-class aperture 0.22 m (the field default) on the transmit AND (B2x) the receive side."""
    st = L.default_state(SCALED)
    return dataclasses.replace(st, tx=dataclasses.replace(st.tx, **{d: 0.22 for d in DIMS}), rx=dataclasses.replace(st.rx, **{d: 0.22 for d in DIMS}))


def test_the_rule_is_the_closed_form_whole_number_of_scaled_wavelengths():
    lab, sc = L.default_state(LAB), L.preset_state("ref_sawtooth_iq_single_scaled_noif")
    lam_lab = Fraction(lab.propagation.c_mps) / Fraction(lab.generator.f0_hz)          # EXACT rationals of the stored binary values
    lam_s = Fraction(sc.propagation.c_mps) / Fraction(sc.generator.f0_hz)
    n = math.ceil(Fraction("0.22") / lam_lab)                                           # the lab-class EXAMPLE aperture, the decimal the field declares
    assert n == 2 and lam_s == 1                                                        # 1.576 wavelengths -> 2; lambda_s = 1000 / 1000 = 1 m
    rule = L.scaled_aperture_defaults_m()
    assert rule == {d: float(n * lam_s) for d in DIMS} == {d: 2.0 for d in DIMS}
    for v in rule.values():
        k = Fraction(v) / lam_s
        assert k.denominator == 1 and k >= AP.MIN_APERTURE_WAVELENGTHS                # a WHOLE number of scaled wavelengths, valid for the engine


def test_k1_the_default_scaled_scene_carries_the_rule_on_no_side():
    st = L.default_state(SCALED)
    assert L.SCALED_APERTURE_SIDES == ()                                                # K1 (G-02): the transmit side out too (B2x fix pass 3 had ("tx",))
    assert {d: getattr(st.tx, d) for d in DIMS} == {d: 0.22 for d in DIMS}               # K1: the historical TX default (B1a had the rule's 2 m)
    assert {d: getattr(st.rx, d) for d in DIMS} == {d: 0.22 for d in DIMS}               # gated: the field default (below one scaled wavelength: an RX pattern is refused by name)
    assert L.scaled_aperture_defaults_m("tx") == L.scaled_aperture_defaults_m("rx") == {d: 2.0 for d in DIMS}   # the rule's values exist, they are not applied
    for blk in (st.tx, st.rx):
        assert blk.pattern == "none" and all(not blk.is_active(d) for d in DIMS)        # inactive in the default scene


def test_the_scaled_default_differs_from_its_reference_preset_only_in_documented_inactive_fields():
    st, ref = L.default_state(SCALED), L.preset_state("ref_sawtooth_iq_single_scaled_noif")
    fa, fb = L.to_flat(st), L.to_flat(ref)
    moved = {k for k in set(fa) | set(fb) if fa.get(k) != fb.get(k)}
    assert moved == {"name", "if_chain.lpf_fc_hz", "if_chain.output_tolerance_v"}, moved     # both hold the same apertures (K1: 0.22 m; B2p: the rule's 2 m)
    assert set(L.inactive_leftovers(st)) == moved - {"name"}                                 # K1: no aperture leftover any more (the apertures ARE the declared default 0.22 m)
    assert set(L.inactive_leftovers(ref)) == set()


def test_the_lab_class_default_and_every_preset_hold_their_documented_aperture():
    lab = L.default_state(LAB)
    assert lab == dataclasses.replace(L.preset_state("ref_sawtooth_iq_single_lab_noif"), name="default " + LAB)
    n_scaled = 0
    for name in L.preset_names():
        p = L.preset_state(name)
        e = 0.22                                                                         # lab-class unchanged; scaled: K1 restored the historical 0.22 m (B2p: 2 m)
        n_scaled += p.scale == SCALED
        assert {d: (getattr(p.tx, d), getattr(p.rx, d)) for d in DIMS} == {d: (e, 0.22) for d in DIMS}, name     # RX: 0.22 m (fix pass 3 gate)
    assert n_scaled == 27


def _clear_caches():
    for f in (L._preset_cached, L._default_cached, L._default_base, L._canonical_chain):
        f.cache_clear()


def test_k1_the_shipped_build_is_the_rule_switched_off_and_the_b1a_rehearsal_moves_only_scaled_tx_apertures(monkeypatch):
    """Oracle: K1 ships the rule switched OFF (SCALED_APERTURE_SIDES == ()): every preset and both defaults hold 0.22 m in all six aperture fields. Rehearsal of the retained
    B1a / B2p transmit rule (monkeypatch ("tx",)): every LAB-CLASS preset and the lab-class default stay identical (EXACT JSON); exactly the 27 scaled presets and the scaled
    default scene change, the default only in the three TX aperture sizes (2 m), the receive side never."""
    names = L.preset_names()
    now = {n: L.preset_state(n).to_json() for n in names}
    now_def = {s: L.default_state(s).to_json() for s in L.SCALES}
    apertures = {f"{s}.{d}" for s in ("tx", "rx") for d in DIMS}
    assert L.SCALED_APERTURE_SIDES == ()
    assert all(L.get_field(L.LabState.from_json(j), p) == 0.22 for j in list(now.values()) + list(now_def.values()) for p in apertures)
    try:
        monkeypatch.setattr(L, "SCALED_APERTURE_SIDES", ("tx",))
        _clear_caches()
        on = {n: L.preset_state(n).to_json() for n in names}
        on_def = {s: L.default_state(s) for s in L.SCALES}
    finally:
        monkeypatch.undo()
        _clear_caches()
    scaled = [n for n in names if L.preset_state(n).scale == SCALED]
    assert len(scaled) == 27 and [n for n in names if now[n] != on[n]] == scaled             # the rehearsed rule moves exactly the scaled presets
    assert now_def[LAB] == on_def[LAB].to_json()
    fa, fb = L.to_flat(L.LabState.from_json(now_def[SCALED])), L.to_flat(on_def[SCALED])
    assert {k for k in set(fa) | set(fb) if fa.get(k) != fb.get(k)} == {f"tx.{d}" for d in DIMS}
    assert all(fb[f"tx.{d}"] == 2.0 and fb[f"rx.{d}"] == 0.22 for d in DIMS)


def test_while_the_pattern_is_none_hashes_engine_configuration_and_results_are_bit_identical():
    # K1: the shipped default IS the pre-B1a state (0.22 m); the comparison is kept non-vacuous against B1a's 2 m state, written explicitly (an inactive field either way)
    new, old = L.set_fields(L.default_state(SCALED), TX_2M), _old_scaled()
    assert L.default_state(SCALED) == old and new.tx.pattern_width_m == 2.0
    assert L.block_hashes(new) == L.block_hashes(old)
    assert T.engine_config(new) == T.engine_config(old)                                 # flattened build_scenario(B9): EXACT
    r_new, r_old = C.run_chain(new, "B9", explicit=True), C.run_chain(old, "B9", explicit=True)
    for b in L.BLOCKS:
        a, c = r_old.blocks[b], r_new.blocks[b]
        assert a.status == c.status, b
        assert set(a.arrays) == set(c.arrays) and all(np.array_equal(a.arrays[k], c.arrays[k], equal_nan=True) for k in a.arrays), b
        assert {k: (repr(d.value), d.status) for k, d in a.derived.items()} == {k: (repr(d.value), d.status) for k, d in c.derived.items()}, b
    assert r_new.status("B9") == "EVALUATED"                                            # non-vacuous: the chain really ran


@pytest.mark.parametrize("pattern, dims", [("rectangular_aperture", ("pattern_width_m", "pattern_height_m")), ("circular_aperture", ("pattern_diameter_m",))])
def test_k1_a_transmit_pattern_chosen_in_the_default_scaled_scene_is_refused_by_name(pattern, dims):
    """K1 (G-02; replaces 'is accepted'): the default 0.22 m (= the pre-B1a default) is REFUSED by name for its aperture (L-PATTERN-APERTURE only, as before B1a). B1a's 2 m, typed,
    is legal as an aperture (the lab's engine object is the direct engine call, EXACT) but REFUSED by name for the near field (L-PATTERN-FARFIELD), so B2 is not evaluated."""
    st = L.set_field(L.default_state(SCALED), "tx.pattern", pattern)
    refused = [f for f in L.validate(st).findings if f.status == "REFUSED"]
    assert refused and all(f.id == "L-PATTERN-APERTURE" for f in refused)
    assert any(f"tx.{d}" in f.controls for f in refused for d in dims), [(f.parameter, f.controls) for f in refused]
    assert st == L.set_field(_old_scaled(), "tx.pattern", pattern)                                                    # the pre-B1a state itself
    typed = L.set_field(L.set_fields(L.default_state(SCALED), TX_2M), "tx.pattern", pattern)
    assert [f.id for f in L.validate(typed).findings if f.status == "REFUSED"] == ["L-PATTERN-FARFIELD"]
    lam = L.pattern_wavelength_m(typed)
    direct = (AP.RectangularAperturePattern(2.0, 2.0, lam) if pattern == "rectangular_aperture" else AP.CircularAperturePattern(2.0, lam))
    u = AP.direction_from_angles(math.radians(20.0), math.radians(-5.0))
    assert float(C.placed_antenna(typed, "tx").pattern_factor(u)) == float(AP.PlacedAntenna(direct).pattern_factor(u))  # the lab's engine object = the direct engine call (EXACT)
    assert float(AP.PlacedAntenna(direct).pattern_factor(u)) < 1.0                                                     # off the boresight: a real angular factor
    run = C.run_chain(typed, "B4")
    assert run.status("B1") == "EVALUATED" and run.status("B2") == "REFUSED" and all(run.status(b) != "EVALUATED" for b in ("B3", "B4"))


@pytest.mark.parametrize("pattern", ["rectangular_aperture", "circular_aperture"])
def test_k1_the_default_lies_below_the_scope2_slider_rail_and_the_b1a_value_on_it(pattern):
    """K1 (G-02): the restored 0.22 m lies BELOW the scope-2 rail (1 ... 12 wavelengths: the legal apertures; it is refused by name); B1a's 2 m, typed, lies on it."""
    st = L.set_field(L.default_state(SCALED), "tx.pattern", pattern)
    typed = L.set_field(L.set_fields(L.default_state(SCALED), TX_2M), "tx.pattern", pattern)
    for state, on in ((st, False), (typed, True)):
        specs = {s.path: s for s in A.controls("scope2_tx", state)}
        for d in DIMS:
            s = specs[f"tx.{d}"]
            assert s.widget == "slider" and (s.slider[0] <= getattr(state.tx, d) / s.scale <= s.slider[1]) == on, (d, s.slider, getattr(state.tx, d))


def test_k1_the_scaled_presets_hold_the_historical_aperture_below_one_wavelength_on_both_sides():
    """AUD-01 (closed by B2p, RE-OPENED by K1 / G-02, documented): the SCALED PRESETS hold the historical 0.22 m (< 1 scaled wavelength) on the TX side again, as on the RX side
    (B2x fix pass 3 gate), so a pattern chosen on either side is refused by name."""
    scaled = [n for n in L.preset_names() if L.preset_state(n).scale == SCALED]
    assert len(scaled) == 27
    for n in scaled:
        p = L.preset_state(n)
        assert p.tx.pattern_width_m == 0.22 < L.pattern_wavelength_m(p), n
        assert p.rx.pattern_width_m == 0.22 < L.pattern_wavelength_m(p), n
