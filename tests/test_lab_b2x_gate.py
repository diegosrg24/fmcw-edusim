"""B2x fix pass 3 (B2x-REV-01, MAJOR; campaign C, 2026-11-30): the scaled receive-aperture rule is GATED. SYNTHETIC; every value is an EXAMPLE. No formal acceptance claim.

Finding (review of fix pass 2): on a scaled state with the RX pattern B2x accepted (rule 2 m in the inactive receive aperture), lab_chain.build_receive_antenna gives the B5 engine
port only rx.aperture_size_m (None), never the pattern's size; the engine therefore neither flags out_of_domain_any nor masks the IF record, and scopes 7-9 (B7 beat estimate,
B8 codes, B9 displacement) showed EVALUATED results of a near-field configuration, while the SAME 2 m declared as rx.aperture_size_m masks 20000/20000 IF samples and REFUSES B9.
The scope 7-9 panels carry no near-field indication. The root cause (lab_chain.py) and the scope 7-9 texts are not B2x files.

Correction in a B2x file (fmcwsim/lab_core.SCALED_APERTURE_SIDES = ("tx",)): the receive side is taken out of the rule again, so the lab's own scaled states hold 0.22 m (the
field default, < 1 scaled wavelength) in the inactive receive aperture and choosing an RX pattern there is REFUSED by name (antenna_pattern minimum aperture, the engine's
PROJECT CONVENTION): B4 is REFUSED and nothing after it is evaluated, so no out-of-model result is shown as current. B1a-REV-02 is RE-OPENED (explicit gap) until the owner of
lab_chain.py applies build_lab/B2x/proposed_lab_chain_b5.py. Left open (documented, not B2x-created): a learner who TYPES a receive aperture >= 1 wavelength before choosing the
pattern (pinned with its scope 4/5 notes in tests/test_lab_b2x_downstream_note.py), and TX patterns (B2p; the engine is given no transmit size).

Oracles (independent of the code under test): the B2x build (receive side ON by monkeypatch) reproduces the finding's numbers on the same click (non-vacuity of the gate);
the explicit lab_chain runs' own statuses and derived keys; the refusal names the receive-pattern field. Everything EXACT (statuses, integer counts, key sets).
H2 (2026-11-30, G-03): the lab_chain owner patch is shipped (G1, commit 874e16a); the gate itself STAYS (B2x OPEN). `test_non_vacuity_...` now rebuilds the whole B2x build
(receive side ON and the PRE-G1 mapping, `_pre_g1_mapping`; every assertion unchanged) and `test_h2_the_gate_is_still_in_force_...` pins the gate and the shipped mapping.
"""
from __future__ import annotations

import pytest

from fmcwsim import lab_chain as C
from fmcwsim import lab_core as L

IF_PRESET = "ref_triangle_real_multi_scaled_if"            # the finding's state (a 0.2 Hz-family reference scenario with the IF chain: scopes 7-9 run on it)
SCALED = "scaled_educational"
PATTERN_DIM = {"rectangular_aperture": ("rx.pattern_width_m", "rx.pattern_height_m"), "circular_aperture": ("rx.pattern_diameter_m",)}
DOWNSTREAM = ("B5", "B6", "B7", "B8", "B9")


def _clear_caches():
    for f in (L._preset_cached, L._default_cached, L._default_base, L._canonical_chain):
        f.cache_clear()


def _scaled_states():
    return (L.default_state(SCALED),) + tuple(L.preset_state(n) for n in L.preset_names() if L.preset_state(n).scale == SCALED)


def _rx_refusals(st):
    return [f for f in L.validate(st).findings if f.status == "REFUSED" and any(c.startswith("rx.pattern") for c in f.controls)]


def test_the_receive_side_is_out_of_the_rule():
    assert L.SCALED_APERTURE_SIDES == ()                         # K1 (G-02, 2026-12-01): the transmit side is out too (was ("tx",)); the receive-side gate is unchanged
    st = L.preset_state(IF_PRESET)
    assert (st.tx.pattern_width_m, st.tx.pattern_height_m, st.tx.pattern_diameter_m) == (0.22, 0.22, 0.22)     # K1: the historical TX default (B2p had 2 m)
    assert (st.rx.pattern, st.rx.aperture_size_m) == ("none", None)
    assert (st.rx.pattern_width_m, st.rx.pattern_height_m, st.rx.pattern_diameter_m) == (0.22, 0.22, 0.22)
    assert 0.22 < L.pattern_wavelength_m(st) == 1.0                                          # below one scaled wavelength: the engine refuses such a pattern


@pytest.mark.parametrize("pattern", sorted(PATTERN_DIM))
def test_on_every_scaled_state_an_rx_pattern_is_refused_by_name(pattern):
    states = _scaled_states()
    assert len(states) == 28
    for st in states:
        ref = _rx_refusals(L.set_field(st, "rx.pattern", pattern))
        assert ref and all(f.id == "L-PATTERN-APERTURE" for f in ref), (st.name, [(f.id, f.parameter) for f in ref])
        assert any(p in f.controls for f in ref for p in PATTERN_DIM[pattern]), (st.name, [f.controls for f in ref])


@pytest.mark.parametrize("pattern", sorted(PATTERN_DIM))
def test_the_findings_click_now_evaluates_nothing_downstream_of_b3(pattern):
    """The finding's scenario (IF preset + one click on the RX pattern): B4 REFUSED by name; B5 ... B9 not EVALUATED and carry no derived quantity and no array (no B7 beat
    estimate, no B8 code, no B9 displacement), so scopes 7-9 show no result as current."""
    st = L.set_field(L.preset_state(IF_PRESET), "rx.pattern", pattern)
    run = C.run_chain(st, "B9", explicit=True)
    assert [run.status(b) for b in ("B1", "B2", "B3")] == ["EVALUATED"] * 3, {b: run.status(b) for b in L.BLOCKS}
    assert run.status("B4") == "REFUSED"
    for b in DOWNSTREAM:
        blk = run.blocks.get(b)
        assert run.status(b) != "EVALUATED", (b, run.status(b))
        assert blk is None or (not blk.derived and not blk.arrays), (b, sorted(blk.derived), sorted(blk.arrays))


def _pre_g1_mapping(monkeypatch):
    """G1 (2026-11-30): the PRE-G1 lab_chain mapping (the B2x-REV-01 defect), rebuilt HERE: the engine is given rx.aperture_size_m only (never the RX pattern's size) and no
    TX size. Keeps this file pinning the defect it documents (and lab_text_b's note mechanism) after the owner correction (build_lab/G1/IMPLEMENTATION_NOTES.md)."""
    from fmcwsim import receiver as _RX

    def ant(state):
        r = L.engine_view(state).rx
        return _RX.ReceiveAntennaConfig(10.0 ** (r.gain_dbi / 10.0), r.f_ref_hz, r.law, aperture_size_m=r.aperture_size_m)
    monkeypatch.setattr(C, "build_receive_antenna", ant)
    monkeypatch.setattr(C, "_tx_aperture_kw", lambda state: {})


def test_h2_the_gate_is_still_in_force_and_the_shipped_mapping_flags_the_findings_click(monkeypatch):
    """H2 (G-03, positive pin of the SHIPPED G1 mapping). (1) The gate is NOT lifted: SCALED_APERTURE_SIDES == ('tx',) and the finding's click is REFUSED by name.
    (2) With the receive side switched ON in this test only (the B2x build's rule; the shipped gate is untouched) and the SHIPPED lab_chain mapping, the same click is now
    handled exactly like the same 2 m DECLARED as rx.aperture_size_m: the engine holds 2 m, flags it, masks the whole IF record, B7 has no beat estimate, B9 is REFUSED.
    Oracle: the declared-size run (the path through which the engine has always received a receive size); EXACT statuses and integer counts.
    K1 (G-02): the shipped switch is () (transmit side out as well); the receive gate pinned here is unchanged."""
    assert L.SCALED_APERTURE_SIDES == ()
    assert _rx_refusals(L.set_field(L.preset_state(IF_PRESET), "rx.pattern", "circular_aperture"))
    monkeypatch.setattr(L, "SCALED_APERTURE_SIDES", ("tx", "rx"))
    _clear_caches()
    try:
        st = L.set_field(L.preset_state(IF_PRESET), "rx.pattern", "circular_aperture")
        assert st.rx.pattern_diameter_m == 2.0 and _rx_refusals(st) == []
        run = C.run_chain(st, "B9", explicit=True)
    finally:
        monkeypatch.undo()
        _clear_caches()
    assert L.SCALED_APERTURE_SIDES == ()                         # the test left the switch as it found it (K1: ())
    dec = C.run_chain(L.set_field(L.preset_state(IF_PRESET), "rx.aperture_size_m", 2.0), "B9", explicit=True)
    b5, b7, d7 = run.blocks["B5"], run.blocks["B7"], dec.blocks["B7"]
    assert b5.objects["stage4"].port.declared_sizes["rx_aperture_size_m"] == 2.0 and b5.derived["out_of_domain_any"].value is True
    assert b7.status == d7.status == "EVALUATED" and "beat_estimate_hz" not in b7.derived and "beat_estimate_hz" not in d7.derived
    assert b7.derived["n_masked"].value == int(b7.arrays["masked"].size) == d7.derived["n_masked"].value == int(d7.arrays["masked"].size) > 0
    assert run.status("B9") == dec.status("B9") == "REFUSED"


def test_non_vacuity_the_b2x_build_reproduces_the_finding_on_the_same_click(monkeypatch):
    """Oracle: with the receive side switched back ON (the B2x build before fix pass 3) the SAME click is accepted, the engine is given no receive size, out_of_domain_any is
    False and B7 / B9 are EVALUATED with a beat estimate - the out-of-model downstream result the gate removes. The same 2 m DECLARED as rx.aperture_size_m (pattern 'none')
    makes the engine mask the whole IF record and REFUSE B9."""
    monkeypatch.setattr(L, "SCALED_APERTURE_SIDES", ("tx", "rx"))
    _clear_caches()
    try:
        st = L.set_field(L.preset_state(IF_PRESET), "rx.pattern", "circular_aperture")
        assert st.rx.pattern_diameter_m == 2.0 and _rx_refusals(st) == []
        _pre_g1_mapping(monkeypatch)                               # G1: the B2x build = gate off AND the pre-G1 lab_chain mapping
        run = C.run_chain(st, "B9", explicit=True)
    finally:
        monkeypatch.undo()
        _clear_caches()
    b5, b7 = run.blocks["B5"], run.blocks["B7"]
    assert b5.objects["stage4"].port.declared_sizes["rx_aperture_size_m"] is None and b5.derived["out_of_domain_any"].value is False
    assert b7.status == "EVALUATED" and "beat_estimate_hz" in b7.derived and run.status("B9") == "EVALUATED"
    dec = C.run_chain(L.set_field(L.preset_state(IF_PRESET), "rx.aperture_size_m", 2.0), "B9", explicit=True)
    d7 = dec.blocks["B7"]
    assert d7.derived["n_masked"].value == int(d7.arrays["masked"].size) > b7.derived["n_masked"].value and "beat_estimate_hz" not in d7.derived
    assert dec.status("B9") == "REFUSED"
