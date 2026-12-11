"""B2x fix pass 1 (B2x-REV-01, campaign C, 2026-11-30). SYNTHETIC; every value is an EXAMPLE. No formal acceptance claim.

Finding: with a receive pattern larger than the size the lab gives the B5 engine port (a scaled state with an RX pattern: the engine is given no receive size - since fix pass 3
only with a learner-typed aperture >= 1 wavelength, the default path being gated; a lab-class 1 m pattern with 0.22 m declared), the scope-5 derived table shows the ENGINE indicator out_of_domain_any = False (EVALUATED) while V5-FARFIELD in the same panel
says VIOLATED. The cause is the lab_chain B5 mapping (ReceiveAntennaConfig.aperture_size_m = rx.aperture_size_m only), which is NOT a B2x file: the verified patch is
build_lab/B2x/proposed_lab_chain_b5.py (owner decision, DECISIONS_PENDING). B2x's correction in its own file: every receive row of V4/V5-FARFIELD whose size d is not the
size the engine port is given STATES it (row note, shown in the validity panel), and the note retires by itself once the mapping passes the pattern's size (the size is asked
of lab_chain.build_receive_antenna, never re-derived in lab_text_b).

Oracles (independent of lab_text_b): the ENGINE's own record of the size it was given, `stage4.port.declared_sizes['rx_aperture_size_m']` of an explicit lab_chain B5 run,
and the engine indicator `out_of_domain_any` of the same run; for the retirement test a receive antenna built here directly with receiver.ReceiveAntennaConfig and the
antenna_pattern objects' aperture_size_m (the engine's receive_config convention). Everything EXACT (strings and booleans; sizes are copied floats, no arithmetic).
H2 (2026-11-30, G-03): the owner patch is shipped (G1, commit 874e16a). `test_a_receive_row_judging_...` now runs against the PRE-G1 mapping rebuilt in this file
(`_pre_g1_mapping`; historical evidence of the defect and of the note mechanism; every assertion unchanged) and the SHIPPED mapping is pinned positively
(`test_h2_the_shipped_mapping_...`). Line-by-line: build_lab/B2x/IMPLEMENTATION_NOTES.md (H2 section).
"""
from __future__ import annotations

import pytest

from fmcwsim import antenna_pattern as AP
from fmcwsim import lab_chain as C
from fmcwsim import lab_core as L
from fmcwsim import lab_text_b as TB
from fmcwsim import receiver as RX

MARK = "the engine indicator out_of_domain_any of the scope-5 derived quantities is given"
SCALED_REF, LAB_REF = "ref_sawtooth_iq_single_scaled_noif", "ref_sawtooth_iq_single_lab_noif"


def _far(block, st):
    return {r.pid: r for r in TB.evaluate_validity(block, st)}[f"V{block[1]}-FARFIELD"]


def _b5(st):
    out = C.run_chain(st, "B5", explicit=True).blocks["B5"]
    assert out.status == "EVALUATED", (st.name, out.status)
    return out


def _given_text(d_engine):
    return "no receive aperture size (rx.aperture_size_m None)" if d_engine is None else f"d = {d_engine:.6g} m (rx.aperture_size_m)"


# Fix pass 3 (gate, lab_core.SCALED_APERTURE_SIDES == ("tx",)): a scaled state no longer holds 2 m in its inactive receive aperture, so the 2 m of the scaled cases is TYPED
# (the path that stays open until the owner patch); the configurations, and therefore every number below, are those of fix pass 1.
RX2_RECT, RX2_CIRC = {"rx.pattern_width_m": 2.0, "rx.pattern_height_m": 2.0}, {"rx.pattern_diameter_m": 2.0}
# K1 (researcher decision G-02, 2026-12-01): the fifth case of fix pass 1 ('scaled-rx-and-tx': the scaled reference with a 2 m RX pattern AND a TX rectangular pattern at the
# B2p 2 m) no longer reaches B5: the scaled TX default is 0.22 m again (B2 REFUSED, L-PATTERN-APERTURE) and the B2p 2 m TX aperture, typed, puts the target in its near field
# (B2 REFUSED, L-PATTERN-FARFIELD). Both are refused upstream, so no B5 run (and no receive-row note) can exist for it; the case moved to
# test_k1_the_scaled_rx_and_tx_case_is_refused_in_b2_before_b5 (below). The four other cases are unchanged.
CONTRA = [(SCALED_REF, {"rx.pattern": "rectangular_aperture", **RX2_RECT}), (SCALED_REF, {"rx.pattern": "circular_aperture", **RX2_CIRC}),
          ("ref_triangle_real_multi_scaled_if", {"rx.pattern": "circular_aperture", **RX2_CIRC}),
          (LAB_REF, {"rx.pattern": "rectangular_aperture", "rx.pattern_width_m": 1.0})]
CONTRA_IDS = ["scaled-rect", "scaled-circ", "scaled-multi-circ", "lab-rect-1m"]
RX_AND_TX = (SCALED_REF, {"rx.pattern": "circular_aperture", **RX2_CIRC, "tx.pattern": "rectangular_aperture"})


@pytest.mark.parametrize("tx_typed", [{}, {"tx.pattern_width_m": 2.0, "tx.pattern_height_m": 2.0}], ids=["tx-default-0.22m", "tx-typed-2m"])
def test_k1_the_scaled_rx_and_tx_case_is_refused_in_b2_before_b5(tx_typed):
    """K1 (G-02): the former 'scaled-rx-and-tx' case. With the scaled TX default (0.22 m < 1 wavelength) B2 is REFUSED by L-PATTERN-APERTURE alone (the historical refusal);
    with the B2p 2 m typed, by L-PATTERN-FARFIELD alone (the target, <= 0.93 m, lies inside max(2 d^2 / lambda(f_hi), 10 lambda(f_hi)) ~ 40 m). Either way B3 ... B9 are not
    runnable and the explicit run evaluates nothing after B1, so no receive row of this state is backed by an engine run. The V5 receive rows are still VIOLATED (the indicator
    is shown regardless of the upstream refusal)."""
    preset, edits = RX_AND_TX
    st = L.set_fields(L.preset_state(preset), {**edits, **tx_typed})
    rep = L.validate(st)
    want = "L-PATTERN-FARFIELD" if tx_typed else "L-PATTERN-APERTURE"
    assert [f.id for f in rep.blocks["B2"].findings if f.status == "REFUSED"] == [want]
    assert all(not rep.blocks[b].runnable for b in L.BLOCKS[1:])
    run = C.run_chain(st, "B5", explicit=True)
    assert run.status("B1") == "EVALUATED" and run.status("B2") == "REFUSED" and all(run.status(b) != "EVALUATED" for b in ("B3", "B4", "B5"))
    assert _far("B5", st).status == "VIOLATED"


@pytest.mark.parametrize("preset,edits", CONTRA, ids=CONTRA_IDS)
def test_a_receive_row_judging_a_size_the_engine_is_not_given_says_so(preset, edits, monkeypatch):
    _pre_g1_mapping(monkeypatch)                                   # G1: the situation of the finding exists only with the pre-G1 mapping
    st =L.set_fields(L.preset_state(preset), edits)
    out = _b5(st)
    d_engine = out.objects["stage4"].port.declared_sizes["rx_aperture_size_m"]       # the ENGINE's record of what it was given
    ood = out.derived["out_of_domain_any"]
    v5, v4 = _far("B5", st), _far("B4", st)
    # the situation of the finding (non-vacuous): the engine indicator reads False while V5 is VIOLATED
    assert v5.status == "VIOLATED" and ood.value is False and ood.status == "EVALUATED", (v5.status, ood)
    for res in (v5, v4):
        rx_rows = [r for r in res.rows if r.subject.endswith("/rx")]
        assert len(rx_rows) == len(st.targets.enabled) > 0
        for r in rx_rows:
            assert f"{MARK} {_given_text(d_engine)}, not this d" in r.note, r.note
            assert r.note.startswith("d = ") and "a False there is not a far-field verdict" in r.note
        assert all(MARK not in r.note for r in res.rows if not r.subject.endswith("/rx"))      # the note is a receive-side statement only
    html = TB.validity_html(TB.evaluate_validity("B5", st))                                      # learner-visible: the panel's detail column shows the worst row's note
    assert "out_of_domain_any" in html and "not this d" in html


def test_no_note_when_the_engine_is_given_the_judged_size():
    # (a) every state the lab builds with pattern 'none': d is rx.aperture_size_m, the size the engine is given
    states = [L.default_state(s) for s in ("lab_class_example", "scaled_educational")] + [L.preset_state(n) for n in L.preset_names()]
    assert len(states) >= 58
    n_rows = 0
    for st in states:
        assert st.rx.pattern == "none"
        for b in ("B4", "B5"):
            for r in _far(b, st).rows:
                n_rows += 1
                assert MARK not in r.note and "out_of_domain_any" not in r.note, (st.name, r)
    assert n_rows > 0                                                                             # lab-class states declare 0.22 m: rows exist
    # (b) a selected pattern SMALLER than the declared size: d = declared = what the engine is given
    st = L.set_fields(L.preset_state(LAB_REF), {"rx.pattern": "rectangular_aperture", "rx.pattern_width_m": 0.3, "rx.pattern_height_m": 0.3, "rx.aperture_size_m": 0.5})
    assert _b5(st).objects["stage4"].port.declared_sizes["rx_aperture_size_m"] == 0.5
    rows = _far("B5", st).rows
    assert rows and all(r.note.startswith("d = 0.5 m") and MARK not in r.note for r in rows)
    # (c) the size DECLARED to the engine (pattern 'none', rx.aperture_size_m = 2 m on the scaled reference): engine and V5 agree, no note
    st = L.set_fields(L.preset_state(SCALED_REF), {"rx.aperture_size_m": 2.0})
    out = _b5(st)
    v5 = _far("B5", st)
    assert out.objects["stage4"].port.declared_sizes["rx_aperture_size_m"] == 2.0
    assert v5.status == "VIOLATED" and out.derived["out_of_domain_any"].value is True
    assert all(MARK not in r.note for r in v5.rows)


def _pre_g1_mapping(monkeypatch):
    """G1 (2026-11-30): the PRE-G1 lab_chain mapping (the B2x-REV-01 defect), rebuilt HERE: the engine is given rx.aperture_size_m only (never the RX pattern's size) and no
    TX size. Keeps this file pinning the defect it documents (and lab_text_b's note mechanism) after the owner correction (build_lab/G1/IMPLEMENTATION_NOTES.md)."""
    from fmcwsim import receiver as _RX

    def ant(state):
        r = L.engine_view(state).rx
        return _RX.ReceiveAntennaConfig(10.0 ** (r.gain_dbi / 10.0), r.f_ref_hz, r.law, aperture_size_m=r.aperture_size_m)
    monkeypatch.setattr(C, "build_receive_antenna", ant)
    monkeypatch.setattr(C, "_tx_aperture_kw", lambda state: {})


@pytest.mark.parametrize("preset,edits", CONTRA, ids=CONTRA_IDS)
def test_h2_the_shipped_mapping_gives_the_engine_the_judged_size_and_its_flag_is_the_verdict(preset, edits):
    """H2 (G-03, positive pin of the SHIPPED G1 mapping; no monkeypatch): on every configuration of the finding the engine now HOLDS the d the receive rows judge (its own
    record port.declared_sizes, compared with the row text), the engine indicator out_of_domain_any is True exactly when V4 / V5-FARFIELD is VIOLATED, and no row carries the
    engine-size note any more. EXACT (copied floats, booleans, strings)."""
    st = L.set_fields(L.preset_state(preset), edits)
    out = _b5(st)
    d_engine = out.objects["stage4"].port.declared_sizes["rx_aperture_size_m"]
    v5, v4 = _far("B5", st), _far("B4", st)
    assert d_engine is not None and out.derived["out_of_domain_any"].value is ("VIOLATED" in (v4.status, v5.status)) is True, (d_engine, v4.status, v5.status)
    for res in (v5, v4):
        rx_rows = [r for r in res.rows if r.subject.endswith("/rx")]
        assert len(rx_rows) == len(st.targets.enabled) > 0
        assert all(r.status == "VIOLATED" and r.note.startswith(f"d = {d_engine:.6g} m,") and MARK not in r.note for r in rx_rows), [r.note for r in rx_rows]
        assert all(MARK not in r.note for r in res.rows)


def _engine_convention_antenna(state):
    """The receive antenna with the engine's receive_config convention (aperture_size_m = the larger of the declared size and the pattern's aperture_size_m), built HERE."""
    st = L.engine_view(state)
    r = st.rx
    lam = L.pattern_wavelength_m(st)
    pat = {"rectangular_aperture": lambda: AP.RectangularAperturePattern(r.pattern_width_m, r.pattern_height_m, lam),
           "circular_aperture": lambda: AP.CircularAperturePattern(r.pattern_diameter_m, lam)}.get(r.pattern)
    d = r.aperture_size_m
    if pat is not None:
        dp = pat().aperture_size_m
        d = dp if d is None else max(d, dp)
    return RX.ReceiveAntennaConfig(10.0 ** (r.gain_dbi / 10.0), r.f_ref_hz, r.law, aperture_size_m=d)


@pytest.mark.parametrize("preset,edits", CONTRA, ids=CONTRA_IDS)
def test_the_note_retires_once_the_engine_is_given_the_pattern_size(monkeypatch, preset, edits):
    """The owner's proposed mapping (build_lab/B2x/proposed_lab_chain_b5.py), simulated: the note disappears and the engine indicator then agrees with V5 (True / VIOLATED)."""
    st = L.set_fields(L.preset_state(preset), edits)
    monkeypatch.setattr(C, "build_receive_antenna", _engine_convention_antenna)
    out = _b5(st)
    v5 = _far("B5", st)
    d_engine = out.objects["stage4"].port.declared_sizes["rx_aperture_size_m"]
    assert d_engine is not None and f"d = {d_engine:.6g} m," in v5.rows[0].note             # the engine now holds the judged d
    assert v5.status == "VIOLATED" and out.derived["out_of_domain_any"].value is True
    assert all(MARK not in r.note for b in ("B4", "B5") for r in _far(b, st).rows)


def test_a_refused_receive_antenna_adds_no_note_and_other_errors_are_not_hidden(monkeypatch):
    st = L.set_fields(L.preset_state(SCALED_REF), {"rx.pattern": "circular_aperture", **RX2_CIRC})

    def refuse(_state):
        raise L.LabRefusal("rx.gain_dbi", "refused (test)")
    monkeypatch.setattr(C, "build_receive_antenna", refuse)
    v5 = _far("B5", st)
    assert v5.status == "VIOLATED" and v5.rows and all(MARK not in r.note for r in v5.rows)   # no B5 run: nothing to compare with, the verdict is unchanged

    def broken(_state):
        raise RuntimeError("not a refusal")
    monkeypatch.setattr(C, "build_receive_antenna", broken)
    with pytest.raises(RuntimeError, match="not a refusal"):
        _far("B5", st)
