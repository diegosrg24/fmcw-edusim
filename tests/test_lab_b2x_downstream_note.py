"""B2x fix pass 2 (B2x-REV-01, downstream impact; campaign C, 2026-11-30). SYNTHETIC; every value is an EXAMPLE. No formal acceptance claim.

Finding (fix pass 1 review): the lab gives the B5 engine port no receive size for a scaled RX pattern (lab_chain.build_receive_antenna passes only rx.aperture_size_m; owner
patch build_lab/B2x/proposed_lab_chain_b5.py, not applied). The engine masks the IF samples it judges out of domain with that same size, so the scope 7-9 results (B7 masked
samples and beat estimate, B8 codes, B9 displacement) of a near-field RX-pattern state are NOT masked, while the SAME physical aperture declared as rx.aperture_size_m masks
them (B9 REFUSED). Fix pass 1's note named only the scope-5 indicator. B2x's correction in its own file: a receive row that is VIOLATED while the engine is given another size
now also states the downstream consequence; an OK row (not masked either way) does not.

Oracles (independent of lab_text_b): the lab_chain explicit runs of the SAME physical configuration with the 2 m receive aperture DECLARED (pattern 'none',
rx.aperture_size_m = 2 m) -- the path through which the engine receives the size --, the engine's own record `stage4.port.declared_sizes`, and, for the owner mapping, a receive
antenna built HERE with receiver.ReceiveAntennaConfig / antenna_pattern (the engine's receive_config convention). Everything EXACT (statuses, integer counts, strings).
These tests PIN the open split on purpose (non-vacuous); once the owner applies the lab_chain patch, `test_today_...` must be replaced by `test_with_the_owner_mapping_...`
(documented in build_lab/B2x/IMPLEMENTATION_NOTES.md section 10).
H2 (2026-11-30, G-03): the owner patch is shipped (G1, commit 874e16a). The two tests that pinned the split now run against the PRE-G1 mapping rebuilt in this file
(`_pre_g1_mapping`: historical evidence of the defect and of lab_text_b's note mechanism; every assertion unchanged), and the SHIPPED mapping is pinned positively
(`test_the_shipped_mapping_...`, `test_h2_the_shipped_engine_flag_...`). Line-by-line: build_lab/B2x/IMPLEMENTATION_NOTES.md (H2 section) and build_lab/H2/IMPLEMENTATION_NOTES.md.
"""
from __future__ import annotations

import pytest

from fmcwsim import antenna_pattern as AP
from fmcwsim import lab_chain as C
from fmcwsim import lab_core as L
from fmcwsim import lab_text_b as TB
from fmcwsim import receiver as RX

IF_PRESET = "ref_triangle_real_multi_scaled_if"            # a 0.2 Hz-family reference scenario with the IF chain: scopes 7-9 run on it
MARK = "the engine indicator out_of_domain_any of the scope-5 derived quantities is given"
DOWN = "the engine also masks the IF record of scopes 7-9"
# Fix pass 3 (gate, lab_core.SCALED_APERTURE_SIDES == ("tx",)): the scaled state no longer holds 2 m in its inactive receive aperture (an RX pattern chosen there alone is
# REFUSED by name: tests/test_lab_b2x_gate.py), so the 2 m is TYPED - the path that stays open until the owner patch; the configuration is that of fix pass 2.
PATTERN_2M = {"rx.pattern": "circular_aperture", "rx.pattern_diameter_m": 2.0}   # the 2 m receive aperture as a pattern, engine given no size
DECLARED_2M = {"rx.aperture_size_m": 2.0}                  # the same 2 m aperture through the field the engine receives


def _rx_rows(block, st):
    res = {r.pid: r for r in TB.evaluate_validity(block, st)}[f"V{block[1]}-FARFIELD"]
    return res, [r for r in res.rows if r.subject.endswith("/rx")]


def _run(st):
    run = C.run_chain(st, "B9", explicit=True)
    b5, b7, b9 = run.blocks["B5"], run.blocks["B7"], run.blocks["B9"]
    assert b5.status == "EVALUATED" and b7.status == "EVALUATED", (b5.status, b7.status)
    return {"declared": b5.objects["stage4"].port.declared_sizes["rx_aperture_size_m"], "ood": b5.derived["out_of_domain_any"].value,
            "n_masked": b7.derived["n_masked"].value, "n": int(b7.arrays["masked"].size), "beat": "beat_estimate_hz" in b7.derived, "b9": b9.status}


@pytest.fixture(scope="module")
def runs():
    pat = L.set_fields(L.preset_state(IF_PRESET), PATTERN_2M)
    dec = L.set_fields(L.preset_state(IF_PRESET), DECLARED_2M)
    assert pat.rx.pattern_diameter_m == 2.0 and dec.rx.pattern == "none"                    # the same physical 2 m receive aperture, two fields
    return pat, dec, _run(pat), _run(dec)


def test_with_the_pre_g1_mapping_the_pattern_path_leaves_scopes_7_to_9_unmasked_and_the_rows_say_so(runs, monkeypatch):
    pat, dec, _rp, rd = runs
    _pre_g1_mapping(monkeypatch)                                   # G1: the defect, reproduced with the pre-G1 mapping (the shipped one closes it)
    rp = _run(pat)
    # the oracle path (size DECLARED): the engine holds 2 m, judges the near field, masks the whole IF record, B7 has no beat estimate, B9 is REFUSED
    assert rd["declared"] == 2.0 and rd["ood"] is True and rd["n_masked"] == rd["n"] > 0 and not rd["beat"] and rd["b9"] == "REFUSED"
    # the pattern path (open split): engine given no size, record not masked for the near field, B7 beat estimate and B9 EVALUATED
    assert rp["declared"] is None and rp["ood"] is False and rp["n_masked"] < rd["n_masked"] and rp["beat"] and rp["b9"] == "EVALUATED"
    # the V4 / V5 receive rows of the pattern path state BOTH the scope-5 indicator and the downstream consequence on every VIOLATED row
    for block in ("B4", "B5"):
        res, rows = _rx_rows(block, pat)
        assert res.status == "VIOLATED" and len(rows) == len(pat.targets.enabled) > 1
        for r in rows:
            assert r.status == "VIOLATED" and MARK in r.note and DOWN in r.note and "B9 displacement" in r.note, r.note
            assert r.note.index(MARK) < r.note.index(DOWN)
        assert all(DOWN not in r.note for r in res.rows if not r.subject.endswith("/rx"))
        html = TB.validity_html(TB.evaluate_validity(block, pat))
        assert "scopes 7-9" in html and "outside the model" in html                      # learner-visible in the validity panel
    # the declared path: the engine judges the same d, nothing to warn about
    for block in ("B4", "B5"):
        res, rows = _rx_rows(block, dec)
        assert res.status == "VIOLATED" and rows and all(MARK not in r.note and DOWN not in r.note for r in rows)


def test_an_ok_receive_row_with_a_differing_engine_size_carries_no_downstream_clause(monkeypatch):
    """Lab-class reference, 0.25 m RX pattern over the declared 0.22 m: the row judges d = 0.25 m (OK: the 10-wavelength floor dominates), the engine is given 0.22 m. The
    oracle: the same 0.25 m DECLARED to the engine does not mark the target out of domain either, so there is no downstream difference to state."""
    _pre_g1_mapping(monkeypatch)                                   # G1: the differing engine size exists only with the pre-G1 mapping
    lab = "ref_sawtooth_iq_single_lab_noif"
    st = L.set_fields(L.preset_state(lab), {"rx.pattern": "rectangular_aperture", "rx.pattern_width_m": 0.25, "rx.pattern_height_m": 0.25})
    ref = L.set_fields(L.preset_state(lab), {"rx.aperture_size_m": 0.25})
    b5 = C.run_chain(st, "B5", explicit=True).blocks["B5"]
    b5_ref = C.run_chain(ref, "B5", explicit=True).blocks["B5"]
    assert b5.objects["stage4"].port.declared_sizes["rx_aperture_size_m"] == 0.22 and b5_ref.objects["stage4"].port.declared_sizes["rx_aperture_size_m"] == 0.25
    assert b5.derived["out_of_domain_any"].value is False and b5_ref.derived["out_of_domain_any"].value is False
    for block in ("B4", "B5"):
        res, rows = _rx_rows(block, st)
        assert rows and all(r.status == "OK" and r.note.startswith("d = 0.25 m") and MARK in r.note and DOWN not in r.note for r in rows), [r.note for r in rows]


def _pre_g1_mapping(monkeypatch):
    """G1 (2026-11-30): the PRE-G1 lab_chain mapping (the B2x-REV-01 defect), rebuilt HERE: the engine is given rx.aperture_size_m only (never the RX pattern's size) and no
    TX size. Keeps this file pinning the defect it documents (and lab_text_b's note mechanism) after the owner correction (build_lab/G1/IMPLEMENTATION_NOTES.md)."""
    from fmcwsim import receiver as _RX

    def ant(state):
        r = L.engine_view(state).rx
        return _RX.ReceiveAntennaConfig(10.0 ** (r.gain_dbi / 10.0), r.f_ref_hz, r.law, aperture_size_m=r.aperture_size_m)
    monkeypatch.setattr(C, "build_receive_antenna", ant)
    monkeypatch.setattr(C, "_tx_aperture_kw", lambda state: {})


def test_the_shipped_mapping_equals_the_declared_path_downstream_and_no_note_remains(runs):
    """G1 (owner correction applied): the pattern path now reproduces the declared-size oracle in scopes 5, 7 and 9 and no row note remains."""
    pat, _dec, rp, rd = runs
    assert rp == rd and rd["declared"] == 2.0 and rd["b9"] == "REFUSED", (rp, rd)
    for block in ("B4", "B5"):
        _res, rows = _rx_rows(block, pat)
        assert rows and all(MARK not in r.note and DOWN not in r.note for r in rows)


def test_h2_the_shipped_engine_flag_is_exactly_the_v4_v5_verdict_on_both_paths(runs):
    """H2 (G-03, positive pin of the SHIPPED G1 mapping; no monkeypatch): on the pattern path AND on the declared path, the B5 engine indicator out_of_domain_any is True
    exactly when the V4 / V5-FARFIELD rows judge VIOLATED, every receive row is VIOLATED (one per enabled target) and the engine holds the very d the rows judge (2 m).
    Oracle independent of lab_text_b: the engine's own record (port.declared_sizes) and indicator of an explicit lab_chain run (EXACT booleans / copied floats)."""
    pat, dec, rp, rd = runs
    for st, r in ((pat, rp), (dec, rd)):
        verdicts = {b: _rx_rows(b, st)[0].status for b in ("B4", "B5")}
        assert r["ood"] is ("VIOLATED" in verdicts.values()) is True, (r, verdicts)
        assert r["declared"] == 2.0
        for b in ("B4", "B5"):
            _res, rows = _rx_rows(b, st)
            assert len(rows) == len(st.targets.enabled) > 1 and all(x.status == "VIOLATED" and x.note.startswith("d = 2 m") for x in rows), [x.note for x in rows]
    # the lab-class OK case of the test above, shipped mapping: the engine is now GIVEN the judged 0.25 m, indicator False, rows OK, no engine-size note
    lab = "ref_sawtooth_iq_single_lab_noif"
    st = L.set_fields(L.preset_state(lab), {"rx.pattern": "rectangular_aperture", "rx.pattern_width_m": 0.25, "rx.pattern_height_m": 0.25})
    b5 = C.run_chain(st, "B5", explicit=True).blocks["B5"]
    assert b5.objects["stage4"].port.declared_sizes["rx_aperture_size_m"] == 0.25 and b5.derived["out_of_domain_any"].value is False
    for block in ("B4", "B5"):
        res, rows = _rx_rows(block, st)
        assert res.status != "VIOLATED" and rows and all(r.status == "OK" and r.note.startswith("d = 0.25 m") and MARK not in r.note for r in rows), [r.note for r in rows]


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


def test_with_the_owner_mapping_both_paths_agree_downstream_and_the_note_retires(runs, monkeypatch):
    """The owner's proposed lab_chain mapping, simulated: the pattern path then reproduces the declared-size oracle in scopes 5, 7 and 9 and no row note remains."""
    pat, _dec, _rp, rd = runs
    monkeypatch.setattr(C, "build_receive_antenna", _engine_convention_antenna)
    rp = _run(pat)
    assert rp == rd, (rp, rd)
    for block in ("B4", "B5"):
        _res, rows = _rx_rows(block, pat)
        assert rows and all(MARK not in r.note and DOWN not in r.note for r in rows)
