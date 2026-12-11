"""G1 (campaign C, 2026-11-30; B2x-REV-01 root cause in fmcwsim/lab_chain.py) -- the far-field aperture size the lab hands the ENGINE. SYNTHETIC; values are EXAMPLES.

Rule (build_lab/G1/PHYSICS.md): the engine's far-field indicator R >= max(2 d^2 / lambda, N_LAMBDA lambda) takes d = the LARGEST declared aperture dimension of each side
(receiver.ReceiveAntennaConfig.aperture_size_m, receiver.port_quantities tx_aperture_size_m). Receive side: max(rx.aperture_size_m, selected RX pattern's aperture_size_m);
transmit side: the selected TX pattern's aperture_size_m (no other TX declaration exists); pattern 'none': exactly the pre-G1 values (rx.aperture_size_m, no TX size).
Both B5 (ext_mixer.build_stage4) and B6 (ext_mixer.ExtendedMixerConfig, whose Stage-4 flags become the IF-chain masks of B7-B9) receive the same sizes.

ORACLES (independent of lab_chain's mapping): antenna_pattern pattern objects built HERE (aperture_size_m), a receiver.ReceiveAntennaConfig built HERE and a DIRECT
ext_mixer.build_stage4 call, the closed form 2 d^2 / lambda and receiver.N_LAMBDA, and the SAME d DECLARED directly (pattern 'none', rx.aperture_size_m = d: the path through which
the engine has always received a receive size). Everything EXACT (sizes, boolean arrays, integer counts, statuses): no tolerance.
The gate lab_core.SCALED_APERTURE_SIDES == ("tx",) is NOT lifted by G1 (owned by F3 / coordinator): a receive pattern on a scaled state needs its aperture TYPED (the 'raised
diameter' path); the default 0.22 m stays REFUSED by name.
K1 (researcher decision G-02, 2026-12-01): SCALED_APERTURE_SIDES == () (the transmit side is out too); a scaled TX pattern is refused by name in B2 (0.22 m: L-PATTERN-APERTURE;
>= 1 wavelength with a target in the near field: L-PATTERN-FARFIELD). The scaled TX cases moved to K1_SCALED_TX (line-by-line: build_lab/K1/IMPLEMENTATION_NOTES.md).
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from fmcwsim import antenna_pattern as AP
from fmcwsim import ext_mixer as EM
from fmcwsim import lab_chain as C
from fmcwsim import lab_core as L
from fmcwsim import lab_text_b as TB
from fmcwsim import receiver as RX

SCALED, LAB = "ref_sawtooth_iq_single_scaled_noif", "ref_sawtooth_iq_single_lab_noif"
SCALED_IF = "ref_triangle_real_multi_scaled_if"
RX2_CIRC = {"rx.pattern_diameter_m": 2.0, "rx.pattern": "circular_aperture"}
RX2_RECT = {"rx.pattern_width_m": 2.0, "rx.pattern_height_m": 2.0, "rx.pattern": "rectangular_aperture"}

# (id, preset, edits, oracle receive d, oracle transmit d) -- the oracle d values are written HERE from the closed definitions (largest dimension; diameter); the test
# re-derives them from antenna_pattern objects as well (test_the_oracle_sizes_are_the_antenna_pattern_sizes).
CASES = [
    ("lab-rx-circ-1m", LAB, {"rx.pattern": "circular_aperture", "rx.pattern_diameter_m": 1.0}, 1.0, None),
    ("lab-rx-rect-1x0.3", LAB, {"rx.pattern": "rectangular_aperture", "rx.pattern_width_m": 1.0, "rx.pattern_height_m": 0.3}, 1.0, None),
    ("lab-rx-rect-0.3-declared-0.5", LAB, {"rx.pattern": "rectangular_aperture", "rx.pattern_width_m": 0.3, "rx.pattern_height_m": 0.3, "rx.aperture_size_m": 0.5}, 0.5, None),
    ("lab-rx-circ-0.22-declared-none", LAB, {"rx.pattern": "circular_aperture", "rx.aperture_size_m": None}, 0.22, None),
    ("lab-tx-rect-rx-circ-0.22", LAB, {"tx.pattern": "rectangular_aperture", "rx.pattern": "circular_aperture"}, 0.22, 0.22),
    ("lab-tx-circ-1m", LAB, {"tx.pattern": "circular_aperture", "tx.pattern_diameter_m": 1.0}, 0.22, 1.0),
    ("lab-rx-circ-1m-tx-rect-0.5", LAB, {"rx.pattern": "circular_aperture", "rx.pattern_diameter_m": 1.0, "tx.pattern": "rectangular_aperture",
                                         "tx.pattern_width_m": 0.5, "tx.pattern_height_m": 0.3}, 1.0, 0.5),
    ("scaled-raised-rx-circ-2m", SCALED, RX2_CIRC, 2.0, None),
    ("scaled-raised-rx-rect-2m", SCALED, RX2_RECT, 2.0, None),
    ("scaled-if-multi-raised-rx-circ-2m", SCALED_IF, RX2_CIRC, 2.0, None),
]
IDS = [c[0] for c in CASES]
# K1 (researcher decision G-02, 2026-12-01): the two scaled TRANSMIT cases of G1 ('scaled-tx-circ-rule-2m', 'scaled-if-multi-tx-rect-rule-2m') rested on the B2p rule (a 2 m
# inactive TX aperture on every scaled state). The rule is withdrawn (lab_core.SCALED_APERTURE_SIDES == ()): the TX default is 0.22 m again (a TX pattern refused by name,
# L-PATTERN-APERTURE) and a typed 2 m TX pattern is REFUSED by name in B2 (L-PATTERN-FARFIELD: every scaled target in its near field), so neither configuration reaches B5 any
# more. They moved to K1_SCALED_TX below (test_k1_a_scaled_tx_pattern_never_reaches_the_engine): the lab_chain TX size mapping is still asserted on them at the builder level
# (_tx_aperture_kw, no run), and on the lab-class TX cases above through the full runs.
K1_SCALED_TX = [("scaled-tx-circ-2m", SCALED, {"tx.pattern": "circular_aperture", "tx.pattern_diameter_m": 2.0}, 2.0),
                ("scaled-if-multi-tx-rect-2m", SCALED_IF, {"tx.pattern": "rectangular_aperture", "tx.pattern_width_m": 2.0, "tx.pattern_height_m": 2.0}, 2.0)]


def _state(preset, edits):
    return L.set_fields(L.preset_state(preset), edits)


def _pattern(blk, lam):
    if blk.pattern == "rectangular_aperture":
        return AP.RectangularAperturePattern(blk.pattern_width_m, blk.pattern_height_m, lam)
    if blk.pattern == "circular_aperture":
        return AP.CircularAperturePattern(blk.pattern_diameter_m, lam)
    return None


def _ff(block, st):
    return {r.pid: r for r in TB.evaluate_validity(block, st)}[f"V{block[1]}-FARFIELD"]


_RUNS = {}


def _run(st, upto="B9"):
    key = (st.to_json(), upto)
    if key not in _RUNS:
        _RUNS[key] = C.run_chain(st, upto, explicit=True)
    return _RUNS[key]


@pytest.mark.parametrize("cid,preset,edits,d_rx,d_tx", CASES, ids=IDS)
def test_the_oracle_sizes_are_the_antenna_pattern_sizes(cid, preset, edits, d_rx, d_tx):
    ev = L.engine_view(_state(preset, edits))
    lam = L.pattern_wavelength_m(ev)
    pr, pt = _pattern(ev.rx, lam), _pattern(ev.tx, lam)
    rx_ds = [d for d in (ev.rx.aperture_size_m, None if pr is None else pr.aperture_size_m) if d is not None]
    assert (max(rx_ds) if rx_ds else None) == d_rx
    assert (None if pt is None else pt.aperture_size_m) == d_tx


@pytest.mark.parametrize("cid,preset,edits,d_rx,d_tx", CASES, ids=IDS)
def test_b5_and_b6_hand_the_engine_the_justified_sizes(cid, preset, edits, d_rx, d_tx):
    st = _state(preset, edits)
    run = _run(st)
    b5, b6 = run.blocks["B5"], run.blocks["B6"]
    assert b5.status == "EVALUATED" and b6.status == "EVALUATED", (b5.status, b6.status)
    decl = b5.objects["stage4"].port.declared_sizes                      # the ENGINE's own record of what it was given
    assert decl["rx_aperture_size_m"] == d_rx and decl["tx_aperture_size_m"] == d_tx, decl
    cfg = b6.objects["cfg"]
    assert cfg.antenna.aperture_size_m == d_rx and cfg.tx_aperture_size_m == d_tx
    assert C.build_receive_antenna(st).aperture_size_m == d_rx


@pytest.mark.parametrize("cid,preset,edits,d_rx,d_tx", CASES, ids=IDS)
def test_the_b5_indicator_equals_a_direct_engine_call_with_the_oracle_antenna(cid, preset, edits, d_rx, d_tx):
    st = _state(preset, edits)
    run = _run(st)
    b5 = run.blocks["B5"]
    ev = L.engine_view(st)
    ant = RX.ReceiveAntennaConfig(10.0 ** (ev.rx.gain_dbi / 10.0), ev.rx.f_ref_hz, ev.rx.law, aperture_size_m=d_rx)
    kw = {} if d_tx is None else {"tx_aperture_size_m": d_tx}
    r4 = EM.build_stage4(b5.objects["scene"], run.blocks["B3"].objects["t_dense"], ant, C.build_receive_chain(st), C.build_stage4_noise(st), exclude_uncertain=True, **kw)
    got = b5.objects["stage4"]
    assert np.array_equal(np.asarray(r4.out_of_domain_any), np.asarray(got.out_of_domain_any))
    for k in ("far_field_rx", "far_field_tx"):
        a, b = getattr(r4.port, k), getattr(got.port, k)
        assert (a is None) == (b is None) and (a is None or np.array_equal(a, b)), k
    assert b5.derived["out_of_domain_any"].value is bool(np.any(r4.out_of_domain_any))


@pytest.mark.parametrize("cid,preset,edits,d_rx,d_tx", CASES, ids=IDS)
def test_the_engine_indicator_agrees_with_v4_v5_farfield_and_the_closed_form(cid, preset, edits, d_rx, d_tx):
    """B5 out_of_domain_any is True exactly when V4 or V5-FARFIELD is VIOLATED; the closed form (stationary bound, nominal range +- the oscillation amplitude, the shortest
    wavelength c / f_max of the waveform) puts every case far from the threshold, so the verdict is not a rounding question."""
    st = _state(preset, edits)
    ev = L.engine_view(st)
    run = _run(st)
    ood = run.blocks["B5"].derived["out_of_domain_any"].value
    v4, v5 = _ff("B4", st).status, _ff("B5", st).status
    assert ood is ("VIOLATED" in (v4, v5)), (ood, v4, v5)
    c = float(ev.propagation.c_mps)
    lam = c / float(np.nanmax(np.asarray(run.blocks["B5"].arrays["echo_frequency_hz"])))     # the shortest echo wavelength (receiver.py evaluates at f_hi)
    thr = max([max(2.0 * d * d / lam, RX.N_LAMBDA * lam) for d in (d_rx, d_tx) if d is not None])
    r_hi = max(float(t.range_m) + (float(t.osc_amplitude_m) if t.motion == "oscillating" else 0.0) for t in ev.targets.enabled)
    r_lo = min(float(t.range_m) - (float(t.osc_amplitude_m) if t.motion == "oscillating" else 0.0) for t in ev.targets.enabled)
    if ood:
        assert r_hi < 0.95 * thr, (r_hi, thr)                     # every target well inside the near field of the largest declared aperture
    else:
        assert r_lo > 1.05 * thr, (r_lo, thr)                     # every target well inside the far field


@pytest.mark.parametrize("cid,preset,edits,d_rx,d_tx", CASES, ids=IDS)
def test_downstream_masks_equal_the_same_size_declared_directly(cid, preset, edits, d_rx, d_tx):
    """The pattern path and the DECLARED path of the same largest d give the same engine flags (B5, B6), the same B7 masked count and the same B9 status (the split of
    B2x-REV-01 is closed). The pattern factor changes amplitudes, never a flag."""
    st = _state(preset, edits)
    d = max(x for x in (d_rx, d_tx) if x is not None)
    decl = L.set_fields(st, {"rx.pattern": "none", "tx.pattern": "none", "rx.aperture_size_m": d})
    a, b = _run(st), _run(decl)
    assert a.blocks["B5"].derived["out_of_domain_any"].value is b.blocks["B5"].derived["out_of_domain_any"].value
    assert np.array_equal(np.asarray(a.blocks["B6"].objects["r5"].out_of_domain_any), np.asarray(b.blocks["B6"].objects["r5"].out_of_domain_any))
    for blk in ("B7", "B8", "B9"):
        assert a.blocks[blk].status == b.blocks[blk].status, blk
    nm = [r.blocks["B7"].derived["n_masked"].value if "n_masked" in r.blocks["B7"].derived else None for r in (a, b)]
    assert nm[0] == nm[1]
    mi = [np.asarray(r.blocks["B8"].arrays["masked_indices"]) if "masked_indices" in r.blocks["B8"].arrays else None for r in (a, b)]
    assert (mi[0] is None) == (mi[1] is None) and (mi[0] is None or np.array_equal(mi[0], mi[1]))


def test_with_an_if_chain_a_near_field_pattern_masks_the_record_and_b9_is_refused():
    """The B2x-REV-01 click (scaled IF reference, receive pattern with a typed 2 m aperture): every IF sample masked, no beat estimate, B9 REFUSED -- exactly as the same 2 m
    declared directly (verify/oracle_farfield.out.txt; B2x verify/rev_fix3_downstream_oracle_rx.out.txt). K1 (G-02): the transmit pattern of the withdrawn scaled rule is now
    REFUSED in B2 (0.22 m default: L-PATTERN-APERTURE) and no block after B2 is evaluated (test_k1_a_scaled_tx_pattern_never_reaches_the_engine for the typed 2 m)."""
    for edits in (RX2_CIRC, RX2_RECT):
        run = _run(_state(SCALED_IF, edits))
        b7 = run.blocks["B7"]
        n = int(np.asarray(run.blocks["B3"].objects["t_dense"]).size)
        assert b7.derived["n_masked"].value == n, (edits, b7.derived["n_masked"].value, n)
        assert run.blocks["B9"].status == "REFUSED", edits
    for edits in ({"tx.pattern": "circular_aperture"}, {"tx.pattern": "rectangular_aperture"}):
        st = _state(SCALED_IF, edits)
        assert [f.id for f in L.validate(st).blocks["B2"].findings if f.status == "REFUSED"] == ["L-PATTERN-APERTURE"], edits
        run = _run(st)
        assert run.status("B2") == "REFUSED" and all(run.status(b) != "EVALUATED" for b in L.BLOCKS[2:]), edits


@pytest.mark.parametrize("cid,preset,edits,d_tx", K1_SCALED_TX, ids=[c[0] for c in K1_SCALED_TX])
def test_k1_a_scaled_tx_pattern_never_reaches_the_engine(cid, preset, edits, d_tx):
    """K1 (G-02): a typed 2 m TX pattern on a scaled state is legal as an aperture (no L-PATTERN-APERTURE; the lab_chain builder maps the engine TX size 2 m, the antenna_pattern
    object's aperture_size_m) but every target lies in its near field (V4-FARFIELD VIOLATED), so B2 is REFUSED by name (L-PATTERN-FARFIELD) and the explicit run evaluates
    nothing after B1: no engine result of a near-field TX configuration is computed."""
    st = _state(preset, edits)
    ev = L.engine_view(st)
    assert _pattern(ev.tx, L.pattern_wavelength_m(ev)).aperture_size_m == d_tx and C._tx_aperture_kw(st) == {"tx_aperture_size_m": d_tx}
    rep = L.validate(st)
    assert [f.id for f in rep.blocks["B2"].findings if f.status == "REFUSED"] == ["L-PATTERN-FARFIELD"] and _ff("B4", st).status == "VIOLATED"
    run = _run(st)
    assert run.status("B1") == "EVALUATED" and run.status("B2") == "REFUSED" and all(run.status(b) != "EVALUATED" for b in L.BLOCKS[2:])


@pytest.mark.parametrize("side", ["rx", "tx"])
@pytest.mark.parametrize("pattern", ["rectangular_aperture", "circular_aperture"])
def test_on_every_scaled_state_a_2m_pattern_is_flagged_by_the_engine_in_b5_and_b6(side, pattern):
    """No scaled configuration with a 2 m aperture (receive: typed, the gate keeps the 0.22 m default refused; transmit: typed since K1, the rule being withdrawn) is presented
    as in the far field: receive side V5 VIOLATED, B5 out_of_domain_any True, and the B6 Stage-4 flags (the source of the B7-B9 masks) set on every defined instant where the
    declared 2 m sets them; transmit side (K1, G-02) V4 VIOLATED and B2 REFUSED by name (L-PATTERN-FARFIELD), so B3 ... B6 are not evaluated."""
    states = [L.default_state("scaled_educational")] + [L.preset_state(n) for n in L.preset_names() if L.preset_state(n).scale == "scaled_educational"]
    assert len(states) == 28
    dims = {"rectangular_aperture": {f"{side}.pattern_width_m": 2.0, f"{side}.pattern_height_m": 2.0}, "circular_aperture": {f"{side}.pattern_diameter_m": 2.0}}[pattern]
    for st0 in states:
        st = L.set_fields(st0, {**dims, f"{side}.pattern": pattern})
        if side == "tx":
            # K1 (G-02): the transmit 2 m (typed: the B2p rule is withdrawn) is REFUSED by name in B2 for the near field, before any engine run; V4 still says VIOLATED
            assert [f.id for f in L.validate(st).blocks["B2"].findings if f.status == "REFUSED"] == ["L-PATTERN-FARFIELD"], st0.name
            assert _ff("B4", st).status == "VIOLATED", st0.name
            run = C.run_chain(st, "B6", explicit=True)
            assert run.status("B2") == "REFUSED" and all(run.status(b) != "EVALUATED" for b in ("B3", "B4", "B5", "B6")), st0.name
            continue
        run = C.run_chain(st, "B6", explicit=True)
        b5, b6 = run.blocks["B5"], run.blocks["B6"]
        assert b5.status == b6.status == "EVALUATED", (st0.name, b5.status, b6.status)
        assert b5.objects["stage4"].port.declared_sizes[f"{side}_aperture_size_m"] == 2.0
        assert b5.derived["out_of_domain_any"].value is True, st0.name
        assert _ff("B4" if side == "tx" else "B5", st).status == "VIOLATED", st0.name
        ref = C.run_chain(L.set_fields(st0, {"rx.aperture_size_m": 2.0}), "B6", explicit=True)
        assert np.array_equal(np.asarray(b6.objects["r5"].out_of_domain_any), np.asarray(ref.blocks["B6"].objects["r5"].out_of_domain_any)), st0.name


def test_pattern_none_states_keep_the_pre_g1_engine_sizes():
    states = [L.default_state(s) for s in L.SCALES] + [L.preset_state(n) for n in L.preset_names()]
    assert len(states) >= 58
    for st in states:
        assert st.rx.pattern == "none" and st.tx.pattern == "none", st.name
        ant = C.build_receive_antenna(st)
        assert ant.aperture_size_m == L.engine_view(st).rx.aperture_size_m, st.name     # None stays None (scaled), 0.22 stays 0.22 (lab-class)
        assert C._tx_aperture_kw(st) == {}, st.name                                        # the keyword is not passed: engine default, TX far field not evaluated


def test_the_gate_stays_and_a_refused_pattern_keeps_its_lab_field_name():
    assert L.SCALED_APERTURE_SIDES == ()                                                     # G1 does not lift the gate; K1 (G-02) took the TX side out as well (was ("tx",))
    st = L.default_state("scaled_educational")
    assert st.rx.pattern_diameter_m == 0.22 < L.pattern_wavelength_m(st)
    # the raw state (the receive pattern selected on the 0.22 m default; dataclasses.replace bypasses set_fields): the lab_chain builder refuses it by the lab field name
    bad = dataclasses.replace(st, rx=dataclasses.replace(st.rx, pattern="circular_aperture"))
    with pytest.raises(L.LabRefusal) as e:
        C.build_receive_antenna(bad)
    assert e.value.parameter == "rx.pattern_diameter_m"                                     # antenna_pattern minimum aperture, named by its lab field (pattern built outside the try)
    assert e.value.engine_parameter == "diameter_m"
    # the lab's own validation refuses the click by name (the gate's safe refusal, unchanged by G1) and the chain does not evaluate B5 for it
    clicked = L.set_field(st, "rx.pattern", "circular_aperture")
    ref = [f for f in L.validate(clicked).findings if f.status == "REFUSED" and "rx.pattern_diameter_m" in f.controls]
    assert ref and all(f.id == "L-PATTERN-APERTURE" for f in ref)
    run = C.run_chain(clicked, "B9", explicit=True)
    assert all(run.status(b) != "EVALUATED" for b in ("B5", "B6", "B7", "B8", "B9"))


def test_the_far_field_threshold_of_the_rule_is_the_closed_form():
    """2 d^2 / lambda and the N_LAMBDA floor through antenna_pattern.far_field_indicator (engine) against the closed form written here (N_LAMBDA = 10, receiver.py)."""
    assert RX.N_LAMBDA == 10.0
    for d, lam in ((2.0, 1.0), (1.0, 0.1249), (0.5, 0.1249), (0.22, 0.1249)):
        ind = AP.far_field_indicator(d, lam, 1.0)
        assert ind.threshold_m == max(2.0 * d * d / lam, 10.0 * lam)
        assert ind.in_far_field is (1.0 >= ind.threshold_m)
