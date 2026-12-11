"""K1 (campaign C, researcher decision G-02, 2026-12-01): the scaled educational TX default aperture is the historical 0.22 m again, and a transmit aperture pattern that violates
the model's declared applicability conditions on the SCALED scene is REFUSED by name. SYNTHETIC; every value is an EXAMPLE (no measured antenna). No formal acceptance claim.

(a) below one wavelength (lambda0 = c / f0 = 1 m on every scaled state): the EXISTING refusal L-PATTERN-APERTURE, unchanged, nothing added (the historical C1 record);
(b) at or above one wavelength, when an enabled target comes closer than the engine's far-field distance R_ff = max(2 d^2 / lambda(f_hi), N_LAMBDA lambda(f_hi)) over its motion:
    NEW lab_core finding L-PATTERN-FARFIELD (B2, REFUSED); every later block follows the existing upstream-refusal mechanism;
(c) a scaled TX pattern whose far-field condition holds stays ACCEPTED (requirement 6); laboratory-class states are untouched (the far field stays the V4 indicator there).

ORACLES (independent of lab_core.validate): the closed form written HERE from the state's stored fields (f_hi = f_max (c + v_pk) / (c - v_pk), v_pk = 2 pi f_m x_r for an oscillating
target, |v| for a constant-velocity one, R_min = R - x_r / the smaller end value / R), the ENGINE functions antenna_pattern.far_field_indicator (threshold and verdict) and the
pattern constructors (PatternRefusal below one wavelength), exact rationals where the claim is exact. The V4-FARFIELD predicate of lab_text_b is compared as a SECOND, consistency
check (the refusal and the indicator the learner reads must agree), never as the oracle. Tolerance on a threshold compared with the engine: 16 eps relative (DERIVED: <= 8 roundings
of <= eps / 2 in either evaluation of the same closed form, factor 2 for operation order), as tests/test_lab_b2x_rx_aperture.py.
"""
from __future__ import annotations

import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from fmcwsim import antenna_pattern as AP
from fmcwsim import lab_chain as C
from fmcwsim import lab_core as L
from fmcwsim import lab_text_a as TA
from fmcwsim import lab_text_b as TB
from fmcwsim import receiver as RX

ROOT = Path(__file__).resolve().parents[1]
SCALED, LAB = "scaled_educational", "lab_class_example"
DIMS = ("pattern_width_m", "pattern_height_m", "pattern_diameter_m")
PATTERN_DIMS = {"rectangular_aperture": ("pattern_width_m", "pattern_height_m"), "circular_aperture": ("pattern_diameter_m",)}
SCALED_REF = "ref_sawtooth_iq_single_scaled_noif"
EPS = np.finfo(float).eps
REL = 16 * EPS


def _scaled_states():
    return (L.default_state(SCALED),) + tuple(L.preset_state(n) for n in L.preset_names() if L.preset_state(n).scale == SCALED)


def _with_tx(st, pattern, d):
    return L.set_fields(st, {"tx.pattern": pattern, **{f"tx.{k}": d for k in PATTERN_DIMS[pattern]}})


def _oracle(st, d):
    """(threshold [m], {target id: R_min [m]}, lambda(f_hi) [m]) written HERE from the stored fields (the engine's f_hi definition, receiver.py)."""
    c = st.propagation.c_mps
    g = st.generator
    if g.kind in ("sawtooth", "triangle"):
        f_max = g.f0_hz + g.bandwidth_hz                                        # the highest swept frequency of a chirp, written here
        assert f_max == g.f_max_hz
    elif g.kind == "cw":
        f_max = g.f0_hz
        assert f_max == g.f_max_hz
    else:
        f_max = g.f_max_hz                                                      # SFCW: the last step frequency (the generator's own definition)
    v = {}
    r_min = {}
    for t in st.targets.enabled:
        if t.motion == "oscillating":
            v[t.id] = 2.0 * math.pi * t.osc_frequency_hz * t.osc_amplitude_m
            r_min[t.id] = t.range_m - t.osc_amplitude_m
        elif t.motion == "constant_velocity":
            t0, t1 = st.record.t0_s, st.record.t0_s + st.record.n_samples / st.record.fs_hz
            v[t.id] = abs(t.velocity_mps)
            r_min[t.id] = min(t.range_m + t.velocity_mps * t0, t.range_m + t.velocity_mps * t1)
        else:
            v[t.id] = 0.0
            r_min[t.id] = t.range_m
    v_pk = max(v.values())
    lam_hi = c / (f_max * (c + v_pk) / (c - v_pk))
    ind = AP.far_field_indicator(d, lam_hi, 1.0)                                # the ENGINE threshold for this d and wavelength
    thr = max(2.0 * d * d / lam_hi, RX.N_LAMBDA * lam_hi)
    assert math.isclose(ind.threshold_m, thr, rel_tol=REL, abs_tol=0.0)
    return ind.threshold_m, r_min, lam_hi


def _refused_ids(st, block="B2"):
    return [f.id for f in L.validate(st).blocks[block].findings if f.status == "REFUSED"]


# ====================================================================================================== (1) the restored default
def test_k1_every_scaled_state_holds_the_historical_inactive_0_22_m_and_lab_class_states_are_untouched():
    assert L.SCALED_APERTURE_SIDES == ()
    states = _scaled_states()
    assert len(states) == 28
    for st in states:
        for side in ("tx", "rx"):
            blk = getattr(st, side)
            assert blk.pattern == "none" and {d: getattr(blk, d) for d in DIMS} == {d: 0.22 for d in DIMS}, (st.name, side)
        assert Fraction(st.propagation.c_mps) / Fraction(st.generator.f0_hz) == 1             # lambda0 = 1 m EXACT on every scaled state
        assert L._scaled_aperture_rule(st) is st and L.inactive_leftovers(st) == tuple(p for p in L.inactive_leftovers(st) if not p.startswith(("tx.pattern_", "rx.pattern_")))
    for n in L.preset_names():
        p = L.preset_state(n)
        if p.scale == LAB:
            assert p == L._preset_source(n) and L._scaled_aperture_rule(p) is p, n             # the rule never touches a lab-class state (the same object)
    lab = L.default_state(LAB)
    assert L._scaled_aperture_rule(lab) is lab and {d: getattr(lab.tx, d) for d in DIMS} == {d: 0.22 for d in DIMS}
    # the scaled presets ARE their source scenarios again (no aperture rule applied on any side)
    for n in L.preset_names():
        assert L.preset_state(n) == L._preset_source(n), n


# ====================================================================================================== (2a) below one wavelength: the existing refusal, nothing added
@pytest.mark.parametrize("pattern", sorted(PATTERN_DIMS))
@pytest.mark.parametrize("d", [0.22, 0.5, 0.999])
def test_k1_a_scaled_tx_aperture_below_one_wavelength_is_refused_by_l_pattern_aperture_only(pattern, d):
    for st0 in _scaled_states():
        st = _with_tx(st0, pattern, d)
        lam0 = st.propagation.c_mps / st.generator.f0_hz
        with pytest.raises(AP.PatternRefusal):                                             # ORACLE: the engine refuses the aperture at lambda0 (d < 1 wavelength)
            (AP.RectangularAperturePattern(d, d, lam0) if pattern == "rectangular_aperture" else AP.CircularAperturePattern(d, lam0))
        rep = L.validate(st)
        assert _refused_ids(st) == ["L-PATTERN-APERTURE"], (st0.name, _refused_ids(st))
        assert L.PATTERN_FARFIELD_ID not in rep.ids()                                        # (2a) no extra finding
        assert rep.blocks["B2"].status == "REFUSED" and all(not rep.blocks[b].runnable for b in L.BLOCKS[1:])


# ====================================================================================================== (2b) at or above one wavelength, near field: L-PATTERN-FARFIELD
@pytest.mark.parametrize("pattern", sorted(PATTERN_DIMS))
@pytest.mark.parametrize("d", [1.0, 2.0, 4.0])
def test_k1_a_legal_scaled_tx_aperture_with_a_target_in_its_near_field_is_refused_by_name(pattern, d):
    n = 0
    for st0 in _scaled_states():
        st = _with_tx(st0, pattern, d)
        thr, r_min, lam_hi = _oracle(st, d)
        lam0 = st.propagation.c_mps / st.generator.f0_hz
        (AP.RectangularAperturePattern(d, d, lam0) if pattern == "rectangular_aperture" else AP.CircularAperturePattern(d, lam0))   # ORACLE: a legal aperture (no refusal)
        near = sorted(i for i, r in r_min.items() if not AP.far_field_indicator(d, lam_hi, r).in_far_field)
        assert near, (st0.name, thr, r_min)                                                  # every scaled target sits near 1 m, far inside >= 10 m
        rep = L.validate(st)
        assert _refused_ids(st) == [L.PATTERN_FARFIELD_ID], (st0.name, _refused_ids(st))
        (f,) = rep.by_id(L.PATTERN_FARFIELD_ID)
        assert (f.block, f.status, f.parameter, f.source, f.informational) == ("B2", "REFUSED", "far_field", "lab", False)
        nearest = min(near, key=lambda i: r_min[i])
        # the reason the learner reads names d, lambda(f_hi), the required range and the nearest target range (values formatted as the finding prints them)
        for txt in (f"d = {d:.6g} m", f"lambda(f_hi) = {lam_hi:.6g} m", f"= {thr:.6g} m", f"nearest target {nearest}", f"R_min = {r_min[nearest]:.6g} m", "laboratory-class"):
            assert txt in f.summary, (txt, f.summary)
        assert "Fraunhofer" in f.reason and "G-02" in f.reason
        assert set(f.controls) >= {f"tx.{k}" for k in PATTERN_DIMS[pattern]} | {"tx.pattern"} | {f"targets[{i}].range_m" for i in near}
        # downstream: the existing upstream-refusal mechanism (integrated: every later block NOT_EVALUATED, blocked by B2)
        for b in L.BLOCKS[2:]:
            bs = rep.blocks[b]
            assert not bs.runnable and bs.blocked_by == "B2" and any(x.id == "L-UPSTREAM-REFUSED" for x in bs.findings), (st0.name, b)
        # the indicator the learner reads agrees: V4-FARFIELD has a VIOLATED transmit row for exactly the near targets
        v4 = {r.pid: r for r in TB.evaluate_validity("B4", st)}["V4-FARFIELD"]
        rows = {x.subject.split("/")[0]: x for x in v4.rows if x.subject.endswith("/tx")}
        assert sorted(i for i, x in rows.items() if x.status == "VIOLATED") == near and v4.status == "VIOLATED"
        n += 1
    assert n == 28


def test_k1_the_refused_state_is_not_computed_by_the_chain_and_isolated_mode_refuses_b2_only():
    st = _with_tx(L.preset_state(SCALED_REF), "rectangular_aperture", 2.0)
    run = C.run_chain(st, "B9", explicit=True)
    assert run.status("B1") == "EVALUATED" and run.status("B2") == "REFUSED" and all(run.status(b) != "EVALUATED" for b in L.BLOCKS[2:])
    assert any(L.PATTERN_FARFIELD_ID in r.text for r in run.blocks["B2"].reasons)
    iso = L.validate(st.with_mode("isolated"))
    assert iso.blocks["B2"].status == "REFUSED" and [b for b in L.BLOCKS if iso.blocks[b].status == "REFUSED"] == ["B2"]
    assert iso.disabled_controls().keys() >= {"tx.pattern", "tx.pattern_width_m", "tx.pattern_height_m", "targets[t1].range_m"}


def test_k1_the_b2p_numbers_quoted_to_the_learner_are_the_closed_form():
    """lab_text_a._K1_SCALED_PATTERN_NOTE quotes, for the scaled reference sweep, ~10 m (d = 1 m) and ~40 m (d = 2 m) against targets near 1 m, and lambda0 ~ 1 m."""
    st = L.preset_state(SCALED_REF)
    assert (st.generator.kind, st.generator.f0_hz, st.generator.bandwidth_hz, st.propagation.c_mps) == ("sawtooth", 1000.0, 4000.0, 1000.0)
    t1, r1, _ = _oracle(_with_tx(st, "circular_aperture", 1.0), 1.0)
    t2, r2, _ = _oracle(_with_tx(st, "circular_aperture", 2.0), 2.0)
    assert 10.0 <= t1 < 10.01 and 40.0 <= t2 < 40.1 and max(r1.values()) < 1.0 and min(r1.values()) > 0.8
    note = TA._K1_SCALED_PATTERN_NOTE
    for txt in ("about 10 m for a 1 m aperture", "about 40 m for 2 m", "targets near 1 m", "L-PATTERN-APERTURE", "L-PATTERN-FARFIELD", "Fraunhofer", "laboratory-class scene"):
        assert txt in note, txt
    eff = {e.path: e for e in TA.CONTROL_EFFECTS["scope2_tx"]}["tx.pattern"]
    assert note in eff.here
    ff = {c.key: c for c in TA._S2_CONDITIONS}["far_field"]
    assert "L-PATTERN-FARFIELD" in ff.if_violated
    assert "L-PATTERN-FARFIELD" in TB.PREDICATE_BY_ID["V4-FARFIELD"].meaning


# ====================================================================================================== (2c) a scaled TX pattern whose far-field condition holds is accepted
@pytest.mark.parametrize("pattern", sorted(PATTERN_DIMS))
def test_k1_a_scaled_tx_pattern_with_every_target_beyond_the_far_field_distance_is_accepted(pattern):
    """Requirement 6: a physically supported demonstration stays available. d = 1 m on the scaled reference (lambda0 = 1 m: legal), the oscillating target moved to R = 12 m
    (R_min = 11.97 m >= R_ff ~ 10 m): no L-PATTERN-FARFIELD, B2 MODEL (the pattern is an idealised MODEL), V4 transmit row OK, and the chain runs B2 ... B4."""
    st0 = L.set_field(L.preset_state(SCALED_REF), "targets[t1].range_m", 12.0)
    st = _with_tx(st0, pattern, 1.0)
    thr, r_min, lam_hi = _oracle(st, 1.0)
    assert AP.far_field_indicator(1.0, lam_hi, r_min["t1"]).in_far_field and r_min["t1"] == pytest.approx(11.97, abs=1e-12)
    rep = L.validate(st)
    assert L.PATTERN_FARFIELD_ID not in rep.ids() and rep.blocks["B2"].status == "MODEL" and rep.blocks["B2"].runnable
    assert not [f for f in rep.findings if f.status == "REFUSED"]
    v4 = {r.pid: r for r in TB.evaluate_validity("B4", st)}["V4-FARFIELD"]
    assert [x.status for x in v4.rows if x.subject.endswith("/tx")] == ["OK"]
    run = C.run_chain(st, "B4", explicit=True)
    assert all(run.status(b) == "EVALUATED" for b in ("B1", "B2", "B3", "B4")), {b: run.status(b) for b in L.BLOCKS[:4]}


@pytest.mark.parametrize("d", [1.0, 2.0])
@pytest.mark.parametrize("pattern", sorted(PATTERN_DIMS))
def test_k1_the_refusal_flips_exactly_at_the_closed_form_far_field_distance(pattern, d):
    """The boundary, oscillating target of the scaled reference: R_min = thr (1 - 1e-9) -> refused; R_min = thr (1 + 1e-9) -> accepted (the relative step 1e-9 >> the 16 eps
    rounding of two evaluations of the same closed form). d = 2 m distinguishes lambda(f_hi) (R_ff ~ 40 m) from lambda(f0) (10 m); the Doppler factor (~1 + 7.5e-4) and the
    oscillation amplitude (3 cm) are both far above the step, so each one is exercised."""
    st = _with_tx(L.preset_state(SCALED_REF), pattern, d)
    thr, _, _ = _oracle(st, d)
    x_r = st.targets.enabled[0].osc_amplitude_m
    assert x_r == 0.03
    for factor, refused in ((1.0 - 1e-9, True), (1.0 + 1e-9, False)):
        s = L.set_field(st, "targets[t1].range_m", thr * factor + x_r)
        thr_s, rm, lam_hi = _oracle(s, d)
        assert thr_s == thr and (rm["t1"] < thr_s) is refused and AP.far_field_indicator(d, lam_hi, rm["t1"]).in_far_field is (not refused)
        assert (L.PATTERN_FARFIELD_ID in L.validate(s).ids()) is refused, (factor, thr)


def test_k1_a_rectangular_aperture_is_judged_by_its_largest_dimension():
    """d = max(width, height) (antenna_pattern RectangularAperturePattern.aperture_size_m): width 1 m, height 2 m, the oscillating target at 12 m (R_min 11.97 m) lies beyond R_ff of
    a 1 m aperture (~10 m) but inside that of 2 m (~40 m): refused; swapping the two dimensions changes nothing; 1 m x 1 m is accepted. Oracle: the engine pattern's own size."""
    base = L.set_field(L.preset_state(SCALED_REF), "targets[t1].range_m", 12.0)
    lam0 = L.pattern_wavelength_m(base)
    for w, h, refused in ((1.0, 2.0, True), (2.0, 1.0, True), (1.0, 1.0, False)):
        st = L.set_fields(base, {"tx.pattern": "rectangular_aperture", "tx.pattern_width_m": w, "tx.pattern_height_m": h})
        d = AP.RectangularAperturePattern(w, h, lam0).aperture_size_m
        assert d == max(w, h)
        thr, rm, lam_hi = _oracle(st, d)
        assert AP.far_field_indicator(d, lam_hi, rm["t1"]).in_far_field is (not refused)
        assert (L.PATTERN_FARFIELD_ID in L.validate(st).ids()) is refused, (w, h)


def test_k1_the_wavelength_floor_binds_on_the_scaled_cw_scene():
    """On the scaled CW preset (f_max = f0 = 1 kHz, lambda(f_hi) = 1 m for a static target) a 1 m aperture has 2 d^2 / lambda = 2 m but the N_LAMBDA floor 10 lambda = 10 m binds:
    a static target at 5 m (outside 2 m, inside 10 m) is refused, at 10.5 m accepted. Oracle: the closed form and the engine's far_field_indicator."""
    base = L.preset_state("edusim_cw_stationary_target")
    assert base.generator.kind == "cw" and base.scale == SCALED
    st = _with_tx(base, "circular_aperture", 1.0)
    # 10.0 m: R_min == R_ff EXACTLY (lambda = 1000 / 1000 = 1 exact, 10 x 1 exact): the engine's verdict R >= R_ff is 'in the far field', so the lab must accept it too
    for r, refused in ((5.0, True), (10.0, False), (10.5, False)):
        s = L.set_fields(st, {f"targets[{t.id}].range_m": r for t in st.targets.enabled})
        thr, rm, lam_hi = _oracle(s, 1.0)
        assert lam_hi == 1.0 and thr == 10.0 and 2.0 * 1.0 * 1.0 / lam_hi == 2.0
        assert all(AP.far_field_indicator(1.0, lam_hi, x).in_far_field is (not refused) for x in rm.values())
        assert (L.PATTERN_FARFIELD_ID in L.validate(s).ids()) is refused, r


def test_k1_a_constant_velocity_and_a_static_target_use_their_own_minimum_range():
    """The minimum over the motion: constant velocity -> the smaller end value of the record; static -> R (oracle written here)."""
    base = _with_tx(L.preset_state(SCALED_REF), "circular_aperture", 1.0)
    st = L.set_fields(base, {"targets[t1].motion": "static", "targets[t1].range_m": 10.5})
    thr, r_min, _ = _oracle(st, 1.0)
    assert r_min["t1"] == 10.5 and (10.5 >= thr) is (L.PATTERN_FARFIELD_ID not in L.validate(st).ids())
    cv = L.set_fields(base, {"targets[t1].motion": "constant_velocity", "targets[t1].range_m": 10.5, "targets[t1].velocity_mps": -5.0})
    thr, r_min, _ = _oracle(cv, 1.0)
    assert r_min["t1"] < 10.5 and (r_min["t1"] >= thr) is (L.PATTERN_FARFIELD_ID not in L.validate(cv).ids())


# ====================================================================================================== (2d) lab-class states: unchanged
def test_k1_lab_class_patterns_are_not_refused_for_the_far_field():
    """The laboratory-class scene keeps its behaviour: a TX pattern with the target in the near field (1.5 m < R_ff of a 1 m aperture, ~17.7 m) is NOT refused (B2 MODEL; the
    V4 / scope-2 far-field indicators say so), exactly as before K1."""
    st = _with_tx(L.preset_state("ref_sawtooth_iq_single_lab_noif"), "rectangular_aperture", 1.0)
    thr, r_min, lam_hi = _oracle(st, 1.0)
    assert not AP.far_field_indicator(1.0, lam_hi, r_min["t1"]).in_far_field
    rep = L.validate(st)
    assert L.PATTERN_FARFIELD_ID not in rep.ids() and rep.blocks["B2"].status == "MODEL"
    assert L.PATTERN_FARFIELD_SCALES == (SCALED,)


# ====================================================================================================== (3) the historical record and every 0.2 Hz scenario
def test_k1_every_preset_and_default_keeps_its_head_record_except_the_documented_fields():
    """Against the K1 evidence record of HEAD cc3bed9 (build_lab/K1/verify/pre_k1.json, written by build_lab/K1/verify/snapshot.py BEFORE the change): every preset (all ref_*
    0.2 Hz reference scenarios included) and both defaults have identical block hashes, statuses, runnable flags and findings (ids, statuses, parameters, summaries) in both
    modes; their flattened states differ only in the three inactive TX aperture fields of the 28 scaled states (2.0 -> 0.22). The only case whose validation moves is the scaled
    '+pattern' variant, and it moves to the historical C1 record (tests/test_lab_c1_bitid.py)."""
    pre = json.loads((ROOT / "build_lab" / "K1" / "verify" / "pre_k1.json").read_text(encoding="utf-8"))
    n_scaled = n_ref = 0
    for key, rec in pre.items():
        kind, name = key.split(":", 1)
        if kind == "pattern":
            continue
        st = L.preset_state(name) if kind == "preset" else L.default_state(name)
        flat = {k: repr(v) for k, v in L.to_flat(st).items()}
        moved = {k for k in set(flat) | set(rec["flat"]) if flat.get(k) != rec["flat"].get(k)}
        if st.scale == SCALED:
            n_scaled += 1
            assert moved == {f"tx.{d}" for d in DIMS} and all(rec["flat"][f"tx.{d}"] == "2.0" and flat[f"tx.{d}"] == "0.22" for d in DIMS), (key, moved)
        else:
            assert moved == set(), (key, moved)
        n_ref += name.startswith("ref_")
        for mode in ("integrated", "isolated"):
            s = st.with_mode(mode)
            rep = L.validate(s)
            assert dict(L.block_hashes(s)) == rec[mode]["hashes"], (key, mode)
            assert {b: rep.blocks[b].status for b in L.BLOCKS} == rec[mode]["status"], (key, mode)
            assert {b: rep.blocks[b].runnable for b in L.BLOCKS} == rec[mode]["runnable"], (key, mode)
            assert {b: sorted([f.id, f.status, repr(f.parameter), f.summary] for f in rep.blocks[b].findings) for b in L.BLOCKS} == rec[mode]["findings"], (key, mode)
    assert n_scaled == 28 and n_ref == len(L.reference_preset_names()) == 52
    # the 0.2 Hz oscillation reference case of the researcher is among them, unchanged in its motion
    osc02 = [n for n in L.reference_preset_names() if any(t.motion == "oscillating" and t.osc_frequency_hz == 0.2 for t in L.preset_state(n).targets.enabled)]
    assert osc02, "no 0.2 Hz reference scenario found"
