"""C3 (campaign C, 2026-11-30) - RELEASE of the rotated TX / RX boresight (lab_core.BORESIGHT_ROTATION_RELEASED = True) after C2a / C2b made the scope-2 ... 5 consumers rotation-aware,
and retirement of the obsolete informational L-IF-POST-DESCRIPTION after C2c fixed the scope-7 texts. SYNTHETIC; every value is an EXAMPLE.

ORACLE (independent of the lab code under test): antenna_pattern objects built HERE from the raw field values (lambda = c / f0, RectangularAperturePattern / CircularAperturePattern,
PlacedAntenna(pattern, Orientation(radians(az), radians(el), 0))), the closed form off = |az_t - az_b| at elevation 0, the closed forms EIRP / (4 pi R^2), Q_b proportional to
|Gamma_eff|^2 = |Gamma|^2 f_t and the echo amplitude proportional to |Gamma_eff| = |Gamma| sqrt(f_t f_r PLF) (antenna_pattern.effective_target_reflection), if_filter.design for the post sections.
TOLERANCES (eps = 2.22e-16): EXACT where both sides call the same engine function on the same inputs; DERIVED bounds stated at each use."""
import dataclasses
import functools
import math
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from fmcwsim import antenna_pattern as AP  # noqa: E402
from fmcwsim import if_filter as IF  # noqa: E402
from fmcwsim import lab_chain as C  # noqa: E402
from fmcwsim import lab_compute_a as A  # noqa: E402
from fmcwsim import lab_compute_b as B  # noqa: E402
from fmcwsim import lab_compute_c as CC  # noqa: E402
from fmcwsim import lab_core as L  # noqa: E402
from fmcwsim import lab_text_a as TA  # noqa: E402
from fmcwsim import lab_text_b as TB  # noqa: E402

EPS = float(np.finfo(float).eps)
# lab-class sawtooth I/Q (f0 = 2.1475 GHz, lambda = 0.1396 m, apertures 0.22 m = 1.58 lambda), 2 s of record: the C1 chain-test base
BASE = L.set_fields(L.preset_state("ref_sawtooth_iq_single_lab_noif"), {"record.n_samples": 4000})
OBSOLETE = ("L-BORESIGHT-ROTATION-PENDING", "L-BORESIGHT-ROWS-VOID", "L-BORESIGHT-DISPLAY-PENDING")

# rotated cases: (name, edits). 'both' is the strongest discriminator: |100 deg| > 90 deg, so the UNROTATED antennas would refuse the target, the rotated ones see it 40 / 30 deg off.
CASES = {
    "tx": {"tx.pattern": "rectangular_aperture", "tx.boresight_azimuth_deg": 30.0, "tx.boresight_elevation_deg": 5.0,
           "targets[t1].azimuth_deg": 20.0, "targets[t1].elevation_deg": -3.0},
    "rx": {"rx.pattern": "circular_aperture", "rx.boresight_azimuth_deg": -20.0, "rx.boresight_elevation_deg": 4.0,
           "targets[t1].azimuth_deg": -5.0, "targets[t1].elevation_deg": 2.0},
    "both": {"tx.pattern": "rectangular_aperture", "tx.boresight_azimuth_deg": 60.0, "rx.pattern": "circular_aperture", "rx.boresight_azimuth_deg": 70.0,
             "targets[t1].azimuth_deg": 100.0},
}


def _state(name):
    return L.set_fields(BASE, CASES[name])


@functools.lru_cache(maxsize=None)
def _run(name):
    return C.run_chain(BASE if name == "plain" else _state(name), "B5", explicit=True)


def _oracle(st, side):
    """PlacedAntenna built here from the raw field values (not through lab_chain / lab_core)."""
    p = getattr(st, side)
    lam = st.propagation.c_mps / st.generator.f0_hz
    pat = (AP.RectangularAperturePattern(p.pattern_width_m, p.pattern_height_m, lam) if p.pattern == "rectangular_aperture"
           else AP.CircularAperturePattern(p.pattern_diameter_m, lam))
    return AP.PlacedAntenna(pat, AP.Orientation(math.radians(p.boresight_azimuth_deg), math.radians(p.boresight_elevation_deg), 0.0))


def _u(st):
    t = st.targets.enabled[0]
    return AP.direction_from_angles(math.radians(t.azimuth_deg), math.radians(t.elevation_deg))


def _factors(st):
    u = _u(st)
    ft = float(_oracle(st, "tx").pattern_factor(u)) if st.tx.pattern != "none" else 1.0
    fr = float(_oracle(st, "rx").pattern_factor(u)) if st.rx.pattern != "none" else 1.0
    return ft, fr


# ============================================================================== the release itself
def test_the_rotation_is_released_and_no_obsolete_finding_remains():
    assert L.BORESIGHT_ROTATION_RELEASED is True
    for name in CASES:
        st = _state(name)
        for mode in ("integrated", "isolated"):
            rep = L.validate(dataclasses.replace(st, mode=mode))
            assert not set(rep.ids()) & set(OBSOLETE), (name, mode)
        rep = L.validate(st)
        assert all(rep.blocks[b].runnable and rep.blocks[b].status != "REFUSED" for b in ("B2", "B3", "B4", "B5")), (name, {b: rep.blocks[b].status for b in ("B2", "B3", "B4", "B5")})
    # every obsolete helper is gone (one authoritative rule: the rotation-aware L-PATTERN-DIRECTION; the dormant rollback refusal is tested below)
    for gone in ("_boresight_rows_void_findings", "_BORESIGHT_UNROTATED_CONSUMERS", "_BORESIGHT_UNROTATED_PREDICATES", "_rotated_direction_statement", "_rotation_aware_verdict"):
        assert not hasattr(L, gone), gone
    # the field docs no longer announce a refusal
    reg = L.field_registry(BASE)
    for side in ("tx", "rx"):
        for f in ("boresight_azimuth_deg", "boresight_elevation_deg"):
            assert "REFUSED" not in reg[f"{side}.{f}"].doc and "PENDING" not in reg[f"{side}.{f}"].doc and "ANTENNA frame" in reg[f"{side}.{f}"].doc


def test_a_deliberate_rollback_is_coherent_and_names_the_refusal_the_texts_cite(monkeypatch):
    """The DORMANT rollback (build_lab/C3/IMPLEMENTATION_NOTES.md): with the constant set False the scope-5 rx boresight widgets are hidden AND a rotated boresight is REFUSED by name
    (L-BORESIGHT-ROTATION-PENDING, the id the lab_text_a / lab_text_b switch-off sentences cite) in the block it enters (tx: B2; rx: B4, B5); the identity orientation is never refused;
    the informational L-BORESIGHT-ROWS-VOID does not come back (its rows are rotation-aware in every configuration). Hand-written expectations."""
    monkeypatch.setattr(L, "BORESIGHT_ROTATION_RELEASED", False)
    both = _state("both")
    for b, side in (("B2", "tx"), ("B4", "rx"), ("B5", "rx")):
        f = {x.id: x for x in L.validate(both).blocks[b].findings}["L-BORESIGHT-ROTATION-PENDING"]
        assert f.status == "REFUSED" and f.parameter == "orientation" and f.controls == (f"{side}.boresight_azimuth_deg", f"{side}.boresight_elevation_deg")
        assert "BORESIGHT_ROTATION_RELEASED False" in f.summary and "rollback" in f.summary
    assert "L-BORESIGHT-ROWS-VOID" not in L.validate(both).ids()
    ident = L.set_fields(both, {"tx.boresight_azimuth_deg": 0.0, "rx.boresight_azimuth_deg": 0.0, "targets[t1].azimuth_deg": 10.0})
    assert not any(i.startswith("L-BORESIGHT") for i in L.validate(ident).ids())
    assert not {"rx.boresight_azimuth_deg", "rx.boresight_elevation_deg"} & set(B.control_paths("B5", BASE))
    cond = {c.key: c for c in TA.evaluate_validity("scope2_tx", both)}["boresight_release"]
    assert cond.status == "NOT_SATISFIED" and "L-BORESIGHT-ROTATION-PENDING" in cond.reason


def test_the_cases_discriminate_the_unrotated_antenna():
    """Not vacuous: the unrotated antenna of each case gives a different factor (or refuses the direction), so a consumer that ignored the orientation would be caught below."""
    for name in CASES:
        st = _state(name)
        u = _u(st)
        for side in ("tx", "rx"):
            if getattr(st, side).pattern == "none":
                continue
            rot = float(_oracle(st, side).pattern_factor(u))
            try:
                unrot = float(AP.PlacedAntenna(_oracle(st, side).pattern).pattern_factor(u))
            except AP.PatternRefusal:
                unrot = None
            assert unrot is None or abs(unrot - rot) > 1e-3 * max(rot, 1e-12), (name, side, rot, unrot)


# ============================================================================== block arrays (B2 ... B5) against the oracle
@pytest.mark.parametrize("name", list(CASES))
def test_block_arrays_carry_the_rotated_factors(name):
    st, r = _state(name), _run(name)
    ft, fr = _factors(st)
    for b in ("B2", "B3", "B4", "B5"):
        assert r[b].status == "EVALUATED", (b, r[b].status)
    if st.tx.pattern != "none":
        assert float(r["B2"].arrays["target_pattern_factor_tx"][0]) == ft                          # identical engine inputs: exact
        # B3 sweep 'Q_t toward the target' = f_t EIRP / (4 pi R^2). DERIVED rtol 16 eps: each side <= 5 correctly rounded operations (R^2, 4 pi, product, quotient, x f_t) = 10 u = 5 eps, x3
        rr = np.asarray(r["B3"].arrays["sweep_range_m"])
        qt = np.asarray(r["B3"].arrays["sweep_power_density_at_target_w_m2"])[0]
        ref = ft * float(r["B2"].value("eirp_w")) / (4.0 * math.pi * rr ** 2)
        assert np.max(np.abs(qt / ref - 1.0)) <= 16 * EPS
    effs = r["B4"].objects["effs"]
    assert float(effs[0].pattern_factor_tx) == ft and float(effs[0].pattern_factor_rx) == fr
    assert float(r["B5"].arrays["target_pattern_factor_tx"][0]) == ft and float(r["B5"].arrays["target_pattern_factor_rx"][0]) == fr
    # B4 echo amplitudes / those of the same state without patterns = |Gamma_eff| / |Gamma| = sqrt(f_t f_r) (PLF 1 in both). DERIVED rtol 32 eps (C1 bound of the same ratio:
    # <= 20 correctly rounded operations per run + the sqrt of the product)
    a4 = np.asarray(r["B4"].arrays["echo_amplitudes"])
    a0 = np.asarray(_run("plain")["B4"].arrays["echo_amplitudes"])
    ok = np.isfinite(a4) & np.isfinite(a0) & (a0 > 0)
    assert ok.sum() > 0.9 * a0.size
    np.testing.assert_allclose(a4[ok] / a0[ok], math.sqrt(ft * fr), rtol=32 * EPS, atol=0)


# ============================================================================== scope 2 / 3 consumers (lab_compute_a)
@pytest.mark.parametrize("name", [n for n in CASES if CASES[n].get("tx.pattern")])
def test_scope2_and_scope3_consumers_agree_with_the_oracle(name):
    st, r = _state(name), _run(name)
    ft, _ = _factors(st)
    u = _u(st)
    placed = _oracle(st, "tx")
    blocks = {k: r[k] for k in ("B1", "B2", "B3")}
    dq = A.derived_quantities("scope2_tx", st, blocks)
    assert dq["t1.pattern_factor_tx"].value == ft
    off = math.degrees(float(placed.off_boresight_angle(u)))
    # DERIVED abs 1e-11 deg (C1 / C2a bound: acos of a unit-vector dot product with <= 4 eps rounding, / sin(off) for off >= 10 deg, x100 margin)
    assert dq["t1.off_boresight_deg"].value == pytest.approx(off, abs=1e-11)
    if st.tx.boresight_elevation_deg == 0.0 and st.targets.enabled[0].elevation_deg == 0.0:
        assert off == pytest.approx(abs(st.targets.enabled[0].azimuth_deg - st.tx.boresight_azimuth_deg), abs=1e-11)        # closed form
    az_a, el_a = (math.degrees(float(x)) for x in AP.angles_from_direction(placed.direction_in_antenna_frame(u)))
    assert dq["t1.antenna_azimuth_deg"].value == pytest.approx(az_a, abs=1e-11) and dq["t1.antenna_elevation_deg"].value == pytest.approx(el_a, abs=1e-11)
    p = A.plot_data("b2.pattern", st, blocks)
    assert p.status == "EVALUATED" and not p.stale and not A._b2_inconsistent(r["B2"], st)
    mk = {a.name: a for a in p.annotations}
    assert mk["t1 on the azimuth cut"].x == pytest.approx(az_a, abs=1e-11) and mk["t1 on the elevation cut"].x == pytest.approx(el_a, abs=1e-11)
    assert mk["t1 on the azimuth cut"].y == pytest.approx(10.0 * math.log10(ft), abs=1e-12)           # DERIVED: one log10 of the exact factor (<= 2 ulp of |y| <= 40 dB)
    p3 = A.plot_data("b3.power_distance", st, blocks)
    assert p3.status == "EVALUATED"
    assert np.array_equal(p3.series_named("Q_t toward t1").y, ft * p3.series_named("Q_t at the target (boresight)").y)
    # scope-3 per-target Q_b carries |Gamma_eff|^2 = |Gamma|^2 f_t: ratio to the pattern-free state = f_t. DERIVED rtol 32 eps (as the amplitude ratio: <= 20 roundings per run)
    d3 = A.derived_quantities("scope3_propagation", st, blocks)
    d3p = A.derived_quantities("scope3_propagation", BASE, {k: _run("plain")[k] for k in ("B1", "B2", "B3")})
    assert d3["t1.power_density_radar_w_m2"].value / d3p["t1.power_density_radar_w_m2"].value == pytest.approx(ft, rel=32 * EPS)
    # lab_text_a: the release condition is satisfied and the front half-space is judged in the antenna frame
    cond = {c.key: c for c in TA.evaluate_validity("scope2_tx", st)}
    assert cond["boresight_release"].status == "SATISFIED" and cond["pattern_direction"].status == "SATISFIED"


# ============================================================================== scope 4 / 5 consumers (lab_compute_b, lab_text_b)
@pytest.mark.parametrize("name", list(CASES))
def test_scope4_and_scope5_consumers_agree_with_the_oracle(name):
    st, r = _state(name), _run(name)
    ft, fr = _factors(st)
    u = _u(st)
    g = B.plot_data("s4.geometry", st, r)
    assert g.derived["t1.pattern_factor_tx"].value == ft and g.derived["t1.pattern_factor_rx"].value == fr
    seen = 0
    for blk, pid in (("B4", "V4-DIRECTION"), ("B5", "V5-DIRECTION")):
        res = {q.pid: q for q in TB.evaluate_validity(blk, st)}[pid]
        for row in res.rows:
            side = row.subject.split("/")[1]
            pl = _oracle(st, side)
            u_a = np.asarray(pl.direction_in_antenna_frame(u), dtype=float)
            inside = bool(pl.pattern.is_valid_direction(u_a / np.linalg.norm(u_a)))
            assert (row.status == "OK") is inside, (pid, row.subject)
            # DERIVED abs 1e-11 deg: atan2 of the rotated unit vector (<= 4 eps per component) in degrees
            assert row.value == pytest.approx(abs(math.degrees(float(AP.angles_from_direction(u_a)[0]))), abs=1e-11), (pid, row.subject)
            assert f"{side}.boresight_azimuth_deg" in res.reads
            seen += 1
    assert seen >= 1


def test_a_target_behind_the_rotated_antenna_is_refused_by_the_rotation_aware_rule_everywhere():
    """tx boresight 60 deg, t1 at azimuth -50 deg: 110 deg off the rotated boresight (closed form), although |-50| < 90 (the UNROTATED antenna would accept it)."""
    st = L.set_fields(BASE, {"tx.pattern": "rectangular_aperture", "tx.boresight_azimuth_deg": 60.0, "targets[t1].azimuth_deg": -50.0})
    pl = _oracle(st, "tx")
    u = _u(st)
    assert math.degrees(float(pl.off_boresight_angle(u))) == pytest.approx(110.0, abs=1e-11)
    assert not pl.pattern.is_valid_direction(pl.direction_in_antenna_frame(u)) and AP.PlacedAntenna(pl.pattern).pattern.is_valid_direction(u)
    rep = L.validate(st)
    assert rep.blocks["B2"].status == "REFUSED" and "L-PATTERN-DIRECTION" in {f.id for f in rep.blocks["B2"].findings}
    row = {q.pid: q for q in TB.evaluate_validity("B4", st)}["V4-DIRECTION"].rows[0]
    assert row.status == "VIOLATED" and row.value == pytest.approx(110.0, abs=1e-11)
    assert {c.key: c for c in TA.evaluate_validity("scope2_tx", st)}["pattern_direction"].status == "NOT_SATISFIED"


def test_the_released_controls_are_exposed():
    assert B.control_paths("B5", BASE)[-2:] == ("rx.boresight_azimuth_deg", "rx.boresight_elevation_deg")
    assert {"tx.boresight_azimuth_deg", "tx.boresight_elevation_deg"} <= set(A.control_paths("scope2_tx", BASE))


# ============================================================================== L-IF-POST-DESCRIPTION retired (C2c fixed the scope-7 texts)
@pytest.mark.parametrize("n", [1, 3])
def test_the_scope7_texts_name_the_post_sections_and_the_obsolete_finding_is_gone(n):
    st = L.set_fields(L.preset_state("ref_sawtooth_iq_single_scaled_if"), {"record.n_samples": 3000, "if_chain.post_sections": n})
    r = C.run_chain(st, "B7", explicit=True)
    assert r["B7"].status == "EVALUATED"
    f = st.if_chain
    oracle = IF.design(f.lpf_family, f.lpf_order, f.lpf_fc_hz, kind="lowpass")
    ch = r["B7"].objects["chain"]
    assert len(ch.post) == n and all((p.family, p.order, p.fc_hz) == (oracle.family, oracle.order, oracle.fc_hz) for p in ch.post)
    desc = CC.derived_quantities("S7", st, r)["chain_description"]
    assert desc.value.count("post low-pass") == n and f"{n} post LP" in desc.note
    tot = [s for s in CC.plot_data("s7_response", st, r).series if s.name == "chain total"]
    assert len(tot) == 1 and f"{n} post LP" in tot[0].note
    rep = L.validate(st)
    assert "L-IF-POST-DESCRIPTION" not in rep.ids()
    # the status and the other B7 findings are those of the chain without post sections (the finding was informational)
    s0 = L.set_field(st, "if_chain.post_sections", 0)
    assert {x.id for x in rep.blocks["B7"].findings} == {x.id for x in L.validate(s0).blocks["B7"].findings}
    assert rep.blocks["B7"].status == L.validate(s0).blocks["B7"].status
