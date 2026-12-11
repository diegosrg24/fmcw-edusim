"""I3 (campaign C, 2026-11-30) - independent check that lab_core states NO stale informational gap after C2b / C2c / C3, and that the C1 gate tests stay meaningful.
SYNTHETIC; every value is an EXAMPLE.

Task I3: C2b-RV-04 and the C2c note report that lab_core's L-BORESIGHT-ROWS-VOID (plus the VOID clause / consumer list of L-BORESIGHT-ROTATION-PENDING) and L-IF-POST-DESCRIPTION
describe gaps that no longer exist. Checked against the code (build_lab/I3/IMPLEMENTATION_NOTES.md): C3 (1befbd3) already removed them; I3 makes NO further lab_core change and
pins the result here from a different angle than tests/test_lab_c3_release.py:
  (1) a TEXT AUDIT of every finding lab_core emits over a grid of states (rotated / unrotated, integrated / isolated, released / deliberate rollback, 0 ... 3 post sections),
      against the stale phrases of the REMOVED texts (quoted from the pre-C3 lab_core kept in build_lab/C2c/verify/head/fmcwsim/lab_core.py lines 2156-2157, 2207-2211, 2222-2227,
      2673-2677);
  (2) the two PRECONDITIONS of the removal, read from the ACTUAL consumers with oracles independent of the lab code: lab_text_b direction rows (antenna_pattern built here, closed
      form az_A = az_t - az_b at elevation 0) and the scope-7 texts of lab_compute_c (if_filter.design built here);
  (3) the C1 GATE tests: the direction gate and the 'chain total' half of the chain gate fail if their consumer regresses to the old gap. The DESCRIPTION half of the chain gate
      is vacuous (I3-RV-01: the chain_description note always contains 'IFChain(hpf, gain_v, lpf, post)'); that text is guarded by test_scope7_texts_name_every_post_section.
TOLERANCES: EXACT where both sides make the same engine calls on the same inputs; DERIVED bound stated where a closed form is compared."""
import dataclasses
import importlib
import math
import re
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from fmcwsim import antenna_pattern as AP  # noqa: E402
from fmcwsim import if_filter as IF  # noqa: E402
from fmcwsim import lab_chain as C  # noqa: E402
from fmcwsim import lab_compute_c as CC  # noqa: E402
from fmcwsim import lab_core as L  # noqa: E402
from fmcwsim import lab_text_b as TB  # noqa: E402

ROOT = HERE.parent
LAB = L.set_fields(L.preset_state("ref_sawtooth_iq_single_lab_noif"), {"record.n_samples": 4000})
SCALED_IF = L.set_fields(L.preset_state("ref_sawtooth_iq_single_scaled_if"), {"record.n_samples": 3000})
MODES = ("integrated", "isolated")

# rotated configurations (radar-frame angles; boresight elevation 0 where a closed form is used)
ROTATED = {
    "tx_rect_30_5": {"tx.pattern": "rectangular_aperture", "tx.boresight_azimuth_deg": 30.0, "tx.boresight_elevation_deg": 5.0,
                     "targets[t1].azimuth_deg": 20.0, "targets[t1].elevation_deg": -3.0},
    "rx_circ_-20_4": {"rx.pattern": "circular_aperture", "rx.boresight_azimuth_deg": -20.0, "rx.boresight_elevation_deg": 4.0,
                      "targets[t1].azimuth_deg": -5.0, "targets[t1].elevation_deg": 2.0},
    "both_60_70_t100": {"tx.pattern": "rectangular_aperture", "tx.boresight_azimuth_deg": 60.0, "rx.pattern": "circular_aperture", "rx.boresight_azimuth_deg": 70.0,
                        "targets[t1].azimuth_deg": 100.0},
    "rx_rect_-30_t70_outside": {"rx.pattern": "rectangular_aperture", "rx.boresight_azimuth_deg": -30.0, "targets[t1].azimuth_deg": 70.0},
}
# closed form for the elevation-0 cases: antenna-frame azimuth = az_t - az_b (roll 0, boresight elevation 0, target elevation 0)
CLOSED_FORM_AZ = {("both_60_70_t100", "tx"): 40.0, ("both_60_70_t100", "rx"): 30.0, ("rx_rect_-30_t70_outside", "rx"): 100.0}

# STALE phrases: each is a clause of a REMOVED text that states a gap that no longer exists (source lines in the module docstring). Matched case-sensitively, as written there.
STALE = (
    r"\bVOID\b",                        # 'are VOID for this configuration' / 'are VOID (PENDING in lab_text_b)'
    r"UNROTATED",                       # 'judge the radar-frame azimuth against the UNROTATED ... pattern'
    r"PENDING in lab_text_b",
    r"PENDING in lab_compute_c",
    r"NOT rotation-aware",              # 'the laboratory displays ... are NOT rotation-aware yet'
    r"rebuild PlacedAntenna\(pattern\) with the identity orientation",
    r"HP x gain x LP only",             # 'state HP x gain x LP only'
    r"direction predicates? V[45]-DIRECTION",
    r"lab_text_b \(unrotated",
)


def _texts(rep):
    for f in rep.findings:
        yield f.id, f.summary
        yield f.id, f.reason


def _grid():
    for name, edits in ROTATED.items():
        for mode in MODES:
            yield f"{name}/{mode}", dataclasses.replace(L.set_fields(LAB, edits), mode=mode)
    for n in range(0, L.IF_MAX_POST_SECTIONS + 1):
        for mode in MODES:
            yield f"post{n}/{mode}", dataclasses.replace(L.set_field(SCALED_IF, "if_chain.post_sections", n), mode=mode)


# ====================================================================================== (1) text audit of every finding
@pytest.mark.parametrize("released", [True, False], ids=["released", "rollback"])
def test_no_finding_states_a_retired_gap(released, monkeypatch):
    """Every finding (summary and reason) of every block, over the grid, in the released product AND in a deliberate rollback (the dormant refusal fires there), is free of the
    stale clauses; the retired ids never appear. Not vacuous: in the rollback the kept refusal IS emitted (its text is audited), and with post sections B7 is evaluated."""
    monkeypatch.setattr(L, "BORESIGHT_ROTATION_RELEASED", released)
    pats = [re.compile(p) for p in STALE]
    seen_refusal = 0
    hits = []
    for label, st in _grid():
        rep = L.validate(st)
        assert not {"L-BORESIGHT-ROWS-VOID", "L-IF-POST-DESCRIPTION"} & set(rep.ids()), label
        seen_refusal += len(rep.by_id("L-BORESIGHT-ROTATION-PENDING"))
        for fid, txt in _texts(rep):
            hits += [(label, fid, p.pattern) for p in pats if txt and p.search(txt)]
    assert not hits, hits
    if released:
        assert seen_refusal == 0
    else:
        # the dormant refusal fires (tx: B2; rx: B4 and B5) for every rotated case in both modes: 2 modes x (tx 1 + rx 2 + both 3 + rx 2) = 16
        assert seen_refusal == 16, seen_refusal


def test_the_kept_refusal_exists_by_the_name_the_texts_cite_and_lists_no_consumer(monkeypatch):
    """The switch-off refusal is KEPT (task I3): lab_text_a / lab_text_b cite it by name. Checked: the id cited in their SOURCE is the id lab_core emits in a rollback, for the
    block each side enters (tx: B2; rx: B4, B5), with the boresight controls; its text names no display consumer as unrotated (the consumer list is gone)."""
    cited = set()
    for mod in ("lab_text_a.py", "lab_text_b.py"):
        cited |= set(re.findall(r"L-BORESIGHT-[A-Z-]+[A-Z]", (ROOT / "fmcwsim" / mod).read_text(encoding="utf-8")))
    assert cited == {"L-BORESIGHT-ROTATION-PENDING"}, cited
    monkeypatch.setattr(L, "BORESIGHT_ROTATION_RELEASED", False)
    st = L.set_fields(LAB, ROTATED["both_60_70_t100"])
    rep = L.validate(st)
    got = {(f.block, f.controls) for f in rep.by_id("L-BORESIGHT-ROTATION-PENDING")}
    assert got == {("B2", ("tx.boresight_azimuth_deg", "tx.boresight_elevation_deg")),
                   ("B4", ("rx.boresight_azimuth_deg", "rx.boresight_elevation_deg")),
                   ("B5", ("rx.boresight_azimuth_deg", "rx.boresight_elevation_deg"))}, got
    for f in rep.by_id("L-BORESIGHT-ROTATION-PENDING"):
        assert f.status == "REFUSED" and f.parameter == "orientation"
        for consumer in ("lab_compute_a", "lab_text_b", "lab_text_a", "_b2_inconsistent"):
            assert consumer not in f.summary, (consumer, f.summary)
    # the removed helpers are not reachable from lab_core
    for gone in ("_BORESIGHT_UNROTATED_CONSUMERS", "_BORESIGHT_UNROTATED_PREDICATES", "_rotated_direction_statement", "_boresight_rows_void_findings",
                 "_DIRECTION_PANEL_BLOCK", "_BORESIGHT_REFUSING_BLOCK"):
        assert not hasattr(L, gone), gone


# ====================================================================================== (2) the preconditions, read from the actual consumers
def _oracle_pattern(st, side):
    p = getattr(st, side)
    lam = st.propagation.c_mps / st.generator.f0_hz
    return (AP.RectangularAperturePattern(p.pattern_width_m, p.pattern_height_m, lam) if p.pattern == "rectangular_aperture"
            else AP.CircularAperturePattern(p.pattern_diameter_m, lam))


@pytest.mark.parametrize("name", list(ROTATED))
def test_lab_text_b_direction_rows_are_rotation_aware(name):
    """Precondition of the ROWS-VOID removal (C2b): the V4-DIRECTION (B4, tx and rx) and V5-DIRECTION (B5, rx) rows of every rotated side, in integrated mode, read the boresight
    fields and give the antenna-frame |azimuth| and the verdict of the ORACLE (antenna_pattern built here). EXACT against the oracle (same engine calls on the same inputs: the
    azimuth does not depend on the wavelength); closed form for the elevation-0 cases, DERIVED abs 1e-11 deg (atan2 of a rotated unit vector: a few eps rad = 1e-13 deg, x 100)."""
    st = L.set_fields(LAB, ROTATED[name])
    t = st.targets.enabled[0]
    u = AP.direction_from_angles(math.radians(t.azimuth_deg), math.radians(t.elevation_deg))
    checked = 0
    for block, pid, sides in (("B4", "V4-DIRECTION", ("tx", "rx")), ("B5", "V5-DIRECTION", ("rx",))):
        res = {p.pid: p for p in TB.evaluate_validity(block, st)}[pid]
        rows = {r.subject: r for r in res.rows}
        for side in sides:
            p = getattr(st, side)
            if p.pattern == "none":
                continue
            assert f"{side}.boresight_azimuth_deg" in res.reads and f"{side}.boresight_elevation_deg" in res.reads
            ori = AP.Orientation(math.radians(p.boresight_azimuth_deg), math.radians(p.boresight_elevation_deg), 0.0)
            u_a = ori.to_antenna_frame(u)
            az_a = abs(math.degrees(float(AP.angles_from_direction(u_a)[0])))
            inside = bool(_oracle_pattern(st, side).is_valid_direction(u_a))
            row = rows[f"{t.id}/{side}"]
            assert row.value == az_a, (name, side, row.value, az_a)
            assert row.status == ("OK" if inside else "VIOLATED"), (name, side, row.status)
            if (name, side) in CLOSED_FORM_AZ:
                assert row.value == pytest.approx(CLOSED_FORM_AZ[(name, side)], abs=1e-11)
                assert inside is (CLOSED_FORM_AZ[(name, side)] < 90.0)
            checked += 1
    assert checked >= 1


@pytest.mark.parametrize("n", [1, 2, 3])
def test_scope7_texts_name_every_post_section(n):
    """Precondition of the L-IF-POST-DESCRIPTION removal (C2c): the scope-7 'chain_description' (value and note) and the 'chain total' note of s7_response state the N post sections
    of the EVALUATED chain; each post section is the if_filter.design of the LPF parameters (oracle built here)."""
    st = L.set_field(SCALED_IF, "if_chain.post_sections", n)
    r = C.run_chain(st, "B7", explicit=True)
    assert r["B7"].status == "EVALUATED"
    f = st.if_chain
    oracle = IF.design(f.lpf_family, f.lpf_order, f.lpf_fc_hz, kind="lowpass")
    ch = r["B7"].objects["chain"]
    assert len(ch.post) == n and all((p.family, p.order, p.fc_hz) == (oracle.family, oracle.order, oracle.fc_hz) for p in ch.post)
    desc = CC.derived_quantities("S7", st, r)["chain_description"]
    for k in range(1, n + 1):
        assert f"post low-pass {k} {oracle.family} order {oracle.order} f_c = {oracle.fc_hz:.6g} Hz" in desc.value, desc.value
    assert f"post low-pass {n + 1} " not in desc.value
    assert f"x {n} post LP" in desc.note and f"appears {n + 1} times" in desc.note
    pd = CC.plot_data("s7_response", st, r)
    tot = [s for s in pd.series if s.name == "chain total"]
    assert len(tot) == 1 and f"x {n} post LP" in tot[0].note


# ====================================================================================== (3) the C1 gates stay meaningful
def _strip_post(text):
    return re.sub(r"post", "", text or "", flags=re.IGNORECASE)


def test_c1_chain_gate_fails_if_the_scope7_description_drops_the_post_sections(monkeypatch):
    """tests/test_lab_c1_chain.py::test_while_the_scope7_description_omits_the_post_sections_b7_states_the_evaluated_topology (UNCHANGED) is conditional on the texts omitting the
    post sections. With the finding retired, a text regression must FAIL that gate (KeyError on the retired id), not pass silently. Regression simulated on the consumer output only
    (monkeypatch of lab_compute_c's public functions, restored after the test); first the description, then the 'chain total' note.
    LIMIT (I3-RV-01): the description case strips EVERY 'post' from value AND note, including the note boilerplate 'IFChain(hpf, gain_v, lpf, post)'. A realistic regression
    (value loses its post clauses, note as written) leaves the gate passing, so the description half of the gate is vacuous. That contract is guarded by
    test_scope7_texts_name_every_post_section (and mutation M06). The 'chain total' case is a real guard (mutation M07)."""
    gate_mod = importlib.import_module("test_lab_c1_chain")
    gate = gate_mod.test_while_the_scope7_description_omits_the_post_sections_b7_states_the_evaluated_topology
    gate()                                                       # passes on the real code
    real_dq, real_pd = CC.derived_quantities, CC.plot_data

    def dq(*a, **k):
        out = dict(real_dq(*a, **k))
        d = out["chain_description"]
        out["chain_description"] = dataclasses.replace(d, value=_strip_post(d.value), note=_strip_post(d.note))
        return out

    monkeypatch.setattr(CC, "derived_quantities", dq)
    with pytest.raises(KeyError, match="L-IF-POST-DESCRIPTION"):
        gate()
    monkeypatch.setattr(CC, "derived_quantities", real_dq)

    def pdf(*a, **k):
        pd = real_pd(*a, **k)
        return dataclasses.replace(pd, series=tuple(dataclasses.replace(s, note=_strip_post(s.note)) if s.name == "chain total" else s for s in pd.series))

    monkeypatch.setattr(CC, "plot_data", pdf)
    with pytest.raises(KeyError, match="L-IF-POST-DESCRIPTION"):
        gate()


def test_c1_core_direction_gate_fails_if_the_rows_ignore_the_boresight(monkeypatch):
    """tests/test_lab_c1_core.py::test_the_rotated_direction_verdict_is_stated_and_the_unrotated_predicate_rows_gate_the_release (UNCHANGED) reads the ACTUAL lab_text_b rows. With
    ROWS-VOID retired it is the guard of the release: rows regressed to the pre-C2b behaviour (radar-frame verdict against the unrotated pattern, boresight fields not read) must
    fail it. Regression simulated on the consumer output only: the rows are recomputed here with the IDENTITY orientation and the boresight fields dropped from `reads`."""
    gate_mod = importlib.import_module("test_lab_c1_core")
    gate = gate_mod.test_the_rotated_direction_verdict_is_stated_and_the_unrotated_predicate_rows_gate_the_release
    case = ("rx", "V5-DIRECTION", "B5", -30.0, 70.0, 100.0, False)       # |70| <= 90 radar frame, 100 deg off the rotated boresight: the verdicts disagree
    gate(*case)                                                           # passes on the real code
    real = TB.evaluate_validity

    def unrotated(block, state):
        out = []
        for p in real(block, state):
            if p.pid.endswith("-DIRECTION"):
                rows = tuple(dataclasses.replace(r, value=abs(r.value) if math.isnan(r.value) else _radar_az(state, r.subject),
                                                 status=r.status if r.status == "NOT_EVALUATED" else ("OK" if _radar_az(state, r.subject) <= 90.0 else "VIOLATED"))
                             for r in p.rows)
                p = dataclasses.replace(p, rows=rows, reads=tuple(x for x in p.reads if "boresight" not in x))
            out.append(p)
        return tuple(out)

    monkeypatch.setattr(TB, "evaluate_validity", unrotated)
    with pytest.raises(AssertionError):
        gate(*case)


def _radar_az(state, subject):
    tid = subject.split("/")[0]
    return abs(next(t for t in state.targets.enabled if t.id == tid).azimuth_deg)
