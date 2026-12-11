"""C2b (campaign C, 2026-11-30) - lab_text_b: rotation-aware direction predicates (C1 residual sci-C1-R01), the isolated-mode statement of the panel, and the teaching text of the C1 polarization
and leakage controls. SYNTHETIC.

ORACLES (independent of lab_text_b): antenna_pattern built here (lambda = c / f0, PlacedAntenna(pattern, Orientation)), the closed form off = |az_t - az_b| at elevation 0, lab_core's own
rotation-aware L-PATTERN-DIRECTION rule, lab_core.canonical_state, the Jones-vector closed form of the PLF.
"""
import dataclasses
import math
import re
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fmcwsim import antenna_pattern as AP  # noqa: E402
from fmcwsim import lab_core as L  # noqa: E402
from fmcwsim import lab_text_b as TB  # noqa: E402
from fmcwsim import polarization as P  # noqa: E402

EPS = float(np.finfo(float).eps)
LAB = L.default_state("lab_class_example")
TID = LAB.targets.enabled[0].id


def _row(block, pid, st, subject):
    res = {p.pid: p for p in TB.evaluate_validity(block, st)}[pid]
    return res, {r.subject: r for r in res.rows}[subject]


@pytest.mark.parametrize("side,pid,block,bore_az,t_az,off_deg,inside", [
    ("tx", "V4-DIRECTION", "B4", 60.0, 100.0, 40.0, True),
    ("rx", "V4-DIRECTION", "B4", 60.0, 100.0, 40.0, True),
    ("rx", "V5-DIRECTION", "B5", 60.0, 100.0, 40.0, True),
    ("rx", "V5-DIRECTION", "B5", -30.0, 70.0, 100.0, False),
    ("tx", "V4-DIRECTION", "B4", -30.0, 70.0, 100.0, False),
])
def test_the_direction_rows_judge_the_rotated_boresight_in_the_antenna_frame(side, pid, block, bore_az, t_az, off_deg, inside):
    st = L.set_fields(LAB, {f"{side}.pattern": "rectangular_aperture", f"{side}.boresight_azimuth_deg": bore_az, f"targets[{TID}].azimuth_deg": t_az})
    blk = getattr(st, side)
    lam = st.propagation.c_mps / st.generator.f0_hz
    pat = AP.RectangularAperturePattern(blk.pattern_width_m, blk.pattern_height_m, lam)
    ori = AP.Orientation(math.radians(bore_az), 0.0, 0.0)
    u = AP.direction_from_angles(math.radians(t_az), 0.0)
    assert bool(pat.is_valid_direction(ori.to_antenna_frame(u))) is inside
    res, row = _row(block, pid, st, f"{TID}/{side}")
    assert f"{side}.boresight_azimuth_deg" in res.reads and f"{side}.boresight_elevation_deg" in res.reads
    assert (row.status == "OK") is inside and row.status in ("OK", "VIOLATED")
    # DERIVED abs 1e-11 deg (as test_lab_c1_core: acos / atan2 of unit vectors with a few eps rounding, / sin(40 deg)): the antenna-frame azimuth is |az_t - az_b| at elevation 0
    assert row.value == pytest.approx(off_deg, abs=1e-11) and row.limit == 90.0
    assert f"{off_deg:.6g} deg off the boresight" in row.note
    assert ("L-PATTERN-DIRECTION" in L.validate(st).ids()) is (not inside)                          # the same verdict as lab_core's rotation-aware rule


def test_at_boresight_zero_the_rows_are_the_pre_c2b_rows_bit_for_bit():
    st = L.set_fields(LAB, {"tx.pattern": "circular_aperture", "rx.pattern": "rectangular_aperture", f"targets[{TID}].azimuth_deg": 37.5, f"targets[{TID}].elevation_deg": 12.0})
    res = {p.pid: p for p in TB.evaluate_validity("B4", st)}["V4-DIRECTION"]
    rows = {r.subject: r for r in res.rows}
    for side in ("tx", "rx"):
        r = rows[f"{TID}/{side}"]
        assert r.value == 37.5 and r.status == "OK" and r.note.startswith("validity of the")      # |az| exactly, the pre-C2b note


@pytest.mark.parametrize("active_block,expect_tx", [(None, "NOT_EVALUATED"), ("B2", "OK"), ("B4", "NOT_EVALUATED")])
def test_in_isolated_mode_the_b4_panel_does_not_judge_a_tx_pattern_the_block_does_not_use(active_block, expect_tx):
    """C1 residual: isolated B4 runs on lab_core.canonical_state (the canonical tx: pattern 'none'), so the '<id>/tx' row of the LIVE tx describes no computed result: NOT_EVALUATED with
    that statement. A studied block B2 keeps the user's tx (canonical_state pivot), so the row is judged. The rx row (B5, downstream of B4: the user's) is always judged."""
    st = L.set_fields(dataclasses.replace(LAB, mode="isolated", active_block=active_block),
                      {"tx.pattern": "rectangular_aperture", "rx.pattern": "rectangular_aperture", f"targets[{TID}].azimuth_deg": 20.0})
    canon_tx = L.canonical_state(st, "B4").tx
    assert (canon_tx != st.tx) is (expect_tx == "NOT_EVALUATED")                                   # the oracle: what the block really runs on
    res = {p.pid: p for p in TB.evaluate_validity("B4", st)}["V4-DIRECTION"]
    rows = {r.subject: r for r in res.rows}
    assert rows[f"{TID}/tx"].status == expect_tx and rows[f"{TID}/rx"].status == "OK"
    if expect_tx == "NOT_EVALUATED":
        assert "CANONICAL tx block" in rows[f"{TID}/tx"].note and math.isnan(rows[f"{TID}/tx"].value)
    integ = dataclasses.replace(st, mode="integrated")
    assert {r.subject: r.status for r in {p.pid: p for p in TB.evaluate_validity("B4", integ)}["V4-DIRECTION"].rows}[f"{TID}/tx"] == "OK"


@pytest.mark.parametrize("f0_factor", [0.25, 0.1])
def test_in_isolated_mode_the_direction_rows_build_the_pattern_at_the_wavelength_the_block_uses(f0_factor):
    """C2b-RV-02: isolated B5 runs on lab_core.canonical_state (the CANONICAL generator), so the pattern of the row must be built at the canonical wavelength, not at the live (edited) one.
    Oracle: the rx pattern built HERE at lambda = c / f0 of canonical_state (constructible) and at the live lambda (refused by antenna_pattern: the pre-fix row was NOT_EVALUATED
    'pattern not constructible' while the block computes with that pattern); the row verdict equals is_valid_direction of the canonical pattern, and the B5 status is not refused."""
    base = L.set_fields(LAB, {"rx.pattern": "rectangular_aperture", f"targets[{TID}].azimuth_deg": 20.0})
    st = L.set_fields(dataclasses.replace(base, mode="isolated", active_block=None), {"generator.f0_hz": base.generator.f0_hz * f0_factor})
    canon = L.canonical_state(st, "B5")
    assert canon.rx == st.rx and canon.generator != st.generator                                     # the user's rx, the canonical generator
    rx = st.rx
    lam_c = canon.propagation.c_mps / canon.generator.f0_hz
    lam_live = st.propagation.c_mps / st.generator.f0_hz
    with pytest.raises(AP.PatternRefusal):
        AP.RectangularAperturePattern(rx.pattern_width_m, rx.pattern_height_m, lam_live)              # the live wavelength cannot build it: the case of the finding
    pat = AP.RectangularAperturePattern(rx.pattern_width_m, rx.pattern_height_m, lam_c)
    ok = bool(pat.is_valid_direction(AP.direction_from_angles(math.radians(20.0), 0.0)))
    res, row = _row("B5", "V5-DIRECTION", st, f"{TID}/rx")
    assert row.status == ("OK" if ok else "VIOLATED") and row.value == 20.0 and "not constructible" not in row.note
    assert row.note == f"validity of the rectangular aperture: {pat.validity}"
    assert L.validate(st).status_of("B5") == "MODEL"                                                  # the block computes (with that pattern): nothing refused at B5


def test_the_c1_release_gate_now_sees_rotation_aware_rows_in_integrated_mode():
    """The C1 gate condition (tests/test_lab_c1_core: boresight fields in reads AND the row verdict equals the oracle) is now TRUE for the reviewer's case in integrated mode: lab_text_b is no
    longer one of the unrotated consumers. The switch itself belongs to lab_core (C1 owner) and stays False until lab_compute_a / lab_text_a are fixed (DECISIONS_PENDING)."""
    st = L.set_fields(LAB, {"tx.pattern": "rectangular_aperture", "tx.boresight_azimuth_deg": 60.0, f"targets[{TID}].azimuth_deg": 100.0})
    res, row = _row("B4", "V4-DIRECTION", st, f"{TID}/tx")
    assert "tx.boresight_azimuth_deg" in res.reads and row.status == "OK"
    assert L.BORESIGHT_ROTATION_RELEASED is True                                                   # C3: released once every consumer was rotation-aware (gap-pin change, build_lab/C3)


# ====================================================================================================== teaching text of the C1 controls
def test_every_c1_field_of_scopes_5_and_6_has_a_control_effect():
    have5 = {e.path for e in TB.control_effects("B5")}
    have6 = {e.path for e in TB.control_effects("B6")}
    c1 = {f"{a}.{n}" for a, cls in (("rx", L.RxParams), ("mixer", L.MixerParams)) for n, sp in cls.specs().items() if sp.get("added") == "C1"}      # the C1 field metadata (added='C1')
    rx_c1 = {"rx.polarization_model", "rx.pol_tx_state", "rx.pol_tx_angle_deg", "rx.pol_rx_state", "rx.pol_rx_angle_deg", "rx.boresight_azimuth_deg", "rx.boresight_elevation_deg"}
    mx_c1 = {"mixer.leakage_enabled", "mixer.leak_mechanism", "mixer.leak_amplitude_v", "mixer.leak_phase_rad", "mixer.leak_delay_s", "mixer.leak_lo_port", "mixer.feedthrough_enabled",
             "mixer.feed_source", "mixer.feed_voltage_ratio", "mixer.feed_phase_rad"}
    assert {p for p in c1 if p.startswith("rx.")} == rx_c1 and {p for p in c1 if p.startswith("mixer.")} == mx_c1
    assert rx_c1 <= have5 and mx_c1 <= have6
    assert TB.check_all() == []
    eff = TB.control_effect("rx.pol_factor", "B5").effect
    assert "INACTIVE" in eff and "no double counting" in eff
    for p in mx_c1:
        assert TB.effect_invalidation(p)[0] == "B6", p


def test_the_scope_texts_state_the_assumed_leakage_and_the_two_polarization_models():
    t5, t6 = TB.scope_text("B5"), TB.scope_text("B6")
    a5, a6 = " ".join(t5.assumptions), " ".join(t6.assumptions)
    assert "'scalar'" in a5 and "'states'" in a5 and "never both" in a5.lower() and "UNKNOWN" in a5
    assert "ASSUMED" in a6 and "UNKNOWN" in a6 and r"z_L=gV_Le^{-j(\psi_d-\psi_{lo}+\theta_{LO}-\theta_L)}" in a6 and "'total' output only" in a6
    lim6 = " ".join(t6.limitations)
    assert "NOT parameters of this laboratory" not in lim6 and "ONE leakage path" in lim6
    pt = TB.plot_text("s6.mixer_out")
    assert "leakage_composition_residual_v" in " ".join(pt.method) and "UNKNOWN" in " ".join(pt.conclusions)
    for pid in ("s6.iq_traces", "s6.iq_plane"):
        assert "Leakage" in " ".join(TB.plot_text(pid).patterns), pid


def test_the_static_mixer_out_text_restricts_the_leakage_composition_to_the_difference_output():
    """C2b-RV-01 (fix pass 2). The static s6.mixer_out method text is shown whatever mixer.output is. 'channel = targets + leakage terms' (voltages add, checked by
    leakage_composition_residual_v) holds only for the DIFFERENCE output; on 'total' the channel also holds the sum components and the feedthrough (direct ext_mixer oracle in
    build_lab/C2b/verify/rv1_recheck.py: residual 0.177 V of 0.350 V real, 0.179 V of 0.352 V I/Q) and lab_compute_b does not produce the residual row there
    (tests/test_lab_c2b_mixer.py). The text must say exactly that: the composition claim is bound to the difference output, the total output is stated as the exception."""
    meth = " ".join(TB.plot_text("s6.mixer_out").method)
    sentences = [s.strip() for s in re.split(r"(?<=\.)\s+(?=[A-Z])", meth)]
    sum_claims = [s for s in sentences if "their SUM" in s or "leakage_composition_residual_v" in s]
    assert sum_claims, meth
    for s in sum_claims:                                                                            # every composition claim names the difference output, never the total one
        assert "difference output" in s and "mixer.output = difference" in s and "total output" not in s, s
    assert "the channel without them" not in meth                                                   # the pre-fix unrestricted statement
    tot = [s for s in sentences if "total output" in s]
    assert len(tot) == 1 and "mixer.output = total" in tot[0] and "sum components" in tot[0] and "feedthrough" in tot[0], tot
    assert "NOT targets plus leakage" in tot[0] and "not computed" in tot[0], tot
    assert "DIFFERENCE component of the targets alone" in meth                                     # what the dotted trace is on both outputs (lab_compute_b._targets_only_note)


def _jones(kind, ang_deg=0.0):
    if kind == "RHC":
        return np.array([1.0, -1j]) / math.sqrt(2.0)
    if kind == "LHC":
        return np.array([1.0, 1j]) / math.sqrt(2.0)
    a = math.radians(ang_deg)
    return np.array([math.cos(a), math.sin(a)], dtype=complex)


@pytest.mark.parametrize("tx,ta,rx,ra", [("linear", 0.0, "linear", 0.0), ("linear", 0.0, "linear", 90.0), ("linear", 15.0, "linear", 75.0), ("RHC", 0.0, "RHC", 0.0),
                                          ("RHC", 0.0, "LHC", 0.0), ("LHC", 0.0, "linear", 40.0)])
def test_the_plf_relation_written_in_the_scope5_text_is_the_engines(tx, ta, rx, ra):
    """The relation PLF = |p_t . a_rx|^2 written in the scope-5 assumptions and effects (odd-bounce target) against polarization.monostatic_link."""
    assert r"\mathrm{PLF}=|p_t\cdot a_{rx}|^2" in " ".join(TB.scope_text("B5").assumptions)
    want = abs(complex(np.dot(_jones(tx, ta), _jones(rx, ra)))) ** 2
    got = P.monostatic_link(L.polarization_state(tx, ta), L.polarization_state(rx, ra)).plf
    assert got == pytest.approx(want, abs=4 * EPS)                                               # DERIVED: unit Jones vectors, a two-term product and a square


def test_the_new_numbers_with_units_are_declared_inputs_only():
    """The C2b sentences add no unverified number with a unit (the scan rule of test_lab_text_b_equations): the only ones are '1 mV', '0 Hz' and '90 degrees'-style declared inputs."""
    pat = re.compile(r"(?<![\w.])(-?\d+(?:\.\d+)?)\s?(dB|dBm|Hz|kHz|MHz|GHz|mm/s|m/s|mm|rad|K|ps|ns|mV|ms|W|ohm|degrees?|%)(?![A-Za-z])")
    new = [e.effect for b in ("B5", "B6") for e in TB.control_effects(b) if e.path.startswith(("rx.pol", "rx.boresight", "mixer.leak", "mixer.feed"))]
    toks = {m.group(0) for s in new for m in pat.finditer(s)}
    assert toks <= {"0 Hz", "1 mV", "90 degrees"}, toks
