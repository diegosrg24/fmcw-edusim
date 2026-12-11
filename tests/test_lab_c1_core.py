"""C1 (campaign C) -- the AUTHORITATIVE lab-state fields added by C1 in fmcwsim/lab_core.py: registry metadata, validation (refusals by name), hashes and dependency invalidation in
both modes, the saved-configuration round trip, the presets, the cost class, and the acquisition editors of scope 9 (functions that WRITE record.fs_hz / record.n_samples).
Expectations are written here independently of lab_core's code paths (closed forms, hand-written block sets). No engine run (see tests/test_lab_c1_chain.py). SYNTHETIC."""
import dataclasses
import json
import math

import pytest

import test_lab_core_common as T
from fmcwsim import antenna_pattern as AP
from fmcwsim import lab_core as L
from fmcwsim import lab_text_b as TB
from fmcwsim import mixer_leakage as ML
from fmcwsim import polarization as POL

BLK = T.BLK
LAB = L.default_state("lab_class_example")
SCALED = L.default_state("scaled_educational")

# every field C1 adds: block attr -> {name: (kind, unit, lo, hi, choices, when, neutral default)}
C1_FIELDS = {
    "tx": {"line_loss_db": ("float", "dB", 0.0, 100.0, None, (("chain_declared", (True,)),)),
           "boresight_azimuth_deg": ("float", "deg", -180.0, 180.0, None, (("pattern", ("rectangular_aperture", "circular_aperture")),)),
           "boresight_elevation_deg": ("float", "deg", -90.0, 90.0, None, (("pattern", ("rectangular_aperture", "circular_aperture")),))},
    "rx": {"boresight_azimuth_deg": ("float", "deg", -180.0, 180.0, None, (("pattern", ("rectangular_aperture", "circular_aperture")),)),
           "boresight_elevation_deg": ("float", "deg", -90.0, 90.0, None, (("pattern", ("rectangular_aperture", "circular_aperture")),)),
           "polarization_model": ("str", "1", None, None, ("scalar", "states"), ()),
           "pol_tx_state": ("str", "1", None, None, ("linear", "RHC", "LHC"), (("polarization_model", ("states",)),)),
           "pol_tx_angle_deg": ("float", "deg", -180.0, 180.0, None, (("polarization_model", ("states",)), ("pol_tx_state", ("linear",)))),
           "pol_rx_state": ("str", "1", None, None, ("linear", "RHC", "LHC"), (("polarization_model", ("states",)),)),
           "pol_rx_angle_deg": ("float", "deg", -180.0, 180.0, None, (("polarization_model", ("states",)), ("pol_rx_state", ("linear",))))},
    "mixer": {"leakage_enabled": ("bool", "1", None, None, None, ()),
              "leak_mechanism": ("str", "1", None, None, ("tx_rx_coupling", "lo_self_mixing"), (("leakage_enabled", (True,)),)),
              "leak_amplitude_v": ("float", "V", 0.0, 1.0e3, None, (("leakage_enabled", (True,)),)),
              "leak_phase_rad": ("float", "rad", -2 * math.pi, 2 * math.pi, None, (("leakage_enabled", (True,)),)),
              "leak_delay_s": ("float", "s", 0.0, 1.0, None, (("leakage_enabled", (True,)),)),
              "leak_lo_port": ("str", "1", None, None, ("i", "q"), (("leakage_enabled", (True,)), ("leak_mechanism", ("lo_self_mixing",)))),
              "feedthrough_enabled": ("bool", "1", None, None, None, (("leakage_enabled", (True,)),)),
              "feed_source": ("str", "1", None, None, ("lo", "rf"), (("leakage_enabled", (True,)), ("feedthrough_enabled", (True,)))),
              "feed_voltage_ratio": ("float", "1", 0.0, 1.0e3, None, (("leakage_enabled", (True,)), ("feedthrough_enabled", (True,)))),
              "feed_phase_rad": ("float", "rad", -2 * math.pi, 2 * math.pi, None, (("leakage_enabled", (True,)), ("feedthrough_enabled", (True,))))},
    "if_chain": {"post_sections": ("int", "1", 0, 3, None, (("enabled", (True,)),))},
}
# hand-written invalidation (integrated, isolated without a studied block) of each C1 field
INVALIDATES = {"tx": (BLK[1:], ("B2",)), "rx": (BLK[3:], ("B4", "B5")), "mixer": (BLK[5:], ("B6",)), "if_chain": (BLK[6:], ("B7",))}


# ------------------------------------------------------------------------------------------------ registry
def test_registry_holds_every_c1_field_with_full_metadata():
    reg = L.field_registry(LAB)
    n = 0
    for attr, fields in C1_FIELDS.items():
        assert set(L.BLOCK_CLASSES[attr].added_fields("C1")) == set(fields), attr
        for name, (kind, unit, lo, hi, choices, when) in fields.items():
            info = reg[f"{attr}.{name}"]
            assert (info.kind, info.unit, info.lo, info.hi, info.choices, info.when) == (kind, unit, lo, hi, choices, when), name
            assert info.fmcw and info.doc and not info.display_only and not info.local and info.block == L.ATTR_BLOCK[attr]
            assert info.invalidates_integrated == INVALIDATES[attr][0] and info.invalidates_isolated == INVALIDATES[attr][1], name
            n += 1
    assert n == 21
    # the scalar PLF is the ONE value of the scalar model: inactive under the states model (never both)
    assert reg["rx.pol_factor"].when == (("polarization_model", ("scalar",)),)
    assert L.POLARIZATION_STATES == ("linear",) + POL.SENSES and set(L.MixerParams.specs()["leak_mechanism"]["choices"]) == set(ML.MECHANISMS)


def test_engine_constants_are_the_bounds_of_the_leakage_fields():
    sp = L.MixerParams.specs()
    assert sp["leak_delay_s"]["hi"] == 1.0 and sp["feed_voltage_ratio"]["hi"] == ML.FEED_RATIO_MAX
    assert sp["leak_phase_rad"]["hi"] == 2.0 * math.pi                      # mixer_leakage._phase: |phase| <= 2 pi


# ------------------------------------------------------------------------------------------------ validation (domain refusals by name)
@pytest.mark.parametrize("path,value", [("tx.line_loss_db", -0.1), ("tx.line_loss_db", 100.5), ("tx.boresight_elevation_deg", 91.0), ("rx.boresight_azimuth_deg", -181.0),
                                        ("rx.polarization_model", "jones"), ("rx.pol_tx_state", "elliptical"), ("rx.pol_rx_angle_deg", 200.0),
                                        ("mixer.leak_amplitude_v", -1.0e-3), ("mixer.leak_delay_s", 1.5), ("mixer.leak_phase_rad", 7.0), ("mixer.leak_mechanism", "antenna"),
                                        ("mixer.feed_voltage_ratio", 1.0e4), ("mixer.feed_source", "if"), ("if_chain.post_sections", 4), ("if_chain.post_sections", -1),
                                        ("if_chain.post_sections", 1.0), ("mixer.leakage_enabled", 1)])
def test_out_of_domain_values_are_refused_by_name(path, value):
    with pytest.raises(L.LabRefusal) as e:
        L.set_field(LAB, path, value)
    assert e.value.parameter == path


def test_the_equivalent_amplifier_gain_is_the_closed_form_gain_minus_the_line_loss():
    """C1 fix sci-C1-R08 (the former name claimed an engine refusal that cannot occur: transmitter.TxConfig accepts any finite gain). Closed form G_eq = G_PA - L_line [dB], one
    subtraction (exact comparison with the same float operation); without a line loss G_eq IS gain_db; the extreme of the domain (100 dB) stays a finite, accepted state."""
    s = L.set_field(LAB, "tx.line_loss_db", 100.0)
    assert s.tx.effective_gain_db == LAB.tx.gain_db - 100.0 and math.isfinite(s.tx.effective_gain_db)
    assert L.set_field(LAB, "tx.line_loss_db", 0.0).tx.effective_gain_db == LAB.tx.gain_db
    s = L.set_fields(LAB, {"tx.gain_db": 7.25, "tx.line_loss_db": 2.5})
    assert s.tx.effective_gain_db == 4.75                                                  # 7.25 - 2.5: binary-exact decimal inputs, an exact difference


def _ids(st, block):
    return {f.id: f for f in L.validate(st).blocks[block].findings}


def test_polarization_states_derive_the_plf_and_a_zero_plf_is_refused_by_name():
    st = L.set_fields(LAB, {"rx.polarization_model": "states", "rx.pol_tx_state": "RHC", "rx.pol_rx_state": "RHC"})
    f = _ids(st, "B5")
    assert f["L-ZERO-ECHO-PLF"].status == "REFUSED" and f["L-ZERO-ECHO-PLF"].parameter == "pol_factor" and "rx.pol_rx_state" in f["L-ZERO-ECHO-PLF"].controls
    assert L.validate(st).blocks["B5"].status == "REFUSED"
    ok = L.set_field(st, "rx.pol_rx_state", "LHC")                   # opposite sense: matched after the odd-bounce reversal
    f = _ids(ok, "B5")
    assert "L-ZERO-ECHO-PLF" not in f and f["L-POLARIZATION-STATES"].status == "MODEL" and L.validate(ok).blocks["B5"].status == "MODEL"
    assert L.effective_plf(ok.rx) == 1.0 and L.effective_plf(st.rx) == 0.0
    # the scalar factor is IGNORED by the states model (inactive), and a scalar 0 is no longer a finding there
    assert L.effective_plf(L.set_field(ok, "rx.pol_factor", 0.0).rx) == 1.0 and "L-ZERO-ECHO-PLF" not in _ids(L.set_field(ok, "rx.pol_factor", 0.0), "B5")
    # crossed linear states: PLF = cos^2(90 deg) = 3.7e-33 <= polarization._TOL: zero within the module's float64 tolerance
    cross = L.set_fields(LAB, {"rx.polarization_model": "states", "rx.pol_rx_angle_deg": 90.0})
    assert 0.0 < L.effective_plf(cross.rx) <= POL._TOL and "L-ZERO-ECHO-PLF" in _ids(cross, "B5")


def test_one_zero_echo_rule_for_the_effective_plf_of_both_models():
    """C1 fix sci-C1-R05: the scalar and the derived PLF are refused by the SAME threshold PLF_ZERO_ABS = (8 eps)^2 (DERIVED in lab_core: the rounding floor of a computed coupling
    |<w, S a>| <= 8 eps), not by 'exactly 0' for one and the engine-private polarization._TOL = 1e-12 for the other."""
    eps = 2.0 ** -52
    assert L.PLF_ZERO_ABS == (8.0 * eps) ** 2
    # a genuinely nonzero derived link (cos^2(89.99999999 deg) = 3.05e-20, closed form) is NOT zero: accepted (it was refused under the 1e-12 threshold)
    near = L.set_fields(LAB, {"rx.polarization_model": "states", "rx.pol_rx_angle_deg": 89.99999999})
    plf = L.effective_plf(near.rx)
    # DERIVED rel 1e-4: near pi/2 the rounding of the angle x (<= 2 u x = 3.5e-16 rad) moves cos x = 1.75e-10 by a relative 2e-6, so PLF = cos^2 by <= 4e-6 (x 25 margin)
    assert plf == pytest.approx(math.cos(math.radians(89.99999999)) ** 2, rel=1e-4) and plf > L.PLF_ZERO_ABS
    assert "L-ZERO-ECHO-PLF" not in _ids(near, "B5") and L.validate(near).blocks["B5"].status == "MODEL"
    # the same value entered as the scalar is judged the same way, and so is a value below the floor in either model
    assert "L-ZERO-ECHO-PLF" not in _ids(L.set_field(LAB, "rx.pol_factor", plf), "B5")
    for v in (0.0, 1.0e-31, L.PLF_ZERO_ABS):
        f = _ids(L.set_field(LAB, "rx.pol_factor", v), "B5")
        assert f["L-ZERO-ECHO-PLF"].status == "REFUSED" and f["L-ZERO-ECHO-PLF"].parameter == "pol_factor", v
    assert "L-ZERO-ECHO-PLF" not in _ids(L.set_field(LAB, "rx.pol_factor", 2.0 * L.PLF_ZERO_ABS), "B5")


PENDING_ROT = "L-BORESIGHT-ROTATION-PENDING"


def test_a_rotated_boresight_is_released_now_that_the_display_consumers_are_rotation_aware():
    """C1 fix sci-C1-R01, round 2 refused a rotated boresight by name (L-BORESIGHT-ROTATION-PENDING) while consumers outside C1 rebuilt the UNROTATED antenna. C2a / C2b made them
    rotation-aware and C3 released the rotation (build_lab/C3/IMPLEMENTATION_NOTES.md; this test was changed under the gap-pin exception, line by line there). Hand-written
    expectations: no block carries the (removed) refusal; with every target inside the rotated antennas the statuses are those of the identity orientation; an inactive (pattern
    'none') boresight stays inert."""
    assert L.BORESIGHT_ROTATION_RELEASED is True                                           # released together with rotation-aware consumers (C3)
    base = L.set_fields(LAB, {"tx.pattern": "rectangular_aperture", "rx.pattern": "circular_aperture"})
    rep0 = L.validate(base)
    # transmit side (azimuth alone, elevation alone) and receive side: no refusal, the identity statuses (t1 at 0 / 0 stays inside the rotated front half-space)
    for path, val in (("tx.boresight_azimuth_deg", 30.0), ("tx.boresight_elevation_deg", 5.0), ("rx.boresight_azimuth_deg", -7.0), ("rx.boresight_elevation_deg", -3.0)):
        s = L.set_field(base, path, val)
        assert all(PENDING_ROT not in _ids(s, b) for b in BLK), path
        assert {b: L.validate(s).blocks[b].status for b in BLK} == {b: rep0.blocks[b].status for b in BLK}, path
    # an INACTIVE boresight (pattern 'none') is inert: not refused, statuses unchanged
    inert = L.set_fields(LAB, {"tx.boresight_azimuth_deg": 30.0, "rx.boresight_azimuth_deg": 30.0})
    assert all(PENDING_ROT not in _ids(inert, b) for b in ("B2", "B4", "B5"))
    assert {b: L.validate(inert).blocks[b].status for b in BLK} == {b: L.validate(LAB).blocks[b].status for b in BLK}
    both = L.set_fields(base, {"tx.boresight_azimuth_deg": 10.0, "rx.boresight_azimuth_deg": -6.0})
    assert all(PENDING_ROT not in _ids(both, b) for b in BLK)
    assert {b: L.validate(both).blocks[b].status for b in BLK} == {b: rep0.blocks[b].status for b in BLK}


@pytest.mark.parametrize("side,pred,block,bore_az,t_az,off_deg,inside", [
    ("rx", "V5-DIRECTION", "B5", 60.0, 100.0, 40.0, True),     # the reviewer's residual case: radar-frame |az| 100 > 90, but 40 deg off the rotated boresight
    ("tx", "V4-DIRECTION", "B2", 60.0, 100.0, 40.0, True),
    ("rx", "V5-DIRECTION", "B5", -30.0, 70.0, 100.0, False),   # the opposite disagreement: radar-frame |az| 70 <= 90, but 100 deg off the rotated boresight
])
def test_the_rotated_direction_verdict_is_stated_and_the_unrotated_predicate_rows_gate_the_release(side, pred, block, bore_az, t_az, off_deg, inside):
    """C1 fix sci-C1-R01 residual (round 3). HISTORY: at C1 round 3 the cause lay outside C1: lab_text_b._direction_rows judged the RADAR-frame azimuth against the UNROTATED
    pattern (its reads omitted the boresight fields), so C1 made the refusal of the rotated configuration (a) state the rotation-aware verdict of every target and (b) declare the
    named predicate rows VOID. C2b has since made the rows rotation-aware and C3 released the rotation and removed that refusal (gap-pin change, build_lab/C3/IMPLEMENTATION_NOTES.md).
    ORACLE independent of lab_core: antenna_pattern built here directly (lambda = c / f0, PlacedAntenna(pattern, Orientation)) and the closed form off = |az_t - az_b| at
    elevation 0. RELEASE GATE (still enforced): the switch BORESIGHT_ROTATION_RELEASED may be on only while the ACTUAL lab_text_b verdict of the row agrees with the oracle (the
    rows read the boresight fields); the block is then runnable exactly when the target is inside the rotated antenna, so no row describes a wrong result."""
    tid = LAB.targets.enabled[0].id
    st = L.set_fields(LAB, {f"{side}.pattern": "rectangular_aperture", f"{side}.boresight_azimuth_deg": bore_az, f"targets[{tid}].azimuth_deg": t_az})
    blk = st.tx if side == "tx" else st.rx
    lam = st.propagation.c_mps / st.generator.f0_hz
    pat = AP.RectangularAperturePattern(blk.pattern_width_m, blk.pattern_height_m, lam)
    ori = AP.Orientation(math.radians(bore_az), 0.0, 0.0)
    u = AP.direction_from_angles(math.radians(t_az), 0.0)
    off = math.degrees(float(AP.PlacedAntenna(pat, ori).off_boresight_angle(u)))
    # DERIVED abs 1e-11 deg: acos of a dot product of unit vectors with <= 4 eps rounding, divided by sin(off) >= sin(40 deg): <= 1.4e-15 rad = 8e-14 deg (x 100 margin)
    assert off == pytest.approx(off_deg, abs=1e-11)
    assert bool(pat.is_valid_direction(ori.to_antenna_frame(u))) is inside and inside is (off_deg < 90.0)
    # (1) lab_core's rotation-aware rule agrees with the oracle
    f = _ids(st, block)
    assert ("L-PATTERN-DIRECTION" in f) is (not inside)
    # (2) C3: the refusal that stated the verdict and voided the rows is removed with the release (gap-pin change, build_lab/C3/IMPLEMENTATION_NOTES.md)
    assert PENDING_ROT not in f
    # (3) the release gate, read from the ACTUAL lab_text_b output (block of the predicate: V4-* in B4, V5-* in B5): the rows ARE rotation-aware, the switch is on, and the block
    # is runnable exactly when the target is inside the rotated antenna (the rotation-aware L-PATTERN-DIRECTION rule alone decides)
    res = {p.pid: p for p in TB.evaluate_validity(pred[:2].replace("V", "B"), st)}[pred]
    row = {r.subject: r for r in res.rows}[f"{tid}/{side}"]
    rotation_aware = f"{side}.boresight_azimuth_deg" in res.reads and (row.status == "OK") is inside
    assert rotation_aware and L.BORESIGHT_ROTATION_RELEASED is True
    assert L.validate(st).blocks[block].runnable is inside


VOID_ROWS = "L-BORESIGHT-ROWS-VOID"


@pytest.mark.parametrize("mode", ["integrated", "isolated"])
def test_the_panel_block_shows_a_rotation_aware_tx_row_and_no_void_statement_after_the_release(mode):
    """C1 fix sci-C1-R01 residual (round 4) added the INFORMATIONAL L-BORESIGHT-ROWS-VOID to B4 because the '<id>/tx' row of its panel (lab_text_b V4-DIRECTION) judged the UNROTATED
    pattern. C2b made the row rotation-aware (isolated mode: NOT_EVALUATED, the block runs on the CANONICAL tx), and C3 released the rotation and removed the statement (gap-pin change,
    build_lab/C3/IMPLEMENTATION_NOTES.md). Reviewer's probe: tx rectangular, boresight 60, t1 az 100. ORACLE independent of lab_core: antenna_pattern built here (lambda = c / f0),
    closed form off = |100 - 60| = 40 deg (inside). Hand-written expectations of the row and of the block statuses in each mode."""
    tid = LAB.targets.enabled[0].id
    base = dataclasses.replace(LAB, mode=mode)
    st = L.set_fields(base, {"tx.pattern": "rectangular_aperture", "tx.boresight_azimuth_deg": 60.0, f"targets[{tid}].azimuth_deg": 100.0})
    unrot = L.set_field(st, "tx.boresight_azimuth_deg", 0.0)
    lam = st.propagation.c_mps / st.generator.f0_hz
    pat = AP.RectangularAperturePattern(st.tx.pattern_width_m, st.tx.pattern_height_m, lam)
    ori = AP.Orientation(math.radians(60.0), 0.0, 0.0)
    u = AP.direction_from_angles(math.radians(100.0), 0.0)
    # DERIVED abs 1e-11 deg (same bound as the round-3 test: acos rounding / sin(40 deg))
    assert math.degrees(float(AP.PlacedAntenna(pat, ori).off_boresight_angle(u))) == pytest.approx(40.0, abs=1e-11)
    assert bool(pat.is_valid_direction(ori.to_antenna_frame(u))) is True
    rep = L.validate(st)
    assert rep.blocks["B2"].status == "MODEL" and rep.blocks["B2"].runnable and PENDING_ROT not in _ids(st, "B2")
    # the row the panel actually shows (lab_text_b): rotation-aware
    res = {p.pid: p for p in TB.evaluate_validity("B4", st)}["V4-DIRECTION"]
    row = {r.subject: r for r in res.rows}[f"{tid}/tx"]
    assert "tx.boresight_azimuth_deg" in res.reads
    if mode == "isolated":
        assert L.default_state(st.scale).tx.pattern == "none"                                 # isolated B4 runs on the canonical tx (pattern 'none')
        assert row.status == "NOT_EVALUATED" and "CANONICAL tx block" in row.note
        assert rep.blocks["B4"].runnable and rep.blocks["B4"].status == L.validate(unrot).blocks["B4"].status
    else:
        assert row.status == "OK" and row.value == pytest.approx(40.0, abs=1e-11)             # the antenna-frame azimuth (DERIVED bound as above)
        # the oscillating default target: N-OSC-BOUND; the UNROTATED antenna would refuse t1 (|100| > 90) and block B4 behind B2
        assert rep.blocks["B4"].runnable and rep.blocks["B4"].status == "DERIVED_CONDITIONAL"
        assert L.validate(unrot).blocks["B2"].status == "REFUSED" and not L.validate(unrot).blocks["B4"].runnable
    # the statement is gone everywhere (the row it voided is correct now), and a rotated rx is no longer refused
    assert all(VOID_ROWS not in _ids(st, b) for b in BLK)
    assert all(VOID_ROWS not in _ids(unrot, b) for b in BLK)
    rx = L.set_fields(base, {"rx.pattern": "rectangular_aperture", "rx.boresight_azimuth_deg": 60.0})
    assert all(VOID_ROWS not in _ids(rx, b) and PENDING_ROT not in _ids(rx, b) for b in BLK)
    # option_status of the boresight field: the target stays inside the rotated antenna, nothing involves the field
    assert L.option_status(unrot, "tx.boresight_azimuth_deg", 60.0) == ("SUPPORTED", "")


def test_the_post_sections_state_the_evaluated_topology_without_moving_the_status():
    """C1 fix sci-C1-R07, round 2 added the INFORMATIONAL L-IF-POST-DESCRIPTION because the scope-7 texts omitted the post sections. C2c fixed those texts (lab_compute_c) and C3 removed
    the obsolete finding (gap-pin change, build_lab/C3/IMPLEMENTATION_NOTES.md; the texts are checked in tests/test_lab_c3_release.py). Kept: the post sections never move the B7
    status or its findings, and the evaluated topology is IFParams.topology."""
    on = L.set_field(SCALED, "if_chain.enabled", True)
    assert "L-IF-POST-DESCRIPTION" not in _ids(on, "B7")
    for n in (1, 3):
        s = L.set_field(on, "if_chain.post_sections", n)
        assert "L-IF-POST-DESCRIPTION" not in _ids(s, "B7") and f"amplifier -> LPF -> {n} x post LPF" in s.if_chain.topology
        assert set(_ids(s, "B7")) == set(_ids(on, "B7"))
        assert L.validate(s).blocks["B7"].status == L.validate(on).blocks["B7"].status
    # inactive post sections (IF chain disabled): nothing stated
    off = L.set_field(L.set_fields(SCALED, {"if_chain.enabled": True, "if_chain.post_sections": 2}), "if_chain.enabled", False)
    assert off.if_chain.post_sections == 2 and "L-IF-POST-DESCRIPTION" not in _ids(off, "B7")


@pytest.mark.parametrize("edits,rule,param", [
    ({"mixer.model": "conversion_gain", "mixer.feedthrough_enabled": True, "mixer.feed_source": "lo"}, "L-LEAKAGE-LO-FEED-MODEL", "leakage"),
    ({"mixer.architecture": "real", "mixer.leak_mechanism": "lo_self_mixing", "mixer.leak_lo_port": "q"}, "L-LEAKAGE-Q-PORT-REAL", "leakage"),
    ({"mixer.feedthrough_enabled": True, "mixer.feed_source": "rf", "mixer.noise_mode": "rf", "mixer.noise_stage4_budget": True, "rx.noise_enabled": True},
     "L-LEAKAGE-RF-FEED-NOISE", "leakage"),
    ({"mixer.leak_mechanism": "lo_self_mixing", "mixer.lo_delay_s": 0.6, "mixer.leak_delay_s": 0.5}, "L-LEAKAGE-DELAY", "delay_s"),
])
def test_leakage_combinations_the_engine_refuses_are_refused_by_name(edits, rule, param):
    st = L.set_fields(SCALED, dict(edits, **{"mixer.leakage_enabled": True}))
    f = _ids(st, "B6")
    assert f[rule].status == "REFUSED" and f[rule].parameter == param and set(f[rule].controls) <= set(L.field_registry(st))
    assert L.validate(st).blocks["B6"].status == "REFUSED"


def test_leakage_alone_is_a_model_and_the_feedthrough_in_the_difference_channel_is_stated():
    st = L.set_fields(LAB, {"mixer.leakage_enabled": True, "mixer.feedthrough_enabled": True})
    f = _ids(st, "B6")
    assert f["L-LEAKAGE-ASSUMED"].status == "MODEL" and f["L-LEAKAGE-FEED-DIFFERENCE"].informational
    assert L.validate(st).blocks["B6"].status == "MODEL"


def test_a_rotated_pattern_judges_the_target_direction_in_the_antenna_frame():
    """Front half-space of the rotated antenna: a target at azimuth 0 is inside for a boresight at 60 deg (angle 60 < 90) and outside for 100 deg (closed form: angle 100 > 90)."""
    base = L.set_fields(LAB, {"tx.pattern": "circular_aperture"})
    assert "L-PATTERN-DIRECTION" not in _ids(L.set_field(base, "tx.boresight_azimuth_deg", 60.0), "B2")
    bad = _ids(L.set_field(base, "tx.boresight_azimuth_deg", 100.0), "B2")["L-PATTERN-DIRECTION"]
    assert bad.status == "REFUSED" and bad.parameter == "direction" and "tx.boresight_azimuth_deg" in bad.controls
    rx = L.set_fields(LAB, {"rx.pattern": "rectangular_aperture", "rx.boresight_elevation_deg": -89.0, "targets[t1].elevation_deg": 5.0})     # 94 deg apart
    assert "L-PATTERN-DIRECTION" in _ids(rx, "B5") and "L-PATTERN-DIRECTION" in _ids(rx, "B4")


# ------------------------------------------------------------------------------------------------ hashes and invalidation
def test_neutral_values_leave_every_hash_unchanged_and_any_other_value_moves_the_expected_blocks():
    for mode in ("integrated", "isolated"):
        s = T.two_target_state(mode)
        on = L.set_fields(s, {"tx.pattern": "circular_aperture", "rx.pattern": "circular_aperture", "if_chain.enabled": True})
        # the neutral values written explicitly do not move a hash (pre-C1 identity)
        neutral = {"tx.line_loss_db": 0.0, "tx.boresight_azimuth_deg": 0.0, "rx.boresight_elevation_deg": 0.0, "rx.polarization_model": "scalar",
                   "mixer.leakage_enabled": False, "if_chain.post_sections": 0}
        assert L.block_hashes(L.set_fields(on, neutral)) == L.block_hashes(on)
        for path, val in (("tx.line_loss_db", 3.0), ("tx.boresight_azimuth_deg", 10.0), ("rx.boresight_azimuth_deg", -7.0), ("rx.polarization_model", "states"),
                          ("mixer.leakage_enabled", True), ("if_chain.post_sections", 2)):
            attr = path.split(".")[0]
            want = INVALIDATES[attr][0 if mode == "integrated" else 1]
            assert L.changed_blocks(on, L.set_field(on, path, val)) == want, (mode, path)


def test_the_polarization_states_reach_the_echo_blocks_and_the_scalar_is_ignored_there():
    s = L.set_fields(T.two_target_state(), {"rx.polarization_model": "states", "rx.pol_tx_state": "RHC", "rx.pol_rx_state": "LHC"})
    assert L.changed_blocks(s, L.set_field(s, "rx.pol_rx_state", "linear")) == BLK[3:]
    assert L.changed_blocks(s, L.set_field(s, "rx.pol_factor", 0.3)) == ()                  # inactive: no false stale
    assert L.changed_blocks(s, L.set_field(s, "rx.pol_tx_angle_deg", 30.0)) == ()           # the angle of a circular state is inactive


def test_isolated_studied_block_reaches_downstream_for_c1_fields():
    s = dataclasses.replace(T.two_target_state("isolated"), active_block="B2")
    on = L.set_field(s, "tx.pattern", "circular_aperture")
    assert L.changed_blocks(on, L.set_field(on, "tx.boresight_azimuth_deg", 5.0)) == BLK[1:]
    assert L.invalidated_blocks("tx.boresight_azimuth_deg", "isolated", "B2") == BLK[1:]
    s6 = dataclasses.replace(T.two_target_state("isolated"), active_block="B6")
    assert L.changed_blocks(s6, L.set_field(s6, "mixer.leakage_enabled", True)) == BLK[5:]


# ------------------------------------------------------------------------------------------------ serialization, presets
def test_round_trip_of_a_state_with_every_c1_field_away_from_its_default():
    st = L.set_fields(T.two_target_state(), {
        "tx.line_loss_db": 1.5, "tx.pattern": "rectangular_aperture", "tx.boresight_azimuth_deg": 3.0, "tx.boresight_elevation_deg": -2.0,
        "rx.pattern": "circular_aperture", "rx.boresight_azimuth_deg": -4.0, "rx.boresight_elevation_deg": 1.0, "rx.polarization_model": "states",
        "rx.pol_tx_state": "linear", "rx.pol_tx_angle_deg": 30.0, "rx.pol_rx_state": "linear", "rx.pol_rx_angle_deg": -15.0,
        "mixer.leakage_enabled": True, "mixer.leak_mechanism": "lo_self_mixing", "mixer.leak_amplitude_v": 0.02, "mixer.leak_phase_rad": -1.0, "mixer.leak_delay_s": 2.0e-6,
        "mixer.leak_lo_port": "q", "mixer.feedthrough_enabled": True, "mixer.feed_source": "rf", "mixer.feed_voltage_ratio": 0.5, "mixer.feed_phase_rad": 0.25,
        "if_chain.enabled": True, "if_chain.post_sections": 2})
    back = L.LabState.from_json(st.to_json())
    assert back == st and L.block_hashes(back) == L.block_hashes(st)
    d = json.loads(st.to_json())
    assert d["blocks"]["tx"]["line_loss_db"] == 1.5 and d["blocks"]["if_chain"]["post_sections"] == 2            # complete documents: every field is written
    flat = L.to_flat(st)
    assert flat["mixer.leak_lo_port"] == "q" and flat["rx.pol_rx_angle_deg"] == -15.0


@pytest.mark.parametrize("name", L.preset_names())
def test_every_preset_loads_with_neutral_c1_values(name):
    s = L.preset_state(name)
    assert s.tx.line_loss_db == 0.0 and s.rx.polarization_model == "scalar" and not s.mixer.leakage_enabled and s.if_chain.post_sections == 0
    assert (s.tx.boresight_azimuth_deg, s.tx.boresight_elevation_deg, s.rx.boresight_azimuth_deg, s.rx.boresight_elevation_deg) == (0.0, 0.0, 0.0, 0.0)
    assert L.LabState.from_json(s.to_json()) == s


# ------------------------------------------------------------------------------------------------ cost class
def test_the_cost_class_is_unaffected_by_the_c1_fields_except_the_post_sections():
    base = L.set_field(SCALED, "if_chain.enabled", True)
    ref = L.cost_table(base)
    for path, val in (("tx.line_loss_db", 6.0), ("rx.polarization_model", "states"), ("mixer.leakage_enabled", True)):
        assert L.cost_table(L.set_field(base, path, val)) == ref, path
    for n in (1, 3):
        s = L.set_field(base, "if_chain.post_sections", n)
        for b in ("B7", "B8", "B9"):
            # the IF part of the estimate grows by (1 + k N), k = lab_core._COST_IF_POST_SECTION_FACTOR (EMPIRICAL, build_lab/C1/measure_post_cost.py); nothing else changes
            assert L.cost_estimate_s(b, s) > ref[b]["estimate_s"]
        for b in BLK[:6]:
            assert L.cost_estimate_s(b, s) == ref[b]["estimate_s"]


def test_the_post_section_cost_factor_applies_to_the_if_part_only():
    """C1 fix sci-C1-R04: the exact SHAPE of the estimate. The IF part is t_IF = cost(B7) - cost(B6) at N = 0 (B6 has no IF chain); with N sections only that part is multiplied by
    (1 + k N): cost_b(N) - cost_b(0) = k N t_IF for B7, B8, B9 (k = lab_core._COST_IF_POST_SECTION_FACTOR, EMPIRICAL; the shape is the claim tested). DERIVED atol = 8 eps x cost_b(N):
    each side is <= 4 correctly rounded additions / products of terms <= cost_b(N)."""
    eps = 2.0 ** -52
    base = L.set_field(SCALED, "if_chain.enabled", True)
    t_if = L.cost_estimate_s("B7", base) - L.cost_estimate_s("B6", base)
    assert t_if > 0.0
    k = L._COST_IF_POST_SECTION_FACTOR
    for n in (1, 2, 3):
        s = L.set_field(base, "if_chain.post_sections", n)
        for b in ("B7", "B8", "B9"):
            got = L.cost_estimate_s(b, s) - L.cost_estimate_s(b, base)
            assert got == pytest.approx(k * n * t_if, rel=0, abs=8 * eps * L.cost_estimate_s(b, s)), (n, b)


# ------------------------------------------------------------------------------------------------ acquisition editors (scope 9)
def test_acquisition_view_closed_forms():
    v = L.acquisition_view(LAB)                                  # lab-class sawtooth: f_s 2 kHz, Tc 20 ms, no idle, n 50000
    assert v["samples_per_chirp"] == 2000.0 * 0.02 and v["samples_per_repetition"] == 2000.0 * 0.02
    assert v["duration_s"] == 50000 / 2000.0 and v["chirp_repetitions"] == 50000 / 40.0 and v["whole_repetitions"] == 1250
    assert v["resolution_hz"] == 2000.0 / 50000 and v["authoritative"] == ("record.fs_hz", "record.n_samples") and "zero padding" in v["note"]
    tri = L.acquisition_view(L.set_field(LAB, "generator.kind", "triangle"))
    assert tri["samples_per_chirp"] == 40.0 and tri["samples_per_repetition"] == 80.0           # T_rep = 2 Tc
    cw = L.acquisition_view(L.preset_state("ref_cw_iq_single_lab_noif"))
    assert cw["samples_per_chirp"] is None and cw["chirp_repetitions"] is None and cw["duration_s"] == 1000 / 40.0


def test_set_acquisition_writes_the_authoritative_record_fields_exactly():
    s = L.set_acquisition(LAB, samples_per_chirp=80)
    assert s.record.fs_hz == 4000.0 and s.record.n_samples == LAB.record.n_samples          # f_s = M / Tc; n kept (the duration halves: stated)
    s = L.set_acquisition(LAB, samples_per_chirp=80, n_chirps=100)
    assert (s.record.fs_hz, s.record.n_samples) == (4000.0, 8000)                         # n = K f_s T_rep = 100 x 80
    assert L.acquisition_view(s)["chirp_repetitions"] == 100.0
    s = L.set_acquisition(LAB, duration_s=2.5)
    assert (s.record.fs_hz, s.record.n_samples) == (2000.0, 5000)
    assert L.set_acquisition(LAB) is LAB
    # the editors write fields only: the changed blocks are those of record.* (the shared time base)
    assert L.changed_blocks(LAB, L.set_acquisition(LAB, n_chirps=10)) == BLK[2:]


@pytest.mark.parametrize("kw,param", [({"duration_s": 1.0e-4 + 1.0e-9}, "duration_s"), ({"n_chirps": 3, "duration_s": 1.0}, "n_chirps"), ({"samples_per_chirp": 40.5}, "samples_per_chirp"),
                                      ({"samples_per_chirp": 0}, "samples_per_chirp"), ({"n_chirps": True}, "n_chirps"), ({"duration_s": -1.0}, "duration_s"),
                                      ({"samples_per_chirp": 7, "n_chirps": 1}, "record.n_samples"), ({"duration_s": 1.0e-3}, "record.n_samples"),
                                      ({"n_chirps": 1}, "n_chirps")])
def test_set_acquisition_refuses_by_name_what_cannot_be_met_exactly(kw, param):
    # the last case: a sawtooth with an idle time of 1.3 ms: n = 1 x 2000 Hz x 21.3 ms = 42.6 samples, not an integer (refused, never rounded)
    st = L.set_field(LAB, "generator.idle_s", 1.3e-3) if kw == {"n_chirps": 1} else LAB
    with pytest.raises(L.LabRefusal) as e:
        L.set_acquisition(st, **kw)
    assert e.value.parameter == param


def test_the_exactness_tolerance_is_derived_and_refuses_genuinely_non_integer_requests():
    """C1 fix sci-C1-R03: _ACQ_INTEGER_RTOL = 8 eps (DERIVED in lab_core: <= 3 decimal inputs and <= 4 correctly rounded operations, first order 7 u, doubled). At the boundary:
    a request whose exact decimal product IS an integer but whose float64 product is not (2.3 s x 3000 Hz = 6899.999999999999, 0.59 eps off) is met; a request 1e-12 or 5e-10
    relative off an integer (accepted silently by the former 1e-9) is refused by name, never rounded."""
    eps = 2.0 ** -52
    assert L._ACQ_INTEGER_RTOL == 8.0 * eps
    s3k = L.set_field(LAB, "record.fs_hz", 3000.0)
    assert 2.3 * 3000.0 != 6900.0                                                         # the float product carries a rounding (the case is not vacuous)
    assert L.set_acquisition(s3k, duration_s=2.3).record.n_samples == 6900
    for st, d in ((LAB, 2.5 * (1.0 + 1.0e-12)), (L.set_field(LAB, "record.fs_hz", 1000.0), 1000.0000005)):
        with pytest.raises(L.LabRefusal) as e:
            L.set_acquisition(st, duration_s=d)
        assert e.value.parameter == "duration_s", d


def test_samples_per_chirp_refers_to_the_ramp_not_the_repetition_with_an_idle_time():
    """C1 fix sci-C1-R04: a sawtooth with an idle time (Tc 20 ms, idle 5 ms, T_rep 25 ms): samples per chirp = f_s Tc, per repetition f_s T_rep; the editor sets f_s = M / Tc (not
    M / T_rep), and n_chirps K counts chirp periods Tc + idle: n = K f_s T_rep. Closed forms; DERIVED rel 4 eps (T_rep = Tc + idle and one product)."""
    eps = 2.0 ** -52
    st = L.set_field(LAB, "generator.idle_s", 5.0e-3)
    v = L.acquisition_view(st)
    assert v["samples_per_chirp"] == 2000.0 * 0.02 == 40.0 and v["samples_per_repetition"] == pytest.approx(50.0, rel=4 * eps)
    s = L.set_acquisition(st, samples_per_chirp=80)
    assert s.record.fs_hz == 80 / 0.02 == 4000.0                                          # M / Tc (M / T_rep would be 3200 Hz)
    s = L.set_acquisition(st, samples_per_chirp=80, n_chirps=4)
    assert (s.record.fs_hz, s.record.n_samples) == (4000.0, 400)                           # 4 chirp periods x 4000 Hz x 25 ms
    assert L.acquisition_view(s)["chirps_in_record"] == pytest.approx(4.0, rel=4 * eps)


def test_a_triangle_chirp_is_one_ramp_and_n_chirps_counts_ramps():
    """C1 fix sci-C1-R06: 'chirp' means the same thing in the whole editor. A triangle repetition (T_rep = 2 Tc) holds TWO chirps (up and down ramp): samples_per_chirp M = f_s Tc
    and n_chirps K give n = K x M (K ramps), and the view names chirps and repetitions separately."""
    tri = L.set_field(LAB, "generator.kind", "triangle")
    s = L.set_acquisition(tri, samples_per_chirp=50, n_chirps=4)
    assert (s.record.fs_hz, s.record.n_samples) == (2500.0, 200)                           # 50 / 20 ms; 4 ramps x 50 samples (not 8 ramps = 400)
    v = L.acquisition_view(s)
    assert v["chirps_per_repetition"] == 2 and v["t_chirp_period_s"] == 0.02 and v["samples_per_chirp_period"] == 50.0
    assert v["chirps_in_record"] == 4.0 and v["chirp_repetitions"] == 2.0 and v["samples_per_repetition"] == 100.0
    assert set(L.ACQUISITION_LABELS) <= set(v) and v["labels"] is L.ACQUISITION_LABELS
    assert "2 chirps" in v["labels"]["chirp_repetitions"] and "CHIRPS" in v["labels"]["chirps_in_record"]
    saw = L.acquisition_view(LAB)                                                          # sawtooth / SFCW: one chirp per repetition
    assert saw["chirps_per_repetition"] == 1 and saw["chirps_in_record"] == saw["chirp_repetitions"]
    assert L.acquisition_view(L.preset_state("ref_cw_iq_single_lab_noif"))["chirps_in_record"] is None


def test_set_acquisition_needs_a_chirp_for_chirp_quantities():
    cw = L.preset_state("ref_cw_iq_single_lab_noif")
    for kw in ({"samples_per_chirp": 10}, {"n_chirps": 10}):
        with pytest.raises(L.LabRefusal) as e:
            L.set_acquisition(cw, **kw)
        assert e.value.parameter == "generator.kind"
    assert L.set_acquisition(cw, duration_s=30.0).record.n_samples == 1200
