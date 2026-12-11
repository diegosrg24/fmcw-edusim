"""A0b - the control factory of fmcwsim/lab_ui.py in-process (widgets are real ipywidgets objects; no kernel): ControlSpec <-> field registry for EVERY field, the widget ->
LabState -> invalidation chain for EVERY field in both modes, refusals, inactive fields, option labels. The kernel and browser tests repeat the key paths in a real kernel / frontend.
Oracles: lab_core's own registry and the independent hashing oracle of tests/test_lab_core_common.py."""
import dataclasses
import math

import pytest

from test_lab_core_common import EXTRA_ON_ACTIVATE, activate, change_value, expected_changed, two_target_state
from test_lab_ui_common import L, U, make_ctrl

BASE = two_target_state()
REG = L.field_registry(BASE)


def _meta(path):
    if path.startswith("targets["):
        return L.TargetSpec.specs()[path.split(".")[-1]]
    head, name = path.split(".")
    return (L.RecordParams if head == "record" else L.BLOCK_CLASSES[head]).specs()[name]


# ---------------------------------------------------------------------------------------------------------------- spec <-> registry
@pytest.mark.parametrize("path", sorted(REG))
def test_control_spec_mirrors_the_field_registry(path):
    info, spec = REG[path], U.control_spec(path, BASE)
    assert (spec.unit, spec.lo, spec.hi, spec.block, spec.fmcw, spec.when, spec.local, spec.display_only, spec.optional) == (
        info.unit, info.lo, info.hi, info.block, info.fmcw, info.when, info.local, info.display_only, info.optional)
    assert spec.tooltip == info.doc and spec.choices == info.choices
    assert spec.invalidates_integrated == info.invalidates_integrated == L.invalidated_blocks(path, "integrated")
    assert spec.invalidates_isolated == info.invalidates_isolated == L.invalidated_blocks(path, "isolated")
    assert spec.invalidates("integrated") == spec.invalidates_integrated and spec.invalidates("isolated") == spec.invalidates_isolated
    want = "choice" if info.choices else {"bool": "toggle", "int": "int", "float": "float", "str": "text"}[info.kind]
    assert spec.kind == want
    if spec.kind == "float":                                   # display unit = engineering prefix of the default, scale = the exact power of ten
        assert math.isclose(spec.scale, 10.0 ** round(math.log10(spec.scale)), rel_tol=1e-12)
        if spec.unit in ("rad", "deg", "dB", "dBi", "ohm", "1") or "^" in spec.unit:
            assert spec.scale == 1.0


def test_control_spec_refuses_unknown_paths_by_name():
    for bad in ("generator.nope", "nope.x", "targets[zz].range_m", "targets[t1].nope", "record.nope", ""):
        with pytest.raises(L.LabRefusal) as e:
            U.control_spec(bad, BASE)
        assert e.value.parameter in (bad, "changed_field") or bad in str(e.value)


def test_meta_controls_mode_scale_name():
    m = U.control_spec("mode")
    assert m.kind == "choice" and m.choices == L.MODES and m.widget == "toggle_buttons" and m.meta
    assert U.control_spec("scale").choices == L.SCALES
    assert U.control_spec("name").kind == "text"
    assert m.invalidates_integrated == L.BLOCKS and U.control_spec("name").invalidates_integrated == ()


def test_display_units_are_engineering_prefixes_of_the_default():
    s = U.control_spec("generator.f0_hz")
    assert (s.display_unit, s.scale) == ("GHz", 1e9) and "[GHz]" in s.label
    s = U.control_spec("generator.bandwidth_hz")
    assert (s.display_unit, s.scale) == ("MHz", 1e6)
    s = U.control_spec("generator.chirp_s")
    assert (s.display_unit, s.scale) == ("ms", 1e-3)
    s = U.control_spec("generator.f0_hz", display_unit="Hz", scale=1.0)
    assert (s.display_unit, s.scale) == ("Hz", 1.0)


# ---------------------------------------------------------------------------------------------------------------- every control round-trips
@pytest.mark.parametrize("state_name", ["lab_class_example", "scaled_educational", "preset"])
def test_every_control_round_trips_without_moving_a_hash(state_name):
    st = {"lab_class_example": BASE, "scaled_educational": two_target_state(scale="scaled_educational"),
          "preset": L.preset_state(L.reference_preset_names()[7])}[state_name]
    c = make_ctrl(st)
    n0 = c.count("change")
    for path in L.field_registry(st):
        if path.endswith(".id"):
            continue
        row = c.make_control(path)
        cur = L.get_field(c.state, path)
        wv = row.widget.value
        back = row.state_value()
        # the widget value is the 15-significant-digit display of the state value (presets hold 17-digit floats such as 3.0000000000000004)
        if cur is None:
            assert back is None and row.auto is not None and row.auto.value, path
        elif isinstance(cur, float):
            assert U.clean_float(back) == U.clean_float(cur), (path, cur, back)
        else:
            assert back == cur, (path, cur, back)
        c._widget_changed(row, wv)                              # re-sending what the widget shows (a user retyping the same value) must not move any hash
        assert c.state is st or c.state == st
    assert c.count("change") == n0
    assert all(U.tag_class(r.tag) in r.widget._dom_classes for r in c.rows.values())


# ---------------------------------------------------------------------------------------------------------------- widget -> state -> invalidation, every field
@pytest.mark.parametrize("mode", ["integrated", "isolated"])
def test_every_field_widget_change_reaches_the_state_and_invalidates_exactly_the_expected_blocks(mode):
    checked = 0
    for path in sorted(REG):
        if path.endswith(".id"):
            continue
        meta = _meta(path)
        st0 = dataclasses.replace(activate(BASE, path, meta), mode=mode)
        try:
            new = change_value(st0, path, meta)
        except AssertionError:
            continue
        v_new = L.get_field(new, path)
        if v_new is None:
            continue
        for k, val in EXTRA_ON_ACTIVATE.get((path.split(".")[0], path.split(".")[-1], v_new), {}).items():      # e.g. a periodic IF initial state needs its period
            st0 = L.set_field(st0, f"{path.split('.')[0]}.{k}", val)
        c = make_ctrl(st0)
        before = c.state
        row = c.make_control(path)
        wv = row.to_widget(v_new) if row.spec.kind == "float" else v_new
        n_ev = c.count("change")
        if row.auto is not None and row.auto.value:             # an optional field that is None: un-check 'auto' (the shown start value is used), then type the number
            row.auto.value = False
        row.widget.value = wv
        got = L.get_field(c.state, path)
        assert got == v_new or (isinstance(v_new, float) and math.isclose(got, v_new, rel_tol=1e-12)), (path, got, v_new)
        evs = [e for e in c.events if e[0] == "change"][n_ev:]
        union = tuple(b for b in L.BLOCKS if any(b in e[2] for e in evs))
        exact = L.changed_blocks(before, c.state)                       # the core's exact answer for the whole interaction
        assert set(exact) <= set(union) <= set(row.spec.invalidates(mode)), (path, mode, union, exact)
        assert union == exact or row.auto is not None, (path, mode, union, exact)       # one step: the UI reports exactly what moved (two steps only for an auto -> number field)
        assert c.report.certified is False
        checked += 1
    assert checked >= 100, checked


# ---------------------------------------------------------------------------------------------------------------- refusals, never silent
def test_out_of_bounds_value_is_refused_and_the_state_is_untouched():
    c = make_ctrl()
    row = c.make_control("generator.f0_hz")
    before = c.state
    row.widget.value = -1.0
    assert c.state is before
    assert row.error and "generator.f0_hz" in row.error
    assert "REFUSED" in row.chip.value and "generator.f0_hz" in row.chip.value
    assert row.widget.layout.border and "b3261e" in row.widget.layout.border
    assert c.events[-1][0] == "rejected" or c.events[-2][0] == "rejected"
    assert "REFUSED" in c.message.value
    row.widget.value = 2.2                                       # a valid value clears the error
    assert row.error == "" and not row.widget.layout.border and c.state.generator.f0_hz == 2.2e9


@pytest.mark.parametrize("path,value", [("tx.antenna_efficiency", 1.5), ("generator.sfcw_n_steps", 0), ("rx.f_ref_hz", 0.0), ("record.fs_hz", -5.0)])
def test_every_domain_refusal_is_reported_with_the_field_and_changes_nothing(path, value):
    c = make_ctrl(L.default_state())
    row = c.make_control(path)
    before = c.state
    row.widget.value = row.to_widget(value) if row.spec.kind == "float" else value
    assert c.state is before and row.error.startswith(path)


def test_cross_field_domain_refusal_names_the_field_and_does_not_clamp():
    c = make_ctrl(BASE)
    row = c.make_control("targets[t1].osc_amplitude_m")
    row.widget.value = 9.0 / row.spec.scale if row.spec.scale != 1 else 9.0       # amplitude larger than the mean range 1.5 m: R(t) would be negative
    assert c.state.targets.by_id("t1").osc_amplitude_m == 3.0e-3
    assert "osc_amplitude_m" in row.error


# ---------------------------------------------------------------------------------------------------------------- inactive fields and finding flags
def test_inactive_fields_are_disabled_with_the_reason_and_reenabled_when_active():
    c = make_ctrl(L.default_state())
    step = c.make_control("generator.sfcw_step_hz")
    kind = c.make_control("generator.kind")
    bw = c.make_control("generator.bandwidth_hz")
    assert step.widget.disabled and "inactive" in step.reason and "sfcw" in step.reason and "INFO" in step.chip.value
    assert not bw.widget.disabled and bw.reason == ""
    kind.widget.value = "sfcw"
    assert not step.widget.disabled and step.reason == ""
    assert bw.widget.disabled and "sawtooth" in bw.reason and "triangle" in bw.reason
    kind.widget.value = "cw"
    assert step.widget.disabled and bw.widget.disabled


def test_findings_flag_the_controls_with_the_project_status_vocabulary():
    c = make_ctrl(L.default_state())
    pat = c.make_control("tx.pattern")
    assert pat.flag_status == "" and pat.chip.value == ""                           # pattern 'none': factor 1, nothing modelled
    pat.widget.value = "rectangular_aperture"
    assert pat.flag_status == "MODEL" and "MODEL" in pat.chip.value                  # L-PATTERN-MODEL lists tx.pattern
    assert [f.status for f in c.report.by_id("L-PATTERN-MODEL")] == ["MODEL"]
    clutter = c.make_control("propagation.clutter")
    assert clutter.flag_status == "" and clutter.chip.value == ""
    clutter.widget.value = "requested"
    rep = L.validate(c.state)
    assert rep.status_of("B3") == "REFUSED"
    assert clutter.flag_status == "REFUSED" and "clutter" in clutter.reason and "REFUSED" in clutter.chip.value
    assert not clutter.widget.disabled                                               # flagged, not locked: the user can undo it
    assert c.report.disabled_controls().keys() == rep.disabled_controls().keys() and "propagation.clutter" in c.report.disabled_controls()
    clutter.widget.value = "none"
    assert clutter.flag_status == "" and clutter.chip.value == ""


def test_options_carry_their_option_status_label_and_raw_values():
    c = make_ctrl(L.default_state())
    row = c.make_control("propagation.clutter")
    labs = dict((v, lab) for lab, v in row.widget.options)
    assert labs["none"] == "none" and "[REFUSED]" in labs["requested"]
    assert L.option_status(c.state, "propagation.clutter", "requested")[0] == "REFUSED"
    assert row.widget.value == "none"
    row2 = c.make_control("propagation.delay_model")
    assert any("[" in lab for lab, v in row2.widget.options if v != "exact")        # first_order / stop_and_hop are refused by name
    assert row2.widget.value == "exact"


def test_reject_mode_rolls_the_widget_back_and_keeps_the_state():
    c = make_ctrl(L.default_state(), refusal_mode="reject")
    row = c.make_control("propagation.clutter")
    before = c.state
    row.widget.value = "requested"
    assert c.state is before and row.widget.value == "none"
    assert "REFUSED" in row.chip.value and any(e[0] == "rejected" for e in c.events)
    flag = make_ctrl(L.default_state(), refusal_mode="flag")
    r2 = flag.make_control("propagation.clutter")
    r2.widget.value = "requested"
    assert flag.state.propagation.clutter == "requested"
    with pytest.raises(L.LabRefusal):
        make_ctrl(refusal_mode="maybe")


# ---------------------------------------------------------------------------------------------------------------- meta controls
def test_mode_scale_name_controls_and_reset_and_presets():
    c = make_ctrl(L.default_state())
    mode = c.make_control("mode")
    mode.widget.value = "isolated"
    assert c.state.mode == "isolated"
    name = c.make_control("name")
    name.widget.value = "my lab"
    assert c.state.name == "my lab" and c.events[[e[0] for e in c.events].index("change", len([e for e in c.events if e[0] == "change"]) - 1)][2] == ()
    f0 = c.make_control("generator.f0_hz")
    f0.widget.value = 2.2
    assert c.state.generator.f0_hz == 2.2e9
    c.reset()
    assert c.state.generator == L.default_state().generator and c.state.mode == "isolated" and f0.widget.value == 2.1475
    scale = c.make_control("scale")
    scale.widget.value = "scaled_educational"
    assert c.state.scale == "scaled_educational" and c.state.propagation.c_mps == L.default_state("scaled_educational").propagation.c_mps and c.state.mode == "isolated"
    assert "default scene" in c.message.value
    name = L.reference_preset_names()[3]
    c.reset(name)
    assert c.state.generator == L.preset_state(name).generator and c.state.mode == "isolated"
    b = c.reset_button()
    b.click()                                                   # the reset keeps the mode and the scale of the (preset) state in force
    assert c.state.generator == L.default_state(c.state.scale).generator and c.state.mode == "isolated"


def test_tags_walk_and_find():
    c = make_ctrl()
    row = c.make_control("generator.f0_hz")
    panel = c.control_panel(["generator.kind", "tx.gain_db"])
    assert U.find_tagged(panel, "ctl:tx.gain_db") is c.widget_by_tag("ctl:tx.gain_db")
    assert U.find_tagged(panel, "ctl:nothing") is None
    assert row.widget in list(U.walk(row.box)) and len(list(U.walk(panel))) >= 8
    assert U.tag_class("ctl:targets[t1].range_m") == "lab-tag-ctl_targets_t1__range_m"


def test_target_angles_say_they_have_no_effect_until_an_antenna_pattern_is_selected():
    """ui-A0b-F09: the angles are ACTIVE controls (scope 4 draws them in the geometry view) but move no block hash while tx.pattern and rx.pattern are 'none': the control says so
    (an INFO chip and a tooltip), it is not disabled. The claim is checked against lab_core's own hashes."""
    c = make_ctrl(L.default_state())
    az, el = c.make_control("targets[t1].azimuth_deg"), c.make_control("targets[t1].elevation_deg")
    tx, rx = c.make_control("tx.pattern"), c.make_control("rx.pattern")
    for row in (az, el):
        assert "lab-chip-INFO" in row.chip.value and "no effect" in row.chip.value and "antenna factor" in row.chip.value
        assert not row.widget.disabled and row.reason == ""
    assert "no effect" in (az.widget.tooltip if "tooltip" in az.widget.trait_names() else az.widget.description_tooltip)
    for path, v in (("targets[t1].azimuth_deg", 30.0), ("targets[t1].elevation_deg", 12.0)):
        assert L.changed_blocks(c.state, L.set_field(c.state, path, v)) == ()           # the oracle of the note: no block hash moves
    tx.widget.value = "circular_aperture"
    for row in (az, el):
        assert "no effect" not in row.chip.value
    assert L.changed_blocks(c.state, L.set_field(c.state, "targets[t1].azimuth_deg", 30.0)) != ()
    tx.widget.value = "none"
    assert "no effect" in az.chip.value
    rx.widget.value = "circular_aperture"                                                # either pattern makes the angles matter
    assert "no effect" not in az.chip.value and L.changed_blocks(c.state, L.set_field(c.state, "targets[t1].azimuth_deg", 30.0)) != ()
    other = c.make_control("targets[t1].range_m")
    assert "no effect" not in other.chip.value
