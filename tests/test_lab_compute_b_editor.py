"""A1b -- the target-editor semantics of scope 4 (fmcwsim/lab_compute_b.py): independent addition, removal, enabling, disabling and editing of targets, and the reference scenarios of
ext_reference (the researcher's 0.2 Hz oscillation). Oracles: the per-target arrays of a second, independent run (a target is not changed by what happens to another one), lab_core.changed_blocks,
and ext_reference called directly. SYNTHETIC."""
import dataclasses

import numpy as np
import pytest

import test_lab_compute_b_common as K
from fmcwsim import ext_reference as er
from fmcwsim import lab_core as L
from fmcwsim import lab_compute_b as B

T = K.T


def rows(state):
    """The per-target arrays of the scope-4 / 5 results that must not depend on the OTHER targets: {target id: (echo amplitudes row, output peak voltage row, truth position row)}."""
    res = K.run6(state)
    b4, b5 = res["B4"], res["B5"]
    out = {}
    for i, t in enumerate(state.targets.enabled):
        out[t.id] = (np.array(b4.array("echo_amplitudes")[i]), np.array(b5.array("target_output_voltage_peak_v")[i]), np.array(b4.truth["position_m"][i]))
    return out


def base2():
    st = K.cw()
    return B.add_target(st, motion="constant_velocity", range_m=2.4, velocity_mps=0.01, reflection_mag=0.5, name="mover").state


def test_add_target_is_an_independent_enabled_row_and_reports_the_invalidated_blocks():
    st = K.cw()
    ch = B.add_target(st)
    assert isinstance(ch, B.TargetChange) and ch.action == "add" and ch.target_ids == ("t2",)
    new = ch.state
    assert [t.id for t in new.targets.targets] == ["t1", "t2"] and new.targets.targets[0] == st.targets.targets[0]               # the others are untouched
    t2 = new.targets.by_id("t2")
    assert t2.enabled and t2.motion == "static" and t2.range_m == pytest.approx(st.targets.targets[0].range_m + 0.5) and t2.osc_amplitude_m == 0.0
    assert ch.invalidated_integrated == L.changed_blocks(dataclasses.replace(st, mode="integrated"), dataclasses.replace(new, mode="integrated"))
    assert ch.invalidated_integrated[0] == "B2" and ch.invalidated_integrated[1] == "B3" and "B1" not in ch.invalidated_integrated      # the scene is shared from the propagation block on; B2 (VAL fix ui-VAL-F03) has one readout row per ENABLED target
    assert set(ch.invalidated_isolated) == set(ch.invalidated_integrated)
    assert B.new_target_id(new) == "t3" and B.new_target_id(L.remove_target(new, "t1")) == "t1"
    osc = B.add_target(new, motion="oscillating", range_m=4.0, osc_amplitude_m=2.0e-3, osc_frequency_hz=0.5, osc_phase_rad=1.0, name="vibrator")
    assert osc.target_ids == ("t3",) and osc.state.targets.by_id("t3").osc_frequency_hz == 0.5
    with pytest.raises(L.LabRefusal) as e:
        B.add_target(st, id="t9")
    assert e.value.parameter == "targets.id"
    with pytest.raises(L.LabRefusal) as e:
        B.add_target(st, motion="oscillating", range_m=0.001, osc_amplitude_m=0.01)                                                  # R(t) >= 0 needs range >= amplitude
    assert e.value.parameter.endswith("osc_amplitude_m")
    with pytest.raises(L.LabRefusal):
        B.add_target(st, flavour="x")
    full = st
    for _ in range(L.MAX_TARGETS - 1):
        full = B.add_target(full).state
    assert len(full.targets.targets) == L.MAX_TARGETS
    with pytest.raises(L.LabRefusal) as e:
        B.add_target(full)
    assert e.value.parameter == "targets"


def test_a_target_is_not_changed_by_what_happens_to_another_one():
    st = base2()
    r0 = rows(st)
    edited = B.edit_target(st, "t2", range_m=3.1, reflection_mag=0.9, velocity_mps=-0.02).state
    r1 = rows(edited)
    for a, b in zip(r0["t1"], r1["t1"]):
        assert np.array_equal(a, b)                                                                                                    # t1 is bit for bit the same: echo amplitudes, receiver output, truth
    assert not np.array_equal(r0["t2"][0], r1["t2"][0]) and not np.array_equal(r0["t2"][2], r1["t2"][2])
    added = B.add_target(st, range_m=5.0).state
    r2 = rows(added)
    for k in ("t1", "t2"):
        for a, b in zip(r0[k], r2[k]):
            assert np.array_equal(a, b)
    off = B.set_target_enabled(st, "t1", False).state                                                                                  # disabling t1 leaves t2 unchanged
    r3 = rows(off)
    assert list(r3) == ["t2"] and all(np.array_equal(a, b) for a, b in zip(r0["t2"], r3["t2"]))
    gone = B.remove_target(st, "t1").state
    assert all(np.array_equal(a, b) for a, b in zip(r0["t2"], rows(gone)["t2"]))
    c0 = K.run6(st)["B5"].array("output_voltage_phasor_v")                                                                              # the COHERENT signal does change: it is the sum of the echoes
    assert not np.array_equal(c0, K.run6(off)["B5"].array("output_voltage_phasor_v"))


def test_enabling_disabling_removing_and_the_last_target_rules():
    st = base2()
    off = B.set_target_enabled(st, "t2", False)
    assert off.action == "disable" and not off.state.targets.by_id("t2").enabled and off.state.targets.by_id("t1") == st.targets.by_id("t1")
    assert off.invalidated_integrated and off.invalidated_integrated[:2] == ("B2", "B3")        # B2: the per-target readouts follow the enabled flags
    with pytest.raises(L.LabRefusal) as e:                                                                                             # t1 is now the last ENABLED target
        B.set_target_enabled(off.state, "t1", False)
    assert e.value.parameter == "targets[t1].enabled" and "L-NO-TARGET" in str(e.value)
    with pytest.raises(L.LabRefusal) as e:
        B.remove_target(off.state, "t1")
    assert e.value.parameter == "targets" and "ENABLED" in str(e.value)
    on = B.set_target_enabled(off.state, "t2", True)
    assert on.action == "enable" and on.state.targets.by_id("t2").enabled and on.state.to_json() == st.to_json()
    only = B.remove_target(st, "t2").state
    with pytest.raises(L.LabRefusal) as e:
        B.remove_target(only, "t1")
    assert e.value.parameter == "targets" and "last target" in str(e.value)
    with pytest.raises(L.LabRefusal):
        B.remove_target(st, "nope")
    with pytest.raises(L.LabRefusal):
        B.set_target_enabled(st, "t1", 1)
    with pytest.raises(L.LabRefusal):
        B.set_target_enabled(st, "t9", True)
    assert B.remove_target(off.state, "t2").state.targets.by_id("t1") == st.targets.by_id("t1")                                          # removing a disabled target is allowed
    assert B.remove_target(st, "t2").invalidated_integrated[:2] == ("B2", "B3")


def test_editing_is_atomic_validated_on_the_final_values_and_never_touches_the_id():
    st = K.cw()
    ch = B.edit_target(st, "t1", range_m=3.0, osc_amplitude_m=2.0)                                  # 2 m of amplitude is refused alone (range 1.5 m) but valid together with range 3 m
    assert ch.action == "edit" and ch.state.targets.by_id("t1").osc_amplitude_m == 2.0 and ch.state.targets.by_id("t1").range_m == 3.0
    assert ch.invalidated_integrated[0] == "B3"
    with pytest.raises(L.LabRefusal) as e:
        B.edit_target(st, "t1", osc_amplitude_m=2.0)
    assert e.value.parameter == "targets[t1].osc_amplitude_m"
    assert st.targets.by_id("t1").osc_amplitude_m == 3.0e-3                                          # nothing was applied
    for bad in ({"id": "z"}, {"colour": "red"}):
        with pytest.raises(L.LabRefusal) as e:
            B.edit_target(st, "t1", **bad)
        assert e.value.parameter.startswith("targets[t1].")
    with pytest.raises(L.LabRefusal):
        B.edit_target(st, "t1")
    with pytest.raises(L.LabRefusal):
        B.edit_target(st, "t7", range_m=2.0)
    nm = B.edit_target(st, "t1", name="renamed")                                                     # a display name never reaches the engine
    assert nm.invalidated_integrated == () and L.block_hash(nm.state, "B4") == L.block_hash(st, "B4")
    mo = B.edit_target(st, "t1", motion="static")
    assert mo.state.targets.by_id("t1").motion == "static" and mo.invalidated_integrated[0] == "B3"


def test_reference_scenes_are_the_ext_reference_scenarios_with_the_0_2_hz_oscillation():
    lab = B.reference_targets("lab_class_example")
    sc = er.reference_scenario("cw", architecture="iq", scene="single", scale="lab")               # the validated reference scenario of PB4, called directly
    tr = sc.scenario.mixer.scene.targets[0].trajectory
    assert len(lab) == 1 and lab[0].motion == "oscillating" and lab[0].osc_frequency_hz == tr.frequency_hz == 0.2 == er.F_M_HZ     # the researcher's case: f_m = 0.2 Hz
    assert (lab[0].range_m, lab[0].osc_amplitude_m, lab[0].osc_phase_rad) == (tr.range_mean_m, tr.amplitude_m, tr.phase_rad)
    scaled = B.reference_targets("scaled_educational")
    scs = er.reference_scenario("sawtooth", architecture="iq", scene="single", scale="scaled")
    trs = scs.scenario.mixer.scene.targets[0].trajectory
    assert scaled[0].osc_frequency_hz == trs.frequency_hz == 2.0 and (scaled[0].range_m, scaled[0].osc_amplitude_m) == (trs.range_mean_m, trs.amplitude_m)   # the educationally scaled scene oscillates at 2 Hz (an EXAMPLE); 0.2 Hz is the lab-class case
    assert B.reference_targets(K.cw()) == lab and B.reference_targets(L.default_state("scaled_educational")) == scaled
    assert B.reference_scene_names() == tuple(L.reference_preset_names()) and "ref_triangle_iq_multi_scaled_noif" in B.reference_scene_names()
    st = B.add_target(K.cw(("tx.gain_db", 9.0), ("adc.n_bits", 8))).state
    ld = B.load_reference_scene(st)
    assert ld.action == "reference" and ld.state.targets.targets == lab and ld.state.generator == st.generator and ld.state.adc == st.adc      # only the TARGETS change
    assert ld.invalidated_integrated[:2] == ("B2", "B3") and ld.target_ids == ("t1",)        # two targets became one: B2 follows the enabled flags
    multi = B.load_reference_scene(K.scaled_tri_multi(), name="ref_cw_iq_multi_lab_noif")
    assert [t.motion for t in multi.state.targets.enabled] == ["oscillating", "static", "constant_velocity"] and len(multi.target_ids) == 3
    with pytest.raises(L.LabRefusal) as e:
        B.load_reference_scene(st, name="ref_nothing")
    assert e.value.parameter == "name"
    with pytest.raises(L.LabRefusal):
        B.reference_targets("lab", name="edusim_scaled_sawtooth_single_target")                      # only ext_reference scenarios are reference scenes
    res_state = B.load_reference_scene(K.scaled_tri_multi(), name="ref_cw_iq_multi_lab_noif").state
    assert res_state.generator == K.scaled_tri_multi().generator                                       # the user's generator, not the scenario's
    assert all(B.plot_data("s4.geometry", L.set_field(K.cw(), "targets", B.reference_targets("lab", "ref_cw_iq_multi_lab_noif")), None).value(f"{t}.delay_t0_s") > 0.0 for t in ("t1", "t2", "t3"))


def test_editing_flows_reach_the_plots_and_the_summary():
    st = K.cw()
    s1 = B.add_target(st, motion="oscillating", range_m=3.0, osc_amplitude_m=2.0e-3, osc_frequency_hz=0.5, name="vibrator").state
    pos = B.plot_data("s4.position", s1, K.run6(s1))
    assert {"R t1 (oscillating target)", "R t2 (vibrator)"} <= set(pos.trace_names()) and pos.status == "EVALUATED"
    assert B.plot_data("s4.geometry", s1, None).value("n_enabled") == 2
    s2 = B.set_target_enabled(s1, "t2", False).state
    g = B.plot_data("s4.geometry", s2, None)
    assert g.value("n_enabled") == 1 and g.value("n_disabled") == 1 and "t2 (vibrator) (disabled)" in g.trace_names()
    assert not any(n.startswith("R t2") for n in B.plot_data("s4.position", s2, K.run6(s2)).trace_names())
    lines = B.scene_summary(s2)
    assert len(lines) == 2 and "[enabled]" in lines[0] and "[disabled]" in lines[1] and "oscillating about 1.5 m" in lines[0] and "f_m = 0.2 Hz (mechanical)" in lines[0]
    assert "f_m = 0.5 Hz" in lines[1]
    cv = B.add_target(st, motion="constant_velocity", velocity_mps=0.2, range_m=2.0).state
    assert "constant velocity 0.2 m/s (> 0 receding)" in B.scene_summary(cv)[1] and "static at" in B.scene_summary(B.add_target(st).state)[1]
