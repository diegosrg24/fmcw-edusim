"""B2a (campaign C, 2026-11-30, researcher P2): scopes 4 and 5 follow the ONE presentation policy of scopes 1-3 and 6-9 (the contract of tests/test_lab_layout_weight.py and
tests/test_lab_i1_layout.py), in-process with the REAL ipywidgets objects (manual debouncer):
  1. an always-open ESSENTIAL group of the researcher's controls that never SHOWS more than lab_ui.ESSENTIAL_MAX at once (scope 4: per target row, the editor itself), every other
     scientific control under ONE collapsed 'Advanced parameters' accordion whose title counts its shown / hidden controls;
  2. an inactive control (or one without effect yet) is HIDDEN in the panel with its reason listed, never greyed; the shared row keeps the other scope's presentation;
  3. nothing is lost: every control of the compute layer is still the ONE widget of its field; the C1 / C2b controls sit in named groups (no generic 'Other').
Expected values: the researcher's sets written out here, lab_core's registry (`when` conditions read from lab_core.field_registry / TargetSpec.specs), the LabState. SYNTHETIC."""
import itertools

import pytest

from test_lab_view_b_common import World  # noqa: F401  (sets sys.path)
from fmcwsim import lab_compute_b as CB
from fmcwsim import lab_core as L
from fmcwsim import lab_ui as U
from fmcwsim import lab_view_b as VB

W = U.W
REG = L.field_registry()
TSPEC = L.TargetSpec.specs()
# the researcher's definitions (brief 2026-11-30), written out independently of lab_view_b
RES_B4 = {"enabled", "motion", "range_m", "osc_amplitude_m", "osc_frequency_hz", "osc_phase_rad", "rcs_m2"}            # + add / remove + the 0.2 Hz reference button
RES_B5 = {"rx.gain_dbi", "rx.lna_gain_db", "rx.cable_loss_db", "rx.noise_enabled", "rx.antenna_temperature_k", "rx.lna_noise_figure_db", "rx.noise_bandwidth_hz", "mixer.noise_seed"}
RES_B5_ADVANCED = {"rx.polarization_model", "rx.pol_factor", "rx.pattern", "rx.boresight_azimuth_deg", "rx.boresight_elevation_deg", "rx.matching_r_out_ohm"}
ANGLES = ("azimuth_deg", "elevation_deg")


def active(state, path) -> bool:
    """Independent oracle: the registry's `when` conditions evaluated on the state."""
    if path.startswith("targets["):
        tid = path[len("targets["):path.index("]")]
        t, f = state.targets.by_id(tid), path.rsplit(".", 1)[1]
        return all(getattr(t, a) in vals for a, vals in TSPEC[f]["when"])
    obj = path.rsplit(".", 1)[0]
    return all(L.get_field(state, f"{obj}.{a}") in vals for a, vals in REG[path].when)


def no_effect(state, path) -> bool:
    """The target angles act only through an antenna pattern (lab_core hashes them only then): without any pattern they have no effect."""
    return path.rsplit(".", 1)[1] in ANGLES and state.tx.pattern == "none" and state.rx.pattern == "none"


def inside(container) -> set:
    return {id(w) for w in U.walk(container)}


def visible_from(root, target) -> bool:
    """True when `target` is reachable from `root` through containers that are all displayed (no ancestor with layout.display == 'none')."""
    stack = [root]
    seen = set()
    while stack:
        w = stack.pop()
        if id(w) in seen:
            continue
        seen.add(id(w))
        lay = getattr(w, "layout", None)
        if lay is not None and getattr(lay, "display", "") == "none":
            continue                                                       # this container (or the target itself) is not displayed
        if w is target:
            return True
        stack.extend(getattr(w, "children", ()) or ())
    return False


# ============================================================================================ the essential sets and their capacity
def test_the_essential_sets_are_the_researchers_and_never_show_more_than_eight():
    assert U.ESSENTIAL_MAX == 8
    b4 = set(VB.ESSENTIAL_CONTROLS["B4"])
    assert RES_B4 <= b4 and b4 - RES_B4 <= {"name", "velocity_mps"}                   # the label of the row, and the parameter of the constant-velocity motion
    assert set(VB.ESSENTIAL_CONTROLS["B5"]) == RES_B5
    assert not (RES_B5_ADVANCED & set(VB.ESSENTIAL_CONTROLS["B5"]))                       # polarization / pattern / boresight / matching: Advanced
    # scope 4: one row, every motion (an independent enumeration of the choices of the field the `when` conditions read)
    best4 = max(sum(1 for f in b4 if all(m in vals for _a, vals in TSPEC[f]["when"])) for m in TSPEC["motion"]["choices"])
    # scope 5: every combination of the values the essentials' `when` read, through lab_core.set_fields
    keys = sorted({f"{p.rsplit('.', 1)[0]}.{a}" for p in RES_B5 for a, _ in REG[p].when})
    doms = [REG[k].choices or (True, False) for k in keys]
    st0, best5 = L.default_state("scaled_educational"), 0
    for combo in itertools.product(*doms):
        try:
            st = L.set_fields(st0, dict(zip(keys, combo)))
        except L.LabRefusal:
            continue
        best5 = max(best5, sum(active(st, p) for p in RES_B5))
    assert best4 == VB.essential_capacity("B4") == 8 and best5 == VB.essential_capacity("B5") == 8
    assert set(VB.ESSENTIAL_CONTROLS["B4"]) | set(VB.TARGET_ADVANCED_FIELDS) == set(U.TargetTable.HEAD) | set(U.TargetTable.FIELDS)     # every row field is somewhere
    assert not (set(VB.ESSENTIAL_CONTROLS["B4"]) & set(VB.TARGET_ADVANCED_FIELDS))


def test_a_scope5_essential_set_that_could_show_nine_is_refused_by_name(monkeypatch):
    nine = VB.ESSENTIAL_CONTROLS["B5"] + ("rx.f_ref_hz",)
    monkeypatch.setattr(VB, "ESSENTIAL_CONTROLS", {**VB.ESSENTIAL_CONTROLS, "B5": nine})
    assert VB.essential_capacity("B5") == 9
    with pytest.raises(L.LabRefusal) as exc:
        World(blocks=("B5",), start=False)
    assert exc.value.parameter == "essential" and "at most 8" in str(exc.value)


# ============================================================================================ scope 5
@pytest.fixture(scope="module")
def w5():
    return World(blocks=("B5",), start=False)


def test_scope5_the_open_part_is_the_essential_group_and_the_rest_is_one_collapsed_accordion(w5):
    p = w5.panels["B5"]
    acc = p.advanced_acc
    assert isinstance(acc, W.Accordion) and len(acc.children) == 1 and acc.selected_index is None and acc.get_title(0).startswith("Advanced parameters (")
    kids = tuple(p.controls_box.children)
    assert len(kids) == 2 and kids[1] is acc                                           # the essential group, then the ONE accordion; nothing else before the figures
    assert set(p.slots) == set(p.rows) == {s.path for s in CB.controls("B5", w5.state)}     # nothing lost
    ess_box = w5.ctrl.widget_by_tag("view:B5:essential")
    assert ess_box is not None and [p.slots[x].box for x in VB.ESSENTIAL_CONTROLS["B5"]] == list(ess_box.children)
    adv = inside(acc.children[0])
    for path, s in p.slots.items():
        assert s.row is p.rows[path] is w5.ctrl.rows[path] and id(s.row.box) in inside(s.box)       # the slot holds the ONE row of the field
        assert (id(s.box) in adv) == (path not in RES_B5), path
    advs = [s for path, s in p.slots.items() if path not in RES_B5]
    n = sum(1 for s in advs if not s.hidden)
    assert f"({n} shown" in acc.get_title(0) and (n == len(advs) or f"{len(advs) - n} hidden" in acc.get_title(0))
    assert sum(1 for path in RES_B5 if not p.slots[path].hidden) <= U.ESSENTIAL_MAX


def test_scope5_has_no_generic_other_group_and_the_c1_controls_have_named_groups():
    for scale in ("scaled_educational", "lab_class_example"):
        st = L.default_state(scale)
        for b in ("B5", "B6"):
            grouped = [p for _t, ps in VB.CONTROL_GROUPS[b] for p in ps]
            assert {s.path for s in CB.controls(b, st)} <= set(grouped), (b, scale)       # every control of the compute layer is in a NAMED group
    w = World(blocks=("B5", "B6"), start=False)
    for b in ("B5", "B6"):
        heads = [x.value for x in U.walk(w.panels[b].advanced_acc) if isinstance(x, W.HTML) and x.value.startswith('<div style="margin:6px')]
        assert heads and not any(">Other<" in h for h in heads), b
    titles = {t: ps for t, ps in VB.CONTROL_GROUPS["B5"]}
    pol = next(ps for t, ps in titles.items() if t.startswith("Polarization"))
    assert {"rx.polarization_model", "rx.pol_factor", "rx.pol_tx_state", "rx.pol_rx_state"} <= set(pol)    # the scalar factor and the states in ONE group (they replace each other)
    six = {t: ps for t, ps in VB.CONTROL_GROUPS["B6"]}
    assert any("Leakage" in t and "mixer.leak_amplitude_v" in ps for t, ps in six.items())
    assert any("feedthrough" in t and "mixer.feed_voltage_ratio" in ps for t, ps in six.items())


@pytest.mark.parametrize("edits", [(), (("rx.noise_enabled", True),), (("rx.pattern", "rectangular_aperture"),), (("rx.pattern", "circular_aperture"),),
                                   (("rx.polarization_model", "states"),), (("rx.polarization_model", "states"), ("rx.pol_tx_state", "RHC")),
                                   (("mixer.noise_mode", "envelope"),)])
def test_scope5_every_inactive_control_is_hidden_with_its_reason_and_every_other_is_shown(edits):
    st = L.set_fields(L.default_state("scaled_educational"), dict(edits)) if edits else L.default_state("scaled_educational")
    w = World(state=st, blocks=("B5",), start=False)
    p = w.panels["B5"]
    n_hidden = 0
    for path, s in p.slots.items():
        want = not active(w.state, path) and not s.row.flag_status
        assert s.hidden == want and (s.box.layout.display == "none") == want, (edits, path)
        assert not s.row.hidden and s.row.box.layout.display != "none" and not s.row.hide_inactive, path        # the ROW is never hidden here (panel-local)
        assert s.row.widget.value == s.row.to_widget(L.get_field(w.state, path)) or s.row.auto is not None        # still the real field
        if want:
            n_hidden += 1
            assert f"<code>{path}</code>" in p.hidden_html.value and s.row.widget.disabled, path
        else:
            assert f"<code>{path}</code>" not in p.hidden_html.value, path
    assert n_hidden >= 4 and (p.hidden_html.layout.display == "none") == (n_hidden == 0)
    assert any(x is p.hidden_html for x in U.walk(p.advanced_acc))                    # the list is the last section INSIDE the collapsed accordion
    assert p.errors == []


def test_scope5_hidden_controls_return_when_the_choice_changes_and_groups_follow_their_slots():
    w = World(blocks=("B5",), start=False)
    p = w.panels["B5"]

    def groups():
        for box in p.advanced_acc.children[0].children:
            sl = [s for s in p.slots.values() if id(s.box) in inside(box)]
            if sl:
                yield box, sl
    noise = ("rx.antenna_temperature_k", "rx.lna_noise_figure_db", "rx.noise_bandwidth_hz")
    assert all(p.slots[x].hidden for x in noise) and not p.slots["rx.noise_enabled"].hidden
    t0 = p.advanced_acc.get_title(0)
    for k, v in (("rx.noise_enabled", True), ("rx.pattern", "circular_aperture"), ("rx.polarization_model", "states")):
        w.store.set(k, v)
        w.settle()
        for box, sl in groups():
            assert (box.layout.display == "none") == all(s.hidden for s in sl)
    assert not any(p.slots[x].hidden for x in noise) and not p.slots["rx.pattern_diameter_m"].hidden and p.slots["rx.pattern_width_m"].hidden
    assert not p.slots["rx.boresight_azimuth_deg"].hidden and p.slots["rx.pol_factor"].hidden and not p.slots["rx.pol_tx_state"].hidden
    assert p.advanced_acc.get_title(0) != t0
    w.store.set("rx.noise_enabled", False)
    w.settle()
    assert all(p.slots[x].hidden for x in noise)


def test_scope5_shares_the_polarization_rows_with_scope2_and_the_seed_with_scope6():
    from fmcwsim import lab_view_a as VA
    w = World(blocks=("B5", "B6"), start=False)
    pa = VA.make_panels(w.ctrl, w.runner, lazy=True, blocks=("B2",))
    p5, p6, p2 = w.panels["B5"], w.panels["B6"], pa["B2"]
    shared = set(p5.rows) & set(p2.rows)
    assert {"rx.polarization_model", "rx.pol_tx_state", "rx.pol_tx_angle_deg"} <= shared
    for path in shared:
        assert p5.rows[path] is p2.rows[path] is w.ctrl.rows[path]                    # ONE widget per field
    assert p5.rows["mixer.noise_seed"] is p6.rows["mixer.noise_seed"]
    w.store.set("rx.polarization_model", "states")
    w.settle()
    assert not p5.slots["rx.pol_tx_state"].hidden and not p2.slots["rx.pol_tx_state"].hidden
    p5.rows["rx.pol_tx_angle_deg"].widget.value = 30.0                                 # an edit in scope 5 writes the one authoritative field
    assert w.state.rx.pol_tx_angle_deg == 30.0 and p2.rows["rx.pol_tx_angle_deg"].widget.value == 30.0


# ============================================================================================ scope 4
@pytest.fixture(scope="module")
def w4():
    w = World(blocks=("B4",), start=False)
    te = w.panels["B4"].targets
    te.add()
    te.add()
    ids = te._ids
    te.row(ids[1])["motion"].widget.value = "constant_velocity"
    te.row(ids[2])["motion"].widget.value = "static"
    return w


def test_scope4_each_row_shows_its_essential_fields_and_the_one_accordion_holds_the_rest(w4):
    p4 = w4.panels["B4"]
    te = p4.targets
    acc = p4.advanced_acc
    assert acc is te.advanced_acc and isinstance(acc, W.Accordion) and len(acc.children) == 1 and acc.selected_index is None
    assert acc.get_title(0).startswith("Advanced parameters (")
    assert id(acc) in inside(te.widget) and id(te.widget) in inside(p4.controls_box) and "Essential parameters" in p4.controls_box.children[0].value
    assert len([x for x in U.walk(p4.controls_box) if isinstance(x, W.Accordion)]) == 1          # ONE accordion for every target
    st = w4.state
    groups = acc.children[0].children
    assert [g for g in groups if g is not te.hidden_html] == [te.row(t)["adv"] for t in te._ids]       # one group per target, in target order, then the hidden list
    for t in st.targets.targets:
        r = te.row(t.id)
        assert set(r["fields"]) == set(U.TargetTable.FIELDS) and r["enabled"] is w4.ctrl.rows[f"targets[{t.id}].enabled"]
        n_open = sum(1 for k in ("enabled", "name", "motion") if visible_from(r["box"], r[k].box))
        for f, row in r["fields"].items():
            path = f"targets[{t.id}].{f}"
            assert row is w4.ctrl.rows[path] is p4.rows[path]                          # the ONE widget of the field
            if f in VB.TARGET_ADVANCED_FIELDS:
                assert not visible_from(r["box"], row.box) and id(row.box) in inside(r["adv"]), path      # not shown in the row; in the accordion's group of the target
                assert visible_from(r["adv"], row.box) == (not no_effect(st, path)), path               # shown there unless it has no effect yet (angles, no pattern)
                assert id(row.box) in inside(r["box"])                                 # but OWNED by the row (its lifecycle: built and closed with it)
            else:
                shown = visible_from(r["box"], row.box)
                assert shown == active(st, path), path                                 # an inactive field of another motion is hidden in its row ...
                n_open += shown
                if not shown:
                    assert path in te.hidden_paths and f"<code>{path}</code>" in te.hidden_html.value      # ... and listed with its reason
        assert n_open <= U.ESSENTIAL_MAX and n_open == sum(1 for f in VB.ESSENTIAL_CONTROLS["B4"] if active(st, f"targets[{t.id}].{f}"))
    slots = te.advanced_slots()
    n = sum(1 for s in slots.values() if not s.hidden)
    assert len(slots) == 4 * len(st.targets.targets) and f"({n} shown" in acc.get_title(0) and f"{len(slots) - n} hidden" in acc.get_title(0)


def test_scope4_the_angles_are_hidden_without_a_pattern_in_scope4s_slot_only_and_return_with_one(w4):
    p4 = w4.panels["B4"]
    te = p4.targets
    st = w4.state
    assert st.tx.pattern == "none" and st.rx.pattern == "none"
    for t in st.targets.targets:
        for f in VB.TARGET_ADVANCED_FIELDS:
            path = f"targets[{t.id}].{f}"
            s = te.row(t.id)["slots"][f]
            assert s.hidden == no_effect(st, path) and (s.box.layout.display == "none") == no_effect(st, path), path
            assert not s.row.hidden and s.row.box.layout.display != "none"           # the shared row (scopes 2 / 3) is untouched
            if no_effect(st, path):
                assert te.hidden_paths[path] == U.ANGLE_NOTE
    t0 = p4.advanced_acc.get_title(0)
    w4.store.set("rx.pattern", "circular_aperture")
    w4.settle()
    assert not any(s.hidden for s in te.advanced_slots().values()) and p4.advanced_acc.get_title(0) != t0 and "hidden" not in p4.advanced_acc.get_title(0)
    w4.store.set("rx.pattern", "none")
    w4.settle()
    assert p4.advanced_acc.get_title(0) == t0


def test_scope4_an_advanced_field_is_edited_through_its_one_widget_and_a_rename_updates_its_group(w4):
    te = w4.panels["B4"].targets
    tid = te._ids[0]
    row = te.row(tid)["fields"]["reflection_mag"]
    row.widget.value = row.to_widget(0.55)
    assert w4.state.targets.by_id(tid).reflection_mag == 0.55
    adv = te.row(tid)["adv"]
    te.row(tid)["name"].widget.value = "renamed b2a"
    assert "renamed b2a" in te.row(tid)["adv_head"].value and te.row(tid)["adv"] is adv     # only the heading changes


def models(root) -> set:
    """Independent walk (children + layout + style) of the widget models under `root`."""
    out, stack = {}, [root]
    while stack:
        x = stack.pop()
        if id(x) in out:
            continue
        out[id(x)] = x
        for name in ("layout", "style"):
            y = getattr(x, name, None)
            if isinstance(y, W.Widget):
                stack.append(y)
        stack.extend(getattr(x, "children", ()) or ())
    return set(out.values())


def test_scope4_add_and_remove_keep_the_one_accordion_and_close_exactly_the_removed_rows_models():
    w = World(blocks=("B4",), start=False)
    p4 = w.panels["B4"]
    te = p4.targets
    root = W.VBox([p4.widget])
    w.ctrl._tags["app:root"] = root
    acc, box = p4.advanced_acc, te.advanced_box
    for _ in range(3):
        te.add()
    tid = te._ids[1]
    gone = models(te.row(tid)["box"])
    assert te.row(tid)["adv"] in gone and te.row(tid)["adv"] in box.children
    te.remove(tid)
    assert p4.advanced_acc is acc and te.advanced_box is box and tid not in te._ids
    assert all(x.comm is None for x in gone) and not (models(root) & gone)
    assert all(x.comm is not None for x in models(root))
    assert [g for g in box.children if g is not te.hidden_html] == [te.row(t)["adv"] for t in te._ids]
    assert not any(p.startswith(f"targets[{tid}]") for p in te.hidden_paths) and f"targets[{tid}]" not in te.hidden_html.value
    assert all(x.comm is not None for x in w.ctrl._tags.values() if isinstance(x, W.Widget))
