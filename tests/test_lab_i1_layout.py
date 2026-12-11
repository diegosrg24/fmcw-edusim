"""I1 (campaign C, 2026-11-30, researcher P2): scopes 1-3 follow the ONE presentation policy of scopes 6-9 (the contract of tests/test_lab_layout_weight.py), in-process with the REAL
ipywidgets objects (manual debouncer):
  1. an always-open 'Essential parameters' group holding the researcher's essential controls, never SHOWING more than lab_ui.ESSENTIAL_MAX at once; every other scientific control under
     ONE collapsed 'Advanced parameters' accordion whose title counts the rows shown / hidden; the view-window fields (a VIEW setting, lab_core `local`) in their own collapsed accordion;
  2. an INACTIVE control is HIDDEN in the panel (not greyed) with its reason listed, and comes back when the choice that hid it changes; the shared widget is NOT hidden in the scope that
     shares it (scopes 4 / 5 keep their own presentation);
  3. nothing is lost: every control of the compute layer is still a real widget of its field; the scope-3 target distance is shown read-only in the essential group, in the unit of the
     ONE control that edits it.
Expected values: the registry's own `when` conditions (lab_core.field_registry), an independent enumeration of the configurations, the LabState. SYNTHETIC."""
import itertools
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from test_lab_view_a_common import World, plain  # noqa: E402
from fmcwsim import lab_chain as C  # noqa: E402
from fmcwsim import lab_compute_a as CA  # noqa: E402
from fmcwsim import lab_core as L  # noqa: E402
from fmcwsim import lab_ui as U  # noqa: E402
from fmcwsim import lab_view_a as VA  # noqa: E402
from fmcwsim import lab_view_b as VB  # noqa: E402

SCOPE = {"B1": "scope1_generation", "B2": "scope2_tx", "B3": "scope3_propagation"}
REG = L.field_registry()
# the researcher's approved scope definitions (brief 2026-11-30), written out independently of lab_view_a
RESEARCHER = {"B1": {"generator.kind", "generator.f0_hz", "generator.bandwidth_hz", "generator.chirp_s", "tx.a_in_v", "generator.phi0_rad",
                     "generator.sfcw_n_steps", "generator.sfcw_step_hz", "generator.sfcw_t_step_s"},
              "B2": {"tx.gain_db", "tx.line_loss_db", "tx.antenna_directivity_dbi", "tx.antenna_efficiency", "tx.pattern", "tx.boresight_azimuth_deg", "tx.boresight_elevation_deg"},
              "B3": {"propagation.c_mps", "propagation.delay_model"}}


def shown(slot) -> bool:
    return not slot.hidden and slot.box.layout.display != "none"


def active(state, path) -> bool:
    """Independent oracle: the registry's `when` conditions evaluated on the state (lab_core.field_registry + lab_core.get_field)."""
    obj = path.rsplit(".", 1)[0]
    return all(L.get_field(state, f"{obj}.{a}") in vals for a, vals in REG[path].when) if not path.startswith("targets[") else True


def inside(container):
    return {id(w) for w in U.walk(container)}


@pytest.fixture(scope="module")
def world():
    return World("scaled_educational", lazy=True)


# ============================================================================================ the essential groups
def test_the_essential_sets_are_the_researchers_and_never_show_more_than_eight():
    assert U.ESSENTIAL_MAX == 8
    for b in ("B1", "B2", "B3"):
        ess = VA.ESSENTIAL_CONTROLS[b]
        assert len(set(ess)) == len(ess) and RESEARCHER[b] <= set(ess), b
        assert set(ess) - RESEARCHER[b] <= {"tx.chain_declared"}, b                  # the one addition (scope 2): the switch that gates four of the researcher's essentials
        assert set(ess) <= set(CA.control_paths(SCOPE[b], L.default_state("scaled_educational")))
        # independent enumeration of every value of the fields the essentials' `when` conditions read: the most essentials ACTIVE at once
        keys = sorted({f"{p.rsplit('.', 1)[0]}.{a}" for p in ess for a, _ in REG[p].when})
        doms = [REG[k].choices or (True, False) for k in keys]
        st0 = L.default_state("scaled_educational")
        best = 0
        for combo in itertools.product(*doms):
            st = st0
            try:
                st = L.set_fields(st0, dict(zip(keys, combo)))
            except L.LabRefusal:
                continue
            best = max(best, sum(active(st, p) for p in ess))
        assert best == VA.essential_capacity(b) <= U.ESSENTIAL_MAX, (b, best)
    assert VA.essential_capacity("B1") == 7 and VA.essential_capacity("B2") == 8 and VA.essential_capacity("B3") == 2


def test_an_essential_set_that_could_show_nine_is_refused_by_name(monkeypatch):
    nine = VA.ESSENTIAL_CONTROLS["B2"] + ("tx.pattern_width_m", "tx.pattern_height_m")          # rectangular aperture: 10 active at once
    monkeypatch.setattr(VA, "ESSENTIAL_CONTROLS", {**VA.ESSENTIAL_CONTROLS, "B2": nine})
    assert VA.essential_capacity("B2") == 10
    with pytest.raises(L.LabRefusal) as exc:
        World("scaled_educational", lazy=True, blocks=("B2",), start=False)
    assert exc.value.parameter == "essential" and "at most 8" in str(exc.value)


@pytest.mark.parametrize("b", ["B1", "B2", "B3"])
def test_the_open_part_is_the_essential_group_and_the_rest_is_one_collapsed_accordion(world, b):
    p = world.panels[b]
    acc = p.advanced_acc
    assert acc is not None and acc.selected_index is None and acc.get_title(0).startswith("Advanced parameters (")
    adv = inside(acc.children[0])
    ess = set(VA.ESSENTIAL_CONTROLS[b])
    view = {pth for pth, s in p.slots.items() if s.spec.local}
    assert set(p.slots) == set(p.rows) == set(CA.control_paths(SCOPE[b], world.state))       # nothing lost
    for pth, s in p.slots.items():
        assert s.row is p.rows[pth] and id(s.row.box) in inside(s.box)                    # a slot holds the ONE row of the field
        in_adv = id(s.box) in adv
        assert in_adv == (pth not in ess and pth not in view), pth                       # essential: open; view setting: its own accordion; everything else: Advanced
    ess_box = world.ctrl.widget_by_tag(f"view:{b}:essential")
    assert ess_box is not None and [s.box for s in p.slots.values() if s.path in ess] == list(ess_box.children)
    assert "Essential" in p.controls_box.children[0].value and ess_box is p.controls_box.children[1]
    assert sum(1 for pth in ess if shown(p.slots[pth])) <= U.ESSENTIAL_MAX
    advs = [s for pth, s in p.slots.items() if pth not in ess and pth not in view]
    n = sum(1 for s in advs if not s.hidden)
    assert f"({n} shown" in acc.get_title(0) and (len(advs) == n or f"{len(advs) - n} hidden" in acc.get_title(0))
    # every container this panel shows lists only real widgets of fields (no decorative control): each slot's widget is the controller's tagged widget of that path, or a row it shares
    for pth, s in p.slots.items():
        assert s.row.spec.path == pth and (world.ctrl.rows.get(pth) is s.row or pth.startswith("targets[")), pth


def test_the_view_window_is_display_only_and_separate_from_the_scientific_configuration(world):
    p = world.panels["B1"]
    view = {pth for pth, s in p.slots.items() if s.spec.local}
    assert view == {"generator.spectrum_representation", "generator.spectrum_fs_hz", "generator.spectrum_n_samples", "generator.spectrum_window", "generator.spectrum_f_c_hz"}
    assert all(REG[pth].local for pth in view)                                                       # lab_core: a view setting of the block, not an input of downstream blocks
    vacc = p.view_acc
    assert vacc is not None and vacc.selected_index is None and "VIEW setting" in vacc.get_title(0)
    assert all(id(p.slots[pth].box) in inside(vacc) and id(p.slots[pth].box) not in inside(p.advanced_acc) for pth in view)
    assert not any(s.spec.local for pth, s in p.slots.items() if id(s.box) in inside(p.advanced_acc))
    assert world.panels["B2"].view_acc is None and world.panels["B3"].view_acc is None
    assert world.ctrl.widget_by_tag("view:B1:fit-view") is p.fit_button and id(p.fit_button) not in inside(vacc)   # the fit button stays visible (the SNAPSHOT banner points to it)


# ============================================================================================ hidden, not greyed
@pytest.mark.parametrize("edits", [(), (("generator.kind", "sfcw"),), (("tx.pattern", "rectangular_aperture"),), (("tx.chain_declared", False),),
                                   (("rx.polarization_model", "states"), ("rx.pol_tx_state", "linear")), (("tx.pattern", "circular_aperture"),)])
def test_every_inactive_control_is_hidden_with_its_reason_and_every_other_is_shown(edits):
    st = L.set_fields(L.default_state("scaled_educational"), dict(edits)) if edits else L.default_state("scaled_educational")
    w = World(state=st, lazy=True)
    n_hidden = 0
    for b, p in w.panels.items():
        for pth, s in p.slots.items():
            want_hidden = not active(w.state, pth) or bool(U._angle_note(w.state, pth))
            assert s.hidden == want_hidden and (s.box.layout.display == "none") == want_hidden, (b, pth)
            if want_hidden:
                n_hidden += 1
                assert f"<code>{pth}</code>" in p.hidden_html.value, (b, pth)            # the reason is listed
                assert s.row.widget.disabled or U._angle_note(w.state, pth)              # still a real field: an inactive widget keeps its value and is disabled
                assert s.row.widget.value == s.row.to_widget(L.get_field(w.state, pth)) or s.row.auto is not None
            else:
                assert f"<code>{pth}</code>" not in p.hidden_html.value
        assert (p.hidden_html.layout.display == "none") == (not any(s.hidden for s in p.slots.values()))
        assert any(x is p.hidden_html for x in U.walk(p.advanced_acc))                  # the list is the last section INSIDE the collapsed accordion
    assert n_hidden >= 3                                                                 # not vacuous


def test_hidden_controls_return_when_the_choice_that_hid_them_changes():
    w = World("scaled_educational", lazy=True)
    p1, p2 = w.panels["B1"], w.panels["B2"]
    sf = ("generator.sfcw_n_steps", "generator.sfcw_step_hz", "generator.sfcw_t_step_s")
    assert all(not shown(p1.slots[x]) for x in sf) and shown(p1.slots["generator.bandwidth_hz"])
    w.store.set("generator.kind", "sfcw")
    w.settle()
    assert all(shown(p1.slots[x]) for x in sf) and not shown(p1.slots["generator.bandwidth_hz"]) and not shown(p1.slots["generator.chirp_s"])
    assert sum(1 for x in VA.ESSENTIAL_CONTROLS["B1"] if shown(p1.slots[x])) == 7
    w.store.set("generator.kind", "sawtooth")
    w.settle()
    assert all(not shown(p1.slots[x]) for x in sf)
    bs = ("tx.boresight_azimuth_deg", "tx.boresight_elevation_deg")
    assert all(not shown(p2.slots[x]) for x in bs) and not shown(p2.slots["targets[t1].azimuth_deg"])     # no pattern: the boresight is inactive, the angles have no effect
    t0 = p2.advanced_acc.get_title(0)
    w.store.set("tx.pattern", "rectangular_aperture")
    w.settle()
    assert all(shown(p2.slots[x]) for x in bs + ("tx.pattern_width_m", "tx.pattern_height_m", "targets[t1].azimuth_deg")) and not shown(p2.slots["tx.pattern_diameter_m"])
    assert p2.advanced_acc.get_title(0) != t0 and sum(1 for x in VA.ESSENTIAL_CONTROLS["B2"] if shown(p2.slots[x])) == 8
    assert "tx.boresight_azimuth_deg" not in p2.hidden_html.value
    w.store.set("tx.pattern", "none")
    w.settle()
    assert all(not shown(p2.slots[x]) for x in bs)
    assert all(p.errors == [] for p in w.panels.values()) and w.ctrl.debouncer.errors == []


def test_a_group_box_is_hidden_exactly_while_all_its_slots_are_hidden():
    w = World("scaled_educational", lazy=True)
    p2 = w.panels["B2"]

    def groups():
        for box in p2.advanced_acc.children[0].children:
            sl = [s for s in p2.slots.values() if id(s.box) in inside(box)]
            if sl and len(getattr(box, "children", ())) >= 2 and getattr(box.children[0], "value", "").startswith('<div style="margin:6px'):
                yield box, sl
    gs = list(groups())
    assert len(gs) >= 4
    for st_edit in ((), (("tx.pattern", "circular_aperture"),), (("rx.polarization_model", "states"),)):
        for k, v in st_edit:
            w.store.set(k, v)
        w.settle()
        for box, sl in groups():
            assert (box.layout.display == "none") == all(s.hidden for s in sl)


def test_the_panel_hides_its_slot_not_the_shared_widget_of_scopes_4_and_5():
    """Scope 2 hides ITS slot, never a row: the target angles are ONE widget shared with scope 4, which keeps showing it; the polarization fields are ONE widget shared with scope 5
    (B1b, AUD-03 closed: scope 5 presents them exactly as scope 2 does, so both panels hold the SAME row object), which stays visible and greyed in scope 5."""
    store = L.LabStore(L.default_state("scaled_educational"))
    ctrl = U.LabController(store, debounce_s=0.0, backend="manual", registry=U.TraceRegistry())
    runner = C.ChainRunner()
    pb = VB.make_panels(ctrl, runner, lazy=True, blocks=("B4", "B5"), include_mode=False)
    pa = VA.make_panels(ctrl, runner, lazy=True, blocks=("B2",))
    ctrl.start()
    ctrl.debouncer.flush()
    p2, p5 = pa["B2"], pb["B5"]
    for pth in ("rx.pol_tx_state", "rx.pol_tx_angle_deg"):
        assert p2.rows[pth] is p5.rows[pth] is ctrl.rows[pth]                            # one widget shared with scope 5 (B1b)
        assert p2.slots[pth].hidden and p2.slots[pth].box.layout.display == "none"       # hidden in scope 2 (inactive: the scalar model)
        assert p5.rows[pth].box.layout.display != "none" and not p5.rows[pth].hidden and not p5.rows[pth].hide_inactive    # scope 5 keeps its greyed row
    az = "targets[t1].azimuth_deg"
    r4 = pb["B4"].targets._rows["t1"]["fields"]["azimuth_deg"]
    assert p2.rows[az] is r4 is ctrl.rows[az]                                            # one widget shared with scope 4
    assert p2.slots[az].hidden and p2.slots[az].box.layout.display == "none" and r4.box.layout.display != "none" and not r4.hidden   # hidden in scope 2 only (no pattern: no effect)
    store.set("rx.polarization_model", "states")
    ctrl.debouncer.flush()
    assert not p2.slots["rx.pol_tx_state"].hidden and p2.slots["rx.pol_tx_state"].box.layout.display != "none"


# ============================================================================================ the scope-3 linked distance
def test_the_read_only_distance_prints_the_number_of_the_control_in_the_controls_own_unit(monkeypatch):
    """Scope 4 presents the distance in metres today (scale 1), where the SI value and the widget value coincide. The contract is the CONTROL's unit: with a presentation in millimetres
    (monkeypatched lab_view_b.present_spec, the function lab_view_a uses for a target mirror) the read-only line must print the widget's number (900 mm), not the SI value (0.9)."""
    import dataclasses
    real = VB.present_spec

    def mm(spec):
        s = real(spec)
        return dataclasses.replace(s, display_unit="mm", scale=1e-3, slider=None, widget="auto") if s.path.endswith(".range_m") else s
    monkeypatch.setattr(VB, "present_spec", mm)
    w = World("scaled_educational", lazy=True, blocks=("B3",))
    p3 = w.panels["B3"]
    row = p3.rows["targets[t1].range_m"]
    r = w.state.targets.by_id("t1").range_m
    assert row.spec.display_unit == "mm" and row.widget.value == pytest.approx(r * 1e3, rel=1e-12)
    assert f"R = {row.widget.value:.6g} mm" in plain(p3.distance_html.value) and f"R = {r:.6g} mm" not in plain(p3.distance_html.value)



def test_scope3_shows_every_target_distance_read_only_in_the_unit_of_its_one_control():
    store = L.LabStore(L.default_state("scaled_educational"))
    ctrl = U.LabController(store, debounce_s=0.0, backend="manual", registry=U.TraceRegistry())
    runner = C.ChainRunner()
    pa = VA.make_panels(ctrl, runner, lazy=True, blocks=("B3",))
    pb = VB.make_panels(ctrl, runner, lazy=True, blocks=("B4",), include_mode=False)
    ctrl.start()
    ctrl.debouncer.flush()
    p3, ed = pa["B3"], pb["B4"].targets
    dist = p3.distance_html
    assert dist is ctrl.widget_by_tag("view:B3:linked-distance") and type(dist).__name__ == "HTML"        # a display, not an input
    assert dist in p3.controls_box.children and not any(x is dist for x in U.walk(p3.advanced_acc))
    ed.add()
    ctrl.debouncer.flush()
    for t in store.state.targets.targets:
        r4 = ed._rows[t.id]["fields"]["range_m"]                                         # scope 4's control: the authoritative widget of the field
        assert f"{t.id} ({t.name})" in plain(dist.value) and f"R = {r4.widget.value:.6g} {r4.spec.display_unit}" in plain(dist.value)
    r4 = ed._rows["t2"]["fields"]["range_m"]
    r4.widget.value = r4.to_widget(1.25)
    ctrl.debouncer.flush()
    assert store.state.targets.by_id("t2").range_m == pytest.approx(1.25, rel=1e-12)
    assert f"R = {r4.widget.value:.6g} {r4.spec.display_unit}" in plain(dist.value)
    assert p3.rows["targets[t2].range_m"] is r4                                         # the Advanced group shows the SAME control (no second widget)
    ed.remove("t2")
    ctrl.debouncer.flush()
    assert "t2" not in plain(dist.value) and "targets[t2].range_m" not in p3.rows and "t2" not in p3.linked_html
    assert p3.errors == [] and ctrl.debouncer.errors == []


# ============================================================================================ a renamed target (review I1-RV-01)
def test_a_renamed_target_updates_the_group_headings_of_scopes_2_and_3_without_rebuilding_its_rows():
    """A rename changes no id, no scale and no control path: the panels used to keep the old name in the target-group headings while the scope-3 distance line (refreshed on every
    change) already showed the new one. Oracle: the LabState name after `lab_core.set_fields`; the group's widgets must be the SAME objects (only the heading text changes)."""
    store = L.LabStore(L.default_state("scaled_educational"))
    ctrl = U.LabController(store, debounce_s=0.0, backend="manual", registry=U.TraceRegistry())
    pa = VA.make_panels(ctrl, C.ChainRunner(), lazy=True, blocks=("B2", "B3"))
    ctrl.start()
    ctrl.debouncer.flush()
    t = store.state.targets.targets[0]
    old, new = t.name, "RENAMED by the learner"
    assert old != new
    before = {b: (pa[b]._tgroups[t.id]["box"], dict(pa[b]._tgroups[t.id]["slots"])) for b in ("B2", "B3")}
    store.replace(L.set_fields(store.state, {f"targets[{t.id}].name": new}))
    ctrl.debouncer.flush()
    assert store.state.targets.by_id(t.id).name == new
    for b in ("B2", "B3"):
        tg = pa[b]._tgroups[t.id]
        head = plain(tg["head"].value)
        assert f"{t.id} ({new})" in head and f"({old})" not in head, (b, head)
        assert tg["box"] is before[b][0] and all(tg["slots"][p] is s for p, s in before[b][1].items())
        assert tg["head"] in tg["box"].children or any(x is tg["head"] for x in U.walk(tg["box"]))
        assert pa[b].errors == []
    assert f"{t.id} ({new})" in plain(pa["B3"].distance_html.value)
    assert ctrl.debouncer.errors == []
