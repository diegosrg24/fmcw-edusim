"""C2a (campaign C, 2026-11-30) - the widgets of scopes 1-3 (in-process ipywidgets; the debouncer is run by hand): the scope-3 distance is the SAME control as scope 4's (one value,
identical unit / legal range / rail, synchronized both ways, also after scope 4 rebuilds its rows), the target angles appear in scope 3 only while a transmit pattern makes them inputs
and stay bound to the controller when they disappear, the other target fields are read-only linked rows, the scope-2 C1 controls drive the state and the displayed tables, and the
scope-1 essential controls lead the panel. SYNTHETIC. Oracles: the LabState itself, lab_compute_b's ControlSpecs (scope 4's authoritative presentation), lab_compute_a."""
import dataclasses
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from test_lab_view_a_common import World, plain  # noqa: E402
from fmcwsim import lab_chain as C  # noqa: E402
from fmcwsim import lab_compute_a as CA  # noqa: E402
from fmcwsim import lab_compute_b as CB  # noqa: E402
from fmcwsim import lab_core as L  # noqa: E402
from fmcwsim import lab_ui as U  # noqa: E402
from fmcwsim import lab_view_a as VA  # noqa: E402
from fmcwsim import lab_view_b as VB  # noqa: E402


class Both:
    """ONE store + controller with the scope 2 / 3 panels (lab_view_a) and the scope-4 panel (lab_view_b); `order` decides which is built first (the shared control must not depend on it)."""

    def __init__(self, scale="scaled_educational", order="ab"):
        self.store = L.LabStore(L.default_state(scale))
        self.ctrl = U.LabController(self.store, debounce_s=0.0, backend="manual", registry=U.TraceRegistry())
        self.runner = C.ChainRunner()
        self.a = self.b = None
        for k in order:
            if k == "a":
                self.a = VA.make_panels(self.ctrl, self.runner, lazy=True, blocks=("B2", "B3"))
            else:
                self.b = VB.make_panels(self.ctrl, self.runner, lazy=True, blocks=("B4",), include_mode=False)
        self.ctrl.start()
        self.settle()

    def settle(self):
        self.ctrl.debouncer.flush()

    @property
    def state(self):
        return self.store.state


def _scope4_widget(w, path):
    rows = w.b["B4"].targets._rows
    tid, f = L._parse_path(path)[4], path.rsplit(".", 1)[1]
    return rows[tid]["fields"][f]


def _presentation(spec):
    return (spec.kind, spec.unit, spec.display_unit, spec.scale, spec.lo, spec.hi, spec.slider, spec.widget)


@pytest.mark.parametrize("order", ["ab", "ba"])
def test_the_scope3_distance_is_scope4s_control_one_value_both_ways(order):
    w = Both(order=order)
    p3 = w.a["B3"]
    path = "targets[t1].range_m"
    r3, r4 = p3.rows[path], _scope4_widget(w, path)
    want = VB.present_spec([s for s in CB.controls("B4", w.state) if s.path == path][0])
    assert _presentation(r3.spec) == _presentation(r4.spec) == _presentation(want)                          # identical unit, legal range and rail
    assert type(r3.widget).__name__ == type(r4.widget).__name__ == "FloatSlider" and (r3.widget.min, r3.widget.max) == (r4.widget.min, r4.widget.max)
    # scope 3 -> state -> scope 4
    r3.widget.value = 1.7
    w.settle()
    assert w.state.targets.by_id("t1").range_m == pytest.approx(1.7, rel=1e-12) and r4.widget.value == pytest.approx(1.7, rel=1e-12)
    # scope 4 -> state -> scope 3
    r4.widget.value = 2.3
    w.settle()
    assert w.state.targets.by_id("t1").range_m == pytest.approx(2.3, rel=1e-12) and p3.rows[path].widget.value == pytest.approx(2.3, rel=1e-12)
    # scope 4 adds a target (its editor re-makes every target row): the two scopes still show one value for every distance
    w.b["B4"].targets.add()
    w.settle()
    assert [t.id for t in w.state.targets.targets] == ["t1", "t2"]
    for tid in ("t1", "t2"):
        pth = f"targets[{tid}].range_m"
        assert pth in p3.rows
        _scope4_widget(w, pth).widget.value = 3.1 if tid == "t1" else 3.6
        w.settle()
        assert p3.rows[pth].widget.value == pytest.approx(L.get_field(w.state, pth), rel=1e-12) == pytest.approx(3.1 if tid == "t1" else 3.6, rel=1e-12)
        p3.rows[pth].widget.value = 0.8 if tid == "t1" else 1.1
        w.settle()
        assert _scope4_widget(w, pth).widget.value == pytest.approx(L.get_field(w.state, pth), rel=1e-12) == pytest.approx(0.8 if tid == "t1" else 1.1, rel=1e-12)
    assert all(p.errors == [] for p in list(w.a.values()) + list(w.b.values())) and w.ctrl.debouncer.errors == []


def test_scope3_shows_the_angles_only_while_a_transmit_pattern_makes_them_inputs():
    w = World("lab_class_example", lazy=True)
    p2, p3 = w.panels["B2"], w.panels["B3"]
    az = "targets[t1].azimuth_deg"
    assert az not in p3.rows and az in p2.rows and "azimuth_deg = 0 deg" in plain(p3.linked_html["t1"].value)     # no pattern: a read-only linked row in scope 3
    w.store.set("tx.pattern", "circular_aperture")
    w.settle()
    assert az in p3.rows and p3.rows[az] is p2.rows[az] is w.ctrl.rows[az]                                        # ONE control shown in both scopes
    assert "azimuth_deg" not in plain(p3.linked_html["t1"].value)
    p3.rows[az].widget.value = 7.5
    w.settle()
    assert w.state.targets.by_id("t1").azimuth_deg == 7.5 and p2.rows[az].widget.value == 7.5
    w.store.set("tx.pattern", "none")
    w.settle()
    assert az not in p3.rows and w.ctrl.rows[az] is p2.rows[az]                                                   # scope 2's control is still the bound one (not orphaned)
    p2.rows[az].widget.value = -4.0
    w.settle()
    assert w.state.targets.by_id("t1").azimuth_deg == -4.0
    w.store.replace(L.set_field(w.state, az, 12.0))
    w.settle()
    assert p2.rows[az].widget.value == 12.0 and "azimuth_deg = 12 deg" in plain(p3.linked_html["t1"].value)
    assert all(p.errors == [] for p in w.panels.values())


def test_scope3_has_no_widget_for_the_fields_scope4_owns_and_says_where_to_edit_them():
    w = World("scaled_educational", lazy=True)
    p3 = w.panels["B3"]
    assert set(p3.rows) == set(CA.control_paths("scope3_propagation", w.state)) == {"propagation.c_mps", "propagation.delay_model", "propagation.clutter", "targets[t1].range_m"}
    txt = plain(p3.linked_html["t1"].value)
    assert "linked from scope 4 (read-only)" in txt and "edit in scope 4" in txt
    for f in ("motion", "osc_amplitude_m", "osc_frequency_hz", "reflection_mag", "rcs_m2"):
        assert f in txt and f"targets[t1].{f}" not in w.ctrl.rows, f
    w.store.set("targets[t1].reflection_mag", 0.25)
    w.settle()
    assert "reflection_mag = 0.25" in plain(p3.linked_html["t1"].value)                                           # follows the state at once


def test_scope2_c1_controls_drive_the_state_the_tables_and_the_validity_panel():
    w = World("lab_class_example", lazy=True)
    p2 = w.panels["B2"]
    row = p2.rows["tx.line_loss_db"]
    assert type(row.widget).__name__ == "FloatSlider" and row.spec.display_unit == "dB" and not row.widget.disabled
    row.widget.value = 3.0
    w.settle()
    assert w.state.tx.line_loss_db == 3.0
    d = p2.derived()
    assert d["p_pa_out"].value == pytest.approx(d["p_t"].value * 10 ** 0.3, rel=64 * 2.2e-16) and d["line_loss_db"].value == 3.0
    assert {c.key: c.status for c in p2.validity()}["eirp_consistent"] == "SATISFIED"
    shown = VA.table_values(p2.derived_widget.value)
    assert "p_pa_out" in shown and "p_loss_total" in shown and "plf_link" in shown
    assert p2.rows["rx.pol_tx_state"].widget.disabled and "polarization_model" in p2.rows["rx.pol_tx_state"].reason
    p2.rows["rx.polarization_model"].widget.value = "states"
    w.settle()
    assert not p2.rows["rx.pol_tx_state"].widget.disabled
    p2.rows["rx.pol_tx_state"].widget.value = "RHC"
    w.settle()
    assert w.state.rx.pol_tx_state == "RHC" and p2.derived()["plf_link"].value == pytest.approx(C.effective_plf(w.state), abs=0.0)
    assert p2.rows["tx.boresight_azimuth_deg"].widget.disabled                                                    # no pattern: inactive (with the reason)
    assert all(p.errors == [] for p in w.panels.values()) and w.ctrl.debouncer.errors == []


def test_scope1_essential_controls_lead_the_panel():
    first_title, first = VA.CONTROL_GROUPS["B1"][0]
    assert first == ("generator.kind", "generator.f0_hz", "generator.bandwidth_hz", "generator.chirp_s", "generator.phi0_rad") and first_title.startswith("Essential")
    assert VA.CONTROL_GROUPS["B1"][1][1] == ("generator.sfcw_n_steps", "generator.sfcw_step_hz", "generator.sfcw_t_step_s")
    grouped = [p for _, ps in VA.CONTROL_GROUPS["B1"] for p in ps]
    assert sorted(grouped) == sorted(CA.control_paths("scope1_generation")) and len(set(grouped)) == len(grouped)   # every scope-1 control kept, none twice
    w = World("scaled_educational", lazy=True)
    kids = w.panels["B1"].controls_box.children
    assert "Essential" in kids[0].value and [r.spec.path for r in w.panels["B1"].rows.values()][:5] == list(first)


def test_scope1_a_in_is_not_an_essential_and_its_group_states_the_option_it_needs():
    """Review C2a-REV-03: by default tx.a_in_v moves no scope-1 plot data and no scope-1 derived value (the unit-amplitude generator is drawn); it acts on b1.signal only with the plot
    option 'multiply by A_in'. The group title must say exactly that, and the statement is checked against lab_compute_a itself (both halves, so the title cannot drift)."""
    import numpy as np
    titles = {p: t for t, ps in VA.CONTROL_GROUPS["B1"] for p in ps}
    assert not titles["tx.a_in_v"].startswith("Essential") and "multiply by A_in" in titles["tx.a_in_v"] and "unit-amplitude" in titles["tx.a_in_v"]
    opt = [o for o in CA.option_specs("b1.signal") if o.name == "scale_by_a_in"][0]
    assert opt.label == "multiply by A_in" and opt.default is False                                                   # the option the title names, off by default
    s0 = L.default_state("scaled_educational")
    s1 = L.set_field(s0, "tx.a_in_v", 2.0 * s0.tx.a_in_v)
    peak = lambda st, o: [float(np.max(np.abs(s.y))) for s in CA.plot_data("b1.signal", st, options=o).series]
    assert peak(s0, None) == peak(s1, None)                                                                         # default: unit amplitude, A_in has no effect
    on0, on1 = peak(s0, {"scale_by_a_in": True}), peak(s1, {"scale_by_a_in": True})
    assert on0 != on1 and all(b == pytest.approx(2.0 * a, rel=1e-12) for a, b in zip(on0, on1))                   # with the option: linear in A_in (DERIVED: (2a) y = 2 (a y) exactly in binary floating point; 1e-12 only absorbs a different evaluation order)
    w = World("scaled_educational", lazy=True)
    assert w.panels["B1"].rows["tx.a_in_v"] is w.panels["B2"].rows["tx.a_in_v"]                                    # still the ONE control of scopes 1 and 2


def test_an_orphaned_scope3_distance_widens_its_rail_to_a_legal_value_instead_of_clamping():
    """Review C2a-REV-02: with scope 3 built BEFORE scope 4 (no shell), scope 4's editor re-makes the target rows and scope 3 keeps an orphan kept in step by
    lab_view_a._sync_orphans. A legal distance outside the slider rail must be SHOWN (rail widened as by the controller's own path), never silently clamped."""
    w = Both(order="ab")
    path = "targets[t1].range_m"
    r3, r4 = w.a["B3"].rows[path], _scope4_widget(w, path)
    hi = r3.widget.max
    target = 1.5 * hi                                                                                              # outside the rail, inside the legal range of the field
    spec = [s for s in CB.controls("B4", w.state) if s.path == path][0]
    assert spec.hi is None or target <= spec.hi
    w.store.set(path, target)
    w.settle()
    assert w.state.targets.by_id("t1").range_m == target
    assert r3.widget.value == pytest.approx(target, rel=1e-12) and r3.widget.max >= target                         # scope 3 shows what the state holds
    assert r4.widget.value == pytest.approx(target, rel=1e-12)
    assert all(p.errors == [] for p in list(w.a.values()) + list(w.b.values())) and w.ctrl.debouncer.errors == []
